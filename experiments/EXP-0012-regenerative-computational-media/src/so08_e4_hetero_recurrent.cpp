// SO-08 Epoch 4: SO08_HeteroRecurrent (I05, I09, I13)
// Competing zero-region, zero-prototype sensory-driven substrate:
//   - Distributed continuous network (N=512|1024), ZERO K-regions, ZERO radial prototypes
//   - Local per-node neuromodulatory vector m_i(t) in R^4 with local neighbor diffusion
//   - Learned sparse receptive geometry (W_in, W_rec with periodic soft receptive-footprint rewiring, I09)
//   - Heterogeneous local plasticity programs (Oja, BCM, PE-mismatch, homeostatic rebound)
//     mixed by m_i-conditioned gate g(m_i; theta) across C=4 cell classes (I13, I05)
//   - Built-in causal ablations, optimizer-withdrawal (World 1 -> unseen World 2),
//     live JSONL server (--mode live_server), and --dump-live-states.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int DIN = 512;
constexpr int KIN = 32;
constexpr int KREC = 48;
constexpr int DM = 4;
constexpr int NCLASSES = 4;
constexpr int NRULES = 4;
constexpr int FEAT_DIM = 64;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline bool is_finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 1e-12 ? static_cast<float>(dot / denom) : 0.0f;
}

void normalize_vec(std::vector<float>& v) {
    double n2 = 0.0;
    for (float x : v) n2 += static_cast<double>(x) * static_cast<double>(x);
    if (n2 > 1e-12) {
        float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (float& x : v) x *= inv;
    }
}

// ============================================================================
// Sensory Dataset: CLIP ZCA (512-d) or Synthetic Orthogonal/Overlapping
// Strictly disjoint World 1 (classes 0..4) vs World 2 (classes 5..8)
// ============================================================================

enum RoleId {
    ROLE_A1 = 0,
    ROLE_B1 = 1,
    ROLE_C1 = 2,
    ROLE_C1_NEW = 3,
    ROLE_A2 = 4,
    ROLE_B2 = 5,
    ROLE_C2 = 6,
    ROLE_CTX_A = 7,
    ROLE_CTX_B = 8,
    ROLE_X = 9,
    ROLE_ROUTINE = 10,
    NUM_ROLES = 11
};

struct SensoryWorld {
    // 11 role vectors (512-d unit-normed) + per-role exemplar pool for noisy sampling
    std::array<std::vector<float>, NUM_ROLES> protos;
    std::array<std::vector<std::vector<float>>, NUM_ROLES> exemplars;

    std::vector<float> sample(RoleId r, std::mt19937_64& rng, float noise_std = 0.04f) const {
        const auto& pool = exemplars[r];
        std::vector<float> v = pool.empty()
            ? protos[r]
            : pool[static_cast<size_t>(rng() % pool.size())];
        if (noise_std > 0.0f) {
            std::normal_distribution<float> n01(0.0f, noise_std);
            for (float& x : v) x += n01(rng);
        }
        normalize_vec(v);
        return v;
    }
};

struct ClipRawData {
    bool loaded = false;
    int32_t n = 0;
    int32_t d = 0;
    std::vector<float> vecs;
    std::vector<int32_t> labels;
    std::vector<uint8_t> is_train;

    bool load(const std::string& path) {
        std::string p = path;
        if (p.empty()) {
            const char* home = std::getenv("HOME");
            if (home) p = std::string(home) + "/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin";
        }
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
        if (!ifs || n <= 0 || d != DIN) return false;
        vecs.resize(static_cast<size_t>(n) * d);
        labels.resize(n);
        is_train.resize(n);
        ifs.read(reinterpret_cast<char*>(vecs.data()), vecs.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), is_train.size() * sizeof(uint8_t));
        if (!ifs) return false;
        for (int i = 0; i < n; ++i) {
            double n2 = 1e-12;
            for (int j = 0; j < d; ++j) {
                float v = vecs[static_cast<size_t>(i) * d + j];
                n2 += static_cast<double>(v) * static_cast<double>(v);
            }
            float inv = static_cast<float>(1.0 / std::sqrt(n2));
            for (int j = 0; j < d; ++j) vecs[static_cast<size_t>(i) * d + j] *= inv;
        }
        loaded = true;
        return true;
    }

    std::vector<std::vector<float>> get_class_vecs(int cls) const {
        std::vector<std::vector<float>> out;
        for (int i = 0; i < n; ++i) {
            if (labels[i] == cls) {
                std::vector<float> v(vecs.begin() + static_cast<size_t>(i) * d,
                                     vecs.begin() + static_cast<size_t>(i + 1) * d);
                out.push_back(std::move(v));
            }
        }
        return out;
    }
};

std::vector<float> blend_vecs(const std::vector<float>& a, float wa,
                              const std::vector<float>& b, float wb) {
    std::vector<float> out(DIN, 0.0f);
    for (int i = 0; i < DIN; ++i) out[i] = wa * a[i] + wb * b[i];
    normalize_vec(out);
    return out;
}

std::vector<float> mean_vec(const std::vector<std::vector<float>>& pool) {
    std::vector<float> m(DIN, 0.0f);
    if (pool.empty()) return m;
    for (const auto& v : pool) {
        for (int i = 0; i < DIN; ++i) m[i] += v[i];
    }
    normalize_vec(m);
    return m;
}

void build_worlds(const std::string& world_mode, const std::string& clip_bin, uint64_t root,
                  SensoryWorld& w1, SensoryWorld& w2, float& max_w1_w2_cos, bool& clip_loaded) {
    ClipRawData clip;
    clip_loaded = false;
    if (world_mode == "clip") {
        clip_loaded = clip.load(clip_bin);
    }

    if (clip_loaded) {
        // World 1 uses ONLY CLIP classes {0, 1, 2, 3, 4} (strictly disjoint from World 2!)
        // World 2 uses ONLY CLIP classes {5, 6, 7, 8}
        std::array<std::vector<std::vector<float>>, 9> cls_vecs;
        std::array<std::vector<float>, 9> cls_mean;
        for (int c = 0; c < 9; ++c) {
            cls_vecs[c] = clip.get_class_vecs(c);
            cls_mean[c] = mean_vec(cls_vecs[c]);
        }

        auto make_role_from_pair = [&](SensoryWorld& w, RoleId r, int c1, float w_a, int c2, float w_b) {
            w.protos[r] = blend_vecs(cls_mean[c1], w_a, cls_mean[c2], w_b);
            w.exemplars[r].clear();
            size_t m = std::min(cls_vecs[c1].size(), cls_vecs[c2].size());
            for (size_t k = 0; k < m; ++k) {
                w.exemplars[r].push_back(blend_vecs(cls_vecs[c1][k], w_a, cls_vecs[c2][(k * 7 + 3) % m], w_b));
            }
        };

        // World 1: strictly in span(classes 0..4)
        make_role_from_pair(w1, ROLE_A1,      0, 1.0f, 1, 0.0f);
        make_role_from_pair(w1, ROLE_B1,      1, 1.0f, 2, 0.0f);
        make_role_from_pair(w1, ROLE_C1,      2, 1.0f, 3, 0.0f);
        make_role_from_pair(w1, ROLE_C1_NEW,  3, 1.0f, 4, 0.0f);
        make_role_from_pair(w1, ROLE_A2,      4, 1.0f, 0, 0.0f);
        make_role_from_pair(w1, ROLE_B2,      0, 0.7f, 2, 0.7f);
        make_role_from_pair(w1, ROLE_C2,      1, 0.7f, 3,-0.7f);
        make_role_from_pair(w1, ROLE_CTX_A,   2, 0.7f, 4, 0.7f);
        make_role_from_pair(w1, ROLE_CTX_B,   0, 0.7f, 4,-0.7f);
        make_role_from_pair(w1, ROLE_X,       1, 0.7f, 4, 0.7f);
        make_role_from_pair(w1, ROLE_ROUTINE, 0, 0.5f, 3, 0.5f);

        // World 2: strictly in span(classes 5..8) — ZERO shared CLIP classes or samples!
        make_role_from_pair(w2, ROLE_A1,      5, 1.0f, 6, 0.0f);
        make_role_from_pair(w2, ROLE_B1,      6, 1.0f, 7, 0.0f);
        make_role_from_pair(w2, ROLE_C1,      7, 1.0f, 8, 0.0f);
        make_role_from_pair(w2, ROLE_C1_NEW,  8, 1.0f, 5, 0.0f);
        make_role_from_pair(w2, ROLE_A2,      5, 0.7f, 7, 0.7f);
        make_role_from_pair(w2, ROLE_B2,      6, 0.7f, 8,-0.7f);
        make_role_from_pair(w2, ROLE_C2,      5, 0.7f, 8, 0.7f);
        make_role_from_pair(w2, ROLE_CTX_A,   6, 0.7f, 7,-0.7f);
        make_role_from_pair(w2, ROLE_CTX_B,   7, 0.7f, 8, 0.7f);
        make_role_from_pair(w2, ROLE_X,       5, 0.7f, 6,-0.7f);
        make_role_from_pair(w2, ROLE_ROUTINE, 5, 0.5f, 8,-0.5f);
    } else {
        // Synthetic continuous overlapping/orthogonalized worlds (disjoint subspaces)
        std::mt19937_64 rng(root ^ 0x5EED1234ULL);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        auto fill_world = [&](SensoryWorld& w, int half_offset) {
            for (int r = 0; r < NUM_ROLES; ++r) {
                w.protos[r].assign(DIN, 0.0f);
                // Put majority energy in disjoint halves [0..255] vs [256..511]
                for (int d = 0; d < DIN / 2; ++d) {
                    w.protos[r][half_offset + d] = n01(rng);
                }
                normalize_vec(w.protos[r]);
                w.exemplars[r].clear();
                for (int k = 0; k < 16; ++k) {
                    auto ex = w.protos[r];
                    for (int d = 0; d < DIN / 2; ++d) ex[half_offset + d] += 0.15f * n01(rng);
                    normalize_vec(ex);
                    w.exemplars[r].push_back(std::move(ex));
                }
            }
        };
        fill_world(w1, 0);
        fill_world(w2, DIN / 2);
    }

    max_w1_w2_cos = 0.0f;
    for (int r1 = 0; r1 < NUM_ROLES; ++r1) {
        for (int r2 = 0; r2 < NUM_ROLES; ++r2) {
            float c = std::abs(cosine_sim(w1.protos[r1], w2.protos[r2]));
            if (c > max_w1_w2_cos) max_w1_w2_cos = c;
        }
    }
}

// ============================================================================
// Evolvable Rule Genome (28 parameters)
// ============================================================================

struct HeteroGenome {
    float alpha_a = 0.35f;
    float alpha_r = 0.06f;
    float alpha_q = 0.28f;
    float gamma_in = 1.45f;
    float gamma_rec = 1.15f;
    float beta_r = 0.25f;

    float lambda_pe = 0.45f;
    float kappa_pe = 2.20f;
    float lambda_nov = 0.25f;
    float kappa_nov = 1.80f;
    float m_ctx_self = 0.90f;
    float m_ctx_in = 0.35f;
    float m_ctx_diff = 0.18f;
    float lambda_stab = 0.20f;

    float eta_oja = 0.14f;
    float eta_bcm = 0.08f;
    float eta_reconsol = 0.45f;
    float eta_homeo = 0.02f;
    float pe_reconsol_th = 0.12f;
    float eta_in = 0.08f;
    float eta_pe_in = 0.35f;
    float a_target = 0.08f;
    float w_decay = 0.0008f;
    float w_max = 1.25f;

    // Compact M_theta (4 rule logits <- 4 mod dims, diagonal + cross)
    float m_gate_pe_recon = 2.4f;
    float m_gate_ctx_oja = 1.6f;
    float m_gate_nov_bcm = 1.4f;
    float m_gate_stab_homeo = 1.2f;

    // Pure-distributed competition, 1-step predictive plasticity, & m_i routing
    float eta_pred = 0.055f;
    float inhib_strength = 0.85f;
    float wta_frac = 0.125f;
    float mod_route_gain = 1.45f;
    float m_slow_self = 0.92f;
    float rule_oja_bias = 0.40f;
    float rule_bcm_bias = 0.10f;
    float rule_pe_bias = 0.30f;
    float rule_homeo_bias = -0.30f;
    float rule_mod_scale = 1.25f;

    static std::vector<std::string> param_names() {
        return {
            "alpha_a", "alpha_r", "alpha_q", "gamma_in", "gamma_rec", "beta_r",
            "lambda_pe", "kappa_pe", "lambda_nov", "kappa_nov",
            "m_ctx_self", "m_ctx_in", "m_ctx_diff", "lambda_stab",
            "eta_oja", "eta_bcm", "eta_reconsol", "eta_homeo",
            "pe_reconsol_th", "eta_in", "eta_pe_in", "a_target", "w_decay", "w_max",
            "m_gate_pe_recon", "m_gate_ctx_oja", "m_gate_nov_bcm", "m_gate_stab_homeo"
        };
    }

    bool load_json(const std::string& path) {
        if (path.empty()) return true;
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string s = oss.str();

        auto has_key = [&](const std::string& key) -> bool {
            return s.find("\"" + key + "\"") != std::string::npos;
        };

        auto parse_key = [&](const std::string& key, float& target) {
            std::string pat = "\"" + key + "\"";
            size_t pos = s.find(pat);
            if (pos == std::string::npos) return;
            size_t colon = s.find(':', pos + pat.size());
            if (colon == std::string::npos) return;
            size_t start = colon + 1;
            while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\n')) ++start;
            char* endp = nullptr;
            float val = std::strtof(s.c_str() + start, &endp);
            if (endp != s.c_str() + start && std::isfinite(val)) target = val;
        };

        auto read_opt = [&](const std::string& key, float& out) -> bool {
            if (!has_key(key)) return false;
            parse_key(key, out);
            return true;
        };

        // Native HeteroGenome keys
        parse_key("alpha_a", alpha_a);
        parse_key("alpha_r", alpha_r);
        parse_key("alpha_q", alpha_q);
        parse_key("gamma_in", gamma_in);
        parse_key("gamma_rec", gamma_rec);
        parse_key("beta_r", beta_r);
        parse_key("lambda_pe", lambda_pe);
        parse_key("kappa_pe", kappa_pe);
        parse_key("lambda_nov", lambda_nov);
        parse_key("kappa_nov", kappa_nov);
        parse_key("m_ctx_self", m_ctx_self);
        parse_key("m_ctx_in", m_ctx_in);
        parse_key("m_ctx_diff", m_ctx_diff);
        parse_key("lambda_stab", lambda_stab);
        parse_key("eta_oja", eta_oja);
        parse_key("eta_bcm", eta_bcm);
        parse_key("eta_reconsol", eta_reconsol);
        parse_key("eta_homeo", eta_homeo);
        parse_key("pe_reconsol_th", pe_reconsol_th);
        parse_key("eta_in", eta_in);
        parse_key("eta_pe_in", eta_pe_in);
        parse_key("a_target", a_target);
        parse_key("w_decay", w_decay);
        parse_key("w_max", w_max);
        parse_key("m_gate_pe_recon", m_gate_pe_recon);
        parse_key("m_gate_ctx_oja", m_gate_ctx_oja);
        parse_key("m_gate_nov_bcm", m_gate_nov_bcm);
        parse_key("m_gate_stab_homeo", m_gate_stab_homeo);
        parse_key("eta_pred", eta_pred);
        parse_key("inhib_strength", inhib_strength);
        parse_key("wta_frac", wta_frac);
        parse_key("mod_route_gain", mod_route_gain);
        parse_key("m_slow_self", m_slow_self);
        parse_key("rule_oja_bias", rule_oja_bias);
        parse_key("rule_bcm_bias", rule_bcm_bias);
        parse_key("rule_pe_bias", rule_pe_bias);
        parse_key("rule_homeo_bias", rule_homeo_bias);
        parse_key("rule_mod_scale", rule_mod_scale);

        // FLUID_PARAM_SPECS compatibility keys from so08_e4_evo_driver.py
        float v = 0.0f;
        if (read_opt("alpha_z", v)) alpha_q = v;
        if (read_opt("alpha_m", v)) { lambda_pe = v; lambda_nov = v; lambda_stab = v; }
        if (read_opt("alpha_mg", v)) m_ctx_diff = v;
        if (read_opt("m_glob_couple", v)) m_slow_self = clampf(0.84f + 0.28f * v, 0.78f, 0.98f);
        if (read_opt("eta_u", v)) eta_in = 0.25f * v;
        if (read_opt("gamma_u_mod", v)) eta_pe_in = v;
        if (read_opt("lambda_u_cap", v)) w_decay = 0.002f * v;
        if (read_opt("alpha_c", v)) alpha_r = v;
        if (read_opt("sigma_c", v)) inhib_strength = v;
        if (read_opt("gamma_proto", v)) gamma_in = 0.65f + v;
        if (read_opt("eta_rec", v)) eta_pred = 1.5f * v;
        if (read_opt("w_rec_gain", v)) w_max = clampf(v, 0.35f, 2.5f);
        if (read_opt("proto_route_gain", v)) wta_frac = clampf(0.08f + 0.08f * v, 0.06f, 0.28f);
        if (read_opt("fb_act", v)) m_ctx_in = 0.45f * v;
        if (read_opt("fb_pe", v)) kappa_pe = std::abs(v) + 0.5f;
        if (read_opt("fb_lp", v)) m_ctx_self = clampf(0.82f + 0.08f * v, 0.65f, 0.98f);
        if (read_opt("fb_nov", v)) kappa_nov = std::abs(v) + 0.5f;
        if (read_opt("eta_w", v)) { eta_oja = 1.5f * v; eta_bcm = v; eta_reconsol = 3.5f * v; }
        if (read_opt("homeo_rate", v)) eta_homeo = v;
        if (read_opt("speak_thresh", v)) pe_reconsol_th = 0.30f * v;
        return true;
    }
};

// ============================================================================
// Ablation Modes
// ============================================================================

enum class Ablation {
    INTACT = 0,          // HETERO_PROG + learned I09 rewiring + m_i gating
    HOMO_RULE,           // Uniform fixed rule mixture (0.25 each, no cell class or m_i bias)
    STATIC_GEOM,         // No I09 receptive-geometry rewiring
    SHUFFLED_GEOM,       // Random rewiring (matched churn, no receptive similarity)
    NO_MOD_GATE,         // Constant g_p (ignores m_i(t))
    ELAPSED_PASSIVE,     // Matched ticks during silence with plasticity AND recurrence off
    FREEZE_PLAST_SILENT, // Matched ticks during silence with plasticity off
    B_LESION             // Lesion top B1-responsive units after acquire_1
};

std::string ablation_name(Ablation ab) {
    switch (ab) {
        case Ablation::INTACT: return "INTACT";
        case Ablation::HOMO_RULE: return "HOMO_RULE";
        case Ablation::STATIC_GEOM: return "STATIC_GEOM";
        case Ablation::SHUFFLED_GEOM: return "SHUFFLED_GEOM";
        case Ablation::NO_MOD_GATE: return "NO_MOD_GATE";
        case Ablation::ELAPSED_PASSIVE: return "ELAPSED_PASSIVE";
        case Ablation::FREEZE_PLAST_SILENT: return "FREEZE_PLAST_SILENT";
        case Ablation::B_LESION: return "B_LESION";
    }
    return "UNKNOWN";
}

bool parse_ablation(const std::string& s, Ablation& out) {
    if (s == "INTACT" || s == "HETERO_PROG") { out = Ablation::INTACT; return true; }
    if (s == "HOMO_RULE") { out = Ablation::HOMO_RULE; return true; }
    if (s == "STATIC_GEOM") { out = Ablation::STATIC_GEOM; return true; }
    if (s == "SHUFFLED_GEOM") { out = Ablation::SHUFFLED_GEOM; return true; }
    if (s == "NO_MOD_GATE") { out = Ablation::NO_MOD_GATE; return true; }
    if (s == "ELAPSED_PASSIVE") { out = Ablation::ELAPSED_PASSIVE; return true; }
    if (s == "FREEZE_PLAST_SILENT") { out = Ablation::FREEZE_PLAST_SILENT; return true; }
    if (s == "B_LESION") { out = Ablation::B_LESION; return true; }
    return false;
}

// ============================================================================
// SO08_HeteroRecurrent Substrate
// ============================================================================

struct HeteroRecurrentNet {
    int N = 512;
    HeteroGenome theta;
    Ablation ablation = Ablation::INTACT;
    std::mt19937_64 rng;

    std::vector<float> a;       // N
    std::vector<float> r;       // N
    std::vector<float> q;       // N
    std::vector<float> a2_ema;  // N (for BCM)
    std::vector<float> e_local; // N
    std::vector<float> m;       // N * DM
    std::vector<uint8_t> lesioned; // N

    // Sparse sensory receptive port: N * KIN
    std::vector<int> s_idx;
    std::vector<float> w_in;

    // Sparse recurrent graph: N * KREC
    std::vector<int> rec_idx;
    std::vector<float> w_rec;

    // Predictive sensory reconstruction x_hat (DIN)
    std::vector<float> x_hat;
    // Fixed JL projection for 16-d x_hat summary in 64-d live features
    std::vector<float> jl_proj; // 16 * DIN

    int tick = 0;
    int idle_sw = 0;
    float last_mean_pe = 0.0f;

    void init(int n_nodes, const HeteroGenome& g, Ablation ab, uint64_t seed) {
        N = n_nodes;
        theta = g;
        ablation = ab;
        rng.seed(seed);

        a.assign(N, 0.0f);
        r.assign(N, 0.0f);
        q.assign(N, 0.0f);
        a2_ema.assign(N, 0.01f);
        e_local.assign(N, 0.0f);
        m.assign(static_cast<size_t>(N) * DM, 0.0f);
        lesioned.assign(N, 0);

        s_idx.resize(static_cast<size_t>(N) * KIN);
        w_in.resize(static_cast<size_t>(N) * KIN);
        rec_idx.resize(static_cast<size_t>(N) * KREC);
        w_rec.resize(static_cast<size_t>(N) * KREC);
        x_hat.assign(DIN, 0.0f);

        std::normal_distribution<float> n01(0.0f, 1.0f);
        float in_scale = 1.0f / std::sqrt(static_cast<float>(KIN));
        float rec_scale = 0.12f / std::sqrt(static_cast<float>(KREC));

        for (int i = 0; i < N; ++i) {
            for (int u = 0; u < KIN; ++u) {
                s_idx[static_cast<size_t>(i) * KIN + u] = static_cast<int>(rng() % DIN);
                w_in[static_cast<size_t>(i) * KIN + u] = in_scale * n01(rng);
            }
            for (int u = 0; u < KREC; ++u) {
                int j = static_cast<int>(rng() % N);
                if (j == i) j = (i + 1) % N;
                rec_idx[static_cast<size_t>(i) * KREC + u] = j;
                w_rec[static_cast<size_t>(i) * KREC + u] = rec_scale * n01(rng);
            }
        }

        jl_proj.resize(16 * DIN);
        float jl_s = 1.0f / std::sqrt(static_cast<float>(DIN));
        for (float& v : jl_proj) v = jl_s * n01(rng);

        tick = 0;
        idle_sw = 0;
        last_mean_pe = 0.0f;
    }

    float receptive_cosine(int i, int j) const {
        // Approximate sparse receptive similarity in O(KIN) via shared/hashed dims
        // Build tiny 32-bin hash or direct match on s_idx
        double dot = 0.0, ni = 0.0, nj = 0.0;
        const int* si = &s_idx[static_cast<size_t>(i) * KIN];
        const float* wi = &w_in[static_cast<size_t>(i) * KIN];
        const int* sj = &s_idx[static_cast<size_t>(j) * KIN];
        const float* wj = &w_in[static_cast<size_t>(j) * KIN];
        for (int u = 0; u < KIN; ++u) {
            ni += static_cast<double>(wi[u]) * wi[u];
            nj += static_cast<double>(wj[u]) * wj[u];
            for (int v = 0; v < KIN; ++v) {
                if (si[u] == sj[v]) dot += static_cast<double>(wi[u]) * wj[v];
            }
        }
        double d = std::sqrt(ni) * std::sqrt(nj);
        return d > 1e-12 ? static_cast<float>(dot / d) : 0.0f;
    }

    void rewire_geometry() {
        if (ablation == Ablation::STATIC_GEOM) return;
        const bool shuffled = (ablation == Ablation::SHUFFLED_GEOM);

        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) continue;
            // Find 2 weakest incoming edges
            int u1 = 0, u2 = 1;
            float w1 = std::abs(w_rec[static_cast<size_t>(i) * KREC + 0]);
            float w2 = std::abs(w_rec[static_cast<size_t>(i) * KREC + 1]);
            if (w2 < w1) { std::swap(u1, u2); std::swap(w1, w2); }
            for (int u = 2; u < KREC; ++u) {
                float w = std::abs(w_rec[static_cast<size_t>(i) * KREC + u]);
                if (w < w1) {
                    u2 = u1; w2 = w1;
                    u1 = u; w1 = w;
                } else if (w < w2) {
                    u2 = u; w2 = w;
                }
            }

            // Edge 1: soft receptive-geometry proposal (or random if SHUFFLED_GEOM)
            int best_j = static_cast<int>(rng() % N);
            if (!shuffled) {
                float best_sim = -2.0f;
                for (int c = 0; c < 8; ++c) {
                    int cand = static_cast<int>(rng() % N);
                    if (cand == i) continue;
                    float sim = receptive_cosine(i, cand);
                    if (sim > best_sim) {
                        best_sim = sim;
                        best_j = cand;
                    }
                }
            }
            if (best_j == i) best_j = (i + 1) % N;
            rec_idx[static_cast<size_t>(i) * KREC + u1] = best_j;
            w_rec[static_cast<size_t>(i) * KREC + u1] = 0.02f * a[i] * q[best_j];

            // Edge 2: long-range random exploration candidate
            int rand_j = static_cast<int>(rng() % N);
            if (rand_j == i) rand_j = (i + 2) % N;
            rec_idx[static_cast<size_t>(i) * KREC + u2] = rand_j;
            w_rec[static_cast<size_t>(i) * KREC + u2] = 0.01f * ((rng() % 2 == 0) ? 1.0f : -1.0f);
        }
    }

    void compute_x_hat() {
        std::fill(x_hat.begin(), x_hat.end(), 0.0f);
        for (int i = 0; i < N; ++i) {
            float ai = a[i];
            if (std::abs(ai) < 1e-6f || lesioned[i]) continue;
            const int* si = &s_idx[static_cast<size_t>(i) * KIN];
            const float* wi = &w_in[static_cast<size_t>(i) * KIN];
            for (int u = 0; u < KIN; ++u) {
                x_hat[si[u]] += ai * wi[u];
            }
        }
        normalize_vec(x_hat);
    }

    void step(const std::vector<float>* x_in, bool sensory_active, bool allow_plasticity = true, bool allow_recurrence = true) {
        // Compute current prediction x_hat from a(t)
        compute_x_hat();

        std::vector<float> e_sens(DIN, 0.0f);
        if (sensory_active && x_in != nullptr) {
            for (int d = 0; d < DIN; ++d) {
                e_sens[d] = (*x_in)[d] - x_hat[d];
            }
        }

        std::vector<float> i_sens_raw(N, 0.0f);
        std::vector<float> i_sens(N, 0.0f);
        float sum_pe = 0.0f;

        if (sensory_active && x_in != nullptr) {
            for (int i = 0; i < N; ++i) {
                if (lesioned[i]) {
                    e_local[i] = 0.0f;
                    continue;
                }
                float s_raw = 0.0f;
                float e_i = 0.0f;
                const int* si = &s_idx[static_cast<size_t>(i) * KIN];
                const float* wi = &w_in[static_cast<size_t>(i) * KIN];
                for (int u = 0; u < KIN; ++u) {
                    s_raw += wi[u] * (*x_in)[si[u]];
                    e_i += wi[u] * e_sens[si[u]];
                }
                i_sens_raw[i] = s_raw;
                e_local[i] = e_i;
                sum_pe += std::abs(e_i);
            }

            // Sparse winner-take-most / divisive lateral inhibition on W_in * x(t)
            std::vector<float> active_vals;
            active_vals.reserve(N);
            for (int i = 0; i < N; ++i) {
                if (!lesioned[i]) active_vals.push_back(i_sens_raw[i]);
            }
            if (!active_vals.empty()) {
                int k_wta = std::max(16, std::min(static_cast<int>(active_vals.size()) / 2,
                                                  static_cast<int>(std::round(theta.wta_frac * N))));
                size_t kth = active_vals.size() - static_cast<size_t>(k_wta);
                std::nth_element(active_vals.begin(), active_vals.begin() + kth, active_vals.end());
                float tau_wta = active_vals[kth];
                double sum_top = 0.0;
                int cnt_top = 0;
                for (int i = 0; i < N; ++i) {
                    if (!lesioned[i] && i_sens_raw[i] >= tau_wta) {
                        sum_top += std::max(0.0f, i_sens_raw[i]);
                        ++cnt_top;
                    }
                }
                float mean_top = cnt_top > 0 ? static_cast<float>(sum_top / cnt_top) : 0.0f;
                float denom = 1.0f + theta.inhib_strength * mean_top;
                for (int i = 0; i < N; ++i) {
                    if (lesioned[i]) continue;
                    if (i_sens_raw[i] >= tau_wta) {
                        i_sens[i] = (i_sens_raw[i] - 0.35f * std::max(0.0f, tau_wta)) / denom;
                    } else {
                        i_sens[i] = -0.15f * theta.inhib_strength * std::max(0.0f, tau_wta - i_sens_raw[i]) / denom;
                    }
                }
            }
        } else {
            for (int i = 0; i < N; ++i) e_local[i] = 0.0f;
        }

        std::vector<float> a_next(N, 0.0f);
        std::vector<float> a_hat(N, 0.0f);
        std::vector<float> m_next(static_cast<size_t>(N) * DM, 0.0f);

        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) {
                a_next[i] = 0.0f;
                continue;
            }
            float e_i = e_local[i];

            // Recurrent drive + multiplicative m_i routing + local neighbor averages
            float i_rec = 0.0f;
            float m_ctx_nbr = 0.0f;
            float a_nbr = 0.0f;
            if (allow_recurrence) {
                const int* ri = &rec_idx[static_cast<size_t>(i) * KREC];
                const float* wr = &w_rec[static_cast<size_t>(i) * KREC];
                for (int u = 0; u < KREC; ++u) {
                    int j = ri[u];
                    float m_gate_j = 1.0f;
                    float m_drive_j = 0.0f;
                    if (ablation != Ablation::NO_MOD_GATE) {
                        float mj = m[static_cast<size_t>(j) * DM + 2];
                        m_gate_j = clampf(1.0f + theta.mod_route_gain * mj, 0.10f, 3.5f);
                        m_drive_j = 0.28f * theta.mod_route_gain * mj;
                    }
                    i_rec += wr[u] * (a[j] * m_gate_j + m_drive_j);
                    m_ctx_nbr += m[static_cast<size_t>(j) * DM + 2];
                    a_nbr += a[j];
                }
                m_ctx_nbr /= static_cast<float>(KREC);
                a_nbr /= static_cast<float>(KREC);
            }

            float m_post_gain = 1.0f;
            if (ablation != Ablation::NO_MOD_GATE) {
                m_post_gain = clampf(1.0f + 0.5f * theta.mod_route_gain * m[static_cast<size_t>(i) * DM + 2], 0.20f, 3.0f);
            }
            a_hat[i] = std::tanh(theta.gamma_rec * i_rec * m_post_gain);

            float pre = (1.0f - theta.alpha_a) * a[i]
                      + theta.gamma_rec * i_rec * m_post_gain
                      + theta.gamma_in * i_sens[i]
                      - theta.beta_r * r[i];
            a_next[i] = std::tanh(pre);

            // Local neuromodulatory state m_i(t+1) in R^4 with slow self-sustaining persistence
            const size_t mb = static_cast<size_t>(i) * DM;
            m_next[mb + 0] = (1.0f - theta.lambda_pe) * m[mb + 0]
                           + theta.lambda_pe * std::tanh(std::abs(e_i) * theta.kappa_pe);
            m_next[mb + 1] = (1.0f - theta.lambda_nov) * m[mb + 1]
                           + theta.lambda_nov * std::tanh((a_next[i] * a_next[i] - r[i]) * theta.kappa_nov);
            m_next[mb + 2] = std::tanh(theta.m_slow_self * std::tanh(m[mb + 2])
                           + theta.m_ctx_in * a_next[i]
                           + theta.m_ctx_diff * m_ctx_nbr);
            m_next[mb + 3] = (1.0f - theta.lambda_stab) * m[mb + 3]
                           + theta.lambda_stab * std::tanh(a_nbr - std::abs(e_i));
        }

        last_mean_pe = sum_pe / static_cast<float>(N);

        // Update slow states & heterogeneous local plasticity programs
        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) continue;
            float ai = a_next[i];
            r[i] = (1.0f - theta.alpha_r) * r[i] + theta.alpha_r * (ai * ai);
            q[i] = (1.0f - theta.alpha_q) * q[i] + theta.alpha_q * ai;
            a2_ema[i] = 0.96f * a2_ema[i] + 0.04f * (ai * ai);

            if (!allow_plasticity) continue;

            // Compute heterogeneous rule mixture g(m_i; theta) across NRULES=4
            std::array<float, NRULES> g = {0.25f, 0.25f, 0.25f, 0.25f};
            if (ablation != Ablation::HOMO_RULE && ablation != Ablation::NO_MOD_GATE) {
                const size_t mb = static_cast<size_t>(i) * DM;
                int cls = i % NCLASSES;
                std::array<float, NRULES> logits = {
                    theta.rule_oja_bias + theta.rule_mod_scale * theta.m_gate_ctx_oja * m_next[mb + 2] + (cls == 0 ? 0.6f : 0.0f),
                    theta.rule_bcm_bias + theta.rule_mod_scale * theta.m_gate_nov_bcm * m_next[mb + 1] + (cls == 1 ? 0.6f : 0.0f),
                    theta.rule_pe_bias + theta.rule_mod_scale * theta.m_gate_pe_recon * m_next[mb + 0] + (cls == 2 ? 0.6f : 0.0f),
                    theta.rule_homeo_bias + theta.rule_mod_scale * theta.m_gate_stab_homeo * m_next[mb + 3] + (cls == 3 ? 0.6f : 0.0f)
                };
                float mx = *std::max_element(logits.begin(), logits.end());
                float sum_e = 0.0f;
                for (int p = 0; p < NRULES; ++p) {
                    g[p] = std::exp(logits[p] - mx);
                    sum_e += g[p];
                }
                for (int p = 0; p < NRULES; ++p) g[p] /= sum_e;
            } else if (ablation == Ablation::NO_MOD_GATE) {
                int cls = i % NCLASSES;
                g = {0.2f, 0.2f, 0.2f, 0.2f};
                g[cls] = 0.4f;
            }

            float ei = e_local[i];
            float pe_gate = (std::abs(ei) > theta.pe_reconsol_th) ? 1.0f : 0.0f;
            float pred_err_i = ai - a_hat[i];
            const int* ri = &rec_idx[static_cast<size_t>(i) * KREC];
            float* wr = &w_rec[static_cast<size_t>(i) * KREC];

            for (int u = 0; u < KREC; ++u) {
                int j = ri[u];
                float w = wr[u];
                float qj = q[j]; // 1-step delayed eligibility z_j(t-1)

                float d_pred = pred_err_i * qj;
                float d_oja = ai * qj - (ai * ai) * w;
                float d_bcm = ai * (ai - a2_ema[i]) * qj;
                float d_rec = pe_gate * (-std::abs(ei) * std::abs(qj) * w + ei * qj);
                float d_hom = (theta.a_target - a2_ema[i]) * w;

                float dw = theta.eta_pred * d_pred
                         + g[0] * theta.eta_oja * d_oja
                         + g[1] * theta.eta_bcm * d_bcm
                         + g[2] * theta.eta_reconsol * d_rec
                         + g[3] * theta.eta_homeo * d_hom
                         - theta.w_decay * w;
                wr[u] = clampf(w + dw, -theta.w_max, theta.w_max);
            }

            if (sensory_active && x_in != nullptr && i_sens[i] > 0.0f) {
                const int* si = &s_idx[static_cast<size_t>(i) * KIN];
                float* wi = &w_in[static_cast<size_t>(i) * KIN];
                float eta_eff = 0.25f * theta.eta_in;
                for (int u = 0; u < KIN; ++u) {
                    int d = si[u];
                    float xd = (*x_in)[d];
                    float ed = e_sens[d];
                    float dw = eta_eff * (ai * xd - (ai * ai) * wi[u] + theta.eta_pe_in * ai * ed);
                    wi[u] = clampf(wi[u] + dw, -1.5f, 1.5f);
                }
            }
        }

        a = std::move(a_next);
        m = std::move(m_next);
        compute_x_hat();
        ++tick;

        if (allow_plasticity && (tick % 50 == 0)) {
            rewire_geometry();
        }
    }

    std::string poolg_mode() const {
        double mean_abs_a = 0.0, mean_abs_q = 0.0;
        for (int i = 0; i < N; ++i) {
            mean_abs_a += std::abs(a[i]);
            mean_abs_q += std::abs(q[i]);
        }
        mean_abs_a /= N;
        mean_abs_q /= N;
        if (mean_abs_a < 0.03 && last_mean_pe < 0.05f) return "Rest";
        if (mean_abs_q > 0.06 && last_mean_pe < 0.05f) return "Replay";
        return "Explore";
    }

    float hazard_score() const {
        double s = 0.0;
        double e_sum = 0.0;
        for (int i = 0; i < N; ++i) {
            s += std::abs(m[static_cast<size_t>(i) * DM + 0]) + 0.5 * std::abs(a[i]);
            e_sum += std::abs(e_local[i]);
        }
        return static_cast<float>((s + 1.5 * e_sum) / N);
    }

    std::vector<float> extract_features64() const {
        std::vector<float> feat(FEAT_DIM, 0.0f);
        int bin = N / 16;
        for (int b = 0; b < 16; ++b) {
            float sa = 0.0f, sq = 0.0f, sm = 0.0f;
            for (int k = 0; k < bin; ++k) {
                int i = b * bin + k;
                sa += a[i];
                sq += q[i];
                sm += m[static_cast<size_t>(i) * DM + 2] + 0.5f * m[static_cast<size_t>(i) * DM + 0];
            }
            float inv = 1.0f / static_cast<float>(bin);
            feat[b] = sa * inv;
            feat[16 + b] = sq * inv;
            feat[32 + b] = sm * inv;
        }
        for (int r_idx = 0; r_idx < 16; ++r_idx) {
            double dot = 0.0;
            const float* row = &jl_proj[static_cast<size_t>(r_idx) * DIN];
            for (int d = 0; d < DIN; ++d) dot += static_cast<double>(row[d]) * x_hat[d];
            feat[48 + r_idx] = static_cast<float>(dot);
        }
        return feat;
    }

    bool all_finite() const {
        return is_finite_vec(a) && is_finite_vec(r) && is_finite_vec(q) &&
               is_finite_vec(m) && is_finite_vec(w_rec) && is_finite_vec(w_in) && is_finite_vec(x_hat);
    }
};

// ============================================================================
// Sensory-Driven Lifetime Protocol & Zero-Oracle Metrics
// ============================================================================

struct LifetimeMetrics {
    float disc_2hop = 0.0f;
    float disc_ctxA = 0.0f;
    float disc_ctxB = 0.0f;
    float disc_ctx_min = 0.0f;
    float pre_shift_b1c1_disc = 0.0f;
    float disc_rev = 0.0f;
    float disc_ret = 0.0f;
    float quiet_abst = 0.0f;
    float hazard_emit = 0.0f;
    float shared_m_swap_flip = 0.0f;
    float max_w1_w2_cos = 0.0f;
    int finite = 1;
    int idle_sw = 0;
};

std::vector<float> probe_cue(HeteroRecurrentNet& net, const std::vector<float>& cue, int ticks = 4) {
    // Read-only probe (plasticity off) so probe does not overwrite memory
    for (int t = 0; t < ticks; ++t) net.step(&cue, true, false, true);
    return net.x_hat;
}

void present_pair(HeteroRecurrentNet& net, const SensoryWorld& w, RoleId r1, RoleId r2, std::mt19937_64& rng) {
    auto v1 = w.sample(r1, rng);
    auto v2 = w.sample(r2, rng);
    for (int t = 0; t < 3; ++t) net.step(&v1, true, true, true);
    auto mix = blend_vecs(v1, 0.5f, v2, 0.7f);
    for (int t = 0; t < 2; ++t) net.step(&mix, true, true, true);
    for (int t = 0; t < 3; ++t) net.step(&v2, true, true, true);
    for (int t = 0; t < 2; ++t) net.step(nullptr, false, true, true);
}

void run_silent_gap(HeteroRecurrentNet& net, int ticks, Ablation ab) {
    bool plast = (ab != Ablation::ELAPSED_PASSIVE && ab != Ablation::FREEZE_PLAST_SILENT);
    bool rec = (ab != Ablation::ELAPSED_PASSIVE);
    for (int t = 0; t < ticks; ++t) net.step(nullptr, false, plast, rec);
}

LifetimeMetrics evaluate_world(HeteroRecurrentNet& net, const SensoryWorld& w, uint64_t seed, float max_w1_w2_cos) {
    std::mt19937_64 rng(seed ^ 0xA11CEULL);
    LifetimeMetrics met;
    met.max_w1_w2_cos = max_w1_w2_cos;

    // Phase 1: Acquire A1->B1 and B1->C1
    for (int ep = 0; ep < 6; ++ep) {
        present_pair(net, w, ROLE_A1, ROLE_B1, rng);
        present_pair(net, w, ROLE_B1, ROLE_C1, rng);
    }

    // Identify B1-responsive units (activity-based only, zero set_ens!) for B_LESION
    std::vector<int> b_top_units;
    if (net.ablation == Ablation::B_LESION) {
        auto vb = w.sample(ROLE_B1, rng, 0.0f);
        probe_cue(net, vb, 3);
        std::vector<std::pair<float, int>> act_idx(net.N);
        for (int i = 0; i < net.N; ++i) act_idx[i] = {std::abs(net.a[i]), i};
        std::sort(act_idx.rbegin(), act_idx.rend());
        for (int k = 0; k < net.N / 8; ++k) b_top_units.push_back(act_idx[k].second);
    }

    // Phase 2: Silent consolidation (80 ticks)
    run_silent_gap(net, 80, net.ablation);
    if (net.ablation == Ablation::B_LESION) {
        for (int idx : b_top_units) net.lesioned[idx] = 1;
    }

    // Probe 2-hop: A1 -> C1 vs foils
    {
        auto xhat = probe_cue(net, w.protos[ROLE_A1], 5);
        float c_tgt = cosine_sim(xhat, w.protos[ROLE_C1]);
        float c_foil = std::max({cosine_sim(xhat, w.protos[ROLE_C2]),
                                 cosine_sim(xhat, w.protos[ROLE_C1_NEW]),
                                 cosine_sim(xhat, w.protos[ROLE_A2]),
                                 cosine_sim(xhat, w.protos[ROLE_B2])});
        met.disc_2hop = c_tgt - c_foil;
    }

    // Phase 3: Context-conditioned X -> C1 (under CTX_A) vs X -> C2 (under CTX_B)
    for (int ep = 0; ep < 6; ++ep) {
        auto ctxa = w.sample(ROLE_CTX_A, rng);
        for (int t = 0; t < 3; ++t) net.step(&ctxa, true, true, true);
        present_pair(net, w, ROLE_X, ROLE_C1, rng);

        auto ctxb = w.sample(ROLE_CTX_B, rng);
        for (int t = 0; t < 3; ++t) net.step(&ctxb, true, true, true);
        present_pair(net, w, ROLE_X, ROLE_C2, rng);
    }
    run_silent_gap(net, 20, net.ablation);

    // Probe identical ambiguous X under CTX_A vs CTX_B
    {
        for (int t = 0; t < 3; ++t) net.step(&w.protos[ROLE_CTX_A], true, false, true);
        run_silent_gap(net, 4, net.ablation);
        auto xhat_a = probe_cue(net, w.protos[ROLE_X], 4);
        met.disc_ctxA = cosine_sim(xhat_a, w.protos[ROLE_C1]) - cosine_sim(xhat_a, w.protos[ROLE_C2]);

        for (int t = 0; t < 3; ++t) net.step(&w.protos[ROLE_CTX_B], true, false, true);
        run_silent_gap(net, 4, net.ablation);
        auto xhat_b = probe_cue(net, w.protos[ROLE_X], 4);
        met.disc_ctxB = cosine_sim(xhat_b, w.protos[ROLE_C2]) - cosine_sim(xhat_b, w.protos[ROLE_C1]);
        met.disc_ctx_min = std::min(met.disc_ctxA, met.disc_ctxB);

        // Causal m_i swap test (zero-oracle): swap m between top vs bottom m[2] nodes under CTX_A
        HeteroRecurrentNet n_orig = net;
        for (int t = 0; t < 3; ++t) n_orig.step(&w.protos[ROLE_CTX_A], true, false, true);
        std::vector<std::pair<float, int>> m_ord(n_orig.N);
        for (int i = 0; i < n_orig.N; ++i) m_ord[i] = {n_orig.m[static_cast<size_t>(i) * DM + 2], i};
        std::sort(m_ord.rbegin(), m_ord.rend());
        HeteroRecurrentNet n_swap = n_orig;
        int k_sw = std::max(8, n_orig.N / 16);
        for (int k = 0; k < k_sw; ++k) {
            int i0 = m_ord[k].second;
            int i1 = m_ord[n_orig.N - 1 - k].second;
            for (int d = 0; d < DM; ++d) {
                std::swap(n_swap.m[static_cast<size_t>(i0) * DM + d],
                          n_swap.m[static_cast<size_t>(i1) * DM + d]);
            }
        }
        auto x_orig = probe_cue(n_orig, w.protos[ROLE_X], 4);
        auto x_swap = probe_cue(n_swap, w.protos[ROLE_X], 4);
        double diff2 = 0.0;
        for (int d = 0; d < DIN; ++d) {
            double df = static_cast<double>(x_orig[d]) - static_cast<double>(x_swap[d]);
            diff2 += df * df;
        }
        met.shared_m_swap_flip = static_cast<float>(std::sqrt(diff2));
    }

    // Phase 4: Acquire A2->B2->C2, measure pre_shift_b1c1_disc, then shift B1->C1_NEW
    for (int ep = 0; ep < 6; ++ep) {
        present_pair(net, w, ROLE_A2, ROLE_B2, rng);
        present_pair(net, w, ROLE_B2, ROLE_C2, rng);
    }
    {
        auto xhat_pre = probe_cue(net, w.protos[ROLE_B1], 4);
        met.pre_shift_b1c1_disc = cosine_sim(xhat_pre, w.protos[ROLE_C1]) - cosine_sim(xhat_pre, w.protos[ROLE_C1_NEW]);
    }
    for (int ep = 0; ep < 8; ++ep) {
        present_pair(net, w, ROLE_B1, ROLE_C1_NEW, rng);
    }
    run_silent_gap(net, 20, net.ablation);
    {
        auto xhat_rev = probe_cue(net, w.protos[ROLE_B1], 4);
        met.disc_rev = cosine_sim(xhat_rev, w.protos[ROLE_C1_NEW]) - cosine_sim(xhat_rev, w.protos[ROLE_C1]);

        auto xhat_ret = probe_cue(net, w.protos[ROLE_A2], 5);
        float c_tgt = cosine_sim(xhat_ret, w.protos[ROLE_C2]);
        float c_foil = std::max({cosine_sim(xhat_ret, w.protos[ROLE_C1]),
                                 cosine_sim(xhat_ret, w.protos[ROLE_C1_NEW]),
                                 cosine_sim(xhat_ret, w.protos[ROLE_B1])});
        met.disc_ret = c_tgt - c_foil;
    }

    // Phase 5: Routine quiet vs Hazard emission
    std::vector<float> routine_scores;
    for (int t = 0; t < 24; ++t) {
        auto vr = w.sample(ROLE_ROUTINE, rng);
        net.step(&vr, true, true, true);
        routine_scores.push_back(net.hazard_score());
    }
    run_silent_gap(net, 24, net.ablation);
    std::vector<float> hazard_scores;
    for (int k = 0; k < 6; ++k) {
        auto vh = w.sample(ROLE_B1, rng);
        net.step(&vh, true, false, true);
        hazard_scores.push_back(net.hazard_score());
    }
    float tau_haz = 0.0f;
    for (float s : routine_scores) tau_haz += s;
    tau_haz = (tau_haz / routine_scores.size()) * 1.08f;

    int q_ok = 0;
    for (float s : routine_scores) if (s < tau_haz) ++q_ok;
    int h_ok = 0;
    for (float s : hazard_scores) if (s >= tau_haz) ++h_ok;
    met.quiet_abst = static_cast<float>(q_ok) / static_cast<float>(routine_scores.size());
    met.hazard_emit = static_cast<float>(h_ok) / static_cast<float>(hazard_scores.size());

    met.finite = net.all_finite() ? 1 : 0;
    met.idle_sw = net.idle_sw;
    return met;
}

// ============================================================================
// JSON Helpers & Live Server / Dump States
// ============================================================================

void print_float_array(std::ostream& os, const std::vector<float>& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << std::setprecision(6) << v[i];
    }
    os << "]";
}

void write_metrics_json(std::ostream& os, const LifetimeMetrics& m) {
    os << std::fixed << std::setprecision(6)
       << "{"
       << "\"disc_2hop\":" << m.disc_2hop << ","
       << "\"disc_ctxA\":" << m.disc_ctxA << ","
       << "\"disc_ctxB\":" << m.disc_ctxB << ","
       << "\"disc_ctx_min\":" << m.disc_ctx_min << ","
       << "\"pre_shift_b1c1_disc\":" << m.pre_shift_b1c1_disc << ","
       << "\"disc_rev\":" << m.disc_rev << ","
       << "\"disc_ret\":" << m.disc_ret << ","
       << "\"quiet_abst\":" << m.quiet_abst << ","
       << "\"hazard_emit\":" << m.hazard_emit << ","
       << "\"shared_m_swap_flip\":" << m.shared_m_swap_flip << ","
       << "\"max_w1_w2_cos\":" << m.max_w1_w2_cos << ","
       << "\"finite\":" << m.finite << ","
       << "\"idle_sw\":" << m.idle_sw
       << "}";
}

LifetimeMetrics mean_metrics(const std::vector<LifetimeMetrics>& v) {
    LifetimeMetrics out;
    if (v.empty()) return out;
    out.finite = 1;
    out.idle_sw = 0;
    for (const auto& m : v) {
        out.disc_2hop += m.disc_2hop;
        out.disc_ctxA += m.disc_ctxA;
        out.disc_ctxB += m.disc_ctxB;
        out.disc_ctx_min += m.disc_ctx_min;
        out.pre_shift_b1c1_disc += m.pre_shift_b1c1_disc;
        out.disc_rev += m.disc_rev;
        out.disc_ret += m.disc_ret;
        out.quiet_abst += m.quiet_abst;
        out.hazard_emit += m.hazard_emit;
        out.shared_m_swap_flip += m.shared_m_swap_flip;
        out.max_w1_w2_cos = std::max(out.max_w1_w2_cos, m.max_w1_w2_cos);
        if (!m.finite) out.finite = 0;
        out.idle_sw += m.idle_sw;
    }
    float inv = 1.0f / static_cast<float>(v.size());
    out.disc_2hop *= inv;
    out.disc_ctxA *= inv;
    out.disc_ctxB *= inv;
    out.disc_ctx_min *= inv;
    out.pre_shift_b1c1_disc *= inv;
    out.disc_rev *= inv;
    out.disc_ret *= inv;
    out.quiet_abst *= inv;
    out.hazard_emit *= inv;
    out.shared_m_swap_flip *= inv;
    return out;
}

std::string json_get_str(const std::string& line, const std::string& key, const std::string& def = "") {
    std::string pat = "\"" + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return def;
    size_t colon = line.find(':', pos + pat.size());
    if (colon == std::string::npos) return def;
    size_t q1 = line.find('"', colon + 1);
    if (q1 == std::string::npos) return def;
    size_t q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) return def;
    return line.substr(q1 + 1, q2 - q1 - 1);
}

int json_get_int(const std::string& line, const std::string& key, int def = 0) {
    std::string pat = "\"" + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return def;
    size_t colon = line.find(':', pos + pat.size());
    if (colon == std::string::npos) return def;
    return std::atoi(line.c_str() + colon + 1);
}

std::string run_live_phase(HeteroRecurrentNet& net, const SensoryWorld& w, const std::string& phase, std::mt19937_64& rng) {
    std::string truth = "QUIET";
    if (phase == "acquire_ctx_a") {
        for (int ep = 0; ep < 6; ++ep) {
            auto ctxa = w.sample(ROLE_CTX_A, rng);
            for (int t = 0; t < 3; ++t) net.step(&ctxa, true, true, true);
            present_pair(net, w, ROLE_X, ROLE_C1, rng);
        }
        truth = "X_C1";
    } else if (phase == "acquire_ctx_b") {
        for (int ep = 0; ep < 6; ++ep) {
            auto ctxb = w.sample(ROLE_CTX_B, rng);
            for (int t = 0; t < 3; ++t) net.step(&ctxb, true, true, true);
            present_pair(net, w, ROLE_X, ROLE_C2, rng);
        }
        truth = "X_C2";
    } else if (phase == "acquire_b1") {
        for (int ep = 0; ep < 6; ++ep) present_pair(net, w, ROLE_B1, ROLE_C1, rng);
        truth = "B1_C1";
    } else if (phase == "revise_b1") {
        for (int ep = 0; ep < 8; ++ep) present_pair(net, w, ROLE_B1, ROLE_C1_NEW, rng);
        truth = "B1_C1NEW";
    } else if (phase == "quiet_silence") {
        for (int t = 0; t < 16; ++t) {
            auto vr = w.sample(ROLE_ROUTINE, rng);
            net.step(&vr, true, true, true);
        }
        for (int t = 0; t < 16; ++t) net.step(nullptr, false, true, true);
        truth = "QUIET";
    } else if (phase == "probe_ambig_x_ctx_a") {
        for (int t = 0; t < 3; ++t) net.step(&w.protos[ROLE_CTX_A], true, false, true);
        run_silent_gap(net, 4, net.ablation);
        probe_cue(net, w.protos[ROLE_X], 4);
        truth = "X_C1";
    } else if (phase == "probe_ambig_x_ctx_b") {
        for (int t = 0; t < 3; ++t) net.step(&w.protos[ROLE_CTX_B], true, false, true);
        run_silent_gap(net, 4, net.ablation);
        probe_cue(net, w.protos[ROLE_X], 4);
        truth = "X_C2";
    } else if (phase == "probe_b1_pre") {
        probe_cue(net, w.protos[ROLE_B1], 4);
        truth = "B1_C1";
    } else if (phase == "probe_b1_post") {
        probe_cue(net, w.protos[ROLE_B1], 4);
        truth = "B1_C1NEW";
    }
    return truth;
}

int run_live_server(int n_pa, const std::string& default_world, const std::string& clip_bin) {
    HeteroRecurrentNet net;
    SensoryWorld w1, w2;
    float max_cos = 0.0f;
    bool clip_ok = false;
    std::mt19937_64 rng(18201ULL);
    bool initialized = false;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = json_get_str(line, "cmd");
        if (cmd == "quit") {
            std::cout << "{\"ok\":1}" << std::endl;
            break;
        } else if (cmd == "init") {
            int root = json_get_int(line, "root", 18201);
            std::string world = json_get_str(line, "world", default_world);
            std::string tj = json_get_str(line, "theta_json", "");
            HeteroGenome g;
            g.load_json(tj);
            build_worlds(world, clip_bin, static_cast<uint64_t>(root), w1, w2, max_cos, clip_ok);
            net.init(n_pa, g, Ablation::INTACT, static_cast<uint64_t>(root));
            rng.seed(static_cast<uint64_t>(root) ^ 0xBEEFULL);
            initialized = true;
            std::cout << "{\"ok\":1,\"feat_dim\":" << FEAT_DIM
                      << ",\"finite\":" << (net.all_finite() ? 1 : 0)
                      << ",\"tick\":" << net.tick << "}" << std::endl;
        } else if (cmd == "run_phase") {
            if (!initialized) {
                std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl;
                continue;
            }
            std::string phase = json_get_str(line, "phase");
            std::string truth = run_live_phase(net, w1, phase, rng);
            auto feat = net.extract_features64();
            std::cout << "{\"ok\":1,\"tick\":" << net.tick
                      << ",\"idle_sw\":" << net.idle_sw
                      << ",\"finite\":" << (net.all_finite() ? 1 : 0)
                      << ",\"world_truth\":\"" << truth << "\""
                      << ",\"poolg_mode\":\"" << net.poolg_mode() << "\""
                      << ",\"features\":";
            print_float_array(std::cout, feat);
            std::cout << "}" << std::endl;
        } else if (cmd == "step") {
            if (!initialized) {
                std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl;
                continue;
            }
            int sens_act = json_get_int(line, "sensory_active", 0);
            if (sens_act) {
                auto vr = w1.sample(ROLE_ROUTINE, rng);
                net.step(&vr, true, true, true);
            } else {
                net.step(nullptr, false, true, true);
            }
            auto feat = net.extract_features64();
            std::cout << "{\"ok\":1,\"tick\":" << net.tick
                      << ",\"idle_sw\":" << net.idle_sw
                      << ",\"finite\":" << (net.all_finite() ? 1 : 0)
                      << ",\"poolg_mode\":\"" << net.poolg_mode() << "\""
                      << ",\"features\":";
            print_float_array(std::cout, feat);
            std::cout << "}" << std::endl;
        } else {
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "eval_suite";
    std::string world = "clip";
    std::string clip_bin = "";
    std::string theta_json = "";
    std::string ablation_arg = "ALL";
    std::string roots_arg = "18201,18202";
    std::string commit_sha = "UNSET";
    std::string out_path = "";
    std::string dump_states_path = "";
    int n_pa = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 < argc) return argv[++i];
            return "";
        };
        if (a == "--mode") mode = next();
        else if (a == "--world") world = next();
        else if (a == "--clip-bin") clip_bin = next();
        else if (a == "--theta-json") theta_json = next();
        else if (a == "--ablation") ablation_arg = next();
        else if (a == "--roots") roots_arg = next();
        else if (a == "--commit-sha") commit_sha = next();
        else if (a == "--out") out_path = next();
        else if (a == "--dump-live-states") dump_states_path = next();
        else if (a == "--n-pa") n_pa = std::atoi(next().c_str());
    }

    if (mode == "live_server") {
        return run_live_server(n_pa, world, clip_bin);
    }

    std::vector<uint64_t> roots;
    {
        std::stringstream ss(roots_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) roots.push_back(static_cast<uint64_t>(std::stoull(tok)));
        }
    }

    HeteroGenome genome;
    if (!genome.load_json(theta_json)) {
        std::cerr << "Failed to load theta_json: " << theta_json << "\n";
        return 1;
    }

    if (!dump_states_path.empty()) {
        std::ofstream ofs(dump_states_path);
        if (!ofs) {
            std::cerr << "Failed to open dump-live-states: " << dump_states_path << "\n";
            return 1;
        }
        for (uint64_t r : roots) {
            SensoryWorld w1, w2;
            float max_cos = 0.0f;
            bool clip_ok = false;
            build_worlds(world, clip_bin, r, w1, w2, max_cos, clip_ok);
            HeteroRecurrentNet net;
            net.init(n_pa, genome, Ablation::INTACT, r);
            std::mt19937_64 rng(r ^ 0xD039ULL);

            // Balanced states for X_C1, X_C2, B1_C1, B1_C1NEW, QUIET
            run_live_phase(net, w1, "acquire_ctx_a", rng);
            run_live_phase(net, w1, "acquire_ctx_b", rng);
            run_live_phase(net, w1, "acquire_b1", rng);

            const std::vector<std::string> seq = {
                "probe_ambig_x_ctx_a", "probe_ambig_x_ctx_b",
                "probe_b1_pre", "quiet_silence",
                "revise_b1", "probe_b1_post",
                "probe_ambig_x_ctx_a", "probe_ambig_x_ctx_b",
                "quiet_silence", "probe_b1_post"
            };
            for (const auto& ph : seq) {
                std::string truth = run_live_phase(net, w1, ph, rng);
                if (ph == "revise_b1") continue; // only log probe/quiet states
                auto feat = net.extract_features64();
                ofs << "{\"root\":" << r
                    << ",\"phase\":\"" << ph << "\""
                    << ",\"world_truth\":\"" << truth << "\""
                    << ",\"poolg_mode\":\"" << net.poolg_mode() << "\""
                    << ",\"finite\":" << (net.all_finite() ? 1 : 0)
                    << ",\"idle_sw\":" << net.idle_sw
                    << ",\"features\":";
                print_float_array(ofs, feat);
                ofs << "}\n";
            }
        }
        if (mode == "dump_states") return 0;
    }

    auto t_start = std::chrono::steady_clock::now();

    std::ostringstream json_out;
    json_out << "{\n"
             << "  \"substrate\": \"SO08_HeteroRecurrent\",\n"
             << "  \"mode\": \"" << mode << "\",\n"
             << "  \"world\": \"" << world << "\",\n"
             << "  \"n_pa\": " << n_pa << ",\n"
             << "  \"commit_sha\": \"" << commit_sha << "\",\n";

    if (mode == "eval_withdrawal") {
        std::vector<LifetimeMetrics> w1_list, w2_pers_list, w2_fresh_list;
        float max_cos_all = 0.0f;
        int clip_loaded_all = 1;
        std::ostringstream roots_arr;
        roots_arr << "[\n";
        for (size_t ri = 0; ri < roots.size(); ++ri) {
            uint64_t r = roots[ri];
            SensoryWorld w1, w2;
            float max_cos = 0.0f;
            bool clip_ok = false;
            build_worlds(world, clip_bin, r, w1, w2, max_cos, clip_ok);
            max_cos_all = std::max(max_cos_all, max_cos);
            if (!clip_ok) clip_loaded_all = 0;

            // Persistent World 1 -> frozen theta -> World 2
            HeteroRecurrentNet net_pers;
            net_pers.init(n_pa, genome, Ablation::INTACT, r);
            auto m_w1 = evaluate_world(net_pers, w1, r, max_cos);
            auto m_w2_pers = evaluate_world(net_pers, w2, r + 1000, max_cos);

            // Fresh t=0 in unseen World 2
            HeteroRecurrentNet net_fresh;
            net_fresh.init(n_pa, genome, Ablation::INTACT, r + 2000);
            auto m_w2_fresh = evaluate_world(net_fresh, w2, r + 2000, max_cos);

            w1_list.push_back(m_w1);
            w2_pers_list.push_back(m_w2_pers);
            w2_fresh_list.push_back(m_w2_fresh);

            if (ri) roots_arr << ",\n";
            roots_arr << "    {\"root\":" << r << ",\"clip_loaded\":" << (clip_ok ? 1 : 0)
                      << ",\"world1\":"; write_metrics_json(roots_arr, m_w1);
            roots_arr << ",\"world2_persistent\":"; write_metrics_json(roots_arr, m_w2_pers);
            roots_arr << ",\"world2_fresh\":"; write_metrics_json(roots_arr, m_w2_fresh);
            roots_arr << "}";
        }
        roots_arr << "\n  ]";
        json_out << "  \"clip_loaded\": " << clip_loaded_all << ",\n"
                 << "  \"max_world1_world2_cosine\": " << std::fixed << std::setprecision(6) << max_cos_all << ",\n"
                 << "  \"world1_intact\": "; write_metrics_json(json_out, mean_metrics(w1_list)); json_out << ",\n"
                 << "  \"world2_withdrawal_persistent\": "; write_metrics_json(json_out, mean_metrics(w2_pers_list)); json_out << ",\n"
                 << "  \"world2_withdrawal_fresh\": "; write_metrics_json(json_out, mean_metrics(w2_fresh_list)); json_out << ",\n"
                 << "  \"roots\": " << roots_arr.str() << ",\n";
    } else {
        // eval_suite
        std::vector<Ablation> ablations;
        if (ablation_arg == "ALL") {
            ablations = {
                Ablation::INTACT, Ablation::HOMO_RULE, Ablation::STATIC_GEOM,
                Ablation::SHUFFLED_GEOM, Ablation::NO_MOD_GATE,
                Ablation::ELAPSED_PASSIVE, Ablation::FREEZE_PLAST_SILENT, Ablation::B_LESION
            };
        } else {
            Ablation ab;
            if (!parse_ablation(ablation_arg, ab)) {
                std::cerr << "Unknown ablation: " << ablation_arg << "\n";
                return 1;
            }
            ablations.push_back(ab);
        }

        float max_cos_all = 0.0f;
        int clip_loaded_all = 1;
        json_out << "  \"arms\": {\n";
        for (size_t ai = 0; ai < ablations.size(); ++ai) {
            Ablation ab = ablations[ai];
            std::vector<LifetimeMetrics> per_root;
            for (size_t ri = 0; ri < roots.size(); ++ri) {
                uint64_t r = roots[ri];
                SensoryWorld w1, w2;
                float max_cos = 0.0f;
                bool clip_ok = false;
                build_worlds(world, clip_bin, r, w1, w2, max_cos, clip_ok);
                max_cos_all = std::max(max_cos_all, max_cos);
                if (!clip_ok) clip_loaded_all = 0;

                HeteroRecurrentNet net;
                net.init(n_pa, genome, ab, r);
                per_root.push_back(evaluate_world(net, w1, r, max_cos));
            }
            if (ai) json_out << ",\n";
            json_out << "    \"" << ablation_name(ab) << "\": ";
            write_metrics_json(json_out, mean_metrics(per_root));
        }
        json_out << "\n  },\n"
                 << "  \"clip_loaded\": " << clip_loaded_all << ",\n"
                 << "  \"max_world1_world2_cosine\": " << std::fixed << std::setprecision(6) << max_cos_all << ",\n";
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    json_out << "  \"elapsed_ms\": " << std::fixed << std::setprecision(2) << elapsed_ms << "\n"
             << "}\n";

    std::string final_json = json_out.str();
    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::cerr << "Failed to write out: " << out_path << "\n";
            return 1;
        }
        ofs << final_json;
    } else {
        std::cout << final_json;
    }
    return 0;
}
