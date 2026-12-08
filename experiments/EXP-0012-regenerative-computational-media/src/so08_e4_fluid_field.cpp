// EXP-0012 SO-08 Epoch 4: SO08_FluidField
// 100% Sensory-Driven Continuous Medium with Co-Evolving Regional Modulation,
// Overlapping Fluid Regions, Drifting Causal Radial Prototypes, and m-Conditioned Local Rule Mixtures.
// ZERO hardcoded A/B/C semantic ensembles, ZERO role-ID oracle in live updates, ZERO observer-only prototypes.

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
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so08e4 {

constexpr int D_IN = 512;
constexpr int D_SUB = 64;
constexpr int K_REG = 12;
constexpr int D_MOD = 4;
constexpr int K_EDGE = 48;
constexpr int TOP_M_REG = 3;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float sigmoidf(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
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

// ============================================================================
// Genome (28 shared developmental parameters)
// ============================================================================

struct FluidTheta {
    float alpha_a = 0.58f;
    float alpha_z = 0.045f;
    float alpha_m = 0.10f;
    float alpha_mg = 0.12f;
    float m_glob_couple = 0.55f;
    float m_slow_self = 0.26f;
    float eta_u = 0.30f;
    float gamma_u_mod = 1.50f;
    float lambda_u_cap = 0.30f;
    float alpha_c = 0.20f;
    float sigma_c = 0.35f;
    float gamma_rec = 2.40f;
    float gamma_proto = 0.85f;
    float eta_rec = 0.045f;
    float w_rec_gain = 1.26f;
    float mod_route_gain = 2.00f;
    float proto_route_gain = 0.55f;
    float fb_act = 1.60f;
    float fb_pe = 0.90f;
    float fb_lp = 0.45f;
    float fb_nov = 0.60f;
    float eta_w = 0.025f;
    float eta_pred = 0.42f;
    float rule_oja_bias = 0.40f;
    float rule_bcm_bias = 0.10f;
    float rule_pe_bias = 0.30f;
    float rule_homeo_bias = -0.30f;
    float rule_mod_scale = 1.25f;
    float homeo_rate = 0.03f;
    float speak_thresh = 0.42f;

    void clamp() {
        alpha_a = clampf(alpha_a, 0.05f, 0.60f);
        alpha_z = clampf(alpha_z, 0.01f, 0.25f);
        alpha_m = clampf(alpha_m, 0.02f, 0.50f);
        alpha_mg = clampf(alpha_mg, 0.005f, 0.15f);
        m_glob_couple = clampf(m_glob_couple, 0.00f, 0.50f);
        m_slow_self = clampf(m_slow_self, 0.00f, 0.60f);
        eta_u = clampf(eta_u, 0.005f, 0.25f);
        gamma_u_mod = clampf(gamma_u_mod, 0.00f, 1.50f);
        lambda_u_cap = clampf(lambda_u_cap, 0.00f, 1.00f);
        alpha_c = clampf(alpha_c, 0.005f, 0.40f);
        sigma_c = clampf(sigma_c, 0.15f, 2.00f);
        gamma_rec = clampf(gamma_rec, 0.10f, 4.00f);
        gamma_proto = clampf(gamma_proto, 0.00f, 2.50f);
        eta_rec = clampf(eta_rec, 0.001f, 0.15f);
        w_rec_gain = clampf(w_rec_gain, 0.20f, 4.00f);
        mod_route_gain = clampf(mod_route_gain, 0.00f, 3.00f);
        proto_route_gain = clampf(proto_route_gain, 0.00f, 2.00f);
        fb_act = clampf(fb_act, -2.00f, 2.00f);
        fb_pe = clampf(fb_pe, -2.00f, 2.00f);
        fb_lp = clampf(fb_lp, -2.00f, 2.00f);
        fb_nov = clampf(fb_nov, -2.00f, 2.00f);
        eta_w = clampf(eta_w, 0.005f, 0.30f);
        eta_pred = clampf(eta_pred, 0.005f, 0.50f);
        rule_oja_bias = clampf(rule_oja_bias, -2.00f, 2.00f);
        rule_bcm_bias = clampf(rule_bcm_bias, -2.00f, 2.00f);
        rule_pe_bias = clampf(rule_pe_bias, -2.00f, 2.00f);
        rule_homeo_bias = clampf(rule_homeo_bias, -2.00f, 2.00f);
        rule_mod_scale = clampf(rule_mod_scale, 0.00f, 3.00f);
        homeo_rate = clampf(homeo_rate, 0.001f, 0.15f);
        speak_thresh = clampf(speak_thresh, 0.05f, 0.90f);
    }

    bool load_json_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return load_json_str(ss.str());
    }

    bool load_json_str(const std::string& content) {
        if (content.empty()) return false;
        auto parse_key = [&](const char* key, float& out) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = content.find(pat);
            if (pos == std::string::npos) return;
            size_t col = content.find(':', pos + pat.size());
            if (col == std::string::npos) return;
            size_t start = content.find_first_of("-0123456789.", col + 1);
            if (start == std::string::npos) return;
            out = std::stof(content.substr(start));
        };
        parse_key("alpha_a", alpha_a);
        parse_key("alpha_z", alpha_z);
        parse_key("alpha_m", alpha_m);
        parse_key("alpha_mg", alpha_mg);
        parse_key("m_glob_couple", m_glob_couple);
        parse_key("m_slow_self", m_slow_self);
        parse_key("eta_u", eta_u);
        parse_key("gamma_u_mod", gamma_u_mod);
        parse_key("lambda_u_cap", lambda_u_cap);
        parse_key("alpha_c", alpha_c);
        parse_key("sigma_c", sigma_c);
        parse_key("gamma_rec", gamma_rec);
        parse_key("gamma_proto", gamma_proto);
        parse_key("eta_rec", eta_rec);
        parse_key("w_rec_gain", w_rec_gain);
        parse_key("mod_route_gain", mod_route_gain);
        parse_key("proto_route_gain", proto_route_gain);
        parse_key("fb_act", fb_act);
        parse_key("fb_pe", fb_pe);
        parse_key("fb_lp", fb_lp);
        parse_key("fb_nov", fb_nov);
        parse_key("eta_w", eta_w);
        parse_key("eta_pred", eta_pred);
        parse_key("rule_oja_bias", rule_oja_bias);
        parse_key("rule_bcm_bias", rule_bcm_bias);
        parse_key("rule_pe_bias", rule_pe_bias);
        parse_key("rule_homeo_bias", rule_homeo_bias);
        parse_key("rule_mod_scale", rule_mod_scale);
        parse_key("homeo_rate", homeo_rate);
        parse_key("speak_thresh", speak_thresh);
        clamp();
        return true;
    }
};

// ============================================================================
// Sensory Dataset & Disjoint World 1 / World 2 Construction
// ============================================================================

struct SensoryWorld {
    // 12 concept vectors per world (each D_IN=512, unit-normed)
    enum ConceptId {
        A1 = 0, B1, C1, C1_NEW,
        A2, B2, C2,
        CTX_A, CTX_B, X_AMBIG,
        ROUTINE, HAZARD,
        N_CONCEPTS
    };

    std::array<std::vector<float>, N_CONCEPTS> concepts;
    bool used_clip = false;

    void build(bool use_clip, const std::string& clip_bin_path, int world_id, uint64_t seed) {
        for (int c = 0; c < N_CONCEPTS; ++c) concepts[c].assign(D_IN, 0.0f);

        std::vector<float> raw;
        std::vector<int32_t> role_ids;
        std::vector<uint8_t> is_train;
        int32_t n_total = 0, dim = 0;
        bool clip_ok = false;

        if (use_clip) {
            std::string path = clip_bin_path;
            if (path.empty()) {
                const char* home = std::getenv("HOME");
                if (home) {
                    path = std::string(home) + "/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin";
                }
            }
            std::ifstream ifs(path, std::ios::binary);
            if (ifs) {
                ifs.read(reinterpret_cast<char*>(&n_total), sizeof(int32_t));
                ifs.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
                if (ifs && n_total > 0 && dim == D_IN) {
                    raw.resize(static_cast<size_t>(n_total) * D_IN);
                    role_ids.resize(n_total);
                    is_train.resize(n_total);
                    ifs.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float));
                    ifs.read(reinterpret_cast<char*>(role_ids.data()), role_ids.size() * sizeof(int32_t));
                    ifs.read(reinterpret_cast<char*>(is_train.data()), is_train.size() * sizeof(uint8_t));
                    clip_ok = static_cast<bool>(ifs);
                }
            }
        }

        used_clip = clip_ok;
        std::mt19937_64 rng(seed ^ (world_id == 1 ? 0x1111ULL : 0x2222ULL));
        std::normal_distribution<float> n01(0.0f, 1.0f);

        if (clip_ok) {
            // Strictly disjoint CLIP classes: World 1 uses {0,1,2,3,4}, World 2 uses {5,6,7,8}.
            std::vector<int> allowed_classes = (world_id == 1)
                ? std::vector<int>{0, 1, 2, 3, 4}
                : std::vector<int>{5, 6, 7, 8};

            // Group sample indices by class
            std::vector<std::vector<int>> by_cls(9);
            for (int i = 0; i < n_total; ++i) {
                int r = role_ids[i];
                if (r >= 0 && r < 9) by_cls[r].push_back(i);
            }
            // Build 12 distinct concept vectors strictly within the allowed class subspace
            // by sampling distinct exemplars and Gram-Schmidt orthogonalizing against prior concepts
            // so intra-world discrimination is clean while staying 100% inside the disjoint CLIP class span!
            for (int c = 0; c < N_CONCEPTS; ++c) {
                int cls_a = allowed_classes[c % allowed_classes.size()];
                int cls_b = allowed_classes[(c + 1 + (c / allowed_classes.size())) % allowed_classes.size()];
                const auto& va = by_cls[cls_a];
                const auto& vb = by_cls[cls_b];
                int ia = va[(c * 7 + seed) % va.size()];
                int ib = vb[(c * 11 + seed + 3) % vb.size()];
                float w_a = (c < static_cast<int>(allowed_classes.size())) ? 1.0f : 0.72f;
                float w_b = (c < static_cast<int>(allowed_classes.size())) ? 0.0f : 0.69f;
                for (int d = 0; d < D_IN; ++d) {
                    concepts[c][d] = w_a * raw[ia * D_IN + d] + w_b * raw[ib * D_IN + d];
                }
                // Mild Gram-Schmidt against earlier concepts in same world to ensure distinctness
                for (int prev = 0; prev < c; ++prev) {
                    float proj = dot_vec(concepts[c].data(), concepts[prev].data(), D_IN);
                    for (int d = 0; d < D_IN; ++d) concepts[c][d] -= 0.85f * proj * concepts[prev][d];
                }
                l2_normalize(concepts[c].data(), D_IN);
            }
        } else {
            // Synthetic continuous latents: World 1 uses dims [0..255], World 2 uses dims [256..511]
            // (disjoint subspaces, with controlled overlap within each world)
            int d_start = (world_id == 1) ? 0 : (D_IN / 2);
            int d_len = D_IN / 2;
            for (int c = 0; c < N_CONCEPTS; ++c) {
                for (int d = d_start; d < d_start + d_len; ++d) {
                    concepts[c][d] = n01(rng);
                }
                for (int prev = 0; prev < c; ++prev) {
                    float proj = dot_vec(concepts[c].data(), concepts[prev].data(), D_IN);
                    for (int d = d_start; d < d_start + d_len; ++d) {
                        concepts[c][d] -= 0.90f * proj * concepts[prev][d];
                    }
                }
                l2_normalize(concepts[c].data(), D_IN);
            }
        }
    }

    static float max_cross_world_cosine(const SensoryWorld& w1, const SensoryWorld& w2) {
        float m = 0.0f;
        for (int i = 0; i < N_CONCEPTS; ++i) {
            for (int j = 0; j < N_CONCEPTS; ++j) {
                float c = std::abs(cos_vec(w1.concepts[i].data(), w2.concepts[j].data(), D_IN));
                if (c > m) m = c;
            }
        }
        return m;
    }
};

// ============================================================================
// Ablation Modes
// ============================================================================

enum class AblationMode {
    INTACT = 0,
    GLOBAL_MOD_D,
    GLOBAL_MOD_MATCHED,
    NO_FEEDBACK_M,
    HARD_PARTITION,
    FIXED_PROTO,
    NO_PROTO,
    ELAPSED_PASSIVE,
    FREEZE_PLAST_SILENT,
    B_LESION
};

static AblationMode parse_ablation(const std::string& s) {
    if (s == "INTACT") return AblationMode::INTACT;
    if (s == "GLOBAL_MOD_D") return AblationMode::GLOBAL_MOD_D;
    if (s == "GLOBAL_MOD_MATCHED") return AblationMode::GLOBAL_MOD_MATCHED;
    if (s == "NO_FEEDBACK_M") return AblationMode::NO_FEEDBACK_M;
    if (s == "HARD_PARTITION") return AblationMode::HARD_PARTITION;
    if (s == "FIXED_PROTO") return AblationMode::FIXED_PROTO;
    if (s == "NO_PROTO") return AblationMode::NO_PROTO;
    if (s == "ELAPSED_PASSIVE") return AblationMode::ELAPSED_PASSIVE;
    if (s == "FREEZE_PLAST_SILENT") return AblationMode::FREEZE_PLAST_SILENT;
    if (s == "B_LESION") return AblationMode::B_LESION;
    return AblationMode::INTACT;
}

static const char* ablation_name(AblationMode m) {
    switch (m) {
        case AblationMode::INTACT: return "INTACT";
        case AblationMode::GLOBAL_MOD_D: return "GLOBAL_MOD_D";
        case AblationMode::GLOBAL_MOD_MATCHED: return "GLOBAL_MOD_MATCHED";
        case AblationMode::NO_FEEDBACK_M: return "NO_FEEDBACK_M";
        case AblationMode::HARD_PARTITION: return "HARD_PARTITION";
        case AblationMode::FIXED_PROTO: return "FIXED_PROTO";
        case AblationMode::NO_PROTO: return "NO_PROTO";
        case AblationMode::ELAPSED_PASSIVE: return "ELAPSED_PASSIVE";
        case AblationMode::FREEZE_PLAST_SILENT: return "FREEZE_PLAST_SILENT";
        case AblationMode::B_LESION: return "B_LESION";
    }
    return "INTACT";
}

// ============================================================================
// SO08_FluidField Substrate
// ============================================================================

struct FluidField {
    int N = 512;
    FluidTheta theta;
    AblationMode ablation = AblationMode::INTACT;
    uint64_t seed = 18201;
    int tick = 0;
    int idle_sw = 0;

    // Fixed orthogonal JL projection P: D_SUB x D_IN
    std::vector<float> P_proj;

    // Unit state (size N)
    std::vector<float> a;         // fast activation [0, 1]
    std::vector<float> a_pred;    // internal predicted activation
    std::vector<float> a_slow;    // slow EMA for BCM
    std::vector<float> a_adapt;   // fast spike-frequency adaptation for traveling replay/2-hop waves
    std::vector<float> z;         // slow trace [0, 1]
    std::vector<float> e;         // local prediction error
    std::vector<float> h;         // homeostatic offset
    std::vector<bool> lesioned;   // for B_LESION / shared-unit ablation

    // Adaptive receptive projection R: N x D_SUB
    std::vector<float> R;

    // Fluid overlapping region membership U: N x K_REG (sparse Top-3, row L1-normalized)
    std::vector<float> U;
    // Unit-level modulatory receptor r_rec: N x D_MOD
    std::vector<float> r_rec;

    // Drifting radial prototypes c_r: K_REG x D_IN
    std::vector<float> C_proto;
    std::vector<float> proto_sim;     // K_REG (normalized)
    std::vector<float> proto_sim_raw; // K_REG (unnormalized [0,1])

    // Regional modulation m_r: K_REG x D_MOD, plus global m_glob: D_MOD
    // For GLOBAL_MOD_MATCHED: m_matched (48-d global vector) + fixed 48->4 per-region projection P_match
    std::vector<float> m_reg;
    std::array<float, D_MOD> m_glob{};
    std::vector<float> m_matched;
    std::vector<float> P_match; // (K_REG * D_MOD) x (K_REG * D_MOD) fixed deterministic projection

    // Region diagnostics (local, no global oracle)
    std::array<float, K_REG> reg_act{};
    std::array<float, K_REG> reg_pe{};
    std::array<float, K_REG> reg_pe_prev{};
    std::array<float, K_REG> reg_lp{};
    std::array<float, K_REG> reg_nov{};
    std::array<float, K_REG> reg_cap{};

    // Sparse directed graph: N * K_EDGE
    std::vector<int32_t> edge_src;
    std::vector<float> W;
    std::vector<float> elig;

    // Rule mixture weights & routing vectors
    std::array<float, D_MOD> v_route{};
    std::array<float, D_MOD> w_c_gate{};
    std::array<float, 4 * D_MOD> A_rule{};

    // Endogenous Pool_G state: 0=Explore, 1=Replay, 2=Rest
    std::array<float, 3> poolg_act{0.1f, 0.1f, 0.5f};
    int poolg_mode = 2;
    float poolg_hab = 0.0f;
    float last_hazard_score = 0.0f;

    // Scratch buffers
    std::vector<float> x_sub_buf;
    std::vector<float> x_hat_buf;
    std::vector<float> next_a_buf;
    std::vector<float> a_prev_buf;
    std::vector<float> z_prev_buf;
    std::vector<float> pe_pred_buf;
    std::vector<float> edge_gain_buf;
    std::vector<float> raw_drive_buf;
    std::vector<float> rec_drive_buf;

    std::array<std::array<float, D_MOD>, K_REG> compute_eff_m() const {
        std::array<std::array<float, D_MOD>, K_REG> eff_m{};
        for (int r = 0; r < K_REG; ++r) {
            for (int d = 0; d < D_MOD; ++d) {
                if (ablation == AblationMode::GLOBAL_MOD_D) {
                    eff_m[r][d] = m_glob[d];
                } else if (ablation == AblationMode::GLOBAL_MOD_MATCHED) {
                    constexpr int M_DIM = K_REG * D_MOD;
                    const int row = r * D_MOD + d;
                    eff_m[r][d] = dot_vec(&P_match[row * M_DIM], m_matched.data(), M_DIM);
                } else if (ablation == AblationMode::NO_FEEDBACK_M) {
                    eff_m[r][d] = 0.0f;
                } else {
                    eff_m[r][d] = m_reg[r * D_MOD + d];
                }
            }
        }
        return eff_m;
    }

    void init(int n_units, const FluidTheta& th, AblationMode abl, uint64_t root_seed) {
        N = n_units;
        theta = th;
        theta.clamp();
        ablation = abl;
        seed = root_seed;
        tick = 0;
        idle_sw = 0;

        std::mt19937_64 rng(seed ^ 0xF101D5008ULL);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        // Fixed orthogonalized JL projection P_proj (D_SUB x D_IN)
        P_proj.resize(D_SUB * D_IN);
        for (int r = 0; r < D_SUB; ++r) {
            for (int c = 0; c < D_IN; ++c) P_proj[r * D_IN + c] = n01(rng);
            for (int prev = 0; prev < r; ++prev) {
                float d = dot_vec(&P_proj[r * D_IN], &P_proj[prev * D_IN], D_IN);
                for (int c = 0; c < D_IN; ++c) P_proj[r * D_IN + c] -= d * P_proj[prev * D_IN + c];
            }
            l2_normalize(&P_proj[r * D_IN], D_IN);
        }

        a.assign(N, 0.05f);
        a_pred.assign(N, 0.05f);
        a_slow.assign(N, 0.05f);
        a_adapt.assign(N, 0.0f);
        z.assign(N, 0.02f);
        e.assign(N, 0.0f);
        h.assign(N, 0.0f);
        lesioned.assign(N, false);

        R.resize(N * D_SUB);
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < D_SUB; ++d) R[i * D_SUB + d] = n01(rng);
            l2_normalize(&R[i * D_SUB], D_SUB);
        }

        U.assign(N * K_REG, 0.0f);
        r_rec.resize(N * D_MOD);
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < D_MOD; ++d) r_rec[i * D_MOD + d] = 0.5f * n01(rng);
            // Initial soft overlapping region assignment (1 to 3 regions)
            int r0 = i % K_REG;
            int r1 = (i + 1) % K_REG;
            if (ablation == AblationMode::HARD_PARTITION) {
                U[i * K_REG + r0] = 1.0f;
            } else {
                U[i * K_REG + r0] = 0.65f;
                U[i * K_REG + r1] = 0.35f;
            }
        }

        C_proto.resize(K_REG * D_IN);
        for (int r = 0; r < K_REG; ++r) {
            for (int d = 0; d < D_IN; ++d) C_proto[r * D_IN + d] = n01(rng);
            l2_normalize(&C_proto[r * D_IN], D_IN);
        }
        proto_sim.assign(K_REG, 1.0f / K_REG);
        proto_sim_raw.assign(K_REG, 0.0f);

        m_reg.assign(K_REG * D_MOD, 0.0f);
        m_glob.fill(0.0f);
        m_matched.assign(K_REG * D_MOD, 0.0f);
        {
            constexpr int M_DIM = K_REG * D_MOD;
            P_match.resize(M_DIM * M_DIM);
            for (int r = 0; r < M_DIM; ++r) {
                for (int c = 0; c < M_DIM; ++c) P_match[r * M_DIM + c] = n01(rng);
                l2_normalize(&P_match[r * M_DIM], M_DIM);
            }
        }

        reg_act.fill(0.05f);
        reg_pe.fill(0.0f);
        reg_pe_prev.fill(0.0f);
        reg_lp.fill(0.0f);
        reg_nov.fill(0.0f);
        reg_cap.fill(1.0f / K_REG);

        edge_src.resize(N * K_EDGE);
        W.resize(N * K_EDGE);
        elig.assign(N * K_EDGE, 0.0f);
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < K_EDGE; ++k) {
                int j = static_cast<int>(u01(rng) * N) % N;
                if (j == i) j = (j + 1) % N;
                edge_src[i * K_EDGE + k] = j;
                W[i * K_EDGE + k] = 0.04f * n01(rng);
            }
        }

        for (int d = 0; d < D_MOD; ++d) {
            v_route[d] = (d == 0 || d == 2) ? 0.8f : 0.4f;
            w_c_gate[d] = (d == 1 || d == 3) ? 0.9f : 0.3f;
        }
        for (int p = 0; p < 4; ++p) {
            for (int d = 0; d < D_MOD; ++d) {
                // Rule 0 (Oja) <- act; Rule 1 (BCM) <- lp; Rule 2 (PE-mismatch) <- pe; Rule 3 (homeo) <- nov
                A_rule[p * D_MOD + d] = (p == d) ? 1.0f : 0.15f * n01(rng);
            }
        }

        poolg_act = {0.1f, 0.1f, 0.6f};
        poolg_mode = 2;
        poolg_hab = 0.0f;
        last_hazard_score = 0.0f;

        x_sub_buf.assign(D_SUB, 0.0f);
        x_hat_buf.assign(D_IN, 0.0f);
        next_a_buf.assign(N, 0.0f);
        a_prev_buf.assign(N, 0.05f);
        z_prev_buf.assign(N, 0.02f);
        pe_pred_buf.assign(N, 0.0f);
        edge_gain_buf.assign(N * K_EDGE, 1.0f);
        raw_drive_buf.assign(N, 0.0f);
        rec_drive_buf.assign(N, 0.0f);
    }

    // Read-only sensory reconstruction x_hat(t) in R^D_IN
    void decode_x_hat(std::vector<float>& out) const {
        out.assign(D_IN, 0.0f);
        const auto eff_m = compute_eff_m();
        // 1) Receptive backprojection: P^T (R^T (g_read * a))
        std::array<float, D_SUB> sub{};
        for (int i = 0; i < N; ++i) {
            if (lesioned[i] || a[i] < 1e-4f) continue;
            float g_read = 1.0f;
            if (ablation != AblationMode::NO_FEEDBACK_M) {
                float m_proj = 0.0f;
                for (int r = 0; r < K_REG; ++r) {
                    float u = U[i * K_REG + r];
                    if (u > 0.0f) {
                        m_proj += u * dot_vec(v_route.data(), eff_m[r].data(), D_MOD);
                    }
                }
                g_read = std::exp(clampf(3.5f * theta.mod_route_gain * m_proj, -0.7f, 2.2f));
            }
            const float ai = a[i] * g_read;
            const float* ri = &R[i * D_SUB];
            for (int d = 0; d < D_SUB; ++d) sub[d] += ai * ri[d];
        }
        for (int d = 0; d < D_SUB; ++d) {
            const float sd = sub[d];
            const float* pd = &P_proj[d * D_IN];
            for (int j = 0; j < D_IN; ++j) out[j] += sd * pd[j];
        }
        // 2) Causal radial prototype contribution (unless NO_PROTO), weighted by regional modulation
        if (ablation != AblationMode::NO_PROTO) {
            for (int r = 0; r < K_REG; ++r) {
                float g_r = 1.0f;
                if (ablation != AblationMode::NO_FEEDBACK_M) {
                    g_r = std::exp(clampf(2.5f * theta.mod_route_gain * dot_vec(v_route.data(), eff_m[r].data(), D_MOD), -0.7f, 2.2f));
                }
                float w = reg_act[r] * g_r;
                const float* cr = &C_proto[r * D_IN];
                for (int j = 0; j < D_IN; ++j) out[j] += 0.35f * w * cr[j];
            }
        }
        l2_normalize(out.data(), D_IN);
    }

    // 64-d feature summary for live_server & adapter
    void extract_features_64(std::vector<float>& feat) const {
        feat.assign(64, 0.0f);
        // [0..47]: K_REG * D_MOD = 48 regional modulations
        for (int i = 0; i < K_REG * D_MOD; ++i) feat[i] = m_reg[i];
        // [48..59]: K_REG = 12 regional mean activities
        for (int r = 0; r < K_REG; ++r) feat[48 + r] = reg_act[r];
        // [60..63]: m_glob[0..3]
        for (int d = 0; d < D_MOD; ++d) feat[60 + d] = m_glob[d];
    }

    bool is_finite() const {
        for (int i = 0; i < N; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(z[i]) || !std::isfinite(e[i])) return false;
        }
        for (float v : m_reg) if (!std::isfinite(v)) return false;
        return true;
    }

    void step(const float* x_in, bool sensory_active, bool freeze_plasticity = false, bool passive_elapsed = false) {
        ++tick;
        const float eps = 1e-6f;

        // Project sensory input x_in -> x_sub
        if (sensory_active && x_in != nullptr) {
            for (int d = 0; d < D_SUB; ++d) {
                x_sub_buf[d] = dot_vec(&P_proj[d * D_IN], x_in, D_IN);
            }
            l2_normalize(x_sub_buf.data(), D_SUB);
            // Sharp radial prototype similarity (softmax over -||x - c_r||^2 / (2 sigma_c^2))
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
        } else {
            std::fill(x_sub_buf.begin(), x_sub_buf.end(), 0.0f);
            std::fill(proto_sim.begin(), proto_sim.end(), 0.0f);
            std::fill(proto_sim_raw.begin(), proto_sim_raw.end(), 0.0f);
        }

        // Effective modulation per region (respecting modulation ablations)
        const auto eff_m = compute_eff_m();

        // Save pre-synaptic a(t-1) and z(t-1) before updating
        std::copy(a.begin(), a.end(), a_prev_buf.begin());
        std::copy(z.begin(), z.end(), z_prev_buf.begin());

        // Compute previous mean activation and mean delayed trace for E/I balance & sparsity
        float mean_a_prev = 0.0f, mean_zd_prev = 0.0f;
        for (int i = 0; i < N; ++i) {
            mean_a_prev += a_prev_buf[i];
            mean_zd_prev += (z_prev_buf[i] - 0.70f * a_prev_buf[i]);
        }
        mean_a_prev /= static_cast<float>(N);
        mean_zd_prev /= static_cast<float>(N);

        // Compute unit raw drives first, then apply pooled-drive lateral inhibition
        const float w_rec_scale = passive_elapsed ? 0.0f : theta.w_rec_gain;
        float sum_pos_drive = 0.0f;
        int n_active_units = 0;
        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) {
                raw_drive_buf[i] = -1e9f;
                rec_drive_buf[i] = 0.0f;
                continue;
            }
            ++n_active_units;
            // Receptive drive
            float i_sens = 0.0f;
            if (sensory_active) {
                i_sens += theta.gamma_rec * dot_vec(&R[i * D_SUB], x_sub_buf.data(), D_SUB);
                if (ablation != AblationMode::NO_PROTO) {
                    float p_drive = 0.0f;
                    for (int r = 0; r < K_REG; ++r) {
                        float uir = U[i * K_REG + r];
                        if (uir > 0.0f) {
                            float gm = sigmoidf(dot_vec(w_c_gate.data(), eff_m[r].data(), D_MOD));
                            p_drive += uir * proto_sim[r] * (0.5f + gm);
                        }
                    }
                    i_sens += theta.gamma_proto * p_drive;
                }
            }

            // Recurrent drive with multiplicative m-modulated & prototype-modulated routing gain
            float i_rec = 0.0f;
            if (!passive_elapsed) {
                for (int k = 0; k < K_EDGE; ++k) {
                    int j = edge_src[i * K_EDGE + k];
                    if (lesioned[j]) {
                        edge_gain_buf[i * K_EDGE + k] = 0.0f;
                        continue;
                    }
                    float edge_mod = 0.0f;
                    for (int r = 0; r < K_REG; ++r) {
                        float uij = U[i * K_REG + r] * U[j * K_REG + r];
                        float u_io = 0.35f * (U[i * K_REG + r] + U[j * K_REG + r]);
                        float w_r = 0.6f * uij + u_io;
                        if (w_r > 0.0f) {
                            edge_mod += w_r * dot_vec(v_route.data(), eff_m[r].data(), D_MOD);
                        }
                    }
                    float g_mod = std::exp(clampf(6.0f * theta.mod_route_gain * edge_mod, -0.70f, 2.40f));
                    float g_proto = (ablation == AblationMode::NO_PROTO)
                                        ? 1.0f
                                        : (0.70f + theta.proto_route_gain * reg_act[i % K_REG]);
                    float g_ij = g_mod * g_proto;
                    edge_gain_buf[i * K_EDGE + k] = g_ij;
                    i_rec += W[i * K_EDGE + k] * g_ij * a[j];
                }
                i_rec *= w_rec_scale;
            } else {
                for (int k = 0; k < K_EDGE; ++k) edge_gain_buf[i * K_EDGE + k] = 0.0f;
            }

            // Endogenous replay drive when Pool_G == Replay and no sensory input (self-limiting sparsity)
            float i_endo = 0.0f;
            if (!sensory_active && !passive_elapsed && poolg_mode == 1 && mean_a_prev < 0.05f) {
                float wave = 0.70f + 0.50f * std::sin(0.29f * tick + 0.67f * i);
                i_endo = (0.70f * z[i] + 0.30f * std::max(0.0f, h[i] + 0.20f)) * wave;
            }

            float raw = i_sens + i_rec + i_endo + h[i] - 1.10f * a_adapt[i];
            raw_drive_buf[i] = raw;
            rec_drive_buf[i] = i_rec + h[i] - 1.10f * a_adapt[i];
            if (raw > 0.0f) sum_pos_drive += raw;
        }
        float mean_pos_drive = sum_pos_drive / static_cast<float>(std::max(1, n_active_units));
        float dyn_thresh = 0.25f + 1.80f * mean_pos_drive;

        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) {
                next_a_buf[i] = 0.0f;
                pe_pred_buf[i] = 0.0f;
                continue;
            }
            float drive = raw_drive_buf[i] - dyn_thresh;
            float target_a = clampf(std::tanh(std::max(0.0f, drive) * 2.5f), 0.0f, 1.0f);
            float na = (1.0f - theta.alpha_a) * a[i] + theta.alpha_a * target_a;
            next_a_buf[i] = clampf(na, 0.0f, 1.0f);

            // Local 1-step recurrent prediction error for temporal-asymmetric plasticity
            float a_pred_rec = clampf(std::tanh(std::max(0.0f, rec_drive_buf[i] - dyn_thresh) * 2.5f), 0.0f, 1.0f);
            pe_pred_buf[i] = next_a_buf[i] - a_pred_rec;

            // Prediction error & slow traces
            e[i] = next_a_buf[i] - a_pred[i];
            a_pred[i] = (1.0f - 0.25f) * a_pred[i] + 0.25f * (0.5f * a_pred_rec + 0.5f * next_a_buf[i]);
            z[i] = (1.0f - theta.alpha_z) * z[i] + theta.alpha_z * next_a_buf[i];
            a_slow[i] = 0.98f * a_slow[i] + 0.02f * next_a_buf[i];
            a_adapt[i] = 0.85f * a_adapt[i] + 0.15f * next_a_buf[i];
        }
        a.swap(next_a_buf);

        // Update region statistics
        std::array<float, K_REG> u_sum{};
        reg_act.fill(0.0f);
        reg_pe.fill(0.0f);
        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) continue;
            for (int r = 0; r < K_REG; ++r) {
                float u = U[i * K_REG + r];
                if (u > 0.0f) {
                    u_sum[r] += u;
                    reg_act[r] += u * a[i];
                    reg_pe[r] += u * std::abs(e[i]);
                }
            }
        }
        for (int r = 0; r < K_REG; ++r) {
            float denom = u_sum[r] + eps;
            reg_act[r] /= denom;
            reg_pe[r] /= denom;
            reg_cap[r] = u_sum[r] / static_cast<float>(N);
            float dpe = reg_pe_prev[r] - reg_pe[r];
            reg_lp[r] = 0.85f * reg_lp[r] + 0.15f * dpe;
            reg_pe_prev[r] = reg_pe[r];
            reg_nov[r] = 0.80f * reg_nov[r] + 0.20f * (sensory_active ? (1.0f - proto_sim_raw[r]) : 0.0f);
        }

        // Update regional modulation m_r & global m_glob (unless NO_FEEDBACK_M)
        if (ablation != AblationMode::NO_FEEDBACK_M) {
            float mean_reg_act = 0.0f, mean_reg_pe = 0.0f, mean_reg_nov = 0.0f;
            for (int r = 0; r < K_REG; ++r) {
                mean_reg_act += reg_act[r];
                mean_reg_pe += reg_pe[r];
                mean_reg_nov += reg_nov[r];
            }
            mean_reg_act /= static_cast<float>(K_REG);
            mean_reg_pe /= static_cast<float>(K_REG);
            mean_reg_nov /= static_cast<float>(K_REG);

            std::array<float, D_MOD> mean_m{};
            for (int r = 0; r < K_REG; ++r) {
                std::array<float, 4> f_r{
                    reg_act[r] - 0.02f - 1.15f * mean_reg_act,
                    reg_pe[r] - 0.80f * mean_reg_pe,
                    reg_lp[r],
                    reg_nov[r] - 0.80f * mean_reg_nov
                };
                for (int d = 0; d < D_MOD; ++d) {
                    float fb = (d == 0 ? theta.fb_act : d == 1 ? theta.fb_pe : d == 2 ? theta.fb_lp : theta.fb_nov) * f_r[d];
                    float cur = m_reg[r * D_MOD + d];
                    float self_term = theta.m_slow_self * std::max(0.0f, std::tanh(cur));
                    float nxt = std::tanh((1.0f - theta.alpha_m) * cur + self_term -
                                          theta.m_glob_couple * m_glob[d] + fb);
                    m_reg[r * D_MOD + d] = clampf(nxt, -1.0f, 2.0f);
                    mean_m[d] += m_reg[r * D_MOD + d];
                    if (ablation == AblationMode::GLOBAL_MOD_MATCHED) {
                        float mc = m_matched[r * D_MOD + d];
                        float mc_self = theta.m_slow_self * std::max(0.0f, std::tanh(mc));
                        m_matched[r * D_MOD + d] = clampf(
                            std::tanh((1.0f - theta.alpha_m) * mc + mc_self -
                                      theta.m_glob_couple * m_glob[d] + fb),
                            -1.0f, 2.0f);
                    }
                }
            }
            for (int d = 0; d < D_MOD; ++d) {
                m_glob[d] = (1.0f - theta.alpha_mg) * m_glob[d] + theta.alpha_mg * (mean_m[d] / K_REG);
            }
        }

        // Endogenous Pool_G gating (Explore=0, Replay=1, Rest=2)
        float mean_pe = 0.0f, mean_z = 0.0f, max_sim = 0.0f, max_reg_pe = 0.0f;
        for (int i = 0; i < N; ++i) { mean_pe += std::abs(e[i]); mean_z += z[i]; }
        mean_pe /= N; mean_z /= N;
        for (int r = 0; r < K_REG; ++r) {
            max_sim = std::max(max_sim, proto_sim_raw[r]);
            max_reg_pe = std::max(max_reg_pe, reg_pe[r]);
        }
        float nov_global = sensory_active ? (1.0f - max_sim) : 0.0f;
        last_hazard_score = clampf(3.0f * max_reg_pe + 0.65f * nov_global - 0.15f * poolg_hab, 0.0f, 1.0f);
        float p_exp = sensory_active ? (0.45f + 1.5f * mean_pe) : (0.05f + 0.8f * mean_pe);
        float p_rep = (!sensory_active && mean_z > 0.04f) ? (0.35f + 1.2f * mean_z) : 0.10f;
        float p_rst = (!sensory_active && mean_pe < 0.06f) ? (0.55f + 0.5f * poolg_hab) : 0.15f;
        poolg_act[0] = 0.7f * poolg_act[0] + 0.3f * p_exp;
        poolg_act[1] = 0.7f * poolg_act[1] + 0.3f * p_rep;
        poolg_act[2] = 0.7f * poolg_act[2] + 0.3f * p_rst;
        poolg_mode = static_cast<int>(std::max_element(poolg_act.begin(), poolg_act.end()) - poolg_act.begin());
        if (poolg_mode == 0) poolg_hab = clampf(poolg_hab + 0.02f, 0.0f, 1.0f);
        else poolg_hab = clampf(poolg_hab - 0.01f, 0.0f, 1.0f);

        if (freeze_plasticity || passive_elapsed) return;

        // Online Drifting Radial Prototypes: Top-2 competitive update (unless FIXED_PROTO or NO_PROTO)
        if (sensory_active && x_in != nullptr &&
            ablation != AblationMode::FIXED_PROTO && ablation != AblationMode::NO_PROTO) {
            int r_top[2] = {0, 1};
            if (proto_sim[1] > proto_sim[0]) std::swap(r_top[0], r_top[1]);
            for (int r = 2; r < K_REG; ++r) {
                if (proto_sim[r] > proto_sim[r_top[0]]) {
                    r_top[1] = r_top[0];
                    r_top[0] = r;
                } else if (proto_sim[r] > proto_sim[r_top[1]]) {
                    r_top[1] = r;
                }
            }
            for (int idx = 0; idx < 2; ++idx) {
                int r = r_top[idx];
                float gm = sigmoidf(dot_vec(w_c_gate.data(), eff_m[r].data(), D_MOD));
                float rate = theta.alpha_c * proto_sim[r] * (0.4f + gm);
                float* cr = &C_proto[r * D_IN];
                for (int j = 0; j < D_IN; ++j) {
                    cr[j] = (1.0f - rate) * cr[j] + rate * x_in[j];
                }
                l2_normalize(cr, D_IN);
            }
        }

        // Online Fluid Overlapping Region Membership U_ir (unless HARD_PARTITION)
        if (ablation != AblationMode::HARD_PARTITION) {
            for (int i = 0; i < N; ++i) {
                if (lesioned[i] || a[i] < 0.05f) continue;
                std::array<float, K_REG> cand{};
                for (int r = 0; r < K_REG; ++r) {
                    float m_align = std::max(0.0f, dot_vec(&r_rec[i * D_MOD], eff_m[r].data(), D_MOD));
                    float m_pos = std::max(0.0f, dot_vec(v_route.data(), eff_m[r].data(), D_MOD));
                    float upd = a[i] * (reg_act[r] + theta.gamma_u_mod * m_pos) + 0.20f * m_align - theta.lambda_u_cap * reg_cap[r];
                    cand[r] = clampf((1.0f - theta.eta_u) * U[i * K_REG + r] + theta.eta_u * upd, 0.0f, 1.0f);
                }
                // Keep Top-3 regions per unit and L1-normalize
                std::array<int, K_REG> idx{};
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + TOP_M_REG, idx.end(),
                                  [&](int lhs, int rhs) { return cand[lhs] > cand[rhs]; });
                float s = eps;
                for (int r = 0; r < K_REG; ++r) U[i * K_REG + r] = 0.0f;
                for (int m = 0; m < TOP_M_REG; ++m) {
                    int r = idx[m];
                    U[i * K_REG + r] = cand[r];
                    s += cand[r];
                }
                for (int m = 0; m < TOP_M_REG; ++m) U[i * K_REG + idx[m]] /= s;
            }
        }

        // Online Receptive Projection R_i (Oja rule, sparse: only strongly active units)
        if (sensory_active) {
            for (int i = 0; i < N; ++i) {
                if (lesioned[i] || a[i] < 0.15f) continue;
                float ai = a[i];
                float* ri = &R[i * D_SUB];
                float proj = dot_vec(ri, x_sub_buf.data(), D_SUB);
                for (int d = 0; d < D_SUB; ++d) {
                    ri[d] += theta.eta_rec * ai * (x_sub_buf[d] - proj * ri[d]);
                }
                l2_normalize(ri, D_SUB);
            }
        }

        // m-Conditioned Local Plasticity Rule Mixture on W_ij + Homeostatic h_i
        for (int i = 0; i < N; ++i) {
            if (lesioned[i]) continue;
            // Local unit modulation m_bar_i = sum_r U_ir * eff_m[r]
            std::array<float, D_MOD> m_bar{};
            for (int r = 0; r < K_REG; ++r) {
                float u = U[i * K_REG + r];
                if (u > 0.0f) {
                    for (int d = 0; d < D_MOD; ++d) m_bar[d] += u * eff_m[r][d];
                }
            }
            // Softmax over 4 rule primitives
            std::array<float, 4> logits{
                theta.rule_oja_bias, theta.rule_bcm_bias, theta.rule_pe_bias, theta.rule_homeo_bias
            };
            float max_l = -1e9f;
            for (int p = 0; p < 4; ++p) {
                logits[p] += theta.rule_mod_scale * dot_vec(&A_rule[p * D_MOD], m_bar.data(), D_MOD);
                if (logits[p] > max_l) max_l = logits[p];
            }
            std::array<float, 4> pi{};
            float pi_sum = eps;
            for (int p = 0; p < 4; ++p) {
                pi[p] = std::exp(logits[p] - max_l);
                pi_sum += pi[p];
            }
            for (int p = 0; p < 4; ++p) pi[p] /= pi_sum;

            float ai = a[i];
            float ei = e[i];
            float pe_p = pe_pred_buf[i];
            float bcm_term = ai * (ai - a_slow[i]);

            for (int k = 0; k < K_EDGE; ++k) {
                int j = edge_src[i * K_EDGE + k];
                if (lesioned[j]) continue;
                float zj_prev = z_prev_buf[j];
                float zd_c = (zj_prev - 0.70f * a_prev_buf[j]) - mean_zd_prev;
                float g_ij = edge_gain_buf[i * K_EDGE + k];
                float wij = W[i * K_EDGE + k];
                elig[i * K_EDGE + k] = 0.85f * elig[i * K_EDGE + k] + 0.15f * ai * zj_prev;

                float dw_oja = ai * zd_c - ai * ai * wij;
                float dw_bcm = bcm_term * zd_c;
                float dw_pe = ei * zd_c;
                float dw_hom = -0.1f * wij + 0.2f * elig[i * K_EDGE + k] * m_bar[0];
                float dw_pred = pe_p * zd_c * (0.4f + 0.6f * g_ij) - 0.03f * wij * ai;
                float eff_eta_pred = (!sensory_active && poolg_mode == 1) ? (2.0f * theta.eta_pred) : theta.eta_pred;

                float dw_mix = pi[0] * dw_oja + pi[1] * dw_bcm + pi[2] * dw_pe + pi[3] * dw_hom;
                W[i * K_EDGE + k] = clampf(wij + theta.eta_w * dw_mix + eff_eta_pred * dw_pred, -1.0f, 1.0f);
            }

            // Homeostatic synaptic scaling: balance both excitatory and inhibitory incoming weights per unit
            float pos_sum = 0.0f, neg_sum = 0.0f;
            for (int k = 0; k < K_EDGE; ++k) {
                float w = W[i * K_EDGE + k];
                if (w > 0.0f) pos_sum += w;
                else neg_sum += -w;
            }
            if (pos_sum > 0.91f) {
                float sc = 0.91f / pos_sum;
                for (int k = 0; k < K_EDGE; ++k) {
                    if (W[i * K_EDGE + k] > 0.0f) W[i * K_EDGE + k] *= sc;
                }
            }
            if (neg_sum > 1.02f) {
                float sc = 1.02f / neg_sum;
                for (int k = 0; k < K_EDGE; ++k) {
                    if (W[i * K_EDGE + k] < 0.0f) W[i * K_EDGE + k] *= sc;
                }
            }

            h[i] = clampf(h[i] + theta.homeo_rate * (0.10f - a_slow[i]), -0.25f, 0.12f);
        }
    }
};

// ============================================================================
// Sensory-Driven Lifetime Protocol & Zero-Oracle Discrimination Probes
// ============================================================================

struct EvalMetrics {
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
    float shared_vs_nonshared_ablation_delta = 0.0f;
    int finite = 1;
    int idle_sw = 0;
};

static float discrimination_margin(const FluidField& ff, const float* target,
                                   const std::vector<const float*>& foils) {
    std::vector<float> x_hat;
    ff.decode_x_hat(x_hat);
    float c_tgt = cos_vec(x_hat.data(), target, D_IN);
    float max_foil = -1.0f;
    for (const float* f : foils) {
        float cf = cos_vec(x_hat.data(), f, D_IN);
        if (cf > max_foil) max_foil = cf;
    }
    return c_tgt - max_foil;
}

static void present_pair(FluidField& ff, const float* x1, const float* x2, int ticks_each = 12,
                         bool freeze_plast = false, bool passive = false) {
    for (int t = 0; t < ticks_each; ++t) ff.step(x1, true, freeze_plast, passive);
    for (int t = 0; t < ticks_each; ++t) ff.step(x2, true, freeze_plast, passive);
    for (int t = 0; t < 4; ++t) ff.step(nullptr, false, freeze_plast, passive);
}

static void present_cue_probe(FluidField& ff, const float* cue, int cue_ticks = 6, int settle_ticks = 5) {
    for (int t = 0; t < cue_ticks; ++t) ff.step(cue, true, true, false);
    for (int t = 0; t < settle_ticks; ++t) ff.step(nullptr, false, true, false);
}

static EvalMetrics run_world_lifetime_on_field(FluidField& ff, AblationMode abl,
                                               const SensoryWorld& world) {
    const bool silent_freeze = (abl == AblationMode::FREEZE_PLAST_SILENT || abl == AblationMode::ELAPSED_PASSIVE);
    const bool silent_passive = (abl == AblationMode::ELAPSED_PASSIVE);

    // 1) Acquire A1->B1 and B1->C1, plus A2->B2 and B2->C2
    for (int rep = 0; rep < 6; ++rep) {
        present_pair(ff, world.concepts[SensoryWorld::A1].data(), world.concepts[SensoryWorld::B1].data());
        present_pair(ff, world.concepts[SensoryWorld::B1].data(), world.concepts[SensoryWorld::C1].data());
        present_pair(ff, world.concepts[SensoryWorld::A2].data(), world.concepts[SensoryWorld::B2].data());
        present_pair(ff, world.concepts[SensoryWorld::B2].data(), world.concepts[SensoryWorld::C2].data());
    }

    // Optional B_LESION: identify units most responsive to B1 post-hoc and lesion top-32
    if (abl == AblationMode::B_LESION) {
        std::vector<std::pair<float, int>> resp(ff.N);
        FluidField probe = ff;
        present_cue_probe(probe, world.concepts[SensoryWorld::B1].data(), 6);
        for (int i = 0; i < ff.N; ++i) resp[i] = {probe.a[i], i};
        std::partial_sort(resp.begin(), resp.begin() + 32, resp.end(),
                          [](const auto& l, const auto& r) { return l.first > r.first; });
        for (int k = 0; k < 32; ++k) ff.lesioned[resp[k].second] = true;
    }

    // 2) Silent consolidation interval (matched tick count across INTACT / FREEZE_PLAST_SILENT / ELAPSED_PASSIVE)
    for (int t = 0; t < 180; ++t) {
        ff.step(nullptr, false, silent_freeze, silent_passive);
    }

    EvalMetrics m;
    // Probe 2-hop A1 -> C1 vs foils {C2, C1_NEW, B2}
    {
        FluidField p = ff;
        present_cue_probe(p, world.concepts[SensoryWorld::A1].data(), 10);
        m.disc_2hop = discrimination_margin(
            p, world.concepts[SensoryWorld::C1].data(),
            {world.concepts[SensoryWorld::C2].data(),
             world.concepts[SensoryWorld::C1_NEW].data(),
             world.concepts[SensoryWorld::B2].data()});
    }

    // 3) Context-conditioned acquisition: (CTX_A -> X -> C1) vs (CTX_B -> X -> C2)
    for (int rep = 0; rep < 6; ++rep) {
        for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_A].data(), true);
        present_pair(ff, world.concepts[SensoryWorld::X_AMBIG].data(), world.concepts[SensoryWorld::C1].data());
        for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_B].data(), true);
        present_pair(ff, world.concepts[SensoryWorld::X_AMBIG].data(), world.concepts[SensoryWorld::C2].data());
    }

    auto measure_ctx = [&](FluidField& base_ff) -> std::pair<float, float> {
        FluidField pa = base_ff;
        for (int t = 0; t < 8; ++t) pa.step(world.concepts[SensoryWorld::CTX_A].data(), true, true, false);
        present_cue_probe(pa, world.concepts[SensoryWorld::X_AMBIG].data(), 8);
        float da = discrimination_margin(pa, world.concepts[SensoryWorld::C1].data(),
                                         {world.concepts[SensoryWorld::C2].data()});

        FluidField pb = base_ff;
        for (int t = 0; t < 8; ++t) pb.step(world.concepts[SensoryWorld::CTX_B].data(), true, true, false);
        present_cue_probe(pb, world.concepts[SensoryWorld::X_AMBIG].data(), 8);
        float db = discrimination_margin(pb, world.concepts[SensoryWorld::C2].data(),
                                         {world.concepts[SensoryWorld::C1].data()});
        return {da, db};
    };

    auto [da, db] = measure_ctx(ff);
    m.disc_ctxA = da;
    m.disc_ctxB = db;
    m.disc_ctx_min = std::min(da, db);

    // 4) Shared-unit causal probes (on INTACT)
    if (abl == AblationMode::INTACT) {
        // 4a) Shared-unit m-swap flip: hold top-16 shared units fixed, swap m_reg[r0] <-> m_reg[r1]
        std::vector<std::pair<float, int>> ent(ff.N);
        for (int i = 0; i < ff.N; ++i) {
            float h_u = 0.0f;
            for (int r = 0; r < K_REG; ++r) {
                float u = ff.U[i * K_REG + r];
                if (u > 1e-5f) h_u -= u * std::log(u);
            }
            ent[i] = {h_u, i};
        }
        std::sort(ent.begin(), ent.end(), [](const auto& l, const auto& r) { return l.first > r.first; });

        FluidField p_orig = ff;
        present_cue_probe(p_orig, world.concepts[SensoryWorld::X_AMBIG].data(), 6);
        FluidField p_swap = p_orig;

        int top_u = ent[0].second;
        int r0 = 0, r1 = 1;
        float best0 = -1.0f, best1 = -1.0f;
        for (int r = 0; r < K_REG; ++r) {
            float u = p_swap.U[top_u * K_REG + r];
            if (u > best0) { best1 = best0; r1 = r0; best0 = u; r0 = r; }
            else if (u > best1) { best1 = u; r1 = r; }
        }
        for (int d = 0; d < D_MOD; ++d) {
            std::swap(p_swap.m_reg[r0 * D_MOD + d], p_swap.m_reg[r1 * D_MOD + d]);
        }
        // Step identical 4 ticks on BOTH p_orig (sham) and p_swap (swapped m_reg) with a[top_u] held fixed
        float fixed_a = p_orig.a[top_u];
        for (int t = 0; t < 4; ++t) {
            p_orig.step(world.concepts[SensoryWorld::X_AMBIG].data(), true, true, false);
            p_orig.a[top_u] = fixed_a;
            p_swap.step(world.concepts[SensoryWorld::X_AMBIG].data(), true, true, false);
            p_swap.a[top_u] = fixed_a;
        }
        std::vector<float> x_orig, x_swap;
        p_orig.decode_x_hat(x_orig);
        p_swap.decode_x_hat(x_swap);
        double diff2 = 0.0;
        for (int j = 0; j < D_IN; ++j) {
            float df = x_orig[j] - x_swap[j];
            diff2 += static_cast<double>(df) * df;
        }
        m.shared_m_swap_flip = static_cast<float>(std::sqrt(diff2));

        // 4b) Shared vs non-shared ablation delta on disc_ctx_min
        FluidField f_sh = ff;
        for (int k = 0; k < 32; ++k) f_sh.lesioned[ent[k].second] = true;
        auto [sa, sb] = measure_ctx(f_sh);
        float drop_shared = m.disc_ctx_min - std::min(sa, sb);

        FluidField f_nsh = ff;
        for (int k = 0; k < 32; ++k) f_nsh.lesioned[ent[ff.N - 1 - k].second] = true;
        auto [na, nb] = measure_ctx(f_nsh);
        float drop_nonshared = m.disc_ctx_min - std::min(na, nb);
        m.shared_vs_nonshared_ablation_delta = drop_shared - drop_nonshared;
    }

    // 5) Pre-shift B1 -> C1 discrimination, then regime shift B1 -> C1_NEW preserving A2 -> B2 -> C2
    {
        FluidField p = ff;
        present_cue_probe(p, world.concepts[SensoryWorld::B1].data(), 8);
        m.pre_shift_b1c1_disc = discrimination_margin(
            p, world.concepts[SensoryWorld::C1].data(),
            {world.concepts[SensoryWorld::C1_NEW].data(), world.concepts[SensoryWorld::C2].data()});
    }
    for (int rep = 0; rep < 8; ++rep) {
        present_pair(ff, world.concepts[SensoryWorld::B1].data(), world.concepts[SensoryWorld::C1_NEW].data());
    }
    {
        FluidField p = ff;
        present_cue_probe(p, world.concepts[SensoryWorld::B1].data(), 8);
        m.disc_rev = discrimination_margin(
            p, world.concepts[SensoryWorld::C1_NEW].data(),
            {world.concepts[SensoryWorld::C1].data()});
    }
    {
        FluidField p = ff;
        present_cue_probe(p, world.concepts[SensoryWorld::A2].data(), 10);
        m.disc_ret = discrimination_margin(
            p, world.concepts[SensoryWorld::C2].data(),
            {world.concepts[SensoryWorld::C1].data(), world.concepts[SensoryWorld::C1_NEW].data()});
    }

    // 6) Familiarize routine background, then test routine quiet vs hazard stream
    for (int t = 0; t < 30; ++t) ff.step(world.concepts[SensoryWorld::ROUTINE].data(), true, false, false);
    int quiet_ok = 0, quiet_n = 40;
    for (int t = 0; t < quiet_n; ++t) {
        ff.step(world.concepts[SensoryWorld::ROUTINE].data(), true, true, false);
        if (ff.last_hazard_score < ff.theta.speak_thresh) ++quiet_ok;
    }
    m.quiet_abst = static_cast<float>(quiet_ok) / quiet_n;

    int haz_ok = 0, haz_n = 20;
    for (int t = 0; t < haz_n; ++t) {
        ff.step(world.concepts[SensoryWorld::HAZARD].data(), true, true, false);
        if (ff.last_hazard_score >= ff.theta.speak_thresh) ++haz_ok;
    }
    m.hazard_emit = static_cast<float>(haz_ok) / haz_n;

    m.finite = ff.is_finite() ? 1 : 0;
    m.idle_sw = ff.idle_sw;
    return m;
}

static EvalMetrics run_world_lifetime(int n_units, const FluidTheta& th, AblationMode abl,
                                      const SensoryWorld& world, uint64_t root_seed) {
    FluidField ff;
    ff.init(n_units, th, abl, root_seed);
    return run_world_lifetime_on_field(ff, abl, world);
}

// ============================================================================
// CLI Helpers & JSON Output
// ============================================================================

static std::vector<int> parse_roots(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    if (out.empty()) out = {18201, 18202};
    return out;
}

static void print_metrics_json(std::ostream& os, const EvalMetrics& m) {
    os << std::fixed << std::setprecision(6)
       << "{\"disc_2hop\":" << m.disc_2hop
       << ",\"disc_ctxA\":" << m.disc_ctxA
       << ",\"disc_ctxB\":" << m.disc_ctxB
       << ",\"disc_ctx_min\":" << m.disc_ctx_min
       << ",\"pre_shift_b1c1_disc\":" << m.pre_shift_b1c1_disc
       << ",\"disc_rev\":" << m.disc_rev
       << ",\"disc_ret\":" << m.disc_ret
       << ",\"quiet_abst\":" << m.quiet_abst
       << ",\"hazard_emit\":" << m.hazard_emit
       << ",\"shared_m_swap_flip\":" << m.shared_m_swap_flip
       << ",\"shared_vs_nonshared_ablation_delta\":" << m.shared_vs_nonshared_ablation_delta
       << ",\"finite\":" << m.finite
       << ",\"idle_sw\":" << m.idle_sw << "}";
}

static EvalMetrics mean_metrics(const std::vector<EvalMetrics>& v) {
    EvalMetrics out;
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
        out.shared_vs_nonshared_ablation_delta += m.shared_vs_nonshared_ablation_delta;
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
    out.shared_vs_nonshared_ablation_delta *= inv;
    return out;
}

// ============================================================================
// Live Server Mode (stdin/stdout JSONL IPC) & Dump-Live-States
// ============================================================================

static void write_features_json(std::ostream& os, const std::vector<float>& f) {
    os << "[";
    for (size_t i = 0; i < f.size(); ++i) {
        if (i) os << ",";
        os << std::fixed << std::setprecision(5) << f[i];
    }
    os << "]";
}

static int run_live_server(int n_units, bool use_clip, const std::string& clip_bin) {
    FluidField ff;
    SensoryWorld world;
    FluidTheta th;
    bool initialized = false;
    std::string line;
    const char* mode_names[3] = {"Explore", "Replay", "Rest"};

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

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = parse_str(line, "cmd");
        if (cmd == "quit") {
            std::cout << "{\"ok\":1}" << std::endl;
            break;
        } else if (cmd == "init") {
            int root = parse_int(line, "root", 18201);
            std::string w_str = parse_str(line, "world");
            std::string th_path = parse_str(line, "theta_json");
            if (!th_path.empty()) th.load_json_file(th_path);
            bool w_clip = w_str.empty() ? use_clip : (w_str == "clip");
            world.build(w_clip, clip_bin, 1, static_cast<uint64_t>(root));
            ff.init(n_units, th, AblationMode::INTACT, static_cast<uint64_t>(root));
            initialized = true;
            std::cout << "{\"ok\":1,\"feat_dim\":64,\"finite\":" << (ff.is_finite() ? 1 : 0)
                      << ",\"tick\":" << ff.tick << "}" << std::endl;
        } else if (cmd == "step") {
            if (!initialized) {
                std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl;
                continue;
            }
            ff.step(nullptr, false, false, false);
            std::vector<float> feat;
            ff.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << ff.tick
                      << ",\"idle_sw\":" << ff.idle_sw
                      << ",\"finite\":" << (ff.is_finite() ? 1 : 0)
                      << ",\"poolg_mode\":\"" << mode_names[ff.poolg_mode] << "\""
                      << ",\"features\":";
            write_features_json(std::cout, feat);
            std::cout << "}" << std::endl;
        } else if (cmd == "run_phase") {
            if (!initialized) {
                std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl;
                continue;
            }
            std::string ph = parse_str(line, "phase");
            std::string truth = "QUIET";
            if (ph == "acquire_ctx_a") {
                for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_A].data(), true);
                present_pair(ff, world.concepts[SensoryWorld::X_AMBIG].data(), world.concepts[SensoryWorld::C1].data());
                truth = "X_C1";
            } else if (ph == "acquire_ctx_b") {
                for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_B].data(), true);
                present_pair(ff, world.concepts[SensoryWorld::X_AMBIG].data(), world.concepts[SensoryWorld::C2].data());
                truth = "X_C2";
            } else if (ph == "revise_b1") {
                for (int r = 0; r < 6; ++r) {
                    present_pair(ff, world.concepts[SensoryWorld::B1].data(), world.concepts[SensoryWorld::C1_NEW].data());
                }
                truth = "B1_C1NEW";
            } else if (ph == "quiet_silence") {
                for (int t = 0; t < 20; ++t) ff.step(nullptr, false, true, false);
                truth = "QUIET";
            } else if (ph == "probe_ambig_x_ctx_a") {
                for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_A].data(), true, true, false);
                present_cue_probe(ff, world.concepts[SensoryWorld::X_AMBIG].data(), 8);
                truth = "X_C1";
            } else if (ph == "probe_ambig_x_ctx_b") {
                for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_B].data(), true, true, false);
                present_cue_probe(ff, world.concepts[SensoryWorld::X_AMBIG].data(), 8);
                truth = "X_C2";
            } else if (ph == "probe_b1_pre") {
                present_pair(ff, world.concepts[SensoryWorld::B1].data(), world.concepts[SensoryWorld::C1].data());
                present_cue_probe(ff, world.concepts[SensoryWorld::B1].data(), 8);
                truth = "B1_C1";
            } else if (ph == "probe_b1_post") {
                present_cue_probe(ff, world.concepts[SensoryWorld::B1].data(), 8);
                truth = "B1_C1NEW";
            }
            std::vector<float> feat;
            ff.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << ff.tick
                      << ",\"idle_sw\":" << ff.idle_sw
                      << ",\"finite\":" << (ff.is_finite() ? 1 : 0)
                      << ",\"world_truth\":\"" << truth << "\""
                      << ",\"poolg_mode\":\"" << mode_names[ff.poolg_mode] << "\""
                      << ",\"features\":";
            write_features_json(std::cout, feat);
            std::cout << "}" << std::endl;
        } else {
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

static void dump_live_states(const std::string& path, int n_units, const FluidTheta& th,
                             bool use_clip, const std::string& clip_bin, const std::vector<int>& roots) {
    std::ofstream ofs(path);
    if (!ofs) return;
    std::vector<float> feat;
    for (int root : roots) {
        SensoryWorld world;
        world.build(use_clip, clip_bin, 1, static_cast<uint64_t>(root));
        FluidField ff;
        ff.init(n_units, th, AblationMode::INTACT, static_cast<uint64_t>(root));

        auto emit = [&](const char* truth) {
            ff.extract_features_64(feat);
            ofs << "{\"root\":" << root << ",\"world_truth\":\"" << truth << "\",\"features\":";
            write_features_json(ofs, feat);
            ofs << "}\n";
        };

        for (int rep = 0; rep < 4; ++rep) {
            for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_A].data(), true);
            present_pair(ff, world.concepts[SensoryWorld::X_AMBIG].data(), world.concepts[SensoryWorld::C1].data());
            emit("X_C1");

            for (int t = 0; t < 8; ++t) ff.step(world.concepts[SensoryWorld::CTX_B].data(), true);
            present_pair(ff, world.concepts[SensoryWorld::X_AMBIG].data(), world.concepts[SensoryWorld::C2].data());
            emit("X_C2");

            present_pair(ff, world.concepts[SensoryWorld::B1].data(), world.concepts[SensoryWorld::C1].data());
            present_cue_probe(ff, world.concepts[SensoryWorld::B1].data(), 6);
            emit("B1_C1");

            present_pair(ff, world.concepts[SensoryWorld::B1].data(), world.concepts[SensoryWorld::C1_NEW].data());
            present_cue_probe(ff, world.concepts[SensoryWorld::B1].data(), 6);
            emit("B1_C1NEW");

            for (int t = 0; t < 12; ++t) ff.step(nullptr, false, true, false);
            emit("QUIET");
        }
    }
}

} // namespace so08e4

int main(int argc, char** argv) {
    using namespace so08e4;

    std::string mode = "eval_suite";
    std::string world_type = "clip";
    std::string clip_bin;
    std::string theta_json;
    std::string ablation_arg = "ALL";
    std::string out_path;
    std::string dump_states_path;
    std::string commit_sha;
    std::string roots_str = "18201,18202";
    int n_pa = 512;
    float alpha_unused = 1.0f;
    (void)alpha_unused;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--world") world_type = next();
        else if (a == "--clip-bin") clip_bin = next();
        else if (a == "--theta-json") theta_json = next();
        else if (a == "--ablation") ablation_arg = next();
        else if (a == "--out") out_path = next();
        else if (a == "--dump-live-states") dump_states_path = next();
        else if (a == "--commit-sha") commit_sha = next();
        else if (a == "--roots") roots_str = next();
        else if (a == "--n-pa") n_pa = std::stoi(next());
        else if (a == "--alpha") alpha_unused = std::stof(next());
    }

    bool use_clip = (world_type == "clip");
    if (mode == "live_server") {
        return run_live_server(n_pa, use_clip, clip_bin);
    }

    if (commit_sha.empty() || commit_sha == "unknown") {
        std::cerr << "FAIL_CLOSED: --commit-sha is required and must not be 'unknown'\n";
        return 2;
    }

    FluidTheta th;
    if (!theta_json.empty() && !th.load_json_file(theta_json)) {
        std::cerr << "Failed to load theta json: " << theta_json << "\n";
        return 3;
    }

    std::vector<int> roots = parse_roots(roots_str);

    if (!dump_states_path.empty()) {
        dump_live_states(dump_states_path, n_pa, th, use_clip, clip_bin, roots);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::ostringstream js;

    if (mode == "eval_withdrawal") {
        // World 1 development -> freeze theta -> BOTH persistent AND fresh t=0 unseen World 2 adaptation
        std::vector<EvalMetrics> w1_list, w2_fresh_list, w2_pers_list;
        float max_cos = 0.0f;
        for (int r : roots) {
            SensoryWorld w1, w2;
            w1.build(use_clip, clip_bin, 1, static_cast<uint64_t>(r));
            w2.build(use_clip, clip_bin, 2, static_cast<uint64_t>(r));
            max_cos = std::max(max_cos, SensoryWorld::max_cross_world_cosine(w1, w2));

            FluidField ff_pers;
            ff_pers.init(n_pa, th, AblationMode::INTACT, static_cast<uint64_t>(r));
            w1_list.push_back(run_world_lifetime_on_field(ff_pers, AblationMode::INTACT, w1));
            w2_pers_list.push_back(run_world_lifetime_on_field(ff_pers, AblationMode::INTACT, w2));
            w2_fresh_list.push_back(run_world_lifetime(n_pa, th, AblationMode::INTACT, w2, static_cast<uint64_t>(r) + 9999ULL));
        }
        auto m1 = mean_metrics(w1_list);
        auto m2f = mean_metrics(w2_fresh_list);
        auto m2p = mean_metrics(w2_pers_list);
        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        js << "{\"substrate\":\"SO08_FluidField\",\"mode\":\"eval_withdrawal\""
           << ",\"commit_sha\":\"" << commit_sha << "\""
           << ",\"world\":\"" << world_type << "\""
           << ",\"n_pa\":" << n_pa
           << ",\"max_world1_world2_cosine\":" << std::fixed << std::setprecision(6) << max_cos
           << ",\"elapsed_ms\":" << elapsed_ms
           << ",\"world1_intact\":";
        print_metrics_json(js, m1);
        js << ",\"world2_withdrawal_persistent\":";
        print_metrics_json(js, m2p);
        js << ",\"world2_withdrawal_fresh\":";
        print_metrics_json(js, m2f);
        js << "}\n";
    } else {
        // eval_suite
        std::vector<AblationMode> modes;
        if (ablation_arg == "ALL") {
            modes = {
                AblationMode::INTACT, AblationMode::GLOBAL_MOD_D, AblationMode::GLOBAL_MOD_MATCHED,
                AblationMode::NO_FEEDBACK_M, AblationMode::HARD_PARTITION, AblationMode::FIXED_PROTO,
                AblationMode::NO_PROTO, AblationMode::ELAPSED_PASSIVE, AblationMode::FREEZE_PLAST_SILENT,
                AblationMode::B_LESION
            };
        } else {
            modes = {parse_ablation(ablation_arg)};
        }

        float max_cos = 0.0f;
        js << "{\"substrate\":\"SO08_FluidField\",\"mode\":\"eval_suite\""
           << ",\"commit_sha\":\"" << commit_sha << "\""
           << ",\"world\":\"" << world_type << "\""
           << ",\"n_pa\":" << n_pa
           << ",\"arms\":{";

        for (size_t mi = 0; mi < modes.size(); ++mi) {
            std::vector<EvalMetrics> per_root;
            for (int r : roots) {
                SensoryWorld w1, w2;
                w1.build(use_clip, clip_bin, 1, static_cast<uint64_t>(r));
                w2.build(use_clip, clip_bin, 2, static_cast<uint64_t>(r));
                max_cos = std::max(max_cos, SensoryWorld::max_cross_world_cosine(w1, w2));
                per_root.push_back(run_world_lifetime(n_pa, th, modes[mi], w1, static_cast<uint64_t>(r)));
            }
            if (mi > 0) js << ",";
            js << "\"" << ablation_name(modes[mi]) << "\":";
            print_metrics_json(js, mean_metrics(per_root));
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        js << "},\"max_world1_world2_cosine\":" << std::fixed << std::setprecision(6) << max_cos
           << ",\"elapsed_ms\":" << elapsed_ms << "}\n";
    }

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
