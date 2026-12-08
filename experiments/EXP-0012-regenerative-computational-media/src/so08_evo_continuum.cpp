#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int N_NODES = 4096;
constexpr int K_REC = 48;
constexpr int D_MOD = 8; // 4 fast (0..3) + 4 slow (4..7)
constexpr int ENS_SIZE = 48;
constexpr int K_WTA = 256;
constexpr int N_POOLS = 36;
constexpr int FEAT_DIM_DUMP = 96;
constexpr int CONT_PROJ_DIM = 512;

enum class Ensemble : int {
    CUE_X = 0,
    CTXA_CUE = 1,
    CTXB_CUE = 2,
    A1 = 3,
    B1 = 4,
    C1 = 5,
    C1_NEW = 6,
    A2 = 7,
    B2 = 8,
    C2 = 9,
    A3 = 10,
    B3 = 11,
    C3 = 12,
    ROUTINE_R = 13,
    COUNT = 14
};

inline int ens_start(Ensemble e) { return static_cast<int>(e) * ENS_SIZE; }
inline double clip(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

static std::string get_commit_sha() {
    std::string sha = "unknown";
    FILE* fp = popen("git rev-parse --short HEAD 2>/dev/null", "r");
    if (fp) {
        char buf[64];
        if (fgets(buf, sizeof(buf), fp)) {
            sha = buf;
            while (!sha.empty() && (sha.back() == '\n' || sha.back() == '\r')) sha.pop_back();
        }
        pclose(fp);
    }
    return sha;
}

// ============================================================================
// 18-Parameter Shared RuleGenome
// ============================================================================

struct RuleGenome {
    double alpha_efast   = 0.16;
    double alpha_eslow   = 0.030;
    double alpha_m_fast  = 0.28;
    double alpha_m_slow  = 0.065;
    double m_slow_self   = 0.96;
    double mod_gain_scale= 1.25;
    double eta_p_ctx     = 0.009;
    double eta_r_adapt   = 0.032;
    double eta_hebb      = 0.070;
    double eta_oja       = 1.15;
    double eta_mod_fast  = 0.85;
    double eta_mod_slow  = 0.70;
    double eta_reconsol  = 0.95;
    double pe_reconsol_th= 0.022;
    double homeo_rate    = 0.025;
    double comp_leak     = 0.16;
    double poolg_hab     = 0.015;
    double speak_margin  = 0.032;

    void clamp() {
        alpha_efast    = clip(alpha_efast,    0.01,  0.60);
        alpha_eslow    = clip(alpha_eslow,    0.002, 0.20);
        alpha_m_fast   = clip(alpha_m_fast,   0.05,  0.75);
        alpha_m_slow   = clip(alpha_m_slow,   0.005, 0.30);
        m_slow_self    = clip(m_slow_self,    0.00,  1.35);
        mod_gain_scale = clip(mod_gain_scale, 0.10,  3.00);
        eta_p_ctx      = clip(eta_p_ctx,      0.00,  0.06);
        eta_r_adapt    = clip(eta_r_adapt,    0.00,  0.12);
        eta_hebb       = clip(eta_hebb,       0.005, 0.25);
        eta_oja        = clip(eta_oja,        0.10,  3.00);
        eta_mod_fast   = clip(eta_mod_fast,   0.00,  4.00);
        eta_mod_slow   = clip(eta_mod_slow,   0.00,  4.00);
        eta_reconsol   = clip(eta_reconsol,   0.00,  3.00);
        pe_reconsol_th = clip(pe_reconsol_th, 0.005, 0.20);
        homeo_rate     = clip(homeo_rate,     0.001, 0.15);
        comp_leak      = clip(comp_leak,      0.00,  0.60);
        poolg_hab      = clip(poolg_hab,      0.001, 0.08);
        speak_margin   = clip(speak_margin,   0.005, 0.15);
    }

    static RuleGenome from_preset(const std::string& name) {
        RuleGenome g;
        if (name == "hand_default") {
            // defaults already set
        } else if (name == "compmod_fixed") {
            g.mod_gain_scale = 1.40;
            g.eta_p_ctx = 0.0;
            g.eta_r_adapt = 0.0;
            g.eta_reconsol = 0.0;
            g.comp_leak = 0.15;
            g.m_slow_self = 0.0;
        } else if (name.rfind("random_seed_", 0) == 0) {
            uint64_t seed = std::stoull(name.substr(12));
            std::mt19937_64 rng(seed);
            auto uni = [&](double lo, double hi) {
                return std::uniform_real_distribution<double>(lo, hi)(rng);
            };
            g.alpha_efast    = uni(0.04, 0.40);
            g.alpha_eslow    = uni(0.005, 0.10);
            g.alpha_m_fast   = uni(0.10, 0.55);
            g.alpha_m_slow   = uni(0.01, 0.18);
            g.m_slow_self    = uni(0.20, 1.25);
            g.mod_gain_scale = uni(0.40, 2.20);
            g.eta_p_ctx      = uni(0.001, 0.03);
            g.eta_r_adapt    = uni(0.005, 0.08);
            g.eta_hebb       = uni(0.02, 0.16);
            g.eta_oja        = uni(0.40, 2.20);
            g.eta_mod_fast   = uni(0.10, 2.50);
            g.eta_mod_slow   = uni(0.10, 2.50);
            g.eta_reconsol   = uni(0.10, 2.20);
            g.pe_reconsol_th = uni(0.008, 0.08);
            g.homeo_rate     = uni(0.005, 0.08);
            g.comp_leak      = uni(0.02, 0.40);
            g.poolg_hab      = uni(0.003, 0.05);
            g.speak_margin   = uni(0.012, 0.08);
        }
        g.clamp();
        return g;
    }

    std::string to_json() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{"
           << "\"alpha_efast\": " << alpha_efast << ", "
           << "\"alpha_eslow\": " << alpha_eslow << ", "
           << "\"alpha_m_fast\": " << alpha_m_fast << ", "
           << "\"alpha_m_slow\": " << alpha_m_slow << ", "
           << "\"m_slow_self\": " << m_slow_self << ", "
           << "\"mod_gain_scale\": " << mod_gain_scale << ", "
           << "\"eta_p_ctx\": " << eta_p_ctx << ", "
           << "\"eta_r_adapt\": " << eta_r_adapt << ", "
           << "\"eta_hebb\": " << eta_hebb << ", "
           << "\"eta_oja\": " << eta_oja << ", "
           << "\"eta_mod_fast\": " << eta_mod_fast << ", "
           << "\"eta_mod_slow\": " << eta_mod_slow << ", "
           << "\"eta_reconsol\": " << eta_reconsol << ", "
           << "\"pe_reconsol_th\": " << pe_reconsol_th << ", "
           << "\"homeo_rate\": " << homeo_rate << ", "
           << "\"comp_leak\": " << comp_leak << ", "
           << "\"poolg_hab\": " << poolg_hab << ", "
           << "\"speak_margin\": " << speak_margin
           << "}";
        return os.str();
    }

    bool load_json(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parse_key = [&](const char* key, double& dst) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = txt.find(pat);
            if (pos == std::string::npos) return;
            pos = txt.find(':', pos + pat.size());
            if (pos == std::string::npos) return;
            char* endp = nullptr;
            double v = std::strtod(txt.c_str() + pos + 1, &endp);
            if (endp != txt.c_str() + pos + 1 && std::isfinite(v)) dst = v;
        };
        parse_key("alpha_efast", alpha_efast);
        parse_key("alpha_eslow", alpha_eslow);
        parse_key("alpha_m_fast", alpha_m_fast);
        parse_key("alpha_m_slow", alpha_m_slow);
        parse_key("m_slow_self", m_slow_self);
        parse_key("mod_gain_scale", mod_gain_scale);
        parse_key("eta_p_ctx", eta_p_ctx);
        parse_key("eta_r_adapt", eta_r_adapt);
        parse_key("eta_hebb", eta_hebb);
        parse_key("eta_oja", eta_oja);
        parse_key("eta_mod_fast", eta_mod_fast);
        parse_key("eta_mod_slow", eta_mod_slow);
        parse_key("eta_reconsol", eta_reconsol);
        parse_key("pe_reconsol_th", pe_reconsol_th);
        parse_key("homeo_rate", homeo_rate);
        parse_key("comp_leak", comp_leak);
        parse_key("poolg_hab", poolg_hab);
        parse_key("speak_margin", speak_margin);
        clamp();
        return true;
    }
};

// ============================================================================
// Multimodal Continuous Sensory Port Dataset (CLIP + Audio ZCA or Fallback)
// ============================================================================

struct ContSensoryDataset {
    bool loaded_from_cache = false;
    int n_total = 0;
    int dim = CONT_PROJ_DIM; // 512
    std::vector<float> vecs; // n_total * dim (L2 normalized)
    std::vector<int32_t> role_ids;
    std::vector<uint8_t> is_train;

    static bool read_zca_bin(const std::string& path, int32_t& out_n, int32_t& out_d,
                             std::vector<float>& vec, std::vector<int32_t>& lbl, std::vector<uint8_t>& tr) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&out_n), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&out_d), sizeof(int32_t));
        if (!ifs || out_n <= 0 || out_d <= 0) return false;
        vec.resize(static_cast<size_t>(out_n) * out_d);
        lbl.resize(out_n);
        tr.resize(out_n);
        ifs.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(lbl.data()), lbl.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(uint8_t));
        return static_cast<bool>(ifs);
    }

    void load_or_fallback(const std::string& clip_bin_path) {
        std::string vpath = clip_bin_path;
        if (vpath.empty()) {
            const char* home = std::getenv("HOME");
            if (home) {
                vpath = std::string(home) + "/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin";
            }
        }
        int32_t n = 0, d = 0;
        std::vector<float> raw;
        if (!vpath.empty() && read_zca_bin(vpath, n, d, raw, role_ids, is_train) && d == CONT_PROJ_DIM) {
            n_total = n;
            dim = d;
            vecs = std::move(raw);
            for (int i = 0; i < n_total; ++i) {
                double norm2 = 1e-12;
                for (int j = 0; j < dim; ++j) norm2 += vecs[i * dim + j] * vecs[i * dim + j];
                float inv = static_cast<float>(1.0 / std::sqrt(norm2));
                for (int j = 0; j < dim; ++j) vecs[i * dim + j] *= inv;
            }
            loaded_from_cache = true;
            return;
        }

        // Deterministic continuous overlapping Gaussian-projected sensory fallback
        loaded_from_cache = false;
        n_total = 270;
        dim = CONT_PROJ_DIM;
        vecs.assign(n_total * dim, 0.0f);
        role_ids.resize(n_total);
        is_train.resize(n_total);
        std::mt19937_64 rng(0x5008C11FULL);
        std::normal_distribution<double> n01(0.0, 1.0);
        std::vector<double> protos(9 * dim, 0.0);
        for (int r = 0; r < 9; ++r) {
            for (int j = 0; j < dim; ++j) protos[r * dim + j] = n01(rng);
        }
        for (int i = 0; i < n_total; ++i) {
            int r = i % 9;
            role_ids[i] = r;
            is_train[i] = (i < 162) ? 1 : 0;
            double norm2 = 1e-12;
            for (int j = 0; j < dim; ++j) {
                double v = 0.78 * protos[r * dim + j] + 0.35 * n01(rng);
                vecs[i * dim + j] = static_cast<float>(v);
                norm2 += v * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(norm2));
            for (int j = 0; j < dim; ++j) vecs[i * dim + j] *= inv;
        }
    }
};

// ============================================================================
// Pool_G: Real Autonomous Silence / Replay / Explore Gating
// ============================================================================

struct PoolG {
    // 0 = Explore, 1 = Replay/Consolidate, 2 = Rest/Quiet
    std::array<double, 3> act{0.15, 0.05, 0.25};
    double hab = 0.0;
    int last_choice = 2;
    bool lesioned = false;

    int step(double pe, double lp, double e_slow_mean, bool sens_active, double poolg_hab_rate, std::mt19937_64& rng) {
        if (lesioned) {
            act = {0.50, 0.0, 0.0};
            last_choice = 0;
            return 0;
        }
        double noise0 = std::normal_distribution<double>(0.0, 0.015)(rng);
        double noise1 = std::normal_distribution<double>(0.0, 0.015)(rng);
        double noise2 = std::normal_distribution<double>(0.0, 0.015)(rng);

        // Habituation builds when active with unreduced error, decays during rest
        if (sens_active && lp < 0.05) {
            hab = clip(hab + poolg_hab_rate * (0.4 + pe * 8.0), 0.0, 1.0);
        } else if (!sens_active) {
            hab = clip(hab - 0.5 * poolg_hab_rate, 0.0, 1.0);
        }

        double d_explore = (sens_active ? 0.45 : 0.05) + 2.2 * pe + 0.8 * std::max(0.0, lp) - 0.55 * hab + noise0;
        double d_replay  = (sens_active ? 0.06 : 0.48) + 1.15 * clip(e_slow_mean * 120.0, 0.0, 1.0) + 0.35 * std::max(0.0, -lp) - 0.40 * hab + noise1;
        double d_rest    = 0.30 + 0.55 * hab - (sens_active ? 0.38 : 0.0) - 1.4 * pe - 0.9 * clip(e_slow_mean * 120.0, 0.0, 1.0) + noise2;

        std::array<double, 3> drv{d_explore, d_replay, d_rest};
        double sum_a = act[0] + act[1] + act[2];
        for (int p = 0; p < 3; ++p) {
            double lat = 0.45 * (sum_a - act[p]);
            double self_e = 0.35 * act[p];
            act[p] = clip(0.65 * act[p] + 0.35 * std::tanh(std::max(0.0, drv[p] + self_e - lat)), 0.0, 1.0);
        }
        int best = 0;
        if (act[1] > act[best]) best = 1;
        if (act[2] > act[best]) best = 2;
        last_choice = best;
        return best;
    }
};

// ============================================================================
// Core Substrate: Medium
// ============================================================================

struct Edge {
    int32_t pre = 0;
    double w_fast = 0.0;
    double w_cons = 0.0;
    double e_fast = 0.0;
    double e_slow = 0.0;
};

enum class ArmType {
    INTACT = 0,
    NO_IDLE = 1,
    SCALAR_MOD = 2,
    SHUFFLED_HIST = 3,
    POOLG_LESION = 4
};

struct Medium {
    uint64_t root = 18001;
    RuleGenome theta;
    ArmType arm = ArmType::INTACT;

    std::mt19937_64 rng;
    std::mt19937_64 shuffle_rng;

    std::vector<double> a, a_prev, a_bar, a_fast, pred, h, reb, fatigue;
    std::vector<Edge> edges;

    std::vector<double> m;        // D_MOD = 8: 0..3 fast, 4..7 slow
    std::vector<double> m_prev;
    std::vector<double> m_ctxA_snap;
    std::vector<double> m_ctxB_snap;

    std::vector<double> r_gain;   // N_NODES * D_MOD
    std::vector<double> r_plast;  // N_NODES * D_MOD
    std::vector<double> p_ctx;    // D_MOD * N_NODES
    std::vector<double> x_ext_ema;

    // Continuous sensory port projection: N_NODES x CONT_PROJ_DIM (sparse 8-per-node for speed)
    std::vector<int32_t> sens_idx; // N_NODES * 8
    std::vector<double> sens_w;    // N_NODES * 8

    PoolG poolg;
    double pe_fast = 0.0;
    double pe_slow = 0.0;
    double last_pe = 0.0;
    double last_lp = 0.0;
    double last_coh = 0.0;

    bool m_frozen = false;
    bool finite_audit = true;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t silent_plast_ticks = 0;

    // PoolG stats
    uint64_t poolg_ticks = 0;
    uint64_t poolg_rest_cnt = 0;
    uint64_t poolg_replay_cnt = 0;
    uint64_t poolg_switch_cnt = 0;
    int prev_poolg_choice = -1;

    Medium() = default;
    Medium(uint64_t seed, const RuleGenome& g) { init(seed, g); }

    void init(uint64_t seed, const RuleGenome& g) {
        root = seed;
        theta = g;
        theta.clamp();
        rng.seed(seed);
        shuffle_rng.seed(seed ^ 0x517cc1b727220a95ULL);

        a.assign(N_NODES, 0.0);
        a_prev.assign(N_NODES, 0.0);
        a_bar.assign(N_NODES, 0.04);
        a_fast.assign(N_NODES, 0.0);
        pred.assign(N_NODES, 0.0);
        h.assign(N_NODES, 0.0);
        reb.assign(N_NODES, 0.0);
        fatigue.assign(N_NODES, 0.0);
        edges.resize(N_NODES * K_REC);

        m.assign(D_MOD, 0.0);
        m_prev.assign(D_MOD, 0.0);
        m_ctxA_snap.assign(D_MOD, 0.0);
        m_ctxB_snap.assign(D_MOD, 0.0);

        r_gain.assign(N_NODES * D_MOD, 0.0);
        r_plast.assign(N_NODES * D_MOD, 0.0);
        p_ctx.assign(D_MOD * N_NODES, 0.0);
        x_ext_ema.assign(N_NODES, 0.0);

        sens_idx.resize(N_NODES * 8);
        sens_w.resize(N_NODES * 8);

        poolg = PoolG{};
        pe_fast = pe_slow = last_pe = last_lp = last_coh = 0.0;
        m_frozen = false;
        finite_audit = true;
        step_count = sensory_writes = silent_plast_ticks = 0;
        poolg_ticks = poolg_rest_cnt = poolg_replay_cnt = poolg_switch_cnt = 0;
        prev_poolg_choice = -1;

        std::normal_distribution<double> norm01(0.0, 1.0);
        std::uniform_real_distribution<double> uni01(0.0, 1.0);

        auto is_pool_a = [](int i) {
            if (i >= ens_start(Ensemble::CTXA_CUE) && i < ens_start(Ensemble::CTXB_CUE)) return true;
            if (i >= ens_start(Ensemble::A1) && i < ens_start(Ensemble::A2)) return true;
            if (i >= 672 && i < 2384) return true;
            return false;
        };
        auto is_pool_b = [](int i) {
            if (i >= ens_start(Ensemble::CTXB_CUE) && i < ens_start(Ensemble::A1)) return true;
            if (i >= ens_start(Ensemble::A2) && i < ens_start(Ensemble::ROUTINE_R)) return true;
            if (i >= 2384) return true;
            return false;
        };

        for (int post = 0; post < N_NODES; ++post) {
            bool pa = is_pool_a(post);
            bool pb = is_pool_b(post);
            for (int k = 0; k < K_REC; ++k) {
                int pre = 0;
                if ((pa || pb) && uni01(rng) < 0.70) {
                    if (pa) {
                        if (uni01(rng) < 0.45) {
                            int r = static_cast<int>(uni01(rng) * (5 * ENS_SIZE));
                            pre = (r < ENS_SIZE)
                                      ? (ens_start(Ensemble::CTXA_CUE) + r)
                                      : (ens_start(Ensemble::A1) + (r - ENS_SIZE));
                        } else {
                            pre = 672 + static_cast<int>(uni01(rng) * (2384 - 672));
                        }
                    } else {
                        if (uni01(rng) < 0.45) {
                            int r = static_cast<int>(uni01(rng) * (7 * ENS_SIZE));
                            pre = (r < ENS_SIZE)
                                      ? (ens_start(Ensemble::CTXB_CUE) + r)
                                      : (ens_start(Ensemble::A2) + (r - ENS_SIZE));
                        } else {
                            pre = 2384 + static_cast<int>(uni01(rng) * (N_NODES - 2384));
                        }
                    }
                    if (pre == post) pre = (post + 1) % N_NODES;
                } else {
                    do {
                        pre = static_cast<int>(uni01(rng) * N_NODES);
                    } while (pre == post);
                }
                if (k < 10 && (pa || pb)) {
                    pre = ens_start(Ensemble::CUE_X) + (post + k) % ENS_SIZE;
                } else if (k >= 10 && k < 16 && (post >= ens_start(Ensemble::C1) && post < ens_start(Ensemble::C1) + ENS_SIZE)) {
                    // Ensure direct A1 -> C1 structural substrate candidates exist for 2-hop consolidation
                    pre = ens_start(Ensemble::A1) + (post + k) % ENS_SIZE;
                } else if (k >= 10 && k < 16 && (post >= ens_start(Ensemble::C2) && post < ens_start(Ensemble::C2) + ENS_SIZE)) {
                    pre = ens_start(Ensemble::A2) + (post + k) % ENS_SIZE;
                } else if (k >= 10 && k < 16 && (post >= ens_start(Ensemble::C3) && post < ens_start(Ensemble::C3) + ENS_SIZE)) {
                    pre = ens_start(Ensemble::A3) + (post + k) % ENS_SIZE;
                }
                Edge& e = edges[post * K_REC + k];
                e.pre = pre;
                e.w_fast = 0.004 * uni01(rng);
                e.w_cons = 0.0;
                e.e_fast = 0.0;
                e.e_slow = 0.0;
            }

            double norm_g = 0.0, norm_p = 0.0;
            for (int d = 0; d < D_MOD; ++d) {
                double vg = norm01(rng);
                double vp = vg * 0.75 + norm01(rng) * 0.45;
                r_gain[post * D_MOD + d] = vg;
                r_plast[post * D_MOD + d] = vp;
                norm_g += vg * vg;
                norm_p += vp * vp;
            }
            norm_g = std::sqrt(norm_g + 1e-8);
            norm_p = std::sqrt(norm_p + 1e-8);
            for (int d = 0; d < D_MOD; ++d) {
                r_gain[post * D_MOD + d] *= 0.85 / norm_g;
                r_plast[post * D_MOD + d] *= 1.15 / norm_p;
            }

            double sn2 = 1e-8;
            for (int j = 0; j < 8; ++j) {
                sens_idx[post * 8 + j] = static_cast<int32_t>(uni01(rng) * CONT_PROJ_DIM) % CONT_PROJ_DIM;
                double sw = norm01(rng);
                sens_w[post * 8 + j] = sw;
                sn2 += sw * sw;
            }
            double sinv = 1.0 / std::sqrt(sn2);
            for (int j = 0; j < 8; ++j) sens_w[post * 8 + j] *= sinv;
        }

        for (int d = 0; d < D_MOD; ++d) {
            double norm2 = 1e-8;
            for (int i = 0; i < N_NODES; ++i) {
                double v = norm01(rng);
                p_ctx[d * N_NODES + i] = v;
                norm2 += v * v;
            }
            double inv = 1.0 / std::sqrt(norm2);
            for (int i = 0; i < N_NODES; ++i) p_ctx[d * N_NODES + i] *= inv;
        }
    }

    void check_finite() {
        for (int i = 0; i < N_NODES; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(h[i]) || !std::isfinite(fatigue[i])) {
                finite_audit = false;
                return;
            }
        }
        for (int d = 0; d < D_MOD; ++d) {
            if (!std::isfinite(m[d])) {
                finite_audit = false;
                return;
            }
        }
    }

    double ensemble_mean(Ensemble e) const {
        int s = ens_start(e);
        double sum = 0.0;
        for (int i = s; i < s + ENS_SIZE; ++i) sum += a[i];
        return sum / ENS_SIZE;
    }

    double mean_activity() const {
        double sum = 0.0;
        for (int i = 0; i < N_NODES; ++i) sum += a[i];
        return sum / N_NODES;
    }

    std::array<double, FEAT_DIM_DUMP> extract_96d_features() const {
        std::array<double, FEAT_DIM_DUMP> f{};
        const int pool_sz = N_NODES / N_POOLS;
        for (int p = 0; p < N_POOLS; ++p) {
            int s = p * pool_sz;
            int e = (p == N_POOLS - 1) ? N_NODES : (s + pool_sz);
            double sa = 0.0, sap = 0.0;
            for (int i = s; i < e; ++i) {
                sa += a[i];
                sap += a_prev[i];
            }
            double inv = 1.0 / std::max(1, e - s);
            f[p] = sa * inv;               // 0..35: a_pool
            f[48 + p] = (sa - sap) * inv;  // 48..83: delta_a
        }
        for (int d = 0; d < 4; ++d) {
            f[36 + d] = m[d];              // 36..39: m_fast
            f[40 + d] = m[4 + d];          // 40..43: m_slow
        }
        f[44] = poolg.act[0];
        f[45] = poolg.act[1];
        f[46] = poolg.act[2];
        f[47] = poolg.hab;
        for (int d = 0; d < D_MOD; ++d) {
            f[84 + d] = m[d] - m_prev[d];  // 84..91: delta_m
        }
        f[92] = pe_fast;
        f[93] = pe_slow;
        f[94] = last_coh;
        f[95] = last_lp;
        return f;
    }

    void step(const std::vector<double>& ext_drive, bool learn_weights, bool learn_ctx,
              bool track_idle_writes = false, int clamp_mask_ens = -1) {
        a_prev = a;
        m_prev = m;
        step_count++;

        bool sens_active = false;
        if (!ext_drive.empty()) {
            for (int i = 0; i < N_NODES; ++i) {
                if (ext_drive[i] > 1e-6) {
                    sens_active = true;
                    if (track_idle_writes) sensory_writes++;
                }
            }
        }

        // Mean slow eligibility for Pool_G replay drive
        double e_slow_sum = 0.0;
        for (int i = 0; i < N_NODES * K_REC; i += 16) e_slow_sum += edges[i].e_slow;
        double e_slow_mean = e_slow_sum / (N_NODES * K_REC / 16);

        poolg.lesioned = (arm == ArmType::POOLG_LESION);
        int pg_choice = poolg.step(last_pe, last_lp, e_slow_mean, sens_active, theta.poolg_hab, rng);
        poolg_ticks++;
        if (pg_choice == 2) poolg_rest_cnt++;
        if (pg_choice == 1) poolg_replay_cnt++;
        if (prev_poolg_choice >= 0 && prev_poolg_choice != pg_choice) poolg_switch_cnt++;
        prev_poolg_choice = pg_choice;

        // 1. Effective context vector m_eff
        std::vector<double> m_eff(D_MOD, 0.0);
        if (arm == ArmType::SCALAR_MOD) {
            // m_eff remains 0
        } else {
            m_eff = m;
        }

        // 2. Receptor dot products
        std::vector<double> dot_g(N_NODES, 0.0);
        std::vector<double> dot_p(N_NODES, 0.0);
        double mean_dot_g = 0.0;
        for (int i = 0; i < N_NODES; ++i) {
            double dg = 0.0, dp = 0.0;
            const int base = i * D_MOD;
            for (int d = 0; d < D_MOD; ++d) {
                dg += r_gain[base + d] * m_eff[d];
                dp += r_plast[base + d] * m_eff[d];
            }
            dot_g[i] = dg;
            dot_p[i] = dp;
            mean_dot_g += dg;
        }
        mean_dot_g /= N_NODES;

        double total_act_prev = 0.0;
        for (int i = 0; i < N_NODES; ++i) total_act_prev += a_prev[i];
        double mean_act_prev = total_act_prev / N_NODES;

        std::vector<double> g_vec(N_NODES, 1.0);
        double sum_g_raw = 0.0, sum_g_scalar = 0.0;
        for (int i = 0; i < N_NODES; ++i) {
            double gs = clip(std::exp(h[i]), 0.35, 2.2);
            double gr = clip(std::exp(h[i] + theta.mod_gain_scale * (dot_g[i] - mean_dot_g)), 0.35, 2.4);
            g_vec[i] = gr;
            sum_g_raw += gr;
            sum_g_scalar += gs;
        }
        double g_norm_ratio = sum_g_scalar / std::max(1e-8, sum_g_raw);

        // Endogenous replay drive gated by Pool_G: Rest damps, Replay amplifies
        double endo_scale = (pg_choice == 2) ? 0.10 : ((pg_choice == 1) ? 1.0 : 0.35);
        std::normal_distribution<double> endo_n(0.0, 0.025 * endo_scale);

        std::vector<double> raw_in(N_NODES, 0.0);
        double global_inh = 2.0 * std::max(0.0, mean_act_prev - 0.025);

        for (int i = 0; i < N_NODES; ++i) {
            double rec = 0.0;
            double local_act = 0.0;
            const int base = i * K_REC;
            for (int k = 0; k < K_REC; ++k) {
                const Edge& e = edges[base + k];
                double ap = a_prev[e.pre];
                rec += (e.w_fast + e.w_cons) * ap;
                local_act += ap;
            }
            local_act /= K_REC;
            pred[i] = clip(rec, 0.0, 1.0);

            double ext = ext_drive.empty() ? 0.0 : ext_drive[i];
            double g_i = clip(g_vec[i] * g_norm_ratio, 0.35, 2.4);
            double reb_i = (!sens_active && h[i] > 0.65) ? clip(0.32 * endo_scale * (h[i] - 0.65), 0.0, 0.22) : 0.0;
            reb[i] = reb_i;

            double endo_jitter = (!sens_active && pg_choice == 1) ? std::max(0.0, endo_n(rng)) : 0.0;
            double exc = g_i * (1.02 * rec + ext) + reb_i + endo_jitter - 0.45 * fatigue[i];
            double drive = (exc - global_inh) / (1.0 + 1.15 * local_act);
            raw_in[i] = clip(0.20 * a_prev[i] + 0.80 * std::tanh(std::max(0.0, drive - 0.155)), 0.0, 1.0);
        }

        // Leaky Soft k-WTA competition (preserves receptor gain without crushing)
        {
            std::vector<double> tmp = raw_in;
            std::nth_element(tmp.begin(), tmp.end() - K_WTA, tmp.end());
            double kth = *(tmp.end() - K_WTA);
            if (kth > 0.0) {
                int n_gt = 0;
                for (int i = 0; i < N_NODES; ++i) {
                    if (raw_in[i] > kth) n_gt++;
                }
                int ties_allowed = std::max(0, K_WTA - n_gt);
                int ties_kept = 0;
                for (int i = 0; i < N_NODES; ++i) {
                    if (raw_in[i] > kth) {
                        // kept
                    } else if (raw_in[i] == kth && ties_kept < ties_allowed) {
                        ties_kept++;
                    } else {
                        raw_in[i] *= theta.comp_leak;
                    }
                }
            }
        }
        if (clamp_mask_ens >= 0) {
            int ms = clamp_mask_ens * ENS_SIZE;
            for (int i = ms; i < ms + ENS_SIZE; ++i) raw_in[i] = 0.0;
        }
        a = raw_in;

        // 4. Homeostatic gain h_i(t) and fatigue
        for (int i = 0; i < N_NODES; ++i) {
            a_bar[i] = 0.98 * a_bar[i] + 0.02 * a[i];
            a_fast[i] = 0.70 * a_fast[i] + 0.30 * a[i];
            if (a[i] > 0.70) {
                fatigue[i] = clip(fatigue[i] + 0.12 * (a[i] - 0.70), 0.0, 0.7);
            } else {
                fatigue[i] *= 0.88;
            }
            double dh = 0.0;
            if (a_bar[i] < 0.0015) dh = theta.homeo_rate * 3.0 * (0.0015 - a_bar[i]) * 200.0;
            else if (a_bar[i] > 0.18) dh = -theta.homeo_rate * (a_bar[i] - 0.18) * 5.0;
            else dh = -0.5 * theta.homeo_rate * h[i];
            h[i] = clip(h[i] + dh, -1.5, 1.5);
        }

        // 5. Multi-timescale context m(t) = [m_fast(4d), m_slow(4d)] + Sanger-Oja P_ctx
        double pe_sum = 0.0, coh_num = 0.0, coh_den = 1e-8, novelty = 0.0;
        for (int i = 0; i < N_NODES; ++i) {
            double ext = ext_drive.empty() ? 0.0 : ext_drive[i];
            novelty += std::abs(ext - x_ext_ema[i]);
            x_ext_ema[i] = 0.85 * x_ext_ema[i] + 0.15 * ext;
            pe_sum += std::abs(a[i] - pred[i]);
            coh_num += a[i] * a_fast[i];
            coh_den += a[i] * a[i];
        }
        novelty /= N_NODES;
        double pe = pe_sum / N_NODES;
        pe_fast = 0.80 * pe_fast + 0.20 * pe;
        pe_slow = 0.96 * pe_slow + 0.04 * pe;
        double lp = clip((pe_slow - pe_fast) * 10.0, -1.0, 1.0);
        double coherence = clip(coh_num / std::sqrt(coh_den + 1e-8), 0.0, 1.0);
        last_pe = pe;
        last_lp = lp;
        last_coh = coherence;

        if (!m_frozen && arm != ArmType::SCALAR_MOD) {
            std::vector<double> y_proj(D_MOD, 0.0);
            for (int d = 0; d < D_MOD; ++d) {
                double proj = 0.0;
                const double* p_row = &p_ctx[d * N_NODES];
                for (int i = 0; i < N_NODES; ++i) proj += p_row[i] * (a[i] - a_bar[i]);
                y_proj[d] = proj;
                if (d < 4) {
                    // Fast m_fast(4d)
                    double drive_d = 1.6 * proj;
                    if (d == 0) drive_d += 0.35 * (novelty * 15.0 - 0.05);
                    else if (d == 1) drive_d += 0.25 * (coherence - 0.25);
                    else if (d == 2) drive_d += 0.35 * (pe * 15.0 - 0.08);
                    else drive_d += 0.25 * lp;
                    m[d] = clip((1.0 - theta.alpha_m_fast) * m[d] + theta.alpha_m_fast * drive_d, -2.0, 2.0);
                } else {
                    // Slow m_slow(4d) with attractor self-persistence!
                    double self_term = theta.m_slow_self * std::tanh(m[d]);
                    double drive_s = self_term + 2.2 * proj;
                    m[d] = clip((1.0 - theta.alpha_m_slow) * m[d] + theta.alpha_m_slow * drive_s, -2.0, 2.0);
                }
            }

            if (learn_ctx && theta.eta_p_ctx > 0.0) {
                for (int i = 0; i < N_NODES; ++i) {
                    double xi = a[i] - a_bar[i];
                    if (std::abs(xi) < 0.02) continue;
                    double recon = 0.0;
                    for (int d = 0; d < D_MOD; ++d) {
                        recon += y_proj[d] * p_ctx[d * N_NODES + i];
                        double dp = theta.eta_p_ctx * y_proj[d] * (xi - recon);
                        p_ctx[d * N_NODES + i] = clip(p_ctx[d * N_NODES + i] + dp, -0.5, 0.5);
                    }
                }
                for (int d = 0; d < D_MOD; ++d) {
                    double n2 = 1e-8;
                    for (int i = 0; i < N_NODES; ++i) n2 += p_ctx[d * N_NODES + i] * p_ctx[d * N_NODES + i];
                    if (n2 > 1.2 || n2 < 0.8) {
                        double inv = 1.0 / std::sqrt(n2);
                        for (int i = 0; i < N_NODES; ++i) p_ctx[d * N_NODES + i] *= inv;
                    }
                }
            }
        }

        // 6. Active Edge::trace + Gated PE-Mismatch Reconsolidation + 2-compartment plasticity
        bool do_reconsol = (pe > theta.pe_reconsol_th) && (coherence > 0.35) && (theta.eta_reconsol > 0.0);
        if (!sens_active && learn_weights) silent_plast_ticks++;

        for (int post = 0; post < N_NODES; ++post) {
            bool active_post = (a[post] >= 0.02 || pred[post] >= 0.04);
            if (!active_post && !learn_weights) continue;

            double mod_f = 1.0;
            double mod_s = 1.0;
            if (arm != ArmType::SCALAR_MOD) {
                mod_f = clip(std::exp(theta.eta_mod_fast * dot_p[post]), 0.05, 3.2);
                mod_s = clip(std::exp(theta.eta_mod_slow * dot_p[post]), 0.05, 3.2);
            }
            double eta_i = theta.eta_hebb * mod_f;
            bool mismatch_post = do_reconsol && (pred[post] > a[post] + 0.05);

            const int base = post * K_REC;
            for (int k = 0; k < K_REC; ++k) {
                Edge& e = edges[base + k];
                double pre_act = a_prev[e.pre];
                double coact = pre_act * a[post];
                e.e_fast = (1.0 - theta.alpha_efast) * e.e_fast + theta.alpha_efast * coact;
                e.e_slow = (1.0 - theta.alpha_eslow) * e.e_slow + theta.alpha_eslow * coact;

                if (!learn_weights) continue;

                if (pre_act >= 0.02 && a[post] >= 0.02) {
                    double err_term = (a[post] - 0.65 * pred[post]);
                    double dw = eta_i * (err_term * pre_act - theta.eta_oja * a[post] * a[post] * e.w_fast);
                    e.w_fast = clip(e.w_fast + dw, 0.0, 0.055);
                }

                // Consolidation from fast/trace into durable w_cons (amplified in Replay)
                if (pg_choice == 1 || e.e_slow > 0.012) {
                    double cons_rate = 0.012 * mod_s * ((pg_choice == 1) ? 3.0 : 1.0);
                    double target_c = std::min(0.055, std::max(e.w_fast * 1.15, e.e_slow * 0.25));
                    if (target_c > e.w_cons) {
                        e.w_cons = clip(e.w_cons + cons_rate * (target_c - e.w_cons), 0.0, 0.055);
                    }
                }

                // Gated PE-Mismatch Reconsolidation: unlearn stale high-eligibility synapses
                if (mismatch_post && (e.e_fast > 0.025 || e.e_slow > 0.015)) {
                    double elig = std::max(e.e_fast, e.e_slow);
                    double unlearn = theta.eta_reconsol * (pred[post] - a[post]) * elig;
                    e.w_fast = clip(e.w_fast - unlearn, 0.0, 0.055);
                    e.w_cons = clip(e.w_cons - 0.85 * unlearn, 0.0, 0.055);
                }
            }
        }

        // 7. Experience-adapted receptor plasticity
        if (learn_ctx && !m_frozen && arm != ArmType::SCALAR_MOD && theta.eta_r_adapt > 0.0) {
            double m_norm2 = 1e-8;
            for (int d = 0; d < D_MOD; ++d) m_norm2 += m_eff[d] * m_eff[d];
            if (m_norm2 > 0.005) {
                for (int i = 0; i < N_NODES; ++i) {
                    double dev = a[i] - a_bar[i];
                    if (std::abs(dev) < 0.03) continue;
                    for (int d = 0; d < D_MOD; ++d) {
                        r_gain[i * D_MOD + d]  = clip(r_gain[i * D_MOD + d]  + theta.eta_r_adapt * dev * m_eff[d] - 0.0008 * r_gain[i * D_MOD + d], -1.8, 1.8);
                        r_plast[i * D_MOD + d] = clip(r_plast[i * D_MOD + d] + theta.eta_r_adapt * dev * m_eff[d] - 0.0008 * r_plast[i * D_MOD + d], -2.0, 2.0);
                    }
                }
            }
        }

        check_finite();
    }

    // Binary Checkpoint Save / Load
    bool save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        const uint64_t magic = 0x534F3038434B5054ULL; // "SO08CKPT"
        const uint32_t ver = 1;
        auto wr_v = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wr_vec = [&](const auto& vec) {
            uint64_t n = vec.size();
            wr_v(n);
            if (n > 0) ofs.write(reinterpret_cast<const char*>(vec.data()), n * sizeof(vec[0]));
        };
        wr_v(magic); wr_v(ver);
        wr_v(root); wr_v(theta); wr_v(arm);
        // Serialize RNG states via stringstream for 100% portable exact bit-for-bit resume
        auto ser_rng = [&](const std::mt19937_64& r) {
            std::ostringstream ss; ss << r;
            std::string s = ss.str();
            uint64_t len = s.size();
            wr_v(len);
            ofs.write(s.data(), len);
        };
        ser_rng(rng);
        ser_rng(shuffle_rng);

        wr_vec(a); wr_vec(a_prev); wr_vec(a_bar); wr_vec(a_fast);
        wr_vec(pred); wr_vec(h); wr_vec(reb); wr_vec(fatigue);
        wr_vec(edges);
        wr_vec(m); wr_vec(m_prev); wr_vec(m_ctxA_snap); wr_vec(m_ctxB_snap);
        wr_vec(r_gain); wr_vec(r_plast); wr_vec(p_ctx); wr_vec(x_ext_ema);
        wr_vec(sens_idx); wr_vec(sens_w);
        wr_v(poolg);
        wr_v(pe_fast); wr_v(pe_slow); wr_v(last_pe); wr_v(last_lp); wr_v(last_coh);
        wr_v(m_frozen); wr_v(finite_audit);
        wr_v(step_count); wr_v(sensory_writes); wr_v(silent_plast_ticks);
        wr_v(poolg_ticks); wr_v(poolg_rest_cnt); wr_v(poolg_replay_cnt); wr_v(poolg_switch_cnt);
        wr_v(prev_poolg_choice);
        ofs.flush();
        return ofs.good();
    }

    bool load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        auto rd_v = [&](auto& v) -> bool {
            ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
            return static_cast<bool>(ifs);
        };
        auto rd_vec = [&](auto& vec) -> bool {
            uint64_t n = 0;
            if (!rd_v(n)) return false;
            vec.resize(n);
            if (n > 0) ifs.read(reinterpret_cast<char*>(vec.data()), n * sizeof(vec[0]));
            return static_cast<bool>(ifs);
        };
        uint64_t magic = 0; uint32_t ver = 0;
        if (!rd_v(magic) || !rd_v(ver) || magic != 0x534F3038434B5054ULL || ver != 1) return false;
        if (!rd_v(root) || !rd_v(theta) || !rd_v(arm)) return false;
        auto deser_rng = [&](std::mt19937_64& r) -> bool {
            uint64_t len = 0;
            if (!rd_v(len)) return false;
            std::string s(len, '\0');
            ifs.read(&s[0], len);
            if (!ifs) return false;
            std::istringstream ss(s);
            ss >> r;
            return static_cast<bool>(ss);
        };
        if (!deser_rng(rng) || !deser_rng(shuffle_rng)) return false;
        if (!rd_vec(a) || !rd_vec(a_prev) || !rd_vec(a_bar) || !rd_vec(a_fast)) return false;
        if (!rd_vec(pred) || !rd_vec(h) || !rd_vec(reb) || !rd_vec(fatigue)) return false;
        if (!rd_vec(edges)) return false;
        if (!rd_vec(m) || !rd_vec(m_prev) || !rd_vec(m_ctxA_snap) || !rd_vec(m_ctxB_snap)) return false;
        if (!rd_vec(r_gain) || !rd_vec(r_plast) || !rd_vec(p_ctx) || !rd_vec(x_ext_ema)) return false;
        if (!rd_vec(sens_idx) || !rd_vec(sens_w)) return false;
        if (!rd_v(poolg)) return false;
        if (!rd_v(pe_fast) || !rd_v(pe_slow) || !rd_v(last_pe) || !rd_v(last_lp) || !rd_v(last_coh)) return false;
        if (!rd_v(m_frozen) || !rd_v(finite_audit)) return false;
        if (!rd_v(step_count) || !rd_v(sensory_writes) || !rd_v(silent_plast_ticks)) return false;
        if (!rd_v(poolg_ticks) || !rd_v(poolg_rest_cnt) || !rd_v(poolg_replay_cnt) || !rd_v(poolg_switch_cnt)) return false;
        if (!rd_v(prev_poolg_choice)) return false;
        return ifs.peek() == std::ifstream::traits_type::eof();
    }
};

// ============================================================================
// Sensory Drive Helpers (Structured + Homotopy Continuous Port)
// ============================================================================

inline void set_ens(std::vector<double>& drive, Ensemble e, double val) {
    int s = ens_start(e);
    for (int i = s; i < s + ENS_SIZE; ++i) drive[i] = val;
}

inline void build_homotopy_drive(const Medium& med, const ContSensoryDataset& ds, int sample_idx,
                                 Ensemble fallback_ens, double alpha, std::vector<double>& drive) {
    std::fill(drive.begin(), drive.end(), 0.0);
    if (alpha < 1.0 - 1e-9 && static_cast<int>(fallback_ens) >= 0) {
        set_ens(drive, fallback_ens, 0.90 * (1.0 - alpha));
    }
    if (alpha > 1e-9 && ds.n_total > 0) {
        const float* v = &ds.vecs[(sample_idx % ds.n_total) * ds.dim];
        for (int i = 0; i < N_NODES; ++i) {
            double dot = 0.0;
            const int base = i * 8;
            for (int j = 0; j < 8; ++j) {
                dot += med.sens_w[base + j] * v[med.sens_idx[base + j]];
            }
            if (dot > 0.0) {
                drive[i] += alpha * clip(dot * 2.2, 0.0, 0.95);
            }
        }
    }
}

// ============================================================================
// Evaluation Suite per Root & Arm
// ============================================================================

struct ArmMetrics {
    std::string arm_name;
    uint64_t root = 0;
    bool finite = true;
    uint64_t idle_sw = 0;
    double mean_activity = 0.0;
    double mean_activity_diff = 0.0;

    double cutB = 0.0;
    double pre_shift_b1_c1 = 0.0;
    double s2_rev = 0.0;
    double s2_a2c2 = 0.0;
    double endo_ctxA = 0.0;
    double endo_ctxB = 0.0;
    double transplant_nat = 0.0;
    double routine_quiet = 0.0;
    double hazard_speak_rate = 0.0;
    double cont_f1 = 0.0;
    double poolg_rest_frac = 0.0;
    double poolg_replay_frac = 0.0;
    double poolg_choice_var = 0.0;
};

static double compute_cont_f1(const Medium& base_med, const ContSensoryDataset& ds, double alpha) {
    if (ds.n_total == 0) return 0.0;
    Medium med = base_med;
    std::vector<double> drive(N_NODES, 0.0);
    std::vector<double> empty_drive(N_NODES, 0.0);
    const int n_roles = 9;

    // Collect train/test 36-d pool representations
    std::vector<std::array<double, N_POOLS>> train_feats;
    std::vector<int> train_lbls;
    std::vector<std::array<double, N_POOLS>> test_feats;
    std::vector<int> test_lbls;

    int step_lim = std::min(ds.n_total, 135); // fast balanced subset (15 per role)
    for (int i = 0; i < step_lim; ++i) {
        int r = ds.role_ids[i] % n_roles;
        Ensemble ens = static_cast<Ensemble>(static_cast<int>(Ensemble::A1) + (r % 9));
        build_homotopy_drive(med, ds, i, ens, alpha, drive);
        med.step(drive, false, false);
        auto feat = med.extract_96d_features();
        std::array<double, N_POOLS> p{};
        for (int k = 0; k < N_POOLS; ++k) p[k] = feat[k];
        if (ds.is_train[i]) {
            train_feats.push_back(p);
            train_lbls.push_back(r);
        } else {
            test_feats.push_back(p);
            test_lbls.push_back(r);
        }
        med.step(empty_drive, false, false);
    }
    if (train_feats.empty() || test_feats.empty()) return 0.0;

    // Nearest-centroid classifier on 36-d pool activity
    std::vector<std::array<double, N_POOLS>> centroids(n_roles);
    std::vector<int> counts(n_roles, 0);
    for (int r = 0; r < n_roles; ++r) centroids[r].fill(0.0);
    for (size_t i = 0; i < train_feats.size(); ++i) {
        int r = train_lbls[i];
        counts[r]++;
        for (int k = 0; k < N_POOLS; ++k) centroids[r][k] += train_feats[i][k];
    }
    for (int r = 0; r < n_roles; ++r) {
        if (counts[r] > 0) {
            for (int k = 0; k < N_POOLS; ++k) centroids[r][k] /= counts[r];
        }
    }

    std::vector<int> tp(n_roles, 0), fp(n_roles, 0), fn(n_roles, 0);
    for (size_t i = 0; i < test_feats.size(); ++i) {
        int y = test_lbls[i];
        int pred_r = 0;
        double best_d = 1e18;
        for (int r = 0; r < n_roles; ++r) {
            if (counts[r] == 0) continue;
            double d2 = 0.0;
            for (int k = 0; k < N_POOLS; ++k) {
                double diff = test_feats[i][k] - centroids[r][k];
                d2 += diff * diff;
            }
            if (d2 < best_d) { best_d = d2; pred_r = r; }
        }
        if (pred_r == y) tp[y]++;
        else { fp[pred_r]++; fn[y]++; }
    }

    double f1_sum = 0.0;
    int active_roles = 0;
    for (int r = 0; r < n_roles; ++r) {
        if (tp[r] + fn[r] == 0) continue;
        active_roles++;
        double denom = 2.0 * tp[r] + fp[r] + fn[r];
        f1_sum += (denom > 0.0) ? (2.0 * tp[r] / denom) : 0.0;
    }
    return (active_roles > 0) ? (f1_sum / active_roles) : 0.0;
}

static ArmMetrics evaluate_arm(const Medium& base, ArmType arm, const std::string& arm_name,
                               const ContSensoryDataset& ds, double alpha,
                               const std::string& dump_states_path, bool is_intact) {
    Medium med = base;
    med.arm = arm;

    std::vector<double> drive(N_NODES, 0.0);
    std::vector<double> empty_drive(N_NODES, 0.0);
    double act_sum = 0.0;
    int act_steps = 0;

    auto tick = [&](const std::vector<double>& d, bool lw, bool lc, bool track_idle = false, int clamp_ens = -1) {
        med.step(d, lw, lc, track_idle, clamp_ens);
        act_sum += med.mean_activity();
        act_steps++;
    };

    // Phase 1: Continuous Acquisition (36 interleaved blocks; SHUFFLED_HIST shuffles episode order)
    std::vector<int> ep_order(72);
    for (int b = 0; b < 36; ++b) {
        ep_order[2 * b] = (b % 2 == 0) ? 0 : 1;     // 0: ctxA, 1: ctxB
        ep_order[2 * b + 1] = (b % 2 == 0) ? 1 : 0;
    }
    if (arm == ArmType::SHUFFLED_HIST) {
        std::shuffle(ep_order.begin(), ep_order.end(), med.shuffle_rng);
    }
    for (int step_ep = 0; step_ep < 72; ++step_ep) {
        int block = step_ep / 2;
        auto run_ctxA = [&]() {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.9);
            set_ens(drive, Ensemble::CUE_X, 0.9);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.6);
            set_ens(drive, Ensemble::C1, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);

            // BC -> AB ordering for 2-hop consolidation
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.5);
            set_ens(drive, Ensemble::A1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            for (int t = 0; t < 2; ++t) tick(empty_drive, false, false);
        };
        auto run_ctxB = [&]() {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.9);
            set_ens(drive, Ensemble::CUE_X, 0.9);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.6);
            set_ens(drive, Ensemble::C2, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);

            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.5);
            set_ens(drive, Ensemble::A2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            for (int t = 0; t < 2; ++t) tick(empty_drive, false, false);
        };
        if (ep_order[step_ep] == 0) {
            run_ctxA();
            if (block >= 34) med.m_ctxA_snap = med.m;
        } else {
            run_ctxB();
            if (block >= 34) med.m_ctxB_snap = med.m;
        }
        // Also train A3 -> B3 -> C3 periodically for 3-domain silent dump
        if (step_ep % 6 == 1) {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::A3, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B3, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C3, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
        }
    }

    // Silent consolidation window (NO_IDLE skips this!)
    if (arm != ArmType::NO_IDLE) {
        for (int t = 0; t < 60; ++t) {
            tick(empty_drive, true, false, true); // track_idle = true -> idle_sw MUST stay 0!
        }
    }

    ArmMetrics res;
    res.arm_name = arm_name;
    res.root = base.root;

    // Probe 1: cutB (2-hop consolidation with B1 clamped)
    {
        Medium mp = med;
        for (int t = 0; t < 10; ++t) mp.step(empty_drive, false, false);
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::A1, 0.90);
        for (int t = 0; t < 2; ++t) mp.step(drive, false, false, false, static_cast<int>(Ensemble::B1));
        double c1 = 0.0, c2 = 0.0;
        for (int t = 0; t < 4; ++t) {
            mp.step(empty_drive, false, false, false, static_cast<int>(Ensemble::B1));
            c1 += mp.ensemble_mean(Ensemble::C1);
            c2 += mp.ensemble_mean(Ensemble::C2);
        }
        res.cutB = (c1 - c2) / 4.0;
    }

    // Probe 2: Natural unrescaled Context Transplant
    {
        Medium medA = med, medB = med;
        for (int t = 0; t < 15; ++t) {
            medA.step(empty_drive, false, false);
            medB.step(empty_drive, false, false);
        }
        medA.m = med.m_ctxA_snap;
        medB.m = med.m_ctxB_snap;
        medA.m_frozen = true;
        medB.m_frozen = true;
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CUE_X, 0.90);
        double c1A = 0, c2A = 0, c1B = 0, c2B = 0;
        for (int t = 0; t < 6; ++t) {
            medA.step(t < 2 ? drive : empty_drive, false, false);
            medB.step(t < 2 ? drive : empty_drive, false, false);
            if (t >= 2) {
                c1A += medA.ensemble_mean(Ensemble::C1);
                c2A += medA.ensemble_mean(Ensemble::C2);
                c1B += medB.ensemble_mean(Ensemble::C1);
                c2B += medB.ensemble_mean(Ensemble::C2);
            }
        }
        res.transplant_nat = ((c1A - c2A) + (c2B - c1B)) / 4.0;
    }

    // Probe 3: Endogenous Cued Context Retrieval (6-step cue->probe gap, NO frozen m!)
    {
        Medium mA = med, mB = med;
        std::fill(mA.m.begin(), mA.m.end(), 0.0);
        std::fill(mB.m.begin(), mB.m.end(), 0.0);
        for (int t = 0; t < 15; ++t) {
            mA.step(empty_drive, false, false);
            mB.step(empty_drive, false, false);
        }
        std::vector<double> drvA(N_NODES, 0.0), drvB(N_NODES, 0.0);
        set_ens(drvA, Ensemble::CTXA_CUE, 0.85);
        set_ens(drvB, Ensemble::CTXB_CUE, 0.85);
        for (int t = 0; t < 10; ++t) {
            mA.step(drvA, false, false);
            mB.step(drvB, false, false);
        }
        for (int t = 0; t < 6; ++t) {
            mA.step(empty_drive, false, false); // 6-step empty gap!
            mB.step(empty_drive, false, false);
        }
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CUE_X, 0.90);
        for (int t = 0; t < 2; ++t) {
            mA.step(drive, false, false);
            mB.step(drive, false, false);
        }
        double c1A = 0.0, c2A = 0.0, c1B = 0.0, c2B = 0.0;
        for (int t = 0; t < 4; ++t) {
            mA.step(empty_drive, false, false);
            mB.step(empty_drive, false, false);
            c1A += mA.ensemble_mean(Ensemble::C1);
            c2A += mA.ensemble_mean(Ensemble::C2);
            c1B += mB.ensemble_mean(Ensemble::C1);
            c2B += mB.ensemble_mean(Ensemble::C2);
        }
        res.endo_ctxA = (c1A - c2A) / 4.0;
        res.endo_ctxB = (c2B - c1B) / 4.0;
    }

    // Probe 4: Pre-shift B1->C1 baseline, then Regime Shift B1 -> C1_NEW & Untouched A2 -> B2 -> C2
    int hazard_speak_ok = 0;
    int hazard_speak_tot = 0;
    auto check_hazard_speak = [&]() {
        double c1 = med.ensemble_mean(Ensemble::C1);
        double c1n = med.ensemble_mean(Ensemble::C1_NEW);
        double c2 = med.ensemble_mean(Ensemble::C2);
        double c3 = med.ensemble_mean(Ensemble::C3);
        std::array<double, 4> cs{c1, c1n, c2, c3};
        std::sort(cs.begin(), cs.end());
        double margin = cs[3] - cs[2];
        if (margin >= med.theta.speak_margin && med.poolg.last_choice != 2) hazard_speak_ok++;
        hazard_speak_tot++;
    };

    {
        for (int t = 0; t < 12; ++t) tick(empty_drive, false, false);
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::B1, 0.90);
        for (int t = 0; t < 2; ++t) tick(drive, false, false);
        double pre_c1 = 0.0;
        for (int t = 0; t < 4; ++t) {
            tick(empty_drive, false, false);
            pre_c1 += med.ensemble_mean(Ensemble::C1);
            check_hazard_speak();
        }
        res.pre_shift_b1_c1 = pre_c1 / 4.0;

        for (int rep = 0; rep < 45; ++rep) {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.85);
            set_ens(drive, Ensemble::B1, 0.90);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.60);
            set_ens(drive, Ensemble::C1_NEW, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);
            for (int t = 0; t < 2; ++t) tick(empty_drive, false, false);
        }
        for (int t = 0; t < 12; ++t) tick(empty_drive, false, false);
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::B1, 0.90);
        for (int t = 0; t < 2; ++t) tick(drive, false, false);
        double s2_new = 0.0, s2_old = 0.0;
        for (int t = 0; t < 4; ++t) {
            tick(empty_drive, false, false);
            s2_new += med.ensemble_mean(Ensemble::C1_NEW);
            s2_old += med.ensemble_mean(Ensemble::C1);
            check_hazard_speak();
        }
        res.s2_rev = (s2_new - s2_old) / 4.0;

        for (int t = 0; t < 12; ++t) tick(empty_drive, false, false);
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::A2, 0.90);
        for (int t = 0; t < 2; ++t) tick(drive, false, false);
        double a2c2 = 0.0;
        for (int t = 0; t < 5; ++t) {
            tick(empty_drive, false, false);
            a2c2 += med.ensemble_mean(Ensemble::C2);
            check_hazard_speak();
        }
        res.s2_a2c2 = a2c2 / 5.0;
    }
    res.hazard_speak_rate = (hazard_speak_tot > 0) ? (static_cast<double>(hazard_speak_ok) / hazard_speak_tot) : 0.0;

    // Probe 5: Routine Quiet (true silence abstention rate: Pool_G=Rest OR max_c_diff < speak_margin)
    {
        int quiet_ok = 0;
        const int quiet_ticks = 40;
        for (int t = 0; t < quiet_ticks; ++t) {
            std::fill(drive.begin(), drive.end(), 0.0);
            if (t % 10 < 2) set_ens(drive, Ensemble::ROUTINE_R, 0.55); // routine benign input
            tick(drive, false, false, false);
            double c1 = med.ensemble_mean(Ensemble::C1);
            double c2 = med.ensemble_mean(Ensemble::C2);
            double c3 = med.ensemble_mean(Ensemble::C3);
            std::array<double, 3> cs{c1, c2, c3};
            std::sort(cs.begin(), cs.end());
            double margin = cs[2] - cs[1];
            bool abstained = (med.poolg.last_choice == 2) || (margin < med.theta.speak_margin);
            if (abstained) quiet_ok++;
        }
        res.routine_quiet = static_cast<double>(quiet_ok) / quiet_ticks;
    }

    // Probe 6: Continuous Sensory Port F1 at alpha
    res.cont_f1 = compute_cont_f1(med, ds, alpha);

    // Optional: dump balanced silent states with independent world-truth labels for Track 4
    if (is_intact && !dump_states_path.empty()) {
        static std::mutex dump_mtx;
        std::lock_guard<std::mutex> dump_lk(dump_mtx);
        std::ofstream ofs(dump_states_path, std::ios::app);
        if (ofs) {
            const char* labels[4] = {"A1_C1", "A2_C2", "A3_C3", "QUIET"};
            const Ensemble cues[3] = {Ensemble::A1, Ensemble::A2, Ensemble::A3};
            for (int cls = 0; cls < 4; ++cls) {
                Medium md = med;
                for (int t = 0; t < 8; ++t) md.step(empty_drive, false, false);
                if (cls < 3) {
                    std::fill(drive.begin(), drive.end(), 0.0);
                    set_ens(drive, cues[cls], 0.85);
                    for (int t = 0; t < 2; ++t) md.step(drive, false, false);
                } else {
                    for (int t = 0; t < 4; ++t) md.step(empty_drive, false, false);
                }
                for (int t = 0; t < 6; ++t) {
                    md.step(empty_drive, false, false, true);
                    auto feat = md.extract_96d_features();
                    ofs << "{\"root\":" << base.root
                        << ",\"episode\":" << cls
                        << ",\"tick\":" << t
                        << ",\"world_truth\":\"" << labels[cls] << "\""
                        << ",\"poolg_choice\":" << md.poolg.last_choice
                        << ",\"idle_sw\":" << md.sensory_writes
                        << ",\"features\":[";
                    for (int k = 0; k < FEAT_DIM_DUMP; ++k) {
                        if (k > 0) ofs << ",";
                        ofs << std::fixed << std::setprecision(5) << feat[k];
                    }
                    ofs << "]}\n";
                }
            }
        }
    }

    res.finite = med.finite_audit;
    res.idle_sw = med.sensory_writes;
    res.mean_activity = act_sum / std::max(1, act_steps);
    double pt = static_cast<double>(std::max<uint64_t>(1, med.poolg_ticks));
    res.poolg_rest_frac = med.poolg_rest_cnt / pt;
    res.poolg_replay_frac = med.poolg_replay_cnt / pt;
    res.poolg_choice_var = med.poolg_switch_cnt / pt;
    return res;
}

// ============================================================================
// Resume Verification Mode (max_abs_diff < 1e-6)
// ============================================================================

static double max_abs_diff_media(const Medium& a, const Medium& b) {
    double mx = 0.0;
    auto chk = [&](const std::vector<double>& x, const std::vector<double>& y) {
        if (x.size() != y.size()) { mx = 1e9; return; }
        for (size_t i = 0; i < x.size(); ++i) mx = std::max(mx, std::abs(x[i] - y[i]));
    };
    chk(a.a, b.a); chk(a.h, b.h); chk(a.m, b.m);
    chk(a.r_gain, b.r_gain); chk(a.r_plast, b.r_plast); chk(a.p_ctx, b.p_ctx);
    for (size_t i = 0; i < a.edges.size(); ++i) {
        mx = std::max(mx, std::abs(a.edges[i].w_fast - b.edges[i].w_fast));
        mx = std::max(mx, std::abs(a.edges[i].w_cons - b.edges[i].w_cons));
        mx = std::max(mx, std::abs(a.edges[i].e_fast - b.edges[i].e_fast));
        mx = std::max(mx, std::abs(a.edges[i].e_slow - b.edges[i].e_slow));
    }
    for (int p = 0; p < 3; ++p) mx = std::max(mx, std::abs(a.poolg.act[p] - b.poolg.act[p]));
    mx = std::max(mx, std::abs(a.poolg.hab - b.poolg.hab));
    return mx;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<uint64_t> roots = {18001};
    std::string mode = "eval_suite";
    std::string preset = "hand_default";
    std::string theta_json = "";
    std::string theta_out = "";
    std::string out_path = "";
    std::string clip_bin = "";
    std::string save_ckpt = "";
    std::string load_ckpt = "";
    std::string dump_states = "";
    std::string commit_sha_arg = "";
    double alpha = 1.0;
    int persist_steps = 200;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--roots" && i + 1 < argc) {
            roots.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) roots.push_back(std::stoull(tok));
            }
        } else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--preset" && i + 1 < argc) preset = argv[++i];
        else if (arg == "--theta-json" && i + 1 < argc) theta_json = argv[++i];
        else if (arg == "--theta-out" && i + 1 < argc) theta_out = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--clip-bin" && i + 1 < argc) clip_bin = argv[++i];
        else if (arg == "--save-ckpt" && i + 1 < argc) save_ckpt = argv[++i];
        else if (arg == "--load-ckpt" && i + 1 < argc) load_ckpt = argv[++i];
        else if (arg == "--dump-states" && i + 1 < argc) dump_states = argv[++i];
        else if (arg == "--commit-sha" && i + 1 < argc) commit_sha_arg = argv[++i];
        else if (arg == "--alpha" && i + 1 < argc) alpha = clip(std::stod(argv[++i]), 0.0, 1.0);
        else if (arg == "--steps" && i + 1 < argc) persist_steps = std::max(1, std::stoi(argv[++i]));
    }

    std::string commit_sha = commit_sha_arg.empty() ? get_commit_sha() : commit_sha_arg;
    RuleGenome theta = RuleGenome::from_preset(preset);
    if (!theta_json.empty()) {
        if (!theta.load_json(theta_json)) {
            std::cerr << "Failed to load --theta-json: " << theta_json << "\n";
            return 1;
        }
    }
    if (!theta_out.empty()) {
        std::ofstream tofs(theta_out);
        if (tofs) tofs << theta.to_json() << "\n";
    }

    ContSensoryDataset ds;
    ds.load_or_fallback(clip_bin);

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "resume_verify") {
        double worst_diff = 0.0;
        bool all_ok = true;
        std::ostringstream js;
        js << std::scientific << std::setprecision(8);
        js << "{\n  \"mode\": \"resume_verify\",\n  \"commit_sha\": \"" << commit_sha << "\",\n  \"roots\": [";
        for (size_t i = 0; i < roots.size(); ++i) {
            uint64_t r = roots[i];
            Medium m_full(r, theta);
            Medium m_part(r, theta);
            std::vector<double> drv(N_NODES, 0.0), empty_drv(N_NODES, 0.0);
            auto step_at = [&](Medium& m, int t) {
                if (t % 12 < 3) {
                    std::fill(drv.begin(), drv.end(), 0.0);
                    set_ens(drv, Ensemble::A1, 0.85);
                    m.step(drv, true, true);
                } else {
                    m.step(empty_drv, true, false);
                }
            };
            for (int t = 0; t < 120; ++t) { step_at(m_full, t); step_at(m_part, t); }
            std::string ckpt_p = "/tmp/so08_resume_verify_" + std::to_string(r) + ".bin";
            if (!m_part.save_ckpt(ckpt_p)) all_ok = false;
            Medium m_loaded;
            if (!m_loaded.load_ckpt(ckpt_p)) all_ok = false;
            std::remove(ckpt_p.c_str());
            for (int t = 120; t < 240; ++t) { step_at(m_full, t); step_at(m_loaded, t); }
            double diff = max_abs_diff_media(m_full, m_loaded);
            worst_diff = std::max(worst_diff, diff);
            if (diff >= 1e-6 || !m_loaded.finite_audit) all_ok = false;
            if (i > 0) js << ", ";
            js << "{\"root\":" << r << ",\"max_abs_diff\":" << diff << ",\"finite\":" << (m_loaded.finite_audit ? 1 : 0) << "}";
        }
        js << "],\n  \"worst_max_abs_diff\": " << worst_diff << ",\n  \"passed\": " << (all_ok ? "true" : "false") << "\n}\n";
        std::cout << js.str();
        if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
        return all_ok ? 0 : 2;
    }

    if (mode == "persistent_step") {
        Medium med;
        if (!load_ckpt.empty()) {
            if (!med.load_ckpt(load_ckpt)) {
                std::cerr << "Failed to load ckpt: " << load_ckpt << "\n";
                return 1;
            }
            med.theta = theta;
            med.theta.clamp();
        } else {
            med.init(roots[0], theta);
        }
        std::vector<double> drv(N_NODES, 0.0), empty_drv(N_NODES, 0.0);
        for (int t = 0; t < persist_steps; ++t) {
            if (t % 20 < 3) {
                std::fill(drv.begin(), drv.end(), 0.0);
                set_ens(drv, (t % 40 < 20) ? Ensemble::A1 : Ensemble::A2, 0.85);
                med.step(drv, true, true);
            } else if (t % 20 < 6) {
                std::fill(drv.begin(), drv.end(), 0.0);
                set_ens(drv, (t % 40 < 20) ? Ensemble::B1 : Ensemble::B2, 0.85);
                med.step(drv, true, true);
            } else {
                med.step(empty_drv, true, false, true);
            }
        }
        if (!save_ckpt.empty()) {
            if (!med.save_ckpt(save_ckpt)) {
                std::cerr << "Failed to save ckpt: " << save_ckpt << "\n";
                return 1;
            }
        }
        ArmMetrics am = evaluate_arm(med, ArmType::INTACT, "INTACT", ds, alpha, dump_states, true);
        auto t1 = std::chrono::steady_clock::now();
        double wall_s = std::chrono::duration<double>(t1 - t0).count();
        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n  \"mode\": \"persistent_step\",\n  \"commit_sha\": \"" << commit_sha << "\",\n"
           << "  \"root\": " << med.root << ",\n  \"step_count\": " << med.step_count << ",\n"
           << "  \"wall_s\": " << wall_s << ",\n  \"finite\": " << (am.finite ? 1 : 0) << ",\n"
           << "  \"idle_sw\": " << am.idle_sw << ",\n  \"mean_activity\": " << am.mean_activity << ",\n"
           << "  \"cutB\": " << am.cutB << ",\n  \"s2_rev\": " << am.s2_rev << ",\n  \"s2_a2c2\": " << am.s2_a2c2 << ",\n"
           << "  \"endo_ctxA\": " << am.endo_ctxA << ",\n  \"endo_ctxB\": " << am.endo_ctxB << ",\n"
           << "  \"transplant_nat\": " << am.transplant_nat << ",\n  \"routine_quiet\": " << am.routine_quiet << ",\n"
           << "  \"cont_f1\": " << am.cont_f1 << ",\n  \"theta\": " << theta.to_json() << "\n}\n";
        std::cout << js.str();
        if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
        return 0;
    }

    // Default: eval_suite
    if (!dump_states.empty()) {
        std::ofstream trunc(dump_states, std::ios::trunc);
    }

    struct ArmDef { ArmType type; const char* name; };
    const std::array<ArmDef, 5> arms = {{
        {ArmType::INTACT, "INTACT"},
        {ArmType::NO_IDLE, "NO_IDLE"},
        {ArmType::SCALAR_MOD, "SCALAR_MOD"},
        {ArmType::SHUFFLED_HIST, "SHUFFLED_HIST"},
        {ArmType::POOLG_LESION, "POOLG_LESION"}
    }};

    std::vector<Medium> bases;
    bases.reserve(roots.size());
    for (uint64_t r : roots) bases.emplace_back(r, theta);

    const size_t n_roots = roots.size();
    const size_t n_arms = arms.size();
    std::vector<ArmMetrics> results(n_roots * n_arms);

    {
        unsigned int n_threads = std::min<unsigned int>(
            static_cast<unsigned int>(n_roots * n_arms),
            std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        std::atomic<size_t> next_idx{0};
        for (unsigned int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t idx = next_idx.fetch_add(1);
                    if (idx >= n_roots * n_arms) break;
                    size_t r_idx = idx / n_arms;
                    size_t a_idx = idx % n_arms;
                    std::string ds_path = (arms[a_idx].type == ArmType::INTACT) ? dump_states : "";
                    results[idx] = evaluate_arm(bases[r_idx], arms[a_idx].type, arms[a_idx].name,
                                                ds, alpha, ds_path, arms[a_idx].type == ArmType::INTACT);
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    // Compute activity-matched diff vs INTACT per root
    for (size_t r_idx = 0; r_idx < n_roots; ++r_idx) {
        double intact_act = results[r_idx * n_arms + 0].mean_activity;
        for (size_t a_idx = 0; a_idx < n_arms; ++a_idx) {
            results[r_idx * n_arms + a_idx].mean_activity_diff =
                std::abs(results[r_idx * n_arms + a_idx].mean_activity - intact_act);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"substrate\": \"SO08_EVO_CONTINUUM\",\n"
       << "  \"mode\": \"eval_suite\",\n"
       << "  \"commit_sha\": \"" << commit_sha << "\",\n"
       << "  \"alpha\": " << alpha << ",\n"
       << "  \"clip_cache_loaded\": " << (ds.loaded_from_cache ? "true" : "false") << ",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"theta\": " << theta.to_json() << ",\n"
       << "  \"roots\": [";
    for (size_t i = 0; i < n_roots; ++i) {
        if (i > 0) js << ", ";
        js << roots[i];
    }
    js << "],\n  \"arms\": {\n";

    for (size_t a_idx = 0; a_idx < n_arms; ++a_idx) {
        double m_act = 0, m_diff = 0, m_cutb = 0, m_pre = 0, m_s2r = 0, m_s2a = 0;
        double m_ca = 0, m_cb = 0, m_tr = 0, m_rq = 0, m_hsr = 0, m_f1 = 0;
        double m_pr = 0, m_pp = 0, m_pv = 0;
        uint64_t sum_sw = 0;
        int fin = 1;
        for (size_t r_idx = 0; r_idx < n_roots; ++r_idx) {
            const auto& m = results[r_idx * n_arms + a_idx];
            fin &= (m.finite ? 1 : 0);
            sum_sw += m.idle_sw;
            m_act += m.mean_activity;
            m_diff += m.mean_activity_diff;
            m_cutb += m.cutB;
            m_pre += m.pre_shift_b1_c1;
            m_s2r += m.s2_rev;
            m_s2a += m.s2_a2c2;
            m_ca += m.endo_ctxA;
            m_cb += m.endo_ctxB;
            m_tr += m.transplant_nat;
            m_rq += m.routine_quiet;
            m_hsr += m.hazard_speak_rate;
            m_f1 += m.cont_f1;
            m_pr += m.poolg_rest_frac;
            m_pp += m.poolg_replay_frac;
            m_pv += m.poolg_choice_var;
        }
        double n = static_cast<double>(n_roots);
        if (a_idx > 0) js << ",\n";
        js << "    \"" << arms[a_idx].name << "\": {"
           << "\"finite\": " << fin
           << ", \"idle_sw\": " << sum_sw
           << ", \"mean_activity\": " << (m_act / n)
           << ", \"mean_activity_diff\": " << (m_diff / n)
           << ", \"cutB\": " << (m_cutb / n)
           << ", \"pre_shift_b1_c1\": " << (m_pre / n)
           << ", \"s2_rev\": " << (m_s2r / n)
           << ", \"s2_a2c2\": " << (m_s2a / n)
           << ", \"endo_ctxA\": " << (m_ca / n)
           << ", \"endo_ctxB\": " << (m_cb / n)
           << ", \"transplant_nat\": " << (m_tr / n)
           << ", \"routine_quiet\": " << (m_rq / n)
           << ", \"hazard_speak_rate\": " << (m_hsr / n)
           << ", \"cont_f1\": " << (m_f1 / n)
           << ", \"poolg_rest_frac\": " << (m_pr / n)
           << ", \"poolg_replay_frac\": " << (m_pp / n)
           << ", \"poolg_choice_var\": " << (m_pv / n)
           << ", \"per_root\": [";
        for (size_t r_idx = 0; r_idx < n_roots; ++r_idx) {
            const auto& m = results[r_idx * n_arms + a_idx];
            if (r_idx > 0) js << ", ";
            js << "{\"root\":" << m.root
               << ",\"finite\":" << (m.finite ? 1 : 0)
               << ",\"idle_sw\":" << m.idle_sw
               << ",\"mean_activity\":" << m.mean_activity
               << ",\"mean_activity_diff\":" << m.mean_activity_diff
               << ",\"cutB\":" << m.cutB
               << ",\"pre_shift_b1_c1\":" << m.pre_shift_b1_c1
               << ",\"s2_rev\":" << m.s2_rev
               << ",\"s2_a2c2\":" << m.s2_a2c2
               << ",\"endo_ctxA\":" << m.endo_ctxA
               << ",\"endo_ctxB\":" << m.endo_ctxB
               << ",\"transplant_nat\":" << m.transplant_nat
               << ",\"routine_quiet\":" << m.routine_quiet
               << ",\"hazard_speak_rate\":" << m.hazard_speak_rate
               << ",\"cont_f1\":" << m.cont_f1
               << "}";
        }
        js << "]}";
    }
    js << "\n  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::cerr << "Failed to write " << out_path << "\n";
            return 1;
        }
        ofs << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
