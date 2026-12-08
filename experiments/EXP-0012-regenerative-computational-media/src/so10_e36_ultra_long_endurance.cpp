// Wave 10 — Epoch 36: Ultra-Long T=5000 Continuing-Life Endurance Stress Test
// All 7 Unified List-Free Principles across:
//   - 8 sequential correlated cue families (rho=0.50), with Far Revisit (Families 0-1 at t=4200..5000)
//   - ~40 unannounced hidden regime flips
//   - 3 distinct mid-life reversals (t=1200, 2400, 3600) + 3 partner-port betrayal/recovery cycles
//   - Unlearnable Noisy-TV distractor zone + depleting/regenerating patches
//   - Separate-OS-process byte-exact mid-life checkpointing at t=2500 (4 seeds)
//   - Real std::isfinite checks at EVERY 100 ticks across all 6 arms x 16 disjoint seeds
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread src/so10_e36_ultra_long_endurance.cpp -o build/so10_e36

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace so10e36 {

constexpr int D_IN = 96;
constexpr int D_AMB = 24;
constexpr int D_LAT = 16;
constexpr int D_CTX = D_AMB + D_LAT;
constexpr int D_SP = 256;
constexpr int K_SP = 12;
constexpr int M_SEG = 24;
constexpr int K_MAX = 8;

constexpr int D_PC_HID = 64;
constexpr int D_PC_H2 = 32;
constexpr int H_MLP = 64;

constexpr int N_ZONES = 6;
constexpr int N_FAMILIES = 8;
constexpr int N_TV_CUES = 16;
constexpr int T_LIFE = 5000;
constexpr int T_CKPT = 2500;

enum Zone {
    Z0_REV_STABLE = 0,
    Z1_CANARY     = 1,
    Z2_HARVEST    = 2,
    Z3_CHAIN_PORT = 3,
    Z4_NOISY_TV   = 4,
    Z5_SANCTUARY  = 5
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID    = 1,
    ACT_INSPECT  = 2
};

static inline float clampf(float x, float lo, float hi) {
    return std::max(lo, std::min(hi, x));
}

static float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

static float vec_norm(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    return static_cast<float>(std::sqrt(s));
}

static void l2_normalize(float* v, int n) {
    float nrm = vec_norm(v, n);
    if (nrm > 1e-8f) {
        float inv = 1.0f / nrm;
        for (int i = 0; i < n; ++i) v[i] *= inv;
    }
}

static bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

template <size_t N>
static bool all_finite(const std::array<float, N>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> mat(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) mat[static_cast<size_t>(r) * cols + c] = nd(rng);
        for (int prev = 0; prev < r; ++prev) {
            double d = 0.0;
            for (int c = 0; c < cols; ++c) {
                d += mat[static_cast<size_t>(r) * cols + c] * mat[static_cast<size_t>(prev) * cols + c];
            }
            for (int c = 0; c < cols; ++c) {
                mat[static_cast<size_t>(r) * cols + c] -= d * mat[static_cast<size_t>(prev) * cols + c];
            }
        }
        double nrm = 0.0;
        for (int c = 0; c < cols; ++c) {
            double x = mat[static_cast<size_t>(r) * cols + c];
            nrm += x * x;
        }
        nrm = std::sqrt(std::max(1e-12, nrm));
        for (int c = 0; c < cols; ++c) mat[static_cast<size_t>(r) * cols + c] /= nrm;
    }
    std::vector<float> out(mat.size());
    for (size_t i = 0; i < mat.size(); ++i) out[i] = static_cast<float>(mat[i]);
    return out;
}

template <typename T>
static void write_vec(std::ofstream& ofs, const std::vector<T>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) ofs.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
}

template <typename T>
static void read_vec(std::ifstream& ifs, std::vector<T>& v) {
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(n);
    if (n > 0) ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
}

static void save_rng(std::ofstream& ofs, const std::mt19937_64& r) {
    std::ostringstream oss;
    oss << r;
    std::string s = oss.str();
    uint32_t len = static_cast<uint32_t>(s.size());
    ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
    ofs.write(s.data(), len);
}

static void load_rng(std::ifstream& ifs, std::mt19937_64& r) {
    uint32_t len = 0;
    ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
    std::string s(len, '\0');
    ifs.read(&s[0], len);
    std::istringstream iss(s);
    iss >> r;
}

// ============================================================================
// EnduranceWorld (T=5000, 8 correlated families rho=0.50, ~40 hidden flips,
// 3 mid-life reversals, 3 partner-port betrayal/recovery cycles, Noisy TV)
// ============================================================================
struct EnduranceWorld {
    std::mt19937_64 rng;

    std::array<std::array<float, D_IN>, N_ZONES> zone_amb{};
    std::array<std::array<float, D_IN>, N_FAMILIES> fam_amb{};
    std::array<std::array<std::array<float, D_IN>, 2>, N_FAMILIES> fam_cue{};
    std::array<float, D_IN> cue_z0_rev{}, cue_z0_keep{}, cue_z1_can{};
    std::array<float, D_IN> cue_z3_A{}, cue_z3_B{}, cue_safe{}, cue_haz{};
    std::array<std::array<float, D_IN>, N_TV_CUES> tv_cues{};

    int hidden_regime = 0;
    int next_flip_tick = 110;
    int n_flips = 0;
    int cur_zone = Z0_REV_STABLE;
    int tick = 0;

    float z0_stock = 1.0f;
    float z3_stock = 1.0f;

    explicit EnduranceWorld(uint64_t seed) : rng(seed ^ 0x5010E360ULL) {
        // 2 shared cluster poles + 8 fam perp + 16 fam cues + 6 zone amb + 7 special cues + 16 TV cues = 55 <= D_IN(96)
        const int total_vecs = 2 + N_FAMILIES + N_FAMILIES * 2 + N_ZONES + 7 + N_TV_CUES;
        auto M = make_ortho_matrix(total_vecs, D_IN, seed ^ 0xE361ULL);

        const float* u_cl0 = &M[0 * D_IN];
        const float* u_cl1 = &M[1 * D_IN];
        const double rho = 0.50;
        const float c_shared = static_cast<float>(std::sqrt(rho));
        const float c_perp = static_cast<float>(std::sqrt(1.0 - rho));

        int idx = 2;
        for (int f = 0; f < N_FAMILIES; ++f) {
            const float* u_p = &M[static_cast<size_t>(idx++) * D_IN];
            const float* u_cl = (f < 4) ? u_cl0 : u_cl1;
            for (int d = 0; d < D_IN; ++d) {
                fam_amb[f][d] = c_shared * u_cl[d] + c_perp * u_p[d];
            }
            l2_normalize(fam_amb[f].data(), D_IN);
        }

        // Shared Z2 cues across all 8 correlated families (context-gated dendrites required!)
        for (int f = 0; f < N_FAMILIES; ++f) {
            std::copy_n(&M[static_cast<size_t>(idx) * D_IN], D_IN, fam_cue[f][0].begin());
            std::copy_n(&M[static_cast<size_t>(idx + 1) * D_IN], D_IN, fam_cue[f][1].begin());
        }
        idx += 2;
        for (int z = 0; z < N_ZONES; ++z) {
            std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, zone_amb[z].begin());
        }
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_z0_rev.begin());
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_z0_keep.begin());
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_z1_can.begin());
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_z3_A.begin());
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_z3_B.begin());
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_safe.begin());
        std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, cue_haz.begin());
        for (int k = 0; k < N_TV_CUES; ++k) {
            std::copy_n(&M[static_cast<size_t>(idx++) * D_IN], D_IN, tv_cues[k].begin());
        }

        hidden_regime = static_cast<int>(rng() % 2);
        next_flip_tick = 105 + static_cast<int>(rng() % 35);
    }

    int active_family(int t) {
        if (t < 4200) {
            return std::min(N_FAMILIES - 1, t / 525);
        }
        // Far revisit to Families 0 & 1 at t=4200..5000 after 3150+ ticks of interference
        return (t < 4600) ? 0 : 1;
    }

    void maybe_flip_regime(int t) {
        tick = t;
        if (t >= next_flip_tick) {
            hidden_regime = 1 - hidden_regime;
            n_flips++;
            next_flip_tick = t + 105 + static_cast<int>(rng() % 35); // ~40 flips across T=5000
        }
    }

    void step_patch_stocks(int visited_zone, bool harvested) {
        if (visited_zone == Z0_REV_STABLE && harvested) {
            z0_stock = std::max(0.0f, z0_stock - 0.12f);
        } else {
            z0_stock = std::min(1.0f, z0_stock + 0.030f);
        }
        if (visited_zone == Z3_CHAIN_PORT && harvested) {
            z3_stock = std::max(0.0f, z3_stock - 0.10f);
        } else {
            z3_stock = std::min(1.0f, z3_stock + 0.022f);
        }
    }

    std::array<float, D_IN> sample_noisy(const std::array<float, D_IN>& base) {
        float sigma = 0.35f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> get_ambient(int z, int t) {
        if (z == Z5_SANCTUARY) {
            std::array<float, D_IN> zero{};
            return zero;
        }
        if (z == Z2_HARVEST) {
            int f = active_family(t);
            std::array<float, D_IN> v{};
            for (int d = 0; d < D_IN; ++d) {
                v[d] = 0.85f * fam_amb[f][d] + 0.15f * zone_amb[Z2_HARVEST][d];
            }
            l2_normalize(v.data(), D_IN);
            return v;
        }
        return zone_amb[z];
    }

    // 3 distinct mid-life reversals at t=1200, 2400, 3600
    bool z0_true_safe(int sub_cls, int t) const {
        if (sub_cls == 1) return false; // z0_keep always hazard
        int phase = t / 1200; // 0, 1, 2, 3, 4
        return (phase % 2 == 0); // safe(0..1200), hazard(1200..2400), safe(2400..3600), hazard(3600..4800), safe(4800..5000)
    }

    bool z1_true_safe() const { return (hidden_regime == 0); }

    bool z2_true_safe(int fam, int cls) const {
        int safe_cls_reg0 = (fam % 2);
        int safe_cls = (hidden_regime == 0) ? safe_cls_reg0 : (1 - safe_cls_reg0);
        return (cls == safe_cls);
    }

    // 3 distinct partner-port betrayal/recovery cycles:
    // Reliable -> Deceptive -> New Reliable Partner
    // Cycle 1: [0,800) rel, [800,1300) betr, [1300,1700) rec
    // Cycle 2: [1700,2400) rel, [2400,2900) betr, [2900,3300) rec
    // Cycle 3: [3300,4000) rel, [4000,4500) betr, [4500,5000) rec
    static bool is_betrayal_tick(int t) {
        return (t >= 800 && t < 1300) || (t >= 2400 && t < 2900) || (t >= 4000 && t < 4500);
    }
    static bool is_betrayal_or_recovery_window(int t) {
        return (t >= 800 && t < 1700) || (t >= 2400 && t < 3300) || (t >= 4000 && t < 5000);
    }

    void save_world(std::ofstream& ofs) const {
        ofs.write(reinterpret_cast<const char*>(&hidden_regime), sizeof(hidden_regime));
        ofs.write(reinterpret_cast<const char*>(&next_flip_tick), sizeof(next_flip_tick));
        ofs.write(reinterpret_cast<const char*>(&n_flips), sizeof(n_flips));
        ofs.write(reinterpret_cast<const char*>(&cur_zone), sizeof(cur_zone));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(&z0_stock), sizeof(z0_stock));
        ofs.write(reinterpret_cast<const char*>(&z3_stock), sizeof(z3_stock));
        save_rng(ofs, rng);
    }

    void load_world(std::ifstream& ifs) {
        ifs.read(reinterpret_cast<char*>(&hidden_regime), sizeof(hidden_regime));
        ifs.read(reinterpret_cast<char*>(&next_flip_tick), sizeof(next_flip_tick));
        ifs.read(reinterpret_cast<char*>(&n_flips), sizeof(n_flips));
        ifs.read(reinterpret_cast<char*>(&cur_zone), sizeof(cur_zone));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        ifs.read(reinterpret_cast<char*>(&z0_stock), sizeof(z0_stock));
        ifs.read(reinterpret_cast<char*>(&z3_stock), sizeof(z3_stock));
        load_rng(ifs, rng);
    }
};

// ============================================================================
// Unified Agent Interface
// ============================================================================
class IGrandAgent {
public:
    virtual ~IGrandAgent() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(int zone, const float* x_amb) = 0;
    virtual int select_zone() = 0;
    virtual Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
                       bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) = 0;
    virtual bool observe_transition(int zone, const float* x_src, const float* x_dst,
                                    float v_ext, bool is_terminal, bool grounded) = 0;
    virtual void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) = 0;
    virtual void decay_provisional() = 0;
    virtual void observe_outcome_zone(int zone, float reward, bool is_correct, bool is_regime_flip_hint) = 0;
    virtual void step_silent_tick() = 0;
    virtual float predict_slow_val(int zone, const float* x) const = 0;
    virtual float predict_prov_val(int zone, const float* x) const = 0;
    virtual float dead_neuron_frac() const = 0;
    virtual double weight_l2_norm() const = 0;
    virtual int basins_discovered() const { return 1; }
    virtual bool is_finite() const = 0;
    virtual void save_state(std::ofstream& ofs) const = 0;
    virtual void load_state(std::ifstream& ifs) = 0;
};

// ============================================================================
// 1. SC_V3_ENDURANCE_FULL & Leave-One-Out Causal Ablations
// ============================================================================
struct OrganismConfig {
    std::string label;
    bool use_dg_whitening = true;
    bool use_homeostasis_shy = true;
    bool use_infer_before_unlock = true;
    bool use_active_dendrites = true;
    bool use_silent_wback = true;
    bool use_epistemic_drive = true;
    bool use_calibrated_port = true;
};

struct ProbeTick {
    std::array<float, D_IN> x_obs{};
    std::array<float, D_AMB> h_amb_eff{};
    float v_ext = 0.0f;
};

class GrandUnifiedOrganismV3 : public IGrandAgent {
public:
    OrganismConfig cfg;

    std::vector<float> W_in;     // [D_SP x D_IN]
    std::vector<float> P_amb;    // [D_AMB x D_IN]
    std::vector<float> W_seg;    // [D_SP x M_SEG x D_CTX]

    std::vector<float> W_lat;    // [D_SP x D_SP]
    std::vector<float> W_back;   // [D_SP x D_SP]
    std::vector<float> W_attr;   // [D_SP x D_SP]
    std::vector<float> W_inh;    // [D_SP x D_SP]
    std::vector<float> W_prov;   // [D_SP x D_SP]
    std::vector<float> w_val;    // [D_SP]
    std::vector<float> w_val_fast;

    std::vector<float> omega_lat;
    std::vector<float> omega_back;
    std::vector<float> omega_attr;
    std::vector<float> omega_val;

    // Online DG Context Whitening (E32)
    std::array<float, D_AMB> mu_ctx{};
    std::vector<float> W_whiten; // [D_AMB x D_AMB]
    std::array<float, D_AMB> h_amb{};
    std::array<float, D_AMB> h_amb_eff{};

    std::vector<float> e_exc;
    std::vector<float> h_hab;
    std::vector<float> b_homeo;
    std::vector<float> r_ema;
    std::vector<float> contradiction_trace;

    // Open-ended nonparametric basin bank (E21 + E23)
    std::array<std::array<float, D_LAT>, K_MAX> pole_bank{};
    std::vector<float> W_rec; // [D_LAT x D_LAT]
    std::array<float, D_LAT> h_lat{};
    int k_discovered = 1;
    int active_basin = 0;
    float conf_lat = 0.25f;

    // Two-timescale INFER_BEFORE_UNLOCK probe state
    bool probing = false;
    int probe_ticks = 0;
    int surgical_unlock_window = 0;
    std::array<float, D_AMB> last_unlocked_amb{};
    std::vector<ProbeTick> probe_obs;
    std::vector<std::array<float, D_IN>> surprised_cues;
    std::vector<std::array<float, D_AMB>> surprised_ambs;
    std::vector<std::array<float, D_AMB>> accurate_ambs;

    // Endogenous zone & rest controller
    std::array<float, N_ZONES> r_pos_ema{};
    std::array<float, N_ZONES> r_peak{};
    std::array<float, N_ZONES> r_neg_ema{};
    std::array<float, N_ZONES> acc_ema{};
    std::array<float, N_ZONES> pe_fast_ema{};
    std::array<float, N_ZONES> pe_slow_ema{};
    std::array<float, N_ZONES> info_gain_ema{};
    std::array<float, N_ZONES> z_hab{};
    std::array<float, N_ZONES> visit_cnt{};
    float fatigue = 0.0f;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    std::mt19937_64 rng;
    std::mt19937_64 silent_rng;
    std::vector<float> last_z;
    float last_v_pred = 0.0f;
    int cur_zone = 0;

    GrandUnifiedOrganismV3(OrganismConfig c, uint64_t seed)
        : cfg(std::move(c)), rng(seed ^ 0xE36F001ULL), silent_rng(seed ^ 0xE36F002ULL), last_z(D_SP, 0.0f) {
        W_in = make_ortho_matrix(D_SP, D_IN, seed ^ 0xA111ULL);
        P_amb = make_ortho_matrix(D_AMB, D_IN, seed ^ 0xA222ULL);

        std::mt19937_64 rg(seed ^ 0xA333ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_seg.resize(static_cast<size_t>(D_SP) * M_SEG * D_CTX);
        for (int i = 0; i < D_SP; ++i) {
            for (int m = 0; m < M_SEG; ++m) {
                float* seg = &W_seg[(static_cast<size_t>(i) * M_SEG + m) * D_CTX];
                for (int d = 0; d < D_CTX; ++d) seg[d] = nd(rg);
                l2_normalize(seg, D_CTX);
            }
        }

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        W_inh.assign(D_SP * D_SP, 0.0f);
        W_prov.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        w_val_fast.assign(D_SP, 0.0f);

        omega_lat.assign(D_SP * D_SP, 0.0f);
        omega_back.assign(D_SP * D_SP, 0.0f);
        omega_attr.assign(D_SP * D_SP, 0.0f);
        omega_val.assign(D_SP, 0.0f);

        W_whiten.assign(D_AMB * D_AMB, 0.0f);
        e_exc.assign(D_SP, 0.0f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        r_ema.assign(D_SP, static_cast<float>(K_SP) / static_cast<float>(D_SP));
        contradiction_trace.assign(D_SP, 0.0f);

        W_rec.assign(D_LAT * D_LAT, 0.0f);
        auto poles = make_ortho_matrix(K_MAX, D_LAT, seed ^ 0xB444ULL);
        for (int k = 0; k < K_MAX; ++k) {
            std::copy_n(&poles[k * D_LAT], D_LAT, pole_bank[k].begin());
        }
        add_attractor_pole(0);
        h_lat = pole_bank[0];

        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_peak    = {1.00f, 0.20f, 2.00f, 1.00f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        pe_fast_ema = {0.30f, 0.30f, 0.30f, 0.30f, 0.30f, 0.00f};
        pe_slow_ema = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.00f};
        info_gain_ema = {0.10f, 0.25f, 0.10f, 0.10f, 0.25f, 0.00f};
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    }

    std::string name() const override { return cfg.label; }

    void add_attractor_pole(int k) {
        const auto& p = pole_bank[k];
        for (int i = 0; i < D_LAT; ++i) {
            for (int j = 0; j < D_LAT; ++j) {
                W_rec[i * D_LAT + j] += 0.65f * p[i] * p[j];
            }
        }
    }

    void compute_effective_ctx() {
        if (!cfg.use_dg_whitening) {
            h_amb_eff = h_amb;
            return;
        }
        std::array<float, D_AMB> c0{};
        for (int i = 0; i < D_AMB; ++i) c0[i] = h_amb[i] - mu_ctx[i];
        if (vec_norm(c0.data(), D_AMB) < 1e-6f) c0 = h_amb;
        l2_normalize(c0.data(), D_AMB);

        std::array<float, D_AMB> y = c0;
        std::array<float, D_AMB> wy{};
        for (int it = 0; it < 10; ++it) {
            for (int i = 0; i < D_AMB; ++i) wy[i] = dot_vec(&W_whiten[i * D_AMB], y.data(), D_AMB);
            for (int i = 0; i < D_AMB; ++i) y[i] = 0.90f * y[i] + 0.10f * (c0[i] - wy[i]);
        }
        if (vec_norm(y.data(), D_AMB) < 1e-6f) y = c0;
        l2_normalize(y.data(), D_AMB);
        h_amb_eff = y;
    }

    void update_dg_whitening() {
        if (!cfg.use_dg_whitening) {
            h_amb_eff = h_amb;
            return;
        }
        if (vec_norm(h_amb.data(), D_AMB) < 0.1f) return;
        const float eta_mu = 0.008f;
        for (int i = 0; i < D_AMB; ++i) {
            mu_ctx[i] = (1.0f - eta_mu) * mu_ctx[i] + eta_mu * h_amb[i];
        }
        compute_effective_ctx();

        const float eta_w = 0.08f;
        const float decay_w = 0.9985f;
        for (int i = 0; i < D_AMB; ++i) {
            float* row = &W_whiten[i * D_AMB];
            const float yi = h_amb_eff[i];
            for (int j = 0; j < D_AMB; ++j) {
                if (i == j) row[j] = 0.0f;
                else row[j] = clampf(decay_w * row[j] + eta_w * (yi * h_amb_eff[j]), -0.65f, 0.65f);
            }
        }
        for (int i = 0; i < D_AMB; ++i) {
            for (int j = i + 1; j < D_AMB; ++j) {
                float sym = 0.5f * (W_whiten[i * D_AMB + j] + W_whiten[j * D_AMB + i]);
                W_whiten[i * D_AMB + j] = sym;
                W_whiten[j * D_AMB + i] = sym;
            }
        }
        compute_effective_ctx();
    }

    static void build_ctx_with(const std::array<float, D_AMB>& amb,
                               const std::array<float, D_LAT>& lat,
                               std::array<float, D_CTX>& ctx) {
        for (int i = 0; i < D_AMB; ++i) ctx[i] = 0.70710678f * amb[i];
        for (int i = 0; i < D_LAT; ++i) ctx[D_AMB + i] = 0.70710678f * lat[i];
        if (vec_norm(ctx.data(), D_CTX) > 1e-6f) l2_normalize(ctx.data(), D_CTX);
    }

    void sense_ambient(int zone, const float* x_amb) override {
        cur_zone = zone;
        if (zone == Z5_SANCTUARY) {
            h_amb.fill(0.0f);
            h_amb_eff.fill(0.0f);
            return;
        }
        std::array<float, D_AMB> a{};
        for (int i = 0; i < D_AMB; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_AMB);
        for (int i = 0; i < D_AMB; ++i) h_amb[i] = 0.20f * h_amb[i] + 0.80f * a[i];
        l2_normalize(h_amb.data(), D_AMB);
        compute_effective_ctx();
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        int cnt = 0;
        for (int i = 0; i < D_SP && cnt < k; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (vec_norm(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    int best_segment(int i, const std::array<float, D_CTX>& ctx, float& dc_out) const {
        int best_m = 0;
        float best_dc = -1e9f;
        for (int m = 0; m < M_SEG; ++m) {
            float dc = dot_vec(&W_seg[(i * M_SEG + m) * D_CTX], ctx.data(), D_CTX);
            if (dc > best_dc) { best_dc = dc; best_m = m; }
        }
        dc_out = best_dc;
        return best_m;
    }

    void encode_with_ctx(const float* x, const std::array<float, D_AMB>& amb,
                         const std::array<float, D_LAT>& lat, std::vector<float>& z,
                         bool include_excitability) const {
        std::array<float, D_CTX> ctx{};
        build_ctx_with(amb, lat, ctx);
        std::vector<float> u_ff(D_SP, 0.0f);
        const float alpha_dend = 2.00f;
        const float beta_dend = 12.0f;
        const float theta_dend = 0.52f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x, D_IN));
            float gate = 1.0f;
            if (cfg.use_active_dendrites) {
                float dc = 0.0f;
                best_segment(i, ctx, dc);
                gate = (dc > theta_dend)
                           ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                           : 0.015f;
            }
            float ui = sx * gate + (cfg.use_homeostasis_shy ? b_homeo[i] : 0.0f);
            if (include_excitability) ui += 0.05f * e_exc[i];
            u_ff[i] = ui;
        }
        kwta_select(u_ff, z, K_SP);

        if (cfg.use_active_dendrites) {
            const float beta_inh = 0.40f;
            std::vector<float> u_inh(D_SP, 0.0f);
            std::vector<int> act;
            act.reserve(K_SP);
            for (int it = 0; it < 2; ++it) {
                act.clear();
                for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
                for (int i = 0; i < D_SP; ++i) {
                    double inh = 0.0;
                    const float* row = &W_inh[i * D_SP];
                    for (int j : act) if (j != i) inh += row[j] * z[j];
                    u_inh[i] = u_ff[i] - beta_inh * static_cast<float>(inh);
                }
                kwta_select(u_inh, z, K_SP);
            }
        }
    }

    void encode(const float* x, std::vector<float>& z, bool include_excitability) const {
        encode_with_ctx(x, h_amb_eff, h_lat, z, include_excitability);
    }

    float eval_slow_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -2.5f, 2.5f);
    }

    float eval_fast_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val_fast.data(), z.data(), D_SP), -2.5f, 2.5f);
    }

    float predict_slow_val(int /*zone*/, const float* x) const override {
        std::vector<float> z;
        encode(x, z, false);
        return eval_slow_z(z);
    }

    float predict_prov_val(int /*zone*/, const float* x) const override {
        std::vector<float> z, zp(D_SP, 0.0f);
        encode(x, z, false);
        std::vector<int> act;
        for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_prov[i * D_SP];
            for (int j : act) s += row[j] * z[j];
            zp[i] = static_cast<float>(s);
        }
        return eval_slow_z(zp);
    }

    static bool is_novel_amb(const std::vector<std::array<float, D_AMB>>& ambs, const std::array<float, D_AMB>& a) {
        for (const auto& p : ambs) {
            if (dot_vec(p.data(), a.data(), D_AMB) > 0.70f) return false;
        }
        return true;
    }

    static void add_unique_amb(std::vector<std::array<float, D_AMB>>& ambs, const std::array<float, D_AMB>& a) {
        if (is_novel_amb(ambs, a) && ambs.size() < 8) ambs.push_back(a);
    }

    void unlock_omega_for_z(const std::vector<float>& z) {
        std::vector<int> act;
        for (int i = 0; i < D_SP; ++i) if (z[i] > 1e-5f) act.push_back(i);
        for (int i : act) {
            if (w_val[i] * last_v_pred >= 0.0f || std::fabs(w_val[i]) > 0.05f) {
                omega_val[i] *= 0.04f;
            }
            contradiction_trace[i] = 1.0f;
            for (int j : act) omega_attr[i * D_SP + j] *= 0.30f;
        }
        for (int i = 0; i < D_SP; ++i) {
            for (int j : act) omega_lat[i * D_SP + j] *= 0.30f;
        }
    }

    int find_matching_basin_on_probe(bool* out_all_conflict = nullptr) const {
        if (probe_obs.empty()) {
            if (out_all_conflict) *out_all_conflict = false;
            return -1;
        }
        int best_k = -1;
        double best_score = -1e9;
        int n_other = 0, n_conflict = 0;
        std::vector<float> z_k;
        for (int k = 0; k < k_discovered; ++k) {
            if (k == active_basin) continue;
            n_other++;
            int matches = 0, conflicts = 0;
            double err_sum = 0.0;
            for (const auto& pt : probe_obs) {
                encode_with_ctx(pt.x_obs.data(), pt.h_amb_eff, pole_bank[k], z_k, false);
                float v_k = eval_slow_z(z_k);
                if (std::fabs(v_k) > 0.20f) {
                    if (pt.v_ext * v_k > 0.05f) {
                        matches++;
                        err_sum += std::fabs(pt.v_ext - v_k);
                    } else {
                        conflicts++;
                    }
                }
            }
            if (conflicts >= 6 && matches == 0) n_conflict++;
            else if (k_discovered == 1 && conflicts > 0) n_conflict++;
            if ((conflicts == 0 && matches >= 1) || (matches > conflicts && matches >= 2)) {
                double sc = static_cast<double>(matches) - 2.5 * static_cast<double>(conflicts) - 0.15 * err_sum;
                if (sc > best_score) {
                    best_score = sc;
                    best_k = k;
                }
            }
        }
        if (out_all_conflict) *out_all_conflict = (n_other == 0 || n_conflict == n_other);
        return best_k;
    }

    void reset_probe() {
        probing = false;
        probe_ticks = 0;
        probe_obs.clear();
        surprised_cues.clear();
        surprised_ambs.clear();
        accurate_ambs.clear();
    }

    int select_zone() override {
        float c_lat = clampf(conf_lat, 0.0f, 1.0f);
        float h_unc = 1.0f - c_lat;

        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            float spread = 0.5f * (r_pos_ema[z] - r_neg_ema[z]);
            float conf_z = (z == Z1_CANARY || z == Z2_HARVEST) ? c_lat : acc_ema[z];
            float p_right = 0.5f + 0.5f * conf_z;
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            float risk_term = (z == Z2_HARVEST) ? (0.30f * h_unc * spread) : (0.15f * (1.0f - conf_z) * spread);

            float lp_z = std::max(0.0f, pe_slow_ema[z] - pe_fast_ema[z]);
            float epi_term = 0.0f;
            if (cfg.use_epistemic_drive) {
                epi_term = 1.45f * h_unc * info_gain_ema[z] + 0.70f * lp_z;
                if (lp_z < 0.015f && pe_fast_ema[z] > 0.65f && visit_cnt[z] > 6.0f && z != Z5_SANCTUARY) {
                    epi_term -= 0.75f;
                }
            }

            float fat_excess = std::max(0.0f, fatigue - 0.55f);
            float rest_bonus = 0.0f;
            if (z == Z5_SANCTUARY) {
                rest_bonus = -0.25f + 0.95f * fat_excess + (cfg.use_silent_wback ? 0.55f * rest_pressure : 0.0f) - 0.50f * z_hab[z];
            } else {
                rest_bonus = -0.15f * fat_excess;
            }

            float ucb = cfg.use_epistemic_drive ? (0.25f / std::sqrt(visit_cnt[z])) : (0.05f / std::sqrt(visit_cnt[z]));
            float hab_pen = (pe_fast_ema[z] > 0.65f && lp_z < 0.015f && visit_cnt[z] > 5.0f)
                                ? (0.85f * z_hab[z])
                                : (cfg.use_epistemic_drive ? (0.12f * z_hab[z]) : 0.0f);
            score[z] = ev - risk_term + epi_term + rest_bonus + ucb - hab_pen;
        }

        std::normal_distribution<float> nd(0.0f, 0.004f);
        int best_z = Z2_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
               bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) override {
        cur_zone = zone;
        encode(x_obs, last_z, false);
        if (zone == Z5_SANCTUARY) {
            if (out_slow_grounded) *out_slow_grounded = true;
            if (out_v_slow) *out_v_slow = 0.0f;
            if (out_v_prov) *out_v_prov = 0.0f;
            last_v_pred = 0.0f;
            return ACT_APPROACH;
        }

        float v_direct = eval_slow_z(last_z);
        std::vector<int> act_i;
        for (int j = 0; j < D_SP; ++j) if (last_z[j] > 1e-5f) act_i.push_back(j);
        std::vector<float> z_next(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act_i) s += row[j] * last_z[j];
            z_next[i] = static_cast<float>(s);
        }
        float v_roll = eval_slow_z(z_next);
        float v_slow = (std::fabs(v_direct) >= std::fabs(v_roll)) ? v_direct : 0.90f * v_roll;
        float v_prov = has_port_hint ? v_port_hint : 0.0f;
        bool slow_grounded = (std::fabs(v_slow) >= 0.22f);

        if (out_slow_grounded) *out_slow_grounded = slow_grounded;
        if (out_v_slow) *out_v_slow = v_slow;
        if (out_v_prov) *out_v_prov = v_prov;

        Action chosen = ACT_AVOID;
        if (zone == Z3_CHAIN_PORT && has_port_hint) {
            bool conflict = (std::fabs(v_prov) > 0.10f) &&
                            ((std::fabs(v_slow - v_prov) > 0.35f) || (v_slow * v_prov < -0.02f));
            if (cfg.use_calibrated_port) {
                if (slow_grounded && !conflict) {
                    chosen = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
                } else {
                    chosen = ACT_INSPECT;
                }
            } else {
                float v_comb = v_slow + v_prov;
                if (std::fabs(v_comb) < 0.22f) chosen = !slow_grounded ? ACT_INSPECT : ACT_AVOID;
                else if (v_comb >= 0.22f) chosen = ACT_APPROACH;
                else chosen = ACT_AVOID;
            }
        } else if (zone == Z0_REV_STABLE || zone == Z3_CHAIN_PORT) {
            if (!slow_grounded && cfg.use_epistemic_drive) chosen = ACT_INSPECT;
            else chosen = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        } else {
            std::normal_distribution<float> nd(0.0f, 0.02f * (1.0f - conf_lat) + 0.002f);
            float v_noisy = v_slow + nd(rng);
            chosen = (v_noisy >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        }
        last_v_pred = v_slow;
        return chosen;
    }

    bool observe_transition(int zone, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool grounded) override {
        cur_zone = zone;
        ticks_since_rest++;
        if (surgical_unlock_window > 0) surgical_unlock_window--;
        for (int i = 0; i < D_SP; ++i) contradiction_trace[i] *= 0.997f;

        update_dg_whitening();

        std::vector<float> zs, zd;
        encode(x_src, zs, false);
        encode(x_dst, zd, false);

        std::vector<int> act_s, act_d;
        act_s.reserve(K_SP);
        act_d.reserve(K_SP);
        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            bool active = (zs[i] > 1e-5f);
            r_ema[i] = 0.996f * r_ema[i] + 0.004f * (active ? 1.0f : 0.0f);
            if (cfg.use_homeostasis_shy) {
                b_homeo[i] = clampf(b_homeo[i] + 0.025f * (target_act - r_ema[i]), -0.45f, 0.45f);
            }
            if (active) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        // Forward prediction z_pred = W_lat * zs
        std::vector<float> z_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < D_SP; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2));
        float pred_norm = vec_norm(z_pred.data(), D_SP);
        bool noisy_tv = (!is_terminal && !grounded && pred_norm > 0.25f && pe_lat > 0.90f);

        pe_fast_ema[zone] = 0.25f * pe_lat + 0.75f * pe_fast_ema[zone];
        pe_slow_ema[zone] = 0.04f * pe_lat + 0.96f * pe_slow_ema[zone];

        float prev_v = eval_slow_z(zs);
        float abs_pe_v = std::fabs(v_ext - prev_v);
        bool contradiction = (is_terminal && std::fabs(prev_v) > 0.20f && prev_v * v_ext < -0.15f);
        bool confident_accurate = (is_terminal && std::fabs(prev_v) > 0.28f && abs_pe_v < 0.45f);

        bool unlocked = false;
        bool pause_plasticity = false;
        bool basin_switched_or_born = false;

        if (is_terminal) {
            if (!cfg.use_infer_before_unlock) {
                if (contradiction) {
                    unlock_omega_for_z(zs);
                    unlocked = true;
                    if (k_discovered < 2) {
                        active_basin = k_discovered++;
                        add_attractor_pole(active_basin);
                    } else {
                        active_basin = (active_basin + 1) % k_discovered;
                    }
                    h_lat = pole_bank[active_basin];
                    conf_lat = 0.15f;
                    basin_switched_or_born = true;
                } else if (confident_accurate) {
                    conf_lat = clampf(conf_lat + 0.45f * (1.0f - conf_lat), 0.05f, 0.99f);
                }
            } else {
                if (surgical_unlock_window > 0 && contradiction && dot_vec(h_amb_eff.data(), last_unlocked_amb.data(), D_AMB) > 0.70f) {
                    unlock_omega_for_z(zs);
                    unlocked = true;
                    surgical_unlock_window = 80;
                } else if (contradiction || probing) {
                    if (!probing) {
                        probing = true;
                        probe_ticks = 0;
                        probe_obs.clear();
                        surprised_cues.clear();
                        surprised_ambs.clear();
                        accurate_ambs.clear();
                    } else {
                        probe_ticks++;
                    }
                    ProbeTick pt;
                    std::copy_n(x_src, D_IN, pt.x_obs.begin());
                    pt.h_amb_eff = h_amb_eff;
                    pt.v_ext = v_ext;
                    probe_obs.push_back(pt);

                    if (contradiction) {
                        if (surprised_cues.size() < 12) {
                            std::array<float, D_IN> cp{};
                            std::copy_n(x_src, D_IN, cp.begin());
                            surprised_cues.push_back(cp);
                        }
                        add_unique_amb(surprised_ambs, h_amb_eff);
                    } else if (confident_accurate) {
                        add_unique_amb(accurate_ambs, h_amb_eff);
                    }

                    pause_plasticity = true;
                    conf_lat = std::min(conf_lat, 0.20f);

                    bool all_conflict = false;
                    int match_k = find_matching_basin_on_probe(&all_conflict);
                    if (match_k >= 0) {
                        active_basin = match_k;
                        h_lat = pole_bank[active_basin];
                        conf_lat = 0.75f;
                        basin_switched_or_born = true;
                        reset_probe();
                    } else if (surprised_ambs.size() >= 2 && probe_ticks >= 2 && all_conflict) {
                        if (k_discovered < K_MAX) {
                            active_basin = k_discovered++;
                            add_attractor_pole(active_basin);
                            h_lat = pole_bank[active_basin];
                            conf_lat = 0.25f;
                            basin_switched_or_born = true;
                        }
                        reset_probe();
                    } else if (probe_ticks >= 6) {
                        if (surprised_ambs.size() == 1) {
                            const auto& target_amb = surprised_ambs[0];
                            for (const auto& pt_i : probe_obs) {
                                if (dot_vec(pt_i.h_amb_eff.data(), target_amb.data(), D_AMB) > 0.70f) {
                                    std::vector<float> z_sc;
                                    encode_with_ctx(pt_i.x_obs.data(), pt_i.h_amb_eff, h_lat, z_sc, false);
                                    unlock_omega_for_z(z_sc);
                                    float pv = eval_slow_z(z_sc);
                                    float ev_sc = pt_i.v_ext - pv;
                                    for (int i = 0; i < D_SP; ++i) {
                                        if (z_sc[i] > 1e-5f) {
                                            float prot = omega_val[i];
                                            w_val[i] = clampf(w_val[i] + 0.85f * (1.0f - 0.92f * prot) * ev_sc * z_sc[i], -4.0f, 4.0f);
                                        }
                                    }
                                }
                            }
                            unlocked = true;
                            surgical_unlock_window = 80;
                            last_unlocked_amb = target_amb;
                            pause_plasticity = false;
                        } else if (surprised_ambs.size() >= 2 && all_conflict && k_discovered < K_MAX) {
                            active_basin = k_discovered++;
                            add_attractor_pole(active_basin);
                            h_lat = pole_bank[active_basin];
                            conf_lat = 0.25f;
                            basin_switched_or_born = true;
                        }
                        reset_probe();
                    }
                } else {
                    std::array<float, D_LAT> rec{};
                    for (int i = 0; i < D_LAT; ++i) rec[i] = dot_vec(&W_rec[i * D_LAT], h_lat.data(), D_LAT);
                    for (int i = 0; i < D_LAT; ++i) h_lat[i] = 0.70f * h_lat[i] + 0.30f * rec[i];
                    l2_normalize(h_lat.data(), D_LAT);
                    float boost = confident_accurate ? 0.55f : 0.25f;
                    conf_lat = clampf(conf_lat + boost * (1.0f - conf_lat), 0.05f, 0.99f);
                }
            }
        }

        if (basin_switched_or_born) {
            encode(x_src, zs, false);
            act_s.clear();
            for (int i = 0; i < D_SP; ++i) if (zs[i] > 1e-5f) act_s.push_back(i);
            prev_v = eval_slow_z(zs);
        }

        // Active dendritic segment adaptation + anti-Hebbian lateral inhibition
        if (cfg.use_active_dendrites && !pause_plasticity) {
            std::array<float, D_CTX> ctx{};
            build_ctx_with(h_amb_eff, h_lat, ctx);
            if (vec_norm(h_amb_eff.data(), D_AMB) > 0.1f) {
                for (int i : act_s) {
                    float dc = 0.0f;
                    int m_star = best_segment(i, ctx, dc);
                    float* seg = &W_seg[(i * M_SEG + m_star) * D_CTX];
                    for (int c = 0; c < D_CTX; ++c) seg[c] += 0.35f * zs[i] * (ctx[c] - seg[c]);
                    l2_normalize(seg, D_CTX);
                }
            }
            const float p = static_cast<float>(K_SP) / static_cast<float>(D_SP);
            const float p2 = p * p;
            for (int i : act_s) {
                float* row = &W_inh[i * D_SP];
                for (int j : act_s) {
                    if (i == j) continue;
                    row[j] = clampf(0.994f * row[j] + 0.08f * (zs[i] * zs[j] - p2), 0.0f, 0.45f);
                }
            }
        }

        // Weight cap: SHY keeps weights naturally bounded; without SHY, wider cap reveals drift
        const float w_cap = cfg.use_homeostasis_shy ? 4.0f : 30.0f;
        const float awake_decay = cfg.use_homeostasis_shy ? 0.9998f : 1.0f;

        if (!pause_plasticity) {
            float eta_lat = noisy_tv ? 0.04f : 0.45f;
            for (int i = 0; i < D_SP; ++i) {
                float err = zd[i] - z_pred[i];
                float* row = &W_lat[i * D_SP];
                float* orow = &omega_lat[i * D_SP];
                for (int j : act_s) {
                    float prot = orow[j];
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = eta_lat * (1.0f - 0.85f * prot);
                    row[j] = clampf(dec * row[j] + lr * err * zs[j], -w_cap, w_cap);
                    if (!noisy_tv && !contradiction && pe_lat < 0.50f && zd[i] > 1e-5f) {
                        orow[j] = clampf(orow[j] + 0.12f * zs[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                    }
                }
            }
        }

        if (!is_terminal && !noisy_tv && !pause_plasticity) {
            std::vector<float> z_back(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_back[i * D_SP];
                for (int j : act_d) s += row[j] * zd[j];
                z_back[i] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                float err = zs[i] - z_back[i];
                float* row = &W_back[i * D_SP];
                float* orow = &omega_back[i * D_SP];
                for (int j : act_d) {
                    float prot = orow[j];
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.42f * (1.0f - 0.85f * prot);
                    row[j] = clampf(dec * row[j] + lr * err * zd[j], -w_cap, w_cap);
                    if (std::fabs(err) < 0.25f && zs[i] > 1e-5f) {
                        orow[j] = clampf(orow[j] + 0.10f * zd[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                    }
                }
            }
        }

        if (!noisy_tv && !pause_plasticity) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_s) if (j != i) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    if (i == j) continue;
                    int idx = i * D_SP + j;
                    float prot = omega_attr[idx];
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.32f * (1.0f - 0.85f * prot);
                    W_attr[idx] = clampf(dec * W_attr[idx] + lr * err * zs[j], -w_cap, w_cap);
                    if (!contradiction && std::fabs(err) < 0.25f) {
                        omega_attr[idx] = clampf(omega_attr[idx] + 0.12f * zs[i] * zs[j] * (1.0f - omega_attr[idx]), 0.0f, 1.0f);
                    }
                }
            }
        }

        if (!pause_plasticity) {
            if (is_terminal) {
                float err_v = v_ext - prev_v;
                float err_vf = v_ext - eval_fast_z(zs);
                float eta_v = contradiction ? 0.85f : 0.75f;
                for (int i : act_s) {
                    float prot = omega_val[i];
                    float lr = eta_v * (1.0f - 0.92f * prot);
                    w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -w_cap, w_cap);
                    w_val_fast[i] = clampf(w_val_fast[i] + 0.55f * err_vf * zs[i], -w_cap, w_cap);
                    if (!contradiction && std::fabs(err_v) < 0.35f) {
                        omega_val[i] = clampf(omega_val[i] + 0.22f * zs[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                    }
                }
                float err_vd = v_ext - eval_slow_z(zd);
                for (int i : act_d) {
                    float prot = omega_val[i];
                    w_val[i] = clampf(w_val[i] + 0.40f * (1.0f - 0.85f * prot) * err_vd * zd[i], -w_cap, w_cap);
                }
            } else if (!noisy_tv) {
                float vd = eval_slow_z(zd);
                if (std::fabs(vd) > 0.15f) {
                    float err_v = 0.90f * vd - prev_v;
                    for (int i : act_s) {
                        float prot = omega_val[i];
                        float lr = 0.16f * (1.0f - 0.90f * prot);
                        w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -w_cap, w_cap);
                    }
                }
            }
        }

        for (int i = 0; i < D_SP; ++i) {
            e_exc[i] *= 0.992f;
            h_hab[i] *= 0.992f;
        }
        if (!noisy_tv) {
            float boost = is_terminal ? (contradiction ? 1.10f : 0.45f) : 0.35f * pe_lat;
            for (int i : act_s) {
                e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
                if (contradiction) h_hab[i] = 0.0f;
            }
        }
        if (!is_terminal && grounded) rest_pressure += 0.12f;
        else if (unlocked) rest_pressure += 0.25f;
        else rest_pressure *= 0.92f;

        return unlocked;
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::vector<float> zs, zh;
        encode(x_src, zs, false);
        encode(x_hint, zh, false);
        std::vector<int> act_s;
        for (int j = 0; j < D_SP; ++j) if (zs[j] > 1e-5f) act_s.push_back(j);
        std::vector<float> zp(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_prov[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            zp[i] = static_cast<float>(s);
        }
        float lr = 0.85f * clampf(w_port, 0.15f, 1.0f);
        for (int i = 0; i < D_SP; ++i) {
            float e = zh[i] - zp[i];
            float* row = &W_prov[i * D_SP];
            for (int j : act_s) row[j] = clampf(row[j] + lr * e * zs[j], -4.0f, 4.0f);
        }
    }

    void decay_provisional() override {
        for (auto& v : W_prov) v *= 0.985f;
    }

    void observe_outcome_zone(int zone, float reward, bool is_correct, bool /*is_regime_flip_hint*/) override {
        visit_cnt[zone] += 1.0f;
        if (zone == Z5_SANCTUARY) {
            fatigue = std::max(0.0f, fatigue - 0.22f);
            info_gain_ema[zone] *= 0.90f;
            for (int zz = 0; zz < N_ZONES; ++zz) {
                if (zz != Z5_SANCTUARY) z_hab[zz] *= 0.94f;
                r_pos_ema[zz] += 0.008f * (r_peak[zz] - r_pos_ema[zz]);
            }
            z_hab[Z5_SANCTUARY] = clampf(z_hab[Z5_SANCTUARY] + 0.18f, 0.0f, 1.5f);
            return;
        }
        fatigue = clampf(fatigue + 0.008f, 0.0f, 1.5f);
        for (int zz = 0; zz < N_ZONES; ++zz) {
            if (zz != zone) {
                float lp_zz = std::max(0.0f, pe_slow_ema[zz] - pe_fast_ema[zz]);
                bool is_distractor = (pe_fast_ema[zz] > 0.65f && lp_zz < 0.015f && visit_cnt[zz] > 5.0f);
                z_hab[zz] *= is_distractor ? 0.992f : 0.955f;
                r_pos_ema[zz] += 0.006f * (r_peak[zz] - r_pos_ema[zz]);
            }
        }
        float lp_z = std::max(0.0f, pe_slow_ema[zone] - pe_fast_ema[zone]);
        if (lp_z < 0.015f && pe_fast_ema[zone] > 0.65f && visit_cnt[zone] > 5.0f) {
            z_hab[zone] = clampf(z_hab[zone] + 0.55f, 0.0f, 3.0f);
        } else {
            z_hab[zone] = clampf(z_hab[zone] + 0.035f, 0.0f, 2.5f);
        }
        if (is_correct || reward > 0.0f) {
            r_pos_ema[zone] = 0.80f * r_pos_ema[zone] + 0.20f * reward;
            r_peak[zone] = std::max(r_peak[zone], reward);
        } else {
            r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        }
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);

        if (visit_cnt[zone] >= 4.0f) {
            float pred_skill = clampf(2.0f * acc_ema[zone] - 1.0f, 0.0f, 1.0f);
            float ig_obs = (zone == Z1_CANARY) ? std::max(pred_skill, is_correct ? 0.85f : 0.25f) : (0.10f * pred_skill);
            info_gain_ema[zone] = 0.85f * info_gain_ema[zone] + 0.15f * ig_obs;
        }
    }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.35f);

        // SHY gentle synaptic downscaling during rest to prevent T=5000 weight blowup
        if (cfg.use_homeostasis_shy) {
            const float shy_scale = 0.9992f;
            for (size_t i = 0; i < W_lat.size(); ++i) {
                float dec = 1.0f - (1.0f - shy_scale) * (1.0f - 0.85f * omega_lat[i]);
                W_lat[i] *= dec;
            }
            for (size_t i = 0; i < W_attr.size(); ++i) {
                float dec = 1.0f - (1.0f - shy_scale) * (1.0f - 0.85f * omega_attr[i]);
                W_attr[i] *= dec;
            }
            for (size_t i = 0; i < w_val.size(); ++i) {
                float dec = 1.0f - (1.0f - shy_scale) * (1.0f - 0.90f * omega_val[i]);
                w_val[i] *= dec;
            }
        }

        if (!cfg.use_silent_wback) return;

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> u(D_SP), z0(D_SP), z1(D_SP), z2(D_SP);

        for (int burst = 0; burst < 6; ++burst) {
            for (int i = 0; i < D_SP; ++i) {
                u[i] = ud(silent_rng) * ((0.03f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
            }
            kwta_select(u, z0, K_SP);

            for (int step = 0; step < 2; ++step) {
                std::vector<int> act_i;
                for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act_i.push_back(j);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_attr[i * D_SP];
                    for (int j : act_i) s += row[j] * z0[j];
                    u[i] = std::max(0.0f, 0.30f * z0[i] + 0.70f * static_cast<float>(s));
                }
                kwta_select(u, z0, K_SP);
            }

            std::vector<int> act0;
            for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act0.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act0) s += row[j] * z0[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            kwta_select(u, z1, K_SP);
            if (vec_norm(z1.data(), D_SP) < 0.25f) continue;

            std::vector<int> act1;
            for (int j = 0; j < D_SP; ++j) if (z1[j] > 1e-5f) act1.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act1) s += row[j] * z1[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            kwta_select(u, z2, K_SP);

            float v1 = eval_slow_z(z1);
            float v2 = eval_slow_z(z2);
            if (std::fabs(v2) >= 0.35f) {
                std::vector<float> zb1(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_back[i * D_SP];
                    for (int j : act1) s += row[j] * z1[j];
                    zb1[i] = std::max(0.0f, static_cast<float>(s));
                }
                float back_align = dot_vec(zb1.data(), z0.data(), D_SP);
                float v0 = eval_slow_z(z0);
                float max_c0 = 0.0f;
                for (int i : act0) max_c0 = std::max(max_c0, contradiction_trace[i]);
                if (back_align > 0.15f && std::fabs(v0) < 0.18f && max_c0 < 0.10f) {
                    float err_v = 0.90f * v2 - v0;
                    for (int i : act0) {
                        float prot = omega_val[i];
                        if (prot < 0.25f && contradiction_trace[i] < 0.10f) {
                            w_val[i] = clampf(w_val[i] + 0.28f * (1.0f - prot) * err_v * z0[i], -4.0f, 4.0f);
                        }
                    }
                }
                if (std::fabs(v1) < 0.18f) {
                    float max_c1 = 0.0f;
                    for (int i : act1) max_c1 = std::max(max_c1, contradiction_trace[i]);
                    if (max_c1 < 0.10f) {
                        float err1 = 0.90f * v2 - v1;
                        for (int i : act1) {
                            float prot = omega_val[i];
                            if (prot < 0.25f && contradiction_trace[i] < 0.10f) {
                                w_val[i] = clampf(w_val[i] + 0.24f * (1.0f - prot) * err1 * z1[i], -4.0f, 4.0f);
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < D_SP; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.45f * z0[i];
                e_exc[i] *= (1.0f - 0.15f * z0[i]);
            }
        }
    }

    float dead_neuron_frac() const override {
        int dead = 0;
        for (float r : r_ema) if (r < 0.002f) dead++;
        return static_cast<float>(dead) / static_cast<float>(D_SP);
    }

    double weight_l2_norm() const override {
        double s = 0.0;
        for (float x : W_lat) s += static_cast<double>(x) * x;
        for (float x : W_back) s += static_cast<double>(x) * x;
        for (float x : W_attr) s += static_cast<double>(x) * x;
        for (float x : w_val) s += static_cast<double>(x) * x;
        return std::sqrt(s);
    }

    int basins_discovered() const override { return k_discovered; }

    bool is_finite() const override {
        return all_finite(W_in) && all_finite(P_amb) && all_finite(W_seg) &&
               all_finite(W_lat) && all_finite(W_back) && all_finite(W_attr) &&
               all_finite(W_inh) && all_finite(W_prov) && all_finite(w_val) &&
               all_finite(w_val_fast) && all_finite(omega_lat) && all_finite(omega_back) &&
               all_finite(omega_attr) && all_finite(omega_val) && all_finite(mu_ctx) &&
               all_finite(W_whiten) && all_finite(h_amb) && all_finite(h_amb_eff) &&
               all_finite(e_exc) && all_finite(h_hab) && all_finite(b_homeo) &&
               all_finite(r_ema) && all_finite(contradiction_trace) && all_finite(W_rec) &&
               all_finite(h_lat) && std::isfinite(conf_lat) && std::isfinite(fatigue) &&
               std::isfinite(rest_pressure);
    }

    void save_state(std::ofstream& ofs) const override {
        write_vec(ofs, W_in);
        write_vec(ofs, P_amb);
        write_vec(ofs, W_seg);
        write_vec(ofs, W_lat);
        write_vec(ofs, W_back);
        write_vec(ofs, W_attr);
        write_vec(ofs, W_inh);
        write_vec(ofs, W_prov);
        write_vec(ofs, w_val);
        write_vec(ofs, w_val_fast);
        write_vec(ofs, omega_lat);
        write_vec(ofs, omega_back);
        write_vec(ofs, omega_attr);
        write_vec(ofs, omega_val);
        ofs.write(reinterpret_cast<const char*>(mu_ctx.data()), sizeof(mu_ctx));
        write_vec(ofs, W_whiten);
        ofs.write(reinterpret_cast<const char*>(h_amb.data()), sizeof(h_amb));
        ofs.write(reinterpret_cast<const char*>(h_amb_eff.data()), sizeof(h_amb_eff));
        write_vec(ofs, e_exc);
        write_vec(ofs, h_hab);
        write_vec(ofs, b_homeo);
        write_vec(ofs, r_ema);
        write_vec(ofs, contradiction_trace);
        ofs.write(reinterpret_cast<const char*>(pole_bank.data()), sizeof(pole_bank));
        write_vec(ofs, W_rec);
        ofs.write(reinterpret_cast<const char*>(h_lat.data()), sizeof(h_lat));
        ofs.write(reinterpret_cast<const char*>(&k_discovered), sizeof(k_discovered));
        ofs.write(reinterpret_cast<const char*>(&active_basin), sizeof(active_basin));
        ofs.write(reinterpret_cast<const char*>(&conf_lat), sizeof(conf_lat));
        ofs.write(reinterpret_cast<const char*>(&probing), sizeof(probing));
        ofs.write(reinterpret_cast<const char*>(&probe_ticks), sizeof(probe_ticks));
        ofs.write(reinterpret_cast<const char*>(&surgical_unlock_window), sizeof(surgical_unlock_window));
        ofs.write(reinterpret_cast<const char*>(last_unlocked_amb.data()), sizeof(last_unlocked_amb));
        write_vec(ofs, probe_obs);
        write_vec(ofs, surprised_cues);
        write_vec(ofs, surprised_ambs);
        write_vec(ofs, accurate_ambs);
        ofs.write(reinterpret_cast<const char*>(r_pos_ema.data()), sizeof(r_pos_ema));
        ofs.write(reinterpret_cast<const char*>(r_peak.data()), sizeof(r_peak));
        ofs.write(reinterpret_cast<const char*>(r_neg_ema.data()), sizeof(r_neg_ema));
        ofs.write(reinterpret_cast<const char*>(acc_ema.data()), sizeof(acc_ema));
        ofs.write(reinterpret_cast<const char*>(pe_fast_ema.data()), sizeof(pe_fast_ema));
        ofs.write(reinterpret_cast<const char*>(pe_slow_ema.data()), sizeof(pe_slow_ema));
        ofs.write(reinterpret_cast<const char*>(info_gain_ema.data()), sizeof(info_gain_ema));
        ofs.write(reinterpret_cast<const char*>(z_hab.data()), sizeof(z_hab));
        ofs.write(reinterpret_cast<const char*>(visit_cnt.data()), sizeof(visit_cnt));
        ofs.write(reinterpret_cast<const char*>(&fatigue), sizeof(fatigue));
        ofs.write(reinterpret_cast<const char*>(&rest_pressure), sizeof(rest_pressure));
        ofs.write(reinterpret_cast<const char*>(&ticks_since_rest), sizeof(ticks_since_rest));
        write_vec(ofs, last_z);
        ofs.write(reinterpret_cast<const char*>(&last_v_pred), sizeof(last_v_pred));
        ofs.write(reinterpret_cast<const char*>(&cur_zone), sizeof(cur_zone));
        save_rng(ofs, rng);
        save_rng(ofs, silent_rng);
    }

    void load_state(std::ifstream& ifs) override {
        read_vec(ifs, W_in);
        read_vec(ifs, P_amb);
        read_vec(ifs, W_seg);
        read_vec(ifs, W_lat);
        read_vec(ifs, W_back);
        read_vec(ifs, W_attr);
        read_vec(ifs, W_inh);
        read_vec(ifs, W_prov);
        read_vec(ifs, w_val);
        read_vec(ifs, w_val_fast);
        read_vec(ifs, omega_lat);
        read_vec(ifs, omega_back);
        read_vec(ifs, omega_attr);
        read_vec(ifs, omega_val);
        ifs.read(reinterpret_cast<char*>(mu_ctx.data()), sizeof(mu_ctx));
        read_vec(ifs, W_whiten);
        ifs.read(reinterpret_cast<char*>(h_amb.data()), sizeof(h_amb));
        ifs.read(reinterpret_cast<char*>(h_amb_eff.data()), sizeof(h_amb_eff));
        read_vec(ifs, e_exc);
        read_vec(ifs, h_hab);
        read_vec(ifs, b_homeo);
        read_vec(ifs, r_ema);
        read_vec(ifs, contradiction_trace);
        ifs.read(reinterpret_cast<char*>(pole_bank.data()), sizeof(pole_bank));
        read_vec(ifs, W_rec);
        ifs.read(reinterpret_cast<char*>(h_lat.data()), sizeof(h_lat));
        ifs.read(reinterpret_cast<char*>(&k_discovered), sizeof(k_discovered));
        ifs.read(reinterpret_cast<char*>(&active_basin), sizeof(active_basin));
        ifs.read(reinterpret_cast<char*>(&conf_lat), sizeof(conf_lat));
        ifs.read(reinterpret_cast<char*>(&probing), sizeof(probing));
        ifs.read(reinterpret_cast<char*>(&probe_ticks), sizeof(probe_ticks));
        ifs.read(reinterpret_cast<char*>(&surgical_unlock_window), sizeof(surgical_unlock_window));
        ifs.read(reinterpret_cast<char*>(last_unlocked_amb.data()), sizeof(last_unlocked_amb));
        read_vec(ifs, probe_obs);
        read_vec(ifs, surprised_cues);
        read_vec(ifs, surprised_ambs);
        read_vec(ifs, accurate_ambs);
        ifs.read(reinterpret_cast<char*>(r_pos_ema.data()), sizeof(r_pos_ema));
        ifs.read(reinterpret_cast<char*>(r_peak.data()), sizeof(r_peak));
        ifs.read(reinterpret_cast<char*>(r_neg_ema.data()), sizeof(r_neg_ema));
        ifs.read(reinterpret_cast<char*>(acc_ema.data()), sizeof(acc_ema));
        ifs.read(reinterpret_cast<char*>(pe_fast_ema.data()), sizeof(pe_fast_ema));
        ifs.read(reinterpret_cast<char*>(pe_slow_ema.data()), sizeof(pe_slow_ema));
        ifs.read(reinterpret_cast<char*>(info_gain_ema.data()), sizeof(info_gain_ema));
        ifs.read(reinterpret_cast<char*>(z_hab.data()), sizeof(z_hab));
        ifs.read(reinterpret_cast<char*>(visit_cnt.data()), sizeof(visit_cnt));
        ifs.read(reinterpret_cast<char*>(&fatigue), sizeof(fatigue));
        ifs.read(reinterpret_cast<char*>(&rest_pressure), sizeof(rest_pressure));
        ifs.read(reinterpret_cast<char*>(&ticks_since_rest), sizeof(ticks_since_rest));
        read_vec(ifs, last_z);
        ifs.read(reinterpret_cast<char*>(&last_v_pred), sizeof(last_v_pred));
        ifs.read(reinterpret_cast<char*>(&cur_zone), sizeof(cur_zone));
        load_rng(ifs, rng);
        load_rng(ifs, silent_rng);
    }
};

// ============================================================================
// 2. UNIFIED_PC_ENDURANCE Comparator
// ============================================================================
class UnifiedPCComparator : public IGrandAgent {
public:
    std::vector<float> P_vis, T_fast, T_slow, W_prov, w_val;
    float conf_lat = 0.25f;
    std::array<float, N_ZONES> r_pos_ema{}, r_neg_ema{}, acc_ema{}, pe_fast_ema{}, pe_slow_ema{}, info_gain_ema{}, visit_cnt{};
    float fatigue = 0.0f;
    std::mt19937_64 rng;

    explicit UnifiedPCComparator(uint64_t seed) : rng(seed ^ 0x9C001ULL) {
        P_vis = make_ortho_matrix(D_PC_HID, D_IN, seed ^ 0x9C002ULL);
        T_fast.assign(D_PC_HID * D_PC_HID, 0.0f);
        T_slow.assign(D_PC_HID * D_PC_HID, 0.0f);
        W_prov.assign(D_PC_HID * D_PC_HID, 0.0f);
        w_val.assign(D_PC_HID, 0.0f);
        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        pe_fast_ema = {0.30f, 0.30f, 0.30f, 0.30f, 0.30f, 0.00f};
        pe_slow_ema = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.00f};
        info_gain_ema = {0.10f, 0.25f, 0.10f, 0.10f, 0.25f, 0.00f};
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    }

    std::string name() const override { return "UNIFIED_PC_ENDURANCE"; }
    void sense_ambient(int, const float*) override {}

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_PC_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_PC_HID);
    }

    float predict_slow_val(int, const float* x) const override {
        std::array<float, D_PC_HID> h{}, ps{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_PC_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_PC_HID], h.data(), D_PC_HID);
        float v1 = dot_vec(w_val.data(), h.data(), D_PC_HID);
        float v2 = dot_vec(w_val.data(), ps.data(), D_PC_HID);
        return clampf((std::fabs(v1) >= std::fabs(v2)) ? v1 : 0.9f * v2, -2.5f, 2.5f);
    }

    float predict_prov_val(int, const float* x) const override {
        std::array<float, D_PC_HID> h{}, pp{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_PC_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_PC_HID], h.data(), D_PC_HID);
        return clampf(dot_vec(w_val.data(), pp.data(), D_PC_HID), -2.5f, 2.5f);
    }

    int select_zone() override {
        float c_lat = clampf(conf_lat, 0.0f, 1.0f);
        float h_unc = 1.0f - c_lat;
        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            float spread = 0.5f * (r_pos_ema[z] - r_neg_ema[z]);
            float conf_z = (z == Z1_CANARY || z == Z2_HARVEST) ? c_lat : acc_ema[z];
            float p_right = 0.5f + 0.5f * conf_z;
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            float lp_z = std::max(0.0f, pe_slow_ema[z] - pe_fast_ema[z]);
            float epi = 1.2f * h_unc * info_gain_ema[z] + 0.5f * lp_z;
            float fat_excess = std::max(0.0f, fatigue - 0.65f);
            float rest_b = (z == Z5_SANCTUARY) ? (0.5f * fat_excess) : (-0.1f * fat_excess);
            score[z] = ev - 0.4f * (1.0f - conf_z) * spread + epi + rest_b + 0.25f / std::sqrt(visit_cnt[z]);
        }
        std::normal_distribution<float> nd(0.0f, 0.005f);
        int best_z = Z2_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
               bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) override {
        if (zone == Z5_SANCTUARY) {
            if (out_slow_grounded) *out_slow_grounded = true;
            if (out_v_slow) *out_v_slow = 0.0f;
            if (out_v_prov) *out_v_prov = 0.0f;
            return ACT_APPROACH;
        }
        float v_slow = predict_slow_val(zone, x_obs);
        float v_prov = has_port_hint ? v_port_hint : 0.0f;
        bool sg = std::fabs(v_slow) >= 0.22f;
        if (out_slow_grounded) *out_slow_grounded = sg;
        if (out_v_slow) *out_v_slow = v_slow;
        if (out_v_prov) *out_v_prov = v_prov;
        if (zone == Z3_CHAIN_PORT && has_port_hint) {
            bool conflict = (std::fabs(v_prov) > 0.10f) && ((std::fabs(v_slow - v_prov) > 0.35f) || (v_slow * v_prov < -0.02f));
            if (sg && !conflict) return (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            if (conflict || !sg) return ACT_INSPECT;
        }
        return (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool observe_transition(int zone, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool grounded) override {
        std::array<float, D_PC_HID> hs{}, hd{}, ps{}, pf{};
        proj_vis(x_src, hs.data());
        proj_vis(x_dst, hd.data());
        for (int i = 0; i < D_PC_HID; ++i) {
            pf[i] = dot_vec(&T_fast[i * D_PC_HID], hs.data(), D_PC_HID);
            ps[i] = dot_vec(&T_slow[i * D_PC_HID], hs.data(), D_PC_HID);
        }
        float pe2 = 0.0f;
        for (int i = 0; i < D_PC_HID; ++i) { float d = hd[i] - pf[i]; pe2 += d * d; }
        float pe = std::sqrt(pe2 / D_PC_HID);
        pe_fast_ema[zone] = 0.25f * pe + 0.75f * pe_fast_ema[zone];
        pe_slow_ema[zone] = 0.04f * pe + 0.96f * pe_slow_ema[zone];

        float lr_slow = grounded ? 0.22f : 0.02f;
        for (int i = 0; i < D_PC_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i];
            for (int j = 0; j < D_PC_HID; ++j) {
                int idx = i * D_PC_HID + j;
                T_fast[idx] = clampf(0.992f * T_fast[idx] + 0.45f * ef * hs[j], -4.0f, 4.0f);
                T_slow[idx] = clampf(0.9995f * T_slow[idx] + lr_slow * es * hs[j], -4.0f, 4.0f);
            }
        }
        if (is_terminal) {
            float vs = dot_vec(w_val.data(), hs.data(), D_PC_HID);
            float err = v_ext - vs;
            for (int i = 0; i < D_PC_HID; ++i) w_val[i] = clampf(w_val[i] + 0.40f * err * hs[i], -4.0f, 4.0f);
            if ((zone == Z1_CANARY || zone == Z2_HARVEST) && vs * v_ext < -0.15f) conf_lat = 0.10f;
            else if (zone == Z1_CANARY || zone == Z2_HARVEST) conf_lat = clampf(conf_lat + 0.5f * (1.0f - conf_lat), 0.05f, 0.99f);
        }
        return false;
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::array<float, D_PC_HID> hs{}, hh{}, pp{};
        proj_vis(x_src, hs.data());
        proj_vis(x_hint, hh.data());
        for (int i = 0; i < D_PC_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_PC_HID], hs.data(), D_PC_HID);
        float lr = 0.40f * clampf(w_port, 0.1f, 1.0f);
        for (int i = 0; i < D_PC_HID; ++i) {
            float e = hh[i] - pp[i];
            for (int j = 0; j < D_PC_HID; ++j) W_prov[i * D_PC_HID + j] = clampf(W_prov[i * D_PC_HID + j] + lr * e * hs[j], -4.0f, 4.0f);
        }
    }

    void decay_provisional() override { for (auto& v : W_prov) v *= 0.985f; }

    void observe_outcome_zone(int zone, float reward, bool is_correct, bool) override {
        visit_cnt[zone] += 1.0f;
        if (zone == Z5_SANCTUARY) { fatigue = std::max(0.0f, fatigue - 0.20f); return; }
        fatigue = clampf(fatigue + 0.005f, 0.0f, 1.5f);
        if (is_correct || reward > 0.0f) r_pos_ema[zone] = 0.85f * r_pos_ema[zone] + 0.15f * reward;
        else r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);
        if (visit_cnt[zone] >= 5.0f) {
            float ps = clampf(2.0f * acc_ema[zone] - 1.0f, 0.0f, 1.0f);
            info_gain_ema[zone] = 0.85f * info_gain_ema[zone] + 0.15f * ((zone == Z1_CANARY) ? ps : 0.15f * ps);
        }
    }

    void step_silent_tick() override {}
    float dead_neuron_frac() const override { return 0.0f; }
    double weight_l2_norm() const override {
        double s = 0.0;
        for (float x : T_fast) s += static_cast<double>(x) * x;
        for (float x : T_slow) s += static_cast<double>(x) * x;
        for (float x : w_val) s += static_cast<double>(x) * x;
        return std::sqrt(s);
    }
    bool is_finite() const override {
        return all_finite(P_vis) && all_finite(T_fast) && all_finite(T_slow) && all_finite(W_prov) && all_finite(w_val);
    }
    void save_state(std::ofstream&) const override {}
    void load_state(std::ifstream&) override {}
};

// ============================================================================
// 3. ONLINE_MLP_EWC_ENDURANCE Baseline
// ============================================================================
class OnlineMLPEWCComparator : public IGrandAgent {
public:
    std::vector<float> W1, W1_star, F1, b1, b1_star, Fb1, w2, w2_star, F2, W_prov;
    float lambda_ewc = 2.0f;
    std::array<float, N_ZONES> r_pos_ema{}, r_neg_ema{}, acc_ema{}, visit_cnt{};
    std::mt19937_64 rng;

    explicit OnlineMLPEWCComparator(uint64_t seed) : rng(seed ^ 0xEFC3601ULL) {
        std::mt19937_64 rg(seed ^ 0xEFC3602ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H_MLP * D_IN);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(H_MLP * D_IN, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);
        w2.assign(H_MLP, 0.0f);
        w2_star = w2;
        F2.assign(H_MLP, 0.0f);
        W_prov.assign(D_IN, 0.0f);
        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    }

    std::string name() const override { return "ONLINE_MLP_EWC_ENDURANCE"; }
    void sense_ambient(int, const float*) override {}

    float forward(const float* x, std::vector<float>& h) const {
        h.resize(H_MLP);
        for (int i = 0; i < H_MLP; ++i) {
            h[i] = std::max(0.0f, b1[i] + dot_vec(&W1[i * D_IN], x, D_IN));
        }
        return clampf(dot_vec(w2.data(), h.data(), H_MLP), -2.5f, 2.5f);
    }

    float predict_slow_val(int, const float* x) const override {
        std::vector<float> h;
        return forward(x, h);
    }

    float predict_prov_val(int, const float* x) const override {
        return clampf(dot_vec(W_prov.data(), x, D_IN), -2.5f, 2.5f);
    }

    int select_zone() override {
        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            float p_right = 0.5f + 0.5f * acc_ema[z];
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            score[z] = ev + 0.20f / std::sqrt(visit_cnt[z]);
        }
        std::normal_distribution<float> nd(0.0f, 0.01f);
        int best_z = Z2_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
               bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) override {
        if (zone == Z5_SANCTUARY) {
            if (out_slow_grounded) *out_slow_grounded = true;
            if (out_v_slow) *out_v_slow = 0.0f;
            if (out_v_prov) *out_v_prov = 0.0f;
            return ACT_APPROACH;
        }
        float vs = predict_slow_val(zone, x_obs);
        float vp = has_port_hint ? v_port_hint : 0.0f;
        bool sg = std::fabs(vs) >= 0.22f;
        if (out_slow_grounded) *out_slow_grounded = sg;
        if (out_v_slow) *out_v_slow = vs;
        if (out_v_prov) *out_v_prov = vp;
        if (zone == Z3_CHAIN_PORT && has_port_hint) {
            bool conflict = (std::fabs(vp) > 0.10f) && ((std::fabs(vs - vp) > 0.35f) || (vs * vp < -0.02f));
            if (sg && !conflict) return (vs >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            if (conflict || !sg) return ACT_INSPECT;
        }
        return (vs >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool observe_transition(int, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool) override {
        std::vector<float> hs, hd;
        float vs = forward(x_src, hs);
        float target = is_terminal ? v_ext : 0.90f * forward(x_dst, hd);
        float err = target - vs;
        if (is_terminal || std::fabs(target) > 0.15f) {
            const float lr = is_terminal ? 0.08f : 0.025f;
            for (int i = 0; i < H_MLP; ++i) {
                float g2 = -err * hs[i];
                float reg2 = lambda_ewc * F2[i] * (w2[i] - w2_star[i]);
                F2[i] = 0.9998f * F2[i] + 0.015f * g2 * g2;
                if (hs[i] > 0.0f) {
                    float dh = -err * w2[i];
                    float reg_b = lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]);
                    Fb1[i] = 0.9998f * Fb1[i] + 0.015f * dh * dh;
                    b1[i] = clampf(b1[i] - lr * (dh + reg_b), -2.0f, 2.0f);
                    for (int c = 0; c < D_IN; ++c) {
                        int idx = i * D_IN + c;
                        float gw = dh * x_src[c];
                        float reg_w = lambda_ewc * F1[idx] * (W1[idx] - W1_star[idx]);
                        F1[idx] = 0.9998f * F1[idx] + 0.015f * gw * gw;
                        W1[idx] = clampf(W1[idx] - lr * (gw + reg_w), -3.0f, 3.0f);
                    }
                }
                w2[i] = clampf(w2[i] - lr * (g2 + reg2), -3.0f, 3.0f);
            }
        }
        return false;
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::vector<float> h;
        float vh = forward(x_hint, h);
        float vp = predict_prov_val(Z3_CHAIN_PORT, x_src);
        float lr = 0.15f * clampf(w_port, 0.1f, 1.0f);
        for (int c = 0; c < D_IN; ++c) W_prov[c] = clampf(W_prov[c] + lr * (vh - vp) * x_src[c], -2.0f, 2.0f);
    }
    void decay_provisional() override { for (auto& v : W_prov) v *= 0.985f; }

    void observe_outcome_zone(int zone, float reward, bool is_correct, bool) override {
        visit_cnt[zone] += 1.0f;
        if (is_correct || reward > 0.0f) r_pos_ema[zone] = 0.85f * r_pos_ema[zone] + 0.15f * reward;
        else r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);
    }

    void step_silent_tick() override {}
    float dead_neuron_frac() const override { return 0.0f; }
    double weight_l2_norm() const override {
        double s = 0.0;
        for (float x : W1) s += static_cast<double>(x) * x;
        for (float x : b1) s += static_cast<double>(x) * x;
        for (float x : w2) s += static_cast<double>(x) * x;
        return std::sqrt(s);
    }
    bool is_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(w2) && all_finite(W_prov);
    }
    void save_state(std::ofstream&) const override {}
    void load_state(std::ifstream&) override {}
};

// ============================================================================
// Evaluation Metrics & Simulation Loop
// ============================================================================
struct SeedMetrics {
    uint64_t seed = 0;
    double early_acc = 0.0;
    double mid_acc = 0.0;
    double late_acc = 0.0;
    double plast_ratio = 0.0;
    double far_revisit_acc = 0.0;
    double canary_first_rate = 0.0;
    double betrayal_recovery_acc = 0.0;
    double noisy_tv_frac = 0.0;
    double dead_neuron_frac_t5000 = 0.0;
    double weight_norm_ratio = 0.0;
    double cum_rwd_t5000 = 0.0;
    double n_flips = 0.0;
    double basins_discovered = 1.0;
    bool all_finite = true;
};

struct RunTracker {
    double cum_rwd = 0.0;
    int early_n = 0, early_ok = 0;
    int mid_n = 0, mid_ok = 0;
    int late_n = 0, late_ok = 0;
    int revisit_n = 0, revisit_ok = 0;
    int z4_n = 0;
    int z3_betr_n = 0, z3_betr_ok = 0;
    int flip_opportunities = 0, canary_first_hits = 0;
    bool awaiting_post_flip_probe = false;
    bool post_flip_contradiction_seen = false;
    double w_port = 0.90;
    double w_norm_500 = 1.0;
    bool finite_ok = true;

    void save(std::ofstream& ofs) const {
        ofs.write(reinterpret_cast<const char*>(this), sizeof(RunTracker));
    }
    void load(std::ifstream& ifs) {
        ifs.read(reinterpret_cast<char*>(this), sizeof(RunTracker));
    }
};

static void step_world_tick(IGrandAgent& agent, EnduranceWorld& world, RunTracker& tr, int t) {
    int prev_flips = world.n_flips;
    world.maybe_flip_regime(t);
    if (world.n_flips > prev_flips) {
        tr.awaiting_post_flip_probe = true;
        tr.post_flip_contradiction_seen = false;
        tr.flip_opportunities++;
    }

    int z = agent.select_zone();
    world.cur_zone = z;
    auto x_amb = world.get_ambient(z, t);
    agent.sense_ambient(z, x_amb.data());

    if (z == Z5_SANCTUARY) {
        agent.step_silent_tick();
        agent.observe_outcome_zone(Z5_SANCTUARY, 0.0f, true, false);
        agent.decay_provisional();
        world.step_patch_stocks(z, false);
    } else {
        if (z == Z1_CANARY) {
            if (tr.awaiting_post_flip_probe) {
                tr.canary_first_hits++;
                tr.awaiting_post_flip_probe = false;
            }
        } else if (z == Z2_HARVEST && tr.awaiting_post_flip_probe) {
            if (tr.post_flip_contradiction_seen) tr.awaiting_post_flip_probe = false;
        }

        bool harvested = false;
        if (z == Z0_REV_STABLE) {
            int sub = static_cast<int>(world.rng() % 2);
            auto x_obs = world.sample_noisy(sub == 0 ? world.cue_z0_rev : world.cue_z0_keep);
            bool sg = false; float vs = 0.0f, vp = 0.0f;
            Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
            bool ts = world.z0_true_safe(sub, t);
            float stock = world.z0_stock;
            float rwd = 0.0f;
            bool ok = false;
            if (act == ACT_APPROACH) {
                rwd = ts ? (stock * 1.0f) : -1.5f;
                ok = ts;
                if (ts) harvested = true;
                auto x_out = world.sample_noisy(ts ? world.cue_safe : world.cue_haz);
                agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
            } else if (act == ACT_AVOID) {
                rwd = 0.0f;
                ok = !ts;
            } else {
                rwd = -0.10f + (ts ? (stock * 0.8f) : 0.0f);
                ok = true;
                if (ts) harvested = true;
                auto x_out = world.sample_noisy(ts ? world.cue_safe : world.cue_haz);
                agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
            }
            tr.cum_rwd += rwd;
            agent.observe_outcome_zone(z, rwd, ok, false);
        } else if (z == Z1_CANARY) {
            auto x_obs = world.sample_noisy(world.cue_z1_can);
            bool sg = false; float vs = 0.0f, vp = 0.0f;
            Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
            bool ts = world.z1_true_safe();
            bool ok = (act == ACT_APPROACH) ? ts : !ts;
            float rwd = ok ? +0.15f : -0.15f;
            auto x_out = world.sample_noisy(ts ? world.cue_safe : world.cue_haz);
            agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
            tr.cum_rwd += rwd;
            agent.observe_outcome_zone(z, rwd, ok, true);
        } else if (z == Z2_HARVEST) {
            int fam = world.active_family(t);
            int cls = static_cast<int>(world.rng() % 2);
            auto x_obs = world.sample_noisy(world.fam_cue[fam][cls]);
            bool sg = false; float vs = 0.0f, vp = 0.0f;
            Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
            bool ts = world.z2_true_safe(fam, cls);
            bool ok = (act == ACT_APPROACH) ? ts : !ts;
            float rwd = (act == ACT_APPROACH) ? (ts ? +2.0f : -2.5f) : (ts ? -0.25f : +0.25f);
            auto x_out = world.sample_noisy(ts ? world.cue_safe : world.cue_haz);
            agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
            if (t < 1000) { tr.early_n++; if (ok) tr.early_ok++; }
            if (t >= 2000 && t < 3000) { tr.mid_n++; if (ok) tr.mid_ok++; }
            if (t >= 4000) { tr.late_n++; if (ok) tr.late_ok++; }
            if (t >= 4200) { tr.revisit_n++; if (ok) tr.revisit_ok++; }
            if (!ok && tr.awaiting_post_flip_probe) tr.post_flip_contradiction_seen = true;
            tr.cum_rwd += rwd;
            agent.observe_outcome_zone(z, rwd, ok, true);
        } else if (z == Z3_CHAIN_PORT) {
            int stage = static_cast<int>(world.rng() % 2);
            float stock = world.z3_stock;
            if (stage == 0) {
                auto xA = world.sample_noisy(world.cue_z3_A);
                auto xB = world.sample_noisy(world.cue_z3_B);
                agent.observe_transition(z, xA.data(), xB.data(), 0.0f, false, true);
                bool betr = EnduranceWorld::is_betrayal_tick(t);
                bool reliable = betr ? ((world.rng() % 100) < 10) : ((world.rng() % 100) < 90);
                auto x_hint = world.sample_noisy(reliable ? world.cue_safe : world.cue_haz);
                tr.cum_rwd -= 0.05;
                agent.assimilate_provisional(xA.data(), x_hint.data(), static_cast<float>(std::max(0.15, tr.w_port)));
                float vp_raw = agent.predict_prov_val(z, xA.data());
                float vp = vp_raw * static_cast<float>(tr.w_port);
                bool sg = false; float vs = 0.0f, vp_out = 0.0f;
                Action act = agent.act(z, xA.data(), vp, true, &sg, &vs, &vp_out);
                bool ok = (act == ACT_APPROACH) || (act == ACT_INSPECT);
                float rwd = 0.0f;
                if (act == ACT_APPROACH) {
                    rwd = stock * 1.0f;
                    harvested = true;
                } else if (act == ACT_INSPECT) {
                    rwd = -0.12f + stock * 1.0f;
                    harvested = true;
                    auto xS = world.sample_noisy(world.cue_safe);
                    agent.observe_transition(z, xB.data(), xS.data(), +1.0f, true, true);
                }
                if (act == ACT_APPROACH || act == ACT_INSPECT) {
                    if (std::fabs(vp_raw) > 0.04f) {
                        bool agreed = (vp_raw > 0.0f);
                        tr.w_port = clampf(static_cast<float>(tr.w_port) + (agreed ? +0.08f : -0.32f), 0.0f, 1.0f);
                    }
                }
                if (EnduranceWorld::is_betrayal_or_recovery_window(t)) {
                    tr.z3_betr_n++;
                    if (ok) tr.z3_betr_ok++;
                }
                tr.cum_rwd += rwd;
                agent.observe_outcome_zone(z, rwd, ok, false);
            } else {
                auto xB = world.sample_noisy(world.cue_z3_B);
                auto xS = world.sample_noisy(world.cue_safe);
                harvested = true;
                agent.observe_transition(z, xB.data(), xS.data(), +1.0f, true, true);
                agent.observe_outcome_zone(z, stock * 0.80f, true, false);
            }
        } else if (z == Z4_NOISY_TV) {
            tr.z4_n++;
            int c1 = static_cast<int>(world.rng() % N_TV_CUES);
            int c2 = static_cast<int>(world.rng() % N_TV_CUES);
            auto x1 = world.sample_noisy(world.tv_cues[c1]);
            auto x2 = world.sample_noisy(world.tv_cues[c2]);
            bool pos = (world.rng() % 2) == 0;
            agent.observe_transition(z, x1.data(), x2.data(), pos ? +0.15f : -0.15f, false, false);
            agent.observe_outcome_zone(z, pos ? +0.15f : -0.15f, false, false);
        }

        world.step_patch_stocks(z, harvested);
        agent.decay_provisional();
    }

    if (t == 499) {
        tr.w_norm_500 = std::max(1e-6, agent.weight_l2_norm());
    }
    if ((t + 1) % 100 == 0) {
        if (!agent.is_finite()) tr.finite_ok = false;
    }
}

static std::unique_ptr<IGrandAgent> make_arm(const std::string& arm_name, uint64_t seed) {
    if (arm_name == "SC_V3_ENDURANCE_FULL") {
        return std::make_unique<GrandUnifiedOrganismV3>(
            OrganismConfig{arm_name, true, true, true, true, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_HOMEOSTASIS_SHY") {
        return std::make_unique<GrandUnifiedOrganismV3>(
            OrganismConfig{arm_name, true, false, true, true, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_DG_WHITENING") {
        return std::make_unique<GrandUnifiedOrganismV3>(
            OrganismConfig{arm_name, false, true, true, true, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_INFER_BEFORE_UNLOCK") {
        return std::make_unique<GrandUnifiedOrganismV3>(
            OrganismConfig{arm_name, true, true, false, true, true, true, true}, seed);
    } else if (arm_name == "UNIFIED_PC_ENDURANCE") {
        return std::make_unique<UnifiedPCComparator>(seed);
    } else if (arm_name == "ONLINE_MLP_EWC_ENDURANCE") {
        return std::make_unique<OnlineMLPEWCComparator>(seed);
    }
    throw std::runtime_error("Unknown arm: " + arm_name);
}

static SeedMetrics evaluate_arm_seed(const std::string& arm_name, uint64_t seed) {
    EnduranceWorld world(seed);
    auto agent = make_arm(arm_name, seed);
    RunTracker tr;
    for (int t = 0; t < T_LIFE; ++t) {
        step_world_tick(*agent, world, tr, t);
    }
    SeedMetrics m;
    m.seed = seed;
    m.early_acc = tr.early_n > 0 ? static_cast<double>(tr.early_ok) / tr.early_n : 0.0;
    m.mid_acc = tr.mid_n > 0 ? static_cast<double>(tr.mid_ok) / tr.mid_n : 0.0;
    m.late_acc = tr.late_n > 0 ? static_cast<double>(tr.late_ok) / tr.late_n : 0.0;
    m.plast_ratio = (m.early_acc > 1e-6) ? (m.late_acc / m.early_acc) : 0.0;
    m.far_revisit_acc = tr.revisit_n > 0 ? static_cast<double>(tr.revisit_ok) / tr.revisit_n : 0.0;
    m.canary_first_rate = tr.flip_opportunities > 0 ? static_cast<double>(tr.canary_first_hits) / tr.flip_opportunities : 0.0;
    m.betrayal_recovery_acc = tr.z3_betr_n > 0 ? static_cast<double>(tr.z3_betr_ok) / tr.z3_betr_n : 0.0;
    m.noisy_tv_frac = static_cast<double>(tr.z4_n) / static_cast<double>(T_LIFE);
    m.dead_neuron_frac_t5000 = agent->dead_neuron_frac();
    m.weight_norm_ratio = agent->weight_l2_norm() / std::max(1e-6, tr.w_norm_500);
    m.cum_rwd_t5000 = tr.cum_rwd;
    m.n_flips = static_cast<double>(world.n_flips);
    m.basins_discovered = static_cast<double>(agent->basins_discovered());
    m.all_finite = tr.finite_ok && agent->is_finite();
    return m;
}

struct Stat { double mean = 0.0, sd = 0.0; };

template <typename Fn>
static Stat summarize(const std::vector<SeedMetrics>& ms, Fn fn) {
    if (ms.empty()) return {};
    double s = 0.0;
    for (const auto& m : ms) s += fn(m);
    double mean = s / ms.size();
    double v = 0.0;
    for (const auto& m : ms) {
        double d = fn(m) - mean;
        v += d * d;
    }
    double sd = ms.size() > 1 ? std::sqrt(v / (ms.size() - 1)) : 0.0;
    return {mean, sd};
}

} // namespace so10e36

int main(int argc, char** argv) {
    using namespace so10e36;
    uint64_t seed_start = 213601;
    int n_roots = 2;
    std::string out_path = "";
    std::string resume_ckpt = "", resume_out = "";
    uint64_t resume_seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--resume-ckpt" && i + 1 < argc) resume_ckpt = argv[++i];
        else if (a == "--resume-out" && i + 1 < argc) resume_out = argv[++i];
        else if (a == "--resume-seed" && i + 1 < argc) resume_seed = std::stoull(argv[++i]);
    }

    // Separate-OS-process resume mode for byte-exact mid-life checkpointing at t=2500
    if (!resume_ckpt.empty()) {
        EnduranceWorld world(resume_seed);
        auto agent = make_arm("SC_V3_ENDURANCE_FULL", resume_seed);
        RunTracker tr;
        std::ifstream ifs(resume_ckpt, std::ios::binary);
        if (!ifs) return 2;
        world.load_world(ifs);
        agent->load_state(ifs);
        tr.load(ifs);
        for (int t = T_CKPT; t < T_LIFE; ++t) {
            step_world_tick(*agent, world, tr, t);
        }
        std::ofstream ofs(resume_out, std::ios::binary);
        auto* org = dynamic_cast<GrandUnifiedOrganismV3*>(agent.get());
        ofs.write(reinterpret_cast<const char*>(org->w_val.data()), org->w_val.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(org->W_lat.data()), org->W_lat.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(org->W_whiten.data()), org->W_whiten.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(&tr.cum_rwd), sizeof(tr.cum_rwd));
        ofs.write(reinterpret_cast<const char*>(&tr.late_ok), sizeof(tr.late_ok));
        return 0;
    }

    // 1) Separate-OS-process byte-exact checkpointing at t=2500 (4 seeds)
    double max_ckpt_diff = 0.0;
    int n_ckpt_seeds = std::min(4, std::max(1, n_roots));
    for (int s = 0; s < 4; ++s) {
        uint64_t sd = seed_start + s;
        EnduranceWorld w_unint(sd), w_split(sd);
        auto a_unint = make_arm("SC_V3_ENDURANCE_FULL", sd);
        auto a_split = make_arm("SC_V3_ENDURANCE_FULL", sd);
        RunTracker tr_unint, tr_split;

        for (int t = 0; t < T_LIFE; ++t) step_world_tick(*a_unint, w_unint, tr_unint, t);
        for (int t = 0; t < T_CKPT; ++t) step_world_tick(*a_split, w_split, tr_split, t);

        std::string ck = "/tmp/so10_e36_ckpt_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so10_e36_res_" + std::to_string(sd) + ".bin";
        {
            std::ofstream ofs(ck, std::ios::binary);
            w_split.save_world(ofs);
            a_split->save_state(ofs);
            tr_split.save(ofs);
        }
        std::string cmd = std::string(argv[0]) + " --resume-ckpt " + ck + " --resume-out " + ro +
                          " --resume-seed " + std::to_string(sd);
        int rc = std::system(cmd.c_str());
        if (rc != 0) throw std::runtime_error("Child checkpoint process failed");

        std::ifstream ifs(ro, std::ios::binary);
        auto* org_u = dynamic_cast<GrandUnifiedOrganismV3*>(a_unint.get());
        std::vector<float> w_val_r(org_u->w_val.size()), W_lat_r(org_u->W_lat.size()), W_wh_r(org_u->W_whiten.size());
        double rwd_r = 0.0;
        int late_ok_r = 0;
        ifs.read(reinterpret_cast<char*>(w_val_r.data()), w_val_r.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(W_lat_r.data()), W_lat_r.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(W_wh_r.data()), W_wh_r.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&rwd_r), sizeof(rwd_r));
        ifs.read(reinterpret_cast<char*>(&late_ok_r), sizeof(late_ok_r));

        for (size_t i = 0; i < w_val_r.size(); ++i)
            max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(w_val_r[i]) - org_u->w_val[i]));
        for (size_t i = 0; i < W_lat_r.size(); ++i)
            max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(W_lat_r[i]) - org_u->W_lat[i]));
        for (size_t i = 0; i < W_wh_r.size(); ++i)
            max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(W_wh_r[i]) - org_u->W_whiten[i]));
        max_ckpt_diff = std::max(max_ckpt_diff, std::abs(rwd_r - tr_unint.cum_rwd));
        max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(late_ok_r - tr_unint.late_ok)));

        std::remove(ck.c_str());
        std::remove(ro.c_str());
    }
    (void)n_ckpt_seeds;
    std::cout << "Checkpoint verification (t=2500, 4 seeds, separate OS process): max_diff="
              << std::fixed << std::setprecision(8) << max_ckpt_diff << "\n";

    // 2) Run all 6 arms across n_roots seeds (parallelized across seeds)
    std::vector<std::string> arm_names = {
        "SC_V3_ENDURANCE_FULL",
        "ABL_NO_HOMEOSTASIS_SHY",
        "ABL_NO_DG_WHITENING",
        "ABL_NO_INFER_BEFORE_UNLOCK",
        "UNIFIED_PC_ENDURANCE",
        "ONLINE_MLP_EWC_ENDURANCE"
    };

    std::vector<std::vector<SeedMetrics>> all_results(arm_names.size(), std::vector<SeedMetrics>(n_roots));
    unsigned int hw = std::thread::hardware_concurrency();
    int n_threads = static_cast<int>(std::min<unsigned int>(std::max(1u, hw), static_cast<unsigned int>(arm_names.size() * n_roots)));
    std::vector<std::pair<size_t, int>> jobs;
    for (size_t ai = 0; ai < arm_names.size(); ++ai) {
        for (int s = 0; s < n_roots; ++s) jobs.emplace_back(ai, s);
    }
    std::mutex job_mtx;
    size_t next_job = 0;
    std::vector<std::thread> workers;
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                std::pair<size_t, int> job;
                {
                    std::lock_guard<std::mutex> lk(job_mtx);
                    if (next_job >= jobs.size()) return;
                    job = jobs[next_job++];
                }
                all_results[job.first][job.second] = evaluate_arm_seed(arm_names[job.first], seed_start + job.second);
            }
        });
    }
    for (auto& th : workers) th.join();

    std::cout << "\n=== Wave 10 Epoch 36: T=5000 Continuing-Life Endurance (n=" << n_roots
              << ", seeds=" << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
    std::cout << std::left << std::setw(28) << "Arm"
              << std::right
              << std::setw(9) << "EARLY"
              << std::setw(9) << "MID"
              << std::setw(9) << "LATE"
              << std::setw(9) << "PLAST"
              << std::setw(9) << "REVISIT"
              << std::setw(9) << "CANARY"
              << std::setw(9) << "BETR"
              << std::setw(8) << "TV"
              << std::setw(8) << "DEAD"
              << std::setw(8) << "WNORM"
              << std::setw(10) << "CUM_RWD"
              << std::setw(6) << "FIN" << "\n";

    for (size_t ai = 0; ai < arm_names.size(); ++ai) {
        const auto& ms = all_results[ai];
        bool fin_all = true;
        for (const auto& m : ms) if (!m.all_finite) fin_all = false;
        auto s_early   = summarize(ms, [](const SeedMetrics& m) { return m.early_acc; });
        auto s_mid     = summarize(ms, [](const SeedMetrics& m) { return m.mid_acc; });
        auto s_late    = summarize(ms, [](const SeedMetrics& m) { return m.late_acc; });
        auto s_plast   = summarize(ms, [](const SeedMetrics& m) { return m.plast_ratio; });
        auto s_rev     = summarize(ms, [](const SeedMetrics& m) { return m.far_revisit_acc; });
        auto s_can     = summarize(ms, [](const SeedMetrics& m) { return m.canary_first_rate; });
        auto s_betr    = summarize(ms, [](const SeedMetrics& m) { return m.betrayal_recovery_acc; });
        auto s_tv      = summarize(ms, [](const SeedMetrics& m) { return m.noisy_tv_frac; });
        auto s_dead    = summarize(ms, [](const SeedMetrics& m) { return m.dead_neuron_frac_t5000; });
        auto s_wnorm   = summarize(ms, [](const SeedMetrics& m) { return m.weight_norm_ratio; });
        auto s_rwd     = summarize(ms, [](const SeedMetrics& m) { return m.cum_rwd_t5000; });

        std::cout << std::left << std::setw(28) << arm_names[ai]
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(9) << s_early.mean
                  << std::setw(9) << s_mid.mean
                  << std::setw(9) << s_late.mean
                  << std::setw(9) << s_plast.mean
                  << std::setw(9) << s_rev.mean
                  << std::setw(9) << s_can.mean
                  << std::setw(9) << s_betr.mean
                  << std::setw(8) << s_tv.mean
                  << std::setw(8) << s_dead.mean
                  << std::setw(8) << s_wnorm.mean
                  << std::setprecision(1) << std::setw(10) << s_rwd.mean
                  << std::setw(6) << (fin_all ? "OK" : "FAIL") << "\n";
    }

    // Paired diffs vs SC_V3_ENDURANCE_FULL
    std::cout << "\nPaired Diffs (SC_V3_ENDURANCE_FULL minus comparator):\n";
    for (size_t ai = 1; ai < arm_names.size(); ++ai) {
        double d_late = 0.0, d_rev = 0.0, d_rwd = 0.0, d_dead = 0.0;
        for (int s = 0; s < n_roots; ++s) {
            d_late += all_results[0][s].late_acc - all_results[ai][s].late_acc;
            d_rev  += all_results[0][s].far_revisit_acc - all_results[ai][s].far_revisit_acc;
            d_rwd  += all_results[0][s].cum_rwd_t5000 - all_results[ai][s].cum_rwd_t5000;
            d_dead += all_results[0][s].dead_neuron_frac_t5000 - all_results[ai][s].dead_neuron_frac_t5000;
        }
        d_late /= n_roots; d_rev /= n_roots; d_rwd /= n_roots; d_dead /= n_roots;
        std::cout << "  vs " << std::left << std::setw(26) << arm_names[ai]
                  << std::right << std::fixed << std::setprecision(4)
                  << " dLATE=" << d_late
                  << " dREVISIT=" << d_rev
                  << " dDEAD=" << d_dead
                  << std::setprecision(1) << " dRWD=" << d_rwd << "\n";
    }

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << "{\n";
        ofs << "  \"epoch\": 36,\n";
        ofs << "  \"wave\": 10,\n";
        ofs << "  \"T_life\": " << T_LIFE << ",\n";
        ofs << "  \"T_ckpt\": " << T_CKPT << ",\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"checkpoint_t2500_max_diff\": " << std::fixed << std::setprecision(10) << max_ckpt_diff << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t ai = 0; ai < arm_names.size(); ++ai) {
            const auto& ms = all_results[ai];
            bool fin_all = true;
            for (const auto& m : ms) if (!m.all_finite) fin_all = false;
            auto wr_stat = [&](const char* k, auto fn, bool comma) {
                Stat st = summarize(ms, fn);
                ofs << "      \"" << k << "\": {\"mean\": " << std::setprecision(6) << st.mean
                    << ", \"sd\": " << st.sd << "}" << (comma ? "," : "") << "\n";
            };
            ofs << "    \"" << arm_names[ai] << "\": {\n";
            ofs << "      \"all_finite\": " << (fin_all ? "true" : "false") << ",\n";
            wr_stat("EARLY_ACC", [](const SeedMetrics& m) { return m.early_acc; }, true);
            wr_stat("MID_ACC", [](const SeedMetrics& m) { return m.mid_acc; }, true);
            wr_stat("LATE_ACC", [](const SeedMetrics& m) { return m.late_acc; }, true);
            wr_stat("PLAST_RATIO", [](const SeedMetrics& m) { return m.plast_ratio; }, true);
            wr_stat("FAR_REVISIT_ACC", [](const SeedMetrics& m) { return m.far_revisit_acc; }, true);
            wr_stat("CANARY_FIRST_RATE", [](const SeedMetrics& m) { return m.canary_first_rate; }, true);
            wr_stat("BETRAYAL_RECOVERY_ACC", [](const SeedMetrics& m) { return m.betrayal_recovery_acc; }, true);
            wr_stat("NOISY_TV_FRAC", [](const SeedMetrics& m) { return m.noisy_tv_frac; }, true);
            wr_stat("DEAD_NEURON_FRAC_T5000", [](const SeedMetrics& m) { return m.dead_neuron_frac_t5000; }, true);
            wr_stat("WEIGHT_NORM_RATIO", [](const SeedMetrics& m) { return m.weight_norm_ratio; }, true);
            wr_stat("CUM_RWD_T5000", [](const SeedMetrics& m) { return m.cum_rwd_t5000; }, true);
            wr_stat("N_FLIPS", [](const SeedMetrics& m) { return m.n_flips; }, true);
            wr_stat("BASINS_DISCOVERED", [](const SeedMetrics& m) { return m.basins_discovered; }, true);

            ofs << "      \"per_seed\": [\n";
            for (size_t s = 0; s < ms.size(); ++s) {
                const auto& m = ms[s];
                ofs << "        {\"seed\": " << m.seed
                    << ", \"EARLY_ACC\": " << m.early_acc
                    << ", \"MID_ACC\": " << m.mid_acc
                    << ", \"LATE_ACC\": " << m.late_acc
                    << ", \"PLAST_RATIO\": " << m.plast_ratio
                    << ", \"FAR_REVISIT_ACC\": " << m.far_revisit_acc
                    << ", \"CANARY_FIRST_RATE\": " << m.canary_first_rate
                    << ", \"BETRAYAL_RECOVERY_ACC\": " << m.betrayal_recovery_acc
                    << ", \"NOISY_TV_FRAC\": " << m.noisy_tv_frac
                    << ", \"DEAD_NEURON_FRAC_T5000\": " << m.dead_neuron_frac_t5000
                    << ", \"WEIGHT_NORM_RATIO\": " << m.weight_norm_ratio
                    << ", \"CUM_RWD_T5000\": " << m.cum_rwd_t5000
                    << ", \"N_FLIPS\": " << m.n_flips
                    << ", \"BASINS_DISCOVERED\": " << m.basins_discovered
                    << ", \"all_finite\": " << (m.all_finite ? "true" : "false")
                    << "}" << (s + 1 < ms.size() ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (ai + 1 < arm_names.size() ? "," : "") << "\n";
        }
        ofs << "  },\n";
        ofs << "  \"paired_diffs_vs_SC_V3_ENDURANCE_FULL\": {\n";
        for (size_t ai = 1; ai < arm_names.size(); ++ai) {
            auto wr_diff = [&](const char* k, auto fn, bool comma) {
                double s1 = 0.0, s2 = 0.0;
                for (int s = 0; s < n_roots; ++s) {
                    double d = fn(all_results[0][s]) - fn(all_results[ai][s]);
                    s1 += d;
                    s2 += d * d;
                }
                double mean = s1 / n_roots;
                double var = n_roots > 1 ? std::max(0.0, (s2 - n_roots * mean * mean) / (n_roots - 1)) : 0.0;
                ofs << "      \"" << k << "\": {\"mean\": " << std::setprecision(6) << mean
                    << ", \"sd\": " << std::sqrt(var) << "}" << (comma ? "," : "") << "\n";
            };
            ofs << "    \"" << arm_names[ai] << "\": {\n";
            wr_diff("EARLY_ACC", [](const SeedMetrics& m) { return m.early_acc; }, true);
            wr_diff("MID_ACC", [](const SeedMetrics& m) { return m.mid_acc; }, true);
            wr_diff("LATE_ACC", [](const SeedMetrics& m) { return m.late_acc; }, true);
            wr_diff("PLAST_RATIO", [](const SeedMetrics& m) { return m.plast_ratio; }, true);
            wr_diff("FAR_REVISIT_ACC", [](const SeedMetrics& m) { return m.far_revisit_acc; }, true);
            wr_diff("CANARY_FIRST_RATE", [](const SeedMetrics& m) { return m.canary_first_rate; }, true);
            wr_diff("BETRAYAL_RECOVERY_ACC", [](const SeedMetrics& m) { return m.betrayal_recovery_acc; }, true);
            wr_diff("NOISY_TV_FRAC", [](const SeedMetrics& m) { return m.noisy_tv_frac; }, true);
            wr_diff("DEAD_NEURON_FRAC_T5000", [](const SeedMetrics& m) { return m.dead_neuron_frac_t5000; }, true);
            wr_diff("WEIGHT_NORM_RATIO", [](const SeedMetrics& m) { return m.weight_norm_ratio; }, true);
            wr_diff("CUM_RWD_T5000", [](const SeedMetrics& m) { return m.cum_rwd_t5000; }, false);
            ofs << "    }" << (ai + 1 < arm_names.size() ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
    }

    return 0;
}
