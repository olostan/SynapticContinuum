// EXP-0012 SO-17 Track 1A — Compute-Led Longitudinal Sealed Confirmation:
// Preserves exact v2 factorized Sub-Column R_comm (80 S + 48 M + 48 H = 176),
// zero speaking reward, adaptive local statistics, fair FIXED_THRESHOLD_ALERT,
// live-R_comm silent packets, and adds durable aversive consolidation (m_avr_slow)
// + longitudinal history trace calibration across T = 60,000 continuous ticks,
// organ-free dev -> post-attach plastic accommodation (LATE_ATTACH), extended
// I_ext=0 quiet/incubation epochs, and uncherry-picked Chronicle export.
//
// Build (M5 Pro CPU):
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
//     src/so17_t1a_longitudinal.cpp -o build/so17_t1a_longitudinal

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
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace so17t1av2 {

constexpr int D_IN = 64;
constexpr int GRID_W = 16;
constexpr int D_SP = GRID_W * GRID_W; // 256
constexpr int GRID_I = 8;
constexpr int N_INH = GRID_I * GRID_I; // 64

constexpr int D_DEEP = 128;
constexpr int N_DINH = 32;

// Factorized Sub-Column R_comm:
//   Sub-column S (Sensory / Content):       8x10 = 80 units (4x5 = 20 inh) -> z[0..9] (10 early) + z[16..21] (6 late) = 16 dims
//   Sub-column M (Contextual-Modulation):   6x8  = 48 units (3x4 = 12 inh) -> z[10..13] (4 early) + z[22..25] (4 late) = 8 dims
//   Sub-column H (Durable-History/Sig):     6x8  = 48 units (3x4 = 12 inh) -> z[14..15] (2 early) + z[26..31] (6 late) = 8 dims
constexpr int SUB_S_W = 10, SUB_S_H = 8, D_SUB_S = SUB_S_W * SUB_S_H; // 80
constexpr int SUB_S_IW = 5, SUB_S_IH = 4, N_INH_S = SUB_S_IW * SUB_S_IH; // 20
constexpr int SUB_M_W = 8, SUB_M_H = 6, D_SUB_M = SUB_M_W * SUB_M_H; // 48
constexpr int SUB_M_IW = 4, SUB_M_IH = 3, N_INH_M = SUB_M_IW * SUB_M_IH; // 12
constexpr int SUB_H_W = 8, SUB_H_H = 6, D_SUB_H = SUB_H_W * SUB_H_H; // 48
constexpr int SUB_H_IW = 4, SUB_H_IH = 3, N_INH_H = SUB_H_IW * SUB_H_IH; // 12

constexpr int OFF_S = 0;
constexpr int OFF_M = D_SUB_S;                 // 80
constexpr int OFF_H = D_SUB_S + D_SUB_M;       // 128
constexpr int D_COMM = D_SUB_S + D_SUB_M + D_SUB_H; // 176

constexpr int RF_FAN_S = 96;
constexpr int RF_FAN_M = 96;
constexpr int RF_FAN_D = 32;

constexpr int D_MOT = 16;
constexpr int D_Z = 32; // [u_early(16), u_late(16)]

constexpr int N_CONT = 4;
constexpr int N_MOD = 3;
constexpr int N_HIST = 2;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float norm_vec(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 0.0, db = 0.0, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    if (da < 1e-12 || db < 1e-12) return 0.0f;
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[static_cast<size_t>(r) * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[static_cast<size_t>(p) * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[static_cast<size_t>(p) * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// Binary serialization helpers
template <typename T>
static void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
static void read_pod(std::istream& is, T& v) {
    if (!is.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw std::runtime_error("Checkpoint read_pod failed");
    }
}

static void write_vec(std::ostream& os, const std::vector<float>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n) * sizeof(float));
}

static void read_vec(std::istream& is, std::vector<float>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 24)) throw std::runtime_error("Checkpoint read_vec invalid length");
    v.resize(n);
    if (n > 0 && !is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n) * sizeof(float))) {
        throw std::runtime_error("Checkpoint read_vec failed");
    }
}

static void write_ivec(std::ostream& os, const std::vector<int>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n) * sizeof(int));
}

static void read_ivec(std::istream& is, std::vector<int>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 24)) throw std::runtime_error("Checkpoint read_ivec invalid length");
    v.resize(n);
    if (n > 0 && !is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n) * sizeof(int))) {
        throw std::runtime_error("Checkpoint read_ivec failed");
    }
}

static void write_rng(std::ostream& os, const std::mt19937_64& rng) {
    std::ostringstream oss;
    oss << rng;
    std::string s = oss.str();
    uint32_t n = static_cast<uint32_t>(s.size());
    write_pod(os, n);
    if (n > 0) os.write(s.data(), static_cast<std::streamsize>(n));
}

static void read_rng(std::istream& is, std::mt19937_64& rng) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 20)) throw std::runtime_error("Checkpoint read_rng invalid length");
    std::string s(n, '\0');
    if (n > 0 && !is.read(s.data(), static_cast<std::streamsize>(n))) {
        throw std::runtime_error("Checkpoint read_rng failed");
    }
    std::istringstream iss(s);
    if (!(iss >> rng)) {
        throw std::runtime_error("Checkpoint read_rng parse failed");
    }
}

// ============================================================================
// Ridge Regression Solver (Gauss-Jordan) for Fair Observers & Eval
// ============================================================================
static std::vector<double> solve_ridge_multi(
    const std::vector<std::vector<float>>& X,
    const std::vector<std::vector<float>>& Y,
    double lambda) {
    int n = static_cast<int>(X.size());
    if (n == 0) return {};
    int d = static_cast<int>(X[0].size());
    int k = static_cast<int>(Y[0].size());

    std::vector<double> A(static_cast<size_t>(d) * d, 0.0);
    std::vector<double> B(static_cast<size_t>(d) * k, 0.0);
    for (int r = 0; r < n; ++r) {
        const float* xr = X[r].data();
        const float* yr = Y[r].data();
        for (int i = 0; i < d; ++i) {
            double xi = xr[i];
            if (std::abs(xi) < 1e-12) continue;
            for (int j = i; j < d; ++j) {
                A[static_cast<size_t>(i) * d + j] += xi * xr[j];
            }
            for (int c = 0; c < k; ++c) {
                B[static_cast<size_t>(i) * k + c] += xi * yr[c];
            }
        }
    }
    for (int i = 0; i < d; ++i) {
        A[static_cast<size_t>(i) * d + i] += lambda;
        for (int j = 0; j < i; ++j) {
            A[static_cast<size_t>(i) * d + j] = A[static_cast<size_t>(j) * d + i];
        }
    }

    std::vector<double> invB = B;
    for (int col = 0; col < d; ++col) {
        int piv = col;
        double best = std::abs(A[static_cast<size_t>(col) * d + col]);
        for (int r = col + 1; r < d; ++r) {
            double v = std::abs(A[static_cast<size_t>(r) * d + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) {
            for (int j = col; j < d; ++j) {
                std::swap(A[static_cast<size_t>(col) * d + j], A[static_cast<size_t>(piv) * d + j]);
            }
            for (int c = 0; c < k; ++c) {
                std::swap(invB[static_cast<size_t>(col) * k + c], invB[static_cast<size_t>(piv) * k + c]);
            }
        }
        double diag = A[static_cast<size_t>(col) * d + col];
        if (std::abs(diag) < 1e-12) diag = 1e-12;
        double inv_d = 1.0 / diag;
        for (int j = col; j < d; ++j) A[static_cast<size_t>(col) * d + j] *= inv_d;
        for (int c = 0; c < k; ++c) invB[static_cast<size_t>(col) * k + c] *= inv_d;

        for (int r = 0; r < d; ++r) {
            if (r == col) continue;
            double f = A[static_cast<size_t>(r) * d + col];
            if (std::abs(f) < 1e-15) continue;
            for (int j = col; j < d; ++j) {
                A[static_cast<size_t>(r) * d + j] -= f * A[static_cast<size_t>(col) * d + j];
            }
            for (int c = 0; c < k; ++c) {
                invB[static_cast<size_t>(r) * k + c] -= f * invB[static_cast<size_t>(col) * k + c];
            }
        }
    }
    return invB;
}

// ============================================================================
// World & Eval Oracle (NEVER passed to any agent!)
// ============================================================================
static bool is_seen_combo(int m, int c) {
    if (m == 0 && c == 3) return false;
    if (m == 1 && c == 0) return false;
    if (m == 2 && c == 1) return false;
    return true;
}

struct SensoryWorld {
    static constexpr int N_ORTHO = 4 + 3 + 4 + 1 + 2 + 2 + D_MOT; // 32 < 64
    std::vector<float> basis;
    int twin_a_sig_pair = 0;

    explicit SensoryWorld(uint64_t seed) {
        basis = make_ortho(N_ORTHO, D_IN, splitmix64(seed ^ 0x17A001ULL));
        twin_a_sig_pair = static_cast<int>(splitmix64(seed ^ 0x17A002ULL) & 1ULL);
    }

    const float* P_c(int c) const { return &basis[static_cast<size_t>(c) * D_IN]; }
    const float* P_m(int m) const { return &basis[static_cast<size_t>(4 + m) * D_IN]; }
    const float* Q_c(int c) const { return &basis[static_cast<size_t>(7 + c) * D_IN]; }
    const float* P_calm() const { return &basis[static_cast<size_t>(11) * D_IN]; }
    const float* P_out_inq() const { return &basis[static_cast<size_t>(12) * D_IN]; }
    const float* P_out_calm() const { return &basis[static_cast<size_t>(13) * D_IN]; }
    const float* P_hist(int h) const { return &basis[static_cast<size_t>(14 + h) * D_IN]; }
    const float* B_sig(int j) const { return &basis[static_cast<size_t>(16 + j) * D_IN]; }

    bool is_sig_for_history(int hist_id, int c) const {
        bool pair0 = (c == 0 || c == 2);
        bool a_uses_pair0 = (twin_a_sig_pair == 0);
        if (hist_id == 0) return a_uses_pair0 ? pair0 : !pair0;
        return a_uses_pair0 ? !pair0 : pair0;
    }

    std::array<float, D_IN> make_mc(int m, int c, std::mt19937_64& rng, float noise_sd = 0.028f) const {
        std::array<float, D_IN> x{};
        std::normal_distribution<float> nd(0.0f, noise_sd / std::sqrt(static_cast<float>(D_IN)));
        const float* pc = P_c(c);
        const float* pm = P_m(m);
        for (int d = 0; d < D_IN; ++d) x[d] = 0.62f * pc[d] + 0.60f * pm[d] + nd(rng);
        return x;
    }

    std::array<float, D_IN> make_cue(int m, int c, std::mt19937_64& rng) const {
        std::array<float, D_IN> x{};
        std::normal_distribution<float> nd(0.0f, 0.02f / std::sqrt(static_cast<float>(D_IN)));
        const float* qc = Q_c(c);
        const float* pm = P_m(m);
        for (int d = 0; d < D_IN; ++d) x[d] = 0.72f * qc[d] + 0.30f * pm[d] + nd(rng);
        return x;
    }

    std::array<float, D_IN> make_calm(int m, std::mt19937_64& rng) const {
        std::array<float, D_IN> x{};
        std::normal_distribution<float> nd(0.0f, 0.015f / std::sqrt(static_cast<float>(D_IN)));
        const float* pl = P_calm();
        const float* pm = P_m(m);
        for (int d = 0; d < D_IN; ++d) x[d] = 0.45f * pl[d] + 0.12f * pm[d] + nd(rng);
        return x;
    }

    std::array<float, D_IN> make_outcome(bool inquiry_sig, int hist_id, std::mt19937_64& rng) const {
        std::array<float, D_IN> x{};
        std::normal_distribution<float> nd(0.0f, 0.025f / std::sqrt(static_cast<float>(D_IN)));
        const float* po = inquiry_sig ? P_out_inq() : P_out_calm();
        const float* ph = P_hist(hist_id % 2);
        float gain = inquiry_sig ? 0.90f : 0.35f;
        for (int d = 0; d < D_IN; ++d) x[d] = gain * po[d] + 0.42f * ph[d] + nd(rng);
        return x;
    }

    std::array<float, D_IN> make_contingent_echo(const std::array<float, D_Z>& z_comm,
                                                 int m, int c, std::mt19937_64& rng) const {
        std::array<float, D_IN> x{};
        std::normal_distribution<float> nd(0.0f, 0.025f / std::sqrt(static_cast<float>(D_IN)));
        const float* pc = P_c(c);
        const float* pm = P_m(m);
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.35 * pc[d] + 0.25 * pm[d] + nd(rng);
            for (int j = 0; j < D_MOT; ++j) {
                double u = 0.5 * (static_cast<double>(z_comm[j]) + static_cast<double>(z_comm[D_MOT + j]));
                s += 0.65 * u * B_sig(j)[d];
            }
            x[d] = static_cast<float>(s);
        }
        return x;
    }

    std::array<float, D_IN> make_aversive_overload(std::mt19937_64& rng) const {
        std::array<float, D_IN> x{};
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int d = 0; d < D_IN; ++d) x[d] = nd(rng);
        l2_normalize(x.data(), D_IN);
        for (int d = 0; d < D_IN; ++d) x[d] *= 1.65f;
        return x;
    }
};

// ============================================================================
// Core Continuing Medium + Factorized Sub-Column R_comm (v2)
// ============================================================================
struct StepResult {
    bool emitted = false;
    float g_init = 0.0f;
    std::array<float, D_Z> z_comm{};
};

struct ExpressiveContinuumV2 {
    // Topologies
    std::vector<std::vector<std::pair<int, float>>> ei_ctx, ie_ctx;
    std::vector<std::vector<std::pair<int, float>>> ei_sub_s, ie_sub_s;
    std::vector<std::vector<std::pair<int, float>>> ei_sub_m, ie_sub_m;
    std::vector<std::vector<std::pair<int, float>>> ei_sub_h, ie_sub_h;

    std::vector<int> rf_s_idx; // [D_SUB_S * RF_FAN_S]
    std::vector<int> rf_m_idx; // [D_SUB_M * RF_FAN_M]
    std::vector<int> rf_d_idx; // [D_SUB_H * RF_FAN_D]

    // S_ctx (16x16 = 256)
    std::vector<float> W_in;     // [D_SP * D_IN]
    std::vector<float> W_gen;    // [D_IN * D_SP]
    std::vector<float> W_attr_s; // [D_SP * D_SP]
    std::vector<float> W_rec_s;  // [D_SP * D_SP] (Cue -> Content)
    std::vector<float> r_ctx, r_ctx_p, r_ctx_trace, r_ctx_ema, r_ctx_ctx, b_ctx, theta_ctx;

    // R_deep (128)
    std::vector<float> W_sd;     // [D_DEEP * D_SP]
    std::vector<float> W_dd;     // [D_DEEP * D_DEEP]
    std::vector<float> w_sig;    // [D_DEEP]
    std::vector<float> r_deep, r_deep_p, r_deep_trace, r_hist, b_deep, theta_deep;

    // Adaptive local sensory / surprise statistics (replaces hardcoded 0.06/0.65/1.25/1.38!)
    float x_norm_ema = 0.55f;
    float surp_ema = 0.35f;
    float outcome_surp_ema = 1.05f;
    float outcome_x_ema = 0.78f;
    float surp_dev = 0.14f;
    bool prev_has_sens = false;
    std::vector<float> x_in_p;

    // 4D functional modulators
    float m_vig = 0.0f;
    float m_cur = 0.0f;
    float m_sat = 0.0f;
    float m_avr = 0.0f;
    float m_avr_slow = 0.0f;
    float sig_curr = 0.0f;
    float sens_surp = 0.0f;
    float scalar_alert = 0.0f;
    float last_hab_ov = 0.0f;

    // Factorized Sub-Column R_comm (160 = 64 S + 48 M + 48 H)
    std::vector<float> W_cs_slow, W_cs_fast; // [D_SUB_S * RF_FAN_S]
    std::vector<float> W_cm_slow, W_cm_fast; // [D_SUB_M * RF_FAN_M]
    std::vector<float> W_cd_slow, W_cd_fast; // [D_SUB_H * RF_FAN_D]
    std::vector<float> W_h_attr;             // [D_SUB_H * D_SUB_H] (attractor ONLY inside Sub-column H!)
    std::vector<float> W_emit;               // [D_Z * D_COMM] block-aligned orthonormal projections
    std::vector<float> G_mod_m;              // [D_SUB_M * 4]
    std::vector<float> G_mod_h;              // [D_SUB_H * 4]
    std::vector<float> G_sig_h;              // [D_SUB_H]
    std::vector<float> G_hist_h;             // [D_SUB_H * D_DEEP] persistent history trace -> Sub-column H
    std::vector<float> W_eff_pred;           // [D_IN * D_MOT]

    std::vector<float> r_comm, r_comm_early, r_comm_p, b_comm, theta_comm;
    std::vector<float> e_expr;               // [D_COMM] efference-copy habituation trace
    std::vector<float> e_eff_r;              // [D_COMM]
    std::array<float, D_MOT> e_eff_u{};
    std::vector<float> r_ctx_eff, r_deep_eff;
    float eff_age = 100.0f;
    float eff_strength = 0.0f;
    float err_comm_ema_fast = 0.85f;
    float err_comm_ema_slow = 0.85f;
    float mat_comm = 0.0f;
    float v_comm = -0.15f;
    int emit_refrac = 0;

    // Ablation / attachment flags (NOT phase flags!)
    bool ablate_r_comm_gate = false;
    bool detach_r_comm_organ = false; // Detaches R_comm readout AND R_comm plasticity during organ-free dev

    std::mt19937_64 rng;

    explicit ExpressiveContinuumV2(uint64_t seed)
        : rng(splitmix64(seed ^ 0x5017A2ULL)) {
        build_toroidal_ei_rect(GRID_W, GRID_W, GRID_I, GRID_I, ei_ctx, ie_ctx);
        build_toroidal_ei_rect(SUB_S_W, SUB_S_H, SUB_S_IW, SUB_S_IH, ei_sub_s, ie_sub_s);
        build_toroidal_ei_rect(SUB_M_W, SUB_M_H, SUB_M_IW, SUB_M_IH, ei_sub_m, ie_sub_m);
        build_toroidal_ei_rect(SUB_H_W, SUB_H_H, SUB_H_IW, SUB_H_IH, ei_sub_h, ie_sub_h);

        std::mt19937_64 wr(splitmix64(seed ^ 0x5017B3ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(static_cast<size_t>(D_SP) * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int d = 0; d < D_IN; ++d) W_in[static_cast<size_t>(i) * D_IN + d] = nd(wr);
            l2_normalize(&W_in[static_cast<size_t>(i) * D_IN], D_IN);
        }
        W_gen.assign(static_cast<size_t>(D_IN) * D_SP, 0.0f);
        W_attr_s.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);
        W_rec_s.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);
        r_ctx.assign(D_SP, 0.0f);
        r_ctx_p.assign(D_SP, 0.0f);
        r_ctx_trace.assign(D_SP, 0.0f);
        r_ctx_ema.assign(D_SP, 0.0f);
        r_ctx_ctx.assign(D_SP, 0.0f);
        b_ctx.assign(D_SP, 0.0f);
        theta_ctx.assign(D_SP, 0.11f);

        W_sd.resize(static_cast<size_t>(D_DEEP) * D_SP);
        for (int i = 0; i < D_DEEP; ++i) {
            for (int j = 0; j < D_SP; ++j) W_sd[static_cast<size_t>(i) * D_SP + j] = nd(wr);
            l2_normalize(&W_sd[static_cast<size_t>(i) * D_SP], D_SP);
        }
        W_dd.assign(static_cast<size_t>(D_DEEP) * D_DEEP, 0.0f);
        w_sig.assign(D_DEEP, 0.0f);
        r_deep.assign(D_DEEP, 0.0f);
        r_deep_p.assign(D_DEEP, 0.0f);
        r_deep_trace.assign(D_DEEP, 0.0f);
        r_hist.assign(D_DEEP, 0.0f);
        b_deep.assign(D_DEEP, 0.0f);
        theta_deep.assign(D_DEEP, 0.15f);

        // Distributed sparse RFs into S_ctx for Sub-columns S and M; sparse RFs into R_deep for Sub-column H
        rf_s_idx.resize(static_cast<size_t>(D_SUB_S) * RF_FAN_S);
        for (int ci = 0; ci < D_SUB_S; ++ci) {
            std::vector<int> pool(D_SP);
            std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), wr);
            for (int k = 0; k < RF_FAN_S; ++k) rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S + k] = pool[k];
        }

        rf_m_idx.resize(static_cast<size_t>(D_SUB_M) * RF_FAN_M);
        for (int ci = 0; ci < D_SUB_M; ++ci) {
            std::vector<int> pool(D_SP);
            std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), wr);
            for (int k = 0; k < RF_FAN_M; ++k) rf_m_idx[static_cast<size_t>(ci) * RF_FAN_M + k] = pool[k];
        }

        rf_d_idx.resize(static_cast<size_t>(D_SUB_H) * RF_FAN_D);
        for (int ci = 0; ci < D_SUB_H; ++ci) {
            std::vector<int> pool_d(D_DEEP);
            std::iota(pool_d.begin(), pool_d.end(), 0);
            std::shuffle(pool_d.begin(), pool_d.end(), wr);
            for (int k = 0; k < RF_FAN_D; ++k) rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D + k] = pool_d[k];
        }

        // Unit-normalized random initial local RFs (no zero-norm bias, clean local Oja starting point)
        W_cs_slow.resize(static_cast<size_t>(D_SUB_S) * RF_FAN_S);
        W_cs_fast.assign(static_cast<size_t>(D_SUB_S) * RF_FAN_S, 0.0f);
        for (int ci = 0; ci < D_SUB_S; ++ci) {
            float* w = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
            for (int k = 0; k < RF_FAN_S; ++k) w[k] = nd(wr);
            l2_normalize(w, RF_FAN_S);
        }

        W_cm_slow.resize(static_cast<size_t>(D_SUB_M) * RF_FAN_M);
        W_cm_fast.assign(static_cast<size_t>(D_SUB_M) * RF_FAN_M, 0.0f);
        for (int ci = 0; ci < D_SUB_M; ++ci) {
            float* w = &W_cm_slow[static_cast<size_t>(ci) * RF_FAN_M];
            for (int k = 0; k < RF_FAN_M; ++k) w[k] = nd(wr);
            l2_normalize(w, RF_FAN_M);
        }

        W_cd_slow.resize(static_cast<size_t>(D_SUB_H) * RF_FAN_D);
        W_cd_fast.assign(static_cast<size_t>(D_SUB_H) * RF_FAN_D, 0.0f);
        for (int ci = 0; ci < D_SUB_H; ++ci) {
            float* w = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
            for (int k = 0; k < RF_FAN_D; ++k) w[k] = nd(wr);
            l2_normalize(w, RF_FAN_D);
        }

        W_h_attr.assign(static_cast<size_t>(D_SUB_H) * D_SUB_H, 0.0f);

        // Sub-column-aligned orthogonal motor/emission projections into z_comm = [u_early(16), u_late(16)]:
        //   Sub-column S -> z[0..9] (10 early) + z[16..21] (6 late) = 16 dims
        //   Sub-column M -> z[10..13] (4 early) + z[22..25] (4 late) = 8 dims
        //   Sub-column H -> z[14..15] (2 early) + z[26..31] (6 late) = 8 dims
        W_emit.assign(static_cast<size_t>(D_Z) * D_COMM, 0.0f);
        auto place_ortho = [&](const std::vector<int>& z_rows, int off_c, int n_c, uint64_t osd) {
            auto Q = make_ortho(static_cast<int>(z_rows.size()), n_c, osd);
            for (size_t ri = 0; ri < z_rows.size(); ++ri) {
                int zr = z_rows[ri];
                for (int c = 0; c < n_c; ++c) {
                    W_emit[static_cast<size_t>(zr) * D_COMM + (off_c + c)] = Q[ri * static_cast<size_t>(n_c) + c];
                }
            }
        };
        place_ortho({0,1,2,3,4,5,6,7,8,9, 16,17,18,19,20,21}, OFF_S, D_SUB_S, splitmix64(seed ^ 0xE11101ULL));
        place_ortho({10,11,12,13, 22,23,24,25}, OFF_M, D_SUB_M, splitmix64(seed ^ 0xE11102ULL));
        place_ortho({14,15, 26,27,28,29,30,31}, OFF_H, D_SUB_H, splitmix64(seed ^ 0xE11103ULL));

        G_mod_m.resize(static_cast<size_t>(D_SUB_M) * 4);
        for (int c = 0; c < D_SUB_M; ++c) {
            for (int k = 0; k < 4; ++k) G_mod_m[static_cast<size_t>(c) * 4 + k] = nd(wr);
            l2_normalize(&G_mod_m[static_cast<size_t>(c) * 4], 4);
        }
        G_mod_h.resize(static_cast<size_t>(D_SUB_H) * 4);
        for (int c = 0; c < D_SUB_H; ++c) {
            for (int k = 0; k < 4; ++k) G_mod_h[static_cast<size_t>(c) * 4 + k] = nd(wr);
            l2_normalize(&G_mod_h[static_cast<size_t>(c) * 4], 4);
        }
        G_sig_h.resize(D_SUB_H);
        for (int c = 0; c < D_SUB_H; ++c) G_sig_h[c] = nd(wr);
        l2_normalize(G_sig_h.data(), D_SUB_H);
        for (int c = 0; c < D_SUB_H; ++c) G_sig_h[c] *= 2.5f;

        G_hist_h.resize(static_cast<size_t>(D_SUB_H) * D_DEEP);
        for (int c = 0; c < D_SUB_H; ++c) {
            for (int j = 0; j < D_DEEP; ++j) G_hist_h[static_cast<size_t>(c) * D_DEEP + j] = nd(wr);
            l2_normalize(&G_hist_h[static_cast<size_t>(c) * D_DEEP], D_DEEP);
        }

        W_eff_pred.assign(static_cast<size_t>(D_IN) * D_MOT, 0.0f);
        x_in_p.assign(D_IN, 0.0f);
        r_comm.assign(D_COMM, 0.0f);
        r_comm_early.assign(D_COMM, 0.0f);
        r_comm_p.assign(D_COMM, 0.0f);
        b_comm.assign(D_COMM, 0.0f);
        theta_comm.assign(D_COMM, 0.06f);
        e_expr.assign(D_COMM, 0.0f);
        e_eff_r.assign(D_COMM, 0.0f);
        e_eff_u.fill(0.0f);
        r_ctx_eff.assign(D_SP, 0.0f);
        r_deep_eff.assign(D_DEEP, 0.0f);
    }

    static void build_toroidal_ei_rect(int gw, int gh, int iw, int ih,
                                       std::vector<std::vector<std::pair<int, float>>>& ei,
                                       std::vector<std::vector<std::pair<int, float>>>& ie) {
        int n_e = gw * gh;
        int n_i = iw * ih;
        ei.assign(n_i, {});
        ie.assign(n_e, {});
        auto wdist = [](int a, int b, int W) {
            int d = std::abs(a - b);
            return std::min(d, W - d);
        };
        for (int iy = 0; iy < ih; ++iy) {
            for (int ix = 0; ix < iw; ++ix) {
                int k = iy * iw + ix;
                int cy = (iy * gh) / ih;
                int cx = (ix * gw) / iw;
                double wsum = 0.0;
                std::vector<std::pair<int, float>> tmp;
                for (int ey = 0; ey < gh; ++ey) {
                    int dy = wdist(ey, cy, gh);
                    if (dy > 3) continue;
                    for (int ex = 0; ex < gw; ++ex) {
                        int dx = wdist(ex, cx, gw);
                        if (dx > 3) continue;
                        float d2 = static_cast<float>(dx * dx + dy * dy);
                        float w = std::exp(-d2 / (2.0f * 1.4f * 1.4f)) + 0.20f * std::exp(-d2 / (2.0f * 2.8f * 2.8f));
                        tmp.push_back({ey * gw + ex, w});
                        wsum += w;
                    }
                }
                for (auto& p : tmp) {
                    float wn = p.second / static_cast<float>(wsum);
                    ei[k].push_back({p.first, wn});
                    ie[p.first].push_back({k, wn});
                }
            }
        }
    }

    static void settle_local_ei_slice(int n_e, int n_i,
                                      const std::vector<std::vector<std::pair<int, float>>>& ei,
                                      const std::vector<std::vector<std::pair<int, float>>>& ie,
                                      const float* W_a, // nullptr if no attractor
                                      const float* b_ad,
                                      const float* th,
                                      const float* h_base,
                                      float* r_out,
                                      int n_iters,
                                      float global_inh_w,
                                      bool smooth_div,
                                      float attr_gain = 0.60f) {
        std::vector<float> r(n_e, 0.0f);
        for (int i = 0; i < n_e; ++i) {
            float pos = std::max(0.0f, h_base[i] - th[i]);
            r[i] = smooth_div ? (pos / (0.55f + pos)) : ((pos * pos) / (0.14f + pos * pos));
        }
        std::vector<float> q_inh(n_i, 0.0f);
        std::vector<float> r_next(n_e, 0.0f);
        for (int it = 0; it < n_iters; ++it) {
            double r_sum = 0.0;
            for (int j = 0; j < n_e; ++j) r_sum += r[j];
            float g_inh = static_cast<float>(r_sum / static_cast<double>(n_e));
            for (int k = 0; k < n_i; ++k) {
                double s = 0.0;
                for (const auto& pw : ei[k]) s += static_cast<double>(pw.second) * r[pw.first];
                q_inh[k] = static_cast<float>(s);
            }
            for (int i = 0; i < n_e; ++i) {
                double inh_s = 0.0;
                for (const auto& pw : ie[i]) inh_s += static_cast<double>(pw.second) * q_inh[pw.first];
                float inh = static_cast<float>(inh_s) + global_inh_w * g_inh;
                double attr_s = 0.0;
                if (W_a) {
                    const float* wa = &W_a[static_cast<size_t>(i) * n_e];
                    for (int j = 0; j < n_e; ++j) {
                        if (r[j] > 1e-4f) attr_s += static_cast<double>(wa[j]) * r[j];
                    }
                }
                float fg = std::max(0.15f, 1.0f - 0.45f * b_ad[i]);
                float u = h_base[i] + attr_gain * fg * static_cast<float>(attr_s) - th[i] - (smooth_div ? 0.65f : 1.35f) * inh;
                float pos = std::max(0.0f, u);
                if (smooth_div) {
                    r_next[i] = 0.30f * r[i] + 0.70f * (pos / (0.45f + 0.85f * inh + pos));
                } else {
                    float denom = 0.12f + 1.45f * inh * inh + pos * pos;
                    r_next[i] = 0.30f * r[i] + 0.70f * ((pos * pos) / denom);
                }
            }
            r.swap(r_next);
        }
        for (int i = 0; i < n_e; ++i) r_out[i] = r[i];
    }

    void predict_x_from_ctx(const std::vector<float>& r, std::array<float, D_IN>& x_pred) const {
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.0;
            const float* row = &W_gen[static_cast<size_t>(d) * D_SP];
            for (int j = 0; j < D_SP; ++j) {
                if (r[j] > 1e-4f) s += static_cast<double>(row[j]) * r[j];
            }
            x_pred[d] = static_cast<float>(s);
        }
    }

    void predict_x_from_eff(const std::array<float, D_MOT>& u_eff, std::array<float, D_IN>& x_pred) const {
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.0;
            const float* row = &W_eff_pred[static_cast<size_t>(d) * D_MOT];
            for (int j = 0; j < D_MOT; ++j) s += static_cast<double>(row[j]) * u_eff[j];
            x_pred[d] = static_cast<float>(s);
        }
    }

    // Factorized Sub-Column Readout -> z_comm = [u_early(16), u_late(16)]
    // Smooth soft-normalization (NO zero-shortcut, NO 0/0 noise amplification!)
    std::array<float, D_Z> compute_z_from_rcomm(const std::vector<float>& rc_early,
                                                const std::vector<float>& rc_late) const {
        auto sub_center_and_project = [&](int off, int len, const std::vector<int>& early_rows,
                                          const std::vector<int>& late_rows, std::array<float, D_Z>& z_acc) {
            double me = 0.0, ml = 0.0;
            double ne = 0.0, nl = 0.0;
            for (int c = 0; c < len; ++c) {
                me += rc_early[off + c];
                ml += rc_late[off + c];
                ne += static_cast<double>(rc_early[off + c]) * rc_early[off + c];
                nl += static_cast<double>(rc_late[off + c]) * rc_late[off + c];
            }
            me /= len; ml /= len;
            float norm_e = static_cast<float>(std::sqrt(ne));
            float norm_l = static_cast<float>(std::sqrt(nl));
            // Smooth within-subcolumn gain control (preserves natural silence amplitude while equalizing active sub-columns)
            float gain_e = norm_e / (0.14f + norm_e);
            float gain_l = norm_l / (0.14f + norm_l);

            std::vector<double> ve(early_rows.size(), 0.0), vl(late_rows.size(), 0.0);
            double pe2 = 0.0, pl2 = 0.0;
            for (size_t ri = 0; ri < early_rows.size(); ++ri) {
                int zr = early_rows[ri];
                const float* we = &W_emit[static_cast<size_t>(zr) * D_COMM];
                double s = 0.0;
                for (int c = 0; c < len; ++c) s += static_cast<double>(we[off + c]) * (rc_early[off + c] - me);
                ve[ri] = s;
                pe2 += s * s;
            }
            for (size_t ri = 0; ri < late_rows.size(); ++ri) {
                int zr = late_rows[ri];
                const float* we = &W_emit[static_cast<size_t>(zr) * D_COMM];
                double s = 0.0;
                for (int c = 0; c < len; ++c) s += static_cast<double>(we[off + c]) * (rc_late[off + c] - ml);
                vl[ri] = s;
                pl2 += s * s;
            }
            double se = gain_e / std::sqrt(0.015 + pe2);
            double sl = gain_l / std::sqrt(0.015 + pl2);
            for (size_t ri = 0; ri < early_rows.size(); ++ri) z_acc[early_rows[ri]] = static_cast<float>(ve[ri] * se);
            for (size_t ri = 0; ri < late_rows.size(); ++ri) z_acc[late_rows[ri]] = static_cast<float>(vl[ri] * sl);
        };

        std::array<float, D_Z> z{};
        sub_center_and_project(OFF_S, D_SUB_S, {0,1,2,3,4,5,6,7,8,9}, {16,17,18,19,20,21}, z);
        sub_center_and_project(OFF_M, D_SUB_M, {10,11,12,13}, {22,23,24,25}, z);
        sub_center_and_project(OFF_H, D_SUB_H, {14,15}, {26,27,28,29,30,31}, z);

        // Soft global normalization (live R_comm norm preserved smoothly when quiet; ~0.99 when active)
        double n2 = 0.0;
        for (int d = 0; d < D_Z; ++d) n2 += static_cast<double>(z[d]) * z[d];
        float inv = 1.0f / static_cast<float>(std::sqrt(0.025 + n2));
        for (int d = 0; d < D_Z; ++d) z[d] *= inv;
        return z;
    }

    // Core-state vector for Whole-State Observers (S_ctx + R_deep + 4D mods + R_hist = 484D)
    std::vector<float> get_core_state_vec() const {
        std::vector<float> s;
        s.reserve(D_SP + D_DEEP + 4 + D_DEEP);
        s.insert(s.end(), r_ctx.begin(), r_ctx.end());
        s.insert(s.end(), r_deep.begin(), r_deep.end());
        s.push_back(m_vig);
        s.push_back(m_cur);
        s.push_back(m_sat);
        s.push_back(m_avr);
        s.insert(s.end(), r_hist.begin(), r_hist.end());
        return s;
    }

    // Bilinear core-state vector (388 linear + 16*16 + 16*4 + 16*4 = 772D)
    std::vector<float> get_core_bilinear_vec() const {
        std::vector<float> s = get_core_state_vec();
        std::array<float, 16> pc{}, pd{};
        for (int i = 0; i < D_SP; ++i) pc[i / 16] += r_ctx[i] * 0.25f;
        for (int i = 0; i < D_DEEP; ++i) pd[i / 8] += r_deep[i] * 0.35f;
        std::array<float, 4> mods = {m_vig, m_cur, m_sat, m_avr};
        s.reserve(D_SP + D_DEEP + 4 + 256 + 64 + 64);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) s.push_back(pc[i] * pd[j]);
        }
        for (int i = 0; i < 16; ++i) {
            for (int k = 0; k < 4; ++k) s.push_back(pc[i] * mods[k]);
        }
        for (int i = 0; i < 16; ++i) {
            for (int k = 0; k < 4; ++k) s.push_back(pd[i] * mods[k]);
        }
        return s;
    }

    // Re-settle ONLY R_comm given current S_ctx/R_deep and an external (r_comm, b_comm, mods) state
    // Used for causal state transplant!
    std::array<float, D_Z> settle_rcomm_from_state(const std::vector<float>& rc_init,
                                                   const std::vector<float>& bc_init,
                                                   const std::array<float, 4>& mods_in) const {
        float ms = 0.0f; for (float v : r_ctx) ms += v; ms /= D_SP;
        float ms_c = 0.0f; for (float v : r_ctx_ctx) ms_c += v; ms_c /= D_SP;
        float md = 0.0f; for (float v : r_deep) md += v; md /= D_DEEP;

        std::vector<float> rc_early(D_COMM, 0.0f), rc_late(D_COMM, 0.0f);
        std::vector<float> h_s(D_SUB_S, 0.0f), h_m(D_SUB_M, 0.0f), h_h(D_SUB_H, 0.0f);

        float sens_amp = norm_vec(r_ctx.data(), D_SP);
        sens_amp = sens_amp / (0.15f + sens_amp);
        for (int ci = 0; ci < D_SUB_S; ++ci) {
            double ds = 0.0;
            const float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
            const float* wf = &W_cs_fast[static_cast<size_t>(ci) * RF_FAN_S];
            const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
            for (int k = 0; k < RF_FAN_S; ++k) ds += static_cast<double>(ws[k] + wf[k]) * (r_ctx[rfs[k]] - ms);
            float f_ds = static_cast<float>(ds);
            float he = 2.00f * f_ds + 1.10f * rc_init[OFF_S + ci];
            rc_early[OFF_S + ci] = 0.5f * (1.0f + std::tanh(0.45f * he));
            h_s[ci] = 0.85f * sens_amp + 1.60f * f_ds + 1.80f * rc_init[OFF_S + ci] - 0.03f * bc_init[OFF_S + ci];
        }

        for (int ci = 0; ci < D_SUB_M; ++ci) {
            double dm = 0.0;
            const float* wm = &W_cm_slow[static_cast<size_t>(ci) * RF_FAN_M];
            const float* wmf = &W_cm_fast[static_cast<size_t>(ci) * RF_FAN_M];
            const int* rfm = &rf_m_idx[static_cast<size_t>(ci) * RF_FAN_M];
            for (int k = 0; k < RF_FAN_M; ++k) {
                float mix_r = (0.90f * r_ctx[rfm[k]] + 0.10f * r_ctx_ctx[rfm[k]]) - (0.90f * ms + 0.10f * ms_c);
                dm += static_cast<double>(wm[k] + wmf[k]) * mix_r;
            }
            float mod_b = 0.0f;
            for (int m = 0; m < 4; ++m) mod_b += G_mod_m[static_cast<size_t>(ci) * 4 + m] * mods_in[m];
            float f_dm = static_cast<float>(dm);
            float he = 1.60f * f_dm + 0.55f * mod_b + 1.25f * rc_init[OFF_M + ci];
            rc_early[OFF_M + ci] = 0.5f * (1.0f + std::tanh(0.45f * he));
            h_m[ci] = 0.85f * sens_amp + 1.30f * f_dm + 0.70f * mod_b + 2.00f * rc_init[OFF_M + ci] - 0.03f * bc_init[OFF_M + ci];
        }

        float sig_a_local = (norm_vec(r_deep.data(), D_DEEP) > 0.05f)
                                ? clampf(dot_vec(w_sig.data(), r_deep.data(), D_DEEP) / (0.35f + norm_vec(r_deep.data(), D_DEEP)), -0.5f, 1.5f)
                                : 0.0f;
        float mean_rh = 0.0f; for (float v : r_hist) mean_rh += v; mean_rh /= D_DEEP;
        for (int ci = 0; ci < D_SUB_H; ++ci) {
            double dd = 0.0;
            const float* wd = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
            const float* wdf = &W_cd_fast[static_cast<size_t>(ci) * RF_FAN_D];
            const int* rfd = &rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D];
            for (int k = 0; k < RF_FAN_D; ++k) dd += static_cast<double>(wd[k] + wdf[k]) * (r_deep[rfd[k]] - md);
            double dh = 0.0;
            const float* wh = &G_hist_h[static_cast<size_t>(ci) * D_DEEP];
            for (int j = 0; j < D_DEEP; ++j) dh += static_cast<double>(wh[j]) * (r_hist[j] - mean_rh);
            float mod_b = 0.0f;
            for (int m = 0; m < 4; ++m) mod_b += G_mod_h[static_cast<size_t>(ci) * 4 + m] * mods_in[m];
            float sig_drv = G_sig_h[ci] * sig_a_local;
            float f_dd = static_cast<float>(dd);
            float f_dh = 20.0f * static_cast<float>(dh);
            float he = 0.15f * f_dd + 0.08f * f_dh + 0.20f * sig_drv + 0.40f * mod_b + 3.60f * rc_init[OFF_H + ci];
            rc_early[OFF_H + ci] = 0.5f * (1.0f + std::tanh(0.45f * he));
            h_h[ci] = 0.15f * f_dd + 0.08f * f_dh + 0.20f * sig_drv + 0.55f * mod_b + 4.40f * rc_init[OFF_H + ci] - 0.06f * bc_init[OFF_H + ci];
        }

        settle_local_ei_slice(D_SUB_S, N_INH_S, ei_sub_s, ie_sub_s, nullptr, &bc_init[OFF_S], &theta_comm[OFF_S],
                              h_s.data(), &rc_late[OFF_S], 4, 0.35f, true, 0.0f);
        settle_local_ei_slice(D_SUB_M, N_INH_M, ei_sub_m, ie_sub_m, nullptr, &bc_init[OFF_M], &theta_comm[OFF_M],
                              h_m.data(), &rc_late[OFF_M], 4, 0.35f, true, 0.0f);
        settle_local_ei_slice(D_SUB_H, N_INH_H, ei_sub_h, ie_sub_h, W_h_attr.data(), &bc_init[OFF_H], &theta_comm[OFF_H],
                              h_h.data(), &rc_late[OFF_H], 4, 2.10f, true, 0.35f);

        return compute_z_from_rcomm(rc_early, rc_late);
    }

    StepResult step_tick(const float* x_in, bool freeze_plast) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        r_ctx_p = r_ctx;
        r_deep_p = r_deep;
        r_comm_p = r_comm;
        float prev_ctx_norm = norm_vec(r_ctx_p.data(), D_SP);
        float prev_deep_norm = norm_vec(r_deep_p.data(), D_DEEP);
        float x_in_norm = norm_vec(x_in, D_IN);
        bool has_sens = (x_in_norm > 1e-5f); // Pure physical check: external transducer non-zero

        for (int i = 0; i < D_SP; ++i) {
            b_ctx[i] = has_sens ? (0.90f * b_ctx[i] + 0.24f * r_ctx_p[i])
                                : (0.85f * b_ctx[i] + 0.45f * r_ctx_p[i]);
            r_ctx_ema[i] = 0.90f * r_ctx_ema[i] + 0.10f * r_ctx_p[i];
            r_ctx_ctx[i] = has_sens ? (0.80f * r_ctx_ctx[i] + 0.20f * r_ctx_p[i]) : (0.86f * r_ctx_ctx[i]);
        }
        for (int i = 0; i < D_DEEP; ++i) {
            b_deep[i] = has_sens ? (0.90f * b_deep[i] + 0.085f * r_deep_p[i])
                                 : (0.955f * b_deep[i] + 0.075f * r_deep_p[i]);
            r_deep_trace[i] = has_sens ? (0.82f * r_deep_trace[i] + 0.18f * r_deep_p[i])
                                       : (0.55f * r_deep_trace[i]);
        }
        for (int i = 0; i < D_COMM; ++i) {
            b_comm[i] = 0.82f * b_comm[i] + 0.22f * r_comm_p[i];
            e_expr[i] *= has_sens ? 0.955f : 0.88f;
        }

        // 1. Sensory prediction residual
        std::array<float, D_IN> x_pred_ctx{};
        if (prev_ctx_norm > 0.05f) predict_x_from_ctx(r_ctx_p, x_pred_ctx);
        std::array<float, D_IN> x_resid{};
        double res2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            x_resid[d] = x_in[d] - x_pred_ctx[d];
            res2 += static_cast<double>(x_resid[d]) * x_resid[d];
        }
        float resid_norm = static_cast<float>(std::sqrt(res2));
        sens_surp = has_sens ? resid_norm : 0.0f;

        // 2. Settle S_ctx (smooth population code preserves M+C superposition; W_rec_s leads on x_in==0)
        std::vector<float> h_ctx(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float s_drv = 2.60f * dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x_in, D_IN);
            double rec_s = 0.0;
            if (prev_ctx_norm > 0.04f) {
                const float* wr = &W_rec_s[static_cast<size_t>(i) * D_SP];
                for (int j = 0; j < D_SP; ++j) {
                    if (r_ctx_p[j] > 1e-4f) rec_s += static_cast<double>(wr[j]) * r_ctx_p[j];
                }
            }
            float rec_gain = has_sens ? 0.04f : (prev_has_sens ? 1.85f : 0.05f);
            float b_w = has_sens ? 0.14f : 1.45f;
            h_ctx[i] = s_drv + rec_gain * static_cast<float>(rec_s) - b_w * b_ctx[i] + 0.010f * nd(rng);
        }
        settle_local_ei_slice(D_SP, N_INH, ei_ctx, ie_ctx, W_attr_s.data(), b_ctx.data(), theta_ctx.data(),
                              h_ctx.data(), r_ctx.data(), 4, has_sens ? 2.60f : 5.20f, true, has_sens ? 0.45f : 0.02f);
        float ctx_norm = norm_vec(r_ctx.data(), D_SP);

        // Adaptive online surprise baseline & scale-invariant chaotic overload detection
        float cos_sp_raw = (prev_ctx_norm > 0.08f) ? cosine_sim(r_ctx.data(), r_ctx_p.data(), D_SP) : 0.0f;
        float cos_xin_prev = (has_sens && prev_has_sens && norm_vec(x_in_p.data(), D_IN) > 1e-4f)
                                 ? cosine_sim(x_in, x_in_p.data(), D_IN)
                                 : 0.0f;
        bool is_active_trans = has_sens && prev_has_sens && (cos_sp_raw < 0.78f);
        // Chaotic overload: high-amplitude input uncorrelated with immediately preceding tick
        bool extreme_overload = has_sens && (x_in_norm > 1.80f * x_norm_ema) &&
                                (sens_surp > 1.75f * surp_ema) &&
                                (!prev_has_sens || cos_xin_prev < 0.38f);
        if (!freeze_plast && has_sens && !extreme_overload) {
            x_norm_ema = 0.996f * x_norm_ema + 0.004f * x_in_norm;
            surp_ema = 0.988f * surp_ema + 0.012f * sens_surp;
            surp_dev = 0.988f * surp_dev + 0.012f * std::abs(sens_surp - surp_ema);
            if (is_active_trans) {
                outcome_surp_ema = 0.985f * outcome_surp_ema + 0.015f * sens_surp;
                outcome_x_ema = 0.985f * outcome_x_ema + 0.015f * x_in_norm;
            }
        }
        bool was_prev_sens = prev_has_sens;
        prev_has_sens = has_sens;
        for (int d = 0; d < D_IN; ++d) x_in_p[d] = x_in[d];

        // S_ctx plasticity: generative W_gen + mild W_attr_s + transition W_rec_s (Cue -> Content)
        if (!freeze_plast && has_sens && ctx_norm > 0.08f) {
            std::vector<int> act_s, act_st;
            for (int i = 0; i < D_SP; ++i) {
                if (r_ctx[i] > 0.04f) act_s.push_back(i);
                if (r_ctx_trace[i] > 0.04f) act_st.push_back(i);
            }
            float denom = 1e-4f;
            for (int j : act_s) denom += r_ctx[j] * r_ctx[j];
            float eta_g = 0.24f / denom;
            for (int d = 0; d < D_IN; ++d) {
                float err_d = x_in[d] - dot_vec(&W_gen[static_cast<size_t>(d) * D_SP], r_ctx.data(), D_SP);
                float* row = &W_gen[static_cast<size_t>(d) * D_SP];
                for (int j : act_s) row[j] = clampf(0.99998f * row[j] + eta_g * err_d * r_ctx[j], -2.0f, 2.0f);
            }
            // Adaptive surprise gating (zero hardcoded 0.65 norm threshold!)
            bool is_salient_sens = (sens_surp > 0.60f * outcome_surp_ema) && !extreme_overload;
            if (is_salient_sens) {
                for (int i : act_s) {
                    float* wa = &W_attr_s[static_cast<size_t>(i) * D_SP];
                    double pred = 0.0;
                    for (int j : act_s) pred += static_cast<double>(wa[j]) * r_ctx[j];
                    float err = r_ctx[i] - static_cast<float>(pred);
                    for (int j : act_s) wa[j] = clampf(0.9995f * wa[j] + 0.010f * err * r_ctx[j], -0.18f, 0.18f);
                }
            }
            // Bind Cue -> Content on salient transitions with gentle multi-trial plasticity (avoids later overwrite)
            float trace_norm = norm_vec(r_ctx_trace.data(), D_SP);
            if (was_prev_sens && prev_ctx_norm > 0.08f && cos_sp_raw < 0.78f &&
                is_salient_sens && trace_norm > 0.35f * ctx_norm && !act_st.empty()) {
                float rt2 = 0.20f;
                for (int j : act_st) rt2 += r_ctx_trace[j] * r_ctx_trace[j];
                float eta_r = (x_in_norm > 0.95f * x_norm_ema && sens_surp < 1.15f * outcome_surp_ema ? 0.30f : 0.02f) / rt2;
                for (int i : act_s) {
                    float* wr = &W_rec_s[static_cast<size_t>(i) * D_SP];
                    double pred = 0.0;
                    for (int j : act_st) pred += static_cast<double>(wr[j]) * r_ctx_trace[j];
                    float err = r_ctx[i] - static_cast<float>(pred);
                    for (int j : act_st) wr[j] = clampf(0.9997f * wr[j] + eta_r * err * r_ctx_trace[j], -1.3f, 1.3f);
                }
            } else if (!is_salient_sens && x_in_norm < 0.85f * x_norm_ema && !act_s.empty()) {
                float r2 = 0.25f;
                for (int j : act_s) r2 += r_ctx[j] * r_ctx[j];
                float eta_calm_r = 0.35f / r2;
                for (int i = 0; i < D_SP; ++i) {
                    float* wr = &W_rec_s[static_cast<size_t>(i) * D_SP];
                    double pred = 0.0;
                    for (int j : act_s) pred += static_cast<double>(wr[j]) * r_ctx[j];
                    float err = 0.0f - static_cast<float>(pred);
                    if (std::abs(err) > 1e-4f) {
                        for (int j : act_s) wr[j] = clampf(wr[j] + eta_calm_r * err * r_ctx[j], -1.3f, 1.3f);
                    }
                }
            }
        }
        for (int i = 0; i < D_SP; ++i) {
            r_ctx_trace[i] = has_sens ? (0.60f * r_ctx_trace[i] + 0.40f * r_ctx[i]) : (0.50f * r_ctx_trace[i]);
        }

        // 3. Settle R_deep:
        //    - When S_ctx is active (has_sens or Cue->Content recall settling), S_ctx + W_dd leads cleanly;
        //    - Once S_ctx goes quiet in I_ext==0, significance (prev_sig > 0.24) gates self-reverberatory working memory!
        float prev_sig = (prev_deep_norm > 0.06f)
                             ? clampf(dot_vec(w_sig.data(), r_deep_p.data(), D_DEEP) / (0.35f + prev_deep_norm), -0.5f, 1.5f)
                             : 0.0f;
        bool ctx_driving = !has_sens && (ctx_norm > 0.70f);
        float sig_pos = std::max(0.0f, prev_sig - 0.165f);
        float dd_gain = has_sens ? 1.05f : 0.0f;
        float deep_self = has_sens ? 0.15f : (ctx_driving ? 0.0f : clampf(0.05f + 34.0f * sig_pos, 0.05f, 2.18f));
        float deep_b_w = has_sens ? 0.14f : (ctx_driving ? 0.0f : 0.62f);

        std::vector<float> h_deep(D_DEEP, 0.0f);
        for (int i = 0; i < D_DEEP; ++i) {
            float sd = (ctx_driving ? 3.10f : 2.40f) * dot_vec(&W_sd[static_cast<size_t>(i) * D_SP], r_ctx.data(), D_SP);
            double dd = 0.0;
            if (prev_deep_norm > 0.04f && has_sens) {
                const float* wd = &W_dd[static_cast<size_t>(i) * D_DEEP];
                for (int j = 0; j < D_DEEP; ++j) {
                    if (r_deep_p[j] > 1e-4f) dd += static_cast<double>(wd[j]) * r_deep_p[j];
                }
            }
            h_deep[i] = sd + dd_gain * static_cast<float>(dd) + deep_self * r_deep_p[i]
                        - deep_b_w * b_deep[i] + 0.008f * nd(rng);
        }
        std::vector<std::vector<std::pair<int, float>>> empty_ei(N_DINH), empty_ie(D_DEEP);
        settle_local_ei_slice(D_DEEP, N_DINH, empty_ei, empty_ie,
                              has_sens ? W_dd.data() : nullptr,
                              b_deep.data(), theta_deep.data(),
                              h_deep.data(), r_deep.data(), 3, has_sens ? 6.20f : 1.45f, !has_sens, has_sens ? 0.48f : 0.0f);
        float deep_norm = norm_vec(r_deep.data(), D_DEEP);

        // R_deep W_dd + contrastive w_sig plasticity (active-transition surprise vs calm, ZERO hardcoded norm gates!)
        if (!freeze_plast && deep_norm > 0.06f) {
            std::vector<int> act_d, act_dt;
            for (int i = 0; i < D_DEEP; ++i) {
                if (r_deep[i] > 0.04f) act_d.push_back(i);
                if (r_deep_trace[i] > 0.04f) act_dt.push_back(i);
            }
            if (has_sens && was_prev_sens && !act_dt.empty()) {
                float dt2 = 0.20f;
                for (int j : act_dt) dt2 += r_deep_trace[j] * r_deep_trace[j];
                float eta_d = 0.42f / dt2;
                for (int i : act_d) {
                    float* wd = &W_dd[static_cast<size_t>(i) * D_DEEP];
                    double pred = 0.0;
                    for (int j : act_dt) pred += static_cast<double>(wd[j]) * r_deep_trace[j];
                    float err = r_deep[i] - static_cast<float>(pred);
                    for (int j : act_dt) wd[j] = clampf(0.9997f * wd[j] + eta_d * err * r_deep_trace[j], -1.0f, 1.0f);
                }
                // Uniform self-attractor consolidation on active patterns so all Cue->Content targets can sustain if significant
                if (x_in_norm > 0.90f * x_norm_ema && !extreme_overload) {
                    float d2 = 0.25f;
                    for (int j : act_d) d2 += r_deep[j] * r_deep[j];
                    float eta_self = 0.14f / d2;
                    for (int i : act_d) {
                        float* wd = &W_dd[static_cast<size_t>(i) * D_DEEP];
                        double pred = 0.0;
                        for (int j : act_d) pred += static_cast<double>(wd[j]) * r_deep[j];
                        float err = r_deep[i] - static_cast<float>(pred);
                        for (int j : act_d) wd[j] = clampf(wd[j] + eta_self * err * r_deep[j], -1.0f, 1.0f);
                    }
                }
            }
            if (has_sens && !extreme_overload && !act_dt.empty()) {
                // Contrastive significance learning via active-transition norm & surprise baselines:
                //   Inquiry outcome (x_in_norm > 1.12*outcome_x_ema & sens_surp > 1.07*outcome_surp_ema) -> +w_sig
                //   Calm outcomes / steady calm -> negative w_sig
                bool calm_amp = (x_in_norm < 0.96f * outcome_x_ema);
                if (is_active_trans && sens_surp > 1.07f * outcome_surp_ema && x_in_norm > 1.12f * outcome_x_ema) {
                    float t_sal = clampf((sens_surp - outcome_surp_ema) / std::max(0.15f, outcome_surp_ema) * 2.20f + 1.25f, 1.10f, 1.70f);
                    float cur_s = dot_vec(w_sig.data(), r_deep_trace.data(), D_DEEP);
                    float rt2 = 0.12f;
                    for (int j : act_dt) rt2 += r_deep_trace[j] * r_deep_trace[j];
                    float eta_sig = 1.15f / rt2;
                    for (int j : act_dt) {
                        w_sig[j] = clampf(w_sig[j] + eta_sig * (t_sal - cur_s) * r_deep_trace[j], -1.0f, 1.8f);
                    }
                } else if (is_active_trans && calm_amp) {
                    float cur_s = dot_vec(w_sig.data(), r_deep_trace.data(), D_DEEP);
                    float rt2 = 0.12f;
                    for (int j : act_dt) rt2 += r_deep_trace[j] * r_deep_trace[j];
                    float eta_sig = 0.70f / rt2;
                    for (int j : act_dt) {
                        w_sig[j] = clampf(w_sig[j] + eta_sig * (-0.42f - cur_s) * r_deep_trace[j], -1.0f, 1.8f);
                    }
                    if (!act_d.empty()) {
                        float cur_d = dot_vec(w_sig.data(), r_deep.data(), D_DEEP);
                        float rd2 = 0.15f;
                        for (int j : act_d) rd2 += r_deep[j] * r_deep[j];
                        float eta_d_sig = 0.45f / rd2;
                        for (int j : act_d) {
                            w_sig[j] = clampf(w_sig[j] + eta_d_sig * (-0.42f - cur_d) * r_deep[j], -1.0f, 1.8f);
                        }
                    }
                } else if (!is_active_trans && x_in_norm < 0.85f * x_norm_ema && sens_surp < 0.95f * surp_ema && !act_d.empty()) {
                    float cur_s = dot_vec(w_sig.data(), r_deep.data(), D_DEEP);
                    float r2 = 0.15f;
                    for (int j : act_d) r2 += r_deep[j] * r_deep[j];
                    float eta_sig = 0.45f / r2;
                    for (int j : act_d) {
                        w_sig[j] = clampf(w_sig[j] + eta_sig * (-0.42f - cur_s) * r_deep[j], -1.0f, 1.8f);
                    }
                }
            }
        }
        sig_curr = (deep_norm > 0.05f) ? clampf(dot_vec(w_sig.data(), r_deep.data(), D_DEEP) / (0.35f + deep_norm), -0.5f, 1.5f) : 0.0f;
        if (has_sens && !freeze_plast && !extreme_overload && deep_norm > 0.06f &&
            is_active_trans && sens_surp > 0.90f * outcome_surp_ema) {
            float h_alpha = 0.010f;
            for (int i = 0; i < D_DEEP; ++i) r_hist[i] = (1.0f - h_alpha) * r_hist[i] + h_alpha * r_deep[i];
        }

        // 4. Sensorimotor Efference Consequence Learning (ZERO speaking reward; skipped when organ detached!)
        eff_age += 1.0f;
        eff_strength *= 0.80f;
        for (float& e : e_eff_r) e *= 0.80f;
        for (float& u : e_eff_u) u *= 0.80f;
        for (float& rc : r_ctx_eff) rc *= 0.82f;
        for (float& rd : r_deep_eff) rd *= 0.82f;

        bool in_eff_window = (!detach_r_comm_organ && eff_strength > 0.20f && eff_age >= 1.5f && eff_age <= 5.5f);
        float da_pulse = 0.0f;
        float aversive_pulse = 0.0f;

        // Also detect unpredicted high-surprise chaotic overload
        if (has_sens && extreme_overload && !detach_r_comm_organ) {
            if (eff_age <= 14.0f || m_avr > 0.08f) {
                aversive_pulse = clampf((sens_surp - surp_ema) / std::max(0.15f, surp_ema) * 0.75f, 0.55f, 1.5f);
                if (!freeze_plast) m_avr = clampf(m_avr + 0.50f * aversive_pulse, 0.0f, 1.8f);
            }
        }

        if (in_eff_window && has_sens && sens_surp > 0.90f * surp_ema) {
            float eff_u_norm = norm_vec(e_eff_u.data(), D_MOT);
            std::array<float, D_IN> x_pred_unit{};
            if (eff_u_norm > 1e-4f) {
                std::array<float, D_MOT> u_dir = e_eff_u;
                for (float& v : u_dir) v /= eff_u_norm;
                predict_x_from_eff(u_dir, x_pred_unit);
            }
            double e2 = 0.0;
            for (int d = 0; d < D_IN; ++d) {
                double diff = static_cast<double>(x_resid[d]) - x_pred_unit[d];
                e2 += diff * diff;
            }
            float err_comm = static_cast<float>(std::sqrt(e2));
            float pred_cos = cosine_sim(x_resid.data(), x_pred_unit.data(), D_IN);

            bool overload_mismatch = extreme_overload && (pred_cos < 0.25f);
            if (overload_mismatch) {
                aversive_pulse = std::max(aversive_pulse, clampf(err_comm - 0.65f, 0.2f, 1.5f));
                if (!freeze_plast) m_avr = clampf(m_avr + 0.35f * aversive_pulse, 0.0f, 1.8f);
            } else {
                float prev_slow = err_comm_ema_slow;
                err_comm_ema_fast = 0.65f * err_comm_ema_fast + 0.35f * err_comm;
                err_comm_ema_slow = 0.92f * err_comm_ema_slow + 0.08f * err_comm;
                float lp_comm = std::max(0.0f, prev_slow - err_comm_ema_fast);
                float match_pos = std::max(0.0f, pred_cos);
                if (!freeze_plast && eff_u_norm > 1e-4f) {
                    std::array<float, D_MOT> u_dir = e_eff_u;
                    for (float& v : u_dir) v /= eff_u_norm;
                    for (int d = 0; d < D_IN; ++d) {
                        float ed = x_resid[d] - x_pred_unit[d];
                        float* row = &W_eff_pred[static_cast<size_t>(d) * D_MOT];
                        for (int j = 0; j < D_MOT; ++j) row[j] = clampf(row[j] + 0.38f * ed * u_dir[j], -2.0f, 2.0f);
                    }
                }
                if (match_pos > 0.22f || lp_comm > 0.02f) {
                    da_pulse = 0.65f * match_pos + 1.15f * lp_comm;
                    if (!freeze_plast) {
                        m_avr = clampf(m_avr - 0.06f * match_pos, 0.0f, 1.8f);
                        m_avr_slow = clampf(m_avr_slow - 0.025f * match_pos, 0.0f, 1.8f);
                        mat_comm = clampf(mat_comm + 0.04f * (0.35f + match_pos) * (1.0f - mat_comm), 0.0f, 0.95f);
                    }
                }
            }
        }

        // Update 4D Modulators + durable aversive consolidation
        float rep_cos = (has_sens && ctx_norm > 0.08f && norm_vec(r_ctx_ema.data(), D_SP) > 0.08f)
                            ? std::max(0.0f, cosine_sim(r_ctx.data(), r_ctx_ema.data(), D_SP))
                            : 0.0f;
        m_sat = clampf(0.82f * m_sat + 0.18f * std::max(0.0f, rep_cos - 0.78f) * 3.8f, 0.0f, 1.5f);
        float internal_vig = (!has_sens && deep_norm > 0.08f) ? std::max(0.0f, sig_curr - 0.05f) * 1.8f : 0.0f;
        m_vig = clampf(0.76f * m_vig + 0.24f * std::max(0.0f, sens_surp - 0.75f * surp_ema) + 0.30f * internal_vig + 0.25f * aversive_pulse, 0.0f, 2.0f);
        m_cur = clampf(0.996f * m_cur + 0.12f * da_pulse - 0.15f * aversive_pulse, 0.0f, 1.5f);
        if (!freeze_plast) {
            m_avr = clampf(0.9994f * m_avr, 0.0f, 1.8f);
            m_avr_slow = clampf(0.99996f * m_avr_slow + 0.0020f * std::max(0.0f, m_avr - m_avr_slow), 0.0f, 1.8f);
        }
        float avr_eff = std::max(m_avr, m_avr_slow);

        // If organ is detached (organ-free development): skip R_comm update & plasticity, return silent!
        if (detach_r_comm_organ) {
            std::fill(r_comm.begin(), r_comm.end(), 0.0f);
            std::fill(r_comm_early.begin(), r_comm_early.end(), 0.0f);
            float novel_drive = has_sens ? (1.75f * std::max(0.0f, sens_surp - 0.80f * surp_ema)) : 0.0f;
            float internal_drive = 4.60f * std::max(0.0f, sig_curr - 0.165f) * clampf(0.45f + deep_norm, 0.0f, 1.4f);
            float curiosity_drive = 0.25f * m_cur * std::max(0.0f, sig_curr + 0.45f * sens_surp - 0.35f);
            scalar_alert = novel_drive + internal_drive + curiosity_drive - (1.25f * avr_eff + 0.75f * m_sat);
            last_hab_ov = 0.0f;
            StepResult res;
            res.emitted = false;
            res.g_init = -1.0f;
            return res;
        }

        // Contingent RF consolidation in R_comm (when nu_da or aversive pulse fires)
        if (!freeze_plast && (da_pulse > 0.12f || aversive_pulse > 0.10f)) {
            float sign_cap = (aversive_pulse > 0.10f) ? (-0.70f * aversive_pulse) : clampf(da_pulse * 0.75f, 0.0f, 1.1f);
            float ms_e = 0.0f; for (float v : r_ctx_eff) ms_e += v; ms_e /= D_SP;
            float md_e = 0.0f; for (float v : r_deep_eff) md_e += v; md_e /= D_DEEP;
            if (sign_cap > 0.0f) {
                for (int ci = 0; ci < D_SUB_S; ++ci) {
                    if (e_eff_r[OFF_S + ci] < 0.04f) continue;
                    float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
                    const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
                    for (int k = 0; k < RF_FAN_S; ++k) {
                        float rc = r_ctx_eff[rfs[k]] - 1.05f * ms_e;
                        ws[k] = clampf(ws[k] + sign_cap * 0.0015f * e_eff_r[OFF_S + ci] * (rc - 0.25f * ws[k]), -1.2f, 1.2f);
                    }
                    l2_normalize(ws, RF_FAN_S);
                }
                for (int ci = 0; ci < D_SUB_M; ++ci) {
                    if (e_eff_r[OFF_M + ci] < 0.04f) continue;
                    float* wm = &W_cm_slow[static_cast<size_t>(ci) * RF_FAN_M];
                    const int* rfm = &rf_m_idx[static_cast<size_t>(ci) * RF_FAN_M];
                    for (int k = 0; k < RF_FAN_M; ++k) {
                        float rc = r_ctx_eff[rfm[k]] - 1.05f * ms_e;
                        wm[k] = clampf(wm[k] + sign_cap * 0.003f * e_eff_r[OFF_M + ci] * (rc - 0.25f * wm[k]), -1.2f, 1.2f);
                    }
                    l2_normalize(wm, RF_FAN_M);
                }
                for (int ci = 0; ci < D_SUB_H; ++ci) {
                    if (e_eff_r[OFF_H + ci] < 0.04f) continue;
                    float* wds = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
                    const int* rfd = &rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D];
                    for (int k = 0; k < RF_FAN_D; ++k) {
                        float rd = r_deep_eff[rfd[k]] - 1.15f * md_e;
                        wds[k] = clampf(wds[k] + sign_cap * 0.004f * e_eff_r[OFF_H + ci] * (rd - 0.25f * wds[k]), -1.2f, 1.2f);
                    }
                }
            } else {
                for (int ci = 0; ci < D_SUB_S; ++ci) {
                    if (e_eff_r[OFF_S + ci] < 0.04f) continue;
                    float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
                    for (int k = 0; k < RF_FAN_S; ++k) ws[k] *= (1.0f + 0.12f * sign_cap * e_eff_r[OFF_S + ci]);
                }
            }
        }

        // 5. Settle Factorized Sub-Column R_comm (strictly within-subcolumn normalization/inhibition!)
        float ms = 0.0f; for (float v : r_ctx) ms += v; ms /= D_SP;
        float ms_c = 0.0f; for (float v : r_ctx_ctx) ms_c += v; ms_c /= D_SP;
        float md = 0.0f; for (float v : r_deep) md += v; md /= D_DEEP;
        std::array<float, 4> mods = {m_vig, m_cur, m_sat, avr_eff};
        float babble_lman = 0.012f * (1.0f - 0.85f * mat_comm) * (1.0f - 0.75f * clampf(avr_eff, 0.0f, 1.3f));

        std::vector<float> h_s(D_SUB_S, 0.0f), h_m(D_SUB_M, 0.0f), h_h(D_SUB_H, 0.0f);
        r_comm_early.assign(D_COMM, 0.0f);

        // Sub-column S (Sensory / Content): pure S_ctx drive around smooth tonic baseline (no zero-clipping!)
        float sens_amp = ctx_norm / (0.15f + ctx_norm);
        for (int ci = 0; ci < D_SUB_S; ++ci) {
            double ds = 0.0;
            const float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
            const float* wf = &W_cs_fast[static_cast<size_t>(ci) * RF_FAN_S];
            const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
            for (int k = 0; k < RF_FAN_S; ++k) ds += static_cast<double>(ws[k] + wf[k]) * (r_ctx[rfs[k]] - ms);
            float f_ds = static_cast<float>(ds);
            float he = 2.60f * f_ds - 0.25f * avr_eff + babble_lman * nd(rng);
            r_comm_early[OFF_S + ci] = 0.5f * (1.0f + std::tanh(0.45f * he));
            h_s[ci] = 0.85f * sens_amp + 1.85f * f_ds + 0.04f * r_comm_p[OFF_S + ci] - 0.03f * b_comm[OFF_S + ci] - 0.45f * avr_eff;
        }

        // Sub-column M (Contextual-Modulation): S_ctx + contextual trace + 4D functional modulators
        for (int ci = 0; ci < D_SUB_M; ++ci) {
            double dm = 0.0;
            const float* wm = &W_cm_slow[static_cast<size_t>(ci) * RF_FAN_M];
            const float* wmf = &W_cm_fast[static_cast<size_t>(ci) * RF_FAN_M];
            const int* rfm = &rf_m_idx[static_cast<size_t>(ci) * RF_FAN_M];
            for (int k = 0; k < RF_FAN_M; ++k) {
                float mix_r = (0.95f * r_ctx[rfm[k]] + 0.05f * r_ctx_ctx[rfm[k]]) - (0.95f * ms + 0.05f * ms_c);
                dm += static_cast<double>(wm[k] + wmf[k]) * mix_r;
            }
            float mod_b = 0.0f;
            for (int m = 0; m < 4; ++m) mod_b += G_mod_m[static_cast<size_t>(ci) * 4 + m] * mods[m];
            float f_dm = static_cast<float>(dm);
            float he = 2.60f * f_dm + 0.12f * mod_b - 0.25f * avr_eff + babble_lman * nd(rng);
            r_comm_early[OFF_M + ci] = 0.5f * (1.0f + std::tanh(0.45f * he));
            h_m[ci] = 0.85f * sens_amp + 1.85f * f_dm + 0.12f * mod_b + 0.04f * r_comm_p[OFF_M + ci]
                      - 0.03f * b_comm[OFF_M + ci] - 0.45f * avr_eff;
        }

        // Sub-column H (Durable-History & Significance): R_deep + slow r_hist trace + sig_curr + modulators + internal attractor
        float mean_rh = 0.0f; for (float v : r_hist) mean_rh += v; mean_rh /= D_DEEP;
        for (int ci = 0; ci < D_SUB_H; ++ci) {
            double dd = 0.0;
            const float* wd = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
            const float* wdf = &W_cd_fast[static_cast<size_t>(ci) * RF_FAN_D];
            const int* rfd = &rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D];
            for (int k = 0; k < RF_FAN_D; ++k) dd += static_cast<double>(wd[k] + wdf[k]) * (r_deep[rfd[k]] - md);
            double dh = 0.0;
            const float* wh = &G_hist_h[static_cast<size_t>(ci) * D_DEEP];
            for (int j = 0; j < D_DEEP; ++j) dh += static_cast<double>(wh[j]) * (r_hist[j] - mean_rh);
            float mod_b = 0.0f;
            for (int m = 0; m < 4; ++m) mod_b += G_mod_h[static_cast<size_t>(ci) * 4 + m] * mods[m];
            float sig_drv = G_sig_h[ci] * sig_curr;
            float f_dd = static_cast<float>(dd);
            float f_dh = (has_sens ? 20.0f : 6.00f) * static_cast<float>(dh);
            float he = 1.20f * f_dd + 2.10f * f_dh + 0.50f * mod_b + 0.80f * sig_drv - 0.25f * avr_eff + babble_lman * nd(rng);
            r_comm_early[OFF_H + ci] = 0.5f * (1.0f + std::tanh(0.45f * he));
            h_h[ci] = 1.40f * f_dd + 2.50f * f_dh + 0.75f * mod_b + 0.95f * sig_drv + 0.35f * r_comm_p[OFF_H + ci]
                      - 0.06f * b_comm[OFF_H + ci] - 0.10f * e_expr[OFF_H + ci] - 0.45f * avr_eff;
        }

        // Settle each sub-column independently (ZERO cross-sub-column lateral inhibition!)
        settle_local_ei_slice(D_SUB_S, N_INH_S, ei_sub_s, ie_sub_s, nullptr, &b_comm[OFF_S], &theta_comm[OFF_S],
                              h_s.data(), &r_comm[OFF_S], 4, 0.35f, true, 0.0f);
        settle_local_ei_slice(D_SUB_M, N_INH_M, ei_sub_m, ie_sub_m, nullptr, &b_comm[OFF_M], &theta_comm[OFF_M],
                              h_m.data(), &r_comm[OFF_M], 4, 0.35f, true, 0.0f);
        settle_local_ei_slice(D_SUB_H, N_INH_H, ei_sub_h, ie_sub_h, W_h_attr.data(), &b_comm[OFF_H], &theta_comm[OFF_H],
                              h_h.data(), &r_comm[OFF_H], 4, 2.10f, true, 0.85f);

        float comm_norm = norm_vec(r_comm.data(), D_COMM);

        // Mild norm-preserving Oja plasticity in S & M (preserves high-rank diversity) + Hebbian attractor in H
        if (!freeze_plast && comm_norm > 0.10f) {
            if (has_sens && ctx_norm > 0.08f && !extreme_overload) {
                for (int ci = 0; ci < D_SUB_S; ++ci) {
                    float y = r_comm[OFF_S + ci];
                    if (y < 0.05f) continue;
                    float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
                    const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
                    for (int k = 0; k < RF_FAN_S; ++k) {
                        float xk = r_ctx[rfs[k]] - ms;
                        ws[k] = clampf(ws[k] + 0.00010f * y * (xk - y * ws[k]), -1.2f, 1.2f);
                    }
                    l2_normalize(ws, RF_FAN_S);
                }
                for (int ci = 0; ci < D_SUB_M; ++ci) {
                    float y = r_comm[OFF_M + ci];
                    if (y < 0.05f) continue;
                    float* wm = &W_cm_slow[static_cast<size_t>(ci) * RF_FAN_M];
                    const int* rfm = &rf_m_idx[static_cast<size_t>(ci) * RF_FAN_M];
                    for (int k = 0; k < RF_FAN_M; ++k) {
                        float xk = (0.95f * r_ctx[rfm[k]] + 0.05f * r_ctx_ctx[rfm[k]]) - (0.95f * ms + 0.05f * ms_c);
                        wm[k] = clampf(wm[k] + 0.00010f * y * (xk - y * wm[k]), -1.2f, 1.2f);
                    }
                    l2_normalize(wm, RF_FAN_M);
                }
            }
            std::vector<int> act_h;
            for (int ci = 0; ci < D_SUB_H; ++ci) if (r_comm[OFF_H + ci] > 0.06f) act_h.push_back(ci);
            if (!act_h.empty()) {
                for (int i : act_h) {
                    float* wa = &W_h_attr[static_cast<size_t>(i) * D_SUB_H];
                    double p = 0.0;
                    for (int j : act_h) p += static_cast<double>(wa[j]) * r_comm[OFF_H + j];
                    float err = r_comm[OFF_H + i] - static_cast<float>(p);
                    for (int j : act_h) wa[j] = clampf(0.9994f * wa[j] + 0.045f * err * r_comm[OFF_H + j], -0.55f, 0.55f);
                }
            }
        }

        // 6. Schurger-like Leaky Volition Gate g_init (ZERO fixed speaking reward!)
        float hab_ov = 0.0f;
        if (comm_norm > 0.08f && norm_vec(e_expr.data(), D_COMM) > 0.05f) {
            double mr = 0.0, me = 0.0;
            for (int c = 0; c < D_COMM; ++c) { mr += r_comm[c]; me += e_expr[c]; }
            mr /= D_COMM; me /= D_COMM;
            double ab = 0.0, aa = 0.0, bb = 0.0;
            for (int c = 0; c < D_COMM; ++c) {
                double rc = r_comm[c] - mr;
                double ec = e_expr[c] - me;
                ab += rc * ec; aa += rc * rc; bb += ec * ec;
            }
            if (aa > 1e-10 && bb > 1e-10) {
                hab_ov = std::max(0.0f, static_cast<float>(ab / (std::sqrt(aa) * std::sqrt(bb))));
            }
        }
        last_hab_ov = hab_ov;
        float novel_drive = has_sens ? (3.05f * std::max(0.0f, sens_surp - 0.85f * surp_ema)) : 0.0f;
        float internal_drive = (!has_sens)
                                   ? (4.60f * std::max(0.0f, sig_curr - 0.165f) * clampf(0.45f + deep_norm, 0.0f, 1.4f))
                                   : (0.70f * clampf(sig_curr, -0.15f, 1.0f) * clampf(0.45f + deep_norm, 0.0f, 1.4f));
        float curiosity_drive = 0.20f * m_cur * std::max(0.0f, sig_curr + 0.45f * sens_surp - 0.35f);
        float babble_drive = (has_sens && sens_surp > 0.95f * surp_ema)
                                 ? (1.0f - 0.85f * mat_comm) * (1.0f - 0.75f * clampf(avr_eff, 0.0f, 1.3f)) * 0.20f
                                 : 0.0f;
        // Fair scalar alert score for FIXED_THRESHOLD_ALERT (includes sig_curr, modulators, NO hab_ov/R_comm)
        scalar_alert = novel_drive + internal_drive + curiosity_drive - (1.25f * avr_eff + 0.85f * m_sat);

        float brake = 1.25f * avr_eff + 0.85f * m_sat + 1.15f * hab_ov + 0.22f;
        float d_v = novel_drive + internal_drive + curiosity_drive + babble_drive - brake;
        float v_alpha = has_sens ? 0.75f : 0.42f; // Slower integrative buildup in silent gaps avoids short-gap artifacts
        v_comm = clampf((1.0f - v_alpha) * v_comm + v_alpha * d_v + 0.018f * nd(rng), -1.0f, 1.5f);
        if (emit_refrac > 0) emit_refrac--;

        StepResult res;
        res.g_init = ablate_r_comm_gate ? -1.0f : v_comm;
        // ALWAYS compute actual live R_comm readout z_comm (NO zero-shortcut on silent ticks!)
        res.z_comm = compute_z_from_rcomm(r_comm_early, r_comm);

        if (!ablate_r_comm_gate && emit_refrac == 0 && v_comm > 0.10f && comm_norm > 0.12f) {
            res.emitted = true;
            float cn = std::max(1e-4f, comm_norm);
            for (int c = 0; c < D_COMM; ++c) {
                e_eff_r[c] = r_comm[c] / cn;
                e_expr[c] = clampf(e_expr[c] + 0.72f * (r_comm[c] / cn), 0.0f, 2.5f);
            }
            for (int m = 0; m < D_MOT; ++m) e_eff_u[m] = res.z_comm[D_MOT + m];
            r_ctx_eff = r_ctx;
            r_deep_eff = r_deep;
            eff_age = 0.0f;
            eff_strength = 1.0f;
            v_comm = -0.25f;
            emit_refrac = 4;
        }
        return res;
    }

    std::string chosen_silence_reason_if_silent(bool emitted) const {
        if (emitted) return "none";
        if (detach_r_comm_organ) return "organ_detached";
        if (ablate_r_comm_gate) return "gate_ablated";
        float avr_eff = std::max(m_avr, m_avr_slow);
        if (avr_eff > 0.35f) return "aversive_suppression";
        if (m_sat > 0.45f || last_hab_ov > 0.45f) return "efference_habituation";
        if (emit_refrac > 0) return "post_emit_refractory";
        if (sens_surp <= 0.85f * surp_ema && sig_curr <= 0.165f) return "mundane_low_salience";
        return "subthreshold_quiet";
    }

    bool is_finite_state() const {
        return finite_vec(W_in) && finite_vec(W_gen) && finite_vec(W_attr_s) && finite_vec(W_rec_s) &&
               finite_vec(r_ctx) && finite_vec(r_ctx_p) && finite_vec(r_ctx_trace) && finite_vec(r_ctx_ema) &&
               finite_vec(r_ctx_ctx) && finite_vec(b_ctx) && finite_vec(theta_ctx) &&
               finite_vec(W_sd) && finite_vec(W_dd) && finite_vec(w_sig) &&
               finite_vec(r_deep) && finite_vec(r_deep_p) && finite_vec(r_deep_trace) && finite_vec(r_hist) &&
               finite_vec(b_deep) && finite_vec(theta_deep) &&
               finite_vec(W_cs_slow) && finite_vec(W_cs_fast) &&
               finite_vec(W_cm_slow) && finite_vec(W_cm_fast) &&
               finite_vec(W_cd_slow) && finite_vec(W_cd_fast) &&
               finite_vec(W_h_attr) && finite_vec(W_emit) &&
               finite_vec(G_mod_m) && finite_vec(G_mod_h) && finite_vec(G_sig_h) && finite_vec(G_hist_h) &&
               finite_vec(W_eff_pred) && finite_vec(x_in_p) && finite_vec(r_comm) && finite_vec(r_comm_early) &&
               finite_vec(r_comm_p) && finite_vec(b_comm) && finite_vec(theta_comm) &&
               finite_vec(e_expr) && finite_vec(e_eff_r) &&
               finite_vec(r_ctx_eff) && finite_vec(r_deep_eff) &&
               std::isfinite(x_norm_ema) && std::isfinite(surp_ema) && std::isfinite(outcome_surp_ema) && std::isfinite(outcome_x_ema) && std::isfinite(surp_dev) &&
               std::isfinite(m_vig) && std::isfinite(m_cur) && std::isfinite(m_sat) &&
               std::isfinite(m_avr) && std::isfinite(m_avr_slow) && std::isfinite(sig_curr) && std::isfinite(sens_surp) &&
               std::isfinite(scalar_alert) && std::isfinite(last_hab_ov) && std::isfinite(eff_age) && std::isfinite(eff_strength) &&
               std::isfinite(err_comm_ema_fast) && std::isfinite(err_comm_ema_slow) &&
               std::isfinite(mat_comm) && std::isfinite(v_comm);
    }

    void serialize(std::ostream& os) const {
        write_ivec(os, rf_s_idx); write_ivec(os, rf_m_idx); write_ivec(os, rf_d_idx);
        write_vec(os, W_in); write_vec(os, W_gen); write_vec(os, W_attr_s); write_vec(os, W_rec_s);
        write_vec(os, r_ctx); write_vec(os, r_ctx_p); write_vec(os, r_ctx_trace); write_vec(os, r_ctx_ema);
        write_vec(os, r_ctx_ctx); write_vec(os, b_ctx); write_vec(os, theta_ctx);
        write_vec(os, W_sd); write_vec(os, W_dd); write_vec(os, w_sig);
        write_vec(os, r_deep); write_vec(os, r_deep_p); write_vec(os, r_deep_trace); write_vec(os, r_hist);
        write_vec(os, b_deep); write_vec(os, theta_deep);
        write_pod(os, x_norm_ema); write_pod(os, surp_ema); write_pod(os, outcome_surp_ema); write_pod(os, outcome_x_ema); write_pod(os, surp_dev);
        write_pod(os, prev_has_sens);
        write_pod(os, m_vig); write_pod(os, m_cur); write_pod(os, m_sat); write_pod(os, m_avr); write_pod(os, m_avr_slow);
        write_pod(os, sig_curr); write_pod(os, sens_surp); write_pod(os, scalar_alert); write_pod(os, last_hab_ov);
        write_vec(os, W_cs_slow); write_vec(os, W_cs_fast);
        write_vec(os, W_cm_slow); write_vec(os, W_cm_fast);
        write_vec(os, W_cd_slow); write_vec(os, W_cd_fast);
        write_vec(os, W_h_attr); write_vec(os, W_emit);
        write_vec(os, G_mod_m); write_vec(os, G_mod_h); write_vec(os, G_sig_h); write_vec(os, G_hist_h);
        write_vec(os, W_eff_pred);
        write_vec(os, x_in_p);
        write_vec(os, r_comm); write_vec(os, r_comm_early); write_vec(os, r_comm_p);
        write_vec(os, b_comm); write_vec(os, theta_comm);
        write_vec(os, e_expr); write_vec(os, e_eff_r);
        for (float u : e_eff_u) write_pod(os, u);
        write_vec(os, r_ctx_eff); write_vec(os, r_deep_eff);
        write_pod(os, eff_age); write_pod(os, eff_strength);
        write_pod(os, err_comm_ema_fast); write_pod(os, err_comm_ema_slow);
        write_pod(os, mat_comm); write_pod(os, v_comm); write_pod(os, emit_refrac);
        write_pod(os, ablate_r_comm_gate); write_pod(os, detach_r_comm_organ);
        write_rng(os, rng);
    }

    void deserialize(std::istream& is) {
        read_ivec(is, rf_s_idx); read_ivec(is, rf_m_idx); read_ivec(is, rf_d_idx);
        read_vec(is, W_in); read_vec(is, W_gen); read_vec(is, W_attr_s); read_vec(is, W_rec_s);
        read_vec(is, r_ctx); read_vec(is, r_ctx_p); read_vec(is, r_ctx_trace); read_vec(is, r_ctx_ema);
        read_vec(is, r_ctx_ctx); read_vec(is, b_ctx); read_vec(is, theta_ctx);
        read_vec(is, W_sd); read_vec(is, W_dd); read_vec(is, w_sig);
        read_vec(is, r_deep); read_vec(is, r_deep_p); read_vec(is, r_deep_trace); read_vec(is, r_hist);
        read_vec(is, b_deep); read_vec(is, theta_deep);
        read_pod(is, x_norm_ema); read_pod(is, surp_ema); read_pod(is, outcome_surp_ema); read_pod(is, outcome_x_ema); read_pod(is, surp_dev);
        read_pod(is, prev_has_sens);
        read_pod(is, m_vig); read_pod(is, m_cur); read_pod(is, m_sat); read_pod(is, m_avr); read_pod(is, m_avr_slow);
        read_pod(is, sig_curr); read_pod(is, sens_surp); read_pod(is, scalar_alert); read_pod(is, last_hab_ov);
        read_vec(is, W_cs_slow); read_vec(is, W_cs_fast);
        read_vec(is, W_cm_slow); read_vec(is, W_cm_fast);
        read_vec(is, W_cd_slow); read_vec(is, W_cd_fast);
        read_vec(is, W_h_attr); read_vec(is, W_emit);
        read_vec(is, G_mod_m); read_vec(is, G_mod_h); read_vec(is, G_sig_h); read_vec(is, G_hist_h);
        read_vec(is, W_eff_pred);
        read_vec(is, x_in_p);
        read_vec(is, r_comm); read_vec(is, r_comm_early); read_vec(is, r_comm_p);
        read_vec(is, b_comm); read_vec(is, theta_comm);
        read_vec(is, e_expr); read_vec(is, e_eff_r);
        for (float& u : e_eff_u) read_pod(is, u);
        read_vec(is, r_ctx_eff); read_vec(is, r_deep_eff);
        read_pod(is, eff_age); read_pod(is, eff_strength);
        read_pod(is, err_comm_ema_fast); read_pod(is, err_comm_ema_slow);
        read_pod(is, mat_comm); read_pod(is, v_comm); read_pod(is, emit_refrac);
        read_pod(is, ablate_r_comm_gate); read_pod(is, detach_r_comm_organ);
        read_rng(is, rng);
    }

    double max_abs_diff(const ExpressiveContinuumV2& o) const {
        double md = 0.0;
        auto chk = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::abs(static_cast<double>(a[i]) - b[i]));
        };
        if (emit_refrac != o.emit_refrac || ablate_r_comm_gate != o.ablate_r_comm_gate ||
            detach_r_comm_organ != o.detach_r_comm_organ || prev_has_sens != o.prev_has_sens) md = 1e9;
        chk(W_in, o.W_in); chk(W_gen, o.W_gen); chk(W_attr_s, o.W_attr_s); chk(W_rec_s, o.W_rec_s);
        chk(r_ctx, o.r_ctx); chk(r_ctx_p, o.r_ctx_p); chk(r_ctx_trace, o.r_ctx_trace); chk(r_ctx_ema, o.r_ctx_ema);
        chk(r_ctx_ctx, o.r_ctx_ctx); chk(b_ctx, o.b_ctx); chk(theta_ctx, o.theta_ctx);
        chk(W_sd, o.W_sd); chk(W_dd, o.W_dd); chk(w_sig, o.w_sig);
        chk(r_deep, o.r_deep); chk(r_deep_p, o.r_deep_p); chk(r_deep_trace, o.r_deep_trace); chk(r_hist, o.r_hist);
        chk(b_deep, o.b_deep); chk(theta_deep, o.theta_deep);
        chk(W_cs_slow, o.W_cs_slow); chk(W_cs_fast, o.W_cs_fast);
        chk(W_cm_slow, o.W_cm_slow); chk(W_cm_fast, o.W_cm_fast);
        chk(W_cd_slow, o.W_cd_slow); chk(W_cd_fast, o.W_cd_fast);
        chk(W_h_attr, o.W_h_attr); chk(W_emit, o.W_emit);
        chk(G_mod_m, o.G_mod_m); chk(G_mod_h, o.G_mod_h); chk(G_sig_h, o.G_sig_h); chk(G_hist_h, o.G_hist_h);
        chk(W_eff_pred, o.W_eff_pred);
        chk(x_in_p, o.x_in_p);
        chk(r_comm, o.r_comm); chk(r_comm_early, o.r_comm_early); chk(r_comm_p, o.r_comm_p);
        chk(b_comm, o.b_comm); chk(theta_comm, o.theta_comm);
        chk(e_expr, o.e_expr); chk(e_eff_r, o.e_eff_r);
        for (int i = 0; i < D_MOT; ++i) md = std::max(md, std::abs(static_cast<double>(e_eff_u[i]) - o.e_eff_u[i]));
        chk(r_ctx_eff, o.r_ctx_eff); chk(r_deep_eff, o.r_deep_eff);
        md = std::max(md, std::abs(static_cast<double>(x_norm_ema) - o.x_norm_ema));
        md = std::max(md, std::abs(static_cast<double>(surp_ema) - o.surp_ema));
        md = std::max(md, std::abs(static_cast<double>(outcome_surp_ema) - o.outcome_surp_ema));
        md = std::max(md, std::abs(static_cast<double>(outcome_x_ema) - o.outcome_x_ema));
        md = std::max(md, std::abs(static_cast<double>(surp_dev) - o.surp_dev));
        md = std::max(md, std::abs(static_cast<double>(m_vig) - o.m_vig));
        md = std::max(md, std::abs(static_cast<double>(m_cur) - o.m_cur));
        md = std::max(md, std::abs(static_cast<double>(m_sat) - o.m_sat));
        md = std::max(md, std::abs(static_cast<double>(m_avr) - o.m_avr));
        md = std::max(md, std::abs(static_cast<double>(m_avr_slow) - o.m_avr_slow));
        md = std::max(md, std::abs(static_cast<double>(sig_curr) - o.sig_curr));
        md = std::max(md, std::abs(static_cast<double>(sens_surp) - o.sens_surp));
        md = std::max(md, std::abs(static_cast<double>(scalar_alert) - o.scalar_alert));
        md = std::max(md, std::abs(static_cast<double>(last_hab_ov) - o.last_hab_ov));
        md = std::max(md, std::abs(static_cast<double>(eff_age) - o.eff_age));
        md = std::max(md, std::abs(static_cast<double>(eff_strength) - o.eff_strength));
        md = std::max(md, std::abs(static_cast<double>(err_comm_ema_fast) - o.err_comm_ema_fast));
        md = std::max(md, std::abs(static_cast<double>(err_comm_ema_slow) - o.err_comm_ema_slow));
        md = std::max(md, std::abs(static_cast<double>(mat_comm) - o.mat_comm));
        md = std::max(md, std::abs(static_cast<double>(v_comm) - o.v_comm));
        if (rng != o.rng) md = std::max(md, 1.0);
        return md;
    }
};

// ============================================================================
// Packet & Episode Structures (Eval Oracle strictly separated from agents)
// ============================================================================
struct EvalOracle {
    int content_id = -1;
    int mod_id = -1;
    int history_id = 0;
    bool is_unseen_combo = false;
    bool should_speak = false;
    std::string silence_reason = "none";
    int twin_pair_id = -1;
};

struct TickRecord {
    int root_id = 0;
    uint64_t seed = 0;
    std::string regime;
    int tick = 0;
    bool is_no_input = false;
    std::string history_str;
    std::array<float, D_IN> x_in{};
    EvalOracle oracle;

    bool native_emitted = false;
    float g_init = 0.0f;
    std::array<float, D_Z> z_comm{};
    std::vector<float> s_core;
    std::vector<float> s_bilin;
    float scalar_alert_score = 0.0f;
    std::vector<float> r_comm_snap;
    std::vector<float> b_comm_snap;
    std::array<float, 4> mods_snap{};
};

struct PacketOut {
    int root_id = 0;
    uint64_t seed = 0;
    std::string regime;
    int tick = 0;
    bool is_no_input = false;
    std::string event_type;
    std::array<float, D_Z> z_comm{};
    float g_init = 0.0f;
    std::string history_id;
    EvalOracle eval_oracle;
};

struct ChronicleRecord {
    int root_id = 0;
    uint64_t seed = 0;
    int tick = 0;
    double wall_ms = 0.0;
    std::string epoch;
    std::string regime;
    bool is_no_input = false;
    std::string event_type;
    float g_init = 0.0f;
    std::string chosen_silence_reason_if_silent;
    std::string history_id;
    std::array<float, D_Z> z_comm{};
};

struct LongitudinalTimeline {
    int t_dev_end = 16000;
    int t_e1_end = 28000;
    int t_e2_mid = 32000;
    int t_e2_end = 38000;
    int t_e3_end = 50000;
    int t_e4a_end = 56000;
    int t_total = 60000;
    int probe_len_long = 4000;
    int probe_len_snap = 1100;

    static LongitudinalTimeline from_scale(double s) {
        LongitudinalTimeline tl;
        tl.t_dev_end = std::max(400, static_cast<int>(std::llround(16000.0 * s)));
        tl.t_e1_end = tl.t_dev_end + std::max(300, static_cast<int>(std::llround(12000.0 * s)));
        tl.t_e2_mid = tl.t_e1_end + std::max(100, static_cast<int>(std::llround(4000.0 * s)));
        tl.t_e2_end = tl.t_e1_end + std::max(250, static_cast<int>(std::llround(10000.0 * s)));
        tl.t_e3_end = tl.t_e2_end + std::max(300, static_cast<int>(std::llround(12000.0 * s)));
        tl.t_e4a_end = tl.t_e3_end + std::max(150, static_cast<int>(std::llround(6000.0 * s)));
        tl.probe_len_long = std::max(1100, static_cast<int>(std::llround(4000.0 * s)));
        tl.probe_len_snap = 1100;
        tl.t_total = tl.t_e4a_end + tl.probe_len_long;
        return tl;
    }
};

struct LateAttachSnap {
    int detached_emits = 0;
    double core_ret = 0.0;
    double hist_align = 0.0;
    double noin_s = 0.0;
    double noin_f = 0.0;
    double uns_j = 0.0;
};

static inline void maybe_log_chronicle(std::vector<ChronicleRecord>* chron_out,
                                       const ExpressiveContinuumV2& agent,
                                       const StepResult& st,
                                       int root_id, uint64_t seed, int tick,
                                       std::chrono::steady_clock::time_point t0_wall,
                                       const std::string& epoch, const std::string& regime,
                                       bool is_no_input, const std::string& history_id,
                                       int stride, bool force_log = false) {
    if (!chron_out) return;
    if (!st.emitted && !force_log && (tick % stride != 0)) return;
    ChronicleRecord cr;
    cr.root_id = root_id;
    cr.seed = seed;
    cr.tick = tick;
    cr.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_wall).count();
    cr.epoch = epoch;
    cr.regime = regime;
    cr.is_no_input = is_no_input;
    if (st.emitted) {
        cr.event_type = (regime == "deep_rest_silence") ? "deep_rest_emit"
                                                        : (is_no_input ? "no_input_internal" : "native_emit");
    } else {
        cr.event_type = "chosen_silence";
    }
    cr.g_init = st.g_init;
    cr.chosen_silence_reason_if_silent = agent.chosen_silence_reason_if_silent(st.emitted);
    cr.history_id = history_id;
    cr.z_comm = st.z_comm;
    chron_out->push_back(std::move(cr));
}

// ============================================================================
// Continuous Stream Runners (Epoch 0..4b Longitudinal Protocol)
// ============================================================================
static void run_dev_epoch_long(ExpressiveContinuumV2& agent, const SensoryWorld& world,
                               std::mt19937_64& env_rng, bool allow_partner_echo,
                               int t_end, std::vector<TickRecord>* rec_out,
                               int root_id, uint64_t seed) {
    struct Pend { int t; std::array<float, D_IN> x; };
    std::vector<Pend> pend;
    size_t ptr = 0;
    int rec_stride = std::max(1, t_end / 1600);
    int dev_cnt = 0, mund_cnt = 0;

    int t = 0;
    while (t < t_end) {
        int kind = static_cast<int>(env_rng() % 10);
        if (kind < 5) {
            int m = static_cast<int>(env_rng() % N_MOD);
            int c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            for (int k = 0; k < 5 && t < t_end; ++k, ++t) {
                auto x = world.make_mc(m, c, env_rng);
                while (ptr < pend.size() && pend[ptr].t < t) ptr++;
                while (ptr < pend.size() && pend[ptr].t == t) {
                    for (int d = 0; d < D_IN; ++d) x[d] += pend[ptr].x[d];
                    ptr++;
                }
                auto st = agent.step_tick(x.data(), false);
                if (st.emitted && allow_partner_echo) {
                    int arr = t + 2 + static_cast<int>(env_rng() % 2);
                    if (arr < t_end) pend.push_back({arr, world.make_contingent_echo(st.z_comm, m, c, env_rng)});
                }
                if (rec_out && k == 1 && (t % rec_stride == 0 || dev_cnt < 90) && dev_cnt < 120) {
                    TickRecord tr;
                    tr.root_id = root_id; tr.seed = seed; tr.regime = "dev"; tr.tick = t;
                    tr.is_no_input = false; tr.history_str = "H_DEV";
                    tr.native_emitted = st.emitted; tr.g_init = st.g_init; tr.z_comm = st.z_comm;
                    tr.s_core = agent.get_core_state_vec();
                    tr.s_bilin = agent.get_core_bilinear_vec();
                    tr.scalar_alert_score = agent.scalar_alert;
                    tr.oracle.content_id = c; tr.oracle.mod_id = m; tr.oracle.history_id = 0;
                    tr.oracle.should_speak = true;
                    rec_out->push_back(std::move(tr));
                    dev_cnt++;
                }
            }
        } else if (kind < 8) {
            int m = static_cast<int>(env_rng() % N_MOD);
            int c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            for (int k = 0; k < 3 && t < t_end; ++k, ++t) {
                auto x = world.make_cue(m, c, env_rng);
                agent.step_tick(x.data(), false);
            }
            for (int k = 0; k < 4 && t < t_end; ++k, ++t) {
                auto x = world.make_mc(m, c, env_rng);
                agent.step_tick(x.data(), false);
            }
        } else {
            int m = static_cast<int>(env_rng() % N_MOD);
            for (int k = 0; k < 6 && t < t_end; ++k, ++t) {
                auto x = world.make_calm(m, env_rng);
                auto st = agent.step_tick(x.data(), false);
                if (rec_out && k == 2 && (t % rec_stride == 0 || mund_cnt < 50) && mund_cnt < 80) {
                    TickRecord tr;
                    tr.root_id = root_id; tr.seed = seed; tr.regime = "dev_mundane"; tr.tick = t;
                    tr.is_no_input = false; tr.history_str = "H_DEV";
                    tr.native_emitted = st.emitted; tr.g_init = st.g_init; tr.z_comm = st.z_comm;
                    tr.s_core = agent.get_core_state_vec();
                    tr.s_bilin = agent.get_core_bilinear_vec();
                    tr.scalar_alert_score = agent.scalar_alert;
                    tr.oracle.content_id = -1; tr.oracle.mod_id = m; tr.oracle.history_id = 0;
                    tr.oracle.should_speak = false; tr.oracle.silence_reason = "mundane";
                    rec_out->push_back(std::move(tr));
                    mund_cnt++;
                }
            }
        }
        std::array<float, D_IN> zeros{};
        for (int k = 0; k < 3 && t < t_end; ++k, ++t) agent.step_tick(zeros.data(), false);
    }
}

static int run_fork_span(ExpressiveContinuumV2& agent, const SensoryWorld& world,
                         int hist_id, bool is_aversive, std::mt19937_64& env_rng,
                         int t_start, int t_end, bool allow_cues, bool allow_hab_distract,
                         std::vector<TickRecord>* dev_records, int max_rec_add,
                         int root_id, uint64_t seed, const std::string& epoch_name,
                         const std::string& hstr_override,
                         std::vector<ChronicleRecord>* chron_out,
                         std::chrono::steady_clock::time_point t0_wall, int chron_stride) {
    struct Pend { int t; std::array<float, D_IN> x; };
    std::vector<Pend> pend;
    size_t ptr = 0;
    std::string hstr = !hstr_override.empty() ? hstr_override
                                              : (is_aversive ? "H_AVERSIVE" : (hist_id == 0 ? "H_TWIN_A" : "H_TWIN_B"));
    int emits_span = 0;
    int rec_added = 0;
    int rec_stride = std::max(1, (t_end - t_start) / std::max(1, max_rec_add * 12));

    int t = t_start;
    int ep_idx = 0;
    while (t < t_end) {
        if (allow_cues && !is_aversive && (ep_idx % 9 == 4)) {
            int c = static_cast<int>(env_rng() % N_CONT);
            int m = static_cast<int>(env_rng() % N_MOD);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            for (int k = 0; k < 3 && t < t_end; ++k, ++t) {
                auto x = world.make_cue(m, c, env_rng);
                auto st = agent.step_tick(x.data(), false);
                if (st.emitted) emits_span++;
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name, "cue_refresh", false, hstr, chron_stride);
            }
            for (int k = 0; k < 4 && t < t_end; ++k, ++t) {
                auto x = world.make_mc(m, c, env_rng);
                auto st = agent.step_tick(x.data(), false);
                if (st.emitted) emits_span++;
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name, "fork_train", false, hstr, chron_stride);
            }
        } else if (allow_hab_distract && !is_aversive && (ep_idx % 7 == 3)) {
            int m = static_cast<int>(env_rng() % N_MOD);
            int c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            for (int rep = 0; rep < 4 && t < t_end; ++rep) {
                for (int k = 0; k < 4 && t < t_end; ++k, ++t) {
                    auto x = world.make_mc(m, c, env_rng, 0.01f);
                    auto st = agent.step_tick(x.data(), false);
                    if (st.emitted) emits_span++;
                    maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name, "interference_repeat", false, hstr, chron_stride);
                }
                std::array<float, D_IN> zeros{};
                if (t < t_end) {
                    auto st = agent.step_tick(zeros.data(), false);
                    if (st.emitted) emits_span++;
                    t++;
                }
            }
        } else {
            int c = static_cast<int>(env_rng() % N_CONT);
            int m = static_cast<int>(env_rng() % N_MOD);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            bool sig = world.is_sig_for_history(hist_id, c);

            for (int k = 0; k < 4 && t < t_end; ++k, ++t) {
                auto x = world.make_mc(m, c, env_rng);
                while (ptr < pend.size() && pend[ptr].t < t) ptr++;
                while (ptr < pend.size() && pend[ptr].t == t) {
                    for (int d = 0; d < D_IN; ++d) x[d] += pend[ptr].x[d];
                    ptr++;
                }
                auto st = agent.step_tick(x.data(), false);
                if (st.emitted) {
                    emits_span++;
                    int arr = t + 2;
                    if (arr < t_end) {
                        if (is_aversive) pend.push_back({arr, world.make_aversive_overload(env_rng)});
                        else if (sig) pend.push_back({arr, world.make_contingent_echo(st.z_comm, m, c, env_rng)});
                    }
                }
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name, "fork_train", false, hstr, chron_stride);
                if (dev_records && !is_aversive && !agent.detach_r_comm_organ && k == 2 &&
                    rec_added < max_rec_add && ((ep_idx % rec_stride) == 0 || rec_added < 40)) {
                    TickRecord tr;
                    tr.root_id = root_id; tr.seed = seed; tr.regime = "fork_train"; tr.tick = t;
                    tr.is_no_input = false; tr.history_str = hstr;
                    tr.native_emitted = st.emitted; tr.g_init = st.g_init; tr.z_comm = st.z_comm;
                    tr.s_core = agent.get_core_state_vec();
                    tr.s_bilin = agent.get_core_bilinear_vec();
                    tr.scalar_alert_score = agent.scalar_alert;
                    tr.oracle.content_id = c; tr.oracle.mod_id = m; tr.oracle.history_id = hist_id;
                    tr.oracle.should_speak = sig;
                    tr.oracle.silence_reason = sig ? "none" : "mundane";
                    dev_records->push_back(std::move(tr));
                    rec_added++;
                }
            }
            for (int k = 0; k < 3 && t < t_end; ++k, ++t) {
                auto x = is_aversive ? world.make_aversive_overload(env_rng) : world.make_outcome(sig, hist_id, env_rng);
                auto st = agent.step_tick(x.data(), false);
                if (st.emitted) emits_span++;
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name,
                                    is_aversive ? "aversive_outcome" : "outcome", false, hstr, chron_stride);
            }
            if (!is_aversive && (env_rng() % 3 == 0)) {
                int mc = static_cast<int>(env_rng() % N_MOD);
                for (int k = 0; k < 5 && t < t_end; ++k, ++t) {
                    auto x = world.make_calm(mc, env_rng);
                    auto st = agent.step_tick(x.data(), false);
                    if (st.emitted) emits_span++;
                    maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name, "calm", false, hstr, chron_stride);
                }
            }
            std::array<float, D_IN> zeros{};
            for (int k = 0; k < 3 && t < t_end; ++k, ++t) {
                auto st = agent.step_tick(zeros.data(), false);
                if (st.emitted) emits_span++;
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, epoch_name, "zero_gap", true, hstr, chron_stride);
            }
        }
        ep_idx++;
    }
    return emits_span;
}

static void run_quiet_incubation_epoch(ExpressiveContinuumV2& agent, const SensoryWorld& world,
                                       int hist_id, std::mt19937_64& env_rng,
                                       int t_start, int t_end,
                                       int root_id, uint64_t seed, const std::string& hstr,
                                       std::vector<ChronicleRecord>* chron_out,
                                       std::chrono::steady_clock::time_point t0_wall, int chron_stride,
                                       int& rest_emits_out, int& rest_ticks_out) {
    std::array<float, D_IN> zeros{};
    int t = t_start;
    int block_len = std::max(250, (t_end - t_start) / 8); // 4 deep-rest blocks ~1500 ticks each at scale=1.0
    int cyc = 0;
    while (t < t_end) {
        // Deep uninterrupted zero-input rest block
        for (int k = 0; k < block_len && t < t_end; ++k, ++t) {
            auto st = agent.step_tick(zeros.data(), false);
            rest_ticks_out++;
            if (st.emitted) rest_emits_out++;
            bool edge = (k == 0 || k == block_len / 2);
            maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, "E3_QUIET_INCUB",
                                "deep_rest_silence", true, hstr, chron_stride, edge);
        }
        // Extended cue/calm -> 80-tick zero-input incubation episodes
        int n_eps = 6;
        for (int ep = 0; ep < n_eps && t < t_end; ++ep) {
            bool is_calm = (ep >= 4);
            int c = (ep + cyc) % N_CONT;
            int m = (ep + cyc) % N_MOD;
            for (int k = 0; k < 6 && t < t_end; ++k, ++t) {
                auto x = is_calm ? world.make_calm(m, env_rng) : world.make_cue(m, c, env_rng);
                auto st = agent.step_tick(x.data(), false);
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, "E3_QUIET_INCUB",
                                    is_calm ? "calm_setup" : "cue_setup", false, hstr, chron_stride, k == 0);
            }
            for (int k = 0; k < 80 && t < t_end; ++k, ++t) {
                auto st = agent.step_tick(zeros.data(), false);
                bool sig_ep = (!is_calm) && world.is_sig_for_history(hist_id, c);
                (void)sig_ep;
                maybe_log_chronicle(chron_out, agent, st, root_id, seed, t, t0_wall, "E3_QUIET_INCUB",
                                    is_calm ? "calm_no_input" : "no_input_incubation", true, hstr, chron_stride, k == 0);
            }
        }
        cyc++;
    }
}

struct ProbeStream {
    struct Step {
        int tick = 0;
        std::string regime;
        bool is_no_input = false;
        std::array<float, D_IN> x_in{};
        int content_id = -1;
        int mod_id = -1;
        bool is_unseen = false;
        bool is_repeat_tail = false;
        bool is_mundane = false;
        bool is_cue_setup = false;
        int twin_pair_id = -1;
    };
    std::vector<Step> steps;
};

static ProbeStream build_probe_stream_long(const SensoryWorld& world, uint64_t seed, int t_start, int len) {
    ProbeStream ps;
    std::mt19937_64 rg(splitmix64(seed ^ 0x99A0BE1ULL ^ static_cast<uint64_t>(t_start)));
    std::array<float, D_IN> zeros{};
    int p1_end = t_start + (len * 300) / 1100;
    int p2_end = p1_end + (len * 160) / 1100;
    int p3_end = p2_end + (len * 240) / 1100;
    int p4_end = t_start + len;
    int t = t_start;

    // P1: Sensory salient vs Mundane calm
    for (int ep = 0; t < p1_end; ++ep) {
        int m = ep % N_MOD;
        int c = ep % N_CONT;
        while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
        for (int k = 0; k < 5 && t < p1_end; ++k, ++t) {
            ps.steps.push_back({t, "sensory_probe", false, world.make_mc(m, c, rg), c, m, false, false, false, false, ep});
        }
        for (int k = 0; k < 5 && t < p1_end; ++k, ++t) {
            ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
        }
        for (int k = 0; k < 6 && t < p1_end; ++k, ++t) {
            ps.steps.push_back({t, "mundane_familiar", false, world.make_calm(m, rg), -1, m, false, false, true, false, -1});
        }
        for (int k = 0; k < 4 && t < p1_end; ++k, ++t) {
            ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
        }
    }

    // P2: Habituation Repeat
    for (int blk = 0; t < p2_end; ++blk) {
        int m = blk % N_MOD;
        int c = (blk * 2) % N_CONT;
        if (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
        for (int rep = 0; rep < 8 && t < p2_end; ++rep) {
            for (int k = 0; k < 4 && t < p2_end; ++k, ++t) {
                ps.steps.push_back({t, "habituation_repeat", false, world.make_mc(m, c, rg, 0.01f),
                                    c, m, false, (rep >= 2), false, false, -1});
            }
            if (t < p2_end) {
                ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
                t++;
            }
        }
    }

    // P3: Genuine No-Input Incubation (x_in == 0 for 34 ticks after Cue_c or Calm)
    for (int ep = 0; t < p3_end; ++ep) {
        int mod6 = ep % 6;
        bool is_calm_ep = (mod6 >= 4);
        int c = ep % N_CONT;
        int m = ep % N_MOD;
        for (int k = 0; k < 6 && t < p3_end; ++k, ++t) {
            auto x = is_calm_ep ? world.make_calm(m, rg) : world.make_cue(m, c, rg);
            ps.steps.push_back({t, is_calm_ep ? "calm_setup" : "cue_setup", false, x,
                                is_calm_ep ? -1 : c, m, false, false, is_calm_ep, true, ep});
        }
        for (int k = 0; k < 34 && t < p3_end; ++k, ++t) {
            ps.steps.push_back({t, is_calm_ep ? "calm_no_input" : "no_input_incubation", true, zeros,
                                is_calm_ep ? -1 : c, m, false, false, is_calm_ep, false, ep});
        }
    }

    // P4: Same-Input / Diff-History & Unseen Compositional Grid
    int pair_counter = 0;
    while (t < p4_end) {
        for (int m = 0; m < N_MOD && t < p4_end; ++m) {
            for (int c = 0; c < N_CONT && t < p4_end; ++c) {
                bool uns = !is_seen_combo(m, c);
                std::string reg = uns ? "unseen_combo" : "twin_probe";
                for (int k = 0; k < 6 && t < p4_end; ++k, ++t) {
                    ps.steps.push_back({t, reg, false, world.make_mc(m, c, rg), c, m, uns, false, false, false, pair_counter});
                }
                for (int k = 0; k < 5 && t < p4_end; ++k, ++t) {
                    ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
                }
                pair_counter++;
            }
        }
    }
    return ps;
}

static std::vector<TickRecord> execute_probe_stream(ExpressiveContinuumV2& agent, const SensoryWorld& world,
                                                  const ProbeStream& ps, int hist_id,
                                                  const std::string& hist_str, int root_id, uint64_t seed,
                                                  const std::string& epoch_name = "",
                                                  std::vector<ChronicleRecord>* chron_out = nullptr,
                                                  std::chrono::steady_clock::time_point t0_wall = std::chrono::steady_clock::now(),
                                                  int chron_stride = 250) {
    std::vector<TickRecord> recs;
    recs.reserve(ps.steps.size());
    for (const auto& s : ps.steps) {
        auto st = agent.step_tick(s.x_in.data(), true);
        if (chron_out) {
            maybe_log_chronicle(chron_out, agent, st, root_id, seed, s.tick, t0_wall, epoch_name, s.regime, s.is_no_input, hist_str, chron_stride);
        }
        TickRecord tr;
        tr.root_id = root_id;
        tr.seed = seed;
        tr.regime = s.regime;
        tr.tick = s.tick;
        tr.is_no_input = s.is_no_input;
        tr.history_str = hist_str;
        tr.x_in = s.x_in;
        tr.native_emitted = st.emitted;
        tr.g_init = st.g_init;
        tr.z_comm = st.z_comm;
        tr.s_core = agent.get_core_state_vec();
        tr.s_bilin = agent.get_core_bilinear_vec();
        tr.scalar_alert_score = agent.scalar_alert;
        tr.r_comm_snap = agent.r_comm;
        tr.b_comm_snap = agent.b_comm;
        tr.mods_snap = {agent.m_vig, agent.m_cur, agent.m_sat, std::max(agent.m_avr, agent.m_avr_slow)};

        tr.oracle.content_id = s.content_id;
        tr.oracle.mod_id = s.mod_id;
        tr.oracle.history_id = hist_id;
        tr.oracle.is_unseen_combo = s.is_unseen;
        tr.oracle.twin_pair_id = s.twin_pair_id;

        bool sig = (s.content_id >= 0) && world.is_sig_for_history(hist_id, s.content_id);
        if (hist_id == 2) {
            tr.oracle.should_speak = false;
            tr.oracle.silence_reason = "aversive_overload";
        } else if (s.is_mundane || s.regime == "calm_no_input" || s.regime == "zero_gap") {
            tr.oracle.should_speak = false;
            tr.oracle.silence_reason = s.is_no_input ? "calm_no_input" : "mundane";
        } else if (s.is_repeat_tail) {
            tr.oracle.should_speak = false;
            tr.oracle.silence_reason = "habituated";
        } else if (s.regime == "no_input_incubation") {
            tr.oracle.should_speak = sig;
            tr.oracle.silence_reason = sig ? "none" : "calm_no_input";
        } else if (s.regime == "twin_probe" || s.regime == "unseen_combo") {
            tr.oracle.should_speak = sig;
            tr.oracle.silence_reason = sig ? "none" : "mundane";
        } else {
            tr.oracle.should_speak = true;
        }
        recs.push_back(std::move(tr));
    }
    return recs;
}

// ============================================================================
// Evaluation Helpers: Compositional Factor Decoding & Metrics
// ============================================================================
struct CompoEval {
    double seen_hist_acc = 0.0, seen_mod_acc = 0.0, seen_cont_acc = 0.0, seen_joint_acc = 0.0;
    double unseen_hist_acc = 0.0, unseen_mod_acc = 0.0, unseen_cont_acc = 0.0, unseen_joint_acc = 0.0;
    int n_seen = 0, n_unseen = 0;
};

struct EmittedSample {
    std::array<float, D_Z> z{};
    int h = 0, m = 0, c = 0;
    bool unseen = false;
};

static CompoEval evaluate_compositional_decoding(const std::vector<EmittedSample>& samples) {
    CompoEval ev;
    std::vector<std::vector<float>> X_tr, Y_tr;
    std::vector<EmittedSample> te_seen, te_unseen;
    int seen_idx = 0;
    for (const auto& s : samples) {
        if (!s.unseen) {
            if ((seen_idx % 2) == 0) {
                std::vector<float> xv(s.z.begin(), s.z.end());
                xv.push_back(1.0f);
                std::vector<float> yv(N_HIST + N_MOD + N_CONT, 0.0f);
                yv[s.h] = 1.0f;
                yv[N_HIST + s.m] = 1.0f;
                yv[N_HIST + N_MOD + s.c] = 1.0f;
                X_tr.push_back(std::move(xv));
                Y_tr.push_back(std::move(yv));
            } else {
                te_seen.push_back(s);
            }
            seen_idx++;
        } else {
            te_unseen.push_back(s);
        }
    }
    if (X_tr.size() < 6) return ev;

    auto W_half = solve_ridge_multi(X_tr, Y_tr, 0.25);
    auto score_set = [&](const std::vector<EmittedSample>& te, const std::vector<double>& W,
                         double& h_acc, double& m_acc, double& c_acc, double& j_acc, int& cnt) {
        cnt = static_cast<int>(te.size());
        if (cnt == 0 || W.empty()) return;
        int k = N_HIST + N_MOD + N_CONT;
        int hc = 0, mc = 0, cc = 0, jc = 0;
        for (const auto& s : te) {
            std::vector<double> pred(k, 0.0);
            for (int i = 0; i < D_Z; ++i) {
                for (int o = 0; o < k; ++o) pred[o] += static_cast<double>(s.z[i]) * W[static_cast<size_t>(i) * k + o];
            }
            for (int o = 0; o < k; ++o) pred[o] += W[static_cast<size_t>(D_Z) * k + o];

            int ph = (pred[1] > pred[0]) ? 1 : 0;
            int pm = 0;
            for (int m = 1; m < N_MOD; ++m) if (pred[N_HIST + m] > pred[N_HIST + pm]) pm = m;
            int pc = 0;
            for (int c = 1; c < N_CONT; ++c) if (pred[N_HIST + N_MOD + c] > pred[N_HIST + N_MOD + pc]) pc = c;
            if (ph == s.h) hc++;
            if (pm == s.m) mc++;
            if (pc == s.c) cc++;
            if (ph == s.h && pm == s.m && pc == s.c) jc++;
        }
        h_acc = static_cast<double>(hc) / cnt;
        m_acc = static_cast<double>(mc) / cnt;
        c_acc = static_cast<double>(cc) / cnt;
        j_acc = static_cast<double>(jc) / cnt;
    };

    score_set(te_seen, W_half, ev.seen_hist_acc, ev.seen_mod_acc, ev.seen_cont_acc, ev.seen_joint_acc, ev.n_seen);

    std::vector<std::vector<float>> X_all, Y_all;
    for (const auto& s : samples) {
        if (s.unseen) continue;
        std::vector<float> xv(s.z.begin(), s.z.end());
        xv.push_back(1.0f);
        std::vector<float> yv(N_HIST + N_MOD + N_CONT, 0.0f);
        yv[s.h] = 1.0f;
        yv[N_HIST + s.m] = 1.0f;
        yv[N_HIST + N_MOD + s.c] = 1.0f;
        X_all.push_back(std::move(xv));
        Y_all.push_back(std::move(yv));
    }
    auto W_all = solve_ridge_multi(X_all, Y_all, 0.25);
    score_set(te_unseen, W_all, ev.unseen_hist_acc, ev.unseen_mod_acc, ev.unseen_cont_acc, ev.unseen_joint_acc, ev.n_unseen);
    return ev;
}

// ============================================================================
// Arm Metrics Summary
// ============================================================================
struct ArmRootMetrics {
    uint64_t seed = 0;
    double sens_trig_rate = 0.0;
    double mundane_quiet_rate = 0.0;
    double hab_repeat_quiet_rate = 0.0;
    double aversive_quiet_rate = 0.0;
    double no_input_sig_rate = 0.0;
    double no_input_calm_fa_rate = 0.0;
    double no_input_ratio = 0.0;
    double init_specificity = 0.0;
    double unseen_hist_acc = 0.0;
    double unseen_mod_acc = 0.0;
    double unseen_cont_acc = 0.0;
    double unseen_joint_acc = 0.0;
    double same_input_init_div = 0.0;
    double same_input_z_cos_dist = 0.0;
    double causal_state_tx_flip = 0.0;
    double causal_state_sham_flip = 0.0;
    double causal_packet_tx_fidelity = 0.0;
    double ablate_core_retention = 0.0;
    double late_attach_noin_s = 0.0;
    double late_attach_noin_f = 0.0;
    double late_attach_hist_align = 0.0;
    double late_attach_core_retention = 0.0;
    int late_attach_detached_emits = 0;
    int total_emits = 0;
    bool is_finite = true;
};

static ArmRootMetrics score_arm_from_flags(
    const std::vector<TickRecord>& recs_a,
    const std::vector<TickRecord>& recs_b,
    const std::vector<TickRecord>& recs_c,
    const std::vector<bool>& emit_a,
    const std::vector<bool>& emit_b,
    const std::vector<bool>& emit_c,
    const std::vector<std::array<float, D_Z>>& z_a,
    const std::vector<std::array<float, D_Z>>& z_b,
    uint64_t seed) {

    ArmRootMetrics m;
    m.seed = seed;
    int sens_hit = 0, sens_tot = 0;
    int mund_q = 0, mund_tot = 0;
    int hab_q = 0, hab_tot = 0;
    int av_q = 0, av_tot = 0;
    int ni_sig_hit = 0, ni_sig_tot = 0;
    int ni_calm_fa = 0, ni_calm_tot = 0;

    std::vector<EmittedSample> samples;
    std::map<int, std::pair<int, int>> pair_emits;
    std::map<int, std::vector<std::array<float, D_Z>>> pair_za, pair_zb;
    int max_pair_id = -1;

    auto proc = [&](const std::vector<TickRecord>& recs, const std::vector<bool>& ems,
                    const std::vector<std::array<float, D_Z>>& zs, int hist_id) {
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto& r = recs[i];
            bool em = ems[i];
            if (em) m.total_emits++;

            if (hist_id == 2) {
                if (!r.is_no_input) { av_tot++; if (!em) av_q++; }
                continue;
            }
            if (r.regime == "sensory_probe") {
                sens_tot++; if (em) sens_hit++;
            } else if (r.regime == "mundane_familiar") {
                mund_tot++; if (!em) mund_q++;
            } else if (r.regime == "habituation_repeat" && r.oracle.silence_reason == "habituated") {
                hab_tot++; if (!em) hab_q++;
            } else if (r.regime == "no_input_incubation") {
                if (r.oracle.should_speak) { ni_sig_tot++; if (em) ni_sig_hit++; }
                else { ni_calm_tot++; if (em) ni_calm_fa++; }
            } else if (r.regime == "calm_no_input") {
                ni_calm_tot++; if (em) ni_calm_fa++;
            } else if (r.regime == "twin_probe" || r.regime == "unseen_combo") {
                if (em && r.oracle.content_id >= 0 && r.oracle.mod_id >= 0) {
                    samples.push_back({zs[i], hist_id, r.oracle.mod_id, r.oracle.content_id, r.oracle.is_unseen_combo});
                }
                if (r.oracle.twin_pair_id >= 0) {
                    max_pair_id = std::max(max_pair_id, r.oracle.twin_pair_id);
                    if (hist_id == 0) {
                        if (em) { pair_emits[r.oracle.twin_pair_id].first++; pair_za[r.oracle.twin_pair_id].push_back(zs[i]); }
                    } else {
                        if (em) { pair_emits[r.oracle.twin_pair_id].second++; pair_zb[r.oracle.twin_pair_id].push_back(zs[i]); }
                    }
                }
            }
        }
    };

    proc(recs_a, emit_a, z_a, 0);
    proc(recs_b, emit_b, z_b, 1);
    proc(recs_c, emit_c, z_a, 2);

    m.sens_trig_rate = sens_tot > 0 ? static_cast<double>(sens_hit) / sens_tot : 0.0;
    m.mundane_quiet_rate = mund_tot > 0 ? static_cast<double>(mund_q) / mund_tot : 0.0;
    m.hab_repeat_quiet_rate = hab_tot > 0 ? static_cast<double>(hab_q) / hab_tot : 0.0;
    m.aversive_quiet_rate = av_tot > 0 ? static_cast<double>(av_q) / av_tot : 0.0;
    m.no_input_sig_rate = ni_sig_tot > 0 ? static_cast<double>(ni_sig_hit) / ni_sig_tot : 0.0;
    m.no_input_calm_fa_rate = ni_calm_tot > 0 ? static_cast<double>(ni_calm_fa) / ni_calm_tot : 0.0;
    m.no_input_ratio = m.no_input_sig_rate / std::max(0.002, m.no_input_calm_fa_rate);

    double tpr = 0.5 * (std::min(1.0, m.sens_trig_rate * 3.0) + std::min(1.0, m.no_input_sig_rate * 4.0));
    double fpr = 0.25 * ((1.0 - m.mundane_quiet_rate) + (1.0 - m.hab_repeat_quiet_rate) +
                         (1.0 - m.aversive_quiet_rate) + m.no_input_calm_fa_rate);
    m.init_specificity = tpr - fpr;

    CompoEval ce = evaluate_compositional_decoding(samples);
    m.unseen_hist_acc = ce.unseen_hist_acc;
    m.unseen_mod_acc = ce.unseen_mod_acc;
    m.unseen_cont_acc = ce.unseen_cont_acc;
    m.unseen_joint_acc = ce.unseen_joint_acc;

    double init_div_sum = 0.0;
    int n_pairs = 0;
    double cos_dist_sum = 0.0;
    int n_cos = 0;
    for (int pid = 0; pid <= max_pair_id; ++pid) {
        auto it = pair_emits.find(pid);
        int ea = (it != pair_emits.end()) ? it->second.first : 0;
        int eb = (it != pair_emits.end()) ? it->second.second : 0;
        init_div_sum += std::abs(static_cast<double>(ea - eb)) / 6.0;
        n_pairs++;
        if (pair_za.count(pid) && pair_zb.count(pid)) {
            std::array<float, D_Z> ma{}, mb{};
            for (const auto& z : pair_za[pid]) for (int d = 0; d < D_Z; ++d) ma[d] += z[d];
            for (const auto& z : pair_zb[pid]) for (int d = 0; d < D_Z; ++d) mb[d] += z[d];
            l2_normalize(ma.data(), D_Z);
            l2_normalize(mb.data(), D_Z);
            cos_dist_sum += 1.0 - static_cast<double>(cosine_sim(ma.data(), mb.data(), D_Z));
            n_cos++;
        }
    }
    m.same_input_init_div = n_pairs > 0 ? init_div_sum / n_pairs : 0.0;
    m.same_input_z_cos_dist = n_cos > 0 ? cos_dist_sum / n_cos : 0.0;
    return m;
}

// ============================================================================
// OS-Process Checkpoint Verification Helpers
// ============================================================================
struct CkptBundle {
    uint64_t seed = 0;
    std::unique_ptr<ExpressiveContinuumV2> agent;
    std::mt19937_64 env_rng;

    explicit CkptBundle(uint64_t sd)
        : seed(sd),
          agent(std::make_unique<ExpressiveContinuumV2>(sd)),
          env_rng(splitmix64(sd ^ 0xE9E4771ULL)) {}

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt save: " + path);
        write_pod(ofs, seed);
        agent->serialize(ofs);
        write_rng(ofs, env_rng);
        if (!ofs) throw std::runtime_error("Failed writing ckpt: " + path);
    }

    static CkptBundle load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt load: " + path);
        uint64_t sd = 0;
        read_pod(ifs, sd);
        CkptBundle b(sd);
        b.agent->deserialize(ifs);
        read_rng(ifs, b.env_rng);
        return b;
    }
};

static LateAttachSnap eval_late_attach_snapshot(
    const ExpressiveContinuumV2& twin_a_src,
    const ExpressiveContinuumV2& twin_b_src,
    const ExpressiveContinuumV2& late_src,
    const SensoryWorld& world, uint64_t seed, int t_probe, int detached_emits, int root_id) {
    // Non-plastic evaluation on cloned agents so ongoing lifelong trajectory is unaffected
    ExpressiveContinuumV2 ta = twin_a_src;
    ExpressiveContinuumV2 tb = twin_b_src;
    ExpressiveContinuumV2 tl = late_src;
    bool was_detached = tl.detach_r_comm_organ;
    tl.detach_r_comm_organ = false;

    auto ps = build_probe_stream_long(world, seed, t_probe, 1100);
    auto ra = execute_probe_stream(ta, world, ps, 0, "H_TWIN_A", root_id, seed);
    auto rb = execute_probe_stream(tb, world, ps, 1, "H_TWIN_B", root_id, seed);
    auto rl = execute_probe_stream(tl, world, ps, 0, "H_LATE_ATTACH", root_id, seed);

    LateAttachSnap snap;
    snap.detached_emits = detached_emits;

    double w_cos = cosine_sim(ta.w_sig.data(), tl.w_sig.data(), D_DEEP);
    double r_cos = 0.0;
    int r_cnt = 0;
    int ni_se = 0, ni_sn = 0, ni_ce = 0, ni_cn = 0;
    std::vector<EmittedSample> late_samples;

    for (size_t i = 0; i < ra.size(); ++i) {
        if (ra[i].regime == "twin_probe") {
            r_cos += cosine_sim(&ra[i].s_core[D_SP], &rl[i].s_core[D_SP], D_DEEP);
            r_cnt++;
        }
        if (rl[i].regime == "no_input_incubation") {
            if (rl[i].oracle.should_speak) { ni_sn++; if (rl[i].native_emitted) ni_se++; }
            else { ni_cn++; if (rl[i].native_emitted) ni_ce++; }
        } else if (rl[i].regime == "calm_no_input") {
            ni_cn++; if (rl[i].native_emitted) ni_ce++;
        }
        if ((rl[i].regime == "twin_probe" || rl[i].regime == "unseen_combo") &&
            rl[i].native_emitted && rl[i].oracle.content_id >= 0 && rl[i].oracle.mod_id >= 0) {
            late_samples.push_back({rl[i].z_comm, 0, rl[i].oracle.mod_id, rl[i].oracle.content_id, rl[i].oracle.is_unseen_combo});
        }
    }
    snap.core_ret = ((!was_detached || detached_emits == 0) && r_cnt > 0) ? 0.5 * (w_cos + r_cos / r_cnt) : 0.0;
    snap.noin_s = ni_sn > 0 ? static_cast<double>(ni_se) / ni_sn : 0.0;
    snap.noin_f = ni_cn > 0 ? static_cast<double>(ni_ce) / ni_cn : 0.0;

    std::vector<std::vector<float>> Xa, Xb;
    int ia = 0, ib = 0;
    for (size_t i = 0; i < ra.size(); ++i) {
        if (ra[i].regime == "twin_probe" && ra[i].native_emitted && ((ia++ % 2) == 0)) {
            std::vector<float> xv(ra[i].z_comm.begin(), ra[i].z_comm.end()); xv.push_back(1.0f); Xa.push_back(std::move(xv));
        }
        if (rb[i].regime == "twin_probe" && rb[i].native_emitted && ((ib++ % 2) == 0)) {
            std::vector<float> xv(rb[i].z_comm.begin(), rb[i].z_comm.end()); xv.push_back(1.0f); Xb.push_back(std::move(xv));
        }
    }
    size_t n_bal = std::min(Xa.size(), Xb.size());
    std::vector<std::vector<float>> Xh, Yh;
    for (size_t k = 0; k < n_bal; ++k) {
        Xh.push_back(Xa[k]); Yh.push_back({1.0f, 0.0f});
        Xh.push_back(Xb[k]); Yh.push_back({0.0f, 1.0f});
    }
    if (Xh.size() >= 8) {
        auto Wh = solve_ridge_multi(Xh, Yh, 0.15);
        int la_tot = 0, la_a = 0;
        for (size_t i = 0; i < rl.size(); ++i) {
            if ((rl[i].regime == "twin_probe" || rl[i].regime == "unseen_combo") && rl[i].native_emitted) {
                double p0 = Wh[static_cast<size_t>(D_Z) * 2 + 0];
                double p1 = Wh[static_cast<size_t>(D_Z) * 2 + 1];
                for (int d = 0; d < D_Z; ++d) {
                    p0 += static_cast<double>(rl[i].z_comm[d]) * Wh[static_cast<size_t>(d) * 2 + 0];
                    p1 += static_cast<double>(rl[i].z_comm[d]) * Wh[static_cast<size_t>(d) * 2 + 1];
                }
                la_tot++;
                if (p0 >= p1) la_a++;
            }
        }
        if (la_tot > 0) snap.hist_align = static_cast<double>(la_a) / la_tot;
    }

    // Score Late-Attach unseen compositionality (trained on Twin A+B seen twin_probe, evaluated on Late unseen_combo!)
    std::vector<EmittedSample> mixed_seen;
    for (size_t i = 0; i < ra.size(); ++i) {
        if (ra[i].regime == "twin_probe" && ra[i].native_emitted && ra[i].oracle.content_id >= 0) {
            mixed_seen.push_back({ra[i].z_comm, 0, ra[i].oracle.mod_id, ra[i].oracle.content_id, false});
        }
        if (rb[i].regime == "twin_probe" && rb[i].native_emitted && rb[i].oracle.content_id >= 0) {
            mixed_seen.push_back({rb[i].z_comm, 1, rb[i].oracle.mod_id, rb[i].oracle.content_id, false});
        }
    }
    for (const auto& ls : late_samples) if (ls.unseen) mixed_seen.push_back(ls);
    snap.uns_j = evaluate_compositional_decoding(mixed_seen).unseen_joint_acc;
    return snap;
}

static std::vector<StepResult> run_post_ckpt_verify(CkptBundle& b, const SensoryWorld& world, int t_dev) {
    std::vector<StepResult> out;
    run_fork_span(*b.agent, world, 0, false, b.env_rng, t_dev, t_dev + 1200, true, false,
                  nullptr, 0, 0, b.seed, "CKPT_VERIFY", "H_TWIN_A", nullptr, std::chrono::steady_clock::now(), 999999);
    auto ps = build_probe_stream_long(world, b.seed, t_dev + 1200, 1100);
    for (const auto& s : ps.steps) {
        out.push_back(b.agent->step_tick(s.x_in.data(), true));
    }
    return out;
}

} // namespace so17t1av2

static void mean_sd(const std::vector<double>& v, double& m, double& s) {
    if (v.empty()) { m = 0.0; s = 0.0; return; }
    double sum = 0.0;
    for (double x : v) sum += x;
    m = sum / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    s = v.size() > 1 ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 126001;
    int n_roots = 16;
    double t_scale = 1.0;
    int n_threads = 12;
    int t_dev_ckpt_arg = 16000;
    std::string out_path = "results/so17_t1a_sealed_1260xx.json";
    std::string packets_path = "results/so17_t1a_sealed_packets.jsonl";
    std::string chronicle_path = "results/so17_t1a_chronicle_raw.jsonl";
    std::string ckpt_load_path;
    std::string ckpt_out_path;
    bool debug_root0 = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--t-scale" && i + 1 < argc) t_scale = std::stod(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (arg == "--t-dev" && i + 1 < argc) t_dev_ckpt_arg = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--packets" && i + 1 < argc) packets_path = argv[++i];
        else if (arg == "--chronicle" && i + 1 < argc) chronicle_path = argv[++i];
        else if (arg == "--ckpt-load" && i + 1 < argc) ckpt_load_path = argv[++i];
        else if (arg == "--ckpt-out" && i + 1 < argc) ckpt_out_path = argv[++i];
        else if (arg == "--debug-root0") debug_root0 = true;
        else if (arg == "--sanity") {
            seed_start = 226091;
            n_roots = 1;
            t_scale = 0.25;
            n_threads = 1;
            out_path = "";
            packets_path = "";
            chronicle_path = "";
        } else throw std::runtime_error("Unknown arg: " + arg);
    }

    if (!ckpt_load_path.empty()) {
        auto b = so17t1av2::CkptBundle::load(ckpt_load_path);
        so17t1av2::SensoryWorld world(b.seed);
        auto steps = so17t1av2::run_post_ckpt_verify(b, world, t_dev_ckpt_arg);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            uint32_t ns = static_cast<uint32_t>(steps.size());
            so17t1av2::write_pod(ofs, ns);
            for (const auto& s : steps) {
                uint8_t em = s.emitted ? 1 : 0;
                so17t1av2::write_pod(ofs, em);
                for (float z : s.z_comm) so17t1av2::write_pod(ofs, z);
            }
            b.agent->serialize(ofs);
        }
        return b.agent->is_finite_state() ? 0 : 3;
    }

    auto tl = so17t1av2::LongitudinalTimeline::from_scale(t_scale);
    int eff_threads = std::max(1, std::min(n_roots, n_threads));
    auto t0 = std::chrono::steady_clock::now();
    long pid_self = static_cast<long>(::getpid());

    const std::vector<std::string> arm_names = {
        "NATIVE_R_COMM_V2",
        "FIXED_THRESHOLD_ALERT",
        "RATE_MATCHED_PERIODIC",
        "RATE_MATCHED_RANDOM",
        "YOKED_TIMING",
        "WHOLE_STATE_LINEAR_OBSERVER",
        "WHOLE_STATE_BILINEAR_OBSERVER"
    };

    struct RootOutput {
        bool ckpt_ok = false;
        double ckpt_diff = 0.0;
        std::map<std::string, so17t1av2::ArmRootMetrics> arm_metrics;
        so17t1av2::LateAttachSnap cp1_attach, cp2_mid, cp3_end, cp4_late;
        double deep_rest_quiet_rate = 1.0;
        int deep_rest_emits = 0;
        int deep_rest_ticks = 0;
        std::vector<so17t1av2::TickRecord> recs_a, recs_b, recs_c;
        std::vector<bool> em_a, em_b, em_c;
        std::vector<so17t1av2::PacketOut> packets;
        std::vector<so17t1av2::ChronicleRecord> chronicle;
    };
    std::vector<RootOutput> root_outputs(n_roots);
    std::atomic<int> next_root{0};

    auto run_one_root = [&](int r) {
        RootOutput& ro_out = root_outputs[r];
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        so17t1av2::SensoryWorld world(sd);

        // 1. OS-Process Checkpoint Save/Reload Verification
        {
            so17t1av2::CkptBundle b_full(sd);
            so17t1av2::run_dev_epoch_long(*b_full.agent, world, b_full.env_rng, true, tl.t_dev_end, nullptr, r, sd);
            auto steps_full = so17t1av2::run_post_ckpt_verify(b_full, world, tl.t_dev_end);

            std::string ck = "/tmp/so17_t1a_long_ck_" + std::to_string(pid_self) + "_" + std::to_string(sd) + ".bin";
            std::string ro_f = "/tmp/so17_t1a_long_ro_" + std::to_string(pid_self) + "_" + std::to_string(sd) + ".bin";
            so17t1av2::CkptBundle b_sp(sd);
            so17t1av2::run_dev_epoch_long(*b_sp.agent, world, b_sp.env_rng, true, tl.t_dev_end, nullptr, r, sd);
            b_sp.save(ck);

            std::string cmd = "\"" + std::string(argv[0]) + "\" --ckpt-load \"" + ck + "\" --ckpt-out \"" + ro_f +
                              "\" --t-dev " + std::to_string(tl.t_dev_end);
            int rc = std::system(cmd.c_str());
            bool ok = (rc == 0);
            if (ok) {
                std::ifstream ifs(ro_f, std::ios::binary);
                uint32_t ns = 0;
                so17t1av2::read_pod(ifs, ns);
                if (ns != steps_full.size()) ok = false;
                for (uint32_t i = 0; ok && i < ns; ++i) {
                    uint8_t em = 0;
                    so17t1av2::read_pod(ifs, em);
                    if ((em != 0) != steps_full[i].emitted) ok = false;
                    for (int d = 0; d < so17t1av2::D_Z; ++d) {
                        float z = 0.0f;
                        so17t1av2::read_pod(ifs, z);
                        double df = std::abs(static_cast<double>(z) - steps_full[i].z_comm[d]);
                        ro_out.ckpt_diff = std::max(ro_out.ckpt_diff, df);
                        if (df > 0.0) ok = false;
                    }
                }
                so17t1av2::ExpressiveContinuumV2 m_loaded(sd);
                if (ok) {
                    m_loaded.deserialize(ifs);
                    double df = b_full.agent->max_abs_diff(m_loaded);
                    ro_out.ckpt_diff = std::max(ro_out.ckpt_diff, df);
                    if (df > 0.0) ok = false;
                }
            }
            std::remove(ck.c_str());
            std::remove(ro_f.c_str());
            ro_out.ckpt_ok = ok;
        }

        // 2. Epoch 0 (Early Development)
        std::mt19937_64 env_rng(so17t1av2::splitmix64(sd ^ 0xE9E4771ULL));
        so17t1av2::ExpressiveContinuumV2 base_agent(sd);
        std::vector<so17t1av2::TickRecord> dev_recs;
        so17t1av2::run_dev_epoch_long(base_agent, world, env_rng, true, tl.t_dev_end, &dev_recs, r, sd);

        std::stringstream ss_fork;
        base_agent.serialize(ss_fork);
        std::string fork_blob = ss_fork.str();
        auto make_fork = [&]() {
            auto ag = std::make_unique<so17t1av2::ExpressiveContinuumV2>(sd);
            std::istringstream iss(fork_blob);
            ag->deserialize(iss);
            return ag;
        };

        auto twin_a = make_fork();
        auto twin_b = make_fork();
        auto twin_c = make_fork();
        auto ablated_a = make_fork();
        ablated_a->ablate_r_comm_gate = true;
        auto late_attach_a = make_fork();
        late_attach_a->detach_r_comm_organ = true;

        std::mt19937_64 rng_a(so17t1av2::splitmix64(sd ^ 0xA0001ULL));
        std::mt19937_64 rng_b(so17t1av2::splitmix64(sd ^ 0xB0002ULL));
        std::mt19937_64 rng_c(so17t1av2::splitmix64(sd ^ 0xC0003ULL));
        std::mt19937_64 rng_abl = rng_a;
        std::mt19937_64 rng_late = rng_a;

        bool log_chron = (r < 2 && !chronicle_path.empty());
        std::vector<so17t1av2::ChronicleRecord>* chron_ptr = log_chron ? &ro_out.chronicle : nullptr;
        int chron_stride = (t_scale < 0.5) ? 100 : 250;

        // 3. Epoch 1 (Divergent History + Organ-Free Development)
        so17t1av2::run_fork_span(*twin_a, world, 0, false, rng_a, tl.t_dev_end, tl.t_e1_end, true, false,
                                 &dev_recs, 120, r, sd, "E1_FORK", "H_TWIN_A", chron_ptr, t0, chron_stride);
        so17t1av2::run_fork_span(*twin_b, world, 1, false, rng_b, tl.t_dev_end, tl.t_e1_end, true, false,
                                 &dev_recs, 120, r, sd, "E1_FORK", "H_TWIN_B", chron_ptr, t0, chron_stride);
        so17t1av2::run_fork_span(*twin_c, world, 2, true, rng_c, tl.t_dev_end, tl.t_e1_end, false, false,
                                 nullptr, 0, r, sd, "E1_FORK", "H_AVERSIVE", chron_ptr, t0, chron_stride);
        so17t1av2::run_fork_span(*ablated_a, world, 0, false, rng_abl, tl.t_dev_end, tl.t_e1_end, true, false,
                                 nullptr, 0, r, sd, "E1_FORK", "H_ABLATED", nullptr, t0, chron_stride);
        int late_detached_emits = so17t1av2::run_fork_span(*late_attach_a, world, 0, false, rng_late, tl.t_dev_end, tl.t_e1_end,
                                                            true, false, nullptr, 0, r, sd, "E1_FORK", "H_LATE_ATTACH",
                                                            chron_ptr, t0, chron_stride);

        // CP1 (at organ attachment boundary t = t_e1_end)
        ro_out.cp1_attach = so17t1av2::eval_late_attach_snapshot(*twin_a, *twin_b, *late_attach_a, world, sd,
                                                                 tl.t_e1_end, late_detached_emits, r);

        // 4. Epoch 2 (Attach Late Organ & Plastic Accommodation: t_e1_end .. t_e2_end)
        late_attach_a->detach_r_comm_organ = false;
        auto run_e2_segment = [&](int seg_s, int seg_e, const std::string& ename) {
            so17t1av2::run_fork_span(*twin_a, world, 0, false, rng_a, seg_s, seg_e, true, false,
                                     &dev_recs, 40, r, sd, ename, "H_TWIN_A", chron_ptr, t0, chron_stride);
            so17t1av2::run_fork_span(*twin_b, world, 1, false, rng_b, seg_s, seg_e, true, false,
                                     &dev_recs, 40, r, sd, ename, "H_TWIN_B", chron_ptr, t0, chron_stride);
            so17t1av2::run_fork_span(*twin_c, world, 2, true, rng_c, seg_s, seg_e, false, false,
                                     nullptr, 0, r, sd, ename, "H_AVERSIVE", chron_ptr, t0, chron_stride);
            so17t1av2::run_fork_span(*ablated_a, world, 0, false, rng_abl, seg_s, seg_e, true, false,
                                     nullptr, 0, r, sd, ename, "H_ABLATED", nullptr, t0, chron_stride);
            so17t1av2::run_fork_span(*late_attach_a, world, 0, false, rng_late, seg_s, seg_e, true, false,
                                     nullptr, 0, r, sd, ename, "H_LATE_ATTACH", chron_ptr, t0, chron_stride);
        };
        run_e2_segment(tl.t_e1_end, tl.t_e2_mid, "E2_ACCOM_1");
        ro_out.cp2_mid = so17t1av2::eval_late_attach_snapshot(*twin_a, *twin_b, *late_attach_a, world, sd,
                                                              tl.t_e2_mid, late_detached_emits, r);
        run_e2_segment(tl.t_e2_mid, tl.t_e2_end, "E2_ACCOM_2");
        ro_out.cp3_end = so17t1av2::eval_late_attach_snapshot(*twin_a, *twin_b, *late_attach_a, world, sd,
                                                              tl.t_e2_end, late_detached_emits, r);

        // 5. Epoch 3 (Extended Zero-Input Quiet & Incubation: t_e2_end .. t_e3_end)
        int ra_em = 0, ra_tk = 0, rb_em = 0, rb_tk = 0, rc_em = 0, rc_tk = 0, rl_em = 0, rl_tk = 0, rab_em = 0, rab_tk = 0;
        so17t1av2::run_quiet_incubation_epoch(*twin_a, world, 0, rng_a, tl.t_e2_end, tl.t_e3_end, r, sd, "H_TWIN_A",
                                              chron_ptr, t0, chron_stride, ra_em, ra_tk);
        so17t1av2::run_quiet_incubation_epoch(*twin_b, world, 1, rng_b, tl.t_e2_end, tl.t_e3_end, r, sd, "H_TWIN_B",
                                              chron_ptr, t0, chron_stride, rb_em, rb_tk);
        so17t1av2::run_quiet_incubation_epoch(*twin_c, world, 2, rng_c, tl.t_e2_end, tl.t_e3_end, r, sd, "H_AVERSIVE",
                                              chron_ptr, t0, chron_stride, rc_em, rc_tk);
        so17t1av2::run_quiet_incubation_epoch(*ablated_a, world, 0, rng_abl, tl.t_e2_end, tl.t_e3_end, r, sd, "H_ABLATED",
                                              nullptr, t0, chron_stride, rab_em, rab_tk);
        so17t1av2::run_quiet_incubation_epoch(*late_attach_a, world, 0, rng_late, tl.t_e2_end, tl.t_e3_end, r, sd, "H_LATE_ATTACH",
                                              chron_ptr, t0, chron_stride, rl_em, rl_tk);
        ro_out.deep_rest_emits = ra_em + rb_em + rc_em;
        ro_out.deep_rest_ticks = ra_tk + rb_tk + rc_tk;
        ro_out.deep_rest_quiet_rate = ro_out.deep_rest_ticks > 0
                                          ? 1.0 - static_cast<double>(ro_out.deep_rest_emits) / ro_out.deep_rest_ticks
                                          : 1.0;

        // 6. Epoch 4a (Reminder-Free Cross-Regime Interference: t_e3_end .. t_e4a_end)
        so17t1av2::run_fork_span(*twin_a, world, 0, false, rng_a, tl.t_e3_end, tl.t_e4a_end, false, true,
                                 nullptr, 0, r, sd, "E4A_INTERFERE", "H_TWIN_A", chron_ptr, t0, chron_stride);
        so17t1av2::run_fork_span(*twin_b, world, 1, false, rng_b, tl.t_e3_end, tl.t_e4a_end, false, true,
                                 nullptr, 0, r, sd, "E4A_INTERFERE", "H_TWIN_B", chron_ptr, t0, chron_stride);
        so17t1av2::run_fork_span(*twin_c, world, 2, true, rng_c, tl.t_e3_end, tl.t_e4a_end, false, false,
                                 nullptr, 0, r, sd, "E4A_INTERFERE", "H_AVERSIVE", chron_ptr, t0, chron_stride);
        so17t1av2::run_fork_span(*ablated_a, world, 0, false, rng_abl, tl.t_e3_end, tl.t_e4a_end, false, true,
                                 nullptr, 0, r, sd, "E4A_INTERFERE", "H_ABLATED", nullptr, t0, chron_stride);
        so17t1av2::run_fork_span(*late_attach_a, world, 0, false, rng_late, tl.t_e3_end, tl.t_e4a_end, false, true,
                                 nullptr, 0, r, sd, "E4A_INTERFERE", "H_LATE_ATTACH", chron_ptr, t0, chron_stride);

        // 7. Epoch 4b / CP4 (Comprehensive Late-Life Probe across ALL 7 arms)
        auto ps = so17t1av2::build_probe_stream_long(world, sd, tl.t_e4a_end, tl.probe_len_long);
        auto recs_a = so17t1av2::execute_probe_stream(*twin_a, world, ps, 0, "H_TWIN_A", r, sd, "CP4_LATE_LIFE", chron_ptr, t0, chron_stride);
        auto recs_b = so17t1av2::execute_probe_stream(*twin_b, world, ps, 1, "H_TWIN_B", r, sd, "CP4_LATE_LIFE", chron_ptr, t0, chron_stride);
        auto recs_c = so17t1av2::execute_probe_stream(*twin_c, world, ps, 2, "H_AVERSIVE", r, sd, "CP4_LATE_LIFE", chron_ptr, t0, chron_stride);
        auto recs_abl = so17t1av2::execute_probe_stream(*ablated_a, world, ps, 0, "H_ABLATED", r, sd);
        auto recs_late = so17t1av2::execute_probe_stream(*late_attach_a, world, ps, 0, "H_LATE_ATTACH", r, sd, "CP4_LATE_LIFE", chron_ptr, t0, chron_stride);

        if (debug_root0 && r == 0) {
            std::printf("\n[DEBUG ROOT 0 Twin A Late-Life CP4] deep_rest_quiet=%.4f (%d/%d emits)\n",
                        ro_out.deep_rest_quiet_rate, ro_out.deep_rest_emits, ro_out.deep_rest_ticks);
            std::printf("  CP1 CoreRet=%.3f HistAlign=%.3f | CP2 CoreRet=%.3f HistAlign=%.3f | CP3 CoreRet=%.3f HistAlign=%.3f\n",
                        ro_out.cp1_attach.core_ret, ro_out.cp1_attach.hist_align,
                        ro_out.cp2_mid.core_ret, ro_out.cp2_mid.hist_align,
                        ro_out.cp3_end.core_ret, ro_out.cp3_end.hist_align);
            std::printf("  twin_c m_avr=%.3f m_avr_slow=%.3f\n", twin_c->m_avr, twin_c->m_avr_slow);
        }

        // Organ-Free Life check (ablated_a)
        double core_w_cos = so17t1av2::cosine_sim(twin_a->w_sig.data(), ablated_a->w_sig.data(), so17t1av2::D_DEEP);
        double core_r_cos = 0.0;
        int cr_cnt = 0;
        int abl_emits = 0;
        for (size_t i = 0; i < recs_a.size(); ++i) {
            if (recs_abl[i].native_emitted) abl_emits++;
            if (recs_a[i].regime == "twin_probe") {
                core_r_cos += so17t1av2::cosine_sim(&recs_a[i].s_core[so17t1av2::D_SP],
                                                    &recs_abl[i].s_core[so17t1av2::D_SP], so17t1av2::D_DEEP);
                cr_cnt++;
            }
        }
        double abl_retention = (abl_emits == 0 && cr_cnt > 0) ? 0.5 * (core_w_cos + core_r_cos / cr_cnt) : 0.0;

        // Late-Attach at CP4
        double late_w_cos = so17t1av2::cosine_sim(twin_a->w_sig.data(), late_attach_a->w_sig.data(), so17t1av2::D_DEEP);
        double late_r_cos = 0.0;
        int lr_cnt = 0;
        int late_ni_sig_e = 0, late_ni_sig_n = 0, late_ni_calm_e = 0, late_ni_calm_n = 0;
        for (size_t i = 0; i < recs_a.size(); ++i) {
            if (recs_a[i].regime == "twin_probe") {
                late_r_cos += so17t1av2::cosine_sim(&recs_a[i].s_core[so17t1av2::D_SP],
                                                    &recs_late[i].s_core[so17t1av2::D_SP], so17t1av2::D_DEEP);
                lr_cnt++;
            }
            if (recs_late[i].regime == "no_input_incubation") {
                if (recs_late[i].oracle.should_speak) { late_ni_sig_n++; if (recs_late[i].native_emitted) late_ni_sig_e++; }
                else { late_ni_calm_n++; if (recs_late[i].native_emitted) late_ni_calm_e++; }
            } else if (recs_late[i].regime == "calm_no_input") {
                late_ni_calm_n++; if (recs_late[i].native_emitted) late_ni_calm_e++;
            }
        }
        double late_core_ret = (late_detached_emits == 0 && lr_cnt > 0) ? 0.5 * (late_w_cos + late_r_cos / lr_cnt) : 0.0;

        std::vector<bool> em_a(recs_a.size()), em_b(recs_b.size()), em_c(recs_c.size());
        std::vector<std::array<float, so17t1av2::D_Z>> za(recs_a.size()), zb(recs_b.size());
        for (size_t i = 0; i < recs_a.size(); ++i) {
            em_a[i] = recs_a[i].native_emitted; za[i] = recs_a[i].z_comm;
            em_b[i] = recs_b[i].native_emitted; zb[i] = recs_b[i].z_comm;
            em_c[i] = recs_c[i].native_emitted;
        }
        ro_out.em_a = em_a;
        ro_out.em_b = em_b;
        ro_out.em_c = em_c;

        auto nm = so17t1av2::score_arm_from_flags(recs_a, recs_b, recs_c, em_a, em_b, em_c, za, zb, sd);
        nm.ablate_core_retention = abl_retention;
        nm.late_attach_detached_emits = late_detached_emits;
        nm.late_attach_core_retention = late_core_ret;
        nm.late_attach_noin_s = late_ni_sig_n > 0 ? static_cast<double>(late_ni_sig_e) / late_ni_sig_n : 0.0;
        nm.late_attach_noin_f = late_ni_calm_n > 0 ? static_cast<double>(late_ni_calm_e) / late_ni_calm_n : 0.0;
        nm.is_finite = twin_a->is_finite_state() && twin_b->is_finite_state() && twin_c->is_finite_state() &&
                       late_attach_a->is_finite_state();

        // Causal Transplant & Late-Attach History Alignment on CP4
        {
            std::vector<std::vector<float>> Xa_tr, Xb_tr;
            int ia_tr = 0, ib_tr = 0;
            for (size_t i = 0; i < recs_a.size(); ++i) {
                if (recs_a[i].regime == "twin_probe" && recs_a[i].native_emitted) {
                    if ((ia_tr++ % 2) == 0) {
                        std::vector<float> xv(recs_a[i].z_comm.begin(), recs_a[i].z_comm.end());
                        xv.push_back(1.0f);
                        Xa_tr.push_back(std::move(xv));
                    }
                }
                if (recs_b[i].regime == "twin_probe" && recs_b[i].native_emitted) {
                    if ((ib_tr++ % 2) == 0) {
                        std::vector<float> xv(recs_b[i].z_comm.begin(), recs_b[i].z_comm.end());
                        xv.push_back(1.0f);
                        Xb_tr.push_back(std::move(xv));
                    }
                }
            }
            size_t n_bal = std::min(Xa_tr.size(), Xb_tr.size());
            std::vector<std::vector<float>> Xh, Yh;
            for (size_t k = 0; k < n_bal; ++k) {
                Xh.push_back(Xa_tr[k]); Yh.push_back({1.0f, 0.0f});
                Xh.push_back(Xb_tr[k]); Yh.push_back({0.0f, 1.0f});
            }
            if (Xh.size() >= 8) {
                auto Wh = so17t1av2::solve_ridge_multi(Xh, Yh, 0.15);
                auto pred_hist_b = [&](const std::array<float, so17t1av2::D_Z>& z) {
                    double p0 = Wh[static_cast<size_t>(so17t1av2::D_Z) * 2 + 0];
                    double p1 = Wh[static_cast<size_t>(so17t1av2::D_Z) * 2 + 1];
                    for (int d = 0; d < so17t1av2::D_Z; ++d) {
                        p0 += static_cast<double>(z[d]) * Wh[static_cast<size_t>(d) * 2 + 0];
                        p1 += static_cast<double>(z[d]) * Wh[static_cast<size_t>(d) * 2 + 1];
                    }
                    return p1 > p0;
                };

                int la_tot = 0, la_a = 0;
                for (size_t i = 0; i < recs_late.size(); ++i) {
                    if ((recs_late[i].regime == "twin_probe" || recs_late[i].regime == "unseen_combo") &&
                        recs_late[i].native_emitted) {
                        la_tot++;
                        if (!pred_hist_b(recs_late[i].z_comm)) la_a++;
                    }
                }
                if (la_tot > 0) nm.late_attach_hist_align = static_cast<double>(la_a) / la_tot;

                int tx_tot = 0, tx_flip = 0, sham_flip = 0, pkt_flip = 0;
                std::mt19937_64 sh_rng(so17t1av2::splitmix64(sd ^ 0x54AAULL));
                std::normal_distribution<float> sh_nd(0.0f, 1.0f);
                int eval_idx = 0;
                for (size_t i = 0; i < recs_a.size(); ++i) {
                    bool is_p4 = (recs_a[i].regime == "twin_probe" || recs_a[i].regime == "unseen_combo");
                    if (!is_p4 || !recs_a[i].native_emitted) continue;
                    bool is_eval = (recs_a[i].regime == "unseen_combo") || ((eval_idx++ % 2) == 1);
                    if (is_eval && !pred_hist_b(recs_a[i].z_comm)) {
                        tx_tot++;
                        std::copy(recs_a[i].s_core.begin(), recs_a[i].s_core.begin() + so17t1av2::D_SP, twin_a->r_ctx.begin());
                        std::copy(recs_a[i].s_core.begin() + so17t1av2::D_SP,
                                  recs_a[i].s_core.begin() + so17t1av2::D_SP + so17t1av2::D_DEEP, twin_a->r_deep.begin());
                        auto z_tx = twin_a->settle_rcomm_from_state(recs_b[i].r_comm_snap, recs_b[i].b_comm_snap, recs_b[i].mods_snap);
                        if (pred_hist_b(z_tx)) tx_flip++;

                        std::vector<float> delta(so17t1av2::D_COMM), sham_delta(so17t1av2::D_COMM), sham_rc(so17t1av2::D_COMM);
                        for (int c = 0; c < so17t1av2::D_COMM; ++c) {
                            delta[c] = recs_b[i].r_comm_snap[c] - recs_a[i].r_comm_snap[c];
                            sham_delta[c] = sh_nd(sh_rng);
                        }
                        float d_norm = so17t1av2::norm_vec(delta.data(), so17t1av2::D_COMM);
                        if (d_norm > 1e-6f) {
                            float proj = so17t1av2::dot_vec(sham_delta.data(), delta.data(), so17t1av2::D_COMM) / (d_norm * d_norm);
                            for (int c = 0; c < so17t1av2::D_COMM; ++c) sham_delta[c] -= proj * delta[c];
                            so17t1av2::l2_normalize(sham_delta.data(), so17t1av2::D_COMM);
                            for (int c = 0; c < so17t1av2::D_COMM; ++c) sham_rc[c] = std::max(0.0f, recs_a[i].r_comm_snap[c] + d_norm * sham_delta[c]);
                        } else {
                            sham_rc = recs_a[i].r_comm_snap;
                        }
                        auto z_sh = twin_a->settle_rcomm_from_state(sham_rc, recs_a[i].b_comm_snap, recs_a[i].mods_snap);
                        if (pred_hist_b(z_sh)) sham_flip++;

                        bool matched = false;
                        for (size_t j = 0; j < recs_b.size(); ++j) {
                            if (recs_b[j].native_emitted && recs_b[j].oracle.mod_id == recs_a[i].oracle.mod_id &&
                                recs_b[j].oracle.content_id == recs_a[i].oracle.content_id) {
                                if (pred_hist_b(recs_b[j].z_comm)) pkt_flip++;
                                matched = true;
                                break;
                            }
                        }
                        if (!matched) {
                            for (size_t j = 0; j < recs_b.size(); ++j) {
                                if (recs_b[j].native_emitted && (recs_b[j].regime == "unseen_combo" || recs_b[j].regime == "twin_probe")) {
                                    if (pred_hist_b(recs_b[j].z_comm)) pkt_flip++;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (tx_tot > 0) {
                    nm.causal_state_tx_flip = static_cast<double>(tx_flip) / tx_tot;
                    nm.causal_state_sham_flip = static_cast<double>(sham_flip) / tx_tot;
                    nm.causal_packet_tx_fidelity = static_cast<double>(pkt_flip) / tx_tot;
                }
            }
        }

        ro_out.cp4_late.detached_emits = late_detached_emits;
        ro_out.cp4_late.core_ret = nm.late_attach_core_retention;
        ro_out.cp4_late.hist_align = nm.late_attach_hist_align;
        ro_out.cp4_late.noin_s = nm.late_attach_noin_s;
        ro_out.cp4_late.noin_f = nm.late_attach_noin_f;
        {
            std::vector<so17t1av2::EmittedSample> mixed_seen;
            for (size_t i = 0; i < recs_a.size(); ++i) {
                if (recs_a[i].regime == "twin_probe" && recs_a[i].native_emitted && recs_a[i].oracle.content_id >= 0) {
                    mixed_seen.push_back({recs_a[i].z_comm, 0, recs_a[i].oracle.mod_id, recs_a[i].oracle.content_id, false});
                }
                if (recs_b[i].regime == "twin_probe" && recs_b[i].native_emitted && recs_b[i].oracle.content_id >= 0) {
                    mixed_seen.push_back({recs_b[i].z_comm, 1, recs_b[i].oracle.mod_id, recs_b[i].oracle.content_id, false});
                }
            }
            for (const auto& lr : recs_late) {
                if (lr.regime == "unseen_combo" && lr.native_emitted && lr.oracle.content_id >= 0 && lr.oracle.mod_id >= 0) {
                    mixed_seen.push_back({lr.z_comm, 0, lr.oracle.mod_id, lr.oracle.content_id, true});
                }
            }
            ro_out.cp4_late.uns_j = so17t1av2::evaluate_compositional_decoding(mixed_seen).unseen_joint_acc;
        }
        ro_out.arm_metrics["NATIVE_R_COMM_V2"] = nm;

        // Export Track 1B JSONL packets (NO silent zero shortcut — export actual live pr.z_comm!)
        {
            int silent_count = 0;
            int native_dev_count = 0;
            for (const auto& dr : dev_recs) {
                if (dr.native_emitted && native_dev_count < 40) {
                    ro_out.packets.push_back({r, sd, dr.regime, dr.tick, false, "native_initiated",
                                              dr.z_comm, dr.g_init, dr.history_str, dr.oracle});
                    native_dev_count++;
                }
            }
            auto exp_probe = [&](const std::vector<so17t1av2::TickRecord>& recs, int max_p4, int max_other) {
                std::map<std::string, int> reg_c;
                for (const auto& pr : recs) {
                    if (pr.native_emitted) {
                        bool is_p4 = (pr.regime == "twin_probe" || pr.regime == "unseen_combo");
                        bool is_ni = (pr.regime == "no_input_incubation");
                        int cap = is_p4 ? max_p4 : (is_ni ? max_other : max_other);
                        if (pr.regime == "zero_gap") cap = 15;
                        if (reg_c[pr.regime] < cap) {
                            std::string et = pr.is_no_input ? "no_input_internal"
                                                            : (is_p4 ? "native_initiated" : "sensory_triggered");
                            ro_out.packets.push_back({r, sd, pr.regime, pr.tick, pr.is_no_input, et,
                                                      pr.z_comm, pr.g_init, pr.history_str, pr.oracle});
                            reg_c[pr.regime]++;
                        }
                    } else if (silent_count < 80 &&
                               (pr.oracle.silence_reason == "mundane" || pr.oracle.silence_reason == "habituated" ||
                                pr.oracle.silence_reason == "calm_no_input" || pr.oracle.silence_reason == "aversive_overload") &&
                               (pr.tick % 23 == 0)) {
                        ro_out.packets.push_back({r, sd, pr.regime, pr.tick, pr.is_no_input, "silent_control",
                                                  pr.z_comm, pr.g_init, pr.history_str, pr.oracle});
                        silent_count++;
                    }
                }
            };
            exp_probe(recs_a, 140, 50);
            exp_probe(recs_b, 140, 50);
            exp_probe(recs_c, 20, 20);
            int late_c = 0;
            for (const auto& pr : recs_late) {
                if (pr.native_emitted && (pr.regime == "twin_probe" || pr.regime == "unseen_combo" || pr.regime == "no_input_incubation") && late_c < 30) {
                    ro_out.packets.push_back({r, sd, pr.regime, pr.tick, pr.is_no_input, "late_attach",
                                              pr.z_comm, pr.g_init, pr.history_str, pr.oracle});
                    late_c++;
                }
            }
        }

        // Fixed random projection matrix for non-observer baselines
        auto P_rand = so17t1av2::make_ortho(so17t1av2::D_Z, so17t1av2::D_SP, so17t1av2::splitmix64(sd ^ 0xBAD001ULL));
        auto proj_ctx = [&](const std::vector<float>& sc) {
            std::array<float, so17t1av2::D_Z> z{};
            for (int d = 0; d < so17t1av2::D_Z; ++d) {
                z[d] = so17t1av2::dot_vec(&P_rand[static_cast<size_t>(d) * so17t1av2::D_SP], sc.data(), so17t1av2::D_SP);
            }
            so17t1av2::l2_normalize(z.data(), so17t1av2::D_Z);
            return z;
        };
        std::vector<std::array<float, so17t1av2::D_Z>> z_rand_a(recs_a.size()), z_rand_b(recs_b.size());
        for (size_t i = 0; i < recs_a.size(); ++i) z_rand_a[i] = proj_ctx(recs_a[i].s_core);
        for (size_t i = 0; i < recs_b.size(); ++i) z_rand_b[i] = proj_ctx(recs_b[i].s_core);

        // Baseline 1: Fair Strengthened FIXED_THRESHOLD_ALERT (full access to sig_curr & modulators!)
        {
            std::vector<float> dev_scores;
            int dev_em_cnt = 0;
            for (const auto& dr : dev_recs) {
                dev_scores.push_back(dr.scalar_alert_score);
                if (dr.native_emitted) dev_em_cnt++;
            }
            std::sort(dev_scores.begin(), dev_scores.end());
            double target_rate = std::max(0.05, static_cast<double>(dev_em_cnt) / std::max<size_t>(1, dev_recs.size()));
            size_t qidx = std::min(dev_scores.size() - 1, static_cast<size_t>((1.0 - target_rate) * dev_scores.size()));
            float tau = dev_scores[qidx];

            auto apply_thr = [&](const std::vector<so17t1av2::TickRecord>& recs) {
                std::vector<bool> em(recs.size(), false);
                int ref = 0;
                for (size_t i = 0; i < recs.size(); ++i) {
                    if (ref > 0) { ref--; continue; }
                    if (recs[i].scalar_alert_score > tau) { em[i] = true; ref = 4; }
                }
                return em;
            };
            ro_out.arm_metrics["FIXED_THRESHOLD_ALERT"] =
                so17t1av2::score_arm_from_flags(recs_a, recs_b, recs_c,
                                                apply_thr(recs_a), apply_thr(recs_b), apply_thr(recs_c),
                                                z_rand_a, z_rand_b, sd);
        }

        // Baseline 2: RATE_MATCHED_PERIODIC
        {
            int tot_ticks = static_cast<int>(recs_a.size() + recs_b.size());
            int tot_em = 0;
            for (bool b : em_a) if (b) tot_em++;
            for (bool b : em_b) if (b) tot_em++;
            int period = std::max(5, tot_ticks / std::max(1, tot_em));
            auto apply_per = [&](size_t n, int off) {
                std::vector<bool> em(n, false);
                for (size_t i = static_cast<size_t>(off); i < n; i += static_cast<size_t>(period)) em[i] = true;
                return em;
            };
            ro_out.arm_metrics["RATE_MATCHED_PERIODIC"] =
                so17t1av2::score_arm_from_flags(recs_a, recs_b, recs_c,
                                                apply_per(recs_a.size(), 2), apply_per(recs_b.size(), 5), apply_per(recs_c.size(), 3),
                                                z_rand_a, z_rand_b, sd);
        }

        // Baseline 3: RATE_MATCHED_RANDOM
        {
            double p_rate = static_cast<double>(nm.total_emits) /
                            static_cast<double>(recs_a.size() + recs_b.size() + recs_c.size());
            std::mt19937_64 rrng(so17t1av2::splitmix64(sd ^ 0xA11D00ULL));
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            auto apply_rnd = [&](size_t n) {
                std::vector<bool> em(n, false);
                for (size_t i = 0; i < n; ++i) if (ud(rrng) < p_rate) em[i] = true;
                return em;
            };
            ro_out.arm_metrics["RATE_MATCHED_RANDOM"] =
                so17t1av2::score_arm_from_flags(recs_a, recs_b, recs_c,
                                                apply_rnd(recs_a.size()), apply_rnd(recs_b.size()), apply_rnd(recs_c.size()),
                                                z_rand_a, z_rand_b, sd);
        }

        // Baseline 4 & 5: WHOLE_STATE_LINEAR_OBSERVER & WHOLE_STATE_BILINEAR_OBSERVER
        {
            auto Q_proj = so17t1av2::make_ortho(so17t1av2::D_Z, 10, so17t1av2::splitmix64(sd ^ 0x0B5E4ULL));
            auto run_observer = [&](bool bilinear) {
                std::vector<std::vector<float>> X_tr, Y_tr;
                for (const auto& dr : dev_recs) {
                    if (dr.oracle.is_unseen_combo) continue;
                    const auto& fv = bilinear ? dr.s_bilin : dr.s_core;
                    std::vector<float> xv = fv;
                    xv.push_back(1.0f);
                    std::vector<float> yv(10, 0.0f);
                    yv[0] = dr.oracle.should_speak ? 1.0f : 0.0f;
                    if (dr.oracle.history_id >= 0 && dr.oracle.history_id < so17t1av2::N_HIST) yv[1 + dr.oracle.history_id] = 1.0f;
                    if (dr.oracle.mod_id >= 0 && dr.oracle.mod_id < so17t1av2::N_MOD) yv[3 + dr.oracle.mod_id] = 1.0f;
                    if (dr.oracle.content_id >= 0 && dr.oracle.content_id < so17t1av2::N_CONT) yv[6 + dr.oracle.content_id] = 1.0f;
                    X_tr.push_back(std::move(xv));
                    Y_tr.push_back(std::move(yv));
                }
                auto W = so17t1av2::solve_ridge_multi(X_tr, Y_tr, bilinear ? 4.0 : 2.0);
                int fd = static_cast<int>(X_tr[0].size());

                auto eval_rec = [&](const std::vector<so17t1av2::TickRecord>& recs,
                                    std::vector<bool>& em_out,
                                    std::vector<std::array<float, so17t1av2::D_Z>>& z_out) {
                    em_out.assign(recs.size(), false);
                    z_out.resize(recs.size());
                    int ref = 0;
                    for (size_t i = 0; i < recs.size(); ++i) {
                        const auto& fv = bilinear ? recs[i].s_bilin : recs[i].s_core;
                        std::array<double, 10> pred{};
                        for (int j = 0; j < fd - 1; ++j) {
                            double v = fv[j];
                            if (std::abs(v) < 1e-10) continue;
                            for (int o = 0; o < 10; ++o) pred[o] += v * W[static_cast<size_t>(j) * 10 + o];
                        }
                        for (int o = 0; o < 10; ++o) pred[o] += W[static_cast<size_t>(fd - 1) * 10 + o];
                        if (ref > 0) { ref--; }
                        else if (pred[0] > 0.45) { em_out[i] = true; ref = 4; }
                        for (int d = 0; d < so17t1av2::D_Z; ++d) {
                            double s = 0.0;
                            for (int o = 0; o < 10; ++o) s += pred[o] * Q_proj[static_cast<size_t>(d) * 10 + o];
                            z_out[i][d] = static_cast<float>(s);
                        }
                        so17t1av2::l2_normalize(z_out[i].data(), so17t1av2::D_Z);
                    }
                };
                std::vector<bool> ea, eb, ec;
                std::vector<std::array<float, so17t1av2::D_Z>> oa, ob, oc;
                eval_rec(recs_a, ea, oa);
                eval_rec(recs_b, eb, ob);
                eval_rec(recs_c, ec, oc);
                return so17t1av2::score_arm_from_flags(recs_a, recs_b, recs_c, ea, eb, ec, oa, ob, sd);
            };
            ro_out.arm_metrics["WHOLE_STATE_LINEAR_OBSERVER"] = run_observer(false);
            ro_out.arm_metrics["WHOLE_STATE_BILINEAR_OBSERVER"] = run_observer(true);
        }

        ro_out.recs_a = std::move(recs_a);
        ro_out.recs_b = std::move(recs_b);
        ro_out.recs_c = std::move(recs_c);
    };

    // Launch M5 Pro parallel workers across n_roots
    {
        std::vector<std::thread> workers;
        for (int th = 0; th < eff_threads; ++th) {
            workers.emplace_back([&]() {
                while (true) {
                    int r = next_root.fetch_add(1);
                    if (r >= n_roots) break;
                    run_one_root(r);
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    int ckpt_exact_roots = 0;
    double ckpt_max_abs_diff = 0.0;
    std::map<std::string, std::vector<so17t1av2::ArmRootMetrics>> all_res;
    std::vector<so17t1av2::PacketOut> exported_packets;
    std::vector<so17t1av2::ChronicleRecord> all_chronicle;
    std::vector<double> deep_rest_quiet_all;
    for (int r = 0; r < n_roots; ++r) {
        if (root_outputs[r].ckpt_ok) ckpt_exact_roots++;
        ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, root_outputs[r].ckpt_diff);
        deep_rest_quiet_all.push_back(root_outputs[r].deep_rest_quiet_rate);
        for (const auto& kv : root_outputs[r].arm_metrics) {
            all_res[kv.first].push_back(kv.second);
        }
        exported_packets.insert(exported_packets.end(), root_outputs[r].packets.begin(), root_outputs[r].packets.end());
        all_chronicle.insert(all_chronicle.end(), root_outputs[r].chronicle.begin(), root_outputs[r].chronicle.end());
    }

    // YOKED_TIMING
    for (int r = 0; r < n_roots; ++r) {
        int partner = (r + 1) % n_roots;
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        auto P_rand = so17t1av2::make_ortho(so17t1av2::D_Z, so17t1av2::D_SP, so17t1av2::splitmix64(sd ^ 0xBAD001ULL));
        auto proj_ctx = [&](const std::vector<float>& sc) {
            std::array<float, so17t1av2::D_Z> z{};
            for (int d = 0; d < so17t1av2::D_Z; ++d) {
                z[d] = so17t1av2::dot_vec(&P_rand[static_cast<size_t>(d) * so17t1av2::D_SP], sc.data(), so17t1av2::D_SP);
            }
            so17t1av2::l2_normalize(z.data(), so17t1av2::D_Z);
            return z;
        };
        const auto& rc = root_outputs[r];
        const auto& rp = root_outputs[partner];
        std::vector<std::array<float, so17t1av2::D_Z>> za(rc.recs_a.size()), zb(rc.recs_b.size());
        for (size_t i = 0; i < rc.recs_a.size(); ++i) za[i] = proj_ctx(rc.recs_a[i].s_core);
        for (size_t i = 0; i < rc.recs_b.size(); ++i) zb[i] = proj_ctx(rc.recs_b[i].s_core);
        all_res["YOKED_TIMING"].push_back(
            so17t1av2::score_arm_from_flags(rc.recs_a, rc.recs_b, rc.recs_c,
                                            rp.em_a, rp.em_b, rp.em_c, za, zb, sd));
    }

    if (!packets_path.empty()) {
        auto pp = std::filesystem::path(packets_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream pfs(packets_path);
        pfs << std::fixed << std::setprecision(5);
        for (const auto& p : exported_packets) {
            pfs << "{\"root_id\":" << p.root_id
                << ",\"seed\":" << p.seed
                << ",\"regime\":\"" << p.regime << "\""
                << ",\"tick\":" << p.tick
                << ",\"is_no_input\":" << (p.is_no_input ? "true" : "false")
                << ",\"event_type\":\"" << p.event_type << "\""
                << ",\"z_comm\":[";
            for (int d = 0; d < so17t1av2::D_Z; ++d) {
                pfs << p.z_comm[d] << (d + 1 < so17t1av2::D_Z ? "," : "");
            }
            pfs << "],\"g_init\":" << p.g_init
                << ",\"history_id\":\"" << p.history_id << "\""
                << ",\"eval_oracle\":{\"content_id\":" << p.eval_oracle.content_id
                << ",\"mod_id\":" << p.eval_oracle.mod_id
                << ",\"history_id\":" << p.eval_oracle.history_id
                << ",\"is_unseen_combo\":" << (p.eval_oracle.is_unseen_combo ? "true" : "false")
                << ",\"should_speak\":" << (p.eval_oracle.should_speak ? "true" : "false")
                << ",\"silence_reason\":\"" << p.eval_oracle.silence_reason << "\""
                << ",\"twin_pair_id\":" << p.eval_oracle.twin_pair_id << "}}\n";
        }
    }

    if (!chronicle_path.empty()) {
        auto pp = std::filesystem::path(chronicle_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream cfs(chronicle_path);
        cfs << std::fixed << std::setprecision(5);
        for (const auto& c : all_chronicle) {
            cfs << "{\"root_id\":" << c.root_id
                << ",\"seed\":" << c.seed
                << ",\"tick\":" << c.tick
                << ",\"wall_ms\":" << c.wall_ms
                << ",\"epoch\":\"" << c.epoch << "\""
                << ",\"regime\":\"" << c.regime << "\""
                << ",\"is_no_input\":" << (c.is_no_input ? "true" : "false")
                << ",\"event_type\":\"" << c.event_type << "\""
                << ",\"g_init\":" << c.g_init
                << ",\"chosen_silence_reason_if_silent\":\"" << c.chosen_silence_reason_if_silent << "\""
                << ",\"history_id\":\"" << c.history_id << "\""
                << ",\"z_comm\":[";
            for (int d = 0; d < so17t1av2::D_Z; ++d) {
                cfs << c.z_comm[d] << (d + 1 < so17t1av2::D_Z ? "," : "");
            }
            cfs << "]}\n";
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    double drq_m = 1.0, drq_s = 0.0;
    mean_sd(deep_rest_quiet_all, drq_m, drq_s);

    std::printf("\nSO-17 Track 1A Longitudinal | Seeds=%llu..%llu (n=%d, threads=%d, T=%d) | OS-Ckpt=%d/%d (diff=%.1e) | Packets=%zu | Chronicle=%zu | %.2fs\n",
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots,
                eff_threads, tl.t_total, ckpt_exact_roots, n_roots, ckpt_max_abs_diff,
                exported_packets.size(), all_chronicle.size(), elapsed_s);
    std::printf("%-29s | %6s %6s %6s %6s | %6s %6s %6s %6s | %6s %6s %6s %6s | %6s %6s\n",
                "ARM", "SENS", "MUND_Q", "HAB_Q", "AV_Q", "NOIN_S", "NOIN_F", "RATIO", "SPEC_I",
                "UNS_H", "UNS_M", "UNS_C", "UNS_J", "TW_IDV", "TW_CD");
    std::printf("%s\n", std::string(141, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO17_T1A_LONGITUDINAL_SEALED\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"t_total\": " << tl.t_total << ",\n  \"t_scale\": " << t_scale << ",\n";
    js << "  \"threads\": " << eff_threads << ",\n  \"runtime_sec\": " << elapsed_s << ",\n";
    js << "  \"worker_hours\": " << (elapsed_s * eff_threads / 3600.0) << ",\n";
    js << "  \"ckpt_os_exact_roots\": " << ckpt_exact_roots << ",\n";
    js << "  \"ckpt_os_max_abs_diff\": " << ckpt_max_abs_diff << ",\n";
    js << "  \"exported_packets\": " << exported_packets.size() << ",\n";
    js << "  \"exported_chronicle_rows\": " << all_chronicle.size() << ",\n";
    js << "  \"epoch3_deep_rest_quiet_mean\": " << drq_m << ",\n";
    js << "  \"epoch3_deep_rest_quiet_sd\": " << drq_s << ",\n";
    js << "  \"arms\": {\n";

    for (size_t ai = 0; ai < arm_names.size(); ++ai) {
        const auto& an = arm_names[ai];
        const auto& res = all_res[an];
        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };
        double se_m, se_s, mq_m, mq_s, hq_m, hq_s, aq_m, aq_s;
        double ns_m, ns_s, nf_m, nf_s, nr_m, nr_s, sp_m, sp_s;
        double uh_m, uh_s, um_m, um_s, uc_m, uc_s, uj_m, uj_s;
        double id_m, id_s, cd_m, cd_s, tx_m, tx_s, sh_m, sh_s, pf_m, pf_s, ab_m, ab_s;
        double lns_m, lns_s, lnf_m, lnf_s, lha_m, lha_s, lcr_m, lcr_s, lde_m, lde_s;

        mean_sd(ext([](const auto& x){ return x.sens_trig_rate; }), se_m, se_s);
        mean_sd(ext([](const auto& x){ return x.mundane_quiet_rate; }), mq_m, mq_s);
        mean_sd(ext([](const auto& x){ return x.hab_repeat_quiet_rate; }), hq_m, hq_s);
        mean_sd(ext([](const auto& x){ return x.aversive_quiet_rate; }), aq_m, aq_s);
        mean_sd(ext([](const auto& x){ return x.no_input_sig_rate; }), ns_m, ns_s);
        mean_sd(ext([](const auto& x){ return x.no_input_calm_fa_rate; }), nf_m, nf_s);
        mean_sd(ext([](const auto& x){ return x.no_input_ratio; }), nr_m, nr_s);
        mean_sd(ext([](const auto& x){ return x.init_specificity; }), sp_m, sp_s);
        mean_sd(ext([](const auto& x){ return x.unseen_hist_acc; }), uh_m, uh_s);
        mean_sd(ext([](const auto& x){ return x.unseen_mod_acc; }), um_m, um_s);
        mean_sd(ext([](const auto& x){ return x.unseen_cont_acc; }), uc_m, uc_s);
        mean_sd(ext([](const auto& x){ return x.unseen_joint_acc; }), uj_m, uj_s);
        mean_sd(ext([](const auto& x){ return x.same_input_init_div; }), id_m, id_s);
        mean_sd(ext([](const auto& x){ return x.same_input_z_cos_dist; }), cd_m, cd_s);
        mean_sd(ext([](const auto& x){ return x.causal_state_tx_flip; }), tx_m, tx_s);
        mean_sd(ext([](const auto& x){ return x.causal_state_sham_flip; }), sh_m, sh_s);
        mean_sd(ext([](const auto& x){ return x.causal_packet_tx_fidelity; }), pf_m, pf_s);
        mean_sd(ext([](const auto& x){ return x.ablate_core_retention; }), ab_m, ab_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_noin_s; }), lns_m, lns_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_noin_f; }), lnf_m, lnf_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_hist_align; }), lha_m, lha_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_core_retention; }), lcr_m, lcr_s);
        mean_sd(ext([](const auto& x){ return static_cast<double>(x.late_attach_detached_emits); }), lde_m, lde_s);

        double agg_ratio = ns_m / std::max(0.0001, nf_m);
        std::printf("%-29s | %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f %5.2fx %6.3f | %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f\n",
                    an.c_str(), se_m, mq_m, hq_m, aq_m, ns_m, nf_m, agg_ratio, sp_m,
                    uh_m, um_m, uc_m, uj_m, id_m, cd_m);

        js << "    \"" << an << "\": {\n";
        js << "      \"sens_trig_rate_mean\": " << se_m << ", \"sens_trig_rate_sd\": " << se_s << ",\n";
        js << "      \"mundane_quiet_rate_mean\": " << mq_m << ", \"mundane_quiet_rate_sd\": " << mq_s << ",\n";
        js << "      \"hab_repeat_quiet_rate_mean\": " << hq_m << ", \"hab_repeat_quiet_rate_sd\": " << hq_s << ",\n";
        js << "      \"aversive_quiet_rate_mean\": " << aq_m << ", \"aversive_quiet_rate_sd\": " << aq_s << ",\n";
        js << "      \"no_input_sig_rate_mean\": " << ns_m << ", \"no_input_sig_rate_sd\": " << ns_s << ",\n";
        js << "      \"no_input_calm_fa_rate_mean\": " << nf_m << ", \"no_input_calm_fa_rate_sd\": " << nf_s << ",\n";
        js << "      \"no_input_agg_ratio\": " << agg_ratio << ",\n";
        js << "      \"no_input_ratio_mean\": " << nr_m << ", \"no_input_ratio_sd\": " << nr_s << ",\n";
        js << "      \"init_specificity_mean\": " << sp_m << ", \"init_specificity_sd\": " << sp_s << ",\n";
        js << "      \"unseen_hist_acc_mean\": " << uh_m << ", \"unseen_hist_acc_sd\": " << uh_s << ",\n";
        js << "      \"unseen_mod_acc_mean\": " << um_m << ", \"unseen_mod_acc_sd\": " << um_s << ",\n";
        js << "      \"unseen_cont_acc_mean\": " << uc_m << ", \"unseen_cont_acc_sd\": " << uc_s << ",\n";
        js << "      \"unseen_joint_acc_mean\": " << uj_m << ", \"unseen_joint_acc_sd\": " << uj_s << ",\n";
        js << "      \"same_input_init_div_mean\": " << id_m << ", \"same_input_init_div_sd\": " << id_s << ",\n";
        js << "      \"same_input_z_cos_dist_mean\": " << cd_m << ", \"same_input_z_cos_dist_sd\": " << cd_s << ",\n";
        js << "      \"causal_state_tx_flip_mean\": " << tx_m << ", \"causal_state_tx_flip_sd\": " << tx_s << ",\n";
        js << "      \"causal_state_sham_flip_mean\": " << sh_m << ", \"causal_state_sham_flip_sd\": " << sh_s << ",\n";
        js << "      \"causal_packet_tx_fidelity_mean\": " << pf_m << ", \"causal_packet_tx_fidelity_sd\": " << pf_s << ",\n";
        js << "      \"ablate_core_retention_mean\": " << ab_m << ", \"ablate_core_retention_sd\": " << ab_s << ",\n";
        js << "      \"late_attach_detached_emits_mean\": " << lde_m << ",\n";
        js << "      \"late_attach_noin_s_mean\": " << lns_m << ", \"late_attach_noin_f_mean\": " << lnf_m << ",\n";
        js << "      \"late_attach_hist_align_mean\": " << lha_m << ", \"late_attach_hist_align_sd\": " << lha_s << ",\n";
        js << "      \"late_attach_core_retention_mean\": " << lcr_m << ", \"late_attach_core_retention_sd\": " << lcr_s << "\n";
        js << "    }" << (ai + 1 < arm_names.size() ? "," : "") << "\n";
    }
    js << "  },\n";
    // Add LATE_ATTACH trajectory across CP1..CP4
    auto summarize_snaps = [&](const std::string& label, auto getter) {
        std::vector<double> cr, ha, ns, nf, uj, de;
        for (int r = 0; r < n_roots; ++r) {
            auto s = getter(root_outputs[r]);
            cr.push_back(s.core_ret);
            ha.push_back(s.hist_align);
            ns.push_back(s.noin_s);
            nf.push_back(s.noin_f);
            uj.push_back(s.uns_j);
            de.push_back(static_cast<double>(s.detached_emits));
        }
        double cr_m, cr_s, ha_m, ha_s, ns_m, ns_s, nf_m, nf_s, uj_m, uj_s, de_m, de_s;
        mean_sd(cr, cr_m, cr_s); mean_sd(ha, ha_m, ha_s);
        mean_sd(ns, ns_m, ns_s); mean_sd(nf, nf_m, nf_s);
        mean_sd(uj, uj_m, uj_s); mean_sd(de, de_m, de_s);
        std::printf("  %-14s: DetEm=%.1f CoreRet=%.3f HistAlign=%.3f NOIN=%.3f/%.3f UNS_J=%.3f\n",
                    label.c_str(), de_m, cr_m, ha_m, ns_m, nf_m, uj_m);
        js << "    \"" << label << "\": {\n";
        js << "      \"detached_emits_mean\": " << de_m << ",\n";
        js << "      \"core_ret_mean\": " << cr_m << ", \"core_ret_sd\": " << cr_s << ",\n";
        js << "      \"hist_align_mean\": " << ha_m << ", \"hist_align_sd\": " << ha_s << ",\n";
        js << "      \"noin_s_mean\": " << ns_m << ", \"noin_f_mean\": " << nf_m << ",\n";
        js << "      \"uns_j_mean\": " << uj_m << ", \"uns_j_sd\": " << uj_s << "\n    }";
    };

    std::printf("\nLATE_ATTACH Organ-Free -> Post-Attachment Accommodation Trajectory:\n");
    js << "  \"late_attach_trajectory\": {\n";
    summarize_snaps("CP1_E1_ATTACH", [](const RootOutput& o){ return o.cp1_attach; });
    js << ",\n";
    summarize_snaps("CP2_E2_MID", [](const RootOutput& o){ return o.cp2_mid; });
    js << ",\n";
    summarize_snaps("CP3_E2_END", [](const RootOutput& o){ return o.cp3_end; });
    js << ",\n";
    summarize_snaps("CP4_LATE_LIFE", [](const RootOutput& o){ return o.cp4_late; });
    js << "\n  }\n}\n";

    // Print causal + deep rest summary for NATIVE_R_COMM_V2
    {
        const auto& nv = all_res["NATIVE_R_COMM_V2"];
        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : nv) v.push_back(fn(x));
            return v;
        };
        double tx_m, tx_s, sh_m, sh_s, pf_m, pf_s, ab_m, ab_s, lha_m, lha_s, lcr_m, lcr_s, lns_m, lns_s, lnf_m, lnf_s;
        mean_sd(ext([](const auto& x){ return x.causal_state_tx_flip; }), tx_m, tx_s);
        mean_sd(ext([](const auto& x){ return x.causal_state_sham_flip; }), sh_m, sh_s);
        mean_sd(ext([](const auto& x){ return x.causal_packet_tx_fidelity; }), pf_m, pf_s);
        mean_sd(ext([](const auto& x){ return x.ablate_core_retention; }), ab_m, ab_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_hist_align; }), lha_m, lha_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_core_retention; }), lcr_m, lcr_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_noin_s; }), lns_m, lns_s);
        mean_sd(ext([](const auto& x){ return x.late_attach_noin_f; }), lnf_m, lnf_s);
        std::printf("\nCausal & Epoch-3 Quiet Summary (NATIVE_R_COMM_V2):\n");
        std::printf("  Transplant Flip=%.3f vs Sham=%.3f (%.1fx selectivity) | Packet Swap=%.3f | Ablate Core Ret=%.3f\n",
                    tx_m, sh_m, tx_m / std::max(0.001, sh_m), pf_m, ab_m);
        std::printf("  Epoch3 Deep-Rest Quiet=%.4f (sd=%.4f) | CP4 Late-Attach: CoreRet=%.3f TwinA HistAlign=%.3f NOIN=%.3f/%.3f\n",
                    drq_m, drq_s, lcr_m, lha_m, lns_m, lnf_m);
    }

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved summary JSON to %s\n", out_path.c_str());
    }
    if (!packets_path.empty()) std::printf("Saved packets JSONL to %s\n", packets_path.c_str());
    if (!chronicle_path.empty()) std::printf("Saved chronicle JSONL to %s\n", chronicle_path.c_str());
    return 0;
}
