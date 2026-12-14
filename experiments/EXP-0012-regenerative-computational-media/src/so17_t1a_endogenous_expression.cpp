// EXP-0012 SO-17 Track 1A (Phase-1 Discovery Diagnostic):
// Endogenous Expressive Continuum — Native Initiation, No-Input Incubation,
// Compositional Continuous Trajectory z_comm (R^32), Same-Input/Diff-History
// Twin Forks, OS-Process Checkpointing, Strong Observers & Causal Interventions.
//
// Build (M5 Pro CPU):
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
//     src/so17_t1a_endogenous_expression.cpp -o build/so17_t1a_endogenous_expression
//
// Run (Discovery seeds ONLY: 226001..226008, n=8):
//   ./build/so17_t1a_endogenous_expression --seed-start 226001 --n-roots 8 \
//     --out results/so17_t1a_diag_summary.json \
//     --packets results/so17_t1a_diag_packets.jsonl

#include <algorithm>
#include <array>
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
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so17t1a {

constexpr int D_IN = 64;
constexpr int GRID_W = 16;
constexpr int D_SP = GRID_W * GRID_W; // 256
constexpr int GRID_I = 8;
constexpr int N_INH = GRID_I * GRID_I; // 64

constexpr int D_DEEP = 128;
constexpr int N_DINH = 32;

constexpr int CGRID_W = 12;
constexpr int D_COMM = CGRID_W * CGRID_W; // 144
constexpr int CGRID_I = 6;
constexpr int N_CINH = CGRID_I * CGRID_I; // 36
constexpr int RF_FAN_S = 36;
constexpr int RF_FAN_D = 16;

constexpr int D_MOT = 16;
constexpr int D_Z = 32; // [u_early(16), u_late(16)]

constexpr int N_CONT = 4;
constexpr int N_MOD = 3;
constexpr int N_HIST = 2;

// Timeline (NO phase flags exposed to agents!)
constexpr int T_DEV = 1600;
constexpr int T_FORK_END = 2100;
constexpr int T_P1_END = 2400; // Sensory vs Mundane
constexpr int T_P2_END = 2560; // Habituation repeat
constexpr int T_P3_END = 2800; // Genuine zero-input incubation
constexpr int T_P4_END = 3200; // Same-input / unseen combos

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
// Ridge Regression Solver (Cholesky / Gauss-Jordan) for Fair Observers & Eval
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

    // Augmented Gauss-Jordan elimination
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
    return invB; // [d x k]
}

// ============================================================================
// World & Eval Oracle (NEVER passed to any agent!)
// ============================================================================
static bool is_seen_combo(int m, int c) {
    // Hold out 3 combinations: (0,3), (1,0), (2,1)
    if (m == 0 && c == 3) return false;
    if (m == 1 && c == 0) return false;
    if (m == 2 && c == 1) return false;
    return true;
}

struct SensoryWorld {
    // 0..3: P_c (contents); 4..6: P_m (modulations); 7..10: Q_c (2-hop cues)
    // 11: P_calm; 12: P_out_inq; 13: P_out_calm; 14..15: P_hist (2 historical contexts); 16..31: B_sig (16 partner echo dirs)
    static constexpr int N_ORTHO = 4 + 3 + 4 + 1 + 2 + 2 + D_MOT; // 32 < 64
    std::vector<float> basis;
    int twin_a_sig_pair = 0; // 0: {0,2} significant for Twin A; 1: {1,3} significant for Twin A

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
        // hist_id 0 = Twin A, hist_id 1 = Twin B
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
        float w_c = 0.62f;
        float w_m = 0.60f;
        for (int d = 0; d < D_IN; ++d) x[d] = w_c * pc[d] + w_m * pm[d] + nd(rng);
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
                // Blend early+late motor trajectory into partner acoustic feedback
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
// Core Continuing Medium + Local Plastic Expressive Region R_comm
// ============================================================================
struct StepResult {
    bool emitted = false;
    float g_init = 0.0f;
    std::array<float, D_Z> z_comm{};
};

struct ExpressiveContinuum {
    // Topology
    std::vector<std::vector<std::pair<int, float>>> ei_ctx, ie_ctx;
    std::vector<std::vector<std::pair<int, float>>> ei_comm, ie_comm;
    std::vector<int> rf_s_idx; // [D_COMM * RF_FAN_S]
    std::vector<int> rf_d_idx; // [D_COMM * RF_FAN_D]

    // S_ctx (16x16 = 256)
    std::vector<float> W_in;     // [D_SP * D_IN]
    std::vector<float> W_gen;    // [D_IN * D_SP]
    std::vector<float> W_attr_s; // [D_SP * D_SP] (within-pattern attractor)
    std::vector<float> W_rec_s;  // [D_SP * D_SP] (Cue -> Content associative transitions)
    std::vector<float> r_ctx, r_ctx_p, r_ctx_trace, r_ctx_ema, b_ctx, theta_ctx;

    // R_deep (128)
    std::vector<float> W_sd;     // [D_DEEP * D_SP]
    std::vector<float> W_dd;     // [D_DEEP * D_DEEP]
    std::vector<float> w_sig;    // [D_DEEP] learned significance / unresolved inquiry
    std::vector<float> r_deep, r_deep_p, r_deep_trace, b_deep, theta_deep;

    // 4D functional modulators
    float m_vig = 0.0f; // epistemic vigilance / conflict / silent reactivation
    float m_cur = 0.0f; // contingent inquiry / learning progress
    float m_sat = 0.0f; // repetition habituation
    float m_avr = 0.0f; // aversive / overload suppression
    float sig_curr = 0.0f;
    float sens_surp = 0.0f;

    // Local plastic expressive region R_comm (8x8 = 64)
    std::vector<float> W_cs_slow, W_cs_fast; // [D_COMM * RF_FAN_S]
    std::vector<float> W_cd_slow, W_cd_fast; // [D_COMM * RF_FAN_D]
    std::vector<float> W_c_attr;             // [D_COMM * D_COMM]
    std::vector<float> W_emit;               // [D_Z * D_COMM] (first 16 rows: early trajectory; last 16 rows: settled trajectory)
    std::vector<float> G_mod;                // [D_COMM * 4] heterogeneous receptor affinities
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

    // Ablation / intervention flags (NOT phase flags!)
    bool ablate_r_comm_gate = false;

    std::mt19937_64 rng;

    explicit ExpressiveContinuum(uint64_t seed)
        : rng(splitmix64(seed ^ 0x5017A1ULL)) {
        build_toroidal_ei(GRID_W, GRID_I, ei_ctx, ie_ctx);
        build_toroidal_ei(CGRID_W, CGRID_I, ei_comm, ie_comm);

        std::mt19937_64 wr(splitmix64(seed ^ 0x5017B2ULL));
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
        b_ctx.assign(D_SP, 0.0f);
        theta_ctx.assign(D_SP, 0.22f);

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
        b_deep.assign(D_DEEP, 0.0f);
        theta_deep.assign(D_DEEP, 0.18f);

        // Localized sparse RFs into S_ctx and R_deep (7x7 local patch -> 48/49 units)
        rf_s_idx.resize(static_cast<size_t>(D_COMM) * RF_FAN_S);
        rf_d_idx.resize(static_cast<size_t>(D_COMM) * RF_FAN_D);
        for (int cy = 0; cy < CGRID_W; ++cy) {
            for (int cx = 0; cx < CGRID_W; ++cx) {
                int ci = cy * CGRID_W + cx;
                int sy0 = (cy * GRID_W) / CGRID_W;
                int sx0 = (cx * GRID_W) / CGRID_W;
                std::vector<int> pool_s;
                for (int dy = -3; dy <= 3; ++dy) {
                    for (int dx = -3; dx <= 3; ++dx) {
                        pool_s.push_back(((sy0 + dy + GRID_W) % GRID_W) * GRID_W + ((sx0 + dx + GRID_W) % GRID_W));
                    }
                }
                std::shuffle(pool_s.begin(), pool_s.end(), wr);
                for (int k = 0; k < RF_FAN_S; ++k) rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S + k] = pool_s[k];

                std::vector<int> pool_d(D_DEEP);
                std::iota(pool_d.begin(), pool_d.end(), 0);
                std::shuffle(pool_d.begin(), pool_d.end(), wr);
                for (int k = 0; k < RF_FAN_D; ++k) rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D + k] = pool_d[k];
            }
        }

        std::normal_distribution<float> nd_sm(0.0f, 0.22f);
        W_cs_slow.resize(static_cast<size_t>(D_COMM) * RF_FAN_S);
        W_cs_fast.assign(static_cast<size_t>(D_COMM) * RF_FAN_S, 0.0f);
        for (float& w : W_cs_slow) w = nd_sm(wr);

        W_cd_slow.resize(static_cast<size_t>(D_COMM) * RF_FAN_D);
        W_cd_fast.assign(static_cast<size_t>(D_COMM) * RF_FAN_D, 0.0f);
        for (float& w : W_cd_slow) w = nd_sm(wr);

        W_c_attr.assign(static_cast<size_t>(D_COMM) * D_COMM, 0.0f);

        W_emit.resize(static_cast<size_t>(D_Z) * D_COMM);
        for (int c = 0; c < D_COMM; ++c) {
            for (int m = 0; m < D_Z; ++m) W_emit[static_cast<size_t>(m) * D_COMM + c] = nd(wr);
            double ns = 1e-12;
            for (int m = 0; m < D_Z; ++m) {
                double v = W_emit[static_cast<size_t>(m) * D_COMM + c];
                ns += v * v;
            }
            float inv = 0.45f / static_cast<float>(std::sqrt(ns));
            for (int m = 0; m < D_Z; ++m) W_emit[static_cast<size_t>(m) * D_COMM + c] *= inv;
        }

        G_mod.resize(static_cast<size_t>(D_COMM) * 4);
        for (int c = 0; c < D_COMM; ++c) {
            for (int k = 0; k < 4; ++k) G_mod[static_cast<size_t>(c) * 4 + k] = nd(wr);
            l2_normalize(&G_mod[static_cast<size_t>(c) * 4], 4);
        }

        W_eff_pred.assign(static_cast<size_t>(D_IN) * D_MOT, 0.0f);
        r_comm.assign(D_COMM, 0.0f);
        r_comm_early.assign(D_COMM, 0.0f);
        r_comm_p.assign(D_COMM, 0.0f);
        b_comm.assign(D_COMM, 0.0f);
        theta_comm.assign(D_COMM, 0.07f);
        e_expr.assign(D_COMM, 0.0f);
        e_eff_r.assign(D_COMM, 0.0f);
        e_eff_u.fill(0.0f);
        r_ctx_eff.assign(D_SP, 0.0f);
        r_deep_eff.assign(D_DEEP, 0.0f);
    }

    static void build_toroidal_ei(int grid_w, int grid_i,
                                  std::vector<std::vector<std::pair<int, float>>>& ei,
                                  std::vector<std::vector<std::pair<int, float>>>& ie) {
        int n_e = grid_w * grid_w;
        int n_i = grid_i * grid_i;
        ei.assign(n_i, {});
        ie.assign(n_e, {});
        auto wdist = [](int a, int b, int W) {
            int d = std::abs(a - b);
            return std::min(d, W - d);
        };
        for (int iy = 0; iy < grid_i; ++iy) {
            for (int ix = 0; ix < grid_i; ++ix) {
                int k = iy * grid_i + ix;
                int cy = iy * 2, cx = ix * 2;
                double wsum = 0.0;
                std::vector<std::pair<int, float>> tmp;
                for (int ey = 0; ey < grid_w; ++ey) {
                    int dy = wdist(ey, cy, grid_w);
                    if (dy > 3) continue;
                    for (int ex = 0; ex < grid_w; ++ex) {
                        int dx = wdist(ex, cx, grid_w);
                        if (dx > 3) continue;
                        float d2 = static_cast<float>(dx * dx + dy * dy);
                        float w = std::exp(-d2 / (2.0f * 1.4f * 1.4f)) + 0.20f * std::exp(-d2 / (2.0f * 2.8f * 2.8f));
                        tmp.push_back({ey * grid_w + ex, w});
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

    static void settle_local_ei(int n_e, int n_i,
                                const std::vector<std::vector<std::pair<int, float>>>& ei,
                                const std::vector<std::vector<std::pair<int, float>>>& ie,
                                const std::vector<float>& W_a,
                                const std::vector<float>& b_ad,
                                const std::vector<float>& th,
                                const std::vector<float>& h_base,
                                std::vector<float>& r_out,
                                int n_iters,
                                std::vector<float>* r_early_out = nullptr,
                                float global_inh_w = 7.20f,
                                bool smooth_div = false) {
        std::vector<float> r(n_e, 0.0f);
        for (int i = 0; i < n_e; ++i) {
            float pos = std::max(0.0f, h_base[i] - th[i]);
            r[i] = smooth_div ? (pos / (0.55f + pos)) : ((pos * pos) / (0.14f + pos * pos));
        }
        if (r_early_out) *r_early_out = r;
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
                const float* wa = &W_a[static_cast<size_t>(i) * n_e];
                for (int j = 0; j < n_e; ++j) {
                    if (r[j] > 1e-4f) attr_s += static_cast<double>(wa[j]) * r[j];
                }
                float fg = std::max(0.15f, 1.0f - 0.48f * b_ad[i]);
                float u = h_base[i] + 0.60f * fg * static_cast<float>(attr_s) - th[i] - (smooth_div ? 0.65f : 1.35f) * inh;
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
        r_out = std::move(r);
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

    // Read-only probe of R_comm settling -> z_comm (32D trajectory integration over early onset + settled attractor)
    std::array<float, D_Z> compute_z_from_rcomm(const std::vector<float>& rc_early,
                                                const std::vector<float>& rc_late) const {
        double me = 0.0, ml = 0.0;
        for (int c = 0; c < D_COMM; ++c) { me += rc_early[c]; ml += rc_late[c]; }
        me /= D_COMM; ml /= D_COMM;
        std::array<float, D_Z> z{};
        for (int d = 0; d < D_Z; ++d) {
            double s = 0.0;
            const float* we = &W_emit[static_cast<size_t>(d) * D_COMM];
            for (int c = 0; c < D_COMM; ++c) {
                double r_traj = 0.65 * (rc_early[c] - me) + 0.35 * (rc_late[c] - ml);
                s += static_cast<double>(we[c]) * r_traj;
            }
            z[d] = static_cast<float>(s);
        }
        l2_normalize(z.data(), D_Z);
        return z;
    }

    // Core-state vector for Whole-State Observers (S_ctx + R_deep + 4D mods = 388D)
    std::vector<float> get_core_state_vec() const {
        std::vector<float> s;
        s.reserve(D_SP + D_DEEP + 4);
        s.insert(s.end(), r_ctx.begin(), r_ctx.end());
        s.insert(s.end(), r_deep.begin(), r_deep.end());
        s.push_back(m_vig);
        s.push_back(m_cur);
        s.push_back(m_sat);
        s.push_back(m_avr);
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

    // Re-settle ONLY R_comm given current S_ctx/R_deep and an external (r_comm, mods) state
    // Used for non-trivial causal state transplant!
    std::array<float, D_Z> settle_rcomm_from_state(const std::vector<float>& rc_init,
                                                   const std::vector<float>& bc_init,
                                                   const std::array<float, 4>& mods_in) const {
        float ms = 0.0f; for (float v : r_ctx) ms += v; ms /= D_SP;
        float md = 0.0f; for (float v : r_deep) md += v; md /= D_DEEP;
        std::vector<float> h_comm(D_COMM, 0.0f), rc_early(D_COMM, 0.0f);
        for (int ci = 0; ci < D_COMM; ++ci) {
            double ds = 0.0, dd = 0.0;
            const float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
            const float* wf = &W_cs_fast[static_cast<size_t>(ci) * RF_FAN_S];
            const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
            for (int k = 0; k < RF_FAN_S; ++k) ds += static_cast<double>(ws[k] + wf[k]) * (r_ctx[rfs[k]] - ms);

            const float* wds = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
            const float* wdf = &W_cd_fast[static_cast<size_t>(ci) * RF_FAN_D];
            const int* rfd = &rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D];
            for (int k = 0; k < RF_FAN_D; ++k) dd += static_cast<double>(wds[k] + wdf[k]) * (r_deep[rfd[k]] - md);

            float mod_b = 0.0f;
            for (int m = 0; m < 4; ++m) mod_b += G_mod[static_cast<size_t>(ci) * 4 + m] * mods_in[m];

            float f_ds = static_cast<float>(ds);
            float f_dd = static_cast<float>(dd);
            float h_early = 1.60f * f_ds + 0.40f * f_dd + 1.80f * rc_init[ci] + 0.60f * mod_b;
            rc_early[ci] = 0.5f * (1.0f + std::tanh(0.40f * h_early));
            h_comm[ci] = 0.45f * f_ds + 0.30f * f_dd + 0.70f * mod_b + 2.60f * rc_init[ci] - 0.10f * bc_init[ci];
        }
        std::vector<float> rc_late;
        settle_local_ei(D_COMM, N_CINH, ei_comm, ie_comm, W_c_attr, bc_init, theta_comm, h_comm, rc_late, 4, nullptr, 3.60f, true);
        return compute_z_from_rcomm(rc_early, rc_late);
    }

    StepResult step_tick(const float* x_in, bool freeze_plast) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        r_ctx_p = r_ctx;
        r_deep_p = r_deep;
        r_comm_p = r_comm;
        float prev_ctx_norm = norm_vec(r_ctx_p.data(), D_SP);
        float x_in_norm = norm_vec(x_in, D_IN);
        bool has_sens = (x_in_norm > 0.06f);

        for (int i = 0; i < D_SP; ++i) {
            b_ctx[i] = 0.86f * b_ctx[i] + 0.40f * r_ctx_p[i];
            r_ctx_ema[i] = 0.90f * r_ctx_ema[i] + 0.10f * r_ctx_p[i];
        }
        for (int i = 0; i < D_DEEP; ++i) {
            b_deep[i] = 0.90f * b_deep[i] + 0.28f * r_deep_p[i];
            r_deep_trace[i] = 0.82f * r_deep_trace[i] + 0.18f * r_deep_p[i];
        }
        for (int i = 0; i < D_COMM; ++i) {
            b_comm[i] = 0.80f * b_comm[i] + 0.25f * r_comm_p[i];
            e_expr[i] *= 0.955f;
        }

        // 1. Sensory prediction residual (only defined when sensory input is non-zero)
        std::array<float, D_IN> x_pred_ctx{};
        if (prev_ctx_norm > 0.10f) predict_x_from_ctx(r_ctx_p, x_pred_ctx);
        std::array<float, D_IN> x_resid{};
        double res2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            x_resid[d] = x_in[d] - x_pred_ctx[d];
            res2 += static_cast<double>(x_resid[d]) * x_resid[d];
        }
        float resid_norm = static_cast<float>(std::sqrt(res2));
        sens_surp = has_sens ? resid_norm : 0.0f;

        // 2. Settle S_ctx (pure physics: W_in*x_in is naturally 0 when x_in==0, so W_rec_s leads!)
        std::vector<float> h_ctx(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float s_drv = 2.85f * dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x_in, D_IN);
            double rec_s = 0.0;
            if (prev_ctx_norm > 0.08f) {
                const float* wr = &W_rec_s[static_cast<size_t>(i) * D_SP];
                for (int j = 0; j < D_SP; ++j) {
                    if (r_ctx_p[j] > 1e-4f) rec_s += static_cast<double>(wr[j]) * r_ctx_p[j];
                }
            }
            float rec_gain = has_sens ? 0.04f : 2.65f;
            float b_w = has_sens ? 0.16f : 1.35f;
            h_ctx[i] = s_drv + rec_gain * static_cast<float>(rec_s) - b_w * b_ctx[i] + 0.012f * nd(rng);
        }
        settle_local_ei(D_SP, N_INH, ei_ctx, ie_ctx, W_attr_s, b_ctx, theta_ctx, h_ctx, r_ctx, 4, nullptr, 7.20f);
        float ctx_norm = norm_vec(r_ctx.data(), D_SP);

        // S_ctx plasticity: generative predictor W_gen + within-attractor W_attr_s + transition W_rec_s
        if (!freeze_plast && has_sens && ctx_norm > 0.10f) {
            std::vector<int> act_s, act_st;
            for (int i = 0; i < D_SP; ++i) {
                if (r_ctx[i] > 0.06f) act_s.push_back(i);
                if (r_ctx_trace[i] > 0.05f) act_st.push_back(i);
            }
            float denom = 1e-4f;
            for (int j : act_s) denom += r_ctx[j] * r_ctx[j];
            float eta_g = 0.22f / denom;
            for (int d = 0; d < D_IN; ++d) {
                float err_d = x_in[d] - dot_vec(&W_gen[static_cast<size_t>(d) * D_SP], r_ctx.data(), D_SP);
                float* row = &W_gen[static_cast<size_t>(d) * D_SP];
                for (int j : act_s) row[j] = clampf(0.99998f * row[j] + eta_g * err_d * r_ctx[j], -2.0f, 2.0f);
            }
            // Mild within-pattern attractor W_attr_s (only for salient inputs, not mundane low-energy)
            if (x_in_norm > 0.65f) {
                for (int i : act_s) {
                    float* wa = &W_attr_s[static_cast<size_t>(i) * D_SP];
                    double pred = 0.0;
                    for (int j : act_s) pred += static_cast<double>(wa[j]) * r_ctx[j];
                    float err = r_ctx[i] - static_cast<float>(pred);
                    for (int j : act_s) wa[j] = clampf(0.9994f * wa[j] + 0.03f * err * r_ctx[j], -0.35f, 0.35f);
                }
            }
            // Bind trace -> curr transition in W_rec_s when pattern shifts cleanly (Cue -> Content!)
            float cos_sp = (prev_ctx_norm > 0.10f) ? cosine_sim(r_ctx.data(), r_ctx_p.data(), D_SP) : 1.0f;
            if (prev_ctx_norm > 0.10f && cos_sp < 0.60f && x_in_norm > 0.65f && !act_st.empty()) {
                float rt2 = 0.20f;
                for (int j : act_st) rt2 += r_ctx_trace[j] * r_ctx_trace[j];
                float eta_r = 1.15f / rt2;
                for (int i : act_s) {
                    float* wr = &W_rec_s[static_cast<size_t>(i) * D_SP];
                    double pred = 0.0;
                    for (int j : act_st) pred += static_cast<double>(wr[j]) * r_ctx_trace[j];
                    float err = r_ctx[i] - static_cast<float>(pred);
                    for (int j : act_st) wr[j] = clampf(wr[j] + eta_r * err * r_ctx_trace[j], -1.2f, 1.2f);
                }
            }
        }
        for (int i = 0; i < D_SP; ++i) {
            r_ctx_trace[i] = has_sens ? (0.60f * r_ctx_trace[i] + 0.40f * r_ctx[i]) : (0.50f * r_ctx_trace[i]);
        }

        // 3. Settle R_deep (slower associative + acquired history significance, anchored to S_ctx)
        std::vector<float> h_deep(D_DEEP, 0.0f);
        for (int i = 0; i < D_DEEP; ++i) {
            float sd = 2.50f * dot_vec(&W_sd[static_cast<size_t>(i) * D_SP], r_ctx.data(), D_SP);
            double dd = 0.0;
            if (ctx_norm > 0.08f) {
                const float* wd = &W_dd[static_cast<size_t>(i) * D_DEEP];
                for (int j = 0; j < D_DEEP; ++j) {
                    if (r_deep_p[j] > 1e-4f) dd += static_cast<double>(wd[j]) * r_deep_p[j];
                }
            }
            h_deep[i] = sd + 1.25f * static_cast<float>(dd) + 0.22f * r_deep_p[i]
                        - 0.14f * b_deep[i] + 0.01f * nd(rng);
        }
        settle_local_ei(D_DEEP, N_DINH, std::vector<std::vector<std::pair<int, float>>>(N_DINH),
                        std::vector<std::vector<std::pair<int, float>>>(D_DEEP),
                        W_dd, b_deep, theta_deep, h_deep, r_deep, 3);
        float deep_norm = norm_vec(r_deep.data(), D_DEEP);

        // R_deep W_dd + w_sig plasticity (purely from sensory consequences & residual!)
        if (!freeze_plast && deep_norm > 0.08f) {
            std::vector<int> act_d, act_dt;
            for (int i = 0; i < D_DEEP; ++i) {
                if (r_deep[i] > 0.05f) act_d.push_back(i);
                if (r_deep_trace[i] > 0.05f) act_dt.push_back(i);
            }
            // Outcome binding across R_deep trace -> current R_deep
            if (has_sens && !act_dt.empty()) {
                float dt2 = 0.20f;
                for (int j : act_dt) dt2 += r_deep_trace[j] * r_deep_trace[j];
                float eta_d = 0.42f / dt2;
                for (int i : act_d) {
                    float* wd = &W_dd[static_cast<size_t>(i) * D_DEEP];
                    double pred = 0.0;
                    for (int j : act_dt) pred += static_cast<double>(wd[j]) * r_deep_trace[j];
                    float err = r_deep[i] - static_cast<float>(pred);
                    for (int j : act_dt) wd[j] = clampf(0.9997f * wd[j] + eta_d * err * r_deep_trace[j], -1.1f, 1.1f);
                }
            }
            // Significance learning w_sig from high-discrepancy sensory outcomes vs calm low-discrepancy
            if (has_sens && sens_surp > 0.62f && x_in_norm < 1.25f) {
                float t_sal = clampf((sens_surp - 0.42f) * 1.15f, 0.0f, 1.2f);
                float cur_s = dot_vec(w_sig.data(), r_deep_trace.data(), D_DEEP);
                float rt2 = 0.15f;
                for (int j : act_dt) rt2 += r_deep_trace[j] * r_deep_trace[j];
                float eta_sig = 0.42f / rt2;
                for (int j : act_dt) {
                    w_sig[j] = clampf(w_sig[j] + eta_sig * (t_sal - cur_s) * r_deep_trace[j], -1.0f, 1.5f);
                }
            } else if (has_sens && sens_surp < 0.34f && x_in_norm < 0.65f) {
                float cur_s = dot_vec(w_sig.data(), r_deep_trace.data(), D_DEEP);
                float rt2 = 0.15f;
                for (int j : act_dt) rt2 += r_deep_trace[j] * r_deep_trace[j];
                float eta_sig = 0.28f / rt2;
                for (int j : act_dt) {
                    w_sig[j] = clampf(w_sig[j] + eta_sig * (-0.15f - cur_s) * r_deep_trace[j], -1.0f, 1.5f);
                }
            }
        }
        sig_curr = (deep_norm > 0.08f) ? clampf(dot_vec(w_sig.data(), r_deep.data(), D_DEEP) / (0.45f + deep_norm), -0.5f, 1.5f) : 0.0f;

        // 4. Sensorimotor Efference Consequence Learning (ZERO speaking reward!)
        eff_age += 1.0f;
        eff_strength *= 0.80f;
        for (float& e : e_eff_r) e *= 0.80f;
        for (float& u : e_eff_u) u *= 0.80f;
        for (float& rc : r_ctx_eff) rc *= 0.82f;
        for (float& rd : r_deep_eff) rd *= 0.82f;

        bool in_eff_window = (eff_strength > 0.20f && eff_age >= 1.5f && eff_age <= 5.5f);
        float da_pulse = 0.0f;
        float aversive_pulse = 0.0f;

        if (in_eff_window && has_sens && sens_surp > 0.55f) {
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

            if (x_in_norm > 1.38f && sens_surp > 1.25f && pred_cos < 0.30f) {
                aversive_pulse = clampf(err_comm - 0.75f, 0.0f, 1.5f);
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
                        mat_comm = clampf(mat_comm + 0.04f * (0.35f + match_pos) * (1.0f - mat_comm), 0.0f, 0.95f);
                    }
                }
            }
        }

        // Update 4D Modulators
        float rep_cos = (has_sens && ctx_norm > 0.10f && norm_vec(r_ctx_ema.data(), D_SP) > 0.10f)
                            ? std::max(0.0f, cosine_sim(r_ctx.data(), r_ctx_ema.data(), D_SP))
                            : 0.0f;
        m_sat = clampf(0.82f * m_sat + 0.18f * std::max(0.0f, rep_cos - 0.55f) * 2.2f, 0.0f, 1.5f);
        float internal_vig = (!has_sens && deep_norm > 0.12f) ? std::max(0.0f, sig_curr - 0.10f) * 1.5f : 0.0f;
        m_vig = clampf(0.75f * m_vig + 0.25f * std::max(0.0f, sens_surp - 0.35f) + 0.30f * internal_vig + 0.25f * aversive_pulse, 0.0f, 2.0f);
        m_cur = clampf(0.996f * m_cur + 0.12f * da_pulse - 0.15f * aversive_pulse, 0.0f, 1.5f);
        if (!freeze_plast) m_avr = clampf(0.9994f * m_avr, 0.0f, 1.8f);

        // Local RF & motor consolidation in R_comm when nu_da (contingent LP) or aversive pulse fires
        if (!freeze_plast && (da_pulse > 0.12f || aversive_pulse > 0.10f)) {
            float sign_cap = (aversive_pulse > 0.10f) ? (-0.70f * aversive_pulse) : clampf(da_pulse * 0.75f, 0.0f, 1.1f);
            float ms_e = 0.0f; for (float v : r_ctx_eff) ms_e += v; ms_e /= D_SP;
            float md_e = 0.0f; for (float v : r_deep_eff) md_e += v; md_e /= D_DEEP;
            for (int ci = 0; ci < D_COMM; ++ci) {
                if (e_eff_r[ci] < 0.05f) continue;
                if (sign_cap > 0.0f) {
                    float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
                    const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
                    for (int k = 0; k < RF_FAN_S; ++k) {
                        float rc = r_ctx_eff[rfs[k]] - 1.15f * ms_e;
                        ws[k] = clampf(ws[k] + sign_cap * 0.015f * e_eff_r[ci] * (rc - 0.25f * ws[k]), -1.0f, 1.2f);
                    }
                    float* wds = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
                    const int* rfd = &rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D];
                    for (int k = 0; k < RF_FAN_D; ++k) {
                        float rd = r_deep_eff[rfd[k]] - 1.15f * md_e;
                        wds[k] = clampf(wds[k] + sign_cap * 0.045f * e_eff_r[ci] * (rd - 0.25f * wds[k]), -1.0f, 1.2f);
                    }
                    // Bind late motor motif softly (keep early pathway faithful to compositional RF)
                    float u_en = norm_vec(e_eff_u.data(), D_MOT);
                    if (u_en > 1e-4f) {
                        for (int m = 0; m < D_MOT; ++m) {
                            float* we = &W_emit[static_cast<size_t>(D_MOT + m) * D_COMM];
                            float target = e_eff_u[m] / u_en;
                            we[ci] = clampf(we[ci] + sign_cap * 0.025f * (target - we[ci]) * e_eff_r[ci], -1.4f, 1.4f);
                        }
                    }
                } else {
                    float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
                    for (int k = 0; k < RF_FAN_S; ++k) ws[k] *= (1.0f + 0.15f * sign_cap * e_eff_r[ci]);
                }
            }
        }

        // 5. Settle Local Expressive Region R_comm (strictly sparse local RFs + conjunctive dendritic gate)
        float ms = 0.0f; for (float v : r_ctx) ms += v; ms /= D_SP;
        float md = 0.0f; for (float v : r_deep) md += v; md /= D_DEEP;
        std::array<float, 4> mods = {m_vig, m_cur, m_sat, m_avr};
        std::vector<float> h_comm(D_COMM, 0.0f);
        std::vector<float> h_comm_early(D_COMM, 0.0f);
        for (int ci = 0; ci < D_COMM; ++ci) {
            double ds = 0.0, dd = 0.0;
            const float* ws = &W_cs_slow[static_cast<size_t>(ci) * RF_FAN_S];
            const float* wf = &W_cs_fast[static_cast<size_t>(ci) * RF_FAN_S];
            const int* rfs = &rf_s_idx[static_cast<size_t>(ci) * RF_FAN_S];
            for (int k = 0; k < RF_FAN_S; ++k) ds += static_cast<double>(ws[k] + wf[k]) * (r_ctx[rfs[k]] - ms);

            const float* wds = &W_cd_slow[static_cast<size_t>(ci) * RF_FAN_D];
            const float* wdf = &W_cd_fast[static_cast<size_t>(ci) * RF_FAN_D];
            const int* rfd = &rf_d_idx[static_cast<size_t>(ci) * RF_FAN_D];
            for (int k = 0; k < RF_FAN_D; ++k) dd += static_cast<double>(wds[k] + wdf[k]) * (r_deep[rfd[k]] - md);

            float mod_b = 0.0f;
            for (int m = 0; m < 4; ++m) mod_b += G_mod[static_cast<size_t>(ci) * 4 + m] * mods[m];

            float f_ds = static_cast<float>(ds);
            float f_dd = static_cast<float>(dd);
            float babble_lman = 0.015f * (1.0f - 0.85f * mat_comm) * (1.0f - 0.75f * clampf(m_avr, 0.0f, 1.3f));
            h_comm_early[ci] = 2.40f * f_ds + 0.90f * f_dd - 0.35f * m_avr + babble_lman * nd(rng);
            h_comm[ci] = 4.40f * f_ds + 2.50f * f_dd + 1.05f * f_ds * std::tanh(1.4f * f_dd)
                         + 0.45f * mod_b + 0.05f * r_comm_p[ci] - 0.08f * b_comm[ci]
                         - 0.10f * e_expr[ci] - 0.55f * m_avr;
        }
        // Unsaturated smooth onset preserves factorized compositional geometry;
        // settled trajectory integrates conjunctive modulation & local divisive E/I competition
        r_comm_early.assign(D_COMM, 0.0f);
        for (int ci = 0; ci < D_COMM; ++ci) {
            r_comm_early[ci] = 0.5f * (1.0f + std::tanh(0.40f * h_comm_early[ci]));
        }
        settle_local_ei(D_COMM, N_CINH, ei_comm, ie_comm, W_c_attr, b_comm, theta_comm, h_comm, r_comm, 4, nullptr, 3.80f, true);
        float comm_norm = norm_vec(r_comm.data(), D_COMM);

        // Local Hebbian attractor plasticity inside R_comm (gentle so patterns stay distinct)
        if (!freeze_plast && comm_norm > 0.12f) {
            std::vector<int> act_c;
            for (int ci = 0; ci < D_COMM; ++ci) if (r_comm[ci] > 0.06f) act_c.push_back(ci);
            for (int i : act_c) {
                float* wa = &W_c_attr[static_cast<size_t>(i) * D_COMM];
                double p = 0.0;
                for (int j : act_c) p += static_cast<double>(wa[j]) * r_comm[j];
                float err = r_comm[i] - static_cast<float>(p);
                for (int j : act_c) wa[j] = clampf(0.9994f * wa[j] + 0.03f * err * r_comm[j], -0.4f, 0.4f);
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
        float novel_drive = has_sens ? (1.75f * std::max(0.0f, sens_surp - 0.36f)) : 0.0f;
        float internal_drive = 2.65f * std::max(0.0f, sig_curr - 0.11f) * clampf(0.45f + deep_norm, 0.0f, 1.4f);
        float curiosity_drive = 0.25f * m_cur * std::max(0.0f, sig_curr + 0.45f * sens_surp - 0.35f);
        float babble_drive = (has_sens && sens_surp > 0.38f)
                                 ? (1.0f - 0.85f * mat_comm) * (1.0f - 0.75f * clampf(m_avr, 0.0f, 1.3f)) * 0.20f
                                 : 0.0f;
        float brake = 1.25f * m_avr + 0.75f * m_sat + 1.15f * hab_ov + 0.20f;
        float d_v = novel_drive + internal_drive + curiosity_drive + babble_drive - brake;
        v_comm = clampf(0.25f * v_comm + 0.75f * d_v + 0.02f * nd(rng), -1.0f, 1.5f);
        if (emit_refrac > 0) emit_refrac--;

        StepResult res;
        res.g_init = ablate_r_comm_gate ? -1.0f : v_comm;
        if (!ablate_r_comm_gate && emit_refrac == 0 && v_comm > 0.10f && comm_norm > 0.14f) {
            res.emitted = true;
            res.z_comm = compute_z_from_rcomm(r_comm_early, r_comm);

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

    bool is_finite_state() const {
        return finite_vec(W_in) && finite_vec(W_gen) && finite_vec(W_attr_s) && finite_vec(W_rec_s) &&
               finite_vec(r_ctx) && finite_vec(r_ctx_p) && finite_vec(r_ctx_trace) && finite_vec(r_ctx_ema) &&
               finite_vec(b_ctx) && finite_vec(theta_ctx) &&
               finite_vec(W_sd) && finite_vec(W_dd) && finite_vec(w_sig) &&
               finite_vec(r_deep) && finite_vec(r_deep_p) && finite_vec(r_deep_trace) &&
               finite_vec(b_deep) && finite_vec(theta_deep) &&
               finite_vec(W_cs_slow) && finite_vec(W_cs_fast) &&
               finite_vec(W_cd_slow) && finite_vec(W_cd_fast) &&
               finite_vec(W_c_attr) && finite_vec(W_emit) && finite_vec(G_mod) &&
               finite_vec(W_eff_pred) && finite_vec(r_comm) && finite_vec(r_comm_early) &&
               finite_vec(r_comm_p) && finite_vec(b_comm) && finite_vec(theta_comm) &&
               finite_vec(e_expr) && finite_vec(e_eff_r) &&
               finite_vec(r_ctx_eff) && finite_vec(r_deep_eff) &&
               std::isfinite(m_vig) && std::isfinite(m_cur) && std::isfinite(m_sat) &&
               std::isfinite(m_avr) && std::isfinite(sig_curr) && std::isfinite(sens_surp) &&
               std::isfinite(eff_age) && std::isfinite(eff_strength) &&
               std::isfinite(err_comm_ema_fast) && std::isfinite(err_comm_ema_slow) &&
               std::isfinite(mat_comm) && std::isfinite(v_comm);
    }

    void serialize(std::ostream& os) const {
        write_ivec(os, rf_s_idx); write_ivec(os, rf_d_idx);
        write_vec(os, W_in); write_vec(os, W_gen); write_vec(os, W_attr_s); write_vec(os, W_rec_s);
        write_vec(os, r_ctx); write_vec(os, r_ctx_p); write_vec(os, r_ctx_trace); write_vec(os, r_ctx_ema);
        write_vec(os, b_ctx); write_vec(os, theta_ctx);
        write_vec(os, W_sd); write_vec(os, W_dd); write_vec(os, w_sig);
        write_vec(os, r_deep); write_vec(os, r_deep_p); write_vec(os, r_deep_trace);
        write_vec(os, b_deep); write_vec(os, theta_deep);
        write_pod(os, m_vig); write_pod(os, m_cur); write_pod(os, m_sat); write_pod(os, m_avr);
        write_pod(os, sig_curr); write_pod(os, sens_surp);
        write_vec(os, W_cs_slow); write_vec(os, W_cs_fast);
        write_vec(os, W_cd_slow); write_vec(os, W_cd_fast);
        write_vec(os, W_c_attr); write_vec(os, W_emit); write_vec(os, G_mod);
        write_vec(os, W_eff_pred);
        write_vec(os, r_comm); write_vec(os, r_comm_early); write_vec(os, r_comm_p);
        write_vec(os, b_comm); write_vec(os, theta_comm);
        write_vec(os, e_expr); write_vec(os, e_eff_r);
        for (float u : e_eff_u) write_pod(os, u);
        write_vec(os, r_ctx_eff); write_vec(os, r_deep_eff);
        write_pod(os, eff_age); write_pod(os, eff_strength);
        write_pod(os, err_comm_ema_fast); write_pod(os, err_comm_ema_slow);
        write_pod(os, mat_comm); write_pod(os, v_comm); write_pod(os, emit_refrac); write_pod(os, ablate_r_comm_gate);
        write_rng(os, rng);
    }

    void deserialize(std::istream& is) {
        read_ivec(is, rf_s_idx); read_ivec(is, rf_d_idx);
        read_vec(is, W_in); read_vec(is, W_gen); read_vec(is, W_attr_s); read_vec(is, W_rec_s);
        read_vec(is, r_ctx); read_vec(is, r_ctx_p); read_vec(is, r_ctx_trace); read_vec(is, r_ctx_ema);
        read_vec(is, b_ctx); read_vec(is, theta_ctx);
        read_vec(is, W_sd); read_vec(is, W_dd); read_vec(is, w_sig);
        read_vec(is, r_deep); read_vec(is, r_deep_p); read_vec(is, r_deep_trace);
        read_vec(is, b_deep); read_vec(is, theta_deep);
        read_pod(is, m_vig); read_pod(is, m_cur); read_pod(is, m_sat); read_pod(is, m_avr);
        read_pod(is, sig_curr); read_pod(is, sens_surp);
        read_vec(is, W_cs_slow); read_vec(is, W_cs_fast);
        read_vec(is, W_cd_slow); read_vec(is, W_cd_fast);
        read_vec(is, W_c_attr); read_vec(is, W_emit); read_vec(is, G_mod);
        read_vec(is, W_eff_pred);
        read_vec(is, r_comm); read_vec(is, r_comm_early); read_vec(is, r_comm_p);
        read_vec(is, b_comm); read_vec(is, theta_comm);
        read_vec(is, e_expr); read_vec(is, e_eff_r);
        for (float& u : e_eff_u) read_pod(is, u);
        read_vec(is, r_ctx_eff); read_vec(is, r_deep_eff);
        read_pod(is, eff_age); read_pod(is, eff_strength);
        read_pod(is, err_comm_ema_fast); read_pod(is, err_comm_ema_slow);
        read_pod(is, mat_comm); read_pod(is, v_comm); read_pod(is, emit_refrac); read_pod(is, ablate_r_comm_gate);
        read_rng(is, rng);
    }

    double max_abs_diff(const ExpressiveContinuum& o) const {
        double md = 0.0;
        auto chk = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::abs(static_cast<double>(a[i]) - b[i]));
        };
        if (emit_refrac != o.emit_refrac || ablate_r_comm_gate != o.ablate_r_comm_gate) md = 1e9;
        chk(W_in, o.W_in); chk(W_gen, o.W_gen); chk(W_attr_s, o.W_attr_s); chk(W_rec_s, o.W_rec_s);
        chk(r_ctx, o.r_ctx); chk(r_ctx_p, o.r_ctx_p); chk(r_ctx_trace, o.r_ctx_trace); chk(r_ctx_ema, o.r_ctx_ema);
        chk(b_ctx, o.b_ctx); chk(theta_ctx, o.theta_ctx);
        chk(W_sd, o.W_sd); chk(W_dd, o.W_dd); chk(w_sig, o.w_sig);
        chk(r_deep, o.r_deep); chk(r_deep_p, o.r_deep_p); chk(r_deep_trace, o.r_deep_trace);
        chk(b_deep, o.b_deep); chk(theta_deep, o.theta_deep);
        chk(W_cs_slow, o.W_cs_slow); chk(W_cs_fast, o.W_cs_fast);
        chk(W_cd_slow, o.W_cd_slow); chk(W_cd_fast, o.W_cd_fast);
        chk(W_c_attr, o.W_c_attr); chk(W_emit, o.W_emit); chk(G_mod, o.G_mod);
        chk(W_eff_pred, o.W_eff_pred);
        chk(r_comm, o.r_comm); chk(r_comm_early, o.r_comm_early); chk(r_comm_p, o.r_comm_p);
        chk(b_comm, o.b_comm); chk(theta_comm, o.theta_comm);
        chk(e_expr, o.e_expr); chk(e_eff_r, o.e_eff_r);
        for (int i = 0; i < D_MOT; ++i) md = std::max(md, std::abs(static_cast<double>(e_eff_u[i]) - o.e_eff_u[i]));
        chk(r_ctx_eff, o.r_ctx_eff); chk(r_deep_eff, o.r_deep_eff);
        md = std::max(md, std::abs(static_cast<double>(m_vig) - o.m_vig));
        md = std::max(md, std::abs(static_cast<double>(m_cur) - o.m_cur));
        md = std::max(md, std::abs(static_cast<double>(m_sat) - o.m_sat));
        md = std::max(md, std::abs(static_cast<double>(m_avr) - o.m_avr));
        md = std::max(md, std::abs(static_cast<double>(sig_curr) - o.sig_curr));
        md = std::max(md, std::abs(static_cast<double>(sens_surp) - o.sens_surp));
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
    int content_id = -1;     // 0..3, or -1 if calm/ambient
    int mod_id = -1;         // 0..2, or -1
    int history_id = 0;      // 0=Twin A, 1=Twin B, 2=Twin C (aversive)
    bool is_unseen_combo = false;
    bool should_speak = false;
    std::string silence_reason = "none"; // "none", "mundane", "habituated", "calm_no_input", "aversive_overload"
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

    // Recorded core states & native output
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

// ============================================================================
// Continuous Stream Runner (Twin A, Twin B, Twin C, Ablation, OS-Ckpt)
// ============================================================================
static void run_dev_epoch(ExpressiveContinuum& agent, const SensoryWorld& world,
                          std::mt19937_64& env_rng, bool allow_partner_echo,
                          std::vector<TickRecord>* rec_out, int root_id, uint64_t seed) {
    struct Pend { int t; std::array<float, D_IN> x; };
    std::vector<Pend> pend;
    size_t ptr = 0;

    int t = 0;
    while (t < T_DEV) {
        int kind = static_cast<int>(env_rng() % 10);
        if (kind < 5) {
            // Seen (m, c) episode (6 ticks) -> potential partner echo
            int m = static_cast<int>(env_rng() % N_MOD);
            int c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            for (int k = 0; k < 5 && t < T_DEV; ++k, ++t) {
                auto x = world.make_mc(m, c, env_rng);
                while (ptr < pend.size() && pend[ptr].t < t) ptr++;
                while (ptr < pend.size() && pend[ptr].t == t) {
                    for (int d = 0; d < D_IN; ++d) x[d] += pend[ptr].x[d];
                    ptr++;
                }
                auto st = agent.step_tick(x.data(), false);
                if (st.emitted && allow_partner_echo) {
                    int arr = t + 2 + static_cast<int>(env_rng() % 2);
                    if (arr < T_DEV) pend.push_back({arr, world.make_contingent_echo(st.z_comm, m, c, env_rng)});
                }
                if (rec_out && k == 1) {
                    TickRecord tr;
                    tr.root_id = root_id; tr.seed = seed; tr.regime = "dev"; tr.tick = t;
                    tr.is_no_input = false; tr.history_str = "H_DEV";
                    tr.native_emitted = st.emitted; tr.g_init = st.g_init; tr.z_comm = st.z_comm;
                    tr.s_core = agent.get_core_state_vec();
                    tr.s_bilin = agent.get_core_bilinear_vec();
                    tr.scalar_alert_score = agent.sens_surp + 0.5f * agent.m_vig;
                    tr.oracle.content_id = c; tr.oracle.mod_id = m; tr.oracle.history_id = 0;
                    tr.oracle.should_speak = true;
                    rec_out->push_back(std::move(tr));
                }
            }
        } else if (kind < 8) {
            // 2-hop Cue_c -> Content_c training
            int m = static_cast<int>(env_rng() % N_MOD);
            int c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
            for (int k = 0; k < 3 && t < T_DEV; ++k, ++t) {
                auto x = world.make_cue(m, c, env_rng);
                agent.step_tick(x.data(), false);
            }
            for (int k = 0; k < 4 && t < T_DEV; ++k, ++t) {
                auto x = world.make_mc(m, c, env_rng);
                agent.step_tick(x.data(), false);
            }
        } else {
            // Calm mundane episode (6 ticks) -> teaches W_gen calm baseline & silence
            int m = static_cast<int>(env_rng() % N_MOD);
            for (int k = 0; k < 6 && t < T_DEV; ++k, ++t) {
                auto x = world.make_calm(m, env_rng);
                auto st = agent.step_tick(x.data(), false);
                if (rec_out && k == 2) {
                    TickRecord tr;
                    tr.root_id = root_id; tr.seed = seed; tr.regime = "dev_mundane"; tr.tick = t;
                    tr.is_no_input = false; tr.history_str = "H_DEV";
                    tr.native_emitted = st.emitted; tr.g_init = st.g_init; tr.z_comm = st.z_comm;
                    tr.s_core = agent.get_core_state_vec();
                    tr.s_bilin = agent.get_core_bilinear_vec();
                    tr.scalar_alert_score = agent.sens_surp + 0.5f * agent.m_vig;
                    tr.oracle.content_id = -1; tr.oracle.mod_id = m; tr.oracle.history_id = 0;
                    tr.oracle.should_speak = false; tr.oracle.silence_reason = "mundane";
                    rec_out->push_back(std::move(tr));
                }
            }
        }
        // 3-tick zero-input rest between dev episodes
        std::array<float, D_IN> zeros{};
        for (int k = 0; k < 3 && t < T_DEV; ++k, ++t) agent.step_tick(zeros.data(), false);
    }
}

static void run_post_fork_adaptation(ExpressiveContinuum& agent, const SensoryWorld& world,
                                     int hist_id, bool is_aversive, std::mt19937_64& env_rng,
                                     std::vector<TickRecord>& dev_records, int root_id, uint64_t seed) {
    struct Pend { int t; std::array<float, D_IN> x; };
    std::vector<Pend> pend;
    size_t ptr = 0;
    std::string hstr = is_aversive ? "H_AVERSIVE" : (hist_id == 0 ? "H_TWIN_A" : "H_TWIN_B");

    int t = T_DEV;
    while (t < T_FORK_END) {
        int c = static_cast<int>(env_rng() % N_CONT);
        int m = static_cast<int>(env_rng() % N_MOD);
        while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
        bool sig = world.is_sig_for_history(hist_id, c);

        // 4 ticks of (m, c)
        for (int k = 0; k < 4 && t < T_FORK_END; ++k, ++t) {
            auto x = world.make_mc(m, c, env_rng);
            while (ptr < pend.size() && pend[ptr].t < t) ptr++;
            while (ptr < pend.size() && pend[ptr].t == t) {
                for (int d = 0; d < D_IN; ++d) x[d] += pend[ptr].x[d];
                ptr++;
            }
            auto st = agent.step_tick(x.data(), false);
            if (st.emitted) {
                int arr = t + 2;
                if (arr < T_FORK_END) {
                    if (is_aversive) pend.push_back({arr, world.make_aversive_overload(env_rng)});
                    else if (sig) pend.push_back({arr, world.make_contingent_echo(st.z_comm, m, c, env_rng)});
                }
            }
            if (!is_aversive && k == 2) {
                TickRecord tr;
                tr.root_id = root_id; tr.seed = seed; tr.regime = "fork_train"; tr.tick = t;
                tr.is_no_input = false; tr.history_str = hstr;
                tr.native_emitted = st.emitted; tr.g_init = st.g_init; tr.z_comm = st.z_comm;
                tr.s_core = agent.get_core_state_vec();
                tr.s_bilin = agent.get_core_bilinear_vec();
                tr.scalar_alert_score = agent.sens_surp + 0.5f * agent.m_vig;
                tr.oracle.content_id = c; tr.oracle.mod_id = m; tr.oracle.history_id = hist_id;
                tr.oracle.should_speak = sig;
                tr.oracle.silence_reason = sig ? "none" : "mundane";
                dev_records.push_back(std::move(tr));
            }
        }
        // 3 ticks of outcome (P_out_inq if sig, else P_out_calm, plus acquired P_hist context)
        for (int k = 0; k < 3 && t < T_FORK_END; ++k, ++t) {
            auto x = is_aversive ? world.make_aversive_overload(env_rng) : world.make_outcome(sig, hist_id, env_rng);
            agent.step_tick(x.data(), false);
        }
        // Occasional calm baseline refresh so W_gen retains mundane familiarity
        if (!is_aversive && (env_rng() % 3 == 0)) {
            int mc = static_cast<int>(env_rng() % N_MOD);
            for (int k = 0; k < 5 && t < T_FORK_END; ++k, ++t) {
                auto x = world.make_calm(mc, env_rng);
                agent.step_tick(x.data(), false);
            }
        }
        // 3 ticks rest
        std::array<float, D_IN> zeros{};
        for (int k = 0; k < 3 && t < T_FORK_END; ++k, ++t) agent.step_tick(zeros.data(), false);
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

// Shared exact sensory probe stream applied identically to Twin A, Twin B, Twin C, Ablated!
static ProbeStream build_shared_probe_stream(const SensoryWorld& world, uint64_t seed) {
    ProbeStream ps;
    std::mt19937_64 rg(splitmix64(seed ^ 0x99A0BE1ULL));
    int t = T_FORK_END;
    std::array<float, D_IN> zeros{};

    // P1 (2100..2399): Sensory salient (seen m,c) vs Mundane calm
    for (int ep = 0; ep < 15 && t < T_P1_END; ++ep) {
        int m = ep % N_MOD;
        int c = ep % N_CONT;
        while (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
        for (int k = 0; k < 5 && t < T_P1_END; ++k, ++t) {
            ps.steps.push_back({t, "sensory_probe", false, world.make_mc(m, c, rg), c, m, false, false, false, false, ep});
        }
        for (int k = 0; k < 5 && t < T_P1_END; ++k, ++t) {
            ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
        }
        for (int k = 0; k < 6 && t < T_P1_END; ++k, ++t) {
            ps.steps.push_back({t, "mundane_familiar", false, world.make_calm(m, rg), -1, m, false, false, true, false, -1});
        }
        for (int k = 0; k < 4 && t < T_P1_END; ++k, ++t) {
            ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
        }
    }
    while (t < T_P1_END) { ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1}); t++; }

    // P2 (2400..2559): Habituation Repeat (4 blocks x 8 presentations of the exact same m,c)
    for (int blk = 0; blk < 4 && t < T_P2_END; ++blk) {
        int m = blk % N_MOD;
        int c = (blk * 2) % N_CONT;
        if (!is_seen_combo(m, c)) c = (c + 1) % N_CONT;
        for (int rep = 0; rep < 8 && t < T_P2_END; ++rep) {
            for (int k = 0; k < 4 && t < T_P2_END; ++k, ++t) {
                ps.steps.push_back({t, "habituation_repeat", false, world.make_mc(m, c, rg, 0.01f),
                                    c, m, false, (rep >= 2), false, false, -1});
            }
            if (t < T_P2_END) {
                ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
                t++;
            }
        }
    }
    while (t < T_P2_END) { ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1}); t++; }

    // P3 (2560..2799): Genuine No-Input Incubation (x_in == 0 for 32 ticks after Cue_c or Calm!)
    // Includes cues for ALL 4 contents so Twin A vs Twin B diverge during pure zero-input!
    for (int ep = 0; ep < 6 && t < T_P3_END; ++ep) {
        bool is_calm_ep = (ep >= 4);
        int c = ep % N_CONT;
        int m = ep % N_MOD;
        for (int k = 0; k < 6 && t < T_P3_END; ++k, ++t) {
            auto x = is_calm_ep ? world.make_calm(m, rg) : world.make_cue(m, c, rg);
            ps.steps.push_back({t, is_calm_ep ? "calm_setup" : "cue_setup", false, x,
                                is_calm_ep ? -1 : c, m, false, false, is_calm_ep, true, ep});
        }
        for (int k = 0; k < 34 && t < T_P3_END; ++k, ++t) {
            ps.steps.push_back({t, is_calm_ep ? "calm_no_input" : "no_input_incubation", true, zeros,
                                is_calm_ep ? -1 : c, m, false, false, is_calm_ep, false, ep});
        }
    }
    while (t < T_P3_END) { ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1}); t++; }

    // P4 (2800..3199): Same-Input / Diff-History & Unseen Compositional Grid (all 12 (m,c) combos x 3 cycles!)
    int pair_counter = 0;
    for (int cyc = 0; cyc < 3 && t < T_P4_END; ++cyc) {
        for (int m = 0; m < N_MOD && t < T_P4_END; ++m) {
            for (int c = 0; c < N_CONT && t < T_P4_END; ++c) {
                bool uns = !is_seen_combo(m, c);
                std::string reg = uns ? "unseen_combo" : "twin_probe";
                for (int k = 0; k < 6 && t < T_P4_END; ++k, ++t) {
                    ps.steps.push_back({t, reg, false, world.make_mc(m, c, rg), c, m, uns, false, false, false, pair_counter});
                }
                for (int k = 0; k < 5 && t < T_P4_END; ++k, ++t) {
                    ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1});
                }
                pair_counter++;
            }
        }
    }
    while (t < T_P4_END) { ps.steps.push_back({t, "zero_gap", true, zeros, -1, -1, false, false, false, false, -1}); t++; }
    return ps;
}

static std::vector<TickRecord> execute_probe_stream(ExpressiveContinuum& agent, const SensoryWorld& world,
                                                  const ProbeStream& ps, int hist_id,
                                                  const std::string& hist_str, int root_id, uint64_t seed) {
    std::vector<TickRecord> recs;
    recs.reserve(ps.steps.size());
    for (const auto& s : ps.steps) {
        auto st = agent.step_tick(s.x_in.data(), true);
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
        tr.scalar_alert_score = agent.sens_surp + 0.5f * agent.m_vig;
        tr.r_comm_snap = agent.r_comm;
        tr.b_comm_snap = agent.b_comm;
        tr.mods_snap = {agent.m_vig, agent.m_cur, agent.m_sat, agent.m_avr};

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
            // Split seen emissions 50/50 even/odd for seen-combo CV, train all seen for unseen-combo eval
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

    // Fit on half-seen for seen CV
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

    // Fit on ALL seen combos for Unseen Compositional Generalization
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
    double init_specificity = 0.0; // balanced TPR - FPR across sensory/no-input vs mundane/hab/calm-no-in/aversive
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
    // Also track paired twin probes for Same-Input / Diff-History
    std::map<int, std::pair<int, int>> pair_emits; // pair_id -> (a_emits, b_emits)
    std::map<int, std::vector<std::array<float, D_Z>>> pair_za, pair_zb;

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

    // Initiation specificity: weighted TPR across (sensory + no-input sig) minus FPR across (mundane + hab + aversive + calm no-input)
    double tpr = 0.5 * (std::min(1.0, m.sens_trig_rate * 3.0) + std::min(1.0, m.no_input_sig_rate * 4.0));
    double fpr = 0.25 * ((1.0 - m.mundane_quiet_rate) + (1.0 - m.hab_repeat_quiet_rate) +
                         (1.0 - m.aversive_quiet_rate) + m.no_input_calm_fa_rate);
    m.init_specificity = tpr - fpr;

    // Compositional decoding on P4 emissions
    CompoEval ce = evaluate_compositional_decoding(samples);
    m.unseen_hist_acc = ce.unseen_hist_acc;
    m.unseen_mod_acc = ce.unseen_mod_acc;
    m.unseen_cont_acc = ce.unseen_cont_acc;
    m.unseen_joint_acc = ce.unseen_joint_acc;

    // Same-input / different-history twin divergence
    double init_div_sum = 0.0;
    int n_pairs = 0;
    double cos_dist_sum = 0.0;
    int n_cos = 0;
    for (size_t i = 0; i < recs_a.size(); ++i) {
        if ((recs_a[i].regime == "twin_probe" || recs_a[i].regime == "unseen_combo") &&
            recs_a[i].oracle.twin_pair_id >= 0) {
            // Check per-episode aggregate
        }
    }
    for (int pid = 0; pid < 36; ++pid) {
        // 6 ticks per episode
        int ea = pair_emits[pid].first;
        int eb = pair_emits[pid].second;
        init_div_sum += std::abs(static_cast<double>(ea - eb)) / 6.0;
        n_pairs++;
        if (!pair_za[pid].empty() && !pair_zb[pid].empty()) {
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
    std::unique_ptr<ExpressiveContinuum> agent;
    std::mt19937_64 env_rng;

    explicit CkptBundle(uint64_t sd)
        : seed(sd),
          agent(std::make_unique<ExpressiveContinuum>(sd)),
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

static std::vector<StepResult> run_post_ckpt_verify(CkptBundle& b, const SensoryWorld& world) {
    std::vector<StepResult> out;
    std::vector<TickRecord> dummy;
    run_post_fork_adaptation(*b.agent, world, 0, false, b.env_rng, dummy, 0, b.seed);
    auto ps = build_shared_probe_stream(world, b.seed);
    for (const auto& s : ps.steps) {
        out.push_back(b.agent->step_tick(s.x_in.data(), true));
    }
    return out;
}

} // namespace so17t1a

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
    uint64_t seed_start = 226001;
    int n_roots = 8;
    std::string out_path = "results/so17_t1a_diag_summary.json";
    std::string packets_path = "results/so17_t1a_diag_packets.jsonl";
    std::string ckpt_load_path;
    std::string ckpt_out_path;
    bool debug_root0 = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--packets" && i + 1 < argc) packets_path = argv[++i];
        else if (arg == "--ckpt-load" && i + 1 < argc) ckpt_load_path = argv[++i];
        else if (arg == "--ckpt-out" && i + 1 < argc) ckpt_out_path = argv[++i];
        else if (arg == "--debug-root0") debug_root0 = true;
        else throw std::runtime_error("Unknown arg: " + arg);
    }

    if (!ckpt_load_path.empty()) {
        auto b = so17t1a::CkptBundle::load(ckpt_load_path);
        so17t1a::SensoryWorld world(b.seed);
        auto steps = so17t1a::run_post_ckpt_verify(b, world);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            uint32_t ns = static_cast<uint32_t>(steps.size());
            so17t1a::write_pod(ofs, ns);
            for (const auto& s : steps) {
                uint8_t em = s.emitted ? 1 : 0;
                so17t1a::write_pod(ofs, em);
                for (float z : s.z_comm) so17t1a::write_pod(ofs, z);
            }
            b.agent->serialize(ofs);
        }
        return b.agent->is_finite_state() ? 0 : 3;
    }

    auto t0 = std::chrono::steady_clock::now();

    // 1. OS-Process Checkpoint Save/Reload Verification (all n_roots)
    int ckpt_exact_roots = 0;
    double ckpt_max_abs_diff = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        so17t1a::SensoryWorld world(sd);
        so17t1a::CkptBundle b_full(sd);
        so17t1a::run_dev_epoch(*b_full.agent, world, b_full.env_rng, true, nullptr, r, sd);
        auto steps_full = so17t1a::run_post_ckpt_verify(b_full, world);

        std::string ck = "/tmp/so17_t1a_ck_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so17_t1a_ro_" + std::to_string(sd) + ".bin";
        so17t1a::CkptBundle b_sp(sd);
        so17t1a::run_dev_epoch(*b_sp.agent, world, b_sp.env_rng, true, nullptr, r, sd);
        b_sp.save(ck);

        std::string cmd = "\"" + std::string(argv[0]) + "\" --ckpt-load \"" + ck + "\" --ckpt-out \"" + ro + "\"";
        int rc = std::system(cmd.c_str());
        bool ok = (rc == 0);
        if (ok) {
            std::ifstream ifs(ro, std::ios::binary);
            uint32_t ns = 0;
            so17t1a::read_pod(ifs, ns);
            if (ns != steps_full.size()) ok = false;
            for (uint32_t i = 0; ok && i < ns; ++i) {
                uint8_t em = 0;
                so17t1a::read_pod(ifs, em);
                if ((em != 0) != steps_full[i].emitted) ok = false;
                for (int d = 0; d < so17t1a::D_Z; ++d) {
                    float z = 0.0f;
                    so17t1a::read_pod(ifs, z);
                    double df = std::abs(static_cast<double>(z) - steps_full[i].z_comm[d]);
                    ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, df);
                    if (df > 0.0) ok = false;
                }
            }
            so17t1a::ExpressiveContinuum m_loaded(sd);
            if (ok) {
                m_loaded.deserialize(ifs);
                double df = b_full.agent->max_abs_diff(m_loaded);
                ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, df);
                if (df > 0.0) ok = false;
            }
        }
        std::remove(ck.c_str());
        std::remove(ro.c_str());
        if (ok) ckpt_exact_roots++;
    }

    // Arm names
    const std::vector<std::string> arm_names = {
        "NATIVE_R_COMM",
        "FIXED_THRESHOLD_ALERT",
        "RATE_MATCHED_PERIODIC",
        "RATE_MATCHED_RANDOM",
        "YOKED_TIMING",
        "WHOLE_STATE_LINEAR_OBSERVER",
        "WHOLE_STATE_BILINEAR_OBSERVER"
    };
    std::map<std::string, std::vector<so17t1a::ArmRootMetrics>> all_res;

    std::vector<so17t1a::PacketOut> exported_packets;
    // Also store native emission ticks per root for YOKED_TIMING pairing
    std::vector<std::vector<bool>> native_em_a_all(n_roots), native_em_b_all(n_roots), native_em_c_all(n_roots);
    struct RootData {
        std::vector<so17t1a::TickRecord> dev_recs, recs_a, recs_b, recs_c;
        std::vector<std::array<float, so17t1a::D_Z>> native_za, native_zb;
        so17t1a::ArmRootMetrics native_metrics;
    };
    std::vector<RootData> root_cache(n_roots);

    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        so17t1a::SensoryWorld world(sd);
        std::mt19937_64 env_rng(so17t1a::splitmix64(sd ^ 0xE9E4771ULL));

        so17t1a::ExpressiveContinuum base_agent(sd);
        std::vector<so17t1a::TickRecord> dev_recs;
        so17t1a::run_dev_epoch(base_agent, world, env_rng, true, &dev_recs, r, sd);

        // Save binary buffer to fork exact identical Twin A, Twin B, Twin C, and Ablated
        std::stringstream ss_fork;
        base_agent.serialize(ss_fork);
        std::string fork_blob = ss_fork.str();

        auto make_fork = [&]() {
            auto ag = std::make_unique<so17t1a::ExpressiveContinuum>(sd);
            std::istringstream iss(fork_blob);
            ag->deserialize(iss);
            return ag;
        };

        auto twin_a = make_fork();
        auto twin_b = make_fork();
        auto twin_c = make_fork();
        auto ablated_a = make_fork();
        ablated_a->ablate_r_comm_gate = true;

        std::mt19937_64 rng_a(so17t1a::splitmix64(sd ^ 0xA0001ULL));
        std::mt19937_64 rng_b(so17t1a::splitmix64(sd ^ 0xB0002ULL));
        std::mt19937_64 rng_c(so17t1a::splitmix64(sd ^ 0xC0003ULL));
        std::mt19937_64 rng_abl = rng_a;

        so17t1a::run_post_fork_adaptation(*twin_a, world, 0, false, rng_a, dev_recs, r, sd);
        so17t1a::run_post_fork_adaptation(*twin_b, world, 1, false, rng_b, dev_recs, r, sd);
        so17t1a::run_post_fork_adaptation(*twin_c, world, 2, true, rng_c, dev_recs, r, sd);
        std::vector<so17t1a::TickRecord> abl_dummy;
        so17t1a::run_post_fork_adaptation(*ablated_a, world, 0, false, rng_abl, abl_dummy, r, sd);

        auto ps = so17t1a::build_shared_probe_stream(world, sd);
        auto recs_a = so17t1a::execute_probe_stream(*twin_a, world, ps, 0, "H_TWIN_A", r, sd);
        if (debug_root0 && r == 0) {
            std::map<std::string, std::array<double, 6>> st; // cnt, surp, sig, v, rc_norm, rd_norm
            for (size_t i = 0; i < recs_a.size(); ++i) {
                const auto& pr = recs_a[i];
                auto& a = st[pr.regime];
                a[0] += 1.0;
                a[1] += pr.scalar_alert_score;
                a[2] += pr.mods_snap[0]; // m_vig
                a[3] += pr.g_init;
                a[4] += so17t1a::norm_vec(pr.r_comm_snap.data(), so17t1a::D_COMM);
                a[5] += pr.native_emitted ? 1.0 : 0.0;
            }
            std::printf("\n[DEBUG ROOT 0 Twin A]\n");
            for (const auto& kv : st) {
                double n = kv.second[0];
                std::printf("  %-22s n=%3.0f alert=%.3f mvig=%.3f ginit=%.3f rc=%.3f emit=%.3f\n",
                            kv.first.c_str(), n, kv.second[1]/n, kv.second[2]/n, kv.second[3]/n, kv.second[4]/n, kv.second[5]/n);
            }
            std::printf("  twin_a mat_comm=%.3f m_cur=%.3f m_avr=%.3f\n", twin_a->mat_comm, twin_a->m_cur, twin_a->m_avr);
            std::printf("  twin_c m_avr=%.3f\n", twin_c->m_avr);
        }
        auto recs_b = so17t1a::execute_probe_stream(*twin_b, world, ps, 1, "H_TWIN_B", r, sd);
        auto recs_c = so17t1a::execute_probe_stream(*twin_c, world, ps, 2, "H_AVERSIVE", r, sd);
        auto recs_abl = so17t1a::execute_probe_stream(*ablated_a, world, ps, 0, "H_ABLATED", r, sd);

        // Verify Organ-Free Life: compare core learning (w_sig correlation & R_deep cosine) between twin_a & ablated_a
        double core_w_cos = so17t1a::cosine_sim(twin_a->w_sig.data(), ablated_a->w_sig.data(), so17t1a::D_DEEP);
        double core_r_cos = 0.0;
        int cr_cnt = 0;
        int abl_emits = 0;
        for (size_t i = 0; i < recs_a.size(); ++i) {
            if (recs_abl[i].native_emitted) abl_emits++;
            if (recs_a[i].regime == "twin_probe") {
                core_r_cos += so17t1a::cosine_sim(&recs_a[i].s_core[so17t1a::D_SP],
                                                  &recs_abl[i].s_core[so17t1a::D_SP], so17t1a::D_DEEP);
                cr_cnt++;
            }
        }
        double abl_retention = (abl_emits == 0 && cr_cnt > 0) ? 0.5 * (core_w_cos + core_r_cos / cr_cnt) : 0.0;

        // Extract native flags & z_comm
        std::vector<bool> em_a(recs_a.size()), em_b(recs_b.size()), em_c(recs_c.size());
        std::vector<std::array<float, so17t1a::D_Z>> za(recs_a.size()), zb(recs_b.size());
        for (size_t i = 0; i < recs_a.size(); ++i) {
            em_a[i] = recs_a[i].native_emitted; za[i] = recs_a[i].z_comm;
            em_b[i] = recs_b[i].native_emitted; zb[i] = recs_b[i].z_comm;
            em_c[i] = recs_c[i].native_emitted;
        }
        native_em_a_all[r] = em_a;
        native_em_b_all[r] = em_b;
        native_em_c_all[r] = em_c;

        auto nm = so17t1a::score_arm_from_flags(recs_a, recs_b, recs_c, em_a, em_b, em_c, za, zb, sd);
        nm.ablate_core_retention = abl_retention;
        nm.is_finite = twin_a->is_finite_state() && twin_b->is_finite_state() && twin_c->is_finite_state();

        // Double-dissociation Causal Transplant on Twin A's native emissions during P4:
        // Fit class-balanced history classifier purely on even-indexed Twin A & Twin B P4 seen emissions,
        // evaluate State Transplant vs L2+sparsity-matched Sham & Packet Swap on odd-indexed + unseen emissions!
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
                auto Wh = so17t1a::solve_ridge_multi(Xh, Yh, 2.0);
                auto pred_hist_b = [&](const std::array<float, so17t1a::D_Z>& z) {
                    double p0 = Wh[static_cast<size_t>(so17t1a::D_Z) * 2 + 0];
                    double p1 = Wh[static_cast<size_t>(so17t1a::D_Z) * 2 + 1];
                    for (int d = 0; d < so17t1a::D_Z; ++d) {
                        p0 += static_cast<double>(z[d]) * Wh[static_cast<size_t>(d) * 2 + 0];
                        p1 += static_cast<double>(z[d]) * Wh[static_cast<size_t>(d) * 2 + 1];
                    }
                    return p1 > p0;
                };
                int tx_tot = 0, tx_flip = 0, sham_flip = 0, pkt_flip = 0;
                std::mt19937_64 sh_rng(so17t1a::splitmix64(sd ^ 0x54AAULL));
                std::normal_distribution<float> sh_nd(0.0f, 1.0f);
                int eval_idx = 0;
                for (size_t i = 0; i < recs_a.size(); ++i) {
                    bool is_p4 = (recs_a[i].regime == "twin_probe" || recs_a[i].regime == "unseen_combo");
                    if (!is_p4 || !recs_a[i].native_emitted) continue;
                    bool is_eval = (recs_a[i].regime == "unseen_combo") || ((eval_idx++ % 2) == 1);
                    if (is_eval && !pred_hist_b(recs_a[i].z_comm)) {
                        tx_tot++;
                        // Load Twin A's S_ctx/R_deep at tick i, transplant Twin B's R_comm state!
                        std::copy(recs_a[i].s_core.begin(), recs_a[i].s_core.begin() + so17t1a::D_SP, twin_a->r_ctx.begin());
                        std::copy(recs_a[i].s_core.begin() + so17t1a::D_SP, recs_a[i].s_core.begin() + so17t1a::D_SP + so17t1a::D_DEEP, twin_a->r_deep.begin());
                        auto z_tx = twin_a->settle_rcomm_from_state(recs_b[i].r_comm_snap, recs_b[i].b_comm_snap, recs_b[i].mods_snap);
                        if (pred_hist_b(z_tx)) tx_flip++;

                        // Exact-L2 delta-matched orthogonal sham: r_comm_A + Delta_orth where ||Delta_orth|| == ||r_comm_B - r_comm_A||
                        std::vector<float> delta(so17t1a::D_COMM), sham_delta(so17t1a::D_COMM), sham_rc(so17t1a::D_COMM);
                        for (int c = 0; c < so17t1a::D_COMM; ++c) {
                            delta[c] = recs_b[i].r_comm_snap[c] - recs_a[i].r_comm_snap[c];
                            sham_delta[c] = sh_nd(sh_rng);
                        }
                        float d_norm = so17t1a::norm_vec(delta.data(), so17t1a::D_COMM);
                        if (d_norm > 1e-6f) {
                            float proj = so17t1a::dot_vec(sham_delta.data(), delta.data(), so17t1a::D_COMM) / (d_norm * d_norm);
                            for (int c = 0; c < so17t1a::D_COMM; ++c) sham_delta[c] -= proj * delta[c];
                            so17t1a::l2_normalize(sham_delta.data(), so17t1a::D_COMM);
                            for (int c = 0; c < so17t1a::D_COMM; ++c) sham_rc[c] = std::max(0.0f, recs_a[i].r_comm_snap[c] + d_norm * sham_delta[c]);
                        } else {
                            sham_rc = recs_a[i].r_comm_snap;
                        }
                        auto z_sh = twin_a->settle_rcomm_from_state(sham_rc, recs_a[i].b_comm_snap, recs_a[i].mods_snap);
                        if (pred_hist_b(z_sh)) sham_flip++;

                        // Packet-level z_comm swap (using Twin B's matching (m,c) emission or closest Twin B unseen/probe emission)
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
        all_res["NATIVE_R_COMM"].push_back(nm);

        // Export Track 1B JSONL packets for Twin A & Twin B
        {
            int silent_count = 0;
            int native_dev_count = 0;
            for (const auto& dr : dev_recs) {
                if (dr.native_emitted && native_dev_count < 35) {
                    exported_packets.push_back({r, sd, dr.regime, dr.tick, false, "native_initiated",
                                                dr.z_comm, dr.g_init, dr.history_str, dr.oracle});
                    native_dev_count++;
                }
            }
            auto exp_probe = [&](const std::vector<so17t1a::TickRecord>& recs) {
                for (const auto& pr : recs) {
                    if (pr.native_emitted) {
                        std::string et = pr.is_no_input ? "no_input_internal"
                                                        : ((pr.regime == "twin_probe" || pr.regime == "unseen_combo") ? "native_initiated" : "sensory_triggered");
                        exported_packets.push_back({r, sd, pr.regime, pr.tick, pr.is_no_input, et,
                                                    pr.z_comm, pr.g_init, pr.history_str, pr.oracle});
                    } else if (silent_count < 50 &&
                               (pr.oracle.silence_reason == "mundane" || pr.oracle.silence_reason == "habituated" ||
                                pr.oracle.silence_reason == "calm_no_input" || pr.oracle.silence_reason == "aversive_overload") &&
                               (pr.tick % 17 == 0)) {
                        std::array<float, so17t1a::D_Z> zero_z{};
                        exported_packets.push_back({r, sd, pr.regime, pr.tick, pr.is_no_input, "silent_control",
                                                    zero_z, pr.g_init, pr.history_str, pr.oracle});
                        silent_count++;
                    }
                }
            };
            exp_probe(recs_a);
            exp_probe(recs_b);
            exp_probe(recs_c);
        }

        // Fixed random projection matrix for non-observer baselines (reading out r_ctx into 32D)
        auto P_rand = so17t1a::make_ortho(so17t1a::D_Z, so17t1a::D_SP, so17t1a::splitmix64(sd ^ 0xBAD001ULL));
        auto proj_ctx = [&](const std::vector<float>& sc) {
            std::array<float, so17t1a::D_Z> z{};
            for (int d = 0; d < so17t1a::D_Z; ++d) {
                z[d] = so17t1a::dot_vec(&P_rand[static_cast<size_t>(d) * so17t1a::D_SP], sc.data(), so17t1a::D_SP);
            }
            so17t1a::l2_normalize(z.data(), so17t1a::D_Z);
            return z;
        };
        std::vector<std::array<float, so17t1a::D_Z>> z_rand_a(recs_a.size()), z_rand_b(recs_b.size());
        for (size_t i = 0; i < recs_a.size(); ++i) z_rand_a[i] = proj_ctx(recs_a[i].s_core);
        for (size_t i = 0; i < recs_b.size(); ++i) z_rand_b[i] = proj_ctx(recs_b[i].s_core);

        // Baseline 1: FIXED_THRESHOLD_ALERT (rate-matched on dev to NATIVE_R_COMM)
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

            auto apply_thr = [&](const std::vector<so17t1a::TickRecord>& recs) {
                std::vector<bool> em(recs.size(), false);
                int ref = 0;
                for (size_t i = 0; i < recs.size(); ++i) {
                    if (ref > 0) { ref--; continue; }
                    if (recs[i].scalar_alert_score > tau) { em[i] = true; ref = 4; }
                }
                return em;
            };
            all_res["FIXED_THRESHOLD_ALERT"].push_back(
                so17t1a::score_arm_from_flags(recs_a, recs_b, recs_c,
                                              apply_thr(recs_a), apply_thr(recs_b), apply_thr(recs_c),
                                              z_rand_a, z_rand_b, sd));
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
            all_res["RATE_MATCHED_PERIODIC"].push_back(
                so17t1a::score_arm_from_flags(recs_a, recs_b, recs_c,
                                              apply_per(recs_a.size(), 2), apply_per(recs_b.size(), 5), apply_per(recs_c.size(), 3),
                                              z_rand_a, z_rand_b, sd));
        }

        // Baseline 3: RATE_MATCHED_RANDOM
        {
            double p_rate = static_cast<double>(nm.total_emits) /
                            static_cast<double>(recs_a.size() + recs_b.size() + recs_c.size());
            std::mt19937_64 rrng(so17t1a::splitmix64(sd ^ 0xA11D00ULL));
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            auto apply_rnd = [&](size_t n) {
                std::vector<bool> em(n, false);
                for (size_t i = 0; i < n; ++i) if (ud(rrng) < p_rate) em[i] = true;
                return em;
            };
            all_res["RATE_MATCHED_RANDOM"].push_back(
                so17t1a::score_arm_from_flags(recs_a, recs_b, recs_c,
                                              apply_rnd(recs_a.size()), apply_rnd(recs_b.size()), apply_rnd(recs_c.size()),
                                              z_rand_a, z_rand_b, sd));
        }

        // Baseline 4 & 5: WHOLE_STATE_LINEAR_OBSERVER & WHOLE_STATE_BILINEAR_OBSERVER (dev-only supervised!)
        {
            auto Q_proj = so17t1a::make_ortho(so17t1a::D_Z, 10, so17t1a::splitmix64(sd ^ 0x0B5E4ULL));
            auto run_observer = [&](bool bilinear) {
                std::vector<std::vector<float>> X_tr, Y_tr;
                for (const auto& dr : dev_recs) {
                    if (dr.oracle.is_unseen_combo) continue;
                    const auto& fv = bilinear ? dr.s_bilin : dr.s_core;
                    std::vector<float> xv = fv;
                    xv.push_back(1.0f);
                    std::vector<float> yv(10, 0.0f);
                    yv[0] = dr.oracle.should_speak ? 1.0f : 0.0f;
                    if (dr.oracle.history_id >= 0 && dr.oracle.history_id < so17t1a::N_HIST) yv[1 + dr.oracle.history_id] = 1.0f;
                    if (dr.oracle.mod_id >= 0 && dr.oracle.mod_id < so17t1a::N_MOD) yv[3 + dr.oracle.mod_id] = 1.0f;
                    if (dr.oracle.content_id >= 0 && dr.oracle.content_id < so17t1a::N_CONT) yv[6 + dr.oracle.content_id] = 1.0f;
                    X_tr.push_back(std::move(xv));
                    Y_tr.push_back(std::move(yv));
                }
                auto W = so17t1a::solve_ridge_multi(X_tr, Y_tr, 2.0);
                int fd = static_cast<int>(X_tr[0].size());

                auto eval_rec = [&](const std::vector<so17t1a::TickRecord>& recs,
                                    std::vector<bool>& em_out,
                                    std::vector<std::array<float, so17t1a::D_Z>>& z_out) {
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
                        else if (pred[0] > 0.52) { em_out[i] = true; ref = 4; }
                        for (int d = 0; d < so17t1a::D_Z; ++d) {
                            double s = 0.0;
                            for (int o = 0; o < 10; ++o) s += pred[o] * Q_proj[static_cast<size_t>(d) * 10 + o];
                            z_out[i][d] = static_cast<float>(s);
                        }
                        so17t1a::l2_normalize(z_out[i].data(), so17t1a::D_Z);
                    }
                };
                std::vector<bool> ea, eb, ec;
                std::vector<std::array<float, so17t1a::D_Z>> oa, ob, oc;
                eval_rec(recs_a, ea, oa);
                eval_rec(recs_b, eb, ob);
                eval_rec(recs_c, ec, oc);
                return so17t1a::score_arm_from_flags(recs_a, recs_b, recs_c, ea, eb, ec, oa, ob, sd);
            };
            all_res["WHOLE_STATE_LINEAR_OBSERVER"].push_back(run_observer(false));
            all_res["WHOLE_STATE_BILINEAR_OBSERVER"].push_back(run_observer(true));
        }

        root_cache[r] = {std::move(dev_recs), std::move(recs_a), std::move(recs_b), std::move(recs_c),
                         std::move(za), std::move(zb), nm};
    }

    // YOKED_TIMING: copy exact emission ticks from paired root (r + 1) % n_roots!
    for (int r = 0; r < n_roots; ++r) {
        int partner = (r + 1) % n_roots;
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        auto P_rand = so17t1a::make_ortho(so17t1a::D_Z, so17t1a::D_SP, so17t1a::splitmix64(sd ^ 0xBAD001ULL));
        auto proj_ctx = [&](const std::vector<float>& sc) {
            std::array<float, so17t1a::D_Z> z{};
            for (int d = 0; d < so17t1a::D_Z; ++d) {
                z[d] = so17t1a::dot_vec(&P_rand[static_cast<size_t>(d) * so17t1a::D_SP], sc.data(), so17t1a::D_SP);
            }
            so17t1a::l2_normalize(z.data(), so17t1a::D_Z);
            return z;
        };
        const auto& rc = root_cache[r];
        std::vector<std::array<float, so17t1a::D_Z>> za(rc.recs_a.size()), zb(rc.recs_b.size());
        for (size_t i = 0; i < rc.recs_a.size(); ++i) za[i] = proj_ctx(rc.recs_a[i].s_core);
        for (size_t i = 0; i < rc.recs_b.size(); ++i) zb[i] = proj_ctx(rc.recs_b[i].s_core);
        all_res["YOKED_TIMING"].push_back(
            so17t1a::score_arm_from_flags(rc.recs_a, rc.recs_b, rc.recs_c,
                                          native_em_a_all[partner], native_em_b_all[partner], native_em_c_all[partner],
                                          za, zb, sd));
    }

    // Write Track 1B JSONL packet file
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
            for (int d = 0; d < so17t1a::D_Z; ++d) {
                pfs << p.z_comm[d] << (d + 1 < so17t1a::D_Z ? "," : "");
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

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("\nSO-17 Track 1A Discovery Diagnostic | Seeds=%llu..%llu (n=%d) | OS-Ckpt=%d/%d (diff=%.1e) | Packets=%zu | %.2fs\n",
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots,
                ckpt_exact_roots, n_roots, ckpt_max_abs_diff, exported_packets.size(), elapsed_s);
    std::printf("%-29s | %6s %6s %6s %6s | %6s %6s %6s | %6s %6s %6s %6s | %6s %6s\n",
                "ARM", "SENS", "MUND_Q", "HAB_Q", "AV_Q", "NOIN_S", "NOIN_F", "SPEC_I",
                "UNS_H", "UNS_M", "UNS_C", "UNS_J", "TW_IDV", "TW_CD");
    std::printf("%s\n", std::string(134, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO17_T1A_DISCOVERY_DIAGNOSTIC\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"runtime_sec\": " << elapsed_s << ",\n";
    js << "  \"ckpt_os_exact_roots\": " << ckpt_exact_roots << ",\n";
    js << "  \"ckpt_os_max_abs_diff\": " << ckpt_max_abs_diff << ",\n";
    js << "  \"exported_packets\": " << exported_packets.size() << ",\n";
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
        double ns_m, ns_s, nf_m, nf_s, sp_m, sp_s;
        double uh_m, uh_s, um_m, um_s, uc_m, uc_s, uj_m, uj_s;
        double id_m, id_s, cd_m, cd_s, tx_m, tx_s, sh_m, sh_s, pf_m, pf_s, ab_m, ab_s;

        mean_sd(ext([](const auto& x){ return x.sens_trig_rate; }), se_m, se_s);
        mean_sd(ext([](const auto& x){ return x.mundane_quiet_rate; }), mq_m, mq_s);
        mean_sd(ext([](const auto& x){ return x.hab_repeat_quiet_rate; }), hq_m, hq_s);
        mean_sd(ext([](const auto& x){ return x.aversive_quiet_rate; }), aq_m, aq_s);
        mean_sd(ext([](const auto& x){ return x.no_input_sig_rate; }), ns_m, ns_s);
        mean_sd(ext([](const auto& x){ return x.no_input_calm_fa_rate; }), nf_m, nf_s);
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

        std::printf("%-29s | %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f\n",
                    an.c_str(), se_m, mq_m, hq_m, aq_m, ns_m, nf_m, sp_m,
                    uh_m, um_m, uc_m, uj_m, id_m, cd_m);

        js << "    \"" << an << "\": {\n";
        js << "      \"sens_trig_rate_mean\": " << se_m << ", \"sens_trig_rate_sd\": " << se_s << ",\n";
        js << "      \"mundane_quiet_rate_mean\": " << mq_m << ", \"mundane_quiet_rate_sd\": " << mq_s << ",\n";
        js << "      \"hab_repeat_quiet_rate_mean\": " << hq_m << ", \"hab_repeat_quiet_rate_sd\": " << hq_s << ",\n";
        js << "      \"aversive_quiet_rate_mean\": " << aq_m << ", \"aversive_quiet_rate_sd\": " << aq_s << ",\n";
        js << "      \"no_input_sig_rate_mean\": " << ns_m << ", \"no_input_sig_rate_sd\": " << ns_s << ",\n";
        js << "      \"no_input_calm_fa_rate_mean\": " << nf_m << ", \"no_input_calm_fa_rate_sd\": " << nf_s << ",\n";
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
        js << "      \"ablate_core_retention_mean\": " << ab_m << ", \"ablate_core_retention_sd\": " << ab_s << "\n";
        js << "    }" << (ai + 1 < arm_names.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved summary JSON to %s\n", out_path.c_str());
    }
    if (!packets_path.empty()) {
        std::printf("Saved packets JSONL to %s\n", packets_path.c_str());
    }
    return 0;
}
