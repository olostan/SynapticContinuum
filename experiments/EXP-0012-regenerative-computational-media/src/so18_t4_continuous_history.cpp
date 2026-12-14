// SO-18 Track 4: Continuous, Reset-Free, Path-ID-Free Activation-Carried Predictive History
// Discovery seeds: 228201..228208 (n=8; ZERO SO-17 126xxx/127xxx/226xxx/227xxx seeds).
// Build: clang++ -O3 -std=c++20 -pthread src/so18_t4_continuous_history.cpp -o /tmp/so18_t4
//
// Closes ALL SO-17 Track 4 PI caveats:
//   1. Truly continuous, reset-free 5-region medium (R0..R4): ZERO reset_stream_state(),
//      ZERO per-arrival h[r] zeroing; leaky E/I-like recurrent dynamics across I_ext=0 silence.
//   2. NO path_id routing, NO host PathState stage machine, NO 2-slot FIFO reversal:
//      Hub R2 owns a K=4 bounded packet slot bank (supporting >=3 concurrent overlapping paths
//      with unequal dwells). Each packet carries (p_pkt, key_ctx, age_dt, salience, valid, elig)
//      with ZERO path_id or oracle label. R2 uses learned key-query content-addressed +
//      salience-weighted attention over K=4 slots.
//   3. Local online predictive learning & consolidation: ZERO episodic TraceStep BPTT arrays,
//      ZERO host-scheduled replay loops. Forward-mode packet/local eligibility traces + three-factor
//      prediction error + two-pool (W_slow + W_fast) surprise-gated consolidation across I_ext=0.
//   4. Strict equal-budget parity across 7 arms sharing identical world stream & identical root RNG:
//      PACKET_CARRIED, NODE_LOCAL_MATCHED, HISTORY_DISABLED, HISTORY_SHUFFLED,
//      ORDER_REVERSED, TIME_ONLY, GRU_MATCHED.
//   5. Causal history transplant (holding h_local identical) vs matched sham, History x Tempo
//      factorial (--tempo-mode fixed|adaptive_omega|both), and 0.0e+00 OS-process full-state parity.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int N_REG = 5;        // R0(Sensory) -> R1(Pre-Hub) -> R2(Hub X) -> R3(Post-Hub) -> R4(Readout)
constexpr int D_IN = 32;        // 14 task/distractor orthogonal + 16 ephemeral binding subspace + 2 spare
constexpr int D_OUT = 16;
constexpr int D_FAST = 48;
constexpr int D_ACT = 24;
constexpr int D_PKT = 24;
constexpr int D_KEY = 24;
constexpr int D_EDGE = 12;
constexpr int D_DT = 8;
constexpr int K_SLOTS = 4;      // Bounded Hub R2 packet slot bank (>= 3 concurrent paths)
constexpr int H_READOUT = 72;   // 48 fast + 24 pkt (matched 72D)
constexpr int D_SLOW_LOC = 30;  // NODE_LOCAL_MATCHED slow & act dim (1-to-1, >= PACKET_CARRIED params & state bytes)
constexpr int H_GRU = 92;       // GRU_MATCHED hidden dim (<= 80k params)
constexpr int H_GRU_TBPTT = 88; // GRU_TBPTT_MATCHED hidden dim (<= 80k params, strictly > PACKET_CARRIED params & bytes)
constexpr int TBPTT_W = 12;     // Truncated-BPTT history window (covers dt in [1..8] + 3 hops = 11 ticks)

constexpr int N_ORIGINS = 4;
constexpr int N_MODES = 2;
constexpr int N_DT_BINS = 2;    // 0: dt in [1..4], 1: dt in [5..8] (held-out timing: dt in {9,10} -> bin 1)
constexpr int N_COMBOS = N_ORIGINS * N_MODES * N_DT_BINS; // 16

enum ArmId {
    ARM_PACKET_CARRIED = 0,
    ARM_NODE_LOCAL_MATCHED = 1,
    ARM_HISTORY_DISABLED = 2,
    ARM_HISTORY_SHUFFLED = 3,
    ARM_ORDER_REVERSED = 4,
    ARM_TIME_ONLY = 5,
    ARM_GRU_MATCHED = 6,
    ARM_GRU_TBPTT_MATCHED = 7,
    N_ARMS = 8
};

const char* arm_name(int a) {
    switch (a) {
        case ARM_PACKET_CARRIED:     return "PACKET_CARRIED";
        case ARM_NODE_LOCAL_MATCHED: return "NODE_LOCAL_MATCHED";
        case ARM_HISTORY_DISABLED:   return "HISTORY_DISABLED";
        case ARM_HISTORY_SHUFFLED:   return "HISTORY_SHUFFLED";
        case ARM_ORDER_REVERSED:     return "ORDER_REVERSED";
        case ARM_TIME_ONLY:          return "TIME_ONLY";
        case ARM_GRU_MATCHED:        return "GRU_MATCHED";
        case ARM_GRU_TBPTT_MATCHED:  return "GRU_TBPTT_MATCHED";
        default:                     return "UNKNOWN";
    }
}

enum TempoMode {
    TEMPO_FIXED = 0,
    TEMPO_ADAPTIVE_OMEGA = 1,
    TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK = 2,
    TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS = 3
};

const char* tempo_name(int tm) {
    switch (tm) {
        case TEMPO_FIXED:                         return "fixed";
        case TEMPO_ADAPTIVE_OMEGA:                return "adaptive_omega";
        case TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK:     return "adaptive_omega_dual_clock";
        case TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS: return "adaptive_omega_decoupled_sens";
        default:                                  return "unknown";
    }
}

struct Rng64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    Rng64() = default;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    int randint(int lo, int hi) {
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
    }
    double normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

inline double sigmoid(double x) {
    if (x > 20.0) return 1.0;
    if (x < -20.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

inline double dot_v(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2_v(const double* a, int n) {
    return std::sqrt(std::max(0.0, dot_v(a, a, n)));
}

inline double cosine_v(const std::vector<double>& a, const std::vector<double>& b) {
    double na = norm2_v(a.data(), static_cast<int>(a.size()));
    double nb = norm2_v(b.data(), static_cast<int>(b.size()));
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot_v(a.data(), b.data(), static_cast<int>(a.size())) / (na * nb);
}

inline void l2_norm_inplace(std::vector<double>& v, double target = 1.0) {
    double n = norm2_v(v.data(), static_cast<int>(v.size()));
    if (n > 1e-12) {
        double sc = target / n;
        for (double& x : v) x *= sc;
    }
}

inline void norm_cap(std::vector<double>& v, double max_norm) {
    double n = norm2_v(v.data(), static_cast<int>(v.size()));
    if (n > max_norm && n > 1e-12) {
        double sc = max_norm / n;
        for (double& x : v) x *= sc;
    }
}

struct Mat {
    int rows = 0, cols = 0;
    std::vector<double> w;
    Mat() = default;
    Mat(int r, int c) : rows(r), cols(c), w(static_cast<size_t>(r) * c, 0.0) {}

    void init_normal(Rng64& rng, double sd) {
        for (double& v : w) v = rng.normal() * sd;
    }

    void init_ortho(Rng64& rng, double scale = 1.0) {
        std::vector<std::vector<double>> basis(rows, std::vector<double>(cols, 0.0));
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) basis[i][j] = rng.normal();
            for (int k = 0; k < i && k < cols; ++k) {
                double c = dot_v(basis[i].data(), basis[k].data(), cols);
                for (int j = 0; j < cols; ++j) basis[i][j] -= c * basis[k][j];
            }
            l2_norm_inplace(basis[i], scale);
            for (int j = 0; j < cols; ++j) w[static_cast<size_t>(i) * cols + j] = basis[i][j];
        }
    }

    void init_small_rot(Rng64& rng, double angle_sd) {
        std::vector<double> A(static_cast<size_t>(rows) * cols, 0.0);
        for (int i = 0; i < rows; ++i) {
            for (int j = i + 1; j < cols; ++j) {
                double v = rng.normal() * angle_sd / std::sqrt(static_cast<double>(rows));
                A[static_cast<size_t>(i) * cols + j] = v;
                A[static_cast<size_t>(j) * cols + i] = -v;
            }
        }
        std::fill(w.begin(), w.end(), 0.0);
        for (int i = 0; i < rows; ++i) w[static_cast<size_t>(i) * cols + i] = 1.0;
        std::vector<double> term = w;
        for (int k = 1; k <= 6; ++k) {
            std::vector<double> next(static_cast<size_t>(rows) * cols, 0.0);
            for (int i = 0; i < rows; ++i) {
                for (int m = 0; m < cols; ++m) {
                    double am = term[static_cast<size_t>(i) * cols + m];
                    if (am == 0.0) continue;
                    for (int j = 0; j < cols; ++j) {
                        next[static_cast<size_t>(i) * cols + j] += am * A[static_cast<size_t>(m) * cols + j] / k;
                    }
                }
            }
            for (size_t idx = 0; idx < w.size(); ++idx) w[idx] += next[idx];
            term.swap(next);
        }
    }

    void mv_add(const double* x, double* y, double alpha = 1.0) const {
        for (int i = 0; i < rows; ++i) {
            y[i] += alpha * dot_v(&w[static_cast<size_t>(i) * cols], x, cols);
        }
    }

    void tmv_add(const double* dy, double* dx, double alpha = 1.0) const {
        for (int i = 0; i < rows; ++i) {
            double g = alpha * dy[i];
            if (g == 0.0) continue;
            const double* row = &w[static_cast<size_t>(i) * cols];
            for (int j = 0; j < cols; ++j) dx[j] += g * row[j];
        }
    }
};

// Binary serialization helpers
template <typename T>
void write_pod(std::ostream& os, const T& v) { os.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
template <typename T>
void read_pod(std::istream& is, T& v) { is.read(reinterpret_cast<char*>(&v), sizeof(T)); }
void write_vec(std::ostream& os, const std::vector<double>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), sizeof(double) * n);
}
void read_vec(std::istream& is, std::vector<double>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    v.resize(n);
    if (n > 0) is.read(reinterpret_cast<char*>(v.data()), sizeof(double) * n);
}
void write_mat(std::ostream& os, const Mat& m) {
    write_pod(os, m.rows); write_pod(os, m.cols); write_vec(os, m.w);
}
void read_mat(std::istream& is, Mat& m) {
    read_pod(is, m.rows); read_pod(is, m.cols); read_vec(is, m.w);
}

// ============================================================================
// Grounded World & Continuous Event Stream (Zero Path-IDs / Oracle Passed to Agent)
// ============================================================================
struct World {
    std::vector<std::vector<double>> P_u;     // [4][D_IN]
    std::vector<std::vector<double>> P_m;     // [2][D_IN]
    std::vector<double> P_hub;                // [D_IN]
    std::vector<double> P_post;               // [D_IN]
    std::vector<std::vector<double>> P_dist;  // [6][D_IN]
    std::vector<std::vector<double>> S_bind;  // [16][D_IN] orthogonal subspace for ephemeral sensory tags

    // Compositional Grounded Targets [16][D_OUT]
    std::vector<std::vector<double>> Y_u;     // [4][D_OUT]
    std::vector<std::vector<double>> Y_m;     // [2][D_OUT]
    std::vector<std::vector<double>> Y_dt;    // [2][D_OUT]
    std::vector<std::vector<double>> Y_ix;    // [4][D_OUT]
    std::vector<std::vector<double>> Y_combo; // [16][D_OUT]

    static bool is_heldout(int u, int m, int dt_bin) {
        return (u == 0 && m == 0 && dt_bin == 1) ||
               (u == 1 && m == 0 && dt_bin == 0) ||
               (u == 2 && m == 1 && dt_bin == 1) ||
               (u == 3 && m == 1 && dt_bin == 0);
    }

    static int combo_id(int u, int m, int dt_bin) {
        return (u * N_MODES + m) * N_DT_BINS + dt_bin;
    }

    explicit World(uint64_t seed) {
        Rng64 rng(seed ^ 0x41C747ULL);
        auto make_orth_bank = [&](int n, int dim) {
            Mat M(n, dim);
            M.init_ortho(rng, 1.0);
            std::vector<std::vector<double>> out(n, std::vector<double>(dim));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < dim; ++j) out[i][j] = M.w[static_cast<size_t>(i) * dim + j];
            return out;
        };
        auto bank_in = make_orth_bank(30, D_IN);
        P_u.assign(bank_in.begin(), bank_in.begin() + 4);
        P_m.assign(bank_in.begin() + 4, bank_in.begin() + 6);
        P_hub = bank_in[6];
        P_post = bank_in[7];
        P_dist.assign(bank_in.begin() + 8, bank_in.begin() + 14);
        S_bind.assign(bank_in.begin() + 14, bank_in.begin() + 30);

        auto bank_out = make_orth_bank(12, D_OUT);
        Y_u.assign(bank_out.begin(), bank_out.begin() + 4);
        Y_m.assign(bank_out.begin() + 4, bank_out.begin() + 6);
        Y_dt.assign(bank_out.begin() + 6, bank_out.begin() + 8);
        Y_ix.assign(bank_out.begin() + 8, bank_out.begin() + 12);

        Y_combo.resize(N_COMBOS, std::vector<double>(D_OUT, 0.0));
        for (int u = 0; u < N_ORIGINS; ++u) {
            for (int m = 0; m < N_MODES; ++m) {
                for (int b = 0; b < N_DT_BINS; ++b) {
                    int cid = combo_id(u, m, b);
                    int ix = ((u ^ m) & 1) * 2 + b;
                    for (int d = 0; d < D_OUT; ++d) {
                        Y_combo[cid][d] = 0.55 * Y_u[u][d] + 0.42 * Y_m[m][d] +
                                          0.42 * Y_dt[b][d] + 0.22 * Y_ix[ix][d];
                    }
                    l2_norm_inplace(Y_combo[cid], 1.0);
                }
            }
        }
    }

    std::vector<double> noisy_vec(const std::vector<double>& base, Rng64& rng, double noise_sd = 0.03) const {
        std::vector<double> v = base;
        double sc = noise_sd / std::sqrt(static_cast<double>(base.size()));
        for (double& x : v) x += sc * rng.normal();
        return v;
    }

    std::vector<double> sample_bind_cue(Rng64& rng) const {
        std::vector<double> c(D_IN, 0.0);
        for (int k = 0; k < 16; ++k) {
            double coef = rng.normal();
            for (int d = 0; d < D_IN; ++d) c[d] += coef * S_bind[k][d];
        }
        l2_norm_inplace(c, 1.0);
        return c;
    }
};

struct WorldEvent {
    int t_start = 0;
    int u = 0, m = 0, dt = 1, dt_bin = 0;
    int t_r0() const { return t_start; }
    int t_r1() const { return t_start + 1; }
    int t_r2_start() const { return t_start + 2; }
    int t_r2_end() const { return t_start + 1 + dt; } // inclusive
    int t_r3() const { return t_start + 2 + dt; }
    int t_r4() const { return t_start + 3 + dt; }

    std::vector<double> e_bind;
    std::vector<double> x0, x1, x3;
    std::vector<std::vector<double>> x_hub_seq;
    std::vector<double> y_true;
    bool distractor = false;
    bool eval_record = false;
    int group_tag = 0; // 0: single, 1: 2way, 2: 3way, 3: timing_ho
    int role_in_group = 0; // 0, 1, 2
    bool is_rev_gt3 = false;
};

WorldEvent make_world_event(const World& w, Rng64& rng, int t_start, bool want_heldout,
                            int min_dt = 1, int max_dt = 8, int fixed_u = -1, int fixed_m = -1,
                            int fixed_dt = -1, bool distractor = false) {
    WorldEvent ev;
    ev.t_start = t_start;
    ev.distractor = distractor;
    while (true) {
        ev.u = (fixed_u >= 0) ? fixed_u : rng.randint(0, N_ORIGINS - 1);
        ev.m = (fixed_m >= 0) ? fixed_m : rng.randint(0, N_MODES - 1);
        ev.dt = (fixed_dt > 0) ? fixed_dt : rng.randint(min_dt, max_dt);
        ev.dt_bin = (ev.dt <= 4) ? 0 : 1;
        if (fixed_u >= 0 && fixed_m >= 0 && fixed_dt > 0) break;
        if (World::is_heldout(ev.u, ev.m, ev.dt_bin) == want_heldout) break;
    }
    ev.e_bind = w.sample_bind_cue(rng);

    std::vector<double> base0(D_IN, 0.0), base1(D_IN, 0.0), base3(D_IN, 0.0);
    for (int d = 0; d < D_IN; ++d) {
        base0[d] = 0.92 * w.P_u[ev.u][d] + 0.25 * ev.e_bind[d];
        base1[d] = 0.92 * w.P_m[ev.m][d] + 0.65 * ev.e_bind[d];
        base3[d] = 0.65 * w.P_post[d] + 0.80 * ev.e_bind[d];
    }
    ev.x0 = w.noisy_vec(base0, rng, 0.03);
    ev.x1 = w.noisy_vec(base1, rng, 0.03);
    ev.x3 = w.noisy_vec(base3, rng, 0.03);

    ev.x_hub_seq.resize(ev.dt);
    for (int k = 0; k < ev.dt; ++k) {
        int dist_id = rng.randint(0, 5);
        double dist_amp = (rng.uniform01() < 0.45) ? 0.75 : 0.25;
        std::vector<double> base2(D_IN, 0.0);
        for (int d = 0; d < D_IN; ++d) {
            base2[d] = 0.85 * w.P_hub[d] + dist_amp * w.P_dist[dist_id][d];
        }
        ev.x_hub_seq[k] = w.noisy_vec(base2, rng, 0.03);
    }

    if (distractor) {
        ev.y_true.assign(D_OUT, 0.0);
        int did = rng.randint(0, 5);
        for (int d = 0; d < D_OUT; ++d) ev.y_true[d] = w.P_dist[did][d];
        l2_norm_inplace(ev.y_true, 1.0);
    } else {
        ev.y_true = w.Y_combo[World::combo_id(ev.u, ev.m, ev.dt_bin)];
    }
    return ev;
}

struct TickInput {
    std::array<std::vector<double>, N_REG> x_ext;
    bool has_consequence = false;
    std::vector<double> y_obs;
    int eval_idx = -1;
};

// ============================================================================
// Continuous 5-Region Medium & Equal-Budget Baselines
// ============================================================================
struct PacketElig {
    // Forward sensitivity d p_pkt / d theta (exact online e-prop / forward sensitivity)
    std::array<Mat, N_REG> E_sh; // each [D_PKT x D_FAST]
    std::array<bool, N_REG> r_active{};
    Mat E_se;  // [D_PKT x D_EDGE]
    Mat E_st;  // [D_PKT x D_DT]
    Mat E_sg;  // [D_PKT x (D_PKT + D_FAST + D_EDGE + D_DT + 1)]
    Mat E_bsg; // [D_PKT x 1]

    void init(int d_pkt = D_PKT) {
        for (int r = 0; r < N_REG; ++r) {
            E_sh[r] = Mat(d_pkt, D_FAST);
            r_active[r] = false;
        }
        E_se = Mat(d_pkt, D_EDGE);
        E_st = Mat(d_pkt, D_DT);
        E_sg = Mat(d_pkt, d_pkt + D_FAST + D_EDGE + D_DT + 1);
        E_bsg = Mat(d_pkt, 1);
    }
    void zero() {
        for (int r = 0; r < N_REG; ++r) {
            std::fill(E_sh[r].w.begin(), E_sh[r].w.end(), 0.0);
            r_active[r] = false;
        }
        std::fill(E_se.w.begin(), E_se.w.end(), 0.0);
        std::fill(E_st.w.begin(), E_st.w.end(), 0.0);
        std::fill(E_sg.w.begin(), E_sg.w.end(), 0.0);
        std::fill(E_bsg.w.begin(), E_bsg.w.end(), 0.0);
    }
    size_t num_doubles() const {
        size_t n = E_se.w.size() + E_st.w.size() + E_sg.w.size() + E_bsg.w.size();
        for (int r = 0; r < N_REG; ++r) n += E_sh[r].w.size();
        return n;
    }
};

struct PacketSlot {
    bool valid = false;
    bool just_arrived = false;
    std::vector<double> p_pkt;     // [D_PKT]
    std::vector<double> key_ctx;   // [D_KEY]
    std::vector<double> key_in;    // [D_FAST + D_IN]
    std::vector<double> a_arrival; // [D_ACT]
    double age_exp = 0.0;          // Experiential age (+= omega[2])
    double age_phys = 0.0;         // Physical elapsed age (+= 1.0)
    double salience = 0.0;
    PacketElig elig;

    void init() {
        valid = false;
        just_arrived = false;
        p_pkt.assign(D_PKT, 0.0);
        key_ctx.assign(D_KEY, 0.0);
        key_in.assign(D_FAST + D_IN, 0.0);
        a_arrival.assign(D_ACT, 0.0);
        age_exp = 0.0;
        age_phys = 0.0;
        salience = 0.0;
        elig.init(D_PKT);
    }
    size_t num_doubles() const {
        return p_pkt.size() + key_ctx.size() + key_in.size() + a_arrival.size() + 3 + elig.num_doubles();
    }
};

struct LinkPacket {
    bool valid = false;
    std::vector<double> a_msg;   // [D_ACT]
    std::vector<double> p_pkt;   // [D_PKT]
    std::vector<double> key_ctx; // [D_KEY]
    std::vector<double> key_in;  // [D_FAST + D_IN]
    double age_exp = 0.0;
    double age_phys = 0.0;
    double salience = 0.0;
    PacketElig elig;

    void init(int d_act_dim = D_ACT, int d_pkt_dim = D_PKT) {
        valid = false;
        a_msg.assign(d_act_dim, 0.0);
        p_pkt.assign(d_pkt_dim, 0.0);
        key_ctx.assign(D_KEY, 0.0);
        key_in.assign(D_FAST + D_IN, 0.0);
        age_exp = 0.0;
        age_phys = 0.0;
        salience = 0.0;
        elig.init(d_pkt_dim);
    }
};

struct GruFrame {
    std::vector<double> x_cat;  // [4 * D_IN]
    std::vector<double> h_prev; // [h_gru_dim]
    std::vector<double> sig_z;  // [h_gru_dim]
    std::vector<double> r_g;    // [h_gru_dim]
    std::vector<double> c_g;    // [h_gru_dim]
    double omega = 1.0;

    void init(int gru_in, int h_dim) {
        x_cat.assign(gru_in, 0.0);
        h_prev.assign(h_dim, 0.0);
        sig_z.assign(h_dim, 0.0);
        r_g.assign(h_dim, 0.0);
        c_g.assign(h_dim, 0.0);
        omega = 1.0;
    }
    size_t num_doubles() const {
        return x_cat.size() + h_prev.size() + sig_z.size() + r_g.size() + c_g.size() + 1;
    }
};

struct ReadoutLink {
    bool valid = false;
    std::vector<double> z_r3;
    std::vector<double> q_in;
    std::vector<double> q_ctx;
    std::vector<double> alpha;
    std::vector<std::vector<double>> slot_p;
    std::vector<std::vector<double>> slot_key;
    std::vector<std::vector<double>> slot_key_in;
    std::vector<double> slot_valid;
    PacketElig elig;

    void init(int h_ro) {
        valid = false;
        z_r3.assign(h_ro, 0.0);
        q_in.assign(D_FAST + D_IN, 0.0);
        q_ctx.assign(D_KEY, 0.0);
        alpha.assign(K_SLOTS, 0.0);
        slot_p.assign(K_SLOTS, std::vector<double>(D_PKT, 0.0));
        slot_key.assign(K_SLOTS, std::vector<double>(D_KEY, 0.0));
        slot_key_in.assign(K_SLOTS, std::vector<double>(D_FAST + D_IN, 0.0));
        slot_valid.assign(K_SLOTS, 0.0);
        elig.init(D_PKT);
    }
};

struct Agent {
    int arm = 0;
    int tempo_mode = TEMPO_FIXED;
    uint64_t seed = 228201;
    int d_node = D_FAST;
    int d_slow = D_PKT;
    int d_act = D_ACT;
    int h_readout = H_READOUT;
    Rng64 rng;

    // Continuous clock & regional adaptive clocks
    int tick_t = 0;
    double omega_sum_active = 0.0;
    int ticks_active = 0;
    double omega_sum_silent = 0.0;
    int ticks_silent = 0;

    // Region local states [N_REG]
    std::vector<std::vector<double>> h;      // [N_REG][d_node]
    std::vector<std::vector<double>> h_prev; // [N_REG][d_node]
    std::vector<double> mod_ema;             // [N_REG]
    std::vector<double> omega;               // [N_REG]
    std::vector<double> local_dwell_age;     // [N_REG]

    // Fixed orthogonal edge contexts E_edge[0..3][D_EDGE]
    std::vector<std::vector<double>> E_edge;

    // Regional sensory & message projections [N_REG]
    std::vector<Mat> W_in;     // [N_REG]: D_FAST x D_IN
    std::vector<Mat> W_msg;    // [N_REG]: D_FAST x D_ACT
    std::vector<Mat> W_rec;    // [N_REG]: D_FAST x D_FAST
    std::vector<Mat> W_out;    // [N_REG]: D_ACT x d_node
    std::vector<Mat> W_xpred;  // [N_REG]: D_IN x d_node

    // Trajectory operator F weights (used for packets in PACKET arms, or node-local slow in NODE_LOCAL_MATCHED)
    Mat W_ss;                  // [d_slow x d_slow] small-angle orthogonal propagator
    std::vector<Mat> W_sh;     // [N_REG]: [d_slow x D_FAST]
    Mat W_se;                  // [d_slow x D_EDGE]
    Mat W_st;                  // [d_slow x D_DT]
    Mat W_sg;                  // [d_slow x (d_slow + D_FAST + D_EDGE + D_DT + 1)]
    std::vector<double> b_sg;  // [d_slow]

    // Content-addressed key-query projection at R1->R2 and R3->R2
    Mat W_key;                 // [D_KEY x (D_FAST + D_IN)]
    Mat W_query;               // [D_KEY x (D_FAST + D_IN)]
    std::vector<std::vector<double>> recent_keys; // [16][D_KEY] for local contrastive decorrelation
    int recent_key_ptr = 0;

    // Region-owned bounded Hub R2 packet slot bank (K = 4) + axonal 1-tick links
    std::array<PacketSlot, K_SLOTS> hub_slots;
    LinkPacket link_01, link_12;
    ReadoutLink link_34;
    std::vector<double> act_r2_prev; // [D_ACT] continuous R2 -> R3 activation

    // Local eligibility for NODE_LOCAL_MATCHED
    std::array<PacketElig, N_REG> loc_elig;

    // Shuffled packet ring for ARM_HISTORY_SHUFFLED
    std::vector<std::vector<double>> pkt_shuffle_ring;
    int shuffle_ptr = 0;

    // Two-pool Readout Head at R4 (W_slow + W_fast for surprise-gated consolidation)
    Mat W_ylin_slow, W_ylin_fast;
    Mat W_y1_slow, W_y1_fast;
    std::vector<double> b_y1;
    Mat W_y2_slow, W_y2_fast;
    std::vector<double> b_y2;

    // GRU_MATCHED & GRU_TBPTT_MATCHED state & weights
    int h_gru_dim = H_GRU;
    Mat W_gz, U_gz, W_gr, U_gr, W_gh, U_gh;
    std::vector<double> b_gz, b_gr, b_gh;
    std::vector<double> h_gru, h_gru_prev;
    double omega_gru = 1.0;
    Mat E_Wgz, E_Ugz, E_Wgr, E_Ugr, E_Wgh, E_Ugh;
    std::vector<double> E_bgz, E_bgr, E_bgh;
    // GRU_TBPTT_MATCHED W=12 history ring buffer & RMSProp second-moment accumulators
    std::vector<GruFrame> tbptt_buf;
    int tbptt_head = 0;
    int tbptt_len = 0;
    Mat v_Wgz, v_Ugz, v_Wgr, v_Ugr, v_Wgh, v_Ugh;
    std::vector<double> v_bgz, v_bgr, v_bgh;
    // GRU also uses W_ylin/W_y1/W_y2 (with input dim h_readout)

    double train_loss_ema = 1.0;
    double err_r4_ema = 0.5;
    double recent_surprise_ema = 0.0;
    int updates_done = 0;
    bool diag = false;

    void init(int arm_, int tempo_mode_, uint64_t seed_) {
        arm = arm_;
        tempo_mode = tempo_mode_;
        seed = seed_;
        // IDENTICAL root RNG across ALL 7 arms (zero arm-specific RNG offset!)
        rng = Rng64(seed_ ^ 0x50180400ULL);

        d_slow = (arm == ARM_NODE_LOCAL_MATCHED) ? D_SLOW_LOC : D_PKT;
        d_act = (arm == ARM_NODE_LOCAL_MATCHED) ? D_SLOW_LOC : D_ACT;
        d_node = (arm == ARM_NODE_LOCAL_MATCHED) ? (D_FAST + D_SLOW_LOC) : D_FAST;
        h_gru_dim = (arm == ARM_GRU_TBPTT_MATCHED) ? H_GRU_TBPTT : H_GRU;
        h_readout = (arm == ARM_GRU_MATCHED || arm == ARM_GRU_TBPTT_MATCHED) ? h_gru_dim : (D_FAST + d_slow);

        tick_t = 0;
        omega_sum_active = 0.0;
        ticks_active = 0;
        omega_sum_silent = 0.0;
        ticks_silent = 0;

        h.assign(N_REG, std::vector<double>(d_node, 0.0));
        h_prev.assign(N_REG, std::vector<double>(d_node, 0.0));
        mod_ema.assign(N_REG, 0.25);
        omega.assign(N_REG, 1.0);
        local_dwell_age.assign(N_REG, 0.0);

        E_edge.resize(4, std::vector<double>(D_EDGE, 0.0));
        {
            Mat Me(4, D_EDGE);
            Me.init_ortho(rng, 1.0);
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < D_EDGE; ++j) E_edge[r][j] = Me.w[r * D_EDGE + j];
        }

        W_in.resize(N_REG);
        W_msg.resize(N_REG);
        W_rec.resize(N_REG);
        W_out.resize(N_REG);
        W_xpred.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            W_in[r] = Mat(D_FAST, D_IN);
            W_in[r].init_ortho(rng, 1.40);
            W_msg[r] = Mat(D_FAST, d_act);
            W_msg[r].init_ortho(rng, 1.00);
            W_rec[r] = Mat(D_FAST, D_FAST);
            W_rec[r].init_normal(rng, 0.05 / std::sqrt(static_cast<double>(D_FAST)));
            W_out[r] = Mat(d_act, d_node);
            W_out[r].init_ortho(rng, 1.30);
            if (arm == ARM_NODE_LOCAL_MATCHED) {
                for (int i = 0; i < d_act; ++i) {
                    for (int j = 0; j < D_FAST; ++j) W_out[r].w[static_cast<size_t>(i) * d_node + j] *= 0.35;
                    W_out[r].w[static_cast<size_t>(i) * d_node + D_FAST + i] = 0.85;
                }
            }
            W_xpred[r] = Mat(D_IN, d_node);
            W_xpred[r].init_normal(rng, 0.08);
        }

        W_ss = Mat(d_slow, d_slow);
        W_ss.init_small_rot(rng, 0.08);
        W_sh.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            W_sh[r] = Mat(d_slow, D_FAST);
            W_sh[r].init_ortho(rng, 0.70);
        }
        W_se = Mat(d_slow, D_EDGE);
        W_se.init_ortho(rng, 0.45);
        W_st = Mat(d_slow, D_DT);
        W_st.init_ortho(rng, 0.45);
        W_sg = Mat(d_slow, d_slow + D_FAST + D_EDGE + D_DT + 1);
        W_sg.init_normal(rng, 0.08);
        b_sg.assign(d_slow, -2.7);

        W_key = Mat(D_KEY, D_FAST + D_IN);
        W_key.init_ortho(rng, 0.80);
        W_query = Mat(D_KEY, D_FAST + D_IN);
        W_query.init_ortho(rng, 0.80);
        recent_keys.clear();
        recent_key_ptr = 0;

        for (auto& sl : hub_slots) sl.init();
        link_01.init(d_act, d_slow);
        link_12.init(d_act, d_slow);
        link_34.init(h_readout);
        act_r2_prev.assign(d_act, 0.0);

        for (int r = 0; r < N_REG; ++r) loc_elig[r].init(d_slow);

        pkt_shuffle_ring.clear();
        shuffle_ptr = 0;

        W_ylin_slow = Mat(D_OUT, h_readout);
        W_ylin_fast = Mat(D_OUT, h_readout);
        W_ylin_slow.init_normal(rng, 0.30 / std::sqrt(static_cast<double>(h_readout)));
        W_y1_slow = Mat(H_READOUT, h_readout);
        W_y1_fast = Mat(H_READOUT, h_readout);
        W_y1_slow.init_normal(rng, 0.32 / std::sqrt(static_cast<double>(h_readout)));
        b_y1.assign(H_READOUT, 0.0);
        W_y2_slow = Mat(D_OUT, H_READOUT);
        W_y2_fast = Mat(D_OUT, H_READOUT);
        W_y2_slow.init_normal(rng, 0.32 / std::sqrt(static_cast<double>(H_READOUT)));
        b_y2.assign(D_OUT, 0.0);

        // Initialize GRU_MATCHED / GRU_TBPTT_MATCHED weights cleanly from same root RNG
        const int gru_in = 4 * D_IN;
        W_gz = Mat(h_gru_dim, gru_in);    W_gz.init_normal(rng, 0.8 / std::sqrt(static_cast<double>(gru_in)));
        U_gz = Mat(h_gru_dim, h_gru_dim); U_gz.init_normal(rng, 0.4 / std::sqrt(static_cast<double>(h_gru_dim)));
        b_gz.assign(h_gru_dim, -2.2);
        W_gr = Mat(h_gru_dim, gru_in);    W_gr.init_normal(rng, 1.0 / std::sqrt(static_cast<double>(gru_in)));
        U_gr = Mat(h_gru_dim, h_gru_dim); U_gr.init_normal(rng, 0.5 / std::sqrt(static_cast<double>(h_gru_dim)));
        b_gr.assign(h_gru_dim, 0.5);
        W_gh = Mat(h_gru_dim, gru_in);    W_gh.init_normal(rng, 1.0 / std::sqrt(static_cast<double>(gru_in)));
        U_gh = Mat(h_gru_dim, h_gru_dim); U_gh.init_normal(rng, 0.35 / std::sqrt(static_cast<double>(h_gru_dim)));
        b_gh.assign(h_gru_dim, 0.0);
        h_gru.assign(h_gru_dim, 0.0);
        h_gru_prev.assign(h_gru_dim, 0.0);
        omega_gru = 1.0;

        if (arm == ARM_GRU_TBPTT_MATCHED) {
            E_Wgz = Mat(); E_Ugz = Mat(); E_Wgr = Mat(); E_Ugr = Mat(); E_Wgh = Mat(); E_Ugh = Mat();
            E_bgz.clear(); E_bgr.clear(); E_bgh.clear();
            tbptt_buf.resize(TBPTT_W);
            for (auto& fr : tbptt_buf) fr.init(gru_in, h_gru_dim);
            tbptt_head = 0;
            tbptt_len = 0;
            v_Wgz = Mat(h_gru_dim, gru_in);    v_Ugz = Mat(h_gru_dim, h_gru_dim); v_bgz.assign(h_gru_dim, 0.0);
            v_Wgr = Mat(h_gru_dim, gru_in);    v_Ugr = Mat(h_gru_dim, h_gru_dim); v_bgr.assign(h_gru_dim, 0.0);
            v_Wgh = Mat(h_gru_dim, gru_in);    v_Ugh = Mat(h_gru_dim, h_gru_dim); v_bgh.assign(h_gru_dim, 0.0);
        } else {
            E_Wgz = Mat(h_gru_dim, gru_in); E_Ugz = Mat(h_gru_dim, h_gru_dim); E_bgz.assign(h_gru_dim, 0.0);
            E_Wgr = Mat(h_gru_dim, gru_in); E_Ugr = Mat(h_gru_dim, h_gru_dim); E_bgr.assign(h_gru_dim, 0.0);
            E_Wgh = Mat(h_gru_dim, gru_in); E_Ugh = Mat(h_gru_dim, h_gru_dim); E_bgh.assign(h_gru_dim, 0.0);
            tbptt_buf.clear();
            tbptt_head = 0;
            tbptt_len = 0;
            v_Wgz = Mat(); v_Ugz = Mat(); v_bgz.clear();
            v_Wgr = Mat(); v_Ugr = Mat(); v_bgr.clear();
            v_Wgh = Mat(); v_Ugh = Mat(); v_bgh.clear();
        }

        train_loss_ema = 1.0;
        err_r4_ema = 0.5;
        recent_surprise_ema = 0.0;
        updates_done = 0;
    }

    size_t param_count() const {
        if (arm == ARM_GRU_MATCHED || arm == ARM_GRU_TBPTT_MATCHED) {
            return W_gz.w.size() + U_gz.w.size() + b_gz.size() +
                   W_gr.w.size() + U_gr.w.size() + b_gr.size() +
                   W_gh.w.size() + U_gh.w.size() + b_gh.size() +
                   W_ylin_slow.w.size() + W_ylin_fast.w.size() +
                   W_y1_slow.w.size() + W_y1_fast.w.size() + b_y1.size() +
                   W_y2_slow.w.size() + W_y2_fast.w.size() + b_y2.size();
        }
        size_t n = 0;
        for (int r = 0; r < N_REG; ++r) {
            n += W_in[r].w.size() + W_msg[r].w.size() + W_rec[r].w.size() +
                 W_out[r].w.size() + W_xpred[r].w.size() + W_sh[r].w.size();
        }
        n += W_ss.w.size() + W_se.w.size() + W_st.w.size() + W_sg.w.size() + b_sg.size();
        if (arm != ARM_NODE_LOCAL_MATCHED) {
            n += W_key.w.size() + W_query.w.size();
        }
        n += W_ylin_slow.w.size() + W_ylin_fast.w.size() +
             W_y1_slow.w.size() + W_y1_fast.w.size() + b_y1.size() +
             W_y2_slow.w.size() + W_y2_fast.w.size() + b_y2.size();
        return n;
    }

    size_t state_bytes() const {
        if (arm == ARM_GRU_MATCHED) {
            size_t d = h_gru.size() + h_gru_prev.size() + 1 +
                       E_Wgz.w.size() + E_Ugz.w.size() + E_bgz.size() +
                       E_Wgr.w.size() + E_Ugr.w.size() + E_bgr.size() +
                       E_Wgh.w.size() + E_Ugh.w.size() + E_bgh.size();
            return d * sizeof(double);
        }
        if (arm == ARM_GRU_TBPTT_MATCHED) {
            size_t d = h_gru.size() + h_gru_prev.size() + 1 +
                       v_Wgz.w.size() + v_Ugz.w.size() + v_bgz.size() +
                       v_Wgr.w.size() + v_Ugr.w.size() + v_bgr.size() +
                       v_Wgh.w.size() + v_Ugh.w.size() + v_bgh.size();
            for (const auto& fr : tbptt_buf) d += fr.num_doubles();
            return d * sizeof(double) + 2 * sizeof(int);
        }
        size_t d = 0;
        for (int r = 0; r < N_REG; ++r) d += h[r].size() + h_prev[r].size() + 3;
        d += act_r2_prev.size();
        if (arm == ARM_NODE_LOCAL_MATCHED) {
            for (int r = 0; r < N_REG; ++r) d += loc_elig[r].num_doubles();
            d += link_34.z_r3.size() + link_34.elig.num_doubles();
        } else {
            for (int k = 0; k < K_SLOTS; ++k) d += hub_slots[k].num_doubles();
            auto lp_doubles = [](const LinkPacket& lp) {
                return lp.a_msg.size() + lp.p_pkt.size() + lp.key_ctx.size() + lp.key_in.size() + 3 + lp.elig.num_doubles();
            };
            d += lp_doubles(link_01) + lp_doubles(link_12);
            d += link_34.z_r3.size() + link_34.q_in.size() + link_34.q_ctx.size() + link_34.alpha.size() + link_34.slot_valid.size();
            for (int k = 0; k < K_SLOTS; ++k) {
                d += link_34.slot_p[k].size() + link_34.slot_key[k].size() + link_34.slot_key_in[k].size();
            }
            d += link_34.elig.num_doubles();
            for (const auto& rk : recent_keys) d += rk.size();
            for (const auto& sh : pkt_shuffle_ring) d += sh.size();
        }
        return d * sizeof(double);
    }

    static std::vector<double> encode_dt(double dt_val) {
        std::vector<double> phi(D_DT, 0.0);
        double t = std::min(dt_val, 14.0) / 12.0;
        phi[0] = t;
        phi[1] = 1.0 - t;
        for (int k = 0; k < 3; ++k) {
            double freq = 1.2 * (k + 1);
            phi[2 + 2 * k] = std::sin(freq * t);
            phi[3 + 2 * k] = std::cos(freq * t);
        }
        return phi;
    }

    // Apply trajectory operator F and optionally advance forward-mode eligibility trace!
    std::vector<double> apply_F(int r, const std::vector<double>& s_in, const double* h_fast,
                                const std::vector<double>& a_in, double dt_val, double mod,
                                const std::vector<double>& edge_ctx, PacketElig* elig,
                                bool reverse_order = false) const {
        double dt_eff = reverse_order ? std::max(0.0, 10.0 - dt_val) : dt_val;
        std::vector<double> phi = encode_dt(dt_eff);

        std::vector<double> s_rot(d_slow, 0.0);
        if (reverse_order) {
            W_ss.tmv_add(s_in.data(), s_rot.data(), 1.0);
        } else {
            W_ss.mv_add(s_in.data(), s_rot.data(), 1.0);
        }

        std::vector<double> cand_pre(d_slow, 0.0);
        W_sh[r].mv_add(h_fast, cand_pre.data(), 1.0);
        W_se.mv_add(edge_ctx.data(), cand_pre.data(), 1.0);
        W_st.mv_add(phi.data(), cand_pre.data(), 1.0);
        std::vector<double> cand(d_slow, 0.0);
        for (int i = 0; i < d_slow; ++i) cand[i] = std::tanh(cand_pre[i]);

        double sin2 = dot_v(s_in.data(), s_in.data(), d_slow);
        double empty_boost = 5.5 * std::exp(-80.0 * sin2 / static_cast<double>(d_slow));
        double a_nrm = norm2_v(a_in.data(), static_cast<int>(a_in.size()));

        const int g_dim = d_slow + D_FAST + D_EDGE + D_DT + 1;
        std::vector<double> g_in(g_dim, 0.0);
        for (int i = 0; i < d_slow; ++i) g_in[i] = s_in[i];
        for (int i = 0; i < D_FAST; ++i) g_in[d_slow + i] = h_fast[i];
        for (int i = 0; i < D_EDGE; ++i) g_in[d_slow + D_FAST + i] = edge_ctx[i];
        for (int i = 0; i < D_DT; ++i) g_in[d_slow + D_FAST + D_EDGE + i] = phi[i];
        g_in[d_slow + D_FAST + D_EDGE + D_DT] = mod;

        std::vector<double> g_logit = b_sg;
        W_sg.mv_add(g_in.data(), g_logit.data(), 1.0);
        std::vector<double> gate(d_slow, 0.0);
        std::vector<double> s_out(d_slow, 0.0);
        double a_eff = (r == 1) ? std::min(1.0, a_nrm) : 0.08 * std::min(1.0, a_nrm);
        for (int i = 0; i < d_slow; ++i) {
            gate[i] = sigmoid(g_logit[i] + empty_boost + 2.7 * a_eff + 0.4 * (mod - 0.5));
            s_out[i] = (1.0 - gate[i]) * s_rot[i] + gate[i] * cand[i];
        }
        std::vector<double> t_proj(d_slow, 0.0);
        W_st.mv_add(phi.data(), t_proj.data(), 0.06);
        for (int i = 0; i < d_slow; ++i) s_out[i] += t_proj[i];

        double pre_norm = norm2_v(s_out.data(), d_slow);
        double cap_scale = (pre_norm > 5.0 && pre_norm > 1e-12) ? (5.0 / pre_norm) : 1.0;
        if (cap_scale < 1.0) {
            for (double& v : s_out) v *= cap_scale;
        }

        if (elig) {
            // Compute exact local Jacobian J_F [d_slow x d_slow] = d s_out / d s_in
            std::vector<double> J_F(static_cast<size_t>(d_slow) * d_slow, 0.0);
            for (int i = 0; i < d_slow; ++i) {
                double dg_i = (cand[i] - s_rot[i]) * gate[i] * (1.0 - gate[i]);
                double om_g = 1.0 - gate[i];
                const double* wsg_row = &W_sg.w[static_cast<size_t>(i) * g_dim];
                double* j_row = &J_F[static_cast<size_t>(i) * d_slow];
                for (int m = 0; m < d_slow; ++m) {
                    double w_ss_im = reverse_order ? W_ss.w[static_cast<size_t>(m) * d_slow + i]
                                                   : W_ss.w[static_cast<size_t>(i) * d_slow + m];
                    j_row[m] = cap_scale * (om_g * w_ss_im + dg_i * wsg_row[m]);
                }
            }
            auto propagate_mat = [&](Mat& E) {
                std::vector<double> next(E.w.size(), 0.0);
                for (int i = 0; i < d_slow; ++i) {
                    const double* j_row = &J_F[static_cast<size_t>(i) * d_slow];
                    double* dst = &next[static_cast<size_t>(i) * E.cols];
                    for (int m = 0; m < d_slow; ++m) {
                        double j_im = j_row[m];
                        if (j_im == 0.0) continue;
                        const double* src = &E.w[static_cast<size_t>(m) * E.cols];
                        for (int c = 0; c < E.cols; ++c) dst[c] += j_im * src[c];
                    }
                }
                E.w.swap(next);
            };
            for (int rr = 0; rr < N_REG; ++rr) {
                if (elig->r_active[rr]) propagate_mat(elig->E_sh[rr]);
            }
            propagate_mat(elig->E_se);
            propagate_mat(elig->E_st);
            propagate_mat(elig->E_sg);
            propagate_mat(elig->E_bsg);

            // Add instantaneous step sensitivity for region r
            elig->r_active[r] = true;
            for (int i = 0; i < d_slow; ++i) {
                double gc = cap_scale * gate[i] * (1.0 - cand[i] * cand[i]);
                double* e_sh = &elig->E_sh[r].w[static_cast<size_t>(i) * D_FAST];
                for (int j = 0; j < D_FAST; ++j) e_sh[j] += gc * h_fast[j];
                double* e_se = &elig->E_se.w[static_cast<size_t>(i) * D_EDGE];
                for (int j = 0; j < D_EDGE; ++j) e_se[j] += gc * edge_ctx[j];
                double* e_st = &elig->E_st.w[static_cast<size_t>(i) * D_DT];
                double gt = gc + cap_scale * 0.06;
                for (int j = 0; j < D_DT; ++j) e_st[j] += gt * phi[j];

                double dg = cap_scale * (cand[i] - s_rot[i]) * gate[i] * (1.0 - gate[i]);
                double* e_sg = &elig->E_sg.w[static_cast<size_t>(i) * g_dim];
                for (int j = 0; j < g_dim; ++j) e_sg[j] += dg * g_in[j];
                elig->E_bsg.w[i] += dg;
            }
        }
        return s_out;
    }

    double update_region_local(int r, const std::vector<double>& x_in, const std::vector<double>& a_in,
                               const std::vector<double>& edge_ctx, double base_leak,
                               bool freeze_plast) {
        h_prev[r] = h[r];
        std::vector<double> x_hat(D_IN, 0.0);
        W_xpred[r].mv_add(h_prev[r].data(), x_hat.data(), 1.0);
        double e2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            double diff = x_in[d] - x_hat[d];
            e2 += diff * diff;
        }
        double err = std::sqrt(e2 / D_IN);
        double mod = sigmoid(4.0 * (err - mod_ema[r]));
        if (!freeze_plast) mod_ema[r] = 0.96 * mod_ema[r] + 0.04 * err;

        double x_nrm = norm2_v(x_in.data(), D_IN);
        double a_nrm = norm2_v(a_in.data(), static_cast<int>(a_in.size()));
        if (tempo_mode == TEMPO_ADAPTIVE_OMEGA ||
            tempo_mode == TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK ||
            tempo_mode == TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS) {
            double drive = std::min(1.0, 0.85 * x_nrm + 0.70 * a_nrm + 0.50 * err);
            double target_omega = 0.25 + 0.75 * sigmoid(4.5 * (drive - 0.25));
            omega[r] = 0.60 * omega[r] + 0.40 * target_omega;
        } else {
            omega[r] = 1.0;
        }

        double alpha_fast = (tempo_mode == TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS && x_nrm > 0.25)
                                ? std::min(0.95, base_leak)
                                : std::min(0.95, base_leak * omega[r]);
        std::vector<double> pre(D_FAST, 0.0);
        W_in[r].mv_add(x_in.data(), pre.data(), 1.0);
        W_msg[r].mv_add(a_in.data(), pre.data(), 1.0);
        W_rec[r].mv_add(h_prev[r].data(), pre.data(), 0.25);
        for (int i = 0; i < D_FAST; ++i) {
            h[r][i] = (1.0 - alpha_fast) * h_prev[r][i] + alpha_fast * std::tanh(pre[i]);
        }

        if (a_nrm > 0.15 || x_nrm > 0.25) {
            local_dwell_age[r] = (r == 2 && a_nrm <= 0.15) ? (local_dwell_age[r] + omega[r]) : omega[r];
        } else {
            local_dwell_age[r] = std::min(14.0, local_dwell_age[r] + omega[r]);
        }

        if (arm == ARM_NODE_LOCAL_MATCHED) {
            std::vector<double> s_prev(h_prev[r].begin() + D_FAST, h_prev[r].begin() + D_FAST + d_slow);
            std::vector<double> s_in_eff = s_prev;
            if (r >= 1 && a_nrm > 0.15) {
                for (int i = 0; i < d_slow; ++i) {
                    s_in_eff[i] = 0.20 * s_prev[i] + 0.95 * a_in[i];
                }
                auto transfer_loc_elig = [&](const PacketElig& src, PacketElig& dst, int max_rr) {
                    dst.zero();
                    for (int rr = 0; rr < max_rr; ++rr) {
                        dst.r_active[rr] = src.r_active[rr];
                        for (int i = 0; i < d_slow; ++i) {
                            double av = a_in[i];
                            double sc = 0.95 * 0.85 * (1.0 - av * av);
                            for (int j = 0; j < D_FAST; ++j)
                                dst.E_sh[rr].w[static_cast<size_t>(i) * D_FAST + j] = sc * src.E_sh[rr].w[static_cast<size_t>(i) * D_FAST + j];
                        }
                    }
                    auto scale_copy = [&](const Mat& sm, Mat& dm) {
                        for (int i = 0; i < d_slow; ++i) {
                            double av = a_in[i];
                            double sc = 0.95 * 0.85 * (1.0 - av * av);
                            for (int j = 0; j < sm.cols; ++j)
                                dm.w[static_cast<size_t>(i) * sm.cols + j] = sc * sm.w[static_cast<size_t>(i) * sm.cols + j];
                        }
                    };
                    scale_copy(src.E_se, dst.E_se);
                    scale_copy(src.E_st, dst.E_st);
                    scale_copy(src.E_sg, dst.E_sg);
                    scale_copy(src.E_bsg, dst.E_bsg);
                };
                if (r == 1) transfer_loc_elig(loc_elig[0], loc_elig[1], 1);
                else if (r == 2) transfer_loc_elig(loc_elig[1], loc_elig[2], 2);
                else if (r == 3) transfer_loc_elig(loc_elig[2], loc_elig[3], 3);
            }
            double dwell_for_F = (r == 3) ? local_dwell_age[2] : local_dwell_age[r];
            std::vector<double> s_out = apply_F(r, s_in_eff, h[r].data(), a_in,
                                                dwell_for_F, mod, edge_ctx,
                                                freeze_plast ? nullptr : &loc_elig[r], false);
            for (int i = 0; i < d_slow; ++i) h[r][D_FAST + i] = s_out[i];
        }

        if (!freeze_plast && x_nrm > 0.05) {
            double lr_x = 0.05;
            double hn2 = 0.25 + dot_v(h[r].data(), h[r].data(), d_node);
            double sc = lr_x / hn2;
            for (int d = 0; d < D_IN; ++d) {
                double err_d = x_in[d] - dot_v(&W_xpred[r].w[static_cast<size_t>(d) * d_node], h[r].data(), d_node);
                double* row = &W_xpred[r].w[static_cast<size_t>(d) * d_node];
                for (int j = 0; j < d_node; ++j) row[j] += sc * err_d * h[r][j];
            }
        }
        return mod;
    }

    std::vector<double> emit_act(int r) const {
        std::vector<double> a(d_act, 0.0);
        W_out[r].mv_add(h[r].data(), a.data(), 1.0);
        for (double& v : a) v = std::tanh(v);
        return a;
    }

    // Two-pool Readout forward pass
    void readout_forward(const std::vector<double>& z, std::vector<double>& h_y, std::vector<double>& y_pred) const {
        std::vector<double> h_y_pre = b_y1;
        W_y1_slow.mv_add(z.data(), h_y_pre.data(), 1.0);
        W_y1_fast.mv_add(z.data(), h_y_pre.data(), 1.0);
        h_y.resize(H_READOUT);
        for (int i = 0; i < H_READOUT; ++i) h_y[i] = std::tanh(h_y_pre[i]);
        y_pred = b_y2;
        W_ylin_slow.mv_add(z.data(), y_pred.data(), 1.0);
        W_ylin_fast.mv_add(z.data(), y_pred.data(), 1.0);
        W_y2_slow.mv_add(h_y.data(), y_pred.data(), 1.0);
        W_y2_fast.mv_add(h_y.data(), y_pred.data(), 1.0);
    }

    // Surprise-gated two-pool consolidation + decay during ALL ticks (no host replay loop!)
    void continuous_consolidation_step(double err_norm, bool has_err, bool is_silent) {
        if (has_err) {
            double surp = sigmoid(12.0 * (err_norm - err_r4_ema * 1.35));
            recent_surprise_ema = 0.85 * recent_surprise_ema + 0.15 * surp;
        } else if (is_silent) {
            recent_surprise_ema *= 0.988;
        }
        double gate_surp = std::max(0.0, 1.0 - 1.5 * recent_surprise_ema);
        double cons_gate = gate_surp * (is_silent ? 0.010 : 0.008);
        double fast_decay = is_silent ? 0.985 : 1.0;
        double slow_wd = is_silent ? 1e-6 : 2e-6;

        auto consolidate_mat = [&](Mat& W_s, Mat& W_f) {
            for (size_t i = 0; i < W_s.w.size(); ++i) {
                double transfer = cons_gate * W_f.w[i];
                W_s.w[i] = (1.0 - slow_wd) * W_s.w[i] + transfer;
                W_f.w[i] = (W_f.w[i] - transfer) * fast_decay;
            }
        };
        consolidate_mat(W_ylin_slow, W_ylin_fast);
        consolidate_mat(W_y1_slow, W_y1_fast);
        consolidate_mat(W_y2_slow, W_y2_fast);
    }

    // Apply online three-factor update from consequence error at R4
    void learn_online_consequence(const std::vector<double>& z, const std::vector<double>& h_y,
                                  const std::vector<double>& y_pred, const std::vector<double>& y_obs,
                                  const PacketElig* pkt_elig, const ReadoutLink* rl) {
        std::vector<double> d_y(D_OUT, 0.0);
        double loss = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            double err = y_pred[i] - y_obs[i];
            d_y[i] = err;
            loss += err * err;
        }
        double err_norm = std::sqrt(loss / D_OUT);
        double surp_now = (updates_done > 400) ? sigmoid(12.0 * (err_norm - err_r4_ema * 1.35)) : 0.0;
        double struct_gate = std::max(0.01, 1.0 - 1.5 * surp_now);
        train_loss_ema = 0.98 * train_loss_ema + 0.02 * (loss / D_OUT);
        err_r4_ema = 0.996 * err_r4_ema + 0.004 * err_norm;

        double lr = 0.032;
        if (arm == ARM_GRU_MATCHED || arm == ARM_GRU_TBPTT_MATCHED) {
            double z2 = dot_v(z.data(), z.data(), h_readout) + dot_v(h_y.data(), h_y.data(), H_READOUT);
            lr = lr / std::max(1.0, z2 / 40.0);
        }
        double wd_lin = 3e-4;
        double wd_mlp = 2e-3;
        std::vector<double> d_hy(H_READOUT, 0.0);
        W_y2_slow.tmv_add(d_y.data(), d_hy.data(), 1.0);
        W_y2_fast.tmv_add(d_y.data(), d_hy.data(), 1.0);

        for (int i = 0; i < D_OUT; ++i) {
            b_y2[i] -= lr * struct_gate * d_y[i];
            double* r_ls = &W_ylin_slow.w[static_cast<size_t>(i) * h_readout];
            double* r_lf = &W_ylin_fast.w[static_cast<size_t>(i) * h_readout];
            for (int j = 0; j < h_readout; ++j) {
                r_ls[j] = (1.0 - lr * wd_lin) * r_ls[j] - lr * 0.35 * struct_gate * d_y[i] * z[j];
                r_lf[j] = (1.0 - lr * wd_lin) * r_lf[j] - lr * 0.65 * d_y[i] * z[j];
            }
            double* r_2s = &W_y2_slow.w[static_cast<size_t>(i) * H_READOUT];
            double* r_2f = &W_y2_fast.w[static_cast<size_t>(i) * H_READOUT];
            for (int j = 0; j < H_READOUT; ++j) {
                r_2s[j] = (1.0 - lr * wd_mlp) * r_2s[j] - lr * 0.35 * struct_gate * d_y[i] * h_y[j];
                r_2f[j] = (1.0 - lr * wd_mlp) * r_2f[j] - lr * 0.65 * d_y[i] * h_y[j];
            }
        }

        std::vector<double> d_hy_pre(H_READOUT, 0.0);
        for (int i = 0; i < H_READOUT; ++i) d_hy_pre[i] = d_hy[i] * (1.0 - h_y[i] * h_y[i]);

        std::vector<double> d_z(h_readout, 0.0);
        W_ylin_slow.tmv_add(d_y.data(), d_z.data(), 1.0);
        W_ylin_fast.tmv_add(d_y.data(), d_z.data(), 1.0);
        W_y1_slow.tmv_add(d_hy_pre.data(), d_z.data(), 1.0);
        W_y1_fast.tmv_add(d_hy_pre.data(), d_z.data(), 1.0);

        for (int i = 0; i < H_READOUT; ++i) {
            b_y1[i] -= lr * struct_gate * d_hy_pre[i];
            double* r_1s = &W_y1_slow.w[static_cast<size_t>(i) * h_readout];
            double* r_1f = &W_y1_fast.w[static_cast<size_t>(i) * h_readout];
            for (int j = 0; j < h_readout; ++j) {
                r_1s[j] = (1.0 - lr * wd_mlp) * r_1s[j] - lr * 0.35 * struct_gate * d_hy_pre[i] * z[j];
                r_1f[j] = (1.0 - lr * wd_mlp) * r_1f[j] - lr * 0.65 * d_hy_pre[i] * z[j];
            }
        }

        auto cap_mat_row = [&](Mat& M, double max_rn) {
            for (int r = 0; r < M.rows; ++r) {
                double* row = &M.w[static_cast<size_t>(r) * M.cols];
                double rn = norm2_v(row, M.cols);
                if (rn > max_rn && rn > 1e-12) {
                    double sc = max_rn / rn;
                    for (int c = 0; c < M.cols; ++c) row[c] *= sc;
                }
            }
        };
        auto spec_cap = [&](Mat& U, double max_sn) {
            std::vector<double> u_vec(U.rows, 1.0 / std::sqrt(static_cast<double>(U.rows)));
            std::vector<double> v_vec(U.cols, 0.0);
            double sn = 0.0;
            for (int it = 0; it < 4; ++it) {
                std::fill(v_vec.begin(), v_vec.end(), 0.0);
                U.tmv_add(u_vec.data(), v_vec.data(), 1.0);
                l2_norm_inplace(v_vec, 1.0);
                std::fill(u_vec.begin(), u_vec.end(), 0.0);
                U.mv_add(v_vec.data(), u_vec.data(), 1.0);
                sn = norm2_v(u_vec.data(), U.rows);
                l2_norm_inplace(u_vec, 1.0);
            }
            if (sn > max_sn && sn > 1e-12) {
                double sc = max_sn / sn;
                for (double& x : U.w) x *= sc;
            }
        };

        if (arm == ARM_GRU_MATCHED) {
            double lr_g = 0.060 * struct_gate;
            double wd_g = 1e-5;
            norm_cap(d_z, 1.5);
            auto update_gru_mat = [&](Mat& W, const Mat& E, double cap_w) {
                for (int i = 0; i < h_gru_dim; ++i) {
                    double dz = d_z[i];
                    double* w_row = &W.w[static_cast<size_t>(i) * W.cols];
                    const double* e_row = &E.w[static_cast<size_t>(i) * E.cols];
                    for (int j = 0; j < W.cols; ++j) {
                        double g = std::clamp(dz * e_row[j], -0.20, 0.20);
                        w_row[j] = std::clamp((1.0 - wd_g) * w_row[j] - lr_g * g, -cap_w, cap_w);
                    }
                }
            };
            auto update_gru_vec = [&](std::vector<double>& b, const std::vector<double>& eb, double cap_b) {
                for (int i = 0; i < h_gru_dim; ++i) {
                    double g = std::clamp(d_z[i] * eb[i], -0.20, 0.20);
                    b[i] = std::clamp((1.0 - wd_g) * b[i] - 0.10 * lr_g * g, -cap_b, cap_b);
                }
            };
            update_gru_mat(W_gh, E_Wgh, 2.0); cap_mat_row(W_gh, 1.5);
            update_gru_mat(U_gh, E_Ugh, 1.0); spec_cap(U_gh, 0.85);
            update_gru_vec(b_gh, E_bgh, 0.25);
            update_gru_mat(W_gz, E_Wgz, 2.0);
            update_gru_mat(U_gz, E_Ugz, 1.0);
            update_gru_vec(b_gz, E_bgz, 3.0);
            update_gru_mat(W_gr, E_Wgr, 2.0);
            update_gru_mat(U_gr, E_Ugr, 1.0);
            update_gru_vec(b_gr, E_bgr, 3.0);
        } else if (arm == ARM_GRU_TBPTT_MATCHED && tbptt_len > 0) {
            const int gru_in = 4 * D_IN;
            Mat g_Wgz(h_gru_dim, gru_in), g_Ugz(h_gru_dim, h_gru_dim);
            Mat g_Wgr(h_gru_dim, gru_in), g_Ugr(h_gru_dim, h_gru_dim);
            Mat g_Wgh(h_gru_dim, gru_in), g_Ugh(h_gru_dim, h_gru_dim);
            std::vector<double> g_bgz(h_gru_dim, 0.0), g_bgr(h_gru_dim, 0.0), g_bgh(h_gru_dim, 0.0);

            std::vector<double> dh = d_z;
            norm_cap(dh, 2.0);
            std::vector<double> dh_prev(h_gru_dim, 0.0);
            std::vector<double> dz_pre(h_gru_dim, 0.0), dr_pre(h_gru_dim, 0.0), dc_pre(h_gru_dim, 0.0);
            std::vector<double> d_rh(h_gru_dim, 0.0), rh_tmp(h_gru_dim, 0.0);

            for (int step = 0; step < tbptt_len; ++step) {
                int idx = (tbptt_head + TBPTT_W - 1 - step) % TBPTT_W;
                const GruFrame& fr = tbptt_buf[idx];
                for (int i = 0; i < h_gru_dim; ++i) {
                    double z_g = fr.omega * fr.sig_z[i];
                    dh_prev[i] = dh[i] * (1.0 - z_g);
                    double dz_g = dh[i] * (fr.c_g[i] - fr.h_prev[i]);
                    dz_pre[i] = dz_g * fr.omega * fr.sig_z[i] * (1.0 - fr.sig_z[i]);
                    double dc_g = dh[i] * z_g;
                    dc_pre[i] = dc_g * (1.0 - fr.c_g[i] * fr.c_g[i]);
                    rh_tmp[i] = fr.r_g[i] * fr.h_prev[i];
                }
                std::fill(d_rh.begin(), d_rh.end(), 0.0);
                U_gh.tmv_add(dc_pre.data(), d_rh.data(), 1.0);
                for (int i = 0; i < h_gru_dim; ++i) {
                    dh_prev[i] += d_rh[i] * fr.r_g[i];
                    dr_pre[i] = d_rh[i] * fr.h_prev[i] * fr.r_g[i] * (1.0 - fr.r_g[i]);
                }
                U_gr.tmv_add(dr_pre.data(), dh_prev.data(), 1.0);
                U_gz.tmv_add(dz_pre.data(), dh_prev.data(), 1.0);

                for (int i = 0; i < h_gru_dim; ++i) {
                    double dzp = dz_pre[i], drp = dr_pre[i], dcp = dc_pre[i];
                    g_bgz[i] += dzp;
                    g_bgr[i] += drp;
                    g_bgh[i] += dcp;
                    double* gwz = &g_Wgz.w[static_cast<size_t>(i) * gru_in];
                    double* gwr = &g_Wgr.w[static_cast<size_t>(i) * gru_in];
                    double* gwh = &g_Wgh.w[static_cast<size_t>(i) * gru_in];
                    for (int j = 0; j < gru_in; ++j) {
                        double xj = fr.x_cat[j];
                        gwz[j] += dzp * xj;
                        gwr[j] += drp * xj;
                        gwh[j] += dcp * xj;
                    }
                    double* guz = &g_Ugz.w[static_cast<size_t>(i) * h_gru_dim];
                    double* gur = &g_Ugr.w[static_cast<size_t>(i) * h_gru_dim];
                    double* guh = &g_Ugh.w[static_cast<size_t>(i) * h_gru_dim];
                    for (int j = 0; j < h_gru_dim; ++j) {
                        double hpj = fr.h_prev[j];
                        guz[j] += dzp * hpj;
                        gur[j] += drp * hpj;
                        guh[j] += dcp * rh_tmp[j];
                    }
                }
                norm_cap(dh_prev, 5.0);
                dh.swap(dh_prev);
            }

            auto sq_sum = [](const std::vector<double>& v) {
                double s = 0.0;
                for (double x : v) s += x * x;
                return s;
            };
            double g2 = sq_sum(g_Wgz.w) + sq_sum(g_Ugz.w) + sq_sum(g_bgz) +
                        sq_sum(g_Wgr.w) + sq_sum(g_Ugr.w) + sq_sum(g_bgr) +
                        sq_sum(g_Wgh.w) + sq_sum(g_Ugh.w) + sq_sum(g_bgh);
            double gnorm = std::sqrt(g2);
            double gscale = (gnorm > 5.0 && gnorm > 1e-12) ? (5.0 / gnorm) : 1.0;

            double lr_tbptt = 0.035 * struct_gate;
            auto mom_upd = [&](std::vector<double>& w, std::vector<double>& m, const std::vector<double>& g,
                               double lo, double hi, double wd, double lr_sc) {
                for (size_t i = 0; i < w.size(); ++i) {
                    double gi = g[i] * gscale;
                    m[i] = 0.60 * m[i] + gi;
                    w[i] = std::clamp((1.0 - wd) * w[i] - lr_tbptt * lr_sc * m[i], lo, hi);
                }
            };
            mom_upd(W_gz.w, v_Wgz.w, g_Wgz.w, -2.0, 2.0, 1e-5, 1.0); cap_mat_row(W_gz, 1.4);
            mom_upd(U_gz.w, v_Ugz.w, g_Ugz.w, -1.0, 1.0, 1e-5, 1.0); spec_cap(U_gz, 0.90);
            mom_upd(b_gz,   v_bgz,   g_bgz,   -3.5, -1.0, 0.0, 0.20);
            mom_upd(W_gr.w, v_Wgr.w, g_Wgr.w, -2.0, 2.0, 1e-5, 1.0); cap_mat_row(W_gr, 1.4);
            mom_upd(U_gr.w, v_Ugr.w, g_Ugr.w, -1.0, 1.0, 1e-5, 1.0); spec_cap(U_gr, 0.90);
            mom_upd(b_gr,   v_bgr,   g_bgr,   -2.0, 2.0, 0.0, 0.20);
            mom_upd(W_gh.w, v_Wgh.w, g_Wgh.w, -2.0, 2.0, 1e-5, 1.0); cap_mat_row(W_gh, 1.5);
            mom_upd(U_gh.w, v_Ugh.w, g_Ugh.w, -1.0, 1.0, 1e-5, 1.0); spec_cap(U_gh, 0.85);
            mom_upd(b_gh,   v_bgh,   g_bgh,   -0.2, 0.2, 0.0, 0.10);
        } else if ((arm == ARM_PACKET_CARRIED || arm == ARM_NODE_LOCAL_MATCHED ||
                    arm == ARM_ORDER_REVERSED || arm == ARM_TIME_ONLY) && pkt_elig) {
            std::vector<double> d_s(d_slow, 0.0);
            for (int i = 0; i < d_slow; ++i) d_s[i] = d_z[D_FAST + i];
            norm_cap(d_s, 1.5);
            double lr_f = lr * 0.45 * struct_gate;
            double wd_f = 2e-4;
            auto cap_row = [](double* row, int cols, double max_n) {
                double n = norm2_v(row, cols);
                if (n > max_n && n > 1e-12) {
                    double sc = max_n / n;
                    for (int j = 0; j < cols; ++j) row[j] *= sc;
                }
            };
            for (int r = 0; r < N_REG; ++r) {
                if (!pkt_elig->r_active[r]) continue;
                for (int i = 0; i < d_slow; ++i) {
                    double ds = d_s[i];
                    double* w_row = &W_sh[r].w[static_cast<size_t>(i) * D_FAST];
                    const double* e_row = &pkt_elig->E_sh[r].w[static_cast<size_t>(i) * D_FAST];
                    for (int j = 0; j < D_FAST; ++j) {
                        double g = std::clamp(ds * e_row[j], -0.4, 0.4);
                        w_row[j] = (1.0 - lr_f * wd_f) * w_row[j] - lr_f * g;
                    }
                    cap_row(w_row, D_FAST, 0.90);
                }
            }
            for (int i = 0; i < d_slow; ++i) {
                double ds = d_s[i];
                double* w_se = &W_se.w[static_cast<size_t>(i) * D_EDGE];
                const double* e_se = &pkt_elig->E_se.w[static_cast<size_t>(i) * D_EDGE];
                for (int j = 0; j < D_EDGE; ++j)
                    w_se[j] = (1.0 - lr_f * wd_f) * w_se[j] - lr_f * std::clamp(ds * e_se[j], -0.4, 0.4);
                cap_row(w_se, D_EDGE, 0.50);

                double* w_st = &W_st.w[static_cast<size_t>(i) * D_DT];
                const double* e_st = &pkt_elig->E_st.w[static_cast<size_t>(i) * D_DT];
                for (int j = 0; j < D_DT; ++j)
                    w_st[j] = (1.0 - lr_f * wd_f) * w_st[j] - lr_f * std::clamp(ds * e_st[j], -0.4, 0.4);
                cap_row(w_st, D_DT, 0.55);

                double* w_sg = &W_sg.w[static_cast<size_t>(i) * W_sg.cols];
                const double* e_sg = &pkt_elig->E_sg.w[static_cast<size_t>(i) * W_sg.cols];
                for (int j = 0; j < W_sg.cols; ++j)
                    w_sg[j] = (1.0 - lr_f * wd_f) * w_sg[j] - lr_f * 0.4 * std::clamp(ds * e_sg[j], -0.4, 0.4);
                cap_row(w_sg, W_sg.cols, 0.90);
                b_sg[i] = std::clamp(b_sg[i] - lr_f * 0.4 * std::clamp(ds * pkt_elig->E_bsg.w[i], -0.4, 0.4), -3.2, -2.0);
            }

            if ((arm == ARM_PACKET_CARRIED || arm == ARM_ORDER_REVERSED) && rl) {
                int n_val = 0;
                for (int k = 0; k < K_SLOTS; ++k) if (rl->slot_valid[k] > 0.5) n_val++;
                if (n_val >= 2) {
                    std::array<double, K_SLOTS> g_k{};
                    double g_bar = 0.0;
                    for (int k = 0; k < K_SLOTS; ++k) {
                        if (rl->slot_valid[k] < 0.5) continue;
                        g_k[k] = dot_v(d_s.data(), rl->slot_p[k].data(), d_slow);
                        g_bar += rl->alpha[k] * g_k[k];
                    }
                    double lr_kq = 0.045 * struct_gate;
                    for (int k = 0; k < K_SLOTS; ++k) {
                        if (rl->slot_valid[k] < 0.5) continue;
                        double d_logit = rl->alpha[k] * (g_k[k] - g_bar) / 0.15;
                        for (int d = 0; d < D_KEY; ++d) {
                            double dq = d_logit * rl->slot_key[k][d];
                            double* q_row = &W_query.w[static_cast<size_t>(d) * W_query.cols];
                            for (int j = 0; j < W_query.cols; ++j) q_row[j] -= lr_kq * dq * rl->q_in[j];

                            double dk = d_logit * rl->q_ctx[d];
                            double* k_row = &W_key.w[static_cast<size_t>(d) * W_key.cols];
                            for (int j = 0; j < W_key.cols; ++j) k_row[j] -= lr_kq * dk * rl->slot_key_in[k][j];
                        }
                    }
                }
            }
        }
        continuous_consolidation_step(err_norm, (updates_done > 400), false);
        updates_done++;
    }

    // Step entire 5-region continuous medium (or GRU_MATCHED / GRU_TBPTT_MATCHED) by ONE global tick!
    // Returns predicted y if consequence occurs on this tick (or always computes R4 readout).
    std::vector<double> step_tick(const TickInput& ti, bool freeze_plast) {
        std::vector<double> zero_act(d_act, 0.0);
        std::vector<double> zero_edge(D_EDGE, 0.0);
        std::vector<double> zero_in(D_IN, 0.0);

        double total_ext = 0.0;
        for (int r = 0; r < N_REG; ++r) total_ext += norm2_v(ti.x_ext[r].data(), D_IN);
        bool is_silent = (total_ext < 1e-6);

        if (arm == ARM_GRU_MATCHED || arm == ARM_GRU_TBPTT_MATCHED) {
            // Readout BEFORE stepping tick t (matches R4 axonal 1-tick delay from t_r3 -> t_r4!)
            std::vector<double> h_y, y_pred;
            readout_forward(h_gru, h_y, y_pred);
            if (!freeze_plast) {
                if (ti.has_consequence) {
                    learn_online_consequence(h_gru, h_y, y_pred, ti.y_obs, nullptr, nullptr);
                } else {
                    continuous_consolidation_step(0.0, false, is_silent);
                }
            }

            h_gru_prev = h_gru;
            const int gru_in = 4 * D_IN;
            std::vector<double> x_cat(gru_in, 0.0);
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < D_IN; ++j) x_cat[r * D_IN + j] = ti.x_ext[r][j];

            if (tempo_mode == TEMPO_ADAPTIVE_OMEGA ||
                tempo_mode == TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK ||
                tempo_mode == TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS) {
                double drive = std::min(1.0, 0.7 * total_ext);
                double targ = 0.25 + 0.75 * sigmoid(4.5 * (drive - 0.25));
                omega_gru = 0.60 * omega_gru + 0.40 * targ;
            } else {
                omega_gru = 1.0;
            }
            if (is_silent) { omega_sum_silent += omega_gru; ticks_silent++; }
            else           { omega_sum_active += omega_gru; ticks_active++; }

            std::vector<double> z_pre = b_gz, r_pre = b_gr;
            W_gz.mv_add(x_cat.data(), z_pre.data(), 1.0);
            U_gz.mv_add(h_gru_prev.data(), z_pre.data(), 1.0);
            W_gr.mv_add(x_cat.data(), r_pre.data(), 1.0);
            U_gr.mv_add(h_gru_prev.data(), r_pre.data(), 1.0);

            std::vector<double> sig_z(h_gru_dim), z_g(h_gru_dim), r_g(h_gru_dim), rh(h_gru_dim);
            for (int i = 0; i < h_gru_dim; ++i) {
                sig_z[i] = sigmoid(z_pre[i]);
                z_g[i] = omega_gru * sig_z[i];
                r_g[i] = sigmoid(r_pre[i]);
                rh[i] = r_g[i] * h_gru_prev[i];
            }
            std::vector<double> c_pre = b_gh;
            W_gh.mv_add(x_cat.data(), c_pre.data(), 1.0);
            U_gh.mv_add(rh.data(), c_pre.data(), 1.0);
            std::vector<double> c_g(h_gru_dim);
            for (int i = 0; i < h_gru_dim; ++i) {
                c_g[i] = std::tanh(c_pre[i]);
                h_gru[i] = (1.0 - z_g[i]) * h_gru_prev[i] + z_g[i] * c_g[i];
            }

            if (arm == ARM_GRU_TBPTT_MATCHED) {
                GruFrame& fr = tbptt_buf[tbptt_head];
                fr.x_cat = x_cat;
                fr.h_prev = h_gru_prev;
                fr.sig_z = sig_z;
                fr.r_g = r_g;
                fr.c_g = c_g;
                fr.omega = omega_gru;
                tbptt_head = (tbptt_head + 1) % TBPTT_W;
                if (tbptt_len < TBPTT_W) tbptt_len++;
            } else if (!freeze_plast) {
                for (int i = 0; i < h_gru_dim; ++i) {
                    double dc = 1.0 - c_g[i] * c_g[i];
                    double u_ii = U_gh.w[static_cast<size_t>(i) * h_gru_dim + i];
                    double lam = std::clamp((1.0 - z_g[i]) + z_g[i] * dc * u_ii * r_g[i], 0.0, 0.98);

                    double dz_i = (c_g[i] - h_gru_prev[i]) * omega_gru * sig_z[i] * (1.0 - sig_z[i]);
                    double dch_i = z_g[i] * dc;
                    double dr_i = dch_i * u_ii * h_gru_prev[i] * r_g[i] * (1.0 - r_g[i]);

                    E_bgz[i] = std::clamp(lam * E_bgz[i] + dz_i, -4.0, 4.0);
                    E_bgr[i] = std::clamp(lam * E_bgr[i] + dr_i, -4.0, 4.0);
                    E_bgh[i] = std::clamp(lam * E_bgh[i] + dch_i, -4.0, 4.0);

                    double* ewz = &E_Wgz.w[static_cast<size_t>(i) * gru_in];
                    double* ewr = &E_Wgr.w[static_cast<size_t>(i) * gru_in];
                    double* ewh = &E_Wgh.w[static_cast<size_t>(i) * gru_in];
                    for (int j = 0; j < gru_in; ++j) {
                        ewz[j] = std::clamp(lam * ewz[j] + dz_i * x_cat[j], -4.0, 4.0);
                        ewr[j] = std::clamp(lam * ewr[j] + dr_i * x_cat[j], -4.0, 4.0);
                        ewh[j] = std::clamp(lam * ewh[j] + dch_i * x_cat[j], -4.0, 4.0);
                    }
                    double* euz = &E_Ugz.w[static_cast<size_t>(i) * h_gru_dim];
                    double* eur = &E_Ugr.w[static_cast<size_t>(i) * h_gru_dim];
                    double* euh = &E_Ugh.w[static_cast<size_t>(i) * h_gru_dim];
                    for (int j = 0; j < h_gru_dim; ++j) {
                        euz[j] = std::clamp(lam * euz[j] + dz_i * h_gru_prev[j], -4.0, 4.0);
                        eur[j] = std::clamp(lam * eur[j] + dr_i * h_gru_prev[j], -4.0, 4.0);
                        euh[j] = std::clamp(lam * euh[j] + dch_i * rh[j], -4.0, 4.0);
                    }
                }
            }

            tick_t++;
            return y_pred;
        }

        // Capture arriving link inputs from previous tick
        LinkPacket arr_01 = std::move(link_01);
        link_01.init(d_act, d_slow);
        LinkPacket arr_12 = std::move(link_12);
        link_12.init(d_act, d_slow);
        ReadoutLink arr_34 = std::move(link_34);
        link_34.init(h_readout);

        // ---- R4: Consequence & Predictive Readout (uses arr_34 from t-1) ----
        double mean_om = 0.2 * (omega[0] + omega[1] + omega[2] + omega[3] + omega[4]);
        if (is_silent) { omega_sum_silent += mean_om; ticks_silent++; }
        else           { omega_sum_active += mean_om; ticks_active++; }

        update_region_local(4, ti.x_ext[4], zero_act, zero_edge, 0.70, freeze_plast);

        std::vector<double> y_pred(D_OUT, 0.0);
        if (arr_34.valid) {
            std::vector<double> h_y;
            readout_forward(arr_34.z_r3, h_y, y_pred);
            if (!freeze_plast) {
                if (ti.has_consequence) {
                    learn_online_consequence(arr_34.z_r3, h_y, y_pred, ti.y_obs, &arr_34.elig, &arr_34);
                } else {
                    continuous_consolidation_step(0.0, false, is_silent);
                }
            }
        } else if (!freeze_plast) {
            continuous_consolidation_step(0.0, false, is_silent);
        }

        // ---- R3: Post-Hub (runs BEFORE R2's tick-t advance so slot age_dt == exact dwell dt!) ----
        double x3_nrm = norm2_v(ti.x_ext[3].data(), D_IN);
        double m3 = update_region_local(3, ti.x_ext[3], act_r2_prev, E_edge[3], 0.80, freeze_plast);

        if (x3_nrm > 0.25) {
            link_34.valid = true;
            std::vector<double> p3(d_slow, 0.0);

            if (arm == ARM_NODE_LOCAL_MATCHED) {
                link_34.z_r3 = h[3];
                link_34.elig = loc_elig[3];
            } else {
                link_34.q_in.resize(D_FAST + D_IN);
                for (int i = 0; i < D_FAST; ++i) link_34.q_in[i] = h[3][i];
                for (int i = 0; i < D_IN; ++i) link_34.q_in[D_FAST + i] = ti.x_ext[3][i];
                link_34.q_ctx.assign(D_KEY, 0.0);
                W_query.mv_add(link_34.q_in.data(), link_34.q_ctx.data(), 1.0);
                l2_norm_inplace(link_34.q_ctx, 1.0);

                std::array<double, K_SLOTS> logits{};
                double max_logit = -1e9;
                int n_val = 0;
                int single_k = -1;
                for (int k = 0; k < K_SLOTS; ++k) {
                    link_34.slot_valid[k] = hub_slots[k].valid ? 1.0 : 0.0;
                    if (!hub_slots[k].valid) {
                        link_34.alpha[k] = 0.0;
                        continue;
                    }
                    n_val++;
                    single_k = k;
                    link_34.slot_p[k] = hub_slots[k].p_pkt;
                    link_34.slot_key[k] = hub_slots[k].key_ctx;
                    link_34.slot_key_in[k] = hub_slots[k].key_in;
                    double sim = dot_v(link_34.q_ctx.data(), hub_slots[k].key_ctx.data(), D_KEY);
                    logits[k] = sim / 0.15 + 0.10 * std::log(std::max(1e-4, hub_slots[k].salience));
                    if (logits[k] > max_logit) max_logit = logits[k];
                }

                std::vector<double> p_att(d_slow, 0.0);
                double age_att_exp = 0.0;
                double age_att_phys = 0.0;
                link_34.elig.zero();

                if (n_val > 0) {
                    double sum_exp = 0.0;
                    int best_k = -1;
                    double best_alpha = -1.0;
                    for (int k = 0; k < K_SLOTS; ++k) {
                        if (!hub_slots[k].valid) continue;
                        link_34.alpha[k] = std::exp(logits[k] - max_logit);
                        sum_exp += link_34.alpha[k];
                    }
                    for (int k = 0; k < K_SLOTS; ++k) {
                        if (!hub_slots[k].valid) continue;
                        link_34.alpha[k] /= std::max(1e-12, sum_exp);
                        if (link_34.alpha[k] > best_alpha) { best_alpha = link_34.alpha[k]; best_k = k; }

                        double ak = link_34.alpha[k];
                        age_att_exp += ak * hub_slots[k].age_exp;
                        age_att_phys += ak * hub_slots[k].age_phys;
                        if (arm != ARM_HISTORY_DISABLED && arm != ARM_TIME_ONLY) {
                            for (int i = 0; i < d_slow; ++i) p_att[i] += ak * hub_slots[k].p_pkt[i];
                            if (!freeze_plast) {
                                for (int rr = 0; rr < N_REG; ++rr) {
                                    if (!hub_slots[k].elig.r_active[rr]) continue;
                                    link_34.elig.r_active[rr] = true;
                                    for (size_t idx = 0; idx < link_34.elig.E_sh[rr].w.size(); ++idx)
                                        link_34.elig.E_sh[rr].w[idx] += ak * hub_slots[k].elig.E_sh[rr].w[idx];
                                }
                                for (size_t idx = 0; idx < link_34.elig.E_se.w.size(); ++idx)
                                    link_34.elig.E_se.w[idx] += ak * hub_slots[k].elig.E_se.w[idx];
                                for (size_t idx = 0; idx < link_34.elig.E_st.w.size(); ++idx)
                                    link_34.elig.E_st.w[idx] += ak * hub_slots[k].elig.E_st.w[idx];
                                for (size_t idx = 0; idx < link_34.elig.E_sg.w.size(); ++idx)
                                    link_34.elig.E_sg.w[idx] += ak * hub_slots[k].elig.E_sg.w[idx];
                                for (size_t idx = 0; idx < link_34.elig.E_bsg.w.size(); ++idx)
                                    link_34.elig.E_bsg.w[idx] += ak * hub_slots[k].elig.E_bsg.w[idx];
                            }
                        }
                    }

                    if (!freeze_plast && n_val == 1 && single_k >= 0) {
                        // True InfoNCE contrastive alignment over recent_keys (prevents P_post/P_m constant collapse!)
                        double lr_align = 0.08;
                        const auto& k_pos = hub_slots[single_k].key_ctx;
                        const auto& kin_pos = hub_slots[single_k].key_in;
                        const double tau_nce = 0.20;
                        double pos_s = dot_v(link_34.q_ctx.data(), k_pos.data(), D_KEY) / tau_nce;
                        int n_neg = std::min(6, static_cast<int>(recent_keys.size()));
                        std::vector<double> neg_s(n_neg, 0.0);
                        std::vector<int> neg_ids(n_neg, 0);
                        double max_s = pos_s;
                        for (int nn = 0; nn < n_neg; ++nn) {
                            neg_ids[nn] = rng.randint(0, static_cast<int>(recent_keys.size()) - 1);
                            neg_s[nn] = dot_v(link_34.q_ctx.data(), recent_keys[neg_ids[nn]].data(), D_KEY) / tau_nce;
                            if (neg_s[nn] > max_s) max_s = neg_s[nn];
                        }
                        double sum_e = std::exp(pos_s - max_s);
                        for (int nn = 0; nn < n_neg; ++nn) sum_e += std::exp(neg_s[nn] - max_s);
                        double p_pos = std::exp(pos_s - max_s) / sum_e;
                        std::vector<double> d_q(D_KEY, 0.0);
                        for (int d = 0; d < D_KEY; ++d) d_q[d] = (p_pos - 1.0) * k_pos[d];
                        for (int nn = 0; nn < n_neg; ++nn) {
                            double p_neg = std::exp(neg_s[nn] - max_s) / sum_e;
                            for (int d = 0; d < D_KEY; ++d) d_q[d] += p_neg * recent_keys[neg_ids[nn]][d];
                        }
                        for (int d = 0; d < D_KEY; ++d) {
                            double* q_row = &W_query.w[static_cast<size_t>(d) * W_query.cols];
                            for (int j = 0; j < W_query.cols; ++j)
                                q_row[j] = 0.9995 * q_row[j] - lr_align * d_q[d] * link_34.q_in[j];
                            double* k_row = &W_key.w[static_cast<size_t>(d) * W_key.cols];
                            double dk = (p_pos - 1.0) * link_34.q_ctx[d];
                            for (int j = 0; j < W_key.cols; ++j)
                                k_row[j] = 0.9995 * k_row[j] - 0.5 * lr_align * dk * kin_pos[j];
                        }
                    }

                    if (best_k >= 0) {
                        hub_slots[best_k].valid = false;
                    }
                }

                double age_att_F = (tempo_mode == TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK ||
                                    tempo_mode == TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS) ? age_att_phys : age_att_exp;
                if (arm == ARM_HISTORY_DISABLED) {
                    p3.assign(d_slow, 0.0);
                } else if (arm == ARM_TIME_ONLY) {
                    std::vector<double> p_zero(d_slow, 0.0);
                    p3 = apply_F(3, p_zero, h[3].data(), act_r2_prev, age_att_F, m3, E_edge[3],
                                 freeze_plast ? nullptr : &link_34.elig, false);
                } else {
                    p3 = apply_F(3, p_att, h[3].data(), act_r2_prev, age_att_F, m3, E_edge[3],
                                 freeze_plast ? nullptr : &link_34.elig,
                                 arm == ARM_ORDER_REVERSED);
                }
                link_34.z_r3.resize(h_readout);
                for (int i = 0; i < D_FAST; ++i) link_34.z_r3[i] = h[3][i];
                for (int i = 0; i < d_slow; ++i) link_34.z_r3[D_FAST + i] = p3[i];
            }
        }

        // ---- R2: Convergent Hub X (Region-owned K=4 packet slot bank, ZERO path_id) ----
        const auto& r2_msg = arr_12.valid ? arr_12.a_msg : zero_act;
        const auto& r2_edge = arr_12.valid ? E_edge[2] : zero_edge;
        double m2 = update_region_local(2, ti.x_ext[2], r2_msg, r2_edge, 0.72, freeze_plast);

        if (arm != ARM_NODE_LOCAL_MATCHED) {
            if (arr_12.valid) {
                int slot_idx = -1;
                double min_score = 1e9;
                for (int k = 0; k < K_SLOTS; ++k) {
                    if (!hub_slots[k].valid) { slot_idx = k; break; }
                    double sc = hub_slots[k].salience / (1.0 + 0.10 * hub_slots[k].age_exp);
                    if (sc < min_score) { min_score = sc; slot_idx = k; }
                }
                auto& sl = hub_slots[slot_idx];
                sl.valid = true;
                sl.just_arrived = true;
                sl.p_pkt = arr_12.p_pkt;
                sl.key_ctx = arr_12.key_ctx;
                sl.key_in = arr_12.key_in;
                sl.a_arrival = arr_12.a_msg;
                sl.age_exp = 0.0;
                sl.age_phys = 0.0;
                sl.salience = 1.0;
                sl.elig = arr_12.elig;

                if (!freeze_plast) {
                    if (static_cast<int>(recent_keys.size()) < 16) recent_keys.push_back(sl.key_ctx);
                    else { recent_keys[recent_key_ptr % 16] = sl.key_ctx; recent_key_ptr++; }
                }
            }

            for (int k = 0; k < K_SLOTS; ++k) {
                auto& sl = hub_slots[k];
                if (!sl.valid) continue;
                sl.age_exp += omega[2];
                sl.age_phys += 1.0;
                sl.salience *= std::pow(0.97, omega[2]);
                if (sl.age_exp > 24.0 || sl.age_phys > 24.0 || sl.salience < 0.04) {
                    sl.valid = false;
                    continue;
                }
                if (arm != ARM_HISTORY_DISABLED && arm != ARM_TIME_ONLY) {
                    const auto& msg_sl = sl.just_arrived ? sl.a_arrival : zero_act;
                    const auto& edge_sl = sl.just_arrived ? E_edge[2] : zero_edge;
                    double dt_for_F = (tempo_mode == TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK ||
                                       tempo_mode == TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS) ? sl.age_phys : sl.age_exp;
                    sl.p_pkt = apply_F(2, sl.p_pkt, h[2].data(), msg_sl, dt_for_F, m2, edge_sl,
                                       freeze_plast ? nullptr : &sl.elig,
                                       arm == ARM_ORDER_REVERSED);
                }
                sl.just_arrived = false;
            }
        }
        act_r2_prev = emit_act(2);

        // ---- R1: Pre-Hub ----
        double x1_nrm = norm2_v(ti.x_ext[1].data(), D_IN);
        const auto& r1_msg = arr_01.valid ? arr_01.a_msg : zero_act;
        double m1 = update_region_local(1, ti.x_ext[1], r1_msg, E_edge[1], 0.85, freeze_plast);
        if (arr_01.valid || x1_nrm > 0.25) {
            link_12.valid = true;
            link_12.a_msg = emit_act(1);
            link_12.age_exp = 0.0;
            link_12.age_phys = 0.0;
            link_12.salience = 1.0;

            if (arm != ARM_NODE_LOCAL_MATCHED) {
                link_12.key_in.resize(D_FAST + D_IN);
                for (int i = 0; i < D_FAST; ++i) link_12.key_in[i] = h[1][i];
                for (int i = 0; i < D_IN; ++i) link_12.key_in[D_FAST + i] = ti.x_ext[1][i];
                link_12.key_ctx.assign(D_KEY, 0.0);
                W_key.mv_add(link_12.key_in.data(), link_12.key_ctx.data(), 1.0);
                l2_norm_inplace(link_12.key_ctx, 1.0);

                if (arm != ARM_HISTORY_DISABLED && arm != ARM_TIME_ONLY) {
                    link_12.elig = arr_01.elig;
                    link_12.p_pkt = apply_F(1, arr_01.p_pkt, h[1].data(), r1_msg, 1.0, m1, E_edge[1],
                                            freeze_plast ? nullptr : &link_12.elig,
                                            arm == ARM_ORDER_REVERSED);
                    if (arm == ARM_HISTORY_SHUFFLED) {
                        if (!pkt_shuffle_ring.empty()) {
                            int pick = rng.randint(0, static_cast<int>(pkt_shuffle_ring.size()) - 1);
                            std::vector<double> cur = link_12.p_pkt;
                            link_12.p_pkt = pkt_shuffle_ring[pick];
                            if (!freeze_plast) {
                                if (static_cast<int>(pkt_shuffle_ring.size()) < 32) pkt_shuffle_ring.push_back(cur);
                                else { pkt_shuffle_ring[shuffle_ptr % 32] = cur; shuffle_ptr++; }
                            }
                        } else if (!freeze_plast) {
                            pkt_shuffle_ring.push_back(link_12.p_pkt);
                        }
                    }
                }
            }
        }

        // ---- R0: Sensory ----
        double x0_nrm = norm2_v(ti.x_ext[0].data(), D_IN);
        double m0 = update_region_local(0, ti.x_ext[0], zero_act, E_edge[0], 0.85, freeze_plast);
        if (x0_nrm > 0.25) {
            link_01.valid = true;
            link_01.a_msg = emit_act(0);
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_HISTORY_DISABLED && arm != ARM_TIME_ONLY) {
                std::vector<double> p_zero(d_slow, 0.0);
                link_01.elig.zero();
                link_01.p_pkt = apply_F(0, p_zero, h[0].data(), zero_act, 0.0, m0, E_edge[0],
                                        freeze_plast ? nullptr : &link_01.elig,
                                        arm == ARM_ORDER_REVERSED);
            }
        }

        tick_t++;
        return y_pred;
    }

    // Full-state serialization (100% of fields!)
    void save_ckpt(std::ostream& os) const {
        write_pod(os, arm); write_pod(os, tempo_mode); write_pod(os, seed);
        write_pod(os, d_node); write_pod(os, d_slow); write_pod(os, d_act);
        write_pod(os, h_gru_dim); write_pod(os, h_readout);
        write_pod(os, rng.s); write_pod(os, tick_t);
        write_pod(os, omega_sum_active); write_pod(os, ticks_active);
        write_pod(os, omega_sum_silent); write_pod(os, ticks_silent);

        for (int r = 0; r < N_REG; ++r) {
            write_vec(os, h[r]); write_vec(os, h_prev[r]);
        }
        write_vec(os, mod_ema); write_vec(os, omega); write_vec(os, local_dwell_age);
        for (int r = 0; r < 4; ++r) write_vec(os, E_edge[r]);
        for (int r = 0; r < N_REG; ++r) {
            write_mat(os, W_in[r]); write_mat(os, W_msg[r]); write_mat(os, W_rec[r]);
            write_mat(os, W_out[r]); write_mat(os, W_xpred[r]); write_mat(os, W_sh[r]);
        }
        write_mat(os, W_ss); write_mat(os, W_se); write_mat(os, W_st);
        write_mat(os, W_sg); write_vec(os, b_sg);
        write_mat(os, W_key); write_mat(os, W_query);
        uint32_t rk_n = static_cast<uint32_t>(recent_keys.size());
        write_pod(os, rk_n);
        for (const auto& k : recent_keys) write_vec(os, k);
        write_pod(os, recent_key_ptr);

        auto save_elig = [&](const PacketElig& e) {
            for (int r = 0; r < N_REG; ++r) { write_mat(os, e.E_sh[r]); write_pod(os, e.r_active[r]); }
            write_mat(os, e.E_se); write_mat(os, e.E_st); write_mat(os, e.E_sg); write_mat(os, e.E_bsg);
        };
        for (int k = 0; k < K_SLOTS; ++k) {
            const auto& sl = hub_slots[k];
            write_pod(os, sl.valid); write_pod(os, sl.just_arrived);
            write_vec(os, sl.p_pkt); write_vec(os, sl.key_ctx); write_vec(os, sl.key_in);
            write_vec(os, sl.a_arrival); write_pod(os, sl.age_exp); write_pod(os, sl.age_phys);
            write_pod(os, sl.salience);
            save_elig(sl.elig);
        }
        auto save_lp = [&](const LinkPacket& lp) {
            write_pod(os, lp.valid); write_vec(os, lp.a_msg); write_vec(os, lp.p_pkt);
            write_vec(os, lp.key_ctx); write_vec(os, lp.key_in);
            write_pod(os, lp.age_exp); write_pod(os, lp.age_phys); write_pod(os, lp.salience);
            save_elig(lp.elig);
        };
        save_lp(link_01); save_lp(link_12);
        write_pod(os, link_34.valid); write_vec(os, link_34.z_r3); write_vec(os, link_34.q_in);
        write_vec(os, link_34.q_ctx); write_vec(os, link_34.alpha);
        for (int k = 0; k < K_SLOTS; ++k) {
            write_vec(os, link_34.slot_p[k]); write_vec(os, link_34.slot_key[k]);
            write_vec(os, link_34.slot_key_in[k]);
        }
        write_vec(os, link_34.slot_valid);
        save_elig(link_34.elig);
        write_vec(os, act_r2_prev);

        for (int r = 0; r < N_REG; ++r) save_elig(loc_elig[r]);
        uint32_t sh_n = static_cast<uint32_t>(pkt_shuffle_ring.size());
        write_pod(os, sh_n);
        for (const auto& v : pkt_shuffle_ring) write_vec(os, v);
        write_pod(os, shuffle_ptr);

        write_mat(os, W_ylin_slow); write_mat(os, W_ylin_fast);
        write_mat(os, W_y1_slow); write_mat(os, W_y1_fast); write_vec(os, b_y1);
        write_mat(os, W_y2_slow); write_mat(os, W_y2_fast); write_vec(os, b_y2);

        write_mat(os, W_gz); write_mat(os, U_gz); write_vec(os, b_gz);
        write_mat(os, W_gr); write_mat(os, U_gr); write_vec(os, b_gr);
        write_mat(os, W_gh); write_mat(os, U_gh); write_vec(os, b_gh);
        write_vec(os, h_gru); write_vec(os, h_gru_prev); write_pod(os, omega_gru);
        write_mat(os, E_Wgz); write_mat(os, E_Ugz); write_vec(os, E_bgz);
        write_mat(os, E_Wgr); write_mat(os, E_Ugr); write_vec(os, E_bgr);
        write_mat(os, E_Wgh); write_mat(os, E_Ugh); write_vec(os, E_bgh);

        write_pod(os, tbptt_head); write_pod(os, tbptt_len);
        uint32_t tb_n = static_cast<uint32_t>(tbptt_buf.size());
        write_pod(os, tb_n);
        for (const auto& fr : tbptt_buf) {
            write_vec(os, fr.x_cat); write_vec(os, fr.h_prev);
            write_vec(os, fr.sig_z); write_vec(os, fr.r_g);
            write_vec(os, fr.c_g); write_pod(os, fr.omega);
        }
        write_mat(os, v_Wgz); write_mat(os, v_Ugz); write_vec(os, v_bgz);
        write_mat(os, v_Wgr); write_mat(os, v_Ugr); write_vec(os, v_bgr);
        write_mat(os, v_Wgh); write_mat(os, v_Ugh); write_vec(os, v_bgh);

        write_pod(os, train_loss_ema); write_pod(os, err_r4_ema); write_pod(os, recent_surprise_ema); write_pod(os, updates_done);
    }

    void load_ckpt(std::istream& is) {
        read_pod(is, arm); read_pod(is, tempo_mode); read_pod(is, seed);
        read_pod(is, d_node); read_pod(is, d_slow); read_pod(is, d_act);
        read_pod(is, h_gru_dim); read_pod(is, h_readout);
        read_pod(is, rng.s); read_pod(is, tick_t);
        read_pod(is, omega_sum_active); read_pod(is, ticks_active);
        read_pod(is, omega_sum_silent); read_pod(is, ticks_silent);

        h.resize(N_REG); h_prev.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            read_vec(is, h[r]); read_vec(is, h_prev[r]);
        }
        read_vec(is, mod_ema); read_vec(is, omega); read_vec(is, local_dwell_age);
        E_edge.resize(4);
        for (int r = 0; r < 4; ++r) read_vec(is, E_edge[r]);
        W_in.resize(N_REG); W_msg.resize(N_REG); W_rec.resize(N_REG);
        W_out.resize(N_REG); W_xpred.resize(N_REG); W_sh.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            read_mat(is, W_in[r]); read_mat(is, W_msg[r]); read_mat(is, W_rec[r]);
            read_mat(is, W_out[r]); read_mat(is, W_xpred[r]); read_mat(is, W_sh[r]);
        }
        read_mat(is, W_ss); read_mat(is, W_se); read_mat(is, W_st);
        read_mat(is, W_sg); read_vec(is, b_sg);
        read_mat(is, W_key); read_mat(is, W_query);
        uint32_t rk_n = 0; read_pod(is, rk_n);
        recent_keys.resize(rk_n);
        for (uint32_t i = 0; i < rk_n; ++i) read_vec(is, recent_keys[i]);
        read_pod(is, recent_key_ptr);

        auto load_elig = [&](PacketElig& e) {
            for (int r = 0; r < N_REG; ++r) { read_mat(is, e.E_sh[r]); read_pod(is, e.r_active[r]); }
            read_mat(is, e.E_se); read_mat(is, e.E_st); read_mat(is, e.E_sg); read_mat(is, e.E_bsg);
        };
        for (int k = 0; k < K_SLOTS; ++k) {
            auto& sl = hub_slots[k];
            read_pod(is, sl.valid); read_pod(is, sl.just_arrived);
            read_vec(is, sl.p_pkt); read_vec(is, sl.key_ctx); read_vec(is, sl.key_in);
            read_vec(is, sl.a_arrival); read_pod(is, sl.age_exp); read_pod(is, sl.age_phys);
            read_pod(is, sl.salience);
            load_elig(sl.elig);
        }
        auto load_lp = [&](LinkPacket& lp) {
            read_pod(is, lp.valid); read_vec(is, lp.a_msg); read_vec(is, lp.p_pkt);
            read_vec(is, lp.key_ctx); read_vec(is, lp.key_in);
            read_pod(is, lp.age_exp); read_pod(is, lp.age_phys); read_pod(is, lp.salience);
            load_elig(lp.elig);
        };
        load_lp(link_01); load_lp(link_12);
        read_pod(is, link_34.valid); read_vec(is, link_34.z_r3); read_vec(is, link_34.q_in);
        read_vec(is, link_34.q_ctx); read_vec(is, link_34.alpha);
        link_34.slot_p.resize(K_SLOTS); link_34.slot_key.resize(K_SLOTS); link_34.slot_key_in.resize(K_SLOTS);
        for (int k = 0; k < K_SLOTS; ++k) {
            read_vec(is, link_34.slot_p[k]); read_vec(is, link_34.slot_key[k]);
            read_vec(is, link_34.slot_key_in[k]);
        }
        read_vec(is, link_34.slot_valid);
        load_elig(link_34.elig);
        read_vec(is, act_r2_prev);

        for (int r = 0; r < N_REG; ++r) load_elig(loc_elig[r]);
        uint32_t sh_n = 0; read_pod(is, sh_n);
        pkt_shuffle_ring.resize(sh_n);
        for (uint32_t i = 0; i < sh_n; ++i) read_vec(is, pkt_shuffle_ring[i]);
        read_pod(is, shuffle_ptr);

        read_mat(is, W_ylin_slow); read_mat(is, W_ylin_fast);
        read_mat(is, W_y1_slow); read_mat(is, W_y1_fast); read_vec(is, b_y1);
        read_mat(is, W_y2_slow); read_mat(is, W_y2_fast); read_vec(is, b_y2);

        read_mat(is, W_gz); read_mat(is, U_gz); read_vec(is, b_gz);
        read_mat(is, W_gr); read_mat(is, U_gr); read_vec(is, b_gr);
        read_mat(is, W_gh); read_mat(is, U_gh); read_vec(is, b_gh);
        read_vec(is, h_gru); read_vec(is, h_gru_prev); read_pod(is, omega_gru);
        read_mat(is, E_Wgz); read_mat(is, E_Ugz); read_vec(is, E_bgz);
        read_mat(is, E_Wgr); read_mat(is, E_Ugr); read_vec(is, E_bgr);
        read_mat(is, E_Wgh); read_mat(is, E_Ugh); read_vec(is, E_bgh);

        read_pod(is, tbptt_head); read_pod(is, tbptt_len);
        uint32_t tb_n = 0; read_pod(is, tb_n);
        tbptt_buf.resize(tb_n);
        for (uint32_t i = 0; i < tb_n; ++i) {
            read_vec(is, tbptt_buf[i].x_cat); read_vec(is, tbptt_buf[i].h_prev);
            read_vec(is, tbptt_buf[i].sig_z); read_vec(is, tbptt_buf[i].r_g);
            read_vec(is, tbptt_buf[i].c_g); read_pod(is, tbptt_buf[i].omega);
        }
        read_mat(is, v_Wgz); read_mat(is, v_Ugz); read_vec(is, v_bgz);
        read_mat(is, v_Wgr); read_mat(is, v_Ugr); read_vec(is, v_bgr);
        read_mat(is, v_Wgh); read_mat(is, v_Ugh); read_vec(is, v_bgh);

        read_pod(is, train_loss_ema); read_pod(is, err_r4_ema); read_pod(is, recent_surprise_ema); read_pod(is, updates_done);
    }

    // Check 100% of serialized fields (via exact byte diff AND float max_abs_diff)
    double max_abs_diff_all(const Agent& o) const {
        std::ostringstream s1, s2;
        save_ckpt(s1);
        o.save_ckpt(s2);
        std::string b1 = s1.str(), b2 = s2.str();
        if (b1 == b2) return 0.0;
        if (b1.size() != b2.size()) return 1e9;
        double m = 1e-12;
        for (size_t i = 0; i < b1.size(); ++i) {
            if (b1[i] != b2[i]) m = std::max(m, static_cast<double>(std::abs(static_cast<int>(static_cast<unsigned char>(b1[i])) -
                                                        static_cast<int>(static_cast<unsigned char>(b2[i])))));
        }
        return m;
    }
};

// ============================================================================
// Continuous Stream Builder (Zero Resets, Overlapping 2-way & 3-way Concurrent Paths)
// ============================================================================
struct ScheduledStream {
    int total_ticks = 0;
    std::vector<WorldEvent> events;
    // Map tick -> active hub sensory & consequences
    std::vector<TickInput> ticks;
};

void build_continuous_schedule(const World& w, Rng64& rng, ScheduledStream& out,
                               int n_single_train, int n_2way_train, int n_3way_train,
                               int n_eval_single, int n_eval_timing, int n_eval_2way, int n_eval_3way,
                               int n_distractor, int silent_gap_ticks,
                               int n_post_single, int n_post_2way, int n_post_3way) {
    out.events.clear();
    int t_cursor = 0;

    auto add_single = [&](bool heldout, int min_dt, int max_dt, bool distractor, bool eval_rec, int gtag) {
        WorldEvent ev = make_world_event(w, rng, t_cursor, heldout, min_dt, max_dt, -1, -1, -1, distractor);
        ev.eval_record = eval_rec;
        ev.group_tag = gtag;
        ev.role_in_group = 0;
        t_cursor = ev.t_r4() + rng.randint(1, 3);
        out.events.push_back(std::move(ev));
    };

    auto add_2way = [&](bool heldout, bool eval_rec, int gtag) {
        int t0 = t_cursor;
        // Encourage unequal dwells including dt1 - dt2 > 3!
        int min_dt1 = (rng.uniform01() < 0.55) ? 5 : 4;
        WorldEvent e1 = make_world_event(w, rng, t0, heldout, min_dt1, 8);
        WorldEvent e2 = make_world_event(w, rng, t0 + 2, heldout, 1, 7);
        while (e2.t_r3() == e1.t_r3()) {
            e2 = make_world_event(w, rng, t0 + 2, heldout, 1, 7);
        }
        bool rev = (e1.dt - e2.dt > 3);
        e1.eval_record = eval_rec; e1.group_tag = gtag; e1.role_in_group = 0; e1.is_rev_gt3 = rev;
        e2.eval_record = eval_rec; e2.group_tag = gtag; e2.role_in_group = 1; e2.is_rev_gt3 = rev;
        t_cursor = std::max(e1.t_r4(), e2.t_r4()) + rng.randint(2, 4);
        out.events.push_back(std::move(e1));
        out.events.push_back(std::move(e2));
    };

    auto add_3way = [&](bool heldout, bool eval_rec, int gtag) {
        int t0 = t_cursor;
        WorldEvent e1 = make_world_event(w, rng, t0, heldout, 5, 8);
        WorldEvent e2 = make_world_event(w, rng, t0 + 2, heldout, 1, 5);
        while (e2.t_r3() == e1.t_r3()) {
            e2 = make_world_event(w, rng, t0 + 2, heldout, 1, 5);
        }
        WorldEvent e3 = make_world_event(w, rng, t0 + 4, heldout, 2, 7);
        while (e3.t_r3() == e1.t_r3() || e3.t_r3() == e2.t_r3()) {
            e3 = make_world_event(w, rng, t0 + 4, heldout, 2, 7);
        }
        e1.eval_record = eval_rec; e1.group_tag = gtag; e1.role_in_group = 0;
        e2.eval_record = eval_rec; e2.group_tag = gtag; e2.role_in_group = 1;
        e3.eval_record = eval_rec; e3.group_tag = gtag; e3.role_in_group = 2;
        t_cursor = std::max({e1.t_r4(), e2.t_r4(), e3.t_r4()}) + rng.randint(2, 4);
        out.events.push_back(std::move(e1));
        out.events.push_back(std::move(e2));
        out.events.push_back(std::move(e3));
    };

    // Phase 1: Interleaved continuous training (Single + 2-Way + 3-Way on 12 seen combos, dt in [1..8])
    int n_train_blocks = std::max({n_single_train, n_2way_train, n_3way_train});
    int s_cnt = 0, w2_cnt = 0, w3_cnt = 0;
    for (int i = 0; i < n_train_blocks * 3; ++i) {
        int kind = i % 3;
        if (kind == 0 && s_cnt < n_single_train) { add_single(false, 1, 8, false, false, 0); s_cnt++; }
        else if (kind == 1 && w2_cnt < n_2way_train) { add_2way(false, false, 1); w2_cnt++; }
        else if (kind == 2 && w3_cnt < n_3way_train) { add_3way(false, false, 2); w3_cnt++; }
    }
    while (s_cnt < n_single_train) { add_single(false, 1, 8, false, false, 0); s_cnt++; }
    while (w2_cnt < n_2way_train) { add_2way(false, false, 1); w2_cnt++; }
    while (w3_cnt < n_3way_train) { add_3way(false, false, 2); w3_cnt++; }

    // Natural short quiet gap before evaluation (NO reset_stream_state!)
    t_cursor += 12;

    // Phase 2: Continuous Evaluation (Seen + Held-Out Single + Held-Out Timing {9,10} + 2-Way + 3-Way)
    int eval_start_idx = static_cast<int>(out.events.size());
    for (int i = 0; i < n_eval_single; ++i) add_single(false, 1, 8, false, true, 10); // seen single
    for (int i = 0; i < n_eval_single; ++i) add_single(true,  1, 8, false, true, 11); // held-out single
    for (int i = 0; i < n_eval_timing; ++i) add_single(true,  9, 10, false, true, 12); // held-out timing {9,10}
    for (int i = 0; i < n_eval_2way; ++i)   add_2way(true, true, 13);
    for (int i = 0; i < n_eval_3way; ++i)   add_3way(true, true, 14);
    int eval_end_idx = static_cast<int>(out.events.size());

    // Phase 3: Distractor Interference + Long No-Input Silent Gap (I_ext = 0)
    t_cursor += 8;
    int dist_start_idx = static_cast<int>(out.events.size());
    for (int i = 0; i < n_distractor; ++i) add_single(false, 1, 8, true, false, 20);
    int dist_end_idx = static_cast<int>(out.events.size());

    // Long continuous I_ext = 0 silence (300 ticks, zero host replay!)
    t_cursor += silent_gap_ticks;

    // Phase 4: Post-Silence Retention Evaluation
    int post_start_idx = static_cast<int>(out.events.size());
    for (int i = 0; i < n_post_single; ++i) add_single(true, 1, 8, false, true, 30);
    for (int i = 0; i < n_post_2way; ++i)   add_2way(true, true, 31);
    for (int i = 0; i < n_post_3way; ++i)   add_3way(true, true, 32);
    int post_end_idx = static_cast<int>(out.events.size());
    (void)eval_start_idx; (void)eval_end_idx; (void)dist_start_idx; (void)dist_end_idx; (void)post_start_idx; (void)post_end_idx;

    out.total_ticks = t_cursor + 4;
    out.ticks.resize(out.total_ticks);
    for (int t = 0; t < out.total_ticks; ++t) {
        for (int r = 0; r < N_REG; ++r) out.ticks[t].x_ext[r].assign(D_IN, 0.0);
    }

    for (size_t idx = 0; idx < out.events.size(); ++idx) {
        const auto& ev = out.events[idx];
        for (int d = 0; d < D_IN; ++d) {
            out.ticks[ev.t_r0()].x_ext[0][d] += ev.x0[d];
            out.ticks[ev.t_r1()].x_ext[1][d] += ev.x1[d];
            out.ticks[ev.t_r3()].x_ext[3][d] += ev.x3[d];
        }
        for (int k = 0; k < ev.dt; ++k) {
            int th = ev.t_r2_start() + k;
            // Shared hub sensory input (single regional observation, never summed across paths)
            if (norm2_v(out.ticks[th].x_ext[2].data(), D_IN) < 1e-6) {
                out.ticks[th].x_ext[2] = ev.x_hub_seq[k];
            }
        }
        out.ticks[ev.t_r4()].has_consequence = true;
        out.ticks[ev.t_r4()].y_obs = ev.y_true;
        out.ticks[ev.t_r4()].eval_idx = static_cast<int>(idx);
    }
}

int score_combo(const std::vector<double>& y_pred, const World& w) {
    int pred_cid = 0; double best_c = -1e9;
    for (int cid = 0; cid < N_COMBOS; ++cid) {
        double c = cosine_v(y_pred, w.Y_combo[cid]);
        if (c > best_c) { best_c = c; pred_cid = cid; }
    }
    return pred_cid;
}

int score_origin(const std::vector<double>& y_pred, const World& w) {
    int pred_u = 0; double best_u = -1e9;
    for (int u = 0; u < N_ORIGINS; ++u) {
        double cu = cosine_v(y_pred, w.Y_u[u]);
        if (cu > best_u) { best_u = cu; pred_u = u; }
    }
    return pred_u;
}
int score_m(const std::vector<double>& y_pred, const World& w) {
    int best = 0; double bc = -1e9;
    for (int m = 0; m < N_MODES; ++m) { double c = cosine_v(y_pred, w.Y_m[m]); if (c > bc) { bc = c; best = m; } }
    return best;
}
int score_dt(const std::vector<double>& y_pred, const World& w) {
    int best = 0; double bc = -1e9;
    for (int b = 0; b < N_DT_BINS; ++b) { double c = cosine_v(y_pred, w.Y_dt[b]); if (c > bc) { bc = c; best = b; } }
    return best;
}

// ============================================================================
// Causal History Transplant Probe (Holding h_local strictly identical!)
// ============================================================================
void run_transplant_probe(const Agent& trained_ag, const World& w, Rng64& tr_rng,
                          double& flip_b_out, double& sham_flip_out, double& sel_out,
                          double& cos_margin_out, double& sham_cos_margin_out) {
    if (trained_ag.arm != ARM_PACKET_CARRIED && trained_ag.arm != ARM_HISTORY_SHUFFLED &&
        trained_ag.arm != ARM_ORDER_REVERSED) {
        flip_b_out = 0.0; sham_flip_out = 0.0; sel_out = 1.0;
        cos_margin_out = 0.0; sham_cos_margin_out = 0.0;
        return;
    }

    auto make_isolated_pair = [&](const WorldEvent& ev, Agent& ag_out, std::vector<double>& p_end_r2) {
        // Clone trained agent and step continuously through >=60 quiet settling ticks + ev up to t_r2_end
        ag_out = trained_ag;
        std::vector<double> zero_in(D_IN, 0.0);
        TickInput quiet_ti;
        for (int r = 0; r < N_REG; ++r) quiet_ti.x_ext[r] = zero_in;
        for (int q = 0; q < 64; ++q) ag_out.step_tick(quiet_ti, true);

        int t_rel_end_r2 = 1 + ev.dt; // relative to ev.t_start
        for (int dt_t = 0; dt_t <= t_rel_end_r2; ++dt_t) {
            TickInput ti;
            for (int r = 0; r < N_REG; ++r) ti.x_ext[r] = zero_in;
            if (dt_t == 0) ti.x_ext[0] = ev.x0;
            else if (dt_t == 1) ti.x_ext[1] = ev.x1;
            else ti.x_ext[2] = ev.x_hub_seq[dt_t - 2];
            ag_out.step_tick(ti, true);
        }
        p_end_r2.assign(D_PKT, 0.0);
        int n_valid = 0;
        for (int k = 0; k < K_SLOTS; ++k) {
            if (ag_out.hub_slots[k].valid) {
                p_end_r2 = ag_out.hub_slots[k].p_pkt;
                n_valid++;
            }
        }
        if (n_valid != 1) {
            std::cerr << "[ERROR] Transplant isolation invariant violated: n_valid=" << n_valid << " (expected 1)\n";
            std::abort();
        }
    };

    auto finish_r3_r4 = [&](Agent ag_clone, const WorldEvent& ev, const std::vector<double>* inject_p) {
        if (inject_p) {
            int n_valid = 0;
            for (int k = 0; k < K_SLOTS; ++k) {
                if (ag_clone.hub_slots[k].valid) {
                    ag_clone.hub_slots[k].p_pkt = *inject_p;
                    n_valid++;
                }
            }
            if (n_valid != 1) {
                std::cerr << "[ERROR] Transplant inject invariant violated: n_valid=" << n_valid << " (expected 1)\n";
                std::abort();
            }
        }
        TickInput ti3, ti4;
        for (int r = 0; r < N_REG; ++r) {
            ti3.x_ext[r].assign(D_IN, 0.0);
            ti4.x_ext[r].assign(D_IN, 0.0);
        }
        ti3.x_ext[3] = ev.x3;
        ag_clone.step_tick(ti3, true);
        return ag_clone.step_tick(ti4, true);
    };

    const int n_pairs = 100;
    int flip_b = 0, sham_f = 0, valid = 0;
    double tr_marg = 0.0, sh_marg = 0.0;

    for (int i = 0; i < n_pairs; ++i) {
        int uA = tr_rng.randint(0, N_ORIGINS - 1);
        int uB = (uA + tr_rng.randint(1, N_ORIGINS - 1)) % N_ORIGINS;
        int m = tr_rng.randint(0, N_MODES - 1);
        int dt = tr_rng.randint(2, 7);

        WorldEvent evA = make_world_event(w, tr_rng, 0, false, 1, 8, uA, m, dt);
        WorldEvent evB = make_world_event(w, tr_rng, 0, false, 1, 8, uB, m, dt);

        Agent agA, agB;
        std::vector<double> pA, pB;
        make_isolated_pair(evA, agA, pA);
        make_isolated_pair(evB, agB, pB);

        std::vector<double> yA = finish_r3_r4(agA, evA, nullptr);
        if (score_origin(yA, w) != uA) continue;
        valid++;

        // Causal transplant: agA has EXACT same h_local[0..4], key_ctx, age_dt, x3 — ONLY p_pkt replaced by pB!
        std::vector<double> y_tr = finish_r3_r4(agA, evA, &pB);
        if (score_origin(y_tr, w) == uB) flip_b++;
        tr_marg += cosine_v(y_tr, w.Y_u[uB]) - cosine_v(y_tr, w.Y_u[uA]);

        // Norm-matched orthogonal sham transplant
        std::vector<double> p_sham(D_PKT, 0.0);
        for (double& v : p_sham) v = tr_rng.normal();
        auto proj_out = [&](const std::vector<double>& ref) {
            double r2 = dot_v(ref.data(), ref.data(), D_PKT);
            if (r2 > 1e-12) {
                double d = dot_v(p_sham.data(), ref.data(), D_PKT) / r2;
                for (int j = 0; j < D_PKT; ++j) p_sham[j] -= d * ref[j];
            }
        };
        proj_out(pA); proj_out(pB); proj_out(pA);
        l2_norm_inplace(p_sham, norm2_v(pB.data(), D_PKT));

        std::vector<double> y_sh = finish_r3_r4(agA, evA, &p_sham);
        if (score_origin(y_sh, w) == uB) sham_f++;
        sh_marg += cosine_v(y_sh, w.Y_u[uB]) - cosine_v(y_sh, w.Y_u[uA]);
    }

    int denom = std::max(1, valid);
    flip_b_out = static_cast<double>(flip_b) / denom;
    sham_flip_out = static_cast<double>(sham_f) / denom;
    sel_out = flip_b_out / std::max(0.01, sham_flip_out);
    cos_margin_out = tr_marg / denom;
    sham_cos_margin_out = sh_marg / denom;
}

// ============================================================================
// Seed x Arm x Tempo Evaluation
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    int arm = 0;
    int tempo_mode = 0;
    size_t params = 0;
    size_t state_bytes = 0;
    double wall_ms = 0.0;

    double single_seen_acc = 0.0;
    double single_heldout_acc = 0.0;
    double single_heldout_origin = 0.0;
    double timing_heldout_acc = 0.0;
    double concurrent2_p1_acc = 0.0;
    double concurrent2_p2_acc = 0.0;
    double concurrent2_all_acc = 0.0;
    double reversal_gt3_acc = 0.0;
    double concurrent3_acc = 0.0;

    double post_silence_single_acc = 0.0;
    double post_silence_2way_acc = 0.0;
    double post_silence_3way_acc = 0.0;

    double transplant_flip_b = 0.0;
    double sham_flip = 0.0;
    double transplant_selectivity = 0.0;
    double transplant_cos_margin = 0.0;
    double sham_cos_margin = 0.0;

    double omega_mean_active = 1.0;
    double omega_mean_silent = 1.0;
};

SeedResult run_seed_arm_tempo(uint64_t seed, int arm, int tempo_mode, int scale_div = 1, bool diag_flag = false) {
    auto t_start = std::chrono::steady_clock::now();
    World w(seed);
    Rng64 stream_rng(seed ^ 0x57BEA300ULL); // IDENTICAL stream RNG for ALL arms!

    ScheduledStream stream;
    int n_tr_s  = 900 / scale_div;
    int n_tr_2  = 900 / scale_div;
    int n_tr_3  = 900 / scale_div;
    int n_ev_s  = 160 / scale_div;
    int n_ev_t  = 120 / scale_div;
    int n_ev_2  = 160 / scale_div;
    int n_ev_3  = 140 / scale_div;
    int n_dist  = 120 / scale_div;
    int sil_gap = 300;
    int n_po_s  = 160 / scale_div;
    int n_po_2  = 140 / scale_div;
    int n_po_3  = 120 / scale_div;

    build_continuous_schedule(w, stream_rng, stream,
                              n_tr_s, n_tr_2, n_tr_3,
                              n_ev_s, n_ev_t, n_ev_2, n_ev_3,
                              n_dist, sil_gap,
                              n_po_s, n_po_2, n_po_3);

    Agent ag;
    ag.init(arm, tempo_mode, seed);
    ag.diag = diag_flag;

    // Track accuracies across continuous stream
    int ss_ok = 0, ss_u = 0, ss_m = 0, ss_dt = 0, ss_n = 0;
    int sh_ok = 0, sh_u = 0, sh_m = 0, sh_dt = 0, sh_nan = 0, sh_n = 0;
    int th_ok = 0, th_n = 0;
    int c2_p1_ok = 0, c2_p1_n = 0, c2_p2_ok = 0, c2_p2_n = 0;
    int rev_ok = 0, rev_n = 0;
    int c3_ok = 0, c3_n = 0;
    int ps_s_ok = 0, ps_s_n = 0;
    int ps_2_ok = 0, ps_2_n = 0;
    int ps_3_ok = 0, ps_3_n = 0;

    // Determine tick ranges for Eval Block A (freeze_plast=true) vs Phase 3 Distractor (freeze_plast=false) vs Post-Silence (freeze_plast=true)
    int eval_first_tick = 1e9, eval_last_tick = -1;
    int dist_first_tick = 1e9, post_first_tick = 1e9;
    for (const auto& ev : stream.events) {
        if (ev.group_tag >= 10 && ev.group_tag <= 14) {
            eval_first_tick = std::min(eval_first_tick, ev.t_r0());
            eval_last_tick = std::max(eval_last_tick, ev.t_r4());
        } else if (ev.group_tag == 20) {
            dist_first_tick = std::min(dist_first_tick, ev.t_r0());
        } else if (ev.group_tag >= 30) {
            post_first_tick = std::min(post_first_tick, ev.t_r0());
        }
    }

    Agent ag_pre_dist;
    bool saved_pre_dist = false;

    for (int t = 0; t < stream.total_ticks; ++t) {
        if (!saved_pre_dist && t == dist_first_tick - 2) {
            ag_pre_dist = ag;
            saved_pre_dist = true;
        }
        bool freeze = (t >= eval_first_tick && t <= eval_last_tick) || (t >= post_first_tick);
        std::vector<double> yp = ag.step_tick(stream.ticks[t], freeze);

        if (stream.ticks[t].has_consequence && stream.ticks[t].eval_idx >= 0) {
            const auto& ev = stream.events[stream.ticks[t].eval_idx];
            if (!ev.eval_record) continue;
            int cid_true = World::combo_id(ev.u, ev.m, ev.dt_bin);
            bool ok = (score_combo(yp, w) == cid_true);
            bool uok = (score_origin(yp, w) == ev.u);

            if (ev.group_tag == 10) {
                ss_ok += ok; ss_u += uok;
                ss_m += (score_m(yp, w) == ev.m);
                ss_dt += (score_dt(yp, w) == ev.dt_bin);
                ss_n++;
            }
            else if (ev.group_tag == 11) {
                sh_ok += ok; sh_u += uok;
                sh_m += (score_m(yp, w) == ev.m);
                sh_dt += (score_dt(yp, w) == ev.dt_bin);
                if (!std::isfinite(yp[0])) sh_nan++;
                sh_n++;
            }
            else if (ev.group_tag == 12) { th_ok += ok; th_n++; }
            else if (ev.group_tag == 13) {
                if (ev.role_in_group == 0) { c2_p1_ok += ok; c2_p1_n++; }
                else                       { c2_p2_ok += ok; c2_p2_n++; }
                if (ev.is_rev_gt3) { rev_ok += ok; rev_n++; }
            }
            else if (ev.group_tag == 14) { c3_ok += ok; c3_n++; }
            else if (ev.group_tag == 30) { ps_s_ok += ok; ps_s_n++; }
            else if (ev.group_tag == 31) { ps_2_ok += ok; ps_2_n++; }
            else if (ev.group_tag == 32) { ps_3_ok += ok; ps_3_n++; }
        }
    }

    if (ag.diag) {
        if (arm == ARM_GRU_MATCHED || arm == ARM_GRU_TBPTT_MATCHED) {
            std::cout << "[DIAG " << arm_name(arm) << "/" << tempo_name(tempo_mode) << "]"
                      << " seen(u/m/dt)=" << (double)ss_u / ss_n << "/" << (double)ss_m / ss_n << "/" << (double)ss_dt / ss_n
                      << " ho(u/m/dt)=" << (double)sh_u / sh_n << "/" << (double)sh_m / sh_n << "/" << (double)sh_dt / sh_n
                      << " ||h_gru||=" << norm2_v(ag.h_gru.data(), ag.h_gru_dim)
                      << " b_gz0=" << ag.b_gz[0]
                      << " upd=" << ag.updates_done
                      << " nan=" << sh_nan
                      << " loss_ema=" << ag.train_loss_ema << "\n";
        } else {
            // Probe separability of u vs m in p_pkt at R3!
        Rng64 d_rng(seed ^ 0xD1A6ULL);
        WorldEvent e00 = make_world_event(w, d_rng, 0, false, 1, 8, 0, 0, 4);
        WorldEvent e01 = make_world_event(w, d_rng, 0, false, 1, 8, 0, 1, 4);
        WorldEvent e10 = make_world_event(w, d_rng, 0, false, 1, 8, 1, 0, 4);
        auto get_p = [&](const WorldEvent& ev) {
            Agent c = ag_pre_dist;
            TickInput q; for (int r = 0; r < N_REG; ++r) q.x_ext[r].assign(D_IN, 0.0);
            for (int k = 0; k < 64; ++k) c.step_tick(q, true);
            for (int dt_t = 0; dt_t <= 1 + ev.dt; ++dt_t) {
                TickInput ti = q;
                if (dt_t == 0) ti.x_ext[0] = ev.x0;
                else if (dt_t == 1) ti.x_ext[1] = ev.x1;
                else ti.x_ext[2] = ev.x_hub_seq[dt_t - 2];
                c.step_tick(ti, true);
            }
            for (int k = 0; k < K_SLOTS; ++k) if (c.hub_slots[k].valid) return c.hub_slots[k].p_pkt;
            return std::vector<double>(D_PKT, 0.0);
        };
        auto p00 = get_p(e00), p01 = get_p(e01), p10 = get_p(e10);
        std::cout << "[DIAG " << arm_name(arm) << "/" << tempo_name(tempo_mode) << "]"
                  << " seen(u/m/dt)=" << (double)ss_u / ss_n << "/" << (double)ss_m / ss_n << "/" << (double)ss_dt / ss_n
                  << " ho(u/m/dt)=" << (double)sh_u / sh_n << "/" << (double)sh_m / sh_n << "/" << (double)sh_dt / sh_n
                  << " cos(m0,m1)=" << cosine_v(p00, p01) << " cos(u0,u1)=" << cosine_v(p00, p10)
                  << " ||p||=" << norm2_v(p00.data(), D_PKT)
                  << " nan=" << sh_nan
                  << " loss_ema=" << ag.train_loss_ema << "\n";
        }
    }
    double tr_b = 0.0, sh_f = 0.0, sel = 1.0, tr_cm = 0.0, sh_cm = 0.0;
    Rng64 probe_rng(seed ^ 0x9B0BE00ULL);
    run_transplant_probe(ag_pre_dist, w, probe_rng, tr_b, sh_f, sel, tr_cm, sh_cm);

    auto t_end = std::chrono::steady_clock::now();
    SeedResult r;
    r.seed = seed;
    r.arm = arm;
    r.tempo_mode = tempo_mode;
    r.params = ag.param_count();
    r.state_bytes = ag.state_bytes();
    r.wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    r.single_seen_acc = static_cast<double>(ss_ok) / std::max(1, ss_n);
    r.single_heldout_acc = static_cast<double>(sh_ok) / std::max(1, sh_n);
    r.single_heldout_origin = static_cast<double>(sh_u) / std::max(1, sh_n);
    r.timing_heldout_acc = static_cast<double>(th_ok) / std::max(1, th_n);
    r.concurrent2_p1_acc = static_cast<double>(c2_p1_ok) / std::max(1, c2_p1_n);
    r.concurrent2_p2_acc = static_cast<double>(c2_p2_ok) / std::max(1, c2_p2_n);
    r.concurrent2_all_acc = static_cast<double>(c2_p1_ok + c2_p2_ok) / std::max(1, c2_p1_n + c2_p2_n);
    r.reversal_gt3_acc = static_cast<double>(rev_ok) / std::max(1, rev_n);
    r.concurrent3_acc = static_cast<double>(c3_ok) / std::max(1, c3_n);

    r.post_silence_single_acc = static_cast<double>(ps_s_ok) / std::max(1, ps_s_n);
    r.post_silence_2way_acc = static_cast<double>(ps_2_ok) / std::max(1, ps_2_n);
    r.post_silence_3way_acc = static_cast<double>(ps_3_ok) / std::max(1, ps_3_n);

    r.transplant_flip_b = tr_b;
    r.sham_flip = sh_f;
    r.transplant_selectivity = sel;
    r.transplant_cos_margin = tr_cm;
    r.sham_cos_margin = sh_cm;

    r.omega_mean_active = ag.omega_sum_active / std::max(1, ag.ticks_active);
    r.omega_mean_silent = ag.omega_sum_silent / std::max(1, ag.ticks_silent);
    return r;
}

// ============================================================================
// OS-Process Full-State Checkpoint Verification (with >=3 concurrent packets in R2!)
// ============================================================================
bool run_ckpt_helper(uint64_t seed, int arm, int tempo_mode,
                     const std::string& save_path, const std::string& load_path,
                     const std::string& out_path, int split_tick) {
    World w(seed);
    Rng64 stream_rng(seed ^ 0x57BEA300ULL);
    ScheduledStream stream;
    build_continuous_schedule(w, stream_rng, stream, 120, 120, 120, 20, 20, 20, 20, 20, 60, 20, 20, 20);

    // Find a tick inside a 3-way burst where >=3 hub slots are simultaneously active!
    if (split_tick < 0) {
        Agent probe;
        probe.init(arm, tempo_mode, seed);
        for (int t = 0; t < stream.total_ticks; ++t) {
            probe.step_tick(stream.ticks[t], false);
            int n_act = 0;
            for (int k = 0; k < K_SLOTS; ++k) if (probe.hub_slots[k].valid) n_act++;
            if (t > 1200 && n_act >= 3) {
                split_tick = t;
                break;
            }
        }
        if (split_tick < 0) split_tick = 1200;
    }

    if (!save_path.empty()) {
        Agent ag;
        ag.init(arm, tempo_mode, seed);
        for (int t = 0; t <= split_tick && t < stream.total_ticks; ++t) {
            ag.step_tick(stream.ticks[t], false);
        }
        std::ofstream ofs(save_path, std::ios::binary);
        if (!ofs) return false;
        ag.save_ckpt(ofs);
        write_pod(ofs, split_tick);
        return true;
    }

    if (!load_path.empty()) {
        std::ifstream ifs(load_path, std::ios::binary);
        if (!ifs) return false;
        Agent ag;
        ag.load_ckpt(ifs);
        int sp = 0;
        read_pod(ifs, sp);
        for (int t = sp + 1; t < stream.total_ticks; ++t) {
            ag.step_tick(stream.ticks[t], false);
        }
        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) return false;
        ag.save_ckpt(ofs);
        return true;
    }
    return false;
}

bool export_trajectories_jsonl(uint64_t seed, const std::string& out_path) {
    World w(seed);
    Rng64 stream_rng(seed ^ 0x57BEA300ULL);
    ScheduledStream stream;
    build_continuous_schedule(w, stream_rng, stream,
                              900, 900, 900,
                              160, 120, 160, 140,
                              120, 300,
                              160, 140, 120);

    int eval_first_tick = 1e9, eval_last_tick = -1;
    int post_first_tick = 1e9;
    for (const auto& ev : stream.events) {
        if (ev.group_tag >= 10 && ev.group_tag <= 14) {
            eval_first_tick = std::min(eval_first_tick, ev.t_r0());
            eval_last_tick = std::max(eval_last_tick, ev.t_r4());
        } else if (ev.group_tag >= 30) {
            post_first_tick = std::min(post_first_tick, ev.t_r0());
        }
    }

    struct SlotSnap {
        std::vector<double> p_pkt;
        double age_dt = 0.0;
        std::vector<double> h_local;
    };
    struct ExportBuf {
        int ev_idx = -1;
        bool is_eval = false;
        std::array<SlotSnap, 4> slots;
        std::array<bool, 4> has_slot{};
        std::vector<double> p_now;
        std::vector<double> h_now;
    };

    std::vector<ExportBuf> bufs;
    std::vector<int> ev_to_buf(stream.events.size(), -1);
    int train_single_seen = 0;
    for (size_t i = 0; i < stream.events.size(); ++i) {
        const auto& ev = stream.events[i];
        if (ev.group_tag == 0) {
            if (train_single_seen >= 300) {
                ev_to_buf[i] = static_cast<int>(bufs.size());
                bufs.push_back(ExportBuf{static_cast<int>(i), false, {}, {}, {}, {}});
            }
            train_single_seen++;
        } else if (ev.group_tag == 11 || ev.group_tag == 12) {
            ev_to_buf[i] = static_cast<int>(bufs.size());
            bufs.push_back(ExportBuf{static_cast<int>(i), true, {}, {}, {}, {}});
        }
    }

    // Map each tick to (buf_idx, stage) in {0:t_r0, 1:t_r1, 2:t_r2_start, 3:t_r3, 4:t_r4}
    std::vector<std::vector<std::pair<int, int>>> tick_hooks(stream.total_ticks);
    for (int bi = 0; bi < static_cast<int>(bufs.size()); ++bi) {
        const auto& ev = stream.events[bufs[bi].ev_idx];
        tick_hooks[ev.t_r0()].push_back({bi, 0});
        tick_hooks[ev.t_r1()].push_back({bi, 1});
        tick_hooks[ev.t_r2_start()].push_back({bi, 2});
        tick_hooks[ev.t_r3()].push_back({bi, 3});
        tick_hooks[ev.t_r4()].push_back({bi, 4});
    }

    Agent ag;
    ag.init(ARM_PACKET_CARRIED, TEMPO_FIXED, seed);

    for (int t = 0; t < stream.total_ticks; ++t) {
        bool freeze = (t >= eval_first_tick && t <= eval_last_tick) || (t >= post_first_tick);
        ag.step_tick(stream.ticks[t], freeze);

        for (const auto& hk : tick_hooks[t]) {
            ExportBuf& b = bufs[hk.first];
            const auto& ev = stream.events[b.ev_idx];
            int st = hk.second;
            if (st == 0) {
                b.slots[0].p_pkt = ag.link_01.p_pkt;
                b.slots[0].age_dt = 0.0;
                b.slots[0].h_local = ag.h[0];
                b.has_slot[0] = true;
            } else if (st == 1) {
                b.slots[1].p_pkt = ag.link_12.p_pkt;
                b.slots[1].age_dt = 1.0;
                b.slots[1].h_local = ag.h[1];
                b.has_slot[1] = true;
            } else if (st == 2) {
                int best_k = -1;
                double min_age = 1e9;
                for (int k = 0; k < K_SLOTS; ++k) {
                    if (ag.hub_slots[k].valid && ag.hub_slots[k].age_phys < min_age) {
                        min_age = ag.hub_slots[k].age_phys;
                        best_k = k;
                    }
                }
                if (best_k >= 0) {
                    b.slots[2].p_pkt = ag.hub_slots[best_k].p_pkt;
                    b.slots[2].age_dt = ag.hub_slots[best_k].age_exp;
                } else {
                    b.slots[2].p_pkt.assign(D_PKT, 0.0);
                    b.slots[2].age_dt = 1.0;
                }
                b.slots[2].h_local = ag.h[2];
                b.has_slot[2] = true;
            } else if (st == 3) {
                b.slots[3].p_pkt.assign(D_PKT, 0.0);
                b.slots[3].h_local.assign(D_FAST, 0.0);
                if (ag.link_34.valid && static_cast<int>(ag.link_34.z_r3.size()) >= D_FAST + D_PKT) {
                    for (int i = 0; i < D_FAST; ++i) b.slots[3].h_local[i] = ag.link_34.z_r3[i];
                    for (int i = 0; i < D_PKT; ++i) b.slots[3].p_pkt[i] = ag.link_34.z_r3[D_FAST + i];
                } else {
                    b.slots[3].h_local = ag.h[3];
                }
                b.slots[3].age_dt = static_cast<double>(ev.dt);
                b.has_slot[3] = true;
            } else if (st == 4) {
                b.h_now = ag.h[3];
                b.p_now.assign(D_PKT, 0.0);
                int n_val = 0;
                for (int k = 0; k < K_SLOTS; ++k) {
                    if (ag.hub_slots[k].valid) {
                        for (int i = 0; i < D_PKT; ++i) b.p_now[i] += ag.hub_slots[k].p_pkt[i];
                        n_val++;
                    }
                }
                if (n_val > 0) {
                    for (int i = 0; i < D_PKT; ++i) b.p_now[i] /= static_cast<double>(n_val);
                }
            }
        }
    }

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "[ERROR] Cannot open trajectory export path: " << out_path << "\n";
        return false;
    }
    auto write_arr = [&](const std::vector<double>& v) {
        ofs << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << std::setprecision(7) << v[i];
        }
        ofs << "]";
    };

    size_t n_train = 0, n_eval = 0;
    for (const auto& b : bufs) {
        if (!b.has_slot[0] || !b.has_slot[1] || !b.has_slot[2] || !b.has_slot[3] || b.h_now.empty()) continue;
        const auto& ev = stream.events[b.ev_idx];
        if (b.is_eval) n_eval++; else n_train++;
        ofs << "{\"seed\":" << seed
            << ",\"split\":\"" << (b.is_eval ? "eval_heldout" : "train") << "\""
            << ",\"u\":" << ev.u
            << ",\"m\":" << ev.m
            << ",\"dt_bin\":" << ev.dt_bin
            << ",\"dt\":" << ev.dt
            << ",\"slots\":[";
        for (int m = 0; m < 4; ++m) {
            if (m > 0) ofs << ",";
            ofs << "{\"p_pkt\":"; write_arr(b.slots[m].p_pkt);
            ofs << ",\"age_dt\":" << std::setprecision(7) << b.slots[m].age_dt;
            ofs << ",\"h_local\":"; write_arr(b.slots[m].h_local);
            std::vector<double> vec;
            vec.reserve(D_PKT + 1 + D_FAST);
            vec.insert(vec.end(), b.slots[m].p_pkt.begin(), b.slots[m].p_pkt.end());
            vec.push_back(b.slots[m].age_dt / 10.0);
            vec.insert(vec.end(), b.slots[m].h_local.begin(), b.slots[m].h_local.end());
            ofs << ",\"vec\":"; write_arr(vec);
            ofs << "}";
        }
        ofs << "],\"p_now\":"; write_arr(b.p_now);
        ofs << ",\"h_now\":"; write_arr(b.h_now);
        std::vector<double> snap;
        snap.reserve(D_PKT + 1 + D_FAST);
        snap.insert(snap.end(), b.p_now.begin(), b.p_now.end());
        snap.push_back(0.0);
        snap.insert(snap.end(), b.h_now.begin(), b.h_now.end());
        ofs << ",\"current_snapshot\":"; write_arr(snap);
        ofs << "}\n";
    }
    std::cout << "[EXPORT] seed=" << seed << " train=" << n_train << " eval_heldout=" << n_eval
              << " -> " << out_path << "\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_base = 228211;
    int n_seeds = 8;
    int scale_div = 1;
    int max_threads = 12;
    std::string tempo_arg = "all";
    std::string out_json = "results/so18_t4_v2_discovery_22821x.json";
    std::string export_traj_path;
    std::string ckpt_save, ckpt_load, ckpt_out;
    int ckpt_arm = ARM_PACKET_CARRIED;
    int ckpt_tm = TEMPO_ADAPTIVE_OMEGA;
    int split_tick = -1;
    bool verify_ckpt = true;
    bool verify_only = false;
    bool diag_flag = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--seed-base" || a == "--seed") && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--scale-div" && i + 1 < argc) scale_div = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) max_threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--tempo-mode" && i + 1 < argc) tempo_arg = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--export-trajectories" && i + 1 < argc) export_traj_path = argv[++i];
        else if (a == "--ckpt-save" && i + 1 < argc) ckpt_save = argv[++i];
        else if (a == "--ckpt-load" && i + 1 < argc) ckpt_load = argv[++i];
        else if (a == "--ckpt-out" && i + 1 < argc) ckpt_out = argv[++i];
        else if (a == "--ckpt-arm" && i + 1 < argc) ckpt_arm = std::stoi(argv[++i]);
        else if (a == "--ckpt-tm" && i + 1 < argc) ckpt_tm = std::stoi(argv[++i]);
        else if (a == "--split-tick" && i + 1 < argc) split_tick = std::stoi(argv[++i]);
        else if (a == "--no-ckpt-verify") verify_ckpt = false;
        else if (a == "--verify-parity") { verify_ckpt = true; verify_only = true; }
        else if (a == "--diag") diag_flag = true;
    }

    if (!export_traj_path.empty()) {
        return export_trajectories_jsonl(seed_base, export_traj_path) ? 0 : 3;
    }

    if (!ckpt_save.empty() || !ckpt_load.empty()) {
        return run_ckpt_helper(seed_base, ckpt_arm, ckpt_tm, ckpt_save, ckpt_load, ckpt_out, split_tick) ? 0 : 2;
    }

    std::vector<int> tempo_modes;
    if (tempo_arg == "fixed") tempo_modes = {TEMPO_FIXED};
    else if (tempo_arg == "adaptive_omega") tempo_modes = {TEMPO_ADAPTIVE_OMEGA};
    else if (tempo_arg == "adaptive_omega_dual_clock") tempo_modes = {TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK};
    else if (tempo_arg == "adaptive_omega_decoupled_sens") tempo_modes = {TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS};
    else if (tempo_arg == "both") tempo_modes = {TEMPO_FIXED, TEMPO_ADAPTIVE_OMEGA};
    else tempo_modes = {TEMPO_FIXED, TEMPO_ADAPTIVE_OMEGA, TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK, TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS};

    double ckpt_max_diff = -1.0;
    bool ckpt_pass = false;
    int verified_split_tick = -1;
    int verified_slots_active = 0;

    if (verify_ckpt) {
        std::string bin_path = argv[0];
        World w(seed_base);
        Rng64 stream_rng(seed_base ^ 0x57BEA300ULL);
        ScheduledStream stream;
        build_continuous_schedule(w, stream_rng, stream, 120, 120, 120, 20, 20, 20, 20, 20, 60, 20, 20, 20);

        // Locate a 3-packet active split tick
        {
            Agent probe;
            probe.init(ARM_PACKET_CARRIED, TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK, seed_base);
            for (int t = 0; t < stream.total_ticks; ++t) {
                probe.step_tick(stream.ticks[t], false);
                if (verified_split_tick < 0 && t > 1200) {
                    int na = 0;
                    for (int k = 0; k < K_SLOTS; ++k) if (probe.hub_slots[k].valid) na++;
                    if (na >= 3) {
                        verified_split_tick = t;
                        verified_slots_active = na;
                        break;
                    }
                }
            }
            if (verified_split_tick < 0) verified_split_tick = 1200;
        }

        struct ParityTarget { int arm; int tm; };
        std::vector<ParityTarget> targets = {
            {ARM_PACKET_CARRIED, TEMPO_FIXED},
            {ARM_PACKET_CARRIED, TEMPO_ADAPTIVE_OMEGA},
            {ARM_PACKET_CARRIED, TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK},
            {ARM_PACKET_CARRIED, TEMPO_ADAPTIVE_OMEGA_DECOUPLED_SENS},
            {ARM_NODE_LOCAL_MATCHED, TEMPO_FIXED},
            {ARM_NODE_LOCAL_MATCHED, TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK},
            {ARM_GRU_TBPTT_MATCHED, TEMPO_FIXED},
            {ARM_GRU_TBPTT_MATCHED, TEMPO_ADAPTIVE_OMEGA_DUAL_CLOCK}
        };

        std::string pid_str = std::to_string(static_cast<long long>(getpid()));
        ckpt_max_diff = 0.0;
        ckpt_pass = true;
        for (const auto& pt : targets) {
            Agent ag_cont;
            ag_cont.init(pt.arm, pt.tm, seed_base);
            for (int t = 0; t < stream.total_ticks; ++t) ag_cont.step_tick(stream.ticks[t], false);

            std::string ck1 = "/tmp/so18_t4_" + pid_str + "_a" + std::to_string(pt.arm) + "_t" + std::to_string(pt.tm) + "_mid.ckpt";
            std::string ck2 = "/tmp/so18_t4_" + pid_str + "_a" + std::to_string(pt.arm) + "_t" + std::to_string(pt.tm) + "_res.ckpt";
            int rc1 = std::system(("\"" + bin_path + "\" --seed-base " + std::to_string(seed_base) +
                                   " --ckpt-arm " + std::to_string(pt.arm) + " --ckpt-tm " + std::to_string(pt.tm) +
                                   " --split-tick " + std::to_string(verified_split_tick) +
                                   " --ckpt-save \"" + ck1 + "\"").c_str());
            int rc2 = std::system(("\"" + bin_path + "\" --seed-base " + std::to_string(seed_base) +
                                   " --ckpt-arm " + std::to_string(pt.arm) + " --ckpt-tm " + std::to_string(pt.tm) +
                                   " --split-tick " + std::to_string(verified_split_tick) +
                                   " --ckpt-load \"" + ck1 + "\" --ckpt-out \"" + ck2 + "\"").c_str());
            double d = 1e9;
            if (rc1 == 0 && rc2 == 0) {
                std::ifstream ifs(ck2, std::ios::binary);
                if (ifs) {
                    Agent ag_res;
                    ag_res.load_ckpt(ifs);
                    d = ag_cont.max_abs_diff_all(ag_res);
                }
            }
            std::remove(ck1.c_str());
            std::remove(ck2.c_str());
            ckpt_max_diff = std::max(ckpt_max_diff, d);
            bool ok = (d == 0.0);
            ckpt_pass = ckpt_pass && ok;
            std::cout << "[CKPT] OS-Process Parity (" << arm_name(pt.arm) << " / " << tempo_name(pt.tm)
                      << ", split_t=" << verified_split_tick << ", slots=" << verified_slots_active
                      << "): max_abs_diff=" << std::scientific << std::setprecision(6) << d
                      << " (" << (ok ? "PASS" : "FAIL") << ")\n" << std::fixed;
        }
        if (verify_only) {
            return ckpt_pass ? 0 : 1;
        }
        if (!ckpt_pass) {
            std::cerr << "[ERROR] Checkpoint parity check failed!\n";
            return 1;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    int n_tm = static_cast<int>(tempo_modes.size());
    int total_jobs = n_seeds * N_ARMS * n_tm;
    std::vector<SeedResult> results(total_jobs);
    std::atomic<int> next_job{0};
    int n_workers = std::min(max_threads, total_jobs);
    std::vector<std::thread> threads;
    for (int w = 0; w < n_workers; ++w) {
        threads.emplace_back([&]() {
            while (true) {
                int j = next_job.fetch_add(1);
                if (j >= total_jobs) break;
                int tm_idx = j % n_tm;
                int rem = j / n_tm;
                int arm = rem % N_ARMS;
                int s_idx = rem / N_ARMS;
                results[j] = run_seed_arm_tempo(seed_base + static_cast<uint64_t>(s_idx),
                                                arm, tempo_modes[tm_idx], scale_div, diag_flag);
            }
        });
    }
    for (auto& th : threads) th.join();
    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    auto mean_sd = [&](int arm, int tm_idx, auto getter) {
        std::vector<double> vals;
        for (int s = 0; s < n_seeds; ++s) {
            int j = (s * N_ARMS + arm) * n_tm + tm_idx;
            vals.push_back(getter(results[j]));
        }
        double mu = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
        double v2 = 0.0;
        for (double x : vals) v2 += (x - mu) * (x - mu);
        return std::pair<double, double>{mu, std::sqrt(v2 / vals.size())};
    };

    std::cout << std::fixed << "\nSO-18 Track 4 Continuous Activation-Carried History (n=" << n_seeds
              << ", wall=" << std::setprecision(2) << wall_s << "s):\n";
    const std::array<int, N_ARMS> print_order = {
        ARM_PACKET_CARRIED, ARM_GRU_TBPTT_MATCHED, ARM_GRU_MATCHED, ARM_NODE_LOCAL_MATCHED,
        ARM_ORDER_REVERSED, ARM_HISTORY_SHUFFLED, ARM_TIME_ONLY, ARM_HISTORY_DISABLED
    };
    for (int ti = 0; ti < n_tm; ++ti) {
        int tm = tempo_modes[ti];
        std::cout << "\n--- Tempo Mode: " << tempo_name(tm) << " ---\n";
        std::cout << std::left << std::setw(21) << "Arm"
                  << " | " << std::setw(8) << "Params"
                  << " | " << std::setw(8) << "StateKB"
                  << " | " << std::setw(7) << "ms/sd"
                  << " | " << std::setw(6) << "S_seen"
                  << " | " << std::setw(6) << "S_HO"
                  << " | " << std::setw(6) << "T_HO"
                  << " | " << std::setw(6) << "2W_HO"
                  << " | " << std::setw(6) << "Rev>3"
                  << " | " << std::setw(6) << "3W_HO"
                  << " | " << std::setw(11) << "PostSil(S/2/3)"
                  << " | " << std::setw(6) << "TrSel"
                  << " | " << "Om(A/S)\n";
        for (int a : print_order) {
            const auto& ex = results[a * n_tm + ti];
            auto [wms, _w]  = mean_sd(a, ti, [](const SeedResult& r) { return r.wall_ms; });
            auto [ss,  _0]  = mean_sd(a, ti, [](const SeedResult& r) { return r.single_seen_acc; });
            auto [sho, _1]  = mean_sd(a, ti, [](const SeedResult& r) { return r.single_heldout_acc; });
            auto [tho, _2]  = mean_sd(a, ti, [](const SeedResult& r) { return r.timing_heldout_acc; });
            auto [w2,  _3]  = mean_sd(a, ti, [](const SeedResult& r) { return r.concurrent2_all_acc; });
            auto [rev, _4]  = mean_sd(a, ti, [](const SeedResult& r) { return r.reversal_gt3_acc; });
            auto [w3,  _5]  = mean_sd(a, ti, [](const SeedResult& r) { return r.concurrent3_acc; });
            auto [ps1, _6]  = mean_sd(a, ti, [](const SeedResult& r) { return r.post_silence_single_acc; });
            auto [ps2, _7]  = mean_sd(a, ti, [](const SeedResult& r) { return r.post_silence_2way_acc; });
            auto [ps3, _8]  = mean_sd(a, ti, [](const SeedResult& r) { return r.post_silence_3way_acc; });
            auto [tsl, _9]  = mean_sd(a, ti, [](const SeedResult& r) { return r.transplant_selectivity; });
            auto [oma, _10] = mean_sd(a, ti, [](const SeedResult& r) { return r.omega_mean_active; });
            auto [oms, _11] = mean_sd(a, ti, [](const SeedResult& r) { return r.omega_mean_silent; });

            std::cout << std::left << std::setw(21) << arm_name(a)
                      << " | " << std::setw(8) << ex.params
                      << " | " << std::setw(8) << std::setprecision(1) << (ex.state_bytes / 1024.0)
                      << " | " << std::setw(7) << std::setprecision(0) << wms
                      << " | " << std::setw(6) << std::setprecision(3) << ss
                      << " | " << std::setw(6) << sho
                      << " | " << std::setw(6) << tho
                      << " | " << std::setw(6) << w2
                      << " | " << std::setw(6) << rev
                      << " | " << std::setw(6) << w3
                      << " | " << std::setprecision(2) << ps1 << "/" << ps2 << "/" << ps3
                      << "   | " << std::setw(6) << std::setprecision(2) << tsl
                      << " | " << std::setprecision(2) << oma << "/" << oms << "\n";
        }
    }

    std::ofstream jout(out_json);
    jout << "{\n";
    jout << "  \"experiment\": \"SO18_T4_CONTINUOUS_HISTORY\",\n";
    jout << "  \"seed_range\": [" << seed_base << ", " << (seed_base + n_seeds - 1) << "],\n";
    jout << "  \"n_seeds\": " << n_seeds << ",\n";
    jout << "  \"wall_s\": " << std::fixed << std::setprecision(3) << wall_s << ",\n";
    jout << "  \"ckpt_verify\": {\"seed\": " << seed_base << ", \"split_tick\": " << verified_split_tick
         << ", \"slots_active\": " << verified_slots_active << ", \"max_abs_diff\": " << std::scientific
         << std::setprecision(6) << ckpt_max_diff << std::fixed
         << ", \"exact_pass\": " << (ckpt_pass ? "true" : "false") << "},\n";
    jout << "  \"summary\": {\n";
    for (int ti = 0; ti < n_tm; ++ti) {
        int tm = tempo_modes[ti];
        jout << "    \"" << tempo_name(tm) << "\": {\n";
        for (int a = 0; a < N_ARMS; ++a) {
            const auto& ex = results[a * n_tm + ti];
            auto [ss, sss]   = mean_sd(a, ti, [](const SeedResult& r) { return r.single_seen_acc; });
            auto [sho, shos] = mean_sd(a, ti, [](const SeedResult& r) { return r.single_heldout_acc; });
            auto [su, sus]   = mean_sd(a, ti, [](const SeedResult& r) { return r.single_heldout_origin; });
            auto [tho, thos] = mean_sd(a, ti, [](const SeedResult& r) { return r.timing_heldout_acc; });
            auto [c21, c21s] = mean_sd(a, ti, [](const SeedResult& r) { return r.concurrent2_p1_acc; });
            auto [c22, c22s] = mean_sd(a, ti, [](const SeedResult& r) { return r.concurrent2_p2_acc; });
            auto [c2a, c2as] = mean_sd(a, ti, [](const SeedResult& r) { return r.concurrent2_all_acc; });
            auto [rev, revs] = mean_sd(a, ti, [](const SeedResult& r) { return r.reversal_gt3_acc; });
            auto [c3, c3s]   = mean_sd(a, ti, [](const SeedResult& r) { return r.concurrent3_acc; });
            auto [ps1, ps1s] = mean_sd(a, ti, [](const SeedResult& r) { return r.post_silence_single_acc; });
            auto [ps2, ps2s] = mean_sd(a, ti, [](const SeedResult& r) { return r.post_silence_2way_acc; });
            auto [ps3, ps3s] = mean_sd(a, ti, [](const SeedResult& r) { return r.post_silence_3way_acc; });
            auto [fb, fbs]   = mean_sd(a, ti, [](const SeedResult& r) { return r.transplant_flip_b; });
            auto [sf, sfs]   = mean_sd(a, ti, [](const SeedResult& r) { return r.sham_flip; });
            auto [sl, sls]   = mean_sd(a, ti, [](const SeedResult& r) { return r.transplant_selectivity; });
            auto [tcm, tcms] = mean_sd(a, ti, [](const SeedResult& r) { return r.transplant_cos_margin; });
            auto [scm, scms] = mean_sd(a, ti, [](const SeedResult& r) { return r.sham_cos_margin; });
            auto [wms, _w]   = mean_sd(a, ti, [](const SeedResult& r) { return r.wall_ms; });
            auto [oma, _o1]  = mean_sd(a, ti, [](const SeedResult& r) { return r.omega_mean_active; });
            auto [oms, _o2]  = mean_sd(a, ti, [](const SeedResult& r) { return r.omega_mean_silent; });

            jout << "      \"" << arm_name(a) << "\": {"
                 << "\"params\": " << ex.params << ", "
                 << "\"state_bytes\": " << ex.state_bytes << ", "
                 << "\"wall_ms_mean\": " << std::setprecision(2) << wms << ", "
                 << std::setprecision(4)
                 << "\"single_seen_mean\": " << ss << ", \"single_seen_sd\": " << sss << ", "
                 << "\"single_heldout_mean\": " << sho << ", \"single_heldout_sd\": " << shos << ", "
                 << "\"single_origin_mean\": " << su << ", \"single_origin_sd\": " << sus << ", "
                 << "\"timing_heldout_mean\": " << tho << ", \"timing_heldout_sd\": " << thos << ", "
                 << "\"concurrent2_p1_mean\": " << c21 << ", \"concurrent2_p1_sd\": " << c21s << ", "
                 << "\"concurrent2_p2_mean\": " << c22 << ", \"concurrent2_p2_sd\": " << c22s << ", "
                 << "\"concurrent2_all_mean\": " << c2a << ", \"concurrent2_all_sd\": " << c2as << ", "
                 << "\"reversal_gt3_mean\": " << rev << ", \"reversal_gt3_sd\": " << revs << ", "
                 << "\"concurrent3_mean\": " << c3 << ", \"concurrent3_sd\": " << c3s << ", "
                 << "\"post_silence_single_mean\": " << ps1 << ", \"post_silence_single_sd\": " << ps1s << ", "
                 << "\"post_silence_2way_mean\": " << ps2 << ", \"post_silence_2way_sd\": " << ps2s << ", "
                 << "\"post_silence_3way_mean\": " << ps3 << ", \"post_silence_3way_sd\": " << ps3s << ", "
                 << "\"transplant_flip_b_mean\": " << fb << ", \"transplant_flip_b_sd\": " << fbs << ", "
                 << "\"sham_flip_mean\": " << sf << ", \"sham_flip_sd\": " << sfs << ", "
                 << "\"transplant_selectivity_mean\": " << sl << ", \"transplant_selectivity_sd\": " << sls << ", "
                 << "\"transplant_cos_margin_mean\": " << tcm << ", \"transplant_cos_margin_sd\": " << tcms << ", "
                 << "\"sham_cos_margin_mean\": " << scm << ", \"sham_cos_margin_sd\": " << scms << ", "
                 << "\"omega_active_mean\": " << oma << ", \"omega_silent_mean\": " << oms
                 << "}" << (a + 1 < N_ARMS ? "," : "") << "\n";
        }
        jout << "    }" << (ti + 1 < n_tm ? "," : "") << "\n";
    }
    jout << "  }\n";
    jout << "}\n";
    return 0;
}
