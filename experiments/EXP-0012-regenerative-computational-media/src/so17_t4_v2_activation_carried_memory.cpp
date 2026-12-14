// SO-17 Track 4 v2: Fair Isomorphic Node-Local vs Activation-Carried Memory (Single-Path + Concurrent Multi-Path)
// Seeds: 227151..227158 (n=8 discovery seeds; ZERO 126xxx/127xxx sealed seeds).
// Build: clang++ -O3 -std=c++20 -pthread src/so17_t4_v2_activation_carried_memory.cpp -o /tmp/so17_t4_v2
//
// Revisions addressing Critic REVISE:
//   1. NODE_LOCAL_MATCHED upgraded to 1:1 isomorphic local privileges: per-region W_loc_ph[r],
//      W_loc_ss (small-angle orthogonal 32x32), W_loc_pe, W_loc_pt(local_dwell_age), W_loc_g,
//      empty_boost, edge_ctx, and full multi-hop gradient propagation through W_out/W_msg.
//      Differs ONLY in storing history in node-local state rather than on propagating packets.
//   2. FIXED_LAG_TAP upgraded to K=10 (covering full 1 + 1 + 8 horizon).
//   3. Evaluates BOTH Single-Path AND Concurrent/Interleaved Multi-Path Hub (Path 2 traverses shared
//      Hub X mid-dwell while Path 1 is still inside X!) + post-interference silent consolidation,
//      causal p_in transplant at Hub X, and 0.0e+00 OS-process checkpoint parity with 2 active packets.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int N_REG = 5;        // R0(U) -> R1(M1) -> R2(Hub X) -> R3(Post) -> R4(Y)
constexpr int D_IN = 32;
constexpr int D_OUT = 16;
constexpr int D_ACT = 32;
constexpr int D_EDGE = 16;
constexpr int D_DT = 8;
constexpr int D_PKT = 32;
constexpr int D_NODE_PKT = 64;
constexpr int D_NODE_LOC = 96;  // 64 fast + 32 slow = 96 (exact 1:1 match to 64 + 32)
constexpr int LAG_K = 10;       // Covers full 1 + 1 + 8 tick horizon!
constexpr int H_READOUT = 96;
constexpr int ENDO_CAP = 32;

constexpr int N_ORIGINS = 4;
constexpr int N_MODES = 2;
constexpr int N_DT_BINS = 2;    // 0: dt in [1..4], 1: dt in [5..8]
constexpr int N_COMBOS = N_ORIGINS * N_MODES * N_DT_BINS; // 16

enum ArmId {
    ARM_PACKET_CARRIED = 0,
    ARM_NODE_LOCAL_MATCHED = 1,
    ARM_PACKET_SHUFFLED = 2,
    ARM_PACKET_DT_ONLY = 3,
    ARM_FIXED_LAG_TAP_K10 = 4,
    N_ARMS = 5
};

const char* arm_name(int a) {
    switch (a) {
        case ARM_PACKET_CARRIED: return "PACKET_CARRIED";
        case ARM_NODE_LOCAL_MATCHED: return "NODE_LOCAL_MATCHED";
        case ARM_PACKET_SHUFFLED: return "PACKET_SHUFFLED_HISTORY";
        case ARM_PACKET_DT_ONLY: return "PACKET_DT_ONLY";
        case ARM_FIXED_LAG_TAP_K10: return "FIXED_LAG_TAP_K10";
        default: return "UNKNOWN";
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

// ============================================================================
// Grounded World (Zero Path-IDs / Oracle Flags Passed to Any Agent)
// ============================================================================
struct World {
    std::vector<std::vector<double>> P_u;     // [4][D_IN]
    std::vector<std::vector<double>> P_m;     // [2][D_IN]
    std::vector<double> P_hub;                // [D_IN]
    std::vector<double> P_post;               // [D_IN]
    std::vector<std::vector<double>> P_dist;  // [6][D_IN]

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
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < dim; ++j) out[i][j] = M.w[static_cast<size_t>(i) * dim + j];
            }
            return out;
        };
        auto bank_in = make_orth_bank(14, D_IN);
        P_u.assign(bank_in.begin(), bank_in.begin() + 4);
        P_m.assign(bank_in.begin() + 4, bank_in.begin() + 6);
        P_hub = bank_in[6];
        P_post = bank_in[7];
        P_dist.assign(bank_in.begin() + 8, bank_in.begin() + 14);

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
};

struct EpisodeSpec {
    int u = 0;
    int m = 0;
    int dt = 1;
    int dt_bin = 0;
    std::vector<std::vector<double>> x_hub_seq; // [dt][D_IN]
    std::vector<double> x0, x1, x3;
    std::vector<double> y_true;                 // [D_OUT]
};

EpisodeSpec sample_episode(const World& w, Rng64& rng, bool want_heldout,
                           int min_dt = 1, int fixed_u = -1, int fixed_m = -1, int fixed_dt = -1) {
    EpisodeSpec ep;
    while (true) {
        ep.u = (fixed_u >= 0) ? fixed_u : rng.randint(0, N_ORIGINS - 1);
        ep.m = (fixed_m >= 0) ? fixed_m : rng.randint(0, N_MODES - 1);
        ep.dt = (fixed_dt > 0) ? fixed_dt : rng.randint(min_dt, 8);
        ep.dt_bin = (ep.dt <= 4) ? 0 : 1;
        if (fixed_u >= 0 && fixed_m >= 0 && fixed_dt > 0) break;
        if (World::is_heldout(ep.u, ep.m, ep.dt_bin) == want_heldout) break;
    }
    ep.x0 = w.noisy_vec(w.P_u[ep.u], rng, 0.03);
    ep.x1 = w.noisy_vec(w.P_m[ep.m], rng, 0.03);
    ep.x3 = w.noisy_vec(w.P_post, rng, 0.03);

    ep.x_hub_seq.resize(ep.dt);
    for (int k = 0; k < ep.dt; ++k) {
        int dist_id = rng.randint(0, 5);
        double dist_amp = (rng.uniform01() < 0.45) ? 0.85 : 0.30;
        std::vector<double> base(D_IN, 0.0);
        for (int d = 0; d < D_IN; ++d) {
            base[d] = 0.85 * w.P_hub[d] + dist_amp * w.P_dist[dist_id][d];
        }
        ep.x_hub_seq[k] = w.noisy_vec(base, rng, 0.03);
    }
    ep.y_true = w.Y_combo[World::combo_id(ep.u, ep.m, ep.dt_bin)];
    return ep;
}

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
// Unified Agent Substrate (Isomorphic Node-Local vs Activation-Carried)
// ============================================================================
struct InFlightPacket {
    int path_id = 0; // Internal simulator slot index ONLY (never read by agent math or predictors!)
    std::vector<double> a_pkt;
    std::vector<double> p_pkt;
    int dt_pkt = 0;
};

struct TraceStep {
    int r = 0;
    int slot_idx = 0; // For packet tracking during backward gradient only
    std::vector<double> h_prev_slow;
    std::vector<double> h_fast;
    std::vector<double> phi_dt;
    std::vector<double> edge_ctx;
    double mod = 0.0;
    std::vector<double> cand_pre;
    std::vector<double> cand;
    std::vector<double> rot;
    std::vector<double> gate;
    std::vector<double> out;
    std::vector<double> a_in;
};

struct Agent {
    int arm = 0;
    uint64_t seed = 227151;
    int d_node = D_NODE_PKT;
    Rng64 rng;

    // Region local states [N_REG]
    std::vector<std::vector<double>> h;      // [N_REG][d_node]
    std::vector<std::vector<double>> h_prev; // [N_REG][d_node]
    std::vector<double> mod_ema;             // [N_REG]
    std::vector<int> local_dwell_age;        // [N_REG] purely local ticks since last incoming msg

    // Fixed edge contexts E_edge[0..3][D_EDGE]
    std::vector<std::vector<double>> E_edge;

    // Regional sensory & message projections
    std::vector<Mat> W_in;     // [N_REG]: D_IN -> 64 (fast)
    std::vector<Mat> W_msg;    // [N_REG]: D_ACT -> 64 (fast)
    std::vector<Mat> W_rec;    // [N_REG]: 64 -> 64
    std::vector<Mat> W_out;    // [N_REG]: d_node -> D_ACT
    std::vector<Mat> W_xpred;  // [N_REG]: d_node -> D_IN

    // Isomorphic 32D Trajectory Operator Weights (used identically for PACKET_CARRIED p_pkt AND NODE_LOCAL h_slow!)
    Mat W_ss;                  // [32 x 32] small-angle orthogonal propagator
    std::vector<Mat> W_sh;     // [N_REG]: [32 x 64]
    Mat W_se;                  // [32 x D_EDGE]
    Mat W_st;                  // [32 x D_DT]
    Mat W_sg;                  // [32 x (32 + 64 + D_EDGE + D_DT + 1)]
    std::vector<double> b_sg;  // [32]

    // Fixed-lag tap buffer for ARM_FIXED_LAG_TAP_K10
    std::vector<std::vector<double>> lag_buf; // [LAG_K][D_ACT]
    Mat W_tap;                                // [H_READOUT x (D_NODE_PKT + LAG_K * D_ACT)]

    // Bounded in-flight packet queue at Hub X (max 2 concurrent waves for multi-path!)
    std::deque<InFlightPacket> hub_packets;
    std::vector<std::vector<double>> pkt_shuffle_ring;
    int shuffle_ptr = 0;

    // Predictor Head at R4(Y): linear skip + 2-layer MLP [H_READOUT -> H_READOUT(tanh) -> D_OUT]
    Mat W_ylin, W_y1, W_y2;
    std::vector<double> b_y1, b_y2;

    // Endogenous unlabeled replay buffers (separate single & multi-path replay memory, zero oracle!)
    std::vector<std::vector<double>> endo_z;
    std::vector<std::vector<double>> endo_y;
    int endo_ptr = 0;

    int ep_done = 0;
    double train_loss_ema = 1.0;

    Agent() = default;

    void init(int arm_, uint64_t seed_) {
        arm = arm_;
        seed = seed_;
        d_node = (arm == ARM_NODE_LOCAL_MATCHED) ? D_NODE_LOC : D_NODE_PKT;
        rng = Rng64(seed_ ^ (0x50170450ULL + static_cast<uint64_t>(arm_) * 131ULL));

        h.assign(N_REG, std::vector<double>(d_node, 0.0));
        h_prev.assign(N_REG, std::vector<double>(d_node, 0.0));
        mod_ema.assign(N_REG, 0.5);
        local_dwell_age.assign(N_REG, 0);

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
            W_in[r] = Mat(64, D_IN);
            W_in[r].init_ortho(rng, 0.85);
            W_msg[r] = Mat(64, D_ACT);
            W_msg[r].init_ortho(rng, 0.85);
            W_rec[r] = Mat(64, 64);
            W_rec[r].init_normal(rng, 0.05 / 8.0);
            W_out[r] = Mat(D_ACT, d_node);
            W_out[r].init_ortho(rng, 0.90);
            // In NODE_LOCAL_MATCHED, ensure W_out[r] passes slow compartment [64..95] cleanly at init too!
            if (arm == ARM_NODE_LOCAL_MATCHED) {
                for (int i = 0; i < D_ACT; ++i) {
                    for (int j = 0; j < 64; ++j) W_out[r].w[static_cast<size_t>(i) * d_node + j] *= 0.35;
                    W_out[r].w[static_cast<size_t>(i) * d_node + 64 + i] = 0.85;
                }
            }
            W_xpred[r] = Mat(D_IN, d_node);
            W_xpred[r].init_normal(rng, 0.08);
        }

        // Identical 32D slow/packet operator initialization across PACKET_CARRIED and NODE_LOCAL_MATCHED!
        W_ss = Mat(D_PKT, D_PKT);
        W_ss.init_small_rot(rng, 0.08);
        W_sh.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            W_sh[r] = Mat(D_PKT, 64);
            W_sh[r].init_ortho(rng, 0.70);
        }
        W_se = Mat(D_PKT, D_EDGE);
        W_se.init_ortho(rng, 0.45);
        W_st = Mat(D_PKT, D_DT);
        W_st.init_ortho(rng, 0.45);
        W_sg = Mat(D_PKT, D_PKT + 64 + D_EDGE + D_DT + 1);
        W_sg.init_normal(rng, 0.08);
        b_sg.assign(D_PKT, -2.4);

        lag_buf.assign(LAG_K, std::vector<double>(D_ACT, 0.0));
        W_tap = Mat(H_READOUT, D_NODE_PKT + LAG_K * D_ACT);
        W_tap.init_normal(rng, 1.0 / std::sqrt(static_cast<double>(D_NODE_PKT + LAG_K * D_ACT)));

        hub_packets.clear();
        pkt_shuffle_ring.clear();
        shuffle_ptr = 0;

        W_ylin = Mat(D_OUT, H_READOUT);
        W_ylin.init_normal(rng, 0.25 / std::sqrt(static_cast<double>(H_READOUT)));
        W_y1 = Mat(H_READOUT, H_READOUT);
        W_y1.init_normal(rng, 0.30 / std::sqrt(static_cast<double>(H_READOUT)));
        b_y1.assign(H_READOUT, 0.0);
        W_y2 = Mat(D_OUT, H_READOUT);
        W_y2.init_normal(rng, 0.30 / std::sqrt(static_cast<double>(H_READOUT)));
        b_y2.assign(D_OUT, 0.0);

        endo_z.clear();
        endo_y.clear();
        endo_ptr = 0;
        ep_done = 0;
        train_loss_ema = 1.0;
    }

    static std::vector<double> encode_dt(int dt) {
        std::vector<double> phi(D_DT, 0.0);
        double t = static_cast<double>(std::min(dt, 12)) / 8.0;
        phi[0] = t;
        phi[1] = 1.0 - t;
        for (int k = 0; k < 3; ++k) {
            double freq = 1.5 * (k + 1);
            phi[2 + 2 * k] = std::sin(freq * t);
            phi[3 + 2 * k] = std::cos(freq * t);
        }
        return phi;
    }

    // Identical 32D Trajectory Operator F(s_in, h_fast, a_in, dt, mod, edge_ctx)
    std::vector<double> apply_F(int r, const std::vector<double>& s_in, const double* h_fast,
                                const std::vector<double>& a_in, int dt, double mod,
                                const std::vector<double>& edge_ctx, TraceStep* tr = nullptr) const {
        std::vector<double> phi = encode_dt(dt);
        std::vector<double> s_rot(D_PKT, 0.0);
        W_ss.mv_add(s_in.data(), s_rot.data(), 1.0);

        std::vector<double> cand_pre(D_PKT, 0.0);
        W_sh[r].mv_add(h_fast, cand_pre.data(), 1.0);
        W_se.mv_add(edge_ctx.data(), cand_pre.data(), 1.0);
        W_st.mv_add(phi.data(), cand_pre.data(), 1.0);
        std::vector<double> cand(D_PKT, 0.0);
        for (int i = 0; i < D_PKT; ++i) cand[i] = std::tanh(cand_pre[i]);

        double sin2 = dot_v(s_in.data(), s_in.data(), D_PKT);
        double empty_boost = 5.5 * std::exp(-2.0 * sin2);
        double a_nrm = norm2_v(a_in.data(), D_ACT);

        std::vector<double> g_in(D_PKT + 64 + D_EDGE + D_DT + 1, 0.0);
        for (int i = 0; i < D_PKT; ++i) g_in[i] = s_in[i];
        for (int i = 0; i < 64; ++i) g_in[D_PKT + i] = h_fast[i];
        for (int i = 0; i < D_EDGE; ++i) g_in[D_PKT + 64 + i] = edge_ctx[i];
        for (int i = 0; i < D_DT; ++i) g_in[D_PKT + 64 + D_EDGE + i] = phi[i];
        g_in[D_PKT + 64 + D_EDGE + D_DT] = mod;

        std::vector<double> g_logit = b_sg;
        W_sg.mv_add(g_in.data(), g_logit.data(), 1.0);
        std::vector<double> gate(D_PKT, 0.0);
        std::vector<double> s_out(D_PKT, 0.0);
        for (int i = 0; i < D_PKT; ++i) {
            gate[i] = sigmoid(g_logit[i] + empty_boost + 2.2 * std::min(1.0, a_nrm) + 0.6 * (mod - 0.5));
            s_out[i] = (1.0 - gate[i]) * s_rot[i] + gate[i] * cand[i];
        }
        std::vector<double> t_proj(D_PKT, 0.0);
        W_st.mv_add(phi.data(), t_proj.data(), 0.06);
        for (int i = 0; i < D_PKT; ++i) s_out[i] += t_proj[i];
        norm_cap(s_out, 5.0);

        if (tr) {
            tr->r = r;
            tr->h_prev_slow = s_in;
            tr->h_fast.assign(h_fast, h_fast + 64);
            tr->phi_dt = phi;
            tr->edge_ctx = edge_ctx;
            tr->mod = mod;
            tr->cand_pre = cand_pre;
            tr->cand = cand;
            tr->rot = s_rot;
            tr->gate = gate;
            tr->out = s_out;
            tr->a_in = a_in;
        }
        return s_out;
    }

    double update_region_local(int r, const std::vector<double>& x_in, const std::vector<double>& a_in,
                               const std::vector<double>& edge_ctx, double alpha_fast,
                               bool freeze_plast, TraceStep* tr_out = nullptr) {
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

        std::vector<double> pre(64, 0.0);
        W_in[r].mv_add(x_in.data(), pre.data(), 1.0);
        W_msg[r].mv_add(a_in.data(), pre.data(), 1.0);
        W_rec[r].mv_add(h_prev[r].data(), pre.data(), 0.25);
        for (int i = 0; i < 64; ++i) {
            h[r][i] = (1.0 - alpha_fast) * h_prev[r][i] + alpha_fast * std::tanh(pre[i]);
        }

        double a_nrm = norm2_v(a_in.data(), D_ACT);
        if (a_nrm > 0.1) local_dwell_age[r] = 1;
        else local_dwell_age[r] = std::min(12, local_dwell_age[r] + 1);

        if (arm == ARM_NODE_LOCAL_MATCHED) {
            // Node-local slow compartment uses IDENTICAL F operator on h_prev[r][64..95] + local_dwell_age[r]!
            std::vector<double> s_prev(h_prev[r].begin() + 64, h_prev[r].begin() + 96);
            std::vector<double> s_in_eff = s_prev;
            // Incoming activation a_in transfers upstream slow code into local node state at R1, R2, R3
            if (r >= 1 && a_nrm > 0.1) {
                for (int i = 0; i < D_PKT; ++i) {
                    s_in_eff[i] = 0.20 * s_prev[i] + 0.95 * a_in[i];
                }
            }
            // Note: pass zero_act for gate_a_nrm at r>=2 so incoming hub/post arrival doesn't overwrite s_in_eff with h_fast[2..3]!
            const std::vector<double> zero_gate_a(D_ACT, 0.0);
            const auto& gate_a = (r <= 1) ? a_in : zero_gate_a;
            std::vector<double> s_out = apply_F(r, s_in_eff, h[r].data(), gate_a, local_dwell_age[r], mod, edge_ctx, tr_out);
            for (int i = 0; i < D_PKT; ++i) h[r][64 + i] = s_out[i];
        }

        if (!freeze_plast) {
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
        std::vector<double> a(D_ACT, 0.0);
        W_out[r].mv_add(h[r].data(), a.data(), 1.0);
        for (double& v : a) v = std::tanh(v);
        return a;
    }

    void reset_stream_state() {
        for (int r = 0; r < N_REG; ++r) {
            std::fill(h[r].begin(), h[r].end(), 0.0);
            std::fill(h_prev[r].begin(), h_prev[r].end(), 0.0);
            local_dwell_age[r] = 0;
        }
        for (auto& v : lag_buf) std::fill(v.begin(), v.end(), 0.0);
        hub_packets.clear();
    }

    // Track per-path runtime across ticks (supports both single-path and 2-path interleaved hub!)
    struct PathState {
        EpisodeSpec ep;
        int stage = 0; // 0: U, 1: M1, 2: Hub X dwell, 3: R3 Post, 4: Done
        int dwell_k = 0;
        int t_start = 0;
        int path_id = 0;
        std::vector<double> a0, a1, a2, p0, p1;
        std::vector<TraceStep> traces;
        std::vector<double> z_r3, h_y, y_pred;
    };

    void step_path_at_tick(PathState& ps, int t_cur, bool freeze_plast,
                           const std::vector<double>* transplant_p = nullptr) {
        std::vector<double> zero_act(D_ACT, 0.0);
        std::vector<double> zero_edge(D_EDGE, 0.0);
        int local_t = t_cur - ps.t_start;
        if (local_t < 0 || ps.stage >= 4) return;

        if (ps.stage == 0) {
            TraceStep tr;
            // On single-path or path 1 start, R0 receives x0
            std::fill(h[0].begin(), h[0].end(), 0.0);
            std::fill(h_prev[0].begin(), h_prev[0].end(), 0.0);
            local_dwell_age[0] = 0;
            double m0 = update_region_local(0, ps.ep.x0, zero_act, E_edge[0], 0.85, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &tr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) ps.traces.push_back(std::move(tr));
            ps.a0 = emit_act(0);
            if (arm == ARM_FIXED_LAG_TAP_K10) {
                std::rotate(lag_buf.rbegin(), lag_buf.rbegin() + 1, lag_buf.rend());
                lag_buf[0] = ps.a0;
            }
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP_K10) {
                TraceStep ptr;
                std::vector<double> p_zero(D_PKT, 0.0);
                ps.p0 = apply_F(0, p_zero, h[0].data(), zero_act, 0, m0, E_edge[0], &ptr);
                ps.traces.push_back(std::move(ptr));
            }
            ps.stage = 1;
        } else if (ps.stage == 1) {
            TraceStep tr;
            std::fill(h[1].begin(), h[1].end(), 0.0);
            std::fill(h_prev[1].begin(), h_prev[1].end(), 0.0);
            local_dwell_age[1] = 0;
            double m1 = update_region_local(1, ps.ep.x1, ps.a0, E_edge[1], 0.85, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &tr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) ps.traces.push_back(std::move(tr));
            ps.a1 = emit_act(1);
            if (arm == ARM_FIXED_LAG_TAP_K10) {
                std::rotate(lag_buf.rbegin(), lag_buf.rbegin() + 1, lag_buf.rend());
                lag_buf[0] = ps.a1;
            }
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP_K10) {
                TraceStep ptr;
                ps.p1 = apply_F(1, ps.p0, h[1].data(), ps.a0, 1, m1, E_edge[1], &ptr);
                ps.traces.push_back(std::move(ptr));

                InFlightPacket pkt;
                pkt.path_id = ps.path_id;
                pkt.a_pkt = ps.a1;
                pkt.dt_pkt = 0;
                if (transplant_p) {
                    pkt.p_pkt = *transplant_p;
                } else if (arm == ARM_PACKET_DT_ONLY) {
                    pkt.p_pkt.assign(D_PKT, 0.0);
                } else if (arm == ARM_PACKET_SHUFFLED) {
                    if (!pkt_shuffle_ring.empty()) {
                        int pick = rng.randint(0, static_cast<int>(pkt_shuffle_ring.size()) - 1);
                        pkt.p_pkt = pkt_shuffle_ring[pick];
                    } else {
                        pkt.p_pkt = ps.p1;
                    }
                    if (!freeze_plast) {
                        if (static_cast<int>(pkt_shuffle_ring.size()) < 32) pkt_shuffle_ring.push_back(ps.p1);
                        else { pkt_shuffle_ring[shuffle_ptr % 32] = ps.p1; shuffle_ptr++; }
                    }
                } else {
                    pkt.p_pkt = ps.p1;
                }
                hub_packets.push_back(std::move(pkt));
            }
            ps.dwell_k = 0;
            ps.stage = 2;
        } else if (ps.stage == 2) {
            const auto& msg_in = (ps.dwell_k == 0) ? ps.a1 : zero_act;
            const auto& edge_in = (ps.dwell_k == 0) ? E_edge[2] : zero_edge;
            TraceStep tr;
            double m2 = update_region_local(2, ps.ep.x_hub_seq[ps.dwell_k], msg_in, edge_in, 0.72, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &tr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) ps.traces.push_back(std::move(tr));
            if (arm == ARM_FIXED_LAG_TAP_K10) {
                std::rotate(lag_buf.rbegin(), lag_buf.rbegin() + 1, lag_buf.rend());
                lag_buf[0] = emit_act(2);
            }
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP_K10) {
                // Update matching in-flight packet inside R2(X)
                for (auto& pkt : hub_packets) {
                    if (pkt.path_id == ps.path_id) {
                        pkt.dt_pkt += 1;
                        TraceStep ptr;
                        pkt.p_pkt = apply_F(2, pkt.p_pkt, h[2].data(), msg_in, pkt.dt_pkt, m2, edge_in, &ptr);
                        ps.traces.push_back(std::move(ptr));
                        break;
                    }
                }
            }
            ps.dwell_k++;
            if (ps.dwell_k >= ps.ep.dt) {
                ps.a2 = emit_act(2);
                ps.stage = 3;
            }
        } else if (ps.stage == 3) {
            std::fill(h[3].begin(), h[3].end(), 0.0);
            std::fill(h_prev[3].begin(), h_prev[3].end(), 0.0);
            local_dwell_age[3] = 0;
            TraceStep tr;
            double m3 = update_region_local(3, ps.ep.x3, ps.a2, E_edge[3], 0.80, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &tr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) ps.traces.push_back(std::move(tr));

            std::vector<double> p3(D_PKT, 0.0);
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP_K10) {
                // Pop oldest FIFO packet (or matching path_id in FIFO queue; zero oracle!)
                if (!hub_packets.empty()) {
                    InFlightPacket pkt = std::move(hub_packets.front());
                    hub_packets.pop_front();
                    TraceStep ptr;
                    p3 = apply_F(3, pkt.p_pkt, h[3].data(), ps.a2, pkt.dt_pkt, m3, E_edge[3], &ptr);
                    ps.traces.push_back(std::move(ptr));
                }
            }

            ps.z_r3.assign(H_READOUT, 0.0);
            if (arm == ARM_NODE_LOCAL_MATCHED) {
                ps.z_r3 = h[3];
            } else if (arm == ARM_FIXED_LAG_TAP_K10) {
                std::vector<double> tap_in(D_NODE_PKT + LAG_K * D_ACT, 0.0);
                for (int i = 0; i < D_NODE_PKT; ++i) tap_in[i] = h[3][i];
                for (int k = 0; k < LAG_K; ++k) {
                    for (int j = 0; j < D_ACT; ++j) tap_in[D_NODE_PKT + k * D_ACT + j] = lag_buf[k][j];
                }
                W_tap.mv_add(tap_in.data(), ps.z_r3.data(), 1.0);
                for (double& v : ps.z_r3) v = std::tanh(v);
            } else {
                for (int i = 0; i < D_NODE_PKT; ++i) ps.z_r3[i] = h[3][i];
                for (int i = 0; i < D_PKT; ++i) ps.z_r3[D_NODE_PKT + i] = p3[i];
            }

            std::vector<double> h_y_pre = b_y1;
            W_y1.mv_add(ps.z_r3.data(), h_y_pre.data(), 1.0);
            ps.h_y.resize(H_READOUT);
            for (int i = 0; i < H_READOUT; ++i) ps.h_y[i] = std::tanh(h_y_pre[i]);
            ps.y_pred = b_y2;
            W_ylin.mv_add(ps.z_r3.data(), ps.y_pred.data(), 1.0);
            W_y2.mv_add(ps.h_y.data(), ps.y_pred.data(), 1.0);

            if (!freeze_plast) {
                learn_from_outcome(ps, ps.ep.y_true, 0.025, 3e-4, true);
                if (static_cast<int>(endo_z.size()) < ENDO_CAP) {
                    endo_z.push_back(ps.z_r3);
                    endo_y.push_back(ps.y_pred);
                } else {
                    endo_z[endo_ptr % ENDO_CAP] = ps.z_r3;
                    endo_y[endo_ptr % ENDO_CAP] = ps.y_pred;
                    endo_ptr++;
                }
                ep_done++;
            }
            ps.stage = 4;
        }
    }

    void learn_from_outcome(const PathState& ps, const std::vector<double>& target,
                            double lr, double wd = 3e-4, bool adapt_carrier = true) {
        std::vector<double> d_y(D_OUT, 0.0);
        double loss = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            double err = ps.y_pred[i] - target[i];
            d_y[i] = err;
            loss += err * err;
        }
        train_loss_ema = 0.98 * train_loss_ema + 0.02 * (loss / D_OUT);

        std::vector<double> d_hy(H_READOUT, 0.0);
        W_y2.tmv_add(d_y.data(), d_hy.data(), 1.0);

        for (int i = 0; i < D_OUT; ++i) {
            b_y2[i] -= lr * d_y[i];
            double* row_l = &W_ylin.w[static_cast<size_t>(i) * H_READOUT];
            double* row = &W_y2.w[static_cast<size_t>(i) * H_READOUT];
            for (int j = 0; j < H_READOUT; ++j) {
                row_l[j] = (1.0 - lr * wd) * row_l[j] - lr * d_y[i] * ps.z_r3[j];
                row[j] = (1.0 - lr * (wd * 20.0)) * row[j] - lr * d_y[i] * ps.h_y[j];
            }
        }

        std::vector<double> d_hy_pre(H_READOUT, 0.0);
        for (int i = 0; i < H_READOUT; ++i) d_hy_pre[i] = d_hy[i] * (1.0 - ps.h_y[i] * ps.h_y[i]);
        std::vector<double> d_zr3(H_READOUT, 0.0);
        W_ylin.tmv_add(d_y.data(), d_zr3.data(), 1.0);
        W_y1.tmv_add(d_hy_pre.data(), d_zr3.data(), 1.0);

        for (int i = 0; i < H_READOUT; ++i) {
            b_y1[i] -= lr * d_hy_pre[i];
            double* row = &W_y1.w[static_cast<size_t>(i) * H_READOUT];
            for (int j = 0; j < H_READOUT; ++j) {
                row[j] = (1.0 - lr * (wd * 20.0)) * row[j] - lr * d_hy_pre[i] * ps.z_r3[j];
            }
        }

        if (adapt_carrier && (arm == ARM_PACKET_CARRIED || arm == ARM_NODE_LOCAL_MATCHED) && !ps.traces.empty()) {
            std::vector<double> d_s(D_PKT, 0.0);
            for (int i = 0; i < D_PKT; ++i) d_s[i] = d_zr3[64 + i];
            double lr_f = lr * 1.10;
            for (int t = static_cast<int>(ps.traces.size()) - 1; t >= 0; --t) {
                const auto& tr = ps.traces[t];
                std::vector<double> d_s_next(D_PKT, 0.0);
                std::vector<double> d_cand_pre(D_PKT, 0.0);
                std::vector<double> d_g_pre(D_PKT, 0.0);
                std::vector<double> d_srot(D_PKT, 0.0);
                for (int i = 0; i < D_PKT; ++i) {
                    double g = tr.gate[i];
                    d_srot[i] = d_s[i] * (1.0 - g);
                    d_cand_pre[i] = d_s[i] * g * (1.0 - tr.cand[i] * tr.cand[i]);
                    d_g_pre[i] = d_s[i] * (tr.cand[i] - tr.rot[i]) * g * (1.0 - g);
                }
                W_ss.tmv_add(d_srot.data(), d_s_next.data(), 1.0);

                for (int i = 0; i < D_PKT; ++i) {
                    double dc = d_cand_pre[i];
                    double* r_sh = &W_sh[tr.r].w[static_cast<size_t>(i) * 64];
                    for (int j = 0; j < 64; ++j) r_sh[j] -= lr_f * dc * tr.h_fast[j];
                    double* r_se = &W_se.w[static_cast<size_t>(i) * D_EDGE];
                    for (int j = 0; j < D_EDGE; ++j) r_se[j] -= lr_f * dc * tr.edge_ctx[j];
                    double* r_st = &W_st.w[static_cast<size_t>(i) * D_DT];
                    for (int j = 0; j < D_DT; ++j) r_st[j] -= lr_f * (dc + 0.06 * d_s[i]) * tr.phi_dt[j];

                    double dg = d_g_pre[i];
                    b_sg[i] -= lr_f * dg;
                    double* r_sg = &W_sg.w[static_cast<size_t>(i) * (D_PKT + 64 + D_EDGE + D_DT + 1)];
                    for (int j = 0; j < D_PKT; ++j) r_sg[j] -= lr_f * dg * tr.h_prev_slow[j];
                    for (int j = 0; j < 64; ++j) r_sg[D_PKT + j] -= lr_f * dg * tr.h_fast[j];
                    for (int j = 0; j < D_EDGE; ++j) r_sg[D_PKT + 64 + j] -= lr_f * dg * tr.edge_ctx[j];
                    for (int j = 0; j < D_DT; ++j) r_sg[D_PKT + 64 + D_EDGE + j] -= lr_f * dg * tr.phi_dt[j];
                    r_sg[D_PKT + 64 + D_EDGE + D_DT] -= lr_f * dg * tr.mod;
                }
                // In NODE_LOCAL_MATCHED, also adapt W_out[r-1] when crossing R2->R3!
                if (arm == ARM_NODE_LOCAL_MATCHED && tr.r >= 2 && norm2_v(tr.a_in.data(), D_ACT) > 0.1) {
                    std::vector<double> d_a(D_ACT, 0.0);
                    for (int i = 0; i < D_ACT; ++i) d_a[i] = 0.85 * d_s_next[i] * (1.0 - tr.a_in[i] * tr.a_in[i]);
                    for (int i = 0; i < D_ACT; ++i) {
                        double* r_o = &W_out[tr.r - 1].w[static_cast<size_t>(i) * d_node];
                        for (int j = 0; j < 32; ++j) r_o[64 + j] -= lr_f * 0.35 * d_a[i] * tr.h_prev_slow[j];
                    }
                }
                d_s.swap(d_s_next);
                norm_cap(d_s, 2.0);
            }
        } else if (adapt_carrier && arm == ARM_FIXED_LAG_TAP_K10) {
            std::vector<double> tap_in(D_NODE_PKT + LAG_K * D_ACT, 0.0);
            for (int i = 0; i < D_NODE_PKT; ++i) tap_in[i] = h[3][i];
            for (int k = 0; k < LAG_K; ++k) {
                for (int j = 0; j < D_ACT; ++j) tap_in[D_NODE_PKT + k * D_ACT + j] = lag_buf[k][j];
            }
            double lr_t = lr * 0.60;
            for (int i = 0; i < H_READOUT; ++i) {
                double dz = d_zr3[i] * (1.0 - ps.z_r3[i] * ps.z_r3[i]);
                double* row = &W_tap.w[static_cast<size_t>(i) * (D_NODE_PKT + LAG_K * D_ACT)];
                for (int j = 0; j < D_NODE_PKT + LAG_K * D_ACT; ++j) row[j] -= lr_t * dz * tap_in[j];
            }
        }
    }

    PathState run_single_episode(const EpisodeSpec& ep, bool freeze_plast,
                                 const std::vector<double>* transplant_p = nullptr) {
        reset_stream_state();
        PathState ps;
        ps.ep = ep;
        ps.t_start = 0;
        ps.path_id = 1;
        int t = 0;
        while (ps.stage < 4) {
            step_path_at_tick(ps, t, freeze_plast, transplant_p);
            t++;
        }
        return ps;
    }

    // Concurrent / Interleaved Multi-Path Episode:
    // Path 1 starts at t=0 (dwells at X t=2..2+dt1-1). Path 2 starts at t=3 (enters R2(X) at t=5 while Path 1 is STILL in X!).
    // Ensures Path 1 exits X at t=2+dt1 (with dt1 >= 4 -> t_exit1 >= 6, AFTER Path 2 hit X at t=5!)
    std::pair<PathState, PathState> run_concurrent_episode(const EpisodeSpec& ep1, const EpisodeSpec& ep2,
                                                           bool freeze_plast) {
        reset_stream_state();
        PathState p1, p2;
        p1.ep = ep1; p1.t_start = 0; p1.path_id = 1;
        p2.ep = ep2; p2.t_start = 3; p2.path_id = 2;
        int t = 0;
        while (p1.stage < 4 || p2.stage < 4) {
            if (p1.stage < 4) step_path_at_tick(p1, t, freeze_plast, nullptr);
            if (p2.stage < 4) step_path_at_tick(p2, t, freeze_plast, nullptr);
            t++;
        }
        return {p1, p2};
    }

    void run_silent_consolidation(int ticks) {
        if (endo_z.empty()) return;
        for (int t = 0; t < ticks; ++t) {
            int idx = rng.randint(0, static_cast<int>(endo_z.size()) - 1);
            PathState ps;
            ps.z_r3 = endo_z[idx];
            std::vector<double> h_y_pre = b_y1;
            W_y1.mv_add(ps.z_r3.data(), h_y_pre.data(), 1.0);
            ps.h_y.resize(H_READOUT);
            for (int i = 0; i < H_READOUT; ++i) ps.h_y[i] = std::tanh(h_y_pre[i]);
            ps.y_pred = b_y2;
            W_ylin.mv_add(ps.z_r3.data(), ps.y_pred.data(), 1.0);
            W_y2.mv_add(ps.h_y.data(), ps.y_pred.data(), 1.0);
            learn_from_outcome(ps, endo_y[idx], 0.020, 3e-4, false);
        }
    }

    void save_ckpt(std::ostream& os) const {
        write_pod(os, arm); write_pod(os, seed); write_pod(os, d_node); write_pod(os, rng.s);
        for (int r = 0; r < N_REG; ++r) {
            write_vec(os, h[r]); write_vec(os, h_prev[r]); write_pod(os, local_dwell_age[r]);
        }
        write_vec(os, mod_ema);
        for (int r = 0; r < 4; ++r) write_vec(os, E_edge[r]);
        for (int r = 0; r < N_REG; ++r) {
            write_mat(os, W_in[r]); write_mat(os, W_msg[r]); write_mat(os, W_rec[r]);
            write_mat(os, W_out[r]); write_mat(os, W_xpred[r]);
        }
        write_mat(os, W_ss);
        for (int r = 0; r < N_REG; ++r) write_mat(os, W_sh[r]);
        write_mat(os, W_se); write_mat(os, W_st); write_mat(os, W_sg); write_vec(os, b_sg);
        for (int k = 0; k < LAG_K; ++k) write_vec(os, lag_buf[k]);
        write_mat(os, W_tap);
        uint32_t hp_sz = static_cast<uint32_t>(hub_packets.size());
        write_pod(os, hp_sz);
        for (const auto& pkt : hub_packets) {
            write_pod(os, pkt.path_id); write_vec(os, pkt.a_pkt);
            write_vec(os, pkt.p_pkt); write_pod(os, pkt.dt_pkt);
        }
        uint32_t sh_sz = static_cast<uint32_t>(pkt_shuffle_ring.size());
        write_pod(os, sh_sz);
        for (const auto& v : pkt_shuffle_ring) write_vec(os, v);
        write_pod(os, shuffle_ptr);
        write_mat(os, W_ylin); write_mat(os, W_y1); write_mat(os, W_y2);
        write_vec(os, b_y1); write_vec(os, b_y2);
        uint32_t ez_sz = static_cast<uint32_t>(endo_z.size());
        write_pod(os, ez_sz);
        for (size_t i = 0; i < ez_sz; ++i) { write_vec(os, endo_z[i]); write_vec(os, endo_y[i]); }
        write_pod(os, endo_ptr); write_pod(os, ep_done); write_pod(os, train_loss_ema);
    }

    void load_ckpt(std::istream& is) {
        read_pod(is, arm); read_pod(is, seed); read_pod(is, d_node); read_pod(is, rng.s);
        h.resize(N_REG); h_prev.resize(N_REG); local_dwell_age.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            read_vec(is, h[r]); read_vec(is, h_prev[r]); read_pod(is, local_dwell_age[r]);
        }
        read_vec(is, mod_ema);
        E_edge.resize(4);
        for (int r = 0; r < 4; ++r) read_vec(is, E_edge[r]);
        W_in.resize(N_REG); W_msg.resize(N_REG); W_rec.resize(N_REG);
        W_out.resize(N_REG); W_xpred.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            read_mat(is, W_in[r]); read_mat(is, W_msg[r]); read_mat(is, W_rec[r]);
            read_mat(is, W_out[r]); read_mat(is, W_xpred[r]);
        }
        read_mat(is, W_ss);
        W_sh.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) read_mat(is, W_sh[r]);
        read_mat(is, W_se); read_mat(is, W_st); read_mat(is, W_sg); read_vec(is, b_sg);
        lag_buf.resize(LAG_K);
        for (int k = 0; k < LAG_K; ++k) read_vec(is, lag_buf[k]);
        read_mat(is, W_tap);
        uint32_t hp_sz = 0;
        read_pod(is, hp_sz);
        hub_packets.clear();
        for (uint32_t i = 0; i < hp_sz; ++i) {
            InFlightPacket pkt;
            read_pod(is, pkt.path_id); read_vec(is, pkt.a_pkt);
            read_vec(is, pkt.p_pkt); read_pod(is, pkt.dt_pkt);
            hub_packets.push_back(std::move(pkt));
        }
        uint32_t sh_sz = 0;
        read_pod(is, sh_sz);
        pkt_shuffle_ring.resize(sh_sz);
        for (uint32_t i = 0; i < sh_sz; ++i) read_vec(is, pkt_shuffle_ring[i]);
        read_pod(is, shuffle_ptr);
        read_mat(is, W_ylin); read_mat(is, W_y1); read_mat(is, W_y2);
        read_vec(is, b_y1); read_vec(is, b_y2);
        uint32_t ez_sz = 0;
        read_pod(is, ez_sz);
        endo_z.resize(ez_sz); endo_y.resize(ez_sz);
        for (uint32_t i = 0; i < ez_sz; ++i) { read_vec(is, endo_z[i]); read_vec(is, endo_y[i]); }
        read_pod(is, endo_ptr); read_pod(is, ep_done); read_pod(is, train_loss_ema);
    }

    double max_abs_diff(const Agent& o) const {
        double m = 0.0;
        auto chk_v = [&](const std::vector<double>& a, const std::vector<double>& b) {
            if (a.size() != b.size()) { m = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
        };
        if (rng.s != o.rng.s || ep_done != o.ep_done || hub_packets.size() != o.hub_packets.size()) return 1e9;
        m = std::max(m, std::abs(train_loss_ema - o.train_loss_ema));
        for (int r = 0; r < N_REG; ++r) {
            chk_v(h[r], o.h[r]); chk_v(h_prev[r], o.h_prev[r]);
            chk_v(W_in[r].w, o.W_in[r].w); chk_v(W_msg[r].w, o.W_msg[r].w);
            chk_v(W_rec[r].w, o.W_rec[r].w); chk_v(W_out[r].w, o.W_out[r].w);
            chk_v(W_sh[r].w, o.W_sh[r].w);
        }
        for (size_t k = 0; k < hub_packets.size(); ++k) {
            chk_v(hub_packets[k].p_pkt, o.hub_packets[k].p_pkt);
            chk_v(hub_packets[k].a_pkt, o.hub_packets[k].a_pkt);
        }
        chk_v(W_ss.w, o.W_ss.w); chk_v(W_se.w, o.W_se.w); chk_v(W_st.w, o.W_st.w);
        chk_v(W_sg.w, o.W_sg.w); chk_v(b_sg, o.b_sg);
        chk_v(W_ylin.w, o.W_ylin.w); chk_v(W_y1.w, o.W_y1.w); chk_v(W_y2.w, o.W_y2.w);
        chk_v(b_y1, o.b_y1); chk_v(b_y2, o.b_y2);
        return m;
    }
};

// ============================================================================
// Evaluation & Causal Intervention
// ============================================================================
struct SeedArmResult {
    uint64_t seed = 0;
    int arm = 0;
    double single_seen_acc = 0.0;
    double single_heldout_acc = 0.0;
    double single_heldout_origin = 0.0;
    double multi_heldout_acc = 0.0;
    double multi_heldout_origin = 0.0;
    double multi_p2_heldout_acc = 0.0;
    double consol_single_acc = 0.0;
    double consol_multi_acc = 0.0;
    double transplant_flip_b = 0.0;
    double sham_flip = 0.0;
    double transplant_selectivity = 0.0;
    double transplant_cos_margin = 0.0;
    double sham_cos_margin = 0.0;
};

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

std::pair<double, double> eval_single(Agent& ag, const World& w, Rng64& rng, bool heldout, int n_eps) {
    int ok = 0, u_ok = 0;
    for (int i = 0; i < n_eps; ++i) {
        EpisodeSpec ep = sample_episode(w, rng, heldout);
        auto ps = ag.run_single_episode(ep, true);
        if (score_combo(ps.y_pred, w) == World::combo_id(ep.u, ep.m, ep.dt_bin)) ok++;
        if (score_origin(ps.y_pred, w) == ep.u) u_ok++;
    }
    return {static_cast<double>(ok) / n_eps, static_cast<double>(u_ok) / n_eps};
}

void eval_concurrent(Agent& ag, const World& w, Rng64& rng, bool heldout, int n_eps,
                     double& p1_acc, double& p1_u_acc, double& p2_acc) {
    int ok1 = 0, u1 = 0, ok2 = 0;
    for (int i = 0; i < n_eps; ++i) {
        // Path 1 has dt >= 4 so Path 2 (entering X at t=5) ALWAYS traverses Hub X BEFORE Path 1 exits (t >= 6)!
        EpisodeSpec ep1 = sample_episode(w, rng, heldout, 4);
        EpisodeSpec ep2 = sample_episode(w, rng, heldout, 2);
        auto [p1, p2] = ag.run_concurrent_episode(ep1, ep2, true);
        if (score_combo(p1.y_pred, w) == World::combo_id(ep1.u, ep1.m, ep1.dt_bin)) ok1++;
        if (score_origin(p1.y_pred, w) == ep1.u) u1++;
        if (score_combo(p2.y_pred, w) == World::combo_id(ep2.u, ep2.m, ep2.dt_bin)) ok2++;
    }
    p1_acc = static_cast<double>(ok1) / n_eps;
    p1_u_acc = static_cast<double>(u1) / n_eps;
    p2_acc = static_cast<double>(ok2) / n_eps;
}

void run_transplant_probe(Agent& ag, const World& w, Rng64& tr_rng,
                          double& flip_b_out, double& sham_flip_out, double& sel_out,
                          double& cos_margin_out, double& sham_cos_margin_out) {
    if (ag.arm != ARM_PACKET_CARRIED && ag.arm != ARM_PACKET_SHUFFLED) {
        flip_b_out = 0.0; sham_flip_out = 0.0; sel_out = 1.0;
        cos_margin_out = 0.0; sham_cos_margin_out = 0.0;
        return;
    }
    const int n_pairs = 120;
    int flip_b = 0, sham_f = 0, valid = 0;
    double tr_marg = 0.0, sh_marg = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        int uA = tr_rng.randint(0, N_ORIGINS - 1);
        int uB = (uA + tr_rng.randint(1, N_ORIGINS - 1)) % N_ORIGINS;
        int m = tr_rng.randint(0, N_MODES - 1);
        int dt = tr_rng.randint(2, 7);

        EpisodeSpec epA = sample_episode(w, tr_rng, false, 1, uA, m, dt);
        EpisodeSpec epB = sample_episode(w, tr_rng, false, 1, uB, m, dt);

        auto psA = ag.run_single_episode(epA, true);
        if (score_origin(psA.y_pred, w) != uA) continue;
        valid++;

        auto psB = ag.run_single_episode(epB, true);
        std::vector<double> p_B = psB.traces[1].out;
        std::vector<double> p_A = psA.traces[1].out;

        auto ps_tr = ag.run_single_episode(epA, true, &p_B);
        if (score_origin(ps_tr.y_pred, w) == uB) flip_b++;
        tr_marg += cosine_v(ps_tr.y_pred, w.Y_u[uB]) - cosine_v(ps_tr.y_pred, w.Y_u[uA]);

        std::vector<double> p_sham(D_PKT, 0.0);
        for (double& v : p_sham) v = tr_rng.normal();
        auto proj_out = [&](const std::vector<double>& ref) {
            double r2 = dot_v(ref.data(), ref.data(), D_PKT);
            if (r2 > 1e-12) {
                double d = dot_v(p_sham.data(), ref.data(), D_PKT) / r2;
                for (int j = 0; j < D_PKT; ++j) p_sham[j] -= d * ref[j];
            }
        };
        proj_out(p_A); proj_out(p_B); proj_out(p_A);
        l2_norm_inplace(p_sham, norm2_v(p_B.data(), D_PKT));

        auto ps_sh = ag.run_single_episode(epA, true, &p_sham);
        if (score_origin(ps_sh.y_pred, w) == uB) sham_f++;
        sh_marg += cosine_v(ps_sh.y_pred, w.Y_u[uB]) - cosine_v(ps_sh.y_pred, w.Y_u[uA]);
    }
    int denom = std::max(1, valid);
    flip_b_out = static_cast<double>(flip_b) / denom;
    sham_flip_out = static_cast<double>(sham_f) / denom;
    sel_out = flip_b_out / std::max(0.01, sham_flip_out);
    cos_margin_out = tr_marg / denom;
    sham_cos_margin_out = sh_marg / denom;
}

SeedArmResult run_seed_arm(uint64_t seed, int arm, int n_train_eps = 4200) {
    World w(seed);
    Agent ag;
    ag.init(arm, seed);

    Rng64 tr_rng(seed ^ 0xA11CE00ULL);
    Rng64 ev_rng(seed ^ 0xE7A1000ULL);

    // Phase 1: Interleaved training (50% single-path, 50% concurrent multi-path on 12 seen combos)
    for (int e = 0; e < n_train_eps; ++e) {
        if ((e % 2) == 0) {
            EpisodeSpec ep = sample_episode(w, tr_rng, false);
            ag.run_single_episode(ep, false);
        } else {
            EpisodeSpec ep1 = sample_episode(w, tr_rng, false, 4);
            EpisodeSpec ep2 = sample_episode(w, tr_rng, false, 2);
            ag.run_concurrent_episode(ep1, ep2, false);
        }
    }

    // Phase 2: Held-out evaluations (Single-Path AND Concurrent Multi-Path)
    auto [s_seen, _su] = eval_single(ag, w, ev_rng, false, 200);
    auto [s_held, s_held_u] = eval_single(ag, w, ev_rng, true, 200);
    double m_held = 0.0, m_held_u = 0.0, m_p2_held = 0.0;
    eval_concurrent(ag, w, ev_rng, true, 200, m_held, m_held_u, m_p2_held);

    // Phase 3: Causal p_in transplant at Hub X
    double tr_b = 0.0, sh_f = 0.0, sel = 1.0, tr_cm = 0.0, sh_cm = 0.0;
    run_transplant_probe(ag, w, ev_rng, tr_b, sh_f, sel, tr_cm, sh_cm);

    // Phase 4: Interference (120 distractor episodes) + Silent Consolidation (400 ticks)
    for (int e = 0; e < 120; ++e) {
        EpisodeSpec ep = sample_episode(w, tr_rng, false);
        for (int d = 0; d < D_OUT; ++d) ep.y_true[d] = w.P_dist[e % 6][d];
        l2_norm_inplace(ep.y_true, 1.0);
        auto ps = ag.run_single_episode(ep, true);
        ag.learn_from_outcome(ps, ep.y_true, 0.002, 3e-4, false);
    }
    ag.run_silent_consolidation(400);

    auto [cs_held, _csu] = eval_single(ag, w, ev_rng, true, 200);
    double cm_held = 0.0, _cmu = 0.0, _cmp2 = 0.0;
    eval_concurrent(ag, w, ev_rng, true, 200, cm_held, _cmu, _cmp2);

    SeedArmResult res;
    res.seed = seed;
    res.arm = arm;
    res.single_seen_acc = s_seen;
    res.single_heldout_acc = s_held;
    res.single_heldout_origin = s_held_u;
    res.multi_heldout_acc = m_held;
    res.multi_heldout_origin = m_held_u;
    res.multi_p2_heldout_acc = m_p2_held;
    res.consol_single_acc = cs_held;
    res.consol_multi_acc = cm_held;
    res.transplant_flip_b = tr_b;
    res.sham_flip = sh_f;
    res.transplant_selectivity = sel;
    res.transplant_cos_margin = tr_cm;
    res.sham_cos_margin = sh_cm;
    return res;
}

// Checkpoint mid-concurrent-episode with 2 active packets inside R2(Hub X)!
void save_trace_step(std::ostream& os, const TraceStep& tr) {
    write_pod(os, tr.r); write_pod(os, tr.slot_idx);
    write_vec(os, tr.h_prev_slow); write_vec(os, tr.h_fast);
    write_vec(os, tr.phi_dt); write_vec(os, tr.edge_ctx);
    write_pod(os, tr.mod); write_vec(os, tr.cand_pre);
    write_vec(os, tr.cand); write_vec(os, tr.rot);
    write_vec(os, tr.gate); write_vec(os, tr.out); write_vec(os, tr.a_in);
}
void load_trace_step(std::istream& is, TraceStep& tr) {
    read_pod(is, tr.r); read_pod(is, tr.slot_idx);
    read_vec(is, tr.h_prev_slow); read_vec(is, tr.h_fast);
    read_vec(is, tr.phi_dt); read_vec(is, tr.edge_ctx);
    read_pod(is, tr.mod); read_vec(is, tr.cand_pre);
    read_vec(is, tr.cand); read_vec(is, tr.rot);
    read_vec(is, tr.gate); read_vec(is, tr.out); read_vec(is, tr.a_in);
}
void save_ep(std::ostream& os, const EpisodeSpec& ep) {
    write_pod(os, ep.u); write_pod(os, ep.m); write_pod(os, ep.dt); write_pod(os, ep.dt_bin);
    write_vec(os, ep.x0); write_vec(os, ep.x1); write_vec(os, ep.x3); write_vec(os, ep.y_true);
    for (int k = 0; k < ep.dt; ++k) write_vec(os, ep.x_hub_seq[k]);
}
void load_ep(std::istream& is, EpisodeSpec& ep) {
    read_pod(is, ep.u); read_pod(is, ep.m); read_pod(is, ep.dt); read_pod(is, ep.dt_bin);
    read_vec(is, ep.x0); read_vec(is, ep.x1); read_vec(is, ep.x3); read_vec(is, ep.y_true);
    ep.x_hub_seq.resize(ep.dt);
    for (int k = 0; k < ep.dt; ++k) read_vec(is, ep.x_hub_seq[k]);
}
void save_ps(std::ostream& os, const Agent::PathState& ps) {
    save_ep(os, ps.ep);
    write_pod(os, ps.stage); write_pod(os, ps.dwell_k);
    write_pod(os, ps.t_start); write_pod(os, ps.path_id);
    write_vec(os, ps.a0); write_vec(os, ps.a1); write_vec(os, ps.a2);
    write_vec(os, ps.p0); write_vec(os, ps.p1);
    uint32_t tn = static_cast<uint32_t>(ps.traces.size());
    write_pod(os, tn);
    for (const auto& tr : ps.traces) save_trace_step(os, tr);
}
void load_ps(std::istream& is, Agent::PathState& ps) {
    load_ep(is, ps.ep);
    read_pod(is, ps.stage); read_pod(is, ps.dwell_k);
    read_pod(is, ps.t_start); read_pod(is, ps.path_id);
    read_vec(is, ps.a0); read_vec(is, ps.a1); read_vec(is, ps.a2);
    read_vec(is, ps.p0); read_vec(is, ps.p1);
    uint32_t tn = 0;
    read_pod(is, tn);
    ps.traces.resize(tn);
    for (uint32_t i = 0; i < tn; ++i) load_trace_step(is, ps.traces[i]);
}

void run_until_ckpt_or_end(Agent& ag, const World& w, Rng64& tr_rng, int start_ep, int n_train_eps,
                           int ckpt_ep, int ckpt_t, bool resume,
                           Agent::PathState* mid_p1, Agent::PathState* mid_p2, int resume_t,
                           std::string ckpt_save_path) {
    int e = start_ep;
    if (resume && mid_p1 && mid_p2) {
        int t = resume_t;
        while (mid_p1->stage < 4 || mid_p2->stage < 4) {
            if (mid_p1->stage < 4) ag.step_path_at_tick(*mid_p1, t, false);
            if (mid_p2->stage < 4) ag.step_path_at_tick(*mid_p2, t, false);
            t++;
        }
        e++;
    }
    for (; e < n_train_eps; ++e) {
        if (e == ckpt_ep) {
            EpisodeSpec ep1 = sample_episode(w, tr_rng, false, 4, 0, 0, 7);
            EpisodeSpec ep2 = sample_episode(w, tr_rng, false, 2, 1, 1, 5);
            ag.reset_stream_state();
            Agent::PathState p1, p2;
            p1.ep = ep1; p1.t_start = 0; p1.path_id = 1;
            p2.ep = ep2; p2.t_start = 3; p2.path_id = 2;
            int t = 0;
            while (p1.stage < 4 || p2.stage < 4) {
                if (p1.stage < 4) ag.step_path_at_tick(p1, t, false);
                if (p2.stage < 4) ag.step_path_at_tick(p2, t, false);
                t++;
                if (!ckpt_save_path.empty() && t == ckpt_t) {
                    if (ag.hub_packets.size() != 2) {
                        std::cerr << "Expected 2 concurrent in-flight packets at checkpoint, got "
                                  << ag.hub_packets.size() << "\n";
                        std::exit(2);
                    }
                    std::ofstream ofs(ckpt_save_path, std::ios::binary);
                    ag.save_ckpt(ofs);
                    write_pod(ofs, e);
                    write_pod(ofs, tr_rng.s);
                    write_pod(ofs, t);
                    save_ps(ofs, p1);
                    save_ps(ofs, p2);
                    return;
                }
            }
        } else if ((e % 2) == 0) {
            EpisodeSpec ep = sample_episode(w, tr_rng, false);
            ag.run_single_episode(ep, false);
        } else {
            EpisodeSpec ep1 = sample_episode(w, tr_rng, false, 4);
            EpisodeSpec ep2 = sample_episode(w, tr_rng, false, 2);
            ag.run_concurrent_episode(ep1, ep2, false);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_base = 227151;
    int n_seeds = 8;
    int n_train_eps = 4200;
    std::string out_json = "results/so17_t4_v2_diag.json";
    std::string ckpt_save_path, ckpt_load_path, ckpt_out_path;
    bool verify_ckpt = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--train-eps" && i + 1 < argc) n_train_eps = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--ckpt-save" && i + 1 < argc) ckpt_save_path = argv[++i];
        else if (a == "--ckpt-load" && i + 1 < argc) ckpt_load_path = argv[++i];
        else if (a == "--ckpt-out" && i + 1 < argc) ckpt_out_path = argv[++i];
        else if (a == "--no-ckpt-verify") verify_ckpt = false;
    }

    const int ckpt_ep = n_train_eps / 2 + 1; // Odd episode -> concurrent 2-path!
    const int ckpt_t = 6;                    // At t=6, BOTH Path 1 (dwell 4) and Path 2 (dwell 1) are inside Hub X!

    if (!ckpt_save_path.empty()) {
        World w(seed_base);
        Agent ag; ag.init(ARM_PACKET_CARRIED, seed_base);
        Rng64 tr_rng(seed_base ^ 0xA11CE00ULL);
        run_until_ckpt_or_end(ag, w, tr_rng, 0, n_train_eps, ckpt_ep, ckpt_t, false, nullptr, nullptr, 0, ckpt_save_path);
        return 0;
    }
    if (!ckpt_load_path.empty()) {
        std::ifstream ifs(ckpt_load_path, std::ios::binary);
        if (!ifs) return 3;
        World w(seed_base);
        Agent ag; ag.load_ckpt(ifs);
        int ep_idx = 0, resume_t = 0; Rng64 tr_rng;
        read_pod(ifs, ep_idx); read_pod(ifs, tr_rng.s); read_pod(ifs, resume_t);
        Agent::PathState p1, p2;
        load_ps(ifs, p1); load_ps(ifs, p2);
        run_until_ckpt_or_end(ag, w, tr_rng, ep_idx, n_train_eps, ckpt_ep, ckpt_t, true, &p1, &p2, resume_t, "");
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            ag.save_ckpt(ofs);
        }
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();

    double ckpt_max_abs_diff = -1.0;
    bool ckpt_exact_pass = false;
    if (verify_ckpt) {
        std::string bin_path = argv[0];
        std::string ck_file = "/tmp/so17_t4v2_mid.ckpt";
        std::string out_file = "/tmp/so17_t4v2_resumed.ckpt";
        int rc1 = std::system(("\"" + bin_path + "\" --seed-base " + std::to_string(seed_base) +
                               " --train-eps " + std::to_string(n_train_eps) + " --ckpt-save \"" + ck_file + "\"").c_str());
        int rc2 = std::system(("\"" + bin_path + "\" --seed-base " + std::to_string(seed_base) +
                               " --train-eps " + std::to_string(n_train_eps) + " --ckpt-load \"" + ck_file + "\" --ckpt-out \"" + out_file + "\"").c_str());
        World w(seed_base);
        Agent ag_cont; ag_cont.init(ARM_PACKET_CARRIED, seed_base);
        Rng64 tr_rng(seed_base ^ 0xA11CE00ULL);
        run_until_ckpt_or_end(ag_cont, w, tr_rng, 0, n_train_eps, ckpt_ep, ckpt_t, false, nullptr, nullptr, 0, "");
        Agent ag_res;
        if (rc1 == 0 && rc2 == 0) {
            std::ifstream ifs(out_file, std::ios::binary);
            if (ifs) {
                ag_res.load_ckpt(ifs);
                ckpt_max_abs_diff = ag_cont.max_abs_diff(ag_res);
                ckpt_exact_pass = (ckpt_max_abs_diff == 0.0);
            }
        }
        std::cout << "[CKPT] Concurrent 2-packet Hub X OS-process parity (ep=" << ckpt_ep << ", t=" << ckpt_t
                  << "): max_abs_diff=" << std::scientific << std::setprecision(2) << ckpt_max_abs_diff
                  << " (" << (ckpt_exact_pass ? "PASS" : "FAIL") << ")\n" << std::fixed;
    }

    std::vector<SeedArmResult> all_res(static_cast<size_t>(n_seeds) * N_ARMS);
    std::vector<std::thread> threads;
    int n_workers = std::min(12, n_seeds * N_ARMS);
    std::atomic<int> next_job{0};
    int total_jobs = n_seeds * N_ARMS;

    for (int w = 0; w < n_workers; ++w) {
        threads.emplace_back([&]() {
            while (true) {
                int j = next_job.fetch_add(1);
                if (j >= total_jobs) break;
                int s_idx = j / N_ARMS;
                int arm = j % N_ARMS;
                all_res[j] = run_seed_arm(seed_base + static_cast<uint64_t>(s_idx), arm, n_train_eps);
            }
        });
    }
    for (auto& th : threads) th.join();

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    auto mean_sd = [&](int arm, auto getter) {
        std::vector<double> vals;
        for (int s = 0; s < n_seeds; ++s) vals.push_back(getter(all_res[s * N_ARMS + arm]));
        double mu = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
        double v2 = 0.0;
        for (double x : vals) v2 += (x - mu) * (x - mu);
        return std::pair<double, double>{mu, std::sqrt(v2 / vals.size())};
    };

    std::cout << "\nSO-17 Track 4 v2 Fair Comparison (n=" << n_seeds << ", wall=" << std::setprecision(2) << wall_s << "s):\n";
    for (int a = 0; a < N_ARMS; ++a) {
        auto [sh, shs] = mean_sd(a, [](const SeedArmResult& r) { return r.single_heldout_acc; });
        auto [mh, mhs] = mean_sd(a, [](const SeedArmResult& r) { return r.multi_heldout_acc; });
        auto [m2, _m2] = mean_sd(a, [](const SeedArmResult& r) { return r.multi_p2_heldout_acc; });
        auto [cs, _cs] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_single_acc; });
        auto [cm, _cm] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_multi_acc; });
        auto [fb, _fb] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_flip_b; });
        auto [sf, _sf] = mean_sd(a, [](const SeedArmResult& r) { return r.sham_flip; });
        auto [sl, _sl] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_selectivity; });
        std::cout << "  " << std::left << std::setw(25) << arm_name(a)
                  << " SingleHO=" << std::setprecision(4) << sh << "+-" << shs
                  << " MultiP1HO=" << mh << "+-" << mhs
                  << " P2HO=" << m2
                  << " Consol(S/M)=" << cs << "/" << cm
                  << " TrSel=" << std::setprecision(2) << sl << "x\n"
                  << std::setprecision(4);
    }

    auto [pkt_s, _1] = mean_sd(ARM_PACKET_CARRIED, [](const SeedArmResult& r) { return r.single_heldout_acc; });
    auto [loc_s, _2] = mean_sd(ARM_NODE_LOCAL_MATCHED, [](const SeedArmResult& r) { return r.single_heldout_acc; });
    auto [pkt_m, _3] = mean_sd(ARM_PACKET_CARRIED, [](const SeedArmResult& r) { return r.multi_heldout_acc; });
    auto [loc_m, _4] = mean_sd(ARM_NODE_LOCAL_MATCHED, [](const SeedArmResult& r) { return r.multi_heldout_acc; });
    auto [shf_m, _5] = mean_sd(ARM_PACKET_SHUFFLED, [](const SeedArmResult& r) { return r.multi_heldout_acc; });
    auto [lag_m, _6] = mean_sd(ARM_FIXED_LAG_TAP_K10, [](const SeedArmResult& r) { return r.multi_heldout_acc; });
    auto [pkt_sel, _7] = mean_sd(ARM_PACKET_CARRIED, [](const SeedArmResult& r) { return r.transplant_selectivity; });

    bool pass_multi = (pkt_m - loc_m > 0.15) && (pkt_m - shf_m > 0.15) && (pkt_m - lag_m > 0.15);
    bool pass_transplant = (pkt_sel > 3.0);
    bool pass_overall = pass_multi && pass_transplant && (!verify_ckpt || ckpt_exact_pass);

    std::ofstream jout(out_json);
    jout << "{\n";
    jout << "  \"experiment\": \"SO17_T4_V2_ACTIVATION_CARRIED_MEMORY_DIAG\",\n";
    jout << "  \"seed_range\": [" << seed_base << ", " << (seed_base + n_seeds - 1) << "],\n";
    jout << "  \"n_seeds\": " << n_seeds << ",\n";
    jout << "  \"n_train_eps\": " << n_train_eps << ",\n";
    jout << "  \"wall_s\": " << std::fixed << std::setprecision(3) << wall_s << ",\n";
    if (verify_ckpt) {
        jout << "  \"ckpt_verify\": {\"seed\": " << seed_base << ", \"split_ep\": " << ckpt_ep
             << ", \"split_t\": " << ckpt_t << ", \"max_abs_diff\": " << std::scientific
             << std::setprecision(6) << ckpt_max_abs_diff << std::fixed
             << ", \"exact_pass\": " << (ckpt_exact_pass ? "true" : "false") << "},\n";
    }
    jout << "  \"falsifier\": {\"single_margin_vs_local\": " << std::setprecision(4) << (pkt_s - loc_s)
         << ", \"multi_margin_vs_local\": " << (pkt_m - loc_m)
         << ", \"multi_margin_vs_shuffled\": " << (pkt_m - shf_m)
         << ", \"multi_margin_vs_lag_k10\": " << (pkt_m - lag_m)
         << ", \"transplant_selectivity\": " << pkt_sel
         << ", \"pass_multi\": " << (pass_multi ? "true" : "false")
         << ", \"pass_transplant\": " << (pass_transplant ? "true" : "false")
         << ", \"overall_pass\": " << (pass_overall ? "true" : "false") << "},\n";
    jout << "  \"arms\": {\n";
    for (int a = 0; a < N_ARMS; ++a) {
        auto [ss, sss] = mean_sd(a, [](const SeedArmResult& r) { return r.single_seen_acc; });
        auto [sh, shs] = mean_sd(a, [](const SeedArmResult& r) { return r.single_heldout_acc; });
        auto [su, sus] = mean_sd(a, [](const SeedArmResult& r) { return r.single_heldout_origin; });
        auto [mh, mhs] = mean_sd(a, [](const SeedArmResult& r) { return r.multi_heldout_acc; });
        auto [mu, mus] = mean_sd(a, [](const SeedArmResult& r) { return r.multi_heldout_origin; });
        auto [m2, m2s] = mean_sd(a, [](const SeedArmResult& r) { return r.multi_p2_heldout_acc; });
        auto [cs, css] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_single_acc; });
        auto [cm, cms] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_multi_acc; });
        auto [fb, fbs] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_flip_b; });
        auto [sf, sfs] = mean_sd(a, [](const SeedArmResult& r) { return r.sham_flip; });
        auto [sl, sls] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_selectivity; });
        auto [tcm, tcms] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_cos_margin; });
        auto [scm, scms] = mean_sd(a, [](const SeedArmResult& r) { return r.sham_cos_margin; });
        jout << "    \"" << arm_name(a) << "\": {"
             << "\"single_seen_mean\": " << ss << ", \"single_seen_sd\": " << sss << ", "
             << "\"single_heldout_mean\": " << sh << ", \"single_heldout_sd\": " << shs << ", "
             << "\"single_origin_mean\": " << su << ", \"single_origin_sd\": " << sus << ", "
             << "\"multi_p1_heldout_mean\": " << mh << ", \"multi_p1_heldout_sd\": " << mhs << ", "
             << "\"multi_p1_origin_mean\": " << mu << ", \"multi_p1_origin_sd\": " << mus << ", "
             << "\"multi_p2_heldout_mean\": " << m2 << ", \"multi_p2_heldout_sd\": " << m2s << ", "
             << "\"consol_single_mean\": " << cs << ", \"consol_single_sd\": " << css << ", "
             << "\"consol_multi_mean\": " << cm << ", \"consol_multi_sd\": " << cms << ", "
             << "\"transplant_flip_b_mean\": " << fb << ", \"transplant_flip_b_sd\": " << fbs << ", "
             << "\"sham_flip_mean\": " << sf << ", \"sham_flip_sd\": " << sfs << ", "
             << "\"transplant_selectivity_mean\": " << sl << ", \"transplant_selectivity_sd\": " << sls << ", "
             << "\"transplant_cos_margin_mean\": " << tcm << ", \"transplant_cos_margin_sd\": " << tcms << ", "
             << "\"sham_cos_margin_mean\": " << scm << ", \"sham_cos_margin_sd\": " << scms
             << "}" << (a + 1 < N_ARMS ? "," : "") << "\n";
    }
    jout << "  },\n";
    jout << "  \"per_seed\": [\n";
    for (size_t i = 0; i < all_res.size(); ++i) {
        const auto& r = all_res[i];
        jout << "    {\"seed\": " << r.seed << ", \"arm\": \"" << arm_name(r.arm) << "\", "
             << "\"single_seen_acc\": " << r.single_seen_acc << ", "
             << "\"single_heldout_acc\": " << r.single_heldout_acc << ", "
             << "\"multi_p1_heldout_acc\": " << r.multi_heldout_acc << ", "
             << "\"multi_p2_heldout_acc\": " << r.multi_p2_heldout_acc << ", "
             << "\"consol_single_acc\": " << r.consol_single_acc << ", "
             << "\"consol_multi_acc\": " << r.consol_multi_acc << ", "
             << "\"transplant_flip_b\": " << r.transplant_flip_b << ", "
             << "\"sham_flip\": " << r.sham_flip << ", "
             << "\"transplant_selectivity\": " << r.transplant_selectivity << "}"
             << (i + 1 < all_res.size() ? "," : "") << "\n";
    }
    jout << "  ]\n";
    jout << "}\n";
    return 0;
}
