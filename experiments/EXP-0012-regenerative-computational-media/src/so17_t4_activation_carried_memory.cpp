// SO-17 Track 4: Activation-Carried Predictive History vs Node-Local Traces (Discovery Probe)
// Seeds: 227101..227108 (n=8 discovery seeds; ZERO 126xxx/127xxx sealed seeds).
// Build: clang++ -O3 -std=c++20 -pthread src/so17_t4_activation_carried_memory.cpp -o /tmp/so17_t4
//
// Five strictly matched arms:
//   0: PACKET_CARRIED           (D_node=64, D_pkt=32 -> 96D state/region; p_out = F(p_in, h_local, dt, mod, edge))
//   1: NODE_LOCAL_MATCHED       (D_node=96 -> 96D state/region: 64D fast + 16D med + 16D slow gated EMAs; a_out only)
//   2: PACKET_SHUFFLED_HISTORY  (Same as 0, swaps p_in across recent episode packets at hub X)
//   3: PACKET_DT_ONLY           (Same as 0, zeroes p_in trajectory at hub X and carries only elapsed dt)
//   4: FIXED_LAG_TAP            (D_node=64 + E005-style K=4 fixed-lag tapped delay line on a_out)
//
// Strictly zero path-IDs, zero oracle phase flags, and zero target leakage to agents.
// Includes causal p_in transplant at Hub X (identical h_X) vs L2-matched orthogonal sham,
// post-interference silent consolidation, and bit-exact OS-process --ckpt-save / --ckpt-load parity.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
constexpr int D_NODE_LOC = 96;  // 64 fast + 16 med + 16 slow = 96 (exact match to 64 + 32)
constexpr int LAG_K = 4;
constexpr int H_READOUT = 96;
constexpr int ENDO_CAP = 32;

constexpr int N_ORIGINS = 4;
constexpr int N_MODES = 2;
constexpr int N_DT_BINS = 2; // 0: dt in [1..4], 1: dt in [5..8]
constexpr int N_COMBOS = N_ORIGINS * N_MODES * N_DT_BINS; // 16

enum ArmId {
    ARM_PACKET_CARRIED = 0,
    ARM_NODE_LOCAL_MATCHED = 1,
    ARM_PACKET_SHUFFLED = 2,
    ARM_PACKET_DT_ONLY = 3,
    ARM_FIXED_LAG_TAP = 4,
    N_ARMS = 5
};

const char* arm_name(int a) {
    switch (a) {
        case ARM_PACKET_CARRIED: return "PACKET_CARRIED";
        case ARM_NODE_LOCAL_MATCHED: return "NODE_LOCAL_MATCHED";
        case ARM_PACKET_SHUFFLED: return "PACKET_SHUFFLED_HISTORY";
        case ARM_PACKET_DT_ONLY: return "PACKET_DT_ONLY";
        case ARM_FIXED_LAG_TAP: return "FIXED_LAG_TAP";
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
    std::vector<std::vector<double>> P_ov;    // [4][D_IN] overlapping secondary path at X

    // Compositional Grounded Targets [16][D_OUT]
    std::vector<std::vector<double>> Y_u;     // [4][D_OUT]
    std::vector<std::vector<double>> Y_m;     // [2][D_OUT]
    std::vector<std::vector<double>> Y_dt;    // [2][D_OUT]
    std::vector<std::vector<double>> Y_ix;    // [4][D_OUT] interaction ((u^m), dt_bin)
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
        auto bank_in = make_orth_bank(18, D_IN);
        P_u.assign(bank_in.begin(), bank_in.begin() + 4);
        P_m.assign(bank_in.begin() + 4, bank_in.begin() + 6);
        P_hub = bank_in[6];
        P_post = bank_in[7];
        P_dist.assign(bank_in.begin() + 8, bank_in.begin() + 14);
        P_ov.assign(bank_in.begin() + 14, bank_in.begin() + 18);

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
    int ov_tick = -1;
    int ov_id = 0;
    std::vector<std::vector<double>> x_hub_seq; // [dt][D_IN]
    std::vector<double> x0, x1, x3;
    std::vector<double> x_ov;                   // [D_IN] overlapping secondary path at X
    std::vector<double> y_true;                 // [D_OUT]
};

EpisodeSpec sample_episode(const World& w, Rng64& rng, bool want_heldout, int fixed_u = -1, int fixed_m = -1, int fixed_dt = -1) {
    EpisodeSpec ep;
    while (true) {
        ep.u = (fixed_u >= 0) ? fixed_u : rng.randint(0, N_ORIGINS - 1);
        ep.m = (fixed_m >= 0) ? fixed_m : rng.randint(0, N_MODES - 1);
        ep.dt = (fixed_dt > 0) ? fixed_dt : rng.randint(1, 8);
        ep.dt_bin = (ep.dt <= 4) ? 0 : 1;
        if (fixed_u >= 0 && fixed_m >= 0 && fixed_dt > 0) break;
        if (World::is_heldout(ep.u, ep.m, ep.dt_bin) == want_heldout) break;
    }
    ep.x0 = w.noisy_vec(w.P_u[ep.u], rng, 0.03);
    ep.x1 = w.noisy_vec(w.P_m[ep.m], rng, 0.03);
    ep.x3 = w.noisy_vec(w.P_post, rng, 0.03);
    ep.ov_id = rng.randint(0, 3);
    ep.ov_tick = (ep.dt >= 2) ? rng.randint(1, ep.dt - 1) : -1;
    ep.x_ov = w.noisy_vec(w.P_ov[ep.ov_id], rng, 0.03);

    ep.x_hub_seq.resize(ep.dt);
    for (int k = 0; k < ep.dt; ++k) {
        int dist_id = rng.randint(0, 5);
        double dist_amp = (rng.uniform01() < 0.50) ? 0.95 : 0.35;
        std::vector<double> base(D_IN, 0.0);
        for (int d = 0; d < D_IN; ++d) {
            base[d] = 0.85 * w.P_hub[d] + dist_amp * w.P_dist[dist_id][d];
            if (k == ep.ov_tick) base[d] += 0.90 * ep.x_ov[d];
        }
        ep.x_hub_seq[k] = w.noisy_vec(base, rng, 0.03);
    }
    ep.y_true = w.Y_combo[World::combo_id(ep.u, ep.m, ep.dt_bin)];
    return ep;
}

// ============================================================================
// Binary Serialization Helpers for Bit-Exact OS-Process Checkpoint Parity
// ============================================================================
template <typename T>
void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
void read_pod(std::istream& is, T& v) {
    is.read(reinterpret_cast<char*>(&v), sizeof(T));
}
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
    write_pod(os, m.rows);
    write_pod(os, m.cols);
    write_vec(os, m.w);
}
void read_mat(std::istream& is, Mat& m) {
    read_pod(is, m.rows);
    read_pod(is, m.cols);
    read_vec(is, m.w);
}

// ============================================================================
// Agent Substrate (All 5 Arms Unified With Strict State & Update Parity)
// ============================================================================
struct InFlightPacket {
    bool active = false;
    std::vector<double> a_pkt;  // [D_ACT]
    std::vector<double> p_pkt;  // [D_PKT]
    int dt_pkt = 0;
    double mod_acc = 0.0;
};

struct Agent {
    int arm = 0;
    uint64_t seed = 227101;
    int d_node = D_NODE_PKT;
    Rng64 rng;

    // Region local states [N_REG]
    std::vector<std::vector<double>> h;      // [N_REG][d_node]
    std::vector<std::vector<double>> h_prev; // [N_REG][d_node]
    std::vector<double> mod_ema;             // [N_REG]

    // Fixed edge contexts E_edge[0..3][D_EDGE]
    std::vector<std::vector<double>> E_edge;

    // Regional sensory & message projections
    std::vector<Mat> W_in;     // [N_REG]: D_IN -> d_node
    std::vector<Mat> W_msg;    // [N_REG]: D_ACT -> d_node
    std::vector<Mat> W_rec;    // [N_REG]: d_node -> d_node
    std::vector<Mat> W_out;    // [N_REG]: d_node -> D_ACT
    std::vector<Mat> W_xpred;  // [N_REG]: d_node -> D_IN (local prediction error -> salience)

    // Node-local matched gating for slow compartment (dims [64..95] = 32D slow matching 32D packet!)
    Mat W_loc_g;               // [32 x (D_NODE_LOC + D_ACT + 1)]
    std::vector<double> b_loc_g;

    // Activation-Carried Packet Operator F(p_in, h_local, dt, mod, edge_ctx)
    Mat W_pp;                  // [D_PKT x D_PKT] orthogonal trajectory propagator
    std::vector<Mat> W_ph;     // [N_REG]: [D_PKT x D_NODE_PKT] region-local write coupling
    Mat W_pe;                  // [D_PKT x D_EDGE]
    Mat W_pt;                  // [D_PKT x D_DT]
    Mat W_pg;                  // [D_PKT x (D_PKT + D_NODE_PKT + D_EDGE + D_DT + 1)] learned carry/write gate
    std::vector<double> b_pg;  // [D_PKT]

    // Fixed-lag tap buffer for ARM_FIXED_LAG_TAP
    std::vector<std::vector<double>> lag_buf; // [LAG_K][D_ACT]
    Mat W_tap;                                // [H_READOUT x (D_NODE_PKT + LAG_K * D_ACT)]

    // In-flight packet state (serialized in OS-process checkpoint!)
    InFlightPacket pkt_reg;
    std::vector<std::vector<double>> pkt_shuffle_ring;
    int shuffle_ptr = 0;

    // Predictor Head at R4(Y): linear skip + 2-layer MLP [H_READOUT -> H_READOUT(tanh) -> D_OUT]
    Mat W_ylin, W_y1, W_y2;
    std::vector<double> b_y1, b_y2;

    // Endogenous unlabeled replay buffer (stores [z_R3, y_pred_self] without oracle labels!)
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
        rng = Rng64(seed_ ^ (0x50170400ULL + static_cast<uint64_t>(arm_) * 131ULL));

        h.assign(N_REG, std::vector<double>(d_node, 0.0));
        h_prev.assign(N_REG, std::vector<double>(d_node, 0.0));
        mod_ema.assign(N_REG, 0.5);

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
            W_in[r] = Mat(d_node, D_IN);
            W_in[r].init_ortho(rng, 0.85);
            W_msg[r] = Mat(d_node, D_ACT);
            W_msg[r].init_ortho(rng, 0.85);
            W_rec[r] = Mat(d_node, d_node);
            W_rec[r].init_normal(rng, 0.05 / std::sqrt(static_cast<double>(d_node)));
            W_out[r] = Mat(D_ACT, d_node);
            W_out[r].init_ortho(rng, 0.90);
            W_xpred[r] = Mat(D_IN, d_node);
            W_xpred[r].init_normal(rng, 0.08);
        }

        W_loc_g = Mat(32, D_NODE_LOC + D_ACT + 1);
        W_loc_g.init_normal(rng, 0.08);
        b_loc_g.assign(32, -2.4);

        W_pp = Mat(D_PKT, D_PKT);
        W_pp.init_small_rot(rng, 0.08);
        W_ph.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            W_ph[r] = Mat(D_PKT, D_NODE_PKT);
            W_ph[r].init_ortho(rng, 0.70); // Identical initialization across ALL regions R0..R4!
        }
        W_pe = Mat(D_PKT, D_EDGE);
        W_pe.init_ortho(rng, 0.45);
        W_pt = Mat(D_PKT, D_DT);
        W_pt.init_ortho(rng, 0.45);
        W_pg = Mat(D_PKT, D_PKT + D_NODE_PKT + D_EDGE + D_DT + 1);
        W_pg.init_normal(rng, 0.08);
        b_pg.assign(D_PKT, -2.4); // Identical base bias to b_loc_g; learned purely via W_pg + empty_boost + mod

        lag_buf.assign(LAG_K, std::vector<double>(D_ACT, 0.0));
        W_tap = Mat(H_READOUT, D_NODE_PKT + LAG_K * D_ACT);
        W_tap.init_normal(rng, 1.0 / std::sqrt(static_cast<double>(D_NODE_PKT + LAG_K * D_ACT)));

        pkt_reg.active = false;
        pkt_reg.a_pkt.assign(D_ACT, 0.0);
        pkt_reg.p_pkt.assign(D_PKT, 0.0);
        pkt_reg.dt_pkt = 0;
        pkt_reg.mod_acc = 0.0;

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

    struct LocalStepTrace {
        int r = 0;
        std::vector<double> h_prev_r;
        std::vector<double> a_in_r;
        double mod = 0.0;
        std::vector<double> slow_pre;
        std::vector<double> slow_g;
        std::vector<double> slow_g_in;
    };

    double update_region_local(int r, const std::vector<double>& x_in, const std::vector<double>& a_in,
                               double alpha_fast, bool freeze_plast, LocalStepTrace* ltr = nullptr) {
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
        if (!freeze_plast) {
            mod_ema[r] = 0.96 * mod_ema[r] + 0.04 * err;
        }

        if (arm == ARM_NODE_LOCAL_MATCHED) {
            std::vector<double> pre(D_NODE_LOC, 0.0);
            W_in[r].mv_add(x_in.data(), pre.data(), 1.0);
            W_msg[r].mv_add(a_in.data(), pre.data(), 1.0);
            W_rec[r].mv_add(h_prev[r].data(), pre.data(), 0.25);
            for (int i = 0; i < 64; ++i) {
                h[r][i] = (1.0 - alpha_fast) * h_prev[r][i] + alpha_fast * std::tanh(pre[i]);
            }
            // Learned local gate for 32D slow compartment [64..95] (exact 1:1 match to 32D packet!)
            double a_nrm = norm2_v(a_in.data(), D_ACT);
            std::vector<double> g_in(D_NODE_LOC + D_ACT + 1, 0.0);
            for (int i = 0; i < D_NODE_LOC; ++i) g_in[i] = h_prev[r][i];
            for (int i = 0; i < D_ACT; ++i) g_in[D_NODE_LOC + i] = a_in[i];
            g_in[D_NODE_LOC + D_ACT] = mod;
            std::vector<double> g_logit = b_loc_g;
            W_loc_g.mv_add(g_in.data(), g_logit.data(), 1.0);

            std::vector<double> slow_pre(32), slow_g(32);
            for (int i = 0; i < 32; ++i) {
                double g = sigmoid(g_logit[i] + 2.2 * std::min(1.0, a_nrm) + 0.6 * (mod - 0.5));
                double cand_s = std::tanh(pre[64 + i]);
                h[r][64 + i] = (1.0 - g) * h_prev[r][64 + i] + g * cand_s;
                slow_pre[i] = cand_s;
                slow_g[i] = g;
            }
            if (ltr) {
                ltr->r = r;
                ltr->h_prev_r = h_prev[r];
                ltr->a_in_r = a_in;
                ltr->mod = mod;
                ltr->slow_pre = std::move(slow_pre);
                ltr->slow_g = std::move(slow_g);
                ltr->slow_g_in = std::move(g_in);
            }
        } else {
            std::vector<double> pre(D_NODE_PKT, 0.0);
            W_in[r].mv_add(x_in.data(), pre.data(), 1.0);
            W_msg[r].mv_add(a_in.data(), pre.data(), 1.0);
            W_rec[r].mv_add(h_prev[r].data(), pre.data(), 0.25);
            for (int i = 0; i < D_NODE_PKT; ++i) {
                h[r][i] = (1.0 - alpha_fast) * h_prev[r][i] + alpha_fast * std::tanh(pre[i]);
            }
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

    // Packet trajectory operator: p_out = F(p_in, h_local, dt, mod, edge_ctx)
    struct PacketTrace {
        int r = 0;
        std::vector<double> p_in;
        std::vector<double> h_loc;
        std::vector<double> phi_dt;
        std::vector<double> edge_ctx;
        double mod = 0.0;
        std::vector<double> cand_pre;
        std::vector<double> cand;
        std::vector<double> p_rot;
        std::vector<double> gate;
        std::vector<double> p_out;
    };

    std::vector<double> apply_F(int r, const std::vector<double>& p_in, const std::vector<double>& h_loc,
                                const std::vector<double>& a_in, int dt, double mod,
                                const std::vector<double>& edge_ctx, PacketTrace* tr = nullptr) const {
        std::vector<double> phi = encode_dt(dt);
        std::vector<double> p_rot(D_PKT, 0.0);
        W_pp.mv_add(p_in.data(), p_rot.data(), 1.0);

        std::vector<double> cand_pre(D_PKT, 0.0);
        W_ph[r].mv_add(h_loc.data(), cand_pre.data(), 1.0);
        W_pe.mv_add(edge_ctx.data(), cand_pre.data(), 1.0);
        W_pt.mv_add(phi.data(), cand_pre.data(), 1.0);
        std::vector<double> cand(D_PKT, 0.0);
        for (int i = 0; i < D_PKT; ++i) cand[i] = std::tanh(cand_pre[i]);

        // Purely local novelty / empty-packet / incoming-msg write drive (identical to NODE_LOCAL_MATCHED a_nrm term!)
        double pin2 = dot_v(p_in.data(), p_in.data(), D_PKT);
        double empty_boost = 5.5 * std::exp(-2.0 * pin2);
        double a_nrm = norm2_v(a_in.data(), D_ACT);

        std::vector<double> g_in(D_PKT + D_NODE_PKT + D_EDGE + D_DT + 1, 0.0);
        for (int i = 0; i < D_PKT; ++i) g_in[i] = p_in[i];
        for (int i = 0; i < D_NODE_PKT; ++i) g_in[D_PKT + i] = h_loc[i];
        for (int i = 0; i < D_EDGE; ++i) g_in[D_PKT + D_NODE_PKT + i] = edge_ctx[i];
        for (int i = 0; i < D_DT; ++i) g_in[D_PKT + D_NODE_PKT + D_EDGE + i] = phi[i];
        g_in[D_PKT + D_NODE_PKT + D_EDGE + D_DT] = mod;

        std::vector<double> g_logit = b_pg;
        W_pg.mv_add(g_in.data(), g_logit.data(), 1.0);
        std::vector<double> gate(D_PKT, 0.0);
        std::vector<double> p_out(D_PKT, 0.0);
        for (int i = 0; i < D_PKT; ++i) {
            gate[i] = sigmoid(g_logit[i] + empty_boost + 2.2 * std::min(1.0, a_nrm) + 0.6 * (mod - 0.5));
            p_out[i] = (1.0 - gate[i]) * p_rot[i] + gate[i] * cand[i];
        }
        std::vector<double> t_proj(D_PKT, 0.0);
        W_pt.mv_add(phi.data(), t_proj.data(), 0.06);
        for (int i = 0; i < D_PKT; ++i) p_out[i] += t_proj[i];
        norm_cap(p_out, 5.0);

        if (tr) {
            tr->r = r;
            tr->p_in = p_in;
            tr->h_loc = h_loc;
            tr->phi_dt = phi;
            tr->edge_ctx = edge_ctx;
            tr->mod = mod;
            tr->cand_pre = cand_pre;
            tr->cand = cand;
            tr->p_rot = p_rot;
            tr->gate = gate;
            tr->p_out = p_out;
        }
        return p_out;
    }

    void reset_episode_activity() {
        for (int r = 0; r < N_REG; ++r) {
            std::fill(h[r].begin(), h[r].end(), 0.0);
            std::fill(h_prev[r].begin(), h_prev[r].end(), 0.0);
        }
        for (auto& v : lag_buf) std::fill(v.begin(), v.end(), 0.0);
        pkt_reg.active = false;
        std::fill(pkt_reg.a_pkt.begin(), pkt_reg.a_pkt.end(), 0.0);
        std::fill(pkt_reg.p_pkt.begin(), pkt_reg.p_pkt.end(), 0.0);
        pkt_reg.dt_pkt = 0;
        pkt_reg.mod_acc = 0.0;
    }

    struct EpRuntime {
        int stage = 0;
        int dwell_k = 0;
        std::vector<double> a0, a1, a2, p0, p1;
        std::vector<PacketTrace> traces;
        std::vector<LocalStepTrace> loc_traces;
        std::vector<double> z_r3, h_y, y_pred;
    };

    void step_episode_tick(const EpisodeSpec& ep, EpRuntime& rt, bool freeze_plast,
                           const std::vector<double>* transplant_p = nullptr) {
        std::vector<double> zero_act(D_ACT, 0.0);

        if (rt.stage == 0) {
            reset_episode_activity();
            LocalStepTrace ltr;
            double m0 = update_region_local(0, ep.x0, zero_act, 0.85, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &ltr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) rt.loc_traces.push_back(std::move(ltr));
            rt.a0 = emit_act(0);
            if (arm == ARM_FIXED_LAG_TAP) {
                std::rotate(lag_buf.rbegin(), lag_buf.rbegin() + 1, lag_buf.rend());
                lag_buf[0] = rt.a0;
            }
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP) {
                PacketTrace tr;
                std::vector<double> p_zero(D_PKT, 0.0);
                rt.p0 = apply_F(0, p_zero, h[0], zero_act, 0, m0, E_edge[0], &tr);
                rt.traces.push_back(std::move(tr));
            }
            rt.stage = 1;
        } else if (rt.stage == 1) {
            LocalStepTrace ltr;
            double m1 = update_region_local(1, ep.x1, rt.a0, 0.85, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &ltr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) rt.loc_traces.push_back(std::move(ltr));
            rt.a1 = emit_act(1);
            if (arm == ARM_FIXED_LAG_TAP) {
                std::rotate(lag_buf.rbegin(), lag_buf.rbegin() + 1, lag_buf.rend());
                lag_buf[0] = rt.a1;
            }
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP) {
                PacketTrace tr;
                rt.p1 = apply_F(1, rt.p0, h[1], rt.a0, 1, m1, E_edge[1], &tr);
                rt.traces.push_back(std::move(tr));

                pkt_reg.active = true;
                pkt_reg.a_pkt = rt.a1;
                pkt_reg.dt_pkt = 0;

                if (transplant_p) {
                    pkt_reg.p_pkt = *transplant_p;
                } else if (arm == ARM_PACKET_DT_ONLY) {
                    pkt_reg.p_pkt.assign(D_PKT, 0.0);
                } else if (arm == ARM_PACKET_SHUFFLED) {
                    if (!pkt_shuffle_ring.empty()) {
                        int pick = rng.randint(0, static_cast<int>(pkt_shuffle_ring.size()) - 1);
                        pkt_reg.p_pkt = pkt_shuffle_ring[pick];
                    } else {
                        pkt_reg.p_pkt = rt.p1;
                    }
                    if (!freeze_plast) {
                        if (static_cast<int>(pkt_shuffle_ring.size()) < 32) {
                            pkt_shuffle_ring.push_back(rt.p1);
                        } else {
                            pkt_shuffle_ring[shuffle_ptr % 32] = rt.p1;
                            shuffle_ptr++;
                        }
                    }
                } else {
                    pkt_reg.p_pkt = rt.p1;
                }
            }
            rt.dwell_k = 0;
            rt.stage = 2;
        } else if (rt.stage == 2) {
            const auto& msg_in = (rt.dwell_k == 0) ? rt.a1 : zero_act;
            LocalStepTrace ltr;
            double m2 = update_region_local(2, ep.x_hub_seq[rt.dwell_k], msg_in, 0.72, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &ltr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) rt.loc_traces.push_back(std::move(ltr));
            if (arm == ARM_FIXED_LAG_TAP) {
                std::rotate(lag_buf.rbegin(), lag_buf.rbegin() + 1, lag_buf.rend());
                lag_buf[0] = emit_act(2);
            }
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP) {
                pkt_reg.dt_pkt += 1;
                PacketTrace tr;
                // Crossing edge E_edge[2] ONLY on arrival tick (dwell_k == 0); zero edge during local hub dwell!
                const std::vector<double> zero_edge(D_EDGE, 0.0);
                const auto& edge_in = (rt.dwell_k == 0) ? E_edge[2] : zero_edge;
                // During Hub dwell (k>=1), no external edge arrival; k==0 receives a_1 via edge R1->R2
                pkt_reg.p_pkt = apply_F(2, pkt_reg.p_pkt, h[2], msg_in, pkt_reg.dt_pkt, m2, edge_in, &tr);
                rt.traces.push_back(std::move(tr));
            }
            rt.dwell_k++;
            if (rt.dwell_k >= ep.dt) {
                rt.a2 = emit_act(2);
                rt.stage = 3;
            }
        } else if (rt.stage == 3) {
            LocalStepTrace ltr;
            double m3 = update_region_local(3, ep.x3, rt.a2, 0.80, freeze_plast,
                                            (arm == ARM_NODE_LOCAL_MATCHED) ? &ltr : nullptr);
            if (arm == ARM_NODE_LOCAL_MATCHED) rt.loc_traces.push_back(std::move(ltr));

            std::vector<double> p3(D_PKT, 0.0);
            if (arm != ARM_NODE_LOCAL_MATCHED && arm != ARM_FIXED_LAG_TAP) {
                PacketTrace tr;
                p3 = apply_F(3, pkt_reg.p_pkt, h[3], rt.a2, pkt_reg.dt_pkt, m3, E_edge[3], &tr);
                rt.traces.push_back(std::move(tr));
                pkt_reg.active = false;
            }

            rt.z_r3.assign(H_READOUT, 0.0);
            if (arm == ARM_NODE_LOCAL_MATCHED) {
                rt.z_r3 = h[3];
            } else if (arm == ARM_FIXED_LAG_TAP) {
                std::vector<double> tap_in(D_NODE_PKT + LAG_K * D_ACT, 0.0);
                for (int i = 0; i < D_NODE_PKT; ++i) tap_in[i] = h[3][i];
                for (int k = 0; k < LAG_K; ++k) {
                    for (int j = 0; j < D_ACT; ++j) tap_in[D_NODE_PKT + k * D_ACT + j] = lag_buf[k][j];
                }
                W_tap.mv_add(tap_in.data(), rt.z_r3.data(), 1.0);
                for (double& v : rt.z_r3) v = std::tanh(v);
            } else {
                for (int i = 0; i < D_NODE_PKT; ++i) rt.z_r3[i] = h[3][i];
                for (int i = 0; i < D_PKT; ++i) rt.z_r3[D_NODE_PKT + i] = p3[i];
            }

            std::vector<double> h_y_pre = b_y1;
            W_y1.mv_add(rt.z_r3.data(), h_y_pre.data(), 1.0);
            rt.h_y.resize(H_READOUT);
            for (int i = 0; i < H_READOUT; ++i) rt.h_y[i] = std::tanh(h_y_pre[i]);
            rt.y_pred = b_y2;
            W_ylin.mv_add(rt.z_r3.data(), rt.y_pred.data(), 1.0);
            W_y2.mv_add(rt.h_y.data(), rt.y_pred.data(), 1.0);

            if (!freeze_plast) {
                learn_from_outcome(rt, ep.y_true, 0.025, 3e-4);
                if (static_cast<int>(endo_z.size()) < ENDO_CAP) {
                    endo_z.push_back(rt.z_r3);
                    endo_y.push_back(rt.y_pred);
                } else {
                    endo_z[endo_ptr % ENDO_CAP] = rt.z_r3;
                    endo_y[endo_ptr % ENDO_CAP] = rt.y_pred;
                    endo_ptr++;
                }
                ep_done++;
            }
            rt.stage = 4;
        }
    }

    void learn_from_outcome(const EpRuntime& rt, const std::vector<double>& target, double lr,
                            double wd = 1e-4, bool adapt_carrier = true) {
        std::vector<double> d_y(D_OUT, 0.0);
        double loss = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            double err = rt.y_pred[i] - target[i];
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
                row_l[j] = (1.0 - lr * wd) * row_l[j] - lr * d_y[i] * rt.z_r3[j];
                row[j] = (1.0 - lr * (wd * 20.0)) * row[j] - lr * d_y[i] * rt.h_y[j];
            }
        }

        std::vector<double> d_hy_pre(H_READOUT, 0.0);
        for (int i = 0; i < H_READOUT; ++i) {
            d_hy_pre[i] = d_hy[i] * (1.0 - rt.h_y[i] * rt.h_y[i]);
        }
        std::vector<double> d_zr3(H_READOUT, 0.0);
        W_ylin.tmv_add(d_y.data(), d_zr3.data(), 1.0);
        W_y1.tmv_add(d_hy_pre.data(), d_zr3.data(), 1.0);

        for (int i = 0; i < H_READOUT; ++i) {
            b_y1[i] -= lr * d_hy_pre[i];
            double* row = &W_y1.w[static_cast<size_t>(i) * H_READOUT];
            for (int j = 0; j < H_READOUT; ++j) {
                row[j] = (1.0 - lr * (wd * 20.0)) * row[j] - lr * d_hy_pre[i] * rt.z_r3[j];
            }
        }

        // Jointly adapt F (packet carrier) in PACKET_CARRIED, matched gating in NODE_LOCAL_MATCHED, or W_tap in LAG_TAP
        if (adapt_carrier && arm == ARM_PACKET_CARRIED && !rt.traces.empty()) {
            std::vector<double> d_p(D_PKT, 0.0);
            for (int i = 0; i < D_PKT; ++i) d_p[i] = d_zr3[D_NODE_PKT + i];
            double lr_f = lr * 1.20;
            for (int t = static_cast<int>(rt.traces.size()) - 1; t >= 0; --t) {
                const auto& tr = rt.traces[t];
                std::vector<double> d_p_next(D_PKT, 0.0);
                std::vector<double> d_cand_pre(D_PKT, 0.0);
                std::vector<double> d_g_pre(D_PKT, 0.0);
                std::vector<double> d_prot(D_PKT, 0.0);
                for (int i = 0; i < D_PKT; ++i) {
                    double g = tr.gate[i];
                    d_prot[i] = d_p[i] * (1.0 - g);
                    d_cand_pre[i] = d_p[i] * g * (1.0 - tr.cand[i] * tr.cand[i]);
                    d_g_pre[i] = d_p[i] * (tr.cand[i] - tr.p_rot[i]) * g * (1.0 - g);
                }
                W_pp.tmv_add(d_prot.data(), d_p_next.data(), 1.0);

                for (int i = 0; i < D_PKT; ++i) {
                    double dc = d_cand_pre[i];
                    double* r_ph = &W_ph[tr.r].w[static_cast<size_t>(i) * D_NODE_PKT];
                    for (int j = 0; j < D_NODE_PKT; ++j) r_ph[j] -= lr_f * dc * tr.h_loc[j];
                    double* r_pe = &W_pe.w[static_cast<size_t>(i) * D_EDGE];
                    for (int j = 0; j < D_EDGE; ++j) r_pe[j] -= lr_f * dc * tr.edge_ctx[j];
                    double* r_pt = &W_pt.w[static_cast<size_t>(i) * D_DT];
                    for (int j = 0; j < D_DT; ++j) r_pt[j] -= lr_f * (dc + 0.06 * d_p[i]) * tr.phi_dt[j];

                    double dg = d_g_pre[i];
                    b_pg[i] -= lr_f * dg;
                    double* r_pg = &W_pg.w[static_cast<size_t>(i) * (D_PKT + D_NODE_PKT + D_EDGE + D_DT + 1)];
                    for (int j = 0; j < D_PKT; ++j) r_pg[j] -= lr_f * dg * tr.p_in[j];
                    for (int j = 0; j < D_NODE_PKT; ++j) r_pg[D_PKT + j] -= lr_f * dg * tr.h_loc[j];
                    for (int j = 0; j < D_EDGE; ++j) r_pg[D_PKT + D_NODE_PKT + j] -= lr_f * dg * tr.edge_ctx[j];
                    for (int j = 0; j < D_DT; ++j) r_pg[D_PKT + D_NODE_PKT + D_EDGE + j] -= lr_f * dg * tr.phi_dt[j];
                    r_pg[D_PKT + D_NODE_PKT + D_EDGE + D_DT] -= lr_f * dg * tr.mod;
                }
                d_p.swap(d_p_next);
                norm_cap(d_p, 2.0);
            }
        } else if (adapt_carrier && arm == ARM_NODE_LOCAL_MATCHED && !rt.loc_traces.empty()) {
            // Matched local slow-gate (32D) + R2->R3 bottleneck projection adaptation
            double lr_l = lr * 1.20;
            std::vector<double> d_h(D_NODE_LOC, 0.0);
            for (int i = 0; i < D_NODE_LOC; ++i) d_h[i] = d_zr3[i];
            for (int t = static_cast<int>(rt.loc_traces.size()) - 1; t >= 0; --t) {
                const auto& ltr = rt.loc_traces[t];
                for (int i = 0; i < 32; ++i) {
                    double g = ltr.slow_g[i];
                    double dg = d_h[64 + i] * (ltr.slow_pre[i] - ltr.h_prev_r[64 + i]) * g * (1.0 - g);
                    b_loc_g[i] -= lr_l * dg;
                    double* r_lg = &W_loc_g.w[static_cast<size_t>(i) * (D_NODE_LOC + D_ACT + 1)];
                    for (int j = 0; j < D_NODE_LOC + D_ACT + 1; ++j) r_lg[j] -= lr_l * dg * ltr.slow_g_in[j];
                    d_h[64 + i] *= (1.0 - g);
                }
                if (ltr.r == 3 && !ltr.a_in_r.empty()) {
                    // Adapt W_msg[3]
                    for (int i = 0; i < D_NODE_LOC; ++i) {
                        double* r_m = &W_msg[3].w[static_cast<size_t>(i) * D_ACT];
                        for (int j = 0; j < D_ACT; ++j) r_m[j] -= lr_l * d_h[i] * ltr.a_in_r[j];
                    }
                    std::vector<double> d_a2(D_ACT, 0.0);
                    W_msg[3].tmv_add(d_h.data(), d_a2.data(), 1.0);
                    for (int i = 0; i < D_ACT; ++i) d_a2[i] *= (1.0 - ltr.a_in_r[i] * ltr.a_in_r[i]);
                    // Adapt W_out[2]
                    for (int i = 0; i < D_ACT; ++i) {
                        double* r_o = &W_out[2].w[static_cast<size_t>(i) * D_NODE_LOC];
                        for (int j = 0; j < D_NODE_LOC; ++j) r_o[j] -= lr_l * d_a2[i] * h[2][j];
                    }
                    std::vector<double> d_h2(D_NODE_LOC, 0.0);
                    W_out[2].tmv_add(d_a2.data(), d_h2.data(), 1.0);
                    d_h.swap(d_h2);
                }
            }
        } else if (adapt_carrier && arm == ARM_FIXED_LAG_TAP) {
            std::vector<double> tap_in(D_NODE_PKT + LAG_K * D_ACT, 0.0);
            for (int i = 0; i < D_NODE_PKT; ++i) tap_in[i] = h[3][i];
            for (int k = 0; k < LAG_K; ++k) {
                for (int j = 0; j < D_ACT; ++j) tap_in[D_NODE_PKT + k * D_ACT + j] = lag_buf[k][j];
            }
            double lr_t = lr * 0.50;
            for (int i = 0; i < H_READOUT; ++i) {
                double dz = d_zr3[i] * (1.0 - rt.z_r3[i] * rt.z_r3[i]);
                double* row = &W_tap.w[static_cast<size_t>(i) * (D_NODE_PKT + LAG_K * D_ACT)];
                for (int j = 0; j < D_NODE_PKT + LAG_K * D_ACT; ++j) row[j] -= lr_t * dz * tap_in[j];
            }
        }
    }

    EpRuntime run_episode(const EpisodeSpec& ep, bool freeze_plast,
                          const std::vector<double>* transplant_p = nullptr) {
        EpRuntime rt;
        while (rt.stage < 4) {
            step_episode_tick(ep, rt, freeze_plast, transplant_p);
        }
        return rt;
    }

    // Silent consolidation (x_in = 0): replay unlabeled endogenous buffer states (zero oracle!)
    void run_silent_consolidation(int ticks) {
        if (endo_z.empty()) return;
        for (int t = 0; t < ticks; ++t) {
            int idx = rng.randint(0, static_cast<int>(endo_z.size()) - 1);
            EpRuntime rt;
            rt.z_r3 = endo_z[idx];
            std::vector<double> h_y_pre = b_y1;
            W_y1.mv_add(rt.z_r3.data(), h_y_pre.data(), 1.0);
            rt.h_y.resize(H_READOUT);
            for (int i = 0; i < H_READOUT; ++i) rt.h_y[i] = std::tanh(h_y_pre[i]);
            rt.y_pred = b_y2;
            W_ylin.mv_add(rt.z_r3.data(), rt.y_pred.data(), 1.0);
            W_y2.mv_add(rt.h_y.data(), rt.y_pred.data(), 1.0);
            learn_from_outcome(rt, endo_y[idx], 0.020, 3e-4);
        }
    }

    void save_ckpt(std::ostream& os) const {
        write_pod(os, arm);
        write_pod(os, seed);
        write_pod(os, d_node);
        write_pod(os, rng.s);
        for (int r = 0; r < N_REG; ++r) {
            write_vec(os, h[r]);
            write_vec(os, h_prev[r]);
        }
        write_vec(os, mod_ema);
        for (int r = 0; r < 4; ++r) write_vec(os, E_edge[r]);
        for (int r = 0; r < N_REG; ++r) {
            write_mat(os, W_in[r]);
            write_mat(os, W_msg[r]);
            write_mat(os, W_rec[r]);
            write_mat(os, W_out[r]);
            write_mat(os, W_xpred[r]);
        }
        write_mat(os, W_loc_g);
        write_vec(os, b_loc_g);
        write_mat(os, W_pp);
        for (int r = 0; r < N_REG; ++r) write_mat(os, W_ph[r]);
        write_mat(os, W_pe);
        write_mat(os, W_pt);
        write_mat(os, W_pg);
        write_vec(os, b_pg);
        for (int k = 0; k < LAG_K; ++k) write_vec(os, lag_buf[k]);
        write_mat(os, W_tap);
        write_pod(os, pkt_reg.active);
        write_vec(os, pkt_reg.a_pkt);
        write_vec(os, pkt_reg.p_pkt);
        write_pod(os, pkt_reg.dt_pkt);
        write_pod(os, pkt_reg.mod_acc);
        uint32_t sh_sz = static_cast<uint32_t>(pkt_shuffle_ring.size());
        write_pod(os, sh_sz);
        for (const auto& v : pkt_shuffle_ring) write_vec(os, v);
        write_pod(os, shuffle_ptr);
        write_mat(os, W_ylin);
        write_mat(os, W_y1);
        write_mat(os, W_y2);
        write_vec(os, b_y1);
        write_vec(os, b_y2);
        uint32_t ez_sz = static_cast<uint32_t>(endo_z.size());
        write_pod(os, ez_sz);
        for (size_t i = 0; i < ez_sz; ++i) {
            write_vec(os, endo_z[i]);
            write_vec(os, endo_y[i]);
        }
        write_pod(os, endo_ptr);
        write_pod(os, ep_done);
        write_pod(os, train_loss_ema);
    }

    void load_ckpt(std::istream& is) {
        read_pod(is, arm);
        read_pod(is, seed);
        read_pod(is, d_node);
        read_pod(is, rng.s);
        h.resize(N_REG);
        h_prev.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            read_vec(is, h[r]);
            read_vec(is, h_prev[r]);
        }
        read_vec(is, mod_ema);
        E_edge.resize(4);
        for (int r = 0; r < 4; ++r) read_vec(is, E_edge[r]);
        W_in.resize(N_REG); W_msg.resize(N_REG); W_rec.resize(N_REG);
        W_out.resize(N_REG); W_xpred.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) {
            read_mat(is, W_in[r]);
            read_mat(is, W_msg[r]);
            read_mat(is, W_rec[r]);
            read_mat(is, W_out[r]);
            read_mat(is, W_xpred[r]);
        }
        read_mat(is, W_loc_g);
        read_vec(is, b_loc_g);
        read_mat(is, W_pp);
        W_ph.resize(N_REG);
        for (int r = 0; r < N_REG; ++r) read_mat(is, W_ph[r]);
        read_mat(is, W_pe);
        read_mat(is, W_pt);
        read_mat(is, W_pg);
        read_vec(is, b_pg);
        lag_buf.resize(LAG_K);
        for (int k = 0; k < LAG_K; ++k) read_vec(is, lag_buf[k]);
        read_mat(is, W_tap);
        read_pod(is, pkt_reg.active);
        read_vec(is, pkt_reg.a_pkt);
        read_vec(is, pkt_reg.p_pkt);
        read_pod(is, pkt_reg.dt_pkt);
        read_pod(is, pkt_reg.mod_acc);
        uint32_t sh_sz = 0;
        read_pod(is, sh_sz);
        pkt_shuffle_ring.resize(sh_sz);
        for (uint32_t i = 0; i < sh_sz; ++i) read_vec(is, pkt_shuffle_ring[i]);
        read_pod(is, shuffle_ptr);
        read_mat(is, W_ylin);
        read_mat(is, W_y1);
        read_mat(is, W_y2);
        read_vec(is, b_y1);
        read_vec(is, b_y2);
        uint32_t ez_sz = 0;
        read_pod(is, ez_sz);
        endo_z.resize(ez_sz);
        endo_y.resize(ez_sz);
        for (uint32_t i = 0; i < ez_sz; ++i) {
            read_vec(is, endo_z[i]);
            read_vec(is, endo_y[i]);
        }
        read_pod(is, endo_ptr);
        read_pod(is, ep_done);
        read_pod(is, train_loss_ema);
    }

    double max_abs_diff(const Agent& o) const {
        double m = 0.0;
        auto chk_v = [&](const std::vector<double>& a, const std::vector<double>& b) {
            if (a.size() != b.size()) { m = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
        };
        if (rng.s != o.rng.s || ep_done != o.ep_done || pkt_reg.active != o.pkt_reg.active ||
            pkt_reg.dt_pkt != o.pkt_reg.dt_pkt) return 1e9;
        m = std::max(m, std::abs(train_loss_ema - o.train_loss_ema));
        for (int r = 0; r < N_REG; ++r) {
            chk_v(h[r], o.h[r]);
            chk_v(h_prev[r], o.h_prev[r]);
            chk_v(W_in[r].w, o.W_in[r].w);
            chk_v(W_msg[r].w, o.W_msg[r].w);
            chk_v(W_rec[r].w, o.W_rec[r].w);
            chk_v(W_out[r].w, o.W_out[r].w);
            chk_v(W_xpred[r].w, o.W_xpred[r].w);
        }
        chk_v(mod_ema, o.mod_ema);
        chk_v(W_pp.w, o.W_pp.w);
        for (int r = 0; r < N_REG; ++r) chk_v(W_ph[r].w, o.W_ph[r].w);
        chk_v(W_pe.w, o.W_pe.w);
        chk_v(W_pt.w, o.W_pt.w); chk_v(W_pg.w, o.W_pg.w); chk_v(b_pg, o.b_pg);
        chk_v(pkt_reg.a_pkt, o.pkt_reg.a_pkt); chk_v(pkt_reg.p_pkt, o.pkt_reg.p_pkt);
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
    double seen_acc = 0.0;
    double heldout_acc = 0.0;
    double heldout_origin_acc = 0.0;
    double heldout_cos = 0.0;
    double consol_heldout_acc = 0.0;
    double consol_retention = 0.0;
    double transplant_flip_b = 0.0;
    double sham_flip = 0.0;
    double transplant_selectivity = 0.0;
    double transplant_cos_margin = 0.0;
    double sham_cos_margin = 0.0;
};

struct EvalStats {
    double acc = 0.0;
    double origin_acc = 0.0;
    double cos = 0.0;
};

EvalStats evaluate_split(Agent& ag, const World& w, Rng64& eval_rng, bool heldout, int n_eps) {
    int ok = 0, u_ok = 0;
    double cos_sum = 0.0;
    for (int i = 0; i < n_eps; ++i) {
        EpisodeSpec ep = sample_episode(w, eval_rng, heldout);
        auto rt = ag.run_episode(ep, true);
        int gt_cid = World::combo_id(ep.u, ep.m, ep.dt_bin);
        int pred_cid = 0;
        double best_c = -1e9;
        for (int cid = 0; cid < N_COMBOS; ++cid) {
            double c = cosine_v(rt.y_pred, w.Y_combo[cid]);
            if (c > best_c) { best_c = c; pred_cid = cid; }
        }
        if (pred_cid == gt_cid) ok++;

        int pred_u = 0;
        double best_u = -1e9;
        for (int u = 0; u < N_ORIGINS; ++u) {
            double cu = cosine_v(rt.y_pred, w.Y_u[u]);
            if (cu > best_u) { best_u = cu; pred_u = u; }
        }
        if (pred_u == ep.u) u_ok++;
        cos_sum += cosine_v(rt.y_pred, ep.y_true);
    }
    return {static_cast<double>(ok) / n_eps, static_cast<double>(u_ok) / n_eps, cos_sum / n_eps};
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
    double tr_marg_sum = 0.0, sh_marg_sum = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        int uA = tr_rng.randint(0, N_ORIGINS - 1);
        int uB = (uA + tr_rng.randint(1, N_ORIGINS - 1)) % N_ORIGINS;
        int m = tr_rng.randint(0, N_MODES - 1);
        int dt = tr_rng.randint(2, 7);

        EpisodeSpec epA = sample_episode(w, tr_rng, false, uA, m, dt);
        EpisodeSpec epB = sample_episode(w, tr_rng, false, uB, m, dt);

        auto rtA = ag.run_episode(epA, true);
        auto pred_u_fn = [&](const std::vector<double>& yp) {
            int bu = 0; double bc = -1e9;
            for (int u = 0; u < N_ORIGINS; ++u) {
                double cu = cosine_v(yp, w.Y_u[u]);
                if (cu > bc) { bc = cu; bu = u; }
            }
            return bu;
        };
        if (pred_u_fn(rtA.y_pred) != uA) continue;
        valid++;

        auto rtB = ag.run_episode(epB, true);
        std::vector<double> p_B = rtB.traces[1].p_out;
        std::vector<double> p_A = rtA.traces[1].p_out;

        auto rt_tr = ag.run_episode(epA, true, &p_B);
        if (pred_u_fn(rt_tr.y_pred) == uB) flip_b++;
        tr_marg_sum += cosine_v(rt_tr.y_pred, w.Y_u[uB]) - cosine_v(rt_tr.y_pred, w.Y_u[uA]);

        std::vector<double> p_sham(D_PKT, 0.0);
        for (double& v : p_sham) v = tr_rng.normal();
        auto proj_out = [&](const std::vector<double>& ref) {
            double r2 = dot_v(ref.data(), ref.data(), D_PKT);
            if (r2 > 1e-12) {
                double d = dot_v(p_sham.data(), ref.data(), D_PKT) / r2;
                for (int j = 0; j < D_PKT; ++j) p_sham[j] -= d * ref[j];
            }
        };
        proj_out(p_A);
        proj_out(p_B);
        proj_out(p_A);
        l2_norm_inplace(p_sham, norm2_v(p_B.data(), D_PKT));

        auto rt_sh = ag.run_episode(epA, true, &p_sham);
        if (pred_u_fn(rt_sh.y_pred) == uB) sham_f++;
        sh_marg_sum += cosine_v(rt_sh.y_pred, w.Y_u[uB]) - cosine_v(rt_sh.y_pred, w.Y_u[uA]);
    }
    int denom = std::max(1, valid);
    flip_b_out = static_cast<double>(flip_b) / denom;
    sham_flip_out = static_cast<double>(sham_f) / denom;
    sel_out = flip_b_out / std::max(0.01, sham_flip_out);
    cos_margin_out = tr_marg_sum / denom;
    sham_cos_margin_out = sh_marg_sum / denom;
}

SeedArmResult run_seed_arm(uint64_t seed, int arm, int n_train_eps = 3600) {
    World w(seed);
    Agent ag;
    ag.init(arm, seed);

    Rng64 tr_rng(seed ^ 0xA11CE00ULL);
    Rng64 ev_rng(seed ^ 0xE7A1000ULL);

    // Phase 1: Train on 12 seen combinations
    for (int e = 0; e < n_train_eps; ++e) {
        EpisodeSpec ep = sample_episode(w, tr_rng, false);
        ag.run_episode(ep, false);
    }

    // Phase 2: Held-out pre-interference evaluation
    EvalStats seen_st = evaluate_split(ag, w, ev_rng, false, 200);
    EvalStats held_st = evaluate_split(ag, w, ev_rng, true, 200);

    // Phase 3: Causal p_in transplant at Hub X
    double tr_b = 0.0, sh_f = 0.0, sel = 1.0, tr_cm = 0.0, sh_cm = 0.0;
    run_transplant_probe(ag, w, ev_rng, tr_b, sh_f, sel, tr_cm, sh_cm);

    // Phase 4: Interference (120 hub-distractor episodes) + Silent Consolidation (400 ticks)
    for (int e = 0; e < 120; ++e) {
        EpisodeSpec ep = sample_episode(w, tr_rng, false);
        for (int d = 0; d < D_OUT; ++d) ep.y_true[d] = w.P_dist[e % 6][d];
        l2_norm_inplace(ep.y_true, 1.0);
        auto rt = ag.run_episode(ep, true);
        ag.learn_from_outcome(rt, ep.y_true, 0.002, 3e-4, false);
    }
    ag.run_silent_consolidation(400);

    EvalStats consol_st = evaluate_split(ag, w, ev_rng, true, 200);

    SeedArmResult res;
    res.seed = seed;
    res.arm = arm;
    res.seen_acc = seen_st.acc;
    res.heldout_acc = held_st.acc;
    res.heldout_origin_acc = held_st.origin_acc;
    res.heldout_cos = held_st.cos;
    res.consol_heldout_acc = consol_st.acc;
    res.consol_retention = consol_st.acc / std::max(1e-6, held_st.acc);
    res.transplant_flip_b = tr_b;
    res.sham_flip = sh_f;
    res.transplant_selectivity = sel;
    res.transplant_cos_margin = tr_cm;
    res.sham_cos_margin = sh_cm;
    return res;
}

void run_until_checkpoint_or_end(Agent& ag, const World& w, Rng64& tr_rng,
                                 int start_ep, int n_train_eps, int ckpt_ep, int ckpt_dwell,
                                 bool resume_from_mid, const EpisodeSpec* mid_ep, Agent::EpRuntime* mid_rt,
                                 std::string ckpt_save_path) {
    int e = start_ep;
    if (resume_from_mid && mid_ep && mid_rt) {
        while (mid_rt->stage < 4) ag.step_episode_tick(*mid_ep, *mid_rt, false);
        e++;
    }
    for (; e < n_train_eps; ++e) {
        EpisodeSpec ep = sample_episode(w, tr_rng, false);
        if (!ckpt_save_path.empty() && e == ckpt_ep) {
            ep = sample_episode(w, tr_rng, false, 0, 0, 6);
            Agent::EpRuntime rt;
            while (rt.stage < 4) {
                ag.step_episode_tick(ep, rt, false);
                if (rt.stage == 2 && rt.dwell_k == ckpt_dwell) {
                    if (!ag.pkt_reg.active) {
                        std::cerr << "Error: expected active in-flight packet at checkpoint!\n";
                        std::exit(2);
                    }
                    std::ofstream ofs(ckpt_save_path, std::ios::binary);
                    ag.save_ckpt(ofs);
                    write_pod(ofs, e);
                    write_pod(ofs, tr_rng.s);
                    write_pod(ofs, ep.u); write_pod(ofs, ep.m); write_pod(ofs, ep.dt);
                    write_pod(ofs, ep.dt_bin); write_pod(ofs, ep.ov_tick); write_pod(ofs, ep.ov_id);
                    write_vec(ofs, ep.x0); write_vec(ofs, ep.x1); write_vec(ofs, ep.x3);
                    write_vec(ofs, ep.x_ov); write_vec(ofs, ep.y_true);
                    for (int k = 0; k < ep.dt; ++k) write_vec(ofs, ep.x_hub_seq[k]);
                    write_pod(ofs, rt.stage); write_pod(ofs, rt.dwell_k);
                    write_vec(ofs, rt.a0); write_vec(ofs, rt.a1);
                    write_vec(ofs, rt.p0); write_vec(ofs, rt.p1);
                    uint32_t tr_n = static_cast<uint32_t>(rt.traces.size());
                    write_pod(ofs, tr_n);
                    for (const auto& tr : rt.traces) {
                        write_pod(ofs, tr.r); write_vec(ofs, tr.p_in); write_vec(ofs, tr.h_loc);
                        write_vec(ofs, tr.phi_dt); write_vec(ofs, tr.edge_ctx);
                        write_pod(ofs, tr.mod); write_vec(ofs, tr.cand_pre);
                        write_vec(ofs, tr.cand); write_vec(ofs, tr.p_rot);
                        write_vec(ofs, tr.gate); write_vec(ofs, tr.p_out);
                    }
                    return;
                }
            }
        } else {
            if (e == ckpt_ep) ep = sample_episode(w, tr_rng, false, 0, 0, 6);
            ag.run_episode(ep, false);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_base = 227101;
    int n_seeds = 8;
    int n_train_eps = 3600;
    std::string out_json = "results/so17_t4_diag.json";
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

    const int ckpt_ep = n_train_eps / 2;
    const int ckpt_dwell = 2;

    if (!ckpt_save_path.empty()) {
        World w(seed_base);
        Agent ag;
        ag.init(ARM_PACKET_CARRIED, seed_base);
        Rng64 tr_rng(seed_base ^ 0xA11CE00ULL);
        run_until_checkpoint_or_end(ag, w, tr_rng, 0, n_train_eps, ckpt_ep, ckpt_dwell,
                                    false, nullptr, nullptr, ckpt_save_path);
        return 0;
    }

    if (!ckpt_load_path.empty()) {
        std::ifstream ifs(ckpt_load_path, std::ios::binary);
        if (!ifs) return 3;
        World w(seed_base);
        Agent ag;
        ag.load_ckpt(ifs);
        int ep_idx = 0;
        Rng64 tr_rng;
        read_pod(ifs, ep_idx);
        read_pod(ifs, tr_rng.s);
        EpisodeSpec ep;
        read_pod(ifs, ep.u); read_pod(ifs, ep.m); read_pod(ifs, ep.dt);
        read_pod(ifs, ep.dt_bin); read_pod(ifs, ep.ov_tick); read_pod(ifs, ep.ov_id);
        read_vec(ifs, ep.x0); read_vec(ifs, ep.x1); read_vec(ifs, ep.x3);
        read_vec(ifs, ep.x_ov); read_vec(ifs, ep.y_true);
        ep.x_hub_seq.resize(ep.dt);
        for (int k = 0; k < ep.dt; ++k) read_vec(ifs, ep.x_hub_seq[k]);
        Agent::EpRuntime rt;
        read_pod(ifs, rt.stage); read_pod(ifs, rt.dwell_k);
        read_vec(ifs, rt.a0); read_vec(ifs, rt.a1);
        read_vec(ifs, rt.p0); read_vec(ifs, rt.p1);
        uint32_t tr_n = 0;
        read_pod(ifs, tr_n);
        rt.traces.resize(tr_n);
        for (uint32_t k = 0; k < tr_n; ++k) {
            auto& tr = rt.traces[k];
            read_pod(ifs, tr.r); read_vec(ifs, tr.p_in); read_vec(ifs, tr.h_loc);
            read_vec(ifs, tr.phi_dt); read_vec(ifs, tr.edge_ctx);
            read_pod(ifs, tr.mod); read_vec(ifs, tr.cand_pre);
            read_vec(ifs, tr.cand); read_vec(ifs, tr.p_rot);
            read_vec(ifs, tr.gate); read_vec(ifs, tr.p_out);
        }
        run_until_checkpoint_or_end(ag, w, tr_rng, ep_idx, n_train_eps, ckpt_ep, ckpt_dwell,
                                    true, &ep, &rt, "");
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
        std::string ck_file = "/tmp/so17_t4_mid.ckpt";
        std::string out_file = "/tmp/so17_t4_resumed.ckpt";
        std::string cmd_save = "\"" + bin_path + "\" --seed-base " + std::to_string(seed_base) +
                               " --train-eps " + std::to_string(n_train_eps) +
                               " --ckpt-save \"" + ck_file + "\"";
        std::string cmd_load = "\"" + bin_path + "\" --seed-base " + std::to_string(seed_base) +
                               " --train-eps " + std::to_string(n_train_eps) +
                               " --ckpt-load \"" + ck_file + "\" --ckpt-out \"" + out_file + "\"";
        int rc1 = std::system(cmd_save.c_str());
        int rc2 = std::system(cmd_load.c_str());

        World w(seed_base);
        Agent ag_cont;
        ag_cont.init(ARM_PACKET_CARRIED, seed_base);
        Rng64 tr_rng(seed_base ^ 0xA11CE00ULL);
        run_until_checkpoint_or_end(ag_cont, w, tr_rng, 0, n_train_eps, ckpt_ep, ckpt_dwell,
                                    false, nullptr, nullptr, "");

        Agent ag_resumed;
        if (rc1 == 0 && rc2 == 0) {
            std::ifstream ifs(out_file, std::ios::binary);
            if (ifs) {
                ag_resumed.load_ckpt(ifs);
                ckpt_max_abs_diff = ag_cont.max_abs_diff(ag_resumed);
                ckpt_exact_pass = (ckpt_max_abs_diff == 0.0);
            }
        }
        std::cout << "[CKPT] Mid-dwell in-flight packet OS-process parity (ep=" << ckpt_ep
                  << ", dwell=" << ckpt_dwell << "): max_abs_diff=" << std::scientific
                  << std::setprecision(2) << ckpt_max_abs_diff << " ("
                  << (ckpt_exact_pass ? "PASS" : "FAIL") << ")\n" << std::fixed;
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
                uint64_t sd = seed_base + static_cast<uint64_t>(s_idx);
                all_res[j] = run_seed_arm(sd, arm, n_train_eps);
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
        double sd = std::sqrt(v2 / vals.size());
        return std::pair<double, double>{mu, sd};
    };

    std::cout << "\nSO-17 Track 4 Discovery Summary (n=" << n_seeds << ", wall=" << std::setprecision(2) << wall_s << "s):\n";
    for (int a = 0; a < N_ARMS; ++a) {
        auto [ha, hs] = mean_sd(a, [](const SeedArmResult& r) { return r.heldout_acc; });
        auto [ua, us] = mean_sd(a, [](const SeedArmResult& r) { return r.heldout_origin_acc; });
        auto [sa, ss] = mean_sd(a, [](const SeedArmResult& r) { return r.seen_acc; });
        auto [ca, cs] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_heldout_acc; });
        auto [fb, _1] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_flip_b; });
        auto [sf, _2] = mean_sd(a, [](const SeedArmResult& r) { return r.sham_flip; });
        auto [sl, _3] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_selectivity; });
        std::cout << "  " << std::left << std::setw(25) << arm_name(a)
                  << " HeldOut=" << std::setprecision(4) << ha << "+-" << hs
                  << " Origin=" << ua << " Seen=" << sa
                  << " Consol=" << ca
                  << " TrFlipB=" << fb << " Sham=" << sf << " Sel=" << std::setprecision(2) << sl << "x\n"
                  << std::setprecision(4);
    }

    auto [pkt_h, _a] = mean_sd(ARM_PACKET_CARRIED, [](const SeedArmResult& r) { return r.heldout_acc; });
    auto [loc_h, _b] = mean_sd(ARM_NODE_LOCAL_MATCHED, [](const SeedArmResult& r) { return r.heldout_acc; });
    auto [shf_h, _c] = mean_sd(ARM_PACKET_SHUFFLED, [](const SeedArmResult& r) { return r.heldout_acc; });
    auto [pkt_sel, _f] = mean_sd(ARM_PACKET_CARRIED, [](const SeedArmResult& r) { return r.transplant_selectivity; });

    bool pass_heldout = (pkt_h - loc_h > 0.05) && (pkt_h - shf_h > 0.05);
    bool pass_transplant = (pkt_sel > 3.0);
    bool pass_overall = pass_heldout && pass_transplant && (!verify_ckpt || ckpt_exact_pass);

    std::ofstream jout(out_json);
    jout << "{\n";
    jout << "  \"experiment\": \"SO17_T4_ACTIVATION_CARRIED_MEMORY_DIAG\",\n";
    jout << "  \"seed_range\": [" << seed_base << ", " << (seed_base + n_seeds - 1) << "],\n";
    jout << "  \"n_seeds\": " << n_seeds << ",\n";
    jout << "  \"n_train_eps\": " << n_train_eps << ",\n";
    jout << "  \"wall_s\": " << std::fixed << std::setprecision(3) << wall_s << ",\n";
    if (verify_ckpt) {
        jout << "  \"ckpt_verify\": {\"seed\": " << seed_base << ", \"split_ep\": " << ckpt_ep
             << ", \"dwell_k\": " << ckpt_dwell << ", \"max_abs_diff\": " << std::scientific
             << std::setprecision(6) << ckpt_max_abs_diff << std::fixed
             << ", \"exact_pass\": " << (ckpt_exact_pass ? "true" : "false") << "},\n";
    }
    jout << "  \"falsifier\": {\"heldout_margin_vs_local\": " << std::setprecision(4) << (pkt_h - loc_h)
         << ", \"heldout_margin_vs_shuffled\": " << (pkt_h - shf_h)
         << ", \"transplant_selectivity\": " << pkt_sel
         << ", \"pass_heldout\": " << (pass_heldout ? "true" : "false")
         << ", \"pass_transplant\": " << (pass_transplant ? "true" : "false")
         << ", \"overall_pass\": " << (pass_overall ? "true" : "false") << "},\n";
    jout << "  \"arms\": {\n";
    for (int a = 0; a < N_ARMS; ++a) {
        auto [ha, hs] = mean_sd(a, [](const SeedArmResult& r) { return r.heldout_acc; });
        auto [ua, us] = mean_sd(a, [](const SeedArmResult& r) { return r.heldout_origin_acc; });
        auto [hc, hcs] = mean_sd(a, [](const SeedArmResult& r) { return r.heldout_cos; });
        auto [sa, ss] = mean_sd(a, [](const SeedArmResult& r) { return r.seen_acc; });
        auto [ca, cs] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_heldout_acc; });
        auto [cr, crs] = mean_sd(a, [](const SeedArmResult& r) { return r.consol_retention; });
        auto [fb, fbs] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_flip_b; });
        auto [sf, sfs] = mean_sd(a, [](const SeedArmResult& r) { return r.sham_flip; });
        auto [sl, sls] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_selectivity; });
        auto [tcm, tcms] = mean_sd(a, [](const SeedArmResult& r) { return r.transplant_cos_margin; });
        auto [scm, scms] = mean_sd(a, [](const SeedArmResult& r) { return r.sham_cos_margin; });
        jout << "    \"" << arm_name(a) << "\": {"
             << "\"heldout_acc_mean\": " << ha << ", \"heldout_acc_sd\": " << hs << ", "
             << "\"heldout_origin_mean\": " << ua << ", \"heldout_origin_sd\": " << us << ", "
             << "\"heldout_cos_mean\": " << hc << ", \"heldout_cos_sd\": " << hcs << ", "
             << "\"seen_acc_mean\": " << sa << ", \"seen_acc_sd\": " << ss << ", "
             << "\"consol_heldout_mean\": " << ca << ", \"consol_heldout_sd\": " << cs << ", "
             << "\"consol_retention_mean\": " << cr << ", \"consol_retention_sd\": " << crs << ", "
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
             << "\"seen_acc\": " << r.seen_acc << ", \"heldout_acc\": " << r.heldout_acc << ", "
             << "\"heldout_origin_acc\": " << r.heldout_origin_acc << ", \"heldout_cos\": " << r.heldout_cos << ", "
             << "\"consol_heldout_acc\": " << r.consol_heldout_acc << ", \"consol_retention\": " << r.consol_retention << ", "
             << "\"transplant_flip_b\": " << r.transplant_flip_b << ", \"sham_flip\": " << r.sham_flip << ", "
             << "\"transplant_selectivity\": " << r.transplant_selectivity << ", "
             << "\"transplant_cos_margin\": " << r.transplant_cos_margin << ", "
             << "\"sham_cos_margin\": " << r.sham_cos_margin << "}"
             << (i + 1 < all_res.size() ? "," : "") << "\n";
    }
    jout << "  ]\n";
    jout << "}\n";
    return 0;
}
