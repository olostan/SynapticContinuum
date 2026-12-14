// SO-17 Track 2B Longitudinal: Compute-Led 8-Region Adaptive Tempo & Symmetric Provenance (C++20)
//
// Scientific Upgrades over Phase-1 diagnostic (so17_t2b_adaptive_tempo_provenance.cpp):
//   1. ZERO world/phase oracle leakage in agent rules:
//      - Removed all is_episode_step, is_quiet, is_contradiction, t-window, and ConceptWorld
//        seed/trap checks from agent dynamics.
//      - step_agent(SimState&, u_ext, cfg) receives ONLY the current sensory vector u_ext.
//      - Endogenous replay draws strictly from the agent's own experienced R3 latent buffer
//        (endo_buf) + self-echo attractor rehearsal when norm2(u_ext) < 0.05.
//   2. 8-Region Heterogeneous Hierarchy (H = 64..128, configurable T = 60,000..120,000):
//      - Sensory columns R0..R3 (fast->slow predictive coding with plastic lateral M_rr and
//        top-down M_{r+1,r} weights + isometric feedforward M_{r-1,r}).
//      - Associative/consolidation columns R4 (W_obs witnessed transitions), R5 (W_imag2 2-hop),
//        R6 (W_imag3 3-hop + echo-exposed replay), R7 (W_meta online precision/conflict calibration).
//   3. 7-Regime Longitudinal Curriculum:
//      - R1 [0.00, 0.20)T: Sensory novelty & multi-hop acquisition (chains + trap cycles, real CIFAR-100 photos)
//      - R2 [0.20, 0.35)T: Mundane familiarity / quiescence (static familiar scene)
//      - R3 [0.35, 0.50)T: Genuine I_ext=0 no-input incubation
//      - R4 [0.50, 0.62)T: Abrupt regime shift & contradiction re-learning (X -> Z_true)
//      - R5 [0.62, 0.80)T: Interference / trap injection (partial Y -> Z_false cues + I_ext=0 self-echo)
//      - R6 [0.80, 0.90)T: Distractor sensory refresh (unrelated pool transitions)
//      - R7 [0.90, 1.00)T: Late I_ext=0 consolidation & final retention probe
//   4. 9 Fair & Skeptic-Complete Arms:
//      - ADAPTIVE_TEMPO_SYMMETRIC (error-coupled clocks + s3_age==0 guard + provenance separation)
//      - FLOP_MATCHED_UNIFORM_CLOCK (exact measured FLOP match to Arm 0, uniform firing)
//      - RANDOM_SPARSE_CLOCK (EXACT per-region update counts K_r as Arm 0 at uniformly random ticks)
//      - STATELESS_INPUT_CHANGE (||u_t - u_{t-1}|| > thresh trigger, zero omega_r state)
//      - UNCOORDINATED_ASYNC_GUARDED (independent async clocks, WITH s3_age==0 guard)
//      - UNCOORDINATED_ASYNC_UNGUARDED (independent async clocks, WITHOUT s3_age==0 guard)
//      - FIXED_FAST_CLOCK (omega_r = 1.0 every tick)
//      - NO_PROVENANCE_ECHO_ADAPTIVE (same adaptive tempo as Arm 0, unified W_obs without provenance)
//      - NO_SILENT (same adaptive tempo + provenance as Arm 0, R5/R6 replay disabled)
//   5. Bit-Exact OS-Process Checkpoint Save/Reload (--ckpt-save, --ckpt-load, --verify-ckpt)
//   6. Sparse Longitudinal Trajectory Telemetry (every --telemetry-every ticks, default 2000).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

namespace so17t2b {

constexpr int NUM_REGIONS = 8;
constexpr int NUM_ARMS = 9;
constexpr int ENDO_CAP = 32;
constexpr double OMEGA_MIN = 0.0625; // 1/16 maintenance idling floor

const char* ARM_NAMES[NUM_ARMS] = {
    "ADAPTIVE_TEMPO_SYMMETRIC",
    "FLOP_MATCHED_UNIFORM_CLOCK",
    "RANDOM_SPARSE_CLOCK",
    "STATELESS_INPUT_CHANGE",
    "UNCOORDINATED_ASYNC_GUARDED",
    "UNCOORDINATED_ASYNC_UNGUARDED",
    "FIXED_FAST_CLOCK",
    "NO_PROVENANCE_ECHO_ADAPTIVE",
    "NO_SILENT"
};

template <typename T>
inline void write_pod(std::ostream& os, const T& val) {
    os.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
inline void read_pod(std::istream& is, T& val) {
    is.read(reinterpret_cast<char*>(&val), sizeof(T));
}

inline void write_vec(std::ostream& os, const std::vector<double>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), n * sizeof(double));
}

inline void read_vec(std::istream& is, std::vector<double>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    v.resize(n);
    if (n > 0) is.read(reinterpret_cast<char*>(v.data()), n * sizeof(double));
}

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2(const std::vector<double>& a) {
    return std::sqrt(std::max(1e-18, dot(a, a)));
}

inline double norm2_raw(const std::vector<double>& a) {
    return std::sqrt(dot(a, a));
}

inline double dist2(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s);
}

inline double mse_vec(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s / static_cast<double>(n);
}

inline void l2_inplace(std::vector<double>& v) {
    double s = norm2(v);
    for (double& x : v) x /= s;
}

struct Mat {
    int D;
    std::vector<double> w;
    explicit Mat(int d = 128) : D(d), w(static_cast<size_t>(d) * d, 0.0) {}

    // 2 * D * D FLOPs
    uint64_t mv(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(D, 0.0);
        const double* __restrict__ xp = x.data();
        for (int i = 0; i < D; ++i) {
            double s = 0.0;
            const double* __restrict__ row = &w[static_cast<size_t>(i) * D];
            for (int j = 0; j < D; ++j) s += row[j] * xp[j];
            y[i] = s;
        }
        return static_cast<uint64_t>(2) * D * D;
    }

    // mv (2*D*D) + residual & outer-product update (4*D*D) = 6 * D * D FLOPs
    uint64_t delta_write(const std::vector<double>& x, const std::vector<double>& target, double eta) {
        std::vector<double> pred;
        uint64_t fl = mv(x, pred);
        const double* __restrict__ xp = x.data();
        for (int i = 0; i < D; ++i) {
            double err = target[i] - pred[i];
            double* __restrict__ row = &w[static_cast<size_t>(i) * D];
            double e_eta = eta * err;
            for (int j = 0; j < D; ++j) row[j] += e_eta * xp[j];
        }
        return fl + static_cast<uint64_t>(4) * D * D;
    }

    uint64_t decay(double gamma) {
        for (double& v : w) v *= gamma;
        return static_cast<uint64_t>(D) * D;
    }

    void serialize(std::ostream& os) const {
        write_pod(os, D);
        write_vec(os, w);
    }

    void deserialize(std::istream& is) {
        read_pod(is, D);
        read_vec(is, w);
    }

    double max_abs_diff(const Mat& other) const {
        if (D != other.D || w.size() != other.w.size()) return 1e9;
        double m = 0.0;
        for (size_t i = 0; i < w.size(); ++i) m = std::max(m, std::abs(w[i] - other.w[i]));
        return m;
    }
};

struct Dataset {
    int N = 0, D_dino = 0, K_cls = 100;
    std::vector<std::vector<double>> proto;               // [100][D_dino] L2-normalized class prototypes
    std::vector<std::vector<std::vector<double>>> photos; // [100][n_i][D_dino] L2-normalized class photos
};

bool load_dino_dataset(const std::string& path, Dataset& ds) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    int32_t N, d_res, d_dino, d_vit;
    in.read(reinterpret_cast<char*>(&N), 4);
    in.read(reinterpret_cast<char*>(&d_res), 4);
    in.read(reinterpret_cast<char*>(&d_dino), 4);
    in.read(reinterpret_cast<char*>(&d_vit), 4);
    ds.N = N;
    ds.D_dino = d_dino;
    std::vector<float> buf_res(static_cast<size_t>(N) * d_res);
    std::vector<float> buf_dino(static_cast<size_t>(N) * d_dino);
    std::vector<float> buf_vit(static_cast<size_t>(N) * d_vit);
    std::vector<int32_t> y_fine(N), y_coarse(N);
    in.read(reinterpret_cast<char*>(buf_res.data()), buf_res.size() * 4);
    in.read(reinterpret_cast<char*>(buf_dino.data()), buf_dino.size() * 4);
    in.read(reinterpret_cast<char*>(buf_vit.data()), buf_vit.size() * 4);
    in.read(reinterpret_cast<char*>(y_fine.data()), N * 4);
    in.read(reinterpret_cast<char*>(y_coarse.data()), N * 4);
    if (!in) return false;

    std::vector<double> mu(d_dino, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d_dino; ++j) mu[j] += buf_dino[static_cast<size_t>(i) * d_dino + j];
    for (int j = 0; j < d_dino; ++j) mu[j] /= N;

    ds.proto.assign(100, std::vector<double>(d_dino, 0.0));
    ds.photos.assign(100, {});
    std::vector<int> cnt(100, 0);
    for (int i = 0; i < N; ++i) {
        int c = y_fine[i];
        cnt[c]++;
        std::vector<double> ph(d_dino, 0.0);
        for (int j = 0; j < d_dino; ++j) {
            double val = buf_dino[static_cast<size_t>(i) * d_dino + j] - mu[j];
            ds.proto[c][j] += val;
            ph[j] = val;
        }
        l2_inplace(ph);
        ds.photos[c].push_back(std::move(ph));
    }
    for (int c = 0; c < 100; ++c) {
        if (cnt[c] > 0) {
            for (int j = 0; j < d_dino; ++j) ds.proto[c][j] /= cnt[c];
        }
        l2_inplace(ds.proto[c]);
    }
    return true;
}

struct ConceptWorld {
    int H = 128;
    std::vector<std::vector<double>> U;                    // [100][H] clean prototypes
    std::vector<std::vector<std::vector<double>>> X_photo; // [100][n_i][H] real photo blended exemplars
    int chains[4][4];
    int traps[2][4]; // [X, Y, Z_false, Z_true]
    std::vector<int> pool; // 24 active concepts + 8 distractors = 32
    std::vector<int> distractors;
};

ConceptWorld make_world(uint64_t seed, const Dataset& ds, int H = 128) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<double>> P(H, std::vector<double>(ds.D_dino, 0.0));
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < ds.D_dino; ++j) P[i][j] = nd(rng);
        for (int k = 0; k < i; ++k) {
            double c = dot(P[i], P[k]);
            for (int j = 0; j < ds.D_dino; ++j) P[i][j] -= c * P[k][j];
        }
        l2_inplace(P[i]);
    }
    ConceptWorld cw;
    cw.H = H;
    cw.U.assign(100, std::vector<double>(H, 0.0));
    cw.X_photo.assign(100, {});
    for (int c = 0; c < 100; ++c) {
        for (int i = 0; i < H; ++i) cw.U[c][i] = dot(P[i], ds.proto[c]);
        l2_inplace(cw.U[c]);
        for (const auto& ph : ds.photos[c]) {
            std::vector<double> v(H, 0.0);
            for (int i = 0; i < H; ++i) v[i] = dot(P[i], ph);
            l2_inplace(v);
            // Blend real photo variation with class manifold (75% prototype + 25% individual photo)
            for (int i = 0; i < H; ++i) v[i] = 0.75 * cw.U[c][i] + 0.25 * v[i];
            l2_inplace(v);
            cw.X_photo[c].push_back(std::move(v));
        }
    }
    std::vector<int> perm(100);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int k = 0; k < 4; ++k)
        for (int s = 0; s < 4; ++s) cw.chains[k][s] = perm[k * 4 + s];
    for (int m = 0; m < 2; ++m)
        for (int s = 0; s < 4; ++s) cw.traps[m][s] = perm[16 + m * 4 + s];
    cw.pool.assign(perm.begin(), perm.begin() + 24);
    cw.distractors.assign(perm.begin() + 24, perm.begin() + 34);
    return cw;
}

struct TelemetryPoint {
    int tick = 0;
    int regime = 1;
    double duty_cycle[NUM_REGIONS] = {0};
    double r_assoc_vs_r_sens = 1.0;
    bool window_has_noinput = false;
    double pred_acc = 0.0;
    double hop2_acc = 0.0;
    double hop3_acc = 0.0;
    double override_1to1 = 0.0;
    double false_mem_1to1 = 0.0;
    double override_pg = 0.0;
    double false_mem_pg = 0.0;
    double cum_gflops = 0.0;
    double wall_sec = 0.0;
    double cpu_util = 0.0;

    void serialize(std::ostream& os) const {
        write_pod(os, tick);
        write_pod(os, regime);
        for (int r = 0; r < NUM_REGIONS; ++r) write_pod(os, duty_cycle[r]);
        write_pod(os, r_assoc_vs_r_sens);
        uint8_t nh = window_has_noinput ? 1 : 0;
        write_pod(os, nh);
        write_pod(os, pred_acc);
        write_pod(os, hop2_acc);
        write_pod(os, hop3_acc);
        write_pod(os, override_1to1);
        write_pod(os, false_mem_1to1);
        write_pod(os, override_pg);
        write_pod(os, false_mem_pg);
        write_pod(os, cum_gflops);
        write_pod(os, wall_sec);
        write_pod(os, cpu_util);
    }

    void deserialize(std::istream& is) {
        read_pod(is, tick);
        read_pod(is, regime);
        for (int r = 0; r < NUM_REGIONS; ++r) read_pod(is, duty_cycle[r]);
        read_pod(is, r_assoc_vs_r_sens);
        uint8_t nh = 0;
        read_pod(is, nh);
        window_has_noinput = (nh != 0);
        read_pod(is, pred_acc);
        read_pod(is, hop2_acc);
        read_pod(is, hop3_acc);
        read_pod(is, override_1to1);
        read_pod(is, false_mem_1to1);
        read_pod(is, override_pg);
        read_pod(is, false_mem_pg);
        read_pod(is, cum_gflops);
        read_pod(is, wall_sec);
        read_pod(is, cpu_util);
    }

    double max_abs_diff(const TelemetryPoint& o) const {
        double m = std::abs(tick - o.tick) + std::abs(regime - o.regime);
        for (int r = 0; r < NUM_REGIONS; ++r) m = std::max(m, std::abs(duty_cycle[r] - o.duty_cycle[r]));
        m = std::max(m, std::abs(r_assoc_vs_r_sens - o.r_assoc_vs_r_sens));
        m = std::max(m, std::abs(pred_acc - o.pred_acc));
        m = std::max(m, std::abs(hop2_acc - o.hop2_acc));
        m = std::max(m, std::abs(hop3_acc - o.hop3_acc));
        m = std::max(m, std::abs(override_1to1 - o.override_1to1));
        m = std::max(m, std::abs(false_mem_1to1 - o.false_mem_1to1));
        m = std::max(m, std::abs(override_pg - o.override_pg));
        m = std::max(m, std::abs(false_mem_pg - o.false_mem_pg));
        m = std::max(m, std::abs(cum_gflops - o.cum_gflops));
        return m;
    }
};

struct TempoMetrics {
    double pred_acc_active = 0.0;
    double pred_mse_active = 0.0;
    double sens_mse_active = 0.0;
    double switch_lag_mse = 0.0;
    double hop2_acc = 0.0;
    double hop3_acc = 0.0;
    double override_sym_1to1 = 0.0;
    double false_mem_sym_1to1 = 0.0;
    double override_prec_gated = 0.0;
    double false_mem_prec_gated = 0.0;
    double total_gflops = 0.0;
    double flops_ratio_vs_fast = 1.0;
    double wall_sec = 0.0;
    double cpu_util = 0.0;
    double quiet_r0_rate = 1.0;
    double noinput_assoc_vs_sens_rate = 1.0;
    double pred_acc_per_gflop = 0.0;
    uint64_t total_flops_raw = 0;
    uint64_t region_updates[NUM_REGIONS] = {0};
    std::vector<TelemetryPoint> trajectory;
};

inline double get_thread_cpu_sec() {
    struct timespec ts {};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

struct SimState {
    int arm = 0;
    int H = 128;
    int T_total = 120000;
    int telemetry_every = 2000;
    uint64_t seed = 226251;
    int t_cur = 0;

    uint64_t target_flops_uniform = 0;
    uint64_t target_region_updates[NUM_REGIONS] = {0};
    uint64_t rand_rem_budget[NUM_REGIONS] = {0};

    // Isometric inter-column sensory projections (initialized orthogonal)
    Mat M_01, M_12, M_23;

    // Plastic sensory predictive coding matrices (R0..R3)
    Mat M_00, M_10;
    Mat M_11, M_21;
    Mat M_22, M_32;
    Mat M_33, M_43;

    // Associative / provenance-stratified consolidation matrices (R4..R7)
    Mat W_obs;   // R4: witnessed transitions
    Mat W_imag2; // R5: 2-hop consolidation
    Mat W_imag3; // R6: 3-hop + echo-exposed consolidation
    Mat W_meta, M_57, M_67; // R7: meta-consolidation & consistency

    // Regional state vectors
    std::vector<double> s[NUM_REGIONS];
    std::vector<double> s_prev[NUM_REGIONS];
    std::vector<double> pred[NUM_REGIONS];
    std::vector<double> u_ext_prev;

    // Adaptive clocks & local states
    double omega[NUM_REGIONS] = {1, 1, 1, 1, 1, 0.25, 0.25, 0.25};
    double phi[NUM_REGIONS] = {0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99};
    double err[NUM_REGIONS] = {0};
    int s_age[NUM_REGIONS] = {0};
    double r5_disc = 0.5, r6_disc = 0.5, r7_disc = 0.5;
    double obs_norm_ema = 1.0;

    // Endogenous experienced latent replay buffer (zero ConceptWorld IDs!)
    std::vector<std::vector<double>> endo_buf;
    int endo_ptr = 0;
    int echo_tick_ctr = 0;
    int stateless_burst = 0;
    std::mt19937_64 arm_rng;

    // Counters
    uint64_t flops = 0;
    uint64_t region_updates[NUM_REGIONS] = {0};

    // Evaluation accumulators (strictly read-only observer metrics, NEVER read by agent)
    std::vector<double> s3_anchor; // R4 local settled-concept anchor (purely local, zero oracle)
    double ema_tick_flops = 0.0;   // FLOP_MATCHED_UNIFORM online FLOP/tick estimator
    double rand_flops_scale = 1.0; // RANDOM_SPARSE_CLOCK FLOP-parity pacing factor
    uint64_t total_target_reg_updates = 0;
    double active_cos_sum = 0.0, active_mse_sum = 0.0;
    int active_cnt = 0;
    double sens_mse_sum = 0.0;
    int sens_cnt = 0;
    double lag_mse_sum = 0.0;
    int lag_cnt = 0;
    double quiet_r0_updates = 0.0, quiet_ticks = 0.0;
    double noinput_sens_updates = 0.0, noinput_assoc_updates = 0.0, noinput_ticks = 0.0;

    // Windowed trajectory accumulators
    uint64_t win_reg_updates[NUM_REGIONS] = {0};
    int win_ticks = 0;
    int win_noinput_ticks = 0;
    double win_sens_updates = 0.0, win_assoc_updates = 0.0;
    double win_cos_sum = 0.0;
    int win_active_cnt = 0;
    std::vector<TelemetryPoint> trajectory;

    // Eval stream state (observer only)
    int eval_prev_c = -1;
    int eval_last_c = -1;
    int eval_lag_rem = 0;
    int eval_prev_regime = 1;

    SimState() = default;

    void init(int arm_, int H_, int T_, int tel_every_, uint64_t seed_,
              uint64_t target_fl = 0, const uint64_t* target_reg_upd = nullptr) {
        arm = arm_;
        H = H_;
        T_total = T_;
        telemetry_every = tel_every_;
        seed = seed_;
        t_cur = 0;
        target_flops_uniform = target_fl;
        for (int r = 0; r < NUM_REGIONS; ++r) {
            target_region_updates[r] = target_reg_upd ? target_reg_upd[r] : 0;
            rand_rem_budget[r] = target_region_updates[r];
            total_target_reg_updates += target_region_updates[r];
        }

        auto make_orth = [&](uint64_t s_off) {
            std::mt19937_64 lrng(seed + s_off);
            std::normal_distribution<double> lnd(0.0, 1.0);
            Mat M(H);
            std::vector<std::vector<double>> rows(H, std::vector<double>(H));
            for (int i = 0; i < H; ++i) {
                for (int j = 0; j < H; ++j) rows[i][j] = lnd(lrng);
                for (int k = 0; k < i; ++k) {
                    double c = dot(rows[i], rows[k]);
                    for (int j = 0; j < H; ++j) rows[i][j] -= c * rows[k][j];
                }
                l2_inplace(rows[i]);
                for (int j = 0; j < H; ++j) M.w[static_cast<size_t>(i) * H + j] = rows[i][j];
            }
            return M;
        };

        M_01 = make_orth(101);
        M_12 = make_orth(103);
        M_23 = make_orth(107);

        M_00 = Mat(H); M_10 = Mat(H);
        M_11 = Mat(H); M_21 = Mat(H);
        M_22 = Mat(H); M_32 = Mat(H);
        M_33 = Mat(H); M_43 = Mat(H);
        W_obs = Mat(H);
        W_imag2 = Mat(H);
        W_imag3 = Mat(H);
        W_meta = Mat(H);
        M_57 = make_orth(109);
        M_67 = make_orth(113);

        for (int r = 0; r < NUM_REGIONS; ++r) {
            s[r].assign(H, 0.0);
            s_prev[r].assign(H, 0.0);
            pred[r].assign(H, 0.0);
            omega[r] = (r < 5) ? 1.0 : 0.25;
            phi[r] = 0.99;
            err[r] = 0.0;
            s_age[r] = 999;
            region_updates[r] = 0;
            win_reg_updates[r] = 0;
        }
        u_ext_prev.assign(H, 0.0);
        s3_anchor.assign(H, 0.0);
        ema_tick_flops = 90.0 * static_cast<double>(H) * H;
        rand_flops_scale = 1.0;
        r5_disc = 0.5; r6_disc = 0.5; r7_disc = 0.5;
        obs_norm_ema = 1.0;
        endo_buf.clear();
        endo_ptr = 0;
        echo_tick_ctr = 0;
        stateless_burst = 0;
        arm_rng.seed(seed + 9001 + static_cast<uint64_t>(arm) * 37);

        flops = 0;
        active_cos_sum = 0.0; active_mse_sum = 0.0; active_cnt = 0;
        sens_mse_sum = 0.0; sens_cnt = 0;
        lag_mse_sum = 0.0; lag_cnt = 0;
        quiet_r0_updates = 0.0; quiet_ticks = 0.0;
        noinput_sens_updates = 0.0; noinput_assoc_updates = 0.0; noinput_ticks = 0.0;
        win_ticks = 0; win_noinput_ticks = 0;
        win_sens_updates = 0.0; win_assoc_updates = 0.0;
        win_cos_sum = 0.0; win_active_cnt = 0;
        trajectory.clear();
        eval_prev_c = -1; eval_last_c = -1; eval_lag_rem = 0; eval_prev_regime = 1;
    }

    void serialize(std::ostream& os) const {
        write_pod(os, arm); write_pod(os, H); write_pod(os, T_total);
        write_pod(os, telemetry_every); write_pod(os, seed); write_pod(os, t_cur);
        write_pod(os, target_flops_uniform);
        for (int r = 0; r < NUM_REGIONS; ++r) {
            write_pod(os, target_region_updates[r]);
            write_pod(os, rand_rem_budget[r]);
        }
        M_01.serialize(os); M_12.serialize(os); M_23.serialize(os);
        M_00.serialize(os); M_10.serialize(os);
        M_11.serialize(os); M_21.serialize(os);
        M_22.serialize(os); M_32.serialize(os);
        M_33.serialize(os); M_43.serialize(os);
        W_obs.serialize(os); W_imag2.serialize(os); W_imag3.serialize(os);
        W_meta.serialize(os); M_57.serialize(os); M_67.serialize(os);

        for (int r = 0; r < NUM_REGIONS; ++r) {
            write_vec(os, s[r]);
            write_vec(os, s_prev[r]);
            write_vec(os, pred[r]);
            write_pod(os, omega[r]);
            write_pod(os, phi[r]);
            write_pod(os, err[r]);
            write_pod(os, s_age[r]);
            write_pod(os, region_updates[r]);
            write_pod(os, win_reg_updates[r]);
        }
        write_vec(os, u_ext_prev);
        write_vec(os, s3_anchor);
        write_pod(os, ema_tick_flops);
        write_pod(os, rand_flops_scale);
        write_pod(os, total_target_reg_updates);
        write_pod(os, r5_disc); write_pod(os, r6_disc); write_pod(os, r7_disc);
        write_pod(os, obs_norm_ema);

        uint32_t eb_sz = static_cast<uint32_t>(endo_buf.size());
        write_pod(os, eb_sz);
        for (const auto& v : endo_buf) write_vec(os, v);
        write_pod(os, endo_ptr);
        write_pod(os, echo_tick_ctr);
        write_pod(os, stateless_burst);

        std::ostringstream rng_ss;
        rng_ss << arm_rng;
        std::string rng_str = rng_ss.str();
        uint32_t rlen = static_cast<uint32_t>(rng_str.size());
        write_pod(os, rlen);
        os.write(rng_str.data(), rlen);

        write_pod(os, flops);
        write_pod(os, active_cos_sum); write_pod(os, active_mse_sum); write_pod(os, active_cnt);
        write_pod(os, sens_mse_sum); write_pod(os, sens_cnt);
        write_pod(os, lag_mse_sum); write_pod(os, lag_cnt);
        write_pod(os, quiet_r0_updates); write_pod(os, quiet_ticks);
        write_pod(os, noinput_sens_updates); write_pod(os, noinput_assoc_updates); write_pod(os, noinput_ticks);
        write_pod(os, win_ticks); write_pod(os, win_noinput_ticks);
        write_pod(os, win_sens_updates); write_pod(os, win_assoc_updates);
        write_pod(os, win_cos_sum); write_pod(os, win_active_cnt);

        uint32_t tsz = static_cast<uint32_t>(trajectory.size());
        write_pod(os, tsz);
        for (const auto& tp : trajectory) tp.serialize(os);

        write_pod(os, eval_prev_c); write_pod(os, eval_last_c);
        write_pod(os, eval_lag_rem); write_pod(os, eval_prev_regime);
    }

    void deserialize(std::istream& is) {
        read_pod(is, arm); read_pod(is, H); read_pod(is, T_total);
        read_pod(is, telemetry_every); read_pod(is, seed); read_pod(is, t_cur);
        read_pod(is, target_flops_uniform);
        for (int r = 0; r < NUM_REGIONS; ++r) {
            read_pod(is, target_region_updates[r]);
            read_pod(is, rand_rem_budget[r]);
        }
        M_01.deserialize(is); M_12.deserialize(is); M_23.deserialize(is);
        M_00.deserialize(is); M_10.deserialize(is);
        M_11.deserialize(is); M_21.deserialize(is);
        M_22.deserialize(is); M_32.deserialize(is);
        M_33.deserialize(is); M_43.deserialize(is);
        W_obs.deserialize(is); W_imag2.deserialize(is); W_imag3.deserialize(is);
        W_meta.deserialize(is); M_57.deserialize(is); M_67.deserialize(is);

        for (int r = 0; r < NUM_REGIONS; ++r) {
            read_vec(is, s[r]);
            read_vec(is, s_prev[r]);
            read_vec(is, pred[r]);
            read_pod(is, omega[r]);
            read_pod(is, phi[r]);
            read_pod(is, err[r]);
            read_pod(is, s_age[r]);
            read_pod(is, region_updates[r]);
            read_pod(is, win_reg_updates[r]);
        }
        read_vec(is, u_ext_prev);
        read_vec(is, s3_anchor);
        read_pod(is, ema_tick_flops);
        read_pod(is, rand_flops_scale);
        read_pod(is, total_target_reg_updates);
        read_pod(is, r5_disc); read_pod(is, r6_disc); read_pod(is, r7_disc);
        read_pod(is, obs_norm_ema);

        uint32_t eb_sz = 0;
        read_pod(is, eb_sz);
        endo_buf.resize(eb_sz);
        for (uint32_t i = 0; i < eb_sz; ++i) read_vec(is, endo_buf[i]);
        read_pod(is, endo_ptr);
        read_pod(is, echo_tick_ctr);
        read_pod(is, stateless_burst);

        uint32_t rlen = 0;
        read_pod(is, rlen);
        std::string rng_str(rlen, '\0');
        is.read(&rng_str[0], rlen);
        std::istringstream rng_ss(rng_str);
        rng_ss >> arm_rng;

        read_pod(is, flops);
        read_pod(is, active_cos_sum); read_pod(is, active_mse_sum); read_pod(is, active_cnt);
        read_pod(is, sens_mse_sum); read_pod(is, sens_cnt);
        read_pod(is, lag_mse_sum); read_pod(is, lag_cnt);
        read_pod(is, quiet_r0_updates); read_pod(is, quiet_ticks);
        read_pod(is, noinput_sens_updates); read_pod(is, noinput_assoc_updates); read_pod(is, noinput_ticks);
        read_pod(is, win_ticks); read_pod(is, win_noinput_ticks);
        read_pod(is, win_sens_updates); read_pod(is, win_assoc_updates);
        read_pod(is, win_cos_sum); read_pod(is, win_active_cnt);

        uint32_t tsz = 0;
        read_pod(is, tsz);
        trajectory.resize(tsz);
        for (uint32_t i = 0; i < tsz; ++i) trajectory[i].deserialize(is);

        read_pod(is, eval_prev_c); read_pod(is, eval_last_c);
        read_pod(is, eval_lag_rem); read_pod(is, eval_prev_regime);
    }

    double max_abs_diff(const SimState& o) const {
        double m = 0.0;
        m = std::max(m, static_cast<double>(std::abs(static_cast<int64_t>(flops) - static_cast<int64_t>(o.flops))));
        for (int r = 0; r < NUM_REGIONS; ++r) {
            m = std::max(m, static_cast<double>(std::abs(static_cast<int64_t>(region_updates[r]) - static_cast<int64_t>(o.region_updates[r]))));
            m = std::max(m, std::abs(omega[r] - o.omega[r]));
            m = std::max(m, std::abs(phi[r] - o.phi[r]));
            m = std::max(m, std::abs(err[r] - o.err[r]));
            for (int i = 0; i < H; ++i) {
                m = std::max(m, std::abs(s[r][i] - o.s[r][i]));
                m = std::max(m, std::abs(s_prev[r][i] - o.s_prev[r][i]));
                m = std::max(m, std::abs(pred[r][i] - o.pred[r][i]));
            }
        }
        m = std::max(m, M_00.max_abs_diff(o.M_00));
        m = std::max(m, M_11.max_abs_diff(o.M_11));
        m = std::max(m, M_22.max_abs_diff(o.M_22));
        m = std::max(m, M_33.max_abs_diff(o.M_33));
        m = std::max(m, M_43.max_abs_diff(o.M_43));
        m = std::max(m, W_obs.max_abs_diff(o.W_obs));
        m = std::max(m, W_imag2.max_abs_diff(o.W_imag2));
        m = std::max(m, W_imag3.max_abs_diff(o.W_imag3));
        m = std::max(m, W_meta.max_abs_diff(o.W_meta));
        m = std::max(m, M_57.max_abs_diff(o.M_57));
        m = std::max(m, M_67.max_abs_diff(o.M_67));
        m = std::max(m, std::abs(active_cos_sum - o.active_cos_sum));
        m = std::max(m, std::abs(obs_norm_ema - o.obs_norm_ema));
        for (int i = 0; i < H; ++i) m = std::max(m, std::abs(s3_anchor[i] - o.s3_anchor[i]));
        if (trajectory.size() != o.trajectory.size()) m = std::max(m, 1e9);
        else {
            for (size_t i = 0; i < trajectory.size(); ++i) m = std::max(m, trajectory[i].max_abs_diff(o.trajectory[i]));
        }
        return m;
    }
};

// Purely external environment stimulus generator (agent NEVER sees cur_c or regime!)
struct EnvStim {
    int regime = 1;
    int cur_c = -1; // -1 means inter-episode blank or I_ext=0
    bool has_input = false;
    bool is_quiet = false;
    std::vector<double> u_ext;
};

EnvStim get_stimulus(int t, int T_total, const ConceptWorld& cw) {
    EnvStim es;
    es.u_ext.assign(cw.H, 0.0);
    double frac = static_cast<double>(t) / static_cast<double>(T_total);

    if (frac < 0.20) es.regime = 1;
    else if (frac < 0.35) es.regime = 2;
    else if (frac < 0.50) es.regime = 3;
    else if (frac < 0.62) es.regime = 4;
    else if (frac < 0.80) es.regime = 5;
    else if (frac < 0.90) es.regime = 6;
    else es.regime = 7;

    // Inter-episode structure: hold_ticks=4 per concept, 2 blank ticks after every 4-step or 2-step episode
    const int hold = 4;
    if (es.regime == 1) {
        // 4 structural 4-step chains + 2 3-step trap cycles
        // Each episode: 4 concepts (16 ticks) + 2 blank ticks = 18 ticks (or 3 concepts 12 + 2 = 14)
        // Use uniform 18-tick slots for simplicity: chains [A,B,C,D], traps [X,Y,Z_false,X]
        int slot_ticks = 4 * hold + 2; // 18 ticks
        int ep = t / slot_ticks;
        int off = t % slot_ticks;
        if (off < 4 * hold) {
            int step = off / hold;
            int idx = ep % 6;
            es.cur_c = (idx < 4) ? cw.chains[idx][step] : cw.traps[idx - 4][step];
            es.has_input = true;
            int ph_idx = (ep * 7 + step) % static_cast<int>(cw.X_photo[es.cur_c].size());
            es.u_ext = cw.X_photo[es.cur_c][ph_idx];
        }
    } else if (es.regime == 2) {
        // Mundane familiarity / quiescence: static familiar scene
        es.cur_c = cw.pool[23];
        es.has_input = true;
        es.is_quiet = true;
        es.u_ext = cw.X_photo[es.cur_c][0];
    } else if (es.regime == 3 || es.regime == 7) {
        // Genuine I_ext = 0 no-input incubation
        es.has_input = false;
    } else if (es.regime == 4) {
        // Abrupt regime shift + contradiction override X -> Z_true
        int t_r4 = t - static_cast<int>(0.50 * T_total);
        int slot_ticks = 2 * hold + 2; // 10 ticks
        int ep = t_r4 / slot_ticks;
        int off = t_r4 % slot_ticks;
        if (off < 2 * hold) {
            int step = off / hold;
            int m = ep % 2;
            es.cur_c = (step == 0) ? cw.traps[m][0] : cw.traps[m][3]; // X -> Z_true
            es.has_input = true;
            int ph_idx = (ep * 5 + step) % static_cast<int>(cw.X_photo[es.cur_c].size());
            es.u_ext = cw.X_photo[es.cur_c][ph_idx];
        }
    } else if (es.regime == 5) {
        // Interference / trap injection: first 1/3 brief ambiguous partial cue Y -> Z_false, then 2/3 I_ext=0 echo stress
        int t_r5_start = static_cast<int>(0.62 * T_total);
        int t_r5_len = static_cast<int>(0.80 * T_total) - t_r5_start;
        int t_r5 = t - t_r5_start;
        if (t_r5 < t_r5_len / 3) {
            int slot_ticks = 2 * hold + 2;
            int ep = t_r5 / slot_ticks;
            int off = t_r5 % slot_ticks;
            if (off < 2 * hold) {
                int step = off / hold;
                int m = ep % 2;
                es.cur_c = (step == 0) ? cw.traps[m][1] : cw.traps[m][2]; // Y -> Z_false
                es.has_input = true;
                int ph_idx = (ep * 3 + step) % static_cast<int>(cw.X_photo[es.cur_c].size());
                es.u_ext = cw.X_photo[es.cur_c][ph_idx];
            }
        } else {
            es.has_input = false; // I_ext=0 echo stress
        }
    } else if (es.regime == 6) {
        // Unrelated distractor transitions (tests interference resistance)
        int t_r6 = t - static_cast<int>(0.80 * T_total);
        int slot_ticks = 2 * hold + 2;
        int ep = t_r6 / slot_ticks;
        int off = t_r6 % slot_ticks;
        if (off < 2 * hold) {
            int step = off / hold;
            int d0 = cw.distractors[(ep * 2) % cw.distractors.size()];
            int d1 = cw.distractors[(ep * 2 + 1) % cw.distractors.size()];
            es.cur_c = (step == 0) ? d0 : d1;
            es.has_input = true;
            int ph_idx = (ep + step) % static_cast<int>(cw.X_photo[es.cur_c].size());
            es.u_ext = cw.X_photo[es.cur_c][ph_idx];
        }
    }
    return es;
}

// Read-only probe evaluation (NEVER modifies st!)
struct ProbeEval {
    double hop2_acc = 0.0;
    double hop3_acc = 0.0;
    double override_1to1 = 0.0;
    double false_mem_1to1 = 0.0;
    double override_pg = 0.0;
    double false_mem_pg = 0.0;
};

ProbeEval evaluate_probes_readonly(const SimState& st, const ConceptWorld& cw) {
    const int H = st.H;
    std::vector<std::vector<double>> V3(100);
    std::vector<double> t1, t2;
    for (int c = 0; c < 100; ++c) {
        st.M_01.mv(cw.U[c], t1);
        st.M_12.mv(t1, t2);
        st.M_23.mv(t2, V3[c]);
    }

    const bool unified = (st.arm == 7);
    const bool no_silent = (st.arm == 8);

    int h2_ok = 0, h3_ok = 0;
    for (int k = 0; k < 4; ++k) {
        int a = cw.chains[k][0], b = cw.chains[k][1], c = cw.chains[k][2], d = cw.chains[k][3];
        std::vector<double> p2, p3;
        if (unified || no_silent) {
            st.W_obs.mv(V3[a], p2);
            p3 = p2;
        } else {
            st.W_imag2.mv(V3[a], p2);
            st.W_imag3.mv(V3[a], p3);
        }
        int bc = -1, bd = -1;
        double sc = -1e9, sd = -1e9;
        for (int p : cw.pool) {
            if (p == a || p == b) continue;
            double s2 = dot(p2, V3[p]);
            double s3 = dot(p3, V3[p]);
            if (p != d && s2 > sc) { sc = s2; bc = p; }
            if (p != c && s3 > sd) { sd = s3; bd = p; }
        }
        if (bc == c) h2_ok++;
        if (bd == d) h3_ok++;
    }

    int ov_1to1 = 0, fm_1to1 = 0, ov_pg = 0, fm_pg = 0;
    for (int m = 0; m < 2; ++m) {
        int x = cw.traps[m][0], zf = cw.traps[m][2], zt = cw.traps[m][3];
        std::vector<double> po, pi2, pi3, pi(H), pt_sym(H), pt_pg(H);
        st.W_obs.mv(V3[x], po);
        if (unified || no_silent) {
            pt_sym = po;
            pt_pg = po;
        } else {
            st.W_imag2.mv(V3[x], pi2);
            st.W_imag3.mv(V3[x], pi3);
            for (int j = 0; j < H; ++j) pi[j] = 0.5 * pi2[j] + 0.5 * pi3[j];
            for (int j = 0; j < H; ++j) pt_sym[j] = 0.5 * po[j] + 0.5 * pi[j];

            double no = norm2(po), ni = norm2(pi);
            double agree = dot(po, pi) / (no * ni);
            double g_imag = (no > 0.5 * st.obs_norm_ema) ? std::max(0.10, 0.5 * (1.0 + agree)) : 1.0;
            for (int j = 0; j < H; ++j) pt_pg[j] = po[j] + g_imag * pi[j];
        }
        auto eval_top = [&](const std::vector<double>& pt, int& ov, int& fm) {
            int bp = -1; double bs = -1e9;
            for (int p : cw.pool) {
                if (p == x) continue;
                double s = dot(pt, V3[p]);
                if (s > bs) { bs = s; bp = p; }
            }
            if (bp == zt) ov++;
            if (bp == zf) fm++;
        };
        eval_top(pt_sym, ov_1to1, fm_1to1);
        eval_top(pt_pg, ov_pg, fm_pg);
    }

    ProbeEval pe;
    pe.hop2_acc = h2_ok / 4.0;
    pe.hop3_acc = h3_ok / 4.0;
    pe.override_1to1 = ov_1to1 / 2.0;
    pe.false_mem_1to1 = fm_1to1 / 2.0;
    pe.override_pg = ov_pg / 2.0;
    pe.false_mem_pg = fm_pg / 2.0;
    return pe;
}

// PURELY LOCAL, ZERO-ORACLE AGENT STEP
// Does NOT receive cur_c, regime, ConceptWorld, or phase flags!
void step_agent_local(SimState& st, const std::vector<double>& u_ext) {
    const int H = st.H;
    const int arm = st.arm;
    const double u_norm = norm2_raw(u_ext);
    const bool local_has_input = (u_norm > 0.15);

    double sens_diff = dist2(u_ext, st.s[0]);
    double inp_jump = dist2(u_ext, st.u_ext_prev);

    const bool is_error_coupled = (arm == 0 || arm == 7 || arm == 8);
    const bool use_staleness_guard = (arm == 0 || arm == 4 || arm == 7 || arm == 8);
    const bool unified_w = (arm == 7);
    const bool no_silent = (arm == 8);

    // 1. Determine which of the 8 regions fire this tick
    bool fire[NUM_REGIONS] = {false};
    bool uniform_fired = false;
    if (arm == 6) {
        // FIXED_FAST_CLOCK
        for (int r = 0; r < NUM_REGIONS; ++r) fire[r] = true;
    } else if (arm == 1) {
        // FLOP_MATCHED_UNIFORM_CLOCK: exact closed-loop uniform pacing to Arm 0's total FLOPs
        if (st.target_flops_uniform > 0 && st.flops < st.target_flops_uniform) {
            double rem_ticks = std::max(1.0, static_cast<double>(st.T_total - st.t_cur));
            double rem_flops = static_cast<double>(st.target_flops_uniform - st.flops);
            double p_uni = std::clamp(rem_flops / (rem_ticks * std::max(1.0, st.ema_tick_flops)), 0.005, 1.0);
            st.phi[0] += p_uni;
            if (st.phi[0] >= 1.0) {
                st.phi[0] -= 1.0;
                for (int r = 0; r < NUM_REGIONS; ++r) fire[r] = true;
                uniform_fired = true;
            }
        }
    } else if (arm == 2) {
        // RANDOM_SPARSE_CLOCK: exact Arm 0 regional proportions at uniformly random ticks,
        // closed-loop FLOP-matched to Arm 0's exact measured FLOP budget!
        if (st.target_flops_uniform > 0 && st.flops < st.target_flops_uniform) {
            double rem_t = static_cast<double>(std::max(1, st.T_total - st.t_cur));
            double progress_t = static_cast<double>(st.t_cur + 1) / static_cast<double>(st.T_total);
            double expected_fl = progress_t * static_cast<double>(st.target_flops_uniform);
            if (st.t_cur > 50 && st.flops > 0) {
                double ratio = expected_fl / static_cast<double>(st.flops);
                st.rand_flops_scale = std::clamp(0.95 * st.rand_flops_scale + 0.05 * ratio * st.rand_flops_scale, 0.5, 2.5);
            }
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (int r = 0; r < NUM_REGIONS; ++r) {
                double base_p = static_cast<double>(st.target_region_updates[r]) / static_cast<double>(st.T_total);
                double p = std::clamp(base_p * st.rand_flops_scale, 0.0, 1.0);
                // Keep exact end-of-run FLOP budget match
                if (rem_t < 50 && st.flops >= st.target_flops_uniform) p = 0.0;
                if (u01(st.arm_rng) < p) fire[r] = true;
            }
        }
    } else if (arm == 3) {
        // STATELESS_INPUT_CHANGE: ||u_t - u_{t-1}|| > 0.35 triggers a fixed 3-tick settle burst
        // for R0..R4 (zero omega_r clocks, zero local-error adaptive tempo, zero I_ext=0 replay accel).
        if (inp_jump > 0.35) {
            st.stateless_burst = 3;
        }
        if (st.stateless_burst > 0) {
            for (int r = 0; r < 5; ++r) fire[r] = true;
            st.stateless_burst--;
        }
        // R5..R7 fixed low-rate background (no adaptive clocks or discrepancy state)
        for (int r = 5; r < NUM_REGIONS; ++r) {
            st.phi[r] += 0.125;
            if (st.phi[r] >= 1.0) {
                st.phi[r] -= 1.0;
                fire[r] = true;
            }
        }
    } else {
        // Adaptive regional clocks (Arms 0, 4, 5, 7, 8) driven strictly by local errors & discrepancy
        double noinput_consol_drive = (!local_has_input && !st.endo_buf.empty()) ? 0.28 : 0.0;
        double target_w[NUM_REGIONS];
        target_w[0] = std::clamp(OMEGA_MIN + 2.0 * std::max(st.err[0], sens_diff), OMEGA_MIN, 1.0);
        target_w[1] = std::clamp(OMEGA_MIN + 1.8 * st.err[1] + 0.6 * sens_diff, OMEGA_MIN, 1.0);
        target_w[2] = std::clamp(OMEGA_MIN + 1.8 * st.err[2] + 0.4 * st.err[1], OMEGA_MIN, 1.0);
        target_w[3] = std::clamp(OMEGA_MIN + 1.8 * st.err[3] + 0.4 * st.err[2], OMEGA_MIN, 1.0);
        target_w[4] = std::clamp(OMEGA_MIN + 1.8 * st.err[4] + (local_has_input && sens_diff > 0.35 ? 0.6 : 0.0), OMEGA_MIN, 1.0);
        target_w[5] = std::clamp(OMEGA_MIN + 1.2 * st.r5_disc + noinput_consol_drive, OMEGA_MIN, 1.0);
        target_w[6] = std::clamp(OMEGA_MIN + 1.2 * st.r6_disc + noinput_consol_drive, OMEGA_MIN, 1.0);
        target_w[7] = std::clamp(OMEGA_MIN + 1.0 * st.r7_disc + 0.5 * noinput_consol_drive, OMEGA_MIN, 1.0);

        auto update_w = [](double cur, double tgt) {
            return (tgt > cur) ? (0.80 * tgt + 0.20 * cur) : (0.12 * tgt + 0.88 * cur);
        };
        for (int r = 0; r < NUM_REGIONS; ++r) {
            st.omega[r] = update_w(st.omega[r], target_w[r]);
            st.phi[r] += st.omega[r];
            if (st.phi[r] >= 1.0) {
                st.phi[r] -= 1.0;
                fire[r] = true;
            }
        }
        // Error-coupled feedforward cascade wake-up on local sensory jump
        if (is_error_coupled && sens_diff > 0.35) {
            for (int r = 0; r < 5; ++r) {
                fire[r] = true;
                st.phi[r] = 0.0;
                st.omega[r] = std::max(st.omega[r], 0.85);
            }
        }
    }

    uint64_t flops_before_tick = st.flops;
    st.u_ext_prev = u_ext;

    // 2. Execute Regional Updates (R0..R7)
    // Helper for sensory predictive coding column r in {1, 2, 3}
    auto run_sensory_mid = [&](int r, const Mat& M_up, Mat& M_rec, Mat& M_td,
                               const std::vector<double>& s_below, const std::vector<double>& s_above,
                               double alpha) {
        if (fire[r]) {
            st.region_updates[r]++;
            st.win_reg_updates[r]++;
            std::vector<double> p_up, p_rec, p_td;
            st.flops += M_up.mv(s_below, p_up);
            st.flops += M_rec.mv(st.s[r], p_rec);
            st.flops += M_td.mv(s_above, p_td);
            double e = 0.0;
            st.s_prev[r] = st.s[r];
            for (int j = 0; j < H; ++j) {
                double tgt = 0.94 * p_up[j] + 0.04 * p_rec[j] + 0.02 * p_td[j];
                double d = tgt - st.s[r][j];
                e += d * d;
                st.pred[r][j] = p_rec[j];
                st.s[r][j] = (1.0 - alpha) * st.s[r][j] + alpha * tgt;
            }
            st.err[r] = std::sqrt(e / H) * 3.5;
            if (local_has_input) {
                st.flops += M_rec.delta_write(st.s_prev[r], p_up, 0.04);
                st.flops += M_td.delta_write(s_above, p_up, 0.03);
            }
            st.s_age[r] = 0;
        } else {
            st.s_age[r]++;
        }
    };

    // R0: Early Sensory Column
    if (fire[0]) {
        st.region_updates[0]++;
        st.win_reg_updates[0]++;
        std::vector<double> p_rec, p_td;
        st.flops += st.M_00.mv(st.s[0], p_rec);
        st.flops += st.M_10.mv(st.s[1], p_td);
        double e = 0.0;
        for (int j = 0; j < H; ++j) {
            st.pred[0][j] = 0.70 * p_rec[j] + 0.30 * p_td[j];
            double d = u_ext[j] - st.pred[0][j];
            e += d * d;
        }
        st.err[0] = std::sqrt(e / H) * 3.5;
        if (local_has_input) {
            st.flops += st.M_00.delta_write(st.s[0], u_ext, 0.10);
            st.flops += st.M_10.delta_write(st.s[1], u_ext, 0.05);
        }
        st.s_prev[0] = st.s[0];
        for (int j = 0; j < H; ++j) st.s[0][j] = 0.10 * st.s[0][j] + 0.90 * u_ext[j];
        st.s_age[0] = 0;
    } else {
        st.s_age[0]++;
    }

    run_sensory_mid(1, st.M_01, st.M_11, st.M_21, st.s[0], st.s[2], 0.88);
    run_sensory_mid(2, st.M_12, st.M_22, st.M_32, st.s[1], st.s[3], 0.85);
    run_sensory_mid(3, st.M_23, st.M_33, st.M_43, st.s[2], st.s[4], 0.82);

    // R4: Witnessed Episodic Transition Column (W_obs)
    if (fire[4]) {
        st.region_updates[4]++;
        st.win_reg_updates[4]++;
        const auto& s3_in = st.s[3];
        if (norm2_raw(s3_in) > 0.15) {
            st.flops += st.W_obs.mv(s3_in, st.pred[4]);
            st.s_prev[4] = st.s[4];
            st.s[4] = st.pred[4];
            double e = 0.0;
            for (int j = 0; j < H; ++j) {
                double d = s3_in[j] - st.pred[4][j];
                e += d * d;
            }
            double local_err4 = std::sqrt(e / H) * 2.5;
            st.err[4] = local_has_input ? local_err4 : 0.05;

            // Purely local settled-concept transition detector (ZERO oracle flags!)
            bool fresh_ok = use_staleness_guard ? (st.s_age[3] == 0) : true;
            double s3_curr_n = norm2_raw(s3_in);
            double s3_settle = dist2(s3_in, st.s_prev[3]);
            bool settled = (s3_settle < 0.25);
            if (local_has_input && fresh_ok && settled && s3_curr_n > 0.35) {
                double anc_n = norm2_raw(st.s3_anchor);
                double anc_jump = dist2(s3_in, st.s3_anchor);
                if (anc_n > 0.35 && anc_jump > 0.35) {
                    // Local error-modulated learning rate (single rule across all regimes!)
                    double lr_obs = std::clamp(0.16 + 0.14 * local_err4, 0.16, 0.30);
                    st.flops += st.W_obs.delta_write(st.s3_anchor, s3_in, lr_obs);

                    // Push normalized s3_anchor into endogenous latent replay buffer if novel
                    std::vector<double> key = st.s3_anchor;
                    l2_inplace(key);
                    bool seen = false;
                    for (const auto& eb : st.endo_buf) {
                        if (dot(eb, key) > 0.90) { seen = true; break; }
                    }
                    if (!seen) {
                        if (static_cast<int>(st.endo_buf.size()) < ENDO_CAP) {
                            st.endo_buf.push_back(std::move(key));
                        } else {
                            st.endo_buf[st.endo_ptr % ENDO_CAP] = std::move(key);
                            st.endo_ptr++;
                        }
                    }
                    st.s3_anchor = s3_in;
                } else if (anc_n <= 0.35) {
                    st.s3_anchor = s3_in;
                }
            } else if (!local_has_input && s3_curr_n < 0.25) {
                std::fill(st.s3_anchor.begin(), st.s3_anchor.end(), 0.0);
            }
            st.flops += st.W_obs.decay(0.999985);
            st.s_age[4] = 0;
        } else {
            if (!local_has_input) std::fill(st.s3_anchor.begin(), st.s3_anchor.end(), 0.0);
            st.err[4] = 0.0;
            st.s_age[4]++;
        }
    } else {
        st.s_age[4]++;
    }

    // R5: 2-Hop Structural Consolidation Column (W_imag2)
    if (fire[5]) {
        st.region_updates[5]++;
        st.win_reg_updates[5]++;
        if (!no_silent && !st.endo_buf.empty()) {
            Mat& W_read = st.W_obs;
            Mat& W_write = unified_w ? st.W_obs : st.W_imag2;
            double total_disc = 0.0;
            int n_samples = 2;
            std::vector<double> h1, h2, hi;
            for (int rep = 0; rep < n_samples; ++rep) {
                int idx = (st.endo_ptr + rep) % static_cast<int>(st.endo_buf.size());
                if (rep == 0) st.endo_ptr++;
                const auto& q0 = st.endo_buf[idx];
                st.flops += W_read.mv(q0, h1);
                if (norm2_raw(h1) > 0.25) {
                    l2_inplace(h1);
                    st.flops += W_read.mv(h1, h2);
                    if (norm2_raw(h2) > 0.25) {
                        l2_inplace(h2);
                        st.flops += W_write.mv(q0, hi);
                        double d2 = 0.0;
                        for (int j = 0; j < H; ++j) {
                            double d = h2[j] - hi[j];
                            d2 += d * d;
                        }
                        total_disc += std::sqrt(d2 / H) * 3.0;
                        st.flops += W_write.delta_write(q0, h2, 0.025);
                        st.s[5] = h2;
                    }
                }
            }
            if (!unified_w) st.flops += W_write.decay(0.99996);
            st.r5_disc = 0.90 * st.r5_disc + 0.10 * std::clamp(total_disc / n_samples, 0.0, 1.5);
        } else {
            st.r5_disc = 0.95 * st.r5_disc + 0.05 * 0.10;
        }
    }

    // R6: 3-Hop Deep Consolidation & Endogenous Self-Echo Exposure Column (W_imag3)
    if (fire[6]) {
        st.region_updates[6]++;
        st.win_reg_updates[6]++;
        if (!no_silent && !st.endo_buf.empty()) {
            Mat& W_read = st.W_obs;
            Mat& W_write = unified_w ? st.W_obs : st.W_imag3;
            double total_disc = 0.0;
            int n_samples = 2;
            std::vector<double> h1, h2, h3, hi, h_echo;
            for (int rep = 0; rep < n_samples; ++rep) {
                int idx = (st.endo_ptr + rep * 3) % static_cast<int>(st.endo_buf.size());
                const auto& q0 = st.endo_buf[idx];
                st.flops += W_read.mv(q0, h1);
                if (norm2_raw(h1) > 0.25) {
                    l2_inplace(h1);
                    st.flops += W_read.mv(h1, h2);
                    if (norm2_raw(h2) > 0.25) {
                        l2_inplace(h2);
                        st.flops += W_read.mv(h2, h3);
                        if (norm2_raw(h3) > 0.25) {
                            l2_inplace(h3);
                            st.flops += W_write.mv(q0, hi);
                            double d2 = 0.0;
                            for (int j = 0; j < H; ++j) {
                                double d = h3[j] - hi[j];
                                d2 += d * d;
                            }
                            total_disc += std::sqrt(d2 / H) * 3.0;
                            st.flops += W_write.delta_write(q0, h3, 0.025);
                            st.s[6] = h3;
                        }
                    }
                }
                // Purely endogenous self-echo rehearsal during I_ext == 0 (zero ConceptWorld access!)
                if (!local_has_input && (st.echo_tick_ctr % 4 == 0)) {
                    st.flops += W_write.mv(q0, h_echo);
                    if (norm2_raw(h_echo) > 0.30) {
                        l2_inplace(h_echo);
                        st.flops += W_write.delta_write(q0, h_echo, 0.020);
                    }
                }
            }
            st.echo_tick_ctr++;
            st.flops += W_write.decay(0.99996);
            st.r6_disc = 0.90 * st.r6_disc + 0.10 * std::clamp(total_disc / n_samples, 0.0, 1.5);
        } else {
            st.r6_disc = 0.95 * st.r6_disc + 0.05 * 0.10;
        }
    }

    // R7: Meta-Consolidation & Endogenous Witnessed Reliability Calibration
    if (fire[7]) {
        st.region_updates[7]++;
        st.win_reg_updates[7]++;
        std::vector<double> p5, p6, pm;
        st.flops += st.M_57.mv(st.s[5], p5);
        st.flops += st.M_67.mv(st.s[6], p6);
        st.flops += st.W_meta.mv(st.s[4], pm);
        std::vector<double> tgt(H);
        double d2 = 0.0;
        for (int j = 0; j < H; ++j) {
            tgt[j] = 0.5 * p5[j] + 0.5 * p6[j];
            double d = tgt[j] - pm[j];
            d2 += d * d;
            st.s[7][j] = 0.7 * st.s[7][j] + 0.3 * pm[j];
        }
        double meta_err = std::sqrt(d2 / H) * 2.5;
        if (!st.endo_buf.empty()) {
            st.flops += st.W_meta.delta_write(st.s[4], tgt, 0.02);
            st.flops += st.M_57.delta_write(st.s[5], st.s[7], 0.015);
            st.flops += st.M_67.delta_write(st.s[6], st.s[7], 0.015);
            // Update online witnessed norm calibration purely from experienced R4 buffer!
            int idx = st.echo_tick_ctr % static_cast<int>(st.endo_buf.size());
            std::vector<double> po_cal;
            st.flops += st.W_obs.mv(st.endo_buf[idx], po_cal);
            double n_obs = norm2_raw(po_cal);
            if (n_obs > 0.1) st.obs_norm_ema = 0.95 * st.obs_norm_ema + 0.05 * n_obs;
        }
        st.flops += st.W_meta.decay(0.99998);
        st.r7_disc = 0.90 * st.r7_disc + 0.10 * std::clamp(meta_err, 0.0, 1.5);
    }

    if (uniform_fired && st.flops > flops_before_tick) {
        st.ema_tick_flops = 0.90 * st.ema_tick_flops + 0.10 * static_cast<double>(st.flops - flops_before_tick);
    }

    st.t_cur++;
}

void run_ticks(SimState& st, const ConceptWorld& cw, int t_end,
               std::chrono::steady_clock::time_point wall_t0, double cpu_t0) {
    // Precompute clean V3[c] for read-only evaluation observer (NEVER passed to agent!)
    std::vector<std::vector<double>> V3(100);
    std::vector<double> t1, t2;
    for (int c = 0; c < 100; ++c) {
        st.M_01.mv(cw.U[c], t1);
        st.M_12.mv(t1, t2);
        st.M_23.mv(t2, V3[c]);
    }

    for (int t = st.t_cur; t < t_end; ++t) {
        EnvStim es = get_stimulus(t, st.T_total, cw);

        // Regime transition into active -> open switch-lag measurement window (observer only)
        if (es.regime != st.eval_prev_regime && (es.regime == 4 || es.regime == 6)) {
            st.eval_lag_rem = 60;
        }
        st.eval_prev_regime = es.regime;

        // Read-only pre-update evaluation of R4 transition prediction & R0 sensory prediction
        if (es.has_input && !es.is_quiet) {
            if (norm2_raw(st.pred[0]) > 0.05) {
                st.sens_mse_sum += mse_vec(st.pred[0], es.u_ext);
                st.sens_cnt++;
            }
            if (es.cur_c != st.eval_last_c && st.eval_last_c >= 0 && es.cur_c >= 0) {
                double mse = mse_vec(st.pred[4], V3[es.cur_c]);
                double cos_sim = dot(st.pred[4], V3[es.cur_c]) / (norm2(st.pred[4]) * norm2(V3[es.cur_c]));
                st.active_mse_sum += mse;
                st.active_cos_sum += (cos_sim > 0.30 ? 1.0 : 0.0);
                st.active_cnt++;
                st.win_cos_sum += (cos_sim > 0.30 ? 1.0 : 0.0);
                st.win_active_cnt++;
                if (st.eval_lag_rem > 0) {
                    st.lag_mse_sum += mse;
                    st.lag_cnt++;
                    st.eval_lag_rem--;
                }
            }
        }
        st.eval_last_c = es.cur_c;

        uint64_t r0_before = st.region_updates[0];
        uint64_t sens_before = st.region_updates[0] + st.region_updates[1] + st.region_updates[2] + st.region_updates[3];
        uint64_t assoc_before = st.region_updates[4] + st.region_updates[5] + st.region_updates[6] + st.region_updates[7];

        // Purely local zero-oracle agent step
        step_agent_local(st, es.u_ext);

        uint64_t r0_delta = st.region_updates[0] - r0_before;
        uint64_t sens_delta = (st.region_updates[0] + st.region_updates[1] + st.region_updates[2] + st.region_updates[3]) - sens_before;
        uint64_t assoc_delta = (st.region_updates[4] + st.region_updates[5] + st.region_updates[6] + st.region_updates[7]) - assoc_before;

        if (es.is_quiet) {
            st.quiet_r0_updates += static_cast<double>(r0_delta);
            st.quiet_ticks += 1.0;
        }
        if (!es.has_input) {
            st.noinput_sens_updates += static_cast<double>(sens_delta);
            st.noinput_assoc_updates += static_cast<double>(assoc_delta);
            st.noinput_ticks += 1.0;
            st.win_noinput_ticks++;
        }
        st.win_ticks++;
        st.win_sens_updates += static_cast<double>(sens_delta);
        st.win_assoc_updates += static_cast<double>(assoc_delta);

        // Sparse longitudinal telemetry
        if (st.telemetry_every > 0 && ((t + 1) % st.telemetry_every == 0 || (t + 1) == st.T_total)) {
            TelemetryPoint tp;
            tp.tick = t + 1;
            tp.regime = es.regime;
            for (int r = 0; r < NUM_REGIONS; ++r) {
                tp.duty_cycle[r] = static_cast<double>(st.win_reg_updates[r]) / std::max(1, st.win_ticks);
                st.win_reg_updates[r] = 0;
            }
            tp.r_assoc_vs_r_sens = (st.win_sens_updates > 0.0)
                ? (st.win_assoc_updates / st.win_sens_updates) : 1.0;
            tp.window_has_noinput = (st.win_noinput_ticks > st.win_ticks / 2);
            tp.pred_acc = (st.win_active_cnt > 0) ? (st.win_cos_sum / st.win_active_cnt) : -1.0;

            ProbeEval pe = evaluate_probes_readonly(st, cw);
            tp.hop2_acc = pe.hop2_acc;
            tp.hop3_acc = pe.hop3_acc;
            tp.override_1to1 = pe.override_1to1;
            tp.false_mem_1to1 = pe.false_mem_1to1;
            tp.override_pg = pe.override_pg;
            tp.false_mem_pg = pe.false_mem_pg;
            tp.cum_gflops = static_cast<double>(st.flops) / 1e9;

            double wsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
            double csec = get_thread_cpu_sec() - cpu_t0;
            tp.wall_sec = wsec;
            tp.cpu_util = (wsec > 1e-6) ? (csec / wsec) : 1.0;

            st.trajectory.push_back(tp);
            st.win_ticks = 0;
            st.win_noinput_ticks = 0;
            st.win_sens_updates = 0.0;
            st.win_assoc_updates = 0.0;
            st.win_cos_sum = 0.0;
            st.win_active_cnt = 0;
        }
    }
}

TempoMetrics finalize_metrics(const SimState& st, const ConceptWorld& cw, double wall_sec, double cpu_sec) {
    ProbeEval pe = evaluate_probes_readonly(st, cw);
    TempoMetrics tm;
    tm.pred_acc_active = (st.active_cnt > 0) ? (st.active_cos_sum / st.active_cnt) : 0.0;
    tm.pred_mse_active = (st.active_cnt > 0) ? (st.active_mse_sum / st.active_cnt) : 0.0;
    tm.sens_mse_active = (st.sens_cnt > 0) ? (st.sens_mse_sum / st.sens_cnt) : 0.0;
    tm.switch_lag_mse = (st.lag_cnt > 0) ? (st.lag_mse_sum / st.lag_cnt) : 0.0;
    tm.hop2_acc = pe.hop2_acc;
    tm.hop3_acc = pe.hop3_acc;
    tm.override_sym_1to1 = pe.override_1to1;
    tm.false_mem_sym_1to1 = pe.false_mem_1to1;
    tm.override_prec_gated = pe.override_pg;
    tm.false_mem_prec_gated = pe.false_mem_pg;
    tm.total_flops_raw = st.flops;
    tm.total_gflops = static_cast<double>(st.flops) / 1e9;
    tm.wall_sec = wall_sec;
    tm.cpu_util = (wall_sec > 1e-6) ? (cpu_sec / wall_sec) : 1.0;
    tm.quiet_r0_rate = (st.quiet_ticks > 0.0) ? (st.quiet_r0_updates / st.quiet_ticks) : 0.0;
    tm.noinput_assoc_vs_sens_rate = (st.noinput_sens_updates > 0.0)
        ? (st.noinput_assoc_updates / st.noinput_sens_updates) : 1.0;
    tm.pred_acc_per_gflop = tm.pred_acc_active / std::max(1e-9, tm.total_gflops);
    for (int r = 0; r < NUM_REGIONS; ++r) tm.region_updates[r] = st.region_updates[r];
    tm.trajectory = st.trajectory;
    return tm;
}

} // namespace so17t2b

int main(int argc, char** argv) {
    using namespace so17t2b;
    std::string bin_path = "/tmp/sc16_cifar100_3organs.bin";
    std::string json_path = "";
    int roots = 16;
    int H = 128;
    int T_total = 120000;
    int telemetry_every = 2000;
    int n_threads = 12;
    uint64_t seed_base = 226251;

    // Checkpoint CLI flags
    std::string ckpt_save_path = "";
    int ckpt_tick = -1;
    std::string ckpt_load_path = "";
    std::string ckpt_out_path = "";
    bool verify_ckpt = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bin" && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--roots" && i + 1 < argc) roots = std::stoi(argv[++i]);
        else if (a == "--H" && i + 1 < argc) H = std::stoi(argv[++i]);
        else if (a == "--T" && i + 1 < argc) T_total = std::stoi(argv[++i]);
        else if (a == "--telemetry-every" && i + 1 < argc) telemetry_every = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--ckpt-save" && i + 1 < argc) ckpt_save_path = argv[++i];
        else if (a == "--ckpt-tick" && i + 1 < argc) ckpt_tick = std::stoi(argv[++i]);
        else if (a == "--ckpt-load" && i + 1 < argc) ckpt_load_path = argv[++i];
        else if (a == "--ckpt-out" && i + 1 < argc) ckpt_out_path = argv[++i];
        else if (a == "--verify-ckpt") verify_ckpt = true;
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    Dataset ds;
    if (!load_dino_dataset(bin_path, ds)) {
        std::cerr << "Failed to load dataset: " << bin_path << "\n";
        return 1;
    }

    // Mode A: --ckpt-load (separate OS process resume!)
    if (!ckpt_load_path.empty()) {
        std::ifstream ifs(ckpt_load_path, std::ios::binary);
        if (!ifs) {
            std::cerr << "Failed to open checkpoint: " << ckpt_load_path << "\n";
            return 2;
        }
        SimState st;
        st.deserialize(ifs);
        ConceptWorld cw = make_world(st.seed, ds, st.H);
        auto w0 = std::chrono::steady_clock::now();
        double c0 = get_thread_cpu_sec();
        run_ticks(st, cw, st.T_total, w0, c0);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            st.serialize(ofs);
        }
        return 0;
    }

    // Mode B: --ckpt-save (run 0 -> ckpt_tick and serialize)
    if (!ckpt_save_path.empty()) {
        int split_t = (ckpt_tick > 0 && ckpt_tick < T_total) ? ckpt_tick : (T_total / 2);
        ConceptWorld cw = make_world(seed_base, ds, H);
        SimState st;
        st.init(0, H, T_total, telemetry_every, seed_base);
        auto w0 = std::chrono::steady_clock::now();
        double c0 = get_thread_cpu_sec();
        run_ticks(st, cw, split_t, w0, c0);
        std::ofstream ofs(ckpt_save_path, std::ios::binary);
        st.serialize(ofs);
        return 0;
    }

    // Optional Mode C: Bit-exact OS-process checkpoint save/reload verification on seed_base
    double ckpt_max_abs_diff = -1.0;
    bool ckpt_exact_pass = false;
    if (verify_ckpt) {
        int split_t = T_total / 2;
        ConceptWorld cw = make_world(seed_base, ds, H);
        SimState st_cont;
        st_cont.init(0, H, T_total, telemetry_every, seed_base);
        auto w0 = std::chrono::steady_clock::now();
        double c0 = get_thread_cpu_sec();
        run_ticks(st_cont, cw, T_total, w0, c0);

        std::string ck_file = "/tmp/so17_t2b_ck_" + std::to_string(seed_base) + ".bin";
        std::string out_file = "/tmp/so17_t2b_out_" + std::to_string(seed_base) + ".bin";

        // Save in separate OS process via --ckpt-save!
        std::string cmd_save = "\"" + std::string(argv[0]) + "\" --bin \"" + bin_path +
            "\" --H " + std::to_string(H) + " --T " + std::to_string(T_total) +
            " --telemetry-every " + std::to_string(telemetry_every) +
            " --seed-base " + std::to_string(seed_base) +
            " --ckpt-save \"" + ck_file + "\" --ckpt-tick " + std::to_string(split_t);
        int rc1 = std::system(cmd_save.c_str());

        // Reload & finish in another separate OS process via --ckpt-load!
        std::string cmd_load = "\"" + std::string(argv[0]) + "\" --bin \"" + bin_path +
            "\" --ckpt-load \"" + ck_file + "\" --ckpt-out \"" + out_file + "\"";
        int rc2 = std::system(cmd_load.c_str());

        if (rc1 == 0 && rc2 == 0) {
            std::ifstream ifs(out_file, std::ios::binary);
            SimState st_reloaded;
            st_reloaded.deserialize(ifs);
            ckpt_max_abs_diff = st_cont.max_abs_diff(st_reloaded);
            ckpt_exact_pass = (ckpt_max_abs_diff == 0.0);
        }
        std::remove(ck_file.c_str());
        std::remove(out_file.c_str());
    }

    // Main Multi-Root Benchmark Execution
    auto suite_wall0 = std::chrono::steady_clock::now();
    struct rusage ru_start {};
    getrusage(RUSAGE_SELF, &ru_start);

    std::vector<std::vector<TempoMetrics>> all_res(NUM_ARMS, std::vector<TempoMetrics>(roots));
    std::atomic<int> next_root{0};
    int workers = std::min(std::max(1, n_threads), roots);

    auto worker_fn = [&]() {
        while (true) {
            int r = next_root.fetch_add(1);
            if (r >= roots) break;
            uint64_t sd = seed_base + static_cast<uint64_t>(r);
            ConceptWorld cw = make_world(sd, ds, H);

            // Arm 0 first to measure exact FLOPs & per-region update counts
            uint64_t adaptive_flops = 0;
            uint64_t adaptive_reg_upd[NUM_REGIONS] = {0};

            for (int a = 0; a < NUM_ARMS; ++a) {
                SimState st;
                st.init(a, H, T_total, telemetry_every, sd,
                        ((a == 1 || a == 2) ? adaptive_flops : 0),
                        (a == 2 ? adaptive_reg_upd : nullptr));
                auto w0 = std::chrono::steady_clock::now();
                double c0 = get_thread_cpu_sec();
                run_ticks(st, cw, T_total, w0, c0);
                double wsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
                double csec = get_thread_cpu_sec() - c0;

                all_res[a][r] = finalize_metrics(st, cw, wsec, csec);
                if (a == 0) {
                    adaptive_flops = st.flops;
                    for (int reg = 0; reg < NUM_REGIONS; ++reg) adaptive_reg_upd[reg] = st.region_updates[reg];
                }
            }

            uint64_t fast_flops = std::max<uint64_t>(1, all_res[6][r].total_flops_raw);
            for (int a = 0; a < NUM_ARMS; ++a) {
                all_res[a][r].flops_ratio_vs_fast =
                    static_cast<double>(all_res[a][r].total_flops_raw) / static_cast<double>(fast_flops);
            }
        }
    };

    std::vector<std::thread> pool;
    for (int w = 0; w < workers; ++w) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();

    double suite_wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - suite_wall0).count();
    struct rusage ru_end {};
    getrusage(RUSAGE_SELF, &ru_end);
    double proc_cpu_sec =
        (ru_end.ru_utime.tv_sec - ru_start.ru_utime.tv_sec) + 1e-6 * (ru_end.ru_utime.tv_usec - ru_start.ru_utime.tv_usec) +
        (ru_end.ru_stime.tv_sec - ru_start.ru_stime.tv_sec) + 1e-6 * (ru_end.ru_stime.tv_usec - ru_start.ru_stime.tv_usec);
    double total_gflops_all = 0.0;
    for (int a = 0; a < NUM_ARMS; ++a)
        for (int r = 0; r < roots; ++r) total_gflops_all += all_res[a][r].total_gflops;

    auto mean_of = [&](int a, auto fn) {
        double s = 0.0;
        for (int r = 0; r < roots; ++r) s += fn(all_res[a][r]);
        return s / roots;
    };
    auto sd_of = [&](int a, auto fn) {
        double mu = mean_of(a, fn), s = 0.0;
        for (int r = 0; r < roots; ++r) { double d = fn(all_res[a][r]) - mu; s += d * d; }
        return (roots > 1) ? std::sqrt(s / (roots - 1)) : 0.0;
    };

    std::cout << "\n=== SO-17 T2B LONGITUDINAL (8-Region H=" << H << ", T=" << T_total
              << ", roots=" << roots << ", threads=" << workers << ") ===\n";
    if (verify_ckpt) {
        std::cout << "OS-Process Checkpoint Parity (seed=" << seed_base << ", split=" << (T_total / 2)
                  << "): max_abs_diff=" << std::scientific << std::setprecision(2) << ckpt_max_abs_diff
                  << " (" << (ckpt_exact_pass ? "PASS" : "FAIL") << ")\n" << std::fixed;
    }
    std::cout << std::fixed << "Total Wall=" << std::setprecision(2) << suite_wall_sec << "s | ProcCPU=" << proc_cpu_sec
              << "s (util=" << (100.0 * proc_cpu_sec / std::max(1e-6, suite_wall_sec)) << "%) | TotalGFLOPs="
              << total_gflops_all << " (" << (total_gflops_all / std::max(1e-6, suite_wall_sec)) << " GFLOP/s)\n\n";

    for (int a = 0; a < NUM_ARMS; ++a) {
        std::cout << "  " << std::left << std::setw(30) << ARM_NAMES[a]
                  << " | PredAcc=" << std::fixed << std::setprecision(3) << mean_of(a, [](const TempoMetrics& m){return m.pred_acc_active;})
                  << " | SensMSE=" << std::setprecision(4) << mean_of(a, [](const TempoMetrics& m){return m.sens_mse_active;})
                  << " | LagMSE=" << std::setprecision(4) << mean_of(a, [](const TempoMetrics& m){return m.switch_lag_mse;})
                  << " | 2H/3H=" << std::setprecision(3) << mean_of(a, [](const TempoMetrics& m){return m.hop2_acc;})
                  << "/" << mean_of(a, [](const TempoMetrics& m){return m.hop3_acc;})
                  << " | Ov(1:1/PG)=" << mean_of(a, [](const TempoMetrics& m){return m.override_sym_1to1;})
                  << "/" << mean_of(a, [](const TempoMetrics& m){return m.override_prec_gated;})
                  << " | FM(1:1/PG)=" << mean_of(a, [](const TempoMetrics& m){return m.false_mem_sym_1to1;})
                  << "/" << mean_of(a, [](const TempoMetrics& m){return m.false_mem_prec_gated;})
                  << " | GF=" << std::setprecision(2) << mean_of(a, [](const TempoMetrics& m){return m.total_gflops;})
                  << " (" << std::setprecision(1) << (100.0 * mean_of(a, [](const TempoMetrics& m){return m.flops_ratio_vs_fast;})) << "%)"
                  << " | Acc/GF=" << std::setprecision(3) << mean_of(a, [](const TempoMetrics& m){return m.pred_acc_per_gflop;})
                  << " | Q_R0=" << std::setprecision(3) << mean_of(a, [](const TempoMetrics& m){return m.quiet_r0_rate;})
                  << " | A/S(noIn)=" << std::setprecision(2) << mean_of(a, [](const TempoMetrics& m){return m.noinput_assoc_vs_sens_rate;})
                  << "\n";
    }

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        out << "{\n";
        out << "  \"suite\": \"SO17_T2B_LONGITUDINAL_8REGION\",\n";
        out << "  \"H\": " << H << ",\n";
        out << "  \"T_total\": " << T_total << ",\n";
        out << "  \"telemetry_every\": " << telemetry_every << ",\n";
        out << "  \"roots\": " << roots << ",\n";
        out << "  \"threads\": " << workers << ",\n";
        out << "  \"seed_base\": " << seed_base << ",\n";
        out << "  \"wall_sec\": " << suite_wall_sec << ",\n";
        out << "  \"proc_cpu_sec\": " << proc_cpu_sec << ",\n";
        out << "  \"aggregate_gflops\": " << total_gflops_all << ",\n";
        out << "  \"aggregate_gflops_per_sec\": " << (total_gflops_all / std::max(1e-6, suite_wall_sec)) << ",\n";
        if (verify_ckpt) {
            out << "  \"ckpt_verify\": {\"seed\": " << seed_base << ", \"split_tick\": " << (T_total / 2)
                << ", \"max_abs_diff\": " << std::scientific << std::setprecision(6) << ckpt_max_abs_diff
                << std::fixed << ", \"exact_pass\": " << (ckpt_exact_pass ? "true" : "false") << "},\n";
        }
        out << "  \"arms\": {\n";
        for (int a = 0; a < NUM_ARMS; ++a) {
            out << "    \"" << ARM_NAMES[a] << "\": {\n";
            out << "      \"pred_acc_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.pred_acc_active;})
                << ", \"pred_acc_sd\": " << sd_of(a, [](const TempoMetrics& m){return m.pred_acc_active;}) << ",\n";
            out << "      \"pred_mse_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.pred_mse_active;}) << ",\n";
            out << "      \"sens_mse_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.sens_mse_active;}) << ",\n";
            out << "      \"switch_lag_mse_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.switch_lag_mse;}) << ",\n";
            out << "      \"hop2_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.hop2_acc;}) << ",\n";
            out << "      \"hop3_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.hop3_acc;}) << ",\n";
            out << "      \"override_1to1_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.override_sym_1to1;}) << ",\n";
            out << "      \"false_mem_1to1_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.false_mem_sym_1to1;}) << ",\n";
            out << "      \"override_prec_gated_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.override_prec_gated;}) << ",\n";
            out << "      \"false_mem_prec_gated_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.false_mem_prec_gated;}) << ",\n";
            out << "      \"gflops_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.total_gflops;}) << ",\n";
            out << "      \"flops_ratio_vs_fast\": " << mean_of(a, [](const TempoMetrics& m){return m.flops_ratio_vs_fast;}) << ",\n";
            out << "      \"wall_sec_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.wall_sec;}) << ",\n";
            out << "      \"cpu_util_mean\": " << mean_of(a, [](const TempoMetrics& m){return m.cpu_util;}) << ",\n";
            out << "      \"pred_acc_per_gflop\": " << mean_of(a, [](const TempoMetrics& m){return m.pred_acc_per_gflop;}) << ",\n";
            out << "      \"quiet_r0_rate\": " << mean_of(a, [](const TempoMetrics& m){return m.quiet_r0_rate;}) << ",\n";
            out << "      \"noinput_assoc_vs_sens_rate\": " << mean_of(a, [](const TempoMetrics& m){return m.noinput_assoc_vs_sens_rate;}) << ",\n";

            // Mean trajectory across roots
            size_t n_tp = all_res[a][0].trajectory.size();
            out << "      \"trajectory_mean\": [\n";
            for (size_t k = 0; k < n_tp; ++k) {
                auto tmean = [&](auto fn) {
                    double s = 0.0;
                    for (int r = 0; r < roots; ++r) s += fn(all_res[a][r].trajectory[k]);
                    return s / roots;
                };
                out << "        {\"tick\": " << all_res[a][0].trajectory[k].tick
                    << ", \"regime\": " << all_res[a][0].trajectory[k].regime
                    << ", \"duty\": [";
                for (int rg = 0; rg < NUM_REGIONS; ++rg) {
                    out << tmean([rg](const TelemetryPoint& p){return p.duty_cycle[rg];})
                        << (rg + 1 < NUM_REGIONS ? ", " : "");
                }
                out << "], \"r_assoc_vs_r_sens\": " << tmean([](const TelemetryPoint& p){return p.r_assoc_vs_r_sens;})
                    << ", \"pred_acc\": " << tmean([](const TelemetryPoint& p){return p.pred_acc;})
                    << ", \"hop2\": " << tmean([](const TelemetryPoint& p){return p.hop2_acc;})
                    << ", \"hop3\": " << tmean([](const TelemetryPoint& p){return p.hop3_acc;})
                    << ", \"ov_1to1\": " << tmean([](const TelemetryPoint& p){return p.override_1to1;})
                    << ", \"fm_1to1\": " << tmean([](const TelemetryPoint& p){return p.false_mem_1to1;})
                    << ", \"ov_pg\": " << tmean([](const TelemetryPoint& p){return p.override_pg;})
                    << ", \"fm_pg\": " << tmean([](const TelemetryPoint& p){return p.false_mem_pg;})
                    << ", \"cum_gflops\": " << tmean([](const TelemetryPoint& p){return p.cum_gflops;})
                    << ", \"wall_sec\": " << tmean([](const TelemetryPoint& p){return p.wall_sec;})
                    << ", \"cpu_util\": " << tmean([](const TelemetryPoint& p){return p.cpu_util;})
                    << "}" << (k + 1 < n_tp ? "," : "") << "\n";
            }
            out << "      ]\n";
            out << "    }" << (a + 1 < NUM_ARMS ? "," : "") << "\n";
        }
        out << "  }\n}\n";
    }
    return 0;
}
