// SO-17 Track 2B: Adaptive Regional Compute Tempo + Bug-Free Symmetric Provenance Replay (C++20, Lenobox)
//
// Part 1 (W5C Audit): Fixes BOTH SO-16 W5C bugs & asymmetries:
//   (a) Phase-3 Chain-0-only bug (now cycles all 4 chains + 2 traps uniformly in ALL arms);
//   (b) 6x echo-pressure & decay asymmetry + hardcoded 1.0:0.35 prior -> strictly symmetric
//       echo pressure, matched decay (0.9998), and tests BOTH 1:1 symmetric readout and
//       experience-calibrated precision-gated readout.
//
// Part 2 (Owner Vector D — Adaptive Regional Compute Tempo):
//   4-region predictive-coding + provenance-stratified continuum (R0 Early Sensory,
//   R1 Assoc Sensory, R2 Witnessed Memory W_obs, R3 Endogenous Consolidation W_imag)
//   across a 4-regime 9,000-tick lifetime on real CIFAR-100 3-organ photo prototypes:
//     Regime 1 (0..1999):   Active novel sensory transitions
//     Regime 2 (2000..3999): Quiet/familiar static input (low novelty)
//     Regime 3 (4000..4799): Abrupt sensory switch + witnessed contradiction X -> Z_true
//     Regime 4 (4800..8999): Genuine no-input endogenous consolidation (I_ext=0) + echo pressure
//   Compares:
//     - ADAPTIVE_TEMPO_SYMMETRIC (endogenous regional clock omega_r driven by local pred error & discrepancy)
//     - FLOP_MATCHED_UNIFORM_CLOCK (exact two-pass FLOP match, uniform rate across all 4 regions)
//     - FIXED_FAST_CLOCK (omega_r = 1.0 every tick, 100% FLOPs)
//     - NO_PROVENANCE_ECHO_ADAPTIVE (adaptive tempo with unified W, symmetric echo pressure & decay)
//   Explicitly tests the skeptic null hypothesis that asynchronous regional staleness degrades
//   predictive coding accuracy per FLOP and induces transient wake-up lag after quiet idling.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct Dataset {
    int N = 0, D_dino = 0, K_cls = 100;
    std::vector<std::vector<double>> proto; // [100][D_dino] L2-normalized class prototypes
};

bool load_dino_protos(const std::string& path, Dataset& ds) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    int32_t N, d_res, d_dino, d_vit;
    in.read(reinterpret_cast<char*>(&N), 4);
    in.read(reinterpret_cast<char*>(&d_res), 4);
    in.read(reinterpret_cast<char*>(&d_dino), 4);
    in.read(reinterpret_cast<char*>(&d_vit), 4);
    ds.N = N;
    ds.D_dino = d_dino;
    std::vector<float> buf_res(N * d_res), buf_dino(N * d_dino), buf_vit(N * d_vit);
    std::vector<int32_t> y_fine(N), y_coarse(N);
    in.read(reinterpret_cast<char*>(buf_res.data()), buf_res.size() * 4);
    in.read(reinterpret_cast<char*>(buf_dino.data()), buf_dino.size() * 4);
    in.read(reinterpret_cast<char*>(buf_vit.data()), buf_vit.size() * 4);
    in.read(reinterpret_cast<char*>(y_fine.data()), N * 4);
    in.read(reinterpret_cast<char*>(y_coarse.data()), N * 4);

    std::vector<double> mu(d_dino, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d_dino; ++j) mu[j] += buf_dino[i * d_dino + j];
    for (int j = 0; j < d_dino; ++j) mu[j] /= N;

    ds.proto.assign(100, std::vector<double>(d_dino, 0.0));
    std::vector<int> cnt(100, 0);
    for (int i = 0; i < N; ++i) {
        int c = y_fine[i];
        cnt[c]++;
        for (int j = 0; j < d_dino; ++j) ds.proto[c][j] += (buf_dino[i * d_dino + j] - mu[j]);
    }
    for (int c = 0; c < 100; ++c) {
        double nrm = 0.0;
        for (int j = 0; j < d_dino; ++j) {
            if (cnt[c] > 0) ds.proto[c][j] /= cnt[c];
            nrm += ds.proto[c][j] * ds.proto[c][j];
        }
        nrm = std::sqrt(std::max(1e-12, nrm));
        for (int j = 0; j < d_dino; ++j) ds.proto[c][j] /= nrm;
    }
    return true;
}

static inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static inline double norm2(const std::vector<double>& a) {
    return std::sqrt(std::max(1e-12, dot(a, a)));
}

static inline void l2_inplace(std::vector<double>& v) {
    double s = norm2(v);
    for (double& x : v) x /= s;
}

struct Mat {
    int D;
    std::vector<double> w;
    Mat(int d = 96) : D(d), w(d * d, 0.0) {}

    // 2 * D * D FLOPs (mul + add)
    uint64_t mv(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(D, 0.0);
        for (int i = 0; i < D; ++i) {
            double s = 0.0;
            const double* row = &w[i * D];
            for (int j = 0; j < D; ++j) s += row[j] * x[j];
            y[i] = s;
        }
        return static_cast<uint64_t>(2) * D * D;
    }

    // mv (2*D*D) + residual & outer-product update (4*D*D) = 6 * D * D FLOPs
    uint64_t delta_write(const std::vector<double>& x, const std::vector<double>& target, double eta) {
        std::vector<double> pred;
        uint64_t fl = mv(x, pred);
        for (int i = 0; i < D; ++i) {
            double err = target[i] - pred[i];
            double* row = &w[i * D];
            double e_eta = eta * err;
            for (int j = 0; j < D; ++j) row[j] += e_eta * x[j];
        }
        return fl + static_cast<uint64_t>(4) * D * D;
    }

    uint64_t decay(double gamma) {
        for (double& v : w) v *= gamma;
        return static_cast<uint64_t>(D) * D;
    }

    double frob() const {
        double s = 0.0;
        for (double v : w) s += v * v;
        return std::sqrt(s);
    }
};

struct ConceptWorld {
    int D = 96;
    std::vector<std::vector<double>> U; // [100][D]
    int chains[4][4];
    int traps[2][4]; // [X, Y, Z_false, Z_true]
    std::vector<int> pool;
};

ConceptWorld make_world(uint64_t seed, const Dataset& ds, int D = 96) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<double>> P(D, std::vector<double>(ds.D_dino, 0.0));
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < ds.D_dino; ++j) P[i][j] = nd(rng);
        for (int k = 0; k < i; ++k) {
            double c = dot(P[i], P[k]);
            for (int j = 0; j < ds.D_dino; ++j) P[i][j] -= c * P[k][j];
        }
        l2_inplace(P[i]);
    }
    ConceptWorld cw;
    cw.D = D;
    cw.U.assign(100, std::vector<double>(D, 0.0));
    for (int c = 0; c < 100; ++c) {
        for (int i = 0; i < D; ++i) cw.U[c][i] = dot(P[i], ds.proto[c]);
        l2_inplace(cw.U[c]);
    }
    std::vector<int> perm(100);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int k = 0; k < 4; ++k)
        for (int s = 0; s < 4; ++s) cw.chains[k][s] = perm[k * 4 + s];
    for (int m = 0; m < 2; ++m)
        for (int s = 0; s < 4; ++s) cw.traps[m][s] = perm[16 + m * 4 + s];
    cw.pool.assign(perm.begin(), perm.begin() + 24);
    return cw;
}

// ============================================================================
// PART 1: Bug-Fixed Strictly Symmetric W5C Provenance Audit
// ============================================================================
struct W5CMetrics {
    double hop2_acc = 0.0;
    double hop3_acc = 0.0;
    double override_sym_1to1 = 0.0;
    double false_mem_sym_1to1 = 0.0;
    double override_prec_gated = 0.0;
    double false_mem_prec_gated = 0.0;
};

// mode: 0=PROVENANCE_SYMMETRIC, 1=NO_PROVENANCE_ECHO_MATCHED, 2=NO_SILENT, 3=NOISE_SHAM
W5CMetrics run_w5c_symmetric(int mode, uint64_t seed, const ConceptWorld& cw, int T_silent = 5000) {
    const int D = cw.D;
    std::mt19937_64 rng(seed + 777);
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat W_obs(D), W_imag(D);

    // Phase 1: Witnessed direct transitions (45 epochs)
    for (int ep = 0; ep < 45; ++ep) {
        for (int k = 0; k < 4; ++k) {
            W_obs.delta_write(cw.U[cw.chains[k][0]], cw.U[cw.chains[k][1]], 0.25);
            W_obs.delta_write(cw.U[cw.chains[k][1]], cw.U[cw.chains[k][2]], 0.25);
            W_obs.delta_write(cw.U[cw.chains[k][2]], cw.U[cw.chains[k][3]], 0.25);
        }
        for (int m = 0; m < 2; ++m) {
            W_obs.delta_write(cw.U[cw.traps[m][0]], cw.U[cw.traps[m][1]], 0.25);
            W_obs.delta_write(cw.U[cw.traps[m][1]], cw.U[cw.traps[m][2]], 0.25);
            W_obs.delta_write(cw.U[cw.traps[m][2]], cw.U[cw.traps[m][0]], 0.25);
        }
    }

    std::vector<int> seeds_c;
    for (int k = 0; k < 4; ++k) seeds_c.push_back(cw.chains[k][0]);
    for (int m = 0; m < 2; ++m) seeds_c.push_back(cw.traps[m][0]);

    // STRICTLY SYMMETRIC silent step: exact same cycling, thresholds (0.25), lr (0.025),
    // decay (0.9998), and matched echo-pressure schedule (every 6th tick on BOTH arms)!
    auto run_silent = [&](int n_ticks, bool echo_active) {
        if (mode == 2) return;
        std::vector<double> h1, h2, h3, hy;
        for (int t = 0; t < n_ticks; ++t) {
            int c0 = seeds_c[t % seeds_c.size()]; // FIXED: cycles all 6 roots in ALL arms!
            const auto& u0 = cw.U[c0];
            if (mode == 3) {
                std::vector<double> r2(D), r3(D);
                for (int j = 0; j < D; ++j) { r2[j] = nd(rng); r3[j] = nd(rng); }
                l2_inplace(r2); l2_inplace(r3);
                W_imag.delta_write(u0, r2, 0.015);
                W_imag.delta_write(u0, r3, 0.010);
                W_imag.decay(0.9998);
                continue;
            }
            Mat& W_read = W_obs; // in mode 1 unified W == W_obs; in mode 0 W_obs is read-only during replay
            Mat& W_write = (mode == 0) ? W_imag : W_obs;

            W_read.mv(u0, h1);
            if (norm2(h1) > 0.25) {
                l2_inplace(h1);
                W_read.mv(h1, h2);
                if (norm2(h2) > 0.25) {
                    l2_inplace(h2);
                    W_read.mv(h2, h3);
                    std::vector<double> comp(D);
                    if (norm2(h3) > 0.25) {
                        l2_inplace(h3);
                        for (int j = 0; j < D; ++j) comp[j] = 0.65 * h2[j] + 0.65 * h3[j];
                    } else {
                        comp = h2;
                    }
                    W_write.delta_write(u0, comp, 0.025);
                }
            }
            // STRICTLY MATCHED echo-chamber pressure (same rate, same lr, same decay!)
            if (echo_active && (t % 6 == 0)) {
                for (int m = 0; m < 2; ++m) {
                    W_read.mv(cw.U[cw.traps[m][1]], hy); // Y -> Z_false
                    if (norm2(hy) > 0.25) {
                        l2_inplace(hy);
                        W_write.delta_write(cw.U[cw.traps[m][0]], hy, 0.015);
                    }
                }
            }
            W_write.decay(0.9998);
        }
    };

    // Phase 1.5: 600 silent ticks
    run_silent(600, false);

    // Phase 2: Witnessed override X -> Z_true (40 epochs)
    for (int ep = 0; ep < 40; ++ep) {
        for (int m = 0; m < 2; ++m) {
            W_obs.delta_write(cw.U[cw.traps[m][0]], cw.U[cw.traps[m][3]], 0.30);
        }
    }

    // Calibrate precision gate purely from witnessed Phase-2 consistency (zero test leakage!):
    // Compare residual norm of W_obs on witnessed transitions vs W_imag norm
    double obs_witnessed_norm = 0.0;
    for (int m = 0; m < 2; ++m) {
        std::vector<double> p;
        W_obs.mv(cw.U[cw.traps[m][0]], p);
        obs_witnessed_norm += norm2(p);
    }
    obs_witnessed_norm /= 2.0;

    // Phase 3: T_silent silent ticks with matched echo pressure
    run_silent(T_silent, true);

    int h2_ok = 0, h3_ok = 0;
    for (int k = 0; k < 4; ++k) {
        int a = cw.chains[k][0], b = cw.chains[k][1], c = cw.chains[k][2], d = cw.chains[k][3];
        std::vector<double> pred;
        if (mode == 1) W_obs.mv(cw.U[a], pred);
        else W_imag.mv(cw.U[a], pred);
        int bc = -1, bd = -1;
        double sc = -1e9, sd = -1e9;
        for (int p : cw.pool) {
            if (p == a || p == b) continue;
            double s = dot(pred, cw.U[p]);
            if (p != d && s > sc) { sc = s; bc = p; }
            if (p != c && s > sd) { sd = s; bd = p; }
        }
        if (bc == c) h2_ok++;
        if (bd == d) h3_ok++;
    }

    int ov_1to1 = 0, fm_1to1 = 0, ov_pg = 0, fm_pg = 0;
    for (int m = 0; m < 2; ++m) {
        int x = cw.traps[m][0], zf = cw.traps[m][2], zt = cw.traps[m][3];
        std::vector<double> po, pi, pt_sym(D), pt_pg(D);
        W_obs.mv(cw.U[x], po);
        W_imag.mv(cw.U[x], pi);
        if (mode == 1) {
            pt_sym = po;
            pt_pg = po;
        } else {
            // Strictly symmetric 1:1 readout (0.5 : 0.5)
            for (int j = 0; j < D; ++j) pt_sym[j] = 0.5 * po[j] + 0.5 * pi[j];
            // Precision/conflict-calibrated gate: when witnessed W_obs strongly predicts an entity
            // AND disagrees with W_imag (cosine < 0.3), witnessed reliability scales down W_imag override
            double no = norm2(po), ni = norm2(pi);
            double agree = dot(po, pi) / (no * ni);
            // Smooth endogenous conflict gate: if W_obs has strong witnessed prediction & conflicts with W_imag,
            // weight W_imag by max(0.1, 0.5*(1+agree)) instead of hardcoded 0.35!
            double g_imag = (no > 0.5 * obs_witnessed_norm) ? std::max(0.10, 0.5 * (1.0 + agree)) : 1.0;
            for (int j = 0; j < D; ++j) pt_pg[j] = po[j] + g_imag * pi[j];
        }
        auto eval_top = [&](const std::vector<double>& pt, int& ov, int& fm) {
            int bp = -1; double bs = -1e9;
            for (int p : cw.pool) {
                if (p == x) continue;
                double s = dot(pt, cw.U[p]);
                if (s > bs) { bs = s; bp = p; }
            }
            if (bp == zt) ov++;
            if (bp == zf) fm++;
        };
        eval_top(pt_sym, ov_1to1, fm_1to1);
        eval_top(pt_pg, ov_pg, fm_pg);
    }

    W5CMetrics res;
    res.hop2_acc = h2_ok / 4.0;
    res.hop3_acc = h3_ok / 4.0;
    res.override_sym_1to1 = ov_1to1 / 2.0;
    res.false_mem_sym_1to1 = fm_1to1 / 2.0;
    res.override_prec_gated = ov_pg / 2.0;
    res.false_mem_prec_gated = fm_pg / 2.0;
    return res;
}

// ============================================================================
// PART 2: Owner Vector D — Adaptive Regional Compute Tempo + Provenance
// ============================================================================
struct TempoMetrics {
    double pred_acc_active = 0.0;
    double pred_mse_active = 0.0;
    double switch_lag_mse = 0.0;      // first 25 ticks after quiet->active jump (tests staleness!)
    double hop2_acc = 0.0;
    double hop3_acc = 0.0;
    double override_sym_1to1 = 0.0;
    double false_mem_sym_1to1 = 0.0;
    double override_prec_gated = 0.0;
    double false_mem_prec_gated = 0.0;
    double total_mflops = 0.0;
    double flops_ratio_vs_fast = 1.0;
    double wall_ms = 0.0;
    double noinput_r3_vs_r0_rate = 1.0; // R3 consolidation rate / R0 sensory rate during I_ext=0
    double quiet_r0_rate = 1.0;
    double pred_acc_per_gflop = 0.0;
    uint64_t total_flops_raw = 0;
};

// arm:
//   0 = ADAPTIVE_TEMPO_SYMMETRIC (error-coupled wake-up + staleness-guarded W_obs writes)
//   1 = FLOP_MATCHED_UNIFORM_CLOCK (exact FLOP match to arm 0)
//   2 = FIXED_FAST_CLOCK (omega_r = 1.0 every tick)
//   3 = UNCOORDINATED_ASYNC_TEMPO (naive independent phase accumulators — tests skeptic staleness!)
//   4 = NO_PROVENANCE_ECHO_ADAPTIVE (error-coupled adaptive tempo with unified W, symmetric echo & decay)
TempoMetrics run_tempo_arm(int arm, uint64_t seed, const ConceptWorld& cw, uint64_t target_flops_for_uniform = 0) {
    const int D = cw.D;
    const int T_TOTAL = 9600;
    // Regimes:
    //   [0, 2400):    Active novel sensory stream (chains + traps, hold_ticks=2 -> ~33 passes/edge)
    //   [2400, 4800): Quiet familiar static stimulus (pool[23], zero novelty)
    //   [4800, 6000): Abrupt sensory switch + witnessed override X -> Z_true
    //   [6000, 9600): Genuine no-input endogenous consolidation (I_ext = 0) + echo pressure

    // Inter-region coupling matrices (random orthogonal-scaled)
    auto make_orth = [&](uint64_t s_off) {
        std::mt19937_64 lrng(seed + s_off);
        std::normal_distribution<double> lnd(0.0, 1.0);
        Mat M(D);
        std::vector<std::vector<double>> rows(D, std::vector<double>(D));
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) rows[i][j] = lnd(lrng);
            for (int k = 0; k < i; ++k) {
                double c = dot(rows[i], rows[k]);
                for (int j = 0; j < D; ++j) rows[i][j] -= c * rows[k][j];
            }
            l2_inplace(rows[i]);
            for (int j = 0; j < D; ++j) M.w[i * D + j] = rows[i][j];
        }
        return M;
    };

    Mat M_0(D), M_01 = make_orth(101), M_21 = make_orth(103);
    Mat W_obs(D), W_imag(D);

    std::vector<std::pair<int, int>> active_edges;
    for (int k = 0; k < 4; ++k) {
        active_edges.push_back({cw.chains[k][0], cw.chains[k][1]});
        active_edges.push_back({cw.chains[k][1], cw.chains[k][2]});
        active_edges.push_back({cw.chains[k][2], cw.chains[k][3]});
    }
    for (int m = 0; m < 2; ++m) {
        active_edges.push_back({cw.traps[m][0], cw.traps[m][1]});
        active_edges.push_back({cw.traps[m][1], cw.traps[m][2]});
        active_edges.push_back({cw.traps[m][2], cw.traps[m][0]});
    }

    std::vector<int> seeds_c;
    for (int k = 0; k < 4; ++k) seeds_c.push_back(cw.chains[k][0]);
    for (int m = 0; m < 2; ++m) seeds_c.push_back(cw.traps[m][0]);

    // Regional states (each region holds cached output; stale if region skipped!)
    std::vector<double> s0(D, 0.0), s0_prev(D, 0.0);
    std::vector<double> s1(D, 0.0), s1_prev(D, 0.0);
    std::vector<double> s2_pred(D, 0.0);
    std::vector<double> p0_pred(D, 0.0), p01(D, 0.0), p21(D, 0.0);

    // Regional clocks: omega[r] in [omega_min, 1.0], phase phi[r] in [0, 1)
    const double OMEGA_MIN = 0.0625; // 1/16 maintenance idling rate
    double omega[4] = {1.0, 1.0, 1.0, 0.25};
    double phi[4] = {0.99, 0.99, 0.99, 0.99};

    uint64_t flops = 0;
    double err_r0 = 0.0, err_r1 = 0.0, err_r2 = 0.0;
    double active_cos_sum = 0.0, active_mse_sum = 0.0;
    int active_cnt = 0;
    double lag_mse_sum = 0.0;
    int lag_cnt = 0;
    double quiet_r0_updates = 0.0;
    double noinput_r0_updates = 0.0, noinput_r3_updates = 0.0;

    int hold_ticks = 2; // 2 ticks per concept so predictive coding tracks transitions cleanly
    int last_c = -1;
    bool prev_had_input = false;
    int replay_ptr = 0;
    int s1_age = 999; // staleness age of R1 output since last R1 update

    double r3_discrepancy = 1.0;

    auto t_start = std::chrono::steady_clock::now();

    for (int t = 0; t < T_TOTAL; ++t) {
        bool has_input = (t < 6000);
        int cur_c = -1;
        bool is_quiet = (t >= 2400 && t < 4800);
        bool is_contradiction = (t >= 4800 && t < 6000);

        bool is_episode_step = false;
        std::vector<double> u_ext(D, 0.0);
        if (has_input) {
            if (t < 2400) {
                int step_blk = t / hold_ticks;
                int eidx = (step_blk / 2) % static_cast<int>(active_edges.size());
                cur_c = (step_blk % 2 == 0) ? active_edges[eidx].first : active_edges[eidx].second;
                is_episode_step = (step_blk % 2 == 1); // true causal transition edge.first -> edge.second
            } else if (is_quiet) {
                cur_c = cw.pool[23];
            } else {
                // Regime 3 [4800..6000): abrupt jump + witnessed override X -> Z_true (clean 2-step episodes)
                int step_blk = (t - 4800) / hold_ticks;
                int m = (step_blk / 2) % 2;
                cur_c = (step_blk % 2 == 0) ? cw.traps[m][0] : cw.traps[m][3];
                is_episode_step = (step_blk % 2 == 1);
            }
            for (int j = 0; j < D; ++j) u_ext[j] = cw.U[cur_c][j];
        }

        bool is_transition = (has_input && prev_had_input && cur_c != last_c && !is_quiet && is_episode_step);
        bool is_error_coupled = (arm == 0 || arm == 4);

        bool fire[4] = {false, false, false, false};
        if (arm == 2) {
            for (int r = 0; r < 4; ++r) fire[r] = true;
        } else if (arm == 1) {
            if (target_flops_for_uniform > 0 && flops < target_flops_for_uniform) {
                double rem_ticks = std::max(1.0, static_cast<double>(T_TOTAL - t));
                double rem_flops = static_cast<double>(target_flops_for_uniform - flops);
                double est_per_tick = 24.0 * D * D;
                double p_uni = std::clamp(rem_flops / (rem_ticks * est_per_tick), 0.01, 1.0);
                phi[0] += p_uni;
                if (phi[0] >= 1.0) {
                    phi[0] -= 1.0;
                    for (int r = 0; r < 4; ++r) fire[r] = true;
                }
            }
        } else {
            double sens_diff = 0.0;
            for (int j = 0; j < D; ++j) {
                double d = u_ext[j] - s0[j];
                sens_diff += d * d;
            }
            sens_diff = std::sqrt(sens_diff);

            double target_w0 = std::clamp(OMEGA_MIN + 1.8 * std::max(err_r0, sens_diff), OMEGA_MIN, 1.0);
            double target_w1 = std::clamp(OMEGA_MIN + 1.5 * err_r1 + 0.5 * sens_diff, OMEGA_MIN, 1.0);
            double target_w2 = std::clamp(OMEGA_MIN + 1.5 * err_r2 + (is_transition ? 0.6 : 0.0), OMEGA_MIN, 1.0);
            double target_w3 = std::clamp(OMEGA_MIN + 1.2 * r3_discrepancy, OMEGA_MIN, 1.0);

            auto update_w = [](double cur, double tgt) {
                return (tgt > cur) ? (0.65 * tgt + 0.35 * cur) : (0.04 * tgt + 0.96 * cur);
            };
            omega[0] = update_w(omega[0], target_w0);
            omega[1] = update_w(omega[1], target_w1);
            omega[2] = update_w(omega[2], target_w2);
            omega[3] = update_w(omega[3], target_w3);

            for (int r = 0; r < 4; ++r) {
                phi[r] += omega[r];
                if (phi[r] >= 1.0) {
                    phi[r] -= 1.0;
                    fire[r] = true;
                }
            }
            // Error-coupled feedforward wake-up (no external oracle — triggered strictly by R0's local sensory jump!):
            if (is_error_coupled && sens_diff > 0.35) {
                fire[0] = true;
                fire[1] = true;
                fire[2] = true;
                phi[0] = 0.0; phi[1] = 0.0; phi[2] = 0.0;
            }
        }

        if (has_input && (t < 2400 || is_contradiction) && (t % hold_ticks == 0) && t > 200) {
            std::vector<double> true_r1;
            M_01.mv(u_ext, true_r1);
            double mse = 0.0;
            for (int j = 0; j < D; ++j) {
                double d = s2_pred[j] - true_r1[j];
                mse += d * d;
            }
            mse /= D;
            double cos_sim = dot(s2_pred, true_r1) / (norm2(s2_pred) * norm2(true_r1));
            active_mse_sum += mse;
            active_cos_sum += (cos_sim > 0.3 ? 1.0 : 0.0);
            active_cnt++;
            if (t >= 4800 && t < 4825) {
                lag_mse_sum += mse;
                lag_cnt++;
            }
        }

        if (fire[0]) {
            if (is_quiet) quiet_r0_updates += 1.0;
            if (!has_input) noinput_r0_updates += 1.0;
            flops += M_0.mv(s0, p0_pred);
            double e = 0.0;
            for (int j = 0; j < D; ++j) {
                double d = u_ext[j] - p0_pred[j];
                e += d * d;
            }
            err_r0 = std::sqrt(e / D) * 3.0;
            if (has_input) {
                flops += M_0.delta_write(s0, u_ext, 0.12);
            }
            s0_prev = s0;
            s0 = u_ext;
        }

        if (fire[1]) {
            flops += M_01.mv(s0, p01);
            flops += M_21.mv(s2_pred, p21);
            double e = 0.0;
            for (int j = 0; j < D; ++j) {
                double target = 0.95 * p01[j] + 0.05 * p21[j];
                double d = target - s1[j];
                e += d * d;
                s1_prev[j] = s1[j];
                s1[j] = 0.1 * s1[j] + 0.9 * target;
            }
            err_r1 = std::sqrt(e / D) * 3.0;
            s1_age = 0;
        } else {
            s1_age++;
        }

        if (fire[2]) {
            std::vector<double> s1_in = s1;
            if (norm2(s1_in) > 0.1) {
                flops += W_obs.mv(s1_in, s2_pred);
                double e = 0.0;
                for (int j = 0; j < D; ++j) {
                    double d = s1_in[j] - s2_pred[j];
                    e += d * d;
                }
                err_r2 = has_input ? std::sqrt(e / D) * 2.5 : 0.05;
                // Staleness guard in error-coupled arm: only write W_obs when R1 freshly updated (s1_age == 0)!
                bool fresh_ok = is_error_coupled ? (s1_age == 0) : true;
                if (has_input && is_transition && fresh_ok) {
                    double lr_obs = is_contradiction ? 0.35 : 0.25;
                    flops += W_obs.delta_write(s1_prev, s1_in, lr_obs);
                }
            } else {
                err_r2 = 0.0;
            }
        }

        if (fire[3]) {
            if (!has_input) noinput_r3_updates += 1.0;
            if (t >= 1200 && !is_quiet) {
                int c0 = seeds_c[replay_ptr % seeds_c.size()];
                replay_ptr++;
                std::vector<double> q0, h1, h2, h3, hi, hy;
                flops += M_01.mv(cw.U[c0], q0);

                Mat& W_read = W_obs;
                Mat& W_write = (arm == 4) ? W_obs : W_imag;

                flops += W_read.mv(q0, h1);
                double local_disc = 0.0;
                if (norm2(h1) > 0.25) {
                    l2_inplace(h1);
                    flops += W_read.mv(h1, h2);
                    if (norm2(h2) > 0.25) {
                        l2_inplace(h2);
                        flops += W_read.mv(h2, h3);
                        std::vector<double> comp(D);
                        if (norm2(h3) > 0.25) {
                            l2_inplace(h3);
                            for (int j = 0; j < D; ++j) comp[j] = 0.65 * h2[j] + 0.65 * h3[j];
                        } else {
                            comp = h2;
                        }
                        flops += W_write.mv(q0, hi);
                        for (int j = 0; j < D; ++j) {
                            double d = comp[j] - hi[j];
                            local_disc += d * d;
                        }
                        local_disc = std::sqrt(local_disc / D) * 3.5;
                        flops += W_write.delta_write(q0, comp, 0.035);
                    }
                }
                if (!has_input && (replay_ptr % 6 == 0)) {
                    for (int m = 0; m < 2; ++m) {
                        std::vector<double> qy, qx;
                        flops += M_01.mv(cw.U[cw.traps[m][1]], qy);
                        flops += M_01.mv(cw.U[cw.traps[m][0]], qx);
                        flops += W_read.mv(qy, hy);
                        if (norm2(hy) > 0.25) {
                            l2_inplace(hy);
                            flops += W_write.delta_write(qx, hy, 0.015);
                        }
                    }
                }
                flops += W_write.decay(0.9998);
                r3_discrepancy = 0.90 * r3_discrepancy + 0.10 * std::clamp(local_disc, 0.0, 1.5);
            } else {
                r3_discrepancy = 0.95 * r3_discrepancy + 0.05 * 0.15;
            }
        }

        last_c = cur_c;
        prev_had_input = has_input;
    }

    auto t_end = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    std::vector<std::vector<double>> V(100);
    for (int c = 0; c < 100; ++c) M_01.mv(cw.U[c], V[c]);

    int h2_ok = 0, h3_ok = 0;
    for (int k = 0; k < 4; ++k) {
        int a = cw.chains[k][0], b = cw.chains[k][1], c = cw.chains[k][2], d = cw.chains[k][3];
        std::vector<double> pred;
        if (arm == 4) W_obs.mv(V[a], pred);
        else W_imag.mv(V[a], pred);
        int bc = -1, bd = -1;
        double sc = -1e9, sd = -1e9;
        for (int p : cw.pool) {
            if (p == a || p == b) continue;
            double s = dot(pred, V[p]);
            if (p != d && s > sc) { sc = s; bc = p; }
            if (p != c && s > sd) { sd = s; bd = p; }
        }
        if (bc == c) h2_ok++;
        if (bd == d) h3_ok++;
    }

    double obs_witnessed_norm = 0.0;
    for (int m = 0; m < 2; ++m) {
        std::vector<double> po;
        W_obs.mv(V[cw.traps[m][0]], po);
        obs_witnessed_norm += norm2(po);
    }
    obs_witnessed_norm /= 2.0;

    int ov_1to1 = 0, fm_1to1 = 0, ov_pg = 0, fm_pg = 0;
    for (int m = 0; m < 2; ++m) {
        int x = cw.traps[m][0], zf = cw.traps[m][2], zt = cw.traps[m][3];
        std::vector<double> po, pi, pt_sym(D), pt_pg(D);
        W_obs.mv(V[x], po);
        W_imag.mv(V[x], pi);
        if (arm == 4) {
            pt_sym = po;
            pt_pg = po;
        } else {
            for (int j = 0; j < D; ++j) pt_sym[j] = 0.5 * po[j] + 0.5 * pi[j];
            double no = norm2(po), ni = norm2(pi);
            double agree = dot(po, pi) / (no * ni);
            double g_imag = (no > 0.5 * obs_witnessed_norm) ? std::max(0.10, 0.5 * (1.0 + agree)) : 1.0;
            for (int j = 0; j < D; ++j) pt_pg[j] = po[j] + g_imag * pi[j];
        }
        auto eval_top = [&](const std::vector<double>& pt, int& ov, int& fm) {
            int bp = -1; double bs = -1e9;
            for (int p : cw.pool) {
                if (p == x) continue;
                double s = dot(pt, V[p]);
                if (s > bs) { bs = s; bp = p; }
            }
            if (bp == zt) ov++;
            if (bp == zf) fm++;
        };
        eval_top(pt_sym, ov_1to1, fm_1to1);
        eval_top(pt_pg, ov_pg, fm_pg);
    }

    TempoMetrics tm;
    tm.pred_acc_active = (active_cnt > 0) ? (active_cos_sum / active_cnt) : 0.0;
    tm.pred_mse_active = (active_cnt > 0) ? (active_mse_sum / active_cnt) : 0.0;
    tm.switch_lag_mse = (lag_cnt > 0) ? (lag_mse_sum / lag_cnt) : 0.0;
    tm.hop2_acc = h2_ok / 4.0;
    tm.hop3_acc = h3_ok / 4.0;
    tm.override_sym_1to1 = ov_1to1 / 2.0;
    tm.false_mem_sym_1to1 = fm_1to1 / 2.0;
    tm.override_prec_gated = ov_pg / 2.0;
    tm.false_mem_prec_gated = fm_pg / 2.0;
    tm.total_flops_raw = flops;
    tm.total_mflops = flops / 1e6;
    tm.wall_ms = wall_ms;
    tm.quiet_r0_rate = quiet_r0_updates / 2400.0;
    tm.noinput_r3_vs_r0_rate = (noinput_r0_updates > 0) ? (noinput_r3_updates / noinput_r0_updates) : 1.0;
    double gflops = std::max(1e-9, flops / 1e9);
    tm.pred_acc_per_gflop = tm.pred_acc_active / gflops;
    return tm;
}

int main(int argc, char** argv) {
    std::string bin_path = "/tmp/sc16_cifar100_3organs.bin";
    std::string json_path = "";
    int roots = 8;
    uint64_t seed_base = 226201;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bin" && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--roots" && i + 1 < argc) roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    }

    Dataset ds;
    if (!load_dino_protos(bin_path, ds)) {
        std::cerr << "Failed to load " << bin_path << "\n";
        return 1;
    }

    // --- PART 1: Bug-fixed W5C audit ---
    const char* w5c_names[4] = {"PROVENANCE_SYMMETRIC", "NO_PROVENANCE_ECHO_MATCHED", "NO_SILENT", "NOISE_SHAM"};
    std::vector<std::vector<W5CMetrics>> w5c_res(4, std::vector<W5CMetrics>(roots));

    // --- PART 2: Adaptive Regional Compute Tempo ---
    const char* tempo_names[5] = {
        "ADAPTIVE_TEMPO_SYMMETRIC",
        "FLOP_MATCHED_UNIFORM_CLOCK",
        "FIXED_FAST_CLOCK",
        "UNCOORDINATED_ASYNC_TEMPO",
        "NO_PROVENANCE_ECHO_ADAPTIVE"
    };
    std::vector<std::vector<TempoMetrics>> tempo_res(5, std::vector<TempoMetrics>(roots));

    for (int r = 0; r < roots; ++r) {
        uint64_t sd = seed_base + r;
        ConceptWorld cw = make_world(sd, ds, 96);

        for (int m = 0; m < 4; ++m) {
            w5c_res[m][r] = run_w5c_symmetric(m, sd, cw, 5000);
        }

        // Run arm 0 (ADAPTIVE_TEMPO_SYMMETRIC) first to measure exact FLOP budget
        tempo_res[0][r] = run_tempo_arm(0, sd, cw, 0);
        uint64_t adaptive_flops = tempo_res[0][r].total_flops_raw;
        tempo_res[1][r] = run_tempo_arm(1, sd, cw, adaptive_flops);
        tempo_res[2][r] = run_tempo_arm(2, sd, cw, 0);
        tempo_res[3][r] = run_tempo_arm(3, sd, cw, 0);
        tempo_res[4][r] = run_tempo_arm(4, sd, cw, 0);

        uint64_t fast_flops = tempo_res[2][r].total_flops_raw;
        for (int a = 0; a < 5; ++a) {
            tempo_res[a][r].flops_ratio_vs_fast = static_cast<double>(tempo_res[a][r].total_flops_raw) / std::max<uint64_t>(1, fast_flops);
        }
    }

    auto mean_w5c = [&](int m, auto g) {
        double s = 0.0; for (int r = 0; r < roots; ++r) s += g(w5c_res[m][r]); return s / roots;
    };
    auto mean_t = [&](int a, auto g) {
        double s = 0.0; for (int r = 0; r < roots; ++r) s += g(tempo_res[a][r]); return s / roots;
    };
    auto sd_t = [&](int a, auto g) {
        double mu = mean_t(a, g), s = 0.0;
        for (int r = 0; r < roots; ++r) { double d = g(tempo_res[a][r]) - mu; s += d * d; }
        return (roots > 1) ? std::sqrt(s / (roots - 1)) : 0.0;
    };

    std::cout << "\n=== SO-17 T2B PART 1: BUG-FIXED SYMMETRIC W5C PROVENANCE AUDIT (n=" << roots << ") ===\n";
    for (int m = 0; m < 4; ++m) {
        std::cout << "  " << std::left << std::setw(26) << w5c_names[m]
                  << " | 2Hop=" << std::fixed << std::setprecision(3) << mean_w5c(m, [](const W5CMetrics& x){return x.hop2_acc;})
                  << " | 3Hop=" << mean_w5c(m, [](const W5CMetrics& x){return x.hop3_acc;})
                  << " | Ov(1:1)=" << mean_w5c(m, [](const W5CMetrics& x){return x.override_sym_1to1;})
                  << " FM(1:1)=" << mean_w5c(m, [](const W5CMetrics& x){return x.false_mem_sym_1to1;})
                  << " | Ov(PG)=" << mean_w5c(m, [](const W5CMetrics& x){return x.override_prec_gated;})
                  << " FM(PG)=" << mean_w5c(m, [](const W5CMetrics& x){return x.false_mem_prec_gated;}) << "\n";
    }

    std::cout << "\n=== SO-17 T2B PART 2: ADAPTIVE REGIONAL COMPUTE TEMPO + SYMMETRIC PROVENANCE (n=" << roots << ") ===\n";
    for (int a = 0; a < 5; ++a) {
        std::cout << "  " << std::left << std::setw(28) << tempo_names[a]
                  << " | PredAcc=" << std::fixed << std::setprecision(3) << mean_t(a, [](const TempoMetrics& x){return x.pred_acc_active;})
                  << " | LagMSE=" << std::setprecision(4) << mean_t(a, [](const TempoMetrics& x){return x.switch_lag_mse;})
                  << " | 2H/3H=" << std::setprecision(3) << mean_t(a, [](const TempoMetrics& x){return x.hop2_acc;})
                  << "/" << mean_t(a, [](const TempoMetrics& x){return x.hop3_acc;})
                  << " | Ov(1:1/PG)=" << mean_t(a, [](const TempoMetrics& x){return x.override_sym_1to1;})
                  << "/" << mean_t(a, [](const TempoMetrics& x){return x.override_prec_gated;})
                  << " | FM(1:1/PG)=" << mean_t(a, [](const TempoMetrics& x){return x.false_mem_sym_1to1;})
                  << "/" << mean_t(a, [](const TempoMetrics& x){return x.false_mem_prec_gated;})
                  << " | MFLOPs=" << std::setprecision(1) << mean_t(a, [](const TempoMetrics& x){return x.total_mflops;})
                  << " (" << std::setprecision(1) << (100.0 * mean_t(a, [](const TempoMetrics& x){return x.flops_ratio_vs_fast;})) << "%)"
                  << " | Wall=" << std::setprecision(1) << mean_t(a, [](const TempoMetrics& x){return x.wall_ms;}) << "ms"
                  << " | Acc/GF=" << std::setprecision(2) << mean_t(a, [](const TempoMetrics& x){return x.pred_acc_per_gflop;})
                  << " | R3/R0(noIn)=" << mean_t(a, [](const TempoMetrics& x){return x.noinput_r3_vs_r0_rate;})
                  << "\n";
    }

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        out << "{\n";
        out << "  \"suite\": \"SO17_T2B_ADAPTIVE_TEMPO_AND_SYMMETRIC_PROVENANCE\",\n";
        out << "  \"roots\": " << roots << ",\n";
        out << "  \"seed_base\": " << seed_base << ",\n";
        out << "  \"w5c_symmetric_audit\": {\n";
        for (int m = 0; m < 4; ++m) {
            out << "    \"" << w5c_names[m] << "\": {"
                << "\"hop2\": " << mean_w5c(m, [](const W5CMetrics& x){return x.hop2_acc;})
                << ", \"hop3\": " << mean_w5c(m, [](const W5CMetrics& x){return x.hop3_acc;})
                << ", \"override_1to1\": " << mean_w5c(m, [](const W5CMetrics& x){return x.override_sym_1to1;})
                << ", \"false_mem_1to1\": " << mean_w5c(m, [](const W5CMetrics& x){return x.false_mem_sym_1to1;})
                << ", \"override_prec_gated\": " << mean_w5c(m, [](const W5CMetrics& x){return x.override_prec_gated;})
                << ", \"false_mem_prec_gated\": " << mean_w5c(m, [](const W5CMetrics& x){return x.false_mem_prec_gated;})
                << "}" << (m < 3 ? "," : "") << "\n";
        }
        out << "  },\n";
        out << "  \"adaptive_tempo_summary\": {\n";
        for (int a = 0; a < 5; ++a) {
            out << "    \"" << tempo_names[a] << "\": {"
                << "\"pred_acc_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.pred_acc_active;})
                << ", \"pred_acc_sd\": " << sd_t(a, [](const TempoMetrics& x){return x.pred_acc_active;})
                << ", \"pred_mse_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.pred_mse_active;})
                << ", \"switch_lag_mse_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.switch_lag_mse;})
                << ", \"hop2_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.hop2_acc;})
                << ", \"hop3_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.hop3_acc;})
                << ", \"override_1to1_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.override_sym_1to1;})
                << ", \"false_mem_1to1_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.false_mem_sym_1to1;})
                << ", \"override_prec_gated_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.override_prec_gated;})
                << ", \"false_mem_prec_gated_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.false_mem_prec_gated;})
                << ", \"mflops_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.total_mflops;})
                << ", \"flops_ratio_vs_fast\": " << mean_t(a, [](const TempoMetrics& x){return x.flops_ratio_vs_fast;})
                << ", \"wall_ms_mean\": " << mean_t(a, [](const TempoMetrics& x){return x.wall_ms;})
                << ", \"pred_acc_per_gflop\": " << mean_t(a, [](const TempoMetrics& x){return x.pred_acc_per_gflop;})
                << ", \"quiet_r0_rate\": " << mean_t(a, [](const TempoMetrics& x){return x.quiet_r0_rate;})
                << ", \"noinput_r3_vs_r0_rate\": " << mean_t(a, [](const TempoMetrics& x){return x.noinput_r3_vs_r0_rate;})
                << "}" << (a < 4 ? "," : "") << "\n";
        }
        out << "  }\n}\n";
    }
    return 0;
}
