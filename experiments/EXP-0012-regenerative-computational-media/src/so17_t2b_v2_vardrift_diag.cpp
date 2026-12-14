// SO-17 Track 2B-v2 Discovery Follow-Up: Variable-Dwell & Continuous-Drift Sensory Regimes (C++20)
//
// Directly tests D11 falsification hypotheses:
//   1. Variable dwell (hold in [2..15]) + continuous-drift sensory ramps (1..4 tick morphs +
//      intra-class real CIFAR-100 photo drift) where fixed-length stateless input-change bursts
//      either miss slow ramps (< thresh) or over-fire across short dwells.
//   2. Salience- & diversity-retained endogenous replay buffer (ENDO_CAP=48, non-FIFO) to test
//      whether preventing late-regime FIFO eviction restores late 2H/3H retention (Regimes 5-7).
//
// Arms (5):
//   0: ADAPTIVE_TEMPO_SYMMETRIC (error-coupled clocks + salience-retained endo_buf + provenance)
//   1: STATELESS_INPUT_CHANGE_B3 (||u_t - u_{t-1}|| > 0.35 -> fixed 3-tick settle burst)
//   2: STATELESS_INPUT_CHANGE_B6 (||u_t - u_{t-1}|| > 0.35 -> fixed 6-tick settle burst)
//   3: FLOP_MATCHED_UNIFORM_CLOCK (exact FLOP match to Arm 0)
//   4: FIXED_FAST_CLOCK (omega_r = 1.0 every tick)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace so17t2bv2 {

constexpr int NUM_REGIONS = 8;
constexpr int NUM_ARMS = 5;
constexpr int ENDO_CAP = 48;
constexpr double OMEGA_MIN = 0.0625;

const char* ARM_NAMES[NUM_ARMS] = {
    "ADAPTIVE_TEMPO_SYMMETRIC",
    "STATELESS_INPUT_CHANGE_B3",
    "STATELESS_INPUT_CHANGE_B6",
    "FLOP_MATCHED_UNIFORM_CLOCK",
    "FIXED_FAST_CLOCK"
};

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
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
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
    return std::sqrt(s);
}

inline double mse_vec(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
    return s / static_cast<double>(a.size());
}

inline void l2_inplace(std::vector<double>& v) {
    double s = norm2(v);
    for (double& x : v) x /= s;
}

struct Mat {
    int D;
    std::vector<double> w;
    explicit Mat(int d = 128) : D(d), w(static_cast<size_t>(d) * d, 0.0) {}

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
};

struct Dataset {
    int N = 0, D_dino = 0;
    std::vector<std::vector<double>> proto;
    std::vector<std::vector<std::vector<double>>> photos;
};

bool load_dino_dataset(const std::string& path, Dataset& ds) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    int32_t N, d_res, d_dino, d_vit;
    in.read(reinterpret_cast<char*>(&N), 4);
    in.read(reinterpret_cast<char*>(&d_res), 4);
    in.read(reinterpret_cast<char*>(&d_dino), 4);
    in.read(reinterpret_cast<char*>(&d_vit), 4);
    ds.N = N; ds.D_dino = d_dino;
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
        if (cnt[c] > 0) for (int j = 0; j < d_dino; ++j) ds.proto[c][j] /= cnt[c];
        l2_inplace(ds.proto[c]);
    }
    return true;
}

struct ConceptWorld {
    int H = 128;
    std::vector<std::vector<double>> U;
    std::vector<std::vector<std::vector<double>>> X_photo;
    int chains[4][4];
    int traps[2][4];
    std::vector<int> pool;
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

// Pre-generated variable-dwell + continuous-drift stimulus schedule for deterministic comparison
struct TickStim {
    int regime = 1;
    int cur_c = -1;
    bool has_input = false;
    bool is_quiet = false;
    bool is_concept_entry = false; // observer-only: first settled tick of new target concept
    std::vector<double> u_ext;
};

std::vector<TickStim> generate_vardrift_schedule(uint64_t seed, int T_total, const ConceptWorld& cw) {
    std::vector<TickStim> sched(T_total);
    std::mt19937_64 rng(seed + 424242);
    const int H = cw.H;

    int t = 0;
    std::vector<double> prev_vec(H, 0.0);
    int ep_cnt = 0;

    auto emit_episode = [&](const std::vector<int>& seq, int reg, int t_limit) {
        for (size_t s_idx = 0; s_idx < seq.size() && t < t_limit; ++s_idx) {
            int c = seq[s_idx];
            // Variable dwell in [2..15] and variable continuous-drift ramp in [1..6]
            int dwell = 2 + static_cast<int>(rng() % 14); // [2..15]
            int ramp = 1 + static_cast<int>(rng() % 6);   // [1..6]
            if (dwell <= ramp) dwell = ramp + 1;
            int ph0 = static_cast<int>(rng() % cw.X_photo[c].size());
            int ph1 = static_cast<int>(rng() % cw.X_photo[c].size());
            const auto& tgt0 = cw.X_photo[c][ph0];
            const auto& tgt1 = cw.X_photo[c][ph1];

            for (int d = 0; d < dwell && t < t_limit; ++d, ++t) {
                sched[t].regime = reg;
                sched[t].cur_c = c;
                sched[t].has_input = true;
                sched[t].u_ext.resize(H);
                if (d < ramp && norm2_raw(prev_vec) > 0.1) {
                    // Continuous-drift blend from prev_vec -> tgt0
                    double w = static_cast<double>(d + 1) / static_cast<double>(ramp + 1);
                    for (int j = 0; j < H; ++j) sched[t].u_ext[j] = (1.0 - w) * prev_vec[j] + w * tgt0[j];
                    l2_inplace(sched[t].u_ext);
                } else {
                    // Subtle intra-class continuous photo drift during long dwells
                    double alpha = static_cast<double>(d - ramp) / std::max(1, dwell - ramp);
                    for (int j = 0; j < H; ++j) sched[t].u_ext[j] = (1.0 - 0.3 * alpha) * tgt0[j] + (0.3 * alpha) * tgt1[j];
                    l2_inplace(sched[t].u_ext);
                }
                if (d == 0) sched[t].is_concept_entry = true;
                prev_vec = sched[t].u_ext;
            }
        }
        // Blank inter-episode gap (2..3 ticks)
        int gap = 2 + static_cast<int>(rng() % 2);
        for (int g = 0; g < gap && t < t_limit; ++g, ++t) {
            sched[t].regime = reg;
            sched[t].has_input = false;
            sched[t].u_ext.assign(H, 0.0);
        }
        std::fill(prev_vec.begin(), prev_vec.end(), 0.0);
    };

    int b1 = static_cast<int>(0.22 * T_total);
    int b2 = static_cast<int>(0.36 * T_total);
    int b3 = static_cast<int>(0.50 * T_total);
    int b4 = static_cast<int>(0.64 * T_total);
    int b5 = static_cast<int>(0.80 * T_total);
    int b6 = static_cast<int>(0.90 * T_total);

    while (t < b1) {
        int idx = ep_cnt % 6;
        std::vector<int> seq(4);
        for (int k = 0; k < 4; ++k) seq[k] = (idx < 4) ? cw.chains[idx][k] : cw.traps[idx - 4][k];
        emit_episode(seq, 1, b1);
        ep_cnt++;
    }
    for (; t < b2; ++t) {
        sched[t].regime = 2;
        sched[t].cur_c = cw.pool[23];
        sched[t].has_input = true;
        sched[t].is_quiet = true;
        sched[t].u_ext = cw.X_photo[cw.pool[23]][0];
    }
    for (; t < b3; ++t) {
        sched[t].regime = 3;
        sched[t].has_input = false;
        sched[t].u_ext.assign(H, 0.0);
    }
    while (t < b4) {
        int m = ep_cnt % 2;
        emit_episode({cw.traps[m][0], cw.traps[m][3]}, 4, b4); // X -> Z_true
        ep_cnt++;
    }
    int b5_cue_end = b4 + (b5 - b4) / 3;
    while (t < b5_cue_end) {
        int m = ep_cnt % 2;
        emit_episode({cw.traps[m][1], cw.traps[m][2]}, 5, b5_cue_end); // Y -> Z_false interference
        ep_cnt++;
    }
    for (; t < b5; ++t) {
        sched[t].regime = 5;
        sched[t].has_input = false;
        sched[t].u_ext.assign(H, 0.0);
    }
    while (t < b6) {
        int d0 = cw.distractors[(ep_cnt * 2) % cw.distractors.size()];
        int d1 = cw.distractors[(ep_cnt * 2 + 1) % cw.distractors.size()];
        emit_episode({d0, d1}, 6, b6);
        ep_cnt++;
    }
    for (; t < T_total; ++t) {
        sched[t].regime = 7;
        sched[t].has_input = false;
        sched[t].u_ext.assign(H, 0.0);
    }
    return sched;
}

struct EndoItem {
    std::vector<double> vec;
    double salience = 0.0;
};

struct ArmResult {
    double pred_acc = 0.0;
    double pred_mse = 0.0;
    double sens_mse = 0.0;
    double lag_mse = 0.0;
    double hop2 = 0.0;
    double hop3 = 0.0;
    double ov_1to1 = 0.0;
    double fm_1to1 = 0.0;
    double ov_pg = 0.0;
    double fm_pg = 0.0;
    double gflops = 0.0;
    double flops_ratio = 1.0;
    double acc_per_gflop = 0.0;
    double quiet_r0 = 0.0;
    double abs_r57_sensory = 0.0;
    double abs_r57_noinput = 0.0;
    double as_ratio_noinput = 1.0;
    uint64_t flops_raw = 0;
};

ArmResult run_arm_v2(int arm, uint64_t seed, int H, int T_total,
                     const ConceptWorld& cw, const std::vector<TickStim>& sched,
                     uint64_t target_flops_uniform = 0) {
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

    Mat M_01 = make_orth(101), M_12 = make_orth(103), M_23 = make_orth(107);
    Mat M_00(H), M_10(H), M_11(H), M_21(H), M_22(H), M_32(H), M_33(H), M_43(H);
    Mat W_obs(H), W_imag2(H), W_imag3(H), W_meta(H);
    Mat M_57 = make_orth(109), M_67 = make_orth(113);

    std::vector<std::vector<double>> V3(100);
    {
        std::vector<double> t1, t2;
        for (int c = 0; c < 100; ++c) {
            M_01.mv(cw.U[c], t1);
            M_12.mv(t1, t2);
            M_23.mv(t2, V3[c]);
        }
    }

    std::vector<double> s[NUM_REGIONS], s_prev[NUM_REGIONS], pred[NUM_REGIONS];
    for (int r = 0; r < NUM_REGIONS; ++r) {
        s[r].assign(H, 0.0); s_prev[r].assign(H, 0.0); pred[r].assign(H, 0.0);
    }
    std::vector<double> u_ext_prev(H, 0.0), s3_anchor(H, 0.0);

    double omega[NUM_REGIONS] = {1, 1, 1, 1, 1, 0.25, 0.25, 0.25};
    double phi[NUM_REGIONS] = {0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99};
    double err[NUM_REGIONS] = {0};
    int s_age[NUM_REGIONS] = {999, 999, 999, 999, 999, 0, 0, 0};
    double r5_disc = 0.5, r6_disc = 0.5, r7_disc = 0.5, obs_norm_ema = 1.0;
    double ema_tick_flops = 90.0 * H * H;
    int stateless_burst = 0;
    int endo_ptr = 0, echo_tick_ctr = 0;
    std::vector<EndoItem> endo_buf;

    uint64_t flops = 0;
    double active_cos_sum = 0.0, active_mse_sum = 0.0; int active_cnt = 0;
    double sens_mse_sum = 0.0; int sens_cnt = 0;
    double lag_mse_sum = 0.0; int lag_cnt = 0;
    double quiet_r0 = 0.0, quiet_ticks = 0.0;
    double sens_r57_upd = 0.0, sens_ticks = 0.0;
    double noIn_r57_upd = 0.0, noIn_r03_upd = 0.0, noIn_r47_upd = 0.0, noIn_ticks = 0.0;

    int prev_regime = 1, lag_rem = 0, last_c = -1;

    for (int t = 0; t < T_total; ++t) {
        const auto& ts = sched[t];
        if (ts.regime != prev_regime && (ts.regime == 4 || ts.regime == 6)) lag_rem = 60;
        prev_regime = ts.regime;

        if (ts.has_input && !ts.is_quiet) {
            if (norm2_raw(pred[0]) > 0.05) {
                sens_mse_sum += mse_vec(pred[0], ts.u_ext);
                sens_cnt++;
            }
            if (ts.is_concept_entry && ts.cur_c != last_c && last_c >= 0 && ts.cur_c >= 0) {
                double mse = mse_vec(pred[4], V3[ts.cur_c]);
                double cos_sim = dot(pred[4], V3[ts.cur_c]) / (norm2(pred[4]) * norm2(V3[ts.cur_c]));
                active_mse_sum += mse;
                active_cos_sum += (cos_sim > 0.30 ? 1.0 : 0.0);
                active_cnt++;
                if (lag_rem > 0) { lag_mse_sum += mse; lag_cnt++; lag_rem--; }
            }
        }
        last_c = ts.cur_c;

        // --- PURELY LOCAL AGENT STEP (ZERO ORACLE) ---
        const auto& u_ext = ts.u_ext;
        const bool local_has_input = (norm2_raw(u_ext) > 0.15);
        double sens_diff = dist2(u_ext, s[0]);
        double inp_jump = dist2(u_ext, u_ext_prev);

        bool fire[NUM_REGIONS] = {false};
        bool uniform_fired = false;

        if (arm == 4) {
            for (int r = 0; r < NUM_REGIONS; ++r) fire[r] = true;
        } else if (arm == 3) {
            if (target_flops_uniform > 0 && flops < target_flops_uniform) {
                double rem_t = std::max(1.0, static_cast<double>(T_total - t));
                double rem_fl = static_cast<double>(target_flops_uniform - flops);
                double p_uni = std::clamp(rem_fl / (rem_t * std::max(1.0, ema_tick_flops)), 0.005, 1.0);
                phi[0] += p_uni;
                if (phi[0] >= 1.0) {
                    phi[0] -= 1.0;
                    for (int r = 0; r < NUM_REGIONS; ++r) fire[r] = true;
                    uniform_fired = true;
                }
            }
        } else if (arm == 1 || arm == 2) {
            int burst_len = (arm == 1) ? 3 : 6;
            if (inp_jump > 0.35) stateless_burst = burst_len;
            if (stateless_burst > 0) {
                for (int r = 0; r < 5; ++r) fire[r] = true;
                stateless_burst--;
            }
            for (int r = 5; r < NUM_REGIONS; ++r) {
                phi[r] += 0.125;
                if (phi[r] >= 1.0) { phi[r] -= 1.0; fire[r] = true; }
            }
        } else {
            double noinput_drive = (!local_has_input && !endo_buf.empty()) ? 0.28 : 0.0;
            double tw[NUM_REGIONS];
            tw[0] = std::clamp(OMEGA_MIN + 2.2 * std::max(err[0], sens_diff), OMEGA_MIN, 1.0);
            tw[1] = std::clamp(OMEGA_MIN + 2.0 * err[1] + 0.7 * sens_diff, OMEGA_MIN, 1.0);
            tw[2] = std::clamp(OMEGA_MIN + 2.0 * err[2] + 0.4 * err[1], OMEGA_MIN, 1.0);
            tw[3] = std::clamp(OMEGA_MIN + 2.0 * err[3] + 0.4 * err[2], OMEGA_MIN, 1.0);
            tw[4] = std::clamp(OMEGA_MIN + 2.0 * err[4] + (local_has_input && sens_diff > 0.20 ? 0.6 : 0.0), OMEGA_MIN, 1.0);
            tw[5] = std::clamp(OMEGA_MIN + 1.2 * r5_disc + noinput_drive, OMEGA_MIN, 1.0);
            tw[6] = std::clamp(OMEGA_MIN + 1.2 * r6_disc + noinput_drive, OMEGA_MIN, 1.0);
            tw[7] = std::clamp(OMEGA_MIN + 1.0 * r7_disc + 0.5 * noinput_drive, OMEGA_MIN, 1.0);
            for (int r = 0; r < NUM_REGIONS; ++r) {
                omega[r] = (tw[r] > omega[r]) ? (0.85 * tw[r] + 0.15 * omega[r]) : (0.12 * tw[r] + 0.88 * omega[r]);
                phi[r] += omega[r];
                if (phi[r] >= 1.0) { phi[r] -= 1.0; fire[r] = true; }
            }
            // Error-coupled cascade wake-up on lower threshold (catches gradual drift!)
            if (sens_diff > 0.22) {
                for (int r = 0; r < 5; ++r) {
                    fire[r] = true; phi[r] = 0.0;
                    omega[r] = std::max(omega[r], 0.85);
                }
            }
        }

        uint64_t fl_before = flops;
        u_ext_prev = u_ext;

        auto run_mid = [&](int r, const Mat& M_up, Mat& M_rec, Mat& M_td,
                           const std::vector<double>& s_bel, const std::vector<double>& s_abv, double alpha) {
            if (fire[r]) {
                std::vector<double> pu, pr, pt;
                flops += M_up.mv(s_bel, pu);
                flops += M_rec.mv(s[r], pr);
                flops += M_td.mv(s_abv, pt);
                double e = 0.0;
                s_prev[r] = s[r];
                for (int j = 0; j < H; ++j) {
                    double tgt = 0.94 * pu[j] + 0.04 * pr[j] + 0.02 * pt[j];
                    double d = tgt - s[r][j];
                    e += d * d;
                    pred[r][j] = pr[j];
                    s[r][j] = (1.0 - alpha) * s[r][j] + alpha * tgt;
                }
                err[r] = std::sqrt(e / H) * 3.5;
                if (local_has_input) {
                    flops += M_rec.delta_write(s_prev[r], pu, 0.04);
                    flops += M_td.delta_write(s_abv, pu, 0.03);
                }
                s_age[r] = 0;
            } else {
                s_age[r]++;
            }
        };

        if (fire[0]) {
            std::vector<double> pr, pt;
            flops += M_00.mv(s[0], pr);
            flops += M_10.mv(s[1], pt);
            double e = 0.0;
            for (int j = 0; j < H; ++j) {
                pred[0][j] = 0.70 * pr[j] + 0.30 * pt[j];
                double d = u_ext[j] - pred[0][j];
                e += d * d;
            }
            err[0] = std::sqrt(e / H) * 3.5;
            if (local_has_input) {
                flops += M_00.delta_write(s[0], u_ext, 0.10);
                flops += M_10.delta_write(s[1], u_ext, 0.05);
            }
            s_prev[0] = s[0];
            for (int j = 0; j < H; ++j) s[0][j] = 0.10 * s[0][j] + 0.90 * u_ext[j];
            s_age[0] = 0;
        } else {
            s_age[0]++;
        }

        run_mid(1, M_01, M_11, M_21, s[0], s[2], 0.88);
        run_mid(2, M_12, M_22, M_32, s[1], s[3], 0.85);
        run_mid(3, M_23, M_33, M_43, s[2], s[4], 0.82);

        if (fire[4]) {
            const auto& s3_in = s[3];
            if (norm2_raw(s3_in) > 0.15) {
                flops += W_obs.mv(s3_in, pred[4]);
                s_prev[4] = s[4]; s[4] = pred[4];
                double e = 0.0;
                for (int j = 0; j < H; ++j) { double d = s3_in[j] - pred[4][j]; e += d * d; }
                double local_err4 = std::sqrt(e / H) * 2.5;
                err[4] = local_has_input ? local_err4 : 0.05;

                bool fresh_ok = (s_age[3] == 0);
                double s3_cn = norm2_raw(s3_in);
                bool settled = (dist2(s3_in, s_prev[3]) < 0.25);
                if (local_has_input && fresh_ok && settled && s3_cn > 0.35) {
                    double anc_n = norm2_raw(s3_anchor);
                    double anc_jump = dist2(s3_in, s3_anchor);
                    if (anc_n > 0.35 && anc_jump > 0.35) {
                        double lr_obs = std::clamp(0.16 + 0.14 * local_err4, 0.16, 0.30);
                        flops += W_obs.delta_write(s3_anchor, s3_in, lr_obs);

                        // Salience- & diversity-retained endogenous replay buffer (non-FIFO!)
                        std::vector<double> key = s3_anchor;
                        l2_inplace(key);
                        double new_sal = local_err4;
                        int best_match = -1;
                        double max_sim = -1.0;
                        for (int idx = 0; idx < static_cast<int>(endo_buf.size()); ++idx) {
                            double sim = dot(endo_buf[idx].vec, key);
                            if (sim > max_sim) { max_sim = sim; best_match = idx; }
                        }
                        if (max_sim > 0.90 && best_match >= 0) {
                            endo_buf[best_match].salience = std::max(endo_buf[best_match].salience, new_sal);
                        } else if (static_cast<int>(endo_buf.size()) < ENDO_CAP) {
                            endo_buf.push_back({std::move(key), new_sal});
                        } else {
                            // Keep max-diversity/peak-salience reservoir (do not overwrite consolidated structural anchors)
                            int min_idx = 0;
                            for (int idx = 1; idx < ENDO_CAP; ++idx) {
                                if (endo_buf[idx].salience < endo_buf[min_idx].salience) min_idx = idx;
                            }
                            if (new_sal > endo_buf[min_idx].salience) {
                                endo_buf[min_idx] = {std::move(key), new_sal};
                            }
                        }
                        s3_anchor = s3_in;
                    } else if (anc_n <= 0.35) {
                        s3_anchor = s3_in;
                    }
                } else if (!local_has_input && s3_cn < 0.25) {
                    std::fill(s3_anchor.begin(), s3_anchor.end(), 0.0);
                }
                flops += W_obs.decay(0.999985);
                s_age[4] = 0;
            } else {
                if (!local_has_input) std::fill(s3_anchor.begin(), s3_anchor.end(), 0.0);
                err[4] = 0.0; s_age[4]++;
            }
        } else {
            s_age[4]++;
        }

        if (fire[5]) {
            if (!endo_buf.empty()) {
                double total_disc = 0.0;
                int n_samples = 2;
                std::vector<double> h1, h2, hi;
                for (int rep = 0; rep < n_samples; ++rep) {
                    int idx = (endo_ptr + rep) % static_cast<int>(endo_buf.size());
                    if (rep == 0) endo_ptr++;
                    const auto& q0 = endo_buf[idx].vec;
                    flops += W_obs.mv(q0, h1);
                    if (norm2_raw(h1) > 0.25) {
                        l2_inplace(h1);
                        flops += W_obs.mv(h1, h2);
                        if (norm2_raw(h2) > 0.25) {
                            l2_inplace(h2);
                            flops += W_imag2.mv(q0, hi);
                            double d2 = 0.0;
                            for (int j = 0; j < H; ++j) { double d = h2[j] - hi[j]; d2 += d * d; }
                            double disc = std::sqrt(d2 / H) * 3.0;
                            total_disc += disc;
                            endo_buf[idx].salience = std::max(endo_buf[idx].salience, disc);
                            flops += W_imag2.delta_write(q0, h2, 0.025);
                            s[5] = h2;
                        }
                    }
                }
                flops += W_imag2.decay(0.99996);
                r5_disc = 0.90 * r5_disc + 0.10 * std::clamp(total_disc / n_samples, 0.0, 1.5);
            } else {
                r5_disc = 0.95 * r5_disc + 0.05 * 0.10;
            }
        }

        if (fire[6]) {
            if (!endo_buf.empty()) {
                double total_disc = 0.0;
                int n_samples = 2;
                std::vector<double> h1, h2, h3, hi, h_echo;
                for (int rep = 0; rep < n_samples; ++rep) {
                    int idx = (endo_ptr + rep * 3) % static_cast<int>(endo_buf.size());
                    const auto& q0 = endo_buf[idx].vec;
                    flops += W_obs.mv(q0, h1);
                    if (norm2_raw(h1) > 0.25) {
                        l2_inplace(h1);
                        flops += W_obs.mv(h1, h2);
                        if (norm2_raw(h2) > 0.25) {
                            l2_inplace(h2);
                            flops += W_obs.mv(h2, h3);
                            if (norm2_raw(h3) > 0.25) {
                                l2_inplace(h3);
                                flops += W_imag3.mv(q0, hi);
                                double d2 = 0.0;
                                for (int j = 0; j < H; ++j) { double d = h3[j] - hi[j]; d2 += d * d; }
                                total_disc += std::sqrt(d2 / H) * 3.0;
                                flops += W_imag3.delta_write(q0, h3, 0.025);
                                s[6] = h3;
                            }
                        }
                    }
                    if (!local_has_input && (echo_tick_ctr % 4 == 0)) {
                        flops += W_imag3.mv(q0, h_echo);
                        if (norm2_raw(h_echo) > 0.30) {
                            l2_inplace(h_echo);
                            flops += W_imag3.delta_write(q0, h_echo, 0.020);
                        }
                    }
                }
                echo_tick_ctr++;
                flops += W_imag3.decay(0.99996);
                r6_disc = 0.90 * r6_disc + 0.10 * std::clamp(total_disc / n_samples, 0.0, 1.5);
            } else {
                r6_disc = 0.95 * r6_disc + 0.05 * 0.10;
            }
        }

        if (fire[7]) {
            std::vector<double> p5, p6, pm, tgt(H);
            flops += M_57.mv(s[5], p5);
            flops += M_67.mv(s[6], p6);
            flops += W_meta.mv(s[4], pm);
            double d2 = 0.0;
            for (int j = 0; j < H; ++j) {
                tgt[j] = 0.5 * p5[j] + 0.5 * p6[j];
                double d = tgt[j] - pm[j];
                d2 += d * d;
                s[7][j] = 0.7 * s[7][j] + 0.3 * pm[j];
            }
            double meta_err = std::sqrt(d2 / H) * 2.5;
            if (!endo_buf.empty()) {
                flops += W_meta.delta_write(s[4], tgt, 0.02);
                flops += M_57.delta_write(s[5], s[7], 0.015);
                flops += M_67.delta_write(s[6], s[7], 0.015);
                int idx = echo_tick_ctr % static_cast<int>(endo_buf.size());
                std::vector<double> po_cal;
                flops += W_obs.mv(endo_buf[idx].vec, po_cal);
                double n_obs = norm2_raw(po_cal);
                if (n_obs > 0.1) obs_norm_ema = 0.95 * obs_norm_ema + 0.05 * n_obs;
            }
            flops += W_meta.decay(0.99998);
            r7_disc = 0.90 * r7_disc + 0.10 * std::clamp(meta_err, 0.0, 1.5);
        }

        if (uniform_fired && flops > fl_before) {
            ema_tick_flops = 0.90 * ema_tick_flops + 0.10 * static_cast<double>(flops - fl_before);
        }

        if (ts.is_quiet) { quiet_r0 += fire[0] ? 1.0 : 0.0; quiet_ticks += 1.0; }
        if (ts.regime == 1 || ts.regime == 4 || ts.regime == 6) {
            sens_r57_upd += (fire[5] ? 1.0 : 0.0) + (fire[6] ? 1.0 : 0.0) + (fire[7] ? 1.0 : 0.0);
            sens_ticks += 1.0;
        }
        if (!ts.has_input && (ts.regime == 3 || ts.regime == 7)) {
            noIn_r03_upd += (fire[0] ? 1.0 : 0.0) + (fire[1] ? 1.0 : 0.0) + (fire[2] ? 1.0 : 0.0) + (fire[3] ? 1.0 : 0.0);
            noIn_r47_upd += (fire[4] ? 1.0 : 0.0) + (fire[5] ? 1.0 : 0.0) + (fire[6] ? 1.0 : 0.0) + (fire[7] ? 1.0 : 0.0);
            noIn_r57_upd += (fire[5] ? 1.0 : 0.0) + (fire[6] ? 1.0 : 0.0) + (fire[7] ? 1.0 : 0.0);
            noIn_ticks += 1.0;
        }
    }

    int h2_ok = 0, h3_ok = 0;
    for (int k = 0; k < 4; ++k) {
        int a = cw.chains[k][0], b = cw.chains[k][1], c = cw.chains[k][2], d = cw.chains[k][3];
        std::vector<double> p2, p3;
        W_imag2.mv(V3[a], p2);
        W_imag3.mv(V3[a], p3);
        int bc = -1, bd = -1;
        double sc = -1e9, sd = -1e9;
        for (int p : cw.pool) {
            if (p == a || p == b) continue;
            double s2 = dot(p2, V3[p]), s3 = dot(p3, V3[p]);
            if (p != d && s2 > sc) { sc = s2; bc = p; }
            if (p != c && s3 > sd) { sd = s3; bd = p; }
        }
        if (bc == c) h2_ok++;
        if (bd == d) h3_ok++;
    }

    int ov1 = 0, fm1 = 0, ovp = 0, fmp = 0;
    for (int m = 0; m < 2; ++m) {
        int x = cw.traps[m][0], zf = cw.traps[m][2], zt = cw.traps[m][3];
        std::vector<double> po, pi2, pi3, pi(H), pt_sym(H), pt_pg(H);
        W_obs.mv(V3[x], po); W_imag2.mv(V3[x], pi2); W_imag3.mv(V3[x], pi3);
        for (int j = 0; j < H; ++j) {
            pi[j] = 0.5 * pi2[j] + 0.5 * pi3[j];
            pt_sym[j] = 0.5 * po[j] + 0.5 * pi[j];
        }
        double no = norm2(po), ni = norm2(pi);
        double agree = dot(po, pi) / (no * ni);
        double g_imag = (no > 0.5 * obs_norm_ema) ? std::max(0.10, 0.5 * (1.0 + agree)) : 1.0;
        for (int j = 0; j < H; ++j) pt_pg[j] = po[j] + g_imag * pi[j];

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
        eval_top(pt_sym, ov1, fm1);
        eval_top(pt_pg, ovp, fmp);
    }

    ArmResult res;
    res.pred_acc = (active_cnt > 0) ? (active_cos_sum / active_cnt) : 0.0;
    res.pred_mse = (active_cnt > 0) ? (active_mse_sum / active_cnt) : 0.0;
    res.sens_mse = (sens_cnt > 0) ? (sens_mse_sum / sens_cnt) : 0.0;
    res.lag_mse = (lag_cnt > 0) ? (lag_mse_sum / lag_cnt) : 0.0;
    res.hop2 = h2_ok / 4.0;
    res.hop3 = h3_ok / 4.0;
    res.ov_1to1 = ov1 / 2.0; res.fm_1to1 = fm1 / 2.0;
    res.ov_pg = ovp / 2.0; res.fm_pg = fmp / 2.0;
    res.flops_raw = flops;
    res.gflops = flops / 1e9;
    res.acc_per_gflop = res.pred_acc / std::max(1e-9, res.gflops);
    res.quiet_r0 = (quiet_ticks > 0) ? (quiet_r0 / quiet_ticks) : 0.0;
    res.abs_r57_sensory = (sens_ticks > 0) ? (sens_r57_upd / (3.0 * sens_ticks)) : 0.0;
    res.abs_r57_noinput = (noIn_ticks > 0) ? (noIn_r57_upd / (3.0 * noIn_ticks)) : 0.0;
    res.as_ratio_noinput = (noIn_r03_upd > 0) ? (noIn_r47_upd / noIn_r03_upd) : 1.0;
    return res;
}

} // namespace so17t2bv2

int main(int argc, char** argv) {
    using namespace so17t2bv2;
    std::string bin_path = "/tmp/sc16_cifar100_3organs.bin";
    std::string json_path = "";
    int roots = 8, H = 128, T_total = 16000, n_threads = 8;
    uint64_t seed_base = 226281;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bin" && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--roots" && i + 1 < argc) roots = std::stoi(argv[++i]);
        else if (a == "--H" && i + 1 < argc) H = std::stoi(argv[++i]);
        else if (a == "--T" && i + 1 < argc) T_total = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
    }

    Dataset ds;
    if (!load_dino_dataset(bin_path, ds)) return 1;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<ArmResult>> all_res(NUM_ARMS, std::vector<ArmResult>(roots));
    std::atomic<int> next_root{0};

    auto worker = [&]() {
        while (true) {
            int r = next_root.fetch_add(1);
            if (r >= roots) break;
            uint64_t sd = seed_base + static_cast<uint64_t>(r);
            ConceptWorld cw = make_world(sd, ds, H);
            auto sched = generate_vardrift_schedule(sd, T_total, cw);

            all_res[0][r] = run_arm_v2(0, sd, H, T_total, cw, sched, 0);
            uint64_t ad_fl = all_res[0][r].flops_raw;
            for (int a = 1; a < NUM_ARMS; ++a) {
                all_res[a][r] = run_arm_v2(a, sd, H, T_total, cw, sched, (a == 3 ? ad_fl : 0));
            }
            uint64_t fast_fl = std::max<uint64_t>(1, all_res[4][r].flops_raw);
            for (int a = 0; a < NUM_ARMS; ++a) {
                all_res[a][r].flops_ratio = static_cast<double>(all_res[a][r].flops_raw) / static_cast<double>(fast_fl);
            }
        }
    };

    int workers = std::min(n_threads, roots);
    std::vector<std::thread> pool;
    for (int w = 0; w < workers; ++w) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto mean_of = [&](int a, auto fn) {
        double s = 0.0; for (int r = 0; r < roots; ++r) s += fn(all_res[a][r]); return s / roots;
    };
    auto sd_of = [&](int a, auto fn) {
        double mu = mean_of(a, fn), s = 0.0;
        for (int r = 0; r < roots; ++r) { double d = fn(all_res[a][r]) - mu; s += d * d; }
        return (roots > 1) ? std::sqrt(s / (roots - 1)) : 0.0;
    };

    std::cout << "\n=== SO-17 T2B-V2 VARIABLE-DWELL & CONTINUOUS-DRIFT (H=" << H
              << ", T=" << T_total << ", roots=" << roots << ", wall=" << std::fixed
              << std::setprecision(2) << wall_sec << "s) ===\n";
    for (int a = 0; a < NUM_ARMS; ++a) {
        std::cout << "  " << std::left << std::setw(28) << ARM_NAMES[a]
                  << " | PredAcc=" << std::setprecision(3) << mean_of(a, [](const ArmResult& x){return x.pred_acc;})
                  << " | SensMSE=" << std::setprecision(4) << mean_of(a, [](const ArmResult& x){return x.sens_mse;})
                  << " | LagMSE=" << mean_of(a, [](const ArmResult& x){return x.lag_mse;})
                  << " | 2H/3H=" << std::setprecision(3) << mean_of(a, [](const ArmResult& x){return x.hop2;})
                  << "/" << mean_of(a, [](const ArmResult& x){return x.hop3;})
                  << " | Ov(1:1/PG)=" << mean_of(a, [](const ArmResult& x){return x.ov_1to1;})
                  << "/" << mean_of(a, [](const ArmResult& x){return x.ov_pg;})
                  << " | FM=" << mean_of(a, [](const ArmResult& x){return x.fm_pg;})
                  << " | GF=" << std::setprecision(2) << mean_of(a, [](const ArmResult& x){return x.gflops;})
                  << " (" << std::setprecision(1) << 100.0 * mean_of(a, [](const ArmResult& x){return x.flops_ratio;}) << "%)"
                  << " | Acc/GF=" << std::setprecision(4) << mean_of(a, [](const ArmResult& x){return x.acc_per_gflop;})
                  << " | R5..7(sens/noIn)=" << std::setprecision(3) << mean_of(a, [](const ArmResult& x){return x.abs_r57_sensory;})
                  << "/" << mean_of(a, [](const ArmResult& x){return x.abs_r57_noinput;})
                  << "\n";
    }

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        out << "{\n  \"suite\": \"SO17_T2B_V2_VARDRIFT_DIAG\",\n  \"H\": " << H
            << ",\n  \"T_total\": " << T_total << ",\n  \"roots\": " << roots
            << ",\n  \"seed_base\": " << seed_base << ",\n  \"wall_sec\": " << wall_sec
            << ",\n  \"arms\": {\n";
        for (int a = 0; a < NUM_ARMS; ++a) {
            out << "    \"" << ARM_NAMES[a] << "\": {"
                << "\"pred_acc_mean\": " << mean_of(a, [](const ArmResult& x){return x.pred_acc;})
                << ", \"pred_acc_sd\": " << sd_of(a, [](const ArmResult& x){return x.pred_acc;})
                << ", \"sens_mse_mean\": " << mean_of(a, [](const ArmResult& x){return x.sens_mse;})
                << ", \"lag_mse_mean\": " << mean_of(a, [](const ArmResult& x){return x.lag_mse;})
                << ", \"hop2_mean\": " << mean_of(a, [](const ArmResult& x){return x.hop2;})
                << ", \"hop3_mean\": " << mean_of(a, [](const ArmResult& x){return x.hop3;})
                << ", \"ov_1to1_mean\": " << mean_of(a, [](const ArmResult& x){return x.ov_1to1;})
                << ", \"ov_pg_mean\": " << mean_of(a, [](const ArmResult& x){return x.ov_pg;})
                << ", \"fm_pg_mean\": " << mean_of(a, [](const ArmResult& x){return x.fm_pg;})
                << ", \"gflops_mean\": " << mean_of(a, [](const ArmResult& x){return x.gflops;})
                << ", \"flops_ratio\": " << mean_of(a, [](const ArmResult& x){return x.flops_ratio;})
                << ", \"acc_per_gflop\": " << mean_of(a, [](const ArmResult& x){return x.acc_per_gflop;})
                << ", \"quiet_r0_rate\": " << mean_of(a, [](const ArmResult& x){return x.quiet_r0;})
                << ", \"abs_r57_sensory\": " << mean_of(a, [](const ArmResult& x){return x.abs_r57_sensory;})
                << ", \"abs_r57_noinput\": " << mean_of(a, [](const ArmResult& x){return x.abs_r57_noinput;})
                << ", \"as_ratio_noinput\": " << mean_of(a, [](const ArmResult& x){return x.as_ratio_noinput;})
                << "}" << (a + 1 < NUM_ARMS ? "," : "") << "\n";
        }
        out << "  }\n}\n";
    }
    return 0;
}
