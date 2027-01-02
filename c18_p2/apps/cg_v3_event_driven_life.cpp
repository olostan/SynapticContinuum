// Campaign 18 Phase II — Continuum-G v3 True Timer-Free, Mode-Free Gillespie Event-Driven Life
// Core scientific principle:
//   - ZERO timers, ZERO fixed-rate polling, ZERO "silence mode" vs "stimulus mode" in the individual!
//   - Thinking flows strictly from native propensity Lambda(t) = sum_{i,j} lambda_{ij}(t; M_t):
//       * When Lambda > 0: next internal thought occurs at native Gillespie waiting time dt = -ln(u) / (rate_scale * Lambda).
//       * When Lambda == 0: dt = +infinity (true 0 Hz native dormancy until an external event raises Lambda > 0).
//   - External environment events arrive asynchronously on their own independent schedule; the individual
//     runs the EXACT SAME thinking law whether external stimuli are arriving or absent!

#include "../core/continuum_g_v3.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
constexpr int D = 24;
using Mat = std::vector<double>;

Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) { double s = 0; for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j]; r[i] = s; }
    return r;
}
Mat matmul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) { double a = A[i * D + k]; for (int j = 0; j < D; ++j) C[i * D + j] += a * B[k * D + j]; }
    return C;
}
Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}
Mat random_orthogonal(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, Vec(D, 0.0));
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) { double p = vdot(cols[j], cols[k]); for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i]; }
        double n = vnorm(cols[j]); for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0); for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

struct World {
    Mat Q, Qt, A1, A2, A3, Ad1, Ad2;
    Vec b1, b2, b3, bd1, bd2, orth_dist, pert_cue;
    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng); Qt = transpose(Q);
        auto make_rot = [&](int off, double t1, double t2, double t3) {
            Mat M(D * D, 0.0); for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto r = [&](int a, int b, double th) {
                M[a * D + a] = std::cos(th); M[a * D + b] = -std::sin(th);
                M[b * D + a] = std::sin(th); M[b * D + b] = std::cos(th);
            };
            r(off, off + 1, t1); r(off + 2, off + 3, t2); r(off + 4, off + 5, t3);
            return M;
        };
        Mat L1 = make_rot(0, 0.80, -0.70, 0.85);
        L1[0 * D + 6] = 0.50; L1[1 * D + 7] = -0.50;
        Vec lb1(D, 0.0); lb1[0] = 0.60; lb1[1] = -0.45; lb1[4] = 0.50;
        Mat L2 = make_rot(6, -0.85, 0.75, -0.65);
        L2[6 * D + 0] = 0.85; L2[7 * D + 1] = -0.80; L2[8 * D + 2] = 0.80; L2[9 * D + 3] = 0.85;
        Vec lb2(D, 0.0); lb2[6] = 0.50; lb2[10] = -0.55;
        Mat L3 = make_rot(12, 0.75, -0.80, 0.70);
        L3[12 * D + 6] = 0.90; L3[13 * D + 7] = -0.85; L3[14 * D + 8] = 0.85; L3[15 * D + 9] = -0.90;
        Vec lb3(D, 0.0); lb3[12] = 0.45; lb3[16] = -0.50;
        Mat Ld1(D * D, 0.0);
        Ld1[18 * D + 0] = 0.80; Ld1[19 * D + 1] = -0.75; Ld1[20 * D + 2] = 0.70;
        Vec lbd1(D, 0.0); lbd1[18] = 0.50; lbd1[19] = -0.40;
        Mat Ld2(D * D, 0.0);
        Ld2[21 * D + 3] = 0.85; Ld2[22 * D + 4] = -0.80;
        Vec lbd2(D, 0.0); lbd2[21] = -0.45; lbd2[22] = 0.55;

        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        Ad1 = matmul(matmul(Q, Ld1), Qt); bd1 = matvec(Q, lbd1);
        Ad2 = matmul(matmul(Q, Ld2), Qt); bd2 = matvec(Q, lbd2);
        Vec ld(D, 0.0); ld[23] = 5.0; orth_dist = matvec(Q, ld);
        Vec lp(D, 0.0); lp[0] = 0.20; pert_cue = matvec(Q, lp);
    }
    Vec T1(const Vec& x) const { return vadd(matvec(A1, x), b1); }
    Vec T2(const Vec& x) const { return vadd(matvec(A2, x), b2); }
    Vec T3(const Vec& x) const { return vadd(matvec(A3, x), b3); }
    Vec T1_p(const Vec& x) const { return vadd(T1(x), vadd(matvec(Ad1, x), bd1)); }
    Vec T1_pp(const Vec& x) const { return vadd(T1_p(x), vadd(matvec(Ad2, x), bd2)); }
    Vec sample(std::mt19937_64& rng, int off, int width, double shift = 0.0) const {
        std::normal_distribution<double> nd(0.0, 0.42);
        Vec z(D, 0.0); for (int i = 0; i < 23; ++i) z[i] = nd(rng) * 0.08;
        for (int k = 0; k < width; ++k) {
            int idx = (off + k) % 23;
            z[idx] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        }
        return matvec(Q, z);
    }
};

enum ExtKind {
    EXT_INFANCY_BATCH = 0,
    EXT_DISTRACTOR    = 1,
    EXT_INQUIRY_OBS   = 2,
    EXT_DIVE1_BATCH   = 3,
    EXT_DIVE2_BATCH   = 4,
    EXT_TINY_CUE      = 5
};

struct ExtEvent {
    double t_s = 0.0;
    ExtKind kind = EXT_INFANCY_BATCH;
    bool is_rare = false;
};

double best_pool_mse(const ContinuumGV3& cg, const Vec& tgt) {
    double bm = 1e9;
    for (const auto& n : cg.pool) if (!is_invalid_status(n.status)) bm = std::min(bm, vmse(n.x, tgt));
    return bm;
}

} // namespace

int main(int argc, char** argv) {
    double duration_s = (argc > 1) ? std::atof(argv[1]) : 300.0;
    std::string log_path = (argc > 2) ? argv[2] : "docs/campaign18_p2_evidence/events_cg_v3_gillespie_5m.jsonl";
    std::string ckpt_path = (argc > 3) ? argv[3] : "/tmp/c18_p2_build/cg_v3_gillespie_5m.ckpt";
    uint64_t seed = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 189001ULL;
    // Gillespie physical rate scale (events/sec per unit propensity): natural human-observable tempo (~0.35 Hz/unit)
    double rate_scale = (argc > 5) ? std::atof(argv[5]) : 0.35;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(1e-9, 1.0 - 1e-9);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    World w; w.init(rng);

    ConfigV3 cfg;
    cfg.dim = D; cfg.max_imag_slots = 128; cfg.max_depth = 3;
    ContinuumGV3 cg(cfg, seed + 19);

    Vec x_bird = w.sample(rng, 0, 6, -1.0);
    Vec x_heldout = w.sample(rng, 0, 6, 0.9);
    Vec x_heldout2 = w.sample(rng, 0, 6, -0.6);
    Vec x_old_orig = w.sample(rng, 0, 6, -0.8);
    Vec y_old_orig = w.T1_p(x_old_orig);

    Vec probe_h2 = w.T2(w.T1(x_bird));
    Vec probe_h3 = w.T3(probe_h2);
    Vec probe_t1p = w.T1_p(x_heldout);
    Vec probe_t1pp = w.T1_pp(x_heldout2);

    // Build asynchronous external environment event stream (COMPLETELY independent of individual's thinking!)
    // Includes rich stimulus bursts AND long zero-stimulus intervals — the individual's law NEVER changes!
    std::vector<ExtEvent> ext_queue;
    auto ts = [&](double frac) { return frac * duration_s; };
    // 1. Infancy stream: 12 batches over 0..18s
    for (int i = 0; i < 12; ++i) ext_queue.push_back({ts((1.5 * i) / 300.0), EXT_INFANCY_BATCH, false});
    // [18s..85s: 67s zero external events — individual thinks purely at native Gillespie rate until Lambda=0!]
    // 2. Orthogonal distractor storm: 6 high-norm bursts over 85..110s (individual stays at 0 Hz!)
    for (int i = 0; i < 6; ++i) ext_queue.push_back({ts((85.0 + 4.5 * i) / 300.0), EXT_DISTRACTOR, false});
    // 3. Routine + rare disambiguating observations over 115..140s (concurrent with any thinking!)
    for (int i = 0; i < 10; ++i) ext_queue.push_back({ts((115.0 + 2.5 * i) / 300.0), EXT_INQUIRY_OBS, (i == 5)});
    // 4. Distinguishing wave 1 (birds dive: T1 -> T1') arriving at 145..160s
    for (int i = 0; i < 4; ++i) ext_queue.push_back({ts((145.0 + 4.0 * i) / 300.0), EXT_DIVE1_BATCH, false});
    // [160s..215s: 55s zero external events — native Gillespie burst -> natural slowdown -> 0 Hz dormancy!]
    // 5. Distinguishing wave 2 (deep dive: T1' -> T1'') at 215..227s + tiny pertinent cue at 232s
    for (int i = 0; i < 4; ++i) ext_queue.push_back({ts((215.0 + 3.5 * i) / 300.0), EXT_DIVE2_BATCH, false});
    ext_queue.push_back({ts(232.0 / 300.0), EXT_TINY_CUE, false});
    // [232s..300s: 68s zero external events — native burst -> natural slowdown -> 0 Hz dormancy!]

    std::vector<std::pair<Vec, Vec>> infancy_buf;
    std::vector<Vec> dive1_x, dive1_y, dive2_x, dive2_y;
    int idx_old = -1;
    int q_parent = -1, qa_id = -1, qb_id = -1;
    bool q_active = false;
    bool infancy_done = false, dive1_done = false, dive2_done = false;

    int n_endo_events = 0, n_ext_events = 0, n_refuted = 0, n_cascaded = 0;
    int n_dormant_sleeps = 0;
    double total_dormant_s = 0.0, total_active_ms = 0.0;
    double min_endo_dt = 1e9, max_endo_dt = 0.0;

    std::ofstream elog(log_path);
    auto t_wall0 = std::chrono::steady_clock::now();
    double t_now = 0.0;
    size_t ext_idx = 0;

    printf("=== Continuum-G v3 Timer-Free Gillespie Event-Driven Life (duration=%.0fs, rate_scale=%.2f, seed=%llu) ===\n",
           duration_s, rate_scale, (unsigned long long)seed);
    fflush(stdout);

    while (t_now < duration_s) {
        double Lambda = cg.total_propensity();
        double dt_int = std::numeric_limits<double>::infinity();
        if (Lambda > 1e-12) {
            // Exact Gillespie continuous-time waiting time: faster when Lambda is high, slows naturally as Lambda -> 0!
            dt_int = -std::log(u01(rng)) / (rate_scale * Lambda);
        }
        double t_int = t_now + dt_int;
        double t_ext = (ext_idx < ext_queue.size()) ? ext_queue[ext_idx].t_s : duration_s;
        double t_next = std::min({t_int, t_ext, duration_s});

        bool dormant_wait = std::isinf(dt_int) && (t_next > t_now);
        if (dormant_wait) {
            n_dormant_sleeps++;
            total_dormant_s += (t_next - t_now);
        }

        // Sleep directly to the next true event (ZERO polling, ZERO fixed timer!)
        auto target_tp = t_wall0 + std::chrono::microseconds((int64_t)(t_next * 1e6));
        auto cur_tp = std::chrono::steady_clock::now();
        if (target_tp > cur_tp) std::this_thread::sleep_until(target_tp);

        double dt_actual = t_next - t_now;
        t_now = t_next;
        if (t_now >= duration_s - 1e-9 && ext_idx >= ext_queue.size()) break;

        auto ev_t0 = std::chrono::steady_clock::now();
        std::string ev_type;

        if (t_int < t_ext && t_int < duration_s) {
            // --- NATIVE ENDOGENOUS THOUGHT EVENT (same law whether external stimuli are present or absent!) ---
            ev_type = "ENDO_THOUGHT";
            cg.step_reaction();
            n_endo_events++;
            min_endo_dt = std::min(min_endo_dt, dt_actual);
            max_endo_dt = std::max(max_endo_dt, dt_actual);
        } else if (ext_idx < ext_queue.size() && t_ext <= duration_s) {
            // --- ASYNCHRONOUS EXTERNAL ENVIRONMENT EVENT ---
            const ExtEvent& ev = ext_queue[ext_idx++];
            n_ext_events++;
            if (ev.kind == EXT_INFANCY_BATCH) {
                ev_type = "EXT_INFANCY";
                for (int k = 0; k < 8; ++k) {
                    Vec x1 = w.sample(rng, 0, 8, 0.7), y1 = w.T1(x1);
                    Vec x2 = w.sample(rng, 0, 12, -0.7), y2 = w.T2(x2);
                    Vec x3 = w.sample(rng, 6, 12, 0.7), y3 = w.T3(x3);
                    for (int d=0;d<D;++d) { y1[d]+=eps(rng); y2[d]+=eps(rng); y3[d]+=eps(rng); }
                    infancy_buf.push_back({x1, y1}); infancy_buf.push_back({x2, y2}); infancy_buf.push_back({x3, y3});
                }
                for (int k = 0; k < 5; ++k) {
                    Vec xn(D), yn(D); for (int d=0;d<D;++d) { xn[d]=bn(rng); yn[d]=bn(rng); }
                    infancy_buf.push_back({xn, yn});
                }
                if (!infancy_done && infancy_buf.size() >= 340) {
                    infancy_done = true;
                    std::shuffle(infancy_buf.begin(), infancy_buf.end(), rng);
                    cg.acquire_operators_from_stream(infancy_buf);
                    cg.add_grounded(x_bird, false, Vec(), 0.95);
                    cg.add_grounded(x_heldout, false, Vec(), 0.0);
                    cg.add_grounded(x_heldout2, false, Vec(), 0.0);
                    idx_old = cg.add_grounded(x_old_orig, true, y_old_orig, 0.0);
                }
            } else if (ev.kind == EXT_DISTRACTOR) {
                ev_type = "EXT_DISTRACTOR";
                cg.observe_pertinence_cue(w.orth_dist);
            } else if (ev.kind == EXT_INQUIRY_OBS) {
                ev_type = ev.is_rare ? "EXT_RARE_DISAMBIG" : "EXT_ROUTINE_OBS";
                if (!q_active && n_refuted == 0) {
                    q_active = cg.detect_epistemic_disagreement(0.15, q_parent, qa_id, qb_id);
                    // 50x flood attack
                    for (int f = 0; f < 50; ++f) {
                        Vec fx = w.sample(rng, 0, 6, 0.0), fy(D);
                        for (int d=0;d<D;++d) fy[d] = bn(rng) * 2.0;
                        cg.push_speculative_flood_item(fx, fy);
                    }
                }
                Vec xo = ev.is_rare ? x_bird : w.sample(rng, 12, 6, 1.5);
                Vec yo = ev.is_rare ? w.T1(x_bird) : w.T3(xo);
                for (int d=0;d<D;++d) { xo[d]+=eps(rng); yo[d]+=eps(rng); }
                if (q_active) {
                    int ref_id = -1, conf_id = -1;
                    int nrev = cg.assimilate_disambiguating_obs(xo, yo, q_parent, qa_id, qb_id, ref_id, conf_id);
                    if (ref_id >= 0) { n_refuted++; n_cascaded += nrev; q_active = false; }
                }
            } else if (ev.kind == EXT_DIVE1_BATCH) {
                ev_type = "EXT_DIVE1";
                for (int k = 0; k < 12; ++k) {
                    Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_p(x);
                    for (int d=0;d<D;++d) y[d]+=eps(rng);
                    dive1_x.push_back(x); dive1_y.push_back(y);
                }
                if (!dive1_done && dive1_x.size() >= 48) {
                    dive1_done = true;
                    cg.specialize_from_experience(dive1_x, dive1_y);
                }
            } else if (ev.kind == EXT_DIVE2_BATCH) {
                ev_type = "EXT_DIVE2";
                for (int k = 0; k < 12; ++k) {
                    Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_pp(x);
                    for (int d=0;d<D;++d) y[d]+=eps(rng);
                    dive2_x.push_back(x); dive2_y.push_back(y);
                }
                if (!dive2_done && dive2_x.size() >= 48) {
                    dive2_done = true;
                    cg.specialize_from_experience(dive2_x, dive2_y);
                }
            } else if (ev.kind == EXT_TINY_CUE) {
                ev_type = "EXT_TINY_CUE";
                cg.observe_pertinence_cue(w.pert_cue);
            }
        } else {
            break;
        }

        double active_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ev_t0).count();
        total_active_ms += active_ms;
        double new_lam = cg.total_propensity();
        double old_err = (idx_old >= 0) ? cg.pool[idx_old].explained_mse : 1.0;
        double m_h2 = best_pool_mse(cg, probe_h2);
        double m_h3 = best_pool_mse(cg, probe_h3);
        double m_t1p = best_pool_mse(cg, probe_t1p);
        double m_t1pp = best_pool_mse(cg, probe_t1pp);

        elog << std::fixed << std::setprecision(5)
             << "{\"t_s\":" << t_now << ",\"dt_s\":" << dt_actual << ",\"type\":\"" << ev_type
             << "\",\"dormant_before\":" << (dormant_wait ? 1 : 0)
             << ",\"lam_after\":" << new_lam << ",\"ops\":" << cg.ops.size() << ",\"pool\":" << cg.pool.size()
             << ",\"old_err\":" << old_err << ",\"h2\":" << m_h2 << ",\"h3\":" << m_h3
             << ",\"t1p\":" << m_t1p << ",\"t1pp\":" << m_t1pp << "}\n";

        if (ev_type != "ENDO_THOUGHT" || n_endo_events % 25 == 0 || new_lam <= 1e-12) {
            printf("  [t=%6.2fs | dt=%5.2fs | %-17s] lam=%6.2f ops=%zu pool=%3zu old=%.5f h2=%.5f h3=%.5f t1p=%.5f t1pp=%.5f%s\n",
                   t_now, dt_actual, ev_type.c_str(), new_lam, cg.ops.size(), cg.pool.size(),
                   old_err, m_h2, m_h3, m_t1p, m_t1pp,
                   (new_lam <= 1e-12 && ev_type == "ENDO_THOUGHT") ? "  <-- 0Hz DORMANT!" : "");
            fflush(stdout);
        }
    }

    // Real serialized checkpoint + exact hash check
    { std::ofstream cf(ckpt_path); cg.serialize(cf); }
    ContinuumGV3 restored(cfg, 0ULL);
    bool rest_ok = false;
    { std::ifstream cf(ckpt_path); rest_ok = ContinuumGV3::deserialize(cf, restored); }
    uint64_t h_orig = cg.state_hash(), h_rest = restored.state_hash();
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();

    printf("\n=== Timer-Free Gillespie Event-Driven Life Closeout ===\n");
    printf("  Wall time            : %.2f s | Active compute: %.2f ms\n", wall_s, total_active_ms);
    printf("  Events               : ENDO_THOUGHT=%d | EXT_EVENT=%d (ZERO polling ticks!)\n", n_endo_events, n_ext_events);
    printf("  Native Gillespie dt  : min=%.4fs | max=%.4fs (adapts continuously to modulation/propensity!)\n",
           min_endo_dt, max_endo_dt);
    printf("  True 0Hz Dormancy    : %d dormant intervals totaling %.2f s (%.1f%% of life at 0 CPU work!)\n",
           n_dormant_sleeps, total_dormant_s, 100.0 * total_dormant_s / std::max(1.0, wall_s));
    printf("  Inquiry & Provenance : Refuted=%d | Cascaded=%d | OldMem drift=%.6f\n",
           n_refuted, n_cascaded,
           (idx_old >= 0) ? (vnorm(vsub(cg.pool[idx_old].x, x_old_orig)) + vnorm(vsub(cg.pool[idx_old].y, y_old_orig))) : 0.0);
    printf("  Checkpoint restore   : %s (orig=%llu vs rest=%llu -> %s)\n",
           rest_ok ? "OK" : "FAIL", (unsigned long long)h_orig, (unsigned long long)h_rest,
           (rest_ok && h_orig == h_rest) ? "BIT-EXACT MATCH" : "MISMATCH");
    return 0;
}
