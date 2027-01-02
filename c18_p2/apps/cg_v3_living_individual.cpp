// Campaign 18 Phase II — Continuum-G v3 Real-Time Longitudinal Living Individual
// Runs ONE persistent ContinuumGV3 individual continuously for `duration_s` seconds (default 300s = 5 min),
// logging fine-grained per-cycle biography JSONL separating wall time, active compute ms, silent vs input
// cycles, autonomous silent reactions, earned 0-work quiet plateaus, distractor immunity, closed-loop
// refutation & cascading revision, 2-level specialization, retrospective reinterpretation, and real
// serialized checkpoint save/restore parity.

#include "../core/continuum_g_v3.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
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

struct LivingWorld {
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
        Vec z(D, 0.0);
        for (int i = 0; i < 23; ++i) z[i] = nd(rng) * 0.08;
        for (int k = 0; k < width; ++k) {
            int idx = (off + k) % 23;
            z[idx] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        }
        return matvec(Q, z);
    }
};

double best_pool_mse(const ContinuumGV3& cg, const Vec& tgt) {
    double bm = 1e9;
    for (const auto& n : cg.pool) if (!is_invalid_status(n.status)) bm = std::min(bm, vmse(n.x, tgt));
    return bm;
}

} // namespace

int main(int argc, char** argv) {
    int duration_s = (argc > 1) ? std::atoi(argv[1]) : 300;
    std::string bio_path = (argc > 2) ? argv[2] : "docs/campaign18_p2_evidence/biography_cg_v3_5m.jsonl";
    std::string ckpt_path = (argc > 3) ? argv[3] : "/tmp/c18_p2_build/cg_v3_life.ckpt";
    uint64_t seed = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 188001ULL;

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    LivingWorld w; w.init(rng);

    ConfigV3 cfg;
    cfg.dim = D; cfg.max_imag_slots = 128; cfg.max_depth = 3;
    ContinuumGV3 cg(cfg, seed + 19);

    Vec x_bird = w.sample(rng, 0, 6, -1.0);
    Vec x_heldout = w.sample(rng, 0, 6, 0.9);
    Vec x_heldout2 = w.sample(rng, 0, 6, -0.6);
    Vec x_old_orig = w.sample(rng, 0, 6, -0.8);
    Vec y_old_orig = w.T1_p(x_old_orig);

    // Read-only evaluation probes (NEVER given to cg!)
    Vec probe_h2 = w.T2(w.T1(x_bird));
    Vec probe_h3 = w.T3(probe_h2);
    Vec probe_t1p = w.T1_p(x_heldout);
    Vec probe_t1pp = w.T1_pp(x_heldout2);

    std::vector<std::pair<Vec, Vec>> infancy_buf;
    std::vector<Vec> dive1_x, dive1_y, dive2_x, dive2_y;
    int idx_old = -1;
    int q_parent = -1, qa_id = -1, qb_id = -1;
    bool q_active = false;
    int total_obs = 0;
    int total_silent_cycles = 0;
    int total_silent_reactions = 0;
    int total_quiet_cycles = 0;
    int total_refuted = 0;
    int total_cascaded = 0;
    double total_active_ms = 0.0;

    std::ofstream bio(bio_path);
    auto t_start = std::chrono::steady_clock::now();

    printf("=== Continuum-G v3 Living Individual Launch (duration=%ds, seed=%llu, D=%d) ===\n",
           duration_s, (unsigned long long)seed, D);
    fflush(stdout);

    // Scale phase boundaries proportionally to duration_s (exact schedule at 300s!)
    auto phase_s = [&](double frac) { return (int)std::round(frac * duration_s); };
    int p_inf_end   = phase_s(20.0 / 300.0);  // 0..20s: Infancy stream
    int p_sil1_end  = phase_s(75.0 / 300.0);  // 20..75s: Silent Epoch 1 (55s pure silence!)
    int p_dist_end  = phase_s(105.0 / 300.0); // 75..105s: Distractor storm (30s)
    int p_inq_end   = phase_s(135.0 / 300.0); // 105..135s: Inquiry & rare disambig + 50x flood
    int p_div1_end  = phase_s(165.0 / 300.0); // 135..165s: Distinguishing Wave 1 (T1 -> T1')
    int p_sil2_end  = phase_s(210.0 / 300.0); // 165..210s: Silent Epoch 2 (45s pure silence!)
    int p_div2_end  = phase_s(235.0 / 300.0); // 210..235s: Distinguishing Wave 2 (T1' -> T1'') + Tiny Cue
    // 235..300s: Silent Epoch 3 (65s pure silence!)

    for (int cyc = 0; cyc < duration_s; ++cyc) {
        auto cyc_t0 = std::chrono::steady_clock::now();
        int obs_this_cyc = 0;
        int reacts_this_cyc = 0;
        std::string phase = "unknown";
        bool is_silent = false;

        if (cyc < p_inf_end) {
            phase = "infancy_stream";
            // Stream 18 unsegmented noisy transitions/sec (T1, T2, T3 + NoisyTV)
            for (int k = 0; k < 5; ++k) {
                Vec x1 = w.sample(rng, 0, 8, 0.7), y1 = w.T1(x1);
                Vec x2 = w.sample(rng, 0, 12, -0.7), y2 = w.T2(x2);
                Vec x3 = w.sample(rng, 6, 12, 0.7), y3 = w.T3(x3);
                for (int d=0;d<D;++d) { y1[d]+=eps(rng); y2[d]+=eps(rng); y3[d]+=eps(rng); }
                infancy_buf.push_back({x1, y1});
                infancy_buf.push_back({x2, y2});
                infancy_buf.push_back({x3, y3});
                obs_this_cyc += 3;
            }
            for (int k = 0; k < 3; ++k) {
                Vec xn(D), yn(D); for (int d=0;d<D;++d) { xn[d]=bn(rng); yn[d]=bn(rng); }
                infancy_buf.push_back({xn, yn});
                obs_this_cyc++;
            }
            if (cyc == p_inf_end - 1) {
                std::shuffle(infancy_buf.begin(), infancy_buf.end(), rng);
                cg.acquire_operators_from_stream(infancy_buf);
                cg.add_grounded(x_bird, false, Vec(), 0.95);
                cg.add_grounded(x_heldout, false, Vec(), 0.0);  // starts QUIET!
                cg.add_grounded(x_heldout2, false, Vec(), 0.0); // starts QUIET!
                idx_old = cg.add_grounded(x_old_orig, true, y_old_orig, 0.0);
            }
        } else if (cyc < p_sil1_end) {
            phase = "silent_epoch_1";
            is_silent = true;
            // Pure ZERO-OBSERVATION silence: up to 1 Gillespie reaction per second so temporal dynamics are clearly visible!
            if (cg.step_reaction()) reacts_this_cyc++;
        } else if (cyc < p_dist_end) {
            phase = "distractor_storm";
            obs_this_cyc = 1;
            cg.observe_pertinence_cue(w.orth_dist);
            if (cg.step_reaction()) reacts_this_cyc++;
        } else if (cyc < p_inq_end) {
            phase = "closed_loop_inquiry";
            if (!q_active && cyc == p_dist_end) {
                q_active = cg.detect_epistemic_disagreement(0.15, q_parent, qa_id, qb_id);
                // 50x speculative flood tests provenance protection
                for (int f = 0; f < 50; ++f) {
                    Vec fx = w.sample(rng, 0, 6, 0.0), fy(D);
                    for (int d=0;d<D;++d) fy[d] = bn(rng) * 2.0;
                    cg.push_speculative_flood_item(fx, fy);
                }
            }
            // Stream 4 routine obs/s; 1 rare disambiguating obs at midpoint of inquiry phase!
            int rare_cyc = (p_dist_end + p_inq_end) / 2;
            for (int k = 0; k < 4; ++k) {
                bool is_rare = (cyc == rare_cyc && k == 0);
                Vec xo = is_rare ? x_bird : w.sample(rng, 12, 6, 1.5);
                Vec yo = is_rare ? w.T1(x_bird) : w.T3(xo);
                for (int d=0;d<D;++d) { xo[d]+=eps(rng); yo[d]+=eps(rng); }
                obs_this_cyc++;
                if (q_active) {
                    int ref_id = -1, conf_id = -1;
                    int nrev = cg.assimilate_disambiguating_obs(xo, yo, q_parent, qa_id, qb_id, ref_id, conf_id);
                    if (ref_id >= 0) { total_refuted++; total_cascaded += nrev; q_active = false; }
                }
            }
        } else if (cyc < p_div1_end) {
            phase = "distinguish_wave_1";
            for (int k = 0; k < 2; ++k) {
                Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_p(x);
                for (int d=0;d<D;++d) y[d]+=eps(rng);
                dive1_x.push_back(x); dive1_y.push_back(y);
                obs_this_cyc++;
            }
            if (cyc == p_div1_end - 1) {
                cg.specialize_from_experience(dive1_x, dive1_y);
            }
        } else if (cyc < p_sil2_end) {
            phase = "silent_epoch_2";
            is_silent = true;
            if (cg.step_reaction()) reacts_this_cyc++;
        } else if (cyc < p_div2_end) {
            phase = "distinguish_wave_2";
            for (int k = 0; k < 2; ++k) {
                Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_pp(x);
                for (int d=0;d<D;++d) y[d]+=eps(rng);
                dive2_x.push_back(x); dive2_y.push_back(y);
                obs_this_cyc++;
            }
            if (cyc == p_div2_end - 1) {
                cg.specialize_from_experience(dive2_x, dive2_y);
                cg.observe_pertinence_cue(w.pert_cue);
            }
        } else {
            phase = "silent_epoch_3";
            is_silent = true;
            if (cg.step_reaction()) reacts_this_cyc++;
        }

        total_obs += obs_this_cyc;
        if (is_silent) {
            total_silent_cycles++;
            total_silent_reactions += reacts_this_cyc;
        }
        double tot_prop = cg.total_propensity();
        bool in_quiet = (tot_prop <= 1e-12 && reacts_this_cyc == 0);
        if (is_silent && in_quiet) total_quiet_cycles++;

        int d1_cnt = 0, d2_cnt = 0, d3_cnt = 0, ref_cnt = 0, rev_cnt = 0;
        for (const auto& n : cg.pool) {
            if (is_invalid_status(n.status)) ref_cnt++;
            else {
                if (n.ancestor_supported || n.status == ST_SUPPORTED_ROOT) rev_cnt++;
                if (n.depth == 1) d1_cnt++;
                else if (n.depth == 2) d2_cnt++;
                else if (n.depth == 3) d3_cnt++;
            }
        }
        double old_err = (idx_old >= 0) ? cg.pool[idx_old].explained_mse : 1.0;
        double old_drift = (idx_old >= 0) ? (vnorm(vsub(cg.pool[idx_old].x, x_old_orig)) + vnorm(vsub(cg.pool[idx_old].y, y_old_orig))) : 0.0;
        double m_h2 = best_pool_mse(cg, probe_h2);
        double m_h3 = best_pool_mse(cg, probe_h3);
        double m_t1p = best_pool_mse(cg, probe_t1p);
        double m_t1pp = best_pool_mse(cg, probe_t1pp);

        double active_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cyc_t0).count();
        total_active_ms += active_ms;
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        bio << std::fixed << std::setprecision(5)
            << "{\"cyc\":" << cyc << ",\"wall_s\":" << wall_s << ",\"active_ms\":" << active_ms
            << ",\"phase\":\"" << phase << "\",\"is_silent\":" << (is_silent ? 1 : 0)
            << ",\"obs\":" << obs_this_cyc << ",\"reacts\":" << reacts_this_cyc
            << ",\"propensity\":" << tot_prop << ",\"in_quiet\":" << (in_quiet ? 1 : 0)
            << ",\"ops\":" << cg.ops.size() << ",\"pool\":" << cg.pool.size()
            << ",\"d1\":" << d1_cnt << ",\"d2\":" << d2_cnt << ",\"d3\":" << d3_cnt
            << ",\"refuted\":" << ref_cnt << ",\"revised\":" << rev_cnt
            << ",\"old_err\":" << old_err << ",\"old_drift\":" << old_drift
            << ",\"p_h2\":" << m_h2 << ",\"p_h3\":" << m_h3
            << ",\"p_t1p\":" << m_t1p << ",\"p_t1pp\":" << m_t1pp << "}\n";

        if (cyc % 30 == 0 || cyc == duration_s - 1 || cyc == p_inf_end || cyc == p_sil1_end ||
            cyc == p_dist_end || cyc == p_div1_end || cyc == p_div2_end) {
            printf("  [t=%3ds | %-19s] obs=%3d reacts=%d prop=%.3f ops=%zu pool=%3zu (d1=%2d d2=%2d d3=%2d) old=%.5f h2=%.5f h3=%.5f t1p=%.5f t1pp=%.5f\n",
                   cyc, phase.c_str(), total_obs, reacts_this_cyc, tot_prop, cg.ops.size(), cg.pool.size(),
                   d1_cnt, d2_cnt, d3_cnt, old_err, m_h2, m_h3, m_t1p, m_t1pp);
            fflush(stdout);
        }

        // Real-time pacing: sleep remaining portion of 1.0s cycle
        auto target_tp = t_start + std::chrono::milliseconds((cyc + 1) * 1000LL);
        auto now_tp = std::chrono::steady_clock::now();
        if (target_tp > now_tp) std::this_thread::sleep_until(target_tp);
    }

    // Save real serialized checkpoint & verify exact restoration parity!
    {
        std::ofstream cf(ckpt_path);
        cg.serialize(cf);
    }
    ContinuumGV3 restored(cfg, 0ULL);
    bool rest_ok = false;
    {
        std::ifstream cf(ckpt_path);
        rest_ok = ContinuumGV3::deserialize(cf, restored);
    }
    uint64_t h_orig = cg.state_hash(), h_rest = restored.state_hash();
    double total_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    printf("\n=== 5-Minute Living Individual Closeout Summary ===\n");
    printf("  Wall time           : %.2f s | Active compute: %.2f ms\n", total_wall_s, total_active_ms);
    printf("  Total obs           : %d | Ops acquired: %zu (base + specialized)\n", total_obs, cg.ops.size());
    printf("  Silent cycles       : %d total | Autonomous silent reactions: %d | Earned 0-work quiet cycles: %d\n",
           total_silent_cycles, total_silent_reactions, total_quiet_cycles);
    printf("  Inquiry closeout    : Refuted=%d | Cascaded revisions=%d | OldMem drift=%.6f\n",
           total_refuted, total_cascaded,
           (idx_old >= 0) ? (vnorm(vsub(cg.pool[idx_old].x, x_old_orig)) + vnorm(vsub(cg.pool[idx_old].y, y_old_orig))) : 0.0);
    printf("  Checkpoint restore  : %s (orig=%llu vs rest=%llu -> %s)\n",
           rest_ok ? "OK" : "FAIL", (unsigned long long)h_orig, (unsigned long long)h_rest,
           (rest_ok && h_orig == h_rest) ? "BIT-EXACT MATCH" : "MISMATCH");
    return 0;
}
