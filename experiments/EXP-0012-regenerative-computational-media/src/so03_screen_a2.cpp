#include "so03_family_a2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

static inline bool step_a2(const So02Graph& g, FamilyA2State& st, const FamilyA2Config& cfg,
                           PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                           uint64_t step_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    return step_family_a2(g, st, cfg, pool, iv, step_seed, shuf_target_a, shuf_drive_mag);
}

static bool cue_a2(const So02Graph& g, FamilyA2State& st, const FamilyA2Config& cfg,
                   PersistentPool& pool, int branch, uint32_t steps,
                   uint64_t seed_base, float amp_scale = 1.0f,
                   So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.p2.s, branch, t, amp_scale);
        if (!step_a2(g, st, cfg, pool, iv, seed_base + t)) return false;
    }
    return true;
}

struct TransSummary {
    int total = 0, early = 0, mid = 0, late = 0;
    int b_rec = 0, latched = 0;
    double d_dir = 0, entropy = 0;
};

static TransSummary summarize_contig(const ContiguousEventDetector& det, uint32_t t_sil,
                                     const std::array<int, 4>& fwd_next) {
    TransSummary s;
    s.total = static_cast<int>(det.events.size());
    s.latched = static_cast<int>(det.latched_count);
    uint32_t w1 = t_sil / 3, w2 = (2 * t_sil) / 3;
    int fwd_all = 0, rev_all = 0, tot_all = 0;
    int tmat[4][4] = {};
    for (size_t i = 0; i < det.events.size(); ++i) {
        const auto& ev = det.events[i];
        if (ev.b_winner >= 0) s.b_rec++;
        int widx = (ev.t_start < w1) ? 0 : (ev.t_start < w2 ? 1 : 2);
        if (ev.t_start >= 200 && widx == 0) s.early++;
        else if (widx == 1) s.mid++;
        else if (widx == 2) s.late++;
        if (i > 0) {
            int p = det.events[i - 1].winner, c = ev.winner;
            if (p != c) {
                tot_all++; tmat[p][c]++;
                if (fwd_next[p] == c) fwd_all++;
                if (fwd_next[c] == p) rev_all++;
            }
        }
    }
    if (tot_all > 0) {
        s.d_dir = static_cast<double>(fwd_all - rev_all) / tot_all;
        double H = 0;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) if (tmat[a][b] > 0) {
                double p = static_cast<double>(tmat[a][b]) / tot_all;
                H -= p * std::log2(p);
            }
        }
        s.entropy = H;
    }
    return s;
}

struct PhaseProbeRes {
    double min_a_mar = 1e9, mean_a_mar = 0.0;
    double min_b_mar = 1e9, mean_b_mar = 0.0;
    int a_ok = 0, phase_4of4 = 0;
};

static bool run_multiphase_probe(const So02Graph& g, const FamilyA2State& st_in, const FamilyA2Config& cfg,
                                 PersistentPool& pool, uint64_t seed_base, PhaseProbeRes& out) {
    FamilyA2State anchor = st_in;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_ab_means(g, anchor.p2.s);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) {
            low_cnt++;
            if (low_cnt >= 2) break;
        }
        if (!step_a2(g, anchor, cfg, pool, So02Intervention::NONE, seed_base + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    double sum_a = 0.0, sum_b = 0.0;
    int total_probes = 0;

    for (size_t pi = 0; pi < waits.size(); ++pi) {
        FamilyA2State ph_st = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!step_a2(g, ph_st, cfg, pool, So02Intervention::NONE, seed_base + 1000 + pi * 100 + w)) return false;
        }
        int br_wins = 0;
        for (int br = 0; br < 4; ++br) {
            FamilyA2State pr = ph_st;
            double best_a = -1e9, best_b = -1e9;
            int best_aw = -1;
            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so02_cue(g, pr.p2.s, br, t, 1.0f);
                if (t >= 18 && t <= 42) {
                    auto sm = sample_ab_means(g, pr.p2.s);
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = 0;
                    for (int k = 0; k < 4; ++k) {
                        if (sm.a[k] > sm.a[aw]) aw = k;
                        if (k != br) a2 = std::max(a2, sm.a[k]);
                    }
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (t >= 30 && t <= 55) {
                    auto sm = sample_ab_means(g, pr.p2.s);
                    double b1 = 0.0, b2 = 0.0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    best_b = std::max(best_b, b1 - b2);
                }
                if (t < 55) {
                    if (!step_a2(g, pr, cfg, pool, So02Intervention::NONE, seed_base + 5000 + pi * 500 + br * 100 + t)) return false;
                }
            }
            if (best_aw == br && best_a > 0.05) { out.a_ok++; br_wins++; }
            out.min_a_mar = std::min(out.min_a_mar, best_a);
            out.min_b_mar = std::min(out.min_b_mar, best_b);
            sum_a += best_a; sum_b += best_b; total_probes++;
        }
        if (br_wins == 4) out.phase_4of4++;
    }
    out.mean_a_mar = sum_a / total_probes;
    out.mean_b_mar = sum_b / total_probes;
    return true;
}

struct VariantMetrics {
    std::string name;
    // Test 1 & 5
    double t1_min_a = 0, t1_mn_a = 0, t1_min_b = 0, t1_acc = 0, t1_4of4 = 0;
    double t5_sil1_d = 0, t5_sil2_d = 0, t5_aged_a = 0, t5_acc = 0;
    // Test 2
    double t2_hn_d = 0, t2_hn_H = 0, t2_hn_ev = 0;
    double t2_hs_d = 0, t2_hs_H = 0, t2_hs_ev = 0;
    double t2_p1f_d = 0, t2_p1f_H = 0, t2_p1r_d = 0;
    double t2_p2f_d = 0, t2_p2f_H = 0, t2_p2r_d = 0;
    // Test 3
    double t3_ev = 0, t3_e = 0, t3_m = 0, t3_l = 0, t3_lat = 0, t3_H = 0, t3_brec = 0;
    // Test 4 (Std ITI 550 & Short NONE ITI 200)
    double s_noid_ua = 0, s_int_ua = 0, s_cut_ua = 0, s_pas_ua = 0, s_ratio = 0;
    double s_noid_ub = 0, s_int_ub = 0, s_cut_ub = 0, s_pas_ub = 0;
    double n_noid_ua = 0, n_int_ua = 0, n_cut_ua = 0, n_pas_ua = 0, n_ratio = 0;
    double n_noid_ub = 0, n_int_ub = 0, n_cut_ub = 0, n_pas_ub = 0;
    // Test 6 (G2 Replay & r2b2r_del)
    double g2_rx = 0, g2_interact = 0, g2_cut_bgb = 0, g2_cut_a2b = 0;
    double r2b_055 = 0, r2b_062 = 0;
    double wall_sec = 0;
};

static bool eval_variant(const std::string& name, const FamilyA2Config& cfg,
                         const std::vector<uint64_t>& seeds, PersistentPool& pool,
                         VariantMetrics& out) {
    auto t0 = std::chrono::steady_clock::now();
    out = VariantMetrics{};
    out.name = name;
    const uint32_t N = 16384;
    const std::array<int, 4> canon_fwd = {1, 2, 3, 0};
    double ns = static_cast<double>(seeds.size());

    for (uint64_t seed : seeds) {
        auto g = build_so02_graph(N, 1, seed, cfg.p2.base.b_angle_jitter);
        FamilyA2State base;
        base.init(g, cfg, seed);
        for (uint32_t t = 0; t < 400; ++t) {
            if (!step_a2(g, base, cfg, pool, So02Intervention::CUT_BG_TO_A, seed + t)) return false;
        }

        // --- Sub-ceiling r2b2r_del (amp = 0.55, 0.62) ---
        auto meas_r2b = [&](float amp, uint64_t sb, double& del) -> bool {
            FamilyA2State s_int = base, s_cut = base;
            double pk_i = 0, pk_c = 0;
            for (uint32_t t = 0; t < 50; ++t) {
                if (t <= 16) { inject_so02_cue(g, s_int.p2.s, 1, t, amp); inject_so02_cue(g, s_cut.p2.s, 1, t, amp); }
                if (!step_a2(g, s_int, cfg, pool, So02Intervention::NONE, sb + t)) return false;
                if (!step_a2(g, s_cut, cfg, pool, So02Intervention::CUT_REC_A_TO_BG_A, sb + t)) return false;
                pk_i = std::max(pk_i, sample_ab_means(g, s_int.p2.s).a[1]);
                pk_c = std::max(pk_c, sample_ab_means(g, s_cut.p2.s).a[1]);
            }
            del = pk_i - pk_c;
            return true;
        };
        double d55 = 0, d62 = 0;
        if (!meas_r2b(0.55f, seed + 3000, d55)) return false;
        if (!meas_r2b(0.62f, seed + 3200, d62)) return false;
        out.r2b_055 += d55 / ns;
        out.r2b_062 += d62 / ns;

        // --- Fixed G2 Replay (t=0 during A0 emission) ---
        {
            FamilyA2State rec_st = base;
            if (!cue_a2(g, rec_st, cfg, pool, 0, 25, seed + 5000, 1.0f, So02Intervention::NONE)) return false;
            std::vector<std::vector<float>> rec_x(160), rec_y(160);
            for (uint32_t t = 0; t < 160; ++t) {
                if (!step_a2(g, rec_st, cfg, pool, So02Intervention::NONE, seed + 5200 + t)) return false;
                rec_x[t].resize(N); rec_y[t].resize(N);
                for (uint32_t i = 0; i < N; ++i) {
                    if (g.role[i] == 6) { rec_x[t][i] = rec_st.p2.s.a[i]; rec_y[t][i] = rec_st.p2.s.r[i]; }
                }
            }
            auto run_rep = [&](So02Intervention iv, bool ctx_boost, uint64_t sb,
                               std::vector<std::array<double, 4>>& tr) -> bool {
                FamilyA2State st = base;
                tr.resize(160);
                for (uint32_t t = 0; t < 160; ++t) {
                    for (uint32_t i = 0; i < N; ++i) {
                        if (g.role[i] == 6) { st.p2.s.a[i] = rec_x[t][i]; st.p2.s.r[i] = rec_y[t][i]; }
                    }
                    if (ctx_boost && t < 60) {
                        for (uint32_t idx : g.b_ctx_port) st.p2.s.a[idx] = std::clamp(st.p2.s.a[idx] + 0.35f, -1.5f, 1.5f);
                    }
                    if (!step_a2(g, st, cfg, pool, iv, sb + t)) return false;
                    tr[t] = sample_ab_means(g, st.p2.s).b;
                }
                return true;
            };
            std::vector<std::array<double, 4>> r_base, r_ctx, r_bgb, r_a2b, r_shuf;
            if (!run_rep(So02Intervention::CUT_A_TO_E, false, seed + 6000, r_base)) return false;
            if (!run_rep(So02Intervention::CUT_A_TO_E, true,  seed + 6000, r_ctx)) return false;
            if (!run_rep(So02Intervention::CUT_BG_B_TO_REC_B, false, seed + 6500, r_bgb)) return false;
            if (!run_rep(So02Intervention::CUT_A_TO_B, false, seed + 7000, r_a2b)) return false;
            if (!run_rep(So02Intervention::SHUFFLE_E_DIRECTION, false, seed + 7500, r_shuf)) return false;
            double rx = 0, inter = 0, cbgb = 0, ca2b = 0;
            for (uint32_t t = 0; t < 160; ++t) {
                for (int k = 0; k < 4; ++k) {
                    rx = std::max(rx, std::abs(r_shuf[t][k] - r_base[t][k])); // check shuf vs base? Wait: rx_diff is a->e cut vs base; let's check both
                    inter = std::max(inter, std::abs(r_ctx[t][k] - r_base[t][k]));
                    cbgb = std::max(cbgb, r_bgb[t][k]);
                    ca2b = std::max(ca2b, r_a2b[t][k]);
                }
            }
            out.g2_rx += rx / ns;
            out.g2_interact += inter / ns;
            out.g2_cut_bgb += cbgb / ns;
            out.g2_cut_a2b += ca2b / ns;
        }

        // --- Test 1: Arbitrary-Phase Aged Intact Sensory Probe ---
        {
            FamilyA2State st = base;
            uint64_t sc = seed + 10000;
            for (int r = 0; r < 5; ++r)
                for (int c : {0, 1, 2, 3}) {
                    if (!cue_a2(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            for (uint32_t t = 0; t < 3000; ++t)
                if (!step_a2(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
            PhaseProbeRes pr;
            if (!run_multiphase_probe(g, st, cfg, pool, seed + 20000, pr)) return false;
            out.t1_min_a += pr.min_a_mar / ns; out.t1_mn_a += pr.mean_a_mar / ns;
            out.t1_min_b += pr.min_b_mar / ns; out.t1_acc += (pr.a_ok / 16.0) / ns;
            out.t1_4of4 += pr.phase_4of4 / ns;
        }

        // --- Test 2: G3 Specificity & Lock-In ---
        {
            auto run_g3_seq = [&](const std::vector<int>& seq, bool common_age_none,
                                  const std::array<int, 4>& fwd_next, uint64_t sb, TransSummary& ts) -> bool {
                FamilyA2State st = base;
                uint64_t sc = sb;
                if (common_age_none) {
                    for (uint32_t t = 0; t < 20 * 105; ++t)
                        if (!step_a2(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                } else {
                    for (int c : seq) {
                        if (!cue_a2(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                        sc += 200;
                    }
                }
                ContiguousEventDetector det;
                for (uint32_t t = 0; t < 2500; ++t) {
                    if (!step_a2(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                    det.update(t, sample_ab_means(g, st.p2.s));
                }
                det.finalize(2500);
                ts = summarize_contig(det, 2500, fwd_next);
                return true;
            };
            TransSummary ts_none, ts_p1f, ts_p1r, ts_shuf, ts_p2f, ts_p2r;
            if (!run_g3_seq({}, true, canon_fwd, seed + 100000, ts_none)) return false;
            out.t2_hn_d += std::abs(ts_none.d_dir) / ns; out.t2_hn_H += ts_none.entropy / ns; out.t2_hn_ev += ts_none.total / ns;

            std::array<int, 4> p1 = {0, 2, 1, 3}, p1_next = {};
            for (int k = 0; k < 4; ++k) p1_next[p1[k]] = p1[(k + 1) % 4];
            std::vector<int> p1_fwd, p1_rev, p1_shuf;
            for (int r = 0; r < 5; ++r) {
                for (int k = 0; k < 4; ++k) p1_fwd.push_back(p1[k]);
                for (int k = 3; k >= 0; --k) p1_rev.push_back(p1[k]);
            }
            std::array<int, 20> bal_idx = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2};
            for (int idx : bal_idx) p1_shuf.push_back(p1[idx]);
            if (!run_g3_seq(p1_fwd, false, p1_next, seed + 110000, ts_p1f)) return false;
            if (!run_g3_seq(p1_rev, false, p1_next, seed + 120000, ts_p1r)) return false;
            if (!run_g3_seq(p1_shuf, false, p1_next, seed + 130000, ts_shuf)) return false;
            out.t2_p1f_d += ts_p1f.d_dir / ns; out.t2_p1f_H += ts_p1f.entropy / ns; out.t2_p1r_d += ts_p1r.d_dir / ns;
            out.t2_hs_d += std::abs(ts_shuf.d_dir) / ns; out.t2_hs_H += ts_shuf.entropy / ns; out.t2_hs_ev += ts_shuf.total / ns;

            std::array<int, 4> p2 = {2, 0, 3, 1}, p2_next = {};
            for (int k = 0; k < 4; ++k) p2_next[p2[k]] = p2[(k + 1) % 4];
            std::vector<int> p2_fwd, p2_rev;
            for (int r = 0; r < 5; ++r) {
                for (int k = 0; k < 4; ++k) p2_fwd.push_back(p2[k]);
                for (int k = 3; k >= 0; --k) p2_rev.push_back(p2[k]);
            }
            if (!run_g3_seq(p2_fwd, false, p2_next, seed + 140000, ts_p2f)) return false;
            if (!run_g3_seq(p2_rev, false, p2_next, seed + 150000, ts_p2r)) return false;
            out.t2_p2f_d += ts_p2f.d_dir / ns; out.t2_p2f_H += ts_p2f.entropy / ns; out.t2_p2r_d += ts_p2r.d_dir / ns;
        }

        // --- Test 3: G1 Cold_6k Vitality ---
        {
            FamilyA2State st = base;
            ContiguousEventDetector det;
            for (uint32_t t = 0; t < 6000; ++t) {
                if (!step_a2(g, st, cfg, pool, So02Intervention::NONE, seed + 200000 + t)) return false;
                det.update(t, sample_ab_means(g, st.p2.s));
            }
            det.finalize(6000);
            auto ts = summarize_contig(det, 6000, canon_fwd);
            out.t3_ev += ts.total / ns; out.t3_e += ts.early / ns; out.t3_m += ts.mid / ns;
            out.t3_l += ts.late / ns; out.t3_lat += ts.latched / ns; out.t3_H += ts.entropy / ns; out.t3_brec += ts.b_rec / ns;
        }

        // --- Test 4: G4 Offline Utility (Std ITI 550 & 100% NONE short ITI 200, U_A_sub & U_B_sub) ---
        {
            std::array<std::array<int, 4>, 4> perms = {{{0,1,2,3}, {1,2,3,0}, {2,3,0,1}, {3,0,1,2}}};
            auto run_g4_suite = [&](So02Intervention iti_iv, uint32_t iti_steps,
                                    double& noid_ua, double& int_ua, double& cut_ua, double& pas_ua, double& ratio_xz_xw,
                                    double& noid_ub, double& int_ub, double& cut_ub, double& pas_ub) -> bool {
                double s_nu=0, s_iu=0, s_cu=0, s_pu=0, s_rat=0;
                double s_nb=0, s_ib=0, s_cb=0, s_pb=0;
                for (size_t vi = 0; vi < 4; ++vi) {
                    int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
                    uint64_t vb = seed + 300000 + (iti_iv == So02Intervention::NONE ? 400000 : 0) + vi * 50000;
                    FamilyA2State exp = base;
                    uint64_t sc = vb;
                    for (int rep = 0; rep < 3; ++rep) {
                        if (!cue_a2(g, exp, cfg, pool, X, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        if (!cue_a2(g, exp, cfg, pool, Y, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        for (uint32_t t = 0; t < iti_steps; ++t) if (!step_a2(g, exp, cfg, pool, iti_iv, sc++)) return false;
                        if (!cue_a2(g, exp, cfg, pool, Y, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        if (!cue_a2(g, exp, cfg, pool, Z, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        for (uint32_t t = 0; t < iti_steps; ++t) if (!step_a2(g, exp, cfg, pool, iti_iv, sc++)) return false;
                        if (!cue_a2(g, exp, cfg, pool, W, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        for (uint32_t t = 0; t < iti_steps; ++t) if (!step_a2(g, exp, cfg, pool, iti_iv, sc++)) return false;
                    }
                    auto run_arm = [&](uint32_t t_sil, So02Intervention sil_iv, uint64_t sb,
                                       double& ua_sub, double& ub_sub, double& rat) -> bool {
                        FamilyA2State st = exp;
                        for (uint32_t t = 0; t < t_sil; ++t) {
                            if (!step_a2(g, st, cfg, pool, sil_iv, sb + t)) return false;
                        }
                        auto wf = extract_p2_total_w(g, st.p2, cfg.p2);
                        rat = wf[X][Z] / std::max(1e-4, wf[X][W]);

                        double ua_s = 0, ub_s = 0;
                        FamilyA2State cur = st;
                        int bz = (Z + 3) % 4, bw = (W + 3) % 4;
                        for (int ph = 0; ph < 3; ++ph) {
                            if (t_sil > 0 || ph > 0) {
                                for (uint32_t w = 0; w < 220; ++w) {
                                    auto sm = sample_ab_means(g, cur.p2.s);
                                    if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                                    if (!step_a2(g, cur, cfg, pool, So02Intervention::NONE, sb + 5000 + ph * 600 + w)) return false;
                                }
                            }
                            FamilyA2State sp = cur, snp = cur;
                            double za = 0, wa = 0, zan = 0, wan = 0;
                            double zb = 0, wb = 0, zbn = 0, wbn = 0;
                            for (uint32_t t = 0; t < 225; ++t) {
                                if (t <= 16) inject_so02_cue(g, sp.p2.s, X, t, 1.0f);
                                if (!step_a2(g, sp,  cfg, pool, So02Intervention::NONE, sb + 8000 + ph * 600 + t)) return false;
                                if (!step_a2(g, snp, cfg, pool, So02Intervention::NONE, sb + 8000 + ph * 600 + t)) return false;
                                if (t >= 60 && t <= 160) {
                                    auto mp = sample_ab_means(g, sp.p2.s), mnp = sample_ab_means(g, snp.p2.s);
                                    za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                                    zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                                }
                                if (t >= 60 && t <= 220) {
                                    auto mp = sample_ab_means(g, sp.p2.s), mnp = sample_ab_means(g, snp.p2.s);
                                    zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]);
                                    zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                                }
                            }
                            ua_s += ((za - zan) - (wa - wan));
                            ub_s += ((zb - zbn) - (wb - wbn));
                            for (uint32_t adv = 0; adv < 80; ++adv)
                                if (!step_a2(g, cur, cfg, pool, So02Intervention::NONE, sb + 11000 + ph * 600 + adv)) return false;
                        }
                        ua_sub = ua_s / 3.0; ub_sub = ub_s / 3.0;
                        return true;
                    };
                    double u_no=0, b_no=0, r_no=0, u_in=0, b_in=0, r_in=0, u_cu=0, b_cu=0, r_cu=0, u_pa=0, b_pa=0, r_pa=0;
                    if (!run_arm(0,    So02Intervention::NONE,        vb + 5000,  u_no, b_no, r_no)) return false;
                    if (!run_arm(3500, So02Intervention::NONE,        vb + 10000, u_in, b_in, r_in)) return false;
                    if (!run_arm(3500, So02Intervention::CUT_INTER_A, vb + 20000, u_cu, b_cu, r_cu)) return false;
                    if (!run_arm(3500, So02Intervention::CUT_BG_TO_A, vb + 30000, u_pa, b_pa, r_pa)) return false;
                    s_nu += u_no; s_iu += u_in; s_cu += u_cu; s_pu += u_pa; s_rat += r_in;
                    s_nb += b_no; s_ib += b_in; s_cb += b_cu; s_pb += b_pa;
                }
                noid_ua = s_nu / 4.0; int_ua = s_iu / 4.0; cut_ua = s_cu / 4.0; pas_ua = s_pu / 4.0; ratio_xz_xw = s_rat / 4.0;
                noid_ub = s_nb / 4.0; int_ub = s_ib / 4.0; cut_ub = s_cb / 4.0; pas_ub = s_pb / 4.0;
                return true;
            };
            double snu=0, siu=0, scu=0, spu=0, srat=0, snb=0, sib=0, scb=0, spb=0;
            if (!run_g4_suite(So02Intervention::CUT_BG_TO_A, 550, snu, siu, scu, spu, srat, snb, sib, scb, spb)) return false;
            out.s_noid_ua += snu/ns; out.s_int_ua += siu/ns; out.s_cut_ua += scu/ns; out.s_pas_ua += spu/ns; out.s_ratio += srat/ns;
            out.s_noid_ub += snb/ns; out.s_int_ub += sib/ns; out.s_cut_ub += scb/ns; out.s_pas_ub += spb/ns;

            double nnu=0, niu=0, ncu=0, npu=0, nrat=0, nnb=0, nib=0, ncb=0, npb=0;
            if (!run_g4_suite(So02Intervention::NONE, 200, nnu, niu, ncu, npu, nrat, nnb, nib, ncb, npb)) return false;
            out.n_noid_ua += nnu/ns; out.n_int_ua += niu/ns; out.n_cut_ua += ncu/ns; out.n_pas_ua += npu/ns; out.n_ratio += nrat/ns;
            out.n_noid_ub += nnb/ns; out.n_int_ub += nib/ns; out.n_cut_ub += ncb/ns; out.n_pas_ub += npb/ns;
        }

        // --- Test 5: Cross-Regime Reversal + Multi-Phase Probe ---
        {
            FamilyA2State st = base;
            uint64_t sc = seed + 800000;
            for (int r = 0; r < 5; ++r)
                for (int c : {0, 1, 2, 3}) {
                    if (!cue_a2(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            ContiguousEventDetector d1;
            for (uint32_t t = 0; t < 2500; ++t) {
                if (!step_a2(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                d1.update(t, sample_ab_means(g, st.p2.s));
            }
            d1.finalize(2500);
            auto ts1 = summarize_contig(d1, 2500, canon_fwd);

            for (int r = 0; r < 8; ++r)
                for (int c : {3, 2, 1, 0}) {
                    if (!cue_a2(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            ContiguousEventDetector d2;
            for (uint32_t t = 0; t < 3000; ++t) {
                if (!step_a2(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                d2.update(t, sample_ab_means(g, st.p2.s));
            }
            d2.finalize(3000);
            auto ts2 = summarize_contig(d2, 3000, canon_fwd);

            PhaseProbeRes pr;
            if (!run_multiphase_probe(g, st, cfg, pool, seed + 900000, pr)) return false;
            out.t5_sil1_d += ts1.d_dir / ns; out.t5_sil2_d += ts2.d_dir / ns;
            out.t5_aged_a += pr.min_a_mar / ns; out.t5_acc += (pr.a_ok / 16.0) / ns;
        }
    }
    out.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static void print_tables(const std::vector<VariantMetrics>& ms) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n=== T1 (Aged Intact) & T5 (Cross-Regime) & T6 (G2 Replay / r2b2r) ===\n";
    std::cout << std::left << std::setw(14) << "Variant"
              << " | " << std::setw(7) << "T1_mnA" << std::setw(7) << "T1_minA" << std::setw(7) << "T1_acc" << std::setw(5) << "4/4"
              << " | " << std::setw(7) << "T5_S1" << std::setw(7) << "T5_S2" << std::setw(8) << "T5_minA" << std::setw(7) << "T5_acc"
              << " | " << std::setw(7) << "G2_int" << std::setw(7) << "r2b55" << std::setw(7) << "r2b62" << " | sec\n";
    for (const auto& m : ms) {
        std::cout << std::left << std::setw(14) << m.name
                  << " | " << std::setw(7) << m.t1_mn_a << std::setw(7) << m.t1_min_a << std::setw(7) << m.t1_acc << std::setw(5) << m.t1_4of4
                  << " | " << std::setw(7) << m.t5_sil1_d << std::setw(7) << m.t5_sil2_d << std::setw(8) << m.t5_aged_a << std::setw(7) << m.t5_acc
                  << " | " << std::setw(7) << m.g2_interact << std::setw(7) << m.r2b_055 << std::setw(7) << m.r2b_062 << " | " << m.wall_sec << "\n";
    }

    std::cout << "\n=== T2 (G3 Specificity) & T3 (G1 Cold_6k) ===\n";
    std::cout << std::left << std::setw(14) << "Variant"
              << " | " << std::setw(7) << "Hn|D|" << std::setw(6) << "Hn_H" << std::setw(7) << "Hs|D|" << std::setw(6) << "Hs_H"
              << " | " << std::setw(7) << "P1f_D" << std::setw(7) << "P1r_D" << std::setw(7) << "P2f_D" << std::setw(7) << "P2r_D"
              << " | " << std::setw(6) << "G1_ev" << std::setw(10) << "E/M/L" << std::setw(5) << "Lat" << std::setw(6) << "G1_H\n";
    for (const auto& m : ms) {
        std::ostringstream eml; eml << std::fixed << std::setprecision(0) << m.t3_e << "/" << m.t3_m << "/" << m.t3_l;
        std::cout << std::left << std::setw(14) << m.name
                  << " | " << std::setw(7) << m.t2_hn_d << std::setw(6) << m.t2_hn_H << std::setw(7) << m.t2_hs_d << std::setw(6) << m.t2_hs_H
                  << " | " << std::setw(7) << m.t2_p1f_d << std::setw(7) << m.t2_p1r_d << std::setw(7) << m.t2_p2f_d << std::setw(7) << m.t2_p2r_d
                  << " | " << std::setw(6) << m.t3_ev << std::setw(10) << eml.str() << std::setw(5) << m.t3_lat << std::setw(6) << m.t3_H << "\n";
    }

    std::cout << "\n=== T4 (G4 Std-ITI 550 vs 100% NONE Short-ITI 200: U_A_sub & U_B_sub) ===\n";
    std::cout << std::left << std::setw(14) << "Variant"
              << " | " << std::setw(7) << "S_NoUA" << std::setw(7) << "S_InUA" << std::setw(7) << "S_CuUA" << std::setw(7) << "S_PaUA" << std::setw(6) << "S_xz"
              << " | " << std::setw(7) << "S_InUB" << std::setw(7) << "S_CuUB"
              << " | " << std::setw(7) << "N_NoUA" << std::setw(7) << "N_InUA" << std::setw(7) << "N_CuUA" << std::setw(7) << "N_PaUA" << std::setw(6) << "N_xz"
              << " | " << std::setw(7) << "N_InUB" << std::setw(7) << "N_CuUB\n";
    for (const auto& m : ms) {
        std::cout << std::left << std::setw(14) << m.name
                  << " | " << std::setw(7) << m.s_noid_ua << std::setw(7) << m.s_int_ua << std::setw(7) << m.s_cut_ua << std::setw(7) << m.s_pas_ua << std::setw(6) << m.s_ratio
                  << " | " << std::setw(7) << m.s_int_ub << std::setw(7) << m.s_cut_ub
                  << " | " << std::setw(7) << m.n_noid_ua << std::setw(7) << m.n_int_ua << std::setw(7) << m.n_cut_ua << std::setw(7) << m.n_pas_ua << std::setw(6) << m.n_ratio
                  << " | " << std::setw(7) << m.n_int_ub << std::setw(7) << m.n_cut_ub << "\n";
    }
}

int main() {
    PersistentPool pool(18, true);
    std::vector<uint64_t> seeds = {4001, 4002};
    std::vector<VariantMetrics> results;
    std::vector<std::pair<std::string, FamilyA2Config>> variants;

    variants.push_back({"A2_v1_def", family_a2_default()});

    {
        FamilyA2Config c = family_a2_default();
        c.tau_rec = 125.0f;
        c.U_stp = 0.065f;
        c.p2.m5_eta_fast = 0.092f;
        c.p2.m5_eta_slow = 0.058f;
        c.c_eta_h_fast = 0.70f;
        c.eta_ltd_nov = 0.110f;
        variants.push_back({"A2_v2_fast", c});
    }

    {
        FamilyA2Config c = family_a2_default();
        c.tau_rec = 170.0f;
        c.U_stp = 0.075f;
        c.c_eta_h_fast = 0.75f;
        c.c_eta_h_slow = 0.10f;
        c.eta_ltd_nov = 0.120f;
        c.c_nu = 8.00f;
        c.c_nbr_inh = 1.25f;
        c.bg_b_base_rate = 0.004f;
        variants.push_back({"A2_v3_ltd", c});
    }

    for (const auto& [vname, vcfg] : variants) {
        VariantMetrics vm;
        if (!eval_variant(vname, vcfg, seeds, pool, vm)) {
            std::cerr << "[FAIL] " << vname << "\n";
            return 1;
        }
        std::cout << "[DONE] " << vname << " in " << std::fixed << std::setprecision(2) << vm.wall_sec << "s" << std::endl;
        results.push_back(vm);
    }

    print_tables(results);
    return 0;
}
