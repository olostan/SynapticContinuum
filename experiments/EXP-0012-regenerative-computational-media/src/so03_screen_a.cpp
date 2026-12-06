#include "so03_family_a.hpp"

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

static inline bool step_fa(const So02Graph& g, FamilyAState& st, const FamilyAConfig& cfg,
                           PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                           uint64_t step_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    return step_family_a(g, st, cfg, pool, iv, step_seed, shuf_target_a, shuf_drive_mag);
}

static bool cue_fa(const So02Graph& g, FamilyAState& st, const FamilyAConfig& cfg,
                   PersistentPool& pool, int branch, uint32_t steps,
                   uint64_t seed_base, float amp_scale = 1.0f,
                   So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.p2.s, branch, t, amp_scale);
        if (!step_fa(g, st, cfg, pool, iv, seed_base + t)) return false;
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

// Probe 4 distinct phases (t_wait = 0, 15, 35, 60 after last event end, 100% NONE, no settle-cheating!)
struct PhaseProbeRes {
    double min_a_mar = 1e9;
    double mean_a_mar = 0.0;
    double min_b_mar = 1e9;
    double mean_b_mar = 0.0;
    int a_ok = 0; // out of 16 (4 phases * 4 branches)
    int phase_4of4 = 0; // phases where all 4 branches win A
};

static bool run_multiphase_probe(const So02Graph& g, const FamilyAState& st_in, const FamilyAConfig& cfg,
                                 PersistentPool& pool, uint64_t seed_base, PhaseProbeRes& out) {
    // Advance in 100% NONE until an event finishes (or max 400 steps), so t_wait=0 is right at event end
    FamilyAState anchor = st_in;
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
        if (!step_fa(g, anchor, cfg, pool, So02Intervention::NONE, seed_base + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    double sum_a = 0.0, sum_b = 0.0;
    int total_probes = 0;

    for (size_t pi = 0; pi < waits.size(); ++pi) {
        FamilyAState ph_st = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!step_fa(g, ph_st, cfg, pool, So02Intervention::NONE, seed_base + 1000 + pi * 100 + w)) return false;
        }
        int br_wins = 0;
        for (int br = 0; br < 4; ++br) {
            FamilyAState pr = ph_st;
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
                    if (!step_fa(g, pr, cfg, pool, So02Intervention::NONE, seed_base + 5000 + pi * 500 + br * 100 + t)) return false;
                }
            }
            if (best_aw == br && best_a > 0.05) { out.a_ok++; br_wins++; }
            out.min_a_mar = std::min(out.min_a_mar, best_a);
            out.min_b_mar = std::min(out.min_b_mar, best_b);
            sum_a += best_a;
            sum_b += best_b;
            total_probes++;
        }
        if (br_wins == 4) out.phase_4of4++;
    }
    out.mean_a_mar = sum_a / total_probes;
    out.mean_b_mar = sum_b / total_probes;
    return true;
}

struct VariantMetrics {
    std::string name;
    // Test 1
    double t1_min_a = 0, t1_mean_a = 0, t1_min_b = 0, t1_mean_b = 0;
    double t1_acc = 0, t1_4of4 = 0;
    // Test 2
    double t2_hnone_d = 0, t2_hnone_H = 0, t2_hnone_ev = 0;
    double t2_hshuf_d = 0, t2_hshuf_H = 0, t2_hshuf_ev = 0;
    double t2_p1_fwd_d = 0, t2_p1_fwd_H = 0, t2_p1_rev_d = 0, t2_p1_rev_H = 0;
    double t2_p2_fwd_d = 0, t2_p2_fwd_H = 0, t2_p2_rev_d = 0, t2_p2_rev_H = 0;
    // Test 3
    double t3_ev = 0, t3_e = 0, t3_m = 0, t3_l = 0, t3_lat = 0, t3_H = 0, t3_brec = 0;
    // Test 4 (standard ITI & NONE ITI)
    double t4_std_int_ua = 0, t4_std_cut_ua = 0, t4_std_pas_ua = 0, t4_std_ratio = 0;
    double t4_none_int_ua = 0, t4_none_cut_ua = 0, t4_none_pas_ua = 0, t4_none_ratio = 0;
    // Test 5
    double t5_sil1_d = 0, t5_sil2_d = 0, t5_aged_a = 0, t5_aged_b = 0, t5_acc = 0;
    double wall_sec = 0;
};

static bool eval_variant(const std::string& name, const FamilyAConfig& cfg,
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
        FamilyAState base;
        base.init(g, cfg, seed);
        for (uint32_t t = 0; t < 400; ++t) {
            if (!step_fa(g, base, cfg, pool, So02Intervention::CUT_BG_TO_A, seed + t)) return false;
        }

        // --- Test 1: Arbitrary-Phase Aged Intact Sensory Probe ---
        {
            FamilyAState st = base;
            uint64_t sc = seed + 10000;
            for (int r = 0; r < 5; ++r) {
                for (int c : {0, 1, 2, 3}) {
                    if (!cue_fa(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            }
            for (uint32_t t = 0; t < 3000; ++t) {
                if (!step_fa(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
            }
            PhaseProbeRes pr;
            if (!run_multiphase_probe(g, st, cfg, pool, seed + 20000, pr)) return false;
            out.t1_min_a += pr.min_a_mar / ns;
            out.t1_mean_a += pr.mean_a_mar / ns;
            out.t1_min_b += pr.min_b_mar / ns;
            out.t1_mean_b += pr.mean_b_mar / ns;
            out.t1_acc += (pr.a_ok / 16.0) / ns;
            out.t1_4of4 += pr.phase_4of4 / ns;
        }

        // --- Test 2: G3 Specificity & Lock-In ---
        {
            auto run_g3_seq = [&](const std::vector<int>& seq, bool common_age_none,
                                  const std::array<int, 4>& fwd_next, uint64_t sb, TransSummary& ts) -> bool {
                FamilyAState st = base;
                uint64_t sc = sb;
                if (common_age_none) {
                    for (uint32_t t = 0; t < 20 * 105; ++t) {
                        if (!step_fa(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                    }
                } else {
                    for (int c : seq) {
                        if (!cue_fa(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                        sc += 200;
                    }
                }
                ContiguousEventDetector det;
                for (uint32_t t = 0; t < 2500; ++t) {
                    if (!step_fa(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                    det.update(t, sample_ab_means(g, st.p2.s));
                }
                det.finalize(2500);
                ts = summarize_contig(det, 2500, fwd_next);
                return true;
            };

            // H_none (measured against canon_fwd)
            TransSummary ts_none;
            if (!run_g3_seq({}, true, canon_fwd, seed + 100000, ts_none)) return false;
            out.t2_hnone_d += std::abs(ts_none.d_dir) / ns;
            out.t2_hnone_H += ts_none.entropy / ns;
            out.t2_hnone_ev += ts_none.total / ns;

            // SetP1_0213: H_fwd, H_rev, and balanced H_shuf
            std::array<int, 4> p1 = {0, 2, 1, 3};
            std::array<int, 4> p1_next = {};
            for (int k = 0; k < 4; ++k) p1_next[p1[k]] = p1[(k + 1) % 4];
            std::vector<int> p1_fwd, p1_rev, p1_shuf;
            for (int r = 0; r < 5; ++r) {
                for (int k = 0; k < 4; ++k) p1_fwd.push_back(p1[k]);
                for (int k = 3; k >= 0; --k) p1_rev.push_back(p1[k]);
            }
            std::array<int, 20> bal_idx = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2};
            for (int idx : bal_idx) p1_shuf.push_back(p1[idx]);

            TransSummary ts_p1f, ts_p1r, ts_shuf;
            if (!run_g3_seq(p1_fwd, false, p1_next, seed + 110000, ts_p1f)) return false;
            if (!run_g3_seq(p1_rev, false, p1_next, seed + 120000, ts_p1r)) return false;
            if (!run_g3_seq(p1_shuf, false, p1_next, seed + 130000, ts_shuf)) return false;
            out.t2_p1_fwd_d += ts_p1f.d_dir / ns;
            out.t2_p1_fwd_H += ts_p1f.entropy / ns;
            out.t2_p1_rev_d += ts_p1r.d_dir / ns;
            out.t2_p1_rev_H += ts_p1r.entropy / ns;
            out.t2_hshuf_d += std::abs(ts_shuf.d_dir) / ns;
            out.t2_hshuf_H += ts_shuf.entropy / ns;
            out.t2_hshuf_ev += ts_shuf.total / ns;

            // SetP2_2031: H_fwd, H_rev
            std::array<int, 4> p2 = {2, 0, 3, 1};
            std::array<int, 4> p2_next = {};
            for (int k = 0; k < 4; ++k) p2_next[p2[k]] = p2[(k + 1) % 4];
            std::vector<int> p2_fwd, p2_rev;
            for (int r = 0; r < 5; ++r) {
                for (int k = 0; k < 4; ++k) p2_fwd.push_back(p2[k]);
                for (int k = 3; k >= 0; --k) p2_rev.push_back(p2[k]);
            }
            TransSummary ts_p2f, ts_p2r;
            if (!run_g3_seq(p2_fwd, false, p2_next, seed + 140000, ts_p2f)) return false;
            if (!run_g3_seq(p2_rev, false, p2_next, seed + 150000, ts_p2r)) return false;
            out.t2_p2_fwd_d += ts_p2f.d_dir / ns;
            out.t2_p2_fwd_H += ts_p2f.entropy / ns;
            out.t2_p2_rev_d += ts_p2r.d_dir / ns;
            out.t2_p2_rev_H += ts_p2r.entropy / ns;
        }

        // --- Test 3: G1 Vitality (Cold_6k) ---
        {
            FamilyAState st = base;
            ContiguousEventDetector det;
            for (uint32_t t = 0; t < 6000; ++t) {
                if (!step_fa(g, st, cfg, pool, So02Intervention::NONE, seed + 200000 + t)) return false;
                det.update(t, sample_ab_means(g, st.p2.s));
            }
            det.finalize(6000);
            auto ts = summarize_contig(det, 6000, canon_fwd);
            out.t3_ev += ts.total / ns;
            out.t3_e += ts.early / ns;
            out.t3_m += ts.mid / ns;
            out.t3_l += ts.late / ns;
            out.t3_lat += ts.latched / ns;
            out.t3_H += ts.entropy / ns;
            out.t3_brec += ts.b_rec / ns;
        }

        // --- Test 4: G4 Offline Transitive Utility (Std ITI & 100% NONE ITI) ---
        {
            std::array<std::array<int, 4>, 4> perms = {{{0,1,2,3}, {1,2,3,0}, {2,3,0,1}, {3,0,1,2}}};
            auto run_g4_suite = [&](So02Intervention iti_iv, double& int_ua, double& cut_ua,
                                    double& pas_ua, double& ratio_xz_xw) -> bool {
                double sum_int = 0, sum_cut = 0, sum_pas = 0, sum_rat = 0;
                for (size_t vi = 0; vi < 4; ++vi) {
                    int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
                    uint64_t vb = seed + 300000 + (iti_iv == So02Intervention::NONE ? 400000 : 0) + vi * 50000;
                    FamilyAState exp = base;
                    uint64_t sc = vb;
                    for (int rep = 0; rep < 3; ++rep) {
                        if (!cue_fa(g, exp, cfg, pool, X, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        if (!cue_fa(g, exp, cfg, pool, Y, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        for (uint32_t t = 0; t < 550; ++t)
                            if (!step_fa(g, exp, cfg, pool, iti_iv, sc++)) return false;
                        if (!cue_fa(g, exp, cfg, pool, Y, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        if (!cue_fa(g, exp, cfg, pool, Z, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        for (uint32_t t = 0; t < 550; ++t)
                            if (!step_fa(g, exp, cfg, pool, iti_iv, sc++)) return false;
                        if (!cue_fa(g, exp, cfg, pool, W, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
                        for (uint32_t t = 0; t < 550; ++t)
                            if (!step_fa(g, exp, cfg, pool, iti_iv, sc++)) return false;
                    }

                    auto run_arm = [&](So02Intervention sil_iv, uint64_t sb, double& ua_sub, double& rat) -> bool {
                        FamilyAState st = exp;
                        for (uint32_t t = 0; t < 3500; ++t) {
                            if (!step_fa(g, st, cfg, pool, sil_iv, sb + t)) return false;
                        }
                        auto wf = extract_p2_total_w(g, st.p2, cfg.p2);
                        rat = wf[X][Z] / std::max(1e-4, wf[X][W]);

                        double ua_s = 0;
                        FamilyAState cur = st;
                        for (int ph = 0; ph < 3; ++ph) {
                            for (uint32_t w = 0; w < 220; ++w) {
                                auto sm = sample_ab_means(g, cur.p2.s);
                                if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                                if (!step_fa(g, cur, cfg, pool, So02Intervention::NONE, sb + 5000 + ph * 600 + w)) return false;
                            }
                            FamilyAState sp = cur, snp = cur;
                            double za = 0, wa = 0, zan = 0, wan = 0;
                            for (uint32_t t = 0; t < 165; ++t) {
                                if (t <= 16) inject_so02_cue(g, sp.p2.s, X, t, 1.0f);
                                if (!step_fa(g, sp,  cfg, pool, So02Intervention::NONE, sb + 8000 + ph * 600 + t)) return false;
                                if (!step_fa(g, snp, cfg, pool, So02Intervention::NONE, sb + 8000 + ph * 600 + t)) return false;
                                if (t >= 60 && t <= 160) {
                                    auto mp = sample_ab_means(g, sp.p2.s), mnp = sample_ab_means(g, snp.p2.s);
                                    za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                                    zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                                }
                            }
                            ua_s += ((za - zan) - (wa - wan));
                            for (uint32_t adv = 0; adv < 80; ++adv)
                                if (!step_fa(g, cur, cfg, pool, So02Intervention::NONE, sb + 11000 + ph * 600 + adv)) return false;
                        }
                        ua_sub = ua_s / 3.0;
                        return true;
                    };

                    double u_int = 0, r_int = 0, u_cut = 0, r_cut = 0, u_pas = 0, r_pas = 0;
                    if (!run_arm(So02Intervention::NONE,        vb + 10000, u_int, r_int)) return false;
                    if (!run_arm(So02Intervention::CUT_INTER_A, vb + 20000, u_cut, r_cut)) return false;
                    if (!run_arm(So02Intervention::CUT_BG_TO_A, vb + 30000, u_pas, r_pas)) return false;
                    sum_int += u_int; sum_cut += u_cut; sum_pas += u_pas; sum_rat += r_int;
                }
                int_ua = sum_int / 4.0; cut_ua = sum_cut / 4.0; pas_ua = sum_pas / 4.0; ratio_xz_xw = sum_rat / 4.0;
                return true;
            };

            double si = 0, sc = 0, sp = 0, sr = 0;
            if (!run_g4_suite(So02Intervention::CUT_BG_TO_A, si, sc, sp, sr)) return false;
            out.t4_std_int_ua += si / ns; out.t4_std_cut_ua += sc / ns;
            out.t4_std_pas_ua += sp / ns; out.t4_std_ratio += sr / ns;

            double ni = 0, nc = 0, np = 0, nr = 0;
            if (!run_g4_suite(So02Intervention::NONE, ni, nc, np, nr)) return false;
            out.t4_none_int_ua += ni / ns; out.t4_none_cut_ua += nc / ns;
            out.t4_none_pas_ua += np / ns; out.t4_none_ratio += nr / ns;
        }

        // --- Test 5: Cross-Regime Reversal + Multi-Phase Probe ---
        {
            FamilyAState st = base;
            uint64_t sc = seed + 800000;
            for (int r = 0; r < 5; ++r)
                for (int c : {0, 1, 2, 3}) {
                    if (!cue_fa(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            ContiguousEventDetector d1;
            for (uint32_t t = 0; t < 2500; ++t) {
                if (!step_fa(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                d1.update(t, sample_ab_means(g, st.p2.s));
            }
            d1.finalize(2500);
            auto ts1 = summarize_contig(d1, 2500, canon_fwd);

            for (int r = 0; r < 8; ++r)
                for (int c : {3, 2, 1, 0}) {
                    if (!cue_fa(g, st, cfg, pool, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            ContiguousEventDetector d2;
            for (uint32_t t = 0; t < 3000; ++t) {
                if (!step_fa(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                d2.update(t, sample_ab_means(g, st.p2.s));
            }
            d2.finalize(3000);
            auto ts2 = summarize_contig(d2, 3000, canon_fwd);

            PhaseProbeRes pr;
            if (!run_multiphase_probe(g, st, cfg, pool, seed + 900000, pr)) return false;
            out.t5_sil1_d += ts1.d_dir / ns;
            out.t5_sil2_d += ts2.d_dir / ns;
            out.t5_aged_a += pr.min_a_mar / ns;
            out.t5_aged_b += pr.min_b_mar / ns;
            out.t5_acc += (pr.a_ok / 16.0) / ns;
        }
    }

    out.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static void print_table(const std::vector<VariantMetrics>& ms) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n=== TEST 1 (Arbitrary-Phase Aged Intact Probe) & TEST 5 (Cross-Regime Reversal) ===\n";
    std::cout << std::left << std::setw(18) << "Variant"
              << " | " << std::setw(8) << "T1_minA" << std::setw(8) << "T1_mnA" << std::setw(8) << "T1_minB" << std::setw(7) << "T1_acc" << std::setw(6) << "4of4"
              << " | " << std::setw(8) << "T5_S1_D" << std::setw(8) << "T5_S2_D" << std::setw(8) << "T5_minA" << std::setw(7) << "T5_acc"
              << " | " << "sec\n";
    for (const auto& m : ms) {
        std::cout << std::left << std::setw(18) << m.name
                  << " | " << std::setw(8) << m.t1_min_a << std::setw(8) << m.t1_mean_a << std::setw(8) << m.t1_min_b << std::setw(7) << m.t1_acc << std::setw(6) << m.t1_4of4
                  << " | " << std::setw(8) << m.t5_sil1_d << std::setw(8) << m.t5_sil2_d << std::setw(8) << m.t5_aged_a << std::setw(7) << m.t5_acc
                  << " | " << m.wall_sec << "\n";
    }

    std::cout << "\n=== TEST 2 (G3 Specificity & Lock-In: H_none, H_shuf, SetP1_0213, SetP2_2031) ===\n";
    std::cout << std::left << std::setw(18) << "Variant"
              << " | " << std::setw(8) << "Hn_|D|" << std::setw(7) << "Hn_H" << std::setw(6) << "Hn_ev"
              << " | " << std::setw(8) << "Hs_|D|" << std::setw(7) << "Hs_H" << std::setw(6) << "Hs_ev"
              << " | " << std::setw(8) << "P1f_D" << std::setw(7) << "P1f_H" << std::setw(8) << "P1r_D"
              << " | " << std::setw(8) << "P2f_D" << std::setw(7) << "P2f_H" << std::setw(8) << "P2r_D\n";
    for (const auto& m : ms) {
        std::cout << std::left << std::setw(18) << m.name
                  << " | " << std::setw(8) << m.t2_hnone_d << std::setw(7) << m.t2_hnone_H << std::setw(6) << m.t2_hnone_ev
                  << " | " << std::setw(8) << m.t2_hshuf_d << std::setw(7) << m.t2_hshuf_H << std::setw(6) << m.t2_hshuf_ev
                  << " | " << std::setw(8) << m.t2_p1_fwd_d << std::setw(7) << m.t2_p1_fwd_H << std::setw(8) << m.t2_p1_rev_d
                  << " | " << std::setw(8) << m.t2_p2_fwd_d << std::setw(7) << m.t2_p2_fwd_H << std::setw(8) << m.t2_p2_rev_d << "\n";
    }

    std::cout << "\n=== TEST 3 (G1 Cold_6k Vitality) & TEST 4 (G4 Offline Utility: Std ITI vs NONE ITI) ===\n";
    std::cout << std::left << std::setw(18) << "Variant"
              << " | " << std::setw(6) << "G1_ev" << std::setw(13) << "E/M/L" << std::setw(5) << "Lat" << std::setw(6) << "G1_H" << std::setw(6) << "Brec"
              << " | " << std::setw(8) << "S_IntUA" << std::setw(8) << "S_CutUA" << std::setw(8) << "S_PasUA" << std::setw(7) << "S_xz/w"
              << " | " << std::setw(8) << "N_IntUA" << std::setw(8) << "N_CutUA" << std::setw(8) << "N_PasUA" << std::setw(7) << "N_xz/w\n";
    for (const auto& m : ms) {
        std::ostringstream eml;
        eml << std::fixed << std::setprecision(0) << m.t3_e << "/" << m.t3_m << "/" << m.t3_l;
        std::cout << std::left << std::setw(18) << m.name
                  << " | " << std::setw(6) << m.t3_ev << std::setw(13) << eml.str() << std::setw(5) << m.t3_lat << std::setw(6) << m.t3_H << std::setw(6) << m.t3_brec
                  << " | " << std::setw(8) << m.t4_std_int_ua << std::setw(8) << m.t4_std_cut_ua << std::setw(8) << m.t4_std_pas_ua << std::setw(7) << m.t4_std_ratio
                  << " | " << std::setw(8) << m.t4_none_int_ua << std::setw(8) << m.t4_none_cut_ua << std::setw(8) << m.t4_none_pas_ua << std::setw(7) << m.t4_none_ratio << "\n";
    }
}

int main() {
    PersistentPool pool(16, true);
    std::vector<uint64_t> seeds = {4001, 4002};
    std::vector<VariantMetrics> results;

    std::vector<std::pair<std::string, FamilyAConfig>> variants;

    // v3: Faster STP recovery (tau_rec=220) + gentler boredom on plasticity (c_eta_h=0.25) + stronger novelty preemption
    {
        FamilyAConfig c = family_a_default();
        c.tau_rec = 220.0f;
        c.U_stp = 0.08f;
        c.c_h = 0.35f;
        c.c_eta_h = 0.25f;
        c.c_nu = 7.00f;
        c.c_nbr_inh = 1.15f;
        c.g_sens = 1.40f;
        c.g_nu = 0.05f;
        c.p2.m5_eta_fast = 0.065f;
        c.p2.m5_eta_slow = 0.042f;
        variants.push_back({"FamA_v3_g4fix", c});
    }

    // v4: Stronger consolidation (eta_fast=0.075, eta_slow=0.050, tau_rec=180)
    {
        FamilyAConfig c = family_a_default();
        c.tau_rec = 180.0f;
        c.U_stp = 0.07f;
        c.c_h = 0.30f;
        c.c_eta_h = 0.20f;
        c.c_nu = 7.00f;
        c.c_nbr_inh = 1.15f;
        c.g_sens = 1.40f;
        c.g_nu = 0.05f;
        c.p2.m5_eta_fast = 0.075f;
        c.p2.m5_eta_slow = 0.050f;
        variants.push_back({"FamA_v4_bal", c});
    }

    // v5: v4 + slower endo_charge_rate (0.0052) + higher novelty plasticity boost (c_eta_nu=1.5) for NONE ITI
    {
        FamilyAConfig c = family_a_default();
        c.tau_rec = 180.0f;
        c.U_stp = 0.07f;
        c.c_h = 0.30f;
        c.c_eta_h = 0.20f;
        c.c_nu = 7.00f;
        c.c_nbr_inh = 1.15f;
        c.g_sens = 1.40f;
        c.g_nu = 0.05f;
        c.c_eta_nu = 1.50f;
        c.p2.m5_eta_fast = 0.075f;
        c.p2.m5_eta_slow = 0.050f;
        c.p2.base.endo_charge_rate = 0.0052f;
        variants.push_back({"FamA_v5_noneiti", c});
    }

    for (const auto& [vname, vcfg] : variants) {
        VariantMetrics vm;
        if (!eval_variant(vname, vcfg, seeds, pool, vm)) {
            std::cerr << "[FAIL] Variant " << vname << " failed!\n";
            return 1;
        }
        std::cout << "[DONE] " << vname << " in " << std::fixed << std::setprecision(2) << vm.wall_sec << "s" << std::endl;
        results.push_back(vm);
    }

    print_table(results);
    return 0;
}
