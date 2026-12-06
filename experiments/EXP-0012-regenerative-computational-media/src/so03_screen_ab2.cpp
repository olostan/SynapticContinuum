#include "so03_unified_ab2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

struct TransSummary {
    int ev = 0;
    double H = 0.0;
    double D_dir = 0.0;
    int latched = 0;
};

static TransSummary summarize_contig(const ContiguousEventDetector& det,
                                     const std::array<int, 4>& fwd_next) {
    TransSummary s;
    s.ev = static_cast<int>(det.events.size());
    s.latched = static_cast<int>(det.latched_count);
    if (det.events.empty()) return s;
    int counts[4] = {0, 0, 0, 0};
    for (const auto& ev : det.events) counts[ev.winner]++;
    double tot = static_cast<double>(det.events.size());
    for (int k = 0; k < 4; ++k) {
        if (counts[k] > 0) {
            double p = counts[k] / tot;
            s.H -= p * std::log2(p);
        }
    }
    int fwd_c = 0, rev_c = 0;
    std::array<int, 4> rev_next = {};
    for (int k = 0; k < 4; ++k) rev_next[fwd_next[k]] = k;
    for (size_t i = 1; i < det.events.size(); ++i) {
        int a = det.events[i - 1].winner, b = det.events[i].winner;
        if (b == fwd_next[a]) fwd_c++;
        else if (b == rev_next[a]) rev_c++;
    }
    int n_tr = static_cast<int>(det.events.size()) - 1;
    if (n_tr > 0) s.D_dir = static_cast<double>(fwd_c - rev_c) / n_tr;
    return s;
}

static bool cue_ab2(const So02Graph& g, UnifiedAB2State& st, const UnifiedAB2Config& hc, PersistentPool& pool,
                    int branch, uint32_t steps, uint64_t sb, float amp = 1.0f,
                    So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.s, branch, t, amp);
        if (!step_unified_ab2(g, st, hc, pool, iv, sb + t)) return false;
    }
    return true;
}

struct PhaseProbeRes {
    double min_a = 0.0, mean_a = 0.0, min_b = 0.0;
    int a_ok = 0, phase_4of4 = 0;
};

static PhaseProbeRes run_multiphase_probe(const So02Graph& g, const UnifiedAB2State& st_in,
                                          const UnifiedAB2Config& hc, PersistentPool& pool, uint64_t sb) {
    PhaseProbeRes out;
    out.min_a = 1e9;
    out.min_b = 1e9;
    UnifiedAB2State anchor = st_in;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_ab_means(g, anchor.s);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        step_unified_ab2(g, anchor, hc, pool, So02Intervention::NONE, sb + t);
    }
    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    double sum_a = 0.0;
    int tot = 0;
    for (size_t pi = 0; pi < waits.size(); ++pi) {
        UnifiedAB2State ph_st = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            step_unified_ab2(g, ph_st, hc, pool, So02Intervention::NONE, sb + 1000 + pi * 100 + w);
        }
        int br_wins = 0;
        for (int br = 0; br < 4; ++br) {
            UnifiedAB2State pr = ph_st;
            double best_a = -1e9, best_b = -1e9;
            int best_aw = -1;
            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so02_cue(g, pr.s, br, t, 1.0f);
                if (t >= 18 && t <= 42) {
                    auto sm = sample_ab_means(g, pr.s);
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (t >= 32 && t <= 55) {
                    auto sm = sample_ab_means(g, pr.s);
                    double b1 = 0, b2 = 0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    best_b = std::max(best_b, b1 - b2);
                }
                step_unified_ab2(g, pr, hc, pool, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t);
            }
            out.min_a = std::min(out.min_a, best_a);
            out.min_b = std::min(out.min_b, best_b);
            sum_a += best_a;
            if (best_aw == br && best_a > 0.0) { out.a_ok++; br_wins++; }
            tot++;
        }
        if (br_wins == 4) out.phase_4of4++;
    }
    out.mean_a = sum_a / std::max(1, tot);
    return out;
}

struct G4BlockRes {
    double ua_no = 0, ua_int = 0, ua_cut = 0, ua_pas = 0, ua_shuf = 0;
    double ub_no = 0, ub_int = 0, ub_cut = 0, ub_pas = 0, ub_shuf = 0;
    double wxz = 0, wxw = 0, ratio = 0;
};

struct ScreenAB2Res {
    G4BlockRes g4_std550, g4_none200;
    TransSummary h_none, h_shuf, p1_fwd, p1_rev, p2_fwd, p2_rev;
    PhaseProbeRes aged;
    TransSummary cr_sil1, cr_sil2;
    PhaseProbeRes cr_aged;
    TransSummary g1_cold;
    double g2_rx_diff = 0, g2_interact = 0, tf_slow = 0, tf_fast = 0;
    double r2b_68 = 0, r2b_72 = 0;
};

static ScreenAB2Res run_screen_ab2(const UnifiedAB2Config& hc, uint64_t seed, PersistentPool& pool) {
    ScreenAB2Res out;
    const uint32_t N = 16384;
    So02Graph g = build_so02_graph(N, 1, seed, hc.base.b_angle_jitter);

    UnifiedAB2State base;
    base.init(g, hc, seed + 111);
    for (uint32_t t = 0; t < 1800; ++t) {
        step_unified_ab2(g, base, hc, pool, So02Intervention::FREEZE_PLASTICITY, seed + 1000 + t);
    }

    // --- 1. G4: Std-ITI (550 CUT_BG_TO_A) AND 100% NONE Short-ITI (200 NONE) on V_A, V_B ---
    auto run_g4_suite = [&](uint32_t iti_steps, So02Intervention iti_iv, G4BlockRes& res) {
        std::vector<std::array<int, 4>> vars = {{0,1,2,3}, {1,2,3,0}};
        for (size_t vi = 0; vi < vars.size(); ++vi) {
            int X = vars[vi][0], Y = vars[vi][1], Z = vars[vi][2], W = vars[vi][3];
            uint64_t vb = seed + 300000 + iti_steps * 1000 + vi * 80000;
            UnifiedAB2State exp = base;
            uint64_t sc = vb;
            for (int rep = 0; rep < 3; ++rep) {
                cue_ab2(g, exp, hc, pool, X, 105, sc); sc += 200;
                cue_ab2(g, exp, hc, pool, Y, 105, sc); sc += 200;
                for (uint32_t t = 0; t < iti_steps; ++t) step_unified_ab2(g, exp, hc, pool, iti_iv, sc++);
                cue_ab2(g, exp, hc, pool, Y, 105, sc); sc += 200;
                cue_ab2(g, exp, hc, pool, Z, 105, sc); sc += 200;
                for (uint32_t t = 0; t < iti_steps; ++t) step_unified_ab2(g, exp, hc, pool, iti_iv, sc++);
                cue_ab2(g, exp, hc, pool, W, 105, sc); sc += 200;
                for (uint32_t t = 0; t < iti_steps; ++t) step_unified_ab2(g, exp, hc, pool, iti_iv, sc++);
            }

            auto probe_arm = [&](const UnifiedAB2State& st_in, bool is_no_idle, uint64_t ps,
                                 double& ua_s, double& ub_s) {
                double s_ua = 0, s_ub = 0;
                UnifiedAB2State cur = st_in;
                int bz = (Z + 3) % 4, bw = (W + 3) % 4;
                for (int ph = 0; ph < 2; ++ph) {
                    if (!is_no_idle || ph > 0) {
                        for (uint32_t w = 0; w < 220; ++w) {
                            auto sm = sample_ab_means(g, cur.s);
                            if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                            step_unified_ab2(g, cur, hc, pool, So02Intervention::NONE, ps + ph * 800 + w);
                        }
                    }
                    UnifiedAB2State sp = cur, snp = cur;
                    double za = 0, wa = 0, zan = 0, wan = 0;
                    double zb = 0, wb = 0, zbn = 0, wbn = 0;
                    for (uint32_t t = 0; t < 225; ++t) {
                        if (t <= 16) inject_so02_cue(g, sp.s, X, t, 1.0f);
                        step_unified_ab2(g, sp, hc, pool, So02Intervention::NONE, ps + 3000 + ph * 800 + t);
                        step_unified_ab2(g, snp, hc, pool, So02Intervention::NONE, ps + 3000 + ph * 800 + t);
                        if (t >= 60 && t <= 220) {
                            auto mp = sample_ab_means(g, sp.s), mnp = sample_ab_means(g, snp.s);
                            if (t <= 160) {
                                za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                                zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                            }
                            zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]);
                            zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                        }
                    }
                    s_ua += ((za - zan) - (wa - wan));
                    s_ub += ((zb - zbn) - (wb - wbn));
                    for (uint32_t adv = 0; adv < 80; ++adv) {
                        step_unified_ab2(g, cur, hc, pool, So02Intervention::NONE, ps + 6000 + ph * 800 + adv);
                    }
                }
                ua_s = s_ua / 2.0; ub_s = s_ub / 2.0;
            };

            auto run_sil = [&](uint32_t t_sil, So02Intervention iv, float smag, uint64_t sb) -> UnifiedAB2State {
                UnifiedAB2State st = exp;
                Rng srng(sb ^ 0x9999ULL);
                int cur_shuf = -1, shuf_rem = 0;
                for (uint32_t t = 0; t < t_sil; ++t) {
                    int tgt = -1;
                    if (iv == So02Intervention::SHUFFLE_INTER_A) {
                        if (shuf_rem <= 0) {
                            if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; }
                            else cur_shuf = -1;
                        } else shuf_rem--;
                        tgt = cur_shuf;
                    }
                    step_unified_ab2(g, st, hc, pool, iv, sb + t, tgt, smag);
                }
                return st;
            };

            UnifiedAB2State st_no   = run_sil(0,    So02Intervention::NONE,            0.0f,  vb + 10000);
            UnifiedAB2State st_int  = run_sil(3500, So02Intervention::NONE,            0.0f,  vb + 20000);
            UnifiedAB2State st_cut  = run_sil(3500, So02Intervention::CUT_INTER_A,     0.0f,  vb + 30000);
            UnifiedAB2State st_pas  = run_sil(3500, So02Intervention::CUT_BG_TO_A,     0.0f,  vb + 40000);
            UnifiedAB2State st_shuf = run_sil(3500, So02Intervention::SHUFFLE_INTER_A, 0.30f, vb + 50000);

            auto wf = extract_ab2_total_w(g, st_int);
            res.wxz += wf[X][Z]; res.wxw += wf[X][W];
            res.ratio += wf[X][Z] / std::max(1e-4, wf[X][W]);

            double ua, ub;
            probe_arm(st_no,   true,  vb + 10000, ua, ub); res.ua_no   += ua; res.ub_no   += ub;
            probe_arm(st_int,  false, vb + 20000, ua, ub); res.ua_int  += ua; res.ub_int  += ub;
            probe_arm(st_cut,  false, vb + 30000, ua, ub); res.ua_cut  += ua; res.ub_cut  += ub;
            probe_arm(st_pas,  false, vb + 40000, ua, ub); res.ua_pas  += ua; res.ub_pas  += ub;
            probe_arm(st_shuf, false, vb + 50000, ua, ub); res.ua_shuf += ua; res.ub_shuf += ub;
        }
        double inv = 1.0 / vars.size();
        res.ua_no *= inv; res.ua_int *= inv; res.ua_cut *= inv; res.ua_pas *= inv; res.ua_shuf *= inv;
        res.ub_no *= inv; res.ub_int *= inv; res.ub_cut *= inv; res.ub_pas *= inv; res.ub_shuf *= inv;
        res.wxz *= inv; res.wxw *= inv; res.ratio *= inv;
    };

    run_g4_suite(550, So02Intervention::CUT_BG_TO_A, out.g4_std550);
    run_g4_suite(200, So02Intervention::NONE,        out.g4_none200);

    // --- 2. G3 Specificity (T_sil=2500) ---
    auto run_g3 = [&](const std::array<int, 4>& cyc, bool rev, bool shuf, bool none, uint64_t sb) -> TransSummary {
        std::array<int, 4> fwd_next = {};
        for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
        UnifiedAB2State st = base;
        uint64_t sc = sb;
        if (none) {
            for (uint32_t t = 0; t < 2100; ++t) step_unified_ab2(g, st, hc, pool, So02Intervention::NONE, sc++);
        } else {
            std::vector<int> seq;
            if (shuf) {
                std::array<int, 20> bal = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2};
                for (int idx : bal) seq.push_back(cyc[idx]);
            } else {
                for (int r = 0; r < 5; ++r) {
                    if (!rev) for (int k = 0; k < 4; ++k) seq.push_back(cyc[k]);
                    else      for (int k = 3; k >= 0; --k) seq.push_back(cyc[k]);
                }
            }
            for (int c : seq) { cue_ab2(g, st, hc, pool, c, 105, sc); sc += 200; }
        }
        ContiguousEventDetector det;
        for (uint32_t t = 0; t < 2500; ++t) {
            step_unified_ab2(g, st, hc, pool, So02Intervention::NONE, sc++);
            det.update(t, sample_ab_means(g, st.s));
        }
        det.finalize(2500);
        return summarize_contig(det, fwd_next);
    };

    out.h_none = run_g3({0,2,1,3}, false, false, true,  seed + 100000);
    out.h_shuf = run_g3({0,2,1,3}, false, true,  false, seed + 120000);
    out.p1_fwd = run_g3({0,2,1,3}, false, false, false, seed + 140000);
    out.p1_rev = run_g3({0,2,1,3}, true,  false, false, seed + 160000);
    out.p2_fwd = run_g3({2,0,3,1}, false, false, false, seed + 180000);
    out.p2_rev = run_g3({2,0,3,1}, true,  false, false, seed + 200000);

    // --- 3 & 4. Cross-Regime Reversal + Arbitrary-Phase Aged_INTACT ---
    {
        const std::array<int, 4> canon_fwd = {1, 2, 3, 0};
        UnifiedAB2State st = base;
        uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { cue_ab2(g, st, hc, pool, c, 105, sc); sc += 200; }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 3000; ++t) { step_unified_ab2(g, st, hc, pool, So02Intervention::NONE, sc++); d1.update(t, sample_ab_means(g, st.s)); }
        d1.finalize(3000);
        out.cr_sil1 = summarize_contig(d1, canon_fwd);
        out.aged = run_multiphase_probe(g, st, hc, pool, seed + 720000);

        for (int r = 0; r < 8; ++r) for (int c : {3,2,1,0}) { cue_ab2(g, st, hc, pool, c, 105, sc); sc += 200; }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 3500; ++t) { step_unified_ab2(g, st, hc, pool, So02Intervention::NONE, sc++); d2.update(t, sample_ab_means(g, st.s)); }
        d2.finalize(3500);
        out.cr_sil2 = summarize_contig(d2, canon_fwd);
        out.cr_aged = run_multiphase_probe(g, st, hc, pool, seed + 740000);
    }

    // --- 5. G1 Cold_6k + G2 Replay (t=0) + r2b2r_del (0.68, 0.72) ---
    {
        UnifiedAB2State st = base;
        ContiguousEventDetector d_cold;
        for (uint32_t t = 0; t < 6000; ++t) {
            step_unified_ab2(g, st, hc, pool, So02Intervention::NONE, seed + 800000 + t);
            d_cold.update(t, sample_ab_means(g, st.s));
        }
        d_cold.finalize(6000);
        out.g1_cold = summarize_contig(d_cold, {1, 2, 3, 0});

        auto run_pulse = [&](bool fast_p) -> double {
            UnifiedAB2State sp = base;
            double pk = 0.0;
            for (uint32_t t = 0; t < 120; ++t) {
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 6) {
                        if (fast_p) { if (t >= 10 && t < 13) { sp.s.a[i] = 0.95f; sp.s.r[i] = 0.0f; } }
                        else        { if (t >= 10 && t < 44) { sp.s.a[i] = 0.50f; sp.s.r[i] = 0.0f; } }
                    }
                }
                step_unified_ab2(g, sp, hc, pool, So02Intervention::CUT_A_TO_E, seed + 80000 + t);
                auto sm = sample_ab_means(g, sp.s);
                for (int k = 0; k < 4; ++k) pk = std::max(pk, sm.b[k]);
            }
            return pk;
        };
        out.tf_slow = run_pulse(false);
        out.tf_fast = run_pulse(true);

        std::vector<uint32_t> ea_nodes;
        for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
        std::vector<std::vector<float>> rec_x(160), rec_y(160);
        UnifiedAB2State s_live = base;
        std::vector<std::array<double, 4>> live_b(160);
        for (uint32_t t = 0; t < 160; ++t) {
            if (t <= 16) inject_so02_cue(g, s_live.s, 0, t, 1.0f);
            rec_x[t].resize(ea_nodes.size()); rec_y[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                rec_x[t][k] = s_live.s.a[ea_nodes[k]];
                rec_y[t][k] = s_live.s.r[ea_nodes[k]];
            }
            step_unified_ab2(g, s_live, hc, pool, So02Intervention::NONE, seed + 86000 + t);
            live_b[t] = sample_ab_means(g, s_live.s).b;
        }
        auto replay_b = [&](float bg_b_boost, std::vector<std::array<double, 4>>& out_b) {
            UnifiedAB2State sr = base;
            if (bg_b_boost > 0.0f) {
                for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 12) sr.s.m[i] = std::min(1.0f, sr.s.m[i] + bg_b_boost);
            }
            out_b.resize(160);
            for (uint32_t t = 0; t < 160; ++t) {
                if (t <= 16) inject_so02_cue(g, sr.s, 0, t, 1.0f);
                for (size_t k = 0; k < ea_nodes.size(); ++k) {
                    sr.s.a[ea_nodes[k]] = rec_x[t][k];
                    sr.s.r[ea_nodes[k]] = rec_y[t][k];
                }
                step_unified_ab2(g, sr, hc, pool, So02Intervention::NONE, seed + 86000 + t);
                out_b[t] = sample_ab_means(g, sr.s).b;
            }
        };
        std::vector<std::array<double, 4>> rep_base, rep_ctx;
        replay_b(0.0f, rep_base);
        replay_b(0.35f, rep_ctx);
        for (uint32_t t = 0; t < 160; ++t) {
            for (int k = 0; k < 4; ++k) {
                out.g2_rx_diff  = std::max(out.g2_rx_diff,  std::abs(live_b[t][k] - rep_base[t][k]));
                out.g2_interact = std::max(out.g2_interact, std::abs(rep_ctx[t][k] - rep_base[t][k]));
            }
        }

        auto check_r2b = [&](float amp) -> double {
            UnifiedAB2State s_int = base, s_cut = base;
            cue_ab2(g, s_int, hc, pool, 0, 50, seed + 3000, 1.0f, So02Intervention::NONE);
            cue_ab2(g, s_cut, hc, pool, 0, 50, seed + 3000, 1.0f, So02Intervention::CUT_REC_A_TO_BG_A);
            double pk_i = 0, pk_c = 0;
            for (uint32_t t = 0; t < 50; ++t) {
                if (t <= 16) { inject_so02_cue(g, s_int.s, 1, t, amp); inject_so02_cue(g, s_cut.s, 1, t, amp); }
                step_unified_ab2(g, s_int, hc, pool, So02Intervention::NONE, seed + 3100 + t);
                step_unified_ab2(g, s_cut, hc, pool, So02Intervention::CUT_REC_A_TO_BG_A, seed + 3100 + t);
                pk_i = std::max(pk_i, sample_ab_means(g, s_int.s).a[1]);
                pk_c = std::max(pk_c, sample_ab_means(g, s_cut.s).a[1]);
            }
            return pk_i - pk_c;
        };
        out.r2b_68 = check_r2b(0.68f);
        out.r2b_72 = check_r2b(0.72f);
    }

    return out;
}

} // namespace

int main() {
    PersistentPool pool(18, true);
    std::vector<std::pair<std::string, UnifiedAB2Config>> models;

    {
        UnifiedAB2Config c = unified_ab2_default();
        c.e_stp_th = 0.25f; c.U_stp = 0.12f; c.tau_rec = 260.0f;
        c.base.w_drive_gain = 0.60f; c.B_cons = 0.75f; c.B_tot = 0.92f;
        models.push_back({"AB2_v1_def", c});
    }
    {
        UnifiedAB2Config c = unified_ab2_default();
        c.e_stp_th = 0.22f; c.U_stp = 0.14f; c.tau_rec = 280.0f;
        c.base.w_drive_gain = 0.66f; c.B_cons = 0.78f; c.B_tot = 0.95f;
        c.tag_rate_2hop = 0.26f; c.tag_thresh = 0.18f; c.eta_cons_capture = 0.10f;
        models.push_back({"AB2_v2_hiGain", c});
    }
    {
        UnifiedAB2Config c = unified_ab2_default();
        c.e_stp_th = 0.28f; c.U_stp = 0.10f; c.tau_rec = 240.0f;
        c.base.w_drive_gain = 0.56f; c.B_cons = 0.75f; c.B_tot = 0.92f;
        c.g_nu = 0.06f; c.c_nu = 6.50f; c.c_nbr_inh = 1.05f;
        models.push_back({"AB2_v3_hiMod", c});
    }

    const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};
    auto t0 = std::chrono::steady_clock::now();

    std::printf("=== EXP-0012 SO-03 Phase 3A Unified_AB2 Screen (N=16384, seeds 4001, 4002) ===\n");
    for (const auto& kv : models) {
        ScreenAB2Res avg{};
        for (uint64_t sd : seeds) {
            ScreenAB2Res r = run_screen_ab2(kv.second, sd, pool);
            auto acc_g4 = [](G4BlockRes& a, const G4BlockRes& b) {
                a.ua_no += b.ua_no; a.ua_int += b.ua_int; a.ua_cut += b.ua_cut; a.ua_pas += b.ua_pas; a.ua_shuf += b.ua_shuf;
                a.ub_no += b.ub_no; a.ub_int += b.ub_int; a.ub_cut += b.ub_cut; a.ub_pas += b.ub_pas; a.ub_shuf += b.ub_shuf;
                a.wxz += b.wxz; a.wxw += b.wxw; a.ratio += b.ratio;
            };
            acc_g4(avg.g4_std550, r.g4_std550);
            acc_g4(avg.g4_none200, r.g4_none200);

            avg.h_none.D_dir += r.h_none.D_dir; avg.h_none.H += r.h_none.H; avg.h_none.ev += r.h_none.ev;
            avg.h_shuf.D_dir += r.h_shuf.D_dir; avg.h_shuf.H += r.h_shuf.H; avg.h_shuf.ev += r.h_shuf.ev;
            avg.p1_fwd.D_dir += r.p1_fwd.D_dir; avg.p1_fwd.H += r.p1_fwd.H; avg.p1_rev.D_dir += r.p1_rev.D_dir;
            avg.p2_fwd.D_dir += r.p2_fwd.D_dir; avg.p2_fwd.H += r.p2_fwd.H; avg.p2_rev.D_dir += r.p2_rev.D_dir;

            avg.aged.min_a += r.aged.min_a; avg.aged.mean_a += r.aged.mean_a;
            avg.aged.min_b += r.aged.min_b; avg.aged.a_ok += r.aged.a_ok; avg.aged.phase_4of4 += r.aged.phase_4of4;

            avg.cr_sil1.D_dir += r.cr_sil1.D_dir; avg.cr_sil2.D_dir += r.cr_sil2.D_dir;
            avg.cr_aged.min_a += r.cr_aged.min_a; avg.cr_aged.a_ok += r.cr_aged.a_ok;

            avg.g1_cold.ev += r.g1_cold.ev; avg.g1_cold.H += r.g1_cold.H; avg.g1_cold.latched += r.g1_cold.latched;
            avg.g2_rx_diff += r.g2_rx_diff; avg.g2_interact += r.g2_interact;
            avg.tf_slow += r.tf_slow; avg.tf_fast += r.tf_fast;
            avg.r2b_68 += r.r2b_68; avg.r2b_72 += r.r2b_72;
        }
        double inv = 0.5;
        std::printf("\n[%s]\n", kv.first.c_str());
        std::printf("  G4_Std550:   UA(no=%.3f int=%.3f cut=%.3f pas=%.3f shuf=%.3f) UB(int=%.3f cut=%.3f pas=%.3f shuf=%.3f) wxz/w=%.3f/%.3f (%.2fx)\n",
                    avg.g4_std550.ua_no*inv, avg.g4_std550.ua_int*inv, avg.g4_std550.ua_cut*inv, avg.g4_std550.ua_pas*inv, avg.g4_std550.ua_shuf*inv,
                    avg.g4_std550.ub_int*inv, avg.g4_std550.ub_cut*inv, avg.g4_std550.ub_pas*inv, avg.g4_std550.ub_shuf*inv,
                    avg.g4_std550.wxz*inv, avg.g4_std550.wxw*inv, avg.g4_std550.ratio*inv);
        std::printf("  G4_None200:  UA(no=%.3f int=%.3f cut=%.3f pas=%.3f shuf=%.3f) UB(int=%.3f cut=%.3f pas=%.3f shuf=%.3f) wxz/w=%.3f/%.3f (%.2fx)\n",
                    avg.g4_none200.ua_no*inv, avg.g4_none200.ua_int*inv, avg.g4_none200.ua_cut*inv, avg.g4_none200.ua_pas*inv, avg.g4_none200.ua_shuf*inv,
                    avg.g4_none200.ub_int*inv, avg.g4_none200.ub_cut*inv, avg.g4_none200.ub_pas*inv, avg.g4_none200.ub_shuf*inv,
                    avg.g4_none200.wxz*inv, avg.g4_none200.wxw*inv, avg.g4_none200.ratio*inv);
        std::printf("  G3(2500):    Hn(D=%.3f H=%.2f ev=%.1f) Hs(D=%.3f H=%.2f ev=%.1f) | P1(f=%.3f H=%.2f r=%.3f) P2(f=%.3f H=%.2f r=%.3f)\n",
                    avg.h_none.D_dir*inv, avg.h_none.H*inv, avg.h_none.ev*inv,
                    avg.h_shuf.D_dir*inv, avg.h_shuf.H*inv, avg.h_shuf.ev*inv,
                    avg.p1_fwd.D_dir*inv, avg.p1_fwd.H*inv, avg.p1_rev.D_dir*inv,
                    avg.p2_fwd.D_dir*inv, avg.p2_fwd.H*inv, avg.p2_rev.D_dir*inv);
        std::printf("  Aged_INTACT: minA=%.3f meanA=%.3f minB=%.3f acc=%.3f 4of4=%.2f | CR: Sil1=%.3f -> Sil2=%.3f (CR_minA=%.3f acc=%.3f)\n",
                    avg.aged.min_a*inv, avg.aged.mean_a*inv, avg.aged.min_b*inv,
                    (avg.aged.a_ok*inv)/16.0, avg.aged.phase_4of4*inv,
                    avg.cr_sil1.D_dir*inv, avg.cr_sil2.D_dir*inv, avg.cr_aged.min_a*inv, (avg.cr_aged.a_ok*inv)/16.0);
        std::printf("  G1_6k(ev=%.1f H=%.2f lat=%.1f) | G2(tf=%.3f/%.3f rx=%.4f interact=%.3f) | r2b2r(0.68=%.4f, 0.72=%.4f)\n",
                    avg.g1_cold.ev*inv, avg.g1_cold.H*inv, avg.g1_cold.latched*inv,
                    avg.tf_slow*inv, avg.tf_fast*inv, avg.g2_rx_diff*inv, avg.g2_interact*inv,
                    avg.r2b_68*inv, avg.r2b_72*inv);
        std::fflush(stdout);
    }

    auto t1 = std::chrono::steady_clock::now();
    std::printf("\nTotal elapsed: %.2f s\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
