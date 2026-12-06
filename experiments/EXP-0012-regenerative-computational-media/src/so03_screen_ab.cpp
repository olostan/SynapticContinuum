#include "so03_hybrid_ab.hpp"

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

static bool cue_ab(const So02Graph& g, HybridABState& st, const HybridABConfig& hc, PersistentPool& pool,
                   int branch, uint32_t steps, uint64_t sb, float amp = 1.0f) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.s, branch, t, amp);
        if (!step_hybrid_ab(g, st, hc, pool, So02Intervention::NONE, sb + t)) return false;
    }
    return true;
}

struct PhaseProbeRes {
    double min_a = 1e9, mean_a = 0.0, min_b = 1e9;
    int a_ok = 0, phase_4of4 = 0;
};

static PhaseProbeRes run_multiphase_probe(const So02Graph& g, const HybridABState& st_in,
                                          const HybridABConfig& hc, PersistentPool& pool, uint64_t sb) {
    PhaseProbeRes out;
    HybridABState anchor = st_in;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_ab_means(g, anchor.s);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        step_hybrid_ab(g, anchor, hc, pool, So02Intervention::NONE, sb + t);
    }
    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    double sum_a = 0.0;
    int tot = 0;
    for (size_t pi = 0; pi < waits.size(); ++pi) {
        HybridABState ph_st = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            step_hybrid_ab(g, ph_st, hc, pool, So02Intervention::NONE, sb + 1000 + pi * 100 + w);
        }
        int br_wins = 0;
        for (int br = 0; br < 4; ++br) {
            HybridABState pr = ph_st;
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
                step_hybrid_ab(g, pr, hc, pool, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t);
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
    double ua_no = 0, ua_int = 0, ua_cut = 0, ua_pas = 0;
    double ub_no = 0, ub_int = 0, ub_cut = 0, ub_pas = 0;
    double ratio = 0;
};

struct ScreenABRes {
    G4BlockRes g4_200, g4_550;
    TransSummary h_none, h_shuf, p1_fwd, p1_rev, p2_fwd, p2_rev;
    PhaseProbeRes aged;
    TransSummary cr_sil1, cr_sil2;
    TransSummary g1_cold;
    double g2_rx_diff = 0, g2_interact = 0, tf_slow = 0, tf_fast = 0;
};

static ScreenABRes run_screen_ab(const HybridABConfig& hc, uint64_t seed, PersistentPool& pool) {
    ScreenABRes out;
    const uint32_t N = 16384;
    So02Graph g = build_so02_graph(N, 1, seed, hc.base.b_angle_jitter);

    HybridABState base;
    base.init(g, hc, seed + 111);
    for (uint32_t t = 0; t < 1800; ++t) {
        step_hybrid_ab(g, base, hc, pool, So02Intervention::FREEZE_PLASTICITY, seed + 1000 + t);
    }

    // --- 1. 100% NONE G4 (both iti=200 and iti=550, pairs V_A={0,1,2,3}, V_B={1,2,3,0}) ---
    auto run_g4_suite = [&](uint32_t iti_steps, G4BlockRes& res) {
        std::vector<std::array<int, 4>> vars = {{0,1,2,3}, {1,2,3,0}};
        for (size_t vi = 0; vi < vars.size(); ++vi) {
            int X = vars[vi][0], Y = vars[vi][1], Z = vars[vi][2], W = vars[vi][3];
            uint64_t vb = seed + 300000 + iti_steps * 1000 + vi * 80000;
            HybridABState exp = base;
            uint64_t sc = vb;
            for (int rep = 0; rep < 3; ++rep) {
                cue_ab(g, exp, hc, pool, X, 105, sc); sc += 200;
                cue_ab(g, exp, hc, pool, Y, 105, sc); sc += 200;
                for (uint32_t t = 0; t < iti_steps; ++t) step_hybrid_ab(g, exp, hc, pool, So02Intervention::NONE, sc++);
                cue_ab(g, exp, hc, pool, Y, 105, sc); sc += 200;
                cue_ab(g, exp, hc, pool, Z, 105, sc); sc += 200;
                for (uint32_t t = 0; t < iti_steps; ++t) step_hybrid_ab(g, exp, hc, pool, So02Intervention::NONE, sc++);
                cue_ab(g, exp, hc, pool, W, 105, sc); sc += 200;
                for (uint32_t t = 0; t < iti_steps; ++t) step_hybrid_ab(g, exp, hc, pool, So02Intervention::NONE, sc++);
            }

            auto probe_arm = [&](const HybridABState& st_in, bool is_no_idle, uint64_t ps,
                                 double& ua_s, double& ub_s) {
                double s_ua = 0, s_ub = 0;
                HybridABState cur = st_in;
                int bz = (Z + 3) % 4, bw = (W + 3) % 4;
                for (int ph = 0; ph < 3; ++ph) {
                    if (!is_no_idle || ph > 0) {
                        for (uint32_t w = 0; w < 220; ++w) {
                            auto sm = sample_ab_means(g, cur.s);
                            if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                            step_hybrid_ab(g, cur, hc, pool, So02Intervention::NONE, ps + ph * 800 + w);
                        }
                    }
                    HybridABState sp = cur, snp = cur;
                    double za = 0, wa = 0, zan = 0, wan = 0;
                    double zb = 0, wb = 0, zbn = 0, wbn = 0;
                    for (uint32_t t = 0; t < 225; ++t) {
                        if (t <= 16) inject_so02_cue(g, sp.s, X, t, 1.0f);
                        step_hybrid_ab(g, sp, hc, pool, So02Intervention::NONE, ps + 3000 + ph * 800 + t);
                        step_hybrid_ab(g, snp, hc, pool, So02Intervention::NONE, ps + 3000 + ph * 800 + t);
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
                        step_hybrid_ab(g, cur, hc, pool, So02Intervention::NONE, ps + 6000 + ph * 800 + adv);
                    }
                }
                ua_s = s_ua / 3.0; ub_s = s_ub / 3.0;
            };

            auto run_sil = [&](uint32_t t_sil, So02Intervention iv, uint64_t sb) -> HybridABState {
                HybridABState st = exp;
                for (uint32_t t = 0; t < t_sil; ++t) step_hybrid_ab(g, st, hc, pool, iv, sb + t);
                return st;
            };

            HybridABState st_no  = run_sil(0,    So02Intervention::NONE,        vb + 10000);
            HybridABState st_int = run_sil(3500, So02Intervention::NONE,        vb + 20000);
            HybridABState st_cut = run_sil(3500, So02Intervention::CUT_INTER_A, vb + 30000);
            HybridABState st_pas = run_sil(3500, So02Intervention::CUT_BG_TO_A, vb + 40000);

            auto wf = extract_ab_total_w(g, st_int);
            res.ratio += wf[X][Z] / std::max(1e-4, wf[X][W]);

            double ua, ub;
            probe_arm(st_no,  true,  vb + 10000, ua, ub); res.ua_no  += ua; res.ub_no  += ub;
            probe_arm(st_int, false, vb + 20000, ua, ub); res.ua_int += ua; res.ub_int += ub;
            probe_arm(st_cut, false, vb + 30000, ua, ub); res.ua_cut += ua; res.ub_cut += ub;
            probe_arm(st_pas, false, vb + 40000, ua, ub); res.ua_pas += ua; res.ub_pas += ub;
        }
        double inv = 1.0 / vars.size();
        res.ua_no *= inv; res.ua_int *= inv; res.ua_cut *= inv; res.ua_pas *= inv;
        res.ub_no *= inv; res.ub_int *= inv; res.ub_cut *= inv; res.ub_pas *= inv;
        res.ratio *= inv;
    };

    run_g4_suite(200, out.g4_200);
    run_g4_suite(550, out.g4_550);

    // --- 2. G3 Specificity (T_sil=2500) ---
    auto run_g3 = [&](const std::array<int, 4>& cyc, bool rev, bool shuf, bool none, uint64_t sb) -> TransSummary {
        std::array<int, 4> fwd_next = {};
        for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
        HybridABState st = base;
        uint64_t sc = sb;
        if (none) {
            for (uint32_t t = 0; t < 2100; ++t) step_hybrid_ab(g, st, hc, pool, So02Intervention::NONE, sc++);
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
            for (int c : seq) { cue_ab(g, st, hc, pool, c, 105, sc); sc += 200; }
        }
        ContiguousEventDetector det;
        for (uint32_t t = 0; t < 2500; ++t) {
            step_hybrid_ab(g, st, hc, pool, So02Intervention::NONE, sc++);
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
        HybridABState st = base;
        uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { cue_ab(g, st, hc, pool, c, 105, sc); sc += 200; }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 3000; ++t) { step_hybrid_ab(g, st, hc, pool, So02Intervention::NONE, sc++); d1.update(t, sample_ab_means(g, st.s)); }
        d1.finalize(3000);
        out.cr_sil1 = summarize_contig(d1, canon_fwd);

        out.aged = run_multiphase_probe(g, st, hc, pool, seed + 720000);

        for (int r = 0; r < 8; ++r) for (int c : {3,2,1,0}) { cue_ab(g, st, hc, pool, c, 105, sc); sc += 200; }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 3500; ++t) { step_hybrid_ab(g, st, hc, pool, So02Intervention::NONE, sc++); d2.update(t, sample_ab_means(g, st.s)); }
        d2.finalize(3500);
        out.cr_sil2 = summarize_contig(d2, canon_fwd);
    }

    // --- 5. G1 Cold_6k + G2 Replay (t=0) + tf(S/F) ---
    {
        HybridABState st = base;
        ContiguousEventDetector d_cold;
        for (uint32_t t = 0; t < 6000; ++t) {
            step_hybrid_ab(g, st, hc, pool, So02Intervention::NONE, seed + 800000 + t);
            d_cold.update(t, sample_ab_means(g, st.s));
        }
        d_cold.finalize(6000);
        out.g1_cold = summarize_contig(d_cold, {1, 2, 3, 0});

        auto run_pulse = [&](bool fast_p) -> double {
            HybridABState sp = base;
            double pk = 0.0;
            for (uint32_t t = 0; t < 120; ++t) {
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 6) {
                        if (fast_p) { if (t >= 10 && t < 13) { sp.s.a[i] = 0.95f; sp.s.r[i] = 0.0f; } }
                        else        { if (t >= 10 && t < 44) { sp.s.a[i] = 0.50f; sp.s.r[i] = 0.0f; } }
                    }
                }
                step_hybrid_ab(g, sp, hc, pool, So02Intervention::CUT_A_TO_E, seed + 80000 + t);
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
        HybridABState s_live = base;
        std::vector<std::array<double, 4>> live_b(160);
        for (uint32_t t = 0; t < 160; ++t) {
            if (t <= 16) inject_so02_cue(g, s_live.s, 0, t, 1.0f);
            rec_x[t].resize(ea_nodes.size()); rec_y[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                rec_x[t][k] = s_live.s.a[ea_nodes[k]];
                rec_y[t][k] = s_live.s.r[ea_nodes[k]];
            }
            step_hybrid_ab(g, s_live, hc, pool, So02Intervention::NONE, seed + 86000 + t);
            live_b[t] = sample_ab_means(g, s_live.s).b;
        }
        auto replay_b = [&](float bg_b_boost, std::vector<std::array<double, 4>>& out_b) {
            HybridABState sr = base;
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
                step_hybrid_ab(g, sr, hc, pool, So02Intervention::NONE, seed + 86000 + t);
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
    }

    return out;
}

} // namespace

int main() {
    PersistentPool pool(18, true);
    std::vector<std::pair<std::string, HybridABConfig>> models;

    {
        HybridABConfig c = hybrid_ab_default();
        models.push_back({"AB_v1_bal", c});
    }
    {
        HybridABConfig c = hybrid_ab_default();
        c.w_fast_decay = 0.00050f;
        c.eta_fast = 0.085f;
        c.tag_rate_1hop = 0.14f;
        c.tag_rate_2hop = 0.22f;
        c.tag_thresh = 0.20f;
        c.eta_cons_capture = 0.090f;
        c.eta_cons_ltd = 0.085f;
        c.c_ltd_nu = 3.00f;
        c.B_cons = 0.70f;
        c.B_tot = 0.90f;
        models.push_back({"AB_v2_strong2hop", c});
    }
    {
        HybridABConfig c = hybrid_ab_default();
        c.tau_rec = 150.0f;
        c.U_stp = 0.060f;
        c.w_fast_decay = 0.00075f;
        c.eta_fast = 0.070f;
        c.tag_rate_1hop = 0.11f;
        c.tag_rate_2hop = 0.18f;
        c.tag_thresh = 0.24f;
        c.eta_cons_capture = 0.085f;
        c.eta_cons_ltd = 0.095f;
        c.c_ltd_nu = 3.50f;
        c.B_cons = 0.70f;
        c.B_tot = 0.85f;
        c.bg_b_base_rate = 0.005f;
        models.push_back({"AB_v3_fastSTP_nuLTD", c});
    }

    models.clear();
    {
        HybridABConfig c = hybrid_ab_default();
        c.w_fast_decay = 0.00050f;
        c.eta_fast = 0.085f;
        c.tag_rate_1hop = 0.14f;
        c.tag_rate_2hop = 0.22f;
        c.tag_thresh = 0.20f;
        c.eta_cons_capture = 0.090f;
        c.eta_cons_ltd = 0.085f;
        c.c_ltd_nu = 3.00f;
        c.B_cons = 0.70f;
        c.B_tot = 0.90f;
        // Fix nu_nbr suppression of X->Z probe: faster g_nu (0.12) & moderate c_nu (3.5), c_nbr_inh (0.75)
        c.g_nu = 0.12f;
        c.c_nu = 3.50f;
        c.c_nbr_inh = 0.75f;
        c.tau_rec = 140.0f;
        c.U_stp = 0.055f;
        models.push_back({"AB_v4_probeFix", c});
    }

    const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};
    auto t0 = std::chrono::steady_clock::now();

    std::printf("=== EXP-0012 SO-03 Phase 2B AB_Hybrid Screen (N=16384, seeds 4001, 4002) ===\n");
    for (const auto& kv : models) {
        ScreenABRes avg{};
        avg.aged.min_a = 0.0;
        avg.aged.min_b = 0.0;
        for (uint64_t sd : seeds) {
            ScreenABRes r = run_screen_ab(kv.second, sd, pool);
            avg.g4_200.ua_no += r.g4_200.ua_no; avg.g4_200.ua_int += r.g4_200.ua_int;
            avg.g4_200.ua_cut += r.g4_200.ua_cut; avg.g4_200.ua_pas += r.g4_200.ua_pas;
            avg.g4_200.ub_int += r.g4_200.ub_int; avg.g4_200.ub_cut += r.g4_200.ub_cut;
            avg.g4_200.ub_pas += r.g4_200.ub_pas; avg.g4_200.ratio += r.g4_200.ratio;

            avg.g4_550.ua_no += r.g4_550.ua_no; avg.g4_550.ua_int += r.g4_550.ua_int;
            avg.g4_550.ua_cut += r.g4_550.ua_cut; avg.g4_550.ua_pas += r.g4_550.ua_pas;
            avg.g4_550.ub_int += r.g4_550.ub_int; avg.g4_550.ub_cut += r.g4_550.ub_cut;
            avg.g4_550.ub_pas += r.g4_550.ub_pas; avg.g4_550.ratio += r.g4_550.ratio;

            avg.h_none.D_dir += r.h_none.D_dir; avg.h_none.H += r.h_none.H; avg.h_none.ev += r.h_none.ev;
            avg.h_shuf.D_dir += r.h_shuf.D_dir; avg.h_shuf.H += r.h_shuf.H; avg.h_shuf.ev += r.h_shuf.ev;
            avg.p1_fwd.D_dir += r.p1_fwd.D_dir; avg.p1_fwd.H += r.p1_fwd.H; avg.p1_rev.D_dir += r.p1_rev.D_dir;
            avg.p2_fwd.D_dir += r.p2_fwd.D_dir; avg.p2_fwd.H += r.p2_fwd.H; avg.p2_rev.D_dir += r.p2_rev.D_dir;

            avg.aged.min_a += r.aged.min_a; avg.aged.mean_a += r.aged.mean_a;
            avg.aged.min_b += r.aged.min_b; avg.aged.a_ok += r.aged.a_ok; avg.aged.phase_4of4 += r.aged.phase_4of4;

            avg.cr_sil1.D_dir += r.cr_sil1.D_dir; avg.cr_sil2.D_dir += r.cr_sil2.D_dir;
            avg.g1_cold.ev += r.g1_cold.ev; avg.g1_cold.H += r.g1_cold.H; avg.g1_cold.latched += r.g1_cold.latched;
            avg.g2_rx_diff += r.g2_rx_diff; avg.g2_interact += r.g2_interact;
            avg.tf_slow += r.tf_slow; avg.tf_fast += r.tf_fast;
        }
        double inv = 0.5;
        std::printf("\n[%s]\n", kv.first.c_str());
        std::printf("  G4_200(100%%NONE): UA(no=%.3f int=%.3f cut=%.3f pas=%.3f) UB(int=%.3f cut=%.3f pas=%.3f) xz/w=%.2fx\n",
                    avg.g4_200.ua_no*inv, avg.g4_200.ua_int*inv, avg.g4_200.ua_cut*inv, avg.g4_200.ua_pas*inv,
                    avg.g4_200.ub_int*inv, avg.g4_200.ub_cut*inv, avg.g4_200.ub_pas*inv, avg.g4_200.ratio*inv);
        std::printf("  G4_550(100%%NONE): UA(no=%.3f int=%.3f cut=%.3f pas=%.3f) UB(int=%.3f cut=%.3f pas=%.3f) xz/w=%.2fx\n",
                    avg.g4_550.ua_no*inv, avg.g4_550.ua_int*inv, avg.g4_550.ua_cut*inv, avg.g4_550.ua_pas*inv,
                    avg.g4_550.ub_int*inv, avg.g4_550.ub_cut*inv, avg.g4_550.ub_pas*inv, avg.g4_550.ratio*inv);
        std::printf("  G3(2500): H_none(D=%.3f H=%.2f ev=%.1f) H_shuf(D=%.3f H=%.2f ev=%.1f) | P1(f=%.3f H=%.2f r=%.3f) P2(f=%.3f H=%.2f r=%.3f)\n",
                    avg.h_none.D_dir*inv, avg.h_none.H*inv, avg.h_none.ev*inv,
                    avg.h_shuf.D_dir*inv, avg.h_shuf.H*inv, avg.h_shuf.ev*inv,
                    avg.p1_fwd.D_dir*inv, avg.p1_fwd.H*inv, avg.p1_rev.D_dir*inv,
                    avg.p2_fwd.D_dir*inv, avg.p2_fwd.H*inv, avg.p2_rev.D_dir*inv);
        std::printf("  Aged_INTACT(no sens_gate): minA=%.3f meanA=%.3f minB=%.3f acc=%.3f 4of4=%.2f | CR: Sil1=%.3f -> Sil2=%.3f\n",
                    avg.aged.min_a*inv, avg.aged.mean_a*inv, avg.aged.min_b*inv,
                    (avg.aged.a_ok*inv)/16.0, avg.aged.phase_4of4*inv,
                    avg.cr_sil1.D_dir*inv, avg.cr_sil2.D_dir*inv);
        std::printf("  G1_6k(ev=%.1f H=%.2f lat=%.1f) | G2(tf=%.3f/%.3f rx=%.4f interact=%.3f)\n",
                    avg.g1_cold.ev*inv, avg.g1_cold.H*inv, avg.g1_cold.latched*inv,
                    avg.tf_slow*inv, avg.tf_fast*inv, avg.g2_rx_diff*inv, avg.g2_interact*inv);
        std::fflush(stdout);
    }

    auto t1 = std::chrono::steady_clock::now();
    std::printf("\nTotal elapsed: %.2f s\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
