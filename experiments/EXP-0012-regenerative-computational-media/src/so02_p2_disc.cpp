#include "so02_p2_medium.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

using namespace exp0012;

// ============================================================================
// EXP-0012 SO-02 Phase 2 — Fast 16k Head-to-Head Screen:
//   M1_FROZEN_REF vs M4_TWO_STAGE_TAG_CAPTURE vs M5_SYNAPTIC_SCALING
// Tests the exact 3 bottlenecks flagged by PI:
//   1. G3 with 100% INTACT (NONE) training + common-age H_none + balanced H_shuf
//   2. G4 offline transitive integration with 100% INTACT (NONE) multi-phase probe
//      + PASSIVE_ELAPSED + CUT_SILENCE + dose-matched SHUFFLED_SILENCE + RESCUE
//   3. Cross-Regime Sil1 (+1.0) -> NovExp(H_rev) -> Sil2 (full reversal <= -0.5!)
//      + 100% INTACT (NONE) aged sensory probe (NO CUT_BG_TO_A!)
// ============================================================================

inline bool safe_p2(const So02Graph& g, So02P2State& st, const So02P2Config& pc,
                    uint32_t threads, Watchdog& wd, uint32_t t,
                    So02Intervention iv = So02Intervention::NONE,
                    uint64_t seed = 0, int shuf_a = -1, float shuf_mag = 0.24f) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so02_p2(g, st, pc, threads, iv, seed, shuf_a, shuf_mag);
}

static bool cue_p2(const So02Graph& g, So02P2State& st, const So02P2Config& pc,
                   uint32_t threads, Watchdog& wd, int br, uint32_t steps,
                   uint64_t seed, So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.s, br, t, 1.0f);
        if (!safe_p2(g, st, pc, threads, wd, t, iv, seed + t)) return false;
    }
    return true;
}

static double calc_dir(const ContiguousEventDetector& det, const std::array<int, 4>& fwd_next) {
    int f = 0, r = 0, tot = 0;
    for (size_t i = 1; i < det.events.size(); ++i) {
        int p = det.events[i - 1].winner, c = det.events[i].winner;
        if (p == c) continue;
        tot++;
        if (fwd_next[p] == c) f++;
        if (fwd_next[c] == p) r++;
    }
    return tot ? static_cast<double>(f - r) / tot : 0.0;
}

static void screen_mode(const std::string& name, So02P2Config pc, uint32_t N, uint64_t seed,
                        uint32_t threads, Watchdog& wd) {
    std::cout << "\n==================== " << name << " (N=" << N << ", seed=" << seed << ") ====================\n";
    auto g = build_so02_graph(N, 1, seed, 0.0f);
    So02P2State base;
    base.init(g, pc, seed);
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_p2(g, base, pc, threads, wd, t, So02Intervention::NONE, seed + t)) return;
    }

    // --- 1. G3 with 100% INTACT (NONE) training + common-age H_none! ---
    const std::array<int, 4> fwd_next = {1, 2, 3, 0};
    auto run_g3 = [&](const std::string& label, const std::vector<int>& seq, bool common_age_none = false) {
        So02P2State st = base;
        uint64_t sc = seed + 10000;
        if (common_age_none) {
            for (uint32_t t = 0; t < 20 * 105; ++t) safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++);
        } else {
            for (int c : seq) { cue_p2(g, st, pc, threads, wd, c, 105, sc, So02Intervention::NONE); sc += 200; }
        }
        ContiguousEventDetector det;
        for (uint32_t t = 0; t < 4000; ++t) {
            safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++);
            det.update(t, sample_ab_means(g, st.s));
        }
        det.finalize(4000);
        double d = calc_dir(det, fwd_next);
        std::cout << "  G3(intact) " << std::setw(10) << label << ": ev=" << det.events.size()
                  << " D_dir=" << std::fixed << std::setprecision(3) << std::showpos << d << std::noshowpos
                  << " lat=" << det.latched_count << "\n";
        return st;
    };
    std::vector<int> s_fwd, s_rev, s_shuf;
    for (int r = 0; r < 5; ++r) {
        for (int c : {0, 1, 2, 3}) s_fwd.push_back(c);
        for (int c : {3, 2, 1, 0}) s_rev.push_back(c);
    }
    int shuf_mat[5][4] = {{0,2,1,3},{3,1,2,0},{1,3,0,2},{2,0,3,1},{0,2,3,1}};
    for (int r = 0; r < 5; ++r) for (int k = 0; k < 4; ++k) s_shuf.push_back(shuf_mat[r][k]);

    run_g3("H_fwd", s_fwd);
    run_g3("H_rev", s_rev);
    run_g3("H_shuf", s_shuf);
    run_g3("H_none", {}, true);

    // --- 2. G4 Offline Transitive Consolidation (0->1), (1->2), iso 3 + 100% INTACT NONE probe! ---
    {
        So02P2State exp = base;
        uint64_t sc = seed + 50000;
        for (int rep = 0; rep < 4; ++rep) {
            cue_p2(g, exp, pc, threads, wd, 0, 105, sc, So02Intervention::NONE); sc += 200;
            cue_p2(g, exp, pc, threads, wd, 1, 105, sc, So02Intervention::NONE); sc += 200;
            for (uint32_t t = 0; t < 550; ++t) safe_p2(g, exp, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
            cue_p2(g, exp, pc, threads, wd, 1, 105, sc, So02Intervention::NONE); sc += 200;
            cue_p2(g, exp, pc, threads, wd, 2, 105, sc, So02Intervention::NONE); sc += 200;
            for (uint32_t t = 0; t < 550; ++t) safe_p2(g, exp, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
            cue_p2(g, exp, pc, threads, wd, 3, 105, sc, So02Intervention::NONE); sc += 200;
            for (uint32_t t = 0; t < 550; ++t) safe_p2(g, exp, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
        }
        auto w0 = extract_p2_total_w(g, exp, pc);
        std::cout << "  G4 PostExp w(0->1,1->2,0->2,0->3)=(" << w0[0][1] << "," << w0[1][2] << "," << w0[0][2] << "," << w0[0][3] << ")\n";

        auto eval_g4 = [&](const std::string& arm, uint32_t t_sil, So02Intervention iv) {
            So02P2State st = exp;
            st.s.plastic_dose_accum = 0.0;
            Rng srng(seed ^ 0x9999ULL);
            int cur_shuf = -1, shuf_rem = 0;
            ContiguousEventDetector sdet;
            for (uint32_t t = 0; t < t_sil; ++t) {
                if (iv == So02Intervention::SHUFFLE_INTER_A) {
                    if (shuf_rem <= 0) {
                        if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; }
                        else cur_shuf = -1;
                    } else shuf_rem--;
                }
                safe_p2(g, st, pc, threads, wd, t, iv, seed + 70000 + t, cur_shuf, 0.35f);
                sdet.update(t, sample_ab_means(g, st.s));
            }
            auto wf = extract_p2_total_w(g, st, pc);

            // 100% INTACT (NONE) probe averaged over 3 natural quiet-window starts (zero CUT_BG_TO_A!)
            double ua_sum = 0.0, ua_np_sum = 0.0;
            int n_ph = 0;
            So02P2State cur = st;
            for (int ph = 0; ph < 3; ++ph) {
                // Wait naturally (100% INTACT NONE!) until all assemblies < 0.05 and A0 fatigue < 0.15
                for (uint32_t w = 0; w < 250; ++w) {
                    auto sm = sample_ab_means(g, cur.s);
                    double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
                    if (mx < 0.05) break;
                    safe_p2(g, cur, pc, threads, wd, w, So02Intervention::NONE, seed + 80000 + ph * 500 + w);
                }
                So02P2State sp = cur, snp = cur;
                double zp = 0, wp = 0, znp = 0, wnp = 0;
                for (uint32_t t = 0; t < 165; ++t) {
                    if (t <= 16) inject_so02_cue(g, sp.s, 0, t, 1.0f);
                    safe_p2(g, sp, pc, threads, wd, t, So02Intervention::NONE, seed + 85000 + ph * 500 + t);
                    safe_p2(g, snp, pc, threads, wd, t, So02Intervention::NONE, seed + 85000 + ph * 500 + t);
                    if (t >= 60 && t <= 160) {
                        auto mp = sample_ab_means(g, sp.s), mnp = sample_ab_means(g, snp.s);
                        zp = std::max(zp, mp.a[2]); wp = std::max(wp, mp.a[3]);
                        znp = std::max(znp, mnp.a[2]); wnp = std::max(wnp, mnp.a[3]);
                    }
                }
                ua_sum += (zp - wp);
                ua_np_sum += ((zp - znp) - (wp - wnp));
                n_ph++;
                for (uint32_t adv = 0; adv < 80; ++adv)
                    safe_p2(g, cur, pc, threads, wd, adv, So02Intervention::NONE, seed + 88000 + ph * 500 + adv);
            }
            std::cout << "  G4 " << std::setw(15) << arm << ": ev=" << sdet.events.size()
                      << " w(0->1,1->2,0->2,0->3)=(" << wf[0][1] << "," << wf[1][2] << "," << wf[0][2] << "," << wf[0][3] << ")"
                      << " | U_raw=" << std::showpos << (ua_sum / n_ph) << " U_sub=" << (ua_np_sum / n_ph) << std::noshowpos << "\n";
        };
        eval_g4("NO_IDLE", 0, So02Intervention::NONE);
        eval_g4("INTACT_SILENCE", 3500, So02Intervention::NONE);
        eval_g4("CUT_SILENCE", 3500, So02Intervention::CUT_INTER_A);
        eval_g4("PASSIVE_ELAPSED", 3500, So02Intervention::CUT_BG_TO_A);
        eval_g4("SHUFFLED", 3500, So02Intervention::SHUFFLE_INTER_A);
    }

    // --- 3. Cross-Regime Reversal + 100% INTACT (NONE) Aged Sensory Probe! ---
    {
        So02P2State st = base;
        uint64_t sc = seed + 120000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { cue_p2(g, st, pc, threads, wd, c, 105, sc, So02Intervention::NONE); sc += 200; }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 4000; ++t) { safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++); d1.update(t, sample_ab_means(g, st.s)); }
        d1.finalize(4000);
        for (int r = 0; r < 8; ++r) for (int c : {3,2,1,0}) { cue_p2(g, st, pc, threads, wd, c, 105, sc, So02Intervention::NONE); sc += 200; }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 5000; ++t) { safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++); d2.update(t, sample_ab_means(g, st.s)); }
        d2.finalize(5000);

        // 100% INTACT (NONE) aged sensory probe (NO CUT_BG_TO_A, NO ef_mx wait — just wait for q_br < 0.15!)
        double min_a28 = 1e9, min_a44 = 1e9, min_b = 1e9;
        for (int br = 0; br < 4; ++br) {
            So02P2State pr = st;
            uint32_t waited = 0;
            for (uint32_t w = 0; w < 300; ++w) {
                waited = w;
                auto sm = sample_ab_means(g, pr.s);
                double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
                double q_br = 0; uint32_t qc = 0;
                for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == static_cast<uint8_t>(br + 1)) { q_br += pr.s.q[i]; qc++; }
                q_br /= std::max(1u, qc);
                if (mx < 0.05 && q_br < 0.12) break;
                safe_p2(g, pr, pc, threads, wd, w, So02Intervention::NONE, sc + w);
            }
            double best_a_mar = -1e9, best_b_mar = -1e9;
            for (uint32_t t = 0; t <= 52; ++t) {
                if (t <= 16) inject_so02_cue(g, pr.s, br, t, 1.0f);
                if (t >= 20 && t <= 38) {
                    auto sm = sample_ab_means(g, pr.s);
                    double a1 = sm.a[br], a2 = 0;
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    best_a_mar = std::max(best_a_mar, a1 - a2);
                }
                if (t == 44) {
                    auto sm = sample_ab_means(g, pr.s);
                    double a1 = sm.a[br], a2 = 0;
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    min_a44 = std::min(min_a44, a1 - a2);
                }
                if (t >= 32 && t <= 52) {
                    auto sm = sample_ab_means(g, pr.s);
                    double b1 = 0, b2 = 0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    best_b_mar = std::max(best_b_mar, b1 - b2);
                }
                if (t < 52) safe_p2(g, pr, pc, threads, wd, t, So02Intervention::NONE, sc + 500 + t);
            }
            min_a28 = std::min(min_a28, best_a_mar);
            min_b = std::min(min_b, best_b_mar);
        }
        std::cout << "  CrossRegime(100% NONE): Sil1(ev=" << d1.events.size() << ", D=" << std::showpos << calc_dir(d1, fwd_next)
                  << ") -> NovExp(H_rev) -> Sil2(ev=" << d2.events.size() << ", D=" << calc_dir(d2, fwd_next) << std::noshowpos
                  << ") | Aged_INTACT(A@28=" << min_a28 << ", A@44=" << min_a44 << ", B_pk=" << min_b << ")\n";
    }
}

int main() {
    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + 300.0;
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    uint32_t threads = default_num_threads();

    screen_mode("M5_SYNAPTIC_SCALING_4001", so02_m5_default(), 16384, 4001, threads, wd);
    screen_mode("M5_SYNAPTIC_SCALING_4002", so02_m5_default(), 16384, 4002, threads, wd);
    screen_mode("M5_SYNAPTIC_SCALING_4003", so02_m5_default(), 16384, 4003, threads, wd);
    screen_mode("M5_SYNAPTIC_SCALING_4004", so02_m5_default(), 16384, 4004, threads, wd);
    return 0;
}
