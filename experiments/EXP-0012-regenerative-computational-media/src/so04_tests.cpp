#include "so04_apparatus.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace exp0012;

int main(int argc, char** argv) {
    std::string out_dir = "runs/so04_disc";
    for (int a = 1; a + 1 < argc; ++a) {
        if (std::string(argv[a]) == "--out") out_dir = argv[a + 1];
    }

    PersistentPool pool18(18, true);
    PersistentPool pool1(1, true);
    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + 180.0;
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;

    bool t1_ok = true, t2_ok = true, t3_ok = true, t4_ok = true, t5_ok = true;
    bool t6_ok = true, t7_ok = true, t8_ok = true, t9_ok = true;

    // 1. Graph zero-leakage audit (65k & 256k 4-group)
    {
        auto g65 = build_so02_graph(65536, 1, 4001);
        auto g256 = build_so02_graph(262144, 4, 4002);
        if (!g65.audit.zero_leakage_ok() || !g256.audit.zero_leakage_ok()) t1_ok = false;
        std::cout << "[TEST 1] Graph zero-leakage (65k & 256k): " << (t1_ok ? "PASS" : "FAIL") << "\n";
    }

    auto g16 = build_so02_graph(16384, 1, 4001);

    // 2. All 5 portfolio references + bit-exact M5_REF parity vs step_so02_p2 + T=18 vs T=1 parity
    double m5_diff = 0.0, pool_diff = 0.0;
    {
        const std::array<So04Family, 5> refs = {
            So04Family::M5_REF,
            So04Family::SO03_P1_MOD_STP,
            So04Family::SO03_P2_BG_ADAPT,
            So04Family::P2_NO_BG_ADAPT,
            So04Family::SO03_P3_TWOPOOL_GEN
        };
        for (auto fam : refs) {
            auto cfg = make_so04_config(fam);
            So04State s18, s1;
            s18.init(g16, cfg, 4001);
            s1.init(g16, cfg, 4001);
            for (uint32_t t = 0; t < 60; ++t) {
                if (t <= 16) {
                    inject_so04_cue(g16, s18, 0, t, 1.0f);
                    inject_so04_cue(g16, s1,  0, t, 1.0f);
                }
                if (!step_so04(g16, s18, cfg, pool18, So02Intervention::NONE, 200 + t)) t2_ok = false;
                if (!step_so04(g16, s1,  cfg, pool1,  So02Intervention::NONE, 200 + t)) t2_ok = false;
            }
            for (uint32_t i = 0; i < g16.N; ++i) {
                pool_diff = std::max<double>(pool_diff, std::abs(s18.s3.p2.s.a[i] - s1.s3.p2.s.a[i]));
                if (fam == So04Family::P2_NO_BG_ADAPT && s18.s3.bg_b_base[i] != 0.0f) t2_ok = false;
            }
        }
        auto cfg_m5 = make_so04_config(So04Family::M5_REF);
        So04State s_so04;
        s_so04.init(g16, cfg_m5, 4001);
        So02P2State s_ref;
        s_ref.init(g16, cfg_m5.s3.p2, 4001);
        for (uint32_t t = 0; t < 80; ++t) {
            if (t <= 16) {
                inject_so04_cue(g16, s_so04, 0, t, 1.0f);
                inject_so02_cue(g16, s_ref.s, 0, t, 1.0f);
            }
            if (!step_so04(g16, s_so04, cfg_m5, pool18, So02Intervention::NONE, 900 + t)) t2_ok = false;
            if (!step_so02_p2(g16, s_ref, cfg_m5.s3.p2, pool18.num_threads(), So02Intervention::NONE, 900 + t)) t2_ok = false;
        }
        for (uint32_t i = 0; i < g16.N; ++i) {
            m5_diff = std::max<double>(m5_diff, std::abs(s_so04.s3.p2.s.a[i] - s_ref.s.a[i]));
        }
        if (m5_diff > 0.0 || pool_diff > 0.0) t2_ok = false;
        std::cout << "[TEST 2] 5-portfolio + M5_REF parity (m5_diff=" << m5_diff
                  << ", pool_diff=" << pool_diff << "): " << (t2_ok ? "PASS" : "FAIL") << "\n";
    }

    // 3. Full-state isfinite fail-closed NaN/Inf injection across ALL mutable node & edge fields
    int nan_caught = 0, nan_total = 0;
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        auto check_nan = [&](auto&& corrupt_fn, So04Family fam = So04Family::SO03_P3_TWOPOOL_GEN) {
            nan_total++;
            So04Config cfg = make_so04_config(fam);
            cfg.ext_node_channels = 1;
            cfg.ext_edge_channels = 1;
            So04State st;
            st.init(g16, cfg, 4001);
            corrupt_fn(st);
            bool ok = step_so04(g16, st, cfg, pool18, So02Intervention::NONE, 1);
            if (!ok) nan_caught++;
            else t3_ok = false;
        };

        // Node fields (including untouched fields on M5_REF and active fields on P3)
        check_nan([&](So04State& st) { st.s3.p2.s.a[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.p2.s.r[0] = pinf; });
        check_nan([&](So04State& st) { st.s3.p2.s.m[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.p2.s.q[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.p2.s.v[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.p2.s.e_fast[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.p2.s.e_slow[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.p2.s.p_coinc[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.p2.s.s_slow[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.p2.s.r_exc[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.h_bore[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.nu_nov[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.s3.bg_b_base[0] = qnan; }, So04Family::M5_REF);
        check_nan([&](So04State& st) { st.d_dend[0] = qnan; }, So04Family::SO04_F12_DUALCOMP);
        check_nan([&](So04State& st) { st.v_vip[0] = pinf; }, So04Family::SO04_F12_DUALCOMP);
        check_nan([&](So04State& st) { st.ext_node[0][0] = qnan; });

        // Edge fields
        check_nan([&](So04State& st) { st.s3.p2.s.w_e[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.p2.w_cons[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.p2.tag[0] = pinf; });
        check_nan([&](So04State& st) { st.s3.rep_e[0] = qnan; });
        check_nan([&](So04State& st) { st.s3.x_stp[0] = qnan; });
        check_nan([&](So04State& st) { st.ext_edge[0][0] = qnan; });

        std::cout << "[TEST 3] Full-state isfinite fail-closed (" << nan_caught << "/" << nan_total << " caught): "
                  << (t3_ok ? "PASS" : "FAIL") << "\n";
    }

    // 4. sw_ok fail-closed audit in silent arms
    {
        auto cfg = make_so04_config(So04Family::P2_NO_BG_ADAPT);
        So04State st;
        st.init(g16, cfg, 4001);
        bool sw_clean = true;
        bool ok_clean = run_silent_audited(g16, st, cfg, pool18, wd, 40, So02Intervention::NONE, 100, sw_clean,
                                           [](uint32_t, const So04State&) {});
        if (!ok_clean || !sw_clean) t4_ok = false;

        bool sw_dirty = true;
        bool ok_dirty = run_silent_audited(g16, st, cfg, pool18, wd, 20, So02Intervention::NONE, 200, sw_dirty,
                                           [&](uint32_t t, const So04State&) {
                                               if (t == 10) inject_so04_cue(g16, st, 0, 16, 1.0f);
                                           });
        if (ok_dirty || sw_dirty) t4_ok = false;

        bool cw_dirty = true;
        bool ok_cw_dirty = run_silent_audited(g16, st, cfg, pool18, wd, 10, So02Intervention::NONE, 300, cw_dirty,
                                              [&](uint32_t t, const So04State&) {
                                                  if (t == 5) st.s3.p2.s.ctx_writes++;
                                              });
        if (ok_cw_dirty || cw_dirty) t4_ok = false;
        std::cout << "[TEST 4] sw_ok & cw_ok fail-closed audit: " << (t4_ok ? "PASS" : "FAIL") << "\n";
    }

    // 5. So04ContinuousDetector boundary-spanning event & rich dynamical diversity metrics
    {
        So04ContinuousDetector det;
        auto mk_sample = [](int win, double va, int bwin, double vb) {
            FastActSample s{};
            if (win >= 0) s.a[win] = va;
            if (bwin >= 0) s.b[bwin] = vb;
            return s;
        };
        // Synthetic 20050-step trace:
        // Event 0: [100, 130) winner 0, b_winner 0 (dwell=30)
        // Event 1: [200, 220) winner 1, b_winner 1 (dwell=20, gap=70)
        // Event 2: [300, 320) winner 0 (2-cycle: 0->1->0, dwell=20, gap=80)
        // Event 3: [400, 420) winner 0 (self-transition: 0->0, dwell=20, gap=80)
        // Event 4 (boundary-spanning across 10000): [9950, 10040) winner 2, b_winner 2 (dwell=90)
        // Terminal open at 20050: [20020, 20050) winner 3 (contig >= 8)
        for (uint32_t t = 0; t < 20050; ++t) {
            FastActSample sm{};
            if (t >= 100 && t < 130)        sm = mk_sample(0, 0.35, 0, 0.25);
            else if (t >= 200 && t < 220)   sm = mk_sample(1, 0.35, 1, 0.25);
            else if (t >= 300 && t < 320)   sm = mk_sample(0, 0.35, -1, 0.0);
            else if (t >= 400 && t < 420)   sm = mk_sample(0, 0.35, 0, 0.25);
            else if (t >= 9950 && t < 10040) sm = mk_sample(2, 0.35, 2, 0.25);
            else if (t >= 20020)            sm = mk_sample(3, 0.35, 3, 0.25);
            det.update(t, sm);
        }
        det.finalize(20050);

        auto wins = det.bin_windows(10000, {1, 2, 3, 0});
        auto all = det.summarize_all({1, 2, 3, 0});
        // Window 0 [0,10000) should contain all 5 completed events (including boundary-spanning [9950, 10040) intact!)
        if (wins.size() != 3) t5_ok = false;
        if (wins[0].ev != 5 || wins[0].boundary_spanning_count != 1) t5_ok = false;
        if (wins[1].ev != 0 || wins[2].ev != 0) t5_ok = false;
        if (wins[2].terminal_open != 1) t5_ok = false;
        if (all.ev != 5 || all.terminal_open != 1) t5_ok = false;
        // 4 transitions: 0->1, 1->0 (2-cycle), 0->0 (self), 0->2
        if (std::abs(all.self_repeat_rate - 0.25) > 1e-9) t5_ok = false;
        if (std::abs(all.two_cycle_rate - 0.25) > 1e-9) t5_ok = false;
        if (std::abs(all.repeat_rate - 0.50) > 1e-9) t5_ok = false;
        // Dwell of event 4 must be 90 (not truncated to 50!)
        double expected_dwell_mean = (30.0 + 20.0 + 20.0 + 20.0 + 90.0) / 5.0; // 36.0
        if (std::abs(all.dwell_mean - expected_dwell_mean) > 1e-9) t5_ok = false;
        if (all.H_visit <= 0.0 || all.H_trans <= 0.0 || all.gap_mean <= 0.0 || all.gap_sd <= 0.0) t5_ok = false;

        std::cout << "[TEST 5] Continuous detector boundary-spanning & rich metrics (ev=" << all.ev
                  << ", bspan=" << wins[0].boundary_spanning_count
                  << ", dwell_mean=" << all.dwell_mean
                  << ", H_visit=" << all.H_visit
                  << ", H_trans=" << all.H_trans
                  << ", rep=" << all.repeat_rate << "): " << (t5_ok ? "PASS" : "FAIL") << "\n";
    }

    // Build shared settled base at N=16384 for G1/G2/G4/TrackD invariants
    auto cfg_p2nb = make_so04_config(So04Family::P2_NO_BG_ADAPT);
    So04State base;
    base.init(g16, cfg_p2nb, 4001);
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_step_so04(g16, base, cfg_p2nb, pool18, wd, t, So02Intervention::CUT_BG_TO_A, 1000 + t)) {
            t6_ok = t7_ok = t8_ok = t9_ok = false;
        }
    }

    // 6. G2 True Endogenous Factorial (zero artificial boost, identical delivered E_A, H1 > H0 BG_B m)
    So04G2FactorialRes g2f;
    {
        if (!run_so04_g2_factorial(g16, base, cfg_p2nb, pool18, wd, 4001, g2f)) t6_ok = false;
        if (!g2f.executed || !g2f.zero_artificial_boost) t6_ok = false;
        if (g2f.max_delivered_ea_diff > 1e-6) t6_ok = false;
        if (g2f.rx_ea_diff > 1e-6) t6_ok = false;
        if (!(g2f.bgb_m_H1 > g2f.bgb_m_H0 + 1e-4)) t6_ok = false;
        std::cout << "[TEST 6] G2 endogenous factorial (bgb_m H0=" << g2f.bgb_m_H0
                  << " H1=" << g2f.bgb_m_H1
                  << ", intact_ctx=" << g2f.intact_ctx_diff
                  << ", cut_bgb_ctx=" << g2f.cut_bgb_ctx_diff
                  << ", deliv_diff=" << g2f.max_delivered_ea_diff << "): "
                  << (t6_ok ? "PASS" : "FAIL") << "\n";
    }

    // 7. G2 Exact Matched-Dose Pulse Transform (dose_slow / dose_fast within 1%)
    So04G2PulseRes g2p;
    {
        if (!run_so04_g2_pulse(g16, base, cfg_p2nb, pool18, wd, 4001, g2p)) t7_ok = false;
        if (!g2p.executed || !g2p.dose_matched_ok || std::abs(g2p.dose_ratio - 1.0) > 0.01) t7_ok = false;
        std::cout << "[TEST 7] G2 matched-dose pulse (tf_slow=" << g2p.tf_slow
                  << ", tf_fast=" << g2p.tf_fast
                  << ", dose_slow=" << g2p.dose_slow
                  << ", dose_fast=" << g2p.dose_fast
                  << ", ratio=" << g2p.dose_ratio << "): " << (t7_ok ? "PASS" : "FAIL") << "\n";
    }

    // 8. 100% Full-Law G4 & G1 NOT_EXECUTED explicit markers
    So04G4Res g4;
    So04G1Res g1_short;
    {
        if (!run_so04_g1(g16, base, cfg_p2nb, pool18, wd, 4001, false, g1_short)) t8_ok = false;
        if (!g1_short.executed || !g1_short.cold.executed || !g1_short.seeded.executed) t8_ok = false;
        if (g1_short.cut_bg.executed || g1_short.rescue_bg.executed || g1_short.cut_a2b_executed) t8_ok = false;

        if (!run_so04_g4(g16, base, cfg_p2nb, pool18, wd, 4001, {{0, 1, 2, 3}}, g4, true)) t8_ok = false;
        if (!g4.executed || !g4.full_law_iti || !g4.sw_ok || g4.variants.size() != 1) t8_ok = false;
        std::cout << "[TEST 8] Full-law G4 & G1 NOT_EXECUTED markers (G4 UA=" << g4.intact.ua_sub
                  << ", UB=" << g4.intact.ub_sub << ", shuf_ok=" << g4.shuf_dose_ok
                  << "): " << (t8_ok ? "PASS" : "FAIL") << "\n";
    }

    // 9. Hardened Track D + Extensible SO-04 custom_step hook
    So04TrackDRes td;
    {
        if (!run_so04_track_d(g16, base, cfg_p2nb, pool18, wd, 4001, {{0, 1, 2, 3}}, td, 2, true)) t9_ok = false;
        if (!td.executed || !td.sw_ok || td.variants.size() != 1) t9_ok = false;

        // Verify SO04_F12_DUALCOMP, SO04_F12_QUIET, and causal So04Ablation hooks
        auto run_f12_short = [&](So04Family fam, So04Ablation abl4) {
            auto c4 = make_so04_config(fam, So03Ablation{}, abl4);
            So04State s4;
            s4.init(g16, c4, 4001);
            for (uint32_t t = 0; t < 200; ++t) {
                uint32_t ph = t % 50;
                int br = static_cast<int>((t / 50) % 4);
                if (ph <= 16) inject_so04_cue(g16, s4, br, ph, 1.0f);
                if (!step_so04(g16, s4, c4, pool18, So02Intervention::NONE, 700 + t)) t9_ok = false;
            }
            return s4;
        };
        auto s_dc = run_f12_short(So04Family::SO04_F12_DUALCOMP, So04Ablation{});
        auto s_qt = run_f12_short(So04Family::SO04_F12_QUIET,    So04Ablation{});
        auto s_dp2 = run_f12_short(So04Family::SO04_DUALCOMP_P2, So04Ablation{});
        auto s_nd = run_f12_short(So04Family::SO04_F12_DUALCOMP, So04Ablation{true,  false, false, false});
        auto s_nv = run_f12_short(So04Family::SO04_F12_DUALCOMP, So04Ablation{false, true,  false, false});
        auto s_nn = run_f12_short(So04Family::SO04_F12_DUALCOMP, So04Ablation{false, false, true,  false});
        auto s_nb = run_f12_short(So04Family::SO04_F12_DUALCOMP, So04Ablation{false, false, false, true});
        double d_nd = 0.0, d_nv = 0.0, d_nn = 0.0, d_nb = 0.0;
        for (uint32_t i = 0; i < g16.N; ++i) {
            d_nd = std::max<double>(d_nd, std::abs(s_dc.s3.p2.s.a[i] - s_nd.s3.p2.s.a[i]));
            d_nv = std::max<double>(d_nv, std::abs(s_dc.s3.p2.s.a[i] - s_nv.s3.p2.s.a[i]));
            d_nb = std::max<double>(d_nb, std::abs(s_dc.s3.bg_b_base[i] - s_nb.s3.bg_b_base[i]));
        }
        for (size_t e = 0; e < g16.src.size(); ++e) {
            d_nn = std::max<double>(d_nn, std::abs(s_dc.s3.p2.s.w_e[e] - s_nn.s3.p2.s.w_e[e]));
        }
        if (d_nd <= 1e-6 || d_nv <= 1e-6 || d_nn <= 1e-6 || d_nb <= 1e-6) t9_ok = false;
        (void)s_qt;
        (void)s_dp2;

        // Verify extensible SO-04 hook
        So04Config cfg_ext = make_so04_config(So04Family::SO04_CUSTOM);
        cfg_ext.ext_node_channels = 1;
        cfg_ext.custom_step = [](const So02Graph& g, So04State& st, const So04Config& c,
                                 PersistentPool& pool, So02Intervention iv,
                                 uint64_t seed, int shuf_a, float shuf_m) -> bool {
            if (!step_so03(g, st.s3, c.s3, pool, iv, seed, shuf_a, shuf_m)) return false;
            st.ext_node[0][0] += 0.01f;
            return true;
        };
        So04State st_ext;
        st_ext.init(g16, cfg_ext, 4001);
        if (!step_so04(g16, st_ext, cfg_ext, pool18, So02Intervention::NONE, 1)) t9_ok = false;
        if (std::abs(st_ext.ext_node[0][0] - 0.01f) > 1e-6f) t9_ok = false;

        std::cout << "[TEST 9] Hardened Track D & extensible SO-04 hook (TD int=" << td.intact.harvest_rate
                  << ", sw_cnt=" << td.intact.switch_count << "): " << (t9_ok ? "PASS" : "FAIL") << "\n";
    }

    bool all_ok = t1_ok && t2_ok && t3_ok && t4_ok && t5_ok && t6_ok && t7_ok && t8_ok && t9_ok;
    std::filesystem::create_directories(out_dir);
    std::ofstream ofs(out_dir + "/so04_tests.json");
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"all_pass\": " << (all_ok ? "true" : "false") << ",\n"
        << "  \"tests\": {\n"
        << "    \"1_graph_zero_leakage\": " << (t1_ok ? "true" : "false") << ",\n"
        << "    \"2_portfolio_and_m5_ref_parity\": " << (t2_ok ? "true" : "false") << ",\n"
        << "    \"3_full_state_isfinite_fail_closed\": " << (t3_ok ? "true" : "false") << ",\n"
        << "    \"4_sw_cw_fail_closed_audit\": " << (t4_ok ? "true" : "false") << ",\n"
        << "    \"5_continuous_detector_boundary_and_rich\": " << (t5_ok ? "true" : "false") << ",\n"
        << "    \"6_g2_endogenous_factorial\": " << (t6_ok ? "true" : "false") << ",\n"
        << "    \"7_g2_matched_dose_pulse\": " << (t7_ok ? "true" : "false") << ",\n"
        << "    \"8_full_law_g4_and_not_executed\": " << (t8_ok ? "true" : "false") << ",\n"
        << "    \"9_hardened_track_d_and_ext_hook\": " << (t9_ok ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"m5_ref_diff\": " << m5_diff << ",\n"
        << "  \"pool_diff\": " << pool_diff << ",\n"
        << "  \"nan_caught\": " << nan_caught << ",\n"
        << "  \"nan_total\": " << nan_total << ",\n"
        << "  \"g2_bgb_m_H0\": " << g2f.bgb_m_H0 << ",\n"
        << "  \"g2_bgb_m_H1\": " << g2f.bgb_m_H1 << ",\n"
        << "  \"g2_max_delivered_ea_diff\": " << g2f.max_delivered_ea_diff << ",\n"
        << "  \"g2_dose_ratio\": " << g2p.dose_ratio << "\n"
        << "}\n";

    std::cout << "SUMMARY: " << (all_ok ? "9/9 PASS" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}
