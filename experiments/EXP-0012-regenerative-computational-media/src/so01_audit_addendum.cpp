#include "so01_medium.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <cmath>
#include <filesystem>

using namespace exp0012;

int main(int argc, char** argv) {
    std::string out_dir = "runs/so01_holdout";
    uint32_t threads = default_num_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoul(argv[++i]);
    }
    std::filesystem::create_directories(out_dir);
    auto cfg = so01_default_config();
    std::ofstream ofs(out_dir + "/so01_audit_addendum.jsonl");

    std::cout << "=== SO-01 Audit Addendum (Frozen SO01_G0D1_unified, Fresh Holdout Seeds 96001..96002) ===\n";

    // 1. G0 3,000-step NO-CUE autonomous aging (Org A + Org B) on 96001..96002
    std::cout << "\n--- 1. No-Cue 3,000-Step Autonomous Aging (65k, 96001..96002) ---\n";
    for (uint64_t sd : {96001ULL, 96002ULL}) {
        auto g = build_so01_graph(65536, 16, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd);
        So01State st; st.init(g, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01(g, st, cfg, threads);
        std::vector<uint8_t> prev_a(g.N, 0);
        for (uint32_t i = 0; i < g.N; ++i) {
            if (g.role[i] == 4 || g.role[i] == 9) prev_a[i] = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
        }
        double a2d_acc = 0, d2a_acc = 0; int wc = 0;
        for (uint32_t t = 0; t < 3000; ++t) {
            step_so01(g, st, cfg, threads);
            if ((t + 1) % 200 == 0) {
                uint32_t cnt = 0, a2d = 0, d2a = 0;
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 4 || g.role[i] == 9) {
                        ++cnt;
                        uint8_t ca = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
                        if (prev_a[i] && !ca) ++a2d;
                        if (!prev_a[i] && ca) ++d2a;
                        prev_a[i] = ca;
                    }
                }
                a2d_acc += static_cast<double>(a2d) / std::max(1u, cnt);
                d2a_acc += static_cast<double>(d2a) / std::max(1u, cnt);
                ++wc;
            }
        }
        auto f = extract_so01_features(g, st);
        double ma2d = a2d_acc / std::max(1, wc), md2a = d2a_acc / std::max(1, wc);
        std::cout << "  sd=" << sd << " t=3000 nocue: bgA(act/R)=" << std::fixed << std::setprecision(4)
                  << f.a_bg_act << "/" << f.a_bg_R << " bgB(act/R)=" << f.b_bg_act << "/" << f.b_bg_R
                  << " turn=" << ma2d << "/" << md2a << " rec(A/B)=" << f.a_max_r << "/" << f.b_max_r << "\n";
        ofs << "{\"check\":\"g0_nocue_3k\",\"seed\":" << sd
            << ",\"a_bg_act\":" << json_num(f.a_bg_act) << ",\"a_bg_R\":" << json_num(f.a_bg_R)
            << ",\"b_bg_act\":" << json_num(f.b_bg_act) << ",\"b_bg_R\":" << json_num(f.b_bg_R)
            << ",\"a2d\":" << json_num(ma2d) << ",\"d2a\":" << json_num(md2a)
            << ",\"a_max_r\":" << json_num(f.a_max_r) << ",\"b_max_r\":" << json_num(f.b_max_r) << "}\n";
    }

    // 2. G0 Gate 6: Delayed R->B->R causal loop (t_probe = 180) on exact frozen G0 parameters (96001..96002)
    std::cout << "\n--- 2. G0 Gate 6: Delayed R->B->R Causal Loop on Exact Frozen Law (65k, 96001..96002) ---\n";
    for (uint64_t sd : {96001ULL, 96002ULL}) {
        auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, sd);
        Wp02State base; base.init(g, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01_g0(g, base, cfg.g0, threads);
        auto bg0 = compute_bg_stats(g, base);
        float ton0 = static_cast<float>(bg0.mean_amp);
        auto h_int  = eval_history_so01_g0(g, base, cfg.g0, threads, Wp03Intervention::NONE, ton0, sd, 180, false);
        auto h_cb2r = eval_history_so01_g0(g, base, cfg.g0, threads, Wp03Intervention::CUT_BG_TO_REC, ton0, sd, 180, true);
        auto h_cr2b = eval_history_so01_g0(g, base, cfg.g0, threads, Wp03Intervention::CUT_REC_TO_BG, ton0, sd, 180, false);
        auto h_stat = eval_history_so01_g0(g, base, cfg.g0, threads, Wp03Intervention::STATIC_BG_GAIN, ton0, sd, 180, true);
        auto h_pm   = eval_history_so01_g0(g, base, cfg.g0, threads, Wp03Intervention::PASSIVE_M_ONLY, ton0, sd, 180, true);
        std::cout << "  sd=" << sd << " del180: pre_r=" << std::fixed << std::setprecision(4) << h_int.del_pre_max_r
                  << " INTACT=" << h_int.hist_del_rec << " CUT_B2R_PROBE=" << h_cb2r.hist_del_rec
                  << " CUT_R2B_THRU=" << h_cr2b.hist_del_rec << " STATIC_BG=" << h_stat.hist_del_rec
                  << " PASSIVE_M=" << h_pm.hist_del_rec << "\n";
        ofs << "{\"check\":\"g0_del180_r2b2r\",\"seed\":" << sd
            << ",\"pre_r\":" << json_num(h_int.del_pre_max_r)
            << ",\"intact\":" << json_num(h_int.hist_del_rec)
            << ",\"cut_b2r_probe\":" << json_num(h_cb2r.hist_del_rec)
            << ",\"cut_r2b_thru\":" << json_num(h_cr2b.hist_del_rec)
            << ",\"static_bg_probe\":" << json_num(h_stat.hist_del_rec)
            << ",\"passive_m_probe\":" << json_num(h_pm.hist_del_rec) << "}\n";
    }

    // 3. Full G2_intHist telemetry (emit_dd, statBGb, passM, cutA2B) + fixed local constant ton_b=0.35f + N7 dose
    std::cout << "\n--- 3. G2_intHist Full Telemetry + Fixed Local Constant ton_b=0.35f + N7 Dose (65k, 96001..96002) ---\n";
    const float kLocalTonic = 0.35f; // Strictly fixed local constant (zero global summary!)
    for (uint64_t sd : {96001ULL, 96002ULL}) {
        auto g = build_so01_graph(65536, 16, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd);
        So01State base; base.init(g, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01(g, base, cfg, threads, So01Intervention::NONE, kLocalTonic);

        // N7 emission dose check
        double n7_emit = 0.0;
        {
            So01State st = base;
            for (uint32_t t = 0; t <= 64; ++t) {
                if (t <= 8) inject_so01_cue(g, st, 7, t, 1.0f);
                auto em = measure_emission(g, st);
                if (t >= 10) n7_emit += std::hypot(em.ex, em.ey);
                if (t < 64) step_so01(g, st, cfg, threads, So01Intervention::NONE, kLocalTonic);
            }
        }

        // G2_intHist with strictly fixed local kLocalTonic = 0.35f
        So01State st_ctx[2] = {base, base};
        for (int cx = 0; cx < 2; ++cx) {
            for (uint32_t t = 0; t < 260; ++t) {
                if (cx == 1 && t <= 8) inject_so01_cue(g, st_ctx[cx], 0, t, 1.0f);
                step_so01(g, st_ctx[cx], cfg, threads, So01Intervention::NONE, kLocalTonic);
            }
        }
        auto run_iv = [&](So01Intervention iv, double& edd_out, double& mar0_out, double& mar1_out) {
            So01Features f[2][4]; double emd[2][3] = {};
            for (int cx = 0; cx < 2; ++cx) {
                for (int c = 0; c < 4; ++c) {
                    int br = (c < 3) ? c : 8;
                    So01State st = st_ctx[cx];
                    for (uint32_t t = 0; t <= 64; ++t) {
                        if (t <= 8) inject_so01_cue(g, st, br, t, 1.0f);
                        auto em = measure_emission(g, st);
                        if (c < 3 && t >= 10) emd[cx][c] += std::hypot(em.ex, em.ey);
                        if (t == 64) f[cx][c] = extract_so01_features(g, st);
                        if (t < 64) step_so01(g, st, cfg, threads, iv, kLocalTonic);
                    }
                }
            }
            edd_out = 0.0;
            for (int c = 0; c < 3; ++c) {
                double d = std::abs(emd[0][c] - emd[1][c]) / std::max(1e-6, 0.5 * (emd[0][c] + emd[1][c]));
                edd_out = std::max(edd_out, d);
            }
            mar0_out = std::min({l2_rms(f[0][0].b_reg, f[0][1].b_reg), l2_rms(f[0][0].b_reg, f[0][2].b_reg), l2_rms(f[0][1].b_reg, f[0][2].b_reg)});
            mar1_out = std::min({l2_rms(f[1][0].b_reg, f[1][1].b_reg), l2_rms(f[1][0].b_reg, f[1][2].b_reg), l2_rms(f[1][1].b_reg, f[1][2].b_reg)});
            double acc = 0.0;
            for (int c = 0; c < 3; ++c) {
                double s = 0.0;
                for (size_t k = 0; k < 9; ++k) {
                    double v = (f[0][c].b_reg[k] - f[0][3].b_reg[k]) - (f[1][c].b_reg[k] - f[1][3].b_reg[k]);
                    s += v * v;
                }
                acc += std::sqrt(s / 9.0);
            }
            return acc / 3.0;
        };
        double edd_i, m0, m1, d_dummy, m_dummy;
        double i_int  = run_iv(So01Intervention::NONE, edd_i, m0, m1);
        double i_cbg  = run_iv(So01Intervention::CUT_BG_B_TO_REC_B, d_dummy, m_dummy, m_dummy);
        double i_stat = run_iv(So01Intervention::STATIC_BG_B_GAIN, d_dummy, m_dummy, m_dummy);
        double i_pm   = run_iv(So01Intervention::PASSIVE_M_B_ONLY, d_dummy, m_dummy, m_dummy);
        double i_ca2b = run_iv(So01Intervention::CUT_A_TO_B, d_dummy, m_dummy, m_dummy);

        std::cout << "  sd=" << sd << " local_ton=0.35: N7_emit=" << std::fixed << std::setprecision(4) << n7_emit
                  << " | G2_intHist emit_dd=" << edd_i << " interact=" << i_int
                  << " cutBGb=" << i_cbg << " statBGb=" << i_stat
                  << " passM=" << i_pm << " cutA2B=" << i_ca2b << "\n";
        ofs << "{\"check\":\"g2_inthist_full_local_ton\",\"seed\":" << sd
            << ",\"n7_emit_dose\":" << json_num(n7_emit)
            << ",\"emit_dd\":" << json_num(edd_i)
            << ",\"interact\":" << json_num(i_int)
            << ",\"cut_bgb\":" << json_num(i_cbg)
            << ",\"stat_bgb\":" << json_num(i_stat)
            << ",\"pass_m\":" << json_num(i_pm)
            << ",\"cut_a2b\":" << json_num(i_ca2b) << "}\n";
    }
    ofs.flush();
    return 0;
}
