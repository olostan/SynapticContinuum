#include "so03_apparatus.hpp"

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
    std::string out_dir = "runs/so03_disc";
    for (int a = 1; a + 1 < argc; ++a) {
        if (std::string(argv[a]) == "--out") out_dir = argv[a + 1];
    }

    PersistentPool pool18(18, true);
    PersistentPool pool1(1, true);

    bool t1_ok = true, t2_ok = true, t3_ok = true, t4_ok = true;
    bool t5_ok = true, t6_ok = true, t7_ok = true, t8_ok = true;

    // 1. Graph zero-leakage audit (65k & 256k 4-group)
    {
        auto g65 = build_so02_graph(65536, 1, 4001);
        auto g256 = build_so02_graph(262144, 4, 4002);
        if (!g65.audit.zero_leakage_ok() || !g256.audit.zero_leakage_ok()) t1_ok = false;
        std::cout << "[TEST 1] Graph zero-leakage (65k & 256k): " << (t1_ok ? "PASS" : "FAIL") << "\n";
    }

    auto g16 = build_so02_graph(16384, 1, 4001);
    const std::array<So03Candidate, 3> p_cands = {
        So03Candidate::P1_MOD_STP,
        So03Candidate::P2_BG_ADAPT,
        So03Candidate::P3_TWOPOOL_GEN
    };

    // 2. Zero-sens_gate & zero-sensory-write (sw==0, cw==0) in silence for P1/P2/P3
    {
        for (auto cand : p_cands) {
            auto cfg = make_so03_config(cand);
            So03State st;
            st.init(g16, cfg, 4001);
            uint64_t sw0 = st.p2.s.sensory_writes, cw0 = st.p2.s.ctx_writes;
            for (uint32_t t = 0; t < 300; ++t) {
                if (!step_so03(g16, st, cfg, pool18, So02Intervention::NONE, 100 + t)) t2_ok = false;
            }
            if (st.p2.s.sensory_writes != sw0 || st.p2.s.ctx_writes != cw0) t2_ok = false;
        }
        std::cout << "[TEST 2] Zero-sens_gate & zero sensory/ctx writes in silence (P1/P2/P3): " << (t2_ok ? "PASS" : "FAIL") << "\n";
    }

    // 3. Bit-exact PersistentPool (T=18) vs single-thread (T=1) parity (max_diff == 0.0) for P1/P2/P3
    double max_pool_diff = 0.0;
    {
        for (auto cand : p_cands) {
            auto cfg = make_so03_config(cand);
            So03State s18, s1;
            s18.init(g16, cfg, 4001);
            s1.init(g16, cfg, 4001);
            for (uint32_t t = 0; t < 80; ++t) {
                if (t <= 16) {
                    inject_so03_cue(g16, s18, 0, t, 1.0f);
                    inject_so03_cue(g16, s1,  0, t, 1.0f);
                }
                if (!step_so03(g16, s18, cfg, pool18, So02Intervention::NONE, 200 + t)) t3_ok = false;
                if (!step_so03(g16, s1,  cfg, pool1,  So02Intervention::NONE, 200 + t)) t3_ok = false;
            }
            for (uint32_t i = 0; i < g16.N; ++i) {
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.p2.s.a[i] - s1.p2.s.a[i]));
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.nu_nov[i] - s1.nu_nov[i]));
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.h_bore[i] - s1.h_bore[i]));
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.bg_b_base[i] - s1.bg_b_base[i]));
            }
            for (size_t e = 0; e < g16.src.size(); ++e) {
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.x_stp[e] - s1.x_stp[e]));
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.rep_e[e] - s1.rep_e[e]));
                max_pool_diff = std::max<double>(max_pool_diff, std::abs(s18.p2.s.w_e[e] - s1.p2.s.w_e[e]));
            }
        }
        if (max_pool_diff > 0.0) t3_ok = false;
        std::cout << "[TEST 3] Bit-exact PersistentPool T=18 vs T=1 (max_diff=" << max_pool_diff << "): " << (t3_ok ? "PASS" : "FAIL") << "\n";
    }

    // 4. Exact sham_diff == 0.0 determinism across two identical runs
    double sham_diff = 0.0;
    {
        auto cfg = make_so03_config(So03Candidate::P3_TWOPOOL_GEN);
        So03State sa, sb;
        sa.init(g16, cfg, 4001);
        sb.init(g16, cfg, 4001);
        for (uint32_t t = 0; t < 100; ++t) {
            if (t <= 16) { inject_so03_cue(g16, sa, 1, t, 1.0f); inject_so03_cue(g16, sb, 1, t, 1.0f); }
            if (!step_so03(g16, sa, cfg, pool18, So02Intervention::NONE, 500 + t)) t4_ok = false;
            if (!step_so03(g16, sb, cfg, pool18, So02Intervention::NONE, 500 + t)) t4_ok = false;
        }
        for (uint32_t i = 0; i < g16.N; ++i) {
            sham_diff = std::max<double>(sham_diff, std::abs(sa.p2.s.a[i] - sb.p2.s.a[i]));
        }
        if (sham_diff > 0.0) t4_ok = false;
        std::cout << "[TEST 4] Exact determinism (sham_diff=" << sham_diff << "): " << (t4_ok ? "PASS" : "FAIL") << "\n";
    }

    // 5. Fail-closed NaN/Inf detection & return propagation
    {
        auto cfg = make_so03_config(So03Candidate::P2_BG_ADAPT);
        So03State st;
        st.init(g16, cfg, 4001);
        st.p2.s.a[0] = std::numeric_limits<float>::quiet_NaN();
        bool ok = step_so03(g16, st, cfg, pool18, So02Intervention::NONE, 1);
        if (ok) t5_ok = false;
        std::cout << "[TEST 5] Fail-closed NaN/Inf detection: " << (t5_ok ? "PASS" : "FAIL") << "\n";
    }

    // 6. Causal ablation hooks (no_stp, no_bore, no_nov, no_bg_adapt) measurably alter state
    {
        auto run_short = [&](So03Candidate cand, So03Ablation abl) {
            auto cfg = make_so03_config(cand, abl);
            So03State st;
            st.init(g16, cfg, 4001);
            for (uint32_t t = 0; t < 400; ++t) {
                uint32_t ph = t % 50;
                int br = static_cast<int>((t / 50) % 4);
                if (ph <= 16) inject_so03_cue(g16, st, br, ph, 1.0f);
                step_so03(g16, st, cfg, pool18, So02Intervention::NONE, 700 + t);
            }
            return st;
        };
        auto st_p1 = run_short(So03Candidate::P1_MOD_STP, So03Ablation{});
        auto st_p1_nostp = run_short(So03Candidate::P1_MOD_STP, So03Ablation{true, false, false, false});
        auto st_p3 = run_short(So03Candidate::P3_TWOPOOL_GEN, So03Ablation{});
        auto st_nobore = run_short(So03Candidate::P3_TWOPOOL_GEN, So03Ablation{false, true, false, false});
        auto st_nonov = run_short(So03Candidate::P3_TWOPOOL_GEN, So03Ablation{false, false, true, false});
        auto st_nobg = run_short(So03Candidate::P3_TWOPOOL_GEN, So03Ablation{false, false, false, true});

        auto max_diff_a = [&](const So03State& x, const So03State& y) {
            double d = 0.0;
            for (uint32_t i = 0; i < g16.N; ++i) d = std::max<double>(d, std::abs(x.p2.s.a[i] - y.p2.s.a[i]));
            return d;
        };
        auto max_diff_bgb = [&](const So03State& x, const So03State& y) {
            double d = 0.0;
            for (uint32_t i = 0; i < g16.N; ++i) d = std::max<double>(d, std::abs(x.bg_b_base[i] - y.bg_b_base[i]));
            return d;
        };
        double d_stp = max_diff_a(st_p1, st_p1_nostp);
        double d_bore = max_diff_a(st_p3, st_nobore);
        double d_nov = max_diff_a(st_p3, st_nonov);
        double d_bg = max_diff_bgb(st_p3, st_nobg);
        if (d_stp <= 1e-6 || d_bore <= 1e-7 || d_nov <= 1e-6 || d_bg <= 1e-6) t6_ok = false;
        std::cout << "[TEST 6] Causal ablation hooks (d_stp=" << d_stp << ", d_bore=" << d_bore
                  << ", d_nov=" << d_nov << ", d_bg=" << d_bg << "): " << (t6_ok ? "PASS" : "FAIL") << "\n";
    }

    // 7. Track D zero-oracle actuator invariant
    {
        So03TrackDConfig tc;
        So03MotorPort mp_conn, mp_open;
        mp_conn.reset(0);
        mp_open.reset(0);
        std::array<double, 4> b_sig = {0.02, 0.35, 0.01, 0.02}; // k* = 1 -> (1 + 1) % 4 = 2
        for (uint32_t step = 0; step < tc.min_contig; ++step) {
            mp_conn.update_motor(b_sig, tc, true);
            mp_open.update_motor(b_sig, tc, false);
        }
        if (mp_conn.pos != 2 || mp_open.pos != 0) t7_ok = false;
        auto sham_check = make_yoked_zw_sham({{0, 1, 2, 3}}, 2, 3);
        if (sham_check[0] != std::vector<int>({0, 1, 3, 2})) t7_ok = false;
        std::cout << "[TEST 7] Track D zero-oracle actuator & Z<->W sham invariant (conn=" << mp_conn.pos
                  << ", open=" << mp_open.pos << "): " << (t7_ok ? "PASS" : "FAIL") << "\n";
    }

    // 8. Immutable M5_REF exact parity vs step_so02_p2 (0.00e+00)
    double m5_diff = 0.0;
    {
        auto cfg = make_so03_config(So03Candidate::M5_REF);
        So03State s_so03;
        s_so03.init(g16, cfg, 4001);
        So02P2State s_ref;
        s_ref.init(g16, cfg.p2, 4001);
        for (uint32_t t = 0; t < 80; ++t) {
            if (t <= 16) {
                inject_so03_cue(g16, s_so03, 0, t, 1.0f);
                inject_so02_cue(g16, s_ref.s, 0, t, 1.0f);
            }
            if (!step_so03(g16, s_so03, cfg, pool18, So02Intervention::NONE, 900 + t)) t8_ok = false;
            if (!step_so02_p2(g16, s_ref, cfg.p2, pool18.num_threads(), So02Intervention::NONE, 900 + t)) t8_ok = false;
        }
        for (uint32_t i = 0; i < g16.N; ++i) {
            m5_diff = std::max<double>(m5_diff, std::abs(s_so03.p2.s.a[i] - s_ref.s.a[i]));
        }
        if (m5_diff > 0.0) t8_ok = false;
        std::cout << "[TEST 8] Immutable M5_REF exact parity (max_diff=" << m5_diff << "): " << (t8_ok ? "PASS" : "FAIL") << "\n";
    }

    bool all_ok = t1_ok && t2_ok && t3_ok && t4_ok && t5_ok && t6_ok && t7_ok && t8_ok;
    std::filesystem::create_directories(out_dir);
    std::ofstream ofs(out_dir + "/so03_tests.json");
    ofs << "{\n"
        << "  \"all_pass\": " << (all_ok ? "true" : "false") << ",\n"
        << "  \"tests\": {\n"
        << "    \"1_graph_zero_leakage\": " << (t1_ok ? "true" : "false") << ",\n"
        << "    \"2_zero_sens_gate_silence\": " << (t2_ok ? "true" : "false") << ",\n"
        << "    \"3_pool_t18_vs_t1_bit_exact\": " << (t3_ok ? "true" : "false") << ",\n"
        << "    \"4_determinism_sham_diff\": " << (t4_ok ? "true" : "false") << ",\n"
        << "    \"5_nan_inf_fail_closed\": " << (t5_ok ? "true" : "false") << ",\n"
        << "    \"6_causal_ablation_hooks\": " << (t6_ok ? "true" : "false") << ",\n"
        << "    \"7_track_d_zero_oracle_actuator\": " << (t7_ok ? "true" : "false") << ",\n"
        << "    \"8_m5_ref_exact_parity\": " << (t8_ok ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"max_pool_diff\": " << max_pool_diff << ",\n"
        << "  \"sham_diff\": " << sham_diff << ",\n"
        << "  \"m5_ref_diff\": " << m5_diff << "\n"
        << "}\n";

    std::cout << "SUMMARY: " << (all_ok ? "8/8 PASS" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}
