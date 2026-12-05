#include "common.hpp"
#include "graph.hpp"
#include "anchors.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "metal_bench.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

int run_tests(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 WP00 Unit Tests & Verified Reference Anchors ===\n";
    int failures = 0;

    // 1. Anchor A1: Barkley 2D Excitable Medium
    auto a1 = run_anchor_a1_barkley();
    std::cout << "[A1 Barkley 2D] pass=" << (a1.pass ? "PASS" : "FAIL")
              << " cfl=" << a1.cfl
              << " planar_peak=" << a1.planar_peak_right
              << " spiral_mid=" << a1.spiral_active_mid
              << " spiral_end=" << a1.spiral_active_end
              << " delta=" << a1.spiral_temporal_delta
              << " wall=" << a1.wall_sec << "s\n";
    if (!a1.pass) ++failures;

    // 2. Anchor A2: Hopfield Associative Completion
    auto a2 = run_anchor_a2_hopfield();
    std::cout << "[A2 Hopfield]   pass=" << (a2.pass ? "PASS" : "FAIL")
              << " partial_ov=" << a2.partial_cue_overlap
              << " wrong_ov=" << a2.wrong_cue_max_overlap
              << " E_part=" << a2.partial_cue_energy
              << " E_wrong=" << a2.wrong_cue_energy
              << " wall=" << a2.wall_sec << "s\n";
    if (!a2.pass) ++failures;

    // 3. Topology invariants across all 6 families
    bool topo_ok = true;
    for (TopologyKind tk : {TopologyKind::T0_LATTICE_2D, TopologyKind::T1_RAND_REG,
                            TopologyKind::T2_SMALL_WORLD, TopologyKind::T3_MODULAR,
                            TopologyKind::T4_DEGREE_HET, TopologyKind::T5_RECEPTIVE}) {
        GraphConfig cfg;
        cfg.kind = tk;
        cfg.N = 4096;
        cfg.mean_deg = 16;
        cfg.seed = 101;
        GraphStats gs;
        auto g = build_graph(cfg, &gs);
        bool ok = (g.N == 4096 && g.num_edges() > 0 && gs.largest_wcc > 3500);
        if (!ok) topo_ok = false;
        std::cout << "[Topo " << std::setw(14) << topology_name(tk) << "] "
                  << (ok ? "PASS" : "FAIL")
                  << " E=" << gs.E << " deg=" << std::fixed << std::setprecision(1) << gs.mean_deg
                  << " (p95=" << gs.p95_deg << ",max=" << gs.max_deg << ")"
                  << " clust=" << std::setprecision(4) << gs.sampled_clustering
                  << " path=" << std::setprecision(2) << gs.sampled_mean_path
                  << " wcc=" << gs.largest_wcc << "\n";
    }
    if (!topo_ok) ++failures;

    // 4. F7 Mass-conservation invariant check
    {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T2_SMALL_WORLD;
        cfg.N = 4096;
        cfg.mean_deg = 16;
        cfg.seed = 202;
        auto g = build_graph(cfg);
        FieldState st;
        st.allocate(g.N, LawFamily::F7_CONSERVATIVE_CHEM, 202);
        init_warm_state(st, g, LawFamily::F7_CONSERVATIVE_CHEM, WarmInitKind::W4_MULTI_INTERACT, 202);
        for (int t = 0; t < 50; ++t) step_law(g, st, LawFamily::F7_CONSERVATIVE_CHEM, num_threads);
        double max_mass_err = 0.0;
        for (uint32_t i = 0; i < g.N; ++i) {
            double tot = static_cast<double>(st.a[i]) + st.r[i] + st.m[i] + st.q[i];
            max_mass_err = std::max(max_mass_err, std::abs(tot - 1.0));
        }
        bool ok = (max_mass_err < 1e-5);
        std::cout << "[F7 Mass Cons]  pass=" << (ok ? "PASS" : "FAIL")
                  << " max_mass_err=" << std::scientific << max_mass_err << std::fixed << "\n";
        if (!ok) ++failures;
    }

    // 5. F5 Modulation causal intervention sanity check (NONE vs CLAMP_M_ZERO differs)
    {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T3_MODULAR;
        cfg.N = 4096;
        cfg.mean_deg = 16;
        cfg.seed = 303;
        auto g = build_graph(cfg);
        auto p_intact = evaluate_law_smoke(g, LawFamily::F5_MODULATORY, WarmInitKind::W4_MULTI_INTERACT, 60, 303, num_threads, F5Intervention::NONE);
        auto p_clamp = evaluate_law_smoke(g, LawFamily::F5_MODULATORY, WarmInitKind::W4_MULTI_INTERACT, 60, 303, num_threads, F5Intervention::CLAMP_M_ZERO);
        bool ok = p_intact.finite_ok && p_clamp.finite_ok &&
                  (std::abs(p_intact.mean_act - p_clamp.mean_act) > 1e-3 ||
                   std::abs(p_intact.active_frac - p_clamp.active_frac) > 1e-3);
        std::cout << "[F5 Mod Causal] pass=" << (ok ? "PASS" : "FAIL")
                  << " intact_mean=" << std::setprecision(4) << p_intact.mean_act
                  << " clamp_mean=" << p_clamp.mean_act << "\n";
        if (!ok) ++failures;
    }

    // 6. F6 VM determinism & bounds check
    {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T1_RAND_REG;
        cfg.N = 4096;
        cfg.mean_deg = 16;
        cfg.seed = 404;
        auto g = build_graph(cfg);
        auto r1 = run_f6_smoke(g, F6Arm::F6c_LOCAL_REINF, 48, 404, num_threads);
        auto r2 = run_f6_smoke(g, F6Arm::F6c_LOCAL_REINF, 48, 404, num_threads);
        bool ok = r1.pheno.finite_ok &&
                  std::abs(r1.pheno.mean_act - r2.pheno.mean_act) < 1e-9 &&
                  r1.total_vm_ops == r2.total_vm_ops &&
                  r1.copy_events == r2.copy_events;
        std::cout << "[F6 VM Determ]  pass=" << (ok ? "PASS" : "FAIL")
                  << " ops=" << r1.total_vm_ops
                  << " uniq=" << r1.unique_programs
                  << " copies=" << r1.copy_events
                  << " top_share=" << std::setprecision(3) << r1.top_program_share << "\n";
        if (!ok) ++failures;
    }

    // 7. Metal vs CPU numerical parity (2D + CSR)
    auto m2d = run_metal_2d_bench(128, 128, 20, true);
    bool m2d_ok = m2d.available && m2d.max_abs_diff_vs_cpu >= 0.0 && m2d.max_abs_diff_vs_cpu < 1e-4;
    std::cout << "[Metal 2D Par]  pass=" << (m2d_ok ? "PASS" : "FAIL")
              << " device=\"" << m2d.device_name << "\""
              << " max_abs_diff=" << std::scientific << m2d.max_abs_diff_vs_cpu << std::fixed << "\n";
    if (!m2d_ok) ++failures;

    GraphConfig c_par;
    c_par.kind = TopologyKind::T2_SMALL_WORLD;
    c_par.N = 16384;
    c_par.mean_deg = 16;
    c_par.unit_weights = true;
    c_par.seed = 505;
    auto g_par = build_graph(c_par);
    auto mcsr = run_metal_csr_bench(g_par.N, g_par.row_ptr.data(), g_par.src.data(), g_par.num_edges(), 20, true);
    bool mcsr_ok = mcsr.available && mcsr.max_abs_diff_vs_cpu >= 0.0 && mcsr.max_abs_diff_vs_cpu < 1e-4;
    std::cout << "[Metal CSR Par] pass=" << (mcsr_ok ? "PASS" : "FAIL")
              << " max_abs_diff=" << std::scientific << mcsr.max_abs_diff_vs_cpu << std::fixed << "\n";
    if (!mcsr_ok) ++failures;

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n"
            << "  \"failures\": " << failures << ",\n"
            << "  \"anchor_a1\": {\"pass\": " << (a1.pass ? "true" : "false")
            << ", \"cfl\": " << a1.cfl
            << ", \"planar_peak_right\": " << a1.planar_peak_right
            << ", \"spiral_active_mid\": " << a1.spiral_active_mid
            << ", \"spiral_active_end\": " << a1.spiral_active_end
            << ", \"spiral_temporal_delta\": " << a1.spiral_temporal_delta << "},\n"
            << "  \"anchor_a2\": {\"pass\": " << (a2.pass ? "true" : "false")
            << ", \"partial_cue_overlap\": " << a2.partial_cue_overlap
            << ", \"wrong_cue_max_overlap\": " << a2.wrong_cue_max_overlap
            << ", \"partial_cue_energy\": " << a2.partial_cue_energy
            << ", \"wrong_cue_energy\": " << a2.wrong_cue_energy << "},\n"
            << "  \"metal_2d_parity\": {\"pass\": " << (m2d_ok ? "true" : "false")
            << ", \"device\": \"" << json_escape(m2d.device_name) << "\""
            << ", \"max_abs_diff\": " << m2d.max_abs_diff_vs_cpu << "},\n"
            << "  \"metal_csr_parity\": {\"pass\": " << (mcsr_ok ? "true" : "false")
            << ", \"max_abs_diff\": " << mcsr.max_abs_diff_vs_cpu << "}\n"
            << "}\n";
    }

    std::cout << "=== Tests complete: failures=" << failures << " ===\n";
    return failures == 0 ? 0 : 1;
}

int run_smoke(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 WP00 Multi-Family x Multi-Topology Feasibility Smoke ===\n";
    double t_start = now_sec();
    std::vector<std::string> json_rows;

    // 1. Medium-scale (N=65,536, d=16) cross-family smoke across non-2D topologies
    const uint32_t N_med = 65536;
    const uint32_t steps_med = 120;
    std::vector<TopologyKind> topos = {
        TopologyKind::T1_RAND_REG,
        TopologyKind::T2_SMALL_WORLD,
        TopologyKind::T3_MODULAR,
        TopologyKind::T4_DEGREE_HET
    };
    std::vector<LawFamily> fams = {
        LawFamily::F0_DIFFUSE,
        LawFamily::F1_RD_GRAPH,
        LawFamily::F2_EXCITABLE_AUT,
        LawFamily::F3_OSC_PHASE_AMP,
        LawFamily::F4_RECEPTIVE_ATTR,
        LawFamily::F5_MODULATORY,
        LawFamily::F7_CONSERVATIVE_CHEM,
        LawFamily::F8_PRED_RESIDUAL
    };

    for (size_t ti = 0; ti < topos.size(); ++ti) {
        GraphConfig cfg;
        cfg.kind = topos[ti];
        cfg.N = N_med;
        cfg.mean_deg = 16;
        cfg.seed = 1000 + ti;
        GraphStats gs;
        auto g = build_graph(cfg, &gs);
        std::cout << "\n--- Topology " << topology_name(cfg.kind)
                  << " (N=" << gs.N << ", E=" << gs.E
                  << ", deg=" << std::fixed << std::setprecision(1) << gs.mean_deg
                  << ", clust=" << std::setprecision(4) << gs.sampled_clustering
                  << ", path=" << std::setprecision(2) << gs.sampled_mean_path
                  << ", build=" << gs.build_sec << "s) ---\n";

        for (LawFamily fam : fams) {
            WarmInitKind w = (fam == LawFamily::F4_RECEPTIVE_ATTR) ? WarmInitKind::W2_DORMANT_ORG : WarmInitKind::W4_MULTI_INTERACT;
            auto p = evaluate_law_smoke(g, fam, w, steps_med, 2000 + ti * 100 + static_cast<uint64_t>(fam), num_threads);
            std::cout << "  " << std::left << std::setw(20) << law_name(fam)
                      << " " << std::setw(22) << regime_name(p.regime)
                      << " act=" << std::fixed << std::setprecision(3) << p.active_frac
                      << " quiet=" << p.quiet_frac
                      << " dt=" << std::setprecision(4) << p.temporal_delta
                      << " cueAB=" << p.cue_sep_l2
                      << " cue0=" << p.cue_vs_nocue_l2
                      << " les=" << p.lesion_delta_l2
                      << " sham=" << p.sham_delta_l2
                      << " (" << std::setprecision(2) << p.wall_sec << "s)\n";

            std::ostringstream os;
            os << "    {\"block\": \"med_64k_matrix\", \"topology\": \"" << topology_name(cfg.kind)
               << "\", \"law\": \"" << law_name(fam)
               << "\", \"warm\": \"" << warm_name(w)
               << "\", \"N\": " << g.N << ", \"E\": " << g.num_edges()
               << ", \"regime\": \"" << regime_name(p.regime)
               << "\", \"active_frac\": " << p.active_frac
               << ", \"quiet_frac\": " << p.quiet_frac
               << ", \"temporal_delta\": " << p.temporal_delta
               << ", \"persistence_ratio\": " << p.persistence_ratio
               << ", \"cue_sep_l2\": " << p.cue_sep_l2
               << ", \"cue_vs_nocue_l2\": " << p.cue_vs_nocue_l2
               << ", \"lesion_delta_l2\": " << p.lesion_delta_l2
               << ", \"sham_delta_l2\": " << p.sham_delta_l2
               << ", \"wall_sec\": " << p.wall_sec << "}";
            json_rows.push_back(os.str());
        }
    }

    // 2. Warm initial condition contrast (W0..W4) on T2_SMALL_WORLD (N=65536) for F1, F4, F7, F8
    {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T2_SMALL_WORLD;
        cfg.N = N_med;
        cfg.mean_deg = 16;
        cfg.seed = 3001;
        auto g = build_graph(cfg);
        std::cout << "\n--- Warm Init Contrast (T2_SMALL_WORLD, N=65536) ---\n";
        for (LawFamily fam : {LawFamily::F1_RD_GRAPH, LawFamily::F4_RECEPTIVE_ATTR,
                              LawFamily::F7_CONSERVATIVE_CHEM, LawFamily::F8_PRED_RESIDUAL}) {
            for (WarmInitKind w : {WarmInitKind::W0_COLD, WarmInitKind::W1_NOISE_MATCHED,
                                   WarmInitKind::W2_DORMANT_ORG, WarmInitKind::W3_SINGLE_REGEN,
                                   WarmInitKind::W4_MULTI_INTERACT}) {
                auto p = evaluate_law_smoke(g, fam, w, 100, 3100 + static_cast<uint64_t>(w), num_threads);
                std::cout << "  " << std::left << std::setw(20) << law_name(fam)
                          << " " << std::setw(18) << warm_name(w)
                          << " " << std::setw(22) << regime_name(p.regime)
                          << " act=" << std::fixed << std::setprecision(3) << p.active_frac
                          << " cueAB=" << std::setprecision(4) << p.cue_sep_l2
                          << " awaken=" << p.dormancy_awaken << "\n";
                std::ostringstream os;
                os << "    {\"block\": \"warm_contrast\", \"topology\": \"T2_SMALL_WORLD\", \"law\": \""
                   << law_name(fam) << "\", \"warm\": \"" << warm_name(w)
                   << "\", \"N\": " << g.N << ", \"regime\": \"" << regime_name(p.regime)
                   << "\", \"active_frac\": " << p.active_frac
                   << ", \"quiet_frac\": " << p.quiet_frac
                   << ", \"cue_sep_l2\": " << p.cue_sep_l2
                   << ", \"dormancy_awaken\": " << p.dormancy_awaken
                   << ", \"wall_sec\": " << p.wall_sec << "}";
                json_rows.push_back(os.str());
            }
        }
    }

    // 3. F5 Modulation factorial causal intervention suite (T3_MODULAR, N=65536)
    {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T3_MODULAR;
        cfg.N = N_med;
        cfg.mean_deg = 16;
        cfg.seed = 4001;
        auto g = build_graph(cfg);
        std::cout << "\n--- F5 Modulation Factorial Interventions (T3_MODULAR, N=65536) ---\n";
        for (F5Intervention iv : {F5Intervention::NONE, F5Intervention::CUT_M_TO_A,
                                  F5Intervention::CUT_A_TO_M, F5Intervention::CLAMP_M_ZERO,
                                  F5Intervention::SHUFFLE_M, F5Intervention::GAIN_ONLY}) {
            auto p = evaluate_law_smoke(g, LawFamily::F5_MODULATORY, WarmInitKind::W4_MULTI_INTERACT, 100, 4100, num_threads, iv);
            std::cout << "  " << std::left << std::setw(16) << f5_iv_name(iv)
                      << " " << std::setw(22) << regime_name(p.regime)
                      << " act=" << std::fixed << std::setprecision(3) << p.active_frac
                      << " cueAB=" << std::setprecision(4) << p.cue_sep_l2
                      << " les=" << p.lesion_delta_l2 << "\n";
            std::ostringstream os;
            os << "    {\"block\": \"f5_factorial\", \"topology\": \"T3_MODULAR\", \"law\": \"F5_MODULATORY\", \"intervention\": \""
               << f5_iv_name(iv) << "\", \"regime\": \"" << regime_name(p.regime)
               << "\", \"active_frac\": " << p.active_frac
               << ", \"cue_sep_l2\": " << p.cue_sep_l2
               << ", \"lesion_delta_l2\": " << p.lesion_delta_l2
               << ", \"wall_sec\": " << p.wall_sec << "}";
            json_rows.push_back(os.str());
        }
    }

    // 4. F6 Program-Mediated Propagation & Reinforcement Suite (T2_SMALL_WORLD, N=32768)
    {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T2_SMALL_WORLD;
        cfg.N = 32768;
        cfg.mean_deg = 16;
        cfg.seed = 5001;
        auto g = build_graph(cfg);
        std::cout << "\n--- F6 Program VM & Reinforcement Arms (T2_SMALL_WORLD, N=32768) ---\n";
        uint64_t local_reinf_copies = 0;
        for (F6Arm arm : {F6Arm::F6a_FROZEN_MIX, F6Arm::F6b_OUTER_EVO, F6Arm::F6c_LOCAL_REINF,
                          F6Arm::F6d_SUPERVISED_BOOT, F6Arm::F6_CTL_NO_COPY,
                          F6Arm::F6_CTL_UNCOND_COPY, F6Arm::F6_CTL_YOKED_REINF,
                          F6Arm::F6_CTL_RANDOM_BANK}) {
            auto r = run_f6_smoke(g, arm, 96, 5100, num_threads, local_reinf_copies);
            if (arm == F6Arm::F6c_LOCAL_REINF) local_reinf_copies = r.copy_events;
            std::cout << "  " << std::left << std::setw(20) << f6_arm_name(arm)
                      << " " << std::setw(22) << regime_name(r.pheno.regime)
                      << " act=" << std::fixed << std::setprecision(3) << r.pheno.active_frac
                      << " cueAB=" << std::setprecision(4) << r.pheno.cue_sep_l2
                      << " uniq=" << r.unique_programs
                      << " top=" << std::setprecision(2) << r.top_program_share
                      << " nop=" << r.nop_fraction
                      << " copies=" << r.copy_events
                      << " degen=" << (r.degeneracy_flag ? "YES" : "no")
                      << " (" << r.pheno.wall_sec << "s)\n";
            std::ostringstream os;
            os << "    {\"block\": \"f6_arms\", \"topology\": \"T2_SMALL_WORLD\", \"arm\": \""
               << f6_arm_name(arm) << "\", \"N\": " << g.N
               << ", \"regime\": \"" << regime_name(r.pheno.regime)
               << "\", \"active_frac\": " << r.pheno.active_frac
               << ", \"quiet_frac\": " << r.pheno.quiet_frac
               << ", \"cue_sep_l2\": " << r.pheno.cue_sep_l2
               << ", \"unique_programs\": " << r.unique_programs
               << ", \"top_program_share\": " << r.top_program_share
               << ", \"nop_fraction\": " << r.nop_fraction
               << ", \"copy_events\": " << r.copy_events
               << ", \"mutation_events\": " << r.mutation_events
               << ", \"total_vm_ops\": " << r.total_vm_ops
               << ", \"degeneracy_flag\": " << (r.degeneracy_flag ? "true" : "false")
               << ", \"wall_sec\": " << r.pheno.wall_sec << "}";
            json_rows.push_back(os.str());
        }
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::cout << "\nSmoke suite complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | Peak RSS: " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n"
            << "  \"total_wall_sec\": " << total_wall << ",\n"
            << "  \"peak_rss_mib\": " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
            << "  \"rows\": [\n";
        for (size_t i = 0; i < json_rows.size(); ++i) {
            ofs << json_rows[i] << (i + 1 < json_rows.size() ? ",\n" : "\n");
        }
        ofs << "  ]\n}\n";
    }
    return 0;
}

int run_profile(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 WP00 Scale-Stratified CPU vs Metal Profiling ===\n";
    std::cout << "CPU threads: " << num_threads << " | Hard RSS safety cap: 40 GiB\n\n";
    double t_start = now_sec();
    std::vector<std::string> json_rows;

    // Part A: Metal vs CPU on Regular 2D Lattice (256^2, 1024^2, 2048^2=4.19M, 3872^2=14.99M)
    std::cout << "--- Part A: Regular 2D Lattice (F1_RD_2D) — Metal GPU vs CPU ---\n";
    struct LatticeCase { uint32_t W; uint32_t steps; };
    std::vector<LatticeCase> lat_cases = {
        {256, 200},
        {1024, 100},
        {2048, 50},
        {3872, 20} // 14,992,384 nodes (~15M)
    };
    for (auto lc : lat_cases) {
        uint64_t N = static_cast<uint64_t>(lc.W) * lc.W;
        auto mres = run_metal_2d_bench(lc.W, lc.W, lc.steps, false);

        // CPU 2D reference timing (multi-threaded)
        std::vector<float> u(N, 0.0f), v(N, 0.0f), un(N, 0.0f), vn(N, 0.0f);
        for (uint32_t y = lc.W / 2; y < lc.W; ++y)
            for (uint32_t x = lc.W / 2; x < lc.W; ++x) u[static_cast<uint64_t>(y) * lc.W + x] = 0.85f;
        uint32_t cpu_steps = std::min(lc.steps, (N > 2000000) ? 5u : 20u);
        double tc0 = now_sec();
        for (uint32_t s = 0; s < cpu_steps; ++s) {
            parallel_for(lc.W, num_threads, [&](uint32_t y0, uint32_t y1, uint32_t) {
                for (uint32_t y = y0; y < y1; ++y) {
                    uint32_t ym = (y + lc.W - 1) % lc.W;
                    uint32_t yp = (y + 1) % lc.W;
                    for (uint32_t x = 0; x < lc.W; ++x) {
                        uint32_t xm = (x + lc.W - 1) % lc.W;
                        uint32_t xp = (x + 1) % lc.W;
                        uint64_t idx = static_cast<uint64_t>(y) * lc.W + x;
                        float uc = u[idx], vc = v[idx];
                        float avg = 0.25f * (u[y * lc.W + xm] + u[y * lc.W + xp] + u[ym * lc.W + x] + u[yp * lc.W + x]);
                        float lap = avg - uc;
                        float uth = (vc + 0.07f) / 0.78f;
                        float du = 14.0f * uc * (1.0f - uc) * (uc - uth) + 0.85f * lap;
                        float dv = 0.45f * (uc - 0.85f * vc);
                        un[idx] = std::clamp(uc + 0.04f * du, 0.0f, 1.0f);
                        vn[idx] = std::clamp(vc + 0.04f * dv, 0.0f, 1.0f);
                    }
                }
            });
            u.swap(un); v.swap(vn);
        }
        double cpu_dt = now_sec() - tc0;
        double cpu_sps = cpu_steps / std::max(1e-9, cpu_dt);
        double speedup = mres.available ? (mres.steps_per_sec / std::max(1e-9, cpu_sps)) : 0.0;
        auto mem = query_memory();

        std::cout << "  2D " << lc.W << "x" << lc.W << " (N=" << N << ")"
                  << " | CPU: " << std::fixed << std::setprecision(1) << cpu_sps << " step/s"
                  << " | Metal: " << mres.steps_per_sec << " step/s (" << std::setprecision(1) << mres.m_node_steps_per_sec << " Mnode-step/s)"
                  << " | GPU/CPU: " << std::setprecision(2) << speedup << "x"
                  << " | RSS: " << (mem.current_rss_bytes / (1024.0 * 1024.0)) << " MiB\n";

        std::ostringstream os;
        os << "    {\"kind\": \"lattice_2d\", \"N\": " << N << ", \"W\": " << lc.W
           << ", \"cpu_steps_per_sec\": " << cpu_sps
           << ", \"metal_steps_per_sec\": " << mres.steps_per_sec
           << ", \"metal_m_node_steps_per_sec\": " << mres.m_node_steps_per_sec
           << ", \"gpu_over_cpu\": " << speedup
           << ", \"rss_mib\": " << (mem.current_rss_bytes / (1024.0 * 1024.0)) << "}";
        json_rows.push_back(os.str());
    }

    // Part B: Arbitrary CSR Sparse Graphs across the scale ladder (16k -> 64k -> 256k -> 1M -> 4M -> 15M)
    std::cout << "\n--- Part B: Sparse CSR Graphs (T2_SMALL_WORLD) — CPU Multi-Thread & Metal GPU ---\n";
    struct ScaleCase {
        uint32_t N;
        uint32_t deg;
        uint32_t cpu_steps;
        uint32_t metal_steps;
        bool run_f6;
        bool run_metal;
        bool unit_weights;
    };
    std::vector<ScaleCase> cases = {
        {16384,    16, 100, 100, true,  true,  false},
        {65536,    16, 100, 100, true,  true,  false},
        {262144,   16,  50,  50, true,  true,  false},
        {262144,   32,  30,  50, false, true,  false},
        {1048576,  16,  20,  30, true,  true,  true},
        {1048576,  32,  15,  30, false, true,  true},
        {4194304,  16,  10,  20, false, true,  true},
        {4194304,  32,   5,  15, false, true,  true},
        {15000000, 16,   3,   5, false, true,  true}, // 240M edges (~1.03 GiB CSR + state)
        {15000000, 32,   2,   5, false, true,  true}  // 480M edges (~1.95 GiB CSR + state)
    };

    for (const auto& sc : cases) {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T2_SMALL_WORLD;
        cfg.N = sc.N;
        cfg.mean_deg = sc.deg;
        cfg.unit_weights = sc.unit_weights;
        cfg.seed = 7000 + sc.N + sc.deg;

        GraphStats gs;
        CSRGraph g;
        try {
            g = build_graph(cfg, &gs);
        } catch (const std::exception& ex) {
            std::cout << "  [SKIPPED] N=" << sc.N << " d=" << sc.deg << " reason=" << ex.what() << "\n";
            continue;
        }

        // CPU F1_RD_GRAPH
        FieldState st;
        st.allocate(g.N, LawFamily::F1_RD_GRAPH, cfg.seed);
        init_warm_state(st, g, LawFamily::F1_RD_GRAPH, WarmInitKind::W4_MULTI_INTERACT, cfg.seed);
        double t0 = now_sec();
        for (uint32_t s = 0; s < sc.cpu_steps; ++s) {
            step_law(g, st, LawFamily::F1_RD_GRAPH, num_threads);
        }
        double cpu_dt = now_sec() - t0;
        double cpu_sps = sc.cpu_steps / std::max(1e-9, cpu_dt);
        double cpu_meps = (static_cast<double>(g.num_edges()) * sc.cpu_steps) / std::max(1e-9, cpu_dt) / 1e6;

        // CPU F6_PROGRAM_VM (when enabled)
        double f6_sps = 0.0, f6_mops = 0.0;
        if (sc.run_f6) {
            uint32_t f6_steps = std::min(20u, sc.cpu_steps);
            auto f6r = run_f6_smoke(g, F6Arm::F6a_FROZEN_MIX, f6_steps, cfg.seed, num_threads);
            f6_sps = f6_steps / std::max(1e-9, f6r.pheno.wall_sec);
            f6_mops = static_cast<double>(f6r.total_vm_ops) / std::max(1e-9, f6r.pheno.wall_sec) / 1e6;
        }

        // Metal CSR F1_RD_GRAPH (when enabled)
        MetalBenchResult mres;
        if (sc.run_metal) {
            mres = run_metal_csr_bench(g.N, g.row_ptr.data(), g.src.data(), g.num_edges(), sc.metal_steps, false);
        }

        auto mem = query_memory();
        double csr_mib = gs.csr_bytes / (1024.0 * 1024.0);
        double rss_mib = mem.current_rss_bytes / (1024.0 * 1024.0);

        std::cout << "  N=" << std::setw(8) << sc.N << " d=" << std::setw(2) << sc.deg
                  << " E=" << std::setw(9) << gs.E
                  << " | build=" << std::fixed << std::setprecision(2) << gs.build_sec << "s"
                  << " CSR=" << std::setprecision(0) << csr_mib << "MiB"
                  << " RSS=" << rss_mib << "MiB"
                  << " | CPU_F1=" << std::setprecision(1) << cpu_sps << " st/s (" << cpu_meps << " Medge/s)";
        if (sc.run_metal && mres.available && mres.error.empty()) {
            std::cout << " | Metal_F1=" << mres.steps_per_sec << " st/s (" << mres.m_edge_ops_per_sec << " Medge/s, "
                      << std::setprecision(2) << (mres.steps_per_sec / std::max(1e-9, cpu_sps)) << "x)";
        } else if (sc.run_metal && !mres.error.empty()) {
            std::cout << " | Metal_ERR=" << mres.error;
        }
        if (sc.run_f6) {
            std::cout << " | CPU_F6=" << std::setprecision(1) << f6_sps << " st/s (" << f6_mops << " Mvmop/s)";
        }
        std::cout << "\n";

        std::ostringstream os;
        os << "    {\"kind\": \"csr_graph\", \"N\": " << sc.N << ", \"deg\": " << sc.deg
           << ", \"E\": " << gs.E << ", \"unit_weights\": " << (sc.unit_weights ? "true" : "false")
           << ", \"build_sec\": " << gs.build_sec
           << ", \"csr_mib\": " << csr_mib
           << ", \"rss_mib\": " << rss_mib
           << ", \"cpu_f1_steps_per_sec\": " << cpu_sps
           << ", \"cpu_f1_medge_per_sec\": " << cpu_meps
           << ", \"metal_f1_steps_per_sec\": " << (mres.available ? mres.steps_per_sec : 0.0)
           << ", \"metal_f1_medge_per_sec\": " << (mres.available ? mres.m_edge_ops_per_sec : 0.0)
           << ", \"cpu_f6_steps_per_sec\": " << f6_sps
           << ", \"cpu_f6_mvmop_per_sec\": " << f6_mops << "}";
        json_rows.push_back(os.str());
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::cout << "\nProfiling complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | Peak RSS: " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n"
            << "  \"total_wall_sec\": " << total_wall << ",\n"
            << "  \"peak_rss_mib\": " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
            << "  \"cpu_threads\": " << num_threads << ",\n"
            << "  \"rows\": [\n";
        for (size_t i = 0; i < json_rows.size(); ++i) {
            ofs << json_rows[i] << (i + 1 < json_rows.size() ? ",\n" : "\n");
        }
        ofs << "  ]\n}\n";
    }
    return 0;
}

int run_large_smoke(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 WP00 Large-Scale Smoke (N=1,048,576, d=16, E=16.78M) ===\n";
    double t_start = now_sec();
    std::vector<std::string> json_rows;

    for (TopologyKind tk : {TopologyKind::T2_SMALL_WORLD, TopologyKind::T4_DEGREE_HET}) {
        GraphConfig cfg;
        cfg.kind = tk;
        cfg.N = 1048576;
        cfg.mean_deg = 16;
        cfg.unit_weights = false;
        cfg.seed = 9000 + static_cast<uint64_t>(tk);
        GraphStats gs;
        auto g = build_graph(cfg, &gs);
        std::cout << "\n--- Large Topology " << topology_name(tk)
                  << " (N=" << gs.N << ", E=" << gs.E
                  << ", build=" << std::fixed << std::setprecision(2) << gs.build_sec << "s"
                  << ", CSR=" << std::setprecision(0) << (gs.csr_bytes / (1024.0 * 1024.0)) << "MiB) ---\n";

        for (LawFamily fam : {LawFamily::F1_RD_GRAPH, LawFamily::F3_OSC_PHASE_AMP,
                              LawFamily::F5_MODULATORY, LawFamily::F8_PRED_RESIDUAL}) {
            auto p = evaluate_law_smoke(g, fam, WarmInitKind::W4_MULTI_INTERACT, 60, 9100 + static_cast<uint64_t>(fam), num_threads);
            std::cout << "  " << std::left << std::setw(20) << law_name(fam)
                      << " " << std::setw(22) << regime_name(p.regime)
                      << " act=" << std::fixed << std::setprecision(3) << p.active_frac
                      << " quiet=" << p.quiet_frac
                      << " cueAB=" << std::setprecision(4) << p.cue_sep_l2
                      << " les=" << p.lesion_delta_l2
                      << " sham=" << p.sham_delta_l2
                      << " (" << std::setprecision(2) << p.wall_sec << "s)\n";
            std::ostringstream os;
            os << "    {\"topology\": \"" << topology_name(tk)
               << "\", \"law\": \"" << law_name(fam)
               << "\", \"N\": " << g.N << ", \"E\": " << g.num_edges()
               << ", \"regime\": \"" << regime_name(p.regime)
               << "\", \"active_frac\": " << p.active_frac
               << ", \"quiet_frac\": " << p.quiet_frac
               << ", \"cue_sep_l2\": " << p.cue_sep_l2
               << ", \"lesion_delta_l2\": " << p.lesion_delta_l2
               << ", \"sham_delta_l2\": " << p.sham_delta_l2
               << ", \"wall_sec\": " << p.wall_sec << "}";
            json_rows.push_back(os.str());
        }

        // F6c_LOCAL_REINF at 1M nodes
        auto f6 = run_f6_smoke(g, F6Arm::F6c_LOCAL_REINF, 40, 9200, num_threads);
        std::cout << "  " << std::left << std::setw(20) << "F6c_LOCAL_REINF"
                  << " " << std::setw(22) << regime_name(f6.pheno.regime)
                  << " act=" << std::fixed << std::setprecision(3) << f6.pheno.active_frac
                  << " uniq=" << f6.unique_programs
                  << " copies=" << f6.copy_events
                  << " vmops=" << (f6.total_vm_ops / 1e6) << "M"
                  << " (" << std::setprecision(2) << f6.pheno.wall_sec << "s)\n";
        std::ostringstream os;
        os << "    {\"topology\": \"" << topology_name(tk)
           << "\", \"law\": \"F6c_LOCAL_REINF\", \"N\": " << g.N << ", \"E\": " << g.num_edges()
           << ", \"regime\": \"" << regime_name(f6.pheno.regime)
           << "\", \"active_frac\": " << f6.pheno.active_frac
           << ", \"unique_programs\": " << f6.unique_programs
           << ", \"copy_events\": " << f6.copy_events
           << ", \"total_vm_ops\": " << f6.total_vm_ops
           << ", \"wall_sec\": " << f6.pheno.wall_sec << "}";
        json_rows.push_back(os.str());
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::cout << "\nLarge 1M smoke complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | Peak RSS: " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n"
            << "  \"total_wall_sec\": " << total_wall << ",\n"
            << "  \"peak_rss_mib\": " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
            << "  \"rows\": [\n";
        for (size_t i = 0; i < json_rows.size(); ++i) {
            ofs << json_rows[i] << (i + 1 < json_rows.size() ? ",\n" : "\n");
        }
        ofs << "  ]\n}\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "tests";
    std::string out_json = "";
    uint32_t num_threads = default_num_threads();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoi(argv[++i]));
    }

    if (mode == "tests") return run_tests(num_threads, out_json);
    if (mode == "smoke") return run_smoke(num_threads, out_json);
    if (mode == "profile") return run_profile(num_threads, out_json);
    if (mode == "large_smoke") return run_large_smoke(num_threads, out_json);

    std::cerr << "Unknown mode: " << mode << " (expected tests|smoke|profile|large_smoke)\n";
    return 2;
}
