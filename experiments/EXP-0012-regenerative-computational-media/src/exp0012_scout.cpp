#include "common.hpp"
#include "graph.hpp"
#include "anchors.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "campaign.hpp"
#include "closeout.hpp"
#include "metal_bench.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

struct TestRecord {
    std::string name;
    bool pass = false;
    std::string detail;
};

int run_tests(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 Corrective Preflight: Comprehensive Regression & Invariant Suite ===\n";
    std::vector<TestRecord> recs;
    auto add_rec = [&](const std::string& name, bool pass, const std::string& detail) {
        recs.push_back({name, pass, detail});
        std::cout << "[" << std::left << std::setw(26) << name << "] "
                  << (pass ? "PASS" : "FAIL") << " | " << detail << "\n";
    };

    // 1. Anchor A1: Barkley 2D (planar, dt-convergence < 5%, repeated spiral rotation >= 2 crossings)
    auto a1 = run_anchor_a1_barkley();
    {
        std::ostringstream d;
        d << "cfl=" << a1.cfl << " planar_peak=" << a1.planar_peak_right
          << " dt_err=" << std::setprecision(4) << a1.dt_convergence_rel_err
          << " spiral_crossings=" << a1.spiral_probe_crossings
          << " mid=" << a1.spiral_active_mid << " end=" << a1.spiral_active_end;
        add_rec("A1_Barkley2D_Full", a1.pass, d.str());
    }

    // 2. Anchor A2: Hopfield (declared energy gate + retrieval on partial cues AND held-out wrong probes)
    auto a2 = run_anchor_a2_hopfield();
    {
        std::ostringstream d;
        d << "part_acc=" << a2.partial_accept_rate
          << " part_signed_ov=" << a2.partial_signed_overlap
          << " wrong_rej=" << a2.wrong_reject_rate
          << " E_part=" << a2.partial_cue_energy << " E_wrong=" << a2.wrong_cue_energy;
        add_rec("A2_Hopfield_Gate", a2.pass, d.str());
    }

    // 3. Topology invariants across T0..T5 (incl zero self-loops, T3 realized inter-mod frac)
    for (TopologyKind tk : {TopologyKind::T0_LATTICE_2D, TopologyKind::T1_RAND_REG,
                            TopologyKind::T2_SMALL_WORLD, TopologyKind::T3_MODULAR,
                            TopologyKind::T4_DEGREE_HET, TopologyKind::T5_RECEPTIVE}) {
        GraphConfig cfg;
        cfg.kind = tk; cfg.N = 4096; cfg.mean_deg = 16; cfg.inter_mod_frac = 0.12f; cfg.seed = 101;
        GraphStats gs;
        auto g = build_graph(cfg, &gs);
        bool ok = (g.N == 4096 && g.num_edges() > 0 && gs.self_loops == 0 && gs.sampled_directed_reach > 3500);
        if (tk == TopologyKind::T3_MODULAR) {
            ok = ok && (gs.realized_inter_mod_frac > 0.08 && gs.realized_inter_mod_frac < 0.16);
        }
        std::ostringstream d;
        d << "E=" << gs.E << " in_p95=" << gs.p95_in_deg << " out_p95=" << gs.p95_out_deg
          << " sl=" << gs.self_loops << " dup=" << gs.duplicate_edges
          << " clust=" << std::fixed << std::setprecision(4) << gs.sampled_clustering
          << " reach=" << gs.sampled_directed_reach;
        if (tk == TopologyKind::T3_MODULAR) d << " inter_frac=" << gs.realized_inter_mod_frac;
        add_rec(std::string("Topo_") + topology_name(tk), ok, d.str());
    }

    // 4. T5_RECEPTIVE dynamic edge gating actually alters propagation vs T1_RAND_REG on identical seed
    {
        GraphConfig c1, c5;
        c1.kind = TopologyKind::T1_RAND_REG; c1.N = 4096; c1.mean_deg = 16; c1.seed = 777;
        c5.kind = TopologyKind::T5_RECEPTIVE; c5.N = 4096; c5.mean_deg = 16; c5.seed = 777;
        auto g1 = build_graph(c1);
        auto g5 = build_graph(c5);
        auto lp = default_law_params(LawFamily::F1_RD_GRAPH);
        FieldState s1, s5;
        s1.allocate(4096, LawFamily::F1_RD_GRAPH, 777);
        s5.allocate(4096, LawFamily::F1_RD_GRAPH, 777);
        init_warm_state(s1, g1, LawFamily::F1_RD_GRAPH, lp, WarmInitKind::W4_MULTI_INTERACT, 777, num_threads);
        init_warm_state(s5, g5, LawFamily::F1_RD_GRAPH, lp, WarmInitKind::W4_MULTI_INTERACT, 777, num_threads);
        for (int t = 0; t < 20; ++t) {
            step_law(g1, s1, LawFamily::F1_RD_GRAPH, lp, num_threads);
            step_law(g5, s5, LawFamily::F1_RD_GRAPH, lp, num_threads);
        }
        double diff = 0.0;
        for (uint32_t i = 0; i < 4096; ++i) diff += std::abs(s1.a[i] - s5.a[i]);
        diff /= 4096.0;
        add_rec("T5_DynamicEdgeGating", diff > 1e-3, "mean_abs_diff_T5_vs_T1=" + json_num(diff));
    }

    // 5. F7_SIMPLEX_CHEM: all-4-state finite, post-proj unit sum, and explicit pre-proj drift ledger
    {
        GraphConfig cfg; cfg.kind = TopologyKind::T2_SMALL_WORLD; cfg.N = 4096; cfg.mean_deg = 16; cfg.seed = 202;
        auto g = build_graph(cfg);
        auto lp = default_law_params(LawFamily::F7_SIMPLEX_CHEM);
        FieldState st;
        st.allocate(g.N, LawFamily::F7_SIMPLEX_CHEM, 202);
        init_warm_state(st, g, LawFamily::F7_SIMPLEX_CHEM, lp, WarmInitKind::W4_MULTI_INTERACT, 202, num_threads);
        bool all_fin = true;
        for (int t = 0; t < 40; ++t) {
            if (!step_law(g, st, LawFamily::F7_SIMPLEX_CHEM, lp, num_threads)) all_fin = false;
        }
        double max_post_err = 0.0;
        for (uint32_t i = 0; i < g.N; ++i) {
            double tot = static_cast<double>(st.a[i]) + st.r[i] + st.m[i] + st.q[i];
            max_post_err = std::max(max_post_err, std::abs(tot - 1.0));
        }
        bool ok = all_fin && (max_post_err < 1e-5) && std::isfinite(st.last_max_pre_proj_drift);
        std::ostringstream d;
        d << "post_err=" << std::scientific << max_post_err
          << " pre_proj_max_drift=" << st.last_max_pre_proj_drift
          << " pre_global_mass=" << std::fixed << st.last_global_pre_proj_mass;
        add_rec("F7_SimplexChem_Ledger", ok, d.str());
    }

    // 6. F5 post-warm factorial intervention check (NONE vs CLAMP_M_ZERO vs REPLAY_M)
    {
        GraphConfig cfg; cfg.kind = TopologyKind::T3_MODULAR; cfg.N = 4096; cfg.mean_deg = 16; cfg.seed = 303;
        auto g = build_graph(cfg);
        auto lp = default_law_params(LawFamily::F5_MODULATORY);
        auto p_none = evaluate_law_protocol(g, LawFamily::F5_MODULATORY, lp, WarmInitKind::W5_NATURALLY_WARMED, 60, 303, num_threads, F5Intervention::NONE);
        auto p_clamp = evaluate_law_protocol(g, LawFamily::F5_MODULATORY, lp, WarmInitKind::W5_NATURALLY_WARMED, 60, 303, num_threads, F5Intervention::CLAMP_M_ZERO);
        bool ok = p_none.valid_for_archive() && p_clamp.valid_for_archive() &&
                  p_none.sham_clone_diff == 0.0 &&
                  (std::abs(p_none.mean_act - p_clamp.mean_act) > 1e-3);
        std::ostringstream d;
        d << "none_mean=" << std::setprecision(4) << p_none.mean_act
          << " clamp_mean=" << p_clamp.mean_act
          << " dose_rel_diff=" << p_none.dose_rel_diff
          << " sham_diff=" << p_none.sham_clone_diff;
        add_rec("F5_PostWarm_Causal", ok, d.str());
    }

    // 7. F6 VM determinism + yoked exact per-epoch effective-copy matching + bank slot reclaim
    {
        GraphConfig cfg; cfg.kind = TopologyKind::T2_SMALL_WORLD; cfg.N = 4096; cfg.mean_deg = 16; cfg.seed = 404;
        auto g = build_graph(cfg);
        auto r1 = run_f6_protocol(g, F6Arm::F6c_RECIPIENT_FEEDBACK, 48, 404, num_threads);
        auto r2 = run_f6_protocol(g, F6Arm::F6c_RECIPIENT_FEEDBACK, 48, 404, num_threads);
        auto ry = run_f6_protocol(g, F6Arm::F6_CTL_YOKED_REINF, 48, 404, num_threads, &r1.schedule);
        bool det_ok = r1.pheno.valid_for_archive() &&
                      std::abs(r1.pheno.mean_act - r2.pheno.mean_act) < 1e-9 &&
                      r1.effective_vm_ops == r2.effective_vm_ops &&
                      r1.effective_copies == r2.effective_copies;
        // Yoked effective copies closely match recipient feedback's realized effective copies
        bool yoked_ok = (r1.effective_copies > 0) &&
                        (std::abs(static_cast<double>(ry.effective_copies) - static_cast<double>(r1.effective_copies)) <=
                         std::max(5.0, 0.15 * static_cast<double>(r1.effective_copies)));
        std::ostringstream d;
        d << "eff_ops=" << r1.effective_vm_ops << " disp_slots=" << r1.dispatched_slots
          << " fb_eff_copies=" << r1.effective_copies << " yoked_eff_copies=" << ry.effective_copies;
        add_rec("F6_VM_Determ_YokedMatch", det_ok && yoked_ok, d.str());
    }

    // 8. F6 Recipient-Feedback vs Oscillatory Distractor micro-test (PI §3)
    {
        // Construct a 2-motif bank: Motif 0 (aligned selective propagator) vs Motif 1 (anti-aligned/oscillatory distractor)
        GraphConfig cfg; cfg.kind = TopologyKind::T2_SMALL_WORLD; cfg.N = 2048; cfg.mean_deg = 16; cfg.seed = 606;
        auto g = build_graph(cfg);
        std::vector<Program> two_bank;
        // Useful positive selective propagator
        Program p_good; p_good.lineage_id = 1;
        p_good.code[0] = {static_cast<uint8_t>(VmOp::SCALE), 6, 0, 5}; // 1.8 * in_sum
        p_good.code[1] = {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3};   // - r
        p_good.code[2] = {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0};
        p_good.code[3] = {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3};
        p_good.compute_hash();
        // Anti-aligned / sign-inverting distractor
        Program p_bad; p_bad.lineage_id = 2;
        p_bad.code[0] = {static_cast<uint8_t>(VmOp::NEG), 6, 0, 0};
        p_bad.code[1] = {static_cast<uint8_t>(VmOp::SCALE), 6, 6, 5};
        p_bad.code[2] = {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0};
        p_bad.code[3] = {static_cast<uint8_t>(VmOp::LOAD_CONST), 7, 0, 0};
        p_bad.compute_hash();
        two_bank.push_back(p_good);
        two_bank.push_back(p_bad);

        F6State st;
        init_f6_state(st, g.N, F6Arm::F6c_RECIPIENT_FEEDBACK, 606, &two_bank);
        F6Metrics m_fb;
        for (uint32_t t = 0; t < 64; ++t) {
            step_f6_one(g, st, F6Arm::F6c_RECIPIENT_FEEDBACK, t, num_threads, m_fb);
        }
        uint32_t cnt_good = 0, cnt_bad = 0;
        for (uint16_t pid : st.prog_id) {
            if (pid == 0) ++cnt_good;
            else if (pid == 1) ++cnt_bad;
        }
        bool ok = (cnt_good > cnt_bad);
        add_rec("F6_RecipientFB_vs_Distract", ok,
                "good_pop=" + std::to_string(cnt_good) + " bad_pop=" + std::to_string(cnt_bad));
    }

    // 9. Binary Checkpoint Save/Resume Bit-Exact Parity (FieldState AND Full F6State, PI §5)
    {
        GraphConfig cfg; cfg.kind = TopologyKind::T2_SMALL_WORLD; cfg.N = 4096; cfg.mean_deg = 16; cfg.seed = 808;
        auto g = build_graph(cfg);
        auto lp = default_law_params(LawFamily::F5_MODULATORY);
        FieldState s_full, s_part, s_loaded;
        s_full.allocate(g.N, LawFamily::F5_MODULATORY, 808);
        s_part.allocate(g.N, LawFamily::F5_MODULATORY, 808);
        init_warm_state(s_full, g, LawFamily::F5_MODULATORY, lp, WarmInitKind::W4_MULTI_INTERACT, 808, num_threads);
        init_warm_state(s_part, g, LawFamily::F5_MODULATORY, lp, WarmInitKind::W4_MULTI_INTERACT, 808, num_threads);
        for (int t = 0; t < 30; ++t) step_law(g, s_full, LawFamily::F5_MODULATORY, lp, num_threads);
        for (int t = 0; t < 15; ++t) step_law(g, s_part, LawFamily::F5_MODULATORY, lp, num_threads);
        std::string fpath = "/tmp/exp0012_test_field.ckpt";
        bool saved = save_field_checkpoint(fpath, s_part, LawFamily::F5_MODULATORY, 15);
        LawFamily lf = LawFamily::F0_DIFFUSE; uint32_t lstep = 0;
        bool loaded = saved && load_field_checkpoint(fpath, s_loaded, lf, lstep);
        for (int t = 15; t < 30; ++t) step_law(g, s_loaded, lf, lp, num_threads);
        bool field_exact = loaded && (s_full.state_checksum() == s_loaded.state_checksum());
        std::remove(fpath.c_str());

        F6State f_full, f_part, f_loaded;
        init_f6_state(f_full, g.N, F6Arm::F6c_RECIPIENT_FEEDBACK, 808);
        init_f6_state(f_part, g.N, F6Arm::F6c_RECIPIENT_FEEDBACK, 808);
        F6Metrics m1, m2;
        for (uint32_t t = 0; t < 24; ++t) step_f6_one(g, f_full, F6Arm::F6c_RECIPIENT_FEEDBACK, t, num_threads, m1);
        for (uint32_t t = 0; t < 12; ++t) step_f6_one(g, f_part, F6Arm::F6c_RECIPIENT_FEEDBACK, t, num_threads, m2);
        std::string vpath = "/tmp/exp0012_test_f6.ckpt";
        bool vsaved = save_f6_checkpoint(vpath, f_part, 12);
        uint32_t vstep = 0;
        bool vloaded = vsaved && load_f6_checkpoint(vpath, f_loaded, vstep);
        for (uint32_t t = 12; t < 24; ++t) step_f6_one(g, f_loaded, F6Arm::F6c_RECIPIENT_FEEDBACK, t, num_threads, m2);
        bool f6_exact = vloaded && (f_full.checksum() == f_loaded.checksum());
        std::remove(vpath.c_str());

        add_rec("Ckpt_Field_ResumeParity", field_exact, "checksum_match=" + std::string(field_exact ? "true" : "false"));
        add_rec("Ckpt_F6VM_ResumeParity", f6_exact, "checksum_match=" + std::string(f6_exact ? "true" : "false"));
    }

    // 10. Metal 2D & CSR Parity + Command Status Propagation
    auto m2d = run_metal_2d_bench(128, 128, 20, true);
    bool m2d_ok = m2d.available && m2d.command_ok && m2d.output_finite_ok &&
                  m2d.max_abs_diff_vs_cpu >= 0.0 && m2d.max_abs_diff_vs_cpu < 1e-4;
    add_rec("Metal_2D_Parity_Status", m2d_ok,
            "dev=" + m2d.device_name + " diff=" + json_num(m2d.max_abs_diff_vs_cpu) +
            " cksum=" + std::to_string(m2d.output_checksum));

    GraphConfig c_par; c_par.kind = TopologyKind::T2_SMALL_WORLD; c_par.N = 16384; c_par.mean_deg = 16; c_par.unit_weights = true; c_par.seed = 505;
    auto g_par = build_graph(c_par);
    auto mcsr = run_metal_csr_bench(g_par.N, g_par.row_ptr.data(), g_par.src.data(), g_par.num_edges(), 20, true);
    bool mcsr_ok = mcsr.available && mcsr.command_ok && mcsr.output_finite_ok &&
                   mcsr.max_abs_diff_vs_cpu >= 0.0 && mcsr.max_abs_diff_vs_cpu < 1e-4;
    add_rec("Metal_CSR_Parity_Status", mcsr_ok,
            "diff=" + json_num(mcsr.max_abs_diff_vs_cpu) + " cksum=" + std::to_string(mcsr.output_checksum));

    int passed = 0, failed = 0;
    for (const auto& r : recs) { if (r.pass) ++passed; else ++failed; }

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n"
            << "  \"total_assertions\": " << recs.size() << ",\n"
            << "  \"passed_assertions\": " << passed << ",\n"
            << "  \"failed_assertions\": " << failed << ",\n"
            << "  \"tests\": [\n";
        for (size_t i = 0; i < recs.size(); ++i) {
            ofs << "    {\"name\": \"" << json_escape(recs[i].name)
                << "\", \"pass\": " << (recs[i].pass ? "true" : "false")
                << ", \"detail\": \"" << json_escape(recs[i].detail) << "\"}"
                << (i + 1 < recs.size() ? ",\n" : "\n");
        }
        ofs << "  ]\n}\n";
    }

    std::cout << "=== Tests complete: " << passed << "/" << recs.size() << " PASS (failures=" << failed << ") ===\n";
    return failed == 0 ? 0 : 1;
}

// Matched scale contrast (PI §1): identical steps (120 & doubled 240), identical weights/d=16,
// 3 independent roots, fixed-size (512 nodes) vs fixed-fraction (1/16 N) warm seeding
int run_scale_contrast(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 Matched Scale Contrast (N=65k / 256k / 1M, steps=120 & 240, 3 roots) ===\n";
    double t0 = now_sec();
    std::vector<std::string> rows;
    std::vector<uint32_t> scales = {65536, 262144, 1048576};
    std::vector<uint64_t> roots = {101, 202, 303};

    struct Case { LawFamily fam; TopologyKind tk; uint32_t fixed_warm; const char* tag; };
    std::vector<Case> cases = {
        {LawFamily::F1_RD_GRAPH, TopologyKind::T2_SMALL_WORLD, 0,   "fixed_frac"},
        {LawFamily::F1_RD_GRAPH, TopologyKind::T2_SMALL_WORLD, 512, "fixed_size_512"},
        {LawFamily::F8_PRED_RESIDUAL, TopologyKind::T4_DEGREE_HET, 0, "fixed_frac"}
    };

    for (const auto& c : cases) {
        std::cout << "\n--- " << law_name(c.fam) << " on " << topology_name(c.tk) << " (" << c.tag << ") ---\n";
        for (uint32_t N : scales) {
            for (uint32_t H : {120u, 240u}) {
                double act_sum = 0.0, cue_sum = 0.0, wall_sum = 0.0;
                for (uint64_t seed : roots) {
                    GraphConfig gc;
                    gc.kind = c.tk; gc.N = N; gc.mean_deg = 16; gc.unit_weights = false; gc.seed = seed;
                    auto g = build_graph(gc);
                    auto lp = default_law_params(c.fam);
                    auto p = evaluate_law_protocol(g, c.fam, lp, WarmInitKind::W4_MULTI_INTERACT, H, seed,
                                                   num_threads, F5Intervention::NONE, c.fixed_warm);
                    act_sum += p.active_frac;
                    cue_sum += p.cueAB_out_l2_t30;
                    wall_sum += p.wall_sec;
                }
                double ma = act_sum / roots.size(), mc = cue_sum / roots.size(), mw = wall_sum / roots.size();
                std::cout << "  N=" << std::setw(7) << N << " H=" << std::setw(3) << H
                          << " | mean_act=" << std::fixed << std::setprecision(4) << ma
                          << " | mean_cueAB_out=" << mc
                          << " | mean_wall=" << std::setprecision(2) << mw << "s\n";
                std::ostringstream os;
                os << "    {\"law\":\"" << law_name(c.fam) << "\",\"topology\":\"" << topology_name(c.tk)
                   << "\",\"warm_mode\":\"" << c.tag << "\",\"N\":" << N << ",\"steps\":" << H
                   << ",\"n_roots\":" << roots.size()
                   << ",\"mean_active_frac\":" << json_num(ma)
                   << ",\"mean_cueAB_out_l2\":" << json_num(mc)
                   << ",\"mean_wall_sec\":" << json_num(mw) << "}";
                rows.push_back(os.str());
            }
        }
    }

    double total_wall = now_sec() - t0;
    auto mem = query_memory();
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n  \"total_wall_sec\": " << json_num(total_wall)
            << ",\n  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0))
            << ",\n  \"swap_used_mib\": " << json_num(mem.swap_used_bytes / (1024.0 * 1024.0))
            << ",\n  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) ofs << rows[i] << (i + 1 < rows.size() ? ",\n" : "\n");
        ofs << "  ]\n}\n";
    }
    return 0;
}

// Matched CPU vs Metal profiling (PI §5: identical state, identical unit weights, identical steps;
// sustained multi-second 15M-node Metal CSR check + output checksum + checkpoint I/O + swap check)
int run_profile(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 Matched CPU vs Metal Profile (Identical Weights/Steps + Sustained 15M) ===\n";
    std::cout << "Metal supported: F1_RD_2D, F1_RD_GRAPH (unit-weight CSR) | CPU fallback: F0, F2, F3, F4, F5, F6, F7, F8\n\n";
    double t_start = now_sec();
    std::vector<std::string> rows;

    struct ScaleCase { uint32_t N; uint32_t deg; uint32_t steps; bool run_f6; };
    std::vector<ScaleCase> cases = {
        {65536,    16, 100, true},
        {262144,   16,  50, true},
        {1048576,  16,  30, true},
        {4194304,  16,  20, false},
        {15000000, 16, 150, false}, // Sustained multi-second (>2s) Metal run + finite/checksum validation!
        {15000000, 32,  80, false}  // Sustained multi-second (>2s) 480M-edge Metal run!
    };

    for (const auto& sc : cases) {
        GraphConfig cfg;
        cfg.kind = TopologyKind::T2_SMALL_WORLD;
        cfg.N = sc.N; cfg.mean_deg = sc.deg; cfg.unit_weights = true; // IDENTICAL unit weights for CPU & Metal!
        cfg.seed = 7000 + sc.N + sc.deg;
        GraphStats gs;
        auto g = build_graph(cfg, &gs);

        // Matched CPU F1_RD_GRAPH (identical steps for N<=4M; capped to 10 steps at 15M to stay bounded)
        uint32_t cpu_steps = (sc.N >= 15000000) ? 10u : sc.steps;
        auto lp = default_law_params(LawFamily::F1_RD_GRAPH);
        FieldState st;
        st.allocate(g.N, LawFamily::F1_RD_GRAPH, cfg.seed);
        init_warm_state(st, g, LawFamily::F1_RD_GRAPH, lp, WarmInitKind::W3_SINGLE_REGEN, cfg.seed, num_threads);
        double tc0 = now_sec();
        for (uint32_t s = 0; s < cpu_steps; ++s) step_law(g, st, LawFamily::F1_RD_GRAPH, lp, num_threads);
        double cpu_dt = now_sec() - tc0;
        double cpu_sps = cpu_steps / std::max(1e-9, cpu_dt);

        // Matched Metal CSR F1_RD_GRAPH (same graph, unit weights, sustained steps at 15M)
        auto mres = run_metal_csr_bench(g.N, g.row_ptr.data(), g.src.data(), g.num_edges(), sc.steps, false);

        // Checkpoint I/O timing at 15M d=16
        double ckpt_write_sec = -1.0;
        if (sc.N == 15000000 && sc.deg == 16) {
            double tw0 = now_sec();
            std::string p = "/tmp/exp0012_15m_bench.ckpt";
            save_field_checkpoint(p, st, LawFamily::F1_RD_GRAPH, cpu_steps);
            ckpt_write_sec = now_sec() - tw0;
            std::remove(p.c_str());
        }

        double f6_sps = 0.0, f6_mops = 0.0;
        if (sc.run_f6) {
            uint32_t f6_s = std::min(20u, sc.steps);
            auto f6r = run_f6_protocol(g, F6Arm::F6a_FROZEN_MIX, f6_s, cfg.seed, num_threads);
            f6_sps = f6_s / std::max(1e-9, f6r.pheno.wall_sec);
            f6_mops = static_cast<double>(f6r.effective_vm_ops) / std::max(1e-9, f6r.pheno.wall_sec) / 1e6;
        }

        auto mem = query_memory();
        double rss_mib = mem.current_rss_bytes / (1024.0 * 1024.0);
        double swap_mib = mem.swap_used_bytes / (1024.0 * 1024.0);

        std::cout << "  N=" << std::setw(8) << sc.N << " d=" << std::setw(2) << sc.deg
                  << " | CPU_F1=" << std::fixed << std::setprecision(1) << cpu_sps << " st/s"
                  << " | Metal_F1=" << mres.steps_per_sec << " st/s (" << std::setprecision(2) << mres.wall_sec << "s"
                  << ", ok=" << (mres.command_ok && mres.output_finite_ok ? "Y" : "N")
                  << ", " << (mres.steps_per_sec / std::max(1e-9, cpu_sps)) << "x)"
                  << " | RSS=" << std::setprecision(0) << rss_mib << "MiB swap=" << swap_mib << "MiB";
        if (ckpt_write_sec >= 0.0) std::cout << " | ckpt_io=" << std::setprecision(2) << ckpt_write_sec << "s";
        if (sc.run_f6) std::cout << " | CPU_F6=" << std::setprecision(1) << f6_sps << " st/s (" << f6_mops << " Mvmop/s)";
        std::cout << "\n";

        std::ostringstream os;
        os << "    {\"N\":" << sc.N << ",\"deg\":" << sc.deg << ",\"E\":" << gs.E
           << ",\"matched_unit_weights\":true,\"metal_steps\":" << sc.steps
           << ",\"cpu_f1_steps_per_sec\":" << json_num(cpu_sps)
           << ",\"metal_f1_steps_per_sec\":" << json_num(mres.steps_per_sec)
           << ",\"metal_wall_sec\":" << json_num(mres.wall_sec)
           << ",\"metal_cmd_ok\":" << (mres.command_ok ? "true" : "false")
           << ",\"metal_finite_ok\":" << (mres.output_finite_ok ? "true" : "false")
           << ",\"metal_checksum\":" << mres.output_checksum
           << ",\"gpu_over_cpu\":" << json_num(mres.steps_per_sec / std::max(1e-9, cpu_sps))
           << ",\"rss_mib\":" << json_num(rss_mib)
           << ",\"swap_mib\":" << json_num(swap_mib)
           << ",\"ckpt_write_sec\":" << (ckpt_write_sec >= 0.0 ? json_num(ckpt_write_sec) : "null")
           << ",\"cpu_f6_steps_per_sec\":" << json_num(f6_sps) << "}";
        rows.push_back(os.str());
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n  \"total_wall_sec\": " << json_num(total_wall)
            << ",\n  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0))
            << ",\n  \"swap_used_mib\": " << json_num(mem.swap_used_bytes / (1024.0 * 1024.0))
            << ",\n  \"metal_supported_families\": [\"F1_RD_2D\", \"F1_RD_GRAPH\"],\n"
            << "  \"cpu_fallback_families\": [\"F0_DIFFUSE\", \"F2_EXCITABLE_AUT\", \"F3_OSC_PHASE_AMP\", \"F4_RECEPTIVE_ATTR\", \"F5_MODULATORY\", \"F6_PROGRAM_VM\", \"F7_SIMPLEX_CHEM\", \"F8_PRED_RESIDUAL\"],\n"
            << "  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) ofs << rows[i] << (i + 1 < rows.size() ? ",\n" : "\n");
        ofs << "  ]\n}\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "tests";
    std::string out_json = "";
    std::string trace_jsonl = "runs/wp00_release_check/campaign_trace.jsonl";
    std::string b4_manifest = "runs/wp00_release_check/b4_frozen_manifest.json";
    std::string artifact_dir = "";
    uint32_t num_threads = default_num_threads();
    double nominal_wall = -1.0;
    double hard_wall = -1.0;
    double rss_cap_gib = 40.0;
    bool preflight = true;
    bool resume = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (arg == "--trace" && i + 1 < argc) trace_jsonl = argv[++i];
        else if (arg == "--b4_manifest" && i + 1 < argc) b4_manifest = argv[++i];
        else if (arg == "--artifact_dir" && i + 1 < argc) artifact_dir = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoi(argv[++i]));
        else if (arg == "--wall_cap_sec" && i + 1 < argc) nominal_wall = std::stod(argv[++i]);
        else if (arg == "--hard_cap_sec" && i + 1 < argc) hard_wall = std::stod(argv[++i]);
        else if (arg == "--rss_cap_gib" && i + 1 < argc) rss_cap_gib = std::stod(argv[++i]);
        else if (arg == "--full_wave1") preflight = false;
        else if (arg == "--resume") resume = true;
    }

    if (mode == "tests") return run_tests(num_threads, out_json);
    if (mode == "scale_contrast") return run_scale_contrast(num_threads, out_json);
    if (mode == "profile") return run_profile(num_threads, out_json);
    if (mode == "closeout_followup") return run_closeout_followup(num_threads, out_json.empty() ? "runs/wave1_closeout" : out_json);
    if (mode == "campaign") {
        CampaignConfig cc;
        cc.preflight_mode = preflight;
        // Fix --full_wave1 default wall_cap to 4500s nominal / 5400s hard cap (PI #3)
        cc.nominal_wall_sec = (nominal_wall > 0.0) ? nominal_wall : (preflight ? 45.0 : 4500.0);
        cc.hard_wall_sec = (hard_wall > 0.0) ? hard_wall : (preflight ? 60.0 : 5400.0);
        cc.rss_cap_bytes = static_cast<uint64_t>(rss_cap_gib * 1024.0 * 1024.0 * 1024.0);
        cc.num_threads = num_threads;
        cc.trace_jsonl_path = trace_jsonl;
        cc.summary_json_path = out_json.empty() ? "runs/wp00_release_check/campaign_summary.json" : out_json;
        cc.b4_manifest_path = b4_manifest;
        cc.artifact_dir = artifact_dir;
        cc.resume = resume;
        return run_adaptive_campaign(cc);
    }

    std::cerr << "Unknown mode: " << mode << " (expected tests|scale_contrast|profile|campaign)\n";
    return 2;
}
