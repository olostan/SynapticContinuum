#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "wp02_org.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <array>
#include <vector>

using namespace exp0012;

namespace {

// Discovery-normalized frozen 3-class decoder (PI #2):
// Computes feature mean/std STRICTLY on discovery roots, normalizes, fits:
//   (1) Frozen normalized nearest-centroid on 21-dim regional features
//   (2) Frozen normalized nearest-centroid on 4-dim aggregate features
//   (3) Frozen L2-regularized linear (ridge-like) classifier on 4-dim aggregate features
struct DecoderReport {
    double reg_acc = 0.0;
    double agg_cent_acc = 0.0;
    double agg_lin_acc = 0.0;
    int confusion[3][3] = {};
    int n_eval_trials = 0;
};

DecoderReport eval_frozen_decoders(const std::vector<Wp02EvalResult>& disc_roots,
                                   const std::vector<Wp02EvalResult>& hold_roots,
                                   int horizon_idx = 0) {
    DecoderReport rep;
    std::array<double, 21> r_mu{}, r_sd{}, r_cent[3]{};
    std::array<double, 4> a_mu{}, a_sd{}, a_cent[3]{};

    int n_disc = 0;
    for (const auto& r : disc_roots) {
        if (!r.finite_ok || !r.all_dose_balanced) continue;
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 21; ++k) r_mu[k] += r.f_h[horizon_idx][c].reg[k];
            for (size_t k = 0; k < 4; ++k)  a_mu[k] += r.f_h[horizon_idx][c].agg[k];
            ++n_disc;
        }
    }
    if (n_disc == 0) return rep;
    for (size_t k = 0; k < 21; ++k) r_mu[k] /= n_disc;
    for (size_t k = 0; k < 4; ++k)  a_mu[k] /= n_disc;

    for (const auto& r : disc_roots) {
        if (!r.finite_ok || !r.all_dose_balanced) continue;
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 21; ++k) { double d = r.f_h[horizon_idx][c].reg[k] - r_mu[k]; r_sd[k] += d * d; }
            for (size_t k = 0; k < 4; ++k)  { double d = r.f_h[horizon_idx][c].agg[k] - a_mu[k]; a_sd[k] += d * d; }
        }
    }
    for (size_t k = 0; k < 21; ++k) r_sd[k] = std::sqrt(r_sd[k] / n_disc + 1e-6);
    for (size_t k = 0; k < 4; ++k)  a_sd[k] = std::sqrt(a_sd[k] / n_disc + 1e-6);

    int cls_cnt = 0;
    for (const auto& r : disc_roots) {
        if (!r.finite_ok || !r.all_dose_balanced) continue;
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 21; ++k) r_cent[c][k] += (r.f_h[horizon_idx][c].reg[k] - r_mu[k]) / r_sd[k];
            for (size_t k = 0; k < 4; ++k)  a_cent[c][k] += (r.f_h[horizon_idx][c].agg[k] - a_mu[k]) / a_sd[k];
        }
        ++cls_cnt;
    }
    for (int c = 0; c < 3; ++c) {
        for (size_t k = 0; k < 21; ++k) r_cent[c][k] /= cls_cnt;
        for (size_t k = 0; k < 4; ++k)  a_cent[c][k] /= cls_cnt;
    }

    // Fit simple L2-regularized linear softmax/MSE weights on normalized 4-dim agg features (gradient descent on discovery only)
    double W[3][5] = {}; // 4 features + bias
    for (int ep = 0; ep < 120; ++ep) {
        double gW[3][5] = {};
        for (const auto& r : disc_roots) {
            if (!r.finite_ok || !r.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                double x[5] = {
                    (r.f_h[horizon_idx][c].agg[0] - a_mu[0]) / a_sd[0],
                    (r.f_h[horizon_idx][c].agg[1] - a_mu[1]) / a_sd[1],
                    (r.f_h[horizon_idx][c].agg[2] - a_mu[2]) / a_sd[2],
                    (r.f_h[horizon_idx][c].agg[3] - a_mu[3]) / a_sd[3],
                    1.0
                };
                for (int k = 0; k < 3; ++k) {
                    double pred = 0.0;
                    for (int j = 0; j < 5; ++j) pred += W[k][j] * x[j];
                    double err = pred - (k == c ? 1.0 : 0.0);
                    for (int j = 0; j < 5; ++j) gW[k][j] += err * x[j];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 5; ++j)
                W[k][j] -= 0.05 * (gW[k][j] / n_disc + 0.05 * W[k][j]);
    }

    int reg_ok = 0, agg_c_ok = 0, agg_l_ok = 0;
    for (const auto& r : hold_roots) {
        if (!r.finite_ok || !r.all_dose_balanced) continue;
        for (int c = 0; c < 3; ++c) {
            std::array<double, 21> xr{};
            std::array<double, 4> xa{};
            for (size_t k = 0; k < 21; ++k) xr[k] = (r.f_h[horizon_idx][c].reg[k] - r_mu[k]) / r_sd[k];
            for (size_t k = 0; k < 4; ++k)  xa[k] = (r.f_h[horizon_idx][c].agg[k] - a_mu[k]) / a_sd[k];

            int pr = 0, pac = 0, pal = 0;
            double br = 1e9, bac = 1e9, bal_sc = -1e9;
            for (int k = 0; k < 3; ++k) {
                double dr = feat_dist(xr, r_cent[k]);
                double da = feat_dist(xa, a_cent[k]);
                double lin = W[k][4] + W[k][0]*xa[0] + W[k][1]*xa[1] + W[k][2]*xa[2] + W[k][3]*xa[3];
                if (dr < br) { br = dr; pr = k; }
                if (da < bac) { bac = da; pac = k; }
                if (lin > bal_sc) { bal_sc = lin; pal = k; }
            }
            rep.confusion[c][pr]++;
            if (pr == c) ++reg_ok;
            if (pac == c) ++agg_c_ok;
            if (pal == c) ++agg_l_ok;
            ++rep.n_eval_trials;
        }
    }
    if (rep.n_eval_trials > 0) {
        rep.reg_acc = static_cast<double>(reg_ok) / rep.n_eval_trials;
        rep.agg_cent_acc = static_cast<double>(agg_c_ok) / rep.n_eval_trials;
        rep.agg_lin_acc = static_cast<double>(agg_l_ok) / rep.n_eval_trials;
    }
    return rep;
}

// ============================================================================
// Genuine Robust F6 Evaluation (PI #4):
// - Common init/ports across candidates (no lucky seed drift!)
// - All 3 classes + ALL 3 class jitters + 2 distinct nuisances (NUIS_ALT_PORT & NUIS_TEMP_POL) + NO_CUE
// - Explicit finite + all-branch dose balance + occupancy gate + long-horizon (t+24 & t+60)
// ============================================================================
struct F6RobustEval {
    bool finite_ok = true;
    bool all_dose_balanced = false;
    double act = 0.0;
    double btw_24 = 0.0, max_jit_24 = 0.0, max_nuis_24 = 0.0, margin_24 = -1.0;
    double btw_60 = 0.0, margin_60 = -1.0;
    double gmean_diff_24 = 0.0;
    uint64_t vm_ops = 0;
    double wall_sec = 0.0;
};

F6RobustEval eval_f6_robust(const CSRGraph& g, const std::vector<Program>& bank,
                            uint32_t warm_steps, uint64_t fixed_init_seed, uint32_t num_threads,
                            bool eval_h60 = false, Watchdog* wd = nullptr) {
    double t0 = now_sec();
    F6RobustEval out;
    F6State base;
    init_f6_state(base, g.N, F6Arm::F6a_FROZEN_MIX, fixed_init_seed, &bank);
    F6Metrics dm;
    for (uint32_t t = 0; t < warm_steps; ++t) {
        if (!step_f6_one(g, base, F6Arm::F6a_FROZEN_MIX, t, num_threads, dm, nullptr, true)) {
            out.finite_ok = false; return out;
        }
    }
    uint32_t ac = 0;
    for (float v : base.a) if (std::abs(v) > 0.10f) ++ac;
    out.act = static_cast<double>(ac) / g.N;

    PortMasks pm = build_port_masks(g.N, fixed_init_seed ^ 0xCAFEULL);
    uint32_t end_t = eval_h60 ? 68u : 32u;
    std::vector<float> s24[9], s60[9];
    double doses[8] = {};

    for (int br = 0; br < 9; ++br) {
        F6State cur = base;
        double dtot = 0.0;
        for (uint32_t t = 0; t <= end_t; ++t) {
            if (wd && (t % 20 == 0) && !wd->check()) { out.finite_ok = false; return out; }
            bool fire = (br == 0 && (t == 7 || t == 8)) || (br == 1 && (t == 4 || t == 8)) ||
                        (br == 2 && (t == 0 || t == 8)) || (br == 3 && (t == 6 || t == 8)) ||
                        (br == 4 && (t == 5 || t == 8)) || (br == 5 && (t == 1 || t == 8)) ||
                        (br == 6 && (t == 4 || t == 8)) || (br == 7 && (t == 4 || t == 8));
            if (fire) {
                for (size_t k = 0; k < pm.port_in.size(); ++k) {
                    uint32_t idx = pm.port_in[k];
                    float sgn = 1.0f;
                    if (br == 6 && (k % 2 == 1)) sgn = -1.0f;
                    else if (br == 7 && t == 8) sgn = -1.0f;
                    float b = cur.a[idx];
                    cur.a[idx] = std::clamp(cur.a[idx] + sgn * 0.28f, -1.0f, 1.0f);
                    dtot += std::abs(cur.a[idx] - b);
                }
            }
            if (t == 32) {
                s24[br].resize(pm.port_out.size());
                for (size_t k = 0; k < pm.port_out.size(); ++k) s24[br][k] = cur.a[pm.port_out[k]];
            }
            if (eval_h60 && t == 68) {
                s60[br].resize(pm.port_out.size());
                for (size_t k = 0; k < pm.port_out.size(); ++k) s60[br][k] = cur.a[pm.port_out[k]];
            }
            if (t < end_t) {
                if (!step_f6_one(g, cur, F6Arm::F6a_FROZEN_MIX, t, num_threads, dm, nullptr, true)) {
                    out.finite_ok = false; return out;
                }
            }
        }
        if (br < 8) doses[br] = dtot;
    }

    auto rms = [](const std::vector<float>& x, const std::vector<float>& y) {
        double s = 0; for (size_t i = 0; i < x.size(); ++i) { double d = x[i] - y[i]; s += d * d; }
        return x.empty() ? 0.0 : std::sqrt(s / x.size());
    };
    auto mean_v = [](const std::vector<float>& x) {
        double s = 0; for (float v : x) s += v; return x.empty() ? 0.0 : s / x.size();
    };

    double dmin = doses[0], dmax = doses[0];
    for (int b = 1; b < 8; ++b) { dmin = std::min(dmin, doses[b]); dmax = std::max(dmax, doses[b]); }
    out.all_dose_balanced = ((dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin)) <= kDoseRelTolerance) && (dmin > 1e-4);

    out.btw_24 = std::min({rms(s24[0], s24[1]), rms(s24[0], s24[2]), rms(s24[1], s24[2])});
    out.max_jit_24 = std::max({rms(s24[0], s24[3]), rms(s24[1], s24[4]), rms(s24[2], s24[5])});
    out.max_nuis_24 = std::max(rms(s24[6], s24[8]), rms(s24[7], s24[8]));
    out.margin_24 = out.btw_24 - std::max(out.max_jit_24, out.max_nuis_24);
    out.gmean_diff_24 = std::max({std::abs(mean_v(s24[0]) - mean_v(s24[1])),
                                  std::abs(mean_v(s24[0]) - mean_v(s24[2])),
                                  std::abs(mean_v(s24[1]) - mean_v(s24[2]))});
    if (eval_h60) {
        out.btw_60 = std::min({rms(s60[0], s60[1]), rms(s60[0], s60[2]), rms(s60[1], s60[2])});
        double j60 = std::max({rms(s60[0], s60[3]), rms(s60[1], s60[4]), rms(s60[2], s60[5])});
        double n60 = std::max(rms(s60[6], s60[8]), rms(s60[7], s60[8]));
        out.margin_60 = out.btw_60 - std::max(j60, n60);
    }
    out.vm_ops = dm.effective_vm_ops;
    out.wall_sec = now_sec() - t0;
    return out;
}

// ============================================================================
// WP02 Regression & Release-Gate Test Suite (PI #5)
// ============================================================================
int run_wp02_tests(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 WP02 Release-Gate Regression Suite ===\n";
    int pass_cnt = 0, fail_cnt = 0;
    std::vector<std::string> jrows;
    auto check = [&](const std::string& name, bool ok, const std::string& detail) {
        if (ok) ++pass_cnt; else ++fail_cnt;
        std::cout << "[" << std::left << std::setw(28) << name << "] " << (ok ? "PASS" : "FAIL") << " | " << detail << "\n";
        jrows.push_back("    {\"name\":\"" + name + "\",\"pass\":" + (ok ? "true" : "false") + ",\"detail\":\"" + json_escape(detail) + "\"}");
    };

    // 1. Persisted Wave 1 F6 bytecode loader + exact hash
    std::vector<Program> w1_bank; uint64_t w1_hash = 0;
    bool b_ok = load_f6_bank_json("runs/wave1_closeout/f6_frozen_bank.json", w1_bank, w1_hash);
    check("F6_BankLoader_ExactHash", b_ok && w1_hash == 4840355618860697114ULL,
          "progs=" + std::to_string(w1_bank.size()) + " hash=" + std::to_string(w1_hash));

    // 2. C1 common-time all-9-branch dose balance + 2x2 factorial history & sham == 0
    Wp02Params lp;
    auto r_intact = run_wp02_eval(8192, 8, 16, Wp02Arm::C1_REF_COUPLED, lp, 0.0f, 1001, num_threads, PostWarmCut::NONE, 120);
    check("C1_AllBranch_Dose_Finite", r_intact.finite_ok && r_intact.all_dose_balanced && r_intact.pre_bg_act > 0.30,
          "bg=" + json_num(r_intact.pre_bg_act) + " max_dose_diff=" + json_num(r_intact.max_all_branch_dose_diff));
    check("C1_History2x2_ShamZero", r_intact.hist_2x2_sham == 0.0 && r_intact.hist_2x2_all > 1e-4,
          "2x2_all=" + json_num(r_intact.hist_2x2_all) + " 2x2_bg=" + json_num(r_intact.hist_2x2_bg) + " sham=" + json_num(r_intact.hist_2x2_sham));

    // 3. Post-warm directional cuts (CUT_BG_TO_REC, CUT_REC_TO_BG, CUT_BOTH, STATIC_BG_GAIN)
    auto r_cut_both = run_wp02_eval(8192, 8, 16, Wp02Arm::C1_REF_COUPLED, lp, 0.0f, 1001, num_threads, PostWarmCut::CUT_BOTH, 120);
    auto r_cut_r2b  = run_wp02_eval(8192, 8, 16, Wp02Arm::C1_REF_COUPLED, lp, 0.0f, 1001, num_threads, PostWarmCut::CUT_REC_TO_BG, 120);
    auto r_static   = run_wp02_eval(8192, 8, 16, Wp02Arm::C1_REF_COUPLED, lp, 0.0f, 1001, num_threads, PostWarmCut::STATIC_BG_GAIN, 120);
    check("C1_PostWarm_DirectionalCuts",
          r_cut_both.hist_2x2_bg < 1e-6 && r_cut_r2b.hist_2x2_bg < 1e-6 && r_static.finite_ok,
          "intact_bg=" + json_num(r_intact.hist_2x2_bg) + " cut_both_bg=" + json_num(r_cut_both.hist_2x2_bg) +
          " cut_r2b_bg=" + json_num(r_cut_r2b.hist_2x2_bg) + " static_bg=" + json_num(r_static.hist_2x2_bg));

    // 4. Endpoint-only rewiring preserves edge_kind counts; role swap preserves exact role counts
    auto g_ref = build_wp02_graph(4096, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 1001);
    auto g_ep  = build_wp02_graph(4096, 8, 16, Wp02Arm::C1_ENDPOINT_REWIRE_NULL, 0.0f, 1001);
    auto g_rs  = build_wp02_graph(4096, 8, 16, Wp02Arm::C3_ROLE_ONLY, 0.25f, 1001);
    int ek_ref[5] = {}, ek_ep[5] = {}, rl_ref[8] = {}, rl_rs[8] = {};
    for (int8_t ek : g_ref.edge_kind) ek_ref[ek]++;
    for (int8_t ek : g_ep.edge_kind)  ek_ep[ek]++;
    for (uint8_t r : g_ref.role) rl_ref[r]++;
    for (uint8_t r : g_rs.role)  rl_rs[r]++;
    bool ek_same = true, rl_same = true;
    for (int k = 0; k < 5; ++k) if (ek_ref[k] != ek_ep[k]) ek_same = false;
    for (int k = 0; k < 8; ++k) if (rl_ref[k] != rl_rs[k]) rl_same = false;
    check("C3_EndpointRewire_PreservesEK", ek_same && g_ep.realized_bridge_rewire_frac > 0.9,
          "rewire_frac=" + json_num(g_ep.realized_bridge_rewire_frac));
    check("C3_RoleSwap_PreservesCounts", rl_same && g_rs.realized_role_swap_frac > 0.10,
          "realized_swap_frac=" + json_num(g_rs.realized_role_swap_frac));

    // 5. M=32 shared stimulation stimulates all 4 groups equally (constant 1/32 total node fraction, 128 per group)
    auto g_m32 = build_wp02_graph(16384, 32, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 1001);
    int grp_hits[4] = {};
    for (uint32_t u : g_m32.port_in) { uint32_t gr = g_m32.mod_id[u] / 8; if (gr < 4) grp_hits[gr]++; }
    bool all4 = (grp_hits[0] > 0 && grp_hits[1] > 0 && grp_hits[2] > 0 && grp_hits[3] > 0);
    check("M32_SharedInput_MultiGroup", all4 && g_m32.port_in.size() == 512,
          "port_in=" + std::to_string(g_m32.port_in.size()) + " per_group=" +
          std::to_string(grp_hits[0]) + "/" + std::to_string(grp_hits[1]) + "/" +
          std::to_string(grp_hits[2]) + "/" + std::to_string(grp_hits[3]));

    // 6. Cooperative wall-cap watchdog aborts cleanly
    Watchdog wd; wd.start_sec = now_sec(); wd.deadline_sec = wd.start_sec - 1.0;
    auto r_wd = run_wp02_eval(4096, 8, 16, Wp02Arm::C1_REF_COUPLED, lp, 0.0f, 1001, num_threads, PostWarmCut::NONE, 120, &wd);
    check("Watchdog_CooperativeAbort", r_wd.aborted_watchdog && r_wd.exit_reason == "WALL_CAP_ABORT",
          "exit=" + r_wd.exit_reason);

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n  \"total\": " << (pass_cnt + fail_cnt) << ",\n  \"passed\": " << pass_cnt
            << ",\n  \"failed\": " << fail_cnt << ",\n  \"tests\": [\n";
        for (size_t i = 0; i < jrows.size(); ++i) ofs << jrows[i] << (i + 1 < jrows.size() ? ",\n" : "\n");
        ofs << "  ]\n}\n";
    }
    std::cout << "=== WP02 Tests: " << pass_cnt << "/" << (pass_cnt + fail_cnt) << " PASS ===\n";
    return fail_cnt == 0 ? 0 : 1;
}

// ============================================================================
// WP02 Adaptive Stage 1-4 Campaign Runner (45 min nominal / 60 min hard cap)
// ============================================================================
int run_wp02_campaign(uint32_t num_threads, double nominal_wall, double hard_wall,
                      double rss_cap_gib, const std::string& out_dir, const std::string& trace_path) {
    double t_start = now_sec();
    auto mem0 = query_memory();
    Watchdog wd;
    wd.start_sec = t_start;
    wd.deadline_sec = t_start + hard_wall;
    wd.rss_cap_bytes = static_cast<uint64_t>(rss_cap_gib * 1024.0 * 1024.0 * 1024.0);
    wd.baseline_swap_bytes = mem0.swap_used_bytes;

    const double d_s1 = t_start + nominal_wall * 0.22;
    const double d_s2 = t_start + nominal_wall * 0.62;
    const double d_s3 = t_start + nominal_wall * 0.84;
    const double d_s4 = t_start + nominal_wall * 1.00;

    std::ofstream trace(trace_path);
    if (!trace) { std::cerr << "Cannot open trace: " << trace_path << "\n"; return 1; }

    uint64_t row_id = 0;
    auto emit_wp02_row = [&](const std::string& stage, const std::string& arm_label, uint32_t N, uint32_t M,
                             float rho, PostWarmCut cut, uint64_t seed, const Wp02EvalResult& r) {
        auto m = query_memory();
        trace << "{\"row_id\":" << (++row_id) << ",\"stage\":\"" << stage << "\",\"arm\":\"" << arm_label
              << "\",\"N\":" << N << ",\"M\":" << M << ",\"rho\":" << json_num(rho)
              << ",\"cut\":\"" << post_warm_cut_name(cut) << "\",\"seed\":" << seed
              << ",\"finite\":" << (r.finite_ok ? "true" : "false")
              << ",\"dose_bal\":" << (r.all_dose_balanced ? "true" : "false")
              << ",\"max_dose_diff\":" << json_num(r.max_all_branch_dose_diff)
              << ",\"bg_act\":" << json_num(r.pre_bg_act) << ",\"bg_delta\":" << json_num(r.pre_bg_delta)
              << ",\"btw30\":" << json_num(r.btw_30) << ",\"jit30\":" << json_num(r.max_jit_30)
              << ",\"nuis30\":" << json_num(r.max_nuis_30) << ",\"mar30\":" << json_num(r.margin_30)
              << ",\"btw60\":" << json_num(r.btw_60) << ",\"mar60\":" << json_num(r.margin_60)
              << ",\"btw120\":" << json_num(r.btw_120) << ",\"btw240\":" << json_num(r.btw_240)
              << ",\"hist_2x2_all\":" << json_num(r.hist_2x2_all) << ",\"hist_2x2_bg\":" << json_num(r.hist_2x2_bg)
              << ",\"hist_sham\":" << json_num(r.hist_2x2_sham)
              << ",\"role_swap\":" << json_num(r.realized_role_swap)
              << ",\"bridge_rewire\":" << json_num(r.realized_bridge_rewire)
              << ",\"wall_sec\":" << json_num(r.wall_sec)
              << ",\"rss_mib\":" << json_num(m.current_rss_bytes / (1024.0 * 1024.0))
              << ",\"swap_delta_mib\":" << json_num(wd.swap_delta_mib()) << "}\n";
        trace.flush();
    };

    std::cout << "=== EXP-0012 WP02 Adaptive Campaign (nominal=" << nominal_wall << "s hard=" << hard_wall << "s) ===\n";

    // ========================================================================
    // STAGE 1: Adaptive Reference Calibration (C1) + Post-Warm Directional Cuts + C2a/C2b
    // ========================================================================
    Wp02Params best_lp;
    double best_s1_obj = -1e9;
    std::vector<uint64_t> disc_seeds = {2001, 2002, 2003};
    Rng s1_rng(20260201ULL);

    for (int iter = 0; iter < 18 && now_sec() < d_s1 && wd.check(); ++iter) {
        Wp02Params cand = best_lp;
        if (iter > 0) {
            cand.rec_gain    = std::clamp(cand.rec_gain * s1_rng.uniform_f(0.82f, 1.22f), 1.40f, 3.20f);
            cand.rec_inh     = std::clamp(cand.rec_inh * s1_rng.uniform_f(0.80f, 1.25f), 0.30f, 1.10f);
            cand.lat_inh     = std::clamp(cand.lat_inh * s1_rng.uniform_f(0.80f, 1.25f), 0.50f, 2.20f);
            cand.div_norm    = std::clamp(cand.div_norm * s1_rng.uniform_f(0.80f, 1.25f), 0.80f, 3.00f);
            cand.coinc_scale = std::clamp(cand.coinc_scale * s1_rng.uniform_f(0.80f, 1.25f), 0.50f, 2.00f);
        }
        auto r1 = run_wp02_eval(16384, 8, 16, Wp02Arm::C1_REF_COUPLED, cand, 0.0f, 2001, num_threads, PostWarmCut::NONE, 120, &wd);
        auto r2 = run_wp02_eval(16384, 8, 16, Wp02Arm::C1_REF_COUPLED, cand, 0.0f, 2002, num_threads, PostWarmCut::NONE, 120, &wd);
        emit_wp02_row("S1_CALIB", "C1_REF_COUPLED", 16384, 8, 0.0f, PostWarmCut::NONE, 2001, r1);
        double obj = (r1.finite_ok && r2.finite_ok && r1.all_dose_balanced && r2.all_dose_balanced && r1.pre_bg_act > 0.30)
                         ? (0.5 * (r1.margin_30 + r2.margin_30) + 0.5 * (r1.margin_60 + r2.margin_60) + 0.5 * (r1.hist_2x2_bg + r2.hist_2x2_bg))
                         : -10.0;
        if (obj > best_s1_obj) { best_s1_obj = obj; best_lp = cand; }
    }
    std::cout << "  [S1 Calib] best_obj=" << std::fixed << std::setprecision(4) << best_s1_obj
              << " rec_gain=" << best_lp.rec_gain << " div_norm=" << best_lp.div_norm
              << " lat_inh=" << best_lp.lat_inh << " coinc_scale=" << best_lp.coinc_scale << "\n";

    // Stage 1 Directional Post-Warm Cuts & Baselines at N=65,536 (discovery roots 2001..2003)
    for (PostWarmCut cut : {PostWarmCut::NONE, PostWarmCut::CUT_BG_TO_REC, PostWarmCut::CUT_REC_TO_BG,
                            PostWarmCut::CUT_BOTH, PostWarmCut::STATIC_BG_GAIN,
                            PostWarmCut::ARCH_ABLATION_R0, PostWarmCut::ARCH_ABLATION_R1}) {
        if (now_sec() >= d_s1 || !wd.check()) break;
        double m30 = 0, h_all = 0, h_bg = 0;
        for (uint64_t s : disc_seeds) {
            auto r = run_wp02_eval(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, best_lp, 0.0f, s, num_threads, cut, 120, &wd);
            emit_wp02_row("S1_CUTS", "C1_REF_COUPLED", 65536, 8, 0.0f, cut, s, r);
            m30 += r.margin_30 / disc_seeds.size();
            h_all += r.hist_2x2_all / disc_seeds.size();
            h_bg += r.hist_2x2_bg / disc_seeds.size();
        }
        std::cout << "  [S1 Cut " << std::left << std::setw(17) << post_warm_cut_name(cut) << "] mar30="
                  << std::setprecision(4) << m30 << " 2x2_all=" << h_all << " 2x2_bg=" << h_bg << "\n";
    }

    for (Wp02Arm arm : {Wp02Arm::C1_ENDPOINT_REWIRE_NULL, Wp02Arm::C1_FULL_RAND_BRIDGE,
                        Wp02Arm::C2a_F3_PLUS_F5_LOCAL, Wp02Arm::C2b_F3_PLUS_F2_TIME}) {
        if (now_sec() >= d_s1 || !wd.check()) break;
        for (uint64_t s : disc_seeds) {
            auto r = run_wp02_eval(65536, 8, 16, arm, best_lp, 0.0f, s, num_threads, PostWarmCut::NONE, 120, &wd);
            emit_wp02_row("S1_ARMS", wp02_arm_name(arm), 65536, 8, 0.0f, PostWarmCut::NONE, s, r);
        }
    }

    // ========================================================================
    // STAGE 2A: One-Axis-at-a-Time C3 Progressive Relaxation (N=65,536, fine rho ladder)
    // ========================================================================
    std::cout << "\n--- Stage 2A: C3 Single-Axis Progressive Relaxation (N=65,536) ---\n";
    for (Wp02Arm arm : {Wp02Arm::C3_ROLE_ONLY, Wp02Arm::C3_BRIDGE_ONLY, Wp02Arm::C3_COEFF_ONLY, Wp02Arm::C3_COMBINED}) {
        for (float rho : {0.01f, 0.025f, 0.05f, 0.10f, 0.25f, 0.50f}) {
            if (now_sec() >= d_s2 * 0.72 || !wd.check()) break;
            double m30 = 0, hbg = 0;
            for (uint64_t s : {2001ULL, 2002ULL}) {
                auto r = run_wp02_eval(65536, 8, 16, arm, best_lp, rho, s, num_threads, PostWarmCut::NONE, 120, &wd);
                emit_wp02_row("S2_C3_RELAX", wp02_arm_name(arm), 65536, 8, rho, PostWarmCut::NONE, s, r);
                m30 += 0.5 * r.margin_30; hbg += 0.5 * r.hist_2x2_bg;
            }
            std::cout << "  [" << std::left << std::setw(15) << wp02_arm_name(arm) << " rho=" << std::fixed << std::setprecision(3) << rho
                      << "] mar30=" << std::setprecision(4) << m30 << " 2x2_bg=" << hbg << "\n";
        }
    }

    // ========================================================================
    // STAGE 2B: Independent Parallel F6 External Robust-Selectivity Search (PI #4)
    //   - 2 fixed discovery graphs with COMMON init/ports across ALL candidates!
    //   - Separate discovery validation graph (seed 40203)
    //   - Equal-VM-work random search from the EXACT SAME motif/mutation space!
    //   - Persists BOTH winner banks BEFORE Stage 4 locked holdout!
    // ========================================================================
    std::cout << "\n--- Stage 2B: Independent F6 Robust-Selectivity Evolution vs Matched-Space Random ---\n";
    std::vector<Program> hand_bank = build_seeded_motifs();
    std::vector<Program> evo_parent = hand_bank;
    std::vector<Program> evo_best_bank = hand_bank;
    std::vector<Program> rand_motif_best_bank = hand_bank;
    std::vector<Program> full_rand_bank;
    Rng f6_rng(40201ULL);
    uint64_t next_lid = 8000;
    for (int i = 0; i < 6; ++i) full_rand_bank.push_back(random_program(f6_rng, next_lid));

    double evo_best_val = -1e9, rand_motif_best_val = -1e9;
    uint64_t evo_evals = 0, rand_evals = 0, evo_ops = 0, rand_ops = 0;
    {
        GraphConfig g1c{TopologyKind::T4_DEGREE_HET, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, 40201};
        GraphConfig g2c{TopologyKind::T4_DEGREE_HET, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, 40202};
        GraphConfig gvc{TopologyKind::T4_DEGREE_HET, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, 40203};
        auto dg1 = build_graph(g1c), dg2 = build_graph(g2c), dgv = build_graph(gvc);

        auto score_bank = [&](const std::vector<Program>& b, uint64_t& ops_acc) -> double {
            // FIXED common init seeds (40201, 40202) across ALL candidates — zero lucky-seed drift!
            auto e1 = eval_f6_robust(dg1, b, 100, 40201ULL, num_threads, false, &wd);
            auto e2 = eval_f6_robust(dg2, b, 100, 40202ULL, num_threads, false, &wd);
            ops_acc += (e1.vm_ops + e2.vm_ops);
            if (!e1.finite_ok || !e2.finite_ok || !e1.all_dose_balanced || !e2.all_dose_balanced) return -10.0;
            if (e1.act < 0.05 || e1.act > 0.85 || e2.act < 0.05 || e2.act > 0.85) return -5.0;
            return 0.5 * (e1.margin_24 + e2.margin_24);
        };

        double evo_parent_sc = score_bank(evo_parent, evo_ops);
        evo_best_val = evo_parent_sc;
        rand_motif_best_val = evo_parent_sc;

        for (int iter = 0; iter < 80 && now_sec() < d_s2 && wd.check(); ++iter) {
            // Evo candidate: 1-2 mutations from current best parent
            std::vector<Program> ecand = evo_parent;
            int nm = 1 + static_cast<int>(f6_rng.randint(2));
            for (int m = 0; m < nm; ++m) {
                size_t sl = f6_rng.randint(static_cast<uint32_t>(ecand.size()));
                ecand[sl] = mutate_program(ecand[sl], f6_rng, next_lid);
            }
            double esc = score_bank(ecand, evo_ops);
            ++evo_evals;
            if (esc >= evo_parent_sc) {
                evo_parent = ecand;
                evo_parent_sc = esc;
                if (esc > evo_best_val) { evo_best_val = esc; evo_best_bank = ecand; }
            }

            // Equal-work random comparator from EXACT SAME motif/mutation space (2-4 mutations from hand_bank)
            std::vector<Program> rcand = hand_bank;
            int rnm = 2 + static_cast<int>(f6_rng.randint(3));
            for (int m = 0; m < rnm; ++m) {
                size_t sl = f6_rng.randint(static_cast<uint32_t>(rcand.size()));
                rcand[sl] = mutate_program(rcand[sl], f6_rng, next_lid);
            }
            double rsc = score_bank(rcand, rand_ops);
            ++rand_evals;
            if (rsc > rand_motif_best_val) { rand_motif_best_val = rsc; rand_motif_best_bank = rcand; }
        }

        // Separate discovery validation check on dgv (40203)
        auto ev_val = eval_f6_robust(dgv, evo_best_bank, 100, 40203ULL, num_threads, true, &wd);
        auto rm_val = eval_f6_robust(dgv, rand_motif_best_bank, 100, 40203ULL, num_threads, true, &wd);
        std::cout << "  [S2B F6 Evo vs MatchedRand] evals=" << evo_evals << "v" << rand_evals
                  << " | Evo disc_val mar24=" << std::setprecision(4) << ev_val.margin_24 << " mar60=" << ev_val.margin_60
                  << " | RandMotif disc_val mar24=" << rm_val.margin_24 << " mar60=" << rm_val.margin_60 << "\n";
    }
    save_f6_bank_wp02(out_dir + "/f6_evo_winner.json", evo_best_bank, "wp02_evo_winner", evo_best_val);
    save_f6_bank_wp02(out_dir + "/f6_rand_motif_winner.json", rand_motif_best_bank, "wp02_rand_motif_winner", rand_motif_best_val);

    // ========================================================================
    // STAGE 3: Honest Scaling (256k M=8 vs M=32 shared connected + Protected 1M Roots)
    // ========================================================================
    std::cout << "\n--- Stage 3: Clean Scale Contrasts (256k M=8 vs M=32 shared + Protected 1M) ---\n";
    if (now_sec() < d_s3 && wd.check()) {
        for (uint32_t M : {8u, 32u}) {
            auto r = run_wp02_eval(262144, M, 16, Wp02Arm::C1_REF_COUPLED, best_lp, 0.0f, 30001ULL, num_threads, PostWarmCut::NONE, 120, &wd);
            emit_wp02_row("S3_SCALE_256K", (M == 8 ? "C1_256K_M8" : "C1_256K_M32_SHARED"), 262144, M, 0.0f, PostWarmCut::NONE, 30001ULL, r);
            std::cout << "  [256k M=" << std::setw(2) << M << "] bg=" << std::setprecision(3) << r.pre_bg_act
                      << " mar30=" << std::setprecision(4) << r.margin_30 << " 2x2_bg=" << r.hist_2x2_bg << " (" << std::setprecision(2) << r.wall_sec << "s)\n";
        }
        // Protected 1M roots: C1, C2b, C2a (small-scale inconclusive!), C3_COEFF_ONLY(0.10)
        for (auto pair : std::vector<std::pair<Wp02Arm, float>>{
                 {Wp02Arm::C1_REF_COUPLED, 0.0f}, {Wp02Arm::C2b_F3_PLUS_F2_TIME, 0.0f},
                 {Wp02Arm::C2a_F3_PLUS_F5_LOCAL, 0.0f}, {Wp02Arm::C3_COEFF_ONLY, 0.10f}}) {
            if (now_sec() >= d_s3 || !wd.check()) break;
            auto r = run_wp02_eval(1048576, 8, 16, pair.first, best_lp, pair.second, 30101ULL, num_threads, PostWarmCut::NONE, 120, &wd);
            emit_wp02_row("S3_PROTECTED_1M", wp02_arm_name(pair.first), 1048576, 8, pair.second, PostWarmCut::NONE, 30101ULL, r);
            std::cout << "  [1M " << std::left << std::setw(20) << wp02_arm_name(pair.first) << "] bg=" << std::setprecision(3) << r.pre_bg_act
                      << " mar30=" << std::setprecision(4) << r.margin_30 << " 2x2_bg=" << r.hist_2x2_bg << " (" << std::setprecision(2) << r.wall_sec << "s)\n";
        }
    }

    // ========================================================================
    // STAGE 4: Immutable Locked Holdout Validation (Fresh Roots 60001..60004, Horizon +240)
    // ========================================================================
    std::cout << "\n--- Stage 4: Locked Fresh Held-Out Validation (Seeds 60001..60004, Horizon +240) ---\n";
    std::vector<uint64_t> fresh_hold = {60001, 60002, 60003, 60004};
    std::vector<std::string> s4_json;

    // Evaluate C1_REF_COUPLED, C1_CUT_BOTH, C1_STATIC_BG_GAIN, C1_ENDPOINT_REWIRE, C2b, C3_COEFF(0.10), C3_ROLE(0.05)
    struct S4Spec { const char* name; Wp02Arm arm; float rho; PostWarmCut cut; };
    std::vector<S4Spec> s4_specs = {
        {"C1_REF_COUPLED",        Wp02Arm::C1_REF_COUPLED,          0.00f, PostWarmCut::NONE},
        {"C1_CUT_BG_TO_REC",      Wp02Arm::C1_REF_COUPLED,          0.00f, PostWarmCut::CUT_BG_TO_REC},
        {"C1_CUT_REC_TO_BG",      Wp02Arm::C1_REF_COUPLED,          0.00f, PostWarmCut::CUT_REC_TO_BG},
        {"C1_STATIC_BG_GAIN",     Wp02Arm::C1_REF_COUPLED,          0.00f, PostWarmCut::STATIC_BG_GAIN},
        {"C1_ENDPOINT_REWIRE",    Wp02Arm::C1_ENDPOINT_REWIRE_NULL, 0.00f, PostWarmCut::NONE},
        {"C2b_F3_PLUS_F2_TIME",   Wp02Arm::C2b_F3_PLUS_F2_TIME,     0.00f, PostWarmCut::NONE},
        {"C3_COEFF_010",          Wp02Arm::C3_COEFF_ONLY,           0.10f, PostWarmCut::NONE},
        {"C3_ROLE_005",           Wp02Arm::C3_ROLE_ONLY,            0.05f, PostWarmCut::NONE},
        {"C3_BRIDGE_005",         Wp02Arm::C3_BRIDGE_ONLY,          0.05f, PostWarmCut::NONE}
    };

    for (const auto& sp : s4_specs) {
        if (now_sec() >= d_s4 || !wd.check()) break;
        std::vector<Wp02EvalResult> d_vec, h_vec;
        for (uint64_t s : disc_seeds) d_vec.push_back(run_wp02_eval(65536, 8, 16, sp.arm, best_lp, sp.rho, s, num_threads, sp.cut, 60, &wd));
        for (uint64_t s : fresh_hold) {
            auto r = run_wp02_eval(65536, 8, 16, sp.arm, best_lp, sp.rho, s, num_threads, sp.cut, 240, &wd);
            emit_wp02_row("S4_HOLDOUT", sp.name, 65536, 8, sp.rho, sp.cut, s, r);
            h_vec.push_back(r);
        }
        auto dec30 = eval_frozen_decoders(d_vec, h_vec, 0);
        auto dec60 = eval_frozen_decoders(d_vec, h_vec, 1);
        double m30 = 0, m60 = 0, b240 = 0, h_all = 0, h_bg = 0;
        int bal = 0;
        for (const auto& r : h_vec) {
            m30 += r.margin_30 / h_vec.size(); m60 += r.margin_60 / h_vec.size();
            b240 += r.btw_240 / h_vec.size(); h_all += r.hist_2x2_all / h_vec.size(); h_bg += r.hist_2x2_bg / h_vec.size();
            if (r.all_dose_balanced) ++bal;
        }
        std::cout << "  [S4 " << std::left << std::setw(19) << sp.name << "] acc30(reg/aggC/aggL)="
                  << std::fixed << std::setprecision(1) << (dec30.reg_acc*100) << "/" << (dec30.agg_cent_acc*100)
                  << "/" << (dec30.agg_lin_acc*100) << "% mar30=" << std::setprecision(4) << m30
                  << " b240=" << b240 << " 2x2(all/bg)=" << h_all << "/" << h_bg << " bal=" << bal << "/" << h_vec.size() << "\n";
        std::ostringstream os;
        os << "    {\"arm\":\"" << sp.name << "\",\"reg_acc_30\":" << json_num(dec30.reg_acc)
           << ",\"agg_cent_acc_30\":" << json_num(dec30.agg_cent_acc)
           << ",\"agg_lin_acc_30\":" << json_num(dec30.agg_lin_acc)
           << ",\"reg_acc_60\":" << json_num(dec60.reg_acc)
           << ",\"mar30\":" << json_num(m30) << ",\"mar60\":" << json_num(m60)
           << ",\"btw240\":" << json_num(b240)
           << ",\"hist_2x2_all\":" << json_num(h_all) << ",\"hist_2x2_bg\":" << json_num(h_bg)
           << ",\"bal\":\"" << bal << "/" << h_vec.size() << "\"}";
        s4_json.push_back(os.str());
    }

    // Stage 4 Locked Holdout for Frozen F6 Banks (4 fresh 65k + 2 fresh 1M, ZERO reoptimization!)
    std::vector<Program> w1_bank; uint64_t w1_h = 0;
    load_f6_bank_json("runs/wave1_closeout/f6_frozen_bank.json", w1_bank, w1_h);
    std::cout << "\n--- Stage 4 Locked Holdout: Strictly Frozen F6 Banks (65k x 4 & 1M x 2, Fresh Seeds) ---\n";
    struct F6H { const char* name; const std::vector<Program>* bank; };
    for (const auto& fh : std::vector<F6H>{{"F6_EVO_WINNER", &evo_best_bank},
                                           {"F6_RAND_MOTIF_WINNER", &rand_motif_best_bank},
                                           {"F6_WAVE1_BANK", &w1_bank},
                                           {"F6_HAND_MOTIFS", &hand_bank},
                                           {"F6_FULL_RANDOM", &full_rand_bank}}) {
        if (now_sec() >= d_s4 || !wd.check()) break;
        double m24_65 = 0, m60_65 = 0, act_65 = 0; int bal65 = 0;
        for (uint64_t hs : {60101ULL, 60102ULL, 60103ULL, 60104ULL}) {
            GraphConfig gc{TopologyKind::T4_DEGREE_HET, 65536, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, hs};
            auto hg = build_graph(gc);
            auto ev = eval_f6_robust(hg, *fh.bank, 150, hs, num_threads, true, &wd);
            if (ev.finite_ok && ev.all_dose_balanced) {
                m24_65 += ev.margin_24; m60_65 += ev.margin_60; act_65 += ev.act; ++bal65;
            }
        }
        if (bal65 > 0) { m24_65 /= bal65; m60_65 /= bal65; act_65 /= bal65; }

        double m24_1m = 0, act_1m = 0; int bal1m = 0;
        for (uint64_t hs : {60201ULL, 60202ULL}) {
            GraphConfig gc{TopologyKind::T4_DEGREE_HET, 1048576, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, hs};
            auto hg = build_graph(gc);
            auto ev = eval_f6_robust(hg, *fh.bank, 150, hs, num_threads, false, &wd);
            if (ev.finite_ok && ev.all_dose_balanced) { m24_1m += ev.margin_24; act_1m += ev.act; ++bal1m; }
        }
        if (bal1m > 0) { m24_1m /= bal1m; act_1m /= bal1m; }

        std::cout << "  [S4 " << std::left << std::setw(21) << fh.name << "] 65k(bal=" << bal65 << "/4): act="
                  << std::setprecision(3) << act_65 << " mar24=" << std::setprecision(4) << m24_65
                  << " mar60=" << m60_65 << " | 1M(bal=" << bal1m << "/2): act=" << std::setprecision(3) << act_1m
                  << " mar24=" << std::setprecision(4) << m24_1m << "\n";
        std::ostringstream os;
        os << "    {\"arm\":\"" << fh.name << "\",\"bank_hash\":" << hash_f6_bank(*fh.bank)
           << ",\"act_65k\":" << json_num(act_65) << ",\"mar24_65k\":" << json_num(m24_65)
           << ",\"mar60_65k\":" << json_num(m60_65) << ",\"bal_65k\":" << bal65
           << ",\"act_1m\":" << json_num(act_1m) << ",\"mar24_1m\":" << json_num(m24_1m)
           << ",\"bal_1m\":" << bal1m << "}";
        s4_json.push_back(os.str());
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::ofstream sum(out_dir + "/wp02_campaign_summary.json");
    sum << "{\n  \"total_wall_sec\": " << json_num(total_wall)
        << ",\n  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0))
        << ",\n  \"swap_delta_mib\": " << json_num(wd.swap_delta_mib())
        << ",\n  \"total_trace_rows\": " << row_id
        << ",\n  \"f6_evo_evals\": " << evo_evals << ",\n  \"f6_rand_motif_evals\": " << rand_evals
        << ",\n  \"f6_evo_vm_ops\": " << evo_ops << ",\n  \"f6_rand_motif_vm_ops\": " << rand_ops
        << ",\n  \"stage4_results\": [\n";
    for (size_t i = 0; i < s4_json.size(); ++i) sum << s4_json[i] << (i + 1 < s4_json.size() ? ",\n" : "\n");
    sum << "  ]\n}\n";

    std::cout << "\n=== WP02 Adaptive Campaign complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | rows=" << row_id << " | Peak RSS=" << (mem.peak_rss_bytes / (1024.0 * 1024.0))
              << " MiB | swap_delta=" << wd.swap_delta_mib() << " MiB ===\n";
    return (wd.tripped_wall || wd.tripped_rss) ? 2 : 0;
}

// ============================================================================
// WP02 Wave B: 1M-Node Causal/Relaxation Holdout + Deeper F6 Topology Contrast
// Uses strictly fresh unseen holdout seeds (70001+) and Wave A frozen params.
// ============================================================================
int run_wp02_waveb(uint32_t num_threads, double hard_wall, double rss_cap_gib,
                   const std::string& out_dir, const std::string& trace_path) {
    double t_start = now_sec();
    auto mem0 = query_memory();
    Watchdog wd;
    wd.start_sec = t_start;
    wd.deadline_sec = t_start + hard_wall;
    wd.rss_cap_bytes = static_cast<uint64_t>(rss_cap_gib * 1024.0 * 1024.0 * 1024.0);
    wd.baseline_swap_bytes = mem0.swap_used_bytes;

    std::ofstream trace(trace_path);
    if (!trace) { std::cerr << "Cannot open Wave B trace: " << trace_path << "\n"; return 1; }

    // Frozen Wave A Stage 1 calibrated parameters (ZERO re-tuning on holdout!)
    Wp02Params frozen_lp;
    frozen_lp.rec_gain = 2.5269f;
    frozen_lp.div_norm = 1.8140f;
    frozen_lp.lat_inh = 1.2416f;
    frozen_lp.coinc_scale = 0.8070f;

    uint64_t row_id = 0;
    std::vector<std::string> wb_json;

    std::cout << "=== EXP-0012 WP02 Wave B: 1M Causal/Relaxation Holdout & Deeper F6 Topology Contrast ===\n";

    // Part 1: 1M-node (N=1,048,576) fresh holdout seeds 70201..70202
    struct Arm1M { const char* name; Wp02Arm arm; float rho; PostWarmCut cut; };
    std::vector<Arm1M> arms_1m = {
        {"C1_REF_COUPLED_1M",     Wp02Arm::C1_REF_COUPLED,          0.0f,  PostWarmCut::NONE},
        {"C1_CUT_BG_TO_REC_1M",   Wp02Arm::C1_REF_COUPLED,          0.0f,  PostWarmCut::CUT_BG_TO_REC},
        {"C1_CUT_REC_TO_BG_1M",   Wp02Arm::C1_REF_COUPLED,          0.0f,  PostWarmCut::CUT_REC_TO_BG},
        {"C1_STATIC_BG_GAIN_1M",  Wp02Arm::C1_REF_COUPLED,          0.0f,  PostWarmCut::STATIC_BG_GAIN},
        {"C1_ENDPOINT_REWIRE_1M", Wp02Arm::C1_ENDPOINT_REWIRE_NULL, 0.0f,  PostWarmCut::NONE},
        {"C3_COEFF_010_1M",       Wp02Arm::C3_COEFF_ONLY,           0.10f, PostWarmCut::NONE},
        {"C3_ROLE_005_1M",        Wp02Arm::C3_ROLE_ONLY,            0.05f, PostWarmCut::NONE},
        {"C3_BRIDGE_005_1M",      Wp02Arm::C3_BRIDGE_ONLY,          0.05f, PostWarmCut::NONE},
    };

    std::cout << "\n--- Wave B1: 1M-Node Fresh Holdout (Seeds 70201..70202, Horizon +240) ---\n";
    for (const auto& sp : arms_1m) {
        if (!wd.check()) break;
        double m30 = 0, m60 = 0, b240 = 0, h_all = 0, h_bg = 0, bg = 0; int bal = 0, cnt = 0;
        for (uint64_t hs : {70201ULL, 70202ULL}) {
            if (!wd.check()) break;
            auto r = run_wp02_eval(1048576, 8, 16, sp.arm, frozen_lp, sp.rho, hs, num_threads, sp.cut, 240, &wd);
            auto m = query_memory();
            trace << "{\"row_id\":" << (++row_id) << ",\"stage\":\"WB1_1M_HOLDOUT\",\"arm\":\"" << sp.name
                  << "\",\"N\":1048576,\"M\":8,\"rho\":" << json_num(sp.rho)
                  << ",\"cut\":\"" << post_warm_cut_name(sp.cut) << "\",\"seed\":" << hs
                  << ",\"finite\":" << (r.finite_ok ? "true" : "false")
                  << ",\"dose_bal\":" << (r.all_dose_balanced ? "true" : "false")
                  << ",\"bg_act\":" << json_num(r.pre_bg_act)
                  << ",\"mar30\":" << json_num(r.margin_30) << ",\"mar60\":" << json_num(r.margin_60)
                  << ",\"btw240\":" << json_num(r.btw_240)
                  << ",\"hist_2x2_all\":" << json_num(r.hist_2x2_all)
                  << ",\"hist_2x2_bg\":" << json_num(r.hist_2x2_bg)
                  << ",\"wall_sec\":" << json_num(r.wall_sec)
                  << ",\"rss_mib\":" << json_num(m.peak_rss_bytes / (1024.0 * 1024.0)) << "}\n";
            trace.flush();
            m30 += r.margin_30; m60 += r.margin_60; b240 += r.btw_240;
            h_all += r.hist_2x2_all; h_bg += r.hist_2x2_bg; bg += r.pre_bg_act;
            if (r.all_dose_balanced) ++bal;
            ++cnt;
        }
        if (cnt > 0) { m30 /= cnt; m60 /= cnt; b240 /= cnt; h_all /= cnt; h_bg /= cnt; bg /= cnt; }
        std::cout << "  [WB1 " << std::left << std::setw(22) << sp.name << "] bg=" << std::fixed << std::setprecision(3) << bg
                  << " mar30=" << std::setprecision(4) << m30 << " mar60=" << m60
                  << " b240=" << b240 << " 2x2(all/bg)=" << h_all << "/" << h_bg << " bal=" << bal << "/" << cnt << "\n";
        std::ostringstream os;
        os << "    {\"arm\":\"" << sp.name << "\",\"bg_act\":" << json_num(bg)
           << ",\"mar30\":" << json_num(m30) << ",\"mar60\":" << json_num(m60)
           << ",\"btw240\":" << json_num(b240)
           << ",\"hist_2x2_all\":" << json_num(h_all) << ",\"hist_2x2_bg\":" << json_num(h_bg)
           << ",\"bal\":\"" << bal << "/" << cnt << "\"}";
        wb_json.push_back(os.str());
    }

    // Part 2: Deeper F6 Evolution (200v200 evals vs matched-space random) on T4_DEGREE_HET vs T3_MODULAR
    std::cout << "\n--- Wave B2: Deeper F6 Search (200v200) on T4_DEGREE_HET vs T3_MODULAR ---\n";
    struct F6TopoSpec { const char* tag; TopologyKind topo; uint64_t dseed1; uint64_t dseed2; uint64_t h65_base; uint64_t h1m_base; };
    for (const auto& ts : std::vector<F6TopoSpec>{
             {"T4_HET", TopologyKind::T4_DEGREE_HET, 40301ULL, 40302ULL, 70101ULL, 70301ULL},
             {"T3_MOD", TopologyKind::T3_MODULAR,    40401ULL, 40402ULL, 70401ULL, 70501ULL}}) {
        if (!wd.check()) break;
        std::vector<Program> hand_bank = build_seeded_motifs();
        std::vector<Program> evo_parent = hand_bank, evo_best = hand_bank, rand_best = hand_bank;
        Rng rng(ts.dseed1);
        uint64_t next_lid = 9000 + (ts.dseed1 % 1000);

        GraphConfig g1c{ts.topo, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, ts.dseed1};
        GraphConfig g2c{ts.topo, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, ts.dseed2};
        auto dg1 = build_graph(g1c), dg2 = build_graph(g2c);

        uint64_t evo_ops = 0, rand_ops = 0; int evo_evals = 0, rand_evals = 0;
        auto score_bank = [&](const std::vector<Program>& b, uint64_t& ops_acc) -> double {
            auto e1 = eval_f6_robust(dg1, b, 100, ts.dseed1, num_threads, false, &wd);
            auto e2 = eval_f6_robust(dg2, b, 100, ts.dseed2, num_threads, false, &wd);
            ops_acc += (e1.vm_ops + e2.vm_ops);
            if (!e1.finite_ok || !e2.finite_ok || !e1.all_dose_balanced || !e2.all_dose_balanced) return -10.0;
            if (e1.act < 0.05 || e1.act > 0.85 || e2.act < 0.05 || e2.act > 0.85) return -5.0;
            return 0.5 * (e1.margin_24 + e2.margin_24);
        };
        double evo_parent_sc = score_bank(evo_parent, evo_ops);
        double evo_best_val = evo_parent_sc, rand_best_val = evo_parent_sc;

        for (int iter = 0; iter < 200 && wd.check(); ++iter) {
            std::vector<Program> ecand = evo_parent;
            int nm = 1 + static_cast<int>(rng.randint(2));
            for (int m = 0; m < nm; ++m) {
                size_t sl = rng.randint(static_cast<uint32_t>(ecand.size()));
                ecand[sl] = mutate_program(ecand[sl], rng, next_lid);
            }
            double esc = score_bank(ecand, evo_ops); ++evo_evals;
            if (esc >= evo_parent_sc) {
                evo_parent = ecand; evo_parent_sc = esc;
                if (esc > evo_best_val) { evo_best_val = esc; evo_best = ecand; }
            }

            std::vector<Program> rcand = hand_bank;
            int rnm = 2 + static_cast<int>(rng.randint(3));
            for (int m = 0; m < rnm; ++m) {
                size_t sl = rng.randint(static_cast<uint32_t>(rcand.size()));
                rcand[sl] = mutate_program(rcand[sl], rng, next_lid);
            }
            double rsc = score_bank(rcand, rand_ops); ++rand_evals;
            if (rsc > rand_best_val) { rand_best_val = rsc; rand_best = rcand; }
        }

        save_f6_bank_wp02(out_dir + "/f6_waveb_" + std::string(ts.tag) + "_evo.json", evo_best, std::string("wb_evo_") + ts.tag, evo_best_val);
        save_f6_bank_wp02(out_dir + "/f6_waveb_" + std::string(ts.tag) + "_rand.json", rand_best, std::string("wb_rand_") + ts.tag, rand_best_val);

        // Fresh locked holdout (65k x 4 + 1M x 2)
        for (auto pair : std::vector<std::pair<std::string, const std::vector<Program>*>>{
                 {std::string("F6_WB_") + ts.tag + "_EVO", &evo_best},
                 {std::string("F6_WB_") + ts.tag + "_RAND", &rand_best}}) {
            double m24_65 = 0, m60_65 = 0, act_65 = 0, b24_65 = 0; int bal65 = 0;
            for (int k = 0; k < 4; ++k) {
                uint64_t hs = ts.h65_base + k;
                GraphConfig gc{ts.topo, 65536, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, hs};
                auto hg = build_graph(gc);
                auto ev = eval_f6_robust(hg, *pair.second, 150, hs, num_threads, true, &wd);
                trace << "{\"row_id\":" << (++row_id) << ",\"stage\":\"WB2_F6_65K\",\"arm\":\"" << pair.first
                      << "\",\"N\":65536,\"seed\":" << hs << ",\"dose_bal\":" << (ev.all_dose_balanced ? "true" : "false")
                      << ",\"act\":" << json_num(ev.act) << ",\"btw24\":" << json_num(ev.btw_24)
                      << ",\"jit24\":" << json_num(ev.max_jit_24) << ",\"nuis24\":" << json_num(ev.max_nuis_24)
                      << ",\"mar24\":" << json_num(ev.margin_24) << ",\"mar60\":" << json_num(ev.margin_60) << "}\n";
                if (ev.finite_ok && ev.all_dose_balanced) {
                    m24_65 += ev.margin_24; m60_65 += ev.margin_60; act_65 += ev.act; b24_65 += ev.btw_24; ++bal65;
                }
            }
            if (bal65 > 0) { m24_65 /= bal65; m60_65 /= bal65; act_65 /= bal65; b24_65 /= bal65; }

            double m24_1m = 0, act_1m = 0; int bal1m = 0;
            for (int k = 0; k < 2; ++k) {
                uint64_t hs = ts.h1m_base + k;
                GraphConfig gc{ts.topo, 1048576, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, hs};
                auto hg = build_graph(gc);
                auto ev = eval_f6_robust(hg, *pair.second, 150, hs, num_threads, false, &wd);
                trace << "{\"row_id\":" << (++row_id) << ",\"stage\":\"WB2_F6_1M\",\"arm\":\"" << pair.first
                      << "\",\"N\":1048576,\"seed\":" << hs << ",\"dose_bal\":" << (ev.all_dose_balanced ? "true" : "false")
                      << ",\"act\":" << json_num(ev.act) << ",\"mar24\":" << json_num(ev.margin_24) << "}\n";
                if (ev.finite_ok && ev.all_dose_balanced) { m24_1m += ev.margin_24; act_1m += ev.act; ++bal1m; }
            }
            if (bal1m > 0) { m24_1m /= bal1m; act_1m /= bal1m; }
            trace.flush();

            std::cout << "  [WB2 " << std::left << std::setw(18) << pair.first << "] 65k(bal=" << bal65 << "/4): act="
                      << std::setprecision(3) << act_65 << " btw24=" << std::setprecision(4) << b24_65
                      << " mar24=" << m24_65 << " mar60=" << m60_65
                      << " | 1M(bal=" << bal1m << "/2): act=" << std::setprecision(3) << act_1m
                      << " mar24=" << std::setprecision(4) << m24_1m << "\n";
            std::ostringstream os;
            os << "    {\"arm\":\"" << pair.first << "\",\"bank_hash\":" << hash_f6_bank(*pair.second)
               << ",\"evo_evals\":" << evo_evals << ",\"rand_evals\":" << rand_evals
               << ",\"evo_ops\":" << evo_ops << ",\"rand_ops\":" << rand_ops
               << ",\"act_65k\":" << json_num(act_65) << ",\"btw24_65k\":" << json_num(b24_65)
               << ",\"mar24_65k\":" << json_num(m24_65) << ",\"mar60_65k\":" << json_num(m60_65)
               << ",\"bal_65k\":" << bal65 << ",\"act_1m\":" << json_num(act_1m)
               << ",\"mar24_1m\":" << json_num(m24_1m) << ",\"bal_1m\":" << bal1m << "}";
            wb_json.push_back(os.str());
        }
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::ofstream sum(out_dir + "/wp02_waveb_summary.json");
    sum << "{\n  \"total_wall_sec\": " << json_num(total_wall)
        << ",\n  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0))
        << ",\n  \"swap_delta_mib\": " << json_num(wd.swap_delta_mib())
        << ",\n  \"total_trace_rows\": " << row_id
        << ",\n  \"waveb_results\": [\n";
    for (size_t i = 0; i < wb_json.size(); ++i) sum << wb_json[i] << (i + 1 < wb_json.size() ? ",\n" : "\n");
    sum << "  ]\n}\n";

    std::cout << "\n=== WP02 Wave B complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | rows=" << row_id << " | Peak RSS=" << (mem.peak_rss_bytes / (1024.0 * 1024.0))
              << " MiB | swap_delta=" << wd.swap_delta_mib() << " MiB ===\n";
    return (wd.tripped_wall || wd.tripped_rss) ? 2 : 0;
}

// ============================================================================
// WP02 Focused Scientific Closeout (PI Scientific Review on PR #41):
//  1. Deterministic replay of Wave A Stage 1 calibration to recover bit-exact
//     5-parameter best_lp (including rec_inh) + both calibration roots (2001/2002)
//     + exact verification against Wave A Stage 4 seed 60001.
//  2. Persist discovery-only frozen decoders BEFORE evaluating holdout roots.
//  3. Matched-A-config 65k (80001..80002) & 1M (80101..80102) confirmation of
//     intact + directional cuts + static gain with full auditable per-root traces.
//  4. Multi-period (2000-step, ~3-5 cycles) intrinsic oscillator observation on
//     frozen bit-exact C1 reference (NO_CUE + C0/C1/C2).
// ============================================================================
struct FrozenDecoderModel {
    std::array<double, 21> r_mu{}, r_sd{}, r_cent[3]{};
    std::array<double, 4> a_mu{}, a_sd{}, a_cent[3]{};
    double W[3][5] = {};

    void fit(const std::vector<Wp02EvalResult>& disc_roots, int horizon_idx) {
        int n_disc = 0;
        for (const auto& r : disc_roots) {
            if (!r.finite_ok || !r.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                for (size_t k = 0; k < 21; ++k) r_mu[k] += r.f_h[horizon_idx][c].reg[k];
                for (size_t k = 0; k < 4; ++k)  a_mu[k] += r.f_h[horizon_idx][c].agg[k];
                ++n_disc;
            }
        }
        if (n_disc == 0) return;
        for (size_t k = 0; k < 21; ++k) r_mu[k] /= n_disc;
        for (size_t k = 0; k < 4; ++k)  a_mu[k] /= n_disc;
        for (const auto& r : disc_roots) {
            if (!r.finite_ok || !r.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                for (size_t k = 0; k < 21; ++k) { double d = r.f_h[horizon_idx][c].reg[k] - r_mu[k]; r_sd[k] += d * d; }
                for (size_t k = 0; k < 4; ++k)  { double d = r.f_h[horizon_idx][c].agg[k] - a_mu[k]; a_sd[k] += d * d; }
            }
        }
        for (size_t k = 0; k < 21; ++k) r_sd[k] = std::sqrt(r_sd[k] / n_disc + 1e-6);
        for (size_t k = 0; k < 4; ++k)  a_sd[k] = std::sqrt(a_sd[k] / n_disc + 1e-6);
        int cls_cnt = 0;
        for (const auto& r : disc_roots) {
            if (!r.finite_ok || !r.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                for (size_t k = 0; k < 21; ++k) r_cent[c][k] += (r.f_h[horizon_idx][c].reg[k] - r_mu[k]) / r_sd[k];
                for (size_t k = 0; k < 4; ++k)  a_cent[c][k] += (r.f_h[horizon_idx][c].agg[k] - a_mu[k]) / a_sd[k];
            }
            ++cls_cnt;
        }
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 21; ++k) r_cent[c][k] /= cls_cnt;
            for (size_t k = 0; k < 4; ++k)  a_cent[c][k] /= cls_cnt;
        }
        for (int ep = 0; ep < 120; ++ep) {
            double gW[3][5] = {};
            for (const auto& r : disc_roots) {
                if (!r.finite_ok || !r.all_dose_balanced) continue;
                for (int c = 0; c < 3; ++c) {
                    double x[5] = {
                        (r.f_h[horizon_idx][c].agg[0] - a_mu[0]) / a_sd[0],
                        (r.f_h[horizon_idx][c].agg[1] - a_mu[1]) / a_sd[1],
                        (r.f_h[horizon_idx][c].agg[2] - a_mu[2]) / a_sd[2],
                        (r.f_h[horizon_idx][c].agg[3] - a_mu[3]) / a_sd[3],
                        1.0
                    };
                    for (int k = 0; k < 3; ++k) {
                        double pred = 0.0;
                        for (int j = 0; j < 5; ++j) pred += W[k][j] * x[j];
                        double err = pred - (k == c ? 1.0 : 0.0);
                        for (int j = 0; j < 5; ++j) gW[k][j] += err * x[j];
                    }
                }
            }
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 5; ++j)
                    W[k][j] -= 0.05 * (gW[k][j] / n_disc + 0.05 * W[k][j]);
        }
    }

    void predict(const InvariantFeatures& f, int& pr, int& pac, int& pal) const {
        std::array<double, 21> xr{}; std::array<double, 4> xa{};
        for (size_t k = 0; k < 21; ++k) xr[k] = (f.reg[k] - r_mu[k]) / r_sd[k];
        for (size_t k = 0; k < 4; ++k)  xa[k] = (f.agg[k] - a_mu[k]) / a_sd[k];
        pr = 0; pac = 0; pal = 0;
        double br = 1e9, bac = 1e9, bal = -1e9;
        for (int k = 0; k < 3; ++k) {
            double dr = feat_dist(xr, r_cent[k]);
            double da = feat_dist(xa, a_cent[k]);
            double lin = W[k][4] + W[k][0]*xa[0] + W[k][1]*xa[1] + W[k][2]*xa[2] + W[k][3]*xa[3];
            if (dr < br) { br = dr; pr = k; }
            if (da < bac) { bac = da; pac = k; }
            if (lin > bal) { bal = lin; pal = k; }
        }
    }
};

template <size_t D>
std::string arr_to_json(const std::array<double, D>& a) {
    std::ostringstream os; os << "[";
    for (size_t i = 0; i < D; ++i) os << (i ? "," : "") << json_num(a[i]);
    os << "]"; return os.str();
}

int run_wp02_closeout(uint32_t num_threads, double hard_wall, double rss_cap_gib,
                      const std::string& out_dir, const std::string& trace_path) {
    double t_start = now_sec();
    auto mem0 = query_memory();
    Watchdog wd;
    wd.start_sec = t_start;
    wd.deadline_sec = t_start + hard_wall;
    wd.rss_cap_bytes = static_cast<uint64_t>(rss_cap_gib * 1024.0 * 1024.0 * 1024.0);
    wd.baseline_swap_bytes = mem0.swap_used_bytes;

    std::cout << "=== EXP-0012 WP02 Focused Scientific Closeout ===\n";

    // 1. Exact replay of Wave A Stage 1 calibration (Rng(20260201ULL), seeds 2001 & 2002)
    Wp02Params best_lp;
    double best_s1_obj = -1e9;
    int best_iter = 0;
    Rng s1_rng(20260201ULL);
    std::vector<std::string> calib_rows;

    for (int iter = 0; iter < 18 && wd.check(); ++iter) {
        Wp02Params cand = best_lp;
        if (iter > 0) {
            cand.rec_gain    = std::clamp(cand.rec_gain * s1_rng.uniform_f(0.82f, 1.22f), 1.40f, 3.20f);
            cand.rec_inh     = std::clamp(cand.rec_inh * s1_rng.uniform_f(0.80f, 1.25f), 0.30f, 1.10f);
            cand.lat_inh     = std::clamp(cand.lat_inh * s1_rng.uniform_f(0.80f, 1.25f), 0.50f, 2.20f);
            cand.div_norm    = std::clamp(cand.div_norm * s1_rng.uniform_f(0.80f, 1.25f), 0.80f, 3.00f);
            cand.coinc_scale = std::clamp(cand.coinc_scale * s1_rng.uniform_f(0.80f, 1.25f), 0.50f, 2.00f);
        }
        auto r1 = run_wp02_eval(16384, 8, 16, Wp02Arm::C1_REF_COUPLED, cand, 0.0f, 2001, num_threads, PostWarmCut::NONE, 120, &wd);
        auto r2 = run_wp02_eval(16384, 8, 16, Wp02Arm::C1_REF_COUPLED, cand, 0.0f, 2002, num_threads, PostWarmCut::NONE, 120, &wd);
        double obj = (r1.finite_ok && r2.finite_ok && r1.all_dose_balanced && r2.all_dose_balanced && r1.pre_bg_act > 0.30)
                         ? (0.5 * (r1.margin_30 + r2.margin_30) + 0.5 * (r1.margin_60 + r2.margin_60) + 0.5 * (r1.hist_2x2_bg + r2.hist_2x2_bg))
                         : -10.0;
        bool accepted = (obj > best_s1_obj);
        if (accepted) { best_s1_obj = obj; best_lp = cand; best_iter = iter; }
        std::ostringstream os;
        os << std::setprecision(9)
           << "    {\"iter\":" << iter << ",\"accepted\":" << (accepted ? "true" : "false")
           << ",\"obj\":" << json_num(obj)
           << ",\"rec_gain\":" << cand.rec_gain << ",\"rec_inh\":" << cand.rec_inh
           << ",\"lat_inh\":" << cand.lat_inh << ",\"div_norm\":" << cand.div_norm
           << ",\"coinc_scale\":" << cand.coinc_scale
           << ",\"s2001_mar30\":" << json_num(r1.margin_30) << ",\"s2001_mar60\":" << json_num(r1.margin_60)
           << ",\"s2001_2x2_bg\":" << json_num(r1.hist_2x2_bg) << ",\"s2001_bg\":" << json_num(r1.pre_bg_act)
           << ",\"s2002_mar30\":" << json_num(r2.margin_30) << ",\"s2002_mar60\":" << json_num(r2.margin_60)
           << ",\"s2002_2x2_bg\":" << json_num(r2.hist_2x2_bg) << ",\"s2002_bg\":" << json_num(r2.pre_bg_act) << "}";
        calib_rows.push_back(os.str());
    }

    // Verify recovered bit-exact best_lp against Wave A Stage 4 seed 60001
    auto r_ver = run_wp02_eval(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, best_lp, 0.0f, 60001ULL, num_threads, PostWarmCut::NONE, 240, &wd);
    std::cout << std::setprecision(9)
              << "  [Recovered Wave A best_lp (iter=" << best_iter << ")] rec_gain=" << best_lp.rec_gain
              << " rec_inh=" << best_lp.rec_inh << " lat_inh=" << best_lp.lat_inh
              << " div_norm=" << best_lp.div_norm << " coinc_scale=" << best_lp.coinc_scale << "\n"
              << "  [Verify seed=60001 vs Wave A] mar30=" << r_ver.margin_30 << " mar60=" << r_ver.margin_60
              << " btw240=" << r_ver.btw_240 << " 2x2_all=" << r_ver.hist_2x2_all << " 2x2_bg=" << r_ver.hist_2x2_bg << "\n";

    {
        std::ofstream pf(out_dir + "/c1_recovered_params.json");
        pf << std::setprecision(9)
           << "{\n"
           << "  \"recovery_method\": \"deterministic_replay_waveA_stage1_Rng20260201_seeds_2001_2002\",\n"
           << "  \"best_iter\": " << best_iter << ",\n"
           << "  \"best_obj\": " << json_num(best_s1_obj) << ",\n"
           << "  \"recovered_waveA_params\": {\n"
           << "    \"rec_gain\": " << best_lp.rec_gain << ",\n"
           << "    \"rec_inh\": " << best_lp.rec_inh << ",\n"
           << "    \"lat_inh\": " << best_lp.lat_inh << ",\n"
           << "    \"div_norm\": " << best_lp.div_norm << ",\n"
           << "    \"coinc_scale\": " << best_lp.coinc_scale << ",\n"
           << "    \"bg_diff\": " << best_lp.bg_diff << ",\n"
           << "    \"bg_to_rec\": " << best_lp.bg_to_rec << ",\n"
           << "    \"rec_to_bg\": " << best_lp.rec_to_bg << "\n"
           << "  },\n"
           << "  \"waveB_hardcoded_params_for_disclosure\": {\n"
           << "    \"rec_gain\": 2.5269,\n"
           << "    \"rec_inh\": 0.6,\n"
           << "    \"lat_inh\": 1.2416,\n"
           << "    \"div_norm\": 1.814,\n"
           << "    \"coinc_scale\": 0.807\n"
           << "  },\n"
           << "  \"verify_waveA_seed_60001\": {\n"
           << "    \"mar30\": " << json_num(r_ver.margin_30) << ",\n"
           << "    \"mar60\": " << json_num(r_ver.margin_60) << ",\n"
           << "    \"btw240\": " << json_num(r_ver.btw_240) << ",\n"
           << "    \"hist_2x2_all\": " << json_num(r_ver.hist_2x2_all) << ",\n"
           << "    \"hist_2x2_bg\": " << json_num(r_ver.hist_2x2_bg) << ",\n"
           << "    \"hist_neut_bg\": " << json_num(r_ver.hist_neut_bg) << ",\n"
           << "    \"hist_dose_diff\": " << json_num(r_ver.hist_dose_diff) << "\n"
           << "  },\n"
           << "  \"selection_trace_18_iters\": [\n";
        for (size_t i = 0; i < calib_rows.size(); ++i) pf << calib_rows[i] << (i + 1 < calib_rows.size() ? ",\n" : "\n");
        pf << "  ]\n}\n";
    }

    // 2. Fit & PERSIST discovery-only frozen decoders BEFORE evaluating holdout roots
    std::vector<Wp02EvalResult> disc_roots;
    for (uint64_t ds : {2001ULL, 2002ULL, 2003ULL}) {
        disc_roots.push_back(run_wp02_eval(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, best_lp, 0.0f, ds, num_threads, PostWarmCut::NONE, 120, &wd));
    }
    FrozenDecoderModel dec30, dec60;
    dec30.fit(disc_roots, 0);
    dec60.fit(disc_roots, 1);

    auto write_dec_json = [](std::ofstream& os, const FrozenDecoderModel& dm) {
        os << "{\n"
           << "    \"r_mu\": " << arr_to_json(dm.r_mu) << ",\n"
           << "    \"r_sd\": " << arr_to_json(dm.r_sd) << ",\n"
           << "    \"r_cent\": [" << arr_to_json(dm.r_cent[0]) << "," << arr_to_json(dm.r_cent[1]) << "," << arr_to_json(dm.r_cent[2]) << "],\n"
           << "    \"a_mu\": " << arr_to_json(dm.a_mu) << ",\n"
           << "    \"a_sd\": " << arr_to_json(dm.a_sd) << ",\n"
           << "    \"a_cent\": [" << arr_to_json(dm.a_cent[0]) << "," << arr_to_json(dm.a_cent[1]) << "," << arr_to_json(dm.a_cent[2]) << "],\n"
           << "    \"W_agg_lin\": [";
        for (int k = 0; k < 3; ++k) {
            os << (k ? "," : "") << "[";
            for (int j = 0; j < 5; ++j) os << (j ? "," : "") << json_num(dm.W[k][j]);
            os << "]";
        }
        os << "]\n  }";
    };
    {
        std::ofstream df(out_dir + "/c1_frozen_decoder.json");
        df << "{\n  \"fit_seeds\": [2001, 2002, 2003],\n  \"fit_N\": 65536,\n  \"persisted_before_holdout_eval\": true,\n  \"horizon_30\": ";
        write_dec_json(df, dec30);
        df << ",\n  \"horizon_60\": ";
        write_dec_json(df, dec60);
        df << "\n}\n";
    }

    // 3. Matched-A-config 65k (80001..80002) & 1M (80101..80102) confirmation with FULL auditable trace
    std::ofstream trace(trace_path);
    if (!trace) { std::cerr << "Cannot open closeout trace: " << trace_path << "\n"; return 1; }
    uint64_t row_id = 0;
    std::vector<std::string> sum_rows;

    struct CloseArm { const char* name; PostWarmCut cut; };
    std::vector<CloseArm> carms = {
        {"C1_REF_COUPLED",    PostWarmCut::NONE},
        {"C1_CUT_BG_TO_REC",  PostWarmCut::CUT_BG_TO_REC},
        {"C1_CUT_REC_TO_BG",  PostWarmCut::CUT_REC_TO_BG},
        {"C1_STATIC_BG_GAIN", PostWarmCut::STATIC_BG_GAIN},
    };

    for (auto scale_spec : std::vector<std::pair<uint32_t, std::vector<uint64_t>>>{
             {65536u,   {80001ULL, 80002ULL}},
             {1048576u, {80101ULL, 80102ULL}}}) {
        uint32_t N = scale_spec.first;
        std::cout << "\n--- Matched-WaveA-Config Confirmation (N=" << N << ", Horizon +240) ---\n";
        for (const auto& ca : carms) {
            if (!wd.check()) break;
            double m30 = 0, m60 = 0, b240 = 0, h_all = 0, h_bg = 0, h_neut = 0, h_dd = 0, bg = 0;
            int reg30_ok = 0, aggC30_ok = 0, aggL30_ok = 0, reg60_ok = 0, n_trials = 0, bal = 0, cnt = 0;
            for (uint64_t hs : scale_spec.second) {
                if (!wd.check()) break;
                auto r = run_wp02_eval(N, 8, 16, Wp02Arm::C1_REF_COUPLED, best_lp, 0.0f, hs, num_threads, ca.cut, 240, &wd);
                auto mem = query_memory();
                int p_r30[3], p_ac30[3], p_al30[3], p_r60[3], p_ac60[3], p_al60[3];
                for (int c = 0; c < 3; ++c) {
                    dec30.predict(r.f_h[0][c], p_r30[c], p_ac30[c], p_al30[c]);
                    dec60.predict(r.f_h[1][c], p_r60[c], p_ac60[c], p_al60[c]);
                    if (p_r30[c] == c) ++reg30_ok;
                    if (p_ac30[c] == c) ++aggC30_ok;
                    if (p_al30[c] == c) ++aggL30_ok;
                    if (p_r60[c] == c) ++reg60_ok;
                    ++n_trials;
                }
                double jc0 = feat_dist(r.f_h[0][0].reg, r.f_h[0][3].reg);
                double jc1 = feat_dist(r.f_h[0][1].reg, r.f_h[0][4].reg);
                double jc2 = feat_dist(r.f_h[0][2].reg, r.f_h[0][5].reg);
                double n_alt = feat_dist(r.f_h[0][6].reg, r.f_h[0][8].reg);
                double n_pol = feat_dist(r.f_h[0][7].reg, r.f_h[0][8].reg);

                trace << "{\"row_id\":" << (++row_id) << ",\"arm\":\"" << ca.name << "\",\"N\":" << N
                      << ",\"cut\":\"" << post_warm_cut_name(ca.cut) << "\",\"seed\":" << hs
                      << ",\"finite\":" << (r.finite_ok ? "true" : "false")
                      << ",\"dose_bal\":" << (r.all_dose_balanced ? "true" : "false")
                      << ",\"max_dose_diff\":" << json_num(r.max_all_branch_dose_diff)
                      << ",\"branch_doses\":[";
                for (int b = 0; b < 8; ++b) trace << (b ? "," : "") << json_num(r.branch_doses[b]);
                trace << "],\"hist_probe_doses\":[" << json_num(r.hist_probe_doses[0]) << ","
                      << json_num(r.hist_probe_doses[1]) << "," << json_num(r.hist_probe_doses[2])
                      << "],\"hist_dose_diff\":" << json_num(r.hist_dose_diff)
                      << ",\"bg_act\":" << json_num(r.pre_bg_act) << ",\"bg_delta\":" << json_num(r.pre_bg_delta)
                      << ",\"bg_quad_a\":" << json_num(r.bg_quad_mean_a) << ",\"bg_quad_r\":" << json_num(r.bg_quad_mean_r)
                      << ",\"btw30\":" << json_num(r.btw_30) << ",\"jit30_c0\":" << json_num(jc0)
                      << ",\"jit30_c1\":" << json_num(jc1) << ",\"jit30_c2\":" << json_num(jc2)
                      << ",\"nuis30_alt\":" << json_num(n_alt) << ",\"nuis30_pol\":" << json_num(n_pol)
                      << ",\"mar30\":" << json_num(r.margin_30) << ",\"mar60\":" << json_num(r.margin_60)
                      << ",\"btw120\":" << json_num(r.btw_120) << ",\"btw240\":" << json_num(r.btw_240)
                      << ",\"hist_2x2_all\":" << json_num(r.hist_2x2_all) << ",\"hist_2x2_bg\":" << json_num(r.hist_2x2_bg)
                      << ",\"hist_neut_bg\":" << json_num(r.hist_neut_bg) << ",\"hist_sham\":" << json_num(r.hist_2x2_sham)
                      << ",\"hist_signed_bg_h0\":" << json_num(r.hist_signed_bg_h0)
                      << ",\"hist_signed_bg_h2\":" << json_num(r.hist_signed_bg_h2)
                      << ",\"hist_signed_bg_hn\":" << json_num(r.hist_signed_bg_hn)
                      << ",\"pred_reg30\":[" << p_r30[0] << "," << p_r30[1] << "," << p_r30[2] << "]"
                      << ",\"pred_aggC30\":[" << p_ac30[0] << "," << p_ac30[1] << "," << p_ac30[2] << "]"
                      << ",\"pred_aggL30\":[" << p_al30[0] << "," << p_al30[1] << "," << p_al30[2] << "]"
                      << ",\"pred_reg60\":[" << p_r60[0] << "," << p_r60[1] << "," << p_r60[2] << "]"
                      << ",\"reg30_c0\":" << arr_to_json(r.f_h[0][0].reg)
                      << ",\"reg30_c1\":" << arr_to_json(r.f_h[0][1].reg)
                      << ",\"reg30_c2\":" << arr_to_json(r.f_h[0][2].reg)
                      << ",\"agg30_c0\":" << arr_to_json(r.f_h[0][0].agg)
                      << ",\"agg30_c1\":" << arr_to_json(r.f_h[0][1].agg)
                      << ",\"agg30_c2\":" << arr_to_json(r.f_h[0][2].agg)
                      << ",\"wall_sec\":" << json_num(r.wall_sec)
                      << ",\"rss_mib\":" << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0)) << "}\n";
                trace.flush();

                m30 += r.margin_30; m60 += r.margin_60; b240 += r.btw_240;
                h_all += r.hist_2x2_all; h_bg += r.hist_2x2_bg; h_neut += r.hist_neut_bg;
                h_dd += r.hist_dose_diff; bg += r.pre_bg_act;
                if (r.all_dose_balanced) ++bal;
                ++cnt;
            }
            if (cnt > 0) { m30 /= cnt; m60 /= cnt; b240 /= cnt; h_all /= cnt; h_bg /= cnt; h_neut /= cnt; h_dd /= cnt; bg /= cnt; }
            std::cout << "  [N=" << std::setw(7) << N << " " << std::left << std::setw(18) << ca.name << "] acc30(r/aC/aL)="
                      << reg30_ok << "/" << aggC30_ok << "/" << aggL30_ok << " of " << n_trials
                      << " mar30=" << std::fixed << std::setprecision(4) << m30 << " mar60=" << m60
                      << " b240=" << b240 << " 2x2(all/bg/neut)=" << h_all << "/" << h_bg << "/" << h_neut
                      << " h_dd=" << std::setprecision(2) << std::scientific << h_dd << std::fixed << "\n";
            std::ostringstream os;
            os << "    {\"N\":" << N << ",\"arm\":\"" << ca.name << "\",\"bal\":\"" << bal << "/" << cnt << "\""
               << ",\"reg30_ok\":" << reg30_ok << ",\"aggC30_ok\":" << aggC30_ok << ",\"aggL30_ok\":" << aggL30_ok
               << ",\"reg60_ok\":" << reg60_ok << ",\"n_trials\":" << n_trials
               << ",\"bg_act\":" << json_num(bg) << ",\"mar30\":" << json_num(m30) << ",\"mar60\":" << json_num(m60)
               << ",\"btw240\":" << json_num(b240) << ",\"hist_2x2_all\":" << json_num(h_all)
               << ",\"hist_2x2_bg\":" << json_num(h_bg) << ",\"hist_neut_bg\":" << json_num(h_neut)
               << ",\"hist_dose_diff\":" << json_num(h_dd) << "}";
            sum_rows.push_back(os.str());
        }
    }

    // 4. Multi-period intrinsic background observation (2000 steps = ~3-5 cycles, N=65536, seed=80201)
    std::cout << "\n--- Multi-Period Background Observation (2000 steps, N=65536, seed=80201) ---\n";
    {
        auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 80201ULL);
        Wp02State base; base.init(g, 80201ULL);
        for (uint32_t t = 0; t < 80; ++t) step_wp02(g, base, best_lp, num_threads, PostWarmCut::NONE);

        // 4 branches: 0=NO_CUE, 1=C0, 2=C1, 3=C2
        const int br_id[4] = {8, 0, 1, 2};
        Wp02State st[4] = {base, base, base, base};
        std::vector<double> prev_ph(65536, 0.0), cum_ph(65536, 0.0);
        for (uint32_t i = 0; i < 65536; ++i) {
            if (g.role[i] == 4) prev_ph[i] = std::atan2(st[0].r[i], st[0].a[i]);
        }

        std::ofstream mf(out_dir + "/wp02_multiperiod_traj.json");
        mf << "{\n  \"N\": 65536,\n  \"seed\": 80201,\n  \"warm_steps\": 80,\n  \"post_warm_steps\": 2000,\n  \"sample_every\": 25,\n  \"checkpoints\": [\n";
        bool first_cp = true;
        double final_cycles = 0.0, final_bg_amp = 0.0, final_btw = 0.0;

        for (uint32_t t = 0; t <= 2000 && wd.check(); ++t) {
            if (t <= 8) {
                for (int b = 0; b < 4; ++b) inject_wp02_cue(g, st[b], br_id[b], t);
            }
            // Track unwrapped phase advance on NO_CUE active oscillators
            if (t > 0) {
                for (uint32_t i = 0; i < 65536; ++i) {
                    if (g.role[i] == 4) {
                        double mag = std::hypot(st[0].a[i], st[0].r[i]);
                        double ph = std::atan2(st[0].r[i], st[0].a[i]);
                        if (mag > 0.12) {
                            double dph = ph - prev_ph[i];
                            while (dph >  3.141592653589793) dph -= 6.283185307179586;
                            while (dph < -3.141592653589793) dph += 6.283185307179586;
                            cum_ph[i] += dph;
                        }
                        prev_ph[i] = ph;
                    }
                }
            }
            if (t % 25 == 0) {
                double bg_amp = 0, bg_a = 0, bg_r = 0, bg_m_no = 0, bg_m_c0 = 0, cph_sum = 0;
                uint32_t bg_cnt = 0, bg_act = 0;
                for (uint32_t i = 0; i < 65536; ++i) {
                    if (g.role[i] == 4) {
                        double mag = std::hypot(st[0].a[i], st[0].r[i]);
                        bg_amp += mag; bg_a += st[0].a[i]; bg_r += st[0].r[i];
                        bg_m_no += st[0].m[i]; bg_m_c0 += st[1].m[i];
                        if (mag > 0.12) { ++bg_act; cph_sum += cum_ph[i]; }
                        ++bg_cnt;
                    }
                }
                auto f0 = extract_wp02_features(g, st[1]);
                auto f1 = extract_wp02_features(g, st[2]);
                auto f2 = extract_wp02_features(g, st[3]);
                double btw = std::min({feat_dist(f0.reg, f1.reg), feat_dist(f0.reg, f2.reg), feat_dist(f1.reg, f2.reg)});
                double mean_cycles = (bg_act > 0) ? (cph_sum / bg_act) / 6.283185307179586 : 0.0;
                final_cycles = mean_cycles; final_bg_amp = bg_amp / std::max(1u, bg_cnt); final_btw = btw;
                if (!first_cp) mf << ",\n";
                first_cp = false;
                mf << "    {\"t\":" << t
                   << ",\"no_cue_bg_act\":" << json_num(static_cast<double>(bg_act) / std::max(1u, bg_cnt))
                   << ",\"no_cue_bg_amp\":" << json_num(final_bg_amp)
                   << ",\"no_cue_bg_a\":" << json_num(bg_a / std::max(1u, bg_cnt))
                   << ",\"no_cue_bg_r\":" << json_num(bg_r / std::max(1u, bg_cnt))
                   << ",\"no_cue_mean_cycles\":" << json_num(mean_cycles)
                   << ",\"no_cue_bg_m\":" << json_num(bg_m_no / std::max(1u, bg_cnt))
                   << ",\"c0_bg_m\":" << json_num(bg_m_c0 / std::max(1u, bg_cnt))
                   << ",\"c0_r0\":" << json_num(f0.reg[0]) << ",\"c1_r1\":" << json_num(f1.reg[3])
                   << ",\"c2_r2\":" << json_num(f2.reg[6]) << ",\"btw_reg\":" << json_num(btw) << "}";
            }
            if (t < 2000) {
                for (int b = 0; b < 4; ++b) step_wp02(g, st[b], best_lp, num_threads, PostWarmCut::NONE);
            }
        }
        mf << "\n  ]\n}\n";
        std::cout << "  [Multi-Period t=2000] mean_osc_cycles=" << std::fixed << std::setprecision(3) << final_cycles
                  << " no_cue_bg_amp=" << final_bg_amp << " btw_reg_t2000=" << std::setprecision(5) << final_btw << "\n";
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::ofstream sf(out_dir + "/wp02_closeout_summary.json");
    sf << "{\n  \"total_wall_sec\": " << json_num(total_wall)
       << ",\n  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0))
       << ",\n  \"swap_delta_mib\": " << json_num(wd.swap_delta_mib())
       << ",\n  \"total_trace_rows\": " << row_id
       << ",\n  \"matched_scale_results\": [\n";
    for (size_t i = 0; i < sum_rows.size(); ++i) sf << sum_rows[i] << (i + 1 < sum_rows.size() ? ",\n" : "\n");
    sf << "  ]\n}\n";

    std::cout << "\n=== WP02 Closeout complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | rows=" << row_id << " | Peak RSS=" << (mem.peak_rss_bytes / (1024.0 * 1024.0))
              << " MiB | swap_delta=" << wd.swap_delta_mib() << " MiB ===\n";
    return (wd.tripped_wall || wd.tripped_rss) ? 2 : 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "wp02_tests";
    std::string out_dir = "runs/wp02_campaign";
    std::string trace_path = "/tmp/sc_artifacts/EXP-0012/wp02_campaign/wp02_trace.jsonl";
    uint32_t num_threads = default_num_threads();
    double nominal_wall = 2700.0; // 45 min nominal
    double hard_wall = 3600.0;    // 60 min absolute hard cap
    double rss_cap_gib = 40.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoi(argv[++i]));
        else if (a == "--wall_cap_sec" && i + 1 < argc) nominal_wall = std::stod(argv[++i]);
        else if (a == "--hard_cap_sec" && i + 1 < argc) hard_wall = std::stod(argv[++i]);
        else if (a == "--rss_cap_gib" && i + 1 < argc) rss_cap_gib = std::stod(argv[++i]);
    }

    if (mode == "wp02_tests") return run_wp02_tests(num_threads, out_dir + "/wp02_tests.json");
    if (mode == "wp02_campaign") return run_wp02_campaign(num_threads, nominal_wall, hard_wall, rss_cap_gib, out_dir, trace_path);
    if (mode == "wp02_waveb") return run_wp02_waveb(num_threads, hard_wall, rss_cap_gib, out_dir, trace_path);
    if (mode == "wp02_closeout") return run_wp02_closeout(num_threads, hard_wall, rss_cap_gib, out_dir, trace_path);

    std::cerr << "Unknown mode: " << mode << " (expected wp02_tests|wp02_campaign|wp02_waveb|wp02_closeout)\n";
    return 2;
}
