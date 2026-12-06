#include "wp03_medium.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

using namespace exp0012;

namespace {

// Discovery-only frozen decoder (regional 21-dim, agg centroid 4-dim, agg linear 4-dim)
struct Wp03Decoder {
    std::array<double, 21> r_mu{}, r_sd{}, r_cent[3]{};
    std::array<double, 4> a_mu{}, a_sd{}, a_cent[3]{};
    double W[3][5] = {};

    void fit(const std::vector<CueEvalBlock>& disc_blocks, int horizon_idx = 0) {
        r_mu.fill(0); r_sd.fill(0); a_mu.fill(0); a_sd.fill(0);
        for (int c = 0; c < 3; ++c) { r_cent[c].fill(0); a_cent[c].fill(0); }
        int n_disc = 0;
        for (const auto& b : disc_blocks) {
            if (!b.finite_ok || !b.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                for (size_t k = 0; k < 21; ++k) r_mu[k] += b.f_h[horizon_idx][c].reg[k];
                for (size_t k = 0; k < 4; ++k)  a_mu[k] += b.f_h[horizon_idx][c].agg[k];
                ++n_disc;
            }
        }
        if (n_disc == 0) return;
        for (size_t k = 0; k < 21; ++k) r_mu[k] /= n_disc;
        for (size_t k = 0; k < 4; ++k)  a_mu[k] /= n_disc;

        for (const auto& b : disc_blocks) {
            if (!b.finite_ok || !b.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                for (size_t k = 0; k < 21; ++k) { double d = b.f_h[horizon_idx][c].reg[k] - r_mu[k]; r_sd[k] += d * d; }
                for (size_t k = 0; k < 4; ++k)  { double d = b.f_h[horizon_idx][c].agg[k] - a_mu[k]; a_sd[k] += d * d; }
            }
        }
        for (size_t k = 0; k < 21; ++k) r_sd[k] = std::sqrt(r_sd[k] / n_disc + 1e-6);
        for (size_t k = 0; k < 4; ++k)  a_sd[k] = std::sqrt(a_sd[k] / n_disc + 1e-6);

        int cls_cnt = 0;
        for (const auto& b : disc_blocks) {
            if (!b.finite_ok || !b.all_dose_balanced) continue;
            for (int c = 0; c < 3; ++c) {
                for (size_t k = 0; k < 21; ++k) r_cent[c][k] += (b.f_h[horizon_idx][c].reg[k] - r_mu[k]) / r_sd[k];
                for (size_t k = 0; k < 4; ++k)  a_cent[c][k] += (b.f_h[horizon_idx][c].agg[k] - a_mu[k]) / a_sd[k];
            }
            ++cls_cnt;
        }
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 21; ++k) r_cent[c][k] /= cls_cnt;
            for (size_t k = 0; k < 4; ++k)  a_cent[c][k] /= cls_cnt;
        }
        for (int k = 0; k < 3; ++k) for (int j = 0; j < 5; ++j) W[k][j] = 0.0;
        for (int ep = 0; ep < 120; ++ep) {
            double gW[3][5] = {};
            for (const auto& b : disc_blocks) {
                if (!b.finite_ok || !b.all_dose_balanced) continue;
                for (int c = 0; c < 3; ++c) {
                    double x[5] = {
                        (b.f_h[horizon_idx][c].agg[0] - a_mu[0]) / a_sd[0],
                        (b.f_h[horizon_idx][c].agg[1] - a_mu[1]) / a_sd[1],
                        (b.f_h[horizon_idx][c].agg[2] - a_mu[2]) / a_sd[2],
                        (b.f_h[horizon_idx][c].agg[3] - a_mu[3]) / a_sd[3],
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
        std::array<double, 21> xr{};
        std::array<double, 4> xa{};
        for (size_t k = 0; k < 21; ++k) xr[k] = (f.reg[k] - r_mu[k]) / r_sd[k];
        for (size_t k = 0; k < 4; ++k)  xa[k] = (f.agg[k] - a_mu[k]) / a_sd[k];
        pr = 0; pac = 0; pal = 0;
        double br = 1e9, bac = 1e9, bal_sc = -1e9;
        for (int k = 0; k < 3; ++k) {
            double dr = feat_dist(xr, r_cent[k]);
            double da = feat_dist(xa, a_cent[k]);
            double lin = W[k][4] + W[k][0]*xa[0] + W[k][1]*xa[1] + W[k][2]*xa[2] + W[k][3]*xa[3];
            if (dr < br) { br = dr; pr = k; }
            if (da < bac) { bac = da; pac = k; }
            if (lin > bal_sc) { bal_sc = lin; pal = k; }
        }
    }

    // Evaluate balanced accuracy over canonical (0,1,2) + jitter (3,4,5) + optional amp variants
    void eval_variants(const CueEvalBlock& b, int horizon_idx, bool include_amp,
                       int& reg_ok, int& aggC_ok, int& aggL_ok, int& total) const {
        for (int c = 0; c < 3; ++c) {
            int pr, pac, pal;
            predict(b.f_h[horizon_idx][c], pr, pac, pal);
            if (pr == c) ++reg_ok; if (pac == c) ++aggC_ok; if (pal == c) ++aggL_ok; ++total;
            predict(b.f_h[horizon_idx][c + 3], pr, pac, pal);
            if (pr == c) ++reg_ok; if (pac == c) ++aggC_ok; if (pal == c) ++aggL_ok; ++total;
            if (include_amp && horizon_idx == 0) {
                predict(b.f_amp_lo[c], pr, pac, pal);
                if (pr == c) ++reg_ok; if (pac == c) ++aggC_ok; if (pal == c) ++aggL_ok; ++total;
                predict(b.f_amp_hi[c], pr, pac, pal);
                if (pr == c) ++reg_ok; if (pac == c) ++aggC_ok; if (pal == c) ++aggL_ok; ++total;
            }
        }
    }
};

std::string cfg_to_json(const Wp03LawConfig& c) {
    std::ostringstream os;
    os << "{\"version\":\"" << c.version << "\""
       << ",\"rec_gain\":" << json_num(c.rec_gain)
       << ",\"rec_inh\":" << json_num(c.rec_inh)
       << ",\"lat_inh\":" << json_num(c.lat_inh)
       << ",\"div_norm\":" << json_num(c.div_norm)
       << ",\"coinc_scale\":" << json_num(c.coinc_scale)
       << ",\"bg_diff\":" << json_num(c.bg_diff)
       << ",\"bg_to_rec\":" << json_num(c.bg_to_rec)
       << ",\"rec_to_bg\":" << json_num(c.rec_to_bg)
       << ",\"bg_fatigue_rate\":" << json_num(c.bg_fatigue_rate)
       << ",\"bg_fatigue_recov\":" << json_num(c.bg_fatigue_recov)
       << ",\"bg_fatigue_th\":" << json_num(c.bg_fatigue_th)
       << ",\"bg_fatigue_gain\":" << json_num(c.bg_fatigue_gain)
       << ",\"bg_amp_inh\":" << json_num(c.bg_amp_inh)
       << ",\"bg_phase_frust\":" << json_num(c.bg_phase_frust)
       << ",\"bg_dormant_boost\":" << json_num(c.bg_dormant_boost)
       << ",\"bg_rad_base\":" << json_num(c.bg_rad_base)
       << ",\"rec_fatigue_rate\":" << json_num(c.rec_fatigue_rate)
       << ",\"rec_fatigue_recov\":" << json_num(c.rec_fatigue_recov)
       << ",\"rec_fatigue_th\":" << json_num(c.rec_fatigue_th)
       << ",\"rec_fatigue_gain\":" << json_num(c.rec_fatigue_gain)
       << ",\"rec_m_decay\":" << json_num(c.rec_m_decay)
       << ",\"bg_m_decay\":" << json_num(c.bg_m_decay)
       << ",\"bg_mod_coinc_gain\":" << json_num(c.bg_mod_coinc_gain)
       << ",\"bg_mod_th_shift\":" << json_num(c.bg_mod_th_shift)
       << ",\"bg_mod_lat_gain\":" << json_num(c.bg_mod_lat_gain)
       << ",\"bg_osc_to_rec\":" << json_num(c.bg_osc_to_rec)
       << ",\"rec_to_bg_kick\":" << json_num(c.rec_to_bg_kick)
       << ",\"sens_receptive_gate\":" << json_num(c.sens_receptive_gate)
       << "}";
    return os.str();
}

// ============================================================================
// WP03 Regression & Baseline Bit-Exact Parity Test Suite
// ============================================================================
int run_wp03_tests(uint32_t num_threads, const std::string& out_json) {
    std::cout << "=== EXP-0012 WP03 Regression & Parity Suite ===\n";
    int pass_cnt = 0, fail_cnt = 0;
    std::vector<std::string> rows;
    auto check = [&](const std::string& name, bool ok, const std::string& detail) {
        if (ok) ++pass_cnt; else ++fail_cnt;
        std::cout << "[" << std::left << std::setw(30) << name << "] " << (ok ? "PASS" : "FAIL") << " | " << detail << "\n";
        rows.push_back("    {\"name\":\"" + name + "\",\"pass\":" + (ok ? "true" : "false") + ",\"detail\":\"" + json_escape(detail) + "\"}");
    };

    // 1. Bit-exact parity of Wp03LawConfig default against WP02 recovered C1 on seed=60001 (N=65536)
    auto cfg0 = wp02_exact_baseline_config();
    Wp02Params lp0;
    lp0.rec_gain = cfg0.rec_gain; lp0.rec_inh = cfg0.rec_inh; lp0.lat_inh = cfg0.lat_inh;
    lp0.div_norm = cfg0.div_norm; lp0.coinc_scale = cfg0.coinc_scale;
    lp0.bg_diff = cfg0.bg_diff; lp0.bg_to_rec = cfg0.bg_to_rec; lp0.rec_to_bg = cfg0.rec_to_bg;

    auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 60001ULL);
    Wp02State st0; st0.init(g, 60001ULL);
    for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st0, cfg0, num_threads);
    auto bg0 = compute_bg_stats(g, st0);
    auto c0 = eval_cues_from_checkpoint(g, st0, cfg0, num_threads, Wp03Intervention::NONE, static_cast<float>(bg0.mean_amp), 240, false);
    auto h0 = eval_history_2x2(g, st0, cfg0, num_threads, Wp03Intervention::NONE, static_cast<float>(bg0.mean_amp), 60001ULL);

    // Reference values from runs/wp02_closeout/c1_recovered_params.json verify_waveA_seed_60001
    double d_mar30 = std::abs(c0.mar_30 - 0.11091886);
    double d_mar60 = std::abs(c0.mar_60 - 0.10459535);
    double d_btw240 = std::abs(c0.btw_240 - 0.04364768);
    double d_hbg = std::abs(h0.hist_2x2_bg - 0.53377161);
    bool exact_ok = (d_mar30 < 1e-7 && d_mar60 < 1e-7 && d_btw240 < 1e-7 && d_hbg < 1e-7);
    check("WP02_C1_ExactBaselineParity", exact_ok,
          "mar30=" + json_num(c0.mar_30) + " (diff=" + json_num(d_mar30) + ") btw240=" + json_num(c0.btw_240) +
          " 2x2_bg=" + json_num(h0.hist_2x2_bg) + " 2x2_rec=" + json_num(h0.hist_2x2_rec));

    // 2. Exact clone sham == 0 and dose balance
    check("WP03_CloneSham_DoseBal", h0.hist_sham == 0.0 && c0.all_dose_balanced && h0.hist_dose_diff < 1e-6,
          "sham=" + json_num(h0.hist_sham) + " max_dd=" + json_num(c0.max_dose_diff) + " h_dd=" + json_num(h0.hist_dose_diff));

    // 3. Directional cuts & passive_m_only / phase_shuffle run cleanly and finite
    auto h_r2b = eval_history_2x2(g, st0, cfg0, num_threads, Wp03Intervention::CUT_REC_TO_BG, static_cast<float>(bg0.mean_amp), 60001ULL);
    auto h_pm  = eval_history_2x2(g, st0, cfg0, num_threads, Wp03Intervention::PASSIVE_M_ONLY, static_cast<float>(bg0.mean_amp), 60001ULL);
    auto h_ps  = eval_history_2x2(g, st0, cfg0, num_threads, Wp03Intervention::PHASE_SHUFFLED_BG, static_cast<float>(bg0.mean_amp), 60001ULL);
    check("WP03_Interventions_Valid",
          h_r2b.finite_ok && h_r2b.hist_2x2_bg == 0.0 && h_pm.finite_ok && h_ps.finite_ok,
          "cut_r2b_bg=" + json_num(h_r2b.hist_2x2_bg) + " passive_m_rec=" + json_num(h_pm.hist_2x2_rec) +
          " shuf_rec=" + json_num(h_ps.hist_2x2_rec));

    // 4. Local homeostasis channels remain strictly bounded and finite
    Wp03LawConfig cfg_h = cfg0;
    cfg_h.bg_fatigue_rate = 0.008f; cfg_h.bg_fatigue_recov = 0.004f; cfg_h.bg_fatigue_gain = 0.35f;
    cfg_h.bg_amp_inh = 0.15f; cfg_h.bg_phase_frust = 0.6f;
    cfg_h.rec_fatigue_rate = 0.012f; cfg_h.rec_fatigue_recov = 0.006f; cfg_h.rec_fatigue_gain = 0.45f;
    auto g_small = build_wp02_graph(4096, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 1001ULL);
    Wp02State st_h; st_h.init(g_small, 1001ULL);
    bool fin_h = true;
    for (uint32_t t = 0; t < 200; ++t) if (!step_wp03(g_small, st_h, cfg_h, num_threads)) { fin_h = false; break; }
    auto bg_h = compute_bg_stats(g_small, st_h);
    check("WP03_Homeostasis_FiniteBounded", fin_h && bg_h.act_frac > 0.0 && bg_h.act_frac < 1.0,
          "act=" + json_num(bg_h.act_frac) + " R=" + json_num(bg_h.kuramoto_R) + " v=" + json_num(bg_h.mean_v));

    // 5. Amplitude-preserving phase-only shuffle preserves exact per-node amp and active/dormant placement
    Wp02State st_ps = st_h;
    shuffle_bg_phase_only(g_small, st_ps, 999ULL);
    double max_amp_diff = 0.0; int mask_diff = 0, ph_changed = 0;
    for (uint32_t i = 0; i < g_small.N; ++i) {
        if (g_small.role[i] != 4) continue;
        double a0 = std::hypot(st_h.a[i], st_h.r[i]);
        double a1 = std::hypot(st_ps.a[i], st_ps.r[i]);
        max_amp_diff = std::max(max_amp_diff, std::abs(a0 - a1));
        if ((a0 > 0.12) != (a1 > 0.12)) ++mask_diff;
        if (a0 > 0.12 && std::abs(st_h.a[i] - st_ps.a[i]) > 1e-3) ++ph_changed;
    }
    check("WP03_PhaseOnlyShuffle_ExactAmp", max_amp_diff < 1e-5 && mask_diff == 0 && ph_changed > 100,
          "max_amp_diff=" + json_num(max_amp_diff) + " mask_diff=" + std::to_string(mask_diff) + " ph_changed=" + std::to_string(ph_changed));

    // 6. Expired watchdog aborts cleanly without empty-cps crash
    Watchdog wd_exp; wd_exp.start_sec = now_sec(); wd_exp.deadline_sec = wd_exp.start_sec - 1.0;
    auto lr_ab = run_wp03_longitudinal(4096, 8, 16, cfg0, 1001ULL, num_threads, 200, 100, true, &wd_exp);
    check("WP03_Watchdog_AbortSafe", !lr_ab.finite_ok && lr_ab.cps.empty(),
          "finite_ok=" + std::string(lr_ab.finite_ok ? "true" : "false") + " cps=" + std::to_string(lr_ab.cps.size()));

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n  \"total\": " << (pass_cnt + fail_cnt) << ",\n  \"passed\": " << pass_cnt
            << ",\n  \"failed\": " << fail_cnt << ",\n  \"tests\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) ofs << rows[i] << (i + 1 < rows.size() ? ",\n" : "\n");
        ofs << "  ]\n}\n";
    }
    std::cout << "=== WP03 Tests: " << pass_cnt << "/" << (pass_cnt + fail_cnt) << " PASS ===\n";
    return fail_cnt == 0 ? 0 : 1;
}

// ============================================================================
// Comprehensive Diagnostic Evaluation of a Single Candidate Config
// ============================================================================
struct FullCandidateSummary {
    Wp03LawConfig cfg;
    bool all_valid = true;
    // Early cues (avg over roots)
    double mar30 = 0, mar60 = 0, btw120 = 0, btw240 = 0;
    double jit30 = 0, nuis30 = 0;
    // Decoder variant accuracy
    double reg_acc = 0, aggC_acc = 0, aggL_acc = 0;
    // Longitudinal (t = long_steps)
    double bg_act_0 = 0, bg_act_end = 0;
    double bg_amp_0 = 0, bg_amp_end = 0, bg_amp_std_end = 0;
    double kuramoto_0 = 0, kuramoto_end = 0;
    double cycles_end = 0;
    double mean_a2d = 0, mean_d2a = 0;
    double local_corr_end = 0;
    // Late responsiveness
    double late_mar30 = 0, late_mar60 = 0, late_ratio = 0;
    // Recovery, alternating, burst
    double recov_c0 = 0, recov_c1 = 0, recov_c2 = 0, recov_max_r = 0, recov_btw500 = 0;
    double alt_mar30 = 0, burst_mar30 = 0, burst_max_r = 0;
    // History & directional cuts
    double h_bg_intact = 0, h_rec_intact = 0;
    double h_bg_cut_b2r = 0, h_rec_cut_b2r = 0, mar30_cut_b2r = 0;
    double h_bg_cut_r2b = 0, h_rec_cut_r2b = 0, mar30_cut_r2b = 0;
    double h_bg_static = 0, h_rec_static = 0, mar30_static = 0;
    double h_bg_passm = 0, h_rec_passm = 0;
    double h_bg_shuf = 0, h_rec_shuf = 0;
    // C3 robustness
    double c3_coeff50_mar30 = 0, c3_role25_mar30 = 0, c3_br10_mar30 = 0, c3_br25_mar30 = 0;
    double wall_sec = 0;
};

FullCandidateSummary evaluate_candidate(const Wp03LawConfig& cfg, uint32_t N,
                                        const std::vector<uint64_t>& seeds,
                                        uint32_t num_threads, uint32_t long_steps = 2000,
                                        bool full_cuts = true, bool full_c3 = true,
                                        Watchdog* wd = nullptr) {
    double t0 = now_sec();
    FullCandidateSummary s;
    s.cfg = cfg;
    int n = 0;
    std::vector<CueEvalBlock> early_blocks;
    for (uint64_t sd : seeds) {
        if (wd && !wd->check()) { s.all_valid = false; break; }
        auto lr = run_wp03_longitudinal(N, 8, 16, cfg, sd, num_threads, long_steps, 200, true, wd);
        if (!lr.finite_ok || !lr.early_cue.all_dose_balanced || !lr.late_cue.all_dose_balanced) {
            s.all_valid = false;
        }
        early_blocks.push_back(lr.early_cue);
        s.mar30 += lr.early_cue.mar_30;
        s.mar60 += lr.early_cue.mar_60;
        s.btw120 += lr.early_cue.btw_120;
        s.btw240 += lr.early_cue.btw_240;
        s.jit30 += lr.early_cue.jit_30;
        s.nuis30 += lr.early_cue.nuis_30;

        if (!lr.cps.empty()) {
            s.bg_act_0 += lr.cps.front().bg.act_frac;
            s.bg_amp_0 += lr.cps.front().bg.mean_amp;
            s.kuramoto_0 += lr.cps.front().bg.kuramoto_R;
            s.bg_act_end += lr.cps.back().bg.act_frac;
            s.bg_amp_end += lr.cps.back().bg.mean_amp;
            s.bg_amp_std_end += lr.cps.back().bg.std_amp;
            s.kuramoto_end += lr.cps.back().bg.kuramoto_R;
            s.cycles_end += lr.cps.back().mean_cycles;
            s.local_corr_end += lr.cps.back().bg.local_corr;
            double a2d = 0, d2a = 0; int tc = 0;
            for (size_t k = 1; k < lr.cps.size(); ++k) { a2d += lr.cps[k].a2d_frac; d2a += lr.cps[k].d2a_frac; ++tc; }
            if (tc > 0) { s.mean_a2d += a2d / tc; s.mean_d2a += d2a / tc; }
        }
        s.late_mar30 += lr.late_cue.mar_30;
        s.late_mar60 += lr.late_cue.mar_60;
        s.recov_c0 += lr.recov_c0_r0;
        s.recov_c1 += lr.recov_c1_r1;
        s.recov_c2 += lr.recov_c2_r2;
        s.recov_max_r += lr.recov_max_r;
        s.recov_btw500 += lr.recov_btw_500;
        s.alt_mar30 += lr.alt_mar30;
        s.burst_mar30 += lr.burst_recov_mar30;
        s.burst_max_r += lr.burst_recov_max_r;
        s.h_bg_intact += lr.hist_intact.hist_2x2_bg;
        s.h_rec_intact += lr.hist_intact.hist_2x2_rec;

        if (full_cuts) {
            auto g = build_wp02_graph(N, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, sd);
            Wp02State base; base.init(g, sd);
            for (uint32_t t = 0; t < 80; ++t) step_wp03(g, base, cfg, num_threads);
            float tonic = static_cast<float>(compute_bg_stats(g, base).mean_amp);

            auto c_b2r = eval_cues_from_checkpoint(g, base, cfg, num_threads, Wp03Intervention::CUT_BG_TO_REC, tonic, 60, false, wd);
            auto h_b2r = eval_history_2x2(g, base, cfg, num_threads, Wp03Intervention::CUT_BG_TO_REC, tonic, sd);
            s.mar30_cut_b2r += c_b2r.mar_30; s.h_bg_cut_b2r += h_b2r.hist_2x2_bg; s.h_rec_cut_b2r += h_b2r.hist_2x2_rec;

            auto c_r2b = eval_cues_from_checkpoint(g, base, cfg, num_threads, Wp03Intervention::CUT_REC_TO_BG, tonic, 60, false, wd);
            auto h_r2b = eval_history_2x2(g, base, cfg, num_threads, Wp03Intervention::CUT_REC_TO_BG, tonic, sd);
            s.mar30_cut_r2b += c_r2b.mar_30; s.h_bg_cut_r2b += h_r2b.hist_2x2_bg; s.h_rec_cut_r2b += h_r2b.hist_2x2_rec;

            auto c_st = eval_cues_from_checkpoint(g, base, cfg, num_threads, Wp03Intervention::STATIC_BG_GAIN, tonic, 60, false, wd);
            auto h_st = eval_history_2x2(g, base, cfg, num_threads, Wp03Intervention::STATIC_BG_GAIN, tonic, sd);
            s.mar30_static += c_st.mar_30; s.h_bg_static += h_st.hist_2x2_bg; s.h_rec_static += h_st.hist_2x2_rec;

            auto h_pm = eval_history_2x2(g, base, cfg, num_threads, Wp03Intervention::PASSIVE_M_ONLY, tonic, sd);
            s.h_bg_passm += h_pm.hist_2x2_bg; s.h_rec_passm += h_pm.hist_2x2_rec;

            auto h_sh = eval_history_2x2(g, base, cfg, num_threads, Wp03Intervention::PHASE_SHUFFLED_BG, tonic, sd);
            s.h_bg_shuf += h_sh.hist_2x2_bg; s.h_rec_shuf += h_sh.hist_2x2_rec;
        }

        if (full_c3) {
            auto run_c3 = [&](Wp02Arm arm, float rho) {
                auto gc = build_wp02_graph(N, 8, 16, arm, rho, sd);
                Wp02State stc; stc.init(gc, sd);
                for (uint32_t t = 0; t < 80; ++t) step_wp03(gc, stc, cfg, num_threads);
                float tc = static_cast<float>(compute_bg_stats(gc, stc).mean_amp);
                return eval_cues_from_checkpoint(gc, stc, cfg, num_threads, Wp03Intervention::NONE, tc, 30, false, wd).mar_30;
            };
            s.c3_coeff50_mar30 += run_c3(Wp02Arm::C3_COEFF_ONLY, 0.50f);
            s.c3_role25_mar30  += run_c3(Wp02Arm::C3_ROLE_ONLY, 0.25f);
            s.c3_br10_mar30    += run_c3(Wp02Arm::C3_BRIDGE_ONLY, 0.10f);
            s.c3_br25_mar30    += run_c3(Wp02Arm::C3_BRIDGE_ONLY, 0.25f);
        }
        ++n;
    }

    if (n > 0) {
        auto divn = [&](double& x) { x /= n; };
        divn(s.mar30); divn(s.mar60); divn(s.btw120); divn(s.btw240); divn(s.jit30); divn(s.nuis30);
        divn(s.bg_act_0); divn(s.bg_act_end); divn(s.bg_amp_0); divn(s.bg_amp_end); divn(s.bg_amp_std_end);
        divn(s.kuramoto_0); divn(s.kuramoto_end); divn(s.cycles_end); divn(s.mean_a2d); divn(s.mean_d2a); divn(s.local_corr_end);
        divn(s.late_mar30); divn(s.late_mar60);
        s.late_ratio = (std::abs(s.mar30) > 1e-6) ? (s.late_mar30 / s.mar30) : 0.0;
        divn(s.recov_c0); divn(s.recov_c1); divn(s.recov_c2); divn(s.recov_max_r); divn(s.recov_btw500);
        divn(s.alt_mar30); divn(s.burst_mar30); divn(s.burst_max_r);
        divn(s.h_bg_intact); divn(s.h_rec_intact);
        divn(s.h_bg_cut_b2r); divn(s.h_rec_cut_b2r); divn(s.mar30_cut_b2r);
        divn(s.h_bg_cut_r2b); divn(s.h_rec_cut_r2b); divn(s.mar30_cut_r2b);
        divn(s.h_bg_static); divn(s.h_rec_static); divn(s.mar30_static);
        divn(s.h_bg_passm); divn(s.h_rec_passm);
        divn(s.h_bg_shuf); divn(s.h_rec_shuf);
        divn(s.c3_coeff50_mar30); divn(s.c3_role25_mar30); divn(s.c3_br10_mar30); divn(s.c3_br25_mar30);

        // Leave-one-root-out or split decoder check on early_blocks
        if (early_blocks.size() >= 2) {
            int rok = 0, acok = 0, alok = 0, tot = 0;
            for (size_t i = 0; i < early_blocks.size(); ++i) {
                std::vector<CueEvalBlock> tr;
                for (size_t j = 0; j < early_blocks.size(); ++j) if (j != i) tr.push_back(early_blocks[j]);
                Wp03Decoder dec; dec.fit(tr, 0);
                dec.eval_variants(early_blocks[i], 0, true, rok, acok, alok, tot);
            }
            if (tot > 0) {
                s.reg_acc = static_cast<double>(rok) / tot;
                s.aggC_acc = static_cast<double>(acok) / tot;
                s.aggL_acc = static_cast<double>(alok) / tot;
            }
        }
    }
    s.wall_sec = now_sec() - t0;
    return s;
}

void print_summary(const FullCandidateSummary& s) {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n[" << s.cfg.version << "] valid=" << (s.all_valid ? "YES" : "NO")
              << " wall=" << std::setprecision(2) << s.wall_sec << "s\n" << std::setprecision(4);
    std::cout << "  Selectivity: mar30=" << s.mar30 << " mar60=" << s.mar60
              << " btw120=" << s.btw120 << " btw240=" << s.btw240
              << " (jit30=" << s.jit30 << " nuis30=" << s.nuis30 << ")\n";
    std::cout << "  VarAcc(LOO): reg=" << (s.reg_acc * 100.0) << "% aggC=" << (s.aggC_acc * 100.0)
              << "% aggL=" << (s.aggL_acc * 100.0) << "%\n";
    std::cout << "  Longitudinal: bg_act " << s.bg_act_0 << " -> " << s.bg_act_end
              << " | amp " << s.bg_amp_0 << " -> " << s.bg_amp_end << " (std=" << s.bg_amp_std_end << ")"
              << " | R " << s.kuramoto_0 << " -> " << s.kuramoto_end
              << " | cyc=" << std::setprecision(2) << s.cycles_end << std::setprecision(4)
              << " | a2d=" << s.mean_a2d << " d2a=" << s.mean_d2a << " corr=" << s.local_corr_end << "\n";
    std::cout << "  LateResp:    late_mar30=" << s.late_mar30 << " late_mar60=" << s.late_mar60
              << " ratio=" << s.late_ratio << "\n";
    std::cout << "  Recovery:    r(500)=[" << s.recov_c0 << ", " << s.recov_c1 << ", " << s.recov_c2
              << "] max_r=" << s.recov_max_r << " btw500=" << s.recov_btw500
              << " | alt_mar30=" << s.alt_mar30 << " | burst_mar30=" << s.burst_mar30
              << " (burst_max_r=" << s.burst_max_r << ")\n";
    std::cout << "  History/Mod: intact(bg=" << s.h_bg_intact << ", rec=" << s.h_rec_intact << ")"
              << " | cutB2R(bg=" << s.h_bg_cut_b2r << ", rec=" << s.h_rec_cut_b2r << ", m30=" << s.mar30_cut_b2r << ")"
              << " | cutR2B(bg=" << s.h_bg_cut_r2b << ", rec=" << s.h_rec_cut_r2b << ", m30=" << s.mar30_cut_r2b << ")\n";
    std::cout << "               static(bg=" << s.h_bg_static << ", rec=" << s.h_rec_static << ", m30=" << s.mar30_static << ")"
              << " | passM(bg=" << s.h_bg_passm << ", rec=" << s.h_rec_passm << ")"
              << " | shuf(bg=" << s.h_bg_shuf << ", rec=" << s.h_rec_shuf << ")\n";
    std::cout << "  Robustness:  coeff50=" << s.c3_coeff50_mar30 << " role25=" << s.c3_role25_mar30
              << " br10=" << s.c3_br10_mar30 << " br25=" << s.c3_br25_mar30 << "\n";
}

// ============================================================================
// Cycle 0: Full Baseline Diagnosis of WP02 C1
// ============================================================================
int run_diagnose_baseline(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 0: Full WP02 C1 Baseline Diagnosis (N=65536, seeds 2001,2002, 3000 steps) ===\n";
    auto cfg0 = wp02_exact_baseline_config();
    auto s = evaluate_candidate(cfg0, 65536, {2001ULL, 2002ULL}, num_threads, 3000, true, true);
    print_summary(s);

    // Also save detailed 3000-step trajectory on seed 2001
    auto lr = run_wp03_longitudinal(65536, 8, 16, cfg0, 2001ULL, num_threads, 3000, 150, false);
    std::ofstream ofs(out_dir + "/cycle0_baseline_diag.json");
    ofs << "{\n  \"config\": " << cfg_to_json(cfg0)
        << ",\n  \"N\": 65536,\n  \"seeds\": [2001, 2002],\n  \"long_steps\": 3000"
        << ",\n  \"mar30\": " << json_num(s.mar30) << ",\n  \"mar60\": " << json_num(s.mar60)
        << ",\n  \"btw120\": " << json_num(s.btw120) << ",\n  \"btw240\": " << json_num(s.btw240)
        << ",\n  \"var_reg_acc\": " << json_num(s.reg_acc) << ",\n  \"var_aggC_acc\": " << json_num(s.aggC_acc)
        << ",\n  \"var_aggL_acc\": " << json_num(s.aggL_acc)
        << ",\n  \"bg_act_0\": " << json_num(s.bg_act_0) << ",\n  \"bg_act_3000\": " << json_num(s.bg_act_end)
        << ",\n  \"kuramoto_0\": " << json_num(s.kuramoto_0) << ",\n  \"kuramoto_3000\": " << json_num(s.kuramoto_end)
        << ",\n  \"late_mar30\": " << json_num(s.late_mar30) << ",\n  \"late_ratio\": " << json_num(s.late_ratio)
        << ",\n  \"recov_c0\": " << json_num(s.recov_c0) << ",\n  \"recov_c1\": " << json_num(s.recov_c1)
        << ",\n  \"recov_c2\": " << json_num(s.recov_c2) << ",\n  \"recov_max_r\": " << json_num(s.recov_max_r)
        << ",\n  \"alt_mar30\": " << json_num(s.alt_mar30) << ",\n  \"burst_mar30\": " << json_num(s.burst_mar30)
        << ",\n  \"h_bg_intact\": " << json_num(s.h_bg_intact) << ",\n  \"h_rec_intact\": " << json_num(s.h_rec_intact)
        << ",\n  \"h_rec_cut_b2r\": " << json_num(s.h_rec_cut_b2r) << ",\n  \"mar30_cut_b2r\": " << json_num(s.mar30_cut_b2r)
        << ",\n  \"h_rec_static\": " << json_num(s.h_rec_static) << ",\n  \"h_rec_passm\": " << json_num(s.h_rec_passm)
        << ",\n  \"c3_br25_mar30\": " << json_num(s.c3_br25_mar30)
        << ",\n  \"trajectory_seed2001\": [\n";
    for (size_t i = 0; i < lr.cps.size(); ++i) {
        const auto& cp = lr.cps[i];
        ofs << "    {\"t\":" << cp.t << ",\"act\":" << json_num(cp.bg.act_frac)
            << ",\"amp\":" << json_num(cp.bg.mean_amp) << ",\"std\":" << json_num(cp.bg.std_amp)
            << ",\"R\":" << json_num(cp.bg.kuramoto_R) << ",\"cyc\":" << json_num(cp.mean_cycles)
            << ",\"a2d\":" << json_num(cp.a2d_frac) << ",\"d2a\":" << json_num(cp.d2a_frac)
            << ",\"corr\":" << json_num(cp.bg.local_corr) << "}"
            << (i + 1 < lr.cps.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    return 0;
}

// ============================================================================
// Cycle 1: Background Local Homeostasis Individual Mechanism Ablations (16k)
// ============================================================================
int run_cycle1_bg_homeo(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 1: Background Local Homeostasis Mechanisms (N=16384, seeds 2001,2002, 3000 steps) ===\n";
    std::vector<Wp03LawConfig> cands;
    auto base = wp02_exact_baseline_config();

    // M0: Baseline
    cands.push_back(base);

    // M1: Activity-dependent fatigue/recovery ONLY (3 settings)
    {
        auto c = base; c.version = "c1_fatigue_mild";
        c.bg_fatigue_rate = 0.004f; c.bg_fatigue_recov = 0.003f; c.bg_fatigue_gain = 0.25f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c1_fatigue_med";
        c.bg_fatigue_rate = 0.006f; c.bg_fatigue_recov = 0.004f; c.bg_fatigue_gain = 0.35f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c1_fatigue_turnover";
        c.bg_fatigue_rate = 0.008f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.45f;
        c.bg_dormant_boost = 0.12f;
        cands.push_back(c);
    }

    // M2: Local neighbor amplitude inhibition ONLY
    {
        auto c = base; c.version = "c1_amp_inh_mild";
        c.bg_amp_inh = 0.12f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c1_amp_inh_strong";
        c.bg_amp_inh = 0.24f;
        cands.push_back(c);
    }

    // M3: Sakaguchi-Kuramoto phase frustration ONLY (anti-synchronization)
    {
        auto c = base; c.version = "c1_frust_1.0";
        c.bg_phase_frust = 1.0f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c1_frust_1.45";
        c.bg_phase_frust = 1.45f;
        cands.push_back(c);
    }

    // M4: Reduced bg_diff + phase frustration + fatigue (combination preview)
    {
        auto c = base; c.version = "c1_combo_fat_frust";
        c.bg_fatigue_rate = 0.006f; c.bg_fatigue_recov = 0.004f; c.bg_fatigue_gain = 0.38f;
        c.bg_dormant_boost = 0.14f;
        c.bg_phase_frust = 1.20f;
        c.bg_amp_inh = 0.08f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c1_combo_fat_ampinh";
        c.bg_fatigue_rate = 0.007f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.42f;
        c.bg_dormant_boost = 0.18f;
        c.bg_amp_inh = 0.12f;
        c.bg_phase_frust = 1.35f;
        cands.push_back(c);
    }

    std::ofstream ofs(out_dir + "/cycle1_bg_homeo.jsonl");
    for (const auto& c : cands) {
        auto s = evaluate_candidate(c, 16384, {2001ULL, 2002ULL}, num_threads, 3000, false, false);
        print_summary(s);
        ofs << "{\"version\":\"" << c.version << "\",\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"late_mar30\":" << json_num(s.late_mar30) << ",\"late_ratio\":" << json_num(s.late_ratio)
            << ",\"bg_act_0\":" << json_num(s.bg_act_0) << ",\"bg_act_3000\":" << json_num(s.bg_act_end)
            << ",\"R_3000\":" << json_num(s.kuramoto_end) << ",\"cyc\":" << json_num(s.cycles_end)
            << ",\"a2d\":" << json_num(s.mean_a2d) << ",\"d2a\":" << json_num(s.mean_d2a)
            << ",\"corr\":" << json_num(s.local_corr_end) << ",\"h_bg\":" << json_num(s.h_bg_intact) << "}\n";
    }
    return 0;
}

// ============================================================================
// Cycle 2: Active<->Dormant Turnover (crossing Hopf saddle-node) + Recipient Recovery
// ============================================================================
int run_cycle2_turnover_and_recovery(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 2: Active<->Dormant Turnover & Recipient Recovery (N=16384, seeds 2001,2002, 3000 steps) ===\n";
    std::vector<Wp03LawConfig> cands;
    auto base = wp02_exact_baseline_config();

    // Part A: Background homeostasis with genuine active<->dormant cycling (mu crosses -0.2894)
    {
        auto c = base; c.version = "c2_bg_ampinh_frust";
        c.bg_amp_inh = 0.14f; c.bg_phase_frust = 0.85f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c2_bg_turnover_A";
        c.bg_fatigue_rate = 0.014f; c.bg_fatigue_recov = 0.008f; c.bg_fatigue_gain = 0.58f;
        c.bg_amp_inh = 0.10f; c.bg_dormant_boost = 0.12f; c.bg_phase_frust = 0.80f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c2_bg_turnover_B";
        c.bg_fatigue_rate = 0.018f; c.bg_fatigue_recov = 0.010f; c.bg_fatigue_gain = 0.65f;
        c.bg_amp_inh = 0.08f; c.bg_dormant_boost = 0.16f; c.bg_phase_frust = 0.90f;
        cands.push_back(c);
    }

    // Part B: Recipient slow fatigue/recovery ONLY (on top of stable bg c2_bg_ampinh_frust)
    Wp03LawConfig bg_stable = base;
    bg_stable.bg_amp_inh = 0.14f; bg_stable.bg_phase_frust = 0.85f;

    {
        auto c = bg_stable; c.version = "c2_rec_fat_mild";
        c.rec_fatigue_rate = 0.018f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_gain = 1.8f;
        cands.push_back(c);
    }
    {
        auto c = bg_stable; c.version = "c2_rec_fat_med";
        c.rec_fatigue_rate = 0.022f; c.rec_fatigue_recov = 0.012f; c.rec_fatigue_gain = 2.4f;
        cands.push_back(c);
    }
    {
        auto c = bg_stable; c.version = "c2_rec_fat_strong";
        c.rec_fatigue_rate = 0.028f; c.rec_fatigue_recov = 0.015f; c.rec_fatigue_gain = 3.0f;
        cands.push_back(c);
    }
    {
        auto c = bg_stable; c.version = "c2_rec_fat_fast_recov";
        c.rec_fatigue_rate = 0.025f; c.rec_fatigue_recov = 0.020f; c.rec_fatigue_gain = 2.8f;
        c.rec_m_decay = 0.980f;
        cands.push_back(c);
    }
    // Part C: Combined active<->dormant bg turnover + recipient recovery
    {
        auto c = base; c.version = "c2_combined_turnover_rec";
        c.bg_fatigue_rate = 0.016f; c.bg_fatigue_recov = 0.009f; c.bg_fatigue_gain = 0.62f;
        c.bg_amp_inh = 0.10f; c.bg_dormant_boost = 0.15f; c.bg_phase_frust = 0.85f;
        c.rec_fatigue_rate = 0.024f; c.rec_fatigue_recov = 0.015f; c.rec_fatigue_gain = 2.6f;
        c.rec_m_decay = 0.982f;
        cands.push_back(c);
    }

    std::ofstream ofs(out_dir + "/cycle2_turnover_recov.jsonl");
    for (const auto& c : cands) {
        auto s = evaluate_candidate(c, 16384, {2001ULL, 2002ULL}, num_threads, 3000, false, false);
        print_summary(s);
        ofs << "{\"version\":\"" << c.version << "\",\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"btw120\":" << json_num(s.btw120) << ",\"btw240\":" << json_num(s.btw240)
            << ",\"reg_acc\":" << json_num(s.reg_acc) << ",\"aggL_acc\":" << json_num(s.aggL_acc)
            << ",\"bg_act_3000\":" << json_num(s.bg_act_end) << ",\"R_3000\":" << json_num(s.kuramoto_end)
            << ",\"a2d\":" << json_num(s.mean_a2d) << ",\"d2a\":" << json_num(s.mean_d2a)
            << ",\"late_mar30\":" << json_num(s.late_mar30) << ",\"recov_max_r\":" << json_num(s.recov_max_r)
            << ",\"alt_mar30\":" << json_num(s.alt_mar30) << ",\"burst_mar30\":" << json_num(s.burst_mar30)
            << ",\"h_bg\":" << json_num(s.h_bg_intact) << ",\"h_rec\":" << json_num(s.h_rec_intact) << "}\n";
    }
    return 0;
}

// ============================================================================
// Cycle 3: Reciprocal Modulation (B->R receptivity/threshold/competition) & Bridge Robustness
// ============================================================================
int run_cycle3_modulation_and_bridges(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 3: Reciprocal Modulation & Bridge Robustness (N=16384, seeds 2001,2002, 2000 steps) ===\n";
    std::vector<Wp03LawConfig> cands;
    // Start from stable bg + recipient recovery scaffold (will tune exact values after cycle2)
    auto base = wp02_exact_baseline_config();
    base.bg_amp_inh = 0.14f; base.bg_phase_frust = 0.85f;
    base.rec_fatigue_rate = 0.024f; base.rec_fatigue_recov = 0.015f; base.rec_fatigue_gain = 2.6f;
    base.rec_m_decay = 0.982f;
    base.version = "c3_scaffold";
    cands.push_back(base);

    // M1: Modulation of receptivity (coinc gain)
    {
        auto c = base; c.version = "c3_mod_coinc";
        c.bg_mod_coinc_gain = 1.2f;
        cands.push_back(c);
    }
    // M2: Modulation of threshold (th shift)
    {
        auto c = base; c.version = "c3_mod_th";
        c.bg_mod_th_shift = 0.08f;
        cands.push_back(c);
    }
    // M3: Modulation of lateral competition (lat_inh gain)
    {
        auto c = base; c.version = "c3_mod_lat";
        c.bg_mod_lat_gain = 1.5f;
        cands.push_back(c);
    }
    // M4: Oscillatory coherence -> receptivity + recipient kick to bg
    {
        auto c = base; c.version = "c3_mod_osc_kick";
        c.bg_osc_to_rec = 0.45f;
        c.rec_to_bg_kick = 0.25f;
        cands.push_back(c);
    }
    // M5: Combined modulation redistribution
    {
        auto c = base; c.version = "c3_mod_combo";
        c.bg_mod_coinc_gain = 0.8f;
        c.bg_mod_th_shift = 0.06f;
        c.bg_mod_lat_gain = 1.2f;
        c.bg_osc_to_rec = 0.35f;
        c.rec_to_bg_kick = 0.20f;
        cands.push_back(c);
    }
    // M6: Local state-based receptive gate for bridge robustness
    {
        auto c = base; c.version = "c3_sens_gate_0.4";
        c.sens_receptive_gate = 0.4f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c3_sens_gate_1.0";
        c.sens_receptive_gate = 1.0f;
        cands.push_back(c);
    }

    std::ofstream ofs(out_dir + "/cycle3_mod_bridge.jsonl");
    for (const auto& c : cands) {
        auto s = evaluate_candidate(c, 16384, {2001ULL, 2002ULL}, num_threads, 2000, true, true);
        print_summary(s);
        ofs << "{\"version\":\"" << c.version << "\",\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"btw240\":" << json_num(s.btw240) << ",\"reg_acc\":" << json_num(s.reg_acc)
            << ",\"recov_max_r\":" << json_num(s.recov_max_r) << ",\"alt_mar30\":" << json_num(s.alt_mar30)
            << ",\"h_bg_int\":" << json_num(s.h_bg_intact) << ",\"h_rec_int\":" << json_num(s.h_rec_intact)
            << ",\"h_rec_cutB2R\":" << json_num(s.h_rec_cut_b2r) << ",\"m30_cutB2R\":" << json_num(s.mar30_cut_b2r)
            << ",\"h_rec_static\":" << json_num(s.h_rec_static) << ",\"h_rec_passM\":" << json_num(s.h_rec_passm)
            << ",\"br25\":" << json_num(s.c3_br25_mar30) << ",\"role25\":" << json_num(s.c3_role25_mar30) << "}\n";
    }
    return 0;
}

// ============================================================================
// Cycle 4: Refined Cooperative Fatigue + Bandpass Receptive Filter + Reciprocal Mod
// ============================================================================
int run_cycle4_refined_combo(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 4: Refined Quadratic Fatigue + Bandpass Gate + Modulation (N=16384, seeds 2001,2002, 3000 steps) ===\n";
    std::vector<Wp03LawConfig> cands;
    auto base = wp02_exact_baseline_config();
    base.bg_amp_inh = 0.14f;
    base.bg_phase_frust = 0.85f;

    // 1. Quadratic recipient fatigue sweep (preserve mar30 >= 0.105 while achieving r(500) == 0!)
    {
        auto c = base; c.version = "c4_qfat_A";
        c.rec_fatigue_rate = 0.022f; c.rec_fatigue_recov = 0.008f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.2f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c4_qfat_B";
        c.rec_fatigue_rate = 0.026f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.8f;
        cands.push_back(c);
    }
    {
        auto c = base; c.version = "c4_qfat_C";
        c.rec_fatigue_rate = 0.030f; c.rec_fatigue_recov = 0.012f; c.rec_fatigue_th = 0.26f; c.rec_fatigue_gain = 4.2f;
        cands.push_back(c);
    }

    // 2. Add bandpass receptive gate ONLY on top of qfat_B
    {
        auto c = base; c.version = "c4_qfatB_bandpass";
        c.rec_fatigue_rate = 0.026f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.8f;
        c.sens_receptive_gate = 1.0f;
        cands.push_back(c);
    }

    // 3. Add B->R threshold modulation + bandpass gate
    {
        auto c = base; c.version = "c4_qfatB_bp_modth";
        c.rec_fatigue_rate = 0.026f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.8f;
        c.sens_receptive_gate = 1.0f;
        c.bg_mod_th_shift = 0.07f;
        cands.push_back(c);
    }

    // 4. Add mild background fatigue for higher active<->dormant turnover + bandpass + modth
    {
        auto c = base; c.version = "c4_full_v1";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.026f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.8f;
        c.sens_receptive_gate = 1.0f;
        c.bg_mod_th_shift = 0.07f;
        c.bg_to_rec = 0.42f;
        cands.push_back(c);
    }

    // 5. Stronger B->R + oscillatory coupling + rec_to_bg_kick
    {
        auto c = base; c.version = "c4_full_v2_osc";
        c.bg_amp_inh = 0.12f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.004f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.16f;
        c.rec_fatigue_rate = 0.026f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.8f;
        c.sens_receptive_gate = 1.0f;
        c.bg_mod_th_shift = 0.07f;
        c.bg_to_rec = 0.45f;
        c.bg_osc_to_rec = 0.12f;
        c.rec_to_bg_kick = 0.18f;
        cands.push_back(c);
    }

    std::ofstream ofs(out_dir + "/cycle4_refined.jsonl");
    for (const auto& c : cands) {
        auto s = evaluate_candidate(c, 16384, {2001ULL, 2002ULL}, num_threads, 3000, true, true);
        print_summary(s);
        ofs << "{\"version\":\"" << c.version << "\",\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"btw120\":" << json_num(s.btw120) << ",\"btw240\":" << json_num(s.btw240)
            << ",\"reg_acc\":" << json_num(s.reg_acc) << ",\"aggL_acc\":" << json_num(s.aggL_acc)
            << ",\"bg_act_3000\":" << json_num(s.bg_act_end) << ",\"R_3000\":" << json_num(s.kuramoto_end)
            << ",\"a2d\":" << json_num(s.mean_a2d) << ",\"d2a\":" << json_num(s.mean_d2a)
            << ",\"late_mar30\":" << json_num(s.late_mar30) << ",\"late_ratio\":" << json_num(s.late_ratio)
            << ",\"recov_max_r\":" << json_num(s.recov_max_r)
            << ",\"alt_mar30\":" << json_num(s.alt_mar30) << ",\"burst_mar30\":" << json_num(s.burst_mar30)
            << ",\"h_bg_int\":" << json_num(s.h_bg_intact) << ",\"h_rec_int\":" << json_num(s.h_rec_intact)
            << ",\"h_rec_cutB2R\":" << json_num(s.h_rec_cut_b2r) << ",\"m30_cutB2R\":" << json_num(s.mar30_cut_b2r)
            << ",\"h_rec_static\":" << json_num(s.h_rec_static) << ",\"br25\":" << json_num(s.c3_br25_mar30)
            << ",\"role25\":" << json_num(s.c3_role25_mar30) << ",\"coeff50\":" << json_num(s.c3_coeff50_mar30) << "}\n";
    }
    return 0;
}

// ============================================================================
// Cycle 5: Clean Pareto Candidates + Delayed B->R Causal Check + 65k 4-Root Discovery Validation
// ============================================================================
int run_cycle5_pareto_discovery(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 5: Clean Pareto Candidates (16k scout -> 65k 4-root discovery 2001..2004) ===\n";
    auto base = wp02_exact_baseline_config();

    std::vector<Wp03LawConfig> cands;
    // P1: Clean Homeostatic Medium (bg_amp_inh + bg_phase_frust + mild bg_fatigue + quadratic rec_fatigue)
    {
        auto c = base; c.version = "wp03_P1_homeo_clean";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.026f; c.rec_fatigue_recov = 0.010f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.8f;
        cands.push_back(c);
    }
    // P2: Enhanced B->R coupling (stronger bg_to_rec + slightly tuned rec_gain/div_norm to beat baseline mar30 AND cutB2R drop)
    {
        auto c = base; c.version = "wp03_P2_recip_strong";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.028f; c.rec_fatigue_recov = 0.011f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 4.0f;
        c.bg_to_rec = 0.52f;
        c.rec_gain = 2.45f; // shift more maintenance weight onto B->R modulation!
        cands.push_back(c);
    }
    // P3: Strong B->R + oscillatory coupling + rec_to_bg_kick (tests dynamic oscillator vs passive m!)
    {
        auto c = base; c.version = "wp03_P3_recip_osc";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.028f; c.rec_fatigue_recov = 0.011f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 4.0f;
        c.bg_to_rec = 0.50f;
        c.rec_gain = 2.42f;
        c.bg_osc_to_rec = 0.15f;
        c.rec_to_bg_kick = 0.15f;
        cands.push_back(c);
    }
    // P4: Faster recovery + high B->R + slower bg_m_decay (maximizes delayed B->R memory reawakening!)
    {
        auto c = base; c.version = "wp03_P4_reawaken";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.032f; c.rec_fatigue_recov = 0.012f; c.rec_fatigue_th = 0.22f; c.rec_fatigue_gain = 4.2f;
        c.bg_to_rec = 0.55f;
        c.rec_gain = 2.42f;
        c.bg_m_decay = 0.990f; // slightly longer background modulatory trace
        cands.push_back(c);
    }
    // P5: Coefficient-only tuning control (NO new WP03 homeostasis equations, just rec_gain/rec_inh/bg_to_rec)
    {
        auto c = base; c.version = "wp03_ctrl_coeff_only";
        c.rec_gain = 2.35f; c.rec_inh = 0.85f; c.bg_to_rec = 0.50f;
        cands.push_back(c);
    }

    // Scout all 5 on 16k (seeds 2001, 2002) + delayed history check on seed 2001
    std::ofstream ofs(out_dir + "/cycle5_pareto.jsonl");
    for (const auto& c : cands) {
        auto s = evaluate_candidate(c, 16384, {2001ULL, 2002ULL}, num_threads, 3000, true, true);
        print_summary(s);

        // Delayed post-recovery B->R causal check (t_probe = 180) on seed 2001
        auto g = build_wp02_graph(16384, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 2001ULL);
        Wp02State st0; st0.init(g, 2001ULL);
        for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st0, c, num_threads);
        float tonic = static_cast<float>(compute_bg_stats(g, st0).mean_amp);
        auto hd_int = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::NONE, tonic, 2001ULL, true);
        auto hd_b2r = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::CUT_BG_TO_REC, tonic, 2001ULL, true);
        auto hd_st  = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::STATIC_BG_GAIN, tonic, 2001ULL, true);
        auto hd_pm  = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::PASSIVE_M_ONLY, tonic, 2001ULL, true);
        std::cout << "  Delayed(t=180) rec: intact=" << hd_int.hist_del_rec
                  << " cutB2R=" << hd_b2r.hist_del_rec
                  << " static=" << hd_st.hist_del_rec
                  << " passM=" << hd_pm.hist_del_rec << "\n";

        ofs << "{\"version\":\"" << c.version << "\",\"N\":16384,\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"btw120\":" << json_num(s.btw120) << ",\"btw240\":" << json_num(s.btw240)
            << ",\"reg_acc\":" << json_num(s.reg_acc) << ",\"aggL_acc\":" << json_num(s.aggL_acc)
            << ",\"bg_act_3000\":" << json_num(s.bg_act_end) << ",\"R_3000\":" << json_num(s.kuramoto_end)
            << ",\"a2d\":" << json_num(s.mean_a2d) << ",\"d2a\":" << json_num(s.mean_d2a)
            << ",\"late_mar30\":" << json_num(s.late_mar30) << ",\"late_ratio\":" << json_num(s.late_ratio)
            << ",\"recov_max_r\":" << json_num(s.recov_max_r)
            << ",\"alt_mar30\":" << json_num(s.alt_mar30) << ",\"burst_mar30\":" << json_num(s.burst_mar30)
            << ",\"h_bg_int\":" << json_num(s.h_bg_intact) << ",\"h_rec_int\":" << json_num(s.h_rec_intact)
            << ",\"m30_cutB2R\":" << json_num(s.mar30_cut_b2r) << ",\"m30_static\":" << json_num(s.mar30_static)
            << ",\"h_del_int\":" << json_num(hd_int.hist_del_rec) << ",\"h_del_cutB2R\":" << json_num(hd_b2r.hist_del_rec)
            << ",\"h_del_static\":" << json_num(hd_st.hist_del_rec) << ",\"h_del_passM\":" << json_num(hd_pm.hist_del_rec)
            << ",\"br25\":" << json_num(s.c3_br25_mar30) << ",\"role25\":" << json_num(s.c3_role25_mar30)
            << ",\"coeff50\":" << json_num(s.c3_coeff50_mar30) << "}\n";
    }

    // Confirm top 2 (P2 & P4) vs WP02 baseline on 65k 4-root discovery panel (2001..2004)!
    std::cout << "\n=== Cycle 5B: 65k 4-Root Discovery Validation (seeds 2001..2004, 3000 steps) ===\n";
    for (const auto& c : std::vector<Wp03LawConfig>{base, cands[1], cands[3]}) {
        auto s = evaluate_candidate(c, 65536, {2001ULL, 2002ULL, 2003ULL, 2004ULL}, num_threads, 3000, true, true);
        print_summary(s);
        ofs << "{\"version\":\"" << c.version << "\",\"N\":65536,\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"btw120\":" << json_num(s.btw120) << ",\"btw240\":" << json_num(s.btw240)
            << ",\"reg_acc\":" << json_num(s.reg_acc) << ",\"aggL_acc\":" << json_num(s.aggL_acc)
            << ",\"bg_act_3000\":" << json_num(s.bg_act_end) << ",\"R_3000\":" << json_num(s.kuramoto_end)
            << ",\"a2d\":" << json_num(s.mean_a2d) << ",\"d2a\":" << json_num(s.mean_d2a)
            << ",\"late_mar30\":" << json_num(s.late_mar30) << ",\"late_ratio\":" << json_num(s.late_ratio)
            << ",\"recov_max_r\":" << json_num(s.recov_max_r)
            << ",\"alt_mar30\":" << json_num(s.alt_mar30) << ",\"burst_mar30\":" << json_num(s.burst_mar30)
            << ",\"h_bg_int\":" << json_num(s.h_bg_intact) << ",\"h_rec_int\":" << json_num(s.h_rec_intact)
            << ",\"m30_cutB2R\":" << json_num(s.mar30_cut_b2r) << ",\"m30_static\":" << json_num(s.mar30_static)
            << ",\"br25\":" << json_num(s.c3_br25_mar30) << ",\"role25\":" << json_num(s.c3_role25_mar30)
            << ",\"coeff50\":" << json_num(s.c3_coeff50_mar30) << "}\n";
    }
    return 0;
}

// ============================================================================
// Cycle 6: Hybrid Pareto Selection on 65k Discovery Panel (seeds 2001..2004)
// ============================================================================
int run_cycle6_hybrid_selection(uint32_t num_threads, const std::string& out_dir) {
    std::cout << "=== Cycle 6: Hybrid Pareto Selection (N=65536, seeds 2001..2004, 3000 steps) ===\n";
    auto base = wp02_exact_baseline_config();
    std::vector<Wp03LawConfig> cands;

    // H1: P1_homeo_clean (with slower bg_m_decay=0.990)
    {
        auto c = base; c.version = "wp03_H1_clean_m990";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.028f; c.rec_fatigue_recov = 0.011f; c.rec_fatigue_th = 0.23f; c.rec_fatigue_gain = 3.9f;
        c.bg_m_decay = 0.990f;
        cands.push_back(c);
    }
    // H2: Balanced hybrid (rec_gain=2.55, bg_to_rec=0.45, bg_m_decay=0.990)
    {
        auto c = base; c.version = "wp03_H2_balanced";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.030f; c.rec_fatigue_recov = 0.011f; c.rec_fatigue_th = 0.23f; c.rec_fatigue_gain = 4.0f;
        c.bg_to_rec = 0.45f;
        c.rec_gain = 2.55f;
        c.bg_m_decay = 0.990f;
        cands.push_back(c);
    }
    // H3: High-selectivity + high-bridge-robustness hybrid (rec_gain=2.58, bg_to_rec=0.42, bg_m_decay=0.990)
    {
        auto c = base; c.version = "wp03_H3_highsel";
        c.bg_amp_inh = 0.11f; c.bg_phase_frust = 0.85f;
        c.bg_fatigue_rate = 0.005f; c.bg_fatigue_recov = 0.005f; c.bg_fatigue_gain = 0.20f;
        c.rec_fatigue_rate = 0.028f; c.rec_fatigue_recov = 0.011f; c.rec_fatigue_th = 0.24f; c.rec_fatigue_gain = 3.9f;
        c.bg_to_rec = 0.42f;
        c.rec_gain = 2.58f;
        c.bg_m_decay = 0.990f;
        cands.push_back(c);
    }

    std::ofstream ofs(out_dir + "/cycle6_hybrid.jsonl");
    for (const auto& c : cands) {
        auto s = evaluate_candidate(c, 65536, {2001ULL, 2002ULL, 2003ULL, 2004ULL}, num_threads, 3000, true, true);
        print_summary(s);

        auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, 2001ULL);
        Wp02State st0; st0.init(g, 2001ULL);
        for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st0, c, num_threads);
        float tonic = static_cast<float>(compute_bg_stats(g, st0).mean_amp);
        auto hd_int = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::NONE, tonic, 2001ULL, true);
        auto hd_b2r = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::CUT_BG_TO_REC, tonic, 2001ULL, true);
        auto hd_st  = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::STATIC_BG_GAIN, tonic, 2001ULL, true);
        auto hd_pm  = eval_history_2x2(g, st0, c, num_threads, Wp03Intervention::PASSIVE_M_ONLY, tonic, 2001ULL, true);
        std::cout << "  Delayed(t=180, 65k) rec: intact=" << hd_int.hist_del_rec
                  << " cutB2R=" << hd_b2r.hist_del_rec
                  << " static=" << hd_st.hist_del_rec
                  << " passM=" << hd_pm.hist_del_rec << "\n";

        ofs << "{\"version\":\"" << c.version << "\",\"N\":65536,\"valid\":" << (s.all_valid ? "true" : "false")
            << ",\"mar30\":" << json_num(s.mar30) << ",\"mar60\":" << json_num(s.mar60)
            << ",\"btw120\":" << json_num(s.btw120) << ",\"btw240\":" << json_num(s.btw240)
            << ",\"reg_acc\":" << json_num(s.reg_acc) << ",\"aggL_acc\":" << json_num(s.aggL_acc)
            << ",\"bg_act_3000\":" << json_num(s.bg_act_end) << ",\"R_3000\":" << json_num(s.kuramoto_end)
            << ",\"a2d\":" << json_num(s.mean_a2d) << ",\"d2a\":" << json_num(s.mean_d2a)
            << ",\"late_mar30\":" << json_num(s.late_mar30) << ",\"late_ratio\":" << json_num(s.late_ratio)
            << ",\"recov_max_r\":" << json_num(s.recov_max_r)
            << ",\"alt_mar30\":" << json_num(s.alt_mar30) << ",\"burst_mar30\":" << json_num(s.burst_mar30)
            << ",\"h_bg_int\":" << json_num(s.h_bg_intact) << ",\"m30_cutB2R\":" << json_num(s.mar30_cut_b2r)
            << ",\"m30_static\":" << json_num(s.mar30_static)
            << ",\"h_del_int\":" << json_num(hd_int.hist_del_rec) << ",\"h_del_cutB2R\":" << json_num(hd_b2r.hist_del_rec)
            << ",\"h_del_static\":" << json_num(hd_st.hist_del_rec) << ",\"h_del_passM\":" << json_num(hd_pm.hist_del_rec)
            << ",\"br25\":" << json_num(s.c3_br25_mar30) << ",\"role25\":" << json_num(s.c3_role25_mar30)
            << ",\"coeff50\":" << json_num(s.c3_coeff50_mar30) << "}\n";
    }
    return 0;
}

// ============================================================================
// Sealed Independent Final Validation (65k x 4, 256k x 2, 1M x 2)
// Never tuned against! Freezes winner config + discovery-only decoder first.
// ============================================================================
Wp03LawConfig wp03_winner_H1() {
    auto c = wp02_exact_baseline_config();
    c.version = "wp03_H1_clean_m990";
    c.bg_amp_inh = 0.11f;
    c.bg_phase_frust = 0.85f;
    c.bg_fatigue_rate = 0.005f;
    c.bg_fatigue_recov = 0.005f;
    c.bg_fatigue_gain = 0.20f;
    c.rec_fatigue_rate = 0.028f;
    c.rec_fatigue_recov = 0.011f;
    c.rec_fatigue_th = 0.23f;
    c.rec_fatigue_gain = 3.9f;
    c.bg_m_decay = 0.990f;
    return c;
}

Wp03LawConfig wp03_pareto_H2() {
    auto c = wp03_winner_H1();
    c.version = "wp03_H2_balanced";
    c.rec_fatigue_rate = 0.030f;
    c.rec_fatigue_gain = 4.0f;
    c.bg_to_rec = 0.45f;
    c.rec_gain = 2.55f;
    return c;
}

template <size_t D>
std::string arr_json(const std::array<double, D>& a) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < D; ++i) os << (i ? "," : "") << json_num(a[i]);
    os << "]";
    return os.str();
}

int run_sealed_final_validation(uint32_t num_threads, const std::string& out_dir) {
    double t_start = now_sec();
    auto mem0 = query_memory();
    Watchdog wd;
    wd.start_sec = t_start;
    wd.deadline_sec = t_start + 1500.0; // 25 min safety cap for validation run
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    wd.baseline_swap_bytes = mem0.swap_used_bytes;

    auto base = wp02_exact_baseline_config();
    auto win  = wp03_winner_H1();
    auto par2 = wp03_pareto_H2();

    // 1. Persist frozen winner & Pareto configs BEFORE any holdout evaluation
    {
        std::ofstream cf(out_dir + "/wp03_winner_config.json");
        cf << "{\n  \"frozen_before_holdout\": true,\n"
           << "  \"baseline\": " << cfg_to_json(base) << ",\n"
           << "  \"primary_winner\": " << cfg_to_json(win) << ",\n"
           << "  \"pareto_archive\": [" << cfg_to_json(par2) << "]\n}\n";
    }

    // 2. Fit & persist discovery-only frozen decoders strictly on 65k seeds 2001..2004
    auto fit_disc_decoder = [&](const Wp03LawConfig& cfg) {
        std::vector<CueEvalBlock> blks;
        for (uint64_t ds : {2001ULL, 2002ULL, 2003ULL, 2004ULL}) {
            auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, ds);
            Wp02State st; st.init(g, ds);
            for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st, cfg, num_threads);
            float tonic = static_cast<float>(compute_bg_stats(g, st).mean_amp);
            blks.push_back(eval_cues_from_checkpoint(g, st, cfg, num_threads, Wp03Intervention::NONE, tonic, 60, false, &wd));
        }
        Wp03Decoder dec;
        dec.fit(blks, 0);
        return dec;
    };

    std::cout << "=== Step 1: Fitting discovery-only frozen decoders (65k seeds 2001..2004) ===\n";
    auto dec_base = fit_disc_decoder(base);
    auto dec_win  = fit_disc_decoder(win);
    auto dec_par2 = fit_disc_decoder(par2);

    auto write_dec = [](std::ofstream& os, const Wp03Decoder& d) {
        os << "{\"r_mu\":" << arr_json(d.r_mu) << ",\"r_sd\":" << arr_json(d.r_sd)
           << ",\"r_cent\":[" << arr_json(d.r_cent[0]) << "," << arr_json(d.r_cent[1]) << "," << arr_json(d.r_cent[2]) << "]"
           << ",\"a_mu\":" << arr_json(d.a_mu) << ",\"a_sd\":" << arr_json(d.a_sd)
           << ",\"a_cent\":[" << arr_json(d.a_cent[0]) << "," << arr_json(d.a_cent[1]) << "," << arr_json(d.a_cent[2]) << "]}";
    };
    {
        std::ofstream df(out_dir + "/wp03_frozen_decoder.json");
        df << "{\n  \"fit_seeds\": [2001, 2002, 2003, 2004],\n  \"fit_N\": 65536,\n  \"persisted_before_holdout\": true,\n"
           << "  \"baseline_dec30\": "; write_dec(df, dec_base); df << ",\n"
           << "  \"winner_H1_dec30\": "; write_dec(df, dec_win); df << "\n}\n";
    }

    std::ofstream trace(out_dir + "/wp03_final_validation_trace.jsonl");
    std::vector<std::string> summary_rows;

    auto eval_scale = [&](const std::string& label, const Wp03LawConfig& cfg, const Wp03Decoder& dec,
                          uint32_t N, const std::vector<uint64_t>& seeds, uint32_t long_steps, bool do_c3) {
        std::cout << "\n--- Sealed Holdout: " << label << " (N=" << N << ", " << seeds.size()
                  << " roots, long_steps=" << long_steps << ") ---\n";
        double mar30 = 0, mar60 = 0, btw120 = 0, btw240 = 0;
        double late_mar30 = 0, late_mar60 = 0;
        double bg_act0 = 0, bg_actE = 0, ampE = 0, stdE = 0, R0 = 0, RE = 0, cycE = 0, a2d = 0, d2a = 0, corrE = 0;
        double recov_max = 0, alt_m30 = 0, burst_m30 = 0;
        double h_bg_int = 0, h_rec_int = 0, h_bg_r2b = 0, h_rec_b2r = 0, m30_b2r = 0, m30_st = 0;
        double hd_int = 0, hd_b2r = 0, hd_st = 0, hd_pm = 0, hd_sh = 0;
        double br10 = 0, br25 = 0, role25 = 0, coeff50 = 0;
        int e_rok = 0, e_acok = 0, e_alok = 0, e_tot = 0;
        int l_rok = 0, l_acok = 0, l_alok = 0, l_tot = 0;
        int n_ok = 0, n_cnt = 0;

        for (uint64_t sd : seeds) {
            if (!wd.check()) break;
            auto lr = run_wp03_longitudinal(N, 8, 16, cfg, sd, num_threads, long_steps, 200, true, &wd);
            bool ok = lr.finite_ok && lr.early_cue.all_dose_balanced && lr.late_cue.all_dose_balanced &&
                      lr.hist_intact.hist_sham == 0.0 && lr.hist_intact.hist_dose_diff <= kDoseRelTolerance;
            if (ok) ++n_ok;

            int r_e = 0, ac_e = 0, al_e = 0, t_e = 0;
            dec.eval_variants(lr.early_cue, 0, true, r_e, ac_e, al_e, t_e);
            e_rok += r_e; e_acok += ac_e; e_alok += al_e; e_tot += t_e;

            int r_l = 0, ac_l = 0, al_l = 0, t_l = 0;
            dec.eval_variants(lr.late_cue, 0, false, r_l, ac_l, al_l, t_l);
            l_rok += r_l; l_acok += ac_l; l_alok += al_l; l_tot += t_l;

            // Directional cuts + delayed B->R check
            auto g = build_wp02_graph(N, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, sd);
            Wp02State st0; st0.init(g, sd);
            for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st0, cfg, num_threads);
            float tonic = static_cast<float>(compute_bg_stats(g, st0).mean_amp);

            auto c_b2r = eval_cues_from_checkpoint(g, st0, cfg, num_threads, Wp03Intervention::CUT_BG_TO_REC, tonic, 30, false, &wd);
            auto c_st  = eval_cues_from_checkpoint(g, st0, cfg, num_threads, Wp03Intervention::STATIC_BG_GAIN, tonic, 30, false, &wd);
            auto h_int_d = eval_history_2x2(g, st0, cfg, num_threads, Wp03Intervention::NONE, tonic, sd, true);
            auto h_b2r_d = eval_history_2x2(g, st0, cfg, num_threads, Wp03Intervention::CUT_BG_TO_REC, tonic, sd, true);
            auto h_r2b_d = eval_history_2x2(g, st0, cfg, num_threads, Wp03Intervention::CUT_REC_TO_BG, tonic, sd, false);
            auto h_st_d  = eval_history_2x2(g, st0, cfg, num_threads, Wp03Intervention::STATIC_BG_GAIN, tonic, sd, true);
            auto h_pm_d  = eval_history_2x2(g, st0, cfg, num_threads, Wp03Intervention::PASSIVE_M_ONLY, tonic, sd, true);
            auto h_sh_d  = eval_history_2x2(g, st0, cfg, num_threads, Wp03Intervention::PHASE_SHUFFLED_BG, tonic, sd, true);

            double r_br10 = 0, r_br25 = 0, r_role25 = 0, r_coeff50 = 0;
            if (do_c3) {
                auto run_c3 = [&](Wp02Arm arm, float rho) {
                    auto gc = build_wp02_graph(N, 8, 16, arm, rho, sd);
                    Wp02State stc; stc.init(gc, sd);
                    for (uint32_t t = 0; t < 80; ++t) step_wp03(gc, stc, cfg, num_threads);
                    float tc = static_cast<float>(compute_bg_stats(gc, stc).mean_amp);
                    return eval_cues_from_checkpoint(gc, stc, cfg, num_threads, Wp03Intervention::NONE, tc, 30, false, &wd).mar_30;
                };
                r_coeff50 = run_c3(Wp02Arm::C3_COEFF_ONLY, 0.50f);
                r_role25  = run_c3(Wp02Arm::C3_ROLE_ONLY, 0.25f);
                r_br10    = run_c3(Wp02Arm::C3_BRIDGE_ONLY, 0.10f);
                r_br25    = run_c3(Wp02Arm::C3_BRIDGE_ONLY, 0.25f);
            }

            double r_a2d = 0, r_d2a = 0; int tc = 0;
            for (size_t k = 1; k < lr.cps.size(); ++k) { r_a2d += lr.cps[k].a2d_frac; r_d2a += lr.cps[k].d2a_frac; ++tc; }
            if (tc > 0) { r_a2d /= tc; r_d2a /= tc; }

            auto mem = query_memory();
            trace << "{\"label\":\"" << label << "\",\"N\":" << N << ",\"seed\":" << sd << ",\"ok\":" << (ok ? "true" : "false")
                  << ",\"mar30\":" << json_num(lr.early_cue.mar_30) << ",\"mar60\":" << json_num(lr.early_cue.mar_60)
                  << ",\"btw120\":" << json_num(lr.early_cue.btw_120) << ",\"btw240\":" << json_num(lr.early_cue.btw_240)
                  << ",\"early_var_reg\":" << r_e << ",\"early_var_aggC\":" << ac_e << ",\"early_var_aggL\":" << al_e << ",\"early_var_tot\":" << t_e
                  << ",\"late_mar30\":" << json_num(lr.late_cue.mar_30) << ",\"late_reg\":" << r_l << ",\"late_tot\":" << t_l
                  << ",\"bg_act_0\":" << json_num(lr.cps.front().bg.act_frac) << ",\"bg_act_end\":" << json_num(lr.cps.back().bg.act_frac)
                  << ",\"amp_end\":" << json_num(lr.cps.back().bg.mean_amp) << ",\"std_end\":" << json_num(lr.cps.back().bg.std_amp)
                  << ",\"R_end\":" << json_num(lr.cps.back().bg.kuramoto_R) << ",\"cyc_end\":" << json_num(lr.cps.back().mean_cycles)
                  << ",\"a2d\":" << json_num(r_a2d) << ",\"d2a\":" << json_num(r_d2a) << ",\"corr_end\":" << json_num(lr.cps.back().bg.local_corr)
                  << ",\"recov_max_r\":" << json_num(lr.recov_max_r) << ",\"alt_mar30\":" << json_num(lr.alt_mar30)
                  << ",\"burst_mar30\":" << json_num(lr.burst_recov_mar30)
                  << ",\"h_bg_int\":" << json_num(h_int_d.hist_2x2_bg) << ",\"h_bg_r2b\":" << json_num(h_r2b_d.hist_2x2_bg)
                  << ",\"h_rec_int\":" << json_num(h_int_d.hist_2x2_rec) << ",\"h_rec_b2r\":" << json_num(h_b2r_d.hist_2x2_rec)
                  << ",\"m30_b2r\":" << json_num(c_b2r.mar_30) << ",\"m30_st\":" << json_num(c_st.mar_30)
                  << ",\"hd_int\":" << json_num(h_int_d.hist_del_rec) << ",\"hd_b2r\":" << json_num(h_b2r_d.hist_del_rec)
                  << ",\"hd_st\":" << json_num(h_st_d.hist_del_rec) << ",\"hd_pm\":" << json_num(h_pm_d.hist_del_rec)
                  << ",\"hd_sh\":" << json_num(h_sh_d.hist_del_rec)
                  << ",\"coeff50\":" << json_num(r_coeff50) << ",\"role25\":" << json_num(r_role25)
                  << ",\"br10\":" << json_num(r_br10) << ",\"br25\":" << json_num(r_br25)
                  << ",\"max_dd\":" << json_num(lr.early_cue.max_dose_diff) << ",\"h_dd\":" << json_num(h_int_d.hist_dose_diff)
                  << ",\"rss_mib\":" << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0)) << "}\n";
            trace.flush();

            mar30 += lr.early_cue.mar_30; mar60 += lr.early_cue.mar_60;
            btw120 += lr.early_cue.btw_120; btw240 += lr.early_cue.btw_240;
            late_mar30 += lr.late_cue.mar_30; late_mar60 += lr.late_cue.mar_60;
            bg_act0 += lr.cps.front().bg.act_frac; bg_actE += lr.cps.back().bg.act_frac;
            ampE += lr.cps.back().bg.mean_amp; stdE += lr.cps.back().bg.std_amp;
            R0 += lr.cps.front().bg.kuramoto_R; RE += lr.cps.back().bg.kuramoto_R;
            cycE += lr.cps.back().mean_cycles; a2d += r_a2d; d2a += r_d2a; corrE += lr.cps.back().bg.local_corr;
            recov_max += lr.recov_max_r; alt_m30 += lr.alt_mar30; burst_m30 += lr.burst_recov_mar30;
            h_bg_int += h_int_d.hist_2x2_bg; h_rec_int += h_int_d.hist_2x2_rec;
            h_bg_r2b += h_r2b_d.hist_2x2_bg; h_rec_b2r += h_b2r_d.hist_2x2_rec;
            m30_b2r += c_b2r.mar_30; m30_st += c_st.mar_30;
            hd_int += h_int_d.hist_del_rec; hd_b2r += h_b2r_d.hist_del_rec;
            hd_st += h_st_d.hist_del_rec; hd_pm += h_pm_d.hist_del_rec; hd_sh += h_sh_d.hist_del_rec;
            coeff50 += r_coeff50; role25 += r_role25; br10 += r_br10; br25 += r_br25;
            ++n_cnt;
        }
        if (n_cnt > 0) {
            auto dn = [&](double& x) { x /= n_cnt; };
            dn(mar30); dn(mar60); dn(btw120); dn(btw240); dn(late_mar30); dn(late_mar60);
            dn(bg_act0); dn(bg_actE); dn(ampE); dn(stdE); dn(R0); dn(RE); dn(cycE); dn(a2d); dn(d2a); dn(corrE);
            dn(recov_max); dn(alt_m30); dn(burst_m30);
            dn(h_bg_int); dn(h_rec_int); dn(h_bg_r2b); dn(h_rec_b2r); dn(m30_b2r); dn(m30_st);
            dn(hd_int); dn(hd_b2r); dn(hd_st); dn(hd_pm); dn(hd_sh);
            dn(coeff50); dn(role25); dn(br10); dn(br25);
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "  OK=" << n_ok << "/" << n_cnt << " | mar30=" << mar30 << " mar60=" << mar60
                  << " btw120=" << btw120 << " btw240=" << btw240 << "\n"
                  << "  EarlyVarAcc: reg=" << e_rok << "/" << e_tot << " aggC=" << e_acok << "/" << e_tot
                  << " aggL=" << e_alok << "/" << e_tot << " | LateAcc: reg=" << l_rok << "/" << l_tot
                  << " late_mar30=" << late_mar30 << " ratio=" << (mar30 > 1e-6 ? late_mar30 / mar30 : 0.0) << "\n"
                  << "  Long: act " << bg_act0 << "->" << bg_actE << " amp=" << ampE << "(std=" << stdE
                  << ") R=" << RE << " cyc=" << std::setprecision(2) << cycE << std::setprecision(4)
                  << " a2d=" << a2d << " d2a=" << d2a << " corr=" << corrE << "\n"
                  << "  Recov: max_r(500)=" << recov_max << " alt_mar30=" << alt_m30 << " burst_mar30=" << burst_m30 << "\n"
                  << "  Mod: h_bg=" << h_bg_int << "(r2b=" << h_bg_r2b << ") m30(int/st/b2r)=" << mar30 << "/" << m30_st << "/" << m30_b2r
                  << " | Del(180): int=" << hd_int << " b2r=" << hd_b2r << " st=" << hd_st << " passM=" << hd_pm << " shuf=" << hd_sh << "\n";
        if (do_c3) {
            std::cout << "  C3: coeff50=" << coeff50 << " role25=" << role25 << " br10=" << br10 << " br25=" << br25 << "\n";
        }
        std::ostringstream os;
        os << "    {\"label\":\"" << label << "\",\"N\":" << N << ",\"ok\":\"" << n_ok << "/" << n_cnt << "\""
           << ",\"mar30\":" << json_num(mar30) << ",\"mar60\":" << json_num(mar60)
           << ",\"btw120\":" << json_num(btw120) << ",\"btw240\":" << json_num(btw240)
           << ",\"early_reg_ok\":" << e_rok << ",\"early_aggC_ok\":" << e_acok << ",\"early_aggL_ok\":" << e_alok << ",\"early_tot\":" << e_tot
           << ",\"late_reg_ok\":" << l_rok << ",\"late_tot\":" << l_tot << ",\"late_mar30\":" << json_num(late_mar30)
           << ",\"bg_act_end\":" << json_num(bg_actE) << ",\"amp_std_end\":" << json_num(stdE)
           << ",\"R_end\":" << json_num(RE) << ",\"cyc_end\":" << json_num(cycE)
           << ",\"a2d\":" << json_num(a2d) << ",\"d2a\":" << json_num(d2a) << ",\"corr_end\":" << json_num(corrE)
           << ",\"recov_max_r\":" << json_num(recov_max) << ",\"alt_mar30\":" << json_num(alt_m30)
           << ",\"burst_mar30\":" << json_num(burst_m30)
           << ",\"h_bg_int\":" << json_num(h_bg_int) << ",\"h_bg_r2b\":" << json_num(h_bg_r2b)
           << ",\"m30_st\":" << json_num(m30_st) << ",\"m30_b2r\":" << json_num(m30_b2r)
           << ",\"hd_int\":" << json_num(hd_int) << ",\"hd_b2r\":" << json_num(hd_b2r)
           << ",\"hd_st\":" << json_num(hd_st) << ",\"hd_pm\":" << json_num(hd_pm) << ",\"hd_sh\":" << json_num(hd_sh)
           << ",\"coeff50\":" << json_num(coeff50) << ",\"role25\":" << json_num(role25)
           << ",\"br10\":" << json_num(br10) << ",\"br25\":" << json_num(br25) << "}";
        summary_rows.push_back(os.str());
    };

    // 3. 65k Sealed Holdout (seeds 90001..90004, 3000 steps)
    eval_scale("WP02_BASELINE_65K", base, dec_base, 65536, {90001ULL, 90002ULL, 90003ULL, 90004ULL}, 3000, true);
    eval_scale("WP03_WINNER_H1_65K", win, dec_win,  65536, {90001ULL, 90002ULL, 90003ULL, 90004ULL}, 3000, true);
    eval_scale("WP03_PARETO_H2_65K", par2, dec_par2, 65536, {90001ULL, 90002ULL, 90003ULL, 90004ULL}, 3000, true);

    // Save detailed 3000-step longitudinal trajectory comparison on fresh holdout seed 90001 (65k)
    {
        auto lr_b = run_wp03_longitudinal(65536, 8, 16, base, 90001ULL, num_threads, 3000, 150, false, &wd);
        auto lr_w = run_wp03_longitudinal(65536, 8, 16, win,  90001ULL, num_threads, 3000, 150, false, &wd);
        std::ofstream tf(out_dir + "/wp03_holdout_traj_90001.json");
        tf << "{\n  \"N\": 65536,\n  \"seed\": 90001,\n  \"post_warm_steps\": 3000,\n  \"checkpoints\": [\n";
        for (size_t i = 0; i < lr_b.cps.size() && i < lr_w.cps.size(); ++i) {
            const auto& b = lr_b.cps[i];
            const auto& w = lr_w.cps[i];
            tf << "    {\"t\":" << w.t
               << ",\"base_act\":" << json_num(b.bg.act_frac) << ",\"base_R\":" << json_num(b.bg.kuramoto_R)
               << ",\"base_amp\":" << json_num(b.bg.mean_amp) << ",\"base_std\":" << json_num(b.bg.std_amp)
               << ",\"win_act\":" << json_num(w.bg.act_frac) << ",\"win_R\":" << json_num(w.bg.kuramoto_R)
               << ",\"win_amp\":" << json_num(w.bg.mean_amp) << ",\"win_std\":" << json_num(w.bg.std_amp)
               << ",\"win_cyc\":" << json_num(w.mean_cycles) << ",\"win_a2d\":" << json_num(w.a2d_frac)
               << ",\"win_d2a\":" << json_num(w.d2a_frac) << ",\"win_corr\":" << json_num(w.bg.local_corr) << "}"
               << (i + 1 < lr_w.cps.size() ? ",\n" : "\n");
        }
        tf << "  ]\n}\n";
    }

    // 4. 256k Sealed Confirmation (seeds 90101..90102, 2000 steps)
    eval_scale("WP02_BASELINE_256K", base, dec_base, 262144, {90101ULL, 90102ULL}, 2000, true);
    eval_scale("WP03_WINNER_H1_256K", win, dec_win,  262144, {90101ULL, 90102ULL}, 2000, true);

    // 5. Protected 1M Sealed Confirmation (seeds 90201..90202, 1000 steps)
    eval_scale("WP02_BASELINE_1M", base, dec_base, 1048576, {90201ULL, 90202ULL}, 1000, false);
    eval_scale("WP03_WINNER_H1_1M", win, dec_win,  1048576, {90201ULL, 90202ULL}, 1000, false);

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::ofstream sf(out_dir + "/wp03_final_validation_summary.json");
    sf << "{\n  \"total_wall_sec\": " << json_num(total_wall)
       << ",\n  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0))
       << ",\n  \"swap_delta_mib\": " << json_num(wd.swap_delta_mib())
       << ",\n  \"results\": [\n";
    for (size_t i = 0; i < summary_rows.size(); ++i) sf << summary_rows[i] << (i + 1 < summary_rows.size() ? ",\n" : "\n");
    sf << "  ]\n}\n";

    std::cout << "\n=== WP03 Sealed Final Validation Complete in " << std::fixed << std::setprecision(2)
              << total_wall << "s | Peak RSS=" << (mem.peak_rss_bytes / (1024.0 * 1024.0))
              << " MiB | swap_delta=" << wd.swap_delta_mib() << " MiB ===\n";
    return (wd.tripped_wall || wd.tripped_rss) ? 2 : 0;
}

// ============================================================================
// WP03 Focused Closeout (PI Scientific Review on PR #43):
//  1. Full auditable frozen decoders (with W_agg_lin for Baseline, H1, H2)
//  2. Continuously stimulated long-lifetime stress test (65k, 2 fresh roots
//     95001..95002, 12,000 steps ~15 cycles, uninterrupted mixed cues/bursts/
//     amp-variants/silence, cloned common-time diagnostics at 5 ages, exact
//     per-branch predictions/confusion/doses, clipping, local vs phase-only shuf)
//  3. Compact causal clarification on frozen H1 (same fresh 65k roots):
//     delayed t_probe=180 & post-recovery t_probe=320, throughout-history vs
//     probe-only interventions (CUT_BG_TO_REC, CUT_REC_TO_BG, CUT_BOTH,
//     STATIC_BG_GAIN, PASSIVE_M_ONLY, PHASE_ONLY_SHUFFLE, QUADRATURE_SHUFFLE)
//  4. 1M 3,000-step paired check on 1 fresh root (95101) if within wall cap
// ============================================================================
int run_wp03_closeout(uint32_t num_threads, const std::string& out_dir) {
    double t_start = now_sec();
    auto mem0 = query_memory();
    Watchdog wd;
    wd.start_sec = t_start;
    wd.deadline_sec = t_start + 450.0; // strict 7.5-min cap inside 10-min closeout budget
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    wd.baseline_swap_bytes = mem0.swap_used_bytes;

    auto base = wp02_exact_baseline_config();
    auto win  = wp03_winner_H1();
    auto par2 = wp03_pareto_H2();

    auto write_full_dec = [](std::ofstream& os, const Wp03Decoder& d) {
        os << "{\"r_mu\":" << arr_json(d.r_mu) << ",\"r_sd\":" << arr_json(d.r_sd)
           << ",\"r_cent\":[" << arr_json(d.r_cent[0]) << "," << arr_json(d.r_cent[1]) << "," << arr_json(d.r_cent[2]) << "]"
           << ",\"a_mu\":" << arr_json(d.a_mu) << ",\"a_sd\":" << arr_json(d.a_sd)
           << ",\"a_cent\":[" << arr_json(d.a_cent[0]) << "," << arr_json(d.a_cent[1]) << "," << arr_json(d.a_cent[2]) << "]"
           << ",\"W_agg_lin\":[";
        for (int k = 0; k < 3; ++k) {
            os << (k ? "," : "") << "[";
            for (int j = 0; j < 5; ++j) os << (j ? "," : "") << json_num(d.W[k][j]);
            os << "]";
        }
        os << "]}";
    };

    auto fit_disc = [&](const Wp03LawConfig& cfg) {
        std::vector<CueEvalBlock> blks;
        for (uint64_t ds : {2001ULL, 2002ULL, 2003ULL, 2004ULL}) {
            auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, ds);
            Wp02State st; st.init(g, ds);
            for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st, cfg, num_threads);
            float tonic = static_cast<float>(compute_bg_stats(g, st).mean_amp);
            blks.push_back(eval_cues_from_checkpoint(g, st, cfg, num_threads, Wp03Intervention::NONE, tonic, 60, false, &wd));
        }
        Wp03Decoder dec; dec.fit(blks, 0);
        return dec;
    };

    std::cout << "=== Closeout 1: Fitting & persisting full frozen decoders (with W_agg_lin, Baseline/H1/H2) ===\n";
    auto dec_base = fit_disc(base);
    auto dec_win  = fit_disc(win);
    auto dec_par2 = fit_disc(par2);
    {
        std::ofstream df(out_dir + "/wp03_closeout_decoders.json");
        df << "{\n  \"fit_seeds\": [2001, 2002, 2003, 2004],\n  \"fit_N\": 65536,\n  \"persisted_before_eval\": true,\n"
           << "  \"baseline_dec30\": "; write_full_dec(df, dec_base); df << ",\n"
           << "  \"winner_H1_dec30\": "; write_full_dec(df, dec_win); df << ",\n"
           << "  \"pareto_H2_dec30\": "; write_full_dec(df, dec_par2); df << "\n}\n";
    }

    // Helper: state distribution diagnostics (all-recipient recovery, fatigue, clipping, phase-only shuf corr)
    auto measure_state_diag = [&](const Wp02Graph& g, const Wp02State& st, uint64_t shuf_seed,
                                  double& rec_max_r, double& rec_q_mean, double& bg_v_mean,
                                  double& rec_clip_frac, double& bg_clip_frac, double& corr_shuf) {
        auto f = extract_wp02_features(g, st);
        rec_max_r = std::max({f.reg[0], f.reg[3], f.reg[6]});
        double rq = 0, bv = 0; uint32_t rc = 0, bc = 0, rclip = 0, bclip = 0;
        for (uint32_t i = 0; i < g.N; ++i) {
            if (g.role[i] >= 1 && g.role[i] <= 3) {
                rq += st.q[i]; if (st.a[i] >= 0.549f) ++rclip; ++rc;
            } else if (g.role[i] == 4) {
                bv += st.v[i]; if (std::abs(st.a[i]) >= 1.49f || std::abs(st.r[i]) >= 1.49f) ++bclip; ++bc;
            }
        }
        rec_q_mean = rc ? rq / rc : 0.0;
        bg_v_mean  = bc ? bv / bc : 0.0;
        rec_clip_frac = rc ? static_cast<double>(rclip) / rc : 0.0;
        bg_clip_frac  = bc ? static_cast<double>(bclip) / bc : 0.0;
        Wp02State st_sh = st;
        shuffle_bg_phase_only(g, st_sh, shuf_seed);
        corr_shuf = compute_bg_stats(g, st_sh).local_corr;
    };

    // 2. Continuously Stimulated Long-Lifetime Stress Test (65k, seeds 95001..95002, 12,000 steps)
    // Uninterrupted schedule on main trajectory (repeated every 3000 steps = 4 epochs):
    //   epoch_t = t % 3000:
    //     +100: C0 (1.0x), +450: C1 (0.80x), +800: C2 (1.20x)
    //     +1200, +1260, +1320: burst (C0, C1, C2 at 1.0x)
    //     +1800: C1 (1.0x), +2200: C0 (1.20x), then 800-step silence until next diagnostic age!
    std::cout << "\n=== Closeout 2: Continuously Stimulated Long-Lifetime Stress Test (65k, 12,000 steps ~15 cycles, seeds 95001..95002) ===\n";
    std::ofstream stress_out(out_dir + "/wp03_closeout_stress_12k.jsonl");
    const uint32_t diag_ages[5] = {0, 3000, 6000, 9000, 12000};
    bool any_invalid = false;

    for (auto spec : std::vector<std::pair<std::string, std::pair<Wp03LawConfig, const Wp03Decoder*>>>{
             {"WP02_BASELINE", {base, &dec_base}},
             {"WP03_WINNER_H1", {win, &dec_win}}}) {
        const std::string& label = spec.first;
        const Wp03LawConfig& cfg = spec.second.first;
        const Wp03Decoder& dec = *spec.second.second;

        for (uint64_t sd : {95001ULL, 95002ULL}) {
            if (!wd.check()) break;
            auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, sd);
            Wp02State st; st.init(g, sd);
            bool fin_ok = true;
            for (uint32_t t = 0; t < 80; ++t) {
                if (!step_wp03(g, st, cfg, num_threads)) { fin_ok = false; break; }
            }
            std::vector<double> prev_ph(g.N, 0.0), cum_ph(g.N, 0.0);
            std::vector<uint8_t> prev_act(g.N, 0);
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] == 4) {
                    double amp = std::hypot(st.a[i], st.r[i]);
                    prev_ph[i] = std::atan2(st.r[i], st.a[i]);
                    prev_act[i] = (amp > 0.12) ? 1 : 0;
                }
            }

            double a2d_acc = 0.0, d2a_acc = 0.0; int win_cnt = 0;
            for (uint32_t t = 0; t <= 12000 && fin_ok && wd.check(); ++t) {
                // Diagnostic checkpoint BEFORE applying new main-trajectory cue at t
                for (uint32_t age : diag_ages) {
                    if (t == age) {
                        auto bg = compute_bg_stats(g, st);
                        double cph_sum = 0.0; uint32_t act_cnt = 0;
                        for (uint32_t i = 0; i < g.N; ++i) {
                            if (g.role[i] == 4 && std::hypot(st.a[i], st.r[i]) > 0.12) { ++act_cnt; cph_sum += cum_ph[i]; }
                        }
                        double cyc = act_cnt ? (cph_sum / act_cnt) / 6.283185307179586 : 0.0;
                        double rec_mr = 0, rq_m = 0, bv_m = 0, rclip = 0, bclip = 0, c_shuf = 0;
                        measure_state_diag(g, st, sd + t, rec_mr, rq_m, bv_m, rclip, bclip, c_shuf);

                        // Cloned common-time diagnostic branches (main trajectory st untouched!)
                        auto cb = eval_cues_from_checkpoint(g, st, cfg, num_threads, Wp03Intervention::NONE,
                                                            static_cast<float>(bg.mean_amp), 60, true, &wd);
                        int rok = 0, acok = 0, alok = 0, tot = 0;
                        int conf[3][3] = {};
                        std::vector<int> preds_reg;
                        for (int c = 0; c < 3; ++c) {
                            int pr, pac, pal;
                            dec.predict(cb.f_h[0][c], pr, pac, pal); conf[c][pr]++; preds_reg.push_back(pr);
                            if (pr == c) ++rok; if (pac == c) ++acok; if (pal == c) ++alok; ++tot;
                            dec.predict(cb.f_h[0][c + 3], pr, pac, pal); conf[c][pr]++; preds_reg.push_back(pr);
                            if (pr == c) ++rok; if (pac == c) ++acok; if (pal == c) ++alok; ++tot;
                            dec.predict(cb.f_amp_lo[c], pr, pac, pal); conf[c][pr]++; preds_reg.push_back(pr);
                            if (pr == c) ++rok; if (pac == c) ++acok; if (pal == c) ++alok; ++tot;
                            dec.predict(cb.f_amp_hi[c], pr, pac, pal); conf[c][pr]++; preds_reg.push_back(pr);
                            if (pr == c) ++rok; if (pac == c) ++acok; if (pal == c) ++alok; ++tot;
                        }
                        bool valid_row = fin_ok && cb.finite_ok && cb.all_dose_balanced;
                        if (!valid_row) any_invalid = true;

                        double m_a2d = win_cnt ? a2d_acc / win_cnt : 0.0;
                        double m_d2a = win_cnt ? d2a_acc / win_cnt : 0.0;
                        a2d_acc = 0.0; d2a_acc = 0.0; win_cnt = 0;

                        std::cout << "  [" << std::left << std::setw(14) << label << " sd=" << sd
                                  << " age=" << std::setw(5) << age << "] ok=" << (valid_row ? "Y" : "N")
                                  << " mar30=" << std::fixed << std::setprecision(4) << cb.mar_30
                                  << " acc(r/aC/aL)=" << rok << "/" << acok << "/" << alok << " of " << tot
                                  << " act=" << bg.act_frac << " R=" << bg.kuramoto_R << " cyc=" << std::setprecision(2) << cyc << std::setprecision(4)
                                  << " rec_r=" << rec_mr << " corr/shuf=" << bg.local_corr << "/" << c_shuf << "\n";

                        stress_out << "{\"label\":\"" << label << "\",\"N\":65536,\"seed\":" << sd << ",\"age\":" << age
                                   << ",\"valid\":" << (valid_row ? "true" : "false")
                                   << ",\"mar30\":" << json_num(cb.mar_30) << ",\"mar60\":" << json_num(cb.mar_60)
                                   << ",\"max_dose_diff\":" << json_num(cb.max_dose_diff)
                                   << ",\"branch_doses\":[" << json_num(cb.branch_doses[0]) << "," << json_num(cb.branch_doses[1]) << ","
                                   << json_num(cb.branch_doses[2]) << "," << json_num(cb.branch_doses[3]) << ","
                                   << json_num(cb.branch_doses[4]) << "," << json_num(cb.branch_doses[5]) << ","
                                   << json_num(cb.branch_doses[6]) << "," << json_num(cb.branch_doses[7]) << "]"
                                   << ",\"amp_lo_doses\":[" << json_num(cb.amp_lo_doses[0]) << "," << json_num(cb.amp_lo_doses[1]) << "," << json_num(cb.amp_lo_doses[2]) << "]"
                                   << ",\"amp_hi_doses\":[" << json_num(cb.amp_hi_doses[0]) << "," << json_num(cb.amp_hi_doses[1]) << "," << json_num(cb.amp_hi_doses[2]) << "]"
                                   << ",\"reg_ok\":" << rok << ",\"aggC_ok\":" << acok << ",\"aggL_ok\":" << alok << ",\"tot\":" << tot
                                   << ",\"preds_reg\":[";
                        for (size_t pi = 0; pi < preds_reg.size(); ++pi) stress_out << (pi ? "," : "") << preds_reg[pi];
                        stress_out << "],\"confusion\":[[" << conf[0][0] << "," << conf[0][1] << "," << conf[0][2] << "],["
                                   << conf[1][0] << "," << conf[1][1] << "," << conf[1][2] << "],["
                                   << conf[2][0] << "," << conf[2][1] << "," << conf[2][2] << "]]"
                                   << ",\"bg_act\":" << json_num(bg.act_frac) << ",\"bg_amp\":" << json_num(bg.mean_amp)
                                   << ",\"bg_std\":" << json_num(bg.std_amp) << ",\"R\":" << json_num(bg.kuramoto_R)
                                   << ",\"cyc\":" << json_num(cyc) << ",\"a2d\":" << json_num(m_a2d) << ",\"d2a\":" << json_num(m_d2a)
                                   << ",\"corr\":" << json_num(bg.local_corr) << ",\"corr_phase_shuf\":" << json_num(c_shuf)
                                   << ",\"rec_max_r\":" << json_num(rec_mr) << ",\"rec_q_mean\":" << json_num(rq_m)
                                   << ",\"bg_v_mean\":" << json_num(bv_m) << ",\"rec_clip\":" << json_num(rclip)
                                   << ",\"bg_clip\":" << json_num(bclip) << "}\n";
                        stress_out.flush();
                    }
                }
                if (t == 12000) break;

                // Continuous mixed external stimulation schedule on main trajectory (NO resets!)
                uint32_t et = t % 3000;
                if (et >= 100 && et <= 108)       inject_wp03_cue(g, st, 0, et - 100, 1.0f);
                else if (et >= 450 && et <= 458)  inject_wp03_cue(g, st, 1, et - 450, 0.80f);
                else if (et >= 800 && et <= 808)  inject_wp03_cue(g, st, 2, et - 800, 1.20f);
                else if (et >= 1200 && et <= 1208) inject_wp03_cue(g, st, 0, et - 1200, 1.0f);
                else if (et >= 1260 && et <= 1268) inject_wp03_cue(g, st, 1, et - 1260, 1.0f);
                else if (et >= 1320 && et <= 1328) inject_wp03_cue(g, st, 2, et - 1320, 1.0f);
                else if (et >= 1800 && et <= 1808) inject_wp03_cue(g, st, 1, et - 1800, 1.0f);
                else if (et >= 2200 && et <= 2208) inject_wp03_cue(g, st, 0, et - 2200, 1.20f);

                if (!step_wp03(g, st, cfg, num_threads)) { fin_ok = false; any_invalid = true; break; }

                // Track unwrapped phase & 200-step turnover
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 4) {
                        double amp = std::hypot(st.a[i], st.r[i]);
                        double ph = std::atan2(st.r[i], st.a[i]);
                        if (amp > 0.12) {
                            double dph = ph - prev_ph[i];
                            while (dph >  3.141592653589793) dph -= 6.283185307179586;
                            while (dph < -3.141592653589793) dph += 6.283185307179586;
                            cum_ph[i] += dph;
                        }
                        prev_ph[i] = ph;
                    }
                }
                if ((t + 1) % 200 == 0) {
                    uint32_t bgc = 0, a2d = 0, d2a = 0;
                    for (uint32_t i = 0; i < g.N; ++i) {
                        if (g.role[i] == 4) {
                            ++bgc;
                            uint8_t ca = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
                            if (prev_act[i] && !ca) ++a2d;
                            if (!prev_act[i] && ca) ++d2a;
                            prev_act[i] = ca;
                        }
                    }
                    if (bgc > 0) { a2d_acc += static_cast<double>(a2d) / bgc; d2a_acc += static_cast<double>(d2a) / bgc; ++win_cnt; }
                }
            }
        }
    }

    // 3. Compact Causal Clarification on Frozen H1 (65k, seeds 95001..95002):
    //    t_probe = 180 AND measured post-recovery t_probe = 320, throughout vs probe-only!
    std::cout << "\n=== Closeout 3: Causal Clarification on Frozen H1 (65k, seeds 95001..95002, t_probe=180 & 320) ===\n";
    std::ofstream caus_out(out_dir + "/wp03_closeout_causal.jsonl");
    struct CausSpec { const char* name; Wp03Intervention iv; bool probe_only; };
    std::vector<CausSpec> cspecs = {
        {"INTACT",                   Wp03Intervention::NONE,              false},
        {"CUT_BG_TO_REC_THRU",       Wp03Intervention::CUT_BG_TO_REC,     false},
        {"CUT_BG_TO_REC_PROBE_ONLY", Wp03Intervention::CUT_BG_TO_REC,     true},
        {"CUT_REC_TO_BG_THRU",       Wp03Intervention::CUT_REC_TO_BG,     false},
        {"CUT_BOTH_THRU",            Wp03Intervention::CUT_BOTH,          false},
        {"STATIC_BG_THRU",           Wp03Intervention::STATIC_BG_GAIN,    false},
        {"STATIC_BG_PROBE_ONLY",     Wp03Intervention::STATIC_BG_GAIN,    true},
        {"PASSIVE_M_THRU",           Wp03Intervention::PASSIVE_M_ONLY,    false},
        {"PASSIVE_M_PROBE_ONLY",     Wp03Intervention::PASSIVE_M_ONLY,    true},
        {"PHASE_ONLY_SHUFFLE",       Wp03Intervention::PHASE_ONLY_SHUFFLE,true},
        {"QUADRATURE_SHUFFLE",       Wp03Intervention::PHASE_SHUFFLED_BG, true},
    };
    for (uint32_t tp : {180u, 320u}) {
        std::cout << "  --- Delayed t_probe = " << tp << " ---\n";
        for (const auto& cs : cspecs) {
            double drec = 0, dbg = 0, pre_r = 0, ddd = 0, sh0 = 0, sh2 = 0; int cnt = 0;
            for (uint64_t sd : {95001ULL, 95002ULL}) {
                if (!wd.check()) break;
                auto g = build_wp02_graph(65536, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, sd);
                Wp02State st0; st0.init(g, sd);
                for (uint32_t t = 0; t < 80; ++t) step_wp03(g, st0, win, num_threads);
                float tonic = static_cast<float>(compute_bg_stats(g, st0).mean_amp);
                auto h = eval_history_2x2(g, st0, win, num_threads, cs.iv, tonic, sd, true, tp, cs.probe_only);
                bool ok = h.finite_ok && h.del_dose_diff <= kDoseRelTolerance;
                if (!ok) any_invalid = true;
                caus_out << "{\"t_probe\":" << tp << ",\"arm\":\"" << cs.name << "\",\"probe_only\":" << (cs.probe_only ? "true" : "false")
                         << ",\"seed\":" << sd << ",\"valid\":" << (ok ? "true" : "false")
                         << ",\"pre_max_r\":" << json_num(h.del_pre_max_r)
                         << ",\"del_rec\":" << json_num(h.hist_del_rec) << ",\"del_bg\":" << json_num(h.hist_del_bg)
                         << ",\"del_dose_diff\":" << json_num(h.del_dose_diff)
                         << ",\"del_doses\":[" << json_num(h.del_probe_doses[0]) << "," << json_num(h.del_probe_doses[1]) << "]"
                         << ",\"signed_rec_h0\":" << json_num(h.del_signed_rec_h0) << ",\"signed_rec_h2\":" << json_num(h.del_signed_rec_h2) << "}\n";
                if (ok) {
                    drec += h.hist_del_rec; dbg += h.hist_del_bg; pre_r += h.del_pre_max_r;
                    ddd += h.del_dose_diff; sh0 += h.del_signed_rec_h0; sh2 += h.del_signed_rec_h2; ++cnt;
                }
            }
            if (cnt > 0) {
                std::cout << "    " << std::left << std::setw(26) << cs.name
                          << " pre_r=" << std::fixed << std::setprecision(5) << (pre_r / cnt)
                          << " del_rec=" << std::setprecision(4) << (drec / cnt)
                          << " del_bg=" << (dbg / cnt)
                          << " dd=" << std::scientific << std::setprecision(2) << (ddd / cnt) << std::fixed << "\n";
            }
        }
    }

    // 4. Optional 1M 3,000-step paired check on 1 fresh root (95101) if remaining time permits
    double elapsed = now_sec() - t_start;
    std::string m1_status = "SKIPPED_BUDGET";
    if (elapsed < 220.0 && wd.check()) {
        std::cout << "\n=== Closeout 4: 1M 3,000-Step Paired Check (seed 95101, elapsed=" << std::fixed << std::setprecision(1) << elapsed << "s) ===\n";
        std::ofstream m1_out(out_dir + "/wp03_closeout_1m_3k.json");
        m1_out << "{\n  \"N\": 1048576,\n  \"seed\": 95101,\n  \"long_steps\": 3000,\n  \"arms\": [\n";
        bool first = true;
        for (auto spec : std::vector<std::pair<std::string, std::pair<Wp03LawConfig, const Wp03Decoder*>>>{
                 {"WP02_BASELINE_1M_3K", {base, &dec_base}},
                 {"WP03_WINNER_H1_1M_3K", {win, &dec_win}}}) {
            if (!wd.check()) break;
            auto lr = run_wp03_longitudinal(1048576, 8, 16, spec.second.first, 95101ULL, num_threads, 3000, 300, false, &wd);
            bool ok = lr.finite_ok && lr.early_cue.all_dose_balanced && lr.late_cue.all_dose_balanced && !lr.cps.empty();
            if (!ok) any_invalid = true;
            int rok = 0, acok = 0, alok = 0, tot = 0;
            if (ok) spec.second.second->eval_variants(lr.late_cue, 0, false, rok, acok, alok, tot);
            if (!first) m1_out << ",\n";
            first = false;
            if (ok) {
                std::cout << "  [" << spec.first << "] ok=Y mar30=" << std::setprecision(4) << lr.early_cue.mar_30
                          << " late_mar30=" << lr.late_cue.mar_30 << " LateAcc=" << rok << "/" << tot
                          << " act=" << lr.cps.back().bg.act_frac << " R=" << lr.cps.back().bg.kuramoto_R
                          << " cyc=" << std::setprecision(2) << lr.cps.back().mean_cycles << "\n";
                m1_out << "    {\"arm\":\"" << spec.first << "\",\"valid\":true,\"mar30\":" << json_num(lr.early_cue.mar_30)
                       << ",\"late_mar30\":" << json_num(lr.late_cue.mar_30)
                       << ",\"late_reg_ok\":" << rok << ",\"late_tot\":" << tot
                       << ",\"bg_act_0\":" << json_num(lr.cps.front().bg.act_frac)
                       << ",\"bg_act_3000\":" << json_num(lr.cps.back().bg.act_frac)
                       << ",\"R_3000\":" << json_num(lr.cps.back().bg.kuramoto_R)
                       << ",\"cyc_3000\":" << json_num(lr.cps.back().mean_cycles) << "}";
            } else {
                m1_out << "    {\"arm\":\"" << spec.first << "\",\"valid\":false}";
            }
        }
        m1_out << "\n  ]\n}\n";
        m1_status = "COMPLETED";
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::cout << "\n=== WP03 Closeout Complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | 1M_3k=" << m1_status << " | Peak RSS=" << (mem.peak_rss_bytes / (1024.0 * 1024.0))
              << " MiB | swap_delta=" << wd.swap_delta_mib() << " MiB | any_invalid=" << (any_invalid ? "YES" : "NO") << " ===\n";
    return (wd.tripped_wall || wd.tripped_rss || any_invalid) ? 2 : 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "tests";
    std::string out_dir = "runs/wp03";
    uint32_t num_threads = default_num_threads();

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoi(argv[++i]));
    }

    if (mode == "tests") return run_wp03_tests(num_threads, out_dir + "/wp03_tests.json");
    if (mode == "diagnose") return run_diagnose_baseline(num_threads, out_dir);
    if (mode == "cycle1") return run_cycle1_bg_homeo(num_threads, out_dir);
    if (mode == "cycle2") return run_cycle2_turnover_and_recovery(num_threads, out_dir);
    if (mode == "cycle3") return run_cycle3_modulation_and_bridges(num_threads, out_dir);
    if (mode == "cycle4") return run_cycle4_refined_combo(num_threads, out_dir);
    if (mode == "cycle5") return run_cycle5_pareto_discovery(num_threads, out_dir);
    if (mode == "cycle6") return run_cycle6_hybrid_selection(num_threads, out_dir);
    if (mode == "validate") return run_sealed_final_validation(num_threads, out_dir);
    if (mode == "closeout") return run_wp03_closeout(num_threads, out_dir);

    std::cerr << "Unknown mode: " << mode << "\n";
    return 2;
}
