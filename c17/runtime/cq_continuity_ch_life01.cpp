// Campaign 17 — Track 1: CH-Life-01 Controlled Developmental Continuity Study
// Tests Criteria C1-C4 from CAMPAIGN_17_ASSESSMENT.md & Issue #139:
//   Arm 1: CH-Life-01-Trans        (4.5h ch_life01_final.ch01 migrated to Continuum-Q DETF)
//   Arm 2: CH-Life-01-Unmod        (Same migrated snapshot, DETF Rashomon disabled -> C16 frozen baseline)
//   Arm 3: CH-Life-01-TargetedCtrl (Marginal-preserving targeted-history control: preserves chart centers,
//                                   anchor counts & local competence marginals, while selectively breaking
//                                   cross-chart peer correspondence via orthogonal rotation of distant peers)
//   Arm 4: CH-New-01               (Fresh-birth Continuum-Q exposed to identical post-transition stream)

#include "../core/cq_runtime.hpp"
#include "../core/cq_migration_ch01.hpp"
#include "../world/questioning_world.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static float eval_self_anchor_mse(const cq::CQRuntime& rt, const cq::CQHostSnapshot& ref) {
    double tot = 0.0;
    int cnt = 0;
    float p[cq::D];
    for (int k = 0; k < ref.cfg.K && cnt < 30; ++k) {
        if (ref.role[k] != cq::CHART_EMPIRICAL || ref.anc_count[k] < 12) continue;
        // Evaluate on anchor 0 of chart k
        const float* x = &ref.anc_x[(size_t)k * cq::N_ANC * cq::D];
        const float* y = &ref.anc_y[(size_t)k * cq::N_ANC * cq::D];
        rt.predict_chart_ro(k, x, p);
        for (int d = 0; d < cq::D; ++d) { float df = p[d] - y[d]; tot += df * df; }
        cnt++;
    }
    return (cnt > 0) ? (float)(tot / (double)(cnt * cq::D)) : 0.0f;
}

int main(int argc, char** argv) {
    std::string ch01_path = "/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_final.ch01";
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign17_evidence/c17_continuity_ch_life01.json";

    cq::CQHostSnapshot mig;
    std::string err;
    if (!cq::migrate_ch01_to_ch02(ch01_path, mig, &err)) {
        fprintf(stderr, "Migration failed: %s\n", err.c_str());
        return 1;
    }

    // Arm 1: CH-Life-01-Trans
    cq::CQRuntime trans;
    if (!trans.import_snapshot(mig, &err)) {
        fprintf(stderr, "Import failed: %s\n", err.c_str());
        return 1;
    }
    // C1: Zero-step behavioral check BEFORE any post-transition step!
    float c1_mse_trans = eval_self_anchor_mse(trans, mig);
    auto st_pre = trans.stats_ro();

    // Save migrated CH02 birth checkpoint to durable archive
    trans.save_checkpoint("/mnt/work/v4_scratch/c17_archive/ch_life01_trans/ch_life01_trans_t0.ch02");

    // C2: Immediate CLOSED SILENCE after transition (ZERO external stimulation!)
    int silence_rounds_trans = 0;
    for (int r = 0; r < 6; ++r) {
        if (trans.step_endogenous() > 0) silence_rounds_trans++;
    }
    auto st_post_sil_trans = trans.stats_ro();

    // Arm 2: CH-Life-01-Unmod (Rashomon disabled: high fit_tol = -1 so no Rashomon invasion)
    cq::CQHostSnapshot mig_unmod = mig;
    mig_unmod.cfg.rashomon_fit_tol = -1.0f;
    cq::CQRuntime unmod;
    unmod.import_snapshot(mig_unmod);
    float c1_mse_unmod = eval_self_anchor_mse(unmod, mig);
    for (int r = 0; r < 6; ++r) unmod.step_endogenous();
    auto st_post_sil_unmod = unmod.stats_ro();

    // Arm 3: CH-Life-01-TargetedCtrl (Marginal-preserving control: keep local fit intact,
    //        but apply distinct per-chart sign-flip permutation to anc_y & b_mean on odd charts
    //        so local competence marginals are 100% preserved while cross-chart operator equivalence is broken!)
    cq::CQHostSnapshot mig_ctrl = mig;
    std::mt19937 crng(170888u);
    for (int k = 0; k < mig_ctrl.cfg.K; ++k) {
        if (mig_ctrl.role[k] != cq::CHART_EMPIRICAL || (k % 2 == 0)) continue;
        float sgn[cq::D];
        for (int d = 0; d < cq::D; ++d) sgn[d] = (crng() % 2 == 0) ? 1.0f : -1.0f;
        for (int d = 0; d < cq::D; ++d) mig_ctrl.b_mean[k * cq::D + d] *= sgn[d];
        for (int a = 0; a < mig_ctrl.anc_count[k]; ++a) {
            for (int d = 0; d < cq::D; ++d) {
                mig_ctrl.anc_y[(k * cq::N_ANC + a) * cq::D + d] *= sgn[d];
                mig_ctrl.alpha[(k * cq::N_ANC + a) * cq::D + d] *= sgn[d];
            }
        }
    }
    cq::CQRuntime ctrl;
    ctrl.import_snapshot(mig_ctrl);
    for (int r = 0; r < 6; ++r) ctrl.step_endogenous();
    auto st_post_sil_ctrl = ctrl.stats_ro();

    // Arm 4: CH-New-01 (Fresh-birth Continuum-Q, zero prior history)
    cq::CQRuntime fresh;
    fresh.init(mig.cfg);
    for (int r = 0; r < 6; ++r) fresh.step_endogenous();
    auto st_post_sil_fresh = fresh.stats_ro();

    // C3: Prospective post-transition experience (identical fresh QuestioningWorld stream across all 4 arms!)
    cq::QuestioningWorld w; w.init(170555u);
    float x[cq::D], y[cq::D];
    auto feed_fresh_experience = [&](cq::CQRuntime& rt) {
        cq::QuestioningWorld wl; wl.init(170555u);
        for (int i = 0; i < 36; ++i) { wl.sample_locale(0, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { wl.sample_locale(2, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { wl.sample_locale(3, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 40; ++i) { wl.sample_prose(0, x, y); rt.observe(x, y, 0.05); }
        for (int r = 0; r < 4; ++r) rt.step_endogenous();
        // Answer any open Rashomon inquiries with true world oracle
        for (const auto& q : rt.inq) {
            if (q.status == cq::REQ_OPEN && q.origin == cq::INQ_RASHOMON_CF) {
                float y_ans[cq::D];
                wl.evaluate_counterfactual(&rt.h_center[q.chart_id * cq::D], q.query_x, y_ans);
                rt.answer_inquiry(q.req_id, y_ans, 0);
            }
        }
        for (int r = 0; r < 3; ++r) rt.step_endogenous();
    };

    feed_fresh_experience(trans);
    feed_fresh_experience(unmod);
    feed_fresh_experience(ctrl);
    feed_fresh_experience(fresh);

    auto eval_prose_heldout = [&](const cq::CQRuntime& rt) -> float {
        if (w.prose.empty()) return 0.0f;
        const auto& ps = w.prose[0];
        double tot = 0.0; int cnt = 0;
        float p[cq::D];
        for (int i = 160; i < ps.N && i < 220; ++i) {
            rt.predict_ro(&ps.X[(size_t)i * cq::D], p);
            for (int d = 0; d < cq::D; ++d) {
                float df = p[d] - ps.Y[(size_t)i * cq::D + d];
                tot += df * df;
            }
            cnt++;
        }
        return (cnt > 0) ? (float)(tot / (double)(cnt * cq::D)) : 0.0f;
    };

    auto st_final_trans = trans.stats_ro();
    auto st_final_unmod = unmod.stats_ro();
    auto st_final_ctrl  = ctrl.stats_ro();
    auto st_final_fresh = fresh.stats_ro();

    float prose_trans = eval_prose_heldout(trans);
    float prose_unmod = eval_prose_heldout(unmod);
    float prose_ctrl  = eval_prose_heldout(ctrl);
    float prose_fresh = eval_prose_heldout(fresh);

    trans.save_checkpoint("/mnt/work/v4_scratch/c17_archive/ch_life01_trans/ch_life01_trans_post.ch02");

    printf("=== Campaign 17 Track 1: CH-Life-01 Continuity Study (4-Way Matched Siblings) ===\n");
    printf("C1 Zero-Step Equiv  | Trans=%.6f  Unmod=%.6f  Diff=%.6f (ActiveCharts=%d, Gens=%d, WaitInq=%d)\n",
           c1_mse_trans, c1_mse_unmod, std::fabs(c1_mse_trans - c1_mse_unmod),
           st_pre.active_charts, st_pre.active_gens, st_pre.inq_waiting);
    printf("C2 Closed-Silence Genesis (0 new obs):\n");
    printf("  CH-Life-01-Trans        | RashomonOpens=%d  RetroRefutes=%d  RBFCharts=%d  Tension=%.3f\n",
           st_post_sil_trans.rashomon_opens_total, st_post_sil_trans.retro_refutes_total,
           st_post_sil_trans.rbf_charts, st_post_sil_trans.total_epistemic_tension);
    printf("  CH-Life-01-Unmod        | RashomonOpens=%d  RetroRefutes=%d  RBFCharts=%d  Tension=%.3f\n",
           st_post_sil_unmod.rashomon_opens_total, st_post_sil_unmod.retro_refutes_total,
           st_post_sil_unmod.rbf_charts, st_post_sil_unmod.total_epistemic_tension);
    printf("  CH-Life-01-TargetedCtrl | RashomonOpens=%d  RetroRefutes=%d  RBFCharts=%d  Tension=%.3f\n",
           st_post_sil_ctrl.rashomon_opens_total, st_post_sil_ctrl.retro_refutes_total,
           st_post_sil_ctrl.rbf_charts, st_post_sil_ctrl.total_epistemic_tension);
    printf("  CH-New-01 (Fresh Birth) | RashomonOpens=%d  RetroRefutes=%d  RBFCharts=%d  Tension=%.3f\n",
           st_post_sil_fresh.rashomon_opens_total, st_post_sil_fresh.retro_refutes_total,
           st_post_sil_fresh.rbf_charts, st_post_sil_fresh.total_epistemic_tension);
    printf("C3 Post-Transition Held-Out Prose MSE & Resolved Inquiries:\n");
    printf("  Trans=%.5f (res=%d) | Unmod=%.5f (res=%d) | Ctrl=%.5f (res=%d) | Fresh=%.5f (res=%d)\n",
           prose_trans, st_final_trans.inq_resolved_ext,
           prose_unmod, st_final_unmod.inq_resolved_ext,
           prose_ctrl,  st_final_ctrl.inq_resolved_ext,
           prose_fresh, st_final_fresh.inq_resolved_ext);

    std::ofstream f(out_json);
    f << "{\n"
      << "  \"study\": \"c17_track1_ch_life01_continuity\",\n"
      << "  \"source_checkpoint\": \"" << ch01_path << "\",\n"
      << "  \"c1_zero_step_mse_trans\": " << c1_mse_trans << ",\n"
      << "  \"c1_zero_step_mse_unmod\": " << c1_mse_unmod << ",\n"
      << "  \"c1_preserved_charts\": " << st_pre.active_charts << ",\n"
      << "  \"c1_preserved_gens\": " << st_pre.active_gens << ",\n"
      << "  \"c1_preserved_waiting_inq\": " << st_pre.inq_waiting << ",\n"
      << "  \"c2_closed_silence\": {\n"
      << "    \"trans\": {\"rashomon_opens\": " << st_post_sil_trans.rashomon_opens_total
      << ", \"retro_refutes\": " << st_post_sil_trans.retro_refutes_total
      << ", \"rbf_charts\": " << st_post_sil_trans.rbf_charts
      << ", \"tension\": " << st_post_sil_trans.total_epistemic_tension << "},\n"
      << "    \"unmod\": {\"rashomon_opens\": " << st_post_sil_unmod.rashomon_opens_total
      << ", \"retro_refutes\": " << st_post_sil_unmod.retro_refutes_total
      << ", \"rbf_charts\": " << st_post_sil_unmod.rbf_charts
      << ", \"tension\": " << st_post_sil_unmod.total_epistemic_tension << "},\n"
      << "    \"targeted_ctrl\": {\"rashomon_opens\": " << st_post_sil_ctrl.rashomon_opens_total
      << ", \"retro_refutes\": " << st_post_sil_ctrl.retro_refutes_total
      << ", \"rbf_charts\": " << st_post_sil_ctrl.rbf_charts
      << ", \"tension\": " << st_post_sil_ctrl.total_epistemic_tension << "},\n"
      << "    \"fresh_birth\": {\"rashomon_opens\": " << st_post_sil_fresh.rashomon_opens_total
      << ", \"retro_refutes\": " << st_post_sil_fresh.retro_refutes_total
      << ", \"rbf_charts\": " << st_post_sil_fresh.rbf_charts
      << ", \"tension\": " << st_post_sil_fresh.total_epistemic_tension << "}\n"
      << "  },\n"
      << "  \"c3_post_transition\": {\n"
      << "    \"prose_mse_trans\": " << prose_trans << ", \"res_trans\": " << st_final_trans.inq_resolved_ext << ",\n"
      << "    \"prose_mse_unmod\": " << prose_unmod << ", \"res_unmod\": " << st_final_unmod.inq_resolved_ext << ",\n"
      << "    \"prose_mse_ctrl\": "  << prose_ctrl  << ", \"res_ctrl\": "  << st_final_ctrl.inq_resolved_ext  << ",\n"
      << "    \"prose_mse_fresh\": " << prose_fresh << ", \"res_fresh\": " << st_final_fresh.inq_resolved_ext << "\n"
      << "  }\n"
      << "}\n";
    return 0;
}
