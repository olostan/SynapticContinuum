// Campaign 17 — GPU Exp 3: Live Diagnosis & Cure of Sparse-Slot Stride Blind Spot on CH-Life-02 (m90)
// Loads CH-Life-02's real 90-minute K=1024 checkpoint (ch_life02_m90.ch02, 12 active charts) on gpu0
// and compares TWO matched-prefix siblings with ZERO new observations on CH-Life-02's own M_conf2:
//   Arm 1: SIB_UNMOD_STRIDED_K1024 (use_compact_peer_index = 0, exact live CH-Life-02 behavior)
//   Arm 2: SIB_COMPACT_ACTIVE_INDEX (use_compact_peer_index = 1, scans compact active_ids[] in VRAM!)
// Also compares both on a fresh late-life confounded probe at K=1024!

#include "../core/cq_runtime.hpp"
#include "../world/questioning_world.hpp"
#include <cstdio>
#include <fstream>
#include <string>

static float eval_loc(const cq::CQRuntime& rt, cq::QuestioningWorld& w, int loc, int n = 32) {
    double tot = 0.0;
    float x[cq::D], y[cq::D], p[cq::D];
    for (int i = 0; i < n; ++i) {
        w.sample_locale(loc, x, y, true);
        rt.predict_ro(x, p);
        for (int d = 0; d < cq::D; ++d) { float df = p[d] - y[d]; tot += df * df; }
    }
    return (float)(tot / (double)(n * cq::D));
}

int main(int argc, char** argv) {
    std::string ckpt = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/c17_archive/ch_life02/ch_life02_m90.ch02";
    std::string out_json = (argc > 2) ? argv[2] : "docs/campaign17_evidence/c17_exp3_compact_index_fork_m90.json";

    cq::CQHostSnapshot base;
    std::string err;
    if (!cq::load_ch02_verified(ckpt, base, -1, &err)) {
        fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }

    auto run_arm = [&](bool compact) {
        cq::CQRuntime rt;
        rt.import_snapshot(base);
        rt.use_compact_peer_index = compact ? 1 : 0;

        // Re-enqueue CH-Life-02's existing 12 charts in CLOSED SILENCE (ZERO new observations!)
        for (int k = 0; k < rt.cfg.K; ++k)
            if (rt.h_role[k] == cq::CHART_EMPIRICAL && rt.h_anc_count[k] >= 12)
                cq::launch_cq_enqueue_one(rt.dev, k, rt.stream);
        rt.step_endogenous();
        auto st_sil = rt.stats_ro();

        // Now test CH-Life-02's OWN M_conf2 (reconstructing world with seed=170501)
        cq::QuestioningWorld w0; w0.init(170501u);
        float m_conf2_before = eval_loc(rt, w0, 1);

        // Answer any open Rashomon inquiry on CH-Life-02's own charts!
        int own_resolved = 0;
        for (int rnd = 0; rnd < 2; ++rnd) {
            bool asked = false;
            for (const auto& q : rt.inq) {
                if (q.status == cq::REQ_OPEN && q.origin == cq::INQ_RASHOMON_CF) {
                    asked = true;
                    float y_ans[cq::D];
                    w0.evaluate_counterfactual(&rt.h_center[q.chart_id * cq::D], q.query_x, y_ans);
                    if (rt.answer_inquiry(q.req_id, y_ans, 0)) own_resolved++;
                }
            }
            if (!asked) break;
            rt.step_endogenous();
        }
        cq::QuestioningWorld w0b; w0b.init(170501u);
        float m_conf2_after = eval_loc(rt, w0b, 1);

        // Also test fresh late-life confounded probe at K=1024!
        cq::QuestioningWorld wf; wf.init(178890u);
        for (int d = 48; d < cq::D; ++d) {
            wf.c_conf1[d] *= -1.0f; wf.c_peer_x[d] *= -1.0f; wf.c_peer_z[d] *= -1.0f;
        }
        float x[cq::D], y[cq::D];
        int c_late = -1;
        for (int i = 0; i < 36; ++i) { wf.sample_locale(0, x, y); c_late = rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { wf.sample_locale(2, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { wf.sample_locale(3, x, y); rt.observe(x, y, 0.05); }
        for (int r = 0; r < 2; ++r) rt.step_endogenous();
        int late_res = 0;
        for (int rnd = 0; rnd < 2; ++rnd) {
            bool asked = false;
            for (const auto& q : rt.inq) {
                if (q.status == cq::REQ_OPEN && q.origin == cq::INQ_RASHOMON_CF && q.chart_id == c_late) {
                    asked = true;
                    float y_ans[cq::D];
                    wf.evaluate_counterfactual(&rt.h_center[c_late * cq::D], q.query_x, y_ans);
                    if (rt.answer_inquiry(q.req_id, y_ans, 0)) late_res++;
                    break;
                }
            }
            if (!asked) break;
            rt.step_endogenous();
            if (rt.h_adopted_peer[c_late] >= 0) break;
        }
        float late_cf = eval_loc(rt, wf, 0);

        struct Res { int sil_rash, own_res, late_res; float conf2_pre, conf2_post, late_cf; };
        return Res{st_sil.rashomon_opens_total, own_resolved, late_res, m_conf2_before, m_conf2_after, late_cf};
    };

    auto r_str = run_arm(false);
    auto r_cmp = run_arm(true);

    printf("=== Campaign 17 GPU Exp 3: Compact Active-Chart Index Cure on CH-Life-02 m90 (K=1024) ===\n");
    printf("SIB_UNMOD_STRIDED_K1024  | SilenceRash=%d  OwnRes=%d  M_conf2: %.4f -> %.4f | LateCF=%.4f (res=%d)\n",
           r_str.sil_rash, r_str.own_res, r_str.conf2_pre, r_str.conf2_post, r_str.late_cf, r_str.late_res);
    printf("SIB_COMPACT_ACTIVE_INDEX | SilenceRash=%d  OwnRes=%d  M_conf2: %.4f -> %.4f | LateCF=%.4f (res=%d)\n",
           r_cmp.sil_rash, r_cmp.own_res, r_cmp.conf2_pre, r_cmp.conf2_post, r_cmp.late_cf, r_cmp.late_res);

    std::ofstream f(out_json);
    f << "{\n  \"exp\": \"c17_exp3_compact_index_fork_m90\",\n  \"checkpoint\": \"" << ckpt << "\",\n"
      << "  \"strided_k1024\": {\"sil_rash\":" << r_str.sil_rash << ",\"own_res\":" << r_str.own_res
      << ",\"conf2_pre\":" << r_str.conf2_pre << ",\"conf2_post\":" << r_str.conf2_post
      << ",\"late_cf\":" << r_str.late_cf << ",\"late_res\":" << r_str.late_res << "},\n"
      << "  \"compact_active_index\": {\"sil_rash\":" << r_cmp.sil_rash << ",\"own_res\":" << r_cmp.own_res
      << ",\"conf2_pre\":" << r_cmp.conf2_pre << ",\"conf2_post\":" << r_cmp.conf2_post
      << ",\"late_cf\":" << r_cmp.late_cf << ",\"late_res\":" << r_cmp.late_res << "}\n}\n";
    return 0;
}
