// Campaign 17 — Live Matched-Prefix Sibling Fork Probe on Archived CH-Life-02 Checkpoints
// Runs strictly on gpu0 from an archived .ch02 checkpoint of CH-Life-02 (NEVER touches live CH-Life-02 on gpu1!).
// Compares 4 matched-prefix causal siblings exposed to an identical fresh confounded + nonlinear + NoisyTV probe:
//   1. SIB_FULL_DETF    (Full Continuum-Q: Rashomon + Adaptive RBF + LOO R^2 gate)
//   2. SIB_NO_RASHOMON  (Rashomon disabled -> isolates causal value of zero-error doubt!)
//   3. SIB_LINEAR_ONLY  (rbf_beta = 0 -> isolates causal value of adaptive local kernel!)
//   4. SIB_NO_SILENCE   (Zero endogenous steps -> isolates causal value of closed-silence processing!)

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
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <ckpt.ch02> <out.json> [probe_seed]\n", argv[0]);
        return 1;
    }
    std::string ckpt = argv[1];
    std::string out_json = argv[2];
    uint32_t pseed = (argc > 3) ? (uint32_t)std::strtoul(argv[3], nullptr, 10) : 178801u;

    cq::CQHostSnapshot base;
    std::string err;
    if (!cq::load_ch02_verified(ckpt, base, -1, &err)) {
        fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }

    struct ArmOut {
        const char* name;
        float cf_conf = 0, cf_nl = 0;
        int rash_opens = 0, inq_res = 0, rbf_cnt = 0, noisy_fp = 0;
    };

    auto run_arm = [&](const char* name, bool no_rash, bool lin_only, bool no_sil) -> ArmOut {
        cq::CQHostSnapshot s = base;
        if (no_rash) s.cfg.rashomon_fit_tol = -1.0f;
        if (lin_only) s.cfg.rbf_beta = 0.0f;
        cq::CQRuntime rt;
        rt.import_snapshot(s);
        int base_rash = rt.rashomon_opens_total;
        int base_res = rt.stats_ro().inq_resolved_ext;

        // Fresh unseen probe world (novel locales shifted into free space)
        cq::QuestioningWorld w; w.init(pseed);
        // Shift centers slightly so they form fresh late-life memories without overwriting childhood charts
        for (int d = 48; d < cq::D; ++d) {
            w.c_conf1[d] *= -1.0f; w.c_peer_x[d] *= -1.0f; w.c_peer_z[d] *= -1.0f;
            w.c_noisy[d] *= -1.0f; w.c_nonlin[d] *= -1.0f;
        }
        float x[cq::D], y[cq::D];
        int c_conf = -1, c_noisy = -1;
        for (int i = 0; i < 36; ++i) { w.sample_locale(0, x, y); c_conf = rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { w.sample_locale(2, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { w.sample_locale(3, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { w.sample_locale(5, x, y); c_noisy = rt.observe(x, y, 0.05); }
        for (int i = 0; i < 44; ++i) { w.sample_locale(6, x, y); rt.observe(x, y, 0.05); }

        if (!no_sil) {
            for (int r = 0; r < 3; ++r) rt.step_endogenous();
            for (int round = 0; round < 2; ++round) {
                bool asked = false;
                for (const auto& q : rt.inq) {
                    if (q.status == cq::REQ_OPEN && q.origin == cq::INQ_RASHOMON_CF && q.chart_id == c_conf) {
                        asked = true;
                        float y_ans[cq::D];
                        w.evaluate_counterfactual(&rt.h_center[c_conf * cq::D], q.query_x, y_ans);
                        rt.answer_inquiry(q.req_id, y_ans, 0);
                        break;
                    }
                }
                if (!asked) break;
                rt.step_endogenous();
                if (rt.h_adopted_peer[c_conf] >= 0) break;
            }
        }

        auto st = rt.stats_ro();
        cq::CQHostSnapshot post; rt.export_snapshot(post);
        int nfp = 0;
        if (c_noisy >= 0) {
            for (int r = 0; r < cq::MAX_RIVALS; ++r)
                if (post.rivals[c_noisy * cq::MAX_RIVALS + r].active) nfp++;
        }

        ArmOut o;
        o.name = name;
        o.cf_conf = eval_loc(rt, w, 0);
        o.cf_nl   = eval_loc(rt, w, 6);
        o.rash_opens = st.rashomon_opens_total - base_rash;
        o.inq_res = st.inq_resolved_ext - base_res;
        o.rbf_cnt = st.rbf_charts;
        o.noisy_fp = nfp;
        return o;
    };

    ArmOut a_full = run_arm("SIB_FULL_DETF", false, false, false);
    ArmOut a_nor  = run_arm("SIB_NO_RASHOMON", true, false, false);
    ArmOut a_lin  = run_arm("SIB_LINEAR_ONLY", false, true, false);
    ArmOut a_nos  = run_arm("SIB_NO_SILENCE", false, false, true);

    printf("=== Live Matched-Prefix Sibling Fork (%s | parent_obs=%llu) ===\n",
           ckpt.c_str(), (unsigned long long)base.obs_count);
    for (const auto& a : {a_full, a_nor, a_lin, a_nos}) {
        printf("  %-16s | CF_Conf=%.4f  CF_Nonlin=%.4f  dRash=%d  dRes=%d  RBF=%d  NoisyFP=%d\n",
               a.name, a.cf_conf, a.cf_nl, a.rash_opens, a.inq_res, a.rbf_cnt, a.noisy_fp);
    }

    std::ofstream f(out_json);
    f << "{\n  \"checkpoint\": \"" << ckpt << "\",\n"
      << "  \"parent_obs\": " << base.obs_count << ",\n"
      << "  \"parent_phys_s\": " << base.phys_time_s << ",\n"
      << "  \"arms\": [\n";
    ArmOut arr[4] = {a_full, a_nor, a_lin, a_nos};
    for (int i = 0; i < 4; ++i) {
        f << "    {\"name\":\"" << arr[i].name << "\",\"cf_conf\":" << arr[i].cf_conf
          << ",\"cf_nl\":" << arr[i].cf_nl << ",\"d_rash\":" << arr[i].rash_opens
          << ",\"d_res\":" << arr[i].inq_res << ",\"rbf_charts\":" << arr[i].rbf_cnt
          << ",\"noisy_fp\":" << arr[i].noisy_fp << "}" << (i < 3 ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    return 0;
}
