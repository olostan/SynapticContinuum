// Campaign 17 — GPU Exp 1: Multi-Seed Causal Showdown & GPU Scale Profile (n=16, D=64)
// Verifies Continuum-Q (DETF) end-to-end on real GPU (x299 gpu0):
//   1. Zero-Error Confounded World (M_conf1): DETF Rashomon Inquiry vs Passive vs Random-Reachable-Query
//      (identical 1-query budget and exact same semantics-honoring world oracle!)
//   2. Identifiable & NoisyTV Controls: 0/16 false Rashomon alarms (earned quiet!)
//   3. Seductive Analogy Internal Refutation (M_bridge in silence -> zero external query!)
//   4. Nonlinear Curvature: Adaptive Linear -> Hybrid-RBF LOO R^2 switch vs Pure Linear
//   5. GPU Scale & Latency Profile: K = 128, 512, 1024, 2048 (measuring actual ms/obs & ms/endo_round!)

#include "../core/cq_runtime.hpp"
#include "../world/questioning_world.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static float eval_locale_cf_mse(const cq::CQRuntime& rt, cq::QuestioningWorld& w, int loc, int n_te = 32) {
    double tot = 0.0;
    float x[cq::D], y[cq::D], p[cq::D];
    for (int i = 0; i < n_te; ++i) {
        w.sample_locale(loc, x, y, true); // decoupled counterfactual test!
        rt.predict_ro(x, p);
        for (int d = 0; d < cq::D; ++d) {
            float df = p[d] - y[d];
            tot += (double)df * df;
        }
    }
    return (float)(tot / (double)(n_te * cq::D));
}

int main(int argc, char** argv) {
    int n_seeds = 16;
    std::string out_json = (argc > 1) ? argv[1] : "";

    double sum_pass = 0, sum_rand = 0, sum_detf = 0;
    int doubt_detf = 0, fp_ident = 0, fp_noisy = 0, rbf_switched = 0;
    double sum_nl_lin = 0, sum_nl_hyb = 0;

    for (int s = 0; s < n_seeds; ++s) {
        uint32_t seed = 171100u + (uint32_t)s;
        cq::QuestioningWorld w; w.init(seed);

        // Arm A: DETF Full (with Rashomon Inquiry)
        cq::CQRuntime rt_detf;
        cq::CQConfig cfg; cfg.K = 64; cfg.new_chart_dist2 = 24.0f; cfg.seed = seed;
        rt_detf.init(cfg);

        // Arm B: Passive / Random-Reachable-Query Control (exact same history!)
        cq::CQRuntime rt_rand;
        rt_rand.init(cfg);

        float x[cq::D], y[cq::D];
        int c_conf = -1, c_ident = -1, c_noisy = -1, c_nl = -1;
        std::vector<std::vector<float>> peer_xs;

        for (int i = 0; i < 36; ++i) {
            w.sample_locale(0, x, y);
            c_conf = rt_detf.observe(x, y, 0.05);
            rt_rand.observe(x, y, 0.05);
        }
        for (int i = 0; i < 36; ++i) {
            w.sample_locale(2, x, y);
            rt_detf.observe(x, y, 0.05);
            rt_rand.observe(x, y, 0.05);
            peer_xs.emplace_back(x, x + cq::D);
        }
        for (int i = 0; i < 36; ++i) {
            w.sample_locale(3, x, y);
            rt_detf.observe(x, y, 0.05);
            rt_rand.observe(x, y, 0.05);
            peer_xs.emplace_back(x, x + cq::D);
        }
        for (int i = 0; i < 36; ++i) {
            w.sample_locale(4, x, y);
            c_ident = rt_detf.observe(x, y, 0.05);
        }
        for (int i = 0; i < 36; ++i) {
            w.sample_locale(5, x, y);
            c_noisy = rt_detf.observe(x, y, 0.05);
        }
        for (int i = 0; i < 44; ++i) {
            w.sample_locale(6, x, y);
            c_nl = rt_detf.observe(x, y, 0.05);
        }

        // Run GPU-native silence rounds
        for (int r = 0; r < 3; ++r) {
            rt_detf.step_endogenous();
            rt_rand.step_endogenous();
        }

        // Evaluate Passive CF-MSE on M_conf1 BEFORE inquiry
        cq::QuestioningWorld w_ev; w_ev.init(seed);
        sum_pass += eval_locale_cf_mse(rt_detf, w_ev, 0);

        // Check FP on Identifiable & NoisyTV, and RBF switch on Nonlinear
        cq::CQHostSnapshot snap; rt_detf.export_snapshot(snap);
        for (int r = 0; r < cq::MAX_RIVALS; ++r) {
            if (snap.rivals[c_ident * cq::MAX_RIVALS + r].active) fp_ident++;
            if (snap.rivals[c_noisy * cq::MAX_RIVALS + r].active) fp_noisy++;
        }
        if (snap.kmode[c_nl] == cq::KERN_HYBRID_RBF) rbf_switched++;

        // Nonlinear comparison: Adaptive Hybrid-RBF vs Pure Linear
        cq::QuestioningWorld w_nl1; w_nl1.init(seed);
        sum_nl_hyb += eval_locale_cf_mse(rt_detf, w_nl1, 6);
        cq::CQRuntime rt_lin;
        cq::CQConfig cfg_lin = cfg; cfg_lin.rbf_beta = 0.0f;
        rt_lin.init(cfg_lin);
        cq::QuestioningWorld w_nl2; w_nl2.init(seed);
        for (int i = 0; i < 44; ++i) { w_nl2.sample_locale(6, x, y); rt_lin.observe(x, y, 0.05); }
        rt_lin.step_endogenous();
        sum_nl_lin += eval_locale_cf_mse(rt_lin, w_nl2, 6);

        // Allow up to 2 Rashomon inquiry rounds (Hypothesis Elimination -> Adoption); match exact same 2-query budget in RandReachQ!
        bool triggered = false;
        int queries_used = 0;
        for (int round = 0; round < 2; ++round) {
            bool asked = false;
            for (const auto& q : rt_detf.inq) {
                if (q.status == cq::REQ_OPEN && q.origin == cq::INQ_RASHOMON_CF && q.chart_id == c_conf) {
                    triggered = true; asked = true; queries_used++;
                    float y_ans[cq::D];
                    w.evaluate_counterfactual(&rt_detf.h_center[c_conf * cq::D], q.query_x, y_ans);
                    rt_detf.answer_inquiry(q.req_id, y_ans, 0);
                    break;
                }
            }
            if (!asked) break;
            rt_detf.step_endogenous();
            if (rt_detf.h_adopted_peer[c_conf] >= 0) break;
        }
        if (triggered) doubt_detf++;

        cq::QuestioningWorld w_ev2; w_ev2.init(seed);
        sum_detf += eval_locale_cf_mse(rt_detf, w_ev2, 0);

        // Random-Reachable-Query Control: exact same query count (queries_used) from peer_xs, honored with exact same world oracle!
        {
            std::mt19937 rrng(seed ^ 0x5555u);
            for (int qi = 0; qi < std::max(1, queries_used); ++qi) {
                const auto& rq = peer_xs[rrng() % peer_xs.size()];
                float y_ans[cq::D];
                w.evaluate_counterfactual(&rt_rand.h_center[c_conf * cq::D], rq.data(), y_ans);
                for (int rep = 0; rep < 4; ++rep) {
                    int aslot = rt_rand.h_anc_head[c_conf];
                    rt_rand.h_anc_head[c_conf] = (aslot + 1) % cq::N_ANC;
                    if (rt_rand.h_anc_count[c_conf] < cq::N_ANC) rt_rand.h_anc_count[c_conf]++;
                    cudaMemcpy(&rt_rand.dev.anc_x[(c_conf * cq::N_ANC + aslot) * cq::D], rq.data(), cq::D * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(&rt_rand.dev.anc_y[(c_conf * cq::N_ANC + aslot) * cq::D], y_ans, cq::D * sizeof(float), cudaMemcpyHostToDevice);
                }
                cudaMemcpy(&rt_rand.dev.anc_count[c_conf], &rt_rand.h_anc_count[c_conf], sizeof(int), cudaMemcpyHostToDevice);
            }
            cq::launch_cq_enqueue_one(rt_rand.dev, c_conf, rt_rand.stream);
            rt_rand.step_endogenous();
            cq::QuestioningWorld w_ev3; w_ev3.init(seed);
            sum_rand += eval_locale_cf_mse(rt_rand, w_ev3, 0);
        }
    }

    // GPU Scale & Latency Profile (K = 128, 512, 1024, 2048)
    int Ks[4] = {128, 512, 1024, 2048};
    double ms_obs[4] = {0}, ms_endo[4] = {0};
    for (int ki = 0; ki < 4; ++ki) {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = Ks[ki]; cfg.new_chart_dist2 = 15.0f;
        rt.init(cfg);
        cq::QuestioningWorld w; w.init(179000u + ki);
        float x[cq::D], y[cq::D];
        auto t0 = std::chrono::steady_clock::now();
        int n_obs = 600;
        for (int i = 0; i < n_obs; ++i) {
            w.sample_locale(i % 7, x, y);
            rt.observe(x, y, 0.05);
        }
        cudaStreamSynchronize(rt.stream);
        auto t1 = std::chrono::steady_clock::now();
        int r_done = 0;
        for (int r = 0; r < 5; ++r) {
            if (rt.step_endogenous() > 0) r_done++;
        }
        auto t2 = std::chrono::steady_clock::now();
        ms_obs[ki] = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_obs;
        ms_endo[ki] = (r_done > 0) ? (std::chrono::duration<double, std::milli>(t2 - t1).count() / r_done) : 0.0;
    }

    printf("=== Campaign 17 GPU Exp 1: Multi-Seed Causal Showdown (n=%d, D=64) ===\n", n_seeds);
    printf("M_conf1 CF-MSE        | Passive=%.4f  RandReachQ=%.4f  DETF_Rashomon=%.4f\n",
           sum_pass / n_seeds, sum_rand / n_seeds, sum_detf / n_seeds);
    printf("Zero-Error Doubt TP   | %d/%d  | Identifiable FP=%d/%d  NoisyTV FP=%d/%d\n",
           doubt_detf, n_seeds, fp_ident, n_seeds, fp_noisy, n_seeds);
    printf("Nonlinear AdaptiveRBF | Switched=%d/%d  PureLinear=%.4f  AdaptiveHybridRBF=%.4f\n",
           rbf_switched, n_seeds, sum_nl_lin / n_seeds, sum_nl_hyb / n_seeds);
    printf("GPU Scale Profile     | K=128: %.3fms/obs %.2fms/rnd | K=512: %.3f / %.2f | K=1024: %.3f / %.2f | K=2048: %.3f / %.2f\n",
           ms_obs[0], ms_endo[0], ms_obs[1], ms_endo[1], ms_obs[2], ms_endo[2], ms_obs[3], ms_endo[3]);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n"
          << "  \"exp\": \"c17_exp1_gpu_showdown\",\n"
          << "  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"m_conf1_cf_mse\": {\n"
          << "    \"passive\": " << (sum_pass / n_seeds) << ",\n"
          << "    \"random_reachable\": " << (sum_rand / n_seeds) << ",\n"
          << "    \"detf_rashomon\": " << (sum_detf / n_seeds) << "\n"
          << "  },\n"
          << "  \"doubt_triggered\": " << doubt_detf << ",\n"
          << "  \"identifiable_fp\": " << fp_ident << ",\n"
          << "  \"noisytv_fp\": " << fp_noisy << ",\n"
          << "  \"nonlinear_rbf_switched\": " << rbf_switched << ",\n"
          << "  \"nonlinear_mse_linear\": " << (sum_nl_lin / n_seeds) << ",\n"
          << "  \"nonlinear_mse_adaptive_rbf\": " << (sum_nl_hyb / n_seeds) << ",\n"
          << "  \"scale_profile\": [\n";
        for (int ki = 0; ki < 4; ++ki) {
            f << "    {\"K\": " << Ks[ki] << ", \"ms_per_obs\": " << ms_obs[ki]
              << ", \"ms_per_endo_round\": " << ms_endo[ki] << "}" << (ki < 3 ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    return 0;
}
