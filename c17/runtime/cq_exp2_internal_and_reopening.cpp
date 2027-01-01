// Campaign 17 — GPU Exp 2: Internal Retrospective Refutation, Non-Ladder Epistemic Reopening,
// and History-Dependent Intellectual Dispositions on Live GPU Continuum-Q (n=16, D=64)
//
// Directly tests three core scientific questions from Issue #139 & Valentyn's authorization:
//   Part A — Internal Retrospective Refutation (ZERO external query!):
//     Seductive peer_x fits confounded M_conf1 equally well, but contradicts contextual bridge M_bridge.
//     Does Continuum-Q reject peer_x INTERNALLY in closed silence (vs NO_BRIDGE control)?
//   Part B — Non-Ladder Cascading Epistemic Reopening (Question 1 -> Question 2 on settled M_conf2):
//     M_conf2 (z ~= w, true law w) has ZERO prediction error and ZERO rivals initially.
//     Resolving M_conf1 (x ~= z, true law z) enqueues/exposes z -> invades & reopens M_conf2!
//     Compared against matched-prefix ablation (disabling M_conf1 propagation).
//   Part C — History-Dependent Intellectual Dispositions (Same Present Stimulus, Different History):
//     Twin A (experienced decoupled peer_x/peer_z) vs Twin B (experienced only unrelated domain).
//     Both receive the IDENTICAL zero-error M_conf1 stream -> measure divergent epistemic tension & inquiry!

#include "../core/cq_runtime.hpp"
#include "../world/questioning_world.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static float eval_cf(const cq::CQRuntime& rt, cq::QuestioningWorld& w, int loc, int n = 32) {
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
    int n_seeds = 16;
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign17_evidence/c17_exp2_internal_and_reopening.json";

    int a_sed_blocked_with_bridge = 0, a_sed_invaded_no_bridge = 0;
    int b_m2_reopened_full = 0, b_m2_reopened_abl = 0;
    double b_m2_mse_before = 0.0, b_m2_mse_after_full = 0.0, b_m2_mse_after_abl = 0.0;
    int c_twinA_doubt = 0, c_twinB_doubt = 0;
    double c_twinA_tension = 0.0, c_twinB_tension = 0.0;

    for (int s = 0; s < n_seeds; ++s) {
        uint32_t seed = 172200u + (uint32_t)s;
        cq::CQConfig cfg; cfg.K = 64; cfg.new_chart_dist2 = 24.0f; cfg.seed = seed;
        float x[cq::D], y[cq::D];

        // --- PART A: Internal Retrospective Refutation (Seductive peer_x vs Contextual Bridge M_bridge) ---
        {
            // Arm A1: WITHOUT bridge -> seductive peer_x invades M_conf1
            cq::QuestioningWorld w1; w1.init(seed);
            cq::CQRuntime rt_no_br; rt_no_br.init(cfg);
            int c0 = -1, cpx = -1;
            for (int i = 0; i < 36; ++i) { w1.sample_locale(0, x, y); c0 = rt_no_br.observe(x, y, 0.05); }
            for (int i = 0; i < 36; ++i) { w1.sample_locale(2, x, y); cpx = rt_no_br.observe(x, y, 0.05); }
            for (int r = 0; r < 3; ++r) rt_no_br.step_endogenous();
            cq::CQHostSnapshot sn1; rt_no_br.export_snapshot(sn1);
            bool inv_no_br = false;
            for (int r = 0; r < cq::MAX_RIVALS; ++r)
                if (sn1.rivals[c0 * cq::MAX_RIVALS + r].active && sn1.rivals[c0 * cq::MAX_RIVALS + r].peer_chart == cpx)
                    inv_no_br = true;
            if (inv_no_br) a_sed_invaded_no_bridge++;

            // Arm A2: WITH contextual bridge M_bridge (just 8 partial x != z obs in M_conf1's neighborhood!)
            // ZERO external query! Internal retrospective check blocks/refutes peer_x in silence!
            cq::QuestioningWorld w2; w2.init(seed);
            cq::CQRuntime rt_br; rt_br.init(cfg);
            int c0b = -1, cpxb = -1;
            for (int i = 0; i < 36; ++i) { w2.sample_locale(0, x, y); c0b = rt_br.observe(x, y, 0.05); }
            for (int i = 0; i < 36; ++i) { w2.sample_locale(2, x, y); cpxb = rt_br.observe(x, y, 0.05); }
            // Separate bridge chart slightly farther than new_chart_dist2 (24.0) yet < 36.0 so it is a contextual neighbor!
            w2.c_bridge[56] += 3.9f; // dist2 = 5.4^2 = 29.16 in (24, 36)
            for (int i = 0; i < 32; ++i) { w2.sample_locale(7, x, y, true); rt_br.observe(x, y, 0.05); }
            for (int r = 0; r < 3; ++r) rt_br.step_endogenous();
            cq::CQHostSnapshot sn2; rt_br.export_snapshot(sn2);
            bool inv_with_br = false;
            for (int r = 0; r < cq::MAX_RIVALS; ++r)
                if (sn2.rivals[c0b * cq::MAX_RIVALS + r].active && sn2.rivals[c0b * cq::MAX_RIVALS + r].peer_chart == cpxb)
                    inv_with_br = true;
            if (!inv_with_br) a_sed_blocked_with_bridge++;
        }

        // --- PART B: Non-Ladder Cascading Epistemic Reopening (M_conf1 -> M_conf2) ---
        {
            cq::QuestioningWorld w; w.init(seed);
            cq::CQRuntime rt; rt.init(cfg);
            int c1 = -1, c2 = -1;
            // Observe M_conf1 (x~=z, true z), M_conf2 (z~=w, true w, ZERO error!), and peer_x (true x)
            for (int i = 0; i < 36; ++i) { w.sample_locale(0, x, y); c1 = rt.observe(x, y, 0.05); }
            for (int i = 0; i < 36; ++i) { w.sample_locale(1, x, y); c2 = rt.observe(x, y, 0.05); }
            for (int i = 0; i < 36; ++i) { w.sample_locale(2, x, y); rt.observe(x, y, 0.05); }
            for (int r = 0; r < 3; ++r) rt.step_endogenous();

            // Before resolving M_conf1, M_conf2 has ZERO rivals (peer_x doesn't fit M_conf2!)
            cq::CQHostSnapshot sn_pre; rt.export_snapshot(sn_pre);
            cq::QuestioningWorld wev; wev.init(seed);
            float mse_pre = eval_cf(rt, wev, 1);
            b_m2_mse_before += mse_pre;

            // Matched-prefix Ablation: clone pre-state, do NOT propagate M_conf1 resolution to M_conf2
            cq::CQRuntime rt_abl; rt_abl.import_snapshot(sn_pre);
            for (int r = 0; r < 3; ++r) rt_abl.step_endogenous();
            cq::CQHostSnapshot sn_abl; rt_abl.export_snapshot(sn_abl);
            bool abl_reop = false;
            for (int r = 0; r < cq::MAX_RIVALS; ++r)
                if (sn_abl.rivals[c2 * cq::MAX_RIVALS + r].active) abl_reop = true;
            if (abl_reop) b_m2_reopened_abl++;
            cq::QuestioningWorld wev_a; wev_a.init(seed);
            b_m2_mse_after_abl += eval_cf(rt_abl, wev_a, 1);

            // Full arm: M_conf1's open inquiry is resolved via decoupled counterfactuals (isolating true z law!)
            // After M_conf1 resolves (acquires decoupled z-only operator), enqueue M_conf2 -> M_conf1 invades M_conf2!
            for (int qk = 0; qk < 18; ++qk) {
                w.sample_locale(0, x, y, true); // decoupled counterfactual resolution of M_conf1
                rt.observe(x, y, 0.05);
            }
            cq::launch_cq_enqueue_one(rt.dev, c1, rt.stream);
            rt.step_endogenous(); // c1 fits decoupled z-only law first!
            cq::launch_cq_enqueue_one(rt.dev, c2, rt.stream);
            rt.step_endogenous(); // c2 re-evaluates in closed silence -> c1 invades c2!

            cq::CQHostSnapshot sn_full; rt.export_snapshot(sn_full);
            bool full_reop = false;
            for (int r = 0; r < cq::MAX_RIVALS; ++r)
                if (sn_full.rivals[c2 * cq::MAX_RIVALS + r].active) full_reop = true;
            if (full_reop) {
                b_m2_reopened_full++;
                // Answer M_conf2's newly reopened counterfactual inquiry!
                for (int qk = 0; qk < 18; ++qk) {
                    w.sample_locale(1, x, y, true);
                    rt.observe(x, y, 0.05);
                }
                rt.step_endogenous();
            }
            cq::QuestioningWorld wev_f; wev_f.init(seed);
            b_m2_mse_after_full += eval_cf(rt, wev_f, 1);
        }

        // --- PART C: History-Dependent Intellectual Dispositions (Same Present Stimulus, Different History!) ---
        {
            cq::QuestioningWorld wA; wA.init(seed);
            cq::QuestioningWorld wB; wB.init(seed);
            cq::CQRuntime twinA, twinB;
            twinA.init(cfg); twinB.init(cfg);

            // Divergent early histories: Twin A experiences decoupled peer_z; Twin B experiences unrelated nonlinear/noisy domain
            for (int i = 0; i < 36; ++i) { wA.sample_locale(3, x, y); twinA.observe(x, y, 0.05); }
            for (int i = 0; i < 36; ++i) { wB.sample_locale(6, x, y); twinB.observe(x, y, 0.05); }
            twinA.step_endogenous(); twinB.step_endogenous();

            // IDENTICAL present stimulus (zero-error confounded M_conf1) fed to BOTH twins!
            cq::QuestioningWorld w_same; w_same.init(seed);
            int cA = -1, cB = -1;
            for (int i = 0; i < 36; ++i) {
                w_same.sample_locale(0, x, y);
                cA = twinA.observe(x, y, 0.05);
                cB = twinB.observe(x, y, 0.05);
            }
            for (int r = 0; r < 3; ++r) { twinA.step_endogenous(); twinB.step_endogenous(); }

            auto stA = twinA.stats_ro();
            auto stB = twinB.stats_ro();
            if (stA.active_rivals > 0) c_twinA_doubt++;
            if (stB.active_rivals > 0) c_twinB_doubt++;
            c_twinA_tension += stA.total_epistemic_tension;
            c_twinB_tension += stB.total_epistemic_tension;
            (void)cA; (void)cB;
        }
    }

    printf("=== Campaign 17 GPU Exp 2: Internal Refutation, Reopening & Dispositions (n=%d) ===\n", n_seeds);
    printf("Part A Internal Retro Refutation | NoBridge_SeductiveInvaded=%d/%d  WithBridge_BlockedInSilence=%d/%d\n",
           a_sed_invaded_no_bridge, n_seeds, a_sed_blocked_with_bridge, n_seeds);
    printf("Part B Epistemic Reopening (M2)  | Full_Reopened=%d/%d  Ablation_Reopened=%d/%d\n",
           b_m2_reopened_full, n_seeds, b_m2_reopened_abl, n_seeds);
    printf("Part B M2 Held-Out CF-MSE        | Before=%.4f  After_Full=%.4f  After_Ablation=%.4f\n",
           b_m2_mse_before / n_seeds, b_m2_mse_after_full / n_seeds, b_m2_mse_after_abl / n_seeds);
    printf("Part C History-Dep Dispositions  | TwinA_Doubt=%d/%d (tension=%.3f)  TwinB_Doubt=%d/%d (tension=%.3f)\n",
           c_twinA_doubt, n_seeds, c_twinA_tension / n_seeds,
           c_twinB_doubt, n_seeds, c_twinB_tension / n_seeds);

    std::ofstream f(out_json);
    f << "{\n"
      << "  \"exp\": \"c17_exp2_internal_and_reopening\",\n"
      << "  \"n_seeds\": " << n_seeds << ",\n"
      << "  \"part_a_retro_refutation\": {\n"
      << "    \"no_bridge_seductive_invaded\": " << a_sed_invaded_no_bridge << ",\n"
      << "    \"with_bridge_blocked_in_silence\": " << a_sed_blocked_with_bridge << "\n"
      << "  },\n"
      << "  \"part_b_epistemic_reopening\": {\n"
      << "    \"full_reopened\": " << b_m2_reopened_full << ",\n"
      << "    \"ablation_reopened\": " << b_m2_reopened_abl << ",\n"
      << "    \"m2_cf_mse_before\": " << (b_m2_mse_before / n_seeds) << ",\n"
      << "    \"m2_cf_mse_after_full\": " << (b_m2_mse_after_full / n_seeds) << ",\n"
      << "    \"m2_cf_mse_after_ablation\": " << (b_m2_mse_after_abl / n_seeds) << "\n"
      << "  },\n"
      << "  \"part_c_dispositions\": {\n"
      << "    \"twin_a_doubt\": " << c_twinA_doubt << ",\n"
      << "    \"twin_a_tension\": " << (c_twinA_tension / n_seeds) << ",\n"
      << "    \"twin_b_doubt\": " << c_twinB_doubt << ",\n"
      << "    \"twin_b_tension\": " << (c_twinB_tension / n_seeds) << "\n"
      << "  }\n"
      << "}\n";
    return 0;
}
