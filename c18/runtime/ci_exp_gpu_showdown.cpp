// Campaign 18 — Multi-Seed GPU Showdown (n=16, D=64, Host: x299 gpu0)
// Evaluates Continuum-I against matched-information ablations across 4 hard regimes:
//   Exp 1: Zero-Peer Superposed Imagination (Full vs NoImagination vs NoInteraction)
//   Exp 2: Productive WRONG Imaginations + Zero-Oracle Rare-Event Capture (Full vs NoResonance vs NoInteraction)
//   Exp 3: True Matched-Information Propagation-Only Ablation for GPU-Native Q1 -> Q2 Renewal
//   Exp 4: False Analogy Resistance + Earned Quiet (Identifiable & NoisyTV)

#include "../core/ci_runtime.hpp"
#include "../world/imagination_world.hpp"
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

using namespace c18;

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_evidence/c18_gpu_showdown.json";
    const int N_SEEDS = 16;

    double e1_full = 0, e1_no_imag = 0, e1_no_inter = 0;
    double e2_full = 0, e2_no_res = 0, e2_no_inter = 0;
    double e2_caps_full = 0, e2_sat_full = 0;
    int e3_renew_on = 0, e3_renew_off = 0;
    double e3_q2_tens_on = 0, e3_q2_tens_off = 0;
    double e4_false_orig_delta = 0, e4_false_cf = 0;
    int e4_ident_fp = 0, e4_noisy_fp = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        uint32_t s = 18501 + seed * 73;

        // Helper to run Exp 1 (Zero-Peer Superposed) with chosen ablation flags
        auto run_exp1 = [&](int en_imag, int en_inter) {
            CIConfig cfg; cfg.K = 64;
            cfg.enable_imagination = en_imag;
            cfg.enable_imag_interaction = en_inter;
            CIRuntime rt(cfg);
            ImaginationWorld w(s);
            std::vector<float> x, y;
            for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            int k_sup = -1;
            for (int i = 0; i < 24; ++i) { w.sample(2, false, x, y); k_sup = rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            // 4 prospective natural observations along U[2]
            for (int i = 0; i < 4; ++i) { w.sample(2, true, x, y); rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            float e = 0.0f; std::vector<float> yp(CI_D);
            for (int t = 0; t < 16; ++t) {
                w.sample(2, true, x, y, 0.0f);
                rt.predict_chart_ro(k_sup, x.data(), yp.data());
                e += vec_mse(yp, y);
            }
            return e / 16.0f;
        };
        e1_full += run_exp1(1, 1);
        e1_no_imag += run_exp1(0, 0);
        e1_no_inter += run_exp1(1, 0);

        // Exp 2: Productive WRONG Imaginations + Zero-Oracle Rare-Event Capture
        // 200-step stream on M_WRONG with ONLY 6 rare U[2] events buried inside!
        // Because core ring has 24 slots, without resonance capture routine events overwrite the rare ones!
        auto run_exp2 = [&](int en_inter, int en_res, uint64_t* out_caps, float* out_sat) {
            CIConfig cfg; cfg.K = 64;
            cfg.enable_imag_interaction = en_inter;
            cfg.enable_resonance_capture = en_res;
            CIRuntime rt(cfg);
            ImaginationWorld w(s + 11);
            std::vector<float> x, y;
            for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            int k_wr = -1;
            for (int i = 0; i < 24; ++i) { w.sample(3, false, x, y); k_wr = rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            float t_pre = rt.h_tension[k_wr];

            // 6 rare events arrive early (t = 5, 15, 25, 35, 45, 55), followed by 140 routine events!
            for (int t = 0; t < 200; ++t) {
                bool rare = (t < 60 && t % 10 == 5);
                w.sample(3, rare, x, y);
                rt.observe(x.data(), y.data());
                if ((t + 1) % 20 == 0) rt.settle_endogenous(3);
            }
            rt.settle_endogenous(4);
            if (out_caps) *out_caps = rt.stat_resonance_captures;
            if (out_sat) *out_sat = (t_pre > 1e-4f) ? (rt.h_tension[k_wr] / t_pre) : 1.0f;

            float e = 0.0f; std::vector<float> yp(CI_D);
            for (int t = 0; t < 16; ++t) {
                w.sample(3, true, x, y, 0.0f);
                rt.predict_chart_ro(k_wr, x.data(), yp.data());
                e += vec_mse(yp, y);
            }
            return e / 16.0f;
        };
        uint64_t caps = 0; float sat = 0.0f;
        e2_full += run_exp2(1, 1, &caps, &sat);
        e2_caps_full += (double)caps;
        e2_sat_full += sat;
        e2_no_res += run_exp2(1, 0, nullptr, nullptr);
        e2_no_inter += run_exp2(0, 1, nullptr, nullptr);

        // Exp 3: True Matched-Information Propagation-Only Ablation (GPU-native Q1 -> Q2 Renewal)
        // Both arms receive the EXACT same observations! Only enable_reverse_renewal differs!
        auto run_exp3 = [&](int en_rev, int& out_renewed, double& out_q2_tens) {
            CIConfig cfg; cfg.K = 64;
            cfg.enable_reverse_renewal = en_rev;
            CIRuntime rt(cfg);
            ImaginationWorld w(s + 23);
            std::vector<float> x, y;
            for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
            int k1 = -1, k2 = -1;
            for (int i = 0; i < 24; ++i) { w.sample(2, false, x, y); k1 = rt.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(3, false, x, y); k2 = rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            // Reset k2's tension artificially? NO! Instead, observe k2 FIRST (before P1 exists -> k2 has 0 tension!),
            // then observe P1, then observe k1 (which opens & resolves U[2] -> GPU renews k2!).
            CIRuntime rt_clean(cfg);
            for (int i = 0; i < 24; ++i) { w.sample(3, false, x, y); k2 = rt_clean.observe(x.data(), y.data()); }
            rt_clean.settle_endogenous(4); // k2 has 0 tension because no peer with U[2] existed yet!
            for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt_clean.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(2, false, x, y); k1 = rt_clean.observe(x.data(), y.data()); }
            rt_clean.settle_endogenous(4); // k1 opens tension; k2 is STILL untouched (0 tension)!
            // Now k1 receives 4 rare U[2] events (k2 is NEVER touched by host!)
            for (int i = 0; i < 4; ++i) { w.sample(2, true, x, y); rt_clean.observe(x.data(), y.data()); }
            std::vector<CIEvent> evs;
            rt_clean.settle_endogenous(6, &evs);
            bool hit = false;
            for (const auto& e : evs) if (e.kind == EVT_REVERSE_RENEWAL && e.chart_k == k2) hit = true;
            if (hit) out_renewed++;
            out_q2_tens += rt_clean.h_tension[k2];
        };
        run_exp3(1, e3_renew_on, e3_q2_tens_on);
        run_exp3(0, e3_renew_off, e3_q2_tens_off);

        // Exp 4: False analogy + Earned Quiet
        {
            CIConfig cfg; cfg.K = 64;
            CIRuntime rt(cfg);
            ImaginationWorld w(s + 37);
            std::vector<float> x, y;
            for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); rt.observe(x.data(), y.data()); }
            int kf = -1, kid = -1, kno = -1;
            for (int i = 0; i < 24; ++i) { w.sample(4, false, x, y); kf = rt.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(5, false, x, y); kid = rt.observe(x.data(), y.data()); }
            for (int i = 0; i < 24; ++i) { w.sample(6, false, x, y); kno = rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            if (rt.h_tension[kid] > 0.05f) e4_ident_fp++;
            if (rt.h_tension[kno] > 0.05f || rt.h_is_structured[kno]) e4_noisy_fp++;

            auto eval_orig = [&]() {
                float e = 0; std::vector<float> yp(CI_D);
                for (int t = 0; t < 12; ++t) {
                    w.sample(4, false, x, y, 0.0f); rt.predict_chart_ro(kf, x.data(), yp.data()); e += vec_mse(yp, y);
                }
                return e / 12.0f;
            };
            float p0 = eval_orig();
            // 1 seductive probe + 5 true probes
            w.sample(4, true, x, y); for (int d = 0; d < CI_D; ++d) y[d] += w.V[1][d];
            rt.observe(x.data(), y.data());
            for (int i = 0; i < 5; ++i) { w.sample(4, true, x, y); rt.observe(x.data(), y.data()); }
            rt.settle_endogenous(4);
            e4_false_orig_delta += std::fabs(eval_orig() - p0);
            float cf = 0; std::vector<float> yp(CI_D);
            for (int t = 0; t < 12; ++t) {
                w.sample(4, true, x, y, 0.0f); rt.predict_chart_ro(kf, x.data(), yp.data()); cf += vec_mse(yp, y);
            }
            e4_false_cf += cf / 12.0f;
        }
    }

    e1_full /= N_SEEDS; e1_no_imag /= N_SEEDS; e1_no_inter /= N_SEEDS;
    e2_full /= N_SEEDS; e2_no_res /= N_SEEDS; e2_no_inter /= N_SEEDS;
    e2_caps_full /= N_SEEDS; e2_sat_full /= N_SEEDS;
    e3_q2_tens_on /= N_SEEDS; e3_q2_tens_off /= N_SEEDS;
    e4_false_orig_delta /= N_SEEDS; e4_false_cf /= N_SEEDS;

    std::printf("=== Campaign 18 Multi-Seed GPU Showdown (n=%d, D=%d) ===\n", N_SEEDS, CI_D);
    std::printf("Exp1 Zero-Peer Superposed CF-MSE: Full=%.5f | NoInteract=%.5f | NoImag=%.5f (%.1fx vs NoImag)\n",
                e1_full, e1_no_inter, e1_no_imag, e1_no_imag / (e1_full + 1e-12));
    std::printf("Exp2 Wrong-Imag Natural Resonance CF-MSE: Full=%.5f (caps=%.1f, sat=%.3f) | NoRes=%.5f | NoInteract=%.5f (%.1fx vs NoRes)\n",
                e2_full, e2_caps_full, e2_sat_full, e2_no_res, e2_no_inter, e2_no_res / (e2_full + 1e-12));
    std::printf("Exp3 Matched-Info Reverse Renewal Q1->Q2: ON=%d/%d (Q2_tens=%.3f) | OFF=%d/%d (Q2_tens=%.3f)\n",
                e3_renew_on, N_SEEDS, e3_q2_tens_on, e3_renew_off, N_SEEDS, e3_q2_tens_off);
    std::printf("Exp4 False Analogy & Quiet: orig_delta=%.6f, false_cf=%.5f | IdentFP=%d/%d | NoisyTV_FP=%d/%d\n",
                e4_false_orig_delta, e4_false_cf, e4_ident_fp, N_SEEDS, e4_noisy_fp, N_SEEDS);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"D\": " << CI_D << ",\n"
        << "  \"exp1_zero_peer_superposed\": {\"Full\": " << e1_full << ", \"NoInteract\": " << e1_no_inter << ", \"NoImag\": " << e1_no_imag << "},\n"
        << "  \"exp2_wrong_imag_resonance\": {\"Full\": " << e2_full << ", \"NoResonance\": " << e2_no_res << ", \"NoInteract\": " << e2_no_inter
        << ", \"mean_caps\": " << e2_caps_full << ", \"satiation_ratio\": " << e2_sat_full << "},\n"
        << "  \"exp3_matched_info_renewal\": {\"ON_hits\": " << e3_renew_on << ", \"ON_q2_tens\": " << e3_q2_tens_on
        << ", \"OFF_hits\": " << e3_renew_off << ", \"OFF_q2_tens\": " << e3_q2_tens_off << "},\n"
        << "  \"exp4_integrity_and_quiet\": {\"false_orig_delta\": " << e4_false_orig_delta << ", \"false_cf_mse\": " << e4_false_cf
        << ", \"ident_fp\": " << e4_ident_fp << ", \"noisy_tv_fp\": " << e4_noisy_fp << "}\n"
        << "}\n";
    return 0;
}
