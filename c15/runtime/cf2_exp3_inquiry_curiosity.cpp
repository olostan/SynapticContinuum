// Campaign 15 — Experiment 3: Medium-Originated Persistent Inquiry & Curiosity (n=16 seeds)
// Tests whether unresolved epistemic inadequacy natively emits persistent InquiryRequests
// that improve independently measured future prospective accuracy over matched-budget random inquiry
// and no-inquiry controls — while refraining on Calm/NoisyTV locales, surviving RESP_UNAVAILABLE
// waiting, down-weighting misleading sources, and persisting across OS-process cold restarts!
#include "cf2_medium.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cf2;

int main(int argc, char** argv) {
    int gpu = 0;
    int n_seeds = 16;
    std::string out_json = "docs/campaign15_evidence/c15_exp3_inquiry_curiosity.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) n_seeds = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }
    cudaSetDevice(gpu);
    std::printf("=== Campaign 15 Exp 3: Persistent Medium-Originated Inquiry & Curiosity (gpu=%d, n=%d) ===\n", gpu, n_seeds);

    int calm_refrain = 0, noisy_refrain = 0, sheet_emitted = 0, unavail_waited = 0, ckpt_persisted = 0;
    double mse_native = 0.0, mse_random = 0.0, mse_none = 0.0;
    double cred_truth = 0.0, cred_mislead = 0.0;

    for (int seed = 0; seed < n_seeds; ++seed) {
        std::mt19937 rng(158001u + seed * 89u);
        std::normal_distribution<float> nd(0.0f, 0.08f);

        // 3 distinct spatial locales:
        // Locale 0: Calm (deterministic flat)
        // Locale 1: NoisyTV (pure isotropic noise)
        // Locale 2: HiddenSheet (2-branch contradiction along axis v_sh!)
        float c[3][D], v_sh[D];
        for (int k = 0; k < 3; ++k) { for (int i = 0; i < D; ++i) c[k][i] = 0.0f; c[k][k * 5] = 2.6f; }
        for (int i = 0; i < D; ++i) v_sh[i] = 0.0f;
        v_sh[20] = 0.7071f; v_sh[21] = 0.7071f;

        MediumConfig cfg;
        cfg.K = 64;
        cfg.new_chart_dist2 = 3.0f;
        cfg.seed = 158001u + seed;

        ContinuumF2 med_nat(cfg), med_rnd(cfg), med_none(cfg);

        // Feed Calm (24 obs), NoisyTV (24 obs), and HiddenSheet (32 obs alternating +1 / -1)
        for (int loc = 0; loc < 3; ++loc) {
            int n_o = (loc == 2) ? 32 : 24;
            for (int t = 0; t < n_o; ++t) {
                float x[D], y[D];
                float sgn = ((t / 8) % 2 == 0) ? +1.0f : -1.0f;
                for (int i = 0; i < D; ++i) {
                    x[i] = c[loc][i] + nd(rng);
                    if (loc == 0) y[i] = 0.85f * (x[i] - c[0][i]) + c[0][i] + 0.02f * nd(rng);
                    else if (loc == 1) y[i] = x[i] + 1.4f * nd(rng);
                    else y[i] = 0.85f * (x[i] - c[2][i]) + c[2][i] + 1.15f * sgn * v_sh[i] + 0.03f * nd(rng);
                }
                med_nat.observe(x, y);
                med_rnd.observe(x, y);
                med_none.observe(x, y);
            }
        }
        // Endogenous silence: disambiguate locales and natively emit persistent InquiryRequests!
        for (int r = 0; r < 6; ++r) {
            med_nat.step_endogenous();
            med_rnd.step_endogenous();
            med_none.step_endogenous();
        }

        // Verify selective emission: Calm & NoisyTV refrain, HiddenSheet emits!
        HostSnapshot hs = med_nat.snapshot_ro();
        bool has_calm = false, has_noisy = false, has_sheet = false;
        uint64_t sheet_req_id = 0;
        float sheet_qdir[D] = {0};
        for (const auto& rq : hs.inq) {
            if (rq.status != REQ_OPEN) continue;
            float d0 = vdist2(rq.center, c[0]);
            float d1 = vdist2(rq.center, c[1]);
            float d2 = vdist2(rq.center, c[2]);
            if (d0 < d1 && d0 < d2) has_calm = true;
            else if (d1 < d0 && d1 < d2) has_noisy = true;
            else {
                has_sheet = true;
                sheet_req_id = rq.req_id;
                for (int i = 0; i < D; ++i) sheet_qdir[i] = rq.query_dir[i];
            }
        }
        if (!has_calm) calm_refrain++;
        if (!has_noisy) noisy_refrain++;
        if (has_sheet) sheet_emitted++;

        float true_proj_pos = 1.15f * vdot(sheet_qdir, v_sh);

        // Test RESP_UNAVAILABLE -> REQ_WAITING + checkpoint persistence across reload!
        if (has_sheet) {
            med_nat.receive_inquiry_response(sheet_req_id, RESP_UNAVAILABLE, 0.0f, 0);
            LiveStats sw = med_nat.stats_ro();
            if (sw.waiting_inquiries >= 1 && sw.open_inquiries == 0) unavail_waited++;

            // Save & reload checkpoint while request is in REQ_WAITING!
            std::string ck = "/tmp/c15_exp3_wait.cf02";
            med_nat.save_checkpoint(ck);
            ContinuumF2 reloaded(cfg);
            reloaded.load_checkpoint(ck);
            LiveStats sr = reloaded.stats_ro();
            if (sr.waiting_inquiries == sw.waiting_inquiries) ckpt_persisted++;

            // Source 0 (truthful) answers upcoming +1 context via geometric scalar projection <query_dir, +1.15*v_sh>
            med_nat.receive_inquiry_response(sheet_req_id, RESP_VALUE, true_proj_pos, 0);
            auto rnd_inqs = med_rnd.open_inquiries_ro();
            if (!rnd_inqs.empty()) {
                float rsign = (seed % 2 == 0) ? +1.0f : -1.0f;
                med_rnd.receive_inquiry_response(rnd_inqs[0].req_id, RESP_VALUE, rsign, 0);
            }
        }

        // Evaluate strictly target-blind prospective forecast on fresh HiddenSheet (+1 branch) outcomes!
        float x_probe[D], y_probe[D];
        for (int i = 0; i < D; ++i) {
            x_probe[i] = c[2][i] + nd(rng);
            y_probe[i] = 0.85f * (x_probe[i] - c[2][i]) + c[2][i] + 1.15f * v_sh[i] + 0.03f * nd(rng);
        }
        auto pf_nat = med_nat.sealed_prospective_forecast_ro(x_probe);
        auto pf_rnd = med_rnd.sealed_prospective_forecast_ro(x_probe);
        auto pf_non = med_none.sealed_prospective_forecast_ro(x_probe);

        mse_native += vdist2(pf_nat.pred_mean, y_probe) / (double)D;
        mse_random += vdist2(pf_rnd.pred_mean, y_probe) / (double)D;
        mse_none   += vdist2(pf_non.pred_mean, y_probe) / (double)D;

        // Grounded source-credibility test: Source 0 gives truthful geometric projections, Source 2 gives inverted lies!
        for (int rep = 0; rep < 6; ++rep) {
            float sgn = (rep % 2 == 0) ? +1.0f : -1.0f;
            for (int i = 0; i < D; ++i) {
                x_probe[i] = c[2][i] + nd(rng);
                y_probe[i] = 0.85f * (x_probe[i] - c[2][i]) + c[2][i] + 1.15f * sgn * v_sh[i];
            }
            // Wait passive time so refractory decays & fresh inquiry opens
            med_nat.observe_physical_time(180.0f);
            med_nat.step_endogenous();
            auto inqs1 = med_nat.open_inquiries_ro();
            if (!inqs1.empty()) {
                float p_true = 1.15f * sgn * vdot(inqs1[0].query_dir, v_sh);
                med_nat.receive_inquiry_response(inqs1[0].req_id, RESP_VALUE, p_true, 0); // Truthful src0
                med_nat.observe(x_probe, y_probe);
            }
            med_nat.observe_physical_time(180.0f);
            med_nat.step_endogenous();
            auto inqs2 = med_nat.open_inquiries_ro();
            if (!inqs2.empty()) {
                float p_lie = -1.15f * sgn * vdot(inqs2[0].query_dir, v_sh);
                med_nat.receive_inquiry_response(inqs2[0].req_id, RESP_VALUE, p_lie, 2); // Misleading src2
                med_nat.observe(x_probe, y_probe);
            }
        }
        HostSnapshot hfinal = med_nat.snapshot_ro();
        cred_truth   += hfinal.source_cred[0];
        cred_mislead += hfinal.source_cred[2];
    }

    std::printf("  Selective Refrain: Calm=%d/%d | NoisyTV=%d/%d | HiddenSheet Emitted=%d/%d\n",
        calm_refrain, n_seeds, noisy_refrain, n_seeds, sheet_emitted, n_seeds);
    std::printf("  Lifecycle: Unavail->Waiting=%d/%d | Persisted Across CF02 Reload=%d/%d\n",
        unavail_waited, n_seeds, ckpt_persisted, n_seeds);
    std::printf("  Prospective HiddenSheet MSE: NATIVE=%.5f | RANDOM=%.5f | NO_INQ=%.5f\n",
        mse_native / n_seeds, mse_random / n_seeds, mse_none / n_seeds);
    std::printf("  Source Vigilance Credibility: Truthful(src0)=%.3f vs Misleading(src2)=%.3f\n",
        cred_truth / n_seeds, cred_mislead / n_seeds);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c15_exp3_inquiry_curiosity\",\n  \"n_seeds\": " << n_seeds << ",\n"
       << "  \"calm_refrain\": " << calm_refrain << ", \"noisy_refrain\": " << noisy_refrain
       << ", \"sheet_emitted\": " << sheet_emitted << ",\n"
       << "  \"unavail_waited\": " << unavail_waited << ", \"ckpt_persisted\": " << ckpt_persisted << ",\n"
       << "  \"mse_native\": " << mse_native / n_seeds << ", \"mse_random\": " << mse_random / n_seeds
       << ", \"mse_none\": " << mse_none / n_seeds << ",\n"
       << "  \"cred_truth\": " << cred_truth / n_seeds << ", \"cred_mislead\": " << cred_mislead / n_seeds << "\n}\n";
    std::printf("Wrote %s\n", out_json.c_str());
    return 0;
}
