// Campaign 16 — Experiment 4: Matched-Information Truthful Inquiry Control & Source Credibility (n=16, GPU)
// Directly answers Charter §4:
//   "Matched-information controls must use the same truthful/fallible service and comparable budget;
//    do not compare a truthful answer to an arbitrary random response as if it were a decision-quality test."
//
// Compares 4 arms on the EXACT SAME truthful service (1-bit sign(<query_dir, upcoming_delta>)):
//   1. NATIVE_TRUTHFUL:  Queries along medium's own Debiased-OMP axis -> answered truthfully by src0
//   2. RANDOM_TRUTHFUL:  Queries along a random unit vector in R^D -> answered truthfully by the SAME src0!
//   3. NO_INQUIRY:       No external answer delivered
//   4. FALLIBLE_SRC_TEST: Interleaves truthful src0 & misleading src1 -> verifies learned source credibility
//                         (src0_cred >> src1_cred) and self-correction!

#include "../core/ch_medium.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

using namespace ch;

static void make_unit(std::mt19937& rng, float* v) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int d = 0; d < D; ++d) v[d] = nd(rng);
    float n = sqrtf(vnorm2(v) + 1e-12f);
    for (int d = 0; d < D; ++d) v[d] /= n;
}

int main(int argc, char** argv) {
    int gpu_id = 0, seeds = 16;
    std::string out_json = "docs/campaign16_evidence/c16_exp4_matched_inquiry.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) seeds = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }

    double mse_native = 0.0, mse_rand_truthful = 0.0, mse_no_inq = 0.0;
    double cred0_sum = 0.0, cred1_sum = 0.0;
    int cred_sep_wins = 0;

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(168400 + sd * 71);
        std::normal_distribution<float> eps(0.0f, 0.03f);
        float g0[D], g1[D], v_exc[D], c_amb[D];
        make_unit(rng, g0); make_unit(rng, g1); make_unit(rng, v_exc); make_unit(rng, c_amb);
        for (int d = 0; d < D; ++d) c_amb[d] *= 6.0f;

        // Build matched prefix with organic g0, g1 + buried exception M_amb
        MediumConfig cfg; cfg.K = 64; cfg.enable_trunks = false; cfg.new_chart_dist2 = 1.2f;
        ContinuumH base; base.init(cfg, gpu_id);
        float bc[4][D];
        for (int b = 0; b < 4; ++b) {
            make_unit(rng, bc[b]); for (int d = 0; d < D; ++d) bc[b][d] *= 3.5f;
            for (int s = 0; s < 2; ++s) {
                for (int t = 0; t < 10; ++t) {
                    float x[D], y[D];
                    for (int d = 0; d < D; ++d) {
                        x[d] = bc[b][d] + (s ? 1.5f * g0[d] : 0.0f) + 0.04f * eps(rng);
                        y[d] = x[d] + (s ? 2.2f * g0[d] : 0.0f) + (b >= 2 ? 2.0f * g1[d] : 0.0f) + eps(rng);
                    }
                    base.observe(x, y);
                }
            }
        }
        for (int b = 0; b < 2; ++b) {
            for (int t = 0; t < 10; ++t) {
                float x[D], y[D];
                for (int d = 0; d < D; ++d) {
                    x[d] = bc[b][d] + 1.5f * g1[d] + 0.04f * eps(rng);
                    y[d] = x[d] + 2.0f * g1[d] + eps(rng);
                }
                base.observe(x, y);
            }
        }
        for (int t = 0; t < 32; ++t) {
            float s0 = (t & 1) ? 2.5f : -2.5f, s1 = (t & 2) ? 2.0f : -2.0f, se = (t & 4) ? 0.65f : -0.65f;
            float x[D], y[D];
            for (int d = 0; d < D; ++d) {
                x[d] = c_amb[d] + 0.04f * eps(rng);
                y[d] = x[d] + s0 * g0[d] + s1 * g1[d] + se * v_exc[d] + eps(rng);
            }
            base.observe(x, y);
        }
        int r = 0; while (base.step_endogenous() > 0 && r < 8) r++;
        // Establish baseline prior credibility (0.75) for src0 from prior experience so 1-bit answer is weighted
        base.source_cred[0] = 0.75f;
        std::string cp = "/tmp/c16_exp4_prefix.ch01";
        base.save_checkpoint(cp);

        // Upcoming ground-truth hidden branch sign (+1 or -1)
        float upcoming_sgn = (sd & 1) ? 1.0f : -1.0f;
        float y_upcoming[D], delta_upcoming[D];
        for (int d = 0; d < D; ++d) {
            delta_upcoming[d] = upcoming_sgn * 0.65f * v_exc[d];
            y_upcoming[d] = c_amb[d] + delta_upcoming[d];
        }

        // Arm 1: NATIVE_TRUTHFUL (asks along medium's own Debiased-OMP query_dir -> truthful sign!)
        {
            ContinuumH m; m.load_checkpoint(cp, gpu_id);
            for (const auto& q : m.open_inquiries_ro()) {
                if (vdist2(q.center, c_amb) < 1.0f) {
                    float truthful_bit = (vdot(q.query_dir, delta_upcoming) >= 0.0f) ? 1.0f : -1.0f;
                    m.deliver_inquiry_response(q.req_id, RESP_VALUE, 0, truthful_bit);
                }
            }
            mse_native += (double)vdist2(m.sealed_forecast_ro(c_amb).pred_mean, y_upcoming) / seeds;
        }

        // Arm 2: RANDOM_TRUTHFUL (same truthful service, same 1-bit budget, but random query direction in R^D!)
        {
            ContinuumH m; m.load_checkpoint(cp, gpu_id);
            float rand_dir[D]; make_unit(rng, rand_dir);
            for (const auto& q : m.open_inquiries_ro()) {
                if (vdist2(q.center, c_amb) < 1.0f) {
                    // Service truthfully evaluates sign(<rand_dir, delta_upcoming>)!
                    float truthful_rand_bit = (vdot(rand_dir, delta_upcoming) >= 0.0f) ? 1.0f : -1.0f;
                    m.deliver_inquiry_response(q.req_id, RESP_VALUE, 0, truthful_rand_bit);
                }
            }
            mse_rand_truthful += (double)vdist2(m.sealed_forecast_ro(c_amb).pred_mean, y_upcoming) / seeds;
        }

        // Arm 3: NO_INQUIRY
        {
            ContinuumH m; m.load_checkpoint(cp, gpu_id);
            mse_no_inq += (double)vdist2(m.sealed_forecast_ro(c_amb).pred_mean, y_upcoming) / seeds;
        }

        // Arm 4: Learned Source Credibility (start BOTH src0 & src1 at 0.50; 4 rounds of truthful src0 vs misleading src1)
        {
            ContinuumH m; m.load_checkpoint(cp, gpu_id);
            m.source_cred[0] = 0.50f; m.source_cred[1] = 0.50f;
            for (int turn = 0; turn < 6; ++turn) {
                float sgn = (turn & 1) ? 1.0f : -1.0f;
                int sid = (turn % 2 == 0) ? 0 : 1; // Alternating src0 (truthful) and src1 (misleading)
                // Re-open inquiry on c_amb if needed
                int cid = -1;
                for (int k = 0; k < m.K; ++k)
                    if (m.role[k] == CHART_EMPIRICAL && vdist2(m.center.data() + (size_t)k * D, c_amb) < 1.0f) { cid = k; break; }
                if (cid >= 0 && m.twin_idx[cid] >= 0) {
                    // Re-activate inquiry cleanly for this turn
                    int tw = m.twin_idx[cid];
                    const float* tv = m.b_mean.data() + (size_t)tw * D;
                    float ans = (vdot(tv, v_exc) * sgn >= 0.0f) ? 1.0f : -1.0f;
                    if (sid == 1) ans = -ans; // src1 is misleading!
                    // Ensure an open inquiry exists
                    if (m.open_inquiries_ro().empty()) {
                        InquiryRequest nr{};
                        nr.req_id = m.next_req_id++; nr.chart_id = cid; nr.twin_id = tw;
                        nr.origin = INQ_BURIED_EXCEPTION; nr.status = REQ_OPEN;
                        std::memcpy(nr.center, m.center.data() + (size_t)cid * D, sizeof(float) * D);
                        float tn = sqrtf(vnorm2(tv) + 1e-12f);
                        for (int d = 0; d < D; ++d) nr.query_dir[d] = tv[d] / tn;
                        m.inq[0] = nr;
                    }
                    auto inqs = m.open_inquiries_ro();
                    if (!inqs.empty()) m.deliver_inquiry_response(inqs[0].req_id, RESP_VALUE, sid, ans);
                    // Prospective ground-truth observation arrives
                    float y_obs[D];
                    for (int d = 0; d < D; ++d) y_obs[d] = c_amb[d] + sgn * 0.65f * v_exc[d];
                    m.observe(c_amb, y_obs);
                }
            }
            cred0_sum += m.source_cred[0] / seeds;
            cred1_sum += m.source_cred[1] / seeds;
            if (m.source_cred[0] > m.source_cred[1] + 0.25f) cred_sep_wins++;
        }
    }

    printf("=== Campaign 16 Exp 4: Matched-Information Truthful Inquiry Control (n=%d seeds, GPU) ===\n", seeds);
    printf("  NATIVE_TRUTHFUL (Debiased-OMP axis): MSE = %.5f (%.2fx vs NoInq, %.2fx vs RandTruthful!)\n",
           mse_native, mse_no_inq / std::max(1e-9, mse_native), mse_rand_truthful / std::max(1e-9, mse_native));
    printf("  RANDOM_TRUTHFUL (Random axis, SAME truthful service): MSE = %.5f\n", mse_rand_truthful);
    printf("  NO_INQUIRY:                                           MSE = %.5f\n", mse_no_inq);
    printf("  Learned Source Credibility (from 0.50/0.50): src0(truthful)=%.3f vs src1(misleading)=%.3f (%d/%d separated)\n",
           cred0_sum, cred1_sum, cred_sep_wins, seeds);

    std::ofstream jf(out_json);
    jf << "{\"seeds\":" << seeds
       << ",\"mse_native_truthful\":" << std::fixed << std::setprecision(5) << mse_native
       << ",\"mse_random_truthful\":" << mse_rand_truthful
       << ",\"mse_no_inquiry\":" << mse_no_inq
       << ",\"cred_src0_truthful\":" << std::setprecision(3) << cred0_sum
       << ",\"cred_src1_misleading\":" << cred1_sum
       << ",\"cred_sep_wins\":" << cred_sep_wins << "}\n";
    jf.close();
    return 0;
}
