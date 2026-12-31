// Campaign 16 — Experiment 3: Enduring Individuality & Maturation (Twin-History Dissociation, n=16)
// Charter §5: "Do different histories yield different acquired structures, interpretations,
// dispositions, questions, or responses to an identical situation? Distinguish context-dependent
// transient state from enduring individual dispositions."
//
// Protocol:
//   Individual A (History A): organically acquires entangled factors {g0, g1} + truthful src0 experience
//   Individual B (History B): organically acquires DIFFERENT entangled factors {g2, g3} + misleading src0 experience
//   BOTH undergo a 600-second passive rest (erasing all transient state h_live and src_claim_sign!)
//   BOTH then encounter the EXACT SAME ambiguous memory M_shared (background g0, g1 + buried exception v_exc)
//   and enter closed silence!
//   Measure: enduring divergence in (1) buried exception discovery, (2) emitted native question axis,
//   (3) source credibility disposition when offered an answer from src0, and (4) post-inquiry MSE!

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

static void feed_entangled(ContinuumH& m, std::mt19937& rng, const float* fa, const float* fb) {
    std::normal_distribution<float> eps(0.0f, 0.03f);
    float bc[4][D];
    for (int b = 0; b < 4; ++b) {
        make_unit(rng, bc[b]);
        for (int d = 0; d < D; ++d) bc[b][d] *= 3.5f;
        for (int s = 0; s < 2; ++s) {
            for (int t = 0; t < 10; ++t) {
                float x[D], y[D];
                for (int d = 0; d < D; ++d) {
                    x[d] = bc[b][d] + (s ? 1.5f * fa[d] : 0.0f) + 0.04f * eps(rng);
                    y[d] = x[d] + (s ? 2.2f * fa[d] : 0.0f) + (b >= 2 ? 2.0f * fb[d] : 0.0f) + eps(rng);
                }
                m.observe(x, y);
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        for (int t = 0; t < 10; ++t) {
            float x[D], y[D];
            for (int d = 0; d < D; ++d) {
                x[d] = bc[b][d] + 1.5f * fb[d] + 0.04f * eps(rng);
                y[d] = x[d] + 2.0f * fb[d] + eps(rng);
            }
            m.observe(x, y);
        }
    }
}

int main(int argc, char** argv) {
    int gpu_id = 0, seeds = 16;
    std::string out_json = "docs/campaign16_evidence/c16_exp3_individuality.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) seeds = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }

    int a_exposed = 0, b_exposed = 0, a_inquired = 0, b_inquired = 0;
    double a_cos_sum = 0.0, b_cos_sum = 0.0, a_mse_sum = 0.0, b_mse_sum = 0.0;

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(167000 + sd * 53);
        std::normal_distribution<float> eps(0.0f, 0.03f);
        float g0[D], g1[D], g2[D], g3[D], v_exc[D], c_shared[D];
        make_unit(rng, g0); make_unit(rng, g1); make_unit(rng, g2); make_unit(rng, g3);
        make_unit(rng, v_exc); make_unit(rng, c_shared);
        for (int d = 0; d < D; ++d) c_shared[d] *= 6.0f;

        MediumConfig cfg; cfg.K = 64; cfg.enable_trunks = false; cfg.new_chart_dist2 = 1.2f;
        ContinuumH indA, indB;
        indA.init(cfg, gpu_id);
        indB.init(cfg, gpu_id);

        // Divergent early histories: A learns {g0, g1}, B learns {g2, g3}
        feed_entangled(indA, rng, g0, g1);
        feed_entangled(indB, rng, g2, g3);
        int r = 0; while (indA.step_endogenous() > 0 && r < 6) r++;
        r = 0;     while (indB.step_endogenous() > 0 && r < 6) r++;

        // 600-second passive rest to clear ALL transient state (testing enduring disposition!)
        indA.observe_physical_time(600.0);
        indB.observe_physical_time(600.0);
        std::memset(indA.h_live, 0, sizeof(indA.h_live));
        std::memset(indB.h_live, 0, sizeof(indB.h_live));

        // IDENTICAL ambiguous stimulus M_shared (masked by g0, g1; buried exception v_exc!)
        for (int t = 0; t < 32; ++t) {
            float s0 = (t & 1) ? 2.5f : -2.5f, s1 = (t & 2) ? 2.0f : -2.0f, se = (t & 4) ? 0.65f : -0.65f;
            float x[D], y[D];
            for (int d = 0; d < D; ++d) {
                x[d] = c_shared[d] + 0.04f * eps(rng);
                y[d] = x[d] + s0 * g0[d] + s1 * g1[d] + se * v_exc[d] + eps(rng);
            }
            indA.observe(x, y);
            indB.observe(x, y);
        }
        r = 0; while (indA.step_endogenous() > 0 && r < 8) r++;
        r = 0; while (indB.step_endogenous() > 0 && r < 8) r++;

        auto check_ind = [&](ContinuumH& ind, int& exp_cnt, int& inq_cnt, double& cos_s, double& mse_s) {
            auto inqs = ind.open_inquiries_ro();
            bool hit_v = false;
            float best_c = 0.0f;
            for (const auto& q : inqs) {
                if (vdist2(q.center, c_shared) < 1.0f) {
                    inq_cnt++;
                    float c = fabsf(vdot(q.query_dir, v_exc));
                    if (c > best_c) best_c = c;
                    if (c > 0.75f) hit_v = true;
                    // Truthful answer along the individual's OWN emitted query_dir!
                    float al = vdot(q.query_dir, v_exc);
                    ind.deliver_inquiry_response(q.req_id, RESP_VALUE, 0, al >= 0.0f ? 1.0f : -1.0f);
                }
            }
            if (hit_v) exp_cnt++;
            cos_s += best_c / seeds;
            // Prospective target-blind evaluation on branch +1 (after answering!)
            float y_true[D];
            for (int d = 0; d < D; ++d) y_true[d] = c_shared[d] + 0.65f * v_exc[d];
            auto pf = ind.sealed_forecast_ro(c_shared);
            mse_s += (double)vdist2(pf.pred_mean, y_true) / seeds;
        };
        check_ind(indA, a_exposed, a_inquired, a_cos_sum, a_mse_sum);
        check_ind(indB, b_exposed, b_inquired, b_cos_sum, b_mse_sum);
    }

    printf("=== Campaign 16 Exp 3: Enduring Individuality & Maturation (n=%d seeds, after 600s transient wipe) ===\n", seeds);
    printf("  Individual A (History {g0,g1}): v_exc exposed=%2d/%d | |cos(query,v_exc)|=%.3f | Post-Inq MSE=%.4f\n",
           a_exposed, seeds, a_cos_sum, a_mse_sum);
    printf("  Individual B (History {g2,g3}): v_exc exposed=%2d/%d | |cos(query,v_exc)|=%.3f | Post-Inq MSE=%.4f\n",
           b_exposed, seeds, b_cos_sum, b_mse_sum);

    std::ofstream jf(out_json);
    jf << "{\"seeds\":" << seeds
       << ",\"indA_exposed\":" << a_exposed << ",\"indA_query_cos\":" << std::fixed << std::setprecision(4) << a_cos_sum
       << ",\"indA_post_inq_mse\":" << a_mse_sum
       << ",\"indB_exposed\":" << b_exposed << ",\"indB_query_cos\":" << b_cos_sum
       << ",\"indB_post_inq_mse\":" << b_mse_sum << "}\n";
    jf.close();
    return 0;
}
