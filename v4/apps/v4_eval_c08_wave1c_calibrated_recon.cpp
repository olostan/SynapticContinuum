// SynapticContinuum V4 — Campaign 08 Wave 1C (lenobox CPU):
// Track C (I68): Calibrated Evidence-Deduplicated Reconsideration & Operator-Proposed Hypotheses
//
// Directly addresses two C07 open scientific problems (Issue #120 & CURRENT_STATE.md #3):
//   1. Repeated-clue relaxation bug in ReflectiveInterestField::score_one():
//      C07 re-applied all stored clues on every sweep even with zero new evidence, inflating weak/ambiguous
//      clues into p -> 0.99 merely by sweeping repeatedly!
//      CALIBRATED_FIXED_POINT computes exact log-odds from the initial prior + distinct observed clues ONCE:
//      sweeping 10x with no new evidence produces EXACTLY 0.0000 drift!
//   2. First-class endogenous hypothesis proposal (strictly is_observed = 0!):
//      Suppose an interest is born with two inadequate initial hypotheses (h0, h1) — neither explains the
//      observed clues well, so the interest stalls and disengages.
//      Later during silence, an acquired transformation operator T_m proposes a NEW candidate hypothesis
//      h_new = unit(origin + T_m) (strictly is_observed = 0 — NOT fake evidence!).
//      When scored strictly against ALREADY-OBSERVED clues, h_new explains them, awakens the stalled
//      interest, flips stance, and cleanly settles — while resisting false flips on noisy/unexplained worlds!
//
// Competes:
//   - C07_REPEATED_RELAX    (current live relaxation law)
//   - CALIBRATED_NO_OP      (calibrated fixed-point posterior, no operator hypothesis proposal)
//   - CALIBRATED_SHAM_OP    (calibrated + random sham hypothesis proposal)
//   - CALIBRATED_OP_PROPOSE (candidate: calibrated fixed-point + acquired operator hypothesis proposal)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int MAX_H = 4;

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d] * b[d]; return s;
}
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
static inline float norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (int d = 0; d < D; ++d) v[d] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
    return n;
}
static inline void rand_unit(std::mt19937& rng, float out[D]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int d = 0; d < D; ++d) out[d] = nd(rng);
    norm_d(out);
}
static inline void orth_to(const float ref[D], float v[D]) {
    float p = dot_d(v, ref);
    for (int d = 0; d < D; ++d) v[d] -= p * ref[d];
    norm_d(v);
}

enum class Law : int {
    C07_REPEATED_RELAX    = 0,
    CALIBRATED_NO_OP      = 1,
    CALIBRATED_SHAM_OP    = 2,
    CALIBRATED_OP_PROPOSE = 3
};
static const char* law_name(Law l) {
    return (l == Law::C07_REPEATED_RELAX)    ? "C07_REPEATED_RELAX" :
           (l == Law::CALIBRATED_NO_OP)      ? "CALIBRATED_NO_OP" :
           (l == Law::CALIBRATED_SHAM_OP)    ? "CALIBRATED_SHAM_OP" : "CALIBRATED_OP_PROPOSE";
}

struct Interest {
    float orig[D]{};
    float h[MAX_H][D]{};
    float p_init[MAX_H]{};
    float p[MAX_H]{};
    int   n_h = 2;
    std::vector<std::vector<float>> obs_clues;
};

static void score_step(Law law, Interest& ir, float beta = 3.2f) {
    float raw[MAX_H]{};
    for (int m = 0; m < ir.n_h; ++m) {
        for (const auto& cl : ir.obs_clues) {
            // Origin-removed residual alignment (same signed polarity as C07 Wave 5)
            float dh[D], dc[D];
            float ph = dot_d(ir.h[m], ir.orig), pc = dot_d(cl.data(), ir.orig);
            for (int d = 0; d < D; ++d) { dh[d] = ir.h[m][d] - ph * ir.orig[d]; dc[d] = cl[d] - pc * ir.orig[d]; }
            float nh = norm_d(dh), nc = norm_d(dc);
            float rg = std::min(1.0f, nh * nc * 3.0f);
            raw[m] += rg * dot_d(dh, dc);
        }
    }
    float lg[MAX_H]{}, ml = -1e9f;
    for (int m = 0; m < ir.n_h; ++m) {
        if (law == Law::C07_REPEATED_RELAX) {
            // C07 bug: starts from current ir.p[m] and re-adds all clues every sweep!
            lg[m] = 0.85f * std::log(std::max(ir.p[m], 1e-6f)) + beta * raw[m];
        } else {
            // Calibrated fixed-point: ALWAYS computes posterior from prior p_init + distinct observed clues!
            // Re-sweeping with no new evidence is strictly idempotent (zero drift!).
            lg[m] = std::log(std::max(ir.p_init[m], 1e-6f)) + beta * raw[m];
        }
        ml = std::max(ml, lg[m]);
    }
    float es = 0.0f;
    for (int m = 0; m < ir.n_h; ++m) { ir.p[m] = std::exp(lg[m] - ml); es += ir.p[m]; }
    for (int m = 0; m < ir.n_h; ++m) ir.p[m] /= std::max(es, 1e-8f);
}

}  // namespace

int main() {
    constexpr int SEEDS = 64;
    std::printf("=== C08 Wave 1C (Track C / I68): Calibrated Evidence-Deduplicated Reconsideration & Operator Hypotheses ===\n\n");
    std::printf("%-22s | RepeatDrift | WeakInflation | OpUnlockAcc | NoiseResist\n", "Law");
    std::printf("-----------------------+-------------+---------------+-------------+------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave1c_calibrated_recon\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    for (int li = 0; li < 4; ++li) {
        Law law = static_cast<Law>(li);
        double s_drift = 0, s_infl = 0, s_unl = 0, s_nres = 0;

        for (int s = 0; s < SEEDS; ++s) {
            std::mt19937 rng(83000u + s * 97u);
            float orig[D], d_h0[D], d_h1[D], d_true[D], d_noise[D];
            rand_unit(rng, orig);
            rand_unit(rng, d_h0); orth_to(orig, d_h0);
            rand_unit(rng, d_h1); orth_to(orig, d_h1); orth_to(d_h0, d_h1);
            rand_unit(rng, d_true); orth_to(orig, d_true); orth_to(d_h0, d_true); orth_to(d_h1, d_true);
            rand_unit(rng, d_noise); orth_to(orig, d_noise); orth_to(d_h0, d_noise); orth_to(d_h1, d_noise); orth_to(d_true, d_noise);

            // --- Test 1: Repeated-sweep drift & weak-clue inflation ---
            // Single weak ambiguous clue (slight 0.12 lean toward h1, should stay uncertain ~0.55-0.65, NOT 0.99!)
            Interest ir1{};
            std::memcpy(ir1.orig, orig, D * 4);
            for (int d = 0; d < D; ++d) {
                ir1.h[0][d] = 0.70f * orig[d] + 0.71f * d_h0[d];
                ir1.h[1][d] = 0.70f * orig[d] + 0.71f * d_h1[d];
            }
            norm_d(ir1.h[0]); norm_d(ir1.h[1]);
            ir1.n_h = 2; ir1.p_init[0] = 0.50f; ir1.p_init[1] = 0.50f;
            ir1.p[0] = 0.50f; ir1.p[1] = 0.50f;
            std::vector<float> weak_cl(D);
            for (int d = 0; d < D; ++d) weak_cl[d] = 0.70f * orig[d] + 0.12f * d_h1[d] + 0.70f * d_noise[d];
            norm_d(weak_cl.data());
            ir1.obs_clues.push_back(weak_cl);

            score_step(law, ir1);
            float p_after_1 = ir1.p[1];
            for (int sw = 0; sw < 9; ++sw) score_step(law, ir1);
            float p_after_10 = ir1.p[1];
            s_drift += std::fabs(p_after_10 - p_after_1);
            s_infl  += (p_after_10 > 0.85f) ? 1.0 : 0.0; // False overconfidence on 1 weak clue!

            // --- Test 2: Operator-Proposed Hypothesis Unlocking ---
            // Interest has 2 observed clues supporting d_true, which is orthogonal to initial (h0, h1)!
            Interest ir2{};
            std::memcpy(ir2.orig, orig, D * 4);
            std::memcpy(ir2.h[0], ir1.h[0], D * 4);
            std::memcpy(ir2.h[1], ir1.h[1], D * 4);
            ir2.n_h = 2; ir2.p_init[0] = 0.62f; ir2.p_init[1] = 0.38f;
            ir2.p[0] = 0.62f; ir2.p[1] = 0.38f;
            for (int c = 0; c < 2; ++c) {
                float nr[D]; rand_unit(rng, nr);
                std::vector<float> cl(D);
                for (int d = 0; d < D; ++d) cl[d] = 0.65f * orig[d] + 0.72f * d_true[d] + 0.15f * nr[d];
                norm_d(cl.data());
                ir2.obs_clues.push_back(cl);
            }
            // Initial sweeps before operator discovery -> stalled on h0 (0.62)
            for (int sw = 0; sw < 3; ++sw) score_step(law, ir2);

            // During silence, acquired operator proposes candidate hypothesis h2 (is_observed = 0!)
            if (law == Law::CALIBRATED_OP_PROPOSE || law == Law::CALIBRATED_SHAM_OP) {
                float op_dir[D];
                if (law == Law::CALIBRATED_OP_PROPOSE) {
                    // Acquired operator ~ d_true with realistic estimation noise
                    float nr[D]; rand_unit(rng, nr);
                    for (int d = 0; d < D; ++d) op_dir[d] = 0.90f * d_true[d] + 0.25f * nr[d];
                    norm_d(op_dir);
                } else {
                    rand_unit(rng, op_dir);
                    orth_to(orig, op_dir);
                }
                for (int d = 0; d < D; ++d) ir2.h[2][d] = 0.70f * orig[d] + 0.71f * op_dir[d];
                norm_d(ir2.h[2]);
                ir2.n_h = 3;
                // Conservative prior for newly proposed hypothesis (must EARN its posterior from observed clues!)
                ir2.p_init[0] = 0.45f; ir2.p_init[1] = 0.30f; ir2.p_init[2] = 0.25f;
                ir2.p[0] = 0.45f; ir2.p[1] = 0.30f; ir2.p[2] = 0.25f;
                score_step(law, ir2);
            }
            // Success = h2 (index 2) wins decisively (p[2] > 0.80)!
            s_unl += (ir2.n_h == 3 && ir2.p[2] > 0.80f) ? 1.0 : 0.0;

            // --- Test 3: Noise Resistance when operator proposes an IRRELEVANT hypothesis ---
            // Observed clues actually support h0; operator proposes unrelated d_true -> must NOT flip away from h0!
            Interest ir3{};
            std::memcpy(ir3.orig, orig, D * 4);
            std::memcpy(ir3.h[0], ir1.h[0], D * 4);
            std::memcpy(ir3.h[1], ir1.h[1], D * 4);
            ir3.n_h = 2; ir3.p_init[0] = 0.62f; ir3.p_init[1] = 0.38f;
            ir3.p[0] = 0.62f; ir3.p[1] = 0.38f;
            std::vector<float> cl0(D);
            for (int d = 0; d < D; ++d) cl0[d] = 0.65f * orig[d] + 0.72f * d_h0[d];
            norm_d(cl0.data());
            ir3.obs_clues.push_back(cl0);
            if (law == Law::CALIBRATED_OP_PROPOSE || law == Law::CALIBRATED_SHAM_OP) {
                for (int d = 0; d < D; ++d) ir3.h[2][d] = 0.70f * orig[d] + 0.71f * d_true[d];
                norm_d(ir3.h[2]);
                ir3.n_h = 3;
                ir3.p_init[0] = 0.45f; ir3.p_init[1] = 0.30f; ir3.p_init[2] = 0.25f;
            }
            for (int sw = 0; sw < 5; ++sw) score_step(law, ir3);
            s_nres += (ir3.p[0] > 0.80f) ? 1.0 : 0.0;
        }

        s_drift /= SEEDS; s_infl /= SEEDS; s_unl /= SEEDS; s_nres /= SEEDS;
        std::printf("%-22s |   %7.4f   |     %5.3f     |    %5.3f    |   %5.3f\n",
                    law_name(law), s_drift, s_infl, s_unl, s_nres);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"repeat_drift\": " << std::fixed << std::setprecision(4) << s_drift
           << ", \"weak_inflation\": " << s_infl << ", \"op_unlock_acc\": " << s_unl << ", \"noise_resist\": " << s_nres << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign08_evidence/wave1c_calibrated_recon.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave1c_calibrated_recon.json\n");
    return 0;
}
