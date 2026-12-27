// SynapticContinuum V4 — Campaign 07 Wave 5: Signed Evidence Polarity Lab
// Tests whether pure geometric + predictive residual dynamics (ZERO negation keywords,
// ZERO symbolic rules, ZERO LLM) can separate:
//   - Topical relevance (should this clue WAKE the interest?)
//   - Supporting evidence (should it RAISE p(h_m)?)
//   - Contradicting evidence (should it LOWER p(h_m), EVEN at high raw topical cosine ~ +0.68?)
//
// Compares 4 laws across 5 high-overlap dilemmas (n=32 seeds each):
//   1. UNSIGNED_EXPLANATORY  (Wave 1-4 I56 baseline)
//   2. RESIDUAL_SIGNED       (Origin-removed residual subspace alignment: d_h = unit(h - proj_x0(h)))
//   3. DUAL_W_SIGNED         (Residual alignment + learned contrastive error matrix W_contra)
//   4. DUAL_W_SHAM           (Permuted W_contra + shuffled residual sign control)

#include "../common/v4_recon_device.hpp"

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

using namespace v4;

namespace {

constexpr uint32_t D = kReconDim;

enum class PolLaw : uint8_t {
    UNSIGNED_EXPLANATORY = 0,
    RESIDUAL_SIGNED      = 1,
    DUAL_W_SIGNED        = 2,
    DUAL_W_SHAM          = 3
};

static const char* pol_name(PolLaw l) {
    switch (l) {
        case PolLaw::UNSIGNED_EXPLANATORY: return "UNSIGNED_EXPLANATORY";
        case PolLaw::RESIDUAL_SIGNED:      return "RESIDUAL_SIGNED";
        case PolLaw::DUAL_W_SIGNED:        return "DUAL_W_SIGNED";
        case PolLaw::DUAL_W_SHAM:          return "DUAL_W_SHAM";
    }
    return "UNKNOWN";
}

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

static inline float norm_raw(const float* v) {
    return std::sqrt(std::max(0.0f, dot_d(v, v)));
}

static inline void norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (uint32_t i = 0; i < D; ++i) v[i] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
}

static inline void rand_unit(std::mt19937& rng, float out[D]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < D; ++i) out[i] = nd(rng);
    norm_d(out);
}

static inline void orth_to(const float ref[D], float v[D]) {
    float d = dot_d(v, ref);
    for (uint32_t i = 0; i < D; ++i) v[i] -= d * ref[i];
    norm_d(v);
}

// Residual projection relative to shared topic/origin anchor x0 (returns raw residual magnitude)
static inline float residual_proj(const float v[D], const float x0[D], float out[D]) {
    float proj = dot_d(v, x0);
    for (uint32_t i = 0; i < D; ++i) out[i] = v[i] - proj * x0[i];
    float rn = norm_raw(out);
    if (rn > 1e-5f) {
        float inv = 1.0f / rn;
        for (uint32_t i = 0; i < D; ++i) out[i] *= inv;
    } else {
        std::memset(out, 0, sizeof(float) * D);
    }
    return rn;
}

static inline float mat_vec_d(const float* W, const float x[D], float out[D]) {
    for (uint32_t r = 0; r < D; ++r) {
        float acc = 0.0f;
        const float* row = W + r * D;
        for (uint32_t c = 0; c < D; ++c) acc += row[c] * x[c];
        out[r] = acc;
    }
    float rn = norm_raw(out);
    norm_d(out);
    return rn;
}

static inline void train_hebb(float* W, const float from[D], const float to[D], float eta) {
    for (uint32_t r = 0; r < D; ++r) {
        float* row = W + r * D;
        for (uint32_t c = 0; c < D; ++c) {
            row[c] = (1.0f - 0.015f * eta) * row[c] + eta * to[r] * from[c];
        }
    }
}

struct PolResult {
    float p_after[2]{};
    float rel_max = 0.0f;
    float pol_rumor = 0.0f;
    float pol_intact = 0.0f;
    bool woke = false;
};

static PolResult eval_polarity(PolLaw law,
                               const float W_fwd[D * D],
                               const float W_rev[D * D],
                               const float W_contra[D * D],
                               const float x0[D],
                               const float h_rumor[D],
                               const float h_intact[D],
                               float p0_rumor,
                               const std::vector<std::vector<float>>& clues,
                               uint32_t sham_shift) {
    PolResult out{};
    const float p0[2] = {p0_rumor, 1.0f - p0_rumor};
    const float* H[2] = {h_rumor, h_intact};

    float pred_h[2][D]{}, pred_c[2]{};
    float ch_vec[2][D]{}, ch_c[2]{};
    float dh[2][D]{}, dh_n[2]{};
    for (int m = 0; m < 2; ++m) {
        pred_c[m] = std::min(1.0f, mat_vec_d(W_fwd, H[m], pred_h[m]));
        ch_c[m]   = std::min(1.0f, mat_vec_d(W_contra, H[m], ch_vec[m]));
        dh_n[m]   = residual_proj(H[m], x0, dh[m]);
    }

    float raw[2]{};
    uint32_t n_obs = 0u;
    for (const auto& clv : clues) {
        const float* e = clv.data();
        float retro[D]{};
        const float rconf = std::min(1.0f, mat_vec_d(W_rev, e, retro));
        // Topical relevance (waking gate) — uses shared topic + retrograde confidence!
        float rel = dot_d(e, x0);
        for (int m = 0; m < 2; ++m) {
            rel = std::max(rel, dot_d(e, H[m]));
            if (rconf > 0.05f) rel = std::max(rel, rconf * dot_d(retro, H[m]));
        }
        out.rel_max = std::max(out.rel_max, rel);
        if (rel < 0.34f) continue;
        out.woke = true;
        n_obs += 1u;

        // Signed residual relative to origin topic anchor x0 (cancels shared "footbridge" component!)
        float de[D]{};
        float de_n = residual_proj(e, x0, de);

        for (int m = 0; m < 2; ++m) {
            const float s_fwd = pred_c[m] * dot_d(pred_h[m], e);
            const float s_rev = rconf * dot_d(retro, H[m]);
            const float s_sim = dot_d(H[m], e);

            float score_m = 0.0f;
            if (law == PolLaw::UNSIGNED_EXPLANATORY) {
                score_m = 1.25f * s_fwd + 1.25f * s_rev + 0.25f * s_sim;
            } else if (law == PolLaw::RESIDUAL_SIGNED) {
                // Only score directional residual when BOTH h_m and clue carry meaningful deviation from topic x0!
                const float r_gate = std::min(1.0f, dh_n[m] * de_n * 3.0f);
                const float r_align = r_gate * dot_d(dh[m], de);
                // De-emphasize raw s_sim (which is contaminated by shared topic!) in favor of signed residual!
                score_m = 0.75f * s_fwd + 0.75f * s_rev + 2.20f * r_align;
            } else {
                // DUAL_W_SIGNED or DUAL_W_SHAM
                float e_eff[D]{};
                float de_eff[D]{};
                if (law == PolLaw::DUAL_W_SHAM) {
                    for (uint32_t d = 0; d < D; ++d) {
                        e_eff[d] = e[(d + sham_shift) % D];
                        de_eff[d] = de[(d + sham_shift) % D];
                    }
                } else {
                    std::memcpy(e_eff, e, sizeof(e_eff));
                    std::memcpy(de_eff, de, sizeof(de_eff));
                }
                const float r_gate = std::min(1.0f, dh_n[m] * de_n * 3.0f);
                const float r_align = r_gate * dot_d(dh[m], de_eff);
                const float c_match = ch_c[m] * std::max(0.0f, dot_d(ch_vec[m], e_eff));
                // Subtract learned contradiction match AND signed residual opposition!
                const float r_opp = std::max(0.0f, -r_align);
                score_m = 0.65f * s_fwd + 0.65f * s_rev + 1.85f * r_align - 1.55f * c_match - 0.90f * r_opp;
            }
            raw[m] += score_m;
        }
    }

    if (n_obs > 0u) {
        float en = 1.0f / std::max(1.0f, static_cast<float>(n_obs) * 0.75f);
        raw[0] *= en; raw[1] *= en;
    }
    out.pol_rumor = raw[0];
    out.pol_intact = raw[1];

    const float eg = (n_obs > 0u) ? 0.92f : 1.0f;
    float lg[2] = {
        eg * std::log(std::max(p0[0], 1e-6f)) + 2.40f * raw[0],
        eg * std::log(std::max(p0[1], 1e-6f)) + 2.40f * raw[1]
    };
    float ml = std::max(lg[0], lg[1]);
    float e0 = std::exp(lg[0] - ml), e1 = std::exp(lg[1] - ml);
    out.p_after[0] = e0 / (e0 + e1);
    out.p_after[1] = e1 / (e0 + e1);
    return out;
}

}  // namespace

int main() {
    constexpr int kSeeds = 32;
    const PolLaw laws[] = {
        PolLaw::UNSIGNED_EXPLANATORY,
        PolLaw::RESIDUAL_SIGNED,
        PolLaw::DUAL_W_SIGNED,
        PolLaw::DUAL_W_SHAM
    };

    std::printf("=== C07 Wave 5: Signed Evidence Polarity Lab (High Topical Overlap cos~0.68, n=%d seeds) ===\n", kSeeds);
    std::printf("%-22s | P1_DisC(pI) P1_Flip | P2_Conf(pR) | P3_Neut(Δp) P3_Wk | P4_Indir | P5_Mix(pI)\n", "Law");
    std::printf("-----------------------+---------------------+-------------+-------------------+----------+-----------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave5_signed_polarity_lab\",\n  \"n_seeds\": " << kSeeds << ",\n  \"laws\": [\n";
    bool first = true;

    for (PolLaw law : laws) {
        double p1_pi = 0, p1_flip = 0, p2_pr = 0, p3_dp = 0, p3_wk = 0, p4_flip = 0, p5_pi = 0;

        for (int s = 0; s < kSeeds; ++s) {
            std::mt19937 rng(70500u + static_cast<uint32_t>(s) * 4099u);
            float u_topic[D], u_state[D], u_ind1[D], u_ind2[D], u_noise[D];
            rand_unit(rng, u_topic);
            rand_unit(rng, u_state); orth_to(u_topic, u_state);
            rand_unit(rng, u_ind1);  orth_to(u_topic, u_ind1); orth_to(u_state, u_ind1);
            rand_unit(rng, u_ind2);  orth_to(u_topic, u_ind2); orth_to(u_state, u_ind2);
            rand_unit(rng, u_noise); orth_to(u_topic, u_noise); orth_to(u_state, u_noise);

            // Both hypotheses share strong topic ("footbridge") = 0.80, opposite state ("collapsed" vs "intact") = ±0.60!
            // NOTE: raw cosine(h_rumor, h_intact) = 0.64 - 0.36 = +0.28, and with neutral topic obs cos = +0.80!
            float h_rumor[D], h_intact[D], e_disconf[D], e_confirm[D], e_neutral[D];
            for (uint32_t i = 0; i < D; ++i) {
                h_rumor[i]   = 0.78f * u_topic[i] - 0.62f * u_state[i];
                h_intact[i]  = 0.78f * u_topic[i] + 0.62f * u_state[i];
                e_disconf[i] = 0.76f * u_topic[i] + 0.60f * u_state[i] + 0.25f * u_ind1[i];
                e_confirm[i] = 0.76f * u_topic[i] - 0.60f * u_state[i] + 0.25f * u_ind2[i];
                e_neutral[i] = 0.96f * u_topic[i] + 0.28f * u_noise[i];
            }
            norm_d(h_rumor); norm_d(h_intact); norm_d(e_disconf); norm_d(e_confirm); norm_d(e_neutral);

            // Train acquired W_fwd, W_rev, and contrastive W_contra from early lived transitions
            float W_fwd[D * D]{}, W_rev[D * D]{}, W_contra[D * D]{};
            for (int r = 0; r < 6; ++r) {
                train_hebb(W_fwd, h_intact, e_disconf, 0.22f);
                train_hebb(W_rev, e_disconf, h_intact, 0.22f);
                train_hebb(W_fwd, h_rumor, e_confirm, 0.22f);
                train_hebb(W_rev, e_confirm, h_rumor, 0.22f);
                // Contrastive prediction-error fast-weight: when rumor predicts -state, reality shows +state!
                train_hebb(W_contra, h_rumor, e_disconf, 0.25f);
                train_hebb(W_contra, h_intact, e_confirm, 0.25f);
            }

            const uint32_t ss = static_cast<uint32_t>((s * 11) % (D - 1u)) + 1u;
            // P1: High-overlap disconfirmation of rumor (prior rumor = 0.68 -> should flip to intact!)
            {
                auto r = eval_polarity(law, W_fwd, W_rev, W_contra, u_topic, h_rumor, h_intact, 0.68f,
                                       {std::vector<float>(e_disconf, e_disconf + D)}, ss);
                p1_pi += r.p_after[1];
                p1_flip += (r.p_after[1] > r.p_after[0]) ? 1.0 : 0.0;
            }
            // P2: High-overlap confirmation of rumor (prior rumor = 0.50 -> should rise cleanly!)
            {
                auto r = eval_polarity(law, W_fwd, W_rev, W_contra, u_topic, h_rumor, h_intact, 0.50f,
                                       {std::vector<float>(e_confirm, e_confirm + D)}, ss);
                p2_pr += r.p_after[0];
            }
            // P3: High-overlap NEUTRAL mention (should wake, yet barely move belief!)
            {
                auto r = eval_polarity(law, W_fwd, W_rev, W_contra, u_topic, h_rumor, h_intact, 0.62f,
                                       {std::vector<float>(e_neutral, e_neutral + D)}, ss);
                p3_dp += std::fabs(r.p_after[0] - 0.62f);
                p3_wk += r.woke ? 1.0 : 0.0;
            }
            // P4: Indirect orthogonal clue (regression check vs Wave 1 D1_Flip!)
            {
                float h_a[D], h_b[D], e_b[D], x_o[D];
                rand_unit(rng, h_a); rand_unit(rng, h_b); rand_unit(rng, e_b); rand_unit(rng, x_o);
                float Wf[D*D]{}, Wr[D*D]{}, Wc[D*D]{};
                for (int rep = 0; rep < 6; ++rep) { train_hebb(Wf, h_b, e_b, 0.25f); train_hebb(Wr, e_b, h_b, 0.25f); }
                auto r = eval_polarity(law, Wf, Wr, Wc, x_o, h_a, h_b, 0.65f,
                                       {std::vector<float>(e_b, e_b + D)}, ss);
                p4_flip += (r.p_after[1] > r.p_after[0]) ? 1.0 : 0.0;
            }
            // P5: 1 confirming + 2 disconfirming high-overlap clues (prior rumor = 0.65)
            {
                auto r = eval_polarity(law, W_fwd, W_rev, W_contra, u_topic, h_rumor, h_intact, 0.65f,
                                       {std::vector<float>(e_confirm, e_confirm + D),
                                        std::vector<float>(e_disconf, e_disconf + D),
                                        std::vector<float>(e_disconf, e_disconf + D)}, ss);
                p5_pi += r.p_after[1];
            }
        }
        double inv = 1.0 / kSeeds;
        p1_pi *= inv; p1_flip *= inv; p2_pr *= inv; p3_dp *= inv; p3_wk *= inv; p4_flip *= inv; p5_pi *= inv;
        std::printf("%-22s |   %5.3f     %5.2f   |    %5.3f    |   %5.3f     %5.2f |   %5.2f  |   %5.3f\n",
                    pol_name(law), p1_pi, p1_flip, p2_pr, p3_dp, p3_wk, p4_flip, p5_pi);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"law\": \"" << pol_name(law) << "\""
           << ", \"p1_disconf_p_intact\": " << std::fixed << std::setprecision(4) << p1_pi
           << ", \"p1_flip_rate\": " << p1_flip
           << ", \"p2_confirm_p_rumor\": " << p2_pr
           << ", \"p3_neutral_abs_dp\": " << p3_dp
           << ", \"p3_neutral_wake\": " << p3_wk
           << ", \"p4_indirect_flip\": " << p4_flip
           << ", \"p5_mix_p_intact\": " << p5_pi << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave5_signed_polarity_lab.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave5_signed_polarity_lab.json\n");
    return 0;
}
