// SynapticContinuum V4 — Campaign 07 Wave 6: Exact Sphere-Tangent Contrastive Decomposition
// & Double-Well Bistable Evidence Accumulation ("I57 seed")
//
// Mathematical principle (zero keywords, zero symbolic negation rules, zero LLM):
//   For ANY set of unit-norm competing hypotheses {h_m}:
//     u_shared = unit(mean_m h_m)              --> WAKING RELEVANCE subspace ("what is this about?")
//     u_delta_m = unit(h_m - mean_j h_j)       --> DIAGNOSTIC TANGENT axis ("what separates h_m from alternatives?")
//   Exact orthogonality for M=2: (h1 + h2) ⊥ (h1 - h2)!
//     - Shared topic/setting ("footbridge", "cat", "rain") cancels EXACTLY to 0 on u_delta_m.
//     - A neutral mention wakes via u_shared but exerts ~0 force on u_delta_m.
//     - A disconfirming clue on the same topic projects negatively onto u_delta_rumor and positively onto u_delta_intact.
//     - A similar-entity distractor (Mittens vs Pip in the rain!) projects POSITIVELY onto (Mittens - Pip)
//       without being corrupted by subtracting an unrelated rain origin x0!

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

enum class AxisLaw : uint8_t {
    UNSIGNED_EXPLANATORY   = 0,
    ORIGIN_RESIDUAL        = 1,
    SPHERE_TANGENT         = 2,
    TANGENT_BISTABLE       = 3
};

static const char* axis_name(AxisLaw l) {
    switch (l) {
        case AxisLaw::UNSIGNED_EXPLANATORY: return "UNSIGNED_EXPLANATORY";
        case AxisLaw::ORIGIN_RESIDUAL:      return "ORIGIN_RESIDUAL";
        case AxisLaw::SPHERE_TANGENT:       return "SPHERE_TANGENT";
        case AxisLaw::TANGENT_BISTABLE:     return "TANGENT_BISTABLE";
    }
    return "UNKNOWN";
}

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (uint32_t i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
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
static inline float residual_proj(const float v[D], const float ref[D], float out[D]) {
    float p = dot_d(v, ref);
    for (uint32_t i = 0; i < D; ++i) out[i] = v[i] - p * ref[i];
    float rn = norm_raw(out);
    if (rn > 1e-5f) { float inv = 1.0f / rn; for (uint32_t i = 0; i < D; ++i) out[i] *= inv; }
    else std::memset(out, 0, sizeof(float) * D);
    return rn;
}
static inline float mat_vec_d(const float* W, const float x[D], float out[D]) {
    for (uint32_t r = 0; r < D; ++r) {
        float acc = 0.0f; const float* row = W + r * D;
        for (uint32_t c = 0; c < D; ++c) acc += row[c] * x[c];
        out[r] = acc;
    }
    float rn = norm_raw(out); norm_d(out); return rn;
}
static inline void train_hebb(float* W, const float from[D], const float to[D], float eta) {
    for (uint32_t r = 0; r < D; ++r) {
        float* row = W + r * D;
        for (uint32_t c = 0; c < D; ++c) row[c] = (1.0f - 0.015f * eta) * row[c] + eta * to[r] * from[c];
    }
}

static void score_pair(AxisLaw law,
                       const float W_fwd[D*D], const float W_rev[D*D],
                       const float x0[D], const float h0[D], const float h1[D],
                       float p0_init,
                       const std::vector<std::vector<float>>& clues,
                       float out_p[2], bool& out_woke) {
    const float* H[2] = {h0, h1};
    // Exact sphere-tangent decomposition: u_shared ⊥ u_delta!
    float u_shared[D]{}, u_delta[2][D]{};
    for (uint32_t i = 0; i < D; ++i) u_shared[i] = 0.5f * (h0[i] + h1[i]);
    norm_d(u_shared);
    for (uint32_t i = 0; i < D; ++i) {
        u_delta[0][i] = h0[i] - h1[i];
        u_delta[1][i] = h1[i] - h0[i];
    }
    norm_d(u_delta[0]); norm_d(u_delta[1]);

    float pred_h[2][D]{}, pred_c[2]{};
    float dh0[2][D]{}, dh0_n[2]{};
    for (int m = 0; m < 2; ++m) {
        pred_c[m] = std::min(1.0f, mat_vec_d(W_fwd, H[m], pred_h[m]));
        dh0_n[m] = residual_proj(H[m], x0, dh0[m]);
    }

    float raw[2]{};
    float diag_field = 0.0f; // Accumulated signed diagnostic tilt for double-well bistable law
    uint32_t n_obs = 0u;
    out_woke = false;

    for (const auto& clv : clues) {
        const float* e = clv.data();
        float retro[D]{};
        const float rconf = std::min(1.0f, mat_vec_d(W_rev, e, retro));
        float rel = std::max(dot_d(e, x0), dot_d(e, u_shared));
        for (int m = 0; m < 2; ++m) {
            rel = std::max(rel, dot_d(e, H[m]));
            if (rconf > 0.05f) rel = std::max(rel, rconf * dot_d(retro, H[m]));
        }
        if (rel < 0.34f) continue;
        out_woke = true;
        n_obs += 1u;

        float de0[D]{};
        float de0_n = residual_proj(e, x0, de0);

        for (int m = 0; m < 2; ++m) {
            const float s_fwd = pred_c[m] * dot_d(pred_h[m], e);
            const float s_rev = rconf * dot_d(retro, H[m]);
            const float s_sim = dot_d(H[m], e);
            if (law == AxisLaw::UNSIGNED_EXPLANATORY) {
                raw[m] += 1.25f * s_fwd + 1.25f * s_rev + 0.25f * s_sim;
            } else if (law == AxisLaw::ORIGIN_RESIDUAL) {
                const float r_gate = std::min(1.0f, dh0_n[m] * de0_n * 3.0f);
                const float r_align = r_gate * dot_d(dh0[m], de0);
                raw[m] += 0.75f * s_fwd + 0.75f * s_rev + 2.20f * r_align;
            } else {
                // SPHERE_TANGENT or TANGENT_BISTABLE:
                // Exact orthogonal projection onto u_delta[m] cancels ALL shared topic/setting overlap!
                // Combined with acquired W_fwd / W_rev predictive consistency (no negation rules!).
                const float s_diag = dot_d(u_delta[m], e);
                const float s_pred_diag = pred_c[m] * dot_d(pred_h[m], e) + rconf * dot_d(retro, H[m]);
                raw[m] += 2.35f * s_diag + 0.85f * s_pred_diag;
                if (m == 0) diag_field += (2.35f * s_diag + 0.85f * s_pred_diag);
                else        diag_field -= (2.35f * s_diag + 0.85f * s_pred_diag);
            }
        }
    }

    if (law == AxisLaw::TANGENT_BISTABLE) {
        // Double-well Landau-style relaxation (x = 2*p - 1 in [-1, 1]):
        //   dx/dt = x - x^3 + c * h_evid    (hysteresis resists noise; decisive tilt flips cleanly!)
        float x = 2.0f * p0_init - 1.0f;
        const float h_tilt = (n_obs > 0u) ? (0.45f * diag_field / std::sqrt(static_cast<float>(n_obs))) : 0.0f;
        for (int t = 0; t < 18; ++t) {
            const float dx = 0.22f * (0.45f * x - 0.65f * x * x * x + h_tilt);
            x = std::clamp(x + dx, -0.99f, 0.99f);
        }
        out_p[0] = 0.5f * (1.0f + x);
        out_p[1] = 1.0f - out_p[0];
        return;
    }

    if (n_obs > 0u) {
        float en = 1.0f / std::max(1.0f, static_cast<float>(n_obs) * 0.72f);
        raw[0] *= en; raw[1] *= en;
    }
    const float eg = (n_obs > 0u) ? 0.92f : 1.0f;
    float p0[2] = {p0_init, 1.0f - p0_init};
    float lg[2] = {
        eg * std::log(std::max(p0[0], 1e-6f)) + 2.40f * raw[0],
        eg * std::log(std::max(p0[1], 1e-6f)) + 2.40f * raw[1]
    };
    float ml = std::max(lg[0], lg[1]);
    float e0 = std::exp(lg[0] - ml), e1 = std::exp(lg[1] - ml);
    out_p[0] = e0 / (e0 + e1);
    out_p[1] = e1 / (e0 + e1);
}

// Helper: load StoryWorld C06 real embeddings to test ACTUAL Mittens-vs-Pip & Compass vignettes!
static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t d = 0;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}

static void proj64(const float z[256], float out[D]) {
    for (uint32_t i = 0; i < D; ++i) {
        float a = z[i], b = z[i+64], c = z[i+128], d = z[i+192];
        uint32_t pat = i & 3u;
        out[i] = 0.5f * (pat==0 ? a+b+c+d : pat==1 ? a-b+c-d : pat==2 ? a+b-c-d : a-b-c+d);
    }
    norm_d(out);
}

}  // namespace

int main() {
    constexpr int kSeeds = 32;
    const AxisLaw laws[] = {
        AxisLaw::UNSIGNED_EXPLANATORY,
        AxisLaw::ORIGIN_RESIDUAL,
        AxisLaw::SPHERE_TANGENT,
        AxisLaw::TANGENT_BISTABLE
    };

    std::printf("=== C07 Wave 6: Exact Sphere-Tangent Contrastive Axis & Bistable Double-Well (n=%d seeds) ===\n", kSeeds);
    std::printf("%-22s | SimCat(pM) DisC(pI) Neut(Δp) Indir Mix(pI) | REAL_Mittens(pM) REAL_Compass(pC)\n", "Law");
    std::printf("-----------------------+-----------------------------------------------+----------------------------------\n");

    // Load REAL StoryWorld C06 embeddings
    uint32_t sn = 0; std::vector<float> sv;
    bool have_real = load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", sn, sv);
    float r_seq[60][D]{};
    float r_Wf[D*D]{}, r_Wr[D*D]{};
    if (have_real) {
        for (uint32_t i = 0; i < std::min<uint32_t>(sn, 60u); ++i) proj64(sv.data() + i * 256u, r_seq[i]);
        for (uint32_t i = 1; i < 48u; ++i) {
            train_hebb(r_Wf, r_seq[i-1], r_seq[i], 0.14f);
            train_hebb(r_Wr, r_seq[i], r_seq[i-1], 0.14f);
        }
    }

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave6_sphere_tangent_contrast\",\n  \"n_seeds\": " << kSeeds << ",\n  \"laws\": [\n";
    bool first = true;

    for (AxisLaw law : laws) {
        double sim_cat = 0, disc = 0, neut_dp = 0, indir = 0, mix = 0;
        for (int s = 0; s < kSeeds; ++s) {
            std::mt19937 rng(88000u + static_cast<uint32_t>(s) * 3571u);
            float u_cat[D], u_id[D], u_rain[D], u_noise[D];
            rand_unit(rng, u_cat);
            rand_unit(rng, u_id);    orth_to(u_cat, u_id);
            rand_unit(rng, u_rain);  orth_to(u_cat, u_rain); orth_to(u_id, u_rain);
            rand_unit(rng, u_noise); orth_to(u_cat, u_noise); orth_to(u_id, u_noise); orth_to(u_rain, u_noise);

            // Similar-entity trap: Mittens (+id) vs Pip (-id) sharing strong u_cat (+0.80), with UNRELATED rain origin x0!
            float h_mit[D], h_pip[D], e_mit[D], x_rain[D];
            for (uint32_t i = 0; i < D; ++i) {
                h_mit[i]  = 0.80f * u_cat[i] + 0.55f * u_id[i] + 0.24f * u_rain[i];
                h_pip[i]  = 0.80f * u_cat[i] - 0.55f * u_id[i] + 0.24f * u_rain[i];
                e_mit[i]  = 0.72f * u_cat[i] + 0.45f * u_id[i] + 0.52f * u_rain[i]; // rain + Mittens!
                x_rain[i] = 0.90f * u_rain[i] + 0.43f * u_noise[i];
            }
            norm_d(h_mit); norm_d(h_pip); norm_d(e_mit); norm_d(x_rain);
            float Wf[D*D]{}, Wr[D*D]{};
            for (int r = 0; r < 5; ++r) { train_hebb(Wf, h_mit, e_mit, 0.18f); train_hebb(Wr, e_mit, h_mit, 0.18f); }
            float op[2]; bool wk = false;
            // Prior slightly leans WRONG (Pip = 0.62, Mittens = 0.38)
            score_pair(law, Wf, Wr, x_rain, h_pip, h_mit, 0.62f, {std::vector<float>(e_mit, e_mit+D)}, op, wk);
            sim_cat += op[1];

            // High-overlap rumor disconfirmation + neutral + mix
            float h_rum[D], h_int[D], e_dis[D], e_con[D], e_neu[D];
            for (uint32_t i = 0; i < D; ++i) {
                h_rum[i] = 0.78f * u_cat[i] - 0.62f * u_id[i];
                h_int[i] = 0.78f * u_cat[i] + 0.62f * u_id[i];
                e_dis[i] = 0.76f * u_cat[i] + 0.60f * u_id[i] + 0.25f * u_rain[i];
                e_con[i] = 0.76f * u_cat[i] - 0.60f * u_id[i] + 0.25f * u_noise[i];
                e_neu[i] = 0.96f * u_cat[i] + 0.28f * u_noise[i];
            }
            norm_d(h_rum); norm_d(h_int); norm_d(e_dis); norm_d(e_con); norm_d(e_neu);
            float Wf2[D*D]{}, Wr2[D*D]{};
            for (int r = 0; r < 6; ++r) {
                train_hebb(Wf2, h_int, e_dis, 0.22f); train_hebb(Wr2, e_dis, h_int, 0.22f);
                train_hebb(Wf2, h_rum, e_con, 0.22f); train_hebb(Wr2, e_con, h_rum, 0.22f);
            }
            score_pair(law, Wf2, Wr2, u_cat, h_rum, h_int, 0.68f, {std::vector<float>(e_dis, e_dis+D)}, op, wk);
            disc += op[1];
            score_pair(law, Wf2, Wr2, u_cat, h_rum, h_int, 0.62f, {std::vector<float>(e_neu, e_neu+D)}, op, wk);
            neut_dp += std::fabs(op[0] - 0.62f);
            score_pair(law, Wf2, Wr2, u_cat, h_rum, h_int, 0.65f,
                       {std::vector<float>(e_con, e_con+D), std::vector<float>(e_dis, e_dis+D), std::vector<float>(e_dis, e_dis+D)}, op, wk);
            mix += op[1];

            // Indirect orthogonal clue
            float ha[D], hb[D], eb[D], xo[D];
            rand_unit(rng, ha); rand_unit(rng, hb); rand_unit(rng, eb); rand_unit(rng, xo);
            float Wf3[D*D]{}, Wr3[D*D]{};
            for (int r = 0; r < 6; ++r) { train_hebb(Wf3, hb, eb, 0.25f); train_hebb(Wr3, eb, hb, 0.25f); }
            score_pair(law, Wf3, Wr3, xo, ha, hb, 0.65f, {std::vector<float>(eb, eb+D)}, op, wk);
            indir += (op[1] > op[0]) ? 1.0 : 0.0;
        }
        double inv = 1.0 / kSeeds;
        sim_cat *= inv; disc *= inv; neut_dp *= inv; indir *= inv; mix *= inv;

        // REAL StoryWorld C06 Mittens-vs-Pip (origin=seq41[40], h_pip=seq2[1], h_mit=seq3[2], clue=seq42[41])
        float real_mit = 0.0f, real_cmp = 0.0f;
        if (have_real) {
            float op[2]; bool wk = false;
            score_pair(law, r_Wf, r_Wr, r_seq[40], r_seq[1], r_seq[2], 0.50f,
                       {std::vector<float>(r_seq[41], r_seq[41]+D)}, op, wk);
            real_mit = op[1];
            // REAL StoryWorld C06 Compass (origin=seq48[47], h_arthur=seq5[4], h_compass=seq4[3], clues=49,50[48,49])
            score_pair(law, r_Wf, r_Wr, r_seq[47], r_seq[4], r_seq[3], 0.62f,
                       {std::vector<float>(r_seq[48], r_seq[48]+D), std::vector<float>(r_seq[49], r_seq[49]+D)}, op, wk);
            real_cmp = op[1];
        }

        std::printf("%-22s |   %5.3f     %5.3f    %5.3f   %4.2f   %5.3f |      %5.3f            %5.3f\n",
                    axis_name(law), sim_cat, disc, neut_dp, indir, mix, real_mit, real_cmp);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"law\": \"" << axis_name(law) << "\""
           << ", \"sim_cat_p_mittens\": " << std::fixed << std::setprecision(4) << sim_cat
           << ", \"disc_p_intact\": " << disc
           << ", \"neutral_abs_dp\": " << neut_dp
           << ", \"indirect_flip\": " << indir
           << ", \"mix_p_intact\": " << mix
           << ", \"real_story_mittens_p\": " << real_mit
           << ", \"real_story_compass_p\": " << real_cmp << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave6_sphere_tangent_contrast.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave6_sphere_tangent_contrast.json\n");
    return 0;
}
