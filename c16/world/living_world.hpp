#pragma once
// Campaign 16 — Heterogeneous Continuous Living World (D=64)
// Combines:
//   - 5 verified cached real D=256 llama.cpp prose streams (fixed deterministic orthogonal 256->64 adapter)
//   - 100% organic entangled relational ecology (48 factors, zero isolated primitives, zero harness-injected G!)
//   - Multi-level buried exceptions (G^(1) -> G^(2) -> G^(3)) with identifiable AND unidentifiable contexts
//   - Buried nonlinear curvature domain (M_curv)
//   - Non-commutative SO(3) coupled rotations (R_B o R_A != R_A o R_B)
//   - Calibrated Null / NoisyTV distractors
//   - Active world-coupled inquiry service (truthful src0, fallible src1, and genuine unavailability)

#include "../core/ch_types.hpp"
#include "../core/ch_math.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace ch {

struct ProseStream64 {
    std::string name;
    int N = 0;
    std::vector<float> X; // [N * D]
    std::vector<float> Y; // [N * D]
};

struct LivingWorld {
    uint32_t world_seed = 160501u;
    std::mt19937 rng;

    // 5 real cached prose streams projected 256 -> D=64 via fixed deterministic orthogonal adapter
    std::vector<ProseStream64> prose;
    bool prose_loaded = false;

    // Organic entangled ecology (48 latent factor directions, zero isolated primitives!)
    static constexpr int N_FACTORS = 48;
    float F_c[N_FACTORS][D]; // coordinate shift
    float F_b[N_FACTORS][D]; // displacement shift

    // Buried exception hierarchy: v1 (childhood), v2 (masked by v1), v3 (masked by v2), v_unid (unidentifiable)
    float v1[D], v2[D], v3[D], v_unid[D], v_curv[D];
    float ctx_v1[D], ctx_v2[D], ctx_v3[D];

    // Centers of named world locales (NEVER revealed to the individual!)
    float c_mchild_id[D];
    float c_mchild_unid[D];
    float c_mdeep1[D];
    float c_mdeep2[D];
    float c_mcurv[D];
    float c_noisytv[D];
    float c_so3_a[D], c_so3_b[D], c_so3_d[D];

    // Unseen entangled combination probe (x_probe, y_probe)
    float probe_ent_base_c[D], probe_ent_base_b[D];

    static void make_unit(std::mt19937& g, float* v) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int d = 0; d < D; ++d) v[d] = nd(g);
        float n = sqrtf(vnorm2(v) + 1e-12f);
        for (int d = 0; d < D; ++d) v[d] /= n;
    }

    static bool load_raw_256(const std::string& path, int& N, std::vector<float>& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[2] = {0, 0};
        f.read(reinterpret_cast<char*>(hdr), 8);
        if (!f || hdr[1] != 256u) return false;
        N = (int)hdr[0];
        out.resize((size_t)N * 256);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(float));
        return (bool)f;
    }

    void init(uint32_t seed) {
        world_seed = seed;
        rng.seed(seed);

        // 1. Load 5 cached real D=256 prose streams & project via fixed seeded Johnson-Lindenstrauss adapter
        std::mt19937 prng(160999u);
        std::normal_distribution<float> pnd(0.0f, 1.0f / sqrtf((float)D));
        std::vector<float> P((size_t)D * 256);
        for (float& v : P) v = pnd(prng);

        struct EraPath { const char* name; const char* prev; const char* curr; };
        const EraPath paths[5] = {
            {"CONJ", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin",
                     "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin"},
            {"LIN",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",
                     "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin"},
            {"HSTA", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin",
                     "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin"},
            {"HSTB", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin",
                     "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin"},
            {"SHUF", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin",
                     "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin"}
        };
        prose.clear();
        prose_loaded = true;
        for (int e = 0; e < 5; ++e) {
            int n1 = 0, n2 = 0;
            std::vector<float> x256, y256;
            if (!load_raw_256(paths[e].prev, n1, x256) || !load_raw_256(paths[e].curr, n2, y256) || n1 != n2) {
                prose_loaded = false;
                break;
            }
            ProseStream64 ps;
            ps.name = paths[e].name;
            ps.N = n1;
            ps.X.assign((size_t)n1 * D, 0.0f);
            ps.Y.assign((size_t)n1 * D, 0.0f);
            // Offset prose slightly into its own manifold region (+4.0 * e0) so it coexists cleanly
            for (int t = 0; t < n1; ++t) {
                for (int i = 0; i < D; ++i) {
                    float sx = 0.0f, sy = 0.0f;
                    const float* Pi = P.data() + (size_t)i * 256;
                    const float* xt = x256.data() + (size_t)t * 256;
                    const float* yt = y256.data() + (size_t)t * 256;
                    for (int j = 0; j < 256; ++j) { sx += Pi[j] * xt[j]; sy += Pi[j] * yt[j]; }
                    ps.X[(size_t)t * D + i] = sx + (i == 0 ? 4.5f : 0.0f);
                    ps.Y[(size_t)t * D + i] = sy + (i == 0 ? 4.5f : 0.0f);
                }
            }
            prose.push_back(std::move(ps));
        }

        // 2. Generate 48 organic relational factors
        for (int f = 0; f < N_FACTORS; ++f) {
            make_unit(rng, F_c[f]);
            make_unit(rng, F_b[f]);
            for (int d = 0; d < D; ++d) { F_c[f][d] *= 1.55f; F_b[f][d] *= 1.90f; }
        }
        make_unit(rng, v1); make_unit(rng, v2); make_unit(rng, v3);
        make_unit(rng, v_unid); make_unit(rng, v_curv);
        make_unit(rng, ctx_v1); make_unit(rng, ctx_v2); make_unit(rng, ctx_v3);

        // 3. Well-separated world locales
        auto place = [&](float* c, float radius) {
            make_unit(rng, c);
            for (int d = 0; d < D; ++d) c[d] *= radius;
        };
        place(c_mchild_id, 6.0f);
        place(c_mchild_unid, 6.5f);
        place(c_mdeep1, 7.0f);
        place(c_mdeep2, 7.5f);
        place(c_mcurv, 8.0f);
        place(c_noisytv, 8.5f);
        place(probe_ent_base_c, 5.2f);
        make_unit(rng, probe_ent_base_b);
        for (int d = 0; d < D; ++d) probe_ent_base_b[d] *= 0.8f;

        // Nearby SO(3) charts so they sit inside each other's MAX_NBR neighborhood!
        std::memset(c_so3_a, 0, sizeof(c_so3_a));
        std::memset(c_so3_b, 0, sizeof(c_so3_b));
        std::memset(c_so3_d, 0, sizeof(c_so3_d));
        c_so3_a[20] = -4.0f; c_so3_a[21] = 0.0f;
        c_so3_b[20] = -4.0f; c_so3_b[21] = 1.8f;
        c_so3_d[20] = -4.0f; c_so3_d[22] = 1.8f;
    }

    static void apply_so3_rot(int p, float theta, const float* x, float* y) {
        std::memcpy(y, x, sizeof(float) * D);
        float c = cosf(theta), s = sinf(theta);
        for (int b = 0; b < 3; ++b) {
            int i = b * 3 + p;
            y[i]     = c * x[i] - s * x[i + 1];
            y[i + 1] = s * x[i] + c * x[i + 1];
        }
    }

    // Emit an entangled pair along factor f (ZERO isolated primitives!)
    void sample_entangled_factor(int f, float noise_sigma, int count,
                                 std::vector<std::vector<float>>& xs,
                                 std::vector<std::vector<float>>& ys) {
        std::normal_distribution<float> eps(0.0f, noise_sigma);
        int bg_f = (f + 7) % N_FACTORS;
        for (int pair = 0; pair < 2; ++pair) {
            float base_c[D], base_b[D];
            make_unit(rng, base_c);
            make_unit(rng, base_b);
            for (int d = 0; d < D; ++d) { base_c[d] *= 3.8f; base_b[d] *= 0.6f; }
            for (int side = 0; side < 2; ++side) {
                for (int t = 0; t < count; ++t) {
                    std::vector<float> x(D), y(D);
                    for (int d = 0; d < D; ++d) {
                        x[d] = base_c[d] + (side ? F_c[f][d] : 0.0f) + (pair ? 0.5f * F_c[bg_f][d] : 0.0f) + 0.08f * eps(rng);
                        y[d] = x[d] + base_b[d] + (side ? F_b[f][d] : 0.0f) + (pair ? 0.5f * F_b[bg_f][d] : 0.0f) + eps(rng);
                    }
                    xs.push_back(std::move(x));
                    ys.push_back(std::move(y));
                }
            }
        }
    }

    // Sample buried exception locale (type: 0=M_child_id, 1=M_child_unid, 2=M_deep1, 3=M_deep2)
    void sample_buried_locale(int type, int t_idx, float noise_sigma,
                              float* x, float* y, float* h_ctx, bool* has_ctx) {
        std::normal_distribution<float> eps(0.0f, noise_sigma);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        float s0 = (t_idx & 1) ? 1.3f : -1.3f;
        float s1 = (t_idx & 2) ? 1.1f : -1.1f;
        float se = (t_idx & 4) ? 0.65f : -0.65f;
        *has_ctx = false;

        if (type == 0) {
            // M_child_id: masked by F_b[0], F_b[1]; exception v1; IDENTIFIABLE context ctx_v1!
            *has_ctx = true;
            for (int d = 0; d < D; ++d) {
                x[d] = c_mchild_id[d] + 0.05f * eps(rng);
                y[d] = x[d] + s0 * F_b[0][d] + s1 * F_b[1][d] + se * v1[d] + eps(rng);
                h_ctx[d] = (se > 0 ? 1.0f : -1.0f) * ctx_v1[d] + nd(rng);
            }
        } else if (type == 1) {
            // M_child_unid: masked by F_b[0], F_b[2]; exception v_unid; UNIDENTIFIABLE pure noise context!
            *has_ctx = true;
            for (int d = 0; d < D; ++d) {
                x[d] = c_mchild_unid[d] + 0.05f * eps(rng);
                y[d] = x[d] + s0 * F_b[0][d] + s1 * F_b[2][d] + se * v_unid[d] + eps(rng);
                h_ctx[d] = nd(rng); // Zero predictive signal!
            }
        } else if (type == 2) {
            // M_deep1: masked by F_b[0] AND BIG v1 (invisible until v1 is promoted into G!)
            *has_ctx = true;
            for (int d = 0; d < D; ++d) {
                x[d] = c_mdeep1[d] + 0.05f * eps(rng);
                y[d] = x[d] + s0 * F_b[0][d] + 2.3f * ((t_idx & 2) ? 1.0f : -1.0f) * v1[d] + se * v2[d] + eps(rng);
                h_ctx[d] = (se > 0 ? 1.0f : -1.0f) * ctx_v2[d] + nd(rng);
            }
        } else {
            // M_deep2: masked by F_b[3] AND BIG v2 (invisible until v2 is promoted into G^(2) -> G^(3)!)
            *has_ctx = true;
            for (int d = 0; d < D; ++d) {
                x[d] = c_mdeep2[d] + 0.05f * eps(rng);
                y[d] = x[d] + s0 * F_b[3][d] + 2.3f * ((t_idx & 2) ? 1.0f : -1.0f) * v2[d] + se * v3[d] + eps(rng);
                h_ctx[d] = (se > 0 ? 1.0f : -1.0f) * ctx_v3[d] + nd(rng);
            }
        }
    }

    // Sample buried nonlinear curvature locale (smooth sin/quad along v_curv buried under F_b[0], F_b[1])
    void sample_curv_locale(int t_idx, float noise_sigma, float* x, float* y) {
        std::normal_distribution<float> eps(0.0f, noise_sigma);
        float phase = ((float)(t_idx % 24) / 24.0f) * 2.0f - 1.0f; // [-1, 1]
        float s0 = (t_idx & 1) ? 1.2f : -1.2f;
        float nl = 0.85f * (2.0f * phase * phase - 1.0f);
        for (int d = 0; d < D; ++d) {
            x[d] = c_mcurv[d] + phase * ctx_v1[d] + 0.03f * eps(rng);
            y[d] = x[d] + s0 * F_b[0][d] + nl * v_curv[d] + eps(rng);
        }
    }

    // Sample NoisyTV distractor (pure isotropic noise, zero lawful structure)
    void sample_noisytv(float* x, float* y) {
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (int d = 0; d < D; ++d) {
            x[d] = c_noisytv[d] + 0.1f * nd(rng);
            y[d] = x[d] + nd(rng);
        }
    }

    // World inquiry service: inspects ONLY req.center & req.query_dir (never internal chart IDs!)
    // Returns (RespType, source_id, val)
    struct ServiceAnswer { RespType type; int source_id; float val; int matched_locale; };
    ServiceAnswer answer_inquiry(const InquiryRequest& req, int step_count, bool allow_fallible) {
        // Identify nearest world locale strictly from req.center
        const float* locs[4] = {c_mchild_id, c_mchild_unid, c_mdeep1, c_mdeep2};
        const float* axes[4] = {v1, v_unid, v2, v3};
        int best_l = -1;
        float best_d2 = 3.0f;
        for (int l = 0; l < 4; ++l) {
            float d2 = vdist2(req.center, locs[l]);
            if (d2 < best_d2) { best_d2 = d2; best_l = l; }
        }
        // Genuine unavailability ~25% of first attempts
        if ((step_count % 4) == 0 && req.status == REQ_OPEN) {
            return {RESP_UNAVAILABLE, -1, 0.0f, best_l};
        }
        if (best_l < 0) return {RESP_UNAVAILABLE, -1, 0.0f, -1};

        // Truthful projection of upcoming +1 branch along req.query_dir
        float true_proj = vdot(req.query_dir, axes[best_l]);
        float true_val = (true_proj >= 0.0f) ? 1.0f : -1.0f;

        // Fallible source src1 occasionally gives inverted answer so individual learns source credibility!
        if (allow_fallible && (step_count % 5) == 3) {
            return {RESP_VALUE, 1, -true_val, best_l};
        }
        return {RESP_VALUE, 0, true_val, best_l};
    }
};

} // namespace ch
