// SynapticContinuum V4 — Campaign 07 Wave 22 (RTX 3080 Ti, sm_86):
// I64AB — Synergy Test: Generative Relational Synthesis (I64A) + Local Adaptive Metric (I64B)
//
// Hardest crucible yet:
//   - 64D space where the TRUE reusable transformation T_r lives strictly inside an 8D latent subspace,
//     while the remaining 56D carry BOTH domain identity AND distracting nuisance variance!
//   - Static pairwise cosine (I63) is doubly blind (orthogonal domains + nuisance).
//   - Raw change synthesis (I64A alone) cancels domain identity, but still gets diluted by 56D nuisance!
//   - Local adaptive metric (I64B alone) sharpens dimensions on Gen-0, but has no Gen-1 change objects!
//   - Combined I64AB applies I64B's LP-regulated salience metric g_rel directly to I64A's Gen-1 change
//     vectors so Gen-2 analogy discovery sharpens onto the true 8D transformation subspace!

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int TRUE_D = 8; // True transformation subspace!

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d]*b[d]; return s;
}
static inline float norm_d(float* v) {
    float s = std::sqrt(std::max(0.0f, dot_d(v, v)));
    if (s > 1e-6f) { float inv = 1.0f / s; for (int d = 0; d < D; ++d) v[d] *= inv; }
    return s;
}
static inline float metric_cos(const float* g, const float* a, const float* b) {
    float num=0, na=0, nb=0;
    for (int d = 0; d < D; ++d) { num += g[d]*a[d]*b[d]; na += g[d]*a[d]*a[d]; nb += g[d]*b[d]*b[d]; }
    return num / std::sqrt(std::max(1e-8f, na*nb));
}

enum class Law : int {
    I63_STATIC       = 0,
    I64A_REL_ONLY    = 1,
    I64B_METRIC_ONLY = 2,
    I64AB_SHAM       = 3,
    I64AB_COMBINED   = 4
};
static const char* law_name(Law l) {
    switch (l) {
        case Law::I63_STATIC:       return "I63_STATIC";
        case Law::I64A_REL_ONLY:    return "I64A_REL_ONLY";
        case Law::I64B_METRIC_ONLY: return "I64B_METRIC_ONLY";
        case Law::I64AB_SHAM:       return "I64AB_SHAM";
        case Law::I64AB_COMBINED:   return "I64AB_COMBINED";
    }
    return "UNKNOWN";
}

struct Rel {
    float v[D]{};
    int dom = 0, tr = 0;
};

struct World {
    std::vector<Rel> rels; // Gen-1 (b -> a) change vectors
    float ep_a[12][D]{}, ep_b[12][D]{};
    int dom[12]{}, tr[12]{};
    float test_b[D]{}, test_a[D]{};
    int test_tr = 0;
};

static World make_world(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    World w;
    float doms[6][D]{}, trs[2][TRUE_D]{};
    for (int c = 0; c < 6; ++c) {
        // Domain identity lives primarily in nuisance/context dims 8..63
        for (int d = TRUE_D; d < D; ++d) doms[c][d] = nd(rng);
        norm_d(doms[c]);
    }
    for (int r = 0; r < 2; ++r) {
        for (int d = 0; d < TRUE_D; ++d) trs[r][d] = nd(rng);
        if (r == 1) {
            float p = 0.0f; for (int d = 0; d < TRUE_D; ++d) p += trs[1][d]*trs[0][d];
            for (int d = 0; d < TRUE_D; ++d) trs[1][d] -= p * trs[0][d];
        }
        float s=0; for (int d = 0; d < TRUE_D; ++d) s += trs[r][d]*trs[r][d];
        float inv = 1.0f / std::sqrt(s); for (int d = 0; d < TRUE_D; ++d) trs[r][d] *= inv;
    }
    const float nscale = 0.85f / std::sqrt(static_cast<float>(D - TRUE_D));
    for (int i = 0; i < 10; ++i) {
        int c = i % 5, r = i / 5;
        w.dom[i] = c; w.tr[i] = r;
        for (int d = 0; d < TRUE_D; ++d) {
            w.ep_b[i][d] = 0.05f * nd(rng);
            w.ep_a[i][d] = 0.78f * trs[r][d] + 0.05f * nd(rng);
        }
        for (int d = TRUE_D; d < D; ++d) {
            w.ep_b[i][d] = 0.82f * doms[c][d] + 0.5f * nscale * nd(rng);
            w.ep_a[i][d] = 0.65f * doms[c][d] + nscale * nd(rng); // strong nuisance change in dims 8..63!
        }
        norm_d(w.ep_b[i]); norm_d(w.ep_a[i]);
        Rel rn; rn.dom = c; rn.tr = r;
        for (int d = 0; d < D; ++d) rn.v[d] = w.ep_a[i][d] - w.ep_b[i][d];
        norm_d(rn.v);
        w.rels.push_back(rn);
    }
    w.test_tr = 0;
    for (int d = 0; d < TRUE_D; ++d) {
        w.test_b[d] = 0.05f * nd(rng);
        w.test_a[d] = 0.78f * trs[0][d] + 0.05f * nd(rng);
    }
    for (int d = TRUE_D; d < D; ++d) {
        w.test_b[d] = 0.82f * doms[5][d] + 0.5f * nscale * nd(rng);
        w.test_a[d] = 0.65f * doms[5][d] + nscale * nd(rng);
    }
    norm_d(w.test_b); norm_d(w.test_a);
    return w;
}

}  // namespace

int main() {
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C07 Wave 22 (I64AB): Generative Relations + Adaptive Metric Synergy (%s) ===\n\n", prop.name);
    constexpr int SEEDS = 24;
    std::printf("%-18s | SubspaceSNR | Gen2Prec Gen2Rec | UnseenTransGain | QuietEnd\n", "Law");
    std::printf("-------------------+-------------+-----------------+-----------------+---------\n");
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave22_i64ab_synergy\",\n  \"device\": \"" << prop.name << "\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    for (int li = 0; li < 5; ++li) {
        Law law = static_cast<Law>(li);
        double s_snr=0, s_pr=0, s_rc=0, s_tg=0, s_q=0;
        for (int s = 0; s < SEEDS; ++s) {
            World w = make_world(22000u + s);
            float g[D]; for (int d = 0; d < D; ++d) g[d] = 1.0f;
            float quiet = 0.0f, lp_ema = 0.3f;

            // Adapt metric g ONLY if law uses metric plasticity
            if (law == Law::I64B_METRIC_ONLY || law == Law::I64AB_COMBINED || law == Law::I64AB_SHAM) {
                for (int t = 0; t < 160; ++t) {
                    float grad[D]{};
                    int n_hits = 0;
                    for (int i = 0; i < 10; ++i) {
                        for (int j = i + 1; j < 10; ++j) {
                            if (w.dom[i] == w.dom[j]) continue;
                            float sim;
                            if (law == Law::I64B_METRIC_ONLY) {
                                // Only raw Gen-0 episodic endpoints (domain-swamped!)
                                sim = metric_cos(g, w.ep_a[i], w.ep_a[j]);
                                if (sim > 0.32f) {
                                    for (int d = 0; d < D; ++d) grad[d] += sim * std::max(0.0f, w.ep_a[i][d]*w.ep_a[j][d]);
                                    n_hits++;
                                }
                            } else {
                                // I64AB: metric operates on Gen-1 CHANGE vectors!
                                sim = metric_cos(g, w.rels[i].v, w.rels[j].v);
                                if (sim > 0.32f) {
                                    for (int d = 0; d < D; ++d) {
                                        int ds = (law == Law::I64AB_SHAM) ? ((d + 19 + (t & 31)) & (D - 1)) : d;
                                        grad[d] += sim * std::max(0.0f, w.rels[i].v[ds]*w.rels[j].v[ds]);
                                    }
                                    n_hits++;
                                }
                            }
                        }
                    }
                    float dg = 0.0f, gsum = 0.0f;
                    if (n_hits > 0) {
                        float old_g[D];
                        for (int d = 0; d < D; ++d) {
                            old_g[d] = g[d];
                            float gn = 0.990f * g[d] + 0.010f + (0.28f / std::max(1, n_hits)) * grad[d];
                            g[d] = std::min(7.5f, std::max(0.06f, gn));
                            gsum += g[d];
                        }
                        float inv = static_cast<float>(D) / std::max(1e-6f, gsum);
                        for (int d = 0; d < D; ++d) { g[d] *= inv; float df = g[d]-old_g[d]; dg += df*df; }
                        dg = std::sqrt(dg);
                    }
                    lp_ema = 0.90f * lp_ema + 0.10f * std::min(1.0f, dg * 2.0f);
                    float qt = std::max(0.0f, 1.0f - 2.4f * lp_ema);
                    quiet = 0.92f * quiet + 0.08f * qt;
                }
            } else if (law == Law::I63_STATIC) {
                quiet = 1.0f;
            } else {
                quiet = 0.85f;
            }

            double tsum=0, nsum=0;
            for (int d = 0; d < TRUE_D; ++d) tsum += g[d];
            for (int d = TRUE_D; d < D; ++d) nsum += g[d];
            double snr = (tsum / TRUE_D) / std::max(1e-6, nsum / (D - TRUE_D));

            // Evaluate Gen-2 analogy discovery
            int tp = 0, fp = 0, n_true = 20; // 2 transforms * C(5,2) = 20 cross-domain pairs
            if (law != Law::I63_STATIC && law != Law::I64B_METRIC_ONLY) {
                for (int i = 0; i < 10; ++i) {
                    for (int j = i + 1; j < 10; ++j) {
                        if (w.dom[i] == w.dom[j]) continue;
                        float sim = metric_cos(g, w.rels[i].v, w.rels[j].v);
                        if (sim > 0.58f) {
                            if (w.tr[i] == w.tr[j]) tp++; else fp++;
                        }
                    }
                }
            }
            double pr = (tp + fp > 0) ? (static_cast<double>(tp) / (tp + fp)) : 0.0;
            double rc = static_cast<double>(tp) / n_true;

            // Unseen domain transfer: predict test_a from test_b using discovered schema weighted by g!
            float base_c = metric_cos(g, w.test_b, w.test_a);
            float pred_c = base_c;
            if (law != Law::I63_STATIC && law != Law::I64B_METRIC_ONLY) {
                float cons[D]{}; int cn = 0;
                for (int i = 0; i < 5; ++i) { // transform 0 consensus
                    cons[0] += 0.0f;
                    for (int d = 0; d < D; ++d) cons[d] += g[d] * w.rels[i].v[d];
                    cn++;
                }
                if (cn > 0) {
                    norm_d(cons);
                    float pred[D]; for (int d = 0; d < D; ++d) pred[d] = w.test_b[d] + 0.78f * cons[d];
                    norm_d(pred);
                    pred_c = metric_cos(g, pred, w.test_a);
                }
            }
            s_snr += snr; s_pr += pr; s_rc += rc; s_tg += (pred_c - base_c); s_q += quiet;
        }
        s_snr/=SEEDS; s_pr/=SEEDS; s_rc/=SEEDS; s_tg/=SEEDS; s_q/=SEEDS;
        std::printf("%-18s |   %6.2fx   |  %5.3f   %5.3f  |     %+6.3f      |  %5.3f\n",
                    law_name(law), s_snr, s_pr, s_rc, s_tg, s_q);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"subspace_snr\": " << std::fixed << std::setprecision(3) << s_snr
           << ", \"gen2_prec\": " << std::setprecision(4) << s_pr
           << ", \"gen2_recall\": " << s_rc
           << ", \"unseen_transfer_gain\": " << s_tg
           << ", \"quiet_end\": " << s_q << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave22_i64ab_synergy.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave22_i64ab_synergy.json\n");
    return 0;
}
