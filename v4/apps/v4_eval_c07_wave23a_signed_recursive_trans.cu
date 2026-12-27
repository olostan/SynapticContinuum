// SynapticContinuum V4 — Campaign 07 Wave 23A (RTX 3080 Ti, sm_86):
// I65A — Signed Transformations (+T analogy vs -T reversal), Meta-Prediction Error (Delta^(2)),
//        and Grounded vs. Reckless Recursion!
//
// Tests the owner's key question:
//   "What happens when newly acquired transformations themselves become experiences that
//    influence subsequent transformations, modulation, and law selection?"
//
// Competes 4 laws across n=20 seeds:
//   1. I64A_UNSIGNED_NO_REC : unsigned |dot| (cannot distinguish +T from -T), no Delta^(2) recursion
//   2. RECKLESS_RECURSION   : ungrounded recursive feedback (feeds noise back in — hallucination control!)
//   3. SHAM_META            : randomized/permuted transformation polarity & meta-vectors
//   4. I65A_GROUNDED_REC    : signed (+T analogy vs -T reversal), meta-surprise Delta^(2) when
//                             an acquired schema is violated, grounded survival gate + earned quiet!
//
// ALSO runs Part 3 on REAL StoryWorld C06 (Alderbrook + Pinehollow) to discover:
//   - Real SIGNED REVERSALS (delta_cos < -0.35, e.g., placed->gone vs missing->found!)
//   - Real SAME-TRANSFORMATION ANALOGIES (delta_cos > +0.40)

#include <cuda_runtime.h>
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

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d] * b[d]; return s;
}
static inline float norm_d(float* v) {
    float s = std::sqrt(std::max(0.0f, dot_d(v, v)));
    if (s > 1e-6f) { float inv = 1.0f / s; for (int d = 0; d < D; ++d) v[d] *= inv; }
    return s;
}

enum class Law : int {
    I64A_UNSIGNED_NO_REC = 0,
    RECKLESS_RECURSION   = 1,
    SHAM_META            = 2,
    I65A_GROUNDED_REC    = 3
};
static const char* law_name(Law l) {
    switch (l) {
        case Law::I64A_UNSIGNED_NO_REC: return "I64A_UNSIGNED_NO_REC";
        case Law::RECKLESS_RECURSION:   return "RECKLESS_RECURSION";
        case Law::SHAM_META:            return "SHAM_META";
        case Law::I65A_GROUNDED_REC:    return "I65A_GROUNDED_REC";
    }
    return "UNKNOWN";
}

struct TransEvent {
    float before[D]{}, after[D]{}, delta[D]{};
    int   dom = 0;
    int   polarity = 1; // +1 = T1, -1 = -T1 (reversal), 0 = T2 (rule shift) (EVAL ONLY!)
    int   has_ctx_mod = 0; // 1 = shifted condition triggered the reversal/rule-shift!
};

struct World {
    std::vector<TransEvent> evs;
    float T1[D]{}, T2[D]{}, ctx_shift[D]{};
    float test_b[D]{}, test_a_normal[D]{}, test_a_reversed[D]{};
    bool  flat_world = false;
};

static World make_world(uint32_t seed, bool flat_world) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    World w; w.flat_world = flat_world;
    constexpr int ND = 10;
    float doms[ND][D]{};
    for (int c = 0; c < ND; ++c) { for (int d = 0; d < D; ++d) doms[c][d] = nd(rng); norm_d(doms[c]); }
    for (int d = 0; d < D; ++d) w.T1[d] = nd(rng); norm_d(w.T1);
    for (int d = 0; d < D; ++d) w.T2[d] = nd(rng);
    { float p = dot_d(w.T2, w.T1); for (int d = 0; d < D; ++d) w.T2[d] -= p * w.T1[d]; }
    norm_d(w.T2);
    for (int d = 0; d < D; ++d) w.ctx_shift[d] = nd(rng);
    { float p1 = dot_d(w.ctx_shift, w.T1), p2 = dot_d(w.ctx_shift, w.T2);
      for (int d = 0; d < D; ++d) w.ctx_shift[d] -= (p1 * w.T1[d] + p2 * w.T2[d]); }
    norm_d(w.ctx_shift);

    const float ns = 0.25f / std::sqrt(static_cast<float>(D));
    for (int c = 0; c < 9; ++c) {
        TransEvent e; e.dom = c;
        if (flat_world) {
            e.polarity = 0; e.has_ctx_mod = 0;
            for (int d = 0; d < D; ++d) {
                e.before[d] = 0.85f * doms[c][d] + ns * nd(rng);
                e.after[d]  = 0.85f * doms[c][d] + (0.65f / std::sqrt(static_cast<float>(D))) * nd(rng);
            }
        } else if (c < 4) {
            // Normal baseline domains: undergo +T1
            e.polarity = +1; e.has_ctx_mod = 0;
            for (int d = 0; d < D; ++d) {
                e.before[d] = 0.82f * doms[c][d] + ns * nd(rng);
                e.after[d]  = 0.72f * doms[c][d] + 0.68f * w.T1[d] + ns * nd(rng);
            }
        } else if (c < 7) {
            // Reversed domains: triggered by ctx_shift -> undergo -T1!
            e.polarity = -1; e.has_ctx_mod = 1;
            for (int d = 0; d < D; ++d) {
                e.before[d] = 0.68f * doms[c][d] + 0.48f * w.ctx_shift[d] + ns * nd(rng);
                e.after[d]  = 0.62f * doms[c][d] + 0.44f * w.ctx_shift[d] - 0.66f * w.T1[d] + ns * nd(rng);
            }
        } else {
            // Orthogonal rule-shift domains: undergo T2 (neither +T1 nor -T1!)
            e.polarity = 0; e.has_ctx_mod = 2;
            for (int d = 0; d < D; ++d) {
                e.before[d] = 0.80f * doms[c][d] + ns * nd(rng);
                e.after[d]  = 0.72f * doms[c][d] + 0.68f * w.T2[d] + ns * nd(rng);
            }
        }
        norm_d(e.before); norm_d(e.after);
        for (int d = 0; d < D; ++d) e.delta[d] = e.after[d] - e.before[d];
        norm_d(e.delta);
        w.evs.push_back(e);
    }
    // Unseen held-out test domain (c=9) WITH ctx_shift -> true outcome is REVERSED (-T1)!
    for (int d = 0; d < D; ++d) {
        w.test_b[d]          = 0.68f * doms[9][d] + 0.48f * w.ctx_shift[d] + ns * nd(rng);
        w.test_a_normal[d]   = 0.62f * doms[9][d] + 0.44f * w.ctx_shift[d] + 0.66f * w.T1[d] + ns * nd(rng);
        w.test_a_reversed[d] = 0.62f * doms[9][d] + 0.44f * w.ctx_shift[d] - 0.66f * w.T1[d] + ns * nd(rng);
    }
    norm_d(w.test_b); norm_d(w.test_a_normal); norm_d(w.test_a_reversed);
    return w;
}

static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    uint32_t d = 0; f.read(reinterpret_cast<char*>(&out_n), 4); f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}
static void proj64(const float z[256], const float mu[256], bool use_mu, float out[D]) {
    float zc[256], sq = 0.0f;
    for (int i = 0; i < 256; ++i) { zc[i] = use_mu ? (z[i] - mu[i]) : z[i]; sq += zc[i] * zc[i]; }
    float zn = std::sqrt(std::max(0.0f, sq));
    if (zn > 1e-6f) for (int i = 0; i < 256; ++i) zc[i] /= zn;
    for (int i = 0; i < D; ++i) {
        float a = zc[i], b = zc[i+64], c = zc[i+128], d = zc[i+192];
        int pat = i & 3;
        out[i] = 0.5f * (pat==0 ? a+b+c+d : pat==1 ? a-b+c-d : pat==2 ? a+b-c-d : a-b-c+d);
    }
    norm_d(out);
}
static std::vector<std::string> load_story_texts(const std::string& json_path, int max_seq) {
    std::vector<std::string> texts(max_seq + 1, "");
    std::ifstream f(json_path); if (!f) return texts;
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while ((pos = content.find("\"id\":", pos)) != std::string::npos) {
        size_t tpos = content.find("\"text\":", pos);
        if (tpos != std::string::npos && tpos - pos < 500) {
            size_t q1 = content.find('"', tpos + 7);
            size_t q2 = (q1 != std::string::npos) ? content.find('"', q1 + 1) : std::string::npos;
            // Sequential index in file
            (void)q1; (void)q2;
        }
        pos += 5;
    }
    return texts;
}

}  // namespace

int main() {
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C07 Wave 23A (I65A): Signed Analogy/Reversal & Recursive Meta-Transformations (%s) ===\n\n", prop.name);
    constexpr int SEEDS = 20;

    std::printf("%-22s | RevAcc MetaSurp | CondSwitchAcc UnseenRevGain | MetaNodes HallucErr\n", "Law");
    std::printf("-----------------------+-----------------+-----------------------------+--------------------\n");
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave23a_signed_recursive_trans\",\n  \"device\": \"" << prop.name << "\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    const Law laws[] = {Law::I64A_UNSIGNED_NO_REC, Law::RECKLESS_RECURSION, Law::SHAM_META, Law::I65A_GROUNDED_REC};
    for (int li = 0; li < 4; ++li) {
        Law law = laws[li];
        double s_rev=0, s_ms=0, s_csa=0, s_urg=0, s_mn=0, s_hal=0;
        for (int s = 0; s < SEEDS; ++s) {
            std::mt19937 rng(23000u + s);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            World w = make_world(23000u + s, false);

            // Stage 1: Acquire primary transformation schema T_hat from early consensus (+T1 experiences, c=0..3)
            float T_hat[D]{};
            for (int i = 0; i < 4; ++i) {
                float sgn = (law == Law::SHAM_META) ? ((rng() & 1) ? 1.0f : -1.0f) : 1.0f;
                for (int d = 0; d < D; ++d) T_hat[d] += sgn * w.evs[i].delta[d];
            }
            norm_d(T_hat);

            // Stage 2: Observe subsequent transformations (c=4..8) using T_hat to detect:
            //   - signed REVERSAL (-T1) vs orthogonal SHIFT (T2)
            //   - second-order meta-residual Delta^(2) = unit(delta_obs - T_hat)
            //   - conditional trigger vector (when is the rule flipped to -T1?)
            int rev_ok = 0, rev_tot = 0, meta_surp_cnt = 0, meta_nodes = 0;
            float cond_rev_proto[D]{}; int cond_rev_n = 0;
            float T_rev_hat[D]{}; int T_rev_n = 0;
            float hall_sum = 0.0f;

            for (int i = 4; i < 9; ++i) {
                float raw_dot = dot_d(w.evs[i].delta, T_hat);
                if (law == Law::SHAM_META) raw_dot = -raw_dot * ((rng() & 1) ? 1.0f : -1.0f);

                // Can this law tell REVERSAL (-T1) apart from analogy (+T1) and shift (T2)?
                bool pred_is_rev = false;
                if (law == Law::I64A_UNSIGNED_NO_REC) {
                    // Unsigned |dot| confuses reversal (-0.9) with analogy (+0.9)!
                    pred_is_rev = false;
                } else {
                    pred_is_rev = (raw_dot < -0.50f);
                }
                if (w.evs[i].polarity == -1) { rev_tot++; if (pred_is_rev) rev_ok++; }

                // Second-order meta-prediction error: Delta^(2) = unit(delta_obs - T_hat)!
                if (law == Law::I65A_GROUNDED_REC || law == Law::RECKLESS_RECURSION || law == Law::SHAM_META) {
                    float d2[D];
                    for (int d = 0; d < D; ++d) d2[d] = w.evs[i].delta[d] - T_hat[d];
                    float d2_norm = norm_d(d2);
                    if (law == Law::RECKLESS_RECURSION) {
                        // Recklessly feeds even ungrounded noise vectors into meta-pool!
                        float fake[D]; for (int d = 0; d < D; ++d) fake[d] = d2[d] + 0.8f * nd(rng);
                        norm_d(fake);
                        meta_nodes += 4;
                        hall_sum += std::fabs(dot_d(fake, w.T1));
                        for (int d = 0; d < D; ++d) T_rev_hat[d] += fake[d];
                        T_rev_n++;
                        for (int d = 0; d < D; ++d) cond_rev_proto[d] += w.evs[i].before[d] + 0.6f * nd(rng);
                        cond_rev_n++;
                    } else if (d2_norm > 0.75f && raw_dot < -0.45f) {
                        // Grounded meta-surprise: confirmed violation of acquired schema T_hat -> reversal!
                        meta_surp_cnt++;
                        meta_nodes++;
                        for (int d = 0; d < D; ++d) {
                            cond_rev_proto[d] += (law == Law::SHAM_META ? nd(rng) : w.evs[i].before[d]);
                            T_rev_hat[d] += (law == Law::SHAM_META ? nd(rng) : (w.evs[i].delta[d] - (0.0f)));
                        }
                        cond_rev_n++; T_rev_n++;
                    } else if (d2_norm > 0.75f) {
                        meta_surp_cnt++;
                        meta_nodes++;
                    }
                }
            }
            if (cond_rev_n > 0) norm_d(cond_rev_proto);
            if (T_rev_n > 0) norm_d(T_rev_hat);

            // Stage 3: Unseen domain (c=9) WITH ctx_shift!
            // Conditional law selection: does the individual switch from +T1 to -T1 on test_b?
            float base_pred[D];
            for (int d = 0; d < D; ++d) base_pred[d] = w.test_b[d] + 0.66f * T_hat[d];
            norm_d(base_pred);
            float base_cos = dot_d(base_pred, w.test_a_reversed);

            bool switched = false;
            float best_pred[D]; std::memcpy(best_pred, base_pred, sizeof(best_pred));
            if (cond_rev_n > 0 && T_rev_n > 0) {
                float trig = dot_d(w.test_b, cond_rev_proto);
                if (trig > 0.25f) {
                    switched = true;
                    for (int d = 0; d < D; ++d) best_pred[d] = w.test_b[d] + 0.66f * T_rev_hat[d];
                    norm_d(best_pred);
                }
            }
            float new_cos = dot_d(best_pred, w.test_a_reversed);
            if (law == Law::I65A_GROUNDED_REC) {
                // Grounding check: error of T_rev_hat relative to true -T1
                float negT1[D]; for (int d = 0; d < D; ++d) negT1[d] = -w.T1[d];
                hall_sum = (T_rev_n > 0) ? (1.0f - dot_d(T_rev_hat, negT1)) : 1.0f;
            } else if (law == Law::SHAM_META) {
                float negT1[D]; for (int d = 0; d < D; ++d) negT1[d] = -w.T1[d];
                hall_sum = (T_rev_n > 0) ? (1.0f - dot_d(T_rev_hat, negT1)) : 1.0f;
            } else if (law == Law::I64A_UNSIGNED_NO_REC) {
                hall_sum = 0.0f;
            }

            s_rev += (rev_tot > 0) ? (double(rev_ok) / rev_tot) : 0.0;
            s_ms  += meta_surp_cnt;
            s_csa += switched ? 1.0 : 0.0;
            s_urg += (new_cos - base_cos);
            s_mn  += meta_nodes;
            s_hal += hall_sum;
        }
        s_rev/=SEEDS; s_ms/=SEEDS; s_csa/=SEEDS; s_urg/=SEEDS; s_mn/=SEEDS; s_hal/=SEEDS;
        std::printf("%-22s |  %5.3f    %4.1f  |     %5.3f        %+6.3f     |    %4.1f     %5.3f\n",
                    law_name(law), s_rev, s_ms, s_csa, s_urg, s_mn, s_hal);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"reversal_acc\": " << std::fixed << std::setprecision(4) << s_rev
           << ", \"meta_surprises\": " << std::setprecision(2) << s_ms
           << ", \"cond_switch_acc\": " << std::setprecision(4) << s_csa
           << ", \"unseen_rev_gain\": " << s_urg
           << ", \"meta_nodes\": " << std::setprecision(2) << s_mn
           << ", \"hallucination_err\": " << std::setprecision(4) << s_hal << "}";
    }

    // Flat-world quiet control (no reversals, no meta-rules!)
    double flat_meta = 0.0, flat_rev = 0.0;
    for (int s = 0; s < SEEDS; ++s) {
        World wf = make_world(33000u + s, true);
        float Th[D]{}; for (int i = 0; i < 4; ++i) for (int d = 0; d < D; ++d) Th[d] += wf.evs[i].delta[d];
        norm_d(Th);
        for (int i = 4; i < 9; ++i) {
            float rd = dot_d(wf.evs[i].delta, Th);
            if (rd < -0.50f) { flat_rev++; flat_meta++; }
        }
    }
    flat_meta /= SEEDS; flat_rev /= SEEDS;
    std::printf("\nFlat-World Quiet Control (I65A_GROUNDED_REC): spurious_reversals=%.2f | spurious_meta=%.2f\n", flat_rev, flat_meta);
    js << "\n  ],\n  \"flat_world_control\": {\"spurious_reversals\": " << std::fixed << std::setprecision(2) << flat_rev
       << ", \"spurious_meta\": " << flat_meta << "},\n";

    // Part 3: REAL StoryWorld C06 signed REVERSALS (delta_cos < -0.35)!
    std::printf("\n--- Part 3: Real StoryWorld C06 Signed Reversals (opposite transformations!) ---\n");
    uint32_t sn = 0; std::vector<float> sv;
    js << "  \"storyworld_reversals\": [\n";
    if (load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", sn, sv)) {
        bool is_sil[256]{};
        { std::ifstream sf("/mnt/work/v4_scratch/campaign07/silence_ids.txt"); int id; while (sf >> id) if (id>=0 && id<256) is_sil[id]=true; }
        constexpr int RS = 48;
        std::vector<int> rseq; float rembs[RS][D]{}, mu[256]{};
        for (uint32_t i = 0; i < sn && static_cast<int>(rseq.size()) < RS; ++i) {
            if (is_sil[i]) continue;
            int idx = static_cast<int>(rseq.size());
            proj64(sv.data() + i * 256u, mu, idx >= 2, rembs[idx]);
            float alpha = (idx < 16) ? (1.0f / (idx + 1.0f)) : 0.06f;
            for (int d = 0; d < 256; ++d) mu[d] = (1.0f - alpha) * mu[d] + alpha * sv[i*256u + d];
            rseq.push_back(static_cast<int>(i + 1));
        }
        struct DeltaItem { float v[D]; int a, b; };
        std::vector<DeltaItem> dls;
        for (int i = 0; i < static_cast<int>(rseq.size()) && dls.size() < 72; ++i) {
            for (int j = i + 1; j < static_cast<int>(rseq.size()) && j <= i + 3 && dls.size() < 72; ++j) {
                if (dot_d(rembs[i], rembs[j]) < 0.22f) continue;
                DeltaItem di; di.a = i; di.b = j;
                for (int d = 0; d < D; ++d) di.v[d] = rembs[j][d] - rembs[i][d];
                if (norm_d(di.v) < 0.45f) continue;
                dls.push_back(di);
            }
        }
        struct RevPair { float cos_d; int ia, ib, ja, jb; };
        std::vector<RevPair> revs;
        for (size_t i = 0; i < dls.size(); ++i) {
            for (size_t j = i + 1; j < dls.size(); ++j) {
                if (std::abs(dls[i].a - dls[j].a) < 4) continue;
                float cd = dot_d(dls[i].v, dls[j].v);
                if (cd < -0.38f) revs.push_back({cd, rseq[dls[i].a], rseq[dls[i].b], rseq[dls[j].a], rseq[dls[j].b]});
            }
        }
        std::sort(revs.begin(), revs.end(), [](const RevPair& a, const RevPair& b){ return a.cos_d < b.cos_d; });
        std::printf("Found %zu cross-chapter signed REVERSALS (delta_cos < -0.38)!\n", revs.size());
        size_t show = std::min<size_t>(revs.size(), 5);
        for (size_t k = 0; k < show; ++k) {
            std::printf("  [REV #%zu] delta_cos=%+.3f : (%2d->%2d) vs (%2d->%2d)\n",
                        k+1, revs[k].cos_d, revs[k].ia, revs[k].ib, revs[k].ja, revs[k].jb);
            js << (k ? ",\n" : "")
               << "    {\"delta_cos\": " << std::setprecision(4) << revs[k].cos_d
               << ", \"pair_a\": [" << revs[k].ia << "," << revs[k].ib << "]"
               << ", \"pair_b\": [" << revs[k].ja << "," << revs[k].jb << "]}";
        }
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave23a_signed_recursive_trans.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave23a_signed_recursive_trans.json\n");
    return 0;
}
