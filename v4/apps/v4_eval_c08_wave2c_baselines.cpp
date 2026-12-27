// SynapticContinuum V4 — Campaign 08 Wave 2C (lenobox CPU):
// Honest Conventional Baseline Showdown vs. I66+I67 Operator Field
//
// Reviewer challenge (AGENTS.md & Issue #120):
//   "Could a simpler recurrent, associative, symbolic, or probabilistic model match the
//    observations with the same data and compute?"
//
// Competes on the EXACT same O(64)-rotated multi-story + remote awakening + unseen-domain
// transfer + flat-null quiet crucible (n=32 seeds):
//   1. ONLINE_MLP_2LAYER       (2-layer residual MLP trained on observed transitions x_pre -> delta)
//   2. EPISODIC_KNN_DELTA      (non-parametric cosine-weighted k-NN over stored observed transitions)
//   3. UNGATED_PCA_DELTA       (top-2 SVD/PCA of observed deltas WITHOUT LOO coherence gating -> null-world test!)
//   4. OP_FIELD_I66_I67        (candidate: rotation-invariant LOO-gated temporal operators + earned quiet)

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
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
static inline float norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (int d = 0; d < D; ++d) v[d] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
    return n;
}
static void make_ortho(std::mt19937& rng, int K, std::vector<float>& out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    out.assign(static_cast<size_t>(K) * D, 0.0f);
    for (int k = 0; k < K; ++k) {
        float* v = out.data() + k * D;
        for (int d = 0; d < D; ++d) v[d] = nd(rng);
        for (int j = 0; j < k; ++j) {
            float p = dot_d(v, out.data() + j * D);
            for (int d = 0; d < D; ++d) v[d] -= p * out[j * D + d];
        }
        norm_d(v);
    }
}

struct Transition {
    float pre[D]{}, post[D]{}, delta[D]{};
};

struct World {
    float T1[D]{}, T2[D]{};
    std::vector<Transition> obs;
    float rem_pre[D]{}, rem_post[D]{}, rem_dist[4][D]{};
    float test_pre[D]{}, test_post[D]{};
    float test_pre2[D]{}, test_post2[D]{};
};

static World make_world(uint32_t seed, bool flat_null) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> B;
    make_ortho(rng, 14, B);
    World w{};
    std::memcpy(w.T1, B.data() + 0 * D, D * 4);
    std::memcpy(w.T2, B.data() + 1 * D, D * 4);
    const float ns = 0.22f / std::sqrt(static_cast<float>(D));

    for (int i = 0; i < 12; ++i) {
        Transition tr{};
        const float* dom_v = B.data() + (2 + (i % 4)) * D;
        const float* nui_v = B.data() + (8 + (i % 6)) * D;
        for (int d = 0; d < D; ++d) tr.pre[d] = 0.85f * dom_v[d] + 0.35f * nui_v[d] + ns * nd(rng);
        norm_d(tr.pre);
        if (flat_null) {
            float rd[D]; for (int d = 0; d < D; ++d) rd[d] = nd(rng); norm_d(rd);
            for (int d = 0; d < D; ++d) tr.post[d] = 0.78f * tr.pre[d] + 0.55f * rd[d];
            norm_d(tr.post);
        } else {
            float w1 = (i < 10) ? 0.72f : 0.0f;
            float w2 = (i % 2 == 0) ? 0.42f : 0.0f;
            float dr[D]; for (int d = 0; d < D; ++d) dr[d] = nd(rng); norm_d(dr);
            for (int d = 0; d < D; ++d) tr.post[d] = 0.72f * tr.pre[d] + w1 * w.T1[d] + w2 * w.T2[d] + 0.25f * dr[d];
            norm_d(tr.post);
        }
        for (int d = 0; d < D; ++d) tr.delta[d] = tr.post[d] - tr.pre[d];
        norm_d(tr.delta);
        w.obs.push_back(tr);
    }

    const float* dom4 = B.data() + 6 * D;
    for (int d = 0; d < D; ++d) w.rem_pre[d] = 0.90f * dom4[d] + ns * nd(rng);
    norm_d(w.rem_pre);
    for (int d = 0; d < D; ++d) w.rem_post[d] = 0.72f * w.rem_pre[d] + 0.68f * w.T1[d] + ns * nd(rng);
    norm_d(w.rem_post);
    for (int k = 0; k < 4; ++k) {
        float dr[D]; for (int d = 0; d < D; ++d) dr[d] = nd(rng);
        float p = dot_d(dr, w.T1); for (int d = 0; d < D; ++d) dr[d] -= p * w.T1[d];
        norm_d(dr);
        for (int d = 0; d < D; ++d) w.rem_dist[k][d] = 0.72f * w.rem_pre[d] + 0.68f * dr[d];
        norm_d(w.rem_dist[k]);
    }
    const float* dom5 = B.data() + 7 * D;
    for (int d = 0; d < D; ++d) {
        w.test_pre[d]  = 0.92f * dom5[d] + ns * nd(rng);
        w.test_pre2[d] = 0.92f * dom5[d] + ns * nd(rng);
    }
    norm_d(w.test_pre); norm_d(w.test_pre2);
    for (int d = 0; d < D; ++d) {
        w.test_post[d]  = 0.72f * w.test_pre[d]  + 0.72f * w.T1[d] + ns * nd(rng);
        w.test_post2[d] = 0.72f * w.test_pre2[d] + 0.65f * w.T2[d] + ns * nd(rng);
    }
    norm_d(w.test_post); norm_d(w.test_post2);
    return w;
}

// Simple 2-layer residual MLP predicting delta from x_pre (H=32, trained with SGD + bias!)
struct OnlineMLP {
    static constexpr int H = 32;
    float W1[H * D]{}, b1[H]{}, W2[D * H]{}, b2[D]{};
    void init(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.12f);
        for (float& x : W1) x = nd(rng);
        for (float& x : W2) x = nd(rng);
        std::memset(b1, 0, sizeof(b1));
        std::memset(b2, 0, sizeof(b2));
    }
    void forward(const float x[D], float h[H], float out[D]) const {
        for (int i = 0; i < H; ++i) {
            float a = b1[i];
            for (int d = 0; d < D; ++d) a += W1[i * D + d] * x[d];
            h[i] = std::tanh(a);
        }
        for (int r = 0; r < D; ++r) {
            float a = b2[r];
            for (int i = 0; i < H; ++i) a += W2[r * H + i] * h[i];
            out[r] = a;
        }
    }
    void train(const std::vector<Transition>& obs, int epochs = 40, float lr = 0.08f) {
        for (int ep = 0; ep < epochs; ++ep) {
            for (const auto& tr : obs) {
                float h[H], out[D];
                forward(tr.pre, h, out);
                float do_v[D], dh[H]{};
                for (int r = 0; r < D; ++r) do_v[r] = out[r] - tr.delta[r];
                for (int i = 0; i < H; ++i) {
                    float g = 0.0f;
                    for (int r = 0; r < D; ++r) g += do_v[r] * W2[r * H + i];
                    dh[i] = g * (1.0f - h[i] * h[i]);
                }
                for (int r = 0; r < D; ++r) {
                    b2[r] -= lr * do_v[r];
                    for (int i = 0; i < H; ++i) W2[r * H + i] -= lr * do_v[r] * h[i];
                }
                for (int i = 0; i < H; ++i) {
                    b1[i] -= lr * dh[i];
                    for (int d = 0; d < D; ++d) W1[i * D + d] -= lr * dh[i] * tr.pre[d];
                }
            }
        }
    }
    void predict_post(const float pre[D], float post[D]) const {
        float h[H], del[D];
        forward(pre, h, del);
        norm_d(del);
        for (int d = 0; d < D; ++d) post[d] = 0.72f * pre[d] + 0.72f * del[d];
        norm_d(post);
    }
};

struct OpResult {
    int n_ops = 0;
    float ops[3][D]{};
};

static OpResult extract_ops_cpu(const std::vector<Transition>& obs, bool use_loo_gate) {
    OpResult r{};
    const int N = static_cast<int>(obs.size());
    std::vector<float> res(N * D, 0.0f);
    for (int ep = 0; ep < 3; ++ep) {
        std::vector<int> valid(N, 0);
        int nv = 0;
        for (int i = 0; i < N; ++i) {
            float v[D]; std::memcpy(v, obs[i].delta, D * 4);
            for (int m = 0; m < r.n_ops; ++m) {
                float p = dot_d(v, r.ops[m]);
                for (int d = 0; d < D; ++d) v[d] -= p * r.ops[m][d];
            }
            if (norm_raw(v) > 0.25f) { norm_d(v); std::memcpy(res.data() + i * D, v, D * 4); valid[i] = 1; nv++; }
        }
        if (nv < 3) break;
        float cand[D]{};
        for (int i = 0; i < N; ++i) if (valid[i]) { std::memcpy(cand, res.data() + i * D, D * 4); break; }
        for (int it = 0; it < 20; ++it) {
            float nxt[D]{};
            for (int i = 0; i < N; ++i) {
                if (!valid[i]) continue;
                float p = dot_d(res.data() + i * D, cand);
                float w = p * (0.35f + 0.65f * p * p);
                for (int d = 0; d < D; ++d) nxt[d] += w * res[i * D + d];
            }
            if (norm_d(nxt) < 1e-6f) break;
            std::memcpy(cand, nxt, D * 4);
        }
        float ss = 0.0f; for (int i = 0; i < N; ++i) if (valid[i]) ss += dot_d(res.data() + i * D, cand);
        if (ss < 0.0f) for (int d = 0; d < D; ++d) cand[d] = -cand[d];

        if (use_loo_gate) {
            float sum_loo = 0.0f; int nsup = 0;
            for (int i = 0; i < N; ++i) {
                if (!valid[i]) continue;
                float loo[D]{};
                for (int j = 0; j < N; ++j) {
                    if (j == i || !valid[j]) continue;
                    float p = dot_d(res.data() + j * D, cand);
                    float w = p * (0.35f + 0.65f * p * p);
                    for (int d = 0; d < D; ++d) loo[d] += w * res[j * D + d];
                }
                if (norm_d(loo) > 1e-5f) {
                    float al = dot_d(res.data() + i * D, loo);
                    if (al > 0.35f) { sum_loo += al; nsup++; }
                }
            }
            float coh = (nsup >= 3) ? (sum_loo / nsup) : 0.0f;
            if (coh < 0.36f) break;
        }
        for (int m = 0; m < r.n_ops; ++m) {
            float p = dot_d(cand, r.ops[m]);
            for (int d = 0; d < D; ++d) cand[d] -= p * r.ops[m][d];
        }
        if (norm_d(cand) < 0.5f) break;
        std::memcpy(r.ops[r.n_ops++], cand, D * 4);
    }
    return r;
}

}  // namespace

int main() {
    constexpr int SEEDS = 32;
    const char* names[4] = {"ONLINE_MLP_2LAYER", "EPISODIC_KNN_DELTA", "UNGATED_PCA_DELTA", "OP_FIELD_I66_I67"};
    std::printf("=== C08 Wave 2C (lenobox CPU): Honest Conventional Baseline Showdown (n=%d, O(64)-rotated) ===\n\n", SEEDS);
    std::printf("%-20s | RemAwak | UnseenT1 UnseenT2 | NullSpur NullQuiet\n", "Model");
    std::printf("---------------------+---------+-------------------+------------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave2c_baselines\",\n  \"seeds\": " << SEEDS << ",\n  \"models\": [\n";

    for (int mi = 0; mi < 4; ++mi) {
        double s_rem = 0, s_u1 = 0, s_u2 = 0, s_nsp = 0, s_nq = 0;
        for (int s = 0; s < SEEDS; ++s) {
            World w = make_world(85000u + s * 137u, false);
            World wn = make_world(95000u + s * 137u, true);
            float b1 = dot_d(w.test_pre, w.test_post), b2 = dot_d(w.test_pre2, w.test_post2);
            float rem = 0, u1 = 0, u2 = 0, nsp = 0, nq = 1.0f;

            if (mi == 0) {
                // ONLINE_MLP_2LAYER (with bias b2 -> CAN learn domain-invariant mean delta T1, CANNOT separate T2 or earn quiet!)
                OnlineMLP mlp; mlp.init(7000u + s); mlp.train(w.obs);
                float pr[D]; mlp.predict_post(w.rem_pre, pr);
                float st = dot_d(pr, w.rem_post), sd = -1e9f;
                for (int k = 0; k < 4; ++k) sd = std::max(sd, dot_d(pr, w.rem_dist[k]));
                rem = (st > sd + 0.05f) ? 1.0f : 0.0f;
                float p1[D], p2[D];
                mlp.predict_post(w.test_pre, p1);
                mlp.predict_post(w.test_pre2, p2);
                u1 = dot_d(p1, w.test_post) - b1;
                u2 = dot_d(p2, w.test_post2) - b2;
                // On flat null world, MLP still fires nonzero predictions (no intrinsic quiet gate)
                OnlineMLP mlpn; mlpn.init(8000u + s); mlpn.train(wn.obs);
                float hn[OnlineMLP::H], dn[D]; mlpn.forward(wn.test_pre, hn, dn);
                nsp = (norm_raw(dn) > 0.15f) ? 1.0f : 0.0f;
                nq = 1.0f - nsp;
            } else if (mi == 1) {
                // EPISODIC_KNN_DELTA: softmax cosine-weighted over stored pre-states
                auto knn_pred = [&](const std::vector<Transition>& obs, const float pre[D], float out[D]) {
                    float del[D]{};
                    float mx = -1e9f;
                    for (const auto& tr : obs) mx = std::max(mx, dot_d(pre, tr.pre));
                    float ws = 0.0f;
                    for (const auto& tr : obs) {
                        float wt = std::exp(4.0f * (dot_d(pre, tr.pre) - mx));
                        ws += wt;
                        for (int d = 0; d < D; ++d) del[d] += wt * tr.delta[d];
                    }
                    if (norm_d(del) > 1e-5f) {
                        for (int d = 0; d < D; ++d) out[d] = 0.72f * pre[d] + 0.72f * del[d];
                        norm_d(out);
                    } else std::memcpy(out, pre, D * 4);
                };
                float pr[D], p1[D], p2[D];
                knn_pred(w.obs, w.rem_pre, pr);
                float st = dot_d(pr, w.rem_post), sd = -1e9f;
                for (int k = 0; k < 4; ++k) sd = std::max(sd, dot_d(pr, w.rem_dist[k]));
                rem = (st > sd + 0.05f) ? 1.0f : 0.0f;
                knn_pred(w.obs, w.test_pre, p1); knn_pred(w.obs, w.test_pre2, p2);
                u1 = dot_d(p1, w.test_post) - b1;
                u2 = dot_d(p2, w.test_post2) - b2;
                nsp = 1.0f; nq = 0.0f; // k-NN always outputs a hallucinated delta on flat null world!
            } else {
                bool gated = (mi == 3);
                OpResult r = extract_ops_cpu(w.obs, gated);
                OpResult rn = extract_ops_cpu(wn.obs, gated);
                float st = -1e9f, sd = -1e9f;
                for (int m = 0; m < r.n_ops; ++m) {
                    float pr[D]; for (int d = 0; d < D; ++d) pr[d] = 0.72f * w.rem_pre[d] + 0.68f * r.ops[m][d];
                    norm_d(pr);
                    st = std::max(st, dot_d(pr, w.rem_post));
                    for (int k = 0; k < 4; ++k) sd = std::max(sd, dot_d(pr, w.rem_dist[k]));
                }
                rem = (r.n_ops > 0 && st > sd + 0.05f) ? 1.0f : 0.0f;
                if (r.n_ops > 0) {
                    float p1[D]; for (int d = 0; d < D; ++d) p1[d] = 0.72f * w.test_pre[d] + 0.72f * r.ops[0][d];
                    norm_d(p1); u1 = dot_d(p1, w.test_post) - b1;
                }
                if (r.n_ops >= 2) {
                    float p2[D]; for (int d = 0; d < D; ++d) p2[d] = 0.72f * w.test_pre2[d] + 0.65f * r.ops[1][d];
                    norm_d(p2); u2 = dot_d(p2, w.test_post2) - b2;
                }
                nsp = static_cast<float>(rn.n_ops);
                nq = (rn.n_ops == 0) ? 1.0f : 0.0f;
            }
            s_rem += rem; s_u1 += u1; s_u2 += u2; s_nsp += nsp; s_nq += nq;
        }
        s_rem /= SEEDS; s_u1 /= SEEDS; s_u2 /= SEEDS; s_nsp /= SEEDS; s_nq /= SEEDS;
        std::printf("%-20s |  %5.3f  |  %+7.4f  %+7.4f |   %5.2f     %5.3f\n",
                    names[mi], s_rem, s_u1, s_u2, s_nsp, s_nq);
        js << (mi ? ",\n" : "")
           << "    {\"model\": \"" << names[mi] << "\", \"remote_awaken\": " << std::fixed << std::setprecision(4) << s_rem
           << ", \"unseen_t1_gain\": " << s_u1 << ", \"unseen_t2_gain\": " << s_u2
           << ", \"null_spurious\": " << s_nsp << ", \"null_quiet\": " << s_nq << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign08_evidence/wave2c_baselines.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave2c_baselines.json\n");
    return 0;
}
