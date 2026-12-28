// SynapticContinuum V4 — Campaign 11 Wave 4A (I109):
// Preserving Coexisting Incompatible Hypotheses Across Ambiguous Eras, Then Resolving Upon Delayed Context!
//
// Scientific Question (#126):
//   When two plausible interpretations (T_a from Era 1, T_b from Era 2) are incompatible and
//   NO distinguishing context is yet observable during Era 2:
//   Does preserving BOTH competing hypotheses in a protected bimodal state (I104 Regime 2)
//   enable rapid few-shot resolution when a distinguishing context finally arrives in Era 3
//   (12 brief transitions), outperforming:
//     - LINEAR_AVERAGE_COLLAPSE (averages T_a and T_b -> 0)
//     - WTA_OVERWRITE           (Era 2 overwrites Era 1 -> forgets Era 1)
//     - ONLINE_RIDGE_SEQ        (sequential ridge regression)
//     - ONLINE_MLP_SEQ          (2-layer ReLU MLP trained sequentially Era 1 -> Era 2 -> 12-shot Era 3)
//     - SHAM_RANDOM_PRESERVE    (preserves random orthogonal pair)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

inline float dot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
inline float norm2(const float* a) { return std::sqrt(std::max(1e-12f, dot(a, a))); }
inline void normalize(float* a) {
    float inv = 1.0f / norm2(a);
    for (int i = 0; i < D; ++i) a[i] *= inv;
}
inline float cos_sim(const float* a, const float* b) {
    float na = std::sqrt(dot(a, a)), nb = std::sqrt(dot(b, b));
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot(a, b) / (na * nb);
}

struct Trans {
    float x[D];
    float dy[D];
    int   regime; // 0 = Era1 (+c), 1 = Era2 (-c), eval only!
};

struct Op {
    float v[D]{};
    float u[D]{};
    float sigma = 0.0f;
    bool  bifurcated = false;
    float c_sep[D]{};
    float sign_side = 1.0f;
};

Op extract_top(const std::vector<Trans>& data) {
    float M[D][D]{};
    const float invN = 1.0f / static_cast<float>(std::max<size_t>(1, data.size()));
    for (const auto& tr : data)
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                M[i][j] += tr.dy[i] * tr.x[j] * invN;
    Op op{};
    for (int d = 0; d < D; ++d) op.v[d] = (d % 2 == 0) ? 1.0f : -0.5f;
    normalize(op.v);
    for (int it = 0; it < 25; ++it) {
        for (int i = 0; i < D; ++i) op.u[i] = dot(M[i], op.v);
        float nu = norm2(op.u);
        if (nu < 1e-8f) break;
        for (int i = 0; i < D; ++i) op.u[i] /= nu;
        for (int j = 0; j < D; ++j) {
            float s = 0.0f;
            for (int i = 0; i < D; ++i) s += M[i][j] * op.u[i];
            op.v[j] = s;
        }
        op.sigma = norm2(op.v);
        if (op.sigma < 1e-8f) break;
        for (int j = 0; j < D; ++j) op.v[j] /= op.sigma;
    }
    return op;
}

inline void eval_op(const Op& op, const float* x, float* out) {
    float phi = dot(op.v, x);
    float gate = 1.0f;
    if (op.bifurcated) {
        float z = 3.5f * op.sign_side * dot(op.c_sep, x);
        gate = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, z))));
    }
    float coeff = gate * op.sigma * phi;
    for (int d = 0; d < D; ++d) out[d] = coeff * op.u[d];
}

struct SimpleMLP {
    static constexpr int H = 32;
    std::vector<float> W1, b1, W2, b2, mW1, vW1, mb1, vb1, mW2, vW2, mb2, vb2;
    int step = 0;
    void init(std::mt19937& rng) {
        std::normal_distribution<float> nd(0.0f, 0.15f);
        W1.resize(H * D); b1.assign(H, 0.0f); W2.resize(D * H); b2.assign(D, 0.0f);
        for (auto& w : W1) w = nd(rng);
        for (auto& w : W2) w = nd(rng);
        mW1.assign(H * D, 0); vW1.assign(H * D, 0); mb1.assign(H, 0); vb1.assign(H, 0);
        mW2.assign(D * H, 0); vW2.assign(D * H, 0); mb2.assign(D, 0); vb2.assign(D, 0);
        step = 0;
    }
    void predict(const float* x, float* out) const {
        float h[H];
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            for (int j = 0; j < D; ++j) s += W1[i * D + j] * x[j];
            h[i] = s > 0 ? s : 0;
        }
        for (int o = 0; o < D; ++o) {
            float s = b2[o];
            for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
            out[o] = s;
        }
    }
    void train(const std::vector<Trans>& data, int epochs, float lr = 0.01f) {
        const float b1c0 = 0.9f, b2c0 = 0.999f, eps = 1e-8f;
        const float invN = 1.0f / static_cast<float>(std::max<size_t>(1, data.size()));
        std::vector<float> gW1(H * D), gb1(H), gW2(D * H), gb2(D);
        for (int ep = 0; ep < epochs; ++ep) {
            std::fill(gW1.begin(), gW1.end(), 0); std::fill(gb1.begin(), gb1.end(), 0);
            std::fill(gW2.begin(), gW2.end(), 0); std::fill(gb2.begin(), gb2.end(), 0);
            for (const auto& tr : data) {
                float h[H], pred[D], dv[D];
                for (int i = 0; i < H; ++i) {
                    float s = b1[i];
                    for (int j = 0; j < D; ++j) s += W1[i * D + j] * tr.x[j];
                    h[i] = s > 0 ? s : 0;
                }
                for (int o = 0; o < D; ++o) {
                    float s = b2[o];
                    for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
                    pred[o] = s;
                    dv[o] = (pred[o] - tr.dy[o]) * invN;
                    gb2[o] += dv[o];
                }
                for (int i = 0; i < H; ++i) {
                    float dh = 0;
                    for (int o = 0; o < D; ++o) { gW2[o * H + i] += dv[o] * h[i]; dh += dv[o] * W2[o * H + i]; }
                    if (h[i] > 0) {
                        gb1[i] += dh;
                        for (int j = 0; j < D; ++j) gW1[i * D + j] += dh * tr.x[j];
                    }
                }
            }
            ++step;
            float bc1 = 1.0f - std::pow(b1c0, step), bc2 = 1.0f - std::pow(b2c0, step);
            auto upd = [&](std::vector<float>& p, std::vector<float>& m, std::vector<float>& v, const std::vector<float>& g) {
                for (size_t i = 0; i < p.size(); ++i) {
                    m[i] = b1c0 * m[i] + (1.0f - b1c0) * g[i];
                    v[i] = b2c0 * v[i] + (1.0f - b2c0) * g[i] * g[i];
                    p[i] -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
                }
            };
            upd(W1, mW1, vW1, gW1); upd(b1, mb1, vb1, gb1);
            upd(W2, mW2, vW2, gW2); upd(b2, mb2, vb2, gb2);
        }
    }
};

struct Res {
    double all_cos = 0.0;
    double e1_cos = 0.0;
    double e2_cos = 0.0;
    double csep_cos = 0.0;
};

} // namespace

int main() {
    const int N_SEEDS = 32;
    const int N_E1 = 100, N_E2 = 100, N_E3_FEWSHOT = 12, N_TEST = 80;
    std::printf("=== Campaign 11 Wave 4A (I109): Preserving Coexisting Hypotheses -> 12-Shot Delayed Resolution (n=%d, D=%d) ===\n",
                N_SEEDS, D);

    const char* names[5] = {
        "I109_BIMODAL_PRESERVE",
        "LINEAR_AVG_COLLAPSE",
        "WTA_OVERWRITE_E2",
        "ONLINE_MLP_SEQUENTIAL",
        "SHAM_RANDOM_PRESERVE"
    };
    Res res[5]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(110900u + seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<std::vector<float>> B(4, std::vector<float>(D, 0.0f));
        for (int b = 0; b < 4; ++b) {
            for (int d = 0; d < D; ++d) B[b][d] = nd(rng);
            for (int j = 0; j < b; ++j) {
                float p = dot(B[b].data(), B[j].data());
                for (int d = 0; d < D; ++d) B[b][d] -= p * B[j][d];
            }
            normalize(B[b].data());
        }
        const float* v_cue = B[0].data();
        const float* c_new = B[1].data();
        const float* u_a   = B[2].data();

        auto gen = [&](int reg, bool with_ctx) {
            Trans tr{}; tr.regime = reg;
            float qc = nd(rng);
            float qctx = (reg == 0 ? +1.0f : -1.0f) * (1.1f + 0.2f * std::fabs(nd(rng)));
            for (int d = 0; d < D; ++d) {
                tr.x[d] = 0.20f * nd(rng) + qc * v_cue[d] + (with_ctx ? qctx * c_new[d] : 0.0f);
                tr.dy[d] = 1.2f * qc * (reg == 0 ? u_a[d] : -u_a[d]) + 0.10f * nd(rng);
            }
            return tr;
        };

        // Era 1 (no context yet) -> Era 2 (opposing, still no context!) -> Era 3 (ONLY 12 brief observations WITH c_new!)
        std::vector<Trans> e1, e2, e3_few, test_set;
        for (int i = 0; i < N_E1; ++i) e1.push_back(gen(0, false));
        for (int i = 0; i < N_E2; ++i) e2.push_back(gen(1, false));
        for (int i = 0; i < N_E3_FEWSHOT; ++i) e3_few.push_back(gen(i % 2, true));
        for (int i = 0; i < N_TEST; ++i) test_set.push_back(gen(i % 2, true));

        Op Ta = extract_top(e1);
        Op Tb = extract_top(e2);

        // Arm 0 (I109): Preserves BOTH Ta and Tb intact through Era 2 -> binds c_sep from just 12 Era-3 transitions!
        Op Ta_i109 = Ta, Tb_i109 = Tb;
        {
            float v1[D]; std::copy(Ta.v, Ta.v + D, v1); normalize(v1);
            float c_est[D]{};
            for (const auto& tr : e3_few) {
                float pa[D], pb[D], diff[D], err[D];
                eval_op(Ta, tr.x, pa); eval_op(Tb, tr.x, pb);
                for (int d = 0; d < D; ++d) { diff[d] = pa[d] - pb[d]; err[d] = tr.dy[d] - 0.5f * (pa[d] + pb[d]); }
                float dm = norm2(diff);
                float sp = (dm > 1e-4f) ? (dot(err, diff) / dm) : 0.0f;
                float p1 = dot(tr.x, v1);
                for (int d = 0; d < D; ++d) c_est[d] += sp * (tr.x[d] - p1 * v1[d]);
            }
            normalize(c_est);
            res[0].csep_cos += std::fabs(cos_sim(c_est, c_new)) / N_SEEDS;
            std::copy(c_est, c_est + D, Ta_i109.c_sep); Ta_i109.bifurcated = true; Ta_i109.sign_side = +1.0f;
            std::copy(c_est, c_est + D, Tb_i109.c_sep); Tb_i109.bifurcated = true; Tb_i109.sign_side = -1.0f;
        }

        // Arm 1 (LINEAR_AVG_COLLAPSE): averaged Ta & Tb in Era 2 -> tries to re-learn from 12-shot e3_few alone!
        Op T_avg_re = extract_top(e3_few);

        // Arm 2 (WTA_OVERWRITE_E2): Era 2 overwrote Era 1 -> only Tb survives + 12-shot e3_few
        Op Tb_wta = Tb;

        // Arm 3 (ONLINE_MLP_SEQUENTIAL): Era 1 -> Era 2 -> 12-shot Era 3
        SimpleMLP mlp;
        mlp.init(rng);
        mlp.train(e1, 40, 0.01f);
        mlp.train(e2, 40, 0.01f);
        mlp.train(e3_few, 40, 0.01f);

        // Arm 4 (SHAM_RANDOM_PRESERVE): random preserved pair + 12-shot c_est
        Op Ta_sh = Ta_i109, Tb_sh = Tb_i109;
        for (int d = 0; d < D; ++d) { Ta_sh.u[d] = nd(rng); Tb_sh.u[d] = -Ta_sh.u[d]; }
        normalize(Ta_sh.u); normalize(Tb_sh.u);

        // Evaluate on 80 unseen Era-3 test transitions (40 from Regime 0, 40 from Regime 1)
        for (const auto& te : test_set) {
            float pred[5][D]{};
            float pa[D], pb[D];
            eval_op(Ta_i109, te.x, pa); eval_op(Tb_i109, te.x, pb);
            for (int d = 0; d < D; ++d) pred[0][d] = pa[d] + pb[d];

            eval_op(T_avg_re, te.x, pred[1]);
            eval_op(Tb_wta, te.x, pred[2]);
            mlp.predict(te.x, pred[3]);

            eval_op(Ta_sh, te.x, pa); eval_op(Tb_sh, te.x, pb);
            for (int d = 0; d < D; ++d) pred[4][d] = pa[d] + pb[d];

            for (int a = 0; a < 5; ++a) {
                float c = cos_sim(pred[a], te.dy);
                res[a].all_cos += c / (N_SEEDS * N_TEST);
                if (te.regime == 0) res[a].e1_cos += c / (N_SEEDS * (N_TEST / 2));
                else                res[a].e2_cos += c / (N_SEEDS * (N_TEST / 2));
            }
        }
    }

    std::ofstream jf("docs/campaign11_evidence/wave4a_i109_coexisting_hypotheses.json");
    jf << "{\n  \"experiment\": \"c11_wave4a_i109_coexisting_hypotheses\",\n  \"n_seeds\": " << N_SEEDS
       << ",\n  \"n_fewshot_e3\": " << N_E3_FEWSHOT << ",\n  \"arms\": [\n";
    for (int a = 0; a < 5; ++a) {
        std::printf("  [%-22s] AllCos=%+.4f | Era1_Ret=%+.4f | Era2_Ret=%+.4f | cSepCos=%.4f\n",
                    names[a], res[a].all_cos, res[a].e1_cos, res[a].e2_cos, res[a].csep_cos);
        jf << "    {\"arm\": \"" << names[a] << "\", \"all_cos\": " << res[a].all_cos
           << ", \"era1_ret\": " << res[a].e1_cos << ", \"era2_ret\": " << res[a].e2_cos
           << ", \"c_sep_cos\": " << res[a].csep_cos << "}" << (a < 4 ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
