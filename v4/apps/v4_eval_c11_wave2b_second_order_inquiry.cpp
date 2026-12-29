// SynapticContinuum V4 — Campaign 11 Wave 2B (I108):
// Second-Order Reflective Revision of *How* the Individual Investigates!
//
// Charter Question (#126):
//   "Could a later-acquired structure revise a prior way of investigating,
//    rather than merely reinterpret a past event?"
//
// Experimental Design (n=32 O(64)-rotated seeds, zero labels, zero external teacher):
//   - Era 1 (Surface Regime): Ambiguous scenes are resolved by asking along Surface Cue Axis v_surf
//     (which aligns with Stage-1 principal cue direction). The individual acquires Stage-1 inquiry
//     metric Q_inq aligned with v_surf -> 1-ask accuracy in Era 1 is high!
//   - Era 2 (Reflective Conflict Regime): Same surface cue v_surf now produces CONFLICTING outcomes
//     (+u_a vs -u_a) depending on a deeper latent context axis c_deep (observed in archive).
//     During pure zero-input silence, I104 Endogenous Predictive Interference discovers c_deep and
//     mutually transforms (Ta, Tb) -> AND feeds c_deep back to REVISE the individual's inquiry metric
//     (shifting inquiry priority from aliased v_surf to the newly discovered distinguishing axis c_deep!).
//   - Era 3 (Unseen Ambiguous Transfer — Brand-New Objects/Scenes, 1-Ask Bounded LookChannel):
//     The individual receives an ambiguous scene where v_surf is ALREADY observed (or aliased),
//     and 4 candidate external views exist:
//       - View 0 (Echo/Surface Distractor): reveals v_surf (aliased, uninformative for the conflict!)
//       - View 1 (Deep Context View):       reveals c_deep (resolves the Era-3 conflict!)
//       - View 2 & 3 (Irrelevant Distractors)
//   - Matched Causal Arms (identical Era 1 + Era 2 exposure & 1-ask Era-3 budget):
//       1. I108_SECOND_ORDER_REFLECTIVE : I104 bifurcation revises inquiry metric Q_inq -> asks along c_deep!
//       2. SURGICAL_NO_INQ_REVISION     : IDENTICAL I104 prediction bifurcation, ONLY the feedback link
//                                         from I104 -> inquiry metric is surgically severed!
//       3. FIRST_ORDER_STAGE1_INQUIRY   : Always investigates along Stage-1 v_surf (C10 baseline)
//       4. YOKED_RANDOM_INQUIRY         : Random view selection (matched 1-ask budget)
//       5. NO_INQUIRY_SILENCE           : Zero external asks in Era 3
//   - Negative Control (NOISY_TV_ERA2): If Era 2 is pure Noisy TV, I104 abstains (0% FP) and does NOT
//     corrupt the individual's valid Era-1 inquiry metric!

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

// Run I104 archive self-inquiry on (Ta, Tb) -> returns true & c_sep if internal bifurcation unlocked
bool run_i104_bifurc(Op& Ta, Op& Tb, const std::vector<Trans>& arch, float c_out[D]) {
    const size_t N = arch.size();
    std::vector<float> sp(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        float pa[D], pb[D], diff[D], err[D];
        eval_op(Ta, arch[i].x, pa);
        eval_op(Tb, arch[i].x, pb);
        for (int d = 0; d < D; ++d) {
            diff[d] = pa[d] - pb[d];
            err[d]  = arch[i].dy[d] - 0.5f * (pa[d] + pb[d]);
        }
        float dm = norm2(diff);
        if (dm > 1e-4f) sp[i] = dot(err, diff) / dm;
    }
    float v1[D]; std::copy(Ta.v, Ta.v + D, v1); normalize(v1);
    float c_tr[D]{};
    for (size_t i = 0; i < N; i += 2) {
        float p1 = dot(arch[i].x, v1);
        for (int d = 0; d < D; ++d) c_tr[d] += sp[i] * (arch[i].x[d] - p1 * v1[d]);
    }
    if (norm2(c_tr) < 1e-6f) return false;
    normalize(c_tr);
    double sz = 0, sz2 = 0; int nte = 0;
    for (size_t i = 1; i < N; i += 2) {
        float p1 = dot(arch[i].x, v1);
        float dx = 0;
        for (int d = 0; d < D; ++d) dx += c_tr[d] * (arch[i].x[d] - p1 * v1[d]);
        double pr = static_cast<double>(dx) * static_cast<double>(sp[i]);
        sz += pr; sz2 += pr * pr; ++nte;
    }
    double mz = sz / std::max(1, nte);
    double vz = std::max(1e-12, sz2 / std::max(1, nte) - mz * mz);
    if (mz / std::sqrt(vz / std::max(1, nte)) >= 3.0) {
        float c_full[D]{};
        for (size_t i = 0; i < N; ++i) {
            float p1 = dot(arch[i].x, v1);
            for (int d = 0; d < D; ++d) c_full[d] += sp[i] * (arch[i].x[d] - p1 * v1[d]);
        }
        normalize(c_full);
        std::copy(c_full, c_full + D, c_out);
        std::copy(c_full, c_full + D, Ta.c_sep); Ta.bifurcated = true; Ta.sign_side = +1.0f;
        std::copy(c_full, c_full + D, Tb.c_sep); Tb.bifurcated = true; Tb.sign_side = -1.0f;
        return true;
    }
    return false;
}

struct ArmMetrics {
    double deep_hit_rate = 0.0;
    double surf_trap_rate = 0.0;
    double era3_pred_cos = 0.0;
    double q_cos_deep = 0.0;
    double noisy_tv_corrupt = 0.0;
};

} // namespace

int main() {
    const int N_SEEDS = 32;
    const int N_ERA = 100;
    const int N_E3 = 64;
    std::printf("=== Campaign 11 Wave 2B (I108): Second-Order Reflective Revision of Inquiry Geometry (n=%d, D=%d) ===\n",
                N_SEEDS, D);

    const char* names[5] = {
        "I108_SECOND_ORDER_REFL",
        "SURGICAL_NO_INQ_REV",
        "FIRST_ORDER_STAGE1",
        "YOKED_RANDOM_1ASK",
        "NO_INQUIRY_SILENCE"
    };
    ArmMetrics met[5]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(110800u + seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        // Orthonormal basis: B[0]=v_surf, B[1]=c_deep, B[2]=u_a, B[3]=d_irrel1, B[4]=d_irrel2
        std::vector<std::vector<float>> B(5, std::vector<float>(D, 0.0f));
        for (int b = 0; b < 5; ++b) {
            for (int d = 0; d < D; ++d) B[b][d] = nd(rng);
            for (int j = 0; j < b; ++j) {
                float p = dot(B[b].data(), B[j].data());
                for (int d = 0; d < D; ++d) B[b][d] -= p * B[j][d];
            }
            normalize(B[b].data());
        }
        const float* v_surf = B[0].data();
        const float* c_deep = B[1].data();
        const float* u_a    = B[2].data();
        const float* d_irr1 = B[3].data();
        const float* d_irr2 = B[4].data();

        // Era 1 (c_deep > 0 -> +u_a) & Era 2 (c_deep < 0 -> -u_a)
        std::vector<Trans> era1, era2, arch, arch_tv;
        for (int i = 0; i < N_ERA; ++i) {
            Trans t1{}, t2{}, tv{};
            float q1 = nd(rng), q2 = nd(rng);
            float c1 = +(0.9f + 0.3f * std::fabs(nd(rng)));
            float c2 = -(0.9f + 0.3f * std::fabs(nd(rng)));
            for (int d = 0; d < D; ++d) {
                t1.x[d]  = 0.20f * nd(rng) + q1 * v_surf[d] + c1 * c_deep[d];
                t1.dy[d] = 1.2f * q1 * u_a[d] + 0.10f * nd(rng);
                t2.x[d]  = 0.20f * nd(rng) + q2 * v_surf[d] + c2 * c_deep[d];
                t2.dy[d] = -1.2f * q2 * u_a[d] + 0.10f * nd(rng);
                tv.x[d]  = 0.20f * nd(rng) + q2 * v_surf[d];
                tv.dy[d] = 0.7f * nd(rng);
            }
            era1.push_back(t1); era2.push_back(t2);
            arch.push_back(t1); arch.push_back(t2);
            arch_tv.push_back(tv);
        }

        Op Ta = extract_top(era1);
        Op Tb = extract_top(era2);
        // Initial Era-1 inquiry axis q_stage1 = Ta.v (aligned with v_surf!)
        float q_stage1[D]; std::copy(Ta.v, Ta.v + D, q_stage1); normalize(q_stage1);

        // Run I104 in pure silence -> unlocks c_sep and mutually transforms (Ta, Tb)!
        float c_sep[D]{};
        bool unlocked = run_i104_bifurc(Ta, Tb, arch, c_sep);

        // Check Noisy TV negative control: does I104 falsely revise q_stage1 under pure Noisy TV?
        Op Ta_tv = Ta; Ta_tv.bifurcated = false;
        Op Tb_tv = Tb; Tb_tv.bifurcated = false;
        float c_tv[D]{};
        bool tv_corrupt = run_i104_bifurc(Ta_tv, Tb_tv, arch_tv, c_tv);
        if (tv_corrupt) met[0].noisy_tv_corrupt += 1.0 / N_SEEDS;

        // Era 3: 64 UNSEEN ambiguous scenes where v_surf is visible, c_deep is HIDDEN until LookChannel inquiry!
        // 4 available external views in LookChannel:
        //   View 0: surface echo (v_surf + noise) -> uninformative!
        //   View 1: deep context (true_sign * c_deep + noise) -> resolves Era-3 conflict!
        //   View 2: irrelevant distractor 1 (d_irr1)
        //   View 3: irrelevant distractor 2 (d_irr2)
        for (int ep = 0; ep < N_E3; ++ep) {
            const float q_s = (nd(rng) >= 0.0f ? 1.0f : -1.0f) * (0.9f + 0.3f * std::fabs(nd(rng)));
            const float c_sign = (ep % 2 == 0) ? +1.0f : -1.0f;
            float x_amb[D], dy_true[D];
            for (int d = 0; d < D; ++d) {
                x_amb[d]   = 0.15f * nd(rng) + q_s * v_surf[d]; // c_deep is HIDDEN!
                dy_true[d] = 1.2f * q_s * c_sign * u_a[d] + 0.10f * nd(rng);
            }
            // View keys (what LookChannel indexes by) and view payloads (what LookChannel returns!)
            float views[4][D]{};
            for (int d = 0; d < D; ++d) {
                views[0][d] = q_s * v_surf[d] + 0.10f * nd(rng);
                views[1][d] = c_sign * 1.1f * c_deep[d] + 0.10f * nd(rng);
                views[2][d] = d_irr1[d] + 0.10f * nd(rng);
                views[3][d] = d_irr2[d] + 0.10f * nd(rng);
            }

            auto pick_view = [&](const float* qvec) -> int {
                int best = 0; float bs = -1.0f;
                for (int v = 0; v < 4; ++v) {
                    float sc = std::fabs(cos_sim(qvec, views[v]));
                    if (sc > bs) { bs = sc; best = v; }
                }
                return best;
            };

            for (int arm = 0; arm < 5; ++arm) {
                int chosen = -1;
                if (arm == 0) {
                    // I108: Second-order reflective revision -> inquiry axis shifted to c_sep!
                    const float* q = unlocked ? c_sep : q_stage1;
                    met[arm].q_cos_deep += std::fabs(cos_sim(q, c_deep)) / (N_SEEDS * N_E3);
                    chosen = pick_view(q);
                } else if (arm == 1 || arm == 2) {
                    // SURGICAL_NO_INQ_REV (arm 1) & FIRST_ORDER_STAGE1 (arm 2): query along old Stage-1 q_stage1!
                    met[arm].q_cos_deep += std::fabs(cos_sim(q_stage1, c_deep)) / (N_SEEDS * N_E3);
                    chosen = pick_view(q_stage1);
                } else if (arm == 3) {
                    chosen = static_cast<int>(rng() % 4u);
                } else {
                    chosen = -1; // Silence only
                }

                if (chosen == 1) met[arm].deep_hit_rate  += 1.0 / (N_SEEDS * N_E3);
                if (chosen == 0) met[arm].surf_trap_rate += 1.0 / (N_SEEDS * N_E3);

                // Assimilate returned view into x_post and predict dy!
                float x_post[D];
                std::copy(x_amb, x_amb + D, x_post);
                if (chosen >= 0) {
                    for (int d = 0; d < D; ++d) x_post[d] += views[chosen][d];
                }
                float pa[D], pb[D], pred[D];
                if (arm == 2) {
                    // First-order Stage-1 (no I104 bifurcation either)
                    Op Ta0 = Ta; Ta0.bifurcated = false;
                    Op Tb0 = Tb; Tb0.bifurcated = false;
                    eval_op(Ta0, x_post, pa); eval_op(Tb0, x_post, pb);
                    for (int d = 0; d < D; ++d) pred[d] = 0.5f * (pa[d] + pb[d]);
                } else {
                    // Arms 0, 1, 3, 4 ALL have the exact same bifurcated predictor (Ta, Tb)!
                    // So ANY gap between Arm 0 and Arm 1 is 100% causally due to second-order inquiry revision!
                    eval_op(Ta, x_post, pa); eval_op(Tb, x_post, pb);
                    for (int d = 0; d < D; ++d) pred[d] = pa[d] + pb[d];
                }
                met[arm].era3_pred_cos += cos_sim(pred, dy_true) / (N_SEEDS * N_E3);
            }
        }
    }

    std::ofstream jf("docs/campaign11_evidence/wave2b_i108_second_order_inquiry.json");
    jf << "{\n  \"experiment\": \"c11_wave2b_i108_second_order_inquiry\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
    for (int arm = 0; arm < 5; ++arm) {
        const auto& m = met[arm];
        std::printf("  [%-24s] DeepHit=%5.1f%% | SurfTrap=%5.1f%% | qCosDeep=%.4f | Era3PredCos=%+.4f | TV_Corrupt=%.1f%%\n",
                    names[arm], 100.0 * m.deep_hit_rate, 100.0 * m.surf_trap_rate,
                    m.q_cos_deep, m.era3_pred_cos, 100.0 * m.noisy_tv_corrupt);
        jf << "    {\"arm\": \"" << names[arm] << "\", \"deep_hit_rate\": " << m.deep_hit_rate
           << ", \"surf_trap_rate\": " << m.surf_trap_rate
           << ", \"q_cos_deep\": " << m.q_cos_deep
           << ", \"era3_pred_cos\": " << m.era3_pred_cos
           << ", \"noisy_tv_corrupt\": " << m.noisy_tv_corrupt << "}"
           << (arm < 4 ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
