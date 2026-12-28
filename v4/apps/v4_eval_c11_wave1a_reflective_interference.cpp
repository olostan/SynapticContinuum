// SynapticContinuum V4 — Campaign 11 Wave 1A (I104):
// Endogenous Predictive Interference, Archive Self-Inquiry & Mutual Transformation in One Medium.
//
// Scientific Question:
//   When two incompatible acquired processes (T_a from Era 1, T_b from Era 2) coexist inside
//   one continuous medium and clash on overlapping cues during pure zero-input silence:
//   1. (World 1: Archive-Resolvable Conflict) Can endogenous predictive interference spontaneously
//      probe the individual's own archive, discover the latent separating context c* (verified
//      strictly out-of-fold, zero labels, zero external teacher), and MUTUALLY TRANSFORM both
//      T_a and T_b into differentiated context-gated processes (NMPH differentiation) while
//      promoting c* into future perception?
//   2. (World 2: Genuine Epistemic Inadequacy) When the separating factor is genuinely absent
//      from the archive, does the medium REFUSE to confabulate a fake c*, REFUSE to average T_a/T_b
//      to zero or erase Era 1, preserve both competing hypotheses, and signal native inquiry?
//   3. (World 3: Irreducible Noisy TV / Unimodal Noise) Does it achieve earned quiet (0% FP)?
//   4. (World 4: Redundant Compatible Processes) Does it integrate/preserve without spurious split?
//
// Honest Baselines (matched data & exposure):
//   - I104_REFLECTIVE_INTERFERENCE (proposed single-medium law)
//   - SURGICAL_NO_INTERFERENCE     (identical Stage-1 + archive + compute, interference link severed)
//   - LINEAR_AVERAGE_BLEND         (MetaLawRouter-style linear average of T_a and T_b)
//   - WINNER_TAKE_ALL_OVERWRITE    (Era-2 overwrites Era-1)
//   - PASSIVE_ONLINE_RIDGE         (linear ridge on raw x)
//   - ONLINE_MLP_2LAYER            (2-layer ReLU MLP trained with Adam on same archive)
//   - SHAM_RANDOM_BIFURCATION      (splits T_a/T_b along a random orthogonal direction)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

inline float dot(const float* a, const float* b, int n = D) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float norm2(const float* a, int n = D) {
    return std::sqrt(std::max(1e-12f, dot(a, a, n)));
}

inline void normalize(float* a, int n = D) {
    float inv = 1.0f / norm2(a, n);
    for (int i = 0; i < n; ++i) a[i] *= inv;
}

inline float cos_sim(const float* a, const float* b, int n = D) {
    float na = std::sqrt(dot(a, a, n));
    float nb = std::sqrt(dot(b, b, n));
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot(a, b, n) / (na * nb);
}

// Generate an orthonormal basis of K vectors in R^D via Gram-Schmidt on Gaussian draws.
std::vector<std::vector<float>> random_orthonormal_basis(std::mt19937& rng, int K) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> B(K, std::vector<float>(D, 0.0f));
    for (int k = 0; k < K; ++k) {
        for (int d = 0; d < D; ++d) B[k][d] = nd(rng);
        for (int j = 0; j < k; ++j) {
            float proj = dot(B[k].data(), B[j].data());
            for (int d = 0; d < D; ++d) B[k][d] -= proj * B[j][d];
        }
        normalize(B[k].data());
    }
    return B;
}

struct Transition {
    float x[D];
    float dy[D];
    int   regime; // 0 = Era1 (+c), 1 = Era2 (-c), for evaluation ONLY (never seen by learner!)
};

// Simple 2-layer ReLU MLP baseline (D -> H=32 -> D) trained with Adam on archive
struct SimpleMLP {
    static constexpr int H = 32;
    std::vector<float> W1, b1, W2, b2;
    std::vector<float> mW1, vW1, mb1, vb1, mW2, vW2, mb2, vb2;
    int step = 0;

    void init(std::mt19937& rng) {
        std::normal_distribution<float> nd(0.0f, 0.15f);
        W1.resize(H * D); b1.assign(H, 0.0f);
        W2.resize(D * H); b2.assign(D, 0.0f);
        for (auto& w : W1) w = nd(rng);
        for (auto& w : W2) w = nd(rng);
        mW1.assign(H * D, 0.0f); vW1.assign(H * D, 0.0f);
        mb1.assign(H, 0.0f);     vb1.assign(H, 0.0f);
        mW2.assign(D * H, 0.0f); vW2.assign(D * H, 0.0f);
        mb2.assign(D, 0.0f);     vb2.assign(D, 0.0f);
        step = 0;
    }

    void predict(const float* x, float* out) const {
        float h[H];
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            for (int j = 0; j < D; ++j) s += W1[i * D + j] * x[j];
            h[i] = (s > 0.0f) ? s : 0.0f;
        }
        for (int o = 0; o < D; ++o) {
            float s = b2[o];
            for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
            out[o] = s;
        }
    }

    void train(const std::vector<Transition>& data, int epochs = 60, float lr = 0.01f) {
        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        const float invN = 1.0f / static_cast<float>(std::max<size_t>(1, data.size()));
        std::vector<float> gW1(H * D), gb1(H), gW2(D * H), gb2(D);
        for (int ep = 0; ep < epochs; ++ep) {
            std::fill(gW1.begin(), gW1.end(), 0.0f);
            std::fill(gb1.begin(), gb1.end(), 0.0f);
            std::fill(gW2.begin(), gW2.end(), 0.0f);
            std::fill(gb2.begin(), gb2.end(), 0.0f);
            for (const auto& tr : data) {
                float h[H], pred[D], do_v[D];
                for (int i = 0; i < H; ++i) {
                    float s = b1[i];
                    for (int j = 0; j < D; ++j) s += W1[i * D + j] * tr.x[j];
                    h[i] = (s > 0.0f) ? s : 0.0f;
                }
                for (int o = 0; o < D; ++o) {
                    float s = b2[o];
                    for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
                    pred[o] = s;
                    do_v[o] = (pred[o] - tr.dy[o]) * invN;
                    gb2[o] += do_v[o];
                }
                for (int i = 0; i < H; ++i) {
                    float dh = 0.0f;
                    for (int o = 0; o < D; ++o) {
                        gW2[o * H + i] += do_v[o] * h[i];
                        dh += do_v[o] * W2[o * H + i];
                    }
                    if (h[i] > 0.0f) {
                        gb1[i] += dh;
                        for (int j = 0; j < D; ++j) gW1[i * D + j] += dh * tr.x[j];
                    }
                }
            }
            ++step;
            const float b1c = 1.0f - std::pow(beta1, step);
            const float b2c = 1.0f - std::pow(beta2, step);
            auto upd = [&](std::vector<float>& p, std::vector<float>& m, std::vector<float>& v, const std::vector<float>& g) {
                for (size_t i = 0; i < p.size(); ++i) {
                    m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
                    v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
                    float mh = m[i] / b1c;
                    float vh = v[i] / b2c;
                    p[i] -= lr * mh / (std::sqrt(vh) + eps);
                }
            };
            upd(W1, mW1, vW1, gW1); upd(b1, mb1, vb1, gb1);
            upd(W2, mW2, vW2, gW2); upd(b2, mb2, vb2, gb2);
        }
    }
};

// Simple linear ridge regression baseline (D x D) via gradient descent / normal equations
struct LinearRidge {
    float W[D][D]{};
    void fit(const std::vector<Transition>& data, float lam = 10.0f) {
        // Solve (X^T X + lam I) W^T = X^T Y via 40 iterations of damped Jacobi / CG?
        // Actually simple GD with N=240, D=64 is fast and exact with 80 steps of momentum!
        std::fill(&W[0][0], &W[0][0] + D * D, 0.0f);
        float XTX[D][D]{};
        float YTX[D][D]{};
        for (const auto& tr : data) {
            for (int i = 0; i < D; ++i) {
                for (int j = 0; j < D; ++j) {
                    XTX[i][j] += tr.x[i] * tr.x[j];
                    YTX[i][j] += tr.dy[i] * tr.x[j];
                }
            }
        }
        for (int i = 0; i < D; ++i) XTX[i][i] += lam;
        // Cholesky factorization of XTX (SPD)
        float L[D][D]{};
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j <= i; ++j) {
                float s = XTX[i][j];
                for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                L[i][j] = (i == j) ? std::sqrt(std::max(1e-8f, s)) : (s / L[j][j]);
            }
        }
        // Solve for each output dim o
        for (int o = 0; o < D; ++o) {
            float y[D]{}, z[D]{};
            for (int i = 0; i < D; ++i) {
                float s = YTX[o][i];
                for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
                y[i] = s / L[i][i];
            }
            for (int i = D - 1; i >= 0; --i) {
                float s = y[i];
                for (int k = i + 1; k < D; ++k) s -= L[k][i] * z[k];
                z[i] = s / L[i][i];
            }
            for (int j = 0; j < D; ++j) W[o][j] = z[j];
        }
    }
    void predict(const float* x, float* out) const {
        for (int o = 0; o < D; ++o) out[o] = dot(W[o], x);
    }
};

// Extract top-1 bilinear operator (u, v, sigma) from a transition set via power iteration on M = sum dy x^T
struct BilinOp {
    float v[D]{};
    float u[D]{};
    float sigma = 0.0f;
    bool  bifurcated = false;
    float c_sep[D]{};
    float beta_gate = 2.5f;
    float sign_side = 1.0f; // +1 for T_a, -1 for T_b
};

BilinOp extract_top_bilin(const std::vector<Transition>& data) {
    float M[D][D]{};
    const float invN = 1.0f / static_cast<float>(std::max<size_t>(1, data.size()));
    for (const auto& tr : data) {
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                M[i][j] += tr.dy[i] * tr.x[j] * invN;
    }
    BilinOp op{};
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

inline void eval_op(const BilinOp& op, const float* x, float* out) {
    float phi = dot(op.v, x);
    float gate = 1.0f;
    if (op.bifurcated) {
        float z = op.beta_gate * op.sign_side * dot(op.c_sep, x);
        gate = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, z))));
    }
    float coeff = gate * op.sigma * phi;
    for (int d = 0; d < D; ++d) out[d] = coeff * op.u[d];
}

// I104 Endogenous Predictive Interference & Archive Self-Inquiry
struct InterferenceOutcome {
    int   regime_detected = 0; // 0=QUIET/COMPATIBLE, 1=INTERNAL_BIFURCATION, 2=EPISTEMIC_INADEQUACY_INQUIRY
    float overlap_score = 0.0f;
    float conflict_score = 0.0f;
    float t_oof_sep = 0.0f;
    float bimodal_snr = 0.0f;
    float c_sep[D]{};
    bool  preserved_both = false;
};

InterferenceOutcome run_i104_interference(BilinOp& Ta, BilinOp& Tb,
                                          const std::vector<Transition>& archive) {
    InterferenceOutcome res{};
    const size_t N = archive.size();
    if (N < 16) return res;

    // 1. Measure domain overlap & predictive disagreement over archive (zero labels!)
    float sum_ov = 0.0f, sum_dis = 0.0f;
    std::vector<float> s_pref(N, 0.0f); // signed preference for Ta over Tb
    std::vector<float> w_ov(N, 0.0f);
    std::vector<float> delta_mag(N, 0.0f);

    for (size_t i = 0; i < N; ++i) {
        float pa[D], pb[D], diff[D], mid[D], err[D];
        eval_op(Ta, archive[i].x, pa);
        eval_op(Tb, archive[i].x, pb);
        float ov = std::min(std::fabs(dot(Ta.v, archive[i].x)),
                            std::fabs(dot(Tb.v, archive[i].x)));
        for (int d = 0; d < D; ++d) {
            diff[d] = pa[d] - pb[d];
            mid[d]  = 0.5f * (pa[d] + pb[d]);
            err[d]  = archive[i].dy[d] - mid[d];
        }
        float dm = norm2(diff);
        float pm = std::max(1e-6f, 0.5f * (norm2(pa) + norm2(pb)));
        sum_ov += ov;
        sum_dis += dm / pm;
        w_ov[i] = ov;
        delta_mag[i] = dm;
        // Signed preference: positive if actual archive transition dy_i lies closer to Ta than Tb!
        if (dm > 1e-4f) {
            s_pref[i] = dot(err, diff) / dm;
        }
    }
    res.overlap_score = sum_ov / static_cast<float>(N);
    res.conflict_score = sum_dis / static_cast<float>(N);

    // Check non-monotonic interference zone:
    // - Low overlap -> independent (quiet)
    // - Sign-aligned operator agreement: cos(u_a * sign(v_a.v_b), u_b) > 0.70 -> compatible (merge/quiet)
    // - Low predictive conflict (diff/pm < 0.45) -> compatible (merge/quiet)
    const float v_sign = (dot(Ta.v, Tb.v) >= 0.0f) ? 1.0f : -1.0f;
    const float u_align = v_sign * cos_sim(Ta.u, Tb.u);
    if (res.overlap_score < 0.25f || res.conflict_score < 0.45f || u_align > 0.70f) {
        res.regime_detected = 0;
        return res;
    }

    // 2. Archive Self-Inquiry: search orthogonal complement of span(v_a, v_b) for separating context c*
    // Strictly split-half out-of-fold validation (even indices -> train c*, odd indices -> test t_oof)!
    // (Using interleaved even/odd split prevents era-ordering confound while remaining 100% blind to regime labels!)
    float v1[D], v2[D];
    std::copy(Ta.v, Ta.v + D, v1); normalize(v1);
    std::copy(Tb.v, Tb.v + D, v2);
    float p12 = dot(v2, v1);
    for (int d = 0; d < D; ++d) v2[d] -= p12 * v1[d];
    bool has_v2 = (norm2(v2) > 0.05f);
    if (has_v2) normalize(v2);

    auto project_perp = [&](const float* x, float* xp) {
        float c1 = dot(x, v1);
        for (int d = 0; d < D; ++d) xp[d] = x[d] - c1 * v1[d];
        if (has_v2) {
            float c2 = dot(xp, v2);
            for (int d = 0; d < D; ++d) xp[d] -= c2 * v2[d];
        }
    };

    float c_tr[D]{};
    for (size_t i = 0; i < N; i += 2) {
        float xp[D];
        project_perp(archive[i].x, xp);
        for (int d = 0; d < D; ++d) c_tr[d] += s_pref[i] * xp[d];
    }
    float cn = norm2(c_tr);
    if (cn > 1e-6f) {
        for (int d = 0; d < D; ++d) c_tr[d] /= cn;
    }

    // Evaluate OOF signed alignment on odd indices
    double sum_z = 0.0, sum_z2 = 0.0;
    int n_te = 0;
    for (size_t i = 1; i < N; i += 2) {
        float xp[D];
        project_perp(archive[i].x, xp);
        double prod = static_cast<double>(dot(c_tr, xp)) * static_cast<double>(s_pref[i]);
        sum_z += prod;
        sum_z2 += prod * prod;
        ++n_te;
    }
    double mean_z = (n_te > 1) ? (sum_z / n_te) : 0.0;
    double var_z = (n_te > 1) ? std::max(1e-12, (sum_z2 / n_te) - mean_z * mean_z) : 1.0;
    res.t_oof_sep = static_cast<float>(mean_z / std::sqrt(var_z / std::max(1, n_te)));

    // 3. Also measure bimodality / excess variance along the conflict axis vs orthogonal noise floor
    // (to distinguish Genuine Epistemic Inadequacy [bimodal +/-1 normalized preference] from unimodal Noisy TV!)
    double s2_sum = 0.0;
    double sn2_sum = 0.0, sn4_sum = 0.0;
    int n_bim = 0;
    double perp_var_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double s = s_pref[i];
        s2_sum += s * s;
        // Scale-invariant normalized preference s_tilde in [-2, +2]:
        // Under hidden binary contradiction, s_tilde clusters tightly around +1 and -1 (kurtosis ~ 1.0-1.5)!
        if (delta_mag[i] > 0.35f) {
            double st = std::max(-2.5, std::min(2.5, s / (0.5 * static_cast<double>(delta_mag[i]))));
            sn2_sum += st * st;
            sn4_sum += st * st * st * st;
            ++n_bim;
        }
        // Estimate noise floor from residual perpendicular to span(u_a, u_b)
        float ua[D], ub[D];
        std::copy(Ta.u, Ta.u + D, ua); normalize(ua);
        std::copy(Tb.u, Tb.u + D, ub);
        float pu = dot(ub, ua);
        for (int d = 0; d < D; ++d) ub[d] -= pu * ua[d];
        bool has_ub = (norm2(ub) > 0.05f);
        if (has_ub) normalize(ub);
        float rperp[D];
        float ca = dot(archive[i].dy, ua);
        for (int d = 0; d < D; ++d) rperp[d] = archive[i].dy[d] - ca * ua[d];
        if (has_ub) {
            float cb = dot(rperp, ub);
            for (int d = 0; d < D; ++d) rperp[d] -= cb * ub[d];
        }
        // Per-dimension variance in orthogonal residual space (D-2 dims)
        perp_var_sum += static_cast<double>(dot(rperp, rperp)) / static_cast<double>(D - 2);
    }
    double var_conflict = s2_sum / static_cast<double>(N);
    double var_noise_1d = std::max(1e-6, perp_var_sum / static_cast<double>(N));
    // Kurtosis of scale-normalized s_tilde: Gaussian >= 3.0, bimodal (+/-1) ~ 1.0-1.8
    double sn_var = (n_bim > 8) ? (sn2_sum / static_cast<double>(n_bim)) : 0.0;
    double kurt = (n_bim > 8 && sn_var > 1e-6) ? ((sn4_sum / static_cast<double>(n_bim)) / (sn_var * sn_var)) : 3.0;
    res.bimodal_snr = static_cast<float>(var_conflict / var_noise_1d);

    // Decision from the single continuous law:
    if (res.t_oof_sep >= 3.0f) {
        // REGIME 1: Internal Resolution & Mutual Transformation!
        // Recompute c_sep on full archive now that OOF passed
        float c_full[D]{};
        for (size_t i = 0; i < N; ++i) {
            float xp[D];
            project_perp(archive[i].x, xp);
            for (int d = 0; d < D; ++d) c_full[d] += s_pref[i] * xp[d];
        }
        normalize(c_full);
        std::copy(c_full, c_full + D, res.c_sep);
        std::copy(c_full, c_full + D, Ta.c_sep);
        std::copy(c_full, c_full + D, Tb.c_sep);
        Ta.bifurcated = true; Ta.sign_side = +1.0f; Ta.beta_gate = 3.5f;
        Tb.bifurcated = true; Tb.sign_side = -1.0f; Tb.beta_gate = 3.5f;
        res.regime_detected = 1;
        res.preserved_both = true;
    } else if (res.bimodal_snr > 3.5f && kurt < 2.20 && sn_var > 0.35) {
        // REGIME 2: Genuine Epistemic Inadequacy! Archive cannot separate Ta vs Tb,
        // yet scale-normalized preference is strongly bimodal around +/-1 with variance >> noise floor!
        // -> Preserve BOTH competing hypotheses (no averaging, no overwrite) + emit native inquiry!
        res.regime_detected = 2;
        res.preserved_both = true;
    } else {
        // REGIME 3: Irreducible noise / Noisy TV -> Earned Quiet!
        res.regime_detected = 0;
        res.preserved_both = false;
    }
    return res;
}

struct WorldStats {
    double i104_cos = 0.0, i104_ret_e1 = 0.0, i104_ret_e2 = 0.0;
    double i104_csep_cos = 0.0;
    double avg_cos = 0.0, wta_cos = 0.0, wta_ret_e1 = 0.0;
    double ridge_cos = 0.0, mlp_cos = 0.0, sham_cos = 0.0, noint_cos = 0.0;
    double reg0_rate = 0.0, reg1_rate = 0.0, reg2_rate = 0.0;
    double bimodal_preserved = 0.0;
};

} // namespace

int main() {
    const int N_SEEDS = 32;
    const int N_ERA = 120;
    const int N_TEST = 80;
    const auto t0 = std::chrono::steady_clock::now();

    std::printf("=== Campaign 11 Wave 1A (I104): Endogenous Predictive Interference & Mutual Transformation (n=%d, D=%d) ===\n",
                N_SEEDS, D);

    const char* world_names[4] = {
        "W1_ARCHIVE_RESOLVABLE_CONFLICT",
        "W2_EPISTEMIC_INADEQUACY_HIDDEN",
        "W3_NOISY_TV_UNIMODAL_CONFLICT",
        "W4_COMPATIBLE_REDUNDANT_OPS"
    };

    WorldStats stats[4]{};

    for (int wi = 0; wi < 4; ++wi) {
        for (int seed = 0; seed < N_SEEDS; ++seed) {
            std::mt19937 rng(110400u + wi * 1000u + seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            auto B = random_orthonormal_basis(rng, 5);
            // B[0] = shared cue v_cue, B[1] = latent context c_true, B[2] = u_a, B[3] = u_b (orthogonal/conflicting), B[4] = extra
            const float* v_cue  = B[0].data();
            const float* c_true = B[1].data();
            const float* u_a    = B[2].data();
            // For W1/W2: u_b = -u_a (direct contradiction on same cue!); for W4: u_b = +u_a (compatible!)
            float u_b[D];
            for (int d = 0; d < D; ++d) {
                if (wi == 3) u_b[d] = u_a[d];
                else         u_b[d] = -0.85f * u_a[d] + 0.5268f * B[3][d];
            }
            normalize(u_b);

            auto gen_sample = [&](int regime, bool hide_context) {
                Transition tr{};
                tr.regime = regime;
                for (int d = 0; d < D; ++d) tr.x[d] = nd(rng) * 0.25f;
                float q_cue = nd(rng);
                float q_ctx = (regime == 0 ? +1.0f : -1.0f) * (0.9f + 0.3f * std::fabs(nd(rng)));
                for (int d = 0; d < D; ++d) {
                    tr.x[d] += q_cue * v_cue[d];
                    if (!hide_context) tr.x[d] += q_ctx * c_true[d];
                }
                // Generate transition dy
                if (wi == 2) {
                    // W3: Pure isotropic Noisy TV (high variance noise, no systematic signal)
                    for (int d = 0; d < D; ++d) tr.dy[d] = nd(rng) * 0.8f;
                } else {
                    const float* u_eff = (regime == 0) ? u_a : u_b;
                    for (int d = 0; d < D; ++d) tr.dy[d] = 1.2f * q_cue * u_eff[d] + nd(rng) * 0.12f;
                }
                return tr;
            };

            const bool hide_c = (wi == 1);
            std::vector<Transition> era1, era2, archive, test_set;
            for (int i = 0; i < N_ERA; ++i) {
                auto t1 = gen_sample(0, hide_c);
                era1.push_back(t1);
                archive.push_back(t1);
            }
            for (int i = 0; i < N_ERA; ++i) {
                auto t2 = gen_sample(1, hide_c);
                era2.push_back(t2);
                archive.push_back(t2);
            }
            // Shuffle archive order slightly? No, keep chronological Era1 -> Era2 so even/odd split tests generalization!
            for (int i = 0; i < N_TEST; ++i) {
                test_set.push_back(gen_sample(i % 2, hide_c));
            }

            // Stage 1: Individual acquires T_a in Era 1 and T_b in Era 2 (separate local processes in one medium!)
            BilinOp Ta = extract_top_bilin(era1);
            BilinOp Tb = extract_top_bilin(era2);
            if (wi == 2) {
                // On Noisy TV, even if two noisy candidate operators exist, I104 must NOT false-trigger!
                // Seed two opposing noisy candidates to stress-test I104's anti-noise gate!
                std::copy(v_cue, v_cue + D, Ta.v); std::copy(u_a, u_a + D, Ta.u); Ta.sigma = 1.0f;
                std::copy(v_cue, v_cue + D, Tb.v); std::copy(u_b, u_b + D, Tb.u); Tb.sigma = 1.0f;
            }

            // Save copies for baselines
            BilinOp Ta_noint = Ta, Tb_noint = Tb;
            BilinOp Ta_sham = Ta, Tb_sham = Tb;
            {
                // Sham random bifurcation along a random orthogonal axis
                std::vector<float> r_ax(D);
                for (int d = 0; d < D; ++d) r_ax[d] = nd(rng);
                float p = dot(r_ax.data(), Ta.v);
                for (int d = 0; d < D; ++d) r_ax[d] -= p * Ta.v[d];
                normalize(r_ax.data());
                std::copy(r_ax.begin(), r_ax.end(), Ta_sham.c_sep);
                std::copy(r_ax.begin(), r_ax.end(), Tb_sham.c_sep);
                Ta_sham.bifurcated = true; Ta_sham.sign_side = +1.0f; Ta_sham.beta_gate = 3.5f;
                Tb_sham.bifurcated = true; Tb_sham.sign_side = -1.0f; Tb_sham.beta_gate = 3.5f;
            }

            // Run I104 Endogenous Predictive Interference during pure silence!
            InterferenceOutcome io = run_i104_interference(Ta, Tb, archive);

            if (io.regime_detected == 0) stats[wi].reg0_rate += 1.0 / N_SEEDS;
            if (io.regime_detected == 1) stats[wi].reg1_rate += 1.0 / N_SEEDS;
            if (io.regime_detected == 2) stats[wi].reg2_rate += 1.0 / N_SEEDS;
            if (io.preserved_both)       stats[wi].bimodal_preserved += 1.0 / N_SEEDS;
            if (io.regime_detected == 1) {
                stats[wi].i104_csep_cos += std::fabs(cos_sim(io.c_sep, c_true)) / N_SEEDS;
            }

            // Fit honest conventional baselines on the exact same archive (only on W1/W2 for speed)
            LinearRidge ridge;
            SimpleMLP mlp;
            if (wi == 0 || wi == 1) {
                ridge.fit(archive, 10.0f);
                mlp.init(rng);
                mlp.train(archive, 80, 0.01f);
            }

            // Evaluate on strictly held-out unseen test_set
            double s_i104 = 0, s_e1 = 0, s_e2 = 0, s_avg = 0, s_wta = 0, s_wta_e1 = 0;
            double s_ridge = 0, s_mlp = 0, s_sham = 0, s_noint = 0;
            int n_e1 = 0, n_e2 = 0;
            for (const auto& te : test_set) {
                float pa[D], pb[D], p_i104[D], p_avg[D], p_noint[D], p_sham[D], p_ridge[D], p_mlp[D];
                eval_op(Ta, te.x, pa);
                eval_op(Tb, te.x, pb);
                for (int d = 0; d < D; ++d) p_i104[d] = (io.regime_detected == 1) ? (pa[d] + pb[d]) : 0.5f * (pa[d] + pb[d]);

                float pa0[D], pb0[D];
                eval_op(Ta_noint, te.x, pa0);
                eval_op(Tb_noint, te.x, pb0);
                for (int d = 0; d < D; ++d) {
                    p_avg[d]   = 0.5f * (pa0[d] + pb0[d]);
                    p_noint[d] = p_avg[d];
                }
                float pas[D], pbs[D];
                eval_op(Ta_sham, te.x, pas);
                eval_op(Tb_sham, te.x, pbs);
                for (int d = 0; d < D; ++d) p_sham[d] = pas[d] + pbs[d];

                float c_i104 = cos_sim(p_i104, te.dy);
                float c_avg  = cos_sim(p_avg, te.dy);
                float c_wta  = cos_sim(pb0, te.dy); // Era-2 overwrote Era-1
                float c_sham = cos_sim(p_sham, te.dy);
                float c_noint = cos_sim(p_noint, te.dy);

                s_i104 += c_i104; s_avg += c_avg; s_wta += c_wta; s_sham += c_sham; s_noint += c_noint;
                if (te.regime == 0) { s_e1 += c_i104; s_wta_e1 += c_wta; ++n_e1; }
                else                { s_e2 += c_i104; ++n_e2; }

                if (wi == 0 || wi == 1) {
                    ridge.predict(te.x, p_ridge);
                    mlp.predict(te.x, p_mlp);
                    s_ridge += cos_sim(p_ridge, te.dy);
                    s_mlp   += cos_sim(p_mlp, te.dy);
                }
            }
            stats[wi].i104_cos   += (s_i104 / N_TEST) / N_SEEDS;
            stats[wi].i104_ret_e1 += (s_e1 / std::max(1, n_e1)) / N_SEEDS;
            stats[wi].i104_ret_e2 += (s_e2 / std::max(1, n_e2)) / N_SEEDS;
            stats[wi].avg_cos    += (s_avg / N_TEST) / N_SEEDS;
            stats[wi].wta_cos    += (s_wta / N_TEST) / N_SEEDS;
            stats[wi].wta_ret_e1 += (s_wta_e1 / std::max(1, n_e1)) / N_SEEDS;
            stats[wi].sham_cos   += (s_sham / N_TEST) / N_SEEDS;
            stats[wi].noint_cos  += (s_noint / N_TEST) / N_SEEDS;
            stats[wi].ridge_cos  += (s_ridge / N_TEST) / N_SEEDS;
            stats[wi].mlp_cos    += (s_mlp / N_TEST) / N_SEEDS;
        }

        const auto& st = stats[wi];
        std::printf("  [%s]\n", world_names[wi]);
        std::printf("    Regimes: QUIET=%.1f%% | BIFURCATE(Internal)=%.1f%% | INADEQUACY(Inquire)=%.1f%% | PreservedBoth=%.1f%% | cSepCos=%.4f\n",
                    100.0 * st.reg0_rate, 100.0 * st.reg1_rate, 100.0 * st.reg2_rate,
                    100.0 * st.bimodal_preserved, st.i104_csep_cos);
        std::printf("    HeldOut Cos: I104=%.4f (E1=%.4f, E2=%.4f) | NO_INT=%.4f | AVG=%.4f | WTA=%.4f (E1=%.4f) | SHAM=%.4f | RIDGE=%.4f | MLP=%.4f\n",
                    st.i104_cos, st.i104_ret_e1, st.i104_ret_e2,
                    st.noint_cos, st.avg_cos, st.wta_cos, st.wta_ret_e1,
                    st.sham_cos, st.ridge_cos, st.mlp_cos);
    }

    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Done in %.2f s\n", wall_s);

    // Write compact JSON evidence
    std::ofstream jf("docs/campaign11_evidence/wave1a_i104_reflective_interference.json");
    if (jf) {
        jf << "{\n  \"experiment\": \"c11_wave1a_i104_reflective_interference\",\n"
           << "  \"n_seeds\": " << N_SEEDS << ",\n"
           << "  \"dim\": " << D << ",\n"
           << "  \"wall_sec\": " << wall_s << ",\n"
           << "  \"worlds\": {\n";
        for (int wi = 0; wi < 4; ++wi) {
            const auto& st = stats[wi];
            jf << "    \"" << world_names[wi] << "\": {\n"
               << "      \"quiet_rate\": " << st.reg0_rate << ",\n"
               << "      \"bifurcate_rate\": " << st.reg1_rate << ",\n"
               << "      \"inadequacy_inquiry_rate\": " << st.reg2_rate << ",\n"
               << "      \"preserved_both_rate\": " << st.bimodal_preserved << ",\n"
               << "      \"c_sep_cos\": " << st.i104_csep_cos << ",\n"
               << "      \"i104_cos\": " << st.i104_cos << ",\n"
               << "      \"i104_ret_e1\": " << st.i104_ret_e1 << ",\n"
               << "      \"i104_ret_e2\": " << st.i104_ret_e2 << ",\n"
               << "      \"surgical_no_int_cos\": " << st.noint_cos << ",\n"
               << "      \"linear_avg_cos\": " << st.avg_cos << ",\n"
               << "      \"wta_overwrite_cos\": " << st.wta_cos << ",\n"
               << "      \"wta_ret_e1\": " << st.wta_ret_e1 << ",\n"
               << "      \"sham_bifurc_cos\": " << st.sham_cos << ",\n"
               << "      \"online_ridge_cos\": " << st.ridge_cos << ",\n"
               << "      \"online_mlp_cos\": " << st.mlp_cos << "\n"
               << "    }" << (wi < 3 ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
    }
    return 0;
}
