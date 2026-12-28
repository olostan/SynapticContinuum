// SynapticContinuum V4 — Campaign 11 Wave 1D (I104 on Real Qwen3-Embedding-0.6B Prose):
// Tests 100% UNSUPERVISED Endogenous Predictive Interference & Mutual Transformation
// on real 256D Qwen3-Embedding-0.6B prose worlds (narrow anisotropic cone, ||mu|| ~ 0.83):
//   1. REAL_CONJ_PROSE (Weather x Tide, N=240: 192 train / 48 strictly held-out)
//   2. REAL_LIN_PROSE  (Linear-only same cone, N=240: 192 train / 48 held-out) -> 0 FP control
//   3. REAL_SHUF_PROSE (Shuffled transitions same cone, N=240)                 -> 0 FP control
//   4. ISOTROPIC_NULL  (N=240 Gaussian)                                        -> 0 FP control
//
// Zero regime labels! T_a is extracted from the full training archive; T_b is extracted
// unsupervised from the high-error high-activation subset where T_a fails despite strong
// cue activation. I104 then runs in silence (with centered Hadamard-64 coordinates, matching
// live SignificanceField) and is evaluated strictly on the 48 unseen held-out transitions!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D256 = 256;
constexpr int D64  = 64;

inline float dot_n(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
inline float norm_n(const float* a, int n) {
    return std::sqrt(std::max(1e-12f, dot_n(a, a, n)));
}
inline void normalize_n(float* a, int n) {
    float inv = 1.0f / norm_n(a, n);
    for (int i = 0; i < n; ++i) a[i] *= inv;
}
inline float cos_n(const float* a, const float* b, int n) {
    float na = std::sqrt(dot_n(a, a, n));
    float nb = std::sqrt(dot_n(b, b, n));
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot_n(a, b, n) / (na * nb);
}

// Exact 4-fold Hadamard projection (256 -> 64), matching live SignificanceField!
inline void hadamard_256_to_64(const float in256[D256], float out64[D64]) {
    for (int i = 0; i < D64; ++i) {
        const float a = in256[i];
        const float b = in256[i + 64];
        const float c = in256[i + 128];
        const float d = in256[i + 192];
        const int pat = i & 3;
        if (pat == 0)      out64[i] = 0.5f * (a + b + c + d);
        else if (pat == 1) out64[i] = 0.5f * (a - b + c - d);
        else if (pat == 2) out64[i] = 0.5f * (a + b - c - d);
        else               out64[i] = 0.5f * (a - b - c + d);
    }
}

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * 256u);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

struct Trans64 {
    float x[D64];
    float dy[D64];
    float x256[D256];
    float y256[D256];
};

struct BilinOp64 {
    float v[D64]{};
    float u[D64]{};
    float u256[D256]{};
    float sigma = 0.0f;
    bool  bifurcated = false;
    float c_sep[D64]{};
    float c_mean = 0.0f;
    float c_std  = 1.0f;
    float beta_gate = 2.5f;
    float sign_side = 1.0f;
};

BilinOp64 extract_weighted_bilin(const std::vector<Trans64>& data, const std::vector<float>& w) {
    float M[D64][D64]{};
    float wsum = 1e-6f;
    for (size_t k = 0; k < data.size(); ++k) {
        if (w[k] <= 0.0f) continue;
        wsum += w[k];
        for (int i = 0; i < D64; ++i)
            for (int j = 0; j < D64; ++j)
                M[i][j] += w[k] * data[k].dy[i] * data[k].x[j];
    }
    for (int i = 0; i < D64; ++i)
        for (int j = 0; j < D64; ++j)
            M[i][j] /= wsum;

    BilinOp64 op{};
    for (int d = 0; d < D64; ++d) op.v[d] = (d % 2 == 0) ? 1.0f : -0.5f;
    normalize_n(op.v, D64);
    for (int it = 0; it < 30; ++it) {
        for (int i = 0; i < D64; ++i) op.u[i] = dot_n(M[i], op.v, D64);
        float nu = norm_n(op.u, D64);
        if (nu < 1e-8f) break;
        for (int i = 0; i < D64; ++i) op.u[i] /= nu;
        for (int j = 0; j < D64; ++j) {
            float s = 0.0f;
            for (int i = 0; i < D64; ++i) s += M[i][j] * op.u[i];
            op.v[j] = s;
        }
        op.sigma = norm_n(op.v, D64);
        if (op.sigma < 1e-8f) break;
        for (int j = 0; j < D64; ++j) op.v[j] /= op.sigma;
    }
    // Compute exact OLS scale in 64D AND 256D effect vector via weighted regression on phi = <v, x>!
    float phi2 = 1e-6f;
    float num64 = 0.0f;
    for (size_t k = 0; k < data.size(); ++k) {
        if (w[k] <= 0.0f) continue;
        float phi = dot_n(op.v, data[k].x, D64);
        phi2 += w[k] * phi * phi;
        num64 += w[k] * phi * dot_n(data[k].dy, op.u, D64);
        for (int d = 0; d < D256; ++d)
            op.u256[d] += w[k] * phi * (data[k].y256[d] - data[k].x256[d]);
    }
    op.sigma = num64 / phi2;
    for (int d = 0; d < D256; ++d) op.u256[d] /= phi2;
    return op;
}

inline void eval_op64(const BilinOp64& op, const float* x, float* out) {
    float phi = dot_n(op.v, x, D64);
    float gate = 1.0f;
    if (op.bifurcated) {
        float z = op.beta_gate * op.sign_side * ((dot_n(op.c_sep, x, D64) - op.c_mean) / std::max(1e-4f, op.c_std));
        gate = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, z))));
    }
    float coeff = gate * op.sigma * phi;
    for (int d = 0; d < D64; ++d) out[d] = coeff * op.u[d];
}

inline void eval_op256(const BilinOp64& op, const float* x64, float* out256) {
    float phi = dot_n(op.v, x64, D64);
    float gate = 1.0f;
    if (op.bifurcated) {
        float z = op.beta_gate * op.sign_side * ((dot_n(op.c_sep, x64, D64) - op.c_mean) / std::max(1e-4f, op.c_std));
        gate = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, z))));
    }
    float coeff = gate * phi;
    for (int d = 0; d < D256; ++d) out256[d] = coeff * op.u256[d];
}

struct ProseEvalResult {
    std::string name;
    int   regime = 0;
    float overlap = 0.0f;
    float conflict = 0.0f;
    float u_align = 0.0f;
    float t_oof = 0.0f;
    float ho_err_persist = 0.0f;
    float ho_err_single = 0.0f;
    float ho_err_avg = 0.0f;
    float ho_err_i104 = 0.0f;
    float ho_dcos_single = 0.0f;
    float ho_dcos_i104 = 0.0f;
};

ProseEvalResult run_prose_world(const std::string& name,
                                const std::vector<float>& xp_all,
                                const std::vector<float>& xc_all,
                                uint32_t N_tot) {
    ProseEvalResult res{};
    res.name = name;
    const uint32_t N_tr = std::min<uint32_t>(192u, N_tot - 48u);
    const uint32_t N_ho = N_tot - N_tr;

    // 1. Compute training mean in 64D (strictly from train [0..N_tr), zero held-out leak!)
    float mu_x64[D64]{}, mu_dy64[D64]{};
    std::vector<Trans64> all(N_tot);
    for (uint32_t i = 0; i < N_tot; ++i) {
        std::copy(&xp_all[i * D256], &xp_all[(i + 1) * D256], all[i].x256);
        std::copy(&xc_all[i * D256], &xc_all[(i + 1) * D256], all[i].y256);
        float d256[D256];
        for (int d = 0; d < D256; ++d) d256[d] = all[i].y256[d] - all[i].x256[d];
        hadamard_256_to_64(all[i].x256, all[i].x);
        hadamard_256_to_64(d256, all[i].dy);
        if (i < N_tr) {
            for (int d = 0; d < D64; ++d) { mu_x64[d] += all[i].x[d]; mu_dy64[d] += all[i].dy[d]; }
        }
    }
    for (int d = 0; d < D64; ++d) { mu_x64[d] /= N_tr; mu_dy64[d] /= N_tr; }
    for (uint32_t i = 0; i < N_tot; ++i) {
        for (int d = 0; d < D64; ++d) { all[i].x[d] -= mu_x64[d]; all[i].dy[d] -= mu_dy64[d]; }
    }

    std::vector<Trans64> train(all.begin(), all.begin() + N_tr);
    std::vector<Trans64> holdout(all.begin() + N_tr, all.end());

    // 2. Unsupervised Stage-1 Multi-Operator Extraction (top M_s1=3 linear operators, matching live V4SF!)
    //    Followed by Competing Process Discovery on the Stage-1 RESIDUAL (ZERO labels!):
    //    In a real multi-factor prose world, Weather, Tide, and Location are linear Stage-1 operators.
    //    Genuine predictive interference (Weather x Tide) appears in the residual after Stage-1!
    std::vector<BilinOp64> s1_ops;
    std::vector<Trans64> res_tr = train;
    std::vector<float> w_all(N_tr, 1.0f);
    for (int m = 0; m < 3; ++m) {
        BilinOp64 op = extract_weighted_bilin(res_tr, w_all);
        s1_ops.push_back(op);
        for (uint32_t i = 0; i < N_tr; ++i) {
            float p64[D64], p256[D256];
            eval_op64(op, res_tr[i].x, p64);
            eval_op256(op, res_tr[i].x, p256);
            for (int d = 0; d < D64; ++d)  res_tr[i].dy[d]   -= p64[d];
            for (int d = 0; d < D256; ++d) res_tr[i].y256[d] -= p256[d];
        }
    }

    // Find top residual direction r_ax of Stage-1 residuals -> unsupervised split into two competing local processes Ta, Tb!
    float r_ax[D64]{};
    for (int d = 0; d < D64; ++d) r_ax[d] = (d % 3 == 0) ? 1.0f : -0.4f;
    normalize_n(r_ax, D64);
    for (int it = 0; it < 20; ++it) {
        float nxt[D64]{};
        for (uint32_t i = 0; i < N_tr; ++i) {
            float pr = dot_n(res_tr[i].dy, r_ax, D64);
            for (int d = 0; d < D64; ++d) nxt[d] += pr * res_tr[i].dy[d];
        }
        if (norm_n(nxt, D64) < 1e-8f) break;
        normalize_n(nxt, D64);
        std::copy(nxt, nxt + D64, r_ax);
    }

    std::vector<float> w_a(N_tr, 0.0f), w_b(N_tr, 0.0f);
    for (uint32_t i = 0; i < N_tr; ++i) {
        float pr = dot_n(res_tr[i].dy, r_ax, D64);
        if (pr >= 0.0f) w_a[i] = 1.0f;
        else            w_b[i] = 1.0f;
    }
    BilinOp64 Ta = extract_weighted_bilin(res_tr, w_a);
    BilinOp64 Tb = extract_weighted_bilin(res_tr, w_b);
    BilinOp64 Ta_orig = Ta, Tb_orig = Tb;

    // 3. Run I104 Endogenous Predictive Interference & Split-Half OOF Archive Self-Inquiry on Stage-1 residuals!
    std::vector<float> s_pref(N_tr, 0.0f);
    float sum_ov = 0.0f, sum_dis = 0.0f;
    for (uint32_t i = 0; i < N_tr; ++i) {
        float pa[D64], pb[D64], diff[D64], err[D64];
        eval_op64(Ta, res_tr[i].x, pa);
        eval_op64(Tb, res_tr[i].x, pb);
        for (int d = 0; d < D64; ++d) {
            diff[d] = pa[d] - pb[d];
            err[d]  = res_tr[i].dy[d] - 0.5f * (pa[d] + pb[d]);
        }
        float dm = norm_n(diff, D64);
        float pm = std::max(1e-6f, 0.5f * (norm_n(pa, D64) + norm_n(pb, D64)));
        sum_ov += std::min(std::fabs(dot_n(Ta.v, res_tr[i].x, D64)),
                           std::fabs(dot_n(Tb.v, res_tr[i].x, D64)));
        sum_dis += dm / pm;
        if (dm > 1e-4f) s_pref[i] = dot_n(err, diff, D64) / dm;
    }
    res.overlap = sum_ov / N_tr;
    res.conflict = sum_dis / N_tr;
    float v_sign = (dot_n(Ta.v, Tb.v, D64) >= 0.0f) ? 1.0f : -1.0f;
    res.u_align = v_sign * cos_n(Ta.u, Tb.u, D64);

    // Build orthogonal complement of span(Ta.v, Tb.v)
    float v1[D64], v2[D64];
    std::copy(Ta.v, Ta.v + D64, v1); normalize_n(v1, D64);
    std::copy(Tb.v, Tb.v + D64, v2);
    float p12 = dot_n(v2, v1, D64);
    for (int d = 0; d < D64; ++d) v2[d] -= p12 * v1[d];
    bool hv2 = (norm_n(v2, D64) > 0.05f);
    if (hv2) normalize_n(v2, D64);

    auto proj_perp = [&](const float* x, float* xp) {
        float c1 = dot_n(x, v1, D64);
        for (int d = 0; d < D64; ++d) xp[d] = x[d] - c1 * v1[d];
        if (hv2) {
            float c2 = dot_n(xp, v2, D64);
            for (int d = 0; d < D64; ++d) xp[d] -= c2 * v2[d];
        }
    };

    // Build separating-context search space from the individual's OWN acquired Stage-1 functional lenses Phi^(1)!
    // (Orthonormalize s1_ops[0..2].v against span(Ta.v, Tb.v) so the individual uses its OWN
    // previously acquired interpretive lenses to ask whether an existing lens resolves the Ta vs Tb clash!)
    std::vector<std::vector<float>> lens_basis;
    for (const auto& op : s1_ops) {
        std::vector<float> lv(op.v, op.v + D64);
        float c1 = dot_n(lv.data(), v1, D64);
        for (int d = 0; d < D64; ++d) lv[d] -= c1 * v1[d];
        if (hv2) {
            float c2 = dot_n(lv.data(), v2, D64);
            for (int d = 0; d < D64; ++d) lv[d] -= c2 * v2[d];
        }
        for (const auto& eb : lens_basis) {
            float ce = dot_n(lv.data(), eb.data(), D64);
            for (int d = 0; d < D64; ++d) lv[d] -= ce * eb[d];
        }
        if (norm_n(lv.data(), D64) > 0.15f) {
            normalize_n(lv.data(), D64);
            lens_basis.push_back(lv);
        }
    }

    auto proj_lens = [&](const float* x, float* xp) {
        std::fill(xp, xp + D64, 0.0f);
        if (lens_basis.empty()) { proj_perp(x, xp); return; }
        for (const auto& eb : lens_basis) {
            float c = dot_n(x, eb.data(), D64);
            for (int d = 0; d < D64; ++d) xp[d] += c * eb[d];
        }
    };

    // Strict prospective temporal split-half OOF: train c_sep on [0..N_tr/2), validate on [N_tr/2..N_tr)!
    const uint32_t half = N_tr / 2;
    float c_tr[D64]{};
    for (uint32_t i = 0; i < half; ++i) {
        float xp[D64]; proj_lens(res_tr[i].x, xp);
        for (int d = 0; d < D64; ++d) c_tr[d] += s_pref[i] * xp[d];
    }
    if (norm_n(c_tr, D64) > 1e-6f) normalize_n(c_tr, D64);

    double sz = 0.0, sz2 = 0.0;
    int nte = 0;
    for (uint32_t i = half; i < N_tr; ++i) {
        float xp[D64]; proj_lens(res_tr[i].x, xp);
        double prod = static_cast<double>(dot_n(c_tr, xp, D64)) * static_cast<double>(s_pref[i]);
        sz += prod; sz2 += prod * prod; ++nte;
    }
    double mz = sz / std::max(1, nte);
    double vz = std::max(1e-12, (sz2 / std::max(1, nte)) - mz * mz);
    res.t_oof = static_cast<float>(mz / std::sqrt(vz / std::max(1, nte)));

    // Real-prose gate: require genuine predictive conflict (u_align < 0.75, conflict > 0.40) AND I84 temporal OOF t >= 2.5!
    if (res.conflict > 0.40f && res.u_align < 0.75f && res.t_oof >= 2.5f) {
        res.regime = 1;
        float c_full[D64]{};
        for (uint32_t i = 0; i < N_tr; ++i) {
            float xp[D64]; proj_lens(res_tr[i].x, xp);
            for (int d = 0; d < D64; ++d) c_full[d] += s_pref[i] * xp[d];
        }
        normalize_n(c_full, D64);
        double cm = 0.0, cm2 = 0.0;
        for (uint32_t i = 0; i < N_tr; ++i) {
            double p = dot_n(c_full, res_tr[i].x, D64);
            cm += p; cm2 += p * p;
        }
        cm /= N_tr;
        float cstd = static_cast<float>(std::sqrt(std::max(1e-8, cm2 / N_tr - cm * cm)));
        std::copy(c_full, c_full + D64, Ta.c_sep); Ta.c_mean = static_cast<float>(cm); Ta.c_std = cstd;
        std::copy(c_full, c_full + D64, Tb.c_sep); Tb.c_mean = static_cast<float>(cm); Tb.c_std = cstd;
        Ta.bifurcated = true; Ta.sign_side = +1.0f; Ta.beta_gate = 2.0f;
        Tb.bifurcated = true; Tb.sign_side = -1.0f; Tb.beta_gate = 2.0f;
    }

    // 4. Evaluate strictly on 48 UNSEEN held-out transitions in full 256D!
    double e_pers = 0, e_sng = 0, e_avg = 0, e_i104 = 0;
    double dc_sng = 0, dc_i104 = 0;
    for (uint32_t i = 0; i < N_ho; ++i) {
        const auto& h = holdout[i];
        float true_d256[D256];
        for (int d = 0; d < D256; ++d) true_d256[d] = h.y256[d] - h.x256[d];

        e_pers += 1.0 - cos_n(h.x256, h.y256, D256);

        float d_base[D256]{};
        for (const auto& op : s1_ops) {
            float pd[D256];
            eval_op256(op, h.x, pd);
            for (int d = 0; d < D256; ++d) d_base[d] += pd[d];
        }
        float pred_base[D256];
        for (int d = 0; d < D256; ++d) pred_base[d] = h.x256[d] + d_base[d];
        e_sng += 1.0 - cos_n(pred_base, h.y256, D256);
        dc_sng += cos_n(d_base, true_d256, D256);

        float da0[D256], db0[D256], pred_avg[D256];
        eval_op256(Ta_orig, h.x, da0);
        eval_op256(Tb_orig, h.x, db0);
        for (int d = 0; d < D256; ++d) pred_avg[d] = h.x256[d] + d_base[d] + 0.5f * (da0[d] + db0[d]);
        e_avg += 1.0 - cos_n(pred_avg, h.y256, D256);

        float da[D256], db[D256], d_i104[D256], pred_i104[D256];
        eval_op256(Ta, h.x, da);
        eval_op256(Tb, h.x, db);
        for (int d = 0; d < D256; ++d) {
            d_i104[d] = d_base[d] + ((res.regime == 1) ? (da[d] + db[d]) : 0.0f);
            pred_i104[d] = h.x256[d] + d_i104[d];
        }
        e_i104 += 1.0 - cos_n(pred_i104, h.y256, D256);
        dc_i104 += cos_n(d_i104, true_d256, D256);
    }
    res.ho_err_persist = static_cast<float>(e_pers / N_ho);
    res.ho_err_single  = static_cast<float>(e_sng / N_ho);
    res.ho_err_avg     = static_cast<float>(e_avg / N_ho);
    res.ho_err_i104    = static_cast<float>(e_i104 / N_ho);
    res.ho_dcos_single = static_cast<float>(dc_sng / N_ho);
    res.ho_dcos_i104   = static_cast<float>(dc_i104 / N_ho);

    std::printf("  [%-18s] reg=%d | conf=%.3f uAlign=%+.3f t_oof=%+.2f | HO_Err: persist=%.5f single=%.5f avg=%.5f I104=%.5f | dCos: single=%+.4f I104=%+.4f\n",
                name.c_str(), res.regime, res.conflict, res.u_align, res.t_oof,
                res.ho_err_persist, res.ho_err_single, res.ho_err_avg, res.ho_err_i104,
                res.ho_dcos_single, res.ho_dcos_i104);
    return res;
}

} // namespace

int main() {
    std::printf("=== Campaign 11 Wave 1D (I104 on REAL Qwen3-Embedding-0.6B Prose, 192 train / 48 held-out) ===\n");
    const std::string dir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";

    std::vector<ProseEvalResult> results;
    struct WSpec { const char* name; const char* p; const char* c; };
    WSpec specs[3] = {
        {"REAL_CONJ_PROSE", "conj_prev.bin", "conj_curr.bin"},
        {"REAL_LIN_PROSE",  "lin_prev.bin",  "lin_curr.bin"},
        {"REAL_SHUF_PROSE", "shuf_prev.bin", "shuf_curr.bin"}
    };
    for (int i = 0; i < 3; ++i) {
        std::vector<float> xp, xc;
        uint32_t np = 0, nc = 0;
        if (!load_bin_256(dir + specs[i].p, xp, np) || !load_bin_256(dir + specs[i].c, xc, nc) || np != nc) {
            std::fprintf(stderr, "Failed to load %s\n", specs[i].name);
            return 1;
        }
        results.push_back(run_prose_world(specs[i].name, xp, xc, np));
    }

    // Also run Isotropic Null control (N=240)
    {
        std::mt19937 rng(110499u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> xp(240 * D256), xc(240 * D256);
        for (int i = 0; i < 240; ++i) {
            for (int d = 0; d < D256; ++d) { xp[i * D256 + d] = nd(rng); xc[i * D256 + d] = nd(rng); }
            normalize_n(&xp[i * D256], D256);
            normalize_n(&xc[i * D256], D256);
        }
        results.push_back(run_prose_world("ISOTROPIC_NULL", xp, xc, 240));
    }

    std::ofstream jf("docs/campaign11_evidence/wave1d_real_prose_i104.json");
    jf << "{\n  \"experiment\": \"c11_wave1d_real_prose_i104\",\n  \"worlds\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"name\": \"" << r.name << "\", \"regime\": " << r.regime
           << ", \"conflict\": " << r.conflict << ", \"u_align\": " << r.u_align
           << ", \"t_oof\": " << r.t_oof
           << ", \"ho_err_persist\": " << r.ho_err_persist
           << ", \"ho_err_single\": " << r.ho_err_single
           << ", \"ho_err_avg\": " << r.ho_err_avg
           << ", \"ho_err_i104\": " << r.ho_err_i104
           << ", \"ho_dcos_single\": " << r.ho_dcos_single
           << ", \"ho_dcos_i104\": " << r.ho_dcos_i104 << "}"
           << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
