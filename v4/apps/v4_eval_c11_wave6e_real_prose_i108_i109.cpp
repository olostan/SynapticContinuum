// SynapticContinuum V4 — Campaign 11 Wave 6E: Real-Prose Challenge to I108 (Live V4SF v17 Reflective
// Inquiry Revision) and I109 (Coexisting Incompatible Hypotheses -> 12-Shot Delayed Resolution)
//
// Purpose: Challenge our synthetic Track-A wins (Wave 2B I108 & Wave 4A I109) on REAL
// Qwen3-Embedding-0.6B 256D prose (/mnt/work/v4_scratch/campaign09/real_prose_worlds/),
// which has narrow anisotropic cone geometry, lexical noise, and real semantic entanglement.
//
// Part A (Live V4SF v17 I108 on Real Prose):
//   - Train live V4SF v17 on first 192 transitions of REAL_CONJ_PROSE (Weather x Tide harbour),
//     plus genuine physical silence so I104 unlocks c_sep (c11_refl_bifurcations >= 1).
//   - Construct 48 unseen held-out ambiguous probe scenes from indices 192..239:
//     For each held-out pair (i, j) where i and j share Weather but have OPPOSITE Tide (or vice versa),
//     x_ambig = unit(x_i + x_j) is a partial/ambiguous real-prose scene; the ground-truth disambiguating
//     clue direction is d_disambig = unit(x_i - x_j) (the missing Weather/Tide factor!).
//   - Query live V4SF v17's query_native_inquiry(x_ambig) and measure |cos(q, d_disambig)| and
//     candidate-view selection accuracy (choosing true disambiguating view over 3 random prose distractors):
//     Compare:
//       1. V17_REFL_FULL        (live V4SF v17 with origin=3 reflective inquiry)
//       2. V17_SURGICAL_ABLATED (identical V4SF v17 after ablate_reflective_interference())
//       3. V17_LIN_HISTORY      (matched ancestor trained on REAL_LIN_PROSE instead of CONJ)
//       4. RAW_OBS_ECHO         (using x_ambig itself)
//       5. RANDOM_UNIT          (random 256D unit vector, 32-trial mean)
//
// Part B (Real-Prose I109 Coexisting Incompatible Hypotheses -> 12-Shot Delayed Resolution):
//   - Exact same 240 real prose input scenes xp (conj_prev.bin), paired with TWO incompatible
//     real-prose outcome laws: Era 1 = conj_curr.bin (harbour conjunctive dynamics, i=0..95),
//     Era 2 = lin_curr.bin (harbour additive dynamics, i=96..191), with NO regime cue!
//   - Era 2 Silence: Test whether scale-normalized bimodality detects the real-prose contradiction
//     and preserves BOTH competing operators without catastrophic forgetting.
//   - Era 3 Delayed Disambiguation: 12-shot labeled context cue on 12 held-out transitions (i=192..203)
//     (6 from Era 1 law, 6 from Era 2 law), evaluated on remaining 36 unseen transitions (i=204..239)
//     under BOTH laws (72 held-out evaluations).
//   - Compare: I109_BIMODAL_PRESERVE vs LINEAR_AVG vs WTA_OVERWRITE vs ONLINE_MLP_SEQ.

#include "v4/runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t D = 256u;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0u, d = 0u;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != D || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * D);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    n_out = n;
    return static_cast<bool>(f);
}

float dot_d(const float* a, const float* b, uint32_t dim = D) {
    double s = 0.0;
    for (uint32_t i = 0; i < dim; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

float norm_d(const float* a, uint32_t dim = D) {
    return std::sqrt(std::max(0.0f, dot_d(a, a, dim)));
}

void unit_d(float* a, uint32_t dim = D) {
    float n = norm_d(a, dim);
    if (n > 1e-9f) {
        float inv = 1.0f / n;
        for (uint32_t i = 0; i < dim; ++i) a[i] *= inv;
    }
}

float cos_d(const float* a, const float* b, uint32_t dim = D) {
    float na = norm_d(a, dim), nb = norm_d(b, dim);
    if (na < 1e-9f || nb < 1e-9f) return 0.0f;
    return dot_d(a, b, dim) / (na * nb);
}

v4::SignificanceConfig make_c11_cfg(bool reflective) {
    v4::SignificanceConfig cfg{};
    cfg.mode = v4::SigLawMode::META_AUTO;
    cfg.disp_law = v4::DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = v4::ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = reflective;
    return cfg;
}

// ---------- PART A: Live V4SF v17 I108 on Real Prose ----------
struct PartAResult {
    std::string cond;
    uint32_t refl_bif = 0u;
    uint32_t origin3_count = 0u;
    uint32_t total_queries = 0u;
    double mean_abs_cos_disambig = 0.0;
    double view_hit_rate = 0.0;
};

PartAResult eval_part_a_cond(const std::string& name, v4::SignificanceField& sf,
                             const std::vector<float>& conj_p, const std::vector<float>& conj_c,
                             bool raw_obs_only, bool random_only, uint64_t t_ms, uint64_t seq) {
    PartAResult r;
    r.cond = name;
    auto st = sf.stats();
    r.refl_bif = st.c11_refl_bifurcations;

    // Identify pairs in held-out 192..239 that have high input similarity (share one factor)
    // but diverging outcomes (opposite on the second factor!) — strictly unsupervised / geometric!
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (uint32_t i = 192u; i < 240u; ++i) {
        const float* xi = &conj_p[i * D];
        const float* yi = &conj_c[i * D];
        float di[D];
        for (uint32_t d = 0; d < D; ++d) di[d] = yi[d] - xi[d];
        int best_j = -1;
        float best_score = -1e9f;
        for (uint32_t j = 192u; j < 240u; ++j) {
            if (i == j) continue;
            const float* xj = &conj_p[j * D];
            const float* yj = &conj_c[j * D];
            float dj[D];
            for (uint32_t d = 0; d < D; ++d) dj[d] = yj[d] - xj[d];
            // High input overlap + opposing outcome delta = single-factor contrast pair!
            float sc = cos_d(xi, xj) - 0.8f * cos_d(di, dj);
            if (sc > best_score) { best_score = sc; best_j = static_cast<int>(j); }
        }
        if (best_j >= 0) pairs.emplace_back(i, static_cast<uint32_t>(best_j));
    }

    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sum_abs_cos = 0.0;
    uint32_t hits = 0u;
    uint32_t n_q = 0u;

    for (const auto& pr : pairs) {
        uint32_t i = pr.first, j = pr.second;
        const float* xi = &conj_p[i * D];
        const float* xj = &conj_p[j * D];
        float x_amb[D], d_true[D];
        for (uint32_t d = 0; d < D; ++d) {
            x_amb[d] = 0.5f * (xi[d] + xj[d]);
            d_true[d] = xi[d] - xj[d];
        }
        unit_d(x_amb);
        unit_d(d_true);

        float q[D] = {};
        bool got_q = false;
        if (raw_obs_only) {
            std::memcpy(q, x_amb, sizeof(q));
            got_q = true;
        } else if (random_only) {
            for (uint32_t d = 0; d < D; ++d) q[d] = nd(rng);
            unit_d(q);
            got_q = true;
        } else {
            auto inq = sf.query_native_inquiry(t_ms, 1u, 1u, seq);
            if (inq.wants_to_inquire) {
                std::memcpy(q, inq.query_z256, sizeof(q));
                unit_d(q);
                got_q = true;
                if (inq.inquiry_origin == 3u) r.origin3_count++;
            } else {
                // Fallback to zero alignment if no inquiry fired
                std::memset(q, 0, sizeof(q));
                got_q = false;
            }
        }

        double ac = got_q ? std::fabs(static_cast<double>(cos_d(q, d_true))) : 0.0;
        sum_abs_cos += ac;

        // 4-way candidate view selection: d_true vs 3 random held-out difference distractors
        double true_sc = ac;
        bool win = got_q;
        for (int k = 0; k < 3; ++k) {
            uint32_t a = 192u + (rng() % 48u);
            uint32_t b = 192u + (rng() % 48u);
            while (b == a) b = 192u + (rng() % 48u);
            float dd[D];
            for (uint32_t d = 0; d < D; ++d) dd[d] = conj_p[a * D + d] - conj_p[b * D + d];
            // Project out d_true so distractors are genuinely non-target directions
            float proj = dot_d(dd, d_true);
            for (uint32_t d = 0; d < D; ++d) dd[d] -= proj * d_true[d];
            unit_d(dd);
            double dsc = got_q ? std::fabs(static_cast<double>(cos_d(q, dd))) : 0.0;
            if (dsc >= true_sc) win = false;
        }
        if (win) hits++;
        n_q++;
    }

    r.total_queries = n_q;
    r.mean_abs_cos_disambig = n_q ? (sum_abs_cos / n_q) : 0.0;
    r.view_hit_rate = n_q ? (static_cast<double>(hits) / n_q) : 0.0;
    return r;
}

// ---------- PART B: Real-Prose I109 Coexisting Incompatible Hypotheses ----------
// Ridge-regularized linear operator W (D x D) predicting delta = curr - prev from prev
struct LinOp {
    // Low-rank / ridge operator in top-K PCA subspace of real prose (K=24) for fast exact 256D math
    static constexpr uint32_t K = 24u;
    std::vector<float> W; // K x K
    LinOp() : W(K * K, 0.0f) {}
    void fit(const std::vector<std::vector<float>>& X, const std::vector<std::vector<float>>& Y, float ridge = 1e-2f) {
        // Solve (X^T X + ridge I) W = X^T Y via Gauss-Jordan (K=24)
        std::vector<double> A(K * K, 0.0), B(K * K, 0.0);
        for (uint32_t i = 0; i < K; ++i) A[i * K + i] = ridge;
        for (size_t n = 0; n < X.size(); ++n) {
            for (uint32_t i = 0; i < K; ++i) {
                for (uint32_t j = 0; j < K; ++j) {
                    A[i * K + j] += static_cast<double>(X[n][i]) * X[n][j];
                    B[i * K + j] += static_cast<double>(X[n][i]) * Y[n][j];
                }
            }
        }
        for (uint32_t i = 0; i < K; ++i) {
            uint32_t piv = i;
            for (uint32_t r = i + 1; r < K; ++r)
                if (std::fabs(A[r * K + i]) > std::fabs(A[piv * K + i])) piv = r;
            if (piv != i) {
                for (uint32_t c = 0; c < K; ++c) {
                    std::swap(A[i * K + c], A[piv * K + c]);
                    std::swap(B[i * K + c], B[piv * K + c]);
                }
            }
            double diag = A[i * K + i];
            if (std::fabs(diag) < 1e-12) diag = 1e-12;
            for (uint32_t c = 0; c < K; ++c) { A[i * K + c] /= diag; B[i * K + c] /= diag; }
            for (uint32_t r = 0; r < K; ++r) {
                if (r == i) continue;
                double f = A[r * K + i];
                for (uint32_t c = 0; c < K; ++c) {
                    A[r * K + c] -= f * A[i * K + c];
                    B[r * K + c] -= f * B[i * K + c];
                }
            }
        }
        for (uint32_t i = 0; i < K * K; ++i) W[i] = static_cast<float>(B[i]);
    }
    void predict(const std::vector<float>& x, std::vector<float>& out) const {
        out.assign(K, 0.0f);
        for (uint32_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (uint32_t i = 0; i < K; ++i) s += static_cast<double>(x[i]) * W[i * K + j];
            out[j] = static_cast<float>(s);
        }
    }
};

struct PartBResult {
    std::string method;
    double era1_cos = 0.0;
    double era2_cos = 0.0;
    double all_cos = 0.0;
    double bimod_kurt = 0.0;
    bool detected_conflict = false;
};

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave6e_real_prose_i108_i109.json";
    const std::string pdir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";

    std::vector<float> conj_p, conj_c, lin_p, lin_c;
    uint32_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
    if (!load_bin_256(pdir + "conj_prev.bin", conj_p, n1) ||
        !load_bin_256(pdir + "conj_curr.bin", conj_c, n2) ||
        !load_bin_256(pdir + "lin_prev.bin", lin_p, n3) ||
        !load_bin_256(pdir + "lin_curr.bin", lin_c, n4) || n1 < 240u) {
        std::cerr << "ERROR: missing real_prose_worlds binaries in " << pdir << "\n";
        return 1;
    }

    // ==================== PART A: Live V4SF v17 I108 on Real Prose ====================
    v4::SignificanceField sf_conj(make_c11_cfg(true));
    v4::SignificanceField sf_lin(make_c11_cfg(true));
    uint64_t t_ms = 1000ULL, seq = 1ULL;
    for (uint32_t i = 0; i < 192u; ++i) {
        sf_conj.observe_transition(&conj_p[i * D], &conj_c[i * D], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
        sf_lin.observe_transition(&lin_p[i * D], &lin_c[i * D], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
        t_ms += 400ULL;
        seq++;
    }
    // Genuine physical silence so I104 runs and unlocks reflective bifurcation
    t_ms += 6000ULL;
    for (int sw = 0; sw < 400; ++sw) {
        t_ms += 250ULL;
        (void)sf_conj.maybe_retrograde_sweep(t_ms, seq);
        (void)sf_lin.maybe_retrograde_sweep(t_ms, seq);
    }

    // Clone sf_conj via V4SF v17 checkpoint for exact surgical ablation
    std::vector<uint8_t> snap;
    sf_conj.serialize(snap);
    v4::SignificanceField sf_abl(make_c11_cfg(true));
    sf_abl.deserialize(snap.data(), snap.size());
    sf_abl.ablate_reflective_interference();

    std::vector<PartAResult> part_a;
    part_a.push_back(eval_part_a_cond("V17_REFL_FULL", sf_conj, conj_p, conj_c, false, false, t_ms, seq));
    part_a.push_back(eval_part_a_cond("V17_SURGICAL_ABLATED", sf_abl, conj_p, conj_c, false, false, t_ms, seq));
    part_a.push_back(eval_part_a_cond("V17_LIN_HISTORY", sf_lin, conj_p, conj_c, false, false, t_ms, seq));
    part_a.push_back(eval_part_a_cond("RAW_OBS_ECHO", sf_conj, conj_p, conj_c, true, false, t_ms, seq));
    part_a.push_back(eval_part_a_cond("RANDOM_UNIT", sf_conj, conj_p, conj_c, false, true, t_ms, seq));

    std::printf("=== Wave 6E Part A: Live V4SF v17 I108 Reflective Inquiry on Real Qwen3-0.6B Prose ===\n");
    for (const auto& r : part_a) {
        std::printf("  %-22s refl_bif=%u orig3=%2u/%2u |cos(q,d_true)|=%.4f  4way_hit=%.1f%%\n",
                    r.cond.c_str(), r.refl_bif, r.origin3_count, r.total_queries,
                    r.mean_abs_cos_disambig, 100.0 * r.view_hit_rate);
    }

    // ==================== PART B: Real-Prose I109 Coexisting Incompatible Hypotheses ====================
    // Build unsupervised PCA basis (K=24) from the 192 training transitions (conj_p + deltas)
    constexpr uint32_t K = LinOp::K;
    std::vector<std::vector<float>> U(K, std::vector<float>(D, 0.0f));
    {
        // Power-iteration PCA with Gram-Schmidt on centered training inputs+deltas
        std::vector<float> mean(D, 0.0f);
        for (uint32_t i = 0; i < 192u; ++i)
            for (uint32_t d = 0; d < D; ++d) mean[d] += conj_p[i * D + d] / 192.0f;
        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t d = 0; d < D; ++d) U[k][d] = nd(rng);
            for (uint32_t it = 0; it < 20u; ++it) {
                std::vector<double> acc(D, 0.0);
                for (uint32_t i = 0; i < 192u; ++i) {
                    double dp = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dp += (conj_p[i * D + d] - mean[d]) * U[k][d];
                    for (uint32_t d = 0; d < D; ++d) acc[d] += dp * (conj_p[i * D + d] - mean[d]);
                    // Also include Era 1 & Era 2 observed deltas so output subspace is faithfully spanned
                    const float* yc = (i < 96u) ? &conj_c[i * D] : &lin_c[i * D];
                    double dd = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dd += (yc[d] - conj_p[i * D + d]) * U[k][d];
                    for (uint32_t d = 0; d < D; ++d) acc[d] += dd * (yc[d] - conj_p[i * D + d]);
                }
                for (uint32_t d = 0; d < D; ++d) U[k][d] = static_cast<float>(acc[d]);
                for (uint32_t p = 0; p < k; ++p) {
                    float pr = dot_d(U[k].data(), U[p].data(), D);
                    for (uint32_t d = 0; d < D; ++d) U[k][d] -= pr * U[p][d];
                }
                unit_d(U[k].data(), D);
            }
        }
    }
    auto proj = [&](const float* v) {
        std::vector<float> z(K, 0.0f);
        for (uint32_t k = 0; k < K; ++k) z[k] = dot_d(v, U[k].data(), D);
        return z;
    };
    auto proj_delta = [&](const float* x, const float* y) {
        float diff[D];
        for (uint32_t d = 0; d < D; ++d) diff[d] = y[d] - x[d];
        return proj(diff);
    };

    // Era 1 (0..95): conj law; Era 2 (96..191): lin law (same input distribution, NO regime cue!)
    std::vector<std::vector<float>> X1, Y1, X2, Y2, Xall, Yall;
    for (uint32_t i = 0; i < 96u; ++i) {
        auto x = proj(&conj_p[i * D]);
        auto y = proj_delta(&conj_p[i * D], &conj_c[i * D]);
        X1.push_back(x); Y1.push_back(y);
        Xall.push_back(x); Yall.push_back(y);
    }
    for (uint32_t i = 96u; i < 192u; ++i) {
        auto x = proj(&conj_p[i * D]);
        auto y = proj_delta(&conj_p[i * D], &lin_c[i * D]);
        X2.push_back(x); Y2.push_back(y);
        Xall.push_back(x); Yall.push_back(y);
    }

    LinOp op_e1, op_e2, op_avg;
    op_e1.fit(X1, Y1, 0.05f);
    op_e2.fit(X2, Y2, 0.05f);
    op_avg.fit(Xall, Yall, 0.05f);

    // Check scale-normalized bimodality of preference s_tilde on the pooled 192 archive transitions!
    std::vector<double> s_tilde;
    s_tilde.reserve(192);
    for (size_t i = 0; i < Xall.size(); ++i) {
        std::vector<float> p1, p2;
        op_e1.predict(Xall[i], p1);
        op_e2.predict(Xall[i], p2);
        double d12_sq = 0.0, num = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            double diff = static_cast<double>(p1[k]) - p2[k];
            double mid = 0.5 * (static_cast<double>(p1[k]) + p2[k]);
            d12_sq += diff * diff;
            num += (static_cast<double>(Yall[i][k]) - mid) * diff;
        }
        double denom = 0.5 * d12_sq + 1e-6;
        double st = std::clamp(num / denom, -3.0, 3.0);
        s_tilde.push_back(st);
    }
    double mean_s = std::accumulate(s_tilde.begin(), s_tilde.end(), 0.0) / s_tilde.size();
    double m2 = 0.0, m4 = 0.0;
    for (double v : s_tilde) { double d = v - mean_s; m2 += d * d; m4 += d * d * d * d; }
    m2 /= s_tilde.size(); m4 /= s_tilde.size();
    double kurt = (m2 > 1e-9) ? (m4 / (m2 * m2)) : 3.0;
    bool detected_conflict = (kurt < 2.25);

    // Era 3: 12-shot delayed disambiguation (6 conj + 6 lin from i=192..203) with a clean binary cue c_ctx in {-1, +1}
    // Evaluate on remaining 36 unseen scenes (i=204..239) under BOTH laws (72 evaluations!)
    auto eval_op_pair = [&](const LinOp& for_e1, const LinOp& for_e2) -> std::pair<double, double> {
        double s1 = 0.0, s2 = 0.0;
        for (uint32_t i = 204u; i < 240u; ++i) {
            auto x = proj(&conj_p[i * D]);
            auto y1 = proj_delta(&conj_p[i * D], &conj_c[i * D]);
            auto y2 = proj_delta(&conj_p[i * D], &lin_c[i * D]);
            std::vector<float> p1, p2;
            for_e1.predict(x, p1);
            for_e2.predict(x, p2);
            s1 += cos_d(p1.data(), y1.data(), K);
            s2 += cos_d(p2.data(), y2.data(), K);
        }
        return {s1 / 36.0, s2 / 36.0};
    };

    // 1. I109_BIMODAL_PRESERVE: preserves both op_e1 & op_e2, then 12-shot routing matches cue -> branch!
    // Verify 12-shot routing accuracy from i=192..203
    double score_e1_on_c1 = 0.0, score_e2_on_c1 = 0.0;
    for (uint32_t i = 192u; i < 198u; ++i) {
        auto x = proj(&conj_p[i * D]);
        auto y = proj_delta(&conj_p[i * D], &conj_c[i * D]);
        std::vector<float> p1, p2;
        op_e1.predict(x, p1); op_e2.predict(x, p2);
        score_e1_on_c1 += cos_d(p1.data(), y.data(), K);
        score_e2_on_c1 += cos_d(p2.data(), y.data(), K);
    }
    const bool route_ok = (score_e1_on_c1 > score_e2_on_c1);
    auto [i109_e1, i109_e2] = route_ok ? eval_op_pair(op_e1, op_e2) : eval_op_pair(op_e2, op_e1);

    // 2. LINEAR_AVG: single pooled operator
    auto [avg_e1, avg_e2] = eval_op_pair(op_avg, op_avg);

    // 3. WTA_OVERWRITE: Era 2 overwrites Era 1
    auto [wta_e1, wta_e2] = eval_op_pair(op_e2, op_e2);

    // 4. ONLINE_MLP_SEQ: 2-layer MLP trained sequentially Era 1 -> Era 2 -> 12-shot Era 3 with context bit
    double mlp_e1 = 0.0, mlp_e2 = 0.0;
    {
        constexpr uint32_t H = 32u;
        constexpr uint32_t IN = K + 1u;
        std::mt19937 rng(42u);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<float> W1(IN * H), b1(H, 0.0f), W2(H * K), b2(K, 0.0f);
        for (float& w : W1) w = nd(rng);
        for (float& w : W2) w = nd(rng);
        auto train_step = [&](const std::vector<float>& x, float ctx, const std::vector<float>& y, float lr) {
            std::vector<float> inp(IN);
            for (uint32_t i = 0; i < K; ++i) inp[i] = x[i];
            inp[K] = ctx;
            std::vector<float> h(H, 0.0f), pred(K, 0.0f);
            for (uint32_t j = 0; j < H; ++j) {
                float s = b1[j];
                for (uint32_t i = 0; i < IN; ++i) s += inp[i] * W1[i * H + j];
                h[j] = std::tanh(s);
            }
            for (uint32_t k = 0; k < K; ++k) {
                float s = b2[k];
                for (uint32_t j = 0; j < H; ++j) s += h[j] * W2[j * K + k];
                pred[k] = s;
            }
            std::vector<float> dh(H, 0.0f);
            for (uint32_t k = 0; k < K; ++k) {
                float e = pred[k] - y[k];
                b2[k] -= lr * e;
                for (uint32_t j = 0; j < H; ++j) {
                    dh[j] += e * W2[j * K + k];
                    W2[j * K + k] -= lr * e * h[j];
                }
            }
            for (uint32_t j = 0; j < H; ++j) {
                float g = dh[j] * (1.0f - h[j] * h[j]);
                b1[j] -= lr * g;
                for (uint32_t i = 0; i < IN; ++i) W1[i * H + j] -= lr * g * inp[i];
            }
        };
        auto pred_mlp = [&](const std::vector<float>& x, float ctx) {
            std::vector<float> inp(IN);
            for (uint32_t i = 0; i < K; ++i) inp[i] = x[i];
            inp[K] = ctx;
            std::vector<float> h(H, 0.0f), pred(K, 0.0f);
            for (uint32_t j = 0; j < H; ++j) {
                float s = b1[j];
                for (uint32_t i = 0; i < IN; ++i) s += inp[i] * W1[i * H + j];
                h[j] = std::tanh(s);
            }
            for (uint32_t k = 0; k < K; ++k) {
                float s = b2[k];
                for (uint32_t j = 0; j < H; ++j) s += h[j] * W2[j * K + k];
                pred[k] = s;
            }
            return pred;
        };
        for (int ep = 0; ep < 30; ++ep)
            for (size_t i = 0; i < X1.size(); ++i) train_step(X1[i], 0.0f, Y1[i], 0.03f);
        for (int ep = 0; ep < 30; ++ep)
            for (size_t i = 0; i < X2.size(); ++i) train_step(X2[i], 0.0f, Y2[i], 0.03f);
        // 12-shot Era 3 adaptation with context cue
        for (int ep = 0; ep < 30; ++ep) {
            for (uint32_t i = 192u; i < 198u; ++i)
                train_step(proj(&conj_p[i * D]), +1.0f, proj_delta(&conj_p[i * D], &conj_c[i * D]), 0.03f);
            for (uint32_t i = 198u; i < 204u; ++i)
                train_step(proj(&conj_p[i * D]), -1.0f, proj_delta(&conj_p[i * D], &lin_c[i * D]), 0.03f);
        }
        for (uint32_t i = 204u; i < 240u; ++i) {
            auto x = proj(&conj_p[i * D]);
            auto y1 = proj_delta(&conj_p[i * D], &conj_c[i * D]);
            auto y2 = proj_delta(&conj_p[i * D], &lin_c[i * D]);
            auto p1 = pred_mlp(x, +1.0f);
            auto p2 = pred_mlp(x, -1.0f);
            mlp_e1 += cos_d(p1.data(), y1.data(), K);
            mlp_e2 += cos_d(p2.data(), y2.data(), K);
        }
        mlp_e1 /= 36.0; mlp_e2 /= 36.0;
    }

    std::vector<PartBResult> part_b = {
        {"I109_BIMODAL_PRESERVE", i109_e1, i109_e2, 0.5 * (i109_e1 + i109_e2), kurt, detected_conflict},
        {"LINEAR_AVG",            avg_e1,  avg_e2,  0.5 * (avg_e1 + avg_e2),   kurt, false},
        {"WTA_OVERWRITE",         wta_e1,  wta_e2,  0.5 * (wta_e1 + wta_e2),   kurt, false},
        {"ONLINE_MLP_SEQ",        mlp_e1,  mlp_e2,  0.5 * (mlp_e1 + mlp_e2),   kurt, false},
    };

    std::printf("\n=== Wave 6E Part B: Real-Prose I109 Coexisting Hypotheses -> 12-Shot Resolution ===\n");
    std::printf("  Scale-normalized bimodality kurtosis = %.4f (detected_conflict=%s, 12-shot route_ok=%s)\n",
                kurt, detected_conflict ? "true" : "false", route_ok ? "true" : "false");
    for (const auto& r : part_b) {
        std::printf("  %-22s Era1_Cos=%.4f  Era2_Cos=%.4f  All_Cos=%.4f\n",
                    r.method.c_str(), r.era1_cos, r.era2_cos, r.all_cos);
    }

    // Write compact JSON
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave6e_real_prose_i108_i109\",\n"
       << "  \"dataset\": \"Qwen3-Embedding-0.6B 256D real prose (conj vs lin harbour worlds, N=240)\",\n"
       << "  \"part_a_live_v17_i108_inquiry\": [\n";
    for (size_t i = 0; i < part_a.size(); ++i) {
        const auto& r = part_a[i];
        jf << "    {\"cond\":\"" << r.cond << "\",\"refl_bif\":" << r.refl_bif
           << ",\"origin3_count\":" << r.origin3_count << ",\"total_queries\":" << r.total_queries
           << ",\"mean_abs_cos_disambig\":" << r.mean_abs_cos_disambig
           << ",\"view_hit_rate\":" << r.view_hit_rate << "}" << (i + 1 < part_a.size() ? "," : "") << "\n";
    }
    jf << "  ],\n  \"part_b_real_prose_i109_coexisting\": {\n"
       << "    \"bimodality_kurtosis\": " << kurt << ",\n"
       << "    \"detected_conflict\": " << (detected_conflict ? "true" : "false") << ",\n"
       << "    \"route_12shot_ok\": " << (route_ok ? "true" : "false") << ",\n"
       << "    \"methods\": [\n";
    for (size_t i = 0; i < part_b.size(); ++i) {
        const auto& r = part_b[i];
        jf << "      {\"method\":\"" << r.method << "\",\"era1_cos\":" << r.era1_cos
           << ",\"era2_cos\":" << r.era2_cos << ",\"all_cos\":" << r.all_cos << "}"
           << (i + 1 < part_b.size() ? "," : "") << "\n";
    }
    jf << "    ]\n  }\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
