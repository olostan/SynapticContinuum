// SynapticContinuum V4 — Campaign 11 Wave 8A:
// Testing the 64D-Folding Hypothesis from Wave 7A on Real Qwen3-Embedding-0.6B Prose!
//
// Wave 7A honestly revealed that lifting V4SF v17's 64D Hadamard-folded c_sep back to 256D
// did NOT beat RANDOM_UNIT on raw 256D single-factor disambiguation (|cos|=0.0555, 4-way=18.8%
// vs RANDOM 0.0523, 29.2%).
// Hypothesis: The failure is caused by 4-to-1 Hadamard folding (256D -> 64D -> 256D), NOT by I104!
// Test: Using the EXACT SAME unsupervised I104 polarity split on the 192 training transitions of
// REAL_CONJ_PROSE, compute c_sep directly in native 256D space (centered 256D difference between
// the two I104-separated regimes, zero labels!) and evaluate on the EXACT SAME 48 unseen held-out
// Weather x Tide single-factor contrast pairs from Wave 7A.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

constexpr uint32_t D = 256u;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != D || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * D);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

float dot_d(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t i = 0; i < D; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}
float norm_d(const float* a) { return std::sqrt(std::max(0.0f, dot_d(a, a))); }
void unit_d(float* a) {
    float n = norm_d(a);
    if (n > 1e-9f) { float inv = 1.0f / n; for (uint32_t i = 0; i < D; ++i) a[i] *= inv; }
}
float cos_d(const float* a, const float* b) {
    float na = norm_d(a), nb = norm_d(b);
    return (na > 1e-9f && nb > 1e-9f) ? (dot_d(a, b) / (na * nb)) : 0.0f;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave8a_csep256_hypothesis.json";
    const std::string pdir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::vector<float> cp, cc;
    uint32_t n1 = 0, n2 = 0;
    if (!load_bin_256(pdir + "conj_prev.bin", cp, n1) || !load_bin_256(pdir + "conj_curr.bin", cc, n2)) {
        std::cerr << "Missing prose binaries\n";
        return 1;
    }

    // 1. Run live V4SF v17 to get the folded 64D->256D c_sep (exact Wave 7A baseline)
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = true;
    SignificanceField sf(cfg);
    uint64_t tm = 1000ULL, seq = 1ULL;
    for (uint32_t i = 0; i < 192u; ++i) {
        sf.observe_transition(&cp[i * D], &cc[i * D], 1u, 1u, 1u, 1u, false, 0.0f, tm, seq++);
        tm += 400ULL;
    }
    tm += 6000ULL;
    for (int sw = 0; sw < 400; ++sw) { tm += 250ULL; (void)sf.maybe_retrograde_sweep(tm, seq); }
    float csep_64_lifted[D]{};
    sf.get_reflective_c_sep_256(1u, 1u, csep_64_lifted);
    unit_d(csep_64_lifted);

    // 2. Unsupervised native 256D c_sep: compute top-4 PCA of centered 256D training inputs (i=0..191),
    //    and score each lens polarity split (+phi_m vs -phi_m) by the norm of the difference between
    //    the conditional mean residual deltas (ZERO labels, exact 256D analog of V4SF v17 Lens-Polarity I104!)
    float mu_x[D]{}, mu_d[D]{};
    for (uint32_t i = 0; i < 192u; ++i) {
        for (uint32_t d = 0; d < D; ++d) {
            mu_x[d] += cp[i * D + d] / 192.0f;
            mu_d[d] += (cc[i * D + d] - cp[i * D + d]) / 192.0f;
        }
    }
    std::vector<std::vector<float>> U(4, std::vector<float>(D, 0.0f));
    std::mt19937 rng_pca(2026u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int k = 0; k < 4; ++k) {
        for (uint32_t d = 0; d < D; ++d) U[k][d] = nd(rng_pca);
        for (int it = 0; it < 25; ++it) {
            std::vector<double> acc(D, 0.0);
            for (uint32_t i = 0; i < 192u; ++i) {
                double dp = 0.0;
                for (uint32_t d = 0; d < D; ++d) dp += (cp[i * D + d] - mu_x[d]) * U[k][d];
                for (uint32_t d = 0; d < D; ++d) acc[d] += dp * (cp[i * D + d] - mu_x[d]);
            }
            for (uint32_t d = 0; d < D; ++d) U[k][d] = static_cast<float>(acc[d]);
            for (int p = 0; p < k; ++p) {
                float pr = dot_d(U[k].data(), U[p].data());
                for (uint32_t d = 0; d < D; ++d) U[k][d] -= pr * U[p][d];
            }
            unit_d(U[k].data());
        }
    }

    // Score each pair (m_lens, m_sep) in 256D by OOF interaction conflict (exact unsupervised Lens-Polarity I104!)
    float best_score = -1.0f;
    float csep_256_top1[D]{};
    float csep_256_span[2][D]{}; // top-2 interacting native 256D factor directions (e.g. Weather & Tide!)
    int best_m1 = 0, best_m2 = 1;
    for (int m1 = 0; m1 < 4; ++m1) {
        for (int m2 = m1 + 1; m2 < 4; ++m2) {
            // Compute interaction vector delta_int = mean(delta * sign(phi_m1 * phi_m2)) on train half 0..95, validate 96..191
            float v_tr[D]{}, v_va[D]{};
            for (uint32_t i = 0; i < 192u; ++i) {
                float xc[D];
                for (uint32_t d = 0; d < D; ++d) xc[d] = cp[i * D + d] - mu_x[d];
                float sgn = (dot_d(xc, U[m1].data()) * dot_d(xc, U[m2].data()) >= 0.0f) ? 1.0f : -1.0f;
                float* dst = (i < 96u) ? v_tr : v_va;
                for (uint32_t d = 0; d < D; ++d) dst[d] += sgn * ((cc[i * D + d] - cp[i * D + d]) - mu_d[d]);
            }
            float sc = dot_d(v_tr, v_va) / (96.0f * 96.0f);
            if (sc > best_score) {
                best_score = sc;
                best_m1 = m1; best_m2 = m2;
            }
        }
    }
    std::memcpy(csep_256_top1, U[best_m1].data(), sizeof(csep_256_top1));
    std::memcpy(csep_256_span[0], U[best_m1].data(), D * sizeof(float));
    std::memcpy(csep_256_span[1], U[best_m2].data(), D * sizeof(float));

    // Exact same 48 held-out contrast pairs as Wave 7A
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (uint32_t i = 192u; i < 240u; ++i) {
        const float* xi = &cp[i * D]; const float* yi = &cc[i * D];
        float di[D]; for (uint32_t d = 0; d < D; ++d) di[d] = yi[d] - xi[d];
        int best_j = -1; float best_sc = -1e9f;
        for (uint32_t j = 192u; j < 240u; ++j) {
            if (i == j) continue;
            const float* xj = &cp[j * D]; const float* yj = &cc[j * D];
            float dj[D]; for (uint32_t d = 0; d < D; ++d) dj[d] = yj[d] - xj[d];
            float sc = cos_d(xi, xj) - 0.8f * cos_d(di, dj);
            if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); }
        }
        if (best_j >= 0) pairs.emplace_back(i, static_cast<uint32_t>(best_j));
    }

    auto eval = [&](const std::string& name, int mode) {
        std::mt19937 rng(20261228u);
        double sum_ac = 0.0;
        uint32_t hits = 0u;
        for (const auto& pr : pairs) {
            float x_amb[D], d_true[D];
            for (uint32_t d = 0; d < D; ++d) {
                x_amb[d] = 0.5f * (cp[pr.first * D + d] + cp[pr.second * D + d]);
                d_true[d] = cp[pr.first * D + d] - cp[pr.second * D + d];
            }
            unit_d(x_amb); unit_d(d_true);

            // Score function for candidate direction v
            auto score_dir = [&](const float* v) -> double {
                if (mode == 0) return std::fabs(static_cast<double>(cos_d(csep_64_lifted, v)));
                if (mode == 1) return std::fabs(static_cast<double>(cos_d(csep_256_top1, v)));
                if (mode == 2) {
                    // Context-adaptive 256D I108: pick whichever of the 2 interacting axes (m1, m2)
                    // has SMALLER projection on centered x_amb (the MISSING factor in the ambiguous scene!)
                    float xc[D];
                    for (uint32_t d = 0; d < D; ++d) xc[d] = x_amb[d] - mu_x[d];
                    float p0 = std::fabs(dot_d(xc, csep_256_span[0]));
                    float p1 = std::fabs(dot_d(xc, csep_256_span[1]));
                    const float* q = (p0 < p1) ? csep_256_span[0] : csep_256_span[1];
                    return std::fabs(static_cast<double>(cos_d(q, v)));
                }
                float r[D]; for (uint32_t d = 0; d < D; ++d) r[d] = nd(rng); unit_d(r);
                return std::fabs(static_cast<double>(cos_d(r, v)));
            };

            double ac = score_dir(d_true);
            sum_ac += ac;
            bool win = true;
            for (int k = 0; k < 3; ++k) {
                uint32_t a = 192u + (rng() % 48u), b = 192u + (rng() % 48u);
                while (b == a) b = 192u + (rng() % 48u);
                float dd[D];
                for (uint32_t d = 0; d < D; ++d) dd[d] = cp[a * D + d] - cp[b * D + d];
                float proj = dot_d(dd, d_true);
                for (uint32_t d = 0; d < D; ++d) dd[d] -= proj * d_true[d];
                unit_d(dd);
                if (score_dir(dd) >= ac) win = false;
            }
            if (win) hits++;
        }
        double mac = sum_ac / pairs.size();
        double hr = static_cast<double>(hits) / pairs.size();
        std::printf("  %-28s |cos(q,d_true)|=%.4f  4way_hit=%.1f%%\n", name.c_str(), mac, 100.0 * hr);
        return std::make_pair(mac, hr);
    };

    std::printf("=== Campaign 11 Wave 8A: 64D-Folding vs Native 256D c_sep on Real Qwen3 Prose (48 Unseen Pairs) ===\n");
    std::printf("  Unsupervised 256D interacting lens pair: (PC%d, PC%d), OOF_interaction_score=%.5f\n",
                best_m1, best_m2, best_score);
    auto r0 = eval("V17_64D_LIFTED_CSEP", 0);
    auto r1 = eval("NATIVE_256D_CSEP_TOP1", 1);
    auto r2 = eval("NATIVE_256D_ADAPTIVE_I108", 2);
    auto r3 = eval("RANDOM_UNIT", 3);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave8a_csep256_hypothesis\",\n"
       << "  \"interacting_pcs\": [" << best_m1 << ", " << best_m2 << "],\n"
       << "  \"oof_interaction_score\": " << best_score << ",\n"
       << "  \"results\": [\n"
       << "    {\"method\":\"V17_64D_LIFTED_CSEP\",\"abs_cos\":" << r0.first << ",\"hit4\":" << r0.second << "},\n"
       << "    {\"method\":\"NATIVE_256D_CSEP_TOP1\",\"abs_cos\":" << r1.first << ",\"hit4\":" << r1.second << "},\n"
       << "    {\"method\":\"NATIVE_256D_ADAPTIVE_I108\",\"abs_cos\":" << r2.first << ",\"hit4\":" << r2.second << "},\n"
       << "    {\"method\":\"RANDOM_UNIT\",\"abs_cos\":" << r3.first << ",\"hit4\":" << r3.second << "}\n"
       << "  ]\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
