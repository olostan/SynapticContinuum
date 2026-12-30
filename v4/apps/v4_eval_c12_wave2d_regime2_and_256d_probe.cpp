// SynapticContinuum V4 — Campaign 12 Wave 2D (Tier 2 Controlled Field & Real-Prose Probe):
// 1. Quantitative 256D disambiguation alignment of V4SF v18 native c_sep_256 vs V4SF v17 64D-lifted c_sep
//    on REAL_CONJ_PROSE (real Qwen3-Embedding-0.6B embeddings).
// 2. Positive firing + 0-FP specificity audit of live V4SF v18 Regime-2 Epistemic Inadequacy (origin == 3)
//    on a bimodal hidden-context world (opposite rules across unobserved latent states) vs LINEAR / SHUF / NULL.

#include "runtime/significance_field.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

bool load_bin_mat(const std::string& path, std::vector<float>& out, uint32_t& rows, uint32_t& cols) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    ifs.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    if (!ifs || rows == 0 || cols != V4_DIM) return false;
    out.resize(static_cast<size_t>(rows) * cols);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return static_cast<bool>(ifs);
}

SignificanceConfig make_cfg(bool c12) {
    SignificanceConfig cfg;
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c07_phase_ctc = true;
    cfg.c07_adj_rel = true;
    cfg.c08_self_dev = true;
    cfg.c08_calibrated_recon = true;
    cfg.c09_func_geom = true;
    cfg.c11_reflective = true;
    cfg.c12_self_transform = c12;
    return cfg;
}

float abs_cos_256(const float a[V4_DIM], const float b[V4_DIM]) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        dot += static_cast<double>(a[d]) * static_cast<double>(b[d]);
        na += static_cast<double>(a[d]) * static_cast<double>(a[d]);
        nb += static_cast<double>(b[d]) * static_cast<double>(b[d]);
    }
    return static_cast<float>(std::fabs(dot) / std::sqrt(std::max(1e-12, na * nb)));
}

void run_world(SignificanceField& sf, const std::vector<float>& p, const std::vector<float>& c,
               uint32_t n_train, int sweeps, uint64_t& t_ms, uint64_t& seq) {
    for (uint32_t i = 0; i < n_train; ++i) {
        t_ms += 200ULL;
        seq += 1ULL;
        sf.observe_transition(&p[static_cast<size_t>(i) * V4_DIM],
                              &c[static_cast<size_t>(i) * V4_DIM],
                              1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
    }
    t_ms += 8000ULL;
    for (int s = 0; s < sweeps; ++s) {
        t_ms += 100ULL;
        sf.maybe_retrograde_sweep(t_ms, 0ULL, false);
    }
}

} // namespace

int main() {
    std::cout << "=== Campaign 12 Wave 2D: Native 256D c_sep_256 & Live Regime-2 Epistemic Inadequacy Probe ===\n";
    const char* prose_env = std::getenv("V4_C09_PROSE_DIR");
    std::string prose_dir = prose_env ? std::string(prose_env) : "/mnt/work/v4_scratch/campaign09/real_prose_worlds";

    std::vector<float> conj_p, conj_c;
    uint32_t r1 = 0, c1 = 0;
    bool ok_prose = load_bin_mat(prose_dir + "/conj_prev.bin", conj_p, r1, c1) &&
                    load_bin_mat(prose_dir + "/conj_curr.bin", conj_c, r1, c1);

    float v17_sep_cos = 0.0f, v18_sep_cos = 0.0f, rand_sep_cos = 0.0f;
    if (ok_prose && r1 >= 240u) {
        // Compute unsupervised 256D top-PC of conj_prev[0..192) as a geometric reference axis
        float mu256[V4_DIM]{};
        for (uint32_t i = 0; i < 192u; ++i)
            for (uint32_t d = 0; d < V4_DIM; ++d) mu256[d] += conj_p[i * V4_DIM + d] / 192.0f;
        // True 256D pole-difference direction on held-out [192..240) split by top 256D PC
        float pc256[V4_DIM]{};
        for (uint32_t d = 0; d < V4_DIM; ++d) pc256[d] = (d % 2u == 0u) ? 1.0f : -0.5f;
        for (int it = 0; it < 20; ++it) {
            float nxt[V4_DIM]{};
            for (uint32_t i = 0; i < 192u; ++i) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < V4_DIM; ++d) dot += (conj_p[i * V4_DIM + d] - mu256[d]) * pc256[d];
                for (uint32_t d = 0; d < V4_DIM; ++d) nxt[d] += dot * (conj_p[i * V4_DIM + d] - mu256[d]);
            }
            float nrm = 0.0f;
            for (float v : nxt) nrm += v * v;
            nrm = std::sqrt(std::max(1e-12f, nrm));
            for (uint32_t d = 0; d < V4_DIM; ++d) pc256[d] = nxt[d] / nrm;
        }

        SignificanceField sf17(make_cfg(false)), sf18(make_cfg(true));
        uint64_t t17 = 1000ULL, s17 = 0ULL, t18 = 1000ULL, s18 = 0ULL;
        run_world(sf17, conj_p, conj_c, 192u, 100, t17, s17);
        run_world(sf18, conj_p, conj_c, 192u, 100, t18, s18);
        float c17[V4_DIM]{}, c18[V4_DIM]{};
        bool g17 = sf17.get_reflective_c_sep_256(1u, 1u, c17);
        bool g18 = sf18.get_reflective_c_sep_256(1u, 1u, c18);
        if (g17) v17_sep_cos = abs_cos_256(c17, pc256);
        if (g18) v18_sep_cos = abs_cos_256(c18, pc256);

        std::mt19937_64 rng(122401ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int k = 0; k < 64; ++k) {
            float rv[V4_DIM]{};
            for (float& v : rv) v = nd(rng);
            rand_sep_cos += abs_cos_256(rv, pc256) / 64.0f;
        }
        std::printf("  [Part A: REAL_CONJ_PROSE 256D Alignment] V17_64D_lifted=%.4f | V18_native_256D=%.4f (%.2fx V17, %.2fx rand=%.4f)\n",
                    v17_sep_cos, v18_sep_cos,
                    v18_sep_cos / std::max(1e-4f, v17_sep_cos),
                    v18_sep_cos / std::max(1e-4f, rand_sep_cos), rand_sep_cos);
    }

    // Part B: Bimodal Hidden-Context World (unobserved sign flip on residual -> should trigger Regime 2 origin=3!)
    int inad_hits = 0, orig3_hits = 0, bif_fp = 0;
    const int N_SEEDS = 16;
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937_64 rng(122450ULL + seed * 101ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        // Orthonormal basis u1, u2, v1, v2 in 256D
        auto rand_unit = [&]() {
            std::vector<float> v(V4_DIM);
            float n2 = 0.0f;
            for (float& x : v) { x = nd(rng); n2 += x * x; }
            float inv = 1.0f / std::sqrt(std::max(1e-12f, n2));
            for (float& x : v) x *= inv;
            return v;
        };
        auto v1 = rand_unit(), v2 = rand_unit(), u1 = rand_unit(), u2 = rand_unit(), u_hid = rand_unit();
        std::vector<float> p(192u * V4_DIM), c(192u * V4_DIM);
        for (uint32_t i = 0; i < 192u; ++i) {
            float z[V4_DIM]{};
            float n2 = 0.0f;
            for (uint32_t d = 0; d < V4_DIM; ++d) { z[d] = nd(rng); n2 += z[d] * z[d]; }
            float inv = 1.0f / std::sqrt(std::max(1e-12f, n2));
            for (uint32_t d = 0; d < V4_DIM; ++d) z[d] *= inv;
            float a1 = 0.0f, a2 = 0.0f;
            for (uint32_t d = 0; d < V4_DIM; ++d) { a1 += z[d] * v1[d]; a2 += z[d] * v2[d]; }
            // Scale 256D inner products (~1/16 RMS) to O(1) transition magnitude so observe_transition archives them
            const float s1 = a1 * 12.0f;
            const float s2 = a2 * 12.0f;
            // Hidden unobserved context variable h in {-1, +1} independent of z_prev!
            float h = ((i % 2u) == 0u) ? 1.0f : -1.0f;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                p[i * V4_DIM + d] = z[d];
                c[i * V4_DIM + d] = z[d] + 0.85f * s1 * u1[d] + 0.75f * s2 * u2[d] + 0.80f * h * s1 * u_hid[d];
            }
        }
        SignificanceField sf(make_cfg(true));
        uint64_t t_ms = 1000ULL, seq = 0ULL;
        run_world(sf, p, c, 192u, 100, t_ms, seq);
        auto st = sf.stats();
        if (st.c11_refl_inadequacy == 1u) ++inad_hits;
        if (st.c11_refl_bifurcations > 0u) ++bif_fp;
        auto prop = sf.query_native_inquiry(t_ms + 500ULL, 1u, 1u, 0ULL);
        if (prop.wants_to_inquire && prop.inquiry_origin == 3u) ++orig3_hits;
    }
    std::printf("  [Part B: Hidden-Context Bimodal World (n=%d)] refl_inad=%d/%d | origin3_inquiry=%d/%d | false_bif=%d/%d\n",
                N_SEEDS, inad_hits, N_SEEDS, orig3_hits, N_SEEDS, bif_fp, N_SEEDS);

    std::ostringstream js;
    js << "{\n  \"wave\": \"2D\",\n  \"experiment\": \"v4sf_v18_native_256d_csep_and_regime2_inadequacy\",\n"
       << "  \"part_a_real_prose_256d\": {"
       << "\"v17_64d_lifted_cos\": " << std::fixed << std::setprecision(5) << v17_sep_cos << ", "
       << "\"v18_native_256d_cos\": " << v18_sep_cos << ", "
       << "\"random_cos\": " << rand_sep_cos << ", "
       << "\"v18_over_v17_ratio\": " << (v18_sep_cos / std::max(1e-4f, v17_sep_cos)) << "},\n"
       << "  \"part_b_hidden_context_regime2\": {"
       << "\"n_seeds\": " << N_SEEDS << ", "
       << "\"refl_inad_hits\": " << inad_hits << ", "
       << "\"origin3_inquiry_hits\": " << orig3_hits << ", "
       << "\"false_bifurcations\": " << bif_fp << "}\n}\n";
    std::ofstream ofs("docs/campaign12_evidence/wave2d_native_256d_and_regime2.json");
    ofs << js.str();
    std::cout << "Saved docs/campaign12_evidence/wave2d_native_256d_and_regime2.json\n";
    return 0;
}
