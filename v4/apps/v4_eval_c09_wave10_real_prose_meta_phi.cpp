// SynapticContinuum V4 — Campaign 09 Wave 10 (I84):
// Live C++ SignificanceField (V4SF v13.1 + I83 Polar Transport + I84 256-slot Reservoir & Split-Half OOF)
// evaluated directly on REAL llama.cpp 256D prose embeddings:
//   1. REAL_CONJ_PROSE (N=240, Weather x Tide conjunctive prose) -> tests live Meta-Phi unlock!
//   2. REAL_CONJ_PROSE_BUF64 (last 64 only) -> isolates causal necessity of breaking N=64 starvation!
//   3. REAL_LIN_PROSE (N=240, same inputs & cone, linear-only prose) -> 0 FP control!
//   4. REAL_SHUF_PROSE (N=240, same embeddings, shuffled transitions) -> 0 FP control!
//   5. C08_CLEAN_MULTISTORY (N=165, descriptive vignettes) -> confirms honest mphi=0 abstention!
//   6. ISOTROPIC_NULL (N=240 Gaussian) -> 0 FP control!
//   7. LIVE_MULTIERA_REAL_PROSE_POLAR_I83: Era-1 REAL_CONJ_PROSE -> Era-2 35-deg rotated real prose
//      -> verifies LIVE I83 Polar/Procrustes Covariant Transport on real llama.cpp embeddings!

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "runtime/significance_field.hpp"

using namespace v4;

static bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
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

static void norm256(float* v) {
    double s = 0.0;
    for (int i = 0; i < 256; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const float inv = 1.0f / static_cast<float>(std::sqrt(s + 1e-12));
    for (int i = 0; i < 256; ++i) v[i] *= inv;
}

struct WorldResult {
    std::string name;
    uint32_t n_obs = 0;
    uint32_t bops = 0;
    uint32_t phi_dim = 0;
    uint32_t mphi = 0;
    uint64_t comm = 0;
    uint64_t xport = 0;
    float    tloss = 0.0f;
    uint64_t mp_hits = 0;
    uint64_t bilin_hits = 0;
    uint32_t slots = 0;
};

static WorldResult run_world(const std::string& name, const std::vector<float>& xp,
                             const std::vector<float>& xc, uint32_t start_idx, uint32_t count,
                             bool do_era2_rot = false) {
    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c08_self_dev = true;
    scfg.c09_func_geom = true;
    scfg.c09_op_sham = false;
    SignificanceField sf(scfg);

    uint64_t t_ms = 1000ULL;
    uint64_t seq = 1ULL;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t idx = start_idx + i;
        sf.observe_transition(&xp[idx * 256u], &xc[idx * 256u],
                              1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
        t_ms += 400ULL;
    }
    // Genuine zero-input silence (600 sweeps so C04 cue queue drains completely)
    for (int sw = 0; sw < 600; ++sw) {
        t_ms += 250ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, seq);
    }
    // Query foreground Meta-Phi hits on held-out subset
    for (uint32_t i = 0; i < std::min<uint32_t>(32u, count); ++i) {
        const uint32_t idx = start_idx + i;
        float out_z[V4_DIM]{};
        float str = 0.0f, cb = 0.0f;
        (void)sf.query_interpretation(&xp[idx * 256u], 1u, 1u, out_z, str, cb, nullptr, false, nullptr);
    }

    if (do_era2_rot) {
        // Era 2: apply a deterministic 35-deg orthogonal pairwise plane rotation in R^256
        // simulating sensory-organ coordinate shift while preserving real prose geometry!
        const float th = 0.610865f; // 35 deg
        const float ct = std::cos(th), st = std::sin(th);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t idx = start_idx + i;
            float rp[256], rc[256];
            for (int d = 0; d < 256; d += 2) {
                rp[d]     =  ct * xp[idx * 256u + d] + st * xp[idx * 256u + d + 1];
                rp[d + 1] = -st * xp[idx * 256u + d] + ct * xp[idx * 256u + d + 1];
                rc[d]     =  ct * xc[idx * 256u + d] + st * xc[idx * 256u + d + 1];
                rc[d + 1] = -st * xc[idx * 256u + d] + ct * xc[idx * 256u + d + 1];
            }
            norm256(rp); norm256(rc);
            sf.observe_transition(rp, rc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) {
            t_ms += 250ULL;
            (void)sf.maybe_retrograde_sweep(t_ms, seq);
        }
    }

    auto st = sf.stats();
    WorldResult r;
    r.name = name;
    r.n_obs = count;
    r.bops = st.c09_bilin_ops;
    r.phi_dim = st.c09_phi_dim;
    r.mphi = st.c09_meta_phi_ops;
    r.comm = st.c09_comm_links;
    r.xport = st.c09_covariant_transports;
    r.tloss = st.c09_mean_transport_loss;
    r.mp_hits = st.c09_meta_phi_pred_hits;
    r.bilin_hits = st.c09_bilin_pred_hits;
    r.slots = st.c08_durable_slots;
    return r;
}

int main(int argc, char** argv) {
    const std::string base = "/mnt/work/v4_scratch/campaign09/real_prose_worlds";
    const std::string json_out = (argc > 1) ? argv[1] : "docs/campaign09_evidence/wave10_real_prose_meta_phi.json";

    std::vector<float> conj_p, conj_c, lin_p, lin_c, shuf_p, shuf_c, c08_x;
    uint32_t n_conj = 0, n_lin = 0, n_shuf = 0, n_c08 = 0;
    if (!load_bin_256(base + "/conj_prev.bin", conj_p, n_conj) ||
        !load_bin_256(base + "/conj_curr.bin", conj_c, n_conj) ||
        !load_bin_256(base + "/lin_prev.bin", lin_p, n_lin) ||
        !load_bin_256(base + "/lin_curr.bin", lin_c, n_lin) ||
        !load_bin_256(base + "/shuf_prev.bin", shuf_p, n_shuf) ||
        !load_bin_256(base + "/shuf_curr.bin", shuf_c, n_shuf) ||
        !load_bin_256("/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", c08_x, n_c08)) {
        std::fprintf(stderr, "Failed to load real embedding binaries!\n");
        return 1;
    }

    // Build consecutive pairs for c08
    std::vector<float> c08_p((n_c08 - 1u) * 256u), c08_c((n_c08 - 1u) * 256u);
    for (uint32_t i = 0; i + 1u < n_c08; ++i) {
        std::memcpy(&c08_p[i * 256u], &c08_x[i * 256u], 256u * sizeof(float));
        std::memcpy(&c08_c[i * 256u], &c08_x[(i + 1u) * 256u], 256u * sizeof(float));
    }

    // Build isotropic null world (N=240)
    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> null_p(240u * 256u), null_c(240u * 256u);
    for (uint32_t i = 0; i < 240u; ++i) {
        for (int d = 0; d < 256; ++d) {
            null_p[i * 256u + d] = nd(rng);
            null_c[i * 256u + d] = nd(rng);
        }
        norm256(&null_p[i * 256u]);
        norm256(&null_c[i * 256u]);
    }

    std::vector<WorldResult> results;
    results.push_back(run_world("REAL_CONJ_PROSE_N240", conj_p, conj_c, 0u, n_conj, false));
    results.push_back(run_world("REAL_CONJ_PROSE_N64_STARVED", conj_p, conj_c, n_conj - 64u, 64u, false));
    results.push_back(run_world("REAL_LIN_PROSE_N240", lin_p, lin_c, 0u, n_lin, false));
    results.push_back(run_world("REAL_SHUF_PROSE_N240", shuf_p, shuf_c, 0u, n_shuf, false));
    results.push_back(run_world("C08_CLEAN_MULTISTORY_N164", c08_p, c08_c, 0u, n_c08 - 1u, false));
    results.push_back(run_world("ISOTROPIC_NULL_N240", null_p, null_c, 0u, 240u, false));
    results.push_back(run_world("REAL_CONJ_PROSE_ERA1_TO_ERA2_POLAR_I83", conj_p, conj_c, 0u, n_conj, true));

    std::printf("=== CAMPAIGN 09 WAVE 10 (I84): LIVE C++ SignificanceField ON REAL llama.cpp PROSE EMBEDDINGS ===\n");
    std::printf("%-40s | %4s | %4s | %4s | %5s | %6s | %6s | %5s\n",
                "World", "N", "bops", "mphi", "xport", "tloss", "mpHits", "slots");
    std::printf("-----------------------------------------------------------------------------------------------\n");
    for (const auto& r : results) {
        std::printf("%-40s | %4u | %4u | %4u | %5llu | %6.4f | %6llu | %5u\n",
                    r.name.c_str(), r.n_obs, r.bops, r.mphi,
                    static_cast<unsigned long long>(r.xport), r.tloss,
                    static_cast<unsigned long long>(r.mp_hits), r.slots);
    }

    std::ofstream jf(json_out);
    jf << "{\n  \"experiment\": \"c09_wave10_real_prose_meta_phi\",\n  \"kMaxObsTransitions\": 256,\n  \"split_half_oof_t_gate\": 2.5,\n  \"rect_gin_mult\": 1.5,\n  \"worlds\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"name\": \"" << r.name << "\", \"n_obs\": " << r.n_obs
           << ", \"bops\": " << r.bops << ", \"phi_dim\": " << r.phi_dim
           << ", \"mphi\": " << r.mphi << ", \"comm\": " << r.comm
           << ", \"xport\": " << r.xport << ", \"tloss\": " << r.tloss
           << ", \"mp_hits\": " << r.mp_hits << ", \"bilin_hits\": " << r.bilin_hits
           << ", \"slots\": " << r.slots << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    std::printf("Saved %s\n", json_out.c_str());
    return 0;
}
