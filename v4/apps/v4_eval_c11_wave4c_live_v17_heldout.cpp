// SynapticContinuum V4 — Campaign 11 Wave 4C:
// Live V4SF v17 SignificanceField Held-Out Behavioral Verification & Surgical Ablation on REAL Qwen3-Embedding-0.6B Prose!
// Trains strictly on first 192 transitions of REAL_CONJ_PROSE (Weather x Tide), runs zero-input silence,
// and evaluates strictly on the last 48 UNSEEN transitions (zero learning during eval) across 4 matched arms:
//   1. V17_REFLECTIVE_FULL  (c11_reflective=true)
//   2. V17_SURGICAL_ABLATED (identical silence, then ablate_reflective_interference()!)
//   3. V17_NO_REFLECTIVE    (c11_reflective=false, C10 baseline)
//   4. V17_OP_SHAM          (c09_op_sham=true)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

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

float cos256(const float* a, const float* b) {
    double d = 0, na = 0, nb = 0;
    for (int i = 0; i < 256; ++i) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na < 1e-12 || nb < 1e-12) return 0.0f;
    return static_cast<float>(d / std::sqrt(na * nb));
}

struct ArmOut {
    std::string name;
    uint32_t bops = 0, mphi = 0, refl_bif = 0;
    uint64_t refl_hits = 0, mp_hits = 0, bilin_hits = 0;
    double ho_err = 0.0, ho_dcos = 0.0, persist_err = 0.0;
};

ArmOut run_arm(const std::string& name, bool refl, bool sham, bool ablate_post_sil,
               const std::vector<float>& xp, const std::vector<float>& xc, uint32_t N_tot) {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c09_op_sham = sham;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = refl;

    SignificanceField sf(cfg);
    uint64_t tm = 1000ULL, seq = 1ULL;
    const uint32_t N_tr = 192u;
    for (uint32_t i = 0; i < N_tr; ++i) {
        sf.observe_transition(&xp[i * 256u], &xc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, tm, seq++);
        tm += 400ULL;
    }
    for (int sw = 0; sw < 400; ++sw) {
        tm += 250ULL;
        (void)sf.maybe_retrograde_sweep(tm, seq);
    }
    if (ablate_post_sil) {
        (void)sf.ablate_reflective_interference(1u, 1u);
    }

    double err_sum = 0.0, pers_sum = 0.0, dcos_sum = 0.0;
    const uint32_t N_ho = N_tot - N_tr;
    for (uint32_t i = N_tr; i < N_tot; ++i) {
        const float* x = &xp[i * 256u];
        const float* y = &xc[i * 256u];
        float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
        bool ok = sf.query_interpretation(x, 1u, 1u, pred, str, cb, nullptr, false, nullptr);
        const float* p = ok ? pred : x;
        err_sum  += 1.0 - cos256(p, y);
        pers_sum += 1.0 - cos256(x, y);
        float dp[256], dt[256];
        for (int d = 0; d < 256; ++d) { dp[d] = p[d] - x[d]; dt[d] = y[d] - x[d]; }
        dcos_sum += cos256(dp, dt);
    }
    auto st = sf.stats();
    ArmOut out{};
    out.name = name;
    out.bops = st.c09_bilin_ops;
    out.mphi = st.c09_meta_phi_ops;
    out.refl_bif = st.c11_refl_bifurcations;
    out.refl_hits = st.c11_refl_pred_hits;
    out.mp_hits = st.c09_meta_phi_pred_hits;
    out.bilin_hits = st.c09_bilin_pred_hits;
    out.ho_err = err_sum / N_ho;
    out.persist_err = pers_sum / N_ho;
    out.ho_dcos = dcos_sum / N_ho;
    std::printf("  [%-22s] bops=%u mphi=%u refl=%u | hits(bil=%llu mp=%llu rf=%llu) | HO_Err=%.5f (pers=%.5f) | dCos=%+.4f\n",
                name.c_str(), out.bops, out.mphi, out.refl_bif,
                static_cast<unsigned long long>(out.bilin_hits),
                static_cast<unsigned long long>(out.mp_hits),
                static_cast<unsigned long long>(out.refl_hits),
                out.ho_err, out.persist_err, out.ho_dcos);
    return out;
}

} // namespace

int main() {
    std::printf("=== Campaign 11 Wave 4C: Live V4SF v17 Held-Out Real-Prose Behavior & Surgical Ablation (48 Unseen) ===\n");
    const std::string pdir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::vector<float> xp, xc;
    uint32_t np = 0, nc = 0;
    if (!load_bin_256(pdir + "conj_prev.bin", xp, np) || !load_bin_256(pdir + "conj_curr.bin", xc, nc) || np != nc) {
        std::fprintf(stderr, "Failed to load real prose\n");
        return 1;
    }
    std::vector<ArmOut> outs;
    outs.push_back(run_arm("V17_REFLECTIVE_FULL",  true,  false, false, xp, xc, np));
    outs.push_back(run_arm("V17_SURGICAL_ABLATED", true,  false, true,  xp, xc, np));
    outs.push_back(run_arm("V17_NO_REFLECTIVE",    false, false, false, xp, xc, np));
    outs.push_back(run_arm("V17_OP_SHAM",          true,  true,  false, xp, xc, np));

    std::ofstream jf("docs/campaign11_evidence/wave4c_live_v17_real_prose_heldout.json");
    jf << "{\n  \"experiment\": \"c11_wave4c_live_v17_real_prose_heldout\",\n  \"arms\": [\n";
    for (size_t i = 0; i < outs.size(); ++i) {
        const auto& o = outs[i];
        jf << "    {\"arm\": \"" << o.name << "\", \"bops\": " << o.bops << ", \"mphi\": " << o.mphi
           << ", \"refl_bif\": " << o.refl_bif << ", \"refl_hits\": " << o.refl_hits
           << ", \"ho_err\": " << o.ho_err << ", \"persist_err\": " << o.persist_err
           << ", \"ho_dcos\": " << o.ho_dcos << "}" << (i + 1 < outs.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
