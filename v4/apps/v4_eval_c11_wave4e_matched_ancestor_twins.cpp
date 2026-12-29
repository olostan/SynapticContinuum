// SynapticContinuum V4 — Campaign 11 Wave 4E:
// Matched-Ancestor Counterfactual Twins & Surgical Reflective Ablation in Live V4SF v17 on Real Qwen3 Prose!
//
// Directly tests Charter #126 thought experiment:
//   Shared byte-exact V4SF v17 ancestor (first 96 real-prose transitions) -> forks into 3 matched twins:
//     - TWIN_A_CONJ_REFL      : +96 conjunctive prose -> pure silence -> live I104 mutual transformation
//     - TWIN_B_SURGICAL_ABL   : IDENTICAL +96 prose + IDENTICAL silence -> ablate_reflective_interference()
//     - TWIN_C_LIN_HISTORY    : +96 linear-only prose (same cone) -> identical silence -> refl_bif=0
//   Evaluates all 3 twins read-only on the EXACT SAME 48 unseen real-prose scenes!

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

float l2_256(const float* a, const float* b) {
    double s = 0;
    for (int i = 0; i < 256; ++i) { double df = a[i] - b[i]; s += df * df; }
    return static_cast<float>(std::sqrt(s));
}

SignificanceConfig make_cfg() {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = true;
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    const std::string dump_path = (argc > 1) ? argv[1] : "";
    std::printf("=== Campaign 11 Wave 4E: Matched-Ancestor Twins & Surgical Reflective Ablation (Live V4SF v17, Real Prose) ===\n");
    const std::string pdir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::vector<float> cp, cc, lp, lc;
    uint32_t nc = 0, nl = 0, tmp = 0;
    if (!load_bin_256(pdir + "conj_prev.bin", cp, nc) || !load_bin_256(pdir + "conj_curr.bin", cc, tmp) ||
        !load_bin_256(pdir + "lin_prev.bin",  lp, nl) || !load_bin_256(pdir + "lin_curr.bin",  lc, tmp)) {
        std::fprintf(stderr, "Failed to load prose\n");
        return 1;
    }

    // 1. Shared Ancestor: first 96 transitions of REAL_CONJ_PROSE
    SignificanceField anc(make_cfg());
    uint64_t tm = 1000ULL, seq = 1ULL;
    for (uint32_t i = 0; i < 96u; ++i) {
        anc.observe_transition(&cp[i * 256u], &cc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, tm, seq++);
        tm += 400ULL;
    }
    std::vector<uint8_t> anc_blob;
    anc.serialize(anc_blob);

    // 2. Fork into 3 byte-exact twins
    SignificanceField twinA(make_cfg()), twinB(make_cfg()), twinC(make_cfg());
    if (!twinA.deserialize(anc_blob.data(), anc_blob.size()) ||
        !twinB.deserialize(anc_blob.data(), anc_blob.size()) ||
        !twinC.deserialize(anc_blob.data(), anc_blob.size())) {
        std::fprintf(stderr, "Fork restore failed\n");
        return 1;
    }

    uint64_t tA = tm, sA = seq, tB = tm, sB = seq, tC = tm, sC = seq;
    for (uint32_t i = 96u; i < 192u; ++i) {
        twinA.observe_transition(&cp[i * 256u], &cc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, tA, sA++); tA += 400ULL;
        twinB.observe_transition(&cp[i * 256u], &cc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, tB, sB++); tB += 400ULL;
        twinC.observe_transition(&lp[i * 256u], &lc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, tC, sC++); tC += 400ULL;
    }
    // Identical 400-sweep pure zero-input silence across all 3 twins!
    for (int sw = 0; sw < 400; ++sw) {
        tA += 250ULL; (void)twinA.maybe_retrograde_sweep(tA, sA);
        tB += 250ULL; (void)twinB.maybe_retrograde_sweep(tB, sB);
        tC += 250ULL; (void)twinC.maybe_retrograde_sweep(tC, sC);
    }
    // Surgical intervention ONLY on Twin B: sever reflective interference while keeping Stage-1/Meta-Phi/archive intact!
    const bool ablated = twinB.ablate_reflective_interference(1u, 1u);

    // 3. Evaluate all 3 twins read-only on identical 48 unseen scenes [192..240)
    const uint32_t N_ho = nc - 192u;
    std::vector<float> dumpA, dumpB, dumpC;
    if (!dump_path.empty()) {
        dumpA.reserve(N_ho * 256u); dumpB.reserve(N_ho * 256u); dumpC.reserve(N_ho * 256u);
    }
    double errA = 0, errB = 0, errC = 0, dcosA = 0, dcosB = 0, dcosC = 0;
    double divAB_l2 = 0, divAC_l2 = 0, divAB_cos = 0, divAC_cos = 0;
    for (uint32_t i = 192u; i < nc; ++i) {
        const float* x = &cp[i * 256u];
        const float* y = &cc[i * 256u];
        float pA[256]{}, pB[256]{}, pC[256]{}, s = 0, cb = 0;
        (void)twinA.query_interpretation(x, 1u, 1u, pA, s, cb, nullptr, false, nullptr);
        (void)twinB.query_interpretation(x, 1u, 1u, pB, s, cb, nullptr, false, nullptr);
        (void)twinC.query_interpretation(x, 1u, 1u, pC, s, cb, nullptr, false, nullptr);
        if (!dump_path.empty()) {
            dumpA.insert(dumpA.end(), pA, pA + 256);
            dumpB.insert(dumpB.end(), pB, pB + 256);
            dumpC.insert(dumpC.end(), pC, pC + 256);
        }

        errA += 1.0 - cos256(pA, y);
        errB += 1.0 - cos256(pB, y);
        errC += 1.0 - cos256(pC, y);

        float dA[256], dB[256], dC[256], dt[256];
        for (int d = 0; d < 256; ++d) { dA[d] = pA[d] - x[d]; dB[d] = pB[d] - x[d]; dC[d] = pC[d] - x[d]; dt[d] = y[d] - x[d]; }
        dcosA += cos256(dA, dt);
        dcosB += cos256(dB, dt);
        dcosC += cos256(dC, dt);

        divAB_l2  += l2_256(pA, pB);
        divAC_l2  += l2_256(pA, pC);
        divAB_cos += 1.0 - cos256(pA, pB);
        divAC_cos += 1.0 - cos256(pA, pC);
    }
    errA /= N_ho; errB /= N_ho; errC /= N_ho;
    dcosA /= N_ho; dcosB /= N_ho; dcosC /= N_ho;
    divAB_l2 /= N_ho; divAC_l2 /= N_ho; divAB_cos /= N_ho; divAC_cos /= N_ho;

    auto stA = twinA.stats(), stB = twinB.stats(), stC = twinC.stats();
    std::printf("  [TWIN_A_CONJ_REFL   ] bops=%u mphi=%u refl=%u rfHits=%llu | HO_Err=%.5f dCos=%+.4f\n",
                stA.c09_bilin_ops, stA.c09_meta_phi_ops, stA.c11_refl_bifurcations,
                static_cast<unsigned long long>(stA.c11_refl_pred_hits), errA, dcosA);
    std::printf("  [TWIN_B_SURGICAL_ABL] bops=%u mphi=%u refl=%u rfHits=%llu (ablated=%d) | HO_Err=%.5f dCos=%+.4f\n",
                stB.c09_bilin_ops, stB.c09_meta_phi_ops, stB.c11_refl_bifurcations,
                static_cast<unsigned long long>(stB.c11_refl_pred_hits), ablated ? 1 : 0, errB, dcosB);
    std::printf("  [TWIN_C_LIN_HISTORY ] bops=%u mphi=%u refl=%u rfHits=%llu | HO_Err=%.5f dCos=%+.4f\n",
                stC.c09_bilin_ops, stC.c09_meta_phi_ops, stC.c11_refl_bifurcations,
                static_cast<unsigned long long>(stC.c11_refl_pred_hits), errC, dcosC);
    std::printf("  [SAME-INPUT DIVERGENCE] A vs B (surgical): L2=%.5f cosDist=%.5f | A vs C (history): L2=%.5f cosDist=%.5f\n",
                divAB_l2, divAB_cos, divAC_l2, divAC_cos);

    if (!dump_path.empty()) {
        std::ofstream df(dump_path, std::ios::binary);
        uint32_t d = 256u;
        df.write(reinterpret_cast<const char*>(&N_ho), 4);
        df.write(reinterpret_cast<const char*>(&d), 4);
        df.write(reinterpret_cast<const char*>(dumpA.data()), static_cast<std::streamsize>(dumpA.size() * 4));
        df.write(reinterpret_cast<const char*>(dumpB.data()), static_cast<std::streamsize>(dumpB.size() * 4));
        df.write(reinterpret_cast<const char*>(dumpC.data()), static_cast<std::streamsize>(dumpC.size() * 4));
        std::printf("Dumped %u twin predictions to %s\n", N_ho, dump_path.c_str());
    }
    std::ofstream jf("docs/campaign11_evidence/wave4e_matched_ancestor_twins.json");
    jf << "{\n  \"experiment\": \"c11_wave4e_matched_ancestor_twins\",\n"
       << "  \"twin_a_conj_refl\": {\"bops\": " << stA.c09_bilin_ops << ", \"mphi\": " << stA.c09_meta_phi_ops
       << ", \"refl\": " << stA.c11_refl_bifurcations << ", \"rf_hits\": " << stA.c11_refl_pred_hits
       << ", \"ho_err\": " << errA << ", \"dcos\": " << dcosA << "},\n"
       << "  \"twin_b_surgical_abl\": {\"bops\": " << stB.c09_bilin_ops << ", \"mphi\": " << stB.c09_meta_phi_ops
       << ", \"refl\": " << stB.c11_refl_bifurcations << ", \"rf_hits\": " << stB.c11_refl_pred_hits
       << ", \"ho_err\": " << errB << ", \"dcos\": " << dcosB << "},\n"
       << "  \"twin_c_lin_history\": {\"bops\": " << stC.c09_bilin_ops << ", \"mphi\": " << stC.c09_meta_phi_ops
       << ", \"refl\": " << stC.c11_refl_bifurcations << ", \"rf_hits\": " << stC.c11_refl_pred_hits
       << ", \"ho_err\": " << errC << ", \"dcos\": " << dcosC << "},\n"
       << "  \"same_input_divergence\": {\"ab_l2\": " << divAB_l2 << ", \"ab_cos_dist\": " << divAB_cos
       << ", \"ac_l2\": " << divAC_l2 << ", \"ac_cos_dist\": " << divAC_cos << "}\n}\n";
    return 0;
}
