// Campaign 18 — Matched-Prefix Causal Sibling Fork Probe & Restoration Verifier
// Loads an archived .ch03 checkpoint of Imagina-01 (CH-Life-03) and forks it into 4
// matched-prefix siblings receiving the EXACT SAME fresh late-life world stream:
//   1. SIB_FULL: Full Continuum-I (imagination + interaction + resonance + renewal)
//   2. SIB_NO_IMAG: Ablate all speculative construction (enable_imagination = 0)
//   3. SIB_NO_INTERACT: Ablate imagination<->imagination superpositions & disagreement (enable_imag_interaction = 0)
//   4. SIB_NO_RESONANCE: Ablate zero-oracle natural resonance capture (enable_resonance_capture = 0)
// Also supports --verify-restore <path> to print deterministic FNV-1a64 hash in a fresh OS process!

#include "../core/ci_runtime.hpp"
#include "../world/imagination_world.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

using namespace c18;

struct SiblingResult {
    std::string name;
    double late_sup_mse = 0;
    double late_wrong_mse = 0;
    double late_false_mse = 0;
    double late_noisy_fp = 0;
    uint64_t delta_imag = 0;
    uint64_t delta_sup = 0;
    uint64_t delta_caps = 0;
    uint64_t delta_refuted = 0;
    uint64_t delta_satiated = 0;
};

static SiblingResult run_sibling(const CISnapshot& base_snap, const std::string& name,
                                 int en_imag, int en_inter, int en_res, uint32_t fork_seed,
                                 bool invert_centers = false) {
    CISnapshot s = base_snap;
    s.cfg.enable_imagination = en_imag;
    s.cfg.enable_imag_interaction = en_inter;
    s.cfg.enable_resonance_capture = en_res;

    CIRuntime rt(s.cfg);
    rt.import_snapshot(s);
    auto st0 = rt.get_stats();

    ImaginationWorld w(fork_seed);
    if (invert_centers) {
        for (auto& c : w.C) for (float& v : c) v = -v;
    }
    std::vector<float> x, y;

    // 1. Expose sibling to 2 new peer locales + 1 zero-peer superposed + 1 wrong-imag + 1 false + 1 NoisyTV
    int k_p1 = -1, k_p2 = -1, k_sup = -1, k_wr = -1, k_fls = -1, k_no = -1;
    for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); k_p1 = rt.observe(x.data(), y.data()); }
    for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); k_p2 = rt.observe(x.data(), y.data()); }
    for (int i = 0; i < 24; ++i) { w.sample(2, false, x, y); k_sup = rt.observe(x.data(), y.data()); }
    for (int i = 0; i < 24; ++i) { w.sample(3, false, x, y); k_wr = rt.observe(x.data(), y.data()); }
    for (int i = 0; i < 24; ++i) { w.sample(4, false, x, y); k_fls = rt.observe(x.data(), y.data()); }
    for (int i = 0; i < 24; ++i) { w.sample(6, false, x, y); k_no = rt.observe(x.data(), y.data()); }
    rt.settle_endogenous(6);

    // 2. Natural continuous stream (160 steps) with rare disambiguating events buried inside!
    for (int t = 0; t < 160; ++t) {
        bool rare = (t < 60 && t % 10 == 4);
        w.sample(2, rare, x, y); rt.observe(x.data(), y.data());
        w.sample(3, rare, x, y); rt.observe(x.data(), y.data());
        w.sample(4, rare, x, y);
        if (t == 4) { for (int d = 0; d < CI_D; ++d) y[d] += w.V[1][d]; } // 1 seductive outlier
        rt.observe(x.data(), y.data());
        if ((t + 1) % 20 == 0) rt.settle_endogenous(4);
    }
    rt.settle_endogenous(6);

    auto eval_cf = [&](int k, int loc) {
        float e = 0.0f; std::vector<float> yp(CI_D);
        for (int t = 0; t < 16; ++t) {
            w.sample(loc, true, x, y, 0.0f);
            rt.predict_chart_ro(k, x.data(), yp.data());
            e += vec_mse(yp, y);
        }
        return (double)(e / 16.0f);
    };

    auto st1 = rt.get_stats();
    SiblingResult res;
    res.name = name;
    res.late_sup_mse = eval_cf(k_sup, 2);
    res.late_wrong_mse = eval_cf(k_wr, 3);
    res.late_false_mse = eval_cf(k_fls, 4);
    res.late_noisy_fp = (k_no >= 0 && rt.h_tension[k_no] > 0.05f) ? 1.0 : 0.0;
    res.delta_imag = st1.imag_opened - st0.imag_opened;
    res.delta_sup = st1.superposed - st0.superposed;
    res.delta_caps = st1.resonance_captures - st0.resonance_captures;
    res.delta_refuted = st1.refuted - st0.refuted;
    res.delta_satiated = st1.satiated - st0.satiated;
    return res;
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--verify-restore") == 0) {
        CISnapshot snap; std::string err;
        if (!load_ch03(argv[2], snap, &err)) {
            std::fprintf(stderr, "Load failed: %s\n", err.c_str());
            return 1;
        }
        CIRuntime rt(snap.cfg);
        rt.import_snapshot(snap);
        uint64_t h = hash_snapshot(rt.export_snapshot());
        std::printf("RESTORE_HASH=%llu obs=%llu active=%d\n",
                    (unsigned long long)h, (unsigned long long)rt.obs_count, rt.h_n_active);
        return 0;
    }

    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <checkpoint.ch03> <out.json> [fork_seed]\n", argv[0]);
        return 1;
    }
    std::string ckpt_path = argv[1];
    std::string out_path = argv[2];
    uint32_t fseed = (argc > 3) ? (uint32_t)std::atoi(argv[3]) : 18901;
    bool inv_c = (argc > 4 && std::strcmp(argv[4], "--novel-locale") == 0);

    CISnapshot base; std::string err;
    if (!load_ch03(ckpt_path, base, &err)) {
        std::fprintf(stderr, "Failed to load %s: %s\n", ckpt_path.c_str(), err.c_str());
        return 1;
    }

    std::vector<SiblingResult> sibs;
    sibs.push_back(run_sibling(base, "SIB_FULL",         1, 1, 1, fseed, inv_c));
    sibs.push_back(run_sibling(base, "SIB_NO_IMAG",      0, 0, 0, fseed, inv_c));
    sibs.push_back(run_sibling(base, "SIB_NO_INTERACT",  1, 0, 1, fseed, inv_c));
    sibs.push_back(run_sibling(base, "SIB_NO_RESONANCE", 1, 1, 0, fseed, inv_c));

    std::printf("=== Matched-Prefix Causal Fork Probe (%s, obs=%llu, active=%d) ===\n",
                ckpt_path.c_str(), (unsigned long long)base.obs_count, base.n_active);
    for (const auto& r : sibs) {
        std::printf("%-18s | LateSup=%.5f | LateWrong=%.5f | LateFalse=%.5f | NoisyFP=%.0f | +imag=%llu(+sup=%llu) caps=%llu ref=%llu sat=%llu\n",
                    r.name.c_str(), r.late_sup_mse, r.late_wrong_mse, r.late_false_mse, r.late_noisy_fp,
                    (unsigned long long)r.delta_imag, (unsigned long long)r.delta_sup,
                    (unsigned long long)r.delta_caps, (unsigned long long)r.delta_refuted,
                    (unsigned long long)r.delta_satiated);
    }

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n  \"checkpoint\": \"" << ckpt_path << "\",\n"
        << "  \"base_obs\": " << base.obs_count << ", \"base_active\": " << base.n_active << ",\n"
        << "  \"siblings\": [\n";
    for (size_t i = 0; i < sibs.size(); ++i) {
        const auto& r = sibs[i];
        ofs << "    {\"name\": \"" << r.name << "\", \"late_sup_mse\": " << r.late_sup_mse
            << ", \"late_wrong_mse\": " << r.late_wrong_mse
            << ", \"late_false_mse\": " << r.late_false_mse
            << ", \"late_noisy_fp\": " << r.late_noisy_fp
            << ", \"delta_imag\": " << r.delta_imag << ", \"delta_sup\": " << r.delta_sup
            << ", \"delta_caps\": " << r.delta_caps << ", \"delta_refuted\": " << r.delta_refuted
            << ", \"delta_satiated\": " << r.delta_satiated << "}"
            << (i + 1 < sibs.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return 0;
}
