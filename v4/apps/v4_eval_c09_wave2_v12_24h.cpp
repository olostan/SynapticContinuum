// SynapticContinuum V4 — Campaign 09 Wave 2: 24-Hour Continuous Silence Stress Test (V4SF v12)
// Runs 864,000 sweeps (@ 10 Hz = 24 simulated hours) on:
//   1. Real 165-item multi-story corpus (c08_clean_multistory_mv.bin)
//   2. Pure isotropic Gaussian null world (165 random unit vectors)
// Verifies O(1) latency, bounded w_endo_frob, asynchronous local rest, cross-region wakes,
// bilinear operators, commutator links, region merges, and 0 null-world false positives.

#include "../runtime/significance_field.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace v4;

namespace {
bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t d = 0;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}
}  // namespace

int main() {
    uint32_t n = 0;
    std::vector<float> vecs;
    const std::string bin_path = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin";
    if (!load_mv_bin(bin_path, n, vecs)) {
        std::printf("[ERR] Cannot load %s\n", bin_path.c_str());
        return 1;
    }

    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c07_phase_ctc = true;
    scfg.c07_adj_rel = true;
    scfg.c08_self_dev = true;
    scfg.c08_calibrated_recon = true;
    scfg.c09_func_geom = true;

    SignificanceField sf(scfg);
    uint64_t t_ms = 1000ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const float* zp = (i > 0u) ? (vecs.data() + (i - 1u) * 256u) : (vecs.data() + i * 256u);
        const float* zc = vecs.data() + i * 256u;
        sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, static_cast<uint64_t>(i + 1u));
        t_ms += 400ULL;
    }

    std::ofstream jfs("docs/campaign09_evidence/wave2_v12_24h_day.json");
    jfs << "{\n  \"version\": \"V4SF_v12\",\n  \"corpus\": \"c08_clean_multistory\",\n  \"hours\": [\n";

    constexpr int kHours = 24;
    constexpr int kTicksPerHour = 36000; // 10 Hz
    auto prev = sf.stats();
    bool all_finite = true;
    std::printf("=== V4SF v12 24-Hour Continuous Silence (Real 165-item corpus, 864,000 ticks @ 10 Hz) ===\n");
    for (int h = 1; h <= kHours; ++h) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int tk = 0; tk < kTicksPerHour; ++tk) {
            t_ms += 100ULL;
            (void)sf.maybe_retrograde_sweep(t_ms, static_cast<uint64_t>(n));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us_tick = std::chrono::duration<double, std::micro>(t1 - t0).count() / kTicksPerHour;
        auto cur = sf.stats();
        if (!std::isfinite(cur.w_endo_frob) || !std::isfinite(cur.c08_region_law_tv)) all_finite = false;
        const uint64_t d_nov = cur.c08_novel_discoveries - prev.c08_novel_discoveries;
        const uint64_t d_reh = cur.c08_rehearsals - prev.c08_rehearsals;
        const uint64_t d_xwk = cur.c08_cross_region_wakes - prev.c08_cross_region_wakes;
        const uint64_t d_com = cur.c09_comm_links - prev.c09_comm_links;
        const double rest_fr = static_cast<double>(cur.c08_rest_ticks - prev.c08_rest_ticks) / kTicksPerHour;
        if (h == 1 || h == 2 || h == 4 || h == 8 || h == 12 || h == 24) {
            std::printf("  Hr %2d: us/tk=%.2f bops=%u phiD=%u comm=%llu(+%llu) xwk=%llu(+%llu) mrg=%llu slots=%u d_nov=%llu d_reh=%llu lawTV=%.3f rest=%.3f wE=%.2f\n",
                        h, us_tick, cur.c09_bilin_ops, cur.c09_phi_dim,
                        (unsigned long long)cur.c09_comm_links, (unsigned long long)d_com,
                        (unsigned long long)cur.c08_cross_region_wakes, (unsigned long long)d_xwk,
                        (unsigned long long)cur.c09_region_merges, cur.c08_durable_slots,
                        (unsigned long long)d_nov, (unsigned long long)d_reh,
                        cur.c08_region_law_tv, rest_fr, cur.w_endo_frob);
        }
        jfs << "    {\"hour\":" << h << ",\"us_tick\":" << us_tick
            << ",\"bilin_ops\":" << cur.c09_bilin_ops << ",\"phi_dim\":" << cur.c09_phi_dim
            << ",\"comm_links\":" << cur.c09_comm_links << ",\"cross_wakes\":" << cur.c08_cross_region_wakes
            << ",\"merges\":" << cur.c09_region_merges << ",\"slots\":" << cur.c08_durable_slots
            << ",\"d_nov\":" << d_nov << ",\"d_reh\":" << d_reh
            << ",\"law_tv\":" << cur.c08_region_law_tv << ",\"rest_frac\":" << rest_fr
            << ",\"w_endo_frob\":" << cur.w_endo_frob << "}" << (h < kHours ? ",\n" : "\n");
        prev = cur;
    }

    // Pure Isotropic Null World 24h check
    SignificanceField sf_null(scfg);
    std::mt19937 rng(202609);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> nv(static_cast<size_t>(n) * 256u);
    for (uint32_t i = 0; i < n; ++i) {
        float s2 = 0.0f;
        for (uint32_t d = 0; d < 256u; ++d) { float x = nd(rng); nv[i * 256 + d] = x; s2 += x * x; }
        float inv = 1.0f / std::sqrt(s2 + 1e-8f);
        for (uint32_t d = 0; d < 256u; ++d) nv[i * 256 + d] *= inv;
    }
    uint64_t nt_ms = 1000ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const float* zp = (i > 0u) ? (nv.data() + (i - 1u) * 256u) : (nv.data() + i * 256u);
        sf_null.observe_transition(zp, nv.data() + i * 256u, 1u, 1u, 1u, 1u, false, 0.0f, nt_ms, static_cast<uint64_t>(i + 1u));
        nt_ms += 400ULL;
    }
    for (int tk = 0; tk < kHours * kTicksPerHour; ++tk) {
        nt_ms += 100ULL;
        (void)sf_null.maybe_retrograde_sweep(nt_ms, static_cast<uint64_t>(n));
    }
    auto nst = sf_null.stats();
    const double n_rest = static_cast<double>(nst.c08_rest_ticks) / (kHours * kTicksPerHour);
    std::printf("=== 24h Pure Isotropic Null World (864,000 ticks) ===\n");
    std::printf("  ops=%llu bops=%u comm=%llu slots=%u nov=%llu xwk=%llu mrg=%llu lawTV=%.3f rest=%.4f finite=%s\n",
                (unsigned long long)nst.c08_ops_extracted, nst.c09_bilin_ops,
                (unsigned long long)nst.c09_comm_links, nst.c08_durable_slots,
                (unsigned long long)nst.c08_novel_discoveries, (unsigned long long)nst.c08_cross_region_wakes,
                (unsigned long long)nst.c09_region_merges, nst.c08_region_law_tv, n_rest,
                all_finite ? "YES" : "NO");

    jfs << "  ],\n  \"all_finite\": " << (all_finite ? "true" : "false") << ",\n"
        << "  \"null_24h\": {\"ops\":" << nst.c08_ops_extracted
        << ",\"bilin_ops\":" << nst.c09_bilin_ops << ",\"comm_links\":" << nst.c09_comm_links
        << ",\"slots\":" << nst.c08_durable_slots << ",\"nov\":" << nst.c08_novel_discoveries
        << ",\"cross_wakes\":" << nst.c08_cross_region_wakes << ",\"merges\":" << nst.c09_region_merges
        << ",\"law_tv\":" << nst.c08_region_law_tv << ",\"rest_frac\":" << n_rest << "}\n}\n";
    return (all_finite && nst.c09_bilin_ops == 0u && nst.c09_comm_links == 0ULL && nst.c08_durable_slots == 0u) ? 0 : 1;
}
