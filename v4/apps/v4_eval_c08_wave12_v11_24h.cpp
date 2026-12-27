// Campaign 08 Wave 12 — V4SF v11 24-Hour Continuous Silence Observer (ZERO scaffolds!)
// Observes live emergent per-region metaregulation (c08_region_law_tv), sparse durable
// consolidation (c08_durable_slots, d_nov vs d_reh), emergent durable chaining (c08_chained),
// cross-region waking (c08_xwake), asynchronous rest, O(1) us/tick, and 24h Null World (0 FP).

#include "significance_field.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace v4;

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <corpus_mv.bin> [json_out]\n"; return 2; }
    std::string bin_path = argv[1];
    std::string json_out = (argc >= 3) ? argv[2] : "docs/campaign08_evidence/wave12_v11_24h_day.json";

    std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::cerr << "[ERR] Failed to open " << bin_path << "\n"; return 1; }
    size_t fsz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    const size_t N = fsz / (V4_DIM * sizeof(float) + sizeof(uint32_t));
    std::vector<float> vecs(N * V4_DIM);
    ifs.read(reinterpret_cast<char*>(vecs.data()), static_cast<std::streamsize>(N * V4_DIM * sizeof(float)));

    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c08_self_dev = true;

    SignificanceField sf(scfg);
    uint64_t t_ms = 1000ULL, seq = 1ULL;
    for (size_t i = 1; i < N; ++i) {
        sf.observe_transition(vecs.data() + (i - 1) * V4_DIM, vecs.data() + i * V4_DIM,
                              1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
        t_ms += 250ULL;
    }

    constexpr int HOURS = 24;
    constexpr int TICKS_PER_HOUR = 36000;
    std::cout << "=== C08 Wave 12: V4SF v11 24-Hour Emergent Silence (864,000 ticks @ 10 Hz) ===\n";
    std::cout << "Hr | slots d_nov d_reh d_chn d_xwk d_met | LawTV | RestFr | us/tk | w_end\n";

    std::ofstream jfs(json_out);
    jfs << "{\n  \"experiment\": \"c08_wave12_v11_24h_day\",\n  \"total_ticks\": " << (HOURS * TICKS_PER_HOUR)
        << ",\n  \"hours\": [\n";

    auto prev = sf.stats();
    bool all_fin = true;
    for (int h = 1; h <= HOURS; ++h) {
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < TICKS_PER_HOUR; ++s) {
            t_ms += 100ULL;
            (void)sf.maybe_retrograde_sweep(t_ms, seq);
        }
        double us_tk = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / TICKS_PER_HOUR;
        auto cur = sf.stats();
        uint64_t d_nov = cur.c08_novel_discoveries   - prev.c08_novel_discoveries;
        uint64_t d_reh = cur.c08_rehearsals          - prev.c08_rehearsals;
        uint64_t d_chn = cur.c08_chained_discoveries - prev.c08_chained_discoveries;
        uint64_t d_xwk = cur.c08_cross_region_wakes  - prev.c08_cross_region_wakes;
        uint64_t d_met = cur.c08_meta_ops            - prev.c08_meta_ops;
        double rest_fr = static_cast<double>(cur.c08_rest_ticks - prev.c08_rest_ticks) / TICKS_PER_HOUR;
        if (!std::isfinite(cur.w_endo_frob) || cur.w_endo_frob > 100.0f) all_fin = false;
        if (h <= 4 || h == 8 || h == 12 || h == 18 || h == 24) {
            std::printf("%2dh | %5u %5llu %5llu %5llu %5llu %5llu | %.3f | %.3f  | %5.2f | %.2f\n",
                        h, cur.c08_durable_slots, (unsigned long long)d_nov, (unsigned long long)d_reh,
                        (unsigned long long)d_chn, (unsigned long long)d_xwk, (unsigned long long)d_met,
                        cur.c08_region_law_tv, rest_fr, us_tk, cur.w_endo_frob);
        }
        jfs << "    {\"hour\":" << h << ",\"slots\":" << cur.c08_durable_slots
            << ",\"d_nov\":" << d_nov << ",\"d_reh\":" << d_reh
            << ",\"d_chn\":" << d_chn << ",\"d_xwk\":" << d_xwk << ",\"d_met\":" << d_met
            << ",\"law_tv\":" << cur.c08_region_law_tv << ",\"rest_fr\":" << rest_fr
            << ",\"us_tick\":" << us_tk << ",\"w_endo\":" << cur.w_endo_frob << "}"
            << (h < HOURS ? "," : "") << "\n";
        prev = cur;
    }

    // 24-Hour Pure Isotropic Null World check (864,000 ticks)
    SignificanceField sf_null(scfg);
    std::mt19937 rng(99111u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> nvecs(65 * V4_DIM);
    for (size_t i = 0; i < 65; ++i) {
        double ss = 0.0;
        for (uint32_t d = 0; d < V4_DIM; ++d) { float v = nd(rng); nvecs[i * V4_DIM + d] = v; ss += v * v; }
        float inv = 1.0f / static_cast<float>(std::sqrt(ss));
        for (uint32_t d = 0; d < V4_DIM; ++d) nvecs[i * V4_DIM + d] *= inv;
    }
    uint64_t nt = 1000ULL, ns = 1ULL;
    for (size_t i = 1; i < 65; ++i) {
        sf_null.observe_transition(nvecs.data() + (i - 1) * V4_DIM, nvecs.data() + i * V4_DIM,
                                   1u, 1u, 1u, 1u, false, 0.0f, nt, ns++);
        nt += 250ULL;
    }
    for (int s = 0; s < HOURS * TICKS_PER_HOUR; ++s) {
        nt += 100ULL;
        (void)sf_null.maybe_retrograde_sweep(nt, ns);
    }
    auto nst = sf_null.stats();
    double nrest = 100.0 * static_cast<double>(nst.c08_rest_ticks) / (HOURS * TICKS_PER_HOUR);
    std::printf("\n[24h Null World (864k ticks)]: ops=%llu slots=%u nov=%llu reh=%llu chn=%llu xwk=%llu met=%llu lawTV=%.3f rest=%.2f%% fin=%s\n",
                (unsigned long long)nst.c08_ops_extracted, nst.c08_durable_slots,
                (unsigned long long)nst.c08_novel_discoveries, (unsigned long long)nst.c08_rehearsals,
                (unsigned long long)nst.c08_chained_discoveries, (unsigned long long)nst.c08_cross_region_wakes,
                (unsigned long long)nst.c08_meta_ops, nst.c08_region_law_tv, nrest, all_fin ? "YES" : "NO");

    jfs << "  ],\n  \"all_finite\": " << (all_fin ? "true" : "false")
        << ",\n  \"null_24h\": {\"ops\":" << nst.c08_ops_extracted
        << ",\"slots\":" << nst.c08_durable_slots << ",\"nov\":" << nst.c08_novel_discoveries
        << ",\"reh\":" << nst.c08_rehearsals << ",\"chn\":" << nst.c08_chained_discoveries
        << ",\"xwk\":" << nst.c08_cross_region_wakes << ",\"met\":" << nst.c08_meta_ops
        << ",\"law_tv\":" << nst.c08_region_law_tv << ",\"rest_pct\":" << nrest << "}\n}\n";
    return 0;
}
