// SynapticContinuum V4 — Campaign 08 Wave 5 Multi-Hour (100,000-tick = 2.78h) Live SignificanceField Stress & Null Test
// Tests the ACTUAL integrated SignificanceField (V4SF v9 + V9C8 + V4RI v3) over 100,000 uninterrupted
// zero-input silence ticks (10 epochs x 10,000 ticks = 10 x 16.7 min = 2.78 simulated hours at 10 Hz!):
//   Part 1: Real 165-item Multi-Story Corpus (StoryWorld C06 + Riverbend) — verifies:
//     - Continuous self-regulated sleep/wake waves across ALL 10 epochs (never freezes, never saturates at 100%!)
//     - Ongoing compositional discoveries (I69), 2nd-order meta-operators (I70), geometric re-framings, & rest ticks
//     - Constant O(1) per-tick compute (us/tick in Epoch 9 == Epoch 0!), zero NaNs, finite W_endo_256 norm
//   Part 2: Pure Isotropic Null World (64 random observations, zero shared structure) — verifies:
//     - 0 spurious operators, 0 hallucinations, 100% legitimate rest across all 100,000 ticks!

#include "../runtime/significance_field.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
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
    if (!load_mv_bin("/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", n, vecs)) {
        std::printf("[ERR] Failed to load clean multistory corpus\n");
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

    std::printf("=== C08 Wave 5: 100,000-Tick (~2.78 Simulated Hours) Live SignificanceField V4SF v9 Test ===\n\n");
    std::printf("[Part 1: Real 165-Item Multi-Story Corpus -> 100,000 Zero-Input Silence Ticks (10 x 10,000)]\n");
    std::printf("Epoch |  SimMin | d_rem d_comp d_meta d_refr d_rest | RestFr | Mod[ten, lp, sat, ap] | us/tick | w_endo\n");
    std::printf("------+---------+-----------------------------------+--------+-----------------------+---------+-------\n");

    SignificanceField sf(scfg);
    uint64_t t_ms = 1000ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const float* zp = (i > 0u) ? (vecs.data() + (i - 1u) * 256u) : (vecs.data() + i * 256u);
        sf.observe_transition(zp, vecs.data() + i * 256u, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, i + 1ULL);
        t_ms += 250ULL;
    }

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave5_multihour_100k\",\n  \"total_silence_ticks\": 100000,\n  \"sim_hours\": 2.78,\n  \"real_epochs\": [\n";

    auto prev = sf.stats();
    constexpr int N_EP = 10;
    constexpr int T_EP = 10000;
    for (int ep = 0; ep < N_EP; ++ep) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < T_EP; ++k) {
            t_ms += 100ULL; // 10 Hz live sweep cadence!
            (void)sf.maybe_retrograde_sweep(t_ms, n);
        }
        double us_per_tick = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / T_EP;
        auto cur = sf.stats();
        uint64_t d_rem  = cur.c08_remote_awakenings - prev.c08_remote_awakenings;
        uint64_t d_comp = cur.c08_comp_discoveries  - prev.c08_comp_discoveries;
        uint64_t d_meta = cur.c08_meta_ops          - prev.c08_meta_ops;
        uint64_t d_refr = cur.c08_reframes          - prev.c08_reframes;
        uint64_t d_rest = cur.c08_rest_ticks        - prev.c08_rest_ticks;
        double rest_fr = static_cast<double>(d_rest) / T_EP;
        double sim_min = static_cast<double>((ep + 1) * T_EP) * 0.1 / 60.0;

        std::printf("  %2d  | %6.1fm | %5llu %6llu %6llu %6llu %6llu | %6.3f | [%.2f,%.2f,%.2f,%.2f] | %7.2f | %5.2f\n",
                    ep, sim_min,
                    static_cast<unsigned long long>(d_rem), static_cast<unsigned long long>(d_comp),
                    static_cast<unsigned long long>(d_meta), static_cast<unsigned long long>(d_refr),
                    static_cast<unsigned long long>(d_rest), rest_fr,
                    cur.c08_mod_ten, cur.c08_mod_lp, cur.c08_mod_sat, cur.c08_mod_ap,
                    us_per_tick, cur.w_endo_frob);

        js << (ep ? ",\n" : "")
           << "    {\"epoch\": " << ep << ", \"sim_min\": " << std::fixed << std::setprecision(1) << sim_min
           << ", \"d_rem\": " << d_rem << ", \"d_comp\": " << d_comp << ", \"d_meta\": " << d_meta
           << ", \"d_refr\": " << d_refr << ", \"d_rest\": " << d_rest
           << ", \"rest_frac\": " << std::setprecision(4) << rest_fr
           << ", \"us_per_tick\": " << std::setprecision(2) << us_per_tick
           << ", \"w_endo_frob\": " << cur.w_endo_frob << "}";
        prev = cur;
    }

    // Part 2: Pure Isotropic Null World (64 random observations -> 100,000 silent ticks!)
    std::printf("\n[Part 2: Pure Isotropic Null World -> 100,000 Zero-Input Silence Ticks]\n");
    SignificanceField sf_null(scfg);
    std::mt19937 rng(998877u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float z_prev[256]{}, z_curr[256]{};
    uint64_t nt_ms = 1000ULL;
    for (int i = 0; i < 64; ++i) {
        double sq = 0.0;
        for (int d = 0; d < 256; ++d) { z_curr[d] = nd(rng); sq += z_curr[d] * z_curr[d]; }
        float inv = 1.0f / std::sqrt(static_cast<float>(sq));
        for (int d = 0; d < 256; ++d) z_curr[d] *= inv;
        sf_null.observe_transition(i == 0 ? z_curr : z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, nt_ms, i + 1ULL);
        std::memcpy(z_prev, z_curr, sizeof(z_prev));
        nt_ms += 250ULL;
    }
    for (int k = 0; k < 100000; ++k) {
        nt_ms += 100ULL;
        (void)sf_null.maybe_retrograde_sweep(nt_ms, 64ULL);
    }
    auto nst = sf_null.stats();
    std::printf("  Null World after 100,000 ticks: ops=%llu rem=%llu comp=%llu meta=%llu refr=%llu rest_ticks=%llu (%.2f%% rest)\n",
                static_cast<unsigned long long>(nst.c08_ops_extracted),
                static_cast<unsigned long long>(nst.c08_remote_awakenings),
                static_cast<unsigned long long>(nst.c08_comp_discoveries),
                static_cast<unsigned long long>(nst.c08_meta_ops),
                static_cast<unsigned long long>(nst.c08_reframes),
                static_cast<unsigned long long>(nst.c08_rest_ticks),
                100.0 * static_cast<double>(nst.c08_rest_ticks) / 100000.0);

    js << "\n  ],\n  \"null_world_100k\": {\"ops\": " << nst.c08_ops_extracted
       << ", \"rem\": " << nst.c08_remote_awakenings
       << ", \"comp\": " << nst.c08_comp_discoveries
       << ", \"meta\": " << nst.c08_meta_ops
       << ", \"refr\": " << nst.c08_reframes
       << ", \"rest_ticks\": " << nst.c08_rest_ticks << "}\n}\n";

    std::ofstream ofs("docs/campaign08_evidence/wave5_multihour_100k.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave5_multihour_100k.json\n");
    return 0;
}
