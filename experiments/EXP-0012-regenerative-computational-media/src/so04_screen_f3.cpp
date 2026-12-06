#include "so04_family_f3.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

struct F3Variant {
    std::string name;
    bool is_ref = false;
    So04Family ref_fam = So04Family::M5_REF;
    So04F3Params f3{};
};

struct AgedAndHshufRes {
    bool ok = true;
    double acc_a = 0.0;
    double min_a = 0.0;
    int pass_cnt = 0;
    So04RichSummary hshuf{};
};

inline bool run_aged_and_hshuf(const So02Graph& g, const So04State& base, const So04Config& cfg,
                               PersistentPool& pool, Watchdog& wd, uint64_t seed, AgedAndHshufRes& out) {
    So04State st = base;
    // Train 4-cycle 0->1->2->3->0 (1 pass) + brief settle
    const std::array<int, 4> cyc = {0, 1, 2, 3};
    uint64_t sc = seed + 10000;
    for (int rep = 0; rep < 2; ++rep) {
        for (int k = 0; k < 4; ++k) {
            if (!cue_so04(g, st, cfg, pool, wd, cyc[k], 24, sc)) return false;
            sc += 24;
            for (uint32_t w = 0; w < 22; ++w) {
                if (!safe_step_so04(g, st, cfg, pool, wd, w, So02Intervention::NONE, sc++)) return false;
            }
        }
    }

    // 2500-step continuous silent period for G3 H_shuf
    const uint32_t T_sil = 2500;
    So04ContinuousDetector det;
    bool sw_ok = true;
    if (!run_silent_audited(g, st, cfg, pool, wd, T_sil, So02Intervention::NONE, seed + 20000, sw_ok,
                            [&](uint32_t t, const So04State& cur) {
                                det.update(t, sample_so04(g, cur));
                            })) {
        out.ok = false;
        return false;
    }
    const std::array<int, 4> fwd_next = {1, 2, 3, 0};
    out.hshuf = det.summarize_all(fwd_next);

    // Advance to end of next burst (anchor) for Aged_INTACT
    So04State anchor = st;
    bool in_ev = false;
    int low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_so04(g, anchor);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        if (!safe_step_so04(g, anchor, cfg, pool, wd, t, So02Intervention::NONE, seed + 30000 + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    out.min_a = 1e9;
    out.pass_cnt = 0;
    for (size_t pi = 0; pi < waits.size(); ++pi) {
        So04State ph = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!safe_step_so04(g, ph, cfg, pool, wd, w, So02Intervention::NONE, seed + 40000 + pi * 100 + w)) return false;
        }
        for (int br = 0; br < 4; ++br) {
            So04State pr = ph;
            double best_a = -1e9;
            int best_aw = -1;
            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so04_cue(g, pr, br, t, 1.0f);
                auto sm = sample_so04(g, pr);
                if (t >= 18 && t <= 42) {
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (!safe_step_so04(g, pr, cfg, pool, wd, t, So02Intervention::NONE, seed + 50000 + pi * 500 + br * 80 + t)) return false;
            }
            if (best_aw == br && best_a > 0.0) out.pass_cnt++;
            out.min_a = std::min(out.min_a, best_a);
        }
    }
    out.acc_a = static_cast<double>(out.pass_cnt) / 16.0;
    return true;
}

struct VariantSeedRes {
    std::string variant;
    uint64_t seed = 0;
    bool ok = false;
    AgedAndHshufRes ah;
    So04G4Res g4;
    So04G2FactorialRes g2;
    So04TrackDRes td;
};

} // namespace

int main(int argc, char** argv) {
    uint32_t N = 16384;
    std::string out_path = "runs/so04_disc/screen_f3.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--N" && i + 1 < argc) N = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    PersistentPool pool(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    Watchdog wd(1500.0, 24.0 * 1024.0 * 1024.0 * 1024.0);

    std::vector<F3Variant> variants;
    {
        F3Variant v; v.name = "M5_REF"; v.is_ref = true; v.ref_fam = So04Family::M5_REF;
        variants.push_back(v);
    }
    {
        F3Variant v; v.name = "SO03_P2_BGAdapt"; v.is_ref = true; v.ref_fam = So04Family::SO03_P2_BG_ADAPT;
        variants.push_back(v);
    }
    {
        F3Variant v; v.name = "F3_WLC_Base";
        variants.push_back(v);
    }
    {
        F3Variant v; v.name = "F3_WLC_NoSaddleNoise";
        v.f3.wlc_asym = 0.0f; v.f3.eta_istdp = 0.0f; v.f3.wlc_saddle_bias = 0.0f; v.f3.sigma_wlc = 0.0f;
        variants.push_back(v);
    }
    {
        F3Variant v; v.name = "F3_WLC_HighAsymYield";
        v.f3.wlc_asym = 0.40f; v.f3.eta_istdp = 0.025f; v.f3.nov_yield_gain = 1.50f; v.f3.g_d = 0.65f;
        variants.push_back(v);
    }
    {
        F3Variant v; v.name = "F3_WLC_StrongDend";
        v.f3.g_d = 0.80f; v.f3.lam_d = 0.96f; v.f3.nov_yield_gain = 2.50f;
        v.f3.eta_fast_base = 0.08f; v.f3.eta_fast_nov = 1.60f;
        variants.push_back(v);
    }
    {
        F3Variant v; v.name = "F3_WLC_LowBaseNov";
        v.f3.eta_fast_base = 0.05f; v.f3.eta_fast_nov = 1.80f;
        v.f3.nov_yield_gain = 2.00f; v.f3.wlc_asym = 0.35f; v.f3.sigma_wlc = 0.028f;
        variants.push_back(v);
    }

    const std::vector<uint64_t> seeds = {4001, 4002};
    const std::vector<std::array<int, 4>> perms = {{0, 1, 2, 3}, {1, 2, 3, 0}};
    std::vector<VariantSeedRes> results;

    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t seed : seeds) {
        So02Graph g = build_so02_graph(N, 4, seed);
        for (const auto& var : variants) {
            So04Config cfg = var.is_ref ? make_so04_config(var.ref_fam) : make_f3_so04_config(var.f3);
            ScopedF3Params guard(var.f3);

            So04State base;
            base.init(g, cfg, seed);
            for (uint32_t t = 0; t < 150; ++t) {
                if (!safe_step_so04(g, base, cfg, pool, wd, t, So02Intervention::NONE, seed + t)) {
                    std::cerr << "Warmup failed for " << var.name << "\n";
                    return 1;
                }
            }

            VariantSeedRes r;
            r.variant = var.name;
            r.seed = seed;
            r.ok = run_aged_and_hshuf(g, base, cfg, pool, wd, seed, r.ah)
                && run_so04_g4(g, base, cfg, pool, wd, seed, perms, r.g4, true /* full_law_iti */)
                && run_so04_g2_factorial(g, base, cfg, pool, wd, seed, r.g2)
                && run_so04_track_d(g, base, cfg, pool, wd, seed, perms, r.td, 4 /* trials per perm */, true /* full_law_iti */);

            double dwell_cv = (r.ah.hshuf.dwell_mean > 1e-6) ? (r.ah.hshuf.dwell_sd / r.ah.hshuf.dwell_mean) : 0.0;
            std::cout << std::fixed << std::setprecision(3)
                      << "[" << var.name << " s=" << seed << "] "
                      << "Aged=" << r.ah.acc_a << " (min=" << r.ah.min_a << ") "
                      << "| G4_UA=" << r.g4.intact.ua_sub << " UB=" << r.g4.intact.ub_sub
                      << " | G2_ctx=" << r.g2.intact_ctx_diff << " (cut=" << r.g2.cut_bgb_ctx_diff << ") "
                      << "| TD_harv=" << r.td.intact.harvest_rate << " fmZ=" << r.td.intact.first_move_z << " faW=" << r.td.intact.false_alarm_w
                      << " | H_tr=" << r.ah.hshuf.H_trans << " |D|=" << std::abs(r.ah.hshuf.D_dir)
                      << " cv=" << dwell_cv << " rep=" << r.ah.hshuf.repeat_rate << "\n";
            results.push_back(r);
        }
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Completed in " << std::fixed << std::setprecision(2) << wall_s << "s\n";

    std::ofstream jf(out_path);
    jf << "{\n  \"N\": " << N << ",\n  \"wall_s\": " << wall_s << ",\n  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        double dwell_cv = (r.ah.hshuf.dwell_mean > 1e-6) ? (r.ah.hshuf.dwell_sd / r.ah.hshuf.dwell_mean) : 0.0;
        jf << "    {\n"
           << "      \"variant\": \"" << r.variant << "\", \"seed\": " << r.seed << ", \"ok\": " << (r.ok ? "true" : "false") << ",\n"
           << "      \"aged_acc\": " << r.ah.acc_a << ", \"aged_min\": " << r.ah.min_a << ",\n"
           << "      \"g4_ua\": " << r.g4.intact.ua_sub << ", \"g4_ub\": " << r.g4.intact.ub_sub
           << ", \"g4_cut_a\": " << r.g4.cut.ua_sub << ", \"g4_pas_a\": " << r.g4.passive.ua_sub
           << ", \"g4_shuf_a\": " << r.g4.shuf.ua_sub << ", \"g4_sw_ok\": " << (r.g4.sw_ok ? "true" : "false")
           << ", \"g4_shuf_dose_ok\": " << (r.g4.shuf_dose_ok ? "true" : "false") << ",\n"
           << "      \"g2_intact_ctx\": " << r.g2.intact_ctx_diff << ", \"g2_cut_bgb_ctx\": " << r.g2.cut_bgb_ctx_diff
           << ", \"g2_deliv_diff\": " << r.g2.max_delivered_ea_diff
           << ", \"g2_bgb_m_H0\": " << r.g2.bgb_m_H0 << ", \"g2_bgb_m_H1\": " << r.g2.bgb_m_H1 << ",\n"
           << "      \"td_harvest\": " << r.td.intact.harvest_rate << ", \"td_fmZ\": " << r.td.intact.first_move_z
           << ", \"td_faW\": " << r.td.intact.false_alarm_w << ", \"td_sham\": " << r.td.sham_act.harvest_rate << ",\n"
           << "      \"hshuf_ev\": " << r.ah.hshuf.ev << ", \"hshuf_H_visit\": " << r.ah.hshuf.H_visit
           << ", \"hshuf_H_trans\": " << r.ah.hshuf.H_trans << ", \"hshuf_D_dir\": " << r.ah.hshuf.D_dir
           << ", \"hshuf_dwell_mean\": " << r.ah.hshuf.dwell_mean << ", \"hshuf_dwell_sd\": " << r.ah.hshuf.dwell_sd
           << ", \"hshuf_dwell_cv\": " << dwell_cv << ", \"hshuf_repeat_rate\": " << r.ah.hshuf.repeat_rate
           << ", \"hshuf_latched\": " << r.ah.hshuf.latched_count << "\n"
           << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
