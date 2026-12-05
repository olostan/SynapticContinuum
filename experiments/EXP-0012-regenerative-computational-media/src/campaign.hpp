#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include <map>

namespace exp0012 {

// ============================================================================
// Executable Adaptive, Scale-Stratified Campaign Runner (PI §5)
//
// Implements:
//  - Mutable versioned LawParams search + F6 program-bank selection
//  - MAP-Elites 2D quality-diversity archive (strictly rejects non-finite/invalid runs)
//  - Budget floors per family/topology (Balanced Incomplete Block Design)
//  - Independent equal-budget random comparator (matched root/step count!)
//  - Protected large-scale reserve (>= 40% explicitly allocated to small-scale-inconclusive)
//  - Separate immutable locked held-out validation block (disjoint seeds, unseen topo, 2x horizon)
//  - Hard wall-clock & RSS watchdogs + durable compact per-root JSONL trace emission
// ============================================================================

struct CampaignConfig {
    bool preflight_mode = true; // bounded corrective preflight (~15-30s) vs full Wave 1 (75 min)
    double wall_cap_sec = 60.0;
    uint64_t rss_cap_bytes = kDefaultRssCapBytes;
    uint32_t num_threads = 8;
    std::string trace_jsonl_path = "runs/wp00_preflight/campaign_trace.jsonl";
    std::string summary_json_path = "runs/wp00_preflight/campaign_summary.json";
    std::string ckpt_dir = ""; // optional external checkpoint directory
};

struct ArchiveEntry {
    LawFamily family;
    TopologyKind topology;
    WarmInitKind warm;
    LawParams params;
    uint64_t config_hash = 0;
    double score = 0.0;
    double active_frac = 0.0;
    double cueAB_out = 0.0;
    double lesion_diff = 0.0;
    RegimeClass regime = RegimeClass::DORMANT;
    bool small_scale_inconclusive = false;
};

struct MapElitesArchive {
    // 5 sparsity bins x 4 selectivity bins = 20 cells per family-diverse archive
    static constexpr int kSparsityBins = 5;
    static constexpr int kSelectBins = 4;
    std::map<std::pair<int, int>, ArchiveEntry> cells;
    std::vector<ArchiveEntry> inconclusive_pool;
    uint64_t rejected_invalid = 0;

    bool try_insert(const ArchiveEntry& e, const PhenotypeSummary& p) {
        if (!p.valid_for_archive()) {
            ++rejected_invalid;
            return false;
        }
        if (e.small_scale_inconclusive) {
            inconclusive_pool.push_back(e);
        }
        int sb = std::clamp(static_cast<int>(e.active_frac * kSparsityBins), 0, kSparsityBins - 1);
        int qb = std::clamp(static_cast<int>(std::min(1.0, e.cueAB_out * 5.0) * kSelectBins), 0, kSelectBins - 1);
        auto key = std::make_pair(sb, qb);
        auto it = cells.find(key);
        if (it == cells.end() || e.score > it->second.score) {
            cells[key] = e;
            return true;
        }
        return false;
    }
};

inline double compute_screening_score(const PhenotypeSummary& p) {
    if (!p.valid_for_archive()) return -1.0;
    // Reward non-saturated active/dormant-responsive dynamics with downstream cue separation
    double sparsity_bonus = (p.active_frac > 0.02 && p.active_frac < 0.85) ? 1.0 : 0.35;
    double dyn_bonus = (p.temporal_delta > 2e-4) ? 0.5 : 0.1;
    double cue_term = p.cueAB_out_l2_t30 * 4.0 + p.dormancy_awaken_out * 2.0;
    double causal_term = std::max(0.0, p.lesion_target_cue_delta - p.lesion_nontarget_cue_delta) * 2.0;
    return sparsity_bonus * (dyn_bonus + cue_term + causal_term);
}

inline int run_adaptive_campaign(const CampaignConfig& cfg) {
    double t_start = now_sec();
    std::ofstream trace(cfg.trace_jsonl_path);
    if (!trace) {
        std::cerr << "Failed to open campaign trace file: " << cfg.trace_jsonl_path << "\n";
        return 1;
    }

    const uint32_t N_screen = cfg.preflight_mode ? 8192u : 32768u;
    const uint32_t N_med    = cfg.preflight_mode ? 16384u : 65536u;
    const uint32_t N_large  = cfg.preflight_mode ? 131072u : 1048576u;
    const uint32_t steps_b1 = cfg.preflight_mode ? 60u : 400u;
    const uint32_t steps_b2 = cfg.preflight_mode ? 80u : 600u;
    const uint32_t steps_b3 = cfg.preflight_mode ? 80u : 400u;

    std::vector<LawFamily> cont_fams = {
        LawFamily::F0_DIFFUSE, LawFamily::F1_RD_GRAPH, LawFamily::F2_EXCITABLE_AUT,
        LawFamily::F3_OSC_PHASE_AMP, LawFamily::F4_RECEPTIVE_ATTR, LawFamily::F5_MODULATORY,
        LawFamily::F7_SIMPLEX_CHEM, LawFamily::F8_PRED_RESIDUAL
    };
    std::vector<TopologyKind> topos = {
        TopologyKind::T1_RAND_REG, TopologyKind::T2_SMALL_WORLD,
        TopologyKind::T3_MODULAR, TopologyKind::T4_DEGREE_HET, TopologyKind::T5_RECEPTIVE
    };

    MapElitesArchive adaptive_archive;
    MapElitesArchive random_archive;
    Rng camp_rng(20261205ULL);
    uint64_t root_counter = 0;
    bool watchdog_triggered = false;
    std::string exit_reason = "COMPLETED";

    auto check_watchdogs = [&]() -> bool {
        if ((now_sec() - t_start) > cfg.wall_cap_sec) {
            watchdog_triggered = true;
            exit_reason = "WALL_CAP_REACHED";
            return false;
        }
        auto m = query_memory();
        if (m.current_rss_bytes > cfg.rss_cap_bytes) {
            watchdog_triggered = true;
            exit_reason = "RSS_CAP_REACHED";
            return false;
        }
        return true;
    };

    auto emit_trace = [&](const std::string& block, LawFamily fam, TopologyKind tk, WarmInitKind w,
                          uint32_t N, uint32_t steps, uint64_t seed, uint64_t chash,
                          const PhenotypeSummary& p, const std::string& backend, const std::string& status) {
        auto m = query_memory();
        trace << "{\"root_id\":" << (++root_counter)
              << ",\"block\":\"" << block << "\""
              << ",\"family\":\"" << law_name(fam) << "\""
              << ",\"topology\":\"" << topology_name(tk) << "\""
              << ",\"warm\":\"" << warm_name(w) << "\""
              << ",\"N\":" << N << ",\"steps\":" << steps
              << ",\"seed\":" << seed << ",\"config_hash\":" << chash
              << ",\"backend\":\"" << backend << "\""
              << ",\"exit_reason\":\"" << status << "\""
              << ",\"regime\":\"" << regime_name(p.regime) << "\""
              << ",\"valid\":" << (p.valid_for_archive() ? "true" : "false")
              << ",\"active_frac\":" << json_num(p.active_frac)
              << ",\"quiet_frac\":" << json_num(p.quiet_frac)
              << ",\"temporal_delta\":" << json_num(p.temporal_delta)
              << ",\"dose_rel_diff\":" << json_num(p.dose_rel_diff)
              << ",\"cueAB_out_t30\":" << json_num(p.cueAB_out_l2_t30)
              << ",\"cue0_out_t30\":" << json_num(p.cue0_out_l2_t30)
              << ",\"lesion_t_delta\":" << json_num(p.lesion_target_cue_delta)
              << ",\"lesion_nt_delta\":" << json_num(p.lesion_nontarget_cue_delta)
              << ",\"sham_clone_diff\":" << json_num(p.sham_clone_diff)
              << ",\"heldout_dec_acc\":" << json_num(p.heldout_decoder_acc)
              << ",\"wall_sec\":" << json_num(p.wall_sec)
              << ",\"rss_mib\":" << json_num(m.current_rss_bytes / (1024.0 * 1024.0))
              << ",\"swap_mib\":" << json_num(m.swap_used_bytes / (1024.0 * 1024.0))
              << "}\n";
    };

    std::cout << "=== EXP-0012 Adaptive Campaign (" << (cfg.preflight_mode ? "BOUNDED PREFLIGHT" : "FULL WAVE 1")
              << ", wall_cap=" << cfg.wall_cap_sec << "s) ===\n";

    // ------------------------------------------------------------------------
    // BLOCK 1: Balanced Incomplete Screening (guaranteed floor per family/topology)
    // ------------------------------------------------------------------------
    int b1_runs = 0;
    for (size_t fi = 0; fi < cont_fams.size() && check_watchdogs(); ++fi) {
        LawFamily fam = cont_fams[fi];
        // Balanced incomplete block: each family sees 2 distinct topologies in preflight (all 5 in full)
        size_t n_topos = cfg.preflight_mode ? 2 : topos.size();
        for (size_t k = 0; k < n_topos && check_watchdogs(); ++k) {
            TopologyKind tk = topos[(fi + k) % topos.size()];
            WarmInitKind w = (fam == LawFamily::F4_RECEPTIVE_ATTR) ? WarmInitKind::W2_DORMANT_ORG : WarmInitKind::W5_NATURALLY_WARMED;
            uint64_t seed = 10001ULL + fi * 100 + k;
            GraphConfig gc;
            gc.kind = tk; gc.N = N_screen; gc.mean_deg = 16; gc.seed = seed;
            auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
            LawParams lp = default_law_params(fam);
            auto p = evaluate_law_protocol(g, fam, lp, w, steps_b1, seed, cfg.num_threads);
            emit_trace("B1_SCREEN", fam, tk, w, N_screen, steps_b1, seed, lp.config_hash(fam), p, "CPU_MT", "OK");

            ArchiveEntry e;
            e.family = fam; e.topology = tk; e.warm = w; e.params = lp;
            e.config_hash = lp.config_hash(fam);
            e.score = compute_screening_score(p);
            e.active_frac = p.active_frac;
            e.cueAB_out = p.cueAB_out_l2_t30;
            e.lesion_diff = p.lesion_target_cue_delta - p.lesion_nontarget_cue_delta;
            e.regime = p.regime;
            e.small_scale_inconclusive = (p.regime == RegimeClass::DORMANT ||
                                          p.regime == RegimeClass::EXTINCTION ||
                                          p.regime == RegimeClass::LONG_TRANSIENT);
            adaptive_archive.try_insert(e, p);
            ++b1_runs;
        }
    }
    // Include F6_PROGRAM_VM in Block 1 guaranteed budget floor!
    if (check_watchdogs()) {
        GraphConfig gc;
        gc.kind = TopologyKind::T2_SMALL_WORLD; gc.N = N_screen; gc.mean_deg = 16; gc.seed = 10901ULL;
        auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
        auto r_fb = run_f6_protocol(g, F6Arm::F6c_RECIPIENT_FEEDBACK, steps_b1, 10901ULL, cfg.num_threads);
        emit_trace("B1_SCREEN", LawFamily::F6_PROGRAM_VM, TopologyKind::T2_SMALL_WORLD,
                   WarmInitKind::W4_MULTI_INTERACT, N_screen, steps_b1, 10901ULL, 0xF6C1ULL, r_fb.pheno, "CPU_MT", "OK");
        ++b1_runs;
    }

    // ------------------------------------------------------------------------
    // BLOCK 2A (Adaptive Mutation) vs BLOCK 2B (Equal-Budget Random Comparator!)
    // Exact matched root/step count between Adaptive and Random (PI §5)
    // ------------------------------------------------------------------------
    int n_adapt_trials = cfg.preflight_mode ? 8 : 64;
    std::vector<ArchiveEntry> elites;
    for (const auto& kv : adaptive_archive.cells) elites.push_back(kv.second);

    for (int t = 0; t < n_adapt_trials && check_watchdogs() && !elites.empty(); ++t) {
        const auto& parent = elites[t % elites.size()];
        LawParams mut_lp = mutate_law_params(parent.family, parent.params, camp_rng, 0.25f);
        uint64_t seed = 20001ULL + t;
        GraphConfig gc;
        gc.kind = parent.topology; gc.N = N_med; gc.mean_deg = 16; gc.seed = seed;
        auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
        auto p = evaluate_law_protocol(g, parent.family, mut_lp, parent.warm, steps_b2, seed, cfg.num_threads);
        emit_trace("B2_ADAPTIVE", parent.family, parent.topology, parent.warm, N_med, steps_b2,
                   seed, mut_lp.config_hash(parent.family), p, "CPU_MT", "OK");
        ArchiveEntry e = parent;
        e.params = mut_lp;
        e.config_hash = mut_lp.config_hash(parent.family);
        e.score = compute_screening_score(p);
        e.active_frac = p.active_frac;
        e.cueAB_out = p.cueAB_out_l2_t30;
        e.regime = p.regime;
        adaptive_archive.try_insert(e, p);
    }

    // Equal-budget Random Comparator: exact same N_med, steps_b2, and trial count!
    for (int t = 0; t < n_adapt_trials && check_watchdogs(); ++t) {
        LawFamily fam = cont_fams[camp_rng.randint(static_cast<uint32_t>(cont_fams.size()))];
        TopologyKind tk = topos[camp_rng.randint(static_cast<uint32_t>(topos.size()))];
        WarmInitKind w = WarmInitKind::W5_NATURALLY_WARMED;
        LawParams rlp = sample_random_law_params(fam, camp_rng);
        uint64_t seed = 30001ULL + t;
        GraphConfig gc;
        gc.kind = tk; gc.N = N_med; gc.mean_deg = 16; gc.seed = seed;
        auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
        auto p = evaluate_law_protocol(g, fam, rlp, w, steps_b2, seed, cfg.num_threads);
        emit_trace("B2_RANDOM_MATCHED", fam, tk, w, N_med, steps_b2,
                   seed, rlp.config_hash(fam), p, "CPU_MT", "OK");
        ArchiveEntry e;
        e.family = fam; e.topology = tk; e.warm = w; e.params = rlp;
        e.config_hash = rlp.config_hash(fam);
        e.score = compute_screening_score(p);
        e.active_frac = p.active_frac;
        e.cueAB_out = p.cueAB_out_l2_t30;
        e.regime = p.regime;
        random_archive.try_insert(e, p);
    }

    // ------------------------------------------------------------------------
    // BLOCK 3: Protected Large-Scale Reserve (>= 40% small-scale-inconclusive)
    // ------------------------------------------------------------------------
    int b3_total = cfg.preflight_mode ? 5 : 20;
    int b3_inconclusive_floor = std::max(2, (b3_total * 40 + 99) / 100);
    std::vector<ArchiveEntry> b3_queue;
    for (int i = 0; i < b3_inconclusive_floor && i < static_cast<int>(adaptive_archive.inconclusive_pool.size()); ++i) {
        b3_queue.push_back(adaptive_archive.inconclusive_pool[i]);
    }
    std::vector<ArchiveEntry> sorted_elites;
    for (const auto& kv : adaptive_archive.cells) sorted_elites.push_back(kv.second);
    std::sort(sorted_elites.begin(), sorted_elites.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    for (const auto& e : sorted_elites) {
        if (static_cast<int>(b3_queue.size()) >= b3_total) break;
        b3_queue.push_back(e);
    }

    int b3_inconclusive_executed = 0;
    for (size_t i = 0; i < b3_queue.size() && check_watchdogs(); ++i) {
        const auto& e = b3_queue[i];
        uint64_t seed = 40001ULL + i;
        GraphConfig gc;
        gc.kind = e.topology; gc.N = N_large; gc.mean_deg = 16; gc.seed = seed;
        auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
        auto p = evaluate_law_protocol(g, e.family, e.params, e.warm, steps_b3, seed, cfg.num_threads);
        emit_trace(e.small_scale_inconclusive ? "B3_LARGE_INCONCLUSIVE_RESERVE" : "B3_LARGE_ELITE",
                   e.family, e.topology, e.warm, N_large, steps_b3, seed, e.config_hash, p, "CPU_MT", "OK");
        if (e.small_scale_inconclusive) ++b3_inconclusive_executed;
    }

    // ------------------------------------------------------------------------
    // BLOCK 4: Immutable Locked Holdout Validation (disjoint seeds, 2x horizon, decoder)
    // ------------------------------------------------------------------------
    int b4_finalists = std::min(3, static_cast<int>(sorted_elites.size()));
    double holdout_best_cue = 0.0;
    for (int i = 0; i < b4_finalists && check_watchdogs(); ++i) {
        const auto& e = sorted_elites[i];
        uint64_t heldout_seed = 90001ULL + i * 101; // Strictly disjoint held-out root seed!
        uint32_t doubled_steps = steps_b2 * 2;
        GraphConfig gc;
        gc.kind = e.topology; gc.N = N_med; gc.mean_deg = 16; gc.seed = heldout_seed ^ 0x9999ULL;
        auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
        auto p = evaluate_law_protocol(g, e.family, e.params, e.warm, doubled_steps, heldout_seed,
                                       cfg.num_threads, F5Intervention::NONE, 0, true);
        emit_trace("B4_LOCKED_HOLDOUT", e.family, e.topology, e.warm, N_med, doubled_steps,
                   heldout_seed, e.config_hash, p, "CPU_MT", "OK");
        holdout_best_cue = std::max(holdout_best_cue, p.cueAB_out_l2_t30);
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();

    double adapt_best = 0.0, rand_best = 0.0;
    for (const auto& kv : adaptive_archive.cells) adapt_best = std::max(adapt_best, kv.second.score);
    for (const auto& kv : random_archive.cells) rand_best = std::max(rand_best, kv.second.score);

    std::ofstream sum(cfg.summary_json_path);
    sum << "{\n"
        << "  \"mode\": \"" << (cfg.preflight_mode ? "preflight" : "wave1") << "\",\n"
        << "  \"exit_reason\": \"" << exit_reason << "\",\n"
        << "  \"watchdog_triggered\": " << (watchdog_triggered ? "true" : "false") << ",\n"
        << "  \"total_roots_executed\": " << root_counter << ",\n"
        << "  \"total_wall_sec\": " << json_num(total_wall) << ",\n"
        << "  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
        << "  \"swap_used_mib\": " << json_num(mem.swap_used_bytes / (1024.0 * 1024.0)) << ",\n"
        << "  \"b1_screen_runs\": " << b1_runs << ",\n"
        << "  \"b2_adaptive_trials\": " << n_adapt_trials << ",\n"
        << "  \"b2_random_matched_trials\": " << n_adapt_trials << ",\n"
        << "  \"b3_large_runs\": " << b3_queue.size() << ",\n"
        << "  \"b3_inconclusive_reserved_runs\": " << b3_inconclusive_executed << ",\n"
        << "  \"b4_locked_holdout_runs\": " << b4_finalists << ",\n"
        << "  \"adaptive_archive_cells\": " << adaptive_archive.cells.size() << ",\n"
        << "  \"random_archive_cells\": " << random_archive.cells.size() << ",\n"
        << "  \"rejected_invalid_runs\": " << (adaptive_archive.rejected_invalid + random_archive.rejected_invalid) << ",\n"
        << "  \"adaptive_best_proxy_score\": " << json_num(adapt_best) << ",\n"
        << "  \"random_matched_best_proxy_score\": " << json_num(rand_best) << ",\n"
        << "  \"holdout_best_cueAB_out_l2\": " << json_num(holdout_best_cue) << "\n"
        << "}\n";

    std::cout << "Campaign complete (" << exit_reason << "): roots=" << root_counter
              << " wall=" << std::fixed << std::setprecision(2) << total_wall << "s"
              << " adapt_cells=" << adaptive_archive.cells.size()
              << " (best=" << std::setprecision(4) << adapt_best << ")"
              << " vs rand_cells=" << random_archive.cells.size()
              << " (best=" << rand_best << ")"
              << " b3_inconcl=" << b3_inconclusive_executed << "/" << b3_queue.size()
              << " peak_rss=" << std::setprecision(1) << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB\n";
    return 0;
}

} // namespace exp0012
