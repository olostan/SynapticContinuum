#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include <map>
#include <set>

namespace exp0012 {

struct CampaignConfig {
    bool preflight_mode = true;
    double nominal_wall_sec = 45.0;   // 45s in preflight, 4500s (75 min) in full Wave 1
    double hard_wall_sec = 60.0;      // 60s in preflight, 5400s (90 min) in full Wave 1
    uint64_t rss_cap_bytes = kDefaultRssCapBytes;
    uint32_t num_threads = 8;
    std::string trace_jsonl_path = "runs/wp00_release_check/campaign_trace.jsonl";
    std::string summary_json_path = "runs/wp00_release_check/campaign_summary.json";
    std::string b4_manifest_path = "runs/wp00_release_check/b4_frozen_manifest.json";
    std::string artifact_dir = "";
    bool resume = false;
};

struct ArchiveEntry {
    LawFamily family = LawFamily::F1_RD_GRAPH;
    TopologyKind topology = TopologyKind::T2_SMALL_WORLD;
    WarmInitKind warm = WarmInitKind::W5_NATURALLY_WARMED;
    uint32_t mean_deg = 16;
    float topo_param = 0.15f; // rewiring_p or inter_mod_frac
    uint32_t relevant_N = 16384;
    LawParams params{};
    F6Arm f6_arm = F6Arm::F6c_RECIPIENT_FEEDBACK;
    std::vector<Program> f6_bank;
    uint64_t config_hash = 0;

    double score = 0.0;
    double active_frac = 0.0;
    double cueAB_out = 0.0;
    bool dose_balanced = false;
    bool selectivity_eligible = false;
    RegimeClass regime = RegimeClass::DORMANT;
    bool small_scale_inconclusive = false;
    bool from_b3_large = false;
};

struct MapElitesArchive {
    static constexpr int kSparsityBins = 5;
    static constexpr int kSelectBins = 4;
    // Keyed by (family, sparsity_bin, select_bin) to preserve genuine multi-family diversity!
    std::map<std::tuple<int, int, int>, ArchiveEntry> cells;
    std::map<int, std::vector<ArchiveEntry>> nontrivial_inconclusive_by_fam;
    uint64_t rejected_invalid = 0;
    uint64_t rejected_dose_unbalanced = 0;

    bool try_insert(const ArchiveEntry& e, const PhenotypeSummary& p) {
        if (!p.valid_for_archive() || !std::isfinite(e.score)) {
            ++rejected_invalid;
            return false;
        }
        if (!p.dose_balanced) {
            ++rejected_dose_unbalanced;
        }
        // Only NONTRIVIAL families (exclude passive F0_DIFFUSE control) enter B3 inconclusive reserve!
        if (e.small_scale_inconclusive && e.family != LawFamily::F0_DIFFUSE) {
            auto& vec = nontrivial_inconclusive_by_fam[static_cast<int>(e.family)];
            if (vec.size() < 8) vec.push_back(e);
        }
        int sb = std::clamp(static_cast<int>(e.active_frac * kSparsityBins), 0, kSparsityBins - 1);
        int qb = p.selectivity_eligible
                     ? std::clamp(static_cast<int>(std::min(1.0, e.cueAB_out * 6.0) * kSelectBins), 0, kSelectBins - 1)
                     : 0;
        auto key = std::make_tuple(static_cast<int>(e.family), sb, qb);
        auto it = cells.find(key);
        if (it == cells.end() || e.score > it->second.score) {
            cells[key] = e;
            return true;
        }
        return false;
    }

    std::vector<ArchiveEntry> all_elites() const {
        std::vector<ArchiveEntry> out;
        out.reserve(cells.size());
        for (const auto& kv : cells) out.push_back(kv.second);
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
        return out;
    }

    // Select family-diverse finalists (at most 1 per family first, prioritizing selectivity_eligible & non-noise)
    std::vector<ArchiveEntry> select_diverse_finalists(size_t max_k) const {
        auto sorted = all_elites();
        std::vector<ArchiveEntry> picked;
        std::set<int> used_fams;
        // Pass 1: best nontrivial entry per family (exclude F0_DIFFUSE from winning finalist slots)
        for (const auto& e : sorted) {
            if (e.family == LawFamily::F0_DIFFUSE) continue;
            if (e.regime == RegimeClass::NOISE || e.regime == RegimeClass::SATURATION) continue;
            if (used_fams.insert(static_cast<int>(e.family)).second) {
                picked.push_back(e);
                if (picked.size() >= max_k) return picked;
            }
        }
        // Pass 2: fill remaining slots if needed (still family-diverse)
        for (const auto& e : sorted) {
            if (e.family == LawFamily::F0_DIFFUSE) continue;
            if (used_fams.insert(static_cast<int>(e.family)).second) {
                picked.push_back(e);
                if (picked.size() >= max_k) return picked;
            }
        }
        return picked;
    }
};

// Artifact-resistant screening score (PI #2):
// - NOISE and SATURATION are strictly penalized (cannot win on RMS alone!)
// - Selectivity bonus is ONLY awarded when p.selectivity_eligible (dose_rel_diff <= 0.05)
// - Uses signed selective lesion loss when lesion_matched_count > 0
inline double compute_screening_score(const PhenotypeSummary& p, WarmInitKind w) {
    if (!p.valid_for_archive()) return -1.0;
    if (p.regime == RegimeClass::NOISE || p.regime == RegimeClass::SATURATION) {
        return 0.02; // Strictly suppressed so noise/saturation cannot dominate archive
    }
    double dyn_base = 0.0;
    if (p.regime == RegimeClass::ACTIVE_DYNAMIC || p.regime == RegimeClass::OSCILLATOR) {
        // Reward intermediate sparsity (peaks around active_frac = 0.25..0.55)
        double sp = 1.0 - std::min(1.0, std::abs(p.active_frac - 0.35) / 0.55);
        dyn_base = 0.25 + 0.35 * sp;
    } else if (w == WarmInitKind::W2_DORMANT_ORG && p.quiet_frac > 0.90) {
        dyn_base = 0.20; // Useful dormancy is NOT penalized
    } else if (p.regime == RegimeClass::FIXED_POINT || p.regime == RegimeClass::LONG_TRANSIENT) {
        dyn_base = 0.08;
    } else {
        dyn_base = 0.03;
    }

    double sel_bonus = 0.0;
    if (p.selectivity_eligible) {
        sel_bonus += std::min(2.0, p.cueAB_out_l2_t30 * 5.0);
        if (w == WarmInitKind::W2_DORMANT_ORG) {
            sel_bonus += std::min(1.0, p.dormancy_awaken_out * 2.0);
        }
        if (p.lesion_matched_count > 0 &&
            std::isfinite(p.lesion_target_signed_loss) &&
            std::isfinite(p.lesion_nontarget_signed_loss)) {
            double signed_sel = p.lesion_target_signed_loss - p.lesion_nontarget_signed_loss;
            if (signed_sel > 0.0) sel_bonus += std::min(1.0, signed_sel * 3.0);
        }
    }
    return dyn_base + sel_bonus;
}

inline uint64_t hash_f6_bank(const std::vector<Program>& bank) {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& p : bank) h = fnv1a_64(&p.hash, sizeof(p.hash), h);
    return h;
}

inline uint64_t count_existing_jsonl_lines(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return 0;
    uint64_t cnt = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) ++cnt;
    }
    return cnt;
}

inline int run_adaptive_campaign(const CampaignConfig& cfg) {
    double t_start = now_sec();
    auto mem0 = query_memory();

    Watchdog wd;
    wd.start_sec = t_start;
    wd.deadline_sec = t_start + cfg.hard_wall_sec;
    wd.rss_cap_bytes = cfg.rss_cap_bytes;
    wd.baseline_swap_bytes = mem0.swap_used_bytes;

    // Root-level restart-from-last-completed-root support (PI #3)
    uint64_t resume_skip_roots = cfg.resume ? count_existing_jsonl_lines(cfg.trace_jsonl_path) : 0;
    std::ofstream trace(cfg.trace_jsonl_path, cfg.resume ? std::ios::app : std::ios::trunc);
    if (!trace) {
        std::cerr << "Failed to open campaign trace file: " << cfg.trace_jsonl_path << "\n";
        return 1;
    }

    // Per-block wall deadlines (fractions of nominal_wall_sec: B1=25%, B2=30%, B3=28%, B4=17%)
    const double d_b1 = t_start + cfg.nominal_wall_sec * 0.25;
    const double d_b2 = t_start + cfg.nominal_wall_sec * 0.55;
    const double d_b3 = t_start + cfg.nominal_wall_sec * 0.83;
    const double d_b4 = t_start + cfg.nominal_wall_sec * 1.00;

    // Scale ladder
    const uint32_t N_b1    = cfg.preflight_mode ? 4096u   : 32768u;
    const uint32_t N_b2    = cfg.preflight_mode ? 8192u   : 65536u;
    const uint32_t N_b3_1m = cfg.preflight_mode ? 65536u  : 1048576u;
    const uint32_t N_b3_4m = cfg.preflight_mode ? 131072u : 4194304u;
    const uint32_t steps_b1 = cfg.preflight_mode ? 50u : 300u;
    const uint32_t steps_b2 = cfg.preflight_mode ? 60u : 500u;
    const uint32_t steps_b3 = cfg.preflight_mode ? 60u : 300u;

    std::vector<LawFamily> cont_fams = {
        LawFamily::F0_DIFFUSE, LawFamily::F1_RD_GRAPH, LawFamily::F2_EXCITABLE_AUT,
        LawFamily::F3_OSC_PHASE_AMP, LawFamily::F4_RECEPTIVE_ATTR, LawFamily::F5_MODULATORY,
        LawFamily::F7_SIMPLEX_CHEM, LawFamily::F8_PRED_RESIDUAL
    };
    std::vector<TopologyKind> all_topos = {
        TopologyKind::T0_LATTICE_2D, TopologyKind::T1_RAND_REG, TopologyKind::T2_SMALL_WORLD,
        TopologyKind::T3_MODULAR, TopologyKind::T4_DEGREE_HET, TopologyKind::T5_RECEPTIVE
    };
    std::vector<uint32_t> deg_choices = {8u, 16u, 32u};
    std::vector<float> topo_param_choices = {0.05f, 0.15f, 0.30f};

    MapElitesArchive archive;
    Rng camp_rng(20261205ULL);

    uint64_t root_seq = 0;
    uint64_t b1_exec = 0, b1_f6_exec = 0;
    uint64_t b2_adapt_exec = 0, b2_rand_exec = 0, b2_f6_exec = 0;
    uint64_t b3_exec = 0, b3_inconcl_exec = 0, b3_4m_exec = 0, b3_f6_exec = 0;
    uint64_t b4_exec = 0, b4_f6_exec = 0;
    double b2_adapt_best = 0.0, b2_rand_best = 0.0;
    double b2_adapt_wall = 0.0, b2_rand_wall = 0.0;
    double b4_best_cue = 0.0;
    std::string final_exit = "COMPLETED";

    auto emit_row = [&](const std::string& block, const ArchiveEntry& e,
                        uint32_t N, uint32_t steps, uint64_t gseed, uint64_t iseed,
                        const PhenotypeSummary& p, const std::string& backend,
                        uint64_t f6_eff_copies = 0, uint32_t f6_uniq = 0) {
        auto m = query_memory();
        trace << "{\"root_id\":" << root_seq
              << ",\"block\":\"" << block << "\""
              << ",\"family\":\"" << law_name(e.family) << "\""
              << ",\"topology\":\"" << topology_name(e.topology) << "\""
              << ",\"warm\":\"" << warm_name(e.warm) << "\""
              << ",\"N\":" << N << ",\"deg\":" << e.mean_deg
              << ",\"topo_param\":" << json_num(e.topo_param)
              << ",\"steps\":" << steps
              << ",\"graph_seed\":" << gseed << ",\"init_seed\":" << iseed
              << ",\"formula_variant\":" << e.params.formula_variant
              << ",\"p0\":" << json_num(e.params.p0)
              << ",\"p1\":" << json_num(e.params.p1)
              << ",\"p2\":" << json_num(e.params.p2)
              << ",\"p3\":" << json_num(e.params.p3)
              << ",\"f6_arm\":\"" << (e.family == LawFamily::F6_PROGRAM_VM ? f6_arm_name(e.f6_arm) : "NA") << "\""
              << ",\"config_hash\":" << e.config_hash
              << ",\"backend\":\"" << backend << "\""
              << ",\"exit_reason\":\"" << p.exit_reason << "\""
              << ",\"regime\":\"" << regime_name(p.regime) << "\""
              << ",\"valid_dynamics\":" << (p.valid_dynamics() ? "true" : "false")
              << ",\"dose_balanced\":" << (p.dose_balanced ? "true" : "false")
              << ",\"selectivity_eligible\":" << (p.selectivity_eligible ? "true" : "false")
              << ",\"score\":" << json_num(e.score)
              << ",\"active_frac\":" << json_num(p.active_frac)
              << ",\"quiet_frac\":" << json_num(p.quiet_frac)
              << ",\"temporal_delta\":" << json_num(p.temporal_delta)
              << ",\"dose_A\":" << json_num(p.realized_dose_A)
              << ",\"dose_B\":" << json_num(p.realized_dose_B)
              << ",\"dose_rel_diff\":" << json_num(p.dose_rel_diff)
              << ",\"cueAB_out_t15\":" << json_num(p.cueAB_out_l2_t15)
              << ",\"cueAB_out_t30\":" << json_num(p.cueAB_out_l2_t30)
              << ",\"cue0_out_t30\":" << json_num(p.cue0_out_l2_t30)
              << ",\"within_root_sep_proxy\":" << (p.within_root_sep_proxy >= 0.0 ? json_num(p.within_root_sep_proxy) : "null")
              << ",\"lesion_matched_count\":" << p.lesion_matched_count
              << ",\"lesion_t_signed_loss\":" << json_num(p.lesion_target_signed_loss)
              << ",\"lesion_nt_signed_loss\":" << json_num(p.lesion_nontarget_signed_loss)
              << ",\"sham_clone_diff\":" << json_num(p.sham_clone_diff)
              << ",\"f6_eff_copies\":" << f6_eff_copies
              << ",\"f6_uniq_progs\":" << f6_uniq
              << ",\"wall_sec\":" << json_num(p.wall_sec)
              << ",\"elapsed_sec\":" << json_num(now_sec() - t_start)
              << ",\"rss_mib\":" << json_num(m.current_rss_bytes / (1024.0 * 1024.0))
              << ",\"swap_delta_mib\":" << json_num(wd.swap_delta_mib())
              << "}\n";
        trace.flush(); // Durable append after every completed root!
    };

    auto eval_entry = [&](const std::string& block, ArchiveEntry& e, uint32_t N, uint32_t steps,
                          uint64_t gseed, uint64_t iseed, bool run_within_proxy,
                          const YokedSchedule* yoked_sched = nullptr,
                          YokedSchedule* out_sched = nullptr) -> bool {
        ++root_seq;
        if (root_seq <= resume_skip_roots) return true; // Root-level resume skip
        if (!wd.check(static_cast<uint64_t>(N) * 80ULL)) {
            final_exit = wd.tripped_rss ? "RSS_CAP_REACHED" : "HARD_WALL_CAP_REACHED";
            return false;
        }
        GraphConfig gc;
        gc.kind = e.topology;
        gc.N = N;
        gc.mean_deg = e.mean_deg;
        gc.rewiring_p = e.topo_param;
        gc.inter_mod_frac = e.topo_param;
        gc.unit_weights = (N >= 4000000); // save 4B/edge at 4M
        gc.seed = gseed;
        auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);

        if (e.family == LawFamily::F6_PROGRAM_VM) {
            std::vector<Program> final_bank;
            auto f6r = run_f6_protocol(g, e.f6_arm, steps, iseed, cfg.num_threads,
                                       yoked_sched, e.f6_bank.empty() ? nullptr : &e.f6_bank,
                                       &final_bank, &wd);
            if (!final_bank.empty()) e.f6_bank = std::move(final_bank);
            if (out_sched) *out_sched = f6r.schedule;
            e.config_hash = hash_f6_bank(e.f6_bank);
            e.score = compute_screening_score(f6r.pheno, e.warm);
            e.active_frac = f6r.pheno.active_frac;
            e.cueAB_out = f6r.pheno.cueAB_out_l2_t30;
            e.dose_balanced = f6r.pheno.dose_balanced;
            e.selectivity_eligible = f6r.pheno.selectivity_eligible;
            e.regime = f6r.pheno.regime;
            e.small_scale_inconclusive = (f6r.pheno.regime == RegimeClass::DORMANT ||
                                          f6r.pheno.regime == RegimeClass::EXTINCTION ||
                                          f6r.pheno.regime == RegimeClass::FIXED_POINT ||
                                          f6r.pheno.regime == RegimeClass::LONG_TRANSIENT);
            emit_row(block, e, N, steps, gseed, iseed, f6r.pheno, "CPU_MT",
                     f6r.effective_copies, f6r.unique_programs);
            archive.try_insert(e, f6r.pheno);
            if (f6r.pheno.aborted_watchdog) {
                final_exit = f6r.pheno.exit_reason;
                return false;
            }
            return true;
        } else {
            e.config_hash = e.params.config_hash(e.family);
            auto p = evaluate_law_protocol(g, e.family, e.params, e.warm, steps, iseed,
                                           cfg.num_threads, F5Intervention::NONE, 0,
                                           run_within_proxy, &wd);
            e.score = compute_screening_score(p, e.warm);
            e.active_frac = p.active_frac;
            e.cueAB_out = p.cueAB_out_l2_t30;
            e.dose_balanced = p.dose_balanced;
            e.selectivity_eligible = p.selectivity_eligible;
            e.regime = p.regime;
            e.small_scale_inconclusive = (p.regime == RegimeClass::DORMANT ||
                                          p.regime == RegimeClass::EXTINCTION ||
                                          p.regime == RegimeClass::FIXED_POINT ||
                                          p.regime == RegimeClass::LONG_TRANSIENT);
            emit_row(block, e, N, steps, gseed, iseed, p, "CPU_MT");
            archive.try_insert(e, p);
            if (p.aborted_watchdog) {
                final_exit = p.exit_reason;
                return false;
            }
            return true;
        }
    };

    std::cout << "=== EXP-0012 Wave 1 Adaptive Campaign ("
              << (cfg.preflight_mode ? "RELEASE-CHECK PREFLIGHT" : "FULL WAVE 1")
              << " | nominal=" << cfg.nominal_wall_sec << "s hard=" << cfg.hard_wall_sec << "s) ===\n";

    // ========================================================================
    // BLOCK 1: Broad Diverse Screening (All 9 families incl. F6, T0-T5, varied deg/warm/formula)
    // ========================================================================
    const std::vector<WarmInitKind> warm_cycle = {
        WarmInitKind::W5_NATURALLY_WARMED, WarmInitKind::W1_SHUFFLED_WARM,
        WarmInitKind::W2_DORMANT_ORG, WarmInitKind::W4_MULTI_INTERACT, WarmInitKind::W0_COLD
    };
    size_t b1_topos_per_fam = cfg.preflight_mode ? 2 : 6;
    size_t b1_roots_per_cell = cfg.preflight_mode ? 1 : 2;

    for (size_t fi = 0; fi < cont_fams.size() && now_sec() < d_b1; ++fi) {
        LawFamily fam = cont_fams[fi];
        for (size_t ti = 0; ti < b1_topos_per_fam && now_sec() < d_b1; ++ti) {
            TopologyKind tk = all_topos[(fi + ti) % all_topos.size()];
            uint32_t deg = deg_choices[(fi + ti) % deg_choices.size()];
            float tp = topo_param_choices[(fi + ti) % topo_param_choices.size()];
            WarmInitKind w = (fam == LawFamily::F4_RECEPTIVE_ATTR && ti == 0)
                                 ? WarmInitKind::W2_DORMANT_ORG
                                 : warm_cycle[(fi + ti) % warm_cycle.size()];
            for (size_t r = 0; r < b1_roots_per_cell && now_sec() < d_b1; ++r) {
                ArchiveEntry e;
                e.family = fam; e.topology = tk; e.warm = w;
                e.mean_deg = deg; e.topo_param = tp; e.relevant_N = N_b1;
                e.params = default_law_params(fam, static_cast<uint32_t>((ti + r) % 4));
                uint64_t seed = 10001ULL + fi * 1000 + ti * 31 + r * 7;
                if (!eval_entry("B1_SCREEN", e, N_b1, steps_b1, seed, seed + 17, false)) goto finish_campaign;
                ++b1_exec;
            }
        }
    }

    // Dedicated F6 Block 1 floor: F6a, F6c_RECIPIENT_FEEDBACK, F6_CTL_SHUFFLED_FB, F6_CTL_YOKED_REINF
    {
        std::vector<TopologyKind> f6_topos = cfg.preflight_mode
            ? std::vector<TopologyKind>{TopologyKind::T2_SMALL_WORLD}
            : std::vector<TopologyKind>{TopologyKind::T2_SMALL_WORLD, TopologyKind::T3_MODULAR, TopologyKind::T4_DEGREE_HET};
        for (size_t ti = 0; ti < f6_topos.size() && now_sec() < d_b1; ++ti) {
            YokedSchedule fb_sched;
            std::vector<F6Arm> arms = {F6Arm::F6a_FROZEN_MIX, F6Arm::F6c_RECIPIENT_FEEDBACK,
                                       F6Arm::F6_CTL_SHUFFLED_FB, F6Arm::F6_CTL_YOKED_REINF};
            for (size_t ai = 0; ai < arms.size() && now_sec() < d_b1; ++ai) {
                ArchiveEntry e;
                e.family = LawFamily::F6_PROGRAM_VM;
                e.topology = f6_topos[ti];
                e.warm = WarmInitKind::W4_MULTI_INTERACT;
                e.mean_deg = 16; e.topo_param = 0.15f; e.relevant_N = N_b1;
                e.f6_arm = arms[ai];
                uint64_t seed = 19001ULL + ti * 100 + ai * 13;
                bool ok = eval_entry("B1_SCREEN_F6", e, N_b1, steps_b1, seed, seed, false,
                                     (arms[ai] == F6Arm::F6_CTL_YOKED_REINF) ? &fb_sched : nullptr,
                                     (arms[ai] == F6Arm::F6c_RECIPIENT_FEEDBACK) ? &fb_sched : nullptr);
                if (!ok) goto finish_campaign;
                ++b1_exec; ++b1_f6_exec;
            }
        }
    }
    std::cout << "  [B1 done] exec=" << b1_exec << " (F6=" << b1_f6_exec << ") archive_cells="
              << archive.cells.size() << " elapsed=" << std::fixed << std::setprecision(1) << (now_sec() - t_start) << "s\n";

    // ========================================================================
    // BLOCK 2: Iterative Adaptive Discovery (with refreshed archive parents + F6 outer evo)
    //          PAIRED with Equal-Budget Random Comparator (like-for-like opportunity set)
    // ========================================================================
    {
        int max_b2_pairs = cfg.preflight_mode ? 6 : 200; // Strictly bounded by per-block deadline d_b2!
        for (int iter = 0; iter < max_b2_pairs && now_sec() < d_b2; ++iter) {
            // Refresh elites from archive every iteration! (PI #1)
            auto elites = archive.all_elites();
            if (elites.empty()) break;

            // --- 2A: Adaptive trial (every 4th trial is protected F6 program-bank mutation!) ---
            double ta0 = now_sec();
            ArchiveEntry adapt_e;
            if (iter % 4 == 3) {
                // Find best F6 elite or start from seeded motifs
                adapt_e.family = LawFamily::F6_PROGRAM_VM;
                adapt_e.topology = all_topos[1 + (iter % 4)];
                adapt_e.warm = WarmInitKind::W4_MULTI_INTERACT;
                adapt_e.mean_deg = deg_choices[iter % deg_choices.size()];
                adapt_e.topo_param = topo_param_choices[iter % topo_param_choices.size()];
                adapt_e.relevant_N = N_b2;
                adapt_e.f6_arm = F6Arm::F6b_OUTER_EVO;
                for (const auto& el : elites) {
                    if (el.family == LawFamily::F6_PROGRAM_VM && !el.f6_bank.empty()) {
                        adapt_e.f6_bank = el.f6_bank;
                        break;
                    }
                }
                if (adapt_e.f6_bank.empty()) adapt_e.f6_bank = build_seeded_motifs();
                uint64_t lid = 7000 + iter * 10;
                size_t slot = camp_rng.randint(static_cast<uint32_t>(adapt_e.f6_bank.size()));
                adapt_e.f6_bank[slot] = mutate_program(adapt_e.f6_bank[slot], camp_rng, lid);
                ++b2_f6_exec;
            } else {
                // Pick diverse parent from top-12 elites
                size_t pick_cap = std::min<size_t>(12, elites.size());
                adapt_e = elites[camp_rng.randint(static_cast<uint32_t>(pick_cap))];
                if (adapt_e.family == LawFamily::F6_PROGRAM_VM) {
                    adapt_e.f6_arm = F6Arm::F6b_OUTER_EVO;
                } else {
                    adapt_e.params = mutate_law_params(adapt_e.family, adapt_e.params, camp_rng, 0.25f);
                }
                adapt_e.relevant_N = N_b2;
            }
            uint64_t aseed = 20001ULL + iter * 29;
            if (!eval_entry("B2_ADAPTIVE", adapt_e, N_b2, steps_b2, aseed, aseed + 3, false)) goto finish_campaign;
            b2_adapt_wall += (now_sec() - ta0);
            ++b2_adapt_exec;
            if (adapt_e.score > b2_adapt_best) b2_adapt_best = adapt_e.score;

            if (now_sec() >= d_b2) break;

            // --- 2B: Equal-Budget Random Comparator (exact matched family/F6 opportunity set!) ---
            double tr0 = now_sec();
            ArchiveEntry rand_e;
            rand_e.topology = all_topos[camp_rng.randint(static_cast<uint32_t>(all_topos.size()))];
            rand_e.mean_deg = deg_choices[camp_rng.randint(static_cast<uint32_t>(deg_choices.size()))];
            rand_e.topo_param = topo_param_choices[camp_rng.randint(static_cast<uint32_t>(topo_param_choices.size()))];
            rand_e.relevant_N = N_b2;
            if (iter % 4 == 3) {
                rand_e.family = LawFamily::F6_PROGRAM_VM;
                rand_e.warm = WarmInitKind::W4_MULTI_INTERACT;
                rand_e.f6_arm = F6Arm::F6_CTL_RANDOM_BANK;
            } else {
                rand_e.family = cont_fams[camp_rng.randint(static_cast<uint32_t>(cont_fams.size()))];
                rand_e.warm = warm_cycle[camp_rng.randint(static_cast<uint32_t>(warm_cycle.size()))];
                rand_e.params = sample_random_law_params(rand_e.family, camp_rng);
            }
            uint64_t rseed = 30001ULL + iter * 31;
            // Note: random comparator runs are logged & scored separately (do NOT pollute adaptive archive!)
            ++root_seq;
            if (root_seq > resume_skip_roots) {
                if (!wd.check(static_cast<uint64_t>(N_b2) * 80ULL)) {
                    final_exit = wd.tripped_rss ? "RSS_CAP_REACHED" : "HARD_WALL_CAP_REACHED";
                    goto finish_campaign;
                }
                GraphConfig gc;
                gc.kind = rand_e.topology; gc.N = N_b2; gc.mean_deg = rand_e.mean_deg;
                gc.rewiring_p = rand_e.topo_param; gc.inter_mod_frac = rand_e.topo_param; gc.seed = rseed;
                auto g = build_graph(gc, nullptr, cfg.rss_cap_bytes);
                if (rand_e.family == LawFamily::F6_PROGRAM_VM) {
                    auto f6r = run_f6_protocol(g, F6Arm::F6_CTL_RANDOM_BANK, steps_b2, rseed + 5, cfg.num_threads, nullptr, nullptr, nullptr, &wd);
                    rand_e.score = compute_screening_score(f6r.pheno, rand_e.warm);
                    emit_row("B2_RANDOM_MATCHED", rand_e, N_b2, steps_b2, rseed, rseed + 5, f6r.pheno, "CPU_MT", f6r.effective_copies, f6r.unique_programs);
                    if (f6r.pheno.aborted_watchdog) { final_exit = f6r.pheno.exit_reason; goto finish_campaign; }
                } else {
                    rand_e.config_hash = rand_e.params.config_hash(rand_e.family);
                    auto p = evaluate_law_protocol(g, rand_e.family, rand_e.params, rand_e.warm, steps_b2, rseed + 5, cfg.num_threads, F5Intervention::NONE, 0, false, &wd);
                    rand_e.score = compute_screening_score(p, rand_e.warm);
                    emit_row("B2_RANDOM_MATCHED", rand_e, N_b2, steps_b2, rseed, rseed + 5, p, "CPU_MT");
                    if (p.aborted_watchdog) { final_exit = p.exit_reason; goto finish_campaign; }
                }
            }
            b2_rand_wall += (now_sec() - tr0);
            ++b2_rand_exec;
            if (rand_e.score > b2_rand_best) b2_rand_best = rand_e.score;
        }
    }
    std::cout << "  [B2 done] adapt=" << b2_adapt_exec << " (best=" << std::setprecision(4) << b2_adapt_best
              << ", " << std::setprecision(1) << b2_adapt_wall << "s) vs rand=" << b2_rand_exec
              << " (best=" << std::setprecision(4) << b2_rand_best << ", " << std::setprecision(1) << b2_rand_wall
              << "s) F6=" << b2_f6_exec << "\n";

    // ========================================================================
    // BLOCK 3: Protected Large-Scale Exploration (1M + 4M, >=40% NONTRIVIAL inconclusive reserve)
    //          Results feed back into archive so B4 validates large-scale winners at relevant N!
    // ========================================================================
    {
        size_t b3_target = cfg.preflight_mode ? 5 : 30;
        size_t inconcl_floor = std::max<size_t>(2, (b3_target * 40 + 99) / 100);
        std::vector<ArchiveEntry> b3_queue;

        // Round-robin across NONTRIVIAL families in inconclusive pool (no single family hogs reserve!)
        bool added = true;
        size_t round_idx = 0;
        while (b3_queue.size() < inconcl_floor && added) {
            added = false;
            for (const auto& kv : archive.nontrivial_inconclusive_by_fam) {
                if (round_idx < kv.second.size()) {
                    ArchiveEntry cand = kv.second[round_idx];
                    cand.small_scale_inconclusive = true;
                    b3_queue.push_back(cand);
                    added = true;
                    if (b3_queue.size() >= inconcl_floor) break;
                }
            }
            ++round_idx;
        }
        // Add diverse top elites (including F6!)
        auto div_elites = archive.select_diverse_finalists(b3_target);
        for (auto e : div_elites) {
            if (b3_queue.size() >= b3_target) break;
            e.small_scale_inconclusive = false;
            b3_queue.push_back(e);
        }

        for (size_t i = 0; i < b3_queue.size() && now_sec() < d_b3; ++i) {
            ArchiveEntry e = b3_queue[i];
            // Include affordable 4M runs for top continuous candidates (every 5th run when not F6)
            bool use_4m = (!cfg.preflight_mode || i == b3_queue.size() - 1) &&
                          (i % 5 == 4) && (e.family != LawFamily::F6_PROGRAM_VM);
            uint32_t N_run = use_4m ? N_b3_4m : N_b3_1m;
            uint32_t st_run = use_4m ? (steps_b3 / 2) : steps_b3;
            e.relevant_N = N_run;
            e.from_b3_large = true;
            uint64_t seed = 40001ULL + i * 53;
            std::string btag = e.small_scale_inconclusive
                                   ? (use_4m ? "B3_4M_INCONCLUSIVE_RESERVE" : "B3_1M_INCONCLUSIVE_RESERVE")
                                   : (use_4m ? "B3_4M_ELITE" : "B3_1M_ELITE");
            if (!eval_entry(btag, e, N_run, st_run, seed, seed + 11, false)) goto finish_campaign;
            ++b3_exec;
            if (e.small_scale_inconclusive) ++b3_inconcl_exec;
            if (use_4m) ++b3_4m_exec;
            if (e.family == LawFamily::F6_PROGRAM_VM) ++b3_f6_exec;
        }
    }
    std::cout << "  [B3 done] exec=" << b3_exec << " (inconcl=" << b3_inconcl_exec
              << ", 4M=" << b3_4m_exec << ", F6=" << b3_f6_exec << ")\n";

    // ========================================================================
    // BLOCK 4: Freeze Manifest & Immutable Locked Holdout Validation
    //          (Family-diverse finalists incl. F6, validated at relevant N & 2x horizon)
    // ========================================================================
    {
        size_t n_fin = cfg.preflight_mode ? 4 : 8;
        auto finalists = archive.select_diverse_finalists(n_fin);

        // Freeze B4 manifest BEFORE running holdout (PI #3)
        if (!cfg.b4_manifest_path.empty()) {
            std::ofstream mf(cfg.b4_manifest_path);
            mf << "{\n  \"frozen_at_elapsed_sec\": " << json_num(now_sec() - t_start)
               << ",\n  \"finalists\": [\n";
            for (size_t i = 0; i < finalists.size(); ++i) {
                const auto& f = finalists[i];
                mf << "    {\"rank\":" << (i + 1)
                   << ",\"family\":\"" << law_name(f.family) << "\""
                   << ",\"topology\":\"" << topology_name(f.topology) << "\""
                   << ",\"warm\":\"" << warm_name(f.warm) << "\""
                   << ",\"relevant_N\":" << f.relevant_N
                   << ",\"deg\":" << f.mean_deg
                   << ",\"formula_variant\":" << f.params.formula_variant
                   << ",\"p0\":" << json_num(f.params.p0)
                   << ",\"p1\":" << json_num(f.params.p1)
                   << ",\"p2\":" << json_num(f.params.p2)
                   << ",\"p3\":" << json_num(f.params.p3)
                   << ",\"config_hash\":" << f.config_hash
                   << ",\"discovery_score\":" << json_num(f.score)
                   << ",\"from_b3_large\":" << (f.from_b3_large ? "true" : "false") << "}"
                   << (i + 1 < finalists.size() ? ",\n" : "\n");
            }
            mf << "  ]\n}\n";
        }

        size_t b4_roots = cfg.preflight_mode ? 1 : 3; // multiple disjoint held-out roots per finalist in Wave 1!
        for (size_t i = 0; i < finalists.size() && now_sec() < d_b4; ++i) {
            for (size_t r = 0; r < b4_roots && now_sec() < d_b4; ++r) {
                ArchiveEntry e = finalists[i];
                uint32_t val_N = std::min(e.relevant_N, cfg.preflight_mode ? 65536u : 1048576u);
                uint32_t doubled_steps = (val_N >= 1048576u) ? (steps_b3 * 2) : (steps_b2 * 2);
                uint64_t hseed = 90001ULL + i * 1009 + r * 101;
                if (!eval_entry("B4_LOCKED_HOLDOUT", e, val_N, doubled_steps, hseed ^ 0x9999ULL, hseed, true)) goto finish_campaign;
                ++b4_exec;
                if (e.family == LawFamily::F6_PROGRAM_VM) ++b4_f6_exec;
                if (e.selectivity_eligible && e.cueAB_out > b4_best_cue) b4_best_cue = e.cueAB_out;
            }
        }
    }

finish_campaign:
    double total_wall = now_sec() - t_start;
    auto mem = query_memory();

    std::ofstream sum(cfg.summary_json_path);
    sum << "{\n"
        << "  \"mode\": \"" << (cfg.preflight_mode ? "release_check" : "wave1") << "\",\n"
        << "  \"exit_reason\": \"" << final_exit << "\",\n"
        << "  \"watchdog_tripped_wall\": " << (wd.tripped_wall ? "true" : "false") << ",\n"
        << "  \"watchdog_tripped_rss\": " << (wd.tripped_rss ? "true" : "false") << ",\n"
        << "  \"total_roots_executed\": " << (b1_exec + b2_adapt_exec + b2_rand_exec + b3_exec + b4_exec) << ",\n"
        << "  \"total_wall_sec\": " << json_num(total_wall) << ",\n"
        << "  \"nominal_wall_sec\": " << json_num(cfg.nominal_wall_sec) << ",\n"
        << "  \"hard_wall_sec\": " << json_num(cfg.hard_wall_sec) << ",\n"
        << "  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
        << "  \"swap_delta_mib\": " << json_num(wd.swap_delta_mib()) << ",\n"
        << "  \"b1_executed\": " << b1_exec << ",\n"
        << "  \"b1_f6_executed\": " << b1_f6_exec << ",\n"
        << "  \"b2_adaptive_executed\": " << b2_adapt_exec << ",\n"
        << "  \"b2_random_matched_executed\": " << b2_rand_exec << ",\n"
        << "  \"b2_f6_executed\": " << b2_f6_exec << ",\n"
        << "  \"b2_adaptive_wall_sec\": " << json_num(b2_adapt_wall) << ",\n"
        << "  \"b2_random_matched_wall_sec\": " << json_num(b2_rand_wall) << ",\n"
        << "  \"b2_adaptive_only_best_score\": " << json_num(b2_adapt_best) << ",\n"
        << "  \"b2_random_matched_only_best_score\": " << json_num(b2_rand_best) << ",\n"
        << "  \"b3_executed\": " << b3_exec << ",\n"
        << "  \"b3_inconclusive_reserved_executed\": " << b3_inconcl_exec << ",\n"
        << "  \"b3_4m_executed\": " << b3_4m_exec << ",\n"
        << "  \"b3_f6_executed\": " << b3_f6_exec << ",\n"
        << "  \"b4_holdout_executed\": " << b4_exec << ",\n"
        << "  \"b4_f6_executed\": " << b4_f6_exec << ",\n"
        << "  \"archive_cells\": " << archive.cells.size() << ",\n"
        << "  \"rejected_invalid_runs\": " << archive.rejected_invalid << ",\n"
        << "  \"dose_unbalanced_runs\": " << archive.rejected_dose_unbalanced << ",\n"
        << "  \"b4_best_dose_balanced_cueAB_out\": " << json_num(b4_best_cue) << "\n"
        << "}\n";

    std::cout << "=== Campaign finished (" << final_exit << ") | roots="
              << (b1_exec + b2_adapt_exec + b2_rand_exec + b3_exec + b4_exec)
              << " | wall=" << std::fixed << std::setprecision(2) << total_wall << "s"
              << " | B1=" << b1_exec << "(F6:" << b1_f6_exec << ")"
              << " B2=" << b2_adapt_exec << "v" << b2_rand_exec << "(F6:" << b2_f6_exec << ")"
              << " B3=" << b3_exec << "(inc:" << b3_inconcl_exec << ",4M:" << b3_4m_exec << ",F6:" << b3_f6_exec << ")"
              << " B4=" << b4_exec << "(F6:" << b4_f6_exec << ")"
              << " | peak_rss=" << std::setprecision(1) << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << "MiB"
              << " swap_delta=" << wd.swap_delta_mib() << "MiB ===\n";

    return (final_exit == "COMPLETED") ? 0 : 2;
}

} // namespace exp0012
