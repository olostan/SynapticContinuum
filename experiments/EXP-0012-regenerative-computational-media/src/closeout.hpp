#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "campaign.hpp"

namespace exp0012 {

// ============================================================================
// Compact Discriminating Closeout Follow-Up (PI Review of 5f9cda0)
//
// Part 1: True Frozen F6 Program-Bank Validation (F6a_FROZEN_MIX, NO reoptimization)
//   - Discovers ONE bank on a dedicated discovery root (seed 66001, N=16384),
//     persists full bytecode + hash + config to f6_frozen_bank.json BEFORE holdout,
//   - Evaluates strictly frozen F6a_FROZEN_MIX on 4 fresh unseen roots (77001..77004)
//     at N=65,536 (H=500 & doubled H=1000) and 2 fresh unseen roots at N=1,048,576,
//     comparing: FROZEN_EVOLVED vs HAND_MOTIFS vs RANDOM_BANK vs PERTURBED_BANK
//     vs SHUFFLED_WARM, at equal-time-since-last-pulse (t_after = 15, 24, 48),
//     with shifted-interval nuisance (Cue C t=2,3) and global-mean aggregate baseline!
//
// Part 2: F5 fv=2 and F2 fv=3 Frozen Manifest Trajectory & Control Audit
//   - Exact frozen configs from runs/wave1b/b4_frozen_manifest.json on 3 fresh unseen
//     roots (88001..88003, N=65,536).
//   - Logs individual A, B, C (shifted nuisance), and no-cue trajectories at
//     t_after_last_pulse = 15, 30, 60, 120, 240: active_frac, mean, std, cueAB_out_l2,
//     global_mean_diff = |mean_A - mean_B|, cueAC_nuisance_l2, dose_rel_diff.
//   - F5 controls: W2_DORMANT_ORG vs W0_COLD vs W2_SHUFFLED_M + exact fv=2 modulation
//     interventions (NONE, CUT_M_TO_A, CUT_A_TO_M, CLAMP_M_ZERO, GAIN_ONLY).
//   - F2 controls: W0_COLD vs W2_DORMANT_ORG vs W4_MULTI_INTERACT.
// ============================================================================

inline void save_f6_bank_json(const std::string& path, const std::vector<Program>& bank,
                              uint64_t disc_seed, uint32_t disc_N) {
    std::ofstream ofs(path);
    ofs << "{\n"
        << "  \"provenance\": \"new_dedicated_discovery_bank_for_pristine_frozen_validation\",\n"
        << "  \"discovery_seed\": " << disc_seed << ",\n"
        << "  \"discovery_N\": " << disc_N << ",\n"
        << "  \"topology\": \"T4_DEGREE_HET\",\n"
        << "  \"deg\": 8,\n"
        << "  \"bank_hash\": " << hash_f6_bank(bank) << ",\n"
        << "  \"num_programs\": " << bank.size() << ",\n"
        << "  \"programs\": [\n";
    for (size_t i = 0; i < bank.size(); ++i) {
        const auto& p = bank[i];
        ofs << "    {\"slot\":" << i << ",\"hash\":" << p.hash
            << ",\"lineage_id\":" << p.lineage_id << ",\"generation\":" << p.generation
            << ",\"effective_ops\":" << p.effective_ops() << ",\"code\":[";
        for (size_t k = 0; k < kProgramLen; ++k) {
            ofs << "[" << static_cast<int>(p.code[k].op) << "," << static_cast<int>(p.code[k].dst)
                << "," << static_cast<int>(p.code[k].a) << "," << static_cast<int>(p.code[k].b) << "]";
            if (k + 1 < kProgramLen) ofs << ",";
        }
        ofs << "]}" << (i + 1 < bank.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
}

struct F6FrozenEval {
    double active_frac = 0.0;
    double mean_abs = 0.0;
    double dose_rel_diff = 1.0;
    bool dose_balanced = false;
    // Equal-time-since-last-pulse metrics on disjoint port_out (t_after = 15, 24, 48)
    double cueAB_l2_15 = 0.0, cueAB_l2_24 = 0.0, cueAB_l2_48 = 0.0;
    double cueAC_nuis_24 = 0.0; // Shifted-interval nuisance: Cue A (t=0,1) vs Cue C (t=2,3) at t_after=24
    double global_mean_diff_24 = 0.0; // |mean_out(A) - mean_out(B)| aggregate baseline
    double wall_sec = 0.0;
};

inline F6FrozenEval eval_f6_frozen_strict(const CSRGraph& g, const std::vector<Program>& bank,
                                          uint32_t warm_steps, uint64_t seed, uint32_t num_threads,
                                          bool shuffle_warm_state = false) {
    double t0 = now_sec();
    F6FrozenEval out;
    const uint32_t N = g.N;
    F6State st;
    init_f6_state(st, N, F6Arm::F6a_FROZEN_MIX, seed, &bank);

    F6Metrics dummy_m;
    for (uint32_t t = 0; t < warm_steps; ++t) {
        step_f6_one(g, st, F6Arm::F6a_FROZEN_MIX, t, num_threads, dummy_m, nullptr, true);
    }

    if (shuffle_warm_state) {
        // Exact node-wise permutation of warmed (a, r, m, q) preserving marginal distributions
        Rng srng(seed ^ 0x540FF1EULL);
        std::vector<uint32_t> p(N);
        std::iota(p.begin(), p.end(), 0u);
        for (uint32_t i = N - 1; i > 0; --i) std::swap(p[i], p[srng.randint(i + 1)]);
        auto perm_v = [&](std::vector<float>& v) {
            std::vector<float> tmp(N);
            for (uint32_t i = 0; i < N; ++i) tmp[i] = v[p[i]];
            v.swap(tmp);
        };
        perm_v(st.a); perm_v(st.r); perm_v(st.m); perm_v(st.q);
    }

    uint32_t act = 0;
    double ma = 0.0;
    for (float v : st.a) {
        double mv = std::abs(v);
        ma += mv;
        if (mv > 0.10) ++act;
    }
    out.active_frac = static_cast<double>(act) / N;
    out.mean_abs = ma / N;

    PortMasks pm = build_port_masks(N, seed ^ 0xCAFEULL);

    // Run branch and capture disjoint port_out at equal time AFTER LAST PULSE (15, 24, 48):
    //   mode 0 (no cue): last_pulse = 1
    //   mode 1 (Cue A, t=0,1): last_pulse = 1 -> capture at t = 16, 25, 49
    //   mode 2 (Cue B, t=0,3): last_pulse = 3 -> capture at t = 18, 27, 51
    //   mode 3 (Cue C shifted nuisance, t=2,3): last_pulse = 3 -> capture at t = 18, 27, 51
    struct Snap { std::vector<float> v15, v24, v48; double dose = 0.0; };
    auto run_branch = [&](int mode) -> Snap {
        F6State cur = st;
        Snap sn;
        uint32_t lp = (mode == 2 || mode == 3) ? 3u : 1u;
        uint32_t max_t = lp + 48u;
        F6Metrics lm;
        for (uint32_t t = 0; t <= max_t; ++t) {
            bool pulse = (mode == 1 && (t == 0 || t == 1)) ||
                         (mode == 2 && (t == 0 || t == 3)) ||
                         (mode == 3 && (t == 2 || t == 3));
            if (pulse) {
                for (uint32_t idx : pm.port_in) {
                    float before = cur.a[idx];
                    cur.a[idx] = std::clamp(cur.a[idx] + 0.28f, -1.0f, 1.0f);
                    sn.dose += std::abs(cur.a[idx] - before);
                }
            }
            if (t == lp + 15u) { sn.v15.resize(pm.port_out.size()); for (size_t k = 0; k < pm.port_out.size(); ++k) sn.v15[k] = cur.a[pm.port_out[k]]; }
            if (t == lp + 24u) { sn.v24.resize(pm.port_out.size()); for (size_t k = 0; k < pm.port_out.size(); ++k) sn.v24[k] = cur.a[pm.port_out[k]]; }
            if (t == lp + 48u) { sn.v48.resize(pm.port_out.size()); for (size_t k = 0; k < pm.port_out.size(); ++k) sn.v48[k] = cur.a[pm.port_out[k]]; }
            if (t < max_t) step_f6_one(g, cur, F6Arm::F6a_FROZEN_MIX, t, num_threads, lm, nullptr, true);
        }
        return sn;
    };

    auto sA = run_branch(1);
    auto sB = run_branch(2);
    auto sC = run_branch(3);

    auto rms = [](const std::vector<float>& x, const std::vector<float>& y) {
        double acc = 0.0;
        for (size_t i = 0; i < x.size(); ++i) { double d = x[i] - y[i]; acc += d * d; }
        return x.empty() ? 0.0 : std::sqrt(acc / x.size());
    };
    auto mean_v = [](const std::vector<float>& x) {
        double s = 0.0; for (float v : x) s += v; return x.empty() ? 0.0 : s / x.size();
    };

    double denom = std::max(1e-6, 0.5 * (sA.dose + sB.dose));
    out.dose_rel_diff = std::abs(sA.dose - sB.dose) / denom;
    out.dose_balanced = (out.dose_rel_diff <= kDoseRelTolerance) && (sA.dose > 1e-4);
    out.cueAB_l2_15 = rms(sA.v15, sB.v15);
    out.cueAB_l2_24 = rms(sA.v24, sB.v24);
    out.cueAB_l2_48 = rms(sA.v48, sB.v48);
    out.cueAC_nuis_24 = rms(sA.v24, sC.v24);
    out.global_mean_diff_24 = std::abs(mean_v(sA.v24) - mean_v(sB.v24));
    out.wall_sec = now_sec() - t0;
    return out;
}

inline int run_closeout_followup(uint32_t num_threads, const std::string& out_dir) {
    double t_start = now_sec();
    std::cout << "=== EXP-0012 Closeout Discriminating Follow-Up (F6 Frozen + F5/F2 Trajectories) ===\n";

    // ------------------------------------------------------------------------
    // PART 1: Discover ONE F6 bank on dedicated discovery root (66001, N=16384),
    //         freeze & persist full bytecode BEFORE touching held-out roots!
    // ------------------------------------------------------------------------
    std::vector<Program> hand_bank = build_seeded_motifs();
    std::vector<Program> evolved_bank = hand_bank;
    {
        GraphConfig dgc;
        dgc.kind = TopologyKind::T4_DEGREE_HET; dgc.N = 16384; dgc.mean_deg = 8; dgc.seed = 66001ULL;
        auto dg = build_graph(dgc);
        Rng drng(66001ULL);
        uint64_t next_lid = 2000;
        double best_sc = -1.0;
        for (int iter = 0; iter < 12; ++iter) {
            std::vector<Program> cand = evolved_bank;
            if (iter > 0) {
                size_t slot = drng.randint(static_cast<uint32_t>(cand.size()));
                cand[slot] = mutate_program(cand[slot], drng, next_lid);
            }
            auto ev = eval_f6_frozen_strict(dg, cand, 120, 66001ULL + iter * 7, num_threads, false);
            double sc = (ev.active_frac > 0.05 && ev.active_frac < 0.85 && ev.dose_balanced)
                            ? (ev.cueAB_l2_24 + 0.5 * ev.cueAB_l2_48) : 0.0;
            if (sc > best_sc) {
                best_sc = sc;
                evolved_bank = cand;
            }
        }
        save_f6_bank_json(out_dir + "/f6_frozen_bank.json", evolved_bank, 66001ULL, 16384);
        std::cout << "[Part 1] Frozen F6 bank saved: hash=" << hash_f6_bank(evolved_bank)
                  << " (hand_hash=" << hash_f6_bank(hand_bank) << ", disc_score=" << best_sc << ")\n";
    }

    // Build perturbed bank (1 mutation of evolved_bank) and fresh random bank
    Rng prng(77777ULL);
    uint64_t plid = 9000;
    std::vector<Program> perturbed_bank = evolved_bank;
    perturbed_bank[0] = mutate_program(perturbed_bank[0], prng, plid);
    std::vector<Program> random_bank;
    for (int i = 0; i < 6; ++i) random_bank.push_back(random_program(prng, plid));

    std::vector<std::string> f6_json_rows;
    auto run_f6_suite = [&](uint32_t N, uint32_t warm_steps, const std::vector<uint64_t>& seeds) {
        for (uint64_t seed : seeds) {
            GraphConfig gc;
            gc.kind = TopologyKind::T4_DEGREE_HET; gc.N = N; gc.mean_deg = 8; gc.seed = seed;
            auto g = build_graph(gc);

            struct ArmSpec { const char* name; const std::vector<Program>* bank; bool shuf; };
            std::vector<ArmSpec> specs = {
                {"F6_FROZEN_EVOLVED", &evolved_bank, false},
                {"F6_HAND_MOTIFS",    &hand_bank,    false},
                {"F6_PERTURBED_BANK", &perturbed_bank, false},
                {"F6_RANDOM_BANK",    &random_bank,  false},
                {"F6_SHUFFLED_WARM",  &evolved_bank, true}
            };
            for (const auto& sp : specs) {
                auto ev = eval_f6_frozen_strict(g, *sp.bank, warm_steps, seed + 19, num_threads, sp.shuf);
                std::cout << "  [F6 N=" << std::setw(7) << N << " H=" << std::setw(4) << warm_steps
                          << " s=" << seed << "] " << std::left << std::setw(18) << sp.name
                          << " act=" << std::fixed << std::setprecision(3) << ev.active_frac
                          << " bal=" << (ev.dose_balanced ? "Y" : "N")
                          << " cueAB(15/24/48)=" << std::setprecision(4) << ev.cueAB_l2_15
                          << "/" << ev.cueAB_l2_24 << "/" << ev.cueAB_l2_48
                          << " nuisAC(24)=" << ev.cueAC_nuis_24
                          << " gmean(24)=" << ev.global_mean_diff_24 << "\n";
                std::ostringstream os;
                os << "    {\"N\":" << N << ",\"warm_steps\":" << warm_steps << ",\"seed\":" << seed
                   << ",\"arm\":\"" << sp.name << "\",\"bank_hash\":" << hash_f6_bank(*sp.bank)
                   << ",\"active_frac\":" << json_num(ev.active_frac)
                   << ",\"dose_rel_diff\":" << json_num(ev.dose_rel_diff)
                   << ",\"dose_balanced\":" << (ev.dose_balanced ? "true" : "false")
                   << ",\"cueAB_l2_15\":" << json_num(ev.cueAB_l2_15)
                   << ",\"cueAB_l2_24\":" << json_num(ev.cueAB_l2_24)
                   << ",\"cueAB_l2_48\":" << json_num(ev.cueAB_l2_48)
                   << ",\"cueAC_nuis_24\":" << json_num(ev.cueAC_nuis_24)
                   << ",\"global_mean_diff_24\":" << json_num(ev.global_mean_diff_24)
                   << ",\"wall_sec\":" << json_num(ev.wall_sec) << "}";
                f6_json_rows.push_back(os.str());
            }
        }
    };

    std::cout << "\n--- Part 1A: F6 Pristine Frozen-Bank Validation (N=65,536, H=500 & doubled H=1000, 4 fresh roots) ---\n";
    run_f6_suite(65536, 500, {77001, 77002, 77003, 77004});
    run_f6_suite(65536, 1000, {77001, 77002}); // Doubled horizon check!
    std::cout << "\n--- Part 1B: F6 Pristine Frozen-Bank Validation at 1M Nodes (2 fresh roots, H=300) ---\n";
    run_f6_suite(1048576, 300, {77101, 77102});

    // ------------------------------------------------------------------------
    // PART 2: F5 fv=2 and F2 fv=3 Frozen Manifest Trajectories & Controls
    //         (Equal-time-since-last-pulse = 15, 30, 60, 120, 240; 3 fresh roots)
    // ------------------------------------------------------------------------
    std::vector<std::string> traj_json_rows;
    std::vector<uint32_t> horizons = {15, 30, 60, 120, 240};

    auto run_traj_case = [&](const std::string& label, LawFamily fam, const LawParams& lp,
                             TopologyKind tk, uint32_t deg, WarmInitKind warm,
                             F5Intervention f5_iv, bool shuffle_dormant_m,
                             const std::vector<uint64_t>& seeds) {
        std::cout << "\n--- Part 2 Trajectory: " << label << " ---\n";
        for (uint64_t seed : seeds) {
            GraphConfig gc;
            gc.kind = tk; gc.N = 65536; gc.mean_deg = deg; gc.seed = seed;
            auto g = build_graph(gc);
            FieldState base;
            base.allocate(g.N, fam, seed);
            init_warm_state(base, g, fam, lp, warm, seed, num_threads);
            if (shuffle_dormant_m && !base.m.empty()) {
                Rng sr(seed ^ 0xABCDULL);
                for (uint32_t i = g.N - 1; i > 0; --i) std::swap(base.m[i], base.m[sr.randint(i + 1)]);
            }
            // Run 60 silent baseline steps before probing
            for (int t = 0; t < 60; ++t) step_law(g, base, fam, lp, num_threads, f5_iv);
            PortMasks pm = build_port_masks(g.N, seed ^ 0xCAFEULL);

            // Run 4 branches: 0=no-cue, 1=Cue A (t=0,1), 2=Cue B (t=0,3), 3=Cue C shifted nuisance (t=2,3)
            struct HSnap { double act = 0, mean = 0, std = 0; std::vector<float> out_v; };
            std::vector<HSnap> sn0(horizons.size()), snA(horizons.size()), snB(horizons.size()), snC(horizons.size());
            double doseA = 0, doseB = 0, doseC = 0;

            auto run_b = [&](int mode, std::vector<HSnap>& dst, double& dose_out) {
                FieldState cur = base;
                uint32_t lp_t = (mode == 2 || mode == 3) ? 3u : 1u;
                uint32_t max_t = lp_t + 240u;
                for (uint32_t t = 0; t <= max_t; ++t) {
                    bool pulse = (mode == 1 && (t == 0 || t == 1)) ||
                                 (mode == 2 && (t == 0 || t == 3)) ||
                                 (mode == 3 && (t == 2 || t == 3));
                    if (pulse) dose_out += apply_port_pulse(cur, fam, pm.port_in, 0.28f);
                    for (size_t hi = 0; hi < horizons.size(); ++hi) {
                        if (t == lp_t + horizons[hi]) {
                            double s = 0, s2 = 0; uint32_t ac = 0;
                            for (uint32_t i = 0; i < g.N; ++i) {
                                double v = cur.a[i];
                                s += v; s2 += v * v;
                                if (std::abs(v) > 0.10) ++ac;
                            }
                            dst[hi].act = static_cast<double>(ac) / g.N;
                            dst[hi].mean = s / g.N;
                            dst[hi].std = std::sqrt(std::max(0.0, s2 / g.N - dst[hi].mean * dst[hi].mean));
                            dst[hi].out_v.resize(pm.port_out.size());
                            for (size_t k = 0; k < pm.port_out.size(); ++k) dst[hi].out_v[k] = cur.a[pm.port_out[k]];
                        }
                    }
                    if (t < max_t) step_law(g, cur, fam, lp, num_threads, f5_iv);
                }
            };
            double d0 = 0;
            run_b(0, sn0, d0);
            run_b(1, snA, doseA);
            run_b(2, snB, doseB);
            run_b(3, snC, doseC);

            double drd = std::abs(doseA - doseB) / std::max(1e-6, 0.5 * (doseA + doseB));
            auto rms = [](const std::vector<float>& x, const std::vector<float>& y) {
                double acc = 0; for (size_t i = 0; i < x.size(); ++i) { double d = x[i] - y[i]; acc += d * d; }
                return x.empty() ? 0.0 : std::sqrt(acc / x.size());
            };
            for (size_t hi = 0; hi < horizons.size(); ++hi) {
                double ab_l2 = rms(snA[hi].out_v, snB[hi].out_v);
                double ac_l2 = rms(snA[hi].out_v, snC[hi].out_v);
                double gmd = std::abs(snA[hi].mean - snB[hi].mean);
                if (seed == seeds[0]) {
                    std::cout << "  t_after=" << std::setw(3) << horizons[hi]
                              << " | act(0/A/B)=" << std::fixed << std::setprecision(3)
                              << sn0[hi].act << "/" << snA[hi].act << "/" << snB[hi].act
                              << " | mean(A/B)=" << snA[hi].mean << "/" << snB[hi].mean
                              << " | cueAB_l2=" << std::setprecision(4) << ab_l2
                              << " | gmean_diff=" << gmd
                              << " | nuisAC=" << ac_l2
                              << " | dose_diff=" << drd << "\n";
                }
                std::ostringstream os;
                os << "    {\"label\":\"" << label << "\",\"seed\":" << seed
                   << ",\"t_after_last_pulse\":" << horizons[hi]
                   << ",\"dose_rel_diff\":" << json_num(drd)
                   << ",\"act_0\":" << json_num(sn0[hi].act)
                   << ",\"act_A\":" << json_num(snA[hi].act)
                   << ",\"act_B\":" << json_num(snB[hi].act)
                   << ",\"mean_A\":" << json_num(snA[hi].mean)
                   << ",\"mean_B\":" << json_num(snB[hi].mean)
                   << ",\"std_A\":" << json_num(snA[hi].std)
                   << ",\"std_B\":" << json_num(snB[hi].std)
                   << ",\"cueAB_out_l2\":" << json_num(ab_l2)
                   << ",\"global_mean_diff\":" << json_num(gmd)
                   << ",\"cueAC_nuis_l2\":" << json_num(ac_l2) << "}";
                traj_json_rows.push_back(os.str());
            }
        }
    };

    std::vector<uint64_t> fresh_seeds = {88001, 88002, 88003};
    // Exact frozen F5 fv=2 config from Wave 1B manifest
    LawParams f5_lp = {4, 2, 2.2f, 0.12f, 0.58f, 1.6f};
    run_traj_case("F5_fv2_W2_NONE",       LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W2_DORMANT_ORG, F5Intervention::NONE, false, fresh_seeds);
    run_traj_case("F5_fv2_W0_COLD",       LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W0_COLD,        F5Intervention::NONE, false, fresh_seeds);
    run_traj_case("F5_fv2_W2_SHUFFLED_M", LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W2_DORMANT_ORG, F5Intervention::NONE, true,  fresh_seeds);
    run_traj_case("F5_fv2_CUT_M_TO_A",    LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W2_DORMANT_ORG, F5Intervention::CUT_M_TO_A, false, fresh_seeds);
    run_traj_case("F5_fv2_CUT_A_TO_M",    LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W2_DORMANT_ORG, F5Intervention::CUT_A_TO_M, false, fresh_seeds);
    run_traj_case("F5_fv2_CLAMP_M_ZERO",  LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W2_DORMANT_ORG, F5Intervention::CLAMP_M_ZERO, false, fresh_seeds);
    run_traj_case("F5_fv2_GAIN_ONLY",     LawFamily::F5_MODULATORY, f5_lp, TopologyKind::T1_RAND_REG, 16, WarmInitKind::W2_DORMANT_ORG, F5Intervention::GAIN_ONLY, false, fresh_seeds);

    // Exact frozen F2 fv=3 config from Wave 1B manifest
    LawParams f2_lp = {4, 3, 0.14560625f, 0.17625017f, 0.83260459f, 0.62552708f};
    run_traj_case("F2_fv3_W0_COLD",       LawFamily::F2_EXCITABLE_AUT, f2_lp, TopologyKind::T4_DEGREE_HET, 16, WarmInitKind::W0_COLD,           F5Intervention::NONE, false, fresh_seeds);
    run_traj_case("F2_fv3_W2_DORMANT",    LawFamily::F2_EXCITABLE_AUT, f2_lp, TopologyKind::T4_DEGREE_HET, 16, WarmInitKind::W2_DORMANT_ORG,    F5Intervention::NONE, false, fresh_seeds);
    run_traj_case("F2_fv3_W4_MULTI",      LawFamily::F2_EXCITABLE_AUT, f2_lp, TopologyKind::T4_DEGREE_HET, 16, WarmInitKind::W4_MULTI_INTERACT, F5Intervention::NONE, false, fresh_seeds);

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();

    std::ofstream ofs(out_dir + "/followup_results.json");
    ofs << "{\n"
        << "  \"total_wall_sec\": " << json_num(total_wall) << ",\n"
        << "  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
        << "  \"f6_frozen_validation\": [\n";
    for (size_t i = 0; i < f6_json_rows.size(); ++i) ofs << f6_json_rows[i] << (i + 1 < f6_json_rows.size() ? ",\n" : "\n");
    ofs << "  ],\n  \"f5_f2_trajectories\": [\n";
    for (size_t i = 0; i < traj_json_rows.size(); ++i) ofs << traj_json_rows[i] << (i + 1 < traj_json_rows.size() ? ",\n" : "\n");
    ofs << "  ]\n}\n";

    std::cout << "\n=== Closeout follow-up complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | Peak RSS: " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB ===\n";
    return 0;
}

} // namespace exp0012
