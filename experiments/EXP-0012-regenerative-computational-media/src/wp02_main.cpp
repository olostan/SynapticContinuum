#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "wp02_org.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <array>
#include <vector>

using namespace exp0012;

namespace {

// Evaluate a frozen nearest-centroid 3-class decoder fit STRICTLY on discovery roots
// and tested WITHOUT refitting on genuinely fresh held-out roots!
struct DecoderReport {
    double reg_acc = 0.0;
    double agg_acc = 0.0;
    int confusion[3][3] = {};
};

DecoderReport eval_frozen_3class_decoder(const std::vector<Wp02EvalResult>& disc_roots,
                                         const std::vector<Wp02EvalResult>& hold_roots) {
    DecoderReport rep;
    std::array<double, 21> reg_cent[3] = {};
    std::array<double, 4> agg_cent[3] = {};
    for (const auto& r : disc_roots) {
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 21; ++k) reg_cent[c][k] += r.f_cls[c].reg[k] / disc_roots.size();
            for (size_t k = 0; k < 4; ++k)  agg_cent[c][k] += r.f_cls[c].agg[k] / disc_roots.size();
        }
    }
    int reg_ok = 0, agg_ok = 0, tot = 0;
    for (const auto& r : hold_roots) {
        for (int c = 0; c < 3; ++c) {
            int pr = 0, pa = 0;
            double br = 1e9, ba = 1e9;
            for (int k = 0; k < 3; ++k) {
                double dr = feat_dist(r.f_cls[c].reg, reg_cent[k]);
                double da = feat_dist(r.f_cls[c].agg, agg_cent[k]);
                if (dr < br) { br = dr; pr = k; }
                if (da < ba) { ba = da; pa = k; }
            }
            rep.confusion[c][pr]++;
            if (pr == c) ++reg_ok;
            if (pa == c) ++agg_ok;
            ++tot;
        }
    }
    rep.reg_acc = tot > 0 ? static_cast<double>(reg_ok) / tot : 0.0;
    rep.agg_acc = tot > 0 ? static_cast<double>(agg_ok) / tot : 0.0;
    return rep;
}

// Evaluate an F6 bank strictly frozen (F6a_FROZEN_MIX) on the 3-class common-final-pulse protocol
struct F6Wp02Eval {
    double act = 0.0;
    bool dose_balanced = false;
    double between_dist = 0.0;
    double jitter_dist = 0.0;
    double nuisance_dist = 0.0;
    double robust_margin = 0.0;
    double wall_sec = 0.0;
};

F6Wp02Eval eval_f6_wp02_frozen(const CSRGraph& g, const std::vector<Program>& bank,
                               uint32_t warm_steps, uint64_t seed, uint32_t num_threads) {
    double t0 = now_sec();
    F6Wp02Eval out;
    F6State base;
    init_f6_state(base, g.N, F6Arm::F6a_FROZEN_MIX, seed, &bank);
    F6Metrics dm;
    for (uint32_t t = 0; t < warm_steps; ++t) {
        step_f6_one(g, base, F6Arm::F6a_FROZEN_MIX, t, num_threads, dm, nullptr, true);
    }
    uint32_t ac = 0;
    for (float v : base.a) if (std::abs(v) > 0.10f) ++ac;
    out.act = static_cast<double>(ac) / g.N;

    PortMasks pm = build_port_masks(g.N, seed ^ 0xCAFEULL);
    int codes[6] = {0, 1, 2, 3, 4, -1};
    std::vector<float> snap[6];
    double doses[5] = {};

    for (int ci = 0; ci < 6; ++ci) {
        F6State cur = base;
        double dtot = 0.0;
        for (uint32_t t = 0; t <= 32; ++t) {
            bool fire = (codes[ci] == 0 && (t == 7 || t == 8)) ||
                        (codes[ci] == 1 && (t == 4 || t == 8)) ||
                        (codes[ci] == 2 && (t == 0 || t == 8)) ||
                        (codes[ci] == 3 && (t == 6 || t == 8)) ||
                        (codes[ci] == 4 && (t == 4 || t == 8));
            if (fire) {
                for (size_t k = 0; k < pm.port_in.size(); ++k) {
                    uint32_t idx = pm.port_in[k];
                    float sgn = (codes[ci] == 4 && (k % 2 == 1)) ? -1.0f : 1.0f;
                    float b = cur.a[idx];
                    cur.a[idx] = std::clamp(cur.a[idx] + sgn * 0.28f, -1.0f, 1.0f);
                    dtot += std::abs(cur.a[idx] - b);
                }
            }
            if (t == 32) {
                snap[ci].resize(pm.port_out.size());
                for (size_t k = 0; k < pm.port_out.size(); ++k) snap[ci][k] = cur.a[pm.port_out[k]];
            } else {
                step_f6_one(g, cur, F6Arm::F6a_FROZEN_MIX, t, num_threads, dm, nullptr, true);
            }
        }
        if (ci < 5) doses[ci] = dtot;
    }

    auto rms = [](const std::vector<float>& x, const std::vector<float>& y) {
        double s = 0; for (size_t i = 0; i < x.size(); ++i) { double d = x[i] - y[i]; s += d * d; }
        return x.empty() ? 0.0 : std::sqrt(s / x.size());
    };
    double dmin = std::min({doses[0], doses[1], doses[2]});
    double dmax = std::max({doses[0], doses[1], doses[2]});
    out.dose_balanced = ((dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin)) <= kDoseRelTolerance) && (dmin > 1e-4);
    out.between_dist = std::min({rms(snap[0], snap[1]), rms(snap[0], snap[2]), rms(snap[1], snap[2])});
    out.jitter_dist = rms(snap[0], snap[3]);
    out.nuisance_dist = rms(snap[4], snap[5]);
    out.robust_margin = out.between_dist - std::max(out.jitter_dist, out.nuisance_dist);
    out.wall_sec = now_sec() - t0;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_dir = "runs/wp02_preflight";
    uint32_t num_threads = default_num_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = static_cast<uint32_t>(std::stoi(argv[++i]));
    }

    double t_start = now_sec();
    std::cout << "=== EXP-0012 WP02 Preflight — Controlled Organization in a Warm Computational Medium ===\n";

    // 1. Verify persisted Wave 1 F6 bank bytecode loader (exact hash 4840355618860697114)
    std::vector<Program> w1_f6_bank;
    uint64_t loaded_hash = 0;
    bool loaded_ok = load_f6_bank_json("runs/wave1_closeout/f6_frozen_bank.json", w1_f6_bank, loaded_hash);
    bool hash_match = loaded_ok && (loaded_hash == 4840355618860697114ULL);
    std::cout << "[C0 Bank Loader] " << (hash_match ? "PASS" : "FAIL")
              << " loaded_progs=" << w1_f6_bank.size() << " hash=" << loaded_hash << "\n";
    if (!hash_match) return 1;

    std::vector<std::string> arm_rows;

    // 2. C0 Baseline: Wave 1 frozen F6 bank vs Hand motifs vs Random bank on 3-class common-final-pulse
    std::cout << "\n--- C0: Wave 1 F6 Frozen Bank & Lightweight Robust-Selectivity Search (N=16,384 -> Heldout N=65,536) ---\n";
    std::vector<Program> hand_bank = build_seeded_motifs();
    Rng f6rng(40201ULL);
    uint64_t next_lid = 5000;
    std::vector<Program> rand_bank;
    for (int i = 0; i < 6; ++i) rand_bank.push_back(random_program(f6rng, next_lid));

    // Lightweight external F6 search optimizing robust_margin = between - max(jitter, nuisance)
    // across 2 discovery training graphs (seeds 40201, 40202) vs equal-work random search!
    std::vector<Program> best_evo_bank = hand_bank;
    std::vector<Program> best_rand_bank = rand_bank;
    double best_evo_m = -1e9, best_rand_m = -1e9;
    {
        GraphConfig g1{TopologyKind::T4_DEGREE_HET, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, 40201};
        GraphConfig g2{TopologyKind::T4_DEGREE_HET, 16384, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, 40202};
        auto dg1 = build_graph(g1), dg2 = build_graph(g2);

        for (int iter = 0; iter < 16; ++iter) {
            std::vector<Program> cand = best_evo_bank;
            if (iter > 0) {
                size_t sl = f6rng.randint(static_cast<uint32_t>(cand.size()));
                cand[sl] = mutate_program(cand[sl], f6rng, next_lid);
            }
            auto e1 = eval_f6_wp02_frozen(dg1, cand, 100, 40201 + iter, num_threads);
            auto e2 = eval_f6_wp02_frozen(dg2, cand, 100, 40202 + iter, num_threads);
            double m = (e1.dose_balanced && e2.dose_balanced && e1.act > 0.05 && e1.act < 0.85)
                           ? 0.5 * (e1.robust_margin + e2.robust_margin) : -1.0;
            if (m > best_evo_m) { best_evo_m = m; best_evo_bank = cand; }

            // Equal-work random search baseline
            std::vector<Program> rcand;
            for (int k = 0; k < 6; ++k) rcand.push_back(random_program(f6rng, next_lid));
            auto r1 = eval_f6_wp02_frozen(dg1, rcand, 100, 40201 + iter, num_threads);
            auto r2 = eval_f6_wp02_frozen(dg2, rcand, 100, 40202 + iter, num_threads);
            double rm = (r1.dose_balanced && r2.dose_balanced && r1.act > 0.05 && r1.act < 0.85)
                            ? 0.5 * (r1.robust_margin + r2.robust_margin) : -1.0;
            if (rm > best_rand_m) { best_rand_m = rm; best_rand_bank = rcand; }
        }
        // Persist the evolved F6 bank bytecode BEFORE held-out evaluation!
        std::ofstream bfs(out_dir + "/f6_wp02_bank.json");
        bfs << "{\n  \"bank_hash\": " << hash_f6_bank(best_evo_bank)
            << ",\n  \"discovery_robust_margin\": " << json_num(best_evo_m)
            << ",\n  \"programs\": [\n";
        for (size_t i = 0; i < best_evo_bank.size(); ++i) {
            bfs << "    {\"slot\":" << i << ",\"hash\":" << best_evo_bank[i].hash << ",\"code\":[";
            for (size_t k = 0; k < kProgramLen; ++k) {
                bfs << "[" << static_cast<int>(best_evo_bank[i].code[k].op) << ","
                    << static_cast<int>(best_evo_bank[i].code[k].dst) << ","
                    << static_cast<int>(best_evo_bank[i].code[k].a) << ","
                    << static_cast<int>(best_evo_bank[i].code[k].b) << "]" << (k + 1 < kProgramLen ? "," : "");
            }
            bfs << "]}" << (i + 1 < best_evo_bank.size() ? ",\n" : "\n");
        }
        bfs << "  ]\n}\n";
    }

    // Evaluate all 4 frozen F6 banks on 3 genuinely fresh unseen heldout graphs (N=65,536, seeds 50101..50103)
    struct F6Spec { const char* name; const std::vector<Program>* bank; };
    std::vector<F6Spec> f6_specs = {
        {"C0_F6_WAVE1_BANK",  &w1_f6_bank},
        {"C0_F6_HAND_BANK",   &hand_bank},
        {"F6_WP02_EVO_FROZEN",&best_evo_bank},
        {"F6_WP02_RAND_BEST", &best_rand_bank}
    };
    for (const auto& sp : f6_specs) {
        double act = 0, btw = 0, jit = 0, nui = 0, mar = 0;
        for (uint64_t hs : {50101ULL, 50102ULL, 50103ULL}) {
            GraphConfig gc{TopologyKind::T4_DEGREE_HET, 65536, 8, 0.15f, 16, 0.12f, 2.2f, 128, 0.20f, false, hs};
            auto hg = build_graph(gc);
            auto ev = eval_f6_wp02_frozen(hg, *sp.bank, 150, hs, num_threads);
            act += ev.act / 3.0; btw += ev.between_dist / 3.0; jit += ev.jitter_dist / 3.0;
            nui += ev.nuisance_dist / 3.0; mar += ev.robust_margin / 3.0;
        }
        std::cout << "  " << std::left << std::setw(20) << sp.name
                  << " act=" << std::fixed << std::setprecision(3) << act
                  << " btw=" << std::setprecision(4) << btw
                  << " jit=" << jit << " nuis=" << nui << " margin=" << mar << "\n";
        std::ostringstream os;
        os << "    {\"arm\":\"" << sp.name << "\",\"N\":65536,\"n_heldout\":3,\"bank_hash\":" << hash_f6_bank(*sp.bank)
           << ",\"pre_bg_act\":" << json_num(act) << ",\"between_dist\":" << json_num(btw)
           << ",\"jitter_dist\":" << json_num(jit) << ",\"nuisance_dist\":" << json_num(nui)
           << ",\"selectivity_margin\":" << json_num(mar) << "}";
        arm_rows.push_back(os.str());
    }

    // 3. C1 Engineered Reference + Controls + C2 Heterogeneous + C3 Progressive Relaxation
    std::cout << "\n--- C1 Reference, C2 Single-Mechanism & C3 Relaxation Ladder (Discovery 2001..2003 -> Heldout 50001..50004) ---\n";
    struct ArmCase { const char* label; Wp02Arm arm; float rho; uint32_t N; uint32_t M; };
    std::vector<ArmCase> cases = {
        {"C1_REF_COUPLED_16k",      Wp02Arm::C1_REF_COUPLED,       0.00f,  16384,  8},
        {"C1_REF_COUPLED_64k",      Wp02Arm::C1_REF_COUPLED,       0.00f,  65536,  8},
        {"C1_REF_COUPLED_256k_M8",  Wp02Arm::C1_REF_COUPLED,       0.00f, 262144,  8},
        {"C1_REF_COUPLED_256k_M32", Wp02Arm::C1_REF_COUPLED,       0.00f, 262144, 32},
        {"C1_REF_DECOUPLED_64k",    Wp02Arm::C1_REF_DECOUPLED,     0.00f,  65536,  8},
        {"C1_REF_RAND_BRIDGE_64k",  Wp02Arm::C1_REF_RAND_BRIDGE,   0.00f,  65536,  8},
        {"C1_REF_LESION_R0_64k",    Wp02Arm::C1_REF_LESION_R0,     0.00f,  65536,  8},
        {"C1_REF_LESION_R1_64k",    Wp02Arm::C1_REF_LESION_R1,     0.00f,  65536,  8},
        {"C2a_F3_PLUS_F5_LOCAL",    Wp02Arm::C2a_F3_PLUS_F5_LOCAL, 0.00f,  65536,  8},
        {"C2b_F3_PLUS_F2_TIME",     Wp02Arm::C2b_F3_PLUS_F2_TIME,  0.00f,  65536,  8},
        {"C3_RELAX_rho025",         Wp02Arm::C3_RELAX,             0.25f,  65536,  8},
        {"C3_RELAX_rho050",         Wp02Arm::C3_RELAX,             0.50f,  65536,  8},
        {"C3_RELAX_rho075",         Wp02Arm::C3_RELAX,             0.75f,  65536,  8},
        {"C3_RELAX_rho100",         Wp02Arm::C3_RELAX,             1.00f,  65536,  8}
    };

    for (const auto& cs : cases) {
        std::vector<uint64_t> disc_seeds = {2001, 2002, 2003};
        std::vector<uint64_t> hold_seeds = (cs.N >= 262144) ? std::vector<uint64_t>{50001, 50002}
                                                            : std::vector<uint64_t>{50001, 50002, 50003, 50004};
        std::vector<Wp02EvalResult> disc_res, hold_res;
        for (uint64_t s : disc_seeds) disc_res.push_back(run_wp02_arm_root(cs.N, cs.M, 16, cs.arm, cs.rho, s, num_threads));
        for (uint64_t s : hold_seeds) hold_res.push_back(run_wp02_arm_root(cs.N, cs.M, 16, cs.arm, cs.rho, s, num_threads));

        auto dec = eval_frozen_3class_decoder(disc_res, hold_res);
        double bg_act = 0, bg_dt = 0, btw = 0, jit = 0, nui = 0, mar = 0, hist = 0, hbg = 0, p120 = 0, wall = 0;
        int bal_cnt = 0;
        for (const auto& r : hold_res) {
            bg_act += r.pre_bg_act; bg_dt += r.pre_bg_delta;
            btw += r.between_class_dist; jit += r.within_jitter_dist; nui += r.nuisance_dist_from_nocue;
            mar += r.selectivity_margin; hist += r.history_interaction_dist; hbg += r.history_bg_delta;
            p120 += r.post120_between_dist; wall += r.wall_sec;
            if (r.dose_balanced) ++bal_cnt;
        }
        double nh = hold_res.size();
        bg_act /= nh; bg_dt /= nh; btw /= nh; jit /= nh; nui /= nh; mar /= nh; hist /= nh; hbg /= nh; p120 /= nh; wall /= nh;

        std::cout << "  " << std::left << std::setw(24) << cs.label
                  << " bg=" << std::fixed << std::setprecision(3) << bg_act
                  << " acc(reg/agg)=" << std::setprecision(2) << (dec.reg_acc * 100.0) << "%/" << (dec.agg_acc * 100.0) << "%"
                  << " mar=" << std::setprecision(4) << mar
                  << " p120=" << p120
                  << " hist(all/bg)=" << hist << "/" << hbg
                  << " bal=" << bal_cnt << "/" << hold_res.size()
                  << " (" << std::setprecision(2) << wall << "s)\n";

        std::ostringstream os;
        os << "    {\"arm\":\"" << cs.label << "\",\"N\":" << cs.N << ",\"M\":" << cs.M
           << ",\"relax_rho\":" << json_num(cs.rho) << ",\"n_heldout\":" << hold_res.size()
           << ",\"dose_balanced_count\":" << bal_cnt
           << ",\"pre_bg_act\":" << json_num(bg_act)
           << ",\"pre_bg_delta\":" << json_num(bg_dt)
           << ",\"heldout_frozen_reg_acc\":" << json_num(dec.reg_acc)
           << ",\"heldout_frozen_agg_acc\":" << json_num(dec.agg_acc)
           << ",\"between_dist\":" << json_num(btw)
           << ",\"jitter_dist\":" << json_num(jit)
           << ",\"nuisance_dist\":" << json_num(nui)
           << ",\"selectivity_margin\":" << json_num(mar)
           << ",\"post120_between_dist\":" << json_num(p120)
           << ",\"history_interaction_dist\":" << json_num(hist)
           << ",\"history_bg_delta\":" << json_num(hbg)
           << ",\"mean_wall_sec\":" << json_num(wall) << "}";
        arm_rows.push_back(os.str());
    }

    // 4. Protected 1M-node smoke check of C1_REF_COUPLED (2 fresh roots: 50901, 50902)
    std::cout << "\n--- Protected 1M-Node Reference Smoke (N=1,048,576, M=8, 2 fresh roots) ---\n";
    for (uint64_t s : {50901ULL, 50902ULL}) {
        auto r = run_wp02_arm_root(1048576, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, s, num_threads);
        std::cout << "  [1M s=" << s << "] bg=" << std::fixed << std::setprecision(3) << r.pre_bg_act
                  << " btw=" << std::setprecision(4) << r.between_class_dist
                  << " jit=" << r.within_jitter_dist << " nuis=" << r.nuisance_dist_from_nocue
                  << " mar=" << r.selectivity_margin << " hist_bg=" << r.history_bg_delta
                  << " bal=" << (r.dose_balanced ? "Y" : "N") << " (" << std::setprecision(2) << r.wall_sec << "s)\n";
        std::ostringstream os;
        os << "    {\"arm\":\"C1_REF_COUPLED_1M\",\"N\":1048576,\"M\":8,\"seed\":" << s
           << ",\"dose_balanced\":" << (r.dose_balanced ? "true" : "false")
           << ",\"pre_bg_act\":" << json_num(r.pre_bg_act)
           << ",\"between_dist\":" << json_num(r.between_class_dist)
           << ",\"jitter_dist\":" << json_num(r.within_jitter_dist)
           << ",\"nuisance_dist\":" << json_num(r.nuisance_dist_from_nocue)
           << ",\"selectivity_margin\":" << json_num(r.selectivity_margin)
           << ",\"history_interaction_dist\":" << json_num(r.history_interaction_dist)
           << ",\"history_bg_delta\":" << json_num(r.history_bg_delta)
           << ",\"mean_wall_sec\":" << json_num(r.wall_sec) << "}";
        arm_rows.push_back(os.str());
    }

    double total_wall = now_sec() - t_start;
    auto mem = query_memory();
    std::ofstream ofs(out_dir + "/wp02_preflight.json");
    ofs << "{\n"
        << "  \"total_wall_sec\": " << json_num(total_wall) << ",\n"
        << "  \"peak_rss_mib\": " << json_num(mem.peak_rss_bytes / (1024.0 * 1024.0)) << ",\n"
        << "  \"swap_used_mib\": " << json_num(mem.swap_used_bytes / (1024.0 * 1024.0)) << ",\n"
        << "  \"w1_f6_bank_loaded_hash\": " << loaded_hash << ",\n"
        << "  \"arms\": [\n";
    for (size_t i = 0; i < arm_rows.size(); ++i) ofs << arm_rows[i] << (i + 1 < arm_rows.size() ? ",\n" : "\n");
    ofs << "  ]\n}\n";

    std::cout << "\n=== WP02 Preflight complete in " << std::fixed << std::setprecision(2) << total_wall
              << "s | Peak RSS: " << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB ===\n";
    return 0;
}
