#include "so01_g0.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>

using namespace exp0012;

struct SimpleCentroidDecoder {
    std::array<double, 21> mean_reg[3] = {};
    void fit(const std::vector<std::array<double, 21>>& x0,
             const std::vector<std::array<double, 21>>& x1,
             const std::vector<std::array<double, 21>>& x2) {
        const std::vector<std::array<double, 21>>* xs[3] = {&x0, &x1, &x2};
        for (int c = 0; c < 3; ++c) {
            mean_reg[c].fill(0.0);
            for (const auto& v : *xs[c]) for (size_t k = 0; k < 21; ++k) mean_reg[c][k] += v[k];
            for (size_t k = 0; k < 21; ++k) mean_reg[c][k] /= std::max<size_t>(1, xs[c]->size());
        }
    }
    int predict(const InvariantFeatures& f) const {
        int best = 0; double bd = 1e9;
        for (int c = 0; c < 3; ++c) {
            double d = feat_dist(f.reg, mean_reg[c]);
            if (d < bd) { bd = d; best = c; }
        }
        return best;
    }
};

static int eval_acc(const SimpleCentroidDecoder& dec, const CueEvalBlock& cb) {
    int ok = 0;
    for (int c = 0; c < 3; ++c) {
        if (dec.predict(cb.f_h[0][c]) == c) ++ok;
        if (dec.predict(cb.f_h[0][c + 3]) == c) ++ok;
        if (dec.predict(cb.f_amp_lo[c]) == c) ++ok;
        if (dec.predict(cb.f_amp_hi[c]) == c) ++ok;
    }
    return ok; // out of 12
}

static void run_g0_screen(const std::string& out_path, uint32_t N, const std::vector<uint64_t>& seeds,
                          uint32_t num_threads, bool only_top = false) {
    std::vector<So01G0Config> cands;

    // 0. Immutable WP03 H1 comparator
    cands.push_back(so01_from_wp03_h1());

    // 1. Overcrowding-return homeostasis (keep rec_to_bg_rad_scale = 1.0!)
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_A1_quad_overcrowd";
        c.bg_amp_inh_quad = 0.25f;
        c.wp03.bg_fatigue_gain = 0.24f;
        c.wp03.bg_fatigue_rate = 0.007f;
        c.wp03.bg_fatigue_recov = 0.005f;
        c.bg_sparse_boost = 0.04f;
        cands.push_back(c);
    }
    // 2. Stronger overcrowding-return + sparse boost
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_A2_strong_overcrowd";
        c.wp03.bg_amp_inh = 0.14f;
        c.bg_amp_inh_quad = 0.35f;
        c.wp03.bg_fatigue_gain = 0.26f;
        c.wp03.bg_fatigue_rate = 0.008f;
        c.wp03.bg_fatigue_recov = 0.005f;
        c.bg_sparse_boost = 0.06f;
        cands.push_back(c);
    }
    // 3. Decoupled radial forcing (rad_scale = 0.25) + overcrowding-return
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_B1_rad25_overcrowd";
        c.rec_to_bg_rad_scale = 0.25f;
        c.bg_amp_inh_quad = 0.22f;
        c.wp03.bg_fatigue_gain = 0.22f;
        c.wp03.bg_fatigue_rate = 0.006f;
        c.wp03.bg_fatigue_recov = 0.005f;
        c.bg_sparse_boost = 0.04f;
        cands.push_back(c);
    }
    // 4. Trace-coupled radial adaptation (rad_scale = 0.40 + bg_m_inh_rad)
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_B2_rad40_m_adapt";
        c.rec_to_bg_rad_scale = 0.40f;
        c.bg_amp_inh_quad = 0.28f;
        c.bg_m_inh_rad = 0.12f;
        c.wp03.bg_fatigue_gain = 0.24f;
        c.wp03.bg_fatigue_rate = 0.007f;
        c.wp03.bg_fatigue_recov = 0.005f;
        c.bg_sparse_boost = 0.05f;
        cands.push_back(c);
    }
    // 5. Pure decoupled radial (rad_scale = 0.0) — ablation control: does dynamic bg amp still contribute?
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_C1_rad00_ctrl";
        c.rec_to_bg_rad_scale = 0.0f;
        c.bg_amp_inh_quad = 0.18f;
        cands.push_back(c);
    }
    // 6. Cycle 2: rad65 + frust 1.15 + overcrowding return (best of both worlds: dynamic amp + low R!)
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_D1_rad65_frust115";
        c.rec_to_bg_rad_scale = 0.65f;
        c.bg_amp_inh_quad = 0.24f;
        c.wp03.bg_fatigue_gain = 0.23f;
        c.wp03.bg_fatigue_rate = 0.0065f;
        c.wp03.bg_fatigue_recov = 0.005f;
        c.wp03.bg_phase_frust = 1.15f;
        c.bg_sparse_boost = 0.04f;
        cands.push_back(c);
    }
    // 7. Cycle 2: rad100 + frust 1.25 + overcrowding return (full radial forcing + desync!)
    {
        auto c = so01_from_wp03_h1();
        c.wp03.version = "G0_D2_rad100_frust125";
        c.rec_to_bg_rad_scale = 1.0f;
        c.bg_amp_inh_quad = 0.25f;
        c.wp03.bg_fatigue_gain = 0.24f;
        c.wp03.bg_fatigue_rate = 0.007f;
        c.wp03.bg_fatigue_recov = 0.005f;
        c.wp03.bg_phase_frust = 1.25f;
        c.bg_sparse_boost = 0.04f;
        cands.push_back(c);
    }

    std::ofstream ofs(out_path);
    const uint32_t diag_ages[5] = {0, 3000, 6000, 9000, 12000};
    Watchdog wd(600.0, 40.0);

    for (const auto& cfg : cands) {
        if (only_top && cfg.wp03.version != "wp03_H1_clean_m990" &&
            cfg.wp03.version != "G0_B1_rad25_overcrowd" &&
            cfg.wp03.version != "G0_D1_rad65_frust115" &&
            cfg.wp03.version != "G0_D2_rad100_frust125") continue;
        double t0 = now_sec();
        std::cout << "\n=== G0 Candidate: " << cfg.wp03.version << " (N=" << N << ") ===\n";

        // Fit early decoder on seed[0] at age 0 (strictly discovery)
        SimpleCentroidDecoder early_dec;
        {
            auto g0 = build_wp02_graph(N, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, seeds[0]);
            Wp02State st0; st0.init(g0, seeds[0]);
            for (uint32_t t = 0; t < 80; ++t) step_so01_g0(g0, st0, cfg, num_threads);
            auto bg0 = compute_bg_stats(g0, st0);
            auto cb0 = eval_cues_so01_g0(g0, st0, cfg, num_threads, Wp03Intervention::NONE,
                                         static_cast<float>(bg0.mean_amp), 30, true, &wd);
            std::vector<std::array<double, 21>> x[3];
            for (int c = 0; c < 3; ++c) {
                x[c].push_back(cb0.f_h[0][c].reg);
                x[c].push_back(cb0.f_h[0][c + 3].reg);
                x[c].push_back(cb0.f_amp_lo[c].reg);
                x[c].push_back(cb0.f_amp_hi[c].reg);
            }
            early_dec.fit(x[0], x[1], x[2]);
        }

        for (uint64_t sd : seeds) {
            auto g = build_wp02_graph(N, 8, 16, Wp02Arm::C1_REF_COUPLED, 0.0f, sd);
            Wp02State st; st.init(g, sd);
            bool fin_ok = true;
            for (uint32_t t = 0; t < 80; ++t) {
                if (!step_so01_g0(g, st, cfg, num_threads)) { fin_ok = false; break; }
            }

            // Check delayed R->B->R causal loop at age=0 (t_probe = 180)
            auto bg_init = compute_bg_stats(g, st);
            float ton0 = static_cast<float>(bg_init.mean_amp);
            auto h_intact = eval_history_so01_g0(g, st, cfg, num_threads, Wp03Intervention::NONE, ton0, sd, 180, false);
            auto h_cut_b2r = eval_history_so01_g0(g, st, cfg, num_threads, Wp03Intervention::CUT_BG_TO_REC, ton0, sd, 180, true);
            auto h_pass_m = eval_history_so01_g0(g, st, cfg, num_threads, Wp03Intervention::PASSIVE_M_ONLY, ton0, sd, 180, true);

            std::vector<uint8_t> prev_act(g.N, 0);
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] == 4) prev_act[i] = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
            }
            double a2d_acc = 0.0, d2a_acc = 0.0; int win_cnt = 0;

            for (uint32_t t = 0; t <= 12000 && fin_ok; ++t) {
                for (uint32_t age : diag_ages) {
                    if (t == age) {
                        auto bg = compute_bg_stats(g, st);
                        auto fp = extract_wp02_features(g, st);
                        double rec_mr = std::max({fp.reg[0], fp.reg[3], fp.reg[6]});
                        auto cb = eval_cues_so01_g0(g, st, cfg, num_threads, Wp03Intervention::NONE,
                                                    static_cast<float>(bg.mean_amp), 30, true, &wd);
                        int acc_early = eval_acc(early_dec, cb);
                        double m_a2d = win_cnt ? a2d_acc / win_cnt : 0.0;
                        double m_d2a = win_cnt ? d2a_acc / win_cnt : 0.0;
                        a2d_acc = 0.0; d2a_acc = 0.0; win_cnt = 0;

                        std::cout << "  sd=" << sd << " age=" << std::setw(5) << age
                                  << " act=" << std::fixed << std::setprecision(4) << bg.act_frac
                                  << " R=" << bg.kuramoto_R
                                  << " a2d/d2a=" << m_a2d << "/" << m_d2a
                                  << " rec_r=" << rec_mr
                                  << " mar30=" << cb.mar_30
                                  << " earlyAcc=" << acc_early << "/12";
                        if (age == 0) {
                            std::cout << " | del180=" << h_intact.hist_del_rec
                                      << " cutB2R=" << h_cut_b2r.hist_del_rec
                                      << " passM=" << h_pass_m.hist_del_rec
                                      << " pre_r=" << h_intact.del_pre_max_r;
                        }
                        std::cout << "\n";

                        ofs << "{\"version\":\"" << cfg.wp03.version << "\",\"N\":" << N << ",\"seed\":" << sd
                            << ",\"age\":" << age << ",\"valid\":" << ((fin_ok && cb.finite_ok && cb.all_dose_balanced) ? "true" : "false")
                            << ",\"bg_act\":" << json_num(bg.act_frac) << ",\"R\":" << json_num(bg.kuramoto_R)
                            << ",\"a2d\":" << json_num(m_a2d) << ",\"d2a\":" << json_num(m_d2a)
                            << ",\"rec_max_r\":" << json_num(rec_mr) << ",\"mar30\":" << json_num(cb.mar_30)
                            << ",\"early_acc\":" << acc_early
                            << ",\"del180_intact\":" << json_num(h_intact.hist_del_rec)
                            << ",\"del180_cut_b2r\":" << json_num(h_cut_b2r.hist_del_rec)
                            << ",\"del180_pass_m\":" << json_num(h_pass_m.hist_del_rec)
                            << ",\"del180_pre_r\":" << json_num(h_intact.del_pre_max_r) << "}\n";
                        ofs.flush();
                    }
                }
                if (t == 12000) break;

                uint32_t et = t % 3000;
                if (et >= 100 && et <= 108)        inject_wp03_cue(g, st, 0, et - 100, 1.0f);
                else if (et >= 450 && et <= 458)   inject_wp03_cue(g, st, 1, et - 450, 0.80f);
                else if (et >= 800 && et <= 808)   inject_wp03_cue(g, st, 2, et - 800, 1.20f);
                else if (et >= 1200 && et <= 1208) inject_wp03_cue(g, st, 0, et - 1200, 1.0f);
                else if (et >= 1260 && et <= 1268) inject_wp03_cue(g, st, 1, et - 1260, 1.0f);
                else if (et >= 1320 && et <= 1328) inject_wp03_cue(g, st, 2, et - 1320, 1.0f);
                else if (et >= 1800 && et <= 1808) inject_wp03_cue(g, st, 1, et - 1800, 1.0f);
                else if (et >= 2200 && et <= 2208) inject_wp03_cue(g, st, 0, et - 2200, 1.20f);

                if (!step_so01_g0(g, st, cfg, num_threads)) { fin_ok = false; break; }

                if ((t + 1) % 200 == 0) {
                    uint32_t bg_cnt = 0, a2d = 0, d2a = 0;
                    for (uint32_t i = 0; i < g.N; ++i) {
                        if (g.role[i] == 4) {
                            ++bg_cnt;
                            uint8_t ca = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
                            if (prev_act[i] && !ca) ++a2d;
                            if (!prev_act[i] && ca) ++d2a;
                            prev_act[i] = ca;
                        }
                    }
                    a2d_acc += static_cast<double>(a2d) / std::max(1u, bg_cnt);
                    d2a_acc += static_cast<double>(d2a) / std::max(1u, bg_cnt);
                    ++win_cnt;
                }
            }
        }
        std::cout << "  wall=" << std::fixed << std::setprecision(2) << (now_sec() - t0) << "s\n";
    }
}

int main(int argc, char** argv) {
    uint32_t N = 16384;
    std::string out = "runs/so01/cycle1_g0_screen.jsonl";
    uint32_t threads = default_num_threads();
    bool only_top = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--N" && i + 1 < argc) N = std::stoul(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoul(argv[++i]);
        else if (a == "--top") only_top = true;
    }
    std::filesystem::create_directories(std::filesystem::path(out).parent_path());
    run_g0_screen(out, N, {3001ULL, 3002ULL}, threads, only_top);
    return 0;
}
