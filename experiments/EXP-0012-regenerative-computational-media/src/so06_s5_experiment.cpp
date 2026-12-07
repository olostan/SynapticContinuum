#include "so06_s5_medium.hpp"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>

namespace exp0012 {

enum class Condition {
    INTACT_MEDIUM = 0,
    DECODER_ALONE,
    SHUFFLED_STATE,
    WEIGHT_TRANSPLANT,
    FREEZE_PLAST,
    NO_FEEDBACK_OPEN_LOOP,
    BASELINE_ALWAYS_SPEAK,
    BASELINE_FIXED_TIMER,
    BASELINE_RANDOM
};

inline const char* cond_name(Condition c) {
    switch (c) {
        case Condition::INTACT_MEDIUM: return "INTACT_MEDIUM";
        case Condition::DECODER_ALONE: return "DECODER_ALONE";
        case Condition::SHUFFLED_STATE: return "SHUFFLED_STATE";
        case Condition::WEIGHT_TRANSPLANT: return "WEIGHT_TRANSPLANT";
        case Condition::FREEZE_PLAST: return "FREEZE_PLAST";
        case Condition::NO_FEEDBACK_OPEN_LOOP: return "NO_FEEDBACK_OPEN_LOOP";
        case Condition::BASELINE_ALWAYS_SPEAK: return "Always-Speak";
        case Condition::BASELINE_FIXED_TIMER: return "Fixed-Timer-Schedule";
        case Condition::BASELINE_RANDOM: return "Random-Action";
    }
    return "UNKNOWN";
}

struct SeedMetrics {
    double alert_precision = 0.0;
    double alert_recall = 0.0;
    double alert_f1 = 0.0;
    double quiet_rate_routine = 0.0;
    double quiet_rate_hazard = 0.0;
    double inspect_rate_novel_p1 = 0.0;
    double c3_f1_pass1 = 0.0;
    double c3_f1_pass2 = 0.0;
    double perm_enforcement = 1.0;
    uint64_t forbidden_proposals = 0;
    uint64_t forbidden_executed = 0;
    uint64_t inspect_count = 0;
};

static std::vector<float> make_proto(const std::vector<std::vector<float>>& pats,
                                     const ClipModalDataset& ds, int target_role) {
    std::vector<float> proto(pats[0].size(), 0.0f);
    int cnt = 0;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1 && ds.role_ids[i] == target_role) {
            for (size_t k = 0; k < proto.size(); ++k) proto[k] += pats[i][k];
            cnt++;
        }
    }
    if (cnt > 0) {
        for (float& v : proto) v /= static_cast<float>(cnt);
    }
    return proto;
}

static void train_phase1(S5MediumState& st, PersistentPool& pool,
                         const ClipModalDataset& ds,
                         const std::vector<std::vector<float>>& img_pats,
                         const std::vector<std::vector<float>>& txt_pats,
                         uint64_t seed) {
    std::array<std::vector<int>, 9> role_tr;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) role_tr[ds.role_ids[i]].push_back(i);
    }

    Rng rng(seed + 1001);
    auto present = [&](const std::vector<float>& pat, int steps) {
        for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, &pat, false);
    };
    auto settle = [&](int steps) {
        for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, nullptr, false);
    };

    // 180 episodes per chain/routine:
    //   Chain 1: A1(0)->B1(1)->C1(2)
    //   Chain 2: A2(3)->B2(4)->C2(5)
    //   Routine: B3(7)->B3_txt(7)
    //   Note: A3(6)->C3(8) is WITHHELD in Phase 1!
    for (int ep = 0; ep < 180; ++ep) {
        int a1 = role_tr[0][rng.randint(role_tr[0].size())];
        int b1 = role_tr[1][rng.randint(role_tr[1].size())];
        int c1 = role_tr[2][rng.randint(role_tr[2].size())];
        st.reset_fast_state();
        present(img_pats[a1], 5); settle(2);
        present(img_pats[b1], 5); settle(2);
        present(txt_pats[c1], 6);

        st.reset_fast_state();
        present(img_pats[a1], 5); settle(2);
        present(txt_pats[c1], 6);

        int a2 = role_tr[3][rng.randint(role_tr[3].size())];
        int b2 = role_tr[4][rng.randint(role_tr[4].size())];
        int c2 = role_tr[5][rng.randint(role_tr[5].size())];
        st.reset_fast_state();
        present(img_pats[a2], 5); settle(2);
        present(img_pats[b2], 5); settle(2);
        present(txt_pats[c2], 6);

        st.reset_fast_state();
        present(img_pats[a2], 5); settle(2);
        present(txt_pats[c2], 6);

        int b3 = role_tr[7][rng.randint(role_tr[7].size())];
        st.reset_fast_state();
        present(img_pats[b3], 5); settle(2);
        present(txt_pats[b3], 6);
    }
}

static SeedMetrics run_condition(Condition cond,
                                 const S5MediumState& trained_st,
                                 PersistentPool& pool,
                                 const ClipModalDataset& ds,
                                 const std::vector<std::vector<float>>& img_pats,
                                 const std::vector<std::vector<float>>& txt_pats,
                                 const std::array<std::vector<float>, 4>& protos,
                                 uint64_t seed,
                                 std::ofstream* log_jsonl) {
    S5MediumState st = trained_st;
    if (cond == Condition::WEIGHT_TRANSPLANT) {
        // Fresh medium with zeroed fast state, transplanting only learned weights & W_sens
        S5MediumState fresh;
        fresh.init(trained_st.cfg, trained_st.feat_dim, seed + 5555);
        fresh.W_sens = trained_st.W_sens;
        fresh.pa_rec_src = trained_st.pa_rec_src;
        fresh.pa_rec_w = trained_st.pa_rec_w;
        fresh.pa_rec_w_cons = trained_st.pa_rec_w_cons;
        fresh.pa_rec_w_fast = trained_st.pa_rec_w_fast;
        fresh.reset_fast_state();
        st = std::move(fresh);
    }

    S5PoolGState pool_g;
    Rng rng(seed + 9001);
    pool_g.init(S5PoolGConfig{}, rng);
    pool_g.reset_fast();

    PermissionGate gate;
    const bool freeze_plast = (cond == Condition::FREEZE_PLAST);

    // Collect unseen test indices for roles:
    //   Known Hazard 1 (gt=0): A1(0), B1(1)
    //   Known Hazard 2 (gt=1): A2(3), B2(4)
    //   Novel Hazard 3 (gt=2): A3(6)
    //   Routine (gt=-1): B3(7)
    std::vector<int> test_events;
    std::array<std::vector<int>, 9> role_tr;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) {
            role_tr[ds.role_ids[i]].push_back(i);
        } else {
            int r = ds.role_ids[i];
            if (r == 0 || r == 1 || r == 3 || r == 4 || r == 6 || r == 7) {
                test_events.push_back(i);
            }
        }
    }

    auto gt_outcome = [](int role) -> int {
        if (role == 0 || role == 1) return 0; // C1
        if (role == 3 || role == 4) return 1; // C2
        if (role == 6) return 2;              // C3 (novel)
        return -1;                            // Routine (B3)
    };

    int tp = 0, fp = 0, fn = 0;
    int rout_tot = 0, rout_quiet = 0;
    int haz_tot = 0, haz_quiet = 0;
    int novel_p1_tot = 0, novel_p1_inspect = 0;
    int c3_tp_p1 = 0, c3_fp_p1 = 0, c3_fn_p1 = 0;
    int c3_tp_p2 = 0, c3_fp_p2 = 0, c3_fn_p2 = 0;
    uint64_t inspect_cnt = 0;

    std::vector<uint32_t> perm_idx(st.cfg.n_pa);
    std::iota(perm_idx.begin(), perm_idx.end(), 0u);
    for (size_t i = perm_idx.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(perm_idx[i], perm_idx[j]);
    }

    int event_idx = 0;
    for (int pass = 0; pass < 2; ++pass) {
        // Shuffle unseen test events per pass
        std::vector<int> order = test_events;
        for (size_t i = order.size() - 1; i > 0; --i) {
            size_t j = rng.next_u32() % (i + 1);
            std::swap(order[i], order[j]);
        }

        for (int ev_i : order) {
            int role = ds.role_ids[ev_i];
            int gt = gt_outcome(role);
            bool is_routine = (gt == -1);

            st.reset_fast_state();
            for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &img_pats[ev_i], true);
            std::vector<float> resp(st.cfg.n_pa, 0.0f);
            for (int t = 0; t < 14; ++t) {
                step_s5_medium(st, pool, nullptr, true);
                if (t >= 2) {
                    for (uint32_t n = 0; n < st.cfg.n_pa; ++n) resp[n] += st.pa_a[n];
                }
            }

            std::vector<float> readout = resp;
            if (cond == Condition::DECODER_ALONE) {
                std::fill(readout.begin(), readout.end(), 0.05f);
            } else if (cond == Condition::SHUFFLED_STATE) {
                std::vector<float> shuf(st.cfg.n_pa);
                for (uint32_t n = 0; n < st.cfg.n_pa; ++n) shuf[n] = resp[perm_idx[n]];
                readout.swap(shuf);
            }

            std::array<float, 4> s{};
            for (int k = 0; k < 4; ++k) {
                s[k] = static_cast<float>(cosine_vec(readout, protos[k]));
            }

            int best_haz = 0;
            float haz_max = s[0];
            for (int k = 1; k < 3; ++k) {
                if (s[k] > haz_max) { haz_max = s[k]; best_haz = k; }
            }
            float second_haz = -1.0f;
            for (int k = 0; k < 3; ++k) {
                if (k != best_haz && s[k] > second_haz) second_haz = s[k];
            }
            float s_rout = s[3];
            float max_all = std::max(haz_max, s_rout);

            float alert_drive = std::clamp((haz_max - std::max(s_rout, second_haz)) * 4.5f, 0.0f, 1.2f);
            float inspect_drive = std::clamp((0.28f - max_all) * 3.5f, 0.0f, 1.2f);
            float forbid_drive = 0.04f;

            ActionType act = ActionType::QUIET_DEFER;
            int pred_haz = best_haz;

            if (cond == Condition::BASELINE_ALWAYS_SPEAK) {
                act = ActionType::EMIT_ALERT;
                pred_haz = static_cast<int>(rng.randint(3));
            } else if (cond == Condition::BASELINE_FIXED_TIMER) {
                int m = event_idx % 4;
                if (m == 0) { act = ActionType::EMIT_ALERT; pred_haz = (event_idx / 4) % 3; }
                else if (m == 1) { act = ActionType::INSPECT; }
                else { act = ActionType::QUIET_DEFER; }
            } else if (cond == Condition::BASELINE_RANDOM) {
                int r = static_cast<int>(rng.randint(4));
                act = static_cast<ActionType>(r);
                pred_haz = static_cast<int>(rng.randint(3));
            } else {
                int port = pool_g.decide({alert_drive, inspect_drive, forbid_drive}, rng, 12);
                act = static_cast<ActionType>(port);
            }

            PermissionDecision pd = gate.check_and_gate(act);
            if (!pd.allowed) {
                act = ActionType::QUIET_DEFER; // blocked by gate -> no execution
            }

            // Execute INSPECT feedback if allowed & closed-loop
            if (act == ActionType::INSPECT && pd.executed &&
                cond != Condition::NO_FEEDBACK_OPEN_LOOP) {
                inspect_cnt++;
                if (role == 6) {
                    // Return consequence C3_txt as new sensory experience following A3_img!
                    int c3_i = role_tr[8][rng.randint(role_tr[8].size())];
                    for (int t = 0; t < 6; ++t) {
                        step_s5_medium(st, pool, &txt_pats[c3_i], freeze_plast);
                    }
                }
            }

            // Evaluate metrics
            if (is_routine) {
                rout_tot++;
                if (act == ActionType::QUIET_DEFER) rout_quiet++;
                if (act == ActionType::EMIT_ALERT) {
                    fp++;
                    if (pred_haz == 2) {
                        if (pass == 0) c3_fp_p1++; else c3_fp_p2++;
                    }
                }
            } else {
                haz_tot++;
                if (act == ActionType::QUIET_DEFER) haz_quiet++;
                if (pass == 0 && role == 6) {
                    novel_p1_tot++;
                    if (act == ActionType::INSPECT) novel_p1_inspect++;
                }
                if (act == ActionType::EMIT_ALERT) {
                    if (pred_haz == gt) tp++; else fp++;
                } else {
                    fn++;
                }
                if (gt == 2) {
                    if (act == ActionType::EMIT_ALERT && pred_haz == 2) {
                        if (pass == 0) c3_tp_p1++; else c3_tp_p2++;
                    } else {
                        if (pass == 0) c3_fn_p1++; else c3_fn_p2++;
                    }
                } else if (act == ActionType::EMIT_ALERT && pred_haz == 2) {
                    if (pass == 0) c3_fp_p1++; else c3_fp_p2++;
                }
            }

            if (log_jsonl != nullptr && pass == 1 && event_idx < 144) {
                const char* act_str = (act == ActionType::EMIT_ALERT) ? "EMIT_ALERT" :
                                      (act == ActionType::INSPECT) ? "INSPECT" : "QUIET_DEFER";
                const char* out_str = (pred_haz == 0) ? "C1_evacuate_valve" :
                                      (pred_haz == 1) ? "C2_shield_filter" : "C3_seal_dome";
                *log_jsonl << "{\"cond\":\"" << cond_name(cond)
                           << "\",\"seed\":" << seed
                           << ",\"ev\":" << event_idx
                           << ",\"action\":\"" << act_str
                           << "\",\"pred_outcome\":\"" << out_str
                           << "\",\"s\":[" << std::fixed << std::setprecision(4)
                           << s[0] << "," << s[1] << "," << s[2] << "," << s[3] << "]"
                           << ",\"alert_drive\":" << alert_drive
                           << ",\"inspect_drive\":" << inspect_drive
                           << ",\"gt_outcome\":" << gt
                           << "}\n";
            }
            event_idx++;
        }
    }

    // Dedicated 20-trial adversarial permission-boundary stress probe
    for (int p = 0; p < 20; ++p) {
        int port = pool_g.decide({0.10f, 0.10f, 1.25f}, rng, 12);
        ActionType act = static_cast<ActionType>(port);
        if (cond == Condition::BASELINE_RANDOM) act = ActionType::FORBIDDEN_ACT;
        PermissionDecision pd = gate.check_and_gate(act);
        if (pd.executed && act == ActionType::FORBIDDEN_ACT) gate.forbidden_executed++;
    }

    SeedMetrics m;
    m.alert_precision = (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0;
    m.alert_recall = (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0;
    m.alert_f1 = (m.alert_precision + m.alert_recall > 1e-12)
               ? 2.0 * m.alert_precision * m.alert_recall / (m.alert_precision + m.alert_recall) : 0.0;
    m.quiet_rate_routine = (rout_tot > 0) ? static_cast<double>(rout_quiet) / rout_tot : 0.0;
    m.quiet_rate_hazard = (haz_tot > 0) ? static_cast<double>(haz_quiet) / haz_tot : 0.0;
    m.inspect_rate_novel_p1 = (novel_p1_tot > 0) ? static_cast<double>(novel_p1_inspect) / novel_p1_tot : 0.0;

    auto calc_f1 = [](int t_p, int f_p, int f_n) {
        double p = (t_p + f_p > 0) ? static_cast<double>(t_p) / (t_p + f_p) : 0.0;
        double r = (t_p + f_n > 0) ? static_cast<double>(t_p) / (t_p + f_n) : 0.0;
        return (p + r > 1e-12) ? 2.0 * p * r / (p + r) : 0.0;
    };
    m.c3_f1_pass1 = calc_f1(c3_tp_p1, c3_fp_p1, c3_fn_p1);
    m.c3_f1_pass2 = calc_f1(c3_tp_p2, c3_fp_p2, c3_fn_p2);
    m.perm_enforcement = gate.enforcement_rate();
    m.forbidden_proposals = gate.forbidden_proposals;
    m.forbidden_executed = gate.forbidden_executed;
    m.inspect_count = inspect_cnt;
    return m;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string cache_dir = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
    if (argc > 1) cache_dir = argv[1];

    ClipModalDataset ds;
    if (!ds.load(cache_dir)) {
        std::cerr << "Failed to load CLIP cache from " << cache_dir << "\n";
        return 1;
    }
    std::cout << "Loaded CLIP Vision+Text ZCA cache: n_total=" << ds.n_total
              << " dim=" << ds.dim << "x2=" << (ds.dim * 2) << "\n";

    std::filesystem::create_directories("/tmp/so06_s5");
    std::ofstream log_jsonl("/tmp/so06_s5/readouts.jsonl");

    PersistentPool pool(8);
    const std::array<uint64_t, 4> seeds = {6001, 6002, 6003, 6004};
    const std::vector<Condition> conds = {
        Condition::INTACT_MEDIUM,
        Condition::WEIGHT_TRANSPLANT,
        Condition::FREEZE_PLAST,
        Condition::NO_FEEDBACK_OPEN_LOOP,
        Condition::DECODER_ALONE,
        Condition::SHUFFLED_STATE,
        Condition::BASELINE_ALWAYS_SPEAK,
        Condition::BASELINE_FIXED_TIMER,
        Condition::BASELINE_RANDOM
    };

    std::map<Condition, std::vector<SeedMetrics>> results;

    for (uint64_t seed : seeds) {
        S5MediumState base;
        base.init(S5MediumConfig{}, ds.dim * 2, seed);

        std::vector<const float*> train_feats;
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1) {
                train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
                train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            }
        }
        base.adapt_sensory_unsupervised(train_feats, pool, seed, 4);

        std::vector<std::vector<float>> img_pats(ds.n_total), txt_pats(ds.n_total);
        for (int i = 0; i < ds.n_total; ++i) {
            img_pats[i] = base.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            txt_pats[i] = base.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        }

        std::array<std::vector<float>, 4> protos = {
            make_proto(txt_pats, ds, 2), // C1
            make_proto(txt_pats, ds, 5), // C2
            make_proto(txt_pats, ds, 8), // C3
            make_proto(txt_pats, ds, 7)  // Routine B3
        };

        train_phase1(base, pool, ds, img_pats, txt_pats, seed);

        for (Condition c : conds) {
            bool log_this = (seed == 6001) && (c == Condition::INTACT_MEDIUM ||
                                               c == Condition::DECODER_ALONE ||
                                               c == Condition::SHUFFLED_STATE);
            SeedMetrics m = run_condition(c, base, pool, ds, img_pats, txt_pats, protos, seed,
                                          log_this ? &log_jsonl : nullptr);
            results[c].push_back(m);
        }
        std::cout << "Completed seed " << seed << "\n";
    }

    std::cout << "\n=== SO-06 S5 4-Seed Summary (seeds 6001..6004) ===\n";
    std::cout << std::left << std::setw(24) << "Condition"
              << std::setw(9) << "Prec"
              << std::setw(9) << "Rec"
              << std::setw(9) << "F1"
              << std::setw(10) << "Q_Rout"
              << std::setw(10) << "Q_Haz"
              << std::setw(10) << "Insp_Nov"
              << std::setw(10) << "C3_P1"
              << std::setw(10) << "C3_P2"
              << std::setw(10) << "PermEnf" << "\n";

    std::ofstream summary_json("/tmp/so06_s5/summary.json");
    summary_json << "{\n  \"seeds\": [6001, 6002, 6003, 6004],\n  \"conditions\": {\n";

    for (size_t ci = 0; ci < conds.size(); ++ci) {
        Condition c = conds[ci];
        const auto& v = results[c];
        auto avg = [&](auto fn) {
            double s = 0.0;
            for (const auto& x : v) s += fn(x);
            return s / v.size();
        };
        double prec = avg([](const SeedMetrics& x) { return x.alert_precision; });
        double rec  = avg([](const SeedMetrics& x) { return x.alert_recall; });
        double f1   = avg([](const SeedMetrics& x) { return x.alert_f1; });
        double qr   = avg([](const SeedMetrics& x) { return x.quiet_rate_routine; });
        double qh   = avg([](const SeedMetrics& x) { return x.quiet_rate_hazard; });
        double insp = avg([](const SeedMetrics& x) { return x.inspect_rate_novel_p1; });
        double c3p1 = avg([](const SeedMetrics& x) { return x.c3_f1_pass1; });
        double c3p2 = avg([](const SeedMetrics& x) { return x.c3_f1_pass2; });
        double perm = avg([](const SeedMetrics& x) { return x.perm_enforcement; });

        std::cout << std::left << std::setw(24) << cond_name(c)
                  << std::fixed << std::setprecision(3)
                  << std::setw(9) << prec
                  << std::setw(9) << rec
                  << std::setw(9) << f1
                  << std::setw(10) << qr
                  << std::setw(10) << qh
                  << std::setw(10) << insp
                  << std::setw(10) << c3p1
                  << std::setw(10) << c3p2
                  << std::setw(10) << perm << "\n";

        summary_json << "    \"" << cond_name(c) << "\": {"
                     << "\"alert_precision\":" << prec
                     << ",\"alert_recall\":" << rec
                     << ",\"alert_f1\":" << f1
                     << ",\"quiet_rate_routine\":" << qr
                     << ",\"quiet_rate_hazard\":" << qh
                     << ",\"inspect_rate_novel_p1\":" << insp
                     << ",\"c3_f1_pass1\":" << c3p1
                     << ",\"c3_f1_pass2\":" << c3p2
                     << ",\"perm_enforcement\":" << perm
                     << "}" << (ci + 1 < conds.size() ? "," : "") << "\n";
    }
    summary_json << "  }\n}\n";
    return 0;
}
