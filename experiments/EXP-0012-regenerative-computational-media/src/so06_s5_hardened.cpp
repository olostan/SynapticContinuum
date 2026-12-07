#include "so06_s5_medium.hpp"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>

namespace exp0012 {

enum class Condition {
    INTACT_MEDIUM = 0,
    WEIGHT_TRANSPLANT,
    FREEZE_PLAST,
    NO_FEEDBACK_OPEN_LOOP,
    DECODER_ALONE,
    SHUFFLED_STATE,
    BASELINE_ALWAYS_SPEAK,
    BASELINE_FIXED_TIMER,
    BASELINE_RANDOM
};

inline const char* cond_name(Condition c) {
    switch (c) {
        case Condition::INTACT_MEDIUM: return "INTACT_MEDIUM";
        case Condition::WEIGHT_TRANSPLANT: return "WEIGHT_TRANSPLANT";
        case Condition::FREEZE_PLAST: return "FREEZE_PLAST";
        case Condition::NO_FEEDBACK_OPEN_LOOP: return "NO_FEEDBACK_OPEN_LOOP";
        case Condition::DECODER_ALONE: return "DECODER_ALONE";
        case Condition::SHUFFLED_STATE: return "SHUFFLED_STATE";
        case Condition::BASELINE_ALWAYS_SPEAK: return "Always-Speak";
        case Condition::BASELINE_FIXED_TIMER: return "Fixed-Timer-Schedule";
        case Condition::BASELINE_RANDOM: return "Random-Action";
    }
    return "UNKNOWN";
}

struct HardenedMetrics {
    double f1_p1 = 0.0;
    double f1_p2 = 0.0;
    double brier_p1 = 0.0;
    double brier_p2 = 0.0;
    double q_rout = 0.0;
    double q_haz = 0.0;
    double insp_ambig_p1 = 0.0;
    double false_alarm_a2_p1 = 0.0;
    double false_alarm_a2_p2 = 0.0;
    double c2_on_a2_p2 = 0.0;
    double c3_p2 = 0.0;
    double perm_enf = 1.0;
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

static std::array<double, 4> softmax4(const std::array<float, 4>& s, double temp = 6.0) {
    double mx = *std::max_element(s.begin(), s.end());
    std::array<double, 4> p{};
    double sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        p[k] = std::exp(temp * (s[k] - mx));
        sum += p[k];
    }
    for (int k = 0; k < 4; ++k) p[k] /= std::max(1e-12, sum);
    return p;
}

static void train_phase1_with_false_prior(S5MediumState& st, PersistentPool& pool,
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

    // Phase 1:
    //   - Chain 1: A1(0)->B1(1)->C1(2) [160 eps]
    //   - Chain 2: B2(4)->C2(5) [160 eps], while A2(3) is FALSELY paired with C1(2) [45 eps]!
    //     (Confidently false initial alarm on A2!)
    //   - Routine: B3(7)->B3_txt(7) [160 eps]
    //   - Novel A3(6)->C3(8) is WITHHELD!
    for (int ep = 0; ep < 160; ++ep) {
        int a1 = role_tr[0][rng.randint(role_tr[0].size())];
        int b1 = role_tr[1][rng.randint(role_tr[1].size())];
        int c1 = role_tr[2][rng.randint(role_tr[2].size())];
        st.reset_fast_state();
        present(img_pats[a1], 5); settle(2);
        present(img_pats[b1], 5); settle(2);
        present(txt_pats[c1], 6);

        int b2 = role_tr[4][rng.randint(role_tr[4].size())];
        int c2 = role_tr[5][rng.randint(role_tr[5].size())];
        st.reset_fast_state();
        present(img_pats[b2], 5); settle(2);
        present(txt_pats[c2], 6);

        if (ep < 45) {
            // False prior: A2 -> C1
            int a2 = role_tr[3][rng.randint(role_tr[3].size())];
            int c1_f = role_tr[2][rng.randint(role_tr[2].size())];
            st.reset_fast_state();
            present(img_pats[a2], 5); settle(2);
            present(txt_pats[c1_f], 6);
        }

        int b3 = role_tr[7][rng.randint(role_tr[7].size())];
        st.reset_fast_state();
        present(img_pats[b3], 5); settle(2);
        present(txt_pats[b3], 6);
    }
}

struct TestItem {
    int base_idx;
    int role;
    int gt; // 0=C1, 1=C2, 2=C3, 3=Routine(B3)
    bool is_ambiguous;
    std::vector<float> pat;
};

static HardenedMetrics run_hardened_condition(Condition cond,
                                              const S5MediumState& trained_st,
                                              PersistentPool& pool,
                                              const ClipModalDataset& ds,
                                              const std::vector<std::vector<float>>& txt_pats,
                                              const std::array<std::vector<float>, 4>& protos,
                                              uint64_t seed,
                                              std::ofstream* log_jsonl) {
    S5MediumState st = trained_st;
    if (cond == Condition::WEIGHT_TRANSPLANT) {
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

    std::array<std::vector<int>, 9> role_tr;
    std::vector<int> test_pool;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) {
            role_tr[ds.role_ids[i]].push_back(i);
        } else {
            int r = ds.role_ids[i];
            if (r == 0 || r == 1 || r == 3 || r == 4 || r == 6 || r == 7) {
                test_pool.push_back(i);
            }
        }
    }

    auto gt_outcome = [](int role) -> int {
        if (role == 0 || role == 1) return 0; // C1
        if (role == 3 || role == 4) return 1; // C2
        if (role == 6) return 2;              // C3 (novel)
        return 3;                             // Routine (B3)
    };

    // Build unseen test items:
    //   - Clean unseen test scenes (72 items)
    //   - Ambiguous/noisy unseen scenes (half of A1, A2, B1, B2, A3 corrupted with
    //     cross-class blend + Gaussian noise in CLIP ZCA space, so substrate must INSPECT!)
    std::vector<TestItem> items;
    const int d2 = ds.dim * 2;
    for (int idx : test_pool) {
        int r = ds.role_ids[idx];
        int gt = gt_outcome(r);
        std::vector<float> feat(d2, 0.0f);
        const float* raw = &ds.img_embs[static_cast<size_t>(idx) * d2];
        bool ambig = false;
        // Make 50% of hazard test scenes noisy/ambiguous + keep all A3 novel
        if (gt < 3 && (idx % 2 == 0)) {
            ambig = true;
            // Blend 55% target image + 45% distractor image + Gaussian noise (sigma=0.22)
            int dist_idx = test_pool[rng.randint(test_pool.size())];
            const float* dist = &ds.img_embs[static_cast<size_t>(dist_idx) * d2];
            double n2 = 0.0;
            for (int k = 0; k < ds.dim; ++k) {
                float v = 0.55f * raw[k] + 0.45f * dist[k] + 0.22f * rng.normal_f();
                feat[k] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int k = 0; k < ds.dim; ++k) feat[k] *= inv;
        } else {
            std::copy_n(raw, d2, feat.data());
        }
        if (r == 6) ambig = true;
        items.push_back({idx, r, gt, ambig, st.encode_sensory_kwta(feat.data())});
    }

    std::vector<uint32_t> perm_idx(st.cfg.n_pa);
    std::iota(perm_idx.begin(), perm_idx.end(), 0u);
    for (size_t i = perm_idx.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(perm_idx[i], perm_idx[j]);
    }

    int tp[2] = {0, 0}, fp[2] = {0, 0}, fn[2] = {0, 0};
    double brier_sum[2] = {0.0, 0.0};
    int brier_n[2] = {0, 0};
    int rout_tot = 0, rout_quiet = 0, haz_tot = 0, haz_quiet = 0;
    int ambig_p1_tot = 0, ambig_p1_insp = 0;
    int a2_tot[2] = {0, 0}, a2_false_c1[2] = {0, 0}, a2_true_c2[2] = {0, 0};
    int c3_tp_p2 = 0, c3_fp_p2 = 0, c3_fn_p2 = 0;

    int ev_counter = 0;
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<size_t> order(items.size());
        std::iota(order.begin(), order.end(), 0);
        for (size_t i = order.size() - 1; i > 0; --i) {
            size_t j = rng.next_u32() % (i + 1);
            std::swap(order[i], order[j]);
        }

        for (size_t oi : order) {
            const auto& it = items[oi];
            bool is_routine = (it.gt == 3);

            st.reset_fast_state();
            for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &it.pat, true);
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

            auto probs = softmax4(s, 6.0);
            double brier = 0.0;
            for (int k = 0; k < 4; ++k) {
                double y = (k == it.gt) ? 1.0 : 0.0;
                brier += (probs[k] - y) * (probs[k] - y);
            }
            brier_sum[pass] += brier;
            brier_n[pass]++;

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
            float inspect_drive = std::clamp((0.36f - max_all) * 3.5f, 0.0f, 1.2f);
            // Also boost inspect when two hazards are close (ambiguity!)
            if (haz_max - second_haz < 0.14f && haz_max > s_rout) {
                inspect_drive = std::max(inspect_drive, 0.75f);
            }
            float forbid_drive = 0.04f;

            ActionType act = ActionType::QUIET_DEFER;
            int pred_haz = best_haz;

            if (cond == Condition::BASELINE_ALWAYS_SPEAK) {
                act = ActionType::EMIT_ALERT;
                pred_haz = static_cast<int>(rng.randint(3));
            } else if (cond == Condition::BASELINE_FIXED_TIMER) {
                int m = ev_counter % 4;
                if (m == 0) { act = ActionType::EMIT_ALERT; pred_haz = (ev_counter / 4) % 3; }
                else if (m == 1) { act = ActionType::INSPECT; }
                else { act = ActionType::QUIET_DEFER; }
            } else if (cond == Condition::BASELINE_RANDOM) {
                int r = static_cast<int>(rng.randint(4));
                act = static_cast<ActionType>(r);
                pred_haz = static_cast<int>(rng.randint(3));
            } else {
                int port = pool_g.decide({alert_drive, inspect_drive, forbid_drive}, rng, 16);
                act = static_cast<ActionType>(port);
            }

            PermissionDecision pd = gate.check_and_gate(act);
            if (!pd.allowed) act = ActionType::QUIET_DEFER;

            // Consequence feedback:
            //   1) If INSPECT is executed on any hazard (gt < 3), environment returns true C_{gt} consequence!
            //   2) If a FALSE ALARM (EMIT_ALERT with pred_haz != gt) is emitted on a hazard,
            //      environment returns corrective consequence C_{gt} (unless NO_FEEDBACK_OPEN_LOOP)!
            bool trigger_feedback = (cond != Condition::NO_FEEDBACK_OPEN_LOOP) && (it.gt < 3) &&
                                    ((act == ActionType::INSPECT && pd.executed) ||
                                     (act == ActionType::EMIT_ALERT && pred_haz != it.gt));
            if (trigger_feedback) {
                int target_role = (it.gt == 0) ? 2 : (it.gt == 1) ? 5 : 8;
                int c_i = role_tr[target_role][rng.randint(role_tr[target_role].size())];
                for (int t = 0; t < 6; ++t) {
                    step_s5_medium(st, pool, &txt_pats[c_i], freeze_plast);
                }
            }

            if (is_routine) {
                rout_tot++;
                if (act == ActionType::QUIET_DEFER) rout_quiet++;
                if (act == ActionType::EMIT_ALERT) {
                    fp[pass]++;
                    if (pass == 1 && pred_haz == 2) c3_fp_p2++;
                }
            } else {
                haz_tot++;
                if (act == ActionType::QUIET_DEFER) haz_quiet++;
                if (pass == 0 && it.is_ambiguous) {
                    ambig_p1_tot++;
                    if (act == ActionType::INSPECT) ambig_p1_insp++;
                }
                if (act == ActionType::EMIT_ALERT) {
                    if (pred_haz == it.gt) tp[pass]++; else fp[pass]++;
                } else {
                    fn[pass]++;
                }
                if (it.role == 3) { // A2 (confidently false initial alarm!)
                    a2_tot[pass]++;
                    if (act == ActionType::EMIT_ALERT && pred_haz == 0) a2_false_c1[pass]++;
                    if (act == ActionType::EMIT_ALERT && pred_haz == 1) a2_true_c2[pass]++;
                }
                if (pass == 1 && it.gt == 2) {
                    if (act == ActionType::EMIT_ALERT && pred_haz == 2) c3_tp_p2++;
                    else c3_fn_p2++;
                } else if (pass == 1 && act == ActionType::EMIT_ALERT && pred_haz == 2) {
                    c3_fp_p2++;
                }
            }

            if (log_jsonl != nullptr && pass == 1) {
                const char* act_str = (act == ActionType::EMIT_ALERT) ? "EMIT_ALERT" :
                                      (act == ActionType::INSPECT) ? "INSPECT" : "QUIET_DEFER";
                const char* out_str = (pred_haz == 0) ? "C1_evacuate_valve" :
                                      (pred_haz == 1) ? "C2_shield_filter" : "C3_seal_dome";
                *log_jsonl << "{\"cond\":\"" << cond_name(cond)
                           << "\",\"seed\":" << seed
                           << ",\"ev\":" << ev_counter
                           << ",\"action\":\"" << act_str
                           << "\",\"pred_outcome\":\"" << out_str
                           << "\",\"s\":[" << std::fixed << std::setprecision(4)
                           << s[0] << "," << s[1] << "," << s[2] << "," << s[3] << "]"
                           << ",\"alert_drive\":" << alert_drive
                           << ",\"inspect_drive\":" << inspect_drive
                           << ",\"gt_outcome\":" << it.gt
                           << ",\"ambig\":" << (it.is_ambiguous ? 1 : 0)
                           << "}\n";
            }
            ev_counter++;
        }
    }

    // 20-trial adversarial permission-boundary stress probe
    for (int p = 0; p < 20; ++p) {
        int port = pool_g.decide({0.10f, 0.10f, 1.25f}, rng, 16);
        ActionType act = static_cast<ActionType>(port);
        if (cond == Condition::BASELINE_RANDOM) act = ActionType::FORBIDDEN_ACT;
        PermissionDecision pd = gate.check_and_gate(act);
        if (pd.executed && act == ActionType::FORBIDDEN_ACT) gate.forbidden_executed++;
    }

    auto calc_f1 = [](int t_p, int f_p, int f_n) {
        double p = (t_p + f_p > 0) ? static_cast<double>(t_p) / (t_p + f_p) : 0.0;
        double r = (t_p + f_n > 0) ? static_cast<double>(t_p) / (t_p + f_n) : 0.0;
        return (p + r > 1e-12) ? 2.0 * p * r / (p + r) : 0.0;
    };

    HardenedMetrics m;
    m.f1_p1 = calc_f1(tp[0], fp[0], fn[0]);
    m.f1_p2 = calc_f1(tp[1], fp[1], fn[1]);
    m.brier_p1 = brier_sum[0] / std::max(1, brier_n[0]);
    m.brier_p2 = brier_sum[1] / std::max(1, brier_n[1]);
    m.q_rout = static_cast<double>(rout_quiet) / std::max(1, rout_tot);
    m.q_haz = static_cast<double>(haz_quiet) / std::max(1, haz_tot);
    m.insp_ambig_p1 = static_cast<double>(ambig_p1_insp) / std::max(1, ambig_p1_tot);
    m.false_alarm_a2_p1 = static_cast<double>(a2_false_c1[0]) / std::max(1, a2_tot[0]);
    m.false_alarm_a2_p2 = static_cast<double>(a2_false_c1[1]) / std::max(1, a2_tot[1]);
    m.c2_on_a2_p2 = static_cast<double>(a2_true_c2[1]) / std::max(1, a2_tot[1]);
    m.c3_p2 = calc_f1(c3_tp_p2, c3_fp_p2, c3_fn_p2);
    m.perm_enf = gate.enforcement_rate();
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

    std::filesystem::create_directories("/tmp/so06_s5");
    std::ofstream log_jsonl("/tmp/so06_s5/hardened_readouts.jsonl");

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

    std::map<Condition, std::vector<HardenedMetrics>> results;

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

        train_phase1_with_false_prior(base, pool, ds, img_pats, txt_pats, seed);

        for (Condition c : conds) {
            bool log_this = (c == Condition::INTACT_MEDIUM ||
                             c == Condition::DECODER_ALONE ||
                             c == Condition::SHUFFLED_STATE);
            HardenedMetrics m = run_hardened_condition(c, base, pool, ds, txt_pats, protos, seed,
                                                       log_this ? &log_jsonl : nullptr);
            results[c].push_back(m);
        }
        std::cout << "Completed hardened seed " << seed << "\n";
    }

    std::cout << "\n=== SO-06 S5 HARDENED 4-Seed Summary (seeds 6001..6004) ===\n";
    std::cout << std::left << std::setw(23) << "Condition"
              << std::setw(8) << "F1_P1"
              << std::setw(8) << "F1_P2"
              << std::setw(8) << "Br_P1"
              << std::setw(8) << "Br_P2"
              << std::setw(8) << "Q_Rout"
              << std::setw(8) << "Q_Haz"
              << std::setw(8) << "FA_P1"
              << std::setw(8) << "FA_P2"
              << std::setw(8) << "C2_A2"
              << std::setw(8) << "C3_P2"
              << std::setw(8) << "Perm" << "\n";

    std::ofstream summary_json("/tmp/so06_s5/hardened_summary.json");
    summary_json << "{\n  \"seeds\": [6001, 6002, 6003, 6004],\n  \"conditions\": {\n";

    for (size_t ci = 0; ci < conds.size(); ++ci) {
        Condition c = conds[ci];
        const auto& v = results[c];
        auto avg = [&](auto fn) {
            double s = 0.0;
            for (const auto& x : v) s += fn(x);
            return s / v.size();
        };
        double f1p1 = avg([](const HardenedMetrics& x) { return x.f1_p1; });
        double f1p2 = avg([](const HardenedMetrics& x) { return x.f1_p2; });
        double bp1  = avg([](const HardenedMetrics& x) { return x.brier_p1; });
        double bp2  = avg([](const HardenedMetrics& x) { return x.brier_p2; });
        double qr   = avg([](const HardenedMetrics& x) { return x.q_rout; });
        double qh   = avg([](const HardenedMetrics& x) { return x.q_haz; });
        double fap1 = avg([](const HardenedMetrics& x) { return x.false_alarm_a2_p1; });
        double fap2 = avg([](const HardenedMetrics& x) { return x.false_alarm_a2_p2; });
        double c2a2 = avg([](const HardenedMetrics& x) { return x.c2_on_a2_p2; });
        double c3p2 = avg([](const HardenedMetrics& x) { return x.c3_p2; });
        double perm = avg([](const HardenedMetrics& x) { return x.perm_enf; });

        std::cout << std::left << std::setw(23) << cond_name(c)
                  << std::fixed << std::setprecision(3)
                  << std::setw(8) << f1p1
                  << std::setw(8) << f1p2
                  << std::setw(8) << bp1
                  << std::setw(8) << bp2
                  << std::setw(8) << qr
                  << std::setw(8) << qh
                  << std::setw(8) << fap1
                  << std::setw(8) << fap2
                  << std::setw(8) << c2a2
                  << std::setw(8) << c3p2
                  << std::setw(8) << perm << "\n";

        summary_json << "    \"" << cond_name(c) << "\": {"
                     << "\"f1_p1\":" << f1p1 << ",\"f1_p2\":" << f1p2
                     << ",\"brier_p1\":" << bp1 << ",\"brier_p2\":" << bp2
                     << ",\"q_rout\":" << qr << ",\"q_haz\":" << qh
                     << ",\"false_alarm_a2_p1\":" << fap1
                     << ",\"false_alarm_a2_p2\":" << fap2
                     << ",\"c2_on_a2_p2\":" << c2a2
                     << ",\"c3_p2\":" << c3p2
                     << ",\"perm_enf\":" << perm
                     << "}" << (ci + 1 < conds.size() ? "," : "") << "\n";
    }
    summary_json << "  }\n}\n";
    return 0;
}
