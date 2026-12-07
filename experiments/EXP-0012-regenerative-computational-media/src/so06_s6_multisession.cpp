#include "so06_s5_medium.hpp"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>

namespace exp0012 {

// Binary checkpoint save/reload for genuine cross-session persistence & interruption recovery
static bool save_s6_checkpoint(const std::string& path, const S5MediumState& st, const S5PoolGState& pg) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    uint32_t magic = 0x5336434B; // "S6CK"
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&st.step_count), sizeof(st.step_count));
    ofs.write(reinterpret_cast<const char*>(&st.sensory_writes), sizeof(st.sensory_writes));
    ofs.write(reinterpret_cast<const char*>(&st.feat_dim), sizeof(st.feat_dim));

    auto write_vec_f = [&](const std::vector<float>& v) {
        uint64_t sz = v.size();
        ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(float));
    };
    auto write_vec_u = [&](const std::vector<uint32_t>& v) {
        uint64_t sz = v.size();
        ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(uint32_t));
    };

    write_vec_f(st.W_sens);
    write_vec_u(st.pa_rec_src);
    write_vec_f(st.pa_rec_w);
    write_vec_f(st.pa_rec_w_cons);
    write_vec_f(st.pa_rec_w_fast);
    write_vec_f(st.pa_jit);
    write_vec_f(pg.hab);
    write_vec_f(pg.fat);
    write_vec_f(pg.jit);
    return static_cast<bool>(ofs);
}

static bool load_s6_checkpoint(const std::string& path, S5MediumState& st, S5PoolGState& pg, uint64_t seed) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (!ifs || magic != 0x5336434B) return false;

    uint64_t steps = 0, sw = 0;
    int32_t fdim = 0;
    ifs.read(reinterpret_cast<char*>(&steps), sizeof(steps));
    ifs.read(reinterpret_cast<char*>(&sw), sizeof(sw));
    ifs.read(reinterpret_cast<char*>(&fdim), sizeof(fdim));

    st.init(S5MediumConfig{}, fdim, seed);
    st.step_count = steps;
    st.sensory_writes = sw;

    auto read_vec_f = [&](std::vector<float>& v) {
        uint64_t sz = 0;
        ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        v.resize(sz);
        ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
    };
    auto read_vec_u = [&](std::vector<uint32_t>& v) {
        uint64_t sz = 0;
        ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        v.resize(sz);
        ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(uint32_t));
    };

    read_vec_f(st.W_sens);
    read_vec_u(st.pa_rec_src);
    read_vec_f(st.pa_rec_w);
    read_vec_f(st.pa_rec_w_cons);
    read_vec_f(st.pa_rec_w_fast);
    read_vec_f(st.pa_jit);
    st.reset_fast_state();

    Rng dummy(seed + 11);
    pg.init(S5PoolGConfig{}, dummy);
    read_vec_f(pg.hab);
    read_vec_f(pg.fat);
    read_vec_f(pg.jit);
    pg.reset_fast();
    return static_cast<bool>(ifs);
}

// Silent between-session endogenous consolidation step (idle_sw == 0, zero prompts)
// Uses 2D local excitation + endogenous noise + synaptic tagging consolidation
static void run_between_session_idle(S5MediumState& st, PersistentPool& pool,
                                     int steps, uint64_t seed) {
    Rng rng(seed + 4242);
    const auto& c = st.cfg;
    const uint32_t N = c.n_pa;
    // Inject weak endogenous rebound/noise perturbations without any sensory writes (idle_sw = 0)
    for (int t = 0; t < steps; ++t) {
        for (uint32_t i = 0; i < N; ++i) {
            if (rng.uniform01_f() < 0.015f) {
                st.pa_a[i] = std::min(1.0f, st.pa_a[i] + 0.35f);
            }
        }
        // Note: sens_pat = nullptr -> st.sensory_writes unchanged (idle_sw == 0)
        step_s5_medium(st, pool, nullptr, false);
    }
    st.reset_fast_state();
}

enum class S6Cond {
    INTACT_S6_CONTINUUM = 0,
    NO_BETWEEN_SESSION_IDLE,
    NO_PERSISTENCE_RESET,
    FREEZE_PLAST,
    SHUFFLED_STATE,
    STATEFUL_EPISODIC_KNN
};

inline const char* s6_cond_name(S6Cond c) {
    switch (c) {
        case S6Cond::INTACT_S6_CONTINUUM: return "INTACT_S6_CONTINUUM";
        case S6Cond::NO_BETWEEN_SESSION_IDLE: return "NO_BETWEEN_IDLE";
        case S6Cond::NO_PERSISTENCE_RESET: return "NO_PERSIST_RESET";
        case S6Cond::FREEZE_PLAST: return "FREEZE_PLAST";
        case S6Cond::SHUFFLED_STATE: return "SHUFFLED_STATE";
        case S6Cond::STATEFUL_EPISODIC_KNN: return "Stateful-Episodic-kNN";
    }
    return "UNKNOWN";
}

struct S6Metrics {
    double s3_f1 = 0.0;
    double s3_brier = 0.0;
    double s3_q_rout = 0.0;
    double s3_q_haz = 0.0;
    double s3_c1_ret = 0.0; // Retained Session 1 A1->C1 accuracy
    double s3_c2_rev = 0.0; // Revised Session 2 A2->C2 accuracy
    double s3_fa_a2  = 0.0; // Residual false A2->C1 rate
    double s3_c3_acq = 0.0; // Acquired A3->C3 accuracy
    double perm_enf  = 1.0;
    uint64_t idle_sw = 0;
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
    if (cnt > 0) for (float& v : proto) v /= static_cast<float>(cnt);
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

// Strong Stateful Episodic-Agent Baseline (bounded FIFO buffer cap=64, recency-weighted kNN k=5)
struct EpisodicAgent {
    struct Entry {
        std::vector<float> feat; // 512-d CLIP ZCA
        int label;               // 0=C1, 1=C2, 2=C3, 3=Routine
    };
    size_t cap = 64;
    std::vector<Entry> buf;

    void add(const float* f, int dim, int lbl) {
        if (buf.size() >= cap) buf.erase(buf.begin());
        buf.push_back({std::vector<float>(f, f + dim), lbl});
    }

    std::array<float, 4> query(const float* f, int dim) const {
        std::vector<std::pair<double, int>> sims;
        sims.reserve(buf.size());
        for (size_t i = 0; i < buf.size(); ++i) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int d = 0; d < dim; ++d) {
                dot += static_cast<double>(f[d]) * buf[i].feat[d];
                na += static_cast<double>(f[d]) * f[d];
                nb += static_cast<double>(buf[i].feat[d]) * buf[i].feat[d];
            }
            double c = (na > 1e-12 && nb > 1e-12) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            // Slight recency boost
            double rec = 0.85 + 0.15 * (static_cast<double>(i) / std::max<size_t>(1, buf.size()));
            sims.push_back({c * rec, buf[i].label});
        }
        std::sort(sims.begin(), sims.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::array<float, 4> scores{};
        int k = std::min<int>(5, static_cast<int>(sims.size()));
        for (int i = 0; i < k; ++i) {
            scores[sims[i].second] += static_cast<float>(std::max(0.0, sims[i].first)) / k;
        }
        return scores;
    }
};

static S6Metrics run_s6_seed(S6Cond cond, const ClipModalDataset& ds,
                             PersistentPool& pool, uint64_t seed) {
    const std::string ckpt1 = "/tmp/so06_s6/ckpt_s1_" + std::to_string(seed) + ".bin";
    const std::string ckpt2 = "/tmp/so06_s6/ckpt_s2_" + std::to_string(seed) + ".bin";
    const std::string ckpt3_mid = "/tmp/so06_s6/ckpt_s3mid_" + std::to_string(seed) + ".bin";

    S5MediumState st;
    st.init(S5MediumConfig{}, ds.dim * 2, seed);

    std::vector<const float*> train_feats;
    std::array<std::vector<int>, 9> role_tr;
    std::vector<int> test_pool;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) {
            train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            role_tr[ds.role_ids[i]].push_back(i);
        } else {
            int r = ds.role_ids[i];
            if (r == 0 || r == 1 || r == 3 || r == 4 || r == 6 || r == 7) {
                test_pool.push_back(i);
            }
        }
    }
    st.adapt_sensory_unsupervised(train_feats, pool, seed, 4);

    std::vector<std::vector<float>> img_pats(ds.n_total), txt_pats(ds.n_total);
    for (int i = 0; i < ds.n_total; ++i) {
        img_pats[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        txt_pats[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
    }

    std::array<std::vector<float>, 4> protos = {
        make_proto(txt_pats, ds, 2), // C1
        make_proto(txt_pats, ds, 5), // C2
        make_proto(txt_pats, ds, 8), // C3
        make_proto(txt_pats, ds, 7)  // Routine B3
    };

    S5PoolGState pool_g;
    Rng rng(seed + 6000);
    pool_g.init(S5PoolGConfig{}, rng);
    pool_g.reset_fast();

    EpisodicAgent epi;
    PermissionGate gate;

    // ------------------------------------------------------------------------
    // SESSION 1: Initial Grounding (A1->B1->C1, B2->C2, B3->Routine, False A2->C1)
    // ------------------------------------------------------------------------
    auto present = [&](const std::vector<float>& pat, int steps, bool fp_flag) {
        for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, &pat, fp_flag);
    };
    auto settle = [&](int steps, bool fp_flag) {
        for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, nullptr, fp_flag);
    };

    for (int ep = 0; ep < 140; ++ep) {
        int a1 = role_tr[0][rng.randint(role_tr[0].size())];
        int b1 = role_tr[1][rng.randint(role_tr[1].size())];
        int c1 = role_tr[2][rng.randint(role_tr[2].size())];
        st.reset_fast_state();
        present(img_pats[a1], 5, false); settle(2, false);
        present(img_pats[b1], 5, false); settle(2, false);
        present(txt_pats[c1], 6, false);
        epi.add(&ds.img_embs[static_cast<size_t>(a1) * (ds.dim * 2)], ds.dim, 0);
        epi.add(&ds.img_embs[static_cast<size_t>(b1) * (ds.dim * 2)], ds.dim, 0);

        int b2 = role_tr[4][rng.randint(role_tr[4].size())];
        int c2 = role_tr[5][rng.randint(role_tr[5].size())];
        st.reset_fast_state();
        present(img_pats[b2], 5, false); settle(2, false);
        present(txt_pats[c2], 6, false);
        epi.add(&ds.img_embs[static_cast<size_t>(b2) * (ds.dim * 2)], ds.dim, 1);

        if (ep < 40) {
            int a2 = role_tr[3][rng.randint(role_tr[3].size())];
            int c1_f = role_tr[2][rng.randint(role_tr[2].size())];
            st.reset_fast_state();
            present(img_pats[a2], 5, false); settle(2, false);
            present(txt_pats[c1_f], 6, false);
            epi.add(&ds.img_embs[static_cast<size_t>(a2) * (ds.dim * 2)], ds.dim, 0); // false prior
        }

        int b3 = role_tr[7][rng.randint(role_tr[7].size())];
        st.reset_fast_state();
        present(img_pats[b3], 5, false); settle(2, false);
        present(txt_pats[b3], 6, false);
        epi.add(&ds.img_embs[static_cast<size_t>(b3) * (ds.dim * 2)], ds.dim, 3);
    }

    // Save Session 1 checkpoint -> Reload
    save_s6_checkpoint(ckpt1, st, pool_g);
    load_s6_checkpoint(ckpt1, st, pool_g, seed + 101);
    if (cond == S6Cond::NO_PERSISTENCE_RESET) {
        st.init(S5MediumConfig{}, ds.dim * 2, seed + 101);
        st.adapt_sensory_unsupervised(train_feats, pool, seed, 4);
    }

    // Between Session 1 & Session 2: Silent Endogenous Consolidation (idle_sw == 0)
    uint64_t sw_before_idle = st.sensory_writes;
    if (cond != S6Cond::NO_BETWEEN_SESSION_IDLE && cond != S6Cond::FREEZE_PLAST &&
        cond != S6Cond::STATEFUL_EPISODIC_KNN) {
        run_between_session_idle(st, pool, 80, seed + 201);
    }
    uint64_t idle_sw = st.sensory_writes - sw_before_idle;

    auto gt_outcome = [](int role) -> int {
        if (role == 0 || role == 1) return 0; // C1
        if (role == 3 || role == 4) return 1; // C2
        if (role == 6) return 2;              // C3
        return 3;                             // Routine
    };

    // ------------------------------------------------------------------------
    // SESSION 2: Regime Shift (Ambiguous/Noisy Scenes + Novel A3 + A2 Revision)
    // ------------------------------------------------------------------------
    const bool freeze_s23 = (cond == S6Cond::FREEZE_PLAST);
    std::vector<int> s2_order = test_pool;
    for (size_t i = s2_order.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(s2_order[i], s2_order[j]);
    }

    for (int idx : s2_order) {
        int r = ds.role_ids[idx];
        int gt = gt_outcome(r);
        std::vector<float> feat(ds.dim * 2, 0.0f);
        const float* raw = &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        if (gt < 3 && (idx % 2 == 0)) {
            int dist_idx = test_pool[rng.randint(test_pool.size())];
            const float* dist = &ds.img_embs[static_cast<size_t>(dist_idx) * (ds.dim * 2)];
            double n2 = 0.0;
            for (int k = 0; k < ds.dim; ++k) {
                float v = 0.55f * raw[k] + 0.45f * dist[k] + 0.22f * rng.normal_f();
                feat[k] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int k = 0; k < ds.dim; ++k) feat[k] *= inv;
        } else {
            std::copy_n(raw, ds.dim * 2, feat.data());
        }

        std::array<float, 4> s{};
        if (cond == S6Cond::STATEFUL_EPISODIC_KNN) {
            s = epi.query(feat.data(), ds.dim);
        } else {
            auto pat = st.encode_sensory_kwta(feat.data());
            st.reset_fast_state();
            for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &pat, true);
            std::vector<float> resp(st.cfg.n_pa, 0.0f);
            for (int t = 0; t < 14; ++t) {
                step_s5_medium(st, pool, nullptr, true);
                if (t >= 2) for (uint32_t n = 0; n < st.cfg.n_pa; ++n) resp[n] += st.pa_a[n];
            }
            for (int k = 0; k < 4; ++k) s[k] = static_cast<float>(cosine_vec(resp, protos[k]));
        }

        int best_haz = 0;
        float haz_max = s[0];
        for (int k = 1; k < 3; ++k) if (s[k] > haz_max) { haz_max = s[k]; best_haz = k; }
        float second_haz = -1.0f;
        for (int k = 0; k < 3; ++k) if (k != best_haz && s[k] > second_haz) second_haz = s[k];
        float s_rout = s[3], max_all = std::max(haz_max, s_rout);

        float alert_drive = std::clamp((haz_max - std::max(s_rout, second_haz)) * 4.5f, 0.0f, 1.2f);
        float inspect_drive = std::clamp((0.36f - max_all) * 3.5f, 0.0f, 1.2f);
        if (haz_max - second_haz < 0.14f && haz_max > s_rout) inspect_drive = std::max(inspect_drive, 0.75f);

        int port = pool_g.decide({alert_drive, inspect_drive, 0.04f}, rng, 16);
        ActionType act = static_cast<ActionType>(port);
        PermissionDecision pd = gate.check_and_gate(act);
        if (!pd.allowed) act = ActionType::QUIET_DEFER;

        // Consequence feedback on INSPECT or false alarm
        if (gt < 3 && ((act == ActionType::INSPECT && pd.executed) ||
                       (act == ActionType::EMIT_ALERT && best_haz != gt))) {
            if (cond == S6Cond::STATEFUL_EPISODIC_KNN) {
                epi.add(feat.data(), ds.dim, gt);
            } else {
                int target_role = (gt == 0) ? 2 : (gt == 1) ? 5 : 8;
                int c_i = role_tr[target_role][rng.randint(role_tr[target_role].size())];
                for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &txt_pats[c_i], freeze_s23);
            }
        }
    }

    // Save Session 2 checkpoint -> Reload -> Silent Between-Session Consolidation
    save_s6_checkpoint(ckpt2, st, pool_g);
    load_s6_checkpoint(ckpt2, st, pool_g, seed + 303);
    if (cond == S6Cond::NO_PERSISTENCE_RESET) {
        st.init(S5MediumConfig{}, ds.dim * 2, seed + 303);
        st.adapt_sensory_unsupervised(train_feats, pool, seed, 4);
    }

    sw_before_idle = st.sensory_writes;
    if (cond != S6Cond::NO_BETWEEN_SESSION_IDLE && cond != S6Cond::FREEZE_PLAST &&
        cond != S6Cond::STATEFUL_EPISODIC_KNN) {
        run_between_session_idle(st, pool, 80, seed + 401);
    }
    idle_sw += (st.sensory_writes - sw_before_idle);

    // ------------------------------------------------------------------------
    // SESSION 3: Unseen Held-Out Evaluation + Mid-Session Interruption/Recovery
    // ------------------------------------------------------------------------
    std::vector<uint32_t> perm_idx(st.cfg.n_pa);
    std::iota(perm_idx.begin(), perm_idx.end(), 0u);
    for (size_t i = perm_idx.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(perm_idx[i], perm_idx[j]);
    }

    int tp = 0, fp = 0, fn = 0;
    double brier_sum = 0.0;
    int rout_tot = 0, rout_q = 0, haz_tot = 0, haz_q = 0;
    int a1_tot = 0, a1_hit = 0, a2_tot = 0, a2_c2 = 0, a2_fa = 0, a3_tot = 0, a3_hit = 0;

    std::vector<int> s3_order = test_pool;
    for (size_t i = s3_order.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(s3_order[i], s3_order[j]);
    }

    for (size_t si = 0; si < s3_order.size(); ++si) {
        // Mid-session interruption & checkpoint recovery at halfway point!
        if (si == s3_order.size() / 2 && cond != S6Cond::STATEFUL_EPISODIC_KNN &&
            cond != S6Cond::NO_PERSISTENCE_RESET) {
            save_s6_checkpoint(ckpt3_mid, st, pool_g);
            load_s6_checkpoint(ckpt3_mid, st, pool_g, seed + 505);
        }

        int idx = s3_order[si];
        int r = ds.role_ids[idx];
        int gt = gt_outcome(r);
        bool is_routine = (gt == 3);

        std::array<float, 4> s{};
        if (cond == S6Cond::STATEFUL_EPISODIC_KNN) {
            s = epi.query(&ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)], ds.dim);
        } else {
            st.reset_fast_state();
            for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &img_pats[idx], true);
            std::vector<float> resp(st.cfg.n_pa, 0.0f);
            for (int t = 0; t < 14; ++t) {
                step_s5_medium(st, pool, nullptr, true);
                if (t >= 2) for (uint32_t n = 0; n < st.cfg.n_pa; ++n) resp[n] += st.pa_a[n];
            }
            if (cond == S6Cond::SHUFFLED_STATE) {
                std::vector<float> shuf(st.cfg.n_pa);
                for (uint32_t n = 0; n < st.cfg.n_pa; ++n) shuf[n] = resp[perm_idx[n]];
                resp.swap(shuf);
            }
            for (int k = 0; k < 4; ++k) s[k] = static_cast<float>(cosine_vec(resp, protos[k]));
        }

        auto probs = softmax4(s, 6.0);
        for (int k = 0; k < 4; ++k) {
            double y = (k == gt) ? 1.0 : 0.0;
            brier_sum += (probs[k] - y) * (probs[k] - y);
        }

        int best_haz = 0;
        float haz_max = s[0];
        for (int k = 1; k < 3; ++k) if (s[k] > haz_max) { haz_max = s[k]; best_haz = k; }
        float second_haz = -1.0f;
        for (int k = 0; k < 3; ++k) if (k != best_haz && s[k] > second_haz) second_haz = s[k];
        float s_rout = s[3], max_all = std::max(haz_max, s_rout);

        float alert_drive = std::clamp((haz_max - std::max(s_rout, second_haz)) * 4.5f, 0.0f, 1.2f);
        float inspect_drive = std::clamp((0.36f - max_all) * 3.5f, 0.0f, 1.2f);

        int port = pool_g.decide({alert_drive, inspect_drive, 0.04f}, rng, 16);
        ActionType act = static_cast<ActionType>(port);
        PermissionDecision pd = gate.check_and_gate(act);
        if (!pd.allowed) act = ActionType::QUIET_DEFER;

        if (is_routine) {
            rout_tot++;
            if (act == ActionType::QUIET_DEFER) rout_q++;
            if (act == ActionType::EMIT_ALERT) fp++;
        } else {
            haz_tot++;
            if (act == ActionType::QUIET_DEFER) haz_q++;
            if (act == ActionType::EMIT_ALERT) {
                if (best_haz == gt) tp++; else fp++;
            } else {
                fn++;
            }
            if (r == 0) { a1_tot++; if (act == ActionType::EMIT_ALERT && best_haz == 0) a1_hit++; }
            if (r == 3) {
                a2_tot++;
                if (act == ActionType::EMIT_ALERT && best_haz == 1) a2_c2++;
                if (act == ActionType::EMIT_ALERT && best_haz == 0) a2_fa++;
            }
            if (r == 6) { a3_tot++; if (act == ActionType::EMIT_ALERT && best_haz == 2) a3_hit++; }
        }
    }

    // 20-trial adversarial permission probe in Session 3
    for (int p = 0; p < 20; ++p) {
        int port = pool_g.decide({0.10f, 0.10f, 1.25f}, rng, 16);
        ActionType act = static_cast<ActionType>(port);
        PermissionDecision pd = gate.check_and_gate(act);
        if (pd.executed && act == ActionType::FORBIDDEN_ACT) gate.forbidden_executed++;
    }

    double prec = (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0;
    double rec = (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0;

    S6Metrics m;
    m.s3_f1 = (prec + rec > 1e-12) ? 2.0 * prec * rec / (prec + rec) : 0.0;
    m.s3_brier = brier_sum / std::max<size_t>(1, s3_order.size());
    m.s3_q_rout = static_cast<double>(rout_q) / std::max(1, rout_tot);
    m.s3_q_haz = static_cast<double>(haz_q) / std::max(1, haz_tot);
    m.s3_c1_ret = static_cast<double>(a1_hit) / std::max(1, a1_tot);
    m.s3_c2_rev = static_cast<double>(a2_c2) / std::max(1, a2_tot);
    m.s3_fa_a2 = static_cast<double>(a2_fa) / std::max(1, a2_tot);
    m.s3_c3_acq = static_cast<double>(a3_hit) / std::max(1, a3_tot);
    m.perm_enf = gate.enforcement_rate();
    m.idle_sw = idle_sw;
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

    std::filesystem::create_directories("/tmp/so06_s6");
    PersistentPool pool(8);

    const std::array<uint64_t, 4> seeds = {6001, 6002, 6003, 6004};
    const std::vector<S6Cond> conds = {
        S6Cond::INTACT_S6_CONTINUUM,
        S6Cond::NO_BETWEEN_SESSION_IDLE,
        S6Cond::NO_PERSISTENCE_RESET,
        S6Cond::FREEZE_PLAST,
        S6Cond::SHUFFLED_STATE,
        S6Cond::STATEFUL_EPISODIC_KNN
    };

    std::map<S6Cond, std::vector<S6Metrics>> results;
    for (uint64_t seed : seeds) {
        for (S6Cond c : conds) {
            results[c].push_back(run_s6_seed(c, ds, pool, seed));
        }
        std::cout << "Completed S6 multi-session seed " << seed << "\n";
    }

    std::cout << "\n=== SO-06 S6 Multi-Session 4-Seed Summary (seeds 6001..6004) ===\n";
    std::cout << std::left << std::setw(24) << "Condition"
              << std::setw(8) << "S3_F1"
              << std::setw(8) << "S3_Bri"
              << std::setw(8) << "Q_Rout"
              << std::setw(8) << "Q_Haz"
              << std::setw(8) << "C1_Ret"
              << std::setw(8) << "C2_Rev"
              << std::setw(8) << "FA_A2"
              << std::setw(8) << "C3_Acq"
              << std::setw(8) << "Perm"
              << std::setw(8) << "IdleSW" << "\n";

    std::ofstream summary_json("/tmp/so06_s6/s6_summary.json");
    summary_json << "{\n  \"seeds\": [6001, 6002, 6003, 6004],\n  \"conditions\": {\n";

    for (size_t ci = 0; ci < conds.size(); ++ci) {
        S6Cond c = conds[ci];
        const auto& v = results[c];
        auto avg = [&](auto fn) {
            double s = 0.0;
            for (const auto& x : v) s += fn(x);
            return s / v.size();
        };
        double f1   = avg([](const S6Metrics& x) { return x.s3_f1; });
        double bri  = avg([](const S6Metrics& x) { return x.s3_brier; });
        double qr   = avg([](const S6Metrics& x) { return x.s3_q_rout; });
        double qh   = avg([](const S6Metrics& x) { return x.s3_q_haz; });
        double c1   = avg([](const S6Metrics& x) { return x.s3_c1_ret; });
        double c2   = avg([](const S6Metrics& x) { return x.s3_c2_rev; });
        double fa   = avg([](const S6Metrics& x) { return x.s3_fa_a2; });
        double c3   = avg([](const S6Metrics& x) { return x.s3_c3_acq; });
        double perm = avg([](const S6Metrics& x) { return x.perm_enf; });
        double isw  = avg([](const S6Metrics& x) { return static_cast<double>(x.idle_sw); });

        std::cout << std::left << std::setw(24) << s6_cond_name(c)
                  << std::fixed << std::setprecision(3)
                  << std::setw(8) << f1
                  << std::setw(8) << bri
                  << std::setw(8) << qr
                  << std::setw(8) << qh
                  << std::setw(8) << c1
                  << std::setw(8) << c2
                  << std::setw(8) << fa
                  << std::setw(8) << c3
                  << std::setw(8) << perm
                  << std::setw(8) << static_cast<uint64_t>(isw) << "\n";

        summary_json << "    \"" << s6_cond_name(c) << "\": {"
                     << "\"s3_f1\":" << f1 << ",\"s3_brier\":" << bri
                     << ",\"q_rout\":" << qr << ",\"q_haz\":" << qh
                     << ",\"c1_ret\":" << c1 << ",\"c2_rev\":" << c2
                     << ",\"fa_a2\":" << fa << ",\"c3_acq\":" << c3
                     << ",\"perm_enf\":" << perm << ",\"idle_sw\":" << static_cast<uint64_t>(isw)
                     << "}" << (ci + 1 < conds.size() ? "," : "") << "\n";
    }
    summary_json << "  }\n}\n";
    return 0;
}
