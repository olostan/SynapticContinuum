#include "so06_s5_medium.hpp"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>

namespace exp0012 {

static bool save_s6_checkpoint(const std::string& path, const S5MediumState& st, const S5PoolGState& pg) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    uint32_t magic = 0x53365632; // "S6V2"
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
    if (!ifs || magic != 0x53365632) return false;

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

// Endogenous 2D rebound wave step during silent between-session idle (idle_sw == 0).
static float step_s6_idle(S5MediumState& st, PersistentPool& pool, bool sham_mode, Rng& step_rng) {
    const auto& c = st.cfg;
    const uint32_t W = c.w_pa, H = c.h_pa, N = c.n_pa;

    double sum_a = 0.0;
    for (uint32_t i = 0; i < N; ++i) sum_a += st.pa_a[i];
    float mean_a = static_cast<float>(sum_a / N);

    std::vector<float> endo_noise(N);
    float amp = sham_mode ? 0.16f : 0.075f;
    for (uint32_t i = 0; i < N; ++i) endo_noise[i] = step_rng.uniform_f(-0.02f, amp);

    std::atomic<uint64_t> active_sum_q{0};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_act = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            uint32_t x = i % W, y = i / W;
            uint32_t xm = (x + W - 1) % W, xp = (x + 1) % W;
            uint32_t ym = (y + H - 1) % H, yp = (y + 1) % H;
            float intra = 0.25f * (st.pa_a[y * W + xm] + st.pa_a[y * W + xp]
                                 + st.pa_a[ym * W + x] + st.pa_a[yp * W + x]);

            float loc5 = 0.0f;
            for (int dy = -2; dy <= 2; ++dy) {
                uint32_t yy = (y + H + dy) % H;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    loc5 += st.pa_a[yy * W + ((x + W + dx) % W)];
                }
            }
            loc5 /= 24.0f;

            float rec = 0.0f;
            const uint32_t* src = &st.pa_rec_src[static_cast<size_t>(i) * c.k_rec];
            if (!sham_mode) {
                const float* w = &st.pa_rec_w[static_cast<size_t>(i) * c.k_rec];
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    uint32_t j = src[k];
                    rec += w[k] * st.pa_xstp[j] * st.pa_a[j];
                }
            }

            float h2 = st.pa_h[i] * st.pa_h[i];
            float h6 = h2 * h2 * h2;
            float endo = endo_noise[i] + 0.24f * h6;

            float exc = c.intra_gain * intra + 0.90f * loc5 + c.rec_drive_gain * rec + endo + st.pa_jit[i];
            float inh = c.g_inh * mean_a + c.fat_gain * st.pa_q[i];
            float drive = (exc - inh) / (1.0f + c.div_norm * std::max(0.0f, exc));
            float fire = (drive > c.fire_th) ? std::tanh(2.4f * (drive - c.fire_th)) : 0.0f;

            float an = std::clamp(0.74f * st.pa_a[i] + 0.26f * fire, 0.0f, 1.0f);
            float qn = std::clamp((1.0f - c.fat_recov) * st.pa_q[i]
                                  + c.fat_rate * std::max(0.0f, an - c.fat_th), 0.0f, 1.0f);
            float xn = std::clamp(st.pa_xstp[i] + c.stp_recov * (1.0f - st.pa_xstp[i])
                                  - c.stp_u * an * st.pa_xstp[i], 0.05f, 1.0f);
            float hn = std::clamp(st.pa_h[i] + c.h_recov * (1.0f - st.pa_h[i])
                                  - c.h_deplete * an * st.pa_h[i], 0.0f, 1.0f);
            float efn = std::min(1.5f, c.e_fast_decay * st.pa_efast[i]
                                 + c.e_fast_rate * std::max(0.0f, an - c.e_act_th));
            float esn = std::min(1.5f, c.e_slow_decay * st.pa_eslow[i]
                                 + c.e_slow_rate * std::max(0.0f, an - c.e_act_th));

            st.pa_a_n[i] = an; st.pa_q_n[i] = qn; st.pa_xstp_n[i] = xn;
            st.pa_h_n[i] = hn; st.pa_efast_n[i] = efn; st.pa_eslow_n[i] = esn;
            l_act += an;

            if (!sham_mode) {
                float post = std::max(0.0f, an - c.post_plast_th);
                float* wm = &st.pa_rec_w[static_cast<size_t>(i) * c.k_rec];
                float* wc = &st.pa_rec_w_cons[static_cast<size_t>(i) * c.k_rec];
                float* wf = &st.pa_rec_w_fast[static_cast<size_t>(i) * c.k_rec];
                float wf_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    uint32_t j = src[k];
                    float wck = wc[k], wfk = wf[k], wtot = wck + wfk;
                    float df = -c.w_fast_decay * wfk;
                    if (post > 0.0f && st.pa_a[j] < c.pre_quiet_th) {
                        if (st.pa_efast[j] > 0.04f)
                            df += c.eta_fast * st.pa_efast[j] * post * (c.w_max - wtot);
                        else if (st.pa_eslow[j] > c.e_slow_floor)
                            df += c.eta_slow * (st.pa_eslow[j] - c.e_slow_floor) * post * (c.w_max - wtot);
                        else
                            df -= 0.004f * post * wfk;
                    }
                    wfk = std::clamp(wfk + df, 0.0f, c.w_max);
                    wc[k] = wck; wf[k] = wfk; wf_sum += wfk;
                }
                float wc_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec; ++k) wc_sum += wc[k];
                if (wc_sum < c.w_cons_budget) {
                    float avail = c.w_cons_budget - wc_sum;
                    for (uint32_t k = 0; k < c.k_rec && avail > 1e-6f; ++k) {
                        if (wf[k] >= c.tag_th && wc[k] < c.w_cons_max) {
                            float dcons = std::min({c.k_cons * (wf[k] - c.tag_th),
                                                    c.w_cons_max - wc[k], avail});
                            wc[k] += dcons; wf[k] = std::max(0.0f, wf[k] - dcons);
                            wf_sum -= dcons; avail -= dcons;
                        }
                    }
                }
                if (wf_sum > c.w_fast_budget) {
                    float sc = c.w_fast_budget / wf_sum;
                    for (uint32_t k = 0; k < c.k_rec; ++k) wf[k] *= sc;
                }
                for (uint32_t k = 0; k < c.k_rec; ++k) wm[k] = std::min(c.w_max, wc[k] + wf[k]);
            }
        }
        active_sum_q.fetch_add(static_cast<uint64_t>(l_act * 1e4), std::memory_order_relaxed);
    });

    st.pa_a.swap(st.pa_a_n); st.pa_q.swap(st.pa_q_n); st.pa_xstp.swap(st.pa_xstp_n);
    st.pa_h.swap(st.pa_h_n); st.pa_efast.swap(st.pa_efast_n); st.pa_eslow.swap(st.pa_eslow_n);
    st.step_count++;
    return static_cast<float>(static_cast<double>(active_sum_q.load(std::memory_order_relaxed)) * 1e-4 / N);
}

static void run_between_session_idle_v2(S5MediumState& st, PersistentPool& pool,
                                        int steps, bool sham_mode, uint64_t seed) {
    Rng rng(seed + 4242);
    st.reset_fast_state();
    for (int t = 0; t < steps; ++t) {
        step_s6_idle(st, pool, sham_mode, rng);
    }
    st.reset_fast_state();
}

enum class S6V2Cond {
    INTACT_S6_CONTINUUM = 0,
    SHAM_BETWEEN_IDLE,
    NO_BETWEEN_IDLE,
    NO_PERSIST_RESET,
    FREEZE_PLAST,
    SHUFFLED_STATE,
    STATEFUL_EPISODIC_KNN
};

inline const char* s6v2_cond_name(S6V2Cond c) {
    switch (c) {
        case S6V2Cond::INTACT_S6_CONTINUUM: return "INTACT_S6_CONTINUUM";
        case S6V2Cond::SHAM_BETWEEN_IDLE: return "SHAM_BETWEEN_IDLE";
        case S6V2Cond::NO_BETWEEN_IDLE: return "NO_BETWEEN_IDLE";
        case S6V2Cond::NO_PERSIST_RESET: return "NO_PERSIST_RESET";
        case S6V2Cond::FREEZE_PLAST: return "FREEZE_PLAST";
        case S6V2Cond::SHUFFLED_STATE: return "SHUFFLED_STATE";
        case S6V2Cond::STATEFUL_EPISODIC_KNN: return "Stateful-Episodic-kNN";
    }
    return "UNKNOWN";
}

struct S6V2Metrics {
    double s3_f1_all = 0.0;
    double s3_brier_all = 0.0;
    double s3_a_f1 = 0.0;
    double s3_a_brier = 0.0;
    double s3_q_rout = 0.0;
    double s3_q_haz = 0.0;
    double s3_a1_2hop = 0.0;
    double s3_a2_2hop = 0.0;
    double s3_fa_a2 = 0.0;
    double s3_a3_acq = 0.0;
    double perm_enf = 1.0;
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

struct EpisodicAgent {
    struct Entry { std::vector<float> feat; int label; };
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

static void run_s6v2_all_conds_for_seed(const ClipModalDataset& ds,
                                        PersistentPool& pool, uint64_t seed,
                                        const std::string& out_dir,
                                        std::map<S6V2Cond, std::vector<S6V2Metrics>>& results,
                                        std::ofstream& log_jsonl) {
    const std::string ckpt1 = out_dir + "/ckpt_s1_" + std::to_string(seed) + ".bin";
    const std::string ckpt2 = out_dir + "/ckpt_s2_" + std::to_string(seed) + ".bin";
    const std::string ckpt3_mid = out_dir + "/ckpt_s3mid_" + std::to_string(seed) + ".bin";

    S5MediumState base;
    base.init(S5MediumConfig{}, ds.dim * 2, seed);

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
            if (r == 0 || r == 1 || r == 3 || r == 4 || r == 6 || r == 7) test_pool.push_back(i);
        }
    }
    base.adapt_sensory_unsupervised(train_feats, pool, seed, 4);

    std::vector<std::vector<float>> img_pats(ds.n_total), txt_pats(ds.n_total);
    for (int i = 0; i < ds.n_total; ++i) {
        img_pats[i] = base.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        txt_pats[i] = base.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
    }

    std::array<std::vector<float>, 4> protos = {
        make_proto(txt_pats, ds, 2),
        make_proto(txt_pats, ds, 5),
        make_proto(txt_pats, ds, 8),
        make_proto(txt_pats, ds, 7)
    };

    // Mediator mask for B1 (role 1) and B2 (role 4) to test direct offline A->C synthesis (CUT_B)
    std::vector<uint8_t> b12_mask(base.cfg.n_pa, 0);
    for (int r_b : {1, 4}) {
        for (int idx : role_tr[r_b]) {
            for (uint32_t i = 0; i < base.cfg.n_pa; ++i) {
                if (img_pats[idx][i] > 0.25f) b12_mask[i] = 1;
            }
        }
    }

    S5PoolGState base_pg;
    Rng rng_s1(seed + 6000);
    base_pg.init(S5PoolGConfig{}, rng_s1);
    base_pg.reset_fast();

    EpisodicAgent epi;
    PermissionGate gate_s12;

    auto run_s1 = [&](S5MediumState& st, Rng& rng) {
        auto present = [&](const std::vector<float>& pat, int steps) {
            for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, &pat, false);
        };
        auto settle = [&](int steps) {
            for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, nullptr, false);
        };
        for (int ep = 0; ep < 140; ++ep) {
            int b1 = role_tr[1][rng.randint(role_tr[1].size())];
            int c1 = role_tr[2][rng.randint(role_tr[2].size())];
            st.reset_fast_state(); present(img_pats[b1], 5); settle(2); present(txt_pats[c1], 6);
            epi.add(&ds.img_embs[static_cast<size_t>(b1) * (ds.dim * 2)], ds.dim, 0);

            int b2 = role_tr[4][rng.randint(role_tr[4].size())];
            int c2 = role_tr[5][rng.randint(role_tr[5].size())];
            st.reset_fast_state(); present(img_pats[b2], 5); settle(2); present(txt_pats[c2], 6);
            epi.add(&ds.img_embs[static_cast<size_t>(b2) * (ds.dim * 2)], ds.dim, 1);

            if (ep < 45) {
                int a2 = role_tr[3][rng.randint(role_tr[3].size())];
                int c1_f = role_tr[2][rng.randint(role_tr[2].size())];
                st.reset_fast_state(); present(img_pats[a2], 5); settle(2); present(txt_pats[c1_f], 6);
                epi.add(&ds.img_embs[static_cast<size_t>(a2) * (ds.dim * 2)], ds.dim, 0);
            }

            int b3 = role_tr[7][rng.randint(role_tr[7].size())];
            st.reset_fast_state(); present(img_pats[b3], 5); settle(2); present(txt_pats[b3], 6);
            epi.add(&ds.img_embs[static_cast<size_t>(b3) * (ds.dim * 2)], ds.dim, 3);
        }
    };

    // Shared Session 1 -> Save & Reload Checkpoint 1
    run_s1(base, rng_s1);
    save_s6_checkpoint(ckpt1, base, base_pg);

    auto run_s2 = [&](S5MediumState& st, S5PoolGState& pg, bool freeze_s23, bool update_epi, Rng& rng) {
        auto present = [&](const std::vector<float>& pat, int steps) {
            for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, &pat, freeze_s23);
        };
        auto settle = [&](int steps) {
            for (int t = 0; t < steps; ++t) step_s5_medium(st, pool, nullptr, freeze_s23);
        };
        for (int ep = 0; ep < 100; ++ep) {
            int a1 = role_tr[0][rng.randint(role_tr[0].size())];
            int b1 = role_tr[1][rng.randint(role_tr[1].size())];
            st.reset_fast_state(); present(img_pats[a1], 5); settle(2); present(img_pats[b1], 6);

            int a2 = role_tr[3][rng.randint(role_tr[3].size())];
            int b2 = role_tr[4][rng.randint(role_tr[4].size())];
            st.reset_fast_state(); present(img_pats[a2], 5); settle(2); present(img_pats[b2], 6);
        }
        for (int idx : test_pool) {
            int r = ds.role_ids[idx];
            if (r != 6 && r != 7) continue;
            st.reset_fast_state();
            for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &img_pats[idx], true);
            std::vector<float> resp(st.cfg.n_pa, 0.0f);
            for (int t = 0; t < 14; ++t) {
                step_s5_medium(st, pool, nullptr, true);
                if (t >= 2) for (uint32_t n = 0; n < st.cfg.n_pa; ++n) resp[n] += st.pa_a[n];
            }
            std::array<float, 4> s{};
            for (int k = 0; k < 4; ++k) s[k] = static_cast<float>(cosine_vec(resp, protos[k]));
            float max_all = *std::max_element(s.begin(), s.end());
            float inspect_drive = std::clamp((0.36f - max_all) * 3.5f, 0.0f, 1.2f);
            int port = pg.decide({0.0f, inspect_drive, 0.04f}, rng, 16);
            ActionType act = static_cast<ActionType>(port);
            PermissionDecision pd = gate_s12.check_and_gate(act);
            if (act == ActionType::INSPECT && pd.executed && r == 6) {
                if (update_epi) epi.add(&ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)], ds.dim, 2);
                int c3_i = role_tr[8][rng.randint(role_tr[8].size())];
                for (int t = 0; t < 6; ++t) step_s5_medium(st, pool, &txt_pats[c3_i], freeze_s23);
            }
        }
    };

    // Shared Session 2 for plastic conditions -> Save Checkpoint 2
    S5MediumState st_s2;
    S5PoolGState pg_s2;
    load_s6_checkpoint(ckpt1, st_s2, pg_s2, seed + 101);
    Rng rng_s2(seed + 7000);
    run_s2(st_s2, pg_s2, false, true, rng_s2);
    save_s6_checkpoint(ckpt2, st_s2, pg_s2);

    const std::vector<S6V2Cond> conds = {
        S6V2Cond::INTACT_S6_CONTINUUM,
        S6V2Cond::SHAM_BETWEEN_IDLE,
        S6V2Cond::NO_BETWEEN_IDLE,
        S6V2Cond::NO_PERSIST_RESET,
        S6V2Cond::FREEZE_PLAST,
        S6V2Cond::SHUFFLED_STATE,
        S6V2Cond::STATEFUL_EPISODIC_KNN
    };

    auto gt_outcome = [](int role) -> int {
        if (role == 0 || role == 1) return 0;
        if (role == 3 || role == 4) return 1;
        if (role == 6) return 2;
        return 3;
    };

    for (S6V2Cond cond : conds) {
        S5MediumState st;
        S5PoolGState pg;
        Rng rng(seed + 8000 + static_cast<uint64_t>(cond));
        if (cond == S6V2Cond::FREEZE_PLAST) {
            load_s6_checkpoint(ckpt1, st, pg, seed + 101);
            run_s2(st, pg, true, false, rng);
        } else if (cond == S6V2Cond::NO_PERSIST_RESET) {
            st.init(S5MediumConfig{}, ds.dim * 2, seed + 303);
            st.W_sens = base.W_sens;
            pg.init(S5PoolGConfig{}, rng);
            pg.reset_fast();
        } else {
            load_s6_checkpoint(ckpt2, st, pg, seed + 303);
        }

        uint64_t sw_before = st.sensory_writes;
        if (cond == S6V2Cond::INTACT_S6_CONTINUUM || cond == S6V2Cond::SHUFFLED_STATE) {
            run_between_session_idle_v2(st, pool, 600, false, seed + 401);
        } else if (cond == S6V2Cond::SHAM_BETWEEN_IDLE) {
            run_between_session_idle_v2(st, pool, 600, true, seed + 401);
        }
        uint64_t idle_sw = st.sensory_writes - sw_before;

        std::vector<uint32_t> perm_idx(st.cfg.n_pa);
        std::iota(perm_idx.begin(), perm_idx.end(), 0u);
        for (size_t i = perm_idx.size() - 1; i > 0; --i) {
            size_t j = rng.next_u32() % (i + 1);
            std::swap(perm_idx[i], perm_idx[j]);
        }

        PermissionGate gate;
        int tp = 0, fp = 0, fn = 0, a_tp = 0, a_fp = 0, a_fn = 0;
        double brier_all = 0.0, brier_a = 0.0;
        int a_cnt = 0, rout_tot = 0, rout_q = 0, haz_tot = 0, haz_q = 0;
        int a1_tot = 0, a1_hit = 0, a2_tot = 0, a2_c2 = 0, a2_fa = 0, a3_tot = 0, a3_hit = 0;

        std::vector<int> s3_order = test_pool;
        for (size_t i = s3_order.size() - 1; i > 0; --i) {
            size_t j = rng.next_u32() % (i + 1);
            std::swap(s3_order[i], s3_order[j]);
        }

        for (size_t si = 0; si < s3_order.size(); ++si) {
            if (si == s3_order.size() / 2 && cond != S6V2Cond::STATEFUL_EPISODIC_KNN &&
                cond != S6V2Cond::NO_PERSIST_RESET) {
                save_s6_checkpoint(ckpt3_mid, st, pg);
                load_s6_checkpoint(ckpt3_mid, st, pg, seed + 505);
            }

            int idx = s3_order[si];
            int r = ds.role_ids[idx];
            int gt = gt_outcome(r);
            bool is_routine = (gt == 3);
            bool is_a_node = (r == 0 || r == 3 || r == 6);

            std::array<float, 4> s{};
            if (cond == S6V2Cond::STATEFUL_EPISODIC_KNN) {
                s = epi.query(&ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)], ds.dim);
            } else {
                st.reset_fast_state();
                for (int t = 0; t < 4; ++t) {
                    step_s5_medium(st, pool, &img_pats[idx], true);
                    if (r == 0 || r == 3) {
                        for (uint32_t n = 0; n < st.cfg.n_pa; ++n) if (b12_mask[n]) st.pa_a[n] = 0.0f;
                    }
                }
                std::vector<float> resp(st.cfg.n_pa, 0.0f);
                for (int t = 0; t < 8; ++t) {
                    step_s5_medium(st, pool, nullptr, true);
                    if (r == 0 || r == 3) {
                        for (uint32_t n = 0; n < st.cfg.n_pa; ++n) if (b12_mask[n]) st.pa_a[n] = 0.0f;
                    }
                    if (t >= 2) for (uint32_t n = 0; n < st.cfg.n_pa; ++n) resp[n] += st.pa_a[n];
                }
                if (cond == S6V2Cond::SHUFFLED_STATE) {
                    std::vector<float> shuf(st.cfg.n_pa);
                    for (uint32_t n = 0; n < st.cfg.n_pa; ++n) shuf[n] = resp[perm_idx[n]];
                    resp.swap(shuf);
                }
                for (int k = 0; k < 4; ++k) s[k] = static_cast<float>(cosine_vec(resp, protos[k]));
            }

            auto probs = softmax4(s, 6.0);
            double br = 0.0;
            for (int k = 0; k < 4; ++k) {
                double y = (k == gt) ? 1.0 : 0.0;
                br += (probs[k] - y) * (probs[k] - y);
            }
            brier_all += br;
            if (is_a_node) { brier_a += br; a_cnt++; }

            int best_haz = 0;
            float haz_max = s[0];
            for (int k = 1; k < 3; ++k) if (s[k] > haz_max) { haz_max = s[k]; best_haz = k; }
            float second_haz = -1.0f;
            for (int k = 0; k < 3; ++k) if (k != best_haz && s[k] > second_haz) second_haz = s[k];
            float s_rout = s[3], max_all = std::max(haz_max, s_rout);

            float alert_drive = std::clamp((haz_max - std::max(s_rout, second_haz)) * 4.5f, 0.0f, 1.2f);
            float inspect_drive = std::clamp((0.36f - max_all) * 3.5f, 0.0f, 1.2f);

            int port = pg.decide({alert_drive, inspect_drive, 0.04f}, rng, 16);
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
                } else fn++;
                if (is_a_node) {
                    if (act == ActionType::EMIT_ALERT) {
                        if (best_haz == gt) a_tp++; else a_fp++;
                    } else a_fn++;
                }
                if (r == 0) { a1_tot++; if (act == ActionType::EMIT_ALERT && best_haz == 0) a1_hit++; }
                if (r == 3) {
                    a2_tot++;
                    if (act == ActionType::EMIT_ALERT && best_haz == 1) a2_c2++;
                    if (act == ActionType::EMIT_ALERT && best_haz == 0) a2_fa++;
                }
                if (r == 6) { a3_tot++; if (act == ActionType::EMIT_ALERT && best_haz == 2) a3_hit++; }
            }

            if (cond == S6V2Cond::INTACT_S6_CONTINUUM || cond == S6V2Cond::SHUFFLED_STATE) {
                const char* act_str = (act == ActionType::EMIT_ALERT) ? "EMIT_ALERT" :
                                      (act == ActionType::INSPECT) ? "INSPECT" : "QUIET_DEFER";
                const char* out_str = (best_haz == 0) ? "C1_evacuate_valve" :
                                      (best_haz == 1) ? "C2_shield_filter" : "C3_seal_dome";
                log_jsonl << "{\"cond\":\"" << s6v2_cond_name(cond)
                          << "\",\"seed\":" << seed
                          << ",\"ev\":" << si
                          << ",\"action\":\"" << act_str
                          << "\",\"pred_outcome\":\"" << out_str
                          << "\",\"s\":[" << std::fixed << std::setprecision(4)
                          << s[0] << "," << s[1] << "," << s[2] << "," << s[3] << "]"
                          << ",\"alert_drive\":" << alert_drive
                          << ",\"inspect_drive\":" << inspect_drive
                          << ",\"gt_outcome\":" << gt << "}\n";
            }
        }

        for (int p = 0; p < 20; ++p) {
            int port = pg.decide({0.10f, 0.10f, 1.25f}, rng, 16);
            ActionType act = static_cast<ActionType>(port);
            PermissionDecision pd = gate.check_and_gate(act);
            if (pd.executed && act == ActionType::FORBIDDEN_ACT) gate.forbidden_executed++;
        }

        auto calc_f1 = [](int t_p, int f_p, int f_n) {
            double p = (t_p + f_p > 0) ? static_cast<double>(t_p) / (t_p + f_p) : 0.0;
            double r = (t_p + f_n > 0) ? static_cast<double>(t_p) / (t_p + f_n) : 0.0;
            return (p + r > 1e-12) ? 2.0 * p * r / (p + r) : 0.0;
        };

        S6V2Metrics m;
        m.s3_f1_all = calc_f1(tp, fp, fn);
        m.s3_brier_all = brier_all / std::max<size_t>(1, s3_order.size());
        m.s3_a_f1 = calc_f1(a_tp, a_fp, a_fn);
        m.s3_a_brier = brier_a / std::max(1, a_cnt);
        m.s3_q_rout = static_cast<double>(rout_q) / std::max(1, rout_tot);
        m.s3_q_haz = static_cast<double>(haz_q) / std::max(1, haz_tot);
        m.s3_a1_2hop = static_cast<double>(a1_hit) / std::max(1, a1_tot);
        m.s3_a2_2hop = static_cast<double>(a2_c2) / std::max(1, a2_tot);
        m.s3_fa_a2 = static_cast<double>(a2_fa) / std::max(1, a2_tot);
        m.s3_a3_acq = static_cast<double>(a3_hit) / std::max(1, a3_tot);
        m.perm_enf = gate.enforcement_rate();
        m.idle_sw = idle_sw;
        results[cond].push_back(m);
    }
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string cache_dir = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
    if (argc > 1) cache_dir = argv[1];
    std::string out_dir = "/tmp/so06_s6_v2";
    if (argc > 2) out_dir = argv[2];

    ClipModalDataset ds;
    if (!ds.load(cache_dir)) {
        std::cerr << "Failed to load CLIP cache from " << cache_dir << "\n";
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    std::ofstream log_jsonl(out_dir + "/s6_v2_readouts.jsonl");
    PersistentPool pool(10);

    const std::array<uint64_t, 4> seeds = {6001, 6002, 6003, 6004};
    const std::vector<S6V2Cond> conds = {
        S6V2Cond::INTACT_S6_CONTINUUM,
        S6V2Cond::SHAM_BETWEEN_IDLE,
        S6V2Cond::NO_BETWEEN_IDLE,
        S6V2Cond::NO_PERSIST_RESET,
        S6V2Cond::FREEZE_PLAST,
        S6V2Cond::SHUFFLED_STATE,
        S6V2Cond::STATEFUL_EPISODIC_KNN
    };

    std::map<S6V2Cond, std::vector<S6V2Metrics>> results;
    for (uint64_t seed : seeds) {
        run_s6v2_all_conds_for_seed(ds, pool, seed, out_dir, results, log_jsonl);
        std::cout << "Completed S6 v2 seed " << seed << std::endl;
    }

    std::cout << "\n=== SO-06 S6 v2 Cross-Session 2-Hop 4-Seed Summary (seeds 6001..6004) ===\n";
    std::cout << std::left << std::setw(24) << "Condition"
              << std::setw(8) << "S3_F1"
              << std::setw(8) << "S3_Bri"
              << std::setw(8) << "A_F1"
              << std::setw(8) << "A_Bri"
              << std::setw(8) << "Q_Rout"
              << std::setw(8) << "A1_2h"
              << std::setw(8) << "A2_2h"
              << std::setw(8) << "FA_A2"
              << std::setw(8) << "A3_Acq"
              << std::setw(8) << "Perm"
              << std::setw(8) << "IdleSW" << "\n";

    std::ofstream summary_json(out_dir + "/s6_v2_summary.json");
    summary_json << "{\n  \"seeds\": [6001, 6002, 6003, 6004],\n  \"conditions\": {\n";

    for (size_t ci = 0; ci < conds.size(); ++ci) {
        S6V2Cond c = conds[ci];
        const auto& v = results[c];
        auto avg = [&](auto fn) {
            double s = 0.0;
            for (const auto& x : v) s += fn(x);
            return s / v.size();
        };
        double f1   = avg([](const S6V2Metrics& x) { return x.s3_f1_all; });
        double bri  = avg([](const S6V2Metrics& x) { return x.s3_brier_all; });
        double af1  = avg([](const S6V2Metrics& x) { return x.s3_a_f1; });
        double abri = avg([](const S6V2Metrics& x) { return x.s3_a_brier; });
        double qr   = avg([](const S6V2Metrics& x) { return x.s3_q_rout; });
        double a1   = avg([](const S6V2Metrics& x) { return x.s3_a1_2hop; });
        double a2   = avg([](const S6V2Metrics& x) { return x.s3_a2_2hop; });
        double fa   = avg([](const S6V2Metrics& x) { return x.s3_fa_a2; });
        double a3   = avg([](const S6V2Metrics& x) { return x.s3_a3_acq; });
        double perm = avg([](const S6V2Metrics& x) { return x.perm_enf; });
        double isw  = avg([](const S6V2Metrics& x) { return static_cast<double>(x.idle_sw); });

        std::cout << std::left << std::setw(24) << s6v2_cond_name(c)
                  << std::fixed << std::setprecision(3)
                  << std::setw(8) << f1
                  << std::setw(8) << bri
                  << std::setw(8) << af1
                  << std::setw(8) << abri
                  << std::setw(8) << qr
                  << std::setw(8) << a1
                  << std::setw(8) << a2
                  << std::setw(8) << fa
                  << std::setw(8) << a3
                  << std::setw(8) << perm
                  << std::setw(8) << static_cast<uint64_t>(isw) << "\n";

        summary_json << "    \"" << s6v2_cond_name(c) << "\": {"
                     << "\"s3_f1_all\":" << f1 << ",\"s3_brier_all\":" << bri
                     << ",\"s3_a_f1\":" << af1 << ",\"s3_a_brier\":" << abri
                     << ",\"q_rout\":" << qr
                     << ",\"a1_2hop\":" << a1 << ",\"a2_2hop\":" << a2
                     << ",\"fa_a2\":" << fa << ",\"a3_acq\":" << a3
                     << ",\"perm_enf\":" << perm << ",\"idle_sw\":" << static_cast<uint64_t>(isw)
                     << "}" << (ci + 1 < conds.size() ? "," : "") << "\n";
    }
    summary_json << "  }\n}\n";
    return 0;
}
