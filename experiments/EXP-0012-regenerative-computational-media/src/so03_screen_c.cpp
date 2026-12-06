#include "so03_family_c.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

namespace exp0012 {

// Dual-form Ridge Linear Readout (fit ONLY on early sensory exposure, then frozen)
struct RidgeReadout {
    uint32_t dim = 0;
    std::array<std::vector<float>, 4> w;
    std::array<float, 4> b = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> mean_x;

    void fit(const std::vector<std::vector<float>>& X, const std::vector<int>& y, float lambda = 1.0f) {
        int M = static_cast<int>(X.size());
        if (M == 0) return;
        dim = static_cast<uint32_t>(X[0].size());
        mean_x.assign(dim, 0.0f);
        for (int i = 0; i < M; ++i) {
            for (uint32_t d = 0; d < dim; ++d) mean_x[d] += X[i][d];
        }
        for (uint32_t d = 0; d < dim; ++d) mean_x[d] /= static_cast<float>(M);

        // Centered Xc
        std::vector<std::vector<float>> Xc(M, std::vector<float>(dim, 0.0f));
        for (int i = 0; i < M; ++i) {
            for (uint32_t d = 0; d < dim; ++d) Xc[i][d] = X[i][d] - mean_x[d];
        }

        // Gram matrix K = Xc * Xc^T + lambda * I (M x M)
        std::vector<double> K(M * M, 0.0);
        for (int i = 0; i < M; ++i) {
            for (int j = i; j < M; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < dim; ++d) dot += static_cast<double>(Xc[i][d]) * Xc[j][d];
                if (i == j) dot += lambda;
                K[i * M + j] = dot;
                K[j * M + i] = dot;
            }
        }

        // Solve K * A = Y (4 RHS columns) via Gauss-Jordan
        std::vector<double> Y(M * 4, 0.0);
        std::array<double, 4> mean_y = {0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < M; ++i) {
            if (y[i] >= 0 && y[i] < 4) mean_y[y[i]] += 1.0;
        }
        for (int c = 0; c < 4; ++c) mean_y[c] /= M;
        for (int i = 0; i < M; ++i) {
            for (int c = 0; c < 4; ++c) {
                Y[i * 4 + c] = ((y[i] == c) ? 1.0 : 0.0) - mean_y[c];
            }
        }

        for (int col = 0; col < M; ++col) {
            int piv = col;
            double best = std::abs(K[col * M + col]);
            for (int r = col + 1; r < M; ++r) {
                if (std::abs(K[r * M + col]) > best) {
                    best = std::abs(K[r * M + col]);
                    piv = r;
                }
            }
            if (piv != col) {
                for (int j = 0; j < M; ++j) std::swap(K[col * M + j], K[piv * M + j]);
                for (int c = 0; c < 4; ++c) std::swap(Y[col * 4 + c], Y[piv * 4 + c]);
            }
            double diag = K[col * M + col];
            if (std::abs(diag) < 1e-12) diag = 1e-12;
            for (int j = 0; j < M; ++j) K[col * M + j] /= diag;
            for (int c = 0; c < 4; ++c) Y[col * 4 + c] /= diag;
            for (int r = 0; r < M; ++r) {
                if (r == col) continue;
                double f = K[r * M + col];
                for (int j = 0; j < M; ++j) K[r * M + j] -= f * K[col * M + j];
                for (int c = 0; c < 4; ++c) Y[r * 4 + c] -= f * Y[col * 4 + c];
            }
        }

        for (int c = 0; c < 4; ++c) {
            w[c].assign(dim, 0.0f);
            for (int i = 0; i < M; ++i) {
                float a = static_cast<float>(Y[i * 4 + c]);
                for (uint32_t d = 0; d < dim; ++d) w[c][d] += a * Xc[i][d];
            }
            b[c] = static_cast<float>(mean_y[c]);
        }
    }

    std::array<float, 4> predict_scores(const std::vector<float>& x) const {
        std::array<float, 4> s = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < 4; ++c) {
            double dot = b[c];
            for (uint32_t d = 0; d < dim; ++d) {
                dot += static_cast<double>(w[c][d]) * (x[d] - mean_x[d]);
            }
            s[c] = static_cast<float>(dot);
        }
        return s;
    }

    std::array<float, 4> predict_probs(const std::vector<float>& x) const {
        auto s = predict_scores(x);
        float mx = *std::max_element(s.begin(), s.end());
        std::array<float, 4> p;
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            p[c] = std::exp(std::clamp(4.0f * (s[c] - mx), -20.0f, 20.0f));
            sum += p[c];
        }
        for (int c = 0; c < 4; ++c) p[c] /= sum;
        return p;
    }

    int predict_class(const std::vector<float>& x) const {
        auto s = predict_scores(x);
        int best = 0;
        for (int c = 1; c < 4; ++c) if (s[c] > s[best]) best = c;
        return best;
    }
};

static double mean_vec(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += x;
    return s / std::max<size_t>(1, v.size());
}

static std::array<float, 4> mean_ea(const FamilyCState& st) {
    std::array<float, 4> m = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < st.cfg.n_ea; ++i) {
        for (int d = 0; d < 4; ++d) m[d] += st.ea_vec[i * 4 + d];
    }
    for (int d = 0; d < 4; ++d) m[d] /= st.cfg.n_ea;
    return m;
}

static void reset_fast_activity(FamilyCState& st) {
    std::fill(st.sa_a.begin(), st.sa_a.end(), 0.0f);
    std::fill(st.sa_r.begin(), st.sa_r.end(), 0.0f);
    std::fill(st.pa_a.begin(), st.pa_a.end(), 0.0f);
    std::fill(st.pa_v.begin(), st.pa_v.end(), 0.0f);
    std::fill(st.pa_q.begin(), st.pa_q.end(), 0.0f);
    std::fill(st.pa_m.begin(), st.pa_m.end(), 0.0f);
    std::fill(st.pa_efast.begin(), st.pa_efast.end(), 0.0f);
    std::fill(st.pa_eslow.begin(), st.pa_eslow.end(), 0.0f);
    std::fill(st.pa_rec_xstp.begin(), st.pa_rec_xstp.end(), 1.0f);
    std::fill(st.ea_vec.begin(), st.ea_vec.end(), 0.0f);
    std::fill(st.pb_a.begin(), st.pb_a.end(), 0.0f);
    std::fill(st.pb_v.begin(), st.pb_v.end(), 0.0f);
    std::fill(st.pb_q.begin(), st.pb_q.end(), 0.0f);
    std::fill(st.pb_m.begin(), st.pb_m.end(), 0.0f);
    std::fill(st.pb_pcoinc.begin(), st.pb_pcoinc.end(), 0.0f);
    std::fill(st.eb_vec.begin(), st.eb_vec.end(), 0.0f);
}

struct SeedMetrics {
    // Test 1
    double acc_a_intact = 0.0, acc_b_intact = 0.0, mean_b_probe_intact = 0.0;
    double acc_a_part_intact = 0.0, acc_a_part_noplast = 0.0;
    double acc_a_noplast = 0.0, acc_b_noplast = 0.0, mean_b_probe_noplast = 0.0;
    double jaccard_overlap = 0.0;
    double pr_norm_a = 0.0;
    double ea_cos_sim = 0.0;

    // Test 2
    int bursts_intact = 0, latched_intact = 0;
    double entropy_intact = 0.0, turnover_intact = 0.0;
    double mean_b_intact = 0.0;
    int bursts_cut_bga = 0;
    double mean_b_cut_ab = 0.0;
    int bursts_cut_eb = 0;
    double entropy_cut_eb = 0.0;

    // Test 3
    double ea_dose_s = 0.0, ea_dose_f = 0.0;
    double b_resp_s = 0.0, b_resp_f = 0.0, tf_sf = 0.0;

    // Test 4
    double ua_intact = 0.0, ub_intact = 0.0;
    double ua_cut_inter = 0.0, ub_cut_inter = 0.0;
    double ua_passive = 0.0, ub_passive = 0.0;
};

static SeedMetrics run_seed(PersistentPool& pool, const FamilyCConfig& base_cfg, uint64_t seed) {
    SeedMetrics res;

    // =========================================================================
    // TEST 1 & 2 & 3: Emergent Assemblies, Overlap, Silence, Non-Relay
    // =========================================================================
    auto run_t1 = [&](bool plasticity_on, FamilyCState& st, RidgeReadout& r_a, RidgeReadout& r_b) {
        FamilyCConfig cfg = base_cfg;
        if (!plasticity_on) {
            cfg.eta_fast = 0.0f;
            cfg.eta_slow = 0.0f;
            cfg.eta_oja_b = 0.0f;
        }
        st.init(cfg, seed);
        for (int t = 0; t < 150; ++t) st.step(pool, -1, 0.0f);

        // Early sensory exposure (3 cycles x 4 patterns) -> fit frozen linear readouts
        std::vector<std::vector<float>> xa, xb;
        std::vector<int> ya, yb;
        for (int cyc = 0; cyc < 3; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (int t = 0; t < 30; ++t) {
                    st.step(pool, p, 1.0f);
                    if (t == 22 || t == 28) {
                        xa.push_back(st.pa_a); ya.push_back(p);
                        xb.push_back(st.pb_a); yb.push_back(p);
                    }
                }
                for (int t = 0; t < 35; ++t) st.step(pool, -1, 0.0f);
            }
        }
        r_a.fit(xa, ya, 2.0f);
        r_b.fit(xb, yb, 2.0f);

        // Continue training exposure (6 cycles, 55-step gaps so assemblies form independently)
        for (int cyc = 0; cyc < 6; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (int t = 0; t < 30; ++t) st.step(pool, p, 1.0f);
                for (int t = 0; t < 55; ++t) st.step(pool, -1, 0.0f);
            }
        }
        for (int t = 0; t < 80; ++t) st.step(pool, -1, 0.0f, FamilyCIntervention::FREEZE_PLASTICITY);

        // Held-out probe (2 repeats x 4 patterns) with FREEZE_PLASTICITY
        int corr_a = 0, corr_b = 0, tot = 0;
        int corr_a_part = 0, tot_part = 0;
        double sum_b_probe = 0.0;
        std::array<std::vector<float>, 4> mean_act_a;
        std::array<std::array<float, 4>, 4> mean_ea_p = {};
        for (int p = 0; p < 4; ++p) mean_act_a[p].assign(cfg.n_pa, 0.0f);

        for (int rep = 0; rep < 2; ++rep) {
            for (int p = 0; p < 4; ++p) {
                for (int t = 0; t < 30; ++t) {
                    st.step(pool, p, 1.0f, FamilyCIntervention::FREEZE_PLASTICITY);
                    if (t == 20 || t == 28) {
                        if (r_a.predict_class(st.pa_a) == p) corr_a++;
                        if (r_b.predict_class(st.pb_a) == p) corr_b++;
                        sum_b_probe += mean_vec(st.pb_a);
                        tot++;
                    }
                    if (t >= 18 && t < 30) {
                        for (uint32_t i = 0; i < cfg.n_pa; ++i) mean_act_a[p][i] += st.pa_a[i] / 24.0f;
                        auto ea = mean_ea(st);
                        for (int d = 0; d < 4; ++d) mean_ea_p[p][d] += ea[d] / 24.0f;
                    }
                }
                for (int t = 0; t < 35; ++t) {
                    st.step(pool, -1, 0.0f, FamilyCIntervention::FREEZE_PLASTICITY);
                    if (t == 8 || t == 14) {
                        if (r_a.predict_class(st.pa_a) == p) corr_a_part++;
                        tot_part++;
                    }
                }
            }
        }

        double acc_a = static_cast<double>(corr_a) / tot;
        double acc_b = static_cast<double>(corr_b) / tot;
        double acc_ap = static_cast<double>(corr_a_part) / tot_part;
        double mb_probe = sum_b_probe / tot;

        if (plasticity_on) {
            res.acc_a_intact = acc_a;
            res.acc_b_intact = acc_b;
            res.acc_a_part_intact = acc_ap;
            res.mean_b_probe_intact = mb_probe;

            // Participation ratio & pairwise Jaccard overlap
            double pr_sum = 0.0;
            for (int p = 0; p < 4; ++p) {
                double s1 = 0.0, s2 = 0.0;
                for (uint32_t i = 0; i < cfg.n_pa; ++i) {
                    double v = mean_act_a[p][i];
                    s1 += v; s2 += v * v;
                }
                double pr = (s2 > 1e-12) ? (s1 * s1 / s2) : 0.0;
                pr_sum += pr / cfg.n_pa;
            }
            res.pr_norm_a = pr_sum / 4.0;

            double jacc_sum = 0.0, cos_sum = 0.0;
            int pairs = 0;
            for (int p1 = 0; p1 < 4; ++p1) {
                for (int p2 = p1 + 1; p2 < 4; ++p2) {
                    int inter = 0, uni = 0;
                    for (uint32_t i = 0; i < cfg.n_pa; ++i) {
                        bool a1 = mean_act_a[p1][i] > 0.10f;
                        bool a2 = mean_act_a[p2][i] > 0.10f;
                        if (a1 && a2) inter++;
                        if (a1 || a2) uni++;
                    }
                    jacc_sum += (uni > 0) ? (static_cast<double>(inter) / uni) : 0.0;

                    double dot = 0.0, n1 = 0.0, n2 = 0.0;
                    for (int d = 0; d < 4; ++d) {
                        dot += mean_ea_p[p1][d] * mean_ea_p[p2][d];
                        n1 += mean_ea_p[p1][d] * mean_ea_p[p1][d];
                        n2 += mean_ea_p[p2][d] * mean_ea_p[p2][d];
                    }
                    cos_sum += (n1 > 1e-12 && n2 > 1e-12) ? (dot / std::sqrt(n1 * n2)) : 0.0;
                    pairs++;
                }
            }
            res.jaccard_overlap = jacc_sum / pairs;
            res.ea_cos_sim = cos_sum / pairs;
        } else {
            res.acc_a_noplast = acc_a;
            res.acc_b_noplast = acc_b;
            res.acc_a_part_noplast = acc_ap;
            res.mean_b_probe_noplast = mb_probe;
        }
    };

    FamilyCState st_trained, st_noplast;
    RidgeReadout ra_tr, rb_tr, ra_np, rb_np;
    run_t1(false, st_noplast, ra_np, rb_np);
    run_t1(true, st_trained, ra_tr, rb_tr);

    // =========================================================================
    // TEST 2: Zero-Sensory Endogenous Regeneration (T_sil = 3000)
    // =========================================================================
    auto run_silence = [&](FamilyCIntervention iv, int& bursts, int& latched,
                           double& entropy, double& turnover, double& mean_b) {
        FamilyCState st = st_trained;
        reset_fast_activity(st);
        const int T_sil = 3000;
        bool in_burst = false;
        int cur_dur = 0;
        std::array<double, 4> pat_votes = {0.0, 0.0, 0.0, 0.0};
        std::vector<int> seq_winners;
        latched = 0;
        double sum_b = 0.0;

        for (int t = 0; t < T_sil; ++t) {
            st.step(pool, -1, 0.0f, iv);
            double ma = mean_vec(st.pa_a);
            double mb = mean_vec(st.pb_a);
            sum_b += mb;

            if (!in_burst) {
                if (ma > 0.025) {
                    in_burst = true;
                    cur_dur = 1;
                    pat_votes = {0.0, 0.0, 0.0, 0.0};
                    auto sc = ra_tr.predict_probs(st.pa_a);
                    for (int c = 0; c < 4; ++c) pat_votes[c] += sc[c];
                }
            } else {
                cur_dur++;
                auto sc = ra_tr.predict_probs(st.pa_a);
                for (int c = 0; c < 4; ++c) pat_votes[c] += sc[c];
                if (ma < 0.012) {
                    if (cur_dur >= 6) {
                        int win = 0;
                        for (int c = 1; c < 4; ++c) if (pat_votes[c] > pat_votes[win]) win = c;
                        seq_winners.push_back(win);
                        if (cur_dur >= 120) latched++;
                    }
                    in_burst = false;
                }
            }
        }
        if (in_burst && cur_dur >= 120) latched++;
        bursts = static_cast<int>(seq_winners.size());
        mean_b = sum_b / T_sil;

        std::array<int, 4> cnt = {0, 0, 0, 0};
        for (int w : seq_winners) cnt[w]++;
        entropy = 0.0;
        if (bursts > 0) {
            for (int c = 0; c < 4; ++c) {
                if (cnt[c] > 0) {
                    double p = static_cast<double>(cnt[c]) / bursts;
                    entropy -= p * std::log2(p);
                }
            }
        }
        int switches = 0;
        for (size_t k = 1; k < seq_winners.size(); ++k) {
            if (seq_winners[k] != seq_winners[k - 1]) switches++;
        }
        turnover = (seq_winners.size() > 1) ? static_cast<double>(switches) / (seq_winners.size() - 1) : 0.0;
    };

    run_silence(FamilyCIntervention::NONE, res.bursts_intact, res.latched_intact,
                res.entropy_intact, res.turnover_intact, res.mean_b_intact);
    {
        int l, b_dummy; double e, tr, mb;
        run_silence(FamilyCIntervention::CUT_BG_A, res.bursts_cut_bga, l, e, tr, mb);
        run_silence(FamilyCIntervention::CUT_A_TO_B, b_dummy, l, e, tr, res.mean_b_cut_ab);
        run_silence(FamilyCIntervention::CUT_EB_TO_A, res.bursts_cut_eb, l, res.entropy_cut_eb, tr, mb);
    }

    // =========================================================================
    // TEST 3: Non-Relay Pool_B Transform tf(S/F)
    // =========================================================================
    {
        // Sustained: 1 x 40 steps of P0
        FamilyCState st_s = st_trained;
        reset_fast_activity(st_s);
        double dose_s = 0.0, resp_s = 0.0;
        for (int t = 0; t < 100; ++t) {
            int p = (t < 40) ? 0 : -1;
            st_s.step(pool, p, 1.0f, FamilyCIntervention::FREEZE_PLASTICITY);
            auto ea = mean_ea(st_s);
            dose_s += std::sqrt(ea[0]*ea[0] + ea[1]*ea[1] + ea[2]*ea[2] + ea[3]*ea[3]);
            resp_s += mean_vec(st_s.pb_a);
        }

        // Fragmented: 4 x 10 steps of P0 separated by 22-step gaps (matched sensory dose)
        FamilyCState st_f = st_trained;
        reset_fast_activity(st_f);
        double dose_f = 0.0, resp_f = 0.0;
        for (int t = 0; t < 140; ++t) {
            int p = ((t % 32) < 10 && t < 128) ? 0 : -1;
            st_f.step(pool, p, 1.0f, FamilyCIntervention::FREEZE_PLASTICITY);
            auto ea = mean_ea(st_f);
            dose_f += std::sqrt(ea[0]*ea[0] + ea[1]*ea[1] + ea[2]*ea[2] + ea[3]*ea[3]);
            resp_f += mean_vec(st_f.pb_a);
        }
        res.ea_dose_s = dose_s;
        res.ea_dose_f = dose_f;
        res.b_resp_s = resp_s;
        res.b_resp_f = resp_f;
        res.tf_sf = resp_s / std::max(1e-4, resp_f);
    }

    // =========================================================================
    // TEST 4: Experience-Conditioned Trajectories & G4 Transitive Utility
    // =========================================================================
    {
        FamilyCState st;
        st.init(base_cfg, seed + 100);
        for (int t = 0; t < 150; ++t) st.step(pool, -1, 0.0f);

        // Early exposure to P0..P3 -> fit frozen R_A, R_B
        std::vector<std::vector<float>> xa, xb;
        std::vector<int> ya, yb;
        for (int cyc = 0; cyc < 3; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (int t = 0; t < 28; ++t) {
                    st.step(pool, p, 1.0f);
                    if (t == 20 || t == 26) {
                        xa.push_back(st.pa_a); ya.push_back(p);
                        xb.push_back(st.pb_a); yb.push_back(p);
                    }
                }
                for (int t = 0; t < 35; ++t) st.step(pool, -1, 0.0f);
            }
        }
        RidgeReadout ra4, rb4;
        ra4.fit(xa, ya, 2.0f);
        rb4.fit(xb, yb, 2.0f);

        // Associative training: X->Y (0->1), Y->Z (1->2), W (3)
        auto present_pair = [&](int p1, int p2) {
            for (int t = 0; t < 25; ++t) st.step(pool, p1, 1.0f);
            for (int t = 0; t < 18; ++t) st.step(pool, -1, 0.0f);
            for (int t = 0; t < 25; ++t) st.step(pool, p2, 1.0f);
            for (int t = 0; t < 110; ++t) st.step(pool, -1, 0.0f);
        };
        for (int rep = 0; rep < 6; ++rep) {
            present_pair(0, 1);
            present_pair(1, 2);
            for (int t = 0; t < 25; ++t) st.step(pool, 3, 1.0f);
            for (int t = 0; t < 110; ++t) st.step(pool, -1, 0.0f);
        }

        auto run_g4_arm = [&](FamilyCIntervention sil_iv, bool passive, double& ua, double& ub) {
            FamilyCState s_arm = st;
            for (int t = 0; t < 2500; ++t) {
                if (passive) {
                    s_arm.step(pool, -1, 0.0f, FamilyCIntervention::CUT_BG_A);
                } else {
                    s_arm.step(pool, -1, 0.0f, sil_iv);
                }
            }
            reset_fast_activity(s_arm);
            for (int t = 0; t < 60; ++t) s_arm.step(pool, -1, 0.0f, FamilyCIntervention::FREEZE_PLASTICITY);

            // X (P0) probe
            double sum_ua = 0.0, sum_ub = 0.0;
            int cnt_a = 0, cnt_b = 0;
            for (int t = 0; t < 160; ++t) {
                int p = (t < 25) ? 0 : -1;
                s_arm.step(pool, p, 1.0f, FamilyCIntervention::FREEZE_PLASTICITY);
                if (t >= 35 && t < 140) {
                    auto pa = ra4.predict_probs(s_arm.pa_a);
                    sum_ua += (pa[2] - pa[3]);
                    cnt_a++;
                }
                if (t >= 45 && t < 160) {
                    auto pb = rb4.predict_probs(s_arm.pb_a);
                    sum_ub += (pb[2] - pb[3]);
                    cnt_b++;
                }
            }
            ua = sum_ua / std::max(1, cnt_a);
            ub = sum_ub / std::max(1, cnt_b);
        };

        run_g4_arm(FamilyCIntervention::NONE, false, res.ua_intact, res.ub_intact);
        run_g4_arm(FamilyCIntervention::CUT_INTER_A, false, res.ua_cut_inter, res.ub_cut_inter);
        run_g4_arm(FamilyCIntervention::NONE, true, res.ua_passive, res.ub_passive);
    }

    return res;
}

} // namespace exp0012

int main() {
    using namespace exp0012;
    PersistentPool pool(0, true);
    FamilyCConfig cfg;

    const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};
    double t0 = now_sec();
    std::vector<SeedMetrics> all;
    for (uint64_t s : seeds) {
        all.push_back(run_seed(pool, cfg, s));
    }
    double dt = now_sec() - t0;

    printf("=== EXP-0012 SO-03 Family C Screen (N=16384, threads=%u, elapsed=%.2fs) ===\n",
           pool.num_threads(), dt);
    for (size_t i = 0; i < seeds.size(); ++i) {
        const auto& m = all[i];
        printf("\n--- Seed %llu ---\n", static_cast<unsigned long long>(seeds[i]));
        printf("Test 1 (Assemblies): Intact AccA=%.3f PostA=%.3f AccB=%.3f mB=%.4f | NoPlast AccA=%.3f PostA=%.3f AccB=%.3f mB=%.4f | Jaccard=%.3f PR/N=%.3f EA_cos=%.3f\n",
               m.acc_a_intact, m.acc_a_part_intact, m.acc_b_intact, m.mean_b_probe_intact,
               m.acc_a_noplast, m.acc_a_part_noplast, m.acc_b_noplast, m.mean_b_probe_noplast,
               m.jaccard_overlap, m.pr_norm_a, m.ea_cos_sim);
        printf("Test 2 (Silence T=3000): Intact bursts=%d latched=%d H=%.3f turn=%.3f meanB=%.4f | CUT_BG_A=%d | CUT_AB meanB=%.5f | CUT_EB bursts=%d H=%.3f\n",
               m.bursts_intact, m.latched_intact, m.entropy_intact, m.turnover_intact, m.mean_b_intact,
               m.bursts_cut_bga, m.mean_b_cut_ab, m.bursts_cut_eb, m.entropy_cut_eb);
        printf("Test 3 (Non-Relay Pool_B): DoseS=%.2f DoseF=%.2f | RespS=%.3f RespF=%.3f | tf(S/F)=%.2fx\n",
               m.ea_dose_s, m.ea_dose_f, m.b_resp_s, m.b_resp_f, m.tf_sf);
        printf("Test 4 (G4 Transitive): Intact UA=%+.4f UB=%+.4f | CutInter UA=%+.4f UB=%+.4f | Passive UA=%+.4f UB=%+.4f\n",
               m.ua_intact, m.ub_intact, m.ua_cut_inter, m.ub_cut_inter, m.ua_passive, m.ub_passive);
    }
    return 0;
}
