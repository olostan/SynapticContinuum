#include "so03_family_c2.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace exp0012 {

struct RidgeReadout {
    uint32_t dim = 0;
    std::array<std::vector<float>, 4> w;
    std::array<float, 4> b = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> mean_x;

    void fit(const std::vector<std::vector<float>>& X, const std::vector<int>& y, float lambda = 2.0f) {
        int M = static_cast<int>(X.size());
        if (M == 0) return;
        dim = static_cast<uint32_t>(X[0].size());
        mean_x.assign(dim, 0.0f);
        for (int i = 0; i < M; ++i)
            for (uint32_t d = 0; d < dim; ++d) mean_x[d] += X[i][d];
        for (uint32_t d = 0; d < dim; ++d) mean_x[d] /= static_cast<float>(M);

        std::vector<std::vector<float>> Xc(M, std::vector<float>(dim, 0.0f));
        for (int i = 0; i < M; ++i)
            for (uint32_t d = 0; d < dim; ++d) Xc[i][d] = X[i][d] - mean_x[d];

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

        std::vector<double> Y(M * 4, 0.0);
        std::array<double, 4> mean_y = {0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < M; ++i) if (y[i] >= 0 && y[i] < 4) mean_y[y[i]] += 1.0;
        for (int c = 0; c < 4; ++c) mean_y[c] /= M;
        for (int i = 0; i < M; ++i)
            for (int c = 0; c < 4; ++c)
                Y[i * 4 + c] = ((y[i] == c) ? 1.0 : 0.0) - mean_y[c];

        for (int col = 0; col < M; ++col) {
            int piv = col;
            double best = std::abs(K[col * M + col]);
            for (int r = col + 1; r < M; ++r) {
                if (std::abs(K[r * M + col]) > best) { best = std::abs(K[r * M + col]); piv = r; }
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
            for (uint32_t d = 0; d < dim; ++d) dot += static_cast<double>(w[c][d]) * (x[d] - mean_x[d]);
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

static void reset_fast_activity(FamilyC2State& st) {
    std::fill(st.sa_a.begin(), st.sa_a.end(), 0.0f);
    std::fill(st.sa_r.begin(), st.sa_r.end(), 0.0f);
    std::fill(st.pa_a.begin(), st.pa_a.end(), 0.0f);
    std::fill(st.pa_v.begin(), st.pa_v.end(), 0.0f);
    std::fill(st.pa_q.begin(), st.pa_q.end(), 0.0f);
    std::fill(st.pa_m.begin(), st.pa_m.end(), 0.0f);
    std::fill(st.pa_efast.begin(), st.pa_efast.end(), 0.0f);
    std::fill(st.pa_eslow.begin(), st.pa_eslow.end(), 0.0f);
    std::fill(st.pa_nu.begin(), st.pa_nu.end(), 0.0f);
    std::fill(st.pa_hb.begin(), st.pa_hb.end(), 0.0f);
    std::fill(st.pa_rec_xstp.begin(), st.pa_rec_xstp.end(), 1.0f);
    std::fill(st.ea_vec.begin(), st.ea_vec.end(), 0.0f);
    std::fill(st.pb_a.begin(), st.pb_a.end(), 0.0f);
    std::fill(st.pb_v.begin(), st.pb_v.end(), 0.0f);
    std::fill(st.pb_q.begin(), st.pb_q.end(), 0.0f);
    std::fill(st.pb_m.begin(), st.pb_m.end(), 0.0f);
    std::fill(st.pb_pcoinc.begin(), st.pb_pcoinc.end(), 0.0f);
    std::fill(st.eb_vec.begin(), st.eb_vec.end(), 0.0f);
}

struct C2SeedMetrics {
    // T1: Regen & Turnover
    int bursts = 0, latched = 0;
    double H = 0.0, turn = 0.0, meanB = 0.0;
    int bursts_cut_bga = 0;
    double meanB_cut_ab = 0.0;
    int bursts_cut_eb = 0;
    double H_cut_eb = 0.0;

    // T2: Directional Trajectory Bias (H_fwd vs H_rev)
    double d_fwd = 0.0, d_rev = 0.0;

    // T3: G4 Transitive Utility (Pool_A & Pool_B)
    double ua_int = 0.0, ub_int = 0.0;
    double ua_cut_inter = 0.0, ub_cut_inter = 0.0;
    double ua_pas = 0.0, ub_pas = 0.0;
    double ub_cut_ab = 0.0;

    // T4: Arbitrary-phase interruption, Overlap, Oja Pool_B, tf(S/F)
    double int_acc = 0.0;
    double jaccard = 0.0;
    double mb_intact = 0.0, mb_noplast = 0.0;
    double tf_sf = 0.0;
};

static void fit_early_readouts(PersistentPool& pool, FamilyC2State& st, RidgeReadout& ra, RidgeReadout& rb) {
    std::vector<std::vector<float>> xa, xb;
    std::vector<int> ya, yb;
    for (int cyc = 0; cyc < 2; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                st.step(pool, p, 1.0f);
                if (t == 20 || t == 26) {
                    xa.push_back(st.pa_a); ya.push_back(p);
                    xb.push_back(st.pb_a); yb.push_back(p);
                }
            }
            for (int t = 0; t < 40; ++t) st.step(pool, -1, 0.0f);
        }
    }
    ra.fit(xa, ya, 2.0f);
    rb.fit(xb, yb, 2.0f);
}

static void measure_silence(PersistentPool& pool, const FamilyC2State& st_init, const RidgeReadout& ra,
                            int T_sil, FamilyC2Intervention iv,
                            int& bursts, int& latched, double& H, double& turn,
                            double& d_dir, double& meanB) {
    FamilyC2State st = st_init;
    reset_fast_activity(st);
    bool in_burst = false;
    int cur_dur = 0;
    std::array<double, 4> pat_votes = {0.0, 0.0, 0.0, 0.0};
    std::vector<int> seq_winners;
    latched = 0;
    double sum_b = 0.0;

    for (int t = 0; t < T_sil; ++t) {
        st.step(pool, -1, 0.0f, iv);
        double ma = mean_vec(st.pa_a);
        sum_b += mean_vec(st.pb_a);

        if (!in_burst) {
            if (ma > 0.025) {
                in_burst = true;
                cur_dur = 1;
                pat_votes = {0.0, 0.0, 0.0, 0.0};
                auto sc = ra.predict_probs(st.pa_a);
                for (int c = 0; c < 4; ++c) pat_votes[c] += sc[c];
            }
        } else {
            cur_dur++;
            auto sc = ra.predict_probs(st.pa_a);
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
    meanB = sum_b / T_sil;

    std::array<int, 4> cnt = {0, 0, 0, 0};
    for (int w : seq_winners) cnt[w]++;
    H = 0.0;
    if (bursts > 0) {
        for (int c = 0; c < 4; ++c) {
            if (cnt[c] > 0) {
                double p = static_cast<double>(cnt[c]) / bursts;
                H -= p * std::log2(p);
            }
        }
    }
    int switches = 0, fwd = 0, rev = 0;
    for (size_t k = 1; k < seq_winners.size(); ++k) {
        int a = seq_winners[k - 1], b = seq_winners[k];
        if (a != b) switches++;
        if ((a + 1) % 4 == b) fwd++;
        else if ((b + 1) % 4 == a) rev++;
    }
    turn = (seq_winners.size() > 1) ? static_cast<double>(switches) / (seq_winners.size() - 1) : 0.0;
    d_dir = (fwd + rev > 0) ? static_cast<double>(fwd - rev) / (fwd + rev) : 0.0;
}

static C2SeedMetrics run_c2_seed(PersistentPool& pool, const FamilyC2Config& cfg, uint64_t seed) {
    C2SeedMetrics res;

    // -------------------------------------------------------------------------
    // A. No-Plast Control for Oja Pool_B & T1 Assembly Formation + Regen
    // -------------------------------------------------------------------------
    {
        FamilyC2Config np_cfg = cfg;
        np_cfg.eta_fast = 0.0f; np_cfg.eta_slow = 0.0f; np_cfg.eta_oja_b = 0.0f;
        FamilyC2State st_np;
        st_np.init(np_cfg, seed);
        for (int t = 0; t < 100; ++t) st_np.step(pool, -1, 0.0f);
        RidgeReadout ra_np, rb_np;
        fit_early_readouts(pool, st_np, ra_np, rb_np);
        for (int cyc = 0; cyc < 5; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (int t = 0; t < 28; ++t) st_np.step(pool, p, 1.0f);
                for (int t = 0; t < 50; ++t) st_np.step(pool, -1, 0.0f);
            }
        }
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                st_np.step(pool, p, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
                if (t == 20 || t == 26) { sb += mean_vec(st_np.pb_a); cb++; }
            }
            for (int t = 0; t < 35; ++t) st_np.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
        }
        res.mb_noplast = sb / cb;
    }

    FamilyC2State st_tr;
    st_tr.init(cfg, seed);
    for (int t = 0; t < 100; ++t) st_tr.step(pool, -1, 0.0f);
    RidgeReadout ra_tr, rb_tr;
    fit_early_readouts(pool, st_tr, ra_tr, rb_tr);

    for (int cyc = 0; cyc < 5; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) st_tr.step(pool, p, 1.0f);
            for (int t = 0; t < 50; ++t) st_tr.step(pool, -1, 0.0f);
        }
    }
    for (int t = 0; t < 60; ++t) st_tr.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);

    // Measure Jaccard overlap & Oja Pool_B response
    {
        std::array<std::vector<float>, 4> ma;
        for (int p = 0; p < 4; ++p) ma[p].assign(cfg.n_pa, 0.0f);
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                st_tr.step(pool, p, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
                if (t == 20 || t == 26) { sb += mean_vec(st_tr.pb_a); cb++; }
                if (t >= 18 && t < 28) {
                    for (uint32_t i = 0; i < cfg.n_pa; ++i) ma[p][i] += st_tr.pa_a[i] / 10.0f;
                }
            }
            for (int t = 0; t < 35; ++t) st_tr.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
        }
        res.mb_intact = sb / cb;
        double jsum = 0.0; int prs = 0;
        for (int p1 = 0; p1 < 4; ++p1) {
            for (int p2 = p1 + 1; p2 < 4; ++p2) {
                int inter = 0, uni = 0;
                for (uint32_t i = 0; i < cfg.n_pa; ++i) {
                    bool a1 = ma[p1][i] > 0.10f, a2 = ma[p2][i] > 0.10f;
                    if (a1 && a2) inter++;
                    if (a1 || a2) uni++;
                }
                jsum += (uni > 0) ? static_cast<double>(inter) / uni : 0.0;
                prs++;
            }
        }
        res.jaccard = jsum / prs;
    }

    // T1: Silence Regen (T_sil = 2500)
    {
        double dd;
        measure_silence(pool, st_tr, ra_tr, 2500, FamilyC2Intervention::NONE,
                        res.bursts, res.latched, res.H, res.turn, dd, res.meanB);
        int l_d, b_d; double h_d, t_d, mb_d;
        measure_silence(pool, st_tr, ra_tr, 2500, FamilyC2Intervention::CUT_BG_A,
                        res.bursts_cut_bga, l_d, h_d, t_d, dd, mb_d);
        measure_silence(pool, st_tr, ra_tr, 2500, FamilyC2Intervention::CUT_A_TO_B,
                        b_d, l_d, h_d, t_d, dd, res.meanB_cut_ab);
        measure_silence(pool, st_tr, ra_tr, 2500, FamilyC2Intervention::CUT_EB_TO_A,
                        res.bursts_cut_eb, l_d, res.H_cut_eb, t_d, dd, mb_d);
    }

    // T4a: Non-Relay Pool_B tf(S/F)
    {
        FamilyC2State ss = st_tr; reset_fast_activity(ss);
        double rs = 0.0;
        for (int t = 0; t < 100; ++t) {
            ss.step(pool, (t < 40) ? 0 : -1, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
            rs += mean_vec(ss.pb_a);
        }
        FamilyC2State sf = st_tr; reset_fast_activity(sf);
        double rf = 0.0;
        for (int t = 0; t < 140; ++t) {
            sf.step(pool, ((t % 32) < 10 && t < 128) ? 0 : -1, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
            rf += mean_vec(sf.pb_a);
        }
        res.tf_sf = rs / std::max(1e-4, rf);
    }

    // T4b: Arbitrary-Phase Novelty Interruption
    {
        FamilyC2State si = st_tr;
        reset_fast_activity(si);
        int corr = 0, tot = 0;
        bool triggered = false;
        int p_new = 2;
        for (int t = 0; t < 1200 && !triggered; ++t) {
            si.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
            if (t > 40 && mean_vec(si.pa_a) > 0.035) {
                int cur_p = ra_tr.predict_class(si.pa_a);
                p_new = (cur_p + 2) % 4;
                for (int k = 0; k < 24; ++k) {
                    si.step(pool, p_new, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
                    if (k >= 10) {
                        if (ra_tr.predict_class(si.pa_a) == p_new) corr++;
                        tot++;
                    }
                }
                triggered = true;
            }
        }
        res.int_acc = (tot > 0) ? static_cast<double>(corr) / tot : 0.0;
    }

    // -------------------------------------------------------------------------
    // B. T2: Experience-Conditioned Trajectories (H_fwd vs H_rev)
    // -------------------------------------------------------------------------
    auto run_dir_traj = [&](bool forward) -> double {
        FamilyC2State s_dir;
        s_dir.init(cfg, seed + (forward ? 200 : 300));
        for (int t = 0; t < 100; ++t) s_dir.step(pool, -1, 0.0f);
        RidgeReadout ra_d, rb_d;
        fit_early_readouts(pool, s_dir, ra_d, rb_d);
        for (int cyc = 0; cyc < 5; ++cyc) {
            for (int idx = 0; idx < 4; ++idx) {
                int p = forward ? idx : (3 - idx);
                for (int t = 0; t < 24; ++t) s_dir.step(pool, p, 1.0f);
                for (int t = 0; t < 14; ++t) s_dir.step(pool, -1, 0.0f);
            }
            for (int t = 0; t < 60; ++t) s_dir.step(pool, -1, 0.0f);
        }
        int b, l; double h, tr, dd, mb;
        measure_silence(pool, s_dir, ra_d, 2000, FamilyC2Intervention::NONE, b, l, h, tr, dd, mb);
        return dd;
    };
    res.d_fwd = run_dir_traj(true);
    res.d_rev = run_dir_traj(false);

    // -------------------------------------------------------------------------
    // C. T3: G4 Offline Transitive Utility in BOTH Pool_A and Pool_B
    // -------------------------------------------------------------------------
    {
        FamilyC2State s4;
        s4.init(cfg, seed + 400);
        for (int t = 0; t < 100; ++t) s4.step(pool, -1, 0.0f);
        RidgeReadout ra4, rb4;
        fit_early_readouts(pool, s4, ra4, rb4);

        auto present_pair = [&](int p1, int p2) {
            for (int t = 0; t < 24; ++t) s4.step(pool, p1, 1.0f);
            for (int t = 0; t < 12; ++t) s4.step(pool, -1, 0.0f);
            for (int t = 0; t < 24; ++t) s4.step(pool, p2, 1.0f);
            for (int t = 0; t < 90; ++t) s4.step(pool, -1, 0.0f);
        };
        for (int rep = 0; rep < 6; ++rep) {
            present_pair(0, 1); // X -> Y
            present_pair(1, 2); // Y -> Z
            for (int t = 0; t < 24; ++t) s4.step(pool, 3, 1.0f); // W
            for (int t = 0; t < 90; ++t) s4.step(pool, -1, 0.0f);
        }

        auto run_g4_arm = [&](FamilyC2Intervention sil_iv, FamilyC2Intervention probe_iv, double& ua, double& ub) {
            FamilyC2State sa = s4;
            for (int t = 0; t < 2000; ++t) sa.step(pool, -1, 0.0f, sil_iv);
            for (int t = 0; t < 60; ++t) sa.step(pool, -1, 0.0f, probe_iv);

            double sum_ua = 0.0, sum_ub = 0.0;
            int cnt_a = 0, cnt_b = 0;
            for (int t = 0; t < 160; ++t) {
                int p = (t < 24) ? 0 : -1;
                sa.step(pool, p, 1.0f, probe_iv);
                if (t >= 30 && t < 140) {
                    auto pa = ra4.predict_probs(sa.pa_a);
                    sum_ua += (pa[2] - pa[3]);
                    cnt_a++;
                }
                if (t >= 45 && t < 160) {
                    auto pb = rb4.predict_probs(sa.pb_a);
                    sum_ub += (pb[2] - pb[3]);
                    cnt_b++;
                }
            }
            ua = sum_ua / std::max(1, cnt_a);
            ub = sum_ub / std::max(1, cnt_b);
        };

        run_g4_arm(FamilyC2Intervention::NONE, FamilyC2Intervention::FREEZE_PLASTICITY, res.ua_int, res.ub_int);
        run_g4_arm(FamilyC2Intervention::CUT_INTER_A, FamilyC2Intervention::FREEZE_PLASTICITY, res.ua_cut_inter, res.ub_cut_inter);
        run_g4_arm(FamilyC2Intervention::CUT_BG_A, FamilyC2Intervention::FREEZE_PLASTICITY, res.ua_pas, res.ub_pas);
        {
            double ua_d;
            run_g4_arm(FamilyC2Intervention::NONE, FamilyC2Intervention::CUT_A_TO_B, ua_d, res.ub_cut_ab);
        }
    }

    return res;
}

} // namespace exp0012

int main() {
    using namespace exp0012;
    PersistentPool pool(0, true);
    const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};

    struct NamedCfg {
        std::string name;
        FamilyC2Config cfg;
    };
    std::vector<NamedCfg> variants;

    {
        FamilyC2Config c4;
        c4.w_budget_a = 1.05f;
        c4.rec_drive_gain = 1.85f;
        c4.u_stp = 0.45f;
        c4.tau_rec_stp = 180.0f;
        c4.endo_charge_rate = 0.032f;
        c4.endo_bg_gain = 0.60f;
        c4.a_h = 0.12f;
        c4.g_h = 0.016f;
        c4.c_h_inh = 0.52f;
        c4.b_pcoinc_em_th = 0.075f;
        c4.b_pcoinc_th = 0.040f;
        variants.push_back({"C2_v4_bore_inh", c4});
    }
    {
        FamilyC2Config c5;
        c5.w_budget_a = 1.25f;
        c5.rec_drive_gain = 2.35f;
        c5.u_stp = 0.40f;
        c5.tau_rec_stp = 160.0f;
        c5.endo_charge_rate = 0.034f;
        c5.endo_bg_gain = 0.62f;
        c5.a_h = 0.14f;
        c5.g_h = 0.018f;
        c5.c_h_inh = 0.62f;
        c5.b_pcoinc_em_th = 0.075f;
        c5.b_pcoinc_th = 0.040f;
        variants.push_back({"C2_v5_bore_chain", c5});
    }

    double t_all = now_sec();
    printf("=== EXP-0012 SO-03 Phase 2C Screen (N=16384, threads=%u, seeds=4001,4002) ===\n", pool.num_threads());
    for (const auto& v : variants) {
        double t0 = now_sec();
        C2SeedMetrics avg;
        for (uint64_t s : seeds) {
            auto m = run_c2_seed(pool, v.cfg, s);
            avg.bursts += m.bursts; avg.latched += m.latched;
            avg.H += m.H; avg.turn += m.turn; avg.meanB += m.meanB;
            avg.bursts_cut_bga += m.bursts_cut_bga; avg.meanB_cut_ab += m.meanB_cut_ab;
            avg.bursts_cut_eb += m.bursts_cut_eb; avg.H_cut_eb += m.H_cut_eb;
            avg.d_fwd += m.d_fwd; avg.d_rev += m.d_rev;
            avg.ua_int += m.ua_int; avg.ub_int += m.ub_int;
            avg.ua_cut_inter += m.ua_cut_inter; avg.ub_cut_inter += m.ub_cut_inter;
            avg.ua_pas += m.ua_pas; avg.ub_pas += m.ub_pas;
            avg.ub_cut_ab += m.ub_cut_ab;
            avg.int_acc += m.int_acc; avg.jaccard += m.jaccard;
            avg.mb_intact += m.mb_intact; avg.mb_noplast += m.mb_noplast;
            avg.tf_sf += m.tf_sf;
        }
        double n = static_cast<double>(seeds.size());
        printf("\n[%s] (%.2fs)\n", v.name.c_str(), now_sec() - t0);
        printf("  T1 Regen: bursts=%.1f latched=%.1f H=%.3f turn=%.3f meanB=%.4f | CUT_BGA=%.1f | CUT_AB_mB=%.5f | CUT_EB=%.1f H=%.3f\n",
               avg.bursts/n, avg.latched/n, avg.H/n, avg.turn/n, avg.meanB/n,
               avg.bursts_cut_bga/n, avg.meanB_cut_ab/n, avg.bursts_cut_eb/n, avg.H_cut_eb/n);
        printf("  T2 Traj : D_fwd=%+.3f D_rev=%+.3f\n", avg.d_fwd/n, avg.d_rev/n);
        printf("  T3 G4   : Intact UA=%+.4f UB=%+.4f | CutInter UA=%+.4f UB=%+.4f | Passive UA=%+.4f UB=%+.4f | CutAB UB=%+.4f\n",
               avg.ua_int/n, avg.ub_int/n, avg.ua_cut_inter/n, avg.ub_cut_inter/n,
               avg.ua_pas/n, avg.ub_pas/n, avg.ub_cut_ab/n);
        printf("  T4 Other: IntAcc=%.3f Jaccard=%.3f Oja_mB=%.4f (NoPlast=%.4f) tf(S/F)=%.2fx\n",
               avg.int_acc/n, avg.jaccard/n, avg.mb_intact/n, avg.mb_noplast/n, avg.tf_sf/n);
    }
    printf("\nTotal wall: %.2fs\n", now_sec() - t_all);
    return 0;
}
