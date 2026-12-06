#include "so03_family_c2.hpp"
#include "so03_hybrid_oja_b.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

static void reset_c2_fast(FamilyC2State& st) {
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

static void reset_pool_b(HybridOjaBState& st) {
    std::fill(st.ea_vec.begin(), st.ea_vec.end(), 0.0f);
    std::fill(st.pb_a.begin(), st.pb_a.end(), 0.0f);
    std::fill(st.pb_v.begin(), st.pb_v.end(), 0.0f);
    std::fill(st.pb_q.begin(), st.pb_q.end(), 0.0f);
    std::fill(st.pb_m.begin(), st.pb_m.end(), 0.0f);
    std::fill(st.pb_pcoinc.begin(), st.pb_pcoinc.end(), 0.0f);
}

static bool cue_hybrid(const So02Graph& g, HybridOjaBState& st, const FamilyA4Config& acfg,
                       PersistentPool& pool, int branch, uint32_t steps, uint64_t seed_base,
                       Watchdog& wd,
                       So02Intervention iv = So02Intervention::NONE, bool freeze_b = false) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.a4.p2.s, branch, t, 1.0f);
        if (!st.step(g, acfg, pool, iv, seed_base + t, freeze_b)) return false;
        if ((t & 63u) == 0 && !wd.check()) return false;
    }
    return true;
}

struct C2SeedOut {
    double jaccard = 0.0, oja_mb = 0.0, noplast_mb = 0.0, tf_sf = 0.0, int_acc = 0.0;
    int bursts = 0, bursts_cut_bga = 0;
    double cut_ab_mb = 0.0;
};

static C2SeedOut eval_c2_v4(PersistentPool& pool, uint64_t seed, Watchdog& wd, bool& ok) {
    C2SeedOut res;
    if (!wd.check()) { ok = false; return res; }
    FamilyC2Config cfg;
    cfg.w_budget_a = 1.05f;
    cfg.rec_drive_gain = 1.85f;
    cfg.u_stp = 0.45f;
    cfg.tau_rec_stp = 180.0f;
    cfg.endo_charge_rate = 0.032f;
    cfg.endo_bg_gain = 0.60f;
    cfg.a_h = 0.12f;
    cfg.g_h = 0.016f;
    cfg.c_h_inh = 0.52f;
    cfg.b_pcoinc_em_th = 0.075f;
    cfg.b_pcoinc_th = 0.040f;

    // NoPlast control
    {
        FamilyC2Config np = cfg;
        np.eta_fast = 0.0f; np.eta_slow = 0.0f; np.eta_oja_b = 0.0f;
        FamilyC2State st_np;
        st_np.init(np, seed);
        for (int t = 0; t < 80; ++t) st_np.step(pool, -1, 0.0f);
        for (int cyc = 0; cyc < 5; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (int t = 0; t < 28; ++t) st_np.step(pool, p, 1.0f);
                for (int t = 0; t < 45; ++t) st_np.step(pool, -1, 0.0f);
            }
        }
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                st_np.step(pool, p, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
                if (t == 20 || t == 26) { sb += mean_vec(st_np.pb_a); cb++; }
            }
            for (int t = 0; t < 30; ++t) st_np.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
        }
        res.noplast_mb = sb / cb;
    }

    FamilyC2State st;
    st.init(cfg, seed);
    for (int t = 0; t < 80; ++t) st.step(pool, -1, 0.0f);

    std::vector<std::vector<float>> xa;
    std::vector<int> ya;
    for (int cyc = 0; cyc < 2; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                st.step(pool, p, 1.0f);
                if (t == 20 || t == 26) { xa.push_back(st.pa_a); ya.push_back(p); }
            }
            for (int t = 0; t < 40; ++t) st.step(pool, -1, 0.0f);
        }
    }
    RidgeReadout ra;
    ra.fit(xa, ya, 2.0f);

    for (int cyc = 0; cyc < 4; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) st.step(pool, p, 1.0f);
            for (int t = 0; t < 45; ++t) st.step(pool, -1, 0.0f);
        }
    }
    for (int t = 0; t < 50; ++t) st.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);

    // Jaccard & Oja_mB
    {
        std::array<std::vector<float>, 4> ma;
        for (int p = 0; p < 4; ++p) ma[p].assign(cfg.n_pa, 0.0f);
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                st.step(pool, p, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
                if (t == 20 || t == 26) { sb += mean_vec(st.pb_a); cb++; }
                if (t >= 18 && t < 28) {
                    for (uint32_t i = 0; i < cfg.n_pa; ++i) ma[p][i] += st.pa_a[i] / 10.0f;
                }
            }
            for (int t = 0; t < 30; ++t) st.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
        }
        res.oja_mb = sb / cb;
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

    // tf(S/F)
    {
        FamilyC2State ss = st; reset_c2_fast(ss);
        double rs = 0.0;
        for (int t = 0; t < 100; ++t) {
            ss.step(pool, (t < 40) ? 0 : -1, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
            rs += mean_vec(ss.pb_a);
        }
        FamilyC2State sf = st; reset_c2_fast(sf);
        double rf = 0.0;
        for (int t = 0; t < 140; ++t) {
            sf.step(pool, ((t % 32) < 10 && t < 128) ? 0 : -1, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
            rf += mean_vec(sf.pb_a);
        }
        res.tf_sf = rs / std::max(1e-4, rf);
    }

    // IntAcc
    {
        FamilyC2State si = st; reset_c2_fast(si);
        int corr = 0, tot = 0;
        bool triggered = false;
        for (int t = 0; t < 1200 && !triggered; ++t) {
            si.step(pool, -1, 0.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
            if (t > 40 && mean_vec(si.pa_a) > 0.035) {
                int cur_p = ra.predict_class(si.pa_a);
                int p_new = (cur_p + 2) % 4;
                for (int k = 0; k < 24; ++k) {
                    si.step(pool, p_new, 1.0f, FamilyC2Intervention::FREEZE_PLASTICITY);
                    if (k >= 10) {
                        if (ra.predict_class(si.pa_a) == p_new) corr++;
                        tot++;
                    }
                }
                triggered = true;
            }
        }
        res.int_acc = (tot > 0) ? static_cast<double>(corr) / tot : 0.0;
    }

    // Silence bursts & causal cuts (T_sil = 1200)
    auto count_b = [&](FamilyC2Intervention iv, double& mb_out) -> int {
        FamilyC2State sb_s = st; reset_c2_fast(sb_s);
        bool in_b = false; int dur = 0, cnt = 0;
        double sum_b = 0.0;
        for (int t = 0; t < 1200; ++t) {
            sb_s.step(pool, -1, 0.0f, iv);
            double ma = mean_vec(sb_s.pa_a);
            sum_b += mean_vec(sb_s.pb_a);
            if (!in_b) { if (ma > 0.025) { in_b = true; dur = 1; } }
            else {
                dur++;
                if (ma < 0.012) { if (dur >= 6) cnt++; in_b = false; }
            }
        }
        mb_out = sum_b / 1200.0;
        return cnt;
    };
    double mb_d;
    res.bursts = count_b(FamilyC2Intervention::NONE, mb_d);
    res.bursts_cut_bga = count_b(FamilyC2Intervention::CUT_BG_A, mb_d);
    count_b(FamilyC2Intervention::CUT_A_TO_B, res.cut_ab_mb);
    return res;
}

struct HybridSeedOut {
    double oja_mb = 0.0, noplast_mb = 0.0, acc_b = 0.0, tf_sf = 0.0;
    double ub_int = 0.0, ub_cut_inter = 0.0, ub_pas = 0.0, ub_cut_ab = 0.0;
    double harv_int = 0.0, harv_sham = 0.0, harv_cut_ab = 0.0, harv_cut_inter = 0.0, harv_pas = 0.0;
    double firstz_int = 0.0, falsew_int = 0.0;
};

static HybridSeedOut eval_hybrid(PersistentPool& pool, uint64_t seed, float em_th, float pcoinc_th,
                                 const std::array<std::array<int, 4>, 2>& perms,
                                 bool run_g4_td, Watchdog& wd, bool& ok) {
    HybridSeedOut res;
    if (!wd.check()) { ok = false; return res; }
    FamilyA4Config acfg = family_a4_default();
    acfg.rep_decay = 0.0018f; acfg.rep_rate = 0.014f; acfg.rep_th = 0.28f; acfg.rep_gain = 2.00f;

    OjaPoolBConfig bcfg;
    bcfg.b_pcoinc_em_th = em_th;
    bcfg.b_pcoinc_th = pcoinc_th;

    auto g = build_so02_graph(16384, 1, seed, acfg.p2.base.b_angle_jitter);

    // NoPlast
    {
        OjaPoolBConfig np_b = bcfg; np_b.eta_oja_b = 0.0f;
        HybridOjaBState st_np;
        st_np.init(g, acfg, np_b, seed);
        for (int t = 0; t < 80; ++t) { if (!st_np.step(g, acfg, pool, So02Intervention::NONE, seed + t, true)) { ok = false; return res; } }
        for (int cyc = 0; cyc < 3; ++cyc) {
            for (int p = 0; p < 4; ++p) if (!cue_hybrid(g, st_np, acfg, pool, p, 85, seed + 1000 + cyc * 400 + p * 85, wd, So02Intervention::NONE, true)) { ok = false; return res; }
        }
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (uint32_t t = 0; t < 75; ++t) {
                if (t <= 16) inject_so02_cue(g, st_np.a4.p2.s, p, t, 1.0f);
                if (!st_np.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 5000 + p * 75 + t, true)) { ok = false; return res; }
                if (t >= 35 && t <= 55) { sb += mean_vec(st_np.pb_a); cb++; }
            }
        }
        res.noplast_mb = sb / cb;
    }

    // Intact Oja Pool_B
    {
        HybridOjaBState st;
        st.init(g, acfg, bcfg, seed);
        for (int t = 0; t < 80; ++t) { if (!st.step(g, acfg, pool, So02Intervention::NONE, seed + t)) { ok = false; return res; } }

        std::vector<std::vector<float>> xb;
        std::vector<int> yb;
        for (int cyc = 0; cyc < 2; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (uint32_t t = 0; t < 85; ++t) {
                    if (t <= 16) inject_so02_cue(g, st.a4.p2.s, p, t, 1.0f);
                    if (!st.step(g, acfg, pool, So02Intervention::NONE, seed + 1000 + cyc * 400 + p * 85 + t)) { ok = false; return res; }
                    if (t == 38 || t == 48) { xb.push_back(st.pb_a); yb.push_back(p); }
                }
            }
        }
        RidgeReadout rb;
        rb.fit(xb, yb, 2.0f);

        for (int cyc = 0; cyc < 2; ++cyc) {
            for (int p = 0; p < 4; ++p) if (!cue_hybrid(g, st, acfg, pool, p, 85, seed + 2000 + cyc * 400 + p * 85, wd)) { ok = false; return res; }
        }

        double sb = 0.0; int cb = 0, corr = 0, tot = 0;
        for (int p = 0; p < 4; ++p) {
            for (uint32_t t = 0; t < 75; ++t) {
                if (t <= 16) inject_so02_cue(g, st.a4.p2.s, p, t, 1.0f);
                if (!st.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 6000 + p * 75 + t, true)) { ok = false; return res; }
                if (t >= 35 && t <= 55) {
                    sb += mean_vec(st.pb_a); cb++;
                    if (t == 42 || t == 50) {
                        if (rb.predict_class(st.pb_a) == p) corr++;
                        tot++;
                    }
                }
            }
        }
        res.oja_mb = sb / cb;
        res.acc_b = static_cast<double>(corr) / tot;

        // tf(S/F)
        HybridOjaBState ss = st; reset_pool_b(ss);
        double rs = 0.0;
        for (int t = 0; t < 110; ++t) {
            if (t < 35) inject_so02_cue(g, ss.a4.p2.s, 0, t % 17, 1.0f);
            if (!ss.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 7000 + t, true)) { ok = false; return res; }
            rs += mean_vec(ss.pb_a);
        }
        HybridOjaBState sf = st; reset_pool_b(sf);
        double rf = 0.0;
        for (int t = 0; t < 150; ++t) {
            if ((t % 34) < 9 && t < 136) inject_so02_cue(g, sf.a4.p2.s, 0, (t % 34), 1.0f);
            if (!sf.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 8000 + t, true)) { ok = false; return res; }
            rf += mean_vec(sf.pb_a);
        }
        res.tf_sf = rs / std::max(1e-4, rf);
    }

    if (run_g4_td) {
        double ub_i = 0, ub_ci = 0, ub_p = 0, ub_cab = 0;
        double hi = 0, hs = 0, hcab = 0, hci = 0, hp = 0;
        double fzi = 0, fwi = 0;
        const int n_p = static_cast<int>(perms.size());

        for (int pi = 0; pi < n_p; ++pi) {
            int X = perms[pi][0], Y = perms[pi][1], Z = perms[pi][2], W = perms[pi][3];
            uint64_t pseed = seed + 10000 + pi * 50000ULL;
            HybridOjaBState st;
            st.init(g, acfg, bcfg, seed);
            for (int t = 0; t < 80; ++t) { if (!st.step(g, acfg, pool, So02Intervention::NONE, pseed + t)) { ok = false; return res; } }

            std::vector<std::vector<float>> xb;
            std::vector<int> yb;
            for (int cyc = 0; cyc < 2; ++cyc) {
                for (int p = 0; p < 4; ++p) {
                    for (uint32_t t = 0; t < 85; ++t) {
                        if (t <= 16) inject_so02_cue(g, st.a4.p2.s, p, t, 1.0f);
                        if (!st.step(g, acfg, pool, So02Intervention::NONE, pseed + 1000 + cyc * 400 + p * 85 + t)) { ok = false; return res; }
                        if (t == 38 || t == 48) { xb.push_back(st.pb_a); yb.push_back(p); }
                    }
                }
            }
            RidgeReadout rb;
            rb.fit(xb, yb, 2.0f);

            for (int rep = 0; rep < 3; ++rep) {
                uint64_t rseed = pseed + 5000 + rep * 3000;
                if (!cue_hybrid(g, st, acfg, pool, X, 50, rseed + 0, wd)) { ok = false; return res; }
                if (!cue_hybrid(g, st, acfg, pool, Y, 85, rseed + 100, wd)) { ok = false; return res; }
                for (int t = 0; t < 550; ++t) { if (!st.step(g, acfg, pool, So02Intervention::CUT_BG_TO_A, rseed + 200 + t)) { ok = false; return res; } }
                if (!cue_hybrid(g, st, acfg, pool, Y, 50, rseed + 800, wd)) { ok = false; return res; }
                if (!cue_hybrid(g, st, acfg, pool, Z, 85, rseed + 900, wd)) { ok = false; return res; }
                for (int t = 0; t < 550; ++t) { if (!st.step(g, acfg, pool, So02Intervention::CUT_BG_TO_A, rseed + 1000 + t)) { ok = false; return res; } }
                if (!cue_hybrid(g, st, acfg, pool, W, 85, rseed + 1600, wd)) { ok = false; return res; }
                for (int t = 0; t < 550; ++t) { if (!st.step(g, acfg, pool, So02Intervention::CUT_BG_TO_A, rseed + 1700 + t)) { ok = false; return res; } }
            }

            const int n_tr = 6;
            std::vector<std::vector<int>> intact_pos(n_tr, std::vector<int>(165, X));

            auto run_arm = [&](So02Intervention sil_iv, bool passive, So02Intervention probe_iv,
                               double& ub_out, double& harv_out, double& fz_out, double& fw_out,
                               bool record_intact, bool is_sham) {
                HybridOjaBState sa = st;
                for (int t = 0; t < 3500; ++t) {
                    So02Intervention iv_t = passive ? So02Intervention::CUT_BG_TO_A : sil_iv;
                    if (!sa.step(g, acfg, pool, iv_t, pseed + 20000 + t, passive)) { ok = false; return; }
                    if ((t & 255) == 0 && !wd.check()) { ok = false; return; }
                }
                for (int t = 0; t < 100; ++t) {
                    if (!sa.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, pseed + 24000 + t, true)) { ok = false; return; }
                }

                {
                    HybridOjaBState sp = sa;
                    double sum_ub = 0.0; int cnt_b = 0;
                    for (int t = 0; t < 220; ++t) {
                        if (t <= 16) inject_so02_cue(g, sp.a4.p2.s, X, t, 1.0f);
                        if (!sp.step(g, acfg, pool, probe_iv, pseed + 25000 + t, true)) { ok = false; return; }
                        if (t >= 60 && t < 220) {
                            auto pb = rb.predict_probs(sp.pb_a);
                            sum_ub += (pb[Z] - pb[W]);
                            cnt_b++;
                        }
                    }
                    ub_out += sum_ub / std::max(1, cnt_b);
                }

                int h_cnt = 0, fz_cnt = 0, fw_cnt = 0;
                for (int tr = 0; tr < n_tr; ++tr) {
                    HybridOjaBState st_tr = sa;
                    for (int t = 0; t < 30; ++t) {
                        if (!st_tr.step(g, acfg, pool, probe_iv, pseed + 26000 + tr * 300 + t, true)) { ok = false; return; }
                    }
                    int pos = X, contig = 0, last_k = -1;
                    bool harvested = false, moved = false, first_z = false, saw_w = false;
                    for (int t = 0; t < 165; ++t) {
                        int s_world = (t < 15) ? X : ((t >= 35 && t <= 160) ? Z : -1);
                        if (s_world >= 0 && pos == s_world) inject_so02_cue(g, st_tr.a4.p2.s, s_world, t % 17, 1.0f);
                        if (!st_tr.step(g, acfg, pool, probe_iv, pseed + 27000 + tr * 300 + t, true)) { ok = false; return; }

                        if (is_sham) {
                            // Exact yoked Z <-> W sham actuator (identical switching rate & timing!)
                            int raw_p = intact_pos[tr][t];
                            int sh_p = (raw_p == Z) ? W : ((raw_p == W) ? Z : raw_p);
                            if (sh_p != pos) {
                                pos = sh_p;
                                if (!moved) { moved = true; first_z = (pos == Z); }
                                if (pos == W) saw_w = true;
                            }
                        } else {
                            double mb = mean_vec(st_tr.pb_a);
                            auto pb = rb.predict_probs(st_tr.pb_a);
                            int k1 = 0;
                            for (int k = 1; k < 4; ++k) if (pb[k] > pb[k1]) k1 = k;
                            float p2 = 0.0f;
                            for (int k = 0; k < 4; ++k) if (k != k1 && pb[k] > p2) p2 = pb[k];
                            if (mb >= 0.006 && (pb[k1] - p2) >= 0.12f) {
                                if (k1 == last_k) contig++;
                                else { last_k = k1; contig = 1; }
                                if (contig >= 4 && k1 != pos) {
                                    pos = k1;
                                    if (!moved) { moved = true; first_z = (pos == Z); }
                                    if (pos == W) saw_w = true;
                                }
                            } else contig = 0;
                            if (record_intact) intact_pos[tr][t] = pos;
                        }
                        if (t >= 35 && t <= 160 && pos == Z) harvested = true;
                    }
                    if (harvested) h_cnt++;
                    if (first_z) fz_cnt++;
                    if (saw_w) fw_cnt++;
                }
                harv_out += static_cast<double>(h_cnt) / n_tr;
                fz_out += static_cast<double>(fz_cnt) / n_tr;
                fw_out += static_cast<double>(fw_cnt) / n_tr;
            };

            double d_u = 0, d_f = 0, d_w = 0;
            run_arm(So02Intervention::NONE, false, So02Intervention::FREEZE_PLASTICITY,
                    ub_i, hi, fzi, fwi, true, false);
            if (!ok) return res;
            run_arm(So02Intervention::NONE, false, So02Intervention::FREEZE_PLASTICITY,
                    d_u, hs, d_f, d_w, false, true);
            if (!ok) return res;
            run_arm(So02Intervention::NONE, false, So02Intervention::CUT_A_TO_B,
                    ub_cab, hcab, d_f, d_w, false, false);
            if (!ok) return res;
            run_arm(So02Intervention::CUT_INTER_A, false, So02Intervention::FREEZE_PLASTICITY,
                    ub_ci, hci, d_f, d_w, false, false);
            if (!ok) return res;
            run_arm(So02Intervention::NONE, true, So02Intervention::FREEZE_PLASTICITY,
                    ub_p, hp, d_f, d_w, false, false);
            if (!ok) return res;
        }
        res.ub_int = ub_i / n_p; res.ub_cut_inter = ub_ci / n_p;
        res.ub_pas = ub_p / n_p; res.ub_cut_ab = ub_cab / n_p;
        res.harv_int = hi / n_p; res.harv_sham = hs / n_p;
        res.harv_cut_ab = hcab / n_p; res.harv_cut_inter = hci / n_p; res.harv_pas = hp / n_p;
        res.firstz_int = fzi / n_p; res.falsew_int = fwi / n_p;
    }
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string mode = "discovery";
    std::string out_dir = "runs/so03_disc";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    std::vector<uint64_t> seeds;
    std::array<std::array<int, 4>, 2> perms;
    if (mode == "discovery") {
        seeds = {4001ULL, 4002ULL, 4003ULL, 4004ULL};
        perms = {{{0, 1, 2, 3}, {1, 2, 3, 0}}}; // V_A, V_B
    } else if (mode == "holdout") {
        seeds = {99501ULL, 99502ULL, 99503ULL, 99504ULL};
        perms = {{{0, 3, 2, 1}, {1, 2, 0, 3}}}; // Fresh untouched V_I, V_J
    } else {
        fprintf(stderr, "Unknown --mode %s (use discovery or holdout)\n", mode.c_str());
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    PersistentPool pool(0, true);
    double t0 = now_sec();
    Watchdog wd;
    wd.start_sec = t0;
    wd.deadline_sec = t0 + 300.0;
    wd.baseline_swap_bytes = query_memory().swap_used_bytes;

    C2SeedOut c2_avg;
    HybridSeedOut h070_avg, h050_avg;
    printf("=== EXP-0012 SO-03 Fluid Ecology Runner (mode=%s, N=16384, 18T, %zu seeds) ===\n",
           mode.c_str(), seeds.size());

    for (uint64_t s : seeds) {
        bool ok = true;
        auto c2 = eval_c2_v4(pool, s, wd, ok);
        auto h70 = eval_hybrid(pool, s, 0.070f, 0.038f, perms, false, wd, ok);
        auto h50 = eval_hybrid(pool, s, 0.050f, 0.028f, perms, true, wd, ok);
        if (!ok) {
            fprintf(stderr, "FAIL-CLOSED: Watchdog or numerical failure at seed %llu\n", static_cast<unsigned long long>(s));
            return 2;
        }
        printf("Seed %llu | C2_v4: Jacc=%.3f Oja=%.4f(NP=%.4f) tf=%.2fx IntAcc=%.3f b=%d(cutBG=%d) cutAB=%.5f | Hyb070: Oja=%.4f(NP=%.4f) AccB=%.3f tf=%.1fx | Hyb050: Oja=%.4f(NP=%.4f) AccB=%.3f tf=%.2fx UB(Int/Cut/Pas)=%+.3f/%+.3f/%+.3f Harv(Int/Sham/CutAB/CutInt)=%.2f/%.2f/%.2f/%.2f\n",
               static_cast<unsigned long long>(s),
               c2.jaccard, c2.oja_mb, c2.noplast_mb, c2.tf_sf, c2.int_acc, c2.bursts, c2.bursts_cut_bga, c2.cut_ab_mb,
               h70.oja_mb, h70.noplast_mb, h70.acc_b, h70.tf_sf,
               h50.oja_mb, h50.noplast_mb, h50.acc_b, h50.tf_sf,
               h50.ub_int, h50.ub_cut_inter, h50.ub_pas,
               h50.harv_int, h50.harv_sham, h50.harv_cut_ab, h50.harv_cut_inter);

        c2_avg.jaccard += c2.jaccard; c2_avg.oja_mb += c2.oja_mb; c2_avg.noplast_mb += c2.noplast_mb;
        c2_avg.tf_sf += c2.tf_sf; c2_avg.int_acc += c2.int_acc;
        c2_avg.bursts += c2.bursts; c2_avg.bursts_cut_bga += c2.bursts_cut_bga; c2_avg.cut_ab_mb += c2.cut_ab_mb;

        h070_avg.oja_mb += h70.oja_mb; h070_avg.noplast_mb += h70.noplast_mb;
        h070_avg.acc_b += h70.acc_b; h070_avg.tf_sf += h70.tf_sf;

        h050_avg.oja_mb += h50.oja_mb; h050_avg.noplast_mb += h50.noplast_mb;
        h050_avg.acc_b += h50.acc_b; h050_avg.tf_sf += h50.tf_sf;
        h050_avg.ub_int += h50.ub_int; h050_avg.ub_cut_inter += h50.ub_cut_inter;
        h050_avg.ub_pas += h50.ub_pas; h050_avg.ub_cut_ab += h50.ub_cut_ab;
        h050_avg.harv_int += h50.harv_int; h050_avg.harv_sham += h50.harv_sham;
        h050_avg.harv_cut_ab += h50.harv_cut_ab; h050_avg.harv_cut_inter += h50.harv_cut_inter;
        h050_avg.harv_pas += h50.harv_pas;
        h050_avg.firstz_int += h50.firstz_int; h050_avg.falsew_int += h50.falsew_int;
    }

    double n = static_cast<double>(seeds.size());
    double elapsed = now_sec() - t0;

    std::string json_path = out_dir + "/so03_fluid_report.json";
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"mode\": \"" << mode << "\",\n"
       << "  \"n_seeds\": " << seeds.size() << ",\n"
       << "  \"elapsed_sec\": " << elapsed << ",\n"
       << "  \"C2_v4_bore_inh\": {\n"
       << "    \"jaccard\": " << c2_avg.jaccard / n << ",\n"
       << "    \"oja_mb\": " << c2_avg.oja_mb / n << ",\n"
       << "    \"noplast_mb\": " << c2_avg.noplast_mb / n << ",\n"
       << "    \"tf_sf\": " << c2_avg.tf_sf / n << ",\n"
       << "    \"int_acc\": " << c2_avg.int_acc / n << ",\n"
       << "    \"bursts\": " << c2_avg.bursts / n << ",\n"
       << "    \"bursts_cut_bga\": " << c2_avg.bursts_cut_bga / n << ",\n"
       << "    \"cut_ab_mb\": " << c2_avg.cut_ab_mb / n << "\n"
       << "  },\n"
       << "  \"TrackC_Hybrid_070\": {\n"
       << "    \"oja_mb\": " << h070_avg.oja_mb / n << ",\n"
       << "    \"noplast_mb\": " << h070_avg.noplast_mb / n << ",\n"
       << "    \"acc_b\": " << h070_avg.acc_b / n << ",\n"
       << "    \"tf_sf\": " << h070_avg.tf_sf / n << "\n"
       << "  },\n"
       << "  \"TrackC_Hybrid_050\": {\n"
       << "    \"oja_mb\": " << h050_avg.oja_mb / n << ",\n"
       << "    \"noplast_mb\": " << h050_avg.noplast_mb / n << ",\n"
       << "    \"acc_b\": " << h050_avg.acc_b / n << ",\n"
       << "    \"tf_sf\": " << h050_avg.tf_sf / n << ",\n"
       << "    \"ub_int\": " << h050_avg.ub_int / n << ",\n"
       << "    \"ub_cut_inter\": " << h050_avg.ub_cut_inter / n << ",\n"
       << "    \"ub_pas\": " << h050_avg.ub_pas / n << ",\n"
       << "    \"ub_cut_ab\": " << h050_avg.ub_cut_ab / n << ",\n"
       << "    \"harv_int\": " << h050_avg.harv_int / n << ",\n"
       << "    \"harv_sham\": " << h050_avg.harv_sham / n << ",\n"
       << "    \"harv_cut_ab\": " << h050_avg.harv_cut_ab / n << ",\n"
       << "    \"harv_cut_inter\": " << h050_avg.harv_cut_inter / n << ",\n"
       << "    \"harv_pas\": " << h050_avg.harv_pas / n << ",\n"
       << "    \"firstz_int\": " << h050_avg.firstz_int / n << ",\n"
       << "    \"falsew_int\": " << h050_avg.falsew_int / n << "\n"
       << "  }\n"
       << "}\n";
    jf.close();

    printf("\nMean (%zu seeds, %.2fs) -> wrote %s\n", seeds.size(), elapsed, json_path.c_str());
    printf("  C2_v4_bore_inh : Jacc=%.3f Oja=%.4f(NP=%.4f) tf=%.2fx IntAcc=%.3f bursts=%.1f(cutBG=%.1f)\n",
           c2_avg.jaccard/n, c2_avg.oja_mb/n, c2_avg.noplast_mb/n, c2_avg.tf_sf/n, c2_avg.int_acc/n,
           static_cast<double>(c2_avg.bursts)/n, static_cast<double>(c2_avg.bursts_cut_bga)/n);
    printf("  Hybrid_070     : Oja=%.4f(NP=%.4f) AccB=%.3f tf=%.2fx\n",
           h070_avg.oja_mb/n, h070_avg.noplast_mb/n, h070_avg.acc_b/n, h070_avg.tf_sf/n);
    printf("  Hybrid_050     : Oja=%.4f(NP=%.4f) AccB=%.3f tf=%.2fx | UB(Int/Cut/Pas)=%+.4f/%+.4f/%+.4f | TrackD Harv(Int/Sham/CutAB/CutInt/Pas)=%.3f/%.3f/%.3f/%.3f/%.3f\n",
           h050_avg.oja_mb/n, h050_avg.noplast_mb/n, h050_avg.acc_b/n, h050_avg.tf_sf/n,
           h050_avg.ub_int/n, h050_avg.ub_cut_inter/n, h050_avg.ub_pas/n,
           h050_avg.harv_int/n, h050_avg.harv_sham/n, h050_avg.harv_cut_ab/n, h050_avg.harv_cut_inter/n, h050_avg.harv_pas/n);
    return 0;
}
