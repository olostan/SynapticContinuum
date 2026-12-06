#include "so03_hybrid_oja_b.hpp"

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

static void reset_pool_b(HybridOjaBState& st) {
    std::fill(st.ea_vec.begin(), st.ea_vec.end(), 0.0f);
    std::fill(st.pb_a.begin(), st.pb_a.end(), 0.0f);
    std::fill(st.pb_v.begin(), st.pb_v.end(), 0.0f);
    std::fill(st.pb_q.begin(), st.pb_q.end(), 0.0f);
    std::fill(st.pb_m.begin(), st.pb_m.end(), 0.0f);
    std::fill(st.pb_pcoinc.begin(), st.pb_pcoinc.end(), 0.0f);
}

static void cue_hybrid(const So02Graph& g, HybridOjaBState& st, const FamilyA4Config& acfg,
                       PersistentPool& pool, int branch, uint32_t steps, uint64_t seed_base,
                       So02Intervention iv = So02Intervention::NONE, bool freeze_b = false) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.a4.p2.s, branch, t, 1.0f);
        st.step(g, acfg, pool, iv, seed_base + t, freeze_b);
    }
}

struct HybridMetrics {
    double oja_mb = 0.0, noplast_mb = 0.0, acc_b = 0.0;
    double tf_sf = 0.0;
    double ub_int = 0.0, ub_cut_inter = 0.0, ub_pas = 0.0, ub_cut_ab = 0.0;
    double harv_int = 0.0, harv_sham = 0.0, harv_cut_ab = 0.0, harv_cut_inter = 0.0, harv_pas = 0.0;
    double firstz_int = 0.0, firstz_sham = 0.0;
    double falsew_int = 0.0, falsew_sham = 0.0;
};

static HybridMetrics run_hybrid_seed(PersistentPool& pool, const FamilyA4Config& acfg,
                                       const OjaPoolBConfig& bcfg, uint64_t seed) {
    HybridMetrics res;
    auto g = build_so02_graph(16384, 1, seed, acfg.p2.base.b_angle_jitter);

    // 1. NoPlast Pool_B control
    {
        OjaPoolBConfig np_b = bcfg;
        np_b.eta_oja_b = 0.0f;
        HybridOjaBState st_np;
        st_np.init(g, acfg, np_b, seed);
        for (int t = 0; t < 100; ++t) st_np.step(g, acfg, pool, So02Intervention::NONE, seed + t, true);
        for (int cyc = 0; cyc < 3; ++cyc) {
            for (int p = 0; p < 4; ++p) cue_hybrid(g, st_np, acfg, pool, p, 85, seed + 1000 + cyc * 400 + p * 85, So02Intervention::NONE, true);
        }
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (uint32_t t = 0; t < 75; ++t) {
                if (t <= 16) inject_so02_cue(g, st_np.a4.p2.s, p, t, 1.0f);
                st_np.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 5000 + p * 75 + t, true);
                if (t >= 35 && t <= 55) { sb += mean_vec(st_np.pb_a); cb++; }
            }
        }
        res.noplast_mb = sb / cb;
    }

    // 2. Intact Oja Pool_B + Early Frozen Readout + Test 1 & Test 2
    {
        HybridOjaBState st;
        st.init(g, acfg, bcfg, seed);
        for (int t = 0; t < 100; ++t) st.step(g, acfg, pool, So02Intervention::NONE, seed + t);

        // Fit frozen linear readout R_B on early sensory exposure (2 cycles)
        std::vector<std::vector<float>> xb;
        std::vector<int> yb;
        for (int cyc = 0; cyc < 2; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (uint32_t t = 0; t < 85; ++t) {
                    if (t <= 16) inject_so02_cue(g, st.a4.p2.s, p, t, 1.0f);
                    st.step(g, acfg, pool, So02Intervention::NONE, seed + 1000 + cyc * 400 + p * 85 + t);
                    if (t == 38 || t == 48) { xb.push_back(st.pb_a); yb.push_back(p); }
                }
            }
        }
        RidgeReadout rb;
        rb.fit(xb, yb, 2.0f);

        // Continue 2 more cycles of Oja adaptation
        for (int cyc = 0; cyc < 2; ++cyc) {
            for (int p = 0; p < 4; ++p) cue_hybrid(g, st, acfg, pool, p, 85, seed + 2000 + cyc * 400 + p * 85);
        }

        // Held-out Pool_B probe
        double sb = 0.0; int cb = 0, corr = 0, tot = 0;
        for (int p = 0; p < 4; ++p) {
            for (uint32_t t = 0; t < 75; ++t) {
                if (t <= 16) inject_so02_cue(g, st.a4.p2.s, p, t, 1.0f);
                st.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 6000 + p * 75 + t, true);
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

        // Test 2: Non-Relay tf(S/F)
        HybridOjaBState ss = st; reset_pool_b(ss);
        double rs = 0.0;
        for (int t = 0; t < 110; ++t) {
            if (t < 35) inject_so02_cue(g, ss.a4.p2.s, 0, t % 17, 1.0f);
            ss.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 7000 + t, true);
            rs += mean_vec(ss.pb_a);
        }
        HybridOjaBState sf = st; reset_pool_b(sf);
        double rf = 0.0;
        for (int t = 0; t < 150; ++t) {
            if ((t % 34) < 9 && t < 136) inject_so02_cue(g, sf.a4.p2.s, 0, (t % 34), 1.0f);
            sf.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, seed + 8000 + t, true);
            rf += mean_vec(sf.pb_a);
        }
        res.tf_sf = rs / std::max(1e-4, rf);
    }

    // 3. Test 3 (G4 U_B) & Test 4 (Closed-Loop Track D Foraging) across V_A, V_B
    const std::array<std::array<int, 4>, 2> perms = {{{0, 1, 2, 3}, {1, 2, 3, 0}}};
    double ub_i = 0, ub_ci = 0, ub_p = 0, ub_cab = 0;
    double hi = 0, hs = 0, hcab = 0, hci = 0, hp = 0;
    double fzi = 0, fzs = 0, fwi = 0, fws = 0;
    int n_p = static_cast<int>(perms.size());

    for (int pi = 0; pi < n_p; ++pi) {
        int X = perms[pi][0], Y = perms[pi][1], Z = perms[pi][2], W = perms[pi][3];
        uint64_t pseed = seed + 10000 + pi * 50000;
        HybridOjaBState st;
        st.init(g, acfg, bcfg, seed);
        for (int t = 0; t < 100; ++t) st.step(g, acfg, pool, So02Intervention::NONE, pseed + t);

        // Early sensory exposure -> fit frozen R_B
        std::vector<std::vector<float>> xb;
        std::vector<int> yb;
        for (int cyc = 0; cyc < 2; ++cyc) {
            for (int p = 0; p < 4; ++p) {
                for (uint32_t t = 0; t < 85; ++t) {
                    if (t <= 16) inject_so02_cue(g, st.a4.p2.s, p, t, 1.0f);
                    st.step(g, acfg, pool, So02Intervention::NONE, pseed + 1000 + cyc * 400 + p * 85 + t);
                    if (t == 38 || t == 48) { xb.push_back(st.pb_a); yb.push_back(p); }
                }
            }
        }
        RidgeReadout rb;
        rb.fit(xb, yb, 2.0f);

        // Associative training: X->Y, Y->Z, W (with 550-step CUT_BG_TO_A ITIs matching A4)
        for (int rep = 0; rep < 3; ++rep) {
            uint64_t rseed = pseed + 5000 + rep * 3000;
            cue_hybrid(g, st, acfg, pool, X, 50, rseed + 0);
            cue_hybrid(g, st, acfg, pool, Y, 85, rseed + 100);
            for (int t = 0; t < 550; ++t) st.step(g, acfg, pool, So02Intervention::CUT_BG_TO_A, rseed + 200 + t);
            cue_hybrid(g, st, acfg, pool, Y, 50, rseed + 800);
            cue_hybrid(g, st, acfg, pool, Z, 85, rseed + 900);
            for (int t = 0; t < 550; ++t) st.step(g, acfg, pool, So02Intervention::CUT_BG_TO_A, rseed + 1000 + t);
            cue_hybrid(g, st, acfg, pool, W, 85, rseed + 1600);
            for (int t = 0; t < 550; ++t) st.step(g, acfg, pool, So02Intervention::CUT_BG_TO_A, rseed + 1700 + t);
        }

        auto run_arm = [&](So02Intervention sil_iv, bool passive, So02Intervention probe_iv,
                           double& ub_out, double& harv_out, double& fz_out, double& fw_out,
                           bool is_sham = false) {
            HybridOjaBState sa = st;
            for (int t = 0; t < 3500; ++t) {
                So02Intervention iv_t = passive ? So02Intervention::CUT_BG_TO_A : sil_iv;
                sa.step(g, acfg, pool, iv_t, pseed + 20000 + t, passive);
            }
            for (int t = 0; t < 120; ++t) sa.step(g, acfg, pool, So02Intervention::FREEZE_PLASTICITY, pseed + 24000 + t, true);

            // Test 3: G4 X probe -> measure U_B
            {
                HybridOjaBState sp = sa;
                double sum_ub = 0.0; int cnt_b = 0;
                for (int t = 0; t < 220; ++t) {
                    if (t <= 16) inject_so02_cue(g, sp.a4.p2.s, X, t, 1.0f);
                    sp.step(g, acfg, pool, probe_iv, pseed + 25000 + t, true);
                    if (t >= 60 && t < 220) {
                        auto pb = rb.predict_probs(sp.pb_a);
                        sum_ub += (pb[Z] - pb[W]);
                        cnt_b++;
                    }
                }
                ub_out = sum_ub / std::max(1, cnt_b);
            }

            // Test 4: Closed-Loop Track D (6 trials/pair)
            const int n_tr = 6;
            int h_cnt = 0, fz_cnt = 0, fw_cnt = 0;
            for (int tr = 0; tr < n_tr; ++tr) {
                HybridOjaBState st_tr = sa;
                for (int t = 0; t < 30; ++t) st_tr.step(g, acfg, pool, probe_iv, pseed + 26000 + tr * 300 + t, true);
                int pos = X;
                int contig = 0, last_k = -1;
                bool harvested = false, moved = false, first_z = false, saw_w = false;
                for (int t = 0; t < 165; ++t) {
                    int s_world = (t < 15) ? X : ((t >= 35 && t <= 160) ? Z : -1);
                    if (s_world >= 0 && pos == s_world) {
                        inject_so02_cue(g, st_tr.a4.p2.s, s_world, t % 17, 1.0f);
                    }
                    st_tr.step(g, acfg, pool, probe_iv, pseed + 27000 + tr * 300 + t, true);

                    if (is_sham) {
                        // Yoked sham motor switching to distractor/random state
                        if (t == 55 + tr * 7) {
                            pos = (X + 1 + (tr % 3)) % 4;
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
                        if (mb >= 0.008 && (pb[k1] - p2) >= 0.12f) {
                            if (k1 == last_k) contig++;
                            else { last_k = k1; contig = 1; }
                            if (contig >= 4 && k1 != pos) {
                                pos = k1;
                                if (!moved) { moved = true; first_z = (pos == Z); }
                                if (pos == W) saw_w = true;
                            }
                        } else {
                            contig = 0;
                        }
                    }
                    if (t >= 35 && t <= 160 && pos == Z) harvested = true;
                }
                if (harvested) h_cnt++;
                if (first_z) fz_cnt++;
                if (saw_w) fw_cnt++;
            }
            harv_out = static_cast<double>(h_cnt) / n_tr;
            fz_out = static_cast<double>(fz_cnt) / n_tr;
            fw_out = static_cast<double>(fw_cnt) / n_tr;
        };

        double d1, d2, d3, d4;
        run_arm(So02Intervention::NONE, false, So02Intervention::FREEZE_PLASTICITY, ub_i, hi, fzi, fwi, false);
        run_arm(So02Intervention::NONE, false, So02Intervention::FREEZE_PLASTICITY, d1, hs, fzs, fws, true);
        run_arm(So02Intervention::NONE, false, So02Intervention::CUT_A_TO_B, ub_cab, hcab, d2, d3, false);
        run_arm(So02Intervention::CUT_INTER_A, false, So02Intervention::FREEZE_PLASTICITY, ub_ci, hci, d2, d3, false);
        run_arm(So02Intervention::NONE, true, So02Intervention::FREEZE_PLASTICITY, ub_p, hp, d2, d3, false);
    }

    res.ub_int = ub_i / n_p; res.ub_cut_inter = ub_ci / n_p;
    res.ub_pas = ub_p / n_p; res.ub_cut_ab = ub_cab / n_p;
    res.harv_int = hi / n_p; res.harv_sham = hs / n_p;
    res.harv_cut_ab = hcab / n_p; res.harv_cut_inter = hci / n_p; res.harv_pas = hp / n_p;
    res.firstz_int = fzi / n_p; res.firstz_sham = fzs / n_p;
    res.falsew_int = fwi / n_p; res.falsew_sham = fws / n_p;
    return res;
}

} // namespace exp0012

int main() {
    using namespace exp0012;
    PersistentPool pool(0, true);
    const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};

    FamilyA4Config acfg = family_a4_default();
    acfg.rep_decay = 0.0018f;
    acfg.rep_rate  = 0.014f;
    acfg.rep_th    = 0.28f;
    acfg.rep_gain  = 2.00f;

    OjaPoolBConfig bcfg;

    double t0 = now_sec();
    HybridMetrics avg;
    printf("=== EXP-0012 SO-03 Phase 6C Track C-Hybrid (A4_v2_hiTh -> E_A(R^4) -> Oja Pool_B, N=16384, 18T) ===\n");
    for (uint64_t s : seeds) {
        auto m = run_hybrid_seed(pool, acfg, bcfg, s);
        printf("Seed %llu: Oja_mB=%.4f (NoPlast=%.4f, %.1fx) AccB=%.3f tf(S/F)=%.2fx | UB(Int/CutInt/Pas/CutAB)=%+.4f/%+.4f/%+.4f/%+.4f | TrackD Harv(Int/Sham/CutAB/CutInt/Pas)=%.3f/%.3f/%.3f/%.3f/%.3f\n",
               static_cast<unsigned long long>(s),
               m.oja_mb, m.noplast_mb, m.oja_mb / std::max(1e-5, m.noplast_mb), m.acc_b, m.tf_sf,
               m.ub_int, m.ub_cut_inter, m.ub_pas, m.ub_cut_ab,
               m.harv_int, m.harv_sham, m.harv_cut_ab, m.harv_cut_inter, m.harv_pas);
        avg.oja_mb += m.oja_mb; avg.noplast_mb += m.noplast_mb; avg.acc_b += m.acc_b;
        avg.tf_sf += m.tf_sf;
        avg.ub_int += m.ub_int; avg.ub_cut_inter += m.ub_cut_inter; avg.ub_pas += m.ub_pas; avg.ub_cut_ab += m.ub_cut_ab;
        avg.harv_int += m.harv_int; avg.harv_sham += m.harv_sham; avg.harv_cut_ab += m.harv_cut_ab;
        avg.harv_cut_inter += m.harv_cut_inter; avg.harv_pas += m.harv_pas;
        avg.firstz_int += m.firstz_int; avg.firstz_sham += m.firstz_sham;
        avg.falsew_int += m.falsew_int; avg.falsew_sham += m.falsew_sham;
    }
    double n = static_cast<double>(seeds.size());
    printf("\n--- Mean (seeds 4001, 4002, elapsed=%.2fs) ---\n", now_sec() - t0);
    printf("T1 Oja Pool_B : Oja_mB=%.4f vs NoPlast=%.4f (%.2fx) | AccB=%.3f\n",
           avg.oja_mb/n, avg.noplast_mb/n, (avg.oja_mb/n)/std::max(1e-5, avg.noplast_mb/n), avg.acc_b/n);
    printf("T2 Non-Relay  : tf(S/F)=%.2fx\n", avg.tf_sf/n);
    printf("T3 G4 U_B     : Intact=%+.4f | CutInter=%+.4f | Passive=%+.4f | CutAB=%+.4f\n",
           avg.ub_int/n, avg.ub_cut_inter/n, avg.ub_pas/n, avg.ub_cut_ab/n);
    printf("T4 Track D    : Harv Int=%.3f Sham=%.3f CutAB=%.3f CutInt=%.3f Pas=%.3f | FirstZ Int=%.3f Sham=%.3f | FalseW Int=%.3f Sham=%.3f\n",
           avg.harv_int/n, avg.harv_sham/n, avg.harv_cut_ab/n, avg.harv_cut_inter/n, avg.harv_pas/n,
           avg.firstz_int/n, avg.firstz_sham/n, avg.falsew_int/n, avg.falsew_sham/n);
    return 0;
}
