#include "so04_fluid_apparatus.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

struct RidgeReadout4 {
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

static double mean_ea_mag(const std::vector<float>& ea_vec, uint32_t n_ea) {
    double s = 0.0;
    for (uint32_t i = 0; i < n_ea; ++i) {
        const float* v = &ea_vec[i * 4];
        s += std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    }
    return s / std::max<uint32_t>(1, n_ea);
}

struct So04FluidRootOut {
    uint64_t seed = 0;
    std::string variant_name;
    bool finite_ok = true;
    bool sw_ok = true;
    bool dose_ok = false;

    // 2. Isolated Oja ablation
    double noplast_mb = 0.0, noplast_acc_b = 0.0;
    double oja_off_mb = 0.0, oja_off_acc_b = 0.0, oja_off_acc_a = 0.0, oja_off_ea_mag = 0.0;
    double intact_mb = 0.0, intact_acc_b = 0.0, intact_acc_a = 0.0, intact_ea_mag = 0.0;
    double cut_ab_mb = 0.0;
    double oja_amp_vs_off = 0.0;
    double jaccard = 0.0;

    // 3. Continuous No-Reset Mature Lifetime (T_sil = 2500)
    int bursts_2500 = 0;
    int bursts_cut_bga_2500 = 0;
    int max_burst_dur = 0;
    bool latched = false;
    double sil_mean_pa = 0.0, sil_mean_pb = 0.0;
    double int_acc_burst = 0.0;
    bool burst_triggered = false;
    double int_acc_arb = 0.0;

    // 4. Selective Emergent-Assembly Perturbation (M = 256)
    double pert_intact_pa = 0.0, pert_intact_ea = 0.0, pert_intact_pb = 0.0, pert_intact_acc_b = 0.0;
    double pert_topk_pa = 0.0, pert_topk_ea = 0.0, pert_topk_pb = 0.0, pert_topk_acc_b = 0.0;
    double pert_sham_pa = 0.0, pert_sham_ea = 0.0, pert_sham_pb = 0.0, pert_sham_acc_b = 0.0;

    // 5. Exact Matched-Dose Temporal Transform (T = 120)
    double dose_slow = 0.0, dose_fast = 0.0, dose_ratio = 0.0, w_fast_cal = 0.0;
    double pb_slow = 0.0, pb_fast = 0.0, tf_sf_matched = 0.0;
};

static bool run_arm_oja(PersistentPool& pool, const So04FluidConfig& base_cfg, uint64_t seed,
                        bool plast_a, bool plast_b, Watchdog& wd,
                        double& mb_out, double& acc_b_out, double& acc_a_out, double& ea_mag_out) {
    So04FluidConfig c = base_cfg;
    if (!plast_a) { c.eta_fast = 0.0f; c.eta_slow = 0.0f; }
    if (!plast_b) { c.eta_oja_b = 0.0f; }

    So04FluidState st;
    st.init(c, seed);
    for (int t = 0; t < 80; ++t) {
        if (!st.step(pool, -1, 0.0f)) return false;
    }

    std::vector<std::vector<float>> xa, xb;
    std::vector<int> ya, yb;
    for (int cyc = 0; cyc < 2; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st.step(pool, p, 1.0f)) return false;
                if (t == 20 || t == 26) {
                    xa.push_back(st.pa_a); ya.push_back(p);
                    xb.push_back(st.pb_a); yb.push_back(p);
                }
            }
            for (int t = 0; t < 40; ++t) {
                if (!st.step(pool, -1, 0.0f)) return false;
            }
        }
        if (!wd.check()) return false;
    }
    RidgeReadout4 ra, rb;
    ra.fit(xa, ya, 2.0f);
    rb.fit(xb, yb, 2.0f);

    for (int cyc = 0; cyc < 4; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st.step(pool, p, 1.0f)) return false;
            }
            for (int t = 0; t < 45; ++t) {
                if (!st.step(pool, -1, 0.0f)) return false;
            }
        }
        if (!wd.check()) return false;
    }
    for (int t = 0; t < 50; ++t) {
        if (!st.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
    }

    double sb = 0.0, sea = 0.0;
    int cb = 0, ca_corr = 0, cb_corr = 0, c_tot = 0;
    for (int p = 0; p < 4; ++p) {
        for (int t = 0; t < 28; ++t) {
            if (!st.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
            if (t == 20 || t == 26) {
                sb += mean_vec(st.pb_a);
                sea += mean_ea_mag(st.ea_vec, c.n_ea);
                cb++;
                if (ra.predict_class(st.pa_a) == p) ca_corr++;
                if (rb.predict_class(st.pb_a) == p) cb_corr++;
                c_tot++;
            }
        }
        for (int t = 0; t < 30; ++t) {
            if (!st.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
        }
    }
    mb_out = sb / std::max(1, cb);
    ea_mag_out = sea / std::max(1, cb);
    acc_a_out = static_cast<double>(ca_corr) / std::max(1, c_tot);
    acc_b_out = static_cast<double>(cb_corr) / std::max(1, c_tot);
    return true;
}

static So04FluidRootOut eval_so04_fluid_root(PersistentPool& pool, const So04FluidConfig& cfg,
                                             const std::string& variant_name,
                                             uint64_t seed, Watchdog& wd, bool& ok) {
    So04FluidRootOut res;
    res.seed = seed;
    res.variant_name = variant_name;
    if (!wd.check()) { ok = false; res.finite_ok = false; return res; }

    // 2a. NoPlast & Oja_OFF isolated ablation arms
    double d_a = 0.0, d_ea = 0.0;
    if (!run_arm_oja(pool, cfg, seed, false, false, wd, res.noplast_mb, res.noplast_acc_b, d_a, d_ea)) {
        ok = false; res.finite_ok = false; return res;
    }
    if (!run_arm_oja(pool, cfg, seed, true, false, wd, res.oja_off_mb, res.oja_off_acc_b, res.oja_off_acc_a, res.oja_off_ea_mag)) {
        ok = false; res.finite_ok = false; return res;
    }

    // 2b. Intact arm (also becomes the live base for Tests 3, 4, 5)
    So04FluidState st;
    st.init(cfg, seed);
    for (int t = 0; t < 80; ++t) {
        if (!st.step(pool, -1, 0.0f)) { ok = false; res.finite_ok = false; return res; }
    }

    std::vector<std::vector<float>> xa, xb;
    std::vector<int> ya, yb;
    for (int cyc = 0; cyc < 2; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st.step(pool, p, 1.0f)) { ok = false; res.finite_ok = false; return res; }
                if (t == 20 || t == 26) {
                    xa.push_back(st.pa_a); ya.push_back(p);
                    xb.push_back(st.pb_a); yb.push_back(p);
                }
            }
            for (int t = 0; t < 40; ++t) {
                if (!st.step(pool, -1, 0.0f)) { ok = false; res.finite_ok = false; return res; }
            }
        }
        if (!wd.check()) { ok = false; return res; }
    }
    RidgeReadout4 ra, rb;
    ra.fit(xa, ya, 2.0f);
    rb.fit(xb, yb, 2.0f);

    for (int cyc = 0; cyc < 4; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st.step(pool, p, 1.0f)) { ok = false; res.finite_ok = false; return res; }
            }
            for (int t = 0; t < 45; ++t) {
                if (!st.step(pool, -1, 0.0f)) { ok = false; res.finite_ok = false; return res; }
            }
        }
        if (!wd.check()) { ok = false; return res; }
    }

    // Settle 50 steps before characterization
    for (int t = 0; t < 50; ++t) {
        if (!st.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
            ok = false; res.finite_ok = false; return res;
        }
    }

    // Characterize Intact + Jaccard + emergent Pool_A assemblies
    std::array<std::vector<float>, 4> ma;
    for (int p = 0; p < 4; ++p) ma[p].assign(cfg.n_pa, 0.0f);
    {
        So04FluidState st_char = st;
        double sb = 0.0, sea = 0.0;
        int cb = 0, ca_corr = 0, cb_corr = 0, c_tot = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st_char.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                    ok = false; res.finite_ok = false; return res;
                }
                if (t == 20 || t == 26) {
                    sb += mean_vec(st_char.pb_a);
                    sea += mean_ea_mag(st_char.ea_vec, cfg.n_ea);
                    cb++;
                    if (ra.predict_class(st_char.pa_a) == p) ca_corr++;
                    if (rb.predict_class(st_char.pb_a) == p) cb_corr++;
                    c_tot++;
                }
                if (t >= 18 && t < 28) {
                    for (uint32_t i = 0; i < cfg.n_pa; ++i) ma[p][i] += st_char.pa_a[i] / 10.0f;
                }
            }
            for (int t = 0; t < 30; ++t) {
                if (!st_char.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                    ok = false; res.finite_ok = false; return res;
                }
            }
        }
        res.intact_mb = sb / std::max(1, cb);
        res.intact_ea_mag = sea / std::max(1, cb);
        res.intact_acc_a = static_cast<double>(ca_corr) / std::max(1, c_tot);
        res.intact_acc_b = static_cast<double>(cb_corr) / std::max(1, c_tot);
        res.oja_amp_vs_off = res.intact_mb / std::max(1e-6, res.oja_off_mb);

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
        res.jaccard = jsum / std::max(1, prs);
    }

    // CUT_A_TO_B control on Pool_B
    {
        So04FluidState st_cab = st;
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st_cab.step(pool, p, 1.0f, So04FluidIntervention::CUT_A_TO_B)) {
                    ok = false; res.finite_ok = false; return res;
                }
                if (t == 20 || t == 26) { sb += mean_vec(st_cab.pb_a); cb++; }
            }
            for (int t = 0; t < 30; ++t) {
                if (!st_cab.step(pool, -1, 0.0f, So04FluidIntervention::CUT_A_TO_B)) {
                    ok = false; res.finite_ok = false; return res;
                }
            }
        }
        res.cut_ab_mb = sb / std::max(1, cb);
    }

    // 3. Continuous No-Reset Mature Lifetime (T_sil = 2500, ZERO reset_c2_fast!)
    So04FluidState st_mature = st;
    {
        uint64_t sw0 = st_mature.sensory_writes;
        bool in_b = false;
        int dur = 0, cnt = 0, max_dur = 0;
        double sum_pa = 0.0, sum_pb = 0.0;
        for (int t = 0; t < 2500; ++t) {
            if (!st_mature.step(pool, -1, 0.0f, So04FluidIntervention::NONE)) {
                ok = false; res.finite_ok = false; return res;
            }
            double ma_t = mean_vec(st_mature.pa_a);
            sum_pa += ma_t;
            sum_pb += mean_vec(st_mature.pb_a);
            if (!in_b) {
                if (ma_t > 0.025) { in_b = true; dur = 1; }
            } else {
                dur++;
                if (dur > max_dur) max_dur = dur;
                if (ma_t < 0.012) {
                    if (dur >= 6) cnt++;
                    in_b = false;
                }
            }
            if ((t & 255) == 0 && !wd.check()) { ok = false; return res; }
        }
        if (in_b && dur >= 200) res.latched = true;
        if (st_mature.sensory_writes != sw0) res.sw_ok = false;
        res.bursts_2500 = cnt;
        res.max_burst_dur = max_dur;
        res.sil_mean_pa = sum_pa / 2500.0;
        res.sil_mean_pb = sum_pb / 2500.0;
    }

    // CUT_BG_A control for 2500 silent steps (ZERO reset_c2_fast!)
    {
        So04FluidState st_cbg = st;
        uint64_t sw0 = st_cbg.sensory_writes;
        bool in_b = false; int dur = 0, cnt = 0;
        for (int t = 0; t < 2500; ++t) {
            if (!st_cbg.step(pool, -1, 0.0f, So04FluidIntervention::CUT_BG_A)) {
                ok = false; res.finite_ok = false; return res;
            }
            double ma_t = mean_vec(st_cbg.pa_a);
            if (!in_b) { if (ma_t > 0.025) { in_b = true; dur = 1; } }
            else { dur++; if (ma_t < 0.012) { if (dur >= 6) cnt++; in_b = false; } }
            if ((t & 255) == 0 && !wd.check()) { ok = false; return res; }
        }
        if (st_cbg.sensory_writes != sw0) res.sw_ok = false;
        res.bursts_cut_bga_2500 = cnt;
    }

    // 3b. No-Reset Burst-Triggered Interruption from live st_mature
    {
        So04FluidState si = st_mature;
        int corr = 0, tot = 0;
        bool triggered = false;
        for (int t = 0; t < 1200 && !triggered; ++t) {
            if (!si.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                ok = false; res.finite_ok = false; return res;
            }
            if (t > 20 && mean_vec(si.pa_a) > 0.035) {
                int cur_p = ra.predict_class(si.pa_a);
                int p_new = (cur_p + 2) % 4;
                for (int k = 0; k < 24; ++k) {
                    if (!si.step(pool, p_new, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                        ok = false; res.finite_ok = false; return res;
                    }
                    if (k >= 10) {
                        if (ra.predict_class(si.pa_a) == p_new) corr++;
                        tot++;
                    }
                }
                triggered = true;
            }
        }
        res.burst_triggered = triggered;
        res.int_acc_burst = (tot > 0) ? static_cast<double>(corr) / tot : 0.0;
    }

    // 3c. No-Reset Arbitrary-Phase Interruption (t_wait in {0, 15, 35, 60} x p in {0..3})
    {
        const std::array<int, 4> waits = {0, 15, 35, 60};
        int corr = 0, tot = 0;
        for (int w : waits) {
            So04FluidState sw = st_mature;
            for (int t = 0; t < w; ++t) {
                if (!sw.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                    ok = false; res.finite_ok = false; return res;
                }
            }
            for (int p = 0; p < 4; ++p) {
                So04FluidState sp = sw;
                for (int k = 0; k < 24; ++k) {
                    if (!sp.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                        ok = false; res.finite_ok = false; return res;
                    }
                    if (k >= 10) {
                        if (ra.predict_class(sp.pa_a) == p) corr++;
                        tot++;
                    }
                }
            }
        }
        res.int_acc_arb = static_cast<double>(corr) / std::max(1, tot);
    }

    // 4. Selective Emergent-Assembly Perturbation (M = 256 top-responding Pool_A nodes vs Sham)
    {
        const uint32_t M = 256;
        Rng sham_rng(seed ^ 0xA55E3B17ULL);
        double i_pa = 0, i_ea = 0, i_pb = 0, i_acc = 0;
        double t_pa = 0, t_ea = 0, t_pb = 0, t_acc = 0;
        double s_pa = 0, s_ea = 0, s_pb = 0, s_acc = 0;

        for (int k = 0; k < 4; ++k) {
            std::vector<uint32_t> idx(cfg.n_pa);
            std::iota(idx.begin(), idx.end(), 0u);
            std::partial_sort(idx.begin(), idx.begin() + M, idx.end(),
                              [&](uint32_t a, uint32_t b) { return ma[k][a] > ma[k][b]; });

            std::vector<uint8_t> top_mask(cfg.n_pa, 0);
            for (uint32_t m = 0; m < M; ++m) top_mask[idx[m]] = 1;

            std::vector<uint32_t> off_idx;
            off_idx.reserve(cfg.n_pa - M);
            for (uint32_t i = 0; i < cfg.n_pa; ++i) if (!top_mask[i]) off_idx.push_back(i);
            std::vector<uint8_t> sham_mask(cfg.n_pa, 0);
            for (uint32_t m = 0; m < M; ++m) {
                uint32_t pick = m + sham_rng.randint(static_cast<uint32_t>(off_idx.size() - m));
                std::swap(off_idx[m], off_idx[pick]);
                sham_mask[off_idx[m]] = 1;
            }

            auto eval_mask = [&](const std::vector<uint8_t>* mask,
                                 double& pa_o, double& ea_o, double& pb_o, double& acc_o) -> bool {
                So04FluidState sp = st;
                if (mask) sp.pa_silence_mask = *mask;
                double spa = 0, sea = 0, spb = 0;
                int c10 = 0, c2 = 0, corr = 0;
                for (int t = 0; t < 28; ++t) {
                    if (!sp.step(pool, k, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
                    if (t >= 18) {
                        spa += mean_vec(sp.pa_a);
                        sea += mean_ea_mag(sp.ea_vec, cfg.n_ea);
                        c10++;
                    }
                    if (t == 20 || t == 26) {
                        spb += mean_vec(sp.pb_a);
                        if (rb.predict_class(sp.pb_a) == k) corr++;
                        c2++;
                    }
                }
                pa_o += spa / c10;
                ea_o += sea / c10;
                pb_o += spb / c2;
                acc_o += static_cast<double>(corr) / c2;
                return true;
            };

            if (!eval_mask(nullptr, i_pa, i_ea, i_pb, i_acc) ||
                !eval_mask(&top_mask, t_pa, t_ea, t_pb, t_acc) ||
                !eval_mask(&sham_mask, s_pa, s_ea, s_pb, s_acc)) {
                ok = false; res.finite_ok = false; return res;
            }
        }
        res.pert_intact_pa = i_pa / 4.0; res.pert_intact_ea = i_ea / 4.0;
        res.pert_intact_pb = i_pb / 4.0; res.pert_intact_acc_b = i_acc / 4.0;
        res.pert_topk_pa = t_pa / 4.0; res.pert_topk_ea = t_ea / 4.0;
        res.pert_topk_pb = t_pb / 4.0; res.pert_topk_acc_b = t_acc / 4.0;
        res.pert_sham_pa = s_pa / 4.0; res.pert_sham_ea = s_ea / 4.0;
        res.pert_sham_pb = s_pb / 4.0; res.pert_sham_acc_b = s_acc / 4.0;
    }

    // 5. Exact Matched-Dose Temporal Transform (T = 120 steps, dose_slow / dose_fast within 1%)
    {
        So04FluidState st_tf_base = st;
        for (int t = 0; t < 80; ++t) {
            if (!st_tf_base.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                ok = false; res.finite_ok = false; return res;
            }
        }

        // Slow pulse: 40 on, 80 off (T=120)
        So04FluidState ss = st_tf_base;
        double d_slow = 0.0, pb_s = 0.0;
        for (int t = 0; t < 120; ++t) {
            if (!ss.step(pool, (t < 40) ? 0 : -1, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                ok = false; res.finite_ok = false; return res;
            }
            d_slow += mean_ea_mag(ss.ea_vec, cfg.n_ea);
            pb_s += mean_vec(ss.pb_a);
        }

        auto run_fast = [&](float w_fast, double& d_fast_out, double& pb_f_out) -> bool {
            So04FluidState sf = st_tf_base;
            double df = 0.0, pbf = 0.0;
            for (int t = 0; t < 120; ++t) {
                int pat = ((t % 30) < 10) ? 0 : -1;
                if (!sf.step(pool, pat, w_fast, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
                df += mean_ea_mag(sf.ea_vec, cfg.n_ea);
                pbf += mean_vec(sf.pb_a);
            }
            d_fast_out = df;
            pb_f_out = pbf;
            return true;
        };

        float lo = 0.25f, hi = 2.50f, best_w = 1.0f;
        double best_df = 0.0, best_pbf = 0.0;
        for (int it = 0; it < 14; ++it) {
            float mid = 0.5f * (lo + hi);
            double df = 0.0, pbf = 0.0;
            if (!run_fast(mid, df, pbf)) { ok = false; res.finite_ok = false; return res; }
            best_w = mid; best_df = df; best_pbf = pbf;
            if (df < d_slow) lo = mid;
            else hi = mid;
            if (std::abs(d_slow / std::max(1e-8, df) - 1.0) < 0.002) break;
        }
        res.dose_slow = d_slow;
        res.dose_fast = best_df;
        res.dose_ratio = d_slow / std::max(1e-8, best_df);
        res.dose_ok = (res.dose_ratio >= 0.99 && res.dose_ratio <= 1.01);
        res.w_fast_cal = best_w;
        res.pb_slow = pb_s;
        res.pb_fast = best_pbf;
        res.tf_sf_matched = pb_s / std::max(1e-6, best_pbf);
    }

    return res;
}

static void write_root_json(std::ofstream& jf, const So04FluidRootOut& r, bool comma) {
    jf << "    {\n"
       << "      \"seed\": " << r.seed << ",\n"
       << "      \"variant\": \"" << r.variant_name << "\",\n"
       << "      \"finite_ok\": " << (r.finite_ok ? "true" : "false") << ",\n"
       << "      \"sw_ok\": " << (r.sw_ok ? "true" : "false") << ",\n"
       << "      \"dose_ok\": " << (r.dose_ok ? "true" : "false") << ",\n"
       << "      \"noplast_mb\": " << json_num(r.noplast_mb) << ",\n"
       << "      \"noplast_acc_b\": " << json_num(r.noplast_acc_b) << ",\n"
       << "      \"oja_off_mb\": " << json_num(r.oja_off_mb) << ",\n"
       << "      \"oja_off_acc_b\": " << json_num(r.oja_off_acc_b) << ",\n"
       << "      \"oja_off_acc_a\": " << json_num(r.oja_off_acc_a) << ",\n"
       << "      \"oja_off_ea_mag\": " << json_num(r.oja_off_ea_mag) << ",\n"
       << "      \"intact_mb\": " << json_num(r.intact_mb) << ",\n"
       << "      \"intact_acc_b\": " << json_num(r.intact_acc_b) << ",\n"
       << "      \"intact_acc_a\": " << json_num(r.intact_acc_a) << ",\n"
       << "      \"intact_ea_mag\": " << json_num(r.intact_ea_mag) << ",\n"
       << "      \"cut_ab_mb\": " << json_num(r.cut_ab_mb) << ",\n"
       << "      \"oja_amp_vs_off\": " << json_num(r.oja_amp_vs_off) << ",\n"
       << "      \"jaccard\": " << json_num(r.jaccard) << ",\n"
       << "      \"bursts_2500\": " << r.bursts_2500 << ",\n"
       << "      \"bursts_cut_bga_2500\": " << r.bursts_cut_bga_2500 << ",\n"
       << "      \"max_burst_dur\": " << r.max_burst_dur << ",\n"
       << "      \"latched\": " << (r.latched ? "true" : "false") << ",\n"
       << "      \"sil_mean_pa\": " << json_num(r.sil_mean_pa) << ",\n"
       << "      \"sil_mean_pb\": " << json_num(r.sil_mean_pb) << ",\n"
       << "      \"burst_triggered\": " << (r.burst_triggered ? "true" : "false") << ",\n"
       << "      \"int_acc_burst\": " << json_num(r.int_acc_burst) << ",\n"
       << "      \"int_acc_arb\": " << json_num(r.int_acc_arb) << ",\n"
       << "      \"pert_intact_pa\": " << json_num(r.pert_intact_pa) << ",\n"
       << "      \"pert_intact_ea\": " << json_num(r.pert_intact_ea) << ",\n"
       << "      \"pert_intact_pb\": " << json_num(r.pert_intact_pb) << ",\n"
       << "      \"pert_intact_acc_b\": " << json_num(r.pert_intact_acc_b) << ",\n"
       << "      \"pert_topk_pa\": " << json_num(r.pert_topk_pa) << ",\n"
       << "      \"pert_topk_ea\": " << json_num(r.pert_topk_ea) << ",\n"
       << "      \"pert_topk_pb\": " << json_num(r.pert_topk_pb) << ",\n"
       << "      \"pert_topk_acc_b\": " << json_num(r.pert_topk_acc_b) << ",\n"
       << "      \"pert_sham_pa\": " << json_num(r.pert_sham_pa) << ",\n"
       << "      \"pert_sham_ea\": " << json_num(r.pert_sham_ea) << ",\n"
       << "      \"pert_sham_pb\": " << json_num(r.pert_sham_pb) << ",\n"
       << "      \"pert_sham_acc_b\": " << json_num(r.pert_sham_acc_b) << ",\n"
       << "      \"dose_slow\": " << json_num(r.dose_slow) << ",\n"
       << "      \"dose_fast\": " << json_num(r.dose_fast) << ",\n"
       << "      \"dose_ratio\": " << json_num(r.dose_ratio) << ",\n"
       << "      \"w_fast_cal\": " << json_num(r.w_fast_cal) << ",\n"
       << "      \"pb_slow\": " << json_num(r.pb_slow) << ",\n"
       << "      \"pb_fast\": " << json_num(r.pb_fast) << ",\n"
       << "      \"tf_sf_matched\": " << json_num(r.tf_sf_matched) << "\n"
       << "    }" << (comma ? "," : "") << "\n";
}

} // namespace exp0012

int main() {
    using namespace exp0012;
    PersistentPool pool(0, true);
    double t0 = now_sec();
    Watchdog wd;
    wd.start_sec = t0;
    wd.deadline_sec = t0 + 180.0;
    wd.baseline_swap_bytes = query_memory().swap_used_bytes;

    // 1. Fail-closed NaN injection test
    {
        So04FluidConfig c;
        So04FluidState st_nan;
        st_nan.init(c, 4001ULL);
        st_nan.pa_rec_w[123] = std::numeric_limits<float>::quiet_NaN();
        bool nan_caught = !st_nan.step(pool, -1, 0.0f);
        if (!nan_caught) {
            fprintf(stderr, "FAIL-CLOSED SELF-TEST FAILED: NaN in pa_rec_w was not caught!\n");
            return 3;
        }
        printf("Fail-closed NaN injection check: PASS\n");
    }

    const std::vector<uint64_t> seeds = {4001ULL, 4002ULL};
    std::vector<So04FluidRootOut> results;

    So04FluidConfig cfg_base;
    // Variant 1: Baseline C2_v4
    // Variant 2: SO04_NovYield (competitive yielding on novel sensory cue + Oja decorrelation)
    So04FluidConfig cfg_nov_yield = cfg_base;
    cfg_nov_yield.so04_nov_yield_gain = 0.55f;
    cfg_nov_yield.so04_sens_fat_bypass = 0.55f;
    cfg_nov_yield.so04_oja_decorr = 0.25f;

    struct VariantSpec { std::string name; So04FluidConfig cfg; };
    std::vector<VariantSpec> variants = {
        {"C2_v4_baseline", cfg_base},
        {"SO04_NovYield_OjaDecorr", cfg_nov_yield}
    };

    for (const auto& v : variants) {
        printf("\n=== Variant: %s ===\n", v.name.c_str());
        for (uint64_t s : seeds) {
            bool ok = true;
            auto r = eval_so04_fluid_root(pool, v.cfg, v.name, s, wd, ok);
            if (!ok) {
                fprintf(stderr, "FAIL-CLOSED ABORT on %s seed %llu\n", v.name.c_str(), static_cast<unsigned long long>(s));
                return 2;
            }
            printf("Seed %llu | fin=%d sw=%d dose_ok=%d(%.4f) | Oja mB: NP=%.4f(acc=%.2f) Off=%.4f(accB=%.2f,accA=%.2f,EA=%.3f) Int=%.4f(accB=%.2f,accA=%.2f,EA=%.3f) amp=%.2fx cutAB=%.5f | Jacc=%.3f\n",
                   static_cast<unsigned long long>(s), r.finite_ok, r.sw_ok, r.dose_ok, r.dose_ratio,
                   r.noplast_mb, r.noplast_acc_b,
                   r.oja_off_mb, r.oja_off_acc_b, r.oja_off_acc_a, r.oja_off_ea_mag,
                   r.intact_mb, r.intact_acc_b, r.intact_acc_a, r.intact_ea_mag,
                   r.oja_amp_vs_off, r.cut_ab_mb, r.jaccard);
            printf("  Cont2500: bursts=%d(cutBGA=%d) maxDur=%d latch=%d silPA=%.4f silPB=%.4f | IntAcc: burst=%.3f(trig=%d) arb=%.3f\n",
                   r.bursts_2500, r.bursts_cut_bga_2500, r.max_burst_dur, r.latched,
                   r.sil_mean_pa, r.sil_mean_pb, r.int_acc_burst, r.burst_triggered, r.int_acc_arb);
            printf("  Perturb(M=256): Int(PA=%.4f,EA=%.3f,PB=%.4f,accB=%.2f) TopK(PA=%.4f,EA=%.3f,PB=%.4f,accB=%.2f) Sham(PA=%.4f,EA=%.3f,PB=%.4f,accB=%.2f)\n",
                   r.pert_intact_pa, r.pert_intact_ea, r.pert_intact_pb, r.pert_intact_acc_b,
                   r.pert_topk_pa, r.pert_topk_ea, r.pert_topk_pb, r.pert_topk_acc_b,
                   r.pert_sham_pa, r.pert_sham_ea, r.pert_sham_pb, r.pert_sham_acc_b);
            printf("  MatchedTF(T=120): dS=%.4f dF=%.4f(w=%.3f) ratio=%.4f | pbS=%.4f pbF=%.4f tf=%.2fx\n",
                   r.dose_slow, r.dose_fast, r.w_fast_cal, r.dose_ratio, r.pb_slow, r.pb_fast, r.tf_sf_matched);
            results.push_back(r);
        }
    }

    std::filesystem::create_directories("runs/so04_disc");
    std::string json_path = "runs/so04_disc/fluid_epoch0.json";
    std::ofstream jf(json_path);
    double elapsed = now_sec() - t0;
    jf << "{\n"
       << "  \"experiment\": \"EXP-0012_SO04_fluid_epoch0\",\n"
       << "  \"elapsed_sec\": " << json_num(elapsed) << ",\n"
       << "  \"roots\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        write_root_json(jf, results[i], i + 1 < results.size());
    }
    jf << "  ]\n}\n";
    jf.close();
    printf("\nDone in %.2fs -> wrote %s\n", elapsed, json_path.c_str());
    return 0;
}
