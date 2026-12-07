#include "so04_fluid_apparatus.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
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

    int predict_class(const std::vector<float>& x) const {
        int best = 0;
        double best_s = -1e18;
        for (int c = 0; c < 4; ++c) {
            double dot = b[c];
            for (uint32_t d = 0; d < dim; ++d) dot += static_cast<double>(w[c][d]) * (x[d] - mean_x[d]);
            if (dot > best_s) { best_s = dot; best = c; }
        }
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

struct FluidRunnerOut {
    uint64_t seed = 0;
    std::string variant_name;
    bool finite_ok = true;
    bool sw_ok = true;
    bool dose_ok = false;

    double noplast_mb = 0.0, oja_off_mb = 0.0, intact_mb = 0.0, cut_ab_mb = 0.0, oja_amp_vs_off = 0.0;
    double jaccard = 0.0;

    int bursts_2500 = 0, bursts_cut_bga_2500 = 0, max_burst_dur = 0;
    double mean_burst_dur = 0.0;
    bool latched = false;
    double int_acc_burst = 0.0, int_acc_arb = 0.0;

    double pert_intact_pb = 0.0, pert_topk_pb = 0.0, pert_sham_pb = 0.0;
    double pert_topk_drop_pct = 0.0, pert_sham_drop_pct = 0.0;

    double dose_slow = 0.0, dose_fast = 0.0, dose_ratio = 0.0, tf_sf_matched = 0.0;

    double g2_bgb_m_H0 = 0.0, g2_bgb_m_H1 = 0.0;
    double g2_intact_ctx_diff = 0.0, g2_cut_bgb_ctx_diff = 0.0;
    double g2_peak_db_H0 = 0.0, g2_peak_db_H1 = 0.0;
    double g2_collapse_ratio = 0.0;
};

static bool run_arm_oja_mb(PersistentPool& pool, const So04FluidConfig& base_cfg, uint64_t seed,
                           bool plast_a, bool plast_b, Watchdog& wd, double& mb_out) {
    So04FluidConfig c = base_cfg;
    if (!plast_a) { c.eta_fast = 0.0f; c.eta_slow = 0.0f; }
    if (!plast_b) { c.eta_oja_b = 0.0f; }
    So04FluidState st;
    st.init(c, seed);
    for (int t = 0; t < 80; ++t) if (!st.step(pool, -1, 0.0f)) return false;
    for (int cyc = 0; cyc < 6; ++cyc) {
        int iti = (cyc < 2) ? 40 : 45;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) if (!st.step(pool, p, 1.0f)) return false;
            for (int t = 0; t < iti; ++t) if (!st.step(pool, -1, 0.0f)) return false;
        }
        if (!wd.check()) return false;
    }
    for (int t = 0; t < 50; ++t) if (!st.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
    double sb = 0.0; int cb = 0;
    for (int p = 0; p < 4; ++p) {
        for (int t = 0; t < 28; ++t) {
            if (!st.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
            if (t == 20 || t == 26) { sb += mean_vec(st.pb_a); cb++; }
        }
        for (int t = 0; t < 30; ++t) if (!st.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
    }
    mb_out = sb / std::max(1, cb);
    return true;
}

static FluidRunnerOut eval_fluid_root(PersistentPool& pool, const So04FluidConfig& cfg,
                                      const std::string& variant_name,
                                      uint64_t seed, Watchdog& wd, bool& ok) {
    FluidRunnerOut res;
    res.seed = seed;
    res.variant_name = variant_name;
    if (!wd.check()) { ok = false; res.finite_ok = false; return res; }

    if (!run_arm_oja_mb(pool, cfg, seed, false, false, wd, res.noplast_mb) ||
        !run_arm_oja_mb(pool, cfg, seed, true, false, wd, res.oja_off_mb)) {
        ok = false; res.finite_ok = false; return res;
    }

    So04FluidState st;
    st.init(cfg, seed);
    for (int t = 0; t < 80; ++t) if (!st.step(pool, -1, 0.0f)) { ok = false; res.finite_ok = false; return res; }

    std::vector<std::vector<float>> xa;
    std::vector<int> ya;
    for (int cyc = 0; cyc < 2; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!st.step(pool, p, 1.0f)) { ok = false; res.finite_ok = false; return res; }
                if (t == 20 || t == 26) { xa.push_back(st.pa_a); ya.push_back(p); }
            }
            for (int t = 0; t < 40; ++t) if (!st.step(pool, -1, 0.0f)) { ok = false; res.finite_ok = false; return res; }
        }
        if (!wd.check()) { ok = false; return res; }
    }
    RidgeReadout4 ra;
    ra.fit(xa, ya, 2.0f);

    for (int cyc = 0; cyc < 4; ++cyc) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) if (!st.step(pool, p, 1.0f)) { ok = false; res.finite_ok = false; return res; }
            for (int t = 0; t < 45; ++t) if (!st.step(pool, -1, 0.0f)) { ok = false; res.finite_ok = false; return res; }
        }
        if (!wd.check()) { ok = false; return res; }
    }
    for (int t = 0; t < 50; ++t) {
        if (!st.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
            ok = false; res.finite_ok = false; return res;
        }
    }

    std::array<std::vector<float>, 4> ma;
    for (int p = 0; p < 4; ++p) ma[p].assign(cfg.n_pa, 0.0f);
    {
        So04FluidState sc = st;
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!sc.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
                if (t == 20 || t == 26) { sb += mean_vec(sc.pb_a); cb++; }
                if (t >= 18) for (uint32_t i = 0; i < cfg.n_pa; ++i) ma[p][i] += sc.pa_a[i] / 10.0f;
            }
            for (int t = 0; t < 30; ++t) if (!sc.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
        }
        res.intact_mb = sb / std::max(1, cb);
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

    // CUT_A_TO_B control
    {
        So04FluidState scab = st;
        double sb = 0.0; int cb = 0;
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 28; ++t) {
                if (!scab.step(pool, p, 1.0f, So04FluidIntervention::CUT_A_TO_B, nullptr, true)) { ok = false; res.finite_ok = false; return res; }
                if (t == 20 || t == 26) { sb += mean_vec(scab.pb_a); cb++; }
            }
            for (int t = 0; t < 30; ++t) if (!scab.step(pool, -1, 0.0f, So04FluidIntervention::CUT_A_TO_B, nullptr, true)) { ok = false; res.finite_ok = false; return res; }
        }
        res.cut_ab_mb = sb / std::max(1, cb);
    }

    // Continuous 2500-step no-reset lifetime
    So04FluidState st_mature = st;
    {
        uint64_t sw0 = st_mature.sensory_writes;
        bool in_b = false; int dur = 0, cnt = 0, max_dur = 0, sum_dur = 0;
        for (int t = 0; t < 2500; ++t) {
            if (!st_mature.step(pool, -1, 0.0f, So04FluidIntervention::NONE)) { ok = false; res.finite_ok = false; return res; }
            double ma_t = mean_vec(st_mature.pa_a);
            if (!in_b) { if (ma_t > 0.025) { in_b = true; dur = 1; } }
            else {
                dur++;
                if (dur > max_dur) max_dur = dur;
                if (ma_t < 0.012) {
                    if (dur >= 6) { cnt++; sum_dur += dur; }
                    in_b = false;
                }
            }
            if ((t & 255) == 0 && !wd.check()) { ok = false; return res; }
        }
        if (in_b && dur >= 200) res.latched = true;
        if (st_mature.sensory_writes != sw0) res.sw_ok = false;
        res.bursts_2500 = cnt;
        res.max_burst_dur = max_dur;
        res.mean_burst_dur = (cnt > 0) ? static_cast<double>(sum_dur) / cnt : 0.0;
    }

    // CUT_BG_A 2500-step control
    {
        So04FluidState scbg = st;
        uint64_t sw0 = scbg.sensory_writes;
        bool in_b = false; int dur = 0, cnt = 0;
        for (int t = 0; t < 2500; ++t) {
            if (!scbg.step(pool, -1, 0.0f, So04FluidIntervention::CUT_BG_A)) { ok = false; res.finite_ok = false; return res; }
            double ma_t = mean_vec(scbg.pa_a);
            if (!in_b) { if (ma_t > 0.025) { in_b = true; dur = 1; } }
            else { dur++; if (ma_t < 0.012) { if (dur >= 6) cnt++; in_b = false; } }
            if ((t & 255) == 0 && !wd.check()) { ok = false; return res; }
        }
        if (scbg.sensory_writes != sw0) res.sw_ok = false;
        res.bursts_cut_bga_2500 = cnt;
    }

    // No-reset burst-triggered & arbitrary-phase interruption
    {
        So04FluidState si = st_mature;
        int corr = 0, tot = 0; bool trig = false;
        for (int t = 0; t < 1200 && !trig; ++t) {
            if (!si.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
            if (t > 20 && mean_vec(si.pa_a) > 0.035) {
                int p_new = (ra.predict_class(si.pa_a) + 2) % 4;
                for (int k = 0; k < 24; ++k) {
                    if (!si.step(pool, p_new, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
                    if (k >= 10) { if (ra.predict_class(si.pa_a) == p_new) corr++; tot++; }
                }
                trig = true;
            }
        }
        res.int_acc_burst = (tot > 0) ? static_cast<double>(corr) / tot : 0.0;

        const std::array<int, 4> waits = {0, 15, 35, 60};
        int acorr = 0, atot = 0;
        for (int w : waits) {
            So04FluidState sw = st_mature;
            for (int t = 0; t < w; ++t) if (!sw.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
            for (int p = 0; p < 4; ++p) {
                So04FluidState sp = sw;
                for (int k = 0; k < 24; ++k) {
                    if (!sp.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
                    if (k >= 10) { if (ra.predict_class(sp.pa_a) == p) acorr++; atot++; }
                }
            }
        }
        res.int_acc_arb = static_cast<double>(acorr) / std::max(1, atot);
    }

    // Selective Emergent-Assembly Perturbation (M = 256)
    {
        const uint32_t M = 256;
        Rng sham_rng(seed ^ 0xA55E3B17ULL);
        double i_pb = 0, t_pb = 0, s_pb = 0;
        for (int k = 0; k < 4; ++k) {
            std::vector<uint32_t> idx(cfg.n_pa);
            std::iota(idx.begin(), idx.end(), 0u);
            std::partial_sort(idx.begin(), idx.begin() + M, idx.end(),
                              [&](uint32_t a, uint32_t b) { return ma[k][a] > ma[k][b]; });
            std::vector<uint8_t> top_mask(cfg.n_pa, 0), sham_mask(cfg.n_pa, 0);
            for (uint32_t m = 0; m < M; ++m) top_mask[idx[m]] = 1;
            std::vector<uint32_t> off_idx;
            for (uint32_t i = 0; i < cfg.n_pa; ++i) if (!top_mask[i]) off_idx.push_back(i);
            for (uint32_t m = 0; m < M; ++m) {
                uint32_t pick = m + sham_rng.randint(static_cast<uint32_t>(off_idx.size() - m));
                std::swap(off_idx[m], off_idx[pick]);
                sham_mask[off_idx[m]] = 1;
            }
            auto eval_m = [&](const std::vector<uint8_t>* mask, double& pb_o) -> bool {
                So04FluidState sp = st;
                if (mask) sp.pa_silence_mask = *mask;
                double spb = 0; int c2 = 0;
                for (int t = 0; t < 28; ++t) {
                    if (!sp.step(pool, k, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
                    if (t == 20 || t == 26) { spb += mean_vec(sp.pb_a); c2++; }
                }
                pb_o += spb / c2;
                return true;
            };
            if (!eval_m(nullptr, i_pb) || !eval_m(&top_mask, t_pb) || !eval_m(&sham_mask, s_pb)) {
                ok = false; res.finite_ok = false; return res;
            }
        }
        res.pert_intact_pb = i_pb / 4.0;
        res.pert_topk_pb = t_pb / 4.0;
        res.pert_sham_pb = s_pb / 4.0;
        res.pert_topk_drop_pct = 100.0 * (res.pert_topk_pb - res.pert_intact_pb) / std::max(1e-6, res.pert_intact_pb);
        res.pert_sham_drop_pct = 100.0 * (res.pert_sham_pb - res.pert_intact_pb) / std::max(1e-6, res.pert_intact_pb);
    }

    // Exact Matched-Dose Temporal Transform (T = 120)
    {
        So04FluidState st_tf_base = st;
        for (int t = 0; t < 80; ++t) if (!st_tf_base.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
        So04FluidState ss = st_tf_base;
        double d_slow = 0.0, pb_s = 0.0;
        for (int t = 0; t < 120; ++t) {
            if (!ss.step(pool, (t < 40) ? 0 : -1, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
            d_slow += mean_ea_mag(ss.ea_vec, cfg.n_ea);
            pb_s += mean_vec(ss.pb_a);
        }
        auto run_fast = [&](float w_fast, double& df_out, double& pbf_out) -> bool {
            So04FluidState sf = st_tf_base;
            double df = 0.0, pbf = 0.0;
            for (int t = 0; t < 120; ++t) {
                int pat = ((t % 30) < 10) ? 0 : -1;
                if (!sf.step(pool, pat, w_fast, So04FluidIntervention::FREEZE_PLASTICITY)) return false;
                df += mean_ea_mag(sf.ea_vec, cfg.n_ea);
                pbf += mean_vec(sf.pb_a);
            }
            df_out = df; pbf_out = pbf;
            return true;
        };
        float lo = 0.25f, hi = 2.50f;
        double best_df = 0.0, best_pbf = 0.0;
        for (int it = 0; it < 14; ++it) {
            float mid = 0.5f * (lo + hi);
            double df = 0.0, pbf = 0.0;
            if (!run_fast(mid, df, pbf)) { ok = false; res.finite_ok = false; return res; }
            best_df = df; best_pbf = pbf;
            if (df < d_slow) lo = mid; else hi = mid;
            if (std::abs(d_slow / std::max(1e-8, df) - 1.0) < 0.002) break;
        }
        res.dose_slow = d_slow;
        res.dose_fast = best_df;
        res.dose_ratio = d_slow / std::max(1e-8, best_df);
        res.dose_ok = (res.dose_ratio >= 0.99 && res.dose_ratio <= 1.01);
        res.tf_sf_matched = pb_s / std::max(1e-6, best_pbf);
    }

    // True Endogenous History-Conditioned Fluid G2 (ZERO artificial boost!)
    {
        So04FluidState st_h0 = st;
        for (int t = 0; t < 150; ++t) {
            auto iv_s = (t >= 90) ? So04FluidIntervention::CUT_A_TO_B : So04FluidIntervention::FREEZE_PLASTICITY;
            if (!st_h0.step(pool, -1, 0.0f, iv_s, nullptr, true)) { ok = false; res.finite_ok = false; return res; }
        }
        res.g2_bgb_m_H0 = mean_vec(st_h0.bgb_m);

        So04FluidState st_h1 = st;
        for (int cyc = 0; cyc < 3; ++cyc) {
            for (int p = 0; p < 2; ++p) {
                for (int t = 0; t < 28; ++t) {
                    if (!st_h1.step(pool, p, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
                }
                for (int t = 0; t < 12; ++t) {
                    if (!st_h1.step(pool, -1, 0.0f, So04FluidIntervention::FREEZE_PLASTICITY)) { ok = false; res.finite_ok = false; return res; }
                }
            }
        }
        for (int t = 0; t < 110; ++t) {
            auto iv_s = (t >= 50) ? So04FluidIntervention::CUT_A_TO_B : So04FluidIntervention::FREEZE_PLASTICITY;
            if (!st_h1.step(pool, -1, 0.0f, iv_s, nullptr, true)) { ok = false; res.finite_ok = false; return res; }
        }
        res.g2_bgb_m_H1 = mean_vec(st_h1.bgb_m);

        const int T_g2 = 100;
        std::vector<std::vector<float>> ea_rec(T_g2, std::vector<float>(cfg.n_ea * 4, 0.0f));
        {
            So04FluidState st_ref = st_h0;
            for (int t = 0; t < T_g2; ++t) {
                if (!st_ref.step(pool, (t < 28) ? 0 : -1, 1.0f, So04FluidIntervention::FREEZE_PLASTICITY)) {
                    ok = false; res.finite_ok = false; return res;
                }
                ea_rec[t] = st_ref.ea_vec;
            }
        }
        std::vector<float> ea_zero(cfg.n_ea * 4, 0.0f);

        auto run_g2_arm = [&](const So04FluidState& base, So04FluidIntervention iv,
                              std::vector<double>& db_out, double& peak_db) -> bool {
            So04FluidState sr = base, sn = base;
            db_out.assign(T_g2, 0.0);
            peak_db = 0.0;
            for (int t = 0; t < T_g2; ++t) {
                if (!sr.step(pool, -1, 0.0f, iv, ea_rec[t].data(), true)) return false;
                if (!sn.step(pool, -1, 0.0f, iv, ea_zero.data(), true)) return false;
                double d = mean_vec(sr.pb_a) - mean_vec(sn.pb_a);
                db_out[t] = d;
                if (std::abs(d) > peak_db) peak_db = std::abs(d);
            }
            return true;
        };

        std::vector<double> db_h0_int, db_h1_int, db_h0_cut, db_h1_cut;
        double d_u0 = 0.0, d_u1 = 0.0;
        if (!run_g2_arm(st_h0, So04FluidIntervention::NONE, db_h0_int, res.g2_peak_db_H0) ||
            !run_g2_arm(st_h1, So04FluidIntervention::NONE, db_h1_int, res.g2_peak_db_H1) ||
            !run_g2_arm(st_h0, So04FluidIntervention::CUT_BG_B_TO_B, db_h0_cut, d_u0) ||
            !run_g2_arm(st_h1, So04FluidIntervention::CUT_BG_B_TO_B, db_h1_cut, d_u1)) {
            ok = false; res.finite_ok = false; return res;
        }
        for (int t = 0; t < T_g2; ++t) {
            double di = std::abs(db_h1_int[t] - db_h0_int[t]);
            double dc = std::abs(db_h1_cut[t] - db_h0_cut[t]);
            if (di > res.g2_intact_ctx_diff) res.g2_intact_ctx_diff = di;
            if (dc > res.g2_cut_bgb_ctx_diff) res.g2_cut_bgb_ctx_diff = dc;
        }
        res.g2_collapse_ratio = res.g2_intact_ctx_diff / std::max(1e-8, res.g2_cut_bgb_ctx_diff);
    }
    return res;
}

static void write_runner_json(std::ofstream& jf, const FluidRunnerOut& r, bool comma) {
    jf << "    {\n"
       << "      \"seed\": " << r.seed << ",\n"
       << "      \"variant\": \"" << r.variant_name << "\",\n"
       << "      \"finite_ok\": " << (r.finite_ok ? "true" : "false") << ",\n"
       << "      \"sw_ok\": " << (r.sw_ok ? "true" : "false") << ",\n"
       << "      \"dose_ok\": " << (r.dose_ok ? "true" : "false") << ",\n"
       << "      \"noplast_mb\": " << json_num(r.noplast_mb) << ",\n"
       << "      \"oja_off_mb\": " << json_num(r.oja_off_mb) << ",\n"
       << "      \"intact_mb\": " << json_num(r.intact_mb) << ",\n"
       << "      \"cut_ab_mb\": " << json_num(r.cut_ab_mb) << ",\n"
       << "      \"oja_amp_vs_off\": " << json_num(r.oja_amp_vs_off) << ",\n"
       << "      \"jaccard\": " << json_num(r.jaccard) << ",\n"
       << "      \"bursts_2500\": " << r.bursts_2500 << ",\n"
       << "      \"bursts_cut_bga_2500\": " << r.bursts_cut_bga_2500 << ",\n"
       << "      \"max_burst_dur\": " << r.max_burst_dur << ",\n"
       << "      \"mean_burst_dur\": " << json_num(r.mean_burst_dur) << ",\n"
       << "      \"latched\": " << (r.latched ? "true" : "false") << ",\n"
       << "      \"int_acc_burst\": " << json_num(r.int_acc_burst) << ",\n"
       << "      \"int_acc_arb\": " << json_num(r.int_acc_arb) << ",\n"
       << "      \"pert_intact_pb\": " << json_num(r.pert_intact_pb) << ",\n"
       << "      \"pert_topk_pb\": " << json_num(r.pert_topk_pb) << ",\n"
       << "      \"pert_sham_pb\": " << json_num(r.pert_sham_pb) << ",\n"
       << "      \"pert_topk_drop_pct\": " << json_num(r.pert_topk_drop_pct) << ",\n"
       << "      \"pert_sham_drop_pct\": " << json_num(r.pert_sham_drop_pct) << ",\n"
       << "      \"dose_slow\": " << json_num(r.dose_slow) << ",\n"
       << "      \"dose_fast\": " << json_num(r.dose_fast) << ",\n"
       << "      \"dose_ratio\": " << json_num(r.dose_ratio) << ",\n"
       << "      \"tf_sf_matched\": " << json_num(r.tf_sf_matched) << ",\n"
       << "      \"g2_bgb_m_H0\": " << json_num(r.g2_bgb_m_H0) << ",\n"
       << "      \"g2_bgb_m_H1\": " << json_num(r.g2_bgb_m_H1) << ",\n"
       << "      \"g2_peak_db_H0\": " << json_num(r.g2_peak_db_H0) << ",\n"
       << "      \"g2_peak_db_H1\": " << json_num(r.g2_peak_db_H1) << ",\n"
       << "      \"g2_intact_ctx_diff\": " << json_num(r.g2_intact_ctx_diff) << ",\n"
       << "      \"g2_cut_bgb_ctx_diff\": " << json_num(r.g2_cut_bgb_ctx_diff) << ",\n"
       << "      \"g2_collapse_ratio\": " << json_num(r.g2_collapse_ratio) << "\n"
       << "    }" << (comma ? "," : "") << "\n";
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string mode = "disc";
    std::string out_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    std::vector<uint64_t> seeds;
    std::string default_out;
    std::string default_file;
    if (mode == "disc") {
        seeds = {4001ULL, 4002ULL, 4003ULL, 4004ULL};
        default_out = "runs/so04_disc";
        default_file = "fluid_unified_disc.json";
    } else if (mode == "holdout") {
        seeds = {99701ULL, 99702ULL, 99703ULL, 99704ULL};
        default_out = "runs/so04_holdout";
        default_file = "fluid_unified_holdout.json";
    } else {
        fprintf(stderr, "Unknown --mode %s (use disc or holdout)\n", mode.c_str());
        return 1;
    }
    if (out_dir.empty()) out_dir = default_out;

    PersistentPool pool(0, true);
    double t0 = now_sec();
    Watchdog wd;
    wd.start_sec = t0;
    wd.deadline_sec = t0 + 600.0;
    wd.baseline_swap_bytes = query_memory().swap_used_bytes;

    // Fail-closed NaN injection check
    {
        So04FluidState st_nan;
        st_nan.init(so04_fluid_unified_config(), seeds[0]);
        st_nan.pa_rec_w[123] = std::numeric_limits<float>::quiet_NaN();
        if (st_nan.step(pool, -1, 0.0f)) {
            fprintf(stderr, "FAIL-CLOSED SELF-TEST FAILED: NaN in pa_rec_w not caught!\n");
            return 3;
        }
    }

    struct VariantSpec { std::string name; So04FluidConfig cfg; };
    std::vector<VariantSpec> variants = {
        {"C2_v4_baseline", So04FluidConfig{}},
        {"SO04_Fluid_Unified", so04_fluid_unified_config()}
    };

    std::vector<FluidRunnerOut> results;
    printf("=== EXP-0012 SO-04 Fluid Runner (mode=%s, N=16384, %zu seeds) ===\n", mode.c_str(), seeds.size());

    for (const auto& v : variants) {
        printf("\n--- Variant: %s ---\n", v.name.c_str());
        for (uint64_t s : seeds) {
            bool ok = true;
            auto r = eval_fluid_root(pool, v.cfg, v.name, s, wd, ok);
            if (!ok) {
                fprintf(stderr, "FAIL-CLOSED ABORT on %s seed %llu\n", v.name.c_str(), static_cast<unsigned long long>(s));
                return 2;
            }
            printf("Seed %llu | fin=%d sw=%d dose=%d(%.4f) | Oja=%.2fx(Off=%.4f->Int=%.4f,cutAB=%.5f) Jacc=%.3f | Cont2500: b=%d(cutBG=%d) maxDur=%d meanDur=%.1f latch=%d IntAcc=%.3f/%.3f | Pert(TopK=%+.1f%% Sham=%+.1f%%) | tf=%.2fx | G2: bgm(%.4f->%.4f) ctxDiff=%.5f cutBGB=%.5f (%.1fx)\n",
                   static_cast<unsigned long long>(s), r.finite_ok, r.sw_ok, r.dose_ok, r.dose_ratio,
                   r.oja_amp_vs_off, r.oja_off_mb, r.intact_mb, r.cut_ab_mb, r.jaccard,
                   r.bursts_2500, r.bursts_cut_bga_2500, r.max_burst_dur, r.mean_burst_dur, r.latched,
                   r.int_acc_burst, r.int_acc_arb,
                   r.pert_topk_drop_pct, r.pert_sham_drop_pct, r.tf_sf_matched,
                   r.g2_bgb_m_H0, r.g2_bgb_m_H1,
                   r.g2_intact_ctx_diff, r.g2_cut_bgb_ctx_diff, r.g2_collapse_ratio);
            results.push_back(r);
        }
    }

    std::filesystem::create_directories(out_dir);
    std::string json_path = out_dir + "/" + default_file;
    std::ofstream jf(json_path);
    double elapsed = now_sec() - t0;
    jf << "{\n"
       << "  \"experiment\": \"EXP-0012_SO04_fluid_runner\",\n"
       << "  \"mode\": \"" << mode << "\",\n"
       << "  \"n_seeds\": " << seeds.size() << ",\n"
       << "  \"elapsed_sec\": " << json_num(elapsed) << ",\n"
       << "  \"roots\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        write_runner_json(jf, results[i], i + 1 < results.size());
    }
    jf << "  ]\n}\n";
    jf.close();
    printf("\nDone in %.2fs -> wrote %s\n", elapsed, json_path.c_str());
    return 0;
}
