#pragma once

#include "wp03_medium.hpp"

#include <cmath>
#include <algorithm>
#include <vector>
#include <string>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-01 — G0 Local Homeostasis Under Continuous Stimulation
// Preserves Wp03LawConfig (H1/H2) bit-for-bit when new parameters are at
// default values (rec_to_bg_rad_scale = 1.0, bg_amp_inh_quad = 0.0,
// bg_m_inh_rad = 0.0, bg_dormant_rec_th = 0.0).
// All mechanisms are strictly local per-node equations: NO global occupancy
// target, NO global controller, NO cue-ID logic.
// ============================================================================

struct So01G0Config {
    Wp03LawConfig wp03;

    // Strictly local extensions for cumulative-stimulation background stability:
    // 1. Separate radial forcing scale from modulatory trace m[i] accumulation:
    //    rm_m = rec_to_bg * rec_mod  (feeds m[i] and frequency shift)
    //    rm_rad = rec_to_bg_rad_scale * rm_m  (feeds Hopf radial term)
    float rec_to_bg_rad_scale = 1.0f;

    // 2. Nonlinear local overcrowding inhibition on active oscillators:
    //    -bg_amp_inh_quad * nbr_amp * nbr_amp
    //    Mild at equilibrium (nbr_amp ~ 0.35), decisive when locally overcrowded
    //    (nbr_amp > 0.55) to push fatigued oscillators below saddle-node mu_SN = -0.2894!
    float bg_amp_inh_quad = 0.0f;

    // 3. Local trace-coupled radial adaptation (refractory damping after strong rec->bg):
    //    -bg_m_inh_rad * st.m[i]
    float bg_m_inh_rad = 0.0f;

    // 4. Local dormant re-recruitment boost when recovered (low fat_v) and locally sparse:
    //    +bg_sparse_boost * (1 - fat_v) * max(0, bg_sparse_target - nbr_amp) * (nbr_amp > 0.05)
    //    Note: strictly local neighbor density only (no global average!).
    float bg_sparse_boost = 0.0f;
    float bg_sparse_target = 0.40f;
};

inline So01G0Config so01_from_wp03_h1() {
    So01G0Config c;
    c.wp03 = wp02_exact_baseline_config();
    c.wp03.version = "wp03_H1_clean_m990";
    c.wp03.bg_fatigue_rate = 0.005f;
    c.wp03.bg_fatigue_recov = 0.005f;
    c.wp03.bg_fatigue_th = 0.35f;
    c.wp03.bg_fatigue_gain = 0.20f;
    c.wp03.bg_amp_inh = 0.11f;
    c.wp03.bg_phase_frust = 0.85f;
    c.wp03.rec_fatigue_rate = 0.028f;
    c.wp03.rec_fatigue_recov = 0.011f;
    c.wp03.rec_fatigue_th = 0.23f;
    c.wp03.rec_fatigue_gain = 3.90f;
    c.wp03.bg_m_decay = 0.990f;
    return c;
}

inline So01G0Config so01_from_wp03_h2() {
    So01G0Config c = so01_from_wp03_h1();
    c.wp03.version = "wp03_H2_balanced";
    c.wp03.rec_gain = 2.55f;
    c.wp03.bg_to_rec = 0.45f;
    c.wp03.rec_fatigue_rate = 0.030f;
    c.wp03.rec_fatigue_gain = 4.00f;
    return c;
}

inline bool step_so01_g0(const Wp02Graph& g, Wp02State& st, const So01G0Config& scfg,
                         uint32_t num_threads, Wp03Intervention iv = Wp03Intervention::NONE,
                         float static_bg_tonic = 0.45f) {
    const Wp03LawConfig& cfg = scfg.wp03;
    const uint32_t N = g.N;
    const float cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    const float sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    const bool use_frust = (cfg.bg_phase_frust != 0.0f);

    std::atomic<bool> ok{true};
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint8_t role = g.role[i];
            float jit = g.coeff_jitter[i];
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

            if (role == 0) {
                float nbr_a = 0.0f; int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                nbr_a /= std::max(1, cnt);
                float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = 0.0f;
            } else if (role >= 1 && role <= 3) {
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_ax = 0.0f, bg_ay = 0.0f;
                int c_in = 0, c_s = 0, c_l = 0, c_b = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j]; sens_q += st.q[j]; ++c_s;
                    } else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); ++c_l; }
                    else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_ax += st.a[j];
                        bg_ay += st.r[j];
                        bg_m += st.m[j];
                        ++c_b;
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; }
                if (c_l > 0) lat_inh /= c_l;
                float bg_coh = 0.0f;
                if (c_b > 0) {
                    bg_in /= c_b; bg_m /= c_b;
                    bg_coh = std::hypot(bg_ax / c_b, bg_ay / c_b);
                }

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * 22.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * 48.0f;
                coinc = (coinc > 0.22f) ? (cfg.coinc_scale * (coinc - 0.22f)) : 0.0f;

                float bg_in_eff = 0.0f, bg_m_eff = 0.0f, bg_osc_eff = 0.0f;
                if (iv == Wp03Intervention::NONE || iv == Wp03Intervention::CUT_REC_TO_BG ||
                    iv == Wp03Intervention::PHASE_SHUFFLED_BG || iv == Wp03Intervention::PHASE_ONLY_SHUFFLE) {
                    bg_in_eff = bg_in; bg_m_eff = bg_m; bg_osc_eff = bg_coh;
                } else if (iv == Wp03Intervention::STATIC_BG_GAIN) {
                    bg_in_eff = static_bg_tonic; bg_m_eff = 0.0f; bg_osc_eff = 0.0f;
                } else if (iv == Wp03Intervention::PASSIVE_M_ONLY) {
                    bg_in_eff = static_bg_tonic; bg_m_eff = bg_m; bg_osc_eff = 0.0f;
                }

                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_eff + 1.4f * bg_m_eff);
                float coinc_eff = coinc * std::max(0.1f, 1.0f + cfg.bg_mod_coinc_gain * bg_m_eff + cfg.bg_osc_to_rec * bg_osc_eff);
                float lat_eff = cfg.lat_inh * std::max(0.2f, 1.0f + cfg.bg_mod_lat_gain * bg_m_eff);

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc_eff + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - lat_eff * lat_inh - fat_term);
                float th = std::max(0.05f, (0.15f - cfg.bg_mod_th_shift * bg_m_eff) * jit);
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float qn = 0.0f;
                if (cfg.rec_fatigue_rate > 0.0f || cfg.rec_fatigue_recov > 0.0f) {
                    float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                    qn = std::clamp((1.0f - cfg.rec_fatigue_recov) * fat_q + cfg.rec_fatigue_rate * f_in, 0.0f, 1.0f);
                }
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
            } else if (role == 4) {
                float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    if (g.edge_kind[e] == 3) { rec_mod += st.a[j] + 0.7f * st.m[j]; ++c_rm; }
                    else {
                        float xj = st.a[j], yj = st.r[j];
                        sx += (xj - x);
                        sy += (yj - y);
                        nbr_amp += std::hypot(xj, yj);
                        ++c_bg;
                    }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;

                bool allow_r2b = (iv != Wp03Intervention::CUT_REC_TO_BG && iv != Wp03Intervention::CUT_BOTH);
                float rm_eff = allow_r2b ? (cfg.rec_to_bg * rec_mod) : 0.0f;
                float rm_rad = scfg.rec_to_bg_rad_scale * rm_eff;
                float r2 = x * x + y * y;
                float amp = std::sqrt(r2);

                float sparse_boost = 0.0f;
                if (scfg.bg_sparse_boost > 0.0f && nbr_amp > 0.05f && nbr_amp < scfg.bg_sparse_target) {
                    sparse_boost = scfg.bg_sparse_boost * (1.0f - fat_v) * (scfg.bg_sparse_target - nbr_amp);
                }

                float homeo = -cfg.bg_fatigue_gain * fat_v
                              - cfg.bg_amp_inh * nbr_amp
                              - scfg.bg_amp_inh_quad * nbr_amp * nbr_amp
                              - scfg.bg_m_inh_rad * st.m[i]
                              + cfg.bg_dormant_boost * (1.0f - fat_v) * nbr_amp
                              + sparse_boost;

                float rad = (cfg.bg_rad_base + rm_rad + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rm_eff);

                float csx = use_frust ? (cos_frust * sx - sin_frust * sy) : sx;
                float csy = use_frust ? (sin_frust * sx + cos_frust * sy) : sy;

                float dx = rad * x - om * y + cfg.bg_diff * csx;
                float dy = om * x + rad * y + cfg.bg_diff * csy;
                float xn = std::clamp(x + 0.10f * dx, -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * dy, -1.5f, 1.5f);
                float mn = std::clamp(cfg.bg_m_decay * st.m[i] + 0.14f * rm_eff, 0.0f, 1.0f);

                float vn = 0.0f;
                if (cfg.bg_fatigue_rate > 0.0f || cfg.bg_fatigue_recov > 0.0f) {
                    float act_exc = std::max(0.0f, amp - cfg.bg_fatigue_th);
                    vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                }
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
            } else {
                st.a_n[i] = st.a[i]; st.r_n[i] = st.r[i]; st.m_n[i] = st.m[i]; st.q_n[i] = st.q[i]; st.v_n[i] = st.v[i];
            }

            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i]) ||
                !std::isfinite(st.m_n[i]) || !std::isfinite(st.q_n[i]) || !std::isfinite(st.v_n[i])) {
                lok = false;
            }
        }
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });
    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    return ok.load(std::memory_order_relaxed);
}

inline CueEvalBlock eval_cues_so01_g0(const Wp02Graph& g, const Wp02State& base,
                                      const So01G0Config& cfg, uint32_t num_threads,
                                      Wp03Intervention iv, float mean_bg_tonic,
                                      uint32_t max_horizon = 60, bool eval_amp_variants = false,
                                      Watchdog* wd = nullptr) {
    CueEvalBlock out;
    const uint32_t h_steps[4] = {38, 68, 128, 248};
    uint32_t sim_end = std::min(248u, 8u + max_horizon);
    double doses[8] = {};

    for (int br = 0; br < 9; ++br) {
        Wp02State st = base;
        double dtot = 0.0;
        for (uint32_t t = 0; t <= sim_end; ++t) {
            if (wd && (t % 40 == 0) && !wd->check()) { out.finite_ok = false; return out; }
            if (t <= 8) dtot += inject_wp03_cue(g, st, br, t, 1.0f);
            for (int hi = 0; hi < 4; ++hi) {
                if (t == h_steps[hi]) out.f_h[hi][br] = extract_wp02_features(g, st);
            }
            if (t < sim_end && !step_so01_g0(g, st, cfg, num_threads, iv, mean_bg_tonic)) {
                out.finite_ok = false; return out;
            }
        }
        if (br < 8) { doses[br] = dtot; out.branch_doses[br] = dtot; }
    }

    if (eval_amp_variants) {
        for (int c = 0; c < 3; ++c) {
            for (int av = 0; av < 2; ++av) {
                float asc = (av == 0) ? 0.80f : 1.20f;
                Wp02State st = base;
                double adose = 0.0;
                for (uint32_t t = 0; t <= 38; ++t) {
                    if (t <= 8) adose += inject_wp03_cue(g, st, c, t, asc);
                    if (t == 38) {
                        if (av == 0) { out.f_amp_lo[c] = extract_wp02_features(g, st); out.amp_lo_doses[c] = adose; }
                        else { out.f_amp_hi[c] = extract_wp02_features(g, st); out.amp_hi_doses[c] = adose; }
                    }
                    if (t < 38 && !step_so01_g0(g, st, cfg, num_threads, iv, mean_bg_tonic)) {
                        out.finite_ok = false; return out;
                    }
                }
            }
        }
    }

    double dmin = doses[0], dmax = doses[0];
    for (int b = 1; b < 8; ++b) { dmin = std::min(dmin, doses[b]); dmax = std::max(dmax, doses[b]); }
    out.max_dose_diff = (dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin));
    out.all_dose_balanced = (out.max_dose_diff <= kDoseRelTolerance) && (dmin > 1e-4);

    auto min_btw = [&](int hi) {
        return std::min({feat_dist(out.f_h[hi][0].reg, out.f_h[hi][1].reg),
                         feat_dist(out.f_h[hi][0].reg, out.f_h[hi][2].reg),
                         feat_dist(out.f_h[hi][1].reg, out.f_h[hi][2].reg)});
    };
    auto max_jit = [&](int hi) {
        return std::max({feat_dist(out.f_h[hi][0].reg, out.f_h[hi][3].reg),
                         feat_dist(out.f_h[hi][1].reg, out.f_h[hi][4].reg),
                         feat_dist(out.f_h[hi][2].reg, out.f_h[hi][5].reg)});
    };
    auto max_nuis = [&](int hi) {
        return std::max(feat_dist(out.f_h[hi][6].reg, out.f_h[hi][8].reg),
                        feat_dist(out.f_h[hi][7].reg, out.f_h[hi][8].reg));
    };

    out.btw_30 = min_btw(0); out.jit_30 = max_jit(0); out.nuis_30 = max_nuis(0);
    out.mar_30 = out.btw_30 - std::max(out.jit_30, out.nuis_30);
    if (sim_end >= 68) {
        out.btw_60 = min_btw(1); out.jit_60 = max_jit(1); out.nuis_60 = max_nuis(1);
        out.mar_60 = out.btw_60 - std::max(out.jit_60, out.nuis_60);
    }
    if (sim_end >= 128) out.btw_120 = min_btw(2);
    if (sim_end >= 248) out.btw_240 = min_btw(3);
    return out;
}

inline HistoryEvalBlock eval_history_so01_g0(const Wp02Graph& g, const Wp02State& base,
                                             const So01G0Config& cfg, uint32_t num_threads,
                                             Wp03Intervention iv, float mean_bg_tonic,
                                             uint64_t seed, uint32_t del_t_probe = 180,
                                             bool probe_only_iv = false) {
    HistoryEvalBlock out;
    auto run_fact = [&](int prior_br, bool with_probe, uint32_t t_probe, uint32_t t_end,
                        double& p_dose, double* pre_max_r = nullptr) -> InvariantFeatures {
        Wp02State st = base;
        p_dose = 0.0;
        for (uint32_t t = 0; t <= t_end; ++t) {
            if (t <= 8) inject_wp03_cue(g, st, prior_br, t);
            if (t == t_probe - 1 && pre_max_r) {
                auto fp = extract_wp02_features(g, st);
                *pre_max_r = std::max({*pre_max_r, fp.reg[0], fp.reg[3], fp.reg[6]});
            }
            if (with_probe && t >= t_probe && t <= t_probe + 8) p_dose += inject_wp03_cue(g, st, 1, t - t_probe);
            Wp03Intervention step_iv = (probe_only_iv && t < t_probe - 1) ? Wp03Intervention::NONE : iv;
            if (t < t_end && !step_so01_g0(g, st, cfg, num_threads, step_iv, mean_bg_tonic)) {
                out.finite_ok = false; break;
            }
        }
        return extract_wp02_features(g, st);
    };
    double dd0p = 0, dd00 = 0, dd2p = 0, dd20 = 0, pre_mr = 0.0;
    uint32_t t_end = del_t_probe + 48;
    auto fd0p = run_fact(0, true,  del_t_probe, t_end, dd0p, &pre_mr);
    auto fd00 = run_fact(0, false, del_t_probe, t_end, dd00, &pre_mr);
    auto fd2p = run_fact(2, true,  del_t_probe, t_end, dd2p, &pre_mr);
    auto fd20 = run_fact(2, false, del_t_probe, t_end, dd20, &pre_mr);
    out.del_pre_max_r = pre_mr;
    out.del_probe_doses[0] = dd0p; out.del_probe_doses[1] = dd2p;
    out.del_dose_diff = std::abs(dd0p - dd2p) / std::max(1e-6, 0.5 * (dd0p + dd2p));
    double drec = 0, dbg = 0;
    for (size_t k = 0; k < 21; ++k) {
        double d0 = fd0p.reg[k] - fd00.reg[k];
        double d2 = fd2p.reg[k] - fd20.reg[k];
        double v = d0 - d2;
        if (k < 9) drec += v * v; else dbg += v * v;
    }
    out.hist_del_rec = std::sqrt(drec / 9.0);
    out.hist_del_bg  = std::sqrt(dbg / 12.0);
    return out;
}

} // namespace exp0012
