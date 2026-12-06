#pragma once

#include "so02_p2_medium.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-03 Phase 2B — AB_Hybrid
// Combines:
//   - Family A strictly local STP x_stp[e] + 3D modulation (nu_nov, h_bore, nu_nbr)
//     with ZERO sens_gate and ZERO sens_ff_inh.
//   - Smooth locally-normalized Two-Stage Synaptic Tagging & Capture:
//     * Clean 1-pathway propagation: inter_drive = sum (w_fast + w_cons) * x_stp * e_fast
//       (NO z_slow smearing, NO hard e_fast cliff!).
//     * Smooth 1-hop w_fast (moderate decay 0.0005-0.0008), smooth tag on 1-hop/2-hop,
//       capture into w_cons when tag > tag_thresh.
//     * Joint postsynaptic L1 budget: sum w_cons <= B_cons, sum(w_fast+w_cons) <= B_tot.
//     * Novelty-gated heterosynaptic LTD on w_cons & w_fast for Cross-Regime reversal.
//   - Local homeostatic BG_B baseline adaptation (bg_m_base[i]) for U_B_sub.
// ============================================================================

struct HybridABConfig {
    So02LawConfig base;

    // --- Family A STP on ek==8 ---
    float tau_rec   = 180.0f;
    float U_stp     = 0.065f;
    float th_pre    = 0.14f;
    float x_min     = 0.18f;

    // --- Family A 3D Modulation (ZERO sens_gate / sens_ff_inh) ---
    float kappa            = 0.80f;
    float g_nu             = 0.05f;
    float a_nu             = 0.65f;
    float g_sens           = 1.40f;
    float g_h              = 0.006f;
    float a_h              = 0.018f;
    float th_h             = 0.14f;
    float d_h              = 0.25f;
    float c_h              = 0.25f;
    float c_nu             = 7.00f;
    float c_nbr_inh        = 1.15f;
    float min_mod_suppress = 0.20f;
    float c_eta_h          = 0.15f;
    float c_eta_nu         = 1.20f;

    // --- Smooth Two-Stage Tag & Capture + Joint L1 Budget ---
    float w_fast_decay     = 0.00060f;
    float w_fast_max       = 0.65f;
    float eta_fast         = 0.075f;
    float eta_fast_ltd     = 0.035f;

    float tag_decay        = 0.0018f;
    float tag_rate_1hop    = 0.120f;
    float tag_rate_2hop    = 0.160f;
    float tag_thresh       = 0.24f;
    float eta_cons_capture = 0.075f;
    float eta_cons_ltd     = 0.065f;
    float c_ltd_nu         = 2.00f;   // Novelty boost on heterosynaptic LTD
    float e_ltd            = 0.14f;
    float w_cons_decay     = 0.00004f;
    float w_cons_max       = 0.75f;

    float B_cons           = 0.65f;
    float B_tot            = 0.85f;

    // --- Homeostatic BG_B baseline adaptation ---
    bool  use_bg_b_adapt   = true;
    float bg_b_m_decay     = 0.990f;
    float bg_b_base_rate   = 0.005f;
};

inline HybridABConfig hybrid_ab_default() {
    HybridABConfig c;
    c.base = so02_m1_default();
    c.base.w_init = 0.02f;
    c.base.w_drive_gain = 0.48f;
    c.base.endo_charge_rate = 0.0065f;
    c.base.e_fast_decay = 0.976f;
    c.base.e_slow_decay = 0.994f;
    c.base.e_slow_floor = 0.14f;
    return c;
}

struct HybridABState {
    So02State s;               // s.w_e stores w_fast[e]
    std::vector<float> w_cons; // consolidated weight on ek==8
    std::vector<float> tag;    // local tag on ek==8
    std::vector<float> x_stp;  // per-edge STP on ek==8
    std::vector<float> h_bore;
    std::vector<float> h_bore_n;
    std::vector<float> nu_nov;
    std::vector<float> nu_nov_n;
    std::vector<float> bg_m_base;

    void init(const So02Graph& g, const HybridABConfig& cfg, uint64_t seed) {
        s.init(g, cfg.base, seed);
        w_cons.assign(g.src.size(), 0.0f);
        tag.assign(g.src.size(), 0.0f);
        x_stp.assign(g.src.size(), 1.0f);
        h_bore.assign(g.N, 0.0f);
        h_bore_n.assign(g.N, 0.0f);
        nu_nov.assign(g.N, 0.0f);
        nu_nov_n.assign(g.N, 0.0f);
        bg_m_base.assign(g.N, 0.0f);
    }
};

inline bool step_hybrid_ab(const So02Graph& g, HybridABState& st_ab, const HybridABConfig& hc,
                           PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                           uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    So02State& st = st_ab.s;
    const So02LawConfig& c = hc.base;
    const So01LawConfig& scfg = c.so01;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;
    const float local_tonic = scfg.b_local_tonic;
    const uint32_t N = g.N;
    const float cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    const float sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    const bool use_frust = (cfg.bg_phase_frust != 0.0f);

    static constexpr float kCos4[4] = { 1.0f,  0.0f, -1.0f,  0.0f };
    static constexpr float kSin4[4] = { 0.0f,  1.0f,  0.0f, -1.0f };
    const float b_base_ang[4] = {
        c.b_base_angle_off,
        c.b_base_angle_off + 1.5707963f,
        c.b_base_angle_off + 3.1415926f,
        c.b_base_angle_off + 4.7123890f
    };

    float shuf_cos = 1.0f, shuf_sin = 0.0f;
    if (iv == So02Intervention::SHUFFLE_E_DIRECTION) {
        Rng r(step_rng_seed ^ 0xABCDEF123456ULL);
        float ph = r.uniform_f(0.0f, 6.2831853f);
        shuf_cos = std::cos(ph); shuf_sin = std::sin(ph);
    }

    std::atomic<bool> ok{true};
    std::atomic<uint64_t> plast_dose_q{0};

    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        double local_pdose = 0.0;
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
                float vn = std::clamp(0.95f * st.v[i] + 0.16f * st.q[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
                st_ab.h_bore_n[i] = 0.0f; st_ab.nu_nov_n[i] = 0.0f;
            } else if (role >= 1 && role <= 4) {
                int a_idx = static_cast<int>(role) - 1;
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
                float lat_inh = 0.0f, nu_nbr_sum = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
                float inter_drive = 0.0f;
                int c_in = 0, c_s = 0, c_b = 0, c_lat = 0;

                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j];
                        sens_q += st.q[j]; sens_v += st.v[j]; ++c_s;
                    } else if (ek == 2) {
                        lat_inh += std::max(0.0f, st.a[j]);
                        nu_nbr_sum += st_ab.nu_nov[j];
                        ++c_lat;
                    } else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_x += st.a[j];
                        bg_m += st.m[j];
                        ++c_b;
                    } else if (ek == 8) {
                        if (iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                            float w_tot = st.w_e[e] + st_ab.w_cons[e];
                            inter_drive += w_tot * st_ab.x_stp[e] * st.e_fast[j];
                        }
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
                if (c_b > 0) { bg_in /= c_b; bg_x /= c_b; bg_m /= c_b; }
                float nu_nbr = (c_lat > 0) ? (nu_nbr_sum / c_lat) : 0.0f;

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
                else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
                coinc = (coinc > 0.20f) ? (cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

                // Strictly local 3D modulatory state (ZERO sens_gate, ZERO sens_ff_inh!)
                float delta_nov = std::max(0.0f, coinc - hc.kappa * inter_drive);
                float nu_nov_n = std::clamp((1.0f - hc.g_nu) * st_ab.nu_nov[i] + hc.a_nu * delta_nov, 0.0f, 1.0f);
                float is_unnovel = (coinc <= 0.0f) ? 1.0f : 0.0f;
                float h_bore_n = std::clamp((1.0f - hc.g_h) * st_ab.h_bore[i]
                                            + hc.a_h * std::max(0.0f, st.a[i] - hc.th_h) * is_unnovel
                                            - hc.d_h * nu_nov_n, 0.0f, 1.0f);

                float bore_term = std::max(hc.min_mod_suppress, 1.0f - hc.c_h * st_ab.h_bore[i]);
                float mod_suppress = bore_term / (1.0f + hc.c_nu * nu_nbr);
                float coinc_eff = coinc * (1.0f + hc.g_sens * nu_nov_n);
                float nbr_inh_term = hc.c_nbr_inh * nu_nbr;
                float eta_eff = std::max(0.15f, 1.0f - hc.c_eta_h * st_ab.h_bore[i]) * (1.0f + hc.c_eta_nu * nu_nov_n);

                float bg_in_a = bg_in, bg_m_a = bg_m;
                if (iv == So02Intervention::CUT_BG_TO_A || iv == So02Intervention::CUT_BG_A_TO_REC_A) {
                    bg_in_a = 0.0f; bg_m_a = 0.0f; bg_x = 0.0f;
                }
                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);

                float rexc = st.r_exc[i];
                float endo_in = 0.0f;
                if (c.endo_bg_gain > 0.0f && bg_in_a > 0.05f && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float bg_gate = std::min(1.0f, bg_in_a / 0.45f);
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    endo_in = mod_suppress * ready * bg_gate * (c.endo_bg_gain * rexc * local_pos);
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_disch_decay * rexc;
                else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
                else if (bg_in_a > 0.05f && c.endo_bg_gain > 0.0f) {
                    rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in_a * ready * (1.0f - rexc));
                }

                float bg_gate_p = (bg_in_a > 0.05f) ? std::min(1.0f, bg_in_a / 0.45f) : 0.0f;
                float plastic_in = mod_suppress * ready * bg_gate_p * c.w_drive_gain * inter_drive;
                if (iv == So02Intervention::SHUFFLE_INTER_A && shuf_target_a == a_idx) {
                    plastic_in = mod_suppress * ready * bg_gate_p * shuf_drive_mag;
                }
                local_pdose += plastic_in;

                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc_eff + endo_in + plastic_in
                                     + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term - nbr_inh_term);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                float qn = std::clamp((1.0f - c.a_fatigue_recov) * fat_q + c.a_fatigue_rate * f_in, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_thresh);
                float efn = std::clamp(c.e_fast_decay * st.e_fast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * st.e_slow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);

                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = efn; st.e_slow_n[i] = esn; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = rexc_n;
                st_ab.h_bore_n[i] = h_bore_n; st_ab.nu_nov_n[i] = nu_nov_n;

                // STP update on ek==8
                for (uint64_t e = e0; e < e1; ++e) {
                    if (g.edge_kind[e] != 8) continue;
                    uint32_t j = g.src[e];
                    float pre_fire = std::max(0.0f, st.a[j] - hc.th_pre);
                    float x = st_ab.x_stp[e];
                    st_ab.x_stp[e] = std::clamp(x + (1.0f - x) / hc.tau_rec - hc.U_stp * x * pre_fire,
                                                hc.x_min, 1.0f);
                }

                if (iv != So02Intervention::FREEZE_PLASTICITY && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float post_exc = std::max(0.0f, un - c.post_plast_thresh);
                    float ltd_mult = 1.0f + hc.c_ltd_nu * nu_nov_n;
                    float sum_wc = 0.0f, sum_wf = 0.0f;

                    for (uint64_t e = e0; e < e1; ++e) {
                        if (g.edge_kind[e] != 8) continue;
                        uint32_t j = g.src[e];
                        float wf = st.w_e[e];
                        float wc = st_ab.w_cons[e];
                        float tg = st_ab.tag[e];

                        float dwf = -hc.w_fast_decay * (wf - c.w_init);
                        float dwc = -hc.w_cons_decay * wc;
                        float dtg = -hc.tag_decay * tg;

                        if (post_exc > 0.0f && st.a[j] < 0.12f) {
                            float ef_eff = st.e_fast[j];
                            float es_eff = std::max(0.0f, st.e_slow[j] - c.e_slow_floor);
                            if (ef_eff > 0.02f || es_eff > 0.0f) {
                                dwf += eta_eff * hc.eta_fast * (ef_eff + 0.35f * es_eff) * post_exc * (hc.w_fast_max - wf);
                                dtg += eta_eff * (hc.tag_rate_1hop * ef_eff + hc.tag_rate_2hop * es_eff) * post_exc * (1.0f - tg);
                            } else if (st.e_slow[j] < hc.e_ltd) {
                                dwf -= ltd_mult * hc.eta_fast_ltd * post_exc * std::max(0.0f, wf - c.w_init);
                                dwc -= ltd_mult * hc.eta_cons_ltd * post_exc * wc;
                                dtg -= 0.04f * post_exc * tg;
                            }
                        }

                        float tg_new = std::clamp(tg + dtg, 0.0f, 1.0f);
                        if (tg_new > hc.tag_thresh) {
                            dwc += hc.eta_cons_capture * (tg_new - hc.tag_thresh) * (hc.w_cons_max - wc);
                        }

                        float wf_new = std::clamp(wf + dwf, 0.0f, hc.w_fast_max);
                        float wc_new = std::clamp(wc + dwc, 0.0f, hc.w_cons_max);
                        st.w_e[e]       = wf_new;
                        st_ab.w_cons[e] = wc_new;
                        st_ab.tag[e]    = tg_new;
                        sum_wf += wf_new;
                        sum_wc += wc_new;
                    }

                    // Joint postsynaptic L1 competition:
                    if (sum_wc > hc.B_cons && sum_wc > 1e-8f) {
                        float sc_c = hc.B_cons / sum_wc;
                        for (uint64_t e = e0; e < e1; ++e) {
                            if (g.edge_kind[e] == 8) st_ab.w_cons[e] *= sc_c;
                        }
                        sum_wc = hc.B_cons;
                    }
                    if (sum_wf + sum_wc > hc.B_tot && sum_wf > 1e-8f) {
                        float avail_f = std::max(0.0f, hc.B_tot - sum_wc);
                        float sc_f = avail_f / sum_wf;
                        for (uint64_t e = e0; e < e1; ++e) {
                            if (g.edge_kind[e] == 8) st.w_e[e] *= sc_f;
                        }
                    }
                }
            } else if (role == 6 || role == 7) {
                bool is_ea = (role == 6);
                int8_t em_kind = is_ea ? 4 : 6;
                bool cut_em = is_ea && (iv == So02Intervention::CUT_A_TO_E);
                float nbr_x = 0.0f, nbr_y = 0.0f; int c_in = 0;
                float emit_x = 0.0f, emit_y = 0.0f; int c_em = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { nbr_x += st.a[j]; nbr_y += st.r[j]; ++c_in; }
                    else if (ek == em_kind && !cut_em) {
                        float act = std::max(0.0f, st.a[j] - scfg.emit_thresh);
                        if (act > 0.0f) {
                            int k = is_ea ? std::clamp(static_cast<int>(g.role[j]) - 1, 0, 3)
                                          : std::clamp(static_cast<int>(g.role[j]) - 8, 0, 3);
                            emit_x += act * kCos4[k]; emit_y += act * kSin4[k];
                        }
                        ++c_em;
                    }
                }
                if (c_in > 0) { nbr_x /= c_in; nbr_y /= c_in; }
                if (c_em > 0) { emit_x /= c_em; emit_y /= c_em; }
                float dec = is_ea ? scfg.emit_decay : c.eb_decay;
                float gn  = is_ea ? scfg.emit_gain  : c.eb_emit_gain;
                float xn = dec * st.a[i] + 0.12f * nbr_x + gn * emit_x;
                float yn = dec * st.r[i] + 0.12f * nbr_y + gn * emit_y;
                float emag = std::hypot(xn, yn);
                if (emag > 1.0f) { xn /= emag; yn /= emag; emag = 1.0f; }
                float mn = std::clamp(scfg.emit_slow_decay * st.m[i] + scfg.emit_slow_rate * emag, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
                st_ab.h_bore_n[i] = 0.0f; st_ab.nu_nov_n[i] = 0.0f;
            } else if (role >= 8 && role <= 11) {
                int b_idx = static_cast<int>(role) - 8;
                float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_m_b = 0.0f;
                float ex = 0.0f, ey = 0.0f;
                int c_in = 0, c_b = 0, c_e = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_m += st.m[j];
                        bg_m_b += st_ab.bg_m_base[j];
                        ++c_b;
                    } else if (ek == 5 && iv != So02Intervention::CUT_A_TO_B) {
                        ex += st.a[j]; ey += st.r[j]; ++c_e;
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; bg_m_b /= c_b; }
                if (c_e > 0) { ex /= c_e; ey /= c_e; }

                float bg_m_delta = hc.use_bg_b_adapt ? std::max(0.0f, bg_m - bg_m_b) : bg_m;
                float bg_in_eff = bg_in, bg_m_eff = bg_m_delta;
                if (iv == So02Intervention::CUT_BG_B_TO_REC_B) { bg_in_eff = 0.0f; bg_m_eff = 0.0f; }
                else if (iv == So02Intervention::STATIC_BG_B_GAIN) { bg_in_eff = local_tonic; bg_m_eff = 0.0f; }
                else if (iv == So02Intervention::PASSIVE_M_B_ONLY) { bg_in_eff = local_tonic; bg_m_eff = bg_m_delta; }

                if (iv == So02Intervention::SHUFFLE_E_DIRECTION && c_e > 0) {
                    float mag = std::hypot(ex, ey);
                    ex = mag * shuf_cos; ey = mag * shuf_sin;
                }

                float emag = (c_e > 0) ? std::hypot(ex, ey) : 0.0f;
                float p_new = (emag > c.b_pcoinc_em_th)
                    ? std::min(1.0f, st.p_coinc[i] + c.b_pcoinc_rate * (emag - c.b_pcoinc_em_th + 0.05f))
                    : (c.b_pcoinc_decay * st.p_coinc[i]);

                float ext_in = 0.0f;
                if (c_e > 0 && emag > 1e-4f) {
                    float ctx_sig = bg_m_eff + scfg.b_ctx_amp_weight * std::max(0.0f, bg_in_eff - local_tonic);
                    float psi = b_base_ang[b_idx] + g.angle_jitter[i] + c.b_ctx_rot_gain * ctx_sig;
                    float proj = (ex * std::cos(psi) + ey * std::sin(psi)) / emag;
                    float tune = (proj > 0.0f) ? std::pow(proj, scfg.b_receptive_sharp) : 0.0f;
                    float raw = emag * p_new * p_new * tune * c.b_pcoinc_scale;
                    if (raw > c.b_pcoinc_th) ext_in = scfg.b_in_gain * (raw - c.b_pcoinc_th);
                }

                float bg_eff = scfg.b_bg_to_rec * (0.4f * bg_in_eff + 1.4f * bg_m_eff);
                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (ext_in + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                float qn = std::clamp((1.0f - c.b_fatigue_recov) * fat_q + c.b_fatigue_rate * f_in, 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = p_new; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
                st_ab.h_bore_n[i] = 0.0f; st_ab.nu_nov_n[i] = 0.0f;
            } else if (role == 5 || role == 12) {
                float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 3) {
                        if (!(role == 5 && iv == So02Intervention::CUT_REC_A_TO_BG_A)) {
                            rec_mod += st.a[j] + 0.7f * st.m[j];
                        }
                        ++c_rm;
                    } else {
                        float xj = st.a[j], yj = st.r[j];
                        sx += (xj - x); sy += (yj - y);
                        nbr_amp += std::hypot(xj, yj);
                        ++c_bg;
                    }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;

                float r2b_gain = (role == 5) ? cfg.rec_to_bg : scfg.b_rec_to_bg;
                float rm_eff = r2b_gain * rec_mod;
                float rm_rad = g0.rec_to_bg_rad_scale * rm_eff;
                float r2 = x * x + y * y;
                float amp = std::sqrt(r2);

                float sparse_boost = 0.0f;
                if (g0.bg_sparse_boost > 0.0f && nbr_amp > 0.05f && nbr_amp < g0.bg_sparse_target) {
                    sparse_boost = g0.bg_sparse_boost * (1.0f - fat_v) * (g0.bg_sparse_target - nbr_amp);
                }
                float homeo = -cfg.bg_fatigue_gain * fat_v
                              - cfg.bg_amp_inh * nbr_amp
                              - g0.bg_amp_inh_quad * nbr_amp * nbr_amp
                              - g0.bg_m_inh_rad * st.m[i]
                              + sparse_boost;
                float rad = (cfg.bg_rad_base + rm_rad + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rm_eff);
                float csx = use_frust ? (cos_frust * sx - sin_frust * sy) : sx;
                float csy = use_frust ? (sin_frust * sx + cos_frust * sy) : sy;

                float dx = rad * x - om * y + cfg.bg_diff * csx;
                float dy = om * x + rad * y + cfg.bg_diff * csy;
                float xn = std::clamp(x + 0.10f * dx, -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * dy, -1.5f, 1.5f);
                float m_dec = (role == 12) ? (hc.use_bg_b_adapt ? hc.bg_b_m_decay : scfg.b_bg_m_decay) : cfg.bg_m_decay;
                float m_rat = (role == 12) ? scfg.b_bg_m_rate  : 0.14f;
                float mn = std::clamp(m_dec * st.m[i] + m_rat * rm_eff, 0.0f, 1.0f);
                if (role == 12 && hc.use_bg_b_adapt) {
                    st_ab.bg_m_base[i] = (1.0f - hc.bg_b_base_rate) * st_ab.bg_m_base[i] + hc.bg_b_base_rate * mn;
                }
                float act_exc = std::max(0.0f, amp - cfg.bg_fatigue_th);
                float vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
                st_ab.h_bore_n[i] = 0.0f; st_ab.nu_nov_n[i] = 0.0f;
            }

            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i]) ||
                !std::isfinite(st.m_n[i]) || !std::isfinite(st.q_n[i]) || !std::isfinite(st.v_n[i])) {
                lok = false;
            }
        }
        plast_dose_q.fetch_add(static_cast<uint64_t>(local_pdose * 1e6), std::memory_order_relaxed);
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });

    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    st.e_fast.swap(st.e_fast_n); st.e_slow.swap(st.e_slow_n);
    st.p_coinc.swap(st.p_coinc_n); st.s_slow.swap(st.s_slow_n); st.r_exc.swap(st.r_exc_n);
    st_ab.h_bore.swap(st_ab.h_bore_n); st_ab.nu_nov.swap(st_ab.nu_nov_n);
    st.step_count++;
    st.plastic_dose_accum += static_cast<double>(plast_dose_q.load(std::memory_order_relaxed)) * 1e-6;
    return ok.load(std::memory_order_relaxed);
}

inline std::array<std::array<double, 4>, 4> extract_ab_total_w(const So02Graph& g, const HybridABState& st_ab) {
    std::array<std::array<double, 4>, 4> w = {};
    uint64_t cnt[4][4] = {};
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] < 1 || g.role[i] > 4) continue;
        int dst = static_cast<int>(g.role[i]) - 1;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] != 8) continue;
            int src = static_cast<int>(g.role[g.src[e]]) - 1;
            if (src >= 0 && src < 4) {
                w[src][dst] += st_ab.s.w_e[e] + st_ab.w_cons[e];
                cnt[src][dst]++;
            }
        }
    }
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) if (cnt[a][b]) w[a][b] /= cnt[a][b];
    return w;
}

} // namespace exp0012
