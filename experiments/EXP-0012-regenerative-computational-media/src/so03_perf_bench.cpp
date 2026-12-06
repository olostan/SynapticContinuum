#include "common.hpp"
#include "so02_p2_medium.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <vector>

namespace exp0012 {

// Exact copy of step_so02_p2 (M5/M4/M1) dispatched via PersistentPool instead of
// per-step std::thread spawn/join, without modifying any frozen SO-02 headers.
inline bool step_so02_p2_pool(const So02Graph& g, So02P2State& p2, const So02P2Config& pc,
                              PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                              uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if (pc.mode == So02P2Mode::M1_FROZEN_REF) {
        return step_so02(g, p2.s, pc.base, pool.num_threads(), iv, step_rng_seed, shuf_target_a, shuf_drive_mag);
    }

    So02State& st = p2.s;
    const So02LawConfig& c = pc.base;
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
            } else if (role >= 1 && role <= 4) {
                int a_idx = static_cast<int>(role) - 1;
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
                float inter_drive = 0.0f;
                int c_in = 0, c_s = 0, c_b = 0;

                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j];
                        sens_q += st.q[j]; sens_v += st.v[j]; ++c_s;
                    } else if (ek == 2) {
                        lat_inh += std::max(0.0f, st.a[j]);
                    } else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_x += st.a[j];
                        bg_m += st.m[j];
                        ++c_b;
                    } else if (ek == 8) {
                        if (iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                            float w_tot = (pc.mode == So02P2Mode::M4_TWO_STAGE_TAG_CAPTURE)
                                          ? (st.w_e[e] + p2.w_cons[e]) : st.w_e[e];
                            inter_drive += w_tot * st.e_fast[j];
                        }
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
                if (c_b > 0) { bg_in /= c_b; bg_x /= c_b; bg_m /= c_b; }

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
                else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
                coinc = (coinc > 0.20f) ? (pc.sens_salience * cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

                float sens_gate = 1.0f;
                float sens_ff_inh = 0.0f;
                if (pc.mode == So02P2Mode::M5_SYNAPTIC_SCALING) {
                    float s_pres = std::max(sa, std::max(sens_r, sens_m));
                    if (s_pres > 0.04f) {
                        sens_gate = std::max(0.0f, 1.0f - 10.0f * (s_pres - 0.04f));
                    }
                    if (sa > 0.08f && coinc <= 0.0f && st.a[i] > 0.08f) {
                        sens_ff_inh = 0.65f;
                    }
                }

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
                    endo_in = sens_gate * ready * bg_gate * (c.endo_bg_gain * rexc * local_pos);
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_disch_decay * rexc;
                else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
                else if (bg_in_a > 0.05f && c.endo_bg_gain > 0.0f) {
                    rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in_a * ready * (1.0f - rexc));
                }

                float bg_gate_p = (bg_in_a > 0.05f) ? std::min(1.0f, bg_in_a / 0.45f) : 0.0f;
                float plastic_in = sens_gate * ready * bg_gate_p * c.w_drive_gain * inter_drive;
                if (iv == So02Intervention::SHUFFLE_INTER_A && shuf_target_a == a_idx) {
                    plastic_in = sens_gate * ready * bg_gate_p * shuf_drive_mag;
                }
                local_pdose += plastic_in;

                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + plastic_in
                                     + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term - sens_ff_inh);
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

                if (iv != So02Intervention::FREEZE_PLASTICITY && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float post_exc = std::max(0.0f, un - c.post_plast_thresh);
                    if (pc.mode == So02P2Mode::M4_TWO_STAGE_TAG_CAPTURE) {
                        for (uint64_t e = e0; e < e1; ++e) {
                            if (g.edge_kind[e] != 8) continue;
                            uint32_t j = g.src[e];
                            float wf = st.w_e[e];
                            float wc = p2.w_cons[e];
                            float tg = p2.tag[e];

                            float dwf = -pc.w_fast_decay * (wf - c.w_init);
                            float dwc = -pc.w_cons_decay * wc;
                            float dtg = -pc.tag_decay * tg;

                            if (post_exc > 0.0f && st.a[j] < 0.12f) {
                                float es_eff = std::max(0.0f, st.e_slow[j] - c.e_slow_floor);
                                if (st.e_fast[j] > 0.08f) {
                                    dwf += pc.eta_fast_p2 * st.e_fast[j] * post_exc * (pc.w_fast_max - wf);
                                    dtg += pc.tag_rate_1hop * st.e_fast[j] * post_exc * (1.0f - tg);
                                } else if (es_eff > 0.0f) {
                                    dtg += pc.tag_rate_2hop * es_eff * post_exc * (1.0f - tg);
                                } else if (st.e_slow[j] < 0.08f) {
                                    dwf -= pc.eta_fast_ltd * post_exc * (wf - c.w_init);
                                    dwc -= pc.eta_cons_ltd * post_exc * wc;
                                    dtg -= 0.04f * post_exc * tg;
                                }
                            }
                            float tg_new = std::clamp(tg + dtg, 0.0f, 1.0f);
                            if (tg_new > pc.tag_thresh) {
                                dwc += pc.eta_cons_capture * (tg_new - pc.tag_thresh) * (pc.w_cons_max - wc);
                            }
                            st.w_e[e]    = std::clamp(wf + dwf, 0.0f, pc.w_fast_max);
                            p2.w_cons[e] = std::clamp(wc + dwc, 0.0f, pc.w_cons_max);
                            p2.tag[e]    = tg_new;
                        }
                    } else if (pc.mode == So02P2Mode::M5_SYNAPTIC_SCALING) {
                        float w_sum = 0.0f;
                        for (uint64_t e = e0; e < e1; ++e) {
                            if (g.edge_kind[e] != 8) continue;
                            uint32_t j = g.src[e];
                            float w = st.w_e[e];
                            float dw = -pc.m5_w_decay * (w - c.w_init);
                            if (post_exc > 0.0f && st.a[j] < 0.12f) {
                                float ef_eff = std::max(0.0f, st.e_fast[j] - pc.m5_efast_thresh);
                                float es_eff = std::max(0.0f, st.e_slow[j] - c.e_slow_floor);
                                if (ef_eff > 0.0f || es_eff > 0.0f) {
                                    dw += (pc.m5_eta_fast * ef_eff + pc.m5_eta_slow * es_eff) * post_exc * (1.0f - w);
                                }
                            }
                            st.w_e[e] = std::clamp(w + dw, 0.0f, 1.0f);
                            w_sum += st.w_e[e];
                        }
                        if (w_sum > pc.m5_w_budget) {
                            float sc_f = pc.m5_w_budget / w_sum;
                            for (uint64_t e = e0; e < e1; ++e) {
                                if (g.edge_kind[e] == 8) st.w_e[e] *= sc_f;
                            }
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
            } else if (role >= 8 && role <= 11) {
                int b_idx = static_cast<int>(role) - 8;
                float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f;
                float ex = 0.0f, ey = 0.0f;
                int c_in = 0, c_b = 0, c_e = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                    else if (ek == 5 && iv != So02Intervention::CUT_A_TO_B) {
                        ex += st.a[j]; ey += st.r[j]; ++c_e;
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }
                if (c_e > 0) { ex /= c_e; ey /= c_e; }

                float bg_in_eff = bg_in, bg_m_eff = bg_m;
                if (iv == So02Intervention::CUT_BG_B_TO_REC_B) { bg_in_eff = 0.0f; bg_m_eff = 0.0f; }
                else if (iv == So02Intervention::STATIC_BG_B_GAIN) { bg_in_eff = local_tonic; bg_m_eff = 0.0f; }
                else if (iv == So02Intervention::PASSIVE_M_B_ONLY) { bg_in_eff = local_tonic; bg_m_eff = bg_m; }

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
                float m_dec = (role == 12) ? scfg.b_bg_m_decay : cfg.bg_m_decay;
                float m_rat = (role == 12) ? scfg.b_bg_m_rate  : 0.14f;
                float mn = std::clamp(m_dec * st.m[i] + m_rat * rm_eff, 0.0f, 1.0f);
                float act_exc = std::max(0.0f, amp - cfg.bg_fatigue_th);
                float vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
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
    st.step_count++;
    st.plastic_dose_accum += static_cast<double>(plast_dose_q.load(std::memory_order_relaxed)) * 1e-6;
    return ok.load(std::memory_order_relaxed);
}

static double max_state_diff(const So02P2State& a, const So02P2State& b) {
    double md = 0.0;
    auto chk = [&](const std::vector<float>& x, const std::vector<float>& y) {
        for (size_t i = 0; i < x.size(); ++i) {
            double d = std::abs(static_cast<double>(x[i]) - static_cast<double>(y[i]));
            if (d > md) md = d;
        }
    };
    chk(a.s.a, b.s.a); chk(a.s.r, b.s.r); chk(a.s.m, b.s.m); chk(a.s.q, b.s.q); chk(a.s.v, b.s.v);
    chk(a.s.e_fast, b.s.e_fast); chk(a.s.e_slow, b.s.e_slow);
    chk(a.s.p_coinc, b.s.p_coinc); chk(a.s.r_exc, b.s.r_exc);
    chk(a.s.w_e, b.s.w_e);
    return md;
}

} // namespace exp0012

int main() {
    using namespace exp0012;
    const uint32_t hw_threads = default_num_threads();
    const uint32_t steps = 2000;
    const uint64_t seed = 42ULL;
    const So02P2Config pc = so02_m5_default();

    std::cout << "=== SO-03 CPU PersistentPool vs Baseline parallel_for (M5) ===\n";
    std::cout << "hw_threads=" << hw_threads << " steps=" << steps << "\n\n";
    std::cout << std::left
              << std::setw(9)  << "N"
              << std::setw(12) << "Backend"
              << std::setw(8)  << "Threads"
              << std::setw(10) << "Wall(s)"
              << std::setw(12) << "Steps/s"
              << std::setw(11) << "ms/step"
              << std::setw(10) << "Speedup"
              << std::setw(13) << "MaxDiff"
              << std::setw(12) << "DoseDiff"
              << "RSS(MiB)\n";

    const uint32_t sizes[] = {16384, 65536, 262144};
    const uint32_t thread_sweep[] = {6, 12, 16, 18};

    for (uint32_t N : sizes) {
        uint32_t num_groups = std::max(1u, N / 65536u);
        So02Graph g = build_so02_graph(N, num_groups, seed, pc.base.b_angle_jitter);

        // Baseline run
        So02P2State ref_st;
        ref_st.init(g, pc, seed);
        double t0 = now_sec();
        bool ref_ok = true;
        for (uint32_t s = 0; s < steps; ++s) {
            if (s >= 10 && s <= 26) inject_so02_cue(g, ref_st.s, 1, s - 10, 1.0f);
            ref_ok &= step_so02_p2(g, ref_st, pc, hw_threads);
        }
        double base_dt = now_sec() - t0;
        double base_sps = steps / std::max(1e-9, base_dt);
        double base_ms = (base_dt * 1000.0) / steps;
        auto mem = query_memory();

        std::cout << std::left
                  << std::setw(9)  << N
                  << std::setw(12) << "baseline"
                  << std::setw(8)  << hw_threads
                  << std::setw(10) << std::fixed << std::setprecision(4) << base_dt
                  << std::setw(12) << std::fixed << std::setprecision(1) << base_sps
                  << std::setw(11) << std::fixed << std::setprecision(4) << base_ms
                  << std::setw(10) << "1.00x"
                  << std::setw(13) << (ref_ok ? "0 (ref)" : "FAIL")
                  << std::setw(12) << "0"
                  << std::fixed << std::setprecision(1) << (mem.current_rss_bytes / (1024.0 * 1024.0))
                  << "\n";

        // Pool sweep
        for (uint32_t T : thread_sweep) {
            PersistentPool pool(T, true);
            So02P2State st;
            st.init(g, pc, seed);

            // Warmup 4 steps? No, keep exact 2000 steps from init for exact numerical comparison
            double pt0 = now_sec();
            bool ok = true;
            for (uint32_t s = 0; s < steps; ++s) {
                if (s >= 10 && s <= 26) inject_so02_cue(g, st.s, 1, s - 10, 1.0f);
                ok &= step_so02_p2_pool(g, st, pc, pool);
            }
            double dt = now_sec() - pt0;
            double sps = steps / std::max(1e-9, dt);
            double ms = (dt * 1000.0) / steps;
            double speedup = base_dt / std::max(1e-9, dt);
            double md = max_state_diff(st, ref_st);
            double dd = std::abs(st.s.plastic_dose_accum - ref_st.s.plastic_dose_accum);
            auto pmem = query_memory();

            std::ostringstream md_ss, dd_ss, sp_ss;
            md_ss << std::scientific << std::setprecision(2) << md;
            dd_ss << std::scientific << std::setprecision(2) << dd;
            sp_ss << std::fixed << std::setprecision(2) << speedup << "x";

            std::cout << std::left
                      << std::setw(9)  << N
                      << std::setw(12) << "so03_pool"
                      << std::setw(8)  << T
                      << std::setw(10) << std::fixed << std::setprecision(4) << dt
                      << std::setw(12) << std::fixed << std::setprecision(1) << sps
                      << std::setw(11) << std::fixed << std::setprecision(4) << ms
                      << std::setw(10) << sp_ss.str()
                      << std::setw(13) << (ok ? md_ss.str() : "FAIL")
                      << std::setw(12) << dd_ss.str()
                      << std::fixed << std::setprecision(1) << (pmem.current_rss_bytes / (1024.0 * 1024.0))
                      << "\n";
        }
        std::cout << "\n";
    }
    return 0;
}
