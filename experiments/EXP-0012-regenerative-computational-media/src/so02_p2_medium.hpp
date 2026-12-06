#pragma once

#include "so02_medium.hpp"

#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <string>
#include <atomic>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-02 Phase 2 — Competing Local Consolidation Mechanisms
// Preserves frozen so02_medium.hpp (M1, commit 928f90d) strictly untouched!
//
// Two materially distinct local mechanisms to resolve the M1 stability-consolidation
// tradeoff (G4 offline utility + Cross-Regime reversal + clean H_none/H_shuf):
//   M4 (TwoStageTagCapture):
//     - Fast labile weight w_fast[e] (decays moderately, prevents Cold_NoExp lock-in
//       and enables fast Cross-Regime reversal).
//     - Local synaptic tag tag[e] (accumulates ONLY when pre-before-post 2-hop/1-hop
//       coincidence repeats; decays rapidly when unreinforced).
//     - Slow consolidated weight w_cons[e] (captures ONLY when tag[e] > tag_thresh;
//       decays very slowly; subjected to local heterosynaptic LTD when post fires
//       repeatedly without pre!).
//     - Effective synaptic weight = w_fast[e] + w_cons[e].
//   M5 (SynapticScaling / Homeostatic L1 Normalization):
//     - Single local weight w_e[e] with strict local per-node incoming L1 budget
//       (sum_e w_e <= w_budget) so new experienced transitions automatically displace
//       old ones and cold-start noise cannot saturate all incoming edges.
// ============================================================================

enum class So02P2Mode {
    M1_FROZEN_REF,
    M4_TWO_STAGE_TAG_CAPTURE,
    M5_SYNAPTIC_SCALING
};

struct So02P2Config {
    So02LawConfig base;
    So02P2Mode mode = So02P2Mode::M4_TWO_STAGE_TAG_CAPTURE;

    // --- M4: Local Two-Stage Synaptic Tagging & Capture ---
    float w_fast_decay     = 0.00028f; // Labile fast weight decays so Cold_NoExp never locks in
    float w_fast_max       = 0.65f;    // Labile cap (chains with BG_A in silence, decays in PASSIVE_ELAPSED)
    float eta_fast_p2      = 0.15f;    // 1-hop fast labile learning rate
    float eta_fast_ltd     = 0.085f;   // Fast heterosynaptic LTD on w_fast (enables clean Cross-Regime reversal)

    float tag_rate_1hop    = 0.065f;   // Local tag accumulation on 1-hop coincidence
    float tag_rate_2hop    = 0.14f;    // Local tag accumulation on 2-hop (e_slow) coincidence during chaining
    float tag_decay        = 0.0008f;  // Tag decays unless repeatedly replayed
    float tag_thresh       = 0.22f;    // Local capture threshold: ONLY repeated/replayed associations consolidate
    float eta_cons_capture = 0.045f;   // Slow consolidation capture rate when tag > tag_thresh
    float eta_cons_ltd     = 0.055f;   // Local LTD on w_cons when post fires repeatedly without pre (Cross-Regime reversal)
    float w_cons_decay     = 0.00004f; // Very slow consolidated weight decay
    float w_cons_max       = 0.85f;    // Consolidated cap

    // --- M5: Local Postsynaptic L1 Synaptic Scaling ---
    float m5_w_budget      = 0.85f;    // Strictly local per-node incoming L1 sum cap across the 3 ek==8 edges
    float m5_eta_fast      = 0.095f;   // 1-hop learning rate (cleanly locks intact NONE G3 + CrossRegime reversal)
    float m5_eta_slow      = 0.055f;   // 2-hop transitive consolidation rate
    float m5_w_decay       = 0.00032f; // Decays un-replayed weights in PASSIVE_ELAPSED / CUT_SILENCE
    float m5_efast_thresh  = 0.00f;    // Eligibility floor
    float sens_salience    = 1.00f;    // Unmodified SO-01/SO-02 sensory transduction (guaranteed G0 nuis == 0)
};

inline So02P2Config so02_m4_default() {
    So02P2Config c;
    c.base = so02_m1_default();
    c.mode = So02P2Mode::M4_TWO_STAGE_TAG_CAPTURE;
    c.base.w_init = 0.02f;
    c.base.w_drive_gain = 0.48f;
    c.base.endo_charge_rate = 0.0065f; // Natural ~140-step gap: clean receptive windows for intact NONE probes!
    c.base.e_fast_decay = 0.976f;
    c.base.e_slow_decay = 0.994f;
    c.base.e_slow_floor = 0.14f;
    return c;
}

inline So02P2Config so02_m5_default() {
    So02P2Config c;
    c.base = so02_m1_default();
    c.mode = So02P2Mode::M5_SYNAPTIC_SCALING;
    c.base.w_init = 0.02f;
    c.base.w_drive_gain = 0.48f;
    c.base.endo_charge_rate = 0.0065f;
    c.base.e_fast_decay = 0.976f;
    c.base.e_slow_decay = 0.994f;
    c.base.e_slow_floor = 0.14f;
    return c;
}

struct So02P2State {
    So02State s;               // Base state (w_e stores w_fast in M4, or single weight in M5/M1)
    std::vector<float> w_cons; // M4 consolidated slow weight on ek==8 edges
    std::vector<float> tag;    // M4 local synaptic consolidation tag on ek==8 edges

    void init(const So02Graph& g, const So02P2Config& cfg, uint64_t seed) {
        s.init(g, cfg.base, seed);
        w_cons.assign(g.src.size(), 0.0f);
        tag.assign(g.src.size(), 0.0f);
    }
};

// Fixed contiguous EventDetector (PI review fix: requires >= min_dur CONTIGUOUS qualifying steps,
// tracks recovery < 0.05, and classifies terminal open episodes separately!)
struct ContiguousEventDetector {
    double th_on = 0.22;
    double th_off = 0.08;
    double th_recov = 0.05;
    double th_margin = 0.12;
    uint32_t min_dur = 8;
    uint32_t max_dur_limit = 150;

    int cur_win = -1;
    uint32_t cur_start = 0;
    uint32_t cur_contig = 0;
    uint32_t cur_max_contig = 0;
    double cur_peak_a = 0.0;
    int cur_b_win = -1;
    double cur_peak_b = 0.0;
    uint32_t multi_win_steps = 0;
    uint32_t total_steps = 0;
    uint32_t latched_count = 0;
    uint32_t terminal_open = 0;
    std::vector<FunctionalEvent> events;

    void update(uint32_t t, const FastActSample& s) {
        total_steps++;
        for (int idx = static_cast<int>(events.size()) - 1; idx >= 0; --idx) {
            if (!events[idx].recovered && s.a[events[idx].winner] < th_recov) {
                events[idx].recovered = true;
            }
            if (events[idx].recovered) break;
        }

        int w1 = 0;
        for (int k = 1; k < 4; ++k) if (s.a[k] > s.a[w1]) w1 = k;
        double v1 = s.a[w1], v2 = 0.0;
        for (int k = 0; k < 4; ++k) if (k != w1 && s.a[k] > v2) v2 = s.a[k];
        if (v1 >= th_on && v2 >= th_on) multi_win_steps++;

        int bw1 = 0;
        for (int k = 1; k < 4; ++k) if (s.b[k] > s.b[bw1]) bw1 = k;
        double bv1 = s.b[bw1];

        if (cur_win < 0) {
            if (v1 >= th_on && (v1 - v2) >= th_margin) {
                cur_win = w1;
                cur_start = t;
                cur_contig = 1;
                cur_max_contig = 1;
                cur_peak_a = v1;
                cur_b_win = (bv1 >= 0.18) ? bw1 : -1;
                cur_peak_b = bv1;
            }
        } else {
            if (s.a[cur_win] >= th_off) {
                if (s.a[cur_win] >= th_on && (s.a[cur_win] - v2) >= th_margin * 0.5) {
                    cur_contig++;
                    cur_max_contig = std::max(cur_max_contig, cur_contig);
                } else {
                    cur_contig = 0; // Strictly contiguous requirement!
                }
                if (s.a[cur_win] > cur_peak_a) cur_peak_a = s.a[cur_win];
                if (bv1 > cur_peak_b) {
                    cur_peak_b = bv1;
                    if (bv1 >= 0.18) cur_b_win = bw1;
                }
            } else {
                uint32_t dur = t - cur_start;
                if (cur_max_contig >= min_dur) {
                    if (dur >= max_dur_limit) latched_count++;
                    events.push_back({cur_win, cur_start, t, cur_peak_a, cur_b_win, cur_peak_b, s.a[cur_win] < th_recov});
                }
                cur_win = -1; cur_contig = 0; cur_max_contig = 0;
                cur_peak_a = 0.0; cur_b_win = -1; cur_peak_b = 0.0;
            }
        }
    }

    void finalize(uint32_t t_end) {
        if (cur_win >= 0) {
            terminal_open++;
            if ((t_end - cur_start) >= max_dur_limit) latched_count++;
        }
    }
};

inline bool step_so02_p2(const So02Graph& g, So02P2State& p2, const So02P2Config& pc,
                         uint32_t num_threads, So02Intervention iv = So02Intervention::NONE,
                         uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if (pc.mode == So02P2Mode::M1_FROZEN_REF) {
        return step_so02(g, p2.s, pc.base, num_threads, iv, step_rng_seed, shuf_target_a, shuf_drive_mag);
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
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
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

                // Strictly local sensory-arrival endogenous gating (M5):
                // Active ONLY while external sensory activity (sa, sens_r, sens_m) > 0.04 on local ek==1 edges
                // (strictly 0.0 in silence!): pauses endogenous/plastic drive during cue arrival, and quenches
                // any pre-existing in-flight endogenous burst (u > 0.08 && coinc <= 0) while sa > 0.08.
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
                                    // 1-hop experienced/chained transition updates w_fast + builds tag
                                    dwf += pc.eta_fast_p2 * st.e_fast[j] * post_exc * (pc.w_fast_max - wf);
                                    dtg += pc.tag_rate_1hop * st.e_fast[j] * post_exc * (1.0f - tg);
                                } else if (es_eff > 0.0f) {
                                    // 2-hop transitive coincidence (e_slow > floor, e_fast decayed) builds tag strongly!
                                    dtg += pc.tag_rate_2hop * es_eff * post_exc * (1.0f - tg);
                                } else if (st.e_slow[j] < 0.08f) {
                                    // Truly uncorrelated pre: local heterosynaptic LTD on both w_fast and w_cons!
                                    dwf -= pc.eta_fast_ltd * post_exc * (wf - c.w_init);
                                    dwc -= pc.eta_cons_ltd * post_exc * wc;
                                    dtg -= 0.04f * post_exc * tg;
                                }
                            }
                            // Strictly local capture: ONLY repeated/replayed tagged synapses consolidate into w_cons!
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
                        // Strict local per-node postsynaptic L1 synaptic scaling (homeostatic budget!)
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

inline std::array<std::array<double, 4>, 4> extract_p2_total_w(const So02Graph& g, const So02P2State& p2, const So02P2Config& pc) {
    std::array<std::array<double, 4>, 4> w = {};
    uint64_t cnt[4][4] = {};
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] < 1 || g.role[i] > 4) continue;
        int dst = static_cast<int>(g.role[i]) - 1;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] != 8) continue;
            int src = static_cast<int>(g.role[g.src[e]]) - 1;
            if (src >= 0 && src < 4) {
                double wt = (pc.mode == So02P2Mode::M4_TWO_STAGE_TAG_CAPTURE)
                            ? (p2.s.w_e[e] + p2.w_cons[e]) : p2.s.w_e[e];
                w[src][dst] += wt;
                cnt[src][dst]++;
            }
        }
    }
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) if (cnt[a][b]) w[a][b] /= cnt[a][b];
    return w;
}

} // namespace exp0012
