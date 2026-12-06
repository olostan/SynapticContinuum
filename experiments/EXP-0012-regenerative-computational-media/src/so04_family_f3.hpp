#pragma once

#include "so04_apparatus.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-04 — Family F3: Winnerless Competition & Heteroclinic Metastability
//   (M_F3_WLC_Heteroclinic)
//
// Genuinely distinct mathematical alternative to F12:
//   1. Weakly asymmetric ek==2 lateral inhibition (deterministic edge-level
//      asymmetry wlc_asym + slow homeostatic iSTDP stored in ext_edge[0][e])
//      breaking rigid 4-cycle symmetry into heteroclinic saddles.
//   2. Soft-saddle excitability (wlc_saddle_bias) + deterministic zero-mean
//      per-node threshold jitter (sigma_wlc) near a_i ~ 0, yielding
//      non-rigid logarithmic dwell times & input-redirectable transitions.
//   3. Local dendritic plateau cue buffer d_i (ext_node[0][i], 0 in silence)
//      decoupling sensory cue persistence from somatic refractoriness q_i.
//   4. Novelty-gated 1-hop fast plasticity (eta_fast_base + eta_fast_nov*nu_nov)
//      so 100% full-law G4 (NONE ITI) does not overwrite X->Y->Z during
//      spontaneous ITI bursts, while silent X->Y->Z slow replay stays 100%.
//   5. Timescale-separated bg_b_base_rate (~0.002) preserving G2 over ~200-step
//      H1 while adapting out 3500-step tonic drift in Track D.
//
// ZERO sens_gate, ZERO sens_ff_inh, ZERO global ek==8 STP!
// ============================================================================

struct So04F3Params {
    // 1. WLC asymmetric inhibition + iSTDP + soft-saddle noise
    float wlc_asym        = 0.28f;   // initial ek==2 edge asymmetry in [-asym, +asym]
    float eta_istdp       = 0.018f;  // slow iSTDP rate on ek==2
    float istdp_target    = 0.08f;   // target post activity for iSTDP
    float istdp_decay     = 0.001f;  // homeostatic pull toward initial asymmetry
    float w2_min          = 0.45f;
    float w2_max          = 1.85f;
    float wlc_saddle_bias = 0.032f;  // lowers effective threshold when rexc is charged & q low
    float sigma_wlc       = 0.024f;  // zero-mean saddle noise amplitude on drive

    // 2. Dendritic plateau cue buffer d_i (ext_node[0])
    float lam_d           = 0.94f;
    float eta_d           = 0.35f;
    float gam_d           = 0.25f;
    float g_d             = 0.55f;

    // 3. Mild saddle-yielding on non-cued rivals (endo_in only, NEVER plastic_in)
    float nov_yield_gain  = 0.0f;    // optional mild endo_in yielding on nu_nbr > 0 & coinc == 0

    // 4. Novelty-gated 1-hop fast plasticity (for 100% full-law G4)
    float eta_fast_base   = 0.12f;   // baseline fraction of m5_eta_fast in un-cued bursts
    float eta_fast_nov    = 1.40f;   // novelty boost when nu_nov_n is high
    float eta_slow_scale  = 1.00f;   // slow consolidation multiplier

    // 5. Timescale-separated BG_B adaptation
    float bg_b_base_rate  = 0.0020f;
};

inline const So04F3Params*& active_f3_params_ptr() {
    thread_local const So04F3Params* ptr = nullptr;
    return ptr;
}

struct ScopedF3Params {
    const So04F3Params* prev;
    explicit ScopedF3Params(const So04F3Params& p) : prev(active_f3_params_ptr()) {
        active_f3_params_ptr() = &p;
    }
    ~ScopedF3Params() { active_f3_params_ptr() = prev; }
    ScopedF3Params(const ScopedF3Params&) = delete;
    ScopedF3Params& operator=(const ScopedF3Params&) = delete;
};

inline float wlc_edge_init_asym(uint64_t e, float asym) {
    if (asym <= 0.0f) return 0.0f;
    uint64_t z = e + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    float u = static_cast<float>(z & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    return asym * (2.0f * u - 1.0f);
}

inline float wlc_node_noise(uint64_t seed, uint32_t i) {
    uint64_t z = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    float u1 = static_cast<float>(z & 0xFFFFu) / 65535.0f;
    float u2 = static_cast<float>((z >> 16) & 0xFFFFu) / 65535.0f;
    return u1 - u2; // zero-mean triangular in [-1, 1]
}

inline bool step_so04_f3(const So02Graph& g, So04State& fst4, const So04Config& cfg4,
                         PersistentPool& pool, So02Intervention iv,
                         uint64_t step_rng_seed, int shuf_target_a, float shuf_drive_mag) {
    static const So04F3Params kDefaultF3{};
    const So04F3Params& f3 = (active_f3_params_ptr() != nullptr) ? *active_f3_params_ptr() : kDefaultF3;

    if (fst4.ext_node.size() < 1 || fst4.ext_edge.size() < 1) return false;

    So03State& fst = fst4.s3;
    const So03Config& cfg_a = cfg4.s3;
    So02P2State& p2 = fst.p2;
    So02State& st = p2.s;
    const So02P2Config& pc = cfg_a.p2;
    const So02LawConfig& c = pc.base;
    const So01LawConfig& scfg = c.so01;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;
    const float local_tonic = scfg.b_local_tonic;
    const uint32_t N = g.N;
    const float cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    const float sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    const bool use_frust = (cfg.bg_phase_frust != 0.0f);

    const bool bore_on     = !cfg_a.ablation.no_bore;
    const bool nov_on      = !cfg_a.ablation.no_nov;
    const bool bg_adapt_on = !cfg_a.ablation.no_bg_adapt;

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

    std::vector<float>& d_buf = fst4.ext_node[0];
    std::vector<float>& w2_delta = fst4.ext_edge[0];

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
                fst.h_bore_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.bg_b_base_n[i] = 0.0f;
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
                        float w2 = std::clamp(1.0f + wlc_edge_init_asym(e, f3.wlc_asym) + w2_delta[e], f3.w2_min, f3.w2_max);
                        lat_inh += w2 * std::max(0.0f, st.a[j]);
                        nu_nbr_sum += fst.nu_nov[j];
                        ++c_lat;
                    } else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_x += st.a[j];
                        bg_m += st.m[j];
                        ++c_b;
                    } else if (ek == 8) {
                        if (iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                            // ZERO global ek==8 STP in F3!
                            inter_drive += st.w_e[e] * st.e_fast[j];
                        }
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
                if (c_b > 0) { bg_in /= c_b; bg_x /= c_b; bg_m /= c_b; }
                float nu_nbr = (nov_on && c_lat > 0) ? (nu_nbr_sum / c_lat) : 0.0f;

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
                else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
                coinc = (coinc > 0.20f) ? (pc.sens_salience * cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

                float nu_nov_n = 0.0f;
                if (nov_on) {
                    float delta_nov = std::max(0.0f, coinc - cfg_a.kappa * inter_drive);
                    nu_nov_n = std::clamp((1.0f - cfg_a.g_nu) * fst.nu_nov[i] + cfg_a.a_nu * delta_nov, 0.0f, 1.0f);
                }
                float h_bore_n = 0.0f;
                if (bore_on) {
                    float is_unnovel = (coinc <= 0.0f) ? 1.0f : 0.0f;
                    h_bore_n = std::clamp((1.0f - cfg_a.g_h) * fst.h_bore[i]
                                          + cfg_a.a_h * std::max(0.0f, st.a[i] - cfg_a.th_h) * is_unnovel
                                          - cfg_a.d_h * nu_nov_n, 0.0f, 1.0f);
                }

                float h_cur = bore_on ? fst.h_bore[i] : 0.0f;
                float bore_term = std::max(cfg_a.min_mod_suppress, 1.0f - cfg_a.c_h * h_cur);
                float mod_suppress = bore_term / (1.0f + cfg_a.c_nu * nu_nbr);
                float coinc_eff = coinc * (1.0f + cfg_a.g_sens * nu_nov_n);
                float nbr_inh_term = cfg_a.c_nbr_inh * nu_nbr;

                // Novelty-gated 1-hop fast plasticity (prevents NONE ITI overwrite in G4)
                float nov_gate_fast = f3.eta_fast_base + f3.eta_fast_nov * nu_nov_n;
                float eta_fast_eff = std::max(0.15f, 1.0f - cfg_a.c_eta_h_fast * h_cur) * nov_gate_fast;
                float eta_slow_eff = std::max(0.25f, 1.0f - cfg_a.c_eta_h_slow * h_cur) * f3.eta_slow_scale;
                float eta_ltd = cfg_a.eta_ltd_base + cfg_a.eta_ltd_nov * nu_nov_n;

                float bg_in_a = bg_in, bg_m_a = bg_m;
                if (iv == So02Intervention::CUT_BG_TO_A || iv == So02Intervention::CUT_BG_A_TO_REC_A) {
                    bg_in_a = 0.0f; bg_m_a = 0.0f; bg_x = 0.0f;
                }
                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);

                // Dendritic plateau cue buffer (0 in silence)
                float d_cur = d_buf[i];
                float d_n = std::clamp(f3.lam_d * d_cur + f3.eta_d * coinc - f3.gam_d * u * d_cur, 0.0f, 1.0f);
                d_buf[i] = d_n;
                float dend_in = f3.g_d * d_n * std::max(0.0f, 1.0f - 1.2f * fat_q);

                float rexc = st.r_exc[i];
                float endo_in = 0.0f;
                if (c.endo_bg_gain > 0.0f && bg_in_a > 0.05f && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float bg_gate = std::min(1.0f, bg_in_a / 0.45f);
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    float yield_endo = (f3.nov_yield_gain > 0.0f && coinc <= 0.0f)
                        ? 1.0f / (1.0f + f3.nov_yield_gain * nu_nbr)
                        : 1.0f;
                    endo_in = yield_endo * mod_suppress * ready * bg_gate * (c.endo_bg_gain * rexc * local_pos);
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

                // Soft-saddle excitability & deterministic saddle noise
                float wlc_noise = (f3.sigma_wlc > 0.0f) ? (f3.sigma_wlc * wlc_node_noise(step_rng_seed, i)) : 0.0f;
                float saddle_boost = f3.wlc_saddle_bias * rexc * ready * (1.0f - u);

                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc_eff + dend_in + endo_in + plastic_in + saddle_boost + wlc_noise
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
                fst.h_bore_n[i] = h_bore_n; fst.nu_nov_n[i] = nu_nov_n; fst.bg_b_base_n[i] = 0.0f;

                // Slow homeostatic iSTDP on ek==2 edges (shapes heteroclinic saddle asymmetry)
                if (f3.eta_istdp > 0.0f && iv != So02Intervention::FREEZE_PLASTICITY) {
                    for (uint64_t e = e0; e < e1; ++e) {
                        if (g.edge_kind[e] != 2) continue;
                        uint32_t j = g.src[e];
                        float pre_a = std::max(0.0f, st.a[j]);
                        float dw2 = f3.eta_istdp * (un - f3.istdp_target) * pre_a - f3.istdp_decay * w2_delta[e];
                        w2_delta[e] = std::clamp(w2_delta[e] + dw2, -0.55f, 0.85f);
                    }
                }

                if (iv != So02Intervention::FREEZE_PLASTICITY && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float post_exc = std::max(0.0f, un - c.post_plast_thresh);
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
                                dw += (eta_fast_eff * pc.m5_eta_fast * ef_eff + eta_slow_eff * pc.m5_eta_slow * es_eff)
                                      * post_exc * (1.0f - w);
                            } else if (eta_ltd > 0.0f && st.e_slow[j] < cfg_a.e_ltd_th) {
                                dw -= eta_ltd * post_exc * std::max(0.0f, w - c.w_init);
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
                fst.h_bore_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.bg_b_base_n[i] = 0.0f;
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

                float base_b = bg_adapt_on ? fst.bg_b_base[i] : 0.0f;
                float base_bn = base_b;
                if (bg_adapt_on && f3.bg_b_base_rate > 0.0f) {
                    base_bn = std::clamp((1.0f - f3.bg_b_base_rate) * base_b + f3.bg_b_base_rate * bg_m_eff, 0.0f, 1.0f);
                }

                float emag = (c_e > 0) ? std::hypot(ex, ey) : 0.0f;
                float p_new = (emag > c.b_pcoinc_em_th)
                    ? std::min(1.0f, st.p_coinc[i] + c.b_pcoinc_rate * (emag - c.b_pcoinc_em_th + 0.05f))
                    : (c.b_pcoinc_decay * st.p_coinc[i]);

                float ext_in = 0.0f;
                if (c_e > 0 && emag > 1e-4f) {
                    float bg_m_rel = std::max(0.0f, bg_m_eff - base_b);
                    float ctx_sig = bg_m_rel + scfg.b_ctx_amp_weight * std::max(0.0f, bg_in_eff - local_tonic);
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
                fst.h_bore_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.bg_b_base_n[i] = base_bn;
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
                fst.h_bore_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.bg_b_base_n[i] = 0.0f;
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
    fst.h_bore.swap(fst.h_bore_n); fst.nu_nov.swap(fst.nu_nov_n); fst.bg_b_base.swap(fst.bg_b_base_n);
    st.step_count++;
    st.plastic_dose_accum += static_cast<double>(plast_dose_q.load(std::memory_order_relaxed)) * 1e-6;
    return ok.load(std::memory_order_relaxed);
}

inline So04Config make_f3_so04_config(const So04F3Params& p, So03Ablation abl = So03Ablation{}) {
    So04Config c = make_so04_config(So04Family::SO04_METASTABLE_WLC, abl);
    c.s3.use_rep_e = false;
    c.s3.use_fast_stp = false;
    c.s3.bg_b_base_rate = p.bg_b_base_rate;
    c.ext_node_channels = 1;
    c.ext_edge_channels = 1;
    c.custom_step = step_so04_f3;
    return c;
}

} // namespace exp0012
