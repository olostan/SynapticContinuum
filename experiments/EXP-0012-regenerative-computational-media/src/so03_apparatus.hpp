#pragma once

#include "so02_p2_medium.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-03 Phase 7A — Unified SO-03 Apparatus Header
// Preserves all SO-01/SO-02 files strictly untouched.
//
// Candidates:
//   - M5_REF        : Immutable SO-02 Phase 2 M5 reference (delegates to step_so02_p2)
//   - P1_MOD_STP    : A3_v2_strong (e_slow-gated STP + 3D modulation + BG_B adapt)
//   - P2_BG_ADAPT   : A4_v2_hiTh (thresholded slow rep_e + 3D modulation + BG_B adapt)
//   - P3_TWOPOOL_GEN: A5_v4_bal (Two-Pool STP rep_e -> x_stp + 3D mod + BG_B adapt)
//
// All P1/P2/P3 candidates have ZERO sens_gate and ZERO sens_ff_inh.
// ============================================================================

enum class So03Candidate {
    M5_REF,
    P1_MOD_STP,
    P2_BG_ADAPT,
    P3_TWOPOOL_GEN
};

inline const char* so03_candidate_name(So03Candidate c) {
    switch (c) {
        case So03Candidate::M5_REF:         return "M5_REF";
        case So03Candidate::P1_MOD_STP:     return "SO03_P1_ModSTP";
        case So03Candidate::P2_BG_ADAPT:    return "SO03_P2_BGAdapt";
        case So03Candidate::P3_TWOPOOL_GEN: return "SO03_P3_TwoPoolGen";
    }
    return "UNKNOWN";
}

struct So03Ablation {
    bool no_stp      = false;
    bool no_bore     = false;
    bool no_nov      = false;
    bool no_bg_adapt = false;
};

struct So03Config {
    So03Candidate candidate = So03Candidate::P2_BG_ADAPT;
    So03Ablation  ablation;
    So02P2Config  p2;

    // Mechanism switches (derived from candidate & ablation)
    bool use_rep_e       = false; // P2 slow rep_e transmission scaling, or P3 two-pool gate
    bool use_fast_stp    = false; // P1 e_slow-gated x_stp, or P3 two-pool x_stp
    bool two_pool_gate   = false; // P3: u_eff = U_stp * clamp((rep_e - rep_th)/rep_span, 0, 1)

    // --- Slow Reserve Pool / Edge Habituation rep_e[e] on ek==8 ---
    float rep_decay = 0.0018f;
    float rep_rate  = 0.014f;
    float rep_th    = 0.28f;
    float rep_span  = 0.14f;
    float rep_gain  = 2.00f; // Used in P2 direct slow-rep mode
    float x_min     = 0.20f;

    // --- Fast RRP x_stp[e] on ek==8 ---
    float tau_rec   = 320.0f;
    float U_stp     = 0.52f;
    float e_stp_th  = 0.15f;
    float th_pre    = 0.14f;

    // --- Local Novelty / Prediction-Error nu_nov[i] ---
    float kappa     = 0.80f;
    float g_nu      = 0.05f;
    float a_nu      = 0.65f;
    float g_sens    = 1.40f;

    // --- Local Boredom h_bore[i] ---
    float g_h       = 0.006f;
    float a_h       = 0.018f;
    float th_h      = 0.14f;
    float d_h       = 0.25f;

    // --- Local Modulation & Lateral Novelty Broadcast ---
    float c_h       = 0.28f;
    float c_nu      = 8.50f;
    float c_nbr_inh = 1.35f;
    float min_mod_suppress = 0.20f;

    // --- Plasticity Temperature & Novelty-Boosted Heterosynaptic LTD ---
    float c_eta_h_fast = 0.65f;
    float c_eta_h_slow = 0.00f;
    float c_eta_nu     = 1.00f;
    float eta_ltd_base = 0.008f;
    float eta_ltd_nov  = 0.110f;
    float e_ltd_th     = 0.10f;

    // --- Local Homeostatic BG_B Baseline Adaptation ---
    float bg_b_base_rate = 0.005f;
};

inline So03Config make_so03_config(So03Candidate cand, So03Ablation abl = So03Ablation{}) {
    So03Config c;
    c.candidate = cand;
    c.ablation  = abl;
    c.p2        = so02_m5_default();

    if (cand == So03Candidate::M5_REF) {
        return c;
    }

    c.p2.base.w_drive_gain = 0.58f;
    c.p2.m5_eta_fast = 0.092f;
    c.p2.m5_eta_slow = 0.060f;
    c.p2.m5_w_budget = 0.88f;
    c.p2.m5_w_decay  = 0.00032f;

    if (cand == So03Candidate::P1_MOD_STP) {
        // Exact A3_v2_strong
        c.use_rep_e     = false;
        c.use_fast_stp  = true;
        c.two_pool_gate = false;
        c.tau_rec       = 320.0f;
        c.U_stp         = 0.52f;
        c.e_stp_th      = 0.15f;
        c.eta_ltd_nov   = 0.110f;
        c.c_eta_h_fast  = 0.65f;
    } else if (cand == So03Candidate::P2_BG_ADAPT) {
        // Exact A4_v2_hiTh
        c.use_rep_e     = true;
        c.use_fast_stp  = false;
        c.two_pool_gate = false;
        c.rep_decay     = 0.0018f;
        c.rep_rate      = 0.014f;
        c.rep_th        = 0.28f;
        c.rep_gain      = 2.00f;
        c.eta_ltd_nov   = 0.110f;
        c.c_eta_h_fast  = 0.65f;
    } else if (cand == So03Candidate::P3_TWOPOOL_GEN) {
        // Exact A5_v4_bal
        c.use_rep_e     = true;
        c.use_fast_stp  = true;
        c.two_pool_gate = true;
        c.rep_decay     = 0.0015f;
        c.rep_rate      = 0.014f;
        c.rep_th        = 0.18f;
        c.rep_span      = 0.14f;
        c.tau_rec       = 320.0f;
        c.U_stp         = 0.65f;
        c.e_stp_th      = 0.15f;
        c.eta_ltd_nov   = 0.065f;
        c.c_eta_h_fast  = 0.70f;
    }
    return c;
}

struct So03State {
    So02P2State p2;
    std::vector<float> rep_e;
    std::vector<float> x_stp;
    std::vector<float> h_bore;
    std::vector<float> h_bore_n;
    std::vector<float> nu_nov;
    std::vector<float> nu_nov_n;
    std::vector<float> bg_b_base;
    std::vector<float> bg_b_base_n;

    void init(const So02Graph& g, const So03Config& cfg, uint64_t seed) {
        p2.init(g, cfg.p2, seed);
        rep_e.assign(g.src.size(), 0.0f);
        x_stp.assign(g.src.size(), 1.0f);
        h_bore.assign(g.N, 0.0f);
        h_bore_n.assign(g.N, 0.0f);
        nu_nov.assign(g.N, 0.0f);
        nu_nov_n.assign(g.N, 0.0f);
        bg_b_base.assign(g.N, 0.0f);
        bg_b_base_n.assign(g.N, 0.0f);
    }
};

inline double inject_so03_cue(const So02Graph& g, So03State& st, int branch, uint32_t t_rel, float amp_scale = 1.0f) {
    return inject_so02_cue(g, st.p2.s, branch, t_rel, amp_scale);
}

inline FastActSample sample_so03(const So02Graph& g, const So03State& st) {
    return sample_ab_means(g, st.p2.s);
}

inline std::array<std::array<double, 4>, 4> extract_so03_w(const So02Graph& g, const So03State& st, const So03Config& cfg) {
    return extract_p2_total_w(g, st.p2, cfg.p2);
}

inline bool step_so03(const So02Graph& g, So03State& fst, const So03Config& cfg_a,
                      PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                      uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if (cfg_a.candidate == So03Candidate::M5_REF) {
        return step_so02_p2(g, fst.p2, cfg_a.p2, pool.num_threads(), iv, step_rng_seed, shuf_target_a, shuf_drive_mag);
    }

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

    const bool stp_on      = !cfg_a.ablation.no_stp;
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
                        lat_inh += std::max(0.0f, st.a[j]);
                        nu_nbr_sum += fst.nu_nov[j];
                        ++c_lat;
                    } else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_x += st.a[j];
                        bg_m += st.m[j];
                        ++c_b;
                    } else if (ek == 8) {
                        if (iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                            float eff_w = st.w_e[e];
                            if (stp_on) {
                                if (cfg_a.use_fast_stp) {
                                    eff_w *= fst.x_stp[e];
                                } else if (cfg_a.use_rep_e) {
                                    float g_rep = std::max(cfg_a.x_min, 1.0f - cfg_a.rep_gain * std::max(0.0f, fst.rep_e[e] - cfg_a.rep_th));
                                    eff_w *= g_rep;
                                }
                            }
                            inter_drive += eff_w * st.e_fast[j];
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

                float eta_fast_eff = std::max(0.15f, 1.0f - cfg_a.c_eta_h_fast * h_cur) * (1.0f + cfg_a.c_eta_nu * nu_nov_n);
                float eta_slow_eff = std::max(0.25f, 1.0f - cfg_a.c_eta_h_slow * h_cur) * (1.0f + 0.5f * cfg_a.c_eta_nu * nu_nov_n);
                float eta_ltd = cfg_a.eta_ltd_base + cfg_a.eta_ltd_nov * nu_nov_n;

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
                fst.h_bore_n[i] = h_bore_n; fst.nu_nov_n[i] = nu_nov_n; fst.bg_b_base_n[i] = 0.0f;

                if (stp_on) {
                    for (uint64_t e = e0; e < e1; ++e) {
                        if (g.edge_kind[e] != 8) continue;
                        uint32_t j = g.src[e];
                        float re = fst.rep_e[e];
                        if (cfg_a.use_rep_e) {
                            float rep_fire = std::max(0.0f, st.a[j] - 0.18f);
                            re = std::clamp((1.0f - cfg_a.rep_decay) * re + cfg_a.rep_rate * st.w_e[e] * rep_fire, 0.0f, 1.0f);
                            fst.rep_e[e] = re;
                        }
                        if (cfg_a.use_fast_stp) {
                            float u_eff = cfg_a.two_pool_gate
                                ? cfg_a.U_stp * std::clamp((re - cfg_a.rep_th) / cfg_a.rep_span, 0.0f, 1.0f)
                                : cfg_a.U_stp;
                            float pre_fire = std::max(0.0f, st.a[j] - cfg_a.th_pre);
                            float es_gate = std::max(0.0f, st.e_slow[j] - cfg_a.e_stp_th);
                            float x = fst.x_stp[e];
                            fst.x_stp[e] = std::clamp(x + (1.0f - x) / cfg_a.tau_rec - u_eff * x * es_gate * pre_fire,
                                                      cfg_a.x_min, 1.0f);
                        }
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
                if (bg_adapt_on && cfg_a.bg_b_base_rate > 0.0f) {
                    base_bn = std::clamp((1.0f - cfg_a.bg_b_base_rate) * base_b + cfg_a.bg_b_base_rate * bg_m_eff, 0.0f, 1.0f);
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

// ============================================================================
// Zero-Oracle Track D: Active Predictive Foraging (4-State Sensory-Horizon World)
// ============================================================================
struct So03TrackDConfig {
    float th_act         = 0.18f;
    float margin_act     = 0.08f;
    uint32_t min_contig  = 5;
    uint32_t win_start   = 35;
    uint32_t win_end     = 160;
    uint32_t trial_steps = 165;
};

struct So03MotorPort {
    int pos = 0;
    int cand_k = -1;
    uint32_t cand_streak = 0;
    int first_move = -1;
    bool moved_to_w = false;
    bool harvested = false;
    int harvest_t = -1;
    uint32_t contact_t_rel = 0;
    bool in_contact = false;
    double sa_contact_energy = 0.0;

    void reset(int init_pos) {
        pos = init_pos; cand_k = -1; cand_streak = 0;
        first_move = -1; moved_to_w = false;
        harvested = false; harvest_t = -1;
        contact_t_rel = 0; in_contact = false;
        sa_contact_energy = 0.0;
    }

    // Zero-oracle motor port: depends ONLY on b[0..3] with constant (k* + 1) % 4 geometry.
    int update_motor(const std::array<double, 4>& b, const So03TrackDConfig& tc, bool actuator_connected) {
        if (!actuator_connected) return pos;
        int k1 = 0;
        for (int k = 1; k < 4; ++k) if (b[k] > b[k1]) k1 = k;
        double b1 = b[k1], b2 = 0.0;
        for (int k = 0; k < 4; ++k) if (k != k1 && b[k] > b2) b2 = b[k];
        if (b1 >= tc.th_act && (b1 - b2) >= tc.margin_act) {
            if (cand_k == k1) cand_streak++;
            else { cand_k = k1; cand_streak = 1; }
            if (cand_streak >= tc.min_contig) {
                int new_pos = (k1 + 1) % 4;
                if (new_pos != pos && first_move < 0) first_move = new_pos;
                pos = new_pos;
            }
        } else {
            cand_k = -1;
            cand_streak = 0;
        }
        return pos;
    }
};

struct So03TrackDArmRes {
    double harvest_rate = 0.0;
    double first_move_z = 0.0;
    double false_alarm_w = 0.0;
    double mean_lat_z = 0.0;
    double sa_energy = 0.0;
};

struct So03TrackDPairRes {
    So03TrackDArmRes intact, open_loop, sham_act, cut_a2b, cut_inter, passive, no_idle;
};

inline std::vector<std::vector<int>> make_yoked_zw_sham(const std::vector<std::vector<int>>& intact_pos, int Z, int W) {
    std::vector<std::vector<int>> sham_pos(intact_pos.size());
    for (size_t tr = 0; tr < intact_pos.size(); ++tr) {
        sham_pos[tr].resize(intact_pos[tr].size());
        for (size_t t = 0; t < intact_pos[tr].size(); ++t) {
            int raw_p = intact_pos[tr][t];
            sham_pos[tr][t] = (raw_p == Z) ? W : ((raw_p == W) ? Z : raw_p);
        }
    }
    return sham_pos;
}

inline bool run_track_d_pair(const So02Graph& g, const So03State& base, const So03Config& cfg,
                             PersistentPool& pool, const std::array<int, 4>& perm, uint64_t vb,
                             So03TrackDPairRes& out, int num_trials = 8) {
    const int X = perm[0], Y = perm[1], Z = perm[2], W = perm[3];
    const So03TrackDConfig tc;

    auto cue_n = [&](So03State& st, int br, uint32_t steps, uint64_t sb) -> bool {
        for (uint32_t t = 0; t < steps; ++t) {
            if (t <= 16) inject_so03_cue(g, st, br, t, 1.0f);
            if (!step_so03(g, st, cfg, pool, So02Intervention::NONE, sb + t)) return false;
        }
        return true;
    };

    So03State exp = base;
    uint64_t sc = vb;
    for (int rep = 0; rep < 3; ++rep) {
        if (!cue_n(exp, X, 105, sc)) return false; sc += 200;
        if (!cue_n(exp, Y, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!step_so03(g, exp, cfg, pool, So02Intervention::CUT_BG_TO_A, sc++)) return false;
        if (!cue_n(exp, Y, 105, sc)) return false; sc += 200;
        if (!cue_n(exp, Z, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!step_so03(g, exp, cfg, pool, So02Intervention::CUT_BG_TO_A, sc++)) return false;
        if (!cue_n(exp, W, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!step_so03(g, exp, cfg, pool, So02Intervention::CUT_BG_TO_A, sc++)) return false;
    }

    auto eval_arm = [&](uint32_t t_sil, So02Intervention sil_iv, So02Intervention trial_iv,
                        bool actuator_conn, const std::vector<std::vector<int>>* sham_pos,
                        uint64_t sb, So03TrackDArmRes& res, std::vector<std::vector<int>>* rec_pos) -> bool {
        So03State cur = exp;
        for (uint32_t t = 0; t < t_sil; ++t) {
            if (!step_so03(g, cur, cfg, pool, sil_iv, sb + t)) return false;
        }
        if (rec_pos) rec_pos->resize(num_trials);

        double harv = 0, fmz = 0, faw = 0, lat = 0, sa_e = 0;
        int harv_cnt = 0;
        for (int tr = 0; tr < num_trials; ++tr) {
            if (t_sil > 0 || tr > 0) {
                for (uint32_t w = 0; w < 220; ++w) {
                    auto sm = sample_so03(g, cur);
                    if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                    if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + 5000 + tr * 500 + w)) return false;
                }
            }
            So03State st = cur;
            So03MotorPort mp;
            mp.reset(X);
            if (rec_pos) (*rec_pos)[tr].resize(tc.trial_steps, X);

            for (uint32_t t = 0; t < tc.trial_steps; ++t) {
                int s_world = (t <= 16) ? X : ((t >= tc.win_start && t <= tc.win_end) ? Z : -1);
                if (sham_pos) {
                    mp.pos = (*sham_pos)[tr][t];
                    if (mp.pos != X && mp.first_move < 0) mp.first_move = mp.pos;
                }
                if (rec_pos) (*rec_pos)[tr][t] = mp.pos;

                if (mp.pos == W && mp.pos != X) mp.moved_to_w = true;
                if (s_world == X && mp.pos == X && t <= 16) {
                    inject_so03_cue(g, st, X, t, 1.0f);
                } else if (s_world == Z && mp.pos == Z) {
                    if (!mp.in_contact) { mp.in_contact = true; mp.contact_t_rel = 0; mp.harvested = true; mp.harvest_t = static_cast<int>(t); }
                    if (mp.contact_t_rel <= 16) {
                        mp.sa_contact_energy += inject_so03_cue(g, st, Z, mp.contact_t_rel, 1.0f);
                        mp.contact_t_rel++;
                    }
                }
                if (!step_so03(g, st, cfg, pool, trial_iv, sb + 10000 + tr * 500 + t)) return false;
                if (!sham_pos) {
                    auto sm = sample_so03(g, st);
                    mp.update_motor(sm.b, tc, actuator_conn);
                }
            }
            if (mp.harvested) { harv += 1.0; lat += mp.harvest_t; harv_cnt++; }
            if (mp.first_move == Z) fmz += 1.0;
            if (mp.moved_to_w) faw += 1.0;
            sa_e += mp.sa_contact_energy;

            for (uint32_t adv = 0; adv < 80; ++adv)
                if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + 20000 + tr * 500 + adv)) return false;
        }
        res.harvest_rate  = harv / num_trials;
        res.first_move_z  = fmz / num_trials;
        res.false_alarm_w = faw / num_trials;
        res.mean_lat_z    = harv_cnt ? (lat / harv_cnt) : 0.0;
        res.sa_energy     = sa_e / num_trials;
        return true;
    };

    std::vector<std::vector<int>> intact_pos;
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::NONE,       true,  nullptr, vb + 10000, out.intact,    &intact_pos)) return false;
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::NONE,       false, nullptr, vb + 20000, out.open_loop, nullptr))     return false;

    // Yoked SHAM_ACTUATOR: exact Z <-> W swap (identical switching rate & timing, zero causal coupling to Z)
    auto sham_pos = make_yoked_zw_sham(intact_pos, Z, W);
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::NONE,       true,  &sham_pos, vb + 30000, out.sham_act,  nullptr)) return false;
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::CUT_A_TO_B, true,  nullptr,   vb + 40000, out.cut_a2b,   nullptr)) return false;
    if (!eval_arm(3500, So02Intervention::CUT_INTER_A, So02Intervention::NONE,       true,  nullptr,   vb + 50000, out.cut_inter, nullptr)) return false;
    if (!eval_arm(3500, So02Intervention::CUT_BG_TO_A, So02Intervention::NONE,       true,  nullptr,   vb + 60000, out.passive,   nullptr)) return false;
    if (!eval_arm(0,    So02Intervention::NONE,        So02Intervention::NONE,       true,  nullptr,   vb + 70000, out.no_idle,   nullptr)) return false;
    return true;
}

} // namespace exp0012
