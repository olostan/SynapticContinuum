#pragma once

#include "so03_apparatus.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-04 — Hardened, Fail-Closed, Extensible Research Apparatus
// Preserves all SO-01/SO-02/SO-03 files strictly untouched.
//
// Portfolio references preserved:
//   - M5_REF            (bit-exact via step_so02_p2)
//   - SO03_P1_ModSTP    (A3_v2_strong)
//   - SO03_P2_BGAdapt   (A4_v2_hiTh)
//   - P2_NO_BG_ADAPT    (A4_v2_hiTh with ablation.no_bg_adapt = true)
//   - SO03_P3_TwoPoolGen(A5_v4_bal)
// Plus extensible enum/config/state hooks for SO-04 mechanism families.
// ============================================================================

enum class So04Family {
    M5_REF,
    SO03_P1_MOD_STP,
    SO03_P2_BG_ADAPT,
    P2_NO_BG_ADAPT,
    SO03_P3_TWOPOOL_GEN,
    SO04_F12_DUALCOMP,
    SO04_F12_QUIET,
    SO04_DUALCOMP_P2,
    SO04_METASTABLE_WLC,
    SO04_CUSTOM
};

inline const char* so04_family_name(So04Family f) {
    switch (f) {
        case So04Family::M5_REF:               return "M5_REF";
        case So04Family::SO03_P1_MOD_STP:      return "SO03_P1_ModSTP";
        case So04Family::SO03_P2_BG_ADAPT:     return "SO03_P2_BGAdapt";
        case So04Family::P2_NO_BG_ADAPT:       return "P2_NO_BG_ADAPT";
        case So04Family::SO03_P3_TWOPOOL_GEN:  return "SO03_P3_TwoPoolGen";
        case So04Family::SO04_F12_DUALCOMP:    return "SO04_F12_DualComp";
        case So04Family::SO04_F12_QUIET:       return "SO04_F12_Quiet";
        case So04Family::SO04_DUALCOMP_P2:     return "SO04_DualComp_P2";
        case So04Family::SO04_METASTABLE_WLC:  return "SO04_MetastableWLC";
        case So04Family::SO04_CUSTOM:          return "SO04_Custom";
    }
    return "UNKNOWN";
}

struct So04Ablation {
    bool no_dend     = false;
    bool no_vip      = false;
    bool no_nov_fast = false;
    bool no_bga      = false;
};

struct So04F12Params {
    bool  use_dend_plateau  = true;
    float lam_d             = 0.968f;
    float eta_d             = 0.320f;
    float gam_d             = 0.350f;
    float g_d               = 1.350f;
    bool  use_bimodal_q     = true;
    float q_recov_fast      = 0.055f;
    float q_recov_slow      = 0.018f;
    bool  use_vip_mismatch  = true;
    float alpha_p           = 0.85f;
    float g_vip             = 0.08f;
    float a_vip             = 0.85f;
    float c_vip_yield       = 6.00f;
    float c_vip_inh         = 0.35f;
    bool  use_nov_gate_fast = true;
    float eta_fast_base     = 0.00f;
    float eta_fast_nov      = 1.25f;
    float eta_slow_base     = 1.00f;
    float inter_slow_floor  = 0.02f;
    float inter_slow_th     = 0.08f;
    float kappa_nov         = 0.80f;
    float g_nu              = 0.06f;
    float a_nu              = 0.75f;
    float eta_ltd_base      = 0.005f;
    float eta_ltd_nov       = 0.060f;
    float e_ltd_th          = 0.10f;
    bool  use_bore          = true;
    float g_h               = 0.006f;
    float a_h               = 0.016f;
    float th_h              = 0.14f;
    float d_h               = 0.25f;
    float c_h               = 0.22f;
    float c_eta_h_fast      = 0.50f;
    bool  use_bg_adapt      = true;
    float bg_b_base_rate    = 0.0012f;
};

struct So04State;
struct So04Config;

using So04StepHook = bool (*)(const So02Graph& g, So04State& st, const So04Config& cfg,
                              PersistentPool& pool, So02Intervention iv,
                              uint64_t step_rng_seed, int shuf_target_a, float shuf_drive_mag);

struct So04Config {
    So04Family family = So04Family::SO03_P2_BG_ADAPT;
    So03Config s3;
    So04Ablation abl4;
    So04F12Params f12;

    // Extensible hooks for SO-04 mechanism families (Epoch 1+)
    uint32_t ext_node_channels = 0;
    uint32_t ext_edge_channels = 0;
    So04StepHook custom_step = nullptr;
};

inline So04Config make_so04_config(So04Family fam, So03Ablation abl = So03Ablation{},
                                   So04Ablation abl4 = So04Ablation{}) {
    So04Config c;
    c.family = fam;
    c.abl4 = abl4;
    switch (fam) {
        case So04Family::M5_REF:
            c.s3 = make_so03_config(So03Candidate::M5_REF, abl);
            break;
        case So04Family::SO03_P1_MOD_STP:
            c.s3 = make_so03_config(So03Candidate::P1_MOD_STP, abl);
            break;
        case So04Family::SO03_P2_BG_ADAPT:
            c.s3 = make_so03_config(So03Candidate::P2_BG_ADAPT, abl);
            break;
        case So04Family::P2_NO_BG_ADAPT: {
            So03Ablation a2 = abl;
            a2.no_bg_adapt = true;
            c.s3 = make_so03_config(So03Candidate::P2_BG_ADAPT, a2);
            break;
        }
        case So04Family::SO03_P3_TWOPOOL_GEN:
            c.s3 = make_so03_config(So03Candidate::P3_TWOPOOL_GEN, abl);
            break;
        case So04Family::SO04_F12_DUALCOMP:
        case So04Family::SO04_F12_QUIET: {
            c.s3 = make_so03_config(So03Candidate::P2_BG_ADAPT, abl);
            c.s3.p2 = so02_m5_default();
            c.s3.p2.base.w_drive_gain = 0.68f;
            c.s3.p2.m5_eta_fast = 0.095f;
            c.s3.p2.m5_eta_slow = 0.14f;
            c.s3.p2.m5_w_budget = 0.92f;
            c.s3.p2.m5_w_decay  = 0.00036f;
            if (fam == So04Family::SO04_F12_QUIET) {
                c.s3.p2.base.endo_charge_rate = 0.0052f;
            }
            c.f12.use_dend_plateau  = !abl4.no_dend;
            c.f12.use_vip_mismatch  = !abl4.no_vip;
            c.f12.use_nov_gate_fast = !abl4.no_nov_fast;
            c.f12.use_bg_adapt      = !abl4.no_bga;
            break;
        }
        case So04Family::SO04_DUALCOMP_P2: {
            c.s3 = make_so03_config(So03Candidate::P2_BG_ADAPT, abl);
            c.s3.p2 = so02_m5_default();
            c.s3.p2.base.w_drive_gain = 0.58f;
            c.s3.p2.m5_eta_fast = 0.092f;
            c.s3.p2.m5_eta_slow = 0.060f;
            c.s3.p2.m5_w_budget = 0.88f;
            c.s3.p2.m5_w_decay  = 0.00032f;
            c.s3.p2.base.endo_charge_rate = 0.0065f;
            c.f12.use_nov_gate_fast = false;
            c.f12.eta_ltd_base      = 0.008f;
            c.f12.eta_ltd_nov       = 0.110f;
            c.f12.lam_d             = 0.960f;
            c.f12.eta_d             = 0.320f;
            c.f12.gam_d             = 0.350f;
            c.f12.g_d               = 1.350f;
            c.f12.use_bimodal_q     = true;
            c.f12.use_dend_plateau  = !abl4.no_dend;
            c.f12.use_vip_mismatch  = !abl4.no_vip;
            c.f12.use_bg_adapt      = !abl4.no_bga;
            c.f12.bg_b_base_rate    = 0.0012f;
            break;
        }
        default:
            c.s3 = make_so03_config(So03Candidate::P2_BG_ADAPT, abl);
            break;
    }
    return c;
}

struct So04State {
    So03State s3;
    std::vector<float> d_dend, d_dend_n;
    std::vector<float> v_vip, v_vip_n;
    std::vector<std::vector<float>> ext_node;
    std::vector<std::vector<float>> ext_edge;

    void init(const So02Graph& g, const So04Config& cfg, uint64_t seed) {
        s3.init(g, cfg.s3, seed);
        d_dend.assign(g.N, 0.0f);  d_dend_n.assign(g.N, 0.0f);
        v_vip.assign(g.N, 0.0f);   v_vip_n.assign(g.N, 0.0f);
        ext_node.assign(cfg.ext_node_channels, std::vector<float>(g.N, 0.0f));
        ext_edge.assign(cfg.ext_edge_channels, std::vector<float>(g.src.size(), 0.0f));
    }
};

inline double inject_so04_cue(const So02Graph& g, So04State& st, int branch, uint32_t t_rel, float amp_scale = 1.0f) {
    return inject_so03_cue(g, st.s3, branch, t_rel, amp_scale);
}

inline FastActSample sample_so04(const So02Graph& g, const So04State& st) {
    return sample_so03(g, st.s3);
}

inline std::array<std::array<double, 4>, 4> extract_so04_w(const So02Graph& g, const So04State& st, const So04Config& cfg) {
    return extract_so03_w(g, st.s3, cfg.s3);
}

// Full-state isfinite check across ALL mutable node fields and ALL mutable edge fields
// in a single parallel_for barrier.
inline bool check_so04_state_finite(const So02Graph& g, const So04State& st, PersistentPool& pool) {
    const uint32_t N = g.N;
    const uint64_t E = g.src.size();
    const So02State& s = st.s3.p2.s;
    std::atomic<bool> ok{true};

    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            if (!std::isfinite(s.a[i]) || !std::isfinite(s.r[i]) || !std::isfinite(s.m[i]) ||
                !std::isfinite(s.q[i]) || !std::isfinite(s.v[i]) ||
                !std::isfinite(s.e_fast[i]) || !std::isfinite(s.e_slow[i]) ||
                !std::isfinite(s.p_coinc[i]) || !std::isfinite(s.s_slow[i]) ||
                !std::isfinite(s.r_exc[i]) || !std::isfinite(s.omega[i]) ||
                !std::isfinite(st.s3.h_bore[i]) || !std::isfinite(st.s3.nu_nov[i]) ||
                !std::isfinite(st.s3.bg_b_base[i]) || !std::isfinite(st.d_dend[i]) ||
                !std::isfinite(st.v_vip[i])) {
                lok = false;
                break;
            }
            for (const auto& ch : st.ext_node) {
                if (!std::isfinite(ch[i])) { lok = false; break; }
            }
            if (!lok) break;
        }
        if (lok && E > 0) {
            const uint64_t e_lo = (static_cast<uint64_t>(lo) * E) / N;
            const uint64_t e_hi = (static_cast<uint64_t>(hi) * E) / N;
            for (uint64_t e = e_lo; e < e_hi; ++e) {
                if (!std::isfinite(s.w_e[e]) || !std::isfinite(st.s3.p2.w_cons[e]) ||
                    !std::isfinite(st.s3.p2.tag[e]) || !std::isfinite(st.s3.rep_e[e]) ||
                    !std::isfinite(st.s3.x_stp[e])) {
                    lok = false;
                    break;
                }
                for (const auto& ch : st.ext_edge) {
                    if (!std::isfinite(ch[e])) { lok = false; break; }
                }
                if (!lok) break;
            }
        }
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });
    return ok.load(std::memory_order_relaxed);
}

inline bool step_so04_f12_integrated(const So02Graph& g, So04State& fst, const So04Config& cfg_so04,
                                     PersistentPool& pool, So02Intervention iv,
                                     uint64_t step_rng_seed, int shuf_target_a, float shuf_drive_mag) {
    So03State& s3 = fst.s3;
    So02P2State& p2 = s3.p2;
    So02State& st = p2.s;
    const So02P2Config& pc = cfg_so04.s3.p2;
    const So04F12Params& cfg_a = cfg_so04.f12;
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
                fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; s3.nu_nov_n[i] = 0.0f; s3.h_bore_n[i] = 0.0f; s3.bg_b_base_n[i] = 0.0f;
            } else if (role >= 1 && role <= 4) {
                int a_idx = static_cast<int>(role) - 1;
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
                float lat_inh = 0.0f, vip_nbr_sum = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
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
                        vip_nbr_sum += fst.v_vip[j];
                        ++c_lat;
                    } else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_x += st.a[j];
                        bg_m += st.m[j];
                        ++c_b;
                    } else if (ek == 8) {
                        if (iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                            inter_drive += st.w_e[e] * st.e_fast[j];
                        }
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
                if (c_b > 0) { bg_in /= c_b; bg_x /= c_b; bg_m /= c_b; }
                float vip_nbr = (cfg_a.use_vip_mismatch && c_lat > 0) ? (vip_nbr_sum / c_lat) : 0.0f;

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
                else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
                coinc = (coinc > 0.20f) ? (pc.sens_salience * cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];

                float delta_nov = std::max(0.0f, coinc - cfg_a.kappa_nov * inter_drive);
                float nu_nov_n = std::clamp((1.0f - cfg_a.g_nu) * s3.nu_nov[i] + cfg_a.a_nu * delta_nov, 0.0f, 1.0f);
                float h_bore_n = 0.0f;
                if (cfg_a.use_bore) {
                    float is_unnovel = (coinc <= 0.0f) ? 1.0f : 0.0f;
                    h_bore_n = std::clamp((1.0f - cfg_a.g_h) * s3.h_bore[i]
                                          + cfg_a.a_h * std::max(0.0f, u - cfg_a.th_h) * is_unnovel
                                          - cfg_a.d_h * nu_nov_n, 0.0f, 1.0f);
                }

                float v_vip_n = 0.0f;
                if (cfg_a.use_vip_mismatch) {
                    float delta_vip = std::max(0.0f, coinc - cfg_a.alpha_p * inter_drive) * std::max(0.0f, 1.0f - u);
                    v_vip_n = std::clamp((1.0f - cfg_a.g_vip) * fst.v_vip[i] + cfg_a.a_vip * delta_vip, 0.0f, 1.0f);
                }

                float d_n = 0.0f, d_drive = 0.0f;
                if (cfg_a.use_dend_plateau) {
                    float d_cur = fst.d_dend[i];
                    d_n = std::clamp(cfg_a.lam_d * d_cur + cfg_a.eta_d * coinc - cfg_a.gam_d * u * d_cur, 0.0f, 1.0f);
                    d_drive = cfg_a.g_d * d_cur * std::max(0.0f, 1.0f - 0.5f * fat_q);
                }

                float h_cur = cfg_a.use_bore ? s3.h_bore[i] : 0.0f;
                float bore_mod = std::max(0.25f, 1.0f - cfg_a.c_h * h_cur);
                float rival_yield = (cfg_a.use_vip_mismatch && coinc <= 0.0f) ? (1.0f / (1.0f + cfg_a.c_vip_yield * vip_nbr)) : 1.0f;
                float vip_inh_term = (cfg_a.use_vip_mismatch && coinc <= 0.0f) ? (cfg_a.c_vip_inh * vip_nbr) : 0.0f;

                float bg_in_a = bg_in, bg_m_a = bg_m;
                if (iv == So02Intervention::CUT_BG_TO_A || iv == So02Intervention::CUT_BG_A_TO_REC_A) {
                    bg_in_a = 0.0f; bg_m_a = 0.0f; bg_x = 0.0f;
                }
                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);

                float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);

                float rexc = st.r_exc[i];
                float endo_in = 0.0f;
                if (c.endo_bg_gain > 0.0f && bg_in_a > 0.05f && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float bg_gate = std::min(1.0f, bg_in_a / 0.45f);
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    endo_in = bore_mod * rival_yield * ready * bg_gate * (c.endo_bg_gain * rexc * local_pos);
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_disch_decay * rexc;
                else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
                else if (bg_in_a > 0.05f && c.endo_bg_gain > 0.0f) {
                    rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in_a * ready * (1.0f - rexc));
                }

                float bg_gate_p = (bg_in_a > 0.05f) ? std::min(1.0f, bg_in_a / 0.45f) : 0.0f;
                float plastic_in = bore_mod * ready * bg_gate_p * c.w_drive_gain * inter_drive;
                if (iv == So02Intervention::SHUFFLE_INTER_A && shuf_target_a == a_idx) {
                    plastic_in = bore_mod * ready * bg_gate_p * shuf_drive_mag;
                }
                local_pdose += plastic_in;

                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float rec_intra_gain = (cfg.rec_gain + 0.70f * mod_g + bg_eff) * rival_yield;
                float drive = jit * (coinc + d_drive + endo_in + plastic_in
                                     + rec_intra_gain * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term - vip_inh_term);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                float q_recov = cfg_a.use_bimodal_q
                    ? ((jit > 1.0f) ? cfg_a.q_recov_fast : cfg_a.q_recov_slow)
                    : c.a_fatigue_recov;
                float qn = std::clamp((1.0f - q_recov) * fat_q + c.a_fatigue_rate * f_in, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_thresh);
                float efn = std::clamp(c.e_fast_decay * st.e_fast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * st.e_slow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);

                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = efn; st.e_slow_n[i] = esn; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = rexc_n;
                fst.d_dend_n[i] = d_n; fst.v_vip_n[i] = v_vip_n; s3.nu_nov_n[i] = nu_nov_n; s3.h_bore_n[i] = h_bore_n; s3.bg_b_base_n[i] = 0.0f;

                if (iv != So02Intervention::FREEZE_PLASTICITY && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float bore_eta = std::max(0.25f, 1.0f - cfg_a.c_eta_h_fast * h_cur);
                    float eta_fast_eff = cfg_a.use_nov_gate_fast
                        ? (pc.m5_eta_fast * (cfg_a.eta_fast_base + cfg_a.eta_fast_nov * nu_nov_n) * bore_eta)
                        : (pc.m5_eta_fast * bore_eta);
                    float inter_gate = cfg_a.use_nov_gate_fast
                        ? std::clamp((inter_drive - cfg_a.inter_slow_floor) / std::max(1e-4f, cfg_a.inter_slow_th - cfg_a.inter_slow_floor), 0.0f, 1.0f)
                        : 1.0f;
                    float eta_slow_eff = pc.m5_eta_slow * (cfg_a.eta_slow_base * inter_gate + 0.4f * nu_nov_n);
                    float eta_ltd = cfg_a.eta_ltd_base + cfg_a.eta_ltd_nov * nu_nov_n;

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
                                dw += (eta_fast_eff * ef_eff + eta_slow_eff * es_eff) * post_exc * (1.0f - w);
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
                fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; s3.nu_nov_n[i] = 0.0f; s3.h_bore_n[i] = 0.0f; s3.bg_b_base_n[i] = 0.0f;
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

                float base_b = cfg_a.use_bg_adapt ? s3.bg_b_base[i] : 0.0f;
                float base_bn = base_b;
                if (cfg_a.use_bg_adapt && cfg_a.bg_b_base_rate > 0.0f) {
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
                fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; s3.nu_nov_n[i] = 0.0f; s3.h_bore_n[i] = 0.0f; s3.bg_b_base_n[i] = base_bn;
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
                fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; s3.nu_nov_n[i] = 0.0f; s3.h_bore_n[i] = 0.0f; s3.bg_b_base_n[i] = 0.0f;
            }
            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i])) lok = false;
        }
        plast_dose_q.fetch_add(static_cast<uint64_t>(local_pdose * 1e6), std::memory_order_relaxed);
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });

    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    st.e_fast.swap(st.e_fast_n); st.e_slow.swap(st.e_slow_n);
    st.p_coinc.swap(st.p_coinc_n); st.s_slow.swap(st.s_slow_n); st.r_exc.swap(st.r_exc_n);
    fst.d_dend.swap(fst.d_dend_n); fst.v_vip.swap(fst.v_vip_n);
    s3.nu_nov.swap(s3.nu_nov_n); s3.h_bore.swap(s3.h_bore_n); s3.bg_b_base.swap(s3.bg_b_base_n);
    st.step_count++;
    st.plastic_dose_accum += static_cast<double>(plast_dose_q.load(std::memory_order_relaxed)) * 1e-6;
    return ok.load(std::memory_order_relaxed);
}

inline bool step_so04(const So02Graph& g, So04State& st, const So04Config& cfg,
                      PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                      uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if (st.s3.p2.s.step_count == 0 && !check_so04_state_finite(g, st, pool)) return false;
    bool step_ok = false;
    if (cfg.custom_step != nullptr) {
        step_ok = cfg.custom_step(g, st, cfg, pool, iv, step_rng_seed, shuf_target_a, shuf_drive_mag);
    } else if (cfg.family == So04Family::SO04_F12_DUALCOMP ||
               cfg.family == So04Family::SO04_F12_QUIET ||
               cfg.family == So04Family::SO04_DUALCOMP_P2) {
        step_ok = step_so04_f12_integrated(g, st, cfg, pool, iv, step_rng_seed, shuf_target_a, shuf_drive_mag);
    } else {
        step_ok = step_so03(g, st.s3, cfg.s3, pool, iv, step_rng_seed, shuf_target_a, shuf_drive_mag);
    }
    if (!step_ok) return false;
    return check_so04_state_finite(g, st, pool);
}

inline bool safe_step_so04(const So02Graph& g, So04State& st, const So04Config& cfg,
                           PersistentPool& pool, Watchdog& wd, uint32_t t,
                           So02Intervention iv = So02Intervention::NONE,
                           uint64_t step_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so04(g, st, cfg, pool, iv, step_seed, shuf_target_a, shuf_drive_mag);
}

inline bool cue_so04(const So02Graph& g, So04State& st, const So04Config& cfg,
                     PersistentPool& pool, Watchdog& wd, int branch, uint32_t steps,
                     uint64_t seed_base, float amp_scale = 1.0f,
                     So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so04_cue(g, st, branch, t, amp_scale);
        if (!safe_step_so04(g, st, cfg, pool, wd, t, iv, seed_base + t)) return false;
    }
    return true;
}

template <typename FnPerStep>
inline bool run_silent_audited(const So02Graph& g, So04State& st, const So04Config& cfg,
                               PersistentPool& pool, Watchdog& wd, uint32_t t_steps,
                               So02Intervention iv, uint64_t seed_base, bool& sw_ok_out,
                               FnPerStep&& on_step) {
    const uint64_t sw0 = st.s3.p2.s.sensory_writes;
    const uint64_t cw0 = st.s3.p2.s.ctx_writes;
    for (uint32_t t = 0; t < t_steps; ++t) {
        if (!safe_step_so04(g, st, cfg, pool, wd, t, iv, seed_base + t)) return false;
        on_step(t, st);
    }
    if (st.s3.p2.s.sensory_writes != sw0 || st.s3.p2.s.ctx_writes != cw0) {
        sw_ok_out = false;
        return false;
    }
    return true;
}

// ============================================================================
// Single Continuous Event Detector & Rich Dynamical Diversity Metrics
// Never truncates boundary-spanning episodes when binning into windows.
// ============================================================================

struct So04RichSummary {
    bool executed = false;
    int ev = 0;
    int e_early = 0, e_mid = 0, e_late = 0;
    int latched_count = 0;
    int terminal_open = 0;
    int unrecovered_count = 0;
    int boundary_spanning_count = 0;
    double H_visit = 0.0;
    double H_trans = 0.0;
    double self_repeat_rate = 0.0;
    double two_cycle_rate = 0.0;
    double repeat_rate = 0.0;
    double D_dir = 0.0;
    double dwell_mean = 0.0;
    double dwell_sd = 0.0;
    double gap_mean = 0.0;
    double gap_sd = 0.0;
    double b_rec_rate = 0.0;
};

struct So04ContinuousDetector {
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
    bool terminal_latched = false;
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
                    cur_contig = 0;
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
            if ((t_end - cur_start) >= max_dur_limit) {
                latched_count++;
                terminal_latched = true;
            }
        }
    }

    static void compute_mean_sd(const std::vector<double>& vals, double& mean_out, double& sd_out) {
        if (vals.empty()) { mean_out = 0.0; sd_out = 0.0; return; }
        double s = 0.0;
        for (double v : vals) s += v;
        double m = s / vals.size();
        double sq = 0.0;
        for (double v : vals) { double d = v - m; sq += d * d; }
        mean_out = m;
        sd_out = std::sqrt(sq / vals.size());
    }

    So04RichSummary summarize_range(uint32_t w_start, uint32_t w_end,
                                    const std::array<int, 4>& fwd_next,
                                    bool include_terminal_open = true) const {
        So04RichSummary s;
        s.executed = true;
        if (w_end <= w_start) return s;

        uint32_t span = w_end - w_start;
        uint32_t t1 = w_start + span / 3;
        uint32_t t2 = w_start + (2 * span) / 3;

        std::vector<const FunctionalEvent*> win_ev;
        for (const auto& ev : events) {
            if (ev.t_start < w_end && ev.t_end > w_end) s.boundary_spanning_count++;
            if (ev.t_start >= w_start && ev.t_start < w_end) {
                win_ev.push_back(&ev);
            }
        }
        if (include_terminal_open) {
            s.terminal_open = static_cast<int>(terminal_open);
        }

        s.ev = static_cast<int>(win_ev.size());
        int counts[4] = {0, 0, 0, 0};
        int b_ev = 0;
        std::vector<double> dwells, gaps;
        dwells.reserve(win_ev.size());

        for (size_t i = 0; i < win_ev.size(); ++i) {
            const auto* ev = win_ev[i];
            counts[ev->winner]++;
            if (ev->t_start < t1) s.e_early++;
            else if (ev->t_start < t2) s.e_mid++;
            else s.e_late++;
            if (ev->b_winner >= 0) b_ev++;
            if (!ev->recovered) s.unrecovered_count++;
            uint32_t dur = (ev->t_end > ev->t_start) ? (ev->t_end - ev->t_start) : 0;
            if (dur >= max_dur_limit) s.latched_count++;
            dwells.push_back(static_cast<double>(dur));
            if (i > 0) {
                const auto* prev = win_ev[i - 1];
                double g_val = (ev->t_start >= prev->t_end) ? static_cast<double>(ev->t_start - prev->t_end) : 0.0;
                gaps.push_back(g_val);
            }
        }
        if (include_terminal_open && terminal_latched) s.latched_count++;

        compute_mean_sd(dwells, s.dwell_mean, s.dwell_sd);
        compute_mean_sd(gaps, s.gap_mean, s.gap_sd);

        if (s.ev > 0) {
            s.b_rec_rate = static_cast<double>(b_ev) / s.ev;
            for (int k = 0; k < 4; ++k) {
                if (counts[k] > 0) {
                    double p = static_cast<double>(counts[k]) / s.ev;
                    s.H_visit -= p * std::log2(p);
                }
            }
        }

        int n_tr = s.ev - 1;
        if (n_tr > 0) {
            std::array<int, 4> rev_next = {};
            for (int k = 0; k < 4; ++k) rev_next[fwd_next[k]] = k;
            int trans[4][4] = {};
            int row_sum[4] = {0, 0, 0, 0};
            int fwd_c = 0, rev_c = 0, self_c = 0, two_c = 0, rep_any_c = 0;

            for (size_t i = 1; i < win_ev.size(); ++i) {
                int a = win_ev[i - 1]->winner;
                int b = win_ev[i]->winner;
                trans[a][b]++;
                row_sum[a]++;
                if (b == fwd_next[a]) fwd_c++;
                else if (b == rev_next[a]) rev_c++;
                bool is_self = (a == b);
                bool is_two = (i >= 2 && win_ev[i]->winner == win_ev[i - 2]->winner && !is_self);
                if (is_self) self_c++;
                if (is_two) two_c++;
                if (is_self || is_two) rep_any_c++;
            }
            s.D_dir = static_cast<double>(fwd_c - rev_c) / n_tr;
            s.self_repeat_rate = static_cast<double>(self_c) / n_tr;
            s.two_cycle_rate = static_cast<double>(two_c) / n_tr;
            s.repeat_rate = static_cast<double>(rep_any_c) / n_tr;

            double h_tr = 0.0;
            for (int a = 0; a < 4; ++a) {
                if (row_sum[a] == 0) continue;
                double p_a = static_cast<double>(row_sum[a]) / n_tr;
                double h_cond = 0.0;
                for (int b = 0; b < 4; ++b) {
                    if (trans[a][b] > 0) {
                        double p_ba = static_cast<double>(trans[a][b]) / row_sum[a];
                        h_cond -= p_ba * std::log2(p_ba);
                    }
                }
                h_tr += p_a * h_cond;
            }
            s.H_trans = h_tr;
        }
        return s;
    }

    So04RichSummary summarize_all(const std::array<int, 4>& fwd_next) const {
        return summarize_range(0, total_steps, fwd_next, true);
    }

    std::vector<So04RichSummary> bin_windows(uint32_t window_size, const std::array<int, 4>& fwd_next) const {
        std::vector<So04RichSummary> out;
        if (window_size == 0) return out;
        uint32_t n_win = (total_steps + window_size - 1) / window_size;
        out.reserve(n_win);
        for (uint32_t w = 0; w < n_win; ++w) {
            uint32_t ws = w * window_size;
            uint32_t we = std::min(total_steps, ws + window_size);
            out.push_back(summarize_range(ws, we, fwd_next, (w + 1 == n_win)));
        }
        return out;
    }
};

// ============================================================================
// G1 Audit (with preexisting transient vs post-transient recruitment audit)
// ============================================================================

struct So04G1Res {
    bool executed = false;
    So04RichSummary cold, seeded, cut_bg, rescue_bg;
    int rescue_ev_before = 0;
    int rescue_ev_after = 0;
    bool rescue_ok = false;
    bool cut_a2b_executed = false;
    double cut_a2b_max_b = 0.0;
    double cut_a2b_transient_b = 0.0;
    double cut_a2b_post_transient_b = 0.0;
    bool sw_ok = true;
};

inline bool run_so04_g1(const So02Graph& g, const So04State& base, const So04Config& cfg,
                        PersistentPool& pool, Watchdog& wd, uint64_t seed,
                        bool full_g1_12k, So04G1Res& out) {
    out = So04G1Res{};
    const uint32_t t_g1 = full_g1_12k ? 12000 : 6000;
    const std::array<int, 4> cfwd = {1, 2, 3, 0};

    auto run_g1_arm = [&](uint32_t t_sil, bool seeded, So02Intervention iv, bool rescue_mode,
                          uint64_t sb, So04RichSummary& ts, double* max_b,
                          double* trans_b, double* post_b) -> bool {
        So04State st = base;
        if (seeded) {
            if (!cue_so04(g, st, cfg, pool, wd, 0, 80, sb)) return false;
        }
        So04ContinuousDetector det;
        bool ok_sw = run_silent_audited(g, st, cfg, pool, wd, t_sil,
                                        rescue_mode ? So02Intervention::NONE : iv,
                                        sb + 1000, out.sw_ok,
                                        [&](uint32_t, const So04State&) {});
        if (!rescue_mode) {
            if (!ok_sw) return false;
        }
        // Re-run cleanly if rescue_mode needs per-step intervention switching:
        if (rescue_mode) {
            st = base;
            if (seeded) {
                if (!cue_so04(g, st, cfg, pool, wd, 0, 80, sb)) return false;
            }
            const uint64_t sw0 = st.s3.p2.s.sensory_writes;
            const uint64_t cw0 = st.s3.p2.s.ctx_writes;
            for (uint32_t t = 0; t < t_sil; ++t) {
                So02Intervention step_iv = (t < 1500) ? So02Intervention::CUT_BG_TO_A : So02Intervention::NONE;
                if (!safe_step_so04(g, st, cfg, pool, wd, t, step_iv, sb + 1000 + t)) return false;
                auto sm = sample_so04(g, st);
                det.update(t, sm);
            }
            if (st.s3.p2.s.sensory_writes != sw0 || st.s3.p2.s.ctx_writes != cw0) {
                out.sw_ok = false;
                return false;
            }
        } else {
            // Replay detector over the silent run via a single pass
            st = base;
            if (seeded) {
                if (!cue_so04(g, st, cfg, pool, wd, 0, 80, sb)) return false;
            }
            if (!run_silent_audited(g, st, cfg, pool, wd, t_sil, iv, sb + 1000, out.sw_ok,
                                    [&](uint32_t t, const So04State& cur) {
                                        auto sm = sample_so04(g, cur);
                                        det.update(t, sm);
                                        double bmx = 0.0;
                                        for (int k = 0; k < 4; ++k) bmx = std::max(bmx, sm.b[k]);
                                        if (max_b) *max_b = std::max(*max_b, bmx);
                                        if (trans_b && t < 120) *trans_b = std::max(*trans_b, bmx);
                                        if (post_b && t >= 120) *post_b = std::max(*post_b, bmx);
                                    })) {
                return false;
            }
        }
        det.finalize(t_sil);
        ts = det.summarize_all(cfwd);
        if (rescue_mode) {
            int ev_b = 0, ev_a = 0;
            for (const auto& ev : det.events) {
                if (ev.t_start < 1500) ev_b++;
                else ev_a++;
            }
            out.rescue_ev_before = ev_b;
            out.rescue_ev_after = ev_a;
            out.rescue_ok = (ev_b == 0 && ev_a > 0);
        }
        return true;
    };

    // Note: avoid double execution on non-rescue arms by running directly with detector
    auto run_g1_direct = [&](uint32_t t_sil, bool seeded, So02Intervention iv, bool rescue_mode,
                             uint64_t sb, So04RichSummary& ts, double* max_b,
                             double* trans_b, double* post_b) -> bool {
        So04State st = base;
        if (seeded) {
            if (!cue_so04(g, st, cfg, pool, wd, 0, 80, sb)) return false;
        }
        const uint64_t sw0 = st.s3.p2.s.sensory_writes;
        const uint64_t cw0 = st.s3.p2.s.ctx_writes;
        So04ContinuousDetector det;
        for (uint32_t t = 0; t < t_sil; ++t) {
            So02Intervention step_iv = rescue_mode ? ((t < 1500) ? So02Intervention::CUT_BG_TO_A : So02Intervention::NONE) : iv;
            if (!safe_step_so04(g, st, cfg, pool, wd, t, step_iv, sb + 1000 + t)) return false;
            auto sm = sample_so04(g, st);
            det.update(t, sm);
            double bmx = 0.0;
            for (int k = 0; k < 4; ++k) bmx = std::max(bmx, sm.b[k]);
            if (max_b) *max_b = std::max(*max_b, bmx);
            if (trans_b && t < 120) *trans_b = std::max(*trans_b, bmx);
            if (post_b && t >= 120) *post_b = std::max(*post_b, bmx);
        }
        if (st.s3.p2.s.sensory_writes != sw0 || st.s3.p2.s.ctx_writes != cw0) {
            out.sw_ok = false;
            return false;
        }
        det.finalize(t_sil);
        ts = det.summarize_all(cfwd);
        if (rescue_mode) {
            int ev_b = 0, ev_a = 0;
            for (const auto& ev : det.events) {
                if (ev.t_start < 1500) ev_b++;
                else ev_a++;
            }
            out.rescue_ev_before = ev_b;
            out.rescue_ev_after = ev_a;
            out.rescue_ok = (ev_b == 0 && ev_a > 0);
        }
        return true;
    };
    (void)run_g1_arm;

    if (!run_g1_direct(t_g1, false, So02Intervention::NONE, false, seed + 20000, out.cold, nullptr, nullptr, nullptr)) return false;
    if (!run_g1_direct(t_g1, true,  So02Intervention::NONE, false, seed + 30000, out.seeded, nullptr, nullptr, nullptr)) return false;
    if (full_g1_12k) {
        if (!run_g1_direct(4000, true, So02Intervention::CUT_BG_TO_A, false, seed + 40000, out.cut_bg, nullptr, nullptr, nullptr)) return false;
        if (!run_g1_direct(4000, true, So02Intervention::NONE,        true,  seed + 50000, out.rescue_bg, nullptr, nullptr, nullptr)) return false;
        So04RichSummary dum;
        if (!run_g1_direct(4000, true, So02Intervention::CUT_A_TO_B, false, seed + 60000, dum,
                           &out.cut_a2b_max_b, &out.cut_a2b_transient_b, &out.cut_a2b_post_transient_b)) return false;
        out.cut_a2b_executed = true;
    }
    out.executed = true;
    return true;
}

// ============================================================================
// True Endogenous History-Conditioned Factorial G2 & Matched-Dose Pulse
// ============================================================================

struct So04G2FactorialRes {
    bool executed = false;
    double intact_ctx_diff = 0.0;
    double cut_bgb_ctx_diff = 0.0;
    double rx_ea_diff = 0.0;
    double bgb_m_H0 = 0.0;
    double bgb_m_H1 = 0.0;
    double cut_a2b = 0.0;
    double shuf_e = 0.0;
    double max_delivered_ea_diff = 0.0;
    bool zero_artificial_boost = true;
};

struct So04G2PulseRes {
    bool executed = false;
    double tf_slow = 0.0, tf_fast = 0.0;
    double lin_slow = 0.0, lin_fast = 0.0;
    double nl1_slow = 0.0, nl1_fast = 0.0;
    double dose_slow = 0.0, dose_fast = 0.0, dose_ratio = 0.0;
    bool dose_matched_ok = false;
};

inline double mean_role_m(const So02Graph& g, const So04State& st, uint8_t role) {
    double sum = 0.0;
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == role) { sum += st.s3.p2.s.m[i]; cnt++; }
    }
    return cnt ? (sum / cnt) : 0.0;
}

inline bool run_so04_g2_factorial(const So02Graph& g, const So04State& base, const So04Config& cfg,
                                  PersistentPool& pool, Watchdog& wd, uint64_t seed,
                                  So04G2FactorialRes& out) {
    out = So04G2FactorialRes{};
    out.zero_artificial_boost = true; // Never boost role 12 m artificially

    // 1. Construct two genuinely distinct endogenous histories of Org B:
    //    H0: quiet/unprimed baseline (settled with NONE so fast a is quiet and BG_B m is low)
    //    H1: naturally primed via sensory -> Org A -> E_A -> Org B -> BG_B activity, then settled
    //        so Org A/B fast a is quiet while slow BG_B m remains naturally elevated.
    So04State H0 = base;
    for (uint32_t t = 0; t < 120; ++t) {
        if (!safe_step_so04(g, H0, cfg, pool, wd, t, So02Intervention::NONE, seed + 81000 + t)) return false;
    }

    So04State H1 = base;
    uint64_t h1_sc = seed + 82000;
    for (int r = 0; r < 3; ++r) {
        for (int br : {0, 1, 2, 3}) {
            if (!cue_so04(g, H1, cfg, pool, wd, br, 85, h1_sc)) return false;
            h1_sc += 150;
        }
    }
    for (uint32_t t = 0; t < 200; ++t) {
        if (!safe_step_so04(g, H1, cfg, pool, wd, t, So02Intervention::NONE, h1_sc + t)) return false;
        if (t >= 40) {
            auto sm = sample_so04(g, H1);
            double max_a = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
            double max_b = std::max({sm.b[0], sm.b[1], sm.b[2], sm.b[3]});
            if (max_a < 0.05 && max_b < 0.05) break;
        }
    }
    for (uint32_t t = 0; t < 45; ++t) {
        if (!safe_step_so04(g, H1, cfg, pool, wd, t, So02Intervention::CUT_A_TO_E, h1_sc + 500 + t)) return false;
    }

    out.bgb_m_H0 = mean_role_m(g, H0, 12);
    out.bgb_m_H1 = mean_role_m(g, H1, 12);

    // 2. Record exact per-node E_A(t) (role == 6 a[i], r[i]) from a live reference cue on base
    std::vector<uint32_t> ea_nodes;
    for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);

    constexpr uint32_t T_REP = 160;
    std::vector<std::vector<float>> rec_x(T_REP), rec_y(T_REP);
    std::vector<std::array<double, 4>> live_b(T_REP);
    {
        So04State s_live = base;
        for (uint32_t t = 0; t < T_REP; ++t) {
            if (t <= 16) inject_so04_cue(g, s_live, 0, t, 1.0f);
            rec_x[t].resize(ea_nodes.size());
            rec_y[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                rec_x[t][k] = s_live.s3.p2.s.a[ea_nodes[k]];
                rec_y[t][k] = s_live.s3.p2.s.r[ea_nodes[k]];
            }
            if (!safe_step_so04(g, s_live, cfg, pool, wd, t, So02Intervention::NONE, seed + 86000 + t)) return false;
            live_b[t] = sample_so04(g, s_live).b;
        }
    }

    // Verify exact 0-lag E_A replay parity against live_b on base (with CUT_A_TO_E)
    auto run_replay = [&](const So04State& init_st, So02Intervention iv, bool zero_ea,
                          std::vector<std::array<double, 4>>& out_b,
                          std::vector<std::vector<float>>* delivered_x,
                          std::vector<std::vector<float>>* delivered_y) -> bool {
        So04State sr = init_st;
        out_b.resize(T_REP);
        if (delivered_x) delivered_x->resize(T_REP);
        if (delivered_y) delivered_y->resize(T_REP);
        for (uint32_t t = 0; t < T_REP; ++t) {
            if (delivered_x) (*delivered_x)[t].resize(ea_nodes.size());
            if (delivered_y) (*delivered_y)[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                float vx = zero_ea ? 0.0f : rec_x[t][k];
                float vy = zero_ea ? 0.0f : rec_y[t][k];
                sr.s3.p2.s.a[ea_nodes[k]] = vx;
                sr.s3.p2.s.r[ea_nodes[k]] = vy;
                if (delivered_x) (*delivered_x)[t][k] = sr.s3.p2.s.a[ea_nodes[k]];
                if (delivered_y) (*delivered_y)[t][k] = sr.s3.p2.s.r[ea_nodes[k]];
            }
            if (!safe_step_so04(g, sr, cfg, pool, wd, t, iv, seed + 86000 + t)) return false;
            out_b[t] = sample_so04(g, sr).b;
        }
        return true;
    };

    // Note: in live_b, Org A->B is intact and E_A is driven by Org A; with CUT_A_TO_E and exact rec_x/rec_y,
    // Org B sees the exact same E_A(t) as in live_b!
    std::vector<std::array<double, 4>> ref_rep_b;
    if (!run_replay(base, So02Intervention::CUT_A_TO_E, false, ref_rep_b, nullptr, nullptr)) return false;
    for (uint32_t t = 0; t < T_REP; ++t) {
        for (int k = 0; k < 4; ++k) {
            out.rx_ea_diff = std::max(out.rx_ea_diff, std::abs(live_b[t][k] - ref_rep_b[t][k]));
        }
    }

    // 3. Factorial replay into H0 and H1 with CUT_A_TO_E + no-emission subtraction (E_A=0)
    //    AND CUT_BG_B_TO_REC_B in BOTH H0 and H1 (with no-emission subtraction in both).
    std::vector<std::array<double, 4>> h0_rep, h0_zero, h1_rep, h1_zero;
    std::vector<std::array<double, 4>> h0_cut_rep, h0_cut_zero, h1_cut_rep, h1_cut_zero;
    std::vector<std::array<double, 4>> h0_cut_a2b, h0_shuf;
    std::vector<std::vector<float>> deliv_x0, deliv_y0, deliv_x1, deliv_y1;

    if (!run_replay(H0, So02Intervention::CUT_A_TO_E, false, h0_rep, &deliv_x0, &deliv_y0)) return false;
    if (!run_replay(H0, So02Intervention::CUT_A_TO_E, true,  h0_zero, nullptr, nullptr)) return false;
    if (!run_replay(H1, So02Intervention::CUT_A_TO_E, false, h1_rep, &deliv_x1, &deliv_y1)) return false;
    if (!run_replay(H1, So02Intervention::CUT_A_TO_E, true,  h1_zero, nullptr, nullptr)) return false;

    for (uint32_t t = 0; t < T_REP; ++t) {
        for (size_t k = 0; k < ea_nodes.size(); ++k) {
            out.max_delivered_ea_diff = std::max(out.max_delivered_ea_diff,
                                                 static_cast<double>(std::abs(deliv_x0[t][k] - deliv_x1[t][k])));
            out.max_delivered_ea_diff = std::max(out.max_delivered_ea_diff,
                                                 static_cast<double>(std::abs(deliv_y0[t][k] - deliv_y1[t][k])));
        }
    }

    if (!run_replay(H0, So02Intervention::CUT_BG_B_TO_REC_B, false, h0_cut_rep,  nullptr, nullptr)) return false;
    if (!run_replay(H0, So02Intervention::CUT_BG_B_TO_REC_B, true,  h0_cut_zero, nullptr, nullptr)) return false;
    if (!run_replay(H1, So02Intervention::CUT_BG_B_TO_REC_B, false, h1_cut_rep,  nullptr, nullptr)) return false;
    if (!run_replay(H1, So02Intervention::CUT_BG_B_TO_REC_B, true,  h1_cut_zero, nullptr, nullptr)) return false;

    if (!run_replay(H0, So02Intervention::CUT_A_TO_B,          false, h0_cut_a2b,  nullptr, nullptr)) return false;
    if (!run_replay(H0, So02Intervention::SHUFFLE_E_DIRECTION, false, h0_shuf,     nullptr, nullptr)) return false;

    for (uint32_t t = 0; t < T_REP; ++t) {
        for (int k = 0; k < 4; ++k) {
            double db_h0 = h0_rep[t][k] - h0_zero[t][k];
            double db_h1 = h1_rep[t][k] - h1_zero[t][k];
            out.intact_ctx_diff = std::max(out.intact_ctx_diff, std::abs(db_h1 - db_h0));

            double db_cut_h0 = h0_cut_rep[t][k] - h0_cut_zero[t][k];
            double db_cut_h1 = h1_cut_rep[t][k] - h1_cut_zero[t][k];
            out.cut_bgb_ctx_diff = std::max(out.cut_bgb_ctx_diff, std::abs(db_cut_h1 - db_cut_h0));

            out.cut_a2b = std::max(out.cut_a2b, h0_cut_a2b[t][k]);
            out.shuf_e = std::max(out.shuf_e, std::abs(h0_shuf[t][k] - h0_rep[t][k]));
        }
    }

    out.executed = true;
    return true;
}

inline bool run_so04_g2_pulse(const So02Graph& g, const So04State& base, const So04Config& cfg,
                              PersistentPool& pool, Watchdog& wd, uint64_t seed,
                              So04G2PulseRes& out) {
    out = So04G2PulseRes{};
    constexpr uint32_t T_PULSE = 120;
    std::vector<double> ea_slow(T_PULSE, 0.0), ea_fast(T_PULSE, 0.0);

    auto run_pulse = [&](bool fast_p, float amp, double& pk_b, double& dose_out,
                         std::vector<double>& ea_tr) -> bool {
        So04State st = base;
        pk_b = 0.0;
        dose_out = 0.0;
        for (uint32_t t = 0; t < T_PULSE; ++t) {
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] == 6) {
                    if (fast_p) {
                        if (t >= 10 && t < 16) { st.s3.p2.s.a[i] = amp; st.s3.p2.s.r[i] = 0.0f; }
                    } else {
                        if (t >= 10 && t < 46) { st.s3.p2.s.a[i] = amp; st.s3.p2.s.r[i] = 0.0f; }
                    }
                }
            }
            if (!safe_step_so04(g, st, cfg, pool, wd, t, So02Intervention::CUT_A_TO_E, seed + 80000 + t)) return false;
            double ea_m = 0.0;
            uint32_t ec = 0;
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] == 6) {
                    ea_m += std::hypot(st.s3.p2.s.a[i], st.s3.p2.s.r[i]);
                    ec++;
                }
            }
            double mag = ec ? (ea_m / ec) : 0.0;
            ea_tr[t] = mag;
            dose_out += mag;
            auto sm = sample_so04(g, st);
            for (int k = 0; k < 4; ++k) pk_b = std::max(pk_b, sm.b[k]);
        }
        return true;
    };

    // Fast pulse at 0.95f for 4 steps -> measure target delivered L1 dose
    if (!run_pulse(true, 0.95f, out.tf_fast, out.dose_fast, ea_fast)) return false;

    // Bisect slow pulse amplitude on [0.02f, 0.95f] so delivered L1 dose matches within 1%
    float lo = 0.02f, hi = 0.95f, amp_slow = 0.20f;
    for (int it = 0; it < 12; ++it) {
        amp_slow = 0.5f * (lo + hi);
        if (!run_pulse(false, amp_slow, out.tf_slow, out.dose_slow, ea_slow)) return false;
        double ratio = (out.dose_fast > 1e-9) ? (out.dose_slow / out.dose_fast) : 1.0;
        if (std::abs(ratio - 1.0) <= 0.005) break;
        if (ratio > 1.0) hi = amp_slow;
        else             lo = amp_slow;
    }

    out.dose_ratio = (out.dose_fast > 1e-9) ? (out.dose_slow / out.dose_fast) : 0.0;
    out.dose_matched_ok = (out.dose_fast > 1e-9) && (std::abs(out.dose_ratio - 1.0) <= 0.01);

    out.lin_slow = *std::max_element(ea_slow.begin(), ea_slow.end());
    out.lin_fast = *std::max_element(ea_fast.begin(), ea_fast.end());

    double best_sep = -1e9;
    for (double alpha : {0.80, 0.85, 0.90, 0.93, 0.95, 0.97}) {
        double zs = 0, zf = 0, pks = 0, pkf = 0;
        for (size_t t = 0; t < T_PULSE; ++t) {
            zs = alpha * zs + (1.0 - alpha) * ea_slow[t];
            zf = alpha * zf + (1.0 - alpha) * ea_fast[t];
            pks = std::max(pks, zs);
            pkf = std::max(pkf, zf);
        }
        for (double th : {0.10, 0.15, 0.20, 0.25, 0.30, 0.35}) {
            double ys = (pks > th) ? std::tanh(3.2 * (pks - th)) : 0.0;
            double yf = (pkf > th) ? std::tanh(3.2 * (pkf - th)) : 0.0;
            if (ys - yf > best_sep) {
                best_sep = ys - yf;
                out.nl1_slow = ys;
                out.nl1_fast = yf;
            }
        }
    }
    out.executed = true;
    return true;
}

// ============================================================================
// 100% Full-Law G4 (full_law_iti = true default; per-variant exports)
// ============================================================================

struct So04G4ArmRes {
    double ua_sub = 0.0, ua_dir = 0.0, ub_sub = 0.0, w_xz = 0.0, w_xw = 0.0, pdose = 0.0;
};

struct So04G4VariantRes {
    std::array<int, 4> perm = {0, 1, 2, 3};
    So04G4ArmRes no_idle, intact, cut, passive, shuf;
    double shuf_dose_ratio = 0.0;
    double xz_xw_ratio = 0.0;
    bool shuf_dose_ok = true;
    bool sw_ok = true;
};

struct So04G4Res {
    bool executed = false;
    bool full_law_iti = true;
    std::vector<So04G4VariantRes> variants;
    So04G4ArmRes no_idle, intact, cut, passive, shuf;
    double shuf_dose_ratio = 0.0;
    double xz_xw_ratio = 0.0;
    bool shuf_dose_ok = true;
    bool sw_ok = true;
};

inline bool run_so04_g4(const So02Graph& g, const So04State& base, const So04Config& cfg,
                        PersistentPool& pool, Watchdog& wd, uint64_t seed,
                        const std::vector<std::array<int, 4>>& perms, So04G4Res& out,
                        bool full_law_iti = true) {
    out = So04G4Res{};
    out.full_law_iti = full_law_iti;
    if (perms.empty()) return true;

    const So02Intervention iti_iv = full_law_iti ? So02Intervention::NONE : So02Intervention::CUT_BG_TO_A;

    for (size_t vi = 0; vi < perms.size(); ++vi) {
        const int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
        const uint64_t vb = seed + 300000 + vi * 80000;
        So04State exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            if (!cue_so04(g, exp, cfg, pool, wd, X, 105, sc)) return false; sc += 200;
            if (!cue_so04(g, exp, cfg, pool, wd, Y, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!safe_step_so04(g, exp, cfg, pool, wd, t, iti_iv, sc++)) return false;
            if (!cue_so04(g, exp, cfg, pool, wd, Y, 105, sc)) return false; sc += 200;
            if (!cue_so04(g, exp, cfg, pool, wd, Z, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!safe_step_so04(g, exp, cfg, pool, wd, t, iti_iv, sc++)) return false;
            if (!cue_so04(g, exp, cfg, pool, wd, W, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!safe_step_so04(g, exp, cfg, pool, wd, t, iti_iv, sc++)) return false;
        }

        So04G4VariantRes vr;
        vr.perm = perms[vi];

        auto run_arm = [&](uint32_t t_sil, So02Intervention iv, float smag, uint64_t sb,
                           So04G4ArmRes& res, bool& arm_sw_ok) -> bool {
            So04State st = exp;
            st.s3.p2.s.plastic_dose_accum = 0.0;
            const uint64_t sw0 = st.s3.p2.s.sensory_writes;
            const uint64_t cw0 = st.s3.p2.s.ctx_writes;
            Rng srng(sb ^ 0x9999ULL);
            int cur_shuf = -1, shuf_rem = 0;
            for (uint32_t t = 0; t < t_sil; ++t) {
                int tgt = -1;
                if (iv == So02Intervention::SHUFFLE_INTER_A) {
                    if (shuf_rem <= 0) {
                        if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; }
                        else cur_shuf = -1;
                    } else {
                        shuf_rem--;
                    }
                    tgt = cur_shuf;
                }
                if (!safe_step_so04(g, st, cfg, pool, wd, t, iv, sb + t, tgt, smag)) return false;
            }
            if (st.s3.p2.s.sensory_writes != sw0 || st.s3.p2.s.ctx_writes != cw0) {
                arm_sw_ok = false;
                return false;
            }
            res.pdose = st.s3.p2.s.plastic_dose_accum;
            auto wf = extract_so04_w(g, st, cfg);
            res.w_xz = wf[X][Z];
            res.w_xw = wf[X][W];

            So04State cur = st;
            double s_ua = 0.0, s_ua_dir = 0.0, s_ub = 0.0;
            const int bz = (Z + 3) % 4, bw = (W + 3) % 4;
            for (int ph = 0; ph < 3; ++ph) {
                if (t_sil > 0 || ph > 0) {
                    for (uint32_t w = 0; w < 220; ++w) {
                        auto sm = sample_so04(g, cur);
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        if (!safe_step_so04(g, cur, cfg, pool, wd, w, So02Intervention::NONE, sb + 10000 + ph * 800 + w)) return false;
                    }
                }
                So04State sp = cur, snp = cur;
                double za = 0, wa = 0, zan = 0, wan = 0;
                double za_d = 0, wa_d = 0, zan_d = 0, wan_d = 0;
                double zb = 0, wb = 0, zbn = 0, wbn = 0;
                for (uint32_t t = 0; t < 225; ++t) {
                    if (t <= 16) inject_so04_cue(g, sp, X, t, 1.0f);
                    if (!safe_step_so04(g, sp,  cfg, pool, wd, t, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                    if (!safe_step_so04(g, snp, cfg, pool, wd, t, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                    if (t >= 35 && t <= 160) {
                        auto mp = sample_so04(g, sp), mnp = sample_so04(g, snp);
                        za_d = std::max(za_d, mp.a[Z]); wa_d = std::max(wa_d, mp.a[W]);
                        zan_d = std::max(zan_d, mnp.a[Z]); wan_d = std::max(wan_d, mnp.a[W]);
                    }
                    if (t >= 60 && t <= 220) {
                        auto mp = sample_so04(g, sp), mnp = sample_so04(g, snp);
                        if (t <= 160) {
                            za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                            zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                        }
                        zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]);
                        zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                    }
                }
                s_ua += ((za - zan) - (wa - wan));
                s_ua_dir += ((za_d - zan_d) - (wa_d - wan_d));
                s_ub += ((zb - zbn) - (wb - wbn));
                for (uint32_t adv = 0; adv < 80; ++adv) {
                    if (!safe_step_so04(g, cur, cfg, pool, wd, adv, So02Intervention::NONE, sb + 16000 + ph * 800 + adv)) return false;
                }
            }
            res.ua_sub = s_ua / 3.0;
            res.ua_dir = s_ua_dir / 3.0;
            res.ub_sub = s_ub / 3.0;
            return true;
        };

        if (!run_arm(0,    So02Intervention::NONE,        0.0f, vb + 10000, vr.no_idle, vr.sw_ok)) { out.sw_ok = out.sw_ok && vr.sw_ok; return false; }
        if (!run_arm(3500, So02Intervention::NONE,        0.0f, vb + 20000, vr.intact,  vr.sw_ok)) { out.sw_ok = out.sw_ok && vr.sw_ok; return false; }
        if (!run_arm(3500, So02Intervention::CUT_INTER_A, 0.0f, vb + 30000, vr.cut,     vr.sw_ok)) { out.sw_ok = out.sw_ok && vr.sw_ok; return false; }
        if (!run_arm(3500, So02Intervention::CUT_BG_TO_A, 0.0f, vb + 40000, vr.passive, vr.sw_ok)) { out.sw_ok = out.sw_ok && vr.sw_ok; return false; }

        float smag = 0.32f, lo_m = 0.02f, hi_m = 2.50f;
        double sratio = 1.0;
        bool matched = false;
        for (int it = 0; it < 10; ++it) {
            if (!run_arm(3500, So02Intervention::SHUFFLE_INTER_A, smag, vb + 50000, vr.shuf, vr.sw_ok)) {
                out.sw_ok = out.sw_ok && vr.sw_ok;
                return false;
            }
            if (vr.intact.pdose > 1e-6 && vr.shuf.pdose > 1e-6) {
                sratio = vr.shuf.pdose / vr.intact.pdose;
                if (std::abs(sratio - 1.0) <= 0.05) { matched = true; break; }
                if (sratio > 1.0) hi_m = std::min(hi_m, smag);
                else              lo_m = std::max(lo_m, smag);
                if (it >= 4) {
                    smag = 0.5f * (lo_m + hi_m);
                } else {
                    float step_m = static_cast<float>(smag * std::pow(1.0 / sratio, 0.75));
                    smag = std::clamp(step_m, lo_m, hi_m);
                }
            } else break;
        }
        vr.shuf_dose_ratio = sratio;
        vr.shuf_dose_ok = matched;
        vr.xz_xw_ratio = vr.intact.w_xz / std::max(1e-4, vr.intact.w_xw);
        out.variants.push_back(vr);

        auto add = [](So04G4ArmRes& dst, const So04G4ArmRes& src) {
            dst.ua_sub += src.ua_sub; dst.ua_dir += src.ua_dir; dst.ub_sub += src.ub_sub;
            dst.w_xz += src.w_xz; dst.w_xw += src.w_xw; dst.pdose += src.pdose;
        };
        add(out.no_idle, vr.no_idle);
        add(out.intact, vr.intact);
        add(out.cut, vr.cut);
        add(out.passive, vr.passive);
        add(out.shuf, vr.shuf);
        out.shuf_dose_ratio += vr.shuf_dose_ratio;
        out.xz_xw_ratio += vr.xz_xw_ratio;
        out.shuf_dose_ok = out.shuf_dose_ok && vr.shuf_dose_ok;
        out.sw_ok = out.sw_ok && vr.sw_ok;
    }

    const double inv = 1.0 / perms.size();
    auto div = [inv](So04G4ArmRes& r) {
        r.ua_sub *= inv; r.ua_dir *= inv; r.ub_sub *= inv; r.w_xz *= inv; r.w_xw *= inv; r.pdose *= inv;
    };
    div(out.no_idle); div(out.intact); div(out.cut); div(out.passive); div(out.shuf);
    out.shuf_dose_ratio *= inv;
    out.xz_xw_ratio *= inv;
    out.executed = true;
    return true;
}

// ============================================================================
// Hardened Track D (Watchdog + sw/cw audit + per-variant + switch_count)
// ============================================================================

struct So04MotorPort {
    int pos = 0;
    int cand_k = -1;
    uint32_t cand_streak = 0;
    int first_move = -1;
    uint32_t switch_count = 0;
    bool moved_to_w = false;
    bool harvested = false;
    int harvest_t = -1;
    uint32_t contact_t_rel = 0;
    bool in_contact = false;
    double sa_contact_energy = 0.0;

    void reset(int init_pos) {
        pos = init_pos; cand_k = -1; cand_streak = 0;
        first_move = -1; switch_count = 0; moved_to_w = false;
        harvested = false; harvest_t = -1;
        contact_t_rel = 0; in_contact = false;
        sa_contact_energy = 0.0;
    }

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
                if (new_pos != pos) {
                    if (first_move < 0) first_move = new_pos;
                    switch_count++;
                }
                pos = new_pos;
            }
        } else {
            cand_k = -1;
            cand_streak = 0;
        }
        return pos;
    }
};

struct So04TrackDArmRes {
    double harvest_rate = 0.0;
    double first_move_z = 0.0;
    double false_alarm_w = 0.0;
    double switch_count = 0.0;
    double mean_lat_z = 0.0;
    double sa_energy = 0.0;
};

struct So04TrackDVariantRes {
    std::array<int, 4> perm = {0, 1, 2, 3};
    bool sw_ok = true;
    So04TrackDArmRes intact, open_loop, sham_act, cut_a2b, cut_inter, passive, no_idle;
};

struct So04TrackDRes {
    bool executed = false;
    bool sw_ok = true;
    std::vector<So04TrackDVariantRes> variants;
    So04TrackDArmRes intact, open_loop, sham_act, cut_a2b, cut_inter, passive, no_idle;
};

inline bool run_so04_track_d_pair(const So02Graph& g, const So04State& base, const So04Config& cfg,
                                  PersistentPool& pool, Watchdog& wd, const std::array<int, 4>& perm,
                                  uint64_t vb, So04TrackDVariantRes& out, int num_trials = 8,
                                  bool full_law_iti = true) {
    out = So04TrackDVariantRes{};
    out.perm = perm;
    const int X = perm[0], Y = perm[1], Z = perm[2], W = perm[3];
    const So03TrackDConfig tc;
    const So02Intervention iti_iv = full_law_iti ? So02Intervention::NONE : So02Intervention::CUT_BG_TO_A;

    So04State exp = base;
    uint64_t sc = vb;
    for (int rep = 0; rep < 3; ++rep) {
        if (!cue_so04(g, exp, cfg, pool, wd, X, 105, sc)) return false; sc += 200;
        if (!cue_so04(g, exp, cfg, pool, wd, Y, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!safe_step_so04(g, exp, cfg, pool, wd, t, iti_iv, sc++)) return false;
        if (!cue_so04(g, exp, cfg, pool, wd, Y, 105, sc)) return false; sc += 200;
        if (!cue_so04(g, exp, cfg, pool, wd, Z, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!safe_step_so04(g, exp, cfg, pool, wd, t, iti_iv, sc++)) return false;
        if (!cue_so04(g, exp, cfg, pool, wd, W, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!safe_step_so04(g, exp, cfg, pool, wd, t, iti_iv, sc++)) return false;
    }

    auto eval_arm = [&](uint32_t t_sil, So02Intervention sil_iv, So02Intervention trial_iv,
                        bool actuator_conn, const std::vector<std::vector<int>>* sham_pos,
                        uint64_t sb, So04TrackDArmRes& res, std::vector<std::vector<int>>* rec_pos) -> bool {
        So04State cur = exp;
        if (t_sil > 0) {
            if (!run_silent_audited(g, cur, cfg, pool, wd, t_sil, sil_iv, sb, out.sw_ok,
                                    [&](uint32_t, const So04State&) {})) {
                return false;
            }
        }
        if (rec_pos) rec_pos->resize(num_trials);

        double harv = 0, fmz = 0, faw = 0, swc = 0, lat = 0, sa_e = 0;
        int harv_cnt = 0;
        for (int tr = 0; tr < num_trials; ++tr) {
            if (t_sil > 0 || tr > 0) {
                const uint64_t w_sw0 = cur.s3.p2.s.sensory_writes;
                const uint64_t w_cw0 = cur.s3.p2.s.ctx_writes;
                for (uint32_t w = 0; w < 220; ++w) {
                    auto sm = sample_so04(g, cur);
                    if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                    if (!safe_step_so04(g, cur, cfg, pool, wd, w, So02Intervention::NONE, sb + 5000 + tr * 500 + w)) return false;
                }
                if (cur.s3.p2.s.sensory_writes != w_sw0 || cur.s3.p2.s.ctx_writes != w_cw0) {
                    out.sw_ok = false;
                    return false;
                }
            }
            So04State st = cur;
            So04MotorPort mp;
            mp.reset(X);
            if (rec_pos) (*rec_pos)[tr].resize(tc.trial_steps, X);

            for (uint32_t t = 0; t < tc.trial_steps; ++t) {
                int s_world = (t <= 16) ? X : ((t >= tc.win_start && t <= tc.win_end) ? Z : -1);
                if (sham_pos) {
                    int next_p = (*sham_pos)[tr][t];
                    if (next_p != mp.pos) {
                        if (mp.first_move < 0) mp.first_move = next_p;
                        mp.switch_count++;
                    }
                    mp.pos = next_p;
                }
                if (rec_pos) (*rec_pos)[tr][t] = mp.pos;

                if (mp.pos == W && mp.pos != X) mp.moved_to_w = true;
                if (s_world == X && mp.pos == X && t <= 16) {
                    inject_so04_cue(g, st, X, t, 1.0f);
                } else if (s_world == Z && mp.pos == Z) {
                    if (!mp.in_contact) {
                        mp.in_contact = true;
                        mp.contact_t_rel = 0;
                        mp.harvested = true;
                        mp.harvest_t = static_cast<int>(t);
                    }
                    if (mp.contact_t_rel <= 16) {
                        mp.sa_contact_energy += inject_so04_cue(g, st, Z, mp.contact_t_rel, 1.0f);
                        mp.contact_t_rel++;
                    }
                }
                if (!safe_step_so04(g, st, cfg, pool, wd, t, trial_iv, sb + 10000 + tr * 500 + t)) return false;
                if (!sham_pos) {
                    auto sm = sample_so04(g, st);
                    mp.update_motor(sm.b, tc, actuator_conn);
                }
            }
            if (mp.harvested) { harv += 1.0; lat += mp.harvest_t; harv_cnt++; }
            if (mp.first_move == Z) fmz += 1.0;
            if (mp.moved_to_w) faw += 1.0;
            swc += static_cast<double>(mp.switch_count);
            sa_e += mp.sa_contact_energy;

            const uint64_t a_sw0 = cur.s3.p2.s.sensory_writes;
            const uint64_t a_cw0 = cur.s3.p2.s.ctx_writes;
            for (uint32_t adv = 0; adv < 80; ++adv) {
                if (!safe_step_so04(g, cur, cfg, pool, wd, adv, So02Intervention::NONE, sb + 20000 + tr * 500 + adv)) return false;
            }
            if (cur.s3.p2.s.sensory_writes != a_sw0 || cur.s3.p2.s.ctx_writes != a_cw0) {
                out.sw_ok = false;
                return false;
            }
        }
        res.harvest_rate  = harv / num_trials;
        res.first_move_z  = fmz / num_trials;
        res.false_alarm_w = faw / num_trials;
        res.switch_count  = swc / num_trials;
        res.mean_lat_z    = harv_cnt ? (lat / harv_cnt) : 0.0;
        res.sa_energy     = sa_e / num_trials;
        return true;
    };

    std::vector<std::vector<int>> intact_pos;
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::NONE,       true,  nullptr, vb + 10000, out.intact,    &intact_pos)) return false;
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::NONE,       false, nullptr, vb + 20000, out.open_loop, nullptr))     return false;

    auto sham_pos = make_yoked_zw_sham(intact_pos, Z, W);
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::NONE,       true,  &sham_pos, vb + 30000, out.sham_act,  nullptr)) return false;
    if (!eval_arm(3500, So02Intervention::NONE,        So02Intervention::CUT_A_TO_B, true,  nullptr,   vb + 40000, out.cut_a2b,   nullptr)) return false;
    if (!eval_arm(3500, So02Intervention::CUT_INTER_A, So02Intervention::NONE,       true,  nullptr,   vb + 50000, out.cut_inter, nullptr)) return false;
    if (!eval_arm(3500, So02Intervention::CUT_BG_TO_A, So02Intervention::NONE,       true,  nullptr,   vb + 60000, out.passive,   nullptr)) return false;
    if (!eval_arm(0,    So02Intervention::NONE,        So02Intervention::NONE,       true,  nullptr,   vb + 70000, out.no_idle,   nullptr)) return false;
    return true;
}

inline bool run_so04_track_d(const So02Graph& g, const So04State& base, const So04Config& cfg,
                             PersistentPool& pool, Watchdog& wd, uint64_t seed,
                             const std::vector<std::array<int, 4>>& perms, So04TrackDRes& out,
                             int num_trials = 8, bool full_law_iti = true) {
    out = So04TrackDRes{};
    if (perms.empty()) return true;

    for (size_t vi = 0; vi < perms.size(); ++vi) {
        So04TrackDVariantRes vr;
        if (!run_so04_track_d_pair(g, base, cfg, pool, wd, perms[vi], seed + 500000 + vi * 100000, vr, num_trials, full_law_iti)) {
            out.sw_ok = out.sw_ok && vr.sw_ok;
            return false;
        }
        out.sw_ok = out.sw_ok && vr.sw_ok;
        out.variants.push_back(vr);

        auto acc = [](So04TrackDArmRes& d, const So04TrackDArmRes& s) {
            d.harvest_rate += s.harvest_rate;
            d.first_move_z += s.first_move_z;
            d.false_alarm_w += s.false_alarm_w;
            d.switch_count += s.switch_count;
            d.mean_lat_z += s.mean_lat_z;
            d.sa_energy += s.sa_energy;
        };
        acc(out.intact, vr.intact);
        acc(out.open_loop, vr.open_loop);
        acc(out.sham_act, vr.sham_act);
        acc(out.cut_a2b, vr.cut_a2b);
        acc(out.cut_inter, vr.cut_inter);
        acc(out.passive, vr.passive);
        acc(out.no_idle, vr.no_idle);
    }

    const double inv = 1.0 / perms.size();
    auto div = [inv](So04TrackDArmRes& d) {
        d.harvest_rate *= inv; d.first_move_z *= inv; d.false_alarm_w *= inv;
        d.switch_count *= inv; d.mean_lat_z *= inv; d.sa_energy *= inv;
    };
    div(out.intact); div(out.open_loop); div(out.sham_act);
    div(out.cut_a2b); div(out.cut_inter); div(out.passive); div(out.no_idle);
    out.executed = true;
    return true;
}

// ============================================================================
// Audited Cross-Regime Helper (both sil1 & sil2 audited for sw/cw == 0)
// ============================================================================

struct So04CrRes {
    bool executed = false;
    bool sw_ok = true;
    So04RichSummary sil1, sil2;
};

inline bool run_so04_cross_regime(const So02Graph& g, const So04State& base, const So04Config& cfg,
                                  PersistentPool& pool, Watchdog& wd, uint64_t seed,
                                  So04CrRes& out, So04State* final_state_out = nullptr) {
    out = So04CrRes{};
    const std::array<int, 4> cfwd = {1, 2, 3, 0};
    So04State st = base;
    uint64_t sc = seed + 700000;

    for (int r = 0; r < 5; ++r) {
        for (int c : {0, 1, 2, 3}) {
            if (!cue_so04(g, st, cfg, pool, wd, c, 105, sc)) return false;
            sc += 200;
        }
    }
    So04ContinuousDetector d1;
    if (!run_silent_audited(g, st, cfg, pool, wd, 4000, So02Intervention::NONE, sc, out.sw_ok,
                            [&](uint32_t t, const So04State& cur) { d1.update(t, sample_so04(g, cur)); })) {
        return false;
    }
    sc += 4000;
    d1.finalize(4000);
    out.sil1 = d1.summarize_all(cfwd);

    for (int r = 0; r < 8; ++r) {
        for (int c : {3, 2, 1, 0}) {
            if (!cue_so04(g, st, cfg, pool, wd, c, 105, sc)) return false;
            sc += 200;
        }
    }
    So04ContinuousDetector d2;
    if (!run_silent_audited(g, st, cfg, pool, wd, 5000, So02Intervention::NONE, sc, out.sw_ok,
                            [&](uint32_t t, const So04State& cur) { d2.update(t, sample_so04(g, cur)); })) {
        return false;
    }
    d2.finalize(5000);
    out.sil2 = d2.summarize_all(cfwd);
    out.executed = true;
    if (final_state_out) *final_state_out = std::move(st);
    return true;
}

} // namespace exp0012
