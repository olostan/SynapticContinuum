#include "so04_family_f12.hpp"
#include "so04_apparatus.hpp"
#include "so03_pool.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_peak_rss_mib() {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
    }
    return 0.0;
}

exp0012::So04F12Config make_profile_cfg(exp0012::So04Family fam) {
    auto full = exp0012::make_so04_config(fam);
    exp0012::So04F12Config c = exp0012::make_f12_default(exp0012::so04_family_name(fam));
    c.p2 = full.s3.p2;
    const auto& p = full.f12;
    c.use_dend_plateau = p.use_dend_plateau;
    c.lam_d = p.lam_d; c.eta_d = p.eta_d; c.gam_d = p.gam_d; c.g_d = p.g_d;
    c.use_bimodal_q = p.use_bimodal_q;
    c.q_recov_fast = p.q_recov_fast; c.q_recov_slow = p.q_recov_slow;
    c.use_vip_mismatch = p.use_vip_mismatch;
    c.alpha_p = p.alpha_p; c.g_vip = p.g_vip; c.a_vip = p.a_vip;
    c.c_vip_yield = p.c_vip_yield; c.c_vip_inh = p.c_vip_inh;
    c.use_nov_gate_fast = p.use_nov_gate_fast;
    c.eta_fast_base = p.eta_fast_base; c.eta_fast_nov = p.eta_fast_nov;
    c.eta_slow_base = p.eta_slow_base;
    c.inter_slow_floor = p.inter_slow_floor; c.inter_slow_th = p.inter_slow_th;
    c.kappa_nov = p.kappa_nov; c.g_nu = p.g_nu; c.a_nu = p.a_nu;
    c.eta_ltd_base = p.eta_ltd_base; c.eta_ltd_nov = p.eta_ltd_nov; c.e_ltd_th = p.e_ltd_th;
    c.use_bore = p.use_bore;
    c.g_h = p.g_h; c.a_h = p.a_h; c.th_h = p.th_h; c.d_h = p.d_h;
    c.c_h = p.c_h; c.c_eta_h_fast = p.c_eta_h_fast;
    c.use_bg_adapt = p.use_bg_adapt;
    c.bg_b_base_rate = p.bg_b_base_rate;
    return c;
}

struct GraphStats {
    uint64_t total_edges = 0;
    uint64_t ek8_edges = 0;
    uint32_t role_counts[13] = {};
};

GraphStats analyze_graph(const exp0012::So02Graph& g) {
    GraphStats s;
    s.total_edges = g.src.size();
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] < 13) s.role_counts[g.role[i]]++;
    }
    for (uint64_t e = 0; e < g.src.size(); ++e) {
        if (g.edge_kind[e] == 8) s.ek8_edges++;
    }
    return s;
}

struct PhaseProfile {
    double total_ms = 0.0;
    double sync_ms = 0.0;
    double gather_ms = 0.0;
    double dyn_ms = 0.0;
    double plast_ms = 0.0;
    double swap_ms = 0.0;
};

// Phased profiler mirroring step_so04_f12 (single-thread & PersistentPool) to isolate hot spots.
PhaseProfile profile_phases(const exp0012::So02Graph& g, exp0012::So04F12State& fst,
                            const exp0012::So04F12Config& cfg_a, exp0012::PersistentPool& pool,
                            uint32_t steps) {
    using namespace exp0012;
    PhaseProfile prof;
    const uint32_t N = g.N;
    So02P2State& p2 = fst.p2;
    So02State& st = p2.s;
    const So02P2Config& pc = cfg_a.p2;
    const So02LawConfig& c = pc.base;
    const So01LawConfig& scfg = c.so01;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;
    const float local_tonic = scfg.b_local_tonic;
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

    // Scratch per-node buffers for phased breakdown
    std::vector<float> buf_coinc(N, 0.0f), buf_intra(N, 0.0f), buf_lat(N, 0.0f), buf_vip_nbr(N, 0.0f);
    std::vector<float> buf_bg_in(N, 0.0f), buf_bg_m(N, 0.0f), buf_bg_x(N, 0.0f), buf_inter(N, 0.0f);
    std::vector<float> buf_ex(N, 0.0f), buf_ey(N, 0.0f), buf_nbr_amp(N, 0.0f), buf_rec_mod(N, 0.0f);
    std::vector<int>   buf_ce(N, 0), buf_cb(N, 0), buf_cbg(N, 0), buf_crm(N, 0);
    std::vector<float> buf_nu_n(N, 0.0f), buf_h_cur(N, 0.0f), buf_rinter_n(N, 0.0f);

    // 1. Sync overhead measurement (empty parallel_for)
    std::atomic<uint64_t> sink{0};
    auto ts0 = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
            sink.fetch_add(hi - lo, std::memory_order_relaxed);
        });
    }
    auto ts1 = Clock::now();
    prof.sync_ms = elapsed_ms(ts0, ts1);

    auto t_all0 = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        // Phase A: Gather + Coincidence
        auto tg0 = Clock::now();
        pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                uint8_t role = g.role[i];
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (role == 0) {
                    float nbr_a = 0.0f; int cnt = 0;
                    for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                    buf_intra[i] = nbr_a / std::max(1, cnt);
                } else if (role >= 1 && role <= 4) {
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
                            inter_drive += st.w_e[e] * st.e_fast[j];
                        }
                    }
                    if (c_in > 0) intra_a /= c_in;
                    if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
                    if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }
                    float vip_nbr = (cfg_a.use_vip_mismatch && c_lat > 0) ? (vip_nbr_sum / c_lat) : 0.0f;
                    float sa = std::max(0.0f, sens_a);
                    float coinc = 0.0f;
                    if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                    else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                    else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
                    else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
                    coinc = (coinc > 0.20f) ? (pc.sens_salience * cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;
                    buf_coinc[i] = coinc;
                    buf_intra[i] = intra_a;
                    buf_lat[i] = lat_inh;
                    buf_vip_nbr[i] = vip_nbr;
                    buf_bg_in[i] = bg_in;
                    buf_bg_m[i] = bg_m;
                    buf_bg_x[i] = bg_x;
                    buf_inter[i] = inter_drive;
                } else if (role == 6 || role == 7) {
                    bool is_ea = (role == 6);
                    int8_t em_kind = is_ea ? 4 : 6;
                    float nbr_x = 0.0f, nbr_y = 0.0f; int c_in = 0;
                    float emit_x = 0.0f, emit_y = 0.0f; int c_em = 0;
                    for (uint64_t e = e0; e < e1; ++e) {
                        uint32_t j = g.src[e];
                        int8_t ek = g.edge_kind[e];
                        if (ek == 0) { nbr_x += st.a[j]; nbr_y += st.r[j]; ++c_in; }
                        else if (ek == em_kind) {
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
                    buf_intra[i] = nbr_x; buf_lat[i] = nbr_y;
                    buf_ex[i] = emit_x; buf_ey[i] = emit_y;
                } else if (role >= 8 && role <= 11) {
                    float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, ex = 0.0f, ey = 0.0f;
                    int c_in = 0, c_b = 0, c_e = 0;
                    for (uint64_t e = e0; e < e1; ++e) {
                        uint32_t j = g.src[e];
                        int8_t ek = g.edge_kind[e];
                        if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                        else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                        else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                        else if (ek == 5) { ex += st.a[j]; ey += st.r[j]; ++c_e; }
                    }
                    if (c_in > 0) intra_a /= c_in;
                    if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }
                    if (c_e > 0) { ex /= c_e; ey /= c_e; }
                    buf_intra[i] = intra_a; buf_lat[i] = lat_inh;
                    buf_bg_in[i] = bg_in; buf_bg_m[i] = bg_m;
                    buf_ex[i] = ex; buf_ey[i] = ey; buf_ce[i] = c_e;
                } else if (role == 5 || role == 12) {
                    float x = st.a[i], y = st.r[i];
                    float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
                    int c_bg = 0, c_rm = 0;
                    for (uint64_t e = e0; e < e1; ++e) {
                        uint32_t j = g.src[e];
                        int8_t ek = g.edge_kind[e];
                        if (ek == 3) { rec_mod += st.a[j] + 0.7f * st.m[j]; ++c_rm; }
                        else {
                            float xj = st.a[j], yj = st.r[j];
                            sx += (xj - x); sy += (yj - y);
                            nbr_amp += std::hypot(xj, yj);
                            ++c_bg;
                        }
                    }
                    if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                    if (c_rm > 0) rec_mod /= c_rm;
                    buf_ex[i] = sx; buf_ey[i] = sy;
                    buf_nbr_amp[i] = nbr_amp; buf_rec_mod[i] = rec_mod;
                }
            }
        });
        auto tg1 = Clock::now();
        prof.gather_ms += elapsed_ms(tg0, tg1);

        // Phase B: Dendritic / VIP / Novelty / Boredom + Node State Update
        auto td0 = Clock::now();
        pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                uint8_t role = g.role[i];
                float jit = g.coeff_jitter[i];
                if (role == 0) {
                    float nbr_a = buf_intra[i];
                    float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                    float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                    float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                    float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                    float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                    float vn = std::clamp(0.95f * st.v[i] + 0.16f * st.q[i], 0.0f, 1.0f);
                    st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                    st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
                    fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.h_bore_n[i] = 0.0f; fst.bg_b_base_n[i] = 0.0f; fst.r_inter_n[i] = 0.0f; fst.e_sens_n[i] = 0.0f;
                } else if (role >= 1 && role <= 4) {
                    float coinc = buf_coinc[i], intra_a = buf_intra[i], lat_inh = buf_lat[i], vip_nbr = buf_vip_nbr[i];
                    float bg_in_a = buf_bg_in[i], bg_m_a = buf_bg_m[i], bg_x = buf_bg_x[i], inter_drive = buf_inter[i];
                    float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];

                    float delta_nov = std::max(0.0f, coinc - cfg_a.kappa_nov * inter_drive);
                    float nu_nov_n = std::clamp((1.0f - cfg_a.g_nu) * fst.nu_nov[i] + cfg_a.a_nu * delta_nov, 0.0f, 1.0f);
                    float h_bore_n = 0.0f;
                    if (cfg_a.use_bore) {
                        float is_unnovel = (coinc <= 0.0f) ? 1.0f : 0.0f;
                        h_bore_n = std::clamp((1.0f - cfg_a.g_h) * fst.h_bore[i]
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
                    float h_cur = cfg_a.use_bore ? fst.h_bore[i] : 0.0f;
                    float bore_mod = std::max(0.25f, 1.0f - cfg_a.c_h * h_cur);
                    float rival_yield = (cfg_a.use_vip_mismatch && coinc <= 0.0f) ? (1.0f / (1.0f + cfg_a.c_vip_yield * vip_nbr)) : 1.0f;
                    float vip_inh_term = (cfg_a.use_vip_mismatch && coinc <= 0.0f) ? (cfg_a.c_vip_inh * vip_nbr) : 0.0f;
                    float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);
                    float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
                    ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);
                    float rexc = st.r_exc[i], endo_in = 0.0f;
                    if (c.endo_bg_gain > 0.0f && bg_in_a > 0.05f) {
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
                    float r_inter_next = cfg_a.use_r_inter ? std::clamp(0.92f * fst.r_inter[i] + 0.25f * inter_drive, 0.0f, 1.0f) : 0.0f;
                    float e_sens_next = cfg_a.use_e_sens ? std::clamp(c.e_fast_decay * fst.e_sens[i] + c.e_fast_rate * act_exc * std::min(1.0f, cfg_a.e_sens_gain * fst.nu_nov[i]), 0.0f, 1.0f) : 0.0f;
                    fst.d_dend_n[i] = d_n; fst.v_vip_n[i] = v_vip_n; fst.nu_nov_n[i] = nu_nov_n; fst.h_bore_n[i] = h_bore_n; fst.bg_b_base_n[i] = 0.0f; fst.r_inter_n[i] = r_inter_next; fst.e_sens_n[i] = e_sens_next;
                    buf_nu_n[i] = nu_nov_n; buf_h_cur[i] = h_cur; buf_rinter_n[i] = r_inter_next;
                } else if (role == 6 || role == 7) {
                    bool is_ea = (role == 6);
                    float dec = is_ea ? scfg.emit_decay : c.eb_decay;
                    float gn  = is_ea ? scfg.emit_gain  : c.eb_emit_gain;
                    float xn = dec * st.a[i] + 0.12f * buf_intra[i] + gn * buf_ex[i];
                    float yn = dec * st.r[i] + 0.12f * buf_lat[i] + gn * buf_ey[i];
                    float emag = std::hypot(xn, yn);
                    if (emag > 1.0f) { xn /= emag; yn /= emag; emag = 1.0f; }
                    float mn = std::clamp(scfg.emit_slow_decay * st.m[i] + scfg.emit_slow_rate * emag, 0.0f, 1.0f);
                    st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                    st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
                    fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.h_bore_n[i] = 0.0f; fst.bg_b_base_n[i] = 0.0f; fst.r_inter_n[i] = 0.0f; fst.e_sens_n[i] = 0.0f;
                } else if (role >= 8 && role <= 11) {
                    int b_idx = static_cast<int>(role) - 8;
                    float intra_a = buf_intra[i], lat_inh = buf_lat[i], bg_in_eff = buf_bg_in[i], bg_m_eff = buf_bg_m[i];
                    float ex = buf_ex[i], ey = buf_ey[i]; int c_e = buf_ce[i];
                    float base_b = cfg_a.use_bg_adapt ? fst.bg_b_base[i] : 0.0f;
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
                    fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.h_bore_n[i] = 0.0f; fst.bg_b_base_n[i] = base_bn;
                } else if (role == 5 || role == 12) {
                    float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                    float sx = buf_ex[i], sy = buf_ey[i], nbr_amp = buf_nbr_amp[i], rec_mod = buf_rec_mod[i];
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
                    fst.d_dend_n[i] = 0.0f; fst.v_vip_n[i] = 0.0f; fst.nu_nov_n[i] = 0.0f; fst.h_bore_n[i] = 0.0f; fst.bg_b_base_n[i] = 0.0f; fst.r_inter_n[i] = 0.0f; fst.e_sens_n[i] = 0.0f;
                }
            }
        });
        auto td1 = Clock::now();
        prof.dyn_ms += elapsed_ms(td0, td1);

        // Phase C: Plasticity (ek == 8) + budget normalization
        auto tp0 = Clock::now();
        pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                uint8_t role = g.role[i];
                if (role < 1 || role > 4) continue;
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                float nu_nov_n = buf_nu_n[i], h_cur = buf_h_cur[i], r_inter_next = buf_rinter_n[i], inter_drive = buf_inter[i];
                float un = st.a_n[i];
                float bore_eta = std::max(0.25f, 1.0f - cfg_a.c_eta_h_fast * h_cur);
                float eta_fast_eff = cfg_a.use_nov_gate_fast
                    ? (pc.m5_eta_fast * (cfg_a.eta_fast_base + cfg_a.eta_fast_nov * nu_nov_n) * bore_eta)
                    : (pc.m5_eta_fast * bore_eta);
                float eta_slow_eff = 0.0f;
                if (cfg_a.use_pure_slow) {
                    eta_slow_eff = pc.m5_eta_slow;
                } else if (cfg_a.use_r_inter) {
                    float inter_gate = std::clamp((r_inter_next - cfg_a.r_inter_floor) / std::max(1e-4f, cfg_a.r_inter_th - cfg_a.r_inter_floor), 0.0f, 1.0f);
                    eta_slow_eff = pc.m5_eta_slow * inter_gate;
                } else {
                    float inter_gate = cfg_a.use_nov_gate_fast
                        ? std::clamp((inter_drive - cfg_a.inter_slow_floor) / std::max(1e-4f, cfg_a.inter_slow_th - cfg_a.inter_slow_floor), 0.0f, 1.0f)
                        : 1.0f;
                    eta_slow_eff = pc.m5_eta_slow * (cfg_a.eta_slow_base * inter_gate + 0.4f * nu_nov_n);
                }
                float eta_ltd = cfg_a.eta_ltd_base + cfg_a.eta_ltd_nov * nu_nov_n;
                float post_exc = std::max(0.0f, un - c.post_plast_thresh);
                float w_sum = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    if (g.edge_kind[e] != 8) continue;
                    uint32_t j = g.src[e];
                    float w = st.w_e[e];
                    float dw = -pc.m5_w_decay * (w - c.w_init);
                    if (post_exc > 0.0f && st.a[j] < 0.12f) {
                        float pre_fast = cfg_a.use_e_sens ? fst.e_sens[j] : st.e_fast[j];
                        float ef_eff = std::max(0.0f, pre_fast - pc.m5_efast_thresh);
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
        });
        auto tp1 = Clock::now();
        prof.plast_ms += elapsed_ms(tp0, tp1);

        // Phase D: Double-buffer swap
        auto tw0 = Clock::now();
        st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
        st.e_fast.swap(st.e_fast_n); st.e_slow.swap(st.e_slow_n);
        st.p_coinc.swap(st.p_coinc_n); st.s_slow.swap(st.s_slow_n); st.r_exc.swap(st.r_exc_n);
        fst.d_dend.swap(fst.d_dend_n); fst.v_vip.swap(fst.v_vip_n);
        fst.nu_nov.swap(fst.nu_nov_n); fst.h_bore.swap(fst.h_bore_n); fst.bg_b_base.swap(fst.bg_b_base_n);
        fst.r_inter.swap(fst.r_inter_n); fst.e_sens.swap(fst.e_sens_n);
        st.step_count++;
        auto tw1 = Clock::now();
        prof.swap_ms += elapsed_ms(tw0, tw1);
    }
    auto t_all1 = Clock::now();
    prof.total_ms = elapsed_ms(t_all0, t_all1);
    return prof;
}

void run_bench_case(uint32_t N, exp0012::So04Family fam, uint32_t steps, bool active_cue,
                    exp0012::PersistentPool& pool) {
    using namespace exp0012;
    auto cfg = make_profile_cfg(fam);
    So02Graph g = build_so02_graph(N, 1, 4242ULL, cfg.p2.base.b_angle_jitter);
    GraphStats gs = analyze_graph(g);

    So04F12State fst;
    fst.init(g, cfg, 1001ULL);

    // Optional cue stimulation to exercise active plasticity + dendritic/VIP/novelty/boredom
    if (active_cue) {
        for (uint32_t t = 0; t < 20; ++t) {
            if (t <= 16) inject_so02_cue(g, fst.p2.s, 0, t, 1.0f);
            step_so04_f12(g, fst, cfg, pool);
        }
    }

    // Warmup
    for (uint32_t w = 0; w < 20; ++w) {
        step_so04_f12(g, fst, cfg, pool);
    }

    // End-to-end fused step_so04_f12 timing
    auto t0 = Clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        step_so04_f12(g, fst, cfg, pool);
    }
    auto t1 = Clock::now();
    double e2e_ms = elapsed_ms(t0, t1);
    double steps_per_sec = (steps * 1000.0) / e2e_ms;
    double ms_per_step = e2e_ms / steps;

    // Phased breakdown
    So04F12State fst2;
    fst2.init(g, cfg, 1001ULL);
    if (active_cue) {
        for (uint32_t t = 0; t < 20; ++t) {
            if (t <= 16) inject_so02_cue(g, fst2.p2.s, 0, t, 1.0f);
            step_so04_f12(g, fst2, cfg, pool);
        }
    }
    PhaseProfile pp = profile_phases(g, fst2, cfg, pool, steps);
    double phase_sum = pp.gather_ms + pp.dyn_ms + pp.plast_ms + pp.swap_ms;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== N=" << N << " | " << cfg.name
              << " | mode=" << (active_cue ? "active_cue" : "quiet_idle")
              << " | threads=" << pool.num_threads()
              << " | edges=" << gs.total_edges << " (ek8=" << gs.ek8_edges << ") ===\n";
    std::cout << "  fused step_so04_f12: " << steps << " steps in " << e2e_ms << " ms"
              << " -> " << ms_per_step << " ms/step | " << steps_per_sec << " arm-steps/sec\n";
    std::cout << "  phased breakdown (per-step): total=" << (phase_sum / steps) << " ms"
              << " | gather=" << (pp.gather_ms / steps) << " ms (" << (100.0 * pp.gather_ms / phase_sum) << "%)"
              << " | dend/vip/nov/bore+dyn=" << (pp.dyn_ms / steps) << " ms (" << (100.0 * pp.dyn_ms / phase_sum) << "%)"
              << " | plasticity(ek8)=" << (pp.plast_ms / steps) << " ms (" << (100.0 * pp.plast_ms / phase_sum) << "%)"
              << " | swap=" << (pp.swap_ms / steps) << " ms (" << (100.0 * pp.swap_ms / phase_sum) << "%)"
              << " | 1-barrier_sync=" << (pp.sync_ms / steps) << " ms\n";
    std::cout << "  peak_rss_mib=" << get_peak_rss_mib() << "\n";
}

} // namespace

int main() {
    uint32_t hw = std::thread::hardware_concurrency();
    exp0012::PersistentPool pool_mt(hw);
    exp0012::PersistentPool pool_1t(1);

    std::cout << "SO-05 CPU Profile (step_so04_f12) | hw_threads=" << hw << "\n";
    // N=16384
    run_bench_case(16384, exp0012::So04Family::SO04_DUALCOMP_P2, 400, true, pool_mt);
    run_bench_case(16384, exp0012::So04Family::SO04_DUALCOMP_P2, 400, false, pool_mt);
    run_bench_case(16384, exp0012::So04Family::SO04_F12_QUIET,   400, true, pool_mt);
    run_bench_case(16384, exp0012::So04Family::SO04_DUALCOMP_P2, 100, true, pool_1t);

    // N=65536
    run_bench_case(65536, exp0012::So04Family::SO04_DUALCOMP_P2, 150, true, pool_mt);
    run_bench_case(65536, exp0012::So04Family::SO04_DUALCOMP_P2, 150, false, pool_mt);
    run_bench_case(65536, exp0012::So04Family::SO04_F12_QUIET,   150, true, pool_mt);
    run_bench_case(65536, exp0012::So04Family::SO04_DUALCOMP_P2, 50,  true, pool_1t);

    return 0;
}
