#include "so03_track_d.hpp"
#include "so03_a4_slowrep.hpp"
#include "so03_a5_twopool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

struct TransSummary {
    int ev = 0;
    double H = 0.0;
    double D_dir = 0.0;
    int latched = 0;
};

static TransSummary summarize_contig(const ContiguousEventDetector& det,
                                     const std::array<int, 4>& fwd_next) {
    TransSummary s;
    s.ev = static_cast<int>(det.events.size());
    s.latched = static_cast<int>(det.latched_count);
    if (det.events.empty()) return s;
    int counts[4] = {0, 0, 0, 0};
    for (const auto& ev : det.events) counts[ev.winner]++;
    double tot = static_cast<double>(det.events.size());
    for (int k = 0; k < 4; ++k) {
        if (counts[k] > 0) {
            double p = counts[k] / tot;
            s.H -= p * std::log2(p);
        }
    }
    int fwd_c = 0, rev_c = 0;
    std::array<int, 4> rev_next = {};
    for (int k = 0; k < 4; ++k) rev_next[fwd_next[k]] = k;
    for (size_t i = 1; i < det.events.size(); ++i) {
        int a = det.events[i - 1].winner, b = det.events[i].winner;
        if (b == fwd_next[a]) fwd_c++;
        else if (b == rev_next[a]) rev_c++;
    }
    int n_tr = static_cast<int>(det.events.size()) - 1;
    if (n_tr > 0) s.D_dir = static_cast<double>(fwd_c - rev_c) / n_tr;
    return s;
}

// Pooled M5 step for fast N=65536 comparison
static bool step_m5_pooled(const So02Graph& g, So02P2State& p2, const So02P2Config& pc,
                           PersistentPool& pool, So02Intervention iv = So02Intervention::NONE,
                           uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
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

    std::atomic<bool> ok{true};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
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
                float vn = std::clamp(0.95f * st.v[i] + 0.16f * st.q[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            } else if (role >= 1 && role <= 4) {
                int a_idx = static_cast<int>(role) - 1;
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f, inter_drive = 0.0f;
                int c_in = 0, c_s = 0, c_b = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) { sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j]; sens_q += st.q[j]; sens_v += st.v[j]; ++c_s; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_x += st.a[j]; bg_m += st.m[j]; ++c_b; }
                    else if (ek == 8 && iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                        inter_drive += st.w_e[e] * st.e_fast[j];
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
                coinc = (coinc > 0.20f) ? (cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

                float sens_gate = 1.0f, sens_ff_inh = 0.0f;
                float s_pres = std::max(sa, std::max(sens_r, sens_m));
                if (s_pres > 0.04f) sens_gate = std::max(0.0f, 1.0f - 10.0f * (s_pres - 0.04f));
                if (sa > 0.08f && coinc <= 0.0f && st.a[i] > 0.08f) sens_ff_inh = 0.65f;

                float bg_in_a = bg_in, bg_m_a = bg_m;
                if (iv == So02Intervention::CUT_BG_TO_A) { bg_in_a = 0.0f; bg_m_a = 0.0f; bg_x = 0.0f; }
                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);

                float rexc = st.r_exc[i], endo_in = 0.0f;
                if (c.endo_bg_gain > 0.0f && bg_in_a > 0.05f) {
                    float bg_gate = std::min(1.0f, bg_in_a / 0.45f);
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    endo_in = sens_gate * ready * bg_gate * (c.endo_bg_gain * rexc * local_pos);
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_disch_decay * rexc;
                else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
                else if (bg_in_a > 0.05f) rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in_a * ready * (1.0f - rexc));

                float bg_gate_p = (bg_in_a > 0.05f) ? std::min(1.0f, bg_in_a / 0.45f) : 0.0f;
                float plastic_in = sens_gate * ready * bg_gate_p * c.w_drive_gain * inter_drive;
                if (iv == So02Intervention::SHUFFLE_INTER_A && shuf_target_a == a_idx) {
                    plastic_in = sens_gate * ready * bg_gate_p * shuf_drive_mag;
                }
                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + plastic_in
                                     + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term - sens_ff_inh);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float qn = std::clamp((1.0f - c.a_fatigue_recov) * fat_q + c.a_fatigue_rate * std::max(0.0f, u - cfg.rec_fatigue_th), 0.0f, 1.0f);
                float act_exc = std::max(0.0f, u - c.e_act_thresh);
                float efn = std::clamp(c.e_fast_decay * st.e_fast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * st.e_slow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);

                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = efn; st.e_slow_n[i] = esn; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = rexc_n;

                if (iv != So02Intervention::FREEZE_PLASTICITY) {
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
                                dw += (pc.m5_eta_fast * ef_eff + pc.m5_eta_slow * es_eff) * post_exc * (1.0f - w);
                            }
                        }
                        st.w_e[e] = std::clamp(w + dw, 0.0f, 1.0f);
                        w_sum += st.w_e[e];
                    }
                    if (w_sum > pc.m5_w_budget) {
                        float sc_f = pc.m5_w_budget / w_sum;
                        for (uint64_t e = e0; e < e1; ++e) if (g.edge_kind[e] == 8) st.w_e[e] *= sc_f;
                    }
                }
            } else if (role == 6 || role == 7) {
                bool is_ea = (role == 6);
                int8_t em_kind = is_ea ? 4 : 6;
                float nbr_x = 0.0f, nbr_y = 0.0f, emit_x = 0.0f, emit_y = 0.0f;
                int c_in = 0, c_em = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { nbr_x += st.a[j]; nbr_y += st.r[j]; ++c_in; }
                    else if (ek == em_kind) {
                        float act = std::max(0.0f, st.a[j] - scfg.emit_thresh);
                        if (act > 0.0f) {
                            int k = is_ea ? std::clamp(static_cast<int>(g.role[j]) - 1, 0, 3) : std::clamp(static_cast<int>(g.role[j]) - 8, 0, 3);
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
                float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, ex = 0.0f, ey = 0.0f;
                int c_in = 0, c_b = 0, c_e = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                    else if (ek == 5 && iv != So02Intervention::CUT_A_TO_B) { ex += st.a[j]; ey += st.r[j]; ++c_e; }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }
                if (c_e > 0) { ex /= c_e; ey /= c_e; }
                float emag = (c_e > 0) ? std::hypot(ex, ey) : 0.0f;
                float p_new = (emag > c.b_pcoinc_em_th)
                    ? std::min(1.0f, st.p_coinc[i] + c.b_pcoinc_rate * (emag - c.b_pcoinc_em_th + 0.05f))
                    : (c.b_pcoinc_decay * st.p_coinc[i]);
                float ext_in = 0.0f;
                if (c_e > 0 && emag > 1e-4f) {
                    float ctx_sig = bg_m + scfg.b_ctx_amp_weight * std::max(0.0f, bg_in - local_tonic);
                    float psi = b_base_ang[b_idx] + g.angle_jitter[i] + c.b_ctx_rot_gain * ctx_sig;
                    float proj = (ex * std::cos(psi) + ey * std::sin(psi)) / emag;
                    float tune = (proj > 0.0f) ? std::pow(proj, scfg.b_receptive_sharp) : 0.0f;
                    float raw = emag * p_new * p_new * tune * c.b_pcoinc_scale;
                    if (raw > c.b_pcoinc_th) ext_in = scfg.b_in_gain * (raw - c.b_pcoinc_th);
                }
                float bg_eff = scfg.b_bg_to_rec * (0.4f * bg_in + 1.4f * bg_m);
                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float drive = jit * (ext_in + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - cfg.rec_fatigue_gain * fat_q * fat_q);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float qn = std::clamp((1.0f - c.b_fatigue_recov) * fat_q + c.b_fatigue_rate * std::max(0.0f, u - cfg.rec_fatigue_th), 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = p_new; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            } else if (role == 5 || role == 12) {
                float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 3) { rec_mod += st.a[j] + 0.7f * st.m[j]; ++c_rm; }
                    else { float xj = st.a[j], yj = st.r[j]; sx += (xj - x); sy += (yj - y); nbr_amp += std::hypot(xj, yj); ++c_bg; }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;
                float r2b_gain = (role == 5) ? cfg.rec_to_bg : scfg.b_rec_to_bg;
                float rm_eff = r2b_gain * rec_mod, rm_rad = g0.rec_to_bg_rad_scale * rm_eff;
                float r2 = x * x + y * y, amp = std::sqrt(r2);
                float sparse_boost = (g0.bg_sparse_boost > 0.0f && nbr_amp > 0.05f && nbr_amp < g0.bg_sparse_target)
                                     ? (g0.bg_sparse_boost * (1.0f - fat_v) * (g0.bg_sparse_target - nbr_amp)) : 0.0f;
                float homeo = -cfg.bg_fatigue_gain * fat_v - cfg.bg_amp_inh * nbr_amp
                              - g0.bg_amp_inh_quad * nbr_amp * nbr_amp - g0.bg_m_inh_rad * st.m[i] + sparse_boost;
                float rad = (cfg.bg_rad_base + rm_rad + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rm_eff);
                float csx = use_frust ? (cos_frust * sx - sin_frust * sy) : sx;
                float csy = use_frust ? (sin_frust * sx + cos_frust * sy) : sy;
                float xn = std::clamp(x + 0.10f * (rad * x - om * y + cfg.bg_diff * csx), -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * (om * x + rad * y + cfg.bg_diff * csy), -1.5f, 1.5f);
                float m_dec = (role == 12) ? scfg.b_bg_m_decay : cfg.bg_m_decay;
                float m_rat = (role == 12) ? scfg.b_bg_m_rate  : 0.14f;
                float mn = std::clamp(m_dec * st.m[i] + m_rat * rm_eff, 0.0f, 1.0f);
                float vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * std::max(0.0f, amp - cfg.bg_fatigue_th), 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            }
            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i])) lok = false;
        }
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });
    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    st.e_fast.swap(st.e_fast_n); st.e_slow.swap(st.e_slow_n);
    st.p_coinc.swap(st.p_coinc_n); st.s_slow.swap(st.s_slow_n); st.r_exc.swap(st.r_exc_n);
    st.step_count++;
    return ok.load(std::memory_order_relaxed);
}

// Track D runner (from so03_screen_d.cpp)
template <typename StateT, typename StepFn, typename GetStateFn>
static std::array<TrackDArmRes, 7> run_track_d(
    const So02Graph& g, const StateT& base, StepFn&& step_fn, GetStateFn&& get_s,
    const TrackDConfig& tc, uint64_t seed)
{
    std::array<TrackDArmRes, 7> totals{};
    const std::vector<std::array<int, 4>> perms = {{0,1,2,3}, {1,2,3,0}, {2,3,0,1}, {3,0,1,2}};
    const int n_trials = 8;

    for (size_t vi = 0; vi < perms.size(); ++vi) {
        int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
        uint64_t vb = seed + 300000 + vi * 80000;

        StateT exp = base;
        uint64_t sc = vb;
        auto cue_exp = [&](int br) {
            for (uint32_t t = 0; t < 105; ++t) {
                if (t <= 16) inject_so02_cue(g, get_s(exp), br, t, 1.0f);
                step_fn(exp, So02Intervention::NONE, sc++, -1, 0.24f);
            }
            sc += 95;
        };
        for (int rep = 0; rep < 3; ++rep) {
            cue_exp(X); cue_exp(Y);
            for (uint32_t t = 0; t < 550; ++t) step_fn(exp, So02Intervention::CUT_BG_TO_A, sc++, -1, 0.24f);
            cue_exp(Y); cue_exp(Z);
            for (uint32_t t = 0; t < 550; ++t) step_fn(exp, So02Intervention::CUT_BG_TO_A, sc++, -1, 0.24f);
            cue_exp(W);
            for (uint32_t t = 0; t < 550; ++t) step_fn(exp, So02Intervention::CUT_BG_TO_A, sc++, -1, 0.24f);
        }

        auto run_sil = [&](uint32_t t_sil, So02Intervention iv, uint64_t sb) -> StateT {
            StateT st = exp;
            for (uint32_t t = 0; t < t_sil; ++t) step_fn(st, iv, sb + t, -1, 0.24f);
            return st;
        };
        StateT st_int = run_sil(3500, So02Intervention::NONE,        vb + 20000);
        StateT st_cut = run_sil(3500, So02Intervention::CUT_INTER_A, vb + 30000);
        StateT st_pas = run_sil(3500, So02Intervention::CUT_BG_TO_A, vb + 40000);
        StateT st_no  = run_sil(0,    So02Intervention::NONE,        vb + 10000);

        std::vector<std::vector<int>> intact_pos_traj(n_trials, std::vector<int>(tc.trial_steps, X));
        auto run_closed_loop = [&](const StateT& st_in, bool is_no_idle, bool actuator_conn,
                                   bool sham_yoked, So02Intervention test_iv, uint64_t ps,
                                   bool record_traj, TrackDArmRes& arm_out) {
            StateT cur = st_in;
            int harv_cnt = 0, fm_z_cnt = 0, fa_w_cnt = 0;
            double lat_sum = 0.0, e_sum = 0.0;
            for (int tr = 0; tr < n_trials; ++tr) {
                if (!is_no_idle || tr > 0) {
                    for (uint32_t w = 0; w < 220; ++w) {
                        auto sm = sample_ab_means(g, get_s(cur));
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        step_fn(cur, So02Intervention::NONE, ps + tr * 500 + w, -1, 0.24f);
                    }
                }
                MotorPortState mp;
                mp.reset(X);
                for (uint32_t t = 0; t < tc.trial_steps; ++t) {
                    if (t <= 16 && mp.pos == X) inject_so02_cue(g, get_s(cur), X, t, 1.0f);
                    else if (t >= tc.win_start && t <= tc.win_end && mp.pos == Z) {
                        if (!mp.in_contact) { mp.in_contact = true; mp.contact_t_rel = 0; }
                        if (mp.contact_t_rel <= 16) {
                            mp.sa_contact_energy += inject_so02_cue(g, get_s(cur), Z, mp.contact_t_rel, 1.0f);
                            mp.contact_t_rel++;
                        }
                    }
                    step_fn(cur, test_iv, ps + 10000 + tr * 500 + t, -1, 0.24f);
                    auto sm = sample_ab_means(g, get_s(cur));
                    if (sham_yoked) {
                        int raw_p = intact_pos_traj[tr][t];
                        int sham_p = (raw_p == Z) ? W : ((raw_p == W) ? Z : raw_p);
                        if (sham_p != mp.pos && mp.first_move < 0) mp.first_move = sham_p;
                        mp.pos = sham_p;
                    } else {
                        mp.update_motor(sm, tc, actuator_conn);
                    }
                    if (record_traj) intact_pos_traj[tr][t] = mp.pos;
                    if (t >= tc.win_start && t <= tc.win_end) {
                        if (mp.pos == Z && !mp.harvested) { mp.harvested = true; mp.harvest_t = static_cast<int>(t); }
                        if (mp.pos == W) mp.moved_to_w = true;
                    }
                }
                if (mp.harvested) { harv_cnt++; lat_sum += mp.harvest_t; }
                if (mp.first_move == Z) fm_z_cnt++;
                if (mp.moved_to_w) fa_w_cnt++;
                e_sum += mp.sa_contact_energy;
            }
            arm_out.harvest_rate  += static_cast<double>(harv_cnt) / n_trials;
            arm_out.first_move_z  += static_cast<double>(fm_z_cnt) / n_trials;
            arm_out.false_alarm_w += static_cast<double>(fa_w_cnt) / n_trials;
            arm_out.mean_lat_z    += (harv_cnt > 0) ? (lat_sum / harv_cnt) : 0.0;
            arm_out.sa_energy     += e_sum / n_trials;
        };

        run_closed_loop(st_int, false, true,  false, So02Intervention::NONE,       vb + 100000, true,  totals[0]);
        run_closed_loop(st_int, false, false, false, So02Intervention::NONE,       vb + 200000, false, totals[1]);
        run_closed_loop(st_int, false, false, true,  So02Intervention::NONE,       vb + 300000, false, totals[2]);
        run_closed_loop(st_int, false, true,  false, So02Intervention::CUT_A_TO_B, vb + 400000, false, totals[3]);
        run_closed_loop(st_cut, false, true,  false, So02Intervention::NONE,       vb + 500000, false, totals[4]);
        run_closed_loop(st_pas, false, true,  false, So02Intervention::NONE,       vb + 600000, false, totals[5]);
        run_closed_loop(st_no,  true,  true,  false, So02Intervention::NONE,       vb + 700000, false, totals[6]);
    }
    double inv = 1.0 / perms.size();
    for (auto& a : totals) {
        a.harvest_rate *= inv; a.first_move_z *= inv; a.false_alarm_w *= inv;
        a.mean_lat_z *= inv; a.sa_energy *= inv;
    }
    return totals;
}

// Generic N=65,536 Discovery Screen
struct Screen65kRes {
    double aged_minA = 0, aged_meanA = 0, aged_acc = 0, aged_4of4 = 0;
    TransSummary g1_cold, h_none, h_shuf, p1_fwd, p1_rev, p2_fwd, p2_rev;
    double g2_rx_diff = 0, g2_interact = 0;
    double g4_ua_no = 0, g4_ua_int = 0, g4_ua_cut = 0, g4_ua_pas = 0, g4_ua_shuf = 0;
    double g4_ub_no = 0, g4_ub_int = 0, g4_ub_cut = 0, g4_ub_pas = 0, g4_ub_shuf = 0;
    double g4_ratio = 0;
    TransSummary cr_sil1, cr_sil2;
    double cr_minA = 0, cr_acc = 0;
};

template <typename StateT, typename StepFn, typename GetStateFn, typename ExtractWFn>
static Screen65kRes run_65k_model(
    const So02Graph& g, const StateT& base, StepFn&& step_fn, GetStateFn&& get_s,
    ExtractWFn&& ext_w, uint64_t seed)
{
    Screen65kRes out;

    auto cue_m = [&](StateT& st, int br, uint32_t steps, uint64_t sb) {
        for (uint32_t t = 0; t < steps; ++t) {
            if (t <= 16) inject_so02_cue(g, get_s(st), br, t, 1.0f);
            step_fn(st, So02Intervention::NONE, sb + t, -1, 0.24f);
        }
    };

    auto probe_aged = [&](const StateT& st_in, uint64_t sb, double& out_min, double& out_mean, double& out_acc, double& out_4of4) {
        StateT anchor = st_in;
        bool in_ev = false; uint32_t low_cnt = 0;
        for (uint32_t t = 0; t < 400; ++t) {
            auto sm = sample_ab_means(g, get_s(anchor));
            double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
            if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
            else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
            step_fn(anchor, So02Intervention::NONE, sb + t, -1, 0.24f);
        }
        const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
        out_min = 1e9; double sum_a = 0; int ok_cnt = 0, p4 = 0;
        for (size_t pi = 0; pi < waits.size(); ++pi) {
            StateT ph = anchor;
            for (uint32_t w = 0; w < waits[pi]; ++w) step_fn(ph, So02Intervention::NONE, sb + 1000 + pi * 100 + w, -1, 0.24f);
            int br_w = 0;
            for (int br = 0; br < 4; ++br) {
                StateT pr = ph;
                double best_a = -1e9; int best_aw = -1;
                for (uint32_t t = 0; t <= 55; ++t) {
                    if (t <= 16) inject_so02_cue(g, get_s(pr), br, t, 1.0f);
                    if (t >= 18 && t <= 42) {
                        auto sm = sample_ab_means(g, get_s(pr));
                        double a1 = sm.a[br], a2 = 0.0;
                        int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                        for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                        if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                    }
                    step_fn(pr, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t, -1, 0.24f);
                }
                out_min = std::min(out_min, best_a);
                sum_a += best_a;
                if (best_aw == br && best_a > 0.0) { ok_cnt++; br_w++; }
            }
            if (br_w == 4) p4++;
        }
        out_mean = sum_a / 16.0; out_acc = ok_cnt / 16.0; out_4of4 = static_cast<double>(p4);
    };

    // 1. G1 Cold_6k + G2 Replay (t=0)
    {
        StateT st = base;
        ContiguousEventDetector d_cold;
        for (uint32_t t = 0; t < 6000; ++t) {
            step_fn(st, So02Intervention::NONE, seed + 800000 + t, -1, 0.24f);
            d_cold.update(t, sample_ab_means(g, get_s(st)));
        }
        d_cold.finalize(6000);
        out.g1_cold = summarize_contig(d_cold, {1, 2, 3, 0});

        std::vector<uint32_t> ea_nodes;
        for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
        std::vector<std::vector<float>> rec_x(160), rec_y(160);
        StateT s_live = base;
        std::vector<std::array<double, 4>> live_b(160);
        for (uint32_t t = 0; t < 160; ++t) {
            if (t <= 16) inject_so02_cue(g, get_s(s_live), 0, t, 1.0f);
            rec_x[t].resize(ea_nodes.size()); rec_y[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                rec_x[t][k] = get_s(s_live).a[ea_nodes[k]];
                rec_y[t][k] = get_s(s_live).r[ea_nodes[k]];
            }
            step_fn(s_live, So02Intervention::NONE, seed + 86000 + t, -1, 0.24f);
            live_b[t] = sample_ab_means(g, get_s(s_live)).b;
        }
        auto replay_b = [&](float boost, std::vector<std::array<double, 4>>& out_b) {
            StateT sr = base;
            if (boost > 0.0f) for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 12) get_s(sr).m[i] = std::min(1.0f, get_s(sr).m[i] + boost);
            out_b.resize(160);
            for (uint32_t t = 0; t < 160; ++t) {
                if (t <= 16) inject_so02_cue(g, get_s(sr), 0, t, 1.0f);
                for (size_t k = 0; k < ea_nodes.size(); ++k) { get_s(sr).a[ea_nodes[k]] = rec_x[t][k]; get_s(sr).r[ea_nodes[k]] = rec_y[t][k]; }
                step_fn(sr, So02Intervention::NONE, seed + 86000 + t, -1, 0.24f);
                out_b[t] = sample_ab_means(g, get_s(sr)).b;
            }
        };
        std::vector<std::array<double, 4>> rep_base, rep_ctx;
        replay_b(0.0f, rep_base); replay_b(0.35f, rep_ctx);
        for (uint32_t t = 0; t < 160; ++t) for (int k = 0; k < 4; ++k) {
            out.g2_rx_diff  = std::max(out.g2_rx_diff,  std::abs(live_b[t][k] - rep_base[t][k]));
            out.g2_interact = std::max(out.g2_interact, std::abs(rep_ctx[t][k] - rep_base[t][k]));
        }
    }

    // 2. G3 (H_none, H_shuf, P1, P2, T_sil=2500)
    auto run_g3 = [&](const std::array<int, 4>& cyc, bool rev, bool shuf, bool none, uint64_t sb) -> TransSummary {
        std::array<int, 4> fwd_next = {};
        for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
        StateT st = base; uint64_t sc = sb;
        if (none) {
            for (uint32_t t = 0; t < 2100; ++t) step_fn(st, So02Intervention::NONE, sc++, -1, 0.24f);
        } else {
            std::vector<int> seq;
            if (shuf) { std::array<int, 20> bal = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2}; for (int idx : bal) seq.push_back(cyc[idx]); }
            else { for (int r = 0; r < 5; ++r) { if (!rev) for (int k = 0; k < 4; ++k) seq.push_back(cyc[k]); else for (int k = 3; k >= 0; --k) seq.push_back(cyc[k]); } }
            for (int c : seq) { cue_m(st, c, 105, sc); sc += 200; }
        }
        ContiguousEventDetector det;
        for (uint32_t t = 0; t < 2500; ++t) { step_fn(st, So02Intervention::NONE, sc++, -1, 0.24f); det.update(t, sample_ab_means(g, get_s(st))); }
        det.finalize(2500);
        return summarize_contig(det, fwd_next);
    };
    out.h_none = run_g3({0,2,1,3}, false, false, true,  seed + 100000);
    out.h_shuf = run_g3({0,2,1,3}, false, true,  false, seed + 120000);
    out.p1_fwd = run_g3({0,2,1,3}, false, false, false, seed + 140000);
    out.p1_rev = run_g3({0,2,1,3}, true,  false, false, seed + 160000);
    out.p2_fwd = run_g3({2,0,3,1}, false, false, false, seed + 180000);
    out.p2_rev = run_g3({2,0,3,1}, true,  false, false, seed + 200000);

    // 3. G4 Std550 (V_A, V_B)
    {
        std::vector<std::array<int, 4>> vars = {{0,1,2,3}, {1,2,3,0}};
        for (size_t vi = 0; vi < vars.size(); ++vi) {
            int X = vars[vi][0], Y = vars[vi][1], Z = vars[vi][2], W = vars[vi][3];
            uint64_t vb = seed + 300000 + vi * 80000;
            StateT exp = base; uint64_t sc = vb;
            for (int rep = 0; rep < 3; ++rep) {
                cue_m(exp, X, 105, sc); sc += 200; cue_m(exp, Y, 105, sc); sc += 200;
                for (uint32_t t = 0; t < 550; ++t) step_fn(exp, So02Intervention::CUT_BG_TO_A, sc++, -1, 0.24f);
                cue_m(exp, Y, 105, sc); sc += 200; cue_m(exp, Z, 105, sc); sc += 200;
                for (uint32_t t = 0; t < 550; ++t) step_fn(exp, So02Intervention::CUT_BG_TO_A, sc++, -1, 0.24f);
                cue_m(exp, W, 105, sc); sc += 200;
                for (uint32_t t = 0; t < 550; ++t) step_fn(exp, So02Intervention::CUT_BG_TO_A, sc++, -1, 0.24f);
            }
            auto run_sil = [&](uint32_t t_sil, So02Intervention iv, uint64_t sb) -> StateT {
                StateT st = exp; Rng srng(sb ^ 0x9999ULL); int cur_shuf = -1, shuf_rem = 0;
                for (uint32_t t = 0; t < t_sil; ++t) {
                    int tgt = -1;
                    if (iv == So02Intervention::SHUFFLE_INTER_A) {
                        if (shuf_rem <= 0) { if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; } else cur_shuf = -1; }
                        else shuf_rem--;
                        tgt = cur_shuf;
                    }
                    step_fn(st, iv, sb + t, tgt, 0.30f);
                }
                return st;
            };
            auto probe_arm = [&](const StateT& st_in, bool is_no_idle, uint64_t ps, double& ua_s, double& ub_s) {
                double s_ua = 0, s_ub = 0; StateT cur = st_in; int bz = (Z + 3) % 4, bw = (W + 3) % 4;
                for (int ph = 0; ph < 2; ++ph) {
                    if (!is_no_idle || ph > 0) {
                        for (uint32_t w = 0; w < 220; ++w) {
                            auto sm = sample_ab_means(g, get_s(cur));
                            if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                            step_fn(cur, So02Intervention::NONE, ps + ph * 800 + w, -1, 0.24f);
                        }
                    }
                    StateT sp = cur, snp = cur;
                    double za = 0, wa = 0, zan = 0, wan = 0, zb = 0, wb = 0, zbn = 0, wbn = 0;
                    for (uint32_t t = 0; t < 225; ++t) {
                        if (t <= 16) inject_so02_cue(g, get_s(sp), X, t, 1.0f);
                        step_fn(sp, So02Intervention::NONE, ps + 3000 + ph * 800 + t, -1, 0.24f);
                        step_fn(snp, So02Intervention::NONE, ps + 3000 + ph * 800 + t, -1, 0.24f);
                        if (t >= 60 && t <= 220) {
                            auto mp = sample_ab_means(g, get_s(sp)), mnp = sample_ab_means(g, get_s(snp));
                            if (t <= 160) { za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]); zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]); }
                            zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]); zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                        }
                    }
                    s_ua += ((za - zan) - (wa - wan)); s_ub += ((zb - zbn) - (wb - wbn));
                    for (uint32_t adv = 0; adv < 80; ++adv) step_fn(cur, So02Intervention::NONE, ps + 6000 + ph * 800 + adv, -1, 0.24f);
                }
                ua_s = s_ua / 2.0; ub_s = s_ub / 2.0;
            };
            StateT st_no = run_sil(0, So02Intervention::NONE, vb + 10000);
            StateT st_int = run_sil(3500, So02Intervention::NONE, vb + 20000);
            StateT st_cut = run_sil(3500, So02Intervention::CUT_INTER_A, vb + 30000);
            StateT st_pas = run_sil(3500, So02Intervention::CUT_BG_TO_A, vb + 40000);
            StateT st_shuf = run_sil(3500, So02Intervention::SHUFFLE_INTER_A, vb + 50000);
            auto wf = ext_w(st_int); out.g4_ratio += wf[X][Z] / std::max(1e-4, wf[X][W]);
            double ua, ub;
            probe_arm(st_no, true, vb + 10000, ua, ub); out.g4_ua_no += ua; out.g4_ub_no += ub;
            probe_arm(st_int, false, vb + 20000, ua, ub); out.g4_ua_int += ua; out.g4_ub_int += ub;
            probe_arm(st_cut, false, vb + 30000, ua, ub); out.g4_ua_cut += ua; out.g4_ub_cut += ub;
            probe_arm(st_pas, false, vb + 40000, ua, ub); out.g4_ua_pas += ua; out.g4_ub_pas += ub;
            probe_arm(st_shuf, false, vb + 50000, ua, ub); out.g4_ua_shuf += ua; out.g4_ub_shuf += ub;
        }
        out.g4_ua_no *= 0.5; out.g4_ua_int *= 0.5; out.g4_ua_cut *= 0.5; out.g4_ua_pas *= 0.5; out.g4_ua_shuf *= 0.5;
        out.g4_ub_no *= 0.5; out.g4_ub_int *= 0.5; out.g4_ub_cut *= 0.5; out.g4_ub_pas *= 0.5; out.g4_ub_shuf *= 0.5;
        out.g4_ratio *= 0.5;
    }

    // 4. Cross-Regime + Aged_INTACT
    {
        const std::array<int, 4> canon_fwd = {1, 2, 3, 0};
        StateT st = base; uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { cue_m(st, c, 105, sc); sc += 200; }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 3000; ++t) { step_fn(st, So02Intervention::NONE, sc++, -1, 0.24f); d1.update(t, sample_ab_means(g, get_s(st))); }
        d1.finalize(3000); out.cr_sil1 = summarize_contig(d1, canon_fwd);
        double dummy_b;
        probe_aged(st, seed + 720000, out.aged_minA, out.aged_meanA, out.aged_acc, out.aged_4of4);

        for (int r = 0; r < 8; ++r) for (int c : {3,2,1,0}) { cue_m(st, c, 105, sc); sc += 200; }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 3500; ++t) { step_fn(st, So02Intervention::NONE, sc++, -1, 0.24f); d2.update(t, sample_ab_means(g, get_s(st))); }
        d2.finalize(3500); out.cr_sil2 = summarize_contig(d2, canon_fwd);
        probe_aged(st, seed + 740000, out.cr_minA, dummy_b, out.cr_acc, dummy_b);
    }

    return out;
}

} // namespace

int main() {
    PersistentPool pool(18, true);
    auto t0 = std::chrono::steady_clock::now();

    // ==================== PART 1: Track D on A5_v4_bal (N=16384, seeds 4001, 4002) ====================
    {
        TrackDConfig tc;
        const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};
        const std::array<const char*, 7> arm_names = {
            "INTACT_SILENCE", "OPEN_LOOP", "SHAM_ACTUATOR", "CUT_A_TO_B",
            "CUT_INTER_A", "PASSIVE_ELAPSED", "NO_IDLE"
        };
        FamilyA5Config cfg = family_a5_default();
        cfg.rep_th = 0.18f; cfg.rep_span = 0.14f; cfg.U_stp = 0.65f;
        cfg.eta_ltd_nov = 0.065f; cfg.c_eta_h_fast = 0.70f;

        std::array<TrackDArmRes, 7> avg{};
        for (uint64_t sd : seeds) {
            So02Graph g = build_so02_graph(16384, 1, sd, cfg.p2.base.b_angle_jitter);
            FamilyA5State base; base.init(g, cfg, sd + 111);
            for (uint32_t t = 0; t < 1800; ++t) step_family_a5(g, base, cfg, pool, So02Intervention::FREEZE_PLASTICITY, sd + 1000 + t);
            auto res = run_track_d(g, base,
                [&](FamilyA5State& st, So02Intervention iv, uint64_t rs, int tgt, float mag) { step_family_a5(g, st, cfg, pool, iv, rs, tgt, mag); },
                [](FamilyA5State& st) -> So02State& { return st.p2.s; }, tc, sd);
            for (int k = 0; k < 7; ++k) {
                avg[k].harvest_rate += res[k].harvest_rate; avg[k].first_move_z += res[k].first_move_z;
                avg[k].false_alarm_w += res[k].false_alarm_w; avg[k].mean_lat_z += res[k].mean_lat_z; avg[k].sa_energy += res[k].sa_energy;
            }
        }
        std::printf("=== PART 1: Track D on A5_v4_bal (N=16384, seeds 4001, 4002, V_A..V_D) ===\n");
        for (int k = 0; k < 7; ++k) {
            std::printf("  %-16s | harvest=%.3f | firstZ=%.3f | falseW=%.3f | latZ=%.1f | SA_energy=%.2f\n",
                        arm_names[k], avg[k].harvest_rate * 0.5, avg[k].first_move_z * 0.5,
                        avg[k].false_alarm_w * 0.5, avg[k].mean_lat_z * 0.5, avg[k].sa_energy * 0.5);
        }
        std::fflush(stdout);
    }

    // ==================== PART 2: N=65,536 Discovery Screen (seed 4001, V_A, V_B) ====================
    std::printf("\n=== PART 2: N=65536 Discovery Screen (seed 4001, V_A, V_B) ===\n");
    const uint64_t sd65 = 4001ULL;

    auto print_65k = [](const char* name, const Screen65kRes& r) {
        std::printf("\n[%s]\n", name);
        std::printf("  Aged_INTACT: minA=%.3f meanA=%.3f acc=%.3f 4of4=%.0f | CR: Sil1=%.3f -> Sil2=%.3f (CR_minA=%.3f acc=%.3f)\n",
                    r.aged_minA, r.aged_meanA, r.aged_acc, r.aged_4of4, r.cr_sil1.D_dir, r.cr_sil2.D_dir, r.cr_minA, r.cr_acc);
        std::printf("  G3(2500): Hn(D=%.3f H=%.2f) Hs(D=%.3f H=%.2f) | P1(f=%.3f H=%.2f r=%.3f) P2(f=%.3f H=%.2f r=%.3f)\n",
                    r.h_none.D_dir, r.h_none.H, r.h_shuf.D_dir, r.h_shuf.H,
                    r.p1_fwd.D_dir, r.p1_fwd.H, r.p1_rev.D_dir, r.p2_fwd.D_dir, r.p2_fwd.H, r.p2_rev.D_dir);
        std::printf("  G4_Std550: UA(no=%.3f int=%.3f cut=%.3f pas=%.3f shuf=%.3f) UB(no=%.3f int=%.3f cut=%.3f pas=%.3f shuf=%.3f) xz/w=%.2fx\n",
                    r.g4_ua_no, r.g4_ua_int, r.g4_ua_cut, r.g4_ua_pas, r.g4_ua_shuf,
                    r.g4_ub_no, r.g4_ub_int, r.g4_ub_cut, r.g4_ub_pas, r.g4_ub_shuf, r.g4_ratio);
        std::printf("  G1_6k(ev=%d H=%.2f lat=%d) | G2_Replay(rx=%.4f interact=%.3f)\n",
                    r.g1_cold.ev, r.g1_cold.H, r.g1_cold.latched, r.g2_rx_diff, r.g2_interact);
        std::fflush(stdout);
    };

    // 1. M5_ref
    {
        So02P2Config cfg = so02_m5_default();
        So02Graph g = build_so02_graph(65536, 1, sd65, cfg.base.b_angle_jitter);
        So02P2State base; base.init(g, cfg, sd65 + 111);
        for (uint32_t t = 0; t < 1800; ++t) step_m5_pooled(g, base, cfg, pool, So02Intervention::FREEZE_PLASTICITY, sd65 + 1000 + t);
        auto r = run_65k_model(g, base,
            [&](So02P2State& st, So02Intervention iv, uint64_t rs, int tgt, float mag) { step_m5_pooled(g, st, cfg, pool, iv, rs, tgt, mag); },
            [](So02P2State& st) -> So02State& { return st.s; },
            [&](const So02P2State& st) { return extract_p2_total_w(g, st, cfg); }, sd65);
        print_65k("M5_ref_65k", r);
    }

    // 2. A4_v2_hiTh
    {
        FamilyA4Config cfg = family_a4_default();
        cfg.rep_decay = 0.0018f; cfg.rep_rate = 0.014f; cfg.rep_th = 0.28f; cfg.rep_gain = 2.00f;
        So02Graph g = build_so02_graph(65536, 1, sd65, cfg.p2.base.b_angle_jitter);
        FamilyA4State base; base.init(g, cfg, sd65 + 111);
        for (uint32_t t = 0; t < 1800; ++t) step_family_a4(g, base, cfg, pool, So02Intervention::FREEZE_PLASTICITY, sd65 + 1000 + t);
        auto r = run_65k_model(g, base,
            [&](FamilyA4State& st, So02Intervention iv, uint64_t rs, int tgt, float mag) { step_family_a4(g, st, cfg, pool, iv, rs, tgt, mag); },
            [](FamilyA4State& st) -> So02State& { return st.p2.s; },
            [&](const FamilyA4State& st) { return extract_p2_total_w(g, st.p2, cfg.p2); }, sd65);
        print_65k("A4_v2_hiTh_65k", r);
    }

    // 3. A5_v4_bal
    {
        FamilyA5Config cfg = family_a5_default();
        cfg.rep_th = 0.18f; cfg.rep_span = 0.14f; cfg.U_stp = 0.65f;
        cfg.eta_ltd_nov = 0.065f; cfg.c_eta_h_fast = 0.70f;
        So02Graph g = build_so02_graph(65536, 1, sd65, cfg.p2.base.b_angle_jitter);
        FamilyA5State base; base.init(g, cfg, sd65 + 111);
        for (uint32_t t = 0; t < 1800; ++t) step_family_a5(g, base, cfg, pool, So02Intervention::FREEZE_PLASTICITY, sd65 + 1000 + t);
        auto r = run_65k_model(g, base,
            [&](FamilyA5State& st, So02Intervention iv, uint64_t rs, int tgt, float mag) { step_family_a5(g, st, cfg, pool, iv, rs, tgt, mag); },
            [](FamilyA5State& st) -> So02State& { return st.p2.s; },
            [&](const FamilyA5State& st) { return extract_p2_total_w(g, st.p2, cfg.p2); }, sd65);
        print_65k("A5_v4_bal_65k", r);
    }

    auto t1 = std::chrono::steady_clock::now();
    std::printf("\nTotal elapsed: %.2f s\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
