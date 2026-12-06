#include "so03_family_b.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <numeric>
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
        int a = det.events[i - 1].winner;
        int b = det.events[i].winner;
        if (b == fwd_next[a]) fwd_c++;
        else if (b == rev_next[a]) rev_c++;
    }
    int n_tr = static_cast<int>(det.events.size()) - 1;
    if (n_tr > 0) s.D_dir = static_cast<double>(fwd_c - rev_c) / n_tr;
    return s;
}

// Unified runner wrapper for M4, M5 (via step_so02_p2 with pool threads) and Family B variants
enum class ModelKind { M4, M5, FB };

struct ModelSpec {
    std::string name;
    ModelKind kind;
    So02P2Config p2_cfg;
    So03FamilyBConfig fb_cfg;
};

struct AnyState {
    ModelKind kind;
    So02P2State p2;
    So03FamilyBState fb;

    void init(const So02Graph& g, const ModelSpec& ms, uint64_t seed) {
        kind = ms.kind;
        if (kind == ModelKind::FB) fb.init(g, ms.fb_cfg, seed);
        else p2.init(g, ms.p2_cfg, seed);
    }

    So02State& s() { return (kind == ModelKind::FB) ? fb.s : p2.s; }
    const So02State& s() const { return (kind == ModelKind::FB) ? fb.s : p2.s; }

    std::array<std::array<double, 4>, 4> extract_w(const So02Graph& g, const ModelSpec& ms) const {
        if (kind == ModelKind::FB) return extract_fb_total_w(g, fb);
        return extract_p2_total_w(g, p2, ms.p2_cfg);
    }
};

// Pooled M4/M5 step using PersistentPool for fast 16k comparison
static bool step_p2_pooled(const So02Graph& g, So02P2State& p2, const So02P2Config& pc,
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
                    if (s_pres > 0.04f) sens_gate = std::max(0.0f, 1.0f - 10.0f * (s_pres - 0.04f));
                    if (sa > 0.08f && coinc <= 0.0f && st.a[i] > 0.08f) sens_ff_inh = 0.65f;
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
                            float wf = st.w_e[e], wc = p2.w_cons[e], tg = p2.tag[e];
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
                            for (uint64_t e = e0; e < e1; ++e) if (g.edge_kind[e] == 8) st.w_e[e] *= sc_f;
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
                    else if (ek == 5 && iv != So02Intervention::CUT_A_TO_B) { ex += st.a[j]; ey += st.r[j]; ++c_e; }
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
                        if (!(role == 5 && iv == So02Intervention::CUT_REC_A_TO_BG_A)) rec_mod += st.a[j] + 0.7f * st.m[j];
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
                float homeo = -cfg.bg_fatigue_gain * fat_v - cfg.bg_amp_inh * nbr_amp
                              - g0.bg_amp_inh_quad * nbr_amp * nbr_amp - g0.bg_m_inh_rad * st.m[i] + sparse_boost;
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

static bool step_any(const So02Graph& g, AnyState& st, const ModelSpec& ms, PersistentPool& pool,
                     So02Intervention iv = So02Intervention::NONE, uint64_t rng_seed = 0,
                     int shuf_tgt = -1, float shuf_mag = 0.24f) {
    if (ms.kind == ModelKind::FB) {
        return step_family_b(g, st.fb, ms.fb_cfg, pool, iv, rng_seed, shuf_tgt, shuf_mag);
    }
    return step_p2_pooled(g, st.p2, ms.p2_cfg, pool, iv, rng_seed, shuf_tgt, shuf_mag);
}

static bool cue_any(const So02Graph& g, AnyState& st, const ModelSpec& ms, PersistentPool& pool,
                    int branch, uint32_t steps, uint64_t sb, float amp = 1.0f,
                    So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.s(), branch, t, amp);
        if (!step_any(g, st, ms, pool, iv, sb + t)) return false;
    }
    return true;
}

struct ScreenRes {
    // Test 1: G4 100% NONE
    double g4_ua_no = 0, g4_ua_int = 0, g4_ua_cut = 0, g4_ua_pas = 0, g4_ua_shuf = 0;
    double g4_ub_int_orig = 0, g4_ub_cut_orig = 0;
    double g4_ub_int_ext = 0, g4_ub_cut_ext = 0, g4_ub_pas_ext = 0, g4_ub_shuf_ext = 0;
    double g4_ub_int_cal = 0, g4_ub_cut_cal = 0, g4_ub_pas_cal = 0, g4_ub_shuf_cal = 0;
    double g4_wxz = 0, g4_wxw = 0, g4_ratio = 0;

    // Test 2: G3
    TransSummary h_none, h_shuf, p1_fwd, p1_rev, p2_fwd, p2_rev;

    // Test 3: Cross-Regime Reversal
    TransSummary cr_sil1, cr_sil2;

    // Test 4: G2 Replay & Non-Relay + r2b2r_del
    double tf_slow = 0, tf_fast = 0;
    double g2_rx_diff = 0, g2_interact = 0, g2_cut_bgb = 0, g2_cut_a2b = 0, g2_shuf_e = 0;
    double r2b2r_085 = 0, r2b2r_038 = 0;
};

static ScreenRes run_screen(const ModelSpec& ms, uint64_t seed, PersistentPool& pool) {
    ScreenRes out;
    const uint32_t N = 16384;
    const float b_jit = (ms.kind == ModelKind::FB) ? ms.fb_cfg.base.b_angle_jitter : ms.p2_cfg.base.b_angle_jitter;
    So02Graph g = build_so02_graph(N, 1, seed, b_jit);

    AnyState base;
    base.init(g, ms, seed + 111);
    for (uint32_t t = 0; t < 1800; ++t) {
        step_any(g, base, ms, pool, So02Intervention::FREEZE_PLASTICITY, seed + 1000 + t);
    }

    // --- Test 1: 100% NONE G4 (ZERO CUT_BG_TO_A in ITIs!) ---
    std::vector<std::array<int, 4>> g4_vars = {{0,1,2,3}, {1,2,3,0}, {2,3,0,1}, {3,0,1,2}};
    int n_g4 = static_cast<int>(g4_vars.size());
    for (size_t vi = 0; vi < g4_vars.size(); ++vi) {
        int X = g4_vars[vi][0], Y = g4_vars[vi][1], Z = g4_vars[vi][2], W = g4_vars[vi][3];
        uint64_t vb = seed + 300000 + vi * 80000;
        AnyState exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            cue_any(g, exp, ms, pool, X, 105, sc); sc += 200;
            cue_any(g, exp, ms, pool, Y, 105, sc); sc += 200;
            for (uint32_t t = 0; t < 550; ++t) step_any(g, exp, ms, pool, So02Intervention::NONE, sc++);
            cue_any(g, exp, ms, pool, Y, 105, sc); sc += 200;
            cue_any(g, exp, ms, pool, Z, 105, sc); sc += 200;
            for (uint32_t t = 0; t < 550; ++t) step_any(g, exp, ms, pool, So02Intervention::NONE, sc++);
            cue_any(g, exp, ms, pool, W, 105, sc); sc += 200;
            for (uint32_t t = 0; t < 550; ++t) step_any(g, exp, ms, pool, So02Intervention::NONE, sc++);
        }

        auto probe_arm = [&](const AnyState& st_in, bool is_no_idle, uint64_t ps,
                             double& ua_s, double& ub_orig, double& ub_ext, double& ub_cal) {
            double s_ua = 0, s_ub_orig = 0, s_ub_ext = 0, s_ub_cal = 0;
            AnyState cur = st_in;
            // Calibrate current BG_B readout mapping for Z vs W once per arm on a frozen copy
            int bz_cal = (Z + 3) % 4, bw_cal = (W + 3) % 4;
            {
                auto cal_peak = [&](int br) -> int {
                    AnyState sc_cal = cur;
                    double pk[4] = {0, 0, 0, 0};
                    for (uint32_t t = 0; t < 110; ++t) {
                        if (t <= 16) inject_so02_cue(g, sc_cal.s(), br, t, 1.0f);
                        step_any(g, sc_cal, ms, pool, So02Intervention::FREEZE_PLASTICITY, ps + 9000 + t);
                        if (t >= 20) {
                            auto sm = sample_ab_means(g, sc_cal.s());
                            for (int k = 0; k < 4; ++k) pk[k] = std::max(pk[k], sm.b[k]);
                        }
                    }
                    return static_cast<int>(std::max_element(pk, pk + 4) - pk);
                };
                bz_cal = cal_peak(Z);
                bw_cal = cal_peak(W);
            }
            for (int ph = 0; ph < 3; ++ph) {
                if (!is_no_idle || ph > 0) {
                    for (uint32_t w = 0; w < 220; ++w) {
                        auto sm = sample_ab_means(g, cur.s());
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        step_any(g, cur, ms, pool, So02Intervention::NONE, ps + ph * 800 + w);
                    }
                }

                AnyState sp = cur, snp = cur;
                double za = 0, wa = 0, zan = 0, wan = 0;
                double zb_o = 0, wb_o = 0, zbn_o = 0, wbn_o = 0;
                double zb_e = 0, wb_e = 0, zbn_e = 0, wbn_e = 0;
                double zb_c = 0, wb_c = 0, zbn_c = 0, wbn_c = 0;
                int bz = (Z + 3) % 4, bw = (W + 3) % 4;

                for (uint32_t t = 0; t < 225; ++t) {
                    if (t <= 16) inject_so02_cue(g, sp.s(), X, t, 1.0f);
                    step_any(g, sp, ms, pool, So02Intervention::NONE, ps + 3000 + ph * 800 + t);
                    step_any(g, snp, ms, pool, So02Intervention::NONE, ps + 3000 + ph * 800 + t);
                    if (t >= 60 && t <= 220) {
                        auto mp = sample_ab_means(g, sp.s()), mnp = sample_ab_means(g, snp.s());
                        if (t <= 160) {
                            za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                            zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                            zb_o = std::max(zb_o, mp.b[bz]); wb_o = std::max(wb_o, mp.b[bw]);
                            zbn_o = std::max(zbn_o, mnp.b[bz]); wbn_o = std::max(wbn_o, mnp.b[bw]);
                        }
                        zb_e = std::max(zb_e, mp.b[bz]); wb_e = std::max(wb_e, mp.b[bw]);
                        zbn_e = std::max(zbn_e, mnp.b[bz]); wbn_e = std::max(wbn_e, mnp.b[bw]);
                        zb_c = std::max(zb_c, mp.b[bz_cal]); wb_c = std::max(wb_c, mp.b[bw_cal]);
                        zbn_c = std::max(zbn_c, mnp.b[bz_cal]); wbn_c = std::max(wbn_c, mnp.b[bw_cal]);
                    }
                }
                s_ua += ((za - zan) - (wa - wan));
                s_ub_orig += ((zb_o - zbn_o) - (wb_o - wbn_o));
                s_ub_ext += ((zb_e - zbn_e) - (wb_e - wbn_e));
                s_ub_cal += ((zb_c - zbn_c) - (wb_c - wbn_c));
                for (uint32_t adv = 0; adv < 80; ++adv) {
                    step_any(g, cur, ms, pool, So02Intervention::NONE, ps + 6000 + ph * 800 + adv);
                }
            }
            ua_s = s_ua / 3.0; ub_orig = s_ub_orig / 3.0; ub_ext = s_ub_ext / 3.0; ub_cal = s_ub_cal / 3.0;
        };

        auto run_sil = [&](uint32_t t_sil, So02Intervention iv, float smag, uint64_t sb, AnyState& st_out) {
            st_out = exp;
            st_out.s().plastic_dose_accum = 0.0;
            Rng srng(sb ^ 0x9999ULL);
            int cur_shuf = -1, shuf_rem = 0;
            for (uint32_t t = 0; t < t_sil; ++t) {
                int tgt = -1;
                if (iv == So02Intervention::SHUFFLE_INTER_A) {
                    if (shuf_rem <= 0) {
                        if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; }
                        else cur_shuf = -1;
                    } else shuf_rem--;
                    tgt = cur_shuf;
                }
                step_any(g, st_out, ms, pool, iv, sb + t, tgt, smag);
            }
        };

        AnyState st_no, st_int, st_cut, st_pas, st_shuf;
        run_sil(0,    So02Intervention::NONE,        0.0f, vb + 10000, st_no);
        run_sil(3500, So02Intervention::NONE,        0.0f, vb + 20000, st_int);
        run_sil(3500, So02Intervention::CUT_INTER_A, 0.0f, vb + 30000, st_cut);
        run_sil(3500, So02Intervention::CUT_BG_TO_A, 0.0f, vb + 40000, st_pas);

        float shuf_mag = 0.32f;
        for (int it = 0; it < 2; ++it) {
            run_sil(3500, So02Intervention::SHUFFLE_INTER_A, shuf_mag, vb + 50000, st_shuf);
            if (st_int.s().plastic_dose_accum > 1e-6 && st_shuf.s().plastic_dose_accum > 1e-6) {
                double r = st_shuf.s().plastic_dose_accum / st_int.s().plastic_dose_accum;
                if (std::abs(r - 1.0) <= 0.10) break;
                shuf_mag = std::clamp(static_cast<float>(shuf_mag / r), 0.05f, 1.50f);
            } else break;
        }

        auto wf = st_int.extract_w(g, ms);
        out.g4_wxz += wf[X][Z];
        out.g4_wxw += wf[X][W];

        double d1, d2, d3, d4;
        probe_arm(st_no, true, vb + 10000, d1, d2, d3, d4); out.g4_ua_no += d1;
        probe_arm(st_int, false, vb + 20000, d1, d2, d3, d4);
        out.g4_ua_int += d1; out.g4_ub_int_orig += d2; out.g4_ub_int_ext += d3; out.g4_ub_int_cal += d4;
        probe_arm(st_cut, false, vb + 30000, d1, d2, d3, d4);
        out.g4_ua_cut += d1; out.g4_ub_cut_orig += d2; out.g4_ub_cut_ext += d3; out.g4_ub_cut_cal += d4;
        probe_arm(st_pas, false, vb + 40000, d1, d2, d3, d4);
        out.g4_ua_pas += d1; out.g4_ub_pas_ext += d3; out.g4_ub_pas_cal += d4;
        probe_arm(st_shuf, false, vb + 50000, d1, d2, d3, d4);
        out.g4_ua_shuf += d1; out.g4_ub_shuf_ext += d3; out.g4_ub_shuf_cal += d4;
    }
    out.g4_ua_no /= n_g4; out.g4_ua_int /= n_g4; out.g4_ua_cut /= n_g4; out.g4_ua_pas /= n_g4; out.g4_ua_shuf /= n_g4;
    out.g4_ub_int_orig /= n_g4; out.g4_ub_cut_orig /= n_g4;
    out.g4_ub_int_ext /= n_g4; out.g4_ub_cut_ext /= n_g4; out.g4_ub_pas_ext /= n_g4; out.g4_ub_shuf_ext /= n_g4;
    out.g4_ub_int_cal /= n_g4; out.g4_ub_cut_cal /= n_g4; out.g4_ub_pas_cal /= n_g4; out.g4_ub_shuf_cal /= n_g4;
    out.g4_wxz /= n_g4; out.g4_wxw /= n_g4;
    out.g4_ratio = out.g4_wxz / std::max(1e-4, out.g4_wxw);

    // --- Test 2: G3 Specificity ---
    auto run_g3 = [&](const std::array<int, 4>& cyc, bool rev, bool shuf, bool none, uint64_t sb) -> TransSummary {
        std::array<int, 4> fwd_next = {};
        for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
        AnyState st = base;
        uint64_t sc = sb;
        if (none) {
            for (uint32_t t = 0; t < 2100; ++t) step_any(g, st, ms, pool, So02Intervention::NONE, sc++);
        } else {
            std::vector<int> seq;
            if (shuf) {
                std::array<int, 20> bal = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2};
                for (int idx : bal) seq.push_back(cyc[idx]);
            } else {
                for (int r = 0; r < 5; ++r) {
                    if (!rev) for (int k = 0; k < 4; ++k) seq.push_back(cyc[k]);
                    else      for (int k = 3; k >= 0; --k) seq.push_back(cyc[k]);
                }
            }
            for (int c : seq) { cue_any(g, st, ms, pool, c, 105, sc); sc += 200; }
        }
        ContiguousEventDetector det;
        for (uint32_t t = 0; t < 4000; ++t) {
            step_any(g, st, ms, pool, So02Intervention::NONE, sc++);
            det.update(t, sample_ab_means(g, st.s()));
        }
        det.finalize(4000);
        return summarize_contig(det, fwd_next);
    };

    out.h_none = run_g3({0,2,1,3}, false, false, true,  seed + 100000);
    out.h_shuf = run_g3({0,2,1,3}, false, true,  false, seed + 120000);
    out.p1_fwd = run_g3({0,2,1,3}, false, false, false, seed + 140000);
    out.p1_rev = run_g3({0,2,1,3}, true,  false, false, seed + 160000);
    out.p2_fwd = run_g3({2,0,3,1}, false, false, false, seed + 180000);
    out.p2_rev = run_g3({2,0,3,1}, true,  false, false, seed + 200000);

    // --- Test 3: Cross-Regime Reversal ---
    {
        const std::array<int, 4> canon_fwd = {1, 2, 3, 0};
        AnyState st = base;
        uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { cue_any(g, st, ms, pool, c, 105, sc); sc += 200; }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 4000; ++t) { step_any(g, st, ms, pool, So02Intervention::NONE, sc++); d1.update(t, sample_ab_means(g, st.s())); }
        d1.finalize(4000);
        out.cr_sil1 = summarize_contig(d1, canon_fwd);

        for (int r = 0; r < 8; ++r) for (int c : {3,2,1,0}) { cue_any(g, st, ms, pool, c, 105, sc); sc += 200; }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 5000; ++t) { step_any(g, st, ms, pool, So02Intervention::NONE, sc++); d2.update(t, sample_ab_means(g, st.s())); }
        d2.finalize(5000);
        out.cr_sil2 = summarize_contig(d2, canon_fwd);
    }

    // --- Test 4: G2 Non-Relay + Fixed Replay Window + r2b2r_del ---
    {
        auto run_pulse = [&](bool fast_p) -> double {
            AnyState st = base;
            double pk = 0.0;
            for (uint32_t t = 0; t < 120; ++t) {
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 6) {
                        if (fast_p) { if (t >= 10 && t < 13) { st.s().a[i] = 0.95f; st.s().r[i] = 0.0f; } }
                        else        { if (t >= 10 && t < 44) { st.s().a[i] = 0.50f; st.s().r[i] = 0.0f; } }
                    }
                }
                step_any(g, st, ms, pool, So02Intervention::CUT_A_TO_E, seed + 80000 + t);
                auto sm = sample_ab_means(g, st.s());
                for (int k = 0; k < 4; ++k) pk = std::max(pk, sm.b[k]);
            }
            return pk;
        };
        out.tf_slow = run_pulse(false);
        out.tf_fast = run_pulse(true);

        // Fixed G2 Replay: record E_A starting at t=0 during A0 emission!
        std::vector<uint32_t> ea_nodes;
        for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
        std::vector<std::vector<float>> rec_ea_x(160), rec_ea_y(160);
        AnyState s_live = base;
        std::vector<std::array<double, 4>> live_b(160);
        for (uint32_t t = 0; t < 160; ++t) {
            if (t <= 16) inject_so02_cue(g, s_live.s(), 0, t, 1.0f);
            rec_ea_x[t].resize(ea_nodes.size()); rec_ea_y[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                rec_ea_x[t][k] = s_live.s().a[ea_nodes[k]];
                rec_ea_y[t][k] = s_live.s().r[ea_nodes[k]];
            }
            step_any(g, s_live, ms, pool, So02Intervention::NONE, seed + 86000 + t);
            live_b[t] = sample_ab_means(g, s_live.s()).b;
        }
        auto replay_b = [&](So02Intervention iv, float bg_b_boost, std::vector<std::array<double, 4>>& out_b) {
            AnyState sr = base;
            if (bg_b_boost > 0.0f) {
                for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 12) sr.s().m[i] = std::min(1.0f, sr.s().m[i] + bg_b_boost);
            }
            out_b.resize(160);
            for (uint32_t t = 0; t < 160; ++t) {
                if (t <= 16) inject_so02_cue(g, sr.s(), 0, t, 1.0f);
                for (size_t k = 0; k < ea_nodes.size(); ++k) {
                    sr.s().a[ea_nodes[k]] = rec_ea_x[t][k];
                    sr.s().r[ea_nodes[k]] = rec_ea_y[t][k];
                }
                step_any(g, sr, ms, pool, iv, seed + 86000 + t);
                out_b[t] = sample_ab_means(g, sr.s()).b;
            }
        };
        std::vector<std::array<double, 4>> rep_base, rep_ctx, rep_cutbgb, rep_cuta2b, rep_shuf;
        replay_b(So02Intervention::NONE, 0.0f, rep_base);
        replay_b(So02Intervention::NONE, 0.35f, rep_ctx);
        replay_b(So02Intervention::CUT_BG_B_TO_REC_B, 0.0f, rep_cutbgb);
        replay_b(So02Intervention::CUT_A_TO_B, 0.0f, rep_cuta2b);
        replay_b(So02Intervention::SHUFFLE_E_DIRECTION, 0.0f, rep_shuf);
        for (uint32_t t = 0; t < 160; ++t) {
            for (int k = 0; k < 4; ++k) {
                out.g2_rx_diff  = std::max(out.g2_rx_diff,  std::abs(live_b[t][k] - rep_base[t][k]));
                out.g2_interact = std::max(out.g2_interact, std::abs(rep_ctx[t][k] - rep_base[t][k]));
                out.g2_cut_bgb  = std::max(out.g2_cut_bgb,  rep_cutbgb[t][k]);
                out.g2_cut_a2b  = std::max(out.g2_cut_a2b,  rep_cuta2b[t][k]);
                out.g2_shuf_e   = std::max(out.g2_shuf_e,   std::abs(rep_shuf[t][k] - rep_base[t][k]));
            }
        }

        // r2b2r_del check at 0.85f and 0.38f
        auto check_r2b = [&](float amp) -> double {
            AnyState s_int = base, s_cut = base;
            cue_any(g, s_int, ms, pool, 0, 50, seed + 3000, 1.0f, So02Intervention::NONE);
            cue_any(g, s_cut, ms, pool, 0, 50, seed + 3000, 1.0f, So02Intervention::CUT_REC_A_TO_BG_A);
            double pk_i = 0, pk_c = 0;
            for (uint32_t t = 0; t < 50; ++t) {
                if (t <= 16) { inject_so02_cue(g, s_int.s(), 1, t, amp); inject_so02_cue(g, s_cut.s(), 1, t, amp); }
                step_any(g, s_int, ms, pool, So02Intervention::NONE, seed + 3100 + t);
                step_any(g, s_cut, ms, pool, So02Intervention::CUT_REC_A_TO_BG_A, seed + 3100 + t);
                pk_i = std::max(pk_i, sample_ab_means(g, s_int.s()).a[1]);
                pk_c = std::max(pk_c, sample_ab_means(g, s_cut.s()).a[1]);
            }
            return pk_i - pk_c;
        };
        out.r2b2r_085 = check_r2b(0.85f);
        out.r2b2r_038 = check_r2b(0.38f);
    }

    return out;
}

} // namespace

int main() {
    PersistentPool pool(18, true);
    std::vector<ModelSpec> models;

    {
        ModelSpec m; m.name = "FB_v6_strongCons"; m.kind = ModelKind::FB; m.fb_cfg = so03_family_b_default();
        m.fb_cfg.g_z = 0.10f; m.fb_cfg.a_z = 0.10f; m.fb_cfg.z_th = 0.04f; m.fb_cfg.b_cons = 1.65f;
        m.fb_cfg.w_fast_decay = 0.0010f; m.fb_cfg.eta_fast = 0.055f; m.fb_cfg.eta_fast_ltd = 0.050f;
        m.fb_cfg.tag_decay = 0.0020f; m.fb_cfg.tag_rate_1hop = 0.22f; m.fb_cfg.tag_rate_2hop = 0.18f;
        m.fb_cfg.tag_thresh = 0.22f; m.fb_cfg.eta_cons_capture = 0.090f; m.fb_cfg.eta_cons_ltd = 0.095f;
        m.fb_cfg.e_ltd = 0.14f;
        m.fb_cfg.B_cons = 0.70f; m.fb_cfg.B_tot = 0.85f;
        m.fb_cfg.use_bg_b_adapt = true; m.fb_cfg.bg_b_m_decay = 0.975f; m.fb_cfg.bg_b_base_rate = 0.010f;
        models.push_back(m);
    }

    const std::array<uint64_t, 2> seeds = {4001ULL, 4002ULL};
    auto t0 = std::chrono::steady_clock::now();

    std::printf("=== EXP-0012 SO-03 Family B Screen (N=16384, seeds 4001, 4002) ===\n");
    for (const auto& ms : models) {
        ScreenRes avg{};
        for (uint64_t sd : seeds) {
            ScreenRes r = run_screen(ms, sd, pool);
            avg.g4_ua_no += r.g4_ua_no; avg.g4_ua_int += r.g4_ua_int; avg.g4_ua_cut += r.g4_ua_cut;
            avg.g4_ua_pas += r.g4_ua_pas; avg.g4_ua_shuf += r.g4_ua_shuf;
            avg.g4_ub_int_orig += r.g4_ub_int_orig; avg.g4_ub_cut_orig += r.g4_ub_cut_orig;
            avg.g4_ub_int_ext += r.g4_ub_int_ext; avg.g4_ub_cut_ext += r.g4_ub_cut_ext;
            avg.g4_ub_pas_ext += r.g4_ub_pas_ext; avg.g4_ub_shuf_ext += r.g4_ub_shuf_ext;
            avg.g4_ub_int_cal += r.g4_ub_int_cal; avg.g4_ub_cut_cal += r.g4_ub_cut_cal;
            avg.g4_ub_pas_cal += r.g4_ub_pas_cal; avg.g4_ub_shuf_cal += r.g4_ub_shuf_cal;
            avg.g4_wxz += r.g4_wxz; avg.g4_wxw += r.g4_wxw; avg.g4_ratio += r.g4_ratio;

            avg.h_none.D_dir += r.h_none.D_dir; avg.h_none.H += r.h_none.H; avg.h_none.ev += r.h_none.ev;
            avg.h_shuf.D_dir += r.h_shuf.D_dir; avg.h_shuf.H += r.h_shuf.H; avg.h_shuf.ev += r.h_shuf.ev;
            avg.p1_fwd.D_dir += r.p1_fwd.D_dir; avg.p1_fwd.H += r.p1_fwd.H; avg.p1_fwd.ev += r.p1_fwd.ev;
            avg.p1_rev.D_dir += r.p1_rev.D_dir; avg.p1_rev.H += r.p1_rev.H; avg.p1_rev.ev += r.p1_rev.ev;
            avg.p2_fwd.D_dir += r.p2_fwd.D_dir; avg.p2_fwd.H += r.p2_fwd.H; avg.p2_fwd.ev += r.p2_fwd.ev;
            avg.p2_rev.D_dir += r.p2_rev.D_dir; avg.p2_rev.H += r.p2_rev.H; avg.p2_rev.ev += r.p2_rev.ev;
            avg.cr_sil1.D_dir += r.cr_sil1.D_dir; avg.cr_sil2.D_dir += r.cr_sil2.D_dir;

            avg.tf_slow += r.tf_slow; avg.tf_fast += r.tf_fast;
            avg.g2_rx_diff += r.g2_rx_diff; avg.g2_interact += r.g2_interact;
            avg.g2_cut_bgb += r.g2_cut_bgb; avg.g2_cut_a2b += r.g2_cut_a2b; avg.g2_shuf_e += r.g2_shuf_e;
            avg.r2b2r_085 += r.r2b2r_085; avg.r2b2r_038 += r.r2b2r_038;
        }
        double inv = 1.0 / static_cast<double>(seeds.size());
        std::printf("\n[%s]\n", ms.name.c_str());
        std::printf("  T1 G4 (100%% NONE): UA_sub: no=%.3f int=%.3f cut=%.3f pas=%.3f shuf=%.3f | wxz=%.3f wxw=%.3f (%.2fx)\n",
                    avg.g4_ua_no*inv, avg.g4_ua_int*inv, avg.g4_ua_cut*inv, avg.g4_ua_pas*inv, avg.g4_ua_shuf*inv,
                    avg.g4_wxz*inv, avg.g4_wxw*inv, avg.g4_ratio*inv);
        std::printf("     UB_sub: orig(int=%.3f cut=%.3f) | ext60..220(int=%.3f cut=%.3f pas=%.3f shuf=%.3f) | cal(int=%.3f cut=%.3f pas=%.3f shuf=%.3f)\n",
                    avg.g4_ub_int_orig*inv, avg.g4_ub_cut_orig*inv,
                    avg.g4_ub_int_ext*inv, avg.g4_ub_cut_ext*inv, avg.g4_ub_pas_ext*inv, avg.g4_ub_shuf_ext*inv,
                    avg.g4_ub_int_cal*inv, avg.g4_ub_cut_cal*inv, avg.g4_ub_pas_cal*inv, avg.g4_ub_shuf_cal*inv);
        std::printf("  T2 G3: H_none(D=%.3f H=%.2f ev=%.1f) H_shuf(D=%.3f H=%.2f ev=%.1f) | P1_fwd(D=%.3f H=%.2f ev=%.1f) P1_rev(D=%.3f) | P2_fwd(D=%.3f H=%.2f ev=%.1f) P2_rev(D=%.3f)\n",
                    avg.h_none.D_dir*inv, avg.h_none.H*inv, avg.h_none.ev*inv,
                    avg.h_shuf.D_dir*inv, avg.h_shuf.H*inv, avg.h_shuf.ev*inv,
                    avg.p1_fwd.D_dir*inv, avg.p1_fwd.H*inv, avg.p1_fwd.ev*inv, avg.p1_rev.D_dir*inv,
                    avg.p2_fwd.D_dir*inv, avg.p2_fwd.H*inv, avg.p2_fwd.ev*inv, avg.p2_rev.D_dir*inv);
        std::printf("  T3 CrossRegime: Sil1 D=%.3f -> Sil2 D=%.3f\n", avg.cr_sil1.D_dir*inv, avg.cr_sil2.D_dir*inv);
        std::printf("  T4 G2+r2b2r: tf(S/F)=%.3f/%.3f | Replay(rx=%.4f interact=%.3f cutB=%.3f cutA2B=%.3f shufE=%.3f) | r2b2r(0.85=%.4f, 0.38=%.4f)\n",
                    avg.tf_slow*inv, avg.tf_fast*inv,
                    avg.g2_rx_diff*inv, avg.g2_interact*inv, avg.g2_cut_bgb*inv, avg.g2_cut_a2b*inv, avg.g2_shuf_e*inv,
                    avg.r2b2r_085*inv, avg.r2b2r_038*inv);
        std::fflush(stdout);
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("\nTotal elapsed: %.2f s\n", sec);
    return 0;
}
