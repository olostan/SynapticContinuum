#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "common.hpp"
#include "so02_p2_medium.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "so03_metal_probe.mm requires ARC (-fobjc-arc)"
#endif

namespace {

struct GpuNodeState {
    float a, r, m, q, v;
    float e_fast, e_slow, p_coinc, r_exc;
};

struct alignas(16) M5Params {
    uint32_t N;
    float local_tonic;
    float cos_frust;
    float sin_frust;
    uint32_t use_frust;

    float b_base_ang[4];
    float b_ctx_rot_gain;
    float b_ctx_amp_weight;
    float b_receptive_sharp;
    float b_pcoinc_em_th;
    float b_pcoinc_rate;
    float b_pcoinc_decay;
    float b_pcoinc_scale;
    float b_pcoinc_th;
    float b_in_gain;
    float b_bg_to_rec;
    float b_fatigue_recov;
    float b_fatigue_rate;
    float b_rec_to_bg;
    float b_bg_m_decay;
    float b_bg_m_rate;

    float coinc_scale;
    float sens_salience;
    float bg_to_rec;
    float endo_bg_gain;
    float endo_disch_decay;
    float endo_charge_rate;
    float w_drive_gain;
    float rec_fatigue_gain;
    float rec_gain;
    float rec_inh;
    float lat_inh;
    float div_norm;
    float rec_m_decay;
    float rec_fatigue_th;
    float a_fatigue_recov;
    float a_fatigue_rate;
    float e_act_thresh;
    float e_fast_decay;
    float e_fast_rate;
    float e_slow_decay;
    float e_slow_rate;
    float post_plast_thresh;

    float m5_w_decay;
    float w_init;
    float m5_efast_thresh;
    float e_slow_floor;
    float m5_eta_fast;
    float m5_eta_slow;
    float m5_w_budget;

    float emit_thresh;
    float emit_decay;
    float emit_gain;
    float eb_decay;
    float eb_emit_gain;
    float emit_slow_decay;
    float emit_slow_rate;

    float rec_to_bg;
    float rec_to_bg_rad_scale;
    float bg_sparse_boost;
    float bg_sparse_target;
    float bg_fatigue_gain;
    float bg_amp_inh;
    float bg_amp_inh_quad;
    float bg_m_inh_rad;
    float bg_rad_base;
    float bg_diff;
    float bg_m_decay;
    float bg_fatigue_th;
    float bg_fatigue_recov;
    float bg_fatigue_rate;
};

static M5Params make_m5_params(uint32_t N, const exp0012::So02P2Config& pc) {
    const auto& c = pc.base;
    const auto& scfg = c.so01;
    const auto& g0 = scfg.g0;
    const auto& cfg = g0.wp03;
    M5Params p{};
    p.N = N;
    p.local_tonic = scfg.b_local_tonic;
    p.cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    p.sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    p.use_frust = (cfg.bg_phase_frust != 0.0f) ? 1u : 0u;

    p.b_base_ang[0] = c.b_base_angle_off;
    p.b_base_ang[1] = c.b_base_angle_off + 1.5707963f;
    p.b_base_ang[2] = c.b_base_angle_off + 3.1415926f;
    p.b_base_ang[3] = c.b_base_angle_off + 4.7123890f;
    p.b_ctx_rot_gain = c.b_ctx_rot_gain;
    p.b_ctx_amp_weight = scfg.b_ctx_amp_weight;
    p.b_receptive_sharp = scfg.b_receptive_sharp;
    p.b_pcoinc_em_th = c.b_pcoinc_em_th;
    p.b_pcoinc_rate = c.b_pcoinc_rate;
    p.b_pcoinc_decay = c.b_pcoinc_decay;
    p.b_pcoinc_scale = c.b_pcoinc_scale;
    p.b_pcoinc_th = c.b_pcoinc_th;
    p.b_in_gain = scfg.b_in_gain;
    p.b_bg_to_rec = scfg.b_bg_to_rec;
    p.b_fatigue_recov = c.b_fatigue_recov;
    p.b_fatigue_rate = c.b_fatigue_rate;
    p.b_rec_to_bg = scfg.b_rec_to_bg;
    p.b_bg_m_decay = scfg.b_bg_m_decay;
    p.b_bg_m_rate = scfg.b_bg_m_rate;

    p.coinc_scale = cfg.coinc_scale;
    p.sens_salience = pc.sens_salience;
    p.bg_to_rec = cfg.bg_to_rec;
    p.endo_bg_gain = c.endo_bg_gain;
    p.endo_disch_decay = c.endo_disch_decay;
    p.endo_charge_rate = c.endo_charge_rate;
    p.w_drive_gain = c.w_drive_gain;
    p.rec_fatigue_gain = cfg.rec_fatigue_gain;
    p.rec_gain = cfg.rec_gain;
    p.rec_inh = cfg.rec_inh;
    p.lat_inh = cfg.lat_inh;
    p.div_norm = cfg.div_norm;
    p.rec_m_decay = cfg.rec_m_decay;
    p.rec_fatigue_th = cfg.rec_fatigue_th;
    p.a_fatigue_recov = c.a_fatigue_recov;
    p.a_fatigue_rate = c.a_fatigue_rate;
    p.e_act_thresh = c.e_act_thresh;
    p.e_fast_decay = c.e_fast_decay;
    p.e_fast_rate = c.e_fast_rate;
    p.e_slow_decay = c.e_slow_decay;
    p.e_slow_rate = c.e_slow_rate;
    p.post_plast_thresh = c.post_plast_thresh;

    p.m5_w_decay = pc.m5_w_decay;
    p.w_init = c.w_init;
    p.m5_efast_thresh = pc.m5_efast_thresh;
    p.e_slow_floor = c.e_slow_floor;
    p.m5_eta_fast = pc.m5_eta_fast;
    p.m5_eta_slow = pc.m5_eta_slow;
    p.m5_w_budget = pc.m5_w_budget;

    p.emit_thresh = scfg.emit_thresh;
    p.emit_decay = scfg.emit_decay;
    p.emit_gain = scfg.emit_gain;
    p.eb_decay = c.eb_decay;
    p.eb_emit_gain = c.eb_emit_gain;
    p.emit_slow_decay = scfg.emit_slow_decay;
    p.emit_slow_rate = scfg.emit_slow_rate;

    p.rec_to_bg = cfg.rec_to_bg;
    p.rec_to_bg_rad_scale = g0.rec_to_bg_rad_scale;
    p.bg_sparse_boost = g0.bg_sparse_boost;
    p.bg_sparse_target = g0.bg_sparse_target;
    p.bg_fatigue_gain = cfg.bg_fatigue_gain;
    p.bg_amp_inh = cfg.bg_amp_inh;
    p.bg_amp_inh_quad = g0.bg_amp_inh_quad;
    p.bg_m_inh_rad = g0.bg_m_inh_rad;
    p.bg_rad_base = cfg.bg_rad_base;
    p.bg_diff = cfg.bg_diff;
    p.bg_m_decay = cfg.bg_m_decay;
    p.bg_fatigue_th = cfg.bg_fatigue_th;
    p.bg_fatigue_recov = cfg.bg_fatigue_recov;
    p.bg_fatigue_rate = cfg.bg_fatigue_rate;
    return p;
}

static const char* kM5MetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#pragma METAL FP_CONTRACT OFF

struct NodeState {
    float a, r, m, q, v;
    float e_fast, e_slow, p_coinc, r_exc;
};

struct M5Params {
    uint N;
    float local_tonic;
    float cos_frust;
    float sin_frust;
    uint use_frust;

    float b_base_ang[4];
    float b_ctx_rot_gain;
    float b_ctx_amp_weight;
    float b_receptive_sharp;
    float b_pcoinc_em_th;
    float b_pcoinc_rate;
    float b_pcoinc_decay;
    float b_pcoinc_scale;
    float b_pcoinc_th;
    float b_in_gain;
    float b_bg_to_rec;
    float b_fatigue_recov;
    float b_fatigue_rate;
    float b_rec_to_bg;
    float b_bg_m_decay;
    float b_bg_m_rate;

    float coinc_scale;
    float sens_salience;
    float bg_to_rec;
    float endo_bg_gain;
    float endo_disch_decay;
    float endo_charge_rate;
    float w_drive_gain;
    float rec_fatigue_gain;
    float rec_gain;
    float rec_inh;
    float lat_inh;
    float div_norm;
    float rec_m_decay;
    float rec_fatigue_th;
    float a_fatigue_recov;
    float a_fatigue_rate;
    float e_act_thresh;
    float e_fast_decay;
    float e_fast_rate;
    float e_slow_decay;
    float e_slow_rate;
    float post_plast_thresh;

    float m5_w_decay;
    float w_init;
    float m5_efast_thresh;
    float e_slow_floor;
    float m5_eta_fast;
    float m5_eta_slow;
    float m5_w_budget;

    float emit_thresh;
    float emit_decay;
    float emit_gain;
    float eb_decay;
    float eb_emit_gain;
    float emit_slow_decay;
    float emit_slow_rate;

    float rec_to_bg;
    float rec_to_bg_rad_scale;
    float bg_sparse_boost;
    float bg_sparse_target;
    float bg_fatigue_gain;
    float bg_amp_inh;
    float bg_amp_inh_quad;
    float bg_m_inh_rad;
    float bg_rad_base;
    float bg_diff;
    float bg_m_decay;
    float bg_fatigue_th;
    float bg_fatigue_recov;
    float bg_fatigue_rate;
};

constant float kCos4[4] = { 1.0f,  0.0f, -1.0f,  0.0f };
constant float kSin4[4] = { 0.0f,  1.0f,  0.0f, -1.0f };

inline float mhypot(float x, float y) { return length(float2(x, y)); }

kernel void m5_csr_step(
    device const ulong* row_ptr      [[buffer(0)]],
    device const uint* src           [[buffer(1)]],
    device const char* edge_kind     [[buffer(2)]],
    device const uchar* role_buf     [[buffer(3)]],
    device const float* coeff_jitter [[buffer(4)]],
    device const float* angle_jitter [[buffer(5)]],
    device const float* omega        [[buffer(6)]],
    device float* w_e                [[buffer(7)]],
    device const NodeState* cur      [[buffer(8)]],
    device NodeState* nxt            [[buffer(9)]],
    constant M5Params& p             [[buffer(10)]],
    uint i                           [[thread_position_in_grid]])
{
    if (i >= p.N) return;

    uchar role = role_buf[i];
    float jit = coeff_jitter[i];
    ulong e0 = row_ptr[i];
    ulong e1 = row_ptr[i + 1];
    NodeState si = cur[i];
    NodeState out = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    if (role == 0) {
        float nbr_a = 0.0f;
        int cnt = 0;
        for (ulong e = e0; e < e1; ++e) {
            nbr_a += cur[src[e]].a;
            ++cnt;
        }
        nbr_a /= max(1, cnt);
        out.a = clamp(0.45f * si.a + 0.30f * nbr_a, -1.0f, 1.0f);
        float coh_a = max(0.0f, 0.5f * si.a + 0.5f * nbr_a);
        out.r = clamp(0.55f * si.r + 0.90f * coh_a, 0.0f, 1.0f);
        out.m = clamp(0.78f * si.m + 0.45f * si.r, 0.0f, 1.0f);
        out.q = clamp(0.90f * si.q + 0.28f * si.m, 0.0f, 1.0f);
        out.v = clamp(0.95f * si.v + 0.16f * si.q, 0.0f, 1.0f);
    } else if (role >= 1 && role <= 4) {
        float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
        float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
        float inter_drive = 0.0f;
        int c_in = 0, c_s = 0, c_b = 0;

        for (ulong e = e0; e < e1; ++e) {
            uint j = src[e];
            char ek = edge_kind[e];
            NodeState sj = cur[j];
            if (ek == 0) { intra_a += sj.a; ++c_in; }
            else if (ek == 1) {
                sens_a += sj.a; sens_r += sj.r; sens_m += sj.m;
                sens_q += sj.q; sens_v += sj.v; ++c_s;
            } else if (ek == 2) {
                lat_inh += max(0.0f, sj.a);
            } else if (ek == 3) {
                bg_in += mhypot(sj.a, sj.r);
                bg_x += sj.a;
                bg_m += sj.m;
                ++c_b;
            } else if (ek == 8) {
                inter_drive += w_e[e] * sj.e_fast;
            }
        }
        if (c_in > 0) intra_a /= (float)c_in;
        if (c_s > 0) {
            float inv_s = 1.0f / (float)c_s;
            // Match sequential division order: sens /= c_s
            sens_a /= (float)c_s; sens_r /= (float)c_s; sens_m /= (float)c_s;
            sens_q /= (float)c_s; sens_v /= (float)c_s;
            (void)inv_s;
        }
        if (c_b > 0) { bg_in /= (float)c_b; bg_x /= (float)c_b; bg_m /= (float)c_b; }

        float sa = max(0.0f, sens_a);
        float coinc = 0.0f;
        if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
        else if (role == 2) coinc = sa * sens_m * max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
        else if (role == 3) coinc = sa * sens_q * max(0.0f, 1.0f - 1.8f * sens_m) * max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
        else if (role == 4) coinc = sa * max(0.0f, sens_v - 0.04f) * max(0.0f, 1.0f - 2.4f * sens_q) * max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
        coinc = (coinc > 0.20f) ? (p.sens_salience * p.coinc_scale * (coinc - 0.20f)) : 0.0f;

        float sens_gate = 1.0f;
        float sens_ff_inh = 0.0f;
        float s_pres = max(sa, max(sens_r, sens_m));
        if (s_pres > 0.04f) {
            sens_gate = max(0.0f, 1.0f - 10.0f * (s_pres - 0.04f));
        }
        if (sa > 0.08f && coinc <= 0.0f && si.a > 0.08f) {
            sens_ff_inh = 0.65f;
        }

        float bg_eff = p.bg_to_rec * (0.4f * bg_in + 1.4f * bg_m);
        float u = si.a, rec = si.v, mod_g = si.m, fat_q = si.q;
        float ready = max(0.0f, 1.0f - 1.8f * fat_q);
        ready = ready * ready * max(0.0f, 1.0f - 1.5f * rec);

        float rexc = si.r_exc;
        float endo_in = 0.0f;
        if (p.endo_bg_gain > 0.0f && bg_in > 0.05f) {
            float bg_gate = min(1.0f, bg_in / 0.45f);
            float local_pos = 0.55f + 0.45f * max(0.0f, bg_x);
            endo_in = sens_gate * ready * bg_gate * (p.endo_bg_gain * rexc * local_pos);
        }
        float rexc_n = rexc;
        if (u > 0.14f) rexc_n = p.endo_disch_decay * rexc;
        else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
        else if (bg_in > 0.05f && p.endo_bg_gain > 0.0f) {
            rexc_n = min(1.0f, rexc + p.endo_charge_rate * bg_in * ready * (1.0f - rexc));
        }

        float bg_gate_p = (bg_in > 0.05f) ? min(1.0f, bg_in / 0.45f) : 0.0f;
        float plastic_in = sens_gate * ready * bg_gate_p * p.w_drive_gain * inter_drive;

        float fat_term = p.rec_fatigue_gain * fat_q * fat_q;
        float drive = jit * (coinc + endo_in + plastic_in
                             + (p.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                             - p.rec_inh * rec - p.lat_inh * lat_inh - fat_term - sens_ff_inh);
        float th = 0.15f * jit;
        float fire = (drive > th) ? (tanh(3.2f * (drive - th)) / (1.0f + p.div_norm * intra_a)) : 0.0f;
        float un = clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
        float vn = clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
        float mn = clamp(p.rec_m_decay * mod_g + 0.07f * max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
        float f_in = max(0.0f, u - p.rec_fatigue_th);
        float qn = clamp((1.0f - p.a_fatigue_recov) * fat_q + p.a_fatigue_rate * f_in, 0.0f, 1.0f);

        float act_exc = max(0.0f, u - p.e_act_thresh);
        float efn = clamp(p.e_fast_decay * si.e_fast + p.e_fast_rate * act_exc, 0.0f, 1.0f);
        float esn = clamp(p.e_slow_decay * si.e_slow + p.e_slow_rate * act_exc, 0.0f, 1.0f);

        out.a = un; out.r = 0.0f; out.m = mn; out.q = qn; out.v = vn;
        out.e_fast = efn; out.e_slow = esn; out.p_coinc = 0.0f; out.r_exc = rexc_n;

        float post_exc = max(0.0f, un - p.post_plast_thresh);
        float w_sum = 0.0f;
        for (ulong e = e0; e < e1; ++e) {
            if (edge_kind[e] != 8) continue;
            uint j = src[e];
            NodeState sj = cur[j];
            float w = w_e[e];
            float dw = -p.m5_w_decay * (w - p.w_init);
            if (post_exc > 0.0f && sj.a < 0.12f) {
                float ef_eff = max(0.0f, sj.e_fast - p.m5_efast_thresh);
                float es_eff = max(0.0f, sj.e_slow - p.e_slow_floor);
                if (ef_eff > 0.0f || es_eff > 0.0f) {
                    dw += (p.m5_eta_fast * ef_eff + p.m5_eta_slow * es_eff) * post_exc * (1.0f - w);
                }
            }
            float wn = clamp(w + dw, 0.0f, 1.0f);
            w_e[e] = wn;
            w_sum += wn;
        }
        if (w_sum > p.m5_w_budget) {
            float sc_f = p.m5_w_budget / w_sum;
            for (ulong e = e0; e < e1; ++e) {
                if (edge_kind[e] == 8) w_e[e] *= sc_f;
            }
        }
    } else if (role == 6 || role == 7) {
        bool is_ea = (role == 6);
        char em_kind = is_ea ? 4 : 6;
        float nbr_x = 0.0f, nbr_y = 0.0f; int c_in = 0;
        float emit_x = 0.0f, emit_y = 0.0f; int c_em = 0;
        for (ulong e = e0; e < e1; ++e) {
            uint j = src[e];
            char ek = edge_kind[e];
            if (ek == 0) {
                nbr_x += cur[j].a;
                nbr_y += cur[j].r;
                ++c_in;
            } else if (ek == em_kind) {
                float act = max(0.0f, cur[j].a - p.emit_thresh);
                if (act > 0.0f) {
                    int k = is_ea ? clamp((int)role_buf[j] - 1, 0, 3)
                                  : clamp((int)role_buf[j] - 8, 0, 3);
                    emit_x += act * kCos4[k];
                    emit_y += act * kSin4[k];
                }
                ++c_em;
            }
        }
        if (c_in > 0) { nbr_x /= (float)c_in; nbr_y /= (float)c_in; }
        if (c_em > 0) { emit_x /= (float)c_em; emit_y /= (float)c_em; }
        float dec = is_ea ? p.emit_decay : p.eb_decay;
        float gn  = is_ea ? p.emit_gain  : p.eb_emit_gain;
        float xn = dec * si.a + 0.12f * nbr_x + gn * emit_x;
        float yn = dec * si.r + 0.12f * nbr_y + gn * emit_y;
        float emag = mhypot(xn, yn);
        if (emag > 1.0f) { xn /= emag; yn /= emag; emag = 1.0f; }
        float mn = clamp(p.emit_slow_decay * si.m + p.emit_slow_rate * emag, 0.0f, 1.0f);
        out.a = xn; out.r = yn; out.m = mn;
    } else if (role >= 8 && role <= 11) {
        int b_idx = (int)role - 8;
        float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f;
        float ex = 0.0f, ey = 0.0f;
        int c_in = 0, c_b = 0, c_e = 0;
        for (ulong e = e0; e < e1; ++e) {
            uint j = src[e];
            char ek = edge_kind[e];
            NodeState sj = cur[j];
            if (ek == 0) { intra_a += sj.a; ++c_in; }
            else if (ek == 2) { lat_inh += max(0.0f, sj.a); }
            else if (ek == 3) { bg_in += mhypot(sj.a, sj.r); bg_m += sj.m; ++c_b; }
            else if (ek == 5) { ex += sj.a; ey += sj.r; ++c_e; }
        }
        if (c_in > 0) intra_a /= (float)c_in;
        if (c_b > 0) { bg_in /= (float)c_b; bg_m /= (float)c_b; }
        if (c_e > 0) { ex /= (float)c_e; ey /= (float)c_e; }

        float emag = (c_e > 0) ? mhypot(ex, ey) : 0.0f;
        float p_new = (emag > p.b_pcoinc_em_th)
            ? min(1.0f, si.p_coinc + p.b_pcoinc_rate * (emag - p.b_pcoinc_em_th + 0.05f))
            : (p.b_pcoinc_decay * si.p_coinc);

        float ext_in = 0.0f;
        if (c_e > 0 && emag > 1e-4f) {
            float ctx_sig = bg_m + p.b_ctx_amp_weight * max(0.0f, bg_in - p.local_tonic);
            float psi = p.b_base_ang[b_idx] + angle_jitter[i] + p.b_ctx_rot_gain * ctx_sig;
            float proj = (ex * cos(psi) + ey * sin(psi)) / emag;
            float tune = (proj > 0.0f) ? pow(proj, p.b_receptive_sharp) : 0.0f;
            float raw = emag * p_new * p_new * tune * p.b_pcoinc_scale;
            if (raw > p.b_pcoinc_th) ext_in = p.b_in_gain * (raw - p.b_pcoinc_th);
        }

        float bg_eff = p.b_bg_to_rec * (0.4f * bg_in + 1.4f * bg_m);
        float u = si.a, rec = si.v, mod_g = si.m, fat_q = si.q;
        float fat_term = p.rec_fatigue_gain * fat_q * fat_q;
        float drive = jit * (ext_in + (p.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                             - p.rec_inh * rec - p.lat_inh * lat_inh - fat_term);
        float th = 0.15f * jit;
        float fire = (drive > th) ? (tanh(3.2f * (drive - th)) / (1.0f + p.div_norm * intra_a)) : 0.0f;
        float un = clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
        float vn = clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
        float mn = clamp(p.rec_m_decay * mod_g + 0.07f * max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
        float f_in = max(0.0f, u - p.rec_fatigue_th);
        float qn = clamp((1.0f - p.b_fatigue_recov) * fat_q + p.b_fatigue_rate * f_in, 0.0f, 1.0f);

        out.a = un; out.r = 0.0f; out.m = mn; out.q = qn; out.v = vn;
        out.p_coinc = p_new;
    } else if (role == 5 || role == 12) {
        float x = si.a, y = si.r, fat_v = si.v;
        float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
        int c_bg = 0, c_rm = 0;
        for (ulong e = e0; e < e1; ++e) {
            uint j = src[e];
            char ek = edge_kind[e];
            NodeState sj = cur[j];
            if (ek == 3) {
                rec_mod += sj.a + 0.7f * sj.m;
                ++c_rm;
            } else {
                float xj = sj.a, yj = sj.r;
                sx += (xj - x); sy += (yj - y);
                nbr_amp += mhypot(xj, yj);
                ++c_bg;
            }
        }
        if (c_bg > 0) { sx /= (float)c_bg; sy /= (float)c_bg; nbr_amp /= (float)c_bg; }
        if (c_rm > 0) rec_mod /= (float)c_rm;

        float r2b_gain = (role == 5) ? p.rec_to_bg : p.b_rec_to_bg;
        float rm_eff = r2b_gain * rec_mod;
        float rm_rad = p.rec_to_bg_rad_scale * rm_eff;
        float r2 = x * x + y * y;
        float amp = sqrt(r2);

        float sparse_boost = 0.0f;
        if (p.bg_sparse_boost > 0.0f && nbr_amp > 0.05f && nbr_amp < p.bg_sparse_target) {
            sparse_boost = p.bg_sparse_boost * (1.0f - fat_v) * (p.bg_sparse_target - nbr_amp);
        }
        float homeo = -p.bg_fatigue_gain * fat_v
                      - p.bg_amp_inh * nbr_amp
                      - p.bg_amp_inh_quad * nbr_amp * nbr_amp
                      - p.bg_m_inh_rad * si.m
                      + sparse_boost;
        float rad = (p.bg_rad_base + rm_rad + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
        float om = omega[i] * (1.0f + 0.25f * rm_eff);
        float csx = p.use_frust ? (p.cos_frust * sx - p.sin_frust * sy) : sx;
        float csy = p.use_frust ? (p.sin_frust * sx + p.cos_frust * sy) : sy;

        float dx = rad * x - om * y + p.bg_diff * csx;
        float dy = om * x + rad * y + p.bg_diff * csy;
        float xn = clamp(x + 0.10f * dx, -1.5f, 1.5f);
        float yn = clamp(y + 0.10f * dy, -1.5f, 1.5f);
        float m_dec = (role == 12) ? p.b_bg_m_decay : p.bg_m_decay;
        float m_rat = (role == 12) ? p.b_bg_m_rate  : 0.14f;
        float mn = clamp(m_dec * si.m + m_rat * rm_eff, 0.0f, 1.0f);
        float act_exc = max(0.0f, amp - p.bg_fatigue_th);
        float vn = clamp((1.0f - p.bg_fatigue_recov) * fat_v + p.bg_fatigue_rate * act_exc, 0.0f, 1.0f);

        out.a = xn; out.r = yn; out.m = mn; out.v = vn;
    }

    nxt[i] = out;
}
)METAL";

} // namespace

int main() {
    using namespace exp0012;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "ERROR: No Metal device available\n";
            return 1;
        }
        std::cout << "=== SO-03 Metal Runtime Probe (Fused M5 CSR Step) ===\n";
        std::cout << "Device: " << [[device name] UTF8String]
                  << " (recommendedMaxWorkingSet="
                  << (static_cast<double>([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB)\n";

        NSString* src_str = [NSString stringWithUTF8String:kM5MetalSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
            #pragma clang diagnostic pop
        }

        double t_comp0 = now_sec();
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src_str options:opts error:&err];
        if (!lib) {
            std::cerr << "ERROR: Metal compile failed: "
                      << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"m5_csr_step"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::cerr << "ERROR: PSO failed: "
                      << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
            return 1;
        }
        double compile_dt = now_sec() - t_comp0;
        std::cout << "Runtime compile + PSO time: " << std::fixed << std::setprecision(4) << compile_dt << " s\n\n";

        id<MTLCommandQueue> queue = [device newCommandQueue];
        const So02P2Config pc = so02_m5_default();
        const uint64_t seed = 42ULL;
        const uint32_t steps = 2000;
        const uint32_t batch_size = 128;

        std::cout << std::left
                  << std::setw(9)  << "N"
                  << std::setw(8)  << "Batch"
                  << std::setw(10) << "Wall(s)"
                  << std::setw(12) << "Steps/s"
                  << std::setw(11) << "ms/step"
                  << std::setw(13) << "MaxDiff_CPU"
                  << std::setw(12) << "W_MaxDiff"
                  << "Finite\n";

        const uint32_t sizes[] = {65536, 262144};
        for (uint32_t N : sizes) {
            uint32_t num_groups = std::max(1u, N / 65536u);
            So02Graph g = build_so02_graph(N, num_groups, seed, pc.base.b_angle_jitter);
            So02P2State ref_st;
            ref_st.init(g, pc, seed);
            So02P2State ref_st_1 = ref_st;

            size_t E = g.src.size();
            uint64_t est_bytes = (N + 1) * sizeof(uint64_t) + E * (sizeof(uint32_t) + sizeof(int8_t) + sizeof(float))
                               + N * (sizeof(uint8_t) + 3 * sizeof(float) + 2 * sizeof(GpuNodeState));
            if (!check_memory_safe(est_bytes)) {
                std::cerr << "Memory cap exceeded for N=" << N << "\n";
                return 1;
            }

            id<MTLBuffer> b_rp = [device newBufferWithBytes:g.row_ptr.data() length:(N + 1) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_src = [device newBufferWithBytes:g.src.data() length:E * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ek = [device newBufferWithBytes:g.edge_kind.data() length:E * sizeof(int8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_role = [device newBufferWithBytes:g.role.data() length:N * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jit = [device newBufferWithBytes:g.coeff_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ang = [device newBufferWithBytes:g.angle_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_om = [device newBufferWithBytes:ref_st.s.omega.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_we = [device newBufferWithBytes:ref_st.s.w_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_s0 = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s1 = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
            auto* s0p = static_cast<GpuNodeState*>([b_s0 contents]);
            for (uint32_t i = 0; i < N; ++i) {
                s0p[i] = GpuNodeState{
                    ref_st.s.a[i], ref_st.s.r[i], ref_st.s.m[i], ref_st.s.q[i], ref_st.s.v[i],
                    ref_st.s.e_fast[i], ref_st.s.e_slow[i], ref_st.s.p_coinc[i], ref_st.s.r_exc[i]
                };
            }
            std::memset([b_s1 contents], 0, N * sizeof(GpuNodeState));

            M5Params params = make_m5_params(N, pc);
            MTLSize grid = MTLSizeMake(N, 1, 1);
            MTLSize tg = MTLSizeMake(256, 1, 1);

            // 1-step parity check on separate buffer
            {
                id<MTLBuffer> b_we1 = [device newBufferWithBytes:ref_st_1.s.w_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_1a = [device newBufferWithBytes:[b_s0 contents] length:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_1b = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd1 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
                [enc1 setComputePipelineState:pso];
                [enc1 setBuffer:b_rp offset:0 atIndex:0];
                [enc1 setBuffer:b_src offset:0 atIndex:1];
                [enc1 setBuffer:b_ek offset:0 atIndex:2];
                [enc1 setBuffer:b_role offset:0 atIndex:3];
                [enc1 setBuffer:b_jit offset:0 atIndex:4];
                [enc1 setBuffer:b_ang offset:0 atIndex:5];
                [enc1 setBuffer:b_om offset:0 atIndex:6];
                [enc1 setBuffer:b_we1 offset:0 atIndex:7];
                [enc1 setBuffer:b_1a offset:0 atIndex:8];
                [enc1 setBuffer:b_1b offset:0 atIndex:9];
                [enc1 setBytes:&params length:sizeof(params) atIndex:10];
                [enc1 dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc1 endEncoding];
                [cmd1 commit];
                [cmd1 waitUntilCompleted];
                step_so02_p2(g, ref_st_1, pc, default_num_threads());
                const auto* g1 = static_cast<const GpuNodeState*>([b_1b contents]);
                double d1 = 0.0;
                for (uint32_t i = 0; i < N; ++i) {
                    d1 = std::max(d1, std::abs(static_cast<double>(g1[i].a) - ref_st_1.s.a[i]));
                    d1 = std::max(d1, std::abs(static_cast<double>(g1[i].r) - ref_st_1.s.r[i]));
                    d1 = std::max(d1, std::abs(static_cast<double>(g1[i].m) - ref_st_1.s.m[i]));
                    d1 = std::max(d1, std::abs(static_cast<double>(g1[i].q) - ref_st_1.s.q[i]));
                    d1 = std::max(d1, std::abs(static_cast<double>(g1[i].v) - ref_st_1.s.v[i]));
                }
                if (N == 65536) {
                    std::cout << "[1-step parity N=" << N << "] max_diff=" << std::scientific << std::setprecision(2) << d1 << "\n";
                }
            }

            id<MTLBuffer> cur_b = b_s0;
            id<MTLBuffer> nxt_b = b_s1;

            double t0 = now_sec();
            for (uint32_t base_s = 0; base_s < steps; base_s += batch_size) {
                uint32_t count = std::min(batch_size, steps - base_s);
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:b_rp offset:0 atIndex:0];
                [enc setBuffer:b_src offset:0 atIndex:1];
                [enc setBuffer:b_ek offset:0 atIndex:2];
                [enc setBuffer:b_role offset:0 atIndex:3];
                [enc setBuffer:b_jit offset:0 atIndex:4];
                [enc setBuffer:b_ang offset:0 atIndex:5];
                [enc setBuffer:b_om offset:0 atIndex:6];
                [enc setBuffer:b_we offset:0 atIndex:7];
                [enc setBytes:&params length:sizeof(params) atIndex:10];
                for (uint32_t k = 0; k < count; ++k) {
                    [enc setBuffer:cur_b offset:0 atIndex:8];
                    [enc setBuffer:nxt_b offset:0 atIndex:9];
                    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                    std::swap(cur_b, nxt_b);
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if ([cmd status] != MTLCommandBufferStatusCompleted) {
                    std::cerr << "ERROR: Metal command buffer failed at N=" << N << "\n";
                    return 1;
                }
            }
            double dt = now_sec() - t0;

            // CPU reference for exact equivalence check
            const uint32_t hw = default_num_threads();
            for (uint32_t s = 0; s < steps; ++s) {
                step_so02_p2(g, ref_st, pc, hw);
            }

            const auto* gpu_out = static_cast<const GpuNodeState*>([cur_b contents]);
            const auto* gpu_we = static_cast<const float*>([b_we contents]);
            bool finite_ok = true;
            double max_diff = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                const auto& gs = gpu_out[i];
                if (!std::isfinite(gs.a) || !std::isfinite(gs.r) || !std::isfinite(gs.m) ||
                    !std::isfinite(gs.q) || !std::isfinite(gs.v) || !std::isfinite(gs.e_fast) ||
                    !std::isfinite(gs.e_slow) || !std::isfinite(gs.p_coinc) || !std::isfinite(gs.r_exc)) {
                    finite_ok = false;
                }
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.a) - ref_st.s.a[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.r) - ref_st.s.r[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.m) - ref_st.s.m[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.q) - ref_st.s.q[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.v) - ref_st.s.v[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.e_fast) - ref_st.s.e_fast[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.e_slow) - ref_st.s.e_slow[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.p_coinc) - ref_st.s.p_coinc[i]));
                max_diff = std::max(max_diff, std::abs(static_cast<double>(gs.r_exc) - ref_st.s.r_exc[i]));
            }
            double w_max_diff = 0.0;
            for (size_t e = 0; e < E; ++e) {
                w_max_diff = std::max(w_max_diff, std::abs(static_cast<double>(gpu_we[e]) - ref_st.s.w_e[e]));
            }

            double sps = steps / std::max(1e-9, dt);
            double ms = (dt * 1000.0) / steps;
            std::ostringstream md_ss, wd_ss;
            md_ss << std::scientific << std::setprecision(2) << max_diff;
            wd_ss << std::scientific << std::setprecision(2) << w_max_diff;

            std::cout << std::left
                      << std::setw(9)  << N
                      << std::setw(8)  << batch_size
                      << std::setw(10) << std::fixed << std::setprecision(4) << dt
                      << std::setw(12) << std::fixed << std::setprecision(1) << sps
                      << std::setw(11) << std::fixed << std::setprecision(4) << ms
                      << std::setw(13) << md_ss.str()
                      << std::setw(12) << wd_ss.str()
                      << (finite_ok ? "OK" : "FAIL")
                      << "\n";
        }
    }
    return 0;
}
