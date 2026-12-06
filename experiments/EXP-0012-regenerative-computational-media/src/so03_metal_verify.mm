#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "common.hpp"
#include "so03_apparatus.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "so03_metal_verify.mm requires ARC (-fobjc-arc)"
#endif

namespace {

// 12 floats = 48 bytes (naturally 16-byte aligned, matches Metal NodeState)
struct GpuNodeState {
    float a, r, m, q, v;
    float e_fast, e_slow, p_coinc, r_exc;
    float h_bore, nu_nov, bg_b_base;
};

struct GpuSampleOut {
    uint32_t a_sum_q[4];
    uint32_t b_sum_q[4];
    uint32_t bgA_sum_q;
    uint32_t bgB_sum_q;
    uint32_t a_cnt[4];
    uint32_t b_cnt[4];
    uint32_t bgA_cnt;
    uint32_t bgB_cnt;
    uint32_t nan_cnt;
};

struct alignas(16) P2MetalParams {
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
    float bg_b_base_rate;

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

    // SO-03 P2_BG_ADAPT (A4_v2_hiTh) parameters
    float rep_decay;
    float rep_rate;
    float rep_th;
    float rep_gain;
    float x_min;

    float kappa;
    float g_nu;
    float a_nu;
    float g_sens;

    float g_h;
    float a_h;
    float th_h;
    float d_h;

    float c_h;
    float c_nu;
    float c_nbr_inh;
    float min_mod_suppress;

    float c_eta_h_fast;
    float c_eta_h_slow;
    float c_eta_nu;
    float eta_ltd_base;
    float eta_ltd_nov;
    float e_ltd_th;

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

static P2MetalParams make_p2_metal_params(uint32_t N, const exp0012::So03Config& cfg_a) {
    const auto& pc = cfg_a.p2;
    const auto& c = pc.base;
    const auto& scfg = c.so01;
    const auto& g0 = scfg.g0;
    const auto& cfg = g0.wp03;

    P2MetalParams p{};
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
    p.bg_b_base_rate = cfg_a.bg_b_base_rate;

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

    p.rep_decay = cfg_a.rep_decay;
    p.rep_rate = cfg_a.rep_rate;
    p.rep_th = cfg_a.rep_th;
    p.rep_gain = cfg_a.rep_gain;
    p.x_min = cfg_a.x_min;

    p.kappa = cfg_a.kappa;
    p.g_nu = cfg_a.g_nu;
    p.a_nu = cfg_a.a_nu;
    p.g_sens = cfg_a.g_sens;

    p.g_h = cfg_a.g_h;
    p.a_h = cfg_a.a_h;
    p.th_h = cfg_a.th_h;
    p.d_h = cfg_a.d_h;

    p.c_h = cfg_a.c_h;
    p.c_nu = cfg_a.c_nu;
    p.c_nbr_inh = cfg_a.c_nbr_inh;
    p.min_mod_suppress = cfg_a.min_mod_suppress;

    p.c_eta_h_fast = cfg_a.c_eta_h_fast;
    p.c_eta_h_slow = cfg_a.c_eta_h_slow;
    p.c_eta_nu = cfg_a.c_eta_nu;
    p.eta_ltd_base = cfg_a.eta_ltd_base;
    p.eta_ltd_nov = cfg_a.eta_ltd_nov;
    p.e_ltd_th = cfg_a.e_ltd_th;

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

static const char* kP2MetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#pragma METAL FP_CONTRACT OFF

struct NodeState {
    float a, r, m, q, v;
    float e_fast, e_slow, p_coinc, r_exc;
    float h_bore, nu_nov, bg_b_base;
};

struct SampleOut {
    atomic_uint a_sum_q[4];
    atomic_uint b_sum_q[4];
    atomic_uint bgA_sum_q;
    atomic_uint bgB_sum_q;
    atomic_uint a_cnt[4];
    atomic_uint b_cnt[4];
    atomic_uint bgA_cnt;
    atomic_uint bgB_cnt;
    atomic_uint nan_cnt;
};

struct P2MetalParams {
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
    float bg_b_base_rate;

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

    float rep_decay;
    float rep_rate;
    float rep_th;
    float rep_gain;
    float x_min;

    float kappa;
    float g_nu;
    float a_nu;
    float g_sens;

    float g_h;
    float a_h;
    float th_h;
    float d_h;

    float c_h;
    float c_nu;
    float c_nbr_inh;
    float min_mod_suppress;

    float c_eta_h_fast;
    float c_eta_h_slow;
    float c_eta_nu;
    float eta_ltd_base;
    float eta_ltd_nov;
    float e_ltd_th;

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

kernel void p2_bg_adapt_csr_step(
    device const ulong* row_ptr      [[buffer(0)]],
    device const uint* src           [[buffer(1)]],
    device const char* edge_kind     [[buffer(2)]],
    device const uchar* role_buf     [[buffer(3)]],
    device const float* coeff_jitter [[buffer(4)]],
    device const float* angle_jitter [[buffer(5)]],
    device const float* omega        [[buffer(6)]],
    device float* w_e                [[buffer(7)]],
    device float* rep_e              [[buffer(8)]],
    device const NodeState* cur      [[buffer(9)]],
    device NodeState* nxt            [[buffer(10)]],
    constant P2MetalParams& p        [[buffer(11)]],
    uint i                           [[thread_position_in_grid]])
{
    if (i >= p.N) return;

    uchar role = role_buf[i];
    float jit = coeff_jitter[i];
    ulong e0 = row_ptr[i];
    ulong e1 = row_ptr[i + 1];
    NodeState si = cur[i];
    NodeState out = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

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
        float lat_inh = 0.0f, nu_nbr_sum = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
        float inter_drive = 0.0f;
        int c_in = 0, c_s = 0, c_b = 0, c_lat = 0;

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
                nu_nbr_sum += sj.nu_nov;
                ++c_lat;
            } else if (ek == 3) {
                bg_in += mhypot(sj.a, sj.r);
                bg_x += sj.a;
                bg_m += sj.m;
                ++c_b;
            } else if (ek == 8) {
                float g_rep = max(p.x_min, 1.0f - p.rep_gain * max(0.0f, rep_e[e] - p.rep_th));
                float eff_w = w_e[e] * g_rep;
                inter_drive += eff_w * sj.e_fast;
            }
        }
        if (c_in > 0) intra_a /= (float)c_in;
        if (c_s > 0) {
            sens_a /= (float)c_s; sens_r /= (float)c_s; sens_m /= (float)c_s;
            sens_q /= (float)c_s; sens_v /= (float)c_s;
        }
        if (c_b > 0) { bg_in /= (float)c_b; bg_x /= (float)c_b; bg_m /= (float)c_b; }
        float nu_nbr = (c_lat > 0) ? (nu_nbr_sum / (float)c_lat) : 0.0f;

        float sa = max(0.0f, sens_a);
        float coinc = 0.0f;
        if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
        else if (role == 2) coinc = sa * sens_m * max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
        else if (role == 3) coinc = sa * sens_q * max(0.0f, 1.0f - 1.8f * sens_m) * max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
        else if (role == 4) coinc = sa * max(0.0f, sens_v - 0.04f) * max(0.0f, 1.0f - 2.4f * sens_q) * max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
        coinc = (coinc > 0.20f) ? (p.sens_salience * p.coinc_scale * (coinc - 0.20f)) : 0.0f;

        float delta_nov = max(0.0f, coinc - p.kappa * inter_drive);
        float nu_nov_n = clamp((1.0f - p.g_nu) * si.nu_nov + p.a_nu * delta_nov, 0.0f, 1.0f);
        float is_unnovel = (coinc <= 0.0f) ? 1.0f : 0.0f;
        float h_bore_n = clamp((1.0f - p.g_h) * si.h_bore
                               + p.a_h * max(0.0f, si.a - p.th_h) * is_unnovel
                               - p.d_h * nu_nov_n, 0.0f, 1.0f);

        float h_cur = si.h_bore;
        float bore_term = max(p.min_mod_suppress, 1.0f - p.c_h * h_cur);
        float mod_suppress = bore_term / (1.0f + p.c_nu * nu_nbr);
        float coinc_eff = coinc * (1.0f + p.g_sens * nu_nov_n);
        float nbr_inh_term = p.c_nbr_inh * nu_nbr;

        float eta_fast_eff = max(0.15f, 1.0f - p.c_eta_h_fast * h_cur) * (1.0f + p.c_eta_nu * nu_nov_n);
        float eta_slow_eff = max(0.25f, 1.0f - p.c_eta_h_slow * h_cur) * (1.0f + 0.5f * p.c_eta_nu * nu_nov_n);
        float eta_ltd = p.eta_ltd_base + p.eta_ltd_nov * nu_nov_n;

        float bg_eff = p.bg_to_rec * (0.4f * bg_in + 1.4f * bg_m);
        float u = si.a, rec = si.v, mod_g = si.m, fat_q = si.q;
        float ready = max(0.0f, 1.0f - 1.8f * fat_q);
        ready = ready * ready * max(0.0f, 1.0f - 1.5f * rec);

        float rexc = si.r_exc;
        float endo_in = 0.0f;
        if (p.endo_bg_gain > 0.0f && bg_in > 0.05f) {
            float bg_gate = min(1.0f, bg_in / 0.45f);
            float local_pos = 0.55f + 0.45f * max(0.0f, bg_x);
            endo_in = mod_suppress * ready * bg_gate * (p.endo_bg_gain * rexc * local_pos);
        }
        float rexc_n = rexc;
        if (u > 0.14f) rexc_n = p.endo_disch_decay * rexc;
        else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
        else if (bg_in > 0.05f && p.endo_bg_gain > 0.0f) {
            rexc_n = min(1.0f, rexc + p.endo_charge_rate * bg_in * ready * (1.0f - rexc));
        }

        float bg_gate_p = (bg_in > 0.05f) ? min(1.0f, bg_in / 0.45f) : 0.0f;
        float plastic_in = mod_suppress * ready * bg_gate_p * p.w_drive_gain * inter_drive;

        float fat_term = p.rec_fatigue_gain * fat_q * fat_q;
        float drive = jit * (coinc_eff + endo_in + plastic_in
                             + (p.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                             - p.rec_inh * rec - p.lat_inh * lat_inh - fat_term - nbr_inh_term);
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
        out.h_bore = h_bore_n; out.nu_nov = nu_nov_n; out.bg_b_base = 0.0f;

        // Slow rep_e update on ek==8 (before plasticity, using current w_e[e])
        for (ulong e = e0; e < e1; ++e) {
            if (edge_kind[e] != 8) continue;
            uint j = src[e];
            float rep_fire = max(0.0f, cur[j].a - 0.18f);
            rep_e[e] = clamp((1.0f - p.rep_decay) * rep_e[e] + p.rep_rate * w_e[e] * rep_fire, 0.0f, 1.0f);
        }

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
                    dw += (eta_fast_eff * p.m5_eta_fast * ef_eff + eta_slow_eff * p.m5_eta_slow * es_eff)
                          * post_exc * (1.0f - w);
                } else if (eta_ltd > 0.0f && sj.e_slow < p.e_ltd_th) {
                    dw -= eta_ltd * post_exc * max(0.0f, w - p.w_init);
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

        float base_b = si.bg_b_base;
        float base_bn = (p.bg_b_base_rate > 0.0f)
            ? clamp((1.0f - p.bg_b_base_rate) * base_b + p.bg_b_base_rate * bg_m, 0.0f, 1.0f)
            : base_b;

        float emag = (c_e > 0) ? mhypot(ex, ey) : 0.0f;
        float p_new = (emag > p.b_pcoinc_em_th)
            ? min(1.0f, si.p_coinc + p.b_pcoinc_rate * (emag - p.b_pcoinc_em_th + 0.05f))
            : (p.b_pcoinc_decay * si.p_coinc);

        float ext_in = 0.0f;
        if (c_e > 0 && emag > 1e-4f) {
            float bg_m_rel = max(0.0f, bg_m - base_b);
            float ctx_sig = bg_m_rel + p.b_ctx_amp_weight * max(0.0f, bg_in - p.local_tonic);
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
        out.p_coinc = p_new; out.bg_b_base = base_bn;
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

kernel void sample_ab_step(
    device const NodeState* st       [[buffer(0)]],
    device const uchar* role_buf     [[buffer(1)]],
    device SampleOut* samples        [[buffer(2)]],
    constant uint& N                 [[buffer(3)]],
    constant uint& step_idx          [[buffer(4)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint num_tgs                     [[threadgroups_per_grid]])
{
    uint gid = tgid * tg_size + tid;
    uint stride = tg_size * num_tgs;

    float la[4] = {0, 0, 0, 0};
    float lb[4] = {0, 0, 0, 0};
    uint lca[4] = {0, 0, 0, 0};
    uint lcb[4] = {0, 0, 0, 0};
    float lbgA = 0.0f, lbgB = 0.0f;
    uint lcbgA = 0, lcbgB = 0;
    uint lnan = 0;

    for (uint i = gid; i < N; i += stride) {
        NodeState s = st[i];
        if (!isfinite(s.a) || !isfinite(s.r) || !isfinite(s.m) || !isfinite(s.q) || !isfinite(s.v)) {
            ++lnan;
        }
        uchar role = role_buf[i];
        if (role >= 1 && role <= 4) {
            uint k = role - 1;
            la[k] += s.a;
            lca[k]++;
        } else if (role >= 8 && role <= 11) {
            uint k = role - 8;
            lb[k] += s.a;
            lcb[k]++;
        } else if (role == 5) {
            lbgA += mhypot(s.a, s.r);
            lcbgA++;
        } else if (role == 12) {
            lbgB += mhypot(s.a, s.r);
            lcbgB++;
        }
    }

    // Threadgroup reduction using shared memory
    threadgroup float tg_a[4][256];
    threadgroup float tg_b[4][256];
    threadgroup uint  tg_ca[4][256];
    threadgroup uint  tg_cb[4][256];
    threadgroup float tg_bgA[256];
    threadgroup float tg_bgB[256];
    threadgroup uint  tg_cbgA[256];
    threadgroup uint  tg_cbgB[256];
    threadgroup uint  tg_nan[256];

    for (int k = 0; k < 4; ++k) {
        tg_a[k][tid] = la[k];
        tg_b[k][tid] = lb[k];
        tg_ca[k][tid] = lca[k];
        tg_cb[k][tid] = lcb[k];
    }
    tg_bgA[tid] = lbgA;
    tg_bgB[tid] = lbgB;
    tg_cbgA[tid] = lcbgA;
    tg_cbgB[tid] = lcbgB;
    tg_nan[tid] = lnan;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = tg_size >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            for (int k = 0; k < 4; ++k) {
                tg_a[k][tid] += tg_a[k][tid + off];
                tg_b[k][tid] += tg_b[k][tid + off];
                tg_ca[k][tid] += tg_ca[k][tid + off];
                tg_cb[k][tid] += tg_cb[k][tid + off];
            }
            tg_bgA[tid] += tg_bgA[tid + off];
            tg_bgB[tid] += tg_bgB[tid + off];
            tg_cbgA[tid] += tg_cbgA[tid + off];
            tg_cbgB[tid] += tg_cbgB[tid + off];
            tg_nan[tid] += tg_nan[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        device SampleOut& dst = samples[step_idx];
        for (int k = 0; k < 4; ++k) {
            if (tg_ca[k][0] > 0) {
                atomic_fetch_add_explicit(&dst.a_sum_q[k], (uint)max(0.0f, tg_a[k][0] * 10000.0f), memory_order_relaxed);
                atomic_fetch_add_explicit(&dst.a_cnt[k], tg_ca[k][0], memory_order_relaxed);
            }
            if (tg_cb[k][0] > 0) {
                atomic_fetch_add_explicit(&dst.b_sum_q[k], (uint)max(0.0f, tg_b[k][0] * 10000.0f), memory_order_relaxed);
                atomic_fetch_add_explicit(&dst.b_cnt[k], tg_cb[k][0], memory_order_relaxed);
            }
        }
        if (tg_cbgA[0] > 0) {
            atomic_fetch_add_explicit(&dst.bgA_sum_q, (uint)max(0.0f, tg_bgA[0] * 10000.0f), memory_order_relaxed);
            atomic_fetch_add_explicit(&dst.bgA_cnt, tg_cbgA[0], memory_order_relaxed);
        }
        if (tg_cbgB[0] > 0) {
            atomic_fetch_add_explicit(&dst.bgB_sum_q, (uint)max(0.0f, tg_bgB[0] * 10000.0f), memory_order_relaxed);
            atomic_fetch_add_explicit(&dst.bgB_cnt, tg_cbgB[0], memory_order_relaxed);
        }
        if (tg_nan[0] > 0) {
            atomic_fetch_add_explicit(&dst.nan_cnt, tg_nan[0], memory_order_relaxed);
        }
    }
}
)METAL";

static void upload_so03_state(const exp0012::So03State& st, uint32_t N, GpuNodeState* dst) {
    for (uint32_t i = 0; i < N; ++i) {
        dst[i] = GpuNodeState{
            st.p2.s.a[i], st.p2.s.r[i], st.p2.s.m[i], st.p2.s.q[i], st.p2.s.v[i],
            st.p2.s.e_fast[i], st.p2.s.e_slow[i], st.p2.s.p_coinc[i], st.p2.s.r_exc[i],
            st.h_bore[i], st.nu_nov[i], st.bg_b_base[i]
        };
    }
}

} // namespace

int main() {
    using namespace exp0012;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "ERROR: No Metal device available\n";
            return 1;
        }

        std::cout << "=== SO-03 Phase 7M Metal 4 GPU Verification (SO03_P2_BGAdapt / A4_v2_hiTh) ===\n";
        std::cout << "Device: " << [[device name] UTF8String]
                  << " (recommendedMaxWorkingSet="
                  << std::fixed << std::setprecision(2)
                  << (static_cast<double>([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB)\n";

        NSString* src_str = [NSString stringWithUTF8String:kP2MetalSource];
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
        id<MTLFunction> fn_step = [lib newFunctionWithName:@"p2_bg_adapt_csr_step"];
        id<MTLFunction> fn_samp = [lib newFunctionWithName:@"sample_ab_step"];
        id<MTLComputePipelineState> pso_step = [device newComputePipelineStateWithFunction:fn_step error:&err];
        id<MTLComputePipelineState> pso_samp = [device newComputePipelineStateWithFunction:fn_samp error:&err];
        if (!pso_step || !pso_samp) {
            std::cerr << "ERROR: PSO failed\n";
            return 1;
        }
        double compile_dt = now_sec() - t_comp0;
        std::cout << "Runtime compile + PSO time: " << std::fixed << std::setprecision(4) << compile_dt << " s\n\n";

        id<MTLCommandQueue> queue = [device newCommandQueue];
        const So03Config cfg = make_so03_config(So03Candidate::P2_BG_ADAPT);
        const uint64_t seed = 4001ULL;
        const uint32_t hw_threads = default_num_threads();
        PersistentPool pool(hw_threads, true);

        // ----------------------------------------------------------------
        // 1. 1-step parity & 2. Sustained throughput (65k & 262k, 2000 steps)
        // ----------------------------------------------------------------
        std::cout << "--- 1 & 2. Parity & Sustained Throughput (2000 steps, batch=128 vs " << hw_threads << "T CPU Pool) ---\n";
        std::cout << std::left
                  << std::setw(9)  << "N"
                  << std::setw(12) << "1StepDiff"
                  << std::setw(12) << "CPU_Wall(s)"
                  << std::setw(12) << "CPU_Steps/s"
                  << std::setw(12) << "GPU_Wall(s)"
                  << std::setw(12) << "GPU_Steps/s"
                  << std::setw(11) << "GPU_ms/st"
                  << "Speedup\n";

        const uint32_t bench_sizes[] = {65536, 262144};
        const uint32_t bench_steps = 2000;
        const uint32_t batch_size = 128;

        for (uint32_t N : bench_sizes) {
            uint32_t num_groups = std::max(1u, N / 65536u);
            So02Graph g = build_so02_graph(N, num_groups, seed, cfg.p2.base.b_angle_jitter);

            // CPU 18T PersistentPool benchmark
            So03State cpu_st;
            cpu_st.init(g, cfg, seed);
            double ct0 = now_sec();
            bool cpu_ok = true;
            for (uint32_t s = 0; s < bench_steps; ++s) {
                cpu_ok &= step_so03(g, cpu_st, cfg, pool);
            }
            double cpu_dt = now_sec() - ct0;
            double cpu_sps = bench_steps / std::max(1e-9, cpu_dt);

            // GPU setup
            So03State init_st;
            init_st.init(g, cfg, seed);
            size_t E = g.src.size();

            id<MTLBuffer> b_rp = [device newBufferWithBytes:g.row_ptr.data() length:(N + 1) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_src = [device newBufferWithBytes:g.src.data() length:E * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ek = [device newBufferWithBytes:g.edge_kind.data() length:E * sizeof(int8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_role = [device newBufferWithBytes:g.role.data() length:N * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jit = [device newBufferWithBytes:g.coeff_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ang = [device newBufferWithBytes:g.angle_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_om = [device newBufferWithBytes:init_st.p2.s.omega.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_we = [device newBufferWithBytes:init_st.p2.s.w_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_repe = [device newBufferWithBytes:init_st.rep_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_s0 = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s1 = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
            upload_so03_state(init_st, N, static_cast<GpuNodeState*>([b_s0 contents]));
            std::memset([b_s1 contents], 0, N * sizeof(GpuNodeState));

            P2MetalParams params = make_p2_metal_params(N, cfg);
            MTLSize grid = MTLSizeMake(N, 1, 1);
            MTLSize tg = MTLSizeMake(256, 1, 1);

            // 1-step parity check (on separate buffers so benchmark starts clean)
            double parity_diff = 0.0;
            {
                So03State ref1 = init_st;
                step_so03(g, ref1, cfg, pool);

                id<MTLBuffer> b_we1 = [device newBufferWithBytes:init_st.p2.s.w_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_re1 = [device newBufferWithBytes:init_st.rep_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_1a = [device newBufferWithBytes:[b_s0 contents] length:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_1b = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];

                id<MTLCommandBuffer> cmd1 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
                [enc1 setComputePipelineState:pso_step];
                [enc1 setBuffer:b_rp offset:0 atIndex:0];
                [enc1 setBuffer:b_src offset:0 atIndex:1];
                [enc1 setBuffer:b_ek offset:0 atIndex:2];
                [enc1 setBuffer:b_role offset:0 atIndex:3];
                [enc1 setBuffer:b_jit offset:0 atIndex:4];
                [enc1 setBuffer:b_ang offset:0 atIndex:5];
                [enc1 setBuffer:b_om offset:0 atIndex:6];
                [enc1 setBuffer:b_we1 offset:0 atIndex:7];
                [enc1 setBuffer:b_re1 offset:0 atIndex:8];
                [enc1 setBuffer:b_1a offset:0 atIndex:9];
                [enc1 setBuffer:b_1b offset:0 atIndex:10];
                [enc1 setBytes:&params length:sizeof(params) atIndex:11];
                [enc1 dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc1 endEncoding];
                [cmd1 commit];
                [cmd1 waitUntilCompleted];

                const auto* g1 = static_cast<const GpuNodeState*>([b_1b contents]);
                const auto* gw1 = static_cast<const float*>([b_we1 contents]);
                const auto* gr1 = static_cast<const float*>([b_re1 contents]);
                for (uint32_t i = 0; i < N; ++i) {
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].a) - ref1.p2.s.a[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].r) - ref1.p2.s.r[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].m) - ref1.p2.s.m[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].q) - ref1.p2.s.q[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].v) - ref1.p2.s.v[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].e_fast) - ref1.p2.s.e_fast[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].e_slow) - ref1.p2.s.e_slow[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].p_coinc) - ref1.p2.s.p_coinc[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].r_exc) - ref1.p2.s.r_exc[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].h_bore) - ref1.h_bore[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].nu_nov) - ref1.nu_nov[i]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(g1[i].bg_b_base) - ref1.bg_b_base[i]));
                }
                for (size_t e = 0; e < E; ++e) {
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(gw1[e]) - ref1.p2.s.w_e[e]));
                    parity_diff = std::max(parity_diff, std::abs(static_cast<double>(gr1[e]) - ref1.rep_e[e]));
                }
            }

            id<MTLBuffer> cur_b = b_s0, nxt_b = b_s1;
            double gt0 = now_sec();
            for (uint32_t base_s = 0; base_s < bench_steps; base_s += batch_size) {
                uint32_t count = std::min(batch_size, bench_steps - base_s);
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_step];
                [enc setBuffer:b_rp offset:0 atIndex:0];
                [enc setBuffer:b_src offset:0 atIndex:1];
                [enc setBuffer:b_ek offset:0 atIndex:2];
                [enc setBuffer:b_role offset:0 atIndex:3];
                [enc setBuffer:b_jit offset:0 atIndex:4];
                [enc setBuffer:b_ang offset:0 atIndex:5];
                [enc setBuffer:b_om offset:0 atIndex:6];
                [enc setBuffer:b_we offset:0 atIndex:7];
                [enc setBuffer:b_repe offset:0 atIndex:8];
                [enc setBytes:&params length:sizeof(params) atIndex:11];
                for (uint32_t k = 0; k < count; ++k) {
                    [enc setBuffer:cur_b offset:0 atIndex:9];
                    [enc setBuffer:nxt_b offset:0 atIndex:10];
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
            double gpu_dt = now_sec() - gt0;
            double gpu_sps = bench_steps / std::max(1e-9, gpu_dt);
            double gpu_ms = (gpu_dt * 1000.0) / bench_steps;
            double speedup = cpu_dt / std::max(1e-9, gpu_dt);

            std::ostringstream pd_ss, sp_ss;
            pd_ss << std::scientific << std::setprecision(2) << parity_diff;
            sp_ss << std::fixed << std::setprecision(2) << speedup << "x";

            std::cout << std::left
                      << std::setw(9)  << N
                      << std::setw(12) << pd_ss.str()
                      << std::setw(12) << std::fixed << std::setprecision(4) << cpu_dt
                      << std::setw(12) << std::fixed << std::setprecision(1) << cpu_sps
                      << std::setw(12) << std::fixed << std::setprecision(4) << gpu_dt
                      << std::setw(12) << std::fixed << std::setprecision(1) << gpu_sps
                      << std::setw(11) << std::fixed << std::setprecision(4) << gpu_ms
                      << sp_ss.str() << (cpu_ok ? "" : " [CPU_FAIL]") << "\n";
        }

        // ----------------------------------------------------------------
        // 3. Ultra-Long 50,000-Step Uninterrupted Silent Vitality Stress Test
        // ----------------------------------------------------------------
        std::cout << "\n--- 3. Ultra-Long 50,000-Step Silent Vitality Stress Test (N=65536, seed=4001, GPU) ---\n";
        {
            const uint32_t N = 65536;
            const uint32_t long_steps = 50000;
            So02Graph g = build_so02_graph(N, 1, seed, cfg.p2.base.b_angle_jitter);
            So03State init_st;
            init_st.init(g, cfg, seed);
            size_t E = g.src.size();

            id<MTLBuffer> b_rp = [device newBufferWithBytes:g.row_ptr.data() length:(N + 1) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_src = [device newBufferWithBytes:g.src.data() length:E * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ek = [device newBufferWithBytes:g.edge_kind.data() length:E * sizeof(int8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_role = [device newBufferWithBytes:g.role.data() length:N * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jit = [device newBufferWithBytes:g.coeff_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ang = [device newBufferWithBytes:g.angle_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_om = [device newBufferWithBytes:init_st.p2.s.omega.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_we = [device newBufferWithBytes:init_st.p2.s.w_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_repe = [device newBufferWithBytes:init_st.rep_e.data() length:E * sizeof(float) options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_s0 = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s1 = [device newBufferWithLength:N * sizeof(GpuNodeState) options:MTLResourceStorageModeShared];
            upload_so03_state(init_st, N, static_cast<GpuNodeState*>([b_s0 contents]));
            std::memset([b_s1 contents], 0, N * sizeof(GpuNodeState));

            id<MTLBuffer> b_samples = [device newBufferWithLength:long_steps * sizeof(GpuSampleOut) options:MTLResourceStorageModeShared];
            std::memset([b_samples contents], 0, long_steps * sizeof(GpuSampleOut));

            P2MetalParams params = make_p2_metal_params(N, cfg);
            MTLSize grid = MTLSizeMake(N, 1, 1);
            MTLSize tg = MTLSizeMake(256, 1, 1);
            MTLSize samp_tgs = MTLSizeMake(16, 1, 1);

            id<MTLBuffer> cur_b = b_s0, nxt_b = b_s1;
            double lt0 = now_sec();
            for (uint32_t base_s = 0; base_s < long_steps; base_s += batch_size) {
                uint32_t count = std::min(batch_size, long_steps - base_s);
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                for (uint32_t k = 0; k < count; ++k) {
                    uint32_t step_idx = base_s + k;
                    [enc setComputePipelineState:pso_step];
                    [enc setBuffer:b_rp offset:0 atIndex:0];
                    [enc setBuffer:b_src offset:0 atIndex:1];
                    [enc setBuffer:b_ek offset:0 atIndex:2];
                    [enc setBuffer:b_role offset:0 atIndex:3];
                    [enc setBuffer:b_jit offset:0 atIndex:4];
                    [enc setBuffer:b_ang offset:0 atIndex:5];
                    [enc setBuffer:b_om offset:0 atIndex:6];
                    [enc setBuffer:b_we offset:0 atIndex:7];
                    [enc setBuffer:b_repe offset:0 atIndex:8];
                    [enc setBuffer:cur_b offset:0 atIndex:9];
                    [enc setBuffer:nxt_b offset:0 atIndex:10];
                    [enc setBytes:&params length:sizeof(params) atIndex:11];
                    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                    std::swap(cur_b, nxt_b);

                    [enc setComputePipelineState:pso_samp];
                    [enc setBuffer:cur_b offset:0 atIndex:0];
                    [enc setBuffer:b_role offset:0 atIndex:1];
                    [enc setBuffer:b_samples offset:0 atIndex:2];
                    [enc setBytes:&N length:sizeof(N) atIndex:3];
                    [enc setBytes:&step_idx length:sizeof(step_idx) atIndex:4];
                    [enc dispatchThreadgroups:samp_tgs threadsPerThreadgroup:tg];
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if ([cmd status] != MTLCommandBufferStatusCompleted) {
                    std::cerr << "ERROR: Metal 50k command buffer failed\n";
                    return 1;
                }
            }
            double long_dt = now_sec() - lt0;
            double long_sps = long_steps / std::max(1e-9, long_dt);

            const auto* sout = static_cast<const GpuSampleOut*>([b_samples contents]);
            uint64_t total_nans = 0;
            double bgA_sum = 0.0, bgB_sum = 0.0, bgA_max = 0.0, bgB_max = 0.0;

            ContiguousEventDetector det_all;
            uint32_t win_ev[5] = {0, 0, 0, 0, 0};
            for (uint32_t s = 0; s < long_steps; ++s) {
                total_nans += sout[s].nan_cnt;
                FastActSample fs{};
                for (int k = 0; k < 4; ++k) {
                    fs.a[k] = sout[s].a_cnt[k] ? (sout[s].a_sum_q[k] / (10000.0 * sout[s].a_cnt[k])) : 0.0;
                    fs.b[k] = sout[s].b_cnt[k] ? (sout[s].b_sum_q[k] / (10000.0 * sout[s].b_cnt[k])) : 0.0;
                }
                double bgA = sout[s].bgA_cnt ? (sout[s].bgA_sum_q / (10000.0 * sout[s].bgA_cnt)) : 0.0;
                double bgB = sout[s].bgB_cnt ? (sout[s].bgB_sum_q / (10000.0 * sout[s].bgB_cnt)) : 0.0;
                bgA_sum += bgA;
                bgB_sum += bgB;
                bgA_max = std::max(bgA_max, bgA);
                bgB_max = std::max(bgB_max, bgB);

                size_t prev_ev = det_all.events.size();
                det_all.update(s, fs);
                if (det_all.events.size() > prev_ev) {
                    uint32_t w = std::min(4u, s / 10000u);
                    win_ev[w] += static_cast<uint32_t>(det_all.events.size() - prev_ev);
                }
            }
            det_all.finalize(long_steps);

            auto mem = query_memory();
            std::cout << "Wall: " << std::fixed << std::setprecision(4) << long_dt << " s"
                      << " | Steps/s: " << std::fixed << std::setprecision(1) << long_sps
                      << " (" << std::fixed << std::setprecision(4) << (long_dt * 1000.0 / long_steps) << " ms/step)"
                      << " | NaNs: " << total_nans
                      << " | PeakRSS: " << std::fixed << std::setprecision(1) << (mem.peak_rss_bytes / (1024.0 * 1024.0)) << " MiB\n";
            std::cout << "bgA_amp: mean=" << std::fixed << std::setprecision(4) << (bgA_sum / long_steps)
                      << " max=" << bgA_max
                      << " | bgB_amp: mean=" << (bgB_sum / long_steps)
                      << " max=" << bgB_max << "\n";
            std::cout << "Total events: " << det_all.events.size()
                      << " | latched=" << det_all.latched_count
                      << " | terminal_open=" << det_all.terminal_open
                      << " | 5x10k windows (W0..W4): ["
                      << win_ev[0] << ", " << win_ev[1] << ", " << win_ev[2] << ", " << win_ev[3] << ", " << win_ev[4] << "]\n";
        }
    }
    return 0;
}
