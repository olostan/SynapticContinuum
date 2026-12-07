#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "so05_metal_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

#if !__has_feature(objc_arc)
#error "so05_metal_engine.mm requires ARC (-fobjc-arc)"
#endif

namespace exp0012 {

namespace {

struct alignas(16) So05F12GpuParams {
    uint32_t N;
    uint32_t B;
    uint64_t E;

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

    // F12 parameters
    uint32_t use_dend_plateau;
    float lam_d;
    float eta_d;
    float gam_d;
    float g_d;

    uint32_t use_bimodal_q;
    float q_recov_fast;
    float q_recov_slow;

    uint32_t use_vip_mismatch;
    float alpha_p;
    float g_vip;
    float a_vip;
    float c_vip_yield;
    float c_vip_inh;

    uint32_t use_nov_gate_fast;
    float eta_fast_base;
    float eta_fast_nov;
    float eta_slow_base;
    float inter_slow_floor;
    float inter_slow_th;
    uint32_t use_r_inter;
    float r_inter_floor;
    float r_inter_th;
    uint32_t use_e_sens;
    float e_sens_gain;
    uint32_t use_pure_slow;

    float kappa_nov;
    float g_nu;
    float a_nu;
    float eta_ltd_base;
    float eta_ltd_nov;
    float e_ltd_th;

    uint32_t use_bore;
    float g_h;
    float a_h;
    float th_h;
    float d_h;
    float c_h;
    float c_eta_h_fast;

    uint32_t use_bg_adapt;
    float bg_b_base_rate;

    uint32_t port_in_len;
    uint32_t b_ctx_len;
};

static So05F12GpuParams make_gpu_params(uint32_t N, uint32_t B, uint64_t E,
                                        uint32_t port_in_len, uint32_t b_ctx_len,
                                        const So04F12Config& cfg_a) {
    const So02P2Config& pc = cfg_a.p2;
    const So02LawConfig& c = pc.base;
    const So01LawConfig& scfg = c.so01;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;

    So05F12GpuParams p{};
    p.N = N;
    p.B = B;
    p.E = E;
    p.port_in_len = port_in_len;
    p.b_ctx_len = b_ctx_len;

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

    p.use_dend_plateau = cfg_a.use_dend_plateau ? 1u : 0u;
    p.lam_d = cfg_a.lam_d;
    p.eta_d = cfg_a.eta_d;
    p.gam_d = cfg_a.gam_d;
    p.g_d   = cfg_a.g_d;

    p.use_bimodal_q = cfg_a.use_bimodal_q ? 1u : 0u;
    p.q_recov_fast = cfg_a.q_recov_fast;
    p.q_recov_slow = cfg_a.q_recov_slow;

    p.use_vip_mismatch = cfg_a.use_vip_mismatch ? 1u : 0u;
    p.alpha_p     = cfg_a.alpha_p;
    p.g_vip       = cfg_a.g_vip;
    p.a_vip       = cfg_a.a_vip;
    p.c_vip_yield = cfg_a.c_vip_yield;
    p.c_vip_inh   = cfg_a.c_vip_inh;

    p.use_nov_gate_fast = cfg_a.use_nov_gate_fast ? 1u : 0u;
    p.eta_fast_base     = cfg_a.eta_fast_base;
    p.eta_fast_nov      = cfg_a.eta_fast_nov;
    p.eta_slow_base     = cfg_a.eta_slow_base;
    p.inter_slow_floor  = cfg_a.inter_slow_floor;
    p.inter_slow_th     = cfg_a.inter_slow_th;
    p.use_r_inter       = cfg_a.use_r_inter ? 1u : 0u;
    p.r_inter_floor     = cfg_a.r_inter_floor;
    p.r_inter_th        = cfg_a.r_inter_th;
    p.use_e_sens        = cfg_a.use_e_sens ? 1u : 0u;
    p.e_sens_gain       = cfg_a.e_sens_gain;
    p.use_pure_slow     = cfg_a.use_pure_slow ? 1u : 0u;

    p.kappa_nov    = cfg_a.kappa_nov;
    p.g_nu         = cfg_a.g_nu;
    p.a_nu         = cfg_a.a_nu;
    p.eta_ltd_base = cfg_a.eta_ltd_base;
    p.eta_ltd_nov  = cfg_a.eta_ltd_nov;
    p.e_ltd_th     = cfg_a.e_ltd_th;

    p.use_bore     = cfg_a.use_bore ? 1u : 0u;
    p.g_h          = cfg_a.g_h;
    p.a_h          = cfg_a.a_h;
    p.th_h         = cfg_a.th_h;
    p.d_h          = cfg_a.d_h;
    p.c_h          = cfg_a.c_h;
    p.c_eta_h_fast = cfg_a.c_eta_h_fast;

    p.use_bg_adapt   = cfg_a.use_bg_adapt ? 1u : 0u;
    p.bg_b_base_rate = cfg_a.bg_b_base_rate;

    return p;
}

static So04F12Config convert_so04_config(const So04Config& cfg) {
    So04F12Config f;
    f.name = so04_family_name(cfg.family);
    f.p2 = cfg.s3.p2;
    const So04F12Params& a = cfg.f12;
    f.use_dend_plateau  = a.use_dend_plateau;
    f.lam_d             = a.lam_d;
    f.eta_d             = a.eta_d;
    f.gam_d             = a.gam_d;
    f.g_d               = a.g_d;
    f.use_bimodal_q     = a.use_bimodal_q;
    f.q_recov_fast      = a.q_recov_fast;
    f.q_recov_slow      = a.q_recov_slow;
    f.use_vip_mismatch  = a.use_vip_mismatch;
    f.alpha_p           = a.alpha_p;
    f.g_vip             = a.g_vip;
    f.a_vip             = a.a_vip;
    f.c_vip_yield       = a.c_vip_yield;
    f.c_vip_inh         = a.c_vip_inh;
    f.use_nov_gate_fast = a.use_nov_gate_fast;
    f.eta_fast_base     = a.eta_fast_base;
    f.eta_fast_nov      = a.eta_fast_nov;
    f.eta_slow_base     = a.eta_slow_base;
    f.inter_slow_floor  = a.inter_slow_floor;
    f.inter_slow_th     = a.inter_slow_th;
    f.use_r_inter       = false;
    f.use_e_sens        = false;
    f.use_pure_slow     = false;
    f.kappa_nov         = a.kappa_nov;
    f.g_nu              = a.g_nu;
    f.a_nu              = a.a_nu;
    f.eta_ltd_base      = a.eta_ltd_base;
    f.eta_ltd_nov       = a.eta_ltd_nov;
    f.e_ltd_th          = a.e_ltd_th;
    f.use_bore          = a.use_bore;
    f.g_h               = a.g_h;
    f.a_h               = a.a_h;
    f.th_h              = a.th_h;
    f.d_h               = a.d_h;
    f.c_h               = a.c_h;
    f.c_eta_h_fast      = a.c_eta_h_fast;
    f.use_bg_adapt      = a.use_bg_adapt;
    f.bg_b_base_rate    = a.bg_b_base_rate;
    return f;
}

static const char* kSo05F12MetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#pragma METAL FP_CONTRACT OFF

struct NodeState {
    float a, r, m, q, v;
    float e_fast, e_slow, p_coinc, r_exc;
    float d_dend, v_vip, nu_nov, h_bore;
    float bg_b_base, r_inter, e_sens;
};

struct ArmControl {
    uint iv;
    int  shuf_target_a;
    float shuf_drive_mag;
    float shuf_cos;
    float shuf_sin;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct ArmInput {
    int   branch;
    uint  t_rel;
    float amp_scale;
    float b_ctx_strength;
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
    atomic_uint nu_nov_sum_q;
    atomic_uint nu_nov_cnt;
};

struct F12Params {
    uint N;
    uint B;
    ulong E;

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

    uint use_dend_plateau;
    float lam_d;
    float eta_d;
    float gam_d;
    float g_d;

    uint use_bimodal_q;
    float q_recov_fast;
    float q_recov_slow;

    uint use_vip_mismatch;
    float alpha_p;
    float g_vip;
    float a_vip;
    float c_vip_yield;
    float c_vip_inh;

    uint use_nov_gate_fast;
    float eta_fast_base;
    float eta_fast_nov;
    float eta_slow_base;
    float inter_slow_floor;
    float inter_slow_th;
    uint use_r_inter;
    float r_inter_floor;
    float r_inter_th;
    uint use_e_sens;
    float e_sens_gain;
    uint use_pure_slow;

    float kappa_nov;
    float g_nu;
    float a_nu;
    float eta_ltd_base;
    float eta_ltd_nov;
    float e_ltd_th;

    uint use_bore;
    float g_h;
    float a_h;
    float th_h;
    float d_h;
    float c_h;
    float c_eta_h_fast;

    uint use_bg_adapt;
    float bg_b_base_rate;

    uint port_in_len;
    uint b_ctx_len;
};

constant float kCos4[4] = { 1.0f,  0.0f, -1.0f,  0.0f };
constant float kSin4[4] = { 0.0f,  1.0f,  0.0f, -1.0f };

constant uint IV_CUT_BG_TO_A        = 1u;
constant uint IV_CUT_INTER_A        = 2u;
constant uint IV_SHUFFLE_INTER_A    = 3u;
constant uint IV_FREEZE_PLASTICITY  = 4u;
constant uint IV_CUT_A_TO_B         = 5u;
constant uint IV_CUT_A_TO_E         = 6u;
constant uint IV_SHUFFLE_E_DIR      = 8u;
constant uint IV_CUT_BG_B_TO_REC_B  = 9u;
constant uint IV_STATIC_BG_B_GAIN   = 10u;
constant uint IV_PASSIVE_M_B_ONLY   = 11u;
constant uint IV_CUT_BG_A_TO_REC_A  = 12u;
constant uint IV_CUT_REC_A_TO_BG_A  = 13u;
constant uint IV_PROBE_NO_ENDO_RAMP = 15u;

inline float mhypot(float x, float y) { return length(float2(x, y)); }

kernel void f12_inject_inputs(
    device const uint* port_in       [[buffer(0)]],
    device const uint* b_ctx_port    [[buffer(1)]],
    device NodeState* cur            [[buffer(2)]],
    device const ArmInput* inputs    [[buffer(3)]],
    constant F12Params& p            [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint k = gid.x;
    uint arm = gid.y;
    if (arm >= p.B) return;

    ArmInput inp = inputs[arm];
    ulong node_off = (ulong)arm * (ulong)p.N;

    if (k < p.port_in_len && inp.branch >= 0) {
        int br = inp.branch;
        uint tr = inp.t_rel;
        bool fire = (br == 0 && (tr == 15u || tr == 16u)) ||
                    (br == 1 && (tr == 12u || tr == 16u)) ||
                    (br == 2 && (tr == 7u  || tr == 16u)) ||
                    (br == 3 && (tr == 0u  || tr == 16u)) ||
                    (br == 4 && (tr == 12u || tr == 16u)) ||
                    (br == 5 && (tr == 12u || tr == 16u));
        if (fire) {
            float mag = 0.42f * inp.amp_scale;
            float sign = 1.0f;
            if (br == 4 && (k % 2u == 1u)) sign = -1.0f;
            else if (br == 5 && tr == 16u) sign = -1.0f;
            uint idx = port_in[k];
            cur[node_off + idx].a = clamp(cur[node_off + idx].a + sign * mag, -1.0f, 1.0f);
        }
    }

    if (k < p.b_ctx_len && inp.b_ctx_strength != 0.0f) {
        uint idx = b_ctx_port[k];
        cur[node_off + idx].m = clamp(cur[node_off + idx].m + inp.b_ctx_strength, 0.0f, 1.0f);
    }
}

kernel void f12_csr_step(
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
    device const ArmControl* ctrls   [[buffer(10)]],
    constant F12Params& p            [[buffer(11)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint arm = gid.y;
    if (i >= p.N || arm >= p.B) return;

    ulong node_off = (ulong)arm * (ulong)p.N;
    ulong edge_off = (ulong)arm * p.E;
    ArmControl ctrl = ctrls[arm];
    uint iv = ctrl.iv;

    uchar role = role_buf[i];
    float jit = coeff_jitter[i];
    ulong e0 = row_ptr[i];
    ulong e1 = row_ptr[i + 1];

    NodeState si = cur[node_off + i];
    NodeState out = {0,0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0};

    if (role == 0) {
        float nbr_a = 0.0f;
        int cnt = 0;
        for (ulong e = e0; e < e1; ++e) {
            nbr_a += cur[node_off + src[e]].a;
            ++cnt;
        }
        nbr_a /= (float)max(1, cnt);
        float an = clamp(0.45f * si.a + 0.30f * nbr_a, -1.0f, 1.0f);
        float coh_a = max(0.0f, 0.5f * si.a + 0.5f * nbr_a);
        float rn = clamp(0.55f * si.r + 0.90f * coh_a, 0.0f, 1.0f);
        float mn = clamp(0.78f * si.m + 0.45f * si.r, 0.0f, 1.0f);
        float qn = clamp(0.90f * si.q + 0.28f * si.m, 0.0f, 1.0f);
        float vn = clamp(0.95f * si.v + 0.16f * si.q, 0.0f, 1.0f);
        out.a = an; out.r = rn; out.m = mn; out.q = qn; out.v = vn;
    } else if (role >= 1 && role <= 4) {
        int a_idx = (int)role - 1;
        float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
        float lat_inh = 0.0f, vip_nbr_sum = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
        float inter_drive = 0.0f;
        int c_in = 0, c_s = 0, c_b = 0, c_lat = 0;

        for (ulong e = e0; e < e1; ++e) {
            uint j = src[e];
            char ek = edge_kind[e];
            NodeState sj = cur[node_off + j];
            if (ek == 0) {
                intra_a += sj.a; ++c_in;
            } else if (ek == 1) {
                sens_a += sj.a; sens_r += sj.r; sens_m += sj.m;
                sens_q += sj.q; sens_v += sj.v; ++c_s;
            } else if (ek == 2) {
                lat_inh += max(0.0f, sj.a);
                vip_nbr_sum += sj.v_vip;
                ++c_lat;
            } else if (ek == 3) {
                bg_in += mhypot(sj.a, sj.r);
                bg_x += sj.a;
                bg_m += sj.m;
                ++c_b;
            } else if (ek == 8) {
                if (iv != IV_CUT_INTER_A && iv != IV_SHUFFLE_INTER_A) {
                    inter_drive += w_e[edge_off + e] * sj.e_fast;
                }
            }
        }
        if (c_in > 0) intra_a /= (float)c_in;
        if (c_s > 0) {
            float inv_s = 1.0f / (float)c_s;
            sens_a *= inv_s; sens_r *= inv_s; sens_m *= inv_s; sens_q *= inv_s; sens_v *= inv_s;
        }
        if (c_b > 0) {
            float inv_b = 1.0f / (float)c_b;
            bg_in *= inv_b; bg_x *= inv_b; bg_m *= inv_b;
        }
        float vip_nbr = (p.use_vip_mismatch && c_lat > 0) ? (vip_nbr_sum / (float)c_lat) : 0.0f;

        float sa = max(0.0f, sens_a);
        float coinc = 0.0f;
        if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
        else if (role == 2) coinc = sa * sens_m * max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
        else if (role == 3) coinc = sa * sens_q * max(0.0f, 1.0f - 1.8f * sens_m) * max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
        else if (role == 4) coinc = sa * max(0.0f, sens_v - 0.04f) * max(0.0f, 1.0f - 2.4f * sens_q) * max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
        coinc = (coinc > 0.20f) ? (p.sens_salience * p.coinc_scale * (coinc - 0.20f)) : 0.0f;

        float u = si.a, rec = si.v, mod_g = si.m, fat_q = si.q;

        float delta_nov = max(0.0f, coinc - p.kappa_nov * inter_drive);
        float nu_nov_n = clamp((1.0f - p.g_nu) * si.nu_nov + p.a_nu * delta_nov, 0.0f, 1.0f);
        float h_bore_n = 0.0f;
        if (p.use_bore) {
            float is_unnovel = (coinc <= 0.0f) ? 1.0f : 0.0f;
            h_bore_n = clamp((1.0f - p.g_h) * si.h_bore
                             + p.a_h * max(0.0f, u - p.th_h) * is_unnovel
                             - p.d_h * nu_nov_n, 0.0f, 1.0f);
        }

        float v_vip_n = 0.0f;
        if (p.use_vip_mismatch) {
            float delta_vip = max(0.0f, coinc - p.alpha_p * inter_drive) * max(0.0f, 1.0f - u);
            v_vip_n = clamp((1.0f - p.g_vip) * si.v_vip + p.a_vip * delta_vip, 0.0f, 1.0f);
        }

        float d_n = 0.0f;
        float d_drive = 0.0f;
        if (p.use_dend_plateau) {
            float d_cur = si.d_dend;
            d_n = clamp(p.lam_d * d_cur + p.eta_d * coinc - p.gam_d * u * d_cur, 0.0f, 1.0f);
            d_drive = p.g_d * d_cur * max(0.0f, 1.0f - 0.5f * fat_q);
        }

        float h_cur = p.use_bore ? si.h_bore : 0.0f;
        float bore_mod = max(0.25f, 1.0f - p.c_h * h_cur);
        float rival_yield = (p.use_vip_mismatch && coinc <= 0.0f) ? (1.0f / (1.0f + p.c_vip_yield * vip_nbr)) : 1.0f;
        float vip_inh_term = (p.use_vip_mismatch && coinc <= 0.0f) ? (p.c_vip_inh * vip_nbr) : 0.0f;

        float bg_in_a = bg_in, bg_m_a = bg_m;
        if (iv == IV_CUT_BG_TO_A || iv == IV_CUT_BG_A_TO_REC_A) {
            bg_in_a = 0.0f; bg_m_a = 0.0f; bg_x = 0.0f;
        }
        float bg_eff = p.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);

        float ready = max(0.0f, 1.0f - 1.8f * fat_q);
        ready = ready * ready * max(0.0f, 1.0f - 1.5f * rec);

        float rexc = si.r_exc;
        float endo_in = 0.0f;
        if (p.endo_bg_gain > 0.0f && bg_in_a > 0.05f && iv != IV_PROBE_NO_ENDO_RAMP) {
            float bg_gate = min(1.0f, bg_in_a / 0.45f);
            float local_pos = 0.55f + 0.45f * max(0.0f, bg_x);
            endo_in = bore_mod * rival_yield * ready * bg_gate * (p.endo_bg_gain * rexc * local_pos);
        }
        float rexc_n = rexc;
        if (u > 0.14f) rexc_n = p.endo_disch_decay * rexc;
        else if (lat_inh > 0.12f) rexc_n = 0.985f * rexc;
        else if (bg_in_a > 0.05f && p.endo_bg_gain > 0.0f) {
            rexc_n = min(1.0f, rexc + p.endo_charge_rate * bg_in_a * ready * (1.0f - rexc));
        }

        float bg_gate_p = (bg_in_a > 0.05f) ? min(1.0f, bg_in_a / 0.45f) : 0.0f;
        float plastic_in = bore_mod * ready * bg_gate_p * p.w_drive_gain * inter_drive;
        if (iv == IV_SHUFFLE_INTER_A && ctrl.shuf_target_a == a_idx) {
            plastic_in = bore_mod * ready * bg_gate_p * ctrl.shuf_drive_mag;
        }

        float fat_term = p.rec_fatigue_gain * fat_q * fat_q;
        float rec_intra_gain = (p.rec_gain + 0.70f * mod_g + bg_eff) * rival_yield;
        float drive = jit * (coinc + d_drive + endo_in + plastic_in
                             + rec_intra_gain * intra_a
                             - p.rec_inh * rec - p.lat_inh * lat_inh - fat_term - vip_inh_term);
        float th = 0.15f * jit;
        float fire = (drive > th) ? (tanh(3.2f * (drive - th)) / (1.0f + p.div_norm * intra_a)) : 0.0f;
        float un = clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
        float vn = clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
        float mn = clamp(p.rec_m_decay * mod_g + 0.07f * max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
        float f_in = max(0.0f, u - p.rec_fatigue_th);
        float q_recov = p.use_bimodal_q
            ? ((jit > 1.0f) ? p.q_recov_fast : p.q_recov_slow)
            : p.a_fatigue_recov;
        float qn = clamp((1.0f - q_recov) * fat_q + p.a_fatigue_rate * f_in, 0.0f, 1.0f);

        float act_exc = max(0.0f, u - p.e_act_thresh);
        float efn = clamp(p.e_fast_decay * si.e_fast + p.e_fast_rate * act_exc, 0.0f, 1.0f);
        float esn = clamp(p.e_slow_decay * si.e_slow + p.e_slow_rate * act_exc, 0.0f, 1.0f);

        float r_inter_next = p.use_r_inter
            ? clamp(0.92f * si.r_inter + 0.25f * inter_drive, 0.0f, 1.0f)
            : 0.0f;
        float e_sens_next = p.use_e_sens
            ? clamp(p.e_fast_decay * si.e_sens + p.e_fast_rate * act_exc * min(1.0f, p.e_sens_gain * si.nu_nov), 0.0f, 1.0f)
            : 0.0f;

        out.a = un; out.r = 0.0f; out.m = mn; out.q = qn; out.v = vn;
        out.e_fast = efn; out.e_slow = esn; out.p_coinc = 0.0f; out.r_exc = rexc_n;
        out.d_dend = d_n; out.v_vip = v_vip_n; out.nu_nov = nu_nov_n; out.h_bore = h_bore_n;
        out.bg_b_base = 0.0f; out.r_inter = r_inter_next; out.e_sens = e_sens_next;

        if (iv != IV_FREEZE_PLASTICITY && iv != IV_PROBE_NO_ENDO_RAMP) {
            float bore_eta = max(0.25f, 1.0f - p.c_eta_h_fast * h_cur);
            float eta_fast_eff = p.use_nov_gate_fast
                ? (p.m5_eta_fast * (p.eta_fast_base + p.eta_fast_nov * nu_nov_n) * bore_eta)
                : (p.m5_eta_fast * bore_eta);
            float eta_slow_eff = 0.0f;
            if (p.use_pure_slow) {
                eta_slow_eff = p.m5_eta_slow;
            } else if (p.use_r_inter) {
                float inter_gate = clamp((r_inter_next - p.r_inter_floor) / max(1e-4f, p.r_inter_th - p.r_inter_floor), 0.0f, 1.0f);
                eta_slow_eff = p.m5_eta_slow * inter_gate;
            } else {
                float inter_gate = p.use_nov_gate_fast
                    ? clamp((inter_drive - p.inter_slow_floor) / max(1e-4f, p.inter_slow_th - p.inter_slow_floor), 0.0f, 1.0f)
                    : 1.0f;
                eta_slow_eff = p.m5_eta_slow * (p.eta_slow_base * inter_gate + 0.4f * nu_nov_n);
            }
            float eta_ltd = p.eta_ltd_base + p.eta_ltd_nov * nu_nov_n;

            float post_exc = max(0.0f, un - p.post_plast_thresh);
            float w_sum = 0.0f;
            for (ulong e = e0; e < e1; ++e) {
                if (edge_kind[e] != 8) continue;
                uint j = src[e];
                NodeState sj = cur[node_off + j];
                float w = w_e[edge_off + e];
                float dw = -p.m5_w_decay * (w - p.w_init);
                if (post_exc > 0.0f && sj.a < 0.12f) {
                    float pre_fast = p.use_e_sens ? sj.e_sens : sj.e_fast;
                    float ef_eff = max(0.0f, pre_fast - p.m5_efast_thresh);
                    float es_eff = max(0.0f, sj.e_slow - p.e_slow_floor);
                    if (ef_eff > 0.0f || es_eff > 0.0f) {
                        dw += (eta_fast_eff * ef_eff + eta_slow_eff * es_eff) * post_exc * (1.0f - w);
                    } else if (eta_ltd > 0.0f && sj.e_slow < p.e_ltd_th) {
                        dw -= eta_ltd * post_exc * max(0.0f, w - p.w_init);
                    }
                }
                float wn = clamp(w + dw, 0.0f, 1.0f);
                w_e[edge_off + e] = wn;
                w_sum += wn;
            }
            if (w_sum > p.m5_w_budget) {
                float sc_f = p.m5_w_budget / w_sum;
                for (ulong e = e0; e < e1; ++e) {
                    if (edge_kind[e] == 8) w_e[edge_off + e] *= sc_f;
                }
            }
        }
    } else if (role == 6 || role == 7) {
        bool is_ea = (role == 6);
        char em_kind = is_ea ? 4 : 6;
        bool cut_em = is_ea && (iv == IV_CUT_A_TO_E);
        float nbr_x = 0.0f, nbr_y = 0.0f;
        int c_in = 0;
        float emit_x = 0.0f, emit_y = 0.0f;
        int c_em = 0;
        for (ulong e = e0; e < e1; ++e) {
            uint j = src[e];
            char ek = edge_kind[e];
            NodeState sj = cur[node_off + j];
            if (ek == 0) {
                nbr_x += sj.a; nbr_y += sj.r; ++c_in;
            } else if (ek == em_kind && !cut_em) {
                float act = max(0.0f, sj.a - p.emit_thresh);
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
            NodeState sj = cur[node_off + j];
            if (ek == 0) { intra_a += sj.a; ++c_in; }
            else if (ek == 2) { lat_inh += max(0.0f, sj.a); }
            else if (ek == 3) { bg_in += mhypot(sj.a, sj.r); bg_m += sj.m; ++c_b; }
            else if (ek == 5 && iv != IV_CUT_A_TO_B) { ex += sj.a; ey += sj.r; ++c_e; }
        }
        if (c_in > 0) intra_a /= (float)c_in;
        if (c_b > 0) { bg_in /= (float)c_b; bg_m /= (float)c_b; }
        if (c_e > 0) { ex /= (float)c_e; ey /= (float)c_e; }

        float bg_in_eff = bg_in, bg_m_eff = bg_m;
        if (iv == IV_CUT_BG_B_TO_REC_B) { bg_in_eff = 0.0f; bg_m_eff = 0.0f; }
        else if (iv == IV_STATIC_BG_B_GAIN) { bg_in_eff = p.local_tonic; bg_m_eff = 0.0f; }
        else if (iv == IV_PASSIVE_M_B_ONLY) { bg_in_eff = p.local_tonic; bg_m_eff = bg_m; }

        if (iv == IV_SHUFFLE_E_DIR && c_e > 0) {
            float mag = mhypot(ex, ey);
            ex = mag * ctrl.shuf_cos;
            ey = mag * ctrl.shuf_sin;
        }

        float base_b = p.use_bg_adapt ? si.bg_b_base : 0.0f;
        float base_bn = base_b;
        if (p.use_bg_adapt && p.bg_b_base_rate > 0.0f) {
            base_bn = clamp((1.0f - p.bg_b_base_rate) * base_b + p.bg_b_base_rate * bg_m_eff, 0.0f, 1.0f);
        }

        float emag = (c_e > 0) ? mhypot(ex, ey) : 0.0f;
        float p_new = (emag > p.b_pcoinc_em_th)
            ? min(1.0f, si.p_coinc + p.b_pcoinc_rate * (emag - p.b_pcoinc_em_th + 0.05f))
            : (p.b_pcoinc_decay * si.p_coinc);

        float ext_in = 0.0f;
        if (c_e > 0 && emag > 1e-4f) {
            float bg_m_rel = max(0.0f, bg_m_eff - base_b);
            float ctx_sig = bg_m_rel + p.b_ctx_amp_weight * max(0.0f, bg_in_eff - p.local_tonic);
            float psi = p.b_base_ang[b_idx] + angle_jitter[i] + p.b_ctx_rot_gain * ctx_sig;
            float proj = (ex * cos(psi) + ey * sin(psi)) / emag;
            float tune = (proj > 0.0f) ? pow(proj, p.b_receptive_sharp) : 0.0f;
            float raw = emag * p_new * p_new * tune * p.b_pcoinc_scale;
            if (raw > p.b_pcoinc_th) ext_in = p.b_in_gain * (raw - p.b_pcoinc_th);
        }

        float bg_eff = p.b_bg_to_rec * (0.4f * bg_in_eff + 1.4f * bg_m_eff);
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
            NodeState sj = cur[node_off + j];
            if (ek == 3) {
                if (!(role == 5 && iv == IV_CUT_REC_A_TO_BG_A)) {
                    rec_mod += sj.a + 0.7f * sj.m;
                }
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
        float om = omega[node_off + i] * (1.0f + 0.25f * rm_eff);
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

    nxt[node_off + i] = out;
}

kernel void f12_sample_step(
    device const NodeState* st       [[buffer(0)]],
    device const uchar* role_buf     [[buffer(1)]],
    device SampleOut* samples        [[buffer(2)]],
    constant uint& N                 [[buffer(3)]],
    constant uint& B                 [[buffer(4)]],
    constant uint& step_idx          [[buffer(5)]],
    uint3 tid3                       [[thread_position_in_threadgroup]],
    uint3 tgid3                      [[threadgroup_position_in_grid]],
    uint3 tg_size3                   [[threads_per_threadgroup]],
    uint3 num_tgs3                   [[threadgroups_per_grid]])
{
    uint tid = tid3.x;
    uint tgid = tgid3.x;
    uint arm = tgid3.y;
    uint tg_size = tg_size3.x;
    uint num_tgs = num_tgs3.x;
    if (arm >= B) return;

    uint gid = tgid * tg_size + tid;
    uint stride = tg_size * num_tgs;
    ulong node_off = (ulong)arm * (ulong)N;

    float la[4] = {0, 0, 0, 0};
    float lb[4] = {0, 0, 0, 0};
    uint lca[4] = {0, 0, 0, 0};
    uint lcb[4] = {0, 0, 0, 0};
    float lbgA = 0.0f, lbgB = 0.0f, lnov = 0.0f;
    uint lcbgA = 0, lcbgB = 0, lcnov = 0;
    uint lnan = 0;

    for (uint i = gid; i < N; i += stride) {
        NodeState s = st[node_off + i];
        if (!isfinite(s.a) || !isfinite(s.r) || !isfinite(s.m) || !isfinite(s.q) || !isfinite(s.v) ||
            !isfinite(s.d_dend) || !isfinite(s.v_vip) || !isfinite(s.nu_nov) || !isfinite(s.h_bore) ||
            !isfinite(s.bg_b_base) || !isfinite(s.r_inter) || !isfinite(s.e_sens)) {
            ++lnan;
        }
        uchar role = role_buf[i];
        if (role >= 1 && role <= 4) {
            uint k = role - 1;
            la[k] += s.a;
            lca[k]++;
            lnov += s.nu_nov;
            lcnov++;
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

    threadgroup float tg_a[4][256];
    threadgroup float tg_b[4][256];
    threadgroup uint  tg_ca[4][256];
    threadgroup uint  tg_cb[4][256];
    threadgroup float tg_bgA[256];
    threadgroup float tg_bgB[256];
    threadgroup uint  tg_cbgA[256];
    threadgroup uint  tg_cbgB[256];
    threadgroup uint  tg_nan[256];
    threadgroup float tg_nov[256];
    threadgroup uint  tg_cnov[256];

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
    tg_nov[tid] = lnov;
    tg_cnov[tid] = lcnov;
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
            tg_nov[tid] += tg_nov[tid + off];
            tg_cnov[tid] += tg_cnov[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        device SampleOut& dst = samples[step_idx * B + arm];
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
        if (tg_cnov[0] > 0) {
            atomic_fetch_add_explicit(&dst.nu_nov_sum_q, (uint)max(0.0f, tg_nov[0] * 10000.0f), memory_order_relaxed);
            atomic_fetch_add_explicit(&dst.nu_nov_cnt, tg_cnov[0], memory_order_relaxed);
        }
    }
}
)METAL";

} // namespace

struct So05MetalEngine::Impl {
    bool ready = false;
    std::string error;
    So05EngineStats stats;
    So05F12GpuParams params{};

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_inject = nil;
    id<MTLComputePipelineState> pso_step = nil;
    id<MTLComputePipelineState> pso_sample = nil;

    // Shared immutable graph buffers
    id<MTLBuffer> b_rp = nil;
    id<MTLBuffer> b_src = nil;
    id<MTLBuffer> b_ek = nil;
    id<MTLBuffer> b_role = nil;
    id<MTLBuffer> b_jit = nil;
    id<MTLBuffer> b_ang = nil;
    id<MTLBuffer> b_port_in = nil;
    id<MTLBuffer> b_b_ctx = nil;

    // Per-arm mutable buffers
    id<MTLBuffer> b_omega = nil;
    id<MTLBuffer> b_we = nil;
    id<MTLBuffer> b_s0 = nil;
    id<MTLBuffer> b_s1 = nil;
    id<MTLBuffer> b_ctrl = nil;
    id<MTLBuffer> cur_b = nil;
    id<MTLBuffer> nxt_b = nil;

    // Optional per-step inputs & sample buffer (resized on demand)
    id<MTLBuffer> b_inputs = nil;
    size_t inputs_cap = 0;
    id<MTLBuffer> b_samples = nil;
    size_t samples_cap = 0;

    uint32_t port_in_len = 0;
    uint32_t b_ctx_len = 0;

    void init(const So02Graph& g, const So04F12Config& cfg, uint32_t batch_size) {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                error = "No Metal device available";
                return;
            }
            stats.device_name = [[device name] UTF8String];
            stats.N = g.N;
            stats.E = g.src.size();
            stats.B = std::max(1u, batch_size);

            double t_comp0 = now_sec();
            NSString* src_str = [NSString stringWithUTF8String:kSo05F12MetalSource];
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

            NSError* err = nil;
            library = [device newLibraryWithSource:src_str options:opts error:&err];
            if (!library) {
                error = std::string("Metal compile failed: ") + (err ? [[err localizedDescription] UTF8String] : "unknown");
                return;
            }
            id<MTLFunction> fn_inj = [library newFunctionWithName:@"f12_inject_inputs"];
            id<MTLFunction> fn_step = [library newFunctionWithName:@"f12_csr_step"];
            id<MTLFunction> fn_samp = [library newFunctionWithName:@"f12_sample_step"];
            pso_inject = [device newComputePipelineStateWithFunction:fn_inj error:&err];
            if (!pso_inject) { error = "PSO inject failed"; return; }
            pso_step = [device newComputePipelineStateWithFunction:fn_step error:&err];
            if (!pso_step) { error = "PSO step failed"; return; }
            pso_sample = [device newComputePipelineStateWithFunction:fn_samp error:&err];
            if (!pso_sample) { error = "PSO sample failed"; return; }
            stats.compile_sec = now_sec() - t_comp0;

            queue = [device newCommandQueue];
            if (!queue) { error = "Failed to create MTLCommandQueue"; return; }

            double t_up0 = now_sec();
            uint32_t N = stats.N;
            uint64_t E = stats.E;
            uint32_t B = stats.B;

            b_rp   = [device newBufferWithBytes:g.row_ptr.data() length:(N + 1) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
            b_src  = [device newBufferWithBytes:g.src.data() length:E * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            b_ek   = [device newBufferWithBytes:g.edge_kind.data() length:E * sizeof(int8_t) options:MTLResourceStorageModeShared];
            b_role = [device newBufferWithBytes:g.role.data() length:N * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            b_jit  = [device newBufferWithBytes:g.coeff_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
            b_ang  = [device newBufferWithBytes:g.angle_jitter.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];

            port_in_len = static_cast<uint32_t>(g.port_in.size());
            b_ctx_len = static_cast<uint32_t>(g.b_ctx_port.size());
            if (port_in_len > 0) {
                b_port_in = [device newBufferWithBytes:g.port_in.data() length:port_in_len * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            } else {
                b_port_in = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            }
            if (b_ctx_len > 0) {
                b_b_ctx = [device newBufferWithBytes:g.b_ctx_port.data() length:b_ctx_len * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            } else {
                b_b_ctx = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            }

            size_t omega_bytes = static_cast<size_t>(B) * N * sizeof(float);
            size_t we_bytes    = static_cast<size_t>(B) * E * sizeof(float);
            size_t state_bytes = static_cast<size_t>(B) * N * sizeof(So05NodeState);
            size_t ctrl_bytes  = static_cast<size_t>(B) * sizeof(So05ArmControl);

            b_omega = [device newBufferWithLength:omega_bytes options:MTLResourceStorageModeShared];
            b_we    = [device newBufferWithLength:we_bytes options:MTLResourceStorageModeShared];
            b_s0    = [device newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            b_s1    = [device newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            b_ctrl  = [device newBufferWithLength:ctrl_bytes options:MTLResourceStorageModeShared];

            if (!b_rp || !b_src || !b_ek || !b_role || !b_jit || !b_ang ||
                !b_omega || !b_we || !b_s0 || !b_s1 || !b_ctrl) {
                error = "Metal buffer allocation failed";
                return;
            }

            std::memset([b_omega contents], 0, omega_bytes);
            std::memset([b_we contents], 0, we_bytes);
            std::memset([b_s0 contents], 0, state_bytes);
            std::memset([b_s1 contents], 0, state_bytes);
            cur_b = b_s0;
            nxt_b = b_s1;

            auto* ctrls = static_cast<So05ArmControl*>([b_ctrl contents]);
            for (uint32_t b = 0; b < B; ++b) {
                ctrls[b] = So05ArmControl{};
            }

            params = make_gpu_params(N, B, E, port_in_len, b_ctx_len, cfg);

            stats.gpu_bytes_allocated =
                (N + 1) * sizeof(uint64_t) +
                E * (sizeof(uint32_t) + sizeof(int8_t)) +
                N * (sizeof(uint8_t) + 2 * sizeof(float)) +
                (port_in_len + b_ctx_len) * sizeof(uint32_t) +
                omega_bytes + we_bytes + 2 * state_bytes + ctrl_bytes;

            stats.upload_sec = now_sec() - t_up0;
            ready = true;
        }
    }

    void ensure_inputs_buffer(size_t count) {
        if (count <= inputs_cap) return;
        size_t bytes = count * sizeof(So05ArmInput);
        b_inputs = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        inputs_cap = count;
    }

    void ensure_samples_buffer(size_t count) {
        if (count <= samples_cap) return;
        size_t bytes = count * sizeof(So05SampleOut);
        b_samples = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        samples_cap = count;
    }
};

So05MetalEngine::So05MetalEngine(const So02Graph& g, const So04F12Config& cfg, uint32_t batch_size)
    : impl_(new Impl()) {
    impl_->init(g, cfg, batch_size);
}

So05MetalEngine::So05MetalEngine(const So02Graph& g, const So04Config& cfg, uint32_t batch_size)
    : impl_(new Impl()) {
    impl_->init(g, convert_so04_config(cfg), batch_size);
}

So05MetalEngine::~So05MetalEngine() {
    delete impl_;
}

bool So05MetalEngine::is_ready() const { return impl_->ready; }
const std::string& So05MetalEngine::last_error() const { return impl_->error; }
const So05EngineStats& So05MetalEngine::stats() const { return impl_->stats; }
uint32_t So05MetalEngine::batch_size() const { return impl_->stats.B; }
uint32_t So05MetalEngine::num_nodes() const { return impl_->stats.N; }
uint64_t So05MetalEngine::num_edges() const { return impl_->stats.E; }

void So05MetalEngine::set_config(const So04F12Config& cfg) {
    impl_->params = make_gpu_params(impl_->stats.N, impl_->stats.B, impl_->stats.E,
                                    impl_->port_in_len, impl_->b_ctx_len, cfg);
}

void So05MetalEngine::set_config(const So04Config& cfg) {
    set_config(convert_so04_config(cfg));
}

void So05MetalEngine::upload_arm_state(uint32_t arm, const So04F12State& fst) {
    if (!impl_->ready || arm >= impl_->stats.B) return;
    const uint32_t N = impl_->stats.N;
    const uint64_t E = impl_->stats.E;
    const So02State& st = fst.p2.s;

    auto* dst = static_cast<So05NodeState*>([impl_->cur_b contents]) + static_cast<size_t>(arm) * N;
    for (uint32_t i = 0; i < N; ++i) {
        dst[i] = So05NodeState{
            st.a[i], st.r[i], st.m[i], st.q[i], st.v[i],
            st.e_fast[i], st.e_slow[i], st.p_coinc[i], st.r_exc[i],
            fst.d_dend[i], fst.v_vip[i], fst.nu_nov[i], fst.h_bore[i],
            fst.bg_b_base[i], fst.r_inter[i], fst.e_sens[i]
        };
    }

    float* om_dst = static_cast<float*>([impl_->b_omega contents]) + static_cast<size_t>(arm) * N;
    std::memcpy(om_dst, st.omega.data(), N * sizeof(float));

    float* we_dst = static_cast<float*>([impl_->b_we contents]) + static_cast<size_t>(arm) * E;
    std::memcpy(we_dst, st.w_e.data(), E * sizeof(float));
}

void So05MetalEngine::upload_arm_state(uint32_t arm, const So04State& fst) {
    if (!impl_->ready || arm >= impl_->stats.B) return;
    const uint32_t N = impl_->stats.N;
    const uint64_t E = impl_->stats.E;
    const So02State& st = fst.s3.p2.s;

    auto* dst = static_cast<So05NodeState*>([impl_->cur_b contents]) + static_cast<size_t>(arm) * N;
    for (uint32_t i = 0; i < N; ++i) {
        dst[i] = So05NodeState{
            st.a[i], st.r[i], st.m[i], st.q[i], st.v[i],
            st.e_fast[i], st.e_slow[i], st.p_coinc[i], st.r_exc[i],
            fst.d_dend[i], fst.v_vip[i], fst.s3.nu_nov[i], fst.s3.h_bore[i],
            fst.s3.bg_b_base[i], 0.0f, 0.0f
        };
    }

    float* om_dst = static_cast<float*>([impl_->b_omega contents]) + static_cast<size_t>(arm) * N;
    std::memcpy(om_dst, st.omega.data(), N * sizeof(float));

    float* we_dst = static_cast<float*>([impl_->b_we contents]) + static_cast<size_t>(arm) * E;
    std::memcpy(we_dst, st.w_e.data(), E * sizeof(float));
}

void So05MetalEngine::download_arm_state(uint32_t arm, So04F12State& fst) const {
    if (!impl_->ready || arm >= impl_->stats.B) return;
    const uint32_t N = impl_->stats.N;
    const uint64_t E = impl_->stats.E;
    So02State& st = fst.p2.s;

    const auto* src = static_cast<const So05NodeState*>([impl_->cur_b contents]) + static_cast<size_t>(arm) * N;
    for (uint32_t i = 0; i < N; ++i) {
        st.a[i] = src[i].a; st.r[i] = src[i].r; st.m[i] = src[i].m; st.q[i] = src[i].q; st.v[i] = src[i].v;
        st.e_fast[i] = src[i].e_fast; st.e_slow[i] = src[i].e_slow; st.p_coinc[i] = src[i].p_coinc; st.r_exc[i] = src[i].r_exc;
        fst.d_dend[i] = src[i].d_dend; fst.v_vip[i] = src[i].v_vip; fst.nu_nov[i] = src[i].nu_nov; fst.h_bore[i] = src[i].h_bore;
        fst.bg_b_base[i] = src[i].bg_b_base; fst.r_inter[i] = src[i].r_inter; fst.e_sens[i] = src[i].e_sens;
    }

    const float* we_src = static_cast<const float*>([impl_->b_we contents]) + static_cast<size_t>(arm) * E;
    std::memcpy(st.w_e.data(), we_src, E * sizeof(float));
}

void So05MetalEngine::download_arm_state(uint32_t arm, So04State& fst) const {
    if (!impl_->ready || arm >= impl_->stats.B) return;
    const uint32_t N = impl_->stats.N;
    const uint64_t E = impl_->stats.E;
    So02State& st = fst.s3.p2.s;

    const auto* src = static_cast<const So05NodeState*>([impl_->cur_b contents]) + static_cast<size_t>(arm) * N;
    for (uint32_t i = 0; i < N; ++i) {
        st.a[i] = src[i].a; st.r[i] = src[i].r; st.m[i] = src[i].m; st.q[i] = src[i].q; st.v[i] = src[i].v;
        st.e_fast[i] = src[i].e_fast; st.e_slow[i] = src[i].e_slow; st.p_coinc[i] = src[i].p_coinc; st.r_exc[i] = src[i].r_exc;
        fst.d_dend[i] = src[i].d_dend; fst.v_vip[i] = src[i].v_vip; fst.s3.nu_nov[i] = src[i].nu_nov; fst.s3.h_bore[i] = src[i].h_bore;
        fst.s3.bg_b_base[i] = src[i].bg_b_base;
    }

    const float* we_src = static_cast<const float*>([impl_->b_we contents]) + static_cast<size_t>(arm) * E;
    std::memcpy(st.w_e.data(), we_src, E * sizeof(float));
}

void So05MetalEngine::set_arm_control(uint32_t arm, So02Intervention iv, uint64_t step_rng_seed,
                                      int shuf_target_a, float shuf_drive_mag) {
    if (!impl_->ready || arm >= impl_->stats.B) return;
    auto* ctrls = static_cast<So05ArmControl*>([impl_->b_ctrl contents]);
    So05ArmControl c{};
    c.iv = static_cast<uint32_t>(iv);
    c.shuf_target_a = shuf_target_a;
    c.shuf_drive_mag = shuf_drive_mag;
    if (iv == So02Intervention::SHUFFLE_E_DIRECTION) {
        Rng r(step_rng_seed ^ 0xABCDEF123456ULL);
        float ph = r.uniform_f(0.0f, 6.2831853f);
        c.shuf_cos = std::cos(ph);
        c.shuf_sin = std::sin(ph);
    }
    ctrls[arm] = c;
}

void So05MetalEngine::reset_arm_controls() {
    if (!impl_->ready) return;
    auto* ctrls = static_cast<So05ArmControl*>([impl_->b_ctrl contents]);
    for (uint32_t b = 0; b < impl_->stats.B; ++b) {
        ctrls[b] = So05ArmControl{};
    }
}

bool So05MetalEngine::step_one(const So05ArmInput* inputs) {
    return run_steps(1, 1, false, inputs);
}

bool So05MetalEngine::run_steps(uint32_t num_steps, uint32_t cmd_batch_size,
                                bool record_samples, const So05ArmInput* inputs_per_step) {
    if (!impl_->ready) return false;
    if (num_steps == 0) return true;

    @autoreleasepool {
        const uint32_t N = impl_->stats.N;
        const uint32_t B = impl_->stats.B;
        const uint32_t batch = std::max(1u, cmd_batch_size);

        if (inputs_per_step) {
            size_t total_in = static_cast<size_t>(num_steps) * B;
            impl_->ensure_inputs_buffer(total_in);
            std::memcpy([impl_->b_inputs contents], inputs_per_step, total_in * sizeof(So05ArmInput));
        }
        if (record_samples) {
            size_t total_samp = static_cast<size_t>(num_steps) * B;
            impl_->ensure_samples_buffer(total_samp);
            std::memset([impl_->b_samples contents], 0, total_samp * sizeof(So05SampleOut));
        }

        MTLSize step_grid = MTLSizeMake(N, B, 1);
        MTLSize step_tg = MTLSizeMake(256, 1, 1);
        uint32_t inj_len = std::max(impl_->port_in_len, impl_->b_ctx_len);
        MTLSize inj_grid = MTLSizeMake(std::max(1u, inj_len), B, 1);
        MTLSize inj_tg = MTLSizeMake(std::min(256u, std::max(1u, inj_len)), 1, 1);
        MTLSize samp_tgs = MTLSizeMake(16, B, 1);
        MTLSize samp_tg = MTLSizeMake(256, 1, 1);

        for (uint32_t base_s = 0; base_s < num_steps; base_s += batch) {
            uint32_t count = std::min(batch, num_steps - base_s);
            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            for (uint32_t k = 0; k < count; ++k) {
                uint32_t step_idx = base_s + k;
                if (inputs_per_step && inj_len > 0) {
                    NSUInteger in_off = static_cast<NSUInteger>(step_idx) * B * sizeof(So05ArmInput);
                    [enc setComputePipelineState:impl_->pso_inject];
                    [enc setBuffer:impl_->b_port_in offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_b_ctx offset:0 atIndex:1];
                    [enc setBuffer:impl_->cur_b offset:0 atIndex:2];
                    [enc setBuffer:impl_->b_inputs offset:in_off atIndex:3];
                    [enc setBytes:&impl_->params length:sizeof(impl_->params) atIndex:4];
                    [enc dispatchThreads:inj_grid threadsPerThreadgroup:inj_tg];
                }

                [enc setComputePipelineState:impl_->pso_step];
                [enc setBuffer:impl_->b_rp offset:0 atIndex:0];
                [enc setBuffer:impl_->b_src offset:0 atIndex:1];
                [enc setBuffer:impl_->b_ek offset:0 atIndex:2];
                [enc setBuffer:impl_->b_role offset:0 atIndex:3];
                [enc setBuffer:impl_->b_jit offset:0 atIndex:4];
                [enc setBuffer:impl_->b_ang offset:0 atIndex:5];
                [enc setBuffer:impl_->b_omega offset:0 atIndex:6];
                [enc setBuffer:impl_->b_we offset:0 atIndex:7];
                [enc setBuffer:impl_->cur_b offset:0 atIndex:8];
                [enc setBuffer:impl_->nxt_b offset:0 atIndex:9];
                [enc setBuffer:impl_->b_ctrl offset:0 atIndex:10];
                [enc setBytes:&impl_->params length:sizeof(impl_->params) atIndex:11];
                [enc dispatchThreads:step_grid threadsPerThreadgroup:step_tg];
                std::swap(impl_->cur_b, impl_->nxt_b);

                if (record_samples) {
                    [enc setComputePipelineState:impl_->pso_sample];
                    [enc setBuffer:impl_->cur_b offset:0 atIndex:0];
                    [enc setBuffer:impl_->b_role offset:0 atIndex:1];
                    [enc setBuffer:impl_->b_samples offset:0 atIndex:2];
                    [enc setBytes:&N length:sizeof(N) atIndex:3];
                    [enc setBytes:&B length:sizeof(B) atIndex:4];
                    [enc setBytes:&step_idx length:sizeof(step_idx) atIndex:5];
                    [enc dispatchThreadgroups:samp_tgs threadsPerThreadgroup:samp_tg];
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                impl_->error = "Metal command buffer execution failed";
                return false;
            }
        }
        return true;
    }
}

void So05MetalEngine::read_samples(std::vector<So05SampleOut>& out_samples, uint32_t num_steps) const {
    if (!impl_->ready || !impl_->b_samples || num_steps == 0) {
        out_samples.clear();
        return;
    }
    size_t count = std::min(static_cast<size_t>(num_steps) * impl_->stats.B, impl_->samples_cap);
    out_samples.resize(count);
    std::memcpy(out_samples.data(), [impl_->b_samples contents], count * sizeof(So05SampleOut));
}

const So05NodeState* So05MetalEngine::arm_state_ptr(uint32_t arm) const {
    if (!impl_->ready || arm >= impl_->stats.B) return nullptr;
    return static_cast<const So05NodeState*>([impl_->cur_b contents]) + static_cast<size_t>(arm) * impl_->stats.N;
}

const float* So05MetalEngine::arm_weights_ptr(uint32_t arm) const {
    if (!impl_->ready || arm >= impl_->stats.B) return nullptr;
    return static_cast<const float*>([impl_->b_we contents]) + static_cast<size_t>(arm) * impl_->stats.E;
}

} // namespace exp0012
