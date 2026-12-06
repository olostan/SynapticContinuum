#pragma once

#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-03 — Family C: Unpartitioned Fluid Computational Media
//
// Zero pre-assigned A0..A3 or B0..B3 module IDs and zero hardcoded kCos4 /
// b_base_ang angles.
//
// Architecture (N = 16,384 homogeneous nodes across 7 regions):
//   - S_A    (2048): Sensory input field (4 overlapping spatiotemporal patterns)
//   - Pool_A (4096): Unpartitioned recurrent pool (K_rec=16 plastic + STP,
//                    K_inh=12 lateral inhibition, BG_A coupling, fatigue)
//   - BG_A   (2048): Frustrated Stuart-Landau endogenous oscillator network
//   - E_A    (1024): Sender-expressed 4D carrier field (fixed random unit c_j)
//   - Pool_B (4096): Recipient-interpreted pool (random unit r_i in R^4 +
//                    strictly local Oja plasticity + p_coinc non-relay gate)
//   - BG_B   (2048): Frustrated Stuart-Landau oscillator network for Pool_B
//   - E_B    (1024): Reciprocal 4D carrier field (Pool_B -> E_B -> Pool_A)
// ============================================================================

enum class FamilyCIntervention {
    NONE = 0,
    CUT_BG_A,
    CUT_A_TO_B,
    CUT_EB_TO_A,
    CUT_INTER_A,
    FREEZE_PLASTICITY
};

struct FamilyCConfig {
    // Population sizes (sum = 16,384)
    uint32_t n_sa = 2048;
    uint32_t n_pa = 4096;
    uint32_t n_bga = 2048;
    uint32_t n_ea = 1024;
    uint32_t n_pb = 4096;
    uint32_t n_bgb = 2048;
    uint32_t n_eb = 1024;

    // Degrees
    uint32_t k_sa_to_a = 12;
    uint32_t k_rec_a = 32;
    uint32_t k_inh_a = 12;
    uint32_t k_bga_to_a = 6;
    uint32_t k_eb_to_a = 8;

    uint32_t k_pa_to_ea = 32;
    uint32_t k_ea_nbr = 6;
    uint32_t k_ea_to_b = 16;

    uint32_t k_rec_b = 12;
    uint32_t k_inh_b = 12;
    uint32_t k_bgb_to_b = 6;

    uint32_t k_pb_to_eb = 32;
    uint32_t k_eb_nbr = 6;

    uint32_t k_bg_nbr = 6;
    uint32_t k_rec_to_bg = 6;

    // Sensory pattern projection (overlapping ~15-25% in Pool_A)
    float pat_sa_frac = 0.28f;
    float sens_gain = 1.65f;
    float sens_gate_th = 0.05f;
    float sens_gate_slope = 8.0f;

    // Pool_A recurrent & STP dynamics
    float w_init = 0.008f;
    float w_max = 0.45f;
    float w_budget_a = 0.95f;
    float eta_fast = 0.13f;
    float eta_slow = 0.085f;
    float w_decay = 0.00010f;
    float post_plast_th = 0.05f;

    float tau_rec_stp = 180.0f;
    float u_stp = 0.50f;
    float x_stp_min = 0.08f;
    float th_pre_stp = 0.08f;

    float rec_drive_gain = 2.25f;
    float lat_inh_a = 1.65f;
    float rec_inh_a = 0.70f;
    float fat_gain_a = 1.45f;
    float fat_rate_a = 0.085f;
    float fat_recov_a = 0.025f;
    float fat_th_a = 0.14f;
    float div_norm_a = 0.90f;
    float fire_th_a = 0.14f;

    // Endogenous BG_A -> Pool_A
    float endo_bg_gain = 0.50f;
    float endo_charge_rate = 0.0095f;
    float endo_disch_decay = 0.80f;
    float bg_to_rec_a = 0.20f;

    // Eligibility traces
    float e_act_th = 0.06f;
    float e_fast_decay = 0.968f;
    float e_fast_rate = 0.32f;
    float e_slow_decay = 0.992f;
    float e_slow_rate = 0.09f;
    float e_slow_floor = 0.12f;

    // E_A / E_B 4D carrier fields
    float emit_thresh = 0.04f;
    float emit_decay = 0.80f;
    float emit_gain = 1.65f;
    float emit_nbr = 0.10f;

    // Pool_B recipient-interpreted + Oja plasticity
    float b_pcoinc_em_th = 0.060f;
    float b_pcoinc_rate = 0.090f;
    float b_pcoinc_decay = 0.85f;
    float b_receptive_sharp = 2.5f;
    float b_pcoinc_scale = 2.7f;
    float b_pcoinc_th = 0.035f;
    float b_in_gain = 1.95f;
    float eta_oja_b = 0.10f;

    float rec_drive_b = 0.65f;
    float lat_inh_b = 1.60f;
    float rec_inh_b = 0.55f;
    float fat_gain_b = 0.85f;
    float fat_rate_b = 0.045f;
    float fat_recov_b = 0.025f;
    float div_norm_b = 0.70f;
    float fire_th_b = 0.14f;
    float bg_to_rec_b = 0.14f;

    // Reciprocal E_B -> Pool_A modulation
    float eb_to_a_gain = 0.22f;

    // BG Stuart-Landau parameters
    float bg_rad_base = 0.10f;
    float bg_diff = 0.22f;
    float bg_frust = 0.45f;
    float bg_amp_inh = 0.24f;
    float bg_fatigue_gain = 0.55f;
    float bg_fatigue_rate = 0.020f;
    float bg_fatigue_recov = 0.008f;
    float bg_fatigue_th = 0.32f;
    float rec_to_bg = 0.28f;
    float bg_m_decay = 0.985f;
    float bg_m_rate = 0.12f;
};

struct FamilyCState {
    FamilyCConfig cfg;

    // Sensory patterns: 4 x n_sa binary/weighted masks
    std::array<std::vector<float>, 4> pat_masks;

    // S_A state
    std::vector<float> sa_a, sa_r, sa_a_n, sa_r_n;

    // Pool_A state
    std::vector<float> pa_a, pa_v, pa_q, pa_m, pa_rexc, pa_efast, pa_eslow;
    std::vector<float> pa_a_n, pa_v_n, pa_q_n, pa_m_n, pa_rexc_n, pa_efast_n, pa_eslow_n;
    std::vector<float> pa_jit;
    std::vector<float> pa_c;    // n_pa * 4: fixed random unit emission vector c_j in R^4
    std::vector<float> pa_rba;  // n_pa * 4: random unit receptive vector for E_B -> Pool_A

    // Pool_A fixed-degree connectivity
    std::vector<uint32_t> pa_sa_src;   // n_pa * k_sa_to_a
    std::vector<uint32_t> pa_rec_src;  // n_pa * k_rec_a
    std::vector<float>    pa_rec_w;    // n_pa * k_rec_a
    std::vector<float>    pa_rec_xstp; // n_pa * k_rec_a
    std::vector<uint32_t> pa_inh_src;  // n_pa * k_inh_a
    std::vector<uint32_t> pa_bg_src;   // n_pa * k_bga_to_a
    std::vector<uint32_t> pa_eb_src;   // n_pa * k_eb_to_a

    // E_A state (4D vector per node)
    std::vector<float> ea_vec, ea_vec_n; // n_ea * 4
    std::vector<uint32_t> ea_pa_src;     // n_ea * k_pa_to_ea
    std::vector<uint32_t> ea_nbr_src;    // n_ea * k_ea_nbr

    // Pool_B state
    std::vector<float> pb_a, pb_v, pb_q, pb_m, pb_pcoinc;
    std::vector<float> pb_a_n, pb_v_n, pb_q_n, pb_m_n, pb_pcoinc_n;
    std::vector<float> pb_jit;
    std::vector<float> pb_r; // n_pb * 4: adaptive Oja receptive vector r_i in R^4
    std::vector<float> pb_d; // n_pb * 4: fixed random unit emission vector d_j in R^4

    std::vector<uint32_t> pb_ea_src;  // n_pb * k_ea_to_b
    std::vector<uint32_t> pb_rec_src; // n_pb * k_rec_b
    std::vector<uint32_t> pb_inh_src; // n_pb * k_inh_b
    std::vector<uint32_t> pb_bg_src;  // n_pb * k_bgb_to_b

    // E_B state (4D vector per node)
    std::vector<float> eb_vec, eb_vec_n; // n_eb * 4
    std::vector<uint32_t> eb_pb_src;     // n_eb * k_pb_to_eb
    std::vector<uint32_t> eb_nbr_src;    // n_eb * k_eb_nbr

    // BG_A and BG_B state
    std::vector<float> bga_x, bga_y, bga_v, bga_m, bga_om;
    std::vector<float> bga_x_n, bga_y_n, bga_v_n, bga_m_n;
    std::vector<uint32_t> bga_nbr_src, bga_rec_src;

    std::vector<float> bgb_x, bgb_y, bgb_v, bgb_m, bgb_om;
    std::vector<float> bgb_x_n, bgb_y_n, bgb_v_n, bgb_m_n;
    std::vector<uint32_t> bgb_nbr_src, bgb_rec_src;

    uint64_t step_count = 0;

    static void sample_unit4(Rng& rng, float* out4) {
        float n2 = 0.0f;
        for (int d = 0; d < 4; ++d) {
            out4[d] = rng.normal_f();
            n2 += out4[d] * out4[d];
        }
        float inv = 1.0f / std::max(1e-6f, std::sqrt(n2));
        for (int d = 0; d < 4; ++d) out4[d] *= inv;
    }

    void init(const FamilyCConfig& c, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0;

        // 1. Overlapping sensory patterns P0..P3 on S_A (zero Pool_A IDs!)
        for (int p = 0; p < 4; ++p) {
            pat_masks[p].assign(cfg.n_sa, 0.0f);
            for (uint32_t i = 0; i < cfg.n_sa; ++i) {
                if (rng.uniform01_f() < cfg.pat_sa_frac) {
                    pat_masks[p][i] = 1.0f;
                }
            }
        }

        sa_a.assign(cfg.n_sa, 0.0f); sa_r.assign(cfg.n_sa, 0.0f);
        sa_a_n.assign(cfg.n_sa, 0.0f); sa_r_n.assign(cfg.n_sa, 0.0f);

        // 2. Pool_A
        pa_a.assign(cfg.n_pa, 0.0f); pa_v.assign(cfg.n_pa, 0.0f);
        pa_q.assign(cfg.n_pa, 0.0f); pa_m.assign(cfg.n_pa, 0.0f);
        pa_rexc.assign(cfg.n_pa, 0.15f);
        pa_efast.assign(cfg.n_pa, 0.0f); pa_eslow.assign(cfg.n_pa, 0.0f);
        pa_a_n = pa_a; pa_v_n = pa_v; pa_q_n = pa_q; pa_m_n = pa_m;
        pa_rexc_n = pa_rexc; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow;

        pa_jit.resize(cfg.n_pa);
        pa_c.resize(cfg.n_pa * 4);
        pa_rba.resize(cfg.n_pa * 4);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            sample_unit4(rng, &pa_c[i * 4]);
            sample_unit4(rng, &pa_rba[i * 4]);
        }

        pa_sa_src.resize(cfg.n_pa * cfg.k_sa_to_a);
        pa_rec_src.resize(cfg.n_pa * cfg.k_rec_a);
        pa_rec_w.resize(cfg.n_pa * cfg.k_rec_a);
        pa_rec_xstp.assign(cfg.n_pa * cfg.k_rec_a, 1.0f);
        pa_inh_src.resize(cfg.n_pa * cfg.k_inh_a);
        pa_bg_src.resize(cfg.n_pa * cfg.k_bga_to_a);
        pa_eb_src.resize(cfg.n_pa * cfg.k_eb_to_a);

        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            for (uint32_t k = 0; k < cfg.k_sa_to_a; ++k)
                pa_sa_src[i * cfg.k_sa_to_a + k] = rng.randint(cfg.n_sa);
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                uint32_t j = rng.randint(cfg.n_pa);
                if (j == i) j = (j + 1) % cfg.n_pa;
                pa_rec_src[i * cfg.k_rec_a + k] = j;
                pa_rec_w[i * cfg.k_rec_a + k] = cfg.w_init * rng.uniform_f(0.7f, 1.3f);
            }
            for (uint32_t k = 0; k < cfg.k_inh_a; ++k) {
                uint32_t j = rng.randint(cfg.n_pa);
                if (j == i) j = (j + 1) % cfg.n_pa;
                pa_inh_src[i * cfg.k_inh_a + k] = j;
            }
            for (uint32_t k = 0; k < cfg.k_bga_to_a; ++k)
                pa_bg_src[i * cfg.k_bga_to_a + k] = rng.randint(cfg.n_bga);
            for (uint32_t k = 0; k < cfg.k_eb_to_a; ++k)
                pa_eb_src[i * cfg.k_eb_to_a + k] = rng.randint(cfg.n_eb);
        }

        // 3. E_A
        ea_vec.assign(cfg.n_ea * 4, 0.0f);
        ea_vec_n.assign(cfg.n_ea * 4, 0.0f);
        ea_pa_src.resize(cfg.n_ea * cfg.k_pa_to_ea);
        ea_nbr_src.resize(cfg.n_ea * cfg.k_ea_nbr);
        for (uint32_t i = 0; i < cfg.n_ea; ++i) {
            for (uint32_t k = 0; k < cfg.k_pa_to_ea; ++k)
                ea_pa_src[i * cfg.k_pa_to_ea + k] = rng.randint(cfg.n_pa);
            for (uint32_t k = 0; k < cfg.k_ea_nbr; ++k)
                ea_nbr_src[i * cfg.k_ea_nbr + k] = rng.randint(cfg.n_ea);
        }

        // 4. Pool_B
        pb_a.assign(cfg.n_pb, 0.0f); pb_v.assign(cfg.n_pb, 0.0f);
        pb_q.assign(cfg.n_pb, 0.0f); pb_m.assign(cfg.n_pb, 0.0f);
        pb_pcoinc.assign(cfg.n_pb, 0.0f);
        pb_a_n = pb_a; pb_v_n = pb_v; pb_q_n = pb_q; pb_m_n = pb_m; pb_pcoinc_n = pb_pcoinc;

        pb_jit.resize(cfg.n_pb);
        pb_r.resize(cfg.n_pb * 4);
        pb_d.resize(cfg.n_pb * 4);
        for (uint32_t i = 0; i < cfg.n_pb; ++i) {
            pb_jit[i] = rng.uniform_f(0.92f, 1.08f);
            sample_unit4(rng, &pb_r[i * 4]);
            sample_unit4(rng, &pb_d[i * 4]);
        }

        pb_ea_src.resize(cfg.n_pb * cfg.k_ea_to_b);
        pb_rec_src.resize(cfg.n_pb * cfg.k_rec_b);
        pb_inh_src.resize(cfg.n_pb * cfg.k_inh_b);
        pb_bg_src.resize(cfg.n_pb * cfg.k_bgb_to_b);
        for (uint32_t i = 0; i < cfg.n_pb; ++i) {
            for (uint32_t k = 0; k < cfg.k_ea_to_b; ++k)
                pb_ea_src[i * cfg.k_ea_to_b + k] = rng.randint(cfg.n_ea);
            for (uint32_t k = 0; k < cfg.k_rec_b; ++k) {
                uint32_t j = rng.randint(cfg.n_pb);
                if (j == i) j = (j + 1) % cfg.n_pb;
                pb_rec_src[i * cfg.k_rec_b + k] = j;
            }
            for (uint32_t k = 0; k < cfg.k_inh_b; ++k) {
                uint32_t j = rng.randint(cfg.n_pb);
                if (j == i) j = (j + 1) % cfg.n_pb;
                pb_inh_src[i * cfg.k_inh_b + k] = j;
            }
            for (uint32_t k = 0; k < cfg.k_bgb_to_b; ++k)
                pb_bg_src[i * cfg.k_bgb_to_b + k] = rng.randint(cfg.n_bgb);
        }

        // 5. E_B
        eb_vec.assign(cfg.n_eb * 4, 0.0f);
        eb_vec_n.assign(cfg.n_eb * 4, 0.0f);
        eb_pb_src.resize(cfg.n_eb * cfg.k_pb_to_eb);
        eb_nbr_src.resize(cfg.n_eb * cfg.k_eb_nbr);
        for (uint32_t i = 0; i < cfg.n_eb; ++i) {
            for (uint32_t k = 0; k < cfg.k_pb_to_eb; ++k)
                eb_pb_src[i * cfg.k_pb_to_eb + k] = rng.randint(cfg.n_pb);
            for (uint32_t k = 0; k < cfg.k_eb_nbr; ++k)
                eb_nbr_src[i * cfg.k_eb_nbr + k] = rng.randint(cfg.n_eb);
        }

        // 6. BG_A and BG_B
        auto init_bg = [&](uint32_t n_bg, uint32_t n_rec,
                           std::vector<float>& x, std::vector<float>& y,
                           std::vector<float>& v, std::vector<float>& m,
                           std::vector<float>& om,
                           std::vector<float>& xn, std::vector<float>& yn,
                           std::vector<float>& vn, std::vector<float>& mn,
                           std::vector<uint32_t>& nbr_src, std::vector<uint32_t>& rec_src) {
            x.resize(n_bg); y.resize(n_bg);
            v.assign(n_bg, 0.0f); m.assign(n_bg, 0.0f);
            om.resize(n_bg);
            for (uint32_t i = 0; i < n_bg; ++i) {
                float ph = rng.uniform_f(0.0f, 6.2831853f);
                float r0 = rng.uniform_f(0.15f, 0.35f);
                x[i] = r0 * std::cos(ph);
                y[i] = r0 * std::sin(ph);
                om[i] = rng.uniform_f(0.22f, 0.42f);
            }
            xn = x; yn = y; vn = v; mn = m;
            nbr_src.resize(n_bg * cfg.k_bg_nbr);
            rec_src.resize(n_bg * cfg.k_rec_to_bg);
            for (uint32_t i = 0; i < n_bg; ++i) {
                for (uint32_t k = 0; k < cfg.k_bg_nbr; ++k)
                    nbr_src[i * cfg.k_bg_nbr + k] = rng.randint(n_bg);
                for (uint32_t k = 0; k < cfg.k_rec_to_bg; ++k)
                    rec_src[i * cfg.k_rec_to_bg + k] = rng.randint(n_rec);
            }
        };

        init_bg(cfg.n_bga, cfg.n_pa, bga_x, bga_y, bga_v, bga_m, bga_om,
                bga_x_n, bga_y_n, bga_v_n, bga_m_n, bga_nbr_src, bga_rec_src);
        init_bg(cfg.n_bgb, cfg.n_pb, bgb_x, bgb_y, bgb_v, bgb_m, bgb_om,
                bgb_x_n, bgb_y_n, bgb_v_n, bgb_m_n, bgb_nbr_src, bgb_rec_src);
    }

    // Step S_A, Pool_A, E_A, Pool_B, E_B, BG_A, BG_B in parallel via PersistentPool
    // sens_pattern: -1 for silence, or 0..3 for pattern P0..P3
    void step(PersistentPool& pool, int sens_pattern, float sens_weight,
              FamilyCIntervention iv = FamilyCIntervention::NONE) {
        const auto& c = cfg;

        // 1. S_A update (2048 nodes)
        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = (sens_pattern >= 0 && sens_pattern < 4)
                              ? (sens_weight * pat_masks[sens_pattern][i])
                              : 0.0f;
            float an = std::clamp(0.45f * sa_a[i] + 0.55f * drive, 0.0f, 1.0f);
            float rn = std::clamp(0.65f * sa_r[i] + 0.35f * an, 0.0f, 1.0f);
            sa_a_n[i] = an;
            sa_r_n[i] = rn;
        }

        // 2. Pool_A update (4096 nodes)
        const bool cut_bga = (iv == FamilyCIntervention::CUT_BG_A);
        const bool cut_inter = (iv == FamilyCIntervention::CUT_INTER_A);
        const bool cut_eba = (iv == FamilyCIntervention::CUT_EB_TO_A);
        const bool freeze_plast = (iv == FamilyCIntervention::FREEZE_PLASTICITY);
        const float inv_tau_stp = 1.0f / std::max(1.0f, c.tau_rec_stp);

        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i];

                // Sensory input
                float sa_sum = 0.0f, sr_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                    uint32_t j = pa_sa_src[s_base + k];
                    sa_sum += sa_a[j];
                    sr_sum += sa_r[j];
                }
                float sa_mean = sa_sum / c.k_sa_to_a;
                float sr_mean = sr_sum / c.k_sa_to_a;
                float coinc = c.sens_gain * std::max(0.0f, sa_mean - 0.10f);

                // Local sensory preemption gate
                float s_pres = std::max(sa_mean, sr_mean);
                float sens_gate = (s_pres > c.sens_gate_th)
                                      ? std::max(0.0f, 1.0f - c.sens_gate_slope * (s_pres - c.sens_gate_th))
                                      : 1.0f;

                // Recurrent plastic + STP drive
                float rec_drive = 0.0f;
                float intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                if (!cut_inter) {
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float x = pa_rec_xstp[e];
                        float w = pa_rec_w[e];
                        rec_drive += w * x * pa_efast[j];
                        intra_a += w * x * pa_a[j];
                        // Update STP resource
                        float pre_exc = std::max(0.0f, pa_a[j] - c.th_pre_stp);
                        float xn = x + (1.0f - x) * inv_tau_stp - c.u_stp * x * pre_exc;
                        pa_rec_xstp[e] = std::clamp(xn, c.x_stp_min, 1.0f);
                    }
                }

                // Lateral inhibition
                float lat_inh = 0.0f;
                uint32_t inh_base = i * c.k_inh_a;
                for (uint32_t k = 0; k < c.k_inh_a; ++k) {
                    lat_inh += pa_a[pa_inh_src[inh_base + k]];
                }
                lat_inh /= c.k_inh_a;

                // BG_A input
                float bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
                if (!cut_bga) {
                    uint32_t bg_base = i * c.k_bga_to_a;
                    for (uint32_t k = 0; k < c.k_bga_to_a; ++k) {
                        uint32_t j = pa_bg_src[bg_base + k];
                        bg_in += std::hypot(bga_x[j], bga_y[j]);
                        bg_x += bga_x[j];
                        bg_m += bga_m[j];
                    }
                    bg_in /= c.k_bga_to_a;
                    bg_x /= c.k_bga_to_a;
                    bg_m /= c.k_bga_to_a;
                }

                // Reciprocal E_B modulation
                float eb_mod = 0.0f;
                if (!cut_eba) {
                    float eb4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t eb_base = i * c.k_eb_to_a;
                    for (uint32_t k = 0; k < c.k_eb_to_a; ++k) {
                        uint32_t j = pa_eb_src[eb_base + k] * 4;
                        for (int d = 0; d < 4; ++d) eb4[d] += eb_vec[j + d];
                    }
                    float inv_eb = 1.0f / c.k_eb_to_a;
                    float dot_eb = 0.0f;
                    const float* rba = &pa_rba[i * 4];
                    for (int d = 0; d < 4; ++d) dot_eb += (eb4[d] * inv_eb) * rba[d];
                    eb_mod = c.eb_to_a_gain * std::max(0.0f, dot_eb);
                }

                float u = pa_a[i], rec = pa_v[i], mod_g = pa_m[i], fat_q = pa_q[i];
                float ready = std::max(0.0f, 1.0f - 1.7f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.4f * rec);

                float rexc = pa_rexc[i];
                float endo_in = 0.0f;
                if (!cut_bga && bg_in > 0.05f) {
                    float bg_gate = std::min(1.0f, bg_in / 0.45f);
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    endo_in = sens_gate * ready * bg_gate * (c.endo_bg_gain * rexc * local_pos);
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_disch_decay * rexc;
                else if (lat_inh > 0.10f) rexc_n = 0.985f * rexc;
                else if (!cut_bga && bg_in > 0.05f) {
                    rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in * ready * (1.0f - rexc));
                }

                float bg_gate_p = (!cut_bga && bg_in > 0.05f) ? std::min(1.0f, bg_in / 0.45f) : 0.0f;
                float plastic_in = (sens_gate * ready * (0.25f + 0.75f * bg_gate_p)) * c.rec_drive_gain * rec_drive;
                float bg_eff = c.bg_to_rec_a * (0.4f * bg_in + 1.2f * bg_m);
                float fat_term = c.fat_gain_a * fat_q * fat_q;

                float drive = jit * (coinc + endo_in + plastic_in + eb_mod
                                     + (0.40f + 0.45f * mod_g + bg_eff) * intra_a
                                     - c.rec_inh_a * rec - c.lat_inh_a * lat_inh - fat_term);
                float th = c.fire_th_a * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + c.div_norm_a * intra_a)) : 0.0f;

                float un = std::clamp(0.74f * u + 0.26f * fire, 0.0f, 0.60f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(0.95f * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - c.fat_th_a);
                float qn = std::clamp((1.0f - c.fat_recov_a) * fat_q + c.fat_rate_a * f_in, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);

                pa_a_n[i] = un; pa_v_n[i] = vn; pa_m_n[i] = mn; pa_q_n[i] = qn;
                pa_rexc_n[i] = rexc_n; pa_efast_n[i] = efn; pa_eslow_n[i] = esn;

                // Local Hebbian/eligibility plasticity + local postsynaptic L1 budget
                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float w_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        float dw = -c.w_decay * (w - c.w_init);
                        if (post_exc > 0.0f) {
                            float ef = pa_efast[j];
                            float es_eff = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                            float asym = (pa_a[j] < 0.12f) ? 1.0f : 0.50f;
                            if (ef > 0.02f || es_eff > 0.0f) {
                                dw += asym * (c.eta_fast * ef + c.eta_slow * es_eff) * post_exc * (c.w_max - w);
                            }
                        }
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        pa_rec_w[e] = w;
                        w_sum += w;
                    }
                    if (w_sum > c.w_budget_a) {
                        float sc = c.w_budget_a / w_sum;
                        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                            pa_rec_w[r_base + k] *= sc;
                        }
                    }
                }
            }
        });

        // 3. E_A update (1024 nodes, 4D vector field)
        pool.parallel_for(c.n_ea, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float em[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t p_base = i * c.k_pa_to_ea;
                for (uint32_t k = 0; k < c.k_pa_to_ea; ++k) {
                    uint32_t j = ea_pa_src[p_base + k];
                    float act = std::max(0.0f, pa_a[j] - c.emit_thresh);
                    if (act > 0.0f) {
                        const float* cj = &pa_c[j * 4];
                        for (int d = 0; d < 4; ++d) em[d] += act * cj[d];
                    }
                }
                float inv_p = 1.0f / std::sqrt(static_cast<float>(c.k_pa_to_ea));

                float nb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t n_base = i * c.k_ea_nbr;
                for (uint32_t k = 0; k < c.k_ea_nbr; ++k) {
                    uint32_t j = ea_nbr_src[n_base + k] * 4;
                    for (int d = 0; d < 4; ++d) nb[d] += ea_vec[j + d];
                }
                float inv_n = 1.0f / c.k_ea_nbr;

                float v[4];
                float n2 = 0.0f;
                for (int d = 0; d < 4; ++d) {
                    v[d] = c.emit_decay * ea_vec[i * 4 + d]
                           + c.emit_nbr * (nb[d] * inv_n)
                           + c.emit_gain * (em[d] * inv_p);
                    n2 += v[d] * v[d];
                }
                if (n2 > 1.0f) {
                    float inv_mag = 1.0f / std::sqrt(n2);
                    for (int d = 0; d < 4; ++d) v[d] *= inv_mag;
                }
                for (int d = 0; d < 4; ++d) ea_vec_n[i * 4 + d] = v[d];
            }
        });

        // 4. Pool_B update (4096 nodes, Oja receptive plasticity + p_coinc non-relay gate)
        const bool cut_a_to_b = (iv == FamilyCIntervention::CUT_A_TO_B);
        pool.parallel_for(c.n_pb, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pb_jit[i];

                // E_A input in R^4
                float ea4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (!cut_a_to_b) {
                    uint32_t e_base = i * c.k_ea_to_b;
                    for (uint32_t k = 0; k < c.k_ea_to_b; ++k) {
                        uint32_t j = pb_ea_src[e_base + k] * 4;
                        for (int d = 0; d < 4; ++d) ea4[d] += ea_vec[j + d];
                    }
                    float inv_e = 1.0f / c.k_ea_to_b;
                    for (int d = 0; d < 4; ++d) ea4[d] *= inv_e;
                }
                float emag = std::sqrt(ea4[0]*ea4[0] + ea4[1]*ea4[1] + ea4[2]*ea4[2] + ea4[3]*ea4[3]);

                float p_new = (emag > c.b_pcoinc_em_th)
                    ? std::min(1.0f, pb_pcoinc[i] + c.b_pcoinc_rate * (emag - c.b_pcoinc_em_th + 0.03f))
                    : (c.b_pcoinc_decay * pb_pcoinc[i]);

                float ext_in = 0.0f;
                float* ri = &pb_r[i * 4];
                float dot_er = 0.0f;
                if (!cut_a_to_b && emag > 1e-4f) {
                    for (int d = 0; d < 4; ++d) dot_er += ea4[d] * ri[d];
                    float proj = dot_er / emag;
                    float tune = (proj > 0.0f) ? std::pow(proj, c.b_receptive_sharp) : 0.0f;
                    float raw = emag * p_new * p_new * tune * c.b_pcoinc_scale;
                    if (raw > c.b_pcoinc_th) ext_in = c.b_in_gain * (raw - c.b_pcoinc_th);
                }

                // Local Pool_B recurrent & lateral inhibition
                float intra_b = 0.0f;
                uint32_t r_base = i * c.k_rec_b;
                for (uint32_t k = 0; k < c.k_rec_b; ++k) {
                    intra_b += pb_a[pb_rec_src[r_base + k]];
                }
                intra_b /= c.k_rec_b;

                float lat_inh = 0.0f;
                uint32_t inh_base = i * c.k_inh_b;
                for (uint32_t k = 0; k < c.k_inh_b; ++k) {
                    lat_inh += pb_a[pb_inh_src[inh_base + k]];
                }
                lat_inh /= c.k_inh_b;

                // BG_B input
                float bg_in = 0.0f, bg_m = 0.0f;
                uint32_t bg_base = i * c.k_bgb_to_b;
                for (uint32_t k = 0; k < c.k_bgb_to_b; ++k) {
                    uint32_t j = pb_bg_src[bg_base + k];
                    bg_in += std::hypot(bgb_x[j], bgb_y[j]);
                    bg_m += bgb_m[j];
                }
                bg_in /= c.k_bgb_to_b;
                bg_m /= c.k_bgb_to_b;

                float bg_eff = c.bg_to_rec_b * (0.4f * bg_in + 1.2f * bg_m);
                float u = pb_a[i], rec = pb_v[i], mod_g = pb_m[i], fat_q = pb_q[i];
                float fat_term = c.fat_gain_b * fat_q * fat_q;

                float drive = jit * (ext_in + (c.rec_drive_b + 0.55f * mod_g + bg_eff) * intra_b
                                     - c.rec_inh_b * rec - c.lat_inh_b * lat_inh - fat_term);
                float th = c.fire_th_b * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + c.div_norm_b * intra_b)) : 0.0f;

                float un = std::clamp(0.74f * u + 0.26f * fire, 0.0f, 0.60f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(0.95f * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - c.fat_th_a);
                float qn = std::clamp((1.0f - c.fat_recov_b) * fat_q + c.fat_rate_b * f_in, 0.0f, 1.0f);

                pb_a_n[i] = un; pb_v_n[i] = vn; pb_m_n[i] = mn; pb_q_n[i] = qn;
                pb_pcoinc_n[i] = p_new;

                // Strictly local Oja receptive plasticity on r_i in R^4
                if (!freeze_plast && !cut_a_to_b && emag > 1e-4f) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    if (post_exc > 0.0f) {
                        float n2 = 0.0f;
                        for (int d = 0; d < 4; ++d) {
                            ri[d] += c.eta_oja_b * post_exc * (ea4[d] - dot_er * ri[d]);
                            n2 += ri[d] * ri[d];
                        }
                        float inv_n = 1.0f / std::max(1e-6f, std::sqrt(n2));
                        for (int d = 0; d < 4; ++d) ri[d] *= inv_n;
                    }
                }
            }
        });

        // 5. E_B update (1024 nodes, 4D vector field)
        pool.parallel_for(c.n_eb, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float em[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t p_base = i * c.k_pb_to_eb;
                for (uint32_t k = 0; k < c.k_pb_to_eb; ++k) {
                    uint32_t j = eb_pb_src[p_base + k];
                    float act = std::max(0.0f, pb_a[j] - c.emit_thresh);
                    if (act > 0.0f) {
                        const float* dj = &pb_d[j * 4];
                        for (int d = 0; d < 4; ++d) em[d] += act * dj[d];
                    }
                }
                float inv_p = 1.0f / std::sqrt(static_cast<float>(c.k_pb_to_eb));

                float nb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t n_base = i * c.k_eb_nbr;
                for (uint32_t k = 0; k < c.k_eb_nbr; ++k) {
                    uint32_t j = eb_nbr_src[n_base + k] * 4;
                    for (int d = 0; d < 4; ++d) nb[d] += eb_vec[j + d];
                }
                float inv_n = 1.0f / c.k_eb_nbr;

                float v[4];
                float n2 = 0.0f;
                for (int d = 0; d < 4; ++d) {
                    v[d] = c.emit_decay * eb_vec[i * 4 + d]
                           + c.emit_nbr * (nb[d] * inv_n)
                           + c.emit_gain * (em[d] * inv_p);
                    n2 += v[d] * v[d];
                }
                if (n2 > 1.0f) {
                    float inv_mag = 1.0f / std::sqrt(n2);
                    for (int d = 0; d < 4; ++d) v[d] *= inv_mag;
                }
                for (int d = 0; d < 4; ++d) eb_vec_n[i * 4 + d] = v[d];
            }
        });

        // 6. BG_A and BG_B updates
        const float cos_f = std::cos(c.bg_frust);
        const float sin_f = std::sin(c.bg_frust);
        auto step_bg = [&](uint32_t n_bg, const std::vector<float>& rec_a, const std::vector<float>& rec_m,
                           std::vector<float>& x, std::vector<float>& y,
                           std::vector<float>& v, std::vector<float>& m,
                           const std::vector<float>& om,
                           std::vector<float>& xn, std::vector<float>& yn,
                           std::vector<float>& vn, std::vector<float>& mn,
                           const std::vector<uint32_t>& nbr_src, const std::vector<uint32_t>& rec_src) {
            pool.parallel_for(n_bg, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    float xi = x[i], yi = y[i], fat_v = v[i];
                    float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f;
                    uint32_t n_base = i * c.k_bg_nbr;
                    for (uint32_t k = 0; k < c.k_bg_nbr; ++k) {
                        uint32_t j = nbr_src[n_base + k];
                        float xj = x[j], yj = y[j];
                        sx += (xj - xi); sy += (yj - yi);
                        nbr_amp += std::hypot(xj, yj);
                    }
                    sx /= c.k_bg_nbr; sy /= c.k_bg_nbr; nbr_amp /= c.k_bg_nbr;

                    float rec_mod = 0.0f;
                    uint32_t r_base = i * c.k_rec_to_bg;
                    for (uint32_t k = 0; k < c.k_rec_to_bg; ++k) {
                        uint32_t j = rec_src[r_base + k];
                        rec_mod += rec_a[j] + 0.7f * rec_m[j];
                    }
                    rec_mod /= c.k_rec_to_bg;

                    float rm_eff = c.rec_to_bg * rec_mod;
                    float r2 = xi * xi + yi * yi;
                    float amp = std::sqrt(r2);
                    float homeo = -c.bg_fatigue_gain * fat_v - c.bg_amp_inh * nbr_amp;
                    float rad = (c.bg_rad_base + rm_eff + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                    float omi = om[i] * (1.0f + 0.25f * rm_eff);
                    float csx = cos_f * sx - sin_f * sy;
                    float csy = sin_f * sx + cos_f * sy;
                    float dx = rad * xi - omi * yi + c.bg_diff * csx;
                    float dy = omi * xi + rad * yi + c.bg_diff * csy;

                    xn[i] = std::clamp(xi + 0.10f * dx, -1.5f, 1.5f);
                    yn[i] = std::clamp(yi + 0.10f * dy, -1.5f, 1.5f);
                    mn[i] = std::clamp(c.bg_m_decay * m[i] + c.bg_m_rate * rm_eff, 0.0f, 1.0f);
                    float act_exc = std::max(0.0f, amp - c.bg_fatigue_th);
                    vn[i] = std::clamp((1.0f - c.bg_fatigue_recov) * fat_v + c.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                }
            });
        };

        step_bg(c.n_bga, pa_a, pa_m, bga_x, bga_y, bga_v, bga_m, bga_om,
                bga_x_n, bga_y_n, bga_v_n, bga_m_n, bga_nbr_src, bga_rec_src);
        step_bg(c.n_bgb, pb_a, pb_m, bgb_x, bgb_y, bgb_v, bgb_m, bgb_om,
                bgb_x_n, bgb_y_n, bgb_v_n, bgb_m_n, bgb_nbr_src, bgb_rec_src);

        // Swap buffers
        sa_a.swap(sa_a_n); sa_r.swap(sa_r_n);
        pa_a.swap(pa_a_n); pa_v.swap(pa_v_n); pa_q.swap(pa_q_n); pa_m.swap(pa_m_n);
        pa_rexc.swap(pa_rexc_n); pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n);
        ea_vec.swap(ea_vec_n);
        pb_a.swap(pb_a_n); pb_v.swap(pb_v_n); pb_q.swap(pb_q_n); pb_m.swap(pb_m_n);
        pb_pcoinc.swap(pb_pcoinc_n);
        eb_vec.swap(eb_vec_n);
        bga_x.swap(bga_x_n); bga_y.swap(bga_y_n); bga_v.swap(bga_v_n); bga_m.swap(bga_m_n);
        bgb_x.swap(bgb_x_n); bgb_y.swap(bgb_y_n); bgb_v.swap(bgb_v_n); bgb_m.swap(bgb_m_n);
        step_count++;
    }
};

} // namespace exp0012
