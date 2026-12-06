#pragma once

#include "so03_a4_slowrep.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-03 Phase 6C — Track C-Hybrid:
//   Structured Org A (A4_v2_hiTh) -> E_A (R^4, random unit c_j, ZERO kCos4)
//   -> Unpartitioned Self-Organizing Oja Pool_B (4096 homogeneous nodes,
//      random unit r_i in R^4, ZERO B0..B3 IDs, ZERO b_base_ang!)
// ============================================================================

struct OjaPoolBConfig {
    uint32_t n_ea = 1024;
    uint32_t n_pb = 4096;
    uint32_t n_bgb = 2048;

    uint32_t k_a_to_ea = 32;
    uint32_t k_ea_nbr = 6;
    uint32_t k_ea_to_b = 16;

    uint32_t k_rec_b = 16;
    uint32_t k_inh_b = 16;
    uint32_t k_bgb_to_b = 6;
    uint32_t k_bg_nbr = 6;
    uint32_t k_rec_to_bg = 6;

    // E_A 4D carrier
    float emit_thresh = 0.04f;
    float emit_decay = 0.80f;
    float emit_gain = 1.85f;
    float emit_nbr = 0.10f;

    // Pool_B recipient-interpreted + Oja plasticity
    float b_pcoinc_em_th = 0.070f;
    float b_pcoinc_rate = 0.095f;
    float b_pcoinc_decay = 0.84f;
    float b_receptive_sharp = 2.5f;
    float b_pcoinc_scale = 2.8f;
    float b_pcoinc_th = 0.038f;
    float b_in_gain = 2.15f;
    float eta_oja_b = 0.11f;
    float post_plast_th = 0.05f;

    float rec_drive_b = 0.65f;
    float lat_inh_b = 1.65f;
    float rec_inh_b = 0.55f;
    float fat_gain_b = 0.85f;
    float fat_rate_b = 0.045f;
    float fat_recov_b = 0.025f;
    float fat_th_b = 0.11f;
    float div_norm_b = 0.70f;
    float fire_th_b = 0.14f;
    float bg_to_rec_b = 0.14f;

    // Warm BG_B
    float bg_rad_base = -0.04f;
    float bg_diff = 0.22f;
    float bg_frust = 1.45f;
    float bg_amp_inh = 0.11f;
    float bg_amp_inh_quad = 0.24f;
    float bg_sparse_boost = 0.04f;
    float bg_sparse_target = 0.35f;
    float bg_fatigue_gain = 0.23f;
    float bg_fatigue_rate = 0.0065f;
    float bg_fatigue_recov = 0.005f;
    float bg_fatigue_th = 0.35f;
    float rec_to_bg = 0.28f;
    float rec_to_bg_rad_scale = 0.65f;
    float bg_m_decay = 0.990f;
    float bg_m_rate = 0.12f;
};

struct HybridOjaBState {
    FamilyA4State a4;
    OjaPoolBConfig bcfg;

    // Fixed random unit emission vector c_j in R^4 for every A0..A3 node in g
    std::vector<float> a_c; // g.N * 4
    std::vector<uint32_t> a_nodes; // indices of g where role in 1..4

    // E_A 4D carrier
    std::vector<float> ea_vec, ea_vec_n;
    std::vector<uint32_t> ea_a_src, ea_nbr_src;

    // Unpartitioned Oja Pool_B
    std::vector<float> pb_a, pb_v, pb_q, pb_m, pb_pcoinc;
    std::vector<float> pb_a_n, pb_v_n, pb_q_n, pb_m_n, pb_pcoinc_n;
    std::vector<float> pb_jit, pb_r;
    std::vector<uint32_t> pb_ea_src, pb_rec_src, pb_inh_src, pb_bg_src;

    // BG_B
    std::vector<float> bgb_x, bgb_y, bgb_v, bgb_m, bgb_om;
    std::vector<float> bgb_x_n, bgb_y_n, bgb_v_n, bgb_m_n;
    std::vector<uint32_t> bgb_nbr_src, bgb_rec_src;

    static void sample_unit4(Rng& rng, float* out4) {
        float n2 = 0.0f;
        for (int d = 0; d < 4; ++d) {
            out4[d] = rng.normal_f();
            n2 += out4[d] * out4[d];
        }
        float inv = 1.0f / std::max(1e-6f, std::sqrt(n2));
        for (int d = 0; d < 4; ++d) out4[d] *= inv;
    }

    void init(const So02Graph& g, const FamilyA4Config& acfg, const OjaPoolBConfig& bc, uint64_t seed) {
        bcfg = bc;
        a4.init(g, acfg, seed);
        Rng rng(seed ^ 0xCAFEBABE1234ULL);

        a_c.assign(g.N * 4, 0.0f);
        a_nodes.clear();
        for (uint32_t i = 0; i < g.N; ++i) {
            if (g.role[i] >= 1 && g.role[i] <= 4) {
                sample_unit4(rng, &a_c[i * 4]);
                a_nodes.push_back(i);
            }
        }

        ea_vec.assign(bcfg.n_ea * 4, 0.0f);
        ea_vec_n = ea_vec;
        ea_a_src.resize(bcfg.n_ea * bcfg.k_a_to_ea);
        ea_nbr_src.resize(bcfg.n_ea * bcfg.k_ea_nbr);
        for (uint32_t i = 0; i < bcfg.n_ea; ++i) {
            for (uint32_t k = 0; k < bcfg.k_a_to_ea; ++k)
                ea_a_src[i * bcfg.k_a_to_ea + k] = a_nodes[rng.randint(static_cast<uint32_t>(a_nodes.size()))];
            for (uint32_t k = 0; k < bcfg.k_ea_nbr; ++k)
                ea_nbr_src[i * bcfg.k_ea_nbr + k] = rng.randint(bcfg.n_ea);
        }

        pb_a.assign(bcfg.n_pb, 0.0f); pb_v.assign(bcfg.n_pb, 0.0f);
        pb_q.assign(bcfg.n_pb, 0.0f); pb_m.assign(bcfg.n_pb, 0.0f);
        pb_pcoinc.assign(bcfg.n_pb, 0.0f);
        pb_a_n = pb_a; pb_v_n = pb_v; pb_q_n = pb_q; pb_m_n = pb_m; pb_pcoinc_n = pb_pcoinc;

        pb_jit.resize(bcfg.n_pb);
        pb_r.resize(bcfg.n_pb * 4);
        for (uint32_t i = 0; i < bcfg.n_pb; ++i) {
            pb_jit[i] = rng.uniform_f(0.92f, 1.08f);
            sample_unit4(rng, &pb_r[i * 4]);
        }

        pb_ea_src.resize(bcfg.n_pb * bcfg.k_ea_to_b);
        pb_rec_src.resize(bcfg.n_pb * bcfg.k_rec_b);
        pb_inh_src.resize(bcfg.n_pb * bcfg.k_inh_b);
        pb_bg_src.resize(bcfg.n_pb * bcfg.k_bgb_to_b);
        for (uint32_t i = 0; i < bcfg.n_pb; ++i) {
            for (uint32_t k = 0; k < bcfg.k_ea_to_b; ++k)
                pb_ea_src[i * bcfg.k_ea_to_b + k] = rng.randint(bcfg.n_ea);
            for (uint32_t k = 0; k < bcfg.k_rec_b; ++k) {
                uint32_t j = rng.randint(bcfg.n_pb);
                if (j == i) j = (j + 1) % bcfg.n_pb;
                pb_rec_src[i * bcfg.k_rec_b + k] = j;
            }
            for (uint32_t k = 0; k < bcfg.k_inh_b; ++k) {
                uint32_t j = rng.randint(bcfg.n_pb);
                if (j == i) j = (j + 1) % bcfg.n_pb;
                pb_inh_src[i * bcfg.k_inh_b + k] = j;
            }
            for (uint32_t k = 0; k < bcfg.k_bgb_to_b; ++k)
                pb_bg_src[i * bcfg.k_bgb_to_b + k] = rng.randint(bcfg.n_bgb);
        }

        bgb_x.resize(bcfg.n_bgb); bgb_y.resize(bcfg.n_bgb);
        bgb_v.assign(bcfg.n_bgb, 0.10f); bgb_m.assign(bcfg.n_bgb, 0.0f);
        bgb_om.resize(bcfg.n_bgb);
        for (uint32_t i = 0; i < bcfg.n_bgb; ++i) {
            float ph = rng.uniform_f(0.0f, 6.2831853f);
            float r0 = rng.uniform_f(0.45f, 0.65f);
            bgb_x[i] = r0 * std::cos(ph);
            bgb_y[i] = r0 * std::sin(ph);
            bgb_om[i] = rng.uniform_f(0.22f, 0.42f);
        }
        bgb_x_n = bgb_x; bgb_y_n = bgb_y; bgb_v_n = bgb_v; bgb_m_n = bgb_m;
        bgb_nbr_src.resize(bcfg.n_bgb * bcfg.k_bg_nbr);
        bgb_rec_src.resize(bcfg.n_bgb * bcfg.k_rec_to_bg);
        for (uint32_t i = 0; i < bcfg.n_bgb; ++i) {
            for (uint32_t k = 0; k < bcfg.k_bg_nbr; ++k)
                bgb_nbr_src[i * bcfg.k_bg_nbr + k] = rng.randint(bcfg.n_bgb);
            for (uint32_t k = 0; k < bcfg.k_rec_to_bg; ++k)
                bgb_rec_src[i * bcfg.k_rec_to_bg + k] = rng.randint(bcfg.n_pb);
        }
    }

    bool step(const So02Graph& g, const FamilyA4Config& acfg, PersistentPool& pool,
              So02Intervention iv_a, uint64_t step_seed, bool freeze_oja_b = false) {
        // 1. Step Org A (A4_v2_hiTh)
        if (!step_family_a4(g, a4, acfg, pool, iv_a, step_seed)) return false;

        const auto& c = bcfg;
        const bool cut_a_to_b = (iv_a == So02Intervention::CUT_A_TO_B);
        const bool freeze_b = freeze_oja_b || (iv_a == So02Intervention::FREEZE_PLASTICITY);

        // 2. E_A (R^4, random unit c_j)
        pool.parallel_for(c.n_ea, [&](uint32_t lo, uint32_t hi, uint32_t) {
            const float inv_p = 1.0f / std::sqrt(static_cast<float>(c.k_a_to_ea));
            const float inv_n = 1.0f / c.k_ea_nbr;
            for (uint32_t i = lo; i < hi; ++i) {
                float em[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t p_base = i * c.k_a_to_ea;
                for (uint32_t k = 0; k < c.k_a_to_ea; ++k) {
                    uint32_t j = ea_a_src[p_base + k];
                    float act = std::max(0.0f, a4.p2.s.a[j] - c.emit_thresh);
                    if (act > 0.0f) {
                        const float* cj = &a_c[j * 4];
                        for (int d = 0; d < 4; ++d) em[d] += act * cj[d];
                    }
                }
                float nb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t n_base = i * c.k_ea_nbr;
                for (uint32_t k = 0; k < c.k_ea_nbr; ++k) {
                    uint32_t j = ea_nbr_src[n_base + k] * 4;
                    for (int d = 0; d < 4; ++d) nb[d] += ea_vec[j + d];
                }
                float v[4], n2 = 0.0f;
                for (int d = 0; d < 4; ++d) {
                    v[d] = c.emit_decay * ea_vec[i * 4 + d] + c.emit_nbr * (nb[d] * inv_n) + c.emit_gain * (em[d] * inv_p);
                    n2 += v[d] * v[d];
                }
                if (n2 > 1.0f) {
                    float inv_mag = 1.0f / std::sqrt(n2);
                    for (int d = 0; d < 4; ++d) v[d] *= inv_mag;
                }
                for (int d = 0; d < 4; ++d) ea_vec_n[i * 4 + d] = v[d];
            }
        });

        // 3. Unpartitioned Oja Pool_B
        pool.parallel_for(c.n_pb, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pb_jit[i];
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

                float intra_b = 0.0f;
                uint32_t r_base = i * c.k_rec_b;
                for (uint32_t k = 0; k < c.k_rec_b; ++k) intra_b += pb_a[pb_rec_src[r_base + k]];
                intra_b /= c.k_rec_b;

                float lat_inh = 0.0f;
                uint32_t inh_base = i * c.k_inh_b;
                for (uint32_t k = 0; k < c.k_inh_b; ++k) lat_inh += pb_a[pb_inh_src[inh_base + k]];
                lat_inh /= c.k_inh_b;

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
                float f_in = std::max(0.0f, u - c.fat_th_b);
                float qn = std::clamp((1.0f - c.fat_recov_b) * fat_q + c.fat_rate_b * f_in, 0.0f, 1.0f);

                pb_a_n[i] = un; pb_v_n[i] = vn; pb_m_n[i] = mn; pb_q_n[i] = qn;
                pb_pcoinc_n[i] = p_new;

                if (!freeze_b && !cut_a_to_b && emag > 1e-4f) {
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

        // 4. BG_B update
        const float cos_f = std::cos(c.bg_frust);
        const float sin_f = std::sin(c.bg_frust);
        pool.parallel_for(c.n_bgb, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float xi = bgb_x[i], yi = bgb_y[i], fat_v = bgb_v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f;
                uint32_t n_base = i * c.k_bg_nbr;
                for (uint32_t k = 0; k < c.k_bg_nbr; ++k) {
                    uint32_t j = bgb_nbr_src[n_base + k];
                    float xj = bgb_x[j], yj = bgb_y[j];
                    sx += (xj - xi); sy += (yj - yi);
                    nbr_amp += std::hypot(xj, yj);
                }
                sx /= c.k_bg_nbr; sy /= c.k_bg_nbr; nbr_amp /= c.k_bg_nbr;

                float rec_mod = 0.0f;
                uint32_t r_base = i * c.k_rec_to_bg;
                for (uint32_t k = 0; k < c.k_rec_to_bg; ++k) {
                    uint32_t j = bgb_rec_src[r_base + k];
                    rec_mod += pb_a[j] + 0.7f * pb_m[j];
                }
                rec_mod /= c.k_rec_to_bg;

                float rm_eff = c.rec_to_bg * rec_mod;
                float rm_rad = c.rec_to_bg_rad_scale * rm_eff;
                float r2 = xi * xi + yi * yi;
                float amp = std::sqrt(r2);

                float sparse_boost = 0.0f;
                if (c.bg_sparse_boost > 0.0f && nbr_amp > 0.05f && nbr_amp < c.bg_sparse_target) {
                    sparse_boost = c.bg_sparse_boost * (1.0f - fat_v) * (c.bg_sparse_target - nbr_amp);
                }
                float homeo = -c.bg_fatigue_gain * fat_v - c.bg_amp_inh * nbr_amp
                              - c.bg_amp_inh_quad * nbr_amp * nbr_amp + sparse_boost;
                float rad = (c.bg_rad_base + rm_rad + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                float omi = bgb_om[i] * (1.0f + 0.25f * rm_eff);
                float csx = cos_f * sx - sin_f * sy;
                float csy = sin_f * sx + cos_f * sy;
                float dx = rad * xi - omi * yi + c.bg_diff * csx;
                float dy = omi * xi + rad * yi + c.bg_diff * csy;

                bgb_x_n[i] = std::clamp(xi + 0.10f * dx, -1.5f, 1.5f);
                bgb_y_n[i] = std::clamp(yi + 0.10f * dy, -1.5f, 1.5f);
                bgb_m_n[i] = std::clamp(c.bg_m_decay * bgb_m[i] + c.bg_m_rate * rm_eff, 0.0f, 1.0f);
                float act_exc = std::max(0.0f, amp - c.bg_fatigue_th);
                bgb_v_n[i] = std::clamp((1.0f - c.bg_fatigue_recov) * fat_v + c.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
            }
        });

        ea_vec.swap(ea_vec_n);
        pb_a.swap(pb_a_n); pb_v.swap(pb_v_n); pb_q.swap(pb_q_n); pb_m.swap(pb_m_n);
        pb_pcoinc.swap(pb_pcoinc_n);
        bgb_x.swap(bgb_x_n); bgb_y.swap(bgb_y_n); bgb_v.swap(bgb_v_n); bgb_m.swap(bgb_m_n);
        return true;
    }
};

} // namespace exp0012
