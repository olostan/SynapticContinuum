#pragma once

#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 G2a/b Endogenous Non-Destructive Two-Compartment 2D Sheet
//
// 1. Zero host-injected bumps: endogenous wave nucleation via local 2D torus
//    5x5 lateral excitation + spatially-diffusing intrinsic excitability
//    rebound (pa_h, h^6) + per-node deterministic chaotic drive (pa_chaos).
// 2. Two-compartment synaptic tagging (w = w_cons + w_fast):
//    - Consolidated compartment w_cons is protected from heterosynaptic
//      w_budget_fast scaling and LTD.
//    - Labile compartment w_fast uses gentle protection (w_prot_leak_fast)
//      above tag_th and multiplicative LTD (ltd_rate) below tag_th.
// ============================================================================

struct EndoThoughtConfig {
    uint32_t n_sa  = 2048;
    uint32_t w_pa  = 128;
    uint32_t h_pa  = 64;
    uint32_t n_pa  = 8192;

    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256;

    float sens_gain        = 1.85f;
    float w_init           = 0.001f;
    float w_max            = 0.25f;
    float w_max_fast       = 0.25f;
    float w_max_cons       = 0.25f;
    float w_max_hebb       = 0.055f;
    float tag_th           = 0.025f;
    float k_cons           = 0.007f;
    float w_budget_fast    = 2.50f;
    float w_prot_leak_fast = 0.05f;
    bool  nonadj_perm      = false;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f;
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.14f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.14f;
    float eta_fast      = 2.20f;
    float eta_slow      = 0.75f;
    float ltd_rate      = 1.80f;
    float w_decay       = 0.00001f;

    float fire_th       = 0.16f;
    float intra_gain    = 0.70f;
    float rec_drive_gain= 0.96f;
    float g_inh         = 8.50f;
    float div_norm      = 0.65f;
    float fat_gain      = 0.40f;
    float fat_rate      = 0.06f;
    float fat_recov     = 0.015f;
    float fat_th        = 0.12f;

    float stp_u         = 0.14f;
    float stp_recov     = 0.012f;

    float loc_exc_gain      = 1.20f;
    float endo_rebound_gain = 0.20f;
    float endo_noise_gain   = 0.16f;
    float h_recov           = 0.004f;
    float h_deplete         = 0.08f;
    float sham_endo_scale   = 7.00f;
};

enum class EndoThoughtIntervention {
    NONE = 0,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    FREEZE_PLAST
};

struct EndoThoughtState {
    static constexpr int K = 9;
    EndoThoughtConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> pa_silence_mask;

    std::vector<uint32_t> pa_sa_src;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float>    pa_rec_w;
    std::vector<float>    pa_rec_w_fast;
    std::vector<float>    pa_rec_w_cons;

    float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa);
        float y = static_cast<float>(i / cfg.w_pa);
        float dx = std::abs(x - cx); if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::abs(y - cy); if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const EndoThoughtConfig& c, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;

        uint32_t blk = c.n_sa / K;
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
        }

        static constexpr std::array<int, K> kNonAdj = {4, 8, 1, 6, 0, 7, 2, 5, 3};
        std::array<float, K> cx{}, cy{};
        for (int p = 0; p < K; ++p) {
            int tile = c.nonadj_perm ? kNonAdj[p] : p;
            cx[p] = std::fmod((tile % 3) * (c.w_pa / 3.0f) + (c.w_pa / 6.0f) + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((tile / 3) * (c.h_pa / 3.0f) + (c.h_pa / 6.0f) + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n.assign(c.n_sa, 0.0f);
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_h.resize(c.n_pa);
        pa_chaos.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_h[i] = rng.uniform_f(0.1f, 0.9f);
            pa_chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
        }
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
        pa_silence_mask.assign(c.n_pa, 0);

        pa_jit.resize(c.n_pa);
        pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a);
        pa_rec_w.resize(c.n_pa * c.k_rec_a);
        pa_rec_w_fast.resize(c.n_pa * c.k_rec_a);
        pa_rec_w_cons.assign(c.n_pa * c.k_rec_a, 0.0f);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0;
            float best_d2 = 1e9f;
            for (int p = 0; p < K; ++p) {
                float d2 = torus_dist2(i, cx[p], cy[p]);
                if (d2 < best_d2) { best_d2 = d2; best_p = p; }
            }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                if (rng.uniform01_f() < 0.70f) {
                    uint32_t lo = static_cast<uint32_t>(best_p) * blk;
                    pa_sa_src[i * c.k_sa_to_a + k] = lo + rng.randint(blk);
                } else {
                    pa_sa_src[i * c.k_sa_to_a + k] = rng.randint(c.n_sa);
                }
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[i * c.k_rec_a + k] = j;
                float w0 = c.w_init * rng.uniform_f(0.7f, 1.3f);
                pa_rec_w_fast[i * c.k_rec_a + k] = w0;
                pa_rec_w[i * c.k_rec_a + k] = w0;
            }
        }

        std::vector<std::array<float, K>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            uint32_t s_base = i * c.k_sa_to_a;
            for (int p = 0; p < K; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sum += pat_masks[p][pa_sa_src[s_base + k]];
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1;
        }
        uint32_t ens_cap = (c.n_pa * 768) / 8192;
        for (int p = 0; p < K; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx_o = 0.0f;
                for (int q = 0; q < K; ++q) if (q != p) mx_o = std::max(mx_o, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_o, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < ens_cap; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }
    }

    bool step(PersistentPool& pool, int sens_pat, float sens_weight,
              EndoThoughtIntervention iv = EndoThoughtIntervention::NONE,
              bool enable_endo = false) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat >= 0 && sens_pat < K && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * pat_masks[sens_pat][i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        const bool cut_endo = (iv == EndoThoughtIntervention::ELAPSED_PASSIVE || !enable_endo);
        const bool cut_inter = (iv == EndoThoughtIntervention::SHAM_IDLE);
        const bool freeze_plast = (iv == EndoThoughtIntervention::ELAPSED_PASSIVE || iv == EndoThoughtIntervention::FREEZE_PLAST);
        const bool has_mask = (pa_silence_mask.size() == c.n_pa);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float global_inh = c.g_inh * static_cast<float>(mean_a_sum / c.n_pa);

        std::atomic<bool> ok{true};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i];
                float sa_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sa_sum += sa_a[pa_sa_src[s_base + k]];
                float coinc = c.sens_gain * std::max(0.0f, (sa_sum / c.k_sa_to_a) - 0.18f);

                float rec_drive = 0.0f, intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                if (!cut_inter) {
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                        intra_a   += w * (pa_xstp[j] * pa_a[j]);
                    }
                }

                static constexpr float kKern[5][5] = {
                    {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f},
                    {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
                    {0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f},
                    {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
                    {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f}
                };
                static constexpr float kKernSum = 5.2830658f;
                float loc_exc = 0.0f;
                float h_nbr_sum = 0.0f;
                {
                    int x0 = static_cast<int>(i % c.w_pa);
                    int y0 = static_cast<int>(i / c.w_pa);
                    for (int dy = -2; dy <= 2; ++dy) {
                        int y = (y0 + dy + static_cast<int>(c.h_pa)) % static_cast<int>(c.h_pa);
                        uint32_t row = static_cast<uint32_t>(y) * c.w_pa;
                        for (int dx = -2; dx <= 2; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            int x = (x0 + dx + static_cast<int>(c.w_pa)) % static_cast<int>(c.w_pa);
                            uint32_t nb = row + static_cast<uint32_t>(x);
                            loc_exc += kKern[dy + 2][dx + 2] * pa_xstp[nb] * pa_a[nb];
                            if (std::abs(dx) + std::abs(dy) == 1) h_nbr_sum += pa_h[nb];
                        }
                    }
                    loc_exc = c.loc_exc_gain * (loc_exc / kKernSum);
                }
                float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

                float endo_in = 0.0f;
                uint32_t cs = pa_chaos[i];
                cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
                pa_chaos[i] = cs;
                float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;
                if (!cut_endo && !has_sens) {
                    float sc = (iv == EndoThoughtIntervention::SHAM_IDLE) ? c.sham_endo_scale : 1.0f;
                    float h_pow = std::pow(h_loc, 6.0f);
                    endo_in = sc * h_pow * (c.endo_rebound_gain + c.endo_noise_gain * u01);
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float fat_term = c.fat_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + loc_exc + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                                     - global_inh - fat_term);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (has_mask && pa_silence_mask[i] != 0) un = 0.0f;
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float hn = std::clamp(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float wf_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float wf = pa_rec_w_fast[e];
                        float wc = pa_rec_w_cons[e];
                        float w  = wf + wc;
                        float dwf = -c.w_decay * (wf - c.w_init);
                        if (post_exc > 0.0f) {
                            if (pa_a[j] >= c.pre_quiet_th) {
                                float pre_co = std::max(0.0f, pa_a[j] - c.pre_quiet_th);
                                dwf += c.eta_hebb * pre_co * post_exc * std::max(0.0f, c.w_max_hebb - w);
                            } else {
                                float ef = pa_efast[j];
                                float es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                                if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                                if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                            }
                            if (w < c.tag_th) {
                                dwf -= c.ltd_rate * post_exc * wf;
                            }
                        }
                        wf = std::clamp(wf + dwf, 0.0f, c.w_max_fast);
                        if (wf > c.tag_th) {
                            float dcons = c.k_cons * (wf - c.tag_th) * std::max(0.0f, c.w_max_cons - wc);
                            wc = std::clamp(wc + dcons, 0.0f, c.w_max_cons);
                            wf = std::max(0.0f, wf - dcons);
                        }
                        if (!std::isfinite(wf) || !std::isfinite(wc)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w_fast[e] = wf;
                        pa_rec_w_cons[e] = wc;
                        wf_sum += wf;
                    }
                    if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
                        float prot_f = 0.0f, soft_f = 0.0f;
                        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                            uint32_t e = r_base + k;
                            float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                            prot_f += pa_rec_w_fast[e] * (1.0f - sf);
                            soft_f += pa_rec_w_fast[e] * sf;
                        }
                        if (prot_f < c.w_budget_fast && soft_f > 1e-6f) {
                            float sc_soft = (c.w_budget_fast - prot_f) / soft_f;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                                uint32_t e = r_base + k;
                                float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                                pa_rec_w_fast[e] *= ((1.0f - sf) + sc_soft * sf);
                            }
                        } else {
                            float sc = c.w_budget_fast / wf_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) pa_rec_w_fast[r_base + k] *= sc;
                        }
                    }
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        pa_rec_w[e] = std::clamp(pa_rec_w_cons[e] + pa_rec_w_fast[e], 0.0f, c.w_max);
                    }
                }
            }
        });

        sa_a.swap(sa_a_n);
        pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    bool finite_audit() const {
        for (float v : sa_a) if (!std::isfinite(v)) return false;
        for (float v : pa_a) if (!std::isfinite(v)) return false;
        for (float v : pa_q) if (!std::isfinite(v)) return false;
        for (float v : pa_h) if (!std::isfinite(v)) return false;
        for (float v : pa_efast) if (!std::isfinite(v)) return false;
        for (float v : pa_eslow) if (!std::isfinite(v)) return false;
        for (float v : pa_xstp) if (!std::isfinite(v)) return false;
        for (float v : pa_rec_w) if (!std::isfinite(v)) return false;
        for (float v : pa_rec_w_fast) if (!std::isfinite(v)) return false;
        for (float v : pa_rec_w_cons) if (!std::isfinite(v)) return false;
        return true;
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == src_p) {
                    s += pa_rec_w[r_base + k];
                    cnt++;
                }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }

    void lesion_direct_edges(int src_p, int dst_p) {
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == src_p) {
                    pa_rec_w[r_base + k] = 0.0f;
                    pa_rec_w_fast[r_base + k] = 0.0f;
                    pa_rec_w_cons[r_base + k] = 0.0f;
                }
            }
        }
    }
};

struct EndoThoughtResult {
    std::string arm;
    double one_hop = 0.0, trans_intact = 0.0, trans_cut_b = 0.0, trans_cut_b_lesion_ac = 0.0;
    double early_trans_intact = 0.0;
    double conv_cut_b = 0.0, div_cut_b = 0.0, rev_cut_b = 0.0, nontrans_margin_cut_b = 0.0;
    double w_ab = 0.0, w_bc = 0.0, w_ac = 0.0, w_ca = 0.0, w_foil = 0.0;
    double idle_mean_pa = 0.0, wta_sparsity = 0.0;
    int n_bursts = 0, n_abc = 0;
    uint64_t idle_sw = 0;
    bool finite_ok = true;
};

inline EndoThoughtResult eval_endo_thought_arm(const EndoThoughtState& trained, PersistentPool& pool,
                                               const std::string& arm_name, uint32_t t_idle,
                                               EndoThoughtIntervention idle_iv, bool enable_endo) {
    EndoThoughtState st = trained;
    st.sensory_writes = 0;
    double pa_sum = 0.0;
    int wta_active = 0, wta_sparse = 0;
    std::vector<int> seq;
    int prev_dom = -1;

    for (uint32_t t = 0; t < t_idle; ++t) {
        st.step(pool, -1, 0.0f, idle_iv, enable_endo);
        double sp = 0.0;
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) sp += st.pa_a[i];
        pa_sum += sp / st.cfg.n_pa;

        std::array<double, EndoThoughtState::K> acts{};
        for (int p = 0; p < EndoThoughtState::K; ++p) acts[p] = st.ens_act(p);
        int top1_p = 0; double top1 = -1.0, top2 = -1.0;
        for (int p = 0; p < EndoThoughtState::K; ++p) {
            if (acts[p] > top1) { top2 = top1; top1 = acts[p]; top1_p = p; }
            else if (acts[p] > top2) top2 = acts[p];
        }
        if (top1 > 0.22) {
            wta_active++;
            if (top1 > 2.2 * std::max(0.01, top2)) wta_sparse++;
            if (top1_p != prev_dom) { seq.push_back(top1_p); prev_dom = top1_p; }
        } else if (top1 < 0.08) {
            prev_dom = -1;
        }
    }

    EndoThoughtResult res;
    res.arm = arm_name;
    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.idle_sw = st.sensory_writes;
    res.finite_ok = st.finite_audit();
    res.n_bursts = static_cast<int>(seq.size());
    res.wta_sparsity = (wta_active > 0) ? (static_cast<double>(wta_sparse) / wta_active) : 0.0;
    for (size_t i = 0; i + 2 < seq.size(); ++i) {
        if (seq[i] == 0 && seq[i + 1] == 1 && seq[i + 2] == 2) res.n_abc++;
    }
    res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2);
    res.w_ac = st.mean_w(0, 2); res.w_ca = st.mean_w(2, 0);
    double wf = 0.0; int wfc = 0;
    for (int f : {3, 4, 5, 6, 7, 8}) { wf += st.mean_w(0, f); wfc++; }
    res.w_foil = wf / wfc;

    auto probe_pair = [&](const EndoThoughtState& base_st, int cue_p, int tgt_p, bool cut_b, uint32_t t_end = 40) -> double {
        EndoThoughtState cur = base_st;
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        for (uint32_t t = 0; t < 40; ++t) cur.step(pool, -1, 0.0f, EndoThoughtIntervention::FREEZE_PLAST, false);
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        EndoThoughtState sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < t_end; ++t) {
            int k = (t < 12) ? cue_p : -1;
            float w = (t < 12) ? 1.0f : 0.0f;
            sp.step(pool, k, w, EndoThoughtIntervention::FREEZE_PLAST, false);
            snp.step(pool, -1, 0.0f, EndoThoughtIntervention::FREEZE_PLAST, false);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double foil_0_intact = 0.0, foil_0_cutb = 0.0, foil_0_early = 0.0;
    for (int f : {3, 4, 5, 6, 7, 8}) {
        foil_0_intact += probe_pair(st, 0, f, false, 40);
        foil_0_cutb += probe_pair(st, 0, f, true, 40);
        foil_0_early += probe_pair(st, 0, f, false, 15);
    }
    foil_0_intact /= 6.0; foil_0_cutb /= 6.0; foil_0_early /= 6.0;

    res.one_hop = probe_pair(st, 0, 1, false) - foil_0_intact;
    double ac_intact = probe_pair(st, 0, 2, false);
    double ac_cutb   = probe_pair(st, 0, 2, true);
    res.trans_intact = ac_intact - foil_0_intact;
    res.early_trans_intact = probe_pair(st, 0, 2, false, 15) - foil_0_early;
    res.trans_cut_b  = ac_cutb - foil_0_cutb;
    res.conv_cut_b   = 0.5 * (probe_pair(st, 3, 4, true) + probe_pair(st, 4, 3, true));
    res.div_cut_b    = 0.5 * (probe_pair(st, 7, 8, true) + probe_pair(st, 8, 7, true));
    res.rev_cut_b    = probe_pair(st, 2, 0, true);
    res.nontrans_margin_cut_b = ac_cutb - std::max({res.conv_cut_b, res.div_cut_b, res.rev_cut_b});

    EndoThoughtState st_les = st;
    st_les.lesion_direct_edges(0, 2);
    res.trans_cut_b_lesion_ac = probe_pair(st_les, 0, 2, true) - foil_0_cutb;
    return res;
}

} // namespace exp0012
