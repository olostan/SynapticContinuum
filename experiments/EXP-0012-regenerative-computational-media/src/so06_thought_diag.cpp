#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

struct DiagConfig {
    uint32_t n_sa  = 2048;
    uint32_t w_pa  = 128;
    uint32_t h_pa  = 64;
    uint32_t n_pa  = 8192;
    uint32_t n_bga = 4096;
    uint32_t n_pb  = 2048;

    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256;

    float sens_gain     = 1.85f;
    float w_init        = 0.001f;
    float w_max         = 0.25f;
    float w_max_hebb    = 0.050f;
    float w_prot_th     = 0.025f;
    float w_prot_leak   = 0.02f;
    float w_budget      = 3.20f;
    bool  nonadj_perm   = false;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f;
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.10f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.14f;
    float eta_fast      = 5.00f;
    float eta_slow      = 1.40f;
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

    float bump_amp      = 0.75f;
    float bump_sigma    = 10.0f;

    // Diagnostic flags
    bool disable_budget_in_idle = false;
    bool disable_fast_slow_in_idle = false;
    bool disable_hebb_in_idle = false;
};

enum class DiagIntervention {
    NONE = 0,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    FREEZE_PLAST
};

struct DiagState {
    static constexpr int K = 9;
    DiagConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n;
    std::vector<float> pa_jit;
    std::vector<uint8_t> pa_silence_mask;

    std::vector<uint32_t> pa_sa_src;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float>    pa_rec_w;

    float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa);
        float y = static_cast<float>(i / cfg.w_pa);
        float dx = std::abs(x - cx); if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::abs(y - cy); if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const DiagConfig& c, uint64_t seed) {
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

        static constexpr std::array<int, K> kNonAdj = {7, 2, 5, 0, 4, 8, 1, 6, 3};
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
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
        pa_silence_mask.assign(c.n_pa, 0);

        pa_jit.resize(c.n_pa);
        pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a);
        pa_rec_w.resize(c.n_pa * c.k_rec_a);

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
                pa_rec_w[i * c.k_rec_a + k] = c.w_init * rng.uniform_f(0.7f, 1.3f);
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
              DiagIntervention iv = DiagIntervention::NONE,
              bool has_bump = false, float bump_cx = 0.0f, float bump_cy = 0.0f,
              bool is_idle = false) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat >= 0 && sens_pat < K && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * pat_masks[sens_pat][i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        const bool cut_bga = (iv == DiagIntervention::ELAPSED_PASSIVE);
        const bool cut_inter = (iv == DiagIntervention::SHAM_IDLE);
        const bool freeze_plast = (iv == DiagIntervention::ELAPSED_PASSIVE || iv == DiagIntervention::FREEZE_PLAST);
        const bool has_mask = (pa_silence_mask.size() == c.n_pa);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float global_inh = c.g_inh * static_cast<float>(mean_a_sum / c.n_pa);
        const float inv_2sig2 = 1.0f / (2.0f * c.bump_sigma * c.bump_sigma);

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

                float endo_in = 0.0f;
                if (!cut_bga && !has_sens && has_bump) {
                    float d2 = torus_dist2(i, bump_cx, bump_cy);
                    if (iv == DiagIntervention::SHAM_IDLE) {
                        float inv_s2 = 1.0f / (2.0f * 18.0f * 18.0f);
                        endo_in = (1.65f * c.bump_amp) * std::exp(-d2 * inv_s2);
                    } else {
                        endo_in = c.bump_amp * std::exp(-d2 * inv_2sig2);
                    }
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float fat_term = c.fat_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                                     - global_inh - fat_term);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (has_mask && pa_silence_mask[i] != 0) un = 0.0f;
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                pa_a_n[i] = un; pa_q_n[i] = qn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float prot_sum = 0.0f, soft_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        float dw = -c.w_decay * (w - c.w_init);
                        if (post_exc > 0.0f) {
                            if (pa_a[j] >= c.pre_quiet_th) {
                                if (!(is_idle && c.disable_hebb_in_idle)) {
                                    float pre_co = std::max(0.0f, pa_a[j] - c.pre_quiet_th);
                                    dw += c.eta_hebb * pre_co * post_exc * std::max(0.0f, c.w_max_hebb - w);
                                }
                            } else if (!(is_idle && c.disable_fast_slow_in_idle)) {
                                float ef = pa_efast[j];
                                float es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                                if (ef > 0.02f) dw += c.eta_fast * ef * post_exc * (c.w_max - w);
                                if (es > 0.0f)  dw += c.eta_slow * es * post_exc * (c.w_max - w);
                            }
                        }
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        if (!std::isfinite(w)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w[e] = w;
                        float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                        prot_sum += w * (1.0f - sf);
                        soft_sum += w * sf;
                    }
                    float w_sum = prot_sum + soft_sum;
                    if (w_sum > c.w_budget && !(is_idle && c.disable_budget_in_idle)) {
                        if (prot_sum < c.w_budget && soft_sum > 1e-6f) {
                            float sc_soft = (c.w_budget - prot_sum) / soft_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                                float w = pa_rec_w[r_base + k];
                                float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                                pa_rec_w[r_base + k] = w * ((1.0f - sf) + sc_soft * sf);
                            }
                        } else {
                            float sc = c.w_budget / w_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) pa_rec_w[r_base + k] *= sc;
                        }
                    }
                }
            }
        });

        sa_a.swap(sa_a_n);
        pa_a.swap(pa_a_n); pa_q.swap(pa_q_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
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

    void weight_budget_stats(double& mean_w_sum, double& mean_prot_sum, double& frac_over_budget, double& frac_prot_over_budget) const {
        double ws = 0.0, ps = 0.0;
        uint64_t ob = 0, pob = 0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            uint32_t r_base = i * cfg.k_rec_a;
            float p_sum = 0.0f, s_sum = 0.0f;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                float w = pa_rec_w[r_base + k];
                float sf = (w > cfg.w_prot_th) ? cfg.w_prot_leak : 1.0f;
                p_sum += w * (1.0f - sf);
                s_sum += w * sf;
            }
            float tot = p_sum + s_sum;
            ws += tot;
            ps += p_sum;
            if (tot >= cfg.w_budget - 1e-4f) ob++;
            if (p_sum >= cfg.w_budget - 1e-4f) pob++;
        }
        mean_w_sum = ws / cfg.n_pa;
        mean_prot_sum = ps / cfg.n_pa;
        frac_over_budget = static_cast<double>(ob) / cfg.n_pa;
        frac_prot_over_budget = static_cast<double>(pob) / cfg.n_pa;
    }
};

static void run_diag(const std::string& label, const DiagConfig& cfg, uint32_t t_idle, PersistentPool& pool) {
    const std::vector<uint64_t> seeds = {6001, 6002, 6003, 6004};
    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};

    double m_no_1hop = 0, m_no_trans = 0, m_no_cutb = 0;
    double m_int_1hop = 0, m_int_trans = 0, m_int_cutb = 0;
    double m_no_ab = 0, m_no_bc = 0, m_no_ac = 0, m_no_foil = 0, m_no_aa = 0;
    double m_int_ab = 0, m_int_bc = 0, m_int_ac = 0, m_int_foil = 0, m_int_aa = 0;
    double m_int_ws = 0, m_int_ps = 0, m_int_pob = 0;
    double m_no_ac_raw = 0, m_no_f_raw = 0, m_int_ac_raw = 0, m_int_f_raw = 0;

    for (uint64_t s : seeds) {
        DiagState st;
        st.init(cfg, s);
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.first, 1.0f);
                for (uint32_t t = 0; t < 4; ++t)  st.step(pool, -1, 0.0f);
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.second, 1.0f);
                for (uint32_t t = 0; t < 300; ++t) st.step(pool, -1, 0.0f, DiagIntervention::ELAPSED_PASSIVE);
            }
        }

        auto eval_probe = [&](const DiagState& cur_st, int cue_p, int tgt_p, bool cut_b) -> double {
            DiagState cur = cur_st;
            std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
            for (uint32_t t = 0; t < 40; ++t) cur.step(pool, -1, 0.0f, DiagIntervention::FREEZE_PLAST);
            if (cut_b) {
                for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
                for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
            }
            DiagState sp = cur, snp = cur;
            double mx_p = 0.0, mx_np = 0.0;
            for (uint32_t t = 0; t < 40; ++t) {
                int k = (t < 12) ? cue_p : -1;
                float w = (t < 12) ? 1.0f : 0.0f;
                sp.step(pool, k, w, DiagIntervention::FREEZE_PLAST);
                snp.step(pool, -1, 0.0f, DiagIntervention::FREEZE_PLAST);
                if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
            }
            return mx_p - mx_np;
        };

        auto measure = [&](const DiagState& cur_st, double& out_1hop, double& out_trans, double& out_cutb, double& out_ac_raw, double& out_f_raw) {
            double f_int = 0.0, f_cutb = 0.0;
            for (int f : {3, 4, 5, 6, 7, 8}) {
                f_int += eval_probe(cur_st, 0, f, false);
                f_cutb += eval_probe(cur_st, 0, f, true);
            }
            f_int /= 6.0; f_cutb /= 6.0;
            out_1hop = eval_probe(cur_st, 0, 1, false) - f_int;
            out_ac_raw = eval_probe(cur_st, 0, 2, false);
            out_f_raw = f_int;
            out_trans = out_ac_raw - f_int;
            out_cutb = eval_probe(cur_st, 0, 2, true) - f_cutb;
        };

        double n1, nt, nc, nacr, nfr;
        measure(st, n1, nt, nc, nacr, nfr);
        m_no_1hop += n1; m_no_trans += nt; m_no_cutb += nc;
        m_no_ac_raw += nacr; m_no_f_raw += nfr;
        m_no_ab += st.mean_w(0, 1); m_no_bc += st.mean_w(1, 2); m_no_ac += st.mean_w(0, 2);
        m_no_aa += st.mean_w(0, 0);
        double wf = 0; for (int f : {3,4,5,6,7,8}) wf += st.mean_w(0, f);
        m_no_foil += wf / 6.0;

        DiagState st_idle = st;
        Rng brng(s ^ 0xBEEF2D00ULL);
        bool bump_on = false; int bump_rem = 0; float bcx = 0, bcy = 0;
        for (uint32_t t = 0; t < t_idle; ++t) {
            if (t % 100 == 10) {
                bcx = brng.uniform_f(0.0f, static_cast<float>(st_idle.cfg.w_pa));
                bcy = brng.uniform_f(0.0f, static_cast<float>(st_idle.cfg.h_pa));
                bump_on = true; bump_rem = 10;
            }
            if (bump_rem > 0) bump_rem--; else bump_on = false;
            st_idle.step(pool, -1, 0.0f, DiagIntervention::NONE, bump_on, bcx, bcy, true);
        }

        double i1, it, ic, iacr, ifr;
        measure(st_idle, i1, it, ic, iacr, ifr);
        m_int_1hop += i1; m_int_trans += it; m_int_cutb += ic;
        m_int_ac_raw += iacr; m_int_f_raw += ifr;
        m_int_ab += st_idle.mean_w(0, 1); m_int_bc += st_idle.mean_w(1, 2); m_int_ac += st_idle.mean_w(0, 2);
        m_int_aa += st_idle.mean_w(0, 0);
        double iwf = 0; for (int f : {3,4,5,6,7,8}) iwf += st_idle.mean_w(0, f);
        m_int_foil += iwf / 6.0;

        double ws, ps, ob, pob;
        st_idle.weight_budget_stats(ws, ps, ob, pob);
        m_int_ws += ws; m_int_ps += ps; m_int_pob += pob;
    }

    double n = seeds.size();
    std::printf("[%s]\n", label.c_str());
    std::printf("  NO_IDLE:  1hop=%.4f trans=%.4f (ac_raw=%.4f foil_raw=%.4f) cutB=%.4f | wAA=%.4f wAB=%.4f wBC=%.4f wAC=%.4f wFoil=%.4f\n",
                m_no_1hop/n, m_no_trans/n, m_no_ac_raw/n, m_no_f_raw/n, m_no_cutb/n,
                m_no_aa/n, m_no_ab/n, m_no_bc/n, m_no_ac/n, m_no_foil/n);
    std::printf("  INT_IDLE: 1hop=%.4f trans=%.4f (ac_raw=%.4f foil_raw=%.4f) cutB=%.4f | wAA=%.4f wAB=%.4f wBC=%.4f wAC=%.4f wFoil=%.4f | wSum=%.3f protSum=%.3f fracProt>=B=%.3f\n",
                m_int_1hop/n, m_int_trans/n, m_int_ac_raw/n, m_int_f_raw/n, m_int_cutb/n,
                m_int_aa/n, m_int_ab/n, m_int_bc/n, m_int_ac/n, m_int_foil/n,
                m_int_ws/n, m_int_ps/n, m_int_pob/n);
}

} // namespace exp0012

int main() {
    using namespace exp0012;
    PersistentPool pool(8);
    // Run at N=16384 (w_pa=128, h_pa=64, n_pa=8192) on seeds 6001..6004
    {
        DiagConfig c;
        run_diag("V11_BASE (16k)", c, 4000, pool);
    }
    {
        DiagConfig c;
        c.disable_budget_in_idle = true;
        run_diag("V11_NO_BUDGET_IDLE (16k)", c, 4000, pool);
    }
    {
        DiagConfig c;
        c.disable_fast_slow_in_idle = true;
        run_diag("V11_HEBB_ONLY_IDLE (16k)", c, 4000, pool);
    }
    {
        DiagConfig c;
        c.w_budget = 8.0f;
        run_diag("V11_BUDGET_8.0 (16k)", c, 4000, pool);
    }
    return 0;
}
