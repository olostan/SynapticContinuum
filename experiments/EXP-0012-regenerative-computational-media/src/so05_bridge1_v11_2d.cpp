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

// ============================================================================
// EXP-0012 SO-05 Epoch 8 — Bridge 1: 2D Topographic Sheet (128x64 Torus) +
// Spatially Localized BG_A Bumps (Lubenov & Siapas 2009) + Romani-Tsodyks x_stp
// + Uniform Random Long-Range Recurrent Wiring (K=9, N=16384)
//
// Zero assembly labels in BG_A or recurrent wiring:
//   - BG_A emits spatially localized 2D Gaussian bumps at uniform random (cx, cy)
//     every ~100 steps during silent idle (sw_ok == 0).
//   - pa_rec_src (k_rec_a = 256) is 100% uniform random across the 128x64 torus.
//   - Presynaptic x_stp[j] shuts off each ignited patch in ~15 steps (no latch!),
//     while e_fast baton handoff jumps long-range A -> B -> C.
//   - Slow trace e_slow (tau = 50) consolidates direct A -> C shortcut surviving CUT_B.
// ============================================================================

struct Bridge1V8Config {
    uint32_t n_sa  = 2048;
    uint32_t w_pa  = 128;
    uint32_t h_pa  = 64;
    uint32_t n_pa  = 8192; // 128 x 64 torus
    uint32_t n_bga = 4096;
    uint32_t n_pb  = 2048;

    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256; // 100% uniform random long-range across 128x64 torus

    float sens_gain     = 1.85f;
    float w_init        = 0.001f;
    float w_max         = 0.25f;
    float w_max_hebb    = 0.050f; // Frey-Morris cap on co-active Hebbian self-growth
    float w_prot_th     = 0.025f; // Benna-Fusi metaplastic consolidation threshold
    float w_prot_leak   = 0.02f;  // Consolidated synapses resist heterosynaptic down-scaling
    float w_budget      = 3.20f;
    bool  nonadj_perm   = false;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f; // tau = 16 steps
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;  // tau = 50 steps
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
};

enum class Bridge1V8Intervention {
    NONE = 0,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    FREEZE_PLAST
};

struct Bridge1V8State {
    static constexpr int K = 9;
    Bridge1V8Config cfg;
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

    void init(const Bridge1V8Config& c, uint64_t seed) {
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

        // Topographic centers on 128x64 torus (3x3 grid with random jitter per seed)
        static constexpr std::array<int, K> kNonAdj = {7, 2, 5, 0, 4, 8, 1, 6, 3};
        std::array<float, K> cx{}, cy{};
        for (int p = 0; p < K; ++p) {
            int tile = c.nonadj_perm ? kNonAdj[p] : p;
            cx[p] = std::fmod((tile % 3) * 42.6f + 21.3f + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((tile / 3) * 21.3f + 10.6f + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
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
            // Nearest topographic S_A channel for node i (smooth receptive field)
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
            // 100% uniform random long-range recurrent wiring across the entire 128x64 sheet!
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
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < 768; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }
    }

    bool step(PersistentPool& pool, int sens_pat, float sens_weight,
              Bridge1V8Intervention iv = Bridge1V8Intervention::NONE,
              bool has_bump = false, float bump_cx = 0.0f, float bump_cy = 0.0f) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat >= 0 && sens_pat < K && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * pat_masks[sens_pat][i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        const bool cut_bga = (iv == Bridge1V8Intervention::ELAPSED_PASSIVE);
        const bool cut_inter = (iv == Bridge1V8Intervention::SHAM_IDLE);
        const bool freeze_plast = (iv == Bridge1V8Intervention::ELAPSED_PASSIVE || iv == Bridge1V8Intervention::FREEZE_PLAST);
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
                    if (iv == Bridge1V8Intervention::SHAM_IDLE) {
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
                                float pre_co = std::max(0.0f, pa_a[j] - c.pre_quiet_th);
                                dw += c.eta_hebb * pre_co * post_exc * std::max(0.0f, c.w_max_hebb - w);
                            } else {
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
                    if (w_sum > c.w_budget) {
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
};

struct V8ArmResult {
    std::string arm;
    double one_hop = 0.0, trans_intact = 0.0, trans_cut_b = 0.0;
    double conv_cut_b = 0.0, div_cut_b = 0.0, rev_cut_b = 0.0, nontrans_margin_cut_b = 0.0;
    double w_aa = 0.0, w_ab = 0.0, w_bc = 0.0, w_ac = 0.0, w_ca = 0.0, w_dg = 0.0, w_ij = 0.0, w_foil = 0.0;
    double idle_mean_pa = 0.0, wta_sparsity = 0.0;
    int n_bursts = 0, n_abc = 0, n_ca = 0, n_dg = 0;
    uint64_t idle_sw = 0;
};

static V8ArmResult eval_v8_arm(const Bridge1V8State& trained, PersistentPool& pool,
                               const std::string& arm_name, uint32_t t_idle,
                               Bridge1V8Intervention idle_iv, uint64_t seed) {
    Bridge1V8State st = trained;
    st.sensory_writes = 0;
    double pa_sum = 0.0;
    int wta_active = 0, wta_sparse = 0;
    std::vector<int> seq;
    int prev_dom = -1;

    Rng brng(seed ^ 0xBEEF2D00ULL);
    bool bump_on = false;
    int bump_rem = 0;
    float bcx = 0.0f, bcy = 0.0f;

    const uint32_t bump_period = 100;
    for (uint32_t t = 0; t < t_idle; ++t) {
        if (t % bump_period == 10) {
            bcx = brng.uniform_f(0.0f, static_cast<float>(st.cfg.w_pa));
            bcy = brng.uniform_f(0.0f, static_cast<float>(st.cfg.h_pa));
            bump_on = true;
            bump_rem = 10;
        }
        if (bump_rem > 0) bump_rem--; else bump_on = false;

        st.step(pool, -1, 0.0f, idle_iv, bump_on, bcx, bcy);
        double sp = 0.0;
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) sp += st.pa_a[i];
        pa_sum += sp / st.cfg.n_pa;

        std::array<double, Bridge1V8State::K> acts{};
        for (int p = 0; p < Bridge1V8State::K; ++p) acts[p] = st.ens_act(p);
        int top1_p = 0; double top1 = -1.0, top2 = -1.0;
        for (int p = 0; p < Bridge1V8State::K; ++p) {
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

    V8ArmResult res;
    res.arm = arm_name;
    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.idle_sw = st.sensory_writes;
    res.n_bursts = static_cast<int>(seq.size());
    res.wta_sparsity = (wta_active > 0) ? (static_cast<double>(wta_sparse) / wta_active) : 0.0;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
        if (i + 2 < seq.size() && seq[i] == 0 && seq[i + 1] == 1 && seq[i + 2] == 2) res.n_abc++;
        if (seq[i] == 2 && seq[i + 1] == 0) res.n_ca++;
        if ((seq[i] == 3 && seq[i + 1] == 4) || (seq[i] == 4 && seq[i + 1] == 3)) res.n_dg++;
    }
    res.w_aa = st.mean_w(0, 0); res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2);
    res.w_ac = st.mean_w(0, 2); res.w_ca = st.mean_w(2, 0);
    res.w_dg = 0.5 * (st.mean_w(3, 4) + st.mean_w(4, 3));
    res.w_ij = 0.5 * (st.mean_w(7, 8) + st.mean_w(8, 7));
    double wf = 0.0; int wfc = 0;
    for (int f : {3, 4, 5, 6, 7, 8}) { wf += st.mean_w(0, f); wfc++; }
    res.w_foil = wf / wfc;

    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b) -> double {
        Bridge1V8State cur = st;
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        for (uint32_t t = 0; t < 40; ++t) cur.step(pool, -1, 0.0f, Bridge1V8Intervention::FREEZE_PLAST);
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        Bridge1V8State sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 40; ++t) {
            int k = (t < 12) ? cue_p : -1;
            float w = (t < 12) ? 1.0f : 0.0f;
            sp.step(pool, k, w, Bridge1V8Intervention::FREEZE_PLAST);
            snp.step(pool, -1, 0.0f, Bridge1V8Intervention::FREEZE_PLAST);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double foil_0_intact = 0.0, foil_0_cutb = 0.0;
    for (int f : {3, 4, 5, 6, 7, 8}) { foil_0_intact += probe_pair(0, f, false); foil_0_cutb += probe_pair(0, f, true); }
    foil_0_intact /= 6.0; foil_0_cutb /= 6.0;

    res.one_hop = probe_pair(0, 1, false) - foil_0_intact;
    double ac_intact = probe_pair(0, 2, false);
    double ac_cutb   = probe_pair(0, 2, true);
    res.trans_intact = ac_intact - foil_0_intact;
    res.trans_cut_b  = ac_cutb - foil_0_cutb;
    res.conv_cut_b   = 0.5 * (probe_pair(3, 4, true) + probe_pair(4, 3, true));
    res.div_cut_b    = 0.5 * (probe_pair(7, 8, true) + probe_pair(8, 7, true));
    res.rev_cut_b    = probe_pair(2, 0, true);
    res.nontrans_margin_cut_b = ac_cutb - std::max({res.conv_cut_b, res.div_cut_b, res.rev_cut_b});
    return res;
}

} // namespace exp0012

#ifndef GIT_SHA
#define GIT_SHA "unknown"
#endif

int main(int argc, char** argv) {
    using namespace exp0012;
    auto t0 = std::chrono::steady_clock::now();
    std::string out_path = "runs/so05_disc/bridge1_v11_disc.json";
    Bridge1V8Config cfg;
    uint32_t t_idle = 4000;
    std::string cli_args;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli_args += " ";
        cli_args += argv[i];
        std::string a = argv[i];
        if (a == "--nonadj-perm") cfg.nonadj_perm = true;
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--t-idle" && i + 1 < argc) t_idle = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (i == 1 && a.rfind("--", 0) != 0) out_path = a;
    }

    PersistentPool pool(8);
    std::vector<uint64_t> seeds = {4001, 4002, 4003, 4004};
    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};

    std::ofstream jf(out_path);
    jf << "{\n  \"git_sha\": \"" << GIT_SHA << "\",\n  \"cli_args\": \"" << cli_args << "\",\n  \"nonadj_perm\": " << (cfg.nonadj_perm ? "true" : "false") << ",\n  \"results\": [\n";
    bool first = true;

    std::printf("=== SO-05 Wave 2A Bridge 1 v11 (2D Torus 128x64, w_max_hebb=%.3f, w_prot_th=%.3f, T_idle=%u, nonadj=%d, N=16384, seeds 4001..4004) ===\n",
                cfg.w_max_hebb, cfg.w_prot_th, t_idle, cfg.nonadj_perm ? 1 : 0);
    for (uint64_t s : seeds) {
        Bridge1V8State st;
        st.init(cfg, s);
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.first, 1.0f);
                for (uint32_t t = 0; t < 4; ++t)  st.step(pool, -1, 0.0f);
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.second, 1.0f);
                for (uint32_t t = 0; t < 300; ++t) st.step(pool, -1, 0.0f, Bridge1V8Intervention::ELAPSED_PASSIVE);
            }
        }

        auto r_no  = eval_v8_arm(st, pool, "NO_IDLE",         0,      Bridge1V8Intervention::NONE, s);
        auto r_pas = eval_v8_arm(st, pool, "ELAPSED_PASSIVE", t_idle, Bridge1V8Intervention::ELAPSED_PASSIVE, s);
        auto r_shm = eval_v8_arm(st, pool, "SHAM_IDLE",       t_idle, Bridge1V8Intervention::SHAM_IDLE, s);
        auto r_int = eval_v8_arm(st, pool, "INTACT_IDLE",     t_idle, Bridge1V8Intervention::NONE, s);
        double sham_dose_ratio = (r_int.idle_mean_pa > 1e-9) ? (r_shm.idle_mean_pa / r_int.idle_mean_pa) : 0.0;
        std::printf("  seed=%llu sham_dose_ratio=%.3f\n", (unsigned long long)s, sham_dose_ratio);

        for (const auto& r : {r_no, r_pas, r_shm, r_int}) {
            std::printf("  seed=%llu %-15s | 1hop=%.4f trans=%.4f cutB=%.4f | conv=%.4f div=%.4f rev=%.4f nt=%.4f | wAA=%.4f wAB=%.4f wAC=%.4f wCA=%.4f wDG=%.4f wF=%.4f | bursts=%d(ABC=%d,CA=%d,DG=%d) wta=%.2f pa=%.4f sw=%llu\n",
                        (unsigned long long)s, r.arm.c_str(),
                        r.one_hop, r.trans_intact, r.trans_cut_b,
                        r.conv_cut_b, r.div_cut_b, r.rev_cut_b, r.nontrans_margin_cut_b,
                        r.w_aa, r.w_ab, r.w_ac, r.w_ca, r.w_dg, r.w_foil,
                        r.n_bursts, r.n_abc, r.n_ca, r.n_dg, r.wta_sparsity,
                        r.idle_mean_pa, (unsigned long long)r.idle_sw);
            if (!first) jf << ",\n";
            first = false;
            jf << "    {\"seed\":" << s << ",\"arm\":\"" << r.arm << "\""
               << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact << ",\"trans_cut_b\":" << r.trans_cut_b
               << ",\"conv_cut_b\":" << r.conv_cut_b << ",\"div_cut_b\":" << r.div_cut_b << ",\"rev_cut_b\":" << r.rev_cut_b
               << ",\"nontrans_margin_cut_b\":" << r.nontrans_margin_cut_b
               << ",\"w_aa\":" << r.w_aa << ",\"w_ab\":" << r.w_ab << ",\"w_bc\":" << r.w_bc << ",\"w_ac\":" << r.w_ac
               << ",\"w_ca\":" << r.w_ca << ",\"w_dg\":" << r.w_dg << ",\"w_ij\":" << r.w_ij << ",\"w_foil\":" << r.w_foil
               << ",\"n_bursts\":" << r.n_bursts << ",\"n_abc\":" << r.n_abc << ",\"n_ca\":" << r.n_ca << ",\"n_dg\":" << r.n_dg
               << ",\"wta_sparsity\":" << r.wta_sparsity << ",\"idle_mean_pa\":" << r.idle_mean_pa << ",\"idle_sw\":" << r.idle_sw << "}";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    jf << "\n  ],\n  \"elapsed_sec\": " << sec << "\n}\n";
    jf.close();
    std::printf("Done in %.2f s -> %s\n", sec, out_path.c_str());
    return 0;
}
