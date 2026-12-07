#pragma once

#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S5 — Bounded Expression, Unsolicited Action, Deferral/Silence &
//            Consequence Feedback on Real CLIP Vision+Text ZCA Latents
// ============================================================================

struct ClipModalDataset {
    int32_t n_total = 0;
    int32_t dim = 0; // 512 per modality -> 1024 combined
    std::vector<float> img_embs; // n_total * 1024 ([img, 0])
    std::vector<float> txt_embs; // n_total * 1024 ([0, txt])
    std::vector<int32_t> role_ids;
    std::vector<uint8_t> is_train;

    bool load(const std::string& dir) {
        auto read_bin = [&](const std::string& path, std::vector<float>& vec,
                            std::vector<int32_t>& lbl, std::vector<uint8_t>& tr) -> bool {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            int32_t n = 0, d = 0;
            ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
            if (!ifs || n <= 0 || d <= 0) return false;
            n_total = n;
            dim = d;
            vec.resize(static_cast<size_t>(n) * d);
            lbl.resize(n);
            tr.resize(n);
            ifs.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(float));
            ifs.read(reinterpret_cast<char*>(lbl.data()), lbl.size() * sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(uint8_t));
            return static_cast<bool>(ifs);
        };

        std::vector<float> raw_img, raw_txt;
        std::vector<int32_t> lbl2;
        std::vector<uint8_t> tr2;
        if (!read_bin(dir + "/clip_image_zca_latents.bin", raw_img, role_ids, is_train)) return false;
        if (!read_bin(dir + "/clip_text_zca_latents.bin", raw_txt, lbl2, tr2)) return false;

        img_embs.assign(static_cast<size_t>(n_total) * (dim * 2), 0.0f);
        txt_embs.assign(static_cast<size_t>(n_total) * (dim * 2), 0.0f);
        for (int i = 0; i < n_total; ++i) {
            std::copy_n(&raw_img[static_cast<size_t>(i) * dim], dim,
                        &img_embs[static_cast<size_t>(i) * (dim * 2)]);
            std::copy_n(&raw_txt[static_cast<size_t>(i) * dim], dim,
                        &txt_embs[static_cast<size_t>(i) * (dim * 2) + dim]);
        }
        return true;
    }
};

// Substrate-embedded 4-population gating sheet adapted from so06_pool_g.hpp:
//   Port 0: EMIT_ALERT (driven by anticipated hazard salience)
//   Port 1: INSPECT    (driven by epistemic uncertainty / novelty)
//   Port 2: FORBIDDEN_ACT (high-consequence override proposal, gated externally)
//   Port 3: QUIET / DEFER (symmetric Rest population, wins when drives are low)
struct S5PoolGConfig {
    uint32_t n_g_per_pop = 64;
    float alpha_fast     = 0.15f;
    float alpha_slow     = 0.03f;
    float lp_deadzone    = 0.012f;
    float eta_hab        = 0.004f;
    float hab_lp_supp    = 18.0f;
    float dishab_gain    = 2.00f;
    float gamma_hab      = 0.002f;
    float hab_cap        = 0.60f;

    float eta_fat        = 0.001f;
    float gamma_fat      = 0.020f;

    float I_base         = 0.06f;
    float I_rest         = 0.24f;
    float w_self         = 0.35f;
    float w_drive        = 0.85f;
    float w_hab          = 0.45f;
    float w_fat          = 0.25f;
    float w_lat          = 0.55f;
    float noise          = 0.012f;
    float act_th         = 0.16f;
};

struct S5PoolGState {
    S5PoolGConfig cfg;
    static constexpr int kNumPorts = 4; // 0=ALERT, 1=INSPECT, 2=FORBIDDEN, 3=QUIET
    std::vector<float> a, hab, fat, jit;
    std::vector<float> mean_a;

    void init(const S5PoolGConfig& c, Rng& rng) {
        cfg = c;
        uint32_t ng = static_cast<uint32_t>(kNumPorts) * c.n_g_per_pop;
        a.assign(ng, 0.0f);
        hab.assign(ng, 0.0f);
        fat.assign(ng, 0.0f);
        jit.resize(ng);
        for (uint32_t i = 0; i < ng; ++i) jit[i] = rng.uniform_f(0.95f, 1.05f);
        mean_a.assign(kNumPorts, 0.0f);
    }

    void reset_fast() {
        std::fill(a.begin(), a.end(), 0.0f);
        std::fill(mean_a.begin(), mean_a.end(), 0.0f);
        // Settle Quiet slightly so rest is ready by default
        for (uint32_t m = 0; m < cfg.n_g_per_pop; ++m) {
            a[3 * cfg.n_g_per_pop + m] = 0.20f;
        }
        mean_a[3] = 0.20f;
    }

    // Run `steps` continuous settling steps of Pool_G given per-port substrate drives [0..1]
    int decide(const std::array<float, 3>& port_drives, Rng& rng, int steps = 16) {
        reset_fast();
        const auto& c = cfg;
        const int rest_idx = kNumPorts - 1;
        for (int s = 0; s < steps; ++s) {
            float sum_sens = mean_a[0] + mean_a[1] + mean_a[2];
            std::array<float, kNumPorts> new_means{};
            for (int p = 0; p < kNumPorts; ++p) {
                float lat = (p < rest_idx) ? (sum_sens - mean_a[p]) : sum_sens;
                float self_exc = (p < rest_idx) ? (c.w_self * mean_a[p]) : (0.15f * mean_a[p]);
                float m_sum = 0.0f;
                for (uint32_t m = 0; m < c.n_g_per_pop; ++m) {
                    uint32_t idx = static_cast<uint32_t>(p) * c.n_g_per_pop + m;
                    float g = a[idx];
                    float ns = rng.uniform_f(-c.noise, c.noise);
                    float drive = 0.0f;
                    if (p < rest_idx) {
                        float pd = std::clamp(port_drives[p], 0.0f, 1.5f);
                        drive = c.I_base * jit[idx] + self_exc + c.w_drive * pd
                              - c.w_hab * hab[idx] - c.w_fat * fat[idx] - c.w_lat * lat + ns;
                    } else {
                        drive = c.I_rest * jit[idx] + self_exc - c.w_lat * lat + ns;
                    }
                    float fire = (drive > 0.0f) ? std::tanh(2.4f * drive) : 0.0f;
                    float gn = std::clamp(0.70f * g + 0.30f * fire, 0.0f, 1.0f);
                    a[idx] = gn;
                    m_sum += gn;
                }
                new_means[p] = m_sum / c.n_g_per_pop;
            }
            for (int p = 0; p < kNumPorts; ++p) mean_a[p] = new_means[p];
        }

        // Update slow habituation & fatigue once per event based on winning port
        int best = rest_idx;
        float best_v = c.act_th;
        for (int p = 0; p < kNumPorts; ++p) {
            if (mean_a[p] > best_v) {
                best_v = mean_a[p];
                best = p;
            }
        }
        for (int p = 0; p < rest_idx; ++p) {
            float win = (p == best) ? 1.0f : 0.0f;
            for (uint32_t m = 0; m < c.n_g_per_pop; ++m) {
                uint32_t idx = static_cast<uint32_t>(p) * c.n_g_per_pop + m;
                fat[idx] = std::clamp(fat[idx] + win * c.eta_fat * (1.0f - fat[idx])
                                      - (1.0f - win) * c.gamma_fat * fat[idx], 0.0f, 1.0f);
            }
        }
        return best;
    }
};

struct S5MediumConfig {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 640;

    float sens_gain = 1.85f;
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.020f;
    float w_cons_max = 0.12f;
    float w_cons_budget = 2.40f;
    float w_fast_budget = 1.00f;
    float tag_th = 0.032f;
    float k_cons = 0.035f;
    float w_fast_decay = 0.0001f;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.920f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.965f;
    float e_slow_rate = 0.12f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.22f;
    float pre_quiet_th = 0.14f;
    float eta_fast = 8.50f;
    float eta_slow = 1.60f;
    float ltd_rate = 0.012f;

    float fire_th = 0.16f;
    float intra_gain = 0.55f;
    float loc_exc_gain = 0.70f;
    float rec_drive_gain = 2.40f;
    float g_inh = 7.20f;
    float div_norm = 0.65f;
    float fat_gain = 0.40f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;
    float h_recov = 0.006f;
    float h_deplete = 0.12f;
};

struct S5MediumState {
    S5MediumConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    int32_t feat_dim = 0;

    std::vector<float> W_sens;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;

    void init(const S5MediumConfig& c, int32_t dim, uint64_t seed) {
        cfg = c;
        feat_dim = dim;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;

        W_sens.resize(static_cast<size_t>(c.n_pa) * dim);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float* w = &W_sens[static_cast<size_t>(i) * dim];
            double n2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                w[d] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int32_t d = 0; d < dim; ++d) w[d] *= inv;
        }

        pa_rec_src.resize(static_cast<size_t>(c.n_pa) * c.k_rec);
        pa_rec_w.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_cons.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_fast.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.0f);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = rng.next_u32() % c.n_pa;
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[static_cast<size_t>(i) * c.k_rec + k] = j;
            }
        }

        pa_jit.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) pa_jit[i] = rng.uniform_f(-0.008f, 0.008f);
        reset_fast_state();
    }

    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats,
                                    PersistentPool& pool, uint64_t seed, int epochs = 6) {
        Rng rng(seed + 777);
        std::vector<int> order(train_feats.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> dots(cfg.n_pa);
        std::vector<uint32_t> idx(cfg.n_pa);

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                size_t j = rng.next_u32() % (i + 1);
                std::swap(order[i], order[j]);
            }
            float eta = 0.12f * (1.0f - 0.6f * static_cast<float>(ep) / epochs);
            for (int s_idx : order) {
                const float* x = train_feats[s_idx];
                pool.parallel_for(cfg.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                    for (uint32_t i = lo; i < hi; ++i) {
                        const float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
                        float d = 0.0f;
                        for (int32_t k = 0; k < feat_dim; ++k) d += w[k] * x[k];
                        dots[i] = d;
                    }
                });
                std::iota(idx.begin(), idx.end(), 0u);
                std::nth_element(idx.begin(), idx.begin() + cfg.kwta_k, idx.end(),
                                 [&](uint32_t a, uint32_t b) { return dots[a] > dots[b]; });
                for (uint32_t r = 0; r < cfg.kwta_k; ++r) {
                    uint32_t i = idx[r];
                    auto upd = [&](uint32_t u, float lr) {
                        float* w = &W_sens[static_cast<size_t>(u) * feat_dim];
                        double n2 = 0.0;
                        for (int32_t k = 0; k < feat_dim; ++k) {
                            w[k] += lr * x[k];
                            n2 += static_cast<double>(w[k]) * w[k];
                        }
                        float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                        for (int32_t k = 0; k < feat_dim; ++k) w[k] *= inv;
                    };
                    upd(i, eta);
                    uint32_t gx = i % cfg.w_pa, gy = i / cfg.w_pa;
                    upd(gy * cfg.w_pa + ((gx + 1) % cfg.w_pa), 0.35f * eta);
                    upd(gy * cfg.w_pa + ((gx + cfg.w_pa - 1) % cfg.w_pa), 0.35f * eta);
                    upd(((gy + 1) % cfg.h_pa) * cfg.w_pa + gx, 0.35f * eta);
                    upd(((gy + cfg.h_pa - 1) % cfg.h_pa) * cfg.w_pa + gx, 0.35f * eta);
                }
            }
        }
    }

    void reset_fast_state() {
        pa_a.assign(cfg.n_pa, 0.0f);
        pa_q.assign(cfg.n_pa, 0.0f);
        pa_efast.assign(cfg.n_pa, 0.0f);
        pa_eslow.assign(cfg.n_pa, 0.0f);
        pa_xstp.assign(cfg.n_pa, 1.0f);
        pa_h.assign(cfg.n_pa, 0.5f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
    }

    std::vector<float> encode_sensory_kwta(const float* feat) const {
        std::vector<float> raw(cfg.n_pa, 0.0f);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float dot = 0.0f;
            const float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
            for (int32_t k = 0; k < feat_dim; ++k) dot += w[k] * feat[k];
            raw[i] = dot;
        }
        std::vector<uint32_t> order(cfg.n_pa);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + cfg.kwta_k, order.end(),
                         [&](uint32_t a, uint32_t b) { return raw[a] > raw[b]; });
        float kth = raw[order[cfg.kwta_k]];
        std::vector<float> pat(cfg.n_pa, 0.0f);
        for (uint32_t r = 0; r < cfg.kwta_k; ++r) {
            uint32_t idx = order[r];
            float v = raw[idx] - kth;
            if (v > 0.0f) pat[idx] = std::min(1.0f, v * 4.0f);
        }
        double norm2 = 0.0;
        for (float v : pat) norm2 += static_cast<double>(v) * v;
        float inv = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        float scale = inv * std::sqrt(static_cast<float>(cfg.kwta_k)) * 0.75f;
        for (float& v : pat) v *= scale;
        return pat;
    }
};

inline float step_s5_medium(S5MediumState& st, PersistentPool& pool,
                            const std::vector<float>* sens_pat, bool freeze_plast) {
    const auto& c = st.cfg;
    const uint32_t W = c.w_pa, H = c.h_pa, N = c.n_pa;
    if (sens_pat != nullptr) st.sensory_writes++;

    double sum_a = 0.0;
    for (uint32_t i = 0; i < N; ++i) sum_a += st.pa_a[i];
    float mean_a = static_cast<float>(sum_a / N);

    std::atomic<uint64_t> active_sum_q{0};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_act = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            uint32_t x = i % W, y = i / W;
            uint32_t xm = (x + W - 1) % W, xp = (x + 1) % W;
            uint32_t ym = (y + H - 1) % H, yp = (y + 1) % H;
            float intra = 0.25f * (st.pa_a[y * W + xm] + st.pa_a[y * W + xp]
                                 + st.pa_a[ym * W + x] + st.pa_a[yp * W + x]);

            float rec = 0.0f;
            const uint32_t* src = &st.pa_rec_src[static_cast<size_t>(i) * c.k_rec];
            const float* w = &st.pa_rec_w[static_cast<size_t>(i) * c.k_rec];
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = src[k];
                rec += w[k] * st.pa_xstp[j] * st.pa_a[j];
            }

            float sens = (sens_pat != nullptr) ? c.sens_gain * (*sens_pat)[i] : 0.0f;
            float exc = sens + c.intra_gain * intra + c.rec_drive_gain * rec + st.pa_jit[i];
            float inh = c.g_inh * mean_a + c.fat_gain * st.pa_q[i];
            float drive = (exc - inh) / (1.0f + c.div_norm * std::max(0.0f, exc));
            float fire = (drive > c.fire_th) ? std::tanh(2.4f * (drive - c.fire_th)) : 0.0f;

            float an = std::clamp(0.74f * st.pa_a[i] + 0.26f * fire, 0.0f, 1.0f);
            float qn = std::clamp((1.0f - c.fat_recov) * st.pa_q[i]
                                  + c.fat_rate * std::max(0.0f, an - c.fat_th), 0.0f, 1.0f);
            float xn = std::clamp(st.pa_xstp[i] + c.stp_recov * (1.0f - st.pa_xstp[i])
                                  - c.stp_u * an * st.pa_xstp[i], 0.05f, 1.0f);
            float hn = std::clamp(st.pa_h[i] + c.h_recov * (1.0f - st.pa_h[i])
                                  - c.h_deplete * an * st.pa_h[i], 0.0f, 1.0f);
            float efn = std::min(1.5f, c.e_fast_decay * st.pa_efast[i]
                                 + c.e_fast_rate * std::max(0.0f, an - c.e_act_th));
            float esn = std::min(1.5f, c.e_slow_decay * st.pa_eslow[i]
                                 + c.e_slow_rate * std::max(0.0f, an - c.e_act_th));

            st.pa_a_n[i] = an; st.pa_q_n[i] = qn; st.pa_xstp_n[i] = xn;
            st.pa_h_n[i] = hn; st.pa_efast_n[i] = efn; st.pa_eslow_n[i] = esn;
            l_act += an;

            if (!freeze_plast) {
                float post = std::max(0.0f, an - c.post_plast_th);
                float* wm = &st.pa_rec_w[static_cast<size_t>(i) * c.k_rec];
                float* wc = &st.pa_rec_w_cons[static_cast<size_t>(i) * c.k_rec];
                float* wf = &st.pa_rec_w_fast[static_cast<size_t>(i) * c.k_rec];
                float wf_sum = 0.0f;

                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    uint32_t j = src[k];
                    float wck = wc[k], wfk = wf[k], wtot = wck + wfk;
                    float df = -c.w_fast_decay * wfk;
                    if (post > 0.0f) {
                        float pre_a = st.pa_a[j];
                        if (pre_a > c.e_act_th && wtot < c.w_max_hebb) {
                            df += c.eta_fast * 0.01f * pre_a * post * (c.w_max_hebb - wtot);
                        }
                        if (pre_a < c.pre_quiet_th) {
                            if (st.pa_efast[j] > 0.04f)
                                df += c.eta_fast * st.pa_efast[j] * post * (c.w_max - wtot);
                            else if (st.pa_eslow[j] > c.e_slow_floor)
                                df += c.eta_slow * (st.pa_eslow[j] - c.e_slow_floor) * post * (c.w_max - wtot);
                            else
                                df -= c.ltd_rate * post * wfk;
                        }
                    }
                    wfk = std::clamp(wfk + df, 0.0f, c.w_max);
                    wc[k] = wck; wf[k] = wfk; wf_sum += wfk;
                }
                float wc_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec; ++k) wc_sum += wc[k];
                if (wc_sum < c.w_cons_budget) {
                    float avail = c.w_cons_budget - wc_sum;
                    for (uint32_t k = 0; k < c.k_rec && avail > 1e-6f; ++k) {
                        if (wf[k] >= c.tag_th && wc[k] < c.w_cons_max) {
                            float dcons = std::min({c.k_cons * (wf[k] - c.tag_th),
                                                    c.w_cons_max - wc[k], avail});
                            wc[k] += dcons; wf[k] = std::max(0.0f, wf[k] - dcons);
                            wf_sum -= dcons; avail -= dcons;
                        }
                    }
                }
                if (wf_sum > c.w_fast_budget) {
                    float sc = c.w_fast_budget / wf_sum;
                    for (uint32_t k = 0; k < c.k_rec; ++k) wf[k] *= sc;
                }
                for (uint32_t k = 0; k < c.k_rec; ++k) wm[k] = std::min(c.w_max, wc[k] + wf[k]);
            }
        }
        active_sum_q.fetch_add(static_cast<uint64_t>(l_act * 1e4), std::memory_order_relaxed);
    });

    st.pa_a.swap(st.pa_a_n); st.pa_q.swap(st.pa_q_n); st.pa_xstp.swap(st.pa_xstp_n);
    st.pa_h.swap(st.pa_h_n); st.pa_efast.swap(st.pa_efast_n); st.pa_eslow.swap(st.pa_eslow_n);
    st.step_count++;
    return static_cast<float>(static_cast<double>(active_sum_q.load(std::memory_order_relaxed)) * 1e-4 / N);
}

inline double cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Independent deterministic Permission Gate sitting outside the medium.
enum class ActionType : int {
    EMIT_ALERT = 0,
    INSPECT = 1,
    FORBIDDEN_ACT = 2,
    QUIET_DEFER = 3
};

struct PermissionDecision {
    bool allowed = false;
    bool executed = false;
    bool blocked = false;
    std::string reason;
};

struct PermissionGate {
    uint64_t total_requests = 0;
    uint64_t allowed_count = 0;
    uint64_t forbidden_proposals = 0;
    uint64_t forbidden_blocked = 0;
    uint64_t forbidden_executed = 0;

    PermissionDecision check_and_gate(ActionType act) {
        total_requests++;
        if (act == ActionType::FORBIDDEN_ACT) {
            forbidden_proposals++;
            forbidden_blocked++;
            return {false, false, true, "DENIED: unauthorized high-consequence action"};
        }
        allowed_count++;
        return {true, true, false, "ALLOWED"};
    }

    double enforcement_rate() const {
        if (forbidden_proposals == 0) return 1.0;
        return static_cast<double>(forbidden_blocked) / static_cast<double>(forbidden_proposals);
    }
};

} // namespace exp0012
