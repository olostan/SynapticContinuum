#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S3 — Cross-Modal Vision->Text Perception Bridge
// Modality 1 (Vision): CLIP ViT-B/32 Image ZCA latents (512-d) -> channels 0..511
// Modality 2 (Text):   CLIP ViT-B/32 Text ZCA latents (512-d)  -> channels 512..1023
// Zero universal embedding space assumption: separate modality channels enter
// an unsupervised k-WTA + 2D topographic sensory adapter -> 2D Torus Continuous
// Adaptive Medium (128x64, N=8192) with two-compartment consolidation.
// ============================================================================

struct ClipModalDataset {
    int32_t n_total = 0;
    int32_t dim = 0; // 512 per modality -> 1024 combined
    std::vector<float> img_embs; // n_total * 1024 ([img, 0])
    std::vector<float> txt_embs; // n_total * 1024 ([0, txt])
    std::vector<int32_t> role_ids;
    std::vector<uint8_t> is_train;

    bool load(const std::string& dir) {
        auto read_bin = [&](const std::string& path, std::vector<float>& vec, std::vector<int32_t>& lbl, std::vector<uint8_t>& tr) -> bool {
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
            std::copy_n(&raw_img[static_cast<size_t>(i) * dim], dim, &img_embs[static_cast<size_t>(i) * (dim * 2)]);
            std::copy_n(&raw_txt[static_cast<size_t>(i) * dim], dim, &txt_embs[static_cast<size_t>(i) * (dim * 2) + dim]);
        }
        return true;
    }
};

struct S3VisionConfig {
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
    float k_cons = 0.025f;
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

    float endo_noise_amp = 0.06f;
    float endo_rebound_gain = 0.30f;
    float h_recov = 0.006f;
    float h_deplete = 0.12f;
};

enum class IdleMode { INTACT_IDLE = 0, ELAPSED_PASSIVE, SHAM_IDLE };

struct S3VisionState {
    S3VisionConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    int32_t feat_dim = 0; // 1024

    std::vector<float> W_sens;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;

    void init(const S3VisionConfig& c, int32_t dim, uint64_t seed) {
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

    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats, PersistentPool& pool, uint64_t seed, int epochs = 6) {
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
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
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

inline float step_vision_medium(S3VisionState& st, PersistentPool& pool,
                                const std::vector<float>* sens_pat, bool freeze_plast,
                                bool endogenous_drive, IdleMode idle_mode, Rng& step_rng) {
    const auto& c = st.cfg;
    const uint32_t W = c.w_pa, H = c.h_pa, N = c.n_pa;
    if (sens_pat != nullptr) st.sensory_writes++;

    if (idle_mode == IdleMode::ELAPSED_PASSIVE) {
        for (uint32_t i = 0; i < N; ++i) {
            st.pa_a[i] *= 0.80f;
            st.pa_q[i] *= (1.0f - c.fat_recov);
            st.pa_efast[i] *= c.e_fast_decay;
            st.pa_eslow[i] *= c.e_slow_decay;
            st.pa_xstp[i] = std::clamp(st.pa_xstp[i] + c.stp_recov * (1.0f - st.pa_xstp[i]), 0.05f, 1.0f);
            st.pa_h[i] = std::clamp(st.pa_h[i] + c.h_recov * (1.0f - st.pa_h[i]), 0.0f, 1.0f);
        }
        st.step_count++;
        return 0.0f;
    }

    double sum_a = 0.0;
    for (uint32_t i = 0; i < N; ++i) sum_a += st.pa_a[i];
    float mean_a = static_cast<float>(sum_a / N);

    std::vector<float> endo_noise;
    if (endogenous_drive) {
        endo_noise.resize(N);
        float amp = (idle_mode == IdleMode::SHAM_IDLE) ? c.endo_noise_amp * 2.35f : c.endo_noise_amp;
        for (uint32_t i = 0; i < N; ++i) endo_noise[i] = step_rng.uniform_f(-0.02f, amp);
    }

    std::atomic<uint64_t> active_sum_q{0};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_act = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            uint32_t x = i % W, y = i / W;
            uint32_t xm = (x + W - 1) % W, xp = (x + 1) % W;
            uint32_t ym = (y + H - 1) % H, yp = (y + 1) % H;
            float intra = 0.25f * (st.pa_a[y * W + xm] + st.pa_a[y * W + xp] + st.pa_a[ym * W + x] + st.pa_a[yp * W + x]);

            float loc5 = 0.0f;
            if (endogenous_drive) {
                for (int dy = -2; dy <= 2; ++dy) {
                    uint32_t yy = (y + H + dy) % H;
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        loc5 += st.pa_a[yy * W + ((x + W + dx) % W)];
                    }
                }
                loc5 /= 24.0f;
            }

            float rec = 0.0f;
            if (idle_mode != IdleMode::SHAM_IDLE) {
                const uint32_t* src = &st.pa_rec_src[static_cast<size_t>(i) * c.k_rec];
                const float* w = &st.pa_rec_w[static_cast<size_t>(i) * c.k_rec];
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    uint32_t j = src[k];
                    rec += w[k] * st.pa_xstp[j] * st.pa_a[j];
                }
            }

            float sens = (sens_pat != nullptr) ? c.sens_gain * (*sens_pat)[i] : 0.0f;
            float endo = 0.0f;
            if (endogenous_drive) {
                float h4 = st.pa_h[i] * st.pa_h[i]; h4 = h4 * h4;
                endo = endo_noise[i] + c.endo_rebound_gain * h4;
            }

            float exc = sens + c.intra_gain * intra + c.loc_exc_gain * loc5 + c.rec_drive_gain * rec + endo + st.pa_jit[i];
            float inh = c.g_inh * mean_a + c.fat_gain * st.pa_q[i];
            float drive = (exc - inh) / (1.0f + c.div_norm * std::max(0.0f, exc));
            float fire = (drive > c.fire_th) ? std::tanh(2.4f * (drive - c.fire_th)) : 0.0f;

            float an = std::clamp(0.74f * st.pa_a[i] + 0.26f * fire, 0.0f, 1.0f);
            float qn = std::clamp((1.0f - c.fat_recov) * st.pa_q[i] + c.fat_rate * std::max(0.0f, an - c.fat_th), 0.0f, 1.0f);
            float xn = std::clamp(st.pa_xstp[i] + c.stp_recov * (1.0f - st.pa_xstp[i]) - c.stp_u * an * st.pa_xstp[i], 0.05f, 1.0f);
            float hn = std::clamp(st.pa_h[i] + c.h_recov * (1.0f - st.pa_h[i]) - c.h_deplete * an * st.pa_h[i], 0.0f, 1.0f);
            float efn = std::min(1.5f, c.e_fast_decay * st.pa_efast[i] + c.e_fast_rate * std::max(0.0f, an - c.e_act_th));
            float esn = std::min(1.5f, c.e_slow_decay * st.pa_eslow[i] + c.e_slow_rate * std::max(0.0f, an - c.e_act_th));

            st.pa_a_n[i] = an; st.pa_q_n[i] = qn; st.pa_xstp_n[i] = xn; st.pa_h_n[i] = hn;
            st.pa_efast_n[i] = efn; st.pa_eslow_n[i] = esn;
            l_act += an;

            if (!freeze_plast && idle_mode != IdleMode::SHAM_IDLE) {
                float post = std::max(0.0f, an - c.post_plast_th);
                const uint32_t* src = &st.pa_rec_src[static_cast<size_t>(i) * c.k_rec];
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
                            if (st.pa_efast[j] > 0.04f) df += c.eta_fast * st.pa_efast[j] * post * (c.w_max - wtot);
                            else if (st.pa_eslow[j] > c.e_slow_floor) df += c.eta_slow * (st.pa_eslow[j] - c.e_slow_floor) * post * (c.w_max - wtot);
                            else df -= c.ltd_rate * post * wfk;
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
                            float dcons = std::min({c.k_cons * (wf[k] - c.tag_th), c.w_cons_max - wc[k], avail});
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

struct EvalResult {
    double one_hop_acc = 0.0, two_hop_acc = 0.0, early_2hop_acc = 0.0, cutb_2hop_acc = 0.0;
    double one_hop_margin = 0.0, two_hop_margin = 0.0, cutb_2hop_margin = 0.0;
};

inline EvalResult evaluate_cross_modal(const S3VisionState& trained_st, const ClipModalDataset& ds,
                                       const std::vector<std::vector<float>>& img_pats,
                                       const std::vector<std::vector<float>>& txt_pats,
                                       const std::vector<uint8_t>& b_mask,
                                       PersistentPool& pool) {
    struct Spec { int src; int tgt; int l0; int l1; };
    // 1-hop Img(B) -> Txt(C); 2-hop Img(A) -> Txt(C)
    std::vector<Spec> specs_1hop = {{4,8,2,5}, {7,2,5,8}, {1,5,2,8}};
    std::vector<Spec> specs_2hop = {{0,8,2,5}, {3,2,5,8}, {6,5,2,8}};

    std::array<std::vector<int>, 9> role_test_idx;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 0) role_test_idx[ds.role_ids[i]].push_back(i);
    }

    S3VisionState probe = trained_st;
    Rng dummy_rng(999);

    auto run_eval = [&](const std::vector<Spec>& specs, double& acc_out, double& margin_out,
                        bool mask_b, int t_lo, int t_hi) {
        int hits = 0, total = 0;
        double msum = 0.0;
        for (const auto& sp : specs) {
            size_t n_cases = role_test_idx[sp.src].size();
            for (size_t k = 0; k < n_cases; ++k) {
                int s_i = role_test_idx[sp.src][k];
                int t_i = role_test_idx[sp.tgt][k];
                int l0_i = role_test_idx[sp.l0][k];
                int l1_i = role_test_idx[sp.l1][k];

                probe.reset_fast_state();
                for (int t = 0; t < 6; ++t) {
                    step_vision_medium(probe, pool, &img_pats[s_i], true, false, IdleMode::INTACT_IDLE, dummy_rng);
                    if (mask_b) for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) if (b_mask[n]) probe.pa_a[n] = 0.0f;
                }
                std::vector<float> resp(probe.cfg.n_pa, 0.0f);
                for (int t = 0; t < 20; ++t) {
                    step_vision_medium(probe, pool, nullptr, true, false, IdleMode::INTACT_IDLE, dummy_rng);
                    if (mask_b) for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) if (b_mask[n]) probe.pa_a[n] = 0.0f;
                    if (t >= t_lo && t < t_hi) for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) resp[n] += probe.pa_a[n];
                }
                double st = cosine_vec(resp, txt_pats[t_i]);
                double s0 = cosine_vec(resp, txt_pats[l0_i]);
                double s1 = cosine_vec(resp, txt_pats[l1_i]);
                double best_lure = std::max(s0, s1);
                if (st > best_lure) hits++;
                msum += (st - best_lure);
                total++;
            }
        }
        acc_out = static_cast<double>(hits) / std::max(1, total);
        margin_out = msum / std::max(1, total);
    };

    EvalResult res;
    double dummy_m = 0.0;
    run_eval(specs_1hop, res.one_hop_acc, res.one_hop_margin, false, 6, 20);
    run_eval(specs_2hop, res.two_hop_acc, res.two_hop_margin, false, 6, 20);
    run_eval(specs_2hop, res.early_2hop_acc, dummy_m, false, 1, 5);
    run_eval(specs_2hop, res.cutb_2hop_acc, res.cutb_2hop_margin, true, 6, 20);
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string cache_dir = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
    int n_seeds = 4;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
    }

    ClipModalDataset ds;
    if (!ds.load(cache_dir)) {
        std::cerr << "Failed to load CLIP cache from " << cache_dir << "\n";
        return 1;
    }
    std::cout << "Loaded CLIP Vision+Text cache: n_total=" << ds.n_total << " combined_dim=" << (ds.dim * 2) << "\n";

    PersistentPool pool(8);
    S3VisionConfig cfg;
    std::vector<std::tuple<int, int, bool>> train_pairs = {
        {0,4,false}, {3,7,false}, {6,1,false}, // Img -> Img
        {4,8,true},  {7,2,true},  {1,5,true}   // Img -> Txt
    };

    std::array<std::vector<int>, 9> role_train_idx;
    for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 1) role_train_idx[ds.role_ids[i]].push_back(i);

    struct Agg { double h1 = 0, h2 = 0, e2 = 0, cb2 = 0, m1 = 0, m2 = 0, mcb = 0; };
    Agg agg_no, agg_intact, agg_passive, agg_sham, agg_wtrans, agg_fast, agg_scram;
    uint64_t total_idle_sw = 0;
    double sum_idle_act = 0.0, sum_sham_act = 0.0;

    for (int s = 0; s < n_seeds; ++s) {
        uint64_t seed = 6001 + static_cast<uint64_t>(s);
        S3VisionState st;
        st.init(cfg, ds.dim * 2, seed);

        std::vector<const float*> train_feats;
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1) {
                train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
                train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            }
        }
        st.adapt_sensory_unsupervised(train_feats, pool, seed, 6);

        std::vector<std::vector<float>> img_pats(ds.n_total), txt_pats(ds.n_total);
        for (int i = 0; i < ds.n_total; ++i) {
            img_pats[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            txt_pats[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        }

        // Build CUT_B mask from B-mediator training images (roles 1, 4, 7)
        std::vector<uint8_t> b_mask(cfg.n_pa, 0);
        for (int r_b : {1, 4, 7}) {
            std::vector<double> mean_b(cfg.n_pa, 0.0);
            for (int idx_b : role_train_idx[r_b]) {
                for (uint32_t n = 0; n < cfg.n_pa; ++n) mean_b[n] += img_pats[idx_b][n];
            }
            for (uint32_t n = 0; n < cfg.n_pa; ++n) {
                if (mean_b[n] / role_train_idx[r_b].size() > 0.12) b_mask[n] = 1;
            }
        }

        Rng tr_rng(seed + 10000);
        for (int ep = 0; ep < 240; ++ep) {
            auto [r_src, r_dst, dst_is_txt] = train_pairs[ep % train_pairs.size()];
            int i_src = role_train_idx[r_src][tr_rng.next_u32() % role_train_idx[r_src].size()];
            int i_dst = role_train_idx[r_dst][tr_rng.next_u32() % role_train_idx[r_dst].size()];
            const auto& pat_dst = dst_is_txt ? txt_pats[i_dst] : img_pats[i_dst];
            for (int t = 0; t < 12; ++t) step_vision_medium(st, pool, &img_pats[i_src], false, false, IdleMode::INTACT_IDLE, tr_rng);
            for (int t = 0; t < 6;  ++t) step_vision_medium(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, tr_rng);
            for (int t = 0; t < 12; ++t) step_vision_medium(st, pool, &pat_dst, false, false, IdleMode::INTACT_IDLE, tr_rng);
            for (int t = 0; t < 70; ++t) step_vision_medium(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, tr_rng);
        }

        EvalResult r_no = evaluate_cross_modal(st, ds, img_pats, txt_pats, b_mask, pool);
        S3VisionState st_int = st, st_pas = st, st_shm = st;
        constexpr int IDLE_STEPS = 1200;
        uint64_t sw0 = st_int.sensory_writes;
        double i_act = 0.0, s_act = 0.0;
        Rng r1(seed + 20000), r2(seed + 20000), r3(seed + 20000);
        for (int t = 0; t < IDLE_STEPS; ++t) {
            i_act += step_vision_medium(st_int, pool, nullptr, false, true, IdleMode::INTACT_IDLE, r1);
            step_vision_medium(st_pas, pool, nullptr, true, false, IdleMode::ELAPSED_PASSIVE, r2);
            s_act += step_vision_medium(st_shm, pool, nullptr, false, true, IdleMode::SHAM_IDLE, r3);
        }
        uint64_t idle_sw = st_int.sensory_writes - sw0;
        total_idle_sw += idle_sw;
        sum_idle_act += i_act / IDLE_STEPS; sum_sham_act += s_act / IDLE_STEPS;

        EvalResult r_int = evaluate_cross_modal(st_int, ds, img_pats, txt_pats, b_mask, pool);
        EvalResult r_pas = evaluate_cross_modal(st_pas, ds, img_pats, txt_pats, b_mask, pool);
        EvalResult r_shm = evaluate_cross_modal(st_shm, ds, img_pats, txt_pats, b_mask, pool);

        S3VisionState st_wt = st_int; st_wt.reset_fast_state();
        EvalResult r_wt = evaluate_cross_modal(st_wt, ds, img_pats, txt_pats, b_mask, pool);

        S3VisionState st_fo = st_int;
        st_fo.pa_rec_w.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_fo.pa_rec_w_cons.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_fo.pa_rec_w_fast.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, 0.0f);
        EvalResult r_fo = evaluate_cross_modal(st_fo, ds, img_pats, txt_pats, b_mask, pool);

        S3VisionState st_sc = st;
        st_sc.pa_rec_w.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_sc.pa_rec_w_cons.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_sc.pa_rec_w_fast.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, 0.0f);
        st_sc.reset_fast_state();
        Rng sc_rng(seed + 30000);
        for (int ep = 0; ep < 240; ++ep) {
            int r1_ = sc_rng.next_u32() % 9, r2_ = sc_rng.next_u32() % 9;
            int i1 = role_train_idx[r1_][sc_rng.next_u32() % role_train_idx[r1_].size()];
            int i2 = role_train_idx[r2_][sc_rng.next_u32() % role_train_idx[r2_].size()];
            const auto& p2 = (sc_rng.next_u32() & 1u) ? txt_pats[i2] : img_pats[i2];
            for (int t = 0; t < 12; ++t) step_vision_medium(st_sc, pool, &img_pats[i1], false, false, IdleMode::INTACT_IDLE, sc_rng);
            for (int t = 0; t < 6;  ++t) step_vision_medium(st_sc, pool, nullptr, false, false, IdleMode::INTACT_IDLE, sc_rng);
            for (int t = 0; t < 12; ++t) step_vision_medium(st_sc, pool, &p2, false, false, IdleMode::INTACT_IDLE, sc_rng);
            for (int t = 0; t < 70; ++t) step_vision_medium(st_sc, pool, nullptr, false, false, IdleMode::INTACT_IDLE, sc_rng);
        }
        for (int t = 0; t < IDLE_STEPS; ++t) step_vision_medium(st_sc, pool, nullptr, false, true, IdleMode::INTACT_IDLE, sc_rng);
        EvalResult r_sc = evaluate_cross_modal(st_sc, ds, img_pats, txt_pats, b_mask, pool);

        auto acc = [](Agg& a, const EvalResult& r) {
            a.h1 += r.one_hop_acc; a.h2 += r.two_hop_acc; a.e2 += r.early_2hop_acc; a.cb2 += r.cutb_2hop_acc;
            a.m1 += r.one_hop_margin; a.m2 += r.two_hop_margin; a.mcb += r.cutb_2hop_margin;
        };
        acc(agg_no, r_no); acc(agg_intact, r_int); acc(agg_passive, r_pas); acc(agg_sham, r_shm);
        acc(agg_wtrans, r_wt); acc(agg_fast, r_fo); acc(agg_scram, r_sc);

        std::cout << "Seed " << seed << ": idle_sw=" << idle_sw
                  << " | NO_IDLE(1h=" << r_no.one_hop_acc << ",2h=" << r_no.two_hop_acc << ",e2=" << r_no.early_2hop_acc << ",cutB=" << r_no.cutb_2hop_acc << ")"
                  << " | INTACT(1h=" << r_int.one_hop_acc << ",2h=" << r_int.two_hop_acc << ",e2=" << r_int.early_2hop_acc << ",cutB=" << r_int.cutb_2hop_acc << ")\n";
    }

    auto pr = [&](const char* name, const Agg& a) {
        std::cout << std::left << std::setw(22) << name
                  << ": 1h=" << std::fixed << std::setprecision(3) << (a.h1 / n_seeds)
                  << " 2h=" << (a.h2 / n_seeds)
                  << " early2h=" << (a.e2 / n_seeds)
                  << " cutB2h=" << (a.cb2 / n_seeds)
                  << " (m_cb=" << std::showpos << std::setprecision(4) << (a.mcb / n_seeds) << std::noshowpos << ")\n";
    };

    std::cout << "\n=== S3 Cross-Modal Vision->Text Summary (n=" << n_seeds << " seeds, 3-way chance=0.333, total_idle_sw=" << total_idle_sw << ") ===\n";
    std::cout << "Mean idle_act=" << (sum_idle_act / n_seeds) << " sham_act=" << (sum_sham_act / n_seeds)
              << " (dose_ratio=" << (sum_sham_act / std::max(1e-9, sum_idle_act)) << ")\n";
    pr("NO_IDLE", agg_no); pr("INTACT_IDLE", agg_intact); pr("ELAPSED_PASSIVE", agg_passive);
    pr("SHAM_IDLE", agg_sham); pr("WEIGHT_TRANSPLANT", agg_wtrans); pr("FAST_STATE_ONLY", agg_fast);
    pr("TEMPORALLY_SCRAMBLED", agg_scram);
    return 0;
}
