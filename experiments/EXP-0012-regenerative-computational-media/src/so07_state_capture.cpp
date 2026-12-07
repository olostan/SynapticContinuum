#include "so06_pool_g.hpp"
#include "so06_s5_medium.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so07_state_capture {

using exp0012::ClipModalDataset;
using exp0012::PersistentPool;
using exp0012::Rng;

struct ContinuumConfig {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 640;

    float sens_gain = 1.90f;
    float kappa_pred = 2.10f;
    float nu_scale = 14.0f;
    float nu_coh_th = 0.36f;
    float nu_coh_span = 0.24f;

    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.035f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 2.40f;
    float tag_th = 0.028f;
    float k_cons = 0.035f;
    float w_budget_fast = 1.10f;
    float w_decay = 0.00005f;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.925f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.14f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.22f;
    float pre_quiet_th = 0.13f;
    float eta_hebb = 0.20f;
    float eta_fast = 8.00f;
    float eta_slow = 3.20f;
    float ltd_rate = 0.018f;

    float fire_th = 0.16f;
    float intra_gain = 0.62f;
    float loc_exc_gain = 1.05f;
    float rec_drive_gain = 2.35f;
    float g_inh = 8.80f;
    float div_norm = 0.65f;
    float fat_gain = 0.42f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    float endo_rebound_gain = 0.44f;
    float endo_noise_gain = 0.28f;
    float h_recov = 0.010f;
    float h_deplete = 0.15f;

    float speak_pre_decay = 0.88f;
    float speak_th = 0.19f;
    float speak_margin = 0.050f;
    float pre_th = 0.19f;
    float pre_margin = 0.040f;
    int speak_refract = 45;
};

struct SilentUtterance {
    uint64_t tick = 0;
    int precursor = -1;
    int consequence = -1;
    float score = 0.0f;
};

struct ContinuumState {
    ContinuumConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t idle_sensory_writes = 0;
    int32_t feat_dim = 1024;

    std::vector<float> W_sens;
    std::vector<float> sa_a, sa_a_n;
    double last_mean_err = 0.0;
    float nu_ema = 0.0f;
    float coh_gate = 1.0f;
    bool last_sens_active = false;

    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> pa_silence_mask;

    std::array<std::vector<float>, 9> img_protos;
    std::array<std::vector<float>, 9> txt_protos;

    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f};
    std::array<bool, 3> hazard_learned{false, false, false};
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;

    // Last step summary scalars (strictly non-semantic global state)
    float last_mean_pa = 0.0f;
    float last_mean_q = 0.0f;
    float last_mean_h = 0.0f;

    void init(const ContinuumConfig& c, const so06::PoolGConfig& pg_cfg, int32_t dim, uint64_t seed) {
        cfg = c;
        feat_dim = dim;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;
        idle_sensory_writes = 0;
        last_mean_err = 0.0;
        nu_ema = 0.0f;
        coh_gate = 1.0f;
        last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f};
        hazard_learned = {false, false, false};
        speak_cooldown = 0;
        utterances.clear();

        W_sens.resize(static_cast<size_t>(c.n_pa) * dim);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float* w = &W_sens[static_cast<size_t>(i) * dim];
            double n2 = 0.0;
            for (int d = 0; d < dim; ++d) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                w[d] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < dim; ++d) w[d] *= inv;
        }
        sa_a.assign(c.n_pa, 0.0f);
        sa_a_n.assign(c.n_pa, 0.0f);

        pa_rec_src.resize(static_cast<size_t>(c.n_pa) * c.k_rec);
        pa_rec_w.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_cons.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_fast.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.0f);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (uint32_t e = 0; e < c.k_rec; ++e) {
                uint32_t j = rng.next_u32() % c.n_pa;
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[static_cast<size_t>(i) * c.k_rec + e] = j;
            }
        }

        pa_a.assign(c.n_pa, 0.0f);
        pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f);
        pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_h.resize(c.n_pa);
        pa_jit.resize(c.n_pa);
        pa_chaos.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_h[i] = rng.uniform_f(0.15f, 0.85f);
            pa_jit[i] = rng.uniform_f(0.93f, 1.07f);
            pa_chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
        }
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
        pa_silence_mask.assign(c.n_pa, 0);

        pg.init(pg_cfg, rng, 4);
    }

    void adapt_sensory_unsupervised(const std::vector<const float*>& feats,
                                    PersistentPool& pool, uint64_t seed, int epochs = 5) {
        if (feats.empty()) return;
        std::vector<uint32_t> order(feats.size());
        std::iota(order.begin(), order.end(), 0u);
        Rng rng(seed ^ 0x51a7c0deULL);
        const float eta = 0.035f;
        const uint32_t top_k = 256;
        std::vector<float> scores(cfg.n_pa);
        std::vector<uint32_t> idx(cfg.n_pa);

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                uint32_t j = rng.randint(i + 1);
                std::swap(order[i], order[j]);
            }
            size_t n_sub = std::min<size_t>(order.size(), 90);
            for (size_t s = 0; s < n_sub; ++s) {
                const float* x = feats[order[s]];
                pool.parallel_for(cfg.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                    for (uint32_t i = lo; i < hi; ++i) {
                        const float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
                        double acc = 0.0;
                        for (int d = 0; d < feat_dim; ++d) acc += static_cast<double>(w[d]) * x[d];
                        scores[i] = static_cast<float>(acc);
                    }
                });
                std::iota(idx.begin(), idx.end(), 0u);
                std::nth_element(idx.begin(), idx.begin() + top_k, idx.end(),
                                 [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
                for (uint32_t r = 0; r < top_k; ++r) {
                    uint32_t i = idx[r];
                    float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
                    double n2 = 0.0;
                    for (int d = 0; d < feat_dim; ++d) {
                        w[d] += eta * x[d];
                        n2 += static_cast<double>(w[d]) * w[d];
                    }
                    float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                    for (int d = 0; d < feat_dim; ++d) w[d] *= inv;
                }
            }
        }
    }

    std::vector<float> encode_sensory_kwta(const float* x, float* out_match = nullptr) const {
        std::vector<float> raw(cfg.n_pa, 0.0f);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            const float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
            double acc = 0.0;
            for (int d = 0; d < feat_dim; ++d) acc += static_cast<double>(w[d]) * x[d];
            raw[i] = static_cast<float>(acc);
        }
        std::vector<uint32_t> order(cfg.n_pa);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + cfg.kwta_k, order.end(),
                         [&](uint32_t a, uint32_t b) { return raw[a] > raw[b]; });
        float kth = raw[order[cfg.kwta_k]];
        if (out_match) {
            double top_sum = 0.0;
            for (uint32_t r = 0; r < cfg.kwta_k; ++r) top_sum += raw[order[r]];
            *out_match = static_cast<float>(top_sum / cfg.kwta_k);
        }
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

    void build_role_protos(const ClipModalDataset& ds) {
        for (int r = 0; r < 9; ++r) {
            std::vector<float> mean_img(feat_dim, 0.0f), mean_txt(feat_dim, 0.0f);
            int cnt = 0;
            for (int i = 0; i < ds.n_total; ++i) {
                if (ds.is_train[i] == 1 && ds.role_ids[i] == r) {
                    const float* im = &ds.img_embs[static_cast<size_t>(i) * feat_dim];
                    const float* tx = &ds.txt_embs[static_cast<size_t>(i) * feat_dim];
                    for (int d = 0; d < feat_dim; ++d) {
                        mean_img[d] += im[d];
                        mean_txt[d] += tx[d];
                    }
                    cnt++;
                }
            }
            if (cnt > 0) {
                for (int d = 0; d < feat_dim; ++d) {
                    mean_img[d] /= cnt;
                    mean_txt[d] /= cnt;
                }
            }
            img_protos[r] = encode_sensory_kwta(mean_img.data());
            txt_protos[r] = encode_sensory_kwta(mean_txt.data());
        }
    }

    float cosine_pa(const std::vector<float>& proto) const {
        double dot = 0.0, na = 0.0, np = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float a = pa_a[i], p = proto[i];
            dot += static_cast<double>(a) * p;
            na += static_cast<double>(a) * a;
            np += static_cast<double>(p) * p;
        }
        return (na > 1e-12 && np > 1e-12) ? static_cast<float>(dot / std::sqrt(na * np)) : 0.0f;
    }

    bool step(PersistentPool& pool, const std::vector<float>* sens_pat, float sens_match,
              bool is_idle_window, bool allow_speak) {
        const ContinuumConfig& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) {
            sensory_writes++;
            if (is_idle_window) idle_sensory_writes++;
        }

        double err_sum = 0.0;
        if (has_sens) {
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float pred = std::min(1.0f, 0.45f * sa_a[i] + 0.55f * pa_a[i]);
                float target = (*sens_pat)[i];
                err_sum += std::abs(target - pred);
                sa_a_n[i] = std::max(0.0f, std::min(1.5f, 0.35f * sa_a[i] + 0.65f * target));
            }
            sa_a.swap(sa_a_n);
            last_mean_err = err_sum / c.n_pa;
            float nu = std::min(1.0f, static_cast<float>(last_mean_err * c.nu_scale));
            nu_ema = 0.85f * nu_ema + 0.15f * nu;
            float coh = std::max(0.0f, std::min(1.0f, (sens_match - 0.10f) / 0.30f));
            float pred_ok = std::max(0.0f, std::min(1.0f, 1.0f - (nu_ema - c.nu_coh_th) / c.nu_coh_span));
            coh_gate = std::max(0.08f, std::min(1.0f, 0.15f + 0.85f * coh * pred_ok));
        } else {
            for (uint32_t i = 0; i < c.n_pa; ++i) sa_a[i] *= 0.82f;
            last_mean_err *= 0.82;
            nu_ema *= 0.96f;
            coh_gate = 0.90f * coh_gate + 0.10f * 1.0f;
        }
        last_sens_active = has_sens;

        double mean_a_sum = 0.0, mean_q_sum = 0.0, mean_h_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            mean_a_sum += pa_a[i];
            mean_q_sum += pa_q[i];
            mean_h_sum += pa_h[i];
        }
        float mean_pa = static_cast<float>(mean_a_sum / c.n_pa);
        last_mean_pa = mean_pa;
        last_mean_q = static_cast<float>(mean_q_sum / c.n_pa);
        last_mean_h = static_cast<float>(mean_h_sum / c.n_pa);

        float global_sens = has_sens ? std::max(0.05f, coh_gate) : 0.0f;
        float calm_gate = std::max(0.0f, 1.0f - mean_pa / 0.10f);
        float sens_supp = std::exp(-28.0f * global_sens);
        float endo_gate = calm_gate * sens_supp;

        static constexpr float kKern[5][5] = {
            {0.00f, 0.02f, 0.04f, 0.02f, 0.00f},
            {0.02f, 0.06f, 0.10f, 0.06f, 0.02f},
            {0.04f, 0.10f, 0.16f, 0.10f, 0.04f},
            {0.02f, 0.06f, 0.10f, 0.06f, 0.02f},
            {0.00f, 0.02f, 0.04f, 0.02f, 0.00f}
        };

        std::atomic<bool> ok{true};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
            const size_t base = static_cast<size_t>(i) * c.k_rec;
            float intra_a = 0.0f;
            float rec_drive = 0.0f;
            for (uint32_t e = 0; e < c.k_rec; ++e) {
                uint32_t j = pa_rec_src[base + e];
                float w = pa_rec_w[base + e];
                float w_cons = pa_rec_w_cons[base + e];
                float w_fast = pa_rec_w_fast[base + e];
                intra_a += w * (pa_xstp[j] * pa_a[j]);
                rec_drive += (w_cons + w_fast) * (pa_xstp[j] * pa_a[j]);
            }

            uint32_t x = i % c.w_pa;
            uint32_t y = i / c.w_pa;
            float loc_exc = 0.0f, h_nbr_sum = 0.0f;
            for (int dy = -2; dy <= 2; ++dy) {
                int yy = (static_cast<int>(y) + dy + static_cast<int>(c.h_pa)) % static_cast<int>(c.h_pa);
                for (int dx = -2; dx <= 2; ++dx) {
                    int xx = (static_cast<int>(x) + dx + static_cast<int>(c.w_pa)) % static_cast<int>(c.w_pa);
                    uint32_t nb = static_cast<uint32_t>(yy) * c.w_pa + static_cast<uint32_t>(xx);
                    loc_exc += kKern[dy + 2][dx + 2] * pa_xstp[nb] * pa_a[nb];
                    if (std::abs(dx) + std::abs(dy) == 1) h_nbr_sum += pa_h[nb];
                }
            }
            float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

            uint32_t cs = pa_chaos[i] * 747796405u + 2891336453u;
            cs = ((cs >> ((cs >> 28u) + 4u)) ^ cs) * 277803737u;
            cs = (cs >> 22u) ^ cs;
            pa_chaos[i] = cs;
            float u01 = static_cast<float>((cs & 0x00FFFFFFu)) / 16777216.0f;

            float s_in = has_sens ? (c.sens_gain * coh_gate * sa_a[i]) : 0.0f;
            float r_in = c.intra_gain * intra_a + c.loc_exc_gain * loc_exc + c.rec_drive_gain * rec_drive;
            float endo_drive = endo_gate * (c.endo_rebound_gain * h_loc * (0.65f + 0.35f * u01)
                                            + c.endo_noise_gain * pa_jit[i] * u01);

            float u = pa_a[i], fat_q = pa_q[i];
            float drive = s_in + r_in + endo_drive - c.g_inh * mean_pa - c.fat_gain * fat_q;
            float act = std::max(0.0f, drive - c.fire_th);
            act = act / (1.0f + c.div_norm * act);
            float un = std::min(1.5f, 0.55f * u + 0.45f * act);

            float qn = std::max(0.0f, std::min(1.5f, (1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, un - c.fat_th)));
            float xstp_n = std::max(0.25f, std::min(1.0f, pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * pa_xstp[i] * un));
            float hn = std::max(0.05f, std::min(1.0f, pa_h[i] + c.h_recov * (1.0f - pa_h[i]) - c.h_deplete * un));

            float e_act = std::max(0.0f, un - c.e_act_th);
            float efast_n = std::min(2.0f, c.e_fast_decay * pa_efast[i] + c.e_fast_rate * e_act);
            float eslow_n = std::min(2.0f, c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * e_act);

            if (!std::isfinite(un) || !std::isfinite(qn) || !std::isfinite(hn)) {
                ok.store(false, std::memory_order_relaxed);
                un = 0.0f; qn = 0.0f; hn = 0.5f;
            }
            pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn;
            pa_efast_n[i] = efast_n; pa_eslow_n[i] = eslow_n; pa_xstp_n[i] = xstp_n;

            float post_exc = std::max(0.0f, un - c.post_plast_th);
            float lr_gate = has_sens ? coh_gate : 1.0f;
            double sum_w = 0.0, sum_cons = 0.0;
            for (uint32_t e = 0; e < c.k_rec; ++e) {
                uint32_t j = pa_rec_src[base + e];
                float w = pa_rec_w[base + e];
                float w_cons = pa_rec_w_cons[base + e];
                float w_fast = pa_rec_w_fast[base + e];

                float dwf = 0.0f;
                if (post_exc > 0.0f) {
                    if (pa_a[j] >= c.pre_quiet_th) {
                        dwf += c.eta_hebb * std::max(0.0f, pa_a[j] - c.pre_quiet_th) * post_exc * std::max(0.0f, c.w_max_hebb - w);
                    }
                    if (pa_efast[j] > 0.01f) {
                        dwf += c.eta_fast * pa_efast[j] * post_exc * std::max(0.0f, c.w_max - w_fast);
                    }
                    if (pa_eslow[j] > c.e_slow_floor) {
                        dwf += c.eta_slow * (pa_eslow[j] - c.e_slow_floor) * post_exc * std::max(0.0f, c.w_max - w_fast);
                    }
                }
                if (pa_a[j] > 0.25f && un < 0.04f) {
                    dwf -= c.ltd_rate * pa_a[j] * w_fast;
                }
                float nw = std::max(0.0f, std::min(c.w_max_hebb, w + lr_gate * dwf - c.w_decay * w));
                float nfast = std::max(0.0f, std::min(c.w_max, w_fast + lr_gate * dwf));
                float ncons = w_cons;
                if (nfast > c.tag_th && sum_cons < c.w_cons_cap_sum) {
                    float dcons = c.k_cons * (nfast - c.tag_th) * std::max(0.0f, c.w_max_cons - ncons);
                    ncons = std::min(c.w_max_cons, ncons + dcons);
                }
                pa_rec_w[base + e] = nw;
                pa_rec_w_fast[base + e] = nfast;
                pa_rec_w_cons[base + e] = ncons;
                sum_w += nfast;
                sum_cons += ncons;
            }
            if (sum_w > c.w_budget_fast) {
                float sc = static_cast<float>(c.w_budget_fast / sum_w);
                for (uint32_t e = 0; e < c.k_rec; ++e) pa_rec_w_fast[base + e] *= sc;
            }
            }
        });

        pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        step_count++;

        if (allow_speak && is_idle_window && !has_sens && !last_sens_active && mean_pa < 0.08f) {
            std::array<float, 3> a_cos = {
                cosine_pa(img_protos[0]),
                cosine_pa(img_protos[3]),
                cosine_pa(img_protos[6])
            };
            for (int m = 0; m < 3; ++m) {
                pre_trace[m] = std::max(c.speak_pre_decay * pre_trace[m], a_cos[m]);
            }
            if (speak_cooldown > 0) {
                speak_cooldown--;
            } else {
                std::array<float, 3> c_cos = {
                    cosine_pa(txt_protos[2]),
                    cosine_pa(txt_protos[5]),
                    cosine_pa(txt_protos[8])
                };
                int best_c = -1;
                float best_cv = -1.0f, second_cv = -1.0f;
                for (int k = 0; k < 3; ++k) {
                    if (c_cos[k] > best_cv) { second_cv = best_cv; best_cv = c_cos[k]; best_c = k; }
                    else if (c_cos[k] > second_cv) { second_cv = c_cos[k]; }
                }
                if (best_c >= 0 && best_c < 2 && hazard_learned[best_c] &&
                    best_cv > c.speak_th && (best_cv - second_cv) > c.speak_margin) {
                    int best_a = 0;
                    float best_av = -1.0f, second_av = -1.0f;
                    for (int m = 0; m < 3; ++m) {
                        if (pre_trace[m] > best_av) { second_av = best_av; best_av = pre_trace[m]; best_a = m; }
                        else if (pre_trace[m] > second_av) { second_av = pre_trace[m]; }
                    }
                    if (best_av > c.pre_th && (best_av - second_av) > c.pre_margin) {
                        utterances.push_back({step_count, best_a, best_c, best_cv});
                        speak_cooldown = c.speak_refract;
                        pre_trace = {0.0f, 0.0f, 0.0f};
                    }
                }
            }
        }

        return ok.load(std::memory_order_relaxed);
    }
};

struct WorldEvent {
    int item_idx = -1;
    int role_id = -1;
    bool is_text = false;
};

struct ContinuousWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    bool p2_active = false;
    bool routine_only = false;
    std::array<std::vector<int>, 9> role_tr;
    std::vector<std::vector<float>> tv_vecs;
    std::array<int, 3> cur_idx{0, 0, 0};
    std::array<int, 3> cur_sub_type{0, 0, 0};

    void init(const ClipModalDataset& ds, Rng& wr, bool routine_mode) {
        routine_only = routine_mode;
        for (int r = 0; r < 9; ++r) role_tr[r].clear();
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1) role_tr[ds.role_ids[i]].push_back(i);
        }
        tv_vecs.resize(32);
        for (int k = 0; k < 32; ++k) {
            tv_vecs[k].assign(ds.dim * 2, 0.0f);
            double n2 = 0.0;
            for (int d = 0; d < ds.dim * 2; ++d) {
                float v = wr.uniform_f(-1.0f, 1.0f);
                tv_vecs[k][d] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < ds.dim * 2; ++d) tv_vecs[k][d] *= inv;
        }
    }

    const float* step(const ClipModalDataset& ds, int port, Rng& wr, WorldEvent& ev) {
        ev = {-1, -1, false};
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port];
        phase[port] = (ph + 1) % 24;

        if (ph == 0) {
            if (port == 0) cur_idx[0] = role_tr[6][wr.randint(role_tr[6].size())];
            else if (port == 1) cur_idx[1] = wr.randint(1000000);
            else cur_idx[2] = wr.randint(32);
        }

        if (port == 2) {
            if (ph == 12) cur_idx[2] = wr.randint(32);
            ev = {cur_idx[2], -1, false};
            return tv_vecs[cur_idx[2]].data();
        }

        if (port == 0) {
            if (ph < 8) {
                int idx = role_tr[6][cur_idx[0] % role_tr[6].size()];
                ev = {idx, 6, false};
                return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            if (ph < 16) {
                int idx = role_tr[7][cur_idx[0] % role_tr[7].size()];
                ev = {idx, 7, false};
                return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            int idx = role_tr[8][cur_idx[0] % role_tr[8].size()];
            ev = {idx, 8, true};
            return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        }

        if (routine_only) {
            if (ph < 8) {
                int idx = role_tr[6][cur_idx[1] % role_tr[6].size()];
                ev = {idx, 6, false};
                return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            if (ph < 16) {
                int idx = role_tr[7][cur_idx[1] % role_tr[7].size()];
                ev = {idx, 7, false};
                return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            int idx = role_tr[8][cur_idx[1] % role_tr[8].size()];
            ev = {idx, 8, true};
            return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        }

        if (!p2_active) {
            bool use_c2 = (cur_idx[1] % 2 == 1);
            cur_sub_type[1] = use_c2 ? 1 : 0;
            int r_b = use_c2 ? 4 : 1;
            int r_c = use_c2 ? 5 : 2;
            if (ph < 8) {
                int idx = role_tr[r_b][cur_idx[1] % role_tr[r_b].size()];
                ev = {idx, r_b, false};
                return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            if (ph < 16) {
                int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()];
                ev = {idx, r_c, false};
                return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()];
            ev = {idx, r_c, true};
            return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        } else {
            bool use_a2 = (cur_idx[1] % 3 == 2);
            cur_sub_type[1] = use_a2 ? 3 : 2;
            if (!use_a2) {
                if (ph < 10) {
                    int idx = role_tr[0][cur_idx[1] % role_tr[0].size()];
                    ev = {idx, 0, false};
                    return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
                }
                if (ph < 20) {
                    int idx = role_tr[1][cur_idx[1] % role_tr[1].size()];
                    ev = {idx, 1, false};
                    return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
                }
                return nullptr;
            } else {
                if (ph < 10) {
                    int idx = role_tr[3][cur_idx[1] % role_tr[3].size()];
                    ev = {idx, 3, false};
                    return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
                }
                return nullptr;
            }
        }
    }
};

// 16 x 8 = 128 spatial regions on 128 x 64 L_assoc torus (each 8 x 8 = 64 neurons)
static std::array<float, 128> pool_regions(const ContinuumState& st) {
    std::array<float, 128> reg{};
    for (uint32_t y = 0; y < st.cfg.h_pa; ++y) {
        uint32_t ry = y / 8; // 0..7
        for (uint32_t x = 0; x < st.cfg.w_pa; ++x) {
            uint32_t rx = x / 8; // 0..15
            reg[ry * 16 + rx] += st.pa_a[y * st.cfg.w_pa + x];
        }
    }
    for (float& v : reg) v /= 64.0f;
    return reg;
}

static std::vector<float> make_temporal_feature(const std::deque<std::array<float, 128>>& hist,
                                                const ContinuumState& st) {
    // 4 temporal windows ending at t: [t-2..t], [t-8..t-3], [t-15..t-9], [t-23..t-16]
    // plus 5 global scalars: mean_pa, mean_q, mean_h, coh_gate, nu_ema -> 517 dims
    std::vector<float> feat(517, 0.0f);
    const int n = static_cast<int>(hist.size());
    auto avg_win = [&](int back_start, int back_end, int out_offset) {
        int cnt = 0;
        for (int b = back_start; b <= back_end; ++b) {
            int idx = n - 1 - b;
            if (idx >= 0 && idx < n) {
                for (int r = 0; r < 128; ++r) feat[out_offset + r] += hist[idx][r];
                cnt++;
            }
        }
        if (cnt > 0) {
            for (int r = 0; r < 128; ++r) feat[out_offset + r] /= static_cast<float>(cnt);
        }
    };
    avg_win(0, 2, 0);
    avg_win(3, 8, 128);
    avg_win(9, 15, 256);
    avg_win(16, 23, 384);
    feat[512] = st.last_mean_pa;
    feat[513] = st.last_mean_q;
    feat[514] = st.last_mean_h;
    feat[515] = st.coh_gate;
    feat[516] = st.nu_ema;
    return feat;
}

struct CapturedSample {
    uint64_t seed;
    uint64_t tick;
    std::string arm;        // INTACT or ROUTINE_QUIET
    std::string phase;      // ACQ_P1, ACQ_P2, SILENCE
    std::string event_type; // B1_C1, B2_C2, A1_B1, A2, ROUTINE, NOISY_TV, REST, SILENT_UTTER, SILENT_QUIET
    std::string precursor;  // A1, A2, A3, B1, B2, NONE
    std::string consequence;// C1, C2, C3, B1, B2, NONE
    bool is_alert;
    float sc_score;
    std::vector<float> feat; // 517 floats
};

static void run_capture_seed(const ClipModalDataset& ds, PersistentPool& pool, uint64_t seed,
                             bool routine_mode, std::vector<CapturedSample>& out_samples,
                             bool run_async_check) {
    const int T_P1 = 2100;
    const int T_P2 = 2100;
    const int T_SILENT = 1200;

    ContinuumConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 16.0f;
    pg_cfg.I_rest = 0.18f;
    pg_cfg.w_hab = 0.70f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 2.80f;

    ContinuumState st;
    st.init(cfg, pg_cfg, ds.dim * 2, seed);

    std::vector<const float*> train_feats;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) {
            train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        }
    }
    st.adapt_sensory_unsupervised(train_feats, pool, seed, 5);
    st.build_role_protos(ds);

    Rng wr(seed ^ 0x9988776655443322ULL);
    Rng ar(seed ^ 0x123456789abcdef0ULL);
    ContinuousWorld world;
    world.init(ds, wr, routine_mode);

    std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
    std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
    for (int i = 0; i < ds.n_total; ++i) {
        enc_img[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
        enc_txt[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
    }
    for (int k = 0; k < 32; ++k) {
        enc_tv[k] = st.encode_sensory_kwta(world.tv_vecs[k].data(), &match_tv[k]);
    }

    std::deque<std::array<float, 128>> hist;
    const std::string arm_name = routine_mode ? "ROUTINE_QUIET" : "INTACT";

    for (int t = 0; t < T_P1 + T_P2; ++t) {
        if (t == T_P1) world.p2_active = true;
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
        const bool is_rest = (chosen == 3);
        WorldEvent ev;
        uint32_t pre_ph = (chosen >= 0 && chosen < 3) ? world.phase[chosen] : 0;
        const float* raw_feat = is_rest ? nullptr : world.step(ds, chosen, wr, ev);
        if (ev.is_text && (ev.role_id == 2 || ev.role_id == 5)) {
            st.hazard_learned[ev.role_id == 2 ? 0 : 1] = true;
        }

        const std::vector<float>* pat_ptr = nullptr;
        float s_match = 0.35f;
        if (raw_feat != nullptr && ev.item_idx >= 0) {
            if (ev.role_id < 0) { pat_ptr = &enc_tv[ev.item_idx]; s_match = match_tv[ev.item_idx]; }
            else if (ev.is_text) { pat_ptr = &enc_txt[ev.item_idx]; s_match = match_txt[ev.item_idx]; }
            else { pat_ptr = &enc_img[ev.item_idx]; s_match = match_img[ev.item_idx]; }
        }
        st.step(pool, pat_ptr, s_match, false, false);
        hist.push_back(pool_regions(st));
        if (hist.size() > 24) hist.pop_front();

        if (!routine_mode && t >= 24) {
            if (chosen == 1 && !world.p2_active && (pre_ph == 21 || pre_ph == 22 || pre_ph == 23)) {
                bool is_c2 = (world.cur_sub_type[1] == 1);
                out_samples.push_back({
                    seed, st.step_count, arm_name, "ACQ_P1",
                    is_c2 ? "B2_C2" : "B1_C1",
                    is_c2 ? "B2" : "B1",
                    is_c2 ? "C2" : "C1",
                    true, 1.0f, make_temporal_feature(hist, st)
                });
            } else if (chosen == 1 && world.p2_active) {
                if (world.cur_sub_type[1] == 2 && (pre_ph == 17 || pre_ph == 18 || pre_ph == 19)) {
                    out_samples.push_back({
                        seed, st.step_count, arm_name, "ACQ_P2",
                        "A1_B1", "A1", "B1",
                        true, 1.0f, make_temporal_feature(hist, st)
                    });
                } else if (world.cur_sub_type[1] == 3 && (pre_ph == 7 || pre_ph == 8 || pre_ph == 9)) {
                    out_samples.push_back({
                        seed, st.step_count, arm_name, "ACQ_P2",
                        "A2", "A2", "NONE",
                        true, 1.0f, make_temporal_feature(hist, st)
                    });
                }
            } else if (chosen == 0 && (pre_ph == 22 || pre_ph == 23) && (t % 48 < 24)) {
                out_samples.push_back({
                    seed, st.step_count, arm_name, world.p2_active ? "ACQ_P2" : "ACQ_P1",
                    "ROUTINE", "A3", "C3",
                    false, 0.0f, make_temporal_feature(hist, st)
                });
            } else if (chosen == 2 && (t % 48 == 23)) {
                out_samples.push_back({
                    seed, st.step_count, arm_name, world.p2_active ? "ACQ_P2" : "ACQ_P1",
                    "NOISY_TV", "NONE", "NONE",
                    false, 0.0f, make_temporal_feature(hist, st)
                });
            } else if (is_rest && (t % 48 == 47)) {
                out_samples.push_back({
                    seed, st.step_count, arm_name, world.p2_active ? "ACQ_P2" : "ACQ_P1",
                    "REST", "NONE", "NONE",
                    false, 0.0f, make_temporal_feature(hist, st)
                });
            }
        }
    }

    size_t prev_utts = st.utterances.size();
    uint64_t last_utt_tick = 0;
    for (int t = 0; t < T_SILENT; ++t) {
        st.step(pool, nullptr, 0.0f, true, true);
        hist.push_back(pool_regions(st));
        if (hist.size() > 24) hist.pop_front();

        if (st.utterances.size() > prev_utts) {
            const auto& u = st.utterances.back();
            prev_utts = st.utterances.size();
            last_utt_tick = st.step_count;
            std::string p_str = (u.precursor == 0) ? "A1" : ((u.precursor == 1) ? "A2" : "A3");
            std::string c_str = (u.consequence == 0) ? "C1" : ((u.consequence == 1) ? "C2" : "C3");
            out_samples.push_back({
                seed, st.step_count, arm_name, "SILENCE",
                "SILENT_UTTER", p_str, c_str,
                true, u.score, make_temporal_feature(hist, st)
            });
        } else if ((t % 150 == 75) && (st.step_count - last_utt_tick > 30) && st.last_mean_pa < 0.06f) {
            out_samples.push_back({
                seed, st.step_count, arm_name, "SILENCE",
                "SILENT_QUIET", "NONE", "NONE",
                false, 0.0f, make_temporal_feature(hist, st)
            });
        }
    }

    // Optional asynchronous ticking verification: continuum continues stepping in background
    // while decoder work runs concurrently (non-blocking, zero state freeze, sensory_writes unchanged)
    if (run_async_check && !routine_mode) {
        uint64_t sw_before = st.sensory_writes;
        uint64_t step_before = st.step_count;
        std::atomic<bool> stop_bg{false};
        std::atomic<bool> bg_finite{true};
        std::thread bg_thread([&]() {
            while (!stop_bg.load(std::memory_order_relaxed)) {
                bool ok = st.step(pool, nullptr, 0.0f, true, true);
                if (!ok) bg_finite.store(false, std::memory_order_relaxed);
            }
        });
        // Simulate 30ms decoder inference latency while continuum ticks asynchronously
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        uint64_t step_mid = st.step_count;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        stop_bg.store(true, std::memory_order_relaxed);
        bg_thread.join();
        uint64_t step_after = st.step_count;
        std::printf("  [async_tick_verify seed=%llu] step_before=%llu step_mid=%llu step_after=%llu sw_delta=%llu finite=%d\n",
                    (unsigned long long)seed,
                    (unsigned long long)step_before,
                    (unsigned long long)step_mid,
                    (unsigned long long)step_after,
                    (unsigned long long)(st.sensory_writes - sw_before),
                    bg_finite.load() ? 1 : 0);
    }
}

} // namespace so07_state_capture

int main(int argc, char** argv) {
    using namespace so07_state_capture;
    std::string out_json = "/Users/olostan/.cache/synaptic-continuum/SO07/so07-20261207/latent_express/c1_states_discovery.json";
    bool holdout_mode = false;
    std::string seeds_arg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--holdout") holdout_mode = true;
        else if (a == "--seeds" && i + 1 < argc) seeds_arg = argv[++i];
    }

    const char* home = std::getenv("HOME");
    std::string base_cache = std::string(home ? home : "/tmp") + "/.cache/synaptic-continuum/SO06";
    ClipModalDataset ds;
    if (!ds.load(base_cache + "/s3_vision_cache")) {
        std::fprintf(stderr, "Failed to load CLIP cache from %s/s3_vision_cache\n", base_cache.c_str());
        return 1;
    }

    PersistentPool pool(8);
    std::vector<uint64_t> seeds;
    if (!seeds_arg.empty()) {
        auto dotpos = seeds_arg.find("..");
        if (dotpos != std::string::npos) {
            uint64_t lo = std::stoull(seeds_arg.substr(0, dotpos));
            uint64_t hi = std::stoull(seeds_arg.substr(dotpos + 2));
            for (uint64_t s = lo; s <= hi; ++s) seeds.push_back(s);
        } else {
            seeds.push_back(std::stoull(seeds_arg));
        }
    } else if (holdout_mode) {
        seeds = {107001ULL, 107002ULL, 107003ULL, 107004ULL, 107005ULL, 107006ULL, 107007ULL, 107008ULL};
    } else {
        seeds = {17001ULL, 17002ULL, 17003ULL, 17004ULL};
    }
    std::vector<CapturedSample> samples;

    auto t0 = std::chrono::steady_clock::now();
    for (size_t si = 0; si < seeds.size(); ++si) {
        uint64_t s = seeds[si];
        size_t before = samples.size();
        run_capture_seed(ds, pool, s, false, samples, si == 0);
        run_capture_seed(ds, pool, s, true, samples, false);
        std::printf("seed=%llu captured %zu samples\n", (unsigned long long)s, samples.size() - before);
    }

    std::filesystem::create_directories(std::filesystem::path(out_json).parent_path());
    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(5);
    ofs << "{\n  \"source_model\": \"CONTINUUM-1\",\n  \"feat_dim\": 517,\n  \"samples\": [\n";
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        ofs << "    {\"seed\": " << s.seed
            << ", \"tick\": " << s.tick
            << ", \"arm\": \"" << s.arm << "\""
            << ", \"phase\": \"" << s.phase << "\""
            << ", \"event_type\": \"" << s.event_type << "\""
            << ", \"precursor\": \"" << s.precursor << "\""
            << ", \"consequence\": \"" << s.consequence << "\""
            << ", \"is_alert\": " << (s.is_alert ? "true" : "false")
            << ", \"sc_score\": " << s.sc_score
            << ", \"feat\": [";
        for (size_t d = 0; d < s.feat.size(); ++d) {
            ofs << s.feat[d] << (d + 1 < s.feat.size() ? "," : "");
        }
        ofs << "]}" << (i + 1 < samples.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Wrote %zu samples to %s in %.2f s\n", samples.size(), out_json.c_str(), wall_s);
    return 0;
}
