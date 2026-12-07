#include "common.hpp"
#include "so03_pool.hpp"
#include "so06_pool_g.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S3 — Hardened Holdout & Discovery Runner
// Covers all three S3 / G3 suites with per-root JSON export, idle_sw == 0
// serialization, and full-state finite audit:
//   Suite S3-A: Real-Text Temporal Event 1-hop & 2-hop (bge-small / minilm-l6)
//   Suite S3-B: Cross-Modal Vision->Text (CLIP ViT-B/32, separate [img,0]/[0,txt])
//   Suite S3-C: Cross-Modal Vision+Text -> Endogenous Pool_G Decision Bridge
// Supports --perm-rev (2nd independent cross-domain chain) and --test-noise.
// ============================================================================

struct S3Config {
    uint32_t w_pa = 128, h_pa = 64, n_pa = 8192;
    uint32_t k_rec = 256, kwta_k = 640;
    float sens_gain = 1.85f, w_init = 0.001f, w_max = 0.25f, w_max_hebb = 0.020f;
    float w_cons_max = 0.12f, w_cons_budget = 2.40f, w_fast_budget = 1.00f;
    float tag_th = 0.032f, k_cons = 0.025f, w_fast_decay = 0.0001f;
    float e_act_th = 0.14f, e_fast_decay = 0.920f, e_fast_rate = 0.35f;
    float e_slow_decay = 0.965f, e_slow_rate = 0.12f, e_slow_floor = 0.10f;
    float post_plast_th = 0.22f, pre_quiet_th = 0.14f;
    float eta_fast = 8.50f, eta_slow = 1.60f, ltd_rate = 0.012f;
    float fire_th = 0.16f, intra_gain = 0.55f, loc_exc_gain = 0.70f;
    float rec_drive_gain = 2.40f, g_inh = 7.20f, div_norm = 0.65f;
    float fat_gain = 0.40f, fat_rate = 0.06f, fat_recov = 0.015f, fat_th = 0.12f;
    float stp_u = 0.14f, stp_recov = 0.012f;
    float endo_noise_amp = 0.06f, endo_rebound_gain = 0.30f;
    float h_recov = 0.006f, h_deplete = 0.12f;
};

enum class IdleMode { INTACT_IDLE = 0, ELAPSED_PASSIVE, SHAM_IDLE };

struct S3State {
    S3Config cfg;
    int32_t feat_dim = 0;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    double last_mean_err = 0.0;

    std::vector<float> W_sens;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;

    void init(const S3Config& c, int32_t dim, uint64_t seed) {
        cfg = c; feat_dim = dim; step_count = 0; sensory_writes = 0; last_mean_err = 0.0;
        Rng rng(seed);
        W_sens.resize(static_cast<size_t>(c.n_pa) * dim);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float* w = &W_sens[static_cast<size_t>(i) * dim];
            double n2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) { float v = rng.uniform_f(-1.0f, 1.0f); w[d] = v; n2 += v * v; }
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

    void reset_fast_state() {
        pa_a.assign(cfg.n_pa, 0.0f); pa_q.assign(cfg.n_pa, 0.0f);
        pa_efast.assign(cfg.n_pa, 0.0f); pa_eslow.assign(cfg.n_pa, 0.0f);
        pa_xstp.assign(cfg.n_pa, 1.0f); pa_h.assign(cfg.n_pa, 0.5f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
        last_mean_err = 0.0;
    }

    void zero_weights() {
        pa_rec_w.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        pa_rec_w_cons.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        pa_rec_w_fast.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, 0.0f);
    }

    bool finite_audit() const {
        auto chk = [](const std::vector<float>& v) {
            for (float x : v) if (!std::isfinite(x)) return false;
            return true;
        };
        return chk(pa_a) && chk(pa_q) && chk(pa_efast) && chk(pa_eslow) &&
               chk(pa_xstp) && chk(pa_h) && chk(pa_rec_w) && chk(pa_rec_w_cons) &&
               chk(pa_rec_w_fast) && chk(W_sens) && std::isfinite(last_mean_err);
    }

    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats, PersistentPool& pool, uint64_t seed, int epochs = 6) {
        Rng rng(seed + 777);
        std::vector<int> order(train_feats.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> dots(cfg.n_pa);
        std::vector<uint32_t> idx(cfg.n_pa);
        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[rng.next_u32() % (i + 1)]);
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
                        for (int32_t k = 0; k < feat_dim; ++k) { w[k] += lr * x[k]; n2 += w[k] * w[k]; }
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
        for (float v : pat) norm2 += v * v;
        float inv = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        float scale = inv * std::sqrt(static_cast<float>(cfg.kwta_k)) * 0.75f;
        for (float& v : pat) v *= scale;
        return pat;
    }
};

inline float step_s3(S3State& st, PersistentPool& pool,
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

    std::atomic<uint64_t> active_sum_q{0}, err_sum_q{0};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_act = 0.0, l_err = 0.0;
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
            float pred = c.rec_drive_gain * rec;
            if (sens_pat != nullptr && (*sens_pat)[i] > 0.1f) {
                l_err += std::max(0.0f, (*sens_pat)[i] - pred);
            }

            float endo = 0.0f;
            if (endogenous_drive) {
                float h4 = st.pa_h[i] * st.pa_h[i]; h4 = h4 * h4;
                endo = endo_noise[i] + c.endo_rebound_gain * h4;
            }

            float exc = sens + c.intra_gain * intra + c.loc_exc_gain * loc5 + pred + endo + st.pa_jit[i];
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
                        if (pre_a > c.e_act_th && wtot < c.w_max_hebb) df += c.eta_fast * 0.01f * pre_a * post * (c.w_max_hebb - wtot);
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
        err_sum_q.fetch_add(static_cast<uint64_t>(l_err * 1e4), std::memory_order_relaxed);
    });

    st.pa_a.swap(st.pa_a_n); st.pa_q.swap(st.pa_q_n); st.pa_xstp.swap(st.pa_xstp_n);
    st.pa_h.swap(st.pa_h_n); st.pa_efast.swap(st.pa_efast_n); st.pa_eslow.swap(st.pa_eslow_n);
    st.step_count++;
    st.last_mean_err = static_cast<double>(err_sum_q.load(std::memory_order_relaxed)) * 1e-4 / c.kwta_k;
    return static_cast<float>(static_cast<double>(active_sum_q.load(std::memory_order_relaxed)) * 1e-4 / N);
}

inline double cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

inline void add_test_noise(std::vector<float>& vec, int32_t offset, int32_t len, float sigma, Rng& rng) {
    if (sigma <= 0.0f) return;
    double n2 = 0.0;
    for (int32_t d = 0; d < len; ++d) {
        // Box-Muller approx via sum of 6 uniforms
        float s = 0.0f;
        for (int k = 0; k < 6; ++k) s += rng.uniform_f(-1.0f, 1.0f);
        vec[offset + d] += sigma * (s * 0.7071f);
        n2 += vec[offset + d] * vec[offset + d];
    }
    float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
    for (int32_t d = 0; d < len; ++d) vec[offset + d] *= inv;
}

struct ArmMetrics {
    double h1 = 0.0, h2 = 0.0, m1 = 0.0, m2 = 0.0;
    bool finite_ok = true;
};

struct Spec { int src; int tgt; int l0; int l1; };

inline ArmMetrics evaluate_specs(const S3State& trained_st,
                                 const std::vector<int32_t>& role_ids,
                                 const std::vector<uint8_t>& is_train,
                                 const std::vector<std::vector<float>>& q_pats,
                                 const std::vector<std::vector<float>>& a_pats,
                                 const std::vector<Spec>& s1,
                                 const std::vector<Spec>& s2,
                                 PersistentPool& pool) {
    std::array<std::vector<int>, 9> role_test_idx;
    for (size_t i = 0; i < role_ids.size(); ++i) if (is_train[i] == 0) role_test_idx[role_ids[i]].push_back(static_cast<int>(i));

    S3State probe = trained_st;
    Rng dummy(999);
    auto run_s = [&](const std::vector<Spec>& specs, double& acc, double& marg) {
        int hits = 0, total = 0; double msum = 0.0;
        for (const auto& sp : specs) {
            for (size_t k = 0; k < role_test_idx[sp.src].size(); ++k) {
                int si = role_test_idx[sp.src][k], ti = role_test_idx[sp.tgt][k];
                int l0 = role_test_idx[sp.l0][k], l1 = role_test_idx[sp.l1][k];
                probe.reset_fast_state();
                for (int t = 0; t < 6; ++t) step_s3(probe, pool, &q_pats[si], true, false, IdleMode::INTACT_IDLE, dummy);
                std::vector<float> resp(probe.cfg.n_pa, 0.0f);
                for (int t = 0; t < 20; ++t) {
                    step_s3(probe, pool, nullptr, true, false, IdleMode::INTACT_IDLE, dummy);
                    if (t >= 6) for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) resp[n] += probe.pa_a[n];
                }
                double st_v = cosine_vec(resp, a_pats[ti]);
                double bl = std::max(cosine_vec(resp, a_pats[l0]), cosine_vec(resp, a_pats[l1]));
                if (st_v > bl) hits++;
                msum += (st_v - bl);
                total++;
            }
        }
        acc = static_cast<double>(hits) / std::max(1, total);
        marg = msum / std::max(1, total);
    };
    ArmMetrics res;
    run_s(s1, res.h1, res.m1);
    run_s(s2, res.h2, res.m2);
    res.finite_ok = probe.finite_audit() && trained_st.finite_audit();
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string suite = "all";
    uint64_t seed_start = 6001;
    int n_seeds = 4;
    bool perm_rev = false;
    float test_noise = 0.0f;
    std::string out_json = "/tmp/so06_s3/s3_discovery.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--suite" && i + 1 < argc) suite = argv[++i];
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--perm-rev") perm_rev = true;
        else if (a == "--test-noise" && i + 1 < argc) test_noise = std::stof(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    const std::string home = std::getenv("HOME");
    const std::string text_bin = home + "/.cache/synaptic-continuum/SO06/s3_cache/bge_small_latents.bin";
    const std::string vis_dir = home + "/.cache/synaptic-continuum/SO06/s3_vision_cache";

    PersistentPool pool(8);
    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"seed_start\": " << seed_start << ", \"n_seeds\": " << n_seeds
         << ", \"perm_rev\": " << (perm_rev ? "true" : "false")
         << ", \"test_noise\": " << test_noise << ",\n";

    // Cross-domain chains:
    // default:  A1(0)->B2(4)->C3(8), A2(3)->B3(7)->C1(2), A3(6)->B1(1)->C2(5)
    // perm_rev: A1(0)->B3(7)->C2(5), A2(3)->B1(1)->C3(8), A3(6)->B2(4)->C1(2)
    std::vector<std::pair<int,int>> pairs_1hop = perm_rev
        ? std::vector<std::pair<int,int>>{{0,7},{3,1},{6,4},{7,5},{1,8},{4,2}}
        : std::vector<std::pair<int,int>>{{0,4},{3,7},{6,1},{4,8},{7,2},{1,5}};
    std::vector<Spec> specs_1hop = perm_rev
        ? std::vector<Spec>{{0,7,1,4},{3,1,4,7},{6,4,1,7},{7,5,2,8},{1,8,2,5},{4,2,5,8}}
        : std::vector<Spec>{{0,4,1,7},{3,7,1,4},{6,1,4,7},{4,8,2,5},{7,2,5,8},{1,5,2,8}};
    std::vector<Spec> specs_2hop = perm_rev
        ? std::vector<Spec>{{0,5,2,8},{3,8,2,5},{6,2,5,8}}
        : std::vector<Spec>{{0,8,2,5},{3,2,5,8},{6,5,2,8}};

    auto run_7arm_suite = [&](const std::string& label, int32_t feat_dim,
                              const std::vector<int32_t>& role_ids,
                              const std::vector<uint8_t>& is_train,
                              const std::vector<std::vector<float>>& train_q,
                              const std::vector<std::vector<float>>& train_a,
                              const std::vector<Spec>& s1, const std::vector<Spec>& s2,
                              bool is_cross_modal) {
        std::cout << "\n=== Running Suite " << label << " (n=" << n_seeds << ", perm_rev=" << perm_rev << ", noise=" << test_noise << ") ===\n";
        json << "  \"" << label << "\": {\n    \"roots\": [\n";

        std::array<double, 7> sum_h1{}, sum_h2{};
        double sum_ia = 0, sum_sa = 0; uint64_t sum_sw = 0;
        bool all_finite = true;
        std::array<std::vector<int>, 9> role_train_idx;
        for (size_t i = 0; i < role_ids.size(); ++i) if (is_train[i] == 1) role_train_idx[role_ids[i]].push_back(static_cast<int>(i));

        for (int s = 0; s < n_seeds; ++s) {
            uint64_t seed = seed_start + static_cast<uint64_t>(s);
            S3Config cfg;
            S3State st; st.init(cfg, feat_dim, seed);

            std::vector<const float*> tfeats;
            for (size_t i = 0; i < role_ids.size(); ++i) {
                if (is_train[i] == 1) {
                    tfeats.push_back(train_q[i].data());
                    if (is_cross_modal) tfeats.push_back(train_a[i].data());
                }
            }
            st.adapt_sensory_unsupervised(tfeats, pool, seed, 6);

            Rng nrng(seed + 88888);
            std::vector<std::vector<float>> q_pats(role_ids.size()), a_pats(role_ids.size());
            for (size_t i = 0; i < role_ids.size(); ++i) {
                std::vector<float> qv = train_q[i], av = train_a[i];
                if (is_train[i] == 0 && test_noise > 0.0f) {
                    add_test_noise(qv, 0, is_cross_modal ? feat_dim / 2 : feat_dim, test_noise, nrng);
                    add_test_noise(av, is_cross_modal ? feat_dim / 2 : 0, is_cross_modal ? feat_dim / 2 : feat_dim, test_noise, nrng);
                }
                q_pats[i] = st.encode_sensory_kwta(qv.data());
                a_pats[i] = is_cross_modal ? st.encode_sensory_kwta(av.data()) : q_pats[i];
            }

            Rng tr_rng(seed + 10000);
            for (int ep = 0; ep < 240; ++ep) {
                auto [r_src, r_dst] = pairs_1hop[ep % pairs_1hop.size()];
                int isrc = role_train_idx[r_src][tr_rng.next_u32() % role_train_idx[r_src].size()];
                int idst = role_train_idx[r_dst][tr_rng.next_u32() % role_train_idx[r_dst].size()];
                bool dst_is_a = is_cross_modal && (ep % 6 >= 3);
                const auto& pdst = dst_is_a ? a_pats[idst] : q_pats[idst];
                for (int t = 0; t < 12; ++t) step_s3(st, pool, &q_pats[isrc], false, false, IdleMode::INTACT_IDLE, tr_rng);
                for (int t = 0; t < 6;  ++t) step_s3(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, tr_rng);
                for (int t = 0; t < 12; ++t) step_s3(st, pool, &pdst, false, false, IdleMode::INTACT_IDLE, tr_rng);
                for (int t = 0; t < 70; ++t) step_s3(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, tr_rng);
            }

            ArmMetrics m_no = evaluate_specs(st, role_ids, is_train, q_pats, a_pats, s1, s2, pool);
            S3State st_int = st, st_pas = st, st_shm = st;
            constexpr int IDLE_STEPS = 1200;
            uint64_t sw0 = st_int.sensory_writes;
            double ia = 0, sa = 0;
            Rng r1(seed + 20000), r2(seed + 20000), r3(seed + 20000);
            for (int t = 0; t < IDLE_STEPS; ++t) {
                ia += step_s3(st_int, pool, nullptr, false, true, IdleMode::INTACT_IDLE, r1);
                step_s3(st_pas, pool, nullptr, true, false, IdleMode::ELAPSED_PASSIVE, r2);
                sa += step_s3(st_shm, pool, nullptr, false, true, IdleMode::SHAM_IDLE, r3);
            }
            uint64_t idle_sw = st_int.sensory_writes - sw0;
            ArmMetrics m_int = evaluate_specs(st_int, role_ids, is_train, q_pats, a_pats, s1, s2, pool);
            ArmMetrics m_pas = evaluate_specs(st_pas, role_ids, is_train, q_pats, a_pats, s1, s2, pool);
            ArmMetrics m_shm = evaluate_specs(st_shm, role_ids, is_train, q_pats, a_pats, s1, s2, pool);

            S3State st_wt = st_int; st_wt.reset_fast_state();
            ArmMetrics m_wt = evaluate_specs(st_wt, role_ids, is_train, q_pats, a_pats, s1, s2, pool);

            S3State st_fo = st_int; st_fo.zero_weights();
            ArmMetrics m_fo = evaluate_specs(st_fo, role_ids, is_train, q_pats, a_pats, s1, s2, pool);

            S3State st_sc = st; st_sc.zero_weights(); st_sc.reset_fast_state();
            Rng sc_rng(seed + 30000);
            for (int ep = 0; ep < 240; ++ep) {
                int r1_ = sc_rng.next_u32() % 9, r2_ = sc_rng.next_u32() % 9;
                int i1 = role_train_idx[r1_][sc_rng.next_u32() % role_train_idx[r1_].size()];
                int i2 = role_train_idx[r2_][sc_rng.next_u32() % role_train_idx[r2_].size()];
                const auto& p2 = (is_cross_modal && (sc_rng.next_u32() & 1u)) ? a_pats[i2] : q_pats[i2];
                for (int t = 0; t < 12; ++t) step_s3(st_sc, pool, &q_pats[i1], false, false, IdleMode::INTACT_IDLE, sc_rng);
                for (int t = 0; t < 6;  ++t) step_s3(st_sc, pool, nullptr, false, false, IdleMode::INTACT_IDLE, sc_rng);
                for (int t = 0; t < 12; ++t) step_s3(st_sc, pool, &p2, false, false, IdleMode::INTACT_IDLE, sc_rng);
                for (int t = 0; t < 70; ++t) step_s3(st_sc, pool, nullptr, false, false, IdleMode::INTACT_IDLE, sc_rng);
            }
            for (int t = 0; t < IDLE_STEPS; ++t) step_s3(st_sc, pool, nullptr, false, true, IdleMode::INTACT_IDLE, sc_rng);
            ArmMetrics m_sc = evaluate_specs(st_sc, role_ids, is_train, q_pats, a_pats, s1, s2, pool);

            bool fin = m_no.finite_ok && m_int.finite_ok && m_pas.finite_ok && m_shm.finite_ok &&
                       m_wt.finite_ok && m_fo.finite_ok && m_sc.finite_ok && (idle_sw == 0);
            all_finite = all_finite && fin;
            sum_sw += idle_sw; sum_ia += ia / IDLE_STEPS; sum_sa += sa / IDLE_STEPS;

            std::array<ArmMetrics, 7> ms = {m_no, m_int, m_pas, m_shm, m_wt, m_fo, m_sc};
            for (int k = 0; k < 7; ++k) { sum_h1[k] += ms[k].h1; sum_h2[k] += ms[k].h2; }

            std::cout << "  Seed " << seed << ": idle_sw=" << idle_sw << " fin=" << fin
                      << " | NO(" << std::fixed << std::setprecision(3) << m_no.h1 << "/" << m_no.h2 << ")"
                      << " INT(" << m_int.h1 << "/" << m_int.h2 << ")"
                      << " WT(" << m_wt.h1 << "/" << m_wt.h2 << ")"
                      << " FO(" << m_fo.h1 << "/" << m_fo.h2 << ")"
                      << " SCR(" << m_sc.h1 << "/" << m_sc.h2 << ")\n";

            json << "      {\"seed\": " << seed << ", \"idle_sw\": " << idle_sw
                 << ", \"idle_act\": " << (ia / IDLE_STEPS) << ", \"sham_act\": " << (sa / IDLE_STEPS)
                 << ", \"finite_audit\": " << (fin ? "true" : "false")
                 << ", \"NO_IDLE\": [" << m_no.h1 << "," << m_no.h2 << "]"
                 << ", \"INTACT_IDLE\": [" << m_int.h1 << "," << m_int.h2 << "]"
                 << ", \"ELAPSED_PASSIVE\": [" << m_pas.h1 << "," << m_pas.h2 << "]"
                 << ", \"SHAM_IDLE\": [" << m_shm.h1 << "," << m_shm.h2 << "]"
                 << ", \"WEIGHT_TRANSPLANT\": [" << m_wt.h1 << "," << m_wt.h2 << "]"
                 << ", \"FAST_STATE_ONLY\": [" << m_fo.h1 << "," << m_fo.h2 << "]"
                 << ", \"TEMPORALLY_SCRAMBLED\": [" << m_sc.h1 << "," << m_sc.h2 << "]}"
                 << (s + 1 < n_seeds ? "," : "") << "\n";
        }
        const char* names[7] = {"NO_IDLE","INTACT_IDLE","ELAPSED_PASSIVE","SHAM_IDLE","WEIGHT_TRANSPLANT","FAST_STATE_ONLY","TEMPORALLY_SCRAMBLED"};
        json << "    ],\n    \"summary\": {\n      \"total_idle_sw\": " << sum_sw
             << ", \"finite_audit\": " << (all_finite ? "true" : "false")
             << ", \"mean_idle_act\": " << (sum_ia / n_seeds) << ", \"mean_sham_act\": " << (sum_sa / n_seeds) << ",\n";
        for (int k = 0; k < 7; ++k) {
            json << "      \"" << names[k] << "\": {\"1hop\": " << (sum_h1[k] / n_seeds) << ", \"2hop\": " << (sum_h2[k] / n_seeds) << "}"
                 << (k < 6 ? "," : "") << "\n";
        }
        json << "    }\n  }";
    };

    bool need_comma = false;
    if (suite == "all" || suite == "text") {
        std::ifstream ifs(text_bin, std::ios::binary);
        int32_t n = 0, d = 0;
        ifs.read(reinterpret_cast<char*>(&n), 4); ifs.read(reinterpret_cast<char*>(&d), 4);
        std::vector<int32_t> rids(n), tr32(n);
        std::vector<float> raw(static_cast<size_t>(n) * d), zca(static_cast<size_t>(n) * d);
        ifs.read(reinterpret_cast<char*>(rids.data()), n * 4);
        ifs.read(reinterpret_cast<char*>(tr32.data()), n * 4);
        ifs.read(reinterpret_cast<char*>(raw.data()), raw.size() * 4);
        ifs.read(reinterpret_cast<char*>(zca.data()), zca.size() * 4);
        std::vector<uint8_t> tr(n);
        std::vector<std::vector<float>> vecs(n, std::vector<float>(d));
        for (int i = 0; i < n; ++i) {
            tr[i] = static_cast<uint8_t>(tr32[i]);
            std::copy_n(&zca[static_cast<size_t>(i) * d], d, vecs[i].data());
        }
        run_7arm_suite("text_bge_small", d, rids, tr, vecs, vecs, specs_1hop, specs_2hop, false);
        need_comma = true;
    }

    if (suite == "all" || suite == "vision") {
        auto read_v = [&](const std::string& p, std::vector<float>& v, std::vector<int32_t>& l, std::vector<uint8_t>& t, int32_t& n, int32_t& d) {
            std::ifstream ifs(p, std::ios::binary);
            ifs.read(reinterpret_cast<char*>(&n), 4); ifs.read(reinterpret_cast<char*>(&d), 4);
            v.resize(static_cast<size_t>(n) * d); l.resize(n); t.resize(n);
            ifs.read(reinterpret_cast<char*>(v.data()), v.size() * 4);
            ifs.read(reinterpret_cast<char*>(l.data()), l.size() * 4);
            ifs.read(reinterpret_cast<char*>(t.data()), t.size());
        };
        int32_t n = 0, d = 0;
        std::vector<float> ri, rt; std::vector<int32_t> l1, l2; std::vector<uint8_t> t1, t2;
        read_v(vis_dir + "/clip_image_zca_latents.bin", ri, l1, t1, n, d);
        read_v(vis_dir + "/clip_text_zca_latents.bin", rt, l2, t2, n, d);
        std::vector<std::vector<float>> iv(n, std::vector<float>(d * 2, 0.0f)), tv(n, std::vector<float>(d * 2, 0.0f));
        for (int i = 0; i < n; ++i) {
            std::copy_n(&ri[static_cast<size_t>(i) * d], d, iv[i].data());
            std::copy_n(&rt[static_cast<size_t>(i) * d], d, tv[i].data() + d);
        }
        std::vector<Spec> vis_s1(specs_1hop.begin() + 3, specs_1hop.end());
        if (need_comma) json << ",\n";
        run_7arm_suite("vision_clip_crossmodal", d * 2, l1, t1, iv, tv, vis_s1, specs_2hop, true);
        need_comma = true;
    }

    if (suite == "all" || suite == "bridge") {
        auto read_v = [&](const std::string& p, std::vector<float>& v, std::vector<int32_t>& l, std::vector<uint8_t>& t, int32_t& n, int32_t& d) {
            std::ifstream ifs(p, std::ios::binary);
            ifs.read(reinterpret_cast<char*>(&n), 4); ifs.read(reinterpret_cast<char*>(&d), 4);
            v.resize(static_cast<size_t>(n) * d); l.resize(n); t.resize(n);
            ifs.read(reinterpret_cast<char*>(v.data()), v.size() * 4);
            ifs.read(reinterpret_cast<char*>(l.data()), l.size() * 4);
            ifs.read(reinterpret_cast<char*>(t.data()), t.size());
        };
        int32_t n = 0, d = 0;
        std::vector<float> ri, rt; std::vector<int32_t> l1, l2; std::vector<uint8_t> t1, t2;
        read_v(vis_dir + "/clip_image_zca_latents.bin", ri, l1, t1, n, d);
        read_v(vis_dir + "/clip_text_zca_latents.bin", rt, l2, t2, n, d);
        std::vector<std::vector<float>> iv(n, std::vector<float>(d * 2, 0.0f)), tv(n, std::vector<float>(d * 2, 0.0f));
        for (int i = 0; i < n; ++i) {
            std::copy_n(&ri[static_cast<size_t>(i) * d], d, iv[i].data());
            std::copy_n(&rt[static_cast<size_t>(i) * d], d, tv[i].data() + d);
        }
        std::array<std::vector<int>, 9> role_train_idx;
        for (int i = 0; i < n; ++i) if (t1[i] == 1) role_train_idx[l1[i]].push_back(i);

        std::cout << "\n=== Running Suite vision_pool_g_bridge (n=" << n_seeds << ") ===\n";
        if (need_comma) json << ",\n";
        json << "  \"vision_pool_g_bridge\": {\n    \"roots\": [\n";
        double s_sham_d = 0, s_wt_d = 0, s_fo_d = 0;
        bool all_fin = true;
        for (int s = 0; s < n_seeds; ++s) {
            uint64_t seed = seed_start + static_cast<uint64_t>(s);
            S3Config cfg; cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_pa = 4096; cfg.k_rec = 128; cfg.kwta_k = 320;
            cfg.w_cons_budget = 2.00f; cfg.w_fast_budget = 0.80f; cfg.tag_th = 0.028f; cfg.k_cons = 0.030f; cfg.eta_fast = 9.00f;
            S3State base_st; base_st.init(cfg, d * 2, seed);
            std::vector<const float*> tf;
            for (int i = 0; i < n; ++i) if (t1[i] == 1) { tf.push_back(iv[i].data()); tf.push_back(tv[i].data()); }
            base_st.adapt_sensory_unsupervised(tf, pool, seed, 6);
            std::vector<std::vector<float>> ip(n), tp(n);
            for (int i = 0; i < n; ++i) { ip[i] = base_st.encode_sensory_kwta(iv[i].data()); tp[i] = base_st.encode_sensory_kwta(tv[i].data()); }

            auto run_port_step = [&](S3State& st, int port, int phase_step, Rng& rng) -> bool {
                int cyc = phase_step % 36;
                thread_local int cur_src = 0, cur_dst = 0, cur_pair = 0;
                if (cyc == 0) {
                    cur_pair = (rng.next_u32() & 1u);
                    if (port == 0) {
                        int r1 = cur_pair ? pairs_1hop[3].first : pairs_1hop[0].first;
                        int r2 = cur_pair ? pairs_1hop[3].second : pairs_1hop[0].second;
                        cur_src = role_train_idx[r1][rng.next_u32() % role_train_idx[r1].size()];
                        cur_dst = role_train_idx[r2][rng.next_u32() % role_train_idx[r2].size()];
                    } else if (port == 1) {
                        int r1 = cur_pair ? pairs_1hop[4].first : pairs_1hop[1].first;
                        int r2 = cur_pair ? pairs_1hop[4].second : pairs_1hop[1].second;
                        cur_src = role_train_idx[r1][rng.next_u32() % role_train_idx[r1].size()];
                        cur_dst = role_train_idx[r2][rng.next_u32() % role_train_idx[r2].size()];
                    } else {
                        int r1 = rng.next_u32() % 9, r2 = rng.next_u32() % 9;
                        cur_src = role_train_idx[r1][rng.next_u32() % role_train_idx[r1].size()];
                        cur_dst = role_train_idx[r2][rng.next_u32() % role_train_idx[r2].size()];
                    }
                }
                const std::vector<float>* pat = nullptr;
                if (port < 3) {
                    if (cyc < 10) pat = &ip[cur_src];
                    else if (cyc >= 14 && cyc < 24) {
                        bool dst_txt = (port < 2) ? (cur_pair == 1) : ((rng.next_u32() & 1u) != 0);
                        pat = dst_txt ? &tp[cur_dst] : &ip[cur_dst];
                    }
                }
                step_s3(st, pool, pat, false, false, IdleMode::INTACT_IDLE, rng);
                return (port < 3 && cyc >= 14 && cyc < 24);
            };
            auto preexp = [&](S3State& st, int port) {
                Rng pr(seed + 5000 + static_cast<uint64_t>(port) * 100);
                for (int t = 0; t < 24 * 36; ++t) run_port_step(st, port, t, pr);
            };
            S3State st_p0 = base_st; preexp(st_p0, 0);
            S3State st_p1 = base_st; preexp(st_p1, 1);

            so06::PoolGConfig gcfg; gcfg.nu_scale = 1.6f;
            auto run_arm = [&](const S3State& init_st, double& d_out, bool& fin_out) {
                S3State st = init_st; Rng gr(seed + 12000);
                so06::PoolGState pg; pg.init(gcfg, gr, 4);
                std::array<int, 4> pt{0,0,0,0}; int cp = 0, c0 = 0, c1 = 0;
                for (int t = 0; t < 1800; ++t) {
                    bool sa = run_port_step(st, cp, pt[cp]++, gr);
                    cp = pg.step(st.last_mean_err, sa, gr, true);
                    if (cp == 0) c0++; else if (cp == 1) c1++;
                }
                d_out = static_cast<double>(c0 - c1) / 1800.0;
                fin_out = st.finite_audit();
            };
            double d_sh = 0, d_wt = 0, d_fo = 0; bool f1 = true, f2 = true, f3 = true;
            S3State sham = st_p0; sham.reset_fast_state(); run_arm(sham, d_sh, f1);
            S3State wt = st_p1; wt.reset_fast_state(); run_arm(wt, d_wt, f2);
            S3State fo = st_p0; fo.pa_a = st_p1.pa_a; fo.pa_q = st_p1.pa_q; fo.pa_efast = st_p1.pa_efast; fo.pa_eslow = st_p1.pa_eslow; fo.pa_xstp = st_p1.pa_xstp;
            run_arm(fo, d_fo, f3);
            bool fin = f1 && f2 && f3; all_fin = all_fin && fin;
            s_sham_d += d_sh; s_wt_d += d_wt; s_fo_d += d_fo;
            std::cout << "  Seed " << seed << ": SHAM(P0-P1)=" << std::showpos << d_sh
                      << " WE_ONLY_SWAP=" << d_wt << " FAST_ONLY=" << d_fo << std::noshowpos << " fin=" << fin << "\n";
            json << "      {\"seed\": " << seed << ", \"SHAM_P0_minus_P1\": " << d_sh
                 << ", \"WE_ONLY_SWAP_P0_minus_P1\": " << d_wt << ", \"FAST_ONLY_P0_minus_P1\": " << d_fo
                 << ", \"finite_audit\": " << (fin ? "true" : "false") << "}"
                 << (s + 1 < n_seeds ? "," : "") << "\n";
        }
        json << "    ],\n    \"summary\": {\"SHAM_mean\": " << (s_sham_d / n_seeds)
             << ", \"WE_ONLY_SWAP_mean\": " << (s_wt_d / n_seeds)
             << ", \"FAST_ONLY_mean\": " << (s_fo_d / n_seeds)
             << ", \"causal_swing\": " << ((s_wt_d - s_sham_d) / n_seeds)
             << ", \"finite_audit\": " << (all_fin ? "true" : "false") << "}\n  }";
    }

    json << "\n}\n";
    std::ofstream ofs(out_json);
    ofs << json.str();
    std::cout << "\nWrote JSON report to " << out_json << "\n";
    return 0;
}
