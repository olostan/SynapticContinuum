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
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S3 — Real-World Perception Bridge
// Frozen pretrained encoder latents (ZCA-whitened) -> Sparse k-WTA Topographic
// Sensory Adapter -> 2D Torus Continuous Adaptive Medium (128x64, N=8192)
// with STP (x_stp), dual eligibility traces (e_fast, e_slow), metaplastic
// protection, and genuinely endogenous silent-interval consolidation (sw == 0).
// ============================================================================

struct LatentDataset {
    int32_t n_total = 0;
    int32_t dim = 0;
    std::vector<int32_t> role_ids;
    std::vector<int32_t> is_train;
    std::vector<float> raw_embs; // n_total * dim
    std::vector<float> zca_embs; // n_total * dim

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&n_total), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        if (!ifs || n_total <= 0 || dim <= 0) return false;
        role_ids.resize(n_total);
        is_train.resize(n_total);
        raw_embs.resize(static_cast<size_t>(n_total) * dim);
        zca_embs.resize(static_cast<size_t>(n_total) * dim);
        ifs.read(reinterpret_cast<char*>(role_ids.data()), n_total * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), n_total * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(raw_embs.data()), raw_embs.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(zca_embs.data()), zca_embs.size() * sizeof(float));
        return static_cast<bool>(ifs);
    }

    const float* get_emb(int idx, bool use_zca) const {
        return (use_zca ? zca_embs.data() : raw_embs.data()) + static_cast<size_t>(idx) * dim;
    }
};

struct S3MediumConfig {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 640;     // ~7.8% active sensory pattern per stimulus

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
    float e_fast_decay = 0.920f;  // tau = 12.5
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.965f;  // tau = 28 (decays cleanly during 70-step ITI)
    float e_slow_rate = 0.12f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.22f;
    float pre_quiet_th = 0.14f;
    float eta_hebb = 0.04f;
    float eta_fast = 8.50f;
    float eta_slow = 1.60f;
    float ltd_rate = 0.012f;

    float fire_th = 0.16f;
    float intra_gain = 0.55f;
    float loc_exc_gain = 0.70f; // 5x5 local 2D bump support
    float rec_drive_gain = 2.40f;
    float g_inh = 7.20f;
    float div_norm = 0.65f;
    float fat_gain = 0.40f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    // Endogenous spontaneous 2D bump nucleation during silent interval (NO host bump schedule!)
    float endo_noise_amp = 0.06f;
    float endo_rebound_gain = 0.30f;
    float h_recov = 0.006f;
    float h_deplete = 0.12f;
};

enum class IdleMode {
    INTACT_IDLE = 0,
    ELAPSED_PASSIVE,
    SHAM_IDLE
};

struct S3MediumState {
    S3MediumConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    // Sensory adapter: dense receptive fields W_sens (n_pa * dim) trained via
    // unsupervised competitive k-WTA + 2D topographic Hebbian plasticity on unlabeled train latents
    int32_t feat_dim = 0;
    std::vector<float> W_sens; // n_pa * feat_dim (L2-normalized per node)

    // Recurrent graph (two-compartment: w_total = w_cons + w_fast)
    std::vector<uint32_t> pa_rec_src; // n_pa * k_rec
    std::vector<float>    pa_rec_w;   // total weight = w_cons + w_fast
    std::vector<float>    pa_rec_w_cons;
    std::vector<float>    pa_rec_w_fast;

    // Dynamic state
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;

    void init(const S3MediumConfig& c, int32_t dim, uint64_t seed) {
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
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(-0.008f, 0.008f);
        }

        reset_fast_state();
    }

    // Unsupervised competitive k-WTA + 2D topographic Hebbian adaptation on UNLABELED train latents
    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats, PersistentPool& pool, uint64_t seed, int epochs = 8) {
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

                // Update top-k winners + 4-connected 2D neighbors
                for (uint32_t r = 0; r < cfg.kwta_k; ++r) {
                    uint32_t i = idx[r];
                    auto update_node = [&](uint32_t u, float lr) {
                        float* w = &W_sens[static_cast<size_t>(u) * feat_dim];
                        double n2 = 0.0;
                        for (int32_t k = 0; k < feat_dim; ++k) {
                            w[k] += lr * x[k];
                            n2 += static_cast<double>(w[k]) * w[k];
                        }
                        float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                        for (int32_t k = 0; k < feat_dim; ++k) w[k] *= inv;
                    };
                    update_node(i, eta);
                    uint32_t gx = i % cfg.w_pa, gy = i / cfg.w_pa;
                    update_node(gy * cfg.w_pa + ((gx + 1) % cfg.w_pa), 0.35f * eta);
                    update_node(gy * cfg.w_pa + ((gx + cfg.w_pa - 1) % cfg.w_pa), 0.35f * eta);
                    update_node(((gy + 1) % cfg.h_pa) * cfg.w_pa + gx, 0.35f * eta);
                    update_node(((gy + cfg.h_pa - 1) % cfg.h_pa) * cfg.w_pa + gx, 0.35f * eta);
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
        pa_a_n = pa_a;
        pa_q_n = pa_q;
        pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow;
        pa_xstp_n = pa_xstp;
        pa_h_n = pa_h;
    }

    // Sensory adapter: continuous latent -> sparse topographic k-WTA pattern on 2D torus
    std::vector<float> encode_sensory_kwta(const float* feat) const {
        std::vector<float> raw(cfg.n_pa, 0.0f);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float dot = 0.0f;
            const float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
            for (int32_t k = 0; k < feat_dim; ++k) {
                dot += w[k] * feat[k];
            }
            raw[i] = dot;
        }
        // Top-k k-WTA competition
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
        // Normalize pattern L2
        double norm2 = 0.0;
        for (float v : pat) norm2 += static_cast<double>(v) * v;
        float inv = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        float scale = inv * std::sqrt(static_cast<float>(cfg.kwta_k)) * 0.75f;
        for (float& v : pat) v *= scale;
        return pat;
    }
};

inline float step_s3_medium(S3MediumState& st,
                            PersistentPool& pool,
                            const std::vector<float>* sens_pat,
                            bool freeze_plast,
                            bool endogenous_drive,
                            IdleMode idle_mode,
                            Rng& step_rng) {
    const auto& c = st.cfg;
    const uint32_t W = c.w_pa;
    const uint32_t H = c.h_pa;
    const uint32_t N = c.n_pa;

    if (sens_pat != nullptr) {
        st.sensory_writes++;
    }

    if (idle_mode == IdleMode::ELAPSED_PASSIVE) {
        // Pure passive decay without recurrent interaction or plasticity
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

    // Pre-generate per-node endogenous noise on host RNG deterministically if endogenous_drive
    std::vector<float> endo_noise;
    if (endogenous_drive) {
        endo_noise.resize(N);
        float amp = (idle_mode == IdleMode::SHAM_IDLE) ? c.endo_noise_amp * 2.35f : c.endo_noise_amp;
        for (uint32_t i = 0; i < N; ++i) {
            endo_noise[i] = step_rng.uniform_f(-0.02f, amp);
        }
    }

    std::atomic<uint64_t> active_sum_q{0};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_act = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            uint32_t x = i % W;
            uint32_t y = i / W;
            uint32_t xm = (x + W - 1) % W, xp = (x + 1) % W;
            uint32_t ym = (y + H - 1) % H, yp = (y + 1) % H;
            float intra = 0.25f * (st.pa_a[y * W + xm] + st.pa_a[y * W + xp] + st.pa_a[ym * W + x] + st.pa_a[yp * W + x]);

            float loc5 = 0.0f;
            if (endogenous_drive) {
                for (int dy = -2; dy <= 2; ++dy) {
                    uint32_t yy = (y + H + dy) % H;
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        uint32_t xx = (x + W + dx) % W;
                        loc5 += st.pa_a[yy * W + xx];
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
                float h4 = st.pa_h[i] * st.pa_h[i];
                h4 = h4 * h4;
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

            float efn = c.e_fast_decay * st.pa_efast[i] + c.e_fast_rate * std::max(0.0f, an - c.e_act_th);
            float esn = c.e_slow_decay * st.pa_eslow[i] + c.e_slow_rate * std::max(0.0f, an - c.e_act_th);
            efn = std::min(1.5f, efn);
            esn = std::min(1.5f, esn);

            st.pa_a_n[i] = an;
            st.pa_q_n[i] = qn;
            st.pa_xstp_n[i] = xn;
            st.pa_h_n[i] = hn;
            st.pa_efast_n[i] = efn;
            st.pa_eslow_n[i] = esn;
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
                    float wck = wc[k];
                    float wfk = wf[k];
                    float wtot = wck + wfk;
                    float df = -c.w_fast_decay * wfk;

                    if (post > 0.0f) {
                        float pre_a = st.pa_a[j];
                        if (pre_a > c.e_act_th && wtot < c.w_max_hebb) {
                            df += c.eta_fast * 0.01f * pre_a * post * (c.w_max_hebb - wtot);
                        }
                        if (pre_a < c.pre_quiet_th) {
                            if (st.pa_efast[j] > 0.04f) {
                                df += c.eta_fast * st.pa_efast[j] * post * (c.w_max - wtot);
                            } else if (st.pa_eslow[j] > c.e_slow_floor) {
                                df += c.eta_slow * (st.pa_eslow[j] - c.e_slow_floor) * post * (c.w_max - wtot);
                            } else {
                                // Weak heterosynaptic LTD on quiet uncorrelated synapses
                                df -= c.ltd_rate * post * wfk;
                            }
                        }
                    }

                    wfk = std::clamp(wfk + df, 0.0f, c.w_max);
                    wc[k] = wck;
                    wf[k] = wfk;
                    wf_sum += wfk;
                }

                // Hard-cap consolidation: never rescale existing w_cons down!
                float wc_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec; ++k) wc_sum += wc[k];
                if (wc_sum < c.w_cons_budget) {
                    float avail = c.w_cons_budget - wc_sum;
                    for (uint32_t k = 0; k < c.k_rec && avail > 1e-6f; ++k) {
                        if (wf[k] >= c.tag_th && wc[k] < c.w_cons_max) {
                            float dcons = std::min({c.k_cons * (wf[k] - c.tag_th), c.w_cons_max - wc[k], avail});
                            wc[k] += dcons;
                            wf[k] = std::max(0.0f, wf[k] - dcons);
                            wf_sum -= dcons;
                            avail -= dcons;
                        }
                    }
                }

                // Budget normalization applies ONLY to labile w_fast (w_cons is 100% protected!)
                if (wf_sum > c.w_fast_budget) {
                    float sc = c.w_fast_budget / wf_sum;
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        wf[k] *= sc;
                    }
                }
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    wm[k] = std::min(c.w_max, wc[k] + wf[k]);
                }
            }
        }
        active_sum_q.fetch_add(static_cast<uint64_t>(l_act * 1e4), std::memory_order_relaxed);
    });

    st.pa_a.swap(st.pa_a_n);
    st.pa_q.swap(st.pa_q_n);
    st.pa_xstp.swap(st.pa_xstp_n);
    st.pa_h.swap(st.pa_h_n);
    st.pa_efast.swap(st.pa_efast_n);
    st.pa_eslow.swap(st.pa_eslow_n);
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
    double one_hop_acc = 0.0;
    double two_hop_acc = 0.0;
    double one_hop_margin = 0.0;
    double two_hop_margin = 0.0;
    double settle_mean_a = 0.0;
    uint64_t probe_sw_during_settle = 0;
};

inline EvalResult evaluate_unseen(const S3MediumState& trained_st,
                                  const LatentDataset& ds,
                                  const std::vector<std::vector<float>>& test_pats,
                                  PersistentPool& pool,
                                  bool use_natural_mapping) {
    // Cross-domain 3-chain: A1(0)->B2(4)->C3(8), A2(3)->B3(7)->C1(2), A3(6)->B1(1)->C2(5)
    struct Spec { int src; int tgt; int l0; int l1; };
    std::vector<Spec> specs_1hop, specs_2hop;
    if (!use_natural_mapping) {
        specs_1hop = {{0,4,1,7}, {3,7,1,4}, {6,1,4,7}, {4,8,2,5}, {7,2,5,8}, {1,5,2,8}};
        specs_2hop = {{0,8,2,5}, {3,2,5,8}, {6,5,2,8}};
    } else {
        specs_1hop = {{0,1,4,7}, {3,4,1,7}, {6,7,1,4}, {1,2,5,8}, {4,5,2,8}, {7,8,2,5}};
        specs_2hop = {{0,2,5,8}, {3,5,2,8}, {6,8,2,5}};
    }

    // Collect test indices per role
    std::array<std::vector<int>, 9> role_test_idx;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 0) role_test_idx[ds.role_ids[i]].push_back(i);
    }

    S3MediumState probe = trained_st;
    Rng dummy_rng(999);

    auto run_eval = [&](const std::vector<Spec>& specs, double& acc_out, double& margin_out, double* settle_a_out = nullptr) {
        int hits = 0, total = 0;
        double msum = 0.0, asum = 0.0;
        for (const auto& sp : specs) {
            size_t n_cases = role_test_idx[sp.src].size();
            for (size_t k = 0; k < n_cases; ++k) {
                int s_i = role_test_idx[sp.src][k];
                int t_i = role_test_idx[sp.tgt][k];
                int l0_i = role_test_idx[sp.l0][k];
                int l1_i = role_test_idx[sp.l1][k];

                probe.reset_fast_state();
                // Present unseen query sentence for 6 steps (fast cue, avoids x_stp depletion)
                for (int t = 0; t < 6; ++t) {
                    step_s3_medium(probe, pool, &test_pats[s_i], true, false, IdleMode::INTACT_IDLE, dummy_rng);
                }
                // Silent endogenous settle for 20 steps (sensory_writes == 0!)
                uint64_t sw0 = probe.sensory_writes;
                std::vector<float> resp(probe.cfg.n_pa, 0.0f);
                for (int t = 0; t < 20; ++t) {
                    step_s3_medium(probe, pool, nullptr, true, false, IdleMode::INTACT_IDLE, dummy_rng);
                    if (t >= 6) {
                        for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) resp[n] += probe.pa_a[n];
                    }
                }
                if (probe.sensory_writes != sw0) {
                    std::cerr << "ERROR: sensory_writes changed during silent settle!\n";
                }

                double sq = cosine_vec(resp, test_pats[s_i]);
                double st = cosine_vec(resp, test_pats[t_i]);
                double s0 = cosine_vec(resp, test_pats[l0_i]);
                double s1 = cosine_vec(resp, test_pats[l1_i]);
                double best_lure = std::max(s0, s1);
                if (st > best_lure) hits++;
                msum += (st - best_lure);
                if (total == 0 && settle_a_out != nullptr) {
                    std::cout << "  [diag trial 0] cos(resp,query)=" << sq << " cos(resp,tgt)=" << st
                              << " cos(resp,lure0)=" << s0 << " cos(resp,lure1)=" << s1 << "\n";
                }
                double rmean = 0.0;
                for (float v : resp) rmean += v;
                asum += rmean / (18.0 * probe.cfg.n_pa);
                total++;
            }
        }
        acc_out = static_cast<double>(hits) / std::max(1, total);
        margin_out = msum / std::max(1, total);
        if (settle_a_out) *settle_a_out = asum / std::max(1, total);
    };

    EvalResult res;
    run_eval(specs_1hop, res.one_hop_acc, res.one_hop_margin, &res.settle_mean_a);
    run_eval(specs_2hop, res.two_hop_acc, res.two_hop_margin, nullptr);
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string cache_path = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_cache/bge_small_latents.bin";
    S3MediumConfig cfg;
    bool use_natural = false;
    bool no_idle_only = false;
    uint64_t seed_start = 6001;
    int n_seeds = 4;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--cache" && i + 1 < argc) cache_path = argv[++i];
        else if (arg == "--natural") use_natural = true;
        else if (arg == "--no-idle-only") no_idle_only = true;
        else if (arg == "--seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (arg == "--rec-gain" && i + 1 < argc) cfg.rec_drive_gain = std::stof(argv[++i]);
        else if (arg == "--g-inh" && i + 1 < argc) cfg.g_inh = std::stof(argv[++i]);
        else if (arg == "--endo-amp" && i + 1 < argc) cfg.endo_noise_amp = std::stof(argv[++i]);
    }

    LatentDataset ds;
    if (!ds.load(cache_path)) {
        std::cerr << "Failed to load cache: " << cache_path << "\n";
        return 1;
    }
    std::cout << "Loaded S3 cache: n_total=" << ds.n_total << " dim=" << ds.dim
              << " mapping=" << (use_natural ? "natural" : "cross_domain")
              << " rec_gain=" << cfg.rec_drive_gain << " g_inh=" << cfg.g_inh << "\n";

    PersistentPool pool(8);

    // 1-hop pairs
    std::vector<std::pair<int, int>> train_pairs = use_natural
        ? std::vector<std::pair<int,int>>{{0,1},{3,4},{6,7},{1,2},{4,5},{7,8}}
        : std::vector<std::pair<int,int>>{{0,4},{3,7},{6,1},{4,8},{7,2},{1,5}};

    std::array<std::vector<int>, 9> role_train_idx;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) role_train_idx[ds.role_ids[i]].push_back(i);
    }

    // Aggregate metrics across seeds
    struct Agg { double h1 = 0, h2 = 0, m1 = 0, m2 = 0; };
    Agg agg_no_idle, agg_intact, agg_passive, agg_sham, agg_wtrans, agg_fastonly, agg_scram;
    double sum_idle_act = 0.0, sum_sham_act = 0.0;
    uint64_t total_idle_sw = 0;

    for (int s = 0; s < n_seeds; ++s) {
        uint64_t seed = seed_start + static_cast<uint64_t>(s);
        S3MediumState st;
        st.init(cfg, ds.dim, seed);

        // Unsupervised competitive sensory adaptation on unlabeled TRAIN latents only
        std::vector<const float*> train_feats;
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1) train_feats.push_back(ds.get_emb(i, true));
        }
        st.adapt_sensory_unsupervised(train_feats, pool, seed, 8);

        // Pre-encode all sentences through the adapted sensory k-WTA adapter
        std::vector<std::vector<float>> pats(ds.n_total);
        for (int i = 0; i < ds.n_total; ++i) {
            pats[i] = st.encode_sensory_kwta(ds.get_emb(i, true));
        }

        // Check sensory adapter within vs between overlap on unseen test sentences
        if (s == 0) {
            double w_sum = 0, b_sum = 0;
            int w_cnt = 0, b_cnt = 0;
            for (int i = 0; i < ds.n_total; ++i) {
                if (ds.is_train[i] != 0) continue;
                for (int j = 0; j < ds.n_total; ++j) {
                    if (ds.is_train[j] != 1) continue;
                    double c = cosine_vec(pats[i], pats[j]);
                    if (ds.role_ids[i] == ds.role_ids[j]) { w_sum += c; w_cnt++; }
                    else { b_sum += c; b_cnt++; }
                }
            }
            std::cout << "Sensory k-WTA adapter (test-vs-train): within_cos=" << (w_sum / w_cnt)
                      << " between_cos=" << (b_sum / b_cnt) << "\n";
        }

        // Online 1-hop experience stream (40 epochs x 6 pairs = 240 episodes, 70-step ITI so e_slow clears!)
        Rng tr_rng(seed + 10000);
        for (int ep = 0; ep < 240; ++ep) {
            auto [r_src, r_dst] = train_pairs[ep % train_pairs.size()];
            int i_src = role_train_idx[r_src][tr_rng.next_u32() % role_train_idx[r_src].size()];
            int i_dst = role_train_idx[r_dst][tr_rng.next_u32() % role_train_idx[r_dst].size()];

            for (int t = 0; t < 12; ++t) step_s3_medium(st, pool, &pats[i_src], false, false, IdleMode::INTACT_IDLE, tr_rng);
            for (int t = 0; t < 6;  ++t) step_s3_medium(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, tr_rng);
            for (int t = 0; t < 12; ++t) step_s3_medium(st, pool, &pats[i_dst], false, false, IdleMode::INTACT_IDLE, tr_rng);
            for (int t = 0; t < 70; ++t) step_s3_medium(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, tr_rng);
        }

        // 1. NO_IDLE
        EvalResult r_no_idle = evaluate_unseen(st, ds, pats, pool, use_natural);
        agg_no_idle.h1 += r_no_idle.one_hop_acc; agg_no_idle.h2 += r_no_idle.two_hop_acc;
        agg_no_idle.m1 += r_no_idle.one_hop_margin; agg_no_idle.m2 += r_no_idle.two_hop_margin;
        if (no_idle_only) {
            std::cout << "Seed " << seed << ": settle_a=" << r_no_idle.settle_mean_a
                      << " NO_IDLE(1h=" << r_no_idle.one_hop_acc << " m=" << r_no_idle.one_hop_margin
                      << ", 2h=" << r_no_idle.two_hop_acc << " m=" << r_no_idle.two_hop_margin << ")\n";
            continue;
        }

        // Branch 3 idle arms from identical post-training state
        S3MediumState st_intact = st;
        S3MediumState st_passive = st;
        S3MediumState st_sham = st;

        constexpr int IDLE_STEPS = 1200;
        uint64_t sw_before = st_intact.sensory_writes;
        double intact_act = 0.0, sham_act = 0.0;
        Rng id_rng1(seed + 20000), id_rng2(seed + 20000), id_rng3(seed + 20000);
        for (int t = 0; t < IDLE_STEPS; ++t) {
            intact_act += step_s3_medium(st_intact, pool, nullptr, false, true, IdleMode::INTACT_IDLE, id_rng1);
            step_s3_medium(st_passive, pool, nullptr, true, false, IdleMode::ELAPSED_PASSIVE, id_rng2);
            sham_act += step_s3_medium(st_sham, pool, nullptr, false, true, IdleMode::SHAM_IDLE, id_rng3);
        }
        uint64_t idle_sw = st_intact.sensory_writes - sw_before;
        total_idle_sw += idle_sw;
        sum_idle_act += intact_act / IDLE_STEPS;
        sum_sham_act += sham_act / IDLE_STEPS;

        EvalResult r_intact = evaluate_unseen(st_intact, ds, pats, pool, use_natural);
        EvalResult r_passive = evaluate_unseen(st_passive, ds, pats, pool, use_natural);
        EvalResult r_sham = evaluate_unseen(st_sham, ds, pats, pool, use_natural);

        // Causal Weight Transplant (w_rec from st_intact into fresh naive state, zero fast state)
        S3MediumState st_wtrans = st_intact;
        st_wtrans.reset_fast_state();
        EvalResult r_wtrans = evaluate_unseen(st_wtrans, ds, pats, pool, use_natural);

        // Fast-state-only control (naive w_rec + st_intact fast state)
        S3MediumState st_fastonly = st_intact;
        st_fastonly.pa_rec_w.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_fastonly.pa_rec_w_cons.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_fastonly.pa_rec_w_fast.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, 0.0f);
        EvalResult r_fastonly = evaluate_unseen(st_fastonly, ds, pats, pool, use_natural);

        // Temporally scrambled negative control
        S3MediumState st_scram = st;
        st_scram.pa_rec_w.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_scram.pa_rec_w_cons.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, cfg.w_init);
        st_scram.pa_rec_w_fast.assign(static_cast<size_t>(cfg.n_pa) * cfg.k_rec, 0.0f);
        st_scram.reset_fast_state();
        Rng sc_rng(seed + 30000);
        for (int ep = 0; ep < 360; ++ep) {
            int r1 = sc_rng.next_u32() % 9;
            int r2 = sc_rng.next_u32() % 9;
            int i1 = role_train_idx[r1][sc_rng.next_u32() % role_train_idx[r1].size()];
            int i2 = role_train_idx[r2][sc_rng.next_u32() % role_train_idx[r2].size()];
            for (int t = 0; t < 16; ++t) step_s3_medium(st_scram, pool, &pats[i1], false, false, IdleMode::INTACT_IDLE, sc_rng);
            for (int t = 0; t < 6;  ++t) step_s3_medium(st_scram, pool, nullptr, false, false, IdleMode::INTACT_IDLE, sc_rng);
            for (int t = 0; t < 16; ++t) step_s3_medium(st_scram, pool, &pats[i2], false, false, IdleMode::INTACT_IDLE, sc_rng);
            for (int t = 0; t < 26; ++t) step_s3_medium(st_scram, pool, nullptr, false, false, IdleMode::INTACT_IDLE, sc_rng);
        }
        for (int t = 0; t < IDLE_STEPS; ++t) {
            step_s3_medium(st_scram, pool, nullptr, false, true, IdleMode::INTACT_IDLE, sc_rng);
        }
        EvalResult r_scram = evaluate_unseen(st_scram, ds, pats, pool, use_natural);

        auto accum = [](Agg& a, const EvalResult& r) {
            a.h1 += r.one_hop_acc; a.h2 += r.two_hop_acc;
            a.m1 += r.one_hop_margin; a.m2 += r.two_hop_margin;
        };
        accum(agg_intact, r_intact);
        accum(agg_passive, r_passive);
        accum(agg_sham, r_sham);
        accum(agg_wtrans, r_wtrans);
        accum(agg_fastonly, r_fastonly);
        accum(agg_scram, r_scram);

        std::cout << "Seed " << seed << ": idle_sw=" << idle_sw
                  << " idle_act=" << std::fixed << std::setprecision(4) << (intact_act / IDLE_STEPS)
                  << " sham_act=" << (sham_act / IDLE_STEPS)
                  << " settle_a(NO/INT)=" << r_no_idle.settle_mean_a << "/" << r_intact.settle_mean_a
                  << " | NO_IDLE(1h=" << r_no_idle.one_hop_acc << ",2h=" << r_no_idle.two_hop_acc << ")"
                  << " | INTACT(1h=" << r_intact.one_hop_acc << ",2h=" << r_intact.two_hop_acc << ")"
                  << " | SHAM(2h=" << r_sham.two_hop_acc << ")\n";
    }

    auto pr = [&](const char* name, const Agg& a) {
        std::cout << std::left << std::setw(22) << name
                  << ": 1-hop=" << std::fixed << std::setprecision(3) << (a.h1 / n_seeds)
                  << " (margin=" << std::showpos << std::setprecision(4) << (a.m1 / n_seeds) << std::noshowpos << ")"
                  << "  2-hop=" << std::setprecision(3) << (a.h2 / n_seeds)
                  << " (margin=" << std::showpos << std::setprecision(4) << (a.m2 / n_seeds) << std::noshowpos << ")\n";
    };

    std::cout << "\n=== S3 Continuous Medium Summary (n=" << n_seeds << " seeds, 3-way chance=0.333, total_idle_sw=" << total_idle_sw << ") ===\n";
    std::cout << "Mean idle_act=" << (sum_idle_act / n_seeds) << " sham_act=" << (sum_sham_act / n_seeds)
              << " (dose_ratio=" << (sum_sham_act / std::max(1e-9, sum_idle_act)) << ")\n";
    pr("NO_IDLE", agg_no_idle);
    pr("INTACT_IDLE", agg_intact);
    pr("ELAPSED_PASSIVE", agg_passive);
    pr("SHAM_IDLE", agg_sham);
    pr("WEIGHT_TRANSPLANT", agg_wtrans);
    pr("FAST_STATE_ONLY", agg_fastonly);
    pr("TEMPORALLY_SCRAMBLED", agg_scram);

    return 0;
}
