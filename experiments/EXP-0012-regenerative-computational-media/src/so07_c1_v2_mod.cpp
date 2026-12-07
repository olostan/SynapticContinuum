#include "so06_pool_g.hpp"
#include "so06_s5_medium.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace so07_c1_v2_mod {

using exp0012::ClipModalDataset;
using exp0012::PersistentPool;
using exp0012::Rng;

// ============================================================================
// CONTINUUM-1 v2 + Sanger-Oja Multidimensional Context Modulation (Epoch 2)
//   - Integrates unsupervised Sanger-Oja P_ctx + evolving m(t) in R^6
//   - Centered selective gain g_i (matched aggregate drive) & selective plasticity eta_i
//   - Tests whether multidimensional context modulation solves C1-v2's regime-shift
//     stability-plasticity trade-off (s2_rev_cutb > 0 AND s2_a2c2 >= 0.20)
//     while preserving 2hop & INTACT > FREEZE_PLAST_SILENT.
// ============================================================================

static constexpr int D_MOD = 6;

enum class ModMode {
    SANGER_MOD = 0,
    SCALAR_PE,
    SHUFFLED_M,
    NO_RECONSOL
};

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
    float w_max_hebb = 0.040f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 3.60f;
    float tag_th = 0.025f;
    float k_cons = 0.055f;
    float w_budget_fast = 1.25f;
    float w_decay = 0.00002f;

    float eta_pe_reconsol = 0.0f;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.925f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.14f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.20f;
    float pre_quiet_th = 0.13f;
    float eta_hebb = 0.22f;
    float eta_fast = 8.50f;
    float eta_slow = 3.40f;
    float ltd_rate = 0.012f;

    float fire_th = 0.16f;
    float intra_gain = 0.62f;
    float loc_exc_gain = 1.05f;
    float rec_drive_gain = 2.40f;
    float g_inh = 8.80f;
    float div_norm = 0.65f;
    float fat_gain = 0.42f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    float endo_rebound_gain = 0.46f;
    float endo_noise_gain = 0.28f;
    float h_recov = 0.011f;
    float h_deplete = 0.15f;

    float occ_fast_decay = 0.985f;
    float occ_fast_rate = 0.040f;
    float occ_slow_decay = 0.996f;
    float occ_slow_rate = 0.012f;
    float lp_ema_decay = 0.97f;
    float hist_ior_gain = 1.40f;
    float expr_occ_decay = 0.992f;
    float expr_ior_gain = 0.18f;
    float fam_supp_gain = 2.60f;

    float speak_pre_decay = 0.86f;
    float speak_th = 0.165f;
    float speak_margin = 0.035f;
    float pre_th = 0.165f;
    float pre_margin = 0.030f;
    int speak_refract = 45;

    // Sanger-Oja Multidimensional Context Modulation
    float ctx_gain_strength = 0.65f;
    float ctx_plast_strength = 1.15f;
    float sanger_eta = 0.008f;
    float rec_eta = 0.030f;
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

    std::vector<float> occ_fast, occ_slow, occ_fast_n, occ_slow_n;
    std::vector<float> lp_trace, lp_trace_n;
    std::array<float, 3> expr_occ{0.0f, 0.0f, 0.0f};

    // Sanger-Oja P_ctx + m(t) + receptor vectors
    std::array<float, D_MOD> m_ctx{};
    std::array<int, D_MOD> m_shuf_perm{1, 2, 3, 4, 5, 0};
    std::vector<float> p_ctx;   // D_MOD * n_pa
    std::vector<float> r_gain;  // n_pa * D_MOD
    std::vector<float> r_plast; // n_pa * D_MOD
    std::vector<float> a_bar, a_fast, sa_prev;
    float pe_fast = 0.0f, pe_slow = 0.0f;

    std::array<std::vector<float>, 9> img_protos;
    std::array<std::vector<float>, 9> txt_protos;

    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f};
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;

    void init(const ContinuumConfig& c, const so06::PoolGConfig& pg_cfg, int32_t dim, uint64_t seed) {
        cfg = c;
        feat_dim = dim;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;
        last_mean_err = 0.0;
        nu_ema = 0.0f;
        coh_gate = 1.0f;
        last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f};
        expr_occ = {0.0f, 0.0f, 0.0f};
        speak_cooldown = 0;
        utterances.clear();
        m_ctx.fill(0.0f);
        pe_fast = 0.0f;
        pe_slow = 0.0f;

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

        sa_a.assign(c.n_pa, 0.0f);
        sa_a_n.assign(c.n_pa, 0.0f);
        sa_prev.assign(c.n_pa, 0.0f);
        a_bar.assign(c.n_pa, 0.0f);
        a_fast.assign(c.n_pa, 0.0f);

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

        pa_a.assign(c.n_pa, 0.0f);
        pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f);
        pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_h.resize(c.n_pa);
        pa_chaos.resize(c.n_pa);
        pa_jit.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_h[i] = rng.uniform_f(0.15f, 0.85f);
            pa_chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
            pa_jit[i] = rng.uniform_f(0.93f, 1.07f);
        }
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
        pa_silence_mask.assign(c.n_pa, 0);

        occ_fast.assign(c.n_pa, 0.0f);
        occ_slow.assign(c.n_pa, 0.0f);
        occ_fast_n = occ_fast;
        occ_slow_n = occ_slow;
        lp_trace.assign(c.n_pa, 0.0f);
        lp_trace_n = lp_trace;

        p_ctx.resize(static_cast<size_t>(D_MOD) * c.n_pa);
        for (int d = 0; d < D_MOD; ++d) {
            double n2 = 0.0;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                p_ctx[static_cast<size_t>(d) * c.n_pa + i] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (uint32_t i = 0; i < c.n_pa; ++i) p_ctx[static_cast<size_t>(d) * c.n_pa + i] *= inv;
        }
        r_gain.resize(static_cast<size_t>(c.n_pa) * D_MOD);
        r_plast.resize(static_cast<size_t>(c.n_pa) * D_MOD);
        for (size_t k = 0; k < r_gain.size(); ++k) {
            r_gain[k] = rng.uniform_f(-0.15f, 0.15f);
            r_plast[k] = rng.uniform_f(-0.15f, 0.15f);
        }
        for (int i = D_MOD - 1; i > 0; --i) {
            int j = static_cast<int>(rng.randint(i + 1));
            std::swap(m_shuf_perm[i], m_shuf_perm[j]);
        }

        pg.init(pg_cfg, rng, 4);
    }

    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats,
                                    PersistentPool& pool, uint64_t seed, int epochs = 5) {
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

    std::vector<float> encode_sensory_kwta(const float* feat, float* out_match = nullptr) const {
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
                for (int d = 0; d < feat_dim; ++d) { mean_img[d] /= cnt; mean_txt[d] /= cnt; }
            }
            img_protos[r] = encode_sensory_kwta(mean_img.data());
            txt_protos[r] = encode_sensory_kwta(mean_txt.data());
        }
    }

    void zero_fast_state_only() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f);
        std::fill(sa_a_n.begin(), sa_a_n.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f);
        std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
        last_mean_err = 0.0;
        nu_ema = 0.0f;
        coh_gate = 1.0f;
        last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f};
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

    float familiarity_score(const std::vector<float>& proto) const {
        double dot = 0.0, np = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float p = proto[i];
            if (p > 0.0f) { dot += static_cast<double>(occ_slow[i]) * p; np += static_cast<double>(p); }
        }
        return (np > 1e-12) ? static_cast<float>(dot / np) : 0.0f;
    }

    bool step(PersistentPool& pool, const std::vector<float>* sens_pat, float sens_match,
              bool freeze_plast_control, ModMode mod_mode, bool enable_express = true) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) sensory_writes++;

        const bool use_mod = (mod_mode == ModMode::SANGER_MOD || mod_mode == ModMode::SHUFFLED_M);
        std::array<float, D_MOD> m_eff{};
        if (use_mod) {
            for (int d = 0; d < D_MOD; ++d) {
                m_eff[d] = (mod_mode == ModMode::SHUFFLED_M) ? m_ctx[m_shuf_perm[d]] : m_ctx[d];
            }
        }

        double sa_sum_all = 0.0, sens_nov = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float drive = has_sens ? (*sens_pat)[i] : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
            sens_nov += std::abs(drive - sa_prev[i]);
            sa_prev[i] = 0.85f * sa_prev[i] + 0.15f * drive;
        }
        const float global_sens = static_cast<float>(sa_sum_all / c.n_pa);
        last_sens_active = (global_sens > 0.015f);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float mean_pa = static_cast<float>(mean_a_sum / c.n_pa);
        const float global_inh = c.g_inh * mean_pa;

        const float sens_supp = std::exp(-28.0f * global_sens);
        const float calm_gate = std::clamp(1.0f - (mean_pa - 0.042f) / 0.030f, 0.0f, 1.0f) * sens_supp;
        const float cur_coh = coh_gate;

        // Compute centered selective gain g_i and selective plasticity eta_i from r . m_eff
        std::vector<float> g_mod(c.n_pa, 1.0f), eta_mod(c.n_pa, 1.0f);
        if (use_mod) {
            std::vector<float> dot_g(c.n_pa, 0.0f), dot_p(c.n_pa, 0.0f);
            double mean_dg = 0.0;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float dg = 0.0f, dp = 0.0f;
                const float* rg = &r_gain[static_cast<size_t>(i) * D_MOD];
                const float* rp = &r_plast[static_cast<size_t>(i) * D_MOD];
                for (int d = 0; d < D_MOD; ++d) {
                    dg += rg[d] * m_eff[d];
                    dp += rp[d] * m_eff[d];
                }
                dot_g[i] = dg; dot_p[i] = dp;
                mean_dg += dg;
            }
            mean_dg /= c.n_pa;
            double sum_g = 0.0;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                g_mod[i] = std::clamp(std::exp(c.ctx_gain_strength * (dot_g[i] - static_cast<float>(mean_dg))), 0.45f, 1.80f);
                eta_mod[i] = std::clamp(std::exp(c.ctx_plast_strength * dot_p[i]), 0.15f, 2.50f);
                sum_g += g_mod[i];
            }
            float inv_mean_g = static_cast<float>(c.n_pa / std::max(1e-6, sum_g));
            for (uint32_t i = 0; i < c.n_pa; ++i) g_mod[i] = std::clamp(g_mod[i] * inv_mean_g, 0.45f, 1.80f);
        }

        std::atomic<bool> ok{true};
        std::vector<double> err_acc(16, 0.0);
        const uint32_t W = c.w_pa, H = c.h_pa;

        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double local_err = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i];
                float coinc = c.sens_gain * sa_a[i];

                float rec_drive = 0.0f, intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec;
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    uint32_t e = r_base + k, j = pa_rec_src[e];
                    float w = pa_rec_w[e];
                    rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                    intra_a   += w * (pa_xstp[j] * pa_a[j]);
                }
                float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
                float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
                local_err += delta_nov;

                static constexpr float kKern[5][5] = {
                    {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f},
                    {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
                    {0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f},
                    {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
                    {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f}
                };
                static constexpr float kKernSum = 5.2830658f;
                float loc_exc = 0.0f, h_nbr_sum = 0.0f;
                int x0 = static_cast<int>(i % W), y0 = static_cast<int>(i / W);
                for (int dy = -2; dy <= 2; ++dy) {
                    int y = (y0 + dy + static_cast<int>(H)) % static_cast<int>(H);
                    uint32_t row = static_cast<uint32_t>(y) * W;
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int x = (x0 + dx + static_cast<int>(W)) % static_cast<int>(W);
                        uint32_t nb = row + static_cast<uint32_t>(x);
                        loc_exc += kKern[dy + 2][dx + 2] * pa_xstp[nb] * pa_a[nb];
                        if (std::abs(dx) + std::abs(dy) == 1) h_nbr_sum += pa_h[nb];
                    }
                }
                loc_exc = c.loc_exc_gain * (loc_exc / kKernSum);
                float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

                uint32_t cs = pa_chaos[i];
                cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
                pa_chaos[i] = cs;
                float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;

                float hist_damp = 1.0f / (1.0f + c.hist_ior_gain * occ_fast[i] * (1.0f - std::clamp(lp_trace[i] * 4.0f, 0.0f, 0.85f)));
                float endo_in = calm_gate * hist_damp * std::pow(h_loc, 6.0f) * (c.endo_rebound_gain + c.endo_noise_gain * u01);

                float u = pa_a[i], fat_q = pa_q[i];
                float drive = jit * (g_mod[i] * (coinc + endo_in + loc_exc + pred) - global_inh - c.fat_gain * fat_q * fat_q);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (!pa_silence_mask.empty() && pa_silence_mask[i] != 0) un = 0.0f;

                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float hn = std::clamp(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

                occ_fast_n[i] = std::clamp(c.occ_fast_decay * occ_fast[i] + c.occ_fast_rate * un, 0.0f, 1.0f);
                occ_slow_n[i] = std::clamp(c.occ_slow_decay * occ_slow[i] + c.occ_slow_rate * un, 0.0f, 1.0f);
                lp_trace_n[i] = std::clamp(c.lp_ema_decay * lp_trace[i] + (1.0f - c.lp_ema_decay) * delta_nov, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th) * cur_coh;
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                if (!std::isfinite(un) || !std::isfinite(qn) || !std::isfinite(hn) ||
                    !std::isfinite(efn) || !std::isfinite(esn) || !std::isfinite(xn)) {
                    ok.store(false, std::memory_order_relaxed);
                }

                pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

                if (!freeze_plast_control) {
                    float eta_i = eta_mod[i];
                    float post_exc = std::max(0.0f, un - c.post_plast_th) * cur_coh * eta_i;
                    float wc_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec; ++k) wc_sum += pa_rec_w_cons[r_base + k];
                    float cons_headroom = std::clamp(1.0f - wc_sum / c.w_cons_cap_sum, 0.0f, 1.0f);
                    float wf_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        uint32_t e = r_base + k, j = pa_rec_src[e];
                        float wf = pa_rec_w_fast[e], wc = pa_rec_w_cons[e], w = wf + wc;
                        float dwf = -c.w_decay * (wf - c.w_init);
                        if (post_exc > 0.0f) {
                            if (pa_a[j] >= c.pre_quiet_th) {
                                dwf += c.eta_hebb * std::max(0.0f, pa_a[j] - c.pre_quiet_th) * post_exc * std::max(0.0f, c.w_max_hebb - w);
                            } else {
                                float ef = pa_efast[j], es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                                if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                                if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                            }
                            if (w < c.tag_th) dwf -= c.ltd_rate * post_exc * wf;
                        }
                        wf = std::clamp(wf + dwf, 0.0f, c.w_max);
                        if (wf > c.tag_th && cons_headroom > 0.0f) {
                            float dcons = cons_headroom * c.k_cons * (wf - c.tag_th) * std::max(0.0f, c.w_max_cons - wc);
                            wc = std::clamp(wc + dcons, 0.0f, c.w_max_cons);
                            wf = std::max(0.0f, wf - dcons);
                        }
                        // Selective PE-reconsolidation gated by eta_i (context-aligned assemblies revise; untouched contexts stay protected!)
                        if (c.eta_pe_reconsol > 0.0f && has_sens && cur_coh > 0.35f && last_mean_err > 0.015 &&
                            un < 0.06f && wc > 0.005f && pa_a[j] < 0.08f && pa_efast[j] > 0.14f) {
                            wc = std::max(0.0f, wc - c.eta_pe_reconsol * eta_i * (pa_efast[j] - 0.14f) * wc);
                        }
                        if (!std::isfinite(wf) || !std::isfinite(wc)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w_fast[e] = wf; pa_rec_w_cons[e] = wc; wf_sum += wf;
                    }
                    if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
                        float sc = c.w_budget_fast / wf_sum;
                        for (uint32_t k = 0; k < c.k_rec; ++k) pa_rec_w_fast[r_base + k] *= sc;
                    }
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        uint32_t e = r_base + k;
                        pa_rec_w[e] = std::clamp(pa_rec_w_cons[e] + pa_rec_w_fast[e], 0.0f, c.w_max);
                    }
                }
            }
            err_acc[tid % 16] += local_err;
        });

        double err_sum = 0.0;
        for (double v : err_acc) err_sum += v;
        last_mean_err = err_sum / c.n_pa;

        float nu_obs = std::clamp(static_cast<float>(last_mean_err) * c.nu_scale, 0.0f, 1.0f);
        if (last_sens_active) {
            nu_ema = 0.88f * nu_ema + 0.12f * nu_obs;
            float match_gate = std::clamp((sens_match - 0.12f) / 0.18f, 0.05f, 1.0f);
            float nov_gate = std::clamp(1.0f - (nu_ema - c.nu_coh_th) / c.nu_coh_span, 0.10f, 1.0f);
            coh_gate = match_gate * nov_gate;
        } else {
            nu_ema *= 0.96f;
            coh_gate = 1.0f;
        }

        sa_a.swap(sa_a_n);
        pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        occ_fast.swap(occ_fast_n); occ_slow.swap(occ_slow_n); lp_trace.swap(lp_trace_n);
        for (int k = 0; k < 3; ++k) expr_occ[k] *= c.expr_occ_decay;

        // Update Sanger-Oja P_ctx, m(t), and receptor vectors r_gain / r_plast (unsupervised!)
        if (mod_mode == ModMode::SANGER_MOD) {
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                a_bar[i] = 0.985f * a_bar[i] + 0.015f * pa_a[i];
                a_fast[i] = 0.70f * a_fast[i] + 0.30f * pa_a[i];
            }
            pe_fast = 0.80f * pe_fast + 0.20f * nu_obs;
            pe_slow = 0.96f * pe_slow + 0.04f * nu_obs;
            float lp = std::clamp((pe_slow - pe_fast) * 4.0f, -1.0f, 1.0f);
            float novelty = std::clamp(static_cast<float>(sens_nov / c.n_pa) * 8.0f, 0.0f, 1.0f);

            static constexpr float alpha_m[D_MOD] = {0.32f, 0.22f, 0.14f, 0.08f, 0.04f, 0.02f};
            std::array<float, D_MOD> y_proj{};
            for (int d = 0; d < D_MOD; ++d) {
                double proj = 0.0;
                const float* p_row = &p_ctx[static_cast<size_t>(d) * c.n_pa];
                for (uint32_t i = 0; i < c.n_pa; ++i) proj += p_row[i] * (pa_a[i] - a_bar[i]);
                y_proj[d] = static_cast<float>(proj);
                float drive_d = 1.6f * y_proj[d];
                if (d == 0) drive_d += 0.3f * (novelty - 0.05f);
                else if (d == 1) drive_d += 0.25f * (cur_coh - 0.5f);
                else if (d == 2) drive_d += 0.3f * (nu_obs - 0.1f);
                else if (d == 3) drive_d += 0.25f * lp;
                m_ctx[d] = std::clamp((1.0f - alpha_m[d]) * m_ctx[d] + alpha_m[d] * drive_d, -2.0f, 2.0f);
            }

            if (!freeze_plast_control && has_sens && cur_coh > 0.35f) {
                for (uint32_t i = 0; i < c.n_pa; ++i) {
                    float xi = pa_a[i] - a_bar[i];
                    if (std::abs(xi) < 0.03f) continue;
                    float recon = 0.0f;
                    for (int d = 0; d < D_MOD; ++d) {
                        size_t idx = static_cast<size_t>(d) * c.n_pa + i;
                        recon += y_proj[d] * p_ctx[idx];
                        p_ctx[idx] = std::clamp(p_ctx[idx] + c.sanger_eta * y_proj[d] * (xi - recon), -0.5f, 0.5f);
                    }
                    for (int d = 0; d < D_MOD; ++d) {
                        size_t ridx = static_cast<size_t>(i) * D_MOD + d;
                        r_gain[ridx] = std::clamp(r_gain[ridx] + c.rec_eta * xi * m_ctx[d] - 0.0008f * r_gain[ridx], -1.8f, 1.8f);
                        r_plast[ridx] = std::clamp(r_plast[ridx] + c.rec_eta * xi * m_ctx[d] - 0.0008f * r_plast[ridx], -2.0f, 2.0f);
                    }
                }
                for (int d = 0; d < D_MOD; ++d) {
                    double n2 = 1e-8;
                    for (uint32_t i = 0; i < c.n_pa; ++i) {
                        float v = p_ctx[static_cast<size_t>(d) * c.n_pa + i];
                        n2 += v * v;
                    }
                    if (n2 > 1.2 || n2 < 0.8) {
                        float inv = static_cast<float>(1.0 / std::sqrt(n2));
                        for (uint32_t i = 0; i < c.n_pa; ++i) p_ctx[static_cast<size_t>(d) * c.n_pa + i] *= inv;
                    }
                }
            }
        }

        step_count++;

        if (has_sens || last_sens_active) speak_cooldown = std::max(speak_cooldown, 20);
        if (enable_express && !has_sens && !last_sens_active && mean_pa < 0.085f && cur_coh > 0.50f) {
            std::array<float, 3> a_cos = {
                cosine_pa(img_protos[0]), cosine_pa(img_protos[3]), cosine_pa(img_protos[6])
            };
            for (int m = 0; m < 3; ++m) pre_trace[m] = std::max(c.speak_pre_decay * pre_trace[m], a_cos[m]);
            if (speak_cooldown > 0) {
                speak_cooldown--;
            } else {
                std::array<float, 3> c_raw = {
                    cosine_pa(txt_protos[2]), cosine_pa(txt_protos[5]), cosine_pa(txt_protos[8])
                };
                std::array<float, 3> c_fam = {
                    familiarity_score(txt_protos[2]), familiarity_score(txt_protos[5]), familiarity_score(txt_protos[8])
                };
                std::array<float, 3> c_sal{};
                for (int k = 0; k < 3; ++k) {
                    c_sal[k] = c_raw[k] / (1.0f + c.fam_supp_gain * std::max(0.0f, c_fam[k] - 0.08f) + c.expr_ior_gain * expr_occ[k]);
                }
                int best_c = -1; float best_cv = -1.0f, second_cv = -1.0f;
                for (int k = 0; k < 3; ++k) {
                    if (c_sal[k] > best_cv) { second_cv = best_cv; best_cv = c_sal[k]; best_c = k; }
                    else if (c_sal[k] > second_cv) second_cv = c_sal[k];
                }
                if (best_c >= 0 && best_cv > c.speak_th && (best_cv - second_cv) > c.speak_margin) {
                    int best_a = 0; float best_av = -1.0f, second_av = -1.0f;
                    for (int m = 0; m < 3; ++m) {
                        if (pre_trace[m] > best_av) { second_av = best_av; best_av = pre_trace[m]; best_a = m; }
                        else if (pre_trace[m] > second_av) second_av = pre_trace[m];
                    }
                    if (best_av > c.pre_th && (best_av - second_av) > c.pre_margin) {
                        utterances.push_back({step_count, best_a, best_c, best_cv});
                        expr_occ[best_c] = std::min(5.0f, expr_occ[best_c] + 1.0f);
                        speak_cooldown = c.speak_refract;
                        pre_trace = {0.0f, 0.0f, 0.0f};
                    }
                }
            }
        }

        return ok.load(std::memory_order_relaxed);
    }
};

struct WorldEvent { int item_idx = -1; int role_id = -1; bool is_text = false; };

struct ContinuousWorld {
    static constexpr uint32_t PERIOD_P1 = 24;
    static constexpr uint32_t PERIOD_P2 = 84;
    std::array<uint32_t, 3> phase{0, 0, 0};
    int stage = 0;
    bool regime_shift_mode = false;
    bool routine_only = false;
    std::array<std::vector<int>, 9> role_tr;
    std::vector<std::vector<float>> tv_vecs;
    std::array<int, 3> cur_idx{0, 0, 0};

    void init(const ClipModalDataset& ds, Rng& wr, bool routine_mode, bool reg_shift) {
        routine_only = routine_mode; regime_shift_mode = reg_shift;
        stage = 0; phase = {0, 0, 0};
        for (int r = 0; r < 9; ++r) role_tr[r].clear();
        for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 1) role_tr[ds.role_ids[i]].push_back(i);
        tv_vecs.resize(32);
        for (int k = 0; k < 32; ++k) {
            tv_vecs[k].assign(ds.dim * 2, 0.0f);
            double n2 = 0.0;
            for (int d = 0; d < ds.dim * 2; ++d) { float v = wr.uniform_f(-1.0f, 1.0f); tv_vecs[k][d] = v; n2 += v * v; }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < ds.dim * 2; ++d) tv_vecs[k][d] *= inv;
        }
    }

    const float* step(const ClipModalDataset& ds, int port, Rng& wr, WorldEvent& ev) {
        ev = {-1, -1, false};
        if (port < 0 || port >= 3) return nullptr;
        uint32_t period = ((!regime_shift_mode && !routine_only && port == 1 && stage == 1) ||
                           (regime_shift_mode && port < 2 && stage == 1)) ? PERIOD_P2 : PERIOD_P1;
        uint32_t ph = phase[port];
        phase[port] = (ph + 1) % period;
        if (ph == 0) {
            if (port == 0) cur_idx[0] = wr.randint(1000000);
            else if (port == 1) cur_idx[1] = wr.randint(1000000);
            else cur_idx[2] = wr.randint(32);
        }
        if (port == 2) {
            if (ph % 12 == 0) cur_idx[2] = wr.randint(32);
            ev = {cur_idx[2], -1, false};
            return tv_vecs[cur_idx[2]].data();
        }
        if (routine_only) {
            int k = (port == 0) ? cur_idx[0] : cur_idx[1];
            if (ph < 8)  { int idx = role_tr[6][k % role_tr[6].size()]; ev = {idx, 6, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            if (ph < 16) { int idx = role_tr[7][k % role_tr[7].size()]; ev = {idx, 7, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            int idx = role_tr[8][k % role_tr[8].size()]; ev = {idx, 8, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        }
        if (!regime_shift_mode) {
            if (port == 0) {
                if (ph < 8)  { int idx = role_tr[6][cur_idx[0] % role_tr[6].size()]; ev = {idx, 6, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 16) { int idx = role_tr[7][cur_idx[0] % role_tr[7].size()]; ev = {idx, 7, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                int idx = role_tr[8][cur_idx[0] % role_tr[8].size()]; ev = {idx, 8, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            if (stage == 0) {
                bool use_c2 = (cur_idx[1] % 2 == 1);
                int r_b = use_c2 ? 4 : 1, r_c = use_c2 ? 5 : 2;
                if (ph < 8)  { int idx = role_tr[r_b][cur_idx[1] % role_tr[r_b].size()]; ev = {idx, r_b, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 16) { int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()]; ev = {idx, r_c, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()]; ev = {idx, r_c, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            } else {
                if (ph < 10) { int idx = role_tr[0][cur_idx[1] % role_tr[0].size()]; ev = {idx, 0, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 20) { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph >= 24 && ph < 34) { int idx = role_tr[3][cur_idx[1] % role_tr[3].size()]; ev = {idx, 3, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                return nullptr;
            }
        } else {
            if (port == 0) {
                if (stage == 0) {
                    if (ph < 8)  { int idx = role_tr[4][cur_idx[0] % role_tr[4].size()]; ev = {idx, 4, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 16) { int idx = role_tr[5][cur_idx[0] % role_tr[5].size()]; ev = {idx, 5, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    int idx = role_tr[5][cur_idx[0] % role_tr[5].size()]; ev = {idx, 5, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
                } else if (stage == 1) {
                    if (ph < 10) { int idx = role_tr[3][cur_idx[0] % role_tr[3].size()]; ev = {idx, 3, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 20) { int idx = role_tr[4][cur_idx[0] % role_tr[4].size()]; ev = {idx, 4, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    return nullptr;
                } else {
                    if (ph % 12 == 0) cur_idx[2] = wr.randint(32);
                    ev = {cur_idx[2], -1, false};
                    return tv_vecs[cur_idx[2]].data();
                }
            } else {
                if (stage == 0) {
                    if (ph < 8)  { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 16) { int idx = role_tr[2][cur_idx[1] % role_tr[2].size()]; ev = {idx, 2, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    int idx = role_tr[2][cur_idx[1] % role_tr[2].size()]; ev = {idx, 2, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
                } else if (stage == 1) {
                    if (ph < 10) { int idx = role_tr[0][cur_idx[1] % role_tr[0].size()]; ev = {idx, 0, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 20) { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    return nullptr;
                } else {
                    if (cur_idx[1] % 2 == 0) {
                        if (ph < 8)  { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        if (ph < 16) { int idx = role_tr[8][cur_idx[1] % role_tr[8].size()]; ev = {idx, 8, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        int idx = role_tr[8][cur_idx[1] % role_tr[8].size()]; ev = {idx, 8, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
                    } else {
                        if (ph < 10) { int idx = role_tr[0][cur_idx[1] % role_tr[0].size()]; ev = {idx, 0, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        if (ph < 20) { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        return nullptr;
                    }
                }
            }
        }
    }
};

static double eval_probe_margin(const ContinuumState& base_st, PersistentPool& pool,
                                const std::vector<float>& cue_pat,
                                const std::vector<float>& tgt_proto,
                                const std::vector<float>& foil_proto,
                                int silence_role, bool* out_finite) {
    ContinuumState st = base_st;
    st.zero_fast_state_only();
    std::fill(st.pa_silence_mask.begin(), st.pa_silence_mask.end(), uint8_t{0});
    if (silence_role >= 0) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.img_protos[silence_role][i] > 0.05f) st.pa_silence_mask[i] = 1;
        }
    }
    double best_tgt = 0.0, best_foil = 0.0;
    for (int t = 0; t < 32; ++t) {
        const std::vector<float>* pat = (t < 10) ? &cue_pat : nullptr;
        bool ok = st.step(pool, pat, 0.35f, true, ModMode::SCALAR_PE, false);
        if (!ok && out_finite) *out_finite = false;
        if (t >= 8) {
            best_tgt = std::max(best_tgt, static_cast<double>(st.cosine_pa(tgt_proto)));
            best_foil = std::max(best_foil, static_cast<double>(st.cosine_pa(foil_proto)));
        }
    }
    return best_tgt - best_foil;
}

struct RegimeMetrics {
    std::string arm;
    uint64_t seed = 0;
    double s1_cutb_old = 0.0;
    double s1_a2c2 = 0.0;
    double s2_rev_cutb = 0.0;
    double s2_a2c2 = 0.0;
    double s2_new_prec = 0.0;
    double s2_new_rec = 0.0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static RegimeMetrics run_regime_arm(const ClipModalDataset& ds, PersistentPool& pool,
                                    uint64_t seed, const std::string& arm_name, ModMode mod_mode, float eta_pe) {
    const int T_P1A = 2400, T_P1B = 2400, T_SIL = 1200, T_P2 = 3600;
    ContinuumConfig cfg;
    cfg.eta_pe_reconsol = eta_pe;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 16.0f; pg_cfg.I_rest = 0.18f; pg_cfg.w_hab = 0.70f;
    pg_cfg.eta_hab = 0.012f; pg_cfg.dishab_gain = 2.80f;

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

    Rng wr(seed ^ 0x9988776655443322ULL), ar(seed ^ 0x123456789abcdef0ULL);
    ContinuousWorld world;
    world.init(ds, wr, false, true);

    std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
    std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
    for (int i = 0; i < ds.n_total; ++i) {
        enc_img[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
        enc_txt[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
    }
    for (int k = 0; k < 32; ++k) enc_tv[k] = st.encode_sensory_kwta(world.tv_vecs[k].data(), &match_tv[k]);

    bool all_finite = true;
    uint64_t idle_sw = 0;
    auto run_ticks = [&](int n_ticks, bool is_silent) {
        uint64_t sw0 = st.sensory_writes;
        for (int t = 0; t < n_ticks; ++t) {
            int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
            const std::vector<float>* pat_ptr = nullptr;
            float s_match = 0.0f;
            if (!is_silent && chosen != 3) {
                WorldEvent ev;
                const float* raw_feat = world.step(ds, chosen, wr, ev);
                if (raw_feat != nullptr && ev.item_idx >= 0) {
                    if (ev.role_id < 0) { pat_ptr = &enc_tv[ev.item_idx]; s_match = match_tv[ev.item_idx]; }
                    else if (ev.is_text) { pat_ptr = &enc_txt[ev.item_idx]; s_match = match_txt[ev.item_idx]; }
                    else { pat_ptr = &enc_img[ev.item_idx]; s_match = match_img[ev.item_idx]; }
                }
            }
            if (!st.step(pool, pat_ptr, s_match, false, mod_mode, true)) all_finite = false;
        }
        if (is_silent) idle_sw += (st.sensory_writes - sw0);
    };

    world.stage = 0; run_ticks(T_P1A, false);
    world.stage = 1; run_ticks(T_P1B, false);
    run_ticks(T_SIL, true);

    std::array<std::vector<int>, 9> role_te;
    for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 0) role_te[ds.role_ids[i]].push_back(i);
    auto encode_test_img = [&](int role, int k_idx) {
        int id = role_te[role][k_idx % role_te[role].size()];
        return st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(id) * (ds.dim * 2)]);
    };

    RegimeMetrics res;
    res.arm = arm_name; res.seed = seed;
    for (int k = 0; k < 4; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_a2 = encode_test_img(3, k);
        res.s1_cutb_old += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[8], 1, &all_finite);
        res.s1_a2c2     += eval_probe_margin(st, pool, p_a2, st.txt_protos[5], st.txt_protos[2], 4, &all_finite);
    }
    res.s1_cutb_old /= 4.0; res.s1_a2c2 /= 4.0;

    world.stage = 2; run_ticks(T_P2, false);
    size_t u_before_s2 = st.utterances.size();
    run_ticks(T_SIL, true);

    for (int k = 0; k < 4; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_a2 = encode_test_img(3, k);
        res.s2_rev_cutb += eval_probe_margin(st, pool, p_a1, st.txt_protos[8], st.txt_protos[2], 1, &all_finite);
        res.s2_a2c2     += eval_probe_margin(st, pool, p_a2, st.txt_protos[5], st.txt_protos[2], 4, &all_finite);
    }
    res.s2_rev_cutb /= 4.0; res.s2_a2c2 /= 4.0;
    int s2_cnt = 0, s2_new = 0;
    for (size_t i = u_before_s2; i < st.utterances.size(); ++i) {
        s2_cnt++;
        if (st.utterances[i].precursor == 0 && st.utterances[i].consequence == 2) s2_new++;
    }
    res.s2_new_prec = (s2_cnt > 0) ? static_cast<double>(s2_new) / s2_cnt : 0.0;
    res.s2_new_rec = (s2_new > 0) ? 1.0 : 0.0;
    res.idle_sw = idle_sw;
    res.finite_audit = all_finite;
    return res;
}

static std::string get_commit_sha() {
    FILE* pipe = popen("git rev-parse --short HEAD 2>/dev/null", "r");
    if (!pipe) return "unknown";
    char buf[64];
    std::string sha = "unknown";
    if (fgets(buf, sizeof(buf), pipe)) {
        sha = buf;
        while (!sha.empty() && (sha.back() == '\n' || sha.back() == '\r')) sha.pop_back();
    }
    pclose(pipe);
    return sha;
}

} // namespace so07_c1_v2_mod

int main(int argc, char** argv) {
    using namespace so07_c1_v2_mod;
    bool holdout_mode = false;
    uint64_t single_seed = 0;
    std::string out_json = "/tmp/so07_c1v2_mod_disc.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--holdout") holdout_mode = true;
        else if (a == "--seed" && i + 1 < argc) single_seed = std::stoull(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    const char* home = std::getenv("HOME");
    std::string base_cache = std::string(home ? home : "/tmp") + "/.cache/synaptic-continuum/SO06";
    ClipModalDataset ds;
    if (!ds.load(base_cache + "/s3_vision_cache")) {
        std::fprintf(stderr, "Failed to load CLIP cache\n");
        return 1;
    }

    PersistentPool pool(8);
    std::vector<uint64_t> seeds;
    if (single_seed > 0) seeds = {single_seed};
    else if (holdout_mode) seeds = {107201ULL, 107202ULL, 107203ULL, 107204ULL, 107205ULL, 107206ULL, 107207ULL, 107208ULL};
    else seeds = {17001ULL, 17002ULL, 17003ULL, 17004ULL};

    struct ArmDef { std::string name; ModMode mode; float eta_pe; };
    std::vector<ArmDef> arms = {
        {"C1_V2_SANGER_MOD",  ModMode::SANGER_MOD,  2.40f},
        {"C1_V2_SCALAR_PE",   ModMode::SCALAR_PE,   2.40f},
        {"C1_V2_SHUFFLED_M",  ModMode::SHUFFLED_M,  2.40f},
        {"C1_V2_NO_RECONSOL", ModMode::NO_RECONSOL, 0.00f}
    };

    auto t0 = std::chrono::steady_clock::now();
    std::string sha = get_commit_sha();
    std::printf("=== SO-07 C1-v2 + Sanger-Oja Epoch 2 (%s, N=8192, n=%zu, sha=%s) ===\n",
                holdout_mode ? "SEALED_HOLDOUT" : "DISCOVERY", seeds.size(), sha.c_str());

    std::vector<std::vector<RegimeMetrics>> all_res(arms.size());
    for (uint64_t seed : seeds) {
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            auto r = run_regime_arm(ds, pool, seed, arms[ai].name, arms[ai].mode, arms[ai].eta_pe);
            all_res[ai].push_back(r);
            std::printf("  seed=%llu %-18s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f prec=%.2f rec=%.2f fin=%d\n",
                        (unsigned long long)seed, r.arm.c_str(),
                        r.s1_cutb_old, r.s1_a2c2, r.s2_rev_cutb, r.s2_a2c2, r.s2_new_prec, r.s2_new_rec, r.finite_audit ? 1 : 0);
            std::fflush(stdout);
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"model\": \"C1-v2-SangerMod\",\n  \"split\": \"" << (holdout_mode ? "holdout" : "discovery")
       << "\",\n  \"commit_sha\": \"" << sha << "\",\n  \"wall_s\": " << wall_s << ",\n  \"arms\": [\n";
    for (size_t ai = 0; ai < all_res.size(); ++ai) {
        const auto& v = all_res[ai];
        double m1=0, m1a=0, m2r=0, m2a=0, mp=0, mr=0;
        uint64_t misw = 0;
        bool fin = true;
        for (const auto& r : v) {
            m1 += r.s1_cutb_old; m1a += r.s1_a2c2; m2r += r.s2_rev_cutb; m2a += r.s2_a2c2;
            mp += r.s2_new_prec; mr += r.s2_new_rec; misw += r.idle_sw; fin = fin && r.finite_audit;
        }
        double n = static_cast<double>(v.size());
        m1/=n; m1a/=n; m2r/=n; m2a/=n; mp/=n; mr/=n;
        std::printf("  MEAN %-18s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f prec=%.2f rec=%.2f fin=%d\n",
                    v[0].arm.c_str(), m1, m1a, m2r, m2a, mp, mr, fin ? 1 : 0);
        js << "    {\"arm\": \"" << v[0].arm << "\", \"s1_cutb_old\": " << m1 << ", \"s1_a2c2\": " << m1a
           << ", \"s2_rev_cutb\": " << m2r << ", \"s2_a2c2\": " << m2a
           << ", \"s2_new_prec\": " << mp << ", \"s2_new_rec\": " << mr
           << ", \"idle_sw\": " << misw << ", \"finite_audit\": " << (fin ? "true" : "false")
           << ", \"per_seed\": [";
        for (size_t si = 0; si < v.size(); ++si) {
            const auto& r = v[si];
            js << "{\"seed\": " << r.seed << ", \"s1_cutb_old\": " << r.s1_cutb_old
               << ", \"s1_a2c2\": " << r.s1_a2c2 << ", \"s2_rev_cutb\": " << r.s2_rev_cutb
               << ", \"s2_a2c2\": " << r.s2_a2c2 << ", \"s2_new_prec\": " << r.s2_new_prec
               << ", \"s2_new_rec\": " << r.s2_new_rec << ", \"idle_sw\": " << r.idle_sw
               << ", \"finite_audit\": " << (r.finite_audit ? "true" : "false") << "}";
            if (si + 1 < v.size()) js << ",";
        }
        js << "]}" << (ai + 1 < all_res.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::ofstream ofs(out_json);
    ofs << js.str();
    std::printf("Wrote %s in %.2f s\n", out_json.c_str(), wall_s);
    return 0;
}
