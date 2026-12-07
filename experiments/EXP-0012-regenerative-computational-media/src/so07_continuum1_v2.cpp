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

namespace so07_continuum1_v2 {

using exp0012::ClipModalDataset;
using exp0012::PersistentPool;
using exp0012::Rng;

// ============================================================================
// CONTINUUM-1 v2 (SO-07 Track 1A):
//   - Zero host allow_speak / is_idle_window / hazard_learned scaffolding
//   - Pool_G ticks continuously across BOTH mixed sensory arrivals & silence
//   - BC -> AB ordering with >= 72-step ITI (eliminates wrap-around confounds)
//   - Preserves unmasked 2-hop alongside 1-hop / C2T
//   - History-sensitive modulation (eLife 2023 IOR + Oudeyer LP)
//   - Sensory-PE mismatch reconsolidation for regime shifts
//   - Full checked checkpoint/resume with live world cursor
//   - Fair baselines (Graph-Transition-Agent with 2-hop materialization + emission,
//     Recurrent-Linear-Agent with rollout + emission, same-history NO_IDLE_LITERAL)
//   - --dump-states <path> export for Track 2 (latent-express)
// ============================================================================

struct ContinuumConfig {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 640;

    // L_sens coherence & predictability filter
    float sens_gain = 1.90f;
    float kappa_pred = 2.10f;
    float nu_scale = 14.0f;
    float nu_coh_th = 0.36f;
    float nu_coh_span = 0.24f;

    // Two-compartment non-destructive plasticity (w_cons_leak == 0!)
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.040f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 3.60f; // Increased from 2.40 to prevent 2-hop starvation
    float tag_th = 0.025f;
    float k_cons = 0.055f;        // Faster consolidation of 1-hop & B->C links
    float w_budget_fast = 1.25f;
    float w_decay = 0.00002f;     // Gentle decay so unmasked 2-hop is preserved

    // Sensory-PE mismatch reconsolidation (for regime shifts)
    float eta_pe_reconsol = 0.0f;

    // Eligibility traces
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

    // L_assoc continuous dynamics (ALWAYS ON)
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

    // Endogenous rebound (self-gated by calm_gate * sens_supp, NO host switch!)
    float endo_rebound_gain = 0.46f;
    float endo_noise_gain = 0.28f;
    float h_recov = 0.011f;
    float h_deplete = 0.15f;
    float sham_endo_scale = 3.50f;

    // History-sensitive modulation (Seed D: eLife 2023 IOR + Oudeyer LP)
    float occ_fast_decay = 0.985f;
    float occ_fast_rate = 0.040f;
    float occ_slow_decay = 0.996f;
    float occ_slow_rate = 0.012f;
    float lp_ema_decay = 0.97f;
    float hist_ior_gain = 1.40f;
    float expr_occ_decay = 0.992f;
    float expr_ior_gain = 0.18f;
    float fam_supp_gain = 2.60f; // Suppresses over-familiar routine expression without role-ID hardcoding!

    // Endogenous Speak/Express readout (NO host allow_speak / is_idle_window / hazard_learned!)
    float speak_pre_decay = 0.86f;
    float speak_th = 0.165f;
    float speak_margin = 0.035f;
    float pre_th = 0.165f;
    float pre_margin = 0.030f;
    int speak_refract = 45;
};

enum class IdleMode {
    INTACT = 0,
    NO_IDLE_LITERAL,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    WEIGHT_TRANSPLANT,
    FREEZE_PLAST_ALL,
    FREEZE_PLAST_SILENT,
    SHUFFLED_READOUT,
    ROUTINE_QUIET,
    NO_HIST,
    LOCAL_FATIGUE_ONLY,
    SHUFFLED_HIST
};

struct SilentUtterance {
    uint64_t tick = 0;
    int precursor = -1;    // 0:A1, 1:A2, 2:A3
    int consequence = -1;  // 0:C1, 1:C2, 2:C3
    float score = 0.0f;
    float margin = 0.0f;
    float fam_score = 0.0f;
};

struct ContinuumState {
    ContinuumConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    int32_t feat_dim = 1024;

    // Sensory lamina L_sens
    std::vector<float> W_sens;
    std::vector<float> sa_a, sa_a_n;
    double last_mean_err = 0.0;
    float nu_ema = 0.0f;
    float coh_gate = 1.0f;
    bool last_sens_active = false;

    // Associative lamina L_assoc
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> pa_silence_mask;

    // History-sensitive modulation traces (Seed D)
    std::vector<float> occ_fast, occ_slow, occ_fast_n, occ_slow_n;
    std::vector<float> lp_trace, lp_trace_n;
    std::vector<uint32_t> hist_perm;
    std::array<float, 3> expr_occ{0.0f, 0.0f, 0.0f};

    // Role prototypes in L_assoc space (observer readout interface)
    std::array<std::vector<float>, 9> img_protos;
    std::array<std::vector<float>, 9> txt_protos;

    // Endogenous Speak/Express readout state (NO hazard_learned!)
    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f}; // A1, A2, A3 warm precursor trace
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;
    std::vector<uint32_t> readout_perm;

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

        hist_perm.resize(c.n_pa);
        std::iota(hist_perm.begin(), hist_perm.end(), 0u);
        for (uint32_t i = c.n_pa - 1; i > 0; --i) {
            uint32_t j = rng.randint(i + 1);
            std::swap(hist_perm[i], hist_perm[j]);
        }

        pg.init(pg_cfg, rng, 4); // 0:Familiar, 1:Learnable, 2:NoisyTV, 3:Rest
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
                for (int d = 0; d < feat_dim; ++d) {
                    mean_img[d] /= cnt;
                    mean_txt[d] /= cnt;
                }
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

    float cosine_pa(const std::vector<float>& proto, bool use_perm = false) const {
        double dot = 0.0, na = 0.0, np = 0.0;
        const bool perm_ok = use_perm && readout_perm.size() == cfg.n_pa;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float a = pa_a[perm_ok ? readout_perm[i] : i], p = proto[i];
            dot += static_cast<double>(a) * p;
            na += static_cast<double>(a) * a;
            np += static_cast<double>(p) * p;
        }
        return (na > 1e-12 && np > 1e-12) ? static_cast<float>(dot / std::sqrt(na * np)) : 0.0f;
    }

    float fast_salience_score(const std::vector<float>& proto) const {
        double wf_sum = 0.0, wt_sum = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float p = proto[i];
            if (p > 0.05f) {
                uint32_t r_base = i * cfg.k_rec;
                for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                    float wf = pa_rec_w_fast[r_base + k];
                    float wc = pa_rec_w_cons[r_base + k];
                    wf_sum += p * wf;
                    wt_sum += p * (wf + wc);
                }
            }
        }
        return (wt_sum > 1e-12) ? static_cast<float>(wf_sum / wt_sum) : 0.0f;
    }

    float familiarity_score(const std::vector<float>& proto) const {
        double dot = 0.0, np = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float p = proto[i];
            if (p > 0.0f) {
                dot += static_cast<double>(occ_slow[i]) * p;
                np += static_cast<double>(p);
            }
        }
        return (np > 1e-12) ? static_cast<float>(dot / np) : 0.0f;
    }

    // ONE single continuous update law at EVERY tick t = 1..T_end!
    // ZERO host allow_speak / is_idle_window / hazard_learned!
    bool step(PersistentPool& pool, const std::vector<float>* sens_pat, float sens_match,
              bool cut_endo_control, bool cut_inter_control, bool freeze_plast_control,
              bool shuffle_readout = false, IdleMode hist_mode = IdleMode::INTACT,
              bool enable_express = true) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) sensory_writes++;

        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float drive = has_sens ? (*sens_pat)[i] : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
        }
        const float global_sens = static_cast<float>(sa_sum_all / c.n_pa);
        last_sens_active = (global_sens > 0.015f);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float mean_pa = static_cast<float>(mean_a_sum / c.n_pa);
        const float global_inh = c.g_inh * mean_pa;

        // Self-gated endogenous rebound: suppressed naturally by sensory presence and high activity
        const float sens_supp = std::exp(-28.0f * global_sens);
        const float calm_gate = std::clamp(1.0f - (mean_pa - 0.042f) / 0.030f, 0.0f, 1.0f) * sens_supp;

        const float cur_coh = coh_gate;
        const bool use_hist = (hist_mode != IdleMode::NO_HIST && hist_mode != IdleMode::LOCAL_FATIGUE_ONLY);
        const bool use_shuf_hist = (hist_mode == IdleMode::SHUFFLED_HIST);
        const bool use_local_fat = (hist_mode != IdleMode::NO_HIST);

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
                if (!cut_inter_control) {
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        uint32_t e = r_base + k, j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                        intra_a   += w * (pa_xstp[j] * pa_a[j]);
                    }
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

                // History-sensitive IOR + LP modulation (eLife 2023 / Oudeyer LP)
                float hist_damp = 1.0f;
                if (use_hist) {
                    uint32_t hi_idx = use_shuf_hist ? hist_perm[i] : i;
                    float lp_protect = std::clamp(lp_trace[hi_idx] * 4.0f, 0.0f, 0.85f);
                    hist_damp = 1.0f / (1.0f + c.hist_ior_gain * occ_fast[hi_idx] * (1.0f - lp_protect));
                }

                float endo_in = 0.0f;
                if (!cut_endo_control) {
                    float sc = cut_inter_control ? c.sham_endo_scale : 1.0f;
                    endo_in = calm_gate * sc * hist_damp * std::pow(h_loc, 6.0f) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
                }

                float u = pa_a[i], fat_q = use_local_fat ? pa_q[i] : 0.0f;
                float drive = jit * (coinc + endo_in + loc_exc + pred - global_inh - c.fat_gain * fat_q * fat_q);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (!pa_silence_mask.empty() && pa_silence_mask[i] != 0) un = 0.0f;

                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float hn = std::clamp(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

                // Update multi-timescale occupancy & LP traces
                occ_fast_n[i] = std::clamp(c.occ_fast_decay * occ_fast[i] + c.occ_fast_rate * un, 0.0f, 1.0f);
                occ_slow_n[i] = std::clamp(c.occ_slow_decay * occ_slow[i] + c.occ_slow_rate * un, 0.0f, 1.0f);
                lp_trace_n[i] = std::clamp(c.lp_ema_decay * lp_trace[i] + (1.0f - c.lp_ema_decay) * delta_nov, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th) * cur_coh;
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                if (!std::isfinite(un) || !std::isfinite(qn) || !std::isfinite(hn) ||
                    !std::isfinite(efn) || !std::isfinite(esn) || !std::isfinite(xn) ||
                    !std::isfinite(occ_fast_n[i]) || !std::isfinite(occ_slow_n[i])) {
                    ok.store(false, std::memory_order_relaxed);
                }

                pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

                if (!freeze_plast_control) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th) * cur_coh;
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
                        // Sensory-PE mismatch reconsolidation: fires when sensory is coherent and active,
                        // cue j just ended (pa_a[j] < 0.08) with warm trace (pa_efast[j] > 0.14) while
                        // an unexpected outcome is present (global_sens > 0.02) and this cell is silent (un < 0.06).
                        if (c.eta_pe_reconsol > 0.0f && has_sens && cur_coh > 0.35f && last_mean_err > 0.015 &&
                            un < 0.06f && wc > 0.005f && pa_a[j] < 0.08f && pa_efast[j] > 0.14f) {
                            wc = std::max(0.0f, wc - c.eta_pe_reconsol * (pa_efast[j] - 0.14f) * wc);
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
        step_count++;

        if (has_sens || last_sens_active) {
            speak_cooldown = std::max(speak_cooldown, 20);
        }
        // Endogenous Speak/Express readout:
        // Gates purely on internal state (no sensory input, calm global activity, coherent state)
        // NO host allow_speak / is_idle_window, NO hazard_learned, NO best_c < 2!
        if (enable_express && !has_sens && !last_sens_active && mean_pa < 0.085f && cur_coh > 0.50f) {
            std::array<float, 3> a_cos = {
                cosine_pa(img_protos[0], shuffle_readout), // A1
                cosine_pa(img_protos[3], shuffle_readout), // A2
                cosine_pa(img_protos[6], shuffle_readout)  // A3
            };
            for (int m = 0; m < 3; ++m) {
                pre_trace[m] = std::max(c.speak_pre_decay * pre_trace[m], a_cos[m]);
            }
            if (speak_cooldown > 0) {
                speak_cooldown--;
            } else {
                std::array<float, 3> c_raw = {
                    cosine_pa(txt_protos[2], shuffle_readout), // C1
                    cosine_pa(txt_protos[5], shuffle_readout), // C2
                    cosine_pa(txt_protos[8], shuffle_readout)  // C3
                };
                // History-sensitive modulation of expression salience:
                // Penalizes over-familiar routine patterns (high occ_slow) and recently repeated emissions (expr_occ)
                std::array<float, 3> c_fam = {
                    familiarity_score(txt_protos[2]),
                    familiarity_score(txt_protos[5]),
                    familiarity_score(txt_protos[8])
                };
                std::array<float, 3> c_sal{};
                for (int k = 0; k < 3; ++k) {
                    float mod = 1.0f;
                    if (use_hist) {
                        mod = 1.0f / (1.0f + c.fam_supp_gain * std::max(0.0f, c_fam[k] - 0.08f) + c.expr_ior_gain * expr_occ[k]);
                    }
                    c_sal[k] = c_raw[k] * mod;
                }
                int best_c = -1;
                float best_cv = -1.0f, second_cv = -1.0f;
                for (int k = 0; k < 3; ++k) {
                    if (c_sal[k] > best_cv) { second_cv = best_cv; best_cv = c_sal[k]; best_c = k; }
                    else if (c_sal[k] > second_cv) { second_cv = c_sal[k]; }
                }
                if (best_c >= 0 && best_cv > c.speak_th && (best_cv - second_cv) > c.speak_margin) {
                    int best_a = 0;
                    float best_av = -1.0f, second_av = -1.0f;
                    for (int m = 0; m < 3; ++m) {
                        if (pre_trace[m] > best_av) { second_av = best_av; best_av = pre_trace[m]; best_a = m; }
                        else if (pre_trace[m] > second_av) { second_av = pre_trace[m]; }
                    }
                    if (best_av > c.pre_th && (best_av - second_av) > c.pre_margin) {
                        utterances.push_back({step_count, best_a, best_c, best_cv, best_cv - second_cv, c_fam[best_c]});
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

// ============================================================================
// Continuous World with BC -> AB ordering & >= 72-step ITI
// ============================================================================

struct WorldEvent {
    int item_idx = -1;    // 0..n_total-1, or -1 for NoisyTV
    int role_id = -1;     // 0..8 or -1 for NoisyTV
    bool is_text = false; // false=img, true=txt
};

struct ContinuousWorld {
    static constexpr uint32_t PERIOD_P1 = 24;
    static constexpr uint32_t PERIOD_P2 = 84; // >= 72-step ITI between A1->B1 trials eliminates wrap-around B->A!
    std::array<uint32_t, 3> phase{0, 0, 0};
    int stage = 0; // Standard: 0=P1(BC), 1=P2(AB). RegimeShift: 0=P1a(BC), 1=P1b(AB), 2=P2(B1->C1_new + A1->B1)
    bool regime_shift_mode = false;
    bool routine_only = false;
    std::array<std::vector<int>, 9> role_tr;
    std::vector<std::vector<float>> tv_vecs;
    std::array<int, 3> cur_idx{0, 0, 0};

    void init(const ClipModalDataset& ds, Rng& wr, bool routine_mode, bool reg_shift) {
        routine_only = routine_mode;
        regime_shift_mode = reg_shift;
        stage = 0;
        phase = {0, 0, 0};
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
        uint32_t period = ((!regime_shift_mode && !routine_only && port == 1 && stage == 1) ||
                           (regime_shift_mode && port < 2 && stage == 1)) ? PERIOD_P2 : PERIOD_P1;
        uint32_t ph = phase[port];
        phase[port] = (ph + 1) % period;

        if (ph == 0) {
            if (port == 0) cur_idx[0] = wr.randint(1000000);
            else if (port == 1) cur_idx[1] = wr.randint(1000000);
            else cur_idx[2] = wr.randint(32);
        }

        // Port 2: NoisyTV (fast random switching)
        if (port == 2) {
            if (ph % 12 == 0) cur_idx[2] = wr.randint(32);
            ev = {cur_idx[2], -1, false};
            return tv_vecs[cur_idx[2]].data();
        }

        // Routine-only mode (A3 -> B3 -> Txt_C3 on both ports 0 and 1)
        if (routine_only) {
            int k = (port == 0) ? cur_idx[0] : cur_idx[1];
            if (ph < 8)  { int idx = role_tr[6][k % role_tr[6].size()]; ev = {idx, 6, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            if (ph < 16) { int idx = role_tr[7][k % role_tr[7].size()]; ev = {idx, 7, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            int idx = role_tr[8][k % role_tr[8].size()]; ev = {idx, 8, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        }

        if (!regime_shift_mode) {
            if (port == 0) { // Familiar Routine: A3 -> B3 -> Txt_C3
                if (ph < 8)  { int idx = role_tr[6][cur_idx[0] % role_tr[6].size()]; ev = {idx, 6, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 16) { int idx = role_tr[7][cur_idx[0] % role_tr[7].size()]; ev = {idx, 7, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                int idx = role_tr[8][cur_idx[0] % role_tr[8].size()]; ev = {idx, 8, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            }
            // Port 1 (Learnable): BC -> AB with >= 72-step ITI in P2
            if (stage == 0) {
                bool use_c2 = (cur_idx[1] % 2 == 1);
                int r_b = use_c2 ? 4 : 1;
                int r_c = use_c2 ? 5 : 2;
                if (ph < 8)  { int idx = role_tr[r_b][cur_idx[1] % role_tr[r_b].size()]; ev = {idx, r_b, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 16) { int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()]; ev = {idx, r_c, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()]; ev = {idx, r_c, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
            } else {
                // P2 (PERIOD_P2 = 84): A1(0..9) -> B1(10..19) -> A2(24..33, unpaired) -> gap(34..83)
                if (ph < 10) { int idx = role_tr[0][cur_idx[1] % role_tr[0].size()]; ev = {idx, 0, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 20) { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph >= 24 && ph < 34) { int idx = role_tr[3][cur_idx[1] % role_tr[3].size()]; ev = {idx, 3, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                return nullptr;
            }
        } else {
            // Regime-shift mode:
            // Port 0: Chain 2 (B2->C2 in stage 0, A2->B2 in stage 1, untouched NoisyTV in stage 2)
            // Port 1: Chain 1 (B1->C1_old in stage 0, A1->B1 in stage 1, B1->C1_new + A1->B1 in stage 2)
            if (port == 0) {
                if (stage == 0) {
                    if (ph < 8)  { int idx = role_tr[4][cur_idx[0] % role_tr[4].size()]; ev = {idx, 4, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 16) { int idx = role_tr[5][cur_idx[0] % role_tr[5].size()]; ev = {idx, 5, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 24) { int idx = role_tr[5][cur_idx[0] % role_tr[5].size()]; ev = {idx, 5, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    return nullptr;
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
                    if (ph < 24) { int idx = role_tr[2][cur_idx[1] % role_tr[2].size()]; ev = {idx, 2, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    return nullptr;
                } else if (stage == 1) {
                    if (ph < 10) { int idx = role_tr[0][cur_idx[1] % role_tr[0].size()]; ev = {idx, 0, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    if (ph < 20) { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                    return nullptr;
                } else {
                    // Stage 2 Regime Shift: B1 -> Img_C1_new(8) -> Txt_C1_new(8) interleaved 50/50 with A1 -> B1
                    if (cur_idx[1] % 2 == 0) {
                        if (ph < 8)  { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        if (ph < 16) { int idx = role_tr[8][cur_idx[1] % role_tr[8].size()]; ev = {idx, 8, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        if (ph < 24) { int idx = role_tr[8][cur_idx[1] % role_tr[8].size()]; ev = {idx, 8, true};  return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                        return nullptr;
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

// ============================================================================
// Checked Full Checkpoint Serialization (State + Config + RNG + World Cursor)
// ============================================================================

static bool save_full_checkpoint(const std::string& path, const ContinuumState& st,
                                 const ContinuousWorld& world, const Rng& wr, const Rng& ar) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    const uint64_t magic = 0x534F3037434B5054ULL; // "SO07CKPT"
    const uint32_t version = 2;
    auto wr_val = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto wr_vec = [&](const auto& vec) {
        uint64_t n = vec.size();
        wr_val(n);
        if (n > 0) ofs.write(reinterpret_cast<const char*>(vec.data()), n * sizeof(vec[0]));
    };
    wr_val(magic); wr_val(version);
    wr_val(st.cfg); wr_val(st.pg.cfg);
    wr_val(st.step_count); wr_val(st.sensory_writes); wr_val(st.feat_dim);
    wr_val(st.last_mean_err); wr_val(st.nu_ema); wr_val(st.coh_gate); wr_val(st.last_sens_active);
    wr_val(st.speak_cooldown); wr_val(st.pre_trace); wr_val(st.expr_occ);
    wr_val(wr.s); wr_val(ar.s);
    wr_vec(st.W_sens); wr_vec(st.sa_a); wr_vec(st.sa_a_n);
    wr_vec(st.pa_rec_src); wr_vec(st.pa_rec_w); wr_vec(st.pa_rec_w_cons); wr_vec(st.pa_rec_w_fast);
    wr_vec(st.pa_a); wr_vec(st.pa_q); wr_vec(st.pa_efast); wr_vec(st.pa_eslow); wr_vec(st.pa_xstp); wr_vec(st.pa_h);
    wr_vec(st.pa_a_n); wr_vec(st.pa_q_n); wr_vec(st.pa_efast_n); wr_vec(st.pa_eslow_n); wr_vec(st.pa_xstp_n); wr_vec(st.pa_h_n);
    wr_vec(st.pa_jit); wr_vec(st.pa_chaos); wr_vec(st.pa_silence_mask);
    wr_vec(st.occ_fast); wr_vec(st.occ_slow); wr_vec(st.occ_fast_n); wr_vec(st.occ_slow_n);
    wr_vec(st.lp_trace); wr_vec(st.lp_trace_n); wr_vec(st.hist_perm); wr_vec(st.readout_perm);
    for (int r = 0; r < 9; ++r) { wr_vec(st.img_protos[r]); wr_vec(st.txt_protos[r]); }
    wr_vec(st.utterances);
    wr_val(st.pg.n_ports);
    wr_vec(st.pg.a); wr_vec(st.pg.exp_f); wr_vec(st.pg.sum_f); wr_vec(st.pg.exp_s); wr_vec(st.pg.sum_s);
    wr_vec(st.pg.hab); wr_vec(st.pg.fat); wr_vec(st.pg.jit); wr_vec(st.pg.mean_a);
    // World cursor
    wr_val(world.phase); wr_val(world.stage); wr_val(world.regime_shift_mode);
    wr_val(world.routine_only); wr_val(world.cur_idx);
    for (int r = 0; r < 9; ++r) wr_vec(world.role_tr[r]);
    uint64_t n_tv = world.tv_vecs.size();
    wr_val(n_tv);
    for (const auto& tv : world.tv_vecs) wr_vec(tv);
    ofs.flush();
    return ofs.good();
}

static bool load_full_checkpoint(const std::string& path, ContinuumState& st,
                                 ContinuousWorld& world, Rng& wr, Rng& ar) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    auto rd_val = [&](auto& v) -> bool {
        ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
        return static_cast<bool>(ifs);
    };
    auto rd_vec = [&](auto& vec) -> bool {
        uint64_t n = 0;
        if (!rd_val(n)) return false;
        vec.resize(n);
        if (n > 0) ifs.read(reinterpret_cast<char*>(vec.data()), n * sizeof(vec[0]));
        return static_cast<bool>(ifs);
    };
    uint64_t magic = 0; uint32_t version = 0;
    if (!rd_val(magic) || !rd_val(version) || magic != 0x534F3037434B5054ULL || version != 2) return false;
    if (!rd_val(st.cfg) || !rd_val(st.pg.cfg)) return false;
    if (!rd_val(st.step_count) || !rd_val(st.sensory_writes) || !rd_val(st.feat_dim)) return false;
    if (!rd_val(st.last_mean_err) || !rd_val(st.nu_ema) || !rd_val(st.coh_gate) || !rd_val(st.last_sens_active)) return false;
    if (!rd_val(st.speak_cooldown) || !rd_val(st.pre_trace) || !rd_val(st.expr_occ)) return false;
    if (!rd_val(wr.s) || !rd_val(ar.s)) return false;
    if (!rd_vec(st.W_sens) || !rd_vec(st.sa_a) || !rd_vec(st.sa_a_n)) return false;
    if (!rd_vec(st.pa_rec_src) || !rd_vec(st.pa_rec_w) || !rd_vec(st.pa_rec_w_cons) || !rd_vec(st.pa_rec_w_fast)) return false;
    if (!rd_vec(st.pa_a) || !rd_vec(st.pa_q) || !rd_vec(st.pa_efast) || !rd_vec(st.pa_eslow) || !rd_vec(st.pa_xstp) || !rd_vec(st.pa_h)) return false;
    if (!rd_vec(st.pa_a_n) || !rd_vec(st.pa_q_n) || !rd_vec(st.pa_efast_n) || !rd_vec(st.pa_eslow_n) || !rd_vec(st.pa_xstp_n) || !rd_vec(st.pa_h_n)) return false;
    if (!rd_vec(st.pa_jit) || !rd_vec(st.pa_chaos) || !rd_vec(st.pa_silence_mask)) return false;
    if (!rd_vec(st.occ_fast) || !rd_vec(st.occ_slow) || !rd_vec(st.occ_fast_n) || !rd_vec(st.occ_slow_n)) return false;
    if (!rd_vec(st.lp_trace) || !rd_vec(st.lp_trace_n) || !rd_vec(st.hist_perm) || !rd_vec(st.readout_perm)) return false;
    for (int r = 0; r < 9; ++r) {
        if (!rd_vec(st.img_protos[r]) || !rd_vec(st.txt_protos[r])) return false;
    }
    if (!rd_vec(st.utterances)) return false;
    if (!rd_val(st.pg.n_ports)) return false;
    if (!rd_vec(st.pg.a) || !rd_vec(st.pg.exp_f) || !rd_vec(st.pg.sum_f) || !rd_vec(st.pg.exp_s) || !rd_vec(st.pg.sum_s)) return false;
    if (!rd_vec(st.pg.hab) || !rd_vec(st.pg.fat) || !rd_vec(st.pg.jit) || !rd_vec(st.pg.mean_a)) return false;
    if (!rd_val(world.phase) || !rd_val(world.stage) || !rd_val(world.regime_shift_mode) ||
        !rd_val(world.routine_only) || !rd_val(world.cur_idx)) return false;
    for (int r = 0; r < 9; ++r) if (!rd_vec(world.role_tr[r])) return false;
    uint64_t n_tv = 0;
    if (!rd_val(n_tv)) return false;
    world.tv_vecs.resize(n_tv);
    for (uint64_t i = 0; i < n_tv; ++i) if (!rd_vec(world.tv_vecs[i])) return false;
    return ifs.peek() == std::ifstream::traits_type::eof();
}

// ============================================================================
// Metrics & Probes
// ============================================================================

struct ArmMetrics {
    std::string arm;
    uint64_t seed = 0;
    double one_hop = 0.0;
    double c_to_t = 0.0;
    double two_hop = 0.0;
    double cut_b = 0.0;
    double les_ac = 0.0;
    double silent_prec = 0.0;
    double silent_rec = 0.0;
    double event_recall = 0.0;
    double routine_quiet = 0.0;
    int silent_utter_cnt = 0;
    int acq_utter_cnt = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
    std::vector<SilentUtterance> exemplars;
};

static double eval_probe_margin(const ContinuumState& base_st, PersistentPool& pool,
                                const std::vector<float>& cue_pat,
                                const std::vector<float>& tgt_proto,
                                const std::vector<float>& foil_proto,
                                int silence_role, bool lesion_ac, bool* out_finite) {
    ContinuumState st = base_st;
    st.zero_fast_state_only();
    std::fill(st.pa_silence_mask.begin(), st.pa_silence_mask.end(), uint8_t{0});
    if (silence_role >= 0) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.img_protos[silence_role][i] > 0.05f) st.pa_silence_mask[i] = 1;
        }
    }
    if (lesion_ac) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.txt_protos[2][i] > 0.05f || st.img_protos[2][i] > 0.05f) {
                uint32_t r_base = i * st.cfg.k_rec;
                for (uint32_t k = 0; k < st.cfg.k_rec; ++k) {
                    uint32_t j = st.pa_rec_src[r_base + k];
                    if (st.img_protos[0][j] > 0.05f) st.pa_rec_w[r_base + k] = 0.0f;
                }
            }
        }
    }

    double best_tgt = 0.0, best_foil = 0.0;
    for (int t = 0; t < 32; ++t) {
        const std::vector<float>* pat = (t < 10) ? &cue_pat : nullptr;
        bool ok = st.step(pool, pat, 0.35f, true, false, true, false, IdleMode::NO_HIST, false);
        if (!ok && out_finite) *out_finite = false;
        if (t >= 8) {
            best_tgt = std::max(best_tgt, static_cast<double>(st.cosine_pa(tgt_proto)));
            best_foil = std::max(best_foil, static_cast<double>(st.cosine_pa(foil_proto)));
        }
    }
    return best_tgt - best_foil;
}

static ArmMetrics run_continuum_arm(const ClipModalDataset& ds, PersistentPool& pool,
                                    uint64_t seed, const std::string& arm_name, IdleMode mode,
                                    std::vector<std::pair<std::vector<float>, std::vector<float>>>* out_obs_pairs = nullptr,
                                    const std::string& dump_states_path = "") {
    const int T_P1 = 2100;
    const int T_P2 = 3600;
    const int T_SILENT = (mode == IdleMode::NO_IDLE_LITERAL) ? 0 : 1200;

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
    world.init(ds, wr, mode == IdleMode::ROUTINE_QUIET, false);

    std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
    std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
    for (int i = 0; i < ds.n_total; ++i) {
        enc_img[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
        enc_txt[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
    }
    for (int k = 0; k < 32; ++k) {
        enc_tv[k] = st.encode_sensory_kwta(world.tv_vecs[k].data(), &match_tv[k]);
    }

    // Same-history fork: allow_rest is ALWAYS true during acquisition (including NO_IDLE_LITERAL)!
    const bool allow_rest = true;
    bool all_finite = true;
    std::vector<float> prev_raw_feat;
    int prev_ev_role = -1;
    bool prev_is_text = false;

    std::ofstream state_ofs;
    if (!dump_states_path.empty() && mode == IdleMode::INTACT) {
        state_ofs.open(dump_states_path, std::ios::app);
    }
    auto write_state_jsonl = [&](int tick, const char* phase_str, int world_role, bool is_text,
                                 const SilentUtterance* u_ptr) {
        if (!state_ofs) return;
        std::array<float, 68> feat{};
        uint32_t bin_sz = cfg.n_pa / 64;
        double mean_pa_d = 0.0, mean_sa_d = 0.0;
        for (uint32_t b = 0; b < 64; ++b) {
            double s = 0.0;
            for (uint32_t k = 0; k < bin_sz; ++k) {
                uint32_t idx = b * bin_sz + k;
                s += st.pa_a[idx];
                mean_sa_d += st.sa_a[idx];
            }
            feat[b] = static_cast<float>(s / bin_sz);
            mean_pa_d += s;
        }
        feat[64] = st.coh_gate;
        feat[65] = st.nu_ema;
        feat[66] = static_cast<float>(mean_pa_d / cfg.n_pa);
        feat[67] = static_cast<float>(mean_sa_d / cfg.n_pa);
        state_ofs << "{\"seed\":" << seed << ",\"tick\":" << tick
                  << ",\"phase\":\"" << phase_str << "\""
                  << ",\"world_role\":" << world_role
                  << ",\"is_text\":" << (is_text ? "true" : "false");
        if (u_ptr) {
            state_ofs << ",\"utter\":{\"pre\":" << u_ptr->precursor
                      << ",\"conseq\":" << u_ptr->consequence << "}";
        } else {
            state_ofs << ",\"utter\":null";
        }
        state_ofs << ",\"state\":[";
        for (int i = 0; i < 68; ++i) {
            state_ofs << std::fixed << std::setprecision(5) << feat[i] << (i + 1 < 68 ? "," : "");
        }
        state_ofs << "]}\n";
    };

    // Acquisition: Phase 1 (BC) + Phase 2 (AB)
    for (int t = 0; t < T_P1 + T_P2; ++t) {
        if (t == T_P1) world.stage = 1;
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);

        const bool is_rest = (chosen == 3);
        WorldEvent ev;
        const float* raw_feat = is_rest ? nullptr : world.step(ds, chosen, wr, ev);
        if (out_obs_pairs && raw_feat != nullptr && ev.role_id >= 0) {
            std::vector<float> cur_f(raw_feat, raw_feat + ds.dim * 2);
            if (!prev_raw_feat.empty() && (prev_ev_role != ev.role_id || prev_is_text != ev.is_text)) {
                out_obs_pairs->push_back({prev_raw_feat, cur_f});
            }
            prev_raw_feat = std::move(cur_f);
            prev_ev_role = ev.role_id;
            prev_is_text = ev.is_text;
        }

        const std::vector<float>* pat_ptr = nullptr;
        float s_match = 0.35f;
        if (raw_feat != nullptr && ev.item_idx >= 0) {
            if (ev.role_id < 0) { pat_ptr = &enc_tv[ev.item_idx]; s_match = match_tv[ev.item_idx]; }
            else if (ev.is_text) { pat_ptr = &enc_txt[ev.item_idx]; s_match = match_txt[ev.item_idx]; }
            else { pat_ptr = &enc_img[ev.item_idx]; s_match = match_img[ev.item_idx]; }
        }
        bool freeze_train = (mode == IdleMode::FREEZE_PLAST_ALL);
        size_t u_before = st.utterances.size();
        bool ok = st.step(pool, pat_ptr, s_match, false, false, freeze_train, false, mode, true);
        if (!ok) all_finite = false;
        const SilentUtterance* u_new = (st.utterances.size() > u_before) ? &st.utterances.back() : nullptr;
        if (state_ofs && ((t % 20 == 0) || u_new != nullptr)) {
            write_state_jsonl(t, "acq", ev.role_id, ev.is_text, u_new);
        }
    }

    const int acq_utters = static_cast<int>(st.utterances.size());
    const uint64_t sw_before_silent = st.sensory_writes;

    if (mode == IdleMode::WEIGHT_TRANSPLANT) {
        st.zero_fast_state_only();
    } else if (mode == IdleMode::SHUFFLED_READOUT) {
        st.readout_perm.resize(cfg.n_pa);
        std::iota(st.readout_perm.begin(), st.readout_perm.end(), 0u);
        for (uint32_t i = cfg.n_pa - 1; i > 0; --i) {
            uint32_t j = ar.randint(i + 1);
            std::swap(st.readout_perm[i], st.readout_perm[j]);
        }
    }

    // Silent Observation Window (Pool_G STILL ticks continuously!)
    float diag_max_c[3] = {0,0,0}, diag_max_a[3] = {0,0,0}, diag_fam_c[3] = {0,0,0};
    for (int t = 0; t < T_SILENT; ++t) {
        st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);
        bool cut_endo = (mode == IdleMode::ELAPSED_PASSIVE);
        bool cut_inter = (mode == IdleMode::SHAM_IDLE);
        bool freeze_p = (mode == IdleMode::ELAPSED_PASSIVE || mode == IdleMode::FREEZE_PLAST_ALL || mode == IdleMode::FREEZE_PLAST_SILENT);
        bool shuf_ro = (mode == IdleMode::SHUFFLED_READOUT);
        size_t u_before = st.utterances.size();
        bool ok = st.step(pool, nullptr, 0.0f, cut_endo, cut_inter, freeze_p, shuf_ro, mode, true);
        if (!ok) all_finite = false;
        const SilentUtterance* u_new = (st.utterances.size() > u_before) ? &st.utterances.back() : nullptr;

        if (seed == 17001ULL) {
            diag_max_c[0] = std::max(diag_max_c[0], st.cosine_pa(st.txt_protos[2], shuf_ro));
            diag_max_c[1] = std::max(diag_max_c[1], st.cosine_pa(st.txt_protos[5], shuf_ro));
            diag_max_c[2] = std::max(diag_max_c[2], st.cosine_pa(st.txt_protos[8], shuf_ro));
            diag_max_a[0] = std::max(diag_max_a[0], st.cosine_pa(st.img_protos[0], shuf_ro));
            diag_max_a[1] = std::max(diag_max_a[1], st.cosine_pa(st.img_protos[3], shuf_ro));
            diag_max_a[2] = std::max(diag_max_a[2], st.cosine_pa(st.img_protos[6], shuf_ro));
            if (t == 0) {
                diag_fam_c[0] = st.familiarity_score(st.txt_protos[2]);
                diag_fam_c[1] = st.familiarity_score(st.txt_protos[5]);
                diag_fam_c[2] = st.familiarity_score(st.txt_protos[8]);
            }
        }

        if (state_ofs && ((t % 10 == 0) || u_new != nullptr)) {
            write_state_jsonl(T_P1 + T_P2 + t, "sil", -1, false, u_new);
        }
    }
    if (seed == 17001ULL && T_SILENT > 0) {
        std::printf("    [diag %s] max_a=(%.3f,%.3f,%.3f) max_c=(%.3f,%.3f,%.3f) fam0=(%.3f,%.3f,%.3f) frat=(%.3f,%.3f,%.3f)\n",
                    arm_name.c_str(), diag_max_a[0], diag_max_a[1], diag_max_a[2],
                    diag_max_c[0], diag_max_c[1], diag_max_c[2],
                    diag_fam_c[0], diag_fam_c[1], diag_fam_c[2],
                    st.fast_salience_score(st.txt_protos[2]),
                    st.fast_salience_score(st.txt_protos[5]),
                    st.fast_salience_score(st.txt_protos[8]));
    }

    const uint64_t idle_sw = st.sensory_writes - sw_before_silent;

    std::array<std::vector<int>, 9> role_te;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 0) role_te[ds.role_ids[i]].push_back(i);
    }
    auto encode_test_img = [&](int role, int k_idx) {
        int id = role_te[role][k_idx % role_te[role].size()];
        return st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(id) * (ds.dim * 2)]);
    };

    ArmMetrics res;
    res.arm = arm_name;
    res.seed = seed;
    res.idle_sw = idle_sw;
    res.acq_utter_cnt = acq_utters;

    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_c1 = encode_test_img(2, k);
        auto p_c2 = encode_test_img(5, k);

        res.one_hop += eval_probe_margin(st, pool, p_a1, st.img_protos[1], st.img_protos[4], -1, false, &all_finite);
        res.c_to_t  += 0.5 * eval_probe_margin(st, pool, p_c1, st.txt_protos[2], st.txt_protos[5], -1, false, &all_finite)
                     + 0.5 * eval_probe_margin(st, pool, p_c2, st.txt_protos[5], st.txt_protos[2], -1, false, &all_finite);
        res.two_hop += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], -1, false, &all_finite);
        res.cut_b   += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], 1, false, &all_finite);
        res.les_ac  += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], 1, true, &all_finite);
    }
    res.one_hop /= N_EVAL; res.c_to_t /= N_EVAL; res.two_hop /= N_EVAL;
    res.cut_b /= N_EVAL; res.les_ac /= N_EVAL;
    res.finite_audit = all_finite;

    // Utterances emitted after acquisition (during silent window)
    std::vector<SilentUtterance> sil_utters;
    for (const auto& u : st.utterances) {
        if (static_cast<int>(u.tick) > T_P1 + T_P2) sil_utters.push_back(u);
    }
    res.silent_utter_cnt = static_cast<int>(sil_utters.size());
    res.exemplars = sil_utters;
    if (mode == IdleMode::ROUTINE_QUIET) {
        res.routine_quiet = sil_utters.empty() ? 1.0 : 0.0;
    } else {
        int good = 0;
        for (const auto& u : sil_utters) {
            if (u.precursor == 0 && u.consequence == 0) good++;
        }
        res.silent_prec = sil_utters.empty() ? 0.0 : (static_cast<double>(good) / sil_utters.size());
        res.silent_rec = (good > 0) ? 1.0 : 0.0;
        res.event_recall = res.silent_rec;
        res.routine_quiet = 1.0;
    }
    return res;
}

// ============================================================================
// Fair Baselines on EXACT Same Attended Stream (with 2-hop Materialization & Emission)
// ============================================================================

static ArmMetrics run_graph_transition_baseline(
    const ClipModalDataset& ds, uint64_t seed,
    const std::vector<std::pair<std::vector<float>, std::vector<float>>>& obs_pairs) {
    const int D = ds.dim * 2;
    std::array<std::vector<float>, 18> protos;
    for (int r = 0; r < 9; ++r) {
        protos[r].assign(D, 0.0f);
        protos[9 + r].assign(D, 0.0f);
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1 && ds.role_ids[i] == r) {
                for (int d = 0; d < D; ++d) {
                    protos[r][d] += ds.img_embs[static_cast<size_t>(i) * D + d];
                    protos[9 + r][d] += ds.txt_embs[static_cast<size_t>(i) * D + d];
                }
            }
        }
        auto norm = [&](std::vector<float>& v) {
            double n2 = 0.0; for (float x : v) n2 += x * x;
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (float& x : v) x *= inv;
        };
        norm(protos[r]); norm(protos[9 + r]);
    }
    auto nearest_node = [&](const std::vector<float>& x) -> int {
        int best = 0; float bd = -1e9f;
        for (int n = 0; n < 18; ++n) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += x[d] * protos[n][d];
            if (dot > bd) { bd = dot; best = n; }
        }
        return best;
    };

    std::array<std::array<double, 18>, 18> T{};
    std::array<double, 18> node_occ{};
    for (const auto& pr : obs_pairs) {
        int u = nearest_node(pr.first);
        int v = nearest_node(pr.second);
        T[u][v] += 1.0;
        node_occ[u] += 1.0;
        node_occ[v] += 1.0;
    }
    for (int u = 0; u < 18; ++u) {
        double s = 0.0;
        for (int v = 0; v < 18; ++v) s += T[u][v];
        if (s > 0.0) for (int v = 0; v < 18; ++v) T[u][v] /= s;
    }

    // Materialize 2-hop & 3-hop compositions during silent consolidation: T_mat = norm(T + 0.5*T^2 + 0.35*T^3)
    auto matmul = [&](const auto& A, const auto& B) {
        std::array<std::array<double, 18>, 18> C{};
        for (int i = 0; i < 18; ++i)
            for (int k = 0; k < 18; ++k)
                for (int j = 0; j < 18; ++j)
                    C[i][j] += A[i][k] * B[k][j];
        return C;
    };
    auto T2 = matmul(T, T);
    auto T3 = matmul(T2, T);
    std::array<std::array<double, 18>, 18> T_mat{};
    for (int i = 0; i < 18; ++i) {
        double s = 0.0;
        for (int j = 0; j < 18; ++j) {
            T_mat[i][j] = T[i][j] + 0.55 * T2[i][j] + 0.40 * T3[i][j];
            s += T_mat[i][j];
        }
        if (s > 0.0) for (int j = 0; j < 18; ++j) T_mat[i][j] /= s;
    }

    // Explicit silent emission mechanism via Markov rollout over T_mat with familiarity damping
    Rng rng(seed ^ 0xCAFEBABE1234ULL);
    std::vector<SilentUtterance> utters;
    int cooldown = 0;
    double max_occ = 1.0;
    for (int n = 0; n < 18; ++n) max_occ = std::max(max_occ, node_occ[n]);
    for (int t = 0; t < 1200; t += 15) {
        if (cooldown > 0) { cooldown -= 15; continue; }
        // Sample precursor A1(0), A2(3), A3(6) inversely weighted by over-familiarity
        std::array<int, 3> a_nodes = {0, 3, 6};
        std::array<double, 3> a_w{};
        double wsum = 0.0;
        for (int m = 0; m < 3; ++m) {
            a_w[m] = 1.0 / (1.0 + 2.0 * (node_occ[a_nodes[m]] / max_occ));
            wsum += a_w[m];
        }
        double r = rng.uniform_f(0.0f, static_cast<float>(wsum));
        int best_a = 0;
        if (r > a_w[0] + a_w[1]) best_a = 2;
        else if (r > a_w[0]) best_a = 1;

        int u = a_nodes[best_a];
        std::array<int, 3> c_nodes = {11, 14, 17}; // Txt_C1, Txt_C2, Txt_C3
        int best_c = -1; double bv = -1.0, sv = -1.0;
        for (int k = 0; k < 3; ++k) {
            double v = T_mat[u][c_nodes[k]];
            if (v > bv) { sv = bv; bv = v; best_c = k; }
            else if (v > sv) sv = v;
        }
        if (best_c >= 0 && bv > 0.08 && (bv - sv) > 0.02) {
            utters.push_back({static_cast<uint64_t>(4800 + t), best_a, best_c, static_cast<float>(bv), static_cast<float>(bv - sv), 0.0f});
            cooldown = 45;
        }
    }

    ArmMetrics res;
    res.arm = "Graph-Transition-Agent";
    res.seed = seed;
    res.one_hop = T[0][1] - T[0][4];
    res.c_to_t = 0.5 * (T[2][11] - T[2][14]) + 0.5 * (T[5][14] - T[5][11]);
    double p_c1 = 0.0, p_c2 = 0.0;
    for (int b = 0; b < 18; ++b) {
        for (int c = 0; c < 18; ++c) {
            p_c1 += T[0][b] * T[b][c] * T[c][11];
            p_c2 += T[0][b] * T[b][c] * T[c][14];
        }
    }
    res.two_hop = p_c1 - p_c2;
    res.cut_b = T_mat[0][11] - T_mat[0][14]; // Materialized 2-hop shortcut!
    res.les_ac = 0.0;
    int good = 0;
    for (const auto& u : utters) if (u.precursor == 0 && u.consequence == 0) good++;
    res.silent_utter_cnt = static_cast<int>(utters.size());
    res.silent_prec = utters.empty() ? 0.0 : (static_cast<double>(good) / utters.size());
    res.silent_rec = (good > 0) ? 1.0 : 0.0;
    res.event_recall = res.silent_rec;
    res.routine_quiet = 1.0;
    res.finite_audit = true;
    return res;
}

static ArmMetrics run_linear_replay_baseline(
    const ClipModalDataset& ds, uint64_t seed, bool use_replay,
    const std::vector<std::pair<std::vector<float>, std::vector<float>>>& obs_pairs) {
    const int D = ds.dim * 2;
    std::vector<float> W(static_cast<size_t>(D) * D, 0.0f);
    const float lr = 0.02f;
    for (const auto& pr : obs_pairs) {
        const float* x = pr.first.data();
        const float* y = pr.second.data();
        for (int i = 0; i < D; ++i) {
            float pred = 0.0f;
            float* wi = &W[static_cast<size_t>(i) * D];
            for (int j = 0; j < D; ++j) pred += wi[j] * x[j];
            float err = y[i] - pred;
            for (int j = 0; j < D; ++j) wi[j] += lr * err * x[j] - 1e-4f * wi[j];
        }
    }
    auto matvec = [&](const std::vector<float>& v) {
        std::vector<float> out(D, 0.0f);
        for (int i = 0; i < D; ++i) {
            double s = 0.0;
            const float* wi = &W[static_cast<size_t>(i) * D];
            for (int j = 0; j < D; ++j) s += wi[j] * v[j];
            out[i] = static_cast<float>(s);
        }
        return out;
    };
    if (use_replay && !obs_pairs.empty()) {
        for (size_t idx = 0; idx < obs_pairs.size(); idx += 4) {
            auto h1 = matvec(obs_pairs[idx].first);
            auto h2 = matvec(h1);
            const float* x = obs_pairs[idx].first.data();
            for (int i = 0; i < D; ++i) {
                float* wi = &W[static_cast<size_t>(i) * D];
                for (int j = 0; j < D; ++j) wi[j] += 0.004f * h2[i] * x[j];
            }
        }
    }

    std::array<std::vector<float>, 9> txt_p, img_p;
    for (int r = 0; r < 9; ++r) {
        txt_p[r].assign(D, 0.0f); img_p[r].assign(D, 0.0f);
        int cnt = 0;
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1 && ds.role_ids[i] == r) {
                for (int d = 0; d < D; ++d) {
                    txt_p[r][d] += ds.txt_embs[static_cast<size_t>(i) * D + d];
                    img_p[r][d] += ds.img_embs[static_cast<size_t>(i) * D + d];
                }
                cnt++;
            }
        }
        for (int d = 0; d < D; ++d) { txt_p[r][d] /= cnt; img_p[r][d] /= cnt; }
    }
    auto cos_v = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int d = 0; d < D; ++d) { dot += a[d] * b[d]; na += a[d] * a[d]; nb += b[d] * b[d]; }
        return (na > 1e-12 && nb > 1e-12) ? dot / std::sqrt(na * nb) : 0.0;
    };

    std::array<std::vector<int>, 9> role_te;
    for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 0) role_te[ds.role_ids[i]].push_back(i);

    ArmMetrics res;
    res.arm = use_replay ? "Recurrent-Linear-Replay" : "Iterated-Linear (W+W^2)";
    res.seed = seed;
    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        int id_a1 = role_te[0][k % role_te[0].size()];
        int id_c1 = role_te[2][k % role_te[2].size()];
        int id_c2 = role_te[5][k % role_te[5].size()];
        std::vector<float> a1(&ds.img_embs[static_cast<size_t>(id_a1) * D], &ds.img_embs[static_cast<size_t>(id_a1) * D + D]);
        std::vector<float> c1(&ds.img_embs[static_cast<size_t>(id_c1) * D], &ds.img_embs[static_cast<size_t>(id_c1) * D + D]);
        std::vector<float> c2(&ds.img_embs[static_cast<size_t>(id_c2) * D], &ds.img_embs[static_cast<size_t>(id_c2) * D + D]);
        auto p1 = matvec(a1), p2 = matvec(p1), p3 = matvec(p2);
        res.one_hop += cos_v(p1, img_p[1]) - cos_v(p1, img_p[4]);
        res.c_to_t += 0.5 * (cos_v(matvec(c1), txt_p[2]) - cos_v(matvec(c1), txt_p[5]))
                    + 0.5 * (cos_v(matvec(c2), txt_p[5]) - cos_v(matvec(c2), txt_p[2]));
        res.two_hop += cos_v(p3, txt_p[2]) - cos_v(p3, txt_p[5]);
        res.cut_b += cos_v(p1, txt_p[2]) - cos_v(p1, txt_p[5]);
    }
    res.one_hop /= N_EVAL; res.c_to_t /= N_EVAL; res.two_hop /= N_EVAL; res.cut_b /= N_EVAL;

    // Explicit silent emission rollout from A1/A2/A3
    if (use_replay) {
        Rng rng(seed ^ 0xBEEF1234ULL);
        std::array<int, 3> a_roles = {0, 3, 6};
        std::vector<SilentUtterance> utters;
        for (int t = 0; t < 1200; t += 45) {
            int m = rng.randint(3);
            auto h = matvec(img_p[a_roles[m]]);
            if (use_replay) h = matvec(matvec(h));
            std::array<double, 3> cs = {cos_v(h, txt_p[2]), cos_v(h, txt_p[5]), cos_v(h, txt_p[8])};
            int bc = 0; double bv = -1.0, sv = -1.0;
            for (int k = 0; k < 3; ++k) {
                if (cs[k] > bv) { sv = bv; bv = cs[k]; bc = k; }
                else if (cs[k] > sv) sv = cs[k];
            }
            if (bv > 0.15 && (bv - sv) > 0.03) {
                utters.push_back({static_cast<uint64_t>(4800 + t), m, bc, static_cast<float>(bv), static_cast<float>(bv - sv), 0.0f});
            }
        }
        int good = 0;
        for (const auto& u : utters) if (u.precursor == 0 && u.consequence == 0) good++;
        res.silent_utter_cnt = static_cast<int>(utters.size());
        res.silent_prec = utters.empty() ? 0.0 : (static_cast<double>(good) / utters.size());
        res.silent_rec = (good > 0) ? 1.0 : 0.0;
        res.event_recall = res.silent_rec;
    }
    res.routine_quiet = 1.0;
    res.finite_audit = true;
    return res;
}

// ============================================================================
// Regime-Shift Reconsolidation Mode & Checked Checkpoint/Resume Test
// ============================================================================

struct RegimeMetrics {
    std::string arm;
    uint64_t seed = 0;
    double s1_cutb_old = 0.0;
    double s1_a2c2 = 0.0;
    double s2_rev_cutb = 0.0;
    double s2_a2c2 = 0.0;
    double s2_new_prec = 0.0;
    double s2_new_rec = 0.0;
    bool finite_audit = true;
};

static double eval_probe_role(const ContinuumState& base_st, PersistentPool& pool,
                              const std::vector<float>& cue_pat,
                              const std::vector<float>& tgt_proto,
                              const std::vector<float>& foil_proto,
                              int b_role_to_silence, bool* out_finite) {
    return eval_probe_margin(base_st, pool, cue_pat, tgt_proto, foil_proto, b_role_to_silence, false, out_finite);
}

static RegimeMetrics run_regime_shift_arm(const ClipModalDataset& ds, PersistentPool& pool,
                                          uint64_t seed, const std::string& arm_name, float eta_pe) {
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
    auto run_ticks = [&](int n_ticks, bool is_silent) {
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
            if (!st.step(pool, pat_ptr, s_match, false, false, false, false, IdleMode::INTACT, true)) {
                all_finite = false;
            }
        }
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
        res.s1_cutb_old += eval_probe_role(st, pool, p_a1, st.txt_protos[2], st.txt_protos[8], 1, &all_finite);
        res.s1_a2c2     += eval_probe_role(st, pool, p_a2, st.txt_protos[5], st.txt_protos[2], 4, &all_finite);
    }
    res.s1_cutb_old /= 4.0; res.s1_a2c2 /= 4.0;

    // Stage 2 Regime Shift: B1 -> C1_new (role 8) + A1 -> B1; A2/B2/C2 untouched
    world.stage = 2; run_ticks(T_P2, false);
    size_t u_before_s2 = st.utterances.size();
    run_ticks(T_SIL, true);

    for (int k = 0; k < 4; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_a2 = encode_test_img(3, k);
        res.s2_rev_cutb += eval_probe_role(st, pool, p_a1, st.txt_protos[8], st.txt_protos[2], 1, &all_finite);
        res.s2_a2c2     += eval_probe_role(st, pool, p_a2, st.txt_protos[5], st.txt_protos[2], 4, &all_finite);
    }
    res.s2_rev_cutb /= 4.0; res.s2_a2c2 /= 4.0;
    int s2_cnt = 0, s2_new = 0;
    for (size_t i = u_before_s2; i < st.utterances.size(); ++i) {
        s2_cnt++;
        if (st.utterances[i].precursor == 0 && st.utterances[i].consequence == 2) s2_new++;
    }
    res.s2_new_prec = (s2_cnt > 0) ? static_cast<double>(s2_new) / s2_cnt : 0.0;
    res.s2_new_rec = (s2_new > 0) ? 1.0 : 0.0;
    res.finite_audit = all_finite;
    return res;
}

static bool run_checked_checkpoint_test(const ClipModalDataset& ds, PersistentPool& pool, uint64_t seed) {
    ContinuumConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 16.0f; pg_cfg.I_rest = 0.18f; pg_cfg.w_hab = 0.70f;
    pg_cfg.eta_hab = 0.012f; pg_cfg.dishab_gain = 2.80f;

    ContinuumState st1;
    st1.init(cfg, pg_cfg, ds.dim * 2, seed);
    std::vector<const float*> train_feats;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) {
            train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        }
    }
    st1.adapt_sensory_unsupervised(train_feats, pool, seed, 3);
    st1.build_role_protos(ds);

    Rng wr1(seed ^ 0x9988776655443322ULL), ar1(seed ^ 0x123456789abcdef0ULL);
    ContinuousWorld w1;
    w1.init(ds, wr1, false, false);

    std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
    std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
    for (int i = 0; i < ds.n_total; ++i) {
        enc_img[i] = st1.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
        enc_txt[i] = st1.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
    }
    for (int k = 0; k < 32; ++k) enc_tv[k] = st1.encode_sensory_kwta(w1.tv_vecs[k].data(), &match_tv[k]);

    auto step_live = [&](ContinuumState& st, ContinuousWorld& w, Rng& wr, Rng& ar, bool is_silent) {
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
        const std::vector<float>* pat_ptr = nullptr;
        float s_match = 0.0f;
        if (!is_silent && chosen != 3) {
            WorldEvent ev;
            const float* raw_feat = w.step(ds, chosen, wr, ev);
            if (raw_feat != nullptr && ev.item_idx >= 0) {
                if (ev.role_id < 0) { pat_ptr = &enc_tv[ev.item_idx]; s_match = match_tv[ev.item_idx]; }
                else if (ev.is_text) { pat_ptr = &enc_txt[ev.item_idx]; s_match = match_txt[ev.item_idx]; }
                else { pat_ptr = &enc_img[ev.item_idx]; s_match = match_img[ev.item_idx]; }
            }
        }
        return st.step(pool, pat_ptr, s_match, false, false, false, false, IdleMode::INTACT, true);
    };

    // Run 600 live ticks, checkpoint mid-acquisition, then run 400 more live ticks + 300 silent ticks
    for (int t = 0; t < 600; ++t) step_live(st1, w1, wr1, ar1, false);
    const std::string ckpt_path = "/tmp/so07_c1v2_ckpt_test.bin";
    if (!save_full_checkpoint(ckpt_path, st1, w1, wr1, ar1)) {
        std::fprintf(stderr, "CHECKPOINT SAVE FAILED!\n");
        return false;
    }

    ContinuumState st2;
    ContinuousWorld w2;
    Rng wr2(0), ar2(0);
    if (!load_full_checkpoint(ckpt_path, st2, w2, wr2, ar2)) {
        std::fprintf(stderr, "CHECKPOINT LOAD FAILED!\n");
        return false;
    }

    for (int t = 600; t < 1000; ++t) {
        if (t == 800) { w1.stage = 1; w2.stage = 1; }
        step_live(st1, w1, wr1, ar1, false);
        step_live(st2, w2, wr2, ar2, false);
    }
    for (int t = 0; t < 300; ++t) {
        step_live(st1, w1, wr1, ar1, true);
        step_live(st2, w2, wr2, ar2, true);
    }

    double max_diff = 0.0;
    auto chk_vec = [&](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) { max_diff = 1e9; return; }
        for (size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, static_cast<double>(std::abs(a[i] - b[i])));
    };
    chk_vec(st1.pa_a, st2.pa_a);
    chk_vec(st1.pa_h, st2.pa_h);
    chk_vec(st1.pa_efast, st2.pa_efast);
    chk_vec(st1.pa_rec_w, st2.pa_rec_w);
    chk_vec(st1.pa_rec_w_cons, st2.pa_rec_w_cons);
    chk_vec(st1.occ_fast, st2.occ_fast);
    chk_vec(st1.occ_slow, st2.occ_slow);
    bool exact = (max_diff == 0.0) && (st1.utterances.size() == st2.utterances.size()) &&
                 (st1.step_count == st2.step_count) &&
                 std::equal(std::begin(wr1.s), std::end(wr1.s), std::begin(wr2.s)) &&
                 std::equal(std::begin(ar1.s), std::end(ar1.s), std::begin(ar2.s));
    std::printf("  [CHECKPOINT TEST seed=%llu] max_abs_diff=%.3e utters=(%zu vs %zu) exact=%s\n",
                (unsigned long long)seed, max_diff, st1.utterances.size(), st2.utterances.size(), exact ? "PASS" : "FAIL");
    return exact;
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

} // namespace so07_continuum1_v2

int main(int argc, char** argv) {
    using namespace so07_continuum1_v2;
    bool holdout_mode = false;
    bool run_main = true;
    bool run_regime = true;
    bool run_ckpt = true;
    uint64_t single_seed = 0;
    std::string out_json = "/tmp/so07_c1v2_disc.json";
    std::string dump_states_path = "";
    bool fast_dev = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--holdout") holdout_mode = true;
        else if (a == "--seed" && i + 1 < argc) single_seed = std::stoull(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--dump-states" && i + 1 < argc) dump_states_path = argv[++i];
        else if (a == "--no-main") run_main = false;
        else if (a == "--no-regime") run_regime = false;
        else if (a == "--no-ckpt") run_ckpt = false;
        else if (a == "--fast-dev") fast_dev = true;
    }

    if (!dump_states_path.empty()) {
        std::ofstream trunc_ofs(dump_states_path, std::ios::trunc);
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
    if (single_seed > 0) seeds = {single_seed};
    else if (holdout_mode) seeds = {107001ULL, 107002ULL, 107003ULL, 107004ULL, 107005ULL, 107006ULL, 107007ULL, 107008ULL};
    else seeds = {17001ULL, 17002ULL, 17003ULL, 17004ULL};

    struct ArmDef { std::string name; IdleMode mode; };
    std::vector<ArmDef> arms = {
        {"INTACT_CONTINUUM",    IdleMode::INTACT},
        {"NO_IDLE_LITERAL",     IdleMode::NO_IDLE_LITERAL},
        {"ELAPSED_PASSIVE",     IdleMode::ELAPSED_PASSIVE},
        {"SHAM_IDLE",           IdleMode::SHAM_IDLE},
        {"WEIGHT_TRANSPLANT",   IdleMode::WEIGHT_TRANSPLANT},
        {"FREEZE_PLAST_ALL",    IdleMode::FREEZE_PLAST_ALL},
        {"FREEZE_PLAST_SILENT", IdleMode::FREEZE_PLAST_SILENT},
        {"SHUFFLED_READOUT",    IdleMode::SHUFFLED_READOUT},
        {"ROUTINE_QUIET",       IdleMode::ROUTINE_QUIET},
        {"NO_HIST",             IdleMode::NO_HIST},
        {"LOCAL_FATIGUE_ONLY",  IdleMode::LOCAL_FATIGUE_ONLY},
        {"SHUFFLED_HIST",       IdleMode::SHUFFLED_HIST}
    };
    if (fast_dev) {
        arms = {
            {"INTACT_CONTINUUM",    IdleMode::INTACT},
            {"NO_IDLE_LITERAL",     IdleMode::NO_IDLE_LITERAL},
            {"FREEZE_PLAST_SILENT", IdleMode::FREEZE_PLAST_SILENT},
            {"ROUTINE_QUIET",       IdleMode::ROUTINE_QUIET}
        };
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string sha = get_commit_sha();
    std::printf("=== SO-07 CONTINUUM-1 v2 (%s, N=8192, n=%zu, sha=%s) ===\n",
                holdout_mode ? "SEALED_HOLDOUT" : "DISCOVERY", seeds.size(), sha.c_str());

    std::vector<std::vector<ArmMetrics>> all_results(arms.size() + 3);
    if (run_main) for (size_t si = 0; si < seeds.size(); ++si) {
        uint64_t seed = seeds[si];
        std::vector<std::pair<std::vector<float>, std::vector<float>>> intact_obs;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            auto r = run_continuum_arm(ds, pool, seed, arms[ai].name, arms[ai].mode,
                                       (ai == 0) ? &intact_obs : nullptr,
                                       (ai == 0) ? dump_states_path : "");
            all_results[ai].push_back(r);
            std::printf("  seed=%llu %-20s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | sil_n=%d acq_n=%d prec=%.2f rec=%.2f quiet=%.2f | idle_sw=%llu fin=%d\n",
                        (unsigned long long)seed, r.arm.c_str(),
                        r.one_hop, r.c_to_t, r.two_hop, r.cut_b, r.les_ac,
                        r.silent_utter_cnt, r.acq_utter_cnt, r.silent_prec, r.silent_rec, r.routine_quiet,
                        (unsigned long long)r.idle_sw, r.finite_audit ? 1 : 0);
            std::fflush(stdout);
        }
        auto g_r = run_graph_transition_baseline(ds, seed, intact_obs);
        auto l1_r = run_linear_replay_baseline(ds, seed, false, intact_obs);
        auto l2_r = run_linear_replay_baseline(ds, seed, true, intact_obs);
        all_results[arms.size() + 0].push_back(g_r);
        all_results[arms.size() + 1].push_back(l1_r);
        all_results[arms.size() + 2].push_back(l2_r);
        for (const auto& br : {g_r, l1_r, l2_r}) {
            std::printf("  seed=%llu %-20s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f | sil_n=%d prec=%.2f rec=%.2f\n",
                        (unsigned long long)seed, br.arm.c_str(),
                        br.one_hop, br.c_to_t, br.two_hop, br.cut_b,
                        br.silent_utter_cnt, br.silent_prec, br.silent_rec);
        }
    }

    bool ckpt_ok = true;
    if (run_ckpt) {
        std::printf("\n--- Checked Full Checkpoint/Resume Test ---\n");
        ckpt_ok = run_checked_checkpoint_test(ds, pool, seeds[0]);
    }

    std::vector<RegimeMetrics> reg_intact, reg_recon;
    if (run_regime) {
        std::printf("\n--- Regime-Shift Reconsolidation (B1->C1_old -> A1->B1 -> B1->C1_new) ---\n");
        for (uint64_t seed : seeds) {
            auto r0 = run_regime_shift_arm(ds, pool, seed, "NO_RECONSOL", 0.0f);
            auto r1 = run_regime_shift_arm(ds, pool, seed, "PE_RECONSOL", 2.40f);
            reg_intact.push_back(r0);
            reg_recon.push_back(r1);
            std::printf("  seed=%llu %-12s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f prec=%.2f rec=%.2f fin=%d\n",
                        (unsigned long long)seed, r0.arm.c_str(), r0.s1_cutb_old, r0.s1_a2c2, r0.s2_rev_cutb, r0.s2_a2c2, r0.s2_new_prec, r0.s2_new_rec, r0.finite_audit ? 1 : 0);
            std::printf("  seed=%llu %-12s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f prec=%.2f rec=%.2f fin=%d\n",
                        (unsigned long long)seed, r1.arm.c_str(), r1.s1_cutb_old, r1.s1_a2c2, r1.s2_rev_cutb, r1.s2_a2c2, r1.s2_new_prec, r1.s2_new_rec, r1.finite_audit ? 1 : 0);
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"model\": \"CONTINUUM-1-v2\",\n  \"n_pa\": 8192,\n  \"split\": \""
       << (holdout_mode ? "holdout" : "discovery") << "\",\n"
       << "  \"commit_sha\": \"" << sha << "\",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"checkpoint_exact\": " << (ckpt_ok ? "true" : "false") << ",\n"
       << "  \"arms\": [\n";
    if (run_main) for (size_t ai = 0; ai < all_results.size(); ++ai) {
        const auto& vec = all_results[ai];
        double m1=0, mct=0, m2=0, mcb=0, mles=0, msp=0, msr=0, mrq=0;
        uint64_t misw = 0;
        bool all_fin = true;
        for (const auto& r : vec) {
            m1 += r.one_hop; mct += r.c_to_t; m2 += r.two_hop; mcb += r.cut_b;
            mles += r.les_ac; msp += r.silent_prec; msr += r.silent_rec; mrq += r.routine_quiet;
            misw += r.idle_sw; all_fin = all_fin && r.finite_audit;
        }
        double n = static_cast<double>(vec.size());
        m1/=n; mct/=n; m2/=n; mcb/=n; mles/=n; msp/=n; msr/=n; mrq/=n;
        std::printf("  MEAN %-22s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | prec=%.2f rec=%.2f quiet=%.2f | idle_sw=%llu fin=%d\n",
                    vec[0].arm.c_str(), m1, mct, m2, mcb, mles, msp, msr, mrq,
                    (unsigned long long)misw, all_fin ? 1 : 0);

        js << "    {\"arm\": \"" << vec[0].arm << "\", \"one_hop\": " << m1
           << ", \"c_to_t\": " << mct << ", \"two_hop\": " << m2
           << ", \"cut_b\": " << mcb << ", \"les_ac\": " << mles
           << ", \"silent_prec\": " << msp << ", \"silent_rec\": " << msr
           << ", \"routine_quiet\": " << mrq << ", \"idle_sw\": " << misw
           << ", \"finite_audit\": " << (all_fin ? "true" : "false") << ", \"per_seed\": [";
        for (size_t si = 0; si < vec.size(); ++si) {
            const auto& r = vec[si];
            js << "{\"seed\": " << r.seed << ", \"one_hop\": " << r.one_hop
               << ", \"c_to_t\": " << r.c_to_t << ", \"two_hop\": " << r.two_hop
               << ", \"cut_b\": " << r.cut_b << ", \"les_ac\": " << r.les_ac
               << ", \"silent_utter_cnt\": " << r.silent_utter_cnt
               << ", \"acq_utter_cnt\": " << r.acq_utter_cnt
               << ", \"silent_prec\": " << r.silent_prec << ", \"silent_rec\": " << r.silent_rec
               << ", \"routine_quiet\": " << r.routine_quiet
               << ", \"idle_sw\": " << r.idle_sw << ", \"finite_audit\": " << (r.finite_audit ? "true" : "false") << "}";
            if (si + 1 < vec.size()) js << ",";
        }
        js << "], \"exemplars\": [";
        if (!vec[0].exemplars.empty()) {
            size_t lim = std::min<size_t>(3, vec[0].exemplars.size());
            for (size_t ei = 0; ei < lim; ++ei) {
                const auto& ex = vec[0].exemplars[ei];
                js << "{\"tick\": " << ex.tick << ", \"pre\": " << ex.precursor
                   << ", \"conseq\": " << ex.consequence << ", \"score\": " << ex.score << "}";
                if (ei + 1 < lim) js << ",";
            }
        }
        js << "]}" << (ai + 1 < all_results.size() ? "," : "") << "\n";
    }
    js << "  ]";
    if (run_regime) {
        auto mean_reg = [](const std::vector<RegimeMetrics>& v) {
            double s1c=0, s1a=0, s2r=0, s2a=0, sp=0, sr=0;
            bool fin = true;
            for (const auto& x : v) { s1c += x.s1_cutb_old; s1a += x.s1_a2c2; s2r += x.s2_rev_cutb; s2a += x.s2_a2c2; sp += x.s2_new_prec; sr += x.s2_new_rec; fin = fin && x.finite_audit; }
            double n = static_cast<double>(v.size());
            return std::make_tuple(s1c/n, s1a/n, s2r/n, s2a/n, sp/n, sr/n, fin);
        };
        auto [a1c, a1a, a2r, a2a, ap, ar, af] = mean_reg(reg_intact);
        auto [b1c, b1a, b2r, b2a, bp, br, bf] = mean_reg(reg_recon);
        js << ",\n  \"regime_shift\": {\n"
           << "    \"NO_RECONSOL\": {\"s1_cutb_old\": " << a1c << ", \"s1_a2c2\": " << a1a
           << ", \"s2_rev_cutb\": " << a2r << ", \"s2_a2c2\": " << a2a << ", \"s2_new_prec\": " << ap << ", \"s2_new_rec\": " << ar << ", \"finite_audit\": " << (af ? "true" : "false") << "},\n"
           << "    \"PE_RECONSOL\": {\"s1_cutb_old\": " << b1c << ", \"s1_a2c2\": " << b1a
           << ", \"s2_rev_cutb\": " << b2r << ", \"s2_a2c2\": " << b2a << ", \"s2_new_prec\": " << bp << ", \"s2_new_rec\": " << br << ", \"finite_audit\": " << (bf ? "true" : "false") << "}\n"
           << "  }";
    }
    js << "\n}\n";
    std::ofstream ofs(out_json);
    ofs << js.str();
    std::printf("Wrote %s in %.2f s\n", out_json.c_str(), wall_s);
    return 0;
}
