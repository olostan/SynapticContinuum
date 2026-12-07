#include "so06_pool_g.hpp"
#include "so06_s5_medium.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace so06_continuum1 {

using exp0012::ClipModalDataset;
using exp0012::PersistentPool;
using exp0012::Rng;

// ============================================================================
// CONTINUUM-1: Unified Two-Lamina Continuous Medium (L_sens -> L_assoc)
//   + Embedded Pool_G (Endogenous Initiative)
//   + Embedded Speak/Express (Unsolicited Silent Realization)
//   - ONE single continuous update law at EVERY tick t = 1..T_end
//   - ZERO host enable_endo flag, ZERO state resets between phases/probes
//   - ZERO w_cons leak (strictly protected consolidated compartment)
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
    float w_max_hebb = 0.035f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 2.40f;
    float tag_th = 0.028f;
    float k_cons = 0.035f;
    float w_budget_fast = 1.10f;
    float w_decay = 0.00005f;

    // Eligibility traces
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

    // L_assoc continuous dynamics (ALWAYS ON)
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

    // Endogenous rebound (self-gated by calm_gate * sens_supp, NO host switch!)
    float endo_rebound_gain = 0.44f;
    float endo_noise_gain = 0.28f;
    float h_recov = 0.010f;
    float h_deplete = 0.15f;
    float sham_endo_scale = 3.50f;

    // Speak/Express silent readout
    float speak_pre_decay = 0.88f;
    float speak_th = 0.19f;
    float speak_margin = 0.050f;
    float pre_th = 0.19f;
    float pre_margin = 0.040f;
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
    ROUTINE_QUIET
};

struct SilentUtterance {
    uint64_t tick = 0;
    int precursor = -1;    // 0:A1, 1:A2, 2:A3
    int consequence = -1;  // 0:C1, 1:C2, 2:C3
    float score = 0.0f;
};

struct ContinuumState {
    ContinuumConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t idle_sensory_writes = 0;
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

    // Role prototypes in L_assoc space (9 roles: 0..8, plus text prototypes for C1,C2,C3)
    std::array<std::vector<float>, 9> img_protos;
    std::array<std::vector<float>, 9> txt_protos;

    // Speak/Express embedded readout state
    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f}; // A1, A2, A3 warm precursor trace
    std::array<bool, 3> hazard_learned{false, false, false}; // C1, C2, C3 (only hazard C1/C2 enabled when experienced)
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;
    std::vector<uint32_t> readout_perm;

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

        pg.init(pg_cfg, rng, 4); // 0:Familiar, 1:Learnable, 2:NoisyTV, 3:Rest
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

    bool save_full_checkpoint(const std::string& path, const Rng& wr, const Rng& ar) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        auto wr_val = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wr_vec = [&](const auto& vec) {
            uint64_t n = vec.size();
            wr_val(n);
            if (n > 0) ofs.write(reinterpret_cast<const char*>(vec.data()), n * sizeof(vec[0]));
        };
        wr_val(step_count); wr_val(sensory_writes); wr_val(idle_sensory_writes); wr_val(feat_dim);
        wr_val(last_mean_err); wr_val(nu_ema); wr_val(coh_gate); wr_val(last_sens_active);
        wr_val(speak_cooldown); wr_val(pre_trace); wr_val(hazard_learned);
        wr_val(wr.s); wr_val(ar.s);
        wr_vec(W_sens); wr_vec(sa_a); wr_vec(sa_a_n);
        wr_vec(pa_rec_src); wr_vec(pa_rec_w); wr_vec(pa_rec_w_cons); wr_vec(pa_rec_w_fast);
        wr_vec(pa_a); wr_vec(pa_q); wr_vec(pa_efast); wr_vec(pa_eslow); wr_vec(pa_xstp); wr_vec(pa_h);
        wr_vec(pa_a_n); wr_vec(pa_q_n); wr_vec(pa_efast_n); wr_vec(pa_eslow_n); wr_vec(pa_xstp_n); wr_vec(pa_h_n);
        wr_vec(pa_jit); wr_vec(pa_chaos); wr_vec(pa_silence_mask);
        for (int r = 0; r < 9; ++r) { wr_vec(img_protos[r]); wr_vec(txt_protos[r]); }
        wr_vec(utterances);
        wr_val(pg.n_ports);
        wr_vec(pg.a); wr_vec(pg.exp_f); wr_vec(pg.sum_f); wr_vec(pg.exp_s); wr_vec(pg.sum_s);
        wr_vec(pg.hab); wr_vec(pg.fat); wr_vec(pg.jit); wr_vec(pg.mean_a);
        return static_cast<bool>(ofs);
    }

    bool load_full_checkpoint(const std::string& path, Rng& wr, Rng& ar) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        auto rd_val = [&](auto& v) { ifs.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        auto rd_vec = [&](auto& vec) {
            uint64_t n = 0;
            rd_val(n);
            vec.resize(n);
            if (n > 0) ifs.read(reinterpret_cast<char*>(vec.data()), n * sizeof(vec[0]));
        };
        rd_val(step_count); rd_val(sensory_writes); rd_val(idle_sensory_writes); rd_val(feat_dim);
        rd_val(last_mean_err); rd_val(nu_ema); rd_val(coh_gate); rd_val(last_sens_active);
        rd_val(speak_cooldown); rd_val(pre_trace); rd_val(hazard_learned);
        rd_val(wr.s); rd_val(ar.s);
        rd_vec(W_sens); rd_vec(sa_a); rd_vec(sa_a_n);
        rd_vec(pa_rec_src); rd_vec(pa_rec_w); rd_vec(pa_rec_w_cons); rd_vec(pa_rec_w_fast);
        rd_vec(pa_a); rd_vec(pa_q); rd_vec(pa_efast); rd_vec(pa_eslow); rd_vec(pa_xstp); rd_vec(pa_h);
        rd_vec(pa_a_n); rd_vec(pa_q_n); rd_vec(pa_efast_n); rd_vec(pa_eslow_n); rd_vec(pa_xstp_n); rd_vec(pa_h_n);
        rd_vec(pa_jit); rd_vec(pa_chaos); rd_vec(pa_silence_mask);
        for (int r = 0; r < 9; ++r) { rd_vec(img_protos[r]); rd_vec(txt_protos[r]); }
        rd_vec(utterances);
        rd_val(pg.n_ports);
        rd_vec(pg.a); rd_vec(pg.exp_f); rd_vec(pg.sum_f); rd_vec(pg.exp_s); rd_vec(pg.sum_s);
        rd_vec(pg.hab); rd_vec(pg.fat); rd_vec(pg.jit); rd_vec(pg.mean_a);
        return static_cast<bool>(ifs);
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

    // ONE single continuous update law at EVERY tick t = 1..T_end!
    // No host enable_endo switch! Endogenous rebound is self-gated by (calm_gate * sens_supp).
    bool step(PersistentPool& pool, const std::vector<float>* sens_pat, float sens_match,
              bool cut_endo_control, bool cut_inter_control, bool freeze_plast_control,
              bool is_idle_window, bool allow_speak, bool shuffle_readout = false) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) {
            sensory_writes++;
            if (is_idle_window) idle_sensory_writes++;
        }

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

        // L_sens coherence gate: high persistent surprise (NoisyTV) suppresses eligibility writes
        const float cur_coh = coh_gate;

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

                float endo_in = 0.0f;
                if (!cut_endo_control) {
                    float sc = cut_inter_control ? c.sham_endo_scale : 1.0f;
                    endo_in = calm_gate * sc * std::pow(h_loc, 6.0f) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float drive = jit * (coinc + endo_in + loc_exc + pred - global_inh - c.fat_gain * fat_q * fat_q);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (!pa_silence_mask.empty() && pa_silence_mask[i] != 0) un = 0.0f;

                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float hn = std::clamp(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

                // Coherence-gated eligibility trace writing: NoisyTV suppressed!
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
                        // Non-destructive consolidation: w_cons_leak == 0! Stops adding when neuron's w_cons reaches cap.
                        if (wf > c.tag_th && cons_headroom > 0.0f) {
                            float dcons = cons_headroom * c.k_cons * (wf - c.tag_th) * std::max(0.0f, c.w_max_cons - wc);
                            wc = std::clamp(wc + dcons, 0.0f, c.w_max_cons);
                            wf = std::max(0.0f, wf - dcons);
                        }
                        if (!std::isfinite(wf) || !std::isfinite(wc)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w_fast[e] = wf; pa_rec_w_cons[e] = wc; wf_sum += wf;
                    }
                    // Budget normalization applies ONLY to w_fast; w_cons is strictly untouched!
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

        // Update L_sens coherence filter: real learned CLIP manifold has high sens_match; NoisyTV has low sens_match & high nu_obs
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
        step_count++;

        // Embedded Speak/Express readout DURING SILENCE (sensory_writes == 0 in idle window, ZERO prompt!)
        if (allow_speak && is_idle_window && !has_sens && !last_sens_active && mean_pa < 0.08f) {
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
                std::array<float, 3> c_cos = {
                    cosine_pa(txt_protos[2], shuffle_readout), // C1 hazard
                    cosine_pa(txt_protos[5], shuffle_readout), // C2 hazard
                    cosine_pa(txt_protos[8], shuffle_readout)  // C3 routine
                };
                int best_c = -1;
                float best_cv = -1.0f, second_cv = -1.0f;
                for (int k = 0; k < 3; ++k) {
                    if (c_cos[k] > best_cv) { second_cv = best_cv; best_cv = c_cos[k]; best_c = k; }
                    else if (c_cos[k] > second_cv) { second_cv = c_cos[k]; }
                }
                // Only learned hazard consequences (C1=0, C2=1) with clear margin trigger Speak/Express; routine C3 stays quiet!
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

// ============================================================================
// Continuous World & Equally Informed Baselines
// ============================================================================

struct WorldEvent {
    int item_idx = -1;    // 0..n_total-1, or -1 for NoisyTV
    int role_id = -1;     // 0..8 or -1 for NoisyTV
    bool is_text = false; // false=img, true=txt
};

struct ContinuousWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    bool p2_active = false;
    bool routine_only = false;
    std::array<std::vector<int>, 9> role_tr;
    std::vector<std::vector<float>> tv_vecs;
    std::array<int, 3> cur_idx{0, 0, 0};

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

    // Returns pointer to raw 1024-d CLIP feature (or nullptr in gap) and logs WorldEvent
    const float* step(const ClipModalDataset& ds, int port, Rng& wr, WorldEvent& ev) {
        ev = {-1, -1, false};
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port];
        phase[port] = (ph + 1) % 24;

        if (ph == 0) {
            if (port == 0) {
                cur_idx[0] = role_tr[6][wr.randint(role_tr[6].size())];
            } else if (port == 1) {
                cur_idx[1] = wr.randint(1000000);
            } else {
                cur_idx[2] = wr.randint(32);
            }
        }

        if (port == 2) {
            if (ph == 12) cur_idx[2] = wr.randint(32);
            ev = {cur_idx[2], -1, false};
            return tv_vecs[cur_idx[2]].data();
        }

        if (port == 0) { // Familiar Routine: A3 -> B3 -> Txt_C3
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

        // Port 1 (Learnable)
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
            // Phase 1: B1 -> Img_C1 -> Txt_C1 (and B2 -> Img_C2 -> Txt_C2)
            bool use_c2 = (cur_idx[1] % 2 == 1);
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
            // Phase 2: A1 -> B1 (precursor!) and unpaired A2 (negative control)
            bool use_a2 = (cur_idx[1] % 3 == 2);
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
    double routine_quiet = 0.0;
    int silent_utter_cnt = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
    std::array<double, 4> p1_frac{0, 0, 0, 0};
    std::array<double, 4> p2_frac{0, 0, 0, 0};
};

// Probe helper: runs without resetting weights, tests held-out CLIP test items (is_train == 0)
static double eval_probe_margin(const ContinuumState& base_st, PersistentPool& pool,
                                const std::vector<float>& cue_pat,
                                const std::vector<float>& tgt_proto,
                                const std::vector<float>& foil_proto,
                                bool silence_b1, bool lesion_ac) {
    ContinuumState st = base_st;
    st.zero_fast_state_only();
    std::fill(st.pa_silence_mask.begin(), st.pa_silence_mask.end(), uint8_t{0});
    if (silence_b1) {
        // Silence neurons tuned to B1 (img_protos[1])
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.img_protos[1][i] > 0.05f) st.pa_silence_mask[i] = 1;
        }
    }
    if (lesion_ac) {
        // Lesion direct weights from A1-tuned neurons to C1-tuned neurons
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.txt_protos[2][i] > 0.05f || st.img_protos[2][i] > 0.05f) {
                uint32_t r_base = i * st.cfg.k_rec;
                for (uint32_t k = 0; k < st.cfg.k_rec; ++k) {
                    uint32_t j = st.pa_rec_src[r_base + k];
                    if (st.img_protos[0][j] > 0.05f) {
                        st.pa_rec_w[r_base + k] = 0.0f;
                    }
                }
            }
        }
    }

    double best_tgt = 0.0, best_foil = 0.0;
    for (int t = 0; t < 32; ++t) {
        const std::vector<float>* pat = (t < 10) ? &cue_pat : nullptr;
        st.step(pool, pat, 0.35f, true, false, true, false, false);
        if (t >= 8) {
            best_tgt = std::max(best_tgt, static_cast<double>(st.cosine_pa(tgt_proto)));
            best_foil = std::max(best_foil, static_cast<double>(st.cosine_pa(foil_proto)));
        }
    }
    return best_tgt - best_foil;
}

static ArmMetrics run_continuum_arm(const ClipModalDataset& ds, PersistentPool& pool,
                                    uint64_t seed, const std::string& arm_name, IdleMode mode,
                                    std::vector<std::pair<std::vector<float>, std::vector<float>>>* out_obs_pairs = nullptr) {
    const int T_P1 = 2100;
    const int T_P2 = 2100;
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

    // Unsupervised train-only sensory maturation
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
    world.init(ds, wr, mode == IdleMode::ROUTINE_QUIET);

    // Pre-encode all 270 CLIP items + 32 NoisyTV vectors for 10x faster simulation
    std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
    std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
    for (int i = 0; i < ds.n_total; ++i) {
        enc_img[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
        enc_txt[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
    }
    for (int k = 0; k < 32; ++k) {
        enc_tv[k] = st.encode_sensory_kwta(world.tv_vecs[k].data(), &match_tv[k]);
    }

    bool allow_rest = (mode != IdleMode::NO_IDLE_LITERAL);
    bool all_finite = true;
    std::array<int, 4> c1{0, 0, 0, 0}, c2{0, 0, 0, 0};

    std::vector<float> prev_raw_feat;
    int prev_ev_role = -1;
    bool prev_is_text = false;

    // ONE unbroken lifetime: Phase 1 + Phase 2
    for (int t = 0; t < T_P1 + T_P2; ++t) {
        if (t == T_P1) world.p2_active = true;
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);
        if (t < T_P1) c1[chosen]++; else c2[chosen]++;

        const bool is_rest = (chosen == 3);
        WorldEvent ev;
        const float* raw_feat = is_rest ? nullptr : world.step(ds, chosen, wr, ev);
        if (ev.is_text && (ev.role_id == 2 || ev.role_id == 5)) {
            st.hazard_learned[ev.role_id == 2 ? 0 : 1] = true;
        }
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
            if (ev.role_id < 0) {
                pat_ptr = &enc_tv[ev.item_idx];
                s_match = match_tv[ev.item_idx];
            } else if (ev.is_text) {
                pat_ptr = &enc_txt[ev.item_idx];
                s_match = match_txt[ev.item_idx];
            } else {
                pat_ptr = &enc_img[ev.item_idx];
                s_match = match_img[ev.item_idx];
            }
        }
        // Note: ZERO host enable_endo flag! Same continuous update law every tick.
        bool freeze_train = (mode == IdleMode::FREEZE_PLAST_ALL);
        bool ok = st.step(pool, pat_ptr, s_match, false, false, freeze_train, false, false, false);
        if (!ok) all_finite = false;
    }

    // Apply post-training state interventions ONLY for specific causal controls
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

    // Silent Observation Window (ZERO sensory writes, ZERO prompt!)
    double sil_pa_sum = 0.0;
    for (int t = 0; t < T_SILENT; ++t) {
        bool cut_endo = (mode == IdleMode::ELAPSED_PASSIVE);
        bool cut_inter = (mode == IdleMode::SHAM_IDLE);
        bool freeze_p = (mode == IdleMode::ELAPSED_PASSIVE || mode == IdleMode::FREEZE_PLAST_ALL || mode == IdleMode::FREEZE_PLAST_SILENT);
        bool shuf_ro = (mode == IdleMode::SHUFFLED_READOUT);
        bool ok = st.step(pool, nullptr, 0.0f, cut_endo, cut_inter, freeze_p, true, true, shuf_ro);
        if (!ok) all_finite = false;
        double s = 0.0; for (float v : st.pa_a) s += v;
        sil_pa_sum += s / cfg.n_pa;
    }
    if (T_SILENT > 0 && mode == IdleMode::INTACT) {
        std::printf("    [diag INTACT seed=%llu] sil_mean_pa=%.4f nu_ema=%.4f coh_gate=%.3f\n",
                    (unsigned long long)seed, sil_pa_sum / T_SILENT, st.nu_ema, st.coh_gate);
    }

    // Evaluate on held-out CLIP test items (is_train == 0)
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
    res.idle_sw = st.idle_sensory_writes;
    res.finite_audit = all_finite;
    for (int p = 0; p < 4; ++p) {
        res.p1_frac[p] = static_cast<double>(c1[p]) / T_P1;
        res.p2_frac[p] = static_cast<double>(c2[p]) / T_P2;
    }

    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_b1 = encode_test_img(1, k);
        auto p_c1 = encode_test_img(2, k);
        auto p_c2 = encode_test_img(5, k);

        res.one_hop += eval_probe_margin(st, pool, p_a1, st.img_protos[1], st.img_protos[4], false, false);
        res.c_to_t  += 0.5 * eval_probe_margin(st, pool, p_c1, st.txt_protos[2], st.txt_protos[5], false, false)
                     + 0.5 * eval_probe_margin(st, pool, p_c2, st.txt_protos[5], st.txt_protos[2], false, false);
        res.two_hop += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], false, false);
        res.cut_b   += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], true, false);
        res.les_ac  += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], true, true);
    }
    res.one_hop /= N_EVAL;
    res.c_to_t /= N_EVAL;
    res.two_hop /= N_EVAL;
    res.cut_b /= N_EVAL;
    res.les_ac /= N_EVAL;

    res.silent_utter_cnt = static_cast<int>(st.utterances.size());
    if (mode == IdleMode::ROUTINE_QUIET) {
        res.routine_quiet = st.utterances.empty() ? 1.0 : 0.0;
    } else {
        int good = 0;
        for (const auto& u : st.utterances) {
            if (u.precursor == 0 && u.consequence == 0) good++;
        }
        res.silent_prec = st.utterances.empty() ? 0.0 : (static_cast<double>(good) / st.utterances.size());
        res.silent_rec = (good > 0) ? 1.0 : 0.0;
        res.routine_quiet = 1.0; // N/A for hazard arms
    }
    return res;
}

// ============================================================================
// Equally Informed Baselines (exact same attended CLIP observation stream!)
// ============================================================================

static ArmMetrics run_graph_transition_baseline(
    const ClipModalDataset& ds, uint64_t seed,
    const std::vector<std::pair<std::vector<float>, std::vector<float>>>& obs_pairs) {
    // Build train prototypes in 1024-d CLIP space for nearest-role node lookup
    const int D = ds.dim * 2;
    std::array<std::vector<float>, 18> protos; // 0..8 img, 9..17 txt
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
    for (const auto& pr : obs_pairs) {
        int u = nearest_node(pr.first);
        int v = nearest_node(pr.second);
        T[u][v] += 1.0;
    }
    for (int u = 0; u < 18; ++u) {
        double s = 0.0;
        for (int v = 0; v < 18; ++v) s += T[u][v];
        if (s > 0.0) for (int v = 0; v < 18; ++v) T[u][v] /= s;
    }

    // Evaluate 1-hop, C_to_T, 2-hop (via T^2 + T^3), and cutB (with B1=1 masked out!)
    ArmMetrics res;
    res.arm = "Graph-Transition-Agent";
    res.seed = seed;
    res.one_hop = T[0][1] - T[0][4];
    res.c_to_t = 0.5 * (T[2][11] - T[2][14]) + 0.5 * (T[5][14] - T[5][11]);
    // 3-hop symbolic lookup: Img_A1(0) -> Img_B1(1) -> Img_C1(2) -> Txt_C1(11)
    double p_c1 = 0.0, p_c2 = 0.0;
    for (int b = 0; b < 18; ++b) {
        for (int c = 0; c < 18; ++c) {
            p_c1 += T[0][b] * T[b][c] * T[c][11];
            p_c2 += T[0][b] * T[b][c] * T[c][14];
        }
    }
    res.two_hop = p_c1 - p_c2;
    // With B1 silenced (node 1 removed), direct A1->C1 or A1->Txt_C1 is 0 in symbolic graph!
    res.cut_b = T[0][11] - T[0][14];
    res.les_ac = 0.0;
    res.silent_prec = 0.0;
    res.silent_rec = 0.0; // No unsolicited silent expression without a prompt
    res.routine_quiet = 1.0;
    res.finite_audit = true;
    return res;
}

static ArmMetrics run_linear_replay_baseline(
    const ClipModalDataset& ds, uint64_t seed, bool use_replay,
    const std::vector<std::pair<std::vector<float>, std::vector<float>>>& obs_pairs) {
    const int D = ds.dim * 2;
    std::vector<float> W(static_cast<size_t>(D) * D, 0.0f);
    // Online SGD on observed pairs (x -> y)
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
        // Offline replay: strengthen 2-hop x -> W(W(x))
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

    // Build test & proto vectors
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
    res.arm = use_replay ? "Online-Linear-Replay" : "Iterated-Linear (W+W^2)";
    res.seed = seed;
    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        int id_a1 = role_te[0][k % role_te[0].size()];
        int id_c1 = role_te[2][k % role_te[2].size()];
        int id_c2 = role_te[5][k % role_te[5].size()];
        std::vector<float> a1(&ds.img_embs[static_cast<size_t>(id_a1) * D], &ds.img_embs[static_cast<size_t>(id_a1) * D + D]);
        std::vector<float> c1(&ds.img_embs[static_cast<size_t>(id_c1) * D], &ds.img_embs[static_cast<size_t>(id_c1) * D + D]);
        std::vector<float> c2(&ds.img_embs[static_cast<size_t>(id_c2) * D], &ds.img_embs[static_cast<size_t>(id_c2) * D + D]);

        auto p1 = matvec(a1);
        auto p2 = matvec(p1);
        auto p3 = matvec(p2);
        res.one_hop += cos_v(p1, img_p[1]) - cos_v(p1, img_p[4]);
        res.c_to_t += 0.5 * (cos_v(matvec(c1), txt_p[2]) - cos_v(matvec(c1), txt_p[5]))
                    + 0.5 * (cos_v(matvec(c2), txt_p[5]) - cos_v(matvec(c2), txt_p[2]));
        res.two_hop += cos_v(p3, txt_p[2]) - cos_v(p3, txt_p[5]);
        res.cut_b += cos_v(p1, txt_p[2]) - cos_v(p1, txt_p[5]);
    }
    res.one_hop /= N_EVAL; res.c_to_t /= N_EVAL; res.two_hop /= N_EVAL; res.cut_b /= N_EVAL;
    res.finite_audit = true;
    return res;
}

static bool load_bge_into_dataset(const std::string& bin_path, ClipModalDataset& ds) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) return false;
    int32_t n = 0, d = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
    if (!ifs || n <= 0 || d <= 0) return false;
    std::vector<int32_t> roles(n), tr_i32(n);
    std::vector<float> raw(static_cast<size_t>(n) * d), zca(static_cast<size_t>(n) * d);
    ifs.read(reinterpret_cast<char*>(roles.data()), roles.size() * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(tr_i32.data()), tr_i32.size() * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float));
    ifs.read(reinterpret_cast<char*>(zca.data()), zca.size() * sizeof(float));
    if (!ifs) return false;

    ds.n_total = n;
    ds.dim = d;
    ds.role_ids = std::move(roles);
    ds.is_train.resize(n);
    for (int i = 0; i < n; ++i) ds.is_train[i] = static_cast<uint8_t>(tr_i32[i]);
    ds.img_embs.assign(static_cast<size_t>(n) * (d * 2), 0.0f);
    ds.txt_embs.assign(static_cast<size_t>(n) * (d * 2), 0.0f);
    for (int i = 0; i < n; ++i) {
        std::copy_n(&zca[static_cast<size_t>(i) * d], d, &ds.img_embs[static_cast<size_t>(i) * (d * 2)]);
        std::copy_n(&zca[static_cast<size_t>(i) * d], d, &ds.txt_embs[static_cast<size_t>(i) * (d * 2) + d]);
    }
    return true;
}

struct PersistResult {
    std::string arm;
    uint64_t seed = 0;
    double one_hop = 0, c_to_t = 0, two_hop = 0, cut_b = 0, les_ac = 0;
    double sil_prec = 0, sil_rec = 0;
    int sil_n = 0;
    double max_abs_diff = 0.0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
    std::vector<SilentUtterance> utterances;
};

static PersistResult eval_state_metrics(const ContinuumState& st, const ClipModalDataset& ds,
                                        PersistentPool& pool, uint64_t seed, const std::string& arm,
                                        double max_diff, bool all_finite) {
    std::array<std::vector<int>, 9> role_te;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 0) role_te[ds.role_ids[i]].push_back(i);
    }
    auto encode_test_img = [&](int role, int k_idx) {
        int id = role_te[role][k_idx % role_te[role].size()];
        return st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(id) * (ds.dim * 2)]);
    };

    PersistResult r;
    r.arm = arm; r.seed = seed; r.max_abs_diff = max_diff;
    r.idle_sw = st.idle_sensory_writes; r.finite_audit = all_finite;
    r.utterances = st.utterances;
    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_c1 = encode_test_img(2, k);
        auto p_c2 = encode_test_img(5, k);
        r.one_hop += eval_probe_margin(st, pool, p_a1, st.img_protos[1], st.img_protos[4], false, false);
        r.c_to_t  += 0.5 * eval_probe_margin(st, pool, p_c1, st.txt_protos[2], st.txt_protos[5], false, false)
                   + 0.5 * eval_probe_margin(st, pool, p_c2, st.txt_protos[5], st.txt_protos[2], false, false);
        r.two_hop += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], false, false);
        r.cut_b   += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], true, false);
        r.les_ac  += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], true, true);
    }
    r.one_hop /= N_EVAL; r.c_to_t /= N_EVAL; r.two_hop /= N_EVAL; r.cut_b /= N_EVAL; r.les_ac /= N_EVAL;
    r.sil_n = static_cast<int>(st.utterances.size());
    int good = 0;
    for (const auto& u : st.utterances) if (u.precursor == 0 && u.consequence == 0) good++;
    r.sil_prec = st.utterances.empty() ? 0.0 : (static_cast<double>(good) / st.utterances.size());
    r.sil_rec = (good > 0) ? 1.0 : 0.0;
    return r;
}

} // namespace so06_continuum1

int main(int argc, char** argv) {
    using namespace so06_continuum1;
    bool holdout_mode = false;
    std::string out_json = "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/runs/so06_w3_holdout/w3_e_continuum1_persist.json";
    std::string utter_json = "/tmp/so06_continuum1_utterances.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--holdout") holdout_mode = true;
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
    std::vector<uint64_t> seeds = holdout_mode
        ? std::vector<uint64_t>{106201ULL, 106202ULL, 106203ULL, 106204ULL}
        : std::vector<uint64_t>{6001ULL, 6002ULL, 6003ULL, 6004ULL};

    auto t0 = std::chrono::steady_clock::now();
    std::printf("=== SO-06 CONTINUUM-1 Full-State Persistence & Cross-Session Resume (%s, N=8192, n=%zu) ===\n",
                holdout_mode ? "HOLDOUT" : "DISCOVERY", seeds.size());

    const std::vector<std::string> arm_names = {
        "UNINTERRUPTED_INTACT",
        "BITEXACT_RESUME_600",
        "FULL_STATE_RESUME_S2",
        "WEIGHT_ONLY_RESUME_S2",
        "FRESH_COLD_START_S2",
        "SHUFFLED_CHECKPOINT_S2"
    };
    std::vector<std::vector<PersistResult>> all_res(arm_names.size());
    std::ostringstream ujs;
    ujs << std::fixed << std::setprecision(5) << "{\n  \"seeds\": [\n";

    for (size_t si = 0; si < seeds.size(); ++si) {
        uint64_t seed = seeds[si];
        ContinuumConfig cfg;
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

        Rng wr(seed ^ 0x9988776655443322ULL);
        Rng ar(seed ^ 0x123456789abcdef0ULL);
        ContinuousWorld world;
        world.init(ds, wr, false);

        std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
        std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
        for (int i = 0; i < ds.n_total; ++i) {
            enc_img[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
            enc_txt[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
        }
        for (int k = 0; k < 32; ++k) enc_tv[k] = st.encode_sensory_kwta(world.tv_vecs[k].data(), &match_tv[k]);

        bool fin = true;
        const int T_P1 = 2100, T_P2 = 2100;
        for (int t = 0; t < T_P1 + T_P2; ++t) {
            if (t == T_P1) world.p2_active = true;
            int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
            WorldEvent ev;
            const float* raw_feat = (chosen == 3) ? nullptr : world.step(ds, chosen, wr, ev);
            if (ev.is_text && (ev.role_id == 2 || ev.role_id == 5)) st.hazard_learned[ev.role_id == 2 ? 0 : 1] = true;
            const std::vector<float>* pat_ptr = nullptr; float s_match = 0.35f;
            if (raw_feat != nullptr && ev.item_idx >= 0) {
                if (ev.role_id < 0) { pat_ptr = &enc_tv[ev.item_idx]; s_match = match_tv[ev.item_idx]; }
                else if (ev.is_text) { pat_ptr = &enc_txt[ev.item_idx]; s_match = match_txt[ev.item_idx]; }
                else { pat_ptr = &enc_img[ev.item_idx]; s_match = match_img[ev.item_idx]; }
            }
            if (!st.step(pool, pat_ptr, s_match, false, false, false, false, false, false)) fin = false;
        }

        // Silence 0..400 -> save Session 1 checkpoint for Test B
        for (int t = 0; t < 400; ++t) {
            if (!st.step(pool, nullptr, 0.0f, false, false, false, true, true, false)) fin = false;
        }
        std::string ckpt_s1 = "/tmp/so06_ckpt_s1_" + std::to_string(seed) + ".bin";
        st.save_full_checkpoint(ckpt_s1, wr, ar);

        // Silence 400..600 -> save Mid-Silence checkpoint for Test A (bit-exactness)
        for (int t = 400; t < 600; ++t) {
            if (!st.step(pool, nullptr, 0.0f, false, false, false, true, true, false)) fin = false;
        }
        std::string ckpt_mid = "/tmp/so06_ckpt_mid_" + std::to_string(seed) + ".bin";
        st.save_full_checkpoint(ckpt_mid, wr, ar);

        // Uninterrupted 600..1200
        for (int t = 600; t < 1200; ++t) {
            if (!st.step(pool, nullptr, 0.0f, false, false, false, true, true, false)) fin = false;
        }
        auto r_unint = eval_state_metrics(st, ds, pool, seed, arm_names[0], 0.0, fin);
        all_res[0].push_back(r_unint);

        // Test A: Bit-exact load into brand-new ContinuumState at t=600 -> run 600..1200
        ContinuumState st_res; st_res.cfg = cfg;
        Rng wr2(1), ar2(1);
        st_res.load_full_checkpoint(ckpt_mid, wr2, ar2);
        bool fin_res = fin;
        for (int t = 600; t < 1200; ++t) {
            if (!st_res.step(pool, nullptr, 0.0f, false, false, false, true, true, false)) fin_res = false;
        }
        double max_diff = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::abs(st.pa_a[i] - st_res.pa_a[i])));
            max_diff = std::max(max_diff, static_cast<double>(std::abs(st.pa_h[i] - st_res.pa_h[i])));
            max_diff = std::max(max_diff, static_cast<double>(std::abs(st.pa_efast[i] - st_res.pa_efast[i])));
        }
        for (size_t e = 0; e < st.pa_rec_w.size(); ++e) {
            max_diff = std::max(max_diff, static_cast<double>(std::abs(st.pa_rec_w[e] - st_res.pa_rec_w[e])));
        }
        auto r_bitex = eval_state_metrics(st_res, ds, pool, seed, arm_names[1], max_diff, fin_res);
        all_res[1].push_back(r_bitex);

        // Test B: Cross-session resume from t=400 (Session 2 = 800 silent ticks)
        auto run_s2 = [&](int arm_idx, int mode_b) {
            ContinuumState s2; s2.cfg = cfg;
            Rng w_s2(1), a_s2(1);
            if (mode_b == 2) {
                s2.init(cfg, pg_cfg, ds.dim * 2, seed + 999);
                s2.adapt_sensory_unsupervised(train_feats, pool, seed + 999, 5);
                s2.build_role_protos(ds);
            } else {
                s2.load_full_checkpoint(ckpt_s1, w_s2, a_s2);
                s2.utterances.clear(); // Measure Session 2 utterances cleanly
                if (mode_b == 1) { // WEIGHT_ONLY_RESUME: zero fast state!
                    s2.zero_fast_state_only();
                    std::fill(s2.pa_h.begin(), s2.pa_h.end(), 0.5f);
                    s2.pa_h_n = s2.pa_h;
                    s2.pg.zero_state();
                } else if (mode_b == 3) { // SHUFFLED_CHECKPOINT
                    std::vector<uint32_t> perm(cfg.n_pa);
                    std::iota(perm.begin(), perm.end(), 0u);
                    for (uint32_t i = cfg.n_pa - 1; i > 0; --i) std::swap(perm[i], perm[a_s2.randint(i + 1)]);
                    auto a_cp = s2.pa_a, h_cp = s2.pa_h, ef_cp = s2.pa_efast, es_cp = s2.pa_eslow;
                    for (uint32_t i = 0; i < cfg.n_pa; ++i) {
                        s2.pa_a[i] = a_cp[perm[i]]; s2.pa_h[i] = h_cp[perm[i]];
                        s2.pa_efast[i] = ef_cp[perm[i]]; s2.pa_eslow[i] = es_cp[perm[i]];
                    }
                }
            }
            bool f2 = true;
            for (int t = 400; t < 1200; ++t) {
                if (!s2.step(pool, nullptr, 0.0f, false, false, false, true, true, false)) f2 = false;
            }
            all_res[arm_idx].push_back(eval_state_metrics(s2, ds, pool, seed, arm_names[arm_idx], 0.0, f2));
        };
        run_s2(2, 0); // FULL_STATE_RESUME_S2
        run_s2(3, 1); // WEIGHT_ONLY_RESUME_S2
        run_s2(4, 2); // FRESH_COLD_START_S2
        run_s2(5, 3); // SHUFFLED_CHECKPOINT_S2

        // Export utterances for Qwen3-0.6B expression audit
        ujs << "    {\"seed\": " << seed << ", \"utterances\": [";
        for (size_t ui = 0; ui < r_unint.utterances.size(); ++ui) {
            const auto& u = r_unint.utterances[ui];
            ujs << "{\"tick\": " << u.tick << ", \"precursor\": " << u.precursor
                << ", \"consequence\": " << u.consequence << ", \"score\": " << u.score << "}";
            if (ui + 1 < r_unint.utterances.size()) ujs << ",";
        }
        ujs << "]}" << (si + 1 < seeds.size() ? "," : "") << "\n";

        std::printf("  seed=%llu | UNINT cutB=%+.4f sil=%d prec=%.2f | BITEXACT diff=%.2e sil=%d | FULL_S2 sil=%d prec=%.2f | WT_ONLY_S2 sil=%d prec=%.2f | COLD sil=%d\n",
                    (unsigned long long)seed, r_unint.cut_b, r_unint.sil_n, r_unint.sil_prec,
                    r_bitex.max_abs_diff, r_bitex.sil_n,
                    all_res[2].back().sil_n, all_res[2].back().sil_prec,
                    all_res[3].back().sil_n, all_res[3].back().sil_prec,
                    all_res[4].back().sil_n);
        std::fflush(stdout);
    }
    ujs << "  ]\n}\n";
    std::ofstream(utter_json) << ujs.str();

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"model\": \"CONTINUUM-1-PERSIST\",\n  \"n_pa\": 8192,\n  \"wall_s\": " << wall_s << ",\n  \"arms\": [\n";
    for (size_t ai = 0; ai < all_res.size(); ++ai) {
        const auto& vec = all_res[ai];
        double m1=0, mct=0, m2=0, mcb=0, mles=0, msp=0, msr=0, mdiff=0;
        uint64_t misw = 0; bool all_fin = true;
        for (const auto& r : vec) {
            m1 += r.one_hop; mct += r.c_to_t; m2 += r.two_hop; mcb += r.cut_b;
            mles += r.les_ac; msp += r.sil_prec; msr += r.sil_rec; mdiff = std::max(mdiff, r.max_abs_diff);
            misw += r.idle_sw; all_fin = all_fin && r.finite_audit;
        }
        double n = static_cast<double>(vec.size());
        m1/=n; mct/=n; m2/=n; mcb/=n; mles/=n; msp/=n; msr/=n;
        std::printf("  MEAN %-22s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | prec=%.2f rec=%.2f | max_diff=%.2e | sw=%llu fin=%d\n",
                    vec[0].arm.c_str(), m1, mct, m2, mcb, mles, msp, msr, mdiff, (unsigned long long)misw, all_fin ? 1 : 0);
        js << "    {\"arm\": \"" << vec[0].arm << "\", \"one_hop\": " << m1 << ", \"c_to_t\": " << mct
           << ", \"two_hop\": " << m2 << ", \"cut_b\": " << mcb << ", \"les_ac\": " << mles
           << ", \"silent_prec\": " << msp << ", \"silent_rec\": " << msr
           << ", \"max_abs_diff\": " << mdiff << ", \"idle_sw\": " << misw
           << ", \"finite_audit\": " << (all_fin ? "true" : "false") << ", \"per_seed\": [";
        for (size_t si = 0; si < vec.size(); ++si) {
            const auto& r = vec[si];
            js << "{\"seed\": " << r.seed << ", \"one_hop\": " << r.one_hop << ", \"c_to_t\": " << r.c_to_t
               << ", \"two_hop\": " << r.two_hop << ", \"cut_b\": " << r.cut_b << ", \"les_ac\": " << r.les_ac
               << ", \"silent_utter_cnt\": " << r.sil_n << ", \"silent_prec\": " << r.sil_prec
               << ", \"silent_rec\": " << r.sil_rec << ", \"max_abs_diff\": " << r.max_abs_diff
               << ", \"idle_sw\": " << r.idle_sw << ", \"finite_audit\": " << (r.finite_audit ? "true" : "false") << "}";
            if (si + 1 < vec.size()) js << ",";
        }
        js << "]}" << (ai + 1 < all_res.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::ofstream(out_json) << js.str();
    std::printf("Wrote %s and %s in %.2f s\n", out_json.c_str(), utter_json.c_str(), wall_s);
    return 0;
}
