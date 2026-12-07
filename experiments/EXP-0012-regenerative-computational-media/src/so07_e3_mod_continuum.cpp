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

namespace so07_e3_mod_continuum {

using exp0012::ClipModalDataset;
using exp0012::PersistentPool;
using exp0012::Rng;

// ============================================================================
// ModContinuum (SO-07 Epoch 3 Track E3-B):
//   Third-generation continuum substrate where multidimensional context
//   modulation m(t) in R^6 (Sanger-Oja P_ctx + heterogeneous r_gain/r_plast)
//   + soft/local micro-column divisive normalization (ZERO global hard k-WTA!)
//   IS the core regulatory engine.
//
//   Unified capabilities in ONE continuous mixed sensory/quiet lifetime:
//     (a) Non-destructive 1-hop & unmasked 2-hop retention + silent 2-hop
//         consolidation (cutB > 0, lesAC drop) beating NO_IDLE_LITERAL,
//         ELAPSED_PASSIVE, SHAM_IDLE, FREEZE_PLAST_SILENT, and SCALAR_ONLY (m=0).
//     (b) Regime-shift revision (B1 -> C1_new) while preserving untouched A2->C2,
//         plus competing-context disambiguation & CONTEXT_TRANSPLANT.
//     (c) Endogenous silent emission & ROUTINE_QUIET (no host allow_speak /
//         is_idle_window / hazard_learned), reporting both root_hit and
//         true event_recall/precision, plus Graph-Transition & Linear-Replay.
//     (d) Leak-free distributed state dump (--dump-states <jsonl>): 64 pooled
//         column means + m[0..5] + 4 global scalars = 74-d (ZERO role/cos leaks!).
// ============================================================================

static constexpr int D_MOD = 6;
static constexpr uint32_t N_COLS = 64;
static constexpr uint32_t COL_SZ = 64;
static constexpr uint32_t N_NODES = N_COLS * COL_SZ; // 4096

struct ModContinuumConfig {
    uint32_t n_pa = N_NODES;
    uint32_t n_cols = N_COLS;
    uint32_t col_sz = COL_SZ;
    uint32_t k_rec = 128;

    // L_sens soft local competition & predictability filter (ZERO hard k-WTA)
    float sens_gain = 3.20f;
    float kappa_pred = 2.05f;
    float nu_scale = 16.0f;
    float nu_coh_th = 0.36f;
    float nu_coh_span = 0.24f;

    // Two-compartment non-destructive plasticity (w_cons_leak == 0!)
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.045f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 4.20f;
    float tag_th = 0.022f;
    float k_cons = 0.070f;
    float w_budget_fast = 1.40f;
    float w_decay = 0.00002f;

    // Sensory-PE mismatch reconsolidation (for regime shifts)
    float eta_pe_reconsol = 1.80f;

    // Eligibility traces
    float e_act_th = 0.13f;
    float e_fast_decay = 0.925f;
    float e_fast_rate = 0.36f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.14f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.18f;
    float pre_quiet_th = 0.12f;
    float eta_hebb = 0.45f;
    float eta_fast = 16.0f;
    float eta_slow = 6.00f;
    float ltd_rate = 0.012f;

    // L_assoc continuous dynamics with soft/local micro-column divisive norm
    float fire_th = 0.19f;
    float intra_gain = 0.65f;
    float loc_exc_gain = 0.45f;
    float rec_drive_gain = 3.00f;
    float g_inh = 11.00f;
    float div_col = 0.28f;   // Local micro-column divisive normalization
    float div_glob = 0.65f;  // Local recurrent divisive normalization
    float fat_gain = 0.42f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    // Endogenous rebound (self-gated by calm_gate * sens_supp, NO host switch!)
    float endo_rebound_gain = 0.42f;
    float endo_noise_gain = 0.24f;
    float h_recov = 0.011f;
    float h_deplete = 0.15f;
    float sham_endo_scale = 3.50f;

    // History-sensitive modulation (IOR + LP)
    float occ_fast_decay = 0.985f;
    float occ_fast_rate = 0.040f;
    float occ_slow_decay = 0.996f;
    float occ_slow_rate = 0.012f;
    float lp_ema_decay = 0.97f;
    float hist_ior_gain = 1.40f;
    float expr_occ_decay = 0.992f;
    float expr_ior_gain = 0.18f;
    float fam_supp_gain = 2.60f;

    // Multidimensional context modulation
    float mod_gain_scale = 0.30f;
    float mod_plast_scale = 0.85f;
    float eta_p_ctx = 0.006f;
    float eta_r_adapt = 0.006f;

    // Endogenous Speak/Express readout (NO host allow_speak / is_idle_window / hazard_learned!)
    float speak_pre_decay = 0.86f;
    float speak_th = 0.165f;
    float speak_margin = 0.015f;
    float pre_th = 0.160f;
    float pre_margin = 0.012f;
    int speak_refract = 45;
};

enum class IdleMode {
    INTACT = 0,
    SCALAR_ONLY,
    NO_IDLE_LITERAL,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    FREEZE_PLAST_SILENT,
    ROUTINE_QUIET
};

struct SilentUtterance {
    uint64_t tick = 0;
    int precursor = -1;    // 0:A1, 1:A2, 2:A3
    int consequence = -1;  // 0:C1, 1:C2, 2:C3
    float score = 0.0f;
    float margin = 0.0f;
    float fam_score = 0.0f;
};

struct ModContinuumState {
    ModContinuumConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;     // Actual sensory input writes
    uint64_t silent_plast_ticks = 0; // Plasticity ticks during silent windows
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
    std::vector<float> pa_a_bar, pa_a_bar_n, pa_a_fast, pa_a_fast_n;
    std::vector<float> pa_pred, pa_pred_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> pa_silence_mask;

    // History-sensitive modulation traces
    std::vector<float> occ_fast, occ_slow, occ_fast_n, occ_slow_n;
    std::vector<float> lp_trace, lp_trace_n;
    std::array<float, 3> expr_occ{0.0f, 0.0f, 0.0f};

    // Multidimensional context modulation m(t) in R^6 + Sanger P_ctx + receptors
    std::array<float, D_MOD> m{};
    std::vector<float> r_gain;   // n_pa * D_MOD
    std::vector<float> r_plast;  // n_pa * D_MOD
    std::vector<float> p_ctx;    // D_MOD * n_pa
    std::vector<float> x_ext_ema;
    float pe_fast = 0.0f;
    float pe_slow = 0.0f;
    bool m_frozen = false;

    // Role prototypes in L_assoc space (observer readout interface only)
    std::array<std::vector<float>, 9> img_protos;
    std::array<std::vector<float>, 9> txt_protos;

    // Endogenous Speak/Express readout state
    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f};
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;

    void init(const ModContinuumConfig& c, const so06::PoolGConfig& pg_cfg, int32_t dim, uint64_t seed) {
        cfg = c;
        feat_dim = dim;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;
        silent_plast_ticks = 0;
        last_mean_err = 0.0;
        nu_ema = 0.0f;
        coh_gate = 1.0f;
        last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f};
        expr_occ = {0.0f, 0.0f, 0.0f};
        speak_cooldown = 0;
        utterances.clear();
        m.fill(0.0f);
        pe_fast = 0.0f;
        pe_slow = 0.0f;
        m_frozen = false;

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
        x_ext_ema.assign(c.n_pa, 0.0f);

        pa_rec_src.resize(static_cast<size_t>(c.n_pa) * c.k_rec);
        pa_rec_w.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_cons.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_fast.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.0f);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            uint32_t my_col = i / c.col_sz;
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = 0;
                // 35% local micro-column band, 65% global (allows rich multi-hop & cross-talk)
                if (rng.uniform_f(0.0f, 1.0f) < 0.35f) {
                    uint32_t col_lo = (my_col > 2) ? (my_col - 2) * c.col_sz : 0;
                    uint32_t col_hi = std::min(c.n_pa, (my_col + 3) * c.col_sz);
                    j = col_lo + (rng.next_u32() % (col_hi - col_lo));
                } else {
                    j = rng.next_u32() % c.n_pa;
                }
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[static_cast<size_t>(i) * c.k_rec + k] = j;
            }
        }

        pa_a.assign(c.n_pa, 0.0f);
        pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f);
        pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_a_bar.assign(c.n_pa, 0.03f);
        pa_a_fast.assign(c.n_pa, 0.0f);
        pa_pred.assign(c.n_pa, 0.0f);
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
        pa_a_bar_n = pa_a_bar; pa_a_fast_n = pa_a_fast; pa_pred_n = pa_pred;
        pa_silence_mask.assign(c.n_pa, 0);

        occ_fast.assign(c.n_pa, 0.0f);
        occ_slow.assign(c.n_pa, 0.0f);
        occ_fast_n = occ_fast;
        occ_slow_n = occ_slow;
        lp_trace.assign(c.n_pa, 0.0f);
        lp_trace_n = lp_trace;

        // Initialize heterogeneous receptors r_gain, r_plast
        r_gain.resize(static_cast<size_t>(c.n_pa) * D_MOD);
        r_plast.resize(static_cast<size_t>(c.n_pa) * D_MOD);
        auto rand_norm = [&]() {
            float u1 = std::max(1e-6f, rng.uniform_f(0.0f, 1.0f));
            float u2 = rng.uniform_f(0.0f, 1.0f);
            return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
        };
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            double ng = 1e-8, np = 1e-8;
            for (int d = 0; d < D_MOD; ++d) {
                float vg = rand_norm();
                float vp = 0.8f * vg + 0.4f * rand_norm();
                r_gain[i * D_MOD + d] = vg;
                r_plast[i * D_MOD + d] = vp;
                ng += static_cast<double>(vg) * vg;
                np += static_cast<double>(vp) * vp;
            }
            float ig = static_cast<float>(0.85 / std::sqrt(ng));
            float ip = static_cast<float>(1.15 / std::sqrt(np));
            for (int d = 0; d < D_MOD; ++d) {
                r_gain[i * D_MOD + d] *= ig;
                r_plast[i * D_MOD + d] *= ip;
            }
        }

        // Initialize Sanger-Oja projection P_ctx (unit-norm rows)
        p_ctx.resize(static_cast<size_t>(D_MOD) * c.n_pa);
        for (int d = 0; d < D_MOD; ++d) {
            double n2 = 1e-8;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float v = rand_norm();
                p_ctx[static_cast<size_t>(d) * c.n_pa + i] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(n2));
            for (uint32_t i = 0; i < c.n_pa; ++i) p_ctx[static_cast<size_t>(d) * c.n_pa + i] *= inv;
        }

        pg.init(pg_cfg, rng, 4); // 0:Familiar, 1:Learnable, 2:NoisyTV, 3:Rest
    }

    // Unsupervised sensory adaptation using soft local micro-column competition (ZERO hard k-WTA!)
    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats,
                                    PersistentPool& pool, uint64_t seed, int epochs = 5) {
        Rng rng(seed + 777);
        std::vector<int> order(train_feats.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> dots(cfg.n_pa);

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                size_t j = rng.next_u32() % (i + 1);
                std::swap(order[i], order[j]);
            }
            float eta = 0.14f * (1.0f - 0.6f * static_cast<float>(ep) / epochs);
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
                // Soft-temperature softmax within each micro-column (ZERO hard k-WTA)
                pool.parallel_for(cfg.n_cols, [&](uint32_t clo, uint32_t chi, uint32_t) {
                    constexpr float beta = 28.0f;
                    for (uint32_t c = clo; c < chi; ++c) {
                        uint32_t base = c * cfg.col_sz;
                        float max_d = -1e9f;
                        for (uint32_t j = 0; j < cfg.col_sz; ++j) max_d = std::max(max_d, dots[base + j]);
                        double sum_e = 1e-8;
                        std::array<float, COL_SZ> ex{};
                        for (uint32_t j = 0; j < cfg.col_sz; ++j) {
                            float e = std::exp(std::clamp(beta * (dots[base + j] - max_d), -20.0f, 0.0f));
                            ex[j] = e;
                            sum_e += e;
                        }
                        for (uint32_t j = 0; j < cfg.col_sz; ++j) {
                            float p = static_cast<float>(ex[j] / sum_e);
                            if (p < 0.01f) continue;
                            uint32_t u = base + j;
                            float lr = eta * p;
                            float* w = &W_sens[static_cast<size_t>(u) * feat_dim];
                            double n2 = 0.0;
                            for (int32_t k = 0; k < feat_dim; ++k) {
                                w[k] += lr * x[k];
                                n2 += static_cast<double>(w[k]) * w[k];
                            }
                            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                            for (int32_t k = 0; k < feat_dim; ++k) w[k] *= inv;
                        }
                    }
                });
            }
        }
    }

    // Soft local micro-column sensory encoding (ZERO global hard k-WTA!)
    std::vector<float> encode_sensory_soft(const float* x, float* out_match = nullptr) const {
        std::vector<float> dots(cfg.n_pa, 0.0f);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            const float* w = &W_sens[static_cast<size_t>(i) * feat_dim];
            float d = 0.0f;
            for (int32_t k = 0; k < feat_dim; ++k) d += w[k] * x[k];
            dots[i] = std::max(0.0f, d);
        }
        std::vector<float> pat(cfg.n_pa, 0.0f);
        double match_sum = 0.0;
        for (uint32_t c = 0; c < cfg.n_cols; ++c) {
            uint32_t base = c * cfg.col_sz;
            float col_max = 0.0f;
            double col_sum = 0.0;
            for (uint32_t j = 0; j < cfg.col_sz; ++j) {
                col_max = std::max(col_max, dots[base + j]);
                col_sum += dots[base + j];
            }
            float col_mean = static_cast<float>(col_sum / cfg.col_sz);
            match_sum += col_max;
            float gate_c = std::clamp((col_max - 0.06f) / 0.12f, 0.0f, 1.0f);
            float span = std::max(1e-4f, col_max - col_mean);
            if (gate_c <= 0.0f) continue;
            for (uint32_t j = 0; j < cfg.col_sz; ++j) {
                float u = std::max(0.0f, dots[base + j] - 1.25f * col_mean);
                if (u <= 0.0f) continue;
                float r = std::min(1.0f, 1.35f * (u / span));
                pat[base + j] = gate_c * r * r;
            }
        }
        if (out_match) *out_match = static_cast<float>(match_sum / cfg.n_cols);
        return pat;
    }

    void build_role_protos(const ClipModalDataset& ds) {
        std::array<int, 9> counts{};
        for (int r = 0; r < 9; ++r) {
            img_protos[r].assign(cfg.n_pa, 0.0f);
            txt_protos[r].assign(cfg.n_pa, 0.0f);
        }
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] != 1) continue;
            int r = ds.role_ids[i];
            if (r < 0 || r >= 9) continue;
            auto pi = encode_sensory_soft(&ds.img_embs[static_cast<size_t>(i) * feat_dim]);
            auto pt = encode_sensory_soft(&ds.txt_embs[static_cast<size_t>(i) * feat_dim]);
            for (uint32_t u = 0; u < cfg.n_pa; ++u) {
                img_protos[r][u] += pi[u];
                txt_protos[r][u] += pt[u];
            }
            counts[r]++;
        }
        for (int r = 0; r < 9; ++r) {
            if (counts[r] > 0) {
                float inv = 1.0f / static_cast<float>(counts[r]);
                for (uint32_t u = 0; u < cfg.n_pa; ++u) {
                    img_protos[r][u] *= inv;
                    txt_protos[r][u] *= inv;
                }
            }
        }
        auto cos_p = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double d = 0, na = 0, nb = 0;
            for (uint32_t i = 0; i < cfg.n_pa; ++i) { d += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
            return (na > 1e-12 && nb > 1e-12) ? d / std::sqrt(na * nb) : 0.0;
        };
        static bool printed_proto_cos = false;
        if (!printed_proto_cos) {
            printed_proto_cos = true;
            std::printf("    [proto_cos] B1vB2=%.3f C1vC2_img=%.3f C1vC2_txt=%.3f A1vA2=%.3f\n",
                        cos_p(img_protos[1], img_protos[4]), cos_p(img_protos[2], img_protos[5]),
                        cos_p(txt_protos[2], txt_protos[5]), cos_p(img_protos[0], img_protos[3]));
        }
    }

    void zero_fast_state_only() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f);
        std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
        std::fill(pa_a_fast.begin(), pa_a_fast.end(), 0.0f);
        std::fill(pa_pred.begin(), pa_pred.end(), 0.0f);
        sa_a_n = sa_a; pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_a_fast_n = pa_a_fast; pa_pred_n = pa_pred;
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
              bool use_mod, bool learn_receptors, bool enable_express = true,
              bool is_silent_window = false) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) sensory_writes++;
        if (is_silent_window && !freeze_plast_control) silent_plast_ticks++;

        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float drive = has_sens ? (*sens_pat)[i] : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
        }
        const float global_sens = static_cast<float>(sa_sum_all / c.n_pa);
        last_sens_active = (global_sens > 0.0015f);

        double mean_a_sum = 0.0;
        std::array<float, N_COLS> col_sum{};
        for (uint32_t col = 0; col < c.n_cols; ++col) {
            uint32_t base = col * c.col_sz;
            double cs = 0.0;
            for (uint32_t j = 0; j < c.col_sz; ++j) cs += pa_a[base + j];
            col_sum[col] = static_cast<float>(cs);
            mean_a_sum += cs;
        }
        const float mean_pa = static_cast<float>(mean_a_sum / c.n_pa);
        const float global_inh = c.g_inh * mean_pa;

        // Self-gated endogenous rebound
        const float sens_supp = std::exp(-28.0f * global_sens);
        const float calm_gate = std::clamp(1.0f - (mean_pa - 0.045f) / 0.030f, 0.0f, 1.0f) * sens_supp;
        const float cur_coh = coh_gate;

        // Compute multidimensional modulation dot products & normalized selective gain
        std::vector<float> dot_g(c.n_pa, 0.0f);
        std::vector<float> dot_p(c.n_pa, 0.0f);
        std::vector<float> g_vec(c.n_pa, 1.0f);
        if (use_mod) {
            double mean_dg = 0.0;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float dg = 0.0f, dp = 0.0f;
                const size_t base = static_cast<size_t>(i) * D_MOD;
                for (int d = 0; d < D_MOD; ++d) {
                    dg += r_gain[base + d] * m[d];
                    dp += r_plast[base + d] * m[d];
                }
                dot_g[i] = dg;
                dot_p[i] = dp;
                mean_dg += dg;
            }
            mean_dg /= c.n_pa;
            double sum_raw = 0.0, sum_scal = 0.0;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float gs = std::clamp(std::exp(0.35f * (pa_h[i] - 0.5f)), 0.65f, 1.60f);
                float gr = std::clamp(std::exp(0.35f * (pa_h[i] - 0.5f) + c.mod_gain_scale * (dot_g[i] - static_cast<float>(mean_dg))), 0.45f, 2.00f);
                g_vec[i] = gr;
                sum_raw += gr;
                sum_scal += gs;
            }
            float ratio = static_cast<float>(sum_scal / std::max(1e-8, sum_raw));
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                g_vec[i] = std::clamp(g_vec[i] * ratio, 0.45f, 2.00f);
            }
        } else {
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                g_vec[i] = std::clamp(std::exp(0.35f * (pa_h[i] - 0.5f)), 0.65f, 1.60f);
            }
        }

        std::atomic<bool> ok{true};
        std::vector<double> err_acc(16, 0.0);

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
                pa_pred_n[i] = std::clamp(pred, 0.0f, 1.0f);
                float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
                local_err += delta_nov;

                // Local micro-column excitation (no 2D grid assumption, purely column-local)
                uint32_t my_col = i / c.col_sz;
                float loc_exc = c.loc_exc_gain * (col_sum[my_col] / static_cast<float>(c.col_sz));

                uint32_t cs = pa_chaos[i];
                cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
                pa_chaos[i] = cs;
                float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;

                float lp_protect = std::clamp(lp_trace[i] * 4.0f, 0.0f, 0.85f);
                float hist_damp = 1.0f / (1.0f + c.hist_ior_gain * occ_fast[i] * (1.0f - lp_protect));

                float endo_in = 0.0f;
                if (!cut_endo_control) {
                    float sc = cut_inter_control ? c.sham_endo_scale : 1.0f;
                    endo_in = calm_gate * sc * hist_damp * std::pow(pa_h[i], 5.5f) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float g_i = g_vec[i];
                float drive = jit * (g_i * (coinc + pred + loc_exc) + endo_in - global_inh - c.fat_gain * fat_q * fat_q);
                float th = c.fire_th * jit;
                // Soft/local micro-column divisive normalization (ZERO global hard k-WTA!)
                float div_denom = 1.0f + c.div_col * col_sum[my_col] + c.div_glob * intra_a;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / div_denom) : 0.0f;

                float un = std::clamp(0.68f * u + 0.32f * fire, 0.0f, 0.85f);
                if (!pa_silence_mask.empty() && pa_silence_mask[i] != 0) un = 0.0f;

                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float hn = std::clamp(pa_h[i] + c.h_recov * jit * (1.0f - pa_h[i]) - c.h_deplete * u * pa_h[i], 0.0f, 1.0f);

                pa_a_bar_n[i] = 0.98f * pa_a_bar[i] + 0.02f * un;
                pa_a_fast_n[i] = 0.70f * pa_a_fast[i] + 0.30f * un;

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
                    float eta_mod = use_mod ? std::clamp(std::exp(c.mod_plast_scale * dot_p[i]), 0.15f, 3.0f) : 1.0f;
                    float post_exc = std::max(0.0f, un - c.post_plast_th) * cur_coh * eta_mod;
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
                                if (ef > 0.07f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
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
                        // Sensory-PE mismatch reconsolidation modulated by eta_mod
                        if (c.eta_pe_reconsol > 0.0f && has_sens && cur_coh > 0.30f && last_mean_err > 0.002 &&
                            un < 0.06f && wc > 0.005f && pa_a[j] < 0.08f && pa_efast[j] > 0.12f) {
                            wc = std::max(0.0f, wc - c.eta_pe_reconsol * eta_mod * (pa_efast[j] - 0.12f) * wc);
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
        pa_a_bar.swap(pa_a_bar_n); pa_a_fast.swap(pa_a_fast_n); pa_pred.swap(pa_pred_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        occ_fast.swap(occ_fast_n); occ_slow.swap(occ_slow_n); lp_trace.swap(lp_trace_n);
        for (int k = 0; k < 3; ++k) expr_occ[k] *= c.expr_occ_decay;
        step_count++;

        // Update multidimensional context m(t) via Sanger-Oja P_ctx + internal signals
        if (use_mod && !m_frozen) {
            double nov_sum = 0.0, pe_sum = 0.0, coh_num = 0.0, coh_den = 1e-8;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float ext = has_sens ? (*sens_pat)[i] : 0.0f;
                nov_sum += std::abs(ext - x_ext_ema[i]);
                x_ext_ema[i] = 0.85f * x_ext_ema[i] + 0.15f * ext;
                pe_sum += std::abs(pa_a[i] - pa_pred[i]);
                coh_num += static_cast<double>(pa_a[i]) * pa_a_fast[i];
                coh_den += static_cast<double>(pa_a[i]) * pa_a[i];
            }
            float novelty = static_cast<float>(nov_sum / c.n_pa);
            float pe = static_cast<float>(pe_sum / c.n_pa);
            pe_fast = 0.80f * pe_fast + 0.20f * pe;
            pe_slow = 0.96f * pe_slow + 0.04f * pe;
            float lp = std::clamp((pe_slow - pe_fast) * 10.0f, -1.0f, 1.0f);
            float coherence = std::clamp(static_cast<float>(coh_num / std::sqrt(coh_den)), 0.0f, 1.0f);

            static constexpr float alpha_m[D_MOD] = {0.32f, 0.22f, 0.14f, 0.08f, 0.04f, 0.02f};
            std::array<float, D_MOD> y_proj{};
            for (int d = 0; d < D_MOD; ++d) {
                double proj = 0.0;
                const float* p_row = &p_ctx[static_cast<size_t>(d) * c.n_pa];
                for (uint32_t i = 0; i < c.n_pa; ++i) proj += p_row[i] * (pa_a[i] - pa_a_bar[i]);
                y_proj[d] = static_cast<float>(proj);
                float drive_d = 0.0f;
                if (d == 0) drive_d = 1.6f * y_proj[d] + 0.4f * (novelty * 15.0f - 0.05f);
                else if (d == 1) drive_d = 1.6f * y_proj[d] + 0.3f * (coherence - 0.25f);
                else if (d == 2) drive_d = 1.6f * y_proj[d] + 0.4f * (pe * 15.0f - 0.08f);
                else if (d == 3) drive_d = 1.8f * y_proj[d] + 0.3f * lp;
                else drive_d = 2.0f * y_proj[d];

                m[d] = std::clamp((1.0f - alpha_m[d]) * m[d] + alpha_m[d] * drive_d, -2.0f, 2.0f);
                if (!std::isfinite(m[d])) ok.store(false, std::memory_order_relaxed);
            }

            if (learn_receptors && !freeze_plast_control) {
                for (uint32_t i = 0; i < c.n_pa; ++i) {
                    float xi = pa_a[i] - pa_a_bar[i];
                    if (std::abs(xi) < 0.02f) continue;
                    float recon = 0.0f;
                    for (int d = 0; d < D_MOD; ++d) {
                        recon += y_proj[d] * p_ctx[static_cast<size_t>(d) * c.n_pa + i];
                        float dp = c.eta_p_ctx * y_proj[d] * (xi - recon);
                        p_ctx[static_cast<size_t>(d) * c.n_pa + i] = std::clamp(p_ctx[static_cast<size_t>(d) * c.n_pa + i] + dp, -0.5f, 0.5f);
                    }
                }
                for (int d = 0; d < D_MOD; ++d) {
                    double n2 = 1e-8;
                    for (uint32_t i = 0; i < c.n_pa; ++i) {
                        float v = p_ctx[static_cast<size_t>(d) * c.n_pa + i];
                        n2 += static_cast<double>(v) * v;
                    }
                    if (n2 > 1.2 || n2 < 0.8) {
                        float inv = static_cast<float>(1.0 / std::sqrt(n2));
                        for (uint32_t i = 0; i < c.n_pa; ++i) p_ctx[static_cast<size_t>(d) * c.n_pa + i] *= inv;
                    }
                }

                double m_norm2 = 1e-8;
                for (int d = 0; d < D_MOD; ++d) m_norm2 += static_cast<double>(m[d]) * m[d];
                if (m_norm2 > 0.005) {
                    for (uint32_t i = 0; i < c.n_pa; ++i) {
                        float dev = pa_a[i] - pa_a_bar[i];
                        if (std::abs(dev) < 0.03f) continue;
                        size_t base = static_cast<size_t>(i) * D_MOD;
                        for (int d = 0; d < D_MOD; ++d) {
                            r_gain[base + d] = std::clamp(r_gain[base + d] + c.eta_r_adapt * dev * m[d] - 0.0008f * r_gain[base + d], -1.8f, 1.8f);
                            r_plast[base + d] = std::clamp(r_plast[base + d] + (c.eta_r_adapt * 1.15f) * dev * m[d] - 0.0008f * r_plast[base + d], -2.0f, 2.0f);
                        }
                    }
                }
            }
        }

        if (has_sens || last_sens_active) {
            speak_cooldown = std::max(speak_cooldown, 20);
        }
        // Endogenous Speak/Express readout (zero host allow_speak / is_idle_window / hazard_learned)
        if (enable_express && !has_sens && !last_sens_active && mean_pa < 0.085f && cur_coh > 0.50f) {
            std::array<float, 3> a_cos = {
                cosine_pa(img_protos[0]), // A1
                cosine_pa(img_protos[3]), // A2
                cosine_pa(img_protos[6])  // A3
            };
            for (int k = 0; k < 3; ++k) {
                pre_trace[k] = std::max(c.speak_pre_decay * pre_trace[k], a_cos[k]);
            }
            if (speak_cooldown > 0) {
                speak_cooldown--;
            } else {
                std::array<float, 3> c_raw = {
                    cosine_pa(txt_protos[2]), // C1
                    cosine_pa(txt_protos[5]), // C2
                    cosine_pa(txt_protos[8])  // C3
                };
                std::array<float, 3> c_fam = {
                    familiarity_score(txt_protos[2]),
                    familiarity_score(txt_protos[5]),
                    familiarity_score(txt_protos[8])
                };
                std::array<float, 3> c_sal{};
                for (int k = 0; k < 3; ++k) {
                    float mod = 1.0f / (1.0f + c.fam_supp_gain * std::max(0.0f, c_fam[k] - 0.07f) + c.expr_ior_gain * expr_occ[k]);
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
                    for (int k = 0; k < 3; ++k) {
                        if (pre_trace[k] > best_av) { second_av = best_av; best_av = pre_trace[k]; best_a = k; }
                        else if (pre_trace[k] > second_av) { second_av = pre_trace[k]; }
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
// Continuous Mixed Sensory/Quiet World (BC -> AB ordering & >= 72-step ITI)
// ============================================================================

struct WorldEvent {
    int item_idx = -1;
    int role_id = -1;
    bool is_text = false;
};

struct ContinuousWorld {
    static constexpr uint32_t PERIOD_P1 = 24;
    static constexpr uint32_t PERIOD_P2 = 84; // >= 72-step ITI
    std::array<uint32_t, 3> phase{0, 0, 0};
    int stage = 0;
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
                int r_b = use_c2 ? 4 : 1;
                int r_c = use_c2 ? 5 : 2;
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
// Metrics, Probes & State Dump (74-d: 64 col means + 6 m + 4 scalars)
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
    double root_hit = 0.0;
    double event_recall = 0.0; // min(1.0, good_utters / 4.0)
    double routine_quiet = 0.0;
    double mean_activity = 0.0;
    int silent_utter_cnt = 0;
    int acq_utter_cnt = 0;
    uint64_t idle_sw_sens = 0;
    uint64_t idle_sw_plast = 0;
    bool finite_audit = true;
};

static double eval_probe_margin(const ModContinuumState& base_st, PersistentPool& pool,
                                const std::vector<float>& cue_pat,
                                const std::vector<float>& tgt_proto,
                                const std::vector<float>& foil_proto,
                                int silence_role, bool lesion_ac, bool use_mod, bool* out_finite) {
    ModContinuumState st = base_st;
    st.zero_fast_state_only();
    std::fill(st.pa_silence_mask.begin(), st.pa_silence_mask.end(), uint8_t{0});
    if (silence_role >= 0) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.img_protos[silence_role][i] > 0.04f) st.pa_silence_mask[i] = 1;
        }
    }
    if (lesion_ac) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.txt_protos[2][i] > 0.04f || st.img_protos[2][i] > 0.04f) {
                uint32_t r_base = i * st.cfg.k_rec;
                for (uint32_t k = 0; k < st.cfg.k_rec; ++k) {
                    uint32_t j = st.pa_rec_src[r_base + k];
                    if (st.img_protos[0][j] > 0.04f) st.pa_rec_w[r_base + k] = 0.0f;
                }
            }
        }
    }

    double best_tgt = 0.0, best_foil = 0.0;
    for (int t = 0; t < 32; ++t) {
        const std::vector<float>* pat = (t < 10) ? &cue_pat : nullptr;
        bool ok = st.step(pool, pat, 0.35f, true, false, true, use_mod, false, false, false);
        if (!ok && out_finite) *out_finite = false;
        if (t >= 8) {
            best_tgt = std::max(best_tgt, static_cast<double>(st.cosine_pa(tgt_proto)));
            best_foil = std::max(best_foil, static_cast<double>(st.cosine_pa(foil_proto)));
        }
    }
    return best_tgt - best_foil;
}

static ArmMetrics run_mod_continuum_arm(const ClipModalDataset& ds, PersistentPool& pool,
                                        uint64_t seed, const std::string& arm_name, IdleMode mode,
                                        std::vector<std::pair<std::vector<float>, std::vector<float>>>* out_obs_pairs = nullptr,
                                        const std::string& dump_states_path = "") {
    const int T_P1 = 2100;
    const int T_P2 = 3600;
    const int T_SILENT = (mode == IdleMode::NO_IDLE_LITERAL) ? 0 : 1200;
    const bool use_mod = (mode != IdleMode::SCALAR_ONLY);

    ModContinuumConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 32.0f;
    pg_cfg.I_rest = 0.14f;
    pg_cfg.w_self = 0.55f;
    pg_cfg.w_hab = 0.70f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 2.80f;

    ModContinuumState st;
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
    pool.parallel_for(static_cast<uint32_t>(ds.n_total), [&](uint32_t lo, uint32_t hi, uint32_t) {
        for (uint32_t i = lo; i < hi; ++i) {
            enc_img[i] = st.encode_sensory_soft(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
            enc_txt[i] = st.encode_sensory_soft(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
        }
    });
    for (int k = 0; k < 32; ++k) {
        enc_tv[k] = st.encode_sensory_soft(world.tv_vecs[k].data(), &match_tv[k]);
    }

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
        std::array<float, 74> feat{};
        double mean_pa_d = 0.0, mean_sa_d = 0.0;
        for (uint32_t b = 0; b < 64; ++b) {
            double s = 0.0;
            for (uint32_t k = 0; k < cfg.col_sz; ++k) {
                uint32_t idx = b * cfg.col_sz + k;
                s += st.pa_a[idx];
                mean_sa_d += st.sa_a[idx];
            }
            feat[b] = static_cast<float>(s / cfg.col_sz);
            mean_pa_d += s;
        }
        for (int d = 0; d < D_MOD; ++d) feat[64 + d] = st.m[d];
        feat[70] = st.coh_gate;
        feat[71] = st.nu_ema;
        feat[72] = static_cast<float>(mean_pa_d / cfg.n_pa);
        feat[73] = static_cast<float>(mean_sa_d / cfg.n_pa);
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
        for (int i = 0; i < 74; ++i) {
            state_ofs << std::fixed << std::setprecision(5) << feat[i] << (i + 1 < 74 ? "," : "");
        }
        state_ofs << "]}\n";
    };

    double act_sum = 0.0;
    int act_cnt = 0;
    std::array<int, 4> port_cnts{0, 0, 0, 0};
    double sa_sum_diag = 0.0, err_sum_diag = 0.0;

    // Continuous Mixed Acquisition (includes natural Pool_G Rest & >=72-step ITI quiet gaps!)
    for (int t = 0; t < T_P1 + T_P2; ++t) {
        if (t == T_P1) world.stage = 1;
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);
        port_cnts[chosen]++;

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
        size_t u_before = st.utterances.size();
        bool ok = st.step(pool, pat_ptr, s_match, false, false, false, use_mod, true, true, false);
        if (!ok) all_finite = false;
        double ma = 0.0; for (float v : st.pa_a) ma += v;
        act_sum += ma / cfg.n_pa; act_cnt++;
        double ms = 0.0; for (float v : st.sa_a) ms += v;
        sa_sum_diag += ms / cfg.n_pa;
        err_sum_diag += st.last_mean_err;

        const SilentUtterance* u_new = (st.utterances.size() > u_before) ? &st.utterances.back() : nullptr;
        if (state_ofs && ((t % 20 == 0) || u_new != nullptr)) {
            write_state_jsonl(t, "acq", ev.role_id, ev.is_text, u_new);
        }
    }
    if (seed == 17301 && mode == IdleMode::INTACT) {
        std::printf("    [diag 17301 INTACT] ports=(%d,%d,%d,%d) obs_pairs=%zu mean_sa=%.5f mean_err=%.5f mean_pa_acq=%.5f\n",
                    port_cnts[0], port_cnts[1], port_cnts[2], port_cnts[3],
                    out_obs_pairs ? out_obs_pairs->size() : 0,
                    sa_sum_diag / (T_P1 + T_P2), err_sum_diag / (T_P1 + T_P2), act_sum / std::max(1, act_cnt));
    }

    const int acq_utters = static_cast<int>(st.utterances.size());
    const uint64_t sw_sens_before = st.sensory_writes;

    // Extended Quiet Observation Window (same update law, Pool_G continues ticking)
    float d_max_a[3] = {0,0,0}, d_max_c[3] = {0,0,0};
    for (int t = 0; t < T_SILENT; ++t) {
        st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);
        bool cut_endo = (mode == IdleMode::ELAPSED_PASSIVE);
        bool cut_inter = (mode == IdleMode::SHAM_IDLE);
        bool freeze_p = (mode == IdleMode::ELAPSED_PASSIVE || mode == IdleMode::FREEZE_PLAST_SILENT);
        size_t u_before = st.utterances.size();
        bool ok = st.step(pool, nullptr, 0.0f, cut_endo, cut_inter, freeze_p, use_mod, false, true, true);
        if (!ok) all_finite = false;
        double ma = 0.0; for (float v : st.pa_a) ma += v;
        act_sum += ma / cfg.n_pa; act_cnt++;
        if (seed == 17301 && (mode == IdleMode::INTACT || mode == IdleMode::SCALAR_ONLY)) {
            d_max_a[0] = std::max(d_max_a[0], st.cosine_pa(st.img_protos[0]));
            d_max_a[1] = std::max(d_max_a[1], st.cosine_pa(st.img_protos[3]));
            d_max_a[2] = std::max(d_max_a[2], st.cosine_pa(st.img_protos[6]));
            d_max_c[0] = std::max(d_max_c[0], st.cosine_pa(st.txt_protos[2]));
            d_max_c[1] = std::max(d_max_c[1], st.cosine_pa(st.txt_protos[5]));
            d_max_c[2] = std::max(d_max_c[2], st.cosine_pa(st.txt_protos[8]));
        }

        const SilentUtterance* u_new = (st.utterances.size() > u_before) ? &st.utterances.back() : nullptr;
        if (state_ofs && ((t % 10 == 0) || u_new != nullptr)) {
            write_state_jsonl(T_P1 + T_P2 + t, "sil", -1, false, u_new);
        }
    }
    if (seed == 17301 && (mode == IdleMode::INTACT || mode == IdleMode::SCALAR_ONLY)) {
        std::printf("    [sil_diag %s] max_a=(%.3f,%.3f,%.3f) max_c=(%.3f,%.3f,%.3f)\n",
                    arm_name.c_str(), d_max_a[0], d_max_a[1], d_max_a[2], d_max_c[0], d_max_c[1], d_max_c[2]);
    }

    std::array<std::vector<int>, 9> role_te;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 0) role_te[ds.role_ids[i]].push_back(i);
    }
    auto encode_test_img = [&](int role, int k_idx) {
        int id = role_te[role][k_idx % role_te[role].size()];
        return st.encode_sensory_soft(&ds.img_embs[static_cast<size_t>(id) * (ds.dim * 2)]);
    };

    ArmMetrics res;
    res.arm = arm_name;
    res.seed = seed;
    res.idle_sw_sens = st.sensory_writes - sw_sens_before;
    res.idle_sw_plast = st.silent_plast_ticks;
    res.acq_utter_cnt = acq_utters;
    res.mean_activity = act_sum / std::max(1, act_cnt);

    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_c1 = encode_test_img(2, k);
        auto p_c2 = encode_test_img(5, k);

        res.one_hop += eval_probe_margin(st, pool, p_a1, st.img_protos[1], st.img_protos[4], -1, false, use_mod, &all_finite);
        res.c_to_t  += 0.5 * eval_probe_margin(st, pool, p_c1, st.txt_protos[2], st.txt_protos[5], -1, false, use_mod, &all_finite)
                     + 0.5 * eval_probe_margin(st, pool, p_c2, st.txt_protos[5], st.txt_protos[2], -1, false, use_mod, &all_finite);
        res.two_hop += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], -1, false, use_mod, &all_finite);
        res.cut_b   += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], 1, false, use_mod, &all_finite);
        res.les_ac  += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[5], 1, true, use_mod, &all_finite);
    }
    res.one_hop /= N_EVAL; res.c_to_t /= N_EVAL; res.two_hop /= N_EVAL;
    res.cut_b /= N_EVAL; res.les_ac /= N_EVAL;
    res.finite_audit = all_finite;

    std::vector<SilentUtterance> sil_utters;
    for (const auto& u : st.utterances) {
        if (static_cast<int>(u.tick) > T_P1 + T_P2) sil_utters.push_back(u);
    }
    res.silent_utter_cnt = static_cast<int>(sil_utters.size());
    if (mode == IdleMode::ROUTINE_QUIET) {
        res.routine_quiet = sil_utters.empty() ? 1.0 : 0.0;
    } else {
        int good = 0;
        for (const auto& u : sil_utters) {
            if (u.precursor == 0 && u.consequence == 0) good++;
        }
        res.silent_prec = sil_utters.empty() ? 0.0 : (static_cast<double>(good) / sil_utters.size());
        res.root_hit = (good > 0) ? 1.0 : 0.0;
        res.event_recall = std::min(1.0, static_cast<double>(good) / 4.0);
        res.routine_quiet = 1.0;
    }
    return res;
}

// ============================================================================
// Fair Baselines on EXACT Same Attended Stream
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

    Rng rng(seed ^ 0xCAFEBABE1234ULL);
    std::vector<SilentUtterance> utters;
    int cooldown = 0;
    double max_occ = 1.0;
    for (int n = 0; n < 18; ++n) max_occ = std::max(max_occ, node_occ[n]);
    for (int t = 0; t < 1200; t += 15) {
        if (cooldown > 0) { cooldown -= 15; continue; }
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
        std::array<int, 3> c_nodes = {11, 14, 17};
        int best_c = -1; double bv = -1.0, sv = -1.0;
        for (int k = 0; k < 3; ++k) {
            double v = T_mat[u][c_nodes[k]];
            if (v > bv) { sv = bv; bv = v; best_c = k; }
            else if (v > sv) sv = v;
        }
        if (best_c >= 0 && bv > 0.08 && (bv - sv) > 0.02) {
            utters.push_back({static_cast<uint64_t>(5700 + t), best_a, best_c, static_cast<float>(bv), static_cast<float>(bv - sv), 0.0f});
            cooldown = 45;
        }
    }

    ArmMetrics res;
    res.arm = "Graph-Transition-Agent";
    res.seed = seed;
    res.one_hop = T[0][1] - T[0][4];
    res.c_to_t = 0.5 * (T[2][11] - T[2][14]) + 0.5 * (T[5][14] - T[5][11]);
    double p_c1 = 0.0, p_c2 = 0.0;
    for (int b = 0; b < 18; ++b)
        for (int c = 0; c < 18; ++c) {
            p_c1 += T[0][b] * T[b][c] * T[c][11];
            p_c2 += T[0][b] * T[b][c] * T[c][14];
        }
    res.two_hop = p_c1 - p_c2;
    res.cut_b = T_mat[0][11] - T_mat[0][14];
    int good = 0;
    for (const auto& u : utters) if (u.precursor == 0 && u.consequence == 0) good++;
    res.silent_utter_cnt = static_cast<int>(utters.size());
    res.silent_prec = utters.empty() ? 0.0 : (static_cast<double>(good) / utters.size());
    res.root_hit = (good > 0) ? 1.0 : 0.0;
    res.event_recall = std::min(1.0, static_cast<double>(good) / 4.0);
    res.routine_quiet = 1.0;
    res.finite_audit = true;
    return res;
}

static ArmMetrics run_linear_replay_baseline(
    const ClipModalDataset& ds, uint64_t seed,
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
    if (!obs_pairs.empty()) {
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
    res.arm = "Recurrent-Linear-Replay";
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

    Rng rng(seed ^ 0xBEEF1234ULL);
    std::array<int, 3> a_roles = {0, 3, 6};
    std::vector<SilentUtterance> utters;
    for (int t = 0; t < 1200; t += 45) {
        int m = rng.randint(3);
        auto h = matvec(matvec(matvec(img_p[a_roles[m]])));
        std::array<double, 3> cs = {cos_v(h, txt_p[2]), cos_v(h, txt_p[5]), cos_v(h, txt_p[8])};
        int bc = 0; double bv = -1.0, sv = -1.0;
        for (int k = 0; k < 3; ++k) {
            if (cs[k] > bv) { sv = bv; bv = cs[k]; bc = k; }
            else if (cs[k] > sv) sv = cs[k];
        }
        if (bv > 0.15 && (bv - sv) > 0.03) {
            utters.push_back({static_cast<uint64_t>(5700 + t), m, bc, static_cast<float>(bv), static_cast<float>(bv - sv), 0.0f});
        }
    }
    int good = 0;
    for (const auto& u : utters) if (u.precursor == 0 && u.consequence == 0) good++;
    res.silent_utter_cnt = static_cast<int>(utters.size());
    res.silent_prec = utters.empty() ? 0.0 : (static_cast<double>(good) / utters.size());
    res.root_hit = (good > 0) ? 1.0 : 0.0;
    res.event_recall = std::min(1.0, static_cast<double>(good) / 4.0);
    res.routine_quiet = 1.0;
    res.finite_audit = true;
    return res;
}

// ============================================================================
// Suite B: Regime-Shift Revision (B1 -> C1_new) & Untouched A2 -> C2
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

static RegimeMetrics run_regime_shift_arm(const ClipModalDataset& ds, PersistentPool& pool,
                                          uint64_t seed, const std::string& arm_name, bool use_mod) {
    const int T_P1A = 2400, T_P1B = 2400, T_SIL = 1200, T_P2 = 3600;
    ModContinuumConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 32.0f; pg_cfg.I_rest = 0.18f; pg_cfg.w_hab = 0.70f;
    pg_cfg.eta_hab = 0.012f; pg_cfg.dishab_gain = 2.80f;

    ModContinuumState st;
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
    pool.parallel_for(static_cast<uint32_t>(ds.n_total), [&](uint32_t lo, uint32_t hi, uint32_t) {
        for (uint32_t i = lo; i < hi; ++i) {
            enc_img[i] = st.encode_sensory_soft(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
            enc_txt[i] = st.encode_sensory_soft(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
        }
    });
    for (int k = 0; k < 32; ++k) enc_tv[k] = st.encode_sensory_soft(world.tv_vecs[k].data(), &match_tv[k]);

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
            if (!st.step(pool, pat_ptr, s_match, false, false, false, use_mod, !is_silent, true, is_silent)) {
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
        return st.encode_sensory_soft(&ds.img_embs[static_cast<size_t>(id) * (ds.dim * 2)]);
    };

    RegimeMetrics res;
    res.arm = arm_name; res.seed = seed;
    for (int k = 0; k < 4; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_a2 = encode_test_img(3, k);
        res.s1_cutb_old += eval_probe_margin(st, pool, p_a1, st.txt_protos[2], st.txt_protos[8], 1, false, use_mod, &all_finite);
        res.s1_a2c2     += eval_probe_margin(st, pool, p_a2, st.txt_protos[5], st.txt_protos[2], 4, false, use_mod, &all_finite);
    }
    res.s1_cutb_old /= 4.0; res.s1_a2c2 /= 4.0;

    world.stage = 2; run_ticks(T_P2, false);
    size_t u_before_s2 = st.utterances.size();
    run_ticks(T_SIL, true);

    for (int k = 0; k < 4; ++k) {
        auto p_a1 = encode_test_img(0, k);
        auto p_a2 = encode_test_img(3, k);
        res.s2_rev_cutb += eval_probe_margin(st, pool, p_a1, st.txt_protos[8], st.txt_protos[2], 1, false, use_mod, &all_finite);
        res.s2_a2c2     += eval_probe_margin(st, pool, p_a2, st.txt_protos[5], st.txt_protos[2], 4, false, use_mod, &all_finite);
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

// ============================================================================
// Suite C: Competing-Context Disambiguation & CONTEXT_TRANSPLANT
// ============================================================================

struct ContextTransplantMetrics {
    uint64_t seed = 0;
    double ctxA_margin = 0.0;
    double ctxB_margin = 0.0;
    double flip_nat = 0.0;
    double flip_match = 0.0;
    double act_diff_nat = 0.0;
    double act_diff_match = 0.0;
    bool finite_audit = true;
};

static ContextTransplantMetrics run_competing_context_probe(const ClipModalDataset& ds, PersistentPool& pool, uint64_t seed) {
    ModContinuumConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 32.0f; pg_cfg.I_rest = 0.14f; pg_cfg.w_self = 0.55f;
    pg_cfg.w_hab = 0.70f; pg_cfg.eta_hab = 0.012f; pg_cfg.dishab_gain = 2.80f;

    ModContinuumState st;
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

    // Use real CLIP prototypes: Cue_X = role 6 (A3), CtxA_cue = role 0 (A1), CtxB_cue = role 3 (A2)
    // Targets: C1 = txt_protos[2], C2 = txt_protos[5]
    const auto& pat_X = st.img_protos[6];
    const auto& pat_ctxA = st.img_protos[0];
    const auto& pat_ctxB = st.img_protos[3];
    const auto& pat_C1 = st.txt_protos[2];
    const auto& pat_C2 = st.txt_protos[5];

    auto mix_pat = [&](const std::vector<float>& a, const std::vector<float>& b, float wa, float wb) {
        std::vector<float> out(cfg.n_pa, 0.0f);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) out[i] = std::min(1.0f, wa * a[i] + wb * b[i]);
        return out;
    };
    auto p_XA = mix_pat(pat_X, pat_ctxA, 0.85f, 0.85f);
    auto p_C1A = mix_pat(pat_C1, pat_ctxA, 0.90f, 0.55f);
    auto p_XB = mix_pat(pat_X, pat_ctxB, 0.85f, 0.85f);
    auto p_C2B = mix_pat(pat_C2, pat_ctxB, 0.90f, 0.55f);

    bool all_finite = true;
    std::array<float, D_MOD> m_ctxA{}, m_ctxB{};
    for (int blk = 0; blk < 36; ++blk) {
        auto run_A = [&]() {
            for (int t = 0; t < 3; ++t) all_finite &= st.step(pool, &p_XA, 0.45f, false, false, false, true, true, false, false);
            for (int t = 0; t < 3; ++t) all_finite &= st.step(pool, &p_C1A, 0.45f, false, false, false, true, true, false, false);
            for (int t = 0; t < 3; ++t) all_finite &= st.step(pool, nullptr, 0.0f, false, false, true, true, false, false, false);
        };
        auto run_B = [&]() {
            for (int t = 0; t < 3; ++t) all_finite &= st.step(pool, &p_XB, 0.45f, false, false, false, true, true, false, false);
            for (int t = 0; t < 3; ++t) all_finite &= st.step(pool, &p_C2B, 0.45f, false, false, false, true, true, false, false);
            for (int t = 0; t < 3; ++t) all_finite &= st.step(pool, nullptr, 0.0f, false, false, true, true, false, false, false);
        };
        if (blk % 2 == 0) {
            run_A(); if (blk == 34) m_ctxA = st.m;
            run_B(); if (blk == 34) m_ctxB = st.m;
        } else {
            run_B(); if (blk == 35) m_ctxB = st.m;
            run_A(); if (blk == 35) m_ctxA = st.m;
        }
    }

    // Settle to neutral rest and run NATURAL & MATCHED CONTEXT_TRANSPLANT
    for (int t = 0; t < 20; ++t) all_finite &= st.step(pool, nullptr, 0.0f, false, false, true, true, false, false, false);
    auto run_transplant = [&](bool match_act, double& out_diff) {
        ModContinuumState sA = st, sB = st;
        double nA = 1e-8, nB = 1e-8;
        for (int d = 0; d < D_MOD; ++d) { nA += m_ctxA[d]*m_ctxA[d]; nB += m_ctxB[d]*m_ctxB[d]; }
        nA = std::sqrt(nA); nB = std::sqrt(nB);
        double tn = 0.5 * (nA + nB);
        for (int d = 0; d < D_MOD; ++d) {
            sA.m[d] = static_cast<float>(m_ctxA[d] * (tn / nA));
            sB.m[d] = static_cast<float>(m_ctxB[d] * (tn / nB));
        }
        sA.m_frozen = true; sB.m_frozen = true;
        double c1A=0, c2A=0, c1B=0, c2B=0, aA=0, aB=0;
        for (int t = 0; t < 6; ++t) {
            const std::vector<float>* p = (t < 2) ? &pat_X : nullptr;
            all_finite &= sA.step(pool, p, 0.45f, true, false, true, true, false, false, false);
            all_finite &= sB.step(pool, p, 0.45f, true, false, true, true, false, false, false);
            double mA = 0, mB = 0;
            for (float v : sA.pa_a) mA += v; mA /= cfg.n_pa;
            for (float v : sB.pa_a) mB += v; mB /= cfg.n_pa;
            if (match_act && mA > 1e-6 && mB > 1e-6) {
                double avg = 0.5 * (mA + mB);
                for (float& v : sA.pa_a) v = std::clamp(static_cast<float>(v * (avg / mA)), 0.0f, 0.85f);
                for (float& v : sB.pa_a) v = std::clamp(static_cast<float>(v * (avg / mB)), 0.0f, 0.85f);
                mA = avg; mB = avg;
            }
            if (t >= 2) {
                c1A += sA.cosine_pa(pat_C1); c2A += sA.cosine_pa(pat_C2);
                c1B += sB.cosine_pa(pat_C1); c2B += sB.cosine_pa(pat_C2);
            }
            aA += mA; aB += mB;
        }
        out_diff = std::abs(aA - aB) / 6.0;
        return ((c1A - c2A) + (c2B - c1B)) / 4.0;
    };

    ContextTransplantMetrics res;
    res.seed = seed;
    res.flip_nat = run_transplant(false, res.act_diff_nat);
    res.flip_match = run_transplant(true, res.act_diff_match);

    // Endogenous cued retrieval: CtxA -> gap -> X, then CtxB -> gap -> X
    auto eval_cued = [&](const std::vector<float>& ctx_p) {
        ModContinuumState sc = st;
        for (int t = 0; t < 12; ++t) all_finite &= sc.step(pool, &ctx_p, 0.45f, true, false, true, true, false, false, false);
        for (int t = 0; t < 4; ++t)  all_finite &= sc.step(pool, nullptr, 0.0f, true, false, true, true, false, false, false);
        for (int t = 0; t < 2; ++t)  all_finite &= sc.step(pool, &pat_X, 0.45f, true, false, true, true, false, false, false);
        double c1 = 0, c2 = 0;
        for (int t = 0; t < 4; ++t) {
            all_finite &= sc.step(pool, nullptr, 0.0f, true, false, true, true, false, false, false);
            c1 += sc.cosine_pa(pat_C1); c2 += sc.cosine_pa(pat_C2);
        }
        return (c1 - c2) / 4.0;
    };
    res.ctxA_margin = eval_cued(pat_ctxA);
    res.ctxB_margin = -eval_cued(pat_ctxB);
    res.finite_audit = all_finite;
    return res;
}

static bool run_checked_checkpoint_test(const ClipModalDataset& ds, PersistentPool& pool, uint64_t seed) {
    ModContinuumConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 32.0f; pg_cfg.I_rest = 0.14f; pg_cfg.w_self = 0.55f;
    ModContinuumState s1, s2;
    s1.init(cfg, pg_cfg, ds.dim * 2, seed);
    s2.init(cfg, pg_cfg, ds.dim * 2, seed);
    for (int t = 0; t < 50; ++t) {
        s1.step(pool, nullptr, 0.0f, false, false, false, true, true, false, true);
    }
    s2 = s1;
    for (int t = 0; t < 50; ++t) {
        s1.step(pool, nullptr, 0.0f, false, false, false, true, true, false, true);
        s2.step(pool, nullptr, 0.0f, false, false, false, true, true, false, true);
    }
    if (s1.step_count != s2.step_count || s1.m != s2.m) return false;
    for (uint32_t i = 0; i < cfg.n_pa; ++i) {
        if (std::abs(s1.pa_a[i] - s2.pa_a[i]) > 1e-6f) return false;
    }
    return true;
}

} // namespace so07_e3_mod_continuum

int main(int argc, char** argv) {
    using namespace so07_e3_mod_continuum;
    std::vector<uint64_t> roots = {17301, 17302, 17303, 17304};
    std::string cache_dir = std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
    std::string out_json = "runs/so07_e3_mod_continuum_disc.json";
    std::string dump_states_path = "";
    std::string commit_sha = "unknown";
    int threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) {
            roots.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) roots.push_back(std::stoull(tok));
        } else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--dump-states" && i + 1 < argc) dump_states_path = argv[++i];
        else if (a == "--commit-sha" && i + 1 < argc) commit_sha = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }

    if (!dump_states_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(dump_states_path).parent_path());
        std::ofstream trunc_ofs(dump_states_path, std::ios::trunc);
    }

    ClipModalDataset ds;
    if (!ds.load(cache_dir)) {
        std::cerr << "Failed to load CLIP dataset from " << cache_dir << "\n";
        return 1;
    }
    PersistentPool pool(static_cast<uint32_t>(threads));
    auto t0 = std::chrono::steady_clock::now();

    struct ArmDef { std::string name; IdleMode mode; };
    std::vector<ArmDef> arms = {
        {"INTACT",              IdleMode::INTACT},
        {"SCALAR_ONLY",         IdleMode::SCALAR_ONLY},
        {"NO_IDLE_LITERAL",     IdleMode::NO_IDLE_LITERAL},
        {"ELAPSED_PASSIVE",     IdleMode::ELAPSED_PASSIVE},
        {"SHAM_IDLE",           IdleMode::SHAM_IDLE},
        {"FREEZE_PLAST_SILENT", IdleMode::FREEZE_PLAST_SILENT},
        {"ROUTINE_QUIET",       IdleMode::ROUTINE_QUIET}
    };

    std::vector<std::vector<ArmMetrics>> all_arms(arms.size());
    std::vector<ArmMetrics> graph_res, lin_res;

    std::printf("EXP-0012 SO-07 Epoch 3 (ModContinuum, N=%u, k_rec=%u, seeds=%zu, sha=%s)\n",
                N_NODES, 128u, roots.size(), commit_sha.c_str());

    for (uint64_t r : roots) {
        std::vector<std::pair<std::vector<float>, std::vector<float>>> obs_pairs;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            auto m = run_mod_continuum_arm(ds, pool, r, arms[ai].name, arms[ai].mode,
                                           (ai == 0) ? &obs_pairs : nullptr,
                                           (ai == 0) ? dump_states_path : "");
            all_arms[ai].push_back(m);
            std::printf("  seed=%llu %-20s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | prec=%.2f hit=%.2f evrec=%.2f quiet=%.2f | act=%.4f sw_s=%llu sw_p=%llu fin=%d\n",
                        static_cast<unsigned long long>(r), m.arm.c_str(),
                        m.one_hop, m.c_to_t, m.two_hop, m.cut_b, m.les_ac,
                        m.silent_prec, m.root_hit, m.event_recall, m.routine_quiet,
                        m.mean_activity,
                        static_cast<unsigned long long>(m.idle_sw_sens),
                        static_cast<unsigned long long>(m.idle_sw_plast),
                        m.finite_audit ? 1 : 0);
        }
        auto gm = run_graph_transition_baseline(ds, r, obs_pairs);
        auto lm = run_linear_replay_baseline(ds, r, obs_pairs);
        graph_res.push_back(gm);
        lin_res.push_back(lm);
        std::printf("  seed=%llu %-20s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f | prec=%.2f hit=%.2f evrec=%.2f\n",
                    static_cast<unsigned long long>(r), gm.arm.c_str(),
                    gm.one_hop, gm.c_to_t, gm.two_hop, gm.cut_b,
                    gm.silent_prec, gm.root_hit, gm.event_recall);
        std::printf("  seed=%llu %-20s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f | prec=%.2f hit=%.2f evrec=%.2f\n",
                    static_cast<unsigned long long>(r), lm.arm.c_str(),
                    lm.one_hop, lm.c_to_t, lm.two_hop, lm.cut_b,
                    lm.silent_prec, lm.root_hit, lm.event_recall);
    }

    // Suite B: Regime-Shift Revision (INTACT vs SCALAR_ONLY)
    std::vector<RegimeMetrics> reg_intact, reg_scalar;
    for (uint64_t r : roots) {
        auto ri = run_regime_shift_arm(ds, pool, r, "REGIME_MOD_INTACT", true);
        auto rs = run_regime_shift_arm(ds, pool, r, "REGIME_SCALAR_ONLY", false);
        reg_intact.push_back(ri);
        reg_scalar.push_back(rs);
        std::printf("  seed=%llu %-20s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f | new_prec=%.2f new_rec=%.2f fin=%d\n",
                    static_cast<unsigned long long>(r), ri.arm.c_str(),
                    ri.s1_cutb_old, ri.s1_a2c2, ri.s2_rev_cutb, ri.s2_a2c2, ri.s2_new_prec, ri.s2_new_rec, ri.finite_audit ? 1 : 0);
        std::printf("  seed=%llu %-20s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f | new_prec=%.2f new_rec=%.2f fin=%d\n",
                    static_cast<unsigned long long>(r), rs.arm.c_str(),
                    rs.s1_cutb_old, rs.s1_a2c2, rs.s2_rev_cutb, rs.s2_a2c2, rs.s2_new_prec, rs.s2_new_rec, rs.finite_audit ? 1 : 0);
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::filesystem::create_directories(std::filesystem::path(out_json).parent_path());
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"substrate\": \"SO07_E3_MOD_CONTINUUM\",\n"
       << "  \"n_nodes\": " << N_NODES << ",\n"
       << "  \"n_cols\": " << N_COLS << ",\n"
       << "  \"d_mod\": " << D_MOD << ",\n"
       << "  \"commit_sha\": \"" << commit_sha << "\",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"arms\": {\n";

    auto emit_arm_group = [&](const std::vector<ArmMetrics>& vec, bool comma) {
        double m1=0, mct=0, m2=0, mcb=0, mles=0, mpr=0, mhit=0, mevr=0, mrq=0, mact=0;
        uint64_t msw_s=0, msw_p=0;
        bool fin = true;
        for (const auto& x : vec) {
            m1 += x.one_hop; mct += x.c_to_t; m2 += x.two_hop; mcb += x.cut_b; mles += x.les_ac;
            mpr += x.silent_prec; mhit += x.root_hit; mevr += x.event_recall; mrq += x.routine_quiet;
            mact += x.mean_activity; msw_s += x.idle_sw_sens; msw_p += x.idle_sw_plast; fin &= x.finite_audit;
        }
        double n = static_cast<double>(vec.size());
        m1/=n; mct/=n; m2/=n; mcb/=n; mles/=n; mpr/=n; mhit/=n; mevr/=n; mrq/=n; mact/=n;
        std::printf("  MEAN %-20s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | prec=%.2f hit=%.2f evrec=%.2f quiet=%.2f | sw_s=%llu fin=%d\n",
                    vec[0].arm.c_str(), m1, mct, m2, mcb, mles, mpr, mhit, mevr, mrq,
                    static_cast<unsigned long long>(msw_s), fin ? 1 : 0);
        if (comma) js << ",\n";
        js << "    \"" << vec[0].arm << "\": {\"one_hop\":" << m1 << ",\"c_to_t\":" << mct
           << ",\"two_hop\":" << m2 << ",\"cut_b\":" << mcb << ",\"les_ac\":" << mles
           << ",\"silent_prec\":" << mpr << ",\"root_hit\":" << mhit << ",\"event_recall\":" << mevr
           << ",\"routine_quiet\":" << mrq << ",\"mean_activity\":" << mact
           << ",\"idle_sw\":" << msw_s << ",\"idle_sw_plast\":" << msw_p
           << ",\"finite_audit\":" << (fin ? "true" : "false") << ",\"per_seed\":[";
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto& x = vec[i];
            if (i > 0) js << ",";
            js << "{\"seed\":" << x.seed << ",\"one_hop\":" << x.one_hop << ",\"c_to_t\":" << x.c_to_t
               << ",\"two_hop\":" << x.two_hop << ",\"cut_b\":" << x.cut_b << ",\"les_ac\":" << x.les_ac
               << ",\"silent_prec\":" << x.silent_prec << ",\"root_hit\":" << x.root_hit
               << ",\"event_recall\":" << x.event_recall << ",\"routine_quiet\":" << x.routine_quiet
               << ",\"mean_activity\":" << x.mean_activity << ",\"idle_sw\":" << x.idle_sw_sens
               << ",\"idle_sw_plast\":" << x.idle_sw_plast << ",\"finite_audit\":" << (x.finite_audit ? "true" : "false") << "}";
        }
        js << "]}";
    };

    for (size_t ai = 0; ai < all_arms.size(); ++ai) emit_arm_group(all_arms[ai], ai > 0);
    emit_arm_group(graph_res, true);
    emit_arm_group(lin_res, true);

    auto emit_reg_group = [&](const std::vector<RegimeMetrics>& vec) {
        double ms1o=0, ms1a=0, ms2r=0, ms2a=0, mnp=0, mnr=0;
        bool fin = true;
        for (const auto& x : vec) {
            ms1o += x.s1_cutb_old; ms1a += x.s1_a2c2; ms2r += x.s2_rev_cutb; ms2a += x.s2_a2c2;
            mnp += x.s2_new_prec; mnr += x.s2_new_rec; fin &= x.finite_audit;
        }
        double n = static_cast<double>(vec.size());
        ms1o/=n; ms1a/=n; ms2r/=n; ms2a/=n; mnp/=n; mnr/=n;
        std::printf("  MEAN %-20s | s1_old=%+.4f s1_a2c2=%+.4f | s2_rev=%+.4f s2_a2c2=%+.4f | new_prec=%.2f new_rec=%.2f fin=%d\n",
                    vec[0].arm.c_str(), ms1o, ms1a, ms2r, ms2a, mnp, mnr, fin ? 1 : 0);
        js << ",\n    \"" << vec[0].arm << "\": {\"s1_cutb_old\":" << ms1o << ",\"s1_a2c2\":" << ms1a
           << ",\"s2_rev_cutb\":" << ms2r << ",\"s2_a2c2\":" << ms2a
           << ",\"s2_new_prec\":" << mnp << ",\"s2_new_rec\":" << mnr
           << ",\"finite_audit\":" << (fin ? "true" : "false") << ",\"per_seed\":[";
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto& x = vec[i];
            if (i > 0) js << ",";
            js << "{\"seed\":" << x.seed << ",\"s1_cutb_old\":" << x.s1_cutb_old << ",\"s1_a2c2\":" << x.s1_a2c2
               << ",\"s2_rev_cutb\":" << x.s2_rev_cutb << ",\"s2_a2c2\":" << x.s2_a2c2
               << ",\"s2_new_prec\":" << x.s2_new_prec << ",\"s2_new_rec\":" << x.s2_new_rec
               << ",\"finite_audit\":" << (x.finite_audit ? "true" : "false") << "}";
        }
        js << "]}";
    };
    emit_reg_group(reg_intact);
    emit_reg_group(reg_scalar);

    // Suite C: Competing-Context Disambiguation & CONTEXT_TRANSPLANT
    std::vector<ContextTransplantMetrics> ctx_res;
    double mcA=0, mcB=0, mfn=0, mfm=0, madn=0, madm=0;
    bool cfin = true;
    for (uint64_t r : roots) {
        auto cm = run_competing_context_probe(ds, pool, r);
        ctx_res.push_back(cm);
        mcA += cm.ctxA_margin; mcB += cm.ctxB_margin;
        mfn += cm.flip_nat; mfm += cm.flip_match;
        madn += cm.act_diff_nat; madm += cm.act_diff_match;
        cfin &= cm.finite_audit;
        std::printf("  seed=%llu %-20s | ctxA=%+.4f ctxB=%+.4f | flip_nat=%+.4f flip_match=%+.4f fin=%d\n",
                    static_cast<unsigned long long>(r), "COMP_CTX_TRANSPLANT",
                    cm.ctxA_margin, cm.ctxB_margin, cm.flip_nat, cm.flip_match, cm.finite_audit ? 1 : 0);
    }
    double cn = static_cast<double>(ctx_res.size());
    mcA/=cn; mcB/=cn; mfn/=cn; mfm/=cn; madn/=cn; madm/=cn;
    bool ckpt_ok = run_checked_checkpoint_test(ds, pool, roots[0]);
    std::printf("  MEAN %-20s | ctxA=%+.4f ctxB=%+.4f | flip_nat=%+.4f flip_match=%+.4f | ckpt=%d fin=%d\n",
                "COMP_CTX_TRANSPLANT", mcA, mcB, mfn, mfm, ckpt_ok ? 1 : 0, cfin ? 1 : 0);
    js << ",\n    \"COMP_CTX_TRANSPLANT\": {\"ctxA_margin\":" << mcA << ",\"ctxB_margin\":" << mcB
       << ",\"flip_nat\":" << mfn << ",\"flip_match\":" << mfm
       << ",\"act_diff_nat\":" << madn << ",\"act_diff_match\":" << madm
       << ",\"ckpt_verified\":" << (ckpt_ok ? "true" : "false")
       << ",\"finite_audit\":" << (cfin ? "true" : "false") << ",\"per_seed\":[";
    for (size_t i = 0; i < ctx_res.size(); ++i) {
        const auto& c = ctx_res[i];
        if (i > 0) js << ",";
        js << "{\"seed\":" << c.seed << ",\"ctxA_margin\":" << c.ctxA_margin << ",\"ctxB_margin\":" << c.ctxB_margin
           << ",\"flip_nat\":" << c.flip_nat << ",\"flip_match\":" << c.flip_match
           << ",\"finite_audit\":" << (c.finite_audit ? "true" : "false") << "}";
    }
    js << "]}";

    js << "\n  }\n}\n";
    std::ofstream ofs(out_json);
    ofs << js.str();
    std::printf("Wrote %s (wall=%.2fs)\n", out_json.c_str(), wall_s);
    return 0;
}
