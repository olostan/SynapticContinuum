#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace so07_multimodal {

using exp0012::PersistentPool;
using exp0012::Rng;

// ============================================================================
// SO-07 Phase 1: Asynchronous Multimodal Sensory Integration (CONTINUUM-1)
// Separate modality-specific sensory ports (NO shared embedding space):
//   - Vision port: CLIP-ViT-B/32 image ZCA (512-d) -> L_assoc
//   - Audio port:  Synthesized log-mel temporal frames (16 x 64-d) -> L_assoc
//   - Text port:   Unaligned bge-small ZCA (384-d) [or CLIP-text 512-d baseline] -> L_assoc
// One continuous L_assoc medium (N=8192, 128x64 torus) with two-compartment
// plasticity, endogenous idle consolidation, and zero host phase flags.
// ============================================================================

struct MultimodalDataset {
    int32_t n_total = 0;
    int32_t vis_dim = 0;      // 512
    int32_t txt_bge_dim = 0;  // 384
    int32_t txt_clip_dim = 0; // 512
    int32_t aud_frames = 0;   // 16
    int32_t aud_dim = 0;      // 64

    std::vector<float> vis_embs;      // n_total * 512
    std::vector<float> txt_bge_embs;  // n_total * 384
    std::vector<float> txt_clip_embs; // n_total * 512
    std::vector<float> aud_frame_embs;// n_total * 16 * 64
    std::vector<float> aud_mean_embs; // n_total * 64
    std::vector<int32_t> role_ids;    // n_total (0..8)
    std::vector<uint8_t> is_train;    // n_total (1=train, 0=held-out test)

    std::array<std::vector<int>, 9> train_idx;
    std::array<std::vector<int>, 9> test_idx;

    bool load(const std::string& dir) {
        auto read_2d = [&](const std::string& path, std::vector<float>& vec, int32_t& n_out, int32_t& d_out,
                           std::vector<int32_t>& lbl, std::vector<uint8_t>& tr) -> bool {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            ifs.read(reinterpret_cast<char*>(&n_out), sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(&d_out), sizeof(int32_t));
            if (!ifs || n_out <= 0 || d_out <= 0) return false;
            vec.resize(static_cast<size_t>(n_out) * d_out);
            lbl.resize(n_out);
            tr.resize(n_out);
            ifs.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(float));
            ifs.read(reinterpret_cast<char*>(lbl.data()), lbl.size() * sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(uint8_t));
            return static_cast<bool>(ifs);
        };
        auto read_3d = [&](const std::string& path, std::vector<float>& vec, int32_t& n_out, int32_t& t_out, int32_t& d_out,
                           std::vector<int32_t>& lbl, std::vector<uint8_t>& tr) -> bool {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            ifs.read(reinterpret_cast<char*>(&n_out), sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(&t_out), sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(&d_out), sizeof(int32_t));
            if (!ifs || n_out <= 0 || t_out <= 0 || d_out <= 0) return false;
            vec.resize(static_cast<size_t>(n_out) * t_out * d_out);
            lbl.resize(n_out);
            tr.resize(n_out);
            ifs.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(float));
            ifs.read(reinterpret_cast<char*>(lbl.data()), lbl.size() * sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(uint8_t));
            return static_cast<bool>(ifs);
        };

        int32_t n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, d_am = 0;
        std::vector<int32_t> l2, l3, l4, l5;
        std::vector<uint8_t> t2, t3, t4, t5;
        if (!read_2d(dir + "/vision_clip_zca.bin", vis_embs, n1, vis_dim, role_ids, is_train)) return false;
        if (!read_2d(dir + "/text_bge_zca.bin", txt_bge_embs, n2, txt_bge_dim, l2, t2)) return false;
        if (!read_2d(dir + "/text_clip_zca.bin", txt_clip_embs, n3, txt_clip_dim, l3, t3)) return false;
        if (!read_3d(dir + "/audio_frames_zca.bin", aud_frame_embs, n4, aud_frames, aud_dim, l4, t4)) return false;
        if (!read_2d(dir + "/audio_mean_zca.bin", aud_mean_embs, n5, d_am, l5, t5)) return false;

        if (n1 != n2 || n1 != n3 || n1 != n4 || n1 != n5) return false;
        n_total = n1;
        for (int r = 0; r < 9; ++r) {
            train_idx[r].clear();
            test_idx[r].clear();
        }
        for (int i = 0; i < n_total; ++i) {
            int r = role_ids[i];
            if (r < 0 || r >= 9) return false;
            if (is_train[i]) train_idx[r].push_back(i);
            else test_idx[r].push_back(i);
        }
        return true;
    }

    const float* vis(int idx) const { return &vis_embs[static_cast<size_t>(idx) * vis_dim]; }
    const float* txt_bge(int idx) const { return &txt_bge_embs[static_cast<size_t>(idx) * txt_bge_dim]; }
    const float* txt_clip(int idx) const { return &txt_clip_embs[static_cast<size_t>(idx) * txt_clip_dim]; }
    const float* aud_frame(int idx, int frame) const {
        return &aud_frame_embs[(static_cast<size_t>(idx) * aud_frames + frame) * aud_dim];
    }
    const float* aud_mean(int idx) const { return &aud_mean_embs[static_cast<size_t>(idx) * aud_dim]; }
};

struct Config {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 640;

    float sens_gain_vis = 1.95f;
    float sens_gain_aud = 1.85f;
    float sens_gain_txt = 1.95f;

    // Two-compartment non-destructive plasticity
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.035f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 2.40f;
    float tag_th = 0.026f;
    float k_cons = 0.035f;
    float w_budget_fast = 1.15f;
    float w_decay = 0.00005f;

    // Multi-timescale eligibility traces (bridges asynchronous offsets)
    float e_act_th = 0.13f;
    float e_fast_decay = 0.925f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.15f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.21f;
    float pre_quiet_th = 0.13f;
    float eta_hebb = 0.20f;
    float eta_fast = 8.20f;
    float eta_slow = 3.40f;
    float ltd_rate = 0.015f;

    // L_assoc continuous dynamics
    float fire_th = 0.16f;
    float intra_gain = 0.60f;
    float loc_exc_gain = 0.95f;
    float rec_drive_gain = 2.40f;
    float g_inh = 8.60f;
    float div_norm = 0.65f;
    float fat_gain = 0.40f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    // Endogenous rebound during idle
    float endo_rebound_gain = 0.42f;
    float endo_noise_gain = 0.26f;
    float h_recov = 0.010f;
    float h_deplete = 0.15f;
    float sham_endo_scale = 3.50f;
};

enum class Arm {
    INTACT = 0,
    ALIGNED_CLIP_TEXT_BASELINE,
    NO_IDLE_MATCHED,
    SHAM_IDLE,
    FREEZE_PLAST_SILENT,
    NUM_ARMS
};

static const char* arm_name(Arm a) {
    switch (a) {
        case Arm::INTACT: return "INTACT";
        case Arm::ALIGNED_CLIP_TEXT_BASELINE: return "ALIGNED_CLIP_TEXT_BASELINE";
        case Arm::NO_IDLE_MATCHED: return "NO_IDLE_MATCHED";
        case Arm::SHAM_IDLE: return "SHAM_IDLE";
        case Arm::FREEZE_PLAST_SILENT: return "FREEZE_PLAST_SILENT";
        default: return "UNKNOWN";
    }
}

struct SensoryPort {
    int32_t dim = 0;
    uint32_t n_pa = 8192;
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t kwta_k = 640;
    std::vector<float> W; // n_pa * dim

    void init(int32_t d, uint32_t n, uint32_t w, uint32_t h, uint32_t k, uint64_t seed) {
        dim = d; n_pa = n; w_pa = w; h_pa = h; kwta_k = k;
        Rng rng(seed);
        W.resize(static_cast<size_t>(n_pa) * dim);
        for (uint32_t i = 0; i < n_pa; ++i) {
            float* row = &W[static_cast<size_t>(i) * dim];
            double n2 = 0.0;
            for (int32_t j = 0; j < dim; ++j) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                row[j] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int32_t j = 0; j < dim; ++j) row[j] *= inv;
        }
    }

    void adapt_unsupervised(const std::vector<const float*>& train_vecs, PersistentPool& pool, uint64_t seed, int epochs = 5, bool topographic = true) {
        Rng rng(seed);
        std::vector<int> order(train_vecs.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> dots(n_pa);
        std::vector<uint32_t> idx(n_pa);

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                size_t j = rng.next_u32() % (i + 1);
                std::swap(order[i], order[j]);
            }
            float eta = 0.12f * (1.0f - 0.6f * static_cast<float>(ep) / epochs);
            for (int s_idx : order) {
                const float* x = train_vecs[s_idx];
                pool.parallel_for(n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                    for (uint32_t i = lo; i < hi; ++i) {
                        const float* w = &W[static_cast<size_t>(i) * dim];
                        float d = 0.0f;
                        for (int32_t k = 0; k < dim; ++k) d += w[k] * x[k];
                        dots[i] = d;
                    }
                });
                std::iota(idx.begin(), idx.end(), 0u);
                std::nth_element(idx.begin(), idx.begin() + kwta_k, idx.end(),
                                 [&](uint32_t a, uint32_t b) { return dots[a] > dots[b]; });
                for (uint32_t r = 0; r < kwta_k; ++r) {
                    uint32_t i = idx[r];
                    auto upd = [&](uint32_t u, float lr) {
                        float* w = &W[static_cast<size_t>(u) * dim];
                        double n2 = 0.0;
                        for (int32_t k = 0; k < dim; ++k) {
                            w[k] += lr * x[k];
                            n2 += static_cast<double>(w[k]) * w[k];
                        }
                        float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                        for (int32_t k = 0; k < dim; ++k) w[k] *= inv;
                    };
                    upd(i, eta);
                    if (topographic) {
                        uint32_t x0 = i % w_pa, y0 = i / w_pa;
                        uint32_t nb[4] = {
                            y0 * w_pa + ((x0 + 1) % w_pa),
                            y0 * w_pa + ((x0 + w_pa - 1) % w_pa),
                            ((y0 + 1) % h_pa) * w_pa + x0,
                            ((y0 + h_pa - 1) % h_pa) * w_pa + x0
                        };
                        for (uint32_t u : nb) upd(u, 0.25f * eta);
                    }
                }
            }
        }
    }

    void project(const float* x, float gain, std::vector<float>& out, PersistentPool& pool) const {
        std::vector<float> dots(n_pa);
        pool.parallel_for(n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                const float* w = &W[static_cast<size_t>(i) * dim];
                float d = 0.0f;
                for (int32_t k = 0; k < dim; ++k) d += w[k] * x[k];
                dots[i] = d;
            }
        });
        std::vector<uint32_t> idx(n_pa);
        std::iota(idx.begin(), idx.end(), 0u);
        std::nth_element(idx.begin(), idx.begin() + kwta_k, idx.end(),
                         [&](uint32_t a, uint32_t b) { return dots[a] > dots[b]; });
        float kth = dots[idx[kwta_k - 1]];
        out.assign(n_pa, 0.0f);
        for (uint32_t r = 0; r < kwta_k; ++r) {
            uint32_t i = idx[r];
            float v = std::max(0.0f, dots[i] - 0.5f * kth);
            out[i] = gain * v;
        }
    }
};

struct MediumState {
    Config cfg;
    Arm arm = Arm::INTACT;
    bool use_clip_text = false;
    uint64_t step_count = 0;
    uint64_t idle_sw = 0;
    bool finite_ok = true;

    SensoryPort port_vis;
    SensoryPort port_aud;
    SensoryPort port_txt;

    std::vector<float> drive_vis, drive_aud, drive_txt;

    // L_assoc
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;

    // Role prototypes in L_assoc (measured from single-modality train projections)
    std::array<std::vector<float>, 9> txt_protos;
    std::array<std::vector<float>, 9> vis_protos;
    std::array<std::vector<float>, 9> aud_protos;
    bool topographic = true;

    void init(const Config& c, Arm a, const MultimodalDataset& ds, PersistentPool& pool, uint64_t seed, bool topo = true) {
        cfg = c;
        arm = a;
        topographic = topo;
        if (!topographic) cfg.loc_exc_gain = 0.0f;
        use_clip_text = (a == Arm::ALIGNED_CLIP_TEXT_BASELINE);
        step_count = 0;
        idle_sw = 0;
        finite_ok = true;

        port_vis.init(ds.vis_dim, c.n_pa, c.w_pa, c.h_pa, c.kwta_k, seed + 101);
        port_aud.init(ds.aud_dim, c.n_pa, c.w_pa, c.h_pa, c.kwta_k, seed + 202);
        int32_t tdim = use_clip_text ? ds.txt_clip_dim : ds.txt_bge_dim;
        port_txt.init(tdim, c.n_pa, c.w_pa, c.h_pa, c.kwta_k, seed + 303);

        // Adapt each sensory port strictly unsupervised on TRAIN samples of its own modality
        std::vector<const float*> tr_vis, tr_aud, tr_txt;
        for (int i = 0; i < ds.n_total; ++i) {
            if (!ds.is_train[i]) continue;
            tr_vis.push_back(ds.vis(i));
            tr_txt.push_back(use_clip_text ? ds.txt_clip(i) : ds.txt_bge(i));
            // Sample 4 frames per train audio clip for port adaptation
            for (int f = 0; f < ds.aud_frames; f += 4) {
                tr_aud.push_back(ds.aud_frame(i, f));
            }
        }
        port_vis.adapt_unsupervised(tr_vis, pool, seed + 111, 5, topographic);
        port_aud.adapt_unsupervised(tr_aud, pool, seed + 222, 4, topographic);
        port_txt.adapt_unsupervised(tr_txt, pool, seed + 333, 5, topographic);

        drive_vis.assign(c.n_pa, 0.0f);
        drive_aud.assign(c.n_pa, 0.0f);
        drive_txt.assign(c.n_pa, 0.0f);

        // Compute normalized L_assoc readout prototypes for each role (TRAIN only)
        std::vector<float> tmp(c.n_pa);
        for (int r = 0; r < 9; ++r) {
            txt_protos[r].assign(c.n_pa, 0.0f);
            vis_protos[r].assign(c.n_pa, 0.0f);
            aud_protos[r].assign(c.n_pa, 0.0f);
            for (int idx : ds.train_idx[r]) {
                port_txt.project(use_clip_text ? ds.txt_clip(idx) : ds.txt_bge(idx), 1.0f, tmp, pool);
                for (uint32_t i = 0; i < c.n_pa; ++i) txt_protos[r][i] += tmp[i];
                port_vis.project(ds.vis(idx), 1.0f, tmp, pool);
                for (uint32_t i = 0; i < c.n_pa; ++i) vis_protos[r][i] += tmp[i];
                port_aud.project(ds.aud_mean(idx), 1.0f, tmp, pool);
                for (uint32_t i = 0; i < c.n_pa; ++i) aud_protos[r][i] += tmp[i];
            }
            auto norm_vec = [](std::vector<float>& v) {
                double n2 = 0.0;
                for (float x : v) n2 += static_cast<double>(x) * x;
                float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                for (float& x : v) x *= inv;
            };
            norm_vec(txt_protos[r]);
            norm_vec(vis_protos[r]);
            norm_vec(aud_protos[r]);
        }

        // Recurrent topology
        Rng rng(seed + 404);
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
    }

    void reset_activity_only() {
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f);
        std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
    }

    static inline float xorshift_f(uint32_t& s) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return static_cast<float>(s & 0x00FFFFFFu) / 16777216.0f;
    }

    void step(const float* vis_vec, const float* aud_frame_vec, const float* txt_vec,
              bool allow_plast, bool is_idle_phase, PersistentPool& pool) {
        ++step_count;
        bool has_sens = (vis_vec != nullptr) || (aud_frame_vec != nullptr) || (txt_vec != nullptr);
        if (vis_vec) port_vis.project(vis_vec, cfg.sens_gain_vis, drive_vis, pool);
        else std::fill(drive_vis.begin(), drive_vis.end(), 0.0f);

        if (aud_frame_vec) port_aud.project(aud_frame_vec, cfg.sens_gain_aud, drive_aud, pool);
        else std::fill(drive_aud.begin(), drive_aud.end(), 0.0f);

        if (txt_vec) port_txt.project(txt_vec, cfg.sens_gain_txt, drive_txt, pool);
        else std::fill(drive_txt.begin(), drive_txt.end(), 0.0f);

        double sum_a = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) sum_a += pa_a[i];
        float mean_a = static_cast<float>(sum_a / cfg.n_pa);
        float inh = cfg.g_inh * mean_a;

        float endo_scale = 0.0f;
        if (!has_sens) {
            if (arm == Arm::SHAM_IDLE && is_idle_phase) {
                endo_scale = cfg.sham_endo_scale;
            } else {
                endo_scale = 1.0f;
            }
        }

        bool do_plast = allow_plast;
        if (arm == Arm::FREEZE_PLAST_SILENT && !has_sens) do_plast = false;
        if (is_idle_phase && do_plast) ++idle_sw;

        pool.parallel_for(cfg.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float sens_in = drive_vis[i] + drive_aud[i] + drive_txt[i];

                // Local 2D torus excitation
                uint32_t x = i % cfg.w_pa, y = i / cfg.w_pa;
                float loc = pa_a[y * cfg.w_pa + ((x + 1) % cfg.w_pa)]
                          + pa_a[y * cfg.w_pa + ((x + cfg.w_pa - 1) % cfg.w_pa)]
                          + pa_a[((y + 1) % cfg.h_pa) * cfg.w_pa + x]
                          + pa_a[((y + cfg.h_pa - 1) % cfg.h_pa) * cfg.w_pa + x];
                loc *= 0.25f * cfg.loc_exc_gain;

                // Recurrent drive
                float rec = 0.0f;
                size_t base = static_cast<size_t>(i) * cfg.k_rec;
                for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                    uint32_t j = pa_rec_src[base + k];
                    float aj = pa_a[j];
                    if (aj > 0.0f) {
                        rec += pa_rec_w[base + k] * aj * pa_xstp[j];
                    }
                }
                rec *= cfg.rec_drive_gain;

                // Endogenous rebound + noise during silence
                float endo = 0.0f;
                if (endo_scale > 0.0f) {
                    uint32_t& cs = pa_chaos[i];
                    float n1 = xorshift_f(cs) - 0.5f;
                    float reb = (pa_h[i] > 0.40f) ? cfg.endo_rebound_gain * (pa_h[i] - 0.40f) : 0.0f;
                    endo = endo_scale * (reb + cfg.endo_noise_gain * n1);
                }

                float net = sens_in + cfg.intra_gain * pa_a[i] + loc + rec + endo - inh - cfg.fat_gain * pa_q[i];
                net *= pa_jit[i];
                float a_new = std::max(0.0f, (net - cfg.fire_th) / (1.0f + cfg.div_norm * std::max(0.0f, net)));
                if (a_new > 1.5f) a_new = 1.5f;

                float q_new = pa_q[i] + cfg.fat_rate * std::max(0.0f, a_new - cfg.fat_th) - cfg.fat_recov * pa_q[i];
                q_new = std::clamp(q_new, 0.0f, 1.0f);

                float xstp_new = pa_xstp[i] + cfg.stp_recov * (1.0f - pa_xstp[i]) - cfg.stp_u * pa_xstp[i] * a_new;
                xstp_new = std::clamp(xstp_new, 0.05f, 1.0f);

                float h_new = pa_h[i] + cfg.h_recov * (1.0f - pa_h[i]) - cfg.h_deplete * a_new * pa_h[i];
                h_new = std::clamp(h_new, 0.0f, 1.0f);

                float act = std::max(0.0f, a_new - cfg.e_act_th);
                float ef_new = cfg.e_fast_decay * pa_efast[i] + cfg.e_fast_rate * act;
                float es_new = std::max(cfg.e_slow_floor * act, cfg.e_slow_decay * pa_eslow[i] + cfg.e_slow_rate * act);

                pa_a_n[i] = a_new;
                pa_q_n[i] = q_new;
                pa_xstp_n[i] = xstp_new;
                pa_h_n[i] = h_new;
                pa_efast_n[i] = ef_new;
                pa_eslow_n[i] = es_new;
            }
        });

        std::swap(pa_a, pa_a_n);
        std::swap(pa_q, pa_q_n);
        std::swap(pa_xstp, pa_xstp_n);
        std::swap(pa_h, pa_h_n);
        std::swap(pa_efast, pa_efast_n);
        std::swap(pa_eslow, pa_eslow_n);

        // Plasticity
        if (do_plast) {
            pool.parallel_for(cfg.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    float post_a = pa_a[i];
                    size_t base = static_cast<size_t>(i) * cfg.k_rec;
                    float sum_fast = 0.0f;
                    float sum_cons = 0.0f;

                    for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                        uint32_t j = pa_rec_src[base + k];
                        float wf = pa_rec_w_fast[base + k];
                        float wc = pa_rec_w_cons[base + k];

                        if (post_a > cfg.post_plast_th) {
                            float post_exc = post_a - cfg.post_plast_th;
                            if (pa_a[j] >= cfg.pre_quiet_th) {
                                float dw = cfg.eta_hebb * (pa_a[j] - cfg.pre_quiet_th) * post_exc * std::max(0.0f, cfg.w_max_hebb - (wf + wc));
                                wf += dw;
                            } else {
                                float ef = pa_efast[j];
                                float es = std::max(0.0f, pa_eslow[j] - cfg.e_slow_floor);
                                float w_tot = wf + wc;
                                if (ef > 0.08f) wf += 0.08f * cfg.eta_fast * ef * post_exc * std::max(0.0f, cfg.w_max - w_tot);
                                if (es > 0.0f)  wf += 0.08f * cfg.eta_slow * es * post_exc * std::max(0.0f, cfg.w_max - w_tot);
                            }
                            if ((wf + wc) < cfg.tag_th) wf -= cfg.ltd_rate * post_exc * wf;
                        }
                        wf *= (1.0f - cfg.w_decay);
                        wf = std::clamp(wf, 0.0f, cfg.w_max);

                        // Tag-and-capture consolidation into protected compartment
                        if (wf > cfg.tag_th) {
                            float cap = cfg.k_cons * (wf - cfg.tag_th);
                            wc = std::min(cfg.w_max_cons, wc + cap);
                        }
                        pa_rec_w_fast[base + k] = wf;
                        pa_rec_w_cons[base + k] = wc;
                        sum_fast += wf;
                        sum_cons += wc;
                    }

                    if (sum_fast > cfg.w_budget_fast) {
                        float s = cfg.w_budget_fast / sum_fast;
                        for (uint32_t k = 0; k < cfg.k_rec; ++k) pa_rec_w_fast[base + k] *= s;
                    }
                    if (sum_cons > cfg.w_cons_cap_sum) {
                        float s = cfg.w_cons_cap_sum / sum_cons;
                        for (uint32_t k = 0; k < cfg.k_rec; ++k) pa_rec_w_cons[base + k] *= s;
                    }
                    for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                        pa_rec_w[base + k] = std::min(cfg.w_max, pa_rec_w_cons[base + k] + pa_rec_w_fast[base + k]);
                    }
                }
            });
        }

        // Fail-closed finite check every step
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            if (!std::isfinite(pa_a[i]) || !std::isfinite(pa_q[i])) {
                finite_ok = false;
                break;
            }
        }
    }

    // Cosine similarity of current L_assoc activity against text prototypes C1 (role 2), C2 (role 5), C3 (role 8)
    std::array<float, 3> score_b_audio() const {
        double na2 = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) na2 += static_cast<double>(pa_a[i]) * pa_a[i];
        float inv_a = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, na2)));
        std::array<float, 3> sc{0.0f, 0.0f, 0.0f};
        const int b_roles[3] = {1, 4, 7};
        for (int b = 0; b < 3; ++b) {
            double dot = 0.0;
            const auto& p = aud_protos[b_roles[b]];
            for (uint32_t i = 0; i < cfg.n_pa; ++i) dot += static_cast<double>(pa_a[i]) * p[i];
            sc[b] = static_cast<float>(dot * inv_a);
        }
        return sc;
    }

    std::array<float, 3> score_consequences(bool target_is_vis = false) const {
        double na2 = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) na2 += static_cast<double>(pa_a[i]) * pa_a[i];
        float inv_a = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, na2)));
        std::array<float, 3> sc{0.0f, 0.0f, 0.0f};
        const int c_roles[3] = {2, 5, 8};
        for (int c = 0; c < 3; ++c) {
            double dot = 0.0;
            const auto& p = target_is_vis ? vis_protos[c_roles[c]] : txt_protos[c_roles[c]];
            for (uint32_t i = 0; i < cfg.n_pa; ++i) dot += static_cast<double>(pa_a[i]) * p[i];
            sc[c] = static_cast<float>(dot * inv_a);
        }
        return sc;
    }
};

// Honest classical baseline: STATIC_CONCAT_LINEAR (1-hop composed, NO A->C shortcut!)
// Learns W_ab: Vision(A) -> Audio_mean(B) and W_bc: Audio_mean(B) -> Target(C)
// on the exact same 1-hop pairs; composes W_bc * (W_ab * Vision(A)) for vis_only!
struct StaticConcatLinearBaseline {
    int32_t vis_dim = 512;
    int32_t aud_dim = 64;
    int32_t out_dim = 384;
    std::vector<float> W_ab; // aud_dim * vis_dim
    std::vector<float> W_bc; // out_dim * aud_dim
    std::array<std::vector<float>, 3> c_protos;

    void fit(const MultimodalDataset& ds, const std::vector<std::array<int, 3>>& episodes, bool use_clip_txt, bool target_is_vis) {
        vis_dim = ds.vis_dim;
        aud_dim = ds.aud_dim;
        out_dim = target_is_vis ? ds.vis_dim : (use_clip_txt ? ds.txt_clip_dim : ds.txt_bge_dim);
        W_ab.assign(static_cast<size_t>(aud_dim) * vis_dim, 0.0f);
        W_bc.assign(static_cast<size_t>(out_dim) * aud_dim, 0.0f);

        const int c_roles[3] = {2, 5, 8};
        for (int c = 0; c < 3; ++c) {
            c_protos[c].assign(out_dim, 0.0f);
            for (int idx : ds.train_idx[c_roles[c]]) {
                const float* t = target_is_vis ? ds.vis(idx) : (use_clip_txt ? ds.txt_clip(idx) : ds.txt_bge(idx));
                for (int d = 0; d < out_dim; ++d) c_protos[c][d] += t[d];
            }
            double n2 = 0.0;
            for (float v : c_protos[c]) n2 += v * v;
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (float& v : c_protos[c]) v *= inv;
        }

        float lr = 0.02f;
        for (int ep = 0; ep < 25; ++ep) {
            for (const auto& ep_idx : episodes) {
                const float* xv = ds.vis(ep_idx[0]);
                const float* xb = ds.aud_mean(ep_idx[1]);
                const float* yc = target_is_vis ? ds.vis(ep_idx[2]) : (use_clip_txt ? ds.txt_clip(ep_idx[2]) : ds.txt_bge(ep_idx[2]));

                // Hop 1: Vision(A) -> Audio_mean(B)
                for (int o = 0; o < aud_dim; ++o) {
                    float pred = 0.0f;
                    float* w_row = &W_ab[static_cast<size_t>(o) * vis_dim];
                    for (int i = 0; i < vis_dim; ++i) pred += w_row[i] * xv[i];
                    float err = xb[o] - pred;
                    for (int i = 0; i < vis_dim; ++i) w_row[i] += lr * (err * xv[i] - 1e-4f * w_row[i]);
                }
                // Hop 2: Audio_mean(B) -> Target(C)
                for (int o = 0; o < out_dim; ++o) {
                    float pred = 0.0f;
                    float* w_row = &W_bc[static_cast<size_t>(o) * aud_dim];
                    for (int i = 0; i < aud_dim; ++i) pred += w_row[i] * xb[i];
                    float err = yc[o] - pred;
                    for (int i = 0; i < aud_dim; ++i) w_row[i] += lr * (err * xb[i] - 1e-4f * w_row[i]);
                }
            }
        }
    }

    int predict(const float* vis_vec, const float* aud_vec) const {
        std::vector<float> b_hat(aud_dim, 0.0f);
        if (aud_vec) {
            std::copy_n(aud_vec, aud_dim, b_hat.data());
            if (vis_vec) {
                for (int o = 0; o < aud_dim; ++o) {
                    const float* w_row = &W_ab[static_cast<size_t>(o) * vis_dim];
                    float s = 0.0f;
                    for (int i = 0; i < vis_dim; ++i) s += w_row[i] * vis_vec[i];
                    b_hat[o] = 0.5f * b_hat[o] + 0.5f * s;
                }
            }
        } else if (vis_vec) {
            for (int o = 0; o < aud_dim; ++o) {
                const float* w_row = &W_ab[static_cast<size_t>(o) * vis_dim];
                float s = 0.0f;
                for (int i = 0; i < vis_dim; ++i) s += w_row[i] * vis_vec[i];
                b_hat[o] = s;
            }
        }
        std::vector<float> y(out_dim, 0.0f);
        for (int o = 0; o < out_dim; ++o) {
            const float* w_row = &W_bc[static_cast<size_t>(o) * aud_dim];
            float s = 0.0f;
            for (int i = 0; i < aud_dim; ++i) s += w_row[i] * b_hat[i];
            y[o] = s;
        }
        int best_c = 0;
        float best_s = -1e9f;
        for (int c = 0; c < 3; ++c) {
            float dot = 0.0f;
            for (int o = 0; o < out_dim; ++o) dot += y[o] * c_protos[c][o];
            if (dot > best_s) { best_s = dot; best_c = c; }
        }
        return best_c;
    }
};

struct ArmMetrics {
    double vis_only_acc = 0.0;      // Unseen Vision(A) -> silent C synthesis
    double aud_only_acc = 0.0;      // Unseen Audio(B) -> silent C synthesis (dropout Vision)
    double joint_acc = 0.0;         // Unseen Vision(A) + Audio(B) -> silent C synthesis
    double conflict_consist = 0.0;  // Conflicting Vision(A_k) + Audio(B_m): fraction choosing k or m (not 3rd class)
    double mean_margin = 0.0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static ArmMetrics run_arm(Arm arm, uint64_t seed, const MultimodalDataset& ds, PersistentPool& pool,
                          bool target_is_vis = false, bool topo = true, bool bc_then_ab = false) {
    Config cfg;
    MediumState st;
    st.init(cfg, arm, ds, pool, seed, topo);
    Rng rng(seed + 9001);

    // Build asynchronous acquisition episodes (3 families x 14 episodes = 42 episodes)
    // Each episode: (A_idx, B_idx, C_idx) drawn from TRAIN exemplars
    std::vector<std::array<int, 3>> episodes;
    for (int r = 0; r < 14; ++r) {
        for (int fam = 0; fam < 3; ++fam) {
            int a_idx = ds.train_idx[fam * 3 + 0][r % ds.train_idx[fam * 3 + 0].size()];
            int b_idx = ds.train_idx[fam * 3 + 1][r % ds.train_idx[fam * 3 + 1].size()];
            int c_idx = ds.train_idx[fam * 3 + 2][r % ds.train_idx[fam * 3 + 2].size()];
            episodes.push_back({a_idx, b_idx, c_idx});
        }
    }
    // Shuffle episode order deterministically
    for (size_t i = episodes.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(episodes[i], episodes[j]);
    }

    auto run_ab = [&](const std::array<int, 3>& ep) {
        int gap1 = 1 + static_cast<int>(rng.next_u32() % 4);
        for (int t = 0; t < 4; ++t) st.step(ds.vis(ep[0]), nullptr, nullptr, true, false, pool);
        for (int t = 0; t < gap1; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
        for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(ep[1], f), nullptr, true, false, pool);
        for (int t = 0; t < 12; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
    };
    auto run_bc = [&](const std::array<int, 3>& ep) {
        const float* txt_v = st.use_clip_text ? ds.txt_clip(ep[2]) : ds.txt_bge(ep[2]);
        int gap2 = 1 + static_cast<int>(rng.next_u32() % 4);
        for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(ep[1], f), nullptr, true, false, pool);
        for (int t = 0; t < gap2; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
        if (target_is_vis) {
            const float* vc = ds.vis(ep[2]);
            for (int t = 0; t < 5; ++t) st.step(vc, nullptr, nullptr, true, false, pool);
        } else {
            for (int t = 0; t < 5; ++t) st.step(nullptr, nullptr, txt_v, true, false, pool);
        }
        for (int t = 0; t < 14; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
    };

    if (bc_then_ab) {
        for (const auto& ep : episodes) run_bc(ep);
        for (const auto& ep : episodes) run_ab(ep);
    } else {
        for (const auto& ep : episodes) {
            run_ab(ep);
            run_bc(ep);
        }
    }

    // Idle consolidation window (skipped for NO_IDLE_MATCHED)
    if (arm != Arm::NO_IDLE_MATCHED) {
        for (int t = 0; t < 300; ++t) {
            st.step(nullptr, nullptr, nullptr, true, true, pool);
        }
    }

    // Evaluation on strictly HELD-OUT UNSEEN exemplars (12 per role, 12 trials per family = 36 trials each)
    auto eval_probe = [&](int mode) -> std::pair<double, double> {
        // mode 0: Vision(A) only -> silence
        // mode 1: Audio(B) only (Vision dropout) -> silence
        // mode 2: Vision(A) + Audio(B) -> silence
        int correct = 0;
        int total = 0;
        double sum_margin = 0.0;
        for (int fam = 0; fam < 3; ++fam) {
            const auto& va = ds.test_idx[fam * 3 + 0];
            const auto& vb = ds.test_idx[fam * 3 + 1];
            int n_ex = static_cast<int>(std::min(va.size(), vb.size()));
            for (int e = 0; e < n_ex; ++e) {
                st.reset_activity_only();
                const float* vv = ds.vis(va[e]);
                if (mode == 0) {
                    for (int t = 0; t < 4; ++t) st.step(vv, nullptr, nullptr, false, false, pool);
                } else if (mode == 1) {
                    for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(vb[e], f), nullptr, false, false, pool);
                } else {
                    for (int t = 0; t < 4; ++t) st.step(vv, nullptr, nullptr, false, false, pool);
                    for (int t = 0; t < 2; ++t) st.step(nullptr, nullptr, nullptr, false, false, pool);
                    for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(vb[e], f), nullptr, false, false, pool);
                }
                // Silent readout window: average/peak consequence score over 24 silent ticks
                std::array<double, 3> accum{0.0, 0.0, 0.0};
                for (int t = 0; t < 24; ++t) {
                    st.step(nullptr, nullptr, nullptr, false, false, pool);
                    auto sc = st.score_consequences(target_is_vis);
                    for (int c = 0; c < 3; ++c) accum[c] += sc[c];
                }
                int best_c = 0;
                for (int c = 1; c < 3; ++c) if (accum[c] > accum[best_c]) best_c = c;
                std::array<double, 3> sorted = accum;
                std::sort(sorted.begin(), sorted.end());
                sum_margin += (accum[fam] - sorted[1]) / 24.0;
                if (best_c == fam) ++correct;
                ++total;
            }
        }
        return {static_cast<double>(correct) / std::max(1, total), sum_margin / std::max(1, total)};
    };

    auto [vis_acc, vis_m] = eval_probe(0);
    auto [aud_acc, aud_m] = eval_probe(1);
    auto [jnt_acc, jnt_m] = eval_probe(2);

    // Conflicting-cue probe: Vision(A_k) + Audio(B_m), m = (k + 1) % 3
    int conf_cons = 0, conf_tot = 0;
    for (int fam = 0; fam < 3; ++fam) {
        int m = (fam + 1) % 3;
        const auto& va = ds.test_idx[fam * 3 + 0];
        const auto& vb = ds.test_idx[m * 3 + 1];
        int n_ex = static_cast<int>(std::min(va.size(), vb.size()));
        for (int e = 0; e < n_ex; ++e) {
            st.reset_activity_only();
            for (int t = 0; t < 4; ++t) st.step(ds.vis(va[e]), nullptr, nullptr, false, false, pool);
            for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(vb[e], f), nullptr, false, false, pool);
            std::array<double, 3> accum{0.0, 0.0, 0.0};
            for (int t = 0; t < 24; ++t) {
                st.step(nullptr, nullptr, nullptr, false, false, pool);
                auto sc = st.score_consequences(target_is_vis);
                for (int c = 0; c < 3; ++c) accum[c] += sc[c];
            }
            int best_c = 0;
            for (int c = 1; c < 3; ++c) if (accum[c] > accum[best_c]) best_c = c;
            if (best_c == fam || best_c == m) ++conf_cons;
            ++conf_tot;
        }
    }

    ArmMetrics out;
    out.vis_only_acc = vis_acc;
    out.aud_only_acc = aud_acc;
    out.joint_acc = jnt_acc;
    out.conflict_consist = static_cast<double>(conf_cons) / std::max(1, conf_tot);
    out.mean_margin = (vis_m + aud_m + jnt_m) / 3.0;
    out.idle_sw = st.idle_sw;
    out.finite_audit = st.finite_ok;
    return out;
}

struct Diag2HopMetrics {
    double hop1_ab_acc = 0.0; // Vision(A) -> Audio(B)
    double hop1_bc_acc = 0.0; // Audio(B) -> Vision(C)
    double hop2_ac_acc = 0.0; // Vision(A) -> Vision(C)
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static Diag2HopMetrics run_diag_2hop(uint64_t seed, const MultimodalDataset& ds, PersistentPool& pool,
                                     bool topo, bool bc_then_ab) {
    Config cfg;
    MediumState st;
    st.init(cfg, Arm::INTACT, ds, pool, seed, topo);
    Rng rng(seed + 9001);

    std::vector<std::array<int, 3>> episodes;
    for (int r = 0; r < 14; ++r) {
        for (int fam = 0; fam < 3; ++fam) {
            int a_idx = ds.train_idx[fam * 3 + 0][r % ds.train_idx[fam * 3 + 0].size()];
            int b_idx = ds.train_idx[fam * 3 + 1][r % ds.train_idx[fam * 3 + 1].size()];
            int c_idx = ds.train_idx[fam * 3 + 2][r % ds.train_idx[fam * 3 + 2].size()];
            episodes.push_back({a_idx, b_idx, c_idx});
        }
    }
    for (size_t i = episodes.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(episodes[i], episodes[j]);
    }

    auto run_ab = [&](const std::array<int, 3>& ep) {
        int gap1 = 1 + static_cast<int>(rng.next_u32() % 4);
        for (int t = 0; t < 4; ++t) st.step(ds.vis(ep[0]), nullptr, nullptr, true, false, pool);
        for (int t = 0; t < gap1; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
        for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(ep[1], f), nullptr, true, false, pool);
        for (int t = 0; t < 12; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
    };
    auto run_bc = [&](const std::array<int, 3>& ep) {
        int gap2 = 1 + static_cast<int>(rng.next_u32() % 4);
        for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(ep[1], f), nullptr, true, false, pool);
        for (int t = 0; t < gap2; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
        for (int t = 0; t < 5; ++t) st.step(ds.vis(ep[2]), nullptr, nullptr, true, false, pool);
        for (int t = 0; t < 14; ++t) st.step(nullptr, nullptr, nullptr, true, false, pool);
    };

    if (bc_then_ab) {
        for (const auto& ep : episodes) run_bc(ep);
        for (const auto& ep : episodes) run_ab(ep);
    } else {
        for (const auto& ep : episodes) { run_ab(ep); run_bc(ep); }
    }
    for (int t = 0; t < 300; ++t) st.step(nullptr, nullptr, nullptr, true, true, pool);

    int ab_ok = 0, bc_ok = 0, ac_ok = 0, tot = 0;
    for (int fam = 0; fam < 3; ++fam) {
        const auto& va = ds.test_idx[fam * 3 + 0];
        const auto& vb = ds.test_idx[fam * 3 + 1];
        int n_ex = static_cast<int>(std::min(va.size(), vb.size()));
        for (int e = 0; e < n_ex; ++e) {
            st.reset_activity_only();
            for (int t = 0; t < 4; ++t) st.step(ds.vis(va[e]), nullptr, nullptr, false, false, pool);
            std::array<double, 3> acc_b{0.0, 0.0, 0.0}, acc_c{0.0, 0.0, 0.0};
            for (int t = 0; t < 24; ++t) {
                st.step(nullptr, nullptr, nullptr, false, false, pool);
                if (t < 12) {
                    auto sb = st.score_b_audio();
                    for (int k = 0; k < 3; ++k) acc_b[k] += sb[k];
                }
                if (t >= 6) {
                    auto sc = st.score_consequences(true);
                    for (int k = 0; k < 3; ++k) acc_c[k] += sc[k];
                }
            }
            int best_b = 0, best_c = 0;
            for (int k = 1; k < 3; ++k) {
                if (acc_b[k] > acc_b[best_b]) best_b = k;
                if (acc_c[k] > acc_c[best_c]) best_c = k;
            }
            if (best_b == fam) ++ab_ok;
            if (best_c == fam) ++ac_ok;

            st.reset_activity_only();
            for (int f = 0; f < ds.aud_frames; ++f) st.step(nullptr, ds.aud_frame(vb[e], f), nullptr, false, false, pool);
            std::array<double, 3> acc_bc{0.0, 0.0, 0.0};
            for (int t = 0; t < 24; ++t) {
                st.step(nullptr, nullptr, nullptr, false, false, pool);
                auto sc = st.score_consequences(true);
                for (int k = 0; k < 3; ++k) acc_bc[k] += sc[k];
            }
            int best_bc = 0;
            for (int k = 1; k < 3; ++k) if (acc_bc[k] > acc_bc[best_bc]) best_bc = k;
            if (best_bc == fam) ++bc_ok;
            ++tot;
        }
    }

    Diag2HopMetrics m;
    m.hop1_ab_acc = static_cast<double>(ab_ok) / std::max(1, tot);
    m.hop1_bc_acc = static_cast<double>(bc_ok) / std::max(1, tot);
    m.hop2_ac_acc = static_cast<double>(ac_ok) / std::max(1, tot);
    m.idle_sw = st.idle_sw;
    m.finite_audit = st.finite_ok;
    return m;
}

} // namespace so07_multimodal

int main(int argc, char** argv) {
    using namespace so07_multimodal;
    std::string cache_dir = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO07/multimodal_cache";
    std::string out_json = "";
    std::vector<uint64_t> roots = {17001, 17002, 17003, 17004};
    std::string mode = "vision_audio_text";
    int threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--roots" && i + 1 < argc) {
            roots.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) roots.push_back(std::stoull(tok));
            }
        }
    }
    bool target_is_vis = (mode == "vision_audio_vision" || mode == "mm1_high_snr");
    bool mm1_mode = (mode == "mm1_high_snr");

    MultimodalDataset ds;
    if (!ds.load(cache_dir)) {
        std::cerr << "Failed to load multimodal cache from " << cache_dir << "\n";
        return 1;
    }

    PersistentPool pool(threads);
    auto t0 = std::chrono::steady_clock::now();

    if (mode == "diag_2hop") {
        std::ostringstream json;
        json << std::fixed << std::setprecision(4);
        json << "{\n  \"experiment\": \"SO07_PHASE1_2HOP_DIAG\",\n  \"per_seed\": [\n";
        bool all_finite = true;
        for (size_t ri = 0; ri < roots.size(); ++ri) {
            uint64_t root = roots[ri];
            auto m_c1_inter = run_diag_2hop(root, ds, pool, true, false);
            auto m_c1_bcab  = run_diag_2hop(root, ds, pool, true, true);
            auto m_alt_inter = run_diag_2hop(root, ds, pool, false, false);
            auto m_alt_bcab  = run_diag_2hop(root, ds, pool, false, true);
            if (!m_c1_inter.finite_audit || !m_c1_bcab.finite_audit || !m_alt_inter.finite_audit || !m_alt_bcab.finite_audit) {
                all_finite = false;
            }
            auto emit = [&](const char* name, const Diag2HopMetrics& m, bool comma) {
                json << "        \"" << name << "\": {"
                     << "\"hop1_ab_acc\": " << m.hop1_ab_acc
                     << ", \"hop1_bc_acc\": " << m.hop1_bc_acc
                     << ", \"hop2_ac_acc\": " << m.hop2_ac_acc
                     << ", \"idle_sw\": " << m.idle_sw
                     << ", \"finite_audit\": " << (m.finite_audit ? "true" : "false")
                     << "}" << (comma ? "," : "") << "\n";
            };
            json << "    {\n      \"seed\": " << root << ",\n      \"arms\": {\n";
            emit("C1_TORUS_INTERLEAVED", m_c1_inter, true);
            emit("C1_TORUS_BC_AB", m_c1_bcab, true);
            emit("ALT_SPARSE_INTERLEAVED", m_alt_inter, true);
            emit("ALT_SPARSE_BC_AB", m_alt_bcab, false);
            json << "      }\n    }" << (ri + 1 < roots.size() ? "," : "") << "\n";
        }
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        json << "  ],\n"
             << "  \"finite_audit\": " << (all_finite ? "true" : "false") << ",\n"
             << "  \"commit_sha\": \"worktree\",\n"
             << "  \"wall_s\": " << wall_s << "\n}\n";
        std::string result = json.str();
        std::cout << result;
        if (!out_json.empty()) { std::ofstream ofs(out_json); ofs << result; }
        return all_finite ? 0 : 2;
    }

    std::ostringstream json;
    json << std::fixed << std::setprecision(4);
    json << "{\n  \"experiment\": \"SO07_PHASE1_MULTIMODAL\",\n  \"per_seed\": [\n";

    bool all_finite = true;
    for (size_t ri = 0; ri < roots.size(); ++ri) {
        uint64_t root = roots[ri];
        json << "    {\n      \"seed\": " << root << ",\n      \"arms\": {\n";

        if (mm1_mode) {
            auto emit_m = [&](const char* name, const ArmMetrics& m) {
                json << "        \"" << name << "\": {"
                     << "\"vis_only_acc\": " << m.vis_only_acc
                     << ", \"aud_only_acc\": " << m.aud_only_acc
                     << ", \"joint_acc\": " << m.joint_acc
                     << ", \"conflict_consist\": " << m.conflict_consist
                     << ", \"mean_margin\": " << m.mean_margin
                     << ", \"idle_sw\": " << m.idle_sw
                     << ", \"finite_audit\": " << (m.finite_audit ? "true" : "false")
                     << "},\n";
                if (!m.finite_audit) all_finite = false;
            };
            emit_m("C1_TORUS_INTACT", run_arm(Arm::INTACT, root, ds, pool, true, true, true));
            emit_m("ALT_SPARSE_INTACT", run_arm(Arm::INTACT, root, ds, pool, true, false, true));
            emit_m("NO_IDLE_MATCHED", run_arm(Arm::NO_IDLE_MATCHED, root, ds, pool, true, true, true));
            emit_m("SHAM_IDLE", run_arm(Arm::SHAM_IDLE, root, ds, pool, true, true, true));
            emit_m("FREEZE_PLAST_SILENT", run_arm(Arm::FREEZE_PLAST_SILENT, root, ds, pool, true, true, true));
        } else {
            for (int ai = 0; ai < static_cast<int>(Arm::NUM_ARMS); ++ai) {
                if (target_is_vis && ai == static_cast<int>(Arm::ALIGNED_CLIP_TEXT_BASELINE)) continue;
                Arm arm = static_cast<Arm>(ai);
                ArmMetrics m = run_arm(arm, root, ds, pool, target_is_vis);
                if (!m.finite_audit) all_finite = false;
                json << "        \"" << arm_name(arm) << "\": {"
                     << "\"vis_only_acc\": " << m.vis_only_acc
                     << ", \"aud_only_acc\": " << m.aud_only_acc
                     << ", \"joint_acc\": " << m.joint_acc
                     << ", \"conflict_consist\": " << m.conflict_consist
                     << ", \"mean_margin\": " << m.mean_margin
                     << ", \"idle_sw\": " << m.idle_sw
                     << ", \"finite_audit\": " << (m.finite_audit ? "true" : "false")
                     << "}";
                json << ",\n";
            }
        }

        // Classical baseline: STATIC_CONCAT_LINEAR (unaligned & aligned)
        std::vector<std::array<int, 3>> episodes;
        for (int r = 0; r < 14; ++r) {
            for (int fam = 0; fam < 3; ++fam) {
                int a_idx = ds.train_idx[fam * 3 + 0][r % ds.train_idx[fam * 3 + 0].size()];
                int b_idx = ds.train_idx[fam * 3 + 1][r % ds.train_idx[fam * 3 + 1].size()];
                int c_idx = ds.train_idx[fam * 3 + 2][r % ds.train_idx[fam * 3 + 2].size()];
                episodes.push_back({a_idx, b_idx, c_idx});
            }
        }
        StaticConcatLinearBaseline lin;
        lin.fit(ds, episodes, false, target_is_vis);
        int lin_vis = 0, lin_aud = 0, lin_jnt = 0, lin_conf = 0, lin_tot = 0;
        for (int fam = 0; fam < 3; ++fam) {
            int m = (fam + 1) % 3;
            const auto& va = ds.test_idx[fam * 3 + 0];
            const auto& vb = ds.test_idx[fam * 3 + 1];
            const auto& vbm = ds.test_idx[m * 3 + 1];
            int n_ex = static_cast<int>(std::min(va.size(), vb.size()));
            for (int e = 0; e < n_ex; ++e) {
                if (lin.predict(ds.vis(va[e]), nullptr) == fam) ++lin_vis;
                if (lin.predict(nullptr, ds.aud_mean(vb[e])) == fam) ++lin_aud;
                if (lin.predict(ds.vis(va[e]), ds.aud_mean(vb[e])) == fam) ++lin_jnt;
                int cp = lin.predict(ds.vis(va[e]), ds.aud_mean(vbm[e]));
                if (cp == fam || cp == m) ++lin_conf;
                ++lin_tot;
            }
        }
        json << "        \"STATIC_CONCAT_LINEAR\": {"
             << "\"vis_only_acc\": " << static_cast<double>(lin_vis) / lin_tot
             << ", \"aud_only_acc\": " << static_cast<double>(lin_aud) / lin_tot
             << ", \"joint_acc\": " << static_cast<double>(lin_jnt) / lin_tot
             << ", \"conflict_consist\": " << static_cast<double>(lin_conf) / lin_tot
             << ", \"idle_sw\": 0, \"finite_audit\": true}\n";

        json << "      }\n    }" << (ri + 1 < roots.size() ? "," : "") << "\n";
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json << "  ],\n"
         << "  \"finite_audit\": " << (all_finite ? "true" : "false") << ",\n"
         << "  \"commit_sha\": \"worktree\",\n"
         << "  \"wall_s\": " << wall_s << "\n}\n";

    std::string result = json.str();
    std::cout << result;
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << result;
    }
    return all_finite ? 0 : 2;
}
