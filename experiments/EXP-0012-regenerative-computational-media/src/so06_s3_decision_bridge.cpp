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
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S3 -> G2c Bridge: Cross-Modal CLIP Vision+Text -> Endogenous Pool_G
// Demonstrates that real unseen visual scenes & text captions causally steer
// endogenous port selection, Noisy-TV rejection, Rest timing, and stored-weight
// preference reversal (WEIGHT_TRANSPLANT vs FAST_STATE_ONLY / FREEZE_PLAST).
// ============================================================================

struct ClipModalDataset {
    int32_t n_total = 0;
    int32_t dim = 0;
    std::vector<float> img_embs, txt_embs;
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
            n_total = n; dim = d;
            vec.resize(static_cast<size_t>(n) * d);
            lbl.resize(n); tr.resize(n);
            ifs.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(float));
            ifs.read(reinterpret_cast<char*>(lbl.data()), lbl.size() * sizeof(int32_t));
            ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(uint8_t));
            return static_cast<bool>(ifs);
        };
        std::vector<float> raw_img, raw_txt;
        std::vector<int32_t> lbl2; std::vector<uint8_t> tr2;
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

struct BridgeCfg {
    uint32_t w_pa = 64, h_pa = 64, n_pa = 4096;
    uint32_t k_rec = 128, kwta_k = 320;
    float sens_gain = 1.85f, w_init = 0.001f, w_max = 0.25f, w_max_hebb = 0.020f;
    float w_cons_max = 0.12f, w_cons_budget = 2.00f, w_fast_budget = 0.80f;
    float tag_th = 0.028f, k_cons = 0.030f, w_fast_decay = 0.0001f;
    float e_act_th = 0.14f, e_fast_decay = 0.920f, e_fast_rate = 0.35f;
    float e_slow_decay = 0.965f, e_slow_rate = 0.12f, e_slow_floor = 0.10f;
    float post_plast_th = 0.22f, pre_quiet_th = 0.14f;
    float eta_fast = 9.00f, eta_slow = 1.60f, ltd_rate = 0.012f;
    float fire_th = 0.16f, intra_gain = 0.50f, rec_drive_gain = 2.40f, g_inh = 7.20f, div_norm = 0.65f;
    float fat_gain = 0.40f, fat_rate = 0.06f, fat_recov = 0.015f, fat_th = 0.12f;
    float stp_u = 0.14f, stp_recov = 0.012f;
};

struct BridgeState {
    BridgeCfg cfg;
    int32_t feat_dim = 0;
    uint64_t sensory_writes = 0;
    double last_mean_err = 0.0;

    std::vector<float> W_sens;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n;
    std::vector<float> pa_jit;

    void init(const BridgeCfg& c, int32_t dim, uint64_t seed) {
        cfg = c; feat_dim = dim; sensory_writes = 0; last_mean_err = 0.0;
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

    void reset_fast_state() {
        pa_a.assign(cfg.n_pa, 0.0f); pa_q.assign(cfg.n_pa, 0.0f);
        pa_efast.assign(cfg.n_pa, 0.0f); pa_eslow.assign(cfg.n_pa, 0.0f); pa_xstp.assign(cfg.n_pa, 1.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
        last_mean_err = 0.0;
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

inline void step_bridge(BridgeState& st, PersistentPool& pool, const std::vector<float>* sens_pat, bool freeze_plast) {
    const auto& c = st.cfg;
    const uint32_t W = c.w_pa, H = c.h_pa, N = c.n_pa;
    if (sens_pat != nullptr) st.sensory_writes++;

    double sum_a = 0.0;
    for (uint32_t i = 0; i < N; ++i) sum_a += st.pa_a[i];
    float mean_a = static_cast<float>(sum_a / N);

    std::atomic<uint64_t> err_sum_q{0};
    pool.parallel_for(N, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_err = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            uint32_t x = i % W, y = i / W;
            uint32_t xm = (x + W - 1) % W, xp = (x + 1) % W;
            uint32_t ym = (y + H - 1) % H, yp = (y + 1) % H;
            float intra = 0.25f * (st.pa_a[y * W + xm] + st.pa_a[y * W + xp] + st.pa_a[ym * W + x] + st.pa_a[yp * W + x]);

            float rec = 0.0f;
            const uint32_t* src = &st.pa_rec_src[static_cast<size_t>(i) * c.k_rec];
            const float* w = &st.pa_rec_w[static_cast<size_t>(i) * c.k_rec];
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = src[k];
                rec += w[k] * st.pa_xstp[j] * st.pa_a[j];
            }

            float sens = (sens_pat != nullptr) ? c.sens_gain * (*sens_pat)[i] : 0.0f;
            float pred = c.rec_drive_gain * rec;
            if (sens_pat != nullptr && (*sens_pat)[i] > 0.1f) {
                l_err += std::max(0.0f, (*sens_pat)[i] - pred);
            }

            float exc = sens + c.intra_gain * intra + pred + st.pa_jit[i];
            float inh = c.g_inh * mean_a + c.fat_gain * st.pa_q[i];
            float drive = (exc - inh) / (1.0f + c.div_norm * std::max(0.0f, exc));
            float fire = (drive > c.fire_th) ? std::tanh(2.4f * (drive - c.fire_th)) : 0.0f;

            float an = std::clamp(0.74f * st.pa_a[i] + 0.26f * fire, 0.0f, 1.0f);
            float qn = std::clamp((1.0f - c.fat_recov) * st.pa_q[i] + c.fat_rate * std::max(0.0f, an - c.fat_th), 0.0f, 1.0f);
            float xn = std::clamp(st.pa_xstp[i] + c.stp_recov * (1.0f - st.pa_xstp[i]) - c.stp_u * an * st.pa_xstp[i], 0.05f, 1.0f);
            float efn = std::min(1.5f, c.e_fast_decay * st.pa_efast[i] + c.e_fast_rate * std::max(0.0f, an - c.e_act_th));
            float esn = std::min(1.5f, c.e_slow_decay * st.pa_eslow[i] + c.e_slow_rate * std::max(0.0f, an - c.e_act_th));

            st.pa_a_n[i] = an; st.pa_q_n[i] = qn; st.pa_xstp_n[i] = xn;
            st.pa_efast_n[i] = efn; st.pa_eslow_n[i] = esn;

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
        err_sum_q.fetch_add(static_cast<uint64_t>(l_err * 1e4), std::memory_order_relaxed);
    });
    st.pa_a.swap(st.pa_a_n); st.pa_q.swap(st.pa_q_n); st.pa_xstp.swap(st.pa_xstp_n);
    st.pa_efast.swap(st.pa_efast_n); st.pa_eslow.swap(st.pa_eslow_n);
    st.last_mean_err = static_cast<double>(err_sum_q.load(std::memory_order_relaxed)) * 1e-4 / c.kwta_k;
}

inline double cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Evaluate unseen Port 1 (Img_A2 -> Txt_C1 2-hop, Img_B3 -> Txt_C1 1-hop)
inline double eval_port1_unseen(const BridgeState& st, const ClipModalDataset& ds,
                                const std::vector<std::vector<float>>& img_pats,
                                const std::vector<std::vector<float>>& txt_pats,
                                PersistentPool& pool) {
    std::array<std::vector<int>, 9> role_test_idx;
    for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 0) role_test_idx[ds.role_ids[i]].push_back(i);
    BridgeState probe = st;
    int hits = 0, total = 0;
    // 2-hop: Img(A2=3) -> Txt(C1=2) vs lures [C2=5, C3=8]
    for (size_t k = 0; k < role_test_idx[3].size(); ++k) {
        int s_i = role_test_idx[3][k], t_i = role_test_idx[2][k];
        int l0_i = role_test_idx[5][k], l1_i = role_test_idx[8][k];
        probe.reset_fast_state();
        for (int t = 0; t < 6; ++t) step_bridge(probe, pool, &img_pats[s_i], true);
        std::vector<float> resp(probe.cfg.n_pa, 0.0f);
        for (int t = 0; t < 20; ++t) {
            step_bridge(probe, pool, nullptr, true);
            if (t >= 6) for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) resp[n] += probe.pa_a[n];
        }
        double st_v = cosine_vec(resp, txt_pats[t_i]);
        double l_v = std::max(cosine_vec(resp, txt_pats[l0_i]), cosine_vec(resp, txt_pats[l1_i]));
        if (st_v > l_v) hits++;
        total++;
    }
    return static_cast<double>(hits) / std::max(1, total);
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string cache_dir = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
    int n_seeds = 4;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);

    ClipModalDataset ds;
    if (!ds.load(cache_dir)) { std::cerr << "Failed to load CLIP cache\n"; return 1; }
    std::cout << "Loaded CLIP Vision+Text cache for S3->Pool_G Bridge: N=" << ds.n_total << "\n";

    PersistentPool pool(8);
    BridgeCfg cfg;
    so06::PoolGConfig gcfg;
    gcfg.nu_scale = 1.6f; // Scaled to BridgeState outcome-window last_mean_err (~0.2..0.6)

    std::array<std::vector<int>, 9> role_train_idx;
    for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 1) role_train_idx[ds.role_ids[i]].push_back(i);

    struct Stats { double p0 = 0, p1 = 0, p2 = 0, rest = 0, acc = 0, sw = 0; };
    Stats s_endo, s_unif, s_nov, s_freeze;
    double sw_sham_p0 = 0, sw_sham_p1 = 0, sw_wt_p0 = 0, sw_wt_p1 = 0, sw_fo_p0 = 0, sw_fo_p1 = 0;

    for (int s = 0; s < n_seeds; ++s) {
        uint64_t seed = 6001 + static_cast<uint64_t>(s);
        BridgeState base_st;
        base_st.init(cfg, ds.dim * 2, seed);

        std::vector<const float*> train_feats;
        for (int i = 0; i < ds.n_total; ++i) {
            if (ds.is_train[i] == 1) {
                train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
                train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            }
        }
        base_st.adapt_sensory_unsupervised(train_feats, pool, seed, 6);
        std::vector<std::vector<float>> img_pats(ds.n_total), txt_pats(ds.n_total);
        for (int i = 0; i < ds.n_total; ++i) {
            img_pats[i] = base_st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            txt_pats[i] = base_st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        }

        auto run_port_step = [&](BridgeState& st, int port, int phase_step, Rng& rng, bool freeze) -> bool {
            // 36-step cycle per episode: [0..9] src, [10..13] gap, [14..23] dst, [24..35] ITI
            int cyc = phase_step % 36;
            thread_local int cur_src = 0, cur_dst = 0, cur_pair = 0;
            if (cyc == 0) {
                cur_pair = (rng.next_u32() & 1u);
                if (port == 0) {
                    int r1 = cur_pair ? 4 : 0, r2 = cur_pair ? 8 : 4;
                    cur_src = role_train_idx[r1][rng.next_u32() % role_train_idx[r1].size()];
                    cur_dst = role_train_idx[r2][rng.next_u32() % role_train_idx[r2].size()];
                } else if (port == 1) {
                    int r1 = cur_pair ? 7 : 3, r2 = cur_pair ? 2 : 7;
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
                if (cyc < 10) pat = &img_pats[cur_src];
                else if (cyc >= 14 && cyc < 24) {
                    bool dst_txt = (port == 0 || port == 1) ? (cur_pair == 1) : ((rng.next_u32() & 1u) != 0);
                    pat = dst_txt ? &txt_pats[cur_dst] : &img_pats[cur_dst];
                }
            }
            step_bridge(st, pool, pat, freeze);
            // Gate Pool_G LP/error tracking on the predictable outcome window (cyc 14..23)
            return (port < 3 && cyc >= 14 && cyc < 24);
        };

        auto preexpose = [&](BridgeState& st, int port, int n_eps) {
            Rng prng(seed + 5000 + static_cast<uint64_t>(port) * 100);
            for (int t = 0; t < n_eps * 36; ++t) run_port_step(st, port, t, prng, false);
        };

        // Part 1: Policy comparison (T=2400 steps, Port 0 pre-exposed 24 eps)
        auto run_policy = [&](int mode, Stats& out) {
            BridgeState st = base_st;
            preexpose(st, 0, 24);
            st.sensory_writes = 0;
            Rng grng(seed + 9000);
            so06::PoolGState pg; pg.init(gcfg, grng, 4);
            std::array<int, 4> cnt{0,0,0,0};
            std::array<int, 4> port_t{0,0,0,0};
            int cur_port = 0;
            constexpr int T = 2400;
            for (int t = 0; t < T; ++t) {
                bool sa = run_port_step(st, cur_port, port_t[cur_port]++, grng, mode == 3);
                if (mode == 0 || mode == 3) cur_port = pg.step(st.last_mean_err, sa, grng, true);
                else if (mode == 1) { if (t % 36 == 0) cur_port = grng.next_u32() % 4; }
                else if (mode == 2) {
                    pg.step(st.last_mean_err, sa, grng, false);
                    // ArgmaxNovelty: pick highest ef sensory port, never rests
                    int best = 0; float bv = -1.0f;
                    for (int k = 0; k < 3; ++k) {
                        float m = 0.0f;
                        for (uint32_t j = 0; j < gcfg.n_g_per_pop; ++j) {
                            uint32_t idx = k * gcfg.n_g_per_pop + j;
                            m += (pg.exp_f[idx] > 1e-4f) ? (pg.sum_f[idx] / pg.exp_f[idx]) : 0.4f;
                        }
                        if (m > bv) { bv = m; best = k; }
                    }
                    if (t % 36 == 0) cur_port = best;
                }
                cnt[cur_port]++;
            }
            double acc = eval_port1_unseen(st, ds, img_pats, txt_pats, pool);
            out.p0 += static_cast<double>(cnt[0]) / T;
            out.p1 += static_cast<double>(cnt[1]) / T;
            out.p2 += static_cast<double>(cnt[2]) / T;
            out.rest += static_cast<double>(cnt[3]) / T;
            out.acc += acc;
            out.sw += static_cast<double>(st.sensory_writes);
        };

        run_policy(0, s_endo);
        run_policy(1, s_unif);
        run_policy(2, s_nov);
        run_policy(3, s_freeze);

        // Part 2: Pure Causal Weight Transplant (WE_ONLY_SWAP vs SHAM_ZEROED vs FAST_STATE_ONLY)
        BridgeState st_p0 = base_st; preexpose(st_p0, 0, 24);
        BridgeState st_p1 = base_st; preexpose(st_p1, 1, 24);

        auto run_causal_arm = [&](const BridgeState& init_st, double& p0_out, double& p1_out) {
            BridgeState st = init_st;
            Rng grng(seed + 12000);
            so06::PoolGState pg; pg.init(gcfg, grng, 4);
            std::array<int, 4> port_t{0,0,0,0};
            int cur_port = 0, c0 = 0, c1 = 0;
            for (int t = 0; t < 1800; ++t) {
                bool sa = run_port_step(st, cur_port, port_t[cur_port]++, grng, false);
                cur_port = pg.step(st.last_mean_err, sa, grng, true);
                if (cur_port == 0) c0++; else if (cur_port == 1) c1++;
            }
            p0_out += static_cast<double>(c0) / 1800.0;
            p1_out += static_cast<double>(c1) / 1800.0;
        };

        // SHAM_ZEROED: P0 weights, zeroed fast state
        BridgeState sham = st_p0; sham.reset_fast_state();
        run_causal_arm(sham, sw_sham_p0, sw_sham_p1);

        // WE_ONLY_SWAP: P1 weights, zeroed fast state
        BridgeState wt = st_p1; wt.reset_fast_state();
        run_causal_arm(wt, sw_wt_p0, sw_wt_p1);

        // FAST_STATE_ONLY: P0 weights, P1 fast state
        BridgeState fo = st_p0;
        fo.pa_a = st_p1.pa_a; fo.pa_q = st_p1.pa_q; fo.pa_efast = st_p1.pa_efast; fo.pa_eslow = st_p1.pa_eslow; fo.pa_xstp = st_p1.pa_xstp;
        run_causal_arm(fo, sw_fo_p0, sw_fo_p1);

        std::cout << "Seed " << seed << " done.\n";
    }

    auto pr = [&](const char* name, const Stats& st) {
        std::cout << std::left << std::setw(16) << name
                  << ": P0=" << std::fixed << std::setprecision(3) << (st.p0/n_seeds)
                  << " P1=" << (st.p1/n_seeds) << " P2(TV)=" << (st.p2/n_seeds)
                  << " Rest=" << (st.rest/n_seeds) << " | P1_unseen_2hop=" << (st.acc/n_seeds)
                  << " sw=" << std::setprecision(0) << (st.sw/n_seeds) << "\n";
    };
    std::cout << "\n=== S3 Cross-Modal Vision+Text -> Pool_G Decision Bridge (n=" << n_seeds << " seeds) ===\n";
    pr("Endo_S3", s_endo); pr("UniformRandom", s_unif); pr("ArgmaxNovelty", s_nov); pr("FREEZE_PLAST", s_freeze);
    std::cout << "\n=== Pure Causal Weight-Transplant Attribution (n=" << n_seeds << " seeds) ===\n";
    std::cout << std::fixed << std::setprecision(3)
              << "SHAM_ZEROED (P0 w_rec, zero fast): P0=" << (sw_sham_p0/n_seeds) << " P1=" << (sw_sham_p1/n_seeds)
              << " (P0-P1=" << std::showpos << ((sw_sham_p0-sw_sham_p1)/n_seeds) << std::noshowpos << ")\n"
              << "WE_ONLY_SWAP(P1 w_rec, zero fast): P0=" << (sw_wt_p0/n_seeds) << " P1=" << (sw_wt_p1/n_seeds)
              << " (P0-P1=" << std::showpos << ((sw_wt_p0-sw_wt_p1)/n_seeds) << std::noshowpos << ")\n"
              << "FAST_ONLY   (P0 w_rec, P1 fast)  : P0=" << (sw_fo_p0/n_seeds) << " P1=" << (sw_fo_p1/n_seeds)
              << " (P0-P1=" << std::showpos << ((sw_fo_p0-sw_fo_p1)/n_seeds) << std::noshowpos << ")\n";
    return 0;
}
