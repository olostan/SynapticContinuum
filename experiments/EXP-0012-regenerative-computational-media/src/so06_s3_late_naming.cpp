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
#include <sstream>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S3 — "Experiences Precede Words" & "Late Language Attachment"
// (VISION.md Commitments #1 & #6)
//
// Phase 1 (Pre-linguistic Visual Experience):
//   Medium observes ONLY unlabeled visual event chains (Img_A -> Img_B,
//   Img_B -> Img_C) on channels 0..511. ZERO text tokens, ZERO labels!
// Phase 2 (Late Language Attachment):
//   Text descriptions (Txt_C) on channels 512..1023 are paired ONLY with Img_C
//   (NEVER with Img_A or Img_B!).
// Phase 3 (Silent Endogenous Consolidation, idle_sw == 0 + Unseen Test):
//   Present genuinely held-out unseen Img_A' (never paired with ANY text!).
//   Measure retrieval of late-attached unseen Txt_C' vs lures Txt_C_lure0/1.
// ============================================================================

struct LateNamingConfig {
    uint32_t w_pa = 128, h_pa = 64, n_pa = 8192;
    uint32_t k_rec = 256, kwta_k = 640;
    float sens_gain = 1.85f, w_init = 0.001f, w_max = 0.25f, w_max_hebb = 0.020f;
    float w_cons_max = 0.12f, w_cons_budget = 2.60f, w_fast_budget = 1.00f;
    float tag_th = 0.030f, k_cons = 0.025f, w_fast_decay = 0.0001f;
    float e_act_th = 0.14f, e_fast_decay = 0.920f, e_fast_rate = 0.35f;
    float e_slow_decay = 0.965f, e_slow_rate = 0.12f, e_slow_floor = 0.10f;
    float post_plast_th = 0.22f, pre_quiet_th = 0.14f;
    float eta_fast = 8.50f, eta_slow = 1.60f, ltd_rate = 0.012f;
    float fire_th = 0.16f, intra_gain = 0.55f, loc_exc_gain = 0.70f;
    float rec_drive_gain = 2.45f, g_inh = 7.20f, div_norm = 0.65f;
    float fat_gain = 0.40f, fat_rate = 0.06f, fat_recov = 0.015f, fat_th = 0.12f;
    float stp_u = 0.14f, stp_recov = 0.012f;
    float endo_noise_amp = 0.06f, endo_rebound_gain = 0.30f;
    float h_recov = 0.006f, h_deplete = 0.12f;
};

enum class IdleMode { INTACT_IDLE = 0, ELAPSED_PASSIVE, SHAM_IDLE };

struct LateNamingState {
    LateNamingConfig cfg;
    int32_t feat_dim = 0; // 1024 ([img_512, txt_512])
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::vector<float> W_sens;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;

    void init(const LateNamingConfig& c, int32_t dim, uint64_t seed) {
        cfg = c; feat_dim = dim; step_count = 0; sensory_writes = 0;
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
               chk(pa_rec_w_fast) && chk(W_sens);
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

inline float step_late(LateNamingState& st, PersistentPool& pool,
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
    });

    st.pa_a.swap(st.pa_a_n); st.pa_q.swap(st.pa_q_n); st.pa_xstp.swap(st.pa_xstp_n);
    st.pa_h.swap(st.pa_h_n); st.pa_efast.swap(st.pa_efast_n); st.pa_eslow.swap(st.pa_eslow_n);
    st.step_count++;
    return static_cast<float>(static_cast<double>(active_sum_q.load(std::memory_order_relaxed)) * 1e-4 / N);
}

inline double cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct LateResult {
    double imgC_to_txtC = 0.0; // Direct late-attached label (1-hop)
    double imgA_to_txtC = 0.0; // Unseen precursor -> late-attached label (3-step: Img_A' -> Img_B -> Img_C -> Txt_C')
    double margin_A_to_txtC = 0.0;
    bool finite_ok = true;
};

inline LateResult evaluate_late_naming(const LateNamingState& trained_st,
                                       const std::vector<int32_t>& role_ids,
                                       const std::vector<uint8_t>& is_train,
                                       const std::vector<std::vector<float>>& img_pats,
                                       const std::vector<std::vector<float>>& txt_pats,
                                       PersistentPool& pool) {
    std::array<std::vector<int>, 9> role_test_idx;
    for (size_t i = 0; i < role_ids.size(); ++i) if (is_train[i] == 0) role_test_idx[role_ids[i]].push_back(static_cast<int>(i));

    struct Spec { int src; int tgt; int l0; int l1; };
    std::vector<Spec> specs_direct = {{8,8,2,5}, {2,2,5,8}, {5,5,2,8}}; // Img_C' -> Txt_C'
    std::vector<Spec> specs_late   = {{0,8,2,5}, {3,2,5,8}, {6,5,2,8}}; // Img_A' -> Txt_C'

    LateNamingState probe = trained_st;
    Rng dummy(999);
    auto run_s = [&](const std::vector<Spec>& specs, double& acc, double& marg) {
        int hits = 0, total = 0; double msum = 0.0;
        for (const auto& sp : specs) {
            for (size_t k = 0; k < role_test_idx[sp.src].size(); ++k) {
                int si = role_test_idx[sp.src][k], ti = role_test_idx[sp.tgt][k];
                int l0 = role_test_idx[sp.l0][k], l1 = role_test_idx[sp.l1][k];
                probe.reset_fast_state();
                for (int t = 0; t < 6; ++t) step_late(probe, pool, &img_pats[si], true, false, IdleMode::INTACT_IDLE, dummy);
                std::vector<float> resp(probe.cfg.n_pa, 0.0f);
                // 26-step silent settle allows Img_A' -> Img_B -> Img_C -> Txt_C'
                for (int t = 0; t < 26; ++t) {
                    step_late(probe, pool, nullptr, true, false, IdleMode::INTACT_IDLE, dummy);
                    if (t >= 10) for (uint32_t n = 0; n < probe.cfg.n_pa; ++n) resp[n] += probe.pa_a[n];
                }
                double st_v = cosine_vec(resp, txt_pats[ti]);
                double bl = std::max(cosine_vec(resp, txt_pats[l0]), cosine_vec(resp, txt_pats[l1]));
                if (st_v > bl) hits++;
                msum += (st_v - bl);
                total++;
            }
        }
        acc = static_cast<double>(hits) / std::max(1, total);
        marg = msum / std::max(1, total);
    };

    LateResult res;
    double dm = 0.0;
    run_s(specs_direct, res.imgC_to_txtC, dm);
    run_s(specs_late, res.imgA_to_txtC, res.margin_A_to_txtC);
    res.finite_ok = probe.finite_audit() && trained_st.finite_audit();
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    uint64_t seed_start = 6001;
    int n_seeds = 4;
    std::string out_json = "/tmp/so06_s3/s3_late_naming.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    const std::string vis_dir = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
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

    PersistentPool pool(8);
    // Cross-domain visual chains: A1(0)->B2(4)->C3(8), A2(3)->B3(7)->C1(2), A3(6)->B1(1)->C2(5)
    std::vector<std::pair<int,int>> p1_vis = {{0,4},{3,7},{6,1},{4,8},{7,2},{1,5}};
    // Late naming (Phase 2): ONLY Img_C -> Txt_C (8->8, 2->2, 5->5)
    std::vector<int> c_roles = {8, 2, 5};

    std::array<double, 8> sum_c{}, sum_a{}, sum_m{};
    uint64_t sum_sw = 0; bool all_fin = true;
    std::ostringstream json;
    json << std::fixed << std::setprecision(6) << "{\n  \"roots\": [\n";

    for (int s = 0; s < n_seeds; ++s) {
        uint64_t seed = seed_start + static_cast<uint64_t>(s);
        LateNamingConfig cfg;
        LateNamingState st; st.init(cfg, d * 2, seed);

        // Phase 1 sensory maturation: ONLY unlabeled visual latents (zero text!)
        std::vector<const float*> vis_train, txt_train;
        for (int i = 0; i < n; ++i) if (t1[i] == 1) { vis_train.push_back(iv[i].data()); txt_train.push_back(tv[i].data()); }
        st.adapt_sensory_unsupervised(vis_train, pool, seed, 6);

        // Phase 1: Pre-linguistic visual experience (ZERO text!)
        std::vector<std::vector<float>> ip(n), tp(n);
        for (int i = 0; i < n; ++i) ip[i] = st.encode_sensory_kwta(iv[i].data());

        Rng rng1(seed + 10000);
        for (int ep = 0; ep < 240; ++ep) {
            auto [r_src, r_dst] = p1_vis[ep % p1_vis.size()];
            int isrc = role_train_idx[r_src][rng1.next_u32() % role_train_idx[r_src].size()];
            int idst = role_train_idx[r_dst][rng1.next_u32() % role_train_idx[r_dst].size()];
            for (int t = 0; t < 12; ++t) step_late(st, pool, &ip[isrc], false, false, IdleMode::INTACT_IDLE, rng1);
            for (int t = 0; t < 6;  ++t) step_late(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, rng1);
            for (int t = 0; t < 12; ++t) step_late(st, pool, &ip[idst], false, false, IdleMode::INTACT_IDLE, rng1);
            for (int t = 0; t < 70; ++t) step_late(st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, rng1);
        }

        // Phase 2: Late language attachment (text sensory maturation on channels 512..1023, then Img_C -> Txt_C ONLY!)
        st.adapt_sensory_unsupervised(txt_train, pool, seed + 500, 6);
        for (int i = 0; i < n; ++i) {
            ip[i] = st.encode_sensory_kwta(iv[i].data());
            tp[i] = st.encode_sensory_kwta(tv[i].data());
        }

        auto run_phase2 = [&](LateNamingState& target_st, uint64_t p2_seed) {
            Rng rng2(p2_seed);
            for (int ep = 0; ep < 120; ++ep) {
                int rc = c_roles[ep % c_roles.size()];
                int ic = role_train_idx[rc][rng2.next_u32() % role_train_idx[rc].size()];
                int it = role_train_idx[rc][rng2.next_u32() % role_train_idx[rc].size()];
                for (int t = 0; t < 12; ++t) step_late(target_st, pool, &ip[ic], false, false, IdleMode::INTACT_IDLE, rng2);
                for (int t = 0; t < 6;  ++t) step_late(target_st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, rng2);
                for (int t = 0; t < 12; ++t) step_late(target_st, pool, &tp[it], false, false, IdleMode::INTACT_IDLE, rng2);
                for (int t = 0; t < 70; ++t) step_late(target_st, pool, nullptr, false, false, IdleMode::INTACT_IDLE, rng2);
            }
        };

        run_phase2(st, seed + 20000);
        LateResult r_no = evaluate_late_naming(st, l1, t1, ip, tp, pool);

        LateNamingState st_int = st, st_pas = st, st_shm = st;
        constexpr int IDLE_STEPS = 1200;
        uint64_t sw0 = st_int.sensory_writes;
        Rng ri1(seed + 30000), ri2(seed + 30000), ri3(seed + 30000);
        for (int t = 0; t < IDLE_STEPS; ++t) {
            step_late(st_int, pool, nullptr, false, true, IdleMode::INTACT_IDLE, ri1);
            step_late(st_pas, pool, nullptr, true, false, IdleMode::ELAPSED_PASSIVE, ri2);
            step_late(st_shm, pool, nullptr, false, true, IdleMode::SHAM_IDLE, ri3);
        }
        uint64_t idle_sw = st_int.sensory_writes - sw0;
        LateResult r_int = evaluate_late_naming(st_int, l1, t1, ip, tp, pool);
        LateResult r_pas = evaluate_late_naming(st_pas, l1, t1, ip, tp, pool);
        LateResult r_shm = evaluate_late_naming(st_shm, l1, t1, ip, tp, pool);

        // NO_PRELINGUISTIC_EXP: skips Phase 1 completely, only Phase 2 (Img_C -> Txt_C) + Idle
        LateNamingState st_nopre = st; st_nopre.zero_weights(); st_nopre.reset_fast_state();
        run_phase2(st_nopre, seed + 20000);
        for (int t = 0; t < IDLE_STEPS; ++t) step_late(st_nopre, pool, nullptr, false, true, IdleMode::INTACT_IDLE, ri1);
        LateResult r_nopre = evaluate_late_naming(st_nopre, l1, t1, ip, tp, pool);

        // WEIGHT_TRANSPLANT & FAST_STATE_ONLY
        LateNamingState st_wt = st_int; st_wt.reset_fast_state();
        LateResult r_wt = evaluate_late_naming(st_wt, l1, t1, ip, tp, pool);

        LateNamingState st_fo = st_int; st_fo.zero_weights();
        LateResult r_fo = evaluate_late_naming(st_fo, l1, t1, ip, tp, pool);

        // TEMPORALLY_SCRAMBLED Phase 1
        LateNamingState st_sc = st; st_sc.zero_weights(); st_sc.reset_fast_state();
        Rng rsc(seed + 40000);
        for (int ep = 0; ep < 240; ++ep) {
            int r1_ = rsc.next_u32() % 9, r2_ = rsc.next_u32() % 9;
            int i1 = role_train_idx[r1_][rsc.next_u32() % role_train_idx[r1_].size()];
            int i2 = role_train_idx[r2_][rsc.next_u32() % role_train_idx[r2_].size()];
            for (int t = 0; t < 12; ++t) step_late(st_sc, pool, &ip[i1], false, false, IdleMode::INTACT_IDLE, rsc);
            for (int t = 0; t < 6;  ++t) step_late(st_sc, pool, nullptr, false, false, IdleMode::INTACT_IDLE, rsc);
            for (int t = 0; t < 12; ++t) step_late(st_sc, pool, &ip[i2], false, false, IdleMode::INTACT_IDLE, rsc);
            for (int t = 0; t < 70; ++t) step_late(st_sc, pool, nullptr, false, false, IdleMode::INTACT_IDLE, rsc);
        }
        run_phase2(st_sc, seed + 20000);
        for (int t = 0; t < IDLE_STEPS; ++t) step_late(st_sc, pool, nullptr, false, true, IdleMode::INTACT_IDLE, rsc);
        LateResult r_sc = evaluate_late_naming(st_sc, l1, t1, ip, tp, pool);

        bool fin = r_no.finite_ok && r_int.finite_ok && r_pas.finite_ok && r_shm.finite_ok &&
                   r_nopre.finite_ok && r_wt.finite_ok && r_fo.finite_ok && r_sc.finite_ok && (idle_sw == 0);
        all_fin = all_fin && fin; sum_sw += idle_sw;

        std::array<LateResult, 8> rs = {r_no, r_int, r_pas, r_shm, r_nopre, r_wt, r_fo, r_sc};
        for (int k = 0; k < 8; ++k) { sum_c[k] += rs[k].imgC_to_txtC; sum_a[k] += rs[k].imgA_to_txtC; sum_m[k] += rs[k].margin_A_to_txtC; }

        std::cout << "Seed " << seed << " (sw=" << idle_sw << ",fin=" << fin << "): "
                  << "NO=" << std::fixed << std::setprecision(3) << r_no.imgA_to_txtC
                  << " INT=" << r_int.imgA_to_txtC << "(C->T=" << r_int.imgC_to_txtC << ")"
                  << " NOPRE=" << r_nopre.imgA_to_txtC << " WT=" << r_wt.imgA_to_txtC
                  << " FO=" << r_fo.imgA_to_txtC << " SCR=" << r_sc.imgA_to_txtC << "\n";

        json << "    {\"seed\": " << seed << ", \"idle_sw\": " << idle_sw << ", \"finite_audit\": " << (fin ? "true" : "false")
             << ", \"NO_IDLE\": " << r_no.imgA_to_txtC << ", \"INTACT_IDLE\": " << r_int.imgA_to_txtC
             << ", \"INTACT_C_to_T\": " << r_int.imgC_to_txtC << ", \"NO_PRELING\": " << r_nopre.imgA_to_txtC
             << ", \"WEIGHT_TRANSPLANT\": " << r_wt.imgA_to_txtC << ", \"FAST_STATE_ONLY\": " << r_fo.imgA_to_txtC
             << ", \"TEMPORALLY_SCRAMBLED\": " << r_sc.imgA_to_txtC << "}" << (s + 1 < n_seeds ? "," : "") << "\n";
    }

    const char* names[8] = {"NO_IDLE","INTACT_IDLE","ELAPSED_PASSIVE","SHAM_IDLE","NO_PRELINGUISTIC","WEIGHT_TRANSPLANT","FAST_STATE_ONLY","TEMPORALLY_SCRAMBLED"};
    std::cout << "\n=== Late Language Attachment Summary (n=" << n_seeds << ", 3-way chance=0.333, total_idle_sw=" << sum_sw << ") ===\n";
    json << "  ],\n  \"summary\": {\"total_idle_sw\": " << sum_sw << ", \"finite_audit\": " << (all_fin ? "true" : "false");
    for (int k = 0; k < 8; ++k) {
        std::cout << std::left << std::setw(22) << names[k]
                  << ": ImgC->TxtC=" << std::fixed << std::setprecision(3) << (sum_c[k] / n_seeds)
                  << "  ImgA'->TxtC'=" << (sum_a[k] / n_seeds)
                  << " (margin=" << std::showpos << std::setprecision(4) << (sum_m[k] / n_seeds) << std::noshowpos << ")\n";
        json << ", \"" << names[k] << "\": {\"C_to_T\": " << (sum_c[k] / n_seeds) << ", \"A_to_T\": " << (sum_a[k] / n_seeds) << "}";
    }
    json << "}\n}\n";
    std::ofstream ofs(out_json);
    ofs << json.str();
    return 0;
}
