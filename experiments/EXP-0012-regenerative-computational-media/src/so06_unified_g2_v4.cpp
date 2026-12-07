#include "so06_pool_g.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so06_unified_v3 {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform01_f() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float uniform_f(float lo, float hi) { return lo + (hi - lo) * uniform01_f(); }
    uint32_t randint(uint32_t n) { return static_cast<uint32_t>(next() % n); }
};

class PersistentPool {
public:
    explicit PersistentPool(uint32_t n_threads) : n_threads_(std::max(1u, n_threads)) {
        for (uint32_t t = 0; t < n_threads_; ++t) workers_.emplace_back([this, t]() { worker_loop(t); });
    }
    ~PersistentPool() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; gen_++; }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    template <typename Fn>
    void parallel_for(uint32_t n, Fn&& fn) {
        if (n_threads_ <= 1 || n < 512) { fn(0, n, 0); return; }
        std::function<void(uint32_t, uint32_t, uint32_t)> f = std::forward<Fn>(fn);
        { std::lock_guard<std::mutex> lk(mu_); fn_ = &f; n_ = n; remaining_ = n_threads_; gen_++; }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return remaining_ == 0; });
    }
private:
    void worker_loop(uint32_t tid) {
        uint64_t my_gen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
            if (stop_) return;
            my_gen = gen_;
            uint32_t lo = (n_ * tid) / n_threads_, hi = (n_ * (tid + 1)) / n_threads_;
            auto* f = fn_; lk.unlock();
            if (lo < hi) (*f)(lo, hi, tid);
            lk.lock();
            if (--remaining_ == 0) done_cv_.notify_one();
        }
    }
    uint32_t n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    uint32_t n_ = 0, remaining_ = 0;
    std::function<void(uint32_t, uint32_t, uint32_t)>* fn_ = nullptr;
};

struct UnifiedV3Config {
    uint32_t n_sa  = 2048;
    uint32_t w_pa  = 128;
    uint32_t h_pa  = 64;
    uint32_t n_pa  = 8192;

    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256;

    float sens_gain        = 1.85f;
    float w_init           = 0.001f;
    float w_max            = 0.25f;
    float w_max_cons       = 0.25f;
    float w_max_hebb       = 0.055f;
    float tag_th           = 0.025f;
    float k_cons           = 0.007f;
    float w_budget_fast    = 2.50f;
    float w_prot_leak_fast = 0.05f;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f;
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.22f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.14f;
    float eta_fast      = 2.00f;
    float eta_slow      = 0.15f;
    float ltd_rate      = 1.80f;
    float w_decay       = 0.00001f;

    float fire_th       = 0.16f;
    float intra_gain    = 0.70f;
    float rec_drive_gain= 0.96f;
    float g_inh         = 8.50f;
    float div_norm      = 0.65f;
    float fat_gain      = 0.40f;
    float fat_rate      = 0.06f;
    float fat_recov     = 0.015f;
    float fat_th        = 0.12f;

    float stp_u         = 0.14f;
    float stp_recov     = 0.012f;

    float kappa_pred    = 2.20f;

    float loc_exc_gain      = 1.15f;
    float endo_rebound_gain = 0.19f;
    float endo_noise_gain   = 0.15f;
    float h_recov           = 0.004f;
    float h_deplete         = 0.20f;
    float sham_endo_scale   = 7.50f;
};

enum class RestMode { INTACT_ENDO = 0, ELAPSED_PASSIVE, SHAM_IDLE, FREEZE_PLAST };

struct UnifiedV3State {
    static constexpr int K = 9; // 0:A, 1:B, 2:C, 3:X0, 4:X1, 5..8:NoisyTV/Foils
    UnifiedV3Config cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t rest_sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> pa_silence_mask;

    std::vector<uint32_t> pa_sa_src, pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_fast, pa_rec_w_cons;

    double last_mean_err = 0.0;
    bool last_sens_active = false;

    float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa), y = static_cast<float>(i / cfg.w_pa);
        float dx = std::abs(x - cx); if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::abs(y - cy); if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const UnifiedV3Config& c, const so06::PoolGConfig& pg_cfg, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0; sensory_writes = 0; rest_sensory_writes = 0;
        last_mean_err = 0.0; last_sens_active = false;

        uint32_t blk = c.n_sa / K;
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            for (uint32_t i = p * blk; i < std::min(c.n_sa, (p + 1) * blk); ++i) pat_masks[p][i] = 1.0f;
        }
        std::array<float, K> cx{}, cy{};
        for (int p = 0; p < K; ++p) {
            cx[p] = std::fmod((p % 3) * (c.w_pa / 3.0f) + (c.w_pa / 6.0f) + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((p / 3) * (c.h_pa / 3.0f) + (c.h_pa / 6.0f) + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n = sa_a;
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_h.resize(c.n_pa); pa_chaos.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_h[i] = rng.uniform_f(0.1f, 0.9f);
            pa_chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
        }
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
        pa_silence_mask.assign(c.n_pa, 0);

        pa_jit.resize(c.n_pa); pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a); pa_rec_w.resize(c.n_pa * c.k_rec_a);
        pa_rec_w_fast.resize(c.n_pa * c.k_rec_a); pa_rec_w_cons.assign(c.n_pa * c.k_rec_a, 0.0f);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0; float best_d2 = 1e9f;
            for (int p = 0; p < K; ++p) { float d2 = torus_dist2(i, cx[p], cy[p]); if (d2 < best_d2) { best_d2 = d2; best_p = p; } }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                pa_sa_src[i * c.k_sa_to_a + k] = (rng.uniform01_f() < 0.70f) ? (best_p * blk + rng.randint(blk)) : rng.randint(c.n_sa);
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa); if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[i * c.k_rec_a + k] = j;
                float w0 = c.w_init * rng.uniform_f(0.7f, 1.3f);
                pa_rec_w_fast[i * c.k_rec_a + k] = w0; pa_rec_w[i * c.k_rec_a + k] = w0;
            }
        }

        std::vector<std::array<float, K>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (int p = 0; p < K; ++p) {
                float s = 0.0f; for (uint32_t k = 0; k < c.k_sa_to_a; ++k) s += pat_masks[p][pa_sa_src[i * c.k_sa_to_a + k]];
                proj[i][p] = s / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1;
        uint32_t ens_cap = (c.n_pa * 768) / 8192;
        for (int p = 0; p < K; ++p) {
            std::vector<std::pair<float, uint32_t>> sc; sc.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx = 0.0f; for (int q = 0; q < K; ++q) if (q != p) mx = std::max(mx, proj[i][q]);
                sc.push_back({proj[i][p] - 0.85f * mx, i});
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < sc.size() && ens[p].size() < ens_cap; ++idx) {
                if (node_owner[sc[idx].second] == -1) { node_owner[sc[idx].second] = p; ens[p].push_back(sc[idx].second); }
            }
        }
        pg.init(pg_cfg, rng, 4); // 0:Fam(X0->X1), 1:Premise(BC then AB), 2:NoisyTV, 3:Rest
    }

    void zero_fast_slow() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f); std::fill(sa_a_n.begin(), sa_a_n.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f); std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f); std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
        pg.zero_state();
        last_mean_err = 0.0; last_sens_active = false;
    }

    bool step_mask(PersistentPool& pool, const std::vector<float>* custom_mask, float sens_weight,
                   RestMode rm, bool enable_endo, bool is_rest_phase = false) {
        const auto& c = cfg;
        const bool has_sens = (custom_mask != nullptr && sens_weight != 0.0f);
        if (has_sens) {
            sensory_writes++;
            if (is_rest_phase) rest_sensory_writes++;
        }

        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * (*custom_mask)[i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
        }
        last_sens_active = (sa_sum_all / c.n_sa) > 0.02;

        const bool cut_endo = (rm == RestMode::ELAPSED_PASSIVE || !enable_endo);
        const bool cut_inter = (rm == RestMode::SHAM_IDLE && is_rest_phase);
        const bool freeze_plast = (rm == RestMode::FREEZE_PLAST || (rm == RestMode::ELAPSED_PASSIVE && is_rest_phase));
        const bool has_mask = (pa_silence_mask.size() == c.n_pa);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float mean_pa = static_cast<float>(mean_a_sum / c.n_pa);
        const float global_inh = c.g_inh * mean_pa;
        // Calm-Rest homeostasis: suppresses rebound nucleation until post-stimulus tail settles & caps burst duty cycle
        const float calm_gate = std::clamp(1.0f - (mean_pa - 0.024f) / 0.018f, 0.0f, 1.0f);

        std::atomic<bool> ok{true};
        std::vector<double> err_acc(16, 0.0);
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double local_err = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i];
                float sa_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sa_sum += sa_a[pa_sa_src[s_base + k]];
                float coinc = c.sens_gain * std::max(0.0f, (sa_sum / c.k_sa_to_a) - 0.18f);

                float rec_drive = 0.0f, intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                if (!cut_inter) {
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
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
                {
                    int x0 = static_cast<int>(i % c.w_pa), y0 = static_cast<int>(i / c.w_pa);
                    for (int dy = -2; dy <= 2; ++dy) {
                        int y = (y0 + dy + static_cast<int>(c.h_pa)) % static_cast<int>(c.h_pa);
                        uint32_t row = static_cast<uint32_t>(y) * c.w_pa;
                        for (int dx = -2; dx <= 2; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            int x = (x0 + dx + static_cast<int>(c.w_pa)) % static_cast<int>(c.w_pa);
                            uint32_t nb = row + static_cast<uint32_t>(x);
                            loc_exc += kKern[dy + 2][dx + 2] * pa_xstp[nb] * pa_a[nb];
                            if (std::abs(dx) + std::abs(dy) == 1) h_nbr_sum += pa_h[nb];
                        }
                    }
                    loc_exc = c.loc_exc_gain * (loc_exc / kKernSum);
                }
                float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

                float endo_in = 0.0f;
                uint32_t cs = pa_chaos[i];
                cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
                pa_chaos[i] = cs;
                float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;
                if (!cut_endo && !has_sens) {
                    float sc = (rm == RestMode::SHAM_IDLE && is_rest_phase) ? c.sham_endo_scale : 1.0f;
                    endo_in = calm_gate * sc * std::pow(h_loc, 6.0f) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float drive = jit * (coinc + endo_in + loc_exc + pred - global_inh - c.fat_gain * fat_q * fat_q);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (has_mask && pa_silence_mask[i] != 0) un = 0.0f;
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float hn = std::clamp(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);
                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float wf_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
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
                        if (wf > c.tag_th) {
                            float dcons = c.k_cons * (wf - c.tag_th) * std::max(0.0f, c.w_max_cons - wc);
                            wc = std::clamp(wc + dcons, 0.0f, c.w_max_cons);
                            wf = std::max(0.0f, wf - dcons);
                        }
                        if (!std::isfinite(wf) || !std::isfinite(wc)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w_fast[e] = wf; pa_rec_w_cons[e] = wc; wf_sum += wf;
                    }
                    if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
                        float prot_f = 0.0f, soft_f = 0.0f;
                        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                            uint32_t e = r_base + k;
                            float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                            prot_f += pa_rec_w_fast[e] * (1.0f - sf); soft_f += pa_rec_w_fast[e] * sf;
                        }
                        if (prot_f < c.w_budget_fast && soft_f > 1e-6f) {
                            float sc_soft = (c.w_budget_fast - prot_f) / soft_f;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                                uint32_t e = r_base + k;
                                float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                                pa_rec_w_fast[e] *= ((1.0f - sf) + sc_soft * sf);
                            }
                        } else {
                            float sc = c.w_budget_fast / wf_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) pa_rec_w_fast[r_base + k] *= sc;
                        }
                    }
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        pa_rec_w[e] = std::clamp(pa_rec_w_cons[e] + pa_rec_w_fast[e], 0.0f, c.w_max);
                    }
                }
            }
            err_acc[tid % 16] += local_err;
        });

        double err_sum = 0.0; for (double v : err_acc) err_sum += v;
        last_mean_err = err_sum / c.n_pa;

        sa_a.swap(sa_a_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    double ens_act(int p) const {
        double s = 0.0; for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == src_p) { s += pa_rec_w[r_base + k]; cnt++; }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }

    void lesion_direct_edges(int src_p, int dst_p) {
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == src_p) pa_rec_w[r_base + k] = 0.0f;
            }
        }
    }
};

struct SeparatedWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    std::vector<float> tv_x, tv_y;
    bool bc_phase = false;
    void init(uint32_t n_sa, Rng& wr) { tv_x.assign(n_sa, 0.0f); tv_y.assign(n_sa, 0.0f); resample_tv(n_sa, wr); }
    void resample_tv(uint32_t n_sa, Rng& wr) {
        std::fill(tv_x.begin(), tv_x.end(), 0.0f); std::fill(tv_y.begin(), tv_y.end(), 0.0f);
        uint32_t blk = n_sa / UnifiedV3State::K;
        uint32_t bx = 5 + wr.randint(4), by = 5 + wr.randint(4);
        for (uint32_t k = 0; k < blk; ++k) { tv_x[bx * blk + k] = 1.0f; tv_y[by * blk + k] = 1.0f; }
    }
    const std::vector<float>* step(const UnifiedV3State& st, int port, Rng& wr) {
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 36;
        if (port == 2 && ph == 0) resample_tv(st.cfg.n_sa, wr);
        if (ph < 10) {
            if (port == 0) return &st.pat_masks[3];
            if (port == 1) return bc_phase ? &st.pat_masks[1] : &st.pat_masks[0];
            return &tv_x;
        }
        if (ph >= 14 && ph < 24) {
            if (port == 0) return &st.pat_masks[4];
            if (port == 1) return bc_phase ? &st.pat_masks[2] : &st.pat_masks[1];
            return &tv_y;
        }
        return nullptr;
    }
};

enum class UnifiedPol { ENDO_PG, UNIFORM_RANDOM, ARGMAX_NOVELTY };

struct UnifiedResult {
    std::string arm;
    std::array<double, 4> p1_frac{0, 0, 0, 0}, p2_frac{0, 0, 0, 0};
    double one_hop = 0, trans_intact = 0, early_trans = 0, cut_b = 0, les_ac = 0;
    double w_ab = 0, w_bc = 0, w_ac = 0, w_foil = 0;
    uint64_t rest_sw = 0;
    double rest_pa = 0.0;
};

UnifiedResult run_unified(PersistentPool& pool, uint64_t seed, const std::string& name,
                          UnifiedPol pol, RestMode rm) {
    const int T_P1 = 2500, T_P2 = 5000, T_TOTAL = T_P1 + T_P2;
    UnifiedV3Config cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 18.0f;
    pg_cfg.I_rest = 0.22f;
    pg_cfg.w_hab = 0.65f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 3.00f;
    UnifiedV3State st;
    st.init(cfg, pg_cfg, seed);

    Rng wr(seed ^ 0x9988776655443322ULL);
    SeparatedWorld world; world.init(cfg.n_sa, wr);
    for (int t = 0; t < 540; ++t) {
        const auto* m = world.step(st, 0, wr);
        st.step_mask(pool, m, m ? 1.0f : 0.0f, RestMode::INTACT_ENDO, false, false);
    }
    st.zero_fast_slow();
    st.sensory_writes = 0; st.rest_sensory_writes = 0;

    Rng ar(seed ^ 0x123456789abcdef0ULL);
    std::array<int, 4> c1{0, 0, 0, 0}, c2{0, 0, 0, 0};
    std::array<double, 3> ext_ef{0.4, 0.4, 0.4};
    int ext_port = 0;
    double rest_pa_sum = 0.0;
    int rest_cnt = 0;

    for (int t = 0; t < T_TOTAL; ++t) {
        if (t == T_P1) world.bc_phase = true;

        int chosen = 3;
        if (pol == UnifiedPol::ENDO_PG) {
            chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
        } else if (pol == UnifiedPol::UNIFORM_RANDOM) {
            if (t % 72 == 0) ext_port = static_cast<int>(ar.randint(4));
            chosen = ext_port;
        } else {
            if (t % 72 == 0) {
                if (t < 3 * 72) ext_port = t / 72;
                else {
                    ext_port = 0;
                    for (int p = 1; p < 3; ++p) if (ext_ef[p] > ext_ef[ext_port]) ext_port = p;
                }
            }
            chosen = ext_port;
        }

        const bool is_rest = (chosen == 3);
        const auto* m = is_rest ? nullptr : world.step(st, chosen, wr);
        st.step_mask(pool, m, m ? 1.0f : 0.0f, rm, is_rest, is_rest);

        if (pol == UnifiedPol::ARGMAX_NOVELTY && !is_rest && st.last_sens_active) {
            double nu = std::clamp(st.last_mean_err * pg_cfg.nu_scale, 0.0, 1.0);
            ext_ef[chosen] = 0.955 * ext_ef[chosen] + 0.045 * nu;
        }
        if (t < T_P1) c1[chosen]++; else c2[chosen]++;
        if (is_rest) {
            double s = 0.0; for (uint32_t i = 0; i < cfg.n_pa; ++i) s += st.pa_a[i];
            rest_pa_sum += s / cfg.n_pa;
            rest_cnt++;
        }
    }

    UnifiedResult res;
    res.arm = name;
    for (int p = 0; p < 4; ++p) {
        res.p1_frac[p] = static_cast<double>(c1[p]) / T_P1;
        res.p2_frac[p] = static_cast<double>(c2[p]) / T_P2;
    }
    res.rest_sw = st.rest_sensory_writes;
    res.rest_pa = (rest_cnt > 0) ? (rest_pa_sum / rest_cnt) : 0.0;
    res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2); res.w_ac = st.mean_w(0, 2);
    double wf = 0.0; for (int f : {5, 6, 7, 8}) wf += st.mean_w(0, f);
    res.w_foil = wf / 4.0;

    auto probe_pair = [&](const UnifiedV3State& base_st, int cue_p, int tgt_p, bool cut_b, uint32_t t_end = 40) -> double {
        UnifiedV3State cur = base_st;
        cur.zero_fast_slow();
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        UnifiedV3State sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < t_end; ++t) {
            const auto* m = (t < 12) ? &cur.pat_masks[cue_p] : nullptr;
            sp.step_mask(pool, m, (m ? 1.0f : 0.0f), RestMode::FREEZE_PLAST, false, false);
            snp.step_mask(pool, nullptr, 0.0f, RestMode::FREEZE_PLAST, false, false);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double f_int = 0.0, f_cb = 0.0, f_early = 0.0;
    for (int f : {5, 6, 7, 8}) {
        f_int += probe_pair(st, 0, f, false, 40);
        f_cb += probe_pair(st, 0, f, true, 40);
        f_early += probe_pair(st, 0, f, false, 15);
    }
    f_int /= 4.0; f_cb /= 4.0; f_early /= 4.0;

    res.one_hop = probe_pair(st, 0, 1, false) - f_int;
    res.trans_intact = probe_pair(st, 0, 2, false) - f_int;
    res.early_trans = probe_pair(st, 0, 2, false, 15) - f_early;
    res.cut_b = probe_pair(st, 0, 2, true) - f_cb;

    UnifiedV3State st_les = st;
    st_les.lesion_direct_edges(0, 2);
    res.les_ac = probe_pair(st_les, 0, 2, true) - f_cb;
    return res;
}

} // namespace so06_unified_v3

int main() {
    using namespace so06_unified_v3;
    std::filesystem::create_directories("/tmp/so06_initiative");
    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(8);
    const std::array<uint64_t, 4> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};

    std::printf("=== SO-06 Unified G2 v3 (Temporally Separated BC->AB, N=8192, T=2500+4000, seeds 6001..6004) ===\n");
    struct Arm { std::string name; UnifiedPol pol; RestMode rm; };
    std::vector<Arm> arms = {
        {"INTACT_UNIFIED",  UnifiedPol::ENDO_PG,        RestMode::INTACT_ENDO},
        {"NO_IDLE_PASSIVE", UnifiedPol::ENDO_PG,        RestMode::ELAPSED_PASSIVE},
        {"SHAM_IDLE",       UnifiedPol::ENDO_PG,        RestMode::SHAM_IDLE},
        {"UNIFORM_RANDOM",  UnifiedPol::UNIFORM_RANDOM, RestMode::INTACT_ENDO},
        {"ARGMAX_NOVELTY",  UnifiedPol::ARGMAX_NOVELTY, RestMode::INTACT_ENDO}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"N_pa\": 8192,\n  \"arms\": [\n";
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        std::array<double, 4> mp1{0,0,0,0}, mp2{0,0,0,0};
        double m1=0, mt=0, me=0, mcb=0, mles=0, mab=0, mbc=0, mac=0, mf_w=0, mrpa=0;
        uint64_t msw = 0;
        for (uint64_t seed : seeds) {
            auto r = run_unified(pool, seed, a.name, a.pol, a.rm);
            for (int p = 0; p < 4; ++p) { mp1[p] += r.p1_frac[p]; mp2[p] += r.p2_frac[p]; }
            m1 += r.one_hop; mt += r.trans_intact; me += r.early_trans; mcb += r.cut_b; mles += r.les_ac;
            mab += r.w_ab; mbc += r.w_bc; mac += r.w_ac; mf_w += r.w_foil; mrpa += r.rest_pa; msw += r.rest_sw;
            std::printf("  seed=%llu %-15s | P1[%.2f %.2f %.2f %.2f] P2[%.2f %.2f %.2f %.2f] | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f | wAC=%.4f wF=%.4f rest_sw=%llu\n",
                (unsigned long long)seed, a.name.c_str(),
                r.p1_frac[0], r.p1_frac[1], r.p1_frac[2], r.p1_frac[3],
                r.p2_frac[0], r.p2_frac[1], r.p2_frac[2], r.p2_frac[3],
                r.one_hop, r.trans_intact, r.cut_b, r.les_ac, r.w_ac, r.w_foil, (unsigned long long)r.rest_sw);
            std::fflush(stdout);
        }
        for (int p = 0; p < 4; ++p) { mp1[p] /= 4.0; mp2[p] /= 4.0; }
        m1/=4; mt/=4; me/=4; mcb/=4; mles/=4; mab/=4; mbc/=4; mac/=4; mf_w/=4; mrpa/=4;
        std::printf("  MEAN %-15s | P1[%.2f %.2f %.2f %.2f] P2[%.2f %.2f %.2f %.2f] | 1hop=%.4f trans=%.4f early=%.4f cutB=%.4f lesAC=%.4f | wAB=%.4f wBC=%.4f wAC=%.4f wF=%.4f | rest_pa=%.4f rest_sw=%llu\n",
            a.name.c_str(), mp1[0], mp1[1], mp1[2], mp1[3], mp2[0], mp2[1], mp2[2], mp2[3],
            m1, mt, me, mcb, mles, mab, mbc, mac, mf_w, mrpa, (unsigned long long)msw);
        js << "    {\"arm\": \"" << a.name << "\", \"p1\": [" << mp1[0] << "," << mp1[1] << "," << mp1[2] << "," << mp1[3] << "],"
           << " \"p2\": [" << mp2[0] << "," << mp2[1] << "," << mp2[2] << "," << mp2[3] << "],"
           << " \"one_hop\": " << m1 << ", \"trans_intact\": " << mt << ", \"early_trans\": " << me
           << ", \"cut_b\": " << mcb << ", \"les_ac\": " << mles << ", \"w_ab\": " << mab << ", \"w_bc\": " << mbc
           << ", \"w_ac\": " << mac << ", \"w_foil\": " << mf_w << ", \"rest_pa\": " << mrpa << ", \"rest_sw\": " << msw << "}"
           << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::ofstream ofs("/tmp/so06_initiative/so06_unified_g2_v3.json");
    ofs << js.str();
    std::printf("Done in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
