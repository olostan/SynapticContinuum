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
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so06 {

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
        for (uint32_t t = 0; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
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
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &f; n_ = n; remaining_ = n_threads_; gen_++;
        }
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
            uint32_t lo = (n_ * tid) / n_threads_;
            uint32_t hi = (n_ * (tid + 1)) / n_threads_;
            auto* f = fn_;
            lk.unlock();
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

struct EndoConfig {
    // Sensory-associative sheet Pool_A (128x128 = 16384 or 64x64 = 4096)
    uint32_t n_sa      = 4096;
    uint32_t n_pa      = 16384;
    uint32_t w_pa      = 128;
    uint32_t h_pa      = 128;
    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 128;

    float sens_gain     = 1.85f;
    float w_init        = 0.001f;
    float w_max         = 0.25f;
    float w_max_hebb    = 0.055f;
    float w_prot_th     = 0.025f;
    float w_prot_leak   = 0.02f;
    float w_budget      = 3.20f;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f;
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.10f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.06f;
    float eta_fast      = 0.70f;
    float eta_slow      = 0.35f;
    float w_decay       = 0.00001f;

    float fire_th       = 0.16f;
    float intra_gain    = 0.70f;
    float rec_drive_gain= 0.96f;
    float g_inh         = 8.50f;
    float div_norm      = 0.65f;
    float fat_gain      = 0.55f;
    float fat_rate      = 0.06f;
    float fat_recov     = 0.015f;
    float fat_th        = 0.12f;

    float stp_u         = 0.14f;
    float stp_recov     = 0.012f;

    float kappa_pred    = 2.20f;
    float g_nu          = 0.12f;
    float a_nu          = 0.45f;

    // Substrate-embedded Gating Sheet Pool_G: symmetric competing sub-populations (0..n_sens-1 sensory, n_sens = rest)
    uint32_t n_g_per_pop = 64;
    float g_nu_scale     = 15.0f;   // maps Pool_A mean_err [0.01..0.05] into [0.15..0.75]
    float g_alpha_fast   = 0.025f;  // ~40-step local trace when active
    float g_alpha_slow   = 0.0040f; // ~250-step local trace when active
    float g_lp_deadzone  = 0.015f;
    float g_eta_hab      = 0.0075f; // builds when active & unreduced error
    float g_hab_lp_supp  = 18.0f;   // LP strongly suppresses habituation
    float g_dishab_gain  = 2.00f;   // upward surprise against slow trace dishabituates newly changed ports
    float g_gamma_hab    = 0.00025f;// slow recovery when silent
    float g_hab_cap      = 1.0f;

    float g_eta_fat      = 0.0018f; // firing fatigue creates endogenous dwell time (~60-150 steps)
    float g_gamma_fat    = 0.010f;  // recovery when silent

    float g_I_base       = 0.16f;
    float g_I_rest       = 0.22f;   // Rest baseline (disinhibited when sensory ports are quiet)
    float g_w_self       = 0.40f;   // Hysteresis / dwell stability
    float g_w_lp         = 3.20f;   // Curiosity / learning progress drive
    float g_w_nov        = 0.65f;   // Novelty drive
    float g_w_hab        = 0.65f;   // Habituation suppression
    float g_w_fat        = 0.32f;   // Fatigue -> endogenous switching / rest
    float g_w_lat        = 0.50f;   // Winner-take-all lateral inhibition
    float g_noise        = 0.016f;
    float g_act_th       = 0.18f;
};

struct EndoState {
    static constexpr int K_PAT = 10; // 0,1: P0; 2,3: P1; 4..7: NoisyTV; 8,9: P3 (novel mid-life)
    int n_ports = 4;                 // 4 (3 sens + rest) or 5 (4 sens + rest)
    EndoConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K_PAT> pat_masks;
    std::array<std::vector<uint32_t>, K_PAT> ens;
    std::vector<int> node_owner;

    // Pool_A state
    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_nu_nov;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_nu_nov_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_sa_src, pa_rec_src;
    std::vector<float> pa_rec_w;

    // Pool_G state
    std::vector<float> g_a, g_exp_f, g_sum_f, g_exp_s, g_sum_s, g_hab, g_fat, g_jit;
    std::vector<float> g_mean_a;

    double last_mean_err = 0.0;
    bool last_sens_active = false;

    inline float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa);
        float y = static_cast<float>(i / cfg.w_pa);
        float dx = std::fabs(x - cx);
        if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::fabs(y - cy);
        if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const EndoConfig& c, uint64_t seed, int num_ports = 4) {
        cfg = c;
        n_ports = num_ports;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;
        last_mean_err = 0.0;
        last_sens_active = false;

        uint32_t blk = c.n_sa / K_PAT;
        for (int p = 0; p < K_PAT; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
        }

        std::array<float, K_PAT> cx{}, cy{};
        for (int p = 0; p < K_PAT; ++p) {
            cx[p] = rng.uniform_f(0.0f, static_cast<float>(c.w_pa));
            cy[p] = rng.uniform_f(0.0f, static_cast<float>(c.h_pa));
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n.assign(c.n_sa, 0.0f);
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f); pa_nu_nov.assign(c.n_pa, 0.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow;
        pa_xstp_n = pa_xstp; pa_nu_nov_n = pa_nu_nov;

        pa_jit.resize(c.n_pa);
        pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a);
        pa_rec_w.resize(c.n_pa * c.k_rec_a);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0;
            float best_d2 = 1e9f;
            for (int p = 0; p < K_PAT; ++p) {
                float d2 = torus_dist2(i, cx[p], cy[p]);
                if (d2 < best_d2) { best_d2 = d2; best_p = p; }
            }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                if (rng.uniform01_f() < 0.70f) {
                    uint32_t lo = static_cast<uint32_t>(best_p) * blk;
                    pa_sa_src[i * c.k_sa_to_a + k] = lo + rng.randint(blk);
                } else {
                    pa_sa_src[i * c.k_sa_to_a + k] = rng.randint(c.n_sa);
                }
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[i * c.k_rec_a + k] = j;
                pa_rec_w[i * c.k_rec_a + k] = c.w_init * rng.uniform_f(0.7f, 1.3f);
            }
        }

        std::vector<std::array<float, K_PAT>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            uint32_t s_base = i * c.k_sa_to_a;
            for (int p = 0; p < K_PAT; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sum += pat_masks[p][pa_sa_src[s_base + k]];
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        uint32_t ens_cap = c.n_pa / 14;
        for (int p = 0; p < K_PAT; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx_o = 0.0f;
                for (int q = 0; q < K_PAT; ++q) if (q != p) mx_o = std::max(mx_o, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_o, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < ens_cap; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }

        uint32_t ng = static_cast<uint32_t>(n_ports) * c.n_g_per_pop;
        g_a.assign(ng, 0.0f);
        g_exp_f.assign(ng, 0.0f);
        g_sum_f.assign(ng, 0.0f);
        g_exp_s.assign(ng, 0.0f);
        g_sum_s.assign(ng, 0.0f);
        g_hab.assign(ng, 0.0f);
        g_fat.assign(ng, 0.0f);
        g_jit.resize(ng);
        for (uint32_t i = 0; i < ng; ++i) g_jit[i] = rng.uniform_f(0.95f, 1.05f);
        g_mean_a.assign(n_ports, 0.0f);
    }

    void zero_fast_slow_state() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f);
        std::fill(sa_a_n.begin(), sa_a_n.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f);
        std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
        std::fill(pa_nu_nov.begin(), pa_nu_nov.end(), 0.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow;
        pa_xstp_n = pa_xstp; pa_nu_nov_n = pa_nu_nov;

        std::fill(g_a.begin(), g_a.end(), 0.0f);
        std::fill(g_exp_f.begin(), g_exp_f.end(), 0.0f);
        std::fill(g_sum_f.begin(), g_sum_f.end(), 0.0f);
        std::fill(g_exp_s.begin(), g_exp_s.end(), 0.0f);
        std::fill(g_sum_s.begin(), g_sum_s.end(), 0.0f);
        std::fill(g_hab.begin(), g_hab.end(), 0.0f);
        std::fill(g_fat.begin(), g_fat.end(), 0.0f);
        std::fill(g_mean_a.begin(), g_mean_a.end(), 0.0f);
        last_mean_err = 0.0;
        last_sens_active = false;
    }

    void copy_fast_slow_state_from(const EndoState& src) {
        sa_a = src.sa_a; sa_a_n = src.sa_a_n;
        pa_a = src.pa_a; pa_q = src.pa_q;
        pa_efast = src.pa_efast; pa_eslow = src.pa_eslow;
        pa_xstp = src.pa_xstp; pa_nu_nov = src.pa_nu_nov;
        pa_a_n = src.pa_a_n; pa_q_n = src.pa_q_n;
        pa_efast_n = src.pa_efast_n; pa_eslow_n = src.pa_eslow_n;
        pa_xstp_n = src.pa_xstp_n; pa_nu_nov_n = src.pa_nu_nov_n;
        g_a = src.g_a; g_exp_f = src.g_exp_f; g_sum_f = src.g_sum_f;
        g_exp_s = src.g_exp_s; g_sum_s = src.g_sum_s;
        g_hab = src.g_hab; g_fat = src.g_fat;
        g_mean_a = src.g_mean_a;
        last_mean_err = src.last_mean_err;
        last_sens_active = src.last_sens_active;
    }

    bool step_pool_a(PersistentPool& pool, const std::vector<float>* custom_mask, float sens_weight, bool freeze_plast) {
        const auto& c = cfg;
        const bool has_sens = (custom_mask != nullptr && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * (*custom_mask)[i]) : 0.0f;
            float v = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_a_n[i] = v;
            sa_sum_all += sa_a[i];
        }
        last_sens_active = (sa_sum_all / c.n_sa) > 0.02;

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float global_inh = c.g_inh * static_cast<float>(mean_a_sum / c.n_pa);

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
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    uint32_t e = r_base + k;
                    uint32_t j = pa_rec_src[e];
                    float w = pa_rec_w[e];
                    rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                    intra_a   += w * (pa_xstp[j] * pa_a[j]);
                }

                float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
                float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
                float nu_n = std::clamp((1.0f - c.g_nu) * pa_nu_nov[i] + c.a_nu * delta_nov, 0.0f, 1.0f);
                local_err += delta_nov;

                float u = pa_a[i], fat_q = pa_q[i];
                float fat_term = c.fat_gain * fat_q * fat_q;
                float drive = jit * (coinc + pred - global_inh - fat_term);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                pa_a_n[i] = un; pa_q_n[i] = qn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;
                pa_nu_nov_n[i] = nu_n;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float prot_sum = 0.0f, soft_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        float dw = -c.w_decay * (w - c.w_init);
                        if (post_exc > 0.0f) {
                            if (pa_a[j] >= c.pre_quiet_th) {
                                float pre_co = std::max(0.0f, pa_a[j] - c.pre_quiet_th);
                                dw += c.eta_hebb * pre_co * post_exc * std::max(0.0f, c.w_max_hebb - w);
                            } else {
                                float ef = pa_efast[j];
                                float es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                                if (ef > 0.02f) dw += c.eta_fast * ef * post_exc * (c.w_max - w);
                                if (es > 0.0f)  dw += c.eta_slow * es * post_exc * (c.w_max - w);
                            }
                        }
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        if (!std::isfinite(w)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w[e] = w;
                        float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                        prot_sum += w * (1.0f - sf);
                        soft_sum += w * sf;
                    }
                    float w_sum = prot_sum + soft_sum;
                    if (w_sum > c.w_budget) {
                        if (prot_sum < c.w_budget && soft_sum > 1e-6f) {
                            float sc_soft = (c.w_budget - prot_sum) / soft_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                                float w = pa_rec_w[r_base + k];
                                float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                                pa_rec_w[r_base + k] = w * ((1.0f - sf) + sc_soft * sf);
                            }
                        } else {
                            float sc = c.w_budget / w_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) pa_rec_w[r_base + k] *= sc;
                        }
                    }
                }
            }
            err_acc[tid % 16] += local_err;
        });

        double err_sum = 0.0;
        for (double v : err_acc) err_sum += v;
        last_mean_err = err_sum / c.n_pa;

        sa_a.swap(sa_a_n);
        pa_a.swap(pa_a_n); pa_q.swap(pa_q_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n);
        pa_xstp.swap(pa_xstp_n); pa_nu_nov.swap(pa_nu_nov_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    int step_pool_g(Rng& rng, bool allow_rest = true) {
        const auto& c = cfg;
        const int rest_idx = n_ports - 1;
        float nu_obs = std::clamp(static_cast<float>(last_mean_err) * c.g_nu_scale, 0.0f, 1.0f);

        float sum_sens = 0.0f;
        for (int p = 0; p < rest_idx; ++p) sum_sens += g_mean_a[p];

        std::vector<float> new_means(n_ports, 0.0f);
        for (int p = 0; p < n_ports; ++p) {
            if (p == rest_idx && !allow_rest) {
                for (uint32_t m = 0; m < c.n_g_per_pop; ++m) g_a[p * c.n_g_per_pop + m] = 0.0f;
                continue;
            }
            float lat = (p < rest_idx) ? (sum_sens - g_mean_a[p]) : sum_sens;
            float self_exc = (p < rest_idx) ? (c.g_w_self * g_mean_a[p]) : 0.0f;
            float m_sum = 0.0f;
            for (uint32_t m = 0; m < c.n_g_per_pop; ++m) {
                uint32_t idx = static_cast<uint32_t>(p) * c.n_g_per_pop + m;
                float g = g_a[idx];
                float noise = rng.uniform_f(-c.g_noise, c.g_noise);
                float drive = 0.0f;
                if (p < rest_idx) {
                    // Activity-gated local bias-corrected error traces
                    float wf = g * c.g_alpha_fast;
                    float ws = g * c.g_alpha_slow;
                    g_exp_f[idx] = std::clamp((1.0f - wf) * g_exp_f[idx] + wf, 0.0f, 1.0f);
                    g_sum_f[idx] = std::clamp((1.0f - wf) * g_sum_f[idx] + wf * nu_obs, 0.0f, 1.0f);
                    g_exp_s[idx] = std::clamp((1.0f - ws) * g_exp_s[idx] + ws, 0.0f, 1.0f);
                    g_sum_s[idx] = std::clamp((1.0f - ws) * g_sum_s[idx] + ws * nu_obs, 0.0f, 1.0f);

                    float ef = (g_exp_f[idx] > 1e-4f) ? (g_sum_f[idx] / g_exp_f[idx]) : 0.35f;
                    float es = (g_exp_s[idx] > 1e-4f) ? (g_sum_s[idx] / g_exp_s[idx]) : 0.35f;
                    float lp_gate = std::clamp((g_exp_f[idx] - 0.15f) / 0.15f, 0.0f, 1.0f);
                    float lp = lp_gate * std::max(0.0f, es - ef - c.g_lp_deadzone);

                    // Upward surprise (ef rising above slow baseline es) dishabituates newly changed ports
                    float up_surp = lp_gate * g * std::max(0.0f, ef - es - 0.10f);
                    float hab_cur = g_hab[idx];
                    if (up_surp > 0.0f) {
                        hab_cur *= std::max(0.20f, 1.0f - c.g_dishab_gain * up_surp);
                    }

                    float suppress = std::min(1.0f, c.g_hab_lp_supp * lp + 10.0f * up_surp);
                    float hab = hab_cur + g * c.g_eta_hab * (1.0f - suppress) * (0.15f + nu_obs)
                                        - (1.0f - g) * c.g_gamma_hab * hab_cur;
                    g_hab[idx] = std::clamp(hab, 0.0f, c.g_hab_cap);

                    float fat = g_fat[idx] + g * c.g_eta_fat * (1.0f - g_fat[idx])
                                           - (1.0f - g) * c.g_gamma_fat * g_fat[idx];
                    g_fat[idx] = std::clamp(fat, 0.0f, 1.0f);

                    drive = c.g_I_base * g_jit[idx] + self_exc + c.g_w_lp * lp + c.g_w_nov * ef
                          - c.g_w_hab * g_hab[idx] - c.g_w_fat * g_fat[idx] - c.g_w_lat * lat + noise;
                } else {
                    drive = c.g_I_rest * g_jit[idx] + self_exc - c.g_w_lat * lat + noise;
                }
                float fire = (drive > 0.0f) ? std::tanh(2.4f * drive) : 0.0f;
                float gn = std::clamp(0.75f * g + 0.25f * fire, 0.0f, 1.0f);
                g_a[idx] = gn;
                m_sum += gn;
            }
            new_means[p] = m_sum / c.n_g_per_pop;
        }
        g_mean_a = new_means;

        int best = rest_idx;
        float best_v = c.g_act_th;
        for (int p = 0; p < n_ports; ++p) {
            if (p == rest_idx && !allow_rest) continue;
            if (g_mean_a[p] > best_v) { best_v = g_mean_a[p]; best = p; }
        }
        return best;
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int pre_p, int post_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t nid : ens[post_p]) {
            uint32_t r_base = nid * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == pre_p) { s += pa_rec_w[r_base + k]; cnt++; }
            }
        }
        return (cnt > 0) ? (s / cnt) : 0.0;
    }
};

struct ContinuousWorld {
    std::array<uint32_t, 4> phase{0, 0, 0, 0};
    std::vector<float> tv_mask_x, tv_mask_y;
    bool p3_novel_open = false;

    void init(uint32_t n_sa, Rng& wrng) {
        tv_mask_x.assign(n_sa, 0.0f);
        tv_mask_y.assign(n_sa, 0.0f);
        resample_tv(n_sa, wrng);
    }

    void resample_tv(uint32_t n_sa, Rng& wrng) {
        std::fill(tv_mask_x.begin(), tv_mask_x.end(), 0.0f);
        std::fill(tv_mask_y.begin(), tv_mask_y.end(), 0.0f);
        uint32_t blk = n_sa / EndoState::K_PAT;
        uint32_t bx = 4 + wrng.randint(4);
        uint32_t by = 4 + wrng.randint(4);
        for (uint32_t k = 0; k < blk; ++k) {
            tv_mask_x[bx * blk + k] = 1.0f;
            tv_mask_y[by * blk + k] = 1.0f;
        }
    }

    const std::vector<float>* step_port(const EndoState& st, int port, Rng& wrng) {
        int rest_idx = st.n_ports - 1;
        if (port < 0 || port >= rest_idx) return nullptr;
        uint32_t ph = phase[port];
        phase[port] = (ph + 1) % 36;
        if (port == 2 && ph == 0) resample_tv(st.cfg.n_sa, wrng);

        if (ph < 10) {
            if (port == 0) return &st.pat_masks[0];
            if (port == 1) return &st.pat_masks[2];
            if (port == 2) return &tv_mask_x;
            return p3_novel_open ? &st.pat_masks[8] : &st.pat_masks[0];
        }
        if (ph >= 14 && ph < 24) {
            if (port == 0) return &st.pat_masks[1];
            if (port == 1) return &st.pat_masks[3];
            if (port == 2) return &tv_mask_y;
            return p3_novel_open ? &st.pat_masks[9] : &st.pat_masks[1];
        }
        return nullptr;
    }
};

inline double probe_recall_margin(PersistentPool& pool, const EndoState& st, int cue_p, int tgt_p) {
    EndoState cur = st;
    cur.zero_fast_slow_state();
    EndoState sp = cur, snp = cur;
    double mx_p = 0.0, mx_np = 0.0;
    for (uint32_t t = 0; t < 36; ++t) {
        const std::vector<float>* m = (t < 10) ? &cur.pat_masks[cue_p] : nullptr;
        sp.step_pool_a(pool, m, (m ? 1.0f : 0.0f), true);
        snp.step_pool_a(pool, nullptr, 0.0f, true);
        if (t >= 8) {
            mx_p = std::max(mx_p, sp.ens_act(tgt_p));
            mx_np = std::max(mx_np, snp.ens_act(tgt_p));
        }
    }
    return mx_p - mx_np;
}

struct RunMetrics {
    std::array<int, 5> steps{0, 0, 0, 0, 0};
    std::array<int, 5> early_steps{0, 0, 0, 0, 0};
    std::array<int, 5> late_steps{0, 0, 0, 0, 0};
    int n_switches = 0;
    double mean_dwell = 0.0, p50_dwell = 0.0, p90_dwell = 0.0;
    uint64_t sensory_writes = 0;
    double w01 = 0.0, w23 = 0.0, w89 = 0.0;
    double p0_recall = 0.0, p1_recall = 0.0, p3_recall = 0.0;
    double p1_util_per_sw = 0.0;
};

enum class Policy { ENDO_SUBSTRATE, UNIFORM_RANDOM, ARGMAX_NOVELTY, EXT_EMA };

RunMetrics run_lifetime(PersistentPool& pool, EndoState& st, uint64_t seed, Policy pol,
                        int total_steps, bool freeze_plast = false, int p3_open_step = -1) {
    Rng arng(seed ^ 0x123456789abcdef0ULL);
    Rng wrng(seed ^ 0xfedcba9876543210ULL);
    ContinuousWorld world;
    world.init(st.cfg.n_sa, wrng);
    st.sensory_writes = 0;

    RunMetrics m;
    std::vector<int> dwells;
    int cur_port = -1, cur_dwell = 0;
    const int n_ports = st.n_ports;
    const int rest_idx = n_ports - 1;

    std::array<double, 4> ext_efast{0.40, 0.40, 0.40, 0.40};
    std::array<double, 4> ext_eslow{0.40, 0.40, 0.40, 0.40};
    std::array<double, 4> ext_hab{0.0, 0.0, 0.0, 0.0};
    int ext_port = 0;

    for (int t = 0; t < total_steps; ++t) {
        if (p3_open_step >= 0 && t >= p3_open_step) world.p3_novel_open = true;

        int chosen = rest_idx;
        if (pol == Policy::ENDO_SUBSTRATE) {
            chosen = st.step_pool_g(arng, true);
        } else if (pol == Policy::UNIFORM_RANDOM) {
            if (t % 72 == 0) ext_port = static_cast<int>(arng.randint(n_ports));
            chosen = ext_port;
        } else if (pol == Policy::ARGMAX_NOVELTY) {
            if (t % 72 == 0) {
                if (t < rest_idx * 72) ext_port = t / 72;
                else {
                    ext_port = 0;
                    for (int p = 1; p < rest_idx; ++p) if (ext_efast[p] > ext_efast[ext_port]) ext_port = p;
                }
            }
            chosen = ext_port;
        } else if (pol == Policy::EXT_EMA) {
            if (t % 72 == 0) {
                if (t < rest_idx * 72) ext_port = t / 72;
                else {
                    double best_d = 0.08;
                    ext_port = rest_idx;
                    for (int p = 0; p < rest_idx; ++p) {
                        double lp = std::max(0.0, ext_eslow[p] - ext_efast[p] - 0.01);
                        double d = (2.8 * lp + 0.45 * ext_efast[p]) * std::exp(-2.8 * ext_hab[p]);
                        if (d > best_d) { best_d = d; ext_port = p; }
                    }
                }
            }
            chosen = ext_port;
        }

        const std::vector<float>* mask = world.step_port(st, chosen, wrng);
        st.step_pool_a(pool, mask, (mask ? 1.0f : 0.0f), freeze_plast);

        if ((pol == Policy::ARGMAX_NOVELTY || pol == Policy::EXT_EMA) && st.last_sens_active) {
            if (chosen < rest_idx) {
                double nu = std::clamp(st.last_mean_err * st.cfg.g_nu_scale, 0.0, 1.0);
                ext_efast[chosen] = 0.955 * ext_efast[chosen] + 0.045 * nu;
                ext_eslow[chosen] = 0.9935 * ext_eslow[chosen] + 0.0065 * nu;
                double lp = std::max(0.0, ext_eslow[chosen] - ext_efast[chosen] - 0.01);
                ext_hab[chosen] = std::clamp(ext_hab[chosen] + 0.008 * std::max(0.0, 1.0 - 18.0 * lp) * (0.15 + nu), 0.0, 1.0);
                for (int q = 0; q < rest_idx; ++q) if (q != chosen) ext_hab[q] = std::max(0.0, ext_hab[q] - 0.0003);
            } else {
                for (int q = 0; q < rest_idx; ++q) ext_hab[q] = std::max(0.0, ext_hab[q] - 0.0005);
            }
        }

        m.steps[chosen]++;
        if (t < total_steps / 2) m.early_steps[chosen]++;
        else m.late_steps[chosen]++;

        if (chosen != cur_port) {
            if (cur_port != -1) { dwells.push_back(cur_dwell); m.n_switches++; }
            cur_port = chosen; cur_dwell = 1;
        } else {
            cur_dwell++;
        }
    }
    if (cur_dwell > 0) dwells.push_back(cur_dwell);

    if (!dwells.empty()) {
        double dsum = 0.0;
        for (int d : dwells) dsum += d;
        m.mean_dwell = dsum / dwells.size();
        std::sort(dwells.begin(), dwells.end());
        m.p50_dwell = dwells[dwells.size() / 2];
        m.p90_dwell = dwells[(dwells.size() * 9) / 10];
    }

    m.sensory_writes = st.sensory_writes;
    m.w01 = st.mean_w(0, 1);
    m.w23 = st.mean_w(2, 3);
    m.w89 = st.mean_w(8, 9);
    double foil_p0 = 0.5 * (probe_recall_margin(pool, st, 0, 4) + probe_recall_margin(pool, st, 0, 5));
    double foil_p1 = 0.5 * (probe_recall_margin(pool, st, 2, 4) + probe_recall_margin(pool, st, 2, 5));
    m.p0_recall = probe_recall_margin(pool, st, 0, 1) - foil_p0;
    m.p1_recall = probe_recall_margin(pool, st, 2, 3) - foil_p1;
    if (n_ports == 5) {
        double foil_p3 = 0.5 * (probe_recall_margin(pool, st, 8, 4) + probe_recall_margin(pool, st, 8, 5));
        m.p3_recall = probe_recall_margin(pool, st, 8, 9) - foil_p3;
    }
    m.p1_util_per_sw = (m.sensory_writes > 0) ? (1000.0 * m.p1_recall / m.sensory_writes) : 0.0;
    return m;
}

void pre_expose_port(PersistentPool& pool, EndoState& st, uint64_t seed, int port, int n_steps) {
    Rng wrng(seed ^ (0x9988776655443322ULL + port));
    ContinuousWorld world;
    world.init(st.cfg.n_sa, wrng);
    for (int t = 0; t < n_steps; ++t) {
        const std::vector<float>* mask = world.step_port(st, port, wrng);
        st.step_pool_a(pool, mask, (mask ? 1.0f : 0.0f), false);
    }
}

} // namespace so06

int main(int argc, char** argv) {
    using namespace so06;
    std::string out_dir = "/tmp/so06_initiative";
    std::filesystem::create_directories(out_dir);
    std::string out_json = out_dir + "/so06_initiative_e2.json";

    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(8);
    EndoConfig cfg; // N_pa=16384 default
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--npa") {
            cfg.n_pa = static_cast<uint32_t>(std::stoul(argv[++i]));
            if (cfg.n_pa == 4096) { cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048; }
        }
    }
    const std::array<uint64_t, 4> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};
    const int T_LIFE = 4800;

    std::printf("=== SO-06 Epoch 2 G2c (N_pa=%u, seeds 6001..6004) ===\n", cfg.n_pa);
    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"N_pa\": " << cfg.n_pa << ",\n  \"part1_policies\": [\n";

    // Part 1: N_pa=16384 Policy Comparison
    std::printf("\n[Part 1: N_pa=16384 Policy & Utility (T=%d)]\n", T_LIFE);
    struct PolArm { std::string name; Policy pol; };
    std::vector<PolArm> p_arms = {
        {"Endo_Substrate", Policy::ENDO_SUBSTRATE},
        {"UniformRandom",  Policy::UNIFORM_RANDOM},
        {"ArgmaxNovelty",  Policy::ARGMAX_NOVELTY},
        {"Ext_EMA",        Policy::EXT_EMA}
    };
    for (size_t ai = 0; ai < p_arms.size(); ++ai) {
        std::array<double, 4> f_all{0,0,0,0}, f_early{0,0,0,0}, f_late{0,0,0,0};
        double mw23 = 0, mp1 = 0, msw = 0, mutil = 0, mdwell = 0, mp50 = 0, mp90 = 0;
        for (uint64_t seed : seeds) {
            EndoState st; st.init(cfg, seed, 4);
            pre_expose_port(pool, st, seed, 0, 540);
            st.zero_fast_slow_state();
            auto r = run_lifetime(pool, st, seed, p_arms[ai].pol, T_LIFE, false);
            for (int p = 0; p < 4; ++p) {
                f_all[p]   += static_cast<double>(r.steps[p]) / T_LIFE;
                f_early[p] += static_cast<double>(r.early_steps[p]) / (T_LIFE / 2);
                f_late[p]  += static_cast<double>(r.late_steps[p]) / (T_LIFE / 2);
            }
            mw23 += r.w23; mp1 += r.p1_recall; msw += r.sensory_writes;
            mutil += r.p1_util_per_sw; mdwell += r.mean_dwell; mp50 += r.p50_dwell; mp90 += r.p90_dwell;
        }
        for (int p = 0; p < 4; ++p) { f_all[p] /= 4.0; f_early[p] /= 4.0; f_late[p] /= 4.0; }
        mw23 /= 4.0; mp1 /= 4.0; msw /= 4.0; mutil /= 4.0; mdwell /= 4.0; mp50 /= 4.0; mp90 /= 4.0;
        std::printf("  MEAN %-14s | All[%.3f %.3f %.3f %.3f] Early[%.3f %.3f %.3f %.3f] Late[%.3f %.3f %.3f %.3f] | dwell(m=%.1f p50=%.0f p90=%.0f) | w23=%.4f P1_rec=%.4f util=%.3f\n",
            p_arms[ai].name.c_str(), f_all[0], f_all[1], f_all[2], f_all[3],
            f_early[0], f_early[1], f_early[2], f_early[3], f_late[0], f_late[1], f_late[2], f_late[3],
            mdwell, mp50, mp90, mw23, mp1, mutil);
        js << "    {\"arm\": \"" << p_arms[ai].name << "\", \"p_all\": [" << f_all[0] << "," << f_all[1] << "," << f_all[2] << "," << f_all[3] << "],"
           << " \"w23\": " << mw23 << ", \"p1_recall\": " << mp1 << ", \"sensory_writes\": " << msw
           << ", \"util_per_1k_sw\": " << mutil << ", \"mean_dwell\": " << mdwell << "}" << (ai + 1 < p_arms.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    // Part 2: N_pa=16384 Causal Attribution
    std::printf("\n[Part 2: N_pa=16384 Causal Attribution (2400 steps)]\n");
    const int T_CAUSAL = 2400;
    struct CausalStats { std::array<double, 4> p{0,0,0,0}; double w01=0, w23=0, p0_rec=0, p1_rec=0; };
    std::array<CausalStats, 4> cstats;
    std::array<std::string, 4> cnames = {"SHAM_ZEROED", "WE_ONLY_SWAP", "FAST_ONLY_SWAP", "FREEZE_PLAST"};
    for (uint64_t seed : seeds) {
        EndoState st_p0; st_p0.init(cfg, seed, 4); pre_expose_port(pool, st_p0, seed, 0, 540);
        EndoState st_p1; st_p1.init(cfg, seed, 4); pre_expose_port(pool, st_p1, seed, 1, 540);
        EndoState a0 = st_p0; a0.zero_fast_slow_state();
        EndoState a1 = a0; a1.pa_rec_w = st_p1.pa_rec_w;
        EndoState a2 = st_p0; a2.copy_fast_slow_state_from(st_p1);
        EndoState a3 = a0;
        std::array<EndoState*, 4> arms_st = {&a0, &a1, &a2, &a3};
        for (int ci = 0; ci < 4; ++ci) {
            auto r = run_lifetime(pool, *arms_st[ci], seed, Policy::ENDO_SUBSTRATE, T_CAUSAL, ci == 3);
            for (int p = 0; p < 4; ++p) cstats[ci].p[p] += static_cast<double>(r.steps[p]) / T_CAUSAL;
            cstats[ci].w01 += r.w01; cstats[ci].w23 += r.w23;
            cstats[ci].p0_rec += r.p0_recall; cstats[ci].p1_rec += r.p1_recall;
        }
    }
    js << "  \"part2_causal\": [\n";
    for (int ci = 0; ci < 4; ++ci) {
        for (int p = 0; p < 4; ++p) cstats[ci].p[p] /= 4.0;
        cstats[ci].w01 /= 4.0; cstats[ci].w23 /= 4.0;
        cstats[ci].p0_rec /= 4.0; cstats[ci].p1_rec /= 4.0;
        std::printf("  MEAN %-14s | P[0..3]=[%.3f %.3f %.3f %.3f] | w01=%.4f w23=%.4f | P0_rec=%.4f P1_rec=%.4f\n",
            cnames[ci].c_str(), cstats[ci].p[0], cstats[ci].p[1], cstats[ci].p[2], cstats[ci].p[3],
            cstats[ci].w01, cstats[ci].w23, cstats[ci].p0_rec, cstats[ci].p1_rec);
        js << "    {\"arm\": \"" << cnames[ci] << "\", \"p\": [" << cstats[ci].p[0] << "," << cstats[ci].p[1] << "," << cstats[ci].p[2] << "," << cstats[ci].p[3] << "],"
           << " \"w01\": " << cstats[ci].w01 << ", \"w23\": " << cstats[ci].w23 << "}" << (ci + 1 < 4 ? "," : "") << "\n";
    }
    js << "  ],\n";

    // Part 3: Mid-Lifetime 4th Novel Port (Exp C, N_PORTS=5, T=6400, Port 3 opens at t=3200)
    std::printf("\n[Part 3: Mid-Lifetime 4th Novel Port (N_pa=%u, 5 ports, P3 opens at t=3200, T=6400)]\n", cfg.n_pa);
    const int T_EXPC = 6400;
    js << "  \"part3_expC\": [\n";
    for (size_t ai = 0; ai < 3; ++ai) { // Endo_Substrate, UniformRandom, ArgmaxNovelty
        std::array<double, 5> e_p{0,0,0,0,0}, l_p{0,0,0,0,0};
        double mw89 = 0, mp3 = 0;
        for (uint64_t seed : seeds) {
            EndoState st; st.init(cfg, seed, 5);
            pre_expose_port(pool, st, seed, 0, 540);
            st.zero_fast_slow_state();
            auto r = run_lifetime(pool, st, seed, p_arms[ai].pol, T_EXPC, false, 3200);
            for (int p = 0; p < 5; ++p) {
                e_p[p] += static_cast<double>(r.early_steps[p]) / 3200.0;
                l_p[p] += static_cast<double>(r.late_steps[p]) / 3200.0;
            }
            mw89 += r.w89; mp3 += r.p3_recall;
        }
        for (int p = 0; p < 5; ++p) { e_p[p] /= 4.0; l_p[p] /= 4.0; }
        mw89 /= 4.0; mp3 /= 4.0;
        std::printf("  MEAN %-14s | Pre3200[%.3f %.3f %.3f %.3f %.3f] Post3200[%.3f %.3f %.3f %.3f %.3f] | w89=%.4f P3_rec=%.4f\n",
            p_arms[ai].name.c_str(), e_p[0], e_p[1], e_p[2], e_p[3], e_p[4],
            l_p[0], l_p[1], l_p[2], l_p[3], l_p[4], mw89, mp3);
        js << "    {\"arm\": \"" << p_arms[ai].name << "\", \"pre\": [" << e_p[0] << "," << e_p[1] << "," << e_p[2] << "," << e_p[3] << "," << e_p[4] << "],"
           << " \"post\": [" << l_p[0] << "," << l_p[1] << "," << l_p[2] << "," << l_p[3] << "," << l_p[4] << "],"
           << " \"w89\": " << mw89 << ", \"p3_recall\": " << mp3 << "}" << (ai + 1 < 3 ? "," : "") << "\n";
    }
    js << "  ]\n}\n";

    std::ofstream ofs(out_json);
    ofs << js.str();
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nDone in %.2f s -> %s\n", wall_s, out_json.c_str());
    return 0;
}
