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

namespace so06_sharp {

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

struct SheetConfig {
    uint32_t n_sa = 4096, n_pa = 16384, w_pa = 128, h_pa = 128, k_sa_to_a = 16, k_rec_a = 128;
    float sens_gain = 1.85f, w_init = 0.001f, w_max = 0.25f, w_max_hebb = 0.055f;
    float w_prot_th = 0.025f, w_prot_leak = 0.02f, w_budget = 3.20f;
    float e_act_th = 0.14f, e_fast_decay = 0.9375f, e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f, e_slow_rate = 0.12f, e_slow_floor = 0.10f;
    float post_plast_th = 0.25f, pre_quiet_th = 0.12f;
    float eta_hebb = 0.06f, eta_fast = 0.70f, eta_slow = 0.35f, w_decay = 0.00001f;
    float fire_th = 0.16f, intra_gain = 0.70f, rec_drive_gain = 0.96f, g_inh = 8.50f, div_norm = 0.65f;
    float fat_gain = 0.55f, fat_rate = 0.06f, fat_recov = 0.015f, fat_th = 0.12f;
    float stp_u = 0.14f, stp_recov = 0.012f;
    float kappa_pred = 2.20f, g_nu = 0.12f, a_nu = 0.45f;
};

struct SheetState {
    static constexpr int K_PAT = 8;
    SheetConfig cfg;
    so06::PoolGState pg;
    std::array<std::vector<float>, K_PAT> pat_masks;
    std::array<std::vector<uint32_t>, K_PAT> ens;
    std::vector<int> node_owner;
    std::vector<float> sa_a, sa_a_n, pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_nu_nov;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_nu_nov_n, pa_jit;
    std::vector<uint32_t> pa_sa_src, pa_rec_src;
    std::vector<float> pa_rec_w;
    double last_mean_err = 0.0;
    bool last_sens_active = false;

    inline float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa), y = static_cast<float>(i / cfg.w_pa);
        float dx = std::fabs(x - cx); if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::fabs(y - cy); if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const SheetConfig& c, const so06::PoolGConfig& pg_cfg, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        uint32_t blk = c.n_sa / K_PAT;
        for (int p = 0; p < K_PAT; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            for (uint32_t i = p * blk; i < std::min(c.n_sa, (p + 1) * blk); ++i) pat_masks[p][i] = 1.0f;
        }
        std::array<float, K_PAT> cx{}, cy{};
        for (int p = 0; p < K_PAT; ++p) { cx[p] = rng.uniform_f(0, c.w_pa); cy[p] = rng.uniform_f(0, c.h_pa); }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n = sa_a;
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f); pa_nu_nov.assign(c.n_pa, 0.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_nu_nov_n = pa_nu_nov;

        pa_jit.resize(c.n_pa); pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a); pa_rec_w.resize(c.n_pa * c.k_rec_a);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0; float best_d2 = 1e9f;
            for (int p = 0; p < K_PAT; ++p) { float d2 = torus_dist2(i, cx[p], cy[p]); if (d2 < best_d2) { best_d2 = d2; best_p = p; } }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                pa_sa_src[i * c.k_sa_to_a + k] = (rng.uniform01_f() < 0.70f) ? (best_p * blk + rng.randint(blk)) : rng.randint(c.n_sa);
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa); if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[i * c.k_rec_a + k] = j;
                pa_rec_w[i * c.k_rec_a + k] = c.w_init * rng.uniform_f(0.7f, 1.3f);
            }
        }
        std::vector<std::array<float, K_PAT>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (int p = 0; p < K_PAT; ++p) {
                float s = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) s += pat_masks[p][pa_sa_src[i * c.k_sa_to_a + k]];
                proj[i][p] = s / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        for (int p = 0; p < K_PAT; ++p) {
            std::vector<std::pair<float, uint32_t>> sc; sc.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx = 0.0f; for (int q = 0; q < K_PAT; ++q) if (q != p) mx = std::max(mx, proj[i][q]);
                sc.push_back({proj[i][p] - 0.85f * mx, i});
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < sc.size() && ens[p].size() < c.n_pa / 14; ++idx) {
                if (node_owner[sc[idx].second] == -1) { node_owner[sc[idx].second] = p; ens[p].push_back(sc[idx].second); }
            }
        }
        pg.init(pg_cfg, rng, 4);
    }

    void zero_fast_slow() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f); std::fill(sa_a_n.begin(), sa_a_n.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f); std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f); std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f); std::fill(pa_nu_nov.begin(), pa_nu_nov.end(), 0.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_nu_nov_n = pa_nu_nov;
        pg.zero_state();
        last_mean_err = 0.0; last_sens_active = false;
    }

    void copy_fast_slow_from(const SheetState& src) {
        sa_a = src.sa_a; sa_a_n = src.sa_a_n; pa_a = src.pa_a; pa_q = src.pa_q;
        pa_efast = src.pa_efast; pa_eslow = src.pa_eslow; pa_xstp = src.pa_xstp; pa_nu_nov = src.pa_nu_nov;
        pa_a_n = src.pa_a_n; pa_q_n = src.pa_q_n; pa_efast_n = src.pa_efast_n; pa_eslow_n = src.pa_eslow_n;
        pa_xstp_n = src.pa_xstp_n; pa_nu_nov_n = src.pa_nu_nov_n;
        pg.copy_state_from(src.pg);
        last_mean_err = src.last_mean_err; last_sens_active = src.last_sens_active;
    }

    void step_pool_a(PersistentPool& pool, const std::vector<float>* custom_mask, float sens_weight, bool freeze_plast) {
        const auto& c = cfg;
        const bool has_sens = (custom_mask != nullptr && sens_weight != 0.0f);
        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * (*custom_mask)[i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
        }
        last_sens_active = (sa_sum_all / c.n_sa) > 0.02;

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float global_inh = c.g_inh * static_cast<float>(mean_a_sum / c.n_pa);

        std::vector<double> err_acc(16, 0.0);
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double local_err = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i], sa_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sa_sum += sa_a[pa_sa_src[s_base + k]];
                float coinc = c.sens_gain * std::max(0.0f, (sa_sum / c.k_sa_to_a) - 0.18f);

                float rec_drive = 0.0f, intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    uint32_t e = r_base + k, j = pa_rec_src[e];
                    float w = pa_rec_w[e];
                    rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                    intra_a += w * (pa_xstp[j] * pa_a[j]);
                }
                float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
                float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
                float nu_n = std::clamp((1.0f - c.g_nu) * pa_nu_nov[i] + c.a_nu * delta_nov, 0.0f, 1.0f);
                local_err += delta_nov;

                float u = pa_a[i], fat_q = pa_q[i];
                float drive = jit * (coinc + pred - global_inh - c.fat_gain * fat_q * fat_q);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);
                pa_a_n[i] = un; pa_q_n[i] = qn; pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn; pa_nu_nov_n[i] = nu_n;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float prot_sum = 0.0f, soft_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k, j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        float dw = -c.w_decay * (w - c.w_init);
                        if (post_exc > 0.0f) {
                            if (pa_a[j] >= c.pre_quiet_th) {
                                dw += c.eta_hebb * std::max(0.0f, pa_a[j] - c.pre_quiet_th) * post_exc * std::max(0.0f, c.w_max_hebb - w);
                            } else {
                                float ef = pa_efast[j], es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                                if (ef > 0.02f) dw += c.eta_fast * ef * post_exc * (c.w_max - w);
                                if (es > 0.0f)  dw += c.eta_slow * es * post_exc * (c.w_max - w);
                            }
                        }
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        pa_rec_w[e] = w;
                        float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                        prot_sum += w * (1.0f - sf); soft_sum += w * sf;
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
        double err_sum = 0.0; for (double v : err_acc) err_sum += v;
        last_mean_err = err_sum / c.n_pa;
        sa_a.swap(sa_a_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n); pa_nu_nov.swap(pa_nu_nov_n);
    }
};

struct World {
    std::array<uint32_t, 3> phase{0, 0, 0};
    std::vector<float> tv_x, tv_y;
    void init(uint32_t n_sa, Rng& wr) { tv_x.assign(n_sa, 0.0f); tv_y.assign(n_sa, 0.0f); resample(n_sa, wr); }
    void resample(uint32_t n_sa, Rng& wr) {
        std::fill(tv_x.begin(), tv_x.end(), 0.0f); std::fill(tv_y.begin(), tv_y.end(), 0.0f);
        uint32_t blk = n_sa / 8, bx = 4 + wr.randint(4), by = 4 + wr.randint(4);
        for (uint32_t k = 0; k < blk; ++k) { tv_x[bx * blk + k] = 1.0f; tv_y[by * blk + k] = 1.0f; }
    }
    const std::vector<float>* step(const SheetState& st, int port, Rng& wr) {
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 36;
        if (port == 2 && ph == 0) resample(st.cfg.n_sa, wr);
        if (ph < 10) return (port == 0) ? &st.pat_masks[0] : (port == 1 ? &st.pat_masks[2] : &tv_x);
        if (ph >= 14 && ph < 24) return (port == 0) ? &st.pat_masks[1] : (port == 1 ? &st.pat_masks[3] : &tv_y);
        return nullptr;
    }
};

void pre_expose(PersistentPool& pool, SheetState& st, uint64_t seed, int port, int steps) {
    Rng wr(seed ^ (0x9988776655443322ULL + port));
    World w; w.init(st.cfg.n_sa, wr);
    for (int t = 0; t < steps; ++t) {
        const auto* m = w.step(st, port, wr);
        st.step_pool_a(pool, m, m ? 1.0f : 0.0f, false);
    }
}

} // namespace so06_sharp

int main() {
    using namespace so06_sharp;
    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(8);
    SheetConfig cfg;
    so06::PoolGConfig pg_cfg;
    const std::array<uint64_t, 4> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};
    const int T_EARLY = 900, T_FULL = 2400;

    std::printf("=== SO-06 N_pa=16384 Sharp Causal Attribution (pre=720, PoolG sens_active-gated) ===\n");
    std::array<std::string, 4> names = {"SHAM_ZEROED", "WE_ONLY_SWAP", "FAST_ONLY_SWAP", "FREEZE_PLAST"};
    struct Agg { std::array<double, 4> e{0,0,0,0}, f{0,0,0,0}; };
    std::array<Agg, 4> aggs;

    for (uint64_t seed : seeds) {
        SheetState p0, p1;
        p0.init(cfg, pg_cfg, seed); pre_expose(pool, p0, seed, 0, 720);
        p1.init(cfg, pg_cfg, seed); pre_expose(pool, p1, seed, 1, 720);

        SheetState a0 = p0; a0.zero_fast_slow();
        SheetState a1 = a0; a1.pa_rec_w = p1.pa_rec_w;
        SheetState a2 = p0; a2.copy_fast_slow_from(p1);
        SheetState a3 = a0;
        std::array<SheetState*, 4> arms = {&a0, &a1, &a2, &a3};

        for (int ci = 0; ci < 4; ++ci) {
            Rng ar(seed ^ 0x123456789abcdef0ULL), wr(seed ^ 0xfedcba9876543210ULL);
            World w; w.init(cfg.n_sa, wr);
            std::array<int, 4> ce{0,0,0,0}, cf{0,0,0,0};
            for (int t = 0; t < T_FULL; ++t) {
                int port = arms[ci]->pg.step(arms[ci]->last_mean_err, arms[ci]->last_sens_active, ar, true);
                const auto* m = w.step(*arms[ci], port, wr);
                arms[ci]->step_pool_a(pool, m, m ? 1.0f : 0.0f, ci == 3);
                cf[port]++; if (t < T_EARLY) ce[port]++;
            }
            for (int p = 0; p < 4; ++p) { aggs[ci].e[p] += ce[p] / (double)T_EARLY; aggs[ci].f[p] += cf[p] / (double)T_FULL; }
            std::printf("  seed=%llu %-14s | Early900 P[0..3]=[%.3f %.3f %.3f %.3f] (P0-P1=%+.3f) | Full2400 P[0..3]=[%.3f %.3f %.3f %.3f] (P0-P1=%+.3f)\n",
                (unsigned long long)seed, names[ci].c_str(),
                ce[0]/(double)T_EARLY, ce[1]/(double)T_EARLY, ce[2]/(double)T_EARLY, ce[3]/(double)T_EARLY, (ce[0]-ce[1])/(double)T_EARLY,
                cf[0]/(double)T_FULL, cf[1]/(double)T_FULL, cf[2]/(double)T_FULL, cf[3]/(double)T_FULL, (cf[0]-cf[1])/(double)T_FULL);
        }
    }
    std::printf("\n>> MEAN ACROSS 4 SEEDS (6001..6004):\n");
    for (int ci = 0; ci < 4; ++ci) {
        for (int p = 0; p < 4; ++p) { aggs[ci].e[p] /= 4.0; aggs[ci].f[p] /= 4.0; }
        std::printf("  MEAN %-14s | Early900 P[0..3]=[%.3f %.3f %.3f %.3f] (P0-P1=%+.3f) | Full2400 P[0..3]=[%.3f %.3f %.3f %.3f] (P0-P1=%+.3f)\n",
            names[ci].c_str(),
            aggs[ci].e[0], aggs[ci].e[1], aggs[ci].e[2], aggs[ci].e[3], aggs[ci].e[0] - aggs[ci].e[1],
            aggs[ci].f[0], aggs[ci].f[1], aggs[ci].f[2], aggs[ci].f[3], aggs[ci].f[0] - aggs[ci].f[1]);
    }
    std::printf("Done in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
