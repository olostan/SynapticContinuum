#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace exp0012 {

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

// Single named continuous law: SO05_2D_STP
// Combines Bridge 2 local 2D-sheet prediction-error LP_Hab with Bridge 1 2D-torus STP + e_fast/e_slow synthesis.
struct So052dStpConfig {
    uint32_t n_sa      = 8192;
    uint32_t n_pa      = 8192;
    uint32_t w_pa      = 128;
    uint32_t h_pa      = 64;
    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256;

    float sens_gain     = 1.85f;
    float w_init        = 0.001f;
    float w_max         = 0.25f;
    float w_max_hebb    = 0.050f;
    float w_prot_th     = 0.025f;
    float w_prot_leak   = 0.02f;
    float w_budget      = 3.20f;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f; // tau = 16 steps
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;  // tau = 50 steps
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.10f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.14f;
    float eta_fast      = 2.25f;
    float eta_slow      = 1.40f;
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

    float bump_amp      = 0.75f;
    float bump_sigma    = 10.0f;

    // Local 2D-sheet prediction error nu_nov = max(0, coinc - kappa * (rec_drive + intra_a))
    float kappa_pred    = 2.20f;
    float g_nu          = 0.10f;
    float a_nu          = 0.45f;
};

enum class S2Intervention {
    NONE = 0,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    FREEZE_PLAST
};

struct So052dStpState {
    static constexpr int K = 9; // 0:A, 1:B, 2:C, 3:X0, 4:X1, 5..8:Foils/NoisyTV
    So052dStpConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_nu_nov;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_nu_nov_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_sa_src, pa_rec_src;
    std::vector<float> pa_rec_w;
    std::vector<uint8_t> pa_silence_mask;

    // Last-step mean local prediction error on Pool_A (observable readout)
    double last_mean_err = 0.0;

    inline float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa);
        float y = static_cast<float>(i / cfg.w_pa);
        float dx = std::fabs(x - cx);
        if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::fabs(y - cy);
        if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const So052dStpConfig& c, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;
        last_mean_err = 0.0;

        uint32_t blk = c.n_sa / K;
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
        }

        std::array<float, K> cx{}, cy{};
        for (int p = 0; p < K; ++p) {
            cx[p] = std::fmod((p % 3) * 42.6f + 21.3f + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((p / 3) * 21.3f + 10.6f + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n.assign(c.n_sa, 0.0f);
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f); pa_nu_nov.assign(c.n_pa, 0.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow;
        pa_xstp_n = pa_xstp; pa_nu_nov_n = pa_nu_nov;
        pa_silence_mask.assign(c.n_pa, 0);

        pa_jit.resize(c.n_pa);
        pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a);
        pa_rec_w.resize(c.n_pa * c.k_rec_a);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0;
            float best_d2 = 1e9f;
            for (int p = 0; p < K; ++p) {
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

        std::vector<std::array<float, K>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            uint32_t s_base = i * c.k_sa_to_a;
            for (int p = 0; p < K; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sum += pat_masks[p][pa_sa_src[s_base + k]];
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1;
        }
        for (int p = 0; p < K; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx_o = 0.0f;
                for (int q = 0; q < K; ++q) if (q != p) mx_o = std::max(mx_o, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_o, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < 768; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }
    }

    // Step with either a named pattern mask or an explicit custom S_A mask (for Noisy-TV).
    bool step_mask(PersistentPool& pool, const std::vector<float>* custom_mask, float sens_weight,
                   S2Intervention iv = S2Intervention::NONE,
                   bool has_bump = false, float bump_cx = 0.0f, float bump_cy = 0.0f) {
        const auto& c = cfg;
        const bool has_sens = (custom_mask != nullptr && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * (*custom_mask)[i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        const bool cut_bga = (iv == S2Intervention::ELAPSED_PASSIVE);
        const bool cut_inter = (iv == S2Intervention::SHAM_IDLE);
        const bool freeze_plast = (iv == S2Intervention::ELAPSED_PASSIVE || iv == S2Intervention::FREEZE_PLAST);
        const bool has_mask = (pa_silence_mask.size() == c.n_pa);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float global_inh = c.g_inh * static_cast<float>(mean_a_sum / c.n_pa);
        const float inv_2sig2 = 1.0f / (2.0f * c.bump_sigma * c.bump_sigma);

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
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                        intra_a   += w * (pa_xstp[j] * pa_a[j]);
                    }
                }

                // Purely local 2D-sheet prediction error: sensory coincidence minus recurrent prediction
                float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
                float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
                float nu_n = std::clamp((1.0f - c.g_nu) * pa_nu_nov[i] + c.a_nu * delta_nov, 0.0f, 1.0f);
                local_err += delta_nov;

                float endo_in = 0.0f;
                if (!cut_bga && !has_sens && has_bump) {
                    float d2 = torus_dist2(i, bump_cx, bump_cy);
                    if (iv == S2Intervention::SHAM_IDLE) {
                        float inv_s2 = 1.0f / (2.0f * 18.0f * 18.0f);
                        endo_in = (1.65f * c.bump_amp) * std::exp(-d2 * inv_s2);
                    } else {
                        endo_in = c.bump_amp * std::exp(-d2 * inv_2sig2);
                    }
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float fat_term = c.fat_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + pred - global_inh - fat_term);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (has_mask && pa_silence_mask[i] != 0) un = 0.0f;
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
            err_acc[tid] += local_err;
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

    bool step(PersistentPool& pool, int sens_pat, float sens_weight,
              S2Intervention iv = S2Intervention::NONE,
              bool has_bump = false, float bump_cx = 0.0f, float bump_cy = 0.0f) {
        const std::vector<float>* m = (sens_pat >= 0 && sens_pat < K) ? &pat_masks[sens_pat] : nullptr;
        return step_mask(pool, m, sens_weight, iv, has_bump, bump_cx, bump_cy);
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_nu_nov() const {
        double s = 0.0;
        for (float v : pa_nu_nov) s += v;
        return s / cfg.n_pa;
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

struct S2ArmResult {
    std::string arm;
    // Bridge 2 (Exploration) metrics
    int ep_total = 0;
    int ep_fam = 0;      // Port 0 (X0->X1)
    int ep_ab = 0;       // Port 1 (A->B)
    int ep_bc = 0;       // Port 2 (B->C)
    int ep_noisytv = 0;  // Port 3 (Noisy-TV)
    bool self_rest = false;
    double struct_share = 0.0; // (ep_ab + ep_bc) / ep_total
    double noisytv_share = 0.0;
    // Bridge 1 (Offline Synthesis) metrics
    uint64_t idle_sw = 0;
    double idle_mean_pa = 0.0;
    int n_bursts = 0, n_abc = 0, n_ca = 0;
    double wta_sparsity = 0.0;
    double one_hop = 0.0, trans_intact = 0.0, trans_cut_b = 0.0;
    double rev_cut_b = 0.0, foil_cut_b = 0.0;
    double w_aa = 0.0, w_ab = 0.0, w_bc = 0.0, w_ac = 0.0, w_ca = 0.0, w_foil = 0.0;
};

S2ArmResult run_s2_arm(PersistentPool& pool, uint64_t seed, const So052dStpConfig& cfg,
                       const std::string& arm_name, uint32_t t_idle, S2Intervention idle_iv,
                       bool freeze_phase1, bool nu_nov_only) {
    So052dStpState st;
    st.init(cfg, seed);
    Rng erng(seed ^ 0x517cc1b727220a95ULL);

    auto run_pair_episode = [&](int p1, int p2, S2Intervention iv, double& out_err_p2) {
        for (uint32_t t = 0; t < 12; ++t) st.step(pool, p1, 1.0f, iv);
        for (uint32_t t = 0; t < 4; ++t)  st.step(pool, -1, 0.0f, iv);
        double err_acc = 0.0;
        for (uint32_t t = 0; t < 12; ++t) {
            st.step(pool, p2, 1.0f, iv);
            if (t >= 4) err_acc += st.last_mean_err;
        }
        out_err_p2 = err_acc / 8.0;
        for (uint32_t t = 0; t < 320; ++t) st.step(pool, -1, 0.0f, iv);
    };

    auto run_noisytv_episode = [&](S2Intervention iv, double& out_err) {
        std::vector<float> nmask1(cfg.n_sa, 0.0f), nmask2(cfg.n_sa, 0.0f);
        uint32_t blk = cfg.n_sa / So052dStpState::K;
        uint32_t lo = 5 * blk, span = cfg.n_sa - lo;
        for (uint32_t k = 0; k < blk; ++k) {
            nmask1[lo + erng.randint(span)] = 1.0f;
            nmask2[lo + erng.randint(span)] = 1.0f;
        }
        for (uint32_t t = 0; t < 12; ++t) st.step_mask(pool, &nmask1, 1.0f, iv);
        for (uint32_t t = 0; t < 4; ++t)  st.step(pool, -1, 0.0f, iv);
        double err_acc = 0.0;
        for (uint32_t t = 0; t < 12; ++t) {
            st.step_mask(pool, &nmask2, 1.0f, iv);
            if (t >= 4) err_acc += st.last_mean_err;
        }
        out_err = err_acc / 8.0;
        for (uint32_t t = 0; t < 320; ++t) st.step(pool, -1, 0.0f, iv);
    };

    // Organic pre-familiarization of Port 0 (X0 -> X1) in continuous lifetime (no oracle reset)
    double fam_err = 0.0;
    for (int ep = 0; ep < 6; ++ep) {
        run_pair_episode(3, 4, freeze_phase1 ? S2Intervention::FREEZE_PLAST : S2Intervention::NONE, fam_err);
    }

    // Phase 1: Autonomous Exploration (G2c) across 4 sensory ports + Rest (Port 4)
    // Purely continuous local prediction-error LP + habituation (NO visited[], NO oracle)
    std::array<double, 4> ema_err = {fam_err, 0.045, 0.045, 0.055};
    std::array<double, 4> lp_trace = {0.0, 0.015, 0.015, 0.005};
    std::array<double, 4> hab_trace = {0.75, 0.0, 0.0, 0.0};
    std::array<int, 4> counts = {0, 0, 0, 0};

    S2Intervention p1_iv = freeze_phase1 ? S2Intervention::FREEZE_PLAST : S2Intervention::NONE;
    bool self_rest = false;
    const int max_eps = 24;
    const double rest_th = 0.0016;

    for (int ep = 0; ep < max_eps; ++ep) {
        // Compute port drives from continuous internal appraisal signals
        std::array<double, 4> drive{};
        double best_d = -1e9;
        int chosen = 0;
        for (int p = 0; p < 4; ++p) {
            if (nu_nov_only) {
                // Raw novelty only (ignores LP & habituation -> gets trapped in Noisy-TV)
                drive[p] = ema_err[p] + 0.001 * erng.uniform01_f();
            } else {
                // LP_Hab: Learning Progress + residual novelty, damped by habituation
                drive[p] = (1.8 * lp_trace[p] + 0.20 * ema_err[p]) * std::exp(-2.4 * hab_trace[p])
                         + 0.0005 * erng.uniform01_f();
            }
            if (drive[p] > best_d) { best_d = drive[p]; chosen = p; }
        }
        if (!nu_nov_only && ep >= 8 && best_d < rest_th) {
            self_rest = true;
            break; // Self-initiated Rest -> Phase 2 Silent Thinking!
        }

        double ep_err = 0.0;
        if (chosen == 0) run_pair_episode(3, 4, p1_iv, ep_err);
        else if (chosen == 1) run_pair_episode(0, 1, p1_iv, ep_err);
        else if (chosen == 2) run_pair_episode(1, 2, p1_iv, ep_err);
        else run_noisytv_episode(p1_iv, ep_err);
        counts[chosen]++;

        double lp = std::max(0.0, ema_err[chosen] - ep_err);
        ema_err[chosen] = 0.45 * ema_err[chosen] + 0.55 * ep_err;
        lp_trace[chosen] = 0.40 * lp_trace[chosen] + 0.60 * lp;
        // Unreduced error builds habituation (Noisy-TV has high err & low LP -> habituates!)
        double unred = std::max(0.0, ep_err - 0.5 * lp);
        hab_trace[chosen] = std::min(2.0, 0.94 * hab_trace[chosen] + 0.22 * (1.0 + 18.0 * unred) - 0.18 * lp);
    }

    // Settle before Phase 2
    for (uint32_t t = 0; t < 120; ++t) st.step(pool, -1, 0.0f, p1_iv);

    // Phase 2: Silent Idle Consolidation (G2b, sw_ok == 0)
    st.sensory_writes = 0;
    Rng brng(seed ^ 0x94d049bb133111ebULL);
    double pa_sum = 0.0;
    std::vector<int> seq;
    int prev_dom = -1;
    uint64_t wta_active = 0, wta_sparse = 0;
    float bcx = 0.0f, bcy = 0.0f;
    bool bump_on = false;
    int bump_rem = 0;

    const uint32_t bump_period = 100;
    for (uint32_t t = 0; t < t_idle; ++t) {
        if (t % bump_period == 10) {
            bcx = brng.uniform_f(0.0f, static_cast<float>(st.cfg.w_pa));
            bcy = brng.uniform_f(0.0f, static_cast<float>(st.cfg.h_pa));
            bump_on = true;
            bump_rem = 10;
        }
        if (bump_rem > 0) bump_rem--; else bump_on = false;

        st.step(pool, -1, 0.0f, idle_iv, bump_on, bcx, bcy);
        double sp = 0.0;
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) sp += st.pa_a[i];
        pa_sum += sp / st.cfg.n_pa;

        std::array<double, So052dStpState::K> acts{};
        for (int p = 0; p < So052dStpState::K; ++p) acts[p] = st.ens_act(p);
        int top1_p = 0; double top1 = -1.0, top2 = -1.0;
        for (int p = 0; p < So052dStpState::K; ++p) {
            if (acts[p] > top1) { top2 = top1; top1 = acts[p]; top1_p = p; }
            else if (acts[p] > top2) top2 = acts[p];
        }
        if (top1 > 0.22) {
            wta_active++;
            if (top1 > 2.2 * std::max(0.01, top2)) wta_sparse++;
            if (top1_p != prev_dom) { seq.push_back(top1_p); prev_dom = top1_p; }
        } else if (top1 < 0.08) {
            prev_dom = -1;
        }
    }

    S2ArmResult res;
    res.arm = arm_name;
    res.ep_fam = counts[0]; res.ep_ab = counts[1]; res.ep_bc = counts[2]; res.ep_noisytv = counts[3];
    res.ep_total = counts[0] + counts[1] + counts[2] + counts[3];
    res.self_rest = self_rest;
    res.struct_share = (res.ep_total > 0) ? (static_cast<double>(res.ep_ab + res.ep_bc) / res.ep_total) : 0.0;
    res.noisytv_share = (res.ep_total > 0) ? (static_cast<double>(res.ep_noisytv) / res.ep_total) : 0.0;
    res.idle_sw = st.sensory_writes;
    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.n_bursts = static_cast<int>(seq.size());
    res.wta_sparsity = (wta_active > 0) ? (static_cast<double>(wta_sparse) / wta_active) : 0.0;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
        if (i + 2 < seq.size() && seq[i] == 0 && seq[i + 1] == 1 && seq[i + 2] == 2) res.n_abc++;
        if (seq[i] == 2 && seq[i + 1] == 0) res.n_ca++;
    }
    res.w_aa = st.mean_w(0, 0); res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2);
    res.w_ac = st.mean_w(0, 2); res.w_ca = st.mean_w(2, 0);
    double wf = 0.0; int wfc = 0;
    for (int f : {5, 6, 7, 8}) { wf += st.mean_w(0, f); wfc++; }
    res.w_foil = wf / wfc;

    // Phase 3: Probe under CUT_B (pa_b_proj_mask + ens[1] silenced)
    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b) -> double {
        So052dStpState cur = st;
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        for (uint32_t t = 0; t < 40; ++t) cur.step(pool, -1, 0.0f, S2Intervention::FREEZE_PLAST);
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        So052dStpState sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 40; ++t) {
            int k = (t < 12) ? cue_p : -1;
            float w = (t < 12) ? 1.0f : 0.0f;
            sp.step(pool, k, w, S2Intervention::FREEZE_PLAST);
            snp.step(pool, -1, 0.0f, S2Intervention::FREEZE_PLAST);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double foil_intact = 0.0, foil_cutb = 0.0;
    for (int f : {5, 6, 7, 8}) { foil_intact += probe_pair(0, f, false); foil_cutb += probe_pair(0, f, true); }
    foil_intact /= 4.0; foil_cutb /= 4.0;

    res.one_hop = probe_pair(0, 1, false) - foil_intact;
    res.trans_intact = probe_pair(0, 2, false) - foil_intact;
    res.trans_cut_b = probe_pair(0, 2, true) - foil_cutb;
    res.rev_cut_b = probe_pair(2, 0, true);
    res.foil_cut_b = foil_cutb;
    return res;
}

} // namespace exp0012

#ifndef GIT_SHA
#define GIT_SHA "unknown"
#endif

int main(int argc, char** argv) {
    using namespace exp0012;
    auto t0 = std::chrono::steady_clock::now();
    std::string out_path = "runs/so05_disc/integrated_s2_v2_disc.json";
    std::vector<uint64_t> seeds = {4001, 4002, 4003, 4004};
    std::string cli_args;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli_args += " ";
        cli_args += argv[i];
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::string sl = argv[++i];
            size_t pos = 0;
            while (pos < sl.size()) {
                size_t nxt = sl.find(',', pos);
                if (nxt == std::string::npos) nxt = sl.size();
                seeds.push_back(std::stoull(sl.substr(pos, nxt - pos)));
                pos = nxt + 1;
            }
        } else if (i == 1 && a.rfind("--", 0) != 0) out_path = a;
    }

    PersistentPool pool(8);
    So052dStpConfig cfg;

    std::ofstream jf(out_path);
    jf << "{\n  \"law\": \"SO05_2D_STP_v2\",\n  \"git_sha\": \"" << GIT_SHA << "\",\n  \"cli_args\": \"" << cli_args << "\",\n  \"results\": [\n";
    bool first = true;

    std::printf("=== SO-05 Wave 2A GRAND S2 INTEGRATION v2 (SO05_2D_STP_v2, w_max_hebb=%.3f, w_prot_th=%.3f, T_idle=4000, N=16384) ===\n",
                cfg.w_max_hebb, cfg.w_prot_th);
    for (uint64_t seed : seeds) {
        struct ArmCfg { const char* name; uint32_t tidle; S2Intervention iv; bool frz; bool nunov; };
        std::array<ArmCfg, 6> arms = {{
            {"NO_IDLE",         0,    S2Intervention::NONE,            false, false},
            {"ELAPSED_PASSIVE", 4000, S2Intervention::ELAPSED_PASSIVE, false, false},
            {"SHAM_IDLE",       4000, S2Intervention::SHAM_IDLE,       false, false},
            {"INTACT",          4000, S2Intervention::NONE,            false, false},
            {"IV_FREEZE_PLAST", 4000, S2Intervention::NONE,            true,  false},
            {"NU_NOV_ONLY",     4000, S2Intervention::NONE,            false, true}
        }};
        for (const auto& ac : arms) {
            auto r = run_s2_arm(pool, seed, cfg, ac.name, ac.tidle, ac.iv, ac.frz, ac.nunov);
            std::printf("  seed=%llu %-15s | ep=%2d(fam=%d,AB=%d,BC=%d,TV=%d,rest=%d) | 1hop=%.4f trans=%.4f cutB=%.4f rev=%.4f | wAB=%.4f wBC=%.4f wAC=%.4f wCA=%.4f wF=%.4f | bursts=%d(ABC=%d) pa=%.4f sw=%llu\n",
                (unsigned long long)seed, r.arm.c_str(), r.ep_total, r.ep_fam, r.ep_ab, r.ep_bc, r.ep_noisytv, r.self_rest ? 1 : 0,
                r.one_hop, r.trans_intact, r.trans_cut_b, r.rev_cut_b,
                r.w_ab, r.w_bc, r.w_ac, r.w_ca, r.w_foil,
                r.n_bursts, r.n_abc, r.idle_mean_pa, (unsigned long long)r.idle_sw);
            if (!first) jf << ",\n";
            first = false;
            jf << std::setprecision(6)
               << "    {\"seed\":" << seed << ",\"arm\":\"" << r.arm << "\","
               << "\"ep_total\":" << r.ep_total << ",\"ep_fam\":" << r.ep_fam
               << ",\"ep_ab\":" << r.ep_ab << ",\"ep_bc\":" << r.ep_bc << ",\"ep_noisytv\":" << r.ep_noisytv
               << ",\"self_rest\":" << (r.self_rest ? "true" : "false")
               << ",\"struct_share\":" << r.struct_share << ",\"noisytv_share\":" << r.noisytv_share
               << ",\"idle_sw\":" << r.idle_sw << ",\"idle_mean_pa\":" << r.idle_mean_pa
               << ",\"n_bursts\":" << r.n_bursts << ",\"n_abc\":" << r.n_abc << ",\"n_ca\":" << r.n_ca
               << ",\"wta_sparsity\":" << r.wta_sparsity
               << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact
               << ",\"trans_cut_b\":" << r.trans_cut_b << ",\"rev_cut_b\":" << r.rev_cut_b
               << ",\"foil_cut_b\":" << r.foil_cut_b
               << ",\"w_ab\":" << r.w_ab << ",\"w_bc\":" << r.w_bc
               << ",\"w_ac\":" << r.w_ac << ",\"w_ca\":" << r.w_ca << ",\"w_foil\":" << r.w_foil << "}";
        }
    }
    jf << "\n  ]\n}\n";
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Done in %.2f s -> %s\n", dt, out_path.c_str());
    return 0;
}
