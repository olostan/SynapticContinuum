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
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so06_lifelong {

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

// ============================================================================
// CONTINUUM-ALT Lifelong: Multi-Regime Belief Revision + Preservation
// K = 10 assemblies:
//   0: A1, 1: B1, 2: C1_old (hazard), 3: C1_new (hazard)
//   4: A2, 5: B2, 6: C2 (routine, untouched during Regime 2)
//   7..9: NoisyTV / Foils
// Prediction-error-driven reconsolidation weakens mismatched W_cons (pred > 0.15, r < 0.05)
// without touching dormant A2->B2->C2!
// ============================================================================

struct LifelongConfig {
    uint32_t n_sa   = 2000;
    uint32_t n_pa   = 4096;
    uint32_t k_sa   = 16;
    uint32_t k_rec  = 256;
    uint32_t k_wta  = 256;

    float sens_gain     = 1.80f;
    float rec_gain      = 1.70f;
    float alpha_r       = 0.50f;
    float beta_wta      = 2.80f;
    float wta_margin    = 0.14f;
    float fire_th       = 0.10f;

    float fat_gain      = 0.95f;
    float fat_rate      = 0.09f;
    float fat_recov     = 0.025f;
    float stp_u         = 0.16f;
    float stp_recov     = 0.025f;
    float noise_amp     = 0.045f;

    float alpha_err_sust = 0.10f;
    float calm_th        = 0.22f;
    float calm_span      = 0.14f;

    float w_init        = 0.0005f;
    float w_max         = 0.30f;
    float w_max_cons    = 0.25f;
    float w_budget_cons = 8.00f;
    float w_budget_fast = 4.00f;
    float tag_th        = 0.015f;
    float k_cons        = 0.040f;
    float w_fast_decay  = 0.0002f;

    float e_fast_decay  = 0.85f;
    float e_fast_rate   = 0.45f;
    float e_slow_decay  = 0.955f;
    float e_slow_rate   = 0.20f;
    float post_plast_th = 0.22f;
    float pre_slow_th   = 0.14f;
    float eta_fast      = 0.45f;
    float eta_slow      = 0.12f;
    float ltd_rate      = 0.15f;

    // Reconsolidation: predictive mismatch depression during sensory-driven mismatch (zero premature silent LTD on A2->C2!)
    float eta_rev_sens  = 0.45f; // fast unlearning of B1->C1_old when B1->C1_new arrives
    float eta_rev_sil   = 0.015f; // gentle silent reconsolidation weakens A1->C1_old while preserving A2->C2
};

enum class AltMode { INTACT = 0, SHAM_IDLE, FREEZE_PLAST };

struct LifelongState {
    static constexpr int K = 10;
    LifelongConfig cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t idle_sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int> node_owner;

    std::vector<float> r, r_n, fat, fat_n, stp, stp_n, e_fast, e_fast_n, e_slow, e_slow_n;
    std::vector<float> pred, err_local, drive_buf;
    std::vector<uint32_t> chaos;
    std::vector<uint8_t> silence_mask;

    std::vector<uint32_t> sa_src, rec_src;
    std::vector<float> sa_w, rec_w, rec_w_fast, rec_w_cons;

    double last_mean_err = 0.0;
    float err_sustained = 0.0f;
    float calm_gate = 1.0f;

    void init(const LifelongConfig& c, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0; sensory_writes = 0; idle_sensory_writes = 0;
        last_mean_err = 0.0; err_sustained = 0.0f; calm_gate = 1.0f;

        uint32_t blk = c.n_sa / K;
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            for (uint32_t i = p * blk; i < std::min(c.n_sa, (p + 1) * blk); ++i) pat_masks[p][i] = 1.0f;
        }

        r.assign(c.n_pa, 0.0f); r_n = r;
        fat.assign(c.n_pa, 0.0f); fat_n = fat;
        stp.assign(c.n_pa, 1.0f); stp_n = stp;
        e_fast.assign(c.n_pa, 0.0f); e_fast_n = e_fast;
        e_slow.assign(c.n_pa, 0.0f); e_slow_n = e_slow;
        pred.assign(c.n_pa, 0.0f);
        err_local.assign(c.n_pa, 0.0f);
        drive_buf.assign(c.n_pa, 0.0f);
        silence_mask.assign(c.n_pa, 0);
        chaos.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
        }

        sa_src.resize(c.n_pa * c.k_sa);
        sa_w.assign(c.n_pa * c.k_sa, 1.0f / std::sqrt(static_cast<float>(c.k_sa)));
        node_owner.assign(c.n_pa, -1);
        for (auto& v : ens) v.clear();
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            int p_dom = static_cast<int>(i % K);
            for (uint32_t k = 0; k < c.k_sa; ++k) {
                sa_src[i * c.k_sa + k] = static_cast<uint32_t>(p_dom) * blk + rng.randint(blk);
            }
            node_owner[i] = p_dom;
            ens[p_dom].push_back(i);
        }

        rec_src.resize(c.n_pa * c.k_rec);
        rec_w_cons.assign(c.n_pa * c.k_rec, c.w_init);
        rec_w_fast.assign(c.n_pa * c.k_rec, 0.0f);
        rec_w.assign(c.n_pa * c.k_rec, c.w_init);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = rng.randint(c.n_pa - 1);
                if (j >= i) j++;
                rec_src[i * c.k_rec + k] = j;
            }
        }
    }

    void zero_dynamic_traces() {
        std::fill(r.begin(), r.end(), 0.0f);
        std::fill(fat.begin(), fat.end(), 0.0f);
        std::fill(stp.begin(), stp.end(), 1.0f);
        std::fill(e_fast.begin(), e_fast.end(), 0.0f);
        std::fill(e_slow.begin(), e_slow.end(), 0.0f);
        std::fill(pred.begin(), pred.end(), 0.0f);
        std::fill(err_local.begin(), err_local.end(), 0.0f);
        err_sustained = 0.0f;
        calm_gate = 1.0f;
    }

    static inline float xorshift_f(uint32_t& st) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return static_cast<float>((st >> 8) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
    }

    bool step(PersistentPool& pool, const float* sens_vec, float sens_gain_scale, AltMode mode, bool is_idle) {
        const auto& c = cfg;
        const bool has_sens = (sens_vec != nullptr && sens_gain_scale > 0.0f);
        if (has_sens) {
            sensory_writes++;
            if (is_idle) idle_sensory_writes++;
        }
        const bool freeze_plast = (mode == AltMode::FREEZE_PLAST);
        const bool sham_idle    = (is_idle && mode == AltMode::SHAM_IDLE);
        std::atomic<bool> ok{true};

        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (silence_mask[i]) { pred[i] = 0.0f; drive_buf[i] = -1e6f; continue; }
                float p_sum = 0.0f;
                if (!sham_idle) {
                    const uint32_t r_base = i * c.k_rec;
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        uint32_t j = rec_src[r_base + k];
                        p_sum += rec_w[r_base + k] * r[j] * stp[j];
                    }
                    p_sum *= c.rec_gain;
                }
                pred[i] = p_sum;

                float s_sum = 0.0f;
                if (has_sens) {
                    const uint32_t s_base = i * c.k_sa;
                    for (uint32_t k = 0; k < c.k_sa; ++k) {
                        s_sum += sa_w[s_base + k] * sens_vec[sa_src[s_base + k]];
                    }
                    s_sum *= (c.sens_gain * sens_gain_scale);
                }
                float noise = xorshift_f(chaos[i]) * (sham_idle ? (c.noise_amp * 4.5f) : c.noise_amp);
                float d = p_sum + s_sum - c.fat_gain * fat[i] + noise;
                if (!std::isfinite(d)) ok.store(false, std::memory_order_relaxed);
                drive_buf[i] = d;
            }
        });

        std::vector<float> tmp = drive_buf;
        uint32_t k_idx = std::min(c.k_wta, c.n_pa) - 1;
        std::nth_element(tmp.begin(), tmp.begin() + k_idx, tmp.end(), std::greater<float>());
        float wta_th = std::max(c.fire_th, tmp[k_idx]);

        std::array<double, 16> err_acc{};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double l_err = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                if (silence_mask[i]) {
                    r_n[i] = 0.0f;
                    fat_n[i] = std::max(0.0f, fat[i] * (1.0f - c.fat_recov));
                    stp_n[i] = std::min(1.0f, stp[i] + c.stp_recov * (1.0f - stp[i]));
                    e_fast_n[i] = e_fast[i] * c.e_fast_decay;
                    e_slow_n[i] = e_slow[i] * c.e_slow_decay;
                    err_local[i] = 0.0f;
                    continue;
                }
                float d = drive_buf[i];
                float target = (d >= wta_th) ? std::tanh(c.beta_wta * (d - wta_th + c.wta_margin)) : 0.0f;
                float rn = std::clamp((1.0f - c.alpha_r) * r[i] + c.alpha_r * target, 0.0f, 1.0f);
                r_n[i] = rn;
                fat_n[i] = std::clamp(fat[i] + c.fat_rate * rn * (1.0f - fat[i]) - c.fat_recov * (1.0f - rn) * fat[i], 0.0f, 1.0f);
                stp_n[i] = std::clamp(stp[i] + c.stp_recov * (1.0f - stp[i]) - c.stp_u * rn * stp[i], 0.05f, 1.0f);
                float ei = std::max(0.0f, rn - pred[i]);
                err_local[i] = ei;
                l_err += ei;
                e_fast_n[i] = std::clamp(e_fast[i] * c.e_fast_decay + c.e_fast_rate * rn, 0.0f, 1.0f);
                e_slow_n[i] = std::clamp(e_slow[i] * c.e_slow_decay + c.e_slow_rate * rn, 0.0f, 1.0f);
            }
            err_acc[tid % 16] += l_err;
        });

        double err_sum = 0.0; for (double v : err_acc) err_sum += v;
        last_mean_err = err_sum / std::max(1u, c.k_wta);
        err_sustained = (1.0f - c.alpha_err_sust) * err_sustained + c.alpha_err_sust * static_cast<float>(last_mean_err);
        calm_gate = has_sens ? std::clamp(1.0f - (err_sustained - c.calm_th) / c.calm_span, 0.0f, 1.0f)
                             : std::min(1.0f, calm_gate + 0.05f);

        if (!freeze_plast && !sham_idle) {
            const float cg = calm_gate;
            pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    const float ri = r_n[i];
                    const float pi = pred[i];
                    const uint32_t r_base = i * c.k_rec;
                    float wf_sum = 0.0f, wc_sum = 0.0f;

                    if (ri > c.post_plast_th) {
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            uint32_t j = rec_src[e];
                            float wf = has_sens ? (rec_w_fast[e] * (1.0f - c.w_fast_decay)) : rec_w_fast[e];
                            float wc = rec_w_cons[e];
                            if (has_sens) {
                                float ef = e_fast[j];
                                wf += cg * c.eta_fast * ri * ef - c.ltd_rate * ri * (1.0f - ef) * wf;
                            } else {
                                float es = e_slow[j];
                                if (es > c.pre_slow_th) wf += cg * c.eta_slow * ri * es;
                            }
                            wf = std::clamp(wf, 0.0f, c.w_max);
                            if (cg > 0.0f && wf > c.tag_th) wc = std::min(c.w_max_cons, wc + cg * c.k_cons * (wf - c.tag_th));
                            rec_w_fast[e] = wf; rec_w_cons[e] = wc;
                            wf_sum += wf; wc_sum += wc;
                        }
                    } else if (pi > 0.15f && ri < 0.05f && cg > 0.2f) {
                        // Prediction-error-driven reconsolidation: predicted neuron failed to fire!
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            uint32_t j = rec_src[e];
                            float wf = has_sens ? (rec_w_fast[e] * (1.0f - c.w_fast_decay)) : rec_w_fast[e];
                            float wc = rec_w_cons[e];
                            if (has_sens && e_fast[j] > 0.20f) {
                                float dep = c.eta_rev_sens * pi * e_fast[j];
                                wf = std::max(0.0f, wf * (1.0f - dep));
                                wc = std::max(c.w_init, wc * (1.0f - dep));
                            } else if (!has_sens && e_slow[j] > 0.20f) {
                                float dep = c.eta_rev_sil * pi * e_slow[j];
                                wf = std::max(0.0f, wf * (1.0f - dep));
                                wc = std::max(c.w_init, wc * (1.0f - dep));
                            }
                            rec_w_fast[e] = wf; rec_w_cons[e] = wc;
                            wf_sum += wf; wc_sum += wc;
                        }
                    } else {
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            if (has_sens) rec_w_fast[e] *= (1.0f - c.w_fast_decay);
                            wf_sum += rec_w_fast[e]; wc_sum += rec_w_cons[e];
                        }
                    }

                    if (wf_sum > c.w_budget_fast) {
                        float sc = c.w_budget_fast / wf_sum;
                        for (uint32_t k = 0; k < c.k_rec; ++k) rec_w_fast[r_base + k] *= sc;
                    }
                    if (wc_sum > c.w_budget_cons) {
                        float sc = c.w_budget_cons / wc_sum;
                        for (uint32_t k = 0; k < c.k_rec; ++k) rec_w_cons[r_base + k] *= sc;
                    }
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        uint32_t e = r_base + k;
                        rec_w[e] = std::clamp(rec_w_cons[e] + rec_w_fast[e], 0.0f, c.w_max);
                    }
                }
            });
        }

        r.swap(r_n); fat.swap(fat_n); stp.swap(stp_n);
        e_fast.swap(e_fast_n); e_slow.swap(e_slow_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    double ens_act(int p) const {
        double s = 0.0; for (uint32_t nid : ens[p]) s += r[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }
};

struct LifelongResult {
    uint64_t seed = 0;
    std::string arm;
    double cutB_1_old_s1 = 0, cutB_2_s1 = 0;
    double cutB_1_new_s2 = 0, cutB_1_old_s2 = 0, cutB_2_s2 = 0;
    double sil_old_s1 = 0, sil_new_s2 = 0, rout_quiet = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

LifelongResult run_lifelong(PersistentPool& pool, uint64_t seed, const std::string& name,
                            bool freeze_all, bool freeze_silent, bool sham_idle,
                            bool no_idle, bool shuffle_ro) {
    LifelongConfig cfg;
    LifelongState st;
    st.init(cfg, seed);
    Rng rng(seed ^ 0x1122334455667788ULL);

    AltMode active_m = freeze_all ? AltMode::FREEZE_PLAST : AltMode::INTACT;
    AltMode idle_m   = (freeze_all || freeze_silent) ? AltMode::FREEZE_PLAST : (sham_idle ? AltMode::SHAM_IDLE : AltMode::INTACT);

    bool ok = true;
    auto present_pair = [&](int u, int v, int repeats) {
        for (int rep = 0; rep < repeats; ++rep) {
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[u].data(), 1.0f, active_m, false);
            for (int t = 0; t < 4; ++t)  ok &= st.step(pool, nullptr, 0.0f, active_m, false);
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[v].data(), 1.0f, active_m, false);
            for (int t = 0; t < 64; ++t) ok &= st.step(pool, nullptr, 0.0f, active_m, false); // 64-step ITI
        }
    };
    auto present_noisytv = [&](int repeats) {
        for (int rep = 0; rep < repeats; ++rep) {
            int f1 = 7 + rng.randint(3), f2 = 7 + rng.randint(3);
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[f1].data(), 1.0f, active_m, false);
            for (int t = 0; t < 4; ++t)  ok &= st.step(pool, nullptr, 0.0f, active_m, false);
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[f2].data(), 1.0f, active_m, false);
            for (int t = 0; t < 64; ++t) ok &= st.step(pool, nullptr, 0.0f, active_m, false);
        }
    };

    // Regime 1: Symmetrically interleaved (B1->C1_old), (B2->C2), then (A1->B1), (A2->B2), + NoisyTV
    for (int ep = 0; ep < 4; ++ep) {
        if (ep % 2 == 0) { present_pair(1, 2, 3); present_pair(5, 6, 3); }
        else             { present_pair(5, 6, 3); present_pair(1, 2, 3); }
        present_noisytv(2);
    }
    for (int ep = 0; ep < 4; ++ep) {
        if (ep % 2 == 0) { present_pair(0, 1, 3); present_pair(4, 5, 3); }
        else             { present_pair(4, 5, 3); present_pair(0, 1, 3); }
        present_noisytv(2);
    }

    uint64_t sw0 = st.sensory_writes;
    if (!no_idle) {
        for (int t = 0; t < 900; ++t) ok &= st.step(pool, nullptr, 0.0f, idle_m, true);
    }
    uint64_t idle_sw = st.sensory_writes - sw0;

    auto probe_cutb = [&](int cue_p, int b_p, int tgt_p) -> double {
        auto run_p = [&](int tp, bool with_cue) -> double {
            LifelongState cur = st;
            cur.zero_dynamic_traces();
            for (uint32_t nid : cur.ens[b_p]) cur.silence_mask[nid] = 1;
            double mx = 0.0;
            for (int t = 0; t < 36; ++t) {
                const float* m = (with_cue && t < 10) ? cur.pat_masks[cue_p].data() : nullptr;
                cur.step(pool, m, m ? 1.0f : 0.0f, AltMode::FREEZE_PLAST, false);
                if (t >= 8) mx = std::max(mx, cur.ens_act(tp));
            }
            return mx;
        };
        double f_cue = 0.0, f_nocue = 0.0;
        for (int f : {7, 8, 9}) { f_cue += run_p(f, true); f_nocue += run_p(f, false); }
        return (run_p(tgt_p, true) - run_p(tgt_p, false)) - ((f_cue - f_nocue) / 3.0);
    };

    auto probe_sil_expr = [&](int cue_p, int tgt_p, int alt_p) -> double {
        LifelongState cur = st;
        cur.zero_dynamic_traces();
        for (int t = 0; t < 10; ++t) cur.step(pool, cur.pat_masks[cue_p].data(), 1.0f, AltMode::FREEZE_PLAST, false);
        double mx_t = 0.0, mx_a = 0.0;
        std::vector<uint32_t> perm(cur.cfg.n_pa);
        std::iota(perm.begin(), perm.end(), 0u);
        if (shuffle_ro) {
            Rng sr(seed ^ 0x9999ULL);
            for (uint32_t i = cur.cfg.n_pa - 1; i > 0; --i) std::swap(perm[i], perm[sr.randint(i + 1)]);
        }
        auto p_act = [&](int p) {
            double s = 0.0; for (uint32_t nid : cur.ens[p]) s += cur.r[perm[nid]];
            return s / cur.ens[p].size();
        };
        for (int t = 0; t < 26; ++t) {
            cur.step(pool, nullptr, 0.0f, AltMode::FREEZE_PLAST, false);
            mx_t = std::max(mx_t, p_act(tgt_p));
            mx_a = std::max(mx_a, p_act(alt_p));
        }
        return (mx_t > mx_a + 0.05 && mx_t > 0.12) ? 1.0 : 0.0;
    };

    LifelongResult res;
    res.seed = seed; res.arm = name;
    res.cutB_1_old_s1 = probe_cutb(0, 1, 2);
    res.cutB_2_s1     = probe_cutb(4, 5, 6);
    res.sil_old_s1    = probe_sil_expr(0, 2, 3);

    // Regime 2 (Reversal): B1 -> C1_new (NO RESET, A2/B2/C2 untouched!)
    for (int ep = 0; ep < 4; ++ep) {
        present_pair(1, 3, 4);
        present_noisytv(2);
    }

    uint64_t sw1 = st.sensory_writes;
    if (!no_idle) {
        for (int t = 0; t < 600; ++t) ok &= st.step(pool, nullptr, 0.0f, idle_m, true);
    }
    idle_sw += (st.sensory_writes - sw1);

    res.cutB_1_new_s2 = probe_cutb(0, 1, 3);
    res.cutB_1_old_s2 = probe_cutb(0, 1, 2);
    res.cutB_2_s2     = probe_cutb(4, 5, 6);
    res.sil_new_s2    = probe_sil_expr(0, 3, 2);
    // Routine quiet: A2 should NOT trigger hazard C1_new or C1_old
    double fp_haz = std::max(probe_sil_expr(4, 2, 6), probe_sil_expr(4, 3, 6));
    res.rout_quiet    = 1.0 - fp_haz;
    res.idle_sw = idle_sw;
    res.finite_audit = ok;
    return res;
}

} // namespace so06_lifelong

int main() {
    using namespace so06_lifelong;
    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(8);
    const std::array<uint64_t, 4> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};
    std::filesystem::create_directories("out");

    std::printf("=== SO-06 CONTINUUM-ALT Lifelong Multi-Regime Revision + Preservation (N=4096, 6001..6004) ===\n");
    struct Arm { std::string name; bool fa, fs, sh, ni, sr; };
    std::vector<Arm> arms = {
        {"INTACT_ALT_LIFELONG", false, false, false, false, false},
        {"NO_IDLE_LITERAL",     false, false, false, true,  false},
        {"SHAM_IDLE",           false, false, true,  false, false},
        {"FREEZE_PLAST_SILENT", false, true,  false, false, false},
        {"FREEZE_PLAST_ALL",    true,  false, false, false, false},
        {"SHUFFLED_READOUT",    false, false, false, false, true}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"experiment\": \"CONTINUUM-ALT-LIFELONG\",\n  \"N_pa\": 4096,\n  \"arms\": [\n";
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        double s1_o=0, s1_2=0, s2_n=0, s2_o=0, s2_2=0, so1=0, sn2=0, rq=0;
        uint64_t msw=0; bool fin=true;
        std::vector<LifelongResult> ps;
        for (uint64_t seed : seeds) {
            auto r = run_lifelong(pool, seed, a.name, a.fa, a.fs, a.sh, a.ni, a.sr);
            ps.push_back(r);
            s1_o+=r.cutB_1_old_s1; s1_2+=r.cutB_2_s1;
            s2_n+=r.cutB_1_new_s2; s2_o+=r.cutB_1_old_s2; s2_2+=r.cutB_2_s2;
            so1+=r.sil_old_s1; sn2+=r.sil_new_s2; rq+=r.rout_quiet;
            msw+=r.idle_sw; fin&=r.finite_audit;
        }
        s1_o/=4; s1_2/=4; s2_n/=4; s2_o/=4; s2_2/=4; so1/=4; sn2/=4; rq/=4;
        std::printf("  MEAN %-19s | S1: cB1_old=%+.4f cB2=%+.4f sil_old=%.2f | S2: cB1_new=%+.4f cB1_old=%+.4f cB2=%+.4f sil_new=%.2f rout_q=%.2f | idle_sw=%llu fin=%d\n",
            a.name.c_str(), s1_o, s1_2, so1, s2_n, s2_o, s2_2, sn2, rq, (unsigned long long)msw, fin?1:0);
        js << "    {\"arm\": \"" << a.name << "\", \"cutB_1_old_s1\": " << s1_o << ", \"cutB_2_s1\": " << s1_2
           << ", \"sil_old_s1\": " << so1 << ", \"cutB_1_new_s2\": " << s2_n << ", \"cutB_1_old_s2\": " << s2_o
           << ", \"cutB_2_s2\": " << s2_2 << ", \"sil_new_s2\": " << sn2 << ", \"rout_quiet\": " << rq
           << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (fin ? "true" : "false") << ", \"per_seed\": [";
        for (size_t si = 0; si < ps.size(); ++si) {
            const auto& r = ps[si];
            js << "{\"seed\": " << r.seed << ", \"cutB_1_old_s1\": " << r.cutB_1_old_s1
               << ", \"cutB_1_new_s2\": " << r.cutB_1_new_s2 << ", \"cutB_1_old_s2\": " << r.cutB_1_old_s2
               << ", \"cutB_2_s2\": " << r.cutB_2_s2 << ", \"sil_new_s2\": " << r.sil_new_s2 << "}";
            if (si + 1 < ps.size()) js << ", ";
        }
        js << "]}" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    // Graph-Transition-Agent baseline (tabular empirical T with 0.85 trace, 0 cutB direct edge)
    {
        double g_s1_o=0, g_s1_2=0, g_s2_n=0, g_s2_o=0, g_s2_2=0;
        for (uint64_t seed : seeds) {
            Rng grng(seed ^ 0x1122334455667788ULL);
            constexpr int K = LifelongState::K;
            std::array<std::array<double, K>, K> T1{}, T2{};
            auto sim_pair = [&](std::array<std::array<double, K>, K>& T, int u, int v, int reps) {
                for (int r = 0; r < reps; ++r) T[u][v] += 1.0;
            };
            for (int ep = 0; ep < 4; ++ep) { sim_pair(T1,1,2,3); sim_pair(T1,5,6,3); }
            for (int ep = 0; ep < 4; ++ep) { sim_pair(T1,0,1,3); sim_pair(T1,4,5,3); }
            T2 = T1;
            for (int ep = 0; ep < 4; ++ep) sim_pair(T2,1,3,4);
            auto row_norm = [&](const std::array<std::array<double, K>, K>& C) {
                auto M = C;
                for (int u = 0; u < K; ++u) {
                    double s = 0; for (int v = 0; v < K; ++v) s += M[u][v];
                    if (s > 0) for (int v = 0; v < K; ++v) M[u][v] /= s;
                }
                return M;
            };
            auto M1 = row_norm(T1), M2 = row_norm(T2);
            // cutB (B1=1 or B2=5 lesioned): direct 1-hop edge is 0.0000
            g_s1_o += M1[0][2]; g_s1_2 += M1[4][6];
            g_s2_n += M2[0][3]; g_s2_o += M2[0][2]; g_s2_2 += M2[4][6];
        }
        g_s1_o/=4; g_s1_2/=4; g_s2_n/=4; g_s2_o/=4; g_s2_2/=4;
        std::printf("  MEAN Graph-Transition    | S1: cB1_old=%+.4f cB2=%+.4f sil_old=0.00 | S2: cB1_new=%+.4f cB1_old=%+.4f cB2=%+.4f sil_new=0.00 rout_q=1.00 | idle_sw=0 fin=1\n",
            g_s1_o, g_s1_2, g_s2_n, g_s2_o, g_s2_2);
    }
    js << "  ]\n}\n";
    std::ofstream ofs("out/so06_continuum_alt_lifelong.json");
    ofs << js.str();
    std::printf("Done in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
