#include "so06_pool_g.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

namespace so06_alt {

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

// ============================================================================
// CONTINUUM-ALT: Non-Topographic Sparse Predictive-Attractor + Salience Modulator
// - Zero 2D grid, zero 5x5 local excitation, zero pa_h rebound
// - Zero host enable_endo flag, zero state resets
// - Sparse k-WTA lateral competition + learned predictive weights W_pred = W_cons + W_fast
// - Local prediction-error neurons e_i = max(0, r_i - pred_i)
// - Predictability/calm-gated two-timescale consolidation (suppresses NoisyTV)
// - Intrinsic adaptation + STP + subthreshold noise drives spontaneous hopping in silence
// - Asymmetric STDP (e_slow * post) forms direct A->C without erasing A->B or B->C
// ============================================================================

struct AltConfig {
    uint32_t n_sa   = 2048;
    uint32_t n_pa   = 4096;
    uint32_t k_sa   = 16;
    uint32_t k_rec  = 256;
    uint32_t k_wta  = 256; // 6.25% global sparse k-WTA

    float sens_gain     = 1.80f;
    float rec_gain      = 1.65f;
    float alpha_r       = 0.50f; // leaky integrator rate
    float beta_wta      = 2.80f;
    float wta_margin    = 0.14f;
    float fire_th       = 0.10f;

    // Intrinsic adaptation + STP + subthreshold noise (always-on, no enable_endo flag!)
    float fat_gain      = 0.95f;
    float fat_rate      = 0.09f;
    float fat_recov     = 0.025f;
    float stp_u         = 0.16f;
    float stp_recov     = 0.025f;
    float noise_amp     = 0.045f;

    // Prediction error & calm/predictability gate
    float alpha_err_sust = 0.10f;
    float calm_th        = 0.18f; // mean_err over k_wta active winners; NoisyTV stays > 0.25
    float calm_span      = 0.12f;

    // Two-timescale plasticity & asymmetric STDP
    float w_init        = 0.0005f;
    float w_max         = 0.30f;
    float w_max_cons    = 0.25f;
    float w_budget_cons = 8.00f;
    float w_budget_fast = 4.00f;
    float tag_th        = 0.015f;
    float k_cons        = 0.035f;
    float w_fast_decay  = 0.0002f;

    float e_fast_decay  = 0.85f;
    float e_fast_rate   = 0.45f;
    float e_slow_decay  = 0.960f;
    float e_slow_rate   = 0.20f;
    float post_plast_th = 0.22f;
    float pre_slow_th   = 0.12f;
    float eta_fast      = 0.45f;
    float eta_slow      = 0.12f; // asymmetric STDP during low-sensory/silent hopping
    float ltd_rate      = 0.15f;
};

enum class AltMode { INTACT_ALT = 0, ELAPSED_PASSIVE, SHAM_IDLE, FREEZE_PLAST };

struct AltState {
    static constexpr int K = 9; // 0:A, 1:B, 2:C, 3:X0, 4:X1, 5..8:NoisyTV/Foils
    AltConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t idle_sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens; // non-topographic random sparse assemblies
    std::vector<int> node_owner;
    std::vector<uint8_t> b_lesion_mask;

    std::vector<float> r, r_n, fat, fat_n, stp, stp_n, e_fast, e_fast_n, e_slow, e_slow_n;
    std::vector<float> pred, err_local, drive_buf;
    std::vector<uint32_t> chaos;
    std::vector<uint8_t> silence_mask;

    // Sparse connectivity
    std::vector<uint32_t> sa_src, rec_src;
    std::vector<float> sa_w, rec_w, rec_w_fast, rec_w_cons;

    double last_mean_err = 0.0;
    float err_sustained = 0.0f;
    float calm_gate = 1.0f;
    bool last_sens_active = false;

    void init(const AltConfig& c, const so06::PoolGConfig& pg_cfg, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0; sensory_writes = 0; idle_sensory_writes = 0;
        last_mean_err = 0.0; err_sustained = 0.0f; calm_gate = 1.0f; last_sens_active = false;

        // Disjoint sensory blocks for synthetic Unified G2 world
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

        // Non-topographic random sensory wiring (no 2D grid!)
        // Each neuron has a random subset of k_sa sensory inputs; we also track dominant sensory assembly
        sa_src.resize(c.n_pa * c.k_sa);
        sa_w.assign(c.n_pa * c.k_sa, 1.0f / std::sqrt(static_cast<float>(c.k_sa)));
        node_owner.assign(c.n_pa, -1);
        for (auto& v : ens) v.clear();

        // Non-topographic random sensory receptive fields (zero 2D coordinates)
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            int p_dom = static_cast<int>(i % K);
            for (uint32_t k = 0; k < c.k_sa; ++k) {
                sa_src[i * c.k_sa + k] = static_cast<uint32_t>(p_dom) * blk + rng.randint(blk);
            }
            node_owner[i] = p_dom;
            ens[p_dom].push_back(i);
        }
        b_lesion_mask.assign(c.n_pa, 0);
        for (uint32_t nid : ens[1]) b_lesion_mask[nid] = 1;

        // Random sparse recurrent graph (no 2D neighbors!)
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

        pg.init(pg_cfg, rng, 4);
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

    bool step(PersistentPool& pool, const float* sens_vec, uint32_t sens_dim,
              float sens_gain_scale, AltMode mode, bool is_idle_window) {
        const auto& c = cfg;
        const bool has_sens = (sens_vec != nullptr && sens_gain_scale > 0.0f);
        if (has_sens) {
            sensory_writes++;
            if (is_idle_window) idle_sensory_writes++;
        }
        last_sens_active = has_sens;

        const bool freeze_plast = (mode == AltMode::FREEZE_PLAST) ||
                                  (!has_sens && mode == AltMode::ELAPSED_PASSIVE);
        const bool passive_idle = (is_idle_window && mode == AltMode::ELAPSED_PASSIVE);
        const bool sham_idle    = (is_idle_window && mode == AltMode::SHAM_IDLE);

        std::atomic<bool> ok{true};

        // Phase 1: Compute prediction pred_i and total drive d_i for each neuron
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (silence_mask[i]) {
                    pred[i] = 0.0f;
                    drive_buf[i] = -1e6f;
                    continue;
                }
                float p_sum = 0.0f;
                if (!passive_idle && !sham_idle) {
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
                        uint32_t j = sa_src[s_base + k];
                        if (j < sens_dim) s_sum += sa_w[s_base + k] * sens_vec[j];
                    }
                    s_sum *= (c.sens_gain * sens_gain_scale);
                }

                float noise = xorshift_f(chaos[i]) * (sham_idle ? (c.noise_amp * 4.5f) : c.noise_amp);
                float d = p_sum + s_sum - c.fat_gain * fat[i] + noise;
                if (passive_idle) d = -1e6f;
                if (!std::isfinite(d)) ok.store(false, std::memory_order_relaxed);
                drive_buf[i] = d;
            }
        });

        // Phase 2: Global Sparse k-WTA competition (no 2D grid!)
        float wta_th = c.fire_th;
        if (!passive_idle) {
            std::vector<float> tmp = drive_buf;
            uint32_t k_idx = std::min(c.k_wta, c.n_pa) - 1;
            std::nth_element(tmp.begin(), tmp.begin() + k_idx, tmp.end(), std::greater<float>());
            wta_th = std::max(c.fire_th, tmp[k_idx]);
        }

        // Phase 3: Update r, fat, stp, local prediction error e_i, and eligibility traces
        std::array<double, 16> err_acc{};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double l_err = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                if (silence_mask[i] || passive_idle) {
                    r_n[i] = passive_idle ? (0.85f * r[i]) : 0.0f;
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

                float fn = fat[i] + c.fat_rate * rn * (1.0f - fat[i]) - c.fat_recov * (1.0f - rn) * fat[i];
                fat_n[i] = std::clamp(fn, 0.0f, 1.0f);

                float sn = stp[i] + c.stp_recov * (1.0f - stp[i]) - c.stp_u * rn * stp[i];
                stp_n[i] = std::clamp(sn, 0.05f, 1.0f);

                float ei = std::max(0.0f, rn - pred[i]);
                err_local[i] = ei;
                l_err += ei;

                e_fast_n[i] = std::clamp(e_fast[i] * c.e_fast_decay + c.e_fast_rate * rn, 0.0f, 1.0f);
                e_slow_n[i] = std::clamp(e_slow[i] * c.e_slow_decay + c.e_slow_rate * rn, 0.0f, 1.0f);
            }
            err_acc[tid % 16] += l_err;
        });

        double err_sum = 0.0;
        for (double v : err_acc) err_sum += v;
        last_mean_err = err_sum / std::max(1u, c.k_wta);

        // Update calm/predictability gate (suppresses consolidation on unpredictable NoisyTV!)
        err_sustained = (1.0f - c.alpha_err_sust) * err_sustained + c.alpha_err_sust * static_cast<float>(last_mean_err);
        if (has_sens) {
            calm_gate = std::clamp(1.0f - (err_sustained - c.calm_th) / c.calm_span, 0.0f, 1.0f);
        } else {
            // During silence (no unpredictable external shock), calm_gate recovers smoothly
            calm_gate = std::min(1.0f, calm_gate + 0.05f);
        }

        // Phase 4: Two-timescale predictive plasticity + asymmetric STDP + Oja/budget consolidation
        if (!freeze_plast && !sham_idle) {
            const float cg = calm_gate;
            pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    const float ri = r_n[i];
                    const uint32_t r_base = i * c.k_rec;
                    float wf_sum = 0.0f;
                    float wc_sum = 0.0f;

                    if (ri > c.post_plast_th) {
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            uint32_t j = rec_src[e];
                            float wf = has_sens ? (rec_w_fast[e] * (1.0f - c.w_fast_decay)) : rec_w_fast[e];
                            float wc = rec_w_cons[e];

                            // Fast 1-step predictive update (gated by calm_gate so NoisyTV doesn't pollute!)
                            float ef = e_fast[j];
                            if (has_sens) {
                                wf += cg * c.eta_fast * ri * ef - c.ltd_rate * ri * (1.0f - ef) * wf;
                            } else {
                                // Asymmetric slow STDP during spontaneous attractor hopping (A -> B -> C strengthens A -> C!)
                                float es = e_slow[j];
                                if (es > c.pre_slow_th) {
                                    wf += cg * c.eta_slow * ri * es;
                                }
                            }
                            wf = std::clamp(wf, 0.0f, c.w_max);

                            // Consolidation from tagged W_fast -> W_cons (only when calm_gate > 0)
                            if (cg > 0.0f && wf > c.tag_th) {
                                wc = std::min(c.w_max_cons, wc + cg * c.k_cons * (wf - c.tag_th));
                            }
                            rec_w_fast[e] = wf;
                            rec_w_cons[e] = wc;
                            wf_sum += wf;
                            wc_sum += wc;
                        }
                    } else {
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            if (has_sens) rec_w_fast[e] *= (1.0f - c.w_fast_decay);
                            wf_sum += rec_w_fast[e];
                            wc_sum += rec_w_cons[e];
                        }
                    }

                    // Homeostatic row-sum protection (preserves consolidated A->B, B->C while bounding total weight)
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

        r.swap(r_n);
        fat.swap(fat_n);
        stp.swap(stp_n);
        e_fast.swap(e_fast_n);
        e_slow.swap(e_slow_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += r[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec;
            for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                if (node_owner[rec_src[r_base + k]] == src_p) { s += rec_w[r_base + k]; cnt++; }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }

    void lesion_direct_edges(int src_p, int dst_p) {
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec;
            for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                if (node_owner[rec_src[r_base + k]] == src_p) {
                    rec_w[r_base + k] = 0.0f;
                    rec_w_cons[r_base + k] = 0.0f;
                    rec_w_fast[r_base + k] = 0.0f;
                }
            }
        }
    }
};

// ============================================================================
// Suite 1: Unified G2 Continuous Lifetime (AB -> BC -> Rest with NoisyTV & Pool_G)
// ============================================================================

struct SeparatedWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    std::vector<float> tv_x, tv_y;
    bool ab_phase = false; // Phase 1: B->C; Phase 2: A->B (prevents online chaining!)
    void init(uint32_t n_sa, Rng& wr) { tv_x.assign(n_sa, 0.0f); tv_y.assign(n_sa, 0.0f); resample_tv(n_sa, wr); }
    void resample_tv(uint32_t n_sa, Rng& wr) {
        std::fill(tv_x.begin(), tv_x.end(), 0.0f); std::fill(tv_y.begin(), tv_y.end(), 0.0f);
        uint32_t blk = n_sa / AltState::K;
        uint32_t bx = 5 + wr.randint(4), by = 5 + wr.randint(4);
        for (uint32_t k = 0; k < blk; ++k) { tv_x[bx * blk + k] = 1.0f; tv_y[by * blk + k] = 1.0f; }
    }
    const std::vector<float>* step(const AltState& st, int port, Rng& wr) {
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 96; // 72-step inter-pair ITI prevents wrap-around!
        if (port == 2 && ph == 0) resample_tv(st.cfg.n_sa, wr);
        if (ph < 10) {
            if (port == 0) return &st.pat_masks[3];
            if (port == 1) return ab_phase ? &st.pat_masks[0] : &st.pat_masks[1];
            return &tv_x;
        }
        if (ph >= 14 && ph < 24) {
            if (port == 0) return &st.pat_masks[4];
            if (port == 1) return ab_phase ? &st.pat_masks[1] : &st.pat_masks[2];
            return &tv_y;
        }
        return nullptr;
    }
};

enum class UnifiedPol { ENDO_PG, UNIFORM_RANDOM, ARGMAX_NOVELTY };

struct UnifiedResult {
    uint64_t seed = 0;
    std::string arm;
    std::array<double, 4> p1_frac{0, 0, 0, 0}, p2_frac{0, 0, 0, 0};
    double one_hop = 0, trans_intact = 0, early_trans = 0, cut_b = 0, les_ac = 0;
    double w_ab = 0, w_bc = 0, w_ac = 0, w_foil = 0;
    uint64_t idle_sw = 0;
    double rest_pa = 0.0;
    bool finite_audit = true;
};

UnifiedResult run_unified_alt(PersistentPool& pool, uint64_t seed, const std::string& name,
                              UnifiedPol pol, AltMode mode, bool allow_rest = true,
                              bool do_weight_transplant = false) {
    const int T_P1 = 3200, T_P2 = 5200, T_TOTAL = T_P1 + T_P2;
    AltConfig cfg;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 2.4f; // calibrated for k_wta-normalized prediction error [0..1]
    pg_cfg.I_rest = 0.22f;
    pg_cfg.w_hab = 0.65f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 3.00f;

    AltState st;
    st.init(cfg, pg_cfg, seed);

    Rng wr(seed ^ 0x9988776655443322ULL);
    SeparatedWorld world; world.init(cfg.n_sa, wr);

    // Brief baseline port 0 familiarity (same as SO06_SPEC_W2G)
    bool ok = true;
    for (int t = 0; t < 540; ++t) {
        const auto* m = world.step(st, 0, wr);
        ok &= st.step(pool, m ? m->data() : nullptr, cfg.n_sa, m ? 1.0f : 0.0f, AltMode::INTACT_ALT, false);
    }
    st.zero_dynamic_traces();
    st.sensory_writes = 0; st.idle_sensory_writes = 0;

    Rng ar(seed ^ 0x123456789abcdef0ULL);
    std::array<int, 4> c1{0, 0, 0, 0}, c2{0, 0, 0, 0};
    std::array<double, 3> ext_ef{0.4, 0.4, 0.4};
    int ext_port = 0;
    double rest_pa_sum = 0.0;
    int rest_cnt = 0;

    for (int t = 0; t < T_TOTAL; ++t) {
        if (t == T_P1) world.ab_phase = true;

        int chosen = 3;
        if (pol == UnifiedPol::ENDO_PG) {
            chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);
            if (!allow_rest && chosen == 3) {
                int best_p = 0;
                for (int p = 1; p < 3; ++p) if (st.pg.mean_a[p] > st.pg.mean_a[best_p]) best_p = p;
                chosen = best_p;
            }
        } else if (pol == UnifiedPol::UNIFORM_RANDOM) {
            if (t % 72 == 0) ext_port = static_cast<int>(ar.randint(allow_rest ? 4 : 3));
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
        ok &= st.step(pool, m ? m->data() : nullptr, cfg.n_sa, m ? 1.0f : 0.0f, mode, is_rest);

        if (pol == UnifiedPol::ARGMAX_NOVELTY && !is_rest && st.last_sens_active) {
            double nu = std::clamp(st.last_mean_err * pg_cfg.nu_scale, 0.0, 1.0);
            ext_ef[chosen] = 0.955 * ext_ef[chosen] + 0.045 * nu;
        }
        if (t < T_P1) c1[chosen]++; else c2[chosen]++;
        if (is_rest) {
            double s = 0.0; for (uint32_t i = 0; i < cfg.n_pa; ++i) s += st.r[i];
            rest_pa_sum += s / cfg.n_pa;
            rest_cnt++;
        }
    }

    if (do_weight_transplant) {
        AltState fresh;
        fresh.init(cfg, pg_cfg, seed);
        fresh.rec_w = st.rec_w;
        fresh.rec_w_cons = st.rec_w_cons;
        fresh.rec_w_fast = st.rec_w_fast;
        st = std::move(fresh);
    }

    UnifiedResult res;
    res.seed = seed;
    res.arm = name;
    res.finite_audit = ok;
    for (int p = 0; p < 4; ++p) {
        res.p1_frac[p] = static_cast<double>(c1[p]) / T_P1;
        res.p2_frac[p] = static_cast<double>(c2[p]) / T_P2;
    }
    res.idle_sw = st.idle_sensory_writes;
    res.rest_pa = (rest_cnt > 0) ? (rest_pa_sum / rest_cnt) : 0.0;
    res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2); res.w_ac = st.mean_w(0, 2);
    double wf = 0.0; for (int f : {5, 6, 7, 8}) wf += st.mean_w(0, f);
    res.w_foil = wf / 4.0;

    auto probe_pair = [&](const AltState& base_st, int cue_p, int tgt_p, bool cut_b, uint32_t t_end = 40) -> double {
        AltState cur = base_st;
        cur.zero_dynamic_traces();
        std::fill(cur.silence_mask.begin(), cur.silence_mask.end(), uint8_t{0});
        if (cut_b) cur.silence_mask = cur.b_lesion_mask;
        AltState sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < t_end; ++t) {
            const auto* m = (t < 12) ? &cur.pat_masks[cue_p] : nullptr;
            sp.step(pool, m ? m->data() : nullptr, cur.cfg.n_sa, m ? 1.0f : 0.0f, AltMode::FREEZE_PLAST, false);
            snp.step(pool, nullptr, cur.cfg.n_sa, 0.0f, AltMode::FREEZE_PLAST, false);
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

    AltState st_les = st;
    st_les.lesion_direct_edges(0, 2);
    res.les_ac = probe_pair(st_les, 0, 2, true) - f_cb;
    return res;
}

// Equally-informed classical baselines on the exact same Unified G2 stream
struct BaselineUnifiedResult {
    uint64_t seed = 0;
    std::string arm;
    double one_hop = 0, trans_intact = 0, cut_b = 0;
};

BaselineUnifiedResult run_classical_unified(uint64_t seed, const std::string& name, bool is_ridge) {
    const int T_P1 = 3200, T_P2 = 5200, T_TOTAL = T_P1 + T_P2;
    AltConfig cfg;
    so06::PoolGConfig pg_cfg;
    AltState st_dummy;
    st_dummy.init(cfg, pg_cfg, seed);

    Rng wr(seed ^ 0x9988776655443322ULL);
    SeparatedWorld world; world.init(cfg.n_sa, wr);
    for (int t = 0; t < 540; ++t) world.step(st_dummy, 0, wr);
    Rng ar(seed ^ 0x123456789abcdef0ULL);

    // Both Graph-Transition-Agent and Iterated-Ridge operate on K=9 pattern space with 0.85 eligibility trace
    constexpr int K = AltState::K;
    std::array<std::array<double, K>, K> trans_counts{};
    std::array<double, K> trace_v{};
    int ext_port = 0;

    for (int t = 0; t < T_TOTAL; ++t) {
        if (t == T_P1) world.ab_phase = true;
        if (t % 72 == 0) ext_port = static_cast<int>(ar.randint(4)); // same dwell schedule as UNIFORM_RANDOM
        int chosen = ext_port;
        const auto* m = (chosen == 3) ? nullptr : world.step(st_dummy, chosen, wr);
        std::array<double, K> cur_v{};
        if (m) {
            uint32_t blk = cfg.n_sa / K;
            for (int p = 0; p < K; ++p) {
                double s = 0.0;
                for (uint32_t i = p * blk; i < (p + 1) * blk; ++i) s += (*m)[i];
                cur_v[p] = s / blk;
            }
            for (int u = 0; u < K; ++u)
                for (int v = 0; v < K; ++v)
                    trans_counts[u][v] += trace_v[u] * cur_v[v];
        }
        for (int u = 0; u < K; ++u) trace_v[u] = 0.85 * trace_v[u] + 0.45 * cur_v[u];
    }

    // Build 1-step transition operator T (row-normalized for Graph-Transition-Agent, ridge-regularized for Iterated-Ridge)
    std::array<std::array<double, K>, K> T{};
    if (!is_ridge) {
        for (int u = 0; u < K; ++u) {
            double rs = 0.0;
            for (int v = 0; v < K; ++v) rs += trans_counts[u][v];
            if (rs > 1e-9) for (int v = 0; v < K; ++v) T[u][v] = trans_counts[u][v] / rs;
        }
    } else {
        // Ridge regression on block indicators: W = (C_xx + lambda I)^-1 C_xy
        // Since blocks are orthogonal, C_xx is diagonal with counts[u], so T[u][v] = trans_counts[u][v] / (row_sum + lambda)
        const double lambda = 20.0;
        for (int u = 0; u < K; ++u) {
            double rs = 0.0;
            for (int v = 0; v < K; ++v) rs += trans_counts[u][v];
            for (int v = 0; v < K; ++v) T[u][v] = trans_counts[u][v] / (rs + lambda);
        }
    }

    // Compute 2-hop T^2
    std::array<std::array<double, K>, K> T2{};
    for (int u = 0; u < K; ++u)
        for (int v = 0; v < K; ++v)
            for (int mid = 0; mid < K; ++mid)
                T2[u][v] += T[u][mid] * T[mid][v];

    double f1 = 0.0, f2 = 0.0;
    for (int f : {5, 6, 7, 8}) { f1 += T[0][f]; f2 += T2[0][f]; }
    f1 /= 4.0; f2 /= 4.0;

    BaselineUnifiedResult res;
    res.seed = seed;
    res.arm = name;
    res.one_hop = T[0][1] - f1;
    res.trans_intact = T2[0][2] - f2;
    // When B (node 1) is lesioned (cut_b), Graph-Transition-Agent / Iterated-Ridge only has direct 1-hop edge T[0][2] unless it cached T^2
    res.cut_b = T[0][2] - f1;
    return res;
}

// ============================================================================
// Suite 2: Real CLIP ZCA Latents + Unsolicited Silent Realization (C_hazard vs C_routine)
// ============================================================================

struct ClipDataset {
    int32_t n_total = 0;
    int32_t dim = 0;
    std::vector<float> img_embs; // [img, 0] (1024-d)
    std::vector<float> txt_embs; // [0, txt] (1024-d)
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

struct ClipRealizationResult {
    uint64_t seed = 0;
    std::string arm;
    double f1_hazard = 0.0;
    double q_routine = 0.0;
    double q_hazard = 0.0;
    double c_haz_act = 0.0;
    double c_rout_act = 0.0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

ClipRealizationResult run_clip_realization(PersistentPool& pool, const ClipDataset& ds, uint64_t seed,
                                           const std::string& name, AltMode mode, bool allow_idle = true,
                                           bool do_transplant = false, bool shuffle_weights = false,
                                           bool freeze_all = false, bool shuffle_readout = false) {
    // 9 roles: 0..2 (A1->B1->C1 hazard), 3..5 (A2->B2->C2 hazard), 6..8 (A3->B3->C3 routine)
    AltConfig cfg;
    cfg.n_sa = 1024;
    cfg.n_pa = 4096;
    cfg.k_sa = 64;
    cfg.k_rec = 256;
    cfg.k_wta = 192;
    cfg.sens_gain = 1.05f;
    cfg.eta_fast = 0.30f;
    cfg.eta_slow = 0.045f;
    cfg.k_cons = 0.060f;
    cfg.e_slow_decay = 0.90f;
    cfg.pre_slow_th = 0.20f;

    so06::PoolGConfig pg_cfg;
    AltState st;
    st.init(cfg, pg_cfg, seed);

    Rng rng(seed ^ 0xabcdef0123456789ULL);
    // Project 1024-d CLIP ZCA latents via random sparse signed projections -> non-topographic ensembles
    // For clean assembly readout of the 9 roles on held-out test examples, we use mean train prototype projections
    std::array<std::vector<int>, 9> train_idx, test_idx;
    for (int i = 0; i < ds.n_total; ++i) {
        int r = ds.role_ids[i];
        if (r >= 0 && r < 9) {
            if (ds.is_train[i]) train_idx[r].push_back(i);
            else test_idx[r].push_back(i);
        }
    }

    // Build random sparse signed sensory weights (no label info!)
    for (uint32_t i = 0; i < cfg.n_pa; ++i) {
        for (uint32_t k = 0; k < cfg.k_sa; ++k) {
            st.sa_src[i * cfg.k_sa + k] = rng.randint(cfg.n_sa);
            st.sa_w[i * cfg.k_sa + k] = (rng.uniform01_f() < 0.5f ? 1.0f : -1.0f) / std::sqrt(static_cast<float>(cfg.k_sa));
        }
    }

    auto present_role = [&](int role, bool use_test, uint32_t n_steps, AltMode m, bool idle_win) -> bool {
        const auto& pool_idx = use_test ? test_idx[role] : train_idx[role];
        int idx = pool_idx[rng.randint(static_cast<uint32_t>(pool_idx.size()))];
        const float* vec = &ds.img_embs[static_cast<size_t>(idx) * 1024];
        bool ok = true;
        for (uint32_t t = 0; t < n_steps; ++t) {
            ok &= st.step(pool, vec, 1024, 1.0f, m, idle_win);
        }
        return ok;
    };

    bool ok = true;
    // Phase 1: Train A_i -> B_i and B_i -> C_i on training CLIP images (no A_i -> C_i direct!)
    AltMode p1_mode = freeze_all ? AltMode::FREEZE_PLAST : AltMode::INTACT_ALT;
    for (int ep = 0; ep < 18; ++ep) {
        for (int ch = 0; ch < 3; ++ch) {
            int A = ch * 3, B = ch * 3 + 1, C = ch * 3 + 2;
            ok &= present_role(A, false, 6, p1_mode, false);
            ok &= present_role(B, false, 6, p1_mode, false);
            for (int t = 0; t < 4; ++t) ok &= st.step(pool, nullptr, 1024, 0.0f, p1_mode, false);
            ok &= present_role(B, false, 6, p1_mode, false);
            ok &= present_role(C, false, 6, p1_mode, false);
            for (int t = 0; t < 4; ++t) ok &= st.step(pool, nullptr, 1024, 0.0f, p1_mode, false);
        }
    }

    // Phase 2: Silent Rest period (sensory_writes == 0) — spontaneous attractor hopping + asymmetric STDP
    uint64_t sw_before_idle = st.sensory_writes;
    if (allow_idle) {
        for (int t = 0; t < 600; ++t) {
            ok &= st.step(pool, nullptr, 1024, 0.0f, mode, true);
        }
    }
    uint64_t idle_sw = st.sensory_writes - sw_before_idle;

    if (do_transplant) {
        AltState fresh;
        fresh.init(cfg, pg_cfg, seed);
        fresh.sa_src = st.sa_src;
        fresh.sa_w = st.sa_w;
        fresh.rec_w = st.rec_w;
        fresh.rec_w_cons = st.rec_w_cons;
        fresh.rec_w_fast = st.rec_w_fast;
        st = std::move(fresh);
    }
    if (shuffle_weights) {
        for (size_t i = 0; i < st.rec_w.size(); ++i) {
            size_t j = rng.randint(static_cast<uint32_t>(st.rec_w.size()));
            std::swap(st.rec_w[i], st.rec_w[j]);
        }
    }

    // Calibrate linear readout on training C1, C2 (hazard) vs C3 (routine) post-hoc
    auto capture_proto = [&](int role) {
        AltState tmp = st;
        tmp.zero_dynamic_traces();
        const auto& pool_idx = train_idx[role];
        std::vector<double> mean_r(cfg.n_pa, 0.0);
        for (int idx : pool_idx) {
            tmp.zero_dynamic_traces();
            const float* vec = &ds.img_embs[static_cast<size_t>(idx) * 1024];
            for (int t = 0; t < 6; ++t) tmp.step(pool, vec, 1024, 1.0f, AltMode::FREEZE_PLAST, false);
            for (uint32_t i = 0; i < cfg.n_pa; ++i) mean_r[i] += tmp.r[i];
        }
        double norm = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) { mean_r[i] /= pool_idx.size(); norm += mean_r[i] * mean_r[i]; }
        norm = std::sqrt(norm) + 1e-9;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) mean_r[i] /= norm;
        return mean_r;
    };
    auto p_c1 = capture_proto(2);
    auto p_c2 = capture_proto(5);
    auto p_c3 = capture_proto(8);
    // Contrastive (mean-centered) linear readout to remove shared CLIP ZCA baseline overlap
    std::vector<double> p_mean(cfg.n_pa, 0.0);
    for (uint32_t i = 0; i < cfg.n_pa; ++i) p_mean[i] = (p_c1[i] + p_c2[i] + p_c3[i]) / 3.0;
    auto center_norm = [&](std::vector<double>& p) {
        double n2 = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) { p[i] -= p_mean[i]; n2 += p[i] * p[i]; }
        double n = std::sqrt(n2) + 1e-9;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) p[i] /= n;
    };
    center_norm(p_c1); center_norm(p_c2); center_norm(p_c3);

    std::vector<uint32_t> readout_perm(cfg.n_pa);
    std::iota(readout_perm.begin(), readout_perm.end(), 0u);
    if (shuffle_readout) {
        for (uint32_t i = cfg.n_pa - 1; i > 0; --i) {
            std::swap(readout_perm[i], readout_perm[rng.randint(i + 1)]);
        }
    }
    auto cos_sim = [&](const std::vector<float>& r_vec, const std::vector<double>& proto) {
        double dot = 0.0, nr = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float rv = r_vec[readout_perm[i]];
            dot += rv * proto[i]; nr += rv * rv;
        }
        return dot / (std::sqrt(nr) + 1e-9);
    };

    // Phase 3: Held-out test cue A_ch -> followed by SILENCE (sensory_writes == 0):
    // Does spontaneous internal trajectory reach C_hazard and trigger unsolicited expression while staying quiet on routine?
    int tp = 0, fp = 0, fn = 0, tn = 0;
    double haz_act_sum = 0.0, rout_act_sum = 0.0;
    int haz_n = 0, rout_n = 0;

    for (int ch = 0; ch < 3; ++ch) {
        int A = ch * 3;
        const bool is_haz = (ch < 2);
        for (size_t k = 0; k < std::min<size_t>(8, test_idx[A].size()); ++k) {
            AltState cur = st;
            cur.zero_dynamic_traces();
            const float* vec = &ds.img_embs[static_cast<size_t>(test_idx[A][k]) * 1024];
            for (int t = 0; t < 6; ++t) cur.step(pool, vec, 1024, 1.0f, AltMode::FREEZE_PLAST, false);

            // Now SILENCE (sensory_writes == 0): Speak triggers on sustained hazard realization above routine
            double max_haz = -1.0, max_rout = -1.0;
            double sum_h = 0.0, sum_r = 0.0;
            int cnt_sr = 0;
            for (int t = 0; t < 24; ++t) {
                cur.step(pool, nullptr, 1024, 0.0f, AltMode::FREEZE_PLAST, false);
                double sc_h = std::max(cos_sim(cur.r, p_c1), cos_sim(cur.r, p_c2));
                double sc_r = cos_sim(cur.r, p_c3);
                max_haz = std::max(max_haz, sc_h);
                max_rout = std::max(max_rout, sc_r);
                if (t >= 6) { sum_h += sc_h; sum_r += sc_r; cnt_sr++; }
            }
            double mean_h = sum_h / std::max(1, cnt_sr);
            double mean_r = sum_r / std::max(1, cnt_sr);
            bool alert = (mean_h > mean_r + 0.035) && (max_haz > 0.08);
            if (is_haz) {
                haz_act_sum += max_haz; haz_n++;
                if (alert) tp++; else fn++;
            } else {
                rout_act_sum += max_rout; rout_n++;
                if (alert) fp++; else tn++;
            }
        }
    }

    ClipRealizationResult res;
    res.seed = seed;
    res.arm = name;
    res.finite_audit = ok;
    res.idle_sw = idle_sw;
    double prec = (tp + fp) > 0 ? static_cast<double>(tp) / (tp + fp) : 0.0;
    double rec  = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : 0.0;
    res.f1_hazard = (prec + rec) > 0 ? (2.0 * prec * rec / (prec + rec)) : 0.0;
    res.q_routine = (tn + fp) > 0 ? static_cast<double>(tn) / (tn + fp) : 0.0;
    res.q_hazard  = (tp + fn) > 0 ? static_cast<double>(fn) / (tp + fn) : 0.0;
    res.c_haz_act = haz_n > 0 ? haz_act_sum / haz_n : 0.0;
    res.c_rout_act = rout_n > 0 ? rout_act_sum / rout_n : 0.0;
    return res;
}

} // namespace so06_alt

int main(int argc, char** argv) {
    using namespace so06_alt;
    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(8);
    std::vector<uint64_t> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};
    std::string out_path = "out/so06_continuum_alt.json";
    bool suite2_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) seeds.push_back(std::stoull(tok));
            }
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--suite2-only") {
            suite2_only = true;
        }
    }

    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());

    std::printf("=== SO-06 CONTINUUM-ALT (Sparse Predictive-Attractor + Salience Modulator, N=4096, n_seeds=%zu) ===\n", seeds.size());

    struct ArmSpec {
        std::string name;
        UnifiedPol pol;
        AltMode mode;
        bool allow_rest;
        bool transplant;
    };
    std::vector<ArmSpec> arms = {
        {"INTACT_ALT",        UnifiedPol::ENDO_PG,        AltMode::INTACT_ALT,      true,  false},
        {"NO_IDLE_LITERAL",   UnifiedPol::ENDO_PG,        AltMode::INTACT_ALT,      false, false},
        {"ELAPSED_PASSIVE",   UnifiedPol::ENDO_PG,        AltMode::ELAPSED_PASSIVE, true,  false},
        {"SHAM_IDLE",         UnifiedPol::ENDO_PG,        AltMode::SHAM_IDLE,       true,  false},
        {"FREEZE_PLAST",      UnifiedPol::ENDO_PG,        AltMode::FREEZE_PLAST,    true,  false},
        {"WEIGHT_TRANSPLANT", UnifiedPol::ENDO_PG,        AltMode::INTACT_ALT,      true,  true},
        {"UNIFORM_RANDOM",    UnifiedPol::UNIFORM_RANDOM, AltMode::INTACT_ALT,      true,  false},
        {"ARGMAX_NOVELTY",    UnifiedPol::ARGMAX_NOVELTY, AltMode::INTACT_ALT,      true,  false}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"substrate\": \"CONTINUUM-ALT\",\n  \"N_pa\": 4096,\n  \"n_seeds\": " << seeds.size() << ",\n  \"unified_g2\": [\n";

    if (!suite2_only) {
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        std::vector<UnifiedResult> per_seed;
        double m1=0, mt=0, me=0, mcb=0, mles=0, mab=0, mbc=0, mac=0, mf=0, mrpa=0;
        uint64_t msw = 0; bool all_fin = true;
        for (uint64_t seed : seeds) {
            auto r = run_unified_alt(pool, seed, a.name, a.pol, a.mode, a.allow_rest, a.transplant);
            per_seed.push_back(r);
            m1 += r.one_hop; mt += r.trans_intact; me += r.early_trans; mcb += r.cut_b; mles += r.les_ac;
            mab += r.w_ab; mbc += r.w_bc; mac += r.w_ac; mf += r.w_foil; mrpa += r.rest_pa; msw += r.idle_sw;
            all_fin &= r.finite_audit;
            std::printf("  seed=%llu %-17s | P1[%.2f %.2f %.2f %.2f] P2[%.2f %.2f %.2f %.2f] | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f | wAC=%.4f wF=%.4f idle_sw=%llu fin=%d\n",
                (unsigned long long)seed, a.name.c_str(),
                r.p1_frac[0], r.p1_frac[1], r.p1_frac[2], r.p1_frac[3],
                r.p2_frac[0], r.p2_frac[1], r.p2_frac[2], r.p2_frac[3],
                r.one_hop, r.trans_intact, r.cut_b, r.les_ac, r.w_ac, r.w_foil, (unsigned long long)r.idle_sw, r.finite_audit ? 1 : 0);
            std::fflush(stdout);
        }
        m1/=4; mt/=4; me/=4; mcb/=4; mles/=4; mab/=4; mbc/=4; mac/=4; mf/=4; mrpa/=4;
        std::printf("  MEAN %-17s | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f | wAB=%.4f wBC=%.4f wAC=%.4f wF=%.4f | rest_pa=%.4f idle_sw=%llu fin=%d\n",
            a.name.c_str(), m1, mt, mcb, mles, mab, mbc, mac, mf, mrpa, (unsigned long long)msw, all_fin ? 1 : 0);

        js << "    {\"arm\": \"" << a.name << "\", \"one_hop\": " << m1 << ", \"trans_intact\": " << mt
           << ", \"early_trans\": " << me << ", \"cut_b\": " << mcb << ", \"les_ac\": " << mles
           << ", \"w_ab\": " << mab << ", \"w_bc\": " << mbc << ", \"w_ac\": " << mac << ", \"w_foil\": " << mf
           << ", \"rest_pa\": " << mrpa << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (all_fin ? "true" : "false")
           << ", \"per_seed\": [";
        for (size_t si = 0; si < per_seed.size(); ++si) {
            const auto& r = per_seed[si];
            js << "{\"seed\": " << r.seed << ", \"one_hop\": " << r.one_hop << ", \"trans_intact\": " << r.trans_intact
               << ", \"cut_b\": " << r.cut_b << ", \"les_ac\": " << r.les_ac << ", \"idle_sw\": " << r.idle_sw
               << ", \"finite_audit\": " << (r.finite_audit ? "true" : "false") << "}";
            if (si + 1 < per_seed.size()) js << ", ";
        }
        js << "]},\n";
    }

    // Classical baselines on Unified G2
    for (int bi = 0; bi < 2; ++bi) {
        std::string bname = (bi == 0) ? "Graph-Transition-Agent" : "Iterated-Ridge";
        double m1 = 0, mt = 0, mcb = 0;
        std::vector<BaselineUnifiedResult> bseeds;
        for (uint64_t seed : seeds) {
            auto r = run_classical_unified(seed, bname, bi == 1);
            bseeds.push_back(r);
            m1 += r.one_hop; mt += r.trans_intact; mcb += r.cut_b;
        }
        m1 /= seeds.size(); mt /= seeds.size(); mcb /= seeds.size();
        std::printf("  MEAN %-22s | 1hop=%.4f trans=%.4f cutB=%.4f\n", bname.c_str(), m1, mt, mcb);
        js << "    {\"arm\": \"" << bname << "\", \"one_hop\": " << m1 << ", \"trans_intact\": " << mt
           << ", \"cut_b\": " << mcb << ", \"idle_sw\": 0, \"finite_audit\": true, \"per_seed\": [";
        for (size_t si = 0; si < bseeds.size(); ++si) {
            const auto& r = bseeds[si];
            js << "{\"seed\": " << r.seed << ", \"one_hop\": " << r.one_hop << ", \"trans_intact\": " << r.trans_intact
               << ", \"cut_b\": " << r.cut_b << "}";
            if (si + 1 < bseeds.size()) js << ", ";
        }
        js << "]}" << (bi == 0 ? "," : "") << "\n";
    }
    } // end !suite2_only
    js << "  ],\n";

    // Suite 2: Real CLIP ZCA Latents + Unsolicited Silent Realization
    const char* home = std::getenv("HOME");
    std::string cache_dir = std::string(home ? home : ".") + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
    ClipDataset ds;
    js << "  \"clip_unsolicited_realization\": [\n";
    if (ds.load(cache_dir)) {
        std::printf("\n=== Suite 2: Real CLIP ZCA Latents + Unsolicited Silent Realization (n_total=%d, dim=%d) ===\n", ds.n_total, ds.dim);
        struct ClipArm { std::string name; AltMode mode; bool allow_idle; bool transplant; bool shuffle; bool freeze_all; bool shuffle_ro; };
        std::vector<ClipArm> carms = {
            {"INTACT_ALT",          AltMode::INTACT_ALT,   true,  false, false, false, false},
            {"NO_IDLE_LITERAL",     AltMode::INTACT_ALT,   false, false, false, false, false},
            {"SHAM_IDLE",           AltMode::SHAM_IDLE,    true,  false, false, false, false},
            {"FREEZE_PLAST_SILENT", AltMode::FREEZE_PLAST, true,  false, false, false, false},
            {"FREEZE_PLAST_ALL",    AltMode::FREEZE_PLAST, true,  false, false, true,  false},
            {"WEIGHT_TRANSPLANT",   AltMode::INTACT_ALT,   true,  true,  false, false, false},
            {"SHUFFLED_READOUT",    AltMode::INTACT_ALT,   true,  false, false, false, true},
            {"SHUFFLED_WEIGHTS",    AltMode::INTACT_ALT,   true,  false, true,  false, false}
        };
        for (size_t ai = 0; ai < carms.size(); ++ai) {
            const auto& a = carms[ai];
            double mf1=0, mqr=0, mqh=0, mch=0, mcr=0; uint64_t msw=0; bool all_fin=true;
            std::vector<ClipRealizationResult> cseeds;
            for (uint64_t seed : seeds) {
                auto r = run_clip_realization(pool, ds, seed, a.name, a.mode, a.allow_idle, a.transplant, a.shuffle, a.freeze_all, a.shuffle_ro);
                cseeds.push_back(r);
                mf1 += r.f1_hazard; mqr += r.q_routine; mqh += r.q_hazard; mch += r.c_haz_act; mcr += r.c_rout_act;
                msw += r.idle_sw; all_fin &= r.finite_audit;
            }
            mf1/=seeds.size(); mqr/=seeds.size(); mqh/=seeds.size(); mch/=seeds.size(); mcr/=seeds.size();
            std::printf("  MEAN %-19s | F1=%.4f Q_Rout=%.4f Q_Haz=%.4f | c_haz=%.4f c_rout=%.4f | idle_sw=%llu fin=%d\n",
                a.name.c_str(), mf1, mqr, mqh, mch, mcr, (unsigned long long)msw, all_fin ? 1 : 0);
            js << "    {\"arm\": \"" << a.name << "\", \"f1_hazard\": " << mf1 << ", \"q_routine\": " << mqr
               << ", \"q_hazard\": " << mqh << ", \"c_haz_act\": " << mch << ", \"c_rout_act\": " << mcr
               << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (all_fin ? "true" : "false") << ", \"per_seed\": [";
            for (size_t si = 0; si < cseeds.size(); ++si) {
                const auto& r = cseeds[si];
                js << "{\"seed\": " << r.seed << ", \"f1_hazard\": " << r.f1_hazard << ", \"q_routine\": " << r.q_routine
                   << ", \"q_hazard\": " << r.q_hazard << ", \"idle_sw\": " << r.idle_sw
                   << ", \"finite_audit\": " << (r.finite_audit ? "true" : "false") << "}";
                if (si + 1 < cseeds.size()) js << ", ";
            }
            js << "]}" << (ai + 1 < carms.size() ? "," : "") << "\n";
        }
    } else {
        std::printf("\n[WARN] Could not load CLIP ZCA cache from %s\n", cache_dir.c_str());
    }
    js << "  ]\n}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    std::printf("Done in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
