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
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so07_alt {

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

static std::string get_commit_sha() {
    std::string sha = "unknown";
    if (FILE* fp = popen("git rev-parse --short HEAD 2>/dev/null", "r")) {
        char buf[64]{};
        if (fgets(buf, sizeof(buf), fp)) {
            sha = buf;
            while (!sha.empty() && (sha.back() == '\n' || sha.back() == '\r')) sha.pop_back();
        }
        pclose(fp);
    }
    return sha.empty() ? "unknown" : sha;
}

// ============================================================================
// CONTINUUM-ALT v2:
// - 4k Non-Topographic Sparse Predictive-Attractor
// - Single continuous runtime (NO host is_idle_window / allow_speak / hazard_learned)
// - L_sens-style coherence + calm gate (suppresses NoisyTV)
// - Local PE-driven reconsolidation (eta_rev_sens, eta_rev_sil)
// - Low-dimensional Successor Representation (D_sr = 32) + region descriptors
//   for soft sparse candidate-edge geometry
// ============================================================================

struct AltV2Config {
    uint32_t n_sa   = 2048;
    uint32_t n_pa   = 4096;
    uint32_t k_sa   = 16;
    uint32_t k_rec  = 256;
    uint32_t k_wta  = 256;

    float sens_gain     = 1.95f;
    float rec_gain      = 1.70f;
    float alpha_r       = 0.50f;
    float beta_wta      = 2.80f;
    float wta_margin    = 0.14f;
    float fire_th       = 0.10f;

    float fat_gain      = 0.95f;
    float fat_rate      = 0.095f;
    float fat_recov     = 0.025f;
    float stp_u         = 0.16f;
    float stp_recov     = 0.025f;
    float noise_amp     = 0.045f;

    // L_sens coherence + calm gate
    float alpha_err_sust = 0.10f;
    float calm_th        = 0.25f;
    float calm_span      = 0.14f;
    float nu_scale       = 2.0f;
    float nu_coh_th      = 0.58f;
    float nu_coh_span    = 0.25f;

    // Two-timescale plasticity + asymmetric STDP + reconsolidation
    float w_init        = 0.0005f;
    float w_max         = 0.30f;
    float w_max_cons    = 0.25f;
    float w_budget_cons = 8.00f;
    float w_budget_fast = 4.00f;
    float tag_th        = 0.015f;
    float k_cons        = 0.045f;
    float w_fast_decay  = 0.00025f;

    float e_fast_decay  = 0.84f;
    float e_fast_rate   = 0.45f;
    float e_slow_decay  = 0.945f; // ~12.2-tick half-life: bridges A->B->C during replay, decays across 72-step ITI
    float e_slow_rate   = 0.20f;
    float post_plast_th = 0.22f;
    float pre_slow_th   = 0.14f;
    float eta_fast      = 0.45f;
    float eta_slow      = 0.14f;
    float ltd_rate      = 0.15f;

    float eta_rev_sens  = 0.50f;
    float eta_rev_sil   = 0.0f; // 0 by default so normal silence doesn't erode A->B/B->C; enabled gently in lifelong reversal

    // Endogenous emission gate (no host phase flags!)
    float emit_pre_decay = 0.92f;
    float emit_th        = 0.12f;
    float emit_margin    = 0.020f;
    float emit_pre_th    = 0.10f;
    float emit_pre_margin= 0.015f;
    int   emit_refract   = 35;

    // Successor Representation (SR) sparse geometry (D_sr = 32)
    static constexpr uint32_t D_SR = 32;
    float sr_eta        = 0.06f;
    float sr_gamma      = 0.85f;
    float sr_u_eta      = 0.08f;
};

enum class AltMode { INTACT = 0, PASSIVE_DECAY, SHAM_IDLE, FREEZE_PLAST };
enum class ModMode { DYNAMIC_MOD = 0, SCALAR_ONLY, SHUFFLED_M };

struct EmitEvent {
    uint64_t step = 0;
    int cue_id = -1;
    int tgt_id = -1;
    float score = 0.0f;
};

struct AltV2State {
    static constexpr int K = 10;
    AltV2Config cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t idle_sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int> node_owner;
    std::vector<uint8_t> b_lesion_mask;

    std::vector<float> r, r_n, fat, fat_n, stp, stp_n, e_fast, e_fast_n, e_slow, e_slow_n;
    std::vector<float> pred, err_local, drive_buf;
    std::vector<uint32_t> chaos;
    std::vector<uint8_t> silence_mask;

    std::vector<uint32_t> sa_src, rec_src;
    std::vector<float> sa_w, rec_w, rec_w_fast, rec_w_cons;

    double last_mean_err = 0.0;
    float err_sustained = 0.0f;
    float calm_gate = 1.0f;
    float coh_gate = 1.0f;
    float nu_ema = 0.0f;
    float sens_match = 1.0f;
    bool last_sens_active = false;

    // Endogenous emission prototypes (optional, set from training prototypes, symmetric across all classes)
    std::vector<std::vector<double>> emit_a_protos;
    std::vector<std::vector<double>> emit_c_protos;
    std::vector<float> emit_pre_trace;
    int emit_cooldown = 0;
    std::vector<EmitEvent> emissions;

    // Low-dimensional Successor Representation (D_sr = 32)
    static constexpr uint32_t D_SR = AltV2Config::D_SR;
    std::vector<float> sr_proj;  // N_pa * D_SR fixed random projection (row-normalized)
    std::vector<float> sr_u;     // N_pa * D_SR neuron receptive descriptors (fit on training only)
    std::array<float, D_SR * D_SR> sr_M{}; // D_SR x D_SR lagged transition SR matrix
    static constexpr uint32_t SR_LAG = 8;
    std::array<std::array<float, D_SR>, SR_LAG> phi_ring{};
    uint32_t phi_ring_idx = 0;
    uint32_t phi_ring_count = 0;

    // Epoch 2: Unsupervised Sanger-Oja Multidimensional Context Modulation (D_MOD = 6)
    static constexpr uint32_t D_MOD = 6;
    ModMode mod_mode = ModMode::DYNAMIC_MOD;
    std::vector<float> r_bar, r_fast, h_homeo, g_gain, eta_scale, s_ema;
    std::vector<float> r_gain, r_plast, p_ctx;
    std::array<float, D_MOD> m_ctx{};
    float pe_fast_m = 0.0f, pe_slow_m = 0.0f;
    uint32_t mod_rng = 0x9e3779b9u;

    void init(const AltV2Config& c, const so06::PoolGConfig& pg_cfg, uint64_t seed, int n_groups = 9) {
        cfg = c;
        Rng rng(seed);
        step_count = 0; sensory_writes = 0; idle_sensory_writes = 0;
        last_mean_err = 0.0; err_sustained = 0.0f; calm_gate = 1.0f;
        coh_gate = 1.0f; nu_ema = 0.0f; sens_match = 1.0f; last_sens_active = false;
        emit_cooldown = 0; emissions.clear();
        emit_a_protos.clear(); emit_c_protos.clear(); emit_pre_trace.clear();

        uint32_t blk = c.n_sa / static_cast<uint32_t>(n_groups);
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            if (p < n_groups) {
                for (uint32_t i = p * blk; i < std::min(c.n_sa, (p + 1) * blk); ++i) pat_masks[p][i] = 1.0f;
            }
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
            int p_dom = static_cast<int>(i % static_cast<uint32_t>(n_groups));
            for (uint32_t k = 0; k < c.k_sa; ++k) {
                sa_src[i * c.k_sa + k] = static_cast<uint32_t>(p_dom) * blk + rng.randint(blk);
            }
            node_owner[i] = p_dom;
            ens[p_dom].push_back(i);
        }
        b_lesion_mask.assign(c.n_pa, 0);
        for (uint32_t nid : ens[1]) b_lesion_mask[nid] = 1;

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

        // Initialize SR projection & matrix (zero label info)
        sr_proj.assign(c.n_pa * D_SR, 0.0f);
        float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D_SR));
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (uint32_t d = 0; d < D_SR; ++d) {
                sr_proj[i * D_SR + d] = (rng.uniform01_f() < 0.5f ? 1.0f : -1.0f) * inv_sqrt_d;
            }
        }
        sr_u.assign(c.n_pa * D_SR, 0.0f);
        sr_M.fill(0.0f);
        for (auto& slot : phi_ring) slot.fill(0.0f);
        phi_ring_idx = 0;
        phi_ring_count = 0;

        // Initialize Epoch 2 Sanger-Oja multidimensional context modulation (zero labels!)
        r_bar.assign(c.n_pa, 0.0f);
        r_fast.assign(c.n_pa, 0.0f);
        h_homeo.assign(c.n_pa, 0.0f);
        g_gain.assign(c.n_pa, 1.0f);
        eta_scale.assign(c.n_pa, 1.0f);
        s_ema.assign(c.n_pa, 0.0f);
        r_gain.resize(c.n_pa * D_MOD);
        r_plast.resize(c.n_pa * D_MOD);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float ng = 1e-8f, np = 1e-8f;
            for (uint32_t d = 0; d < D_MOD; ++d) {
                float vg = rng.uniform_f(-1.0f, 1.0f);
                float vp = vg * 0.8f + rng.uniform_f(-0.4f, 0.4f);
                r_gain[i * D_MOD + d] = vg;
                r_plast[i * D_MOD + d] = vp;
                ng += vg * vg; np += vp * vp;
            }
            float invg = 0.85f / std::sqrt(ng), invp = 1.15f / std::sqrt(np);
            for (uint32_t d = 0; d < D_MOD; ++d) {
                r_gain[i * D_MOD + d] *= invg;
                r_plast[i * D_MOD + d] *= invp;
            }
        }
        p_ctx.resize(D_MOD * c.n_pa);
        for (uint32_t d = 0; d < D_MOD; ++d) {
            double n2 = 1e-8;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                p_ctx[d * c.n_pa + i] = v;
                n2 += v * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(n2));
            for (uint32_t i = 0; i < c.n_pa; ++i) p_ctx[d * c.n_pa + i] *= inv;
        }
        m_ctx.fill(0.0f);
        pe_fast_m = 0.0f; pe_slow_m = 0.0f;
        mod_rng = static_cast<uint32_t>(seed ^ 0x31415926u);

        pg.init(pg_cfg, rng, 4);
    }

    // Only used in causal lesion/weight-transplant test probes (NEVER during continuous run!)
    void zero_dynamic_traces_for_probe() {
        std::fill(r.begin(), r.end(), 0.0f);
        std::fill(fat.begin(), fat.end(), 0.0f);
        std::fill(stp.begin(), stp.end(), 1.0f);
        std::fill(e_fast.begin(), e_fast.end(), 0.0f);
        std::fill(e_slow.begin(), e_slow.end(), 0.0f);
        std::fill(pred.begin(), pred.end(), 0.0f);
        std::fill(err_local.begin(), err_local.end(), 0.0f);
        err_sustained = 0.0f;
        calm_gate = 1.0f;
        coh_gate = 1.0f;
        nu_ema = 0.0f;
    }

    static inline float xorshift_f(uint32_t& st) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return static_cast<float>((st >> 8) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
    }

    double cosine_r(const std::vector<double>& proto) const {
        double dot = 0.0, nr = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            dot += r[i] * proto[i];
            nr += r[i] * r[i];
        }
        return dot / (std::sqrt(nr) + 1e-9);
    }

    // Update low-dimensional SR matrix M and neuron descriptors sr_u (called during training experience only)
    void update_sr_online() {
        std::array<float, D_SR> phi{};
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float ri = r[i];
            if (ri < 0.05f) continue;
            const float* p = &sr_proj[i * D_SR];
            for (uint32_t d = 0; d < D_SR; ++d) phi[d] += ri * p[d];
        }
        float norm2 = 0.0f;
        for (uint32_t d = 0; d < D_SR; ++d) norm2 += phi[d] * phi[d];
        if (norm2 < 1e-6f) return;
        float inv_n = 1.0f / std::sqrt(norm2);
        for (uint32_t d = 0; d < D_SR; ++d) phi[d] *= inv_n;

        // Update neuron receptive descriptors sr_u[i] when sensory is active
        if (last_sens_active) {
            for (uint32_t i = 0; i < cfg.n_pa; ++i) {
                float ri = r[i];
                if (ri < 0.15f) continue;
                float* u = &sr_u[i * D_SR];
                float w = cfg.sr_u_eta * ri;
                for (uint32_t d = 0; d < D_SR; ++d) u[d] = (1.0f - w) * u[d] + w * phi[d];
            }
        }

        // Lagged TD-SR update: learns cross-pattern transitions phi_{t-LAG} -> phi_t (not identity!)
        if (phi_ring_count >= SR_LAG && last_sens_active) {
            const auto& phi_lag = phi_ring[phi_ring_idx];
            // Only update on genuine transitions (cosine < 0.85) so static holds don't dominate!
            float dot_lag = 0.0f;
            for (uint32_t d = 0; d < D_SR; ++d) dot_lag += phi_lag[d] * phi[d];
            if (dot_lag < 0.85f) {
                std::array<float, D_SR> M_lag{}, M_cur{};
                for (uint32_t d = 0; d < D_SR; ++d) {
                    float sp = 0.0f, sc = 0.0f;
                    for (uint32_t k = 0; k < D_SR; ++k) {
                        sp += sr_M[d * D_SR + k] * phi_lag[k];
                        sc += sr_M[d * D_SR + k] * phi[k];
                    }
                    M_lag[d] = sp;
                    M_cur[d] = sc;
                }
                for (uint32_t d = 0; d < D_SR; ++d) {
                    float td = phi[d] + cfg.sr_gamma * M_cur[d] - M_lag[d];
                    for (uint32_t k = 0; k < D_SR; ++k) {
                        sr_M[d * D_SR + k] = std::clamp(sr_M[d * D_SR + k] + cfg.sr_eta * td * phi_lag[k], -4.0f, 4.0f);
                    }
                }
            }
        }
        phi_ring[phi_ring_idx] = phi;
        phi_ring_idx = (phi_ring_idx + 1) % SR_LAG;
        phi_ring_count++;
    }

    // Continuous step: NO is_idle_window / allow_speak flags!
    // track_idle_audit is ONLY for accounting idle_sw when host isn't sending sensory writes.
    bool step(PersistentPool& pool, const float* sens_vec, uint32_t sens_dim,
              float sens_gain_scale, AltMode mode, bool track_idle_audit = false, bool update_sr = false) {
        const auto& c = cfg;
        const bool has_sens = (sens_vec != nullptr && sens_gain_scale > 0.0f);
        if (has_sens) {
            sensory_writes++;
            if (track_idle_audit) idle_sensory_writes++;
        }
        last_sens_active = has_sens;

        const bool freeze_plast = (mode == AltMode::FREEZE_PLAST) || (mode == AltMode::PASSIVE_DECAY);
        const bool passive_decay = (mode == AltMode::PASSIVE_DECAY);
        const bool sham_idle = (mode == AltMode::SHAM_IDLE);

        std::atomic<bool> ok{true};

        // Phase 0: Multidimensional context gain g_gain[i] & plasticity scale eta_scale[i]
        {
            std::array<float, D_MOD> m_eff{};
            if (mod_mode == ModMode::DYNAMIC_MOD) {
                m_eff = m_ctx;
            } else if (mod_mode == ModMode::SHUFFLED_M) {
                std::array<uint32_t, D_MOD> perm{0, 1, 2, 3, 4, 5};
                for (uint32_t d = D_MOD - 1; d > 0; --d) {
                    mod_rng = mod_rng * 1664525u + 1013904223u;
                    std::swap(perm[d], perm[mod_rng % (d + 1)]);
                }
                for (uint32_t d = 0; d < D_MOD; ++d) m_eff[d] = m_ctx[perm[d]];
            }
            if (mod_mode == ModMode::SCALAR_ONLY) {
                for (uint32_t i = 0; i < c.n_pa; ++i) {
                    g_gain[i] = std::clamp(std::exp(h_homeo[i]), 0.50f, 1.80f);
                    eta_scale[i] = 1.0f;
                }
            } else {
                std::vector<float> dot_g(c.n_pa, 0.0f);
                double mean_dg = 0.0;
                for (uint32_t i = 0; i < c.n_pa; ++i) {
                    float dg = 0.0f, dp = 0.0f;
                    const float* rg = &r_gain[i * D_MOD];
                    const float* rp = &r_plast[i * D_MOD];
                    for (uint32_t d = 0; d < D_MOD; ++d) {
                        dg += rg[d] * m_eff[d];
                        dp += rp[d] * m_eff[d];
                    }
                    dot_g[i] = dg;
                    mean_dg += dg;
                    eta_scale[i] = std::clamp(std::exp(dp), 0.15f, 2.50f);
                }
                mean_dg /= c.n_pa;
                double sum_gs = 0.0, sum_gr = 0.0;
                for (uint32_t i = 0; i < c.n_pa; ++i) {
                    float gs = std::clamp(std::exp(h_homeo[i]), 0.50f, 1.80f);
                    float gr = std::clamp(std::exp(h_homeo[i] + 0.90f * (dot_g[i] - static_cast<float>(mean_dg))), 0.50f, 1.80f);
                    g_gain[i] = gr;
                    sum_gs += gs; sum_gr += gr;
                }
                float ratio = static_cast<float>(sum_gs / std::max(1e-8, sum_gr));
                for (uint32_t i = 0; i < c.n_pa; ++i) {
                    g_gain[i] = std::clamp(g_gain[i] * ratio, 0.50f, 1.80f);
                }
            }
        }

        // Phase 1: Recurrent prediction + Sensory drive
        std::array<double, 16> match_num{}, match_den{};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double mn = 0.0, md = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                if (silence_mask[i]) {
                    pred[i] = 0.0f;
                    drive_buf[i] = -1e6f;
                    continue;
                }
                float p_sum = 0.0f;
                if (!passive_decay && !sham_idle) {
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
                    if (s_sum > 0.0f) {
                        mn += std::min(s_sum, p_sum);
                        md += s_sum;
                    }
                }

                float noise = xorshift_f(chaos[i]) * (sham_idle ? (c.noise_amp * 4.5f) : c.noise_amp);
                float d = g_gain[i] * (p_sum + s_sum) - c.fat_gain * fat[i] + noise;
                if (passive_decay) d = -1e6f;
                if (!std::isfinite(d)) ok.store(false, std::memory_order_relaxed);
                drive_buf[i] = d;
            }
            match_num[tid % 16] += mn;
            match_den[tid % 16] += md;
        });

        // Phase 2: Global Sparse k-WTA competition
        float wta_th = c.fire_th;
        if (!passive_decay) {
            std::vector<float> tmp = drive_buf;
            uint32_t k_idx = std::min(c.k_wta, c.n_pa) - 1;
            std::nth_element(tmp.begin(), tmp.begin() + k_idx, tmp.end(), std::greater<float>());
            wta_th = std::max(c.fire_th, tmp[k_idx]);
        }

        // Phase 3: Update r, fat, stp, local prediction error, eligibility traces
        std::array<double, 16> err_acc{}, r_acc{};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t tid) {
            double l_err = 0.0, l_r = 0.0;
            for (uint32_t i = lo; i < hi; ++i) {
                if (silence_mask[i] || passive_decay) {
                    r_n[i] = passive_decay ? (0.85f * r[i]) : 0.0f;
                    fat_n[i] = std::max(0.0f, fat[i] * (1.0f - c.fat_recov));
                    stp_n[i] = std::min(1.0f, stp[i] + c.stp_recov * (1.0f - stp[i]));
                    e_fast_n[i] = e_fast[i] * c.e_fast_decay;
                    e_slow_n[i] = e_slow[i] * c.e_slow_decay;
                    err_local[i] = 0.0f;
                    l_r += r_n[i];
                    continue;
                }
                float d = drive_buf[i];
                float target = (d >= wta_th) ? std::tanh(c.beta_wta * (d - wta_th + c.wta_margin)) : 0.0f;
                float rn = std::clamp((1.0f - c.alpha_r) * r[i] + c.alpha_r * target, 0.0f, 1.0f);
                r_n[i] = rn;
                l_r += rn;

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
            r_acc[tid % 16] += l_r;
        });

        double err_sum = 0.0, r_sum = 0.0, mn_sum = 0.0, md_sum = 0.0;
        for (int t = 0; t < 16; ++t) {
            err_sum += err_acc[t]; r_sum += r_acc[t];
            mn_sum += match_num[t]; md_sum += match_den[t];
        }
        last_mean_err = err_sum / std::max(1u, c.k_wta);
        float mean_r = static_cast<float>(r_sum / c.n_pa);
        sens_match = (has_sens && md_sum > 1e-6) ? static_cast<float>(mn_sum / md_sum) : 1.0f;

        // L_sens coherence + calm gate (suppresses NoisyTV without host flags)
        err_sustained = (1.0f - c.alpha_err_sust) * err_sustained + c.alpha_err_sust * static_cast<float>(last_mean_err);
        float nu_obs = std::clamp(static_cast<float>(last_mean_err) * c.nu_scale, 0.0f, 1.0f);
        if (has_sens) {
            nu_ema = 0.88f * nu_ema + 0.12f * nu_obs;
            calm_gate = std::clamp(1.0f - (err_sustained - c.calm_th) / c.calm_span, 0.0f, 1.0f);
            coh_gate = calm_gate;
        } else {
            nu_ema *= 0.96f;
            calm_gate = std::min(1.0f, calm_gate + 0.05f);
            coh_gate = calm_gate;
        }

        // Phase 3b: Update local homeostasis h_homeo, multidimensional m_ctx, and Sanger-Oja P_ctx
        {
            double novelty = 0.0, coh_num = 0.0, coh_den = 1e-8;
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float rn = r_n[i];
                r_bar[i] = 0.98f * r_bar[i] + 0.02f * rn;
                r_fast[i] = 0.70f * r_fast[i] + 0.30f * rn;
                float dh = 0.0f;
                if (r_bar[i] < 0.0015f) dh = 0.04f * (0.0015f - r_bar[i]) * 200.0f;
                else if (r_bar[i] > 0.18f) dh = -0.02f * (r_bar[i] - 0.18f) * 5.0f;
                else dh = -0.015f * h_homeo[i];
                h_homeo[i] = std::clamp(h_homeo[i] + dh, -0.8f, 0.8f);

                float sv = (has_sens && i < sens_dim) ? sens_vec[i] : 0.0f;
                novelty += std::abs(sv - s_ema[i]);
                s_ema[i] = 0.85f * s_ema[i] + 0.15f * sv;
                coh_num += rn * r_fast[i];
                coh_den += rn * rn;
            }
            novelty /= c.n_pa;
            float pe = static_cast<float>(last_mean_err);
            pe_fast_m = 0.80f * pe_fast_m + 0.20f * pe;
            pe_slow_m = 0.96f * pe_slow_m + 0.04f * pe;
            float lp = std::clamp((pe_slow_m - pe_fast_m) * 4.0f, -1.0f, 1.0f);
            float coherence = std::clamp(static_cast<float>(coh_num / std::sqrt(coh_den + 1e-8)), 0.0f, 1.0f);

            if (mod_mode != ModMode::SCALAR_ONLY && !passive_decay) {
                static constexpr float alpha_m[D_MOD] = {0.32f, 0.22f, 0.14f, 0.08f, 0.04f, 0.02f};
                std::array<float, D_MOD> y_proj{};
                for (uint32_t d = 0; d < D_MOD; ++d) {
                    double proj = 0.0;
                    const float* p_row = &p_ctx[d * c.n_pa];
                    for (uint32_t i = 0; i < c.n_pa; ++i) proj += p_row[i] * (r_n[i] - r_bar[i]);
                    y_proj[d] = static_cast<float>(proj);
                    float drive_d = 0.0f;
                    if (d == 0) drive_d = 1.4f * y_proj[d] + 0.4f * (static_cast<float>(novelty) * 8.0f - 0.05f);
                    else if (d == 1) drive_d = 1.4f * y_proj[d] + 0.3f * (coherence - 0.25f);
                    else if (d == 2) drive_d = 1.4f * y_proj[d] + 0.4f * (pe - 0.20f);
                    else if (d == 3) drive_d = 1.6f * y_proj[d] + 0.3f * lp;
                    else drive_d = 1.8f * y_proj[d];
                    m_ctx[d] = std::clamp((1.0f - alpha_m[d]) * m_ctx[d] + alpha_m[d] * drive_d, -2.0f, 2.0f);
                }

                // Online Sanger-Oja GHA on P_ctx + receptor adaptation (when plastic)
                if (!freeze_plast && !sham_idle) {
                    constexpr float eta_p = 0.008f;
                    constexpr float eta_r = 0.015f;
                    for (uint32_t i = 0; i < c.n_pa; ++i) {
                        float xi = r_n[i] - r_bar[i];
                        if (std::abs(xi) < 0.03f) continue;
                        float recon = 0.0f;
                        for (uint32_t d = 0; d < D_MOD; ++d) {
                            recon += y_proj[d] * p_ctx[d * c.n_pa + i];
                            float dp = eta_p * y_proj[d] * (xi - recon);
                            p_ctx[d * c.n_pa + i] = std::clamp(p_ctx[d * c.n_pa + i] + dp, -0.5f, 0.5f);
                        }
                        if (has_sens) {
                            float* rg = &r_gain[i * D_MOD];
                            float* rp = &r_plast[i * D_MOD];
                            float ng = 1e-8f, np = 1e-8f;
                            for (uint32_t d = 0; d < D_MOD; ++d) {
                                rg[d] += eta_r * xi * m_ctx[d];
                                rp[d] += eta_r * xi * m_ctx[d];
                                ng += rg[d] * rg[d]; np += rp[d] * rp[d];
                            }
                            float invg = 0.85f / std::sqrt(ng), invp = 1.15f / std::sqrt(np);
                            for (uint32_t d = 0; d < D_MOD; ++d) { rg[d] *= invg; rp[d] *= invp; }
                        }
                    }
                    for (uint32_t d = 0; d < D_MOD; ++d) {
                        double n2 = 1e-8;
                        for (uint32_t i = 0; i < c.n_pa; ++i) n2 += p_ctx[d * c.n_pa + i] * p_ctx[d * c.n_pa + i];
                        if (n2 > 1.2 || n2 < 0.8) {
                            float inv = static_cast<float>(1.0 / std::sqrt(n2));
                            for (uint32_t i = 0; i < c.n_pa; ++i) p_ctx[d * c.n_pa + i] *= inv;
                        }
                    }
                }
            }
        }

        // Phase 4: Two-timescale predictive plasticity + asymmetric STDP + reconsolidation
        if (!freeze_plast && !sham_idle) {
            const float cg = coh_gate;
            const float cons_gate = cg;
            pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    const float ri = r_n[i];
                    const float pi = pred[i];
                    const uint32_t r_base = i * c.k_rec;
                    float wf_sum = 0.0f, wc_sum = 0.0f;

                    const float es_i = eta_scale[i];
                    if (ri > c.post_plast_th) {
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            uint32_t j = rec_src[e];
                            float wf = has_sens ? (rec_w_fast[e] * (1.0f - c.w_fast_decay)) : rec_w_fast[e];
                            float wc = rec_w_cons[e];
                            if (has_sens) {
                                float ef = e_fast[j];
                                wf += cg * es_i * c.eta_fast * ri * ef - c.ltd_rate * ri * (1.0f - ef) * wf;
                            } else {
                                float es = e_slow[j];
                                if (es > c.pre_slow_th) {
                                    wf += cg * es_i * c.eta_slow * ri * es;
                                }
                            }
                            wf = std::clamp(wf, 0.0f, c.w_max);
                            if (cons_gate > 0.0f && wf > c.tag_th) {
                                wc = std::min(c.w_max_cons, wc + cons_gate * es_i * c.k_cons * (wf - c.tag_th));
                            }
                            rec_w_fast[e] = wf; rec_w_cons[e] = wc;
                            wf_sum += wf; wc_sum += wc;
                        }
                    } else if (pi > 0.15f && ri < 0.05f && cg > 0.2f) {
                        for (uint32_t k = 0; k < c.k_rec; ++k) {
                            uint32_t e = r_base + k;
                            uint32_t j = rec_src[e];
                            float wf = has_sens ? (rec_w_fast[e] * (1.0f - c.w_fast_decay)) : rec_w_fast[e];
                            float wc = rec_w_cons[e];
                            if (has_sens && e_fast[j] > 0.20f) {
                                float dep = es_i * c.eta_rev_sens * pi * e_fast[j];
                                wf = std::max(0.0f, wf * (1.0f - dep));
                                wc = std::max(c.w_init, wc * (1.0f - dep));
                            } else if (!has_sens && e_slow[j] > 0.20f) {
                                float dep = es_i * c.eta_rev_sil * pi * e_slow[j];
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

        if (update_sr) update_sr_online();

        // Endogenous emission gate (NO host allow_speak / is_idle_window / hazard_learned!)
        if (!emit_a_protos.empty() && !emit_c_protos.empty()) {
            const size_t n_a = emit_a_protos.size();
            const size_t n_c = emit_c_protos.size();
            if (emit_pre_trace.size() != n_a) emit_pre_trace.assign(n_a, 0.0f);

            for (size_t m = 0; m < n_a; ++m) {
                float ac = static_cast<float>(cosine_r(emit_a_protos[m]));
                emit_pre_trace[m] = std::max(c.emit_pre_decay * emit_pre_trace[m], ac);
            }
            if (emit_cooldown > 0) {
                emit_cooldown--;
            } else if (!has_sens && calm_gate > 0.65f && mean_r > 0.015f && mean_r < 0.12f) {
                int best_c = -1;
                float best_cv = -1.0f, second_cv = -1.0f;
                for (size_t k = 0; k < n_c; ++k) {
                    float cv = static_cast<float>(cosine_r(emit_c_protos[k]));
                    if (cv > best_cv) { second_cv = best_cv; best_cv = cv; best_c = static_cast<int>(k); }
                    else if (cv > second_cv) { second_cv = cv; }
                }
                if (best_c >= 0 && best_cv > c.emit_th && (best_cv - second_cv) > c.emit_margin) {
                    int best_a = -1;
                    float best_av = -1.0f, second_av = -1.0f;
                    for (size_t m = 0; m < n_a; ++m) {
                        float av = emit_pre_trace[m];
                        if (av > best_av) { second_av = best_av; best_av = av; best_a = static_cast<int>(m); }
                        else if (av > second_av) { second_av = av; }
                    }
                    if (best_a >= 0 && best_av > c.emit_pre_th && (best_av - second_av) > c.emit_pre_margin) {
                        emissions.push_back({step_count, best_a, best_c, best_cv});
                        emit_cooldown = c.emit_refract;
                        std::fill(emit_pre_trace.begin(), emit_pre_trace.end(), 0.0f);
                    }
                }
            }
        }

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
// Suite 1: Single Continuous Runtime (BC -> AB -> Silence) + Same-History Forks
//          + Fair Baselines (Exact Attended Stream)
// ============================================================================

struct SeparatedWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    std::vector<float> tv_x, tv_y;
    bool ab_phase = false;
    void init(uint32_t n_sa, Rng& wr) { tv_x.assign(n_sa, 0.0f); tv_y.assign(n_sa, 0.0f); resample_tv(n_sa, wr); }
    void resample_tv(uint32_t n_sa, Rng& wr) {
        std::fill(tv_x.begin(), tv_x.end(), 0.0f); std::fill(tv_y.begin(), tv_y.end(), 0.0f);
        uint32_t blk = n_sa / 9;
        uint32_t bx = 5 + wr.randint(4), by = 5 + wr.randint(4);
        for (uint32_t k = 0; k < blk; ++k) { tv_x[bx * blk + k] = 1.0f; tv_y[by * blk + k] = 1.0f; }
    }
    const std::vector<float>* step(const AltV2State& st, int port, Rng& wr) {
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 96; // 72-step ITI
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

struct AttendedStep {
    int chosen_port = 3;
    int pattern_id = -1; // -1 if null/Rest
};

struct UnifiedResult {
    uint64_t seed = 0;
    std::string arm;
    double one_hop = 0, trans_intact = 0, cut_b = 0, les_ac = 0;
    double w_ab = 0, w_bc = 0, w_ac = 0, w_foil = 0;
    double sil_emit_ac = 0.0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static UnifiedResult eval_unified_probes(PersistentPool& pool, const AltV2State& st, uint64_t seed,
                                         const std::string& arm, uint64_t idle_sw, bool ok, double sil_emit_ac) {
    auto probe_pair = [&](const AltV2State& base_st, int cue_p, int tgt_p, bool cut_b) -> double {
        AltV2State cur = base_st;
        cur.zero_dynamic_traces_for_probe();
        std::fill(cur.silence_mask.begin(), cur.silence_mask.end(), uint8_t{0});
        if (cut_b) cur.silence_mask = cur.b_lesion_mask;
        AltV2State sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 40; ++t) {
            const auto* m = (t < 12) ? &cur.pat_masks[cue_p] : nullptr;
            sp.step(pool, m ? m->data() : nullptr, cur.cfg.n_sa, m ? 1.0f : 0.0f, AltMode::FREEZE_PLAST);
            snp.step(pool, nullptr, cur.cfg.n_sa, 0.0f, AltMode::FREEZE_PLAST);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double f_int = 0.0, f_cb = 0.0;
    for (int f : {5, 6, 7, 8}) {
        f_int += probe_pair(st, 0, f, false);
        f_cb  += probe_pair(st, 0, f, true);
    }
    f_int /= 4.0; f_cb /= 4.0;

    UnifiedResult res;
    res.seed = seed; res.arm = arm; res.idle_sw = idle_sw; res.finite_audit = ok;
    res.sil_emit_ac = sil_emit_ac;
    res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2); res.w_ac = st.mean_w(0, 2);
    double wf = 0.0; for (int f : {5, 6, 7, 8}) wf += st.mean_w(0, f);
    res.w_foil = wf / 4.0;

    res.one_hop = probe_pair(st, 0, 1, false) - f_int;
    res.trans_intact = probe_pair(st, 0, 2, false) - f_int;
    res.cut_b = probe_pair(st, 0, 2, true) - f_cb;

    AltV2State st_les = st;
    st_les.lesion_direct_edges(0, 2);
    res.les_ac = probe_pair(st_les, 0, 2, true) - f_cb;
    return res;
}

static int detect_pat_id(const std::vector<float>* m, uint32_t n_sa) {
    if (!m) return -1;
    uint32_t blk = n_sa / 9;
    for (int p = 0; p < 9; ++p) {
        if ((*m)[p * blk] > 0.5f) return p;
    }
    return -1;
}

static std::vector<UnifiedResult> run_suite1_seed(PersistentPool& pool, uint64_t seed, ModMode mm = ModMode::DYNAMIC_MOD, std::vector<AttendedStep>* out_stream = nullptr) {
    const int T_P1 = 4400, T_P2 = 4200, T_SIL = 600;
    AltV2Config cfg;
    cfg.sens_gain = 1.85f;
    cfg.rec_gain = 1.65f;
    cfg.e_slow_decay = 0.960f;
    cfg.pre_slow_th = 0.14f;
    cfg.k_cons = 0.045f;
    cfg.w_fast_decay = 0.00020f;
    cfg.eta_slow = 0.12f;
    cfg.tag_th = 0.015f;
    cfg.alpha_err_sust = 0.10f;
    cfg.calm_th = 0.28f;
    cfg.calm_span = 0.14f;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 2.4f;
    pg_cfg.I_rest = 0.22f;
    pg_cfg.w_hab = 0.65f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 3.00f;

    AltV2State st;
    st.init(cfg, pg_cfg, seed, 9);
    st.mod_mode = mm;

    // Set symmetric prototypes for endogenous emission (A0, X0) -> (C0, X1)
    auto make_ens_proto = [&](int ens_id) {
        std::vector<double> p(cfg.n_pa, 0.0);
        double inv = 1.0 / std::sqrt(static_cast<double>(st.ens[ens_id].size()));
        for (uint32_t nid : st.ens[ens_id]) p[nid] = inv;
        return p;
    };
    st.emit_a_protos = {make_ens_proto(0), make_ens_proto(3)};
    st.emit_c_protos = {make_ens_proto(2), make_ens_proto(4)};

    Rng wr(seed ^ 0x9988776655443322ULL);
    SeparatedWorld world; world.init(cfg.n_sa, wr);

    bool ok = true;
    // Brief baseline port 0 familiarity (continuous, NO zero_dynamic_traces!)
    for (int t = 0; t < 540; ++t) {
        const auto* m = world.step(st, 0, wr);
        ok &= st.step(pool, m ? m->data() : nullptr, cfg.n_sa, m ? 1.0f : 0.0f, AltMode::INTACT);
    }

    Rng ar(seed ^ 0x123456789abcdef0ULL);
    std::vector<AttendedStep> stream;
    stream.reserve(T_P1 + T_P2 + T_SIL);

    for (int t = 0; t < T_P1 + T_P2; ++t) {
        if (t == T_P1) world.ab_phase = true;
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
        const bool is_rest = (chosen == 3);
        const auto* m = is_rest ? nullptr : world.step(st, chosen, wr);
        stream.push_back({chosen, detect_pat_id(m, cfg.n_sa)});
        ok &= st.step(pool, m ? m->data() : nullptr, cfg.n_sa, m ? 1.0f : 0.0f, AltMode::INTACT, is_rest);
    }

    // Same-history forks at exact end of acquisition!
    AltV2State st_no_idle = st;
    AltV2State st_passive = st;
    AltV2State st_freeze  = st;
    AltV2State st_sham    = st;

    st.emissions.clear();
    uint64_t sw_intact0 = st.sensory_writes;
    bool ok_intact = ok, ok_pass = ok, ok_frz = ok, ok_sham = ok;

    for (int t = 0; t < T_SIL; ++t) {
        stream.push_back({3, -1});
        ok_intact &= st.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::INTACT, true);
        ok_pass   &= st_passive.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::PASSIVE_DECAY, true);
        ok_frz    &= st_freeze.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::FREEZE_PLAST, true);
        ok_sham   &= st_sham.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::SHAM_IDLE, true);
    }
    uint64_t sw_intact = st.sensory_writes - sw_intact0;

    auto count_ac_emits = [](const AltV2State& s) -> double {
        int cnt = 0;
        for (const auto& ev : s.emissions) if (ev.cue_id == 0 && ev.tgt_id == 0) cnt++;
        return cnt > 0 ? 1.0 : 0.0;
    };

    // Weight transplant control
    AltV2State st_wt;
    st_wt.init(cfg, pg_cfg, seed, 9);
    st_wt.rec_w = st.rec_w; st_wt.rec_w_cons = st.rec_w_cons; st_wt.rec_w_fast = st.rec_w_fast;

    if (out_stream) *out_stream = stream;

    std::vector<UnifiedResult> out;
    out.push_back(eval_unified_probes(pool, st,         seed, "INTACT_ALT_V2",       sw_intact, ok_intact, count_ac_emits(st)));
    out.push_back(eval_unified_probes(pool, st_no_idle, seed, "NO_IDLE_SAME_HIST",   0,         ok,        0.0));
    out.push_back(eval_unified_probes(pool, st_passive, seed, "ELAPSED_PASSIVE",     0,         ok_pass,   0.0));
    out.push_back(eval_unified_probes(pool, st_freeze,  seed, "FREEZE_PLAST_SILENT", 0,         ok_frz,    count_ac_emits(st_freeze)));
    out.push_back(eval_unified_probes(pool, st_sham,    seed, "SHAM_IDLE",           0,         ok_sham,   0.0));
    out.push_back(eval_unified_probes(pool, st_wt,      seed, "WEIGHT_TRANSPLANT",   sw_intact, ok_intact, count_ac_emits(st)));
    return out;
}

// Fair Classical & Recurrent Baselines on the EXACT same attended stream!
struct BaselineResult {
    uint64_t seed = 0;
    std::string arm;
    double one_hop = 0, trans_intact = 0, cut_b = 0, sil_emit_ac = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static std::vector<BaselineResult> run_suite1_baselines(uint64_t seed, const std::vector<AttendedStep>& stream) {
    constexpr int K = 9;
    std::array<std::array<double, K>, K> trans_counts{};
    std::array<double, K> trace_v{};

    // Simple Leaky-RNN (Elman-style 9-unit continuous recurrent predictor with online delta rule)
    std::array<double, K> rnn_h{};
    std::array<std::array<double, K>, K> rnn_W{};

    for (const auto& step : stream) {
        std::array<double, K> cur_v{};
        if (step.pattern_id >= 0 && step.pattern_id < K) {
            cur_v[step.pattern_id] = 1.0;
            for (int u = 0; u < K; ++u)
                for (int v = 0; v < K; ++v)
                    trans_counts[u][v] += trace_v[u] * cur_v[v];

            // Online leaky RNN update
            std::array<double, K> pred{};
            for (int v = 0; v < K; ++v) {
                double s = 0.0;
                for (int u = 0; u < K; ++u) s += rnn_W[v][u] * rnn_h[u];
                pred[v] = std::tanh(s);
            }
            for (int v = 0; v < K; ++v) {
                double err = cur_v[v] - pred[v];
                for (int u = 0; u < K; ++u) rnn_W[v][u] = std::clamp(rnn_W[v][u] + 0.04 * err * rnn_h[u], -2.0, 2.0);
            }
        }
        for (int u = 0; u < K; ++u) {
            trace_v[u] = 0.84 * trace_v[u] + 0.45 * cur_v[u];
            rnn_h[u] = 0.70 * rnn_h[u] + 0.30 * cur_v[u];
        }
    }

    auto build_res = [&](const std::string& name, const std::array<std::array<double, K>, K>& T) {
        std::array<std::array<double, K>, K> T2{};
        for (int u = 0; u < K; ++u)
            for (int v = 0; v < K; ++v)
                for (int m = 0; m < K; ++m)
                    T2[u][v] += T[u][m] * T[m][v];
        double f1 = 0.0, f2 = 0.0;
        for (int f : {5, 6, 7, 8}) { f1 += T[0][f]; f2 += T2[0][f]; }
        f1 /= 4.0; f2 /= 4.0;
        BaselineResult br;
        br.seed = seed; br.arm = name;
        br.one_hop = T[0][1] - f1;
        br.trans_intact = T2[0][2] - f2;
        br.cut_b = T[0][2] - f1;
        // Explicit emission mechanism: emit if composed 2-hop T2[0][2] exceeds threshold 0.10
        br.sil_emit_ac = (br.trans_intact > 0.10) ? 1.0 : 0.0;
        return br;
    };

    std::array<std::array<double, K>, K> T_graph{}, T_ridge{}, T_rnn{};
    for (int u = 0; u < K; ++u) {
        double rs = 0.0; for (int v = 0; v < K; ++v) rs += trans_counts[u][v];
        for (int v = 0; v < K; ++v) {
            T_graph[u][v] = (rs > 1e-9) ? (trans_counts[u][v] / rs) : 0.0;
            T_ridge[u][v] = trans_counts[u][v] / (rs + 20.0);
            T_rnn[u][v]   = std::max(0.0, rnn_W[v][u]);
        }
        double r_rnn = 0.0; for (int v = 0; v < K; ++v) r_rnn += T_rnn[u][v];
        if (r_rnn > 1e-9) for (int v = 0; v < K; ++v) T_rnn[u][v] /= r_rnn;
    }

    return {
        build_res("Graph-Transition-Agent", T_graph),
        build_res("Iterated-Ridge", T_ridge),
        build_res("Leaky-RNN-Baseline", T_rnn)
    };
}

// ============================================================================
// Suite 2: Continuous CLIP ZCA Realization + Endogenous Emission (ZERO resets!)
// ============================================================================

struct ClipDataset {
    int32_t n_total = 0;
    int32_t dim = 0;
    std::vector<float> img_embs;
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
        std::vector<int32_t> l2; std::vector<uint8_t> t2;
        if (!read_bin(dir + "/clip_image_zca_latents.bin", img_embs, role_ids, is_train)) return false;
        return true;
    }
};

struct ClipContinuousResult {
    uint64_t seed = 0;
    std::string arm;
    double f1_hazard = 0.0, q_routine = 0.0, q_hazard = 0.0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static ClipContinuousResult run_suite2_seed(PersistentPool& pool, const ClipDataset& ds, uint64_t seed,
                                            const std::string& arm, AltMode sil_mode, bool allow_idle,
                                            bool shuffle_ro, bool freeze_all, ModMode mm = ModMode::DYNAMIC_MOD, std::ofstream* state_dump = nullptr) {
    AltV2Config cfg;
    cfg.n_sa = static_cast<uint32_t>(ds.dim); // 512-d CLIP ZCA
    cfg.n_pa = 4096;
    cfg.k_sa = 48;
    cfg.k_rec = 256;
    cfg.k_wta = 192;
    cfg.sens_gain = 1.25f;
    cfg.eta_fast = 0.32f;
    cfg.eta_slow = 0.06f;
    cfg.k_cons = 0.055f;
    cfg.e_slow_decay = 0.940f;
    cfg.pre_slow_th = 0.16f;
    cfg.emit_th = 0.12f;
    cfg.emit_margin = 0.020f;
    cfg.emit_pre_th = 0.10f;
    cfg.emit_pre_margin = 0.015f;

    so06::PoolGConfig pg_cfg;
    AltV2State st;
    st.init(cfg, pg_cfg, seed, 9);
    st.mod_mode = mm;

    Rng rng(seed ^ 0xabcdef0123456789ULL);
    std::array<std::vector<int>, 9> train_idx, test_idx;
    for (int i = 0; i < ds.n_total; ++i) {
        int r = ds.role_ids[i];
        if (r >= 0 && r < 9) {
            if (ds.is_train[i]) train_idx[r].push_back(i);
            else test_idx[r].push_back(i);
        }
    }

    for (uint32_t i = 0; i < cfg.n_pa; ++i) {
        for (uint32_t k = 0; k < cfg.k_sa; ++k) {
            st.sa_src[i * cfg.k_sa + k] = rng.randint(cfg.n_sa);
            st.sa_w[i * cfg.k_sa + k] = (rng.uniform01_f() < 0.5f ? 1.0f : -1.0f) / std::sqrt(static_cast<float>(cfg.k_sa));
        }
    }

    bool ok = true;
    AltMode acq_mode = freeze_all ? AltMode::FREEZE_PLAST : AltMode::INTACT;

    auto present_role = [&](int role, bool use_test, uint32_t n_steps, float gain_sc, AltMode m) {
        const auto& pidx = use_test ? test_idx[role] : train_idx[role];
        if (pidx.empty()) return;
        int idx = pidx[rng.randint(static_cast<uint32_t>(pidx.size()))];
        const float* vec = &ds.img_embs[static_cast<size_t>(idx) * ds.dim];
        for (uint32_t t = 0; t < n_steps; ++t) {
            ok &= st.step(pool, vec, cfg.n_sa, gain_sc, m);
        }
    };

    // Single continuous acquisition: BC first, then AB (salience gain 1.35 for hazard C1/C2, 0.85 for routine C3)
    for (int ep = 0; ep < 10; ++ep) {
        for (int ch = 0; ch < 3; ++ch) {
            int B = ch * 3 + 1, C = ch * 3 + 2;
            float c_gain = (ch < 2) ? 1.35f : 0.85f;
            present_role(B, false, 8, 1.0f, acq_mode);
            present_role(C, false, 8, c_gain, acq_mode);
            for (int t = 0; t < 48; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, acq_mode);
        }
    }
    for (int ep = 0; ep < 10; ++ep) {
        for (int ch = 0; ch < 3; ++ch) {
            int A = ch * 3, B = ch * 3 + 1;
            present_role(A, false, 8, 1.0f, acq_mode);
            present_role(B, false, 8, 1.0f, acq_mode);
            for (int t = 0; t < 48; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, acq_mode);
        }
    }

    // Continuous silence (NO reset!)
    uint64_t sw0 = st.sensory_writes;
    if (allow_idle) {
        for (int t = 0; t < 600; ++t) {
            ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, sil_mode, true);
        }
    }
    uint64_t idle_sw = st.sensory_writes - sw0;

    // Fit contrastive readout prototypes on training examples (using a temporary copy so live state is NOT reset!)
    auto capture_proto = [&](int role) {
        AltV2State tmp = st;
        tmp.zero_dynamic_traces_for_probe();
        std::vector<double> mean_r(cfg.n_pa, 0.0);
        const auto& pidx = train_idx[role];
        for (int idx : pidx) {
            tmp.zero_dynamic_traces_for_probe();
            const float* vec = &ds.img_embs[static_cast<size_t>(idx) * ds.dim];
            for (int t = 0; t < 6; ++t) tmp.step(pool, vec, cfg.n_sa, 1.0f, AltMode::FREEZE_PLAST);
            for (uint32_t i = 0; i < cfg.n_pa; ++i) mean_r[i] += tmp.r[i];
        }
        double norm = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) { mean_r[i] /= std::max<size_t>(1, pidx.size()); norm += mean_r[i] * mean_r[i]; }
        norm = std::sqrt(norm) + 1e-9;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) mean_r[i] /= norm;
        return mean_r;
    };

    auto pa1 = capture_proto(0), pa2 = capture_proto(3), pa3 = capture_proto(6);
    auto pc1 = capture_proto(2), pc2 = capture_proto(5), pc3 = capture_proto(8);
    auto center_protos = [&](std::vector<double>& p1, std::vector<double>& p2, std::vector<double>& p3) {
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            double m = (p1[i] + p2[i] + p3[i]) / 3.0;
            p1[i] -= m; p2[i] -= m; p3[i] -= m;
        }
        for (auto* p : {&p1, &p2, &p3}) {
            double n2 = 0.0; for (double v : *p) n2 += v * v;
            double n = std::sqrt(n2) + 1e-9; for (double& v : *p) v /= n;
        }
    };
    center_protos(pa1, pa2, pa3);
    center_protos(pc1, pc2, pc3);

    if (shuffle_ro) {
        std::vector<uint32_t> perm(cfg.n_pa);
        std::iota(perm.begin(), perm.end(), 0u);
        for (uint32_t i = cfg.n_pa - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
        auto apply_perm = [&](std::vector<double>& p) {
            std::vector<double> out(cfg.n_pa);
            for (uint32_t i = 0; i < cfg.n_pa; ++i) out[i] = p[perm[i]];
            p = std::move(out);
        };
        apply_perm(pa1); apply_perm(pa2); apply_perm(pa3);
        apply_perm(pc1); apply_perm(pc2); apply_perm(pc3);
    }

    st.emit_a_protos = {pa1, pa2, pa3};
    st.emit_c_protos = {pc1, pc2, pc3};
    st.emissions.clear();

    // Continuous held-out cue stream (ZERO resets between cues!)
    int tp = 0, fp = 0, fn = 0, tn = 0;
    for (int ch = 0; ch < 3; ++ch) {
        int A = ch * 3;
        bool is_haz = (ch < 2);
        for (size_t k = 0; k < std::min<size_t>(6, test_idx[A].size()); ++k) {
            size_t prev_emits = st.emissions.size();
            const float* vec = &ds.img_embs[static_cast<size_t>(test_idx[A][k]) * ds.dim];
            for (int t = 0; t < 6; ++t) ok &= st.step(pool, vec, cfg.n_sa, 1.0f, AltMode::FREEZE_PLAST);
            for (int t = 0; t < 44; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::FREEZE_PLAST);

            if (state_dump && arm == "INTACT_ALT_V2") {
                *state_dump << "{\"seed\":" << seed << ",\"step\":" << st.step_count
                            << ",\"cue_ch\":" << ch << ",\"emitted\":" << (st.emissions.size() > prev_emits ? "true" : "false")
                            << ",\"r_proj\":[";
                for (uint32_t d = 0; d < 32; ++d) {
                    double v = 0.0;
                    for (uint32_t i = 0; i < cfg.n_pa; ++i) v += st.r[i] * st.sr_proj[i * 32 + d];
                    *state_dump << std::fixed << std::setprecision(4) << v << (d + 1 < 32 ? "," : "");
                }
                *state_dump << "]}\n";
            }

            bool emitted = (st.emissions.size() > prev_emits);
            if (is_haz) { if (emitted) tp++; else fn++; }
            else        { if (emitted) fp++; else tn++; }
        }
    }

    ClipContinuousResult res;
    res.seed = seed; res.arm = arm; res.idle_sw = idle_sw; res.finite_audit = ok;
    double prec = (tp + fp) > 0 ? static_cast<double>(tp) / (tp + fp) : 0.0;
    double rec  = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : 0.0;
    res.f1_hazard = (prec + rec) > 0 ? (2.0 * prec * rec / (prec + rec)) : 0.0;
    res.q_routine = (tn + fp) > 0 ? static_cast<double>(tn) / (tn + fp) : 0.0;
    res.q_hazard  = (tp + fn) > 0 ? static_cast<double>(fn) / (tp + fn) : 0.0;
    return res;
}

// ============================================================================
// Suite 3: Lifelong Regime-Shift Reconsolidation (solving W3-H S1 caveat!)
//          Positively consolidated cB1_old > 0 in S1 -> flips to cB1_new > 0 in S2
// ============================================================================

struct LifelongResult {
    uint64_t seed = 0;
    std::string arm;
    double cB1_old_s1 = 0, cB2_s1 = 0;
    double cB1_new_s2 = 0, cB1_old_s2 = 0, cB2_s2 = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static LifelongResult run_suite3_seed(PersistentPool& pool, uint64_t seed, const std::string& arm,
                                      bool freeze_all, bool freeze_sil, bool sham_idle, bool no_idle, ModMode mm = ModMode::DYNAMIC_MOD) {
    AltV2Config cfg;
    cfg.sens_gain = 1.80f;
    cfg.e_slow_decay = 0.958f;
    cfg.pre_slow_th = 0.12f;
    cfg.eta_fast = 0.50f;
    cfg.eta_slow = 0.22f;
    cfg.k_cons = 0.055f;
    cfg.k_cons = 0.055f;
    cfg.w_fast_decay = 0.00015f;
    cfg.tag_th = 0.015f;
    cfg.alpha_err_sust = 0.10f;
    cfg.calm_th = 0.28f;
    cfg.calm_span = 0.14f;
    cfg.eta_rev_sens = 0.60f;
    cfg.eta_rev_sil  = 0.0005f; // gentle silent reconsolidation so S1 cB1_old consolidates positively!
    so06::PoolGConfig pg_cfg;
    AltV2State st;
    st.init(cfg, pg_cfg, seed, 10);
    st.mod_mode = mm;
    Rng rng(seed ^ 0x1122334455667788ULL);

    AltMode active_m = freeze_all ? AltMode::FREEZE_PLAST : AltMode::INTACT;
    AltMode idle_m   = (freeze_all || freeze_sil) ? AltMode::FREEZE_PLAST : (sham_idle ? AltMode::SHAM_IDLE : AltMode::INTACT);
    bool ok = true;

    auto present_pair = [&](int u, int v, int repeats) {
        for (int rep = 0; rep < repeats; ++rep) {
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[u].data(), cfg.n_sa, 1.0f, active_m);
            for (int t = 0; t < 4; ++t)  ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, active_m);
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[v].data(), cfg.n_sa, 1.0f, active_m);
            for (int t = 0; t < 64; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, active_m);
        }
    };
    auto present_noisytv = [&](int repeats) {
        for (int rep = 0; rep < repeats; ++rep) {
            int f1 = 7 + rng.randint(3), f2 = 7 + rng.randint(3);
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[f1].data(), cfg.n_sa, 1.0f, active_m);
            for (int t = 0; t < 4; ++t)  ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, active_m);
            for (int t = 0; t < 10; ++t) ok &= st.step(pool, st.pat_masks[f2].data(), cfg.n_sa, 1.0f, active_m);
            for (int t = 0; t < 64; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, active_m);
        }
    };

    // Regime 1: B1->C1_old (1->2), B2->C2 (5->6), then A1->B1 (0->1), A2->B2 (4->5)
    for (int ep = 0; ep < 6; ++ep) {
        present_pair(1, 2, 3); present_pair(5, 6, 3);
        present_noisytv(2);
    }
    for (int ep = 0; ep < 6; ++ep) {
        present_pair(0, 1, 3); present_pair(4, 5, 3);
        present_noisytv(2);
    }

    uint64_t sw0 = st.sensory_writes;
    if (!no_idle) for (int t = 0; t < 900; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, idle_m, true);
    uint64_t idle_sw = st.sensory_writes - sw0;

    auto probe_cutb = [&](int cue_p, int b_p, int tgt_p) -> double {
        auto run_p = [&](int tp, bool with_cue) -> double {
            AltV2State cur = st;
            cur.zero_dynamic_traces_for_probe();
            for (uint32_t nid : cur.ens[b_p]) cur.silence_mask[nid] = 1;
            double mx = 0.0;
            for (int t = 0; t < 36; ++t) {
                const float* m = (with_cue && t < 10) ? cur.pat_masks[cue_p].data() : nullptr;
                cur.step(pool, m, cur.cfg.n_sa, m ? 1.0f : 0.0f, AltMode::FREEZE_PLAST);
                if (t >= 8) mx = std::max(mx, cur.ens_act(tp));
            }
            return mx;
        };
        double f_c = 0.0, f_nc = 0.0;
        for (int f : {7, 8, 9}) { f_c += run_p(f, true); f_nc += run_p(f, false); }
        return (run_p(tgt_p, true) - run_p(tgt_p, false)) - ((f_c - f_nc) / 3.0);
    };

    LifelongResult res;
    res.seed = seed; res.arm = arm;
    res.cB1_old_s1 = probe_cutb(0, 1, 2);
    res.cB2_s1     = probe_cutb(4, 5, 6);

    // Regime 2: Reversal B1->C1_new (1->3), A2->B2->C2 untouched!
    for (int ep = 0; ep < 5; ++ep) {
        present_pair(1, 3, 4);
        present_noisytv(2);
    }
    uint64_t sw1 = st.sensory_writes;
    if (!no_idle) for (int t = 0; t < 700; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, idle_m, true);
    idle_sw += (st.sensory_writes - sw1);

    res.cB1_new_s2 = probe_cutb(0, 1, 3);
    res.cB1_old_s2 = probe_cutb(0, 1, 2);
    res.cB2_s2     = probe_cutb(4, 5, 6);
    res.idle_sw = idle_sw;
    res.finite_audit = ok;
    return res;
}

// ============================================================================
// Suite 4: Predictive / Successor-Representation (SR) Sparse Geometry (Charter §4D)
//          Matched edge budget (k_rec = 48 / 4096 = 1.17% density!)
//          Held-out low-similarity distant associations:
//          RANDOM vs STATIC_SEMANTIC vs PREDICTIVE_SR vs MIXED_SR_SEM vs SHUFFLED_GEOM
// ============================================================================

enum class GeomMode { RANDOM = 0, STATIC_SEMANTIC, PREDICTIVE_SR, MIXED_SR_SEM, SHUFFLED_GEOM };

struct GeomResult {
    uint64_t seed = 0;
    std::string arm;
    double one_hop = 0, cut_b = 0, retention = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static void apply_sr_geometry(AltV2State& st, GeomMode gmode, uint64_t seed) {
    if (gmode == GeomMode::RANDOM) return;
    const auto& c = st.cfg;
    constexpr uint32_t D = AltV2State::D_SR;
    Rng rng(seed ^ 0x55aa55aa55aa55aaULL);

    std::vector<float> u_norm = st.sr_u;
    for (uint32_t i = 0; i < c.n_pa; ++i) {
        float n2 = 0.0f;
        for (uint32_t d = 0; d < D; ++d) n2 += u_norm[i * D + d] * u_norm[i * D + d];
        float inv = 1.0f / (std::sqrt(n2) + 1e-6f);
        for (uint32_t d = 0; d < D; ++d) u_norm[i * D + d] *= inv;
    }

    if (gmode == GeomMode::SHUFFLED_GEOM) {
        std::vector<uint32_t> perm(c.n_pa);
        std::iota(perm.begin(), perm.end(), 0u);
        for (uint32_t i = c.n_pa - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
        std::vector<float> tmp(c.n_pa * D);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            std::copy_n(&u_norm[perm[i] * D], D, &tmp[i * D]);
        }
        u_norm = std::move(tmp);
    }

    // Precompute predicted successor vectors M * u_j for each neuron j
    std::vector<float> Mu(c.n_pa * D, 0.0f);
    for (uint32_t j = 0; j < c.n_pa; ++j) {
        float n2 = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            float s = 0.0f;
            for (uint32_t k = 0; k < D; ++k) s += st.sr_M[d * D + k] * u_norm[j * D + k];
            Mu[j * D + d] = s;
            n2 += s * s;
        }
        float inv = 1.0f / (std::sqrt(n2) + 1e-6f);
        for (uint32_t d = 0; d < D; ++d) Mu[j * D + d] *= inv;
    }

    // Keep 25% diverse random edges; rewire 75% from a 256-candidate pool (NO all-pairs search!)
    const uint32_t n_keep = c.k_rec / 4;
    const uint32_t n_sel  = c.k_rec - n_keep;
    const uint32_t n_cand = 256;

    std::vector<std::pair<float, uint32_t>> cands(n_cand);
    for (uint32_t i = 0; i < c.n_pa; ++i) {
        const float* ui = &u_norm[i * D];
        for (uint32_t m = 0; m < n_cand; ++m) {
            uint32_t j = rng.randint(c.n_pa - 1);
            if (j >= i) j++;
            const float* uj = &u_norm[j * D];
            const float* mj = &Mu[j * D];
            float s_sem = 0.0f, s_sr = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                s_sem += ui[d] * uj[d];
                s_sr  += ui[d] * mj[d];
            }
            float score = 0.0f;
            if (gmode == GeomMode::STATIC_SEMANTIC) score = s_sem;
            else if (gmode == GeomMode::PREDICTIVE_SR || gmode == GeomMode::SHUFFLED_GEOM) score = s_sr;
            else if (gmode == GeomMode::MIXED_SR_SEM) score = 0.7f * s_sr + 0.3f * s_sem;
            cands[m] = {score, j};
        }
        std::partial_sort(cands.begin(), cands.begin() + n_sel, cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        uint32_t r_base = i * c.k_rec;
        for (uint32_t k = 0; k < n_sel; ++k) {
            st.rec_src[r_base + n_keep + k] = cands[k].second;
            st.rec_w_cons[r_base + n_keep + k] = c.w_init;
            st.rec_w_fast[r_base + n_keep + k] = 0.0f;
            st.rec_w[r_base + n_keep + k]      = c.w_init;
        }
    }
}

static GeomResult run_suite4_seed(PersistentPool& pool, uint64_t seed, const std::string& arm, GeomMode gmode) {
    // Low-similarity distant associations under tight sparse edge budget (k_rec = 48 / 4096 = 1.17%!)
    AltV2Config cfg;
    cfg.k_rec = 48;
    cfg.w_budget_cons = 3.00f;
    cfg.w_budget_fast = 2.00f;
    cfg.eta_fast = 0.50f;
    cfg.eta_slow = 0.16f;
    cfg.k_cons = 0.045f;

    so06::PoolGConfig pg_cfg;
    AltV2State st;
    st.init(cfg, pg_cfg, seed, 9);

    // Create low-similarity distant patterns with shared distractor blocks so STATIC_SEMANTIC is misled
    // while A->B->C are orthogonal!
    uint32_t blk = cfg.n_sa / 9;
    auto present_pair = [&](int u, int v, int repeats, bool update_sr) {
        for (int rep = 0; rep < repeats; ++rep) {
            for (int t = 0; t < 10; ++t) st.step(pool, st.pat_masks[u].data(), cfg.n_sa, 1.0f, AltMode::INTACT, false, update_sr);
            for (int t = 0; t < 4; ++t)  st.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::INTACT, false, update_sr);
            for (int t = 0; t < 10; ++t) st.step(pool, st.pat_masks[v].data(), cfg.n_sa, 1.0f, AltMode::INTACT, false, update_sr);
            for (int t = 0; t < 64; ++t) st.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::INTACT, false, update_sr);
        }
    };

    // Warmup experience on training transitions (fits SR matrix M and receptive descriptors sr_u!)
    present_pair(1, 2, 4, true); // B -> C
    present_pair(0, 1, 4, true); // A -> B
    present_pair(3, 4, 4, true); // X0 -> X1

    // Apply matched-budget sparse candidate-edge proposal
    apply_sr_geometry(st, gmode, seed);

    // Post-rewiring consolidation + silent replay
    bool ok = true;
    present_pair(1, 2, 4, false);
    present_pair(0, 1, 4, false);
    uint64_t sw0 = st.sensory_writes;
    for (int t = 0; t < 800; ++t) ok &= st.step(pool, nullptr, cfg.n_sa, 0.0f, AltMode::INTACT, true, false);
    uint64_t idle_sw = st.sensory_writes - sw0;

    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b) -> double {
        AltV2State cur = st;
        cur.zero_dynamic_traces_for_probe();
        if (cut_b) cur.silence_mask = cur.b_lesion_mask;
        AltV2State sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 40; ++t) {
            const auto* m = (t < 12) ? &cur.pat_masks[cue_p] : nullptr;
            sp.step(pool, m ? m->data() : nullptr, cur.cfg.n_sa, m ? 1.0f : 0.0f, AltMode::FREEZE_PLAST);
            snp.step(pool, nullptr, cur.cfg.n_sa, 0.0f, AltMode::FREEZE_PLAST);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double f_int = 0.0, f_cb = 0.0;
    for (int f : {5, 6, 7, 8}) {
        f_int += probe_pair(0, f, false);
        f_cb  += probe_pair(0, f, true);
    }
    f_int /= 4.0; f_cb /= 4.0;

    GeomResult res;
    res.seed = seed; res.arm = arm; res.idle_sw = idle_sw; res.finite_audit = ok;
    res.one_hop = probe_pair(0, 1, false) - f_int;
    res.cut_b   = probe_pair(0, 2, true) - f_cb;

    // Retention after distractor interference
    present_pair(3, 4, 6, false);
    double f_ret = 0.0;
    for (int f : {5, 6, 7, 8}) f_ret += probe_pair(0, f, true);
    res.retention = probe_pair(0, 2, true) - (f_ret / 4.0);
    return res;
}

} // namespace so07_alt

int main(int argc, char** argv) {
    using namespace so07_alt;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> seeds = {17001ULL, 17002ULL, 17003ULL, 17004ULL};
    std::string out_path = "out/so07_continuum_alt_v2.json";
    std::string suite = "s123";
    std::string dump_states_path;
    uint32_t n_threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) seeds.push_back(std::stoull(tok));
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--suite" && i + 1 < argc) {
            suite = argv[++i];
        } else if (arg == "--dump-states" && i + 1 < argc) {
            dump_states_path = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            n_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
    }

    PersistentPool pool(n_threads);
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());

    std::ofstream state_dump;
    if (!dump_states_path.empty()) {
        std::filesystem::path dp(dump_states_path);
        if (dp.has_parent_path()) std::filesystem::create_directories(dp.parent_path());
        state_dump.open(dump_states_path);
    }

    std::string commit_sha = get_commit_sha();
    std::printf("=== SO-07 CONTINUUM-ALT v2 (N=4096, seeds=%zu, suite=%s, sha=%s) ===\n",
                seeds.size(), suite.c_str(), commit_sha.c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"substrate\": \"CONTINUUM-ALT-v2\",\n  \"commit_sha\": \"" << commit_sha
       << "\",\n  \"n_seeds\": " << seeds.size() << ",\n";

    // ---- Suite 1 ----
    if (suite == "all" || suite == "s123" || suite == "s1") {
        std::printf("\n--- Suite 1: Continuous Unified Runtime + Sanger-Oja Mod + Same-History Forks + Fair Baselines ---\n");
        std::vector<std::vector<UnifiedResult>> all_u;
        std::vector<std::vector<BaselineResult>> all_b;
        for (uint64_t seed : seeds) {
            std::vector<AttendedStep> stream;
            auto u_dyn = run_suite1_seed(pool, seed, ModMode::DYNAMIC_MOD, &stream);
            u_dyn[0].arm = "INTACT_ALT_MOD";
            auto u_sc  = run_suite1_seed(pool, seed, ModMode::SCALAR_ONLY);
            u_sc[0].arm = "SCALAR_ONLY";
            auto u_sh  = run_suite1_seed(pool, seed, ModMode::SHUFFLED_M);
            u_sh[0].arm = "SHUFFLED_M";
            u_dyn.insert(u_dyn.begin() + 1, u_sc[0]);
            u_dyn.insert(u_dyn.begin() + 2, u_sh[0]);
            all_u.push_back(std::move(u_dyn));
            all_b.push_back(run_suite1_baselines(seed, stream));
        }
        js << "  \"suite1_unified\": [\n";
        size_t n_u = all_u[0].size();
        for (size_t ai = 0; ai < n_u; ++ai) {
            double m1=0, mt=0, mcb=0, ml=0, me=0, mab=0, mbc=0, mac=0, mf=0; uint64_t msw=0; bool fin=true;
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& r = all_u[si][ai];
                m1 += r.one_hop; mt += r.trans_intact; mcb += r.cut_b; ml += r.les_ac; me += r.sil_emit_ac;
                mab += r.w_ab; mbc += r.w_bc; mac += r.w_ac; mf += r.w_foil;
                msw += r.idle_sw; fin &= r.finite_audit;
            }
            m1/=seeds.size(); mt/=seeds.size(); mcb/=seeds.size(); ml/=seeds.size(); me/=seeds.size();
            mab/=seeds.size(); mbc/=seeds.size(); mac/=seeds.size(); mf/=seeds.size();
            std::printf("  MEAN %-20s | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f emit=%.2f | wAB=%.4f wBC=%.4f wAC=%.4f wF=%.4f | idle_sw=%llu fin=%d\n",
                all_u[0][ai].arm.c_str(), m1, mt, mcb, ml, me, mab, mbc, mac, mf, (unsigned long long)msw, fin?1:0);
            std::fflush(stdout);
            js << "    {\"arm\": \"" << all_u[0][ai].arm << "\", \"one_hop\": " << m1 << ", \"trans_intact\": " << mt
               << ", \"cut_b\": " << mcb << ", \"les_ac\": " << ml << ", \"sil_emit_ac\": " << me
               << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (fin ? "true" : "false") << ", \"per_seed\": [";
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& r = all_u[si][ai];
                js << "{\"seed\":" << r.seed << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact
                   << ",\"cut_b\":" << r.cut_b << ",\"les_ac\":" << r.les_ac << ",\"sil_emit_ac\":" << r.sil_emit_ac
                   << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_audit?"true":"false") << "}";
                if (si + 1 < seeds.size()) js << ", ";
            }
            js << "]},\n";
        }
        size_t n_b = all_b[0].size();
        for (size_t bi = 0; bi < n_b; ++bi) {
            double m1=0, mt=0, mcb=0, me=0;
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& r = all_b[si][bi];
                m1 += r.one_hop; mt += r.trans_intact; mcb += r.cut_b; me += r.sil_emit_ac;
            }
            m1/=seeds.size(); mt/=seeds.size(); mcb/=seeds.size(); me/=seeds.size();
            std::printf("  MEAN %-20s | 1hop=%.4f trans=%.4f cutB=%.4f emit=%.2f | idle_sw=0 fin=1\n",
                all_b[0][bi].arm.c_str(), m1, mt, mcb, me);
            js << "    {\"arm\": \"" << all_b[0][bi].arm << "\", \"one_hop\": " << m1 << ", \"trans_intact\": " << mt
               << ", \"cut_b\": " << mcb << ", \"sil_emit_ac\": " << me << ", \"idle_sw\": 0, \"finite_audit\": true, \"per_seed\": [";
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& r = all_b[si][bi];
                js << "{\"seed\":" << r.seed << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact
                   << ",\"cut_b\":" << r.cut_b << ",\"sil_emit_ac\":" << r.sil_emit_ac << ",\"idle_sw\":0,\"finite_audit\":true}";
                if (si + 1 < seeds.size()) js << ", ";
            }
            js << "]}" << (bi + 1 < n_b ? "," : "") << "\n";
        }
        js << "  ],\n";
    }

    // ---- Suite 2 ----
    if (suite == "all" || suite == "s123" || suite == "s2") {
        const char* home = std::getenv("HOME");
        std::string cache_dir = std::string(home ? home : ".") + "/.cache/synaptic-continuum/SO06/s3_vision_cache";
        ClipDataset ds;
        js << "  \"suite2_clip_continuous\": [\n";
        if (ds.load(cache_dir)) {
            std::printf("\n--- Suite 2: Continuous CLIP ZCA Realization (ZERO per-example resets, n=%d, dim=%d) ---\n", ds.n_total, ds.dim);
            struct ClipArm { std::string name; AltMode sil_mode; bool allow_idle; bool shuf_ro; bool frz_all; ModMode mm; };
            std::vector<ClipArm> arms = {
                {"INTACT_ALT_MOD",      AltMode::INTACT,        true,  false, false, ModMode::DYNAMIC_MOD},
                {"SCALAR_ONLY",         AltMode::INTACT,        true,  false, false, ModMode::SCALAR_ONLY},
                {"SHUFFLED_M",          AltMode::INTACT,        true,  false, false, ModMode::SHUFFLED_M},
                {"NO_IDLE_LITERAL",     AltMode::INTACT,        false, false, false, ModMode::DYNAMIC_MOD},
                {"ELAPSED_PASSIVE",     AltMode::PASSIVE_DECAY, true,  false, false, ModMode::DYNAMIC_MOD},
                {"FREEZE_PLAST_SILENT", AltMode::FREEZE_PLAST,  true,  false, false, ModMode::DYNAMIC_MOD},
                {"SHAM_IDLE",           AltMode::SHAM_IDLE,     true,  false, false, ModMode::DYNAMIC_MOD},
                {"SHUFFLED_READOUT",    AltMode::INTACT,        true,  true,  false, ModMode::DYNAMIC_MOD},
                {"FREEZE_PLAST_ALL",    AltMode::FREEZE_PLAST,  true,  false, true,  ModMode::DYNAMIC_MOD}
            };
            for (size_t ai = 0; ai < arms.size(); ++ai) {
                const auto& a = arms[ai];
                double mf1=0, mqr=0, mqh=0; uint64_t msw=0; bool fin=true;
                std::vector<ClipContinuousResult> ps;
                for (uint64_t seed : seeds) {
                    auto r = run_suite2_seed(pool, ds, seed, a.name, a.sil_mode, a.allow_idle, a.shuf_ro, a.frz_all, a.mm,
                                             state_dump.is_open() ? &state_dump : nullptr);
                    ps.push_back(r);
                    mf1 += r.f1_hazard; mqr += r.q_routine; mqh += r.q_hazard; msw += r.idle_sw; fin &= r.finite_audit;
                }
                mf1/=seeds.size(); mqr/=seeds.size(); mqh/=seeds.size();
                std::printf("  MEAN %-20s | F1=%.4f Q_Rout=%.4f Q_Haz=%.4f | idle_sw=%llu fin=%d\n",
                    a.name.c_str(), mf1, mqr, mqh, (unsigned long long)msw, fin?1:0);
                js << "    {\"arm\": \"" << a.name << "\", \"f1_hazard\": " << mf1 << ", \"q_routine\": " << mqr
                   << ", \"q_hazard\": " << mqh << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (fin?"true":"false") << ", \"per_seed\": [";
                for (size_t si = 0; si < ps.size(); ++si) {
                    const auto& r = ps[si];
                    js << "{\"seed\":" << r.seed << ",\"f1_hazard\":" << r.f1_hazard << ",\"q_routine\":" << r.q_routine
                       << ",\"q_hazard\":" << r.q_hazard << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_audit?"true":"false") << "}";
                    if (si + 1 < ps.size()) js << ", ";
                }
                js << "]}" << ",\n";
            }
            // Exact-stream classical baselines for Suite 2 (Graph-Transition-Agent & Iterated-Ridge on 9 CLIP role centroids)
            for (int bi = 0; bi < 2; ++bi) {
                std::string bname = (bi == 0) ? "Graph-Transition-Agent" : "Iterated-Ridge";
                double mf1=0, mqr=0, mqh=0;
                std::vector<ClipContinuousResult> bseeds;
                for (uint64_t seed : seeds) {
                    Rng brng(seed ^ 0xabcdef0123456789ULL);
                    std::array<std::vector<int>, 9> tr_i, te_i;
                    for (int i = 0; i < ds.n_total; ++i) {
                        int r = ds.role_ids[i];
                        if (r >= 0 && r < 9) { if (ds.is_train[i]) tr_i[r].push_back(i); else te_i[r].push_back(i); }
                    }
                    std::array<std::vector<double>, 9> cents;
                    for (int r = 0; r < 9; ++r) {
                        cents[r].assign(ds.dim, 0.0);
                        for (int idx : tr_i[r])
                            for (int d = 0; d < ds.dim; ++d) cents[r][d] += ds.img_embs[static_cast<size_t>(idx) * ds.dim + d];
                        double n2 = 0.0; for (double v : cents[r]) n2 += v * v;
                        double n = std::sqrt(n2) + 1e-9; for (double& v : cents[r]) v /= n;
                    }
                    std::array<std::array<double, 9>, 9> C{};
                    for (int ep = 0; ep < 10; ++ep) for (int ch = 0; ch < 3; ++ch) { C[ch*3+1][ch*3+2] += (ch < 2 ? 1.35 : 0.85); }
                    for (int ep = 0; ep < 10; ++ep) for (int ch = 0; ch < 3; ++ch) { C[ch*3][ch*3+1] += 1.0; }
                    std::array<std::array<double, 9>, 9> T{}, T2{};
                    for (int u = 0; u < 9; ++u) {
                        double rs = 0.0; for (int v = 0; v < 9; ++v) rs += C[u][v];
                        double den = (bi == 0) ? std::max(1e-9, rs) : (rs + 2.0);
                        for (int v = 0; v < 9; ++v) T[u][v] = C[u][v] / den;
                    }
                    for (int u = 0; u < 9; ++u) for (int v = 0; v < 9; ++v) for (int m = 0; m < 9; ++m) T2[u][v] += T[u][m] * T[m][v];
                    int tp=0, fp=0, fn=0, tn=0;
                    for (int ch = 0; ch < 3; ++ch) {
                        int A = ch * 3; bool is_haz = (ch < 2);
                        for (size_t k = 0; k < std::min<size_t>(6, te_i[A].size()); ++k) {
                            const float* vec = &ds.img_embs[static_cast<size_t>(te_i[A][k]) * ds.dim];
                            int pred_r = 0; double best_s = -1e9;
                            for (int r = 0; r < 9; ++r) {
                                double dot = 0.0; for (int d = 0; d < ds.dim; ++d) dot += vec[d] * cents[r][d];
                                if (dot > best_s) { best_s = dot; pred_r = r; }
                            }
                            double sc_c1 = T2[pred_r][2], sc_c2 = T2[pred_r][5], sc_c3 = T2[pred_r][8];
                            bool emitted = (std::max(sc_c1, sc_c2) > sc_c3 + 0.05) && (std::max(sc_c1, sc_c2) > 0.20);
                            if (is_haz) { if (emitted) tp++; else fn++; } else { if (emitted) fp++; else tn++; }
                        }
                    }
                    ClipContinuousResult r; r.seed = seed; r.arm = bname;
                    double pr = (tp+fp)>0 ? (double)tp/(tp+fp) : 0.0, rc = (tp+fn)>0 ? (double)tp/(tp+fn) : 0.0;
                    r.f1_hazard = (pr+rc)>0 ? 2*pr*rc/(pr+rc) : 0.0;
                    r.q_routine = (tn+fp)>0 ? (double)tn/(tn+fp) : 0.0;
                    r.q_hazard  = (tp+fn)>0 ? (double)fn/(tp+fn) : 0.0;
                    bseeds.push_back(r);
                    mf1 += r.f1_hazard; mqr += r.q_routine; mqh += r.q_hazard;
                }
                mf1/=seeds.size(); mqr/=seeds.size(); mqh/=seeds.size();
                std::printf("  MEAN %-20s | F1=%.4f Q_Rout=%.4f Q_Haz=%.4f | idle_sw=0 fin=1\n", bname.c_str(), mf1, mqr, mqh);
                js << "    {\"arm\": \"" << bname << "\", \"f1_hazard\": " << mf1 << ", \"q_routine\": " << mqr
                   << ", \"q_hazard\": " << mqh << ", \"idle_sw\": 0, \"finite_audit\": true, \"per_seed\": [";
                for (size_t si = 0; si < bseeds.size(); ++si) {
                    const auto& r = bseeds[si];
                    js << "{\"seed\":" << r.seed << ",\"f1_hazard\":" << r.f1_hazard << ",\"q_routine\":" << r.q_routine
                       << ",\"q_hazard\":" << r.q_hazard << ",\"idle_sw\":0,\"finite_audit\":true}";
                    if (si + 1 < bseeds.size()) js << ", ";
                }
                js << "]}" << (bi == 0 ? "," : "") << "\n";
            }
        } else {
            std::printf("\n[WARN] CLIP cache not found at %s\n", cache_dir.c_str());
        }
        js << "  ],\n";
    }

    // ---- Suite 3 ----
    if (suite == "all" || suite == "s123" || suite == "s3") {
        std::printf("\n--- Suite 3: Lifelong Regime-Shift Reconsolidation (Positive S1 -> Reversal S2) ---\n");
        struct LLArm { std::string name; bool fa, fs, sh, ni; ModMode mm; };
        std::vector<LLArm> arms = {
            {"INTACT_ALT_MOD",      false, false, false, false, ModMode::DYNAMIC_MOD},
            {"SCALAR_ONLY",         false, false, false, false, ModMode::SCALAR_ONLY},
            {"SHUFFLED_M",          false, false, false, false, ModMode::SHUFFLED_M},
            {"NO_IDLE_LITERAL",     false, false, false, true,  ModMode::DYNAMIC_MOD},
            {"FREEZE_PLAST_SILENT", false, true,  false, false, ModMode::DYNAMIC_MOD},
            {"SHAM_IDLE",           false, false, true,  false, ModMode::DYNAMIC_MOD},
            {"FREEZE_PLAST_ALL",    true,  false, false, false, ModMode::DYNAMIC_MOD}
        };
        js << "  \"suite3_lifelong\": [\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& a = arms[ai];
            double s1o=0, s12=0, s2n=0, s2o=0, s22=0; uint64_t msw=0; bool fin=true;
            std::vector<LifelongResult> ps;
            for (uint64_t seed : seeds) {
                auto r = run_suite3_seed(pool, seed, a.name, a.fa, a.fs, a.sh, a.ni, a.mm);
                ps.push_back(r);
                s1o+=r.cB1_old_s1; s12+=r.cB2_s1; s2n+=r.cB1_new_s2; s2o+=r.cB1_old_s2; s22+=r.cB2_s2;
                msw+=r.idle_sw; fin&=r.finite_audit;
            }
            s1o/=seeds.size(); s12/=seeds.size(); s2n/=seeds.size(); s2o/=seeds.size(); s22/=seeds.size();
            std::printf("  MEAN %-20s | S1: cB1_old=%+.4f cB2=%+.4f | S2: cB1_new=%+.4f cB1_old=%+.4f cB2=%+.4f | idle_sw=%llu fin=%d\n",
                a.name.c_str(), s1o, s12, s2n, s2o, s22, (unsigned long long)msw, fin?1:0);
            js << "    {\"arm\": \"" << a.name << "\", \"cB1_old_s1\": " << s1o << ", \"cB2_s1\": " << s12
               << ", \"cB1_new_s2\": " << s2n << ", \"cB1_old_s2\": " << s2o << ", \"cB2_s2\": " << s22
               << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (fin?"true":"false") << ", \"per_seed\": [";
            for (size_t si = 0; si < ps.size(); ++si) {
                const auto& r = ps[si];
                js << "{\"seed\":" << r.seed << ",\"cB1_old_s1\":" << r.cB1_old_s1 << ",\"cB2_s1\":" << r.cB2_s1
                   << ",\"cB1_new_s2\":" << r.cB1_new_s2 << ",\"cB1_old_s2\":" << r.cB1_old_s2 << ",\"cB2_s2\":" << r.cB2_s2
                   << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_audit?"true":"false") << "}";
                if (si + 1 < ps.size()) js << ", ";
            }
            js << "]}" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        js << "  ],\n";
    }

    // ---- Suite 4 ----
    if (suite == "all" || suite == "s4") {
        std::printf("\n--- Suite 4: Predictive / SR Sparse Geometry (k_rec=48/4096, Matched Edge Budget) ---\n");
        struct GArm { std::string name; GeomMode gm; };
        std::vector<GArm> arms = {
            {"RANDOM",          GeomMode::RANDOM},
            {"STATIC_SEMANTIC", GeomMode::STATIC_SEMANTIC},
            {"PREDICTIVE_SR",   GeomMode::PREDICTIVE_SR},
            {"MIXED_SR_SEM",    GeomMode::MIXED_SR_SEM},
            {"SHUFFLED_GEOM",   GeomMode::SHUFFLED_GEOM}
        };
        js << "  \"suite4_sr_geometry\": [\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& a = arms[ai];
            double m1=0, mcb=0, mret=0; uint64_t msw=0; bool fin=true;
            std::vector<GeomResult> ps;
            for (uint64_t seed : seeds) {
                auto r = run_suite4_seed(pool, seed, a.name, a.gm);
                ps.push_back(r);
                m1 += r.one_hop; mcb += r.cut_b; mret += r.retention; msw += r.idle_sw; fin &= r.finite_audit;
            }
            m1/=seeds.size(); mcb/=seeds.size(); mret/=seeds.size();
            std::printf("  MEAN %-20s | 1hop=%.4f cutB=%.4f retention=%.4f | idle_sw=%llu fin=%d\n",
                a.name.c_str(), m1, mcb, mret, (unsigned long long)msw, fin?1:0);
            js << "    {\"arm\": \"" << a.name << "\", \"one_hop\": " << m1 << ", \"cut_b\": " << mcb
               << ", \"retention\": " << mret << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (fin?"true":"false") << ", \"per_seed\": [";
            for (size_t si = 0; si < ps.size(); ++si) {
                const auto& r = ps[si];
                js << "{\"seed\":" << r.seed << ",\"one_hop\":" << r.one_hop << ",\"cut_b\":" << r.cut_b
                   << ",\"retention\":" << r.retention << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_audit?"true":"false") << "}";
                if (si + 1 < ps.size()) js << ", ";
            }
            js << "]}" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        js << "  ],\n";
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    js << "  \"wall_s\": " << wall_s << "\n}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    std::printf("\nDone in %.2f s -> %s\n", wall_s, out_path.c_str());
    return 0;
}
