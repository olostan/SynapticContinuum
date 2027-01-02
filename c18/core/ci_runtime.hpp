#pragma once
// Campaign 18 — Continuum-I Host Runtime Controller
// Manages VRAM SoA allocation, live observe() with unsolicited attentional resonance capture,
// reversible multi-evidence shadow belief updating, multi-timescale leaky temporal context,
// GPU endogenous rounds (zero host-dispatched Q1->Q2), and atomic CH03 snapshots.

#include "ci_types.hpp"
#include "ci_checkpoint.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace c18 {

// Defined in ci_kernels.cu
void launch_ci_endo_round(CIDeviceState st, CIConfig cfg, uint64_t cur_occ, int n_curr);

#define CI_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        throw std::runtime_error(cudaGetErrorString(_e)); \
    } \
} while (0)

class CIRuntime {
public:
    CIConfig cfg;
    CIDeviceState dev;

    // Host mirrors for fast O(active * D) routing, resonance check, & read-only predict
    int32_t h_n_active = 0;
    std::vector<int32_t> h_active_ids;
    std::vector<int32_t> h_is_active;
    std::vector<int32_t> h_anc_count;
    std::vector<int32_t> h_core_head;
    std::vector<int32_t> h_res_head;
    std::vector<int32_t> h_res_count;
    std::vector<int32_t> h_is_structured;
    std::vector<int32_t> h_promoted_slot;

    std::vector<float> h_mu_x;
    std::vector<float> h_mu_y;
    std::vector<float> h_anc_x;
    std::vector<float> h_fit_anc_x;      // P0-2: committed grounded-fit anchor basis
    std::vector<int32_t> h_fit_anc_count;// P0-2: committed grounded-fit anchor count
    std::vector<float> h_alpha;
    std::vector<float> h_res_vec;
    std::vector<float> h_tension;
    std::vector<float> h_null_ratio;
    std::vector<float> h_loo_r2;

    std::vector<int32_t> h_hyp_status;
    std::vector<int32_t> h_hyp_origin;
    std::vector<int32_t> h_hyp_ev_cnt;
    std::vector<float> h_hyp_log_ev;
    std::vector<float> h_hyp_u_dir;
    std::vector<float> h_hyp_delta_s;

    // Online global covariance & mean (host-maintained, synced to VRAM)
    std::vector<float> h_mu_global;
    std::vector<float> h_cov_global;
    int64_t h_obs_global = 0;

    // Multi-timescale leaky temporal context (tau = {2, 6, 18})
    std::vector<float> h_fast, h_mid, h_slow;

    // Lifetime telemetry
    uint64_t obs_count = 0;
    uint64_t endo_rounds = 0;
    double phys_time_s = 0.0;
    uint64_t stat_resonance_captures = 0;

    bool allocated = false;

    explicit CIRuntime(const CIConfig& c) : cfg(c) { allocate(); }
    ~CIRuntime() { free_device(); }
    CIRuntime(const CIRuntime&) = delete;
    CIRuntime& operator=(const CIRuntime&) = delete;

    void allocate() {
        if (allocated) free_device();
        const int K = cfg.K;
        dev.K = K;

        auto alloc_zero = [](auto*& ptr, size_t count) {
            CI_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(*ptr)));
            CI_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(*ptr)));
        };

        alloc_zero(dev.active_ids, K);
        alloc_zero(dev.n_active, 1);
        alloc_zero(dev.is_active, K);
        alloc_zero(dev.anc_count, K);
        alloc_zero(dev.core_head, K);
        alloc_zero(dev.res_head, K);
        alloc_zero(dev.res_count, K);
        alloc_zero(dev.dirty, K);
        alloc_zero(dev.last_depth, K);
        alloc_zero(dev.depth_next, K);

        alloc_zero(dev.anc_x, (size_t)K * CI_MAX_ANC * CI_D);
        alloc_zero(dev.anc_y, (size_t)K * CI_MAX_ANC * CI_D);
        alloc_zero(dev.anc_occ, (size_t)K * CI_MAX_ANC);

        alloc_zero(dev.mu_x, (size_t)K * CI_D);
        alloc_zero(dev.mu_y, (size_t)K * CI_D);
        alloc_zero(dev.alpha, (size_t)K * CI_MAX_ANC * CI_D);
        alloc_zero(dev.cov_local, (size_t)K * CI_D * CI_D);
        alloc_zero(dev.loo_r2, K);
        alloc_zero(dev.train_mse, K);
        alloc_zero(dev.is_structured, K);

        alloc_zero(dev.cov_global, (size_t)CI_D * CI_D);
        alloc_zero(dev.mu_global, CI_D);
        alloc_zero(dev.obs_global, 1);

        alloc_zero(dev.u_null, (size_t)K * CI_D);
        alloc_zero(dev.null_ratio, K);
        alloc_zero(dev.res_vec, (size_t)K * CI_D);
        alloc_zero(dev.tension, K);

        alloc_zero(dev.hyp_status, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_origin, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_src_a, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_src_b, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_ev_cnt, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_energy, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_log_ev, (size_t)K * CI_MAX_IMAG);
        alloc_zero(dev.hyp_u_dir, (size_t)K * CI_MAX_IMAG * CI_D);
        alloc_zero(dev.hyp_delta_s, (size_t)K * CI_MAX_IMAG * CI_D);
        alloc_zero(dev.promoted_slot, K);

        alloc_zero(dev.last_resolved_u, (size_t)K * CI_D);
        alloc_zero(dev.just_resolved, K);

        alloc_zero(dev.q_curr, CI_Q_CAP);
        alloc_zero(dev.q_curr_n, 1);
        alloc_zero(dev.q_next, CI_Q_CAP);
        alloc_zero(dev.q_next_n, 1);
        alloc_zero(dev.q_in_next, K);

        alloc_zero(dev.events, CI_MAX_EVENTS);
        alloc_zero(dev.n_events, 1);

        alloc_zero(dev.stat_imag_opened, 1);
        alloc_zero(dev.stat_superposed, 1);
        alloc_zero(dev.stat_confirmed, 1);
        alloc_zero(dev.stat_refuted, 1);
        alloc_zero(dev.stat_revoked, 1);
        alloc_zero(dev.stat_satiated, 1);
        alloc_zero(dev.stat_reverse_renewals, 1);
        alloc_zero(dev.stat_commutators, 1);

        // Init promoted_slot = -1 and depth_next = INT32_MAX
        h_promoted_slot.assign(K, -1);
        CI_CUDA_CHECK(cudaMemcpy(dev.promoted_slot, h_promoted_slot.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<int32_t> init_dn(K, 0x7fffffff);
        CI_CUDA_CHECK(cudaMemcpy(dev.depth_next, init_dn.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));

        h_n_active = 0;
        h_active_ids.assign(K, 0);
        h_is_active.assign(K, 0);
        h_anc_count.assign(K, 0);
        h_core_head.assign(K, 0);
        h_res_head.assign(K, 0);
        h_res_count.assign(K, 0);
        h_is_structured.assign(K, 0);
        h_mu_x.assign((size_t)K * CI_D, 0.0f);
        h_mu_y.assign((size_t)K * CI_D, 0.0f);
        h_anc_x.assign((size_t)K * CI_MAX_ANC * CI_D, 0.0f);
        h_fit_anc_x.assign((size_t)K * CI_MAX_ANC * CI_D, 0.0f);
        h_fit_anc_count.assign(K, 0);
        h_alpha.assign((size_t)K * CI_MAX_ANC * CI_D, 0.0f);
        h_res_vec.assign((size_t)K * CI_D, 0.0f);
        h_tension.assign(K, 0.0f);
        h_null_ratio.assign(K, 0.0f);
        h_loo_r2.assign(K, 0.0f);
        h_hyp_status.assign((size_t)K * CI_MAX_IMAG, HYP_EMPTY);
        h_hyp_origin.assign((size_t)K * CI_MAX_IMAG, ORIG_NONE);
        h_hyp_ev_cnt.assign((size_t)K * CI_MAX_IMAG, 0);
        h_hyp_log_ev.assign((size_t)K * CI_MAX_IMAG, 0.0f);
        h_hyp_u_dir.assign((size_t)K * CI_MAX_IMAG * CI_D, 0.0f);
        h_hyp_delta_s.assign((size_t)K * CI_MAX_IMAG * CI_D, 0.0f);
        h_mu_global.assign(CI_D, 0.0f);
        h_cov_global.assign((size_t)CI_D * CI_D, 0.0f);
        h_obs_global = 0;
        h_fast.assign(CI_D, 0.0f);
        h_mid.assign(CI_D, 0.0f);
        h_slow.assign(CI_D, 0.0f);

        allocated = true;
    }

    void free_device() {
        if (!allocated) return;
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(dev.active_ids); f(dev.n_active); f(dev.is_active);
        f(dev.anc_count); f(dev.core_head); f(dev.res_head); f(dev.res_count);
        f(dev.dirty); f(dev.last_depth); f(dev.depth_next);
        f(dev.anc_x); f(dev.anc_y); f(dev.anc_occ);
        f(dev.mu_x); f(dev.mu_y); f(dev.alpha); f(dev.cov_local);
        f(dev.loo_r2); f(dev.train_mse); f(dev.is_structured);
        f(dev.cov_global); f(dev.mu_global); f(dev.obs_global);
        f(dev.u_null); f(dev.null_ratio); f(dev.res_vec); f(dev.tension);
        f(dev.hyp_status); f(dev.hyp_origin); f(dev.hyp_src_a); f(dev.hyp_src_b);
        f(dev.hyp_ev_cnt); f(dev.hyp_energy); f(dev.hyp_log_ev);
        f(dev.hyp_u_dir); f(dev.hyp_delta_s); f(dev.promoted_slot);
        f(dev.last_resolved_u); f(dev.just_resolved);
        f(dev.q_curr); f(dev.q_curr_n); f(dev.q_next); f(dev.q_next_n); f(dev.q_in_next);
        f(dev.events); f(dev.n_events);
        f(dev.stat_imag_opened); f(dev.stat_superposed);
        f(dev.stat_confirmed); f(dev.stat_refuted); f(dev.stat_revoked);
        f(dev.stat_satiated); f(dev.stat_reverse_renewals); f(dev.stat_commutators);
        allocated = false;
    }

    // Helper: route x to best matching active chart by cosine similarity to mu_x
    // Returns -1 if no chart matches above cfg.route_cos_thresh (caller allocates new chart)
    int route_chart(const float* x, float* out_best_cos = nullptr) const {
        float xn = 0.0f;
        for (int d = 0; d < CI_D; ++d) xn += x[d] * x[d];
        xn = std::sqrt(xn + 1e-12f);

        int best_k = -1;
        float best_c = -2.0f;
        for (int ai = 0; ai < h_n_active; ++ai) {
            int k = h_active_ids[ai];
            const float* mu = &h_mu_x[k * CI_D];
            float mn = 0.0f, dp = 0.0f;
            for (int d = 0; d < CI_D; ++d) {
                mn += mu[d] * mu[d];
                dp += x[d] * mu[d];
            }
            float c = dp / (xn * std::sqrt(mn + 1e-12f));
            if (c > best_c) { best_c = c; best_k = k; }
        }
        if (out_best_cos) *out_best_cos = best_c;
        if (best_k >= 0 && best_c >= cfg.route_cos_thresh) return best_k;
        return -1;
    }

    // Read-only prediction on chart k using COHERENT committed grounded-fit basis (P0-2 fix!)
    void predict_chart_ro(int k, const float* x, float* y_out) const {
        if (k < 0 || k >= cfg.K || !h_is_active[k] || h_fit_anc_count[k] == 0) {
            for (int d = 0; d < CI_D; ++d) y_out[d] = 0.0f;
            return;
        }
        const float* mux = &h_mu_x[k * CI_D];
        const float* muy = &h_mu_y[k * CI_D];
        for (int d = 0; d < CI_D; ++d) y_out[d] = muy[d];

        int n = h_fit_anc_count[k];
        const float* ax = &h_fit_anc_x[(size_t)k * CI_MAX_ANC * CI_D];
        const float* al = &h_alpha[(size_t)k * CI_MAX_ANC * CI_D];
        for (int i = 0; i < n; ++i) {
            float kv = 0.0f;
            for (int d = 0; d < CI_D; ++d) kv += (x[d] - mux[d]) * (ax[i * CI_D + d] - mux[d]);
            for (int d = 0; d < CI_D; ++d) y_out[d] += kv * al[i * CI_D + d];
        }

        // Apply reversibly confirmed shadow hypothesis ONLY while the chart's nullspace
        // remains structurally unresolved (null_ratio >= thresh) — separates capture count
        // from verified structural resolution (P0-2 fix!).
        int ps = h_promoted_slot[k];
        if (ps >= 0 && ps < CI_MAX_IMAG && h_null_ratio[k] >= cfg.nullspace_ratio_thresh) {
            int hs = k * CI_MAX_IMAG + ps;
            if (h_hyp_status[hs] == HYP_CONFIRMED) {
                const float* u = &h_hyp_u_dir[hs * CI_D];
                const float* ds = &h_hyp_delta_s[hs * CI_D];
                float proj = 0.0f;
                for (int d = 0; d < CI_D; ++d) proj += u[d] * (x[d] - mux[d]);
                for (int d = 0; d < CI_D; ++d) y_out[d] += proj * ds[d];
            }
        }
    }

    // Read-only global prediction (routes automatically, zero state mutation!)
    void predict_ro(const float* x, float* y_out) const {
        int k = route_chart(x);
        if (k < 0) {
            for (int d = 0; d < CI_D; ++d) y_out[d] = 0.0f;
            return;
        }
        predict_chart_ro(k, x, y_out);
    }

    // Explicit chart allocation (returns -1 if full: fail-closed!)
    int allocate_chart(const float* x0, const float* y0) {
        if (h_n_active >= cfg.K) return -1;
        int k = h_n_active;
        h_active_ids[h_n_active++] = k;
        h_is_active[k] = 1;
        for (int d = 0; d < CI_D; ++d) {
            h_mu_x[k * CI_D + d] = x0[d];
            h_mu_y[k * CI_D + d] = y0[d];
        }
        CI_CUDA_CHECK(cudaMemcpy(dev.active_ids + (h_n_active - 1), &k, sizeof(int32_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.n_active, &h_n_active, sizeof(int32_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.mu_x + (size_t)k * CI_D, x0, CI_D * sizeof(float), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.mu_y + (size_t)k * CI_D, y0, CI_D * sizeof(float), cudaMemcpyHostToDevice));
        int32_t one = 1;
        CI_CUDA_CHECK(cudaMemcpy(dev.is_active + k, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
        return k;
    }

    // Enqueue chart k into GPU q_next (used only when new observation touches chart k)
    void enqueue_dirty_chart(int k) {
        int32_t one = 1;
        CI_CUDA_CHECK(cudaMemcpy(dev.dirty + k, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
        int32_t in_q = 0;
        CI_CUDA_CHECK(cudaMemcpy(&in_q, dev.q_in_next + k, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (in_q == 0) {
            int32_t qn = 0;
            CI_CUDA_CHECK(cudaMemcpy(&qn, dev.q_next_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (qn < CI_Q_CAP) {
                CI_CUDA_CHECK(cudaMemcpy(dev.q_next + qn, &k, sizeof(int32_t), cudaMemcpyHostToDevice));
                qn++;
                CI_CUDA_CHECK(cudaMemcpy(dev.q_next_n, &qn, sizeof(int32_t), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.q_in_next + k, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        }
    }

    // Observe a natural world event (x, y) with elapsed dt_s.
    // Performs:
    //   1. Multi-timescale leaky temporal context update (tau = {2, 6, 18})
    //   2. Online Welford global covariance C_global update
    //   3. Chart routing (or fail-closed allocation) + optional explicit forced_chart for controlled locales
    //   4. LIVE UNSOLICITED ATTENTIONAL RESONANCE CHECK: if x resonates with chart k's
    //      imagination-disagreement vector res_vec[k], captures (x, y) into resonance-protected
    //      slots [24..31] AND updates multi-evidence reversible shadow beliefs!
    // Returns chart id k (or -1 if capacity exhausted).
    int observe(const float* x, const float* y, double dt_s = 0.0, int forced_chart = -1) {
        obs_count++;
        if (dt_s > 0.0) phys_time_s += dt_s;

        // 1. Multi-timescale leaky temporal context
        for (int d = 0; d < CI_D; ++d) {
            h_fast[d] = 0.50f * h_fast[d] + 0.50f * x[d];
            h_mid[d]  = 0.8333f * h_mid[d] + 0.1667f * x[d];
            h_slow[d] = 0.9444f * h_slow[d] + 0.0556f * x[d];
        }

        // 2. Online EMA / Welford global covariance update
        h_obs_global++;
        float eta = (h_obs_global < 200) ? (1.0f / (float)h_obs_global) : 0.005f;
        float dx[CI_D];
        for (int d = 0; d < CI_D; ++d) {
            dx[d] = x[d] - h_mu_global[d];
            h_mu_global[d] += eta * dx[d];
        }
        for (int a = 0; a < CI_D; ++a) {
            float* row = &h_cov_global[a * CI_D];
            float da = dx[a];
            for (int b = 0; b < CI_D; ++b) {
                row[b] = (1.0f - eta) * row[b] + eta * da * dx[b];
            }
        }
        // Sync global cov periodically (or every obs when small)
        if (h_obs_global <= 64 || (h_obs_global % 8) == 0) {
            CI_CUDA_CHECK(cudaMemcpy(dev.mu_global, h_mu_global.data(), CI_D * sizeof(float), cudaMemcpyHostToDevice));
            CI_CUDA_CHECK(cudaMemcpy(dev.obs_global, &h_obs_global, sizeof(int64_t), cudaMemcpyHostToDevice));
        }

        // 3. Route to chart
        int k = forced_chart;
        if (k < 0) {
            k = route_chart(x);
            if (k < 0) {
                k = allocate_chart(x, y);
                if (k < 0) return -1; // Fail-closed!
            }
        } else {
            if (k >= cfg.K) return -1;
            if (!h_is_active[k]) {
                h_active_ids[h_n_active++] = k;
                h_is_active[k] = 1;
                for (int d = 0; d < CI_D; ++d) {
                    h_mu_x[k * CI_D + d] = x[d];
                    h_mu_y[k * CI_D + d] = y[d];
                }
                CI_CUDA_CHECK(cudaMemcpy(dev.active_ids + (h_n_active - 1), &k, sizeof(int32_t), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.n_active, &h_n_active, sizeof(int32_t), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.mu_x + (size_t)k * CI_D, x, CI_D * sizeof(float), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.mu_y + (size_t)k * CI_D, y, CI_D * sizeof(float), cudaMemcpyHostToDevice));
                int32_t one = 1;
                CI_CUDA_CHECK(cudaMemcpy(dev.is_active + k, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        }

        // 4. Check Unsolicited Attentional Resonance against chart k's imagination disagreement!
        bool is_resonant = false;
        if (cfg.enable_resonance_capture && h_tension[k] > 0.05f) {
            const float* rv = &h_res_vec[k * CI_D];
            const float* mux = &h_mu_x[k * CI_D];
            float proj = 0.0f;
            for (int d = 0; d < CI_D; ++d) proj += rv[d] * (x[d] - mux[d]);
            float res_score = proj * proj;
            if (res_score >= cfg.resonance_thresh) {
                is_resonant = true;
                stat_resonance_captures++;
            }
        }

        // 5. Update reversible multi-evidence shadow beliefs on chart k BEFORE overwriting anchors!
        bool belief_resolved_now = false;
        float resolved_dir[CI_D];
        std::memset(resolved_dir, 0, sizeof(resolved_dir));
        if (h_is_structured[k] && h_anc_count[k] >= 10) {
            // Compute grounded-only prediction error
            float y_g[CI_D];
            int saved_ps = h_promoted_slot[k];
            h_promoted_slot[k] = -1;
            predict_chart_ro(k, x, y_g);
            h_promoted_slot[k] = saved_ps;

            float e_g = 0.0f;
            for (int d = 0; d < CI_D; ++d) { float dd = y_g[d] - y[d]; e_g += dd * dd; }
            e_g /= CI_D;

            const float* mux = &h_mu_x[k * CI_D];
            bool hyp_changed = false;
            for (int s = 0; s < CI_MAX_IMAG; ++s) {
                int hs = k * CI_MAX_IMAG + s;
                if (h_hyp_status[hs] != HYP_ACTIVE && h_hyp_status[hs] != HYP_CONFIRMED) continue;
                const float* u = &h_hyp_u_dir[hs * CI_D];
                const float* ds = &h_hyp_delta_s[hs * CI_D];
                float proj = 0.0f;
                for (int d = 0; d < CI_D; ++d) proj += u[d] * (x[d] - mux[d]);
                if (std::fabs(proj) < 0.25f) continue; // Only score on genuinely informative events!

                float e_s = 0.0f;
                for (int d = 0; d < CI_D; ++d) {
                    float dd = (y_g[d] + proj * ds[d]) - y[d];
                    e_s += dd * dd;
                }
                e_s /= CI_D;

                float delta = (e_g - e_s) / (e_g + e_s + 1e-4f);
                h_hyp_log_ev[hs] += delta;
                h_hyp_ev_cnt[hs]++;
                hyp_changed = true;

                // Multi-evidence reversible confirmation!
                if (h_hyp_ev_cnt[hs] >= cfg.min_ev_count && h_hyp_log_ev[hs] >= cfg.promote_log_ev) {
                    if (h_hyp_status[hs] != HYP_CONFIRMED) {
                        h_hyp_status[hs] = HYP_CONFIRMED;
                        h_promoted_slot[k] = s;
                        belief_resolved_now = true;
                        std::memcpy(resolved_dir, u, CI_D * sizeof(float));
                        uint64_t one64 = 1;
                        uint64_t cur = 0;
                        CI_CUDA_CHECK(cudaMemcpy(&cur, dev.stat_confirmed, 8, cudaMemcpyDeviceToHost));
                        cur += one64;
                        CI_CUDA_CHECK(cudaMemcpy(dev.stat_confirmed, &cur, 8, cudaMemcpyHostToDevice));
                    }
                }
                // Refutation OR Reversible Revocation!
                if (h_hyp_log_ev[hs] <= cfg.refute_log_ev) {
                    bool was_conf = (h_hyp_status[hs] == HYP_CONFIRMED);
                    h_hyp_status[hs] = HYP_REFUTED;
                    if (h_promoted_slot[k] == s) h_promoted_slot[k] = -1;
                    uint64_t cur = 0;
                    uint64_t* target_stat = was_conf ? dev.stat_revoked : dev.stat_refuted;
                    CI_CUDA_CHECK(cudaMemcpy(&cur, target_stat, 8, cudaMemcpyDeviceToHost));
                    cur++;
                    CI_CUDA_CHECK(cudaMemcpy(target_stat, &cur, 8, cudaMemcpyHostToDevice));
                }
            }
            if (hyp_changed) {
                CI_CUDA_CHECK(cudaMemcpy(dev.hyp_status + k * CI_MAX_IMAG, &h_hyp_status[k * CI_MAX_IMAG], CI_MAX_IMAG * sizeof(int32_t), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.hyp_ev_cnt + k * CI_MAX_IMAG, &h_hyp_ev_cnt[k * CI_MAX_IMAG], CI_MAX_IMAG * sizeof(int32_t), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.hyp_log_ev + k * CI_MAX_IMAG, &h_hyp_log_ev[k * CI_MAX_IMAG], CI_MAX_IMAG * sizeof(float), cudaMemcpyHostToDevice));
                CI_CUDA_CHECK(cudaMemcpy(dev.promoted_slot + k, &h_promoted_slot[k], sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        }

        // 6. Write immutable grounded anchor into contiguous ring (P0-1 fix: ZERO holes!):
        //    - While core ring [0..CI_CORE_ANC-1] is not yet full, ALL observations (including
        //      early resonant ones) append contiguously to core_head without advancing res_head/res_count.
        //    - Once core ring is full (core_head >= CI_CORE_ANC), resonant events write into
        //      protected slots [CI_CORE_ANC..CI_MAX_ANC-1] and routine events wrap in [0..CI_CORE_ANC-1].
        //    - Overflow guard: wrap head back to [CAP .. 2*CAP-1] before INT32_MAX so modulo & min()
        //      invariants (core_head >= CI_CORE_ANC, res_head >= RES_CAP) remain exact forever!
        constexpr int RES_CAP = CI_MAX_ANC - CI_CORE_ANC;
        int slot = 0;
        if (is_resonant && h_core_head[k] >= CI_CORE_ANC) {
            slot = CI_CORE_ANC + (h_res_head[k] % RES_CAP);
            h_res_head[k] = (h_res_head[k] >= (1 << 30)) ? (RES_CAP + ((h_res_head[k] + 1) % RES_CAP)) : (h_res_head[k] + 1);
            if (h_res_count[k] < RES_CAP) h_res_count[k]++;
        } else {
            slot = h_core_head[k] % CI_CORE_ANC;
            h_core_head[k] = (h_core_head[k] >= (1 << 30)) ? (CI_CORE_ANC + ((h_core_head[k] + 1) % CI_CORE_ANC)) : (h_core_head[k] + 1);
        }
        h_anc_count[k] = std::min(h_core_head[k], CI_CORE_ANC) + h_res_count[k];

        size_t off = ((size_t)k * CI_MAX_ANC + slot) * CI_D;
        std::memcpy(&h_anc_x[off], x, CI_D * sizeof(float));
        CI_CUDA_CHECK(cudaMemcpy(dev.anc_x + off, x, CI_D * sizeof(float), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.anc_y + off, y, CI_D * sizeof(float), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.anc_occ + (size_t)k * CI_MAX_ANC + slot, &obs_count, sizeof(uint64_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.anc_count + k, &h_anc_count[k], sizeof(int32_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.core_head + k, &h_core_head[k], sizeof(int32_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.res_head + k, &h_res_head[k], sizeof(int32_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.res_count + k, &h_res_count[k], sizeof(int32_t), cudaMemcpyHostToDevice));

        if (belief_resolved_now) {
            int32_t one = 1, zero = 0;
            CI_CUDA_CHECK(cudaMemcpy(dev.last_resolved_u + k * CI_D, resolved_dir, CI_D * sizeof(float), cudaMemcpyHostToDevice));
            CI_CUDA_CHECK(cudaMemcpy(dev.just_resolved + k, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
            CI_CUDA_CHECK(cudaMemcpy(dev.last_depth + k, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        enqueue_dirty_chart(k);
        return k;
    }

    // Execute ONE endogenous GPU round (processes dev.q_next -> dev.q_curr, zero host dispatch!).
    // Returns number of charts processed (0 means true earned quiet — 0 Hz!).
    int step_endogenous(std::vector<CIEvent>* out_events = nullptr) {
        // Sync global obs count (cov_global is computed GPU-natively as pooled within-chart covariance!)
        CI_CUDA_CHECK(cudaMemcpy(dev.obs_global, &h_obs_global, sizeof(int64_t), cudaMemcpyHostToDevice));

        int32_t n_next = 0;
        CI_CUDA_CHECK(cudaMemcpy(&n_next, dev.q_next_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (n_next <= 0) return 0;
        if (n_next > CI_Q_CAP) n_next = CI_Q_CAP;

        // Swap q_next -> q_curr, reset q_next_n and q_in_next
        CI_CUDA_CHECK(cudaMemcpy(dev.q_curr, dev.q_next, n_next * sizeof(int32_t), cudaMemcpyDeviceToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.q_curr_n, &n_next, sizeof(int32_t), cudaMemcpyHostToDevice));
        int32_t zero = 0;
        CI_CUDA_CHECK(cudaMemcpy(dev.q_next_n, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemset(dev.q_in_next, 0, cfg.K * sizeof(int32_t)));
        CI_CUDA_CHECK(cudaMemcpy(dev.n_events, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_ci_endo_round(dev, cfg, obs_count, n_next);
        CI_CUDA_CHECK(cudaDeviceSynchronize());
        endo_rounds++;

        // Refresh compact host mirrors for fast routing/resonance/predict
        sync_host_mirrors();

        if (out_events) {
            int32_t ne = 0;
            CI_CUDA_CHECK(cudaMemcpy(&ne, dev.n_events, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (ne > CI_MAX_EVENTS) ne = CI_MAX_EVENTS;
            out_events->resize(ne);
            if (ne > 0) {
                CI_CUDA_CHECK(cudaMemcpy(out_events->data(), dev.events, ne * sizeof(CIEvent), cudaMemcpyDeviceToHost));
            }
        }
        return n_next;
    }

    // Drain endogenous rounds until earned quiet (bounded by max_rounds)
    int settle_endogenous(int max_rounds = 8, std::vector<CIEvent>* all_events = nullptr) {
        int total_processed = 0;
        for (int r = 0; r < max_rounds; ++r) {
            std::vector<CIEvent> evs;
            int proc = step_endogenous(all_events ? &evs : nullptr);
            if (all_events && !evs.empty())
                all_events->insert(all_events->end(), evs.begin(), evs.end());
            if (proc == 0) break;
            total_processed += proc;
        }
        return total_processed;
    }

    void sync_host_mirrors() {
        const int K = cfg.K;
        CI_CUDA_CHECK(cudaMemcpy(h_is_structured.data(), dev.is_structured, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_mu_x.data(), dev.mu_x, (size_t)K * CI_D * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_mu_y.data(), dev.mu_y, (size_t)K * CI_D * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_alpha.data(), dev.alpha, (size_t)K * CI_MAX_ANC * CI_D * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_res_vec.data(), dev.res_vec, (size_t)K * CI_D * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_tension.data(), dev.tension, K * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_null_ratio.data(), dev.null_ratio, K * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_loo_r2.data(), dev.loo_r2, K * sizeof(float), cudaMemcpyDeviceToHost));
        // Commit coherent grounded-fit anchor basis snapshot right after GPU fit (P0-2 fix!)
        h_fit_anc_x = h_anc_x;
        h_fit_anc_count = h_anc_count;
        CI_CUDA_CHECK(cudaMemcpy(h_hyp_status.data(), dev.hyp_status, (size_t)K * CI_MAX_IMAG * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_hyp_origin.data(), dev.hyp_origin, (size_t)K * CI_MAX_IMAG * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_hyp_ev_cnt.data(), dev.hyp_ev_cnt, (size_t)K * CI_MAX_IMAG * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_hyp_log_ev.data(), dev.hyp_log_ev, (size_t)K * CI_MAX_IMAG * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_hyp_u_dir.data(), dev.hyp_u_dir, (size_t)K * CI_MAX_IMAG * CI_D * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_hyp_delta_s.data(), dev.hyp_delta_s, (size_t)K * CI_MAX_IMAG * CI_D * sizeof(float), cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(h_promoted_slot.data(), dev.promoted_slot, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }

    struct Stats {
        uint64_t imag_opened = 0, superposed = 0, confirmed = 0, refuted = 0;
        uint64_t revoked = 0, satiated = 0, reverse_renewals = 0, commutators = 0;
        uint64_t resonance_captures = 0;
        int32_t active_charts = 0, structured_charts = 0, tense_charts = 0;
        float mean_tension = 0.0f;
    };

    Stats get_stats() const {
        Stats s;
        CI_CUDA_CHECK(cudaMemcpy(&s.imag_opened, dev.stat_imag_opened, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.superposed, dev.stat_superposed, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.confirmed, dev.stat_confirmed, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.refuted, dev.stat_refuted, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.revoked, dev.stat_revoked, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.satiated, dev.stat_satiated, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.reverse_renewals, dev.stat_reverse_renewals, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.commutators, dev.stat_commutators, 8, cudaMemcpyDeviceToHost));
        s.resonance_captures = stat_resonance_captures;
        s.active_charts = h_n_active;
        float ts = 0.0f;
        for (int ai = 0; ai < h_n_active; ++ai) {
            int k = h_active_ids[ai];
            if (h_is_structured[k]) s.structured_charts++;
            if (h_tension[k] > 0.05f) { s.tense_charts++; ts += h_tension[k]; }
        }
        s.mean_tension = (s.tense_charts > 0) ? (ts / s.tense_charts) : 0.0f;
        return s;
    }

    CISnapshot export_snapshot() const {
        CISnapshot s;
        const int K = cfg.K;
        s.cfg = cfg;
        s.obs_count = obs_count;
        s.endo_rounds = endo_rounds;
        s.phys_time_s = phys_time_s;
        s.n_active = h_n_active;
        s.obs_global = h_obs_global;
        s.h_fast = h_fast; s.h_mid = h_mid; s.h_slow = h_slow;

        auto d2h = [](auto& vec, const auto* dptr, size_t n) {
            vec.resize(n);
            CI_CUDA_CHECK(cudaMemcpy(vec.data(), dptr, n * sizeof(vec[0]), cudaMemcpyDeviceToHost));
        };
        d2h(s.active_ids, dev.active_ids, K);
        d2h(s.is_active, dev.is_active, K);
        d2h(s.anc_count, dev.anc_count, K);
        d2h(s.core_head, dev.core_head, K);
        d2h(s.res_head, dev.res_head, K);
        d2h(s.res_count, dev.res_count, K);
        d2h(s.dirty, dev.dirty, K);
        d2h(s.last_depth, dev.last_depth, K);
        d2h(s.depth_next, dev.depth_next, K);
        d2h(s.is_structured, dev.is_structured, K);
        d2h(s.promoted_slot, dev.promoted_slot, K);
        d2h(s.just_resolved, dev.just_resolved, K);

        d2h(s.anc_x, dev.anc_x, (size_t)K * CI_MAX_ANC * CI_D);
        d2h(s.anc_y, dev.anc_y, (size_t)K * CI_MAX_ANC * CI_D);
        d2h(s.anc_occ, dev.anc_occ, (size_t)K * CI_MAX_ANC);
        s.fit_anc_x = h_fit_anc_x;
        s.fit_anc_count = h_fit_anc_count;

        d2h(s.mu_x, dev.mu_x, (size_t)K * CI_D);
        d2h(s.mu_y, dev.mu_y, (size_t)K * CI_D);
        d2h(s.alpha, dev.alpha, (size_t)K * CI_MAX_ANC * CI_D);
        d2h(s.cov_local, dev.cov_local, (size_t)K * CI_D * CI_D);
        d2h(s.loo_r2, dev.loo_r2, K);
        d2h(s.train_mse, dev.train_mse, K);

        d2h(s.cov_global, dev.cov_global, (size_t)CI_D * CI_D);
        s.mu_global = h_mu_global;

        d2h(s.u_null, dev.u_null, (size_t)K * CI_D);
        d2h(s.null_ratio, dev.null_ratio, K);
        d2h(s.res_vec, dev.res_vec, (size_t)K * CI_D);
        d2h(s.tension, dev.tension, K);
        d2h(s.last_resolved_u, dev.last_resolved_u, (size_t)K * CI_D);

        d2h(s.hyp_status, dev.hyp_status, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_origin, dev.hyp_origin, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_src_a, dev.hyp_src_a, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_src_b, dev.hyp_src_b, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_ev_cnt, dev.hyp_ev_cnt, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_energy, dev.hyp_energy, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_log_ev, dev.hyp_log_ev, (size_t)K * CI_MAX_IMAG);
        d2h(s.hyp_u_dir, dev.hyp_u_dir, (size_t)K * CI_MAX_IMAG * CI_D);
        d2h(s.hyp_delta_s, dev.hyp_delta_s, (size_t)K * CI_MAX_IMAG * CI_D);

        d2h(s.q_next, dev.q_next, CI_Q_CAP);
        CI_CUDA_CHECK(cudaMemcpy(&s.q_next_n, dev.q_next_n, sizeof(int32_t), cudaMemcpyDeviceToHost));

        CI_CUDA_CHECK(cudaMemcpy(&s.stat_imag_opened, dev.stat_imag_opened, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_superposed, dev.stat_superposed, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_confirmed, dev.stat_confirmed, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_refuted, dev.stat_refuted, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_revoked, dev.stat_revoked, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_satiated, dev.stat_satiated, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_reverse_renewals, dev.stat_reverse_renewals, 8, cudaMemcpyDeviceToHost));
        CI_CUDA_CHECK(cudaMemcpy(&s.stat_commutators, dev.stat_commutators, 8, cudaMemcpyDeviceToHost));
        s.stat_resonance_captures = stat_resonance_captures;
        return s;
    }

    void import_snapshot(const CISnapshot& s) {
        std::string err;
        if (!validate_snapshot(s, &err)) throw std::runtime_error("Invalid CH03 snapshot: " + err);
        cfg = s.cfg;
        allocate();
        obs_count = s.obs_count;
        endo_rounds = s.endo_rounds;
        phys_time_s = s.phys_time_s;
        h_n_active = s.n_active;
        h_obs_global = s.obs_global;
        h_fast = s.h_fast; h_mid = s.h_mid; h_slow = s.h_slow;
        h_cov_global = s.cov_global; h_mu_global = s.mu_global;
        h_active_ids = s.active_ids; h_is_active = s.is_active;
        h_anc_count = s.anc_count; h_core_head = s.core_head;
        h_res_head = s.res_head; h_res_count = s.res_count;
        h_anc_x = s.anc_x;
        h_fit_anc_x = s.fit_anc_x;
        h_fit_anc_count = s.fit_anc_count;
        stat_resonance_captures = s.stat_resonance_captures;

        auto h2d = [](auto* dptr, const auto& vec) {
            CI_CUDA_CHECK(cudaMemcpy(dptr, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        };
        h2d(dev.active_ids, s.active_ids);
        CI_CUDA_CHECK(cudaMemcpy(dev.n_active, &s.n_active, 4, cudaMemcpyHostToDevice));
        h2d(dev.is_active, s.is_active);
        h2d(dev.anc_count, s.anc_count);
        h2d(dev.core_head, s.core_head);
        h2d(dev.res_head, s.res_head);
        h2d(dev.res_count, s.res_count);
        h2d(dev.dirty, s.dirty);
        h2d(dev.last_depth, s.last_depth);
        h2d(dev.depth_next, s.depth_next);
        h2d(dev.is_structured, s.is_structured);
        h2d(dev.promoted_slot, s.promoted_slot);
        h2d(dev.just_resolved, s.just_resolved);
        h2d(dev.anc_x, s.anc_x); h2d(dev.anc_y, s.anc_y); h2d(dev.anc_occ, s.anc_occ);
        h2d(dev.mu_x, s.mu_x); h2d(dev.mu_y, s.mu_y); h2d(dev.alpha, s.alpha);
        h2d(dev.cov_local, s.cov_local); h2d(dev.loo_r2, s.loo_r2); h2d(dev.train_mse, s.train_mse);
        h2d(dev.cov_global, s.cov_global); h2d(dev.mu_global, s.mu_global);
        CI_CUDA_CHECK(cudaMemcpy(dev.obs_global, &s.obs_global, 8, cudaMemcpyHostToDevice));
        h2d(dev.u_null, s.u_null); h2d(dev.null_ratio, s.null_ratio);
        h2d(dev.res_vec, s.res_vec); h2d(dev.tension, s.tension);
        h2d(dev.last_resolved_u, s.last_resolved_u);
        h2d(dev.hyp_status, s.hyp_status); h2d(dev.hyp_origin, s.hyp_origin);
        h2d(dev.hyp_src_a, s.hyp_src_a); h2d(dev.hyp_src_b, s.hyp_src_b);
        h2d(dev.hyp_ev_cnt, s.hyp_ev_cnt); h2d(dev.hyp_energy, s.hyp_energy);
        h2d(dev.hyp_log_ev, s.hyp_log_ev); h2d(dev.hyp_u_dir, s.hyp_u_dir);
        h2d(dev.hyp_delta_s, s.hyp_delta_s);

        h2d(dev.q_next, s.q_next);
        CI_CUDA_CHECK(cudaMemcpy(dev.q_next_n, &s.q_next_n, 4, cudaMemcpyHostToDevice));
        // Rebuild q_in_next deterministically
        std::vector<int32_t> qin(cfg.K, 0);
        for (int i = 0; i < s.q_next_n; ++i) qin[s.q_next[i]] = 1;
        h2d(dev.q_in_next, qin);

        CI_CUDA_CHECK(cudaMemcpy(dev.stat_imag_opened, &s.stat_imag_opened, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_superposed, &s.stat_superposed, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_confirmed, &s.stat_confirmed, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_refuted, &s.stat_refuted, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_revoked, &s.stat_revoked, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_satiated, &s.stat_satiated, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_reverse_renewals, &s.stat_reverse_renewals, 8, cudaMemcpyHostToDevice));
        CI_CUDA_CHECK(cudaMemcpy(dev.stat_commutators, &s.stat_commutators, 8, cudaMemcpyHostToDevice));

        sync_host_mirrors();
        // Restore exact committed fit basis from snapshot (in case snapshot was taken with dirty un-settled anchors!)
        h_fit_anc_x = s.fit_anc_x;
        h_fit_anc_count = s.fit_anc_count;
    }
};

} // namespace c18
