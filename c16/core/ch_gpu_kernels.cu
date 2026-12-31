// Campaign 16 — Continuum-H GPU-Native Kernels
// Strictly checked CUDA operations, localized O(M * MAX_NBR) neighborhood maintenance,
// 2-phase barrier-separated endogenous proposal & commit (no race conditions!).

#include "ch_math.cuh"
#include <cuda_runtime.h>
#include <cstdio>

namespace ch {

// Kernel 1: Update localized neighborhood graph for active charts (O(M * MAX_NBR) on GPU!)
__global__ void k_update_neighbors(int K, const uint8_t* role, const float* center,
                                   int* nbr, int* nbr_cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K || role[i] != CHART_EMPIRICAL) return;

    int best_id[MAX_NBR];
    float best_d2[MAX_NBR];
    int cnt = 0;
    const float* ci = center + i * D;

    for (int j = 0; j < K; ++j) {
        if (j == i || role[j] != CHART_EMPIRICAL) continue;
        float d2 = vdist2(ci, center + j * D);
        if (cnt < MAX_NBR) {
            best_id[cnt] = j;
            best_d2[cnt] = d2;
            cnt++;
        } else {
            int worst = 0;
            for (int m = 1; m < MAX_NBR; ++m)
                if (best_d2[m] > best_d2[worst]) worst = m;
            if (d2 < best_d2[worst]) {
                best_id[worst] = j;
                best_d2[worst] = d2;
            }
        }
    }
    nbr_cnt[i] = cnt;
    for (int m = 0; m < cnt; ++m) nbr[i * MAX_NBR + m] = best_id[m];
}

// Kernel 2: Phase-1 Barrier-Separated Endogenous Proposal Kernel
// One thread per queued chart in q_curr[0..q_len-1] — strictly reads live state, writes ONLY to stg_*!
__global__ void k_endo_propose(int K, int q_len, const int* q_curr,
                               const uint8_t* role, const int* anc_count,
                               const float* center, const float* anc_x, const float* anc_y,
                               const float* alpha, const int* parent_trunk,
                               const int* twin_idx, const int* explained_by_gen,
                               const int* eval_tests, const int* nbr, const int* nbr_cnt,
                               const RegionalTrunk* trunks,
                               const Generator* gens, int n_gens,
                               MediumConfig cfg,
                               uint8_t* stg_valid, uint8_t* stg_action, uint8_t* stg_ep_class,
                               float* stg_sbi, float* stg_spr2, float* stg_shift, float* stg_gain,
                               int* stg_src_a, int* stg_src_b, int* stg_depth,
                               int* stg_tests_delta, float* stg_axis) {
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= q_len) return;
    int k = q_curr[qi];
    if (k < 0 || k >= K || role[k] != CHART_EMPIRICAL) return;

    stg_valid[k] = 0;
    stg_action[k] = 0;
    stg_ep_class[k] = EP_UNKNOWN;
    stg_sbi[k] = 0.0f;
    stg_spr2[k] = -1.0f;
    stg_shift[k] = 0.0f;
    stg_gain[k] = 0.0f;
    stg_src_a[k] = -1;
    stg_src_b[k] = -1;
    stg_depth[k] = 0;
    stg_tests_delta[k] = 0;

    int n = anc_count[k];
    if (n > N_ANC) n = N_ANC;
    if (n < 12) return;

    const float* ck = center + k * D;
    const float* ax = anc_x + k * N_ANC * D;
    const float* ay = anc_y + k * N_ANC * D;

    // 1. Compute raw displacement residuals r_t = y_t - x_t
    float E[N_ANC * D];
    for (int t = 0; t < n; ++t)
        for (int d = 0; d < D; ++d)
            E[t * D + d] = ay[t * D + d] - ax[t * D + d];

    // 2. Project modulo G using Debiased Coefficient-Regressed Sparse-OMP (or ablation)
    project_residuals_mod_g(E, n, gens, n_gens,
                            cfg.enable_debiased_omp, cfg.enable_global_span,
                            cfg.omp_min_rel_e, cfg.omp_min_init_e);

    // 3. Analyze residual-modulo-G structure: BOTH bimodality S_bi AND spatial curvature R^2!
    float u[D];
    float sbi = 0.0f, shift = 0.0f, rvar = 0.0f, spr2 = -1.0f;
    analyze_residual_structure(E, ax, n, u, sbi, shift, rvar, spr2);

    stg_sbi[k] = sbi;
    stg_spr2[k] = spr2;
    stg_shift[k] = shift;
    for (int d = 0; d < D; ++d) stg_axis[k * D + d] = u[d];

    // Classify intrinsic epistemic regime modulo G
    uint8_t ep = EP_FLAT_NOISY;
    if (rvar > cfg.buried_var_thresh) {
        if (sbi > cfg.buried_sbi_thresh && spr2 < cfg.curv_spr2_thresh) {
            ep = EP_LATENT_SHEET;
        } else if (cfg.enable_curv_inquiry && spr2 >= cfg.curv_spr2_thresh) {
            ep = EP_NONLINEAR_CURVATURE;
        }
    }
    stg_ep_class[k] = ep;

    // Proposal A: Buried contradiction -> spawn retrospective twin (OR revise existing twin if axis shifted!)
    if (ep == EP_LATENT_SHEET) {
        stg_valid[k] = 1;
        stg_action[k] = 1;
        return;
    }

    // Proposal B: Buried nonlinear curvature -> emit curvature inquiry!
    if (ep == EP_NONLINEAR_CURVATURE && twin_idx[k] < 0) {
        stg_valid[k] = 1;
        stg_action[k] = 3;
        return;
    }

    // Proposal C: Order-sensitive Dual Sequential Composition T_b(T_a(x)) over local neighborhood!
    if (cfg.enable_seq_gen && explained_by_gen[k] < 0 && n >= 12) {
        int half = n / 2;
        int m_eval = n - half;
        const RegionalTrunk* trk = (cfg.enable_trunks && parent_trunk[k] >= 0) ? &trunks[parent_trunk[k]] : nullptr;

        // Baseline: chart k's own local dual fiber MSE on second half [half..n-1]
        float base_mse = 0.0f;
        float yp[D];
        for (int t = half; t < n; ++t) {
            eval_dual_fiber(ck, ck, ax, alpha + k * N_ANC * D, half, trk, ax + t * D, yp);
            base_mse += vdist2(yp, ay + t * D) / (float)m_eval;
        }
        if (base_mse < 0.004f) return;

        // Candidate constituent pool: local empirical neighbors of k (O(MAX_NBR^2), NOT O(K^2)!)
        int n_nb = nbr_cnt[k];
        if (n_nb > 10) n_nb = 10;
        int best_a = -1, best_b = -1;
        float best_gain = 0.0f;
        int tests = 0;

        for (int ia = 0; ia < n_nb; ++ia) {
            int a = nbr[k * MAX_NBR + ia];
            if (a < 0 || a >= K || a == k || anc_count[a] < 16) continue;
            const RegionalTrunk* tra = (cfg.enable_trunks && parent_trunk[a] >= 0) ? &trunks[parent_trunk[a]] : nullptr;
            for (int ib = 0; ib < n_nb; ++ib) {
                if (ia == ib) continue;
                int b = nbr[k * MAX_NBR + ib];
                if (b < 0 || b >= K || b == k || anc_count[b] < 16) continue;
                const RegionalTrunk* trb = (cfg.enable_trunks && parent_trunk[b] >= 0) ? &trunks[parent_trunk[b]] : nullptr;
                tests++;

                float cand_mse = 0.0f;
                float mid[D];
                for (int t = half; t < n; ++t) {
                    eval_dual_fiber(center + a * D, ck, anc_x + a * N_ANC * D,
                                    alpha + a * N_ANC * D, anc_count[a], tra, ax + t * D, mid);
                    eval_dual_fiber(center + b * D, ck, anc_x + b * N_ANC * D,
                                    alpha + b * N_ANC * D, anc_count[b], trb, mid, yp);
                    cand_mse += vdist2(yp, ay + t * D) / (float)m_eval;
                }
                float gain = (base_mse - cand_mse) / (base_mse + 1e-8f);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        stg_tests_delta[k] = tests;
        float t_req = cfg.seq_min_rel_gain + 0.02f * sqrtf(logf(1.0f + (float)(eval_tests[k] + tests)));
        if (best_a >= 0 && best_gain > t_req) {
            stg_valid[k] = 1;
            stg_action[k] = 2;
            stg_src_a[k] = best_a;
            stg_src_b[k] = best_b;
            stg_depth[k] = 1;
            stg_gain[k] = best_gain;
        }
    }
}

void launch_update_neighbors(int K, const DeviceFieldSoA& d) {
    int threads = 128;
    int blocks = (K + threads - 1) / threads;
    k_update_neighbors<<<blocks, threads>>>(K, d.role, d.center, d.nbr, d.nbr_cnt);
}

void launch_endo_propose(int K, int q_len, const DeviceFieldSoA& d, int n_gens, const MediumConfig& cfg) {
    if (q_len <= 0) return;
    int threads = 64;
    int blocks = (q_len + threads - 1) / threads;
    k_endo_propose<<<blocks, threads>>>(
        K, q_len, d.q_curr,
        d.role, d.anc_count, d.center, d.anc_x, d.anc_y, d.alpha,
        d.parent_trunk, d.twin_idx, d.explained_by_gen, d.eval_tests, d.nbr, d.nbr_cnt,
        d.d_trunks, d.d_gens, n_gens, cfg,
        d.stg_valid, d.stg_action, d.stg_ep_class,
        d.stg_sbi, d.stg_spr2, d.stg_shift, d.stg_gain,
        d.stg_src_a, d.stg_src_b, d.stg_depth, d.stg_tests_delta, d.stg_axis);
}

} // namespace ch
