// Campaign 17 — Continuum-Q (DETF)
// Module 4: 2-Phase Barrier-Separated GPU-Native Endogenous Kernels (<270 lines).
// Runs directly on VRAM-resident state (zero per-round full H2D/D2H transfers!):
//   Phase 1 (k_cq_propose):
//     1. Adaptive Linear vs Hybrid-RBF Dual Woodbury fit + exact Dual LOO R^2
//     2. Cross-Domain Rashomon Invasion (peer operators fitting own anchors within tolerance
//        while disagreeing on experientially reachable peer states — works at ZERO error!)
//     3. Internal Retrospective Bridge Check (refutes seductive analogies in silence via neighbors!)
//     4. Debiased-OMP residual-modulo-G exception detection (preserving C16 ossification immunity)
//   Phase 2 (k_cq_commit):
//     Barrier-separated GPU commit of Rashomon rivals, retrospective refutations, and reopening enqueues.

#include "cq_types.hpp"
#include "cq_math.cuh"
#include <cuda_runtime.h>

namespace cq {

// Gauge-invariant (parallel-transported) evaluation of peer chart j's dual fiber on chart k's local anchors!
__device__ __noinline__ float eval_peer_on_chart(const CQDeviceState& st, int peer, int k,
                                                 float rbf_beta, float rbf_sigma) {
    int nk = st.anc_count[k];
    int np = st.anc_count[peer];
    if (nk <= 0 || np < 10) return 1e9f;
    float tot = 0.0f;
    float pred[D], x_tr[D];
    const float* px = &st.anc_x[peer * N_ANC * D];
    const float* pa = &st.alpha[peer * N_ANC * D];
    const float* pc = &st.center[peer * D];
    const float* pb = &st.b_mean[peer * D];
    uint8_t pm = st.kmode[peer];

    const float* kx = &st.anc_x[k * N_ANC * D];
    const float* ky = &st.anc_y[k * N_ANC * D];
    const float* kc = &st.center[k * D];
    const float* kb = &st.b_mean[k * D];
    for (int i = 0; i < nk; ++i) {
        // Transport local displacement (x_i - c_k) into peer p's tangent space (c_p + (x_i - c_k))
        for (int d = 0; d < D; ++d) x_tr[d] = pc[d] + (kx[i * D + d] - kc[d]);
        predict_dual_fiber(px, pa, np, pc, pb, pm, rbf_beta, rbf_sigma, x_tr, pred);
        for (int d = 0; d < D; ++d) {
            float df = (pred[d] - pb[d]) - (ky[i * D + d] - kb[d]);
            tot += df * df;
        }
    }
    return tot / (float)(nk * D);
}

// Kernel 1 (Barrier-separated local fit): Fits each queued chart's Dual Woodbury fiber
// & Adaptive Linear/Hybrid-RBF kernel. ZERO cross-chart reads/writes -> 100% race-free!
__global__ void k_cq_fit_local(CQDeviceState st, CQConfig cfg) {
    int qidx = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *st.q_curr_len;
    if (qidx >= qlen) return;
    int k = st.q_curr[qidx];
    if (k < 0 || k >= st.K) return;

    ProposeStage& sg = st.stage[k];
    sg.has_rashomon = 0;
    sg.rashomon_peer = -1;
    sg.rashomon_fit = 1e9f;
    sg.rashomon_dis = 0.0f;
    sg.rashomon_dvoi = 0.0f;
    sg.retro_refuted_slot = -1;
    sg.retro_bridge_chart = -1;
    sg.has_exc = 0;
    sg.exc_var = 0.0f;
    sg.exc_sbi = 0.0f;
    sg.loo_r2_lin = 0.0f;
    sg.loo_r2_rbf = 0.0f;
    sg.best_kmode = KERN_LINEAR;
    sg.committed_rival_slot = -1;
    sg.committed_retro_peer = -1;

    if (st.role[k] != CHART_EMPIRICAL) return;
    int n = st.anc_count[k];
    if (n < 12) return;

    const float* kx = &st.anc_x[k * N_ANC * D];
    const float* ky = &st.anc_y[k * N_ANC * D];
    const float* kc = &st.center[k * D];
    const float* kb = &st.b_mean[k * D];

    float tr_lin = 0.0f, r2_lin = 0.0f;
    fit_dual_woodbury(kx, ky, n, kc, kb, KERN_LINEAR, cfg.ridge_lambda, 0.0f, cfg.rbf_sigma,
                      &st.Kinv[k * N_ANC * N_ANC], &st.alpha[k * N_ANC * D], tr_lin, r2_lin);
    sg.loo_r2_lin = r2_lin;
    sg.best_kmode = KERN_LINEAR;
    float active_tr = tr_lin;
    float active_r2 = r2_lin;

    if (r2_lin < 0.85f && cfg.rbf_beta > 0.0f) {
        float tr_rbf = 0.0f, r2_rbf = 0.0f;
        fit_dual_woodbury(kx, ky, n, kc, kb, KERN_HYBRID_RBF, cfg.ridge_lambda, cfg.rbf_beta, cfg.rbf_sigma,
                          &st.Kinv[k * N_ANC * N_ANC], &st.alpha[k * N_ANC * D], tr_rbf, r2_rbf);
        sg.loo_r2_rbf = r2_rbf;
        if (r2_rbf > r2_lin + 0.06f) {
            sg.best_kmode = KERN_HYBRID_RBF;
            active_tr = tr_rbf;
            active_r2 = r2_rbf;
        } else {
            fit_dual_woodbury(kx, ky, n, kc, kb, KERN_LINEAR, cfg.ridge_lambda, 0.0f, cfg.rbf_sigma,
                              &st.Kinv[k * N_ANC * N_ANC], &st.alpha[k * N_ANC * D], tr_lin, r2_lin);
        }
    }
    st.kmode[k] = sg.best_kmode;
    st.train_mse[k] = active_tr;
    st.loo_r2[k] = active_r2;
}

// Kernel 2 (Pure cross-chart read): All local fits are now visible & immutable in VRAM!
__global__ void k_cq_propose(CQDeviceState st, CQConfig cfg, int use_compact_index) {
    int qidx = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *st.q_curr_len;
    if (qidx >= qlen) return;
    int k = st.q_curr[qidx];
    if (k < 0 || k >= st.K || st.role[k] != CHART_EMPIRICAL) return;
    int n = st.anc_count[k];
    if (n < 12) return;

    ProposeStage& sg = st.stage[k];
    const float* kx = &st.anc_x[k * N_ANC * D];
    const float* ky = &st.anc_y[k * N_ANC * D];
    const float* kc = &st.center[k * D];
    const float* kb = &st.b_mean[k * D];
    float active_tr = st.train_mse[k];
    float active_r2 = st.loo_r2[k];

    // Gate out irreducible isotropic noise (NoisyTV: LOO R^2 <= 0.12 -> earned quiet!)
    if (active_r2 < cfg.loo_r2_struct_min) return;

    // 2. Internal Retrospective Bridge Check on existing open Rashomon rivals (ZERO external query!)
    //    A contextual neighbor bridge br refutes rival p iff br is structured & p fails br's OWN fit!
    int n_nbr = st.nbr_cnt[k];
    for (int r = 0; r < MAX_RIVALS; ++r) {
        RashomonRival& rv = st.rivals[k * MAX_RIVALS + r];
        if (!rv.active || rv.resolved) continue;
        int p = rv.peer_chart;
        if (p < 0 || p >= st.K || st.role[p] != CHART_EMPIRICAL) continue;
        for (int ni = 0; ni < n_nbr; ++ni) {
            int br = st.nbr_ids[k * MAX_NBR + ni];
            if (br == k || br == p || st.anc_count[br] < 12) continue;
            if (vdist2(kc, &st.center[br * D]) > 36.0f) continue; // Must be contextually local bridge!
            if (st.loo_r2[br] < cfg.loo_r2_struct_min) continue;
            float e_riv = eval_peer_on_chart(st, p, br, cfg.rbf_beta, cfg.rbf_sigma);
            if (e_riv > st.train_mse[br] + 0.12f) {
                sg.retro_refuted_slot = r;
                sg.retro_bridge_chart = br;
                break;
            }
        }
        if (sg.retro_refuted_slot >= 0) break;
    }

    // 3. Cross-Domain Rashomon Invasion (works even when active_tr ~= 0.000!)
    //    Scan bounded candidate peers (strided sample of active charts + neighbors -> O(1) per chart)
    int best_peer = -1;
    float best_dvoi = 0.0f;
    float best_fit = 1e9f, best_dis = 0.0f;
    float best_q[D];
    for (int d = 0; d < D; ++d) best_q[d] = 0.0f;

    int n_act = *st.num_active;
    if (n_act > st.K) n_act = st.K;
    int n_scan = use_compact_index ? n_act : st.K;
    int stride = (n_scan > 64) ? (n_scan / 64) : 1;
    for (int step = 0; step < 64 && step < n_scan; ++step) {
        int p = use_compact_index ? st.active_ids[(k + step * stride) % n_act]
                                  : ((k + 1 + step * stride) % st.K);
        if (p == k || st.role[p] != CHART_EMPIRICAL || st.anc_count[p] < 12) continue;
        if (st.loo_r2[p] < cfg.loo_r2_struct_min) continue;
        // Skip if already in rivals
        bool dup = false;
        for (int r = 0; r < MAX_RIVALS; ++r)
            if (st.rivals[k * MAX_RIVALS + r].peer_chart == p &&
                (st.rivals[k * MAX_RIVALS + r].active || st.rivals[k * MAX_RIVALS + r].resolved))
                dup = true;
        if (dup) continue;

        // Criterion 1: Fit-Equivalence on k's immutable raw anchors!
        float fit_p = eval_peer_on_chart(st, p, k, cfg.rbf_beta, cfg.rbf_sigma);
        if (fit_p > active_tr + cfg.rashomon_fit_tol) continue;

        // Criterion 2: Internal Retrospective Survival against k's own contextual neighbor bridges
        bool retro_dead = false;
        for (int ni = 0; ni < n_nbr && ni < 6; ++ni) {
            int br = st.nbr_ids[k * MAX_NBR + ni];
            if (br == k || br == p || st.anc_count[br] < 12) continue;
            if (vdist2(kc, &st.center[br * D]) > 36.0f) continue;
            if (st.loo_r2[br] < cfg.loo_r2_struct_min) continue;
            float e_riv = eval_peer_on_chart(st, p, br, cfg.rbf_beta, cfg.rbf_sigma);
            if (e_riv > st.train_mse[br] + 0.12f) { retro_dead = true; break; }
        }
        if (retro_dead) continue;

        // Criterion 3: Experientially-Reachable Counterfactual Disagreement (transport peer p's real anchors into k!)
        float max_dis = 0.0f;
        int best_ai = -1;
        int np = st.anc_count[p];
        int step_a = (np > 12) ? (np / 12) : 1;
        const float* pc = &st.center[p * D];
        const float* pb = &st.b_mean[p * D];
        for (int ai = 0; ai < np; ai += step_a) {
            const float* qp = &st.anc_x[p * N_ANC * D + ai * D];
            // Parallel-transport peer anchor displacement (qp - pc) into k's locale: qk = kc + (qp - pc)
            float qk[D];
            for (int d = 0; d < D; ++d) qk[d] = kc[d] + (qp[d] - pc[d]);
            float pv = dual_post_var(kx, &st.Kinv[k * N_ANC * N_ANC], n, kc, sg.best_kmode,
                                     cfg.ridge_lambda, cfg.rbf_beta, cfg.rbf_sigma, qk);
            if (pv < 0.2f) continue;
            float yk[D], yp[D];
            predict_dual_fiber(kx, &st.alpha[k * N_ANC * D], n, kc, kb, sg.best_kmode,
                               cfg.rbf_beta, cfg.rbf_sigma, qk, yk);
            predict_dual_fiber(&st.anc_x[p * N_ANC * D], &st.alpha[p * N_ANC * D], np,
                               pc, pb, st.kmode[p], cfg.rbf_beta, cfg.rbf_sigma, qp, yp);
            float d2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                float df = (yk[d] - kb[d]) - (yp[d] - pb[d]);
                d2 += df * df;
            }
            d2 /= (float)D;
            if (d2 > max_dis) { max_dis = d2; best_ai = ai; }
        }
        if (max_dis > cfg.rashomon_disagree_min && best_ai >= 0) {
            float rel = (st.transfer_conf[p] + 1.0f) / (st.transfer_conf[p] + st.transfer_ref[p] + 2.0f);
            float dvoi = max_dis * rel;
            if (dvoi > best_dvoi) {
                best_dvoi = dvoi;
                best_peer = p;
                best_fit = fit_p;
                best_dis = max_dis;
                const float* qp = &st.anc_x[p * N_ANC * D + best_ai * D];
                for (int d = 0; d < D; ++d) best_q[d] = kc[d] + (qp[d] - pc[d]);
            }
        }
    }
    if (best_peer >= 0) {
        sg.has_rashomon = 1;
        sg.rashomon_peer = best_peer;
        sg.rashomon_fit = best_fit;
        sg.rashomon_dis = best_dis;
        sg.rashomon_dvoi = best_dvoi;
        for (int d = 0; d < D; ++d) sg.rashomon_q[d] = best_q[d];
    }

    // 4. Residual-modulo-G Debiased-OMP (when prediction DOES fail: buried exceptions)
    if (active_tr > 0.03f) {
        float R[N_ANC * D];
        float pred[D];
        for (int i = 0; i < n; ++i) {
            predict_dual_fiber(kx, &st.alpha[k * N_ANC * D], n, kc, kb, sg.best_kmode,
                               cfg.rbf_beta, cfg.rbf_sigma, &kx[i * D], pred);
            for (int d = 0; d < D; ++d) R[i * D + d] = ky[i * D + d] - pred[d];
        }
        float pc[D], sbi = 0.0f;
        int ng = *st.num_gens;
        float vfrac = debiased_omp_residual_pc(R, n, st.gens, ng, pc, sbi);
        if (vfrac > cfg.buried_var_thresh && sbi > 0.48f) {
            sg.has_exc = 1;
            sg.exc_var = vfrac;
            sg.exc_sbi = sbi;
            for (int d = 0; d < D; ++d) sg.exc_axis[d] = pc[d];
        }
    }
}

// Phase 2: Barrier-separated GPU commit directly in VRAM!
__global__ void k_cq_commit(CQDeviceState st) {
    int qidx = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *st.q_curr_len;
    if (qidx >= qlen) return;
    int k = st.q_curr[qidx];
    if (k < 0 || k >= st.K || st.role[k] != CHART_EMPIRICAL) return;

    ProposeStage& sg = st.stage[k];
    sg.committed_rival_slot = -1;
    sg.committed_retro_peer = -1;

    // Commit internal retrospective refutation (zero external query!)
    if (sg.retro_refuted_slot >= 0 && sg.retro_refuted_slot < MAX_RIVALS) {
        RashomonRival& rv = st.rivals[k * MAX_RIVALS + sg.retro_refuted_slot];
        if (rv.active && !rv.resolved) {
            int ref_peer = rv.peer_chart;
            rv.active = 0;
            rv.resolved = 1;
            sg.committed_retro_peer = ref_peer; // Commit receipt for host inquiry retirement!
            if (ref_peer >= 0 && ref_peer < st.K) {
                atomicAdd(&st.transfer_ref[ref_peer], 1.0f);
            }
            atomicAdd(&st.dev_counters[1], 1);
        }
    }

    // Commit newly discovered Rashomon rival
    if (sg.has_rashomon && sg.rashomon_peer >= 0) {
        int slot = -1;
        for (int r = 0; r < MAX_RIVALS; ++r) {
            if (!st.rivals[k * MAX_RIVALS + r].active && !st.rivals[k * MAX_RIVALS + r].resolved) {
                slot = r;
                break;
            }
        }
        if (slot >= 0) {
            RashomonRival& rv = st.rivals[k * MAX_RIVALS + slot];
            rv.peer_chart = sg.rashomon_peer;
            rv.active = 1;
            rv.resolved = 0;
            rv.fit_mse = sg.rashomon_fit;
            rv.cf_disagree = sg.rashomon_dis;
            rv.dvoi_score = sg.rashomon_dvoi;
            for (int d = 0; d < D; ++d) rv.cf_query[d] = sg.rashomon_q[d];
            sg.committed_rival_slot = slot; // Commit receipt for host inquiry publication!
            atomicAdd(&st.dev_counters[0], 1);
        }
    }

    if (sg.has_exc) {
        atomicAdd(&st.dev_counters[2], 1);
    }
}

void launch_cq_endo_step(const CQDeviceState& st, const CQConfig& cfg, int max_threads, cudaStream_t stream,
                         int use_compact_index) {
    int blocks = (max_threads + 63) / 64;
    if (blocks < 1) blocks = 1;
    k_cq_fit_local<<<blocks, 64, 0, stream>>>(st, cfg);
    k_cq_propose<<<blocks, 64, 0, stream>>>(st, cfg, use_compact_index);
    k_cq_commit<<<blocks, 64, 0, stream>>>(st);
}

} // namespace cq
