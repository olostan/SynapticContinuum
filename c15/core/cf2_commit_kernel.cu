// Campaign 15 — Continuum-F^2 Phase-2 Commit, Init, Passive Physical Time, and Inquiry Response Kernel
// Strict barrier-separated publication of Phase-1 proposals, causal sibling wakeup on ROLE_COMP_OP
// publication (self-renewing silence opportunity!), passive physical-time refractory decay,
// and persistent InquiryRequest lifecycle transitions.

#include "cf2_math.cuh"
#include "cf2_types.hpp"
#include <cuda_runtime.h>

namespace cf2 {

__device__ inline void enqueue_next_p2(DeviceFieldSoA& f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_next_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_next_len, 1);
        if (pos < f.K) f.q_next[pos] = idx;
    }
}

__global__ void k_init_field(DeviceFieldSoA f, uint32_t seed) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < f.K) {
        f.parent_trunk[k] = 0;
        f.s[k] = 0.0f;
        for (int i = 0; i < D * R; ++i) {
            f.L[(size_t)k * D * R + i] = 0.0f;
            f.R_mat[(size_t)k * D * R + i] = 0.0f;
        }
        for (int i = 0; i < D; ++i) {
            f.b[(size_t)k * D + i] = 0.0f;
            f.center[(size_t)k * D + i] = 0.0f;
            f.h[(size_t)k * D + i] = 0.0f;
            f.omega_dir[(size_t)k * D + i] = 0.0f;
            f.gate_w[(size_t)k * D + i] = 0.0f;
            f.b_next[(size_t)k * D + i] = 0.0f;
            f.stg_inq_dir[(size_t)k * D + i] = 0.0f;
        }
        f.r2_ema[k] = 0.15f;
        f.twin_idx[k] = -1;
        f.twin_next[k] = -1;
        f.role[k] = ROLE_FREE;
        f.grounded[k] = 0;
        f.comp_mode[k] = COMP_NONE;
        f.comp_a[k] = -1;
        f.comp_b[k] = -1;
        f.comp_depth[k] = 0;
        f.explained_by[k] = -1;
        f.explained_by_next[k] = -1;
        f.comp_gain[k] = 0.0f;
        f.eval_tests[k] = 0;
        f.eval_tests_next[k] = 0;
        f.anc_count[k] = 0;
        f.kappa[k] = 0.0f;
        f.rho[k] = 0.0f;
        f.doubt[k] = 0.0f;
        f.doubt_next[k] = 0.0f;
        f.trace_err[k] = 0.0f;
        f.refractory[k] = 0.0f;
        f.ep_class[k] = EP_UNKNOWN;
        f.ep_class_next[k] = EP_UNKNOWN;
        f.ep_spatial_r2[k] = 0.0f;
        f.ep_s_bimodal[k] = 0.0f;
        f.ep_temp_r2[k] = 0.0f;
        f.src_claim_id[k] = -1;
        f.src_claim_sign[k] = 0.0f;
        f.dirty[k] = DIRTY_NONE;
        f.spawn_claimed[k] = 0;
        f.spawn_kind[k] = SPAWN_NONE;
        f.stg_inq_valid[k] = 0;
        f.in_curr_q[k] = 0;
        f.in_next_q[k] = 0;
        f.d_rng[k] = seed ^ (uint32_t)(k * 2654435761u + 17u);
    }
    if (k == 0) {
        *f.num_trunks = 0;
        *f.tr_mismatch_streak = 0;
        for (int p = 0; p < P_MAX; ++p) {
            f.tr_s[p] = 0.5f;
            f.tr_rho[p] = 0.0f;
            f.tr_kappa[p] = 0.0f;
            f.tr_err_ema[p] = 0.25f;
            f.tr_log_post[p] = 0.0f;
            f.tr_member_cnt[p] = 0;
            for (int i = 0; i < D * R; ++i) {
                f.tr_L[(size_t)p * D * R + i] = 0.0f;
                f.tr_R[(size_t)p * D * R + i] = 0.0f;
            }
            for (int i = 0; i < D; ++i) {
                f.tr_center[(size_t)p * D + i] = 0.0f;
                f.tr_b[(size_t)p * D + i] = 0.0f;
            }
        }
        for (int i = 0; i < D; ++i) {
            f.d_h_live[i] = 0.0f;
            f.d_last_z[i] = 0.0f;
        }
        *f.d_has_last_z = 0;
        for (int s = 0; s < MAX_SOURCES; ++s) f.d_source_cred[s] = 0.65f;
        for (int r = 0; r < MAX_INQ; ++r) {
            f.d_inq[r].req_id = 0;
            f.d_inq[r].chart_id = -1;
            f.d_inq[r].twin_id = -1;
            f.d_inq[r].origin = INQ_NONE;
            f.d_inq[r].status = REQ_EMPTY;
            f.d_inq[r].urgency = 0.0f;
            f.d_inq[r].doubt = 0.0f;
            f.d_inq[r].created_ms = 0.0;
            f.d_inq[r].last_asked_ms = 0.0;
            f.d_inq[r].source_id = -1;
            f.d_inq[r].resp_val = 0.0f;
        }
        *f.d_next_req_id = 1ULL;
        *f.d_next_occ_id = 1ULL;
        *f.d_phys_ms = 0.0;
    }
}

// Phase-2 Commit Kernel: publishes staged updates & newly spawned ROLE_COMP_OP / ROLE_FIBER_TWIN
// Runs single-threaded over the sparse active list + claimed spawns for deterministic, race-free publication!
__global__ void k_endo_phase2(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // 1. Commit per-chart epistemic/op/inquiry updates and clear in_curr_q
    for (int t = 0; t < active_len; ++t) {
        int k = f.q_curr[t];
        if (k < 0 || k >= f.K) continue;
        f.in_curr_q[k] = 0;
        uint8_t dm = f.dirty[k];
        if (dm == DIRTY_NONE) continue;

        if (dm & DIRTY_EP) {
            f.ep_class[k] = f.ep_class_next[k];
            f.ep_spatial_r2[k] = f.ep_sp_next[k];
            f.ep_s_bimodal[k] = f.ep_bi_next[k];
            f.ep_temp_r2[k] = f.ep_tmp_next[k];
            f.doubt[k] = f.doubt_next[k];
            f.eval_tests[k] = f.eval_tests_next[k];
        }
        if (dm & DIRTY_OP) {
            if (f.explained_by_next[k] >= 0) {
                f.explained_by[k] = f.explained_by_next[k];
                f.explained_by_next[k] = -1;
            }
            if (f.twin_next[k] >= 0) {
                f.twin_idx[k] = f.twin_next[k];
                for (int i = 0; i < D; ++i) f.b[(size_t)k * D + i] = f.b_next[(size_t)k * D + i];
                f.twin_next[k] = -1;
            }
        }
        if ((dm & DIRTY_INQ) && f.stg_inq_valid[k]) {
            // Allocate a persistent InquiryRequest slot (prefer EMPTY, then RESOLVED/REFUTED)
            int slot = -1;
            for (int r = 0; r < MAX_INQ; ++r) {
                if (f.d_inq[r].status == REQ_EMPTY) { slot = r; break; }
            }
            if (slot < 0) {
                for (int r = 0; r < MAX_INQ; ++r) {
                    if (f.d_inq[r].status == REQ_RESOLVED || f.d_inq[r].status == REQ_REFUTED) {
                        slot = r; break;
                    }
                }
            }
            if (slot >= 0) {
                InquiryRequest& rq = f.d_inq[slot];
                rq.req_id = (*f.d_next_req_id)++;
                rq.chart_id = k;
                rq.twin_id = f.twin_idx[k];
                rq.origin = f.stg_inq_origin[k];
                rq.status = REQ_OPEN;
                rq.urgency = f.stg_inq_urg[k];
                rq.doubt = f.doubt[k];
                rq.created_ms = *f.d_phys_ms;
                rq.last_asked_ms = *f.d_phys_ms;
                rq.source_id = -1;
                rq.resp_val = 0.0f;
                for (int i = 0; i < D; ++i) {
                    rq.center[i] = f.center[(size_t)k * D + i];
                    rq.query_dir[i] = f.stg_inq_dir[(size_t)k * D + i];
                }
                (*f.d_inq_emitted)++;
            }
            f.stg_inq_valid[k] = 0;
        }
        f.dirty[k] = DIRTY_NONE;
    }

    // 2. Publish newly claimed spawns (ROLE_COMP_OP and ROLE_FIBER_TWIN)
    for (int slot = 0; slot < f.K; ++slot) {
        if (f.spawn_claimed[slot] == 0) continue;
        uint8_t sk = f.spawn_kind[slot];
        if (sk == SPAWN_COMP_OP) {
            int p = f.spawn_trunk[slot];
            int pk = f.spawn_parent_chart[slot];
            f.role[slot] = ROLE_COMP_OP;
            f.grounded[slot] = 0; // Strictly quarantined endogenous hypothesis until I50 confirmed!
            f.parent_trunk[slot] = p;
            f.comp_mode[slot] = f.spawn_comp_mode[slot];
            f.comp_a[slot] = f.spawn_a[slot];
            f.comp_b[slot] = f.spawn_b[slot];
            f.comp_depth[slot] = f.spawn_depth[slot];
            f.comp_gain[slot] = f.spawn_gain[slot];
            for (int i = 0; i < D; ++i) f.center[(size_t)slot * D + i] = f.center[(size_t)pk * D + i];
            (*f.d_comp_spawns)++;
            if (f.comp_depth[slot] >= 2) (*f.d_comp_stage2_spawns)++;

            // Register newly discovered operator into regional trunk p AND wake unexplained siblings!
            if (p >= 0 && p < P_MAX) {
                int cnt = f.tr_member_cnt[p];
                if (cnt < MAX_REG_MEMBERS) {
                    f.tr_members[p * MAX_REG_MEMBERS + cnt] = slot;
                    f.tr_member_cnt[p] = cnt + 1;
                }
                if (cfg.enable_comp_reuse) {
                    int mcnt = f.tr_member_cnt[p];
                    for (int i = 0; i < mcnt; ++i) {
                        int sib = f.tr_members[p * MAX_REG_MEMBERS + i];
                        if (sib >= 0 && sib < f.K && sib != pk &&
                            f.role[sib] == ROLE_EMPIRICAL && f.anc_count[sib] >= 12) {
                            int ex = f.explained_by[sib];
                            // Wake unexplained siblings OR partially-explained siblings (depth < 2) for Stage-2 refinement!
                            if (ex < 0 || (ex < f.K && f.comp_depth[ex] < 2)) {
                                enqueue_next_p2(f, sib);
                            }
                        }
                    }
                }
            }
        } else if (sk == SPAWN_RETRO_TWIN) {
            int pk = f.spawn_parent_chart[slot];
            f.role[slot] = ROLE_FIBER_TWIN;
            f.grounded[slot] = 0; // Strictly quarantined retrospective hypothesis!
            f.parent_trunk[slot] = f.spawn_trunk[slot];
            f.s[slot] = f.s[pk];
            for (int i = 0; i < D * R; ++i) {
                f.L[(size_t)slot * D * R + i] = f.L[(size_t)pk * D * R + i];
                f.R_mat[(size_t)slot * D * R + i] = f.R_mat[(size_t)pk * D * R + i];
            }
            for (int i = 0; i < D; ++i) {
                f.center[(size_t)slot * D + i] = f.center[(size_t)pk * D + i];
                f.b[(size_t)slot * D + i] = f.b_next[(size_t)slot * D + i];
                f.h[(size_t)slot * D + i] = 0.0f;
            }
            f.r2_ema[slot] = f.r2_ema[pk];
            f.rho[slot] = 0.0f;
            f.kappa[slot] = 0.0f;
            f.doubt[slot] = 0.75f;
            f.twin_idx[slot] = pk;
            (*f.d_retro_spawns)++;
        }
        f.spawn_kind[slot] = SPAWN_NONE;
        f.dirty[slot] = DIRTY_NONE;
        f.spawn_claimed[slot] = 0;
    }
}

// Passive elapsed physical time: lawfully decays refractory & activity-silent trace_err.
// STRICTLY NEVER touches event queues or spawns artificial wakeups!
__global__ void k_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k == 0) {
        *f.d_phys_ms += (double)dt_sec * 1000.0;
    }
    if (k < f.K && f.role[k] != ROLE_FREE) {
        float decay = expf(-dt_sec / fmaxf(1.0f, tau_sec));
        f.refractory[k] *= decay;
        f.trace_err[k] = 0.02f + (f.trace_err[k] - 0.02f) * decay;
    }
}

// Closed-loop response assimilation for a persistent InquiryRequest (matched by req_id!)
__global__ void k_apply_inquiry_response(DeviceFieldSoA f, uint64_t req_id, int resp_type,
                                         float resp_val, int source_id) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int slot = -1;
    for (int r = 0; r < MAX_INQ; ++r) {
        if (f.d_inq[r].req_id == req_id &&
            (f.d_inq[r].status == REQ_OPEN || f.d_inq[r].status == REQ_WAITING)) {
            slot = r;
            break;
        }
    }
    if (slot < 0) return;
    InquiryRequest& rq = f.d_inq[slot];
    int k = rq.chart_id;
    if (k < 0 || k >= f.K) return;

    rq.last_asked_ms = *f.d_phys_ms;
    if (resp_type == RESP_UNAVAILABLE) {
        // Preserve doubt, transition to REQ_WAITING, raise refractory so medium doesn't nag!
        rq.status = REQ_WAITING;
        f.refractory[k] = fminf(0.95f, f.refractory[k] + 0.65f);
        return;
    }

    // Provisional value received from fallible source_id: align geometrically with primary vs twin!
    rq.status = REQ_ANSWERED;
    rq.source_id = source_id;
    rq.resp_val = resp_val;
    float cred = (source_id >= 0 && source_id < MAX_SOURCES) ? f.d_source_cred[source_id] : 0.5f;
    float sgn = (resp_val >= 0.0f) ? +1.0f : -1.0f;
    float polarity = +1.0f;
    int tw = f.twin_idx[k];
    if (tw >= 0 && tw < f.K) {
        float diff_dot = 0.0f;
        for (int i = 0; i < D; ++i) {
            diff_dot += rq.query_dir[i] * (f.b[(size_t)k * D + i] - f.b[(size_t)tw * D + i]);
        }
        polarity = (diff_dot >= 0.0f) ? +1.0f : -1.0f;
    }
    f.src_claim_id[k] = source_id;
    f.src_claim_sign[k] = cred * sgn * polarity; // signed credibility-weighted provisional belief prior!
    for (int i = 0; i < D; ++i) {
        f.gate_w[(size_t)k * D + i] += 0.25f * cred * sgn * polarity * rq.query_dir[i];
    }
    f.doubt[k] = fmaxf(0.10f, f.doubt[k] * (1.0f - 0.50f * cred));
    f.refractory[k] = fminf(0.90f, f.refractory[k] + 0.45f);
}

void launch_init_field(DeviceFieldSoA f, uint32_t seed) {
    int bs = 128;
    int gs = (f.K + bs - 1) / bs;
    k_init_field<<<gs, bs>>>(f, seed);
}

void launch_endo_phase2(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    k_endo_phase2<<<1, 1>>>(f, cfg, active_len);
}

void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int bs = 128;
    int gs = (f.K + bs - 1) / bs;
    k_passive_physical_time<<<gs, bs>>>(f, dt_sec, tau_sec);
}

void launch_apply_inquiry_response(DeviceFieldSoA f, uint64_t req_id, int resp_type,
                                   float resp_val, int source_id) {
    k_apply_inquiry_response<<<1, 1>>>(f, req_id, resp_type, resp_val, source_id);
}

} // namespace cf2
