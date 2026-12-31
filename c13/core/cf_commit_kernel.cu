// Campaign 14 — Continuum-F v3 Initialization, Phase-2 Barrier Commit & Passive Time Kernels
// Strictly executes Phase-2 publication AFTER Phase-1 kernel barrier:
//   - k_init_field: initializes SoA state, sparse topology, stream state & cautious source credibilities
//   - k_commit_active_only: commits dirty existing units (OP, LENS, META, NBR4, NBR9, B, TWIN), preserves DIRTY_SPAWN
//   - k_commit_spawns: publishes newly claimed ROLE_INTERTWINER or retrospective ROLE_FIBER_TWIN (grounded=0!)
//   - k_passive_physical_time: relaxes activity-silent trace_err & inquiry refractory; NEVER touches event queues!

#include "cf_math.cuh"
#include <cuda_runtime.h>

namespace cf {

__global__ void k_init_field(DeviceFieldSoA f, uint32_t seed) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= f.K) return;

    uint32_t rng = seed ^ (uint32_t)(k * 2654435761u + 1013904223u);
    xorshift32(rng);

    f.s[k] = 0.85f;
    f.s_next[k] = 0.85f;
    for (int i = 0; i < D * R; ++i) {
        float lv = (rand_uniform(rng) - 0.5f) * 0.24f;
        float rv = (rand_uniform(rng) - 0.5f) * 0.24f;
        f.L[k * D * R + i] = lv;
        f.R_mat[k * D * R + i] = rv;
        f.L_next[k * D * R + i] = lv;
        f.R_next[k * D * R + i] = rv;
    }
    for (int i = 0; i < D; ++i) {
        f.b[k * D + i] = 0.0f;
        f.b_next[k * D + i] = 0.0f;
        f.center[k * D + i] = 0.0f;
        f.h[k * D + i] = 0.0f;
        f.omega_dir[k * D + i] = 0.0f;
        f.lens_q[k * D + i] = 0.0f;
        f.lens_q_next[k * D + i] = 0.0f;
        f.gate_w[k * D + i] = 0.0f;
    }
    for (int a = 0; a < N_ANC * D; ++a) {
        f.anc_x[k * N_ANC * D + a] = 0.0f;
        f.anc_y[k * N_ANC * D + a] = 0.0f;
    }
    for (int j = 0; j < SIG_DIM; ++j) f.sig[k * SIG_DIM + j] = 0.0f;

    f.lens_w[k] = 0.0f;
    f.lens_w_next[k] = 0.0f;
    f.twin_idx[k] = -1;
    f.twin_next[k] = -1;
    f.anc_count[k] = 0;
    f.kappa[k] = 0.0f;
    f.kappa_next[k] = 0.0f;
    f.rho[k] = 0.0f;
    f.doubt[k] = 0.0f;
    f.doubt_next[k] = 0.0f;
    f.trace_err[k] = 0.0f;
    f.tension[k] = 0.0f;
    f.tension_next[k] = 0.0f;
    f.refractory[k] = 0.0f;
    f.src_claim_id[k] = -1;
    f.src_claim_sign[k] = 0.0f;
    f.role[k] = ROLE_FREE;
    f.grounded[k] = 0;
    f.rel_src[k] = -1;
    f.rel_dst[k] = -1;
    f.nbr4_next[k] = -1;
    f.nbr9_next[k] = -1;
    f.spawn_src[k] = -1;
    f.spawn_dst[k] = -1;
    f.spawn_kind[k] = SPAWN_NONE;
    f.spawn_claimed[k] = 0;
    f.in_curr_q[k] = 0;
    f.in_next_q[k] = 0;
    f.dirty[k] = DIRTY_NONE;

    int K = f.K;
    f.nbrs[k * DEG + 0] = (k + 1) % K;
    f.nbrs[k * DEG + 1] = (k + K - 1) % K;
    f.nbrs[k * DEG + 2] = (k + 2) % K;
    f.nbrs[k * DEG + 3] = (k + K - 2) % K;
    for (int j = 4; j < DEG; ++j) {
        f.nbrs[k * DEG + j] = (int)(xorshift32(rng) % (uint32_t)K);
    }
    f.d_rng[k] = rng;

    if (k == 0) {
        for (int i = 0; i < D; ++i) {
            f.d_h_live[i] = 0.0f;
            f.d_last_z[i] = 0.0f;
        }
        *f.d_has_last_z = 0;
        for (int s = 0; s < MAX_SOURCES; ++s) f.d_source_cred[s] = 0.65f;
    }
}

__global__ void k_commit_active_only(DeviceFieldSoA f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_curr_len;
    if (tid >= qlen) return;
    int k = f.q_curr[tid];
    if (k < 0 || k >= f.K) return;

    f.in_curr_q[k] = 0;
    // Preserve DIRTY_SPAWN on ROLE_FREE slots for k_commit_spawns!
    if (f.role[k] == ROLE_FREE) return;
    uint8_t dm = f.dirty[k] & (uint8_t)(~DIRTY_SPAWN);
    if (dm == DIRTY_NONE) return;

    if (dm & DIRTY_OP) {
        f.s[k] = f.s_next[k];
        for (int i = 0; i < D * R; ++i) {
            f.L[k * D * R + i] = f.L_next[k * D * R + i];
            f.R_mat[k * D * R + i] = f.R_next[k * D * R + i];
        }
    }
    if (dm & DIRTY_B) {
        for (int i = 0; i < D; ++i) f.b[k * D + i] = f.b_next[k * D + i];
    }
    if (dm & DIRTY_LENS) {
        for (int i = 0; i < D; ++i) f.lens_q[k * D + i] = f.lens_q_next[k * D + i];
        f.lens_w[k] = f.lens_w_next[k];
    }
    if (dm & DIRTY_META) {
        f.kappa[k] = f.kappa_next[k];
        f.doubt[k] = f.doubt_next[k];
        f.tension[k] = f.tension_next[k];
    }
    if (dm & DIRTY_NBR4) f.nbrs[k * DEG + 4] = f.nbr4_next[k];
    if (dm & DIRTY_NBR9) f.nbrs[k * DEG + 9] = f.nbr9_next[k];
    if (dm & DIRTY_TWIN) {
        int tw = f.twin_next[k];
        f.twin_idx[k] = tw;
        f.nbrs[k * DEG + 8] = tw;
    }
    f.dirty[k] &= DIRTY_SPAWN;
}

__global__ void k_commit_spawns(DeviceFieldSoA f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_next_len;
    if (tid >= qlen) return;
    int nb = f.q_next[tid];
    if (nb < 0 || nb >= f.K) return;

    if (f.dirty[nb] & DIRTY_SPAWN) {
        uint8_t kind = f.spawn_kind[nb];
        int src = f.spawn_src[nb];
        int dst = f.spawn_dst[nb];
        if (kind == SPAWN_BRIDGE) {
            f.role[nb] = ROLE_INTERTWINER;
            f.grounded[nb] = 0; // STRICT EPISTEMIC HYGIENE: never grounded in silence!
            f.rel_src[nb] = src;
            f.rel_dst[nb] = dst;
            f.twin_idx[nb] = -1;
            f.kappa[nb] = f.kappa_next[nb];
            f.rho[nb] = 0.0f;
            f.doubt[nb] = f.doubt_next[nb];
            f.tension[nb] = f.tension_next[nb];
            f.s[nb] = f.s_next[nb];
            for (int i = 0; i < D * R; ++i) {
                f.L[nb * D * R + i] = f.L_next[nb * D * R + i];
                f.R_mat[nb * D * R + i] = f.R_next[nb * D * R + i];
            }
            f.nbrs[nb * DEG + 0] = src;
            f.nbrs[nb * DEG + 1] = dst;
        } else if (kind == SPAWN_RETRO_HYP && src >= 0 && src < f.K) {
            f.role[nb] = ROLE_FIBER_TWIN;
            f.grounded[nb] = 0; // STRICT EPISTEMIC HYGIENE: synthesized in silence until observed!
            f.rel_src[nb] = -1;
            f.rel_dst[nb] = -1;
            f.twin_idx[nb] = src;
            f.kappa[nb] = f.kappa_next[nb];
            f.rho[nb] = 0.0f;
            f.doubt[nb] = f.doubt_next[nb];
            f.tension[nb] = 0.0f;
            f.refractory[nb] = 0.0f;
            f.src_claim_id[nb] = -1;
            f.src_claim_sign[nb] = 0.0f;
            f.anc_count[nb] = 0;
            f.s[nb] = f.s_next[nb];
            for (int i = 0; i < D * R; ++i) {
                f.L[nb * D * R + i] = f.L_next[nb * D * R + i];
                f.R_mat[nb * D * R + i] = f.R_next[nb * D * R + i];
            }
            for (int i = 0; i < D; ++i) {
                f.center[nb * D + i] = f.center[src * D + i];
                f.h[nb * D + i] = f.h[src * D + i];
                f.b[nb * D + i] = f.b_next[nb * D + i];
                f.omega_dir[nb * D + i] = f.lens_q_next[nb * D + i];
                f.lens_q[nb * D + i] = f.lens_q_next[nb * D + i];
                f.gate_w[nb * D + i] = 0.0f;
            }
            f.lens_w[nb] = f.lens_w_next[nb];
            f.nbrs[nb * DEG + 8] = src;
        }
        f.spawn_kind[nb] = SPAWN_NONE;
        f.dirty[nb] = DIRTY_NONE;
        f.spawn_claimed[nb] = 0;
    }
}

// Passive physical-time awareness (<= 1 Hz): relaxes activity-silent trace_err & inquiry refractory.
// STRICT INVARIANT: NEVER modifies event queues or triggers cognitive work!
__global__ void k_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= f.K || f.role[k] == ROLE_FREE) return;
    float decay = expf(-dt_sec / fmaxf(1.0f, tau_sec));
    f.trace_err[k] *= decay;
    f.refractory[k] *= expf(-dt_sec / fmaxf(10.0f, tau_sec * 2.0f));
}

void launch_init_field(DeviceFieldSoA f, uint32_t seed) {
    int blk = 128;
    int grd = (f.K + blk - 1) / blk;
    k_init_field<<<grd, blk>>>(f, seed);
}

void launch_endo_phase2(DeviceFieldSoA f, int active_len, int next_len) {
    int blk = 64;
    if (active_len > 0) {
        int grd = (active_len + blk - 1) / blk;
        k_commit_active_only<<<grd, blk>>>(f);
    }
    if (next_len > 0) {
        int grd2 = (next_len + blk - 1) / blk;
        k_commit_spawns<<<grd2, blk>>>(f);
    }
}

void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int blk = 128;
    int grd = (f.K + blk - 1) / blk;
    k_passive_physical_time<<<grd, blk>>>(f, dt_sec, tau_sec);
}

} // namespace cf
