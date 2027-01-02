// Campaign 18 — Continuum-I GPU Endogenous Imagination & Self-Renewal Kernels
// Three clean, race-free stages:
//   Stage 1 (k_ci_fit_grounded): Fits grounded Dual Ridge + local covariance C_k + LOO R^2.
//   Stage 2 (k_ci_imagine_and_interact): Coordinate-free local-vs-global nullspace lifting,
//           speculative shadow construction (including imagination<->imagination superpositions),
//           disagreement tension tensor -> attentional resonance vector, and earned quiet.
//   Stage 3 (k_ci_commit_and_renew): Energy decay (never provenance decay!), satiation check,
//           and GPU-native reverse-dependency self-renewal (Q1 -> Q2 inside VRAM, zero host dispatch!).

#include "ci_math.cuh"
#include <cuda_runtime.h>

namespace c18 {

// Stage 1: Fit grounded Dual Ridge + local covariance + conditional LOO R^2
__global__ void k_ci_fit_grounded(CIDeviceState st, CIConfig cfg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_q = *st.q_curr_n;
    if (idx >= n_q) return;
    int k = st.q_curr[idx];
    if (k < 0 || k >= st.K || !st.is_active[k]) return;
    if (!st.dirty[k]) return;

    int n = st.anc_count[k];
    if (n < 4) {
        st.is_structured[k] = 0;
        st.loo_r2[k] = -1.0f;
        st.dirty[k] = 0;
        return;
    }
    if (n > CI_MAX_ANC) n = CI_MAX_ANC;

    const float* ax = &st.anc_x[(size_t)k * CI_MAX_ANC * CI_D];
    const float* ay = &st.anc_y[(size_t)k * CI_MAX_ANC * CI_D];
    float* mux = &st.mu_x[k * CI_D];
    float* muy = &st.mu_y[k * CI_D];

    // 1. Compute local means
    float inv_n = 1.0f / (float)n;
    for (int d = 0; d < CI_D; ++d) {
        float sx = 0.0f, sy = 0.0f;
        for (int i = 0; i < n; ++i) {
            sx += ax[i * CI_D + d];
            sy += ay[i * CI_D + d];
        }
        mux[d] = sx * inv_n;
        muy[d] = sy * inv_n;
    }

    // 2. Local empirical covariance C_k (D x D)
    float* Ck = &st.cov_local[(size_t)k * CI_D * CI_D];
    for (int a = 0; a < CI_D * CI_D; ++a) Ck[a] = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float* xi = &ax[i * CI_D];
        for (int a = 0; a < CI_D; ++a) {
            float da = xi[a] - mux[a];
            float* row = &Ck[a * CI_D];
            for (int b = 0; b < CI_D; ++b) {
                row[b] += da * (xi[b] - mux[b]);
            }
        }
    }
    for (int a = 0; a < CI_D * CI_D; ++a) Ck[a] *= inv_n;

    // 3. Dual Gram matrix K_ij = (x_i - mu_x).(x_j - mu_x) + lambda I
    float Kmat[CI_MAX_ANC * CI_MAX_ANC];
    float Kinv[CI_MAX_ANC * CI_MAX_ANC];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float s = 0.0f;
            for (int d = 0; d < CI_D; ++d)
                s += (ax[i * CI_D + d] - mux[d]) * (ax[j * CI_D + d] - mux[d]);
            Kmat[i * n + j] = s + (i == j ? cfg.ridge_lambda : 0.0f);
        }
    }

    if (!ci_invert_nxn(Kmat, Kinv, n)) {
        st.is_structured[k] = 0;
        st.loo_r2[k] = -1.0f;
        st.dirty[k] = 0;
        return;
    }

    // 4. Dual weights alpha = Kinv * (Y - mu_y) and Conditional LOO R^2
    float* al = &st.alpha[(size_t)k * CI_MAX_ANC * CI_D];
    float ss_loo = 0.0f, ss_tot = 0.0f, ss_tr = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diag_inv = Kinv[i * n + i];
        float inv_diag = 1.0f / (fabsf(diag_inv) > 1e-8f ? diag_inv : 1e-8f);
        for (int d = 0; d < CI_D; ++d) {
            float a_id = 0.0f;
            for (int j = 0; j < n; ++j)
                a_id += Kinv[i * n + j] * (ay[j * CI_D + d] - muy[d]);
            al[i * CI_D + d] = a_id;
            float loo_err = a_id * inv_diag;
            ss_loo += loo_err * loo_err;
            float yc = ay[i * CI_D + d] - muy[d];
            ss_tot += yc * yc;
            float tr_err = cfg.ridge_lambda * a_id;
            ss_tr += tr_err * tr_err;
        }
    }

    float r2 = (ss_tot > 1e-8f) ? (1.0f - ss_loo / ss_tot) : -1.0f;
    st.loo_r2[k] = r2;
    st.train_mse[k] = ss_tr / (float)(n * CI_D);
    st.is_structured[k] = (n >= 10 && r2 >= cfg.struct_r2_floor) ? 1 : 0;
    st.dirty[k] = 0;
}

// Stage 2: Coordinate-Free Nullspace Lifting, Speculative Shadow Construction,
// Imagination <-> Imagination Superposition & Disagreement Resonance Tensor!
__global__ void k_ci_imagine_and_interact(CIDeviceState st, CIConfig cfg, uint64_t cur_occ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_q = *st.q_curr_n;
    if (idx >= n_q) return;
    int k = st.q_curr[idx];
    if (k < 0 || k >= st.K || !st.is_active[k]) return;

    float* res_k = &st.res_vec[k * CI_D];

    // Earned quiet if unstructured (NoisyTV) or imagination ablated!
    if (!cfg.enable_imagination || !st.is_structured[k] || *st.obs_global < 24) {
        st.tension[k] = 0.0f;
        st.null_ratio[k] = 0.0f;
        for (int d = 0; d < CI_D; ++d) res_k[d] = 0.0f;
        return;
    }

    // 1. Find dominant local-null / global-active direction u_null (coordinate-free!)
    const float* Ck = &st.cov_local[(size_t)k * CI_D * CI_D];
    float u[CI_D];
    float ratio = ci_find_nullspace_rayleigh(Ck, st.cov_global, u, k);
    st.null_ratio[k] = ratio;
    float* uk = &st.u_null[k * CI_D];
    for (int d = 0; d < CI_D; ++d) uk[d] = u[d];

    // Earned quiet if locally identifiable (no significant nullspace gap!)
    if (ratio < cfg.nullspace_ratio_thresh) {
        if (st.tension[k] > 0.05f) {
            // Satiated! Previously had tension, now empirically resolved!
            atomicAdd((unsigned long long*)st.stat_satiated, 1ULL);
            ci_push_event(st, EVT_SATIATED_QUIET, k, -1, -1, -1, st.last_depth[k], ratio, cur_occ);
            // Verified structural resolution along previously unresolved resonance direction:
            // signal reverse-dependency renewal ONCE when transitioning tense -> satiated!
            float rn = ci_norm2(res_k);
            if (rn > 1e-4f) {
                for (int d = 0; d < CI_D; ++d) st.last_resolved_u[k * CI_D + d] = res_k[d] / rn;
                st.just_resolved[k] = 1;
            }
        }
        st.tension[k] = 0.0f;
        for (int d = 0; d < CI_D; ++d) res_k[d] = 0.0f;
        // Decay active shadow energies when satiated (provenance remains untouched!)
        for (int s = 0; s < CI_MAX_IMAG; ++s) {
            int hs = k * CI_MAX_IMAG + s;
            if (st.hyp_status[hs] == HYP_ACTIVE) st.hyp_energy[hs] *= 0.5f;
        }
        return;
    }

    // 2. Scan compact active_ids[0..n_active-1] (ZERO stride blind spot!) to gather
    //    peer sensitivities along u_null: s_p = W_p * u_null
    int na = *st.n_active;
    if (na > st.K) na = st.K;

    float peer_s[4][CI_D];
    int peer_id[4] = {-1, -1, -1, -1};
    int n_peers = 0;

    float own_s[CI_D];
    ci_sensitivity_along(st, k, u, own_s);

    for (int ai = 0; ai < na && n_peers < 4; ++ai) {
        int p = st.active_ids[ai];
        if (p == k || p < 0 || p >= st.K || !st.is_structured[p]) continue;
        // Check if peer p actually has empirical variance along u!
        const float* Cp = &st.cov_local[(size_t)p * CI_D * CI_D];
        float p_var = 0.0f;
        for (int i = 0; i < CI_D; ++i) {
            float row_u = 0.0f;
            for (int j = 0; j < CI_D; ++j) row_u += Cp[i * CI_D + j] * u[j];
            p_var += u[i] * row_u;
        }
        if (p_var < 0.04f) continue;

        float sp[CI_D];
        ci_sensitivity_along(st, p, u, sp);
        float sn = ci_norm2(sp);
        if (sn > 0.12f) {
            for (int d = 0; d < CI_D; ++d) peer_s[n_peers][d] = sp[d];
            peer_id[n_peers] = p;
            n_peers++;
        }
    }

    // Helper to insert a candidate imagination into shadow workspace if not already present
    auto insert_hyp = [&](int32_t origin, int32_t sa, int32_t sb, const float* target_s) {
        float ds[CI_D];
        for (int d = 0; d < CI_D; ++d) ds[d] = target_s[d] - own_s[d];

        // Check if similar active/confirmed/refuted hypothesis already exists in slot
        int free_slot = -1;
        float min_e = 1e9f;
        int evict_slot = -1;
        for (int s = 0; s < CI_MAX_IMAG; ++s) {
            int hs = k * CI_MAX_IMAG + s;
            int stt = st.hyp_status[hs];
            if (stt == HYP_EMPTY) {
                if (free_slot < 0) free_slot = s;
                continue;
            }
            // Check direction & sensitivity similarity
            float du = fabsf(ci_dot(&st.hyp_u_dir[hs * CI_D], u));
            if (du > 0.90f) {
                float diff2 = 0.0f;
                const float* old_ds = &st.hyp_delta_s[hs * CI_D];
                for (int d = 0; d < CI_D; ++d) {
                    float dd = old_ds[d] - ds[d];
                    diff2 += dd * dd;
                }
                if (diff2 < 0.04f) {
                    // Refresh energy if still active (never revive REFUTED!)
                    if (stt == HYP_ACTIVE) st.hyp_energy[hs] = fminf(1.0f, st.hyp_energy[hs] + 0.25f);
                    return;
                }
            }
            if (stt == HYP_REFUTED && st.hyp_energy[hs] < min_e) {
                min_e = st.hyp_energy[hs];
                evict_slot = s;
            }
        }
        int slot = (free_slot >= 0) ? free_slot : evict_slot;
        if (slot < 0) return;

        int hs = k * CI_MAX_IMAG + slot;
        st.hyp_status[hs] = HYP_ACTIVE;
        st.hyp_origin[hs] = origin; // IMMUTABLE provenance tag!
        st.hyp_src_a[hs] = sa;
        st.hyp_src_b[hs] = sb;
        st.hyp_ev_cnt[hs] = 0;
        st.hyp_log_ev[hs] = 0.0f;
        st.hyp_energy[hs] = 1.0f;
        for (int d = 0; d < CI_D; ++d) {
            st.hyp_u_dir[hs * CI_D + d] = u[d];
            st.hyp_delta_s[hs * CI_D + d] = ds[d];
        }
        atomicAdd((unsigned long long*)st.stat_imag_opened, 1ULL);
        if (origin == ORIG_IMAGINED_SUPERPOSED)
            atomicAdd((unsigned long long*)st.stat_superposed, 1ULL);
        ci_push_event(st, EVT_IMAG_OPENED, k, sa, sb, slot, st.last_depth[k], ratio, cur_occ);
    };

    // Construct candidate imaginations along u_null:
    if (n_peers > 0) {
        // 2a. Peer-transported imaginations (may be wrong!)
        int lim = cfg.enable_imag_interaction ? n_peers : 1;
        for (int a = 0; a < lim; ++a) {
            insert_hyp(ORIG_IMAGINED_NULLSPACE_PEER, peer_id[a], -1, peer_s[a]);
        }
        // 2b. Imagination <-> Imagination Superpositions (constructs novel possibilities
        //     that NO single peer contains! Disabled when enable_imag_interaction == 0!)
        if (cfg.enable_imag_interaction) {
            for (int a = 0; a < n_peers; ++a) {
                for (int b = a + 1; b < n_peers; ++b) {
                    float sup_p[CI_D], sup_m[CI_D];
                    for (int d = 0; d < CI_D; ++d) {
                        sup_p[d] = 0.70710678f * (peer_s[a][d] + peer_s[b][d]);
                        sup_m[d] = 0.70710678f * (peer_s[a][d] - peer_s[b][d]);
                    }
                    insert_hyp(ORIG_IMAGINED_SUPERPOSED, peer_id[a], peer_id[b], sup_p);
                    insert_hyp(ORIG_IMAGINED_SUPERPOSED, peer_id[a], peer_id[b], sup_m);
                }
            }
            // 2c. Explicit zero-effect counterfactual ("what if u_null does nothing here?")
            float zero_s[CI_D];
            for (int d = 0; d < CI_D; ++d) zero_s[d] = 0.0f;
            insert_hyp(ORIG_IMAGINED_NULL_CF, k, -1, zero_s);
        }
    }

    // 3. Compute Imagination-Imagination Disagreement Tension -> Attentional Resonance Vector!
    //    If enable_imag_interaction == 0, there is no pairwise disagreement -> tension = 0!
    float max_disagree = 0.0f;
    if (cfg.enable_imag_interaction) {
        for (int a = 0; a < CI_MAX_IMAG; ++a) {
            int ha = k * CI_MAX_IMAG + a;
            if (st.hyp_status[ha] != HYP_ACTIVE && st.hyp_status[ha] != HYP_CONFIRMED) continue;
            for (int b = a + 1; b < CI_MAX_IMAG; ++b) {
                int hb = k * CI_MAX_IMAG + b;
                if (st.hyp_status[hb] != HYP_ACTIVE && st.hyp_status[hb] != HYP_CONFIRMED) continue;
                float d2 = 0.0f;
                for (int d = 0; d < CI_D; ++d) {
                    float dd = st.hyp_delta_s[ha * CI_D + d] - st.hyp_delta_s[hb * CI_D + d];
                    d2 += dd * dd;
                }
                float dn = sqrtf(d2);
                if (dn > max_disagree) max_disagree = dn;
            }
        }
    }

    st.tension[k] = max_disagree;
    float gain = sqrtf(max_disagree > 0.0f ? max_disagree : 0.0f);
    for (int d = 0; d < CI_D; ++d) res_k[d] = gain * u[d];
}

// Stage 3: Energy Decay + GPU-Native Reverse-Dependency Self-Renewal (Q1 -> Q2 inside VRAM!)
__global__ void k_ci_commit_and_renew(CIDeviceState st, CIConfig cfg, uint64_t cur_occ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_q = *st.q_curr_n;
    if (idx >= n_q) return;
    int k = st.q_curr[idx];
    if (k < 0 || k >= st.K || !st.is_active[k]) return;

    // 1. Decay speculative energy (NEVER decays origin!)
    for (int s = 0; s < CI_MAX_IMAG; ++s) {
        int hs = k * CI_MAX_IMAG + s;
        if (st.hyp_status[hs] == HYP_ACTIVE) {
            st.hyp_energy[hs] *= cfg.energy_decay;
        }
    }

    // 2. GPU-Native Reverse-Dependency Self-Renewal:
    //    If chart k JUST resolved/confirmed a new sensitivity along direction last_resolved_u[k],
    //    scan compact active_ids[0..n_active-1] and awaken overlapping unresolved structured charts!
    if (!cfg.enable_reverse_renewal || !st.just_resolved[k]) return;
    st.just_resolved[k] = 0;

    int depth = st.last_depth[k];
    if (depth >= cfg.max_renewal_depth) return;

    const float* u_res = &st.last_resolved_u[k * CI_D];
    float u_norm = ci_norm2(u_res);
    if (u_norm < 0.5f) return;

    int na = *st.n_active;
    if (na > st.K) na = st.K;

    for (int ai = 0; ai < na; ++ai) {
        int peer = st.active_ids[ai];
        if (peer == k || peer < 0 || peer >= st.K || !st.is_structured[peer]) continue;
        // Check if peer has LOW local variance along u_res (i.e. u_res is in peer's nullspace!)
        const float* Cp = &st.cov_local[(size_t)peer * CI_D * CI_D];
        float p_var = 0.0f;
        for (int i = 0; i < CI_D; ++i) {
            float row_u = 0.0f;
            for (int j = 0; j < CI_D; ++j) row_u += Cp[i * CI_D + j] * u_res[j];
            p_var += u_res[i] * row_u;
        }
        if (p_var < 0.08f) {
            // Peer has an unresolved blind spot along the exact direction chart k just learned!
            // Race-free staged depth proposal via atomicMin into depth_next (P0-3 fix):
            // never mutates st.last_depth[peer] while peer may be reading it in the current round!
            atomicMin(&st.depth_next[peer], depth + 1);
            if (ci_enqueue_next(st, peer)) {
                atomicAdd((unsigned long long*)st.stat_reverse_renewals, 1ULL);
                ci_push_event(st, EVT_REVERSE_RENEWAL, peer, k, -1, -1, depth + 1, p_var, cur_occ);
            }
        }
    }
}

// Stage 1b: Compute Pooled Within-Chart Tangent Covariance Sigma_within = mean_{p structured} C_p
// Eliminates between-chart center offsets (ambient position) so nullspace Rayleigh quotient
// finds genuine missing local degrees of freedom invariant to chart locations!
__global__ void k_ci_pool_within_cov(CIDeviceState st) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= CI_D * CI_D) return;
    int na = *st.n_active;
    if (na > st.K) na = st.K;
    float sum = 0.0f;
    int cnt = 0;
    for (int ai = 0; ai < na; ++ai) {
        int p = st.active_ids[ai];
        if (p >= 0 && p < st.K && st.is_structured[p]) {
            sum += st.cov_local[(size_t)p * CI_D * CI_D + idx];
            cnt++;
        }
    }
    st.cov_global[idx] = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
}

// Stage 0: Commit staged depth_next proposals into last_depth before current round reads them
__global__ void k_ci_commit_staged_depths(CIDeviceState st) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= st.K) return;
    int dn = st.depth_next[k];
    if (dn < 0x7fffffff) {
        st.last_depth[k] = dn;
        st.depth_next[k] = 0x7fffffff;
    }
}

// Launch wrappers (C++ linkage)
void launch_ci_endo_round(CIDeviceState st, CIConfig cfg, uint64_t cur_occ, int n_curr) {
    if (n_curr <= 0) return;
    int threads = 64;
    int blocks = (n_curr + threads - 1) / threads;
    k_ci_commit_staged_depths<<<(st.K + 63) / 64, 64>>>(st);
    k_ci_fit_grounded<<<blocks, threads>>>(st, cfg);
    k_ci_pool_within_cov<<<(CI_D * CI_D + 127) / 128, 128>>>(st);
    k_ci_imagine_and_interact<<<blocks, threads>>>(st, cfg, cur_occ);
    k_ci_commit_and_renew<<<blocks, threads>>>(st, cfg, cur_occ);
}

} // namespace c18
