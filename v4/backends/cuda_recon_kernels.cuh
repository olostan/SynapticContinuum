#pragma once
// SynapticContinuum V4 — Campaign 07 ("The Reflective Continuum", I56)
// Warp-Uniform, L2-Resident Batched GPU Reconsideration Kernel (sm_86 & sm_120 portable).
//
// Exact shared mathematical contract with CPU reconsider_one_interest():
//   - Confidence-gated W_fwd * h_m and W_rev * e_ci projections (prevents pareidolia on weak noise!)
//   - Zero serial thread-0 inner dot loops: threads 0..63 compute GEMVs in parallel + warp reductions
//   - Supports optional persisting L2 access policy window (cudaStreamSetAttribute) when supported
//   - Strictly read-only on W_fwd, W_rev, and clue observations (non-circularity invariant!)

#include "../common/v4_recon_device.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace v4 {
namespace recon_cuda {

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_64(float v, float smem_w[2]) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (threadIdx.x < 64u) {
        v = warp_sum(v);
        if (lane == 0u) smem_w[warp] = v;
    }
    __syncthreads();
    float res = smem_w[0] + smem_w[1];
    __syncthreads();
    return res;
}

// One block of 64 threads (2 warps) handles ONE interest in bank[bank_idx].
// Perfect 1-thread-per-dimension mapping for D = 64!
__global__ void recon_sweep_batch_kernel(const DeviceReconBank* __restrict__ banks,
                                         const uint32_t* __restrict__ bank_indices,
                                         const uint32_t* __restrict__ interest_indices,
                                         uint32_t total_items,
                                         ReconConfig cfg,
                                         DeviceReconResult* __restrict__ outs) {
    const uint32_t idx = blockIdx.x;
    if (idx >= total_items) return;
    const uint32_t tid = threadIdx.x; // 0..63

    const uint32_t bi = bank_indices[idx];
    const uint32_t ii = interest_indices[idx];
    const DeviceReconBank& bank = banks[bi];
    const InterestRecord& ir = bank.interests[ii];

    __shared__ float s_red[2];
    __shared__ float s_pred_h[kReconMaxHyps][kReconDim];
    __shared__ float s_pred_conf[kReconMaxHyps];
    __shared__ float s_retro[kReconDim];
    __shared__ float s_raw[kReconMaxHyps];
    __shared__ float s_contra[kReconMaxHyps];
    __shared__ float s_p_before[kReconMaxHyps];
    __shared__ float s_p_after[kReconMaxHyps];

    const uint8_t nh = ir.n_hyps;
    if (nh == 0u || nh > kReconMaxHyps || ir.state != static_cast<uint8_t>(InterestState::AWAKE)) {
        if (tid == 0u) {
            outs[idx].interest_id = ir.interest_id;
            outs[idx].new_state = ir.state;
            outs[idx].updated = 0u;
        }
        return;
    }

    if (tid == 0u) {
        for (uint8_t m = 0; m < nh; ++m) {
            s_p_before[m] = ir.hyps[m].p;
            s_raw[m] = 0.0f;
            s_contra[m] = 0.0f;
        }
    }
    __syncthreads();

    // 1. Parallel confidence-gated W_fwd * h_m (threads 0..63 = 1 row per thread!)
    const float* row_fwd = bank.W_fwd + tid * kReconDim;
    for (uint8_t m = 0; m < nh; ++m) {
        float acc = 0.0f;
        const float* hk = ir.hyps[m].key;
        #pragma unroll 4
        for (uint32_t c = 0; c < kReconDim; ++c) acc += row_fwd[c] * hk[c];
        const float raw_n = sqrtf(fmaxf(0.0f, block_sum_64(acc * acc, s_red)));
        const float inv = (raw_n > 1e-5f) ? (1.0f / raw_n) : 0.0f;
        s_pred_h[m][tid] = acc * inv;
        if (tid == 0u) s_pred_conf[m] = fminf(1.0f, raw_n);
    }
    __syncthreads();

    // 2. Parallel confidence-gated W_rev * e_ci + multi-clue scoring
    uint32_t n_obs = 0u;
    const float* row_rev = bank.W_rev + tid * kReconDim;
    for (uint8_t ci = 0; ci < ir.n_clues && ci < kReconMaxClues; ++ci) {
        const InterestClue& cl = ir.clues[ci];
        if (!cl.is_observed || cl.scope_bucket != ir.scope_bucket) continue;
        n_obs += 1u;

        const float ek = cl.key[tid];
        float racc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0; c < kReconDim; ++c) racc += row_rev[c] * cl.key[c];
        const float r_norm = sqrtf(fmaxf(0.0f, block_sum_64(racc * racc, s_red)));
        const float r_inv = (r_norm > 1e-5f) ? (1.0f / r_norm) : 0.0f;
        const float r_conf = fminf(1.0f, r_norm);
        s_retro[tid] = racc * r_inv;
        __syncthreads();

        for (uint8_t m = 0; m < nh; ++m) {
            const float s_fwd_t = s_pred_h[m][tid] * ek;
            const float s_rev_t = s_retro[tid] * ir.hyps[m].key[tid];
            const float s_sim_t = ir.hyps[m].key[tid] * ek;
            const float s_fwd = s_pred_conf[m] * block_sum_64(s_fwd_t, s_red);
            const float s_rev = r_conf * block_sum_64(s_rev_t, s_red);
            const float s_sim = block_sum_64(s_sim_t, s_red);
            if (tid == 0u) {
                const float contra = (s_fwd < -0.15f ? -s_fwd : 0.0f) + (s_rev < -0.15f ? -s_rev : 0.0f);
                s_raw[m] += cl.weight * (cfg.lambda_fwd * s_fwd + cfg.lambda_rev * s_rev + cfg.lambda_sim * s_sim);
                s_contra[m] += cl.weight * contra;
            }
        }
        __syncthreads();
    }

    // 3. Softmax posterior update + entropy + clean closure / disengagement (thread 0)
    if (tid == 0u) {
        if (n_obs > 0u) {
            const float eff_norm = 1.0f / fmaxf(1.0f, static_cast<float>(n_obs) * 0.72f);
            for (uint8_t m = 0; m < nh; ++m) {
                s_raw[m] = s_raw[m] * eff_norm - cfg.lambda_contra * (s_contra[m] * eff_norm);
            }
        }
        const float eff_gamma = (n_obs > 0u) ? cfg.inertia_gamma : 1.0f;
        float max_l = -1e9f;
        float logits[kReconMaxHyps]{};
        for (uint8_t m = 0; m < nh; ++m) {
            logits[m] = eff_gamma * logf(fmaxf(s_p_before[m], 1e-6f)) + cfg.score_beta * s_raw[m];
            if (logits[m] > max_l) max_l = logits[m];
        }
        float esum = 0.0f;
        for (uint8_t m = 0; m < nh; ++m) {
            s_p_after[m] = expf(logits[m] - max_l);
            esum += s_p_after[m];
        }
        const float inv_e = 1.0f / fmaxf(esum, 1e-8f);
        float h_bef = 0.0f, h_aft = 0.0f;
        int8_t sb = 0, sa = 0;
        float pb_max = -1.0f, pa_max = -1.0f;
        for (uint8_t m = 0; m < nh; ++m) {
            s_p_after[m] *= inv_e;
            if (s_p_before[m] > 1e-7f) h_bef -= s_p_before[m] * logf(s_p_before[m]);
            if (s_p_after[m]  > 1e-7f) h_aft -= s_p_after[m]  * logf(s_p_after[m]);
            if (s_p_before[m] > pb_max) { pb_max = s_p_before[m]; sb = static_cast<int8_t>(m); }
            if (s_p_after[m]  > pa_max) { pa_max = s_p_after[m];  sa = static_cast<int8_t>(m); }
        }

        DeviceReconResult& out = outs[idx];
        out.interest_id = ir.interest_id;
        for (uint8_t m = 0; m < nh; ++m) {
            out.p_before[m] = s_p_before[m];
            out.p_after[m]  = s_p_after[m];
            out.scores[m]   = s_raw[m];
            out.contra[m]   = s_contra[m];
        }
        out.entropy_before = h_bef;
        out.entropy_after  = h_aft;
        out.delta_h        = h_bef - h_aft;
        out.stance_before  = sb;
        out.stance_after   = sa;
        out.flipped        = (sa != sb) ? 1u : 0u;
        out.updated        = 1u;
        out.new_state      = ir.state;

        const float init_dh = ir.entropy_init - h_aft;
        if (n_obs >= 1u && pa_max >= cfg.close_prob && init_dh >= cfg.close_dh) {
            out.new_state = static_cast<uint8_t>(InterestState::SETTLED);
        } else if (fabsf(out.delta_h) < cfg.lp_eps && (ir.stall_sweeps + 1u) >= cfg.max_stall_sweeps) {
            out.new_state = static_cast<uint8_t>(InterestState::DISENGAGED);
        }
    }
}

// Helper: pin DeviceReconBank array in L2 cache (if hardware supports persisting L2)
inline bool configure_persisting_l2_window(cudaStream_t stream,
                                           void* d_banks,
                                           size_t bank_bytes,
                                           int device_id) {
    int max_persist = 0, max_win = 0;
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, device_id);
    cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, device_id);
    if (max_persist <= 0 || max_win <= 0) return false;

    const size_t pin_bytes = (bank_bytes < static_cast<size_t>(max_persist))
                                 ? bank_bytes
                                 : static_cast<size_t>(max_persist);
    const size_t win_bytes = (bank_bytes < static_cast<size_t>(max_win))
                                 ? bank_bytes
                                 : static_cast<size_t>(max_win);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = d_banks;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess;
}

}  // namespace recon_cuda
}  // namespace v4
