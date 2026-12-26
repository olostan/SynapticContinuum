#pragma once
// SynapticContinuum V4 — Warp-Uniform Device-Resident Batched GPU SignificanceField Kernel (sm_86).
// Zero per-batch weight transfers: reads versioned DeviceSigBankSnapshot directly from GPU L2 cache.
// 1 threadblock (128 threads = 4 warps) per frontier item in batch [0..B-1].
// Prefers warp-uniform arithmetic masks & shared intermediates over divergent control flow.

#include "../common/v4_sig_device.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace v4 {
namespace cuda_detail {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_128(float v, float smem_w[4]) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) smem_w[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 4u) ? smem_w[threadIdx.x] : 0.0f;
    if (warp == 0u) out = warp_reduce_sum(out);
    if (threadIdx.x == 0u) smem_w[0] = out;
    __syncthreads();
    return smem_w[0];
}

__global__ void sig_query_batch_kernel(const DeviceSigBankSnapshot* __restrict__ bank,
                                       const float* __restrict__ z_heads,
                                       uint32_t count,
                                       uint8_t in_silence,
                                       DeviceSigQueryResult* __restrict__ outs) {
    const uint32_t bi = blockIdx.x;
    if (bi >= count) return;
    const uint32_t tid = threadIdx.x; // 0..127

    __shared__ float s_z[V4_DIM];
    __shared__ float s_zc[V4_DIM];
    __shared__ float s_xq[kDevSigCDim];
    __shared__ float s_y_endo[V4_DIM];
    __shared__ float s_pfwd[kDevSigCDim];
    __shared__ float s_op_rout[V4_DIM];
    __shared__ float s_op_assoc[V4_DIM];
    __shared__ float s_op_retro[V4_DIM];
    __shared__ float s_op_lat[V4_DIM];
    __shared__ float s_op_exp[V4_DIM];
    __shared__ float s_cond[kDevSigMetaCond];
    __shared__ float s_w[kDevSigMetaOps];
    __shared__ float s_red[4];
    __shared__ float s_con_best_w;
    __shared__ int   s_con_best_i;
    __shared__ uint8_t s_from_inq;
    __shared__ float s_lc_w1, s_lc_w2;
    __shared__ int   s_lc_i1, s_lc_i2;
    __shared__ float s_ne;

    if (bank->obs_writes < 1ULL) {
        if (tid == 0u) { outs[bi].valid = 0u; outs[bi].from_inquiry = 0u; }
        return;
    }

    // 1. Load z_head[256] & center against bank->mu256 (2 elements per thread, coalesced)
    const float* z_in = z_heads + static_cast<size_t>(bi) * V4_DIM;
    const bool use_c = (bank->mu_count >= 2ULL);
    float sq_zc = 0.0f;
    for (uint32_t i = tid; i < V4_DIM; i += 128u) {
        const float zv = z_in[i];
        s_z[i] = zv;
        const float cv = use_c ? (zv - bank->mu256[i]) : zv;
        s_zc[i] = cv;
        sq_zc += cv * cv;
    }
    const float zc_norm = sqrtf(block_reduce_sum_128(sq_zc, s_red));
    const float inv_zc = (zc_norm > 1e-6f) ? (1.0f / zc_norm) : 0.0f;
    for (uint32_t i = tid; i < V4_DIM; i += 128u) s_zc[i] *= inv_zc;
    __syncthreads();

    // 2. Exact-isometry 4-fold Hadamard projection zc[256] -> xq[64] (warp-uniform!)
    float sq_xq = 0.0f;
    if (tid < kDevSigCDim) {
        float x = 0.0f;
        if (bank->use_full256_proj) {
            const float a = s_zc[tid];
            const float b = s_zc[tid + 64u];
            const float c = s_zc[tid + 128u];
            const float d = s_zc[tid + 192u];
            const uint32_t pat = tid & 3u;
            if (pat == 0u)      x = 0.5f * (a + b + c + d);
            else if (pat == 1u) x = 0.5f * (a - b + c - d);
            else if (pat == 2u) x = 0.5f * (a + b - c - d);
            else                x = 0.5f * (a - b - c + d);
        } else {
            x = s_zc[tid];
        }
        s_xq[tid] = x;
        sq_xq = x * x;
    }
    const float xq_norm = sqrtf(block_reduce_sum_128(sq_xq, s_red));
    const float inv_xq = (xq_norm > 1e-6f) ? (1.0f / xq_norm) : 0.0f;
    if (tid < kDevSigCDim) s_xq[tid] *= inv_xq;
    __syncthreads();

    // 3. Shared intermediate GEMV: y_endo[256] = W_endo_256[256x64] * xq[64] (2 rows/thread!)
    float sq_ye = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float* row = bank->W_endo_256 + r * kDevSigCDim;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0; c < kDevSigCDim; ++c) acc += row[c] * s_xq[c];
        s_y_endo[r] = acc;
        sq_ye += acc * acc;
    }
    const float ne = sqrtf(block_reduce_sum_128(sq_ye, s_red));
    if (tid == 0u) s_ne = ne;

    // 4. Shared intermediate GEMV: pfwd[64] = W_fwd[64x64] * xq[64] (threads 0..63)
    float sq_pf = 0.0f;
    if (tid < kDevSigCDim) {
        const float* row = bank->W_fwd + tid * kDevSigCDim;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0; c < kDevSigCDim; ++c) acc += row[c] * s_xq[c];
        s_pfwd[tid] = acc;
        sq_pf = acc * acc;
    }
    const float pf_norm = sqrtf(block_reduce_sum_128(sq_pf, s_red));

    // 5. Concerns & Causes similarity scan (warp-uniform in thread 0 over tiny 12+8 slots)
    if (tid == 0u) {
        float best_cw = 0.0f, max_csim = 0.0f, max_hab = 0.0f, max_ten = 0.0f;
        int best_ci = -1;
        uint8_t finq = 0u;
        for (uint32_t i = 0; i < bank->n_concerns; ++i) {
            float sim = 0.0f;
            for (uint32_t d = 0; d < kDevSigCDim; ++d) sim += s_xq[d] * bank->con_dir[i][d];
            if (sim > max_csim) max_csim = sim;
            if (bank->con_from_inquiry[i] && bank->con_has_target[i] && sim > 0.35f) finq = 1u;
            if (sim > 0.35f) {
                const float w = (sim - 0.28f) * bank->con_sig[i] * (1.0f - 0.50f * bank->con_hab[i]);
                if (w > best_cw) { best_cw = w; best_ci = static_cast<int>(i); }
                if (bank->con_hab[i] > max_hab) max_hab = bank->con_hab[i];
                const float ot = bank->con_tension[i] * (1.0f - bank->con_resolution[i]);
                if (ot > max_ten) max_ten = ot;
            }
        }
        s_con_best_w = best_cw;
        s_con_best_i = best_ci;
        s_from_inq = finq;

        float w1 = 0.0f, w2 = 0.0f, max_lsim = 0.0f;
        int i1 = -1, i2 = -1;
        for (uint32_t i = 0; i < bank->n_causes; ++i) {
            float sim = 0.0f;
            for (uint32_t d = 0; d < kDevSigCDim; ++d) sim += s_xq[d] * bank->cause_key[i][d];
            if (sim > max_lsim) max_lsim = sim;
            if (sim > 0.32f) {
                const float w = (sim - 0.25f) * (0.30f + bank->cause_sig[i]) * (1.0f + 0.25f * bank->cause_log_pi[i]);
                if (w > w1) { w2 = w1; i2 = i1; w1 = w; i1 = static_cast<int>(i); }
                else if (w > w2) { w2 = w; i2 = static_cast<int>(i); }
            }
        }
        s_lc_w1 = w1; s_lc_i1 = i1;
        s_lc_w2 = w2; s_lc_i2 = i2;

        // Build 10D strictly internal condition vector & MetaLawRouter softmax
        s_cond[0] = fminf(1.0f, fmaxf(0.0f, pf_norm));
        s_cond[1] = fminf(1.0f, fmaxf(0.0f, 1.0f - fmaxf(max_csim, max_lsim)));
        s_cond[2] = fminf(1.0f, fmaxf(0.0f, best_cw * 2.0f));
        s_cond[3] = fminf(1.0f, fmaxf(0.0f, w1 * 2.0f));
        s_cond[4] = fminf(1.0f, fmaxf(0.0f, (w1 > 1e-4f) ? (w2 / w1) : 0.0f));
        s_cond[5] = fminf(1.0f, fmaxf(0.0f, ne * 0.5f));
        s_cond[6] = fminf(1.0f, fmaxf(0.0f, max_hab));
        s_cond[7] = in_silence ? 1.0f : 0.0f;
        s_cond[8] = fminf(1.0f, fmaxf(0.0f, max_ten));
        s_cond[9] = 1.0f;

        const float inv_t = 1.0f / fmaxf(0.10f, bank->meta_temp);
        float max_l = -1e9f;
        float logits[kDevSigMetaOps];
        for (uint32_t l = 0; l < kDevSigMetaOps; ++l) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < kDevSigMetaCond; ++c) {
                acc += bank->theta_meta[l * kDevSigMetaCond + c] * s_cond[c];
            }
            logits[l] = acc * inv_t;
            if (logits[l] > max_l) max_l = logits[l];
        }
        float esum = 0.0f;
        for (uint32_t l = 0; l < kDevSigMetaOps; ++l) {
            s_w[l] = expf(logits[l] - max_l);
            esum += s_w[l];
        }
        const float inv_e = (esum > 1e-8f) ? (1.0f / esum) : (1.0f / static_cast<float>(kDevSigMetaOps));
        for (uint32_t l = 0; l < kDevSigMetaOps; ++l) s_w[l] *= inv_e;
    }
    __syncthreads();

    // 6. Warp-uniform basis operator evaluation (all 128 threads across 256D, arithmetic masks!)
    const float inv_pf = (pf_norm > 1e-4f) ? (1.0f / pf_norm) : 0.0f;
    const float inv_ye = (s_ne > 0.12f) ? (1.0f / s_ne) : 0.0f;
    float sq_rout = 0.0f, sq_assoc = 0.0f, sq_retro = 0.0f, sq_lat = 0.0f, sq_exp = 0.0f;

    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float zv = s_z[r];
        const float mv = bank->mu256[r];

        // OP 1 (ROUTINE): L_up * (pfwd / pf_norm)
        float lr = 0.0f;
        if (pf_norm > 1e-4f) {
            const float* lrow = bank->L_up + r * kDevSigCDim;
            #pragma unroll 4
            for (uint32_t c = 0; c < kDevSigCDim; ++c) lr += lrow[c] * (s_pfwd[c] * inv_pf);
        }
        const float v_rout = (pf_norm > 1e-4f) ? (use_c ? (mv + 0.46f * lr) : lr) : zv;
        s_op_rout[r] = v_rout;
        sq_rout += v_rout * v_rout;

        // OP 2 (ASSOC): mu + 0.46 * norm(y_endo)
        const float ye_n = s_y_endo[r] * inv_ye;
        const float v_assoc = (s_ne > 0.12f) ? (use_c ? (mv + 0.46f * ye_n) : ye_n) : zv;
        s_op_assoc[r] = v_assoc;
        sq_assoc += v_assoc * v_assoc;

        // OP 3 (RETRO): concern target blend
        const int ci = s_con_best_i;
        float v_retro = v_assoc;
        if (ci >= 0 && bank->con_has_target[ci]) {
            const float g = fminf(0.90f, fmaxf(0.40f, 0.45f + 0.50f * bank->con_sig[ci]));
            v_retro = (s_ne > 0.12f) ? ((1.0f - g) * v_assoc + g * bank->con_target[ci][r])
                                     : bank->con_target[ci][r];
        }
        s_op_retro[r] = v_retro;
        sq_retro += v_retro * v_retro;

        // OP 4 (LATENT): top latent cause
        const int l1 = s_lc_i1;
        const float v_lat = (l1 >= 0) ? bank->cause_delta_full[l1][r] : v_retro;
        s_op_lat[r] = v_lat;
        sq_lat += v_lat * v_lat;

        // OP 5 (EXPLORE): non-averaging competing 2nd latent cause
        const int l2 = s_lc_i2;
        const float v_exp = (l2 >= 0 && s_lc_w2 >= 0.40f * s_lc_w1)
                                ? bank->cause_delta_full[l2][r] : v_lat;
        s_op_exp[r] = v_exp;
        sq_exp += v_exp * v_exp;
    }

    const float n_rout  = sqrtf(block_reduce_sum_128(sq_rout, s_red));
    const float n_assoc = sqrtf(block_reduce_sum_128(sq_assoc, s_red));
    const float n_retro = sqrtf(block_reduce_sum_128(sq_retro, s_red));
    const float n_lat   = sqrtf(block_reduce_sum_128(sq_lat, s_red));
    const float n_exp   = sqrtf(block_reduce_sum_128(sq_exp, s_red));

    // 7. Blend all 6 ops with learned router weights s_w[0..5] & normalize output!
    float sq_out = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float blend =
            s_w[0] * s_z[r] +
            s_w[1] * (n_rout  > 1e-6f ? s_op_rout[r]  / n_rout  : s_z[r]) +
            s_w[2] * (n_assoc > 1e-6f ? s_op_assoc[r] / n_assoc : s_z[r]) +
            s_w[3] * (n_retro > 1e-6f ? s_op_retro[r] / n_retro : s_z[r]) +
            s_w[4] * (n_lat   > 1e-6f ? s_op_lat[r]   / n_lat   : s_z[r]) +
            s_w[5] * (n_exp   > 1e-6f ? s_op_exp[r]   / n_exp   : s_z[r]);
        s_op_rout[r] = blend;
        sq_out += blend * blend;
    }
    const float n_out = sqrtf(block_reduce_sum_128(sq_out, s_red));
    const float inv_out = (n_out > 1e-6f) ? (1.0f / n_out) : 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        outs[bi].out_z256[r] = s_op_rout[r] * inv_out;
    }
    if (tid == 0u) {
        const float active_w = 1.0f - s_w[0];
        const float cbias = fminf(1.0f, fmaxf(0.0f, fmaxf(s_con_best_w, s_lc_w1) * 1.5f));
        outs[bi].out_strength = fminf(1.0f, fmaxf(0.10f, active_w));
        outs[bi].out_concern_bias = fminf(1.0f, fmaxf(0.0f, cbias * (s_w[3] + s_w[4] + 0.5f * s_w[2])));
        outs[bi].out_watermark = bank->max_public_rel_seq;
        outs[bi].valid = 1u;
        outs[bi].from_inquiry = s_from_inq;
    }
}

}  // namespace cuda_detail
}  // namespace v4
