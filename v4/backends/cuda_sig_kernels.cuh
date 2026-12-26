#pragma once
// SynapticContinuum V4 — Warp-Uniform Device-Resident Batched GPU SignificanceField Kernel (sm_86).
// Wave 6:
//   - 100% shared mathematical contract with CPU SignificanceField::build_cond_vec_locked(),
//     route_meta_locked(), and eval_basis_ops_locked()!
//   - Parallel cue scan (128 threads = 1 cue/thread), parallel concern scan, and parallel
//     latent-cause member scan (8 causes x 16 members = 128 threads = 1 member/thread)!
//   - Race-free shared-memory reductions (verified under NVIDIA compute-sanitizer --tool racecheck).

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

// Race-free 128-thread block reduction: final __syncthreads() guarantees all threads have read
// smem_w[0] into registers before any subsequent call can overwrite smem_w[warp]!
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
    const float res = smem_w[0];
    __syncthreads();
    return res;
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
    __shared__ float s_y_fwd[kDevSigCDim];
    __shared__ float s_op1[V4_DIM];
    __shared__ float s_op2[V4_DIM];
    __shared__ float s_op3[V4_DIM];
    __shared__ float s_op4[V4_DIM];
    __shared__ float s_op5[V4_DIM];
    __shared__ float s_red[4];

    // Parallel scan scratchpads (zero serial thread-0 inner dot loops!)
    __shared__ float   s_cue_fam[kDevSigMaxCues];
    __shared__ float   s_cue_min[kDevSigMaxCues];
    __shared__ uint8_t s_cue_use_f[kDevSigMaxCues];
    __shared__ float   s_con_sim[kDevSigMaxConcerns];
    __shared__ float   s_lc_base_sim[kDevSigMaxCauses];
    __shared__ float   s_lc_mem_sim[kDevSigMaxCauses * kDevSigMaxMembers];
    __shared__ float   s_asm_sim[kDevSigMaxAssemblies];
    __shared__ float   s_pred_cue[kDevSigCDim];

    __shared__ float   s_cond[kDevSigMetaCond];
    __shared__ float   s_w[kDevSigMetaOps];
    __shared__ int     s_best_cue;
    __shared__ float   s_fam;
    __shared__ float   s_perr;
    __shared__ float   s_ne;
    __shared__ float   s_best_cw;
    __shared__ int     s_best_ci;
    __shared__ float   s_lc_w1;
    __shared__ float   s_lc_w2;
    __shared__ int     s_lc_i1;
    __shared__ int     s_lc_i2;
    __shared__ uint8_t s_from_inq;

    if (bank->obs_writes < 1ULL) {
        if (tid == 0u) { outs[bi].valid = 0u; outs[bi].from_inquiry = 0u; }
        return;
    }

    // 1. Load z_head[256] & center against bank->mu256 (exact CPU center_256)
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

    // 2. Exact-isometry 4-fold Hadamard projection zc[256] -> xq[64] (exact CPU proj_c)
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

    // 3. Parallel Cue Scan (128 threads = 1 cue/thread!) for exact detect_native_conflict_locked()
    if (tid < bank->n_cues) {
        float sf = 0.0f, st = 0.0f;
        const float* kf = bank->cue_key_from[tid];
        const float* kt = bank->cue_key_to[tid];
        #pragma unroll 4
        for (uint32_t d = 0; d < kDevSigCDim; ++d) {
            const float xv = s_xq[d];
            sf += xv * kf[d];
            st += xv * kt[d];
        }
        s_cue_fam[tid] = fmaxf(sf, st);
        s_cue_min[tid] = fminf(sf, st);
        s_cue_use_f[tid] = (sf >= st) ? 1u : 0u;
    }

    // 4. Parallel Concern & Cause Base Scans (threads 0..11 concerns, 12..19 cause keys)
    if (tid < bank->n_concerns) {
        float sim = 0.0f;
        const float* cd = bank->con_dir[tid];
        #pragma unroll 4
        for (uint32_t d = 0; d < kDevSigCDim; ++d) sim += s_xq[d] * cd[d];
        s_con_sim[tid] = sim;
    }
    if (tid >= 16u && tid < 16u + bank->n_causes) {
        const uint32_t ci = tid - 16u;
        float sim = 0.0f;
        const float* ck = bank->cause_key[ci];
        #pragma unroll 4
        for (uint32_t d = 0; d < kDevSigCDim; ++d) sim += s_xq[d] * ck[d];
        s_lc_base_sim[ci] = sim;
    }
    __syncthreads();

    // 5. Parallel Latent-Cause Member Scan (8 causes x 16 members = 128 threads = 1 member/thread!)
    {
        const uint32_t ci = tid >> 4;   // 0..7
        const uint32_t mj = tid & 15u;  // 0..15
        float msim = -1e9f;
        if (ci < bank->n_causes && mj < bank->cause_member_count[ci]) {
            const float* mk = bank->cause_member_key[ci][mj];
            float acc = 0.0f;
            #pragma unroll 4
            for (uint32_t d = 0; d < kDevSigCDim; ++d) acc += s_xq[d] * mk[d];
            msim = acc;
        }
        s_lc_mem_sim[tid] = msim;
    }
    if (tid < kDevSigMaxAssemblies) {
        float asim = -2.0f;
        if (tid < bank->n_assemblies) {
            const float* ap = bank->asm_proto[tid];
            float acc = 0.0f;
            #pragma unroll 4
            for (uint32_t d = 0; d < kDevSigCDim; ++d) acc += s_xq[d] * ap[d];
            asim = acc;
        }
        s_asm_sim[tid] = asim;
    }

    // 6. Select winning cue (thread 0 scans <=128 floats in shared memory)
    if (tid == 0u) {
        int best_c = -1;
        float best_f = -1.0f;
        for (uint32_t i = 0; i < bank->n_cues; ++i) {
            if (s_cue_fam[i] > best_f) { best_f = s_cue_fam[i]; best_c = static_cast<int>(i); }
        }
        s_best_cue = best_c;
        s_fam = (best_c >= 0) ? fminf(1.0f, fmaxf(0.0f, best_f)) : 0.0f;
    }
    __syncthreads();

    // 7. Parallel W_fwd * winning_cue_key for exact perr (threads 0..63)
    float sq_pc = 0.0f;
    const int bc = s_best_cue;
    if (bc >= 0 && tid < kDevSigCDim) {
        const float* wkey = s_cue_use_f[bc] ? bank->cue_key_from[bc] : bank->cue_key_to[bc];
        const float* row = bank->W_fwd + tid * kDevSigCDim;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0; c < kDevSigCDim; ++c) acc += row[c] * wkey[c];
        s_pred_cue[tid] = acc;
        sq_pc = acc * acc;
    }
    const float pn_cue = sqrtf(block_reduce_sum_128(sq_pc, s_red));
    float dot_pc = 0.0f;
    if (bc >= 0 && pn_cue > 1e-4f && tid < kDevSigCDim) {
        dot_pc = (s_pred_cue[tid] / pn_cue) * s_xq[tid];
    }
    const float pc_cos = block_reduce_sum_128(dot_pc, s_red);

    // 8. Parallel Shared Intermediate GEMV: y_endo[256] = W_endo_256[256x64] * xq[64]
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

    // 9. Parallel GEMV: y_fwd[64] = W_fwd[64x64] * xq[64] (for OP 2 ASSOC)
    float sq_yf = 0.0f;
    if (tid < kDevSigCDim) {
        const float* row = bank->W_fwd + tid * kDevSigCDim;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0; c < kDevSigCDim; ++c) acc += row[c] * s_xq[c];
        s_y_fwd[tid] = acc;
        sq_yf = acc * acc;
    }
    const float nf = sqrtf(block_reduce_sum_128(sq_yf, s_red));

    // 10. Exact CPU build_cond_vec_locked() + route_meta_locked() + concern/cause reduction (thread 0 on tiny shared arrays)
    if (tid == 0u) {
        s_ne = ne;
        float perr = 0.0f;
        if (bc >= 0) {
            perr = (pn_cue > 1e-4f)
                       ? fminf(2.0f, fmaxf(0.0f, 1.0f - pc_cos))
                       : fminf(2.0f, fmaxf(0.0f, 1.0f - s_cue_min[bc]));
        }
        s_perr = perr;
        const float conf = s_fam * perr;

        float con_sig = 0.0f, con_hab = 0.0f;
        float best_cw = 0.0f;
        int best_ci = -1;
        uint8_t finq = 0u;
        for (uint32_t i = 0; i < bank->n_concerns; ++i) {
            const float sim = s_con_sim[i];
            if (sim > 0.30f) {
                con_sig = fmaxf(con_sig, sim * bank->con_sig[i]);
                con_hab = fmaxf(con_hab, sim * bank->con_hab[i]);
            }
            if (bank->con_from_inquiry[i] && bank->con_has_target[i] && sim > 0.35f) finq = 1u;
            if (sim > 0.35f) {
                const float w = (sim - 0.28f) * bank->con_sig[i];
                if (w > best_cw) { best_cw = w; best_ci = static_cast<int>(i); }
            }
        }
        s_best_cw = best_cw;
        s_best_ci = best_ci;
        s_from_inq = finq;

        // Exact cause posterior entropy (using base key, matching CPU build_cond_vec_locked lines 326-342)
        float cause_ent = 0.0f;
        if (bank->n_causes >= 2u) {
            float wsum = 0.0f;
            float cw[kDevSigMaxCauses];
            for (uint32_t m = 0; m < bank->n_causes; ++m) {
                const float s = fmaxf(0.0f, s_lc_base_sim[m]);
                cw[m] = expf(2.0f * s + 0.3f * bank->cause_log_pi[m]);
                wsum += cw[m];
            }
            if (wsum > 1e-6f) {
                float h = 0.0f;
                for (uint32_t m = 0; m < bank->n_causes; ++m) {
                    const float p = cw[m] / wsum;
                    if (p > 1e-5f) h -= p * logf(p);
                }
                cause_ent = fminf(1.0f, fmaxf(0.0f, h / logf(static_cast<float>(bank->n_causes))));
            }
        }

        // Exact OP 4/5 latent-cause matching WITH member keys!
        float w1 = 0.0f, w2 = 0.0f;
        int i1 = -1, i2 = -1;
        for (uint32_t m = 0; m < bank->n_causes; ++m) {
            float sim = s_lc_base_sim[m];
            const uint32_t mc = bank->cause_member_count[m];
            for (uint32_t j = 0; j < mc; ++j) {
                sim = fmaxf(sim, s_lc_mem_sim[m * kDevSigMaxMembers + j]);
            }
            if (sim > 0.32f) {
                const float w = (sim - 0.25f) * (0.30f + bank->cause_sig[m]) * (1.0f + 0.25f * bank->cause_log_pi[m]);
                if (w > w1) { w2 = w1; i2 = i1; w1 = w; i1 = static_cast<int>(m); }
                else if (w > w2) { w2 = w; i2 = static_cast<int>(m); }
            }
        }
        s_lc_w1 = w1; s_lc_i1 = i1;
        s_lc_w2 = w2; s_lc_i2 = i2;

        // Exact zero-centered CPU condition vector [-0.5, +0.5] + bias=0.25!
        s_cond[0] = s_fam - 0.5f;
        s_cond[1] = fminf(1.0f, fmaxf(0.0f, perr * 0.5f)) - 0.5f;
        s_cond[2] = fminf(1.0f, fmaxf(0.0f, conf)) - 0.5f;
        s_cond[3] = fminf(1.0f, fmaxf(0.0f, con_sig)) - 0.5f;
        s_cond[4] = cause_ent - 0.5f;
        s_cond[5] = fminf(1.0f, fmaxf(0.0f, ne)) - 0.5f;
        s_cond[6] = fminf(1.0f, fmaxf(0.0f, con_hab)) - 0.5f;
        s_cond[7] = (bank->scope_bucket == 1u) ? 0.5f : -0.5f;
        s_cond[8] = in_silence ? 0.5f : -0.5f;
        s_cond[9] = 0.25f;

        // C06: Evoked 4D functional disposition cond[10..13] (exact CPU eval_disposition_locked!)
        float m_loc[kDevSigDispDim] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (bank->disp_law == 1u) { // GLOBAL_ONLY
            for (uint32_t d = 0; d < kDevSigDispDim; ++d) m_loc[d] = bank->M_wide[d];
        } else if (bank->disp_law >= 2u && bank->n_assemblies > 0u) {
            float aw[kDevSigMaxAssemblies];
            float wsum = 0.0f;
            float best_s = -1e9f;
            int best_k = -1;
            for (uint32_t k = 0; k < bank->n_assemblies; ++k) {
                aw[k] = 0.0f;
                const float s = s_asm_sim[k];
                if (s > best_s) { best_s = s; best_k = static_cast<int>(k); }
                if (s > 0.25f) { aw[k] = expf(4.0f * (s - 0.25f)); wsum += aw[k]; }
            }
            if (wsum <= 1e-6f && best_k >= 0 && best_s > 0.12f) {
                aw[best_k] = 1.0f; wsum = 1.0f;
            }
            if (wsum > 1e-6f) {
                const float inv_w = 1.0f / wsum;
                for (uint32_t k = 0; k < bank->n_assemblies; ++k) {
                    if (aw[k] <= 0.0f) continue;
                    const float wk = aw[k] * inv_w;
                    for (uint32_t d = 0; d < kDevSigDispDim; ++d) {
                        const float v = (bank->disp_law == 2u)
                                            ? tanhf(bank->asm_rec_r[k][d] * bank->M_wide[d])
                                            : bank->asm_m_eff[k][d];
                        m_loc[d] += wk * v;
                    }
                }
            }
        }
        for (uint32_t d = 0; d < kDevSigDispDim; ++d) {
            s_cond[10u + d] = fminf(0.5f, fmaxf(-0.5f, m_loc[d] * 0.5f));
        }

        // Exact CPU route_meta_locked (with Shine dynamic attractor temperature & eps=0.04f floor!)
        float eff_temp = fmaxf(0.10f, bank->meta_temp);
        if (bank->disp_law != 0u) {
            eff_temp = fminf(1.60f, fmaxf(0.35f, eff_temp * expf(0.45f * m_loc[1] - 0.30f * m_loc[0])));
        }
        const float inv_t = 1.0f / eff_temp;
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
        constexpr float eps = 0.04f;
        const float inv_e = 1.0f / fmaxf(esum, 1e-8f);
        for (uint32_t l = 0; l < kDevSigMetaOps; ++l) {
            s_w[l] = (1.0f - eps) * (s_w[l] * inv_e) + (eps / static_cast<float>(kDevSigMetaOps));
        }
    }
    __syncthreads();

    // 11. Exact CPU eval_basis_ops_locked() across all 128 threads (2 dims/thread, warp-uniform!)
    // OP 1 (ROUTINE): normalize(0.75 * z_head + 0.25 * mu256)
    float sq_op1 = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float v = (s_w[1] >= 0.04f && use_c) ? (0.75f * s_z[r] + 0.25f * bank->mu256[r]) : s_z[r];
        s_op1[r] = v;
        sq_op1 += v * v;
    }
    const float n_op1 = sqrtf(block_reduce_sum_128(sq_op1, s_red));
    const float inv_op1 = (n_op1 > 1e-6f) ? (1.0f / n_op1) : 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) s_op1[r] *= inv_op1;

    // OP 2 (ASSOC): lift_to_256(b, normalize(W_fwd * xq), z_head)
    const float inv_nf = (nf > 0.10f) ? (1.0f / nf) : 0.0f;
    float sq_lr = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        float lr = 0.0f;
        if (nf > 0.10f) {
            const float* lrow = bank->L_up + r * kDevSigCDim;
            #pragma unroll 4
            for (uint32_t c = 0; c < kDevSigCDim; ++c) lr += lrow[c] * (s_y_fwd[c] * inv_nf);
        }
        s_op2[r] = lr;
        sq_lr += lr * lr;
    }
    const float n_lr = sqrtf(block_reduce_sum_128(sq_lr, s_red));
    float sq_op2 = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        float v = s_z[r];
        if (nf > 0.10f) {
            if (n_lr > 0.08f) {
                const float ln = s_op2[r] / n_lr;
                v = use_c ? (bank->mu256[r] + 0.46f * ln) : ln;
            } else {
                v = (r < kDevSigCDim) ? (use_c ? (bank->mu256[r] + 0.46f * (s_y_fwd[r] * inv_nf)) : (s_y_fwd[r] * inv_nf))
                                      : (0.50f * s_z[r]);
            }
        }
        s_op2[r] = v;
        sq_op2 += v * v;
    }
    const float n_op2 = sqrtf(block_reduce_sum_128(sq_op2, s_red));
    const float inv_op2 = (n_op2 > 1e-6f) ? (1.0f / n_op2) : 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) s_op2[r] *= inv_op2;

    // OP 3 (RETRO): normalize(mu + 0.46 * norm(y_endo)), then blend concern target if matched!
    const bool has_retro = (s_ne > 0.12f);
    const float inv_ye = has_retro ? (1.0f / s_ne) : 0.0f;
    float sq_op3a = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float v = has_retro ? (use_c ? (bank->mu256[r] + 0.46f * (s_y_endo[r] * inv_ye)) : (s_y_endo[r] * inv_ye))
                                  : s_op2[r];
        s_op3[r] = v;
        sq_op3a += v * v;
    }
    const float n_op3a = sqrtf(block_reduce_sum_128(sq_op3a, s_red));
    const float inv_op3a = (n_op3a > 1e-6f) ? (1.0f / n_op3a) : 0.0f;
    const int ci = s_best_ci;
    const bool has_ct = (ci >= 0 && bank->con_has_target[ci]);
    const float cg = has_ct ? fminf(0.92f, fmaxf(0.40f, 0.45f + 0.50f * bank->con_sig[ci])) : 0.0f;
    float sq_op3b = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        float v = s_op3[r] * inv_op3a;
        if (has_ct) {
            v = has_retro ? ((1.0f - cg) * v + cg * bank->con_target[ci][r]) : bank->con_target[ci][r];
        }
        s_op3[r] = v;
        sq_op3b += v * v;
    }
    const float n_op3b = sqrtf(block_reduce_sum_128(sq_op3b, s_red));
    const float inv_op3b = (n_op3b > 1e-6f) ? (1.0f / n_op3b) : 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) s_op3[r] *= inv_op3b;

    // OP 4 (LATENT): matched_lc->delta_full else op2
    const int l1 = s_lc_i1;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        s_op4[r] = (l1 >= 0) ? bank->cause_delta_full[l1][r] : s_op2[r];
    }

    // OP 5 (EXPLORE): 2nd competing cause if competitive, else normalize(z_head + 0.5*(op4 - op2)) if ||diff||>0.05 else op3!
    const int l2 = s_lc_i2;
    const bool use_l2 = (bank->enable_tension_dyn && l2 >= 0 && s_lc_w2 >= 0.40f * s_lc_w1);
    float sq_diff = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float d = s_op4[r] - s_op2[r];
        sq_diff += d * d;
    }
    const float n_diff = sqrtf(block_reduce_sum_128(sq_diff, s_red));
    float sq_op5 = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        float v = s_op3[r];
        if (use_l2) v = bank->cause_delta_full[l2][r];
        else if (n_diff > 0.05f) v = s_z[r] + 0.50f * (s_op4[r] - s_op2[r]);
        s_op5[r] = v;
        sq_op5 += v * v;
    }
    const float n_op5 = sqrtf(block_reduce_sum_128(sq_op5, s_red));
    const float inv_op5 = (n_op5 > 1e-6f) ? (1.0f / n_op5) : 0.0f;

    // 12. Blend all 6 ops with exact s_w[0..5] & normalize output!
    float sq_out = 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        const float blend =
            s_w[0] * s_z[r] +
            s_w[1] * s_op1[r] +
            s_w[2] * s_op2[r] +
            s_w[3] * s_op3[r] +
            s_w[4] * s_op4[r] +
            s_w[5] * (s_op5[r] * inv_op5);
        s_op1[r] = blend;
        sq_out += blend * blend;
    }
    const float n_out = sqrtf(block_reduce_sum_128(sq_out, s_red));
    const float inv_out = (n_out > 1e-6f) ? (1.0f / n_out) : 0.0f;
    for (uint32_t r = tid; r < V4_DIM; r += 128u) {
        outs[bi].out_z256[r] = s_op1[r] * inv_out;
    }
    if (tid == 0u) {
        const float active_w = 1.0f - s_w[0];
        const float cbias = fminf(1.0f, fmaxf(0.0f, fmaxf(s_best_cw, s_lc_w1) * 1.5f));
        outs[bi].out_strength = fminf(1.0f, fmaxf(0.10f, active_w));
        outs[bi].out_concern_bias = fminf(1.0f, fmaxf(0.0f, cbias * (s_w[3] + s_w[4] + 0.5f * s_w[2])));
        outs[bi].out_watermark = bank->max_public_rel_seq;
        outs[bi].valid = 1u;
        outs[bi].from_inquiry = s_from_inq;
    }
}

}  // namespace cuda_detail
}  // namespace v4
