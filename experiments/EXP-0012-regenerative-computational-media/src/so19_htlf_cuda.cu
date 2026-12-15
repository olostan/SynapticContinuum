// EXP-0012 SO-19 Goal 5: Hardware-Friendly Tiled Locality & NVIDIA CUDA Scaling
// Exact same mathematical equations & SoA layout as so19_htlf_metal.mm, mapped
// to CUDA warp-per-tile (blockDim.x = 32, __shared__ tile scratchpad, zero global scans).
//
// Compile on x299:
//   nvcc -O3 -std=c++17 --fmad=false -arch=sm_86 so19_htlf_cuda.cu -o so19_htlf_cuda -lpthread

#include <cuda_runtime.h>
#include "so19_htlf_common.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                                 \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                     \
                     __FILE__, __LINE__, cudaGetErrorString(err__));          \
        std::exit(1);                                                         \
    }                                                                         \
} while (0)

namespace {

using namespace so19_htlf;

struct HTLFCudaParams {
    uint32_t B;
    uint32_t NT;
    uint32_t K;
    uint32_t allow_plasticity;

    uint64_t off_u_fast;
    uint64_t off_z_re;
    uint64_t off_z_im;
    uint64_t off_h_pc;
    uint64_t off_h_slow;
    uint64_t off_meta_tag;
    uint64_t off_elig_prev;

    uint64_t off_alt_y;
    uint64_t off_replay_x;
    uint64_t off_replay_c;
    uint64_t off_replay_y;

    uint64_t off_proto_x;
    uint64_t off_proto_c;
    uint64_t off_g_tile;
    uint64_t off_g_logits;
    uint64_t off_hyst_accum;
    uint64_t off_link_w;
    uint64_t off_scalars;

    uint64_t off_pkt_real;
    uint64_t off_pkt_z_re;
    uint64_t off_pkt_z_im;
    uint64_t off_pkt_energy;

    uint64_t off_dirty_pkt_tiles;
    uint64_t off_dirty_pkt_count;
    uint64_t off_lsh_buckets;
    uint64_t off_lsh_counts;
    uint64_t off_active_tiles;
    uint64_t off_cold_cursor;

    uint64_t off_tile_y_preds;
    uint64_t off_tile_y_h2s;
    uint64_t off_tile_pc_mses;
    uint64_t off_tile_r;
    uint64_t off_tile_r_laws;
    uint64_t off_out_y1;
    uint64_t off_out_y2;
    uint64_t off_out_yh2;
    uint64_t off_out_meta;

    uint64_t off_stream_x;
    uint64_t off_stream_c;
    uint64_t off_stream_y;
    uint64_t off_stream_mag;

    uint64_t off_stream_hi;
    uint64_t off_stream_hc;
};

struct HTLFCudaDevicePtrs {
    float* unit_buf = nullptr;
    float* W_x = nullptr;
    float* W_c = nullptr;
    float* W_y = nullptr;
    float* aux_buf = nullptr;
    float* meta_buf = nullptr;
    int32_t* links = nullptr;
    float* pkt_buf = nullptr;
    int32_t* int_state_buf = nullptr;
    float* active_weights = nullptr;
    float* const_f_buf = nullptr;
    float* scratch_buf = nullptr;
    float* stream_f_buf = nullptr;
    int32_t* stream_i_buf = nullptr;
};

__device__ __forceinline__ float d_safe_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return tanhf(x);
}

__device__ __forceinline__ float warp_tree_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ int compute_lsh_bucket_cuda(
    uint32_t table,
    const float* sx,
    const float* sc,
    bool has_c,
    const float* lsh_planes
) {
    int code = 0;
    const uint32_t base = table * LSH_BITS;
    const uint32_t stride = D_OBS + D_CTX;
    for (uint32_t b = 0; b < LSH_BITS; ++b) {
        const float* plane = lsh_planes + (base + b) * stride;
        float acc = 0.0f;
        if (table == 0 && has_c) {
            for (uint32_t d = 0; d < D_CTX; ++d) acc += plane[D_OBS + d] * sc[d];
        } else {
            for (uint32_t d = 0; d < D_OBS; ++d) acc += plane[d] * sx[d];
            if (has_c) {
                for (uint32_t d = 0; d < D_CTX; ++d) acc += 0.35f * plane[D_OBS + d] * sc[d];
            }
        }
        if (acc >= 0.0f) code |= (1 << b);
    }
    return code;
}

__global__ void htlf_route_kernel(HTLFCudaDevicePtrs dev, HTLFCudaParams p, uint32_t tick) {
    const uint32_t b = blockIdx.x;
    const uint32_t u = threadIdx.x;
    if (b >= p.B) return;

    const uint32_t s_idx = (tick + b * 7u) & (STREAM_LEN - 1u);
    const bool has_input = (dev.stream_i_buf[p.off_stream_hi + s_idx] != 0);

    __shared__ float tg_x[D_OBS];
    __shared__ float tg_c[D_CTX];
    __shared__ int32_t tg_cands[32];
    __shared__ float tg_scores[32];
    __shared__ int32_t tg_n_cands;
    __shared__ int32_t tg_prev[K_ACTIVE];
    __shared__ float tg_top_scores[K_ACTIVE];

    if (u < D_OBS) tg_x[u] = dev.stream_f_buf[p.off_stream_x + uint64_t(s_idx) * D_OBS + u];
    if (u < D_CTX) tg_c[u] = dev.stream_f_buf[p.off_stream_c + uint64_t(s_idx) * D_CTX + u];
    if (u < p.K) tg_prev[u] = dev.int_state_buf[p.off_active_tiles + uint64_t(b) * p.K + u];
    __syncwarp();

    float c_norm2 = 0.0f;
    if (has_input) {
        for (uint32_t d = 0; d < D_CTX; ++d) c_norm2 += tg_c[d] * tg_c[d];
    }
    const bool has_c = has_input && (c_norm2 > 1e-4f);
    const uint64_t b_tile_base = uint64_t(b) * uint64_t(p.NT);
    const float* lsh_planes = dev.const_f_buf;

    if (u == 0) {
        int n_cands = 0;
        for (uint32_t k = 0; k < p.K; ++k) {
            int t = tg_prev[k];
            if (t >= 0 && t < int(p.NT) && n_cands < 32) {
                bool dup = false;
                for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == t) { dup = true; break; }
                if (!dup) tg_cands[n_cands++] = t;
            }
            if (t >= 0 && t < int(p.NT)) {
                const uint64_t lbase = (b_tile_base + uint64_t(t)) * MAX_LINKS;
                for (uint32_t l = 0; l < MAX_LINKS; ++l) {
                    int lt = dev.links[lbase + l];
                    if (lt >= 0 && lt < int(p.NT) && n_cands < 32) {
                        bool dup = false;
                        for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == lt) { dup = true; break; }
                        if (!dup) tg_cands[n_cands++] = lt;
                    }
                }
            }
        }
        if (has_input) {
            const uint64_t b_lsh = uint64_t(b) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP;
            for (uint32_t tbl = 0; tbl < LSH_TABLES; ++tbl) {
                int bkt = compute_lsh_bucket_cuda(tbl, tg_x, tg_c, has_c, lsh_planes);
                uint64_t idx_base = b_lsh + uint64_t(tbl * LSH_BUCKETS + uint32_t(bkt)) * BUCKET_CAP;
                for (uint32_t s = 0; s < BUCKET_CAP; ++s) {
                    int lt = dev.int_state_buf[p.off_lsh_buckets + idx_base + s];
                    if (lt >= 0 && lt < int(p.NT) && n_cands < 32) {
                        bool dup = false;
                        for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == lt) { dup = true; break; }
                        if (!dup) tg_cands[n_cands++] = lt;
                    }
                }
            }
            int cursor = dev.int_state_buf[p.off_cold_cursor + b];
            int tries = 0;
            int target_cands = int(min(p.NT, p.K + 3u));
            while (n_cands < target_cands && tries < int(p.NT)) {
                int lt = cursor;
                cursor = (cursor + 1) % int(p.NT);
                tries++;
                if (lt >= 0 && lt < int(p.NT) && n_cands < 32) {
                    bool dup = false;
                    for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == lt) { dup = true; break; }
                    if (!dup) tg_cands[n_cands++] = lt;
                }
            }
            dev.int_state_buf[p.off_cold_cursor + b] = cursor;
        }
        tg_n_cands = n_cands;
    }
    __syncwarp();

    if (int(u) < tg_n_cands) {
        int t = tg_cands[u];
        bool was_prev = false;
        for (uint32_t k = 0; k < p.K; ++k) {
            if (tg_prev[k] == t) { was_prev = true; break; }
        }
        const uint64_t gt = b_tile_base + uint64_t(t);
        float sx_sim = 0.0f, sc_sim = 0.0f;
        if (has_input) {
            const float* px = dev.meta_buf + p.off_proto_x + gt * D_OBS;
            for (uint32_t d = 0; d < D_OBS; ++d) sx_sim += tg_x[d] * px[d];
            if (has_c) {
                const float* pc = dev.meta_buf + p.off_proto_c + gt * D_CTX;
                for (uint32_t d = 0; d < D_CTX; ++d) sc_sim += tg_c[d] * pc[d];
            }
        }
        float fatigue = dev.meta_buf[p.off_scalars + gt * 8 + 0];
        float res_n = dev.meta_buf[p.off_scalars + gt * 8 + 6];
        float replay_bonus = (!has_input) ? (0.35f * dev.meta_buf[p.off_scalars + gt * 8 + 7]) : 0.0f;
        float pe = dev.pkt_buf[p.off_pkt_energy + gt];
        float s = 0.0f;
        if (has_input) {
            if (has_c) {
                s = 0.10f * sx_sim + 0.90f * sc_sim + 0.12f * pe + 0.04f * res_n - 0.10f * fatigue;
            } else {
                s = 0.40f * sx_sim + 0.55f * pe + (was_prev ? 0.90f * res_n : 0.10f * res_n) - 0.02f * fatigue;
            }
        } else {
            s = 0.45f * pe + (was_prev ? 0.45f : 0.10f) * res_n + replay_bonus - 0.08f * fatigue;
        }
        tg_scores[u] = s;
    } else {
        tg_scores[u] = -1e31f;
    }
    __syncwarp();

    if (u == 0) {
        const int nc = tg_n_cands;
        for (uint32_t k = 0; k < p.K; ++k) {
            int best_i = -1;
            float best_s = -1e30f;
            int best_t = 0x7fffffff;
            for (int i = 0; i < nc; ++i) {
                float sc = tg_scores[i];
                int tt = tg_cands[i];
                if (sc > best_s || (sc == best_s && tt < best_t)) {
                    best_s = sc;
                    best_i = i;
                    best_t = tt;
                }
            }
            dev.int_state_buf[p.off_active_tiles + uint64_t(b) * p.K + k] = best_t;
            tg_top_scores[k] = best_s;
            if (best_i >= 0) tg_scores[best_i] = -1e31f;
        }
        float max_s = tg_top_scores[0];
        float w_sum = 0.0f;
        for (uint32_t k = 0; k < p.K; ++k) {
            float w = expf((tg_top_scores[k] - max_s) / TAU_ROUTE);
            dev.active_weights[uint64_t(b) * p.K + k] = w;
            w_sum += w;
        }
        float inv_wsum = 1.0f / fmaxf(1e-8f, w_sum);
        for (uint32_t k = 0; k < p.K; ++k) {
            dev.active_weights[uint64_t(b) * p.K + k] *= inv_wsum;
        }
    }
}

__global__ void htlf_tile_step_kernel(HTLFCudaDevicePtrs dev, HTLFCudaParams p, uint32_t tick) {
    const uint32_t bk_id = blockIdx.x;
    const uint32_t b = bk_id / p.K;
    const uint32_t k = bk_id % p.K;
    const uint32_t u = threadIdx.x;
    if (b >= p.B) return;

    const uint32_t s_idx = (tick + b * 7u) & (STREAM_LEN - 1u);
    const bool has_input = (dev.stream_i_buf[p.off_stream_hi + s_idx] != 0);

    __shared__ float tg_x[D_OBS];
    __shared__ float tg_c[D_CTX];
    __shared__ float tg_err_x[D_OBS];
    __shared__ float tg_g_eff[N_LAWS];

    if (u < D_OBS) tg_x[u] = dev.stream_f_buf[p.off_stream_x + uint64_t(s_idx) * D_OBS + u];
    if (u < D_CTX) tg_c[u] = dev.stream_f_buf[p.off_stream_c + uint64_t(s_idx) * D_CTX + u];
    __syncwarp();

    float c_norm2 = 0.0f;
    if (has_input) {
        for (uint32_t d = 0; d < D_CTX; ++d) c_norm2 += tg_c[d] * tg_c[d];
    }
    const bool has_c = has_input && (c_norm2 > 1e-4f);

    const int t = dev.int_state_buf[p.off_active_tiles + uint64_t(b) * p.K + k];
    const uint64_t gt = uint64_t(b) * uint64_t(p.NT) + uint64_t(t);
    const uint64_t u_off = gt * TILE_W;
    const uint64_t wx_off = gt * D_OBS * TILE_W;
    const uint64_t wc_off = gt * D_CTX * TILE_W;
    const uint64_t wy_off = gt * D_OUT * TILE_W;
    const float inv_rtw = 1.0f / sqrtf(float(TILE_W));

    float uf = dev.unit_buf[p.off_u_fast + u_off + u];
    float zr = dev.unit_buf[p.off_z_re + u_off + u];
    float zi = dev.unit_buf[p.off_z_im + u_off + u];
    float hpc = dev.unit_buf[p.off_h_pc + u_off + u];
    float hs = dev.unit_buf[p.off_h_slow + u_off + u];
    float mtag = dev.unit_buf[p.off_meta_tag + u_off + u];

    float pkt_r = dev.pkt_buf[p.off_pkt_real + u_off + u];
    float pkt_zr = dev.pkt_buf[p.off_pkt_z_re + u_off + u];
    float pkt_zi = dev.pkt_buf[p.off_pkt_z_im + u_off + u];

    float s_x = 0.0f, s_c = 0.0f, drive = 0.0f;
    if (has_input) {
        for (uint32_t d = 0; d < D_OBS; ++d) s_x += dev.W_x[wx_off + uint64_t(d) * TILE_W + u] * tg_x[d];
        if (has_c) {
            for (uint32_t d = 0; d < D_CTX; ++d) s_c += dev.W_c[wc_off + uint64_t(d) * TILE_W + u] * tg_c[d];
        }
        float tc = has_c ? d_safe_tanh(0.85f * s_c) : 0.0f;
        drive = 0.58f * s_x * (0.65f + 0.90f * tc) + 0.28f * tc;
    }

    // L0_FAST_SENS
    float target = d_safe_tanh(drive + 0.20f * pkt_r);
    float uf_new = 0.08f * uf + 0.92f * target;
    float tile_flux = warp_tree_sum(fabsf(uf_new - uf)) / float(TILE_W);

    // L1_PHASE_BIND
    float zbar_re = warp_tree_sum(zr) / float(TILE_W);
    float zbar_im = warp_tree_sum(zi) / float(TILE_W);
    float omega = dev.const_f_buf[LSH_TABLES * LSH_BITS * (D_OBS + D_CTX) + u];
    float cw = cosf(omega);
    float sw = sinf(omega);
    float zr_rot = zr * cw - zi * sw;
    float zi_rot = zr * sw + zi * cw;
    float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
    float r = sqrtf(r2);
    float shunt = r / (r + 0.15f);

    float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
    if (has_input && has_c) {
        float phi = 0.65f * s_c + 0.30f * sinf(0.7f * float(u));
        float amp = 0.90f * d_safe_tanh(drive);
        inj_re = amp * cosf(phi);
        inj_im = amp * sinf(phi);
        decay_z = 0.35f;
    } else if (has_input) {
        inj_re = 0.05f * d_safe_tanh(s_x);
        decay_z = 0.92f;
    }
    float zr_new = fminf(2.0f, fmaxf(-2.0f, decay_z * zr_rot + inj_re + 0.15f * pkt_zr - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot));
    float zi_new = fminf(2.0f, fmaxf(-2.0f, decay_z * zi_rot + inj_im + 0.15f * pkt_zi - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot));
    float r_l1 = 0.85f * zr_new + 0.35f * zi_new;

    // L2_PRED_CODE
    float h_cur = 0.40f * hpc + 0.60f * d_safe_tanh(drive);
    float pc_mse = 0.0f;
    if (has_input) {
        for (int it = 0; it < 3; ++it) {
            pc_mse = 0.0f;
            float d_err = 0.0f;
            for (uint32_t d = 0; d < D_OBS; ++d) {
                float wval = dev.W_x[wx_off + uint64_t(d) * TILE_W + u];
                float x_hat = warp_tree_sum(wval * h_cur);
                float ex = tg_x[d] - x_hat * inv_rtw;
                if (u == 0) tg_err_x[d] = ex;
                pc_mse += ex * ex;
                d_err += wval * ex;
            }
            pc_mse /= float(D_OBS);
            h_cur = d_safe_tanh(0.82f * h_cur + 0.35f * inv_rtw * d_err + 0.25f * drive + 0.15f * pkt_r);
        }
    } else {
        h_cur = d_safe_tanh(0.80f * h_cur + 0.20f * pkt_r);
    }

    // L3_CONSOL_SLOW
    float alpha_slow = has_input ? 0.06f : 0.20f;
    float hs_new = (1.0f - alpha_slow) * hs + alpha_slow * (0.5f * uf_new + 0.5f * h_cur);

    dev.unit_buf[p.off_u_fast + u_off + u] = uf_new;
    dev.unit_buf[p.off_z_re + u_off + u] = zr_new;
    dev.unit_buf[p.off_z_im + u_off + u] = zi_new;
    dev.unit_buf[p.off_h_pc + u_off + u] = h_cur;
    dev.unit_buf[p.off_h_slow + u_off + u] = hs_new;

    float z_norm = sqrtf(warp_tree_sum(zr_new * zr_new + zi_new * zi_new) / float(TILE_W));
    if (u == 0) {
        dev.meta_buf[p.off_scalars + gt * 8 + 6] = z_norm;
        dev.meta_buf[p.off_scalars + gt * 8 + 3] = 0.90f * dev.meta_buf[p.off_scalars + gt * 8 + 3] + 0.10f * pc_mse;

        float err_loc = dev.meta_buf[p.off_scalars + gt * 8 + 2];
        float mod_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!has_input) {
            mod_l[3] = 1.60f;
            mod_l[1] = 0.30f * fminf(1.0f, z_norm);
        } else if (!has_c) {
            mod_l[1] = 1.45f * fminf(1.0f, z_norm * 1.6f + 0.15f);
            mod_l[2] = 0.90f * fminf(1.0f, pc_mse * 6.0f + 0.30f);
        } else {
            mod_l[0] = 0.80f * fminf(1.0f, tile_flux * 2.0f + 0.30f) + 1.65f * fminf(1.0f, err_loc * 2.0f);
            mod_l[2] = 0.65f * fminf(1.0f, pc_mse * 5.0f + 0.15f);
            mod_l[3] = 0.25f * fmaxf(0.0f, 1.0f - err_loc * 3.0f);
        }
        float comb[4], max_c = -1e9f;
        for (uint32_t l = 0; l < N_LAWS; ++l) {
            comb[l] = (dev.meta_buf[p.off_g_logits + gt * N_LAWS + l] + mod_l[l]) / TAU_G;
            if (comb[l] > max_c) max_c = comb[l];
        }
        float csum = 0.0f, g_target[4];
        for (uint32_t l = 0; l < N_LAWS; ++l) {
            g_target[l] = expf(comb[l] - max_c);
            csum += g_target[l];
        }
        for (uint32_t l = 0; l < N_LAWS; ++l) g_target[l] /= csum;

        float gsum = 0.0f;
        for (uint32_t l = 0; l < N_LAWS; ++l) {
            float gm = dev.meta_buf[p.off_g_tile + gt * N_LAWS + l];
            float diff = g_target[l] - gm;
            if (fabsf(diff) > BETA_HYST) {
                float sg = 0.45f * (diff - copysignf(BETA_HYST, diff));
                gm = fmaxf(0.0f, gm + sg);
                dev.meta_buf[p.off_g_tile + gt * N_LAWS + l] = gm;
            }
            gsum += gm;
        }
        float inv_gs = 1.0f / fmaxf(1e-8f, gsum);
        for (uint32_t l = 0; l < N_LAWS; ++l) {
            float nv = dev.meta_buf[p.off_g_tile + gt * N_LAWS + l] * inv_gs;
            dev.meta_buf[p.off_g_tile + gt * N_LAWS + l] = nv;
            tg_g_eff[l] = nv;
        }
        dev.scratch_buf[p.off_tile_pc_mses + bk_id] = pc_mse;
    }
    __syncwarp();

    float tr = tg_g_eff[0] * uf_new + tg_g_eff[1] * r_l1 + tg_g_eff[2] * h_cur + tg_g_eff[3] * hs_new;
    float rh2 = tg_g_eff[1] * r_l1 + (1.0f - tg_g_eff[1]) * tr;

    if (p.allow_plasticity != 0) {
        dev.scratch_buf[p.off_tile_r + uint64_t(bk_id) * TILE_W + u] = tr;
        uint64_t base_l = p.off_tile_r_laws + uint64_t(bk_id) * N_LAWS * TILE_W;
        dev.scratch_buf[base_l + 0 * TILE_W + u] = uf_new;
        dev.scratch_buf[base_l + 1 * TILE_W + u] = r_l1;
        dev.scratch_buf[base_l + 2 * TILE_W + u] = h_cur;
        dev.scratch_buf[base_l + 3 * TILE_W + u] = hs_new;
    }

    for (uint32_t o = 0; o < D_OUT; ++o) {
        float wyv = dev.W_y[wy_off + uint64_t(o) * TILE_W + u];
        float y1 = warp_tree_sum(wyv * tr);
        float y2 = warp_tree_sum(wyv * rh2);
        if (u == 0) {
            dev.scratch_buf[p.off_tile_y_preds + uint64_t(bk_id) * D_OUT + o] = y1;
            dev.scratch_buf[p.off_tile_y_h2s + uint64_t(bk_id) * D_OUT + o] = y2;
        }
    }

    if (p.allow_plasticity != 0 && has_input) {
        const float prot = 1.0f - 0.65f * mtag;
        const float lr_in = 0.015f;
        for (uint32_t d = 0; d < D_OBS; ++d) {
            float ex = tg_err_x[d];
            uint64_t idx = wx_off + uint64_t(d) * TILE_W + u;
            dev.W_x[idx] = 0.9995f * dev.W_x[idx] + lr_in * prot * ex * h_cur * inv_rtw;
        }
        if (has_c) {
            const float lr_c = 0.010f;
            for (uint32_t d = 0; d < D_CTX; ++d) {
                float cv = tg_c[d];
                uint64_t idx = wc_off + uint64_t(d) * TILE_W + u;
                float wc_old = dev.W_c[idx];
                dev.W_c[idx] = wc_old + lr_c * prot * tr * (cv - tr * wc_old);
            }
        }
    }
}

__global__ void htlf_reduce_and_pkt_kernel(HTLFCudaDevicePtrs dev, HTLFCudaParams p, uint32_t tick) {
    const uint32_t b = blockIdx.x;
    const uint32_t u = threadIdx.x;
    if (b >= p.B) return;

    const uint32_t s_idx = (tick + b * 7u) & (STREAM_LEN - 1u);
    const bool has_input = (dev.stream_i_buf[p.off_stream_hi + s_idx] != 0);
    const bool has_consequence = (dev.stream_i_buf[p.off_stream_hc + s_idx] != 0);
    const float consequence_mag = dev.stream_f_buf[p.off_stream_mag + s_idx];

    __shared__ float tg_x[D_OBS];
    __shared__ float tg_c[D_CTX];
    __shared__ float tg_y[D_OUT];
    __shared__ float tg_yp1[D_OUT];
    __shared__ float tg_yh2[D_OUT];
    __shared__ float tg_yp2[D_OUT];
    __shared__ int32_t tg_at[K_ACTIVE];
    __shared__ float tg_aw[K_ACTIVE];
    __shared__ float px_tmp[D_OBS];
    __shared__ float pc_tmp[D_CTX];

    if (u < D_OBS) tg_x[u] = dev.stream_f_buf[p.off_stream_x + uint64_t(s_idx) * D_OBS + u];
    if (u < D_CTX) tg_c[u] = dev.stream_f_buf[p.off_stream_c + uint64_t(s_idx) * D_CTX + u];
    if (u < D_OUT) tg_y[u] = dev.stream_f_buf[p.off_stream_y + uint64_t(s_idx) * D_OUT + u];
    if (u < p.K) {
        tg_at[u] = dev.int_state_buf[p.off_active_tiles + uint64_t(b) * p.K + u];
        tg_aw[u] = dev.active_weights[uint64_t(b) * p.K + u];
    }
    __syncwarp();

    float c_norm2 = 0.0f;
    if (has_input) {
        for (uint32_t d = 0; d < D_CTX; ++d) c_norm2 += tg_c[d] * tg_c[d];
    }
    const bool has_c = has_input && (c_norm2 > 1e-4f);
    const uint64_t b_tile_base = uint64_t(b) * uint64_t(p.NT);
    const uint64_t b_k_base = uint64_t(b) * uint64_t(p.K);

    if (u == 0) {
        float n1 = 0.0f, n2 = 0.0f;
        for (uint32_t o = 0; o < D_OUT; ++o) {
            float a1 = 0.0f, a2 = 0.0f;
            for (uint32_t k = 0; k < p.K; ++k) {
                float wk = tg_aw[k];
                a1 += wk * dev.scratch_buf[p.off_tile_y_preds + (b_k_base + k) * D_OUT + o];
                a2 += wk * dev.scratch_buf[p.off_tile_y_h2s + (b_k_base + k) * D_OUT + o];
            }
            tg_yp1[o] = a1;
            tg_yh2[o] = a2;
            n1 += a1 * a1;
            n2 += a2 * a2;
        }
        float inv1 = (n1 > 1e-12f) ? (1.0f / sqrtf(n1)) : 0.0f;
        float inv2 = (n2 > 1e-12f) ? (1.0f / sqrtf(n2)) : 0.0f;
        for (uint32_t o = 0; o < D_OUT; ++o) {
            tg_yp1[o] *= inv1;
            tg_yh2[o] *= inv2;
            dev.scratch_buf[p.off_out_y1 + uint64_t(b) * D_OUT + o] = tg_yp1[o];
            dev.scratch_buf[p.off_out_yh2 + uint64_t(b) * D_OUT + o] = tg_yh2[o];
        }

        float best_alt_score = -1.0f;
        float cand_alt[D_OUT];
        for (uint32_t o = 0; o < D_OUT; ++o) cand_alt[o] = 0.0f;
        for (uint32_t k = 0; k < p.K; ++k) {
            float yk[D_OUT], nk = 0.0f;
            for (uint32_t o = 0; o < D_OUT; ++o) {
                yk[o] = dev.scratch_buf[p.off_tile_y_preds + (b_k_base + k) * D_OUT + o];
                nk += yk[o] * yk[o];
            }
            float invk = (nk > 1e-12f) ? (1.0f / sqrtf(nk)) : 0.0f;
            float dotp = 0.0f, na = 0.0f, nb = 0.0f;
            for (uint32_t o = 0; o < D_OUT; ++o) {
                yk[o] *= invk;
                dotp += tg_yp1[o] * yk[o];
                na += tg_yp1[o] * tg_yp1[o];
                nb += yk[o] * yk[o];
            }
            float cos_k = dotp / sqrtf(fmaxf(1e-12f, na * nb));
            float sc = tg_aw[k] * (0.2f + (1.0f - cos_k));
            if (sc > best_alt_score) {
                best_alt_score = sc;
                for (uint32_t o = 0; o < D_OUT; ++o) cand_alt[o] = yk[o];
            }
        }
        {
            const uint64_t gt0 = b_tile_base + uint64_t(tg_at[0]);
            float ay[D_OUT], na = 0.0f;
            for (uint32_t o = 0; o < D_OUT; ++o) {
                ay[o] = dev.aux_buf[p.off_alt_y + gt0 * D_OUT + o];
                na += ay[o] * ay[o];
            }
            if (na > 0.1f && dev.meta_buf[p.off_scalars + gt0 * 8 + 5] > 0.15f) {
                float inva = 1.0f / sqrtf(na);
                float dotp = 0.0f, np1 = 0.0f, np2 = 0.0f;
                for (uint32_t o = 0; o < D_OUT; ++o) {
                    ay[o] *= inva;
                    dotp += tg_yp1[o] * ay[o];
                    np1 += tg_yp1[o] * tg_yp1[o];
                    np2 += ay[o] * ay[o];
                }
                float div = 1.0f - (dotp / sqrtf(fmaxf(1e-12f, np1 * np2)));
                if (!has_c || div > 0.45f) {
                    for (uint32_t o = 0; o < D_OUT; ++o) cand_alt[o] = ay[o];
                }
            }
        }
        float nalt = 0.0f;
        for (uint32_t o = 0; o < D_OUT; ++o) nalt += cand_alt[o] * cand_alt[o];
        float inval = (nalt > 1e-12f) ? (1.0f / sqrtf(nalt)) : 0.0f;
        for (uint32_t o = 0; o < D_OUT; ++o) {
            tg_yp2[o] = cand_alt[o] * inval;
            dev.scratch_buf[p.off_out_y2 + uint64_t(b) * D_OUT + o] = tg_yp2[o];
        }

        float dot12 = 0.0f, n_1 = 0.0f, n_2 = 0.0f;
        for (uint32_t o = 0; o < D_OUT; ++o) {
            dot12 += tg_yp1[o] * tg_yp2[o];
            n_1 += tg_yp1[o] * tg_yp1[o];
            n_2 += tg_yp2[o] * tg_yp2[o];
        }
        float mode_sep = 1.0f - (dot12 / sqrtf(fmaxf(1e-12f, n_1 * n_2)));
        float mean_pc_mse = 0.0f;
        for (uint32_t k = 0; k < p.K; ++k) mean_pc_mse += tg_aw[k] * dev.scratch_buf[p.off_tile_pc_mses + b_k_base + k];
        const uint64_t gt0 = b_tile_base + uint64_t(tg_at[0]);
        float t0_visit = dev.meta_buf[p.off_scalars + gt0 * 8 + 1];
        float t0_err_ema = dev.meta_buf[p.off_scalars + gt0 * 8 + 2];

        float p1 = 0.5f, unc = 0.05f, prio = 0.02f;
        if (has_input && !has_c) {
            float w0 = tg_aw[0];
            float w1 = (p.K > 1) ? tg_aw[1] : 0.0f;
            float w_ratio = w0 / fmaxf(1e-5f, w0 + w1);
            p1 = fminf(0.65f, fmaxf(0.35f, 0.45f + 0.15f * (w_ratio - 0.5f)));
            unc = fminf(1.5f, fmaxf(0.1f, 0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse));
            prio = fminf(2.0f, fmaxf(0.05f, 0.25f + 0.35f * mode_sep + 0.40f * mean_pc_mse));
        } else if (has_input) {
            float novelty = fminf(1.0f, fmaxf(0.0f, mean_pc_mse * 8.0f));
            float rare_factor = expf(-18.0f * t0_visit);
            p1 = fminf(0.99f, fmaxf(0.05f, 0.96f - 0.45f * novelty - 0.35f * rare_factor - 0.20f * t0_err_ema));
            unc = fminf(2.0f, fmaxf(0.01f, 0.05f + 0.80f * novelty + 0.65f * t0_err_ema));
            prio = fminf(5.0f, fmaxf(0.02f, 0.10f + 1.20f * novelty + 1.50f * t0_err_ema + 1.20f * rare_factor * dev.meta_buf[p.off_scalars + gt0 * 8 + 4]));
        }
        dev.scratch_buf[p.off_out_meta + uint64_t(b) * 4 + 0] = p1;
        dev.scratch_buf[p.off_out_meta + uint64_t(b) * 4 + 1] = unc;
        dev.scratch_buf[p.off_out_meta + uint64_t(b) * 4 + 2] = prio;
        dev.scratch_buf[p.off_out_meta + uint64_t(b) * 4 + 3] = tg_yp1[0] + 0.1f * p1;
    }
    __syncwarp();

    if (p.allow_plasticity != 0) {
        if (u == 0) {
            const float* lsh_planes = dev.const_f_buf;
            for (uint32_t k = 0; k < p.K; ++k) {
                const int t = tg_at[k];
                const uint64_t gt = b_tile_base + uint64_t(t);
                const float wk = tg_aw[k];
                dev.meta_buf[p.off_scalars + gt * 8 + 0] = fminf(1.0f, fmaxf(0.0f, 0.92f * dev.meta_buf[p.off_scalars + gt * 8 + 0] + 0.12f * wk));
                dev.meta_buf[p.off_scalars + gt * 8 + 1] = 0.995f * dev.meta_buf[p.off_scalars + gt * 8 + 1] + 0.005f * (k == 0 ? 1.0f : 0.0f);
                if (has_input && k == 0) {
                    const float p_lr = has_consequence ? (0.04f * fminf(2.5f, consequence_mag)) : 0.02f;
                    float nx = 0.0f;
                    for (uint32_t d = 0; d < D_OBS; ++d) {
                        float v = (1.0f - p_lr) * dev.meta_buf[p.off_proto_x + gt * D_OBS + d] + p_lr * tg_x[d];
                        dev.meta_buf[p.off_proto_x + gt * D_OBS + d] = v;
                        nx += v * v;
                    }
                    float invx = (nx > 1e-12f) ? (1.0f / sqrtf(nx)) : 0.0f;
                    for (uint32_t d = 0; d < D_OBS; ++d) {
                        float v = dev.meta_buf[p.off_proto_x + gt * D_OBS + d] * invx;
                        dev.meta_buf[p.off_proto_x + gt * D_OBS + d] = v;
                        px_tmp[d] = v;
                    }
                    if (has_c) {
                        float nc = 0.0f;
                        for (uint32_t d = 0; d < D_CTX; ++d) {
                            float v = (1.0f - p_lr) * dev.meta_buf[p.off_proto_c + gt * D_CTX + d] + p_lr * tg_c[d];
                            dev.meta_buf[p.off_proto_c + gt * D_CTX + d] = v;
                            nc += v * v;
                        }
                        float invc = (nc > 1e-12f) ? (1.0f / sqrtf(nc)) : 0.0f;
                        for (uint32_t d = 0; d < D_CTX; ++d) {
                            float v = dev.meta_buf[p.off_proto_c + gt * D_CTX + d] * invc;
                            dev.meta_buf[p.off_proto_c + gt * D_CTX + d] = v;
                            pc_tmp[d] = v;
                        }
                    } else {
                        for (uint32_t d = 0; d < D_CTX; ++d) pc_tmp[d] = dev.meta_buf[p.off_proto_c + gt * D_CTX + d];
                    }
                    const uint64_t b_lsh = uint64_t(b) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP;
                    const uint64_t b_cnt = uint64_t(b) * LSH_TABLES * LSH_BUCKETS;
                    for (uint32_t tbl = 0; tbl < LSH_TABLES; ++tbl) {
                        int bkt = compute_lsh_bucket_cuda(tbl, px_tmp, pc_tmp, true, lsh_planes);
                        uint64_t idx_base = b_lsh + uint64_t(tbl * LSH_BUCKETS + uint32_t(bkt)) * BUCKET_CAP;
                        bool already = false;
                        for (uint32_t s = 0; s < BUCKET_CAP; ++s) {
                            if (dev.int_state_buf[p.off_lsh_buckets + idx_base + s] == t) { already = true; break; }
                        }
                        if (!already) {
                            int cnt = dev.int_state_buf[p.off_lsh_counts + b_cnt + tbl * LSH_BUCKETS + uint32_t(bkt)];
                            int pos = cnt % int(BUCKET_CAP);
                            dev.int_state_buf[p.off_lsh_buckets + idx_base + uint32_t(pos)] = t;
                            dev.int_state_buf[p.off_lsh_counts + b_cnt + tbl * LSH_BUCKETS + uint32_t(bkt)] = cnt + 1;
                        }
                    }
                }
            }
        }
        __syncwarp();

        if (has_consequence) {
            float mag = fminf(4.5f, fmaxf(0.25f, consequence_mag));
            float dot_p = 0.0f, na = 0.0f, nb = 0.0f;
            for (uint32_t o = 0; o < D_OUT; ++o) {
                dot_p += tg_yp1[o] * tg_y[o];
                na += tg_yp1[o] * tg_yp1[o];
                nb += tg_y[o] * tg_y[o];
            }
            float global_cos = dot_p / sqrtf(fmaxf(1e-12f, na * nb));
            float global_err = 1.0f - global_cos;

            if (u == 0) {
                const uint64_t gt0 = b_tile_base + uint64_t(tg_at[0]);
                if (!has_c && global_cos < 0.60f) {
                    for (uint32_t o = 0; o < D_OUT; ++o) {
                        dev.aux_buf[p.off_alt_y + gt0 * D_OUT + o] = 0.70f * dev.aux_buf[p.off_alt_y + gt0 * D_OUT + o] + 0.30f * tg_y[o];
                    }
                    dev.meta_buf[p.off_scalars + gt0 * 8 + 5] = fminf(1.0f, dev.meta_buf[p.off_scalars + gt0 * 8 + 5] + 0.25f);
                }
                if (mag >= 0.8f && (mag > dev.meta_buf[p.off_scalars + gt0 * 8 + 4] || dev.meta_buf[p.off_scalars + gt0 * 8 + 7] < 0.5f || global_err > 0.35f)) {
                    for (uint32_t d = 0; d < D_OBS; ++d) dev.aux_buf[p.off_replay_x + gt0 * D_OBS + d] = tg_x[d];
                    for (uint32_t d = 0; d < D_CTX; ++d) dev.aux_buf[p.off_replay_c + gt0 * D_CTX + d] = tg_c[d];
                    for (uint32_t o = 0; o < D_OUT; ++o) dev.aux_buf[p.off_replay_y + gt0 * D_OUT + o] = tg_y[o];
                    dev.meta_buf[p.off_scalars + gt0 * 8 + 4] = mag;
                    dev.meta_buf[p.off_scalars + gt0 * 8 + 7] = 1.0f;
                }
            }
            __syncwarp();

            const float lr_base = (mag < 0.75f) ? 0.04f : (0.12f * sqrtf(mag));
            for (uint32_t k = 0; k < p.K; ++k) {
                const int t = tg_at[k];
                const uint64_t gt = b_tile_base + uint64_t(t);
                const uint64_t u_off = gt * TILE_W;
                const uint64_t wy_off = gt * D_OUT * TILE_W;
                const uint64_t bk_tr = (b_k_base + k) * TILE_W;
                const float wk = tg_aw[k];
                const float tile_lr = lr_base * wk * (k == 0 && mag > 1.5f ? 1.8f : 1.0f);

                float err_ema = 0.85f * dev.meta_buf[p.off_scalars + gt * 8 + 2] + 0.15f * global_err;
                __syncwarp();
                if (u == 0) dev.meta_buf[p.off_scalars + gt * 8 + 2] = err_ema;
                float mt = dev.unit_buf[p.off_meta_tag + u_off + u];
                if (err_ema > 0.35f) {
                    mt *= 0.82f;
                    dev.unit_buf[p.off_meta_tag + u_off + u] = mt;
                }

                float tr_u = dev.scratch_buf[p.off_tile_r + bk_tr + u];
                float r_norm2 = 1e-4f + warp_tree_sum(tr_u * tr_u);
                float inv_rn = 1.0f / (1.0f + 0.25f * r_norm2);
                float prot = (mag > 1.5f && k > 0) ? (1.0f - 0.75f * mt) : (1.0f - 0.35f * mt);
                for (uint32_t o = 0; o < D_OUT; ++o) {
                    float target_err = tg_y[o] - 0.65f * dev.scratch_buf[p.off_tile_y_preds + (b_k_base + k) * D_OUT + o] - 0.35f * tg_yp1[o];
                    uint64_t idx = wy_off + uint64_t(o) * TILE_W + u;
                    dev.W_y[idx] = 0.9988f * dev.W_y[idx] + tile_lr * prot * target_err * tr_u * inv_rn;
                }

                float ev = dev.unit_buf[p.off_elig_prev + u_off + u];
                float elig_norm2 = warp_tree_sum(ev * ev);
                if (elig_norm2 > 1e-3f && mag < 2.0f) {
                    const float elig_lr = 0.14f * wk;
                    const float denom = 1.0f + 0.25f * elig_norm2;
                    for (uint32_t o = 0; o < D_OUT; ++o) {
                        uint64_t idx = wy_off + uint64_t(o) * TILE_W + u;
                        float wyv = dev.W_y[idx];
                        float y_elig = warp_tree_sum(wyv * ev);
                        float e_err = tg_y[o] - y_elig;
                        dev.W_y[idx] = wyv + elig_lr * e_err * ev / denom;
                    }
                }
            }
        } else if (!has_input) {
            for (uint32_t k = 0; k < p.K; ++k) {
                const int t = tg_at[k];
                const uint64_t gt = b_tile_base + uint64_t(t);
                const uint64_t u_off = gt * TILE_W;
                const uint64_t wy_off = gt * D_OUT * TILE_W;
                const float g_l3 = dev.meta_buf[p.off_g_tile + gt * N_LAWS + 3];
                if (dev.meta_buf[p.off_scalars + gt * 8 + 7] > 0.5f && g_l3 > 0.08f) {
                    float rc_norm = 0.0f;
                    for (uint32_t d = 0; d < D_CTX; ++d) {
                        float v = dev.aux_buf[p.off_replay_c + gt * D_CTX + d];
                        rc_norm += v * v;
                    }
                    bool has_rc = rc_norm > 1e-4f;
                    float rx_drive = 0.0f;
                    for (uint32_t d = 0; d < D_OBS; ++d) {
                        rx_drive += dev.W_x[(gt * D_OBS + d) * TILE_W + u] * dev.aux_buf[p.off_replay_x + gt * D_OBS + d];
                    }
                    float sc_buf = 0.0f;
                    if (has_rc) {
                        for (uint32_t d = 0; d < D_CTX; ++d) {
                            sc_buf += dev.W_c[(gt * D_CTX + d) * TILE_W + u] * dev.aux_buf[p.off_replay_c + gt * D_CTX + d];
                        }
                    }
                    float tc = has_rc ? d_safe_tanh(sc_buf) : 0.0f;
                    float r_rep = d_safe_tanh(rx_drive * (0.60f + 0.85f * tc) + 0.35f * tc);
                    float rn2 = 1e-4f + warp_tree_sum(r_rep * r_rep);
                    float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                    float q_lr = 0.03f * g_l3 * tg_aw[k];
                    for (uint32_t o = 0; o < D_OUT; ++o) {
                        uint64_t idx = wy_off + uint64_t(o) * TILE_W + u;
                        float wyv = dev.W_y[idx];
                        float yhat = warp_tree_sum(wyv * r_rep);
                        float err = dev.aux_buf[p.off_replay_y + gt * D_OUT + o] - yhat;
                        dev.W_y[idx] = 0.9996f * wyv + q_lr * err * r_rep * inv_rn;
                    }
                    dev.unit_buf[p.off_meta_tag + u_off + u] = fminf(0.85f, dev.unit_buf[p.off_meta_tag + u_off + u] + 0.008f * g_l3 * fabsf(r_rep));
                }
            }
        }

        for (uint32_t k = 0; k < p.K; ++k) {
            const uint64_t u_off = (b_tile_base + uint64_t(tg_at[k])) * TILE_W;
            const uint64_t bk_tr = (b_k_base + k) * TILE_W;
            dev.unit_buf[p.off_elig_prev + u_off + u] = 0.55f * dev.unit_buf[p.off_elig_prev + u_off + u]
                                                      + 0.45f * dev.scratch_buf[p.off_tile_r + bk_tr + u];
        }

        for (uint32_t k = 0; k < p.K; ++k) {
            const int t = tg_at[k];
            const uint64_t gt = b_tile_base + uint64_t(t);
            const uint64_t wy_off = gt * D_OUT * TILE_W;
            const uint64_t bk_laws = (b_k_base + k) * N_LAWS * TILE_W;
            float adv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (has_consequence) {
                float err_l[4], mean_err = 0.0f;
                for (uint32_t l = 0; l < N_LAWS; ++l) {
                    float r_lu = dev.scratch_buf[p.off_tile_r_laws + bk_laws + l * TILE_W + u];
                    float yl[D_OUT], n2 = 0.0f;
                    for (uint32_t o = 0; o < D_OUT; ++o) {
                        float v = warp_tree_sum(dev.W_y[wy_off + uint64_t(o) * TILE_W + u] * r_lu);
                        yl[o] = v;
                        n2 += v * v;
                    }
                    float invn = (n2 > 1e-12f) ? (1.0f / sqrtf(n2)) : 0.0f;
                    float dp = 0.0f, na = 0.0f, nb = 0.0f;
                    for (uint32_t o = 0; o < D_OUT; ++o) {
                        float yn = yl[o] * invn;
                        dp += yn * tg_y[o];
                        na += yn * yn;
                        nb += tg_y[o] * tg_y[o];
                    }
                    err_l[l] = 1.0f - (dp / sqrtf(fmaxf(1e-12f, na * nb)));
                    mean_err += err_l[l];
                }
                mean_err /= float(N_LAWS);
                for (uint32_t l = 0; l < N_LAWS; ++l) adv[l] += 0.85f * (mean_err - err_l[l]);
            } else if (!has_input) {
                adv[3] += 0.15f;
            } else if (!has_c) {
                adv[1] += 0.20f * fminf(1.0f, dev.meta_buf[p.off_scalars + gt * 8 + 6]);
            }
            if (u == 0) {
                float mean_adv = 0.25f * (adv[0] + adv[1] + adv[2] + adv[3]);
                for (uint32_t l = 0; l < N_LAWS; ++l) {
                    float ha = 0.85f * dev.meta_buf[p.off_hyst_accum + gt * N_LAWS + l] + 0.15f * (adv[l] - mean_adv);
                    dev.meta_buf[p.off_hyst_accum + gt * N_LAWS + l] = ha;
                    float gl = dev.meta_buf[p.off_g_logits + gt * N_LAWS + l];
                    if (fabsf(ha) > BETA_HYST) {
                        float eff = ha - copysignf(BETA_HYST, ha);
                        gl = fminf(1.2f, fmaxf(-1.2f, 0.992f * gl + 0.35f * eff));
                    } else {
                        gl *= 0.994f;
                    }
                    dev.meta_buf[p.off_g_logits + gt * N_LAWS + l] = gl;
                }
            }
        }
        __syncwarp();
    }

    // Clear dirty packets ONLY & emit outgoing packets
    const uint64_t dirty_base = uint64_t(b) * p.K * MAX_LINKS;
    const int nd = dev.int_state_buf[p.off_dirty_pkt_count + b];
    for (int i = 0; i < nd; ++i) {
        int dt = dev.int_state_buf[p.off_dirty_pkt_tiles + dirty_base + uint32_t(i)];
        const uint64_t d_gt = b_tile_base + uint64_t(dt);
        const uint64_t du_off = d_gt * TILE_W;
        dev.pkt_buf[p.off_pkt_real + du_off + u] = 0.0f;
        dev.pkt_buf[p.off_pkt_z_re + du_off + u] = 0.0f;
        dev.pkt_buf[p.off_pkt_z_im + du_off + u] = 0.0f;
        if (u == 0) dev.pkt_buf[p.off_pkt_energy + d_gt] = 0.0f;
    }
    __syncwarp();

    int new_nd = 0;
    for (uint32_t k = 0; k < p.K; ++k) {
        const int src = tg_at[k];
        const uint64_t s_gt = b_tile_base + uint64_t(src);
        const uint64_t s_off = s_gt * TILE_W;
        const float wk = tg_aw[k];
        float pr = dev.unit_buf[p.off_u_fast + s_off + u] + 0.5f * dev.unit_buf[p.off_h_pc + s_off + u];
        float zr_s = dev.unit_buf[p.off_z_re + s_off + u];
        float zi_s = dev.unit_buf[p.off_z_im + s_off + u];
        float e_sum = warp_tree_sum(fabsf(pr));

        for (uint32_t l = 0; l < MAX_LINKS; ++l) {
            const int dst = dev.links[s_gt * MAX_LINKS + l];
            if (dst < 0 || dst >= int(p.NT)) continue;
            const float lw = dev.meta_buf[p.off_link_w + s_gt * MAX_LINKS + l] * wk;
            const uint64_t d_gt = b_tile_base + uint64_t(dst);
            const uint64_t d_off = d_gt * TILE_W;
            if (u == 0) {
                if (dev.pkt_buf[p.off_pkt_energy + d_gt] == 0.0f) {
                    dev.int_state_buf[p.off_dirty_pkt_tiles + dirty_base + uint32_t(new_nd++)] = dst;
                }
                dev.pkt_buf[p.off_pkt_energy + d_gt] += lw * (e_sum / float(TILE_W));
            }
            dev.pkt_buf[p.off_pkt_real + d_off + u] += lw * pr;
            dev.pkt_buf[p.off_pkt_z_re + d_off + u] += lw * zr_s;
            dev.pkt_buf[p.off_pkt_z_im + d_off + u] += lw * zi_s;
        }
    }
    if (u == 0) dev.int_state_buf[p.off_dirty_pkt_count + b] = new_nd;
}

struct CudaHTLFWorkspace {
    HTLFCudaParams p{};
    HTLFCudaDevicePtrs dev{};

    void allocate_and_upload(const BatchedHTLF& h, const StreamData& st, bool allow_plasticity) {
        const uint64_t bnt = uint64_t(h.B) * uint64_t(h.NT);
        p.B = uint32_t(h.B);
        p.NT = uint32_t(h.NT);
        p.K = uint32_t(h.K);
        p.allow_plasticity = allow_plasticity ? 1u : 0u;

        uint64_t unit_slice = bnt * TILE_W;
        p.off_u_fast = 0;
        p.off_z_re = 1 * unit_slice;
        p.off_z_im = 2 * unit_slice;
        p.off_h_pc = 3 * unit_slice;
        p.off_h_slow = 4 * unit_slice;
        p.off_meta_tag = 5 * unit_slice;
        p.off_elig_prev = 6 * unit_slice;
        CUDA_CHECK(cudaMalloc(&dev.unit_buf, 7 * unit_slice * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_u_fast, h.u_fast.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_z_re, h.z_re.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_z_im, h.z_im.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_h_pc, h.h_pc.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_h_slow, h.h_slow.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_meta_tag, h.meta_tag.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.unit_buf + p.off_elig_prev, h.elig_prev.data(), unit_slice * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&dev.W_x, h.W_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.W_x, h.W_x.data(), h.W_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dev.W_c, h.W_c.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.W_c, h.W_c.data(), h.W_c.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dev.W_y, h.W_y.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.W_y, h.W_y.data(), h.W_y.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dev.links, h.links.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dev.links, h.links.data(), h.links.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dev.active_weights, h.active_weights.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.active_weights, h.active_weights.data(), h.active_weights.size() * sizeof(float), cudaMemcpyHostToDevice));

        p.off_alt_y = 0;
        p.off_replay_x = p.off_alt_y + bnt * D_OUT;
        p.off_replay_c = p.off_replay_x + bnt * D_OBS;
        p.off_replay_y = p.off_replay_c + bnt * D_CTX;
        uint64_t aux_tot = p.off_replay_y + bnt * D_OUT;
        CUDA_CHECK(cudaMalloc(&dev.aux_buf, aux_tot * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.aux_buf + p.off_alt_y, h.alt_y.data(), h.alt_y.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.aux_buf + p.off_replay_x, h.replay_x.data(), h.replay_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.aux_buf + p.off_replay_c, h.replay_c.data(), h.replay_c.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.aux_buf + p.off_replay_y, h.replay_y.data(), h.replay_y.size() * sizeof(float), cudaMemcpyHostToDevice));

        p.off_proto_x = 0;
        p.off_proto_c = p.off_proto_x + bnt * D_OBS;
        p.off_g_tile = p.off_proto_c + bnt * D_CTX;
        p.off_g_logits = p.off_g_tile + bnt * N_LAWS;
        p.off_hyst_accum = p.off_g_logits + bnt * N_LAWS;
        p.off_link_w = p.off_hyst_accum + bnt * N_LAWS;
        p.off_scalars = p.off_link_w + bnt * MAX_LINKS;
        uint64_t meta_tot = p.off_scalars + bnt * 8;
        CUDA_CHECK(cudaMalloc(&dev.meta_buf, meta_tot * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_proto_x, h.proto_x.data(), h.proto_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_proto_c, h.proto_c.data(), h.proto_c.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_g_tile, h.g_tile.data(), h.g_tile.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_g_logits, h.g_logits.data(), h.g_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_hyst_accum, h.hyst_accum.data(), h.hyst_accum.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_link_w, h.link_w.data(), h.link_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.meta_buf + p.off_scalars, h.scalars.data(), h.scalars.size() * sizeof(float), cudaMemcpyHostToDevice));

        p.off_pkt_real = 0;
        p.off_pkt_z_re = p.off_pkt_real + unit_slice;
        p.off_pkt_z_im = p.off_pkt_z_re + unit_slice;
        p.off_pkt_energy = p.off_pkt_z_im + unit_slice;
        uint64_t pkt_tot = p.off_pkt_energy + bnt;
        CUDA_CHECK(cudaMalloc(&dev.pkt_buf, pkt_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(dev.pkt_buf, 0, pkt_tot * sizeof(float)));

        p.off_dirty_pkt_tiles = 0;
        p.off_dirty_pkt_count = p.off_dirty_pkt_tiles + h.dirty_pkt_tiles.size();
        p.off_lsh_buckets = p.off_dirty_pkt_count + h.dirty_pkt_count.size();
        p.off_lsh_counts = p.off_lsh_buckets + h.lsh_buckets.size();
        p.off_active_tiles = p.off_lsh_counts + h.lsh_counts.size();
        p.off_cold_cursor = p.off_active_tiles + h.active_tiles.size();
        uint64_t int_tot = p.off_cold_cursor + h.cold_cursor.size();
        CUDA_CHECK(cudaMalloc(&dev.int_state_buf, int_tot * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dev.int_state_buf + p.off_dirty_pkt_tiles, h.dirty_pkt_tiles.data(), h.dirty_pkt_tiles.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.int_state_buf + p.off_dirty_pkt_count, h.dirty_pkt_count.data(), h.dirty_pkt_count.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.int_state_buf + p.off_lsh_buckets, h.lsh_buckets.data(), h.lsh_buckets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.int_state_buf + p.off_lsh_counts, h.lsh_counts.data(), h.lsh_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.int_state_buf + p.off_active_tiles, h.active_tiles.data(), h.active_tiles.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.int_state_buf + p.off_cold_cursor, h.cold_cursor.data(), h.cold_cursor.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        uint64_t const_tot = h.lsh_planes.size() + h.omega_u.size();
        CUDA_CHECK(cudaMalloc(&dev.const_f_buf, const_tot * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.const_f_buf, h.lsh_planes.data(), h.lsh_planes.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.const_f_buf + h.lsh_planes.size(), h.omega_u.data(), h.omega_u.size() * sizeof(float), cudaMemcpyHostToDevice));

        p.off_tile_y_preds = 0;
        p.off_tile_y_h2s = p.off_tile_y_preds + h.tile_y_preds.size();
        p.off_tile_pc_mses = p.off_tile_y_h2s + h.tile_y_h2s.size();
        p.off_tile_r = p.off_tile_pc_mses + h.tile_pc_mses.size();
        p.off_tile_r_laws = p.off_tile_r + h.tile_r.size();
        p.off_out_y1 = p.off_tile_r_laws + h.tile_r_laws.size();
        p.off_out_y2 = p.off_out_y1 + h.out_y_pred_1.size();
        p.off_out_yh2 = p.off_out_y2 + h.out_y_pred_2.size();
        p.off_out_meta = p.off_out_yh2 + h.out_y_h2.size();
        uint64_t scr_tot = p.off_out_meta + h.out_meta.size();
        CUDA_CHECK(cudaMalloc(&dev.scratch_buf, scr_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(dev.scratch_buf, 0, scr_tot * sizeof(float)));

        p.off_stream_x = 0;
        p.off_stream_c = p.off_stream_x + st.x_obs.size();
        p.off_stream_y = p.off_stream_c + st.c_obs.size();
        p.off_stream_mag = p.off_stream_y + st.y_obs.size();
        uint64_t sf_tot = p.off_stream_mag + st.consequence_mag.size();
        CUDA_CHECK(cudaMalloc(&dev.stream_f_buf, sf_tot * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dev.stream_f_buf + p.off_stream_x, st.x_obs.data(), st.x_obs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.stream_f_buf + p.off_stream_c, st.c_obs.data(), st.c_obs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.stream_f_buf + p.off_stream_y, st.y_obs.data(), st.y_obs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.stream_f_buf + p.off_stream_mag, st.consequence_mag.data(), st.consequence_mag.size() * sizeof(float), cudaMemcpyHostToDevice));

        p.off_stream_hi = 0;
        p.off_stream_hc = p.off_stream_hi + st.has_input.size();
        uint64_t si_tot = p.off_stream_hc + st.has_consequence.size();
        CUDA_CHECK(cudaMalloc(&dev.stream_i_buf, si_tot * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dev.stream_i_buf + p.off_stream_hi, st.has_input.data(), st.has_input.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dev.stream_i_buf + p.off_stream_hc, st.has_consequence.data(), st.has_consequence.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void download(BatchedHTLF& h) const {
        const uint64_t bnt = uint64_t(h.B) * uint64_t(h.NT);
        uint64_t unit_slice = bnt * TILE_W;
        CUDA_CHECK(cudaMemcpy(h.u_fast.data(), dev.unit_buf + p.off_u_fast, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.z_re.data(), dev.unit_buf + p.off_z_re, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.z_im.data(), dev.unit_buf + p.off_z_im, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.h_pc.data(), dev.unit_buf + p.off_h_pc, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.h_slow.data(), dev.unit_buf + p.off_h_slow, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.meta_tag.data(), dev.unit_buf + p.off_meta_tag, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.elig_prev.data(), dev.unit_buf + p.off_elig_prev, unit_slice * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.W_x.data(), dev.W_x, h.W_x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.W_c.data(), dev.W_c, h.W_c.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.W_y.data(), dev.W_y, h.W_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.alt_y.data(), dev.aux_buf + p.off_alt_y, h.alt_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.replay_x.data(), dev.aux_buf + p.off_replay_x, h.replay_x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.replay_c.data(), dev.aux_buf + p.off_replay_c, h.replay_c.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.replay_y.data(), dev.aux_buf + p.off_replay_y, h.replay_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.proto_x.data(), dev.meta_buf + p.off_proto_x, h.proto_x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.proto_c.data(), dev.meta_buf + p.off_proto_c, h.proto_c.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.g_tile.data(), dev.meta_buf + p.off_g_tile, h.g_tile.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.g_logits.data(), dev.meta_buf + p.off_g_logits, h.g_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.hyst_accum.data(), dev.meta_buf + p.off_hyst_accum, h.hyst_accum.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.link_w.data(), dev.meta_buf + p.off_link_w, h.link_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.scalars.data(), dev.meta_buf + p.off_scalars, h.scalars.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.pkt_real.data(), dev.pkt_buf + p.off_pkt_real, h.pkt_real.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.pkt_z_re.data(), dev.pkt_buf + p.off_pkt_z_re, h.pkt_z_re.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.pkt_z_im.data(), dev.pkt_buf + p.off_pkt_z_im, h.pkt_z_im.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.pkt_energy.data(), dev.pkt_buf + p.off_pkt_energy, h.pkt_energy.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.dirty_pkt_tiles.data(), dev.int_state_buf + p.off_dirty_pkt_tiles, h.dirty_pkt_tiles.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.dirty_pkt_count.data(), dev.int_state_buf + p.off_dirty_pkt_count, h.dirty_pkt_count.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.lsh_buckets.data(), dev.int_state_buf + p.off_lsh_buckets, h.lsh_buckets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.lsh_counts.data(), dev.int_state_buf + p.off_lsh_counts, h.lsh_counts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.active_tiles.data(), dev.int_state_buf + p.off_active_tiles, h.active_tiles.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.cold_cursor.data(), dev.int_state_buf + p.off_cold_cursor, h.cold_cursor.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.active_weights.data(), dev.active_weights, h.active_weights.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(h.out_y_pred_1.data(), dev.scratch_buf + p.off_out_y1, h.out_y_pred_1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.out_y_pred_2.data(), dev.scratch_buf + p.off_out_y2, h.out_y_pred_2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.out_y_h2.data(), dev.scratch_buf + p.off_out_yh2, h.out_y_h2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.out_meta.data(), dev.scratch_buf + p.off_out_meta, h.out_meta.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void free_all() {
        auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        cf(dev.unit_buf); cf(dev.W_x); cf(dev.W_c); cf(dev.W_y);
        cf(dev.aux_buf); cf(dev.meta_buf); cf(dev.links); cf(dev.pkt_buf);
        cf(dev.int_state_buf); cf(dev.active_weights); cf(dev.const_f_buf);
        cf(dev.scratch_buf); cf(dev.stream_f_buf); cf(dev.stream_i_buf);
    }

    double run_ticks(int start_tick, int n_ticks, bool per_tick_sync) {
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_ticks; ++i) {
            uint32_t tk = uint32_t(start_tick + i);
            htlf_route_kernel<<<p.B, TILE_W>>>(dev, p, tk);
            htlf_tile_step_kernel<<<p.B * p.K, TILE_W>>>(dev, p, tk);
            htlf_reduce_and_pkt_kernel<<<p.B, TILE_W>>>(dev, p, tk);
            if (per_tick_sync) CUDA_CHECK(cudaDeviceSynchronize());
        }
        if (!per_tick_sync) CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_ticks);
    }
};

struct CudaBenchRow {
    int n_tiles;
    int n_units;
    int batch_size;
    size_t total_alloc_bytes;
    size_t sparse_active_bytes;
    double cuda_batched_us;
    double cuda_sync_us;
    double cuda_m_tile_updates_s;
};

} // namespace

int main(int argc, char** argv) {
    int dev_id = 0;
    std::string out_json = "/mnt/work/so19/so19_cuda_res.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) dev_id = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_id < 0 || dev_id >= dev_count) {
        std::cerr << "Invalid CUDA device " << dev_id << " (count=" << dev_count << ")\n";
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(dev_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    std::cout << "CUDA Device " << dev_id << ": " << prop.name
              << " (sm_" << prop.major << prop.minor << ", SMs=" << prop.multiProcessorCount
              << ", VRAM=" << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB)\n";

    StreamData stream(230999ULL);

    // 1. Exact CPU <-> CUDA parity check across T=200 ticks
    ParityStats parity_infer{}, parity_plast{};
    {
        constexpr int P_TILES = 64;
        constexpr int P_BATCH = 16;
        constexpr int P_TICKS = 200;

        for (int plast = 0; plast <= 1; ++plast) {
            BatchedHTLF cpu_f, gpu_f;
            cpu_f.init(P_BATCH, P_TILES, 230501ULL + uint64_t(plast), false);
            gpu_f.init(P_BATCH, P_TILES, 230501ULL + uint64_t(plast), false);

            CudaHTLFWorkspace ws;
            ws.allocate_and_upload(gpu_f, stream, plast != 0);
            for (int t = 0; t < P_TICKS; ++t) cpu_f.step_batch(t, stream, plast != 0, nullptr);
            ws.run_ticks(0, P_TICKS, false);
            ws.download(gpu_f);
            ws.free_all();

            ParityStats ps = compare_htlf_states(cpu_f, gpu_f);
            if (plast == 0) parity_infer = ps;
            else parity_plast = ps;
            std::cout << "[Parity T=" << P_TICKS << ", NT=" << P_TILES << ", B=" << P_BATCH
                      << ", plasticity=" << (plast ? "ON" : "OFF") << "] "
                      << "max_abs_diff=" << std::scientific << std::setprecision(3) << ps.max_abs_diff
                      << " (out=" << ps.max_out_diff
                      << ", state=" << ps.max_state_diff
                      << ", weight=" << ps.max_weight_diff
                      << ", rms=" << ps.rms_diff
                      << ", floats=" << ps.compared_elements
                      << ", int_mismatches=" << ps.int_mismatches
                      << "/" << ps.compared_int_elements << ")\n";
        }
    }

    // 2. Scaling sweep: N_TILES = 16..2048, B = 1, 16, 64, 256 (both inference_only and plasticity_on)
    const int tile_scales[] = {16, 64, 256, 1024, 2048};
    const int batch_sizes[] = {1, 16, 64, 256};
    std::vector<CudaBenchRow> rows_infer, rows_plast;

    for (int plast = 0; plast <= 1; ++plast) {
        const bool allow_plast = (plast != 0);
        auto& target_rows = allow_plast ? rows_plast : rows_infer;

        std::cout << "\n=== CUDA Scaling Sweep [" << (allow_plast ? "plasticity_on" : "inference_only")
                  << "] (cuda:" << dev_id << " " << prop.name << ", K_ACTIVE=4, TILE_W=32) ===\n";
        std::cout << std::left << std::setw(6) << "NT" << std::setw(5) << "B"
                  << std::right << std::setw(9) << "AllocMB" << std::setw(9) << "ActMB"
                  << std::setw(11) << "CUDA_us" << std::setw(11) << "CUDASync"
                  << std::setw(12) << "GPU_MT/s" << "\n";

        for (int nt : tile_scales) {
            for (int bs : batch_sizes) {
                BatchedHTLF fg;
                bool fast_rep = (size_t(nt) * size_t(bs) > 4096);
                fg.init(bs, nt, 230701ULL, fast_rep);

                CudaHTLFWorkspace ws;
                ws.allocate_and_upload(fg, stream, allow_plast);

                int n_warm = (bs >= 64) ? 20 : 50;
                int n_ticks = (bs == 1) ? 500 : 300;
                int n_sync = (bs <= 16) ? 100 : 30;

                ws.run_ticks(0, n_warm, false);
                double cuda_batched_us = ws.run_ticks(n_warm, n_ticks, false);
                double cuda_sync_us = ws.run_ticks(n_warm + n_ticks, n_sync, true);
                ws.free_all();

                CudaBenchRow r{};
                r.n_tiles = nt;
                r.n_units = nt * TILE_W;
                r.batch_size = bs;
                r.total_alloc_bytes = fg.total_alloc_bytes();
                r.sparse_active_bytes = fg.active_bytes_per_tick();
                r.cuda_batched_us = cuda_batched_us;
                r.cuda_sync_us = cuda_sync_us;
                r.cuda_m_tile_updates_s = (double(bs) * double(fg.K)) / cuda_batched_us;
                target_rows.push_back(r);

                std::cout << std::left << std::setw(6) << nt << std::setw(5) << bs
                          << std::right << std::fixed
                          << std::setw(9) << std::setprecision(2) << (r.total_alloc_bytes / (1024.0 * 1024.0))
                          << std::setw(9) << std::setprecision(3) << (r.sparse_active_bytes / (1024.0 * 1024.0))
                          << std::setw(11) << std::setprecision(2) << cuda_batched_us
                          << std::setw(11) << cuda_sync_us
                          << std::setw(12) << std::setprecision(3) << r.cuda_m_tile_updates_s << "\n";
            }
        }
    }

    // Write JSON
    {
        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"device_id\": " << dev_id << ",\n";
        jf << "  \"device_name\": \"" << prop.name << "\",\n";
        jf << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n";
        jf << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
        jf << "  \"parity_inference_only\": {\"max_abs_diff\": " << std::scientific << parity_infer.max_abs_diff
           << ", \"max_out_diff\": " << parity_infer.max_out_diff
           << ", \"max_state_diff\": " << parity_infer.max_state_diff
           << ", \"max_weight_diff\": " << parity_infer.max_weight_diff
           << ", \"rms_diff\": " << parity_infer.rms_diff
           << ", \"compared_elements\": " << parity_infer.compared_elements
           << ", \"int_mismatches\": " << parity_infer.int_mismatches
           << ", \"compared_int_elements\": " << parity_infer.compared_int_elements << "},\n";
        jf << "  \"parity_plasticity_on\": {\"max_abs_diff\": " << parity_plast.max_abs_diff
           << ", \"max_out_diff\": " << parity_plast.max_out_diff
           << ", \"max_state_diff\": " << parity_plast.max_state_diff
           << ", \"max_weight_diff\": " << parity_plast.max_weight_diff
           << ", \"rms_diff\": " << parity_plast.rms_diff
           << ", \"compared_elements\": " << parity_plast.compared_elements
           << ", \"int_mismatches\": " << parity_plast.int_mismatches
           << ", \"compared_int_elements\": " << parity_plast.compared_int_elements << "},\n";
        jf << std::fixed;
        auto write_rows = [&](const char* key, const std::vector<CudaBenchRow>& rows, bool trailing_comma) {
            jf << "  \"" << key << "\": [\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& r = rows[i];
                jf << "    {\"n_tiles\": " << r.n_tiles << ", \"n_units\": " << r.n_units
                   << ", \"batch_size\": " << r.batch_size
                   << ", \"total_alloc_bytes\": " << r.total_alloc_bytes
                   << ", \"sparse_active_bytes\": " << r.sparse_active_bytes
                   << ", \"cuda_batched_us\": " << r.cuda_batched_us
                   << ", \"cuda_sync_us\": " << r.cuda_sync_us
                   << ", \"cuda_m_tile_updates_s\": " << r.cuda_m_tile_updates_s
                   << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
            }
            jf << "  ]" << (trailing_comma ? "," : "") << "\n";
        };
        write_rows("scaling_inference_only", rows_infer, true);
        write_rows("scaling_plasticity_on", rows_plast, false);
        jf << "}\n";
    }
    return 0;
}
