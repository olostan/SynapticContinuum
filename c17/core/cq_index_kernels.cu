// Campaign 17 — Continuum-Q (DETF)
// Module 3: VRAM-resident LSH Spatial/Spectral Index & Double-Buffered Queue Kernels (<180 lines).
// Replaces C16's O(M*K*D) full neighbor scan with GPU-resident LSH bucket lookup.

#include "cq_types.hpp"
#include "cq_math.cuh"
#include <cuda_runtime.h>

namespace cq {

__device__ inline int compute_lsh_bucket(const float* x, const float* lsh_proj) {
    int b = 0;
    for (int h = 0; h < 6; ++h) {
        float s = vdot(x, &lsh_proj[h * D]);
        if (s >= 0.0f) b |= (1 << h);
    }
    return b & (HASH_BUCKETS - 1);
}

// Rebuild GPU-resident LSH buckets + compact active-chart list from active empirical charts in VRAM
__global__ void k_cq_clear_buckets(CQDeviceState st) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < HASH_BUCKETS) st.bucket_cnt[b] = 0;
    if (b == 0) *st.num_active = 0;
}

__global__ void k_cq_insert_buckets(CQDeviceState st) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= st.K) return;
    if (st.role[k] != CHART_EMPIRICAL) return;
    int apos = atomicAdd(st.num_active, 1);
    if (apos < st.K) st.active_ids[apos] = k;
    int b = compute_lsh_bucket(&st.center[k * D], st.lsh_proj);
    int pos = atomicAdd(&st.bucket_cnt[b], 1);
    if (pos < BUCKET_CAP) {
        st.bucket_ids[b * BUCKET_CAP + pos] = k;
    }
}

// Sub-quadratic neighbor update: each chart scans ONLY its own LSH bucket + 6 1-bit Hamming neighbor buckets!
__global__ void k_cq_update_neighbors_lsh(CQDeviceState st) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= st.K || st.role[k] != CHART_EMPIRICAL) return;

    const float* ck = &st.center[k * D];
    int b0 = compute_lsh_bucket(ck, st.lsh_proj);

    int best_id[MAX_NBR];
    float best_d2[MAX_NBR];
    int cnt = 0;

    // Probe primary bucket + 6 single-bit-flipped buckets (7 buckets total -> O(7 * BUCKET_CAP) = O(1) w.r.t. K!)
    for (int p = 0; p < 7; ++p) {
        int b = (p == 0) ? b0 : (b0 ^ (1 << (p - 1)));
        int bc = st.bucket_cnt[b];
        if (bc > BUCKET_CAP) bc = BUCKET_CAP;
        for (int i = 0; i < bc; ++i) {
            int j = st.bucket_ids[b * BUCKET_CAP + i];
            if (j == k || j < 0 || j >= st.K || st.role[j] != CHART_EMPIRICAL) continue;
            float d2 = vdist2(ck, &st.center[j * D]);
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
    }
    // Sort ascending by distance
    for (int i = 0; i < cnt; ++i) {
        for (int j = i + 1; j < cnt; ++j) {
            if (best_d2[j] < best_d2[i]) {
                float td = best_d2[i]; best_d2[i] = best_d2[j]; best_d2[j] = td;
                int ti = best_id[i]; best_id[i] = best_id[j]; best_id[j] = ti;
            }
        }
    }
    st.nbr_cnt[k] = cnt;
    for (int i = 0; i < cnt; ++i) st.nbr_ids[k * MAX_NBR + i] = best_id[i];
}

// Swap GPU-resident double-buffered queues (zero host round-trip!)
__global__ void k_cq_swap_queues(CQDeviceState st) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int n = *st.q_next_len;
        if (n > st.K) n = st.K;
        *st.q_curr_len = n;
        *st.q_next_len = 0;
        for (int i = 0; i < n; ++i) {
            int cid = st.q_next[i];
            st.q_curr[i] = cid;
            if (cid >= 0 && cid < st.K) st.in_q_next[cid] = 0;
        }
    }
}

__global__ void k_cq_enqueue_one(CQDeviceState st, int cid) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && cid >= 0 && cid < st.K) {
        if (st.in_q_next[cid] == 0) {
            st.in_q_next[cid] = 1;
            int pos = atomicAdd(st.q_next_len, 1);
            if (pos < st.K) st.q_next[pos] = cid;
        }
    }
}

// Host launch wrappers
void launch_cq_rebuild_index(const CQDeviceState& st, cudaStream_t stream) {
    k_cq_clear_buckets<<<1, HASH_BUCKETS, 0, stream>>>(st);
    int blocks = (st.K + 127) / 128;
    k_cq_insert_buckets<<<blocks, 128, 0, stream>>>(st);
    k_cq_update_neighbors_lsh<<<blocks, 128, 0, stream>>>(st);
}

void launch_cq_swap_queues(const CQDeviceState& st, cudaStream_t stream) {
    k_cq_swap_queues<<<1, 1, 0, stream>>>(st);
}

void launch_cq_enqueue_one(const CQDeviceState& st, int cid, cudaStream_t stream) {
    k_cq_enqueue_one<<<1, 1, 0, stream>>>(st, cid);
}

} // namespace cq
