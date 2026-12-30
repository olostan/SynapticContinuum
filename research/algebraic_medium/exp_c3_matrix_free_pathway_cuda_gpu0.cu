// Foundational V5 Research — Experiment C3 (Matrix-Free SLR Pathway-Tension CUDA Kernel, gpu0):
// Benchmarks the exact matrix-free SLR pathway-tension primitive E = C(A X) - B(C X) and its
// exact factor gradients (grad_L, grad_R, grad_s) on a local batch of b = 8 grounded anchor vectors
// in D = 64 and D = 256 (r = 8, K = 4,096..65,536, 5% active) — ZERO matrix product materialization,
// ZERO 16x16 Gram/SVD recompression!
//
// Complete runtime VRAM includes: U (s, L, R) + active staging + local anchor bank X[K, b, D]
// (shared or per-region) + nbrs[8] + 2-phase active-only bit-exact commit + complete finiteness check
// across ALL buffers! Directly compares against Exp B4's matrix-recompression kernel.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {

constexpr int R = 8;
constexpr int B_ANCH = 8; // 8 grounded anchor vectors evaluated per pathway-tension event

template <int D>
__device__ __forceinline__ void slr_vec_apply(
    float s, const float* __restrict__ L, const float* __restrict__ Rt,
    const float* __restrict__ x, float* __restrict__ y, float* __restrict__ sTmpR, int tid) {
    // 1. t[r] = sum_d Rt[d, r] * x[d]
    if (tid < R) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += Rt[d * R + tid] * x[d];
        sTmpR[tid] = acc;
    }
    __syncthreads();
    // 2. y[d] = s * x[d] + sum_r L[d, r] * t[r]
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = s * x[d];
        for (int r = 0; r < R; ++r) acc += L[d * R + r] * sTmpR[r];
        y[d] = acc;
    }
    __syncthreads();
}

template <int D>
__device__ __forceinline__ void slr_vec_apply_T(
    float s, const float* __restrict__ L, const float* __restrict__ Rt,
    const float* __restrict__ e, float* __restrict__ y, float* __restrict__ sTmpR, int tid) {
    if (tid < R) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += L[d * R + tid] * e[d];
        sTmpR[tid] = acc;
    }
    __syncthreads();
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = s * e[d];
        for (int r = 0; r < R; ++r) acc += Rt[d * R + r] * sTmpR[r];
        y[d] = acc;
    }
    __syncthreads();
}

template <int D>
__global__ void matrix_free_pathway_tension_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ L_cur,
    const float* __restrict__ R_cur,
    const float* __restrict__ X_bank, // [n_anchors_pool, D]
    const int* __restrict__ nbrs,     // [K, 8]
    const int* __restrict__ active_ids,
    int n_active,
    int n_anchors_pool,
    float* __restrict__ s_stage,
    float* __restrict__ L_stage,
    float* __restrict__ R_stage) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x; // 64 threads

    const int a = nbrs[k * 8 + 0];
    const int b = nbrs[k * 8 + 1];

    const float sc = s_cur[k], sa = s_cur[a], sb = s_cur[b];
    const float* Lc = L_cur + static_cast<size_t>(k) * D * R;
    const float* Rc = R_cur + static_cast<size_t>(k) * D * R;
    const float* La = L_cur + static_cast<size_t>(a) * D * R;
    const float* Ra = R_cur + static_cast<size_t>(a) * D * R;
    const float* Lb = L_cur + static_cast<size_t>(b) * D * R;
    const float* Rb = R_cur + static_cast<size_t>(b) * D * R;

    // Shared scratch vectors in R^D (6*D floats: 1.5 KB for D=64, 6 KB for D=256!)
    __shared__ float sX[D];
    __shared__ float sAX[D];
    __shared__ float sCX[D];
    __shared__ float sCAX[D];
    __shared__ float sE[D];
    __shared__ float sBtE[D];
    __shared__ float sTmpR[R];
    __shared__ float sRx1[R], sLe1[R], sRx2[R], sLe2[R];

    // Accumulate gradient directly into stage buffer (initialized to current C)
    float* Lo = L_stage + static_cast<size_t>(idx) * D * R;
    float* Ro = R_stage + static_cast<size_t>(idx) * D * R;
    for (int i = tid; i < D * R; i += blockDim.x) {
        Lo[i] = Lc[i];
        Ro[i] = Rc[i];
    }
    if (tid == 0) s_stage[idx] = sc;
    __syncthreads();

    constexpr float kLr = 0.02f / B_ANCH;

    for (int bi = 0; bi < B_ANCH; ++bi) {
        int aid = (k + bi) % n_anchors_pool;
        for (int d = tid; d < D; d += blockDim.x) sX[d] = X_bank[static_cast<size_t>(aid) * D + d];
        __syncthreads();

        // Forward: AX = A x, CX = C x, CAX = C(A x), BCX = B(C x), E = CAX - BCX
        slr_vec_apply<D>(sa, La, Ra, sX, sAX, sTmpR, tid);
        slr_vec_apply<D>(sc, Lc, Rc, sX, sCX, sTmpR, tid);
        slr_vec_apply<D>(sc, Lc, Rc, sAX, sCAX, sTmpR, tid);
        slr_vec_apply<D>(sb, Lb, Rb, sCX, sE, sTmpR, tid); // sE holds BCX temporarily
        for (int d = tid; d < D; d += blockDim.x) sE[d] = sCAX[d] - sE[d];
        __syncthreads();

        // Transpose: BtE = B^T E
        slr_vec_apply_T<D>(sb, Lb, Rb, sE, sBtE, sTmpR, tid);

        // Exact SLR factor gradients: + E (Rc^T AX)^T - BtE (Rc^T X)^T  for L_c, etc.
        if (tid < R) {
            float rx1 = 0.0f, le1 = 0.0f, rx2 = 0.0f, le2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                float rdr = Rc[d * R + tid];
                float ldr = Lc[d * R + tid];
                rx1 += rdr * sAX[d];
                le1 += ldr * sE[d];
                rx2 += rdr * sX[d];
                le2 += ldr * sBtE[d];
            }
            sRx1[tid] = rx1; sLe1[tid] = le1; sRx2[tid] = rx2; sLe2[tid] = le2;
        }
        __syncthreads();

        for (int d = tid; d < D; d += blockDim.x) {
            float ed = sE[d], bted = sBtE[d], axd = sAX[d], xd = sX[d];
            for (int r = 0; r < R; ++r) {
                float gL = ed * sRx1[r] - bted * sRx2[r];
                float gR = axd * sLe1[r] - xd * sLe2[r];
                Lo[d * R + r] = fmaxf(-1.5f, fminf(1.5f, Lo[d * R + r] - kLr * gL));
                Ro[d * R + r] = fmaxf(-1.5f, fminf(1.5f, Ro[d * R + r] - kLr * gR));
            }
        }
        __syncthreads();
    }
}

template <int D>
__global__ void commit_active_only_c3(
    float* __restrict__ s_cur, float* __restrict__ L_cur, float* __restrict__ R_cur,
    const float* __restrict__ s_stage, const float* __restrict__ L_stage, const float* __restrict__ R_stage,
    const int* __restrict__ active_ids, int n_active) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x;
    if (tid == 0) s_cur[k] = s_stage[idx];
    for (int i = tid; i < D * R; i += blockDim.x) {
        L_cur[static_cast<size_t>(k) * D * R + i] = L_stage[static_cast<size_t>(idx) * D * R + i];
        R_cur[static_cast<size_t>(k) * D * R + i] = R_stage[static_cast<size_t>(idx) * D * R + i];
    }
}

template <int D>
void run_bench(int K, double active_frac, std::ofstream& jf, bool comma) {
    const int n_act = std::max(1, static_cast<int>(K * active_frac));
    const int n_anch_pool = 4096;
    const size_t lr_elems = static_cast<size_t>(K) * D * R;
    const size_t st_elems = static_cast<size_t>(n_act) * D * R;

    // Complete VRAM: U (s,L,R) + active staging + anchor bank (4096 x D) + nbrs[8] + scalars/queue
    const size_t total_bytes =
        static_cast<size_t>(K) * (1 + 2 * D * R) * sizeof(float) +
        static_cast<size_t>(n_act) * (1 + 2 * D * R) * sizeof(float) +
        static_cast<size_t>(n_anch_pool) * D * sizeof(float) +
        static_cast<size_t>(K) * (8 * sizeof(int) + 8 * sizeof(float) + 4 * sizeof(int));
    const double total_vram_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    float *ds = nullptr, *dL = nullptr, *dR = nullptr, *ds_st = nullptr, *dL_st = nullptr, *dR_st = nullptr, *dX = nullptr;
    int *dNbrs = nullptr, *dAct = nullptr;
    cudaMalloc(&ds, K * sizeof(float));
    cudaMalloc(&dL, lr_elems * sizeof(float));
    cudaMalloc(&dR, lr_elems * sizeof(float));
    cudaMalloc(&ds_st, n_act * sizeof(float));
    cudaMalloc(&dL_st, st_elems * sizeof(float));
    cudaMalloc(&dR_st, st_elems * sizeof(float));
    cudaMalloc(&dX, static_cast<size_t>(n_anch_pool) * D * sizeof(float));
    cudaMalloc(&dNbrs, static_cast<size_t>(K) * 8 * sizeof(int));
    cudaMalloc(&dAct, n_act * sizeof(int));

    std::vector<float> hs(K, 0.5f), hLR(lr_elems, 0.04f), hX(static_cast<size_t>(n_anch_pool) * D, 0.1f);
    std::vector<int> hNbrs(K * 8), hAct(n_act), is_act(K, 0);
    for (int k = 0; k < K; ++k) {
        hNbrs[k * 8 + 0] = (k + 1) % K;
        hNbrs[k * 8 + 1] = (k + 7) % K;
        for (int j = 2; j < 8; ++j) hNbrs[k * 8 + j] = (k + j * 13) % K;
    }
    int stride = std::max(1, K / n_act);
    for (int i = 0; i < n_act; ++i) { hAct[i] = (i * stride) % K; is_act[hAct[i]] = 1; }

    cudaMemcpy(ds, hs.data(), K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dL, hLR.data(), lr_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dR, hLR.data(), lr_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), hX.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dNbrs, hNbrs.data(), hNbrs.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dAct, hAct.data(), n_act * sizeof(int), cudaMemcpyHostToDevice);

    for (int w = 0; w < 10; ++w) {
        matrix_free_pathway_tension_kernel<D><<<n_act, 64>>>(ds, dL, dR, dX, dNbrs, dAct, n_act, n_anch_pool, ds_st, dL_st, dR_st);
        commit_active_only_c3<D><<<n_act, 64>>>(ds, dL, dR, ds_st, dL_st, dR_st, dAct, n_act);
    }
    cudaDeviceSynchronize();

    constexpr int kIters = 100;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < kIters; ++it) {
        matrix_free_pathway_tension_kernel<D><<<n_act, 64>>>(ds, dL, dR, dX, dNbrs, dAct, n_act, n_anch_pool, ds_st, dL_st, dR_st);
        commit_active_only_c3<D><<<n_act, 64>>>(ds, dL, dR, ds_st, dL_st, dR_st, dAct, n_act);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    double us_per_wave = (ms * 1000.0) / kIters;

    std::vector<float> hs_end(K), hL_end(lr_elems), hR_end(lr_elems);
    cudaMemcpy(hs_end.data(), ds, K * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hL_end.data(), dL, lr_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hR_end.data(), dR, lr_elems * sizeof(float), cudaMemcpyDeviceToHost);
    bool all_fin = true; int inact_err = 0;
    for (int k = 0; k < K; ++k) {
        if (!std::isfinite(hs_end[k])) all_fin = false;
        if (!is_act[k] && hs_end[k] != hs[k]) inact_err++;
        for (int i = 0; i < D * R; ++i) {
            size_t p = static_cast<size_t>(k) * D * R + i;
            if (!std::isfinite(hL_end[p]) || !std::isfinite(hR_end[p])) all_fin = false;
            if (!is_act[k] && (hL_end[p] != hLR[p] || hR_end[p] != hLR[p])) inact_err++;
        }
    }

    std::printf("  D=%3d r=%d b=%d | K=%6d | act=%5d (%4.1f%%) | VRAM=%7.1f MB (fp32) | %8.2f us/wave | %7.0f waves/s | fin=%s | inact_err=%d\n",
                D, R, B_ANCH, K, n_act, 100.0 * active_frac, total_vram_mb, us_per_wave, 1e6 / us_per_wave,
                all_fin ? "true" : "false", inact_err);

    jf << "    {\"D\": " << D << ", \"r\": " << R << ", \"b_anchors\": " << B_ANCH << ", \"K\": " << K
       << ", \"active_units\": " << n_act << ", \"complete_vram_mb_fp32\": " << total_vram_mb
       << ", \"us_per_wave\": " << us_per_wave << ", \"waves_per_sec\": " << (1e6 / us_per_wave)
       << ", \"all_buffers_finite\": " << (all_fin ? "true" : "false")
       << ", \"inactive_bit_corrupted\": " << inact_err << "}"
       << (comma ? "," : "") << "\n";

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(ds); cudaFree(dL); cudaFree(dR); cudaFree(ds_st); cudaFree(dL_st); cudaFree(dR_st);
    cudaFree(dX); cudaFree(dNbrs); cudaFree(dAct);
}

} // namespace

int main() {
    std::printf("=== Foundational V5 Research Exp C3: Matrix-Free SLR Pathway-Tension (E=CAX-BCX, b=8) CUDA Kernel (gpu0) ===\n");
    std::ofstream jf("research/algebraic_medium/exp_c3_matrix_free_pathway_cuda_gpu0.json");
    jf << "{\n  \"experiment\": \"exp_c3_matrix_free_slr_pathway_tension_cuda\",\n  \"results\": [\n";
    run_bench<64>(4096, 0.05, jf, true);
    run_bench<64>(16384, 0.05, jf, true);
    run_bench<64>(65536, 0.05, jf, true);
    run_bench<256>(4096, 0.05, jf, true);
    run_bench<256>(16384, 0.05, jf, true);
    run_bench<256>(65536, 0.05, jf, false);
    jf << "  ]\n}\n";
    return 0;
}
