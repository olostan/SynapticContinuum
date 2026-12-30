// Exploratory Mathematical Research — Experiment A9 (CUDA GPU Scalability Prototype, gpu0):
// Uniform Single-Kernel Sparse-Neighborhood Reflexive Algebraic Medium (K = 64..4096, d = 8, deg = 4)
//
// Tests Valentyn's hardware-scalability hypothesis:
//   Each block/warp owns local algebraic units U_k in R^{8x8} (64 floats = 256 bytes, L1/register-resident!),
//   interacting ONLY with its 4 sparse local neighbors (zero global cognitive synchronization!):
//     - Local bilinear mediated composition U_a * P_b * U_b
//     - Local lateral redundancy repulsion
//     - Local non-cloning catalytic excitability modulation
//     - Soft spectral bound step
//   Measures exact GPU wall-clock microseconds/sweep across K in {64, 256, 1024, 4096} on RTX 3080 Ti (sm_86).

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {

constexpr int D = 8;
constexpr int DD = D * D;
constexpr int DEG = 4;

__global__ void algebraic_field_step_kernel(
    const float* __restrict__ U_in,
    float* __restrict__ U_out,
    const float* __restrict__ g_in,
    float* __restrict__ eta_io,
    int K) {
    // 1 block of 64 threads = 1 algebraic unit U_k (1 thread per matrix entry (r, c)!)
    const int k = blockIdx.x;
    if (k >= K) return;
    const int tid = threadIdx.x; // 0..63
    const int r = tid / D;
    const int c = tid % D;

    __shared__ float sUk[DD];
    __shared__ float sUa[DD];
    __shared__ float sUb[DD];
    __shared__ float sPb[DD];
    __shared__ float sGrad[DD];

    const int base_k = k * DD;
    sUk[tid] = U_in[base_k + tid];
    sGrad[tid] = 0.0f;
    __syncthreads();

    // Sparse local neighborhood (degree 4, strictly O(1) per unit!)
    const int nb[DEG] = {
        (k + 1) % K,
        (k + K - 1) % K,
        (k + 7) % K,
        (k + K - 7) % K
    };

    const float gk = g_in[k];
    float eta = eta_io[k];

    // Local mediated algebraic interaction U_a * (U_b * U_b^T) * U_b using 2 local neighbors (nb[0], nb[1])
    const int a = nb[0];
    const int b = nb[1];
    sUa[tid] = U_in[a * DD + tid];
    sUb[tid] = U_in[b * DD + tid];
    __syncthreads();

    // P_b = U_b * U_b^T (1 thread computes 1 entry (r, c)!)
    float pb_rc = 0.0f;
    for (int t = 0; t < D; ++t) pb_rc += sUb[r * D + t] * sUb[c * D + t];
    sPb[tid] = pb_rc;
    __syncthreads();

    // tmp = P_b * U_b (reuse sUb after sync? No, compute directly into register, then sync via sGrad)
    float pbu_rc = 0.0f;
    for (int t = 0; t < D; ++t) pbu_rc += sPb[r * D + t] * sUb[t * D + c];
    sGrad[tid] = pbu_rc;
    __syncthreads();

    // target = U_a * (P_b * U_b)
    float targ_rc = 0.0f;
    for (int t = 0; t < D; ++t) targ_rc += sUa[r * D + t] * sGrad[t * D + c];

    // Local gradient: (U_k - target) + lateral repulsion from nb[2]
    float g_rc = (gk < 0.5f) ? 0.35f * (sUk[tid] - targ_rc) : 0.02f * (sUk[tid] - targ_rc);
    float u_nb2 = U_in[nb[2] * DD + tid];
    g_rc += 0.05f * u_nb2;

    // Non-cloning catalytic excitability boost from grounded neighbor nb[3]
    if (tid == 0 && gk < 0.5f && g_in[nb[3]] > 0.5f) {
        eta = fminf(0.45f, eta + 0.02f);
        eta_io[k] = eta;
    }

    // Local update + gentle Frobenius soft cap
    float u_new = sUk[tid] - eta * g_rc;
    // Fast per-unit Frobenius norm reduction in shared memory
    sGrad[tid] = u_new * u_new;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) sGrad[tid] += sGrad[tid + off];
        __syncthreads();
    }
    float fn = sqrtf(fmaxf(1e-12f, sGrad[0]));
    float cap = sqrtf(static_cast<float>(D));
    if (fn > cap) u_new *= (cap / fn);

    U_out[base_k + tid] = u_new;
}

} // namespace

int main() {
    const int Ks[4] = {64, 256, 1024, 4096};
    constexpr int kWarmup = 50;
    constexpr int kIters = 1000;

    std::printf("=== Exploratory Research Exp A9: Uniform CUDA Kernel Scaling (d=%d, deg=%d, RTX 3080 Ti) ===\n", D, DEG);
    std::ofstream jf("research/algebraic_medium/exp_a9_cuda_scaling_gpu0.json");
    jf << "{\n  \"experiment\": \"exp_a9_cuda_algebraic_field_scaling\",\n  \"d\": " << D << ",\n  \"deg\": " << DEG << ",\n  \"results\": [\n";

    for (int ki = 0; ki < 4; ++ki) {
        int K = Ks[ki];
        std::vector<float> hU(K * DD, 0.1f), hg(K, 0.0f), heta(K, 0.18f);
        for (int k = 0; k < K; ++k) {
            hg[k] = (k % 4 == 0) ? 1.0f : 0.0f;
            for (int i = 0; i < D; ++i) hU[k * DD + i * D + i] = 0.8f;
        }
        float *dU0 = nullptr, *dU1 = nullptr, *dg = nullptr, *deta = nullptr;
        cudaMalloc(&dU0, K * DD * sizeof(float));
        cudaMalloc(&dU1, K * DD * sizeof(float));
        cudaMalloc(&dg, K * sizeof(float));
        cudaMalloc(&deta, K * sizeof(float));
        cudaMemcpy(dU0, hU.data(), K * DD * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dg, hg.data(), K * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(deta, heta.data(), K * sizeof(float), cudaMemcpyHostToDevice);

        for (int w = 0; w < kWarmup; ++w) {
            algebraic_field_step_kernel<<<K, DD>>>((w % 2 == 0) ? dU0 : dU1, (w % 2 == 0) ? dU1 : dU0, dg, deta, K);
        }
        cudaDeviceSynchronize();

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        for (int it = 0; it < kIters; ++it) {
            algebraic_field_step_kernel<<<K, DD>>>((it % 2 == 0) ? dU0 : dU1, (it % 2 == 0) ? dU1 : dU0, dg, deta, K);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double us_per_sweep = (ms * 1000.0) / kIters;
        double ns_per_unit = (us_per_sweep * 1000.0) / K;

        cudaMemcpy(hU.data(), dU0, K * DD * sizeof(float), cudaMemcpyDeviceToHost);
        bool all_fin = true;
        for (float v : hU) if (!std::isfinite(v)) { all_fin = false; break; }

        std::printf("  K=%4d | %7.2f us/sweep | %6.2f ns/unit | sweeps/sec=%8.0f | finite=%s\n",
                    K, us_per_sweep, ns_per_unit, 1e6 / us_per_sweep, all_fin ? "true" : "false");
        jf << "    {\"K\": " << K << ", \"us_per_sweep\": " << us_per_sweep
           << ", \"ns_per_unit\": " << ns_per_unit
           << ", \"sweeps_per_sec\": " << (1e6 / us_per_sweep)
           << ", \"all_finite\": " << (all_fin ? "true" : "false") << "}"
           << (ki + 1 < 4 ? "," : "") << "\n";

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(dU0); cudaFree(dU1); cudaFree(dg); cudaFree(deta);
    }
    jf << "  ]\n}\n";
    return 0;
}
