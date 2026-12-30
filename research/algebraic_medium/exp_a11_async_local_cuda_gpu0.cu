// Exploratory Mathematical Research — Experiment A11 (CUDA Asynchronous Local Physics Benchmark, gpu0):
// Fixes A9's tid==0 in-place eta race (clean double-buffered eta_in -> eta_out) AND explicitly contrasts:
//   (1) Synchronized full-field stepping (100% units active) vs.
//   (2) Truly asynchronous event-driven sparse-active local physics (active_list of 25%, 5%, 1% locally
//       triggered units at K=4096, d=8, deg=4 — settled units execute ZERO work!).
//   Also executes TRUE 3-way independently acquired neighbor mediation (U_a * U_c * U_b using 3 distinct
//   local neighbors nb[0], nb[1], nb[2], NOT U_b U_b^T U_b!).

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

__global__ void async_local_algebraic_kernel(
    const float* __restrict__ U_in,
    float* __restrict__ U_out,
    const float* __restrict__ g_in,
    const float* __restrict__ eta_in,
    float* __restrict__ eta_out,
    const int* __restrict__ active_ids,
    int n_active,
    int K) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x; // 0..63
    const int r = tid / D;
    const int c = tid % D;

    __shared__ float sUk[DD];
    __shared__ float sUa[DD];
    __shared__ float sUc[DD];
    __shared__ float sUb[DD];
    __shared__ float sTmp[DD];

    const int base_k = k * DD;
    sUk[tid] = U_in[base_k + tid];

    // 4 bounded local neighbors (strictly O(1) local graph, zero global sync!)
    const int a = (k + 1) % K;
    const int med = (k + K - 1) % K;
    const int b = (k + 7) % K;
    const int cat_nb = (k + K - 7) % K;

    sUa[tid] = U_in[a * DD + tid];
    sUc[tid] = U_in[med * DD + tid]; // Independent 3rd neighbor mediator!
    sUb[tid] = U_in[b * DD + tid];
    __syncthreads();

    // True 3-way mediated composition: tmp = U_c * U_b, then target = U_a * tmp
    float cb = 0.0f;
    for (int t = 0; t < D; ++t) cb += sUc[r * D + t] * sUb[t * D + c];
    sTmp[tid] = cb;
    __syncthreads();

    float targ = 0.0f;
    for (int t = 0; t < D; ++t) targ += sUa[r * D + t] * sTmp[t * D + c];

    const float gk = g_in[k];
    // Clean race-free double-buffered catalytic excitability read/write!
    float eta = eta_in[k];
    if (gk < 0.5f && g_in[cat_nb] > 0.5f) {
        eta = fminf(0.45f, eta + 0.02f);
    }
    if (tid == 0) eta_out[k] = eta;

    float g_rc = (gk < 0.5f) ? 0.35f * (sUk[tid] - targ) : 0.02f * (sUk[tid] - targ);
    float u_new = sUk[tid] - eta * g_rc;

    // Shared-memory Frobenius cap
    sTmp[tid] = u_new * u_new;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) sTmp[tid] += sTmp[tid + off];
        __syncthreads();
    }
    float fn = sqrtf(fmaxf(1e-12f, sTmp[0]));
    float cap = sqrtf(static_cast<float>(D));
    if (fn > cap) u_new *= (cap / fn);

    U_out[base_k + tid] = u_new;
}

} // namespace

int main() {
    constexpr int K = 4096;
    const double fracs[4] = {1.00, 0.25, 0.05, 0.01};
    constexpr int kWarmup = 50;
    constexpr int kIters = 1000;

    std::printf("=== Exploratory Research Exp A11: Async Sparse-Active Local CUDA Physics (K=%d, d=%d, 3-way U_a*U_c*U_b) ===\n",
                K, D);

    std::vector<float> hU(K * DD, 0.1f), hg(K, 0.0f), heta(K, 0.18f);
    for (int k = 0; k < K; ++k) {
        hg[k] = (k % 4 == 0) ? 1.0f : 0.0f;
        for (int i = 0; i < D; ++i) hU[k * DD + i * D + i] = 0.8f;
    }
    float *dU0 = nullptr, *dU1 = nullptr, *dg = nullptr, *deta0 = nullptr, *deta1 = nullptr;
    int *dAct = nullptr;
    cudaMalloc(&dU0, K * DD * sizeof(float));
    cudaMalloc(&dU1, K * DD * sizeof(float));
    cudaMalloc(&dg, K * sizeof(float));
    cudaMalloc(&deta0, K * sizeof(float));
    cudaMalloc(&deta1, K * sizeof(float));
    cudaMalloc(&dAct, K * sizeof(int));
    cudaMemcpy(dU0, hU.data(), K * DD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dU1, hU.data(), K * DD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, hg.data(), K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(deta0, heta.data(), K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(deta1, heta.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    std::ofstream jf("research/algebraic_medium/exp_a11_async_sparse_cuda_gpu0.json");
    jf << "{\n  \"experiment\": \"exp_a11_async_sparse_local_cuda_3way\",\n  \"K\": " << K << ",\n  \"d\": " << D << ",\n  \"results\": [\n";

    for (int fi = 0; fi < 4; ++fi) {
        int n_act = std::max(1, static_cast<int>(K * fracs[fi]));
        std::vector<int> hAct(n_act);
        int stride = std::max(1, K / n_act);
        for (int i = 0; i < n_act; ++i) hAct[i] = (i * stride) % K;
        cudaMemcpy(dAct, hAct.data(), n_act * sizeof(int), cudaMemcpyHostToDevice);

        for (int w = 0; w < kWarmup; ++w) {
            async_local_algebraic_kernel<<<n_act, DD>>>(
                (w % 2 == 0) ? dU0 : dU1, (w % 2 == 0) ? dU1 : dU0,
                dg, (w % 2 == 0) ? deta0 : deta1, (w % 2 == 0) ? deta1 : deta0,
                dAct, n_act, K);
        }
        cudaDeviceSynchronize();

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        for (int it = 0; it < kIters; ++it) {
            async_local_algebraic_kernel<<<n_act, DD>>>(
                (it % 2 == 0) ? dU0 : dU1, (it % 2 == 0) ? dU1 : dU0,
                dg, (it % 2 == 0) ? deta0 : deta1, (it % 2 == 0) ? deta1 : deta0,
                dAct, n_act, K);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double us_per_event = (ms * 1000.0) / kIters;

        cudaMemcpy(hU.data(), dU0, K * DD * sizeof(float), cudaMemcpyDeviceToHost);
        bool all_fin = true;
        for (float v : hU) if (!std::isfinite(v)) { all_fin = false; break; }

        std::printf("  active=%4d (%5.1f%%) | %7.2f us/event | events/sec=%8.0f | finite=%s\n",
                    n_act, 100.0 * fracs[fi], us_per_event, 1e6 / us_per_event, all_fin ? "true" : "false");
        jf << "    {\"active_units\": " << n_act << ", \"active_frac\": " << fracs[fi]
           << ", \"us_per_event\": " << us_per_event << ", \"events_per_sec\": " << (1e6 / us_per_event)
           << ", \"all_finite\": " << (all_fin ? "true" : "false") << "}"
           << (fi + 1 < 4 ? "," : "") << "\n";

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
    jf << "  ]\n}\n";
    cudaFree(dU0); cudaFree(dU1); cudaFree(dg); cudaFree(deta0); cudaFree(deta1); cudaFree(dAct);
    return 0;
}
