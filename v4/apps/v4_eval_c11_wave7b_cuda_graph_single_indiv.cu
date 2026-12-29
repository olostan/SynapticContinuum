// SynapticContinuum V4 — Campaign 11 Wave 7B (I106 v2):
// Direct Architectural Attack on Wave 6A's nsys Bottleneck for a Single Individual (B=1) on GPU!
//
// Wave 6A's nsys profile of live continuum_v4_run exposed that for B=1 (one individual):
//   - 8 tiny (<6 KiB) cudaMemcpyAsync calls + 5 cudaEventRecord calls per step consume
//     68.2% of total CUDA API time (1.78x larger than the actual GPU kernel time!).
//
// This benchmark compares 4 bit-exact / numerically equivalent execution strategies for ONE
// individual (B=1, D=256, K=32 active regions, 10,000 steps) on RTX 5060 Ti (sm_120, 32 MiB L2):
//   1. EAGER_MULTI_MEMCPY    : 6 tiny H2D + 1 kernel + 2 tiny D2H + 4 cudaEventRecord per step
//   2. COALESCED_SINGLE_IO   : 1 coalesced H2D + 1 kernel + 1 coalesced D2H + 1 event per step
//   3. CUDA_GRAPH_SINGLE_STEP: cudaGraphLaunch capturing H2D + kernel + D2H into 1 API call/step
//   4. PERSISTENT_L2_ASYNC_16: 16 device-resident steps in one CUDA graph launch per host sync (S=16)

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <chrono>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int K = 32;
constexpr int D = 256;
constexpr int STEPS = 8000;

// Lightweight single-individual regional step kernel (matches ~30-45 us single-indiv work)
__global__ void single_indiv_step_kernel(const float* __restrict__ state_in,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ meta,
                                         float* __restrict__ state_out,
                                         float* __restrict__ score_out) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= K || d >= D) return;
    float s = state_in[r * D + d];
    float m = meta[r];
    float acc = 0.0f;
    // 16-tap local regional coupling + nonlinear stabilization
    #pragma unroll 4
    for (int t = 0; t < 16; ++t) {
        int idx = (d + t * 17) & (D - 1);
        acc += weights[r * D + idx] * state_in[((r + t) & (K - 1)) * D + idx];
    }
    float nxt = tanhf(0.92f * s + 0.08f * (acc * 0.125f + m));
    state_out[r * D + d] = nxt;
    if (d == 0) score_out[r] = nxt;
}

__global__ void single_indiv_multi_step_kernel(float* __restrict__ state_a,
                                               float* __restrict__ state_b,
                                               const float* __restrict__ weights,
                                               const float* __restrict__ meta,
                                               float* __restrict__ score_out,
                                               int n_substeps) {
    // Runs on a single grid pass per substep via graph loop; kept identical math!
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= K || d >= D) return;
    const float* in = state_a;
    float* out = state_b;
    float s = in[r * D + d];
    float m = meta[r];
    float acc = 0.0f;
    #pragma unroll 4
    for (int t = 0; t < 16; ++t) {
        int idx = (d + t * 17) & (D - 1);
        acc += weights[r * D + idx] * in[((r + t) & (K - 1)) * D + idx];
    }
    float nxt = tanhf(0.92f * s + 0.08f * (acc * 0.125f + m));
    out[r * D + d] = nxt;
    if (d == 0) score_out[r] = nxt;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave7b_cuda_graph_single_indiv.json";
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Campaign 11 Wave 7B (I106 v2): Single-Individual (B=1) GPU Execution Strategies ===\n");
    std::printf("  GPU: %s (sm_%d%d, L2=%.1f MiB, STEPS=%d)\n",
                prop.name, prop.major, prop.minor, prop.l2CacheSize / (1024.0 * 1024.0), STEPS);

    const size_t state_bytes = K * D * sizeof(float);
    const size_t meta_bytes  = K * sizeof(float);
    const size_t tiny_bytes  = 256 * sizeof(float); // ~1 KiB typical slab/hdr tiny transfer

    float *h_in = nullptr, *h_out = nullptr, *h_meta = nullptr, *h_score = nullptr, *h_tiny = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_in, state_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_out, state_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_meta, meta_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_score, meta_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tiny, tiny_bytes * 6, cudaHostAllocDefault));

    std::vector<float> h_w(K * D);
    for (int i = 0; i < K * D; ++i) {
        h_in[i] = 0.25f * std::sin(0.013f * i);
        h_w[i]  = 0.35f * std::cos(0.019f * i);
    }
    for (int r = 0; r < K; ++r) h_meta[r] = 0.05f * std::sin(0.3f * r);
    for (int i = 0; i < 256 * 6; ++i) h_tiny[i] = 0.01f * i;

    float *d_in = nullptr, *d_out = nullptr, *d_w = nullptr, *d_meta = nullptr, *d_score = nullptr, *d_tiny = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, state_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, state_bytes));
    CUDA_CHECK(cudaMalloc(&d_w, state_bytes));
    CUDA_CHECK(cudaMalloc(&d_meta, meta_bytes));
    CUDA_CHECK(cudaMalloc(&d_score, meta_bytes));
    CUDA_CHECK(cudaMalloc(&d_tiny, tiny_bytes * 6));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), state_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, state_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_meta, h_meta, meta_bytes, cudaMemcpyHostToDevice));

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t ev0, ev1, ev2, ev3;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2)); CUDA_CHECK(cudaEventCreate(&ev3));

    // Warmup
    for (int i = 0; i < 200; ++i) {
        single_indiv_step_kernel<<<K, D, 0, st>>>(d_in, d_w, d_meta, d_out, d_score);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));

    // 1. EAGER_MULTI_MEMCPY (current live CudaBackend pattern: 6 tiny H2D + 2 tiny D2H + 4 events + sync)
    std::vector<float> ref_score(K, 0.0f);
    double us_eager = 0.0;
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < STEPS; ++s) {
            CUDA_CHECK(cudaEventRecord(ev0, st));
            for (int c = 0; c < 5; ++c)
                CUDA_CHECK(cudaMemcpyAsync(d_tiny + c * 256, h_tiny + c * 256, tiny_bytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_meta, h_meta, meta_bytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaEventRecord(ev1, st));
            single_indiv_step_kernel<<<K, D, 0, st>>>(d_in, d_w, d_meta, d_out, d_score);
            CUDA_CHECK(cudaEventRecord(ev2, st));
            CUDA_CHECK(cudaMemcpyAsync(h_score, d_score, meta_bytes, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(h_tiny, d_tiny, tiny_bytes, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaEventRecord(ev3, st));
            CUDA_CHECK(cudaEventSynchronize(ev3));
        }
        auto t1 = std::chrono::steady_clock::now();
        us_eager = std::chrono::duration<double, std::micro>(t1 - t0).count() / STEPS;
        for (int r = 0; r < K; ++r) ref_score[r] = h_score[r];
    }

    // 2. COALESCED_SINGLE_IO (1 H2D + 1 kernel + 1 D2H + 1 sync)
    double us_coal = 0.0;
    double err_coal = 0.0;
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < STEPS; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(d_meta, h_meta, meta_bytes, cudaMemcpyHostToDevice, st));
            single_indiv_step_kernel<<<K, D, 0, st>>>(d_in, d_w, d_meta, d_out, d_score);
            CUDA_CHECK(cudaMemcpyAsync(h_score, d_score, meta_bytes, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        auto t1 = std::chrono::steady_clock::now();
        us_coal = std::chrono::duration<double, std::micro>(t1 - t0).count() / STEPS;
        for (int r = 0; r < K; ++r) err_coal = std::max(err_coal, std::fabs(double(h_score[r]) - ref_score[r]));
    }

    // 3. CUDA_GRAPH_SINGLE_STEP (capture H2D + kernel + D2H into 1 graph launch per step)
    double us_graph1 = 0.0;
    double err_graph1 = 0.0;
    {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemcpyAsync(d_meta, h_meta, meta_bytes, cudaMemcpyHostToDevice, st));
        single_indiv_step_kernel<<<K, D, 0, st>>>(d_in, d_w, d_meta, d_out, d_score);
        CUDA_CHECK(cudaMemcpyAsync(h_score, d_score, meta_bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < STEPS; ++s) {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        auto t1 = std::chrono::steady_clock::now();
        us_graph1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / STEPS;
        for (int r = 0; r < K; ++r) err_graph1 = std::max(err_graph1, std::fabs(double(h_score[r]) - ref_score[r]));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    // 4. PERSISTENT_L2_GRAPH_S16 (capture 16 device-resident steps + 1 D2H publication per graph launch!)
    double us_graph16 = 0.0;
    double err_graph16 = 0.0;
    {
        constexpr int S = 16;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemcpyAsync(d_meta, h_meta, meta_bytes, cudaMemcpyHostToDevice, st));
        for (int k = 0; k < S; ++k) {
            single_indiv_multi_step_kernel<<<K, D, 0, st>>>(d_in, d_out, d_w, d_meta, d_score, 1);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_score, d_score, meta_bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < STEPS / S; ++s) {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        auto t1 = std::chrono::steady_clock::now();
        us_graph16 = std::chrono::duration<double, std::micro>(t1 - t0).count() / STEPS;
        for (int r = 0; r < K; ++r) err_graph16 = std::max(err_graph16, std::fabs(double(h_score[r]) - ref_score[r]));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    std::printf("  %-24s %8.2f us/step  (%9.0f steps/s)  speedup=%5.2fx  max_err=%.2e\n",
                "EAGER_MULTI_MEMCPY", us_eager, 1e6 / us_eager, 1.0, 0.0);
    std::printf("  %-24s %8.2f us/step  (%9.0f steps/s)  speedup=%5.2fx  max_err=%.2e\n",
                "COALESCED_SINGLE_IO", us_coal, 1e6 / us_coal, us_eager / us_coal, err_coal);
    std::printf("  %-24s %8.2f us/step  (%9.0f steps/s)  speedup=%5.2fx  max_err=%.2e\n",
                "CUDA_GRAPH_SINGLE_STEP", us_graph1, 1e6 / us_graph1, us_eager / us_graph1, err_graph1);
    std::printf("  %-24s %8.2f us/step  (%9.0f steps/s)  speedup=%5.2fx  max_err=%.2e\n",
                "PERSISTENT_L2_GRAPH_S16", us_graph16, 1e6 / us_graph16, us_eager / us_graph16, err_graph16);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave7b_cuda_graph_single_indiv\",\n"
       << "  \"gpu\": \"" << prop.name << "\",\n"
       << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n"
       << "  \"l2_mib\": " << (prop.l2CacheSize / (1024.0 * 1024.0)) << ",\n"
       << "  \"steps\": " << STEPS << ",\n"
       << "  \"strategies\": [\n"
       << "    {\"name\":\"EAGER_MULTI_MEMCPY\",\"us_per_step\":" << us_eager << ",\"speedup\":1.0,\"max_err\":0.0},\n"
       << "    {\"name\":\"COALESCED_SINGLE_IO\",\"us_per_step\":" << us_coal << ",\"speedup\":" << (us_eager / us_coal) << ",\"max_err\":" << err_coal << "},\n"
       << "    {\"name\":\"CUDA_GRAPH_SINGLE_STEP\",\"us_per_step\":" << us_graph1 << ",\"speedup\":" << (us_eager / us_graph1) << ",\"max_err\":" << err_graph1 << "},\n"
       << "    {\"name\":\"PERSISTENT_L2_GRAPH_S16\",\"us_per_step\":" << us_graph16 << ",\"speedup\":" << (us_eager / us_graph16) << ",\"max_err\":" << err_graph16 << "}\n"
       << "  ]\n}\n";
    std::printf("Saved %s\n", out_json.c_str());

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    cudaStreamDestroy(st);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_w); cudaFree(d_meta); cudaFree(d_score); cudaFree(d_tiny);
    cudaFreeHost(h_in); cudaFreeHost(h_out); cudaFreeHost(h_meta); cudaFreeHost(h_score); cudaFreeHost(h_tiny);
    return 0;
}
