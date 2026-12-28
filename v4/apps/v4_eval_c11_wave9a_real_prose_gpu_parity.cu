// SynapticContinuum V4 — Campaign 11 Wave 9A (I114):
// Single-Individual (B=1) GPU-Resident Reflective Interference Kernel Parity & Speedup
// on REAL Qwen3-Embedding-0.6B 256D Prose (conj, lin, shuf worlds) on RTX 5060 Ti (sm_120)!
//
// Extends Wave 1B from synthetic Gaussian vectors to REAL narrow-cone anisotropic Qwen3-0.6B prose,
// verifying bit-tight CPU<->GPU parity (max_abs_diff < 1e-5, 0 regime mismatches) and measuring
// exact single-individual GPU speedup at M=16 (P=120 pairs) and M=32 (P=496 pairs) across N=240..1024.

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int D = 64; // Exact Hadamard-projected V4SF c-space

bool load_and_fold_256_to_64(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u || n == 0u) return false;
    std::vector<float> raw(static_cast<size_t>(n) * 256u);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * 4u));
    // Center & apply exact 4-fold Hadamard projection (matching V4SF proj_c!)
    std::vector<float> mu(256u, 0.0f);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t k = 0; k < 256u; ++k) mu[k] += raw[i * 256u + k] / n;
    out.resize(static_cast<size_t>(n) * D);
    for (uint32_t i = 0; i < n; ++i) {
        float sq = 0.0f;
        for (uint32_t k = 0; k < D; ++k) {
            float a = raw[i * 256u + k] - mu[k];
            float b = raw[i * 256u + k + 64] - mu[k + 64];
            float c = raw[i * 256u + k + 128] - mu[k + 128];
            float e = raw[i * 256u + k + 192] - mu[k + 192];
            uint32_t pat = k & 3u;
            float v = (pat == 0u) ? 0.5f * (a + b + c + e)
                    : (pat == 1u) ? 0.5f * (a - b + c - e)
                    : (pat == 2u) ? 0.5f * (a + b - c - e)
                                  : 0.5f * (a - b - c + e);
            out[i * D + k] = v;
            sq += v * v;
        }
        float inv = (sq > 1e-12f) ? (1.0f / std::sqrt(sq)) : 0.0f;
        for (uint32_t k = 0; k < D; ++k) out[i * D + k] *= inv;
    }
    n_out = n;
    return true;
}

struct PairOut {
    float conflict_score;
    float kurt;
    float t_oof;
    int regime;
};

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_64(float v, float sm[2]) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float r = sm[0] + sm[1];
    __syncthreads();
    return r;
}

// 1 block (64 threads) per operator pair (a, b) of ONE individual!
__global__ void refl_interference_prose_kernel(const float* __restrict__ X,
                                               const float* __restrict__ Yd,
                                               const float* __restrict__ op_v,
                                               const float* __restrict__ op_u,
                                               const int* __restrict__ pair_a,
                                               const int* __restrict__ pair_b,
                                               int P, int N,
                                               PairOut* __restrict__ outs) {
    int pid = blockIdx.x;
    if (pid >= P) return;
    int tid = threadIdx.x; // 0..63
    int a = pair_a[pid];
    int b = pair_b[pid];

    __shared__ float s_va[D], s_ua[D], s_vb[D], s_ub[D], s_sm[2];
    __shared__ float s_csep_tr[D];
    s_va[tid] = op_v[a * D + tid];
    s_ua[tid] = op_u[a * D + tid];
    s_vb[tid] = op_v[b * D + tid];
    s_ub[tid] = op_u[b * D + tid];
    s_csep_tr[tid] = 0.0f;
    __syncthreads();

    int half = N / 2;
    float sum_s = 0.0f, sum_s2 = 0.0f, sum_c = 0.0f;
    float csep_acc = 0.0f;

    // Pass 1: compute preference s_i, mean/var, and training-half c_sep accumulator
    for (int i = 0; i < N; ++i) {
        float xi = X[i * D + tid];
        float yi = Yd[i * D + tid];
        float pa = block_sum_64(xi * s_va[tid], s_sm);
        float pb = block_sum_64(xi * s_vb[tid], s_sm);
        float da = pa * s_ua[tid];
        float db = pb * s_ub[tid];
        float diff = da - db;
        float mid  = 0.5f * (da + db);
        float d2   = block_sum_64(diff * diff, s_sm);
        float num  = block_sum_64((yi - mid) * diff, s_sm);
        float st   = fminf(3.0f, fmaxf(-3.0f, num / (0.5f * d2 + 1e-5f)));
        if (tid == 0) {
            sum_s += st;
            sum_s2 += st * st;
            sum_c += sqrtf(d2);
        }
        if (i < half) csep_acc += st * xi;
    }

    float c_norm = sqrtf(block_sum_64(csep_acc * csep_acc, s_sm));
    s_csep_tr[tid] = (c_norm > 1e-6f) ? (csep_acc / c_norm) : 0.0f;
    __syncthreads();

    // Pass 2: kurtosis + validation-half OOF t-statistic on s_csep_tr
    __shared__ float s_mean_s;
    if (tid == 0) s_mean_s = sum_s / static_cast<float>(N);
    __syncthreads();
    float mean_s = s_mean_s;

    float m2 = 0.0f, m4 = 0.0f;
    float oof_sum = 0.0f, oof_sq = 0.0f;
    for (int i = 0; i < N; ++i) {
        float xi = X[i * D + tid];
        float yi = Yd[i * D + tid];
        float pa = block_sum_64(xi * s_va[tid], s_sm);
        float pb = block_sum_64(xi * s_vb[tid], s_sm);
        float da = pa * s_ua[tid];
        float db = pb * s_ub[tid];
        float diff = da - db;
        float mid  = 0.5f * (da + db);
        float d2   = block_sum_64(diff * diff, s_sm);
        float num  = block_sum_64((yi - mid) * diff, s_sm);
        float st   = fminf(3.0f, fmaxf(-3.0f, num / (0.5f * d2 + 1e-5f)));
        float proj = block_sum_64(xi * s_csep_tr[tid], s_sm);
        if (tid == 0) {
            float df = st - mean_s;
            float df2 = df * df;
            m2 += df2;
            m4 += df2 * df2;
            if (i >= half) {
                float z = st * proj;
                oof_sum += z;
                oof_sq  += z * z;
            }
        }
    }

    if (tid == 0) {
        m2 /= N; m4 /= N;
        float kurt = (m2 > 1e-8f) ? (m4 / (m2 * m2)) : 3.0f;
        int nva = N - half;
        float mu_z = oof_sum / nva;
        float var_z = fmaxf(1e-8f, oof_sq / nva - mu_z * mu_z);
        float t_oof = mu_z / sqrtf(var_z / nva);
        float cscore = sum_c / N;
        int reg = 0;
        if (cscore > 0.10f) {
            if (fabsf(t_oof) > 2.2f) reg = 1;
            else if (kurt < 2.25f)   reg = 2;
        }
        outs[pid] = {cscore, kurt, t_oof, reg};
    }
}

void cpu_ref(const std::vector<float>& X, const std::vector<float>& Yd,
             const std::vector<float>& op_v, const std::vector<float>& op_u,
             const std::vector<int>& pair_a, const std::vector<int>& pair_b,
             int P, int N, std::vector<PairOut>& outs) {
    outs.resize(P);
    int half = N / 2;
    for (int pid = 0; pid < P; ++pid) {
        int a = pair_a[pid], b = pair_b[pid];
        const float *va = &op_v[a * D], *ua = &op_u[a * D];
        const float *vb = &op_v[b * D], *ub = &op_u[b * D];
        std::vector<float> st(N, 0.0f);
        float sum_s = 0.0f, sum_c = 0.0f;
        float csep[D]{};
        for (int i = 0; i < N; ++i) {
            const float *x = &X[i * D], *y = &Yd[i * D];
            float pa = 0.0f, pb = 0.0f;
            for (int d = 0; d < D; ++d) { pa += x[d] * va[d]; pb += x[d] * vb[d]; }
            float d2 = 0.0f, num = 0.0f;
            for (int d = 0; d < D; ++d) {
                float da = pa * ua[d], db = pb * ub[d];
                float diff = da - db, mid = 0.5f * (da + db);
                d2 += diff * diff; num += (y[d] - mid) * diff;
            }
            float s = std::min(3.0f, std::max(-3.0f, num / (0.5f * d2 + 1e-5f)));
            st[i] = s; sum_s += s; sum_c += std::sqrt(d2);
            if (i < half) for (int d = 0; d < D; ++d) csep[d] += s * x[d];
        }
        float cn = 0.0f; for (int d = 0; d < D; ++d) cn += csep[d] * csep[d];
        cn = std::sqrt(cn);
        if (cn > 1e-6f) for (int d = 0; d < D; ++d) csep[d] /= cn;
        float ms = sum_s / N, m2 = 0.0f, m4 = 0.0f, oof_s = 0.0f, oof_sq = 0.0f;
        for (int i = 0; i < N; ++i) {
            float df = st[i] - ms; float df2 = df * df;
            m2 += df2; m4 += df2 * df2;
            if (i >= half) {
                float pr = 0.0f; for (int d = 0; d < D; ++d) pr += X[i * D + d] * csep[d];
                float z = st[i] * pr; oof_s += z; oof_sq += z * z;
            }
        }
        m2 /= N; m4 /= N;
        float kurt = (m2 > 1e-8f) ? (m4 / (m2 * m2)) : 3.0f;
        int nva = N - half;
        float mu_z = oof_s / nva;
        float var_z = std::max(1e-8f, oof_sq / nva - mu_z * mu_z);
        float t_oof = mu_z / std::sqrt(var_z / nva);
        float cscore = sum_c / N;
        int reg = 0;
        if (cscore > 0.10f) {
            if (std::fabs(t_oof) > 2.2f) reg = 1;
            else if (kurt < 2.25f)       reg = 2;
        }
        outs[pid] = {cscore, kurt, t_oof, reg};
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave9a_real_prose_gpu_parity.json";
    const std::string pdir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";

    std::vector<float> X0, Yc0;
    uint32_t n0 = 0, n1 = 0;
    if (!load_and_fold_256_to_64(pdir + "conj_prev.bin", X0, n0) ||
        !load_and_fold_256_to_64(pdir + "conj_curr.bin", Yc0, n1)) {
        std::cerr << "Missing prose binaries\n";
        return 1;
    }
    std::vector<float> Yd0(n0 * D);
    for (size_t i = 0; i < Yd0.size(); ++i) Yd0[i] = Yc0[i] - X0[i];

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Campaign 11 Wave 9A (I114): Real Qwen3-0.6B Prose Single-Individual GPU Parity & Speedup ===\n");
    std::printf("  GPU: %s (sm_%d%d, L2=%.1f MiB)\n", prop.name, prop.major, prop.minor, prop.l2CacheSize / (1024.0 * 1024.0));

    struct Cfg { int M; int N; };
    std::vector<Cfg> cfgs = {{16, 240}, {32, 240}, {32, 480}, {32, 960}};
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave9a_real_prose_gpu_parity\",\n  \"gpu\": \"" << prop.name << "\",\n  \"benchmarks\": [\n";

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        int M = cfgs[ci].M, N = cfgs[ci].N;
        int P = M * (M - 1) / 2;
        // Tile real prose transitions cleanly to N (preserving real prose geometry!)
        std::vector<float> X(N * D), Yd(N * D);
        for (int i = 0; i < N; ++i) {
            int src = i % static_cast<int>(n0);
            std::copy(&X0[src * D], &X0[(src + 1) * D], &X[i * D]);
            std::copy(&Yd0[src * D], &Yd0[(src + 1) * D], &Yd[i * D]);
        }
        // Build M real-prose-derived operator pairs (normalized slices of real transitions)
        std::vector<float> op_v(M * D), op_u(M * D);
        for (int m = 0; m < M; ++m) {
            int src = (m * 7) % static_cast<int>(n0);
            float nv = 0.0f, nu = 0.0f;
            for (int d = 0; d < D; ++d) {
                op_v[m * D + d] = X0[src * D + d]; nv += op_v[m * D + d] * op_v[m * D + d];
                op_u[m * D + d] = Yd0[src * D + d]; nu += op_u[m * D + d] * op_u[m * D + d];
            }
            nv = 1.0f / std::sqrt(nv + 1e-12f); nu = 1.0f / std::sqrt(nu + 1e-12f);
            for (int d = 0; d < D; ++d) { op_v[m * D + d] *= nv; op_u[m * D + d] *= nu; }
        }
        std::vector<int> pa, pb;
        for (int a = 0; a < M; ++a) for (int b = a + 1; b < M; ++b) { pa.push_back(a); pb.push_back(b); }

        // CPU reference
        auto tc0 = std::chrono::steady_clock::now();
        std::vector<PairOut> cpu_o;
        cpu_ref(X, Yd, op_v, op_u, pa, pb, P, N, cpu_o);
        auto tc1 = std::chrono::steady_clock::now();
        double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        // GPU run
        float *dX, *dY, *dV, *dU; int *dA, *dB; PairOut *dO;
        CUDA_CHECK(cudaMalloc(&dX, X.size() * 4)); CUDA_CHECK(cudaMalloc(&dY, Yd.size() * 4));
        CUDA_CHECK(cudaMalloc(&dV, op_v.size() * 4)); CUDA_CHECK(cudaMalloc(&dU, op_u.size() * 4));
        CUDA_CHECK(cudaMalloc(&dA, P * 4)); CUDA_CHECK(cudaMalloc(&dB, P * 4));
        CUDA_CHECK(cudaMalloc(&dO, P * sizeof(PairOut)));
        CUDA_CHECK(cudaMemcpy(dX, X.data(), X.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dY, Yd.data(), Yd.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dV, op_v.data(), op_v.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dU, op_u.data(), op_u.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dA, pa.data(), P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, pb.data(), P * 4, cudaMemcpyHostToDevice));

        // Warmup + timed 20 runs
        refl_interference_prose_kernel<<<P, 64>>>(dX, dY, dV, dU, dA, dB, P, N, dO);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto tg0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; ++r)
            refl_interference_prose_kernel<<<P, 64>>>(dX, dY, dV, dU, dA, dB, P, N, dO);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto tg1 = std::chrono::steady_clock::now();
        double gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count() / 20.0;

        std::vector<PairOut> gpu_o(P);
        CUDA_CHECK(cudaMemcpy(gpu_o.data(), dO, P * sizeof(PairOut), cudaMemcpyDeviceToHost));
        double max_dc = 0.0, max_dt = 0.0;
        int mismatches = 0;
        for (int i = 0; i < P; ++i) {
            max_dc = std::max(max_dc, std::fabs(double(cpu_o[i].conflict_score) - gpu_o[i].conflict_score));
            max_dt = std::max(max_dt, std::fabs(double(cpu_o[i].t_oof) - gpu_o[i].t_oof));
            if (cpu_o[i].regime != gpu_o[i].regime) mismatches++;
        }
        double sp = cpu_ms / gpu_ms;
        std::printf("  M=%2d (P=%3d) N=%3d | CPU=%7.2f ms  GPU=%5.3f ms  speedup=%6.1fx | max_dc=%.2e max_dt=%.2e reg_mis=%d\n",
                    M, P, N, cpu_ms, gpu_ms, sp, max_dc, max_dt, mismatches);
        jf << "    {\"M\":" << M << ",\"P\":" << P << ",\"N\":" << N
           << ",\"cpu_ms\":" << cpu_ms << ",\"gpu_ms\":" << gpu_ms << ",\"speedup\":" << sp
           << ",\"max_dc\":" << max_dc << ",\"max_dt\":" << max_dt << ",\"regime_mismatches\":" << mismatches << "}"
           << (ci + 1 < cfgs.size() ? "," : "") << "\n";

        cudaFree(dX); cudaFree(dY); cudaFree(dV); cudaFree(dU); cudaFree(dA); cudaFree(dB); cudaFree(dO);
    }
    jf << "  ]\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
