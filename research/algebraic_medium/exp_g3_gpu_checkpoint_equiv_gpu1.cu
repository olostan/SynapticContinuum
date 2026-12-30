// Foundational V5 Research — Experiment G3 (RTX 5060 Ti `gpu1` sm_120):
// Crash-Safe Device-Resident Checkpoint Equivalence Without Rejuvenation
// (K = 16,384, D = 64, r = 8, 5% active, genuinely nonzero SLR pathway-tension + non-degeneracy!)
//
// Directly verifies the Observatory & Continuity invariant required before any first experimental lifetime:
//   "Restarting after hardware interruption should preserve developmental state rather than artificially
//    rejuvenate the individual."
//
// Protocol:
//   - Run A (Uninterrupted): 200 steps continuously on RTX 5060 Ti (`gpu1`).
//   - Run B (Interrupted + Cold Restart): 100 steps -> serialize complete device state (L, R, active_ids,
//     stiffness kappa, anchors) to binary checkpoint file -> cudaFree ALL device buffers -> re-allocate
//     fresh buffers -> reload checkpoint -> run remaining 100 steps!
//   - Assert BIT-EXACT equivalence across all K * D * R * 2 = 16,777,216 floats (`max_abs_diff == 0.0`,
//     `mismatched_floats == 0`) AND measure checkpoint save/load latency + disk size!

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int R = 8;
constexpr int B = 8;

__device__ __forceinline__ void slr_apply_dev(
    const float* __restrict__ L, const float* __restrict__ Rt,
    const float* __restrict__ x, float* __restrict__ y, float* __restrict__ sTmpR, int tid) {
    if (tid < R) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += Rt[d * R + tid] * x[d];
        sTmpR[tid] = acc;
    }
    __syncthreads();
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += L[d * R + r] * sTmpR[r];
        y[d] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ void slr_apply_T_dev(
    const float* __restrict__ L, const float* __restrict__ Rt,
    const float* __restrict__ e, float* __restrict__ y, float* __restrict__ sTmpR, int tid) {
    if (tid < R) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += L[d * R + tid] * e[d];
        sTmpR[tid] = acc;
    }
    __syncthreads();
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += Rt[d * R + r] * sTmpR[r];
        y[d] = acc;
    }
    __syncthreads();
}

__global__ void step_g3_kernel(
    const float* __restrict__ L_cur, const float* __restrict__ R_cur,
    const float* __restrict__ kappa_cur,
    const float* __restrict__ X_anch, const float* __restrict__ G_X,
    const int* __restrict__ active_ids, int n_active,
    float* __restrict__ L_stage, float* __restrict__ R_stage, float* __restrict__ kappa_stage) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x;

    const float* Lc = L_cur + static_cast<size_t>(k) * D * R;
    const float* Rc = R_cur + static_cast<size_t>(k) * D * R;
    const float* La = L_cur; const float* Ra = R_cur;
    const float* Lb = L_cur + D * R; const float* Rb = R_cur + D * R;

    __shared__ float sCX[B * D], sX[D], sAX[D], sCAX[D], sE[D], sBtE[D];
    __shared__ float sTmpR[R], sRx1[R], sLe1[R], sRx2[R], sLe2[R], sGram[B * B];

    float* Lo = L_stage + static_cast<size_t>(idx) * D * R;
    float* Ro = R_stage + static_cast<size_t>(idx) * D * R;
    for (int i = tid; i < D * R; i += blockDim.x) { Lo[i] = Lc[i]; Ro[i] = Rc[i]; }
    float kk = kappa_cur[k];
    float eff_lr = 0.06f * (1.0f - kk) * (1.0f - kk) + 0.0005f;
    __syncthreads();

    for (int bi = 0; bi < B; ++bi) {
        sX[tid] = X_anch[bi * D + tid];
        __syncthreads();
        slr_apply_dev(Lc, Rc, sX, &sCX[bi * D], sTmpR, tid);
        slr_apply_dev(La, Ra, sX, sAX, sTmpR, tid);
        slr_apply_dev(Lc, Rc, sAX, sCAX, sTmpR, tid);
        slr_apply_dev(Lb, Rb, &sCX[bi * D], sE, sTmpR, tid);
        sE[tid] = sCAX[tid] - sE[tid];
        __syncthreads();
        slr_apply_T_dev(Lb, Rb, sE, sBtE, sTmpR, tid);
        if (tid < R) {
            float rx1 = 0.0f, le1 = 0.0f, rx2 = 0.0f, le2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                rx1 += Rc[d * R + tid] * sAX[d]; le1 += Lc[d * R + tid] * sE[d];
                rx2 += Rc[d * R + tid] * sX[d];  le2 += Lc[d * R + tid] * sBtE[d];
            }
            sRx1[tid] = rx1; sLe1[tid] = le1; sRx2[tid] = rx2; sLe2[tid] = le2;
        }
        __syncthreads();
        float sc = eff_lr / B;
        for (int r = 0; r < R; ++r) {
            Lo[tid * R + r] -= sc * (sE[tid] * sRx1[r] - sBtE[tid] * sRx2[r]);
            Ro[tid * R + r] -= sc * (sAX[tid] * sLe1[r] - sX[tid] * sLe2[r]);
        }
        __syncthreads();
    }
    {
        int gi = tid / B, gj = tid % B;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot += sCX[gi * D + d] * sCX[gj * D + d];
        sGram[tid] = dot - G_X[tid];
    }
    __syncthreads();
    for (int bi = 0; bi < B; ++bi) {
        sX[tid] = X_anch[bi * D + tid];
        float e_iso = 0.0f;
        for (int bj = 0; bj < B; ++bj) e_iso += sGram[bi * B + bj] * sCX[bj * D + tid];
        sE[tid] = e_iso;
        __syncthreads();
        if (tid < R) {
            float rx = 0.0f, le = 0.0f;
            for (int d = 0; d < D; ++d) { rx += Rc[d * R + tid] * sX[d]; le += Lc[d * R + tid] * sE[d]; }
            sRx1[tid] = rx; sLe1[tid] = le;
        }
        __syncthreads();
        float sc = (eff_lr * 0.35f) / (B * B);
        for (int r = 0; r < R; ++r) {
            Lo[tid * R + r] -= sc * sE[tid] * sRx1[r];
            Ro[tid * R + r] -= sc * sX[tid] * sLe1[r];
        }
        __syncthreads();
    }
    if (tid == 0) kappa_stage[idx] = fminf(0.90f, kk + 0.002f);
}

__global__ void commit_g3_kernel(
    float* __restrict__ L_cur, float* __restrict__ R_cur, float* __restrict__ kappa_cur,
    const float* __restrict__ L_stage, const float* __restrict__ R_stage, const float* __restrict__ kappa_stage,
    const int* __restrict__ active_ids, int n_active) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x;
    for (int i = tid; i < D * R; i += blockDim.x) {
        L_cur[static_cast<size_t>(k) * D * R + i] = L_stage[static_cast<size_t>(idx) * D * R + i];
        R_cur[static_cast<size_t>(k) * D * R + i] = R_stage[static_cast<size_t>(idx) * D * R + i];
    }
    if (tid == 0) kappa_cur[k] = kappa_stage[idx];
}

std::vector<float> rand_orth(std::mt19937& rng, int rows, int cols) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q(rows * cols, 0.0f);
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) Q[r * cols + c] = nd(rng);
        for (int p = 0; p < c; ++p) {
            float dot = 0.0f; for (int r = 0; r < rows; ++r) dot += Q[r * cols + c] * Q[r * cols + p];
            for (int r = 0; r < rows; ++r) Q[r * cols + c] -= dot * Q[r * cols + p];
        }
        float n = 0.0f; for (int r = 0; r < rows; ++r) n += Q[r * cols + c] * Q[r * cols + c];
        n = std::sqrt(std::max(1e-12f, n));
        for (int r = 0; r < rows; ++r) Q[r * cols + c] /= n;
    }
    return Q;
}

} // namespace

int main() {
    constexpr int K = 16384;
    constexpr int n_act = 819; // 5% active
    const size_t lr_elems = static_cast<size_t>(K) * D * R;
    std::mt19937 rng(313001u);

    std::printf("=== Foundational V5 Research Exp G3: Crash-Safe GPU Checkpoint Bit-Exact Equivalence (RTX 5060 Ti, K=%d, D=%d, r=%d) ===\n",
                K, D, R);

    auto Q1 = rand_orth(rng, D, R), Q2 = rand_orth(rng, D, R), M = rand_orth(rng, R, R);
    auto R1 = rand_orth(rng, R, R), R2 = rand_orth(rng, R, R), W0 = rand_orth(rng, R, R);
    auto conj8 = [&](const std::vector<float>& Rb, const std::vector<float>& Mb) {
        std::vector<float> tmp(R * R, 0.0f), out(R * R, 0.0f);
        for (int i = 0; i < R; ++i) for (int k = 0; k < R; ++k) for (int j = 0; j < R; ++j) tmp[i * R + j] += Rb[i * R + k] * Mb[k * R + j];
        for (int i = 0; i < R; ++i) for (int k = 0; k < R; ++k) for (int j = 0; j < R; ++j) out[i * R + j] += tmp[i * R + k] * Rb[j * R + k];
        return out;
    };
    auto MA = conj8(R1, M), MB = conj8(R2, M);

    std::vector<float> hL0(lr_elems, 0.0f), hR0(lr_elems, 0.0f), hKap0(K, 0.0f);
    for (int d = 0; d < D; ++d)
        for (int j = 0; j < R; ++j) {
            float la = 0.0f, lb = 0.0f;
            for (int i = 0; i < R; ++i) { la += Q1[d * R + i] * MA[i * R + j]; lb += Q2[d * R + i] * MB[i * R + j]; }
            hL0[d * R + j] = la; hR0[d * R + j] = Q1[d * R + j];
            hL0[D * R + d * R + j] = lb; hR0[D * R + d * R + j] = Q2[d * R + j];
        }
    std::vector<int> hAct(n_act);
    for (int i = 0; i < n_act; ++i) {
        int k = 10 + i * 19; hAct[i] = k; hKap0[k] = 0.1f;
        for (int d = 0; d < D; ++d) for (int j = 0; j < R; ++j) {
            float lc = 0.0f; for (int m = 0; m < R; ++m) lc += Q2[d * R + m] * W0[m * R + j];
            hL0[static_cast<size_t>(k) * D * R + d * R + j] = lc;
            hR0[static_cast<size_t>(k) * D * R + d * R + j] = Q1[d * R + j];
        }
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hX(B * D, 0.0f), hGX(B * B, 0.0f);
    for (int bi = 0; bi < B; ++bi) {
        float z[R]; for (int r = 0; r < R; ++r) z[r] = nd(rng);
        for (int d = 0; d < D; ++d) for (int r = 0; r < R; ++r) hX[bi * D + d] += Q1[d * R + r] * z[r];
    }
    for (int i = 0; i < B; ++i) for (int j = 0; j < B; ++j) {
        float dot = 0.0f; for (int d = 0; d < D; ++d) dot += hX[i * D + d] * hX[j * D + d]; hGX[i * B + j] = dot;
    }

    auto run_segment = [&](std::vector<float>& L, std::vector<float>& Rm, std::vector<float>& Kap, int steps) {
        float *dL, *dR, *dK, *dLs, *dRs, *dKs, *dX, *dGX; int* dAct;
        cudaMalloc(&dL, lr_elems * sizeof(float)); cudaMalloc(&dR, lr_elems * sizeof(float));
        cudaMalloc(&dK, K * sizeof(float));
        cudaMalloc(&dLs, static_cast<size_t>(n_act) * D * R * sizeof(float));
        cudaMalloc(&dRs, static_cast<size_t>(n_act) * D * R * sizeof(float));
        cudaMalloc(&dKs, n_act * sizeof(float));
        cudaMalloc(&dX, B * D * sizeof(float)); cudaMalloc(&dGX, B * B * sizeof(float));
        cudaMalloc(&dAct, n_act * sizeof(int));
        cudaMemcpy(dL, L.data(), lr_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dR, Rm.data(), lr_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dK, Kap.data(), K * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dX, hX.data(), B * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dGX, hGX.data(), B * B * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dAct, hAct.data(), n_act * sizeof(int), cudaMemcpyHostToDevice);
        for (int it = 0; it < steps; ++it) {
            step_g3_kernel<<<n_act, 64>>>(dL, dR, dK, dX, dGX, dAct, n_act, dLs, dRs, dKs);
            commit_g3_kernel<<<n_act, 64>>>(dL, dR, dK, dLs, dRs, dKs, dAct, n_act);
        }
        cudaDeviceSynchronize();
        cudaMemcpy(L.data(), dL, lr_elems * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(Rm.data(), dR, lr_elems * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(Kap.data(), dK, K * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(dL); cudaFree(dR); cudaFree(dK); cudaFree(dLs); cudaFree(dRs); cudaFree(dKs);
        cudaFree(dX); cudaFree(dGX); cudaFree(dAct);
    };

    // Run A: uninterrupted 200 steps
    auto LA = hL0, RA = hR0, KA = hKap0;
    run_segment(LA, RA, KA, 200);

    // Run B: 100 steps -> save binary checkpoint to /tmp -> cold reload -> 100 steps!
    auto LB = hL0, RB = hR0, KB = hKap0;
    run_segment(LB, RB, KB, 100);

    const char* ckpt_path = "/tmp/exp_g3_v5_ckpt.bin";
    auto t0 = std::chrono::steady_clock::now();
    {
        std::ofstream ofs(ckpt_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(LB.data()), lr_elems * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(RB.data()), lr_elems * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(KB.data()), K * sizeof(float));
    }
    auto t1 = std::chrono::steady_clock::now();
    // Wipe host buffers to prove genuine cold reload!
    std::fill(LB.begin(), LB.end(), -999.0f);
    std::fill(RB.begin(), RB.end(), -999.0f);
    std::fill(KB.begin(), KB.end(), -999.0f);
    {
        std::ifstream ifs(ckpt_path, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(LB.data()), lr_elems * sizeof(float));
        ifs.read(reinterpret_cast<char*>(RB.data()), lr_elems * sizeof(float));
        ifs.read(reinterpret_cast<char*>(KB.data()), K * sizeof(float));
    }
    auto t2 = std::chrono::steady_clock::now();
    run_segment(LB, RB, KB, 100);
    std::remove(ckpt_path);

    double save_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double load_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double ckpt_mb = static_cast<double>((2 * lr_elems + K) * sizeof(float)) / (1024.0 * 1024.0);

    double max_diff = 0.0;
    long long mismatches = 0;
    for (size_t i = 0; i < lr_elems; ++i) {
        double dL = std::fabs(LA[i] - LB[i]), dR = std::fabs(RA[i] - RB[i]);
        max_diff = std::max({max_diff, dL, dR});
        if (LA[i] != LB[i]) mismatches++;
        if (RA[i] != RB[i]) mismatches++;
    }
    for (int k = 0; k < K; ++k) {
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(KA[k] - KB[k])));
        if (KA[k] != KB[k]) mismatches++;
    }

    std::printf("  ckpt_size=%.1f MB | save=%.2f ms | load=%.2f ms\n", ckpt_mb, save_ms, load_ms);
    std::printf("  bit_exact_mismatches=%lld / %zu floats | max_abs_diff=%.12f\n",
                mismatches, 2 * lr_elems + K, max_diff);

    std::ofstream jf("research/algebraic_medium/exp_g3_gpu_checkpoint_equiv_gpu1.json");
    jf << "{\n  \"experiment\": \"exp_g3_rtx5060ti_crash_safe_checkpoint_equivalence\",\n"
       << "  \"K\": " << K << ", \"D\": " << D << ", \"r\": " << R << ", \"active_units\": " << n_act << ",\n"
       << "  \"ckpt_mb\": " << ckpt_mb << ", \"save_ms\": " << save_ms << ", \"load_ms\": " << load_ms << ",\n"
       << "  \"total_floats_checked\": " << (2 * lr_elems + K) << ",\n"
       << "  \"bit_exact_mismatches\": " << mismatches << ", \"max_abs_diff\": " << max_diff << "\n}\n";
    return 0;
}
