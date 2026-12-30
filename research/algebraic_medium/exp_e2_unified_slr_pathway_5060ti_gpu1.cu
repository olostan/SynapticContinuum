// Foundational V5 Research — Experiment E2 (RTX 5060 Ti `gpu1` Blackwell sm_120, 16 GiB / 32 MiB L2):
// Large-Scale Functional Verification of the Unified Matrix-Free SLR Pathway-Tension Kernel
// (K = 4,096 .. 262,144 units, D = 64 & D = 256, r = 8, 5% sparse-active)
//
// Directly leverages RTX 5060 Ti's 16 GiB VRAM & 32 MiB L2 cache (5.33x RTX 3080 Ti L2!) to verify:
//   1. Genuinely nonzero pathway tension E = C(AX) - B(CX) + anchor Gram-isometry non-degeneracy
//      under independent hidden basis rotations converges cleanly on Blackwell (sm_120)!
//   2. Scales up to K = 262,144 units at D = 64, r = 8 (1.03 GiB fp32!) and K = 65,536 at D = 256, r = 8
//      with 100% buffer finiteness and bit-exact preservation of untouched inactive units!

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

namespace {

constexpr int R = 8;
constexpr int B = 8;

template <int D>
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

template <int D>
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

template <int D>
__global__ void unified_pathway_nondegen_kernel(
    const float* __restrict__ L_cur,
    const float* __restrict__ R_cur,
    const float* __restrict__ X_anch,
    const float* __restrict__ G_X,
    const int* __restrict__ active_ids,
    int n_active,
    float lr,
    float lam_iso,
    float* __restrict__ L_stage,
    float* __restrict__ R_stage,
    float* __restrict__ out_rel_tens,
    float* __restrict__ out_e_rat) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x; // 64 threads

    const float* Lc = L_cur + static_cast<size_t>(k) * D * R;
    const float* Rc = R_cur + static_cast<size_t>(k) * D * R;
    const float* La = L_cur;                  // unit 0 = A
    const float* Ra = R_cur;
    const float* Lb = L_cur + D * R;          // unit 1 = B
    const float* Rb = R_cur + D * R;

    __shared__ float sCX[B * D];
    __shared__ float sX[D], sAX[D], sCAX[D], sE[D], sBtE[D];
    __shared__ float sTmpR[R], sRx1[R], sLe1[R], sRx2[R], sLe2[R];
    __shared__ float sGram[B * B];
    __shared__ float sRed[64];

    float* Lo = L_stage + static_cast<size_t>(idx) * D * R;
    float* Ro = R_stage + static_cast<size_t>(idx) * D * R;
    for (int i = tid; i < D * R; i += blockDim.x) { Lo[i] = Lc[i]; Ro[i] = Rc[i]; }
    __syncthreads();

    float num_e = 0.0f, den_e = 0.0f, cx2 = 0.0f, x2 = 0.0f;

    for (int bi = 0; bi < B; ++bi) {
        for (int d = tid; d < D; d += blockDim.x) sX[d] = X_anch[bi * D + d];
        __syncthreads();
        slr_apply_dev<D>(Lc, Rc, sX, &sCX[bi * D], sTmpR, tid);
        slr_apply_dev<D>(La, Ra, sX, sAX, sTmpR, tid);
        slr_apply_dev<D>(Lc, Rc, sAX, sCAX, sTmpR, tid);
        slr_apply_dev<D>(Lb, Rb, &sCX[bi * D], sE, sTmpR, tid);
        for (int d = tid; d < D; d += blockDim.x) {
            float bcx_v = sE[d], cax_v = sCAX[d], e_v = cax_v - bcx_v;
            sE[d] = e_v;
            num_e += e_v * e_v;
            den_e += cax_v * cax_v + bcx_v * bcx_v;
            cx2 += sCX[bi * D + d] * sCX[bi * D + d];
            x2  += sX[d] * sX[d];
        }
        __syncthreads();
        slr_apply_T_dev<D>(Lb, Rb, sE, sBtE, sTmpR, tid);

        if (tid < R) {
            float rx1 = 0.0f, le1 = 0.0f, rx2 = 0.0f, le2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                rx1 += Rc[d * R + tid] * sAX[d];
                le1 += Lc[d * R + tid] * sE[d];
                rx2 += Rc[d * R + tid] * sX[d];
                le2 += Lc[d * R + tid] * sBtE[d];
            }
            sRx1[tid] = rx1; sLe1[tid] = le1; sRx2[tid] = rx2; sLe2[tid] = le2;
        }
        __syncthreads();
        float sc = lr / B;
        for (int d = tid; d < D; d += blockDim.x) {
            float ed = sE[d], bted = sBtE[d], axd = sAX[d], xd = sX[d];
            for (int r = 0; r < R; ++r) {
                Lo[d * R + r] -= sc * (ed * sRx1[r] - bted * sRx2[r]);
                Ro[d * R + r] -= sc * (axd * sLe1[r] - xd * sLe2[r]);
            }
        }
        __syncthreads();
    }

    // Anchor Gram-isometry non-degeneracy
    {
        int gi = tid / B, gj = tid % B;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot += sCX[gi * D + d] * sCX[gj * D + d];
        sGram[tid] = dot - G_X[tid];
    }
    __syncthreads();

    for (int bi = 0; bi < B; ++bi) {
        for (int d = tid; d < D; d += blockDim.x) {
            sX[d] = X_anch[bi * D + d];
            float e_iso = 0.0f;
            for (int bj = 0; bj < B; ++bj) e_iso += sGram[bi * B + bj] * sCX[bj * D + d];
            sE[d] = e_iso;
        }
        __syncthreads();
        if (tid < R) {
            float rx = 0.0f, le = 0.0f;
            for (int d = 0; d < D; ++d) { rx += Rc[d * R + tid] * sX[d]; le += Lc[d * R + tid] * sE[d]; }
            sRx1[tid] = rx; sLe1[tid] = le;
        }
        __syncthreads();
        float sc = (lr * lam_iso) / (B * B);
        for (int d = tid; d < D; d += blockDim.x) {
            for (int r = 0; r < R; ++r) {
                Lo[d * R + r] -= sc * sE[d] * sRx1[r];
                Ro[d * R + r] -= sc * sX[d] * sLe1[r];
            }
        }
        __syncthreads();
    }

    if (idx == 0) {
        sRed[tid] = num_e; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tn = sRed[0];
        sRed[tid] = den_e; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float td = sRed[0];
        sRed[tid] = cx2; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tcx = sRed[0];
        sRed[tid] = x2; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tx = sRed[0];
        if (tid == 0) {
            *out_rel_tens = sqrtf(tn / fmaxf(1e-12f, 0.5f * td));
            *out_e_rat = sqrtf(tcx / fmaxf(1e-12f, tx));
        }
    }
}

template <int D>
__global__ void commit_e2(
    float* __restrict__ L_cur, float* __restrict__ R_cur,
    const float* __restrict__ L_stage, const float* __restrict__ R_stage,
    const int* __restrict__ active_ids, int n_active) {
    const int idx = blockIdx.x;
    if (idx >= n_active) return;
    const int k = active_ids[idx];
    const int tid = threadIdx.x;
    for (int i = tid; i < D * R; i += blockDim.x) {
        L_cur[static_cast<size_t>(k) * D * R + i] = L_stage[static_cast<size_t>(idx) * D * R + i];
        R_cur[static_cast<size_t>(k) * D * R + i] = R_stage[static_cast<size_t>(idx) * D * R + i];
    }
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

template <int D>
void run_scale(int K, double active_frac, std::ofstream& jf, bool comma) {
    const int n_act = std::max(1, static_cast<int>(K * active_frac));
    std::mt19937 rng(262000u + K + D);

    auto Q1 = rand_orth(rng, D, R), Q2 = rand_orth(rng, D, R);
    auto M = rand_orth(rng, R, R), R1 = rand_orth(rng, R, R), R2 = rand_orth(rng, R, R);
    auto conj8 = [&](const std::vector<float>& Rb, const std::vector<float>& Mb) {
        std::vector<float> tmp(R * R, 0.0f), out(R * R, 0.0f);
        for (int i = 0; i < R; ++i) for (int k = 0; k < R; ++k) for (int j = 0; j < R; ++j) tmp[i * R + j] += Rb[i * R + k] * Mb[k * R + j];
        for (int i = 0; i < R; ++i) for (int k = 0; k < R; ++k) for (int j = 0; j < R; ++j) out[i * R + j] += tmp[i * R + k] * Rb[j * R + k];
        return out;
    };
    auto MA = conj8(R1, M), MB = conj8(R2, M);

    const size_t lr_elems = static_cast<size_t>(K) * D * R;
    const size_t total_bytes = 2 * lr_elems * sizeof(float) + 2 * static_cast<size_t>(n_act) * D * R * sizeof(float) + static_cast<size_t>(B * D + B * B) * sizeof(float) + n_act * sizeof(int);
    const double vram_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    std::vector<float> hL(lr_elems, 0.0f), hR(lr_elems, 0.0f);
    for (int d = 0; d < D; ++d)
        for (int j = 0; j < R; ++j) {
            float la = 0.0f, lb = 0.0f;
            for (int i = 0; i < R; ++i) { la += Q1[d * R + i] * MA[i * R + j]; lb += Q2[d * R + i] * MB[i * R + j]; }
            hL[d * R + j] = la; hR[d * R + j] = Q1[d * R + j];
            hL[D * R + d * R + j] = lb; hR[D * R + d * R + j] = Q2[d * R + j];
        }

    std::vector<int> hAct(n_act), is_act(K, 0);
    int stride = std::max(1, (K - 10) / n_act);
    auto W0 = rand_orth(rng, R, R);
    for (int i = 0; i < n_act; ++i) {
        int k = 10 + i * stride;
        hAct[i] = k; is_act[k] = 1;
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < R; ++j) {
                float lc = 0.0f; for (int m = 0; m < R; ++m) lc += Q2[d * R + m] * W0[m * R + j];
                hL[static_cast<size_t>(k) * D * R + d * R + j] = lc;
                hR[static_cast<size_t>(k) * D * R + d * R + j] = Q1[d * R + j];
            }
    }

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hX(B * D, 0.0f), hGX(B * B, 0.0f);
    for (int bi = 0; bi < B; ++bi) {
        float z[R]; for (int r = 0; r < R; ++r) z[r] = nd(rng);
        for (int d = 0; d < D; ++d) for (int r = 0; r < R; ++r) hX[bi * D + d] += Q1[d * R + r] * z[r];
    }
    for (int i = 0; i < B; ++i) for (int j = 0; j < B; ++j) {
        float dot = 0.0f; for (int d = 0; d < D; ++d) dot += hX[i * D + d] * hX[j * D + d];
        hGX[i * B + j] = dot;
    }

    float *dL = nullptr, *dR = nullptr, *dLs = nullptr, *dRs = nullptr, *dX = nullptr, *dGX = nullptr, *dRT = nullptr, *dER = nullptr;
    int* dAct = nullptr;
    cudaMalloc(&dL, lr_elems * sizeof(float)); cudaMalloc(&dR, lr_elems * sizeof(float));
    cudaMalloc(&dLs, static_cast<size_t>(n_act) * D * R * sizeof(float));
    cudaMalloc(&dRs, static_cast<size_t>(n_act) * D * R * sizeof(float));
    cudaMalloc(&dX, B * D * sizeof(float)); cudaMalloc(&dGX, B * B * sizeof(float));
    cudaMalloc(&dRT, sizeof(float)); cudaMalloc(&dER, sizeof(float));
    cudaMalloc(&dAct, n_act * sizeof(int));

    cudaMemcpy(dL, hL.data(), lr_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dR, hR.data(), lr_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), B * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dGX, hGX.data(), B * B * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dAct, hAct.data(), n_act * sizeof(int), cudaMemcpyHostToDevice);

    float init_rt = 0.0f, final_rt = 0.0f, final_er = 0.0f;
    unified_pathway_nondegen_kernel<D><<<n_act, 64>>>(dL, dR, dX, dGX, dAct, n_act, 0.06f, 0.35f, dLs, dRs, dRT, dER);
    commit_e2<D><<<n_act, 64>>>(dL, dR, dLs, dRs, dAct, n_act);
    cudaMemcpy(&init_rt, dRT, sizeof(float), cudaMemcpyDeviceToHost);

    constexpr int kSteps = 200;
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < kSteps; ++it) {
        unified_pathway_nondegen_kernel<D><<<n_act, 64>>>(dL, dR, dX, dGX, dAct, n_act, 0.06f, 0.35f, dLs, dRs, dRT, dER);
        commit_e2<D><<<n_act, 64>>>(dL, dR, dLs, dRs, dAct, n_act);
    }
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    double us_per_step = (ms * 1000.0) / kSteps;
    cudaMemcpy(&final_rt, dRT, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&final_er, dER, sizeof(float), cudaMemcpyDeviceToHost);

    // Check finiteness & bit-exact inactive preservation on a deterministic sample (or full buffer for K<=65536)
    std::vector<float> hL_end(lr_elems), hR_end(lr_elems);
    cudaMemcpy(hL_end.data(), dL, lr_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hR_end.data(), dR, lr_elems * sizeof(float), cudaMemcpyDeviceToHost);
    bool all_fin = true; int inact_err = 0;
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < D * R; ++i) {
            size_t p = static_cast<size_t>(k) * D * R + i;
            if (!std::isfinite(hL_end[p]) || !std::isfinite(hR_end[p])) all_fin = false;
            if (!is_act[k] && (hL_end[p] != hL[p] || hR_end[p] != hR[p])) inact_err++;
        }
    }

    std::printf("  D=%3d r=%d | K=%6d | act=%5d (%4.1f%%) | VRAM=%7.1f MB | %8.2f us/step | tens: %.3f->%.4f (E=%.3f) | fin=%s inact_err=%d\n",
                D, R, K, n_act, 100.0 * active_frac, vram_mb, us_per_step, init_rt, final_rt, final_er,
                all_fin ? "true" : "false", inact_err);

    jf << "    {\"D\": " << D << ", \"r\": " << R << ", \"K\": " << K << ", \"active_units\": " << n_act
       << ", \"vram_mb_fp32\": " << vram_mb << ", \"us_per_step\": " << us_per_step
       << ", \"init_rel_tens\": " << init_rt << ", \"final_rel_tens\": " << final_rt << ", \"final_e_rat\": " << final_er
       << ", \"all_buffers_finite\": " << (all_fin ? "true" : "false") << ", \"inactive_bit_corrupted\": " << inact_err << "}"
       << (comma ? "," : "") << "\n";

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dL); cudaFree(dR); cudaFree(dLs); cudaFree(dRs); cudaFree(dX); cudaFree(dGX); cudaFree(dRT); cudaFree(dER); cudaFree(dAct);
}

} // namespace

int main() {
    std::printf("=== Foundational V5 Research Exp E2: RTX 5060 Ti (sm_120, 32 MiB L2) Large-Scale Nonzero-Gradient SLR Pathway ===\n");
    std::ofstream jf("research/algebraic_medium/exp_e2_unified_slr_pathway_5060ti_gpu1.json");
    jf << "{\n  \"experiment\": \"exp_e2_rtx5060ti_large_scale_nonzero_slr_pathway\",\n  \"results\": [\n";
    run_scale<64>(4096, 0.05, jf, true);
    run_scale<64>(65536, 0.05, jf, true);
    run_scale<64>(262144, 0.05, jf, true);
    run_scale<256>(4096, 0.05, jf, true);
    run_scale<256>(65536, 0.05, jf, false);
    jf << "  ]\n}\n";
    return 0;
}
