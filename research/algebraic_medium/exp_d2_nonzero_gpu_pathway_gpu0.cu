// Foundational V5 Research — Experiment D2 (Functional Nonzero-Gradient GPU Verification, gpu0):
// Directly addresses Valentyn's source review of Exp C3:
//   "C3 initializes identical operators and anchors, resulting in zero pathway tension. Its timing
//    measurements are informative, but functional verification should eventually involve genuinely
//    nonzero gradients and the non-degeneracy constraints that made C1 successful."
//
// Runs K = 4,096 SLR units in D = 64, r = 8 on RTX 3080 Ti (gpu0) where active units solve
// GENUINE nonzero-tension 64D intertwiner problems E = C(A X) - B(C X) + anchor Gram-isometry
// non-degeneracy ||(C X)^T(C X) - X^T X||_F^2 (under independent hidden basis rotations!)
// in ONE batched GPU kernel!
// Measures:
//   1. Exact initial vs final relative pathway tension (proving real nonzero gradients converge on GPU!)
//   2. Exact energy ratio ||C X|| / ||X|| (proving non-degeneracy, zero C=0 collapse on GPU!)
//   3. Exact wall time (us/step) with full non-degeneracy term included + 100% buffer finiteness +
//      bit-exact preservation of untouched inactive units!

#include <cuda_runtime.h>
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

// Single batched GPU kernel executing BOTH pathway tension E = C(AX) - B(CX) AND
// local anchor Gram-isometry non-degeneracy ||(CX)^T(CX) - X^T X||_F^2!
__global__ void pathway_tension_with_nondegen_kernel(
    const float* __restrict__ L_cur,
    const float* __restrict__ R_cur,
    const float* __restrict__ X_anch, // [B, D]
    const float* __restrict__ G_X,    // [B, B]
    const int* __restrict__ active_ids,
    int n_active,
    int a_id,
    int b_id,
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
    const float* La = L_cur + static_cast<size_t>(a_id) * D * R;
    const float* Ra = R_cur + static_cast<size_t>(a_id) * D * R;
    const float* Lb = L_cur + static_cast<size_t>(b_id) * D * R;
    const float* Rb = R_cur + static_cast<size_t>(b_id) * D * R;

    __shared__ float sCX[B * D];
    __shared__ float sX[D], sAX[D], sCAX[D], sE[D], sBtE[D];
    __shared__ float sTmpR[R], sRx1[R], sLe1[R], sRx2[R], sLe2[R];
    __shared__ float sGradL[D * R], sGradR[D * R];
    __shared__ float sGram[B * B];
    __shared__ float sRed[64];

    for (int i = tid; i < D * R; i += blockDim.x) { sGradL[i] = 0.0f; sGradR[i] = 0.0f; }
    __syncthreads();

    float num_e = 0.0f, den_e = 0.0f, cx2 = 0.0f, x2 = 0.0f;

    // 1. Precompute CX[bi] and accumulate pathway tension gradient E = C(AX) - B(CX)
    for (int bi = 0; bi < B; ++bi) {
        sX[tid] = X_anch[bi * D + tid];
        __syncthreads();
        slr_apply_dev(Lc, Rc, sX, &sCX[bi * D], sTmpR, tid);
        slr_apply_dev(La, Ra, sX, sAX, sTmpR, tid);
        slr_apply_dev(Lc, Rc, sAX, sCAX, sTmpR, tid);
        slr_apply_dev(Lb, Rb, &sCX[bi * D], sE, sTmpR, tid); // temp BCX
        float bcx_v = sE[tid], cax_v = sCAX[tid];
        float e_v = cax_v - bcx_v;
        sE[tid] = e_v;
        num_e += e_v * e_v;
        den_e += cax_v * cax_v + bcx_v * bcx_v;
        cx2 += sCX[bi * D + tid] * sCX[bi * D + tid];
        x2  += sX[tid] * sX[tid];
        __syncthreads();

        slr_apply_T_dev(Lb, Rb, sE, sBtE, sTmpR, tid);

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
        for (int r = 0; r < R; ++r) {
            sGradL[tid * R + r] += (sE[tid] * sRx1[r] - sBtE[tid] * sRx2[r]) / B;
            sGradR[tid * R + r] += (sAX[tid] * sLe1[r] - sX[tid] * sLe2[r]) / B;
        }
        __syncthreads();
    }

    // 2. Anchor Gram-isometry non-degeneracy: (CX)^T(CX) - G_X (B x B = 8 x 8 = 64 cells -> 1 thread/cell!)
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
            for (int d = 0; d < D; ++d) {
                rx += Rc[d * R + tid] * sX[d];
                le += Lc[d * R + tid] * sE[d];
            }
            sRx1[tid] = rx; sLe1[tid] = le;
        }
        __syncthreads();
        float sc = lam_iso / (B * B);
        for (int r = 0; r < R; ++r) {
            sGradL[tid * R + r] += sc * sE[tid] * sRx1[r];
            sGradR[tid * R + r] += sc * sX[tid] * sLe1[r];
        }
        __syncthreads();
    }

    // 3. Write updated factors to compact staging buffer
    float* Lo = L_stage + static_cast<size_t>(idx) * D * R;
    float* Ro = R_stage + static_cast<size_t>(idx) * D * R;
    for (int r = 0; r < R; ++r) {
        Lo[tid * R + r] = Lc[tid * R + r] - lr * sGradL[tid * R + r];
        Ro[tid * R + r] = Rc[tid * R + r] - lr * sGradR[tid * R + r];
    }

    // 4. Reduce diagnostics for unit 0 (observer only)
    if (idx == 0) {
        sRed[tid] = num_e; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tot_num = sRed[0];
        sRed[tid] = den_e; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tot_den = sRed[0];
        sRed[tid] = cx2; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tot_cx2 = sRed[0];
        sRed[tid] = x2; __syncthreads();
        for (int o = 32; o > 0; o >>= 1) { if (tid < o) sRed[tid] += sRed[tid + o]; __syncthreads(); }
        float tot_x2 = sRed[0];
        if (tid == 0) {
            *out_rel_tens = sqrtf(tot_num / fmaxf(1e-12f, 0.5f * tot_den));
            *out_e_rat = sqrtf(tot_cx2 / fmaxf(1e-12f, tot_x2));
        }
    }
}

__global__ void commit_d2(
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

} // namespace

int main() {
    constexpr int K = 4096;
    constexpr int n_act = 204; // 5% sparse active
    std::mt19937 rng(242001u);

    std::printf("=== Foundational V5 Research Exp D2: Nonzero-Gradient Functional GPU Pathway Tension + Non-Degeneracy (K=%d, D=%d, r=%d) ===\n",
                K, D, R);

    // Build two genuinely distinct, basis-scrambled conjugate 64D SLR operators A (id=0) and B (id=1)
    auto Q1 = rand_orth(rng, D, R);
    auto Q2 = rand_orth(rng, D, R);
    auto M = rand_orth(rng, R, R);
    auto R1 = rand_orth(rng, R, R), R2 = rand_orth(rng, R, R); // independent hidden basis rotations!
    auto conj8 = [&](const std::vector<float>& Rb, const std::vector<float>& Mb) {
        std::vector<float> tmp(R * R, 0.0f), out(R * R, 0.0f);
        for (int i = 0; i < R; ++i) for (int k = 0; k < R; ++k) for (int j = 0; j < R; ++j) tmp[i * R + j] += Rb[i * R + k] * Mb[k * R + j];
        for (int i = 0; i < R; ++i) for (int k = 0; k < R; ++k) for (int j = 0; j < R; ++j) out[i * R + j] += tmp[i * R + k] * Rb[j * R + k];
        return out;
    };
    auto MA = conj8(R1, M), MB = conj8(R2, M);

    const size_t lr_elems = static_cast<size_t>(K) * D * R;
    std::vector<float> hL(lr_elems, 0.0f), hR(lr_elems, 0.0f);
    // Unit 0 = A = Q1 * MA * Q1^T, Unit 1 = B = Q2 * MB * Q2^T
    for (int d = 0; d < D; ++d) {
        for (int j = 0; j < R; ++j) {
            float la = 0.0f, lb = 0.0f;
            for (int i = 0; i < R; ++i) { la += Q1[d * R + i] * MA[i * R + j]; lb += Q2[d * R + i] * MB[i * R + j]; }
            hL[0 * D * R + d * R + j] = la; hR[0 * D * R + d * R + j] = Q1[d * R + j];
            hL[1 * D * R + d * R + j] = lb; hR[1 * D * R + d * R + j] = Q2[d * R + j];
        }
    }
    // Active units (k = 10, 30, ...) initialized with random orthogonal W0 on local neighbor subspaces (nonzero tension!)
    std::vector<int> hAct(n_act), is_act(K, 0);
    for (int i = 0; i < n_act; ++i) {
        int k = 10 + i * 19;
        hAct[i] = k; is_act[k] = 1;
        auto W0 = rand_orth(rng, R, R);
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < R; ++j) {
                float lc = 0.0f;
                for (int m = 0; m < R; ++m) lc += Q2[d * R + m] * W0[m * R + j];
                hL[static_cast<size_t>(k) * D * R + d * R + j] = lc;
                hR[static_cast<size_t>(k) * D * R + d * R + j] = Q1[d * R + j];
            }
    }
    // Anchors X in Domain 1's active subspace + Gram matrix G_X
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

    float init_rt = 0.0f, init_er = 0.0f, final_rt = 0.0f, final_er = 0.0f;
    // Measure step 0 tension
    pathway_tension_with_nondegen_kernel<<<n_act, 64>>>(dL, dR, dX, dGX, dAct, n_act, 0, 1, 0.06f, 0.35f, dLs, dRs, dRT, dER);
    commit_d2<<<n_act, 64>>>(dL, dR, dLs, dRs, dAct, n_act);
    cudaMemcpy(&init_rt, dRT, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&init_er, dER, sizeof(float), cudaMemcpyDeviceToHost);

    constexpr int kSteps = 400;
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < kSteps; ++it) {
        pathway_tension_with_nondegen_kernel<<<n_act, 64>>>(dL, dR, dX, dGX, dAct, n_act, 0, 1, 0.06f, 0.35f, dLs, dRs, dRT, dER);
        commit_d2<<<n_act, 64>>>(dL, dR, dLs, dRs, dAct, n_act);
    }
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    double us_per_step = (ms * 1000.0) / kSteps;
    cudaMemcpy(&final_rt, dRT, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&final_er, dER, sizeof(float), cudaMemcpyDeviceToHost);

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

    std::printf("  init_relTens=%.4f (E_rat=%.3f) -> final_relTens=%.5f (E_rat=%.3f) in %d steps!\n",
                init_rt, init_er, final_rt, final_er, kSteps);
    std::printf("  us_per_step=%.2f (%.0f steps/s) | all_buffers_finite=%s | inactive_bit_corrupted=%d\n",
                us_per_step, 1e6 / us_per_step, all_fin ? "true" : "false", inact_err);

    std::ofstream jf("research/algebraic_medium/exp_d2_nonzero_gpu_pathway_gpu0.json");
    jf << "{\n  \"experiment\": \"exp_d2_nonzero_gradient_gpu_pathway_tension\",\n"
       << "  \"K\": " << K << ", \"D\": " << D << ", \"r\": " << R << ", \"active_units\": " << n_act << ",\n"
       << "  \"init_rel_tens\": " << init_rt << ", \"init_e_rat\": " << init_er << ",\n"
       << "  \"final_rel_tens\": " << final_rt << ", \"final_e_rat\": " << final_er << ",\n"
       << "  \"us_per_step\": " << us_per_step << ", \"steps_per_sec\": " << (1e6 / us_per_step) << ",\n"
       << "  \"all_buffers_finite\": " << (all_fin ? "true" : "false") << ", \"inactive_bit_corrupted\": " << inact_err << "\n}\n";

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dL); cudaFree(dR); cudaFree(dLs); cudaFree(dRs); cudaFree(dX); cudaFree(dGX); cudaFree(dRT); cudaFree(dER); cudaFree(dAct);
    return 0;
}
