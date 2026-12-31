// Campaign 15 Phase II — Continuum-G GPU Kernel for Parallel Compositional Candidate Evaluation
// Evaluates candidate composed operators (U_cand, b_cand) across preserved raw episodic anchors
// in parallel on CUDA (sm_86 / sm_120).

#include "cg_types.hpp"
#include <cuda_runtime.h>
#include <cstdio>

namespace cg {

__global__ void k_score_cands(const float* anc_x, const float* anc_y, int n_anc,
                              const float* center, const float* cand_U, const float* cand_b,
                              int n_cands, float* out_err) {
    int c = blockIdx.x;
    int t = threadIdx.x;
    if (c >= n_cands || t >= n_anc) return;

    const float* ax = anc_x + (size_t)t * D;
    const float* ay = anc_y + (size_t)t * D;
    const float* U  = cand_U + (size_t)c * D * D;
    const float* b  = cand_b + (size_t)c * D;

    float dx[D];
    for (int i = 0; i < D; ++i) dx[i] = ax[i] - center[i];

    float e2 = 0.0f;
    for (int i = 0; i < D; ++i) {
        float s = center[i] + b[i];
        const float* Ui = U + i * D;
        for (int j = 0; j < D; ++j) s += Ui[j] * dx[j];
        float diff = ay[i] - s;
        e2 += diff * diff;
    }
    out_err[(size_t)c * n_anc + t] = e2;
}

void gpu_score_seq_candidates(int gpu_id, const float* h_anc_x, const float* h_anc_y, int n_anc,
                              const float* h_center, const float* h_cand_U, const float* h_cand_b,
                              int n_cands, float* h_out_err) {
    if (n_cands <= 0 || n_anc <= 0) return;
    cudaSetDevice(gpu_id);
    float *d_ax = nullptr, *d_ay = nullptr, *d_c = nullptr, *d_U = nullptr, *d_b = nullptr, *d_e = nullptr;
    cudaMalloc(&d_ax, (size_t)n_anc * D * sizeof(float));
    cudaMalloc(&d_ay, (size_t)n_anc * D * sizeof(float));
    cudaMalloc(&d_c,  D * sizeof(float));
    cudaMalloc(&d_U,  (size_t)n_cands * D * D * sizeof(float));
    cudaMalloc(&d_b,  (size_t)n_cands * D * sizeof(float));
    cudaMalloc(&d_e,  (size_t)n_cands * n_anc * sizeof(float));

    cudaMemcpy(d_ax, h_anc_x, (size_t)n_anc * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ay, h_anc_y, (size_t)n_anc * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c,  h_center, D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_U,  h_cand_U, (size_t)n_cands * D * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b,  h_cand_b, (size_t)n_cands * D * sizeof(float), cudaMemcpyHostToDevice);

    k_score_cands<<<n_cands, n_anc>>>(d_ax, d_ay, n_anc, d_c, d_U, d_b, n_cands, d_e);
    cudaMemcpy(h_out_err, d_e, (size_t)n_cands * n_anc * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_ax); cudaFree(d_ay); cudaFree(d_c);
    cudaFree(d_U);  cudaFree(d_b);  cudaFree(d_e);
}

} // namespace cg
