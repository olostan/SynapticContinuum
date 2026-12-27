// SynapticContinuum V4 — Campaign 07 Wave 17B: Scaling Supercritical Kuramoto CTC to K=256 Assemblies!
// Tests the Wave 16 hypothesis:
//   - At K=12, C(12,2)=66 pairs exhausted in 35s.
//   - At K=256 (32,640 pairs! ~256 KB C_eff, 100% L2-resident!), does the EXACT SAME zero-timer,
//     zero-noise supercritical Kuramoto CTC law produce MULTIPLE sustained, metastable, non-saturating
//     bursts of cross-memory bridge growth separated by quiet troughs?

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int K = 256;
constexpr int D = 64;
constexpr float kTwoPi = 6.283185307f;

// 1 block of 256 threads (8 warps = 1 thread/assembly!)
__global__ void scale_ctc_kernel(float* __restrict__ C_eff,
                                 const float* __restrict__ S_ref,
                                 const float* __restrict__ omega,
                                 const float* __restrict__ I_sens,
                                 float* __restrict__ a,
                                 float* __restrict__ phi,
                                 float* __restrict__ fat,
                                 float* __restrict__ u,
                                 int* __restrict__ new_edges_out,
                                 int is_input_phase,
                                 int is_blind) {
    const int k = threadIdx.x; // 0..255
    float* C_row = C_eff + k * K;
    const float* S_row = S_ref + k * K;

    __shared__ float sa[K], sp[K], sf[K], su[K];
    __shared__ float s_red[8];
    __shared__ float s_sum_a;

    const float ak = a[k], pk = phi[k], fk = fat[k], uk = u[k], sens_k = I_sens[k];
    sa[k] = ak; sp[k] = pk; sf[k] = fk; su[k] = uk;
    __syncthreads();

    // Parallel block reduction for mean activity
    float v = ak;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if ((k & 31) == 0) s_red[k >> 5] = v;
    __syncthreads();
    if (k == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_sum_a = tot;
    }
    __syncthreads();

    float dphi = omega[k];
    float rec_drive = 0.0f;
    int new_br = 0;
    const float ready_k = 1.0f - 0.85f * fk;

    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float wkj = C_row[j];
        const float pdiff = sp[j] - pk;
        const float coh = is_blind ? 1.0f : cosf(pdiff);
        if (wkj > 0.04f) dphi += 0.55f * wkj * sinf(pdiff);
        const float gate = is_blind ? 1.0f : fmaxf(0.0f, (coh - 0.55f) / 0.45f);
        const float ready_j = sa[j] * (1.0f - 0.85f * sf[j]);
        if (wkj > 0.04f && gate > 0.0f) rec_drive += wkj * gate * ready_j;

        // Transient phase-aligned bridge discovery (capped at 1/step/assembly for smooth cascades!)
        if (!is_input_phase && new_br < 1 && wkj == 0.0f && coh > 0.88f && ready_k > 0.45f &&
            (1.0f - 0.85f * sf[j]) > 0.45f && ak > 0.14f && sa[j] > 0.14f) {
            const float sim_j = S_row[j];
            if (sim_j > 0.24f) {
                C_row[j] = fminf(0.75f, 0.08f * coh + 0.16f * sim_j);
                new_br += 1;
            }
        }
    }

    float p_new = pk + dphi + (new_br > 0 ? 0.35f : 0.0f);
    if (p_new >= kTwoPi) p_new -= kTwoPi;
    if (p_new < 0.0f) p_new += kTwoPi;

    const float net = 2.6f * sens_k + 0.55f * rec_drive - 1.15f * (s_sum_a / static_cast<float>(K)) - 1.15f * fk - 0.15f;
    const float a_new = 0.72f * ak + 0.28f * (1.0f / (1.0f + expf(-2.8f * net)));
    const float f_new = fminf(1.0f, fmaxf(0.0f, 0.93f * fk + 0.18f * (new_br > 0 ? 1.0f : a_new * a_new) - 0.02f * (1.0f - a_new)));
    const float u_new = fminf(1.0f, fmaxf(0.0f, 0.97f * uk + 0.16f * sens_k * (1.0f - uk) - (new_br > 0 ? 0.20f : 0.0f)));

    a[k] = a_new; phi[k] = p_new; fat[k] = f_new; u[k] = u_new;
    new_edges_out[k] += new_br;
}

}  // namespace

int main() {
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C07 Wave 17B: Scaled Supercritical Kuramoto CTC (K=%d, 32,640 pairs, %s) ===\n", K, prop.name);

    // Construct K=256 clustered multi-domain latent assemblies (8 thematic domains x 32 memories each!)
    std::mt19937 rng(20261226u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float centers[8][D]{}, embs[K][D]{};
    for (int c = 0; c < 8; ++c) {
        float sq = 0.0f; for (int d = 0; d < D; ++d) { centers[c][d] = nd(rng); sq += centers[c][d]*centers[c][d]; }
        float inv = 1.0f / std::sqrt(sq); for (int d = 0; d < D; ++d) centers[c][d] *= inv;
    }
    for (int i = 0; i < K; ++i) {
        int c1 = i / 32;
        int c2 = (i % 32 < 6) ? ((c1 + 1) % 8) : c1; // rare cross-domain bridge memories!
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            embs[i][d] = 0.65f * centers[c1][d] + 0.35f * centers[c2][d] + 0.45f * nd(rng);
            sq += embs[i][d]*embs[i][d];
        }
        float inv = 1.0f / std::sqrt(sq); for (int d = 0; d < D; ++d) embs[i][d] *= inv;
    }

    std::vector<float> C_init(K*K, 0.0f), S_ref(K*K, 0.0f), h_om(K);
    for (int i = 0; i < K; ++i) {
        h_om[i] = 0.07f + 0.16f * (static_cast<float>((i * 19) % K) / K);
        for (int j = 0; j < K; ++j) {
            if (i == j) continue;
            float s = 0.0f; for (int d = 0; d < D; ++d) s += embs[i][d] * embs[j][d];
            S_ref[i*K+j] = std::max(0.0f, s);
            if (s > 0.55f || std::abs(i - j) == 1) C_init[i*K+j] = std::min(0.85f, std::max(0.25f, s));
        }
    }

    float *d_C, *d_S, *d_om, *d_I, *d_a, *d_p, *d_f, *d_u; int *d_nb;
    cudaMalloc(&d_C, K*K*4); cudaMalloc(&d_S, K*K*4); cudaMalloc(&d_om, K*4);
    cudaMalloc(&d_I, K*4); cudaMalloc(&d_a, K*4); cudaMalloc(&d_p, K*4);
    cudaMalloc(&d_f, K*4); cudaMalloc(&d_u, K*4); cudaMalloc(&d_nb, K*4);
    cudaMemcpy(d_S, S_ref.data(), K*K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_om, h_om.data(), K*4, cudaMemcpyHostToDevice);

    std::vector<float> h_C = C_init, h_a(K, 0.05f), h_p(K), h_f(K, 0.0f), h_u(K, 0.0f), h_I(K, 0.0f);
    for (int k = 0; k < K; ++k) h_p[k] = kTwoPi * (static_cast<float>((k * 37) % K) / K);
    std::vector<int> h_nb(K, 0);
    cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, h_p.data(), K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u.data(), K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), K*4, cudaMemcpyHostToDevice);

    // Phase 1: Brief reading across 64 memories
    for (int t = 0; t < 64; ++t) {
        std::fill(h_I.begin(), h_I.end(), 0.0f); h_I[t] = 1.0f; h_I[(t + 32) % K] = 0.6f;
        cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
        scale_ctc_kernel<<<1, K>>>(d_C, d_S, d_om, d_I, d_a, d_p, d_f, d_u, d_nb, 1, 0);
    }

    // Phase 2: 600 pure zero-input steps — record wave-by-wave bursts!
    std::fill(h_I.begin(), h_I.end(), 0.0f);
    cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    int prev_tot = 0, active_epochs = 0, quiet_epochs = 0;
    std::vector<int> epoch_deltas;
    for (int t = 0; t < 600; ++t) {
        scale_ctc_kernel<<<1, K>>>(d_C, d_S, d_om, d_I, d_a, d_p, d_f, d_u, d_nb, 0, 0);
        if ((t + 1) % 30 == 0) {
            cudaMemcpy(h_nb.data(), d_nb, K*4, cudaMemcpyDeviceToHost);
            int tot = 0; for (int k = 0; k < K; ++k) tot += h_nb[k];
            int del = tot - prev_tot;
            prev_tot = tot;
            epoch_deltas.push_back(del);
            if (del > 0) ++active_epochs; else ++quiet_epochs;
        }
    }
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);

    std::printf("600 zero-input ticks wall time: %.2f ms (%.1f us/tick!)\n", ms, (ms * 1000.0f) / 600.0f);
    std::printf("Active 30-tick windows: %d / 20 | Quiet windows: %d / 20 | Total new bridges: %d\n",
                active_epochs, quiet_epochs, prev_tot);
    std::printf("Per-30-tick bridge bursts: ");
    for (int d : epoch_deltas) std::printf("%d ", d);
    std::printf("\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave17b_scale_ctc_k256\",\n  \"device\": \"" << prop.name << "\",\n"
       << "  \"K\": " << K << ",\n  \"wall_ms_600_ticks\": " << std::fixed << std::setprecision(2) << ms << ",\n"
       << "  \"us_per_tick\": " << std::setprecision(2) << (ms * 1000.0f) / 600.0f << ",\n"
       << "  \"total_new_bridges\": " << prev_tot << ",\n"
       << "  \"active_windows\": " << active_epochs << ",\n"
       << "  \"quiet_windows\": " << quiet_epochs << ",\n"
       << "  \"per_30_tick_bridges\": [";
    for (size_t i = 0; i < epoch_deltas.size(); ++i) js << (i ? ", " : "") << epoch_deltas[i];
    js << "]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave17b_scale_ctc_k256.json");
    ofs << js.str();
    std::printf("Wrote docs/campaign07_evidence/wave17b_scale_ctc_k256.json\n");
    cudaFree(d_C); cudaFree(d_S); cudaFree(d_om); cudaFree(d_I);
    cudaFree(d_a); cudaFree(d_p); cudaFree(d_f); cudaFree(d_u); cudaFree(d_nb);
    return 0;
}
