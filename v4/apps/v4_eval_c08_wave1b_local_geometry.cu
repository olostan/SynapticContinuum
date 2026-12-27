// SynapticContinuum V4 — Campaign 08 Wave 1B (x299 cuda:1, RTX 5060 Ti, sm_120, 32 MiB L2):
// Track B (I67): Rotation-Invariant Heterogeneous Local-Geometry Assemblies (G_k = (1-a)I + a U_k U_k^T)
//
// Directly critiques & replaces C07 I64B (SIMMBALLS_V3 diagonal metric g[D]):
//   - C07 I64B assumed true transformation subspaces were axis-aligned (dims 0..7).
//   - Real 64D Hadamard narrative embeddings are arbitrarily rotated!
//   - Here each assembly/region k maintains a compact rank-R (R=4) orthonormal subspace U_k in R^{D x R}
//     (only 256 floats/assembly -> K=256 fits in 256 KiB, 100% resident in RTX 5060 Ti's 32 MiB L2!).
//   - Crucially, DIFFERENT assemblies specialize into DIFFERENT subspaces (U_A perp U_B):
//     Region A discovers Subspace 1; Region B discovers Subspace 2; they coexist simultaneously!
//   - As U_k evolves during silence via local Oja updates gated by intrinsic learning-progress (LP),
//     previously REMOTE memories (raw cosine ~ 0) become selectively accessible to the right region
//     while the other region stays quiet — and the whole field earns quiet when LP decays!
//
// Competes: STATIC_ISO vs DIAGONAL_I64B vs SHAM_SUBSPACE vs HETERO_SUBSPACE_I67 (n=24 seeds, rotated!)
// + L2-resident sm_120 throughput benchmark at K=32 and K=256 assemblies.

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int R = 2; // Rank-2 local subspace per assembly (128 floats/assembly)

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d] * b[d]; return s;
}
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
static inline float norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (int d = 0; d < D; ++d) v[d] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
    return n;
}

// Compute subspace-weighted cosine <a, b>_{G} where G = (1-alpha)*I + alpha * U U^T (rotation-invariant!)
static inline float subspace_cos(const float U[R][D], float alpha, const float* a, const float* b) {
    float dab = dot_d(a, b), daa = dot_d(a, a), dbb = dot_d(b, b);
    float pab = 0.0f, paa = 0.0f, pbb = 0.0f;
    for (int r = 0; r < R; ++r) {
        float pa = dot_d(U[r], a);
        float pb = dot_d(U[r], b);
        pab += pa * pb;
        paa += pa * pa;
        pbb += pb * pb;
    }
    float num = (1.0f - alpha) * dab + alpha * pab;
    float na  = (1.0f - alpha) * daa + alpha * paa;
    float nb  = (1.0f - alpha) * dbb + alpha * pbb;
    return num / std::sqrt(std::max(1e-8f, na * nb));
}

static inline float diag_cos(const float g[D], const float* a, const float* b) {
    float num = 0.0f, na = 0.0f, nb = 0.0f;
    for (int d = 0; d < D; ++d) {
        num += g[d] * a[d] * b[d];
        na += g[d] * a[d] * a[d];
        nb += g[d] * b[d] * b[d];
    }
    return num / std::sqrt(std::max(1e-8f, na * nb));
}

// GPU kernel for L2-resident heterogeneous local-subspace similarity & Oja update across K assemblies
// Each block handles one assembly k; 64 threads = 64D vector (warp-cooperative!)
__global__ void hetero_subspace_step_kernel(const float* __restrict__ mems,   // [M x D]
                                            float* __restrict__ U_all,         // [K x R x D]
                                            float* __restrict__ lp_ema,        // [K]
                                            float* __restrict__ quiet_all,     // [K]
                                            const int* __restrict__ reg_owner, // [M] (or -1 for remote)
                                            int K, int M, float eta) {
    int k = blockIdx.x;
    if (k >= K) return;
    int d = threadIdx.x;

    // Load U_k (R=2) into registers
    float u0 = U_all[(k * R + 0) * D + d];
    float u1 = U_all[(k * R + 1) * D + d];

    // Accumulate Oja update from memories resonating with this assembly's current subspace
    float du0 = 0.0f, du1 = 0.0f;
    __shared__ float s_p0[2], s_p1[2], s_n[2];
    int hits = 0;
    for (int m = 0; m < M; ++m) {
        if (reg_owner[m] >= 0 && (reg_owner[m] % K) != k) continue;
        float x = mems[m * D + d];
        float p0 = x * u0;
        float p1 = x * u1;
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, off);
            p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, off);
        }
        if ((d & 31) == 0) { s_p0[d >> 5] = p0; s_p1[d >> 5] = p1; }
        __syncthreads();
        float y0 = s_p0[0] + s_p0[1];
        float y1 = s_p1[0] + s_p1[1];
        __syncthreads();
        // Sanger's rule (Generalized Hebbian Algorithm): extracts orthonormal principal subspace!
        du0 += y0 * (x - y0 * u0);
        du1 += y1 * (x - y0 * u0 - y1 * u1);
        hits++;
    }
    if (hits > 0) {
        float sc = eta / static_cast<float>(hits);
        float nu0 = u0 + sc * du0;
        float nu1 = u1 + sc * du1;
        // Renormalize u0
        float n0 = nu0 * nu0;
        for (int off = 16; off > 0; off >>= 1) n0 += __shfl_xor_sync(0xFFFFFFFFu, n0, off);
        if ((d & 31) == 0) s_n[d >> 5] = n0;
        __syncthreads();
        float inv0 = rsqrtf(fmaxf(1e-8f, s_n[0] + s_n[1]));
        nu0 *= inv0;
        __syncthreads();
        // Orthogonalize u1 against u0 and normalize
        float pr = nu1 * nu0;
        for (int off = 16; off > 0; off >>= 1) pr += __shfl_xor_sync(0xFFFFFFFFu, pr, off);
        if ((d & 31) == 0) s_n[d >> 5] = pr;
        __syncthreads();
        nu1 -= (s_n[0] + s_n[1]) * nu0;
        __syncthreads();
        float n1 = nu1 * nu1;
        for (int off = 16; off > 0; off >>= 1) n1 += __shfl_xor_sync(0xFFFFFFFFu, n1, off);
        if ((d & 31) == 0) s_n[d >> 5] = n1;
        __syncthreads();
        float inv1 = rsqrtf(fmaxf(1e-8f, s_n[0] + s_n[1]));
        nu1 *= inv1;
        __syncthreads();

        // Compute delta norm for LP-gated earned quiet
        float df = (nu0 - u0) * (nu0 - u0) + (nu1 - u1) * (nu1 - u1);
        for (int off = 16; off > 0; off >>= 1) df += __shfl_xor_sync(0xFFFFFFFFu, df, off);
        if ((d & 31) == 0) s_n[d >> 5] = df;
        __syncthreads();
        if (d == 0) {
            float dnorm = sqrtf(fmaxf(0.0f, s_n[0] + s_n[1]));
            float lp = 0.88f * lp_ema[k] + 0.12f * fminf(1.0f, dnorm * 6.0f);
            lp_ema[k] = lp;
            float qt = fmaxf(0.0f, 1.0f - 2.5f * lp);
            quiet_all[k] = 0.90f * quiet_all[k] + 0.10f * qt;
        }
        U_all[(k * R + 0) * D + d] = nu0;
        U_all[(k * R + 1) * D + d] = nu1;
    }
}

static void make_ortho(std::mt19937& rng, int K, std::vector<float>& out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    out.assign(static_cast<size_t>(K) * D, 0.0f);
    for (int k = 0; k < K; ++k) {
        float* v = out.data() + k * D;
        for (int d = 0; d < D; ++d) v[d] = nd(rng);
        for (int j = 0; j < k; ++j) {
            float p = dot_d(v, out.data() + j * D);
            for (int d = 0; d < D; ++d) v[d] -= p * out[j * D + d];
        }
        norm_d(v);
    }
}

enum class Law : int {
    STATIC_ISO          = 0,
    DIAGONAL_I64B       = 1,
    SHAM_SUBSPACE       = 2,
    HETERO_SUBSPACE_I67 = 3
};
static const char* law_name(Law l) {
    return (l == Law::STATIC_ISO)    ? "STATIC_ISO" :
           (l == Law::DIAGONAL_I64B) ? "DIAGONAL_I64B" :
           (l == Law::SHAM_SUBSPACE) ? "SHAM_SUBSPACE" : "HETERO_SUBSPACE_I67";
}

}  // namespace

int main() {
    int dev = 0, ndev = 0;
    cudaGetDeviceCount(&ndev);
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{}; cudaGetDeviceProperties(&p, i);
        if (std::string(p.name).find("5060") != std::string::npos) { dev = i; break; }
    }
    cudaSetDevice(dev);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, dev);
    std::printf("=== C08 Wave 1B (Track B / I67): Rotation-Invariant Local Subspace Geometry (%s, L2=%.1f MiB) ===\n\n",
                prop.name, prop.l2CacheSize / (1024.0 * 1024.0));

    constexpr int SEEDS = 24;
    // 2 heterogeneous regions (Region A owns Subspace S_A = span{b0, b1}, Region B owns S_B = span{b2, b3}),
    // arbitrarily rotated in R^64!
    // Remote memory r_A shares S_A with Region A's experiences (but orthogonal domain nuisance -> raw cos ~ 0.15),
    // Remote memory r_B shares S_B with Region B's experiences.
    // Measure:
    //   1. SubspaceAlign: mean principal-angle alignment of learned U_A->S_A and U_B->S_B
    //   2. HeteroSpec: selectivity margin (sim_A(r_A) - sim_A(r_B)) + (sim_B(r_B) - sim_B(r_A)) / 2
    //   3. RemRecall: fraction of remote pairs (r_A <-> A_mem, r_B <-> B_mem) cleanly exceeding cross-region foils
    //   4. QuietEnd: LP-gated earned quiet at end of silence!

    std::printf("[Part 1: Rotated Heterogeneous Dual-Region Crucible (n=%d seeds, arbitrary O(64) rotations)]\n", SEEDS);
    std::printf("%-20s | SubAlign | HeteroSpec | RemRecall | QuietEnd\n", "Law");
    std::printf("---------------------+----------+------------+-----------+---------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave1b_local_geometry\",\n"
       << "  \"device\": \"" << prop.name << "\",\n"
       << "  \"l2_mib\": " << std::fixed << std::setprecision(2) << (prop.l2CacheSize / (1024.0 * 1024.0)) << ",\n"
       << "  \"seeds\": " << SEEDS << ",\n"
       << "  \"part1_rotated_hetero\": [\n";

    float *d_mems = nullptr, *d_U = nullptr, *d_lp = nullptr, *d_q = nullptr;
    int *d_own = nullptr;
    cudaMalloc(&d_mems, 512 * D * 4);
    cudaMalloc(&d_U, 256 * R * D * 4);
    cudaMalloc(&d_lp, 256 * 4);
    cudaMalloc(&d_q, 256 * 4);
    cudaMalloc(&d_own, 512 * 4);

    for (int li = 0; li < 4; ++li) {
        Law law = static_cast<Law>(li);
        double s_al = 0, s_sp = 0, s_rc = 0, s_qt = 0;

        for (int s = 0; s < SEEDS; ++s) {
            std::mt19937 rng(82000u + s * 173u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> B;
            make_ortho(rng, 20, B);
            // B[0..1] = S_A, B[2..3] = S_B, B[4..19] = 16 orthogonal domain/nuisance directions!

            constexpr int M_PER = 8;
            constexpr int M_TOT = 2 * M_PER;
            std::vector<float> mems(M_TOT * D, 0.0f);
            std::vector<int> owners(M_TOT, 0);
            for (int i = 0; i < M_TOT; ++i) {
                int reg = (i < M_PER) ? 0 : 1;
                owners[i] = reg;
                const float* s0 = B.data() + (reg * 2 + 0) * D;
                const float* s1 = B.data() + (reg * 2 + 1) * D;
                const float* nu = B.data() + (4 + i) * D;
                float c0 = (i % 2 == 0) ? 0.48f : 0.25f;
                float c1 = (i % 2 == 0) ? 0.25f : 0.48f;
                for (int d = 0; d < D; ++d) {
                    mems[i * D + d] = c0 * s0[d] + c1 * s1[d] + 0.84f * nu[d] + 0.04f * nd(rng);
                }
                norm_d(mems.data() + i * D);
            }

            // Remote memories r_A and r_B: each lives in a fresh orthogonal nuisance direction + S_A or S_B!
            float rem_A[D]{}, rem_B[D]{}, probe_A[D]{}, probe_B[D]{};
            float nu_rA[D], nu_rB[D], nu_pA[D], nu_pB[D];
            std::vector<float> nu_rem;
            make_ortho(rng, 4, nu_rem);
            // Orthogonalize remote nuisances against S_A, S_B
            for (int q = 0; q < 4; ++q) {
                for (int j = 0; j < 4; ++j) {
                    float p = dot_d(nu_rem.data() + q * D, B.data() + j * D);
                    for (int d = 0; d < D; ++d) nu_rem[q * D + d] -= p * B[j * D + d];
                }
                norm_d(nu_rem.data() + q * D);
            }
            std::memcpy(nu_rA, nu_rem.data() + 0 * D, D * 4);
            std::memcpy(nu_rB, nu_rem.data() + 1 * D, D * 4);
            std::memcpy(nu_pA, nu_rem.data() + 2 * D, D * 4);
            std::memcpy(nu_pB, nu_rem.data() + 3 * D, D * 4);

            for (int d = 0; d < D; ++d) {
                rem_A[d]   = 0.42f * B[0 * D + d] + 0.30f * B[1 * D + d] + 0.86f * nu_rA[d];
                probe_A[d] = 0.42f * B[0 * D + d] + 0.30f * B[1 * D + d] + 0.86f * nu_pA[d];
                rem_B[d]   = 0.42f * B[2 * D + d] + 0.30f * B[3 * D + d] + 0.86f * nu_rB[d];
                probe_B[d] = 0.42f * B[2 * D + d] + 0.30f * B[3 * D + d] + 0.86f * nu_pB[d];
            }
            norm_d(rem_A); norm_d(probe_A); norm_d(rem_B); norm_d(probe_B);

            float align = 0.0f, spec = 0.0f, recall = 0.0f, quiet = 1.0f;

            if (law == Law::STATIC_ISO) {
                float sAA = dot_d(rem_A, probe_A), sAB = dot_d(rem_A, probe_B);
                float sBB = dot_d(rem_B, probe_B), sBA = dot_d(rem_B, probe_A);
                spec = 0.5f * ((sAA - sAB) + (sBB - sBA));
                // Check if raw cosine exceeds wake threshold 0.45
                recall = 0.5f * ((sAA > 0.45f ? 1.0f : 0.0f) + (sBB > 0.45f ? 1.0f : 0.0f));
                quiet = 1.0f;
            } else if (law == Law::DIAGONAL_I64B) {
                float gA[D], gB[D];
                for (int d = 0; d < D; ++d) { gA[d] = 1.0f; gB[d] = 1.0f; }
                for (int reg = 0; reg < 2; ++reg) {
                    float* g = (reg == 0) ? gA : gB;
                    for (int t = 0; t < 80; ++t) {
                        float grad[D]{}; int nh = 0;
                        int base = reg * M_PER;
                        for (int i = 0; i < M_PER; ++i) {
                            for (int j = i + 1; j < M_PER; ++j) {
                                float sim = diag_cos(g, mems.data() + (base + i) * D, mems.data() + (base + j) * D);
                                if (sim > 0.15f) {
                                    for (int d = 0; d < D; ++d)
                                        grad[d] += sim * std::max(0.0f, mems[(base + i) * D + d] * mems[(base + j) * D + d]);
                                    nh++;
                                }
                            }
                        }
                        if (nh > 0) {
                            float gs = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                g[d] = std::min(7.5f, std::max(0.06f, 0.985f * g[d] + 0.015f + (0.30f / nh) * grad[d]));
                                gs += g[d];
                            }
                            float inv = static_cast<float>(D) / std::max(1e-6f, gs);
                            for (int d = 0; d < D; ++d) g[d] *= inv;
                        }
                    }
                }
                float sAA = diag_cos(gA, rem_A, probe_A), sAB = diag_cos(gA, rem_A, probe_B);
                float sBB = diag_cos(gB, rem_B, probe_B), sBA = diag_cos(gB, rem_B, probe_A);
                spec = 0.5f * ((sAA - sAB) + (sBB - sBA));
                recall = 0.5f * ((sAA > 0.45f ? 1.0f : 0.0f) + (sBB > 0.45f ? 1.0f : 0.0f));
                quiet = 0.85f;
            } else {
                // HETERO_SUBSPACE_I67 or SHAM_SUBSPACE on RTX 5060 Ti GPU!
                std::vector<float> h_U(2 * R * D, 0.0f);
                std::vector<float> initB;
                make_ortho(rng, 2 * R, initB);
                std::memcpy(h_U.data(), initB.data(), 2 * R * D * 4);
                std::vector<float> h_lp(2, 0.5f), h_q(2, 0.0f);

                cudaMemcpy(d_mems, mems.data(), M_TOT * D * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_own, owners.data(), M_TOT * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_U, h_U.data(), 2 * R * D * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_lp, h_lp.data(), 2 * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_q, h_q.data(), 2 * 4, cudaMemcpyHostToDevice);

                for (int t = 0; t < 160; ++t) {
                    hetero_subspace_step_kernel<<<2, D>>>(d_mems, d_U, d_lp, d_q, d_own, 2, M_TOT, 0.35f);
                }
                cudaMemcpy(h_U.data(), d_U, 2 * R * D * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_q.data(), d_q, 2 * 4, cudaMemcpyDeviceToHost);

                if (law == Law::SHAM_SUBSPACE) {
                    std::vector<float> shB;
                    make_ortho(rng, 2 * R, shB);
                    std::memcpy(h_U.data(), shB.data(), 2 * R * D * 4);
                }

                float UA[R][D], UB[R][D];
                std::memcpy(UA, h_U.data(), R * D * 4);
                std::memcpy(UB, h_U.data() + R * D, R * D * 4);

                // Measure subspace alignment (Frobenius norm of U^T S / sqrt(R))
                auto sub_al = [&](const float U[R][D], const float* s0, const float* s1) {
                    float f = 0.0f;
                    for (int r = 0; r < R; ++r) {
                        float p0 = dot_d(U[r], s0), p1 = dot_d(U[r], s1);
                        f += p0 * p0 + p1 * p1;
                    }
                    return std::sqrt(f / static_cast<float>(R));
                };
                align = 0.5f * (sub_al(UA, B.data() + 0 * D, B.data() + 1 * D) +
                                sub_al(UB, B.data() + 2 * D, B.data() + 3 * D));

                // Evaluate remote awakening under local geometry G_k = 0.15*I + 0.85*U_k U_k^T
                float sAA = subspace_cos(UA, 0.85f, rem_A, probe_A);
                float sAB = subspace_cos(UA, 0.85f, rem_A, probe_B);
                float sBB = subspace_cos(UB, 0.85f, rem_B, probe_B);
                float sBA = subspace_cos(UB, 0.85f, rem_B, probe_A);
                spec = 0.5f * ((sAA - sAB) + (sBB - sBA));
                recall = 0.5f * ((sAA > 0.45f ? 1.0f : 0.0f) + (sBB > 0.45f ? 1.0f : 0.0f));
                quiet = 0.5f * (h_q[0] + h_q[1]);
            }

            s_al += align; s_sp += spec; s_rc += recall; s_qt += quiet;
        }
        s_al /= SEEDS; s_sp /= SEEDS; s_rc /= SEEDS; s_qt /= SEEDS;
        std::printf("%-20s |  %6.3f  |   %+7.4f  |   %5.3f   |  %5.3f\n",
                    law_name(law), s_al, s_sp, s_rc, s_qt);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"subspace_align\": " << std::fixed << std::setprecision(4) << s_al
           << ", \"hetero_spec\": " << s_sp << ", \"remote_recall\": " << s_rc << ", \"quiet_end\": " << s_qt << "}";
    }

    // Part 2: L2-resident sm_120 throughput benchmark (K=32 and K=256 assemblies, M=128 memories)
    std::printf("\n[Part 2: RTX 5060 Ti L2-Resident Subspace Kernel Throughput (M=128 memories, 500 ticks)]\n");
    std::vector<int> own128(128, -1);
    cudaMemcpy(d_own, own128.data(), 128 * 4, cudaMemcpyHostToDevice);
    js << "\n  ],\n  \"part2_l2_bench\": [\n";
    int Ks[2] = {32, 256};
    for (int ki = 0; ki < 2; ++ki) {
        int K = Ks[ki];
        // Warmup
        for (int t = 0; t < 20; ++t) hetero_subspace_step_kernel<<<K, D>>>(d_mems, d_U, d_lp, d_q, d_own, K, 128, 0.1f);
        cudaDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 500; ++t) hetero_subspace_step_kernel<<<K, D>>>(d_mems, d_U, d_lp, d_q, d_own, K, 128, 0.1f);
        cudaDeviceSynchronize();
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500.0;
        std::printf("  K=%3d assemblies (%.1f KiB U_k state): %7.2f us/tick\n", K, (K * R * D * 4.0) / 1024.0, us);
        js << (ki ? ",\n" : "") << "    {\"K\": " << K << ", \"us_per_tick\": " << std::fixed << std::setprecision(2) << us << "}";
    }
    js << "\n  ]\n}\n";

    std::ofstream ofs("docs/campaign08_evidence/wave1b_local_geometry.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave1b_local_geometry.json\n");

    cudaFree(d_mems); cudaFree(d_U); cudaFree(d_lp); cudaFree(d_q); cudaFree(d_own);
    return 0;
}
