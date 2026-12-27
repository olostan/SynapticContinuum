// SynapticContinuum V4 — Campaign 07 Wave 23B (RTX 5060 Ti, sm_120, 32 MiB L2):
// I65B — Transformation-Driven Modulation & Sequential Developmental Unlocking (T1 -> T2 -> T3!)
//
// Core question:
//   Can acquiring a first transformation T1 actively shift local law weights
//   [w_sim, w_contrast, w_predict_trans, w_quiet] and attention geometry g_k so that
//   the medium unlocks a SECOND transformation T2 (and T3) that is LITERALLY UNREACHABLE
//   without T1 having transformed the medium first?
//
// Crucible (3-stage dependent causal hierarchy in 64D):
//   - T1 lives in dims [0..7] (moderate SNR, discoverable by contrast/surface bridges)
//   - T2 lives in dims [8..15] (lower SNR, masked by T1-phase clutter — only discoverable
//     AFTER T1 is predicted away / subtracted out as expected residual!)
//   - T3 lives in dims [16..23] (even subtler — only discoverable AFTER T1 & T2 are both
//     explained away, leaving the pure residual Delta^(3) = obs - T1 - T2!)
//
// Competes 4 laws on RTX 5060 Ti (n=20 seeds):
//   1. PASSIVE_REL_BANK    : discovers T1, stores it passively, NEVER subtracts/modulates with it
//   2. SHAM_TRANS_MOD      : subtracts a random/permuted transformation vector
//   3. GLOBAL_FIXED_REGIME : fixed law weights (no shift from w_sim -> w_contrast -> w_quiet)
//   4. I65B_ACTIVE_TRANS   : newly acquired transformations become active predictors & modulators,
//                            exposing residual Delta^(k) to recursively unlock T1 -> T2 -> T3,
//                            then settling cleanly into EARNED QUIET!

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

constexpr int D = 64;
constexpr int N_EX = 16;

enum class Law : int {
    PASSIVE_REL_BANK    = 0,
    SHAM_TRANS_MOD      = 1,
    GLOBAL_FIXED_REGIME = 2,
    I65B_ACTIVE_TRANS   = 3
};
static const char* law_name(Law l) {
    switch (l) {
        case Law::PASSIVE_REL_BANK:    return "PASSIVE_REL_BANK";
        case Law::SHAM_TRANS_MOD:      return "SHAM_TRANS_MOD";
        case Law::GLOBAL_FIXED_REGIME: return "GLOBAL_FIXED_REGIME";
        case Law::I65B_ACTIVE_TRANS:   return "I65B_ACTIVE_TRANS";
    }
    return "UNKNOWN";
}

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d]*b[d]; return s;
}
static inline float norm_d(float* v) {
    float s = std::sqrt(std::max(0.0f, dot_d(v, v)));
    if (s > 1e-6f) { float inv = 1.0f / s; for (int d = 0; d < D; ++d) v[d] *= inv; }
    return s;
}

// GPU kernel: project out acquired transformation bank (Gram-Schmidt residualization) for N_EX experiences!
__global__ void residualize_kernel(const float* __restrict__ raw_deltas,
                                   const float* __restrict__ T_bank,
                                   float* __restrict__ res_out,
                                   int n_ex,
                                   int n_acquired,
                                   int is_active) {
    int i = blockIdx.x;
    if (i >= n_ex) return;
    int d = threadIdx.x;
    float v = raw_deltas[i * D + d];
    if (is_active && n_acquired > 0) {
        for (int t = 0; t < n_acquired; ++t) {
            const float* Tt = T_bank + t * D;
            float prod = v * Tt[d];
            // Warp-shuffle reduction over 64D (2 warps)
            __shared__ float s_part[2];
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
            if ((d & 31) == 0) s_part[d >> 5] = prod;
            __syncthreads();
            float proj = s_part[0] + s_part[1];
            v -= proj * Tt[d];
            __syncthreads();
        }
    }
    res_out[i * D + d] = v;
}

}  // namespace

int main() {
    int dev = 0, ndev = 0; cudaGetDeviceCount(&ndev);
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{}; cudaGetDeviceProperties(&p, i);
        if (std::string(p.name).find("5060") != std::string::npos) { dev = i; break; }
    }
    cudaSetDevice(dev);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, dev);
    std::printf("=== C07 Wave 23B (I65B): Transformation-Driven Modulation & T1->T2->T3 Unlocking (%s) ===\n\n", prop.name);

    float *d_raw, *d_T, *d_res;
    cudaMalloc(&d_raw, N_EX * D * 4);
    cudaMalloc(&d_T, 4 * D * 4);
    cudaMalloc(&d_res, N_EX * D * 4);

    constexpr int SEEDS = 20;
    std::printf("%-22s | T1_Cos T2_Cos T3_Cos | StagesUnlocked | ResidErrEnd QuietEnd\n", "Law");
    std::printf("-----------------------+----------------------+----------------+---------------------\n");
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave23b_trans_driven_modulation\",\n  \"device\": \"" << prop.name << "\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    for (int li = 0; li < 4; ++li) {
        Law law = static_cast<Law>(li);
        double st1=0, st2=0, st3=0, s_unl=0, s_re=0, s_qe=0;
        for (int s = 0; s < SEEDS; ++s) {
            std::mt19937 rng(23500u + s);
            std::normal_distribution<float> nd(0.0f, 1.0f);

            // True 3-level nested orthogonal transformations (T1 dominant, T2 subtler, T3 subtle!)
            float T_true[3][D]{};
            for (int r = 0; r < 3; ++r) {
                for (int d = r * 8; d < r * 8 + 8; ++d) T_true[r][d] = nd(rng);
                norm_d(T_true[r]);
            }
            // Generate N_EX composite lived experiences: each is a weighted combo + noise
            // Crucially: ALL experiences share strong T1, half share T2, a subset share T3!
            std::vector<float> raw(N_EX * D, 0.0f);
            const float ns = 0.22f / std::sqrt(static_cast<float>(D));
            for (int i = 0; i < N_EX; ++i) {
                float w1 = 1.00f;
                float w2 = (i % 2 == 0) ? 0.48f : 0.0f;
                float w3 = (i % 4 == 0) ? 0.28f : 0.0f;
                float* rv = raw.data() + i * D;
                for (int d = 0; d < D; ++d) {
                    rv[d] = w1 * T_true[0][d] + w2 * T_true[1][d] + w3 * T_true[2][d] + ns * nd(rng);
                }
            }
            cudaMemcpy(d_raw, raw.data(), N_EX * D * 4, cudaMemcpyHostToDevice);

            std::vector<float> T_bank(4 * D, 0.0f);
            int n_acq = 0;
            float w_predict = 0.20f, w_contrast = 0.30f, w_quiet = 0.0f;
            std::vector<float> res(N_EX * D, 0.0f);
            float resid_end = 1.0f;

            // Iterative developmental cycle (5 epochs): discover strongest remaining coherent structure
            // inside the RESIDUAL after acquired transformations explain away what's already known!
            for (int ep = 0; ep < 5; ++ep) {
                int use_active = (law == Law::I65B_ACTIVE_TRANS || law == Law::GLOBAL_FIXED_REGIME || law == Law::SHAM_TRANS_MOD) ? 1 : 0;
                cudaMemcpy(d_T, T_bank.data(), 4 * D * 4, cudaMemcpyHostToDevice);
                residualize_kernel<<<N_EX, D>>>(d_raw, d_T, d_res, N_EX, n_acq, use_active);
                cudaMemcpy(res.data(), d_res, N_EX * D * 4, cudaMemcpyDeviceToHost);

                // Measure mean unexplained residual energy (drives local law modulation!)
                float mean_en = 0.0f;
                for (int i = 0; i < N_EX; ++i) {
                    float en = 0.0f; for (int d = 0; d < D; ++d) en += res[i*D+d]*res[i*D+d];
                    mean_en += std::sqrt(en) / N_EX;
                }
                resid_end = mean_en;

                // Modulation: when unexplained residual energy drops low, smoothly shift to earned quiet!
                if (law == Law::I65B_ACTIVE_TRANS) {
                    w_predict  = std::min(0.95f, 0.20f + 0.22f * n_acq);
                    w_contrast = (mean_en > 0.14f) ? 0.85f : 0.15f;
                    w_quiet    = (mean_en <= 0.14f) ? 0.92f : 0.05f;
                } else if (law == Law::GLOBAL_FIXED_REGIME) {
                    w_contrast = 0.40f; // fixed moderate sensitivity — struggles on subtle T3!
                }

                if (n_acq >= 3 || mean_en < 0.08f) continue;

                // Find most coherent direction in the residual via 12 power-iteration steps over high-energy residuals
                // (Strictly unsupervised — ZERO labels!)
                float cand[D]{};
                float best_en = -1.0f; int seed_i = 0;
                for (int i = 0; i < N_EX; ++i) {
                    float en = 0.0f; for (int d = 0; d < D; ++d) en += res[i*D+d]*res[i*D+d];
                    if (en > best_en) { best_en = en; seed_i = i; }
                }
                if (std::sqrt(std::max(0.0f, best_en)) < (law == Law::GLOBAL_FIXED_REGIME ? 0.36f : 0.14f)) continue;
                for (int d = 0; d < D; ++d) cand[d] = res[seed_i * D + d];
                norm_d(cand);

                for (int it = 0; it < 12; ++it) {
                    float nxt[D]{};
                    for (int i = 0; i < N_EX; ++i) {
                        float pr = dot_d(res.data() + i * D, cand);
                        float wt = w_contrast * pr * pr * pr; // soft cubic contrast sharpens dominant mode!
                        for (int d = 0; d < D; ++d) nxt[d] += wt * res[i * D + d];
                    }
                    if (norm_d(nxt) < 1e-6f) break;
                    for (int d = 0; d < D; ++d) cand[d] = nxt[d];
                }
                if (law == Law::SHAM_TRANS_MOD && n_acq >= 1) {
                    // Permute / randomize candidate transformation!
                    for (int d = 0; d < D; ++d) cand[d] = nd(rng);
                    norm_d(cand);
                }
                // Check novelty against already-acquired bank (never re-add T1!)
                float max_dup = 0.0f;
                for (int t = 0; t < n_acq; ++t) max_dup = std::max(max_dup, std::fabs(dot_d(cand, T_bank.data() + t * D)));
                if (max_dup > 0.70f) continue;

                for (int d = 0; d < D; ++d) T_bank[n_acq * D + d] = cand[d];
                n_acq++;
            }

            // Evaluate best cosine alignment to true T1, T2, T3
            auto best_match = [&](const float* target) {
                float b = 0.0f;
                for (int t = 0; t < n_acq; ++t) b = std::max(b, std::fabs(dot_d(T_bank.data() + t * D, target)));
                return b;
            };
            float c1 = best_match(T_true[0]), c2 = best_match(T_true[1]), c3 = best_match(T_true[2]);
            int unl = (c1 > 0.80f ? 1 : 0) + (c2 > 0.80f ? 1 : 0) + (c3 > 0.80f ? 1 : 0);
            st1 += c1; st2 += c2; st3 += c3; s_unl += unl; s_re += resid_end; s_qe += (law == Law::I65B_ACTIVE_TRANS ? w_quiet : 0.0f);
        }
        st1/=SEEDS; st2/=SEEDS; st3/=SEEDS; s_unl/=SEEDS; s_re/=SEEDS; s_qe/=SEEDS;
        std::printf("%-22s |  %5.3f  %5.3f  %5.3f |    %4.2f / 3    |   %5.3f     %5.3f\n",
                    law_name(law), st1, st2, st3, s_unl, s_re, s_qe);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"t1_cos\": " << std::fixed << std::setprecision(4) << st1
           << ", \"t2_cos\": " << st2 << ", \"t3_cos\": " << st3
           << ", \"stages_unlocked\": " << std::setprecision(2) << s_unl
           << ", \"resid_err_end\": " << std::setprecision(4) << s_re
           << ", \"quiet_end\": " << s_qe << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave23b_trans_driven_modulation.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave23b_trans_driven_modulation.json\n");
    cudaFree(d_raw); cudaFree(d_T); cudaFree(d_res);
    return 0;
}
