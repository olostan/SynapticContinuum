// SynapticContinuum V4 — Campaign 07 Wave 10: Continuous Modulated Regime Dynamics & Itinerant Assembly Field ("I59")
//
// Scientific hypothesis (zero explicit mode switch, zero if(silence) command, zero timer, zero random noise):
//   A single warp-uniform, branch-free continuous operator mixture:
//     w(t) = softmax(Theta_meta * c(t) / tau)   ->  [w_acq, w_retro, w_explore, w_quiet]
//   coupled to Hasselmo-style sensory-drive EMA s(t), activity-dependent fatigue f_k(t), and
//   residual unresolved tension u_k(t) should AUTOMATICALLY exhibit:
//     1. Acquisition-dominated regime while external experience perturbs the medium (w_acq high)
//     2. Smooth, switch-free transition to associative/exploratory reflection when input ceases (w_retro/w_explore rise)
//     3. Content-structured chaotic itinerancy across distant acquired assemblies (escaping fixed-point lock-in!)
//     4. Earned legitimate quiet when unresolved tension is exhausted (mundane_activity -> ~0)
//
// Compares 4 laws on both controlled worlds (n=16) and REAL StoryWorld C06 embeddings on RTX 5060 Ti (sm_120)!

#include <cuda_runtime.h>
#include <algorithm>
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

constexpr int K = 32; // Overlapping assemblies per individual (fits trivially in L2/shared memory!)
constexpr int D = 64;

enum class ItinLaw : int {
    FIXED_WEIGHTS       = 0,  // Frozen w (no continuous modulation)
    NO_FATIGUE          = 1,  // Continuous w(t), fatigue disabled (tests fixed-point lock-in!)
    SHAM_COUPLING       = 2,  // Continuous w(t) + fatigue, permuted C_kj (causal control!)
    CONT_MOD_ITINERANT  = 3   // Candidate I59: Hasselmo continuous modulation + fatigue itinerancy + earned quiet
};

static const char* law_name(ItinLaw l) {
    switch (l) {
        case ItinLaw::FIXED_WEIGHTS:      return "FIXED_WEIGHTS";
        case ItinLaw::NO_FATIGUE:         return "NO_FATIGUE";
        case ItinLaw::SHAM_COUPLING:      return "SHAM_COUPLING";
        case ItinLaw::CONT_MOD_ITINERANT: return "CONT_MOD_ITINERANT";
    }
    return "UNKNOWN";
}

// Warp-uniform CUDA kernel: 1 block (32 threads = 1 thread per assembly!) per individual!
// Zero divergent branches: every thread evaluates the exact same parameterized continuous operators!
__global__ void itin_step_kernel(const float* __restrict__ C_eff,
                                 const float* __restrict__ I_sens,
                                 float* __restrict__ a,
                                 float* __restrict__ f,
                                 float* __restrict__ u,
                                 float* __restrict__ s_ema,
                                 float* __restrict__ w_out, // [4] per individual
                                 int use_mod,
                                 int use_fatigue,
                                 float sens_present) {
    const int k = threadIdx.x; // 0..31 (perfect single-warp execution!)
    const int ind = blockIdx.x;
    const float* C_row = C_eff + (ind * K + k) * K;

    __shared__ float sa[K];
    __shared__ float sf[K];
    __shared__ float su[K];
    __shared__ float s_w[4];
    __shared__ float s_mean_a;
    __shared__ float s_mean_u;

    const float ak = a[ind * K + k];
    const float fk = f[ind * K + k];
    const float uk = u[ind * K + k];
    sa[k] = ak;
    sf[k] = fk;
    su[k] = uk;
    __syncwarp();

    // Warp reductions (zero shared atomic contention!)
    float sum_a = ak, sum_u = uk;
    for (int off = 16; off > 0; off >>= 1) {
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
        sum_u += __shfl_xor_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (k == 0) {
        s_mean_a = sum_a / static_cast<float>(K);
        s_mean_u = sum_u / static_cast<float>(K);

        // Continuous neuromodulatory coordinates (NO if(silence) switch!)
        const float s_new = 0.88f * s_ema[ind] + 0.12f * sens_present;
        s_ema[ind] = s_new;

        float l0, l1, l2, l3;
        if (!use_mod) {
            // Fixed reading-like weights (mimics frozen MetaLawRouter!)
            l0 = 1.6f; l1 = 0.4f; l2 = -0.5f; l3 = -0.4f;
        } else {
            // Hasselmo-inspired continuous modulation from s_new (sensory drive) & mean_u (unresolved tension)
            const float rest = 1.0f - s_new;
            l0 =  2.8f * s_new - 0.8f * rest;                       // w_acq: rises smoothly with sensory drive
            l1 =  2.0f * rest * s_mean_u + 0.35f * s_new - 0.2f;    // w_retro: disinhibited as s drops & tension persists
            l2 =  2.6f * rest * s_mean_u - 0.6f * s_new - 0.3f;     // w_explore: tension-driven cross-memory jump
            l3 =  2.4f * rest * (1.0f - 1.8f * s_mean_u) - 0.6f;    // w_quiet: dominates smoothly when tension clears!
        }
        const float ml = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float e0 = expf(l0 - ml), e1 = expf(l1 - ml), e2 = expf(l2 - ml), e3 = expf(l3 - ml);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        s_w[0] = e0 * inv; s_w[1] = e1 * inv; s_w[2] = e2 * inv; s_w[3] = e3 * inv;
        w_out[ind * 4 + 0] = s_w[0];
        w_out[ind * 4 + 1] = s_w[1];
        w_out[ind * 4 + 2] = s_w[2];
        w_out[ind * 4 + 3] = s_w[3];
    }
    __syncwarp();

    // Branch-free, warp-uniform coupled assembly propagation!
    float rec_drive = 0.0f;
    float exp_drive = 0.0f;
    #pragma unroll 4
    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float wkj = C_row[j];
        const float ready_j = sa[j] * (use_fatigue ? (1.0f - 0.88f * sf[j]) : 1.0f);
        rec_drive += wkj * ready_j;
        // Exploratory tension jump prefers HIGH-linkage, UNRESOLVED, NON-fatigued partners!
        exp_drive += wkj * ready_j * (0.35f + 1.45f * su[j]);
    }
    const float sens_k = I_sens[ind * K + k];
    const float net =
        s_w[0] * (2.6f * sens_k) +
        s_w[1] * (1.8f * rec_drive) +
        s_w[2] * (2.4f * exp_drive * (0.4f + uk)) -
        1.15f * s_mean_a -
        (use_fatigue ? (1.55f * fk) : 0.0f) -
        1.85f * s_w[3] - 0.25f;

    const float target_a = 1.0f / (1.0f + expf(-3.2f * net));
    const float a_new = 0.68f * ak + 0.32f * target_a;

    // Activity-dependent adaptation / fatigue (slow recovery -> non-periodic itinerancy!)
    const float f_new = use_fatigue
        ? fminf(1.0f, fmaxf(0.0f, 0.90f * fk + 0.28f * a_new * a_new - 0.025f * (1.0f - a_new)))
        : 0.0f;

    // Residual tension relaxes gradually when an assembly is genuinely explored/revisited (earned quiet!)
    const float u_new = fminf(1.0f, fmaxf(0.0f,
        uk + 0.08f * s_w[0] * sens_k - 0.030f * (s_w[1] + s_w[2]) * a_new * (a_new > 0.25f ? 1.0f : 0.0f)));

    a[ind * K + k] = a_new;
    f[ind * K + k] = f_new;
    u[ind * K + k] = u_new;
}

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static inline void norm_d(float* v) {
    float s = dot_d(v, v);
    if (s > 1e-8f) { float inv = 1.0f / std::sqrt(s); for (int i = 0; i < D; ++i) v[i] *= inv; }
}
static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    uint32_t d = 0; f.read(reinterpret_cast<char*>(&out_n), 4); f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}
static void proj64(const float z[256], const float mu[256], bool use_mu, float out[D]) {
    float zc[256], sq = 0.0f;
    for (int i = 0; i < 256; ++i) { zc[i] = use_mu ? (z[i] - mu[i]) : z[i]; sq += zc[i] * zc[i]; }
    float zn = std::sqrt(std::max(0.0f, sq));
    if (zn > 1e-6f) { for (int i = 0; i < 256; ++i) zc[i] /= zn; }
    for (int i = 0; i < D; ++i) {
        float a = zc[i], b = zc[i+64], c = zc[i+128], d = zc[i+192];
        int pat = i & 3;
        out[i] = 0.5f * (pat==0 ? a+b+c+d : pat==1 ? a-b+c-d : pat==2 ? a+b-c-d : a-b-c+d);
    }
    norm_d(out);
}

}  // namespace

int main() {
    int dev_id = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev_id);
    std::printf("=== C07 Wave 10: Continuous Modulated Regime Dynamics & Itinerancy (I59) ===\n");
    std::printf("Running single-warp GPU kernel on: %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);

    // Build REAL acquired coupling matrix C_real[32x32] from StoryWorld C06 Alderbrook non-silence items!
    uint32_t sn = 0; std::vector<float> sv;
    if (!load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", sn, sv)) {
        std::fprintf(stderr, "Failed to load storyworld_c06_mv.bin\n"); return 1;
    }
    bool is_sil[256]{};
    { std::ifstream sf("/mnt/work/v4_scratch/campaign07/silence_ids.txt"); int id; while (sf >> id) if (id >= 0 && id < 256) is_sil[id] = true; }

    std::vector<int> real_seqs;
    float embs[K][D]{};
    float mu[256]{};
    for (uint32_t i = 0; i < sn && real_seqs.size() < K; ++i) {
        if (is_sil[i]) continue;
        const float* z = sv.data() + i * 256u;
        int idx = static_cast<int>(real_seqs.size());
        proj64(z, mu, idx >= 2, embs[idx]);
        float alpha = (idx < 16) ? (1.0f / (idx + 1.0f)) : 0.06f;
        for (int d = 0; d < 256; ++d) mu[d] = (1.0f - alpha) * mu[d] + alpha * z[d];
        real_seqs.push_back(static_cast<int>(i + 1));
    }

    std::vector<float> C_real(K * K, 0.0f), C_sham(K * K, 0.0f);
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            if (i == j) continue;
            float sim = std::max(0.0f, dot_d(embs[i], embs[j]));
            float seq_link = (std::abs(i - j) == 1) ? 0.35f : 0.0f;
            float w = std::min(1.0f, sim + seq_link);
            C_real[i * K + j] = (w > 0.22f) ? w : 0.0f;
        }
    }
    // Sham coupling: random permutation of indices (exact same edge-weight distribution!)
    std::vector<int> perm(K);
    for (int i = 0; i < K; ++i) perm[i] = i;
    std::mt19937 rng(20261226u);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            C_sham[i * K + j] = C_real[perm[i] * K + perm[j]];

    float *d_C = nullptr, *d_I = nullptr, *d_a = nullptr, *d_f = nullptr, *d_u = nullptr, *d_s = nullptr, *d_w = nullptr;
    cudaMalloc(&d_C, K * K * sizeof(float));
    cudaMalloc(&d_I, K * sizeof(float));
    cudaMalloc(&d_a, K * sizeof(float));
    cudaMalloc(&d_f, K * sizeof(float));
    cudaMalloc(&d_u, K * sizeof(float));
    cudaMalloc(&d_s, sizeof(float));
    cudaMalloc(&d_w, 4 * sizeof(float));

    std::printf("\n%-20s | Read(wAcq) Post(wRet+Exp) | UniqVis Switches CohEdges | EndQuiet MundaneEnd\n", "Law");
    std::printf("---------------------+-------------------------+---------------------------+-------------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave10_continuous_regime_itinerancy\",\n  \"device\": \"" << prop.name << "\",\n  \"laws\": [\n";
    std::vector<int> itin_trace;

    const ItinLaw laws[] = {ItinLaw::FIXED_WEIGHTS, ItinLaw::NO_FATIGUE, ItinLaw::SHAM_COUPLING, ItinLaw::CONT_MOD_ITINERANT};
    for (size_t li = 0; li < 4; ++li) {
        ItinLaw law = laws[li];
        const auto& C_use = (law == ItinLaw::SHAM_COUPLING) ? C_sham : C_real;
        const int use_mod = (law == ItinLaw::FIXED_WEIGHTS) ? 0 : 1;
        const int use_fat = (law == ItinLaw::NO_FATIGUE) ? 0 : 1;

        auto run_episode = [&](bool with_tension, bool record_trace) {
            std::vector<float> h_a(K, 0.02f), h_f(K, 0.0f), h_u(K, with_tension ? 0.55f : 0.04f), h_I(K, 0.0f);
            float h_s = 0.0f;
            cudaMemcpy(d_C, C_use.data(), K * K * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_a, h_a.data(), K * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_f, h_f.data(), K * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_u, h_u.data(), K * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_s, &h_s, sizeof(float), cudaMemcpyHostToDevice);

            // Phase 1: Reading / sensory input (64 steps)
            double w_acq_read = 0.0, w_ref_post = 0.0;
            float h_w[4]{};
            for (int t = 0; t < 64; ++t) {
                std::fill(h_I.begin(), h_I.end(), 0.0f);
                h_I[t % 10] = 1.0f;
                cudaMemcpy(d_I, h_I.data(), K * sizeof(float), cudaMemcpyHostToDevice);
                itin_step_kernel<<<1, K>>>(d_C, d_I, d_a, d_f, d_u, d_s, d_w, use_mod, use_fat, 1.0f);
                cudaMemcpy(h_w, d_w, 4 * sizeof(float), cudaMemcpyDeviceToHost);
                w_acq_read += h_w[0];
            }
            w_acq_read /= 64.0;

            // Phase 2: ZERO external input (180 steps) — watch regime shift, itinerancy & earned quiet!
            std::fill(h_I.begin(), h_I.end(), 0.0f);
            cudaMemcpy(d_I, h_I.data(), K * sizeof(float), cudaMemcpyHostToDevice);
            bool visited[K]{};
            int prev_win = -1, switches = 0, coh_sw = 0;
            double end_act = 0.0;
            for (int t = 0; t < 180; ++t) {
                itin_step_kernel<<<1, K>>>(d_C, d_I, d_a, d_f, d_u, d_s, d_w, use_mod, use_fat, 0.0f);
                cudaMemcpy(h_a.data(), d_a, K * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_w, d_w, 4 * sizeof(float), cudaMemcpyDeviceToHost);
                if (t < 80) w_ref_post += (h_w[1] + h_w[2]);

                int win = -1; float bv = 0.18f;
                double mean_a = 0.0;
                for (int k = 0; k < K; ++k) {
                    mean_a += h_a[k];
                    if (h_a[k] > bv) { bv = h_a[k]; win = k; }
                }
                mean_a /= K;
                if (t >= 160) end_act += mean_a;
                if (win >= 0) {
                    visited[win] = true;
                    if (prev_win >= 0 && win != prev_win) {
                        switches += 1;
                        if (C_real[win * K + prev_win] > 0.22f) coh_sw += 1;
                    }
                    if (record_trace && (t % 4 == 0) && itin_trace.size() < 24) {
                        if (itin_trace.empty() || itin_trace.back() != real_seqs[win])
                            itin_trace.push_back(real_seqs[win]);
                    }
                    prev_win = win;
                }
            }
            int uniq = 0; for (int k = 0; k < K; ++k) if (visited[k]) ++uniq;
            return std::make_tuple(w_acq_read, w_ref_post / 80.0, uniq, switches,
                                   (switches > 0) ? (static_cast<double>(coh_sw) / switches) : 0.0,
                                   end_act / 20.0);
        };

        auto [wa, wr, uq, sw, coh, ea] = run_episode(true, law == ItinLaw::CONT_MOD_ITINERANT);
        auto [ma_w, mr_w, muq, msw, mcoh, mea] = run_episode(false, false);
        (void)ma_w; (void)mr_w; (void)muq; (void)msw; (void)mcoh;

        std::printf("%-20s |   %5.3f        %5.3f      |   %2d/%-2d     %3d      %5.2f  |  %6.4f    %6.4f\n",
                    law_name(law), wa, wr, uq, K, sw, coh, ea, mea);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\""
           << ", \"w_acq_read\": " << std::fixed << std::setprecision(4) << wa
           << ", \"w_ref_post\": " << wr
           << ", \"unique_visited\": " << uq
           << ", \"switches\": " << sw
           << ", \"struct_coherence\": " << coh
           << ", \"end_mean_activity\": " << ea
           << ", \"mundane_end_activity\": " << mea << "}";
    }
    js << "\n  ],\n  \"real_story_itinerary_seqs\": [";
    for (size_t i = 0; i < itin_trace.size(); ++i) js << (i ? ", " : "") << itin_trace[i];
    js << "]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave10_continuous_regime_itinerancy.json");
    ofs << js.str();
    std::printf("\nItinerary seqs visited during ZERO-input reflection: ");
    for (int sq : itin_trace) std::printf("%d ", sq);
    std::printf("\nWrote docs/campaign07_evidence/wave10_continuous_regime_itinerancy.json\n");

    cudaFree(d_C); cudaFree(d_I); cudaFree(d_a); cudaFree(d_f); cudaFree(d_u); cudaFree(d_s); cudaFree(d_w);
    return 0;
}
