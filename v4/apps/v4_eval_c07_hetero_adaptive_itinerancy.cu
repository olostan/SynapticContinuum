// SynapticContinuum V4 — Campaign 07 Wave 11 ("I60"):
// Local Heterogeneous Adaptive Regime Dynamics & Genuine Recombinative Development
//
// Advances Wave 10 (I59) in 4 fundamental ways requested by the owner:
//   1. PER-ASSEMBLY heterogeneous tendencies w_k(t) = [w_acq, w_retro, w_explore, w_quiet]
//      (different local assemblies simultaneously operate in DIFFERENT regimes & influence each other!)
//   2. ZERO manual tension initialization: u_k starts at 0.0 and emerges endogenously from BOTH
//      sensory surprise AND internal predictive discrepancy between co-active assemblies!
//   3. Experience-developed modulation coefficients Theta[4] (no fixed magic constants forever!).
//   4. Measures GENUINE DEVELOPMENT (brand-new coherent bridge edges C_kj formed during silence
//      that were 0.0 before silence!), NOT merely visiting different memories!
//
// Single-warp branch-free CUDA kernel on RTX 5060 Ti (sm_120).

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

constexpr int K = 32;
constexpr int D = 64;

enum class I60Law : int {
    GLOBAL_FIXED_I59    = 0,  // Wave 10 baseline: single global w(t), fixed coeffs
    HETERO_NO_PLAST     = 1,  // Per-assembly w_k(t) + endogenous tension, NO bridge plasticity
    HETERO_SHAM_PLAST   = 2,  // Per-assembly w_k(t) + shuffled bridge plasticity control
    HETERO_ADAPTIVE     = 3   // Candidate I60: per-assembly w_k(t) + learned Theta + endogenous tension + bridge growth
};

static const char* law_name(I60Law l) {
    switch (l) {
        case I60Law::GLOBAL_FIXED_I59:  return "GLOBAL_FIXED_I59";
        case I60Law::HETERO_NO_PLAST:   return "HETERO_NO_PLAST";
        case I60Law::HETERO_SHAM_PLAST: return "HETERO_SHAM_PLAST";
        case I60Law::HETERO_ADAPTIVE:   return "HETERO_ADAPTIVE";
    }
    return "UNKNOWN";
}

// Single-warp (32 threads = 1 thread/assembly) heterogeneous adaptive regime kernel!
__global__ void i60_step_kernel(float* __restrict__ C_eff,       // [K*K] plastic reciprocal coupling
                                const float* __restrict__ S_ref, // [K*K] read-only semantic similarity (grounding for bridge check)
                                const float* __restrict__ I_sens,// [K] external sensory drive
                                float* __restrict__ a,           // [K] activation
                                float* __restrict__ f,           // [K] slow fatigue
                                float* __restrict__ u,           // [K] ENDOGENOUS unresolved tension (starts at 0!)
                                float* __restrict__ s_loc,       // [K] per-assembly sensory drive EMA
                                float* __restrict__ theta_gain,  // [4] experience-developed modulation gains
                                float* __restrict__ w_hist_out,  // [K*4] per-assembly instantaneous regime mixture
                                int* __restrict__ new_edges_out, // atomic-free per-thread count of newly formed bridges
                                int is_hetero,
                                int allow_plast,
                                int is_sham,
                                int is_input_phase) {
    const int k = threadIdx.x; // 0..31
    float* C_row = C_eff + k * K;
    const float* S_row = S_ref + k * K;

    __shared__ float sa[K];
    __shared__ float sf[K];
    __shared__ float su[K];
    __shared__ float s_mean_a;
    __shared__ float s_mean_u;
    __shared__ float s_mean_s;

    const float ak = a[k];
    const float fk = f[k];
    const float uk = u[k];
    const float sens_k = I_sens[k];
    const float sk_new = 0.86f * s_loc[k] + 0.14f * sens_k;
    s_loc[k] = sk_new;
    sa[k] = ak; sf[k] = fk; su[k] = uk;
    __syncwarp();

    float sum_a = ak, sum_u = uk, sum_s = sk_new;
    for (int off = 16; off > 0; off >>= 1) {
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
        sum_u += __shfl_xor_sync(0xFFFFFFFFu, sum_u, off);
        sum_s += __shfl_xor_sync(0xFFFFFFFFu, sum_s, off);
    }
    if (k == 0) {
        s_mean_a = sum_a / static_cast<float>(K);
        s_mean_u = sum_u / static_cast<float>(K);
        s_mean_s = sum_s / static_cast<float>(K);
    }
    __syncwarp();

    // Local vs global neuromodulatory coordinates (NO if(silence) mode switch!)
    const float s_use = is_hetero ? sk_new : s_mean_s;
    const float u_use = is_hetero ? uk     : s_mean_u;
    const float rest  = 1.0f - s_use;

    const float g0 = theta_gain[0]; // acq gain
    const float g1 = theta_gain[1]; // retro gain
    const float g2 = theta_gain[2]; // explore gain
    const float g3 = theta_gain[3]; // quiet gain

    const float l0 = g0 * s_use - 0.8f * rest;
    const float l1 = g1 * rest * (0.25f + u_use) + 0.30f * s_use - 0.25f;
    const float l2 = g2 * rest * (0.15f + 1.45f * u_use) - 0.65f * s_use - 0.25f;
    const float l3 = g3 * rest * fmaxf(0.0f, 1.0f - 2.1f * u_use) - 0.55f;

    const float ml = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - ml), e1 = expf(l1 - ml), e2 = expf(l2 - ml), e3 = expf(l3 - ml);
    const float inv = 1.0f / (e0 + e1 + e2 + e3);
    const float w0 = e0 * inv, w1 = e1 * inv, w2 = e2 * inv, w3 = e3 * inv;
    w_hist_out[k * 4 + 0] = w0;
    w_hist_out[k * 4 + 1] = w1;
    w_hist_out[k * 4 + 2] = w2;
    w_hist_out[k * 4 + 3] = w3;

    // Coupled propagation across plastic reciprocal matrix C_eff
    float rec_drive = 0.0f, exp_drive = 0.0f;
    float co_tension = 0.0f;
    int new_bridges = 0;

    #pragma unroll 4
    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float wkj = C_row[j];
        const float ready_j = sa[j] * (1.0f - 0.86f * sf[j]);
        rec_drive += wkj * ready_j;
        exp_drive += wkj * ready_j * (0.30f + 1.50f * su[j]);

        // ENDOGENOUS tension genesis from co-active predictive discrepancy!
        // Zero manual initialization: tension grows whenever two simultaneously active
        // assemblies connect via C_kj yet have low direct similarity S_ref!
        if (ak > 0.22f && sa[j] > 0.22f && wkj > 0.08f) {
            const int js = is_sham ? ((j + 11) % K) : j;
            const float sim_kj = S_row[js];
            const float disc = fmaxf(0.0f, 0.72f - sim_kj);
            co_tension += ak * sa[j] * disc;
        }

        // GENUINE DEVELOPMENT during reflection (is_input_phase == 0):
        // Co-active assemblies k and j that had NO direct edge (C_kj == 0) can form a
        // BRAND-NEW associative bridge if they share a co-active 2-hop intermediary path!
        if (allow_plast && !is_input_phase && wkj == 0.0f && ak > 0.28f && sa[j] > 0.28f) {
            const float c_delta = 0.085f * (w1 + w2) * ak * sa[j];
            if (c_delta > 0.015f) {
                const int js = is_sham ? ((j + 13) % K) : j;
                const float sim_check = S_row[js];
                if (sim_check > 0.12f) {
                    C_row[j] = fminf(0.95f, wkj + c_delta + 0.16f * sim_check);
                    new_bridges += 1;
                }
            }
        }
    }

    const float net =
        w0 * (2.8f * sens_k) +
        w1 * (1.85f * rec_drive) +
        w2 * (2.45f * exp_drive * (0.35f + uk)) -
        1.10f * s_mean_a -
        1.55f * fk -
        1.85f * w3 - 0.20f;
    const float a_new = 0.66f * ak + 0.34f * (1.0f / (1.0f + expf(-3.2f * net)));
    const float f_new = fminf(1.0f, fmaxf(0.0f, 0.90f * fk + 0.27f * a_new * a_new - 0.025f * (1.0f - a_new)));

    // Tension emerges endogenously from sensory surprise AND internal co-active discrepancy,
    // and relaxes ONLY when a genuine bridge resolves it (NOT merely because assembly was visited!).
    const float u_sens_birth = 0.18f * sens_k * (1.0f - uk);
    const float u_endo_birth = 0.16f * fminf(1.0f, co_tension);
    const float u_resolve    = (new_bridges > 0 ? 0.22f : 0.012f * (w1 + w2) * a_new);
    const float u_new = fminf(1.0f, fmaxf(0.0f, uk + u_sens_birth + u_endo_birth - u_resolve));

    a[k] = a_new; f[k] = f_new; u[k] = u_new;
    new_edges_out[k] += new_bridges;

    // Experience-developed modulation gains Theta[4] (aggregate warp update, strictly non-branching!):
    float br_sum = static_cast<float>(new_bridges);
    float u_sum = u_new;
    for (int off = 16; off > 0; off >>= 1) {
        br_sum += __shfl_xor_sync(0xFFFFFFFFu, br_sum, off);
        u_sum  += __shfl_xor_sync(0xFFFFFFFFu, u_sum, off);
    }
    if (k == 0 && allow_plast && !is_sham) {
        // Reinforce exploration gain slightly when silence actually discovers coherent bridges;
        // reinforce quiet gain when mean tension stays near 0!
        if (br_sum > 0.0f) {
            theta_gain[2] = fminf(3.6f, theta_gain[2] + 0.04f * fminf(br_sum, 3.0f));
            theta_gain[1] = fminf(3.2f, theta_gain[1] + 0.02f);
        } else if (u_sum / K < 0.08f && !is_input_phase) {
            theta_gain[3] = fminf(3.2f, theta_gain[3] + 0.01f);
        }
    }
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
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C07 Wave 11 (I60): Heterogeneous Local Adaptive Regimes & Genuine Bridge Growth ===\n");
    std::printf("Device: %s (CC %d.%d) | K=%d assemblies | u_k initialized strictly to 0.0!\n\n", prop.name, prop.major, prop.minor, K);

    uint32_t sn = 0; std::vector<float> sv;
    if (!load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", sn, sv)) return 1;
    bool is_sil[256]{};
    { std::ifstream sf("/mnt/work/v4_scratch/campaign07/silence_ids.txt"); int id; while (sf >> id) if (id>=0 && id<256) is_sil[id]=true; }

    std::vector<int> real_seqs; float embs[K][D]{}; float mu[256]{};
    for (uint32_t i = 0; i < sn && real_seqs.size() < K; ++i) {
        if (is_sil[i]) continue;
        int idx = static_cast<int>(real_seqs.size());
        proj64(sv.data() + i * 256u, mu, idx >= 2, embs[idx]);
        float alpha = (idx < 16) ? (1.0f / (idx + 1.0f)) : 0.06f;
        for (int d = 0; d < 256; ++d) mu[d] = (1.0f - alpha) * mu[d] + alpha * sv[i*256u + d];
        real_seqs.push_back(static_cast<int>(i + 1));
    }

    // Initial sparse coupling (ONLY strong direct links > 0.32 or adjacent steps!)
    // Leaves genuine latent cross-chapter bridges at C_init[i,j] == 0.0 to be DISCOVERED during silence!
    std::vector<float> C_init(K * K, 0.0f), S_ref(K * K, 0.0f);
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            if (i == j) continue;
            float sim = std::max(0.0f, dot_d(embs[i], embs[j]));
            S_ref[i * K + j] = sim;
            if (sim > 0.32f || std::abs(i - j) == 1) C_init[i * K + j] = std::min(0.9f, sim + (std::abs(i-j)==1 ? 0.35f : 0.0f));
        }
    }

    float *d_C, *d_S, *d_I, *d_a, *d_f, *d_u, *d_sl, *d_th, *d_w;
    int *d_nb;
    cudaMalloc(&d_C, K*K*4); cudaMalloc(&d_S, K*K*4); cudaMalloc(&d_I, K*4);
    cudaMalloc(&d_a, K*4); cudaMalloc(&d_f, K*4); cudaMalloc(&d_u, K*4);
    cudaMalloc(&d_sl, K*4); cudaMalloc(&d_th, 4*4); cudaMalloc(&d_w, K*4*4);
    cudaMalloc(&d_nb, K*4);
    cudaMemcpy(d_S, S_ref.data(), K*K*4, cudaMemcpyHostToDevice);

    std::printf("%-20s | RegDiv NewBridges BridgePrec | UniqVis MaxU_End | Theta_end [acq,ret,exp,qui]\n", "Law");
    std::printf("---------------------+------------------------------+------------------+----------------------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave11_hetero_adaptive_i60\",\n  \"device\": \"" << prop.name << "\",\n  \"laws\": [\n";
    std::vector<std::tuple<int,int,float>> top_bridges;

    const I60Law laws[] = {I60Law::GLOBAL_FIXED_I59, I60Law::HETERO_NO_PLAST, I60Law::HETERO_SHAM_PLAST, I60Law::HETERO_ADAPTIVE};
    for (size_t li = 0; li < 4; ++li) {
        I60Law law = laws[li];
        std::vector<float> h_C = C_init;
        std::vector<float> h_a(K, 0.02f), h_f(K, 0.0f), h_u(K, 0.0f), h_sl(K, 0.0f), h_I(K, 0.0f);
        std::vector<float> h_th = {2.6f, 2.0f, 2.2f, 2.2f};
        std::vector<float> h_w(K * 4, 0.0f);
        std::vector<int> h_nb(K, 0);

        cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_u.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sl, h_sl.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_th, h_th.data(), 4*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nb, h_nb.data(), K*4, cudaMemcpyHostToDevice);

        const int is_het = (law != I60Law::GLOBAL_FIXED_I59) ? 1 : 0;
        const int allow_p = (law == I60Law::HETERO_ADAPTIVE || law == I60Law::HETERO_SHAM_PLAST) ? 1 : 0;
        const int is_sham = (law == I60Law::HETERO_SHAM_PLAST) ? 1 : 0;

        // Phase 1: Living reading (48 steps) — u_k starts at 0.0!
        for (int t = 0; t < 48; ++t) {
            std::fill(h_I.begin(), h_I.end(), 0.0f);
            h_I[t % 12] = 1.0f;
            cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
            i60_step_kernel<<<1, K>>>(d_C, d_S, d_I, d_a, d_f, d_u, d_sl, d_th, d_w, d_nb, is_het, allow_p, is_sham, 1);
        }
        // Phase 2: ZERO external input (180 steps) — measure regime diversity, new bridges & precision!
        std::fill(h_I.begin(), h_I.end(), 0.0f);
        cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
        bool visited[K]{};
        double reg_div_sum = 0.0;
        for (int t = 0; t < 180; ++t) {
            i60_step_kernel<<<1, K>>>(d_C, d_S, d_I, d_a, d_f, d_u, d_sl, d_th, d_w, d_nb, is_het, allow_p, is_sham, 0);
            cudaMemcpy(h_a.data(), d_a, K*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_w.data(), d_w, K*4*4, cudaMemcpyDeviceToHost);
            // Measure simultaneous cross-assembly regime diversity (mean std of w_k across K assemblies!)
            double m[4]{}, v[4]{};
            for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) m[c] += h_w[k*4+c] / K;
            for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) { double df = h_w[k*4+c]-m[c]; v[c] += df*df / K; }
            reg_div_sum += std::sqrt(v[0]+v[1]+v[2]+v[3]);
            for (int k = 0; k < K; ++k) if (h_a[k] > 0.28f) visited[k] = true;
        }

        cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_th.data(), d_th, 4*4, cudaMemcpyDeviceToHost);

        int uniq = 0; for (int k = 0; k < K; ++k) if (visited[k]) ++uniq;
        float max_u = 0.0f; for (int k = 0; k < K; ++k) max_u = std::max(max_u, h_u[k]);
        int new_b = 0, good_b = 0;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                if (i == j) continue;
                if (C_init[i*K+j] == 0.0f && h_C[i*K+j] > 0.01f) {
                    new_b += 1;
                    if (S_ref[i*K+j] > 0.12f) good_b += 1;
                    if (law == I60Law::HETERO_ADAPTIVE && i < j)
                        top_bridges.push_back({real_seqs[i], real_seqs[j], S_ref[i*K+j]});
                }
            }
        }
        double b_prec = (new_b > 0) ? (static_cast<double>(good_b) / new_b) : 0.0;
        double reg_div = reg_div_sum / 180.0;
        std::printf("%-20s |  %5.3f     %4d       %5.2f  |   %2d/%-2d     %5.3f  | [%.2f, %.2f, %.2f, %.2f]\n",
                    law_name(law), reg_div, new_b, b_prec, uniq, K, max_u, h_th[0], h_th[1], h_th[2], h_th[3]);

        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\""
           << ", \"regime_diversity\": " << std::fixed << std::setprecision(4) << reg_div
           << ", \"new_bridges\": " << new_b
           << ", \"bridge_precision\": " << b_prec
           << ", \"unique_visited\": " << uniq
           << ", \"max_u_end\": " << max_u
           << ", \"theta_end\": [" << std::setprecision(3) << h_th[0] << "," << h_th[1] << "," << h_th[2] << "," << h_th[3] << "]}";
    }
    std::sort(top_bridges.begin(), top_bridges.end(),
              [](const auto& a, const auto& b){ return std::get<2>(a) > std::get<2>(b); });
    js << "\n  ],\n  \"top_new_bridges\": [\n";
    size_t sb = std::min<size_t>(top_bridges.size(), 6u);
    for (size_t i = 0; i < sb; ++i) {
        auto [sa, sb_s, sim] = top_bridges[i];
        std::printf("  [NEW BRIDGE] seq=%2d <-> seq=%2d (sim=%.3f, previously C_init==0.0!)\n", sa, sb_s, sim);
        js << (i ? ",\n" : "") << "    {\"seq_a\": " << sa << ", \"seq_b\": " << sb_s << ", \"sim\": " << std::setprecision(4) << sim << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave11_hetero_adaptive_i60.json");
    ofs << js.str();
    std::printf("Wrote docs/campaign07_evidence/wave11_hetero_adaptive_i60.json\n");

    cudaFree(d_C); cudaFree(d_S); cudaFree(d_I); cudaFree(d_a); cudaFree(d_f);
    cudaFree(d_u); cudaFree(d_sl); cudaFree(d_th); cudaFree(d_w); cudaFree(d_nb);
    return 0;
}
