// SynapticContinuum V4 — Campaign 07 Wave 13B (RTX 3080 Ti sm_86):
// Completely Different Mathematical Principle — Kuramoto Phase-Gated Metastability (CTC, Fries 2015 / I30)!
//
// Hypothesis:
//   Assemblies carry BOTH amplitude a_k AND phase phi_k in [0, 2*pi) with heterogeneous natural
//   frequencies omega_k. Two distant memories interact & form a new bridge ONLY when their phases
//   transiently align (cos(phi_k - phi_j) > 0.70)!
//   -> Naturally creates bounded, non-saturating, metastable bursts of cross-chapter synthesis
//      separated by quiet troughs — with ZERO thermostat, ZERO fatigue cap, ZERO timer!
//
// Compares: PHASE_CTC_REAL vs PHASE_BLIND (cos=1) vs PHASE_SHAM (permuted S_ref) on real Alderbrook K=32!

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int K = 32;
constexpr int D = 64;
constexpr float kTwoPi = 6.283185307f;

enum class PhaseLaw : int {
    PHASE_BLIND    = 0,  // No phase gating (always coupled)
    PHASE_CTC_REAL = 1,  // Candidate: heterogeneous Kuramoto phase-gated CTC recombination
    PHASE_SHAM     = 2   // Control: permuted semantic similarity matrix
};

static const char* law_name(PhaseLaw l) {
    return (l == PhaseLaw::PHASE_BLIND) ? "PHASE_BLIND" :
           (l == PhaseLaw::PHASE_CTC_REAL) ? "PHASE_CTC_REAL" : "PHASE_SHAM";
}

__global__ void w13b_phase_kernel(float* __restrict__ C_eff,
                                  const float* __restrict__ S_ref,
                                  const float* __restrict__ omega,
                                  const float* __restrict__ I_sens,
                                  float* __restrict__ a,
                                  float* __restrict__ phi,
                                  float* __restrict__ u,
                                  int* __restrict__ new_edges_out,
                                  int law_id,
                                  int is_input_phase) {
    const int k = threadIdx.x;
    float* C_row = C_eff + k * K;
    const float* S_row = S_ref + k * K;
    const int is_sham = (law_id == 2) ? 1 : 0;

    __shared__ float sa[K], sp[K], su[K], s_sum_a;
    const float ak = a[k], pk = phi[k], uk = u[k], sens_k = I_sens[k];
    sa[k] = ak; sp[k] = pk; su[k] = uk;
    __syncwarp();

    float sum_a = ak;
    for (int off = 16; off > 0; off >>= 1) sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
    if (k == 0) s_sum_a = sum_a;
    __syncwarp();

    float dphi = omega[k];
    float rec_drive = 0.0f;
    float co_tension = 0.0f;
    int new_bridges = 0;

    #pragma unroll 4
    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float wkj = C_row[j];
        const float pdiff = sp[j] - pk;
        const float coh = (law_id == 0) ? 1.0f : cosf(pdiff);
        // Kuramoto phase locking weighted by acquired coupling C_kj (supercritical regime test)!
        if (wkj > 0.05f) dphi += 0.55f * wkj * sinf(pdiff);
        const float gate = (law_id == 0) ? 1.0f : fmaxf(0.0f, (coh - 0.25f) / 0.75f);
        rec_drive += wkj * gate * sa[j] * (0.4f + 1.1f * su[j]);

        if (gate > 0.45f && ak > 0.16f && sa[j] > 0.16f && wkj > 0.08f) {
            const int js = is_sham ? ((j + 11) % K) : j;
            co_tension += ak * sa[j] * fmaxf(0.0f, 0.72f - S_row[js]) * gate;
        }
        // Transient CTC window opens a brief bridge-formation gate ONLY when phases align!
        if (!is_input_phase && wkj == 0.0f && coh > 0.65f && ak > 0.16f && sa[j] > 0.16f) {
            const int js = is_sham ? ((j + 13) % K) : j;
            const float sim_j = S_row[js];
            if (sim_j > 0.12f) {
                C_row[j] = fminf(0.90f, 0.09f * coh * (ak + sa[j]) + 0.15f * sim_j);
                new_bridges += 1;
            }
        }
    }

    float p_new = pk + dphi;
    if (p_new >= kTwoPi) p_new -= kTwoPi;
    if (p_new < 0.0f) p_new += kTwoPi;

    const float net = 2.4f * sens_k + 1.65f * rec_drive - 0.18f * s_sum_a - 0.35f;
    const float a_new = 0.68f * ak + 0.32f * (1.0f / (1.0f + expf(-3.0f * net)));
    // Bounded tension without any thermostat — decays naturally during out-of-phase troughs!
    const float u_new = fminf(1.0f, fmaxf(0.0f, 0.96f * uk + 0.16f * sens_k * (1.0f - uk) + 0.12f * fminf(1.0f, co_tension) - (new_bridges > 0 ? 0.25f : 0.0f)));

    a[k] = a_new; phi[k] = p_new; u[k] = u_new;
    new_edges_out[k] += new_bridges;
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
    std::printf("=== C07 Wave 13B: Kuramoto Phase-Gated CTC Metastability (%s) ===\n\n", prop.name);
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

    std::vector<float> C_init(K*K, 0.0f), S_ref(K*K, 0.0f), h_om(K);
    for (int i = 0; i < K; ++i) {
        // Heterogeneous natural frequencies (slow vs fast timescales!)
        h_om[i] = 0.09f + 0.14f * (static_cast<float>((i * 7) % K) / static_cast<float>(K));
        for (int j = 0; j < K; ++j) {
            if (i == j) continue;
            float sim = std::max(0.0f, dot_d(embs[i], embs[j]));
            S_ref[i*K+j] = sim;
            if (sim > 0.32f || std::abs(i-j) == 1) C_init[i*K+j] = std::min(0.9f, sim + (std::abs(i-j)==1 ? 0.35f : 0.0f));
        }
    }

    float *d_C, *d_S, *d_om, *d_I, *d_a, *d_p, *d_u; int *d_nb;
    cudaMalloc(&d_C, K*K*4); cudaMalloc(&d_S, K*K*4); cudaMalloc(&d_om, K*4);
    cudaMalloc(&d_I, K*4); cudaMalloc(&d_a, K*4); cudaMalloc(&d_p, K*4); cudaMalloc(&d_u, K*4); cudaMalloc(&d_nb, K*4);
    cudaMemcpy(d_S, S_ref.data(), K*K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_om, h_om.data(), K*4, cudaMemcpyHostToDevice);

    std::printf("%-18s | PeakU MaxU_End MeanU_End | NewBridges BridgePrec | KuramotoR_Std Bursts\n", "Law");
    std::printf("-------------------+-------------------------+-----------------------+---------------------\n");
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave13b_kuramoto_ctc\",\n  \"device\": \"" << prop.name << "\",\n  \"laws\": [\n";

    for (int li = 0; li < 3; ++li) {
        PhaseLaw law = static_cast<PhaseLaw>(li);
        std::vector<float> h_C = C_init, h_a(K, 0.02f), h_p(K), h_u(K, 0.0f), h_I(K, 0.0f);
        for (int k = 0; k < K; ++k) h_p[k] = kTwoPi * (static_cast<float>((k * 13) % K) / static_cast<float>(K));
        std::vector<int> h_nb(K, 0);
        cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_p, h_p.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_u.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nb, h_nb.data(), K*4, cudaMemcpyHostToDevice);

        for (int t = 0; t < 48; ++t) {
            std::fill(h_I.begin(), h_I.end(), 0.0f); h_I[t % 12] = 1.0f;
            cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
            w13b_phase_kernel<<<1, K>>>(d_C, d_S, d_om, d_I, d_a, d_p, d_u, d_nb, li, 1);
        }
        std::fill(h_I.begin(), h_I.end(), 0.0f);
        cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
        float peak_u = 0.0f;
        std::vector<double> r_vals;
        int prev_nb_sum = 0, bursts = 0;
        for (int t = 0; t < 600; ++t) {
            w13b_phase_kernel<<<1, K>>>(d_C, d_S, d_om, d_I, d_a, d_p, d_u, d_nb, li, 0);
            if (t % 5 == 0) {
                cudaMemcpy(h_p.data(), d_p, K*4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_nb.data(), d_nb, K*4, cudaMemcpyDeviceToHost);
                double cx = 0.0, sx = 0.0; int nbs = 0;
                for (int k = 0; k < K; ++k) { cx += std::cos(h_p[k]); sx += std::sin(h_p[k]); peak_u = std::max(peak_u, h_u[k]); nbs += h_nb[k]; }
                r_vals.push_back(std::sqrt(cx*cx + sx*sx) / K);
                if (nbs > prev_nb_sum) { bursts += 1; prev_nb_sum = nbs; }
            }
        }
        double rm = 0.0, rv = 0.0;
        for (double r : r_vals) rm += r / r_vals.size();
        for (double r : r_vals) rv += (r - rm)*(r - rm) / r_vals.size();
        cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
        float max_u = 0.0f, mean_u = 0.0f;
        for (int k = 0; k < K; ++k) { max_u = std::max(max_u, h_u[k]); mean_u += h_u[k] / K; }
        int new_b = 0, good_b = 0;
        for (int i = 0; i < K; ++i) for (int j = 0; j < K; ++j)
            if (i != j && C_init[i*K+j] == 0.0f && h_C[i*K+j] > 0.01f) { ++new_b; if (S_ref[i*K+j] > 0.12f) ++good_b; }
        double bp = (new_b > 0) ? (static_cast<double>(good_b) / new_b) : 0.0;
        std::printf("%-18s | %5.3f  %5.3f    %5.3f   |    %4d       %5.2f   |    %5.3f       %3d\n",
                    law_name(law), peak_u, max_u, mean_u, new_b, bp, std::sqrt(rv), bursts);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\""
           << ", \"peak_u\": " << std::fixed << std::setprecision(4) << peak_u
           << ", \"max_u_end\": " << max_u
           << ", \"mean_u_end\": " << mean_u
           << ", \"new_bridges\": " << new_b
           << ", \"bridge_precision\": " << bp
           << ", \"kuramoto_r_std\": " << std::sqrt(rv)
           << ", \"discovery_bursts\": " << bursts << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave13b_kuramoto_ctc.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave13b_kuramoto_ctc.json\n");
    cudaFree(d_C); cudaFree(d_S); cudaFree(d_om); cudaFree(d_I); cudaFree(d_a); cudaFree(d_p); cudaFree(d_u); cudaFree(d_nb);
    return 0;
}
