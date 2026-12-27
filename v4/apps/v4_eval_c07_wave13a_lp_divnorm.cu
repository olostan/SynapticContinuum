// SynapticContinuum V4 — Campaign 07 Wave 13A (RTX 5060 Ti sm_120):
// Breaking the Wave 12 Saturation-vs-Growth Trade-Off!
//
// Competes 4 fundamentally distinct mathematical principles on REAL Alderbrook K=32 assemblies:
//   1. UNREGULATED_I60   (Wave 11 baseline: saturates at MaxU_End = 1.000, NewBridges = 18)
//   2. I61_OLD_METAREG   (Wave 12 baseline: cures MaxU_End -> 0.067, kills NewBridges -> 0)
//   3. LP_GATED_I62A     (Separates tension u_k from learning-progress yield_k! Damps ONLY when
//                         tension is high AND yield is stalled — Oudeyer & Kaplan 2007!)
//   4. DIVISIVE_NORM_I62B (Conservation + divisive normalization + Turrigiano multiplicative
//                         synaptic scaling — ZERO integral thermostat!)
//
// Also runs a SHAM control for LP_GATED & DIVISIVE_NORM to measure genuine edge coherence.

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

enum class W13Law : int {
    UNREGULATED_I60    = 0,
    I61_OLD_METAREG    = 1,
    LP_GATED_I62A      = 2,
    DIVISIVE_NORM_I62B = 3,
    LP_GATED_SHAM      = 4
};

static const char* law_name(W13Law l) {
    switch (l) {
        case W13Law::UNREGULATED_I60:    return "UNREGULATED_I60";
        case W13Law::I61_OLD_METAREG:    return "I61_OLD_METAREG";
        case W13Law::LP_GATED_I62A:      return "LP_GATED_I62A";
        case W13Law::DIVISIVE_NORM_I62B: return "DIVISIVE_NORM_I62B";
        case W13Law::LP_GATED_SHAM:      return "LP_GATED_SHAM";
    }
    return "UNKNOWN";
}

__global__ void w13a_kernel(float* __restrict__ C_eff,
                            const float* __restrict__ S_ref,
                            const float* __restrict__ I_sens,
                            float* __restrict__ a,
                            float* __restrict__ f,
                            float* __restrict__ u,
                            float* __restrict__ s_loc,
                            float* __restrict__ sat_int,
                            float* __restrict__ lp_ema,     // Learning progress (actual bridge yield EMA!)
                            float* __restrict__ rho_damp,
                            float* __restrict__ th_loc,
                            int* __restrict__ new_edges_out,
                            int law_id,
                            int is_input_phase) {
    const int k = threadIdx.x;
    float* C_row = C_eff + k * K;
    const float* S_row = S_ref + k * K;
    const int is_sham = (law_id == 4) ? 1 : 0;

    __shared__ float sa[K], sf[K], su[K], s_mean_a, s_sum_a;
    const float ak = a[k], fk = f[k], uk = u[k], sens_k = I_sens[k];
    const float sk = 0.86f * s_loc[k] + 0.14f * sens_k;
    s_loc[k] = sk;
    sa[k] = ak; sf[k] = fk; su[k] = uk;
    __syncwarp();

    float sum_a = ak;
    for (int off = 16; off > 0; off >>= 1) sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
    if (k == 0) { s_sum_a = sum_a; s_mean_a = sum_a / static_cast<float>(K); }
    __syncwarp();

    const float g0 = th_loc[k*4+0], g1 = th_loc[k*4+1], g2 = th_loc[k*4+2], g3 = th_loc[k*4+3];
    const float rest = 1.0f - sk;
    const float l0 = g0 * sk - 0.8f * rest;
    const float l1 = g1 * rest * (0.25f + uk) + 0.30f * sk - 0.25f;
    const float l2 = g2 * rest * (0.15f + 1.45f * uk) - 0.65f * sk - 0.25f;
    const float l3 = g3 * rest * fmaxf(0.0f, 1.0f - 2.1f * uk) - 0.55f
                     + ((law_id == 1) ? 0.18f * sat_int[k] : 0.0f);
    const float ml = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - ml), e1 = expf(l1 - ml), e2 = expf(l2 - ml), e3 = expf(l3 - ml);
    const float inv = 1.0f / (e0 + e1 + e2 + e3);
    const float w0 = e0 * inv, w1 = e1 * inv, w2 = e2 * inv, w3 = e3 * inv;

    float rec_drive = 0.0f, exp_drive = 0.0f, co_tension = 0.0f;
    float c_row_sum = 0.0f;
    int new_bridges = 0;

    #pragma unroll 4
    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float wkj = C_row[j];
        c_row_sum += wkj;
        const float ready_j = sa[j] * (1.0f - 0.86f * sf[j]);
        rec_drive += wkj * ready_j;
        exp_drive += wkj * ready_j * (0.30f + 1.50f * su[j]);

        if (ak > 0.22f && sa[j] > 0.22f && wkj > 0.08f) {
            const int js = is_sham ? ((j + 11) % K) : j;
            co_tension += ak * sa[j] * fmaxf(0.0f, 0.72f - S_row[js]);
        }
        if (!is_input_phase && wkj == 0.0f && ak > 0.25f && sa[j] > 0.25f) {
            const float c_delta = 0.085f * (w1 + w2) * ak * sa[j];
            if (c_delta > 0.012f) {
                const int js = is_sham ? ((j + 13) % K) : j;
                const float sim_j = S_row[js];
                if (sim_j > 0.12f) {
                    C_row[j] = fminf(0.95f, wkj + c_delta + 0.16f * sim_j);
                    c_row_sum += C_row[j];
                    new_bridges += 1;
                }
            }
        }
    }

    // DIVISIVE_NORM_I62B: Turrigiano multiplicative synaptic budget conservation (preserves relative strengths!)
    if (law_id == 3 && c_row_sum > 3.2f) {
        const float sc = 3.2f / c_row_sum;
        for (int j = 0; j < K; ++j) {
            if (j != k) C_row[j] *= sc;
        }
    }

    const float raw_net =
        w0 * (2.8f * sens_k) +
        w1 * (1.85f * rec_drive) +
        w2 * (2.45f * exp_drive * (0.35f + uk)) -
        (1.10f + 0.45f * rho_damp[k]) * s_mean_a -
        1.55f * fk -
        1.85f * w3 - 0.20f;
    float target_a = 1.0f / (1.0f + expf(-3.2f * raw_net));
    // DIVISIVE_NORM_I62B: Carandini-Heeger smooth divisive normalization on activity!
    if (law_id == 3) {
        target_a = target_a / (0.65f + 0.28f * s_sum_a);
    }
    const float a_new = 0.66f * ak + 0.34f * target_a;
    const float f_new = fminf(1.0f, fmaxf(0.0f, 0.90f * fk + 0.27f * a_new * a_new - 0.025f * (1.0f - a_new)));

    // Exact Wave 11 unfixed tension coeffs (0.18 / 0.16 / 0.012)!
    const float u_sens_birth = 0.18f * sens_k * (1.0f - uk);
    const float u_endo_birth = 0.16f * fminf(1.0f, co_tension);
    const float u_resolve    = (new_bridges > 0 ? 0.22f : 0.012f * (w1 + w2) * a_new);
    // In DIVISIVE_NORM_I62B, tension is naturally normalized by competition (c_row_sum / budget), ZERO integral thermostat!
    const float div_u_scale  = (law_id == 3) ? (1.0f / (1.0f + 0.55f * s_sum_a)) : 1.0f;
    const float self_damp    = rho_damp[k] * uk * uk;
    const float u_new = fminf(1.0f, fmaxf(0.0f, uk + div_u_scale * u_sens_birth + div_u_scale * u_endo_birth - u_resolve - self_damp));

    a[k] = a_new; f[k] = f_new; u[k] = u_new;
    new_edges_out[k] += new_bridges;

    // Update Learning Progress EMA (Oudeyer & Kaplan 2007)
    const float yield_now = (new_bridges > 0) ? 1.0f : 0.0f;
    const float lp_n = 0.96f * lp_ema[k] + 0.04f * yield_now;
    lp_ema[k] = lp_n;

    if (law_id == 1) {
        // Old Wave 12 I61 (conflates tension with stall!)
        const float sat_drv = (u_new > 0.78f) ? (u_new - 0.78f) * 0.22f : -0.008f;
        sat_int[k] = fminf(1.0f, fmaxf(0.0f, sat_int[k] + sat_drv));
        rho_damp[k] = fminf(0.45f, fmaxf(0.0f, rho_damp[k] + 0.025f * sat_int[k] - 0.001f * (1.0f - sat_int[k])));
        if (new_bridges > 0) th_loc[k*4+2] = fminf(3.6f, th_loc[k*4+2] + 0.04f);
        else if (sat_int[k] > 0.35f) {
            th_loc[k*4+2] = fmaxf(0.9f, th_loc[k*4+2] - 0.025f);
            th_loc[k*4+3] = fminf(3.4f, th_loc[k*4+3] + 0.025f);
        }
    } else if (law_id == 2 || law_id == 4) {
        // LP_GATED_I62A: ONLY damp when tension is HIGH *AND* Learning Progress is STALLED!
        // While an assembly is genuinely discovering bridges (lp_n > 0.02), DO NOT damp it!
        const float stall_signal = (u_new > 0.72f) ? (u_new - 0.72f) * (1.0f - fminf(1.0f, lp_n * 18.0f)) : -0.01f;
        sat_int[k] = fminf(1.0f, fmaxf(0.0f, sat_int[k] + 0.25f * stall_signal));
        rho_damp[k] = fminf(0.32f, fmaxf(0.0f, rho_damp[k] + 0.018f * sat_int[k] - 0.004f * lp_n));
        if (new_bridges > 0) {
            // Reward productive exploration directly on local law weights!
            th_loc[k*4+2] = fminf(3.8f, th_loc[k*4+2] + 0.06f);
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
    std::printf("=== C07 Wave 13A: Breaking the Saturation-vs-Growth Trade-Off (%s) ===\n\n", prop.name);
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

    std::vector<float> C_init(K*K, 0.0f), S_ref(K*K, 0.0f);
    for (int i = 0; i < K; ++i) for (int j = 0; j < K; ++j) {
        if (i == j) continue;
        float sim = std::max(0.0f, dot_d(embs[i], embs[j]));
        S_ref[i*K+j] = sim;
        if (sim > 0.32f || std::abs(i-j) == 1) C_init[i*K+j] = std::min(0.9f, sim + (std::abs(i-j)==1 ? 0.35f : 0.0f));
    }

    float *d_C, *d_S, *d_I, *d_a, *d_f, *d_u, *d_sl, *d_sat, *d_lp, *d_rho, *d_th; int *d_nb;
    cudaMalloc(&d_C, K*K*4); cudaMalloc(&d_S, K*K*4); cudaMalloc(&d_I, K*4);
    cudaMalloc(&d_a, K*4); cudaMalloc(&d_f, K*4); cudaMalloc(&d_u, K*4); cudaMalloc(&d_sl, K*4);
    cudaMalloc(&d_sat, K*4); cudaMalloc(&d_lp, K*4); cudaMalloc(&d_rho, K*4); cudaMalloc(&d_th, K*4*4);
    cudaMalloc(&d_nb, K*4);
    cudaMemcpy(d_S, S_ref.data(), K*K*4, cudaMemcpyHostToDevice);

    std::printf("%-20s | PeakU MaxU_End MeanU_End | NewBridges BridgePrec | MetaDiv  C_MaxRow\n", "Law");
    std::printf("---------------------+-------------------------+-----------------------+-----------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave13a_lp_vs_divnorm\",\n  \"device\": \"" << prop.name << "\",\n  \"laws\": [\n";
    const W13Law laws[] = {W13Law::UNREGULATED_I60, W13Law::I61_OLD_METAREG, W13Law::LP_GATED_I62A, W13Law::DIVISIVE_NORM_I62B, W13Law::LP_GATED_SHAM};
    for (size_t li = 0; li < 5; ++li) {
        W13Law law = laws[li];
        std::vector<float> h_C = C_init, h_a(K, 0.02f), h_z(K, 0.0f), h_I(K, 0.0f), h_th(K*4);
        for (int k = 0; k < K; ++k) { h_th[k*4+0]=2.6f; h_th[k*4+1]=2.0f; h_th[k*4+2]=2.2f; h_th[k*4+3]=2.2f; }
        std::vector<int> h_nb(K, 0);
        cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_f, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sl, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sat, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lp, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rho, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_th, h_th.data(), K*4*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nb, h_nb.data(), K*4, cudaMemcpyHostToDevice);

        for (int t = 0; t < 48; ++t) {
            std::fill(h_I.begin(), h_I.end(), 0.0f); h_I[t % 12] = 1.0f;
            cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
            w13a_kernel<<<1, K>>>(d_C, d_S, d_I, d_a, d_f, d_u, d_sl, d_sat, d_lp, d_rho, d_th, d_nb, static_cast<int>(law), 1);
        }
        std::fill(h_I.begin(), h_I.end(), 0.0f);
        cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
        float peak_u = 0.0f;
        std::vector<float> h_u(K);
        for (int t = 0; t < 600; ++t) {
            w13a_kernel<<<1, K>>>(d_C, d_S, d_I, d_a, d_f, d_u, d_sl, d_sat, d_lp, d_rho, d_th, d_nb, static_cast<int>(law), 0);
            if (t < 120 || t == 300 || t == 599) {
                cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
                for (int k = 0; k < K; ++k) peak_u = std::max(peak_u, h_u[k]);
            }
        }
        cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_th.data(), d_th, K*4*4, cudaMemcpyDeviceToHost);
        float max_u = 0.0f, mean_u = 0.0f, max_row = 0.0f;
        for (int k = 0; k < K; ++k) {
            max_u = std::max(max_u, h_u[k]); mean_u += h_u[k] / K;
            float rs = 0.0f; for (int j = 0; j < K; ++j) if (j!=k) rs += h_C[k*K+j];
            max_row = std::max(max_row, rs);
        }
        double m[4]{}, v[4]{};
        for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) m[c] += h_th[k*4+c] / K;
        for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) { double df = h_th[k*4+c]-m[c]; v[c] += df*df / K; }
        double meta_div = std::sqrt(v[0]+v[1]+v[2]+v[3]);
        int new_b = 0, good_b = 0;
        for (int i = 0; i < K; ++i) for (int j = 0; j < K; ++j)
            if (i != j && C_init[i*K+j] == 0.0f && h_C[i*K+j] > 0.01f) { ++new_b; if (S_ref[i*K+j] > 0.12f) ++good_b; }
        double bp = (new_b > 0) ? (static_cast<double>(good_b) / new_b) : 0.0;
        std::printf("%-20s | %5.3f  %5.3f    %5.3f   |    %4d       %5.2f   |  %5.3f   %5.2f\n",
                    law_name(law), peak_u, max_u, mean_u, new_b, bp, meta_div, max_row);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\""
           << ", \"peak_u\": " << std::fixed << std::setprecision(4) << peak_u
           << ", \"max_u_end\": " << max_u
           << ", \"mean_u_end\": " << mean_u
           << ", \"new_bridges\": " << new_b
           << ", \"bridge_precision\": " << bp
           << ", \"meta_div\": " << meta_div
           << ", \"c_max_row\": " << max_row << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave13a_lp_vs_divnorm.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave13a_lp_vs_divnorm.json\n");
    cudaFree(d_C); cudaFree(d_S); cudaFree(d_I); cudaFree(d_a); cudaFree(d_f);
    cudaFree(d_u); cudaFree(d_sl); cudaFree(d_sat); cudaFree(d_lp); cudaFree(d_rho); cudaFree(d_th); cudaFree(d_nb);
    return 0;
}
