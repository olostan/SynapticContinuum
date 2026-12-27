// SynapticContinuum V4 — Campaign 07 Wave 12 ("I61"):
// Three-Timescale Local Homeostatic Metaregulation (Self-Regulating Modulation)
//
// Starts from Wave 11's EXACT UNFIXED parameters (where MaxU_End saturated at 1.000!).
// ZERO manual retuning of u_endo_birth / u_resolve!
// ZERO centralized controller!
//
// Compares 4 laws over 600 zero-input steps on real Alderbrook K=32 assemblies (RTX 5060 Ti, sm_120):
//   1. UNREGULATED_I60    (Wave 11 exact baseline — expected tension saturation at 1.000)
//   2. GLOBAL_THERMOSTAT  (Naive centralized global damping — comparator)
//   3. LOCAL_NO_RECIP     (Per-assembly 3-timescale integral homeostasis, no neighbor sharing)
//   4. LOCAL_METAREG_FULL (Candidate I61: per-assembly saturation/stagnation/failed-explore adaptation
//                          + BCM sliding receptivity + reciprocal neighbor metaregulation)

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

enum class MetaLaw : int {
    UNREGULATED_I60    = 0,
    GLOBAL_THERMOSTAT  = 1,
    LOCAL_NO_RECIP     = 2,
    LOCAL_METAREG_FULL = 3
};

static const char* law_name(MetaLaw l) {
    switch (l) {
        case MetaLaw::UNREGULATED_I60:    return "UNREGULATED_I60";
        case MetaLaw::GLOBAL_THERMOSTAT:  return "GLOBAL_THERMOSTAT";
        case MetaLaw::LOCAL_NO_RECIP:     return "LOCAL_NO_RECIP";
        case MetaLaw::LOCAL_METAREG_FULL: return "LOCAL_METAREG_FULL";
    }
    return "UNKNOWN";
}

__global__ void i61_metareg_kernel(float* __restrict__ C_eff,
                                   const float* __restrict__ S_ref,
                                   const float* __restrict__ I_sens,
                                   float* __restrict__ a,
                                   float* __restrict__ f,
                                   float* __restrict__ u,
                                   float* __restrict__ s_loc,
                                   // Slow metaregulatory states (per assembly!)
                                   float* __restrict__ sat_int,   // persistent tension saturation integral
                                   float* __restrict__ stag_int,  // persistent stagnation integral
                                   float* __restrict__ fail_int,  // repeated unproductive exploration integral
                                   float* __restrict__ rho_damp,  // adapted local tension-resolution / inhibition gain
                                   float* __restrict__ eps_recep, // adapted local receptivity (BCM-style)
                                   float* __restrict__ th_loc,    // [K*4] per-assembly adapted modulation gains!
                                   int* __restrict__ new_edges_out,
                                   int law_id,
                                   int is_input_phase) {
    const int k = threadIdx.x; // 0..31 (single branch-free warp!)
    float* C_row = C_eff + k * K;
    const float* S_row = S_ref + k * K;

    __shared__ float sa[K], sf[K], su[K], s_sat[K], s_stag[K];
    __shared__ float s_mean_a, s_mean_u, s_glob_damp;

    const float ak = a[k], fk = f[k], uk = u[k];
    const float sens_k = I_sens[k];
    const float sk = 0.86f * s_loc[k] + 0.14f * sens_k;
    s_loc[k] = sk;

    sa[k] = ak; sf[k] = fk; su[k] = uk;
    s_sat[k] = sat_int[k]; s_stag[k] = stag_int[k];
    __syncwarp();

    float sum_a = ak, sum_u = uk;
    for (int off = 16; off > 0; off >>= 1) {
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, off);
        sum_u += __shfl_xor_sync(0xFFFFFFFFu, sum_u, off);
    }
    if (k == 0) {
        s_mean_a = sum_a / static_cast<float>(K);
        s_mean_u = sum_u / static_cast<float>(K);
        s_glob_damp = (law_id == 1) ? fmaxf(0.0f, (s_mean_u - 0.35f) * 0.45f) : 0.0f;
    }
    __syncwarp();

    // Per-assembly adapted modulation gains
    const float g0 = th_loc[k * 4 + 0];
    const float g1 = th_loc[k * 4 + 1];
    const float g2 = th_loc[k * 4 + 2];
    const float g3 = th_loc[k * 4 + 3];
    const float rest = 1.0f - sk;

    const float l0 = g0 * sk - 0.8f * rest;
    const float l1 = g1 * rest * (0.25f + uk) + 0.30f * sk - 0.25f;
    const float l2 = g2 * rest * (0.15f + 1.45f * uk) - 0.65f * sk - 0.25f;
    const float l3 = g3 * rest * fmaxf(0.0f, 1.0f - 2.1f * uk) - 0.55f + 0.18f * sat_int[k];
    const float ml = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - ml), e1 = expf(l1 - ml), e2 = expf(l2 - ml), e3 = expf(l3 - ml);
    const float inv = 1.0f / (e0 + e1 + e2 + e3);
    const float w0 = e0 * inv, w1 = e1 * inv, w2 = e2 * inv, w3 = e3 * inv;

    const float recep = eps_recep[k];
    float rec_drive = 0.0f, exp_drive = 0.0f, co_tension = 0.0f;
    float neigh_sat = 0.0f, neigh_w = 0.0f;
    int new_bridges = 0;

    #pragma unroll 4
    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float wkj = C_row[j];
        const float ready_j = sa[j] * (1.0f - 0.86f * sf[j]);
        rec_drive += wkj * ready_j;
        exp_drive += wkj * ready_j * (0.30f + 1.50f * su[j]);

        if (law_id == 3 && wkj > 0.05f) {
            neigh_sat += wkj * s_sat[j];
            neigh_w += wkj;
        }
        // EXACT Wave 11 unfixed endogenous tension genesis (no manual tuning!)
        if (ak > 0.22f && sa[j] > 0.22f && wkj > 0.08f) {
            const float disc = fmaxf(0.0f, 0.72f - S_row[j]);
            co_tension += ak * sa[j] * disc;
        }
        // Brand-new bridge formation (enhanced by local BCM receptivity when stagnated!)
        if (!is_input_phase && wkj == 0.0f && ak > (0.28f - 0.08f * recep) && sa[j] > (0.28f - 0.08f * recep)) {
            const float c_delta = 0.085f * (w1 + w2) * ak * sa[j] * (1.0f + 0.35f * recep);
            if (c_delta > 0.015f && S_row[j] > 0.12f) {
                C_row[j] = fminf(0.95f, wkj + c_delta + 0.16f * S_row[j]);
                new_bridges += 1;
            }
        }
    }

    const float net =
        w0 * (2.8f * sens_k) +
        w1 * (1.85f * rec_drive * (1.0f + 0.30f * recep)) +
        w2 * (2.45f * exp_drive * (0.35f + uk)) -
        (1.10f + 0.45f * rho_damp[k]) * s_mean_a -
        1.55f * fk -
        1.85f * w3 - 0.20f;
    const float a_new = 0.66f * ak + 0.34f * (1.0f / (1.0f + expf(-3.2f * net)));
    const float f_new = fminf(1.0f, fmaxf(0.0f, 0.90f * fk + 0.27f * a_new * a_new - 0.025f * (1.0f - a_new)));

    // EXACT Wave 11 unfixed u_sens_birth=0.18, u_endo_birth=0.16, u_resolve=0.012!
    // Only the SELF-REGULATED local damping rho_damp[k] (or naive global thermostat) modifies u!
    const float u_sens_birth = 0.18f * sens_k * (1.0f - uk);
    const float u_endo_birth = 0.16f * fminf(1.0f, co_tension);
    const float u_resolve    = (new_bridges > 0 ? 0.22f : 0.012f * (w1 + w2) * a_new);
    const float self_damp    = (law_id == 1) ? (s_glob_damp * uk) : (rho_damp[k] * uk * uk);
    const float u_new = fminf(1.0f, fmaxf(0.0f, uk + u_sens_birth + u_endo_birth - u_resolve - self_damp));

    a[k] = a_new; f[k] = f_new; u[k] = u_new;
    new_edges_out[k] += new_bridges;

    // ---- SLOW TIMESCALE: Local Homeostatic Metaregulation (ONLY for law_id >= 2!) ----
    if (law_id >= 2) {
        // 1. Saturation integral: rises ONLY on sustained tension > 0.78 (allows brief legitimate peaks!)
        const float sat_drv = (u_new > 0.78f) ? (u_new - 0.78f) * 0.22f : -0.008f;
        const float rec_sat = (law_id == 3 && neigh_w > 0.05f) ? (0.015f * (neigh_sat / neigh_w)) : 0.0f;
        const float sat_n = fminf(1.0f, fmaxf(0.0f, sat_int[k] + sat_drv + rec_sat));

        // 2. Stagnation integral: rises ONLY on dormant assemblies that STILL carry unresolved tension!
        const float stag_drv = (a_new < 0.08f && u_new > 0.15f && !is_input_phase) ? 0.014f : -0.03f;
        const float stag_n = fminf(1.0f, fmaxf(0.0f, stag_int[k] + stag_drv));

        // 3. Unproductive exploration integral: slow accumulation so genuine exploration has time to succeed!
        const float fail_drv = (w2 > 0.42f && new_bridges == 0 && !is_input_phase) ? 0.004f : -0.04f;
        const float fail_n = fminf(1.0f, fmaxf(0.0f, fail_int[k] + fail_drv));

        sat_int[k] = sat_n;
        stag_int[k] = stag_n;
        fail_int[k] = fail_n;

        // Progressive local parameter adaptation (integral feedback, ZERO hard clamping target!)
        rho_damp[k]  = fminf(0.45f, fmaxf(0.0f, rho_damp[k] + 0.025f * sat_n - 0.001f * (1.0f - sat_n)));
        eps_recep[k] = fminf(1.0f,  fmaxf(0.0f, eps_recep[k] + 0.030f * stag_n - 0.008f * sat_n));

        // Pivot local modulation coefficients Theta_k from sustained dynamical conditions!
        if (new_bridges > 0) {
            th_loc[k * 4 + 2] = fminf(3.6f, th_loc[k * 4 + 2] + 0.04f); // productive exploration reinforced
        } else if (fail_n > 0.75f) {
            th_loc[k * 4 + 2] = fmaxf(0.9f, th_loc[k * 4 + 2] - 0.025f); // futile exploration softened after real persistence
            th_loc[k * 4 + 3] = fminf(3.4f, th_loc[k * 4 + 3] + 0.025f); // shift gently toward consolidation/quiet
        }
        if (stag_n > 0.55f) {
            th_loc[k * 4 + 1] = fminf(3.4f, th_loc[k * 4 + 1] + 0.018f); // dormant unit boosts receptivity!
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
    std::printf("=== C07 Wave 12 (I61): Three-Timescale Local Homeostatic Metaregulation ===\n");
    std::printf("Device: %s (CC %d.%d) | Exact Wave 11 unfixed tension coeffs (0.18 / 0.16 / 0.012)!\n\n",
                prop.name, prop.major, prop.minor);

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

    float *d_C, *d_S, *d_I, *d_a, *d_f, *d_u, *d_sl, *d_sat, *d_stag, *d_fail, *d_rho, *d_eps, *d_th;
    int *d_nb;
    cudaMalloc(&d_C, K*K*4); cudaMalloc(&d_S, K*K*4); cudaMalloc(&d_I, K*4);
    cudaMalloc(&d_a, K*4); cudaMalloc(&d_f, K*4); cudaMalloc(&d_u, K*4); cudaMalloc(&d_sl, K*4);
    cudaMalloc(&d_sat, K*4); cudaMalloc(&d_stag, K*4); cudaMalloc(&d_fail, K*4);
    cudaMalloc(&d_rho, K*4); cudaMalloc(&d_eps, K*4); cudaMalloc(&d_th, K*4*4);
    cudaMalloc(&d_nb, K*4);
    cudaMemcpy(d_S, S_ref.data(), K*K*4, cudaMemcpyHostToDevice);

    std::printf("%-20s | PeakU  MaxU_End MeanU_End | NewBridges | MeanRho MeanEps MetaDiv\n", "Law");
    std::printf("---------------------+---------------------------+------------+------------------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave12_homeostatic_metaregulation_i61\",\n  \"device\": \"" << prop.name << "\",\n  \"laws\": [\n";
    const MetaLaw laws[] = {MetaLaw::UNREGULATED_I60, MetaLaw::GLOBAL_THERMOSTAT, MetaLaw::LOCAL_NO_RECIP, MetaLaw::LOCAL_METAREG_FULL};

    for (size_t li = 0; li < 4; ++li) {
        MetaLaw law = laws[li];
        std::vector<float> h_C = C_init, h_a(K, 0.02f), h_f(K, 0.0f), h_u(K, 0.0f), h_sl(K, 0.0f), h_I(K, 0.0f);
        std::vector<float> h_z(K, 0.0f), h_th(K * 4);
        for (int k = 0; k < K; ++k) { h_th[k*4+0]=2.6f; h_th[k*4+1]=2.0f; h_th[k*4+2]=2.2f; h_th[k*4+3]=2.2f; }
        std::vector<int> h_nb(K, 0);

        cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_u.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sl, h_sl.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sat, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_stag, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fail, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rho, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_eps, h_z.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_th, h_th.data(), K*4*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nb, h_nb.data(), K*4, cudaMemcpyHostToDevice);

        // Phase 1: Reading (48 steps)
        for (int t = 0; t < 48; ++t) {
            std::fill(h_I.begin(), h_I.end(), 0.0f); h_I[t % 12] = 1.0f;
            cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
            i61_metareg_kernel<<<1, K>>>(d_C, d_S, d_I, d_a, d_f, d_u, d_sl, d_sat, d_stag, d_fail, d_rho, d_eps, d_th, d_nb, static_cast<int>(law), 1);
        }
        // Phase 2: Extended pure silence (600 steps!) — watch saturation self-cure AND bridges grow!
        std::fill(h_I.begin(), h_I.end(), 0.0f);
        cudaMemcpy(d_I, h_I.data(), K*4, cudaMemcpyHostToDevice);
        float peak_u = 0.0f;
        for (int t = 0; t < 600; ++t) {
            i61_metareg_kernel<<<1, K>>>(d_C, d_S, d_I, d_a, d_f, d_u, d_sl, d_sat, d_stag, d_fail, d_rho, d_eps, d_th, d_nb, static_cast<int>(law), 0);
            if (t < 120 || t == 150 || t == 300 || t == 599) {
                cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
                for (int k = 0; k < K; ++k) peak_u = std::max(peak_u, h_u[k]);
            }
        }

        cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_u.data(), d_u, K*4, cudaMemcpyDeviceToHost);
        std::vector<float> h_rho(K), h_eps(K);
        cudaMemcpy(h_rho.data(), d_rho, K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_eps.data(), d_eps, K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_th.data(), d_th, K*4*4, cudaMemcpyDeviceToHost);

        float max_u = 0.0f, mean_u = 0.0f, mean_rho = 0.0f, mean_eps = 0.0f;
        for (int k = 0; k < K; ++k) {
            max_u = std::max(max_u, h_u[k]);
            mean_u += h_u[k] / K;
            mean_rho += h_rho[k] / K;
            mean_eps += h_eps[k] / K;
        }
        // Compute diversity of adapted per-assembly theta_k[4] (proves local specialization!)
        double m[4]{}, v[4]{};
        for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) m[c] += h_th[k*4+c] / K;
        for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) { double df = h_th[k*4+c]-m[c]; v[c] += df*df / K; }
        double meta_div = std::sqrt(v[0]+v[1]+v[2]+v[3]);

        int new_b = 0;
        for (int i = 0; i < K; ++i) for (int j = 0; j < K; ++j)
            if (i != j && C_init[i*K+j] == 0.0f && h_C[i*K+j] > 0.01f) ++new_b;

        std::printf("%-20s | %5.3f   %5.3f    %5.3f    |    %4d    |  %5.3f   %5.3f   %5.3f\n",
                    law_name(law), peak_u, max_u, mean_u, new_b, mean_rho, mean_eps, meta_div);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\""
           << ", \"peak_u\": " << std::fixed << std::setprecision(4) << peak_u
           << ", \"max_u_end\": " << max_u
           << ", \"mean_u_end\": " << mean_u
           << ", \"new_bridges\": " << new_b
           << ", \"mean_rho\": " << mean_rho
           << ", \"mean_eps\": " << mean_eps
           << ", \"meta_div\": " << meta_div << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave12_homeostatic_metaregulation_i61.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave12_homeostatic_metaregulation_i61.json\n");

    cudaFree(d_C); cudaFree(d_S); cudaFree(d_I); cudaFree(d_a); cudaFree(d_f); cudaFree(d_u); cudaFree(d_sl);
    cudaFree(d_sat); cudaFree(d_stag); cudaFree(d_fail); cudaFree(d_rho); cudaFree(d_eps); cudaFree(d_th); cudaFree(d_nb);
    return 0;
}
