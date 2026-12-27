// SynapticContinuum V4 — Campaign 07 Wave 19B (RTX 5060 Ti, sm_120, 32 MiB L2):
// I64B-v2 — Learning-Progress-Coupled Simmballs Modulation & Adaptive Metric Plasticity
//
// Directly tests Wave 18B's discovery:
//   In Wave 18B, LOCAL_METRIC_NO_MACRO achieved ProbeAcc = 0.688 (+0.104 vs STATIC -0.238!)
//   and SubspaceSNR = 1.73x (vs SHAM 0.96x), while SIMMBALLS_FULL stalled at 1.03x because
//   macro quiet cooled BEFORE metric learning converged.
//
// Hypothesis (I64B-v2):
//   Couple macro-scale quiet to ACTUAL local metric learning progress (||Delta g_k||),
//   NOT raw bridge count! Keep slippage open while the metric is genuinely reshaping the
//   medium, and smoothly enter EARNED QUIET only once ||Delta g_k|| plateaus!
//   Also test divisive/conservation cap on bridge admission to suppress FalseBr!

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

constexpr int K = 32;
constexpr int D = 64;
constexpr int TRUE_D = 8;

enum class Law : int {
    STATIC_METRIC_I63        = 0,
    LOCAL_METRIC_UNREGULATED = 1,
    SHAM_METRIC              = 2,
    SIMMBALLS_LP_METRIC      = 3  // I64B-v2: macro quiet gated on metric LP (||Delta g_k||) + bounded bridges
};
static const char* law_name(Law l) {
    switch (l) {
        case Law::STATIC_METRIC_I63:        return "STATIC_METRIC_I63";
        case Law::LOCAL_METRIC_UNREGULATED: return "LOCAL_METRIC_UNREG";
        case Law::SHAM_METRIC:              return "SHAM_METRIC";
        case Law::SIMMBALLS_LP_METRIC:      return "SIMMBALLS_LP_METRIC";
    }
    return "UNKNOWN";
}

__global__ void simmballs_lp_kernel(const float* __restrict__ H,
                                    float* __restrict__ G,
                                    float* __restrict__ C,
                                    float* __restrict__ a,
                                    float* __restrict__ fat,
                                    float* __restrict__ macro_state, // [4]: metric_lp_ema, bridge_yield_ema, slippage, quiet_drive
                                    int law_id,
                                    int step_idx) {
    const int k = threadIdx.x;
    const float* hk = H + k * D;
    float* gk = G + k * D;
    float* Crow = C + k * K;

    __shared__ float sa[K], sf[K];
    sa[k] = a[k]; sf[k] = fat[k];
    __syncwarp();

    const int use_metric = (law_id >= 1) ? 1 : 0;
    const int is_sham    = (law_id == 2) ? 1 : 0;
    const int use_lp_mac = (law_id == 3) ? 1 : 0;

    const float m_slip  = use_lp_mac ? macro_state[2] : 0.35f;
    const float m_quiet = use_lp_mac ? macro_state[3] : 0.0f;
    // Higher precision threshold when using LP-regulated Simmballs to suppress false bridges as g_k sharpens!
    const float sim_gate = use_lp_mac ? (0.44f - 0.08f * m_slip + 0.14f * m_quiet) : 0.36f;
    const float eta_g    = use_metric ? (use_lp_mac ? (0.24f * (1.0f - 0.85f * m_quiet)) : 0.18f) : 0.0f;

    float g_grad[D];
    #pragma unroll 8
    for (int d = 0; d < D; ++d) g_grad[d] = 0.0f;

    float rec_drive = 0.0f;
    int new_br = 0;
    int deg = 0;

    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        float wkj = Crow[j];
        if (wkj > 0.05f) deg++;
        const float* hj = H + j * D;
        float num = 0.0f, nk = 0.0f, nj = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            float wd = gk[d], kd = hk[d], jd = hj[d];
            num += wd * kd * jd; nk += wd * kd * kd; nj += wd * jd * jd;
        }
        float msim = num / sqrtf(fmaxf(1e-6f, nk * nj));
        float ready_j = sa[j] * (1.0f - 0.72f * sf[j]);

        if (wkj > 0.05f) {
            rec_drive += wkj * ready_j * fmaxf(0.0f, msim);
            if (use_metric && msim > 0.22f && sa[j] > 0.10f) {
                float wl = wkj * sa[j] * msim;
                #pragma unroll 8
                for (int d = 0; d < D; ++d) {
                    int ds = is_sham ? ((d + 17 + (step_idx & 31)) & (D - 1)) : d;
                    g_grad[d] += wl * fmaxf(0.0f, hk[ds] * hj[ds]);
                }
            }
        } else if (new_br < 1 && (!use_lp_mac || deg < 8) && msim > sim_gate && (1.0f - 0.72f * sf[k]) > 0.35f) {
            // Bounded fan-out (deg < 8) prevents hub collapse / false bridge flood!
            Crow[j] = fminf(0.85f, 0.35f * msim);
            new_br = 1; deg++;
            if (use_metric) {
                #pragma unroll 8
                for (int d = 0; d < D; ++d) {
                    int ds = is_sham ? ((d + 23 + (step_idx & 31)) & (D - 1)) : d;
                    g_grad[d] += 0.75f * fmaxf(0.0f, hk[ds] * hj[ds]);
                }
            }
        }
    }

    // Update g_k & measure REAL local metric learning progress ||Delta g_k||!
    float dg_norm = 0.0f;
    if (use_metric && eta_g > 1e-4f) {
        float g_old[D], g_sum = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            g_old[d] = gk[d];
            float gn = 0.994f * gk[d] + 0.006f * 1.0f + eta_g * g_grad[d];
            gn = fminf(7.5f, fmaxf(0.06f, gn));
            gk[d] = gn; g_sum += gn;
        }
        float inv_mean = static_cast<float>(D) / fmaxf(1e-6f, g_sum);
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            gk[d] *= inv_mean;
            float df = gk[d] - g_old[d];
            dg_norm += df * df;
        }
        dg_norm = sqrtf(dg_norm);
    }

    float net = 1.6f * rec_drive - 0.85f * sf[k] - 0.45f * m_quiet - 0.12f;
    float a_new = 0.72f * sa[k] + 0.28f * (1.0f / (1.0f + expf(-2.6f * net)));
    float f_new = fminf(1.0f, fmaxf(0.0f, 0.91f * sf[k] + (new_br > 0 ? 0.38f : 0.05f * a_new)));
    a[k] = a_new; fat[k] = f_new;

    // Warp-reduced bottom-up micro -> macro update driven by REAL metric LP!
    float sum_dg = dg_norm, sum_b = static_cast<float>(new_br);
    for (int off = 16; off > 0; off >>= 1) {
        sum_dg += __shfl_xor_sync(0xFFFFFFFFu, sum_dg, off);
        sum_b  += __shfl_xor_sync(0xFFFFFFFFu, sum_b, off);
    }
    if (k == 0 && use_lp_mac) {
        float lp_now = fminf(1.0f, (sum_dg / static_cast<float>(K)) * 3.5f);
        float by_now = fminf(1.0f, sum_b / 3.0f);
        float lp_ema = 0.90f * macro_state[0] + 0.10f * lp_now;
        float by_ema = 0.90f * macro_state[1] + 0.10f * by_now;
        // Slippage stays OPEN while EITHER metric LP or bridge yield is active!
        float slip_t = fminf(1.0f, fmaxf(0.0f, 0.85f * lp_ema + 0.45f * by_ema));
        float slip   = 0.92f * macro_state[2] + 0.08f * slip_t;
        // Quiet rises ONLY once BOTH metric LP AND bridge yield plateau!
        float quiet_t = fminf(1.0f, fmaxf(0.0f, (1.0f - 2.2f * lp_ema) * (1.0f - 2.0f * by_ema)));
        float quiet   = (step_idx < 40) ? (0.98f * macro_state[3]) : (0.94f * macro_state[3] + 0.06f * quiet_t);
        macro_state[0] = lp_ema;
        macro_state[1] = by_ema;
        macro_state[2] = slip;
        macro_state[3] = quiet;
    }
}

static inline void norm_d(float* v) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += v[d]*v[d];
    if (s > 1e-8f) { float inv = 1.0f / std::sqrt(s); for (int d = 0; d < D; ++d) v[d] *= inv; }
}
static inline float metric_cos(const float* g, const float* a, const float* b) {
    float num = 0.0f, na = 0.0f, nb = 0.0f;
    for (int d = 0; d < D; ++d) { num += g[d]*a[d]*b[d]; na += g[d]*a[d]*a[d]; nb += g[d]*b[d]*b[d]; }
    return num / std::sqrt(std::max(1e-8f, na * nb));
}

struct World {
    std::vector<float> H, C_init;
    std::vector<int> cluster;
    float pq[D]{}, pp[D]{}, pn[D]{};
};
static World make_world(uint32_t seed, bool mundane_only) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    World w; w.H.assign(K * D, 0.0f); w.cluster.assign(K, -1); w.C_init.assign(K * K, 0.0f);
    float cen[4][TRUE_D]{};
    for (int c = 0; c < 4; ++c) {
        float s = 0.0f; for (int d = 0; d < TRUE_D; ++d) { cen[c][d] = nd(rng); s += cen[c][d]*cen[c][d]; }
        float inv = 1.0f / std::sqrt(s); for (int d = 0; d < TRUE_D; ++d) cen[c][d] *= inv;
    }
    const float nscale = 0.95f / std::sqrt(static_cast<float>(D - TRUE_D));
    for (int k = 0; k < K; ++k) {
        int c = k % 4; w.cluster[k] = mundane_only ? -1 : c;
        float* hk = w.H.data() + k * D;
        if (mundane_only) for (int d = 0; d < D; ++d) hk[d] = nd(rng);
        else {
            for (int d = 0; d < TRUE_D; ++d) hk[d] = 0.88f * cen[c][d] + 0.08f * nd(rng);
            for (int d = TRUE_D; d < D; ++d) hk[d] = nscale * nd(rng);
        }
        norm_d(hk);
    }
    if (!mundane_only) {
        for (int c = 0; c < 4; ++c) {
            int i0=c, i1=c+4, i2=c+8;
            w.C_init[i0*K+i1] = w.C_init[i1*K+i0] = 0.70f;
            w.C_init[i1*K+i2] = w.C_init[i2*K+i1] = 0.65f;
        }
    }
    float nuis[D]{}; const float pns = 1.05f / std::sqrt(static_cast<float>(D - TRUE_D));
    for (int d = TRUE_D; d < D; ++d) nuis[d] = pns * nd(rng);
    for (int d = 0; d < TRUE_D; ++d) {
        w.pq[d] = 0.85f * cen[0][d] + 0.08f * nd(rng);
        w.pp[d] = 0.85f * cen[0][d] + 0.08f * nd(rng);
        w.pn[d] = 0.85f * cen[1][d] + 0.08f * nd(rng);
    }
    for (int d = TRUE_D; d < D; ++d) {
        w.pq[d] = nuis[d] + 0.03f * nd(rng);
        w.pp[d] = pns * nd(rng);
        w.pn[d] = 0.92f * nuis[d] + 0.03f * nd(rng);
    }
    norm_d(w.pq); norm_d(w.pp); norm_d(w.pn);
    return w;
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
    std::printf("=== C07 Wave 19B (I64B-v2): LP-Coupled Simmballs & Adaptive Metric (%s) ===\n\n", prop.name);

    float *d_H, *d_G, *d_C, *d_a, *d_f, *d_mac;
    cudaMalloc(&d_H, K*D*4); cudaMalloc(&d_G, K*D*4); cudaMalloc(&d_C, K*K*4);
    cudaMalloc(&d_a, K*4); cudaMalloc(&d_f, K*4); cudaMalloc(&d_mac, 4*4);

    constexpr int SEEDS = 16;
    std::printf("%-22s | TrueBr FalseBr Prec  | SubspaceSNR | ProbeAcc ProbeMargin | QuietEnd us/step\n", "Law");
    std::printf("-----------------------+---------------------+-------------+---------------------+-----------------\n");
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave19b_simmballs_lp_metric\",\n  \"device\": \"" << prop.name << "\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    for (int li = 0; li < 4; ++li) {
        Law law = static_cast<Law>(li);
        double stb=0, sfb=0, spr=0, ssnr=0, spa=0, spm=0, sqe=0, sus=0;
        for (int s = 0; s < SEEDS; ++s) {
            World w = make_world(19500u + s, false);
            std::vector<float> h_G(K*D, 1.0f), h_C = w.C_init, h_a(K, 0.25f), h_f(K, 0.0f), h_mac = {0.25f, 0.15f, 0.40f, 0.0f};
            cudaMemcpy(d_H, w.H.data(), K*D*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_G, h_G.data(), K*D*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_mac, h_mac.data(), 4*4, cudaMemcpyHostToDevice);

            cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            cudaEventRecord(ev0);
            constexpr int STEPS = 320;
            for (int t = 0; t < STEPS; ++t) simmballs_lp_kernel<<<1, K>>>(d_H, d_G, d_C, d_a, d_f, d_mac, li, t);
            cudaEventRecord(ev1); cudaEventSynchronize(ev1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            sus += (ms * 1000.0) / STEPS;

            cudaMemcpy(h_G.data(), d_G, K*D*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_mac.data(), d_mac, 4*4, cudaMemcpyDeviceToHost);

            int tb=0, fb=0;
            for (int i = 0; i < K; ++i) for (int j = i + 1; j < K; ++j)
                if (w.C_init[i*K+j]==0.0f && (h_C[i*K+j]>0.01f || h_C[j*K+i]>0.01f)) { if (w.cluster[i]==w.cluster[j]) tb++; else fb++; }
            double tsum=0, nsum=0;
            for (int k = 0; k < K; ++k) {
                for (int d = 0; d < TRUE_D; ++d) tsum += h_G[k*D+d];
                for (int d = TRUE_D; d < D; ++d) nsum += h_G[k*D+d];
            }
            double snr = (tsum / (K * TRUE_D)) / std::max(1e-6, (nsum / (K * (D - TRUE_D))));
            float g0[D]{}; int c0n=0;
            for (int k = 0; k < K; ++k) if (w.cluster[k]==0) { for (int d = 0; d < D; ++d) g0[d] += h_G[k*D+d]; c0n++; }
            for (int d = 0; d < D; ++d) g0[d] /= std::max(1, c0n);
            float cp = metric_cos(g0, w.pq, w.pp), cn = metric_cos(g0, w.pq, w.pn);

            stb+=tb; sfb+=fb; spr+=(tb+fb>0)?double(tb)/(tb+fb):0.0; ssnr+=snr; spa+=(cp>cn)?1.0:0.0; spm+=(cp-cn); sqe+=h_mac[3];
        }
        stb/=SEEDS; sfb/=SEEDS; spr/=SEEDS; ssnr/=SEEDS; spa/=SEEDS; spm/=SEEDS; sqe/=SEEDS; sus/=SEEDS;
        std::printf("%-22s | %6.1f  %6.1f  %5.3f |   %6.2fx   |   %5.3f    %+6.3f   |  %5.3f   %5.2f\n",
                    law_name(law), stb, sfb, spr, ssnr, spa, spm, sqe, sus);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"true_bridges\": " << std::fixed << std::setprecision(2) << stb
           << ", \"false_bridges\": " << sfb << ", \"precision\": " << std::setprecision(4) << spr
           << ", \"subspace_snr\": " << std::setprecision(3) << ssnr
           << ", \"probe_acc\": " << std::setprecision(4) << spa
           << ", \"probe_margin\": " << spm
           << ", \"quiet_end\": " << sqe
           << ", \"us_per_step\": " << std::setprecision(2) << sus << "}";
    }
    // Mundane quiet control
    double mf_br = 0.0, mqe = 0.0;
    for (int s = 0; s < SEEDS; ++s) {
        World wm = make_world(29500u + s, true);
        std::vector<float> h_G(K*D, 1.0f), h_C = wm.C_init, h_a(K, 0.20f), h_f(K, 0.0f), h_mac = {0.0f, 0.0f, 0.20f, 0.0f};
        cudaMemcpy(d_H, wm.H.data(), K*D*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_G, h_G.data(), K*D*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mac, h_mac.data(), 4*4, cudaMemcpyHostToDevice);
        for (int t = 0; t < 320; ++t) simmballs_lp_kernel<<<1, K>>>(d_H, d_G, d_C, d_a, d_f, d_mac, 3, t);
        cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mac.data(), d_mac, 4*4, cudaMemcpyDeviceToHost);
        int br = 0; for (int i = 0; i < K; ++i) for (int j = i + 1; j < K; ++j) if (h_C[i*K+j]>0.01f || h_C[j*K+i]>0.01f) br++;
        mf_br += br; mqe += h_mac[3];
    }
    mf_br /= SEEDS; mqe /= SEEDS;
    std::printf("\nMundane Quiet Control (SIMMBALLS_LP_METRIC): spurious_bridges=%.2f | quiet_end=%.3f\n", mf_br, mqe);
    js << "\n  ],\n  \"mundane_quiet_control\": {\"spurious_bridges\": " << std::fixed << std::setprecision(2) << mf_br
       << ", \"quiet_end\": " << std::setprecision(4) << mqe << "}\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave19b_simmballs_lp_metric.json");
    ofs << js.str();
    std::printf("Wrote docs/campaign07_evidence/wave19b_simmballs_lp_metric.json\n");
    cudaFree(d_H); cudaFree(d_G); cudaFree(d_C); cudaFree(d_a); cudaFree(d_f); cudaFree(d_mac);
    return 0;
}
