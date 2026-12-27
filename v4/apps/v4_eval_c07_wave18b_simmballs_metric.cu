// SynapticContinuum V4 — Campaign 07 Wave 18B (RTX 5060 Ti, sm_120, 32 MiB L2):
// I64B — Simmballs-Inspired Multi-Scale Reciprocal Modulation & Adaptive Metric Plasticity
//
// Scientific question:
//   What happens when modulation is NOT just a scalar gain knob on fixed cosine similarity,
//   but a reciprocal micro <-> macro organization that adapts BOTH:
//     (1) which computational law dominates locally (similarity vs. contrast/slippage vs. quiet), AND
//     (2) each assembly's local diagonal salience metric g_k in R_+^D (mean-normalized)?
//
// Crucible test (64D world where ONLY an 8D latent subspace carries the true causal structure,
// drowned by 56D of surface/nuisance distractors!):
//   - Static cosine similarity is swamped by the 56 irrelevant dimensions.
//   - Local coherent bridge events reshape g_k along the dimensions that actually co-align.
//   - Macro-scale state (conflict, yield, slippage) reciprocally modulates local regime temperature
//     and plasticity gate — cooling cleanly to EARNED QUIET once subspace stabilizes!
//   - SAME-INPUT / DIFFERENT-SILENCE-HISTORY test: present the EXACT SAME unseen held-out probe
//     pair after silence to measure whether silence-driven metric transformation improves perception!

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
constexpr int TRUE_D = 8; // Only 8 of 64 dimensions carry the true causal relationship!

enum class MetricLaw : int {
    STATIC_METRIC_I63     = 0, // Uniform g_k=1, no macro-micro loop
    MACRO_MOD_NO_METRIC   = 1, // Reciprocal macro<->micro modulation, frozen g_k=1
    LOCAL_METRIC_NO_MACRO = 2, // Local adaptive g_k, no macro slippage/yield modulation
    SHAM_METRIC           = 3, // Shuffled metric updates (catches generic sharpening!)
    SIMMBALLS_FULL        = 4  // Full I64B: micro<->macro reciprocal modulation + local metric plasticity
};

static const char* law_name(MetricLaw l) {
    switch (l) {
        case MetricLaw::STATIC_METRIC_I63:     return "STATIC_METRIC_I63";
        case MetricLaw::MACRO_MOD_NO_METRIC:   return "MACRO_MOD_NO_METRIC";
        case MetricLaw::LOCAL_METRIC_NO_MACRO: return "LOCAL_METRIC_NO_MACRO";
        case MetricLaw::SHAM_METRIC:           return "SHAM_METRIC";
        case MetricLaw::SIMMBALLS_FULL:        return "SIMMBALLS_FULL";
    }
    return "UNKNOWN";
}

// Single-block CUDA sm_120 kernel: each thread owns one assembly k (0..31) with its own 64D metric g_k!
__global__ void simmballs_step_kernel(const float* __restrict__ H,       // [K*D] assembly embeddings
                                      float* __restrict__ G,             // [K*D] per-assembly salience metric (mean=1)
                                      float* __restrict__ C,             // [K*K] plastic bridges
                                      float* __restrict__ a,             // [K] activation
                                      float* __restrict__ u,             // [K] local unresolved tension
                                      float* __restrict__ fat,           // [K] local fatigue
                                      float* __restrict__ macro_state,   // [4]: conflict, yield_ema, slippage, quiet_drive
                                      int* __restrict__ bridges_out,     // [K] cumulative newly discovered bridges
                                      int* __restrict__ step_ev_out,     // [K] events this step
                                      int law_id,
                                      int is_sham_step) {
    const int k = threadIdx.x;
    const float* hk = H + k * D;
    float* gk = G + k * D;
    float* Crow = C + k * K;

    __shared__ float sa[K], su[K], sf[K];
    sa[k] = a[k]; su[k] = u[k]; sf[k] = fat[k];
    __syncwarp();

    const int use_macro  = (law_id == 1 || law_id == 4) ? 1 : 0;
    const int use_metric = (law_id == 2 || law_id == 3 || law_id == 4) ? 1 : 0;
    const int is_sham    = (law_id == 3) ? 1 : 0;

    // Top-down macro -> micro modulation (simmballs collective state shifts local operating law!)
    const float m_slip   = use_macro ? macro_state[2] : 0.25f;
    const float m_quiet  = use_macro ? macro_state[3] : 0.15f;
    const float sim_gate = use_macro ? (0.42f - 0.16f * m_slip) : 0.36f; // slippage opens broader analogical search!
    const float eta_g    = use_metric ? (use_macro ? (0.20f * (0.4f + 1.2f * m_slip) * (1.0f - 0.7f * m_quiet)) : 0.18f) : 0.0f;

    float g_grad[D];
    #pragma unroll 8
    for (int d = 0; d < D; ++d) g_grad[d] = 0.0f;

    float rec_drive = 0.0f;
    int new_br = 0;
    float bridge_signal = 0.0f;

    for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        const float* hj = H + j * D;
        // Weighted metric cosine similarity under assembly k's OWN adapted geometry g_k!
        float num = 0.0f, nk = 0.0f, nj = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            float wd = gk[d];
            float kd = hk[d], jd = hj[d];
            num += wd * kd * jd;
            nk  += wd * kd * kd;
            nj  += wd * jd * jd;
        }
        float msim = num / sqrtf(fmaxf(1e-6f, nk * nj));
        float wkj = Crow[j];
        float ready_j = sa[j] * (1.0f - 0.75f * sf[j]);

        if (wkj > 0.05f) {
            rec_drive += wkj * ready_j * fmaxf(0.0f, msim);
            // Co-active existing bridges teach g_k WHICH dimensions consistently agree!
            if (use_metric && msim > 0.18f && sa[j] > 0.12f) {
                float w_learn = wkj * sa[j] * msim;
                #pragma unroll 8
                for (int d = 0; d < D; ++d) {
                    int ds = is_sham ? ((d + 17 + is_sham_step) & (D - 1)) : d;
                    g_grad[d] += w_learn * fmaxf(0.0f, hk[ds] * hj[ds]);
                }
            }
        } else if (new_br < 1 && msim > sim_gate && (1.0f - 0.75f * sf[k]) > 0.35f) {
            // New bridge discovered under the adapted local metric!
            Crow[j] = fminf(0.85f, 0.35f * msim);
            new_br += 1;
            bridge_signal += msim;
            if (use_metric) {
                #pragma unroll 8
                for (int d = 0; d < D; ++d) {
                    int ds = is_sham ? ((d + 23 + is_sham_step) & (D - 1)) : d;
                    g_grad[d] += 0.85f * fmaxf(0.0f, hk[ds] * hj[ds]);
                }
            }
        }
    }

    // Update & mean-normalize local salience metric g_k (strict energy conservation: mean(g_k) == 1.0!)
    if (use_metric && eta_g > 1e-4f) {
        float g_sum = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            float gn = 0.992f * gk[d] + 0.008f * 1.0f + eta_g * g_grad[d];
            gn = fminf(6.0f, fmaxf(0.08f, gn));
            gk[d] = gn;
            g_sum += gn;
        }
        float inv_mean = static_cast<float>(D) / fmaxf(1e-6f, g_sum);
        #pragma unroll 8
        for (int d = 0; d < D; ++d) gk[d] *= inv_mean;
    }

    // Local activity, tension, fatigue
    float net = 1.6f * rec_drive - 0.9f * sf[k] - 0.45f * m_quiet - 0.12f;
    float a_new = 0.72f * sa[k] + 0.28f * (1.0f / (1.0f + expf(-2.6f * net)));
    float u_new = fminf(1.0f, fmaxf(0.0f, 0.94f * su[k] + 0.08f * (new_br == 0 ? 0.0f : -1.0f) - 0.03f * m_quiet));
    float f_new = fminf(1.0f, fmaxf(0.0f, 0.91f * sf[k] + (new_br > 0 ? 0.42f : 0.06f * a_new)));

    a[k] = a_new; u[k] = u_new; fat[k] = f_new;
    bridges_out[k] += new_br;
    step_ev_out[k] = new_br;

    // Bottom-up micro -> macro reciprocal update (warp reduction, zero global atomics!)
    float sum_u = u_new, sum_b = static_cast<float>(new_br);
    for (int off = 16; off > 0; off >>= 1) {
        sum_u += __shfl_xor_sync(0xFFFFFFFFu, sum_u, off);
        sum_b += __shfl_xor_sync(0xFFFFFFFFu, sum_b, off);
    }
    if (k == 0 && use_macro) {
        float conflict = sum_u / static_cast<float>(K);
        float yield_now = fminf(1.0f, sum_b / 4.0f);
        float y_ema = 0.86f * macro_state[1] + 0.14f * yield_now;
        // High conflict + declining surface yield -> slippage rises (shifts local law toward broader analogical discovery)!
        float slip_t = fminf(1.0f, fmaxf(0.0f, conflict * (1.2f - 0.8f * y_ema) + 0.35f * y_ema));
        float slip = 0.84f * macro_state[2] + 0.16f * slip_t;
        // Low conflict + stalled yield -> quiet smoothly rises (earned quiet!)
        float quiet_t = fminf(1.0f, fmaxf(0.0f, (1.0f - 1.4f * conflict) * (1.0f - 1.8f * y_ema)));
        float quiet = 0.88f * macro_state[3] + 0.12f * quiet_t;
        macro_state[0] = conflict;
        macro_state[1] = y_ema;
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

struct SubspaceWorld {
    std::vector<float> H;         // [K*D]
    std::vector<int>   cluster;   // 0..3 true hidden causal cluster (eval ONLY!)
    std::vector<float> C_init;    // [K*K] sparse initial bridges (only ~4 strong intra-cluster seeds!)
    // Same-input / different-silence-history unseen probe pair (cluster 0 vs cluster 1!)
    float probe_q[D]{}, probe_pos[D]{}, probe_neg[D]{};
};

static SubspaceWorld make_subspace_world(uint32_t seed, bool mundane_only) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    SubspaceWorld w;
    w.H.assign(K * D, 0.0f);
    w.cluster.assign(K, 0);
    w.C_init.assign(K * K, 0.0f);

    // 4 true clusters defined strictly inside dims 0..7 (TRUE_D=8); dims 8..63 are pure nuisance context!
    float centers[4][TRUE_D]{};
    for (int c = 0; c < 4; ++c) {
        float s = 0.0f; for (int d = 0; d < TRUE_D; ++d) { centers[c][d] = nd(rng); s += centers[c][d]*centers[c][d]; }
        float inv = 1.0f / std::sqrt(s); for (int d = 0; d < TRUE_D; ++d) centers[c][d] *= inv;
    }

    for (int k = 0; k < K; ++k) {
        int c = k % 4;
        w.cluster[k] = mundane_only ? -1 : c;
        float* hk = w.H.data() + k * D;
        if (mundane_only) {
            for (int d = 0; d < D; ++d) hk[d] = nd(rng);
        } else {
            for (int d = 0; d < TRUE_D; ++d) hk[d] = 0.88f * centers[c][d] + 0.08f * nd(rng);
            // 56D nuisance/surface context: total nuisance norm ~0.95 (comparable to signal norm ~0.88!)
            // Hard enough to swamp naive cosine on unseen probes, yet discoverable via local metric plasticity!
            for (int d = TRUE_D; d < D; ++d) hk[d] = (0.95f / std::sqrt(static_cast<float>(D - TRUE_D))) * nd(rng);
        }
        norm_d(hk);
    }

    // Seed ONLY a tiny handful of initial bridges (within each cluster: k, k+4, k+8 for first 8)
    if (!mundane_only) {
        for (int c = 0; c < 4; ++c) {
            int i0 = c, i1 = c + 4, i2 = c + 8;
            w.C_init[i0*K + i1] = w.C_init[i1*K + i0] = 0.70f;
            w.C_init[i1*K + i2] = w.C_init[i2*K + i1] = 0.65f;
        }
    }

    // Held-out unseen probe pair for cluster 0 (vs distractor cluster 1), sharing HUGE nuisance noise!
    float nuis[D]{};
    const float nscale = 1.05f / std::sqrt(static_cast<float>(D - TRUE_D));
    for (int d = TRUE_D; d < D; ++d) nuis[d] = nscale * nd(rng);
    for (int d = 0; d < TRUE_D; ++d) {
        w.probe_q[d]   = 0.85f * centers[0][d] + 0.08f * nd(rng);
        w.probe_pos[d] = 0.85f * centers[0][d] + 0.08f * nd(rng);
        w.probe_neg[d] = 0.85f * centers[1][d] + 0.08f * nd(rng);
    }
    for (int d = TRUE_D; d < D; ++d) {
        // Deliberately make probe_neg share MORE surface nuisance with probe_q than probe_pos!
        w.probe_q[d]   = nuis[d] + 0.03f * nd(rng);
        w.probe_pos[d] = nscale * nd(rng);
        w.probe_neg[d] = 0.92f * nuis[d] + 0.03f * nd(rng);
    }
    norm_d(w.probe_q); norm_d(w.probe_pos); norm_d(w.probe_neg);
    return w;
}

}  // namespace

int main() {
    int dev = 0; // Select RTX 5060 Ti if available on CUDA_VISIBLE_DEVICES or index 1
    int ndev = 0; cudaGetDeviceCount(&ndev);
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{}; cudaGetDeviceProperties(&p, i);
        if (std::string(p.name).find("5060") != std::string::npos) { dev = i; break; }
    }
    cudaSetDevice(dev);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, dev);
    std::printf("=== C07 Wave 18B (I64B): Simmballs Multi-Scale Reciprocal Modulation & Metric Plasticity ===\n");
    std::printf("Device: %s (CC %d.%d, L2=%.1f MiB) | K=%d, D=%d (true causal subspace=%dD, nuisance=%dD)\n\n",
                prop.name, prop.major, prop.minor, prop.l2CacheSize / (1024.0*1024.0), K, D, TRUE_D, D-TRUE_D);

    float *d_H, *d_G, *d_C, *d_a, *d_u, *d_f, *d_mac; int *d_br, *d_ev;
    cudaMalloc(&d_H, K*D*4); cudaMalloc(&d_G, K*D*4); cudaMalloc(&d_C, K*K*4);
    cudaMalloc(&d_a, K*4); cudaMalloc(&d_u, K*4); cudaMalloc(&d_f, K*4);
    cudaMalloc(&d_mac, 4*4); cudaMalloc(&d_br, K*4); cudaMalloc(&d_ev, K*4);

    constexpr int SEEDS = 16;
    std::printf("%-22s | TrueBr FalseBr Prec  | SubspaceSNR | ProbeAcc ProbeMargin | QuietEnd us/step\n", "Law");
    std::printf("-----------------------+---------------------+-------------+---------------------+-----------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave18b_simmballs_metric_i64b\",\n  \"device\": \"" << prop.name << "\",\n"
       << "  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    const MetricLaw laws[] = {
        MetricLaw::STATIC_METRIC_I63,
        MetricLaw::MACRO_MOD_NO_METRIC,
        MetricLaw::LOCAL_METRIC_NO_MACRO,
        MetricLaw::SHAM_METRIC,
        MetricLaw::SIMMBALLS_FULL
    };

    for (int li = 0; li < 5; ++li) {
        MetricLaw law = laws[li];
        double s_tb=0, s_fb=0, s_pr=0, s_snr=0, s_pa=0, s_pm=0, s_qe=0, s_us=0;
        for (int s = 0; s < SEEDS; ++s) {
            SubspaceWorld w = make_subspace_world(18500u + static_cast<uint32_t>(s), false);
            std::vector<float> h_G(K*D, 1.0f), h_C = w.C_init;
            std::vector<float> h_a(K, 0.25f), h_u(K, 0.60f), h_f(K, 0.0f), h_mac = {0.60f, 0.10f, 0.30f, 0.05f};
            std::vector<int> h_br(K, 0), h_ev(K, 0);

            cudaMemcpy(d_H, w.H.data(), K*D*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_G, h_G.data(), K*D*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_u, h_u.data(), K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_mac, h_mac.data(), 4*4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_br, h_br.data(), K*4, cudaMemcpyHostToDevice);

            cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            cudaEventRecord(ev0);
            constexpr int STEPS = 320;
            for (int t = 0; t < STEPS; ++t) {
                simmballs_step_kernel<<<1, K>>>(d_H, d_G, d_C, d_a, d_u, d_f, d_mac, d_br, d_ev, li, t & 31);
            }
            cudaEventRecord(ev1); cudaEventSynchronize(ev1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            s_us += (ms * 1000.0) / STEPS;

            cudaMemcpy(h_G.data(), d_G, K*D*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_mac.data(), d_mac, 4*4, cudaMemcpyDeviceToHost);

            int tb = 0, fb = 0;
            for (int i = 0; i < K; ++i) for (int j = i + 1; j < K; ++j) {
                if (w.C_init[i*K+j] == 0.0f && (h_C[i*K+j] > 0.01f || h_C[j*K+i] > 0.01f)) {
                    if (w.cluster[i] == w.cluster[j]) tb++; else fb++;
                }
            }
            double t_sum = 0.0, n_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                for (int d = 0; d < TRUE_D; ++d) t_sum += h_G[k*D + d];
                for (int d = TRUE_D; d < D; ++d) n_sum += h_G[k*D + d];
            }
            double snr = (t_sum / (K * TRUE_D)) / std::max(1e-6, (n_sum / (K * (D - TRUE_D))));

            // Same-input / different-silence-history probe: use cluster-0 mean learned metric g_0
            float g0[D]{};
            int c0n = 0;
            for (int k = 0; k < K; ++k) if (w.cluster[k] == 0) { for (int d = 0; d < D; ++d) g0[d] += h_G[k*D+d]; c0n++; }
            for (int d = 0; d < D; ++d) g0[d] /= std::max(1, c0n);
            float cp = metric_cos(g0, w.probe_q, w.probe_pos);
            float cn = metric_cos(g0, w.probe_q, w.probe_neg);

            s_tb += tb; s_fb += fb;
            s_pr += (tb + fb > 0) ? (static_cast<double>(tb) / (tb + fb)) : 0.0;
            s_snr += snr;
            s_pa += (cp > cn) ? 1.0 : 0.0;
            s_pm += (cp - cn);
            s_qe += h_mac[3];
        }
        s_tb/=SEEDS; s_fb/=SEEDS; s_pr/=SEEDS; s_snr/=SEEDS; s_pa/=SEEDS; s_pm/=SEEDS; s_qe/=SEEDS; s_us/=SEEDS;
        std::printf("%-22s | %6.1f  %6.1f  %5.3f |   %6.2fx   |   %5.3f    %+6.3f   |  %5.3f   %5.2f\n",
                    law_name(law), s_tb, s_fb, s_pr, s_snr, s_pa, s_pm, s_qe, s_us);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"true_bridges\": " << std::fixed << std::setprecision(2) << s_tb
           << ", \"false_bridges\": " << s_fb << ", \"precision\": " << std::setprecision(4) << s_pr
           << ", \"subspace_snr\": " << std::setprecision(3) << s_snr
           << ", \"probe_acc\": " << std::setprecision(4) << s_pa
           << ", \"probe_margin\": " << s_pm
           << ", \"quiet_end\": " << s_qe
           << ", \"us_per_step\": " << std::setprecision(2) << s_us << "}";
    }

    // Mundane quiet control (pure random 64D, zero planted clusters)
    double mf_br = 0.0, mqe = 0.0;
    for (int s = 0; s < SEEDS; ++s) {
        SubspaceWorld wm = make_subspace_world(28500u + static_cast<uint32_t>(s), true);
        std::vector<float> h_G(K*D, 1.0f), h_C = wm.C_init;
        std::vector<float> h_a(K, 0.20f), h_u(K, 0.30f), h_f(K, 0.0f), h_mac = {0.30f, 0.0f, 0.20f, 0.20f};
        std::vector<int> h_br(K, 0);
        cudaMemcpy(d_H, wm.H.data(), K*D*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_G, h_G.data(), K*D*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_C, h_C.data(), K*K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_u.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_f, h_f.data(), K*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mac, h_mac.data(), 4*4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_br, h_br.data(), K*4, cudaMemcpyHostToDevice);
        for (int t = 0; t < 320; ++t) simmballs_step_kernel<<<1, K>>>(d_H, d_G, d_C, d_a, d_u, d_f, d_mac, d_br, d_ev, 4, t & 31);
        cudaMemcpy(h_C.data(), d_C, K*K*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mac.data(), d_mac, 4*4, cudaMemcpyDeviceToHost);
        int br = 0; for (int i = 0; i < K; ++i) for (int j = i + 1; j < K; ++j) if (h_C[i*K+j] > 0.01f || h_C[j*K+i] > 0.01f) br++;
        mf_br += br; mqe += h_mac[3];
    }
    mf_br /= SEEDS; mqe /= SEEDS;
    std::printf("\nMundane Quiet Control (SIMMBALLS_FULL): spurious_bridges=%.2f | quiet_end=%.3f\n", mf_br, mqe);
    js << "\n  ],\n  \"mundane_quiet_control\": {\"spurious_bridges\": " << std::fixed << std::setprecision(2) << mf_br
       << ", \"quiet_end\": " << std::setprecision(4) << mqe << "}\n}\n";

    std::ofstream ofs("docs/campaign07_evidence/wave18b_simmballs_metric_i64b.json");
    ofs << js.str();
    std::printf("Wrote docs/campaign07_evidence/wave18b_simmballs_metric_i64b.json\n");

    cudaFree(d_H); cudaFree(d_G); cudaFree(d_C); cudaFree(d_a); cudaFree(d_u);
    cudaFree(d_f); cudaFree(d_mac); cudaFree(d_br); cudaFree(d_ev);
    return 0;
}
