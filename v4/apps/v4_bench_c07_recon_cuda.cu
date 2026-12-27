// SynapticContinuum V4 — Campaign 07 CUDA Reflective Field Parity & L2-Residency Probe
// Tests:
//   1. Exact GPU vs CPU numerical parity of confidence-gated recon_sweep_batch_kernel
//   2. Scaling across N_BANKS (4, 16, 32, 64) x 32 interests/bank (128..2048 concurrent interests!)
//   3. Standard L2 vs Persisting L2 accessPolicyWindow on actual device (RTX 3080 Ti sm_86 vs RTX 5060 Ti sm_120)

#include "../backends/cuda_recon_kernels.cuh"
#include "../common/v4_recon_device.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace v4;

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < kReconDim; ++i) s += a[i] * b[i];
    return s;
}

static inline void norm_d(float* v) {
    float s = dot_d(v, v);
    if (s > 1e-10f) { float inv = 1.0f / std::sqrt(s); for (uint32_t i = 0; i < kReconDim; ++i) v[i] *= inv; }
}

static DeviceReconResult cpu_ref(const DeviceReconBank& bank, const InterestRecord& ir, const ReconConfig& cfg) {
    DeviceReconResult out{};
    out.interest_id = ir.interest_id;
    const uint8_t nh = ir.n_hyps;
    if (nh == 0u || ir.state != static_cast<uint8_t>(InterestState::AWAKE)) return out;
    float p_bef[kReconMaxHyps]{}, raw[kReconMaxHyps]{}, contra[kReconMaxHyps]{};
    float pred_h[kReconMaxHyps][kReconDim]{}, pred_c[kReconMaxHyps]{};
    for (uint8_t m = 0; m < nh; ++m) {
        p_bef[m] = ir.hyps[m].p;
        for (uint32_t r = 0; r < kReconDim; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < kReconDim; ++c) acc += bank.W_fwd[r * kReconDim + c] * ir.hyps[m].key[c];
            pred_h[m][r] = acc;
        }
        float n = std::sqrt(std::max(0.0f, dot_d(pred_h[m], pred_h[m])));
        pred_c[m] = std::min(1.0f, n);
        if (n > 1e-5f) { for (uint32_t r = 0; r < kReconDim; ++r) pred_h[m][r] /= n; }
    }
    uint32_t n_obs = 0u;
    for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
        const auto& cl = ir.clues[ci];
        if (!cl.is_observed || cl.scope_bucket != ir.scope_bucket) continue;
        n_obs++;
        float retro[kReconDim]{};
        for (uint32_t r = 0; r < kReconDim; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < kReconDim; ++c) acc += bank.W_rev[r * kReconDim + c] * cl.key[c];
            retro[r] = acc;
        }
        float rn = std::sqrt(std::max(0.0f, dot_d(retro, retro)));
        float rc = std::min(1.0f, rn);
        if (rn > 1e-5f) { for (uint32_t r = 0; r < kReconDim; ++r) retro[r] /= rn; }
        for (uint8_t m = 0; m < nh; ++m) {
            float sf = pred_c[m] * dot_d(pred_h[m], cl.key);
            float sr = rc * dot_d(retro, ir.hyps[m].key);
            float ss = dot_d(ir.hyps[m].key, cl.key);
            float ct = (sf < -0.15f ? -sf : 0.0f) + (sr < -0.15f ? -sr : 0.0f);
            raw[m] += cl.weight * (cfg.lambda_fwd * sf + cfg.lambda_rev * sr + cfg.lambda_sim * ss);
            contra[m] += cl.weight * ct;
        }
    }
    if (n_obs > 0u) {
        float en = 1.0f / std::max(1.0f, static_cast<float>(n_obs) * 0.72f);
        for (uint8_t m = 0; m < nh; ++m) raw[m] = raw[m] * en - cfg.lambda_contra * (contra[m] * en);
    }
    float eg = (n_obs > 0u) ? cfg.inertia_gamma : 1.0f;
    float ml = -1e9f, lg[kReconMaxHyps]{};
    for (uint8_t m = 0; m < nh; ++m) { lg[m] = eg * std::log(std::max(p_bef[m], 1e-6f)) + cfg.score_beta * raw[m]; ml = std::max(ml, lg[m]); }
    float es = 0.0f;
    for (uint8_t m = 0; m < nh; ++m) { out.p_after[m] = std::exp(lg[m] - ml); es += out.p_after[m]; }
    for (uint8_t m = 0; m < nh; ++m) out.p_after[m] /= std::max(es, 1e-8f);
    return out;
}

int main(int argc, char** argv) {
    int dev_id = 0;
    int n_banks = 32;
    int iters = 200;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) dev_id = std::atoi(argv[++i]);
        else if (a == "--banks" && i + 1 < argc) n_banks = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    cudaSetDevice(dev_id);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev_id);
    int l2_bytes = 0, max_persist = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev_id);
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev_id);

    const uint32_t total_items = static_cast<uint32_t>(n_banks) * kReconMaxInterests;
    const size_t bank_bytes = static_cast<size_t>(n_banks) * sizeof(DeviceReconBank);
    std::printf("=== C07 CUDA Recon Kernel Probe | GPU %d: %s (CC %d.%d, L2=%.2f MiB, PersistL2=%.2f MiB) ===\n",
                dev_id, prop.name, prop.major, prop.minor,
                l2_bytes / (1024.0 * 1024.0), max_persist / (1024.0 * 1024.0));
    std::printf("sizeof(DeviceReconBank)=%zu B | n_banks=%d (%.2f MiB total) | items=%u\n",
                sizeof(DeviceReconBank), n_banks, bank_bytes / (1024.0 * 1024.0), total_items);

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<DeviceReconBank> h_banks(n_banks);
    std::vector<uint32_t> h_bi(total_items), h_ii(total_items);
    for (int b = 0; b < n_banks; ++b) {
        auto& bk = h_banks[b];
        bk.bank_version = 1ULL;
        bk.scope_bucket = 1u;
        bk.time_domain_id = 1u;
        bk.n_interests = kReconMaxInterests;
        for (uint32_t k = 0; k < kReconDim * kReconDim; ++k) {
            bk.W_fwd[k] = nd(rng) * 0.12f;
            bk.W_rev[k] = nd(rng) * 0.12f;
        }
        for (uint32_t i = 0; i < kReconMaxInterests; ++i) {
            auto& ir = bk.interests[i];
            ir.interest_id = static_cast<uint64_t>(b) * 100ULL + i + 1ULL;
            ir.state = static_cast<uint8_t>(InterestState::AWAKE);
            ir.scope_bucket = 1u;
            ir.n_hyps = 3u;
            ir.n_clues = 6u;
            ir.entropy_init = 1.09f;
            for (uint8_t m = 0; m < ir.n_hyps; ++m) {
                for (uint32_t d = 0; d < kReconDim; ++d) ir.hyps[m].key[d] = nd(rng);
                norm_d(ir.hyps[m].key);
                ir.hyps[m].p = (m == 0) ? 0.50f : 0.25f;
            }
            for (uint8_t c = 0; c < ir.n_clues; ++c) {
                for (uint32_t d = 0; d < kReconDim; ++d) ir.clues[c].key[d] = nd(rng);
                norm_d(ir.clues[c].key);
                ir.clues[c].weight = 0.8f;
                ir.clues[c].scope_bucket = 1u;
                ir.clues[c].is_observed = 1u;
            }
            uint32_t idx = b * kReconMaxInterests + i;
            h_bi[idx] = b;
            h_ii[idx] = i;
        }
    }

    DeviceReconBank* d_banks = nullptr;
    uint32_t *d_bi = nullptr, *d_ii = nullptr;
    DeviceReconResult* d_outs = nullptr;
    cudaMalloc(&d_banks, bank_bytes);
    cudaMalloc(&d_bi, total_items * sizeof(uint32_t));
    cudaMalloc(&d_ii, total_items * sizeof(uint32_t));
    cudaMalloc(&d_outs, total_items * sizeof(DeviceReconResult));
    cudaMemcpy(d_banks, h_banks.data(), bank_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bi, h_bi.data(), total_items * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ii, h_ii.data(), total_items * sizeof(uint32_t), cudaMemcpyHostToDevice);

    ReconConfig cfg{};
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // 1. Warmup + Parity Check
    recon_cuda::recon_sweep_batch_kernel<<<total_items, 64, 0, stream>>>(d_banks, d_bi, d_ii, total_items, cfg, d_outs);
    cudaStreamSynchronize(stream);
    std::vector<DeviceReconResult> h_outs(total_items);
    cudaMemcpy(h_outs.data(), d_outs, total_items * sizeof(DeviceReconResult), cudaMemcpyDeviceToHost);

    float max_p_diff = 0.0f;
    for (uint32_t i = 0; i < std::min(total_items, 64u); ++i) {
        auto ref = cpu_ref(h_banks[h_bi[i]], h_banks[h_bi[i]].interests[h_ii[i]], cfg);
        for (uint8_t m = 0; m < h_banks[h_bi[i]].interests[h_ii[i]].n_hyps; ++m) {
            max_p_diff = std::max(max_p_diff, std::fabs(ref.p_after[m] - h_outs[i].p_after[m]));
        }
    }
    std::printf("Parity (GPU vs CPU ref, 64 items): max_p_diff = %.3e\n", max_p_diff);

    auto bench_mode = [&](const char* label, bool use_persist) {
        if (use_persist) {
            bool ok = recon_cuda::configure_persisting_l2_window(stream, d_banks, bank_bytes, dev_id);
            if (!ok) { std::printf("  %s: unsupported\n", label); return; }
        }
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int w = 0; w < 20; ++w)
            recon_cuda::recon_sweep_batch_kernel<<<total_items, 64, 0, stream>>>(d_banks, d_bi, d_ii, total_items, cfg, d_outs);
        cudaStreamSynchronize(stream);
        cudaEventRecord(ev0, stream);
        for (int it = 0; it < iters; ++it)
            recon_cuda::recon_sweep_batch_kernel<<<total_items, 64, 0, stream>>>(d_banks, d_bi, d_ii, total_items, cfg, d_outs);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        float us_per_sweep = (ms * 1000.0f) / iters;
        float items_per_sec = (total_items * static_cast<float>(iters)) / (ms * 0.001f);
        std::printf("  %-18s: %7.2f us/sweep | %8.2fK interests/sec (%.1f ns/interest)\n",
                    label, us_per_sweep, items_per_sec / 1000.0f, (us_per_sweep * 1000.0f) / total_items);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    };

    bench_mode("default L2", false);
    bench_mode("persisting L2", true);

    cudaStreamDestroy(stream);
    cudaFree(d_banks); cudaFree(d_bi); cudaFree(d_ii); cudaFree(d_outs);
    return (max_p_diff < 1e-4f) ? 0 : 1;
}
