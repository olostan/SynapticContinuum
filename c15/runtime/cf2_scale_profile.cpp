// Campaign 15 — Scale, Latency, VRAM & Event-Dispatch Profile (K=1024, 4096, 16384)
#include "cf2_medium.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>

using namespace cf2;

int main(int argc, char** argv) {
    int gpu = 0;
    std::string out_json = "docs/campaign15_evidence/c15_scale_profile.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }
    cudaSetDevice(gpu);
    std::printf("=== Campaign 15: Continuum-F^2 Scale, Latency & Memory Profile (gpu=%d, D=%d) ===\n", gpu, D);
    const int Ks[3] = {1024, 4096, 16384};
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c15_scale_profile\", \"D\": " << D << ", \"profiles\": [\n";

    for (int ki = 0; ki < 3; ++ki) {
        int K = Ks[ki];
        size_t free_b0 = 0, tot_b0 = 0;
        cudaMemGetInfo(&free_b0, &tot_b0);
        MediumConfig cfg; cfg.K = K; cfg.new_chart_dist2 = 3.2f; cfg.seed = 159001u + ki;
        ContinuumF2 med(cfg);
        size_t free_b1 = 0, tot_b1 = 0;
        cudaMemGetInfo(&free_b1, &tot_b1);
        double vram_mb = (double)(free_b0 - free_b1) / (1024.0 * 1024.0);

        std::mt19937 rng(159001u + ki);
        std::normal_distribution<float> nd(0.0f, 0.10f);
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 400; ++t) {
            float x[D], y[D];
            int reg = t % 8;
            for (int i = 0; i < D; ++i) {
                x[i] = ((i == reg * 4) ? 2.2f : 0.0f) + nd(rng);
                y[i] = x[i] + ((i == 32 + reg) ? 0.5f : 0.0f);
            }
            med.observe(x, y);
        }
        cudaDeviceSynchronize();
        double obs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        auto t1 = std::chrono::steady_clock::now();
        int endo_rnds = 0;
        uint64_t active_u = 0;
        for (int r = 0; r < 100; ++r) {
            int q = med.step_endogenous();
            if (q > 0) { endo_rnds++; active_u += (uint64_t)q; }
        }
        cudaDeviceSynchronize();
        double endo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        double idle_skip_pct = 100.0 * (1.0 - (double)active_u / (100.0 * (double)K));

        std::string ck = "/tmp/c15_scale_tmp.cf02";
        auto t2 = std::chrono::steady_clock::now();
        med.save_checkpoint(ck);
        double save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
        auto t3 = std::chrono::steady_clock::now();
        med.load_checkpoint(ck);
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();

        std::printf("  K=%5d | VRAM=%6.1f MiB | 400 obs=%6.1f ms (%.3f ms/obs) | 100 endo=%5.2f ms (active=%llu, skip=%.3f%%) | ckpt save=%.1fms load=%.1fms\n",
            K, vram_mb, obs_ms, obs_ms / 400.0, endo_ms, (unsigned long long)active_u, idle_skip_pct, save_ms, load_ms);
        jf << "    {\"K\": " << K << ", \"vram_mib\": " << vram_mb
           << ", \"obs_400_ms\": " << obs_ms << ", \"ms_per_obs\": " << obs_ms / 400.0
           << ", \"endo_100_ms\": " << endo_ms << ", \"endo_active_units\": " << active_u
           << ", \"idle_skip_pct\": " << idle_skip_pct
           << ", \"ckpt_save_ms\": " << save_ms << ", \"ckpt_load_ms\": " << load_ms << "}"
           << (ki < 2 ? ",\n" : "\n");
    }
    jf << "  ]\n}\n";
    std::printf("Wrote %s\n", out_json.c_str());
    return 0;
}
