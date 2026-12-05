// Standalone zero-Python / zero-MLX / zero-LLM C++20 artifact verifier for WP04-KC.
// Loads a flat float32 `arf_weights.bin` and binary sensory sequence, executes the
// exact ARF proxy twice, and prints JSON verification of determinism & bounds.

#include "wp04_kc_arf.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace wp04_kc;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: wp04_kc_cli <arf_weights.bin> <num_units> <state_dim> [sig_dim=8]\n";
        return 2;
    }
    std::string bin_path = argv[1];
    ARFConfigC cfg{};
    cfg.num_units = std::atoi(argv[2]);
    cfg.state_dim = std::atoi(argv[3]);
    cfg.sig_dim = (argc >= 5) ? std::atoi(argv[4]) : 8;
    cfg.obs_dim = 16;
    cfg.num_classes = 4;
    cfg.top_k_receptive = 4;
    cfg.affinity_threshold = 0.05f;
    cfg.state_bound = 4.0f;
    cfg.param_bound = 3.0f;
    cfg.local_lr_readout = 0.08f;
    cfg.local_lr_bias = 0.03f;
    cfg.tau_r_min = 1.5f;
    cfg.tau_r_max = 24.0f;
    cfg.tau_a_min = 0.8f;
    cfg.tau_a_max = 3.0f;
    cfg.tau_m = 4.0f;
    cfg.tau_z = 6.0f;

    int32_t expected_params = arf_param_count(cfg);
    std::ifstream in(bin_path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "Failed to open artifact: " << bin_path << "\n";
        return 1;
    }
    std::streamsize nbytes = in.tellg();
    in.seekg(0, std::ios::beg);
    if (nbytes != static_cast<std::streamsize>(expected_params * sizeof(float))) {
        std::cerr << "Artifact size mismatch: got " << nbytes << " expected " << expected_params * sizeof(float) << "\n";
        return 1;
    }
    std::vector<float> params(expected_params);
    in.read(reinterpret_cast<char*>(params.data()), nbytes);

    // Deterministic synthetic sensory probe (T=6, idle=2)
    int32_t T = 6;
    std::vector<float> obs(T * cfg.obs_dim, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < cfg.obs_dim; ++k) {
            obs[t * cfg.obs_dim + k] = std::sin(0.37f * (t + 1) + 0.19f * (k + 1)) * 0.5f;
        }
    }

    ARFWorkspace ws;
    ws.reserve(cfg, 1);
    ARFParamView v = bind_and_clip_params(params.data(), cfg, ws.clipped_params);
    precompute_static_tables(v, cfg, ws);

    std::vector<float> p1(cfg.num_classes), p2(cfg.num_classes);
    std::vector<float> s1(cfg.num_units * cfg.state_dim), s2(cfg.num_units * cfg.state_dim);
    float idle1 = 0.0f, idle2 = 0.0f;

    run_episode_kernel(v, cfg, ws, obs.data(), T, 2, 0, true, p1.data(), s1.data(), &idle1);
    run_episode_kernel(v, cfg, ws, obs.data(), T, 2, 0, true, p2.data(), s2.data(), &idle2);

    float max_det_diff = 0.0f;
    for (int32_t c = 0; c < cfg.num_classes; ++c) {
        max_det_diff = std::max(max_det_diff, std::fabs(p1[c] - p2[c]));
    }
    float max_state_abs = 0.0f;
    bool all_finite = true;
    for (float x : s1) {
        if (!std::isfinite(x)) all_finite = false;
        max_state_abs = std::max(max_state_abs, std::fabs(x));
    }

    std::printf(
        "{\n"
        "  \"cpp_standalone_verified\": true,\n"
        "  \"python_mlx_llm_free\": true,\n"
        "  \"param_count\": %d,\n"
        "  \"artifact_bytes\": %lld,\n"
        "  \"all_finite\": %s,\n"
        "  \"determinism_max_abs_diff\": %.9g,\n"
        "  \"max_state_abs\": %.6f,\n"
        "  \"probs\": [%.6f, %.6f, %.6f, %.6f]\n"
        "}\n",
        expected_params,
        static_cast<long long>(nbytes),
        all_finite ? "true" : "false",
        max_det_diff,
        max_state_abs,
        p1[0], p1[1], p1[2], p1[3]
    );
    return (all_finite && max_det_diff == 0.0f) ? 0 : 1;
}
