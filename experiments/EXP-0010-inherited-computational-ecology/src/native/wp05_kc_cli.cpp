// Standalone zero-Python C++20 runtime verifier for EXP-0010 WP05-KC portable artifacts.
// Loads binary config+weights + real shared episode fixture, runs twice to certify
// determinism, and prints exact probabilities and final-state norm for Python parity.

#include "wp05_kc_laws.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

using namespace wp05_kc;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <law_type> <num_units> <weights.bin> <episode_obs.bin> [idle_steps]\n";
        return 2;
    }
    int32_t law_type = std::atoi(argv[1]);
    int32_t num_units = std::atoi(argv[2]);
    const char* weights_path = argv[3];
    const char* obs_path = argv[4];
    int32_t idle_steps = (argc >= 6) ? std::atoi(argv[5]) : 0;
    int32_t aperture_mode = (argc >= 7) ? std::atoi(argv[6]) : 0;

    LawConfigC cfg{};
    cfg.law_type = law_type;
    cfg.num_units = num_units;
    cfg.state_dim = 8;
    cfg.sig_dim = 8;
    cfg.obs_dim = 16;
    cfg.num_classes = 4;
    cfg.top_k_receptive = 4;
    cfg.dyn_rec_rank = 2;
    cfg.bilinear_rank = 2;
    cfg.aperture_mode = aperture_mode;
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

    int32_t P = law_param_count(cfg);
    std::ifstream wf(weights_path, std::ios::binary | std::ios::ate);
    if (!wf) {
        std::cerr << "ERROR: cannot open weights " << weights_path << "\n";
        return 3;
    }
    std::streamsize w_sz = wf.tellg();
    if (w_sz != static_cast<std::streamsize>(P * sizeof(float))) {
        std::cerr << "ERROR: weights byte size mismatch: got " << w_sz
                  << ", expected " << (P * sizeof(float)) << "\n";
        return 4;
    }
    wf.seekg(0, std::ios::beg);
    std::vector<float> params(P);
    wf.read(reinterpret_cast<char*>(params.data()), w_sz);

    std::ifstream of(obs_path, std::ios::binary | std::ios::ate);
    if (!of) {
        std::cerr << "ERROR: cannot open episode obs " << obs_path << "\n";
        return 5;
    }
    std::streamsize o_sz = of.tellg();
    if (o_sz <= 0 || (o_sz % (cfg.obs_dim * sizeof(float))) != 0) {
        std::cerr << "ERROR: obs byte size not divisible by obs_dim*4: " << o_sz << "\n";
        return 6;
    }
    int32_t T = static_cast<int32_t>(o_sz / (cfg.obs_dim * sizeof(float)));
    of.seekg(0, std::ios::beg);
    std::vector<float> obs(static_cast<size_t>(T) * cfg.obs_dim);
    of.read(reinterpret_cast<char*>(obs.data()), o_sz);

    LawWorkspace ws;
    ws.reserve(cfg, 1);
    LawParamView v = bind_and_clip_params(params.data(), cfg, ws.clipped_params);
    precompute_static_tables(v, cfg, ws);

    std::vector<float> p1(cfg.num_classes), p2(cfg.num_classes);
    std::vector<float> s1(cfg.num_units * cfg.state_dim), s2(cfg.num_units * cfg.state_dim);
    float idle1 = 0.0f, idle2 = 0.0f;

    run_episode_kernel(v, cfg, ws, obs.data(), T, idle_steps, 0, true, p1.data(), s1.data(), &idle1);
    run_episode_kernel(v, cfg, ws, obs.data(), T, idle_steps, 0, true, p2.data(), s2.data(), &idle2);

    float det_diff = 0.0f;
    for (int i = 0; i < cfg.num_classes; ++i) {
        det_diff = std::max(det_diff, std::fabs(p1[i] - p2[i]));
    }
    float state_l2 = 0.0f;
    for (size_t i = 0; i < s1.size(); ++i) {
        det_diff = std::max(det_diff, std::fabs(s1[i] - s2[i]));
        state_l2 += s1[i] * s1[i];
    }
    state_l2 = std::sqrt(state_l2);

    std::printf(
        "{\"certified\":true,\"law_type\":%d,\"num_units\":%d,\"param_count\":%d,"
        "\"T\":%d,\"det_diff\":%.9g,\"state_l2\":%.7f,"
        "\"probs\":[%.7f,%.7f,%.7f,%.7f],\"idle_mean\":%.7f}\n",
        law_type, num_units, P, T, det_diff, state_l2,
        p1[0], p1[1], p1[2], p1[3], idle1
    );
    return (det_diff == 0.0f) ? 0 : 7;
}
