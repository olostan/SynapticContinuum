#pragma once

#include "so04_apparatus.hpp"
#include "so04_family_f12.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace exp0012 {

// 16 floats = 64 bytes, 16-byte aligned, matches Metal NodeState
struct alignas(16) So05NodeState {
    float a, r, m, q, v;
    float e_fast, e_slow, p_coinc, r_exc;
    float d_dend, v_vip, nu_nov, h_bore;
    float bg_b_base, r_inter, e_sens;
};

struct alignas(16) So05ArmControl {
    uint32_t iv = 0; // static_cast<uint32_t>(So02Intervention)
    int32_t  shuf_target_a = -1;
    float    shuf_drive_mag = 0.24f;
    float    shuf_cos = 1.0f;
    float    shuf_sin = 0.0f;
    float    _pad[3] = {0.0f, 0.0f, 0.0f};
};

struct alignas(16) So05ArmInput {
    int32_t  branch = -1;        // -1 = no cue, 0..5 = C0..C3, N6, N7
    uint32_t t_rel = 0;          // relative step for cue firing
    float    amp_scale = 1.0f;
    float    b_ctx_strength = 0.0f; // >0 injects into b_ctx_port
};

struct So05SampleOut {
    uint32_t a_sum_q[4];
    uint32_t b_sum_q[4];
    uint32_t bgA_sum_q;
    uint32_t bgB_sum_q;
    uint32_t a_cnt[4];
    uint32_t b_cnt[4];
    uint32_t bgA_cnt;
    uint32_t bgB_cnt;
    uint32_t nan_cnt;
    uint32_t nu_nov_sum_q;
    uint32_t nu_nov_cnt;
};

struct So05EngineStats {
    std::string device_name;
    double compile_sec = 0.0;
    double upload_sec = 0.0;
    uint32_t N = 0;
    uint64_t E = 0;
    uint32_t B = 0;
    size_t gpu_bytes_allocated = 0;
};

class So05MetalEngine {
public:
    So05MetalEngine(const So02Graph& g, const So04F12Config& cfg, uint32_t batch_size);
    So05MetalEngine(const So02Graph& g, const So04Config& cfg, uint32_t batch_size);
    ~So05MetalEngine();

    So05MetalEngine(const So05MetalEngine&) = delete;
    So05MetalEngine& operator=(const So05MetalEngine&) = delete;

    bool is_ready() const;
    const std::string& last_error() const;
    const So05EngineStats& stats() const;
    uint32_t batch_size() const;
    uint32_t num_nodes() const;
    uint64_t num_edges() const;

    void set_config(const So04F12Config& cfg);
    void set_config(const So04Config& cfg);

    // Full mutable-state upload & readback per arm (arm in [0, B))
    void upload_arm_state(uint32_t arm, const So04F12State& st);
    void upload_arm_state(uint32_t arm, const So04State& st);
    void download_arm_state(uint32_t arm, So04F12State& st) const;
    void download_arm_state(uint32_t arm, So04State& st) const;

    // Per-arm intervention controls
    void set_arm_control(uint32_t arm, So02Intervention iv, uint64_t step_rng_seed = 0,
                         int shuf_target_a = -1, float shuf_drive_mag = 0.24f);
    void reset_arm_controls();

    // Execute 1 step (optionally with per-arm cue/ctx inputs of length B)
    bool step_one(const So05ArmInput* inputs = nullptr);

    // Amortized K-step execution into MTLCommandBuffers of up to cmd_batch_size steps
    // If inputs_per_step != nullptr, it has num_steps * B entries: inputs_per_step[s * B + arm]
    bool run_steps(uint32_t num_steps, uint32_t cmd_batch_size = 128,
                   bool record_samples = false,
                   const So05ArmInput* inputs_per_step = nullptr);

    // Readback compact GPU-side summary samples (num_steps * B entries: [step * B + arm])
    void read_samples(std::vector<So05SampleOut>& out_samples, uint32_t num_steps) const;

    // Direct zero-copy pointer access to current So05NodeState / weights buffer for arm
    const So05NodeState* arm_state_ptr(uint32_t arm) const;
    const float* arm_weights_ptr(uint32_t arm) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace exp0012
