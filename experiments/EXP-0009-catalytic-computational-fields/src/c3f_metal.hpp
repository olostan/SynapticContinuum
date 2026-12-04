#pragma once

#include <cstdint>
#include <string>

#include "cpu_ref.hpp"
#include "wp02_field.hpp"

namespace c3f {

struct MetalDeviceInfo {
    std::string name;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_buffer_length = 0;
    uint32_t max_threads_per_threadgroup = 0;
    uint32_t max_threadgroup_memory_bytes = 0;
    uint32_t thread_execution_width = 0;
    bool unified_memory = false;
    bool initialized = false;
};

class MetalEngine {
public:
    MetalEngine();
    ~MetalEngine();

    MetalEngine(const MetalEngine&) = delete;
    MetalEngine& operator=(const MetalEngine&) = delete;

    // Compile kernels.metal at runtime with MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise
    bool initialize(const std::string& metal_source_path, std::string& err_out);
    MetalDeviceInfo device_info() const;
    uint64_t current_allocated_bytes() const;

    // Step F1 state by num_epochs on Metal GPU (chunked into command buffers with double-buffered counters)
    void run_f1_epochs(F1State& st, uint64_t num_epochs, uint32_t epochs_per_cmdbuf = 16, uint32_t tg_size = 256);

    // Step F3 state by num_epochs on Metal GPU (fixed_phase >= 0 overrides Philox phase permutation for fixtures)
    void run_f3_epochs(F3State& st, uint64_t num_epochs, uint32_t epochs_per_cmdbuf = 16, int fixed_phase = -1, uint32_t tg_size = 256);

    // Step WP-02 activity-dependent field + Touch/Withdrawal world by num_world_ticks on Metal GPU
    void run_wp02_world_ticks(Wp02State& st, uint64_t num_world_ticks, uint32_t tg_size = 256);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace c3f
