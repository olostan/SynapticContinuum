#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace exp0012 {

struct MetalBenchResult {
    bool available = false;
    bool command_ok = false;
    bool output_finite_ok = false;
    std::string device_name;
    uint64_t recommended_max_working_set = 0;
    double wall_sec = 0.0;
    double steps_per_sec = 0.0;
    double m_node_steps_per_sec = 0.0;
    double m_edge_ops_per_sec = 0.0;
    double max_abs_diff_vs_cpu = -1.0;
    uint64_t output_checksum = 0;
    std::string error;
};

MetalBenchResult run_metal_2d_bench(uint32_t W, uint32_t H, uint32_t steps, bool check_parity);

MetalBenchResult run_metal_csr_bench(uint32_t N, const uint64_t* row_ptr, const uint32_t* src,
                                     uint64_t E, uint32_t steps, bool check_parity);

} // namespace exp0012
