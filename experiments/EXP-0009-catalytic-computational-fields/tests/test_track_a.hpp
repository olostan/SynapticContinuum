#pragma once

#include <string>
#include "../src/c3f_metal.hpp"
#include "../src/config_loader.hpp"

namespace c3f {

// Run full Track A (A1-A7) verification suite; returns true iff 100% pass.
// Writes detailed JSON report to report_json_path if non-empty.
bool run_track_a_suite(MetalEngine& metal,
                       const ManifestConfig& cfg,
                       const std::string& self_exe_path,
                       const std::string& report_json_path);

// Child helper for fresh OS-process restart verification in A7
int run_a7_child_verify(MetalEngine& metal, const std::string& ckpt_dir, const std::string& substrate, uint64_t steps);

} // namespace c3f
