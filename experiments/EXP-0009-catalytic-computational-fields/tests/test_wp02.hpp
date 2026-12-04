#pragma once

#include <string>
#include "../src/c3f_metal.hpp"
#include "../src/config_loader.hpp"

namespace c3f {

// Run full WP-02 Track A verification suite (W0-W4); returns true iff 100% pass.
bool run_track_a_wp02_suite(MetalEngine& metal,
                            const ManifestConfig& cfg,
                            const std::string& self_exe_path,
                            const std::string& report_json_path);

// Child helper for fresh OS-process restart verification in W4
int run_wp02_child_verify(MetalEngine& metal, const std::string& ckpt_dir, uint64_t ticks);

} // namespace c3f
