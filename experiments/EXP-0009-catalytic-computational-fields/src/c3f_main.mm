#import <Foundation/Foundation.h>

#include "c3f_metal.hpp"
#include "c3f_shared_types.h"
#include "config_loader.hpp"
#include "cpu_ref.hpp"
#include "rng.h"
#include "../tests/test_track_a.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace c3f;

namespace {

std::string get_arg(int argc, char** argv, const std::string& flag, const std::string& def = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == flag) return std::string(argv[i + 1]);
    }
    return def;
}

bool has_flag(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == flag) return true;
    }
    return false;
}

std::string find_metal_source(const std::string& exe_path) {
    std::filesystem::path p(exe_path);
    std::vector<std::filesystem::path> candidates = {
        p.parent_path().parent_path() / "src" / "kernels.metal",
        std::filesystem::path("experiments/EXP-0009-catalytic-computational-fields/src/kernels.metal"),
        std::filesystem::path("src/kernels.metal")
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c)) return c.string();
    }
    return "experiments/EXP-0009-catalytic-computational-fields/src/kernels.metal";
}

struct ProfilePoint {
    std::string stage;
    std::string workload;
    std::string backend;
    uint32_t n_cells = 0;
    uint64_t epochs = 0;
    double wall_s = 0.0;
    double epochs_per_s = 0.0;
    double encounters_per_s = 0.0;
    double mops_per_s = 0.0;
    double fuel_exhaust_rate = 0.0;
    uint64_t safety_flags = 0;
    int64_t conservation_dr = 0;
};

// Seed 1% long-loop programs into an F1 soup for mixed-divergence profiling
void inject_mixed_divergence_loops(F1State& st) {
    uint8_t loop_prog[64] = {};
    loop_prog[0] = 0x02;
    loop_prog[1] = 0x40;
    loop_prog[2] = '[';
    loop_prog[3] = '>';
    loop_prog[4] = '<';
    loop_prog[5] = ']';
    for (uint32_t i = 0; i < st.n_cells; i += 100) {
        std::memcpy(st.tapes.data() + static_cast<size_t>(i) * 64, loop_prog, 64);
    }
}

ProfilePoint bench_f1(MetalEngine& metal, const std::string& stage, const std::string& workload,
                      const std::string& backend, uint32_t n_cells, bool spatial, bool mixed_div,
                      double target_seconds, int cpu_threads) {
    uint32_t side = static_cast<uint32_t>(std::sqrt(static_cast<double>(n_cells)));
    uint32_t grid_w = side;
    uint32_t grid_h = n_cells / side;

    F1State st{};
    st.n_cells = n_cells;
    st.grid_w = grid_w;
    st.grid_h = grid_h;
    st.seed = 101;
    st.fuel = 8192;
    st.bff_heads = true;
    st.spatial_mode = spatial;
    st.randomize_orient = true;
    st.mutation_prob_u30 = (1u << 18);
    st.mut_prob_u32 = 1048576u;
    st.mig_prob_u32 = spatial ? 42949673u : 0u;
    f1_init_cubff(st, false);
    if (mixed_div) inject_mixed_divergence_loops(st);

    // Warmup 2 epochs
    if (backend == "metal") metal.run_f1_epochs(st, 2, 2);
    else { for (int i = 0; i < 2; ++i) f1_step_epoch_cpu(st, cpu_threads); }

    uint64_t start_ep = st.telem.epochs;
    uint64_t start_ops = st.telem.ops;
    uint64_t start_enc = st.telem.encounters;
    uint64_t start_fex = st.telem.fuel_exhaust;

    auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    uint32_t batch = (backend == "metal") ? (mixed_div ? 4u : 16u) : 1u;
    while (elapsed < target_seconds) {
        if (backend == "metal") metal.run_f1_epochs(st, batch, batch);
        else f1_step_epoch_cpu(st, cpu_threads);
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    uint64_t d_ep = st.telem.epochs - start_ep;
    uint64_t d_ops = st.telem.ops - start_ops;
    uint64_t d_enc = st.telem.encounters - start_enc;
    uint64_t d_fex = st.telem.fuel_exhaust - start_fex;

    ProfilePoint pt{};
    pt.stage = stage;
    pt.workload = workload;
    pt.backend = backend;
    pt.n_cells = n_cells;
    pt.epochs = d_ep;
    pt.wall_s = elapsed;
    pt.epochs_per_s = static_cast<double>(d_ep) / elapsed;
    pt.encounters_per_s = static_cast<double>(d_enc) / elapsed;
    pt.mops_per_s = (static_cast<double>(d_ops) / elapsed) * 1e-6;
    pt.fuel_exhaust_rate = d_enc > 0 ? (static_cast<double>(d_fex) / static_cast<double>(d_enc)) : 0.0;
    return pt;
}

ProfilePoint bench_f3(MetalEngine& metal, const std::string& stage, const std::string& workload,
                      const std::string& backend, uint32_t n_cells, double target_seconds, int cpu_threads) {
    uint32_t side = static_cast<uint32_t>(std::sqrt(static_cast<double>(n_cells)));
    uint32_t grid_w = side;
    uint32_t grid_h = n_cells / side;

    F3State st{};
    st.n_cells = n_cells;
    st.grid_w = grid_w;
    st.grid_h = grid_h;
    st.seed = 101;
    st.mutable_ops = true;
    st.mut_prob_u32 = 1048576u;
    f3_init(st);

    if (backend == "metal") metal.run_f3_epochs(st, 4, 4);
    else { for (int i = 0; i < 4; ++i) f3_step_epoch_cpu(st, -1, cpu_threads); }

    uint64_t start_ep = st.telem.epochs;
    uint64_t start_enc = st.telem.encounters;

    auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    uint32_t batch = (backend == "metal") ? 32u : 1u;
    while (elapsed < target_seconds) {
        if (backend == "metal") metal.run_f3_epochs(st, batch, batch);
        else f3_step_epoch_cpu(st, -1, cpu_threads);
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    uint64_t d_ep = st.telem.epochs - start_ep;
    uint64_t d_enc = st.telem.encounters - start_enc;

    ProfilePoint pt{};
    pt.stage = stage;
    pt.workload = workload;
    pt.backend = backend;
    pt.n_cells = n_cells;
    pt.epochs = d_ep;
    pt.wall_s = elapsed;
    pt.epochs_per_s = static_cast<double>(d_ep) / elapsed;
    pt.encounters_per_s = static_cast<double>(d_enc) / elapsed;
    pt.safety_flags = st.telem.safety_flags;
    pt.conservation_dr = f3_conservation_residual(st);
    return pt;
}

int run_profile_crossover(MetalEngine& metal, const std::string& out_json, double stage1_s, double stage2_s) {
    int cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    auto dev = metal.device_info();
    std::vector<ProfilePoint> pts;

    std::cout << "=== EXP-0009 WP-01 STAGED PREFLIGHT PROFILING ===\n";
    std::cout << "Device: " << dev.name << " | CPU threads: " << cpu_threads
              << " | Stage1=" << stage1_s << "s | Stage2=" << stage2_s << "s\n";

    // Stage 1: Screening across N in {16384, 65536, 131072}
    for (uint32_t n : {16384u, 65536u, 131072u}) {
        pts.push_back(bench_f1(metal, "stage1", "f1_upstream_inert", "metal", n, false, false, stage1_s, cpu_threads));
        pts.push_back(bench_f1(metal, "stage1", "f1_spatial_mixed_div", "metal", n, true, true, stage1_s, cpu_threads));
        pts.push_back(bench_f3(metal, "stage1", "f3_active", "metal", n, stage1_s, cpu_threads));
    }
    // Stage 1 evolutionary snapshot F1 (after 200 warmup epochs on N=65536)
    {
        F1State st{};
        st.n_cells = 65536; st.grid_w = 256; st.grid_h = 256;
        st.seed = 101; st.fuel = 8192; st.bff_heads = true;
        st.spatial_mode = true; st.randomize_orient = true;
        st.mut_prob_u32 = 1048576u; st.mig_prob_u32 = 42949673u;
        f1_init_cubff(st, false);
        metal.run_f1_epochs(st, 200, 16);
        uint64_t ep0 = st.telem.epochs, ops0 = st.telem.ops, enc0 = st.telem.encounters, fex0 = st.telem.fuel_exhaust;
        auto t0 = std::chrono::steady_clock::now();
        double el = 0.0;
        while (el < stage1_s) {
            metal.run_f1_epochs(st, 16, 16);
            el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        ProfilePoint pt{};
        pt.stage = "stage1"; pt.workload = "f1_evol_snapshot_200ep"; pt.backend = "metal";
        pt.n_cells = 65536; pt.epochs = st.telem.epochs - ep0; pt.wall_s = el;
        pt.epochs_per_s = static_cast<double>(pt.epochs) / el;
        pt.encounters_per_s = static_cast<double>(st.telem.encounters - enc0) / el;
        pt.mops_per_s = (static_cast<double>(st.telem.ops - ops0) / el) * 1e-6;
        pt.fuel_exhaust_rate = static_cast<double>(st.telem.fuel_exhaust - fex0) / std::max<uint64_t>(1, st.telem.encounters - enc0);
        pts.push_back(pt);
    }

    // Stage 2: Warm sustained CPU vs Metal comparison at N=65536
    pts.push_back(bench_f1(metal, "stage2_sustained", "f1_upstream_random", "metal", 65536, false, false, stage2_s, cpu_threads));
    pts.push_back(bench_f1(metal, "stage2_sustained", "f1_upstream_random", "cpu",   65536, false, false, stage2_s, cpu_threads));
    pts.push_back(bench_f1(metal, "stage2_sustained", "f1_spatial_random",  "metal", 65536, true,  false, stage2_s, cpu_threads));
    pts.push_back(bench_f1(metal, "stage2_sustained", "f1_spatial_random",  "cpu",   65536, true,  false, stage2_s, cpu_threads));
    pts.push_back(bench_f1(metal, "stage2_sustained", "f1_spatial_mixed_div", "metal", 65536, true, true, stage2_s, cpu_threads));
    pts.push_back(bench_f1(metal, "stage2_sustained", "f1_spatial_mixed_div", "cpu",   65536, true, true, stage2_s, cpu_threads));
    pts.push_back(bench_f3(metal, "stage2_sustained", "f3_active",          "metal", 65536, stage2_s, cpu_threads));
    pts.push_back(bench_f3(metal, "stage2_sustained", "f3_active",          "cpu",   65536, stage2_s, cpu_threads));

    for (const auto& pt : pts) {
        std::cout << "[" << pt.stage << "] " << std::left << std::setw(22) << pt.workload
                  << " backend=" << std::setw(5) << pt.backend
                  << " N=" << std::setw(6) << pt.n_cells
                  << " ep=" << std::setw(6) << pt.epochs
                  << " ep/s=" << std::fixed << std::setprecision(2) << pt.epochs_per_s
                  << " M_enc/s=" << std::setprecision(3) << (pt.encounters_per_s * 1e-6)
                  << " Mops/s=" << std::setprecision(2) << pt.mops_per_s
                  << " dR=" << pt.conservation_dr << "\n";
    }

    std::ofstream ofs(out_json, std::ios::trunc);
    if (!ofs) {
        std::cerr << "Failed to write profile JSON: " << out_json << "\n";
        return 1;
    }
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n"
        << "  \"device_name\": \"" << dev.name << "\",\n"
        << "  \"recommended_max_working_set_bytes\": " << dev.recommended_max_working_set_bytes << ",\n"
        << "  \"max_buffer_length\": " << dev.max_buffer_length << ",\n"
        << "  \"max_threads_per_threadgroup\": " << dev.max_threads_per_threadgroup << ",\n"
        << "  \"max_threadgroup_memory_bytes\": " << dev.max_threadgroup_memory_bytes << ",\n"
        << "  \"thread_execution_width\": " << dev.thread_execution_width << ",\n"
        << "  \"cpu_threads\": " << cpu_threads << ",\n"
        << "  \"measurements\": [\n";
    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& p = pts[i];
        ofs << "    {"
            << "\"stage\": \"" << p.stage << "\", "
            << "\"workload\": \"" << p.workload << "\", "
            << "\"backend\": \"" << p.backend << "\", "
            << "\"n_cells\": " << p.n_cells << ", "
            << "\"epochs\": " << p.epochs << ", "
            << "\"wall_s\": " << p.wall_s << ", "
            << "\"epochs_per_s\": " << p.epochs_per_s << ", "
            << "\"encounters_per_s\": " << p.encounters_per_s << ", "
            << "\"mops_per_s\": " << p.mops_per_s << ", "
            << "\"fuel_exhaust_rate\": " << p.fuel_exhaust_rate << ", "
            << "\"safety_flags\": " << p.safety_flags << ", "
            << "\"conservation_dr\": " << p.conservation_dr
            << "}" << (i + 1 < pts.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    std::cout << "Wrote preflight profile to: " << out_json << "\n";
    return 0;
}

int run_segment_mode(MetalEngine& metal, int argc, char** argv) {
    std::string substrate = get_arg(argc, argv, "--substrate", "F1");
    std::string backend = get_arg(argc, argv, "--backend", "metal");
    std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
    std::string resume_dir = get_arg(argc, argv, "--resume-dir", "");
    std::string summary_json = get_arg(argc, argv, "--summary-json", "");
    std::string intervention = get_arg(argc, argv, "--intervention", "none");

    uint32_t n_cells = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--n-cells", "65536")));
    uint64_t seed = std::stoull(get_arg(argc, argv, "--seed", "101"));
    double wall_seconds = std::stod(get_arg(argc, argv, "--wall-seconds", "10.0"));
    uint64_t max_epochs = std::stoull(get_arg(argc, argv, "--max-epochs", "0"));
    uint32_t chunk = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--chunk", "16")));
    int cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    uint32_t side = static_cast<uint32_t>(std::sqrt(static_cast<double>(n_cells)));
    auto t0 = std::chrono::steady_clock::now();

    if (substrate == "F1") {
        F1State st{};
        if (!resume_dir.empty()) {
            if (!load_f1_checkpoint(st, resume_dir)) {
                std::cerr << "Failed to load F1 checkpoint from " << resume_dir << "\n";
                return 2;
            }
        } else {
            st.n_cells = n_cells;
            st.grid_w = side;
            st.grid_h = n_cells / side;
            st.seed = seed;
            st.fuel = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--fuel", "8192")));
            st.bff_heads = (get_arg(argc, argv, "--variant", "bff_heads") == "bff_heads");
            st.spatial_mode = has_flag(argc, argv, "--spatial");
            st.randomize_orient = true;
            double mu = std::stod(get_arg(argc, argv, "--mu", "0.000244140625"));
            double pmig = std::stod(get_arg(argc, argv, "--pmig", "0.01"));
            st.mutation_prob_u30 = static_cast<uint32_t>(std::llround(mu * static_cast<double>(1ULL << 30)));
            st.mut_prob_u32 = static_cast<uint32_t>(std::llround(mu * 4294967296.0));
            st.mig_prob_u32 = static_cast<uint32_t>(std::llround(pmig * 4294967296.0));
            f1_init_cubff(st, false);
        }

        if (intervention == "mu_toggle") {
            st.mutation_prob_u30 = 0;
            st.mut_prob_u32 = 0;
        } else if (intervention == "spatial_scramble") {
            f1_spatial_scramble(st, st.seed ^ 0x5C8A3B1EULL);
        }

        uint64_t start_ep = st.epoch;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (wall_seconds > 0 && elapsed >= wall_seconds) break;
            if (max_epochs > 0 && (st.epoch - start_ep) >= max_epochs) break;
            uint32_t step = chunk;
            if (max_epochs > 0) step = static_cast<uint32_t>(std::min<uint64_t>(step, max_epochs - (st.epoch - start_ep)));
            if (backend == "metal") metal.run_f1_epochs(st, step, step);
            else { for (uint32_t s = 0; s < step; ++s) f1_step_epoch_cpu(st, cpu_threads); }
        }
        double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!ckpt_dir.empty()) save_f1_checkpoint(st, ckpt_dir);

        if (!summary_json.empty()) {
            std::ofstream ofs(summary_json, std::ios::trunc);
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"substrate\": \"F1\",\n"
                << "  \"backend\": \"" << backend << "\",\n"
                << "  \"seed\": " << st.seed << ",\n"
                << "  \"n_cells\": " << st.n_cells << ",\n"
                << "  \"start_epoch\": " << start_ep << ",\n"
                << "  \"end_epoch\": " << st.epoch << ",\n"
                << "  \"segment_wall_s\": " << total_wall << ",\n"
                << "  \"ops\": " << st.telem.ops << ",\n"
                << "  \"steps\": " << st.telem.steps << ",\n"
                << "  \"bracket_scans\": " << st.telem.bracket_scans << ",\n"
                << "  \"fuel_exhaust\": " << st.telem.fuel_exhaust << ",\n"
                << "  \"effective_edits\": " << st.telem.effective_edits << ",\n"
                << "  \"changed_tapes\": " << st.telem.changed_tapes << ",\n"
                << "  \"mutations\": " << st.telem.mutations << ",\n"
                << "  \"migrations\": " << st.telem.migrations << ",\n"
                << "  \"stop_reason\": \"administrative_deadline\"\n"
                << "}\n";
        }
        return 0;
    } else if (substrate == "F3") {
        F3State st{};
        if (!resume_dir.empty()) {
            if (!load_f3_checkpoint(st, resume_dir)) {
                std::cerr << "Failed to load F3 checkpoint from " << resume_dir << "\n";
                return 2;
            }
        } else {
            st.n_cells = n_cells;
            st.grid_w = side;
            st.grid_h = n_cells / side;
            st.seed = seed;
            st.mutable_ops = !has_flag(argc, argv, "--fixed-law");
            double mu = std::stod(get_arg(argc, argv, "--mu", "0.000244140625"));
            st.mut_prob_u32 = st.mutable_ops ? static_cast<uint32_t>(std::llround(mu * 4294967296.0)) : 0u;
            f3_init(st);
        }

        if (intervention == "act_clamp") {
            st.act_clamp = true;
            std::fill(st.act.begin(), st.act.end(), 0.0f);
        }

        uint64_t start_ep = st.epoch;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (wall_seconds > 0 && elapsed >= wall_seconds) break;
            if (max_epochs > 0 && (st.epoch - start_ep) >= max_epochs) break;
            if (st.telem.safety_flags != 0) break;
            uint32_t step = chunk;
            if (max_epochs > 0) step = static_cast<uint32_t>(std::min<uint64_t>(step, max_epochs - (st.epoch - start_ep)));
            if (backend == "metal") metal.run_f3_epochs(st, step, step);
            else { for (uint32_t s = 0; s < step; ++s) f3_step_epoch_cpu(st, -1, cpu_threads); }
        }
        double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int64_t dr = f3_conservation_residual(st);
        if (!ckpt_dir.empty()) save_f3_checkpoint(st, ckpt_dir);

        if (!summary_json.empty()) {
            std::ofstream ofs(summary_json, std::ios::trunc);
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"substrate\": \"F3\",\n"
                << "  \"backend\": \"" << backend << "\",\n"
                << "  \"seed\": " << st.seed << ",\n"
                << "  \"n_cells\": " << st.n_cells << ",\n"
                << "  \"start_epoch\": " << start_ep << ",\n"
                << "  \"end_epoch\": " << st.epoch << ",\n"
                << "  \"segment_wall_s\": " << total_wall << ",\n"
                << "  \"r_debit\": " << st.telem.r_debit << ",\n"
                << "  \"r_dissip\": " << st.telem.r_dissip << ",\n"
                << "  \"r_inflow\": " << st.telem.r_inflow << ",\n"
                << "  \"r_overflow\": " << st.telem.r_overflow << ",\n"
                << "  \"conservation_dr\": " << dr << ",\n"
                << "  \"clip_count\": " << st.telem.clip_count << ",\n"
                << "  \"clipped_delta_sum\": " << (static_cast<double>(st.telem.clipped_delta_micro) * 1e-6) << ",\n"
                << "  \"write_attempts\": " << st.telem.write_attempts << ",\n"
                << "  \"write_commits\": " << st.telem.write_commits << ",\n"
                << "  \"safety_flags\": " << st.telem.safety_flags << ",\n"
                << "  \"stop_reason\": \"" << (st.telem.safety_flags ? "invalid_numeric" : "administrative_deadline") << "\"\n"
                << "}\n";
        }
        return 0;
    }
    return 1;
}

int run_analyze_checkpoint(int argc, char** argv) {
    std::string substrate = get_arg(argc, argv, "--substrate", "F1");
    std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
    std::string out_json = get_arg(argc, argv, "--out-json", "");
    uint32_t k_sample = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--k-sample", "256")));

    if (substrate == "F1") {
        F1State st{};
        if (!load_f1_checkpoint(st, ckpt_dir)) return 2;
        uint32_t n_samp = std::min(k_sample, st.n_cells);
        uint32_t upstream_rep_count = 0;
        uint32_t causal_left = 0, causal_right = 0, causal_both = 0;
        uint64_t zero_bytes = 0;
        std::unordered_set<uint64_t> uniq_tapes;

        for (uint32_t c = 0; c < st.n_cells; ++c) {
            const uint8_t* p = st.tapes.data() + static_cast<size_t>(c) * 64;
            uniq_tapes.insert(fnv1a_64(p, 64));
            for (int b = 0; b < 64; ++b) if (p[b] == 0) zero_bytes++;
        }
        uint64_t ep_seed = cubff_seed_fn(st.seed, st.epoch);
        uint32_t side_s = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(n_samp))));
        for (uint32_t s = 0; s < n_samp; ++s) {
            uint32_t cid = 0;
            if (st.grid_w > 0 && st.grid_h > 0 && side_s * side_s == n_samp) {
                uint32_t sx = s % side_s;
                uint32_t sy = s / side_s;
                cid = ((sy * st.grid_h) / side_s) * st.grid_w + ((sx * st.grid_w) / side_s);
            } else {
                cid = static_cast<uint32_t>((static_cast<uint64_t>(s) * 2654435761ULL) % st.n_cells);
            }
            const uint8_t* p = st.tapes.data() + static_cast<size_t>(cid) * 64;
            uint32_t csr = f1_check_selfrep_upstream(p, ep_seed, cid, st.n_cells, st.bff_heads);
            if (csr >= 5) upstream_rep_count++;
            auto cr = f1_check_causal_selfrep(p, st.seed ^ (st.epoch + s), st.bff_heads);
            if (cr.left_only) causal_left++;
            if (cr.right_only) causal_right++;
            if (cr.both_orientations) causal_both++;
        }

        std::ofstream ofs(out_json, std::ios::trunc);
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"substrate\": \"F1\",\n"
            << "  \"epoch\": " << st.epoch << ",\n"
            << "  \"n_cells\": " << st.n_cells << ",\n"
            << "  \"unique_tape_hashes\": " << uniq_tapes.size() << ",\n"
            << "  \"zero_byte_fraction\": " << (static_cast<double>(zero_bytes) / (static_cast<double>(st.n_cells) * 64.0)) << ",\n"
            << "  \"k_sampled\": " << n_samp << ",\n"
            << "  \"upstream_checkselfrep_ge5\": " << upstream_rep_count << ",\n"
            << "  \"causal_left_only\": " << causal_left << ",\n"
            << "  \"causal_right_only\": " << causal_right << ",\n"
            << "  \"causal_both\": " << causal_both << "\n"
            << "}\n";
        return 0;
    } else if (substrate == "F3") {
        F3State st{};
        if (!load_f3_checkpoint(st, ckpt_dir)) return 2;
        auto probe = f3_run_functional_probes(st, k_sample, 9001);
        std::ofstream ofs(out_json, std::ios::trunc);
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"substrate\": \"F3\",\n"
            << "  \"epoch\": " << st.epoch << ",\n"
            << "  \"n_cells\": " << st.n_cells << ",\n"
            << "  \"conservation_dr\": " << f3_conservation_residual(st) << ",\n"
            << "  \"probe_n_sampled\": " << probe.n_sampled << ",\n"
            << "  \"probe_mean_l2_delta\": " << probe.mean_l2_delta << ",\n"
            << "  \"probe_std_l2_delta\": " << probe.std_l2_delta << ",\n"
            << "  \"probe_unique_fingerprint_ratio\": " << probe.unique_fingerprint_ratio << ",\n"
            << "  \"probe_mean_output_norm\": " << probe.mean_output_norm << ",\n"
            << "  \"probe_clip_fraction\": " << probe.clip_fraction << "\n"
            << "}\n";
        return 0;
    }
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode = get_arg(argc, argv, "--mode", "track_a");
        std::string config_path = get_arg(argc, argv, "--config",
            "experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml");

        if (mode == "analyze_checkpoint") {
            return run_analyze_checkpoint(argc, argv);
        }

        MetalEngine metal;
        std::string err;
        std::string metal_src = find_metal_source(argv[0]);
        if (!metal.initialize(metal_src, err)) {
            std::cerr << "Metal initialization failed: " << err << "\n";
            return 1;
        }

        if (mode == "a7_child_verify") {
            std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
            std::string substrate = get_arg(argc, argv, "--substrate", "F1");
            uint64_t steps = std::stoull(get_arg(argc, argv, "--steps", "10"));
            return run_a7_child_verify(metal, ckpt_dir, substrate, steps);
        }

        ManifestConfig cfg{};
        try {
            cfg = load_manifest_yaml(config_path);
        } catch (const std::exception& ex) {
            std::cerr << "Config error: " << ex.what() << "\n";
            return 1;
        }

        if (mode == "track_a") {
            std::string out_json = get_arg(argc, argv, "--out-json",
                "experiments/EXP-0009-catalytic-computational-fields/track_a_report.json");
            bool ok = run_track_a_suite(metal, cfg, argv[0], out_json);
            return ok ? 0 : 1;
        } else if (mode == "profile_crossover") {
            std::string out_json = get_arg(argc, argv, "--out-json",
                "experiments/EXP-0009-catalytic-computational-fields/preflight_profile.json");
            double s1 = std::stod(get_arg(argc, argv, "--stage1-seconds", "3.0"));
            double s2 = std::stod(get_arg(argc, argv, "--stage2-seconds", "60.0"));
            return run_profile_crossover(metal, out_json, s1, s2);
        } else if (mode == "run_segment") {
            return run_segment_mode(metal, argc, argv);
        }

        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
}
