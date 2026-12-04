#if !__has_feature(objc_arc)
#error "c3f_main.mm MUST be compiled with -fobjc-arc!"
#endif

#import <Foundation/Foundation.h>

#include "c3f_metal.hpp"
#include "c3f_shared_types.h"
#include "config_loader.hpp"
#include "cpu_ref.hpp"
#include "rng.h"
#include "sha256.hpp"
#include "wp02_field.hpp"
#include "../tests/test_track_a.hpp"
#include "../tests/test_wp02.hpp"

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

std::string hash_file_sha256(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return Sha256::hash_string_hex(oss.str());
}

int run_segment_mode(MetalEngine& metal, const ManifestConfig& cfg, const std::string& msl_sha, int argc, char** argv) {
    std::string substrate = get_arg(argc, argv, "--substrate", "");
    std::string backend = get_arg(argc, argv, "--backend", "");
    std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
    std::string resume_dir = get_arg(argc, argv, "--resume-dir", "");
    std::string summary_json = get_arg(argc, argv, "--summary-json", "");
    std::string ts_jsonl = get_arg(argc, argv, "--timeseries-jsonl", "");
    std::string intervention = get_arg(argc, argv, "--intervention", "none");

    if (substrate != "F1" && substrate != "F3" && substrate != "WP02") {
        std::cerr << "Invalid --substrate (must be F1, F3, or WP02): " << substrate << "\n";
        return 10;
    }
    if (backend != "metal" && backend != "cpu") {
        std::cerr << "Invalid --backend (must be metal or cpu): " << backend << "\n";
        return 10;
    }
    if (intervention != "none" && intervention != "sham" && intervention != "mu_toggle" &&
        intervention != "spatial_scramble" && intervention != "act_clamp" &&
        intervention != "reset_act" && intervention != "damage_random_10pct" &&
        intervention != "lesion_corridor" && intervention != "freeze_plast" &&
        intervention != "sever_mod" && intervention != "sever_a_to_m" &&
        intervention != "sever_m_to_a" && intervention != "clamp_m") {
        std::cerr << "Invalid --intervention whitelist value: " << intervention << "\n";
        return 10;
    }

    uint32_t n_cells = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--n-cells", "65536")));
    uint64_t seed = std::stoull(get_arg(argc, argv, "--seed", "101"));
    double wall_seconds = std::stod(get_arg(argc, argv, "--wall-seconds", "10.0"));
    uint64_t max_epochs = std::stoull(get_arg(argc, argv, "--max-epochs", "0"));
    uint32_t chunk = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--chunk", "16")));
    uint64_t agg_interval = std::stoull(get_arg(argc, argv, "--agg-interval-epochs", "5000"));
    uint64_t causal_interval = std::stoull(get_arg(argc, argv, "--causal-interval-epochs", "25000"));
    uint32_t probe_k = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--probe-k", "64")));
    int cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    uint32_t side = static_cast<uint32_t>(std::sqrt(static_cast<double>(n_cells)));
    if (n_cells == 0 || side * side != n_cells || (side & 1u) != 0) {
        std::cerr << "Invalid --n-cells (must be positive even-sided square): " << n_cells << "\n";
        return 10;
    }

    CkptProvenance prov{};
    prov.law_config_sha256 = cfg.config_sha256;
    prov.binary_msl_sha256 = msl_sha;
    prov.backend_tag = backend;

    std::ofstream ts_ofs;
    if (!ts_jsonl.empty()) {
        std::filesystem::create_directories(std::filesystem::path(ts_jsonl).parent_path());
        ts_ofs.open(ts_jsonl, std::ios::app);
        if (!ts_ofs) {
            std::cerr << "Failed to open timeseries file: " << ts_jsonl << "\n";
            return 11;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string start_ckpt_sha;

    if (substrate == "F1") {
        F1State st{};
        std::string variant = get_arg(argc, argv, "--variant", "bff_heads");
        bool spatial = has_flag(argc, argv, "--spatial");
        double mu = std::stod(get_arg(argc, argv, "--mu", "0.000244140625"));
        double pmig = std::stod(get_arg(argc, argv, "--pmig", "0.01"));
        if (mu < 0.0 || mu > 1.0 || pmig < 0.0 || pmig > 1.0) {
            std::cerr << "Out-of-range --mu or --pmig\n";
            return 10;
        }

        if (!resume_dir.empty()) {
            CkptExpected exp{};
            exp.check_shape = true; exp.n_cells = n_cells; exp.grid_w = side; exp.grid_h = side;
            exp.check_seed = true; exp.seed = seed;
            exp.check_law_sha = true; exp.law_config_sha256 = cfg.config_sha256;
            exp.allowed_intervention = intervention;
            std::string lerr;
            if (!load_f1_checkpoint(st, resume_dir, exp, &lerr, &start_ckpt_sha)) {
                std::cerr << "Failed to load F1 checkpoint from " << resume_dir << ": " << lerr << "\n";
                return 12;
            }
        } else {
            st.n_cells = n_cells;
            st.grid_w = side;
            st.grid_h = side;
            st.seed = seed;
            st.fuel = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--fuel", "8192")));
            st.bff_heads = (variant == "bff_heads");
            st.spatial_mode = spatial;
            st.randomize_orient = true;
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
        F1Telemetry start_t = st.telem;
        uint64_t next_agg = (agg_interval > 0) ? ((st.epoch / agg_interval + 1) * agg_interval) : UINT64_MAX;
        uint64_t next_causal = (causal_interval > 0) ? ((st.epoch / causal_interval + 1) * causal_interval) : UINT64_MAX;

        // Always log initial epoch=0 snapshot when starting fresh
        if (ts_ofs.is_open() && start_ep == 0) {
            ts_ofs << f1_longitudinal_snapshot_json(st, 0.0, true, probe_k) << "\n";
            ts_ofs.flush();
        }

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (wall_seconds > 0 && elapsed >= wall_seconds) break;
            if (max_epochs > 0 && (st.epoch - start_ep) >= max_epochs) break;
            uint32_t step = chunk;
            if (max_epochs > 0) step = static_cast<uint32_t>(std::min<uint64_t>(step, max_epochs - (st.epoch - start_ep)));
            if (backend == "metal") metal.run_f1_epochs(st, step, step);
            else { for (uint32_t s = 0; s < step; ++s) f1_step_epoch_cpu(st, cpu_threads); }

            if (ts_ofs.is_open() && st.epoch >= next_agg) {
                bool do_c = (st.epoch >= next_causal);
                double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ts_ofs << f1_longitudinal_snapshot_json(st, w, do_c, probe_k) << "\n";
                ts_ofs.flush();
                while (next_agg <= st.epoch) next_agg += agg_interval;
                if (do_c) { while (next_causal <= st.epoch) next_causal += causal_interval; }
            }
        }
        double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ts_ofs.is_open()) {
            ts_ofs << f1_longitudinal_snapshot_json(st, total_wall, true, probe_k) << "\n";
            ts_ofs.flush();
        }

        std::string end_ckpt_sha;
        if (!ckpt_dir.empty()) {
            if (!save_f1_checkpoint(st, ckpt_dir, prov, &end_ckpt_sha)) {
                std::cerr << "FATAL: save_f1_checkpoint failed (fail-closed) for " << ckpt_dir << "\n";
                return 13;
            }
        }

        if (!summary_json.empty()) {
            std::ofstream ofs(summary_json, std::ios::trunc);
            if (!ofs) return 14;
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"substrate\": \"F1\",\n"
                << "  \"backend\": \"" << backend << "\",\n"
                << "  \"seed\": " << st.seed << ",\n"
                << "  \"n_cells\": " << st.n_cells << ",\n"
                << "  \"intervention\": \"" << intervention << "\",\n"
                << "  \"start_epoch\": " << start_ep << ",\n"
                << "  \"end_epoch\": " << st.epoch << ",\n"
                << "  \"delta_epochs\": " << (st.epoch - start_ep) << ",\n"
                << "  \"segment_wall_s\": " << total_wall << ",\n"
                << "  \"start_ckpt_sha256\": \"" << start_ckpt_sha << "\",\n"
                << "  \"end_ckpt_sha256\": \"" << end_ckpt_sha << "\",\n"
                << "  \"law_config_sha256\": \"" << cfg.config_sha256 << "\",\n"
                << "  \"ops\": " << st.telem.ops << ",\n"
                << "  \"delta_ops\": " << (st.telem.ops - start_t.ops) << ",\n"
                << "  \"steps\": " << st.telem.steps << ",\n"
                << "  \"bracket_scans\": " << st.telem.bracket_scans << ",\n"
                << "  \"fuel_exhaust\": " << st.telem.fuel_exhaust << ",\n"
                << "  \"effective_edits\": " << st.telem.effective_edits << ",\n"
                << "  \"delta_effective_edits\": " << (st.telem.effective_edits - start_t.effective_edits) << ",\n"
                << "  \"changed_tapes\": " << st.telem.changed_tapes << ",\n"
                << "  \"mutations\": " << st.telem.mutations << ",\n"
                << "  \"delta_mutations\": " << (st.telem.mutations - start_t.mutations) << ",\n"
                << "  \"migrations\": " << st.telem.migrations << ",\n"
                << "  \"stop_reason\": \"administrative_deadline\"\n"
                << "}\n";
            if (!ofs) return 14;
        }
        return 0;
    } else if (substrate == "F3") {
        F3State st{};
        bool fixed_law = has_flag(argc, argv, "--fixed-law");
        double mu = std::stod(get_arg(argc, argv, "--mu", "0.000244140625"));
        if (mu < 0.0 || mu > 1.0) {
            std::cerr << "Out-of-range --mu\n";
            return 10;
        }

        if (!resume_dir.empty()) {
            CkptExpected exp{};
            exp.check_shape = true; exp.n_cells = n_cells; exp.grid_w = side; exp.grid_h = side;
            exp.check_seed = true; exp.seed = seed;
            exp.check_law_sha = true; exp.law_config_sha256 = cfg.config_sha256;
            exp.allowed_intervention = intervention;
            std::string lerr;
            if (!load_f3_checkpoint(st, resume_dir, exp, &lerr, &start_ckpt_sha)) {
                std::cerr << "Failed to load F3 checkpoint from " << resume_dir << ": " << lerr << "\n";
                return 12;
            }
            if (f3_conservation_residual(st) != 0 || st.telem.safety_flags != 0) {
                std::cerr << "Refusing to resume invalid F3 checkpoint (dR=" << f3_conservation_residual(st)
                          << ", safety=" << st.telem.safety_flags << ")\n";
                return 15;
            }
        } else {
            st.n_cells = n_cells;
            st.grid_w = side;
            st.grid_h = side;
            st.seed = seed;
            st.mutable_ops = !fixed_law;
            st.mut_prob_u32 = st.mutable_ops ? static_cast<uint32_t>(std::llround(mu * 4294967296.0)) : 0u;
            f3_init(st);
        }

        std::string interv_label = intervention;
        if (intervention == "act_clamp") {
            st.act_clamp = true;
            std::fill(st.act.begin(), st.act.end(), 0.0f);
            interv_label = "persistent_between_encounter_act_clamp";
        }

        uint64_t start_ep = st.epoch;
        F3Telemetry start_t = st.telem;
        uint64_t next_agg = (agg_interval > 0) ? ((st.epoch / agg_interval + 1) * agg_interval) : UINT64_MAX;
        uint64_t next_causal = (causal_interval > 0) ? ((st.epoch / causal_interval + 1) * causal_interval) : UINT64_MAX;

        if (ts_ofs.is_open() && start_ep == 0) {
            ts_ofs << f3_longitudinal_snapshot_json(st, 0.0, true, probe_k) << "\n";
            ts_ofs.flush();
        }

        bool numeric_invalid = false;
        int64_t last_dr = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (wall_seconds > 0 && elapsed >= wall_seconds) break;
            if (max_epochs > 0 && (st.epoch - start_ep) >= max_epochs) break;
            uint32_t step = chunk;
            if (max_epochs > 0) step = static_cast<uint32_t>(std::min<uint64_t>(step, max_epochs - (st.epoch - start_ep)));
            if (backend == "metal") metal.run_f3_epochs(st, step, step);
            else { for (uint32_t s = 0; s < step; ++s) f3_step_epoch_cpu(st, -1, cpu_threads); }

            // Per-chunk independent conservation & safety check!
            last_dr = f3_conservation_residual(st);
            if (last_dr != 0 || st.telem.safety_flags != 0) {
                numeric_invalid = true;
                break;
            }

            if (ts_ofs.is_open() && st.epoch >= next_agg) {
                bool do_p = (st.epoch >= next_causal);
                double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ts_ofs << f3_longitudinal_snapshot_json(st, w, do_p, probe_k) << "\n";
                ts_ofs.flush();
                while (next_agg <= st.epoch) next_agg += agg_interval;
                if (do_p) { while (next_causal <= st.epoch) next_causal += causal_interval; }
            }
        }
        double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ts_ofs.is_open() && !numeric_invalid) {
            ts_ofs << f3_longitudinal_snapshot_json(st, total_wall, true, probe_k) << "\n";
            ts_ofs.flush();
        }

        std::string end_ckpt_sha;
        // Never publish an invalid checkpoint!
        if (!ckpt_dir.empty() && !numeric_invalid) {
            if (!save_f3_checkpoint(st, ckpt_dir, prov, &end_ckpt_sha)) {
                std::cerr << "FATAL: save_f3_checkpoint failed (fail-closed) for " << ckpt_dir << "\n";
                return 13;
            }
        }

        if (!summary_json.empty()) {
            std::ofstream ofs(summary_json, std::ios::trunc);
            if (!ofs) return 14;
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"substrate\": \"F3\",\n"
                << "  \"backend\": \"" << backend << "\",\n"
                << "  \"seed\": " << st.seed << ",\n"
                << "  \"n_cells\": " << st.n_cells << ",\n"
                << "  \"intervention\": \"" << interv_label << "\",\n"
                << "  \"start_epoch\": " << start_ep << ",\n"
                << "  \"end_epoch\": " << st.epoch << ",\n"
                << "  \"delta_epochs\": " << (st.epoch - start_ep) << ",\n"
                << "  \"segment_wall_s\": " << total_wall << ",\n"
                << "  \"start_ckpt_sha256\": \"" << start_ckpt_sha << "\",\n"
                << "  \"end_ckpt_sha256\": \"" << end_ckpt_sha << "\",\n"
                << "  \"law_config_sha256\": \"" << cfg.config_sha256 << "\",\n"
                << "  \"r_debit\": " << st.telem.r_debit << ",\n"
                << "  \"r_dissip\": " << st.telem.r_dissip << ",\n"
                << "  \"r_inflow\": " << st.telem.r_inflow << ",\n"
                << "  \"r_overflow\": " << st.telem.r_overflow << ",\n"
                << "  \"conservation_dr\": " << last_dr << ",\n"
                << "  \"clip_count\": " << st.telem.clip_count << ",\n"
                << "  \"clipped_delta_sum\": " << (static_cast<double>(st.telem.clipped_delta_micro) * 1e-6) << ",\n"
                << "  \"write_attempts\": " << st.telem.write_attempts << ",\n"
                << "  \"write_commits\": " << st.telem.write_commits << ",\n"
                << "  \"delta_write_commits\": " << (st.telem.write_commits - start_t.write_commits) << ",\n"
                << "  \"effective_slot_edits\": " << st.telem.effective_slot_edits << ",\n"
                << "  \"delta_effective_slot_edits\": " << (st.telem.effective_slot_edits - start_t.effective_slot_edits) << ",\n"
                << "  \"destructive_writes\": " << st.telem.destructive_writes << ",\n"
                << "  \"constructive_writes\": " << st.telem.constructive_writes << ",\n"
                << "  \"safety_flags\": " << st.telem.safety_flags << ",\n"
                << "  \"stop_reason\": \"" << (numeric_invalid ? "invalid_numeric" : "administrative_deadline") << "\"\n"
                << "}\n";
            if (!ofs) return 14;
        }
        return numeric_invalid ? 15 : 0;
    } else if (substrate == "WP02") {
        Wp02State st{};
        std::string law_s = get_arg(argc, argv, "--law", "R2");
        Wp02Law law = LAW_R2_PLAST;
        if (law_s == "R0") law = LAW_R0_ORIG_F3;
        else if (law_s == "R1") law = LAW_R1_FROZEN;
        else if (law_s == "R2") law = LAW_R2_PLAST;
        else if (law_s == "R3") law = LAW_R3_STRUCT;
        else if (law_s == "R3_YOKED") law = LAW_R3_YOKED;
        else { std::cerr << "Invalid --law: " << law_s << "\n"; return 10; }

        std::string wm_s = get_arg(argc, argv, "--world-mode", "normal");
        TouchWorldMode wm = TW_NORMAL;
        if (wm_s == "yoked") wm = TW_YOKED_OUTCOME;
        else if (wm_s == "no_act") wm = TW_DISCONNECTED_ACTUATOR;
        else if (wm_s == "no_sens") wm = TW_DISCONNECTED_SENSOR;

        uint32_t ab_flags = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--ablation-flags", "0")));
        uint64_t world_seed = std::stoull(get_arg(argc, argv, "--world-seed", std::to_string(seed + 2000)));
        double r3_mut_prob = std::stod(get_arg(argc, argv, "--r3-mut-prob", "0.000003814697265625")); // 1/262144 default
        if (r3_mut_prob < 0.0 || r3_mut_prob > 1.0) {
            std::cerr << "Out-of-range --r3-mut-prob: " << r3_mut_prob << "\n";
            return 10;
        }
        uint32_t r3_mut_u32 = static_cast<uint32_t>(std::min<double>(std::llround(r3_mut_prob * 4294967296.0), 4294967295.0));

        if (!resume_dir.empty()) {
            Wp02CkptExpected exp{};
            exp.base.check_shape = true; exp.base.n_cells = n_cells; exp.base.grid_w = side; exp.base.grid_h = side;
            exp.base.check_seed = true; exp.base.seed = seed;
            exp.base.check_law_sha = true; exp.base.law_config_sha256 = cfg.config_sha256;
            exp.check_binary_sha = true; exp.binary_msl_sha256 = msl_sha;
            exp.check_law = true; exp.law = law;
            exp.check_world_mode = true; exp.world_mode = wm;
            exp.check_world_seed = true; exp.world_seed = world_seed;
            exp.check_r3_mut = true; exp.r3_base_mut_u32 = r3_mut_u32;
            if (intervention == "none" || intervention == "sham") {
                exp.check_ablation_flags = true; exp.ablation_flags = ab_flags;
            }
            std::string lerr;
            if (!load_wp02_checkpoint(st, resume_dir, exp, &lerr, &start_ckpt_sha)) {
                std::cerr << "Failed to load WP02 checkpoint from " << resume_dir << ": " << lerr << "\n";
                return 12;
            }
            if (wp02_conservation_residual(st) != 0 || st.f3.telem.safety_flags != 0) return 15;
        } else {
            wp02_init(st, side, side, seed, world_seed, law, wm, ab_flags, r3_mut_u32);
        }

        if (intervention != "none" && intervention != "sham") {
            wp02_apply_perturbation(st, intervention, st.f3.seed ^ 0x7F4A7C15ULL);
        }

        // Initialize window baseline from actual starting checkpoint (prevents mislabeling cumulative history as first window!)
        Wp02WindowPrev win_prev{};
        wp02_init_window_prev(win_prev, st);

        const uint64_t fixed_probe_seed = st.world.world_seed ^ 0x55AA55AAULL;
        MetalEngine* probe_metal = (backend == "metal") ? &metal : nullptr;
        double live_sim_wall_s = 0.0;
        double observer_wall_s = 0.0;
        double checkpoint_wall_s = 0.0;

        uint64_t start_ep = st.f3.epoch;
        uint64_t start_wt = st.world.tick;
        uint64_t next_agg = (agg_interval > 0) ? ((st.f3.epoch / agg_interval + 1) * agg_interval) : UINT64_MAX;
        uint64_t next_causal = (causal_interval > 0) ? ((st.f3.epoch / causal_interval + 1) * causal_interval) : UINT64_MAX;

        if (ts_ofs.is_open() && (start_ep == 0 || (intervention != "none" && intervention != "sham"))) {
            auto tp0 = std::chrono::steady_clock::now();
            auto fe0 = wp02_run_frozen_eval_probe(st, fixed_probe_seed, 120, probe_metal, true, std::min(4, cpu_threads));
            double w0 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ts_ofs << wp02_longitudinal_snapshot_json(st, w0, &win_prev, &fe0) << "\n";
            ts_ofs.flush();
            observer_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        }

        bool numeric_invalid = false;
        int64_t last_dr = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (wall_seconds > 0 && elapsed >= wall_seconds) break;
            if (max_epochs > 0 && (st.f3.epoch - start_ep) >= max_epochs) break;
            uint64_t ticks_batch = 16;
            if (max_epochs > 0) {
                uint64_t rem_ep = max_epochs - (st.f3.epoch - start_ep);
                ticks_batch = std::max<uint64_t>(1, std::min<uint64_t>(ticks_batch, rem_ep / std::max(1u, st.epochs_per_world_tick)));
            }
            auto ts0 = std::chrono::steady_clock::now();
            if (backend == "metal") metal.run_wp02_world_ticks(st, ticks_batch);
            else { for (uint64_t k = 0; k < ticks_batch; ++k) wp02_step_world_tick_cpu(st, cpu_threads); }
            live_sim_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

            last_dr = wp02_conservation_residual(st);
            if (last_dr != 0 || st.f3.telem.safety_flags != 0) { numeric_invalid = true; break; }

            if (ts_ofs.is_open() && st.f3.epoch >= next_agg) {
                auto tp0 = std::chrono::steady_clock::now();
                bool do_fe = (st.f3.epoch >= next_causal);
                double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (do_fe) {
                    auto fe = wp02_run_frozen_eval_probe(st, fixed_probe_seed, 120, probe_metal, true, std::min(4, cpu_threads));
                    ts_ofs << wp02_longitudinal_snapshot_json(st, w, &win_prev, &fe) << "\n";
                    while (next_causal <= st.f3.epoch) next_causal += causal_interval;
                } else {
                    ts_ofs << wp02_longitudinal_snapshot_json(st, w, &win_prev, nullptr) << "\n";
                }
                ts_ofs.flush();
                observer_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                while (next_agg <= st.f3.epoch) next_agg += agg_interval;
            }
        }
        if (ts_ofs.is_open() && !numeric_invalid) {
            auto tp0 = std::chrono::steady_clock::now();
            double w_end = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            auto fe_end = wp02_run_frozen_eval_probe(st, fixed_probe_seed, 120, probe_metal, true, std::min(4, cpu_threads));
            ts_ofs << wp02_longitudinal_snapshot_json(st, w_end, &win_prev, &fe_end) << "\n";
            ts_ofs.flush();
            observer_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        }

        std::string end_ckpt_sha;
        if (!ckpt_dir.empty() && !numeric_invalid) {
            auto tc0 = std::chrono::steady_clock::now();
            if (!save_wp02_checkpoint(st, ckpt_dir, prov, &end_ckpt_sha)) {
                std::cerr << "FATAL: save_wp02_checkpoint failed\n";
                return 13;
            }
            checkpoint_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        }
        double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double obs_frac = (total_wall > 1e-9) ? (observer_wall_s / total_wall) : 0.0;
        if (!summary_json.empty()) {
            std::ofstream ofs(summary_json, std::ios::trunc);
            if (!ofs) return 14;
            double hit_r = st.world.trials_harmful > 0 ? static_cast<double>(st.world.withdraw_on_harmful) / st.world.trials_harmful : 0.0;
            double fa_r = st.world.trials_harmless > 0 ? static_cast<double>(st.world.withdraw_on_harmless) / st.world.trials_harmless : 0.0;
            double cfa_r = st.world.trials_catch > 0 ? static_cast<double>(st.world.withdraw_on_catch) / st.world.trials_catch : 0.0;
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"substrate\": \"WP02\",\n"
                << "  \"law\": \"" << law_s << "\",\n"
                << "  \"backend\": \"" << backend << "\",\n"
                << "  \"seed\": " << st.f3.seed << ",\n"
                << "  \"world_seed\": " << st.world.world_seed << ",\n"
                << "  \"harmful_polarity\": " << static_cast<int>(st.world.harmful_polarity) << ",\n"
                << "  \"ablation_flags\": " << st.ablation_flags << ",\n"
                << "  \"r3_base_mut_u32\": " << st.r3_base_mut_u32 << ",\n"
                << "  \"n_cells\": " << st.f3.n_cells << ",\n"
                << "  \"intervention\": \"" << intervention << "\",\n"
                << "  \"start_epoch\": " << start_ep << ",\n"
                << "  \"end_epoch\": " << st.f3.epoch << ",\n"
                << "  \"delta_epochs\": " << (st.f3.epoch - start_ep) << ",\n"
                << "  \"start_world_tick\": " << start_wt << ",\n"
                << "  \"end_world_tick\": " << st.world.tick << ",\n"
                << "  \"segment_wall_s\": " << total_wall << ",\n"
                << "  \"live_sim_wall_s\": " << live_sim_wall_s << ",\n"
                << "  \"observer_wall_s\": " << observer_wall_s << ",\n"
                << "  \"checkpoint_wall_s\": " << checkpoint_wall_s << ",\n"
                << "  \"observer_overhead_frac\": " << obs_frac << ",\n"
                << "  \"metal_allocated_bytes\": " << metal.current_allocated_bytes() << ",\n"
                << "  \"start_ckpt_sha256\": \"" << start_ckpt_sha << "\",\n"
                << "  \"end_ckpt_sha256\": \"" << end_ckpt_sha << "\",\n"
                << "  \"conservation_dr\": " << last_dr << ",\n"
                << "  \"safety_flags\": " << st.f3.telem.safety_flags << ",\n"
                << "  \"param_updates\": " << st.wp02_telem.param_updates << ",\n"
                << "  \"struct_proposals\": " << st.wp02_telem.struct_proposals << ",\n"
                << "  \"struct_effective_edits\": " << st.wp02_telem.struct_effective_edits << ",\n"
                << "  \"struct_noop_edits\": " << st.wp02_telem.struct_noop_edits << ",\n"
                << "  \"struct_eff_near_rec\": " << st.wp02_telem.struct_eff_near_rec << ",\n"
                << "  \"struct_eff_interior\": " << st.wp02_telem.struct_eff_interior << ",\n"
                << "  \"yoked_dmg_pulses\": " << st.world.yoked_dmg_pulses << ",\n"
                << "  \"yoked_gain_pulses\": " << st.world.yoked_gain_pulses << ",\n"
                << "  \"hit_rate\": " << hit_r << ",\n"
                << "  \"fa_rate\": " << fa_r << ",\n"
                << "  \"catch_fa_rate\": " << cfa_r << ",\n"
                << "  \"net_world_score\": " << touch_world_net_score(st.world) << ",\n"
                << "  \"net_score_per_trial\": " << touch_world_score_per_trial(st.world) << ",\n"
                << "  \"stop_reason\": \"" << (numeric_invalid ? "invalid_numeric" : "administrative_deadline") << "\"\n"
                << "}\n";
            if (!ofs) return 14;
        }
        return numeric_invalid ? 15 : 0;
    }
    return 1;
}

int run_analyze_checkpoint(const ManifestConfig& cfg, int argc, char** argv) {
    std::string substrate = get_arg(argc, argv, "--substrate", "F1");
    std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
    std::string out_json = get_arg(argc, argv, "--out-json", "");
    uint32_t k_sample = static_cast<uint32_t>(std::stoul(get_arg(argc, argv, "--k-sample", "256")));

    CkptExpected exp{};
    exp.check_law_sha = true;
    exp.law_config_sha256 = cfg.config_sha256;

    if (substrate == "F1") {
        F1State st{};
        std::string err, ckpt_sha;
        if (!load_f1_checkpoint(st, ckpt_dir, exp, &err, &ckpt_sha)) {
            std::cerr << "Analyze load_f1_checkpoint failed: " << err << "\n";
            return 2;
        }
        uint32_t n_samp = std::min(k_sample, st.n_cells);
        uint32_t upstream_rep_count = 0, exact_full_copy = 0;
        uint32_t causal_left = 0, causal_right = 0, causal_both = 0;
        uint32_t heuristic_partial_16b = 0, zero_erasers = 0, neutral_nops = 0;
        uint64_t zero_bytes = 0, op_bytes = 0;
        std::unordered_set<uint64_t> uniq_tapes;

        for (uint32_t c = 0; c < st.n_cells; ++c) {
            const uint8_t* p = st.tapes.data() + static_cast<size_t>(c) * 64;
            uniq_tapes.insert(fnv1a_64(p, 64));
            for (int b = 0; b < 64; ++b) {
                uint8_t v = p[b];
                if (v == 0) zero_bytes++;
                if (v == '[' || v == ']' || v == '+' || v == '-' || v == '.' ||
                    v == ',' || v == '<' || v == '>' || v == '{' || v == '}') op_bytes++;
            }
        }
        uint64_t ep_seed = cubff_seed_fn(st.seed, st.epoch);
        uint32_t side_s = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(n_samp))));
        for (uint32_t s = 0; s < n_samp; ++s) {
            uint32_t cid = (st.grid_w > 0 && st.grid_h > 0 && side_s * side_s == n_samp)
                ? (((s / side_s) * st.grid_h) / side_s) * st.grid_w + (((s % side_s) * st.grid_w) / side_s)
                : static_cast<uint32_t>((static_cast<uint64_t>(s) * 2654435761ULL) % st.n_cells);
            const uint8_t* p = st.tapes.data() + static_cast<size_t>(cid) * 64;
            if (f1_check_selfrep_upstream(p, ep_seed, cid, st.n_cells, st.bff_heads) >= 5) upstream_rep_count++;
            auto cr = f1_check_causal_selfrep(p, st.seed ^ (st.epoch + s), st.bff_heads);
            if (cr.classification == "exact_full_copy") exact_full_copy++;
            if (cr.left_only) causal_left++;
            if (cr.right_only) causal_right++;
            if (cr.both_orientations) causal_both++;
            if (cr.partial_16b_heuristic_left || cr.partial_16b_heuristic_right) heuristic_partial_16b++;
            if (cr.classification == "zero_eraser") zero_erasers++;
            if (cr.classification == "neutral_nop") neutral_nops++;
        }

        std::ofstream ofs(out_json, std::ios::trunc);
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"substrate\": \"F1\",\n"
            << "  \"checkpoint_sha256\": \"" << ckpt_sha << "\",\n"
            << "  \"epoch\": " << st.epoch << ",\n"
            << "  \"n_cells\": " << st.n_cells << ",\n"
            << "  \"unique_tape_hashes\": " << uniq_tapes.size() << ",\n"
            << "  \"zero_byte_fraction\": " << (static_cast<double>(zero_bytes) / (static_cast<double>(st.n_cells) * 64.0)) << ",\n"
            << "  \"opcode_fraction\": " << (static_cast<double>(op_bytes) / (static_cast<double>(st.n_cells) * 64.0)) << ",\n"
            << "  \"k_sampled\": " << n_samp << ",\n"
            << "  \"upstream_checkselfrep_ge5\": " << upstream_rep_count << ",\n"
            << "  \"causal_exact_full_copy\": " << exact_full_copy << ",\n"
            << "  \"causal_left_only\": " << causal_left << ",\n"
            << "  \"causal_right_only\": " << causal_right << ",\n"
            << "  \"causal_both\": " << causal_both << ",\n"
            << "  \"heuristic_partial_16b\": " << heuristic_partial_16b << ",\n"
            << "  \"sampled_zero_erasers\": " << zero_erasers << ",\n"
            << "  \"sampled_neutral_nops\": " << neutral_nops << "\n"
            << "}\n";
        return 0;
    } else if (substrate == "F3") {
        F3State st{};
        std::string err, ckpt_sha;
        if (!load_f3_checkpoint(st, ckpt_dir, exp, &err, &ckpt_sha)) {
            std::cerr << "Analyze load_f3_checkpoint failed: " << err << "\n";
            return 2;
        }
        auto iso = f3_run_functional_probes(st, k_sample, 9001);
        auto paired = f3_run_paired_encounter_probe(st, std::min(k_sample, 64u), 9007);
        std::ofstream ofs(out_json, std::ios::trunc);
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"substrate\": \"F3\",\n"
            << "  \"checkpoint_sha256\": \"" << ckpt_sha << "\",\n"
            << "  \"epoch\": " << st.epoch << ",\n"
            << "  \"n_cells\": " << st.n_cells << ",\n"
            << "  \"conservation_dr\": " << f3_conservation_residual(st) << ",\n"
            << "  \"isolated_local_transform_probe\": {\n"
            << "    \"n_sampled\": " << iso.n_sampled << ",\n"
            << "    \"mean_l2_delta\": " << iso.mean_l2_delta << ",\n"
            << "    \"std_l2_delta\": " << iso.std_l2_delta << ",\n"
            << "    \"unique_fingerprint_ratio\": " << iso.unique_fingerprint_ratio << ",\n"
            << "    \"mean_output_norm\": " << iso.mean_output_norm << ",\n"
            << "    \"clip_fraction\": " << iso.clip_fraction << "\n"
            << "  },\n"
            << "  \"paired_encounter_probe\": {\n"
            << "    \"n_sampled\": " << paired.n_sampled << ",\n"
            << "    \"active_vs_zero_input_l2_delta\": " << paired.active_vs_zero_input_l2_delta << ",\n"
            << "    \"active_vs_fixed_law_l2_delta\": " << paired.active_vs_fixed_law_l2_delta << ",\n"
            << "    \"partner_write_commit_rate\": " << paired.partner_write_commit_rate << ",\n"
            << "    \"partner_effective_edit_rate\": " << paired.partner_effective_edit_rate << ",\n"
            << "    \"mean_resource_debit_micro\": " << paired.mean_resource_debit_micro << ",\n"
            << "    \"unique_code_fingerprint_ratio\": " << paired.unique_code_fingerprint_ratio << ",\n"
            << "    \"unique_param_fingerprint_ratio\": " << paired.unique_param_fingerprint_ratio << ",\n"
            << "    \"probe_conservation_dr\": " << paired.probe_conservation_dr << "\n"
            << "  }\n"
            << "}\n";
        return 0;
    } else if (substrate == "WP02") {
        Wp02State st{};
        Wp02CkptExpected wexp{};
        wexp.base = exp;
        std::string err, ckpt_sha;
        if (!load_wp02_checkpoint(st, ckpt_dir, wexp, &err, &ckpt_sha)) {
            std::cerr << "Analyze load_wp02_checkpoint failed: " << err << "\n";
            return 2;
        }
        auto paired = f3_run_paired_encounter_probe(st.f3, std::min(k_sample, 64u), 9007);
        auto fe = wp02_run_frozen_eval_probe(st, st.world.world_seed ^ 0x55AA55AAULL, 120, nullptr, true, 4);
        std::ofstream ofs(out_json, std::ios::trunc);
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"substrate\": \"WP02\",\n"
            << "  \"checkpoint_sha256\": \"" << ckpt_sha << "\",\n"
            << "  \"epoch\": " << st.f3.epoch << ",\n"
            << "  \"world_tick\": " << st.world.tick << ",\n"
            << "  \"world_seed\": " << st.world.world_seed << ",\n"
            << "  \"harmful_polarity\": " << static_cast<int>(st.world.harmful_polarity) << ",\n"
            << "  \"conservation_dr\": " << wp02_conservation_residual(st) << ",\n"
            << "  \"net_world_score\": " << touch_world_net_score(st.world) << ",\n"
            << "  \"net_score_per_trial\": " << touch_world_score_per_trial(st.world) << ",\n"
            << "  \"trials_harmful\": " << st.world.trials_harmful << ",\n"
            << "  \"trials_harmless\": " << st.world.trials_harmless << ",\n"
            << "  \"trials_catch\": " << st.world.trials_catch << ",\n"
            << "  \"withdraw_on_harmful\": " << st.world.withdraw_on_harmful << ",\n"
            << "  \"withdraw_on_harmless\": " << st.world.withdraw_on_harmless << ",\n"
            << "  \"withdraw_on_catch\": " << st.world.withdraw_on_catch << ",\n"
            << "  \"yoked_dmg_pulses\": " << st.world.yoked_dmg_pulses << ",\n"
            << "  \"yoked_gain_pulses\": " << st.world.yoked_gain_pulses << ",\n"
            << "  \"param_updates\": " << st.wp02_telem.param_updates << ",\n"
            << "  \"struct_proposals\": " << st.wp02_telem.struct_proposals << ",\n"
            << "  \"struct_effective_edits\": " << st.wp02_telem.struct_effective_edits << ",\n"
            << "  \"struct_noop_edits\": " << st.wp02_telem.struct_noop_edits << ",\n"
            << "  \"struct_eff_near_rec\": " << st.wp02_telem.struct_eff_near_rec << ",\n"
            << "  \"struct_eff_interior\": " << st.wp02_telem.struct_eff_interior << ",\n"
            << "  \"frozen_eval\": {\n"
            << "    \"probe_seed\": " << fe.probe_seed << ",\n"
            << "    \"n_ticks\": " << fe.n_ticks << ",\n"
            << "    \"probe_valid\": " << (fe.probe_valid ? "true" : "false") << ",\n"
            << "    \"probe_r0_masked_frozen\": " << (fe.probe_r0_masked_frozen ? "true" : "false") << ",\n"
            << "    \"probe_conservation_dr\": " << fe.probe_conservation_dr << ",\n"
            << "    \"trials_harmful\": " << fe.trials_harmful << ",\n"
            << "    \"trials_harmless\": " << fe.trials_harmless << ",\n"
            << "    \"trials_catch\": " << fe.trials_catch << ",\n"
            << "    \"hit_rate\": " << fe.hit_rate << ",\n"
            << "    \"fa_rate\": " << fe.fa_rate << ",\n"
            << "    \"catch_fa_rate\": " << fe.catch_fa_rate << ",\n"
            << "    \"net_score_per_trial\": " << fe.net_score_per_trial << ",\n"
            << "    \"ext_pred_mse\": " << fe.ext_pred_mse << ",\n"
            << "    \"zero_pred_mse\": " << fe.zero_pred_mse << ",\n"
            << "    \"persist_pred_mse\": " << fe.persist_pred_mse << ",\n"
            << "    \"event_pred_mse\": " << fe.event_pred_mse << ",\n"
            << "    \"event_zero_mse\": " << fe.event_zero_mse << ",\n"
            << "    \"motor_harmful_mean\": " << fe.motor_harmful_mean << ",\n"
            << "    \"motor_harmless_mean\": " << fe.motor_harmless_mean << "\n"
            << "  },\n"
            << "  \"paired_input_l2_delta\": " << paired.active_vs_zero_input_l2_delta << ",\n"
            << "  \"paired_code_fp_ratio\": " << paired.unique_code_fingerprint_ratio << ",\n"
            << "  \"paired_param_fp_ratio\": " << paired.unique_param_fingerprint_ratio << "\n"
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

        ManifestConfig cfg{};
        try {
            cfg = load_manifest_yaml(config_path);
        } catch (const std::exception& ex) {
            std::cerr << "Config error: " << ex.what() << "\n";
            return 1;
        }

        if (mode == "analyze_checkpoint") {
            return run_analyze_checkpoint(cfg, argc, argv);
        }

        MetalEngine metal;
        std::string err;
        std::string metal_src = find_metal_source(argv[0]);
        std::string msl_sha = Sha256::hash_string_hex(hash_file_sha256(argv[0]) + ":" + hash_file_sha256(metal_src));
        if (!metal.initialize(metal_src, err)) {
            std::cerr << "Metal initialization failed: " << err << "\n";
            return 1;
        }

        if (mode == "a7_child_verify") {
            std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
            std::string substrate = get_arg(argc, argv, "--substrate", "F1");
            uint64_t steps = std::stoull(get_arg(argc, argv, "--steps", "10"));
            return run_a7_child_verify(metal, ckpt_dir, substrate, steps);
        } else if (mode == "wp02_child_verify") {
            std::string ckpt_dir = get_arg(argc, argv, "--ckpt-dir", "");
            uint64_t steps = std::stoull(get_arg(argc, argv, "--steps", "5"));
            return run_wp02_child_verify(metal, ckpt_dir, steps);
        }

        if (mode == "track_a") {
            std::string out_json = get_arg(argc, argv, "--out-json",
                "experiments/EXP-0009-catalytic-computational-fields/track_a_report.json");
            bool ok = run_track_a_suite(metal, cfg, argv[0], out_json);
            return ok ? 0 : 1;
        } else if (mode == "track_a_wp02") {
            std::string out_json = get_arg(argc, argv, "--out-json",
                "experiments/EXP-0009-catalytic-computational-fields/track_a_wp02_report.json");
            bool ok = run_track_a_wp02_suite(metal, cfg, argv[0], out_json);
            return ok ? 0 : 1;
        } else if (mode == "profile_wp02") {
            std::string out_json = get_arg(argc, argv, "--out-json",
                "experiments/EXP-0009-catalytic-computational-fields/preflight_wp02_profile.json");
            double dur = std::stod(get_arg(argc, argv, "--seconds", "10.0"));
            int cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            std::ofstream ofs(out_json, std::ios::trunc);
            ofs << std::fixed << std::setprecision(4) << "{\n  \"measurements\": [\n";
            struct Wp02ProfCfg { const char* name; Wp02Law law; uint32_t side; const char* be; };
            Wp02ProfCfg cfgs[] = {
                {"R2_plast_128x128",  LAW_R2_PLAST,  128, "metal"},
                {"R2_plast_128x128",  LAW_R2_PLAST,  128, "cpu"},
                {"R3_struct_128x128", LAW_R3_STRUCT, 128, "metal"},
                {"R3_struct_128x128", LAW_R3_STRUCT, 128, "cpu"},
                {"R3_struct_64x64",   LAW_R3_STRUCT, 64,  "metal"},
            };
            std::cout << "=== EXP-0009 WP-02 BRIEF PREFLIGHT PROFILING ===\n";
            for (size_t i = 0; i < 5; ++i) {
                Wp02State st{};
                wp02_init(st, cfgs[i].side, cfgs[i].side, 101, 2026, cfgs[i].law, TW_NORMAL, 0);
                // Warmup 2 ticks
                if (std::string(cfgs[i].be) == "metal") metal.run_wp02_world_ticks(st, 2);
                else { wp02_step_world_tick_cpu(st, cpu_threads); wp02_step_world_tick_cpu(st, cpu_threads); }
                uint64_t ep0 = st.f3.epoch, wt0 = st.world.tick;
                auto t0 = std::chrono::steady_clock::now();
                double el = 0.0;
                while (el < dur) {
                    if (std::string(cfgs[i].be) == "metal") metal.run_wp02_world_ticks(st, 8);
                    else wp02_step_world_tick_cpu(st, cpu_threads);
                    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                double eps = static_cast<double>(st.f3.epoch - ep0) / el;
                double wts = static_cast<double>(st.world.tick - wt0) / el;
                int64_t dr = wp02_conservation_residual(st);
                std::cout << "  " << std::left << std::setw(20) << cfgs[i].name
                          << " be=" << std::setw(5) << cfgs[i].be
                          << " ep/s=" << std::fixed << std::setprecision(2) << eps
                          << " world_ticks/s=" << wts << " dR=" << dr << "\n";
                ofs << "    {\"name\": \"" << cfgs[i].name << "\", \"backend\": \"" << cfgs[i].be
                    << "\", \"n_cells\": " << (cfgs[i].side * cfgs[i].side)
                    << ", \"epochs_per_s\": " << eps << ", \"world_ticks_per_s\": " << wts
                    << ", \"conservation_dr\": " << dr << "}" << (i + 1 < 5 ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        } else if (mode == "profile_crossover") {
            std::string out_json = get_arg(argc, argv, "--out-json",
                "experiments/EXP-0009-catalytic-computational-fields/preflight_profile.json");
            double s1 = std::stod(get_arg(argc, argv, "--stage1-seconds", "3.0"));
            double s2 = std::stod(get_arg(argc, argv, "--stage2-seconds", "60.0"));
            return run_profile_crossover(metal, out_json, s1, s2);
        } else if (mode == "run_segment") {
            return run_segment_mode(metal, cfg, msl_sha, argc, argv);
        }

        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
}
