#include "so05_metal_engine.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace exp0012;

struct ParityResult {
    double max_node_diff = 0.0;
    double max_weight_diff = 0.0;
    double max_abs_diff = 0.0;
    uint64_t nan_count = 0;
};

static ParityResult check_1step_parity(const So02Graph& g, const So04Config& cfg,
                                       uint32_t B, uint64_t base_seed, PersistentPool& pool) {
    ParityResult res;
    uint32_t N = g.N;
    size_t E = g.src.size();

    std::vector<So04State> cpu_states(B);
    So05MetalEngine engine(g, cfg, B);
    if (!engine.is_ready()) {
        std::cerr << "ERROR: Engine init failed: " << engine.last_error() << "\n";
        res.nan_count = 1;
        return res;
    }

    for (uint32_t arm = 0; arm < B; ++arm) {
        cpu_states[arm].init(g, cfg, base_seed + arm * 17ULL);
        // Inject a cue at t_rel=15 on arm%4 to exercise active + coinc + plasticity paths
        inject_so04_cue(g, cpu_states[arm], static_cast<int>(arm % 4), 15, 1.0f);
        engine.upload_arm_state(arm, cpu_states[arm]);
    }

    // Run 1 step on CPU and GPU
    for (uint32_t arm = 0; arm < B; ++arm) {
        step_so04(g, cpu_states[arm], cfg, pool);
    }
    if (!engine.step_one()) {
        std::cerr << "ERROR: GPU step_one failed: " << engine.last_error() << "\n";
        res.nan_count = 1;
        return res;
    }

    So04State gpu_st;
    gpu_st.init(g, cfg, base_seed);
    for (uint32_t arm = 0; arm < B; ++arm) {
        engine.download_arm_state(arm, gpu_st);
        const auto& cs = cpu_states[arm].s3.p2.s;
        const auto& gs = gpu_st.s3.p2.s;
        for (uint32_t i = 0; i < N; ++i) {
            double vals_c[14] = {
                cs.a[i], cs.r[i], cs.m[i], cs.q[i], cs.v[i],
                cs.e_fast[i], cs.e_slow[i], cs.p_coinc[i], cs.r_exc[i],
                cpu_states[arm].d_dend[i], cpu_states[arm].v_vip[i],
                cpu_states[arm].s3.nu_nov[i], cpu_states[arm].s3.h_bore[i],
                cpu_states[arm].s3.bg_b_base[i]
            };
            double vals_g[14] = {
                gs.a[i], gs.r[i], gs.m[i], gs.q[i], gs.v[i],
                gs.e_fast[i], gs.e_slow[i], gs.p_coinc[i], gs.r_exc[i],
                gpu_st.d_dend[i], gpu_st.v_vip[i],
                gpu_st.s3.nu_nov[i], gpu_st.s3.h_bore[i],
                gpu_st.s3.bg_b_base[i]
            };
            for (int f = 0; f < 14; ++f) {
                if (!std::isfinite(vals_g[f])) res.nan_count++;
                res.max_node_diff = std::max(res.max_node_diff, std::abs(vals_g[f] - vals_c[f]));
            }
        }
        // Also check r_inter and e_sens via direct ptr
        const So05NodeState* ptr = engine.arm_state_ptr(arm);
        for (uint32_t i = 0; i < N; ++i) {
            if (!std::isfinite(ptr[i].r_inter) || !std::isfinite(ptr[i].e_sens)) res.nan_count++;
            res.max_node_diff = std::max(res.max_node_diff, std::abs(static_cast<double>(ptr[i].r_inter)));
            res.max_node_diff = std::max(res.max_node_diff, std::abs(static_cast<double>(ptr[i].e_sens)));
        }
        for (size_t e = 0; e < E; ++e) {
            if (!std::isfinite(gs.w_e[e])) res.nan_count++;
            res.max_weight_diff = std::max(res.max_weight_diff,
                                           std::abs(static_cast<double>(gs.w_e[e]) - cs.w_e[e]));
        }
    }
    res.max_abs_diff = std::max(res.max_node_diff, res.max_weight_diff);
    return res;
}

static ParityResult check_1step_f12_parity(const So02Graph& g, const So04F12Config& cfg,
                                           uint32_t B, uint64_t base_seed, PersistentPool& pool) {
    ParityResult res;
    uint32_t N = g.N;
    size_t E = g.src.size();

    std::vector<So04F12State> cpu_states(B);
    So05MetalEngine engine(g, cfg, B);
    if (!engine.is_ready()) {
        res.nan_count = 1;
        return res;
    }

    for (uint32_t arm = 0; arm < B; ++arm) {
        cpu_states[arm].init(g, cfg, base_seed + arm * 23ULL);
        inject_so02_cue(g, cpu_states[arm].p2.s, static_cast<int>(arm % 4), 16, 1.0f);
        engine.upload_arm_state(arm, cpu_states[arm]);
    }

    for (uint32_t arm = 0; arm < B; ++arm) {
        step_so04_f12(g, cpu_states[arm], cfg, pool);
    }
    if (!engine.step_one()) {
        res.nan_count = 1;
        return res;
    }

    So04F12State gpu_st;
    gpu_st.init(g, cfg, base_seed);
    for (uint32_t arm = 0; arm < B; ++arm) {
        engine.download_arm_state(arm, gpu_st);
        const auto& cs = cpu_states[arm].p2.s;
        const auto& gs = gpu_st.p2.s;
        for (uint32_t i = 0; i < N; ++i) {
            double vals_c[16] = {
                cs.a[i], cs.r[i], cs.m[i], cs.q[i], cs.v[i],
                cs.e_fast[i], cs.e_slow[i], cs.p_coinc[i], cs.r_exc[i],
                cpu_states[arm].d_dend[i], cpu_states[arm].v_vip[i],
                cpu_states[arm].nu_nov[i], cpu_states[arm].h_bore[i],
                cpu_states[arm].bg_b_base[i], cpu_states[arm].r_inter[i],
                cpu_states[arm].e_sens[i]
            };
            double vals_g[16] = {
                gs.a[i], gs.r[i], gs.m[i], gs.q[i], gs.v[i],
                gs.e_fast[i], gs.e_slow[i], gs.p_coinc[i], gs.r_exc[i],
                gpu_st.d_dend[i], gpu_st.v_vip[i],
                gpu_st.nu_nov[i], gpu_st.h_bore[i],
                gpu_st.bg_b_base[i], gpu_st.r_inter[i],
                gpu_st.e_sens[i]
            };
            for (int f = 0; f < 16; ++f) {
                if (!std::isfinite(vals_g[f])) res.nan_count++;
                res.max_node_diff = std::max(res.max_node_diff, std::abs(vals_g[f] - vals_c[f]));
            }
        }
        for (size_t e = 0; e < E; ++e) {
            if (!std::isfinite(gs.w_e[e])) res.nan_count++;
            res.max_weight_diff = std::max(res.max_weight_diff,
                                           std::abs(static_cast<double>(gs.w_e[e]) - cs.w_e[e]));
        }
    }
    res.max_abs_diff = std::max(res.max_node_diff, res.max_weight_diff);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    using namespace exp0012;
    uint32_t bench_steps = 1000;
    uint32_t cmd_batch = 128;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--steps" && i + 1 < argc) bench_steps = std::stoul(argv[++i]);
        else if (arg == "--cmd-batch" && i + 1 < argc) cmd_batch = std::stoul(argv[++i]);
    }

    const uint32_t hw_threads = default_num_threads();
    PersistentPool pool(hw_threads, true);
    const uint64_t seed = 4001ULL;

    const So04Config cfg_dualcomp = make_so04_config(So04Family::SO04_DUALCOMP_P2);
    const So04Config cfg_quiet = make_so04_config(So04Family::SO04_F12_QUIET);
    So04F12Config cfg_f12_rinter = make_f12_default("F12_r_inter_esens");
    cfg_f12_rinter.use_r_inter = true;
    cfg_f12_rinter.use_e_sens = true;

    std::cout << "=== SO-05 Batched Metal 4 Engine Benchmark ===\n";
    std::cout << "CPU Pool: " << hw_threads << " threads | bench_steps=" << bench_steps
              << " | cmd_batch=" << cmd_batch << "\n\n";

    // 1. Parity checks
    std::cout << "--- 1. Exact 1-Step Deterministic State Parity (vs CPU step_so04_f12) ---\n";
    std::cout << std::left
              << std::setw(22) << "Config"
              << std::setw(8)  << "N"
              << std::setw(5)  << "B"
              << std::setw(14) << "NodeDiff"
              << std::setw(14) << "WeightDiff"
              << std::setw(14) << "MaxAbsDiff"
              << "NaNs\n";

    std::ostringstream json_parity;
    json_parity << "[";
    bool first_p = true;

    const uint32_t parity_Ns[] = {16384, 65536};
    const uint32_t parity_Bs[] = {1, 4};

    for (uint32_t N : parity_Ns) {
        uint32_t num_groups = std::max(1u, N / 65536u);
        So02Graph g = build_so02_graph(N, num_groups, seed, cfg_dualcomp.s3.p2.base.b_angle_jitter);
        for (uint32_t B : parity_Bs) {
            auto p1 = check_1step_parity(g, cfg_dualcomp, B, seed, pool);
            auto p2 = check_1step_parity(g, cfg_quiet, B, seed + 100, pool);
            auto p3 = check_1step_f12_parity(g, cfg_f12_rinter, B, seed + 200, pool);

            auto print_p = [&](const char* name, const ParityResult& r) {
                std::cout << std::left << std::setw(22) << name
                          << std::setw(8)  << N
                          << std::setw(5)  << B
                          << std::scientific << std::setprecision(2)
                          << std::setw(14) << r.max_node_diff
                          << std::setw(14) << r.max_weight_diff
                          << std::setw(14) << r.max_abs_diff
                          << r.nan_count << "\n";
                if (!first_p) json_parity << ",";
                first_p = false;
                json_parity << "{\"config\":\"" << name << "\",\"N\":" << N << ",\"B\":" << B
                            << ",\"max_node_diff\":" << r.max_node_diff
                            << ",\"max_weight_diff\":" << r.max_weight_diff
                            << ",\"max_abs_diff\":" << r.max_abs_diff
                            << ",\"nan_count\":" << r.nan_count << "}";
            };
            print_p("SO04_DualComp_P2", p1);
            print_p("SO04_F12_Quiet", p2);
            print_p("F12_r_inter_esens", p3);
        }
    }
    json_parity << "]";

    // 2. End-to-End Throughput Benchmark (B = 1, 2, 4, 8, 16 at N=16384 and N=65536)
    std::cout << "\n--- 2. End-to-End Throughput Benchmark (SO04_DualComp_P2, compile+upload+step+readback) ---\n";
    std::cout << std::left
              << std::setw(8)  << "N"
              << std::setw(5)  << "B"
              << std::setw(11) << "CPU_Arm/s"
              << std::setw(11) << "GPU_Step/s"
              << std::setw(12) << "GPU_Arm/s"
              << std::setw(11) << "E2E_Arm/s"
              << std::setw(10) << "Speedup"
              << std::setw(10) << "E2E_Spd"
              << "PeakRSS(MiB)\n";

    std::ostringstream json_bench;
    json_bench << "[";
    bool first_b = true;

    const uint32_t bench_Ns[] = {16384, 65536};
    const uint32_t bench_Bs[] = {1, 2, 4, 8, 16};

    for (uint32_t N : bench_Ns) {
        uint32_t num_groups = std::max(1u, N / 65536u);
        So02Graph g = build_so02_graph(N, num_groups, seed, cfg_dualcomp.s3.p2.base.b_angle_jitter);

        // CPU baseline (18T PersistentPool)
        So04State cpu_st;
        cpu_st.init(g, cfg_dualcomp, seed);
        double ct0 = now_sec();
        for (uint32_t s = 0; s < bench_steps; ++s) {
            step_so04(g, cpu_st, cfg_dualcomp, pool);
        }
        double cpu_dt = now_sec() - ct0;
        double cpu_arm_sps = bench_steps / std::max(1e-9, cpu_dt);

        for (uint32_t B : bench_Bs) {
            double t_e2e0 = now_sec();
            So05MetalEngine engine(g, cfg_dualcomp, B);
            if (!engine.is_ready()) {
                std::cerr << "ERROR: Engine init failed at N=" << N << " B=" << B << "\n";
                return 1;
            }
            std::vector<So04State> init_sts(B);
            double t_up0 = now_sec();
            for (uint32_t arm = 0; arm < B; ++arm) {
                init_sts[arm].init(g, cfg_dualcomp, seed + arm);
                engine.upload_arm_state(arm, init_sts[arm]);
            }
            double up_dt = now_sec() - t_up0;

            double t_step0 = now_sec();
            bool ok = engine.run_steps(bench_steps, cmd_batch, true);
            double step_dt = now_sec() - t_step0;
            if (!ok) {
                std::cerr << "ERROR: run_steps failed: " << engine.last_error() << "\n";
                return 1;
            }

            double t_rb0 = now_sec();
            std::vector<So05SampleOut> samples;
            engine.read_samples(samples, bench_steps);
            for (uint32_t arm = 0; arm < B; ++arm) {
                engine.download_arm_state(arm, init_sts[arm]);
            }
            double rb_dt = now_sec() - t_rb0;
            double e2e_dt = now_sec() - t_e2e0;

            double gpu_sps = bench_steps / std::max(1e-9, step_dt);
            double gpu_arm_sps = (static_cast<double>(bench_steps) * B) / std::max(1e-9, step_dt);
            double e2e_arm_sps = (static_cast<double>(bench_steps) * B) / std::max(1e-9, e2e_dt);
            double speedup = gpu_arm_sps / std::max(1e-9, cpu_arm_sps);
            double e2e_speedup = e2e_arm_sps / std::max(1e-9, cpu_arm_sps);
            auto mem = query_memory();
            double peak_mib = mem.peak_rss_bytes / (1024.0 * 1024.0);

            std::cout << std::left
                      << std::setw(8)  << N
                      << std::setw(5)  << B
                      << std::fixed << std::setprecision(1)
                      << std::setw(11) << cpu_arm_sps
                      << std::setw(11) << gpu_sps
                      << std::setw(12) << gpu_arm_sps
                      << std::setw(11) << e2e_arm_sps
                      << std::setprecision(2)
                      << std::setw(10) << (std::to_string(speedup).substr(0, 5) + "x")
                      << std::setw(10) << (std::to_string(e2e_speedup).substr(0, 5) + "x")
                      << std::setprecision(1) << peak_mib << "\n";

            if (!first_b) json_bench << ",";
            first_b = false;
            json_bench << "{\"N\":" << N << ",\"B\":" << B
                       << ",\"cpu_arm_sps\":" << cpu_arm_sps
                       << ",\"gpu_sps\":" << gpu_sps
                       << ",\"gpu_arm_sps\":" << gpu_arm_sps
                       << ",\"e2e_arm_sps\":" << e2e_arm_sps
                       << ",\"compile_sec\":" << engine.stats().compile_sec
                       << ",\"upload_sec\":" << up_dt
                       << ",\"step_sec\":" << step_dt
                       << ",\"readback_sec\":" << rb_dt
                       << ",\"e2e_sec\":" << e2e_dt
                       << ",\"speedup\":" << speedup
                       << ",\"e2e_speedup\":" << e2e_speedup
                       << ",\"gpu_bytes\":" << engine.stats().gpu_bytes_allocated
                       << ",\"peak_rss_mib\":" << peak_mib << "}";
        }
    }
    json_bench << "]";

    std::cout << "\nJSON_REPORT: {\"parity\":" << json_parity.str()
              << ",\"benchmark\":" << json_bench.str() << "}\n";
    return 0;
}
