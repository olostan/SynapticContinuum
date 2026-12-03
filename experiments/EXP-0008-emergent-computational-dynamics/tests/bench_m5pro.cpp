#include "common.hpp"
#include "seprs_core.hpp"
#include "hpf_ae_v3.hpp"
#include "c3_local.hpp"

#include <iostream>
#include <libproc.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace exp0008;

// M5 Pro Micro-Profiler across W in {1, 6, 12, 18} independent OS worker processes.
// Measures sustained aggregate n_executed/s and peak RSS per substrate.

struct BenchRow {
    std::string substrate;
    uint32_t N_or_V{0};
    int W{1};
    double wall_sec{0.0};
    uint64_t total_exec{0};
    double agg_exec_per_sec{0.0};
    double per_worker_exec_per_sec{0.0};
    double peak_total_rss_gib{0.0};
};

static double pid_rss_gib(pid_t pid) {
    struct proc_taskinfo pti{};
    if (proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &pti, sizeof(pti)) <= 0) return 0.0;
    return double(pti.pti_resident_size) / (1024.0 * 1024.0 * 1024.0);
}

static uint64_t read_n_exec(const std::string& summary_path) {
    std::ifstream ifs(summary_path);
    std::string line;
    while (std::getline(ifs, line)) {
        auto pos = line.find("\"n_executed\":");
        if (pos != std::string::npos) {
            return std::stoull(line.substr(pos + 13));
        }
    }
    return 0;
}

static BenchRow run_parallel_bench(const std::string& worker_bin, const std::string& tmp_dir,
                                   const std::string& sub, uint32_t N_or_V, uint32_t D_or_P,
                                   int W, double duration_sec) {
    BenchRow br;
    br.substrate = sub;
    br.N_or_V = N_or_V;
    br.W = W;

    std::vector<pid_t> pids;
    std::vector<std::string> tids;
    double t0 = monotonic_now_sec();

    for (int i = 0; i < W; ++i) {
        std::string tid = "bench_" + sub + "_W" + std::to_string(W) + "_" + std::to_string(i);
        tids.push_back(tid);
        pid_t pid = ::fork();
        if (pid == 0) {
            std::vector<std::string> argv_s = {
                worker_bin,
                "--substrate", sub,
                "--variant", "default",
                "--input-mode", "driven_M1",
                "--task-id", tid,
                "--artifact-dir", tmp_dir,
                "--n", std::to_string(N_or_V),
                "--d", std::to_string(D_or_P),
                "--seed", std::to_string(7 + i),
                "--cond-id", "777",
                "--e-target", "100000000000",
                "--t-horizon", "1000000.0",
                "--max-wall-sec", std::to_string(duration_sec),
                "--no-milestones"
            };
            std::vector<char*> cargv;
            for (auto& s : argv_s) cargv.push_back(s.data());
            cargv.push_back(nullptr);
            ::execv(worker_bin.c_str(), cargv.data());
            ::_exit(127);
        } else if (pid > 0) {
            pids.push_back(pid);
        }
    }

    int alive = static_cast<int>(pids.size());
    std::vector<bool> done(pids.size(), false);
    while (alive > 0) {
        double sum_rss = 0.0;
        for (size_t i = 0; i < pids.size(); ++i) {
            if (done[i]) continue;
            int wst = 0;
            pid_t r = ::waitpid(pids[i], &wst, WNOHANG);
            if (r > 0) {
                done[i] = true;
                alive--;
            } else {
                sum_rss += pid_rss_gib(pids[i]);
            }
        }
        if (sum_rss > br.peak_total_rss_gib) br.peak_total_rss_gib = sum_rss;
        ::usleep(100000);
    }

    br.wall_sec = monotonic_now_sec() - t0;
    for (const auto& tid : tids) {
        br.total_exec += read_n_exec(tmp_dir + "/" + tid + "/summary.json");
    }
    br.agg_exec_per_sec = double(br.total_exec) / std::max(0.01, br.wall_sec);
    br.per_worker_exec_per_sec = br.agg_exec_per_sec / double(W);
    std::cout << "[BENCH] " << sub << " N/V=" << N_or_V << " W=" << W
              << " agg=" << (br.agg_exec_per_sec / 1e6) << "M/s"
              << " per_w=" << (br.per_worker_exec_per_sec / 1e6) << "M/s"
              << " peak_rss=" << br.peak_total_rss_gib << " GiB\n";
    return br;
}

int main(int argc, char** argv) {
    std::string worker_bin = "./build/exp0008_worker";
    std::string out_json = "configs/m5pro_profile.json";
    double per_point_sec = 6.0;

    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--worker-bin" && i + 1 < argc) worker_bin = argv[++i];
        else if (k == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (k == "--sec" && i + 1 < argc) per_point_sec = std::stod(argv[++i]);
    }

    std::string tmp_dir = "/tmp/exp0008_bench_" + std::to_string(::getpid());
    std::filesystem::create_directories(tmp_dir);

    std::vector<int> ws{1, 6, 12, 18};
    std::vector<BenchRow> rows;
    for (int w : ws) rows.push_back(run_parallel_bench(worker_bin, tmp_dir, "seprs", 10000, 16, w, per_point_sec));
    for (int w : ws) rows.push_back(run_parallel_bench(worker_bin, tmp_dir, "hpf", 1000, 16, w, per_point_sec));
    for (int w : ws) rows.push_back(run_parallel_bench(worker_bin, tmp_dir, "c3", 64, 64, w, per_point_sec));

    std::filesystem::remove_all(tmp_dir);

    std::ostringstream js;
    js << "{\n  \"host\": \"Apple_M5_Pro_18core_64GiB\",\n  \"per_point_sec\": " << per_point_sec << ",\n  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        js << "    {\"substrate\":\"" << r.substrate << "\",\"N_or_V\":" << r.N_or_V
           << ",\"W\":" << r.W << ",\"wall_sec\":" << r.wall_sec
           << ",\"total_exec\":" << r.total_exec
           << ",\"agg_exec_per_sec\":" << r.agg_exec_per_sec
           << ",\"per_worker_exec_per_sec\":" << r.per_worker_exec_per_sec
           << ",\"peak_total_rss_gib\":" << r.peak_total_rss_gib << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::string s = js.str();
    atomic_write_bytes(out_json, s.data(), s.size());
    return 0;
}
