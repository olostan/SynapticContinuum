#include "common.hpp"

#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <libproc.h>
#include <mach/mach.h>
#include <sstream>
#include <string>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace exp0008;

static volatile sig_atomic_t g_sup_stop = 0;
static void on_sup_sig(int) { g_sup_stop = 1; }

struct TaskSpec {
    std::string task_id;
    std::string priority_group;
    std::string substrate;
    std::string variant;
    std::string input_mode;
    uint32_t N_or_V{1000};
    uint32_t D_or_Pmax{16};
    uint64_t root_seed{101};
    uint64_t cond_id{0};
    uint64_t E_target{1000000};
    double t_horizon{5000.0};
    double max_wall_sec{3600.0};
    double cusum_thresh{8.0};
    double kl_thresh{0.45};
    bool is_long_reserved{false};
    bool is_reallocation_reserve{false};
};

// Minimal TSV task-list parser (locked_campaign.tsv written by Phase 1 profiler)
static std::vector<TaskSpec> load_task_list(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open campaign task list: " + path);
    std::vector<TaskSpec> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        TaskSpec t;
        int long_f = 0, res_f = 0;
        if (!(iss >> t.task_id >> t.priority_group >> t.substrate >> t.variant >> t.input_mode
                  >> t.N_or_V >> t.D_or_Pmax >> t.root_seed >> t.cond_id >> t.E_target
                  >> t.t_horizon >> t.max_wall_sec >> t.cusum_thresh >> t.kl_thresh
                  >> long_f >> res_f)) {
            continue;
        }
        t.is_long_reserved = (long_f != 0);
        t.is_reallocation_reserve = (res_f != 0);
        out.push_back(t);
    }
    return out;
}

struct HostMetrics {
    double free_ram_gib{0.0};
    double swap_used_mb{0.0};
    double free_disk_gib{0.0};
};

static HostMetrics sample_host(const std::string& artifact_dir) {
    HostMetrics hm;
    // Free + inactive memory via Mach VM stats
    vm_size_t page_size = 0;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        uint64_t avail_pages = uint64_t(vm_stat.free_count) + uint64_t(vm_stat.inactive_count) + uint64_t(vm_stat.speculative_count);
        hm.free_ram_gib = double(avail_pages) * double(page_size) / (1024.0 * 1024.0 * 1024.0);
    }
    // Swap usage via sysctl
    xsw_usage xsw{};
    size_t len = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &len, nullptr, 0) == 0) {
        hm.swap_used_mb = double(xsw.xsu_used) / (1024.0 * 1024.0);
    }
    // Free disk space
    struct statvfs st{};
    if (statvfs(artifact_dir.c_str(), &st) == 0) {
        hm.free_disk_gib = double(st.f_bavail) * double(st.f_frsize) / (1024.0 * 1024.0 * 1024.0);
    }
    return hm;
}

static double get_pid_rss_gib(pid_t pid) {
    struct proc_taskinfo pti{};
    int ret = proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &pti, sizeof(pti));
    if (ret <= 0) return 0.0;
    return double(pti.pti_resident_size) / (1024.0 * 1024.0 * 1024.0);
}

struct ActiveWorker {
    pid_t pid{-1};
    TaskSpec spec;
    double start_mono{0.0};
    double peak_rss_gib{0.0};
};

struct CompletedRecord {
    TaskSpec spec;
    int exit_code{0};
    double wall_sec{0.0};
    double peak_rss_gib{0.0};
    std::string status_str{"UNKNOWN"};
};

static std::string read_status_from_summary(const std::string& summary_path) {
    std::ifstream ifs(summary_path);
    if (!ifs) return "MISSING_SUMMARY";
    std::string line;
    while (std::getline(ifs, line)) {
        auto pos = line.find("\"status\":");
        if (pos != std::string::npos) {
            auto q1 = line.find('"', pos + 9);
            auto q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) {
                return line.substr(q1 + 1, q2 - q1 - 1);
            }
        }
    }
    return "UNKNOWN";
}

int main(int argc, char** argv) {
    std::signal(SIGTERM, on_sup_sig);
    std::signal(SIGINT, on_sup_sig);

    std::string task_list_path;
    std::string worker_bin{"./build/exp0008_worker"};
    std::string artifact_dir;
    std::string git_sha{"unknown"};
    int max_workers = 8;
    double max_ram_frac = 0.60;
    double max_ram_gib = 38.4;
    double max_swap_growth_mb = 256.0;
    double min_free_disk_gib = 10.0;
    int64_t deadline_epoch = 0;
    double deadline_seconds = 0.0;

    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing arg for " + k);
            return argv[++i];
        };
        if (k == "--tasks") task_list_path = next();
        else if (k == "--worker-bin") worker_bin = next();
        else if (k == "--artifact-dir") artifact_dir = next();
        else if (k == "--git-sha") git_sha = next();
        else if (k == "--workers") max_workers = std::min(18, std::max(1, std::stoi(next())));
        else if (k == "--max-ram-frac") max_ram_frac = std::stod(next());
        else if (k == "--max-ram-gib") max_ram_gib = std::stod(next());
        else if (k == "--max-swap-mb") max_swap_growth_mb = std::stod(next());
        else if (k == "--min-disk-gib") min_free_disk_gib = std::stod(next());
        else if (k == "--deadline-epoch") deadline_epoch = std::stoll(next());
        else if (k == "--deadline-seconds") deadline_seconds = std::stod(next());
    }

    if (task_list_path.empty() || artifact_dir.empty()) {
        std::cerr << "Usage: exp0008_supervisor --tasks <tsv> --artifact-dir <dir> [--workers W] [--deadline-seconds S | --deadline-epoch E]\n";
        return 2;
    }

    std::filesystem::create_directories(artifact_dir);
    auto all_tasks = load_task_list(task_list_path);

    // Partition into: (1) reserved long-lifetime queue (launched immediately at start!), (2) primary FIFO queue, (3) deterministic reallocation reserve queue
    std::vector<TaskSpec> long_q, main_q, reserve_q;
    for (const auto& t : all_tasks) {
        if (t.is_reallocation_reserve) reserve_q.push_back(t);
        else if (t.is_long_reserved) long_q.push_back(t);
        else main_q.push_back(t);
    }

    size_t long_idx = 0, main_idx = 0, reserve_idx = 0;
    const double sup_start_mono = monotonic_now_sec();
    const int64_t sup_start_epoch = unix_now_sec();
    double hard_deadline_mono = (deadline_epoch > 0)
        ? (sup_start_mono + double(std::max<int64_t>(10, deadline_epoch - sup_start_epoch)))
        : (sup_start_mono + (deadline_seconds > 0.0 ? deadline_seconds : 18000.0));

    HostMetrics baseline_host = sample_host(artifact_dir);
    std::ofstream ev_log(artifact_dir + "/campaign_events.jsonl", std::ios::out | std::ios::app);
    auto log_event = [&](const std::string& kind, const std::string& detail) {
        ev_log << "{\"ts\":" << unix_now_sec() << ",\"elapsed_s\":" << (monotonic_now_sec() - sup_start_mono)
               << ",\"event\":\"" << kind << "\",\"detail\":\"" << json_escape(detail) << "\"}\n";
        ev_log.flush();
    };

    log_event("SUPERVISOR_START", "workers=" + std::to_string(max_workers) +
              " long_tasks=" + std::to_string(long_q.size()) +
              " main_tasks=" + std::to_string(main_q.size()) +
              " reserve_tasks=" + std::to_string(reserve_q.size()) +
              " baseline_swap_mb=" + std::to_string(baseline_host.swap_used_mb) +
              " free_disk_gib=" + std::to_string(baseline_host.free_disk_gib));

    std::vector<ActiveWorker> active;
    std::vector<CompletedRecord> completed;
    bool paused_pressure = false;
    bool sent_deadline_sigterm = false;

    auto spawn_worker = [&](const TaskSpec& t) {
        double rem_sec = std::max(5.0, hard_deadline_mono - monotonic_now_sec() - 10.0);
        double w_cap = std::min(t.max_wall_sec, rem_sec);

        pid_t pid = ::fork();
        if (pid == 0) {
            std::vector<std::string> argv_s = {
                worker_bin,
                "--substrate", t.substrate,
                "--variant", t.variant,
                "--input-mode", t.input_mode,
                "--task-id", t.task_id,
                "--priority-group", t.priority_group,
                "--artifact-dir", artifact_dir,
                "--git-sha", git_sha,
                "--n", std::to_string(t.N_or_V),
                "--d", std::to_string(t.D_or_Pmax),
                "--seed", std::to_string(t.root_seed),
                "--cond-id", std::to_string(t.cond_id),
                "--e-target", std::to_string(t.E_target),
                "--t-horizon", std::to_string(t.t_horizon),
                "--max-wall-sec", std::to_string(w_cap),
                "--cusum-thresh", std::to_string(t.cusum_thresh),
                "--kl-thresh", std::to_string(t.kl_thresh)
            };
            std::vector<char*> cargv;
            for (auto& s : argv_s) cargv.push_back(s.data());
            cargv.push_back(nullptr);
            ::execv(worker_bin.c_str(), cargv.data());
            ::_exit(127);
        } else if (pid > 0) {
            active.push_back(ActiveWorker{pid, t, monotonic_now_sec(), 0.0});
            log_event("WORKER_START", t.task_id + " (" + t.priority_group + " " + t.substrate + " " + t.variant + " seed=" + std::to_string(t.root_seed) + ")");
        }
    };

    while (true) {
        double now = monotonic_now_sec();
        bool deadline_hit = (now >= hard_deadline_mono) || (g_sup_stop != 0);

        // 1. Reap finished workers
        for (size_t i = 0; i < active.size(); ) {
            int wstatus = 0;
            pid_t r = ::waitpid(active[i].pid, &wstatus, WNOHANG);
            if (r > 0) {
                int code = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1;
                double wsec = now - active[i].start_mono;
                std::string st_str = read_status_from_summary(artifact_dir + "/" + active[i].spec.task_id + "/summary.json");
                completed.push_back(CompletedRecord{active[i].spec, code, wsec, active[i].peak_rss_gib, st_str});
                log_event("WORKER_DONE", active[i].spec.task_id + " status=" + st_str + " wall_s=" + std::to_string(wsec) + " rss_gib=" + std::to_string(active[i].peak_rss_gib));

                // Deterministic FIFO reallocation: if terminated early via certified breaker, pull next unstarted reserve seed if available
                bool certified_early = (st_str == "ABSORBING_EXTINCTION" || st_str == "PROVEN_FIXED_POINT" ||
                                        st_str == "PROVEN_CYCLE" || st_str == "INVALID_NUMERIC" || st_str == "RESOURCE_LIMIT");
                if (certified_early && !deadline_hit && reserve_idx < reserve_q.size()) {
                    main_q.push_back(reserve_q[reserve_idx++]);
                    log_event("FIFO_REALLOCATE", "Queued reserve task due to " + st_str + " on " + active[i].spec.task_id);
                }

                active.erase(active.begin() + static_cast<ptrdiff_t>(i));
            } else {
                double rss = get_pid_rss_gib(active[i].pid);
                if (rss > active[i].peak_rss_gib) active[i].peak_rss_gib = rss;
                ++i;
            }
        }

        // 2. Check deadline / graceful SIGTERM
        if (deadline_hit) {
            if (!sent_deadline_sigterm && !active.empty()) {
                log_event("DEADLINE_SIGTERM", "Sending SIGTERM to " + std::to_string(active.size()) + " active workers");
                for (const auto& w : active) ::kill(w.pid, SIGTERM);
                sent_deadline_sigterm = true;
            }
            if (active.empty()) break;
            if (now >= hard_deadline_mono + 25.0) {
                log_event("DEADLINE_SIGKILL", "Grace period elapsed; sending SIGKILL");
                for (const auto& w : active) ::kill(w.pid, SIGKILL);
                break;
            }
            ::sleep(1);
            continue;
        }

        // 3. Sample host guardrails (RAM, swap growth, free disk)
        HostMetrics hm = sample_host(artifact_dir);
        double total_rss = 0.0;
        for (const auto& w : active) total_rss += get_pid_rss_gib(w.pid);
        double swap_growth = std::max(0.0, hm.swap_used_mb - baseline_host.swap_used_mb);
        double dyn_ram_cap = std::min(max_ram_gib, max_ram_frac * (hm.free_ram_gib + total_rss));

        bool pressure = (total_rss > dyn_ram_cap) || (swap_growth > max_swap_growth_mb) || (hm.free_disk_gib < min_free_disk_gib);
        if (pressure && !paused_pressure) {
            paused_pressure = true;
            log_event("RESOURCE_PRESSURE_PAUSE", "total_rss=" + std::to_string(total_rss) +
                      " cap=" + std::to_string(dyn_ram_cap) + " swap_growth_mb=" + std::to_string(swap_growth) +
                      " disk_gib=" + std::to_string(hm.free_disk_gib));
        } else if (!pressure && paused_pressure && total_rss < 0.85 * dyn_ram_cap && swap_growth < 0.85 * max_swap_growth_mb) {
            paused_pressure = false;
            log_event("RESOURCE_PRESSURE_RESUME", "Resource pressure cleared");
        }

        // 4. Spawn new workers if slots available and not under pressure
        while (!paused_pressure && static_cast<int>(active.size()) < max_workers) {
            if (long_idx < long_q.size()) {
                spawn_worker(long_q[long_idx++]);
            } else if (main_idx < main_q.size()) {
                spawn_worker(main_q[main_idx++]);
            } else {
                break;
            }
        }

        // 5. Done when all queues exhausted and no active workers
        if (active.empty() && long_idx >= long_q.size() && main_idx >= main_q.size()) {
            break;
        }
        ::sleep(1);
    }

    // Write compact campaign_summary.json
    double total_wall = monotonic_now_sec() - sup_start_mono;
    std::ostringstream js;
    js << "{\n"
       << "  \"total_wall_sec\": " << safe_num(total_wall) << ",\n"
       << "  \"max_workers\": " << max_workers << ",\n"
       << "  \"planned_long\": " << long_q.size() << ",\n"
       << "  \"planned_main\": " << main_q.size() << ",\n"
       << "  \"reserve_used\": " << reserve_idx << ",\n"
       << "  \"completed_count\": " << completed.size() << ",\n"
       << "  \"unstarted_long\": " << (long_q.size() - long_idx) << ",\n"
       << "  \"unstarted_main\": " << (main_q.size() - main_idx) << ",\n"
       << "  \"tasks\": [\n";
    for (size_t i = 0; i < completed.size(); ++i) {
        const auto& c = completed[i];
        js << "    {\"task_id\":\"" << json_escape(c.spec.task_id)
           << "\",\"priority_group\":\"" << json_escape(c.spec.priority_group)
           << "\",\"substrate\":\"" << json_escape(c.spec.substrate)
           << "\",\"variant\":\"" << json_escape(c.spec.variant)
           << "\",\"input_mode\":\"" << json_escape(c.spec.input_mode)
           << "\",\"N_or_V\":" << c.spec.N_or_V
           << ",\"root_seed\":" << c.spec.root_seed
           << ",\"status\":\"" << json_escape(c.status_str)
           << "\",\"wall_sec\":" << safe_num(c.wall_sec)
           << ",\"peak_rss_gib\":" << safe_num(c.peak_rss_gib) << "}"
           << (i + 1 < completed.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::string out_s = js.str();
    atomic_write_bytes(artifact_dir + "/campaign_summary.json", out_s.data(), out_s.size());
    log_event("SUPERVISOR_DONE", "completed=" + std::to_string(completed.size()) + " wall_s=" + std::to_string(total_wall));
    return 0;
}
