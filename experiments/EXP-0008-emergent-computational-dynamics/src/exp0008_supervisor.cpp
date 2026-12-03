#include "common.hpp"

#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <libproc.h>
#include <mach/mach.h>
#include <map>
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
    std::string root_task_id;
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
    // R1/PI#1 Lawful continuation fields (same state, same root_task_id)
    std::string resume_ckpt{};
    int extension_idx{0};
    int segment_idx{0};
};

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
        t.root_task_id = t.task_id;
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
    vm_size_t page_size = 0;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        uint64_t avail_pages = uint64_t(vm_stat.free_count) + uint64_t(vm_stat.inactive_count) + uint64_t(vm_stat.speculative_count);
        hm.free_ram_gib = double(avail_pages) * double(page_size) / (1024.0 * 1024.0 * 1024.0);
    }
    xsw_usage xsw{};
    size_t len = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &len, nullptr, 0) == 0) {
        hm.swap_used_mb = double(xsw.xsu_used) / (1024.0 * 1024.0);
    }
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
    int max_workers = 12;
    double max_ram_frac = 0.60;
    double max_ram_gib = 38.4;
    double max_swap_growth_mb = 256.0;
    double min_free_disk_gib = 10.0;
    int64_t deadline_epoch = 0;
    double deadline_seconds = 0.0;
    int max_extensions = 12; // lawful same-state continuation rounds per arm while quota remains
    double share_seprs = 0.33, share_hpf = 0.33, share_c3 = 0.34;
    int poll_ms = 500;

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
        else if (k == "--max-extensions") max_extensions = std::stoi(next());
        else if (k == "--poll-ms") poll_ms = std::max(50, std::stoi(next()));
        else if (k == "--arm-shares") {
            std::string s = next();
            std::replace(s.begin(), s.end(), ',', ' ');
            std::istringstream iss(s);
            double a = 36, b = 32, c = 32;
            if (iss >> a >> b >> c) {
                double tot = a + b + c;
                if (tot > 0) { share_seprs = a / tot; share_hpf = b / tot; share_c3 = c / tot; }
            }
        }
    }

    if (task_list_path.empty() || artifact_dir.empty()) {
        std::cerr << "Usage: exp0008_supervisor --tasks <tsv> --artifact-dir <dir> [--workers W] [--deadline-seconds S]\n";
        return 2;
    }

    std::filesystem::create_directories(artifact_dir);
    auto all_tasks = load_task_list(task_list_path);

    // Per-arm queues (R1 budget-aware scheduling: never let one fast-finishing arm starve its quota!)
    std::vector<TaskSpec> long_q;
    std::map<std::string, std::vector<TaskSpec>> arm_main_q;
    std::map<std::string, std::vector<TaskSpec>> arm_reserve_q;
    std::map<std::string, size_t> arm_main_idx{{"seprs", 0}, {"hpf", 0}, {"c3", 0}};
    std::map<std::string, size_t> arm_res_idx{{"seprs", 0}, {"hpf", 0}, {"c3", 0}};

    for (const auto& t : all_tasks) {
        if (t.is_reallocation_reserve) arm_reserve_q[t.substrate].push_back(t);
        else if (t.is_long_reserved) long_q.push_back(t);
        else arm_main_q[t.substrate].push_back(t);
    }

    size_t long_idx = 0;
    const double sup_start_mono = monotonic_now_sec();
    const int64_t sup_start_epoch = unix_now_sec();
    const double budget_sec = (deadline_epoch > 0)
        ? double(std::max<int64_t>(5, deadline_epoch - sup_start_epoch))
        : (deadline_seconds > 0.0 ? deadline_seconds : 18000.0);
    const double hard_deadline_mono = sup_start_mono + budget_sec;

    const double total_target_wsec = budget_sec * double(max_workers) * 0.92;
    std::map<std::string, double> arm_quota_wsec{
        {"seprs", total_target_wsec * share_seprs},
        {"hpf", total_target_wsec * share_hpf},
        {"c3", total_target_wsec * share_c3}
    };
    std::map<std::string, double> arm_realized_wsec{{"seprs", 0.0}, {"hpf", 0.0}, {"c3", 0.0}};

    HostMetrics baseline_host = sample_host(artifact_dir);
    std::ofstream ev_log(artifact_dir + "/campaign_events.jsonl", std::ios::out | std::ios::app);
    auto log_event = [&](const std::string& kind, const std::string& detail) {
        ev_log << "{\"ts\":" << unix_now_sec() << ",\"elapsed_s\":" << (monotonic_now_sec() - sup_start_mono)
               << ",\"event\":\"" << kind << "\",\"detail\":\"" << json_escape(detail) << "\"}\n";
        ev_log.flush();
    };

    log_event("SUPERVISOR_START", "workers=" + std::to_string(max_workers) +
              " budget_s=" + std::to_string(budget_sec) +
              " quotas(s/h/c)=" + std::to_string(arm_quota_wsec["seprs"]) + "/" +
              std::to_string(arm_quota_wsec["hpf"]) + "/" + std::to_string(arm_quota_wsec["c3"]));

    std::vector<ActiveWorker> active;
    std::vector<CompletedRecord> completed;
    bool paused_pressure = false;
    bool sent_deadline_sigterm = false;
    uint64_t continuation_count = 0;
    uint64_t extinction_realloc_count = 0;

    auto spawn_worker = [&](const TaskSpec& t) {
        double rem_sec = std::max(2.0, hard_deadline_mono - monotonic_now_sec() - 5.0);
        double w_cap = std::min(t.max_wall_sec, rem_sec);

        pid_t pid = ::fork();
        if (pid == 0) {
            std::vector<std::string> argv_s = {
                worker_bin,
                "--substrate", t.substrate,
                "--variant", t.variant,
                "--input-mode", t.input_mode,
                "--task-id", t.task_id,
                "--root-task-id", t.root_task_id,
                "--segment-idx", std::to_string(t.segment_idx),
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
            if (!t.resume_ckpt.empty()) {
                argv_s.push_back("--resume-ckpt");
                argv_s.push_back(t.resume_ckpt);
            }
            std::vector<char*> cargv;
            for (auto& s : argv_s) cargv.push_back(s.data());
            cargv.push_back(nullptr);
            ::execv(worker_bin.c_str(), cargv.data());
            ::_exit(127);
        } else if (pid > 0) {
            active.push_back(ActiveWorker{pid, t, monotonic_now_sec(), 0.0});
            log_event("WORKER_START", t.task_id + " (" + t.priority_group + " " + t.substrate +
                      " ext=" + std::to_string(t.extension_idx) + ")");
        }
    };

    // Helper: pick next arm with largest remaining fractional quota shortfall, accounting for
    // planned duration of active slots so no single arm oversubscribes at launch (PI #1).
    auto pick_next_arm_task = [&](TaskSpec& out) -> bool {
        if (long_idx < long_q.size()) {
            out = long_q[long_idx++];
            return true;
        }
        double now = monotonic_now_sec();
        double rem_deadline = std::max(5.0, hard_deadline_mono - now);
        std::map<std::string, double> committed{
            {"seprs", arm_realized_wsec["seprs"]},
            {"hpf", arm_realized_wsec["hpf"]},
            {"c3", arm_realized_wsec["c3"]}
        };
        for (const auto& w : active) {
            double elapsed = now - w.start_mono;
            double planned = std::min(w.spec.max_wall_sec, rem_deadline);
            committed[w.spec.substrate] += std::max(elapsed, planned);
        }

        std::vector<std::string> arms{"seprs", "hpf", "c3"};
        std::sort(arms.begin(), arms.end(), [&](const std::string& a, const std::string& b) {
            double frac_a = (arm_quota_wsec[a] - committed[a]) / std::max(1.0, arm_quota_wsec[a]);
            double frac_b = (arm_quota_wsec[b] - committed[b]) / std::max(1.0, arm_quota_wsec[b]);
            return frac_a > frac_b;
        });

        for (const auto& sub : arms) {
            if (arm_main_idx[sub] < arm_main_q[sub].size()) {
                out = arm_main_q[sub][arm_main_idx[sub]++];
                return true;
            }
            if (arm_res_idx[sub] < arm_reserve_q[sub].size()) {
                out = arm_reserve_q[sub][arm_res_idx[sub]++];
                return true;
            }
        }
        return false;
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
                TaskSpec finished = active[i].spec;
                std::string ckpt_path = artifact_dir + "/" + finished.task_id + "/ckpt_final.bin";
                std::string st_str = read_status_from_summary(artifact_dir + "/" + finished.task_id + "/summary.json");
                arm_realized_wsec[finished.substrate] += wsec;
                completed.push_back(CompletedRecord{finished, code, wsec, active[i].peak_rss_gib, st_str});
                log_event("WORKER_DONE", finished.task_id + " status=" + st_str + " exit=" + std::to_string(code) +
                          " wall_s=" + std::to_string(wsec));

                if (!deadline_hit) {
                    bool certified_early = (st_str == "ABSORBING_EXTINCTION" || st_str == "PROVEN_FIXED_POINT" ||
                                            st_str == "PROVEN_CYCLE" || st_str == "INVALID_NUMERIC" || st_str == "RESOURCE_LIMIT");
                    if (certified_early) {
                        if (arm_res_idx[finished.substrate] < arm_reserve_q[finished.substrate].size()) {
                            arm_main_q[finished.substrate].push_back(arm_reserve_q[finished.substrate][arm_res_idx[finished.substrate]++]);
                            extinction_realloc_count++;
                            log_event("FIFO_EXTINCTION_REALLOC", finished.substrate + " pulled reserve seed after " + st_str);
                        }
                    } else if (st_str == "ADMINISTRATIVE_CENSOR" &&
                               arm_realized_wsec[finished.substrate] < arm_quota_wsec[finished.substrate] &&
                               finished.segment_idx < max_extensions &&
                               std::filesystem::exists(ckpt_path)) {
                        // PI #1 Segment wall-cap continuation: NOT lifetime termination!
                        // Resume exact full state with same root_task_id, same t_horizon & E_target.
                        TaskSpec cont = finished;
                        cont.segment_idx = finished.segment_idx + 1;
                        cont.task_id = finished.root_task_id + "_seg" + std::to_string(cont.segment_idx);
                        cont.resume_ckpt = ckpt_path;
                        cont.is_long_reserved = false;
                        arm_main_q[finished.substrate].push_back(cont);
                        continuation_count++;
                        log_event("SEGMENT_WALLCAP_CONTINUATION", cont.task_id + " root=" + cont.root_task_id +
                                  " seg=" + std::to_string(cont.segment_idx));
                    } else if (st_str == "COMPLETED_BUDGET" &&
                               finished.variant.find("seeded_silence") == std::string::npos &&
                               arm_realized_wsec[finished.substrate] < arm_quota_wsec[finished.substrate] &&
                               finished.extension_idx < max_extensions &&
                               std::filesystem::exists(ckpt_path)) {
                        // R1/PI#1 Lawful same-state horizon continuation: arm finished early with remaining quota!
                        // Extend horizon & E_target deterministically without resetting state or selecting by score.
                        TaskSpec cont = finished;
                        cont.extension_idx = finished.extension_idx + 1;
                        cont.segment_idx = finished.segment_idx + 1;
                        cont.task_id = finished.root_task_id + "_seg" + std::to_string(cont.segment_idx);
                        cont.resume_ckpt = ckpt_path;
                        cont.t_horizon = finished.t_horizon * 2.0;
                        cont.E_target = finished.E_target * 2ULL;
                        cont.is_long_reserved = false;
                        arm_main_q[finished.substrate].push_back(cont);
                        continuation_count++;
                        log_event("QUOTA_LAWFUL_CONTINUATION", cont.task_id + " root=" + cont.root_task_id +
                                  " new_horizon=" + std::to_string(cont.t_horizon));
                    }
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
            ::usleep(static_cast<useconds_t>(poll_ms * 1000));
            continue;
        }

        // 3. Host resource safety guardrails
        HostMetrics hm = sample_host(artifact_dir);
        double total_rss = 0.0;
        for (const auto& w : active) total_rss += get_pid_rss_gib(w.pid);
        double swap_growth = std::max(0.0, hm.swap_used_mb - baseline_host.swap_used_mb);
        double dyn_ram_cap = std::min(max_ram_gib, max_ram_frac * (hm.free_ram_gib + total_rss));
        bool pressure = (total_rss > dyn_ram_cap) || (swap_growth > max_swap_growth_mb) || (hm.free_disk_gib < min_free_disk_gib);
        if (pressure && !paused_pressure) {
            paused_pressure = true;
            log_event("RESOURCE_PRESSURE_PAUSE", "rss=" + std::to_string(total_rss) + " swap_growth=" + std::to_string(swap_growth));
        } else if (!pressure && paused_pressure && total_rss < 0.85 * dyn_ram_cap && swap_growth < 0.85 * max_swap_growth_mb) {
            paused_pressure = false;
            log_event("RESOURCE_PRESSURE_RESUME", "Resource pressure cleared");
        }

        // 4. Spawn workers according to arm quota shortfall
        while (!paused_pressure && static_cast<int>(active.size()) < max_workers) {
            TaskSpec next_t;
            if (!pick_next_arm_task(next_t)) break;
            spawn_worker(next_t);
        }

        if (active.empty()) {
            TaskSpec dummy;
            bool any_left = (long_idx < long_q.size());
            for (const auto& s : {"seprs", "hpf", "c3"}) {
                if (arm_main_idx[s] < arm_main_q[s].size() || arm_res_idx[s] < arm_reserve_q[s].size()) any_left = true;
            }
            if (!any_left) break;
        }
        ::usleep(static_cast<useconds_t>(poll_ms * 1000));
    }

    // Aggregate unique lifetimes by root_task_id (PI #1: extensions/segments are NOT independent replicates!)
    struct LifetimeAgg {
        std::string root_task_id;
        std::string latest_task_id;
        std::string substrate;
        std::string variant;
        int segments{0};
        double total_wall_sec{0.0};
        std::string final_status;
    };
    std::map<std::string, LifetimeAgg> lifetimes;
    for (const auto& c : completed) {
        auto& lt = lifetimes[c.spec.root_task_id];
        lt.root_task_id = c.spec.root_task_id;
        lt.latest_task_id = c.spec.task_id;
        lt.substrate = c.spec.substrate;
        lt.variant = c.spec.variant;
        lt.segments++;
        lt.total_wall_sec += c.wall_sec;
        lt.final_status = c.status_str;
    }

    double total_wall = monotonic_now_sec() - sup_start_mono;
    std::ostringstream js;
    js << "{\n"
       << "  \"total_wall_sec\": " << safe_num(total_wall) << ",\n"
       << "  \"max_workers\": " << max_workers << ",\n"
       << "  \"completed_segments\": " << completed.size() << ",\n"
       << "  \"unique_lifetimes_count\": " << lifetimes.size() << ",\n"
       << "  \"continuation_count\": " << continuation_count << ",\n"
       << "  \"extinction_realloc_count\": " << extinction_realloc_count << ",\n"
       << "  \"arm_quota_wsec\": {\"seprs\":" << arm_quota_wsec["seprs"]
       << ",\"hpf\":" << arm_quota_wsec["hpf"] << ",\"c3\":" << arm_quota_wsec["c3"] << "},\n"
       << "  \"arm_realized_wsec\": {\"seprs\":" << arm_realized_wsec["seprs"]
       << ",\"hpf\":" << arm_realized_wsec["hpf"] << ",\"c3\":" << arm_realized_wsec["c3"] << "},\n"
       << "  \"unique_lifetimes\": [\n";
    {
        size_t idx_l = 0;
        for (const auto& [k, lt] : lifetimes) {
            js << "    {\"root_task_id\":\"" << json_escape(lt.root_task_id)
               << "\",\"latest_task_id\":\"" << json_escape(lt.latest_task_id)
               << "\",\"substrate\":\"" << json_escape(lt.substrate)
               << "\",\"variant\":\"" << json_escape(lt.variant)
               << "\",\"segments\":" << lt.segments
               << ",\"total_wall_sec\":" << safe_num(lt.total_wall_sec)
               << ",\"final_status\":\"" << json_escape(lt.final_status) << "\"}"
               << (++idx_l < lifetimes.size() ? "," : "") << "\n";
        }
    }
    js << "  ],\n"
       << "  \"tasks\": [\n";
    for (size_t i = 0; i < completed.size(); ++i) {
        const auto& c = completed[i];
        js << "    {\"task_id\":\"" << json_escape(c.spec.task_id)
           << "\",\"root_task_id\":\"" << json_escape(c.spec.root_task_id)
           << "\",\"priority_group\":\"" << json_escape(c.spec.priority_group)
           << "\",\"substrate\":\"" << json_escape(c.spec.substrate)
           << "\",\"variant\":\"" << json_escape(c.spec.variant)
           << "\",\"segment_idx\":" << c.spec.segment_idx
           << ",\"extension_idx\":" << c.spec.extension_idx
           << ",\"exit_code\":" << c.exit_code
           << ",\"status\":\"" << json_escape(c.status_str)
           << "\",\"wall_sec\":" << safe_num(c.wall_sec)
           << ",\"peak_rss_gib\":" << safe_num(c.peak_rss_gib) << "}"
           << (i + 1 < completed.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::string out_s = js.str();
    atomic_write_bytes(artifact_dir + "/campaign_summary.json", out_s.data(), out_s.size());
    log_event("SUPERVISOR_DONE", "completed=" + std::to_string(completed.size()) +
              " continuations=" + std::to_string(continuation_count) +
              " ext_reallocs=" + std::to_string(extinction_realloc_count));
    return 0;
}
