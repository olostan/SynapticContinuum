// SynapticContinuum V4 — Vivarium-integrated living-loop runtime executable.
// Drives IBatchBackend (CPU/CUDA/Metal) via ContinuumEngine, emits atomic §3B telemetry
// JSON sidecars, and polls commands/*.cmd.json -> acks/*.ack.json.

#include "../backends/cpu_backend.hpp"
#include "../runtime/continuum_engine.hpp"

#ifdef V4_WITH_CUDA
#include "../backends/cuda_backend.hpp"
#endif
#ifdef V4_WITH_METAL
#include "../backends/metal_backend.hpp"
#endif

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop_requested{false};

void on_signal(int /*sig*/) { g_stop_requested.store(true); }

std::string now_utc_iso() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm gmt{};
    gmtime_r(&tt, &gmt);
    char buf[40];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &gmt);
    return std::string(buf);
}

std::string get_hostname() {
    char buf[128] = {0};
    if (gethostname(buf, sizeof(buf) - 1) == 0) return std::string(buf);
    return "unknown";
}

bool atomic_write_file(const fs::path& path, const std::string& content) {
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs) return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    return !ec;
}

std::string read_file_str(const fs::path& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void write_status_json(const fs::path& ind_dir,
                       const std::string& ind_id,
                       const std::string& state,
                       const std::string& host,
                       const v4::EngineMetrics& m,
                       const std::string& wall_utc) {
    std::ostringstream os;
    os << "{"
       << "\"individual_id\":\"" << ind_id << "\","
       << "\"state\":\"" << state << "\","
       << "\"host\":\"" << host << "\","
       << "\"pid\":" << static_cast<int>(getpid()) << ","
       << "\"last_heartbeat_utc\":\"" << wall_utc << "\","
       << "\"tick\":" << m.tick << ","
       << "\"finite_ok\":" << (m.finite_ok ? "true" : "false")
       << "}";
    atomic_write_file(ind_dir / "status.json", os.str());
}

void write_meta_if_missing(const fs::path& ind_dir,
                           const std::string& ind_id,
                           const std::string& host,
                           const std::string& backend,
                           const std::string& law_profile,
                           const std::string& wall_utc) {
    fs::path mp = ind_dir / "meta.json";
    if (fs::exists(mp)) return;
    std::ostringstream os;
    os << "{"
       << "\"individual_id\":\"" << ind_id << "\","
       << "\"host\":\"" << host << "\","
       << "\"backend\":\"" << backend << "\","
       << "\"substrate_name\":\"continuum_v4\","
       << "\"substrate_version\":\"v4.0\","
       << "\"law_profile\":\"" << law_profile << "\","
       << "\"created_utc\":\"" << wall_utc << "\""
       << "}";
    atomic_write_file(mp, os.str());
}

void write_telemetry_summary(const fs::path& ind_dir,
                             const v4::EngineMetrics& m,
                             const std::string& wall_utc) {
    std::ostringstream os;
    os << "{"
       << "\"updated_utc\":\"" << wall_utc << "\","
       << "\"last_record\":{"
       << "\"tick\":" << m.tick << ","
       << "\"wall_elapsed_sec\":" << (static_cast<double>(m.lifetime_ms) * 0.001) << ","
       << "\"finite_ok\":" << (m.finite_ok ? "true" : "false") << ","
       << "\"active_law\":\"" << m.law_profile_str << "\","
       << "\"mean_act\":" << m.mean_mode_dispersion << ","
       << "\"max_abs_act\":1.0,"
       << "\"quiet_frac\":" << (m.in_silence ? 1.0 : 0.0) << ","
       << "\"weight_norm\":0.0,"
       << "\"state_bytes\":" << (m.hot_bytes + m.warm_bytes + m.cold_bytes)
       << "}}";
    atomic_write_file(ind_dir / "telemetry_summary.json", os.str());
}

void poll_commands(const fs::path& ind_dir,
                   v4::ContinuumEngine& engine,
                   uint64_t lifetime_ms,
                   bool& should_stop) {
    fs::path cmd_dir = ind_dir / "commands";
    fs::path ack_dir = ind_dir / "acks";
    std::error_code ec;
    if (!fs::exists(cmd_dir, ec)) return;
    fs::create_directories(ack_dir, ec);

    for (const auto& entry : fs::directory_iterator(cmd_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.size() < 9 || fname.substr(fname.size() - 9) != ".cmd.json") continue;
        std::string stem = fname.substr(0, fname.size() - 9);
        fs::path ack_path = ack_dir / (stem + ".ack.json");
        if (fs::exists(ack_path, ec)) continue;

        std::string body = read_file_str(entry.path());
        std::string status = "ok";
        std::string detail = "handled";
        if (body.find("\"stop\"") != std::string::npos) {
            should_stop = true;
            detail = "stop_scheduled";
        } else if (body.find("\"checkpoint\"") != std::string::npos) {
            auto ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
            std::string ce;
            if (engine.save_checkpoint(ms, true, &ce)) {
                detail = "checkpoint_saved";
            } else {
                status = "skipped";
                detail = ce.empty() ? "no_ckpt_dir" : ce;
            }
        } else if (body.find("\"fork\"") != std::string::npos) {
            auto ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
            std::string fe;
            std::string fdir = (ind_dir / "fork_child_ckpt").string();
            if (engine.fork_lineage(fdir, "fork_child", ms, &fe)) {
                detail = "forked";
            } else {
                status = "error";
                detail = fe;
            }
        } else if (body.find("\"set_law\"") != std::string::npos) {
            v4::PredLaw pl = v4::PredLaw::P1;
            v4::SelLaw sl = v4::SelLaw::T1;
            v4::ContextLaw cl = v4::ContextLaw::C2_DIVERSE;
            bool a1 = (body.find("\"A0\"") == std::string::npos);
            v4::IndexMode im = v4::IndexMode::ON;
            if (body.find("\"P0\"") != std::string::npos) pl = v4::PredLaw::P0;
            else if (body.find("\"P2a\"") != std::string::npos) pl = v4::PredLaw::P2A;
            else if (body.find("\"P2b\"") != std::string::npos) pl = v4::PredLaw::P2B;
            if (body.find("\"T0\"") != std::string::npos) sl = v4::SelLaw::T0;
            if (body.find("\"C0\"") != std::string::npos) cl = v4::ContextLaw::C0_ENDPOINT;
            else if (body.find("\"C1\"") != std::string::npos) cl = v4::ContextLaw::C1_ANALOGUE;
            if (body.find("\"off\"") != std::string::npos) im = v4::IndexMode::OFF;
            else if (body.find("\"lag\"") != std::string::npos) im = v4::IndexMode::LAG;
            engine.set_law_override(pl, sl, cl, a1, im);
            detail = "law_updated";
        } else if (body.find("\"set_modulation\"") != std::string::npos) {
            float m[v4::V4_M_DIM] = {0, 0, 0, 0, 0, 0};
            if (body.find("high_explore") != std::string::npos) {
                m[1] = 0.8f; m[2] = 0.8f;
            } else if (body.find("low_explore") != std::string::npos) {
                m[1] = -0.8f; m[2] = -0.8f;
            }
            engine.set_modulation(m, lifetime_ms);
            detail = "modulation_updated";
        } else {
            status = "ignored";
            detail = "unknown_cmd";
        }

        std::ostringstream ack;
        ack << "{\"cmd_id\":\"" << stem << "\",\"status\":\"" << status
            << "\",\"detail\":\"" << detail << "\",\"utc\":\"" << now_utc_iso() << "\"}";
        atomic_write_file(ack_path, ack.str());
    }
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --backend cpu|cuda|metal   (default: cpu)\n"
              << "  --device N                 (default: 0)\n"
              << "  --vram-lease-mb M          (default: 0 = dynamic safe cap)\n"
              << "  --fixture PATH\n"
              << "  --individual-dir DIR\n"
              << "  --duration-sec SEC         (default: 10)\n"
              << "  --silence-after-sec SEC    (default: 0 = disabled)\n"
              << "  --silence-dur-sec SEC      (default: 0)\n"
              << "  --obs-interval-sec SEC     (default: 1.0)\n"
              << "  --no-telemetry\n"
              << "  --index-mode on|lag|off    (default: on)\n"
              << "  --pred-law P0|P1|P2a|P2b   (default: P1)\n"
              << "  --sel-law T0|T1            (default: T1)\n"
              << "  --context-law C0|C1|C2     (default: C2)\n"
              << "  --assoc-law A0|A1|A3       (default: A3)\n"
              << "  --rep-law H0|H1a|H1b       (default: H1a)\n"
              << "  --disp-law D0|D1           (default: D1)\n"
              << "  --mod-mode normal|fixed|shuffled (default: normal)\n"
              << "  --retention-policy R0|R1   (default: R1)\n"
              << "  --rdv-birth-dist FLOAT     (default: 0.08)\n"
              << "  --max-frontiers N          (default: 64)\n"
              << "  --host-id ID\n"
              << "  --ckpt-in DIR\n"
              << "  --ckpt-out DIR\n"
              << "  --ckpt-interval-sec SEC    (default: 45)\n"
              << "  --fork-from DIR\n"
              << "  --no-organs\n"
              << "  --no-e0\n"
              << "  --microscope-interval-sec SEC (default: 0 = OFF)\n"
              << "  --seed N                   (default: 42)\n"
              << "  --batch-target N           (default: 16)\n"
              << "  --max-steps N              (default: 0 = unlimited)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    v4::EngineConfig cfg;
    std::string ind_dir_str;
    double duration_sec = 10.0;
    double silence_after_sec = 0.0;
    double silence_dur_sec = 0.0;
    double obs_interval_sec = 1.0;
    bool no_telemetry = false;
    uint64_t max_steps = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << flag << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--backend") cfg.backend_name = need("--backend");
        else if (arg == "--device") cfg.device_index = std::stoi(need("--device"));
        else if (arg == "--vram-lease-mb") cfg.vram_lease_bytes = std::stoull(need("--vram-lease-mb")) * 1024ULL * 1024ULL;
        else if (arg == "--fixture") cfg.fixture_path = need("--fixture");
        else if (arg == "--individual-dir") ind_dir_str = need("--individual-dir");
        else if (arg == "--duration-sec") duration_sec = std::stod(need("--duration-sec"));
        else if (arg == "--silence-after-sec") silence_after_sec = std::stod(need("--silence-after-sec"));
        else if (arg == "--silence-dur-sec") silence_dur_sec = std::stod(need("--silence-dur-sec"));
        else if (arg == "--obs-interval-sec") obs_interval_sec = std::stod(need("--obs-interval-sec"));
        else if (arg == "--no-telemetry") no_telemetry = true;
        else if (arg == "--seed") cfg.seed = std::stoull(need("--seed"));
        else if (arg == "--batch-target") cfg.batch_target = static_cast<uint32_t>(std::stoul(need("--batch-target")));
        else if (arg == "--max-steps" || arg == "--max-ticks") max_steps = std::stoull(need(arg.c_str()));
        // Legacy vivarium launch compatibility aliases
        else if (arg == "--max-wall-sec") duration_sec = std::stod(need("--max-wall-sec"));
        else if (arg == "--telemetry-interval") obs_interval_sec = std::stod(need("--telemetry-interval"));
        else if (arg == "--mode") { (void)need(arg.c_str()); }
        else if (arg == "--ckpt-interval-sec") cfg.ckpt_interval_ms = static_cast<uint64_t>(std::stod(need("--ckpt-interval-sec")) * 1000.0);
        else if (arg == "--ckpt-in") cfg.ckpt_in_dir = need("--ckpt-in");
        else if (arg == "--ckpt-out") cfg.ckpt_out_dir = need("--ckpt-out");
        else if (arg == "--fork-from") cfg.fork_from_dir = need("--fork-from");
        else if (arg == "--no-organs") cfg.enable_organs = false;
        else if (arg == "--no-e0") cfg.enable_e0 = false;
        else if (arg == "--microscope-interval-sec") {
            cfg.microscope_interval_ms = static_cast<uint64_t>(std::stod(need("--microscope-interval-sec")) * 1000.0);
        }
        else if (arg == "--host-id") cfg.host_id = need("--host-id");
        else if (arg == "--rdv-birth-dist") cfg.rdv_birth_dist = std::stof(need("--rdv-birth-dist"));
        else if (arg == "--max-frontiers") cfg.max_frontiers = static_cast<uint32_t>(std::stoul(need("--max-frontiers")));
        else if (arg == "--rep-law") {
            std::string v = need("--rep-law");
            if (v == "H0") cfg.rep_mode = v4::HBasisMode::H0_ABSENT;
            else if (v == "H1b") cfg.rep_mode = v4::HBasisMode::H1B_MIXED_CONTRAST;
            else cfg.rep_mode = v4::HBasisMode::H1A_VARIANCE;
        } else if (arg == "--disp-law") {
            cfg.enable_d1 = (need("--disp-law") != "D0");
        } else if (arg == "--mod-mode") {
            std::string v = need("--mod-mode");
            if (v == "fixed") cfg.mod_mode = v4::ModMode::FIXED;
            else if (v == "shuffled") cfg.mod_mode = v4::ModMode::SHUFFLED;
            else cfg.mod_mode = v4::ModMode::NORMAL;
        } else if (arg == "--retention-policy") {
            cfg.retention_policy = (need("--retention-policy") == "R0")
                                       ? v4::RetentionPolicy::R0_RING
                                       : v4::RetentionPolicy::R1_STRATIFIED;
        }
        else if (arg == "--index-mode") {
            std::string v = need("--index-mode");
            if (v == "on") cfg.index_mode = v4::IndexMode::ON;
            else if (v == "lag") cfg.index_mode = v4::IndexMode::LAG;
            else if (v == "off") cfg.index_mode = v4::IndexMode::OFF;
        } else if (arg == "--pred-law") {
            std::string v = need("--pred-law");
            if (v == "P0") cfg.pred_law = v4::PredLaw::P0;
            else if (v == "P1") cfg.pred_law = v4::PredLaw::P1;
            else if (v == "P2a") cfg.pred_law = v4::PredLaw::P2A;
            else if (v == "P2b") cfg.pred_law = v4::PredLaw::P2B;
        } else if (arg == "--sel-law") {
            std::string v = need("--sel-law");
            cfg.sel_law = (v == "T0") ? v4::SelLaw::T0 : v4::SelLaw::T1;
        } else if (arg == "--context-law") {
            std::string v = need("--context-law");
            if (v == "C0") cfg.context_law = v4::ContextLaw::C0_ENDPOINT;
            else if (v == "C1") cfg.context_law = v4::ContextLaw::C1_ANALOGUE;
            else cfg.context_law = v4::ContextLaw::C2_DIVERSE;
        } else if (arg == "--assoc-law") {
            std::string v = need("--assoc-law");
            cfg.enable_a1 = (v != "A0");
            cfg.enable_a3 = (v == "A3");
        } else {
            std::cerr << "Unknown arg: " << arg << "\n";
            return 2;
        }
    }

    if (silence_after_sec > 0.0 && silence_dur_sec > 0.0) {
        cfg.silence_start_ms = static_cast<uint64_t>(silence_after_sec * 1000.0);
        cfg.silence_end_ms = static_cast<uint64_t>((silence_after_sec + silence_dur_sec) * 1000.0);
    }

    std::unique_ptr<v4::IBatchBackend> backend;
    if (cfg.backend_name == "cpu") {
        backend = v4::create_cpu_backend();
    } else if (cfg.backend_name == "cuda") {
#ifdef V4_WITH_CUDA
        backend = v4::create_cuda_backend();
#else
        std::cerr << "CUDA backend not compiled in this binary.\n";
        return 1;
#endif
    } else if (cfg.backend_name == "metal") {
#ifdef V4_WITH_METAL
        backend = v4::create_metal_backend();
#else
        std::cerr << "Metal backend not compiled in this binary.\n";
        return 1;
#endif
    } else {
        std::cerr << "Unknown backend: " << cfg.backend_name << "\n";
        return 2;
    }

    if (!ind_dir_str.empty() && cfg.microscope_interval_ms > 0) {
        cfg.microscope_path = (fs::path(ind_dir_str) / "microscope_samples.jsonl").string();
    }
    v4::ContinuumEngine engine;
    std::string err;
    if (!engine.init(cfg, std::move(backend), &err)) {
        std::cerr << "Engine init failed: " << err << "\n";
        return 1;
    }

    const std::string host = cfg.host_id.empty() ? get_hostname() : cfg.host_id;
    cfg.host_id = host;
    fs::path ind_dir;
    std::string ind_id = "v4_local";
    if (!ind_dir_str.empty()) {
        ind_dir = fs::path(ind_dir_str);
        std::error_code ec;
        fs::create_directories(ind_dir, ec);
        ind_id = ind_dir.filename().string();
        if (ind_id.empty()) ind_id = "v4_local";
        if (!no_telemetry) {
            std::string wu = now_utc_iso();
            auto m0 = engine.metrics();
            write_meta_if_missing(ind_dir, ind_id, host, m0.backend_name, m0.law_profile_str, wu);
            write_status_json(ind_dir, ind_id, "running", host, m0, wu);
        }
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto t_last_obs = t_start;
    uint64_t step_num = 0;
    const uint64_t dur_ms = static_cast<uint64_t>(duration_sec * 1000.0);
    const double obs_ms = obs_interval_sec * 1000.0;

    while (!g_stop_requested.load()) {
        auto now = std::chrono::steady_clock::now();
        uint64_t elapsed_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - t_start).count());
        if (duration_sec > 0.0 && elapsed_ms >= dur_ms) break;
        if (max_steps > 0 && step_num >= max_steps) break;

        if (!engine.step(elapsed_ms, &err)) {
            std::cerr << "Engine step failed: " << err << "\n";
            break;
        }
        ++step_num;

        if (!ind_dir.empty()) {
            bool cmd_stop = false;
            poll_commands(ind_dir, engine, elapsed_ms, cmd_stop);
            if (cmd_stop) g_stop_requested.store(true);
        }

        double since_obs_ms = std::chrono::duration<double, std::milli>(now - t_last_obs).count();
        if (!ind_dir.empty() && !no_telemetry && since_obs_ms >= obs_ms) {
            std::string wu = now_utc_iso();
            auto m = engine.metrics();
            std::string tj = engine.telemetry_json(wu);
            atomic_write_file(ind_dir / "v4_telemetry_latest.json", tj);
            write_status_json(ind_dir, ind_id, "running", host, m, wu);
            write_telemetry_summary(ind_dir, m, wu);
            std::ofstream jlog(ind_dir / "telemetry.jsonl", std::ios::app);
            if (jlog) jlog << tj << "\n";
            t_last_obs = now;
        }

        // Brief cooperative yield so real lifetime clock advances smoothly without spinning a core
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    std::string final_wu = now_utc_iso();
    auto fm = engine.metrics();
    std::string final_tj = engine.telemetry_json(final_wu);
    if (!ind_dir.empty() && !no_telemetry) {
        atomic_write_file(ind_dir / "v4_telemetry_latest.json", final_tj);
        write_status_json(ind_dir, ind_id, "stopped", host, fm, final_wu);
        write_telemetry_summary(ind_dir, fm, final_wu);
    }
    engine.shutdown();
    std::cout << final_tj << "\n";
    return 0;
}
