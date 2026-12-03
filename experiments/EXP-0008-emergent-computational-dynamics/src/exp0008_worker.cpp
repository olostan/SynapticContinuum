#include "common.hpp"
#include "m1_stream.hpp"
#include "seprs_core.hpp"
#include "hpf_ae_v3.hpp"
#include "c3_local.hpp"

#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0008;

static volatile sig_atomic_t g_stop_requested = 0;
static void handle_sigterm(int) { g_stop_requested = 1; }

struct WorkerArgs {
    std::string substrate{"seprs"};
    std::string variant{"default"};
    std::string input_mode{"driven_M1"};
    std::string task_id{"task_0"};
    std::string priority_group{"P1"};
    std::string artifact_dir{"/tmp/exp0008_test"};
    std::string resume_ckpt{};
    std::string save_ckpt{};
    std::string git_sha{"unknown"};
    uint32_t N_or_V{1000};
    uint32_t D_or_Pmax{16};
    uint64_t seed{101};
    uint64_t cond_id{0};
    uint64_t E_target{1000000};
    double t_horizon{5000.0};
    double t_novel{3000.0};
    double max_wall_sec{3600.0};
    double cusum_thresh{8.0};
    double kl_thresh{0.45};
    bool monitor_enabled{true};
    bool enable_milestones{true};
    bool enable_recycling{false};
};

static WorkerArgs parse_args(int argc, char** argv) {
    WorkerArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + k);
            return argv[++i];
        };
        if (k == "--substrate") a.substrate = next();
        else if (k == "--variant") a.variant = next();
        else if (k == "--input-mode") a.input_mode = next();
        else if (k == "--task-id") a.task_id = next();
        else if (k == "--priority-group") a.priority_group = next();
        else if (k == "--artifact-dir") a.artifact_dir = next();
        else if (k == "--resume-ckpt") a.resume_ckpt = next();
        else if (k == "--save-ckpt") a.save_ckpt = next();
        else if (k == "--git-sha") a.git_sha = next();
        else if (k == "--n") a.N_or_V = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--d") a.D_or_Pmax = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--seed") a.seed = std::stoull(next());
        else if (k == "--cond-id") a.cond_id = std::stoull(next());
        else if (k == "--e-target") a.E_target = std::stoull(next());
        else if (k == "--t-horizon") a.t_horizon = std::stod(next());
        else if (k == "--t-novel") a.t_novel = std::stod(next());
        else if (k == "--max-wall-sec") a.max_wall_sec = std::stod(next());
        else if (k == "--cusum-thresh") a.cusum_thresh = std::stod(next());
        else if (k == "--kl-thresh") a.kl_thresh = std::stod(next());
        else if (k == "--monitor-disabled") a.monitor_enabled = false;
        else if (k == "--no-milestones") a.enable_milestones = false;
        else if (k == "--enable-recycling") a.enable_recycling = true;
    }
    return a;
}

static std::string make_config_hash(const WorkerArgs& a) {
    std::ostringstream oss;
    oss << a.substrate << "|" << a.variant << "|" << a.input_mode << "|"
        << a.N_or_V << "|" << a.D_or_Pmax << "|" << a.seed << "|" << a.cond_id << "|"
        << a.E_target << "|" << a.t_horizon << "|" << a.cusum_thresh << "|" << a.kl_thresh;
    return sha256_string(oss.str());
}

static void write_telemetry_jsonl(const std::string& path, const OnlineDetector& det) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) return;
    size_t n_pre = static_cast<size_t>(std::min<uint64_t>(det.pre_count, OnlineDetector::FRAME_RING));
    size_t start = (det.pre_count > OnlineDetector::FRAME_RING) ? det.pre_head : 0;
    auto dump = [&](const TelemetryFrame& f, const char* phase) {
        ofs << "{\"phase\":\"" << phase << "\",\"n_executed\":" << f.n_executed
            << ",\"t_sim\":" << safe_num(f.t_sim)
            << ",\"mean_activity\":" << safe_num(f.mean_activity)
            << ",\"slow_drift_rate\":" << safe_num(f.slow_drift_rate)
            << ",\"active_entropy\":" << safe_num(f.active_entropy)
            << ",\"mod_norm\":" << safe_num(f.mod_norm)
            << ",\"lineage_unique_ratio\":" << safe_num(f.lineage_unique_ratio)
            << ",\"monoculture_top1\":" << safe_num(f.monoculture_top1)
            << ",\"cusum_stat\":" << safe_num(f.cusum_stat)
            << ",\"occupancy_kl\":" << safe_num(f.occupancy_kl)
            << ",\"branching_ratio\":" << safe_num(f.branching_ratio)
            << ",\"compute_gini\":" << safe_num(f.compute_gini) << "}\n";
    };
    for (size_t i = 0; i < n_pre; ++i) {
        dump(det.pre_ring[(start + i) % OnlineDetector::FRAME_RING], "pre");
    }
    for (const auto& f : det.post_frames) {
        dump(f, "post");
    }
}

template <typename EngineT>
static void run_with_milestones(EngineT& eng, const WorkerArgs& args, const std::string& cfg_hash) {
    const double wall_start = monotonic_now_sec();
    const double hard_deadline = wall_start + args.max_wall_sec;
    const std::string task_dir = args.artifact_dir + "/" + args.task_id;
    std::filesystem::create_directories(task_dir);

    std::vector<uint64_t> milestones;
    if (args.enable_milestones) {
        uint64_t m = 10000;
        while (m < args.E_target) {
            if (m > eng.counters.n_executed) milestones.push_back(m);
            if (m > UINT64_MAX / 10) break;
            m *= 10;
        }
    }
    milestones.push_back(args.E_target);

    bool saved_transition_ckpt = false;
    uint64_t transition_ckpt_lag_exec = 0;
    for (uint64_t m_target : milestones) {
        if (g_stop_requested) {
            eng.status = StatusCode::ADMINISTRATIVE_CENSOR;
            eng.stop_witness = "SIGTERM received; clean checkpoint saved";
            break;
        }
        eng.run(m_target, hard_deadline);
        if (eng.detector.transition_detected && !saved_transition_ckpt && args.enable_milestones) {
            double tc0 = monotonic_now_sec();
            transition_ckpt_lag_exec = eng.counters.n_executed - eng.detector.first_transition_exec;
            auto bytes = eng.serialize_checkpoint(cfg_hash, args.git_sha);
            write_verified_checkpoint(task_dir + "/ckpt_transition.bin", bytes);
            eng.counters.t_ckpt_io_sec += monotonic_now_sec() - tc0;
            saved_transition_ckpt = true;
        }
        if (eng.status == StatusCode::COMPLETED_BUDGET && m_target < args.E_target && eng.t_now < eng.cfg.t_horizon) {
            if (args.enable_milestones) {
                double tc0 = monotonic_now_sec();
                auto bytes = eng.serialize_checkpoint(cfg_hash, args.git_sha);
                write_verified_checkpoint(task_dir + "/ckpt_E" + std::to_string(m_target) + ".bin", bytes);
                eng.counters.t_ckpt_io_sec += monotonic_now_sec() - tc0;
            }
            eng.status = StatusCode::RUNNING;
        } else {
            break;
        }
    }

    std::string final_ckpt_path = args.save_ckpt.empty() ? (task_dir + "/ckpt_final.bin") : args.save_ckpt;
    std::string ckpt_sha;
    {
        double tc0 = monotonic_now_sec();
        auto bytes = eng.serialize_checkpoint(cfg_hash, args.git_sha);
        write_verified_checkpoint(final_ckpt_path, bytes, &ckpt_sha);
        eng.counters.t_ckpt_io_sec += monotonic_now_sec() - tc0;
    }

    write_telemetry_jsonl(task_dir + "/telemetry.jsonl", eng.detector);

    std::ostringstream extra;
    if constexpr (std::is_same_v<EngineT, C3Engine>) {
        extra << ",\"mass_initial\":" << eng.M_tot_initial
              << ",\"mass_final\":" << eng.compute_total_mass()
              << ",\"energy_final\":" << safe_num(eng.compute_total_energy())
              << ",\"energy_cap\":" << safe_num(eng.E_cap)
              << ",\"n_vm_cc\":" << eng.n_vm_cc
              << ",\"n_vm_pkt\":" << eng.n_vm_pkt
              << ",\"n_diff_p\":" << eng.n_diff_p
              << ",\"n_diff_s\":" << eng.n_diff_s
              << ",\"recycled_count\":" << eng.recycled_count
              << ",\"copy_split_count\":" << eng.copy_split_count
              << ",\"rewrite_op_count\":" << eng.rewrite_op_count
              << ",\"emit_op_count\":" << eng.emit_op_count
              << ",\"sensory_harvest_count\":" << eng.sensory_harvest_count
              << ",\"sensory_harvest_energy\":" << safe_num(eng.sensory_harvest_energy)
              << ",\"monoculture_flagged\":" << (eng.monoculture_flagged ? "true" : "false");
    } else if constexpr (std::is_same_v<EngineT, SeprsEngine>) {
        extra << ",\"proven_cycle_period\":" << eng.proven_cycle_period
              << ",\"final_pq_size\":" << eng.pq.size()
              << ",\"max_gen_depth\":" << eng.max_gen_depth
              << ",\"u_final\":[" << safe_num(eng.u[0]) << "," << safe_num(eng.u[1]) << "," << safe_num(eng.u[2]) << "]";
    } else if constexpr (std::is_same_v<EngineT, HpfEngine>) {
        extra << ",\"proven_cycle_period\":" << eng.proven_cycle_period
              << ",\"n_edges_evaluated\":" << eng.n_edges_evaluated
              << ",\"m_final\":[" << safe_num(eng.m[0]) << "," << safe_num(eng.m[1]) << ","
              << safe_num(eng.m[2]) << "," << safe_num(eng.m[3]) << "," << safe_num(eng.m[4]) << "]";
    }

    double unique_r = 0.0, top1_d = 0.0;
    eng.lineage.summarize(unique_r, top1_d);

    std::ostringstream js;
    js << "{\n"
       << "  \"task_id\": \"" << json_escape(args.task_id) << "\",\n"
       << "  \"priority_group\": \"" << json_escape(args.priority_group) << "\",\n"
       << "  \"substrate\": \"" << json_escape(args.substrate) << "\",\n"
       << "  \"variant\": \"" << json_escape(args.variant) << "\",\n"
       << "  \"input_mode\": \"" << json_escape(args.input_mode) << "\",\n"
       << "  \"N_or_V\": " << args.N_or_V << ",\n"
       << "  \"D_or_Pmax\": " << args.D_or_Pmax << ",\n"
       << "  \"root_seed\": " << args.seed << ",\n"
       << "  \"cond_id\": " << args.cond_id << ",\n"
       << "  \"E_target\": " << args.E_target << ",\n"
       << "  \"t_horizon\": " << eng.cfg.t_horizon << ",\n"
       << "  \"status\": \"" << status_to_string(eng.status) << "\",\n"
       << "  \"stop_witness\": \"" << json_escape(eng.stop_witness) << "\",\n"
       << "  \"config_hash\": \"" << cfg_hash << "\",\n"
       << "  \"stream_hash\": \"" << eng.stream.stream_hash_hex << "\",\n"
       << "  \"emitted_obs_count\": " << eng.stream.emitted_count << ",\n"
       << "  \"emitted_stream_fnv64\": " << eng.stream.emitted_fnv64 << ",\n"
       << "  \"state_digest\": \"" << eng.state_digest() << "\",\n"
       << "  \"full_digest_with_telemetry\": \"" << eng.full_digest_with_telemetry() << "\",\n"
       << "  \"final_ckpt_sha256\": \"" << ckpt_sha << "\",\n"
       << "  \"transition_ckpt_lag_exec\": " << transition_ckpt_lag_exec << ",\n"
       << "  \"n_executed\": " << eng.counters.n_executed << ",\n"
       << "  \"n_ticks\": " << eng.counters.n_ticks << ",\n"
       << "  \"n_attempted\": " << eng.counters.n_attempted << ",\n"
       << "  \"n_plasticity_updates\": " << eng.counters.n_plasticity_updates << ",\n"
       << "  \"dropped_events\": " << eng.counters.dropped_events << ",\n"
       << "  \"quiescent_jumps\": " << eng.counters.quiescent_jumps << ",\n"
       << "  \"t_sim\": " << safe_num(eng.counters.t_sim) << ",\n"
       << "  \"t_init_sec\": " << safe_num(eng.counters.t_init_sec) << ",\n"
       << "  \"t_sim_pure_sec\": " << safe_num(eng.counters.t_sim_pure_sec) << ",\n"
       << "  \"t_ckpt_io_sec\": " << safe_num(eng.counters.t_ckpt_io_sec) << ",\n"
       << "  \"wall_total_sec\": " << safe_num(monotonic_now_sec() - wall_start) << ",\n"
       << "  \"transition_detected\": " << (eng.detector.transition_detected ? "true" : "false") << ",\n"
       << "  \"first_transition_exec\": " << eng.detector.first_transition_exec << ",\n"
       << "  \"first_transition_t\": " << safe_num(eng.detector.first_transition_t) << ",\n"
       << "  \"max_cusum_seen\": " << safe_num(eng.detector.max_cusum_seen) << ",\n"
       << "  \"max_kl_seen\": " << safe_num(eng.detector.max_kl_seen) << ",\n"
       << "  \"suspected_stagnation\": " << (eng.detector.suspected_stagnation ? "true" : "false") << ",\n"
       << "  \"n_telemetry_windows\": " << eng.detector.n_windows << ",\n"
       << "  \"lineage_total_logged\": " << eng.lineage.total_logged << ",\n"
       << "  \"lineage_unique_ratio\": " << safe_num(unique_r) << ",\n"
       << "  \"lineage_top1_dominance\": " << safe_num(top1_d) << extra.str() << "\n"
       << "}\n";

    std::string s = js.str();
    atomic_write_bytes(task_dir + "/summary.json", s.data(), s.size());
}

int main(int argc, char** argv) {
    std::signal(SIGTERM, handle_sigterm);
    std::signal(SIGINT, handle_sigterm);

    try {
        WorkerArgs args = parse_args(argc, argv);
        std::string cfg_hash = make_config_hash(args);
        InputMode imode = parse_input_mode(args.input_mode);

        if (args.substrate == "seprs") {
            SeprsEngine eng;
            if (!args.resume_ckpt.empty()) {
                auto bytes = read_verified_checkpoint(args.resume_ckpt);
                eng.deserialize_checkpoint(bytes);
                if (args.t_horizon > eng.cfg.t_horizon) {
                    eng.cfg.t_horizon = args.t_horizon;
                    eng.stream.extend_horizon(args.t_horizon);
                }
                eng.status = StatusCode::RUNNING;
            } else {
                SeprsConfig c;
                c.N = args.N_or_V;
                c.D = args.D_or_Pmax;
                c.t_horizon = args.t_horizon;
                c.t_novel = args.t_novel;
                c.monitor_enabled = args.monitor_enabled;
                c.variant_name = args.variant;
                if (args.variant == "frozen_plasticity") c.freeze_plasticity = true;
                else if (args.variant == "clamped_mod") c.clamp_mod = true;
                else if (args.variant == "scalar_mod") c.scalar_mod = true;
                else if (args.variant == "sever_feedback") c.sever_mod_feedback = true;
                eng.init(c, args.seed, args.cond_id, imode);
            }
            eng.detector.cusum_threshold = args.cusum_thresh;
            eng.detector.kl_threshold = args.kl_thresh;
            run_with_milestones(eng, args, cfg_hash);
            return static_cast<int>(eng.status);
        } else if (args.substrate == "hpf") {
            HpfEngine eng;
            if (!args.resume_ckpt.empty()) {
                auto bytes = read_verified_checkpoint(args.resume_ckpt);
                eng.deserialize_checkpoint(bytes);
                if (args.t_horizon > eng.cfg.t_horizon) {
                    eng.cfg.t_horizon = args.t_horizon;
                    eng.stream.extend_horizon(args.t_horizon);
                }
                eng.status = StatusCode::RUNNING;
            } else {
                HpfConfig c;
                c.N = args.N_or_V;
                c.D = args.D_or_Pmax;
                c.t_horizon = args.t_horizon;
                c.t_novel = args.t_novel;
                c.monitor_enabled = args.monitor_enabled;
                c.variant_name = args.variant;
                if (args.variant == "V1_passive_decay") c.plasticity_variant = HpfPlasticityVariant::V1_PASSIVE_DECAY;
                else if (args.variant == "V3_endogenous") c.plasticity_variant = HpfPlasticityVariant::V3_ENDOGENOUS;
                else if (args.variant == "frozen_plasticity") c.freeze_plasticity = true;
                else if (args.variant == "scalar_mod") c.scalar_mod = true;
                else if (args.variant == "clamped_mod") c.clamp_mod = true;
                eng.init(c, args.seed, args.cond_id, imode);
            }
            eng.detector.cusum_threshold = args.cusum_thresh;
            eng.detector.kl_threshold = args.kl_thresh;
            run_with_milestones(eng, args, cfg_hash);
            return static_cast<int>(eng.status);
        } else if (args.substrate == "c3") {
            C3Engine eng;
            if (!args.resume_ckpt.empty()) {
                auto bytes = read_verified_checkpoint(args.resume_ckpt);
                eng.deserialize_checkpoint(bytes);
                if (args.t_horizon > eng.cfg.t_horizon) {
                    eng.cfg.t_horizon = args.t_horizon;
                    eng.stream.extend_horizon(args.t_horizon);
                }
                eng.status = StatusCode::RUNNING;
            } else {
                C3Config c;
                c.V_sites = args.N_or_V;
                c.P_max = args.D_or_Pmax;
                c.t_horizon = args.t_horizon;
                c.t_novel = args.t_novel;
                c.enable_recycling = args.enable_recycling;
                c.monitor_enabled = args.monitor_enabled;
                c.variant_name = args.variant;
                if (args.variant == "frozen_tape") c.frozen_tape = true;
                else if (args.variant == "random_mutation") c.random_mutation = true;
                else if (args.variant == "decoupled_mod") c.decoupled_mod = true;
                eng.init(c, args.seed, args.cond_id, imode);
            }
            eng.detector.cusum_threshold = args.cusum_thresh;
            eng.detector.kl_threshold = args.kl_thresh;
            run_with_milestones(eng, args, cfg_hash);
            return static_cast<int>(eng.status);
        } else {
            std::cerr << "Unknown substrate: " << args.substrate << "\n";
            return 99;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Worker exception: " << ex.what() << "\n";
        return 98;
    }
}
