// SynapticContinuum V4 — Vivarium-integrated living-loop runtime executable.
// Drives IBatchBackend (CPU/CUDA/Metal) via ContinuumEngine, emits atomic §3B telemetry
// JSON sidecars, and polls commands/*.cmd.json -> acks/*.ack.json.

#include "../backends/cpu_backend.hpp"
#include "../runtime/continuum_engine.hpp"

#ifdef V4_WITH_CUDA
#include "../backends/cuda_backend.hpp"
#include "../backends/gpu_lease.hpp"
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
#include <mutex>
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

// Serializes status.json writers; taken for good once a GPU lease is lost.
std::mutex g_status_mutex;

void write_status_json_unlocked(const fs::path& ind_dir,
                       const std::string& ind_id,
                       const std::string& state,
                       const std::string& host,
                       const v4::EngineMetrics& m,
                       const std::string& wall_utc,
                       const std::string& lease_until_utc = "") {
    std::ostringstream os;
    os << "{"
       << "\"individual_id\":\"" << ind_id << "\","
       << "\"state\":\"" << state << "\","
       << "\"host\":\"" << host << "\","
       << "\"pid\":" << static_cast<int>(getpid()) << ","
       << "\"last_heartbeat_utc\":\"" << wall_utc << "\",";
    if (!lease_until_utc.empty()) {
        os << "\"lease_until_utc\":\"" << lease_until_utc << "\",";
    }
    os << "\"tick\":" << m.tick << ","
       << "\"finite_ok\":" << (m.finite_ok ? "true" : "false")
       << "}";
    atomic_write_file(ind_dir / "status.json", os.str());
}

void write_status_json(const fs::path& ind_dir,
                       const std::string& ind_id,
                       const std::string& state,
                       const std::string& host,
                       const v4::EngineMetrics& m,
                       const std::string& wall_utc,
                       const std::string& lease_until_utc = "") {
    const std::lock_guard<std::mutex> lock(g_status_mutex);
    write_status_json_unlocked(ind_dir, ind_id, state, host, m, wall_utc, lease_until_utc);
}

std::string read_existing_lease_until(const fs::path& status_path) {
    std::string body = read_file_str(status_path);
    auto pos = body.find("\"lease_until_utc\"");
    if (pos == std::string::npos) return "";
    pos = body.find(':', pos);
    if (pos == std::string::npos) return "";
    size_t p = pos + 1;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    if (p >= body.size() || body[p] != '"') return "";
    auto q2 = body.find('"', p + 1);
    if (q2 == std::string::npos) return "";
    return body.substr(p + 1, q2 - p - 1);
}

std::string strip_leading_seq_prefix(const std::string& stem) {
    size_t us = stem.find('_');
    if (us == std::string::npos || us == 0 || us + 1 >= stem.size()) return stem;
    for (size_t i = 0; i < us; ++i) {
        if (stem[i] < '0' || stem[i] > '9') return stem;
    }
    return stem.substr(us + 1);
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
        std::string stripped = strip_leading_seq_prefix(stem);
        if (fs::exists(ack_dir / (stem + ".ack.json"), ec) ||
            fs::exists(ack_dir / (stripped + ".ack.json"), ec)) continue;

        std::string body = read_file_str(entry.path());
        v4::ControlCmd peek;
        std::string resolved_id = stripped;
        if (v4::parse_control_cmd_json(body, peek, nullptr) && !peek.cmd_id.empty()) {
            resolved_id = peek.cmd_id;
        }
        fs::path ack_path = ack_dir / (resolved_id + ".ack.json");
        if (fs::exists(ack_path, ec)) continue;

        bool cmd_stop = false;
        auto ack = engine.apply_control_json(body, lifetime_ms, &cmd_stop);
        ack.cmd_id = resolved_id;
        if (cmd_stop) should_stop = true;
        atomic_write_file(ack_path, ack.to_json(now_utc_iso()));
    }
}

void rotate_telemetry_jsonl_if_needed(const fs::path& jpath) {
    constexpr uintmax_t kMaxBytes = 16ULL * 1024ULL * 1024ULL;
    std::error_code ec;
    if (fs::exists(jpath, ec) && fs::file_size(jpath, ec) >= kMaxBytes) {
        fs::path bak = jpath;
        bak += ".1";
        fs::rename(jpath, bak, ec);
    }
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --backend cpu|cuda|metal   (default: cpu)\n"
              << "  --device N                 (default: 0)\n"
              << "  --vram-lease-mb M          (default: 0 = dynamic safe cap)\n"
              << "  --fixture PATH\n"
              << "  --manifest PATH            (EG2 manifest labels for microscope)\n"
              << "  --individual-dir DIR\n"
              << "  --resume                   (resume from <individual-dir>/checkpoints)\n"
              << "  --observer-off             (disable external telemetry/microscope)\n"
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
              << "  --ablate-history           (matched control: drop own/ancestor/group history)\n"
              << "  --ablate-context           (matched control: C0 + disable A1/A2/A3/D1)\n"
              << "  --ablate-relations         (C02 control: disable RELATION_REF & rel features)\n"
              << "  --ablate-epistemic         (C02 control: disable REVISION_TARGET & epistemic features)\n"
              << "  --ablate-scope             (C02 control: disable scope/nested-scope features)\n"
              << "  --ablate-multiscale-time   (C02 control: revert to Gen-1 [-10s,10s] clamp)\n"
              << "  --inhibit-endogenous-prop  (C02 silence control: pause endogenous propagation)\n"
              << "  --enable-silence-consolidation (enable endogenous consolidation during silence)\n"
              << "  --silence-sham-replay      (sham control: random unrelated replay during silence)\n"
              << "  --c03-reconnect-ingress    (C03 H0: reconnect DevWorldC02 ingress to Group/RDV/A1/A3/revival)\n"
              << "  --c03-endogenous-p1        (C03 H0: enable internal causal ordering for same-watermark endogenous P1)\n"
              << "  --c03-protect-assoc-slots  (C03 H0: protect A1/A3/ANN/COLD slots from REVISION_TARGET eviction)\n"
              << "  --c03-activity-silent      (C03 H1: enable unified ActivitySilentTrace W_obs + tension-driven W_endo)\n"
              << "  --c03-activity-silent-sham (C03 H1 sham: random-target endogenous consolidation)\n"
              << "  --c03-activity-silent-inhibit (C03 H1 control: observe W_obs only, zero endogenous sweeps)\n"
              << "  --c04-sig-mode <off|cmod|latent|hybrid|sham|meta_auto|meta_sham> (C04 significance / learned MetaLawRouter)\n"
              << "  --c04-sig-inhibit-silence (C04 control: inhibit retrograde silence consolidation sweeps)\n"
              << "  --c04-freeze-meta-router  (C04 control: freeze MetaLawRouter Theta after load/transplant)\n"
              << "  --c05-inquiry-mode <off|native|random|reactive> (C05 Wave 2 live zero-oracle inquiry)\n"
              << "  --c05-look-ledger PATH    (C05 Wave 2 bounded nonlinguistic LookChannel ledger JSON)\n"
              << "  --c05-look-single-view    (use single_sent vectors in LookChannel instead of multiview)\n"
              << "  --transplant-sig-from <dir> (C04 counterfactual twin SignificanceField transplant)\n"
              << "  --transplant-sig-part <full|wendo_only|concerns_only|causes_only|endo_all|meta_only> (surgical transplant part)\n"
              << "  --transplant-sig-wendo-only (alias for --transplant-sig-part wendo_only)\n"
              << "  --transplant-ast-from DIR  (C03 Block 2: transplant ActivitySilentTrace state from checkpoint dir)\n"
              << "  --world-step-ms MS         (world observation pacing in ms, default: 100)\n"
              << "  --c02-items PATH           (C02 catalog JSON; enables DevWorldC02 ingress)\n"
              << "  --c02-split SPLIT          (all|train_dev|holdout_relation|holdout_scope|holdout_time|holdout_suffix_swap)\n"
              << "  --c02-suffix-swap-arm 0|1  (branch A or B for suffix-swap pairs)\n"
              << "  --c02-strip-metadata       (strip world relations/revisions; set scope UNKNOWN)\n"
              << "  --c02-flip-source-reliability [0|1] (flip source reliability in train_dev only)\n"
              << "  --enable-native-acquisition (track empirical source trust & emit native revisions)\n"
              << "  --organ-hints-jsonl PATH   (inject attributed prefix-only organ hints, origin_flags=2)\n"
              << "  --no-cold-recall           (matched control: disable cold tier recall)\n"
              << "  --h1b-contrast-mode consecutive|regime (default: consecutive)\n"
              << "  --n-tracks N               (default: 0 = legacy single-track)\n"
              << "  --world-split all|train_dev|holdout_episode|holdout_combo|holdout_regime|holdout_xling\n"
              << "  --sample-store-max N       (default: 8192)\n"
              << "  --freeze-learning          (disable learner refits & model updates)\n"
              << "  --host-id ID\n"
              << "  --ckpt-in DIR\n"
              << "  --ckpt-out DIR\n"
              << "  --ckpt-interval-sec SEC    (default: 45)\n"
              << "  --ckpt-burst-mb MB         (default: 64)\n"
              << "  --fork-from DIR\n"
              << "  --no-organs\n"
              << "  --no-e0\n"
              // --- Semantic organ (Worker B, #94) ---
              << "  --semantic-organ-endpoint HOST:PORT  (loopback V4SO/1 endpoint)\n"
              << "  --semantic-organ-mode episodic|semantic|mixed (default: episodic)\n"
              << "  --semantic-organ-timeout-sec SEC     (default: 30, max: 120)\n"
              << "  --semantic-profile-fingerprint HEX\n"
              << "  --organ-events-max-mb M              (default: 32)\n"
              << "  --organ-events-diagnostic-text\n"
              << "  --microscope-interval-sec SEC (default: 0 = OFF)\n"
              << "  --microscope-max-mb MB     (default: 32)\n"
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
    double telemetry_interval_sec = -1.0; // E1: independent JSONL telemetry cadence (<0 => fallback to obs_interval_sec)
    bool no_telemetry = false;
    // C11 (I105): --sim-clock retired from live production runtime; elapsed_ms is strictly real monotonic wall time.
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
        else if (arg == "--manifest") cfg.manifest_path = need("--manifest");
        else if (arg == "--individual-dir") ind_dir_str = need("--individual-dir");
        else if (arg == "--resume") { /* resolved after loop */ }
        else if (arg == "--observer-off") { no_telemetry = true; cfg.observer_enabled = false; }
        else if (arg == "--duration-sec") duration_sec = std::stod(need("--duration-sec"));
        else if (arg == "--silence-after-sec") silence_after_sec = std::stod(need("--silence-after-sec"));
        else if (arg == "--silence-dur-sec") silence_dur_sec = std::stod(need("--silence-dur-sec"));
        else if (arg == "--obs-interval-sec") obs_interval_sec = std::stod(need("--obs-interval-sec"));
        else if (arg == "--no-telemetry") no_telemetry = true;
        else if (arg == "--seed") cfg.seed = std::stoull(need("--seed"));
        else if (arg == "--batch-target") cfg.batch_target = static_cast<uint32_t>(std::stoul(need("--batch-target")));
        else if (arg == "--prep-threads") cfg.prep_threads = static_cast<uint32_t>(std::stoul(need("--prep-threads")));
        else if (arg == "--no-adaptive-batch") cfg.adaptive_microbatch = false;
        else if (arg == "--no-overlap") cfg.enable_overlap = false;
        else if (arg == "--no-stale-cache") cfg.enable_stale_cache = false;
        else if (arg == "--exact-cold-scan") cfg.exact_cold_scan = true;
        else if (arg == "--max-steps" || arg == "--max-ticks") max_steps = std::stoull(need(arg.c_str()));
        // Legacy vivarium launch compatibility aliases
        else if (arg == "--max-wall-sec") duration_sec = std::stod(need("--max-wall-sec"));
        else if (arg == "--telemetry-interval" || arg == "--telemetry-interval-sec") telemetry_interval_sec = std::stod(need(arg.c_str()));
        else if (arg == "--mode") { (void)need(arg.c_str()); }
        else if (arg == "--ckpt-interval-sec") cfg.ckpt_interval_ms = static_cast<uint64_t>(std::stod(need("--ckpt-interval-sec")) * 1000.0);
        else if (arg == "--ckpt-burst-mb") cfg.ckpt_burst_bytes = static_cast<uint64_t>(std::stoull(need("--ckpt-burst-mb"))) * 1024ULL * 1024ULL;
        else if (arg == "--ckpt-in") cfg.ckpt_in_dir = need("--ckpt-in");
        else if (arg == "--ckpt-out") cfg.ckpt_out_dir = need("--ckpt-out");
        else if (arg == "--fork-from") cfg.fork_from_dir = need("--fork-from");
        else if (arg == "--no-organs") cfg.enable_organs = false;
        else if (arg == "--no-e0") cfg.enable_e0 = false;
        // --- Semantic organ (Worker B, #94) ---
        else if (arg == "--semantic-organ-endpoint") cfg.semantic_organ_endpoint = need("--semantic-organ-endpoint");
        else if (arg == "--semantic-organ-mode") cfg.semantic_organ_mode = need("--semantic-organ-mode");
        else if (arg == "--semantic-organ-timeout-sec") {
            cfg.semantic_organ_timeout_sec = static_cast<uint32_t>(std::stoul(need("--semantic-organ-timeout-sec")));
        }
        else if (arg == "--semantic-profile-fingerprint") cfg.semantic_profile_fingerprint = need("--semantic-profile-fingerprint");
        else if (arg == "--organ-events-max-mb") {
            cfg.organ_events_max_mb = static_cast<uint32_t>(std::stoul(need("--organ-events-max-mb")));
        }
        else if (arg == "--organ-events-diagnostic-text") cfg.organ_events_diagnostic_text = true;
        else if (arg == "--microscope-interval-sec") {
            cfg.microscope_interval_ms = static_cast<uint64_t>(std::stod(need("--microscope-interval-sec")) * 1000.0);
        }
        // [microscope v2 flags — worker-a]
        else if (arg == "--microscope-max-mb") {
            const uint64_t mb = std::stoull(need("--microscope-max-mb"));
            cfg.microscope_max_bytes = (mb > 0 ? mb : 1ULL) * 1024ULL * 1024ULL;
        }
        else if (arg == "--host-id") cfg.host_id = need("--host-id");
        else if (arg == "--rdv-birth-dist") cfg.rdv_birth_dist = std::stof(need("--rdv-birth-dist"));
        else if (arg == "--max-frontiers") cfg.max_frontiers = static_cast<uint32_t>(std::stoul(need("--max-frontiers")));
        else if (arg == "--ablate-history") cfg.ablate_history = true;
        else if (arg == "--ablate-context") cfg.ablate_context = true;
        else if (arg == "--ablate-relations") cfg.ablate_relations = true;
        else if (arg == "--ablate-epistemic") cfg.ablate_epistemic = true;
        else if (arg == "--ablate-scope") cfg.ablate_scope = true;
        else if (arg == "--ablate-multiscale-time") cfg.ablate_multiscale_time = true;
        else if (arg == "--inhibit-endogenous-prop") cfg.inhibit_endogenous_prop = true;
        else if (arg == "--enable-silence-consolidation") cfg.enable_silence_consolidation = true;
        else if (arg == "--silence-sham-replay") cfg.silence_sham_replay = true;
        else if (arg == "--c03-reconnect-ingress") cfg.c03_reconnect_ingress = true;
        else if (arg == "--c03-endogenous-p1") cfg.c03_endogenous_p1 = true;
        else if (arg == "--c03-protect-assoc-slots") cfg.c03_protect_assoc_slots = true;
        else if (arg == "--c03-activity-silent") cfg.c03_activity_silent = true;
        else if (arg == "--c03-activity-silent-sham") { cfg.c03_activity_silent = true; cfg.c03_activity_silent_sham = true; }
        else if (arg == "--c03-activity-silent-inhibit") { cfg.c03_activity_silent = true; cfg.c03_activity_silent_inhibit = true; }
        else if (arg == "--c04-sig-mode" && i + 1 < argc) {
            std::string sm = argv[++i];
            if (sm == "off") cfg.c04_sig_mode = v4::SigLawMode::OFF;
            else if (sm == "cmod") cfg.c04_sig_mode = v4::SigLawMode::CMOD_BIAST;
            else if (sm == "latent") cfg.c04_sig_mode = v4::SigLawMode::LATENT_INTERP;
            else if (sm == "hybrid") cfg.c04_sig_mode = v4::SigLawMode::HYBRID_DYN;
            else if (sm == "sham") cfg.c04_sig_mode = v4::SigLawMode::SHAM_CMOD;
            else if (sm == "meta_auto") cfg.c04_sig_mode = v4::SigLawMode::META_AUTO;
            else if (sm == "meta_sham") cfg.c04_sig_mode = v4::SigLawMode::META_SHAM;
        }
        else if (arg == "--c04-sig-inhibit-silence") cfg.c04_sig_inhibit_silence = true;
        else if (arg == "--c04-freeze-meta-router") cfg.c04_freeze_meta_router = true;
        else if (arg == "--c05-inquiry-mode" && i + 1 < argc) {
            std::string im = argv[++i];
            if (im == "native") cfg.c05_inquiry_mode = v4::C05InquiryMode::NATIVE;
            else if (im == "random") cfg.c05_inquiry_mode = v4::C05InquiryMode::RANDOM;
            else if (im == "reactive") cfg.c05_inquiry_mode = v4::C05InquiryMode::REACTIVE;
            else cfg.c05_inquiry_mode = v4::C05InquiryMode::OFF;
        }
        else if (arg == "--c05-look-ledger") cfg.c05_look_ledger_path = need("--c05-look-ledger");
        else if (arg == "--c05-look-single-view") cfg.c05_look_single_view = true;
        else if (arg == "--c06-disp-law" && i + 1 < argc) {
            std::string dl = argv[++i];
            if (dl == "off") cfg.c06_disp_law = v4::DispositionLaw::OFF;
            else if (dl == "global" || dl == "global_only") cfg.c06_disp_law = v4::DispositionLaw::GLOBAL_ONLY;
            else if (dl == "receptor" || dl == "receptor_only") cfg.c06_disp_law = v4::DispositionLaw::RECEPTOR_ONLY;
            else if (dl == "multiscale" || dl == "multiscale_full") cfg.c06_disp_law = v4::DispositionLaw::MULTISCALE_FULL;
            else if (dl == "sham" || dl == "sham_disp") cfg.c06_disp_law = v4::DispositionLaw::SHAM_DISP;
            else { std::cerr << "Unknown --c06-disp-law: " << dl << "\n"; return 2; }
        }
        else if (arg == "--c06-sever-coupling") cfg.c06_sever_coupling = true;
        else if (arg == "--c06-freeze-disp") cfg.c06_freeze_disp = true;
        else if (arg == "--c06-native-expr") cfg.c06_enable_native_expr = true;
        else if (arg == "--sim-clock" || arg == "--sim-step-ms") {
            std::cerr << "Error: " << arg << " is retired in Campaign 11 (real external time is never faked in production runtime).\n"
                      << "Use real-time metabolic operation (--c11-reflective [--c11-max-metabolic-hz N]).\n";
            return 2;
        }
        else if (arg == "--c11-reflective") cfg.c11_reflective = true;
        else if (arg == "--c12-self-transform") { cfg.c11_reflective = true; cfg.c12_self_transform = true; }
        else if (arg == "--c12-disable-catalysis") cfg.c12_disable_catalysis = true;
        else if (arg == "--c12-time-awareness-ms") cfg.c12_time_awareness_ms = std::max<uint64_t>(1000ULL, std::stoull(need("--c12-time-awareness-ms")));
        else if (arg == "--probe-readonly") { cfg.probe_readonly = true; cfg.freeze_learning = true; }
        else if (arg == "--c11-allow-v16-migration") cfg.c11_allow_v16_migration = true;
        else if (arg == "--c11-max-metabolic-hz") cfg.c11_max_metabolic_hz = static_cast<uint32_t>(std::stoul(need("--c11-max-metabolic-hz")));
        else if (arg == "--c07-recon-law" && i + 1 < argc) {
            std::string rl = argv[++i];
            if (rl == "off") cfg.c07_recon_law = v4::ReconLaw::OFF;
            else if (rl == "diffusive") cfg.c07_recon_law = v4::ReconLaw::DIFFUSIVE;
            else if (rl == "surprise") cfg.c07_recon_law = v4::ReconLaw::SURPRISE_ONLY;
            else if (rl == "vecavg") cfg.c07_recon_law = v4::ReconLaw::VECTOR_AVG;
            else if (rl == "explanatory") cfg.c07_recon_law = v4::ReconLaw::EXPLANATORY;
            else if (rl == "sham") cfg.c07_recon_law = v4::ReconLaw::EXPLANATORY_SHAM;
            else if (rl == "nosilence") cfg.c07_recon_law = v4::ReconLaw::EXPLANATORY_NO_SILENCE;
        }
        else if (arg == "--c07-phase-ctc") cfg.c07_phase_ctc = true;
        else if (arg == "--c07-adj-rel") { cfg.c07_phase_ctc = true; cfg.c07_adj_rel = true; }
        else if (arg == "--c08-self-dev") { cfg.c07_phase_ctc = true; cfg.c07_adj_rel = true; cfg.c08_self_dev = true; cfg.c08_calibrated_recon = true; }
        else if (arg == "--c08-op-sham") { cfg.c07_phase_ctc = true; cfg.c07_adj_rel = true; cfg.c08_self_dev = true; cfg.c08_op_sham = true; cfg.c08_calibrated_recon = true; }
        else if (arg == "--c08-calibrated-recon") { cfg.c08_calibrated_recon = true; }
        else if (arg == "--c09-func-geom") { cfg.c07_phase_ctc = true; cfg.c07_adj_rel = true; cfg.c08_self_dev = true; cfg.c08_calibrated_recon = true; cfg.c09_func_geom = true; }
        else if (arg == "--c09-op-sham") { cfg.c07_phase_ctc = true; cfg.c07_adj_rel = true; cfg.c08_self_dev = true; cfg.c08_op_sham = true; cfg.c08_calibrated_recon = true; cfg.c09_func_geom = true; cfg.c09_op_sham = true; }
        else if (arg == "--world-reset-cursor") { cfg.world_reset_cursor = true; }
        else if (arg == "--transplant-sig-from" && i + 1 < argc) cfg.transplant_sig_from_dir = argv[++i];
        else if (arg == "--transplant-sig-wendo-only") cfg.transplant_sig_part = v4::SigTransplantPart::WENDO_ONLY;
        else if (arg == "--transplant-sig-part" && i + 1 < argc) {
            std::string tp = argv[++i];
            if (tp == "full") cfg.transplant_sig_part = v4::SigTransplantPart::FULL;
            else if (tp == "wendo_only") cfg.transplant_sig_part = v4::SigTransplantPart::WENDO_ONLY;
            else if (tp == "concerns_only") cfg.transplant_sig_part = v4::SigTransplantPart::CONCERNS_ONLY;
            else if (tp == "causes_only") cfg.transplant_sig_part = v4::SigTransplantPart::CAUSES_ONLY;
            else if (tp == "endo_all") cfg.transplant_sig_part = v4::SigTransplantPart::ENDO_ALL;
            else if (tp == "meta_only") cfg.transplant_sig_part = v4::SigTransplantPart::META_ONLY;
            else if (tp == "disp_local_m") cfg.transplant_sig_part = v4::SigTransplantPart::DISP_LOCAL_M_ONLY;
            else if (tp == "disp_receptors") cfg.transplant_sig_part = v4::SigTransplantPart::DISP_RECEPTORS_ONLY;
            else if (tp == "disp_coupling") cfg.transplant_sig_part = v4::SigTransplantPart::DISP_COUPLING_ONLY;
            else if (tp == "disp_wide") cfg.transplant_sig_part = v4::SigTransplantPart::DISP_WIDE_ONLY;
            else if (tp == "bilin_ops") cfg.transplant_sig_part = v4::SigTransplantPart::BILIN_OPS_ONLY;
        }
        else if (arg == "--transplant-ast-from") cfg.transplant_ast_from_dir = need("--transplant-ast-from");
        else if (arg == "--world-step-ms") cfg.world_step_ms = static_cast<uint32_t>(std::stoul(need("--world-step-ms")));
        else if (arg == "--c02-items") cfg.c02_items_path = need("--c02-items");
        else if (arg == "--c02-split") { cfg.c02_split = need("--c02-split"); cfg.c02_split_explicit = true; }
        else if (arg == "--c02-suffix-swap-arm") {
            cfg.c02_suffix_swap_arm = static_cast<uint8_t>(std::stoul(need("--c02-suffix-swap-arm")) & 1u);
            cfg.c02_suffix_swap_arm_explicit = true;
        }
        else if (arg == "--c02-strip-metadata") cfg.c02_strip_metadata = true;
        else if (arg == "--c02-flip-source-reliability") {
            if (i + 1 < argc && (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                cfg.c02_flip_source_reliability = static_cast<uint8_t>(std::stoul(argv[++i]) & 1u);
            } else {
                cfg.c02_flip_source_reliability = 1u;
            }
        }
        else if (arg == "--enable-native-acquisition") cfg.enable_native_acquisition = true;
        else if (arg == "--organ-hints-jsonl") cfg.organ_hints_jsonl = need("--organ-hints-jsonl");
        else if (arg == "--no-cold-recall") cfg.enable_cold_recall = false;
        else if (arg == "--h1b-contrast-mode") {
            std::string v = need("--h1b-contrast-mode");
            cfg.h1b_contrast_mode = (v == "regime") ? v4::H1bContrastMode::REGIME
                                                    : v4::H1bContrastMode::CONSECUTIVE;
        }
        else if (arg == "--n-tracks") {
            cfg.n_tracks = static_cast<uint32_t>(std::stoul(need("--n-tracks")));
            cfg.n_tracks_explicit = true;
        }
        else if (arg == "--world-split") {
            cfg.world_split = need("--world-split");
            cfg.world_split_explicit = true;
        }
        else if (arg == "--sample-store-max") {
            cfg.sample_store_max_samples = static_cast<size_t>(std::stoull(need("--sample-store-max")));
        }
        else if (arg == "--freeze-learning") {
            cfg.freeze_learning = true;
        }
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
        // Lease before the engine starts, so a busy GPU is recorded as a failed run
        // and lease waiting never counts against --duration-sec.
        if (const int rc = v4::cuda_reserve_gpus({cfg.device_index})) {
            if (!ind_dir_str.empty() && !no_telemetry) {
                const fs::path idp(ind_dir_str);
                std::error_code ec;
                fs::create_directories(idp, ec);
                write_status_json(idp, idp.filename().string(), "failed", get_hostname(), v4::EngineMetrics{}, now_utc_iso());
            }
            return rc;
        }
        backend = v4::create_cuda_backend();
        if (!ind_dir_str.empty() && !no_telemetry) {
            // A lost lease ends the process: record the run as failed on the way out.
            v4::gpu_lease::set_loss_hook([dir = fs::path(ind_dir_str)] {
                g_status_mutex.lock();  // never unlocked: no later "running"/"stopped" write
                std::error_code ec;
                fs::create_directories(dir, ec);
                write_status_json_unlocked(dir, dir.filename().string(), "failed", get_hostname(),
                                           v4::EngineMetrics{}, now_utc_iso());
            });
        }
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

    if (!ind_dir_str.empty() && cfg.ckpt_in_dir.empty()) {
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--resume") {
                cfg.ckpt_in_dir = (fs::path(ind_dir_str) / "checkpoints").string();
                break;
            }
        }
    }
    if (!ind_dir_str.empty() && cfg.observer_enabled && cfg.microscope_interval_ms > 0 && !no_telemetry) {
        cfg.microscope_path = (fs::path(ind_dir_str) / "microscope_samples.jsonl").string();
        cfg.microscope_run_id = fs::path(ind_dir_str).filename().string();
    } else if (!cfg.observer_enabled || no_telemetry) {
        cfg.microscope_interval_ms = 0;
        cfg.microscope_path.clear();
    }
    // --- Semantic organ (Worker B, #94) ---
    if (cfg.host_id.empty()) cfg.host_id = get_hostname();
    if (!ind_dir_str.empty() && cfg.enable_organs && !no_telemetry && cfg.organ_events_path.empty()) {
        cfg.organ_events_path = (fs::path(ind_dir_str) / "organ_events.jsonl").string();
    }
    v4::ContinuumEngine engine;
    std::string err;
    if (!engine.init(cfg, std::move(backend), &err)) {
        std::cerr << "Engine init failed: " << err << "\n";
        if (!ind_dir_str.empty() && !no_telemetry) {
            fs::path idp(ind_dir_str);
            std::error_code ec;
            fs::create_directories(idp, ec);
            write_status_json(idp, idp.filename().string(), "failed", get_hostname(), v4::EngineMetrics{}, now_utc_iso());
        }
        return 1;
    }

    const std::string host = cfg.host_id.empty() ? get_hostname() : cfg.host_id;
    cfg.host_id = host;
    fs::path ind_dir;
    std::string ind_id = "v4_local";
    std::string lease_until_utc;
    if (!ind_dir_str.empty()) {
        ind_dir = fs::path(ind_dir_str);
        std::error_code ec;
        fs::create_directories(ind_dir, ec);
        ind_id = ind_dir.filename().string();
        if (ind_id.empty()) ind_id = "v4_local";
        lease_until_utc = read_existing_lease_until(ind_dir / "status.json");
        if (!no_telemetry) {
            std::string wu = now_utc_iso();
            auto m0 = engine.metrics();
            write_meta_if_missing(ind_dir, ind_id, host, m0.backend_name, m0.law_profile_str, wu);
            write_status_json(ind_dir, ind_id, "running", host, m0, wu, lease_until_utc);
        }
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto t_last_obs = t_start;
    auto t_last_cmd = t_start;
    uint64_t step_num = 0;
    const uint64_t dur_ms = static_cast<uint64_t>(duration_sec * 1000.0);
    const double eff_tel_sec = (telemetry_interval_sec > 0.0) ? telemetry_interval_sec : obs_interval_sec;
    const double obs_ms = std::max(0.1, eff_tel_sec) * 1000.0;

    bool fatal_err = false;
    while (!g_stop_requested.load()) {
        auto now = std::chrono::steady_clock::now();
        uint64_t elapsed_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - t_start).count());
        if (duration_sec > 0.0 && elapsed_ms >= dur_ms) break;
        if (max_steps > 0 && step_num >= max_steps) break;

        if (!engine.step(elapsed_ms, &err)) {
            std::cerr << "Engine step failed: " << err << "\n";
            fatal_err = true;
            break;
        }
        ++step_num;

        if (!ind_dir.empty()) {
            const double since_cmd_ms = std::chrono::duration<double, std::milli>(now - t_last_cmd).count();
            if (since_cmd_ms >= 50.0 || step_num == 1ULL) {
                bool cmd_stop = false;
                poll_commands(ind_dir, engine, elapsed_ms, cmd_stop);
                if (cmd_stop) g_stop_requested.store(true);
                t_last_cmd = now;
            }
        }

        double since_obs_ms = std::chrono::duration<double, std::milli>(now - t_last_obs).count();
        if (!ind_dir.empty() && !no_telemetry && since_obs_ms >= obs_ms) {
            std::string wu = now_utc_iso();
            auto m = engine.metrics();
            std::string tj = engine.telemetry_json(wu);
            atomic_write_file(ind_dir / "v4_telemetry_latest.json", tj);
            write_status_json(ind_dir, ind_id, "running", host, m, wu, lease_until_utc);
            write_telemetry_summary(ind_dir, m, wu);
            fs::path jpath = ind_dir / "telemetry.jsonl";
            rotate_telemetry_jsonl_if_needed(jpath);
            std::ofstream jlog(jpath, std::ios::app);
            if (jlog) jlog << tj << "\n";
            t_last_obs = now;
        }

        // Adaptive event-driven rest: zero artificial pacing when lawful internal work or ready frontiers exist;
        // genuine low-power rest during earned quiet!
        if (!engine.has_ready_work(elapsed_ms)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

#ifdef V4_WITH_CUDA
    v4::gpu_lease::check();  // no final "stopped" results after a lost lease
#endif
    std::string final_wu = now_utc_iso();
    auto fm = engine.metrics();
    std::string final_tj = engine.telemetry_json(final_wu);
    if (!ind_dir.empty() && !no_telemetry) {
        atomic_write_file(ind_dir / "v4_telemetry_latest.json", final_tj);
        write_status_json(ind_dir, ind_id, fatal_err ? "failed" : "stopped", host, fm, final_wu, lease_until_utc);
        write_telemetry_summary(ind_dir, fm, final_wu);
    }
    engine.shutdown();
    std::cout << final_tj << "\n";
    return fatal_err ? 1 : 0;
}
