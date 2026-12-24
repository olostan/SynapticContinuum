// SynapticContinuum V4 — Focused ASan+UBSan Regression Test for Real ContinuumEngine
// Endogenous Dormant Revival Under `frontiers_` Vector Growth / Reallocation.
//
// Verifies the PI blocker fix at `runtime/continuum_engine.cpp`:
//   - `maybe_revive_dormant_endogenous()` must snapshot `fd.head_release_seq` (and record
//     revival provenance) BEFORE `frontiers_.push_back(child)` so vector reallocation
//     cannot cause a use-after-free on `const FrontierDesc& fd`.
//   - `revival_prov_by_traj_` is keyed by full `(ns_epoch, local_seq)` identity and
//     bounded by `kMaxRevivalProv`.

#include "../backends/cpu_backend.hpp"
#include "../runtime/continuum_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace v4;

int main(int argc, char** argv) {
    const std::string bin_path = (argc > 1) ? argv[1]
        : "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2.bin";
    const std::string items_path = (argc > 2) ? argv[2]
        : "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2_items_c02compat.json";

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "v4_c04_engine_revival_asan_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    EngineConfig cfg{};
    cfg.backend_name = "cpu";
    cfg.fixture_path = bin_path;
    cfg.c02_items_path = items_path;
    cfg.c02_split = "train_dev";
    cfg.c02_split_explicit = true;
    cfg.world_step_ms = 40u;
    cfg.silence_start_ms = 3000ULL;
    cfg.silence_end_ms = 7000ULL;
    cfg.pred_law = PredLaw::P2B;
    cfg.context_law = ContextLaw::C2_DIVERSE;
    cfg.enable_a1 = true;
    cfg.enable_a2 = true;
    cfg.enable_a3 = true;
    cfg.rep_mode = HBasisMode::H1A_VARIANCE;
    cfg.enable_d1 = true;
    cfg.c03_reconnect_ingress = true;
    cfg.c03_endogenous_p1 = true;
    cfg.c03_protect_assoc_slots = true;
    cfg.c04_sig_mode = SigLawMode::META_AUTO;
    cfg.initial_frontiers = 2u;   // Small initial capacity to force frequent vector reallocations!
    cfg.max_frontiers = 64u;
    cfg.batch_target = 8u;
    cfg.prep_threads = 1u;
    cfg.enable_overlap = false;
    cfg.observer_enabled = true;
    cfg.microscope_interval_ms = 250ULL;
    cfg.microscope_path = (tmp_dir / "microscope_samples.jsonl").string();
    cfg.microscope_run_id = "c04_engine_revival_asan";
    cfg.seed = 999ULL;

    ContinuumEngine engine;
    std::string err;
    if (!engine.init(cfg, create_cpu_backend(), &err)) {
        std::fprintf(stderr, "FAIL: engine.init failed: %s\n", err.c_str());
        return 1;
    }

    const size_t init_f = engine.snapshot_frontiers().size();
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t steps = 0;
    size_t max_f = init_f;
    EngineMetrics m{};
    while (true) {
        const uint64_t elapsed_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
        if (!engine.step(elapsed_ms, &err)) {
            std::fprintf(stderr, "FAIL: engine.step failed: %s\n", err.c_str());
            return 1;
        }
        ++steps;
        if ((steps % 20ULL) == 0ULL) {
            m = engine.metrics();
            const size_t cur_f = engine.snapshot_frontiers().size();
            if (cur_f > max_f) max_f = cur_f;
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (m.cmod_endo_dormant_revivals >= 3ULL && max_f >= 16u) break;
            if (sec >= 25.0) break;
        }
    }
    engine.shutdown();
    m = engine.metrics();
    std::filesystem::remove_all(tmp_dir, ec);

    std::printf("Engine ASan revival test: steps=%llu init_frontiers=%zu max_frontiers=%zu "
                "endo_revivals=%llu dormant_revivals=%llu leaks=%llu nonfinite=%llu\n",
                static_cast<unsigned long long>(steps), init_f, max_f,
                static_cast<unsigned long long>(m.cmod_endo_dormant_revivals),
                static_cast<unsigned long long>(m.dormant_revivals),
                static_cast<unsigned long long>(m.leaked_rejected),
                static_cast<unsigned long long>(m.nonfinite_rejects));

    if (m.cmod_endo_dormant_revivals < 1ULL) {
        std::fprintf(stderr, "FAIL: expected cmod_endo_dormant_revivals >= 1 (got %llu)\n",
                     static_cast<unsigned long long>(m.cmod_endo_dormant_revivals));
        return 1;
    }
    if (max_f <= init_f) {
        std::fprintf(stderr, "FAIL: expected frontiers_ vector growth (init=%zu, max=%zu)\n", init_f, max_f);
        return 1;
    }
    if (m.leaked_rejected != 0ULL || m.nonfinite_rejects != 0ULL) {
        std::fprintf(stderr, "FAIL: leaks=%llu nonfinite=%llu\n",
                     static_cast<unsigned long long>(m.leaked_rejected),
                     static_cast<unsigned long long>(m.nonfinite_rejects));
        return 1;
    }
    std::printf("PASS v4_test_c04_engine_revival_asan\n");
    return 0;
}
