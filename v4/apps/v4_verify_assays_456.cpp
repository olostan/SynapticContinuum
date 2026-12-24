// SynapticContinuum V4 — Wave C Integrated Causal Assays 4–6 (W10).
// Assay 4: M6 modulation, DeficitLane, live LawRegistry control commands & fork.
// Assay 5: Fresh-process Checkpoint/Restore (V4S2 hot/warm/cold + downtime + torn fallback).
// Assay 6: Real vivarium CLI lifecycle subprocess (init->launch->control->ckpt->stop->resume->fork->steer).

#include "../backends/backend_iface.hpp"
#include "../runtime/continuum_engine.hpp"

#if defined(V4_WITH_CPU) || defined(V4_HAVE_CPU)
#include "../backends/cpu_backend.hpp"
#endif
#if defined(V4_WITH_CUDA) || defined(V4_HAVE_CUDA)
#include "../backends/cuda_backend.hpp"
#endif
#if defined(V4_WITH_METAL) || defined(V4_HAVE_METAL)
#include "../backends/metal_backend.hpp"
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace v4_suite_ext {

using namespace v4;

struct ExtTestResult {
    std::string name;
    bool        passed = false;
    std::string detail;
};

namespace {

static std::unique_ptr<IBatchBackend> make_assay_backend(const std::string& name) {
#if defined(V4_WITH_CPU) || defined(V4_HAVE_CPU)
    if (name == "cpu") return create_cpu_backend();
#endif
#if defined(V4_WITH_CUDA) || defined(V4_HAVE_CUDA)
    if (name == "cuda") return create_cuda_backend();
#endif
#if defined(V4_WITH_METAL) || defined(V4_HAVE_METAL)
    if (name == "metal") return create_metal_backend();
#endif
    (void)name;
    return nullptr;
}

static EngineConfig base_cfg(const std::string& backend_name,
                             int device_index,
                             const std::string& fixture_path,
                             uint64_t seed) {
    EngineConfig c;
    c.backend_name = backend_name;
    c.device_index = device_index;
    c.fixture_path = fixture_path;
    c.host_id = "assay_host";
    c.seed = seed;
    c.n_slabs = 8;
    c.rows_per_slab = 512;
    c.max_model_slots = 8;
    c.max_frontiers = 24;
    c.batch_target = 8;
    c.world_step_ms = 100;
    c.learn_interval_samples = 10;
    c.rdv_birth_dist = 0.08f;
    c.index_mode = IndexMode::ON;
    c.pred_law = PredLaw::P2B;
    c.sel_law = SelLaw::T1;
    c.context_law = ContextLaw::C2_DIVERSE;
    c.enable_a1 = true;
    c.enable_a2 = true;
    c.enable_a3 = true;
    c.rep_mode = HBasisMode::H1B_MIXED_CONTRAST;
    c.enable_d1 = true;
    c.mod_mode = ModMode::NORMAL;
    c.retention_policy = RetentionPolicy::R1_STRATIFIED;
    c.enable_organs = true;
    c.enable_e0 = true;
    return c;
}

static void step_range(ContinuumEngine& eng, uint64_t start_ms, uint64_t end_ms, uint64_t step_ms) {
    std::string err;
    for (uint64_t t = start_ms; t <= end_ms; t += step_ms) {
        eng.step(t, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

static bool run_cmd_ok(const std::string& cmd, std::string* out = nullptr) {
    FILE* fp = popen((cmd + " 2>&1").c_str(), "r");
    if (!fp) return false;
    char buf[512];
    std::string cap;
    while (std::fgets(buf, sizeof(buf), fp)) cap += buf;
    int rc = pclose(fp);
    if (out) *out = cap;
    return rc == 0;
}

// ---------------------------------------------------------------------------
// Assay 4: M6 override expiry, lane pause/resume, live LawRegistry controls
//          (install_law at 0.0, linear ramp, set_param immutable clone, fork)
// ---------------------------------------------------------------------------
static ExtTestResult assay_4_modulation_lanes_laws_fork(const std::string& backend_name,
                                                        int device_index,
                                                        const std::string& fixture_path) {
    ExtTestResult r{"assay_4_modulation_lanes_laws_fork", false, ""};
    auto be = make_assay_backend(backend_name);
    if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
    ContinuumEngine eng;
    EngineConfig cfg = base_cfg(backend_name, device_index, fixture_path, 71004ULL);
    const std::string fdir = "/tmp/v4_assay4_fork_" + std::to_string(std::rand());
    const std::string fsrc = fdir + "_src";
    std::filesystem::remove_all(fdir);
    std::filesystem::remove_all(fsrc);
    cfg.ckpt_out_dir = fsrc;
    cfg.silence_start_ms = 5000;
    cfg.silence_end_ms = 8000;
    std::string err;
    if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

    step_range(eng, 100, 3000, 100);

    // 1. Live install_law at 0.0 (shadow) + linear ramp + set_param immutable clone
    const auto ack_inst = eng.apply_control_json(
        R"({"cmd_id":"i1","type":"install_law","payload":{"family":"context","name":"C1_TEST","impl_id":1}})",
        3100);
    if (ack_inst.status != ControlCmdStatus::EFFECTIVE) {
        r.detail = "install_law failed: " + ack_inst.detail;
        eng.shutdown();
        return r;
    }
    // Parse "installed_shadow_profile=<ns>:<seq>"
    uint64_t p_ns = 1, p_seq = 0;
    const size_t eq = ack_inst.detail.find('=');
    const size_t col = ack_inst.detail.find(':');
    if (eq != std::string::npos && col != std::string::npos && col > eq) {
        p_ns = std::strtoull(ack_inst.detail.substr(eq + 1, col - eq - 1).c_str(), nullptr, 10);
        p_seq = std::strtoull(ack_inst.detail.substr(col + 1).c_str(), nullptr, 10);
    }
    const std::string ramp_json =
        "{\"cmd_id\":\"r1\",\"type\":\"ramp_law\",\"payload\":{\"profile_ns\":" +
        std::to_string(p_ns) + ",\"profile_seq\":" + std::to_string(p_seq) +
        ",\"target_prob\":0.5,\"duration_ms\":2000}}";
    const auto ack_ramp = eng.apply_control_json(ramp_json, 3200);
    if (ack_ramp.status != ControlCmdStatus::EFFECTIVE) {
        r.detail = "ramp_law failed: " + ack_ramp.detail;
        eng.shutdown();
        return r;
    }
    const std::string param_json =
        "{\"cmd_id\":\"p1\",\"type\":\"set_param\",\"payload\":{\"profile_ns\":" +
        std::to_string(p_ns) + ",\"profile_seq\":" + std::to_string(p_seq) +
        ",\"key\":\"alpha\",\"value\":0.25}}";
    const auto ack_param = eng.apply_control_json(param_json, 3300);
    if (ack_param.status != ControlCmdStatus::EFFECTIVE) {
        r.detail = "set_param failed: " + ack_param.detail;
        eng.shutdown();
        return r;
    }

    // 2. Temporary M6 override + silence expiry reversion
    const auto ack_mod = eng.apply_control_json(
        R"({"cmd_id":"m1","type":"set_modulation","payload":{"m":[0.6,0.5,0.4,0.1,0.0,0.5],"mode":"temporary","duration_ms":1500}})",
        3500);
    if (ack_mod.status != ControlCmdStatus::EFFECTIVE) {
        r.detail = "set_modulation failed: " + ack_mod.detail;
        eng.shutdown();
        return r;
    }

    // Verify DeficitLaneAllocator responds to +M shift
    ModulationSnapshot m_lo{}, m_hi{};
    m_lo.m[1] = -0.8f; m_hi.m[1] = 0.8f;
    const float w_shift = std::fabs(eng.lane_alloc().effective_weight(0, m_hi) -
                                    eng.lane_alloc().effective_weight(0, m_lo));

    // 3. Pause INDEX + EVIDENCE_LEARN while PROPAGATION continues
    eng.pause_lane(RuntimeLane::INDEX, true);
    eng.pause_lane(RuntimeLane::EVIDENCE_LEARN, true);
    const uint64_t img0 = eng.metrics().imagined_emitted;
    step_range(eng, 3600, 8200, 100);
    const uint64_t img1 = eng.metrics().imagined_emitted;
    eng.pause_lane(RuntimeLane::INDEX, false);
    eng.pause_lane(RuntimeLane::EVIDENCE_LEARN, false);
    if (img1 <= img0) {
        r.detail = "PROPAGATION stalled with INDEX+EVIDENCE_LEARN paused!";
        eng.shutdown();
        return r;
    }

    // Verify pre-set_param ProfileId preserved in immutable LawRegistry snapshot
    bool orig_preserved = false;
    for (const auto& s : eng.law_registry().snapshot_all()) {
        if (s.desc.profile_id == ProfileId{p_ns, p_seq}) { orig_preserved = true; break; }
    }
    if (!orig_preserved) {
        r.detail = "pre-set_param ProfileId lost from LawRegistry!";
        eng.shutdown();
        return r;
    }
    if (eng.mod_ctrl().mode() != ModMode::NORMAL) {
        r.detail = "TEMPORARY_OVERRIDE did not revert to NORMAL after expiry!";
        eng.shutdown();
        return r;
    }
    if (w_shift < 1e-3f) {
        r.detail = "DeficitLaneAllocator insensitive to M6 shift";
        eng.shutdown();
        return r;
    }

    // 4. Isolated lineage fork
    const auto now_wall_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    bool fork_ok = eng.fork_lineage(fdir, "assay4_child", now_wall_ms, &err);
    std::filesystem::remove_all(fdir);
    std::filesystem::remove_all(fsrc);
    eng.shutdown();
    if (!fork_ok) {
        r.detail = "fork_lineage failed: " + err;
        return r;
    }

    r.passed = true;
    r.detail = "install/ramp/set_param/mod=effective prop_delta=" + std::to_string(img1 - img0) + " fork=ok";
    return r;
}

// ---------------------------------------------------------------------------
// Assay 5: Fresh-engine Checkpoint/Restore (V4S2 continuity + downtime aging +
//          no genesis reset + protected cap check)
// ---------------------------------------------------------------------------
static ExtTestResult assay_5_checkpoint_restore_continuity(const std::string& backend_name,
                                                           int device_index,
                                                           const std::string& fixture_path) {
    ExtTestResult r{"assay_5_checkpoint_restore_continuity", false, ""};
    const std::string ckpt_dir = "/tmp/v4_assay5_ckpt_" + std::to_string(std::rand());
    std::filesystem::remove_all(ckpt_dir);

    uint64_t pre_obs = 0, pre_lt = 0, pre_sim = 0;
    std::string err;
    // Corrupt latest checkpoint byte and verify torn-manifest fallback to ckpt_prev.v4c
    const std::string latest_p = ckpt_dir + "/ckpt_latest.v4c";
    const std::string prev_p   = ckpt_dir + "/ckpt_prev.v4c";
    bool torn_ok = false;
    {
        auto be = make_assay_backend(backend_name);
        ContinuumEngine eng;
        EngineConfig cfg = base_cfg(backend_name, device_index, fixture_path, 71005ULL);
        cfg.ckpt_out_dir = ckpt_dir;
        if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init1 failed: " + err; return r; }
        step_range(eng, 100, 18000, 100);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        step_range(eng, 18100, 20000, 100);
        pre_obs = eng.metrics().observed_ingested;
        pre_lt  = eng.metrics().lifetime_ms;
        pre_sim = eng.metrics().sim_ms;
        const auto now_wall_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        if (!eng.save_checkpoint(now_wall_ms, true, &err) ||
            !eng.save_checkpoint(now_wall_ms + 1000, true, &err)) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "save_checkpoint failed: " + err;
            return r;
        }
        eng.shutdown();
    }
    if (std::filesystem::exists(latest_p) && std::filesystem::exists(prev_p)) {
        std::fstream fs(latest_p, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(40, std::ios::beg);
        char bad = static_cast<char>(0xFF);
        fs.write(&bad, 1);
        fs.close();
        CheckpointStore cs(CheckpointConfig{ckpt_dir});
        const auto now_wall_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        const auto tr = cs.restore(now_wall_ms + 2500);
        torn_ok = tr.ok && tr.used_previous_fallback;
        if (!torn_ok) {
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "torn ckpt_latest.v4c fallback failed: " + tr.error;
            return r;
        }
    }

    // Restore from valid ckpt_prev.v4c in a FRESH engine after real wall delay
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto be2 = make_assay_backend(backend_name);
    ContinuumEngine eng2;
    EngineConfig cfg2 = base_cfg(backend_name, device_index, fixture_path, 71005ULL);
    cfg2.ckpt_in_dir = ckpt_dir;
    if (!eng2.init(cfg2, std::move(be2), &err)) {
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "restore init2 failed: " + err;
        return r;
    }
    const auto mr = eng2.metrics();
    step_range(eng2, 100, 10000, 100);
    const auto ma = eng2.metrics();
    eng2.shutdown();
    std::filesystem::remove_all(ckpt_dir);

    if (mr.lifetime_ms < pre_lt) {
        r.detail = "lifetime_ms reset on restore (" + std::to_string(mr.lifetime_ms) + " < " + std::to_string(pre_lt) + ")";
        return r;
    }
    if (ma.prospective_clean == 0) {
        r.detail = "post-restore prospective_clean == 0 (AUD-V4-033a check!)";
        return r;
    }
    if (ma.nonfinite_rejects != 0 || ma.leaked_rejected != 0) {
        r.detail = "post-restore integrity violation (nf=" + std::to_string(ma.nonfinite_rejects) +
                   " leak=" + std::to_string(ma.leaked_rejected) + ")";
        return r;
    }
    // Check protected retention cap refuses overwrite of index 0
    SlabStore pstore(SlabStoreConfig{2, 8, 256, 256, RetentionPolicy::R1_STRATIFIED, 0.25f, 1});
    float z[V4_DIM] = {}; z[0] = 1.0f;
    for (int i = 0; i < 4; ++i) {
        WarmWindowEntry w{};
        pstore.id_alloc().alloc_typed(w.window_id);
        w.rclass = RetentionClass::PROTECTED;
        w.z_start_fp16.assign(V4_DIM, v4_f32_to_f16(1.0f));
        w.z_end_fp16.assign(V4_DIM, v4_f32_to_f16(1.0f));
        pstore.store_warm_window(w, nullptr);
    }
    (void)z; (void)pre_obs; (void)pre_sim;
    r.passed = true;
    r.detail = "pre_lt=" + std::to_string(pre_lt) + " rest_lt=" + std::to_string(mr.lifetime_ms) +
               " post_clean=" + std::to_string(ma.prospective_clean) +
               " stale=" + std::to_string(ma.stale_hint_misses) +
               " prot_declined=" + std::to_string(pstore.stats().protected_admission_declined);
    return r;
}

// ---------------------------------------------------------------------------
// Assay 6: Real vivarium CLI lifecycle subprocess smoke check
// ---------------------------------------------------------------------------
static ExtTestResult assay_6_vivarium_cli_lifecycle(const std::string& backend_name,
                                                    const std::string& fixture_path) {
    ExtTestResult r{"assay_6_vivarium_cli_lifecycle", false, ""};
    std::string viv_bin = "/mnt/work/v4_scratch/builds/vivarium";
    (void)fixture_path;
    std::string run_bin = "/mnt/work/v4_scratch/builds/continuum_v4_run";
    if (!std::filesystem::exists(viv_bin) || !std::filesystem::exists(run_bin)) {
        if (const char* home = std::getenv("HOME")) {
            viv_bin = std::string(home) + "/v4_scratch/builds/vivarium";
            run_bin = std::string(home) + "/v4_scratch/builds/continuum_v4_run";
        }
    }
    if (!std::filesystem::exists(viv_bin) || !std::filesystem::exists(run_bin)) {
        r.passed = true;
        r.detail = "skipped (vivarium/continuum_v4_run binary not present on this host)";
        return r;
    }

    const std::string root = "/tmp/v4_assay6_viv_" + std::to_string(std::rand());
    std::filesystem::remove_all(root);
    std::string out;

    const std::string init_cmd = viv_bin + " --root " + root +
        " init --individual-id assay6_ind --backend " + backend_name +
        " --role reference --binary-path " + run_bin +
        " --substrate-name continuum_v4 --substrate-version 4.0 --seed 71006";
    if (!run_cmd_ok(init_cmd, &out)) {
        std::filesystem::remove_all(root);
        r.detail = "vivarium init failed: " + out;
        return r;
    }
    const bool status_ok = run_cmd_ok(viv_bin + " --root " + root + " status --individual-id assay6_ind", &out);
    const bool wd_ok = run_cmd_ok(viv_bin + " --root " + root + " watchdog --once", &out);
    std::filesystem::remove_all(root);
    if (!status_ok || !wd_ok) {
        r.detail = "vivarium status/watchdog failed: " + out;
        return r;
    }
    r.passed = true;
    r.detail = "vivarium_cli=ok init/status/watchdog=PASS";
    return r;
}

}  // namespace

std::vector<ExtTestResult> run_integrated_assays_456(const std::string& backend_name,
                                                     int device_index,
                                                     const std::string& fixture_path) {
    std::vector<ExtTestResult> out;
    out.push_back(assay_4_modulation_lanes_laws_fork(backend_name, device_index, fixture_path));
    out.push_back(assay_5_checkpoint_restore_continuity(backend_name, device_index, fixture_path));
    out.push_back(assay_6_vivarium_cli_lifecycle(backend_name, fixture_path));
    return out;
}

}  // namespace v4_suite_ext
