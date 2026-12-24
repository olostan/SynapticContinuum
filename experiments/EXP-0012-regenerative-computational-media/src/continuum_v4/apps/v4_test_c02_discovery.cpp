// SynapticContinuum V4 (Gen-2) — Discovery Verification Tests (Bug B + Track 1).
// Tests:
//   (a) Bug B: train_dev -> holdout_scope split-transition restore keeps watermarks
//       monotonic and settles prospective commitments (evidence_matched > 0, leaked_rejected == 0).
//   (b) Track 1: --enable-silence-consolidation produces dormant_revivals > 0,
//       a3_bridges > 0, and is_native_hypothesis == 1 relations (origin_flags == 4u)
//       while --inhibit-endogenous-prop produces 0.
//   (c) Track 1 sham control: --silence-sham-replay runs compute-matched random
//       selection tagged with native_silence_sham_replay provenance.

#include "../backends/cpu_backend.hpp"
#include "../runtime/continuum_engine.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>

namespace fs = std::filesystem;
using namespace v4;

namespace {

int g_failures = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
        ++g_failures;
    }
}

EngineConfig make_base_cfg(const std::string& fixture_path,
                           const std::string& items_path,
                           const std::string& split) {
    EngineConfig cfg;
    cfg.backend_name = "cpu";
    cfg.fixture_path = fixture_path;
    cfg.c02_items_path = items_path;
    cfg.c02_split = split;
    cfg.n_tracks = 2u;
    cfg.world_step_ms = 50u;
    cfg.batch_target = 8u;
    cfg.max_frontiers = 32u;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.enable_actions = false;
    cfg.observer_enabled = false;
    cfg.pred_law = PredLaw::P1;
    cfg.sel_law = SelLaw::T1;
    cfg.context_law = ContextLaw::C2_DIVERSE;
    cfg.enable_a1 = true;
    cfg.enable_a3 = true;
    cfg.ckpt_interval_ms = 0;
    cfg.seed = 20261223ULL;
    return cfg;
}

uint64_t count_native_hyp_relations(const ContinuumEngine& eng,
                                    uint64_t* out_origin4 = nullptr,
                                    uint64_t* out_sham = nullptr) {
    auto snap = eng.relation_store().snapshot();
    uint64_t cnt = 0, o4 = 0, sham = 0;
    const uint64_t sham_hash = fnv1a64_cstr("native_silence_sham_replay");
    if (snap) {
        for (const auto& r : snap->records) {
            if (r.is_native_hypothesis == 1u) {
                ++cnt;
                if (r.origin_flags == 4u) ++o4;
                if (r.source_id_hash == sham_hash) ++sham;
            }
        }
    }
    if (out_origin4) *out_origin4 = o4;
    if (out_sham) *out_sham = sham;
    return cnt;
}

void test_split_transition_restore(const std::string& fixture_path,
                                   const std::string& items_path,
                                   const std::string& tmp_root) {
    const std::string ckpt_dir = (fs::path(tmp_root) / "ckpt_train_dev").string();
    std::error_code ec;
    fs::remove_all(ckpt_dir, ec);
    fs::create_directories(ckpt_dir, ec);

    std::string err;
    uint64_t phase1_obs = 0;
    uint64_t phase1_rel_seq = 0;

    // Phase 1: train_dev run + checkpoint save
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "train_dev");
        cfg.ckpt_out_dir = ckpt_dir;
        ContinuumEngine eng;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] phase1 init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        uint64_t t_ms = 0;
        for (int i = 0; i < 160; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] phase1 step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
        }
        const auto m1 = eng.metrics();
        phase1_obs = m1.observed_ingested;
        phase1_rel_seq = eng.scope_store().max_public_release_seq();
        if (!eng.save_checkpoint(10000ULL, true, &err)) {
            std::printf("[FAIL] phase1 save_checkpoint: %s\n", err.c_str());
            ++g_failures;
            eng.shutdown();
            return;
        }
        eng.shutdown();
    }
    check(phase1_obs > 0, "split_transition: phase1 train_dev ingested observations");
    std::printf("  phase1 train_dev obs=%llu max_rel_seq=%llu\n",
                static_cast<unsigned long long>(phase1_obs),
                static_cast<unsigned long long>(phase1_rel_seq));

    // Phase 2: restore train_dev checkpoint into holdout_scope split
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "holdout_scope");
        cfg.ckpt_in_dir = ckpt_dir;
        cfg.ckpt_out_dir = "";
        ContinuumEngine eng;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] phase2 init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        const auto m_init = eng.metrics();
        check(m_init.restore_transition_applied, "split_transition: restore_transition_applied == true");
        check(m_init.restore_transition_release_seq > 0,
              "split_transition: restore_transition_release_seq > 0");

        uint64_t t_ms = 0;
        for (int i = 0; i < 200; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] phase2 step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        // Allow async evidence/learner thread a bounded drain window (esp. under TSan).
        for (int w = 0; w < 40 && eng.metrics().evidence_matched == 0; ++w) {
            t_ms += 25ULL;
            (void)eng.step(t_ms, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        const auto m2 = eng.metrics();
        const auto ms = eng.matcher().stats();
        std::printf("  phase2 holdout_scope obs=%llu batches=%llu commits=%llu evidence_matched=%llu leaked_rejected=%llu in_sil=%d front_rdy=%u (offered=%llu admitted=%llu open=%zu ev_cnt=%zu assessable=%llu expired=%llu)\n",
                    static_cast<unsigned long long>(m2.observed_ingested),
                    static_cast<unsigned long long>(m2.batches_executed),
                    static_cast<unsigned long long>(m2.commitments_admitted),
                    static_cast<unsigned long long>(m2.evidence_matched),
                    static_cast<unsigned long long>(m2.leaked_rejected),
                    m2.in_silence ? 1 : 0,
                    m2.ready_breadth,
                    static_cast<unsigned long long>(ms.offered),
                    static_cast<unsigned long long>(ms.admitted),
                    eng.matcher().open_count(),
                    eng.matcher().evidence_count(),
                    static_cast<unsigned long long>(ms.assessable),
                    static_cast<unsigned long long>(ms.expired));
        check(m2.observed_ingested > 0, "split_transition: phase2 observed_ingested > 0");
        check(m2.evidence_matched > 0, "split_transition: phase2 evidence_matched > 0");
        check(m2.leaked_rejected == 0, "split_transition: phase2 leaked_rejected == 0");
        check(m2.finite_ok, "split_transition: phase2 finite_ok == true");
        eng.shutdown();
    }

    fs::remove_all(ckpt_dir, ec);
}

void run_silence_arm(const std::string& fixture_path,
                     const std::string& items_path,
                     bool enable_consol,
                     bool sham_replay,
                     bool inhibit_endo,
                     const char* label,
                     EngineMetrics& out_metrics,
                     uint64_t& out_native_hyps,
                     uint64_t& out_origin4,
                     uint64_t& out_sham) {
    EngineConfig cfg = make_base_cfg(fixture_path, items_path, "train_dev");
    cfg.enable_silence_consolidation = enable_consol;
    cfg.silence_sham_replay = sham_replay;
    cfg.inhibit_endogenous_prop = inhibit_endo;
    cfg.silence_start_ms = 1200ULL;
    cfg.silence_end_ms = 4000ULL;
    cfg.ckpt_out_dir = "";

    ContinuumEngine eng;
    std::string err;
    if (!eng.init(cfg, create_cpu_backend(), &err)) {
        std::printf("[FAIL] %s init: %s\n", label, err.c_str());
        ++g_failures;
        return;
    }

    // Step across pre-silence (0..1200ms) and into silence window (1200..3500ms)
    uint64_t t_ms = 0;
    for (int i = 0; i < 140; ++i) {
        t_ms += 25ULL;
        if (!eng.step(t_ms, &err)) {
            std::printf("[FAIL] %s step %d: %s\n", label, i, err.c_str());
            ++g_failures;
            eng.shutdown();
            return;
        }
    }
    out_metrics = eng.metrics();
    out_native_hyps = count_native_hyp_relations(eng, &out_origin4, &out_sham);
    std::printf("  %s: obs=%llu in_sil=%d consol_steps=%llu revivals=%llu a3=%llu nat_hyps=%llu(o4=%llu,sham=%llu) replay_ref=%llu\n",
                label,
                static_cast<unsigned long long>(out_metrics.observed_ingested),
                out_metrics.in_silence ? 1 : 0,
                static_cast<unsigned long long>(out_metrics.silence_consol_steps),
                static_cast<unsigned long long>(out_metrics.dormant_revivals),
                static_cast<unsigned long long>(out_metrics.a3_bridges),
                static_cast<unsigned long long>(out_native_hyps),
                static_cast<unsigned long long>(out_origin4),
                static_cast<unsigned long long>(out_sham),
                static_cast<unsigned long long>(out_metrics.silence_replay_refreshes));
    eng.shutdown();
}

void test_silence_consolidation(const std::string& fixture_path,
                                const std::string& items_path) {
    EngineMetrics m_active{}, m_inhib{}, m_sham{};
    uint64_t hyps_active = 0, o4_active = 0, sham_active = 0;
    uint64_t hyps_inhib = 0, o4_inhib = 0, sham_inhib = 0;
    uint64_t hyps_sham = 0, o4_sham = 0, sham_sham = 0;

    run_silence_arm(fixture_path, items_path,
                    /*enable_consol=*/true, /*sham_replay=*/false, /*inhibit_endo=*/false,
                    "active_consol", m_active, hyps_active, o4_active, sham_active);
    run_silence_arm(fixture_path, items_path,
                    /*enable_consol=*/true, /*sham_replay=*/false, /*inhibit_endo=*/true,
                    "inhibited_ctrl", m_inhib, hyps_inhib, o4_inhib, sham_inhib);
    run_silence_arm(fixture_path, items_path,
                    /*enable_consol=*/false, /*sham_replay=*/true, /*inhibit_endo=*/false,
                    "sham_replay", m_sham, hyps_sham, o4_sham, sham_sham);

    check(m_active.silence_consol_steps > 0, "silence_consol: active silence_consol_steps > 0");
    check(m_active.dormant_revivals > 0, "silence_consol: active dormant_revivals > 0");
    check(m_active.a3_bridges > 0, "silence_consol: active a3_bridges > 0");
    check(hyps_active > 0 && o4_active == hyps_active,
          "silence_consol: active emitted is_native_hypothesis==1 with origin_flags==4");
    check(sham_active == 0, "silence_consol: active has zero sham-tagged hypotheses");

    check(m_inhib.silence_consol_steps == 0, "silence_inhibited: silence_consol_steps == 0");
    check(m_inhib.dormant_revivals == 0, "silence_inhibited: dormant_revivals == 0");
    check(m_inhib.native_hyp_relations_emitted == 0, "silence_inhibited: native_hyp_relations_emitted == 0");
    check(hyps_inhib == 0, "silence_inhibited: zero native hypothesis relations in RelationStore");

    check(m_sham.silence_consol_steps > 0, "silence_sham: silence_consol_steps > 0");
    check(m_sham.dormant_revivals > 0, "silence_sham: dormant_revivals > 0");
    check(hyps_sham > 0 && sham_sham == hyps_sham,
          "silence_sham: hypotheses tagged with native_silence_sham_replay provenance");
}

void test_same_split_continuation(const std::string& fixture_path,
                                  const std::string& items_path,
                                  const std::string& tmp_root) {
    const std::string ckpt_dir = tmp_root + "/b2_same_split_ckpt";
    std::error_code ec;
    fs::remove_all(ckpt_dir, ec);
    fs::create_directories(ckpt_dir, ec);

    uint64_t p1_obs = 0;
    uint64_t p1_ev = 0;
    size_t p1_open = 0;
    uint64_t p1_rel_seq = 0;
    uint64_t p1_end_sim = 0;

    // Phase 1: run train_dev mid-stream, checkpoint while open eligible commitments exist.
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "train_dev");
        cfg.ckpt_out_dir = ckpt_dir;
        ContinuumEngine eng;
        std::string err;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] b2 phase1 init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        uint64_t t_ms = 0;
        for (int i = 0; i < 65; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] b2 phase1 step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
        }
        const EngineMetrics m1 = eng.metrics();
        p1_obs = m1.observed_ingested;
        p1_ev = m1.evidence_matched;
        p1_open = eng.matcher().open_count();
        p1_rel_seq = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        p1_end_sim = eng.c02_world() ? eng.c02_world()->saved_sim_ms() : 0ULL;
        std::printf("  b2 phase1 train_dev obs=%llu ev=%llu open=%zu rel_seq=%llu saved_sim=%llu\n",
                    static_cast<unsigned long long>(p1_obs),
                    static_cast<unsigned long long>(p1_ev),
                    p1_open,
                    static_cast<unsigned long long>(p1_rel_seq),
                    static_cast<unsigned long long>(p1_end_sim));
        check(p1_obs > 10 && p1_obs < 100, "b2_same_split: phase1 stopped mid-stream");
        check(p1_rel_seq == p1_obs, "b2_same_split: phase1 release_seq == obs");
        const uint64_t real_wall_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        if (!eng.save_checkpoint(real_wall_ms, /*force=*/true, &err)) {
            std::printf("[FAIL] b2 phase1 save_checkpoint: %s\n", err.c_str());
            ++g_failures;
            eng.shutdown();
            return;
        }
        eng.shutdown();
    }

    // Read exact open commitment count serialized inside the checkpoint's EvidenceMatcher state.
    size_t ckpt_open_count = 0;
    {
        CheckpointConfig ccfg;
        ccfg.dir = ckpt_dir;
        CheckpointStore cs(ccfg);
        const uint64_t real_wall_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        auto rr = cs.restore(real_wall_ms);
        check(rr.ok, "b2_same_split: checkpoint restore ok");
        EvidenceMatcher probe_em;
        probe_em.deserialize_state(rr.payload.evidence_matcher_state.data(),
                                   rr.payload.evidence_matcher_state.size());
        ckpt_open_count = probe_em.open_count();
        check(ckpt_open_count > 0, "b2_same_split: checkpoint captured >0 open commitments");
    }

    // Phase 2: restore SAME split (train_dev -> train_dev) — MUST NOT trigger split transition!
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "train_dev");
        cfg.ckpt_in_dir = ckpt_dir;
        ContinuumEngine eng;
        std::string err;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] b2 phase2 init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        const EngineMetrics m0 = eng.metrics();
        const size_t open_after_restore = eng.matcher().open_count();
        const uint64_t rel_after_restore = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        const size_t cur_after_restore = eng.c02_world() ? eng.c02_world()->active_cursor() : 0u;
        check(!m0.restore_transition_applied, "b2_same_split: restore_transition_applied == false");
        check(rel_after_restore == p1_rel_seq, "b2_same_split: release_seq preserved exactly on restore");
        check(cur_after_restore == p1_obs, "b2_same_split: cursor preserved exactly (zero replay/skip)");
        std::printf("  b2 restore open: ckpt=%zu after_init=%zu\n", ckpt_open_count, open_after_restore);
        check(open_after_restore > 0 && open_after_restore <= ckpt_open_count,
              "b2_same_split: open pending commitments survived restore");

        uint64_t t_ms = 0;
        for (int i = 0; i < 65; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] b2 phase2 step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
        }
        // Allow async evidence/learner thread a short bounded drain window (esp. under TSan).
        for (int w = 0; w < 20 && eng.metrics().evidence_matched == 0; ++w) {
            t_ms += 25ULL;
            (void)eng.step(t_ms, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        const EngineMetrics m2 = eng.metrics();
        const uint64_t rel_after_run = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        const size_t cur_after_run = eng.c02_world() ? eng.c02_world()->active_cursor() : 0u;
        std::printf("  b2 phase2 train_dev new_obs=%llu total_cur=%zu rel_seq=%llu ev=%llu leak=%llu\n",
                    static_cast<unsigned long long>(m2.observed_ingested),
                    cur_after_run,
                    static_cast<unsigned long long>(rel_after_run),
                    static_cast<unsigned long long>(m2.evidence_matched),
                    static_cast<unsigned long long>(m2.leaked_rejected));
        check(m2.observed_ingested > 0, "b2_same_split: phase2 ingested new observations");
        check(cur_after_run == p1_obs + m2.observed_ingested,
              "b2_same_split: cursor advanced cleanly with zero replay or skip");
        check(rel_after_run == p1_rel_seq + m2.observed_ingested,
              "b2_same_split: release_seq advanced strictly monotonically");
        check(m2.evidence_matched > 0, "b2_same_split: continued commitments settled");
        check(m2.leaked_rejected == 0, "b2_same_split: zero leaked_rejected");
        eng.shutdown();
    }

    fs::remove_all(ckpt_dir, ec);
}

void test_fork_from_distinct_split(const std::string& fixture_path,
                                   const std::string& items_path,
                                   const std::string& tmp_root) {
    const std::string ckpt_dir = tmp_root + "/b2_fork_parent_ckpt";
    std::error_code ec;
    fs::remove_all(ckpt_dir, ec);
    fs::create_directories(ckpt_dir, ec);

    uint64_t p1_rel_seq = 0;
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "train_dev");
        cfg.c02_split_explicit = true;
        cfg.ckpt_out_dir = ckpt_dir;
        ContinuumEngine eng;
        std::string err;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] b2_fork phase1 init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        uint64_t t_ms = 0;
        for (int i = 0; i < 65; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] b2_fork phase1 step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
        }
        p1_rel_seq = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        const uint64_t real_wall_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        if (!eng.save_checkpoint(real_wall_ms, /*force=*/true, &err)) {
            std::printf("[FAIL] b2_fork save_checkpoint: %s\n", err.c_str());
            ++g_failures;
            eng.shutdown();
            return;
        }
        eng.shutdown();
    }

    // Fork using ONLY fork_from_dir + ckpt_out_dir (ckpt_in_dir empty) with explicit distinct split holdout_scope
    const std::string child_ckpt_dir = tmp_root + "/b2_fork_child_ckpt";
    fs::remove_all(child_ckpt_dir, ec);
    fs::create_directories(child_ckpt_dir, ec);
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "holdout_scope");
        cfg.c02_split_explicit = true;
        cfg.ckpt_in_dir = "";
        cfg.fork_from_dir = ckpt_dir;
        cfg.ckpt_out_dir = child_ckpt_dir;
        ContinuumEngine eng;
        std::string err;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] b2_fork child init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        const EngineMetrics m0 = eng.metrics();
        check(m0.restore_transition_applied, "b2_fork_distinct: restore_transition_applied == true");
        check(eng.c02_world() && eng.c02_world()->split() == C02Split::HOLDOUT_SCOPE,
              "b2_fork_distinct: active schedule is HOLDOUT_SCOPE");
        check(m0.effective_world_split == "c02:holdout_scope",
              "b2_fork_distinct: effective_world_split == c02:holdout_scope");
        check(m0.restore_transition_release_seq >= p1_rel_seq,
              "b2_fork_distinct: transition release_seq >= parent");

        uint64_t t_ms = 0;
        for (int i = 0; i < 160; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] b2_fork child step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (int w = 0; w < 40 && eng.metrics().evidence_matched == 0; ++w) {
            t_ms += 25ULL;
            (void)eng.step(t_ms, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const EngineMetrics m2 = eng.metrics();
        std::printf("  b2_fork_distinct: eff=%s obs=%llu ev=%llu leak=%llu\n",
                    m2.effective_world_split.c_str(),
                    static_cast<unsigned long long>(m2.observed_ingested),
                    static_cast<unsigned long long>(m2.evidence_matched),
                    static_cast<unsigned long long>(m2.leaked_rejected));
        check(m2.observed_ingested > 0, "b2_fork_distinct: ingested holdout_scope obs");
        check(m2.evidence_matched > 0, "b2_fork_distinct: settled evidence_matched > 0");
        check(m2.leaked_rejected == 0, "b2_fork_distinct: leaked_rejected == 0");
        eng.shutdown();
    }

    fs::remove_all(ckpt_dir, ec);
    fs::remove_all(child_ckpt_dir, ec);
}

void test_restore_omitted_split_inherits_saved(const std::string& fixture_path,
                                               const std::string& items_path,
                                               const std::string& tmp_root) {
    const std::string ckpt_dir = tmp_root + "/b2_inherit_ckpt";
    std::error_code ec;
    fs::remove_all(ckpt_dir, ec);
    fs::create_directories(ckpt_dir, ec);

    uint64_t p1_obs = 0;
    uint64_t p1_rel_seq = 0;
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "train_dev");
        cfg.c02_split_explicit = true;
        cfg.ckpt_out_dir = ckpt_dir;
        ContinuumEngine eng;
        std::string err;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] b2_inherit phase1 init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        uint64_t t_ms = 0;
        for (int i = 0; i < 65; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] b2_inherit phase1 step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
        }
        p1_obs = eng.metrics().observed_ingested;
        p1_rel_seq = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        const uint64_t real_wall_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        if (!eng.save_checkpoint(real_wall_ms, /*force=*/true, &err)) {
            std::printf("[FAIL] b2_inherit save_checkpoint: %s\n", err.c_str());
            ++g_failures;
            eng.shutdown();
            return;
        }
        eng.shutdown();
    }

    // Ordinary restore with omitted --c02-split / --c02-suffix-swap-arm (defaults: "all", 0, explicit=false)
    {
        EngineConfig cfg = make_base_cfg(fixture_path, items_path, "all");
        cfg.c02_split_explicit = false;
        cfg.c02_suffix_swap_arm = 0u;
        cfg.c02_suffix_swap_arm_explicit = false;
        cfg.ckpt_in_dir = ckpt_dir;
        ContinuumEngine eng;
        std::string err;
        if (!eng.init(cfg, create_cpu_backend(), &err)) {
            std::printf("[FAIL] b2_inherit restore init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        const EngineMetrics m0 = eng.metrics();
        const size_t cur0 = eng.c02_world() ? eng.c02_world()->active_cursor() : 0u;
        const uint64_t rel0 = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        check(!m0.restore_transition_applied, "b2_inherit: restore_transition_applied == false");
        check(eng.c02_world() && eng.c02_world()->split() == C02Split::TRAIN_DEV,
              "b2_inherit: inherited saved TRAIN_DEV split");
        check(m0.effective_world_split == "c02:train_dev",
              "b2_inherit: effective_world_split == c02:train_dev");
        check(cur0 == p1_obs, "b2_inherit: cursor preserved exactly");
        check(rel0 == p1_rel_seq, "b2_inherit: release_seq preserved exactly");

        uint64_t t_ms = 0;
        for (int i = 0; i < 40; ++i) {
            t_ms += 25ULL;
            if (!eng.step(t_ms, &err)) {
                std::printf("[FAIL] b2_inherit step %d: %s\n", i, err.c_str());
                ++g_failures;
                eng.shutdown();
                return;
            }
        }
        const EngineMetrics m2 = eng.metrics();
        const size_t cur2 = eng.c02_world() ? eng.c02_world()->active_cursor() : 0u;
        const uint64_t rel2 = eng.c02_world() ? eng.c02_world()->public_release_seq() : 0ULL;
        std::printf("  b2_inherit: eff=%s cur=%zu->%zu rel=%llu->%llu new_obs=%llu leak=%llu\n",
                    m2.effective_world_split.c_str(),
                    cur0, cur2,
                    static_cast<unsigned long long>(rel0),
                    static_cast<unsigned long long>(rel2),
                    static_cast<unsigned long long>(m2.observed_ingested),
                    static_cast<unsigned long long>(m2.leaked_rejected));
        check(m2.observed_ingested > 0, "b2_inherit: continued ingesting train_dev");
        check(cur2 == p1_obs + m2.observed_ingested, "b2_inherit: cursor monotonic (zero replay/skip)");
        check(rel2 == p1_rel_seq + m2.observed_ingested, "b2_inherit: release_seq monotonic");
        check(m2.leaked_rejected == 0, "b2_inherit: leaked_rejected == 0");
        eng.shutdown();
    }

    fs::remove_all(ckpt_dir, ec);
}

}  // namespace

int main() {
    const std::string fixture_path = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin";
    const std::string items_path = "configs/v4_world_dev_c02_items.json";
    const std::string tmp_root = "/mnt/work/v4_scratch/campaign02/build_v4c2_b2fix";

    if (!fs::exists(fixture_path) || !fs::exists(items_path)) {
        std::printf("[FAIL] missing fixtures: %s or %s\n", fixture_path.c_str(), items_path.c_str());
        return 2;
    }

    test_split_transition_restore(fixture_path, items_path, tmp_root);
    test_same_split_continuation(fixture_path, items_path, tmp_root);
    test_fork_from_distinct_split(fixture_path, items_path, tmp_root);
    test_restore_omitted_split_inherits_saved(fixture_path, items_path, tmp_root);
    test_silence_consolidation(fixture_path, items_path);

    if (g_failures == 0) {
        std::printf("\nALL C02 DISCOVERY TESTS PASSED.\n");
        return 0;
    }
    std::printf("\nC02 DISCOVERY TESTS FAILED: %d failure(s).\n", g_failures);
    return 1;
}
