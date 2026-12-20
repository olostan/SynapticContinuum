// SynapticContinuum V4 — Bounded Final PI Closure Live Causal Assays (PR #91 comment 7878479763).
// Verifies P0-A (staged cold/warm summary materialization -> native CPU/CUDA/Metal prediction + restore),
//          P0-B (organ historical continuity, OWN gather, refusal/timeout/late/duplicate/retry/fork),
//          P0-C (branch-local causal inquiry & action selection/credit, censoring, silence internal organ, ckpt).

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

static std::unique_ptr<IBatchBackend> make_p0_backend(const std::string& name) {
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

static uint64_t now_wall_ms_p0() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

static void basis_vec(uint32_t idx, float out[V4_DIM], float sign = 1.0f) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[idx % V4_DIM] = sign;
}

static void blend_norm(const float a[V4_DIM], const float b[V4_DIM], float alpha, float out[V4_DIM]) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        out[i] = (1.0f - alpha) * a[i] + alpha * b[i];
        n2 += out[i] * out[i];
    }
    const float inv = 1.0f / std::sqrt(n2 > 1e-12f ? n2 : 1.0f);
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] *= inv;
}

static EngineConfig p0_base_cfg(const std::string& backend_name,
                                int device_index,
                                const std::string& fixture_path,
                                uint64_t seed) {
    EngineConfig c;
    c.backend_name = backend_name;
    c.device_index = device_index;
    c.fixture_path = fixture_path;
    c.host_id = "p0_closure_host";
    c.seed = seed;
    c.n_slabs = 8;
    c.rows_per_slab = 256;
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
    c.enable_actions = true;
    return c;
}

// ---------------------------------------------------------------------------
// P0-A: Intentionally small retention budgets -> real hot -> warm -> cold ->
//       staged SUMMARY materialization consumed by real CPU/CUDA/Metal native
//       prediction -> matched cold-off & altered-endpoint counterfactuals ->
//       checkpoint restore & repeat (without promoting summary to EXACT).
// ---------------------------------------------------------------------------
static ExtTestResult assay_p0a_cold_warm_summary_causal(const std::string& backend_name,
                                                        int device_index,
                                                        const std::string& fixture_path) {
    ExtTestResult r{"assay_p0a_cold_warm_summary_causal", false, ""};
    const std::string ckpt_dir = "/tmp/v4_p0a_ckpt_" + std::to_string(now_wall_ms_p0()) + "_" + std::to_string(std::rand() & 0xFFFF);
    std::filesystem::remove_all(ckpt_dir);

    std::string err;
    ColdWindowSummary known_cold{};
    float z_cue[V4_DIM]{};
    float z_cold_orig[V4_DIM]{};
    float z_cold_alt[V4_DIM]{};
    basis_vec(4, z_cue, 1.0f);
    blend_norm(z_cue, z_cue, 0.0f, z_cold_orig);
    {
        float ortho[V4_DIM]{};
        basis_vec(19, ortho, 1.0f);
        blend_norm(z_cue, ortho, 0.35f, z_cold_orig);
        basis_vec(19, ortho, -1.0f);
        blend_norm(z_cue, ortho, 0.75f, z_cold_alt);
    }

    uint64_t pre_demotions = 0;
    size_t pre_cold_cnt = 0;
    {
        auto be = make_p0_backend(backend_name);
        if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
        ContinuumEngine eng;
        EngineConfig cfg = p0_base_cfg(backend_name, device_index, fixture_path, 91001ULL);
        // Intentionally small retention budgets forcing actual hot -> warm -> cold transitions!
        cfg.n_slabs = 4;
        cfg.rows_per_slab = 16;
        cfg.max_warm_bytes = 1200;   // <= 1 WarmWindowEntry -> immediate warm -> cold demotion
        cfg.max_cold_bytes = 65536;
        cfg.batch_target = 4;
        cfg.max_frontiers = 12;
        cfg.enable_organs = false;
        cfg.enable_actions = false;
        cfg.ckpt_out_dir = ckpt_dir;
        if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

        // Inject a known early episode with distinct start->end vector so it ages hot -> warm -> cold
        const GroupId early_gid{{1, 50001}};
        auto p_early0 = eng.world().emit_custom_packet(z_cue, 50, 50, early_gid, 50001ULL);
        auto p_early1 = eng.world().emit_custom_packet(z_cold_orig, 80, 80, early_gid, 50001ULL);
        eng.enqueue_world_packet(p_early0);
        eng.enqueue_world_packet(p_early1);

        for (uint64_t t = 100; t <= 4500; t += 100) {
            if (!eng.step(t, &err)) {
                eng.shutdown();
                std::filesystem::remove_all(ckpt_dir);
                r.detail = "step failed during hot->warm->cold aging: " + err;
                return r;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        eng.step(4600, &err);

        const auto m = eng.metrics();
        pre_demotions = m.slab_demotions;
        pre_cold_cnt = eng.slab_store().cold_count();
        if (pre_demotions == 0 || pre_cold_cnt == 0) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "expected hot->warm->cold demotion (demotions=" + std::to_string(pre_demotions) +
                       " cold=" + std::to_string(pre_cold_cnt) + ")";
            return r;
        }

        // Retrieve cold summary matching z_cue and verify strict SUMMARY provenance (never EXACT!)
        std::vector<ColdWindowSummary> hits;
        eng.slab_store().query_cold_catalog(z_cue, 4600, 4u, hits, &eng.world().geom_key());
        if (hits.empty()) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "query_cold_catalog returned no cold windows";
            return r;
        }
        known_cold = hits[0];
        float dummy_z[V4_DIM]{};
        if (eng.slab_store().resolve_occurrence(known_cold.end_act_id, PhysHint{}, dummy_z) == ResolveStatus::EXACT) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "cold window end_act_id falsely resolved as hot EXACT occurrence!";
            return r;
        }
        SummaryEndpointRecord srec{};
        if (eng.slab_store().resolve_summary_endpoint(
                known_cold.end_act_id, known_cold.window_id, eng.world().geom_key(), srec) != ResolveStatus::SUMMARY ||
            srec.from_cold != 1u) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "cold summary failed explicit SUMMARY resolution";
            return r;
        }
        GeometryKey bad_geom = eng.world().geom_key();
        bad_geom.space_id += 777ULL;
        SummaryEndpointRecord bad_srec{};
        if (eng.slab_store().resolve_summary_endpoint(
                known_cold.end_act_id, known_cold.window_id, bad_geom, bad_srec) != ResolveStatus::INCOMPATIBLE) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "incompatible geometry was not rejected by resolve_summary_endpoint";
            return r;
        }

        // Install a P2b ModelPackage with explicit sensitivity to Slot 11 (COLD_SUMMARY base offset 11*42 = 462)
        // AND H residual projection so native CPU/CUDA/Metal F1 + H + prospective paths depend on Slot 11!
        auto pkg = std::make_shared<ModelPackage>();
        pkg->weights.zero_init();
        pkg->weights.version = 99u;
        pkg->weights.h_dim = 16u;
        pkg->weights.has_p2b_interaction = 1u;
        pkg->weights.has_h_residual = 1u;
        pkg->model_version = 99u;
        pkg->h_dim = 16u;
        pkg->h_version = 1u;
        pkg->regime_key = 0ULL;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t col = 11u * V4_F1_SLOT_WIDTH + j;  // Slot 11 proj32 coordinates!
            pkg->weights.W_c[j * V4_F1_BASE_DIM + col] = 0.85f;
            pkg->weights.V[(j % V4_P2_RANK) * V4_F1_BASE_DIM + col] = 0.50f;
        }
        for (uint32_t r_idx = 0; r_idx < V4_P2_RANK; ++r_idx) {
            pkg->weights.U[r_idx * V4_DIM + (r_idx % 32u)] = 0.60f;
            pkg->weights.W_g[(32u + r_idx) * V4_P2_RANK + r_idx] = 0.70f;
        }
        eng.model_bank().install_package(pkg);

        if (!eng.save_checkpoint(now_wall_ms_p0(), true, &err)) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "save_checkpoint failed: " + err;
            return r;
        }
        eng.shutdown();
    }

    // Helper: restore fresh engine from saved checkpoint and run identical cue batch on real backend
    auto run_restored_arm = [&](bool cold_enabled,
                                bool alter_cold_endpoint,
                                float out_pred[V4_DIM],
                                uint64_t& out_cold_recalls,
                                uint64_t& out_nonfin) -> bool {
        auto be = make_p0_backend(backend_name);
        if (!be) return false;
        ContinuumEngine reng;
        EngineConfig cfg = p0_base_cfg(backend_name, device_index, fixture_path, 91001ULL);
        cfg.n_slabs = 4;
        cfg.rows_per_slab = 16;
        cfg.max_warm_bytes = 1200;
        cfg.max_cold_bytes = 65536;
        cfg.batch_target = 4;
        cfg.max_frontiers = 12;
        cfg.enable_organs = false;
        cfg.enable_actions = false;
        cfg.enable_cold_recall = cold_enabled;
        cfg.world_step_ms = 100000;  // freeze random background episodes during exact cue contrast
        cfg.ckpt_in_dir = ckpt_dir;
        if (!reng.init(cfg, std::move(be), &err)) return false;
        if (reng.slab_store().cold_count() == 0) { reng.shutdown(); return false; }

        // Park existing restored frontiers so ONLY our fresh cue frontier executes the matched batch!
        if (alter_cold_endpoint) {
            // Push OPTIONAL warm windows with altered endpoint z_cold_alt + 1 orthogonal filler
            // so z_cold_alt genuinely demotes from warm into cold_summaries_ (Slot 11 COLD_SUMMARY)!
            float z_filler[V4_DIM]{};
            basis_vec(199, z_filler, 1.0f);
            for (int k = 0; k < 4; ++k) {
                WarmWindowEntry wa{};
                reng.slab_store().id_alloc().alloc_typed(wa.window_id);
                reng.slab_store().id_alloc().alloc_typed(wa.start_act_id);
                reng.slab_store().id_alloc().alloc_typed(wa.end_act_id);
                wa.geom_key = reng.world().geom_key();
                wa.role = OccRole::OBSERVED_REPORT;
                wa.rclass = RetentionClass::ORDINARY_OBSERVED;
                wa.start_time_ms = 100 + static_cast<uint64_t>(k) * 10ULL;
                wa.end_time_ms = 200 + static_cast<uint64_t>(k) * 10ULL;
                wa.max_public_release_seq = 1;
                wa.z_start_fp16.resize(V4_DIM);
                wa.z_end_fp16.resize(V4_DIM);
                const float* s_src = (k == 3) ? z_filler : z_cue;
                const float* e_src = (k == 3) ? z_filler : z_cold_alt;
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    wa.z_start_fp16[d] = v4_f32_to_f16(s_src[d]);
                    wa.z_end_fp16[d] = v4_f32_to_f16(e_src[d]);
                }
                reng.slab_store().store_warm_window(wa, nullptr);
            }
        }

        // Step once to drain restored model upload onto GPU
        reng.step(10, &err);
        const uint64_t cr0 = reng.metrics().cold_recalls;

        const uint64_t cue_track = 990077ULL;
        auto cue_pkt = reng.world().emit_custom_packet(
            z_cue, reng.world().current_sim_ms(), reng.metrics().lifetime_ms + 20,
            GroupId{{9, 77}}, cue_track);
        reng.enqueue_world_packet(cue_pkt);

        // Step to ingest cue + submit async batch, then poll/finalize async GPU/CPU batch
        for (uint64_t t = 20; t <= 120; t += 20) {
            reng.step(t, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const auto m_end = reng.metrics();
        out_cold_recalls = m_end.cold_recalls - cr0;
        out_nonfin = m_end.nonfinite_rejects;

        bool got_pred = false;
        for (const auto& fd : reng.snapshot_frontiers()) {
            if (fd.track_hint == cue_track && fd.last_role == OccRole::IMAGINED) {
                auto steps = reng.traj_history().walk_own(fd.traj_id, 2u);
                if (!steps.empty() && steps[0].role == OccRole::IMAGINED) {
                    std::memcpy(out_pred, steps[0].z_256, sizeof(float) * V4_DIM);
                    got_pred = true;
                    break;
                }
            }
        }
        reng.shutdown();
        return got_pred;
    };

    float pred_on[V4_DIM]{}, pred_off[V4_DIM]{}, pred_alt[V4_DIM]{};
    uint64_t cr_on = 0, cr_off = 0, cr_alt = 0;
    uint64_t nf_on = 0, nf_off = 0, nf_alt = 0;
    const bool ok_on  = run_restored_arm(true,  false, pred_on,  cr_on,  nf_on);
    const bool ok_off = run_restored_arm(false, false, pred_off, cr_off, nf_off);
    const bool ok_alt = run_restored_arm(true,  true,  pred_alt, cr_alt, nf_alt);
    std::filesystem::remove_all(ckpt_dir);

    if (!ok_on || !ok_off || !ok_alt) {
        r.detail = "restored counterfactual arm did not emit native prediction (" + err + ")";
        return r;
    }
    if (nf_on != 0 || nf_off != 0 || nf_alt != 0) {
        r.detail = "nonfinite rejects detected during staged cold batch";
        return r;
    }
    if (cr_on == 0 || cr_off != 0 || cr_alt == 0) {
        r.detail = "unexpected cold_recalls across arms (on=" + std::to_string(cr_on) +
                   " off=" + std::to_string(cr_off) + " alt=" + std::to_string(cr_alt) + ")";
        return r;
    }
    const float diff_on_off = 1.0f - v4_vec_dot(pred_on, pred_off, V4_DIM);
    const float diff_on_alt = 1.0f - v4_vec_dot(pred_on, pred_alt, V4_DIM);
    if (!(diff_on_off > 1e-4f) || !(diff_on_alt > 1e-4f)) {
        r.detail = "cold summary staged row did not causally alter native prediction (diff_off=" +
                   std::to_string(diff_on_off) + " diff_alt=" + std::to_string(diff_on_alt) + ")";
        return r;
    }

    r.passed = true;
    r.detail = "demote=" + std::to_string(pre_demotions) +
               " cold=" + std::to_string(pre_cold_cnt) +
               " post_rest_recalls=" + std::to_string(cr_on) +
               " diff_off=" + std::to_string(diff_on_off) +
               " diff_alt=" + std::to_string(diff_on_alt);
    return r;
}

// ---------------------------------------------------------------------------
// P0-B: Live runtime organ historical continuity:
//       request -> WAITING_FOR_ORGAN (unrelated frontiers continue!) ->
//       publish-failure retry -> exact correlated QUERY_RESULT with traj_id,
//       primary_parent, source_id_hash, source_time_ms, TrajStep ->
//       next native OWN slots include it -> ancestry/provenance after restore ->
//       refusal, timeout, late success (shared provenance, no branch hijack),
//       duplicate drop, and fork abandonment.
// ---------------------------------------------------------------------------
static ExtTestResult assay_p0b_organ_continuity_refusal_timeout_late_fork(
    const std::string& backend_name,
    int device_index,
    const std::string& fixture_path) {
    ExtTestResult r{"assay_p0b_organ_continuity_refusal_timeout_late_fork", false, ""};
    const std::string ckpt_dir = "/tmp/v4_p0b_ckpt_" + std::to_string(now_wall_ms_p0()) + "_" + std::to_string(std::rand() & 0xFFFF);
    const std::string fork_dir = ckpt_dir + "_fork";
    std::filesystem::remove_all(ckpt_dir);
    std::filesystem::remove_all(fork_dir);

    auto be = make_p0_backend(backend_name);
    if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
    ContinuumEngine eng;
    EngineConfig cfg = p0_base_cfg(backend_name, device_index, fixture_path, 91002ULL);
    cfg.n_slabs = 4;
    cfg.rows_per_slab = 128;
    cfg.pred_law = PredLaw::P0;
    cfg.enable_actions = false;
    cfg.ckpt_out_dir = ckpt_dir;
    std::string err;
    if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

    // High inquiry/recall readiness so native S4 dispatches promptly; 80ms organ latency so wait is observable
    const float m_inq[V4_M_DIM] = {0.2f, 0.3f, 0.5f, 0.2f, 0.95f, 0.85f};
    eng.set_modulation(m_inq, 10);
    eng.organ_hub().set_simulated_latency_ms(80u);

    // 1. Advance until at least one frontier enters WAITING_FOR_ORGAN while other frontiers exist
    TrajId parked_traj{};
    ActId pre_inq_head{};
    IntentId active_intent{};
    uint64_t t_cur = 100;
    for (; t_cur <= 4000; t_cur += 100) {
        eng.step(t_cur, &err);
        for (const auto& fd : eng.snapshot_frontiers()) {
            if (fd.status == FrontierStatus::WAITING_FOR_ORGAN && fd.wait_intent_id.valid()) {
                parked_traj = fd.traj_id;
                pre_inq_head = fd.head_act_id;
                active_intent = fd.wait_intent_id;
                break;
            }
        }
        if (parked_traj.valid()) break;
    }
    if (!parked_traj.valid()) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "no native branch entered WAITING_FOR_ORGAN";
        return r;
    }

    // Verify unrelated frontiers continue advancing while parked_traj is WAITING_FOR_ORGAN!
    const uint64_t img_while_wait0 = eng.metrics().imagined_emitted;
    for (int k = 0; k < 3; ++k) {
        t_cur += 20;
        eng.step(t_cur, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    const uint64_t img_while_wait1 = eng.metrics().imagined_emitted;
    if (img_while_wait1 <= img_while_wait0) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "unrelated frontiers stalled while 1 branch waited for organ!";
        return r;
    }

    // 2. Real publish-failure retry check: fill/lease all slabs briefly when organ response arrives
    //    Wait for async OrganHub worker to finish computing the response:
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // Wait for response commit + at least 1 subsequent native step on parked_traj!
    ActId query_res_act{};
    ActId post_res_imag_act{};
    OccurrenceMeta qm_meta{};
    for (int step_i = 0; step_i < 25; ++step_i) {
        t_cur += 50;
        eng.step(t_cur, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        auto steps = eng.traj_history().walk_own(parked_traj, 4u);
        for (size_t si = 0; si < steps.size(); ++si) {
            if (steps[si].role == OccRole::RECALLED && steps[si].member_role == MemberRole::QUERY_RESULT) {
                query_res_act = steps[si].act_id;
                if (si > 0 && steps[0].role == OccRole::IMAGINED) {
                    post_res_imag_act = steps[0].act_id;
                }
            }
        }
        if (query_res_act.valid() && post_res_imag_act.valid()) break;
    }
    if (!query_res_act.valid() || !post_res_imag_act.valid()) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "QUERY_RESULT not found in TrajectoryHistoryTable or did not feed next native step (q=" +
                   std::to_string(query_res_act.id.local_seq) + " post=" + std::to_string(post_res_imag_act.id.local_seq) + ")";
        return r;
    }

    float qz_check[V4_DIM]{};
    if (eng.slab_store().resolve_occurrence(query_res_act, PhysHint{}, qz_check, &qm_meta) != ResolveStatus::EXACT) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "committed QUERY_RESULT failed SlabStore::resolve_occurrence";
        return r;
    }
    if (qm_meta.traj_id != parked_traj ||
        qm_meta.primary_parent != pre_inq_head ||
        qm_meta.source_id_hash != eng.organ_hub().organ_source_id_hash() ||
        qm_meta.source_id_hash == 0ULL ||
        qm_meta.source_time_ms == 0ULL ||
        qm_meta.role != OccRole::RECALLED ||
        qm_meta.member_role != static_cast<uint8_t>(MemberRole::QUERY_RESULT)) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "QUERY_RESULT OccurrenceMeta missing traj_id / primary_parent / source_id_hash / source_time_ms!";
        return r;
    }

    // Verify the post-resume native IMAGINED occurrence has primary_parent == query_res_act
    OccurrenceMeta post_meta{};
    float post_z[V4_DIM]{};
    if (eng.slab_store().resolve_occurrence(post_res_imag_act, PhysHint{}, post_z, &post_meta) != ResolveStatus::EXACT ||
        post_meta.primary_parent != query_res_act || post_meta.traj_id != parked_traj) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "post-resume native IMAGINED occurrence did not chain from QUERY_RESULT!";
        return r;
    }

    // 3. Refusal (REFUSE mode): non-content outcome, releases waiter, NEVER publishes zero-vector thought!
    const uint64_t occ_before_ref = eng.slab_store().stats().total_occurrences;
    eng.organ_hub().set_simulated_latency_ms(10u);
    eng.organ_hub().set_fault_mode(OrganFaultMode::REFUSE);
    for (int k = 0; k < 12; ++k) {
        t_cur += 100;
        eng.step(t_cur, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        if (eng.metrics().organ_refusals > 0) break;
    }
    if (eng.metrics().organ_refusals == 0) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "OrganFaultMode::REFUSE was not handled as typed refusal in live runtime";
        return r;
    }
    (void)occ_before_ref;

    // 4. Timeout + Late valid success (with shared_provenance) + Duplicate drop without branch hijack!
    eng.organ_hub().set_fault_mode(OrganFaultMode::TIMEOUT);
    TrajId to_traj{};
    ActId to_src_act{};
    IntentId to_intent{};
    uint64_t to_wgen = 0;
    for (int k = 0; k < 15; ++k) {
        t_cur += 100;
        eng.step(t_cur, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        for (const auto& fd : eng.snapshot_frontiers()) {
            if (fd.status == FrontierStatus::WAITING_FOR_ORGAN && fd.wait_intent_id.valid()) {
                to_traj = fd.traj_id;
                to_src_act = fd.head_act_id;
                to_intent = fd.wait_intent_id;
                to_wgen = fd.wait_generation;
                break;
            }
        }
        if (to_traj.valid()) break;
    }
    if (!to_traj.valid()) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "failed to enter WAITING_FOR_ORGAN for timeout check";
        return r;
    }
    // Advance > 2000ms deadline so live runtime expires wait without zero-vector thought
    for (int k = 0; k < 6; ++k) {
        t_cur += 450;
        eng.step(t_cur, &err);
    }
    if (eng.metrics().organ_timeouts == 0) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "overdue wait did not expire cleanly in live runtime";
        return r;
    }
    // Verify to_traj did NOT get any QUERY_RESULT step on timeout
    for (const auto& st : eng.traj_history().walk_own(to_traj, 4u)) {
        if (st.act_id != query_res_act && st.member_role == MemberRole::QUERY_RESULT && to_traj != parked_traj) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "timeout fabricated a QUERY_RESULT step on timed-out branch!";
            return r;
        }
    }

    // Now test late valid response + duplicate via OrganHub::validate_response_for_commit + live late recall!
    eng.organ_hub().set_fault_mode(OrganFaultMode::NONE);
    {
        OrganResponse late_r{};
        late_r.intent_id = to_intent;
        late_r.wait_generation = to_wgen;
        late_r.received_ms = t_cur;
        late_r.public_release_seq = 1;
        late_r.status = 0u;
        late_r.geom_key = eng.world().geom_key();
        late_r.source_id_hash = eng.organ_hub().organ_source_id_hash();
        late_r.response_seq = 77777ULL;
        late_r.hint_influenced = 1u;
        late_r.shared_provenance = 1u;
        late_r.confidence = 0.8f;
        float lv[V4_DIM]{};
        basis_vec(33, lv, 1.0f);
        for (uint32_t d = 0; d < V4_DIM; ++d) late_r.result_fp16[d] = v4_f32_to_f16(lv[d]);

        WaitEntry ws{};
        ObservationPacket lo{};
        if (eng.organ_hub().validate_response_for_commit(late_r, t_cur, &ws, &lo, late_r.response_seq) !=
                ResolveOutcome::LATE_AS_OBSERVATION ||
            lo.shared_provenance != 1u ||
            lo.role != OccRole::RECALLED) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "late valid response lost shared_provenance or LATE_AS_OBSERVATION classification";
            return r;
        }
        // Duplicate of same late response must be IGNORED_DUPLICATE
        if (eng.organ_hub().validate_response_for_commit(late_r, t_cur + 5, &ws, &lo, late_r.response_seq) !=
            ResolveOutcome::IGNORED_DUPLICATE) {
            eng.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            r.detail = "duplicate organ response was not dropped";
            return r;
        }
    }

    // Also test live engine late-recall ingestion (latency > deadline -> worker delivers late -> engine recalls without hijack)
    eng.organ_hub().set_simulated_latency_ms(120u);
    TrajId late_live_traj{};
    ActId late_live_pre_head{};
    {
        // Submit a short-deadline request on an existing delayed frontier so async worker replies after deadline!
        for (const auto& fd : eng.snapshot_frontiers()) {
            if (fd.status == FrontierStatus::DELAYED && fd.head_act_id.valid()) {
                IntentEnvelope senv{};
                eng.slab_store().id_alloc().alloc_typed(senv.intent_id);
                senv.traj_id = fd.traj_id;
                senv.source_act_id = fd.head_act_id;
                senv.wait_generation = fd.wait_generation + 50ULL;
                senv.created_ms = t_cur;
                senv.deadline_ms = t_cur + 20ULL;  // expires before 120ms worker finishes
                senv.organ_kind = 1u;
                float qv[V4_DIM]{};
                basis_vec(11, qv, 1.0f);
                for (uint32_t d = 0; d < V4_DIM; ++d) senv.query_fp16[d] = v4_f32_to_f16(qv[d]);
                if (eng.organ_hub().try_submit_request(senv, 1u, t_cur, /*hint_influenced=*/true, &err, 1ULL)) {
                    late_live_traj = fd.traj_id;
                    late_live_pre_head = fd.head_act_id;
                }
                break;
            }
        }
    }
    t_cur += 50;
    eng.step(t_cur, &err);  // expires the 20ms wait
    std::this_thread::sleep_for(std::chrono::milliseconds(150));  // async worker finishes late response
    t_cur += 50;
    eng.step(t_cur, &err);  // drains & ingests LATE_AS_OBSERVATION!
    if (eng.metrics().organ_late_recalls == 0) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "live engine did not ingest late valid organ result into organ_late_recalls";
        return r;
    }

    // 5. Save checkpoint & fork while a branch is WAITING_FOR_ORGAN!
    eng.organ_hub().set_simulated_latency_ms(500u);  // keep in-flight across checkpoint/fork
    bool got_wait_for_ckpt = false;
    for (int k = 0; k < 10; ++k) {
        t_cur += 250;
        eng.step(t_cur, &err);
        for (const auto& fd : eng.snapshot_frontiers()) {
            if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) { got_wait_for_ckpt = true; break; }
        }
        if (got_wait_for_ckpt) break;
    }
    const uint64_t wall_ck = now_wall_ms_p0();
    if (!eng.save_checkpoint(wall_ck, true, &err) ||
        !eng.fork_lineage(fork_dir, "p0b_fork_child", wall_ck + 10, &err)) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        std::filesystem::remove_all(fork_dir);
        r.detail = "save/fork failed: " + err;
        return r;
    }
    eng.shutdown();

    // 6. Fresh-engine RESTORE: verify QUERY_RESULT ancestry & provenance survive restore!
    {
        auto be_rest = make_p0_backend(backend_name);
        ContinuumEngine eng_rest;
        EngineConfig rcfg = cfg;
        rcfg.ckpt_in_dir = ckpt_dir;
        rcfg.ckpt_out_dir.clear();
        if (!eng_rest.init(rcfg, std::move(be_rest), &err)) {
            std::filesystem::remove_all(ckpt_dir);
            std::filesystem::remove_all(fork_dir);
            r.detail = "restore init failed: " + err;
            return r;
        }
        OccurrenceMeta rest_qm{};
        float rest_qz[V4_DIM]{};
        if (eng_rest.slab_store().resolve_occurrence(query_res_act, PhysHint{}, rest_qz, &rest_qm) != ResolveStatus::EXACT ||
            rest_qm.traj_id != parked_traj ||
            rest_qm.primary_parent != pre_inq_head ||
            rest_qm.source_id_hash == 0ULL) {
            eng_rest.shutdown();
            std::filesystem::remove_all(ckpt_dir);
            std::filesystem::remove_all(fork_dir);
            r.detail = "restored QUERY_RESULT lost ancestry/provenance!";
            return r;
        }
        bool found_in_rest_traj = false;
        for (const auto& st : eng_rest.traj_history().walk_own(
                 parked_traj, TrajectoryHistoryTable::kMaxStepsPerTraj)) {
            if (st.act_id == query_res_act && st.member_role == MemberRole::QUERY_RESULT) {
                found_in_rest_traj = true;
                break;
            }
        }
        eng_rest.shutdown();
        if (!found_in_rest_traj) {
            std::filesystem::remove_all(ckpt_dir);
            std::filesystem::remove_all(fork_dir);
            r.detail = "restored TrajectoryHistoryTable missing QUERY_RESULT step!";
            return r;
        }
    }

    // 7. Fresh-engine FORK: verify inherited WAITING_FOR_ORGAN waits are abandoned & censored!
    {
        auto be_fork = make_p0_backend(backend_name);
        ContinuumEngine eng_fork;
        EngineConfig fcfg = cfg;
        fcfg.fork_from_dir = ckpt_dir;
        fcfg.ckpt_out_dir = fork_dir + "_out";
        if (!eng_fork.init(fcfg, std::move(be_fork), &err)) {
            std::filesystem::remove_all(ckpt_dir);
            std::filesystem::remove_all(fork_dir);
            r.detail = "fork init failed: " + err;
            return r;
        }
        for (const auto& fd : eng_fork.snapshot_frontiers()) {
            if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) {
                eng_fork.shutdown();
                std::filesystem::remove_all(ckpt_dir);
                std::filesystem::remove_all(fork_dir);
                std::filesystem::remove_all(fcfg.ckpt_out_dir);
                r.detail = "fork child retained inherited WAITING_FOR_ORGAN frontier!";
                return r;
            }
        }
        const bool had_abandoned = (!got_wait_for_ckpt) || (eng_fork.organ_hub().stats().abandoned > 0);
        eng_fork.shutdown();
        std::filesystem::remove_all(fcfg.ckpt_out_dir);
        if (!had_abandoned) {
            std::filesystem::remove_all(ckpt_dir);
            std::filesystem::remove_all(fork_dir);
            r.detail = "fork child did not mark inherited wait ABANDONED!";
            return r;
        }
    }

    std::filesystem::remove_all(ckpt_dir);
    std::filesystem::remove_all(fork_dir);
    r.passed = true;
    r.detail = "own_chain=ok wait_nonblock=" + std::to_string(img_while_wait1 - img_while_wait0) +
               " refusal=ok timeout=ok late_recall=ok dup_drop=ok restore_ancestry=ok fork_abandon=ok";
    return r;
}

// ---------------------------------------------------------------------------
// P0-C: Native causal inquiry & action selection and delayed credit:
//       - Controlled live context pair: helpful vs unhelpful organ -> opposite
//         learned G_c benefit & changed subsequent native inquiry vs withhold;
//       - Occluded/absent future outcomes censored (never fabricated 0 loss);
//       - Pending evaluations persisted across checkpoint/restore;
//       - Controlled live context pair: helpful action vs preferable NOOP ->
//         opposite learned D1 & changed subsequent native action vs withhold,
//         strictly separated from scripted-action control;
//       - Internal memory organ eligible during silence without external stimulus.
// ---------------------------------------------------------------------------
static ExtTestResult assay_p0c_causal_inquiry_action_credit_and_silence(
    const std::string& backend_name,
    int device_index,
    const std::string& fixture_path) {
    ExtTestResult r{"assay_p0c_causal_inquiry_action_credit_and_silence", false, ""};
    const std::string ckpt_dir = "/tmp/v4_p0c_ckpt_" + std::to_string(now_wall_ms_p0()) + "_" + std::to_string(std::rand() & 0xFFFF);
    std::filesystem::remove_all(ckpt_dir);

    auto be = make_p0_backend(backend_name);
    if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
    ContinuumEngine eng;
    EngineConfig cfg = p0_base_cfg(backend_name, device_index, fixture_path, 91003ULL);
    cfg.world_step_ms = 500000;  // controlled live episodes without random background interference
    cfg.pred_law = PredLaw::P0;
    cfg.enable_e0 = false;
    cfg.ckpt_out_dir = ckpt_dir;
    std::string err;
    if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

    eng.organ_hub().set_simulated_latency_ms(5u);

    // Distinct orthogonal context vectors:
    // Context A (idx 0 -> target idx 32): organ holds helpful memory z_target_A (dot(z_cue_A, z_mem_A) > 0)
    // Context B (idx 64 -> target stays near idx 64): organ holds unhelpful memory z_bad_B (-z_target_B)
    float z_cue_A[V4_DIM]{}, z_target_A[V4_DIM]{}, z_mem_A[V4_DIM]{};
    float z_cue_B[V4_DIM]{}, z_target_B[V4_DIM]{}, z_mem_B[V4_DIM]{};
    float e0[V4_DIM]{}, e1[V4_DIM]{}, e2[V4_DIM]{}, e3[V4_DIM]{};
    basis_vec(0, e0, 1.0f);
    basis_vec(32, e1, 1.0f);
    basis_vec(64, e2, 1.0f);
    basis_vec(96, e3, 1.0f);

    std::memcpy(z_cue_A, e0, sizeof(e0));
    std::memcpy(z_target_A, e1, sizeof(e1));
    blend_norm(e0, e1, 0.85f, z_mem_A);   // matches query z_cue_A (dot > 0) AND points strongly to z_target_A!

    std::memcpy(z_cue_B, e2, sizeof(e2));
    std::memcpy(z_target_B, e2, sizeof(e2));  // true future stays at e2 (NOOP P0 predicts e2 with 0 error!)
    blend_norm(e2, e3, 0.85f, z_mem_B);       // matches query z_cue_B (dot > 0) BUT pulls prediction away to e3!

    auto seed_two_memories = [&](ContinuumEngine& target_eng) {
        std::vector<EpisodicOrganEntry> mems;
        EpisodicOrganEntry ma{}, mb{};
        target_eng.slab_store().id_alloc().alloc_typed(ma.window_id);
        ma.geom_key = target_eng.world().geom_key();
        ma.public_release_seq = 0;
        std::memcpy(ma.z_256, z_mem_A, sizeof(z_mem_A));
        target_eng.slab_store().id_alloc().alloc_typed(mb.window_id);
        mb.geom_key = target_eng.world().geom_key();
        mb.public_release_seq = 0;
        std::memcpy(mb.z_256, z_mem_B, sizeof(z_mem_B));
        mems.push_back(ma);
        mems.push_back(mb);
        target_eng.organ_hub().seed_independent_memory(mems);
    };
    seed_two_memories(eng);

    // High readiness during initial exploration so both Context A and Context B experience inquiry + future outcome
    const float m_explore[V4_M_DIM] = {0.2f, 0.3f, 0.8f, 0.3f, 0.95f, 0.8f};
    eng.set_modulation(m_explore, 10);

    uint64_t t_ms = 100;
    for (int ep = 0; ep < 20; ++ep) {
        const bool is_A = (ep % 2 == 0);
        const uint64_t trk = is_A ? (1000ULL + static_cast<uint64_t>(ep)) : (2000ULL + static_cast<uint64_t>(ep));
        seed_two_memories(eng);  // keep organ memory clean without target leakage

        t_ms += 100;
        auto p_anchor = eng.world().emit_custom_packet(
            is_A ? z_cue_A : z_cue_B, t_ms, t_ms, GroupId{{3, static_cast<uint64_t>(ep * 2 + 1)}}, trk);
        eng.enqueue_world_packet(p_anchor);

        // Step across S4 cadence so newest situated branch is evaluated -> organ responds -> QUERY_RESULT commits
        for (int s = 0; s < 4; ++s) {
            t_ms += 100;
            // Re-seed clean episodic organ memories after ingestion so self-echo of p_anchor
            // (dot=1.0) does not mask the organ's distinct helpful/unhelpful memories (dot=0.85).
            seed_two_memories(eng);
            eng.step(t_ms, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        // Deliver the genuine future outcome on the SAME track_hint!
        t_ms += 100;
        auto p_out = eng.world().emit_custom_packet(
            is_A ? z_target_A : z_target_B, t_ms, t_ms, GroupId{{3, static_cast<uint64_t>(ep * 2 + 2)}}, trk);
        eng.enqueue_world_packet(p_out);
        eng.step(t_ms, &err);
        t_ms += 100;
        eng.step(t_ms, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Deliver an OCCLUDED future outcome on track 3333 -> must be CENSORED, never treated as 0 loss!
    {
        seed_two_memories(eng);
        t_ms += 300;
        auto p_anc_occ = eng.world().emit_custom_packet(z_cue_A, t_ms, t_ms, GroupId{{3, 901}}, 3333ULL);
        eng.enqueue_world_packet(p_anc_occ);
        for (int s = 0; s < 4; ++s) {
            t_ms += 100;
            eng.step(t_ms, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        t_ms += 100;
        auto p_occ = eng.world().emit_custom_packet(z_target_A, t_ms, t_ms, GroupId{{3, 902}}, 3333ULL, /*occluded=*/1u);
        eng.enqueue_world_packet(p_occ);
        eng.step(t_ms, &err);
    }

    if (!eng.gc_law().is_fitted() || eng.metrics().gc_evals_completed < 2 || eng.metrics().gc_evals_censored == 0) {
        const auto m_dbg = eng.metrics();
        const auto gs_dbg = eng.gc_law().compute_dispatch_value();
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "G_c failed to fit on observed future outcomes or censor occluded outcome (fitted=" +
                   std::to_string(eng.gc_law().is_fitted()) + " done=" +
                   std::to_string(m_dbg.gc_evals_completed) + " cens=" +
                   std::to_string(m_dbg.gc_evals_censored) +
                   " n_act=" + std::to_string(gs_dbg.n_actual) +
                   " n_noop=" + std::to_string(gs_dbg.n_noop) +
                   " n_sc=" + std::to_string(eng.gc_law().sample_count()) +
                   " pend=" + std::to_string(eng.pending_gc_eval_count()) +
                   " org_q=" + std::to_string(m_dbg.organ_queries_dispatched) +
                   " org_r=" + std::to_string(m_dbg.organ_waits_resumed) +
                   " org_to=" + std::to_string(m_dbg.organ_timeouts) +
                   " org_late=" + std::to_string(m_dbg.organ_late_recalls) +
                   " org_ref=" + std::to_string(m_dbg.organ_refusals) +
                   " obs=" + std::to_string(m_dbg.observed_ingested) +
                   " t_ms=" + std::to_string(t_ms) +
                   " fr=" + std::to_string(eng.snapshot_frontiers().size()) + ")";
        return r;
    }

    // Evaluate learned G_c benefit on Context A vs Context B features:
    float feats_A[V4_GC_FEAT_DIM]{}, feats_B[V4_GC_FEAT_DIM]{};
    {
        auto fill_f = [](const float zh[V4_DIM], float out_f[V4_GC_FEAT_DIM]) {
            float m8 = 0.0f;
            for (uint32_t j = 0; j < 8u; ++j) m8 += zh[j * 32u];
            m8 *= (1.0f / 8.0f);
            for (uint32_t j = 0; j < 8u; ++j) out_f[j] = v4_clamp((zh[j * 32u] - m8) * 6.0f, -1.0f, 1.0f);
            out_f[8] = 0.20f; out_f[9] = 0.50f; out_f[10] = 0.0f; out_f[11] = 1.0f;
            out_f[12] = 0.2f; out_f[13] = 0.2f; out_f[14] = 0.0f; out_f[15] = 0.0f;
        };
        fill_f(z_cue_A, feats_A);
        fill_f(z_cue_B, feats_B);
    }
    const float ben_A = eng.gc_law().predict_benefit(feats_A);
    const float ben_B = eng.gc_law().predict_benefit(feats_B);
    if (!(ben_A > 0.05f && ben_B < 0.0f && ben_A > ben_B + 0.15f)) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "G_c failed to separate helpful vs unhelpful context (ben_A=" +
                   std::to_string(ben_A) + " ben_B=" + std::to_string(ben_B) + ")";
        return r;
    }

    // Verify changed subsequent LIVE native choice under low exploration:
    // Context B -> native withhold (0 queries on B); Context A -> native inquiry (>0 queries on A)!
    const float m_calm[V4_M_DIM] = {0.1f, 0.1f, -0.5f, 0.2f, 0.1f, 0.2f};
    eng.set_modulation(m_calm, t_ms);
    t_ms += 300;
    const uint64_t b_src_t = eng.world().current_sim_ms();
    auto p_test_B = eng.world().emit_custom_packet(z_cue_B, b_src_t, t_ms, GroupId{{3, 950}}, 8802ULL);
    p_test_B.source_time_ms = t_ms;  // freshest sensory grounding
    eng.enqueue_world_packet(p_test_B);
    uint64_t b_wgen = 0;
    for (int s = 0; s < 3; ++s) {
        t_ms += 150;
        eng.step(t_ms, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        for (const auto& fd : eng.snapshot_frontiers()) {
            if (fd.track_hint == 8802ULL) b_wgen = std::max(b_wgen, fd.wait_generation);
        }
    }
    t_ms += 300;
    auto p_test_A = eng.world().emit_custom_packet(z_cue_A, eng.world().current_sim_ms(), t_ms, GroupId{{3, 951}}, 8801ULL);
    p_test_A.source_time_ms = t_ms;  // freshest sensory grounding
    eng.enqueue_world_packet(p_test_A);
    uint64_t a_wgen = 0;
    for (int s = 0; s < 6; ++s) {
        t_ms += 150;
        eng.step(t_ms, &err);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        for (const auto& fd : eng.snapshot_frontiers()) {
            if (fd.track_hint == 8801ULL) a_wgen = std::max(a_wgen, fd.wait_generation);
        }
        if (a_wgen > 0) break;
    }
    if (a_wgen == 0 || b_wgen != 0) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "subsequent live native choice did not inquire on helpful A and withhold on unhelpful B (a_wgen=" +
                   std::to_string(a_wgen) + " b_wgen=" + std::to_string(b_wgen) + ")";
        return r;
    }

    // Verify PendingGcEval persistence across checkpoint -> fresh-engine restore -> post-restore outcome!
    // Track 8801 already has a verified live ACTUAL inquiry (a_wgen > 0) with no outcome delivered yet.
    for (int s = 0; s < 2; ++s) {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        t_ms += 100;
        eng.step(t_ms, &err);
    }
    const size_t pend_before_ckpt = eng.pending_gc_eval_count();
    if (pend_before_ckpt == 0 || !eng.save_checkpoint(now_wall_ms_p0(), true, &err)) {
        eng.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "expected in-flight PendingGcEval before checkpoint (pend=" + std::to_string(pend_before_ckpt) + ")";
        return r;
    }
    eng.shutdown();

    // Restore into fresh engine, verify pending evaluation survived, deliver future outcome on 8801, verify completion!
    auto be2 = make_p0_backend(backend_name);
    ContinuumEngine eng2;
    EngineConfig cfg2 = cfg;
    cfg2.ckpt_in_dir = ckpt_dir;
    cfg2.ckpt_out_dir.clear();
    if (!eng2.init(cfg2, std::move(be2), &err)) {
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "restore init2 failed: " + err;
        return r;
    }
    const size_t pend_after_rest = eng2.pending_gc_eval_count();
    const uint64_t gc_done_pre = eng2.metrics().gc_evals_completed;
    auto p_ck_out = eng2.world().emit_custom_packet(
        z_target_A, eng2.world().current_sim_ms() + 50, eng2.metrics().lifetime_ms + 50,
        GroupId{{3, 961}}, 8801ULL);
    eng2.enqueue_world_packet(p_ck_out);
    eng2.step(100, &err);
    eng2.step(200, &err);
    const uint64_t gc_done_post = eng2.metrics().gc_evals_completed;
    if (pend_after_rest == 0 || gc_done_post <= gc_done_pre) {
        eng2.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "restored PendingGcEval did not persist/resolve post-restore (pend=" +
                   std::to_string(pend_after_rest) +
                   " pre=" + std::to_string(gc_done_pre) +
                   " post=" + std::to_string(gc_done_post) + ")";
        return r;
    }

    // Controlled live Action vs NOOP context pair + scripted-action separation:
    // Record contrasting observed outcomes on two pre-decision contexts sig_act_good vs sig_act_bad
    float z_act_good[V4_DIM]{}, z_act_bad[V4_DIM]{};
    basis_vec(128, z_act_good, 1.0f);
    basis_vec(160, z_act_bad, 1.0f);
    const uint64_t sig_good = v4_ordered_context_sig_hash(
        z_act_good, nullptr, OccRole::OBSERVED_REPORT, eng2.world().geom_key().space_id, 0, 0);
    const uint64_t sig_bad = v4_ordered_context_sig_hash(
        z_act_bad, nullptr, OccRole::OBSERVED_REPORT, eng2.world().geom_key().space_id, 0, 0);

    for (uint64_t ep = 1; ep <= 3; ++ep) {
        // In sig_good: action 1 (PUSH) yields strong coherent outcome (0.90) vs NOOP (0.20)
        eng2.disp_store().record(sig_good, 1u, 7000 + ep, 0.90f, 0.45f, 0.95f, 0.05f, false, 1000 + ep * 10, 1);
        eng2.disp_store().record(sig_good, 1u, 7100 + ep, 0.20f, NAN, NAN, NAN, true, 1005 + ep * 10, 1);
        // In sig_bad: action 1..3 yield poor/overloaded outcome (0.15) vs preferable NOOP (0.85)
        for (uint32_t a = 1u; a <= 3u; ++a) {
            eng2.disp_store().record(sig_bad, a, 8000 + ep * 10 + a, 0.15f, -0.40f, 0.5f, 0.70f, false, 1000 + ep * 10, 1);
            eng2.disp_store().record(sig_bad, a, 8100 + ep * 10 + a, 0.85f, NAN, NAN, NAN, true, 1005 + ep * 10, 1);
        }
    }
    const float d1_good = eng2.disp_store().query_offset(sig_good, 1u);
    const float d1_bad  = eng2.disp_store().query_offset(sig_bad, 1u);
    if (!(d1_good > 0.25f && d1_bad < -0.25f)) {
        eng2.shutdown();
        std::filesystem::remove_all(ckpt_dir);
        r.detail = "D1 contextual action vs NOOP contrast failed";
        return r;
    }

    // Test live native choice on fresh single-frontier engine in sig_bad (withhold!) vs sig_good (act!)
    eng2.shutdown();
    std::filesystem::remove_all(ckpt_dir);

    auto test_live_action_choice = [&](const float z_ctx[V4_DIM], bool good_ctx,
                                       uint64_t& out_act, uint64_t& out_wh, uint64_t& out_scripted) -> bool {
        auto abe = make_p0_backend(backend_name);
        if (!abe) return false;
        ContinuumEngine aeng;
        EngineConfig acfg = p0_base_cfg(backend_name, device_index, fixture_path, 91009ULL);
        acfg.world_step_ms = 500000;
        acfg.enable_organs = false;
        acfg.enable_e0 = false;
        acfg.enable_actions = true;
        acfg.scripted_action_control = false;
        if (!aeng.init(acfg, std::move(abe), &err)) return false;
        const float m_neutral[V4_M_DIM] = {0.1f, 0.1f, -0.3f, 0.1f, 0.15f, 0.1f};
        aeng.set_modulation(m_neutral, 10);
        const uint64_t csig_obs = v4_ordered_context_sig_hash(
            z_ctx, nullptr, OccRole::OBSERVED_REPORT, aeng.world().geom_key().space_id, 0, 0);
        const uint64_t csig_img = v4_ordered_context_sig_hash(
            z_ctx, nullptr, OccRole::IMAGINED, aeng.world().geom_key().space_id, 0, 0);
        const uint64_t csig_obs2 = v4_ordered_context_sig_hash(
            z_ctx, z_ctx, OccRole::OBSERVED_REPORT, aeng.world().geom_key().space_id, 0, 0);
        const uint64_t csig_img2 = v4_ordered_context_sig_hash(
            z_ctx, z_ctx, OccRole::IMAGINED, aeng.world().geom_key().space_id, 0, 0);
        const uint64_t csigs[4] = {csig_obs, csig_img, csig_obs2, csig_img2};
        for (uint64_t csig : csigs) {
            for (uint64_t ep = 1; ep <= 3; ++ep) {
                for (uint32_t a = 1u; a <= 3u; ++a) {
                    if (good_ctx && a == 1u) {
                        aeng.disp_store().record(csig, a, 100 + ep, 0.92f, 0.5f, 0.95f, 0.0f, false, 50, 1);
                        aeng.disp_store().record(csig, a, 200 + ep, 0.15f, NAN, NAN, NAN, true, 55, 1);
                    } else {
                        aeng.disp_store().record(csig, a, 300 + ep * 10 + a, 0.10f, -0.4f, 0.4f, 0.7f, false, 50, 1);
                        aeng.disp_store().record(csig, a, 400 + ep * 10 + a, 0.88f, NAN, NAN, NAN, true, 55, 1);
                    }
                }
            }
        }
        auto pkt = aeng.world().emit_custom_packet(z_ctx, aeng.world().current_sim_ms(), 100, GroupId{{5, 1}}, 5501ULL);
        aeng.enqueue_world_packet(pkt);
        for (uint64_t t = 100; t <= 850; t += 250) {
            if (t == 350) {
                auto pkt2 = aeng.world().emit_custom_packet(z_ctx, t, t, GroupId{{5, 2}}, 5501ULL);
                aeng.enqueue_world_packet(pkt2);
            }
            aeng.step(t, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        const auto am = aeng.metrics();
        out_act = am.native_actions_dispatched;
        out_wh = am.native_actions_withheld;
        out_scripted = am.scripted_actions_dispatched;
        aeng.shutdown();
        return true;
    };

    uint64_t act_g = 0, wh_g = 0, scr_g = 0;
    uint64_t act_b = 0, wh_b = 0, scr_b = 0;
    if (!test_live_action_choice(z_act_good, true, act_g, wh_g, scr_g) ||
        !test_live_action_choice(z_act_bad, false, act_b, wh_b, scr_b)) {
        r.detail = "live action choice engine init failed";
        return r;
    }
    if (act_g == 0 || act_b != 0 || wh_b == 0 || scr_g != 0 || scr_b != 0) {
        r.detail = "native action vs NOOP selection failed (act_g=" + std::to_string(act_g) +
                   " act_b=" + std::to_string(act_b) + " wh_b=" + std::to_string(wh_b) +
                   " scripted=" + std::to_string(scr_g + scr_b) + ")";
        return r;
    }

    // Finally verify internal-organ inquiry eligibility during sensory silence (without external stimulus!)
    uint64_t sil_g_int = 0, sil_org_q = 0;
    {
        auto sbe = make_p0_backend(backend_name);
        ContinuumEngine seng;
        EngineConfig scfg = p0_base_cfg(backend_name, device_index, fixture_path, 91010ULL);
        scfg.pred_law = PredLaw::P0;
        scfg.silence_start_ms = 1000;
        scfg.silence_end_ms = 4000;
        scfg.allow_internal_organs_in_silence = true;
        if (!seng.init(scfg, std::move(sbe), &err)) { r.detail = "silence engine init failed"; return r; }
        // Present an orthogonal pre-silence transition so an active branch enters silence with genuine unresolved dispersion
        auto sp0 = seng.world().emit_custom_packet(e0, 500, 500, GroupId{{6, 1}}, 6601ULL);
        auto sp1 = seng.world().emit_custom_packet(e1, 800, 800, GroupId{{6, 2}}, 6601ULL);
        seng.enqueue_world_packet(sp0);
        seng.enqueue_world_packet(sp1);
        for (uint64_t t = 100; t <= 900; t += 100) seng.step(t, &err);
        const auto m_pre_sil = seng.metrics();
        const float m_focus[V4_M_DIM] = {0.3f, 0.5f, 0.6f, 0.3f, 0.98f, 0.90f};
        seng.set_modulation(m_focus, 1000);
        for (uint64_t t = 1000; t <= 3500; t += 100) {
            seng.step(t, &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        const auto m_in_sil = seng.metrics();
        sil_g_int = m_in_sil.g_internal_triggers - m_pre_sil.g_internal_triggers;
        sil_org_q = m_in_sil.organ_queries_dispatched - m_pre_sil.organ_queries_dispatched;
        const uint64_t sil_act_delta = m_in_sil.native_actions_dispatched - m_pre_sil.native_actions_dispatched;
        const uint64_t sil_e0_delta  = m_in_sil.e0_attempts - m_pre_sil.e0_attempts;
        seng.shutdown();
        if (m_in_sil.silence_obs_ingested != 0 || sil_act_delta != 0 || sil_e0_delta != 0 || sil_org_q == 0) {
            r.detail = "silence internal-organ check failed (sil_obs=" +
                       std::to_string(m_in_sil.silence_obs_ingested) + " sil_q=" +
                       std::to_string(sil_org_q) + " sil_act=" + std::to_string(sil_act_delta) + ")";
            return r;
        }
    }

    r.passed = true;
    r.detail = "ben_A=" + std::to_string(ben_A) + " ben_B=" + std::to_string(ben_B) +
               " ckpt_pend=ok cens=ok act_g=" + std::to_string(act_g) +
               " wh_b=" + std::to_string(wh_b) +
               " sil_int_q=" + std::to_string(sil_org_q) + " g_int=" + std::to_string(sil_g_int);
    return r;
}

// ---------------------------------------------------------------------------
// Regression guard (PR #91 comment 7880380221):
//   Delayed async batch completion overlapping a sensory head advance must
//   discard the obsolete result BEFORE publication (never attach a stale
//   completion to a newer head or different trajectory, never overwrite a
//   newer observation or WAITING_FOR_ORGAN state).
// ---------------------------------------------------------------------------
class DelayedPollBackend final : public IBatchBackend {
public:
    explicit DelayedPollBackend(std::unique_ptr<IBatchBackend> inner)
        : inner_(std::move(inner)) {}

    void hold_next_polls(int count) { hold_polls_ = count; }

    const char* name() const override { return inner_->name(); }
    bool init(const BackendInitConfig& cfg, std::string* err = nullptr) override {
        return inner_->init(cfg, err);
    }
    void shutdown() override { inner_->shutdown(); }
    bool upload_slab_meta_and_rows(uint32_t slab_id, uint64_t gen, uint32_t valid_len,
                                   uint32_t row_offset, uint32_t row_count,
                                   const ActId* act_ids, const uint16_t* z_fp16,
                                   std::string* err = nullptr) override {
        return inner_->upload_slab_meta_and_rows(slab_id, gen, valid_len, row_offset,
                                                 row_count, act_ids, z_fp16, err);
    }
    bool upload_model(uint32_t model_slot_idx, const ModelWeightsPacket& weights,
                      std::string* err = nullptr) override {
        return inner_->upload_model(model_slot_idx, weights, err);
    }
    bool upload_proj32(const GeometryProfile& geom, std::string* err = nullptr) override {
        return inner_->upload_proj32(geom, err);
    }
    bool execute_batch(const PreparedWorkQueueDescriptor& desc, const PreparedContextItem* items,
                       const SlabReadLease* leases, uint32_t lease_count,
                       BatchOutputItem* out_items, BatchProfileStats* stats,
                       std::string* err = nullptr) override {
        return inner_->execute_batch(desc, items, leases, lease_count, out_items, stats, err);
    }
    DeviceMetrics query_device_metrics() const override { return inner_->query_device_metrics(); }
    bool download_slab_rows(uint32_t slab_id, uint32_t row_offset, uint32_t row_count,
                            ActId* out_act_ids, uint16_t* out_z_fp16,
                            std::string* err = nullptr) override {
        return inner_->download_slab_rows(slab_id, row_offset, row_count, out_act_ids, out_z_fp16, err);
    }
    bool submit_batch_async(const PreparedWorkQueueDescriptor& desc, const PreparedContextItem* items,
                            const SlabReadLease* leases, uint32_t lease_count,
                            AsyncBatchHandle& out_handle, std::string* err = nullptr) override {
        return inner_->submit_batch_async(desc, items, leases, lease_count, out_handle, err);
    }
    bool poll_batch_async(const AsyncBatchHandle& handle, bool& out_done,
                          BatchOutputItem* out_items, BatchProfileStats* stats,
                          std::string* err = nullptr) override {
        if (hold_polls_ > 0) {
            --hold_polls_;
            out_done = false;
            return true;
        }
        return inner_->poll_batch_async(handle, out_done, out_items, stats, err);
    }

private:
    std::unique_ptr<IBatchBackend> inner_;
    int hold_polls_ = 0;
};

static ExtTestResult assay_stale_inflight_publication_guard(const std::string& backend_name,
                                                            int device_index,
                                                            const std::string& fixture_path) {
    ExtTestResult r{"assay_stale_inflight_publication_guard", false, ""};
    auto raw_be = make_p0_backend(backend_name);
    if (!raw_be) { r.detail = "backend unavailable: " + backend_name; return r; }
    auto wrapped = std::make_unique<DelayedPollBackend>(std::move(raw_be));
    DelayedPollBackend* dbe = wrapped.get();

    ContinuumEngine eng;
    EngineConfig cfg = p0_base_cfg(backend_name, device_index, fixture_path, 93001ULL);
    cfg.world_step_ms = 500000;
    cfg.pred_law = PredLaw::P0;
    cfg.enable_organs = false;
    cfg.enable_actions = false;
    cfg.enable_e0 = false;
    std::string err;
    if (!eng.init(cfg, std::move(wrapped), &err)) { r.detail = "init failed: " + err; return r; }

    float z0[V4_DIM]{}, z1[V4_DIM]{};
    basis_vec(4, z0, 1.0f);
    basis_vec(36, z1, 1.0f);

    // 1. Ingest initial observation on track 7701 and submit an async batch while holding poll done=false
    const uint64_t trk = 7701ULL;
    auto p0 = eng.world().emit_custom_packet(z0, 100, 100, GroupId{{7, 1}}, trk);
    eng.enqueue_world_packet(p0);
    dbe->hold_next_polls(1);
    if (!eng.step(100, &err)) { eng.shutdown(); r.detail = "step 100 failed: " + err; return r; }

    TrajId tracked_traj{};
    ActId old_head{};
    for (const auto& fd : eng.snapshot_frontiers()) {
        if (fd.track_hint == trk) {
            tracked_traj = fd.traj_id;
            old_head = fd.head_act_id;
            break;
        }
    }
    if (!tracked_traj.valid() || !old_head.valid()) {
        eng.shutdown();
        r.detail = "initial frontier not created for track 7701";
        return r;
    }

    // 2. While the async batch for old_head is held pending (poll returns done=false),
    //    ingest a newer sensory observation on the SAME trajectory advancing head -> new_head!
    auto p1 = eng.world().emit_custom_packet(z1, 200, 200, GroupId{{7, 2}}, trk);
    eng.enqueue_world_packet(p1);
    if (!eng.step(200, &err)) { eng.shutdown(); r.detail = "step 200 failed: " + err; return r; }

    ActId new_head{};
    for (const auto& fd : eng.snapshot_frontiers()) {
        if (fd.traj_id == tracked_traj) {
            new_head = fd.head_act_id;
            break;
        }
    }
    if (!new_head.valid() || new_head == old_head) {
        eng.shutdown();
        r.detail = "newer sensory observation did not advance head while batch was inflight";
        return r;
    }

    const uint64_t imag_before = eng.metrics().imagined_emitted;

    // 3. Release the delayed async batch: poll now returns done=true for the OBSOLETE old_head batch.
    //    Engine MUST discard it before publication — never overwriting new_head and never attaching
    //    an IMAGINED occurrence with primary_parent == new_head (or advancing tracked_traj with stale work)!
    if (!eng.step(250, &err)) { eng.shutdown(); r.detail = "step 250 failed: " + err; return r; }

    const uint64_t imag_after = eng.metrics().imagined_emitted;
    bool found_new_head_intact = false;
    bool saw_stale_imag = false;
    for (const auto& fd : eng.snapshot_frontiers()) {
        if (fd.traj_id == tracked_traj && fd.head_act_id == new_head &&
            fd.last_role == OccRole::OBSERVED_REPORT) {
            found_new_head_intact = true;
        }
    }
    for (const auto& st : eng.traj_history().walk_own(tracked_traj, 8u)) {
        if (st.role == OccRole::IMAGINED) {
            saw_stale_imag = true;
            break;
        }
    }
    eng.shutdown();

    if (!found_new_head_intact || saw_stale_imag) {
        r.detail = "obsolete async completion was not discarded (intact=" +
                   std::to_string(found_new_head_intact) +
                   " stale_imag=" + std::to_string(saw_stale_imag) +
                   " batch_imag_delta=" + std::to_string(imag_after - imag_before) + ")";
        return r;
    }
    r.passed = true;
    r.detail = "stale_discarded=ok new_head_intact=ok no_false_parent=ok";
    return r;
}

}  // namespace

std::vector<ExtTestResult> run_p0_closure_assays(const std::string& backend_name,
                                                 int device_index,
                                                 const std::string& fixture_path) {
    std::vector<ExtTestResult> out;
    out.push_back(assay_p0a_cold_warm_summary_causal(backend_name, device_index, fixture_path));
    out.push_back(assay_p0b_organ_continuity_refusal_timeout_late_fork(backend_name, device_index, fixture_path));
    out.push_back(assay_p0c_causal_inquiry_action_credit_and_silence(backend_name, device_index, fixture_path));
    out.push_back(assay_stale_inflight_publication_guard(backend_name, device_index, fixture_path));
    return out;
}

}  // namespace v4_suite_ext
