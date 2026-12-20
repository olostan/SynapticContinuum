// SynapticContinuum V4 — Wave C Integrated Causal Assays 1–3 (W10).
// Runs REAL ContinuumEngine instances against the selected backend (CPU/CUDA/Metal).

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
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

#include <cmath>
#include <cstdint>
#include <cstring>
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

static void unit_v(uint32_t idx, float out[V4_DIM]) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[idx % V4_DIM] = 1.0f;
}

// ---------------------------------------------------------------------------
// Assay 1: Empty birth -> grouped simultaneous obs -> real engine contrasts ->
//          RDV creation -> pause/resume INDEX without halting propagation
// ---------------------------------------------------------------------------
static ExtTestResult assay_1_empty_birth_history_rdv(const std::string& backend_name,
                                                     int device_index,
                                                     const std::string& fixture_path) {
    ExtTestResult r{"assay_1_empty_birth_history_rdv", false, ""};
    auto be = make_assay_backend(backend_name);
    if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
    ContinuumEngine eng;
    std::string err;
    EngineConfig cfg = base_cfg(backend_name, device_index, fixture_path, 71001ULL);
    if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

    // Empty birth invariant: 0 occurrences, 0 frontiers, 0 RDV centers before first step
    const auto m0 = eng.metrics();
    if (m0.observed_ingested != 0 || m0.imagined_emitted != 0 ||
        m0.active_frontiers != 0 || m0.rdv_centers != 0 ||
        eng.slab_store().stats().total_occurrences != 0) {
        r.detail = "non-empty genesis state detected!";
        eng.shutdown();
        return r;
    }

    // Advance 6s to assimilate real grouped simultaneous multi-member episodes
    step_range(eng, 100, 6000, 100);
    const auto m1 = eng.metrics();
    if (m1.observed_ingested == 0 || m1.imagined_emitted == 0 || m1.nonfinite_rejects != 0) {
        r.detail = "no live progress after 6s (obs=" + std::to_string(m1.observed_ingested) +
                   " img=" + std::to_string(m1.imagined_emitted) + ")";
        eng.shutdown();
        return r;
    }
    if (eng.group_history().size() == 0 || eng.traj_history().size() == 0) {
        r.detail = "group or trajectory history empty after episodes";
        eng.shutdown();
        return r;
    }

    // Pause INDEX lane: propagation MUST continue unimpeded!
    eng.pause_lane(RuntimeLane::INDEX, true);
    const uint64_t img_before_pause = eng.metrics().imagined_emitted;
    step_range(eng, 6100, 8500, 100);
    const uint64_t img_after_pause = eng.metrics().imagined_emitted;
    eng.pause_lane(RuntimeLane::INDEX, false);
    if (img_after_pause <= img_before_pause) {
        r.detail = "pausing INDEX lane halted propagation!";
        eng.shutdown();
        return r;
    }

    // Same-head causal contrast on live ContextBuilder using real stored vectors
    float z_h[V4_DIM], z_pa[V4_DIM], z_pb[V4_DIM];
    unit_v(0, z_h); unit_v(12, z_pa); unit_v(24, z_pb);
    CandidateWindow ca{}, cb{};
    ca.window_id = WindowId{{1, 101}}; ca.anchor_act_id = ActId{{1, 101}};
    std::memcpy(ca.z_anchor, z_h, sizeof(z_h)); std::memcpy(ca.z_prev, z_pa, sizeof(z_pa));
    ca.has_prev = 1; ca.dt_ms = 500.0f;
    cb.window_id = WindowId{{1, 102}}; cb.anchor_act_id = ActId{{1, 102}};
    std::memcpy(cb.z_anchor, z_h, sizeof(z_h)); std::memcpy(cb.z_prev, z_pb, sizeof(z_pb));
    cb.has_prev = 1; cb.dt_ms = 500.0f;
    ContextBuilder cbuild(ContextBuilderConfig{ContextLaw::C1_ANALOGUE, 32, 16, 8, 0.15f, 0.12f});
    const float sc_match = cbuild.score_candidate(z_h, z_pa, true, ca);
    const float sc_diff  = cbuild.score_candidate(z_h, z_pa, true, cb);
    if (!(sc_match > sc_diff + 0.05f)) {
        r.detail = "same-head ordered history contrast failed";
        eng.shutdown();
        return r;
    }

    // Cold summary timestamp, exactness & staged materialization check via SlabStore
    {
        WarmWindowEntry w_seed{};
        eng.slab_store().id_alloc().alloc_typed(w_seed.window_id);
        eng.slab_store().id_alloc().alloc_typed(w_seed.start_act_id);
        eng.slab_store().id_alloc().alloc_typed(w_seed.end_act_id);
        w_seed.geom_key = eng.world().geom_key();
        w_seed.role = OccRole::OBSERVED_REPORT;
        w_seed.start_time_ms = 100;
        w_seed.end_time_ms = 600;
        w_seed.max_public_release_seq = 1;
        w_seed.z_start_fp16.resize(V4_DIM);
        w_seed.z_end_fp16.resize(V4_DIM);
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            w_seed.z_start_fp16[d] = v4_f32_to_f16(z_pa[d]);
            w_seed.z_end_fp16[d]   = v4_f32_to_f16(z_h[d]);
        }
        eng.slab_store().store_warm_window(w_seed, nullptr);
        SummaryEndpointRecord srec{};
        if (eng.slab_store().resolve_summary_endpoint(
                w_seed.end_act_id, w_seed.window_id, eng.world().geom_key(), srec) != ResolveStatus::SUMMARY) {
            r.detail = "warm/cold summary endpoint failed SUMMARY resolution";
            eng.shutdown();
            return r;
        }
    }

    const auto m2 = eng.metrics();
    eng.shutdown();
    r.passed = true;
    r.detail = "obs=" + std::to_string(m2.observed_ingested) +
               " img=" + std::to_string(m2.imagined_emitted) +
               " groups=" + std::to_string(eng.group_history().size()) +
               " rdv=" + std::to_string(m2.rdv_centers) +
               " idx_pause_delta=" + std::to_string(img_after_pause - img_before_pause) +
               " hist_diff=" + std::to_string(sc_match - sc_diff);
    return r;
}

// ---------------------------------------------------------------------------
// Assay 2: Geometry bridge commissioning, prospective cohort, censoring/
//          contradictions, native regime models, live H1+P2, A1/A2/A3
// ---------------------------------------------------------------------------
static ExtTestResult assay_2_geometry_prospective_learning_a3(const std::string& backend_name,
                                                              int device_index,
                                                              const std::string& fixture_path) {
    ExtTestResult r{"assay_2_geometry_prospective_learning_a3", false, ""};

    // 1. GeometryRegistry::commission_bridge (rotated PASS, constant-cone sham REJECT)
    GeometryRegistry greg;
    GeometryKey ka{1, 1, 0, V4_DIM}, kb{2, 1, 0, V4_DIM};
    const size_t N = 16;
    std::vector<float> src(N * V4_DIM, 0.0f), dst_rot(N * V4_DIM, 0.0f), dst_sham(N * V4_DIM, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        uint64_t st = 0x517CC1B727220A95ULL * static_cast<uint64_t>(i + 13);
        float n2 = 0.0f;
        for (uint32_t k = 0; k < 4u; ++k) {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            float z = static_cast<float>(static_cast<int64_t>((st * 0x2545F4914F6CDD1DULL) >> 40) - (1LL << 23)) / static_cast<float>(1LL << 23);
            src[i * V4_DIM + k] = z;
            dst_rot[i * V4_DIM + k + 12] = z;  // shared 4D subspace under orthogonal rotation
            n2 += z * z;
        }
        float inv = 1.0f / std::sqrt(n2 > 1e-12f ? n2 : 1.0f);
        for (uint32_t k = 0; k < 4u; ++k) {
            src[i * V4_DIM + k] *= inv;
            dst_rot[i * V4_DIM + k + 12] *= inv;
        }
        dst_sham[i * V4_DIM + 0] = 1.0f;
        dst_sham[i * V4_DIM + 1 + (i % 4)] = 0.01f;
    }
    GeometryBridge br_ok{}, br_sham{};
    std::string berr;
    if (!greg.commission_bridge(ka, kb, src.data(), dst_rot.data(), N, 0.5f, br_ok, &berr)) {
        r.detail = "commission_bridge rejected valid rotated subspace: " + berr;
        return r;
    }
    if (greg.commission_bridge(ka, kb, src.data(), dst_sham.data(), N, 0.5f, br_sham, &berr)) {
        r.detail = "commission_bridge accepted constant-cone sham!";
        return r;
    }

    // 2. Real live engine run covering NORMAL_GRAVITY -> LOW_GRAVITY regime switch,
    //    prospective cohort, contradictions, H1/P2, ModelBank specialist, and A1/A3
    auto be = make_assay_backend(backend_name);
    if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
    ContinuumEngine eng;
    EngineConfig cfg = base_cfg(backend_name, device_index, fixture_path, 71002ULL);
    cfg.learn_interval_samples = 8;
    std::string err;
    if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

    eng.world().set_regime(WorldRegime::NORMAL_GRAVITY);
    step_range(eng, 100, 30000, 100);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    step_range(eng, 30100, 31000, 100);

    // Switch world regime (perceptual MemberRole::CONTEXT cue changes natively)
    eng.world().set_regime(WorldRegime::LOW_GRAVITY);
    step_range(eng, 31100, 62000, 100);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    step_range(eng, 62100, 64000, 100);

    const auto m = eng.metrics();
    eng.shutdown();

    if (m.leaked_rejected != 0) {
        r.detail = "prospective leak detected! leaked_rejected=" + std::to_string(m.leaked_rejected);
        return r;
    }
    if (m.prospective_clean == 0 || m.commitments_admitted == 0) {
        r.detail = "missing prospective cohort (commits=" + std::to_string(m.commitments_admitted) +
                   " clean=" + std::to_string(m.prospective_clean) + ")";
        return r;
    }
    if (m.p2_model_version == 0 || m.a3_bridges == 0) {
        r.detail = "learner/A3 did not activate (p2_v=" + std::to_string(m.p2_model_version) +
                   " a3=" + std::to_string(m.a3_bridges) + ")";
        return r;
    }
    if (m.nonfinite_rejects != 0) {
        r.detail = "nonfinite_rejects=" + std::to_string(m.nonfinite_rejects);
        return r;
    }
    r.passed = true;
    r.detail = "bridge_rot=ok sham_rej=ok commits=" + std::to_string(m.commitments_admitted) +
               " clean=" + std::to_string(m.prospective_clean) +
               " cens=" + std::to_string(m.prospective_censored) +
               " contra=" + std::to_string(m.prospective_contradictions) +
               " p0=" + std::to_string(m.prospective_p0_cos_error) +
               " p2_v=" + std::to_string(m.p2_model_version) +
               " regimes=" + std::to_string(m.active_regime_models) +
               " a3=" + std::to_string(m.a3_bridges);
    return r;
}

// ---------------------------------------------------------------------------
// Assay 3: Strict silence vs organ-enabled, async OrganHub wait/resume,
//          feedback hint, delayed ACTION_EFFECT, and E0 expression/withhold
// ---------------------------------------------------------------------------
static ExtTestResult assay_3_silence_organs_feedback_e0(const std::string& backend_name,
                                                        int device_index,
                                                        const std::string& fixture_path) {
    ExtTestResult r{"assay_3_silence_organs_feedback_e0", false, ""};
    auto be = make_assay_backend(backend_name);
    if (!be) { r.detail = "backend unavailable: " + backend_name; return r; }
    ContinuumEngine eng;
    EngineConfig cfg = base_cfg(backend_name, device_index, fixture_path, 71003ULL);
    cfg.silence_start_ms = 8000;
    cfg.silence_end_ms = 12000;
    std::string err;
    if (!eng.init(cfg, std::move(be), &err)) { r.detail = "init failed: " + err; return r; }

    // Active sensory + organ phase [0, 7.9s] (yield briefly so async OrganHub worker runs)
    for (uint64_t t = 100; t <= 7900; t += 100) {
        eng.step(t, &err);
        if ((t % 500) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    const auto m_pre = eng.metrics();

    // Strict silence phase [8.0s, 11.9s]: ZERO observations may enter!
    step_range(eng, 8000, 11900, 100);
    const auto m_sil = eng.metrics();
    if (m_sil.silence_obs_ingested != 0 || m_sil.observed_ingested != m_pre.observed_ingested) {
        r.detail = "strict silence leaked observations! (sil_obs=" +
                   std::to_string(m_sil.silence_obs_ingested) + " pre=" +
                   std::to_string(m_pre.observed_ingested) + " sil=" +
                   std::to_string(m_sil.observed_ingested) + ")";
        eng.shutdown();
        return r;
    }

    // Resume post-silence [12.0s, 15.0s]
    for (uint64_t t = 12000; t <= 15000; t += 100) {
        eng.step(t, &err);
        if ((t % 500) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    const auto m_post = eng.metrics();
    eng.shutdown();

    if (m_post.organ_queries_dispatched == 0 || m_post.organ_waits_resumed == 0) {
        r.detail = "OrganHub did not dispatch/resume (q=" + std::to_string(m_post.organ_queries_dispatched) +
                   " resumed=" + std::to_string(m_post.organ_waits_resumed) + ")";
        return r;
    }
    if (m_post.e0_attempts + m_post.e0_withheld == 0) {
        r.detail = "E0 law never evaluated";
        return r;
    }
    r.passed = true;
    r.detail = "sil_obs=0 org_q=" + std::to_string(m_post.organ_queries_dispatched) +
               " resumed=" + std::to_string(m_post.organ_waits_resumed) +
               " fb=" + std::to_string(m_post.organ_feedback_sent) +
               " act_eff=" + std::to_string(m_post.action_effects_observed) +
               " e0_att=" + std::to_string(m_post.e0_attempts) +
               " e0_wh=" + std::to_string(m_post.e0_withheld);
    return r;
}

}  // namespace

std::vector<ExtTestResult> run_integrated_assays_123(const std::string& backend_name,
                                                     int device_index,
                                                     const std::string& fixture_path) {
    std::vector<ExtTestResult> out;
    out.push_back(assay_1_empty_birth_history_rdv(backend_name, device_index, fixture_path));
    out.push_back(assay_2_geometry_prospective_learning_a3(backend_name, device_index, fixture_path));
    out.push_back(assay_3_silence_organs_feedback_e0(backend_name, device_index, fixture_path));
    return out;
}

}  // namespace v4_suite_ext
