// SynapticContinuum V4 — Unified Wave B2 live developmental engine core.
// Zero developed state on fresh init; independent async worker lanes (Index, Evidence/Learn,
// OrganHub, Checkpoint); fair due-time scheduling; submit_batch_async/poll_batch_async.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"
#include <iostream>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace v4 {

namespace {

const char* pred_name(PredLaw p) {
    switch (p) {
        case PredLaw::P0: return "P0"; case PredLaw::P1: return "P1";
        case PredLaw::P2A: return "P2a"; case PredLaw::P2B: return "P2b";
    }
    return "P?";
}

const char* sel_name(SelLaw s) { return s == SelLaw::T0 ? "T0" : "T1"; }

const char* ctx_name(ContextLaw c) {
    switch (c) {
        case ContextLaw::C0_ENDPOINT: return "C0";
        case ContextLaw::C1_ANALOGUE: return "C1";
        case ContextLaw::C2_DIVERSE:  return "C2";
    }
    return "C?";
}

const char* idx_name(IndexMode m) {
    switch (m) {
        case IndexMode::ON: return "on"; case IndexMode::LAG: return "lag"; case IndexMode::OFF: return "off";
    }
    return "off";
}

const char* rep_name(HBasisMode h) {
    switch (h) {
        case HBasisMode::H0_ABSENT: return "H0";
        case HBasisMode::H1A_VARIANCE: return "H1a";
        case HBasisMode::H1B_MIXED_CONTRAST: return "H1b";
    }
    return "H0";
}

WorldSplit parse_world_split_str(const std::string& s) {
    if (s == "train_dev")       return WorldSplit::TRAIN_DEV;
    if (s == "holdout_episode") return WorldSplit::HOLDOUT_EPISODE;
    if (s == "holdout_combo")   return WorldSplit::HOLDOUT_COMBO;
    if (s == "holdout_regime")  return WorldSplit::HOLDOUT_REGIME;
    if (s == "holdout_xling")   return WorldSplit::HOLDOUT_XLING;
    return WorldSplit::ALL;
}

template <typename W = DevWorld>
const char* world_split_to_cstr(WorldSplit s) {
    if constexpr (requires { W::split_name(s); }) {
        return W::split_name(s);
    } else {
        switch (s) {
            case WorldSplit::TRAIN_DEV:       return "train_dev";
            case WorldSplit::HOLDOUT_EPISODE: return "holdout_episode";
            case WorldSplit::HOLDOUT_COMBO:   return "holdout_combo";
            case WorldSplit::HOLDOUT_REGIME:  return "holdout_regime";
            case WorldSplit::HOLDOUT_XLING:   return "holdout_xling";
            case WorldSplit::ALL:
            default:                          return "all";
        }
    }
}

template <typename W>
WorldSplit world_effective_split_of(const W& w) {
    if constexpr (requires { w.effective_split(); }) {
        return w.effective_split();
    } else {
        return w.split();
    }
}

template <typename W>
uint32_t world_effective_tracks_of(const W& w) {
    if constexpr (requires { w.effective_num_tracks(); }) {
        return w.effective_num_tracks();
    } else {
        return w.track_count();
    }
}

struct CompatTransitionOutcome {
    WorldSplit prev_split = WorldSplit::ALL;
    WorldSplit effective_split = WorldSplit::ALL;
    uint32_t   prev_tracks = 1u;
    uint32_t   effective_tracks = 1u;
    uint32_t   drained_pending_packets = 0u;
    uint32_t   drained_pending_actions = 0u;
    uint64_t   release_watermark = 0ULL;
    bool       applied = false;
};

template <typename W>
CompatTransitionOutcome apply_world_transition_compat(W& w,
                                                      WorldSplit target_split,
                                                      uint32_t target_tracks,
                                                      bool diverse_regimes) {
    CompatTransitionOutcome out{};
    if constexpr (requires { w.apply_prospective_transition(target_split, target_tracks, diverse_regimes); }) {
        auto tr = w.apply_prospective_transition(target_split, target_tracks, diverse_regimes);
        out.prev_split = tr.prev_split;
        out.effective_split = tr.effective_split;
        out.prev_tracks = tr.prev_tracks;
        out.effective_tracks = tr.effective_tracks;
        out.drained_pending_packets = tr.drained_pending_packets;
        out.drained_pending_actions = tr.drained_pending_actions;
        out.release_watermark = tr.release_watermark;
        out.applied = tr.applied;
    } else {
        out.prev_split = w.split();
        out.prev_tracks = w.track_count();
        w.set_split(target_split);
        if (target_tracks > 1u) {
            TrackConfig tc{};
            tc.num_tracks = target_tracks;
            tc.diverse_regimes = diverse_regimes;
            w.configure_multi_track(tc);
        }
        out.effective_split = w.split();
        out.effective_tracks = w.track_count();
        out.release_watermark = w.current_public_release_seq();
        out.applied = true;
    }
    return out;
}

std::string build_profile_str(const EngineConfig& cfg) {
    std::string s = std::string(pred_name(cfg.pred_law)) + "_" + sel_name(cfg.sel_law) + "_" +
                    ctx_name(cfg.context_law) + "_" + (cfg.enable_a3 ? "A3" : (cfg.enable_a1 ? "A1" : "A0")) +
                    "_" + rep_name(cfg.rep_mode) + (cfg.enable_d1 ? "_D1" : "_D0") + "_idx-" + idx_name(cfg.index_mode);
    return s;
}

uint64_t wall_ms_now() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

float hash_u01(uint64_t a, uint64_t b) {
    uint64_t h = a * 0x9E3779B97F4A7C15ULL ^ (b * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL);
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27; h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return static_cast<float>((h >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
}

uint64_t coarse_context_regime_hash(const float z[V4_DIM]) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t d = 0; d < 16u; ++d) {
        h ^= (z[d] >= 0.0f) ? 1ULL : 0ULL;
        h *= 0x100000001B3ULL;
    }
    return h ? h : 1ULL;
}

}  // namespace

ContinuumEngine::ContinuumEngine() = default;
ContinuumEngine::~ContinuumEngine() { shutdown(); }

void ContinuumEngine::register_default_laws() {
    auto make = [&](uint64_t seq, LawFamily fam, const char* nm, uint32_t impl, float prob) -> ProfileId {
        LawProfileDesc d{};
        d.profile_id = ProfileId{1ULL, seq};
        d.family = fam;
        d.impl_id = impl;
        d.version = 1u;
        d.routing_prob = prob;
        d.geom_key = geom_.key;
        std::strncpy(d.name, nm, sizeof(d.name) - 1);
        std::string err;
        law_reg_->register_law(d, &err);
        return d.profile_id;
    };
    prof_p0_  = make(1, LawFamily::PREDICTION, "P0",  0, cfg_.pred_law == PredLaw::P0  ? 1.0f : 0.0f);
    prof_p1_  = make(2, LawFamily::PREDICTION, "P1",  1, cfg_.pred_law == PredLaw::P1  ? 1.0f : 0.0f);
    prof_p2a_ = make(3, LawFamily::PREDICTION, "P2a", 2, cfg_.pred_law == PredLaw::P2A ? 1.0f : 0.0f);
    prof_p2b_ = make(4, LawFamily::PREDICTION, "P2b", 3, cfg_.pred_law == PredLaw::P2B ? 1.0f : 0.0f);
    law_reg_->set_fallback(LawFamily::PREDICTION, prof_p1_);

    prof_c0_ = make(10, LawFamily::CONTEXT, "C0", 0, cfg_.context_law == ContextLaw::C0_ENDPOINT ? 1.0f : 0.0f);
    prof_c1_ = make(11, LawFamily::CONTEXT, "C1", 1, cfg_.context_law == ContextLaw::C1_ANALOGUE ? 1.0f : 0.0f);
    prof_c2_ = make(12, LawFamily::CONTEXT, "C2", 2, cfg_.context_law == ContextLaw::C2_DIVERSE  ? 1.0f : 0.0f);
    law_reg_->set_fallback(LawFamily::CONTEXT, prof_c2_);

    prof_t0_ = make(20, LawFamily::SELECTION, "T0", 0, cfg_.sel_law == SelLaw::T0 ? 1.0f : 0.0f);
    prof_t1_ = make(21, LawFamily::SELECTION, "T1", 1, cfg_.sel_law == SelLaw::T1 ? 1.0f : 0.0f);
    law_reg_->set_fallback(LawFamily::SELECTION, prof_t1_);

    prof_cad0_ = make(30, LawFamily::CADENCE, "CAD0", 0, 1.0f);
    law_reg_->set_fallback(LawFamily::CADENCE, prof_cad0_);
}

bool ContinuumEngine::init(const EngineConfig& cfg,
                           std::unique_ptr<IBatchBackend> backend,
                           std::string* err) {
    shutdown();
    if (!backend) { if (err) *err = "continuum_engine: null backend"; return false; }
    cfg_ = cfg;
    backend_ = std::move(backend);

    geom_.init_matryoshka_identity_scaled(1ULL, 1u);
    geom_.model_id = "mlx-community/embeddinggemma-2-8bit";
    geom_.prompt_profile = "task: sentence similarity | query: ";

    BackendInitConfig bcfg;
    bcfg.device_index = cfg_.device_index;
    bcfg.n_slabs = cfg_.n_slabs + SlabStore::kNumSummaryStagingSlabs;
    bcfg.max_model_slots = cfg_.max_model_slots;
    bcfg.max_batch_items = std::max<uint32_t>(cfg_.max_frontiers, cfg_.batch_target * 2u);
    bcfg.rows_per_slab = std::max<uint32_t>(
        cfg_.rows_per_slab,
        std::max<uint32_t>(256u, bcfg.max_batch_items * (V4_F1_SLOTS + V4_P1_MAX_CANDS * 2u)));
    bcfg.lease_cap_bytes = cfg_.vram_lease_bytes;
    if (!backend_->init(bcfg, err)) return false;
    if (!backend_->upload_proj32(geom_, err)) return false;

    SlabStoreConfig scfg;
    scfg.n_slabs = cfg_.n_slabs;
    scfg.rows_per_slab = cfg_.rows_per_slab;
    scfg.max_warm_bytes = cfg_.max_warm_bytes;
    scfg.max_cold_bytes = cfg_.max_cold_bytes;
    scfg.initial_ns_epoch = cfg_.initial_ns_epoch;
    scfg.retention_policy = cfg_.retention_policy;
    scfg.staging_rows_cap = bcfg.rows_per_slab;
    slab_store_ = std::make_unique<SlabStore>(scfg);
    slab_synced_len_.assign(cfg_.n_slabs, 0u);

    traj_hist_ = std::make_unique<TrajectoryHistoryTable>();
    grp_hist_ = std::make_unique<GroupHistoryIndex>();
    scope_store_ = std::make_unique<ScopeStore>();
    relation_store_ = std::make_unique<RelationStore>();
    revision_store_ = std::make_unique<EpistemicRevisionStore>();
    inhibit_endogenous_prop_.store(cfg_.inhibit_endogenous_prop, std::memory_order_relaxed);

    if (cfg_.ablate_context) {
        cfg_.context_law = ContextLaw::C0_ENDPOINT;
        cfg_.enable_a1 = false;
        cfg_.enable_a2 = false;
        cfg_.enable_a3 = false;
        cfg_.enable_d1 = false;
    }

    AssociationConfig acfg;
    acfg.enable_a1 = cfg_.enable_a1;
    acfg.enable_a2 = cfg_.enable_a2;
    acfg.enable_a3 = cfg_.enable_a3;
    acfg.enable_d1 = cfg_.enable_d1;
    assoc_store_ = std::make_unique<AssociationStore>(acfg);
    a3_store_ = std::make_unique<A3BridgeStore>(A3BridgeConfig{cfg_.enable_a3});
    ActivitySilentConfig astcfg{};
    astcfg.enabled = cfg_.c03_activity_silent;
    astcfg.sham_sweep = cfg_.c03_activity_silent_sham;
    astcfg.inhibit_sweeps = cfg_.c03_activity_silent_inhibit || cfg_.inhibit_endogenous_prop;
    activity_silent_ = std::make_unique<ActivitySilentTrace>(astcfg);
    last_ast_sweep_ms_ = 0;
    SignificanceConfig sigcfg{};
    sigcfg.mode = cfg_.c04_sig_mode;
    sigcfg.disp_law = cfg_.c06_disp_law;
    sigcfg.c07_recon_law = cfg_.c07_recon_law;
    sigcfg.c07_phase_ctc = cfg_.c07_phase_ctc;
    sigcfg.c07_adj_rel = cfg_.c07_adj_rel;
    sigcfg.c08_self_dev = cfg_.c08_self_dev;
    sigcfg.c08_op_sham = cfg_.c08_op_sham;
    sigcfg.c08_calibrated_recon = cfg_.c08_calibrated_recon;
    sigcfg.c09_func_geom = cfg_.c09_func_geom;
    sigcfg.c09_op_sham = cfg_.c09_op_sham;
    sigcfg.c11_reflective = cfg_.c11_reflective;
    sigcfg.c12_self_transform = cfg_.c12_self_transform;
    sigcfg.c12_disable_catalysis = cfg_.c12_disable_catalysis;
    sigcfg.c11_allow_v16_migration = cfg_.c11_allow_v16_migration;
    sigcfg.sever_coupling = cfg_.c06_sever_coupling;
    sigcfg.freeze_disposition = cfg_.c06_freeze_disp || cfg_.freeze_learning;
    sigcfg.inhibit_silence = cfg_.c04_sig_inhibit_silence || cfg_.inhibit_endogenous_prop;
    sigcfg.freeze_meta_router = cfg_.c04_freeze_meta_router || cfg_.freeze_learning;
    sigcfg.sham_seed = static_cast<uint32_t>(cfg_.seed ^ 0xC04516F1ULL);
    significance_field_ = std::make_unique<SignificanceField>(sigcfg);
    c05_inquiry_rng_ = cfg_.seed * 0x9E3779B97F4A7C15ULL + 0xC051A712ULL;
    if (cfg_.c05_inquiry_mode != C05InquiryMode::OFF && !cfg_.c05_look_ledger_path.empty()) {
        c05_look_channel_ = std::make_unique<LookChannel>();
        (void)c05_look_channel_->load(cfg_.c05_look_ledger_path, cfg_.c02_split, cfg_.c05_look_single_view);
    }
    last_sig_sweep_ms_ = 0;
    disp_store_ = std::make_unique<DispositionStore>(DispositionConfig{cfg_.enable_d1});

    RendezvousConfig rcfg;
    rcfg.enabled = (cfg_.index_mode != IndexMode::OFF);
    rcfg.lag_ms = (cfg_.index_mode == IndexMode::LAG) ? cfg_.index_lag_ms : 0ULL;
    rcfg.birth_cos_dist = cfg_.rdv_birth_dist;
    rdv_index_ = std::make_unique<RendezvousIndex>(rcfg);

    ContextBuilderConfig cbcfg;
    cbcfg.law = cfg_.context_law;
    cbcfg.t1_hab_boost = cfg_.t1_hab_boost;
    cbcfg.a1_admit_threshold = cfg_.a1_admit_threshold;
    cbcfg.enable_cold_recall = cfg_.enable_cold_recall;
    cbcfg.ablate_history = cfg_.ablate_history;
    cbcfg.ablate_context = cfg_.ablate_context;
    cbcfg.ablate_relations = cfg_.ablate_relations;
    cbcfg.ablate_epistemic = cfg_.ablate_epistemic;
    cbcfg.ablate_scope = cfg_.ablate_scope;
    cbcfg.ablate_multiscale_time = cfg_.ablate_multiscale_time;
    cbcfg.c03_endogenous_p1 = cfg_.c03_endogenous_p1;
    cbcfg.c03_protect_assoc_slots = cfg_.c03_protect_assoc_slots;
    ctx_builder_ = std::make_unique<ContextBuilder>(cbcfg);

    ModControllerConfig mcfg;
    mcfg.mode = cfg_.mod_mode;
    mod_ctrl_ = std::make_unique<ModulationController>(mcfg);
    lane_alloc_ = std::make_unique<DeficitLaneAllocator>();
    lane_alloc_->configure_default_lanes();

    law_reg_ = std::make_unique<LawRegistry>();
    register_default_laws();
    SampleStoreConfig sscfg;
    sscfg.max_samples = std::max<size_t>(16u, cfg_.sample_store_max_samples);
    sample_store_ = std::make_unique<SampleStore>(sscfg);
    model_bank_ = std::make_unique<ModelBank>(cfg_.max_model_slots);
    {
        std::lock_guard<std::mutex> mlk(model_bank_mu_);
        resident_slot_pkgs_.clear();
        model_publication_gen_ = 0ULL;
    }
    {
        std::lock_guard<std::mutex> ulk(model_upload_mu_);
        model_upload_q_.clear();
        pending_candidates_by_regime_.clear();
    }
    next_model_pkg_id_.store(1u, std::memory_order_relaxed);
    next_h_version_.store(1u, std::memory_order_relaxed);
    learner_ = std::make_unique<LearnerRidge>();
    rep_h1_ = std::make_unique<RepH1>();
    rep_h1_->reset_h0();

    CheckpointConfig ckcfg;
    ckcfg.dir = cfg_.ckpt_out_dir;
    if (cfg_.ckpt_burst_bytes > 0) ckcfg.burst_cap_bytes = cfg_.ckpt_burst_bytes;
    ckpt_store_ = std::make_unique<CheckpointStore>(ckcfg);

    world_ = std::make_unique<DevWorld>();
    if (!cfg_.fixture_path.empty()) {
        if (!world_->load_fixture(cfg_.fixture_path, geom_, err)) return false;
    } else {
        const char* cands[] = {"/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin", "/mnt/work/v4_scratch/fixtures/eg2_fixture.bin", nullptr};
        bool loaded = false;
        for (int i = 0; cands[i]; ++i) if (world_->load_fixture(cands[i], geom_, nullptr)) { loaded = true; break; }
        if (!loaded) { if (err) *err = "continuum_engine: no fixture found (pass --fixture)"; return false; }
    }
    world_->reset(cfg_.seed, 1ULL, cfg_.silence_start_ms, cfg_.silence_end_ms);
    const WorldSplit requested_split = parse_world_split_str(cfg_.world_split);
    world_->set_split(requested_split);
    if (cfg_.n_tracks > 1u) {
        TrackConfig tc{};
        tc.num_tracks = cfg_.n_tracks;
        tc.diverse_regimes = world_->is_c01_384();
        world_->configure_multi_track(tc);
    }
    if (!cfg_.c02_items_path.empty()) {
        c02_world_ = std::make_unique<DevWorldC02>();
        C02WorldConfig wcfg{};
        wcfg.seed = cfg_.seed;
        wcfg.ns_epoch = cfg_.initial_ns_epoch + 200ULL;
        wcfg.num_tracks = std::max<uint32_t>(1u, cfg_.n_tracks);
        wcfg.step_interval_ms = std::max<uint32_t>(50u, cfg_.world_step_ms);
        wcfg.suffix_swap_arm = cfg_.c02_suffix_swap_arm;
        wcfg.strip_metadata = cfg_.c02_strip_metadata;
        wcfg.flip_source_reliability = cfg_.c02_flip_source_reliability;
        wcfg.geom_key = geom_.key;
        if (cfg_.c02_split == "train_dev") wcfg.split = C02Split::TRAIN_DEV;
        else if (cfg_.c02_split == "holdout_relation") wcfg.split = C02Split::HOLDOUT_RELATION;
        else if (cfg_.c02_split == "holdout_scope") wcfg.split = C02Split::HOLDOUT_SCOPE;
        else if (cfg_.c02_split == "holdout_time") wcfg.split = C02Split::HOLDOUT_TIME;
        else if (cfg_.c02_split == "holdout_suffix_swap") wcfg.split = C02Split::HOLDOUT_SUFFIX_SWAP;
        else wcfg.split = C02Split::ALL;
        if (!c02_world_->load(cfg_.fixture_path, cfg_.c02_items_path, wcfg)) {
            if (err) *err = "continuum_engine: failed to load C02 world from " + cfg_.c02_items_path;
            return false;
        }
        if (cfg_.silence_end_ms > cfg_.silence_start_ms) {
            c02_world_->set_silence_window(cfg_.silence_start_ms, cfg_.silence_end_ms);
        }
    }
    if (!cfg_.organ_hints_jsonl.empty()) {
        if (!load_organ_hints_jsonl(cfg_.organ_hints_jsonl, err)) {
            return false;
        }
    }
    matcher_ = std::make_unique<EvidenceMatcher>(cfg_.initial_ns_epoch + 1000ULL);

    microscope_ = std::make_unique<SemanticMicroscope>();
    microscope_->configure(cfg_.microscope_path,
                           cfg_.observer_enabled ? cfg_.microscope_interval_ms : 0ULL,
                           cfg_.fixture_path, cfg_.manifest_path, geom_,
                           cfg_.microscope_max_bytes,
                           cfg_.initial_ns_epoch,
                           cfg_.host_id,
                           cfg_.microscope_run_id,
                           cfg_.lineage_id);

    DeviceMetrics dm = backend_->query_device_metrics();
    metrics_ = EngineMetrics{};
    metrics_.backend_name = dm.backend_name;
    metrics_.device_name = dm.device_name;
    metrics_.host_id = cfg_.host_id;
    metrics_.vram_allocated_bytes = dm.vram_allocated_bytes;
    metrics_.vram_free_bytes = dm.vram_free_bytes;
    metrics_.law_profile_str = build_profile_str(cfg_);
    lifetime_offset_ms_ = 0;

    init_s4();

    // Optional restore or fork from saved checkpoint root (schema v2+ full-fidelity)
    // PI B1 Integrity Guard: --fork-from without --ckpt-out MUST fail closed, never silently cold-start!
    bool restored = false;
    if (!cfg_.fork_from_dir.empty()) {
        if (cfg_.ckpt_out_dir.empty()) {
            if (err) *err = "fork failed: --fork-from requires non-empty --ckpt-out (refusing silent cold start)";
            return false;
        }
        auto rr = ckpt_store_->fork_from(cfg_.fork_from_dir, cfg_.ckpt_out_dir, cfg_.lineage_id, wall_ms_now());
        if (!rr.ok) { if (err) *err = "fork failed: " + rr.error; return false; }
        if (!apply_restored_payload(rr, err)) return false;
        restored = true;
    } else if (!cfg_.ckpt_in_dir.empty()) {
        CheckpointConfig icfg = ckcfg;
        icfg.dir = cfg_.ckpt_in_dir;
        CheckpointStore instore(icfg);
        auto rr = instore.restore(wall_ms_now());
        if (!rr.ok) { if (err) *err = "restore failed: " + rr.error; return false; }
        if (!apply_restored_payload(rr, err)) return false;
        restored = true;
    }

    if (restored && !cfg_.transplant_ast_from_dir.empty() && activity_silent_) {
        CheckpointConfig tcfg = ckcfg;
        tcfg.dir = cfg_.transplant_ast_from_dir;
        CheckpointStore tstore(tcfg);
        auto trr = tstore.restore(wall_ms_now());
        if (!trr.ok) {
            if (err) *err = "transplant-ast-from failed: " + trr.error;
            return false;
        }
        if (trr.payload.activity_silent_state.empty()) {
            if (err) *err = "transplant-ast-from failed: donor checkpoint has empty activity_silent_state";
            return false;
        }
        // Fail closed on cross-prefix future leakage (donor watermark > recipient watermark)
        if (trr.payload.max_public_rel_seq > last_rel_seq_) {
            if (err) *err = "transplant-ast-from failed: donor release watermark exceeds recipient (cross-prefix leak)";
            return false;
        }
        if (!activity_silent_->deserialize(trr.payload.activity_silent_state.data(),
                                           trr.payload.activity_silent_state.size())) {
            if (err) *err = "transplant-ast-from failed: corrupt or incompatible activity_silent_state payload";
            return false;
        }
        last_ast_sweep_ms_ = activity_silent_->last_sweep_ms();
    }

    if (restored && !cfg_.transplant_sig_from_dir.empty() && significance_field_) {
        CheckpointConfig tcfg = ckcfg;
        tcfg.dir = cfg_.transplant_sig_from_dir;
        CheckpointStore tstore(tcfg);
        auto trr = tstore.restore(wall_ms_now());
        if (!trr.ok) {
            if (err) *err = "transplant-sig-from failed: " + trr.error;
            return false;
        }
        if (trr.payload.significance_field_state.empty()) {
            if (err) *err = "transplant-sig-from failed: donor checkpoint has empty significance_field_state";
            return false;
        }
        if (trr.payload.max_public_rel_seq > last_rel_seq_) {
            if (err) *err = "transplant-sig-from failed: donor release watermark exceeds recipient (cross-prefix leak)";
            return false;
        }
        const bool ok_tx = significance_field_->transplant_part(
            trr.payload.significance_field_state.data(),
            trr.payload.significance_field_state.size(),
            cfg_.transplant_sig_part);
        if (!ok_tx) {
            if (err) *err = "transplant-sig-from failed: corrupt or incompatible significance_field_state payload";
            return false;
        }
        last_sig_sweep_ms_ = significance_field_->last_sweep_ms();
    }

    sim_clock_ms_ = (restored && c02_world_ && c02_world_->loaded() && !metrics_.restore_transition_applied)
                        ? c02_world_->saved_sim_ms()
                        : world_->current_sim_ms();
    current_sim_ms_.store(sim_clock_ms_, std::memory_order_relaxed);
    current_lifetime_ms_.store(lifetime_offset_ms_, std::memory_order_relaxed);
    last_step_elapsed_ms_ = 0ULL;
    // E1: Restore prior real-observation lifetime watermark (0ULL at birth; >0ULL ONLY if prior real obs occurred!)
    last_real_obs_lifetime_ms_ = (restored && significance_field_)
                                     ? significance_field_->latest_real_obs_lifetime_ms()
                                     : 0ULL;

    if (restored) {
        // Finding #3: Prospective transition ONLY when --world-split or --n-tracks was explicitly given.
        if (cfg_.world_split_explicit || cfg_.n_tracks_explicit) {
            const WorldSplit prev_split = world_effective_split_of(*world_);
            const uint32_t prev_tracks = world_effective_tracks_of(*world_);
            const WorldSplit target_split = cfg_.world_split_explicit ? requested_split : prev_split;
            const uint32_t target_tracks = cfg_.n_tracks_explicit ? cfg_.n_tracks : prev_tracks;
            auto tr = apply_world_transition_compat(*world_, target_split, target_tracks, world_->is_c01_384());
            if (tr.effective_split != tr.prev_split) {
                if (matcher_) {
                    matcher_->expire_open_before(UINT64_MAX, TimeDomain::SIM_MS, 0ULL);
                    matcher_->expire_open_before(UINT64_MAX, TimeDomain::LIFETIME_MS, 0ULL);
                }
            }
            last_rel_seq_ = std::max(last_rel_seq_, tr.release_watermark);
            metrics_.restore_transition_applied = tr.applied;
            metrics_.restore_prev_world_split = world_split_to_cstr(tr.prev_split);
            metrics_.restore_drained_pending_packets = tr.drained_pending_packets;
            metrics_.restore_transition_release_seq = tr.release_watermark;
        }
        metrics_.effective_world_split = world_split_to_cstr(world_effective_split_of(*world_));
        metrics_.effective_n_tracks = world_effective_tracks_of(*world_);

        // AUD-V4-019: Re-upload ALL non-empty restored PUBLISHED/WRITING slabs to backend
        active_write_slab_ = V4_NO_SLOT;
        output_slab_id_ = V4_NO_SLOT;
        for (uint32_t sid = 0; sid < cfg_.n_slabs; ++sid) {
            SlabHeader sh;
            if (!slab_store_->get_slab_header(sid, sh)) continue;
            if (sh.valid_len > 0 &&
                (sh.lifecycle == SlabLifecycle::PUBLISHED || sh.lifecycle == SlabLifecycle::WRITING)) {
                slab_synced_len_[sid] = 0u;
                sync_slab_delta_to_backend(sid, err);
            }
            if (active_write_slab_ == V4_NO_SLOT &&
                (sh.lifecycle == SlabLifecycle::PUBLISHED || sh.lifecycle == SlabLifecycle::WRITING) &&
                sh.valid_len < cfg_.rows_per_slab) {
                active_write_slab_ = sid;
            }
        }
        // AUD-V4-027: Seed RDV index with up to last 256 restored PUBLISHED rows
        if (rdv_index_ && rdv_index_->enabled()) {
            uint32_t seeded = 0;
            for (int sid = static_cast<int>(cfg_.n_slabs) - 1; sid >= 0 && seeded < 256u; --sid) {
                const SlabRecord* sr = slab_store_->get_slab(static_cast<uint32_t>(sid));
                if (!sr || sr->lifecycle != SlabLifecycle::PUBLISHED || sr->valid_len == 0) continue;
                for (int r = static_cast<int>(sr->valid_len) - 1; r >= 0 && seeded < 256u; --r) {
                    const auto& m = sr->meta[r];
                    if (!m.act_id.valid()) continue;
                    float zf[V4_DIM];
                    const uint16_t* src = sr->z_fp16.data() + static_cast<size_t>(r) * V4_DIM;
                    for (uint32_t d = 0; d < V4_DIM; ++d) zf[d] = v4_f16_to_f32(src[d]);
                    PhysHint rh{sr->slab_id, static_cast<uint32_t>(r), sr->gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0};
                    rdv_index_->try_enqueue_visit(
                        {WindowId{1ULL, m.act_id.id.local_seq}, m.act_id, rh, m.role,
                         m.receipt_lifetime_ms, m.max_public_release_seq, m.traj_id, m.group_id},
                        zf);
                    ++seeded;
                }
            }
        }
        if (cfg_.world_reset_cursor && c02_world_ && c02_world_->loaded()) {
            c02_world_->reset_cursor();
            c02_world_->set_release_seq_floor(last_rel_seq_, sim_clock_ms_);
        }
        if (!cfg_.fork_from_dir.empty()) {
            organ_hub_->abandon_inherited_waits();
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            for (auto& fd : frontiers_) {
                if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) {
                    fd.status = FrontierStatus::DELAYED;
                    fd.wait_intent_id = IntentId::zero();
                }
            }
        }
    }

    if (active_write_slab_ == V4_NO_SLOT) {
        if (!ensure_write_slab(lifetime_offset_ms_, 1u, active_write_slab_, err)) {
            if (err && err->empty()) *err = "continuum_engine: failed to allocate initial write slab";
            return false;
        }
    }
    if (output_slab_id_ == V4_NO_SLOT) {
        if (!ensure_write_slab(lifetime_offset_ms_, 1u, output_slab_id_, err)) {
            if (err && err->empty()) *err = "continuum_engine: failed to allocate initial output slab";
            return false;
        }
    }

    // Always report effective world split / track count from DevWorld (never raw CLI flag).
    metrics_.effective_world_split = world_split_to_cstr(world_effective_split_of(*world_));
    metrics_.effective_n_tracks = world_effective_tracks_of(*world_);

    // Genuine zero developed state on fresh init: 0 occurrences, 0 frontiers, 0 RDV centers!
    // Only real sensory releases from DevWorld create initial trajectories.
    start_workers();
    initialized_ = true;
    return true;
}

void ContinuumEngine::start_workers() {
    workers_stop_.store(false);
    index_thread_ = std::thread(&ContinuumEngine::index_worker_loop, this);
    learn_thread_ = std::thread(&ContinuumEngine::learn_worker_loop, this);
    ckpt_thread_ = std::thread(&ContinuumEngine::ckpt_worker_loop, this);

    uint32_t n_prep = cfg_.prep_threads;
    if (n_prep == 0u) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_prep = std::min<uint32_t>(8u, std::max<uint32_t>(1u, hw / 3u));
    }
    prep_pool_.num_threads = std::max<uint32_t>(1u, n_prep);
    prep_pool_.stop = false;
    prep_pool_.epoch = 0ULL;
    prep_pool_.workers.clear();
    if (prep_pool_.num_threads > 1u) {
        const uint32_t n_bg = prep_pool_.num_threads - 1u;
        prep_pool_.workers.reserve(n_bg);
        for (uint32_t wi = 0u; wi < n_bg; ++wi) {
            const uint32_t worker_idx = wi + 1u;
            prep_pool_.workers.emplace_back([this, worker_idx]() {
                uint64_t my_epoch = 0ULL;
                while (true) {
                    size_t beg = 0u, end = 0u;
                    const std::function<void(size_t, size_t)>* fn = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(prep_pool_.mu);
                        prep_pool_.cv_start.wait(lk, [&]() {
                            return prep_pool_.stop || prep_pool_.epoch != my_epoch;
                        });
                        if (prep_pool_.stop) return;
                        my_epoch = prep_pool_.epoch;
                        const size_t total = prep_pool_.total_work;
                        const size_t nw = prep_pool_.active_workers;
                        fn = prep_pool_.cur_fn;
                        if (worker_idx < nw && fn && total > 0u) {
                            beg = (total * worker_idx) / nw;
                            end = (total * (worker_idx + 1u)) / nw;
                        }
                    }
                    if (fn && beg < end) (*fn)(beg, end);
                    {
                        std::lock_guard<std::mutex> lk(prep_pool_.mu);
                        if (prep_pool_.remaining > 0u && --prep_pool_.remaining == 0u) {
                            prep_pool_.cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }
}

void ContinuumEngine::stop_workers() {
    workers_stop_.store(true);
    ckpt_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(prep_pool_.mu);
        prep_pool_.stop = true;
    }
    prep_pool_.cv_start.notify_all();
    for (auto& t : prep_pool_.workers) {
        if (t.joinable()) t.join();
    }
    prep_pool_.workers.clear();
    if (index_thread_.joinable()) index_thread_.join();
    if (learn_thread_.joinable()) learn_thread_.join();
    if (ckpt_thread_.joinable()) ckpt_thread_.join();
}

void ContinuumEngine::parallel_for_chunks(size_t total,
                                          const std::function<void(size_t, size_t)>& fn) const {
    if (total == 0u) return;
    if (prep_pool_.workers.empty() || total < 4u) {
        fn(0u, total);
        return;
    }
    const size_t nw = std::min<size_t>(prep_pool_.num_threads, total);
    {
        std::lock_guard<std::mutex> lk(prep_pool_.mu);
        prep_pool_.total_work = total;
        prep_pool_.active_workers = nw;
        prep_pool_.cur_fn = &fn;
        prep_pool_.remaining = prep_pool_.workers.size();
        prep_pool_.epoch += 1ULL;
    }
    prep_pool_.cv_start.notify_all();
    // Main thread executes chunk 0
    const size_t end0 = total / nw;
    if (end0 > 0u) fn(0u, end0);
    {
        std::unique_lock<std::mutex> lk(prep_pool_.mu);
        prep_pool_.cv_done.wait(lk, [&]() { return prep_pool_.remaining == 0u; });
        prep_pool_.cur_fn = nullptr;
    }
}

void ContinuumEngine::index_worker_loop() {
    while (!workers_stop_.load()) {
        const size_t lim = std::max<size_t>(8u, lane_idx_budget_.load(std::memory_order_relaxed));
        size_t n = rdv_index_ ? rdv_index_->process_visit_batch(lim) : 0;
        if (n == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void ContinuumEngine::learn_worker_loop() {
    while (!workers_stop_.load()) {
        const uint64_t now_ms = current_lifetime_ms_.load(std::memory_order_relaxed);
        process_evidence_and_learn_step(now_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void ContinuumEngine::ckpt_worker_loop() {
    while (true) {
        std::shared_ptr<const CheckpointPayload> payload;
        bool force = false;
        {
            std::unique_lock<std::mutex> lk(ckpt_q_mu_);
            ckpt_cv_.wait(lk, [&]() { return ckpt_pending_payload_ != nullptr || workers_stop_.load(); });
            if (!ckpt_pending_payload_ && workers_stop_.load()) break;
            payload = std::move(ckpt_pending_payload_);
            force = ckpt_pending_force_;
            ckpt_pending_force_ = false;
            ckpt_in_flight_ = true;
        }
        std::string err;
        if (payload && !persist_checkpoint_payload(*payload, force, &err) && !err.empty()) {
            std::cerr << "[checkpoint] auto-save skipped: " << err << "\n";
        }
        {
            std::lock_guard<std::mutex> lk(ckpt_q_mu_);
            ckpt_in_flight_ = false;
        }
    }
}

void ContinuumEngine::shutdown() {
    while (!inflight_order_.empty() && backend_) {
        const uint32_t s = inflight_order_.front();
        inflight_order_.pop_front();
        if (inflight_[s].active) {
            backend_->wait_batch_async(inflight_[s].handle, inflight_[s].outs.data(), &inflight_[s].stats, nullptr);
            slab_store_->release_batch_leases(inflight_[s].leases);
            release_inflight_slot_reservations(s);
            inflight_[s].active = false;
        }
    }
    inflight_traj_keys_.clear();
    stop_workers();
    if (microscope_) microscope_->stop();
    if (organ_hub_) organ_hub_->stop_worker();
    if (backend_) {
        backend_->shutdown();
        backend_.reset();
    }
    initialized_ = false;
}

bool ContinuumEngine::ensure_write_slab(uint64_t now_ms, uint32_t need_rows, uint32_t& out_slab_id, std::string* err) {
    SlabHeader sh;
    if (slab_store_->get_slab_header(out_slab_id, sh) && sh.valid_len + need_rows <= cfg_.rows_per_slab) return true;

    uint32_t fresh = slab_store_->allocate_writing_slab(now_ms);
    if (fresh == V4_NO_SLOT) {
        uint32_t rec = slab_store_->reclaim_retired_eligible();
        if (rec > 0) { std::lock_guard<std::mutex> lk(stats_mu_); metrics_.slab_reclaims += rec; }
        fresh = slab_store_->allocate_writing_slab(now_ms);
    }
    if (fresh == V4_NO_SLOT) {
        uint32_t victim = V4_NO_SLOT;
        uint64_t oldest_ms = UINT64_MAX;
        for (uint32_t sid = 0; sid < cfg_.n_slabs; ++sid) {
            if (sid == active_write_slab_ || sid == out_slab_id) continue;
            SlabHeader cand;
            if (!slab_store_->get_slab_header(sid, cand) || cand.lifecycle != SlabLifecycle::PUBLISHED || cand.active_leases > 0) continue;
            bool pinned = false;
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (const auto& fd : frontiers_) {
                    // Only pin slabs held by active/non-PARKED frontiers; PARKED dormant frontiers
                    // preserve logical identity via warm/cold summaries when their slab demotes.
                    if (fd.status != FrontierStatus::PARKED &&
                        fd.head_hint.has_hint() && fd.head_hint.slab_id == sid) {
                        pinned = true;
                        break;
                    }
                }
            }
            if (!pinned && cand.created_ms <= oldest_ms) { oldest_ms = cand.created_ms; victim = sid; }
        }
        // Fallback: if active non-PARKED frontiers touch every slab, pick oldest unleased slab.
        if (victim == V4_NO_SLOT) {
            for (uint32_t sid = 0; sid < cfg_.n_slabs; ++sid) {
                if (sid == active_write_slab_ || sid == out_slab_id) continue;
                SlabHeader cand;
                if (!slab_store_->get_slab_header(sid, cand) || cand.lifecycle != SlabLifecycle::PUBLISHED || cand.active_leases > 0) continue;
                if (cand.created_ms <= oldest_ms) { oldest_ms = cand.created_ms; victim = sid; }
            }
        }
        if (victim != V4_NO_SLOT) {
            // Faithful per-trajectory slab demotion (R03) in bounded 4-step windows
            const SlabRecord* vsr = slab_store_->get_slab(victim);
            if (vsr && vsr->valid_len > 0) {
                std::unordered_map<uint64_t, std::vector<uint32_t>> by_traj;
                for (uint32_t r = 0; r < vsr->valid_len; ++r) {
                    by_traj[hash_logical_id(vsr->meta[r].traj_id.id)].push_back(r);
                }
                constexpr size_t kMaxStepsPerWarmWin = 4u;
                for (const auto& kv : by_traj) {
                    const auto& rows = kv.second;
                    if (rows.empty()) continue;
                    for (size_t base_i = 0; base_i < rows.size(); base_i += kMaxStepsPerWarmWin) {
                        const size_t end_i = std::min<size_t>(rows.size() - 1u, base_i + kMaxStepsPerWarmWin - 1u);
                        const uint32_t r0 = rows[base_i];
                        const uint32_t r1 = rows[end_i];
                        uint64_t win_max_rel = 0;
                        bool any_corr = false;
                        for (size_t k = base_i; k <= end_i; ++k) {
                            const auto& mr = vsr->meta[rows[k]];
                            win_max_rel = std::max(win_max_rel, std::max(mr.public_release_seq, mr.max_public_release_seq));
                            if (mr.is_correction) any_corr = true;
                        }
                        WarmWindowEntry w{};
                        slab_store_->id_alloc().alloc_typed(w.window_id);
                        w.start_act_id = vsr->act_ids[r0];
                        w.end_act_id = vsr->act_ids[r1];
                        w.geom_key = vsr->meta[r0].geom_key;
                        w.role = vsr->meta[r1].role;
                        w.rclass = any_corr
                                       ? RetentionClass::RARE_CONTRADICTORY
                                       : ((w.role == OccRole::OBSERVED_REPORT) ? RetentionClass::ORDINARY_OBSERVED
                                                                               : RetentionClass::ENDOGENOUS);
                        w.start_time_ms = vsr->meta[r0].receipt_lifetime_ms;
                        w.end_time_ms = vsr->meta[r1].receipt_lifetime_ms;
                        w.max_public_release_seq = win_max_rel;
                        w.z_start_fp16.assign(vsr->z_fp16.begin() + static_cast<ptrdiff_t>(r0 * V4_DIM),
                                              vsr->z_fp16.begin() + static_cast<ptrdiff_t>((r0 + 1u) * V4_DIM));
                        w.z_end_fp16.assign(vsr->z_fp16.begin() + static_cast<ptrdiff_t>(r1 * V4_DIM),
                                            vsr->z_fp16.begin() + static_cast<ptrdiff_t>((r1 + 1u) * V4_DIM));
                        for (size_t k = base_i + 1u; k < end_i && (w.interior_f32.size() / V4_DIM) < V4_INTERIOR_SAMPLES; ++k) {
                            const uint16_t* isrc = vsr->z_fp16.data() + static_cast<size_t>(rows[k]) * V4_DIM;
                            for (uint32_t d = 0; d < V4_DIM; ++d) w.interior_f32.push_back(v4_f16_to_f32(isrc[d]));
                        }
                        slab_store_->store_warm_window(w, &geom_);
                    }
                }
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.slab_demotions += 1ULL;
            }
            slab_store_->request_retire(victim, now_ms);
            if (slab_store_->try_reclaim(victim)) {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (auto& fd : frontiers_) {
                    if (fd.head_hint.has_hint() && fd.head_hint.slab_id == victim) {
                        fd.head_hint.flags = 0u;
                        fd.head_hint.slab_id = V4_NO_SLOT;
                        fd.status = FrontierStatus::PARKED;
                    }
                }
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.slab_reclaims += 1ULL;
            }
            fresh = slab_store_->allocate_writing_slab(now_ms);
        }
    }
    if (fresh == V4_NO_SLOT) { if (err) *err = "continuum_engine: no free slab available"; return false; }
    slab_store_->publish_slab(fresh, now_ms);
    // AUD-V4-026: Push empty header immediately so GPU d_slab_gen_[fresh] matches new generation
    SlabHeader nh{};
    if (slab_store_->get_slab_header(fresh, nh)) {
        std::lock_guard<std::mutex> ulk(backend_upload_mu_);
        (void)backend_->upload_slab_meta_and_rows(fresh, nh.gen, 0u, 0u, 0u, nullptr, nullptr, err);
    }
    out_slab_id = fresh;
    slab_synced_len_[fresh] = 0u;
    return true;
}

bool ContinuumEngine::sync_slab_delta_to_backend(uint32_t slab_id, std::string* err) {
    const SlabRecord* sr = slab_store_->get_slab(slab_id);
    if (!sr || sr->valid_len == 0) return true;
    const uint32_t prev = slab_synced_len_[slab_id];
    if (sr->valid_len <= prev) return true;
    const uint32_t delta = sr->valid_len - prev;
    std::lock_guard<std::mutex> ulk(backend_upload_mu_);
    bool ok = backend_->upload_slab_meta_and_rows(
        slab_id, sr->gen, sr->valid_len, prev, delta,
        sr->act_ids.data() + prev,
        sr->z_fp16.data() + static_cast<size_t>(prev) * V4_DIM, err);
    if (ok) slab_synced_len_[slab_id] = sr->valid_len;
    return ok;
}

void ContinuumEngine::maybe_revive_dormant(uint64_t lifetime_ms,
                                           const ObservationPacket& obs,
                                           ActId trig_act,
                                           const PhysHint& trig_hint) {
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::RECALL_REVIVAL))) return;
    std::lock_guard<std::mutex> flk(frontiers_mu_);
    uint32_t active_np = 0;
    for (const auto& fd : frontiers_) if (fd.status != FrontierStatus::PARKED) ++active_np;
    if (active_np >= cfg_.max_frontiers) return;
    auto try_revive_from = [&](const FrontierDesc& fd) -> bool {
        if (fd.status != FrontierStatus::PARKED) return false;
        if (lifetime_ms < fd.last_step_ms + 250ULL) return false;  // AUD-V4-014.3 cooldown
        float pz[V4_DIM];
        bool have_pz = (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, pz) == ResolveStatus::EXACT);
        if (!have_pz) {
            auto own = traj_hist_->walk_own(fd.traj_id, 1);
            if (!own.empty()) { std::memcpy(pz, own[0].z_256, sizeof(pz)); have_pz = true; }
        }
        if (!have_pz) return false;
        if (v4_vec_dot(pz, obs.z_256, V4_DIM) >= 0.85f) {
            // NEVER overwrite parked frontier or mutate historical parent — store trig_act on child!
            FrontierDesc child{};
            if (!slab_store_->id_alloc().alloc_typed(child.traj_id)) return true;
            if (fd.head_hint.has_hint()) {
                child.head_act_id = fd.head_act_id;
                child.head_hint = fd.head_hint;
                child.prev_act_id = trig_act;
            } else {
                child.head_act_id = trig_act;
                child.head_hint = trig_hint;
                child.prev_act_id = fd.head_act_id;
            }
            child.group_id = obs.group_id;
            child.track_hint = obs.track_hint;
            child.scope_id = fd.scope_id;
            child.scope_kind = fd.scope_kind;
            child.time_domain_id = fd.time_domain_id;
            child.head_release_seq = fd.head_release_seq;
            child.branch_local_steps = std::min<uint32_t>(4u, fd.branch_local_steps / 2u + fd.wake_count);
            child.due_lifetime_ms = lifetime_ms;
            child.status = FrontierStatus::READY;
            child.last_role = OccRole::RECALLED;
            traj_hist_->register_branch(child.traj_id, fd.traj_id, fd.head_act_id, fd.head_hint, lifetime_ms);
            if (obs.source_time_ms > fd.head_source_time_ms) {
                TrajStep pstep{};
                pstep.act_id = fd.head_act_id; pstep.hint = fd.head_hint; pstep.group_id = fd.group_id;
                pstep.role = fd.last_role; pstep.member_role = MemberRole::ENTITY;
                pstep.source_time_ms = fd.head_source_time_ms; pstep.receipt_ms = lifetime_ms;
                pstep.public_release_seq = fd.head_release_seq; pstep.track_hint = fd.track_hint;
                std::memcpy(pstep.z_256, pz, sizeof(pstep.z_256));
                TrajStep cstep{};
                cstep.act_id = trig_act; cstep.hint = trig_hint; cstep.group_id = obs.group_id;
                cstep.role = obs.role; cstep.member_role = static_cast<MemberRole>(obs.member_role);
                cstep.depicted_hint = obs.depicted_hint; cstep.source_time_ms = obs.source_time_ms;
                cstep.receipt_ms = lifetime_ms; cstep.public_release_seq = obs.public_release_seq;
                cstep.track_hint = obs.track_hint;
                std::memcpy(cstep.z_256, obs.z_256, sizeof(cstep.z_256));
                traj_hist_->append_step(child.traj_id, pstep);
                traj_hist_->append_step(child.traj_id, cstep);
            }
            frontiers_.push_back(child);
            if (child.traj_id.valid()) frontier_idx_by_traj_[hash_logical_id(child.traj_id.id)] = frontiers_.size() - 1u;
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.dormant_revivals += 1ULL;
            return true;
        }
        return false;
    };
    for (const auto& fd : dormant_frontiers_) {
        if (try_revive_from(fd)) return;
    }
    for (size_t i = 0; i < frontiers_.size(); ++i) {
        if (try_revive_from(frontiers_[i])) return;
    }
}

void ContinuumEngine::maybe_revive_dormant_endogenous(uint64_t lifetime_ms, const RetroRevivalResult& rev) {
    if (!rev.revived || !significance_field_ || !significance_field_->enabled()) return;
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::RECALL_REVIVAL))) return;
    const uint32_t rev_budget = std::max<uint32_t>(1u, std::min<uint32_t>(4u, lane_revive_budget_.load(std::memory_order_relaxed)));
    std::lock_guard<std::mutex> flk(frontiers_mu_);
    uint32_t active_np = 0;
    for (const auto& fd : frontiers_) if (fd.status != FrontierStatus::PARKED) ++active_np;
    if (active_np >= cfg_.max_frontiers) return;

    int best_idx = -1;
    bool best_in_dormant = false;
    float best_sim = 0.42f;
    float best_pz[V4_DIM]{};
    auto eval_cand = [&](const FrontierDesc& fd, size_t idx, bool is_dormant) {
        if (fd.status != FrontierStatus::PARKED) return;
        if (lifetime_ms < fd.last_step_ms + 250ULL) return;
        const uint32_t ftd = (fd.time_domain_id == 0u) ? 1u : fd.time_domain_id;
        if (ftd != rev.time_domain_id ||
            SignificanceField::scope_bucket_of(fd.scope_kind) != rev.scope_bucket) {
            return;
        }
        float pz[V4_DIM];
        bool have_pz = (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, pz) == ResolveStatus::EXACT);
        if (!have_pz) {
            auto own = traj_hist_->walk_own(fd.traj_id, 1);
            if (!own.empty()) { std::memcpy(pz, own[0].z_256, sizeof(pz)); have_pz = true; }
        }
        if (!have_pz) return;
        const float csim = significance_field_->centered_cosine(pz, rev.revived_z, fd.time_domain_id, fd.scope_kind);
        if (csim > best_sim) {
            best_sim = csim;
            best_idx = static_cast<int>(idx);
            best_in_dormant = is_dormant;
            std::memcpy(best_pz, pz, sizeof(best_pz));
        }
    };
    for (size_t i = 0; i < dormant_frontiers_.size(); ++i) eval_cand(dormant_frontiers_[i], i, true);
    for (size_t i = 0; i < frontiers_.size(); ++i) eval_cand(frontiers_[i], i, false);
    if (best_idx < 0 || rev_budget == 0u) return;

    const FrontierDesc fd_copy = best_in_dormant
                                     ? dormant_frontiers_[static_cast<size_t>(best_idx)]
                                     : frontiers_[static_cast<size_t>(best_idx)];
    const FrontierDesc& fd = fd_copy;
    FrontierDesc child{};
    if (!slab_store_->id_alloc().alloc_typed(child.traj_id)) return;
    child.head_act_id = fd.head_act_id;
    child.head_hint = fd.head_hint;
    child.prev_act_id = fd.prev_act_id;
    child.group_id = fd.group_id;
    child.track_hint = fd.track_hint;
    child.scope_id = fd.scope_id;
    child.scope_kind = fd.scope_kind;
    child.time_domain_id = fd.time_domain_id;
    child.head_release_seq = fd.head_release_seq;
    child.head_source_time_ms = fd.head_source_time_ms;
    child.branch_local_steps = std::min<uint32_t>(4u, fd.branch_local_steps / 2u + fd.wake_count);
    child.due_lifetime_ms = lifetime_ms;
    child.status = FrontierStatus::READY;
    child.last_role = OccRole::RECALLED;
    const uint64_t parked_head_seq = fd.head_release_seq;
    traj_hist_->register_branch(child.traj_id, fd.traj_id, fd.head_act_id, fd.head_hint, lifetime_ms);
    record_revival_prov(child.traj_id,
                        RevivalProv{2u, rev.from_deep_reservoir, parked_head_seq, best_sim, rev.revived_cue_release_seq});
    frontiers_.push_back(child);
    if (child.traj_id.valid()) frontier_idx_by_traj_[hash_logical_id(child.traj_id.id)] = frontiers_.size() - 1u;
    std::lock_guard<std::mutex> slk(stats_mu_);
    metrics_.dormant_revivals += 1ULL;
    metrics_.cmod_endo_dormant_revivals += 1ULL;
}

void ContinuumEngine::ingest_world_packets(uint64_t lifetime_ms, std::string* err) {
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::INGRESS))) return;
    if (c02_world_ && c02_world_->loaded()) {
        const bool in_sil = c02_world_->in_silence_window(sim_clock_ms_) ||
                            (cfg_.c08_self_dev &&
                             ((last_real_obs_sim_ms_ > 0ULL && sim_clock_ms_ > last_real_obs_sim_ms_ + 4000ULL) ||
                              (last_real_obs_lifetime_ms_ > 0ULL && lifetime_ms > last_real_obs_lifetime_ms_ + 4000ULL)));
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.in_silence = in_sil;
            metrics_.sim_ms = sim_clock_ms_;
        }
        auto c02_pkts = c02_world_->step_until(sim_clock_ms_);
        if (c02_pkts.empty()) {
            std::vector<ObservationPacket> empty_pkts;
            step_s4_organs_and_initiative(lifetime_ms, empty_pkts);
            return;
        }
        if (!ensure_write_slab(lifetime_ms, static_cast<uint32_t>(c02_pkts.size()), active_write_slab_, err)) return;
        for (const auto& cp : c02_pkts) {
            if (in_sil) { std::lock_guard<std::mutex> lk(stats_mu_); metrics_.silence_obs_ingested += 1ULL; }

            OccurrenceMeta om{};
            if (!slab_store_->id_alloc().alloc_typed(om.act_id)) continue;
            if (cp.has_scope) (void)ingest_scope(cp.scope);
            if (cp.has_relation) {
                RelationRecord rel = cp.relation;
                rel.anchor_act_id = om.act_id;
                for (uint32_t pi = 0; pi < rel.participant_count && pi < V4_REL_PARTICIPANTS_MAX; ++pi) {
                    if (rel.participants[pi].target.kind == RefKind::ACT &&
                        rel.participants[pi].target.id == cp.act_id.id) {
                        rel.participants[pi].target.id = om.act_id.id;
                    }
                }
                (void)ingest_relation(rel);
            }
            if (cp.has_revision) {
                EpistemicRevision rev = cp.revision;
                rev.evidence_act_id = om.act_id;
                if (rev.target_ref.kind == RefKind::ACT && rev.target_ref.id == cp.act_id.id) {
                    rev.target_ref.id = om.act_id.id;
                }
                (void)ingest_revision(rev);
                // Note: significance_field_->observe_epistemic_event() is intentionally deferred
                // until strictly AFTER observe_transition() below so MetaLawRouter evaluates its
                // pre-outcome candidates against cp.z256 with zero prior mutation from cp.z256.
            }
            om.geom_key = cp.geom_key;
            om.group_id = cp.group_id;
            om.role = cp.role;
            om.member_role = static_cast<uint8_t>(cp.member_role);
            om.track_hint = cp.track_hint;
            om.source_id_hash = cp.source_id_hash;
            om.source_time_ms = cp.sim_time_ms;
            om.receipt_lifetime_ms = lifetime_ms;
            om.public_release_seq = cp.public_release_seq;
            om.max_public_release_seq = cp.public_release_seq;
            om.scope_id = cp.has_scope ? cp.scope.scope_id : ScopeId{};
            om.rep_time = cp.rep_time;
            om.rep_time.receipt_lifetime_ms = lifetime_ms;
            om.rep_time.public_release_seq = cp.public_release_seq;

            PhysHint h{};
            if (!slab_store_->append_occurrence(active_write_slab_, om, cp.z256, h, err)) {
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.nonfinite_rejects += 1ULL;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.observed_ingested += 1ULL;
            }
            last_rel_seq_ = std::max(last_rel_seq_, cp.public_release_seq);
            on_native_acq_observe(om, cp.z256, lifetime_ms);

            // Feed evidence matcher as ObservationPacket (for prospective settlement)
            ObservationPacket compat_obs{};
            compat_obs.public_release_seq = cp.public_release_seq;
            compat_obs.world_epoch = 1ULL;
            compat_obs.source_id_hash = cp.source_id_hash;
            compat_obs.geom_key = cp.geom_key;
            compat_obs.source_time_ms = cp.sim_time_ms;
            compat_obs.receipt_lifetime_ms = lifetime_ms;
            compat_obs.time_domain = TimeDomain::SIM_MS;
            compat_obs.role = cp.role;
            compat_obs.group_id = cp.group_id;
            compat_obs.track_hint = cp.track_hint;
            compat_obs.member_role = static_cast<uint8_t>(cp.member_role);
            compat_obs.is_correction = cp.has_revision ? 1u : 0u;
            std::memcpy(compat_obs.z_256, cp.z256, sizeof(compat_obs.z_256));
            const uint64_t ctx_sig = compute_ctx_sig(cp.z256, nullptr, cp.role,
                                                     static_cast<uint8_t>(cp.member_role), 0u);
            {
                std::lock_guard<std::mutex> qlk(obs_q_mu_);
                obs_evidence_q_.push_back(PendingObsItem{compat_obs, om.act_id, h, ctx_sig});
            }

            // Record temporal transition sample with live Gen-2 F2 features for native learning!
            if (cp.track_hint != 0ULL) {
                auto it_prev = last_track_obs_.find(cp.track_hint);
                if (it_prev != last_track_obs_.end()) {
                    const TrackObsSnap& prev_snap = it_prev->second;
                    if (activity_silent_ && activity_silent_->enabled()) {
                        const uint8_t sk = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                        // R1: pass BOTH prev_snap and current scope/time_domain so mixed-bank
                        // transitions on the same track are conservatively declined!
                        (void)activity_silent_->observe_transition(
                            prev_snap.z_256, cp.z256,
                            prev_snap.time_domain_id, prev_snap.scope_kind,
                            cp.rep_time.time_domain_id, sk,
                            lifetime_ms, cp.public_release_seq);
                    }
                    if (significance_field_ && significance_field_->enabled()) {
                        const uint8_t sk = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                        float rev_sign = 0.0f;
                        if (cp.has_revision) {
                            rev_sign = (cp.revision.kind == RevisionKind::CORROBORATE) ? 1.0f : -1.0f;
                        }
                        (void)significance_field_->observe_transition(
                            prev_snap.z_256, cp.z256,
                            prev_snap.time_domain_id, prev_snap.scope_kind,
                            cp.rep_time.time_domain_id, sk,
                            cp.has_revision, rev_sign,
                            lifetime_ms, cp.public_release_seq);
                    }
                    StoredSample ss{};
                    if (prev_snap.has_recipe && prev_snap.recipe.max_public_release_seq <= cp.public_release_seq) {
                        ss.recipe = prev_snap.recipe;
                    }
                    ss.recipe.anchor_act_id = prev_snap.act_id;
                    ss.recipe.group_id = prev_snap.group_id;
                    ss.recipe.geom_key = cp.geom_key;
                    ss.recipe.regime_key = prev_snap.regime_key;
                    ss.recipe.lifetime_ms = prev_snap.source_time_ms;
                    ss.recipe.max_public_release_seq = std::max(ss.recipe.max_public_release_seq, prev_snap.release_seq);
                    ss.recipe.effective_credit = 0.5f;
                    ss.recipe.independent_group_key = static_cast<uint32_t>(hash_logical_id(cp.group_id.id));
                    ss.target_release_seq = cp.public_release_seq;
                    ss.sample_time_ms = lifetime_ms;
                    ss.anchor_role = OccRole::OBSERVED_REPORT;
                    std::memcpy(ss.anchor_z, prev_snap.z_256, sizeof(ss.anchor_z));
                    std::memcpy(ss.target_y, cp.z256, sizeof(ss.target_y));
                    std::memcpy(ss.base_f1, prev_snap.base_f1, sizeof(ss.base_f1));
                    ss.has_f1 = 1u;
                    {
                        std::lock_guard<std::mutex> slk(sample_store_mu_);
                        sample_store_->add_sample(ss);
                    }
                }
            }
            // Post-outcome epistemic concern deposition (strictly AFTER prospective observe_transition!)
            last_c02_item_idx_ = cp.item_idx;
            std::memcpy(last_c02_z256_, cp.z256, sizeof(last_c02_z256_));
            has_last_c02_z_ = true;
            if (cp.has_revision && significance_field_ && significance_field_->enabled()) {
                const uint8_t sk = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                const float cred_sig = (cp.revision.kind == RevisionKind::CORROBORATE) ? 1.0f : -1.0f;
                significance_field_->observe_epistemic_event(
                    cp.z256, cp.z256,
                    cp.rep_time.time_domain_id, sk,
                    0.85f, cred_sig,
                    lifetime_ms, cp.public_release_seq);
            }

            TrajId obs_traj;
            for (auto& fd : frontiers_) {
                if (fd.status != FrontierStatus::WAITING_FOR_ORGAN &&
                    fd.track_hint != 0 && cp.track_hint != 0 &&
                    fd.track_hint == cp.track_hint) {
                    obs_traj = fd.traj_id;
                    fd.prev_act_id = fd.head_act_id;
                    fd.head_act_id = om.act_id;
                    fd.head_hint = h;
                    fd.group_id = cp.group_id;
                    fd.scope_id = om.scope_id;
                    fd.scope_kind = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                    fd.time_domain_id = cp.rep_time.time_domain_id;
                    fd.head_source_time_ms = cp.sim_time_ms;
                    fd.head_release_seq = cp.public_release_seq;
                    fd.due_lifetime_ms = lifetime_ms;
                    fd.status = FrontierStatus::READY;
                    fd.last_role = cp.role;
                    break;
                }
            }
            if (!obs_traj.valid() && frontiers_.size() < cfg_.max_frontiers) {
                slab_store_->id_alloc().alloc_typed(obs_traj);
                FrontierDesc fd{};
                fd.traj_id = obs_traj; fd.head_act_id = om.act_id; fd.head_hint = h;
                fd.group_id = cp.group_id; fd.track_hint = cp.track_hint;
                fd.scope_id = om.scope_id;
                fd.scope_kind = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                fd.time_domain_id = cp.rep_time.time_domain_id;
                fd.head_source_time_ms = cp.sim_time_ms; fd.head_release_seq = cp.public_release_seq;
                fd.due_lifetime_ms = lifetime_ms; fd.status = FrontierStatus::READY;
                fd.last_role = OccRole::OBSERVED_REPORT;
                frontiers_.push_back(fd);
                traj_hist_->register_branch(obs_traj, TrajId::zero(), om.act_id, h, lifetime_ms);
            }
            if (obs_traj.valid()) {
                TrajStep ts{};
                ts.act_id = om.act_id; ts.hint = h; ts.group_id = cp.group_id;
                ts.role = cp.role; ts.member_role = cp.member_role;
                ts.source_time_ms = cp.sim_time_ms; ts.receipt_ms = lifetime_ms;
                ts.public_release_seq = cp.public_release_seq;
                ts.track_hint = cp.track_hint;
                ts.scope_id = om.scope_id;
                ts.time_domain_id = cp.rep_time.time_domain_id;
                ts.scope_kind = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                std::memcpy(ts.z_256, cp.z256, sizeof(ts.z_256));
                traj_hist_->append_step(obs_traj, ts);
            }
            if (cp.track_hint != 0ULL) {
                TrackObsSnap cur{};
                cur.act_id = om.act_id;
                cur.group_id = cp.group_id;
                cur.source_time_ms = cp.sim_time_ms;
                cur.release_seq = cp.public_release_seq;
                cur.regime_key = cp.has_scope ? static_cast<uint64_t>(cp.scope.kind) : 0ULL;
                cur.time_domain_id = cp.rep_time.time_domain_id;
                cur.scope_kind = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                std::memcpy(cur.z_256, cp.z256, sizeof(cur.z_256));
                if (obs_traj.valid() && ctx_builder_) {
                    MultiRouteInput mr{};
                    mr.frontier.traj_id = obs_traj;
                    mr.frontier.head_act_id = om.act_id;
                    mr.frontier.head_hint = h;
                    mr.frontier.group_id = cp.group_id;
                    mr.frontier.track_hint = cp.track_hint;
                    mr.frontier.scope_id = om.scope_id;
                    mr.frontier.scope_kind = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                    mr.frontier.time_domain_id = cp.rep_time.time_domain_id;
                    mr.frontier_scope_id = om.scope_id;
                    mr.frontier_time_domain_id = cp.rep_time.time_domain_id;
                    std::memcpy(mr.z_head, cp.z256, sizeof(mr.z_head));
                    mr.head_time_ms = cp.sim_time_ms;
                    mr.head_release_seq = cp.public_release_seq;
                    mr.now_ms = lifetime_ms;
                    mr.ctx_sig_hash = ctx_sig;
                    mr.regime_key = cur.regime_key;
                    mr.horizon_ms = static_cast<float>(std::max<uint32_t>(50u, cfg_.world_step_ms));
                    mr.horizon_known = 1u;
                    mr.mod = mod_ctrl_->snapshot();
                    mr.geom_ptr = &geom_;
                    mr.scope_view = scope_store_ ? scope_store_->snapshot() : nullptr;
                    mr.rel_view = relation_store_ ? relation_store_->snapshot() : nullptr;
                    mr.interp_view = revision_store_ ? revision_store_->snapshot() : nullptr;
                    mr.evid_view = matcher_ ? matcher_->evidence_view() : nullptr;
                    const auto cbo = ctx_builder_->build_multi_route(mr, *traj_hist_, *grp_hist_, *slab_store_,
                                                                     *assoc_store_, *a3_store_, *disp_store_);
                    cur.has_recipe = true;
                    cur.recipe = cbo.recipe;
                    if (cbo.has_f1_base) {
                        std::memcpy(cur.base_f1, cbo.f1_base, sizeof(cur.base_f1));
                    } else {
                        float dummy_vecs[V4_F1_SLOTS][V4_DIM]{};
                        v4_compute_f1_base(dummy_vecs, cbo.item.slots, geom_.proj32_mat,
                                           geom_.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                                           mr.mod, mr.horizon_ms, true, cur.base_f1,
                                           cbo.item.rel_summary, cbo.item.route_density,
                                           cbo.item.horizon_domain_compat, cbo.item.frontier_scope_kind,
                                           cbo.item.horizon_log_dt, cbo.item.horizon_fine_dt);
                    }
                }
                last_track_obs_[cp.track_hint] = cur;
            }
            if (cfg_.observer_enabled && microscope_ && microscope_->should_sample_role(om.role, lifetime_ms)) {
                MicroscopeCaptureV2 cap;
                cap.lifetime_ms = lifetime_ms;
                cap.in_silence = in_sil;
                cap.act_id = om.act_id;
                cap.traj_id = obs_traj;
                cap.group_id = cp.group_id;
                cap.role = om.role;
                cap.member_role = cp.member_role;
                cap.track_hint = cp.track_hint;
                cap.geom_key = cp.geom_key;
                cap.scope_id = om.scope_id;
                cap.scope_kind = cp.has_scope ? static_cast<uint8_t>(cp.scope.kind) : 0u;
                cap.rep_time = om.rep_time;
                cap.origin_kind = cp.has_revision ? "external_revision" : "external_obs";
                if (cp.has_relation) cap.linked_rel_id = cp.relation.rel_id;
                cap.source_time_ms = cp.sim_time_ms;
                cap.source_time_known = true;
                cap.source_id_hash = cp.source_id_hash;
                cap.source_id_hash_known = (cp.source_id_hash != 0ULL);
                cap.max_public_release_seq = cp.public_release_seq;
                cap.has_primary_z = true;
                std::memcpy(cap.primary_z, cp.z256, sizeof(cap.primary_z));
                const auto ms_ev_view = matcher_ ? matcher_->evidence_view() : nullptr;
                const auto ms_iv_view = revision_store_ ? revision_store_->snapshot() : nullptr;
                (void)microscope_->try_capture(cap, ms_ev_view.get(), ms_iv_view.get());
            }

            // Campaign 03 H0: reconnect severed DevWorldC02 ingress to GroupHistory, RendezvousIndex,
            // A1 priming, A3 nomination, and dormant frontier revival (matching original DevWorld ingress).
            if (cfg_.c03_reconnect_ingress) {
                GroupMemberEntry gm{};
                gm.act_id = om.act_id;
                gm.hint = h;
                gm.member_role = cp.member_role;
                gm.depicted_hint = (cp.has_scope && cp.scope.kind == ScopeKind::DEPICTED_MEDIA) ? 1u : 0u;
                gm.track_hint = cp.track_hint;
                gm.source_time_ms = cp.sim_time_ms;
                gm.public_release_seq = cp.public_release_seq;
                std::memcpy(gm.z_256, cp.z256, sizeof(gm.z_256));
                grp_hist_->add_member(cp.group_id, gm);

                if (rdv_index_->enabled()) {
                    rdv_index_->try_enqueue_visit(
                        {WindowId{1ULL, om.act_id.id.local_seq}, om.act_id, h, cp.role,
                         lifetime_ms, cp.public_release_seq, obs_traj, cp.group_id},
                        cp.z256);
                }
                if (assoc_store_->config().enable_a1) {
                    A1PrimeKey pk{WindowId{1ULL, om.act_id.id.local_seq}, cp.role, {0, 0, 0}, 1u};
                    assoc_store_->pulse_a1(pk, om.act_id, h, lifetime_ms, om.act_id.id, cp.public_release_seq);
                }
                if (cfg_.enable_a3) {
                    a3_store_->nominate(ctx_sig, 1u, WindowId{1ULL, om.act_id.id.local_seq},
                                        om.act_id, h, cp.role, cp.group_id.id.local_seq,
                                        lifetime_ms, cp.public_release_seq);
                }
                maybe_revive_dormant(lifetime_ms, compat_obs, om.act_id, h);
            }
        }
        (void)sync_slab_delta_to_backend(active_write_slab_, err);
        std::vector<ObservationPacket> empty_pkts;
        step_s4_organs_and_initiative(lifetime_ms, empty_pkts);
        return;
    }
    const bool in_sil = world_->in_silence_window(sim_clock_ms_);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.in_silence = in_sil;
    }

    // AUD-V4-017: advance DevWorld using smooth active sim_clock_ms_ (not post-downtime lifetime_ms jump)
    if (sim_clock_ms_ >= last_world_sim_ms_ + cfg_.world_step_ms || last_world_sim_ms_ == 0) {
        std::vector<ObservationPacket> new_pkts;
        world_->advance_to(sim_clock_ms_, lifetime_ms, new_pkts);
        last_world_sim_ms_ = sim_clock_ms_;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.sim_ms = world_->current_sim_ms();
        }
        for (auto& np : new_pkts) pending_world_pkts_.push_back(std::move(np));
        std::stable_sort(pending_world_pkts_.begin(), pending_world_pkts_.end(),
                         [](const ObservationPacket& a, const ObservationPacket& b) {
                             if (a.source_time_ms != b.source_time_ms) return a.source_time_ms < b.source_time_ms;
                             return a.public_release_seq < b.public_release_seq;
                         });
    }

    std::vector<ObservationPacket> pkts;
    if (!in_sil && !pending_world_pkts_.empty()) {
        std::vector<ObservationPacket> rem;
        for (auto& qp : pending_world_pkts_) {
            if (qp.source_time_ms <= sim_clock_ms_) pkts.push_back(std::move(qp));
            else rem.push_back(std::move(qp));
        }
        pending_world_pkts_ = std::move(rem);
    }

    if (pkts.empty()) {
        step_s4_organs_and_initiative(lifetime_ms, pkts);
        return;
    }
    if (!ensure_write_slab(lifetime_ms, static_cast<uint32_t>(pkts.size()), active_write_slab_, err)) return;

    for (const auto& p : pkts) {
        if (in_sil) { std::lock_guard<std::mutex> lk(stats_mu_); metrics_.silence_obs_ingested += 1ULL; }
        OccurrenceMeta om{};
        if (!slab_store_->id_alloc().alloc_typed(om.act_id)) continue;
        om.geom_key = p.geom_key;
        om.group_id = p.group_id;
        om.role = p.role;
        om.member_role = p.member_role;
        om.depicted_hint = p.depicted_hint;
        om.is_correction = p.is_correction;
        om.track_hint = p.track_hint;
        om.reported_confidence = p.reported_confidence;
        om.time_domain = p.time_domain;
        om.source_time_ms = p.source_time_ms;
        om.receipt_lifetime_ms = p.receipt_lifetime_ms;
        om.public_release_seq = p.public_release_seq;
        om.max_public_release_seq = p.public_release_seq;
        om.source_id_hash = p.source_id_hash;

        PhysHint h{};
        if (!slab_store_->append_occurrence(active_write_slab_, om, p.z_256, h, err)) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.nonfinite_rejects += 1ULL;
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.observed_ingested += 1ULL;
        }
        last_rel_seq_ = std::max(last_rel_seq_, p.public_release_seq);
        resolve_pending_s4_outcomes(lifetime_ms, p, om.act_id);

        // Update GroupHistoryIndex & TrajectoryHistoryTable
        GroupMemberEntry gm;
        gm.act_id = om.act_id; gm.hint = h;
        gm.member_role = static_cast<MemberRole>(p.member_role);
        gm.depicted_hint = p.depicted_hint; gm.track_hint = p.track_hint;
        gm.source_time_ms = p.source_time_ms; gm.public_release_seq = p.public_release_seq;
        std::memcpy(gm.z_256, p.z_256, sizeof(gm.z_256));
        grp_hist_->add_member(p.group_id, gm);

        // Finding #2: Per-track contextual specialist identity strictly from public CONTEXT packets.
        if (p.member_role == static_cast<uint8_t>(MemberRole::CONTEXT)) {
            const uint64_t rk = coarse_context_regime_hash(p.z_256);
            bind_regime_key(p.track_hint, TrajId::zero(), rk);
            if (p.track_hint != 0ULL) {
                auto it_obs = last_track_obs_.find(p.track_hint);
                if (it_obs != last_track_obs_.end() && it_obs->second.group_id == p.group_id) {
                    it_obs->second.regime_key = rk;
                }
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (const auto& fd : frontiers_) {
                    if (fd.status != FrontierStatus::PARKED &&
                        fd.last_role == OccRole::OBSERVED_REPORT &&
                        fd.track_hint == p.track_hint &&
                        fd.traj_id.valid()) {
                        bind_regime_key(p.track_hint, fd.traj_id, rk);
                    }
                }
            }
        }

        // AUD-V4-023R: Continuous sensory assimilation (advance matching OBSERVED_REPORT tracker,
        // or root new sensory TrajId; exclude PARKED from active cap, keep bounded dormant pool <= 256)
        TrajId obs_traj;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            bool advanced_tracker = false;
            if ((p.member_role == static_cast<uint8_t>(MemberRole::ENTITY) ||
                 p.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT)) &&
                p.track_hint != 0ULL) {
                for (auto& fd : frontiers_) {
                    if (fd.status != FrontierStatus::PARKED &&
                        fd.status != FrontierStatus::WAITING_FOR_ORGAN &&
                        fd.last_role == OccRole::OBSERVED_REPORT &&
                        fd.track_hint == p.track_hint) {
                        obs_traj = fd.traj_id;
                        fd.prev_act_id = fd.head_act_id;
                        fd.head_act_id = om.act_id;
                        fd.head_hint = h;
                        fd.group_id = p.group_id;
                        fd.head_source_time_ms = p.source_time_ms;
                        fd.head_release_seq = p.public_release_seq;
                        fd.due_lifetime_ms = lifetime_ms;
                        fd.status = FrontierStatus::READY;
                        advanced_tracker = true;
                        break;
                    }
                }
            }
            if (!advanced_tracker) {
                uint32_t active_np = 0, parked_cnt = 0;
                int evict_idx = -1;
                uint64_t oldest_ms = UINT64_MAX;
                for (size_t fi = 0; fi < frontiers_.size(); ++fi) {
                    const auto& f = frontiers_[fi];
                    if (f.status == FrontierStatus::PARKED) { ++parked_cnt; continue; }
                    ++active_np;
                    if (f.status != FrontierStatus::WAITING_FOR_ORGAN &&
                        f.last_role == OccRole::IMAGINED &&
                        f.last_step_ms <= oldest_ms) {
                        oldest_ms = f.last_step_ms;
                        evict_idx = static_cast<int>(fi);
                    }
                }
                if (active_np >= cfg_.max_frontiers && evict_idx >= 0) {
                    frontiers_[static_cast<size_t>(evict_idx)].status = FrontierStatus::PARKED;
                    ++parked_cnt;
                    --active_np;
                }
                if (active_np < cfg_.max_frontiers) {
                    slab_store_->id_alloc().alloc_typed(obs_traj);
                    FrontierDesc fd{};
                    fd.traj_id = obs_traj; fd.head_act_id = om.act_id; fd.head_hint = h;
                    fd.group_id = p.group_id; fd.track_hint = p.track_hint;
                    fd.head_source_time_ms = p.source_time_ms; fd.head_release_seq = p.public_release_seq;
                    fd.due_lifetime_ms = lifetime_ms; fd.status = FrontierStatus::READY;
                    fd.last_role = OccRole::OBSERVED_REPORT;
                    frontiers_.push_back(fd);
                    traj_hist_->register_branch(obs_traj, TrajId::zero(), om.act_id, h, lifetime_ms);
                }
                if (parked_cnt > 256u) {
                    for (auto it = frontiers_.begin(); it != frontiers_.end() && parked_cnt > 256u; ) {
                        if (it->status == FrontierStatus::PARKED) { it = frontiers_.erase(it); --parked_cnt; }
                        else ++it;
                    }
                }
            }
        }
        if (obs_traj.valid()) {
            TrajStep ts;
            ts.act_id = om.act_id; ts.hint = h; ts.group_id = p.group_id;
            ts.role = p.role; ts.member_role = static_cast<MemberRole>(p.member_role);
            ts.depicted_hint = p.depicted_hint; ts.source_time_ms = p.source_time_ms;
            ts.receipt_ms = lifetime_ms; ts.public_release_seq = p.public_release_seq;
            ts.track_hint = p.track_hint; std::memcpy(ts.z_256, p.z_256, sizeof(ts.z_256));
            traj_hist_->append_step(obs_traj, ts);
        }

        // Optional external Microscope ingress capture (OBSERVED_REPORT; zero copy when disabled!)
        if (cfg_.observer_enabled && microscope_ && microscope_->should_sample_role(om.role, lifetime_ms)) {
            MicroscopeCaptureV2 cap;
            cap.lifetime_ms = lifetime_ms;
            cap.in_silence = in_sil;
            cap.act_id = om.act_id;
            cap.traj_id = obs_traj;
            cap.group_id = p.group_id;
            cap.role = om.role;
            cap.member_role = static_cast<MemberRole>(p.member_role);
            cap.depicted_hint = p.depicted_hint;
            cap.track_hint = p.track_hint;
            cap.geom_key = p.geom_key;
            cap.model_version = om.model_version;
            cap.h_version = om.h_version;
            cap.mod_rev = mod_ctrl_->snapshot().rev;
            cap.source_time_ms = p.source_time_ms;
            cap.source_time_known = true;
            cap.time_domain = p.time_domain;
            cap.source_id_hash = p.source_id_hash;
            cap.source_id_hash_known = (p.source_id_hash != 0ULL);
            cap.max_public_release_seq = p.public_release_seq;
            cap.has_primary_z = true;
            std::memcpy(cap.primary_z, p.z_256, sizeof(cap.primary_z));
            std::memcpy(cap.mod_m, mod_ctrl_->snapshot().m, sizeof(cap.mod_m));
            cap.active_law_weights = metrics_.law_profile_str;
            if (obs_traj.valid() && traj_hist_) {
                auto hist = traj_hist_->walk_own(obs_traj, MicroscopeCaptureV2::kMaxHistory);
                cap.history_newest_first = true;
                cap.history_truncated = (hist.size() >= MicroscopeCaptureV2::kMaxHistory);
                cap.history_count = static_cast<uint8_t>(std::min(hist.size(), MicroscopeCaptureV2::kMaxHistory));
                for (uint8_t hi = 0; hi < cap.history_count; ++hi) {
                    const auto& hs = hist[hi];
                    auto& hp = cap.history[hi];
                    hp.act_id = hs.act_id;
                    hp.group_id = hs.group_id;
                    hp.role = hs.role;
                    hp.member_role = hs.member_role;
                    hp.depicted_hint = hs.depicted_hint;
                    hp.source_time_ms = hs.source_time_ms;
                    hp.source_time_known = (hs.source_time_ms > 0ULL);
                    hp.receipt_ms = hs.receipt_ms;
                    hp.public_release_seq = hs.public_release_seq;
                    hp.has_vec = true;
                    std::memcpy(hp.z_256, hs.z_256, sizeof(hp.z_256));
                }
            }
            if (matcher_) {
                if (auto ev = matcher_->evidence_view()) {
                    EvidenceSummaryStats es{};
                    if (ev->lookup_act(om.act_id, es)) {
                        cap.specific_evidence.has_exact = true;
                        cap.specific_evidence.support_count = es.support_count;
                        cap.specific_evidence.contradiction_count = es.contradiction_count;
                        cap.specific_evidence.censored_count = es.censored_count;
                        cap.specific_evidence.mean_cos_err = es.mean_cos_err;
                        cap.specific_evidence.mean_uncertainty = es.mean_uncertainty;
                    }
                }
            }
            const float lme = last_matched_err_.load(std::memory_order_relaxed);
            cap.has_run_global_err = (lme >= 0.0f);
            cap.run_global_last_matched_err = lme;
            const auto ms_ev_view = matcher_ ? matcher_->evidence_view() : nullptr;
            const auto ms_iv_view = revision_store_ ? revision_store_->snapshot() : nullptr;
            cap.origin_kind = "external_obs";
            (void)microscope_->try_capture(cap, ms_ev_view.get(), ms_iv_view.get());
        }

        // AUD-V4-017: True temporal t -> t+H transition sampling per track_hint (never simultaneous ENTITY->SUPPORT!)
        const bool is_temporal_role =
            (p.member_role == static_cast<uint8_t>(MemberRole::ENTITY) ||
             p.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT));
        const float* z_prev_ptr = nullptr;
        TrackObsSnap prev_snap{};
        bool has_prev_snap = false;
        if (is_temporal_role && p.track_hint != 0ULL) {
            auto it = last_track_obs_.find(p.track_hint);
            if (it != last_track_obs_.end() && p.source_time_ms > it->second.source_time_ms) {
                prev_snap = it->second;
                z_prev_ptr = prev_snap.z_256;
                has_prev_snap = true;
            }
        }

        // Enqueue for async Evidence & Learner worker with real published ActId
        const uint64_t ctx_sig = compute_ctx_sig(p.z_256, z_prev_ptr, p.role, p.member_role, p.depicted_hint);
        {
            const size_t obs_q_cap = (cfg_.n_tracks > 1u)
                ? std::min<size_t>(4096u, std::max<size_t>(256u, static_cast<size_t>(cfg_.n_tracks) * 8u))
                : 256u;
            std::lock_guard<std::mutex> qlk(obs_q_mu_);
            if (obs_evidence_q_.size() < obs_q_cap) {
                obs_evidence_q_.push_back(PendingObsItem{p, om.act_id, h, ctx_sig});
            } else {
                obs_q_drops_ += 1ULL;
                if (lane_alloc_) {
                    lane_alloc_->record_lane_dropped(static_cast<size_t>(RuntimeLane::EVIDENCE_LEARN), 1);
                }
            }
        }

        // Record true temporal t -> t+H sample into SampleStore & seed/append temporal step into traj_hist_
        if (has_prev_snap) {
            StoredSample ss{};
            if (prev_snap.has_recipe && prev_snap.recipe.max_public_release_seq <= p.public_release_seq) {
                ss.recipe = prev_snap.recipe;
            }
            ss.recipe.anchor_act_id = prev_snap.act_id;
            ss.recipe.group_id = prev_snap.group_id;
            ss.recipe.geom_key = p.geom_key;
            ss.recipe.regime_key = prev_snap.regime_key;
            ss.recipe.lifetime_ms = prev_snap.source_time_ms;
            ss.recipe.max_public_release_seq = std::max(ss.recipe.max_public_release_seq, prev_snap.release_seq);
            ss.recipe.effective_credit = 0.5f;  // AUD-V4-033b: allows both t0->t1 and t1->t2 while keeping sum <= 1.0
            ss.recipe.independent_group_key = static_cast<uint32_t>(p.track_hint);
            ss.target_release_seq = p.public_release_seq;
            ss.sample_time_ms = lifetime_ms;
            ss.anchor_role = OccRole::OBSERVED_REPORT;
            std::memcpy(ss.anchor_z, prev_snap.z_256, sizeof(ss.anchor_z));
            std::memcpy(ss.target_y, p.z_256, sizeof(ss.target_y));
            std::memcpy(ss.base_f1, prev_snap.base_f1, sizeof(ss.base_f1));
            ss.has_f1 = 1u;
            {
                std::lock_guard<std::mutex> slk(sample_store_mu_);
                sample_store_->add_sample(ss);
            }

            // Seed temporal t->t+H pair into traj_hist_ so P1 gets real temporal candidates
            TrajStep pts{};
            pts.act_id = prev_snap.act_id; pts.group_id = prev_snap.group_id;
            pts.role = OccRole::OBSERVED_REPORT; pts.member_role = MemberRole::ENTITY;
            pts.source_time_ms = prev_snap.source_time_ms; pts.receipt_ms = lifetime_ms;
            pts.public_release_seq = prev_snap.release_seq; pts.track_hint = p.track_hint;
            std::memcpy(pts.z_256, prev_snap.z_256, sizeof(pts.z_256));
            TrajStep cts{};
            cts.act_id = om.act_id; cts.hint = h; cts.group_id = p.group_id;
            cts.role = p.role; cts.member_role = static_cast<MemberRole>(p.member_role);
            cts.depicted_hint = p.depicted_hint; cts.source_time_ms = p.source_time_ms;
            cts.receipt_ms = lifetime_ms; cts.public_release_seq = p.public_release_seq;
            cts.track_hint = p.track_hint;
            std::memcpy(cts.z_256, p.z_256, sizeof(cts.z_256));
            if (obs_traj.valid()) {
                traj_hist_->append_step(obs_traj, pts);
                traj_hist_->append_step(obs_traj, cts);
            } else {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (const auto& fd : frontiers_) {
                    if (fd.track_hint == p.track_hint && fd.traj_id.valid()) {
                        traj_hist_->append_step(fd.traj_id, pts);
                        traj_hist_->append_step(fd.traj_id, cts);
                        break;
                    }
                }
            }
        }

        if (is_temporal_role && p.track_hint != 0ULL) {
            TrackObsSnap cur{};
            cur.act_id = om.act_id;
            cur.group_id = p.group_id;
            cur.source_time_ms = p.source_time_ms;
            cur.release_seq = p.public_release_seq;
            cur.regime_key = lookup_regime_key(p.track_hint, obs_traj);
            std::memcpy(cur.z_256, p.z_256, sizeof(cur.z_256));
            ContextSlotRef slots[V4_F1_SLOTS]{};
            float svecs[V4_F1_SLOTS][V4_DIM]{};
            slots[0].present = 1u; slots[0].role = p.role;
            slots[0].member_role = p.member_role; slots[0].time_known = 1u;
            std::memcpy(svecs[0], p.z_256, sizeof(svecs[0]));
            if (has_prev_snap) {
                slots[1].present = 1u; slots[1].role = OccRole::OBSERVED_REPORT;
                slots[1].member_role = static_cast<uint8_t>(MemberRole::ENTITY);
                slots[1].time_known = 1u;
                std::memcpy(svecs[1], prev_snap.z_256, sizeof(svecs[1]));
            }
            v4_compute_f1_base(svecs, slots, geom_.proj32_mat,
                               geom_.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                               mod_ctrl_->snapshot(), 1000.0f, true, cur.base_f1);
            if (last_track_obs_.size() >= 1024u && last_track_obs_.find(p.track_hint) == last_track_obs_.end()) {
                last_track_obs_.erase(last_track_obs_.begin());
            }
            last_track_obs_[p.track_hint] = cur;
        }

        // Enqueue async RDV visit & A1/A3 with smooth ctx_sig
        if (rdv_index_->enabled()) {
            rdv_index_->try_enqueue_visit(
                {WindowId{1ULL, om.act_id.id.local_seq}, om.act_id, h, p.role, lifetime_ms, p.public_release_seq, obs_traj, p.group_id},
                p.z_256);
        }
        if (assoc_store_->config().enable_a1) {
            A1PrimeKey pk{WindowId{1ULL, om.act_id.id.local_seq}, p.role, {0, 0, 0}, 1u};
            assoc_store_->pulse_a1(pk, om.act_id, h, lifetime_ms, om.act_id.id, p.public_release_seq);
        }
        if (cfg_.enable_a3) {
            a3_store_->nominate(ctx_sig, 1u, WindowId{1ULL, om.act_id.id.local_seq},
                                om.act_id, h, p.role, p.group_id.id.local_seq, lifetime_ms, p.public_release_seq);
        }
        maybe_revive_dormant(lifetime_ms, p, om.act_id, h);
    }
    sync_slab_delta_to_backend(active_write_slab_, err);
    step_s4_organs_and_initiative(lifetime_ms, pkts);
}

void ContinuumEngine::finalize_inflight_batch(InFlightBatch& fb, uint64_t lifetime_ms, std::string* err) {
    const auto t_pub0 = std::chrono::steady_clock::now();
    // Release this completed batch's GPU read leases immediately before commit so
    // ensure_write_slab() can reclaim any slab no longer leased by another in-flight batch.
    if (slab_store_ && !fb.leases.empty()) {
        slab_store_->release_batch_leases(fb.leases);
    }
    fb.active = false;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.batches_executed += 1ULL;
        metrics_.stale_hint_misses += fb.stats.stale_hint_misses;
        metrics_.nonfinite_rejects += fb.stats.nonfinite_rejects;
        metrics_.useful_candidates += fb.stats.useful_candidates;
        // Keep backend-emitted primary+alt candidates distinct from actual host commits.
        metrics_.backend_emitted_candidates += fb.stats.committed_occurrences;
        metrics_.last_batch_ms = fb.stats.total_ms;
        metrics_.last_compute_ms = fb.stats.stage_compute_ms;
        metrics_.last_gather_ms = fb.stats.stage_gather_ms;
        metrics_.device_ms = fb.stats.stage_compute_ms;
        metrics_.kernel_ms += fb.stats.stage_compute_ms;
        metrics_.h2d_ms += fb.stats.stage_upload_ms;
        metrics_.d2h_ms += fb.stats.stage_publish_ms;
        metrics_.h2d_bytes += fb.stats.bytes_h2d;
        metrics_.d2h_bytes += fb.stats.bytes_d2h;
        metrics_.items_per_sec = (fb.stats.total_ms > 1e-6) ? (fb.desc.ready_count * 1000.0 / fb.stats.total_ms) : 0.0;
        metrics_.vram_allocated_bytes = fb.stats.vram_allocated_bytes;
        metrics_.vram_free_bytes = fb.stats.vram_free_bytes;
        win_items_ += fb.desc.ready_count;
        if (win_start_ms_ == 0) win_start_ms_ = lifetime_ms;
        if (lifetime_ms >= win_start_ms_ + 1000ULL) {
            metrics_.window_items_per_sec = static_cast<double>(win_items_) * 1000.0 /
                                            static_cast<double>(lifetime_ms - win_start_ms_);
            win_start_ms_ = lifetime_ms;
            win_items_ = 0;
        }
    }

    // Shadow batches never publish to host slabs or count as committed occurrences.
    if (fb.desc.shadow_only != 0u) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.shadow_batches_skipped += 1ULL;
        return;
    }

    uint32_t batch_imag = 0, batch_park = 0;
    uint64_t batch_committed_primary = 0, batch_committed_alt = 0;
    uint64_t batch_invalid_id = 0, batch_stale_async = 0;
    uint64_t batch_append_fail = 0, batch_alt_cap = 0;
    const size_t n_batch_items = fb.items.size();
    const size_t ms_pick_idx = (n_batch_items > 0)
        ? ((microscope_cursor_ + static_cast<size_t>(cfg_.seed & 0xFFFFu)) % n_batch_items)
        : 0u;
    bool ms_captured_this_batch = false;
    std::vector<uint32_t> touched_out_slabs;
    touched_out_slabs.reserve(4u);
    auto record_touched_slab = [&](uint32_t sid) {
        if (sid == V4_NO_SLOT) return;
        for (uint32_t x : touched_out_slabs) {
            if (x == sid) return;
        }
        touched_out_slabs.push_back(sid);
    };
    for (size_t bi = 0; bi < n_batch_items; ++bi) {
        const BatchOutputItem& bo = fb.outs[bi];
        // Use the batch input's submitted TrajId/head ActId as authoritative provenance —
        // never resolve solely by vector index (ingress/S4 may erase, advance, wait, or resume concurrently).
        const FrontierDesc& sub_fd = fb.items[bi].frontier;
        if (!sub_fd.traj_id.valid() || !sub_fd.head_act_id.valid()) {
            ++batch_invalid_id;
            continue;
        }

        auto is_compatible_state = [](const FrontierDesc& cur, const FrontierDesc& sub) -> bool {
            return cur.traj_id == sub.traj_id &&
                   cur.head_act_id == sub.head_act_id &&
                   cur.status != FrontierStatus::WAITING_FOR_ORGAN &&
                   cur.status != FrontierStatus::PARKED &&
                   cur.status != FrontierStatus::RETIRED;
        };

        FrontierDesc fd = sub_fd;
        bool compatible = false;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            for (const auto& cand : frontiers_) {
                if (cand.traj_id == sub_fd.traj_id) {
                    if (is_compatible_state(cand, sub_fd)) {
                        fd = sub_fd;
                        fd.group_id = sub_fd.group_id;
                        fd.track_hint = cand.track_hint;
                        fd.head_source_time_ms = cand.head_source_time_ms;
                        fd.head_release_seq = cand.head_release_seq;
                        compatible = true;
                    }
                    break;
                }
            }
        }
        if (!compatible) {
            // Obsolete async completion (head advanced, erased, parked, waiting, or resumed): discard safely.
            ++batch_stale_async;
            continue;
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            disp_sum_ += bo.mode_dispersion; disp_count_ += 1ULL;
        }
        if (!bo.emitted_primary || bo.nonfinite_rejected) {
            bool parked_this = false;
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                if (FrontierDesc* cur = find_frontier_locked(sub_fd.traj_id)) {
                    if (is_compatible_state(*cur, sub_fd)) {
                        cur->status = FrontierStatus::PARKED;
                        parked_this = true;
                    }
                }
            }
            if (parked_this) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.parked_count += 1ULL;
                ++batch_park;
            }
            continue;
        }

        OccurrenceMeta om{};
        om.act_id = bo.primary_act_id.valid() ? bo.primary_act_id : ActId{slab_store_->id_alloc().ns_epoch(), 1ULL};
        om.traj_id = sub_fd.traj_id;
        om.primary_parent = sub_fd.head_act_id;
        for (uint32_t k = 1; k < V4_P1_MAX_CANDS; ++k) {
            if (bo.contributing_parents[k].valid() && om.extra_parent_count < V4_EXTRA_PARENTS_MAX) {
                om.extra_parents[om.extra_parent_count++] = bo.contributing_parents[k];
                if (fd.track_hint != 0ULL && !c05_epistemic_act_hashes_.empty() &&
                    c05_epistemic_act_hashes_.count(hash_logical_id(bo.contributing_parents[k].id)) != 0u) {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.c05_cross_stream_rdv_hits += 1ULL;
                }
            }
        }
        om.geom_key = geom_.key;
        om.group_id = fd.group_id;
        om.role = OccRole::IMAGINED;
        om.time_domain = TimeDomain::LIFETIME_MS;
        om.receipt_lifetime_ms = lifetime_ms;
        om.branch_local_steps = bo.local_steps_after;
        om.max_public_release_seq = fb.wms[bi].max_all();
        om.model_version = fb.recipes[bi].model_version;
        om.h_version = fb.recipes[bi].h_version;
        om.mod_rev = fb.desc.mod.rev;

        // Capture endogenous source vector BEFORE ensure_write_slab so source provenance
        // survives even if output-slab pressure demotes the source slab.
        float z_from_pre[V4_DIM]{};
        bool has_z_from_pre = false;
        if (activity_silent_ && activity_silent_->enabled() && om.extra_parent_count > 0u) {
            has_z_from_pre = (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, z_from_pre) == ResolveStatus::EXACT);
        }

        // Reserve capacity for BOTH primary and possible alt OUTSIDE frontiers_mu_ so
        // ensure_write_slab() is NEVER called while holding frontiers_mu_ (zero deadlock).
        const uint32_t need_rows = bo.emitted_alt ? 2u : 1u;
        if (!ensure_write_slab(lifetime_ms, need_rows, output_slab_id_, err)) {
            ++batch_append_fail;
            continue;
        }
        // Revalidate originating frontier after ensure_write_slab (O(1) hash lookup!)
        {
            bool still_compatible = false;
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            if (const FrontierDesc* cand = find_frontier_locked(sub_fd.traj_id)) {
                still_compatible = is_compatible_state(*cand, sub_fd);
            }
            if (!still_compatible) {
                ++batch_stale_async;
                continue;
            }
        }
        const uint32_t commit_slab_id = output_slab_id_;
        PhysHint new_hint{};
        if (!slab_store_->append_occurrence(commit_slab_id, om, bo.primary_z_fp32, new_hint, err)) {
            ++batch_append_fail;
            continue;
        }
        record_touched_slab(commit_slab_id);
        ++batch_committed_primary;

        TrajStep ts;
        ts.act_id = om.act_id; ts.hint = new_hint; ts.group_id = fd.group_id;
        ts.role = OccRole::IMAGINED; ts.source_time_ms = lifetime_ms; ts.receipt_ms = lifetime_ms;
        ts.public_release_seq = om.max_public_release_seq;
        ts.scope_id = fd.scope_id;
        ts.time_domain_id = fd.time_domain_id;
        ts.scope_kind = fd.scope_kind;
        std::memcpy(ts.z_256, bo.primary_z_fp32, sizeof(ts.z_256));
        traj_hist_->append_step(fd.traj_id, ts);

        // Capture post-inquiry native prediction on resumed trajectories awaiting future G_c outcome!
        {
            std::lock_guard<std::mutex> elk(s4_eval_mu_);
            for (auto& pe : pending_gc_evals_) {
                if (pe.arm == DispatchArm::ACTUAL &&
                    pe.has_query_result && !pe.has_aug_pred &&
                    pe.traj_id == fd.traj_id) {
                    std::memcpy(pe.z_aug_pred, bo.primary_z_fp32, sizeof(pe.z_aug_pred));
                    pe.has_aug_pred = 1u;
                }
            }
        }

        // AUD-V4-021: Consolidate A3 bridges when a primed slot actually contributed
        if (cfg_.enable_a3 && bo.primed_used_mask != 0u) {
            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                if (((bo.primed_used_mask >> s) & 1u) == 0u) continue;
                const auto& sl = fb.items[bi].slots[s];
                if (!sl.window_id.valid()) continue;
                const PhysHint persist_hint =
                    (sl.is_summary != 0u || (sl.hint.flags & PHYS_HINT_COLD_SUMM) != 0u)
                        ? PhysHint{}
                        : sl.hint;
                a3_store_->nominate(fb.ctx_sigs[bi], 1u, sl.window_id, sl.act_id, persist_hint,
                                    sl.role, fd.group_id.id.local_seq, lifetime_ms, om.max_public_release_seq);
                a3_store_->record_reuse(fb.ctx_sigs[bi], sl.window_id,
                                        fd.group_id.id.local_seq, lifetime_ms, om.max_public_release_seq);
            }
        }

        // Unified prospective cohort: seal matched P0/P1/P2 commitments on EVERY fresh situated
        // OBSERVED_REPORT anchor with track_hint != 0 (AUD-V4-032b: no bi == 0 gate!)
        if (fd.last_role == OccRole::OBSERVED_REPORT && fd.track_hint != 0ULL) {
            const auto& item = fb.items[bi];
            const std::shared_ptr<const ModelPackage> mp =
                (bi < fb.model_pkgs.size()) ? fb.model_pkgs[bi] : nullptr;
            const bool mp_matches_slot =
                (mp != nullptr && item.model_slot_idx == mp->device_slot);

            const uint16_t primary_idx = static_cast<uint16_t>(bo.selected_cand_packed & 0xFFFFu);
            PredLaw selected_law = PredLaw::P0;
            bool selected_valid = false;
            bool selected_was_p2 = false;
            if (fb.desc.pred_law == PredLaw::P0) {
                if (primary_idx == 0u) {
                    selected_law = PredLaw::P0;
                    selected_valid = true;
                }
            } else if (fb.desc.pred_law == PredLaw::P1) {
                if (primary_idx < V4_P1_MAX_CANDS) {
                    selected_law = PredLaw::P1;
                    selected_valid = true;
                }
            } else if (fb.desc.pred_law == PredLaw::P2A || fb.desc.pred_law == PredLaw::P2B) {
                if (primary_idx == 0u && mp_matches_slot) {
                    selected_law = fb.desc.pred_law;
                    selected_valid = true;
                    selected_was_p2 = true;
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.p2_batch_selected_p2 += 1ULL;
                } else if (primary_idx >= 1u && primary_idx < V4_P1_MAX_CANDS) {
                    selected_law = PredLaw::P1;
                    selected_valid = true;
                    selected_was_p2 = false;
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.p2_batch_selected_p1_alt += 1ULL;
                } else {
                    selected_valid = false;
                }
            }

            float z_head[V4_DIM]{};
            const bool have_head = (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, z_head) == ResolveStatus::EXACT);
            if (have_head) {
                // P0 matched forecast
                float p0_z[V4_DIM]{};
                bool have_p0 = false;
                bool p0_is_shadow = true;
                if (selected_valid && selected_law == PredLaw::P0) {
                    std::memcpy(p0_z, bo.primary_z_fp32, sizeof(p0_z));
                    have_p0 = true;
                    p0_is_shadow = false;
                } else {
                    have_p0 = v4_eval_p0(z_head, item.recent_disp, item.has_recent_disp != 0,
                                         item.recent_dt_ms, item.horizon_ms, item.horizon_known != 0,
                                         cfg_.tangent_control, p0_z);
                    p0_is_shadow = true;
                }
                if (have_p0) {
                    seal_prospective_commitment(fb.recipes[bi], fb.wms[bi], PredLaw::P0,
                                                p0_z, 0.0f, fb.ctx_sigs[bi],
                                                fd.track_hint, sim_clock_ms_, lifetime_ms,
                                                p0_is_shadow);
                }

                // P1 matched forecast
                float p1_z[V4_DIM]{};
                bool have_p1 = false;
                bool p1_is_shadow = true;
                if (selected_valid && selected_law == PredLaw::P1) {
                    std::memcpy(p1_z, bo.primary_z_fp32, sizeof(p1_z));
                    have_p1 = true;
                    p1_is_shadow = false;
                } else if (item.p1_candidates[0].valid) {
                    const auto& c0 = item.p1_candidates[0];
                    float zi[V4_DIM]{}, yi[V4_DIM]{};
                    std::memcpy(zi, c0.z_inline, sizeof(zi));
                    std::memcpy(yi, c0.y_inline, sizeof(yi));
                    if (c0.z_act_id.valid() && (c0.z_hint.flags & PHYS_HINT_COLD_SUMM) == 0u) {
                        (void)slab_store_->resolve_occurrence(c0.z_act_id, c0.z_hint, zi);
                    }
                    if (c0.y_act_id.valid() && (c0.y_hint.flags & PHYS_HINT_COLD_SUMM) == 0u) {
                        (void)slab_store_->resolve_occurrence(c0.y_act_id, c0.y_hint, yi);
                    }
                    have_p1 = v4_eval_p1(z_head, zi, yi, c0.dt_ms, item.horizon_ms,
                                         item.horizon_known != 0, cfg_.tangent_control, p1_z);
                    p1_is_shadow = true;
                }
                if (have_p1) {
                    seal_prospective_commitment(fb.recipes[bi], fb.wms[bi], PredLaw::P1,
                                                p1_z, bo.mode_dispersion, fb.ctx_sigs[bi],
                                                fd.track_hint, sim_clock_ms_, lifetime_ms,
                                                p1_is_shadow);
                }

                // P2 (a/b) matched transformation forecast — strictly from pinned fb.model_pkgs[bi]
                if (mp_matches_slot) {
                    const PredLaw pl = (fb.desc.pred_law == PredLaw::P2A || fb.desc.pred_law == PredLaw::P2B)
                                           ? fb.desc.pred_law
                                           : ((cfg_.pred_law == PredLaw::P2B) ? PredLaw::P2B : PredLaw::P2A);
                    if (selected_valid && selected_was_p2) {
                        seal_prospective_commitment(fb.recipes[bi], fb.wms[bi], fb.desc.pred_law,
                                                    bo.primary_z_fp32, bo.mode_dispersion, fb.ctx_sigs[bi],
                                                    fd.track_hint, sim_clock_ms_, lifetime_ms,
                                                    false);
                    } else {
                        const bool has_pinned_f1 =
                            (bi < fb.has_f1_base.size() && fb.has_f1_base[bi] != 0u && bi < fb.f1_bases.size());
                        float f1_base_local[V4_F1_BASE_DIM]{};
                        const float* f1_ptr = nullptr;
                        if (has_pinned_f1) {
                            f1_ptr = fb.f1_bases[bi].data();
                        } else {
                            ContextSlotRef eff_slots[V4_F1_SLOTS];
                            float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
                            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                                eff_slots[s] = item.slots[s];
                                if (item.slots[s].present) {
                                    ResolveStatus sst = slab_store_->resolve_slot_for_context(
                                        item.slots[s], geom_.key, slot_vecs[s], nullptr);
                                    if (sst != ResolveStatus::EXACT && sst != ResolveStatus::SUMMARY) {
                                        eff_slots[s].present = 0u;
                                    }
                                }
                            }
                            v4_compute_f1_base(slot_vecs, eff_slots, geom_.proj32_mat,
                                               geom_.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                                               fb.desc.mod, item.horizon_ms, item.horizon_known != 0,
                                               f1_base_local);
                            f1_ptr = f1_base_local;
                        }
                        float p2_z[V4_DIM]{};
                        const bool ok_p2 = (pl == PredLaw::P2B)
                            ? v4_eval_p2b(z_head, f1_ptr, item.h_vec, item.h_mask, item.h_dim,
                                          mp->weights, cfg_.tangent_control, p2_z)
                            : v4_eval_p2a(z_head, f1_ptr, mp->weights, cfg_.tangent_control, p2_z);
                        if (ok_p2) {
                            seal_prospective_commitment(fb.recipes[bi], fb.wms[bi], pl,
                                                        p2_z, bo.mode_dispersion, fb.ctx_sigs[bi],
                                                        fd.track_hint, sim_clock_ms_, lifetime_ms,
                                                        true);
                        } else {
                            std::lock_guard<std::mutex> slk(stats_mu_);
                            metrics_.p2_forecast_unavailable += 1ULL;
                        }
                    }
                } else {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.p2_forecast_unavailable += 1ULL;
                }
            }
        }

        // Optional external Microscope v2 capture (zero copy when disabled; rotating ready-item index!)
        bool ms_want_this_item = false;
        if (cfg_.observer_enabled && microscope_ && !ms_captured_this_batch &&
            microscope_->should_sample_role(om.role, lifetime_ms)) {
            if (bi >= ms_pick_idx || n_batch_items == 1u) {
                ms_want_this_item = true;
            }
        }
        ActId committed_alt_act_id{};
        TrajId committed_alt_traj_id{};
        bool alt_was_committed = false;

        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            if (FrontierDesc* cur = find_frontier_locked(sub_fd.traj_id)) {
                if (is_compatible_state(*cur, sub_fd)) {
                    cur->prev_act_id = cur->head_act_id;
                    cur->head_act_id = om.act_id;
                    cur->head_hint = new_hint;
                    cur->branch_local_steps = bo.local_steps_after;
                    cur->due_lifetime_ms = bo.next_due_ms;
                    cur->last_step_ms = lifetime_ms;
                    cur->status = bo.new_status;
                    cur->last_role = OccRole::IMAGINED;
                    cur->wake_count += 1u;
                }
            }
            if (bo.emitted_alt) {
                uint32_t active_np = 0;
                for (const auto& ff : frontiers_) if (ff.status != FrontierStatus::PARKED) ++active_np;
                if (active_np < cfg_.max_frontiers) {
                    // N01: allocate child.traj_id FIRST and set aom.traj_id BEFORE append_occurrence!
                    FrontierDesc child{};
                    slab_store_->id_alloc().alloc_typed(child.traj_id);
                    OccurrenceMeta aom = om;
                    aom.act_id = bo.alt_act_id.valid() ? bo.alt_act_id : om.act_id;
                    aom.traj_id = child.traj_id;
                    aom.branch_local_steps = 0u;
                    PhysHint ah{};
                    if (slab_store_->append_occurrence(commit_slab_id, aom, bo.alt_z_fp32, ah, err)) {
                        record_touched_slab(commit_slab_id);
                        child.head_act_id = aom.act_id; child.head_hint = ah;
                        child.prev_act_id = fd.head_act_id; child.group_id = fd.group_id;
                        child.track_hint = fd.track_hint;
                        child.scope_id = fd.scope_id;
                        child.scope_kind = fd.scope_kind;
                        child.time_domain_id = fd.time_domain_id;
                        child.head_release_seq = aom.max_public_release_seq;
                        child.head_source_time_ms = aom.source_time_ms;
                        child.branch_local_steps = 0u; child.due_lifetime_ms = bo.next_due_ms;
                        child.status = FrontierStatus::DELAYED; child.last_role = OccRole::IMAGINED;
                        traj_hist_->register_branch(child.traj_id, fd.traj_id, aom.act_id, ah, lifetime_ms);
                        frontiers_.push_back(child);
                        if (child.traj_id.valid()) frontier_idx_by_traj_[hash_logical_id(child.traj_id.id)] = frontiers_.size() - 1u;
                        committed_alt_act_id = aom.act_id;
                        committed_alt_traj_id = child.traj_id;
                        alt_was_committed = true;
                        ++batch_committed_alt;
                        std::lock_guard<std::mutex> slk(stats_mu_);
                        metrics_.alt_emitted += 1ULL;
                    } else {
                        ++batch_append_fail;
                    }
                } else {
                    ++batch_alt_cap;
                }
            }
        }
        if (ms_want_this_item) {
            MicroscopeCaptureV2 cap;
            cap.lifetime_ms = lifetime_ms;
            cap.in_silence = metrics_.in_silence;
            cap.act_id = om.act_id;
            cap.traj_id = fd.traj_id;
            cap.group_id = fd.group_id;
            cap.role = om.role;
            cap.member_role = static_cast<MemberRole>(om.member_role);
            cap.depicted_hint = om.depicted_hint;
            cap.track_hint = fd.track_hint;
            cap.geom_key = om.geom_key;
            cap.profile_id = fb.desc.law_profile_ref;
            cap.model_version = om.model_version;
            cap.h_version = om.h_version;
            cap.mod_rev = om.mod_rev;
            cap.source_time_ms = fd.head_source_time_ms;
            cap.source_time_known = (fd.head_source_time_ms > 0ULL);
            cap.time_domain = om.time_domain;
            cap.source_id_hash = om.source_id_hash;
            cap.source_id_hash_known = (om.source_id_hash != 0ULL);
            cap.max_public_release_seq = om.max_public_release_seq;
            cap.branch_local_steps = om.branch_local_steps;
            if (auto it_rp = revival_prov_by_traj_.find(
                    TrajProvKey{fd.traj_id.id.ns_epoch, fd.traj_id.id.local_seq});
                it_rp != revival_prov_by_traj_.end()) {
                cap.revival_origin_kind = it_rp->second.origin_kind;
                cap.revival_from_deep = it_rp->second.from_deep;
                cap.revival_source_seq = it_rp->second.source_seq;
                cap.revival_cue_seq = it_rp->second.cue_seq;
                cap.revival_sim = it_rp->second.sim;
            }

            // Material parents (distinct from selected context recipe slots)
            cap.primary_parent = om.primary_parent;
            cap.extra_parent_count = om.extra_parent_count;
            for (uint8_t k = 0; k < om.extra_parent_count && k < V4_EXTRA_PARENTS_MAX; ++k) {
                cap.extra_parents[k] = om.extra_parents[k];
            }
            cap.has_contributing_parents = true;
            for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                cap.contributing_parents[k] = bo.contributing_parents[k];
                cap.cand_scores[k] = bo.cand_scores[k];
            }

            // Actual context recipe slots
            const auto& rec = fb.recipes[bi];
            cap.context_contributors = rec.slot_count;
            uint8_t sc = 0;
            for (uint32_t si = 0; si < V4_F1_SLOTS && sc < V4_F1_SLOTS; ++si) {
                const auto& sl = rec.slots[si];
                if (!sl.present) continue;
                auto& dst = cap.slots[sc++];
                dst.slot_idx = static_cast<uint8_t>(si);
                dst.present = true;
                dst.act_id = sl.act_id;
                dst.window_id = sl.window_id;
                dst.discovery_route = sl.discovery_route;
                dst.role = sl.role;
                dst.member_role = static_cast<MemberRole>(sl.member_role);
                dst.rel_time_ms = sl.rel_time_ms;
                dst.time_known = (sl.time_known != 0);
                dst.same_track = (sl.same_track != 0);
                dst.track_known = (sl.track_known != 0);
                dst.is_summary = (sl.is_summary != 0);
                dst.evidence_flags = sl.evidence_flags;
                dst.score = sl.score;
                dst.priming_val = sl.priming_val;
                dst.public_release_seq = sl.public_release_seq;
            }
            cap.slot_count = sc;

            // Actual retained trajectory history via walk_own (newest -> oldest)
            if (traj_hist_) {
                auto hist = traj_hist_->walk_own(fd.traj_id, MicroscopeCaptureV2::kMaxHistory);
                cap.history_newest_first = true;
                cap.history_truncated = (hist.size() >= MicroscopeCaptureV2::kMaxHistory);
                cap.history_count = static_cast<uint8_t>(std::min(hist.size(), MicroscopeCaptureV2::kMaxHistory));
                for (uint8_t hi = 0; hi < cap.history_count; ++hi) {
                    const auto& hs = hist[hi];
                    auto& hp = cap.history[hi];
                    hp.act_id = hs.act_id;
                    hp.group_id = hs.group_id;
                    hp.role = hs.role;
                    hp.member_role = hs.member_role;
                    hp.depicted_hint = hs.depicted_hint;
                    hp.source_time_ms = hs.source_time_ms;
                    hp.source_time_known = (hs.source_time_ms > 0ULL);
                    hp.receipt_ms = hs.receipt_ms;
                    hp.public_release_seq = hs.public_release_seq;
                    hp.has_vec = true;
                    std::memcpy(hp.z_256, hs.z_256, sizeof(hp.z_256));
                }
            }

            cap.has_primary_z = true;
            std::memcpy(cap.primary_z, bo.primary_z_fp32, sizeof(cap.primary_z));

            // Alternatives: committed occurrence vs candidate
            if (bo.emitted_alt != 0) {
                const uint16_t alt_cidx = static_cast<uint16_t>((bo.selected_cand_packed >> 16) & 0xFFFFu);
                auto& ac = cap.alternatives[cap.alt_count++];
                ac.is_committed = alt_was_committed;
                ac.act_id = committed_alt_act_id;
                ac.traj_id = committed_alt_traj_id;
                ac.cand_index = (alt_cidx == 0xFFFFu) ? 0xFFFFFFFFu : static_cast<uint32_t>(alt_cidx);
                if (alt_cidx < V4_P1_MAX_CANDS) ac.score = bo.cand_scores[alt_cidx];
                ac.has_vec = true;
                std::memcpy(ac.z_256, bo.alt_z_fp32, sizeof(ac.z_256));
            }

            // Exact per-occurrence evidence link (null if unavailable; global error kept separate)
            if (matcher_) {
                if (auto ev = matcher_->evidence_view()) {
                    EvidenceSummaryStats es{};
                    if (ev->lookup_act(om.act_id, es)) {
                        cap.specific_evidence.has_exact = true;
                        cap.specific_evidence.support_count = es.support_count;
                        cap.specific_evidence.contradiction_count = es.contradiction_count;
                        cap.specific_evidence.censored_count = es.censored_count;
                        cap.specific_evidence.mean_cos_err = es.mean_cos_err;
                        cap.specific_evidence.mean_uncertainty = es.mean_uncertainty;
                    }
                }
            }
            const float lme = last_matched_err_.load(std::memory_order_relaxed);
            cap.has_run_global_err = (lme >= 0.0f);
            cap.run_global_last_matched_err = lme;

            std::memcpy(cap.mod_m, fb.desc.mod.m, sizeof(cap.mod_m));
            cap.active_law_weights = metrics_.law_profile_str;
            const auto ms_ev_view = matcher_ ? matcher_->evidence_view() : nullptr;
            const auto ms_iv_view = revision_store_ ? revision_store_->snapshot() : nullptr;
            cap.scope_id = fd.scope_id;
            cap.scope_kind = fd.scope_kind;
            cap.origin_kind = cap.in_silence ? "endogenous_prop" : "imagined";
            uint8_t rel_hits = 0, rev_hits = 0;
            for (uint8_t si = 0; si < cap.slot_count; ++si) {
                if (cap.slots[si].discovery_route == DiscoveryRoute::RELATION_REF) ++rel_hits;
                else if (cap.slots[si].discovery_route == DiscoveryRoute::REVISION_TARGET) ++rev_hits;
            }
            cap.relation_route_hits = rel_hits;
            cap.revision_route_hits = rev_hits;
            if (microscope_->try_capture(cap, ms_ev_view.get(), ms_iv_view.get())) {
                ms_captured_this_batch = true;
                microscope_cursor_ = (microscope_cursor_ + 1u);
            }
        }
        if (assoc_store_->config().enable_a2) {
            A2ContextKey a2k;
            a2k.role = OccRole::IMAGINED; a2k.space_id = geom_.key.space_id;
            a2k.ordered_fp = fb.ctx_sigs[bi];
            assoc_store_->pulse_a2(a2k, bo.primary_z_fp32, lifetime_ms, om.max_public_release_seq);
        }
        // AUD-V4-024R: coalesce consecutive IMAGINED RDV visits on the same trajectory when dot > rdv_imagined_dedup_cos
        if (rdv_index_->enabled()) {
            const uint64_t tkey = hash_logical_id(fd.traj_id.id);
            bool skip_dup = false;
            auto it_lz = last_rdv_z_by_traj_.find(tkey);
            if (it_lz != last_rdv_z_by_traj_.end()) {
                if (v4_vec_dot(bo.primary_z_fp32, it_lz->second.data(), V4_DIM) > cfg_.rdv_imagined_dedup_cos) {
                    skip_dup = true;
                }
            }
            if (!skip_dup) {
                std::array<float, V4_DIM> zarr{};
                std::memcpy(zarr.data(), bo.primary_z_fp32, sizeof(float) * V4_DIM);
                if (last_rdv_z_by_traj_.size() >= 1024u && it_lz == last_rdv_z_by_traj_.end()) {
                    last_rdv_z_by_traj_.erase(last_rdv_z_by_traj_.begin());
                }
                last_rdv_z_by_traj_[tkey] = zarr;
                // Block 2: other-trajectory Rendezvous shortlist hit -> triggers bounded own-transition
                // feedback write into the frontier's own context bank (note: counter tracks other-trajectory
                // shortlist hits after dedup, not proven simultaneous-live collisions or content transfer).
                if (auto rsnap = rdv_index_->snapshot()) {
                    auto hits = rsnap->query_shortlist(bo.primary_z_fp32, lifetime_ms, 4u, nullptr);
                    for (const auto& hp : hits) {
                        if (hp.traj_id.valid() && hp.traj_id != fd.traj_id &&
                            hp.public_release_seq <= last_rel_seq_) {
                            {
                                std::lock_guard<std::mutex> slk(stats_mu_);
                                metrics_.rdv_cross_traj_collisions += 1ULL;
                            }
                            if (activity_silent_ && activity_silent_->enabled()) {
                                float z_from[V4_DIM]{};
                                if (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, z_from) == ResolveStatus::EXACT) {
                                    (void)activity_silent_->observe_endogenous_encounter(
                                        z_from, bo.primary_z_fp32, 0.75f,
                                        fd.time_domain_id, fd.scope_kind,
                                        om.rep_time.time_domain_id, fd.scope_kind,
                                        lifetime_ms, om.max_public_release_seq);
                                }
                            }
                            // C04 true content-transferring cross-trajectory encounter:
                            // resolve the encountered trajectory's actual continuation and transfer it!
                            if (significance_field_ && significance_field_->enabled()) {
                                auto other_steps = traj_hist_->walk_own(hp.traj_id, 2u);
                                if (other_steps.size() >= 2u) {
                                    // other_steps[0] is latest, other_steps[1] is predecessor
                                    const auto& o_to = other_steps[0];
                                    const auto& o_from = other_steps[1];
                                    // PI-2 Strict Provenance Integrity: NEVER substitute recipient fd's context
                                    // for missing donor scope_kind or time_domain_id! Require explicit matching
                                    // provenance on both donor endpoints (o_from and o_to) or fail closed.
                                    if (o_to.public_release_seq <= last_rel_seq_ &&
                                        o_from.public_release_seq <= last_rel_seq_) {
                                        uint8_t other_sk = o_to.scope_kind;
                                        if (other_sk == 0u && scope_store_ && o_to.scope_id.valid()) {
                                            auto sv = scope_store_->snapshot();
                                            ScopeRecord sr{};
                                            if (sv && sv->lookup(o_to.scope_id, sr)) {
                                                other_sk = static_cast<uint8_t>(sr.kind);
                                            }
                                        }
                                        uint8_t other_from_sk = o_from.scope_kind;
                                        if (other_from_sk == 0u && scope_store_ && o_from.scope_id.valid()) {
                                            auto sv = scope_store_->snapshot();
                                            ScopeRecord sr{};
                                            if (sv && sv->lookup(o_from.scope_id, sr)) {
                                                other_from_sk = static_cast<uint8_t>(sr.kind);
                                            }
                                        }
                                        const uint32_t other_td = o_to.time_domain_id;
                                        const bool donor_prov_ok =
                                            (other_sk != 0u) && (other_from_sk != 0u) &&
                                            (other_td != 0u) && (o_from.time_domain_id == other_td) &&
                                            (SignificanceField::scope_bucket_of(other_from_sk) ==
                                             SignificanceField::scope_bucket_of(other_sk));
                                        if (donor_prov_ok) {
                                            const uint64_t xfer_wm = std::max(
                                                om.max_public_release_seq,
                                                std::max(o_to.public_release_seq, o_from.public_release_seq));
                                            (void)significance_field_->observe_cross_traj_transfer(
                                                bo.primary_z_fp32, o_from.z_256, o_to.z_256,
                                                fd.time_domain_id, fd.scope_kind,
                                                other_td, other_sk,
                                                lifetime_ms, xfer_wm);
                                        }
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
                rdv_index_->try_enqueue_visit(
                    {WindowId{1ULL, om.act_id.id.local_seq}, om.act_id, new_hint, OccRole::IMAGINED, lifetime_ms, om.max_public_release_seq, fd.traj_id, fd.group_id},
                    bo.primary_z_fp32);
            }
        }
        // Block 2: true reciprocal write from actual living IMAGINED cross-trajectory contributors!
        if (activity_silent_ && activity_silent_->enabled() && om.extra_parent_count > 0u && has_z_from_pre) {
            (void)activity_silent_->observe_endogenous_encounter(
                z_from_pre, bo.primary_z_fp32, 0.50f,
                fd.time_domain_id, fd.scope_kind,
                om.rep_time.time_domain_id, fd.scope_kind,
                lifetime_ms, om.max_public_release_seq);
        }
        ++batch_imag;
    }
    for (uint32_t sid : touched_out_slabs) {
        sync_slab_delta_to_backend(sid, err);
    }
    const double pub_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pub0).count();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.imagined_emitted += batch_imag;
        metrics_.committed_primary += batch_committed_primary;
        metrics_.committed_alt += batch_committed_alt;
        metrics_.committed_occurrences += (batch_committed_primary + batch_committed_alt);
        metrics_.invalid_identity_discards += batch_invalid_id;
        metrics_.stale_async_discards += batch_stale_async;
        metrics_.commit_append_failures += batch_append_fail;
        metrics_.alt_cap_discards += batch_alt_cap;
        metrics_.discarded_total = metrics_.invalid_identity_discards +
                                   metrics_.stale_async_discards +
                                   metrics_.commit_append_failures +
                                   metrics_.alt_cap_discards +
                                   metrics_.nonfinite_rejects;
        metrics_.publish_index_ms += pub_ms;
    }

    // AUD-V4-030: Update windowed EMAs for CognitiveDrives
    float batch_disp = 0.0f, batch_hab = 0.0f, batch_recall = 0.0f;
    for (size_t bi = 0; bi < fb.outs.size(); ++bi) {
        batch_disp += fb.outs[bi].mode_dispersion;
        batch_hab += fb.items[bi].a2_rep_hab;
        if (fb.outs[bi].primed_used_mask != 0u) batch_recall += 1.0f;
    }
    const float inv_b = 1.0f / static_cast<float>(std::max<size_t>(1u, fb.outs.size()));
    disp_ema_ = 0.85f * disp_ema_ + 0.15f * (batch_disp * inv_b);
    recall_hit_ema_ = 0.85f * recall_hit_ema_ + 0.15f * (batch_recall * inv_b);
    overload_ema_ = 0.85f * overload_ema_ + 0.15f * v4_clamp(batch_hab * inv_b, 0.0f, 1.0f);

    CognitiveDrives drives;
    const float denom = static_cast<float>(std::max<uint32_t>(1u, batch_imag + batch_park));
    drives.activity_rate = static_cast<float>(batch_imag) / denom;
    drives.mode_dispersion = disp_ema_;
    drives.residual_err = pred_err_ema_.load(std::memory_order_relaxed);
    drives.recall_gain = recall_hit_ema_;
    drives.inquiry_rate = inquiry_rate_ema_;
    drives.overload_rate = overload_ema_;
    mod_ctrl_->update(lifetime_ms, drives, last_rel_seq_, false);
    last_mod_tick_ms_ = lifetime_ms;
}

bool ContinuumEngine::has_pending_model_uploads() const {
    std::lock_guard<std::mutex> ulk(model_upload_mu_);
    return !model_upload_q_.empty();
}

void ContinuumEngine::release_inflight_slot_reservations(uint32_t slot) {
    if (slot >= kMaxInFlightSlots) return;
    for (const auto& it : inflight_[slot].items) {
        if (it.frontier.traj_id.valid()) {
            inflight_traj_keys_.erase(hash_logical_id(it.frontier.traj_id.id));
        }
    }
}

void ContinuumEngine::publish_pending_models_if_idle() {
    if (has_any_inflight() || !backend_ || !model_bank_) return;
    std::vector<PendingModelUpload> pending_uploads;
    {
        std::lock_guard<std::mutex> ulk(model_upload_mu_);
        while (!model_upload_q_.empty()) {
            PendingModelUpload pmu = std::move(model_upload_q_.front());
            model_upload_q_.pop_front();
            if (pmu.pkg) {
                auto it = pending_candidates_by_regime_.find(pmu.pkg->regime_key);
                if (it != pending_candidates_by_regime_.end() &&
                    it->second.get() == pmu.pkg.get()) {
                    pending_candidates_by_regime_.erase(it);
                }
            }
            pending_uploads.push_back(std::move(pmu));
        }
    }
    if (pending_uploads.empty()) return;

    for (const auto& pmu : pending_uploads) {
        if (!pmu.pkg) continue;
        uint32_t target_slot = 0u;
        if (pmu.pkg->regime_key == 0u) {
            target_slot = 0u;
        } else if (pmu.preserve_slot && pmu.pkg->device_slot < model_bank_->max_model_slots()) {
            target_slot = pmu.pkg->device_slot;
        } else {
            std::lock_guard<std::mutex> mlk(model_bank_mu_);
            target_slot = model_bank_->preview_slot_for_regime(pmu.pkg->regime_key);
        }

        auto prepared = std::make_shared<ModelPackage>(*pmu.pkg);
        if (prepared->package_id == 0u) {
            prepared->package_id = next_model_pkg_id_.fetch_add(1u, std::memory_order_relaxed);
        }
        prepared->device_slot = target_slot;

        bool uploaded = false;
        {
            std::lock_guard<std::mutex> blk(backend_upload_mu_);
            uploaded = backend_->upload_model(target_slot, prepared->weights, nullptr);
        }
        if (!uploaded) {
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.model_upload_failures += 1ULL;
            continue;
        }

        std::shared_ptr<const ModelPackage> pub;
        uint64_t pub_gen = 0ULL;
        uint32_t active_models = 0u;
        {
            std::lock_guard<std::mutex> mlk(model_bank_mu_);
            pub = model_bank_->install_at_slot(prepared, target_slot);
            if (!pub) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.model_upload_failures += 1ULL;
                continue;
            }
            if (target_slot >= resident_slot_pkgs_.size()) {
                resident_slot_pkgs_.resize(static_cast<size_t>(target_slot) + 1u);
            }
            resident_slot_pkgs_[target_slot] = pub;
            ++model_publication_gen_;
            pub_gen = model_publication_gen_;
            active_models = static_cast<uint32_t>(model_bank_->count());
            if (pub->regime_key == 0u && rep_h1_) {
                *rep_h1_ = pub->h_basis;
            }
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.p2_model_version = pub->model_version;
            metrics_.h1_dim = pub->h_dim;
            metrics_.active_regime_models = active_models;
            metrics_.model_publication_gen = pub_gen;
        }
    }
}

ModelBankSnapshot ContinuumEngine::snapshot_published_models() const {
    ModelBankSnapshot snap;
    if (!model_bank_) return snap;
    std::lock_guard<std::mutex> mlk(model_bank_mu_);
    snap.publication_gen = model_publication_gen_;
    snap.base = model_bank_->base_package();
    snap.regimes = model_bank_->regimes();
    snap.slot_resident = resident_slot_pkgs_;
    return snap;
}

bool ContinuumEngine::has_ready_work(uint64_t elapsed_ms) const {
    const uint64_t lifetime_ms = lifetime_offset_ms_ + elapsed_ms;
    if (has_any_inflight()) return true;
    if (cfg_.c11_reflective && significance_field_ && significance_field_->enabled() &&
        !inhibit_endogenous_prop_.load(std::memory_order_relaxed) &&
        significance_field_->has_lawful_internal_work(lifetime_ms)) {
        return true;
    }
    std::lock_guard<std::mutex> flk(frontiers_mu_);
    for (const auto& fd : frontiers_) {
        if (fd.status == FrontierStatus::READY ||
            (fd.status == FrontierStatus::DELAYED && fd.due_lifetime_ms <= lifetime_ms)) {
            return true;
        }
    }
    return false;
}

bool ContinuumEngine::step(uint64_t elapsed_ms, std::string* err) {
    if (!initialized_) { if (err) *err = "continuum_engine: not initialized"; return false; }
    const uint64_t step_delta_ms = (elapsed_ms >= last_step_elapsed_ms_) ? (elapsed_ms - last_step_elapsed_ms_) : 0ULL;
    last_step_elapsed_ms_ = elapsed_ms;
    sim_clock_ms_ += step_delta_ms;
    const uint64_t lifetime_ms = lifetime_offset_ms_ + elapsed_ms;
    current_sim_ms_.store(sim_clock_ms_, std::memory_order_relaxed);
    current_lifetime_ms_.store(lifetime_ms, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.tick += 1ULL;
        metrics_.lifetime_ms = lifetime_ms;
    }

    law_reg_->advance_ramps(lifetime_ms);
    // AUD-V4-030: Tick ModulationController even when idle (so TEMPORARY_OVERRIDE expires during silence)
    if (lifetime_ms >= last_mod_tick_ms_ + 100ULL) {
        CognitiveDrives drives;
        drives.activity_rate = 0.0f;
        drives.mode_dispersion = disp_ema_;
        drives.residual_err = pred_err_ema_.load(std::memory_order_relaxed);
        drives.recall_gain = recall_hit_ema_;
        drives.inquiry_rate = inquiry_rate_ema_;
        drives.overload_rate = overload_ema_;
        mod_ctrl_->update(lifetime_ms, drives, last_rel_seq_, metrics_.in_silence);
        last_mod_tick_ms_ = lifetime_ms;
    }
    // Poll & finalize completed in-flight async GPU/CPU batches in strict submission order
    // so completed steps settle before new world ingress or S4 WAITING_FOR_ORGAN transitions!
    while (!inflight_order_.empty()) {
        const uint32_t s = inflight_order_.front();
        auto& slot_fb = inflight_[s];
        if (!slot_fb.active) {
            inflight_order_.pop_front();
            continue;
        }
        bool done = false;
        const auto t_poll0 = std::chrono::steady_clock::now();
        bool poll_ok = backend_->poll_batch_async(slot_fb.handle, done, slot_fb.outs.data(), &slot_fb.stats, err);
        const double poll_dt = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_poll0).count();
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.poll_wait_ms += poll_dt;
        }
        if (!poll_ok) {
            slab_store_->release_batch_leases(slot_fb.leases);
            release_inflight_slot_reservations(s);
            slot_fb.active = false;
            inflight_order_.pop_front();
            return false;
        }
        if (!done) break;  // preserve strict submission-order finalization
        release_inflight_slot_reservations(s);
        inflight_order_.pop_front();
        finalize_inflight_batch(slot_fb, lifetime_ms, err);
    }

    // Drain ALL pending async ModelPackage uploads onto backend only when no batch is in-flight
    // so (a) slots are never overwritten mid-flight and (b) newly allocated/evicted specialist slots
    // are resident before batch prep routes any item to them.
    if (!has_any_inflight()) {
        publish_pending_models_if_idle();
    }

    // Refresh silence window state BEFORE draining/evaluating S4 so outward actions/E0
    // and external semantic queries are strictly suppressed on the very first tick of silence.
    bool in_sil_now = false;
    {
        in_sil_now = (c02_world_ && c02_world_->loaded())
                         ? c02_world_->in_silence_window(sim_clock_ms_)
                         : world_->in_silence_window(sim_clock_ms_);
        if (cfg_.c08_self_dev &&
            ((last_real_obs_sim_ms_ > 0ULL && sim_clock_ms_ > last_real_obs_sim_ms_ + 4000ULL) ||
             (last_real_obs_lifetime_ms_ > 0ULL && lifetime_ms > last_real_obs_lifetime_ms_ + 4000ULL))) {
            // C08/E1: Intrinsic end-of-corpus or restored-individual silence detection (same-domain physical clock;
            // never triggers at birth because both watermarks are 0ULL until a genuine real observation occurs!)
            in_sil_now = true;
        }
        if (organ_hub_) organ_hub_->set_external_queries_enabled(!in_sil_now);
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.in_silence = in_sil_now;
    }

    // Drain any already-completed OrganHub responses before ingesting new future observations
    step_s4_organs_and_initiative(lifetime_ms, {});
    ingest_world_packets(lifetime_ms, err);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        if (metrics_.observed_ingested > last_obs_ingested_count_) {
            last_obs_ingested_count_ = metrics_.observed_ingested;
            last_real_obs_sim_ms_ = sim_clock_ms_;
            last_real_obs_lifetime_ms_ = lifetime_ms;
        }
    }
    if (!cfg_.organ_hints_jsonl.empty()) {
        if (!in_sil_now) {
            ingest_organ_hints_step(lifetime_ms);
        } else {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.organ_hints_silence_suppressed += 1ULL;
        }
    }

    // AUD-V4-030: Publish DeficitLaneAllocator budgets from current modulation snapshot
    {
        const ModulationSnapshot smod = mod_ctrl_->snapshot();
        const uint64_t rdv_drops = rdv_index_ ? rdv_index_->visits_dropped() : 0;
        const uint64_t drop_delta = (rdv_drops >= prev_rdv_dropped_) ? (rdv_drops - prev_rdv_dropped_) : 0;
        prev_rdv_dropped_ = rdv_drops;
        size_t obs_q_sz = 0;
        { std::lock_guard<std::mutex> qlk(obs_q_mu_); obs_q_sz = obs_evidence_q_.size(); }
        lane_alloc_->set_lane_ready(static_cast<size_t>(RuntimeLane::PROPAGATION), cfg_.batch_target, 1.0f);
        lane_alloc_->set_lane_ready(static_cast<size_t>(RuntimeLane::INDEX), 64u, drop_delta > 0 ? 1.5f : 1.0f);
        lane_alloc_->set_lane_ready(static_cast<size_t>(RuntimeLane::EVIDENCE_LEARN),
                                    static_cast<uint32_t>(std::max<size_t>(8u, obs_q_sz)), 1.0f);
        lane_alloc_->set_lane_ready(static_cast<size_t>(RuntimeLane::RECALL_REVIVAL), 4u, 1.0f);
        if (drop_delta > 0) {
            lane_alloc_->record_lane_dropped(static_cast<size_t>(RuntimeLane::INDEX), drop_delta);
        }
        lane_alloc_->grant_all(smod, 128u);
        const float w_prop = v4_clamp(lane_alloc_->effective_weight(static_cast<size_t>(RuntimeLane::PROPAGATION), smod), 0.25f, 2.0f);
        const float w_idx  = v4_clamp(lane_alloc_->effective_weight(static_cast<size_t>(RuntimeLane::INDEX), smod), 0.25f, 2.0f);
        const float w_lrn  = v4_clamp(lane_alloc_->effective_weight(static_cast<size_t>(RuntimeLane::EVIDENCE_LEARN), smod), 0.25f, 2.0f);
        const float w_rev  = v4_clamp(lane_alloc_->effective_weight(static_cast<size_t>(RuntimeLane::RECALL_REVIVAL), smod), 0.25f, 2.0f);
        lane_prop_budget_.store(static_cast<uint32_t>(v4_clamp(static_cast<float>(cfg_.batch_target) * w_prop, 4.0f, static_cast<float>(cfg_.batch_target * 2u))), std::memory_order_relaxed);
        lane_idx_budget_.store(static_cast<uint32_t>(v4_clamp(64.0f * w_idx, 16.0f, 128.0f)), std::memory_order_relaxed);
        lane_learn_budget_.store(static_cast<uint32_t>(v4_clamp(32.0f * w_lrn, 8.0f, 64.0f)), std::memory_order_relaxed);
        lane_revive_budget_.store(static_cast<uint32_t>(v4_clamp(2.0f * w_rev, 1.0f, 4.0f)), std::memory_order_relaxed);
    }

    // Fair round-robin due-time frontier selection (suppressed during silence if endogenous prop inhibited)
    const bool suppress_endogenous = metrics_.in_silence && inhibit_endogenous_prop_.load(std::memory_order_relaxed);
    if (metrics_.in_silence && !suppress_endogenous &&
        (cfg_.enable_silence_consolidation || cfg_.silence_sham_replay)) {
        run_silence_consolidation_step(lifetime_ms);
    }
    const uint32_t max_slots = (cfg_.enable_overlap && cfg_.backend_name != "cpu") ? kMaxInFlightSlots : 1u;
    uint32_t free_slot = kMaxInFlightSlots;
    if (inflight_order_.size() < max_slots &&
        (!has_any_inflight() || !has_pending_model_uploads())) {
        // Safe tiny-slab backpressure: before admitting a second overlapping slot, ensure
        // at least one slab is unleased/available (or output_slab_id_ has headroom) so
        // ordered commit of slot 0 can never starve for write capacity.
        bool slab_headroom_ok = true;
        if (has_any_inflight()) {
            uint32_t unleased_non_active = 0u;
            SlabHeader osh{};
            bool out_has_room = slab_store_->get_slab_header(output_slab_id_, osh) &&
                                (osh.valid_len + cfg_.batch_target * 2u <= cfg_.rows_per_slab);
            if (!out_has_room) {
                for (uint32_t sid = 0u; sid < cfg_.n_slabs; ++sid) {
                    if (sid == active_write_slab_ || sid == output_slab_id_) continue;
                    SlabHeader sh{};
                    if (slab_store_->get_slab_header(sid, sh) && sh.active_leases == 0u) {
                        ++unleased_non_active;
                    }
                }
                slab_headroom_ok = (unleased_non_active >= 2u);
            }
        }
        if (slab_headroom_ok) {
            for (uint32_t s = 0u; s < max_slots; ++s) {
                if (!inflight_[s].active) { free_slot = s; break; }
            }
        }
    }
    if (free_slot < kMaxInFlightSlots && !suppress_endogenous &&
        !lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::PROPAGATION))) {
        const auto t_prep0 = std::chrono::steady_clock::now();
        auto& due_idx = due_idx_scratch_;
        due_idx.clear();
        uint32_t cnt_del = 0, cnt_pk = 0, cnt_wt = 0, cnt_rdy = 0;
        uint32_t inflight_items = 0u;
        uint32_t eff_budget = 0u;
        const bool cmod_prio_on = (significance_field_ && significance_field_->enabled());
        struct ReadyCandMeta {
            size_t   idx;
            ActId    head_act_id;
            PhysHint head_hint;
            uint32_t time_domain_id;
            uint8_t  scope_kind;
            float    fair;
        };
        std::vector<ReadyCandMeta> ready_cands;
        size_t n_frontiers_snap = 0u;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            archive_parked_frontiers_locked();
            const size_t n = frontiers_.size();
            n_frontiers_snap = n;
            cnt_pk = static_cast<uint32_t>(dormant_frontiers_.size());
            const uint32_t base_budget = lane_prop_budget_.load(std::memory_order_relaxed);
            for (uint32_t s = 0u; s < kMaxInFlightSlots; ++s) {
                if (inflight_[s].active) inflight_items += inflight_[s].desc.ready_count;
            }
            // Strictly respect M6-derived lane propagation budget (never inflate beyond base_budget).
            eff_budget = (base_budget > inflight_items) ? (base_budget - inflight_items) : 0u;
            // Preserve double-buffered CPU/GPU overlap when M6 grants >= 8 items across 2 slots!
            if (cfg_.adaptive_microbatch && max_slots > 1u && inflight_items == 0u && eff_budget >= 8u) {
                eff_budget = std::max<uint32_t>(4u, (eff_budget + 1u) / 2u);
            }
            if (cmod_prio_on) ready_cands.reserve(n);
            for (size_t off = 0; off < n; ++off) {
                const size_t idx = (sched_cursor_ + off) % n;
                const auto& fd = frontiers_[idx];
                if (fd.status == FrontierStatus::PARKED) { ++cnt_pk; continue; }
                if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) { ++cnt_wt; continue; }
                if (fd.status == FrontierStatus::READY ||
                    (fd.status == FrontierStatus::DELAYED && fd.due_lifetime_ms <= lifetime_ms)) {
                    if (fd.traj_id.valid() &&
                        inflight_traj_keys_.find(hash_logical_id(fd.traj_id.id)) != inflight_traj_keys_.end()) {
                        continue;
                    }
                    ++cnt_rdy;
                    if (cmod_prio_on) {
                        const float fair = 1.0f - static_cast<float>(off) / static_cast<float>(std::max<size_t>(1u, n));
                        ready_cands.push_back(ReadyCandMeta{idx, fd.head_act_id, fd.head_hint, fd.time_domain_id, fd.scope_kind, fair});
                    } else {
                        if (due_idx.size() < eff_budget) due_idx.push_back(idx);
                    }
                } else {
                    ++cnt_del;
                }
            }
        }
        // PI Advisory: Batched SignificanceField priority evaluation OUTSIDE frontiers_mu_!
        if (cmod_prio_on && !ready_cands.empty() && eff_budget > 0u) {
            const size_t rc = ready_cands.size();
            std::vector<float> z_batch(rc * V4_DIM, 0.0f);
            std::vector<uint32_t> td_batch(rc, 1u);
            std::vector<uint8_t> sk_batch(rc, 0u);
            std::vector<uint8_t> valid_z(rc, 0u);
            for (size_t k = 0; k < rc; ++k) {
                td_batch[k] = ready_cands[k].time_domain_id;
                sk_batch[k] = ready_cands[k].scope_kind;
                if (slab_store_->resolve_occurrence(ready_cands[k].head_act_id, ready_cands[k].head_hint,
                                                    z_batch.data() + k * V4_DIM) == ResolveStatus::EXACT) {
                    valid_z[k] = 1u;
                }
            }
            std::vector<float> sig_prios(rc, 0.0f);
            significance_field_->query_frontier_priority_batch(
                z_batch.data(), td_batch.data(), sk_batch.data(), rc, sig_prios.data());
            std::vector<std::pair<float, size_t>> cmod_ready_cand;
            cmod_ready_cand.reserve(rc);
            for (size_t k = 0; k < rc; ++k) {
                const float sp = valid_z[k] ? sig_prios[k] : 0.0f;
                cmod_ready_cand.push_back({0.80f * sp + 0.20f * ready_cands[k].fair, ready_cands[k].idx});
            }
            const size_t top_first_rr = cmod_ready_cand[0].second;
            std::stable_sort(cmod_ready_cand.begin(), cmod_ready_cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            if (cmod_ready_cand[0].second != top_first_rr) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.cmod_priority_reorders += 1ULL;
            }
            for (size_t k = 0; k < cmod_ready_cand.size() && due_idx.size() < eff_budget; ++k) {
                due_idx.push_back(cmod_ready_cand[k].second);
            }
        }
        if (!due_idx.empty()) sched_cursor_ = (due_idx.back() + 1u) % std::max<size_t>(1u, n_frontiers_snap);
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.active_frontiers = static_cast<uint32_t>(due_idx.size());
            metrics_.delayed_frontiers = cnt_del;
            metrics_.parked_frontiers = cnt_pk;
            metrics_.waiting_frontiers = cnt_wt;
            metrics_.ready_breadth = cnt_rdy;
            metrics_.ready_queue_depth = cnt_rdy;
            record_ready_queue_sample(cnt_rdy);
        }

        // Honest idle decomposition when no batch is launched on this step:
        // Distinguish GPU/in-flight reservation wait (inflight_items > 0) from genuine cognitive quiet!
        if (due_idx.empty()) {
            const uint64_t now_w = wall_ms_now();
            if (has_last_step_idle_wall_ && now_w >= last_step_idle_wall_ms_) {
                const double dt = static_cast<double>(now_w - last_step_idle_wall_ms_);
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.idle_ms += dt;
                if (inflight_items > 0u) {
                    metrics_.inflight_wait_ms += dt;
                } else if (cnt_wt > 0 && cnt_rdy == 0) {
                    metrics_.organ_wait_ms += dt;
                } else if (cnt_rdy == 0) {
                    metrics_.no_ready_work_ms += dt;
                } else {
                    metrics_.stall_ms += dt;
                }
            }
            last_step_idle_wall_ms_ = now_w;
            has_last_step_idle_wall_ = true;
        } else {
            has_last_step_idle_wall_ = false;
        }

        if (!due_idx.empty()) {
            const ModulationSnapshot mod = mod_ctrl_->snapshot();
            // AUD-V4-029: uniform hash draw u01(batch_id, family_id) for all registered law families!
            const LawProfileDesc* routed = law_reg_->sample_route(
                LawFamily::PREDICTION, next_batch_id_, lifetime_ms, hash_u01(next_batch_id_, 1ULL));
            const LawProfileDesc* routed_ctx = law_reg_->sample_route(
                LawFamily::CONTEXT, next_batch_id_, lifetime_ms, hash_u01(next_batch_id_, 2ULL));
            const LawProfileDesc* routed_sel = law_reg_->sample_route(
                LawFamily::SELECTION, next_batch_id_, lifetime_ms, hash_u01(next_batch_id_, 3ULL));
            const LawProfileDesc* routed_cad = law_reg_->sample_route(
                LawFamily::CADENCE, next_batch_id_, lifetime_ms, hash_u01(next_batch_id_, 4ULL));
            (void)routed_cad;
            PredLaw batch_pred = routed ? static_cast<PredLaw>(routed->impl_id) : cfg_.pred_law;
            ContextLaw batch_ctx = routed_ctx ? static_cast<ContextLaw>(routed_ctx->impl_id) : cfg_.context_law;
            SelLaw batch_sel = routed_sel ? static_cast<SelLaw>(routed_sel->impl_id) : cfg_.sel_law;
            if (ctx_builder_) {
                auto cbc = ctx_builder_->config();
                cbc.law = batch_ctx;
                cbc.t1_hab_boost = cfg_.t1_hab_boost;
                cbc.a1_admit_threshold = cfg_.a1_admit_threshold;
                cbc.enable_cold_recall = cfg_.enable_cold_recall;
                cbc.ablate_history = cfg_.ablate_history;
                cbc.ablate_context = cfg_.ablate_context;
                cbc.ablate_relations = cfg_.ablate_relations;
                cbc.ablate_epistemic = cfg_.ablate_epistemic;
                cbc.ablate_scope = cfg_.ablate_scope;
                cbc.ablate_multiscale_time = cfg_.ablate_multiscale_time;
                cbc.c03_endogenous_p1 = cfg_.c03_endogenous_p1;
                cbc.c03_protect_assoc_slots = cfg_.c03_protect_assoc_slots;
                ctx_builder_->set_config(cbc);
            }
            // Capture ONE immutable generation-consistent model snapshot for the entire batch
            const ModelBankSnapshot dispatch_snap = snapshot_published_models();
            std::shared_ptr<const ModelPackage> base_pkg_check = dispatch_snap.route_for_regime(0ULL);
            if ((batch_pred == PredLaw::P2A || batch_pred == PredLaw::P2B) && !base_pkg_check) {
                batch_pred = PredLaw::P1;
            }
            auto rdv_snap = rdv_index_->snapshot();
            auto evid_view = matcher_->evidence_view();
            auto scope_view = scope_store_ ? scope_store_->snapshot() : nullptr;
            auto rel_view = relation_store_ ? relation_store_->snapshot() : nullptr;
            auto interp_view = revision_store_ ? revision_store_->snapshot() : nullptr;

            // Reuse scratch vector capacities across batches (zero per-batch heap churn)
            InFlightBatch& cur_fb = inflight_[free_slot];
            cur_fb.active = false;
            cur_fb.handle = AsyncBatchHandle{};
            cur_fb.out_slab_id = V4_NO_SLOT;
            cur_fb.out_offset = 0;
            cur_fb.stats = BatchProfileStats{};
            cur_fb.frontier_indices.assign(due_idx.begin(), due_idx.end());
            cur_fb.items.resize(due_idx.size());
            cur_fb.wms.resize(due_idx.size());
            cur_fb.recipes.resize(due_idx.size());
            cur_fb.ctx_sigs.resize(due_idx.size());
            cur_fb.model_pkgs.assign(due_idx.size(), nullptr);
            cur_fb.f1_bases.resize(due_idx.size());
            cur_fb.has_f1_base.assign(due_idx.size(), 0u);
            cur_fb.outs.resize(due_idx.size());
            cur_fb.leases.clear();
            auto& ref_slabs = ref_slabs_scratch_;
            ref_slabs.clear();

            const uint32_t staging_slot = free_slot;
            const uint32_t staging_slab = slab_store_->begin_summary_staging(staging_slot);

            // Hoist batch-invariant lookups outside per-frontier loop (avoids 32 KiB+ GeometryProfile copy,
            // repeated A1 map sort/copy, and empty warm/cold catalog locks per frontier).
            uint64_t batch_a1_wm = 0;
            std::vector<ActivePrimedCandidate> batch_a1_primed;
            if (assoc_store_->config().enable_a1) {
                batch_a1_primed = assoc_store_->publish_active_primed(lifetime_ms, 8u, &batch_a1_wm);
            }
            const bool batch_has_warm = slab_store_->warm_count() > 0u;
            const bool batch_has_cold = cfg_.enable_cold_recall && (slab_store_->cold_count() > 0u);

            MultiRouteInput mri{};
            mri.now_ms = lifetime_ms;
            mri.summary_staging_slot = (staging_slab != V4_NO_SLOT) ? staging_slot : V4_NO_SLOT;
            mri.mod = mod;
            mri.geom_ptr = &geom_;
            mri.rdv_snap = rdv_snap;
            mri.evid_view = evid_view;
            mri.scope_view = scope_view;
            mri.rel_view = rel_view;
            mri.interp_view = interp_view;
            mri.pre_published_a1 = assoc_store_->config().enable_a1 ? &batch_a1_primed : nullptr;
            mri.pre_published_a1_wm = batch_a1_wm;
            mri.has_warm_entries = batch_has_warm;
            mri.has_cold_entries = batch_has_cold;
            mri.a2_key.role = OccRole::IMAGINED;
            mri.a2_key.space_id = geom_.key.space_id;

            // Pre-resolve frontier descriptors, regime keys, and z_head once, then run parallel
            // batched warm/cold catalog search ONCE per batch, followed by parallel context prep.
            const auto ts_zh0 = std::chrono::steady_clock::now();
            const size_t n_due = due_idx.size();
            std::vector<FrontierDesc> batch_fds(n_due);
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (size_t bi = 0; bi < n_due; ++bi) batch_fds[bi] = frontiers_[due_idx[bi]];
            }
            std::vector<uint64_t> batch_rks(n_due, 0ULL);
            std::vector<float> batch_z_heads(n_due * V4_DIM, 0.0f);
            for (size_t bi = 0; bi < n_due; ++bi) {
                batch_rks[bi] = lookup_regime_key(batch_fds[bi].track_hint, batch_fds[bi].traj_id);
                float* zh = batch_z_heads.data() + bi * V4_DIM;
                if (slab_store_->resolve_occurrence(batch_fds[bi].head_act_id, batch_fds[bi].head_hint, zh) != ResolveStatus::EXACT) {
                    std::memset(zh, 0, sizeof(float) * V4_DIM);
                }
            }
            const auto ts_cat0 = std::chrono::steady_clock::now();
            auto chunk_runner = [this](size_t total, const std::function<void(size_t, size_t)>& fn) {
                this->parallel_for_chunks(total, fn);
            };
            std::vector<std::vector<ColdWindowSummary>> batch_cold_hits;
            std::vector<std::vector<WarmWindowEntry>> batch_warm_hits;
            if (batch_has_cold) {
                if (cfg_.enable_stale_cache) {
                    batch_cold_hits.resize(n_due);
                    std::vector<size_t> miss_idx;
                    miss_idx.reserve(n_due);
                    std::vector<float> miss_z;
                    miss_z.reserve(n_due * V4_DIM);
                    for (size_t bi = 0; bi < n_due; ++bi) {
                        const float* zh = batch_z_heads.data() + bi * V4_DIM;
                        const uint64_t tkey = hash_logical_id(batch_fds[bi].traj_id.id);
                        auto it = traj_cold_cache_.find(tkey);
                        bool hit = false;
                        if (it != traj_cold_cache_.end()) {
                            auto& ent = it->second;
                            if (ent.geom.compatible(geom_.key) &&
                                ent.reuse_count < 4u &&
                                lifetime_ms >= ent.cached_ms &&
                                (lifetime_ms - ent.cached_ms) < 250ULL &&
                                v4_vec_dot(zh, ent.z_head, V4_DIM) >= 0.94f) {
                                batch_cold_hits[bi] = ent.hits;
                                ent.reuse_count += 1u;
                                hit = true;
                            }
                        }
                        if (!hit) {
                            miss_idx.push_back(bi);
                            miss_z.insert(miss_z.end(), zh, zh + V4_DIM);
                        }
                    }
                    if (!miss_idx.empty()) {
                        std::vector<std::vector<ColdWindowSummary>> miss_hits;
                        slab_store_->query_cold_catalog_batch(miss_z.data(), static_cast<uint32_t>(miss_idx.size()),
                                                              lifetime_ms, 4u, miss_hits, &geom_.key, chunk_runner,
                                                              cfg_.exact_cold_scan);
                        if (traj_cold_cache_.size() > 512u) traj_cold_cache_.clear();
                        for (size_t mi = 0; mi < miss_idx.size(); ++mi) {
                            const size_t bi = miss_idx[mi];
                            const uint64_t tkey = hash_logical_id(batch_fds[bi].traj_id.id);
                            auto& ent = traj_cold_cache_[tkey];
                            std::memcpy(ent.z_head, batch_z_heads.data() + bi * V4_DIM, sizeof(ent.z_head));
                            ent.geom = geom_.key;
                            ent.cached_ms = lifetime_ms;
                            ent.reuse_count = 0u;
                            ent.hits = miss_hits[mi];
                            batch_cold_hits[bi] = std::move(miss_hits[mi]);
                        }
                    }
                } else {
                    slab_store_->query_cold_catalog_batch(batch_z_heads.data(), static_cast<uint32_t>(n_due),
                                                          lifetime_ms, 4u, batch_cold_hits, &geom_.key, chunk_runner,
                                                          cfg_.exact_cold_scan);
                }
            }
            if (batch_has_warm && !batch_has_cold) {
                slab_store_->query_warm_catalog_batch(batch_z_heads.data(), static_cast<uint32_t>(n_due),
                                                      lifetime_ms, 4u, batch_warm_hits, &geom_.key, chunk_runner);
            }
            const auto ts_ctx0 = std::chrono::steady_clock::now();

            struct ItemPrepCounts {
                uint32_t a1_merged = 0;
                uint32_t a3_merged = 0;
                uint32_t cold_recalls = 0;
                uint32_t rel_hits = 0;
                uint32_t rev_hits = 0;
                uint32_t p1_scope_rej = 0;
                uint32_t endo_p1 = 0;
                uint32_t ast_hits = 0;
            };
            std::vector<ItemPrepCounts> prep_counts(n_due);
            const uint64_t batch_last_rel_seq = last_rel_seq_;
            const bool ast_on = (activity_silent_ && activity_silent_->enabled());

            parallel_for_chunks(n_due, [&](size_t beg, size_t end) {
                MultiRouteInput local_mri = mri;
                for (size_t bi = beg; bi < end; ++bi) {
                    const FrontierDesc& fd = batch_fds[bi];
                    const uint64_t item_rk = batch_rks[bi];
                    std::shared_ptr<const ModelPackage> item_model_pkg =
                        dispatch_snap.route_for_regime(item_rk);
                    local_mri.frontier = fd;
                    local_mri.frontier_scope_id = fd.scope_id;
                    local_mri.frontier_time_domain_id = fd.time_domain_id ? fd.time_domain_id : 1u;
                    local_mri.horizon_time_domain_id = local_mri.frontier_time_domain_id;
                    local_mri.regime_key = item_rk;
                    local_mri.model_pkg = item_model_pkg;
                    local_mri.head_time_ms = fd.head_source_time_ms;
                    local_mri.head_release_seq = fd.head_release_seq;
                    std::memcpy(local_mri.z_head, batch_z_heads.data() + bi * V4_DIM, sizeof(local_mri.z_head));
                    local_mri.pre_queried_cold = (!batch_cold_hits.empty()) ? &batch_cold_hits[bi] : nullptr;
                    local_mri.pre_queried_warm = (!batch_warm_hits.empty()) ? &batch_warm_hits[bi] : nullptr;
                    local_mri.ctx_sig_hash = compute_ctx_sig(local_mri.z_head, nullptr, fd.last_role, 0, 0);
                    local_mri.a2_key.ordered_fp = local_mri.ctx_sig_hash;

                    auto cbo = ctx_builder_->build_multi_route(local_mri, *traj_hist_, *grp_hist_,
                                                               *slab_store_, *assoc_store_, *a3_store_, *disp_store_);
                    cur_fb.items[bi] = cbo.item;
                    cur_fb.wms[bi] = cbo.watermarks;
                    cur_fb.recipes[bi] = cbo.recipe;
                    cur_fb.recipes[bi].regime_key = item_rk;
                    cur_fb.ctx_sigs[bi] = local_mri.ctx_sig_hash;
                    cur_fb.model_pkgs[bi] = item_model_pkg;

                    auto& pc_out = prep_counts[bi];
                    if (ast_on) {
                        float ast_z[V4_DIM]{};
                        float ast_str = 0.0f;
                        uint64_t ast_wm = 0ULL;
                        if (activity_silent_->query_continuation(local_mri.z_head, fd.time_domain_id, fd.scope_kind,
                                                                 ast_z, ast_str, &ast_wm) &&
                            ast_wm <= batch_last_rel_seq) {
                            uint32_t slot_k = V4_P1_MAX_CANDS - 1u;
                            for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                                if (!cur_fb.items[bi].p1_candidates[k].valid) { slot_k = k; break; }
                            }
                            P1CandidateItem& pc = cur_fb.items[bi].p1_candidates[slot_k];
                            pc = P1CandidateItem{};
                            pc.valid = 1u;
                            pc.scope_compatible = 1u;
                            pc.domain_compatible = 1u;
                            pc.dt_ms = local_mri.horizon_ms > 50.0f ? local_mri.horizon_ms : 100.0f;
                            pc.score = v4_clamp(0.55f + 0.35f * ast_str, 0.0f, 1.0f);
                            std::memcpy(pc.z_inline, local_mri.z_head, sizeof(pc.z_inline));
                            std::memcpy(pc.y_inline, ast_z, sizeof(pc.y_inline));
                            cur_fb.items[bi].p1_dt_ms[slot_k] = pc.dt_ms;
                            cur_fb.items[bi].a1_priming[slot_k] = ast_str;
                            if (ast_wm > cur_fb.wms[bi].a3_seq) cur_fb.wms[bi].a3_seq = ast_wm;
                            if (ast_wm > cur_fb.recipes[bi].max_public_release_seq) {
                                cur_fb.recipes[bi].max_public_release_seq = ast_wm;
                            }
                            pc_out.ast_hits = 1u;
                        }
                    }
                    if (cbo.has_f1_base) {
                        std::memcpy(cur_fb.f1_bases[bi].data(), cbo.f1_base, sizeof(cbo.f1_base));
                        cur_fb.has_f1_base[bi] = 1u;
                    } else {
                        cur_fb.has_f1_base[bi] = 0u;
                    }
                    pc_out.a1_merged = cbo.a1_merged_count;
                    pc_out.a3_merged = cbo.a3_merged_count;
                    pc_out.cold_recalls = cbo.cold_recalls;
                    pc_out.rel_hits = cbo.relation_route_hits;
                    pc_out.rev_hits = cbo.revision_route_hits;
                    pc_out.p1_scope_rej = cbo.p1_scope_rejected;
                    pc_out.endo_p1 = cbo.endogenous_p1_candidates;
                }
            });
            const auto ts_sig0 = std::chrono::steady_clock::now();

            // Wave 4 (PI Advisory): Batched SignificanceField evaluation under a SINGLE shared_lock!
            uint64_t batch_xrdv_hits = 0ULL;
            uint64_t batch_xsig_hits = 0ULL;
            if (significance_field_ && significance_field_->enabled() && n_due > 0u) {
                std::vector<uint32_t> sig_tds(n_due, 1u);
                std::vector<uint8_t> sig_sks(n_due, 0u);
                for (size_t bi = 0; bi < n_due; ++bi) {
                    sig_tds[bi] = batch_fds[bi].time_domain_id;
                    sig_sks[bi] = batch_fds[bi].scope_kind;
                }
                std::vector<uint8_t> sig_valid(n_due, 0u);
                std::vector<float> sig_zs(n_due * V4_DIM, 0.0f);
                std::vector<float> sig_strs(n_due, 0.0f);
                std::vector<float> sig_biases(n_due, 0.0f);
                std::vector<uint64_t> sig_wms(n_due, 0ULL);
                std::vector<uint8_t> sig_from_ep(n_due, 0u);
                // Wave 5: Adaptive GPU/CPU batched SignificanceField dispatch!
                // When CUDA device-resident SignificanceField is available and all items share
                // the primary bank (td=1, sb=1), sync versioned snapshot ONLY on version change
                // (zero per-batch matrix transfers!) and execute warp-uniform kernel on GPU!
                bool ran_gpu_sig = false;
                if (backend_ && backend_->supports_device_sig() &&
                    significance_field_->mode() == SigLawMode::META_AUTO &&
                    !cfg_.c09_func_geom &&
                    cfg_.c06_disp_law != DispositionLaw::SHAM_DISP && n_due >= 8u) {
                    bool all_primary_bank = true;
                    for (size_t bi = 0; bi < n_due; ++bi) {
                        const uint32_t td = sig_tds[bi] ? sig_tds[bi] : 1u;
                        if (td != 1u || SignificanceField::scope_bucket_of(sig_sks[bi]) != 1u) {
                            all_primary_bank = false;
                            break;
                        }
                    }
                    if (all_primary_bank) {
                        // Wave 6: Controlled snapshot staleness (default 100ms, override V4_GPU_SIG_STALE_MS=0)
                        // Avoids re-uploading ~265 KiB DeviceSigBankSnapshot on every minor write!
                        static const uint64_t kStaleMs = []() -> uint64_t {
                            const char* e = std::getenv("V4_GPU_SIG_STALE_MS");
                            return e ? static_cast<uint64_t>(std::strtoull(e, nullptr, 10)) : 100ULL;
                        }();
                        const uint64_t cur_ver = significance_field_->bank_version();
                        const bool within_stale = (last_gpu_sig_ver_ != 0ULL) &&
                                                  (cur_ver == last_gpu_sig_ver_ ||
                                                   (kStaleMs > 0ULL && lifetime_ms < last_gpu_sig_sync_ms_ + kStaleMs));
                        bool snap_ok = within_stale;
                        if (!snap_ok) {
                            if (significance_field_->export_device_snapshot(1u, 1u, gpu_sig_snap_scratch_) &&
                                backend_->sync_sig_bank_snapshot(gpu_sig_snap_scratch_, nullptr)) {
                                last_gpu_sig_ver_ = cur_ver;
                                last_gpu_sig_sync_ms_ = lifetime_ms;
                                gpu_sig_uploads_ += 1ULL;
                                gpu_sig_upload_bytes_ += sizeof(DeviceSigBankSnapshot);
                                snap_ok = true;
                            }
                        }
                        if (snap_ok) {
                            std::vector<DeviceSigQueryResult> dev_out(n_due);
                            if (backend_->eval_sig_batch_device(batch_z_heads.data(),
                                                                static_cast<uint32_t>(n_due),
                                                                metrics_.in_silence,
                                                                dev_out.data(), nullptr)) {
                                for (size_t bi = 0; bi < n_due; ++bi) {
                                    sig_valid[bi] = dev_out[bi].valid;
                                    if (dev_out[bi].valid) {
                                        std::memcpy(sig_zs.data() + bi * V4_DIM, dev_out[bi].out_z256, sizeof(float) * V4_DIM);
                                        sig_strs[bi] = dev_out[bi].out_strength;
                                        sig_biases[bi] = dev_out[bi].out_concern_bias;
                                        sig_wms[bi] = dev_out[bi].out_watermark;
                                        sig_from_ep[bi] = dev_out[bi].from_inquiry;
                                    }
                                }
                                ran_gpu_sig = true;
                            }
                        }
                    }
                }
                if (!ran_gpu_sig) {
                    // Parallel batched CPU fallback across prep_pool_ (shared_lock allows concurrent readers!)
                    parallel_for_chunks(n_due, [&](size_t beg, size_t end) {
                        if (end <= beg) return;
                        significance_field_->query_interpretation_batch(
                            batch_z_heads.data() + beg * V4_DIM,
                            sig_tds.data() + beg, sig_sks.data() + beg, end - beg,
                            metrics_.in_silence,
                            sig_valid.data() + beg, sig_zs.data() + beg * V4_DIM,
                            sig_strs.data() + beg, sig_biases.data() + beg,
                            sig_wms.data() + beg, sig_from_ep.data() + beg);
                    });
                }
                for (size_t bi = 0; bi < n_due; ++bi) {
                    if (!sig_valid[bi] || sig_wms[bi] > batch_last_rel_seq) continue;
                    uint32_t slot_k = V4_P1_MAX_CANDS - 1u;
                    for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                        if (!cur_fb.items[bi].p1_candidates[k].valid) { slot_k = k; break; }
                    }
                    P1CandidateItem& pc = cur_fb.items[bi].p1_candidates[slot_k];
                    pc = P1CandidateItem{};
                    pc.valid = 1u;
                    pc.scope_compatible = 1u;
                    pc.domain_compatible = 1u;
                    pc.dt_ms = cur_fb.items[bi].horizon_ms > 50.0f ? cur_fb.items[bi].horizon_ms : 100.0f;
                    // C10 (I90): Precision-weighted P1 candidate score when C09 active functional geometry is enabled
                    // so acquired bilinear/Meta-Phi operators can compete with stale prior-world RdvIndex hits!
                    const float fg_prec = (cfg_.c09_func_geom && !cfg_.c09_op_sham) ? (0.22f * v4_clamp(sig_strs[bi], 0.0f, 1.0f)) : 0.0f;
                    pc.score = v4_clamp(0.55f + 0.30f * sig_biases[bi] + fg_prec, 0.55f, 0.90f);
                    std::memcpy(pc.z_inline, batch_z_heads.data() + bi * V4_DIM, sizeof(pc.z_inline));
                    std::memcpy(pc.y_inline, sig_zs.data() + bi * V4_DIM, sizeof(pc.y_inline));
                    cur_fb.items[bi].p1_dt_ms[slot_k] = pc.dt_ms;
                    cur_fb.items[bi].a1_priming[slot_k] = v4_clamp(0.30f * sig_strs[bi] + 0.70f * sig_biases[bi], 0.0f, 1.2f);
                    cur_fb.items[bi].d1_disp_offset = v4_clamp(cur_fb.items[bi].d1_disp_offset + 0.35f * sig_biases[bi], -1.0f, 1.0f);
                    if (sig_wms[bi] > cur_fb.wms[bi].a3_seq) cur_fb.wms[bi].a3_seq = sig_wms[bi];
                    if (sig_wms[bi] > cur_fb.recipes[bi].max_public_release_seq) {
                        cur_fb.recipes[bi].max_public_release_seq = sig_wms[bi];
                    }
                    if (batch_fds[bi].track_hint != 0ULL && sig_from_ep[bi]) {
                        ++batch_xsig_hits;
                    }
                }
            }
            // Count reciprocal cross-stream retrieval across ALL P1 candidate slots (A1/A3/Rdv)
            if (!c05_epistemic_act_hashes_.empty()) {
                for (size_t bi = 0; bi < n_due; ++bi) {
                    if (batch_fds[bi].track_hint == 0ULL) continue;
                    for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                        const auto& pc = cur_fb.items[bi].p1_candidates[k];
                        if (!pc.valid) continue;
                        if ((pc.z_act_id.valid() && c05_epistemic_act_hashes_.count(hash_logical_id(pc.z_act_id.id))) ||
                            (pc.y_act_id.valid() && c05_epistemic_act_hashes_.count(hash_logical_id(pc.y_act_id.id)))) {
                            ++batch_xrdv_hits;
                            break;
                        }
                    }
                }
            }
            const auto ts_agg0 = std::chrono::steady_clock::now();
            if (batch_xrdv_hits > 0ULL || batch_xsig_hits > 0ULL) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.c05_cross_stream_rdv_hits += batch_xrdv_hits;
                metrics_.c05_cross_stream_sig_hits += batch_xsig_hits;
            }
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.prep_ctx_build_ms += std::chrono::duration<double, std::milli>(ts_sig0 - ts_ctx0).count();
                metrics_.prep_ctx_sig_ms += std::chrono::duration<double, std::milli>(ts_agg0 - ts_sig0).count();
            }
            uint64_t sum_a1 = 0, sum_a3 = 0, sum_cold = 0, sum_rel = 0, sum_rev = 0, sum_p1s = 0, sum_ep1 = 0, sum_ast = 0;
            for (size_t bi = 0; bi < n_due; ++bi) {
                const FrontierDesc& fd = batch_fds[bi];
                if (fd.last_role == OccRole::OBSERVED_REPORT && fd.track_hint != 0ULL && cur_fb.has_f1_base[bi]) {
                    auto it_tr = last_track_obs_.find(fd.track_hint);
                    if (it_tr != last_track_obs_.end() && it_tr->second.act_id == fd.head_act_id) {
                        std::memcpy(it_tr->second.base_f1, cur_fb.f1_bases[bi].data(), sizeof(it_tr->second.base_f1));
                        it_tr->second.recipe = cur_fb.recipes[bi];
                        it_tr->second.has_recipe = 1u;
                    }
                }
                const auto& pc_out = prep_counts[bi];
                sum_a1 += pc_out.a1_merged;
                sum_a3 += pc_out.a3_merged;
                sum_cold += pc_out.cold_recalls;
                sum_rel += pc_out.rel_hits;
                sum_rev += pc_out.rev_hits;
                sum_p1s += pc_out.p1_scope_rej;
                sum_ep1 += pc_out.endo_p1;
                sum_ast += pc_out.ast_hits;

                if (fd.head_hint.has_hint()) ref_slabs.push_back(fd.head_hint.slab_id);
                const auto& it = cur_fb.items[bi];
                for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                    if (it.slots[s].present && it.slots[s].hint.has_hint()) {
                        ref_slabs.push_back(it.slots[s].hint.slab_id);
                    }
                }
                for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                    const auto& pc = it.p1_candidates[k];
                    if (!pc.valid) continue;
                    if (pc.z_hint.has_hint()) ref_slabs.push_back(pc.z_hint.slab_id);
                    if (pc.y_hint.has_hint()) ref_slabs.push_back(pc.y_hint.slab_id);
                }
            }
            if (sum_a1 || sum_a3 || sum_cold || sum_rel || sum_rev || sum_p1s || sum_ep1 || sum_ast) {
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.a1_pre_shortlist_hits += sum_a1;
                metrics_.a3_pre_shortlist_hits += sum_a3;
                metrics_.cold_recalls += sum_cold;
                metrics_.relation_route_hits += sum_rel;
                metrics_.revision_route_hits += sum_rev;
                metrics_.p1_scope_rejected += sum_p1s;
                metrics_.endogenous_p1_candidates += sum_ep1;
                metrics_.ast_query_hits += sum_ast;
            }

            const auto ts_stg0 = std::chrono::steady_clock::now();
            if (staging_slab != V4_NO_SLOT) {
                uint32_t st_sid = V4_NO_SLOT, st_len = 0;
                uint64_t st_gen = 0;
                const ActId* st_ids = nullptr;
                const uint16_t* st_z = nullptr;
                if (slab_store_->get_summary_staging_upload(staging_slot, st_sid, st_gen, st_len, st_ids, st_z) &&
                    st_len > 0) {
                    std::lock_guard<std::mutex> ulk(backend_upload_mu_);
                    if (!backend_->upload_slab_meta_and_rows(st_sid, st_gen, st_len, 0u, st_len, st_ids, st_z, err)) {
                        return false;
                    }
                }
            }

            const auto ts_slb0 = std::chrono::steady_clock::now();
            const uint32_t need_out = static_cast<uint32_t>(due_idx.size()) * 2u;
            slab_store_->acquire_batch_leases(ref_slabs.data(), static_cast<uint32_t>(ref_slabs.size()), cur_fb.leases);

            LogicalId base_id;
            slab_store_->id_alloc().alloc_batch(need_out, base_id);

            cur_fb.desc = PreparedWorkQueueDescriptor{};
            cur_fb.desc.batch_id = next_batch_id_++;
            cur_fb.desc.ready_count = static_cast<uint32_t>(due_idx.size());
            cur_fb.desc.bucket_size = cur_fb.desc.ready_count;
            cur_fb.desc.batch_lifetime_ms = lifetime_ms;
            cur_fb.desc.law_profile_ref = routed ? routed->profile_id : prof_p1_;
            cur_fb.desc.pred_law = batch_pred;
            cur_fb.desc.sel_law = batch_sel;
            cur_fb.desc.feature_law = cfg_.feature_law;
            cur_fb.desc.tangent_control = cfg_.tangent_control ? 1u : 0u;
            cur_fb.desc.output_slab_id = V4_NO_SLOT;  // AUD-V4-020: publish compactly via host + async sync
            cur_fb.desc.output_row_offset = 0u;
            cur_fb.desc.output_capacity = need_out;
            cur_fb.desc.mod = mod;
            cur_fb.desc.batch_max_public_release_seq = last_rel_seq_;
            cur_fb.desc.reserved_id_ns_epoch = base_id.ns_epoch;
            cur_fb.desc.reserved_id_base_seq = base_id.local_seq;
            // Output slab capacity is obtained at ordered commit time in finalize_inflight_batch
            // so overlapping in-flight batches never overfill or race on a rotated write slab.
            cur_fb.out_slab_id = V4_NO_SLOT;
            cur_fb.out_offset = 0u;

            const auto t_prep1 = std::chrono::steady_clock::now();
            const double prep_dt = std::chrono::duration<double, std::milli>(t_prep1 - t_prep0).count();
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.prep_ms = prep_dt;
                metrics_.host_prep_ms += prep_dt;
                metrics_.prep_zhead_ms += std::chrono::duration<double, std::milli>(ts_cat0 - ts_zh0).count();
                metrics_.prep_catalog_ms += std::chrono::duration<double, std::milli>(ts_ctx0 - ts_cat0).count();
                metrics_.prep_ctx_ms += std::chrono::duration<double, std::milli>(ts_agg0 - ts_ctx0).count();
                metrics_.prep_agg_ms += std::chrono::duration<double, std::milli>(ts_stg0 - ts_agg0).count();
                metrics_.prep_staging_ms += std::chrono::duration<double, std::milli>(ts_slb0 - ts_stg0).count();
                metrics_.prep_slab_ms += std::chrono::duration<double, std::milli>(t_prep1 - ts_slb0).count();
            }

            if (backend_->submit_batch_async(cur_fb.desc, cur_fb.items.data(),
                                             cur_fb.leases.data(),
                                             static_cast<uint32_t>(cur_fb.leases.size()),
                                             cur_fb.handle, err)) {
                cur_fb.active = true;
                for (const auto& fd : batch_fds) {
                    if (fd.traj_id.valid()) inflight_traj_keys_.insert(hash_logical_id(fd.traj_id.id));
                }
                inflight_order_.push_back(free_slot);
                const bool routed_is_ramping =
                    (routed && routed->ramp_end_ms > routed->ramp_start_ms) ||
                    (routed_ctx && routed_ctx->ramp_end_ms > routed_ctx->ramp_start_ms) ||
                    (routed_sel && routed_sel->ramp_end_ms > routed_sel->ramp_start_ms);
                bool m6_nonzero = false;
                for (uint32_t mi = 0; mi < V4_M_DIM; ++mi) {
                    if (std::fabs(mod.m[mi]) > 1e-6f) { m6_nonzero = true; break; }
                }
                const uint32_t bsz = cur_fb.desc.ready_count;
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.submitted_items += bsz;
                record_batch_size_sample(bsz);
                if (routed_is_ramping) {
                    metrics_.law_ramp_batches_influenced += 1ULL;
                    metrics_.law_ramp_items_influenced += bsz;
                }
                if (m6_nonzero) {
                    metrics_.m6_mod_batches_influenced += 1ULL;
                    metrics_.m6_mod_items_influenced += bsz;
                }
            } else {
                slab_store_->release_batch_leases(cur_fb.leases);
                return false;
            }
        }
    }

    if (cfg_.ckpt_interval_ms > 0 && !ckpt_store_->dir().empty() &&
        lifetime_ms >= last_ckpt_ms_ + cfg_.ckpt_interval_ms) {
        enqueue_checkpoint_async(wall_ms_now(), false);
        last_ckpt_ms_ = lifetime_ms;
    }

    if (activity_silent_ && activity_silent_->enabled() &&
        !inhibit_endogenous_prop_.load(std::memory_order_relaxed) &&
        (last_ast_sweep_ms_ == 0ULL || lifetime_ms >= last_ast_sweep_ms_ + 100ULL)) {
        last_ast_sweep_ms_ = lifetime_ms;
        (void)activity_silent_->maybe_tension_sweep(lifetime_ms, last_rel_seq_);
    }

    if (significance_field_ && significance_field_->enabled() &&
        !inhibit_endogenous_prop_.load(std::memory_order_relaxed)) {
        bool run_sig_sweep = false;
        bool fast_lane_sweep = false;
        if (cfg_.c11_reflective) {
            // C11 (I105/B2): Work-driven real-time metabolism with per-bank eligibility!
            // Fast-lane sweeps dispatch ONLY on eligible quiet banks; gentle 100ms heartbeat maintains baseline C08/C09.
            const bool lawful = significance_field_->has_lawful_internal_work(lifetime_ms);
            if (lawful) {
                if (cfg_.c11_max_metabolic_hz == 0u) {
                    run_sig_sweep = true;
                    fast_lane_sweep = true;
                } else {
                    const uint64_t now_us = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count());
                    const uint64_t min_gap_us = 1000000ULL / static_cast<uint64_t>(cfg_.c11_max_metabolic_hz);
                    if (last_metabolic_sweep_us_ == 0ULL || now_us >= last_metabolic_sweep_us_ + min_gap_us) {
                        last_metabolic_sweep_us_ = now_us;
                        run_sig_sweep = true;
                        fast_lane_sweep = true;
                    }
                }
            } else {
                // Only count genuine earned quiet during silence (never conflate active sensory-intake gating!)
                {
                    std::lock_guard<std::mutex> qlk(stats_mu_);
                    if (metrics_.in_silence) metrics_.c11_earned_quiet_ticks += 1ULL;
                }
                // C12 (I126): Adaptive Earned-Quiet Heartbeat — when genuine novelty/structure has settled
                // for >60s in closed silence with zero lawful work, smoothly relax 10 Hz -> 1 Hz (zero churn, 10x cheaper!)
                uint64_t hb_ms = 100ULL;
                if (cfg_.c12_self_transform) {
                    const auto sfs = significance_field_->stats();
                    const uint64_t cur_struct = static_cast<uint64_t>(sfs.c09_bilin_ops) +
                                                static_cast<uint64_t>(sfs.c11_refl_bifurcations);
                    const uint64_t cur_obs = metrics_.observed_ingested;
                    if (sfs.c11_novel_consolidations != c12_last_seen_novel_ ||
                        cur_struct != c12_last_seen_struct_ || cur_obs != c12_last_seen_obs_ ||
                        c12_last_progress_ms_ == 0ULL) {
                        c12_last_seen_novel_ = sfs.c11_novel_consolidations;
                        c12_last_seen_struct_ = cur_struct;
                        c12_last_seen_obs_ = cur_obs;
                        c12_last_progress_ms_ = lifetime_ms;
                    } else if (metrics_.in_silence && lifetime_ms > c12_last_progress_ms_ + 180000ULL) {
                        hb_ms = 500ULL; // Gentle 2 Hz slow-timescale quiet (leaves I128 cross-era analogy viable without 10 Hz churn!)
                    }
                }
                if (last_sig_sweep_ms_ == 0ULL || lifetime_ms >= last_sig_sweep_ms_ + hb_ms) {
                    run_sig_sweep = true;
                }
            }
        } else if (last_sig_sweep_ms_ == 0ULL || lifetime_ms >= last_sig_sweep_ms_ + 100ULL) {
            run_sig_sweep = true;
        }
        if (run_sig_sweep) {
            last_sig_sweep_ms_ = lifetime_ms;
            auto rev = significance_field_->maybe_retrograde_sweep(lifetime_ms, last_rel_seq_, fast_lane_sweep);
            {
                std::lock_guard<std::mutex> mlk(stats_mu_);
                metrics_.c11_metabolic_sweeps += 1ULL;
            }
            if (rev.revived) {
                maybe_revive_dormant_endogenous(lifetime_ms, rev);
            }
        }
    }

    // Campaign 05 Wave 2: Live zero-oracle native epistemic inquiry via bounded LookChannel!
    if (cfg_.c05_inquiry_mode != C05InquiryMode::OFF &&
        c05_look_channel_ && c05_look_channel_->loaded() &&
        significance_field_ && significance_field_->enabled() &&
        has_last_c02_z_ &&
        !inhibit_endogenous_prop_.load(std::memory_order_relaxed) &&
        (last_c05_inquiry_ms_ == 0ULL || lifetime_ms >= last_c05_inquiry_ms_ + 500ULL)) {
        last_c05_inquiry_ms_ = lifetime_ms;
        auto prop = significance_field_->query_native_inquiry(lifetime_ms, 1u, 1u, last_rel_seq_);
        const bool do_inq = (cfg_.c05_inquiry_mode == C05InquiryMode::REACTIVE) ? true : prop.wants_to_inquire;
        if (do_inq) {
            const float* qvec = (cfg_.c05_inquiry_mode == C05InquiryMode::REACTIVE || !prop.wants_to_inquire)
                                    ? last_c02_z256_
                                    : prop.query_z256;
            const bool rand_pick = (cfg_.c05_inquiry_mode == C05InquiryMode::RANDOM);
            float obs_256[V4_DIM]{};
            bool sci_hit = false;
            if (c05_look_channel_->inspect(qvec, *significance_field_, last_c02_item_idx_,
                                           rand_pick, c05_inquiry_rng_, obs_256, sci_hit)) {
                bool native_rec = false;
                // Strictly ZERO-ORACLE: external_oracle_hint=false is ignored by IG1_RELEV_NOVELTY!
                (void)significance_field_->record_inquiry_outcome(
                    qvec, obs_256, 1u, 1u, false, lifetime_ms, last_rel_seq_, &native_rec);
                // Wave 3 (Coexisting Epistemic Stream): When an inquiry discovery is natively recognized,
                // commit it onto its OWN coexisting trajectory (track_hint=0, never overwriting narrative
                // prospective tracks!) in SlabStore + RendezvousIndex + AssocStore so both streams evolve
                // independently and reciprocally influence each other via rendezvous!
                if (native_rec && ensure_write_slab(lifetime_ms, 1u, active_write_slab_, err)) {
                    if (!c05_epistemic_traj_id_.valid()) {
                        (void)slab_store_->id_alloc().alloc_typed(c05_epistemic_traj_id_);
                    }
                    if (!c05_epistemic_group_id_.valid()) {
                        (void)slab_store_->id_alloc().alloc_typed(c05_epistemic_group_id_);
                    }
                    OccurrenceMeta eom{};
                    (void)slab_store_->id_alloc().alloc_typed(eom.act_id);
                    eom.traj_id = c05_epistemic_traj_id_;
                    eom.primary_parent = c05_epistemic_head_act_id_;
                    eom.geom_key = geom_.key;
                    eom.group_id = c05_epistemic_group_id_;
                    // PI Review Fix: Preserve genuine organ observations as externally acquired evidence
                    // (OBSERVED_REPORT, distinct from IMAGINED), while track_hint=0 keeps it completely
                    // separate from the narrative stream's sequential prospective learning!
                    eom.role = OccRole::OBSERVED_REPORT;
                    eom.time_domain = TimeDomain::LIFETIME_MS;
                    eom.receipt_lifetime_ms = lifetime_ms;
                    eom.max_public_release_seq = last_rel_seq_;
                    PhysHint eh{};
                    if (slab_store_->append_occurrence(active_write_slab_, eom, obs_256, eh, err)) {
                        c05_epistemic_head_act_id_ = eom.act_id;
                        record_epistemic_act_hash(hash_logical_id(eom.act_id.id));
                        if (rdv_index_ && rdv_index_->enabled()) {
                            rdv_index_->try_enqueue_visit(
                                {WindowId{1ULL, eom.act_id.id.local_seq}, eom.act_id, eh, eom.role,
                                 lifetime_ms, last_rel_seq_, eom.traj_id, eom.group_id},
                                obs_256);
                        }
                        if (assoc_store_ && assoc_store_->config().enable_a1) {
                            A1PrimeKey pk{WindowId{1ULL, eom.act_id.id.local_seq}, eom.role, {0, 0, 0}, 1u};
                            assoc_store_->pulse_a1(pk, eom.act_id, eh, lifetime_ms, eom.act_id.id, last_rel_seq_);
                        }
                        // Wave 4: Deposit cross-stream A3 bridge linking the querying concern's context
                        // signature directly to the epistemic organ discovery so the narrative stream
                        // can reciprocally retrieve it whenever the story returns to that topic!
                        if (cfg_.enable_a3 && a3_store_) {
                            const uint64_t q_ctx_sig = compute_ctx_sig(qvec, nullptr, OccRole::OBSERVED_REPORT, 0, 0);
                            a3_store_->nominate(q_ctx_sig, 1u, WindowId{1ULL, eom.act_id.id.local_seq},
                                                eom.act_id, eh, eom.role, eom.group_id.id.local_seq,
                                                lifetime_ms, last_rel_seq_);
                        }
                        if (traj_hist_) {
                            TrajStep es{};
                            es.act_id = eom.act_id; es.hint = eh; es.group_id = eom.group_id;
                            es.role = eom.role; es.member_role = MemberRole::ENTITY;
                            es.receipt_ms = lifetime_ms; es.public_release_seq = last_rel_seq_;
                            es.track_hint = 0ULL;
                            std::memcpy(es.z_256, obs_256, sizeof(es.z_256));
                            traj_hist_->append_step(eom.traj_id, es);
                        }
                        {
                            std::lock_guard<std::mutex> flk(frontiers_mu_);
                            if (FrontierDesc* ef = find_frontier_locked(c05_epistemic_traj_id_)) {
                                ef->prev_act_id = ef->head_act_id;
                                ef->head_act_id = eom.act_id;
                                ef->head_hint = eh;
                                ef->head_release_seq = last_rel_seq_;
                                ef->due_lifetime_ms = lifetime_ms;
                                ef->status = FrontierStatus::READY;
                            } else if (frontiers_.size() < cfg_.max_frontiers) {
                                FrontierDesc ef{};
                                ef.traj_id = c05_epistemic_traj_id_;
                                ef.head_act_id = eom.act_id;
                                ef.head_hint = eh;
                                ef.group_id = c05_epistemic_group_id_;
                                ef.track_hint = 0ULL; // Coexisting epistemic stream: NEVER overwrites narrative tracks!
                                ef.scope_kind = static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED);
                                ef.time_domain_id = 1u;
                                ef.head_release_seq = last_rel_seq_;
                                ef.due_lifetime_ms = lifetime_ms;
                                ef.status = FrontierStatus::READY;
                                ef.last_role = OccRole::OBSERVED_REPORT;
                                frontiers_.push_back(ef);
                                frontier_idx_by_traj_[hash_logical_id(ef.traj_id.id)] = frontiers_.size() - 1u;
                            }
                        }
                        std::lock_guard<std::mutex> ilk(stats_mu_);
                        metrics_.c05_coexisting_stream_commits += 1ULL;
                    }
                }
                std::lock_guard<std::mutex> ilk(stats_mu_);
                metrics_.c05_live_inquiries += 1ULL;
                if (sci_hit) metrics_.c05_inquiry_target_hits += 1ULL;
            }
        }
    }

    // C06: Native prelinguistic expressive initiative (efference-copy habituated, legitimate silence)
    if (cfg_.c06_enable_native_expr && significance_field_ && significance_field_->enabled() &&
        cfg_.c06_disp_law != DispositionLaw::OFF &&
        (last_c06_expr_ms_ == 0 || lifetime_ms >= last_c06_expr_ms_ + 2000ULL)) {
        last_c06_expr_ms_ = lifetime_ms;
        auto expr = significance_field_->query_native_expression(lifetime_ms, 1u, 1u, last_rel_seq_);
        if (expr.wants_to_express && microscope_ && microscope_->enabled()) {
            MicroscopeCaptureV2 cap{};
            cap.lifetime_ms = lifetime_ms;
            cap.host_id = cfg_.host_id;
            cap.lineage_id = cfg_.lineage_id;
            cap.max_public_release_seq = last_rel_seq_;
            cap.revival_cue_seq = expr.anchor_release_seq ? expr.anchor_release_seq : expr.source_cue_seq;
            cap.in_silence = in_sil_now;
            cap.revival_origin_kind = expr.is_endo_synthesized ? 4u : 3u; // 4=c06_endo_synth_expr, 3=c06_native_expr
            cap.revival_sim = expr.drive;
            cap.has_primary_z = true;
            std::memcpy(cap.primary_z, expr.payload_z256, sizeof(cap.primary_z));
            microscope_->try_capture(cap);
        }
    }

    auto ss = slab_store_->stats();
    std::lock_guard<std::mutex> lk(stats_mu_);
    if (activity_silent_ && activity_silent_->enabled()) {
        auto asts = activity_silent_->stats();
        metrics_.ast_obs_writes = asts.obs_writes;
        metrics_.ast_endo_encounters = asts.endo_encounters_written;
        metrics_.ast_tension_sweeps = asts.tension_sweeps;
        metrics_.ast_tension_quiet_skips = asts.tension_quiet_skips;
        metrics_.ast_scope_domain_rejects = asts.scope_domain_rejects;
        metrics_.ast_w_obs_frob = asts.w_obs_frob;
        metrics_.ast_w_endo_frob = asts.w_endo_frob;
    }
    if (significance_field_ && significance_field_->enabled()) {
        auto sfs = significance_field_->stats();
        metrics_.cmod_obs_writes = sfs.obs_writes;
        metrics_.cmod_revision_updates = sfs.revision_updates;
        metrics_.cmod_native_conflicts = sfs.native_conflicts;
        metrics_.cmod_retro_sweeps = sfs.retro_sweeps;
        metrics_.cmod_retro_quiet_skips = sfs.retro_quiet_skips;
        metrics_.cmod_deep_revivals = sfs.deep_revivals;
        metrics_.cmod_cross_traj_transfers = sfs.cross_traj_transfers;
        metrics_.cmod_cross_traj_rejects = sfs.cross_traj_rejects;
        metrics_.cmod_scope_rejects = sfs.scope_domain_rejects;
        metrics_.cmod_meta_updates = sfs.meta_updates;
        metrics_.cmod_query_hits = sfs.query_hits;
        metrics_.cmod_active_concerns = sfs.active_concerns;
        metrics_.cmod_active_causes = sfs.active_causes;
        metrics_.cmod_deep_reservoir_size = sfs.deep_reservoir_size;
        metrics_.cmod_mean_active_sig = sfs.mean_active_sig;
        metrics_.cmod_w_rev_frob = sfs.w_rev_frob;
        metrics_.cmod_w_endo_frob = sfs.w_endo_frob;
        std::memcpy(metrics_.cmod_meta_law_w, sfs.meta_law_w, sizeof(metrics_.cmod_meta_law_w));
        metrics_.c05_native_info_discoveries = sfs.native_info_discoveries;
        metrics_.c05_native_empty_rejects = sfs.native_empty_rejects;
        metrics_.c05_native_disengagements = sfs.native_disengagements;
        metrics_.c05_epist_law_updates = sfs.epist_law_updates;
        metrics_.gpu_sig_uploads = gpu_sig_uploads_;
        metrics_.gpu_sig_upload_bytes = gpu_sig_upload_bytes_;
        metrics_.c06_active_assemblies = sfs.active_assemblies;
        std::memcpy(metrics_.c06_wide_disp, sfs.wide_disp, sizeof(metrics_.c06_wide_disp));
        metrics_.c06_mean_hist_divergence = sfs.mean_hist_divergence;
        metrics_.c06_mean_coupling_strength = sfs.mean_coupling_strength;
        metrics_.c06_reciprocal_cascades = sfs.reciprocal_cascades;
        metrics_.c06_endo_silence_cascades = sfs.endo_silence_cascades;
        metrics_.c06_native_expr_events = sfs.native_expr_events;
        metrics_.c06_native_expr_endo_synth = sfs.native_expr_endo_synth;
        metrics_.c06_native_expr_quiet_skips = sfs.native_expr_quiet_skips;
        metrics_.c07_births = sfs.c07_births;
        metrics_.c07_wakes = sfs.c07_wakes;
        metrics_.c07_recon_sweeps = sfs.c07_recon_sweeps;
        metrics_.c07_stance_flips = sfs.c07_stance_flips;
        metrics_.c07_settled = sfs.c07_settled;
        metrics_.c07_disengaged = sfs.c07_disengaged;
        metrics_.c07_endo_coll_wakes = sfs.c07_endo_coll_wakes;
        metrics_.c07_ctc_bursts = sfs.c07_ctc_bursts;
        metrics_.c07_ctc_bridges = sfs.c07_ctc_bridges;
        metrics_.c07_rel_gen1 = sfs.c07_rel_gen1;
        metrics_.c07_rel_gen2 = sfs.c07_rel_gen2;
        metrics_.c07_rel_rev = sfs.c07_rel_rev;
        metrics_.c08_ops_extracted = sfs.c08_ops_extracted;
        metrics_.c08_remote_awakenings = sfs.c08_remote_awakenings;
        metrics_.c08_op_hyp_proposals = sfs.c08_op_hyp_proposals;
        metrics_.c08_op_hyp_wins = sfs.c08_op_hyp_wins;
        metrics_.c08_op_quiet_skips = sfs.c08_op_quiet_skips;
        metrics_.c08_op_pred_hits = sfs.c08_op_pred_hits;
        metrics_.c08_comp_discoveries = sfs.c08_comp_discoveries;
        metrics_.c08_meta_ops = sfs.c08_meta_ops;
        metrics_.c08_reframes = sfs.c08_reframes;
        metrics_.c08_rest_ticks = sfs.c08_rest_ticks;
        metrics_.c08_mod_ten = sfs.c08_mod_ten;
        metrics_.c08_mod_lp = sfs.c08_mod_lp;
        metrics_.c08_mod_sat = sfs.c08_mod_sat;
        metrics_.c08_mod_ap = sfs.c08_mod_ap;
        metrics_.c08_active_regime = sfs.c08_active_regime;
        metrics_.c08_novel_discoveries = sfs.c08_novel_discoveries;
        metrics_.c08_rehearsals = sfs.c08_rehearsals;
        metrics_.c08_mitosis_events = sfs.c08_mitosis_events;
        metrics_.c08_cond_ops = sfs.c08_cond_ops;
        metrics_.c08_reg_pref_0 = sfs.c08_reg_pref_0;
        metrics_.c08_reg_pref_1 = sfs.c08_reg_pref_1;
        metrics_.c08_reg_pref_2 = sfs.c08_reg_pref_2;
        metrics_.c08_durable_slots = sfs.c08_durable_slots;
        metrics_.c08_chained_discoveries = sfs.c08_chained_discoveries;
        metrics_.c08_cross_region_wakes = sfs.c08_cross_region_wakes;
        metrics_.c08_region_law_tv = sfs.c08_region_law_tv;
        metrics_.c08_regions_resting = sfs.c08_regions_resting;
        metrics_.c09_bilin_ops = sfs.c09_bilin_ops;
        metrics_.c09_phi_dim = sfs.c09_phi_dim;
        metrics_.c09_comm_links = sfs.c09_comm_links;
        metrics_.c09_phi_recruits = sfs.c09_phi_recruits;
        metrics_.c09_bilin_pred_hits = sfs.c09_bilin_pred_hits;
        metrics_.c09_durable_read_hits = sfs.c09_durable_read_hits;
        metrics_.c09_region_merges = sfs.c09_region_merges;
        metrics_.c09_max_comm_j = sfs.c09_max_comm_j;
        metrics_.c09_meta_phi_ops = sfs.c09_meta_phi_ops;
        metrics_.c09_covariant_transports = sfs.c09_covariant_transports;
        metrics_.c09_mean_transport_loss = sfs.c09_mean_transport_loss;
        metrics_.c09_meta_phi_pred_hits = sfs.c09_meta_phi_pred_hits;
        metrics_.c09_blind_spot_active = sfs.c09_blind_spot_active;
        metrics_.c09_blind_spot_score = sfs.c09_blind_spot_score;
        metrics_.c10_cf_hole_active = sfs.c10_cf_hole_active;
        metrics_.c10_geom_inquiries = sfs.c10_geom_inquiries;
        metrics_.c11_refl_bifurcations = sfs.c11_refl_bifurcations;
        metrics_.c11_refl_inadequacy = sfs.c11_refl_inadequacy;
        metrics_.c11_refl_pred_hits = sfs.c11_refl_pred_hits;
        metrics_.c11_refl_inquiries = sfs.c11_refl_inquiries;
        metrics_.c11_novel_consolidations = sfs.c11_novel_consolidations;
        metrics_.c11_readmission_turnover = sfs.c11_readmission_turnover;
        metrics_.c11_migrated_from_v16 = sfs.c11_migrated_from_v16;
        metrics_.c11_depth2_bifurcations = sfs.c11_depth2_bifurcations;
        metrics_.c11_productive_sweeps = sfs.c11_productive_sweeps;
        metrics_.c11_qmc_reg_0 = sfs.c11_qmc_regime_hist[0];
        metrics_.c11_qmc_reg_1 = sfs.c11_qmc_regime_hist[1];
        metrics_.c11_qmc_reg_2 = sfs.c11_qmc_regime_hist[2];
        metrics_.c12_catalytic_transfers = sfs.c12_catalytic_transfers;
        metrics_.c12_sloop_reopens = sfs.c12_sloop_reopens;
        metrics_.c12_sloop_unlocks = sfs.c12_sloop_unlocks;
        metrics_.c12_regime2_inad_triggers = sfs.c12_regime2_inad_triggers;
    }
    metrics_.hot_bytes = ss.hot_bytes;
    metrics_.warm_bytes = ss.warm_bytes;
    metrics_.cold_bytes = ss.cold_bytes;
    metrics_.protected_declined = ss.protected_admission_declined;
    metrics_.rdv_centers = static_cast<uint32_t>(rdv_index_->center_count());
    metrics_.rdv_visits_dropped = rdv_index_->visits_dropped();
    metrics_.lane_drops = lane_alloc_->total_dropped();
    metrics_.a1_entries = static_cast<uint64_t>(assoc_store_->a1_size());
    metrics_.a3_bridges = static_cast<uint64_t>(a3_store_->size());
    metrics_.d1_entries = static_cast<uint64_t>(disp_store_->size());
    metrics_.mean_mode_dispersion = disp_count_ > 0 ? static_cast<float>(disp_sum_ / disp_count_) : 0.0f;
    metrics_.mod_rev = mod_ctrl_->snapshot().rev;
    std::memcpy(metrics_.mod_m, mod_ctrl_->snapshot().m, sizeof(metrics_.mod_m));
    metrics_.finite_ok = (metrics_.nonfinite_rejects == 0);
    return true;
}

void ContinuumEngine::set_law_override(PredLaw pred, SelLaw sel, ContextLaw ctx,
                                       bool enable_a1, IndexMode idx) {
    cfg_.pred_law = pred; cfg_.sel_law = sel; cfg_.context_law = ctx;
    cfg_.enable_a1 = enable_a1; cfg_.index_mode = idx;
    if (ctx_builder_) { auto c = ctx_builder_->config(); c.law = ctx; ctx_builder_->set_config(c); }
    if (assoc_store_) { auto a = assoc_store_->config(); a.enable_a1 = enable_a1; assoc_store_->set_config(a); }
    if (rdv_index_) { rdv_index_->set_enabled(idx != IndexMode::OFF); rdv_index_->set_lag_ms(idx == IndexMode::LAG ? cfg_.index_lag_ms : 0ULL); }
    std::lock_guard<std::mutex> lk(stats_mu_);
    metrics_.law_profile_str = build_profile_str(cfg_);
}

void ContinuumEngine::set_modulation(const float m[V4_M_DIM], uint64_t lifetime_ms) {
    mod_ctrl_->set_fixed_m(m, lifetime_ms);
    std::lock_guard<std::mutex> lk(stats_mu_);
    std::memcpy(metrics_.mod_m, mod_ctrl_->snapshot().m, sizeof(metrics_.mod_m));
    metrics_.mod_rev = mod_ctrl_->snapshot().rev;
}

void ContinuumEngine::set_enable_cold_recall(bool enabled) {
    cfg_.enable_cold_recall = enabled;
    if (ctx_builder_) {
        auto c = ctx_builder_->config();
        c.enable_cold_recall = enabled;
        ctx_builder_->set_config(c);
    }
}

void ContinuumEngine::set_inhibit_endogenous_prop(bool inhibit) {
    cfg_.inhibit_endogenous_prop = inhibit;
    inhibit_endogenous_prop_.store(inhibit, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(stats_mu_);
    metrics_.endogenous_inhibited = inhibit;
}

bool ContinuumEngine::ingest_scope(const ScopeRecord& rec) {
    if (!scope_store_) return false;
    bool ok = scope_store_->register_scope(rec);
    if (ok && rec.max_public_release_seq > last_rel_seq_) {
        last_rel_seq_ = rec.max_public_release_seq;
    }
    return ok;
}

bool ContinuumEngine::ingest_relation(const RelationRecord& rec) {
    if (!relation_store_) return false;
    bool ok = relation_store_->add_relation(rec, scope_store_.get());
    if (ok && rec.max_public_release_seq > last_rel_seq_) {
        last_rel_seq_ = rec.max_public_release_seq;
    }
    return ok;
}

bool ContinuumEngine::ingest_revision(const EpistemicRevision& rev) {
    if (!revision_store_) return false;
    bool ok = revision_store_->append_revision(rev);
    if (ok && rev.max_public_release_seq > last_rel_seq_) {
        last_rel_seq_ = rev.max_public_release_seq;
    }
    return ok;
}

void ContinuumEngine::enqueue_world_packet(const ObservationPacket& pkt) {
    pending_world_pkts_.push_back(pkt);
    std::stable_sort(pending_world_pkts_.begin(), pending_world_pkts_.end(),
                     [](const ObservationPacket& a, const ObservationPacket& b) {
                         if (a.source_time_ms != b.source_time_ms) return a.source_time_ms < b.source_time_ms;
                         return a.public_release_seq < b.public_release_seq;
                     });
}

std::vector<FrontierDesc> ContinuumEngine::snapshot_frontiers() const {
    std::lock_guard<std::mutex> lk(frontiers_mu_);
    return frontiers_;
}

size_t ContinuumEngine::pending_gc_eval_count() const {
    std::lock_guard<std::mutex> lk(s4_eval_mu_);
    return pending_gc_evals_.size();
}

size_t ContinuumEngine::pending_action_eval_count() const {
    std::lock_guard<std::mutex> lk(s4_eval_mu_);
    return pending_action_evals_.size();
}

void ContinuumEngine::set_silence_window(uint64_t start_ms, uint64_t end_ms) {
    cfg_.silence_start_ms = start_ms; cfg_.silence_end_ms = end_ms;
}

}  // namespace v4
