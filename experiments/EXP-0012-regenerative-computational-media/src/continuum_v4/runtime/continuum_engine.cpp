// SynapticContinuum V4 — Unified Wave B2 live developmental engine core.
// Zero developed state on fresh init; independent async worker lanes (Index, Evidence/Learn,
// OrganHub, Checkpoint); fair due-time scheduling; submit_batch_async/poll_batch_async.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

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

}  // namespace

ContinuumEngine::ContinuumEngine() = default;
ContinuumEngine::~ContinuumEngine() { shutdown(); }

void ContinuumEngine::register_default_laws() {
    auto make = [&](uint64_t seq, const char* nm, uint32_t impl, float prob) -> ProfileId {
        LawProfileDesc d{};
        d.profile_id = ProfileId{1ULL, seq};
        d.family = LawFamily::PREDICTION;
        d.impl_id = impl;
        d.version = 1u;
        d.routing_prob = prob;
        d.geom_key = geom_.key;
        std::strncpy(d.name, nm, sizeof(d.name) - 1);
        std::string err;
        law_reg_->register_law(d, &err);
        return d.profile_id;
    };
    prof_p0_  = make(1, "P0",  0, cfg_.pred_law == PredLaw::P0  ? 1.0f : 0.0f);
    prof_p1_  = make(2, "P1",  1, cfg_.pred_law == PredLaw::P1  ? 1.0f : 0.0f);
    prof_p2a_ = make(3, "P2a", 2, cfg_.pred_law == PredLaw::P2A ? 1.0f : 0.0f);
    prof_p2b_ = make(4, "P2b", 3, cfg_.pred_law == PredLaw::P2B ? 1.0f : 0.0f);
    law_reg_->set_fallback(LawFamily::PREDICTION, prof_p1_);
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
    bcfg.n_slabs = cfg_.n_slabs;
    bcfg.rows_per_slab = cfg_.rows_per_slab;
    bcfg.max_model_slots = cfg_.max_model_slots;
    bcfg.max_batch_items = std::max<uint32_t>(cfg_.max_frontiers, cfg_.batch_target * 2u);
    bcfg.lease_cap_bytes = cfg_.vram_lease_bytes;
    if (!backend_->init(bcfg, err)) return false;
    if (!backend_->upload_proj32(geom_, err)) return false;

    SlabStoreConfig scfg;
    scfg.n_slabs = cfg_.n_slabs;
    scfg.rows_per_slab = cfg_.rows_per_slab;
    scfg.initial_ns_epoch = cfg_.initial_ns_epoch;
    scfg.retention_policy = cfg_.retention_policy;
    slab_store_ = std::make_unique<SlabStore>(scfg);
    slab_synced_len_.assign(cfg_.n_slabs, 0u);

    traj_hist_ = std::make_unique<TrajectoryHistoryTable>();
    grp_hist_ = std::make_unique<GroupHistoryIndex>();

    AssociationConfig acfg;
    acfg.enable_a1 = cfg_.enable_a1;
    acfg.enable_a2 = cfg_.enable_a2;
    acfg.enable_a3 = cfg_.enable_a3;
    acfg.enable_d1 = cfg_.enable_d1;
    assoc_store_ = std::make_unique<AssociationStore>(acfg);
    a3_store_ = std::make_unique<A3BridgeStore>(A3BridgeConfig{cfg_.enable_a3});
    disp_store_ = std::make_unique<DispositionStore>(DispositionConfig{cfg_.enable_d1});

    RendezvousConfig rcfg;
    rcfg.enabled = (cfg_.index_mode != IndexMode::OFF);
    rcfg.lag_ms = (cfg_.index_mode == IndexMode::LAG) ? cfg_.index_lag_ms : 0ULL;
    rcfg.birth_cos_dist = cfg_.rdv_birth_dist;
    rdv_index_ = std::make_unique<RendezvousIndex>(rcfg);

    ContextBuilderConfig cbcfg;
    cbcfg.law = cfg_.context_law;
    ctx_builder_ = std::make_unique<ContextBuilder>(cbcfg);

    ModControllerConfig mcfg;
    mcfg.mode = cfg_.mod_mode;
    mod_ctrl_ = std::make_unique<ModulationController>(mcfg);
    lane_alloc_ = std::make_unique<DeficitLaneAllocator>();
    lane_alloc_->configure_default_lanes();

    law_reg_ = std::make_unique<LawRegistry>();
    register_default_laws();
    sample_store_ = std::make_unique<SampleStore>();
    model_bank_ = std::make_unique<ModelBank>(cfg_.max_model_slots);
    learner_ = std::make_unique<LearnerRidge>();
    rep_h1_ = std::make_unique<RepH1>();
    rep_h1_->reset_h0();

    CheckpointConfig ckcfg;
    ckcfg.dir = cfg_.ckpt_out_dir;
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
    matcher_ = std::make_unique<EvidenceMatcher>(cfg_.initial_ns_epoch + 1000ULL);

    microscope_ = std::make_unique<SemanticMicroscope>();
    microscope_->configure(cfg_.microscope_path, cfg_.microscope_interval_ms,
                           cfg_.fixture_path, cfg_.manifest_path, geom_);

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

    // Optional restore or fork from saved checkpoint root (schema v2 full-fidelity)
    if (!cfg_.fork_from_dir.empty() && !cfg_.ckpt_out_dir.empty()) {
        auto rr = ckpt_store_->fork_from(cfg_.fork_from_dir, cfg_.ckpt_out_dir, cfg_.lineage_id, wall_ms_now());
        if (!rr.ok) { if (err) *err = "fork failed: " + rr.error; return false; }
        apply_restored_payload(rr);
    } else if (!cfg_.ckpt_in_dir.empty()) {
        CheckpointConfig icfg = ckcfg;
        icfg.dir = cfg_.ckpt_in_dir;
        CheckpointStore instore(icfg);
        auto rr = instore.restore(wall_ms_now());
        if (!rr.ok) { if (err) *err = "restore failed: " + rr.error; return false; }
        apply_restored_payload(rr);
    }

    active_write_slab_ = slab_store_->allocate_writing_slab(0);
    output_slab_id_ = slab_store_->allocate_writing_slab(0);
    if (active_write_slab_ == V4_NO_SLOT || output_slab_id_ == V4_NO_SLOT) {
        if (err) *err = "continuum_engine: failed to allocate initial slabs";
        return false;
    }
    slab_store_->publish_slab(active_write_slab_, 0);
    slab_store_->publish_slab(output_slab_id_, 0);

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
}

void ContinuumEngine::stop_workers() {
    workers_stop_.store(true);
    ckpt_cv_.notify_all();
    if (index_thread_.joinable()) index_thread_.join();
    if (learn_thread_.joinable()) learn_thread_.join();
    if (ckpt_thread_.joinable()) ckpt_thread_.join();
}

void ContinuumEngine::index_worker_loop() {
    while (!workers_stop_.load()) {
        size_t n = rdv_index_ ? rdv_index_->process_visit_batch(64u) : 0;
        if (n == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void ContinuumEngine::learn_worker_loop() {
    while (!workers_stop_.load()) {
        const uint64_t now_ms = metrics().lifetime_ms;
        process_evidence_and_learn_step(now_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void ContinuumEngine::ckpt_worker_loop() {
    while (true) {
        uint64_t wms = 0;
        bool force = false;
        {
            std::unique_lock<std::mutex> lk(ckpt_q_mu_);
            ckpt_cv_.wait(lk, [&]() { return ckpt_pending_ || workers_stop_.load(); });
            if (!ckpt_pending_ && workers_stop_.load()) break;
            wms = ckpt_pending_wall_ms_;
            force = ckpt_pending_force_;
            ckpt_pending_ = false;
            ckpt_pending_force_ = false;
        }
        std::string err;
        (void)save_checkpoint(wms, force, &err);
    }
}

void ContinuumEngine::shutdown() {
    if (inflight_.active && backend_) {
        backend_->wait_batch_async(inflight_.handle, inflight_.outs.data(), &inflight_.stats, nullptr);
        slab_store_->release_batch_leases(inflight_.leases);
        inflight_.active = false;
    }
    stop_workers();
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
                    if (fd.head_hint.has_hint() && fd.head_hint.slab_id == sid) { pinned = true; break; }
                }
            }
            if (!pinned && cand.created_ms <= oldest_ms) { oldest_ms = cand.created_ms; victim = sid; }
        }
        if (victim != V4_NO_SLOT) {
            // Faithful per-trajectory slab demotion (R03)
            const SlabRecord* vsr = slab_store_->get_slab(victim);
            if (vsr && vsr->valid_len > 0) {
                std::unordered_map<uint64_t, std::vector<uint32_t>> by_traj;
                for (uint32_t r = 0; r < vsr->valid_len; ++r) {
                    by_traj[hash_logical_id(vsr->meta[r].traj_id.id)].push_back(r);
                }
                for (const auto& kv : by_traj) {
                    if (kv.second.empty()) continue;
                    const uint32_t r0 = kv.second.front();
                    const uint32_t r1 = kv.second.back();
                    WarmWindowEntry w{};
                    slab_store_->id_alloc().alloc_typed(w.window_id);
                    w.start_act_id = vsr->act_ids[r0];
                    w.end_act_id = vsr->act_ids[r1];
                    w.geom_key = vsr->meta[r0].geom_key;
                    w.role = vsr->meta[r0].role;
                    w.rclass = (w.role == OccRole::OBSERVED_REPORT)
                                   ? RetentionClass::ORDINARY_OBSERVED
                                   : (vsr->meta[r0].is_correction ? RetentionClass::RARE_CONTRADICTORY : RetentionClass::ENDOGENOUS);
                    w.start_time_ms = vsr->meta[r0].receipt_lifetime_ms;
                    w.end_time_ms = vsr->meta[r1].receipt_lifetime_ms;
                    w.max_public_release_seq = vsr->max_public_release_seq;
                    w.z_start_fp16.assign(vsr->z_fp16.begin() + static_cast<ptrdiff_t>(r0 * V4_DIM),
                                          vsr->z_fp16.begin() + static_cast<ptrdiff_t>((r0 + 1u) * V4_DIM));
                    w.z_end_fp16.assign(vsr->z_fp16.begin() + static_cast<ptrdiff_t>(r1 * V4_DIM),
                                        vsr->z_fp16.begin() + static_cast<ptrdiff_t>((r1 + 1u) * V4_DIM));
                    slab_store_->store_warm_window(w, &geom_);
                }
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.slab_demotions += 1ULL;
            }
            slab_store_->request_retire(victim, now_ms);
            if (slab_store_->try_reclaim(victim)) {
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.slab_reclaims += 1ULL;
            }
            fresh = slab_store_->allocate_writing_slab(now_ms);
        }
    }
    if (fresh == V4_NO_SLOT) { if (err) *err = "continuum_engine: no free slab available"; return false; }
    slab_store_->publish_slab(fresh, now_ms);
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
    std::lock_guard<std::mutex> flk(frontiers_mu_);
    if (frontiers_.size() >= cfg_.max_frontiers) return;
    for (const auto& fd : frontiers_) {
        if (fd.status != FrontierStatus::PARKED) continue;
        float pz[V4_DIM];
        if (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, pz) != ResolveStatus::EXACT) continue;
        if (v4_vec_dot(pz, obs.z_256, V4_DIM) >= 0.85f) {
            // NEVER overwrite parked frontier — spawn child continuation with extra_parents[0]!
            FrontierDesc child{};
            if (!slab_store_->id_alloc().alloc_typed(child.traj_id)) return;
            child.head_act_id = fd.head_act_id;
            child.head_hint = fd.head_hint;
            child.prev_act_id = trig_act;
            child.group_id = obs.group_id;
            child.track_hint = obs.track_hint;
            child.branch_local_steps = 0u;
            child.due_lifetime_ms = lifetime_ms;
            child.status = FrontierStatus::READY;
            child.last_role = OccRole::RECALLED;
            traj_hist_->register_branch(child.traj_id, fd.traj_id, fd.head_act_id, fd.head_hint, lifetime_ms);
            ActId ep[1] = {trig_act};
            slab_store_->set_extra_parents(fd.head_act_id, ep, 1);
            (void)trig_hint;
            frontiers_.push_back(child);
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.dormant_revivals += 1ULL;
            return;
        }
    }
}

void ContinuumEngine::ingest_world_packets(uint64_t lifetime_ms, std::string* err) {
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::INGRESS))) return;
    const uint64_t rel_sim_ms = (lifetime_ms >= lifetime_offset_ms_) ? (lifetime_ms - lifetime_offset_ms_) : 0ULL;
    const bool in_sil = world_->in_silence_window(rel_sim_ms);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.in_silence = in_sil;
    }

    if (lifetime_ms >= last_world_sim_ms_ + cfg_.world_step_ms || last_world_sim_ms_ == 0) {
        std::vector<ObservationPacket> new_pkts;
        world_->advance_to(lifetime_ms, lifetime_ms, new_pkts);
        last_world_sim_ms_ = lifetime_ms;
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
            if (qp.source_time_ms <= lifetime_ms) pkts.push_back(std::move(qp));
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
        if (p.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT)) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.action_effects_observed += 1ULL;
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.observed_ingested += 1ULL;
        }
        last_rel_seq_ = std::max(last_rel_seq_, p.public_release_seq);

        // Update GroupHistoryIndex & TrajectoryHistoryTable
        GroupMemberEntry gm;
        gm.act_id = om.act_id; gm.hint = h;
        gm.member_role = static_cast<MemberRole>(p.member_role);
        gm.depicted_hint = p.depicted_hint; gm.track_hint = p.track_hint;
        gm.source_time_ms = p.source_time_ms; gm.public_release_seq = p.public_release_seq;
        std::memcpy(gm.z_256, p.z_256, sizeof(gm.z_256));
        grp_hist_->add_member(p.group_id, gm);

        // Root a new trajectory from real sensory observation if below cap
        TrajId obs_traj;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            if (frontiers_.size() < cfg_.initial_frontiers || frontiers_.size() < cfg_.max_frontiers) {
                if (frontiers_.size() < cfg_.initial_frontiers) {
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

        // Enqueue for async Evidence & Learner worker with real published ActId
        const uint64_t ctx_sig = compute_ctx_sig(p.z_256, p.role, p.member_role);
        {
            std::lock_guard<std::mutex> qlk(obs_q_mu_);
            if (obs_evidence_q_.size() < 256u) {
                obs_evidence_q_.push_back(PendingObsItem{p, om.act_id, h, ctx_sig});
            }
        }

        // Record observed transition sample into SampleStore (multi-step slots from GroupHistory!)
        auto grp_ms = grp_hist_->get_members(p.group_id, 4u);
        if (grp_ms.size() >= 2u) {
            StoredSample ss{};
            const auto& prev_m = grp_ms[grp_ms.size() - 2u];
            ss.recipe.anchor_act_id = prev_m.act_id;
            ss.recipe.group_id = p.group_id;
            ss.recipe.geom_key = p.geom_key;
            ss.recipe.lifetime_ms = lifetime_ms;
            ss.recipe.max_public_release_seq = prev_m.public_release_seq;
            ss.recipe.effective_credit = 1.0f;
            ss.recipe.independent_group_key = static_cast<uint32_t>(p.group_id.id.local_seq);
            ss.target_release_seq = p.public_release_seq;
            ss.sample_time_ms = lifetime_ms;
            ss.anchor_role = OccRole::OBSERVED_REPORT;
            std::memcpy(ss.anchor_z, prev_m.z_256, sizeof(ss.anchor_z));
            std::memcpy(ss.target_y, p.z_256, sizeof(ss.target_y));
            ContextSlotRef slots[V4_F1_SLOTS]{};
            float svecs[V4_F1_SLOTS][V4_DIM]{};
            for (size_t k = 0; k < grp_ms.size() && k < 4u; ++k) {
                slots[k].present = 1u; slots[k].role = OccRole::OBSERVED_REPORT;
                slots[k].member_role = static_cast<uint8_t>(grp_ms[k].member_role);
                slots[k].time_known = 1u;
                std::memcpy(svecs[k], grp_ms[k].z_256, sizeof(svecs[k]));
            }
            v4_compute_f1_base(svecs, slots, geom_.proj32_mat,
                               geom_.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                               mod_ctrl_->snapshot(), 1000.0f, true, ss.base_f1);
            ss.has_f1 = 1u;
            sample_store_->add_sample(ss);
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
    slab_store_->release_batch_leases(fb.leases);
    fb.active = false;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.batches_executed += 1ULL;
        metrics_.stale_hint_misses += fb.stats.stale_hint_misses;
        metrics_.nonfinite_rejects += fb.stats.nonfinite_rejects;
        metrics_.useful_candidates += fb.stats.useful_candidates;
        metrics_.committed_occurrences += fb.stats.committed_occurrences;
        metrics_.last_batch_ms = fb.stats.total_ms;
        metrics_.last_compute_ms = fb.stats.stage_compute_ms;
        metrics_.last_gather_ms = fb.stats.stage_gather_ms;
        metrics_.device_ms = fb.stats.stage_compute_ms;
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

    uint32_t batch_imag = 0, batch_park = 0;
    for (size_t bi = 0; bi < fb.frontier_indices.size(); ++bi) {
        const size_t fi = fb.frontier_indices[bi];
        const BatchOutputItem& bo = fb.outs[bi];
        FrontierDesc fd;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            if (fi >= frontiers_.size()) continue;
            fd = frontiers_[fi];
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            disp_sum_ += bo.mode_dispersion; disp_count_ += 1ULL;
        }
        if (!bo.emitted_primary || bo.nonfinite_rejected) {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            if (fi < frontiers_.size()) frontiers_[fi].status = FrontierStatus::PARKED;
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.parked_count += 1ULL;
            ++batch_park;
            continue;
        }

        OccurrenceMeta om{};
        om.act_id = bo.primary_act_id.valid() ? bo.primary_act_id : ActId{slab_store_->id_alloc().ns_epoch(), 1ULL};
        om.traj_id = fd.traj_id;
        om.primary_parent = fd.head_act_id;
        for (uint32_t k = 1; k < V4_P1_MAX_CANDS; ++k) {
            if (bo.contributing_parents[k].valid() && om.extra_parent_count < V4_EXTRA_PARENTS_MAX) {
                om.extra_parents[om.extra_parent_count++] = bo.contributing_parents[k];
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

        PhysHint new_hint{};
        if (!slab_store_->append_occurrence(fb.out_slab_id, om, bo.primary_z_fp32, new_hint, err)) continue;

        TrajStep ts;
        ts.act_id = om.act_id; ts.hint = new_hint; ts.group_id = fd.group_id;
        ts.role = OccRole::IMAGINED; ts.source_time_ms = lifetime_ms; ts.receipt_ms = lifetime_ms;
        ts.public_release_seq = om.max_public_release_seq;
        std::memcpy(ts.z_256, bo.primary_z_fp32, sizeof(ts.z_256));
        traj_hist_->append_step(fd.traj_id, ts);

        // Unified prospective cohort: seal directly from live native AsOfContext!
        if (bi == 0) {
            seal_prospective_commitment(fb.recipes[bi], fb.wms[bi], fb.desc.pred_law,
                                        bo.primary_z_fp32, bo.mode_dispersion, fb.ctx_sigs[bi], lifetime_ms);
        }

        // Optional external Microscope sample (zero cost when disabled!)
        if (microscope_->should_sample(lifetime_ms) && bi == 0) {
            MicroscopeSample ms;
            ms.lifetime_ms = lifetime_ms;
            ms.in_silence = metrics_.in_silence;
            ms.act_id = om.act_id; ms.traj_id = fd.traj_id; ms.group_id = fd.group_id;
            ms.role = om.role; ms.profile_id = fb.desc.law_profile_ref;
            ms.model_version = om.model_version; ms.h_version = om.h_version;
            ms.context_contributors = fb.recipes[bi].slot_count;
            ms.has_alt = bo.emitted_alt != 0;
            ms.matched_obs_cos_err = last_matched_err_;
            for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) ms.parents[k] = bo.contributing_parents[k];
            std::memcpy(ms.primary_z, bo.primary_z_fp32, sizeof(ms.primary_z));
            std::memcpy(ms.alt_z, bo.alt_z_fp32, sizeof(ms.alt_z));
            std::memcpy(ms.mod_m, fb.desc.mod.m, sizeof(ms.mod_m));
            ms.active_law_weights = metrics_.law_profile_str;
            microscope_->emit_sample(ms);
        }

        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            if (fi < frontiers_.size()) {
                frontiers_[fi].prev_act_id = frontiers_[fi].head_act_id;
                frontiers_[fi].head_act_id = om.act_id;
                frontiers_[fi].head_hint = new_hint;
                frontiers_[fi].branch_local_steps = bo.local_steps_after;
                frontiers_[fi].due_lifetime_ms = bo.next_due_ms;
                frontiers_[fi].last_step_ms = lifetime_ms;
                frontiers_[fi].status = bo.new_status;
                frontiers_[fi].last_role = OccRole::IMAGINED;
                frontiers_[fi].wake_count += 1u;
            }
            if (bo.emitted_alt && frontiers_.size() < cfg_.max_frontiers) {
                OccurrenceMeta aom = om;
                aom.act_id = bo.alt_act_id.valid() ? bo.alt_act_id : om.act_id;
                aom.branch_local_steps = 0u;
                PhysHint ah{};
                if (slab_store_->append_occurrence(fb.out_slab_id, aom, bo.alt_z_fp32, ah, err)) {
                    FrontierDesc child{};
                    slab_store_->id_alloc().alloc_typed(child.traj_id);
                    child.head_act_id = aom.act_id; child.head_hint = ah;
                    child.prev_act_id = fd.head_act_id; child.group_id = fd.group_id;
                    child.branch_local_steps = 0u; child.due_lifetime_ms = bo.next_due_ms;
                    child.status = FrontierStatus::DELAYED; child.last_role = OccRole::IMAGINED;
                    traj_hist_->register_branch(child.traj_id, fd.traj_id, aom.act_id, ah, lifetime_ms);
                    frontiers_.push_back(child);
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.alt_emitted += 1ULL;
                }
            }
        }
        if (assoc_store_->config().enable_a2) {
            A2ContextKey a2k;
            a2k.role = OccRole::IMAGINED; a2k.space_id = geom_.key.space_id;
            a2k.ordered_fp = fb.ctx_sigs[bi];
            assoc_store_->pulse_a2(a2k, bo.primary_z_fp32, lifetime_ms, om.max_public_release_seq);
        }
        if (rdv_index_->enabled()) {
            rdv_index_->try_enqueue_visit(
                {WindowId{1ULL, om.act_id.id.local_seq}, om.act_id, new_hint, OccRole::IMAGINED, lifetime_ms, om.max_public_release_seq, fd.traj_id, fd.group_id},
                bo.primary_z_fp32);
        }
        ++batch_imag;
    }
    sync_slab_delta_to_backend(fb.out_slab_id, err);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.imagined_emitted += batch_imag;
    }

    CognitiveDrives drives;
    const float denom = static_cast<float>(std::max<uint32_t>(1u, batch_imag + batch_park));
    drives.activity_rate = static_cast<float>(batch_imag) / denom;
    drives.mode_dispersion = static_cast<float>(disp_count_ > 0 ? disp_sum_ / disp_count_ : 0.0);
    drives.residual_err = cos_err_count_ > 0 ? static_cast<float>(cos_err_sum_ / cos_err_count_) : 0.0f;
    drives.recall_gain = metrics_.a1_entries > 0 ? 0.25f : 0.0f;
    mod_ctrl_->update(lifetime_ms, drives, last_rel_seq_, false);
}

bool ContinuumEngine::has_ready_work(uint64_t elapsed_ms) const {
    const uint64_t lifetime_ms = lifetime_offset_ms_ + elapsed_ms;
    if (inflight_.active) return true;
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
    const uint64_t lifetime_ms = lifetime_offset_ms_ + elapsed_ms;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.tick += 1ULL;
        metrics_.lifetime_ms = lifetime_ms;
    }

    // Drain any pending async ModelPackage uploads onto GPU safely
    {
        std::shared_ptr<const ModelPackage> upkg;
        {
            std::lock_guard<std::mutex> ulk(model_upload_mu_);
            if (!model_upload_q_.empty()) { upkg = model_upload_q_.front(); model_upload_q_.pop_front(); }
        }
        if (upkg) {
            std::lock_guard<std::mutex> blk(backend_upload_mu_);
            backend_->upload_model(upkg->device_slot, upkg->weights, nullptr);
        }
    }

    law_reg_->advance_ramps(lifetime_ms);
    ingest_world_packets(lifetime_ms, err);

    // Poll in-flight async GPU batch if active
    if (inflight_.active) {
        bool done = false;
        if (!backend_->poll_batch_async(inflight_.handle, done, inflight_.outs.data(), &inflight_.stats, err)) {
            slab_store_->release_batch_leases(inflight_.leases);
            inflight_.active = false;
            return false;
        }
        if (done) finalize_inflight_batch(inflight_, lifetime_ms, err);
    }

    // Fair round-robin due-time frontier selection
    if (!inflight_.active && !lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::PROPAGATION))) {
        const auto t_prep0 = std::chrono::steady_clock::now();
        std::vector<size_t> due_idx;
        uint32_t cnt_del = 0, cnt_pk = 0, cnt_wt = 0, cnt_rdy = 0;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            const size_t n = frontiers_.size();
            for (size_t off = 0; off < n; ++off) {
                const size_t idx = (sched_cursor_ + off) % n;
                const auto& fd = frontiers_[idx];
                if (fd.status == FrontierStatus::PARKED) { ++cnt_pk; continue; }
                if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) { ++cnt_wt; continue; }
                if (fd.status == FrontierStatus::READY ||
                    (fd.status == FrontierStatus::DELAYED && fd.due_lifetime_ms <= lifetime_ms)) {
                    ++cnt_rdy;
                    if (due_idx.size() < cfg_.batch_target) due_idx.push_back(idx);
                } else {
                    ++cnt_del;
                }
            }
            if (!due_idx.empty()) sched_cursor_ = (due_idx.back() + 1u) % std::max<size_t>(1u, n);
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.active_frontiers = static_cast<uint32_t>(due_idx.size());
            metrics_.delayed_frontiers = cnt_del;
            metrics_.parked_frontiers = cnt_pk;
            metrics_.waiting_frontiers = cnt_wt;
            metrics_.ready_breadth = cnt_rdy;
        }

        if (!due_idx.empty()) {
            const ModulationSnapshot mod = mod_ctrl_->snapshot();
            const LawProfileDesc* routed = law_reg_->sample_route(LawFamily::PREDICTION, next_batch_id_, lifetime_ms, 0.5f);
            PredLaw batch_pred = routed ? static_cast<PredLaw>(routed->impl_id) : cfg_.pred_law;
            auto model_pkg = model_bank_->route_for_regime(static_cast<uint64_t>(world_->regime()));
            if ((batch_pred == PredLaw::P2A || batch_pred == PredLaw::P2B) && !model_pkg) {
                batch_pred = PredLaw::P1;
            }
            auto rdv_snap = rdv_index_->snapshot();
            auto evid_view = matcher_->evidence_view();

            inflight_ = InFlightBatch{};
            inflight_.frontier_indices = due_idx;
            inflight_.items.resize(due_idx.size());
            inflight_.wms.resize(due_idx.size());
            inflight_.recipes.resize(due_idx.size());
            inflight_.ctx_sigs.resize(due_idx.size());
            inflight_.outs.resize(due_idx.size());
            std::vector<uint32_t> ref_slabs;

            for (size_t bi = 0; bi < due_idx.size(); ++bi) {
                FrontierDesc fd;
                { std::lock_guard<std::mutex> flk(frontiers_mu_); fd = frontiers_[due_idx[bi]]; }
                MultiRouteInput mri;
                mri.frontier = fd;
                mri.head_time_ms = fd.head_source_time_ms;
                mri.head_release_seq = fd.head_release_seq;
                mri.now_ms = lifetime_ms;
                mri.regime_key = static_cast<uint64_t>(world_->regime());
                mri.mod = mod;
                mri.geom = geom_;
                mri.model_pkg = model_pkg;
                mri.rdv_snap = rdv_snap;
                mri.evid_view = evid_view;
                if (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, mri.z_head) != ResolveStatus::EXACT) {
                    std::memset(mri.z_head, 0, sizeof(mri.z_head));
                }
                mri.ctx_sig_hash = compute_ctx_sig(mri.z_head, fd.last_role, 0);
                mri.a2_key.role = OccRole::IMAGINED;
                mri.a2_key.space_id = geom_.key.space_id;
                mri.a2_key.ordered_fp = mri.ctx_sig_hash;

                auto cbo = ctx_builder_->build_multi_route(mri, *traj_hist_, *grp_hist_,
                                                           *slab_store_, *assoc_store_, *a3_store_, *disp_store_);
                inflight_.items[bi] = cbo.item;
                inflight_.wms[bi] = cbo.watermarks;
                inflight_.recipes[bi] = cbo.recipe;
                inflight_.ctx_sigs[bi] = mri.ctx_sig_hash;
                if (cbo.a1_merged_count > 0 || cbo.cold_recalls > 0) {
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    metrics_.a1_pre_shortlist_hits += cbo.a1_merged_count;
                    metrics_.cold_recalls += cbo.cold_recalls;
                }
                if (fd.head_hint.has_hint()) ref_slabs.push_back(fd.head_hint.slab_id);
                for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                    if (cbo.item.slots[s].present && cbo.item.slots[s].hint.has_hint()) {
                        ref_slabs.push_back(cbo.item.slots[s].hint.slab_id);
                    }
                }
            }

            const uint32_t need_out = static_cast<uint32_t>(due_idx.size()) * 2u;
            if (!ensure_write_slab(lifetime_ms, need_out, output_slab_id_, err)) return false;
            SlabHeader osh;
            slab_store_->get_slab_header(output_slab_id_, osh);
            slab_store_->acquire_batch_leases(ref_slabs.data(), static_cast<uint32_t>(ref_slabs.size()), inflight_.leases);

            LogicalId base_id;
            slab_store_->id_alloc().alloc_batch(need_out, base_id);

            inflight_.desc = PreparedWorkQueueDescriptor{};
            inflight_.desc.batch_id = next_batch_id_++;
            inflight_.desc.ready_count = static_cast<uint32_t>(due_idx.size());
            inflight_.desc.bucket_size = inflight_.desc.ready_count;
            inflight_.desc.batch_lifetime_ms = lifetime_ms;
            inflight_.desc.law_profile_ref = routed ? routed->profile_id : prof_p1_;
            inflight_.desc.pred_law = batch_pred;
            inflight_.desc.sel_law = cfg_.sel_law;
            inflight_.desc.feature_law = cfg_.feature_law;
            inflight_.desc.tangent_control = cfg_.tangent_control ? 1u : 0u;
            inflight_.desc.output_slab_id = output_slab_id_;
            inflight_.desc.output_row_offset = osh.valid_len;
            inflight_.desc.output_capacity = need_out;
            inflight_.desc.mod = mod;
            inflight_.desc.batch_max_public_release_seq = last_rel_seq_;
            inflight_.desc.reserved_id_ns_epoch = base_id.ns_epoch;
            inflight_.desc.reserved_id_base_seq = base_id.local_seq;
            inflight_.out_slab_id = output_slab_id_;
            inflight_.out_offset = osh.valid_len;

            const auto t_prep1 = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.prep_ms = std::chrono::duration<double, std::milli>(t_prep1 - t_prep0).count();
            }

            if (backend_->submit_batch_async(inflight_.desc, inflight_.items.data(),
                                             inflight_.leases.data(),
                                             static_cast<uint32_t>(inflight_.leases.size()),
                                             inflight_.handle, err)) {
                inflight_.active = true;
            } else {
                slab_store_->release_batch_leases(inflight_.leases);
                return false;
            }
        }
    }

    if (cfg_.ckpt_interval_ms > 0 && !ckpt_store_->dir().empty() &&
        lifetime_ms >= last_ckpt_ms_ + cfg_.ckpt_interval_ms) {
        enqueue_checkpoint_async(wall_ms_now(), false);
        last_ckpt_ms_ = lifetime_ms;
    }

    auto ss = slab_store_->stats();
    std::lock_guard<std::mutex> lk(stats_mu_);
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

void ContinuumEngine::set_silence_window(uint64_t start_ms, uint64_t end_ms) {
    cfg_.silence_start_ms = start_ms; cfg_.silence_end_ms = end_ms;
}

}  // namespace v4
