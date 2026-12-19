// SynapticContinuum V4 — Integrated S1/S2/S3 living-loop engine core.
// Applies G1 fixes (#1 observed-anchor commitments + same-group P1 gating,
// #2 incremental delta slab sync, #3 EG2 birth_cos_dist=0.08, #4 alt branch publishing).

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr size_t kMaxRetainedWindows = 256u;

const char* pred_name(PredLaw p) {
    switch (p) {
        case PredLaw::P0:  return "P0";
        case PredLaw::P1:  return "P1";
        case PredLaw::P2A: return "P2a";
        case PredLaw::P2B: return "P2b";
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
        case IndexMode::ON:  return "on";
        case IndexMode::LAG: return "lag";
        case IndexMode::OFF: return "off";
    }
    return "off";
}

const char* rep_name(HBasisMode h) {
    switch (h) {
        case HBasisMode::H0_ABSENT:          return "H0";
        case HBasisMode::H1A_VARIANCE:       return "H1a";
        case HBasisMode::H1B_MIXED_CONTRAST: return "H1b";
    }
    return "H0";
}

std::string build_profile_str(const EngineConfig& cfg) {
    std::string s;
    s += pred_name(cfg.pred_law); s += "_";
    s += sel_name(cfg.sel_law);   s += "_";
    s += ctx_name(cfg.context_law); s += "_";
    s += cfg.enable_a3 ? "A3" : (cfg.enable_a1 ? "A1" : "A0");
    s += "_"; s += rep_name(cfg.rep_mode);
    s += cfg.enable_d1 ? "_D1" : "_D0";
    s += "_idx-"; s += idx_name(cfg.index_mode);
    return s;
}

uint64_t wall_ms_now() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

}  // namespace

ContinuumEngine::ContinuumEngine() = default;
ContinuumEngine::~ContinuumEngine() { shutdown(); }

bool ContinuumEngine::init(const EngineConfig& cfg,
                           std::unique_ptr<IBatchBackend> backend,
                           std::string* err) {
    shutdown();
    if (!backend) {
        if (err) *err = "continuum_engine: null backend";
        return false;
    }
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
    sample_store_ = std::make_unique<SampleStore>();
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
        const char* cands[] = {
            "/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin",
            "/mnt/work/v4_scratch/fixtures/eg2_fixture.bin",
            nullptr
        };
        bool loaded = false;
        for (int i = 0; cands[i] != nullptr; ++i) {
            if (world_->load_fixture(cands[i], geom_, nullptr)) { loaded = true; break; }
        }
        if (!loaded) {
            if (err) *err = "continuum_engine: no fixture found (pass --fixture)";
            return false;
        }
    }
    world_->reset(cfg_.seed, 1ULL, cfg_.silence_start_ms, cfg_.silence_end_ms);
    matcher_ = std::make_unique<EvidenceMatcher>(cfg_.initial_ns_epoch + 1000ULL);

    active_model_.zero_init();
    model_uploaded_ = false;
    lifetime_offset_ms_ = 0;

    DeviceMetrics dm = backend_->query_device_metrics();
    metrics_ = EngineMetrics{};
    metrics_.backend_name = dm.backend_name;
    metrics_.device_name = dm.device_name;
    metrics_.host_id = cfg_.host_id;
    metrics_.vram_allocated_bytes = dm.vram_allocated_bytes;
    metrics_.vram_free_bytes = dm.vram_free_bytes;
    metrics_.law_profile_str = build_profile_str(cfg_);

    // Optional restore or fork from saved checkpoint root
    if (!cfg_.fork_from_dir.empty() && !cfg_.ckpt_out_dir.empty()) {
        auto rr = ckpt_store_->fork_from(cfg_.fork_from_dir, cfg_.ckpt_out_dir,
                                         cfg_.lineage_id, wall_ms_now());
        if (!rr.ok) {
            if (err) *err = "fork failed: " + rr.error;
            return false;
        }
        apply_restored_payload(rr);
    } else if (!cfg_.ckpt_in_dir.empty()) {
        CheckpointConfig icfg = ckcfg;
        icfg.dir = cfg_.ckpt_in_dir;
        CheckpointStore instore(icfg);
        auto rr = instore.restore(wall_ms_now());
        if (!rr.ok) {
            if (err) *err = "restore failed: " + rr.error;
            return false;
        }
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

    // Seed initial real G0 episodes (same-group linked for P1!)
    {
        std::vector<ObservationPacket> pkts;
        world_->inject_episode(EpisodeKind::MOTION_ROLL_DROP, 0, 0, pkts, cfg_.world_step_ms, false);
        world_->inject_episode(EpisodeKind::SUPPORT_LOSS, 0, 0, pkts, cfg_.world_step_ms, false);
        world_->inject_episode(EpisodeKind::FRAGILE_VS_SOFT, 0, 0, pkts, cfg_.world_step_ms, true);
        for (const auto& p : pkts) {
            OccurrenceMeta om{};
            if (!slab_store_->id_alloc().alloc_typed(om.act_id)) continue;
            om.geom_key = p.geom_key;
            om.group_id = p.group_id;
            om.role = p.role;
            om.time_domain = p.time_domain;
            om.source_time_ms = p.source_time_ms;
            om.receipt_lifetime_ms = p.receipt_lifetime_ms;
            om.public_release_seq = p.public_release_seq;
            om.max_public_release_seq = p.public_release_seq;
            PhysHint h{};
            if (!slab_store_->append_occurrence(active_write_slab_, om, p.z_256, h, err)) continue;

            // Fix #1: require SAME group_id before linking (z_i, y_i) P1 transition pair!
            for (auto it = retained_windows_.rbegin(); it != retained_windows_.rend(); ++it) {
                if (!it->has_next && it->role == OccRole::OBSERVED_REPORT &&
                    it->group_id == p.group_id) {
                    it->next_act_id = om.act_id;
                    it->next_hint = h;
                    std::memcpy(it->z_next, p.z_256, sizeof(it->z_next));
                    it->dt_ms = static_cast<float>(cfg_.world_step_ms);
                    it->has_next = 1u;
                    break;
                }
            }
            CandidateWindow cw{};
            slab_store_->id_alloc().alloc_typed(cw.window_id);
            cw.group_id = p.group_id;
            cw.anchor_act_id = om.act_id;
            cw.anchor_hint = h;
            std::memcpy(cw.z_anchor, p.z_256, sizeof(cw.z_anchor));
            cw.role = p.role;
            cw.route = DiscoveryRoute::OWN;
            cw.public_release_seq = p.public_release_seq;
            retained_windows_.push_back(cw);
            if (rdv_index_->enabled()) {
                rdv_index_->observe_visit({cw.window_id, om.act_id, h, p.role, 0, p.public_release_seq}, p.z_256);
            }
            if (assoc_store_->config().enable_a1) {
                A1PrimeKey pk{cw.window_id, p.role, {0, 0, 0}, 1u};
                assoc_store_->pulse_a1(pk, om.act_id, h, 0, om.act_id.id, p.public_release_seq);
            }
            metrics_.observed_ingested += 1ULL;
            last_rel_seq_ = std::max(last_rel_seq_, p.public_release_seq);
        }
        sync_slab_delta_to_backend(active_write_slab_, err);
    }

    frontiers_.clear();
    for (uint32_t i = 0; i < cfg_.initial_frontiers && !retained_windows_.empty(); ++i) {
        const CandidateWindow& cw = retained_windows_[i % retained_windows_.size()];
        FrontierDesc fd;
        slab_store_->id_alloc().alloc_typed(fd.traj_id);
        fd.head_act_id = cw.anchor_act_id;
        fd.head_hint = cw.anchor_hint;
        fd.due_lifetime_ms = lifetime_offset_ms_;
        fd.status = FrontierStatus::READY;
        fd.last_role = OccRole::OBSERVED_REPORT;
        frontiers_.push_back(fd);
    }
    init_s4();
    initialized_ = true;
    return true;
}

void ContinuumEngine::shutdown() {
    if (backend_) {
        backend_->shutdown();
        backend_.reset();
    }
    initialized_ = false;
}

bool ContinuumEngine::ensure_write_slab(uint64_t now_ms,
                                        uint32_t need_rows,
                                        uint32_t& out_slab_id,
                                        std::string* err) {
    const SlabRecord* sr = slab_store_->get_slab(out_slab_id);
    if (sr && (sr->valid_len + need_rows <= cfg_.rows_per_slab)) return true;

    uint32_t fresh = slab_store_->allocate_writing_slab(now_ms);
    if (fresh == V4_NO_SLOT) {
        uint32_t rec = slab_store_->reclaim_retired_eligible();
        metrics_.slab_reclaims += rec;
        fresh = slab_store_->allocate_writing_slab(now_ms);
    }
    if (fresh == V4_NO_SLOT) {
        uint32_t victim = V4_NO_SLOT;
        uint64_t oldest_ms = UINT64_MAX;
        for (uint32_t sid = 0; sid < cfg_.n_slabs; ++sid) {
            if (sid == active_write_slab_ || sid == out_slab_id) continue;
            const SlabRecord* cand = slab_store_->get_slab(sid);
            if (!cand || cand->lifecycle != SlabLifecycle::PUBLISHED || cand->active_leases > 0) continue;
            bool pinned = false;
            for (const auto& fd : frontiers_) {
                if (fd.head_hint.has_hint() && fd.head_hint.slab_id == sid) { pinned = true; break; }
            }
            if (!pinned && cand->created_ms <= oldest_ms) { oldest_ms = cand->created_ms; victim = sid; }
        }
        if (victim != V4_NO_SLOT) {
            const SlabRecord* vsr = slab_store_->get_slab(victim);
            if (vsr && vsr->valid_len > 0) {
                WarmWindowEntry w{};
                slab_store_->id_alloc().alloc_typed(w.window_id);
                w.start_act_id = vsr->act_ids[0];
                w.end_act_id = vsr->act_ids[vsr->valid_len - 1u];
                w.geom_key = geom_.key;
                w.role = OccRole::IMAGINED;
                w.rclass = RetentionClass::ENDOGENOUS;
                w.start_time_ms = vsr->created_ms;
                w.end_time_ms = now_ms;
                w.max_public_release_seq = vsr->max_public_release_seq;
                w.z_start_fp16.assign(vsr->z_fp16.begin(), vsr->z_fp16.begin() + V4_DIM);
                const size_t end_off = static_cast<size_t>(vsr->valid_len - 1u) * V4_DIM;
                w.z_end_fp16.assign(vsr->z_fp16.begin() + static_cast<ptrdiff_t>(end_off),
                                    vsr->z_fp16.begin() + static_cast<ptrdiff_t>(end_off + V4_DIM));
                slab_store_->store_warm_window(w, &geom_);
                metrics_.slab_demotions += 1ULL;
            }
            slab_store_->request_retire(victim, now_ms);
            if (slab_store_->try_reclaim(victim)) metrics_.slab_reclaims += 1ULL;
            fresh = slab_store_->allocate_writing_slab(now_ms);
        }
    }
    if (fresh == V4_NO_SLOT) {
        if (err) *err = "continuum_engine: no free slab available";
        return false;
    }
    slab_store_->publish_slab(fresh, now_ms);
    out_slab_id = fresh;
    slab_synced_len_[fresh] = 0u;
    return true;
}

// Fix #2: incremental delta upload [prev_synced .. valid_len) instead of full slab!
bool ContinuumEngine::sync_slab_delta_to_backend(uint32_t slab_id, std::string* err) {
    const SlabRecord* sr = slab_store_->get_slab(slab_id);
    if (!sr || sr->valid_len == 0) return true;
    const uint32_t prev = slab_synced_len_[slab_id];
    if (sr->valid_len <= prev) return true;
    const uint32_t delta = sr->valid_len - prev;
    bool ok = backend_->upload_slab_meta_and_rows(
        slab_id, sr->gen, sr->valid_len, prev, delta,
        sr->act_ids.data() + prev,
        sr->z_fp16.data() + static_cast<size_t>(prev) * V4_DIM,
        err);
    if (ok) slab_synced_len_[slab_id] = sr->valid_len;
    return ok;
}

void ContinuumEngine::ingest_world_packets(uint64_t lifetime_ms, std::string* err) {
    // Advance world clock & enqueue emitted packets into real-time prefix release queue (Fix #2)
    const uint64_t rel_sim_ms = (lifetime_ms >= lifetime_offset_ms_)
                                    ? (lifetime_ms - lifetime_offset_ms_)
                                    : 0ULL;
    metrics_.in_silence = world_->in_silence_window(rel_sim_ms);
    if (lifetime_ms >= last_world_sim_ms_ + cfg_.world_step_ms || last_world_sim_ms_ == 0) {
        std::vector<ObservationPacket> new_pkts;
        world_->advance_to(lifetime_ms, lifetime_ms, new_pkts);
        last_world_sim_ms_ = lifetime_ms;
        metrics_.sim_ms = world_->current_sim_ms();
        for (auto& np : new_pkts) {
            pending_world_pkts_.push_back(std::move(np));
        }
        std::stable_sort(pending_world_pkts_.begin(), pending_world_pkts_.end(),
                         [](const ObservationPacket& a, const ObservationPacket& b) {
                             if (a.source_time_ms != b.source_time_ms) {
                                 return a.source_time_ms < b.source_time_ms;
                             }
                             return a.public_release_seq < b.public_release_seq;
                         });
    }

    // Release ONLY packets whose declared source_time_ms <= lifetime_ms (strictly 0 in silence!).
    std::vector<ObservationPacket> pkts;
    if (!metrics_.in_silence && !pending_world_pkts_.empty()) {
        std::vector<ObservationPacket> remaining;
        remaining.reserve(pending_world_pkts_.size());
        for (auto& qp : pending_world_pkts_) {
            if (qp.source_time_ms <= lifetime_ms) {
                pkts.push_back(std::move(qp));
            } else {
                remaining.push_back(std::move(qp));
            }
        }
        pending_world_pkts_ = std::move(remaining);
    }

    if (pkts.empty()) {
        step_s4_organs_and_initiative(lifetime_ms, pkts);
        return;
    }

    if (!ensure_write_slab(lifetime_ms, static_cast<uint32_t>(pkts.size()), active_write_slab_, err)) {
        step_s4_organs_and_initiative(lifetime_ms, pkts);
        return;
    }

    // Strictly per-packet causal order:
    //   (a) match PRIOR commitments (receipt_seq < p.public_release_seq)
    //   (b) append p to SlabStore & record transition sample
    //   (c) emit observed-anchor commitment for future p(t + horizon)
    for (const auto& p : pkts) {
        std::vector<EvidenceRecord> evs;
        matcher_->ingest_observation(p, evs);
        metrics_.evidence_matched += evs.size();
        for (const auto& ev : evs) {
            if (ev.valid_prospective) {
                metrics_.prospective_clean += 1ULL;
                cos_err_sum_ += ev.cosine_error;
                cos_err_count_ += 1ULL;
                p1_err_sum_ += ev.cosine_error;
                p1_err_cnt_ += 1ULL;
            } else if (ev.leaked_cut) {
                metrics_.leaked_rejected += 1ULL;
            }
        }

        OccurrenceMeta om{};
        if (!slab_store_->id_alloc().alloc_typed(om.act_id)) continue;
        om.geom_key = p.geom_key;
        om.group_id = p.group_id;
        om.role = p.role;
        om.time_domain = p.time_domain;
        om.source_time_ms = p.source_time_ms;
        om.receipt_lifetime_ms = p.receipt_lifetime_ms;
        om.public_release_seq = p.public_release_seq;
        om.max_public_release_seq = p.public_release_seq;
        om.source_id_hash = p.source_id_hash;

        PhysHint h{};
        if (!slab_store_->append_occurrence(active_write_slab_, om, p.z_256, h, err)) {
            metrics_.nonfinite_rejects += 1ULL;
            continue;
        }
        metrics_.observed_ingested += 1ULL;
        last_rel_seq_ = std::max(last_rel_seq_, p.public_release_seq);

        CandidateWindow* matched_prev = nullptr;
        for (auto it = retained_windows_.rbegin(); it != retained_windows_.rend(); ++it) {
            if (!it->has_next && it->role == OccRole::OBSERVED_REPORT &&
                it->group_id == p.group_id) {
                it->next_act_id = om.act_id;
                it->next_hint = h;
                std::memcpy(it->z_next, p.z_256, sizeof(it->z_next));
                it->dt_ms = static_cast<float>(cfg_.world_step_ms);
                it->has_next = 1u;
                matched_prev = &(*it);
                break;
            }
        }
        if (matched_prev) {
            record_observed_transition_sample(*matched_prev, p, lifetime_ms);
        }

        emit_observed_anchor_commitment(p, om.act_id, lifetime_ms);

        CandidateWindow cw{};
        slab_store_->id_alloc().alloc_typed(cw.window_id);
        cw.group_id = p.group_id;
        cw.anchor_act_id = om.act_id;
        cw.anchor_hint = h;
        std::memcpy(cw.z_anchor, p.z_256, sizeof(cw.z_anchor));
        cw.role = p.role;
        cw.route = DiscoveryRoute::OWN;
        cw.public_release_seq = p.public_release_seq;
        cw.rel_time_ms = 0;
        retained_windows_.push_back(cw);
        if (retained_windows_.size() > kMaxRetainedWindows) {
            retained_windows_.erase(retained_windows_.begin());
        }

        if (rdv_index_->enabled()) {
            rdv_index_->observe_visit({cw.window_id, om.act_id, h, p.role, lifetime_ms, p.public_release_seq}, p.z_256);
        }
        if (assoc_store_->config().enable_a1) {
            A1PrimeKey pk{cw.window_id, p.role, {0, 0, 0}, 1u};
            assoc_store_->pulse_a1(pk, om.act_id, h, lifetime_ms, om.act_id.id, p.public_release_seq);
        }
        if (cfg_.enable_a3 && retained_windows_.size() >= 2) {
            const uint64_t src_kh = p.geom_key.space_id ^ (p.action_code << 8);
            a3_store_->nominate(src_kh, 1u, cw.window_id, om.act_id, h, p.role,
                                p.group_id.id.local_seq, lifetime_ms, p.public_release_seq);
        }
        for (auto& fd : frontiers_) {
            if (fd.status == FrontierStatus::PARKED) {
                fd.status = FrontierStatus::DELAYED;
                fd.due_lifetime_ms = lifetime_ms;
                fd.head_act_id = om.act_id;
                fd.head_hint = h;
                fd.last_role = OccRole::OBSERVED_REPORT;
                break;
            }
        }
    }
    sync_slab_delta_to_backend(active_write_slab_, err);
    step_s4_organs_and_initiative(lifetime_ms, pkts);
}

bool ContinuumEngine::step(uint64_t elapsed_ms, std::string* err) {
    if (!initialized_) {
        if (err) *err = "continuum_engine: not initialized";
        return false;
    }
    const uint64_t lifetime_ms = lifetime_offset_ms_ + elapsed_ms;
    metrics_.tick += 1ULL;
    metrics_.lifetime_ms = lifetime_ms;

    ingest_world_packets(lifetime_ms, err);
    maybe_run_learner(lifetime_ms);

    std::vector<size_t> due_idx;
    uint32_t cnt_delayed = 0, cnt_parked = 0;
    for (size_t i = 0; i < frontiers_.size(); ++i) {
        auto& fd = frontiers_[i];
        if (fd.status == FrontierStatus::PARKED) { ++cnt_parked; continue; }
        if (fd.status == FrontierStatus::READY ||
            (fd.status == FrontierStatus::DELAYED && fd.due_lifetime_ms <= lifetime_ms)) {
            due_idx.push_back(i);
            if (due_idx.size() >= cfg_.batch_target) break;
        } else if (fd.status == FrontierStatus::DELAYED) {
            ++cnt_delayed;
        }
    }
    metrics_.delayed_frontiers = cnt_delayed;
    metrics_.parked_frontiers = cnt_parked;
    metrics_.active_frontiers = static_cast<uint32_t>(due_idx.size());

    if (!due_idx.empty()) {
        std::vector<PreparedContextItem> items(due_idx.size());
        std::vector<ContextWatermarks> wms(due_idx.size());
        std::vector<uint32_t> referenced_slabs;
        referenced_slabs.reserve(due_idx.size() * 4u);

        for (size_t bi = 0; bi < due_idx.size(); ++bi) {
            const FrontierDesc& fd = frontiers_[due_idx[bi]];
            ContextBuildInput cbi;
            cbi.frontier = fd;
            cbi.now_ms = lifetime_ms;
            cbi.head_release_seq = last_rel_seq_;
            cbi.mod_release_seq = mod_ctrl_->snapshot().max_public_release_seq;
            cbi.model_slot_idx = model_uploaded_ ? active_model_slot_ : V4_NO_MODEL_SLOT;
            cbi.model_release_seq = active_model_.max_public_release_seq;
            cbi.horizon_ms = static_cast<float>(cfg_.world_step_ms);
            cbi.horizon_known = 1u;
            cbi.d1_key_hash = geom_.key.space_id;
            if (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, cbi.z_head) != ResolveStatus::EXACT) {
                std::memset(cbi.z_head, 0, sizeof(cbi.z_head));
            }
            cbi.pool = retained_windows_;
            cbi.a2_key.role = OccRole::IMAGINED;
            cbi.a2_key.space_id = geom_.key.space_id;
            cbi.a2_key.ordered_fp = hash_logical_id(fd.traj_id.id);

            auto cb_out = ctx_builder_->build(cbi, slab_store_.get(), assoc_store_.get(),
                                              rdv_index_.get(), &retained_windows_);
            if (cb_out.a1_merged_count > 0) metrics_.a1_pre_shortlist_hits += cb_out.a1_merged_count;
            if (cfg_.enable_d1) {
                cb_out.item.d1_disp_offset = disp_store_->query_offset(geom_.key.space_id, 0);
            }
            items[bi] = cb_out.item;
            wms[bi] = cb_out.watermarks;
            if (fd.head_hint.has_hint()) referenced_slabs.push_back(fd.head_hint.slab_id);
            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                if (items[bi].slots[s].present && items[bi].slots[s].hint.has_hint()) {
                    referenced_slabs.push_back(items[bi].slots[s].hint.slab_id);
                }
            }
        }

        const uint32_t need_out = static_cast<uint32_t>(due_idx.size()) * 2u;
        if (!ensure_write_slab(lifetime_ms, need_out, output_slab_id_, err)) return false;
        const SlabRecord* osr = slab_store_->get_slab(output_slab_id_);
        const uint32_t out_offset = osr ? osr->valid_len : 0u;

        std::vector<SlabReadLease> leases;
        slab_store_->acquire_batch_leases(referenced_slabs.data(),
                                          static_cast<uint32_t>(referenced_slabs.size()), leases);

        PreparedWorkQueueDescriptor desc{};
        desc.batch_id = next_batch_id_++;
        desc.ready_count = static_cast<uint32_t>(due_idx.size());
        desc.bucket_size = desc.ready_count;
        desc.batch_lifetime_ms = lifetime_ms;
        desc.pred_law = (cfg_.pred_law == PredLaw::P2A || cfg_.pred_law == PredLaw::P2B) && !model_uploaded_
                            ? PredLaw::P1
                            : cfg_.pred_law;
        desc.sel_law = cfg_.sel_law;
        desc.feature_law = cfg_.feature_law;
        desc.tangent_control = cfg_.tangent_control ? 1u : 0u;
        desc.output_slab_id = output_slab_id_;
        desc.output_row_offset = out_offset;
        desc.output_capacity = need_out;
        desc.mod = mod_ctrl_->snapshot();
        desc.batch_max_public_release_seq = last_rel_seq_;

        std::vector<BatchOutputItem> outs(due_idx.size());
        BatchProfileStats stats{};
        bool ok = backend_->execute_batch(desc, items.data(), leases.data(),
                                          static_cast<uint32_t>(leases.size()),
                                          outs.data(), &stats, err);
        slab_store_->release_batch_leases(leases);
        if (!ok) return false;

        metrics_.batches_executed += 1ULL;
        metrics_.stale_hint_misses += stats.stale_hint_misses;
        metrics_.nonfinite_rejects += stats.nonfinite_rejects;
        metrics_.last_batch_ms = stats.total_ms;
        metrics_.last_compute_ms = stats.stage_compute_ms;
        metrics_.last_gather_ms = stats.stage_gather_ms;
        metrics_.items_per_sec = (stats.total_ms > 1e-6) ? (desc.ready_count * 1000.0 / stats.total_ms) : 0.0;
        metrics_.vram_allocated_bytes = stats.vram_allocated_bytes;
        metrics_.vram_free_bytes = stats.vram_free_bytes;

        uint32_t batch_imagined = 0, batch_parked = 0;
        for (size_t bi = 0; bi < due_idx.size(); ++bi) {
            FrontierDesc& fd = frontiers_[due_idx[bi]];
            const BatchOutputItem& bo = outs[bi];
            fd.branch_local_steps = bo.local_steps_after;
            fd.due_lifetime_ms = bo.next_due_ms;
            fd.last_step_ms = lifetime_ms;
            disp_sum_ += bo.mode_dispersion;
            disp_count_ += 1ULL;

            if (!bo.emitted_primary || bo.nonfinite_rejected) {
                fd.status = FrontierStatus::PARKED;
                metrics_.parked_count += 1ULL;
                ++batch_parked;
                continue;
            }
            OccurrenceMeta om{};
            if (!slab_store_->id_alloc().alloc_typed(om.act_id)) continue;
            om.traj_id = fd.traj_id;
            om.primary_parent = fd.head_act_id;
            om.geom_key = geom_.key;
            om.role = OccRole::IMAGINED;
            om.time_domain = TimeDomain::LIFETIME_MS;
            om.receipt_lifetime_ms = lifetime_ms;
            om.branch_local_steps = bo.local_steps_after;
            om.max_public_release_seq = wms[bi].max_all();
            PhysHint new_hint{};
            if (!slab_store_->append_occurrence(output_slab_id_, om, bo.primary_z_fp32, new_hint, err)) {
                metrics_.nonfinite_rejects += 1ULL;
                fd.status = FrontierStatus::PARKED;
                continue;
            }
            fd.head_act_id = om.act_id;
            fd.head_hint = new_hint;
            fd.status = bo.new_status;
            fd.last_role = OccRole::IMAGINED;
            metrics_.imagined_emitted += 1ULL;
            ++batch_imagined;

            // Fix #4: publish actual alt occurrences & spawn bounded weak branch frontier!
            if (bo.emitted_alt) {
                OccurrenceMeta aom = om;
                if (slab_store_->id_alloc().alloc_typed(aom.act_id)) {
                    aom.branch_local_steps = 0u;
                    PhysHint ah{};
                    if (slab_store_->append_occurrence(output_slab_id_, aom, bo.alt_z_fp32, ah, err)) {
                        metrics_.alt_emitted += 1ULL;
                        if (frontiers_.size() < cfg_.max_frontiers) {
                            FrontierDesc child{};
                            slab_store_->id_alloc().alloc_typed(child.traj_id);
                            child.head_act_id = aom.act_id;
                            child.head_hint = ah;
                            child.branch_local_steps = 0u;
                            child.due_lifetime_ms = bo.next_due_ms;
                            child.status = FrontierStatus::DELAYED;
                            child.last_role = OccRole::IMAGINED;
                            frontiers_.push_back(child);
                        }
                    }
                }
            }
            if (assoc_store_->config().enable_a2) {
                A2ContextKey a2k;
                a2k.role = OccRole::IMAGINED;
                a2k.space_id = geom_.key.space_id;
                a2k.ordered_fp = hash_logical_id(fd.traj_id.id);
                assoc_store_->pulse_a2(a2k, bo.primary_z_fp32, lifetime_ms, om.max_public_release_seq);
            }
        }
        sync_slab_delta_to_backend(output_slab_id_, err);

        CognitiveDrives drives;
        const float denom = static_cast<float>(std::max<uint32_t>(1u, batch_imagined + batch_parked));
        drives.activity_rate = static_cast<float>(batch_imagined) / denom;
        drives.mode_dispersion = static_cast<float>(disp_count_ > 0 ? disp_sum_ / disp_count_ : 0.0);
        drives.residual_err = cos_err_count_ > 0 ? static_cast<float>(cos_err_sum_ / cos_err_count_) : 0.0f;
        drives.recall_gain = metrics_.a1_entries > 0 ? 0.25f : 0.0f;
        mod_ctrl_->update(lifetime_ms, drives, last_rel_seq_, false);
    } else {
        mod_ctrl_->update(lifetime_ms, CognitiveDrives{}, last_rel_seq_, false);
    }

    if (cfg_.ckpt_interval_ms > 0 && !ckpt_store_->dir().empty() &&
        lifetime_ms >= last_ckpt_ms_ + cfg_.ckpt_interval_ms) {
        save_checkpoint(wall_ms_now(), false, nullptr);
    }
    maybe_write_microscope(lifetime_ms);

    auto ss = slab_store_->stats();
    metrics_.hot_bytes = ss.hot_bytes;
    metrics_.warm_bytes = ss.warm_bytes;
    metrics_.cold_bytes = ss.cold_bytes;
    metrics_.rdv_centers = static_cast<uint32_t>(rdv_index_->center_count());
    metrics_.a1_entries = static_cast<uint64_t>(assoc_store_->a1_size());
    metrics_.a3_bridges = static_cast<uint64_t>(a3_store_->size());
    metrics_.d1_entries = static_cast<uint64_t>(disp_store_->size());
    metrics_.mean_cos_error = cos_err_count_ > 0 ? static_cast<float>(cos_err_sum_ / cos_err_count_) : 0.0f;
    metrics_.p1_cos_error = p1_err_cnt_ > 0 ? static_cast<float>(p1_err_sum_ / p1_err_cnt_) : 0.0f;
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
    metrics_.law_profile_str = build_profile_str(cfg_);
}

void ContinuumEngine::set_modulation(const float m[V4_M_DIM], uint64_t lifetime_ms) {
    mod_ctrl_->set_fixed_m(m, lifetime_ms);
    std::memcpy(metrics_.mod_m, mod_ctrl_->snapshot().m, sizeof(metrics_.mod_m));
    metrics_.mod_rev = mod_ctrl_->snapshot().rev;
}

void ContinuumEngine::set_silence_window(uint64_t start_ms, uint64_t end_ms) {
    cfg_.silence_start_ms = start_ms; cfg_.silence_end_ms = end_ms;
}

}  // namespace v4
