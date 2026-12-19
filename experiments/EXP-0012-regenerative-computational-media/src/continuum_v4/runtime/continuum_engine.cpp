// SynapticContinuum V4 — Integrated S1/S2+ living-loop engine implementation.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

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

std::string build_profile_str(const EngineConfig& cfg) {
    std::string s;
    s += pred_name(cfg.pred_law);
    s += "_";
    s += sel_name(cfg.sel_law);
    s += "_";
    s += ctx_name(cfg.context_law);
    s += cfg.enable_a1 ? "_A1" : "_A0";
    s += "_idx-";
    s += idx_name(cfg.index_mode);
    return s;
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

    // 1. Initialize real Matryoshka geometry profile (EmbeddingGemma-2 256D)
    geom_.init_matryoshka_identity_scaled(1ULL, 1u);
    geom_.model_id = "mlx-community/embeddinggemma-2-8bit";
    geom_.prompt_profile = "task: sentence similarity | query: ";

    // 2. Initialize backend with safe lease clamping
    BackendInitConfig bcfg;
    bcfg.device_index = cfg_.device_index;
    bcfg.n_slabs = cfg_.n_slabs;
    bcfg.rows_per_slab = cfg_.rows_per_slab;
    bcfg.max_model_slots = cfg_.max_model_slots;
    bcfg.max_batch_items = std::max<uint32_t>(cfg_.batch_target * 2u, 64u);
    bcfg.lease_cap_bytes = cfg_.vram_lease_bytes;
    if (!backend_->init(bcfg, err)) return false;
    if (!backend_->upload_proj32(geom_, err)) return false;

    // 3. Initialize SlabStore, AssociationStore, RendezvousIndex, ContextBuilder
    SlabStoreConfig scfg;
    scfg.n_slabs = cfg_.n_slabs;
    scfg.rows_per_slab = cfg_.rows_per_slab;
    scfg.initial_ns_epoch = cfg_.initial_ns_epoch;
    slab_store_ = std::make_unique<SlabStore>(scfg);
    slab_synced_.assign(cfg_.n_slabs, 0u);

    AssociationConfig acfg;
    acfg.enable_a1 = cfg_.enable_a1;
    acfg.enable_a2 = cfg_.enable_a2;
    assoc_store_ = std::make_unique<AssociationStore>(acfg);

    RendezvousConfig rcfg;
    rcfg.enabled = (cfg_.index_mode != IndexMode::OFF);
    rcfg.lag_ms = (cfg_.index_mode == IndexMode::LAG) ? cfg_.index_lag_ms : 0ULL;
    rdv_index_ = std::make_unique<RendezvousIndex>(rcfg);

    ContextBuilderConfig cbcfg;
    cbcfg.law = cfg_.context_law;
    ctx_builder_ = std::make_unique<ContextBuilder>(cbcfg);

    // 4. Initialize DevWorld & EvidenceMatcher
    world_ = std::make_unique<DevWorld>();
    if (!cfg_.fixture_path.empty()) {
        if (!world_->load_fixture(cfg_.fixture_path, geom_, err)) return false;
    } else {
        // Fallback check common fixture locations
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

    // 5. Allocate initial write slab & output slab
    active_write_slab_ = slab_store_->allocate_writing_slab(0);
    output_slab_id_ = slab_store_->allocate_writing_slab(0);
    if (active_write_slab_ == V4_NO_SLOT || output_slab_id_ == V4_NO_SLOT) {
        if (err) *err = "continuum_engine: failed to allocate initial slabs";
        return false;
    }
    slab_store_->publish_slab(active_write_slab_, 0);
    slab_store_->publish_slab(output_slab_id_, 0);

    DeviceMetrics dm = backend_->query_device_metrics();
    metrics_ = EngineMetrics{};
    metrics_.backend_name = dm.backend_name;
    metrics_.device_name = dm.device_name;
    metrics_.vram_allocated_bytes = dm.vram_allocated_bytes;
    metrics_.vram_free_bytes = dm.vram_free_bytes;
    metrics_.law_profile_str = build_profile_str(cfg_);
    mod_ = ModulationSnapshot{};

    // 6. Seed initial world observations (before silence) so heads start with real G0 vectors
    //    and P1 has real (z_i -> y_i) episodic transition pairs from v4_world_eg2.bin.
    {
        std::vector<ObservationPacket> pkts;
        world_->inject_episode(EpisodeKind::MOTION_ROLL_DROP, 0, 0, pkts, cfg_.world_step_ms, false);
        world_->inject_episode(EpisodeKind::SUPPORT_LOSS, 0, 0, pkts, cfg_.world_step_ms, false);
        world_->inject_episode(EpisodeKind::FRAGILE_VS_SOFT, 0, 0, pkts, cfg_.world_step_ms, true);
        for (size_t pi = 0; pi < pkts.size(); ++pi) {
            const auto& p = pkts[pi];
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
            if (slab_store_->append_occurrence(active_write_slab_, om, p.z_256, h, err)) {
                if (!retained_windows_.empty()) {
                    CandidateWindow& prev = retained_windows_.back();
                    if (!prev.has_next && prev.role == OccRole::OBSERVED_REPORT) {
                        prev.next_act_id = om.act_id;
                        prev.next_hint = h;
                        std::memcpy(prev.z_next, p.z_256, sizeof(prev.z_next));
                        prev.dt_ms = static_cast<float>(cfg_.world_step_ms);
                        prev.has_next = 1u;
                    }
                }
                CandidateWindow cw{};
                slab_store_->id_alloc().alloc_typed(cw.window_id);
                cw.anchor_act_id = om.act_id;
                cw.anchor_hint = h;
                std::memcpy(cw.z_anchor, p.z_256, sizeof(cw.z_anchor));
                cw.role = p.role;
                cw.route = DiscoveryRoute::OWN;
                cw.public_release_seq = p.public_release_seq;
                retained_windows_.push_back(cw);
                if (rdv_index_->enabled()) {
                    RendezvousPosting rp{cw.window_id, om.act_id, h, p.role, 0, p.public_release_seq};
                    rdv_index_->observe_visit(rp, p.z_256);
                }
                if (assoc_store_->config().enable_a1) {
                    A1PrimeKey pk{cw.window_id, p.role, {0, 0, 0}, 1u};
                    assoc_store_->pulse_a1(pk, om.act_id, h, 0, om.act_id.id, p.public_release_seq);
                }
                metrics_.observed_ingested += 1ULL;
                last_rel_seq_ = std::max(last_rel_seq_, p.public_release_seq);
            }
        }
        sync_slab_to_backend(active_write_slab_, err);
    }

    // Create initial frontiers rooted at earliest real observed occurrences
    frontiers_.clear();
    for (uint32_t i = 0; i < cfg_.initial_frontiers && !retained_windows_.empty(); ++i) {
        const CandidateWindow& cw = retained_windows_[i % retained_windows_.size()];
        FrontierDesc fd;
        slab_store_->id_alloc().alloc_typed(fd.traj_id);
        fd.head_act_id = cw.anchor_act_id;
        fd.head_hint = cw.anchor_hint;
        fd.due_lifetime_ms = 0;
        fd.status = FrontierStatus::READY;
        fd.last_role = OccRole::OBSERVED_REPORT;
        frontiers_.push_back(fd);
    }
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
    if (sr && (sr->valid_len + need_rows <= cfg_.rows_per_slab)) {
        return true;
    }
    uint32_t fresh = slab_store_->allocate_writing_slab(now_ms);
    if (fresh == V4_NO_SLOT) {
        // Reclaim any retired eligible slabs safely (never touches leased slabs!)
        slab_store_->reclaim_retired_eligible();
        fresh = slab_store_->allocate_writing_slab(now_ms);
    }
    if (fresh == V4_NO_SLOT) {
        // Hot->Warm->Cold demotion: retire oldest PUBLISHED slab not actively pinned by
        // current observed ingress or any live frontier head (preserving C4 exact endpoints).
        uint32_t victim = V4_NO_SLOT;
        uint64_t oldest_ms = UINT64_MAX;
        for (uint32_t sid = 0; sid < cfg_.n_slabs; ++sid) {
            if (sid == active_write_slab_ || sid == out_slab_id) continue;
            const SlabRecord* cand = slab_store_->get_slab(sid);
            if (!cand || cand->lifecycle != SlabLifecycle::PUBLISHED || cand->active_leases > 0) {
                continue;
            }
            bool pinned_by_head = false;
            for (const auto& fd : frontiers_) {
                if (fd.head_hint.has_hint() && fd.head_hint.slab_id == sid) {
                    pinned_by_head = true;
                    break;
                }
            }
            if (!pinned_by_head && cand->created_ms <= oldest_ms) {
                oldest_ms = cand->created_ms;
                victim = sid;
            }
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
            }
            slab_store_->request_retire(victim, now_ms);
            slab_store_->try_reclaim(victim);
            fresh = slab_store_->allocate_writing_slab(now_ms);
        }
    }
    if (fresh == V4_NO_SLOT) {
        if (err) *err = "continuum_engine: no free slab available";
        return false;
    }
    slab_store_->publish_slab(fresh, now_ms);
    out_slab_id = fresh;
    slab_synced_[fresh] = 0u;
    return true;
}

bool ContinuumEngine::sync_slab_to_backend(uint32_t slab_id, std::string* err) {
    const SlabRecord* sr = slab_store_->get_slab(slab_id);
    if (!sr || sr->valid_len == 0) return true;
    return backend_->upload_slab_meta_and_rows(
        slab_id, sr->gen, sr->valid_len, 0, sr->valid_len,
        sr->act_ids.data(), sr->z_fp16.data(), err);
}

void ContinuumEngine::ingest_world_packets(uint64_t lifetime_ms, std::string* err) {
    if (lifetime_ms < last_world_sim_ms_ + cfg_.world_step_ms && last_world_sim_ms_ > 0) {
        return;
    }
    std::vector<ObservationPacket> pkts;
    world_->advance_to(lifetime_ms, lifetime_ms, pkts);
    last_world_sim_ms_ = lifetime_ms;
    metrics_.sim_ms = world_->current_sim_ms();
    metrics_.in_silence = world_->in_silence_window(lifetime_ms);

    if (metrics_.in_silence && !pkts.empty()) {
        metrics_.silence_obs_ingested += pkts.size();
    }
    if (pkts.empty()) return;

    // Feed EvidenceMatcher BEFORE storing new context so prospective commitments are matched cleanly.
    std::vector<EvidenceRecord> evs;
    matcher_->ingest_batch(pkts, evs);
    metrics_.evidence_matched += evs.size();
    for (const auto& ev : evs) {
        if (ev.valid_prospective) {
            metrics_.prospective_clean += 1ULL;
            cos_err_sum_ += ev.cosine_error;
            cos_err_count_ += 1ULL;
        } else if (ev.leaked_cut) {
            metrics_.leaked_rejected += 1ULL;
        }
    }

    if (!ensure_write_slab(lifetime_ms, static_cast<uint32_t>(pkts.size()), active_write_slab_, err)) {
        return;
    }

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
        om.source_id_hash = p.source_id_hash;

        PhysHint h{};
        if (!slab_store_->append_occurrence(active_write_slab_, om, p.z_256, h, err)) {
            metrics_.nonfinite_rejects += 1ULL;
            continue;
        }
        metrics_.observed_ingested += 1ULL;
        last_rel_seq_ = std::max(last_rel_seq_, p.public_release_seq);

        // Link previous observed window's next_act_id/z_next for P1 episodic analogy (strictly as-of!)
        if (!retained_windows_.empty()) {
            CandidateWindow& prev = retained_windows_.back();
            if (!prev.has_next && prev.role == OccRole::OBSERVED_REPORT &&
                p.source_time_ms > 0) {
                prev.next_act_id = om.act_id;
                prev.next_hint = h;
                std::memcpy(prev.z_next, p.z_256, sizeof(prev.z_next));
                prev.dt_ms = static_cast<float>(cfg_.world_step_ms);
                prev.has_next = 1u;
            }
        }

        CandidateWindow cw{};
        slab_store_->id_alloc().alloc_typed(cw.window_id);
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

        // Asynchronous derived index intake (zero mutation of occurrence coords!)
        if (rdv_index_->enabled()) {
            RendezvousPosting rp{cw.window_id, om.act_id, h, p.role, lifetime_ms, p.public_release_seq};
            rdv_index_->observe_visit(rp, p.z_256);
        }

        // Pulse A1 priming on newly arrived observed window
        if (assoc_store_->config().enable_a1) {
            A1PrimeKey pk{cw.window_id, p.role, {0, 0, 0}, 1u};
            assoc_store_->pulse_a1(pk, om.act_id, h, lifetime_ms, om.act_id.id, p.public_release_seq);
        }

        // Wake one parked frontier gently when genuine new world observation arrives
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

    sync_slab_to_backend(active_write_slab_, err);
}

void ContinuumEngine::update_modulation(uint64_t lifetime_ms,
                                        uint32_t batch_imagined,
                                        uint32_t batch_parked) {
    if (manual_mod_hold_) return;
    if (lifetime_ms < last_mod_ms_ + 100ULL && last_mod_ms_ > 0) return;
    const float dt = static_cast<float>(lifetime_ms - last_mod_ms_);
    last_mod_ms_ = lifetime_ms;
    const float alpha = 1.0f - std::exp(-v4_maxf(dt, 1.0f) / 1000.0f);

    const float denom = static_cast<float>(std::max<uint32_t>(1u, batch_imagined + batch_parked));
    const float act_rate = static_cast<float>(batch_imagined) / denom;
    const float u_err = cos_err_count_ > 0 ? static_cast<float>(cos_err_sum_ / cos_err_count_) : 0.0f;

    // Bounded neutral-centered M6 dynamics: M' = (1-a)M + a*tanh(Au)
    const float target[V4_M_DIM] = {
        std::tanh(0.15f * act_rate),
        std::tanh(0.20f * metrics_.mean_mode_dispersion),
        std::tanh(0.15f * u_err),
        std::tanh(0.10f * u_err),
        std::tanh(0.15f * u_err),
        std::tanh(0.10f * act_rate)
    };
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        mod_.m[i] = v4_clamp((1.0f - alpha) * mod_.m[i] + alpha * target[i], -1.0f, 1.0f);
    }
    mod_.rev += 1ULL;
    mod_.lifetime_ms = lifetime_ms;
    mod_.max_public_release_seq = last_rel_seq_;
}

bool ContinuumEngine::step(uint64_t lifetime_ms, std::string* err) {
    if (!initialized_) {
        if (err) *err = "continuum_engine: not initialized";
        return false;
    }

    metrics_.tick += 1ULL;
    metrics_.lifetime_ms = lifetime_ms;

    // 1. World ingress (strictly 0 packets during silence window!)
    ingest_world_packets(lifetime_ms, err);

    // 2. Collect genuinely due frontiers (no wall-clock pulse invents new thought!)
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

    if (due_idx.empty()) {
        // Lawful quiescence: zero fabricated activity!
        update_modulation(lifetime_ms, 0u, cnt_parked);
        return true;
    }

    // 3. Build PreparedContextItems & collect unique slab IDs for C5 batch-epoch lease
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
        cbi.mod_release_seq = mod_.max_public_release_seq;
        cbi.horizon_ms = static_cast<float>(cfg_.world_step_ms);
        cbi.horizon_known = 1u;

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
        items[bi] = cb_out.item;
        wms[bi] = cb_out.watermarks;

        if (fd.head_hint.has_hint()) referenced_slabs.push_back(fd.head_hint.slab_id);
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (items[bi].slots[s].present && items[bi].slots[s].hint.has_hint()) {
                referenced_slabs.push_back(items[bi].slots[s].hint.slab_id);
            }
        }
    }

    // Ensure output slab has capacity for primary + alt per item
    const uint32_t need_out = static_cast<uint32_t>(due_idx.size()) * 2u;
    if (!ensure_write_slab(lifetime_ms, need_out, output_slab_id_, err)) return false;
    const SlabRecord* osr = slab_store_->get_slab(output_slab_id_);
    const uint32_t out_offset = osr ? osr->valid_len : 0u;

    // 4. Acquire C5 coarse batch-epoch read leases (ZERO per-row GPU atomics!)
    std::vector<SlabReadLease> leases;
    slab_store_->acquire_batch_leases(referenced_slabs.data(),
                                      static_cast<uint32_t>(referenced_slabs.size()),
                                      leases);

    PreparedWorkQueueDescriptor desc{};
    desc.batch_id = next_batch_id_++;
    desc.ready_count = static_cast<uint32_t>(due_idx.size());
    desc.bucket_size = desc.ready_count;
    desc.batch_lifetime_ms = lifetime_ms;
    desc.pred_law = cfg_.pred_law;
    desc.sel_law = cfg_.sel_law;
    desc.feature_law = cfg_.feature_law;
    desc.tangent_control = cfg_.tangent_control ? 1u : 0u;
    desc.output_slab_id = output_slab_id_;
    desc.output_row_offset = out_offset;
    desc.output_capacity = need_out;
    desc.mod = mod_;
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

    // 5. Publish emitted IMAGINED occurrences into SlabStore + seal sample prospective commitments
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
        if (bo.emitted_alt) metrics_.alt_emitted += 1ULL;
        ++batch_imagined;

        // Pulse A2 contextual habituation on actual emitted trajectory step
        if (assoc_store_->config().enable_a2) {
            A2ContextKey a2k;
            a2k.role = OccRole::IMAGINED;
            a2k.space_id = geom_.key.space_id;
            a2k.ordered_fp = hash_logical_id(fd.traj_id.id);
            assoc_store_->pulse_a2(a2k, bo.primary_z_fp32, lifetime_ms, om.max_public_release_seq);
        }

        // Admit prospective world forecast commitment when NOT in silence & table has room
        if (!metrics_.in_silence && (bi == 0)) {
            PredictionCommitment pc{};
            slab_store_->id_alloc().alloc_typed(pc.pred_id);
            pc.traj_id = fd.traj_id;
            pc.anchor_act_id = om.act_id;
            pc.kind = ForecastKind::PROSPECTIVE_PUBLIC;
            pc.time_domain = TimeDomain::SIM_MS;
            pc.valid_flag = 1u;
            pc.receipt_seq = world_->current_public_release_seq();
            pc.max_public_release_seq = wms[bi].max_all();
            pc.target_time_ms = world_->current_sim_ms() + cfg_.world_step_ms;
            pc.horizon_ms = cfg_.world_step_ms;
            pc.tolerance_ms = cfg_.world_step_ms;
            std::memcpy(pc.predicted_z, bo.primary_z_fp32, sizeof(pc.predicted_z));
            pc.mode_dispersion = bo.mode_dispersion;

            WatermarkBundle wb{};
            wb.a_trace_wm = std::max(wms[bi].a1_seq, wms[bi].a2_seq);
            wb.h_basis_wm = wms[bi].h_seq;
            wb.d_disp_wm = wms[bi].d1_seq;
            wb.model_wm = wms[bi].model_seq;
            wb.index_wm = wms[bi].index_seq;
            wb.mod_wm = wms[bi].mod_seq;
            if (matcher_->admit_commitment(pc, wb, geom_.key, static_cast<uint32_t>(metrics_.tick))) {
                metrics_.commitments_admitted += 1ULL;
            }
        }
    }

    sync_slab_to_backend(output_slab_id_, err);
    update_modulation(lifetime_ms, batch_imagined, batch_parked);

    // Refresh derived metrics snapshot
    auto ss = slab_store_->stats();
    metrics_.hot_bytes = ss.hot_bytes;
    metrics_.warm_bytes = ss.warm_bytes;
    metrics_.cold_bytes = ss.cold_bytes;
    metrics_.rdv_centers = static_cast<uint32_t>(rdv_index_->center_count());
    metrics_.a1_entries = static_cast<uint64_t>(assoc_store_->a1_size());
    metrics_.mean_cos_error = cos_err_count_ > 0 ? static_cast<float>(cos_err_sum_ / cos_err_count_) : 0.0f;
    metrics_.mean_mode_dispersion = disp_count_ > 0 ? static_cast<float>(disp_sum_ / disp_count_) : 0.0f;
    metrics_.mod_rev = mod_.rev;
    std::memcpy(metrics_.mod_m, mod_.m, sizeof(metrics_.mod_m));
    metrics_.finite_ok = (metrics_.nonfinite_rejects == 0);
    return true;
}

void ContinuumEngine::set_law_override(PredLaw pred, SelLaw sel, ContextLaw ctx,
                                       bool enable_a1, IndexMode idx) {
    cfg_.pred_law = pred;
    cfg_.sel_law = sel;
    cfg_.context_law = ctx;
    cfg_.enable_a1 = enable_a1;
    cfg_.index_mode = idx;
    if (ctx_builder_) {
        auto cbcfg = ctx_builder_->config();
        cbcfg.law = ctx;
        ctx_builder_->set_config(cbcfg);
    }
    if (assoc_store_) {
        auto acfg = assoc_store_->config();
        acfg.enable_a1 = enable_a1;
        assoc_store_->set_config(acfg);
    }
    if (rdv_index_) {
        rdv_index_->set_enabled(idx != IndexMode::OFF);
        rdv_index_->set_lag_ms(idx == IndexMode::LAG ? cfg_.index_lag_ms : 0ULL);
    }
    metrics_.law_profile_str = build_profile_str(cfg_);
}

void ContinuumEngine::set_modulation(const float m[V4_M_DIM], uint64_t lifetime_ms) {
    manual_mod_hold_ = true;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) mod_.m[i] = v4_clamp(m[i], -1.0f, 1.0f);
    mod_.rev += 1ULL;
    mod_.lifetime_ms = lifetime_ms;
    std::memcpy(metrics_.mod_m, mod_.m, sizeof(metrics_.mod_m));
    metrics_.mod_rev = mod_.rev;
}

void ContinuumEngine::set_silence_window(uint64_t start_ms, uint64_t end_ms) {
    cfg_.silence_start_ms = start_ms;
    cfg_.silence_end_ms = end_ms;
}

EngineMetrics ContinuumEngine::metrics() const { return metrics_; }

std::string ContinuumEngine::telemetry_json(const std::string& wall_utc) const {
    const EngineMetrics& m = metrics_;
    std::ostringstream os;
    os << "{"
       << "\"wall_utc\":\"" << wall_utc << "\","
       << "\"lifetime_ms\":" << m.lifetime_ms << ","
       << "\"sim_ms\":" << m.sim_ms << ","
       << "\"tick\":" << m.tick << ","
       << "\"backend\":\"" << m.backend_name << "\","
       << "\"device\":\"" << m.device_name << "\","
       << "\"law_profile\":\"" << m.law_profile_str << "\","
       << "\"finite_ok\":" << (m.finite_ok ? "true" : "false") << ","
       << "\"in_silence\":" << (m.in_silence ? "true" : "false") << ","
       << "\"observed_ingested\":" << m.observed_ingested << ","
       << "\"imagined_emitted\":" << m.imagined_emitted << ","
       << "\"alt_emitted\":" << m.alt_emitted << ","
       << "\"parked_count\":" << m.parked_count << ","
       << "\"batches_executed\":" << m.batches_executed << ","
       << "\"stale_hint_misses\":" << m.stale_hint_misses << ","
       << "\"nonfinite_rejects\":" << m.nonfinite_rejects << ","
       << "\"silence_obs_ingested\":" << m.silence_obs_ingested << ","
       << "\"commitments_admitted\":" << m.commitments_admitted << ","
       << "\"evidence_matched\":" << m.evidence_matched << ","
       << "\"prospective_clean\":" << m.prospective_clean << ","
       << "\"leaked_rejected\":" << m.leaked_rejected << ","
       << "\"mean_cos_error\":" << m.mean_cos_error << ","
       << "\"mean_mode_dispersion\":" << m.mean_mode_dispersion << ","
       << "\"active_frontiers\":" << m.active_frontiers << ","
       << "\"delayed_frontiers\":" << m.delayed_frontiers << ","
       << "\"parked_frontiers\":" << m.parked_frontiers << ","
       << "\"rdv_centers\":" << m.rdv_centers << ","
       << "\"a1_entries\":" << m.a1_entries << ","
       << "\"a1_pre_shortlist_hits\":" << m.a1_pre_shortlist_hits << ","
       << "\"last_batch_ms\":" << m.last_batch_ms << ","
       << "\"last_compute_ms\":" << m.last_compute_ms << ","
       << "\"last_gather_ms\":" << m.last_gather_ms << ","
       << "\"items_per_sec\":" << m.items_per_sec << ","
       << "\"vram_allocated_bytes\":" << m.vram_allocated_bytes << ","
       << "\"vram_free_bytes\":" << m.vram_free_bytes << ","
       << "\"hot_bytes\":" << m.hot_bytes << ","
       << "\"warm_bytes\":" << m.warm_bytes << ","
       << "\"cold_bytes\":" << m.cold_bytes << ","
       << "\"mod_rev\":" << m.mod_rev
       << "}";
    return os.str();
}

}  // namespace v4
