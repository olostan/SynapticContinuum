// SynapticContinuum V4 — Wave B2 learning, evidence worker, checkpoint v2, and telemetry JSON.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace v4 {

namespace {

uint64_t wall_now_ms() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

template <typename T>
void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool deser_pod(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}

}  // namespace

uint64_t ContinuumEngine::compute_ctx_sig(const float z[V4_DIM], OccRole role, uint8_t member_role) const {
    float q16[V4_Q16_DIM];
    geom_.project_to_q16(z, q16);
    return v4_context_sig_hash(q16, role, geom_.key.space_id, member_role);
}

void ContinuumEngine::seal_prospective_commitment(const ContextRecipe& recipe,
                                                  const ContextWatermarks& wm,
                                                  PredLaw pred_law,
                                                  const float pred_z[V4_DIM],
                                                  float mode_disp,
                                                  uint64_t ctx_sig,
                                                  uint64_t lifetime_ms) {
    if (metrics_.in_silence || !recipe.horizon_known) return;
    PredictionCommitment pc{};
    if (!slab_store_->id_alloc().alloc_typed(pc.pred_id)) return;
    pc.anchor_act_id = recipe.anchor_act_id;
    pc.group_id = recipe.group_id;
    pc.profile_id = recipe.profile_id;
    pc.kind = ForecastKind::PROSPECTIVE_PUBLIC;
    pc.time_domain = TimeDomain::SIM_MS;
    pc.valid_flag = 1u;
    pc.receipt_seq = last_rel_seq_;
    pc.max_public_release_seq = wm.max_all();
    pc.target_time_ms = lifetime_ms + static_cast<uint64_t>(recipe.horizon_ms);
    pc.horizon_ms = static_cast<uint64_t>(recipe.horizon_ms);
    pc.tolerance_ms = 300ULL;
    pc.model_version = recipe.model_version;
    pc.h_version = recipe.h_version;
    pc.pred_law = pred_law;
    pc.mode_dispersion = mode_disp;
    pc.context_regime_hash = ctx_sig;
    std::memcpy(pc.predicted_z, pred_z, sizeof(pc.predicted_z));

    WatermarkBundle wb{};
    wb.a_trace_wm = std::max(wm.a1_seq, std::max(wm.a2_seq, wm.a3_seq));
    wb.h_basis_wm = wm.h_seq;
    wb.d_disp_wm = wm.d1_seq;
    wb.model_wm = wm.model_seq;
    wb.index_wm = wm.index_seq;
    wb.mod_wm = wm.mod_seq;
    wb.organ_wm = wm.organ_seq;

    if (matcher_->admit_commitment(pc, wb, recipe.geom_key,
                                   static_cast<uint32_t>(recipe.group_id.id.local_seq),
                                   0ULL, world_->world_epoch())) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.commitments_admitted += 1ULL;
    }
}

void ContinuumEngine::process_evidence_and_learn_step(uint64_t now_ms) {
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::EVIDENCE_LEARN))) return;
    std::vector<PendingObsItem> batch;
    {
        std::lock_guard<std::mutex> qlk(obs_q_mu_);
        const size_t take = std::min<size_t>(32u, obs_evidence_q_.size());
        batch.reserve(take);
        for (size_t i = 0; i < take; ++i) {
            batch.push_back(std::move(obs_evidence_q_.front()));
            obs_evidence_q_.pop_front();
        }
    }

    for (const auto& item : batch) {
        std::vector<EvidenceRecord> evs;
        matcher_->ingest_observation(item.obs, item.published_act_id, evs);
        for (const auto& ev : evs) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.evidence_matched += 1ULL;
            if (ev.status == EvidenceStatus::CENSORED_UNKNOWN) {
                metrics_.prospective_censored += 1ULL;
            } else if (ev.status == EvidenceStatus::CONTRADICTORY_REVISION) {
                metrics_.prospective_contradictions += 1ULL;
            } else if (ev.valid_prospective) {
                metrics_.prospective_clean += 1ULL;
                last_matched_err_ = ev.cosine_error;
                cos_err_sum_ += ev.cosine_error;
                cos_err_count_ += 1ULL;
                metrics_.mean_cos_error = static_cast<float>(cos_err_sum_ / cos_err_count_);
                if (ev.pred_law == PredLaw::P0) {
                    p0_err_sum_ += ev.cosine_error; p0_err_cnt_ += 1ULL;
                    metrics_.p0_cos_error = metrics_.prospective_p0_cos_error =
                        static_cast<float>(p0_err_sum_ / p0_err_cnt_);
                } else if (ev.pred_law == PredLaw::P1) {
                    p1_err_sum_ += ev.cosine_error; p1_err_cnt_ += 1ULL;
                    metrics_.p1_cos_error = metrics_.prospective_p1_cos_error =
                        static_cast<float>(p1_err_sum_ / p1_err_cnt_);
                } else {
                    p2_err_sum_ += ev.cosine_error; p2_err_cnt_ += 1ULL;
                    metrics_.p2_cos_error = metrics_.prospective_p2_cos_error =
                        static_cast<float>(p2_err_sum_ / p2_err_cnt_);
                }
            } else if (ev.leaked_cut) {
                metrics_.leaked_rejected += 1ULL;
            }
        }
        // D1 masked contingency update using smooth context_sig_hash
        if (cfg_.enable_d1 && item.ctx_sig_hash != 0ULL) {
            const float disc = (last_matched_err_ >= 0.0f && last_matched_err_ < 0.25f) ? 1.0f : 0.0f;
            disp_store_->record(item.ctx_sig_hash, item.obs.action_code,
                                item.obs.group_id.id.local_seq,
                                item.obs.occluded_flag ? NAN : 1.0f, disc, 1.0f, 0.0f,
                                false, now_ms, item.obs.public_release_seq);
        }
    }

    matcher_->expire_open_before(now_ms, TimeDomain::SIM_MS, 600ULL);
    run_learner_fit(now_ms);
}

void ContinuumEngine::run_learner_fit(uint64_t /*now_ms*/) {
    const size_t n = sample_store_->size();
    if (n < cfg_.learn_interval_samples || n < last_learn_count_ + cfg_.learn_interval_samples) {
        return;
    }
    last_learn_count_ = n;

    std::vector<StoredSample> fit_samples = sample_store_->samples();
    RepH1 cand_h;
    cand_h.reset_h0();
    if (cfg_.rep_mode != HBasisMode::H0_ABSENT && n >= 16u) {
        std::vector<const float*> f1_ptrs;
        std::vector<OccRole> roles;
        std::vector<uint64_t> rseqs;
        f1_ptrs.reserve(n); roles.reserve(n); rseqs.reserve(n);
        for (const auto& s : fit_samples) {
            if (!s.has_f1) continue;
            f1_ptrs.push_back(s.base_f1);
            roles.push_back(s.anchor_role);
            rseqs.push_back(s.target_release_seq);
        }
        if (f1_ptrs.size() >= 16u) {
            const uint32_t next_ver = rep_h1_->version() + 1u;
            bool ok = false;
            if (cfg_.rep_mode == HBasisMode::H1B_MIXED_CONTRAST && f1_ptrs.size() >= 18u) {
                std::vector<ContrastPair> pairs;
                for (size_t i = 0; i + 1 < f1_ptrs.size() && pairs.size() < 16; i += 2) {
                    ContrastPair cp;
                    std::memcpy(cp.g1, f1_ptrs[i], sizeof(cp.g1));
                    std::memcpy(cp.g2, f1_ptrs[i + 1], sizeof(cp.g2));
                    cp.role = roles[i];
                    cp.public_release_seq = std::max(rseqs[i], rseqs[i + 1]);
                    pairs.push_back(cp);
                }
                ok = cand_h.fit_h1b(f1_ptrs, roles, rseqs, pairs, 16u, next_ver);
            } else {
                ok = cand_h.fit_h1a(f1_ptrs, roles, rseqs, 16u, next_ver);
            }
            if (ok) {
                // C3 Basis-Version Consistency: re-project ALL fit_samples with cand_h
                for (auto& s : fit_samples) {
                    uint64_t hm = 0;
                    if (s.has_f1 && cand_h.project(s.base_f1, s.h_vec, hm)) {
                        s.h_mask = hm;
                        s.h_dim = cand_h.h_dim();
                        s.h_version = cand_h.version();
                        s.has_h = 1u;
                    } else {
                        s.has_h = 0; s.h_mask = 0; s.h_dim = 0; s.h_version = 0;
                    }
                }
            }
        }
    }

    auto base = model_bank_->base_package();
    const uint32_t next_mver = base ? (base->model_version + 1u) : 1u;
    RidgeFitConfig rcfg;
    rcfg.fit_p2b = (cfg_.pred_law == PredLaw::P2B);
    rcfg.fit_h_residual = (cfg_.rep_mode != HBasisMode::H0_ABSENT && cand_h.h_dim() > 0);
    rcfg.model_version = next_mver;
    rcfg.tangent_control = cfg_.tangent_control;

    auto pkg = std::make_shared<ModelPackage>();
    pkg->weights.zero_init();
    auto fm = learner_->fit(fit_samples, rcfg, pkg->weights);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.learner_fits += 1ULL;
        metrics_.law_shadow_evals += 1ULL;
    }

    if (fm.n_train == 0) return;
    pkg->model_version = pkg->weights.version;
    pkg->h_basis = cand_h;
    pkg->h_version = cand_h.version();
    pkg->h_dim = cand_h.h_dim();
    pkg->max_public_release_seq = pkg->weights.max_public_release_seq;
    pkg->val_cos_err = fm.val_cos_err;
    pkg->p0_val_cos_err = fm.p0_val_cos_err;
    pkg->support_episodes = static_cast<uint32_t>(fm.n_train);
    pkg->regime_key = static_cast<uint64_t>(world_->regime());
    pkg->device_slot = 0u;

    const bool improved = !base || (fm.accepted && fm.val_cos_err <= base->val_cos_err &&
                                    fm.val_cos_err <= fm.p0_val_cos_err * 1.15f);
    if (improved) {
        *rep_h1_ = cand_h;
        if (model_bank_->install_package(pkg)) {
            std::lock_guard<std::mutex> ulk(model_upload_mu_);
            model_upload_q_.push_back(pkg);
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.p2_model_version = pkg->model_version;
            metrics_.h1_dim = pkg->h_dim;
            metrics_.active_regime_models = static_cast<uint32_t>(model_bank_->count());
        }
    }
}

void ContinuumEngine::enqueue_checkpoint_async(uint64_t now_wall_ms, bool force) {
    if (!ckpt_store_ || ckpt_store_->dir().empty()) return;
    {
        std::lock_guard<std::mutex> lk(ckpt_q_mu_);
        ckpt_pending_ = true;
        ckpt_pending_force_ = ckpt_pending_force_ || force;
        ckpt_pending_wall_ms_ = now_wall_ms;
    }
    ckpt_cv_.notify_one();
}

void ContinuumEngine::serialize_frontiers(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(frontiers_mu_);
    const uint32_t magic = 0x56344652u;  // "V4FR"
    ser_pod(out, magic);
    const uint32_t n = static_cast<uint32_t>(frontiers_.size());
    ser_pod(out, n);
    for (const auto& f : frontiers_) ser_pod(out, f);
}

bool ContinuumEngine::deserialize_frontiers(const uint8_t* data, size_t len) {
    if (!data || len < 8) return false;
    size_t off = 0;
    uint32_t magic = 0, n = 0;
    if (!deser_pod(data, len, off, magic) || magic != 0x56344652u) return false;
    if (!deser_pod(data, len, off, n) || n > 4096u) return false;
    std::vector<FrontierDesc> tmp(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!deser_pod(data, len, off, tmp[i])) return false;
    }
    std::lock_guard<std::mutex> lk(frontiers_mu_);
    frontiers_ = std::move(tmp);
    return true;
}

bool ContinuumEngine::save_checkpoint(uint64_t now_wall_ms, bool force, std::string* err) {
    if (!ckpt_store_ || ckpt_store_->dir().empty()) return false;
    CheckpointPayload p;
    p.schema_version = 2u;
    p.ns_epoch = slab_store_->id_alloc().ns_epoch();
    p.saved_wall_epoch_ms = now_wall_ms ? now_wall_ms : wall_now_ms();
    p.lifetime_ms = metrics_.lifetime_ms;
    p.max_public_rel_seq = last_rel_seq_;
    p.model_version = metrics_.p2_model_version;
    p.h1_dim = metrics_.h1_dim;
    p.mod = mod_ctrl_->snapshot();
    p.applied_credit_ids.assign(applied_credits_.begin(), applied_credits_.end());
    p.wait_winners = wait_winners_;
    p.abandoned_waits = abandoned_waits_;
    p.a3_bridges = a3_store_->all();
    p.d1_stats = disp_store_->snapshot_all();
    p.lineage_id = cfg_.lineage_id;
    p.law_profile = metrics_.law_profile_str;

    world_->serialize_state(p.dev_world_state);
    matcher_->serialize_state(p.evidence_matcher_state);
    organ_hub_->serialize_state(p.organ_hub_state);
    model_bank_->serialize_state(p.model_bank_state);
    sample_store_->serialize_state(p.sample_store_state);
    slab_store_->serialize_state(p.slab_store_state);
    traj_hist_->serialize_state(p.trajectory_history_state);
    serialize_frontiers(p.frontiers_state);
    gc_law_->serialize_state(p.gc_state);
    e0_law_->serialize_state(p.e0_state);

    bool ok = ckpt_store_->save(p, p.saved_wall_epoch_ms, force, err);
    if (ok) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.ckpt_count = ckpt_store_->ckpt_count();
        metrics_.ckpt_bytes_written = ckpt_store_->bytes_written();
        last_ckpt_ms_ = metrics_.lifetime_ms;
    }
    return ok;
}

bool ContinuumEngine::fork_lineage(const std::string& dst_dir,
                                   const std::string& new_lineage_id,
                                   uint64_t now_wall_ms,
                                   std::string* err) {
    if (!save_checkpoint(now_wall_ms, true, err)) return false;
    auto rr = ckpt_store_->fork_from(ckpt_store_->dir(), dst_dir, new_lineage_id, now_wall_ms);
    if (!rr.ok) {
        if (err) *err = rr.error;
        return false;
    }
    return true;
}

void ContinuumEngine::apply_restored_payload(const RestoreResult& rr) {
    slab_store_->id_alloc().reset_for_new_epoch(rr.new_ns_epoch, 1ULL);
    lifetime_offset_ms_ = rr.new_lifetime_ms;
    metrics_.lifetime_ms = rr.new_lifetime_ms;
    mod_ctrl_->set_snapshot(rr.payload.mod);
    if (rr.downtime_elapsed_ms > 0) {
        mod_ctrl_->update(rr.new_lifetime_ms, CognitiveDrives{}, rr.payload.max_public_rel_seq, true);
    }
    applied_credits_.clear();
    for (uint64_t cid : rr.payload.applied_credit_ids) applied_credits_.insert(cid);
    wait_winners_ = rr.payload.wait_winners;
    abandoned_waits_ = rr.payload.abandoned_waits;
    a3_store_->restore_all(rr.payload.a3_bridges, rr.payload.max_public_rel_seq);
    disp_store_->restore_all(rr.payload.d1_stats, rr.payload.max_public_rel_seq);
    last_rel_seq_ = std::max(last_rel_seq_, rr.payload.max_public_rel_seq);

    if (rr.payload.schema_version >= 2u) {
        if (!rr.payload.dev_world_state.empty()) {
            world_->deserialize_state(rr.payload.dev_world_state.data(), rr.payload.dev_world_state.size());
        }
        if (!rr.payload.evidence_matcher_state.empty()) {
            matcher_->deserialize_state(rr.payload.evidence_matcher_state.data(), rr.payload.evidence_matcher_state.size());
        }
        if (!rr.payload.organ_hub_state.empty()) {
            organ_hub_->deserialize_state(rr.payload.organ_hub_state.data(), rr.payload.organ_hub_state.size());
        }
        if (!rr.payload.model_bank_state.empty()) {
            if (model_bank_->deserialize_state(rr.payload.model_bank_state.data(), rr.payload.model_bank_state.size())) {
                for (const auto& pkg : model_bank_->active_packages()) {
                    std::lock_guard<std::mutex> ulk(model_upload_mu_);
                    model_upload_q_.push_back(pkg);
                }
                if (auto bp = model_bank_->base_package()) {
                    *rep_h1_ = bp->h_basis;
                    metrics_.p2_model_version = bp->model_version;
                    metrics_.h1_dim = bp->h_dim;
                }
            }
        }
        if (!rr.payload.sample_store_state.empty()) {
            sample_store_->deserialize_state(rr.payload.sample_store_state.data(), rr.payload.sample_store_state.size());
        }
        if (!rr.payload.slab_store_state.empty()) {
            slab_store_->deserialize_state(rr.payload.slab_store_state.data(), rr.payload.slab_store_state.size());
        }
        if (!rr.payload.trajectory_history_state.empty()) {
            traj_hist_->deserialize_state(rr.payload.trajectory_history_state.data(), rr.payload.trajectory_history_state.size());
        }
        if (!rr.payload.frontiers_state.empty()) {
            deserialize_frontiers(rr.payload.frontiers_state.data(), rr.payload.frontiers_state.size());
        }
        if (!rr.payload.gc_state.empty()) {
            gc_law_->deserialize_state(rr.payload.gc_state.data(), rr.payload.gc_state.size());
        }
        if (!rr.payload.e0_state.empty()) {
            e0_law_->deserialize_state(rr.payload.e0_state.data(), rr.payload.e0_state.size());
        }
    }
    metrics_.a3_bridges = a3_store_->size();
    metrics_.d1_entries = disp_store_->size();
    metrics_.active_regime_models = static_cast<uint32_t>(model_bank_->count());
    metrics_.mod_rev = mod_ctrl_->snapshot().rev;
    std::memcpy(metrics_.mod_m, mod_ctrl_->snapshot().m, sizeof(metrics_.mod_m));
}

EngineMetrics ContinuumEngine::metrics() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return metrics_;
}

std::string ContinuumEngine::telemetry_json(const std::string& wall_utc) const {
    const EngineMetrics m = metrics();
    std::ostringstream os;
    os << "{\"wall_utc\":\"" << wall_utc << "\",\"host_id\":\"" << m.host_id
       << "\",\"lifetime_ms\":" << m.lifetime_ms << ",\"sim_ms\":" << m.sim_ms
       << ",\"tick\":" << m.tick << ",\"backend\":\"" << m.backend_name
       << "\",\"device\":\"" << m.device_name << "\",\"law_profile\":\"" << m.law_profile_str
       << "\",\"finite_ok\":" << (m.finite_ok ? "true" : "false")
       << ",\"in_silence\":" << (m.in_silence ? "true" : "false")
       << ",\"observed_ingested\":" << m.observed_ingested
       << ",\"imagined_emitted\":" << m.imagined_emitted
       << ",\"alt_emitted\":" << m.alt_emitted
       << ",\"parked_count\":" << m.parked_count
       << ",\"batches_executed\":" << m.batches_executed
       << ",\"stale_hint_misses\":" << m.stale_hint_misses
       << ",\"nonfinite_rejects\":" << m.nonfinite_rejects
       << ",\"silence_obs_ingested\":" << m.silence_obs_ingested
       << ",\"commitments_admitted\":" << m.commitments_admitted
       << ",\"evidence_matched\":" << m.evidence_matched
       << ",\"prospective_clean\":" << m.prospective_clean
       << ",\"leaked_rejected\":" << m.leaked_rejected
       << ",\"prospective_censored\":" << m.prospective_censored
       << ",\"prospective_contradictions\":" << m.prospective_contradictions
       << ",\"mean_cos_error\":" << m.mean_cos_error
       << ",\"p0_cos_error\":" << m.p0_cos_error
       << ",\"p1_cos_error\":" << m.p1_cos_error
       << ",\"p2_cos_error\":" << m.p2_cos_error
       << ",\"prospective_p0_cos_error\":" << m.prospective_p0_cos_error
       << ",\"prospective_p1_cos_error\":" << m.prospective_p1_cos_error
       << ",\"prospective_p2_cos_error\":" << m.prospective_p2_cos_error
       << ",\"p2_model_version\":" << m.p2_model_version
       << ",\"h1_dim\":" << m.h1_dim
       << ",\"learner_fits\":" << m.learner_fits
       << ",\"active_regime_models\":" << m.active_regime_models
       << ",\"a3_bridges\":" << m.a3_bridges
       << ",\"d1_entries\":" << m.d1_entries
       << ",\"ckpt_count\":" << m.ckpt_count
       << ",\"ckpt_bytes_written\":" << m.ckpt_bytes_written
       << ",\"law_shadow_evals\":" << m.law_shadow_evals
       << ",\"control_audit_seq\":" << m.control_audit_seq
       << ",\"slab_demotions\":" << m.slab_demotions
       << ",\"slab_reclaims\":" << m.slab_reclaims
       << ",\"cold_recalls\":" << m.cold_recalls
       << ",\"dormant_revivals\":" << m.dormant_revivals
       << ",\"lane_drops\":" << m.lane_drops
       << ",\"rdv_visits_dropped\":" << m.rdv_visits_dropped
       << ",\"protected_declined\":" << m.protected_declined
       << ",\"organ_queries_dispatched\":" << m.organ_queries_dispatched
       << ",\"organ_waits_resumed\":" << m.organ_waits_resumed
       << ",\"organ_timeouts\":" << m.organ_timeouts
       << ",\"organ_feedback_sent\":" << m.organ_feedback_sent
       << ",\"g_internal_triggers\":" << m.g_internal_triggers
       << ",\"e0_attempts\":" << m.e0_attempts
       << ",\"e0_withheld\":" << m.e0_withheld
       << ",\"e0_deliveries\":" << m.e0_deliveries
       << ",\"e0_replies\":" << m.e0_replies
       << ",\"action_effects_observed\":" << m.action_effects_observed
       << ",\"fm_pred_err\":" << m.fm_pred_err
       << ",\"mean_mode_dispersion\":" << m.mean_mode_dispersion
       << ",\"active_frontiers\":" << m.active_frontiers
       << ",\"delayed_frontiers\":" << m.delayed_frontiers
       << ",\"parked_frontiers\":" << m.parked_frontiers
       << ",\"waiting_frontiers\":" << m.waiting_frontiers
       << ",\"ready_breadth\":" << m.ready_breadth
       << ",\"useful_candidates\":" << m.useful_candidates
       << ",\"committed_occurrences\":" << m.committed_occurrences
       << ",\"rdv_centers\":" << m.rdv_centers
       << ",\"a1_entries\":" << m.a1_entries
       << ",\"a1_pre_shortlist_hits\":" << m.a1_pre_shortlist_hits
       << ",\"last_batch_ms\":" << m.last_batch_ms
       << ",\"last_compute_ms\":" << m.last_compute_ms
       << ",\"last_gather_ms\":" << m.last_gather_ms
       << ",\"prep_ms\":" << m.prep_ms
       << ",\"device_ms\":" << m.device_ms
       << ",\"idle_ms\":" << m.idle_ms
       << ",\"items_per_sec\":" << m.items_per_sec
       << ",\"window_items_per_sec\":" << m.window_items_per_sec
       << ",\"vram_allocated_bytes\":" << m.vram_allocated_bytes
       << ",\"vram_free_bytes\":" << m.vram_free_bytes
       << ",\"hot_bytes\":" << m.hot_bytes
       << ",\"warm_bytes\":" << m.warm_bytes
       << ",\"cold_bytes\":" << m.cold_bytes
       << ",\"mod_rev\":" << m.mod_rev
       << "}";
    return os.str();
}

}  // namespace v4
