// SynapticContinuum V4 — ContinuumEngine S2/S3 learning, observed-anchor commitments,
// shadow promotion, checkpoint/fork, and telemetry helpers.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace v4 {

void ContinuumEngine::record_observed_transition_sample(const CandidateWindow& prev,
                                                          const ObservationPacket& cur,
                                                          uint64_t lifetime_ms) {
    StoredSample ss{};
    ss.recipe.anchor_act_id = prev.anchor_act_id;
    ss.recipe.group_id = cur.group_id;
    ss.recipe.geom_key = cur.geom_key;
    ss.recipe.lifetime_ms = lifetime_ms;
    ss.recipe.max_public_release_seq = prev.public_release_seq;
    ss.recipe.effective_credit = 1.0f;
    ss.recipe.independent_group_key = static_cast<uint32_t>(
        cur.group_id.id.local_seq ? cur.group_id.id.local_seq : (metrics_.observed_ingested + 1ULL));
    ss.recipe.mod_rev = mod_ctrl_->snapshot().rev;
    ss.target_release_seq = cur.public_release_seq;
    ss.sample_time_ms = lifetime_ms;
    ss.anchor_role = OccRole::OBSERVED_REPORT;
    std::memcpy(ss.anchor_z, prev.z_anchor, sizeof(ss.anchor_z));
    std::memcpy(ss.target_y, cur.z_256, sizeof(ss.target_y));

    // Populate base F1=512 strictly independent of H
    ContextSlotRef slots[V4_F1_SLOTS]{};
    float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
    slots[0].present = 1u;
    slots[0].role = OccRole::OBSERVED_REPORT;
    slots[0].time_known = 1u;
    slots[0].rel_time_ms = -static_cast<float>(cfg_.world_step_ms);
    slots[0].same_track = 1u;
    slots[0].track_known = 1u;
    std::memcpy(slot_vecs[0], prev.z_anchor, sizeof(slot_vecs[0]));
    v4_compute_f1_base(slot_vecs, slots, geom_.proj32_mat,
                       geom_.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                       mod_ctrl_->snapshot(), static_cast<float>(cfg_.world_step_ms),
                       true, ss.base_f1);
    ss.has_f1 = 1u;

    if (rep_h1_ && rep_h1_->h_dim() > 0) {
        uint64_t hmask = 0;
        if (rep_h1_->project(ss.base_f1, ss.h_vec, hmask)) {
            ss.h_mask = hmask;
            ss.h_dim = rep_h1_->h_dim();
            ss.h_version = rep_h1_->version();
            ss.has_h = 1u;
        }
    }

    // Track P0 (no-motion) baseline error on this real observed transition
    const float p0_cos = v4_clamp(1.0f - v4_vec_dot(prev.z_anchor, cur.z_256, V4_DIM), 0.0f, 2.0f);
    p0_err_sum_ += p0_cos;
    p0_err_cnt_ += 1ULL;
    metrics_.p0_cos_error = static_cast<float>(p0_err_sum_ / static_cast<double>(p0_err_cnt_));

    // Track P2 live prediction error when a trained model is resident
    if (model_uploaded_) {
        // C3 Basis-Version Consistency: only use H residual if sample h_version matches model h_version!
        const bool h_compat = (ss.has_h != 0) && (ss.h_version == active_model_h_ver_);
        float pred_p2[V4_DIM];
        bool ok = (cfg_.pred_law == PredLaw::P2A)
                      ? v4_eval_p2a(prev.z_anchor, ss.base_f1, active_model_, cfg_.tangent_control, pred_p2)
                      : v4_eval_p2b(prev.z_anchor, ss.base_f1,
                                    h_compat ? ss.h_vec : nullptr,
                                    h_compat ? ss.h_mask : 0ULL,
                                    h_compat ? ss.h_dim : 0u,
                                    active_model_, cfg_.tangent_control, pred_p2);
        if (ok) {
            const float p2_cos = v4_clamp(1.0f - v4_vec_dot(pred_p2, cur.z_256, V4_DIM), 0.0f, 2.0f);
            p2_err_sum_ += p2_cos;
            p2_err_cnt_ += 1ULL;
            metrics_.p2_cos_error = static_cast<float>(p2_err_sum_ / static_cast<double>(p2_err_cnt_));
        }
    }

    sample_store_->add_sample(ss);

    // D1 masked contingency update (distinct episode, zero reply-count reward!)
    if (cfg_.enable_d1) {
        const uint64_t gkey = ss.recipe.independent_group_key;
        const float disc = (p0_cos > 0.05f) ? 1.0f : 0.0f;
        disp_store_->record(cur.geom_key.space_id, cur.action_code, gkey,
                            1.0f, disc, 1.0f, 0.0f, false, lifetime_ms, cur.public_release_seq);
    }
}

void ContinuumEngine::emit_observed_anchor_commitment(const ObservationPacket& obs,
                                                      ActId obs_act_id,
                                                      uint64_t lifetime_ms) {
    if (metrics_.in_silence) return;
    // Fix #1: Emit prospective world-forecast commitment anchored strictly to obs(t)
    // predicting obs(t + world_step_ms) using P1 (when transition pair available) or P0.
    float pred_z[V4_DIM];
    std::memcpy(pred_z, obs.z_256, sizeof(pred_z));
    bool used_p1 = false;

    for (auto it = retained_windows_.rbegin(); it != retained_windows_.rend(); ++it) {
        if (it->has_next && it->role == OccRole::OBSERVED_REPORT &&
            it->public_release_seq < obs.public_release_seq) {
            if (v4_eval_p1(obs.z_256, it->z_anchor, it->z_next, it->dt_ms,
                           static_cast<float>(cfg_.world_step_ms), true,
                           cfg_.tangent_control, pred_z)) {
                used_p1 = true;
                break;
            }
        }
    }

    // If a trained P2 model is resident, prefer it for prospective forecast when P2a/P2b selected.
    if (model_uploaded_ && (cfg_.pred_law == PredLaw::P2A || cfg_.pred_law == PredLaw::P2B)) {
        float f1[V4_F1_BASE_DIM]{};
        ContextSlotRef slots[V4_F1_SLOTS]{};
        float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
        slots[0].present = 1u;
        slots[0].role = OccRole::OBSERVED_REPORT;
        std::memcpy(slot_vecs[0], obs.z_256, sizeof(slot_vecs[0]));
        v4_compute_f1_base(slot_vecs, slots, geom_.proj32_mat,
                           geom_.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                           mod_ctrl_->snapshot(), static_cast<float>(cfg_.world_step_ms),
                           true, f1);
        float hv[V4_H_MAX_DIM]{};
        uint64_t hm = 0;
        if (rep_h1_ && rep_h1_->h_dim() > 0) rep_h1_->project(f1, hv, hm);
        float p2z[V4_DIM];
        bool ok = (cfg_.pred_law == PredLaw::P2A)
                      ? v4_eval_p2a(obs.z_256, f1, active_model_, cfg_.tangent_control, p2z)
                      : v4_eval_p2b(obs.z_256, f1, hv, hm, rep_h1_ ? rep_h1_->h_dim() : 0u,
                                    active_model_, cfg_.tangent_control, p2z);
        if (ok) std::memcpy(pred_z, p2z, sizeof(pred_z));
    }

    PredictionCommitment pc{};
    slab_store_->id_alloc().alloc_typed(pc.pred_id);
    pc.anchor_act_id = obs_act_id;
    pc.group_id = obs.group_id;
    pc.kind = ForecastKind::PROSPECTIVE_PUBLIC;
    pc.time_domain = obs.time_domain;
    pc.valid_flag = 1u;
    pc.receipt_seq = obs.public_release_seq;
    pc.max_public_release_seq = obs.public_release_seq;
    // DevWorld::inject_episode emits frames spaced by horizon_ms = 1000 ms by default.
    const uint64_t world_horizon_ms = 1000ULL;
    pc.target_time_ms = obs.source_time_ms + world_horizon_ms;
    pc.horizon_ms = world_horizon_ms;
    pc.tolerance_ms = 250ULL;
    std::memcpy(pc.predicted_z, pred_z, sizeof(pc.predicted_z));
    pc.model_version = metrics_.p2_model_version;
    pc.h_version = rep_h1_ ? rep_h1_->version() : 0u;
    (void)lifetime_ms;
    (void)used_p1;

    WatermarkBundle wb{};
    wb.model_wm = active_model_.max_public_release_seq;
    wb.mod_wm = mod_ctrl_->snapshot().max_public_release_seq;
    wb.a_trace_wm = assoc_store_->max_watermark_a1();
    if (matcher_->admit_commitment(pc, wb, obs.geom_key,
                                   static_cast<uint32_t>(obs.group_id.id.local_seq),
                                   obs.track_hint, obs.world_epoch)) {
        metrics_.commitments_admitted += 1ULL;
    }
}

void ContinuumEngine::maybe_run_learner(uint64_t /*lifetime_ms*/) {
    const size_t n = sample_store_->size();
    if (n < cfg_.learn_interval_samples) return;
    if (n < last_learn_count_ + cfg_.learn_interval_samples) return;
    last_learn_count_ = n;

    // 1. Optional H1a/H1b basis update on base F1=512 (strictly independent of H!)
    std::vector<StoredSample> fit_samples = sample_store_->samples();
    uint32_t cand_h_ver = rep_h1_->version();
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
                ok = rep_h1_->fit_h1b(f1_ptrs, roles, rseqs, pairs, 16u, next_ver);
            } else {
                ok = rep_h1_->fit_h1a(f1_ptrs, roles, rseqs, 16u, next_ver);
            }
            if (ok) {
                cand_h_ver = rep_h1_->version();
                metrics_.h1_dim = rep_h1_->h_dim();
                // C3 Basis-Version Consistency: re-project ALL fit_samples with the single
                // consistent candidate basis (never mix old ver-1/ver=0 h_vecs with new ver!).
                for (auto& s : fit_samples) {
                    if (!s.has_f1) { s.has_h = 0; s.h_mask = 0; s.h_dim = 0; s.h_version = 0; continue; }
                    uint64_t hmask = 0;
                    if (rep_h1_->project(s.base_f1, s.h_vec, hmask)) {
                        s.h_mask = hmask;
                        s.h_dim = rep_h1_->h_dim();
                        s.h_version = cand_h_ver;
                        s.has_h = 1u;
                    } else {
                        s.has_h = 0;
                        s.h_mask = 0;
                    }
                }
            }
        }
    }

    // 2. Fit P2a or P2b (+ optional zero-init H residual) on chronological independent groups
    RidgeFitConfig rcfg;
    rcfg.fit_p2b = (cfg_.pred_law == PredLaw::P2B);
    rcfg.fit_h_residual = (cfg_.rep_mode != HBasisMode::H0_ABSENT && rep_h1_->h_dim() > 0);
    rcfg.model_version = active_model_.version + 1u;
    rcfg.tangent_control = cfg_.tangent_control;
    ModelWeightsPacket cand;
    cand.zero_init();
    auto fm = learner_->fit(fit_samples, rcfg, cand);
    metrics_.law_shadow_evals += 1ULL;

    // 3. Validation-Gated Promotion (prevent P2 regressions over incumbent or P0!)
    const bool better_than_incumbent =
        !model_uploaded_ ||
        (fm.accepted &&
         fm.val_cos_err < incumbent_val_cos_err_ &&
         fm.val_cos_err <= fm.p0_val_cos_err * 1.05f);
    if (fm.n_train > 0 && better_than_incumbent) {
        if (backend_->upload_model(active_model_slot_, cand, nullptr)) {
            active_model_ = cand;
            model_uploaded_ = true;
            active_model_h_ver_ = cand_h_ver;
            incumbent_val_cos_err_ = fm.val_cos_err;
            incumbent_p0_val_err_ = fm.p0_val_cos_err;
            metrics_.p2_model_version = cand.version;
            if (fm.val_cos_err < 1.99f && p2_err_cnt_ == 0) {
                metrics_.p2_cos_error = fm.val_cos_err;
            }
        }
    }
}

bool ContinuumEngine::save_checkpoint(uint64_t now_wall_ms, bool force, std::string* err) {
    if (!ckpt_store_ || ckpt_store_->dir().empty()) return false;
    CheckpointPayload p;
    p.ns_epoch = slab_store_->id_alloc().ns_epoch();
    p.saved_wall_epoch_ms = now_wall_ms;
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

    bool ok = ckpt_store_->save(p, now_wall_ms, force, err);
    if (ok) {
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
    metrics_.a3_bridges = a3_store_->size();
    metrics_.d1_entries = disp_store_->size();
    metrics_.mod_rev = mod_ctrl_->snapshot().rev;
    std::memcpy(metrics_.mod_m, mod_ctrl_->snapshot().m, sizeof(metrics_.mod_m));
}

EngineMetrics ContinuumEngine::metrics() const { return metrics_; }

std::string ContinuumEngine::telemetry_json(const std::string& wall_utc) const {
    const EngineMetrics& m = metrics_;
    std::ostringstream os;
    os << "{"
       << "\"wall_utc\":\"" << wall_utc << "\","
       << "\"host_id\":\"" << m.host_id << "\","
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
       << "\"p0_cos_error\":" << m.p0_cos_error << ","
       << "\"p1_cos_error\":" << m.p1_cos_error << ","
       << "\"p2_cos_error\":" << m.p2_cos_error << ","
       << "\"p2_model_version\":" << m.p2_model_version << ","
       << "\"h1_dim\":" << m.h1_dim << ","
       << "\"a3_bridges\":" << m.a3_bridges << ","
       << "\"d1_entries\":" << m.d1_entries << ","
       << "\"ckpt_count\":" << m.ckpt_count << ","
       << "\"ckpt_bytes_written\":" << m.ckpt_bytes_written << ","
       << "\"law_shadow_evals\":" << m.law_shadow_evals << ","
       << "\"slab_demotions\":" << m.slab_demotions << ","
       << "\"slab_reclaims\":" << m.slab_reclaims << ","
       << "\"organ_queries_dispatched\":" << m.organ_queries_dispatched << ","
       << "\"organ_waits_resumed\":" << m.organ_waits_resumed << ","
       << "\"organ_timeouts\":" << m.organ_timeouts << ","
       << "\"g_internal_triggers\":" << m.g_internal_triggers << ","
       << "\"e0_attempts\":" << m.e0_attempts << ","
       << "\"e0_withheld\":" << m.e0_withheld << ","
       << "\"action_effects_observed\":" << m.action_effects_observed << ","
       << "\"fm_pred_err\":" << m.fm_pred_err << ","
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
