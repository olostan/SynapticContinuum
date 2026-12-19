#include "evidence_matcher.hpp"

#include <algorithm>
#include <cmath>

namespace v4 {

namespace {

inline uint64_t abs_diff_u64(uint64_t a, uint64_t b) { return a >= b ? (a - b) : (b - a); }

inline bool vector_finite_nonzero(const float v[V4_DIM], float& out_norm) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(v[i])) return false;
        n2 += v[i] * v[i];
    }
    out_norm = std::sqrt(n2);
    return v4_isfinite(out_norm) && out_norm > V4_NORM_EPS;
}

inline uint64_t pair_key(PredId pred_id, uint64_t obs_rel_seq, uint64_t src_hash) {
    uint64_t h = hash_logical_id(pred_id.id);
    h = fnv1a64(&obs_rel_seq, sizeof(obs_rel_seq), h);
    return fnv1a64(&src_hash, sizeof(src_hash), h);
}

}  // namespace

EvidenceMatcher::EvidenceMatcher(uint64_t ns_epoch) : ns_epoch_(ns_epoch ? ns_epoch : 1ULL) {}

void EvidenceMatcher::reset(uint64_t ns_epoch) {
    ns_epoch_ = ns_epoch ? ns_epoch : 1ULL;
    evid_seq_ = 0;
    open_.clear();
    evidence_log_.clear();
    reliability_.clear();
    group_credit_.clear();
    seen_pred_source_keys_.clear();
    stats_ = DenominatorStats{};
}

EvidId EvidenceMatcher::next_evid_id() { return EvidId{ns_epoch_, ++evid_seq_}; }

void EvidenceMatcher::bump_reject(ProspectiveRejectReason r) {
    const size_t idx = static_cast<size_t>(r);
    if (idx < static_cast<size_t>(ProspectiveRejectReason::COUNT)) {
        ++stats_.reject_counts[idx];
    }
}

ProspectiveRejectReason EvidenceMatcher::check_prospective_cut(const PredictionCommitment& commit,
                                                               const WatermarkBundle& wms,
                                                               uint64_t target_release_seq) {
    if (commit.kind != ForecastKind::PROSPECTIVE_PUBLIC) {
        return ProspectiveRejectReason::NON_PROSPECTIVE_KIND;
    }
    if (commit.receipt_seq >= target_release_seq) {
        return ProspectiveRejectReason::RECEIPT_NOT_BEFORE_TARGET;
    }
    if (wms.a_trace_wm >= target_release_seq)   return ProspectiveRejectReason::WATERMARK_CONTAMINATED_A;
    if (wms.h_basis_wm >= target_release_seq)   return ProspectiveRejectReason::WATERMARK_CONTAMINATED_H;
    if (wms.d_disp_wm >= target_release_seq)    return ProspectiveRejectReason::WATERMARK_CONTAMINATED_D;
    if (wms.model_wm >= target_release_seq)     return ProspectiveRejectReason::WATERMARK_CONTAMINATED_MODEL;
    if (wms.index_wm >= target_release_seq)     return ProspectiveRejectReason::WATERMARK_CONTAMINATED_INDEX;
    if (wms.mod_wm >= target_release_seq)       return ProspectiveRejectReason::WATERMARK_CONTAMINATED_MOD;
    if (wms.organ_wm >= target_release_seq)     return ProspectiveRejectReason::WATERMARK_CONTAMINATED_ORGAN;
    if (wms.admission_wm >= target_release_seq) return ProspectiveRejectReason::WATERMARK_CONTAMINATED_ADMISSION;
    if (commit.max_public_release_seq >= target_release_seq) {
        return ProspectiveRejectReason::WATERMARK_CONTAMINATED_MODEL;
    }
    return ProspectiveRejectReason::NONE;
}

bool EvidenceMatcher::admit_commitment(const PredictionCommitment& commit,
                                       const WatermarkBundle& watermarks,
                                       const GeometryKey& geom_key,
                                       uint32_t independent_group_key,
                                       uint64_t track_hint,
                                       uint64_t world_epoch,
                                       float baseline_cos_error,
                                       ProspectiveRejectReason* out_reason) {
    ++stats_.offered;
    float norm = 0.0f;
    if (!commit.valid_flag || !commit.pred_id.valid() ||
        !vector_finite_nonzero(commit.predicted_z, norm)) {
        bump_reject(ProspectiveRejectReason::INVALID_COMMITMENT);
        if (out_reason) *out_reason = ProspectiveRejectReason::INVALID_COMMITMENT;
        return false;
    }
    ++stats_.eligible;

    // Protected capacity 4096: never overwrite live protection.
    if (open_.size() >= V4_MAX_OPEN_COMMITMENTS) {
        ++stats_.declined_full;
        bump_reject(ProspectiveRejectReason::TABLE_FULL);
        if (out_reason) *out_reason = ProspectiveRejectReason::TABLE_FULL;
        return false;
    }

    CommitmentEntry entry;
    entry.commit                = commit;
    entry.watermarks            = watermarks;
    entry.geom_key              = geom_key;
    entry.independent_group_key = independent_group_key;
    entry.track_hint            = track_hint;
    entry.world_epoch           = world_epoch ? world_epoch : 1ULL;
    // Conservatively propagate max watermark onto stored commitment receipt.
    const uint64_t wm_max = watermarks.max_wm();
    if (wm_max > entry.commit.max_public_release_seq) {
        entry.commit.max_public_release_seq = wm_max;
    }
    if (baseline_cos_error >= 0.0f && v4_isfinite(baseline_cos_error)) {
        entry.has_baseline_error = 1;
        entry.baseline_cos_error = baseline_cos_error;
    }

    open_.push_back(entry);
    ++stats_.admitted;
    if (commit.kind == ForecastKind::PROSPECTIVE_PUBLIC) {
        ++stats_.timely_sealed;
    }
    if (out_reason) *out_reason = ProspectiveRejectReason::NONE;
    return true;
}

bool EvidenceMatcher::evaluate_pair(CommitmentEntry& entry,
                                    const ObservationPacket& obs,
                                    EvidenceRecord& out_ev) {
    // Scope checks: epoch, group, track (if specified)
    if (obs.world_epoch != entry.world_epoch) return false;
    if (entry.commit.group_id.valid() && obs.group_id != entry.commit.group_id) return false;
    if (entry.track_hint != 0 && obs.track_hint != 0 && obs.track_hint != entry.track_hint) {
        return false;
    }

    // Time domain check
    if (obs.time_domain != entry.commit.time_domain) {
        ++stats_.wrong_domain;
        bump_reject(ProspectiveRejectReason::WRONG_TIME_DOMAIN);
        return false;
    }

    // Horizon window check: [target - tol, target + tol]
    const uint64_t t_diff = abs_diff_u64(obs.source_time_ms, entry.commit.target_time_ms);
    if (t_diff > entry.commit.tolerance_ms) return false;

    // Duplicate delivery check
    const uint64_t pk = pair_key(entry.commit.pred_id, obs.public_release_seq, obs.source_id_hash);
    if (seen_pred_source_keys_.count(pk) > 0) {
        ++stats_.duplicate_suppressed;
        bump_reject(ProspectiveRejectReason::DUPLICATE_SOURCE_EVENT);
        return false;
    }

    // Foreign geometry check
    if (!obs.geom_key.compatible(entry.geom_key)) {
        ++stats_.foreign_space;
        bump_reject(ProspectiveRejectReason::FOREIGN_SPACE);
        return false;
    }

    // Tie-break: nearest declared time, then stable public_release_seq
    if (entry.has_matched) {
        if (t_diff > entry.best_match_time_diff) return false;
        if (t_diff == entry.best_match_time_diff && obs.public_release_seq >= entry.best_match_rel_seq) {
            return false;
        }
    }

    seen_pred_source_keys_.insert(pk);
    entry.has_matched          = 1;
    entry.best_match_time_diff = t_diff;
    entry.best_match_rel_seq   = obs.public_release_seq;
    entry.commit.resolved_flag = 1;

    out_ev = EvidenceRecord{};
    out_ev.evid_id            = next_evid_id();
    out_ev.pred_id            = entry.commit.pred_id;
    out_ev.observed_act_id    = ActId{obs.world_epoch, obs.packet_seq};
    out_ev.group_id           = obs.group_id;
    out_ev.kind               = entry.commit.kind;
    out_ev.target_release_seq = obs.public_release_seq;
    out_ev.matched_time_ms    = obs.source_time_ms;
    out_ev.source_id_hash     = obs.source_id_hash;

    // Missing / occluded is UNKNOWN (never negative!)
    if (obs.occluded_flag != 0) {
        out_ev.valid_prospective = 0;
        out_ev.leaked_cut        = 0;
        out_ev.group_credit      = 0.0f;
        ++stats_.missing_occluded;
        bump_reject(ProspectiveRejectReason::MISSING_OCCLUDED);
        return true;
    }

    // C5 transitive prospective cut verification
    const ProspectiveRejectReason cut_reason =
        check_prospective_cut(entry.commit, entry.watermarks, obs.public_release_seq);
    if (cut_reason != ProspectiveRejectReason::NONE) {
        out_ev.valid_prospective = 0;
        out_ev.leaked_cut = (cut_reason != ProspectiveRejectReason::NON_PROSPECTIVE_KIND) ? 1 : 0;
        out_ev.group_credit = 0.0f;
        if (cut_reason == ProspectiveRejectReason::RECEIPT_NOT_BEFORE_TARGET) {
            ++stats_.leaked_receipt;
        } else if (cut_reason != ProspectiveRejectReason::NON_PROSPECTIVE_KIND) {
            ++stats_.leaked_watermark;
        }
        ++stats_.reclassified_delayed;
        bump_reject(cut_reason);
    } else {
        out_ev.valid_prospective = 1;
        out_ev.leaked_cut        = 0;
        ++stats_.assessable;
    }

    // Compute unit angular error and L2 error
    float p_norm = 0.0f, y_norm = 0.0f;
    if (!vector_finite_nonzero(entry.commit.predicted_z, p_norm) ||
        !vector_finite_nonzero(obs.z_256, y_norm)) {
        out_ev.valid_prospective = 0;
        out_ev.group_credit      = 0.0f;
        bump_reject(ProspectiveRejectReason::INVALID_COMMITMENT);
        return true;
    }
    float dot = 0.0f, d2 = 0.0f;
    const float inv_p = 1.0f / p_norm;
    const float inv_y = 1.0f / y_norm;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const float pu = entry.commit.predicted_z[i] * inv_p;
        const float yu = obs.z_256[i] * inv_y;
        dot += pu * yu;
        const float df = pu - yu;
        d2 += df * df;
    }
    out_ev.cosine_error = v4_clamp(1.0f - dot, 0.0f, 2.0f);
    out_ev.l2_error     = std::sqrt(d2);

    // Independent-group credit normalization: sum(credit) <= 1.0 per transition group.
    if (out_ev.valid_prospective) {
        float& used = group_credit_[entry.independent_group_key];
        const float remaining = v4_maxf(0.0f, 1.0f - used);
        const float grant = v4_minf(1.0f, remaining);
        out_ev.group_credit = grant;
        used += grant;

        // Update source reliability Beta(1,1) cap 64 ONLY on independent discernible comparisons.
        if (grant > 0.0f) {
            bool success = false;
            if (entry.has_baseline_error) {
                success = (out_ev.cosine_error < entry.baseline_cos_error);
            } else {
                success = (out_ev.cosine_error < 0.5f);
            }
            reliability_[obs.source_id_hash].update(success);
        }
    }
    return true;
}

void EvidenceMatcher::ingest_observation(const ObservationPacket& obs,
                                         std::vector<EvidenceRecord>& out_records) {
    for (auto& entry : open_) {
        EvidenceRecord ev;
        if (evaluate_pair(entry, obs, ev)) {
            evidence_log_.push_back(ev);
            out_records.push_back(ev);
        }
    }
    // Remove resolved commitments cleanly so protected capacity frees up.
    open_.erase(std::remove_if(open_.begin(), open_.end(),
                               [](const CommitmentEntry& e) { return e.commit.resolved_flag != 0; }),
                open_.end());
}

void EvidenceMatcher::ingest_batch(const std::vector<ObservationPacket>& obs_batch,
                                   std::vector<EvidenceRecord>& out_records) {
    for (auto& entry : open_) {
        int best_idx = -1;
        uint64_t best_td = UINT64_MAX;
        uint64_t best_seq = UINT64_MAX;
        for (size_t i = 0; i < obs_batch.size(); ++i) {
            const auto& obs = obs_batch[i];
            if (obs.world_epoch != entry.world_epoch) continue;
            if (entry.commit.group_id.valid() && obs.group_id != entry.commit.group_id) continue;
            if (entry.track_hint != 0 && obs.track_hint != 0 && obs.track_hint != entry.track_hint) {
                continue;
            }
            if (obs.time_domain != entry.commit.time_domain) continue;
            const uint64_t td = abs_diff_u64(obs.source_time_ms, entry.commit.target_time_ms);
            if (td > entry.commit.tolerance_ms) continue;
            if (!obs.geom_key.compatible(entry.geom_key)) continue;
            if (td < best_td || (td == best_td && obs.public_release_seq < best_seq)) {
                best_td = td;
                best_seq = obs.public_release_seq;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0) {
            EvidenceRecord ev;
            if (evaluate_pair(entry, obs_batch[static_cast<size_t>(best_idx)], ev)) {
                evidence_log_.push_back(ev);
                out_records.push_back(ev);
            }
        }
    }
    open_.erase(std::remove_if(open_.begin(), open_.end(),
                               [](const CommitmentEntry& e) { return e.commit.resolved_flag != 0; }),
                open_.end());
}

size_t EvidenceMatcher::expire_open_before(uint64_t now_time_ms,
                                           TimeDomain domain,
                                           uint64_t grace_ms) {
    const size_t before = open_.size();
    open_.erase(std::remove_if(open_.begin(), open_.end(),
                               [&](const CommitmentEntry& e) {
                                   if (e.commit.time_domain != domain) return false;
                                   const uint64_t cutoff = e.commit.target_time_ms +
                                                           e.commit.tolerance_ms + grace_ms;
                                   if (now_time_ms > cutoff) {
                                       ++stats_.expired;
                                       bump_reject(ProspectiveRejectReason::EXPIRED_NO_TARGET);
                                       return true;
                                   }
                                   return false;
                               }),
                open_.end());
    return before - open_.size();
}

SourceReliability EvidenceMatcher::reliability(uint64_t source_id_hash) const {
    auto it = reliability_.find(source_id_hash);
    if (it == reliability_.end()) return SourceReliability{};
    return it->second;
}

float EvidenceMatcher::group_credit_used(uint32_t independent_group_key) const {
    auto it = group_credit_.find(independent_group_key);
    return it == group_credit_.end() ? 0.0f : it->second;
}

}  // namespace v4
