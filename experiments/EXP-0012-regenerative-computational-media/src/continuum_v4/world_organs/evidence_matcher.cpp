#include "evidence_matcher.hpp"

#include "../runtime/relation_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr uint32_t kEvidSerMagic = 0x45563456u;  // "V4VE"
constexpr uint32_t kEvidSerVer   = 1u;

template <typename T>
inline void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
inline bool des_pod(const uint8_t* data, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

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

inline uint64_t pair_key(PredId pred_id, uint64_t src_hash, ActId obs_act_id) {
    uint64_t h = hash_logical_id(pred_id.id);
    h = fnv1a64(&src_hash, sizeof(src_hash), h);
    const uint64_t oh = hash_logical_id(obs_act_id.id);
    return fnv1a64(&oh, sizeof(oh), h);
}

inline void accumulate_summary(EvidenceSummaryStats& st, const EvidenceRecord& ev) {
    const uint32_t prev_tot = st.support_count + st.contradiction_count;
    if (ev.status == EvidenceStatus::CENSORED_UNKNOWN) {
        ++st.censored_count;
        return;
    }
    if (ev.status == EvidenceStatus::CONTRADICTORY_REVISION || ev.cosine_error >= 0.5f) {
        ++st.contradiction_count;
    } else if (ev.status == EvidenceStatus::MATCHED_CLEAN) {
        ++st.support_count;
    } else {
        return;
    }
    const float next_tot = static_cast<float>(prev_tot + 1u);
    st.mean_cos_err     = (st.mean_cos_err * prev_tot + ev.cosine_error) / next_tot;
    st.mean_uncertainty = (st.mean_uncertainty * prev_tot + ev.uncertainty) / next_tot;
}

}  // namespace

EvidenceMatcher::EvidenceMatcher(uint64_t ns_epoch)
    : ns_epoch_(ns_epoch ? ns_epoch : 1ULL),
      published_view_(std::make_shared<EvidenceView>()) {}

void EvidenceMatcher::reset(uint64_t ns_epoch) {
    std::lock_guard<std::mutex> lk(mu_);
    ns_epoch_ = ns_epoch ? ns_epoch : 1ULL;
    evid_seq_ = 0;
    view_version_ = 0;
    ledger_evicted_ = 0;
    ledger_total_ = 0;
    open_.clear();
    evidence_log_.clear();
    ledger_.clear();
    published_view_ = std::make_shared<EvidenceView>();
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

void EvidenceMatcher::rebuild_view() {
    auto v = std::make_shared<EvidenceView>();
    v->version       = ++view_version_;
    v->evicted_count = ledger_evicted_;
    v->total_linked  = ledger_total_;
    for (const auto& rec : ledger_) {
        if (rec.ev.anchor_act_id.valid()) {
            const uint64_t ah = hash_logical_id(rec.ev.anchor_act_id.id);
            EvidenceSummaryStats& st = v->by_act_hash[ah];
            accumulate_summary(st, rec.ev);
            EvidenceLinkRecord& lr = v->link_by_act_hash[ah];
            lr.evid_id            = rec.ev.evid_id;
            lr.pred_id            = rec.ev.pred_id;
            lr.matched_obs_act_id = rec.ev.observed_act_id;
            lr.status             = rec.ev.status;
            lr.is_shadow          = rec.ev.is_shadow;
            lr.model_version      = rec.ev.model_version;
            lr.cosine_error       = rec.ev.cosine_error;
            lr.confidence         = rec.ev.confidence;
            lr.uncertainty        = rec.ev.uncertainty;
            lr.target_release_seq = rec.ev.target_release_seq;
            lr.stats              = st;
        }
        if (rec.ev.observed_act_id.valid()) {
            const uint64_t oh = hash_logical_id(rec.ev.observed_act_id.id);
            EvidenceLinkRecord& lr = v->link_by_obs_act_hash[oh];
            lr.evid_id            = rec.ev.evid_id;
            lr.pred_id            = rec.ev.pred_id;
            lr.matched_obs_act_id = rec.ev.observed_act_id;
            lr.status             = rec.ev.status;
            lr.is_shadow          = rec.ev.is_shadow;
            lr.model_version      = rec.ev.model_version;
            lr.cosine_error       = rec.ev.cosine_error;
            lr.confidence         = rec.ev.confidence;
            lr.uncertainty        = rec.ev.uncertainty;
            lr.target_release_seq = rec.ev.target_release_seq;
            if (rec.ev.anchor_act_id.valid()) {
                auto it_st = v->by_act_hash.find(hash_logical_id(rec.ev.anchor_act_id.id));
                if (it_st != v->by_act_hash.end()) lr.stats = it_st->second;
            }
        }
        if (rec.ctx_sig_hash != 0) {
            accumulate_summary(v->by_ctx_hash[rec.ctx_sig_hash], rec.ev);
        }
    }
    published_view_ = std::move(v);
}

void EvidenceMatcher::append_ledger(const EvidenceRecord& ev, uint64_t ctx_sig_hash) {
    if (ledger_.size() >= V4_MAX_EVIDENCE_LEDGER) {
        ledger_.pop_front();
        ++ledger_evicted_;
    }
    ++ledger_total_;
    ledger_.push_back(LedgerRecord{ev, ctx_sig_hash});
    rebuild_view();
}

bool EvidenceView::lookup_revisions_for_ref(TaggedRef ref,
                                            const InterpretationView* interp_view,
                                            TargetInterpretation& out) {
    if (interp_view == nullptr || !ref.valid()) return false;
    return interp_view->lookup(ref, out);
}

bool EvidenceMatcher::lookup_revisions_for_ref(TaggedRef ref,
                                               const InterpretationView* interp_view,
                                               TargetInterpretation& out) {
    return EvidenceView::lookup_revisions_for_ref(ref, interp_view, out);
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
    if (wms.rel_wm >= target_release_seq)       return ProspectiveRejectReason::WATERMARK_CONTAMINATED_REL;
    if (wms.scope_wm >= target_release_seq)     return ProspectiveRejectReason::WATERMARK_CONTAMINATED_SCOPE;
    if (wms.interp_wm >= target_release_seq)    return ProspectiveRejectReason::WATERMARK_CONTAMINATED_INTERP;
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
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.offered;
    float norm = 0.0f;
    if (!commit.valid_flag || !commit.pred_id.valid() ||
        !vector_finite_nonzero(commit.predicted_z, norm)) {
        bump_reject(ProspectiveRejectReason::INVALID_COMMITMENT);
        if (out_reason) *out_reason = ProspectiveRejectReason::INVALID_COMMITMENT;
        return false;
    }
    ++stats_.eligible;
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
    if (commit.kind == ForecastKind::PROSPECTIVE_PUBLIC) ++stats_.timely_sealed;
    if (out_reason) *out_reason = ProspectiveRejectReason::NONE;
    return true;
}

bool EvidenceMatcher::evaluate_pair(CommitmentEntry& entry,
                                    const ObservationPacket& obs,
                                    ActId published_act_id,
                                    EvidenceRecord& out_ev) {
    if (obs.world_epoch != entry.world_epoch) return false;
    // AUD-V4-005: match future observations (horizon_ms > 0) by track_hint & time window,
    // NOT requiring identical GroupId across distinct timestamps!
    if (entry.commit.horizon_ms == 0u) {
        if (entry.commit.group_id.valid() && obs.group_id != entry.commit.group_id) return false;
    } else {
        if (entry.track_hint != 0 && obs.track_hint != 0) {
            if (obs.track_hint != entry.track_hint) return false;
        } else if (entry.commit.group_id.valid() && obs.group_id != entry.commit.group_id) {
            return false;
        }
    }
    if (entry.track_hint != 0 && obs.track_hint != 0 && obs.track_hint != entry.track_hint) return false;
    // AUD-V4-006: require compatible member_role so simultaneous MOTION/SUPPORT packets
    // never match ENTITY commitments (unless obs is an explicit alt-source revision).
    if (obs.is_correction == 0 && obs.member_role != entry.commit.target_member_role) {
        return false;
    }
    if (obs.time_domain != entry.commit.time_domain) {
        ++stats_.wrong_domain;
        bump_reject(ProspectiveRejectReason::WRONG_TIME_DOMAIN);
        return false;
    }
    const uint64_t t_diff = abs_diff_u64(obs.source_time_ms, entry.commit.target_time_ms);
    if (t_diff > entry.commit.tolerance_ms) return false;

    // Dedup per (pred_id, source_id_hash, obs_act_id)
    const uint64_t pk = pair_key(entry.commit.pred_id, obs.source_id_hash, published_act_id);
    if (seen_pred_source_keys_.count(pk) > 0) {
        ++stats_.duplicate_suppressed;
        bump_reject(ProspectiveRejectReason::DUPLICATE_SOURCE_EVENT);
        return false;
    }
    if (!obs.geom_key.compatible(entry.geom_key)) {
        ++stats_.foreign_space;
        bump_reject(ProspectiveRejectReason::FOREIGN_SPACE);
        return false;
    }

    seen_pred_source_keys_.insert(pk);

    out_ev = EvidenceRecord{};
    out_ev.evid_id            = next_evid_id();
    out_ev.pred_id            = entry.commit.pred_id;
    out_ev.observed_act_id    = published_act_id;
    out_ev.anchor_act_id      = entry.commit.anchor_act_id;
    out_ev.group_id           = obs.group_id;
    out_ev.kind               = entry.commit.kind;
    out_ev.pred_law           = entry.commit.pred_law;
    out_ev.is_shadow          = entry.commit.is_shadow;
    out_ev.model_version      = entry.commit.model_version;
    out_ev.target_release_seq = obs.public_release_seq;
    out_ev.matched_time_ms    = obs.source_time_ms;
    out_ev.source_id_hash     = obs.source_id_hash;
    out_ev.confidence         = obs.reported_confidence;
    out_ev.uncertainty        = entry.commit.uncertainty;

    // Check censoring BEFORE resolving
    if (obs.occluded_flag != 0) {
        out_ev.valid_prospective = 0;
        out_ev.leaked_cut        = 0;
        out_ev.status            = EvidenceStatus::CENSORED_UNKNOWN;
        out_ev.group_credit      = 0.0f;
        ++stats_.missing_occluded;
        bump_reject(ProspectiveRejectReason::MISSING_OCCLUDED);
        entry.last_evid_id = out_ev.evid_id;
        entry.has_matched  = 1;
        return true;
    }

    // Check C5 transitive prospective cut BEFORE resolving
    const ProspectiveRejectReason cut_reason =
        check_prospective_cut(entry.commit, entry.watermarks, obs.public_release_seq);
    bool cut_ok = (cut_reason == ProspectiveRejectReason::NONE);
    if (!cut_ok) {
        out_ev.valid_prospective = 0;
        out_ev.leaked_cut        = (cut_reason != ProspectiveRejectReason::NON_PROSPECTIVE_KIND) ? 1 : 0;
        out_ev.status            = EvidenceStatus::INELIGIBLE_LEAK;
        out_ev.group_credit      = 0.0f;
        if (cut_reason == ProspectiveRejectReason::RECEIPT_NOT_BEFORE_TARGET) ++stats_.leaked_receipt;
        else if (cut_reason != ProspectiveRejectReason::NON_PROSPECTIVE_KIND) ++stats_.leaked_watermark;
        ++stats_.reclassified_delayed;
        bump_reject(cut_reason);
    }

    float p_norm = 0.0f, y_norm = 0.0f;
    if (!vector_finite_nonzero(entry.commit.predicted_z, p_norm) ||
        !vector_finite_nonzero(obs.z_256, y_norm)) {
        out_ev.valid_prospective = 0;
        out_ev.status            = EvidenceStatus::INELIGIBLE_LEAK;
        out_ev.group_credit      = 0.0f;
        bump_reject(ProspectiveRejectReason::INVALID_COMMITMENT);
        return true;
    }
    float dot = 0.0f, d2 = 0.0f;
    const float inv_p = 1.0f / p_norm, inv_y = 1.0f / y_norm;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const float pu = entry.commit.predicted_z[i] * inv_p;
        const float yu = obs.z_256[i] * inv_y;
        dot += pu * yu;
        const float df = pu - yu;
        d2 += df * df;
    }
    out_ev.cosine_error = v4_clamp(1.0f - dot, 0.0f, 2.0f);
    out_ev.l2_error     = std::sqrt(d2);

    // AUD-V4-006: detect contradictory revision from explicit flag OR second distinct
    // source diverging > 0.20 in cosine error from first assessment.
    const bool alt_diverged = entry.has_first_source &&
                              (obs.source_id_hash != entry.first_source_hash) &&
                              (std::abs(out_ev.cosine_error - entry.first_cos_error) > 0.20f);
    const bool is_revision = ((obs.is_correction != 0) && entry.has_matched) || alt_diverged;

    if (cut_ok) {
        out_ev.valid_prospective = 1;
        out_ev.leaked_cut        = 0;
        out_ev.status = is_revision ? EvidenceStatus::CONTRADICTORY_REVISION
                                    : EvidenceStatus::MATCHED_CLEAN;
        if (is_revision) {
            out_ev.is_revision        = 1;
            out_ev.supersedes_evid_id = entry.last_evid_id;
            ++stats_.revisions_recorded;
        }
        ++stats_.assessable;

        // Per-independent-group training weight (sum <= 1.0)
        float& used = group_credit_[entry.independent_group_key];
        const float grant = v4_minf(1.0f, v4_maxf(0.0f, 1.0f - used));
        out_ev.group_credit = grant;
        used += grant;

        // AUD-V4-006: separate per-(commitment, source) reliability update so alt_source_hash_
        // always updates its own SourceReliability even after primary source took group credit!
        const bool success = entry.has_baseline_error
                                 ? (out_ev.cosine_error < entry.baseline_cos_error)
                                 : (out_ev.cosine_error < 0.5f);
        reliability_[obs.source_id_hash].update(success);
    }

    if (!entry.has_first_source) {
        entry.has_first_source  = 1;
        entry.first_source_hash = obs.source_id_hash;
        entry.first_cos_error   = out_ev.cosine_error;
    }
    entry.has_matched          = 1;
    entry.best_match_time_diff = std::min(entry.best_match_time_diff, t_diff);
    entry.best_match_rel_seq   = std::min(entry.best_match_rel_seq, obs.public_release_seq);
    entry.last_evid_id         = out_ev.evid_id;
    return true;
}

void EvidenceMatcher::ingest_observation_locked(const ObservationPacket& obs,
                                                ActId published_act_id,
                                                std::vector<EvidenceRecord>& out_records) {
    for (auto& entry : open_) {
        EvidenceRecord ev;
        if (evaluate_pair(entry, obs, published_act_id, ev)) {
            evidence_log_.push_back(ev);
            out_records.push_back(ev);
            append_ledger(ev, entry.commit.context_regime_hash);
        }
    }
    // Keep commitments open until expire_open_before() so multiple independent sources
    // and delayed corrections/revisions can attach immutable EvidenceRecords.
}

void EvidenceMatcher::ingest_observation(const ObservationPacket& obs,
                                         ActId published_act_id,
                                         std::vector<EvidenceRecord>& out_records) {
    std::lock_guard<std::mutex> lk(mu_);
    ingest_observation_locked(obs, published_act_id, out_records);
}

void EvidenceMatcher::ingest_observation(const ObservationPacket& obs,
                                         std::vector<EvidenceRecord>& out_records) {
    std::lock_guard<std::mutex> lk(mu_);
    ingest_observation_locked(obs, ActId{obs.world_epoch, obs.packet_seq}, out_records);
}

void EvidenceMatcher::ingest_batch(const std::vector<ObservationPacket>& obs_batch,
                                   std::vector<EvidenceRecord>& out_records) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& obs : obs_batch) {
        ingest_observation_locked(obs, ActId{obs.world_epoch, obs.packet_seq}, out_records);
    }
}

size_t EvidenceMatcher::expire_open_before(uint64_t now_time_ms,
                                           TimeDomain domain,
                                           uint64_t grace_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t before = open_.size();
    open_.erase(std::remove_if(open_.begin(), open_.end(),
                               [&](const CommitmentEntry& e) {
                                   if (e.commit.time_domain != domain) return false;
                                   const uint64_t cutoff = e.commit.target_time_ms +
                                                           e.commit.tolerance_ms + grace_ms;
                                   if (now_time_ms > cutoff) {
                                       if (!e.has_matched) {
                                           ++stats_.expired;
                                           bump_reject(ProspectiveRejectReason::EXPIRED_NO_TARGET);
                                       }
                                       return true;
                                   }
                                   return false;
                               }),
                open_.end());
    return before - open_.size();
}

std::shared_ptr<const EvidenceView> EvidenceMatcher::evidence_view() const {
    std::lock_guard<std::mutex> lk(mu_);
    return published_view_;
}

void EvidenceMatcher::serialize_state(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    ser_pod(out, kEvidSerMagic);
    ser_pod(out, kEvidSerVer);
    ser_pod(out, ns_epoch_);
    ser_pod(out, evid_seq_);
    ser_pod(out, view_version_);
    ser_pod(out, stats_);
    const uint32_t n_open = static_cast<uint32_t>(open_.size());
    ser_pod(out, n_open);
    for (const auto& e : open_) ser_pod(out, e);
    const uint32_t n_rel = static_cast<uint32_t>(reliability_.size());
    ser_pod(out, n_rel);
    for (const auto& kv : reliability_) { ser_pod(out, kv.first); ser_pod(out, kv.second); }
    const uint32_t n_gc = static_cast<uint32_t>(group_credit_.size());
    ser_pod(out, n_gc);
    for (const auto& kv : group_credit_) { ser_pod(out, kv.first); ser_pod(out, kv.second); }
    const uint32_t n_led = static_cast<uint32_t>(ledger_.size());
    ser_pod(out, n_led);
    for (const auto& lr : ledger_) { ser_pod(out, lr.ev); ser_pod(out, lr.ctx_sig_hash); }
}

bool EvidenceMatcher::deserialize_state(const uint8_t* data, size_t len) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver)) return false;
    if (magic != kEvidSerMagic || ver != kEvidSerVer) return false;
    if (!des_pod(data, len, off, ns_epoch_) ||
        !des_pod(data, len, off, evid_seq_) ||
        !des_pod(data, len, off, view_version_) ||
        !des_pod(data, len, off, stats_)) return false;
    uint32_t n_open = 0;
    if (!des_pod(data, len, off, n_open) || n_open > V4_MAX_OPEN_COMMITMENTS) return false;
    open_.resize(n_open);
    for (uint32_t i = 0; i < n_open; ++i) {
        if (!des_pod(data, len, off, open_[i])) return false;
    }
    uint32_t n_rel = 0;
    if (!des_pod(data, len, off, n_rel) || n_rel > 65536u) return false;
    reliability_.clear();
    for (uint32_t i = 0; i < n_rel; ++i) {
        uint64_t k = 0; SourceReliability sr;
        if (!des_pod(data, len, off, k) || !des_pod(data, len, off, sr)) return false;
        reliability_[k] = sr;
    }
    uint32_t n_gc = 0;
    if (!des_pod(data, len, off, n_gc) || n_gc > 262144u) return false;
    group_credit_.clear();
    for (uint32_t i = 0; i < n_gc; ++i) {
        uint32_t k = 0; float v = 0.0f;
        if (!des_pod(data, len, off, k) || !des_pod(data, len, off, v)) return false;
        group_credit_[k] = v;
    }
    uint32_t n_led = 0;
    if (!des_pod(data, len, off, n_led) || n_led > V4_MAX_EVIDENCE_LEDGER) return false;
    ledger_.clear();
    for (uint32_t i = 0; i < n_led; ++i) {
        LedgerRecord lr;
        if (!des_pod(data, len, off, lr.ev) || !des_pod(data, len, off, lr.ctx_sig_hash)) return false;
        ledger_.push_back(lr);
    }
    rebuild_view();
    return true;
}

DenominatorStats EvidenceMatcher::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

SourceReliability EvidenceMatcher::reliability(uint64_t source_id_hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = reliability_.find(source_id_hash);
    return it == reliability_.end() ? SourceReliability{} : it->second;
}

float EvidenceMatcher::group_credit_used(uint32_t independent_group_key) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = group_credit_.find(independent_group_key);
    return it == group_credit_.end() ? 0.0f : it->second;
}

size_t EvidenceMatcher::open_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return open_.size();
}

size_t EvidenceMatcher::evidence_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return evidence_log_.size();
}

std::vector<EvidenceRecord> EvidenceMatcher::evidence_log() const {
    std::lock_guard<std::mutex> lk(mu_);
    return evidence_log_;
}

}  // namespace v4
