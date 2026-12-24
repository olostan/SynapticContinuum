#pragma once
// SynapticContinuum V4 — Prospective Prediction Commitments, Evidence Matcher & EvidenceLedger (W5 / Wave B1.3).
// Enforces:
//   - Protected commitment table cap 4096 (decline new when full; never overwrite live).
//   - C5 transitive prospective cuts: receipt_seq < target_release_seq AND every consumed
//     derived-view watermark (A/H/D/Model/Index/M/Organ/Admission) < target_release_seq.
//   - Multi-source & delayed revision retention: commitments remain open until
//     target_time_ms + tolerance_ms + grace_ms so independent sources and corrections append
//     immutable EvidenceRecords (deduped per (pred_id, source_id_hash, obs_act_id)).
//   - Bounded immutable EvidenceView / EvidenceLedger (cap 4096) keyed by ActId & context_sig_hash.
//   - Independent-group credit normalization (sum <= 1.0) + Beta(1,1) source reliability cap 64.
//   - Full binary serialize_state / deserialize_state.

#include "dev_world.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace v4 {

struct InterpretationView;
struct TargetInterpretation;

constexpr size_t V4_MAX_OPEN_COMMITMENTS = 4096u;
constexpr size_t V4_MAX_EVIDENCE_LEDGER  = 4096u;
constexpr float  V4_RELIABILITY_CAP      = 64.0f;

struct WatermarkBundle {
    uint64_t a_trace_wm   = 0;
    uint64_t h_basis_wm   = 0;
    uint64_t d_disp_wm    = 0;
    uint64_t model_wm     = 0;
    uint64_t index_wm     = 0;
    uint64_t mod_wm       = 0;
    uint64_t organ_wm     = 0;
    uint64_t admission_wm = 0;
    // Gen-2 transitive watermarks
    uint64_t rel_wm       = 0;
    uint64_t scope_wm     = 0;
    uint64_t interp_wm    = 0;

    uint64_t max_wm() const {
        uint64_t m = a_trace_wm;
        if (h_basis_wm > m) m = h_basis_wm;
        if (d_disp_wm > m) m = d_disp_wm;
        if (model_wm > m) m = model_wm;
        if (index_wm > m) m = index_wm;
        if (mod_wm > m) m = mod_wm;
        if (organ_wm > m) m = organ_wm;
        if (admission_wm > m) m = admission_wm;
        if (rel_wm > m) m = rel_wm;
        if (scope_wm > m) m = scope_wm;
        if (interp_wm > m) m = interp_wm;
        return m;
    }
};

enum class ProspectiveRejectReason : uint8_t {
    NONE                            = 0,
    TABLE_FULL                      = 1,
    INVALID_COMMITMENT              = 2,
    RECEIPT_NOT_BEFORE_TARGET       = 3,
    WATERMARK_CONTAMINATED_A        = 4,
    WATERMARK_CONTAMINATED_H        = 5,
    WATERMARK_CONTAMINATED_D        = 6,
    WATERMARK_CONTAMINATED_MODEL    = 7,
    WATERMARK_CONTAMINATED_INDEX    = 8,
    WATERMARK_CONTAMINATED_MOD      = 9,
    WATERMARK_CONTAMINATED_ORGAN    = 10,
    WATERMARK_CONTAMINATED_ADMISSION = 11,
    FOREIGN_SPACE                   = 12,
    WRONG_TIME_DOMAIN               = 13,
    MISSING_OCCLUDED                = 14,
    AMBIGUOUS_TIE                   = 15,
    DUPLICATE_SOURCE_EVENT          = 16,
    NON_PROSPECTIVE_KIND            = 17,
    EXPIRED_NO_TARGET               = 18,
    NOT_DISCERNIBLE                 = 19,
    WATERMARK_CONTAMINATED_REL      = 20,
    WATERMARK_CONTAMINATED_SCOPE    = 21,
    WATERMARK_CONTAMINATED_INTERP   = 22,
    COUNT                           = 23
};

struct DenominatorStats {
    uint64_t offered              = 0;
    uint64_t eligible             = 0;
    uint64_t admitted             = 0;
    uint64_t timely_sealed        = 0;
    uint64_t assessable           = 0;
    uint64_t declined_full        = 0;
    uint64_t leaked_receipt       = 0;
    uint64_t leaked_watermark     = 0;
    uint64_t reclassified_delayed = 0;
    uint64_t missing_occluded     = 0;
    uint64_t foreign_space        = 0;
    uint64_t wrong_domain         = 0;
    uint64_t duplicate_suppressed = 0;
    uint64_t expired              = 0;
    uint64_t revisions_recorded   = 0;
    uint64_t reject_counts[static_cast<size_t>(ProspectiveRejectReason::COUNT)] = {0};
};

struct SourceReliability {
    float alpha = 1.0f;
    float beta  = 1.0f;

    float effective_count() const { return (alpha + beta) - 2.0f; }
    float mean() const { return alpha / (alpha + beta); }

    void update(bool success) {
        if (success) alpha += 1.0f;
        else         beta  += 1.0f;
        const float eff = (alpha + beta) - 2.0f;
        if (eff > V4_RELIABILITY_CAP) {
            const float scale = V4_RELIABILITY_CAP / eff;
            alpha = 1.0f + (alpha - 1.0f) * scale;
            beta  = 1.0f + (beta - 1.0f) * scale;
        }
    }
};

struct EvidenceSummaryStats {
    uint32_t support_count       = 0;
    uint32_t contradiction_count = 0;
    uint32_t censored_count      = 0;
    float    mean_cos_err        = 0.0f;
    float    mean_uncertainty    = 0.0f;
};

struct EvidenceLinkRecord {
    EvidId               evid_id;
    PredId               pred_id;
    ActId                matched_obs_act_id;
    EvidenceStatus       status             = EvidenceStatus::MATCHED_CLEAN;
    uint8_t              is_shadow          = 0;
    uint32_t             model_version      = 0;
    float                cosine_error       = 0.0f;
    float                confidence         = 0.0f;
    float                uncertainty        = 0.0f;
    uint64_t             target_release_seq = 0;
    EvidenceSummaryStats stats;
};

struct EvidenceView {
    uint64_t version       = 0;
    uint64_t evicted_count = 0;
    uint64_t total_linked  = 0;
    std::unordered_map<uint64_t, EvidenceSummaryStats> by_act_hash;
    std::unordered_map<uint64_t, EvidenceSummaryStats> by_ctx_hash;
    std::unordered_map<uint64_t, EvidenceLinkRecord>   link_by_act_hash;
    std::unordered_map<uint64_t, EvidenceLinkRecord>   link_by_obs_act_hash;

    bool lookup_act(ActId id, EvidenceSummaryStats& out) const {
        auto it = by_act_hash.find(hash_logical_id(id.id));
        if (it == by_act_hash.end()) return false;
        out = it->second;
        return true;
    }
    bool lookup_for_act(const ActId& act_id, EvidenceLinkRecord& out) const {
        if (!act_id.valid()) return false;
        auto it = link_by_act_hash.find(hash_logical_id(act_id.id));
        if (it != link_by_act_hash.end()) {
            out = it->second;
            return true;
        }
        auto it_obs = link_by_obs_act_hash.find(hash_logical_id(act_id.id));
        if (it_obs != link_by_obs_act_hash.end()) {
            out = it_obs->second;
            return true;
        }
        return false;
    }
    bool lookup_for_act(const ActId& act_id,
                        PredId& out_pred_id,
                        ActId& out_obs_act_id,
                        EvidenceSummaryStats& out_stats) const {
        EvidenceLinkRecord lr;
        if (!lookup_for_act(act_id, lr)) return false;
        out_pred_id    = lr.pred_id;
        out_obs_act_id = lr.matched_obs_act_id;
        out_stats      = lr.stats;
        return true;
    }
    bool lookup_ctx(uint64_t ctx_sig_hash, EvidenceSummaryStats& out) const {
        auto it = by_ctx_hash.find(ctx_sig_hash);
        if (it == by_ctx_hash.end()) return false;
        out = it->second;
        return true;
    }
    static bool lookup_revisions_for_ref(TaggedRef ref,
                                         const InterpretationView* interp_view,
                                         TargetInterpretation& out);
};

struct CommitmentEntry {
    PredictionCommitment commit;
    WatermarkBundle      watermarks;
    GeometryKey          geom_key;
    uint32_t             independent_group_key = 0;
    uint64_t             track_hint            = 0;
    uint64_t             world_epoch           = 1;
    uint64_t             best_match_time_diff  = UINT64_MAX;
    uint64_t             best_match_rel_seq    = UINT64_MAX;
    EvidId               last_evid_id;
    uint64_t             first_source_hash     = 0;
    float                first_cos_error       = 0.0f;
    uint8_t              has_first_source      = 0;
    uint8_t              has_matched           = 0;
    uint8_t              has_baseline_error    = 0;
    uint8_t              reserved_pad          = 0;
    float                baseline_cos_error    = 0.0f;
};

class EvidenceMatcher {
public:
    explicit EvidenceMatcher(uint64_t ns_epoch = 1ULL);

    bool admit_commitment(const PredictionCommitment& commit,
                          const WatermarkBundle& watermarks,
                          const GeometryKey& geom_key,
                          uint32_t independent_group_key = 0,
                          uint64_t track_hint = 0,
                          uint64_t world_epoch = 1,
                          float baseline_cos_error = -1.0f,
                          ProspectiveRejectReason* out_reason = nullptr);

    // Live API: records real published ActId on EvidenceRecord and retains commitment open
    // until expire_open_before() so multiple independent sources / corrections can attach.
    void ingest_observation(const ObservationPacket& obs,
                            ActId published_act_id,
                            std::vector<EvidenceRecord>& out_records);

    // Legacy 2-arg overload (derives ActId from world_epoch/packet_seq).
    void ingest_observation(const ObservationPacket& obs,
                            std::vector<EvidenceRecord>& out_records);

    void ingest_batch(const std::vector<ObservationPacket>& obs_batch,
                      std::vector<EvidenceRecord>& out_records);

    size_t expire_open_before(uint64_t now_time_ms, TimeDomain domain, uint64_t grace_ms = 500);

    static ProspectiveRejectReason check_prospective_cut(const PredictionCommitment& commit,
                                                         const WatermarkBundle& wms,
                                                         uint64_t target_release_seq);

    static bool lookup_revisions_for_ref(TaggedRef ref,
                                         const InterpretationView* interp_view,
                                         TargetInterpretation& out);

    // Immutable bounded ledger view for ContextBuilder, ModulationController, ModelBank.
    std::shared_ptr<const EvidenceView> evidence_view() const;

    // Persistence of open commitments, reliability priors, group credits, bounded ledger.
    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

    DenominatorStats stats() const;
    SourceReliability reliability(uint64_t source_id_hash) const;
    float group_credit_used(uint32_t independent_group_key) const;
    size_t open_count() const;
    size_t evidence_count() const;
    std::vector<EvidenceRecord> evidence_log() const;
    void reset(uint64_t ns_epoch = 1ULL);

private:
    struct LedgerRecord {
        EvidenceRecord ev;
        uint64_t       ctx_sig_hash = 0;
    };

    EvidId next_evid_id();
    void bump_reject(ProspectiveRejectReason r);
    bool evaluate_pair(CommitmentEntry& entry,
                       const ObservationPacket& obs,
                       ActId published_act_id,
                       EvidenceRecord& out_ev);
    void ingest_observation_locked(const ObservationPacket& obs,
                                   ActId published_act_id,
                                   std::vector<EvidenceRecord>& out_records);
    void append_ledger(const EvidenceRecord& ev, uint64_t ctx_sig_hash);
    void rebuild_view();

    mutable std::mutex                               mu_;
    uint64_t ns_epoch_       = 1ULL;
    uint64_t evid_seq_       = 0;
    uint64_t view_version_   = 0;
    uint64_t ledger_evicted_ = 0;
    uint64_t ledger_total_   = 0;

    std::vector<CommitmentEntry>                     open_;
    std::vector<EvidenceRecord>                      evidence_log_;
    std::deque<LedgerRecord>                         ledger_;
    std::shared_ptr<const EvidenceView>              published_view_;
    std::unordered_map<uint64_t, SourceReliability>  reliability_;
    std::unordered_map<uint32_t, float>              group_credit_;
    std::unordered_set<uint64_t>                     seen_pred_source_keys_;
    DenominatorStats                                 stats_;
};

}  // namespace v4
