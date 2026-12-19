#pragma once
// SynapticContinuum V4 — Prospective Prediction Commitments & Evidence Matcher (W5).
// Enforces:
//   - Protected commitment table cap 4096 (decline new when full; never overwrite live).
//   - C5 transitive prospective cuts: receipt_seq < target_release_seq AND every consumed
//     derived-view watermark (A/H/D/Model/Index/M/Organ/Admission) < target_release_seq.
//   - Exact (time_domain, target_time_ms +/- tolerance_ms, compatible GeometryKey) matching
//     with nearest-time then stable public_release_seq tiebreak.
//   - Independent-group credit normalization: sum(weight) <= 1.0 per transition group.
//   - Beta-like source reliability prior (a=1, b=1, effective count cap 64).

#include "dev_world.hpp"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace v4 {

constexpr size_t V4_MAX_OPEN_COMMITMENTS = 4096u;
constexpr float  V4_RELIABILITY_CAP      = 64.0f;

// C5 conservative transitive watermarks for every derived view consumed by a commitment.
struct WatermarkBundle {
    uint64_t a_trace_wm   = 0;  // A1/A2/A3 priming, habituation, bridges
    uint64_t h_basis_wm   = 0;  // H acquired representational basis/state
    uint64_t d_disp_wm    = 0;  // D1 contextual dispositions
    uint64_t model_wm     = 0;  // Prediction model weights / normalizer
    uint64_t index_wm     = 0;  // Rendezvous ANN index
    uint64_t mod_wm       = 0;  // M6 modulation snapshot
    uint64_t organ_wm     = 0;  // Organ state / inventory
    uint64_t admission_wm = 0;  // Admission / cue queue

    uint64_t max_wm() const {
        uint64_t m = a_trace_wm;
        if (h_basis_wm > m) m = h_basis_wm;
        if (d_disp_wm > m) m = d_disp_wm;
        if (model_wm > m) m = model_wm;
        if (index_wm > m) m = index_wm;
        if (mod_wm > m) m = mod_wm;
        if (organ_wm > m) m = organ_wm;
        if (admission_wm > m) m = admission_wm;
        return m;
    }
};

enum class ProspectiveRejectReason : uint8_t {
    NONE                           = 0,
    TABLE_FULL                     = 1,
    INVALID_COMMITMENT             = 2,
    RECEIPT_NOT_BEFORE_TARGET      = 3,
    WATERMARK_CONTAMINATED_A       = 4,
    WATERMARK_CONTAMINATED_H       = 5,
    WATERMARK_CONTAMINATED_D       = 6,
    WATERMARK_CONTAMINATED_MODEL   = 7,
    WATERMARK_CONTAMINATED_INDEX   = 8,
    WATERMARK_CONTAMINATED_MOD     = 9,
    WATERMARK_CONTAMINATED_ORGAN   = 10,
    WATERMARK_CONTAMINATED_ADMISSION = 11,
    FOREIGN_SPACE                  = 12,
    WRONG_TIME_DOMAIN              = 13,
    MISSING_OCCLUDED               = 14,
    AMBIGUOUS_TIE                  = 15,
    DUPLICATE_SOURCE_EVENT         = 16,
    NON_PROSPECTIVE_KIND           = 17,
    EXPIRED_NO_TARGET              = 18,
    NOT_DISCERNIBLE                = 19,
    COUNT                          = 20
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
    uint64_t reject_counts[static_cast<size_t>(ProspectiveRejectReason::COUNT)] = {0};
};

// Weak Beta-like prior (a=1, b=1), bounded effective count cap = 64.
struct SourceReliability {
    float alpha = 1.0f;
    float beta  = 1.0f;

    float effective_count() const { return (alpha + beta) - 2.0f; }
    float mean() const { return alpha / (alpha + beta); }

    void update(bool success) {
        if (success) {
            alpha += 1.0f;
        } else {
            beta += 1.0f;
        }
        const float eff = (alpha + beta) - 2.0f;
        if (eff > V4_RELIABILITY_CAP) {
            const float scale = V4_RELIABILITY_CAP / eff;
            alpha = 1.0f + (alpha - 1.0f) * scale;
            beta  = 1.0f + (beta - 1.0f) * scale;
        }
    }
};

struct CommitmentEntry {
    PredictionCommitment commit;
    WatermarkBundle      watermarks;
    GeometryKey          geom_key;
    uint32_t             independent_group_key = 0;
    uint64_t             track_hint            = 0;  // 0 = accept any track in group
    uint64_t             world_epoch           = 1;
    uint64_t             best_match_time_diff  = UINT64_MAX;
    uint64_t             best_match_rel_seq    = UINT64_MAX;
    uint8_t              has_matched           = 0;
    uint8_t              has_baseline_error    = 0;
    float                baseline_cos_error    = 0.0f;
};

class EvidenceMatcher {
public:
    explicit EvidenceMatcher(uint64_t ns_epoch = 1ULL);

    // Admit a pre-outcome prediction commitment into the protected table (cap 4096).
    // Never overwrites existing live commitments; returns false with TABLE_FULL if full.
    bool admit_commitment(const PredictionCommitment& commit,
                          const WatermarkBundle& watermarks,
                          const GeometryKey& geom_key,
                          uint32_t independent_group_key = 0,
                          uint64_t track_hint = 0,
                          uint64_t world_epoch = 1,
                          float baseline_cos_error = -1.0f,
                          ProspectiveRejectReason* out_reason = nullptr);

    // Match an incoming public ObservationPacket against open commitments.
    // Appends immutable EvidenceRecords to out_records (and internal log).
    void ingest_observation(const ObservationPacket& obs,
                            std::vector<EvidenceRecord>& out_records);

    // Batch match selecting nearest declared time then stable public_release_seq per commitment.
    void ingest_batch(const std::vector<ObservationPacket>& obs_batch,
                      std::vector<EvidenceRecord>& out_records);

    // Expire unresolved commitments older than target_time_ms + tolerance_ms + grace_ms.
    // Timeouts NEVER count as false outcomes.
    size_t expire_open_before(uint64_t now_time_ms, TimeDomain domain, uint64_t grace_ms = 500);

    // Check C5 transitive cut explicitly. Returns NONE if strictly clean.
    static ProspectiveRejectReason check_prospective_cut(const PredictionCommitment& commit,
                                                         const WatermarkBundle& wms,
                                                         uint64_t target_release_seq);

    // Query stats and reliability.
    const DenominatorStats& stats() const { return stats_; }
    SourceReliability reliability(uint64_t source_id_hash) const;
    float group_credit_used(uint32_t independent_group_key) const;
    size_t open_count() const { return open_.size(); }
    size_t evidence_count() const { return evidence_log_.size(); }
    const std::vector<EvidenceRecord>& evidence_log() const { return evidence_log_; }
    void reset(uint64_t ns_epoch = 1ULL);

private:
    EvidId next_evid_id();
    void bump_reject(ProspectiveRejectReason r);
    bool evaluate_pair(CommitmentEntry& entry,
                       const ObservationPacket& obs,
                       EvidenceRecord& out_ev);

    uint64_t ns_epoch_  = 1ULL;
    uint64_t evid_seq_  = 0;

    std::vector<CommitmentEntry>            open_;
    std::vector<EvidenceRecord>             evidence_log_;
    std::unordered_map<uint64_t, SourceReliability> reliability_;
    std::unordered_map<uint32_t, float>     group_credit_;
    std::unordered_set<uint64_t>            seen_pred_source_keys_;
    DenominatorStats                        stats_;
};

}  // namespace v4
