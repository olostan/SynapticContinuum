#pragma once
// SynapticContinuum V4 — External read-only Semantic Microscope (Issue #93, JSONL v2).
// Zero copy / zero cost when disabled (--observer-off or interval_ms == 0).
// Uses a bounded observer-owned queue (32 records, <=32 KiB JSONL cap each) with
// try-lock drop-on-full/contended semantics and an off-producer writer thread.
// Validates EG2 manifest row IDs and fixture SHA-256 on configure.

#include "../common/v4_geometry.hpp"
#include "../common/v4_records.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace v4 {

struct EvidenceView;

// Backward-compatible legacy sample struct (still supported via emit_sample).
struct MicroscopeSample {
    uint64_t    lifetime_ms        = 0;
    bool        in_silence         = false;
    ActId       act_id;
    TrajId      traj_id;
    ActId       parents[V4_P1_MAX_CANDS];
    GroupId     group_id;
    OccRole     role               = OccRole::IMAGINED;
    ProfileId   profile_id;
    uint32_t    model_version      = 0;
    uint32_t    h_version          = 0;
    uint32_t    context_contributors = 0;
    float       primary_z[V4_DIM]{};
    bool        has_alt            = false;
    float       alt_z[V4_DIM]{};
    float       matched_obs_cos_err = -1.0f;
    float       mod_m[V4_M_DIM]{};
    std::string active_law_weights;
};

struct MicroscopeHistoryPoint {
    ActId      act_id;
    GroupId    group_id;
    OccRole    role               = OccRole::OBSERVED_REPORT;
    MemberRole member_role        = MemberRole::ENTITY;
    uint8_t    depicted_hint      = 0;
    uint64_t   source_time_ms     = 0;
    bool       source_time_known  = false;
    uint64_t   receipt_ms         = 0;
    uint64_t   public_release_seq = 0;
    bool       has_vec            = false;
    float      z_256[V4_DIM]{};
};

struct MicroscopeSlotInfo {
    uint8_t        slot_idx           = 0;
    bool           present            = false;
    ActId          act_id;
    WindowId       window_id;
    DiscoveryRoute discovery_route    = DiscoveryRoute::OWN;
    OccRole        role               = OccRole::OBSERVED_REPORT;
    MemberRole     member_role        = MemberRole::ENTITY;
    float          rel_time_ms        = 0.0f;
    bool           time_known         = false;
    bool           same_track         = false;
    bool           track_known        = false;
    bool           is_summary         = false;
    uint8_t        evidence_flags     = 0;
    float          score              = 0.0f;
    float          priming_val        = 0.0f;
    uint64_t       public_release_seq = 0;
};

struct MicroscopeAltCandidate {
    bool     is_committed = false;  // true only if actually committed as an occurrence
    ActId    act_id;
    TrajId   traj_id;
    uint32_t cand_index   = 0xFFFFFFFFu;
    float    score        = 0.0f;
    bool     has_vec      = false;
    float    z_256[V4_DIM]{};
};

struct MicroscopeEvidenceLink {
    bool        has_exact           = false;
    uint32_t    support_count       = 0;
    uint32_t    contradiction_count = 0;
    uint32_t    censored_count      = 0;
    float       mean_cos_err        = 0.0f;
    float       mean_uncertainty    = 0.0f;
    PredId      pred_id;
    ActId       matched_obs_act_id;
    std::string link_basis = "none_at_capture";  // "exact_act_id" | "primary_parent_anchor" | "none_at_capture"
};

struct MicroscopeCaptureV2 {
    static constexpr size_t kMaxHistory = 8u;
    static constexpr size_t kMaxAlts    = 2u;

    uint64_t    wall_epoch_ms          = 0;
    uint64_t    lifetime_ms            = 0;
    bool        in_silence             = false;
    std::string host_id;
    std::string run_id;
    std::string lineage_id;

    ActId       act_id;
    TrajId      traj_id;
    GroupId     group_id;
    OccRole     role                   = OccRole::IMAGINED;
    MemberRole  member_role            = MemberRole::ENTITY;
    uint8_t     depicted_hint          = 0;
    uint64_t    track_hint             = 0;

    GeometryKey geom_key;
    ProfileId   profile_id;
    uint32_t    model_version          = 0;
    uint32_t    h_version              = 0;
    uint64_t    mod_rev                = 0;
    uint64_t    source_time_ms         = 0;
    bool        source_time_known      = false;
    TimeDomain  time_domain            = TimeDomain::LIFETIME_MS;
    uint64_t    source_id_hash         = 0;
    bool        source_id_hash_known   = false;
    uint64_t    max_public_release_seq = 0;
    uint32_t    branch_local_steps     = 0;

    // Material parents (distinct from context_slots!)
    ActId       primary_parent;
    ActId       extra_parents[V4_EXTRA_PARENTS_MAX];
    uint8_t     extra_parent_count     = 0;
    ActId       contributing_parents[V4_P1_MAX_CANDS];
    float       cand_scores[V4_P1_MAX_CANDS]{};
    bool        has_contributing_parents = false;

    // Context recipe slots (selected inputs, not guaranteed material contributors)
    uint32_t    context_contributors   = 0;
    uint8_t     slot_count             = 0;
    MicroscopeSlotInfo slots[V4_F1_SLOTS];

    // Actual retained trajectory history (oldest -> newest or newest -> oldest; documented as newest_first=true)
    uint8_t     history_count          = 0;
    bool        history_truncated      = false;
    bool        history_newest_first   = true;
    MicroscopeHistoryPoint history[kMaxHistory];

    // Primary latent vector (256D unit sphere)
    bool        has_primary_z          = false;
    float       primary_z[V4_DIM]{};

    // Alternatives / candidates (distinguish committed occurrence vs candidate)
    uint8_t     alt_count              = 0;
    MicroscopeAltCandidate alternatives[kMaxAlts];

    // Exact per-occurrence evidence link (separate from global run metric!)
    MicroscopeEvidenceLink specific_evidence;
    bool        has_run_global_err     = false;
    float       run_global_last_matched_err = -1.0f;

    float       mod_m[V4_M_DIM]{};
    std::string active_law_weights;
    std::string capture_reason;
};

struct MicroscopeAnchorMeta {
    uint32_t    row_id        = 0;
    uint32_t    modality      = 0;
    bool        has_modality  = false;
    std::string text;
    std::string lang;
    std::string category;
    std::string concept_group;
    std::string episode_tag;
};

struct MicroscopeStats {
    uint64_t samples_written    = 0;
    uint64_t samples_dropped    = 0;
    uint64_t dropped_full       = 0;
    uint64_t dropped_contended  = 0;
    uint64_t write_errors       = 0;
    uint64_t partial_records    = 0;
    uint64_t bytes_total        = 0;
    bool     manifest_valid     = false;
    bool     anchors_loaded     = false;
    bool     enabled            = false;
    std::string last_error;
};

class SemanticMicroscope {
public:
    static constexpr size_t   kQueueCap           = 32u;
    static constexpr size_t   kMaxRecordBytes     = 32u * 1024u;
    static constexpr size_t   kDefaultMaxTotalMB  = 32u;
    static constexpr size_t   kMaxRotatedFiles    = 8u;
    static constexpr uint32_t kMaxConsecWriteErr  = 5u;

    SemanticMicroscope() = default;
    ~SemanticMicroscope();

    SemanticMicroscope(const SemanticMicroscope&) = delete;
    SemanticMicroscope& operator=(const SemanticMicroscope&) = delete;

    // Full configuration with rotation cap, namespace epoch, and identity metadata.
    bool configure(const std::string& output_path,
                   uint64_t interval_ms,
                   const std::string& fixture_path,
                   const std::string& manifest_path,
                   const GeometryProfile& geom,
                   uint64_t max_total_bytes = kDefaultMaxTotalMB * 1024ULL * 1024ULL,
                   uint64_t ns_epoch = 1ULL,
                   const std::string& host_id = "",
                   const std::string& run_id = "",
                   const std::string& lineage_id = "");

    // Cleanly stop writer thread (bounded drain).
    void stop();

    void set_enabled(bool on) { runtime_enabled_.store(on, std::memory_order_relaxed); }

    bool enabled() const {
        return configured_enabled_.load(std::memory_order_relaxed) &&
               runtime_enabled_.load(std::memory_order_relaxed);
    }

    bool should_sample(uint64_t lifetime_ms) const;
    bool should_sample_role(OccRole role, uint64_t lifetime_ms) const;

    // Producer-safe non-blocking capture: try-lock queue, drop on full/contended.
    // Returns true if enqueued; false if disabled, throttled, contended, or full.
    bool try_capture(const MicroscopeCaptureV2& capture);
    // Optional EvidenceView overload that populates specific_evidence only when a real link exists.
    bool try_capture(const MicroscopeCaptureV2& capture, const EvidenceView* ev_view);

    // Legacy synchronous wrapper forwarding into try_capture().
    void emit_sample(const MicroscopeSample& sample);

    uint64_t samples_written() const { return samples_written_.load(std::memory_order_relaxed); }
    uint64_t samples_dropped() const {
        return dropped_full_.load(std::memory_order_relaxed) +
               dropped_contended_.load(std::memory_order_relaxed);
    }
    uint64_t dropped_full() const { return dropped_full_.load(std::memory_order_relaxed); }
    uint64_t dropped_contended() const { return dropped_contended_.load(std::memory_order_relaxed); }
    uint64_t write_errors() const { return write_errors_.load(std::memory_order_relaxed); }
    uint64_t partial_records() const { return partial_records_.load(std::memory_order_relaxed); }
    bool manifest_valid() const { return manifest_valid_; }
    bool anchors_loaded() const { return anchors_loaded_; }
    const std::string& last_error() const { return last_error_; }
    const std::string& prompt_profile_hash() const { return prompt_profile_hash_; }
    MicroscopeStats stats() const;

    // Exposed helpers for unit tests
    static std::string escape_json_string(const std::string& in);
    std::string format_record_v2_for_test(const MicroscopeCaptureV2& cap,
                                          uint64_t sample_seq,
                                          bool* out_partial = nullptr) const;

private:
    struct QueuedRecord {
        uint64_t            sample_seq = 0;
        MicroscopeCaptureV2 cap;
    };

    bool load_and_validate_manifest(const std::string& manifest_path,
                                    const std::string& fixture_path);
    void inspect_existing_files_and_seed_seq();
    void start_writer();
    void writer_loop();
    std::string format_top3_anchors_json(const float z[V4_DIM]) const;
    std::string format_record_v2(const MicroscopeCaptureV2& cap,
                                 uint64_t sample_seq,
                                 bool include_history_vecs,
                                 bool include_alt_vecs,
                                 bool include_primary_vec,
                                 const char* status,
                                 const char* reason) const;
    std::string build_bounded_line(const MicroscopeCaptureV2& cap,
                                   uint64_t sample_seq,
                                   bool* out_partial) const;
    void write_line_with_rotation(const std::string& line);
    void rotate_files_locked();
    void refresh_total_bytes_locked();

    std::string              output_path_;
    uint64_t                 interval_ms_     = 0;
    uint64_t                 max_total_bytes_ = kDefaultMaxTotalMB * 1024ULL * 1024ULL;
    uint64_t                 max_file_bytes_  = 8ULL * 1024ULL * 1024ULL;
    size_t                   max_files_       = 4u;
    uint64_t                 ns_epoch_        = 1ULL;
    std::string              host_id_;
    std::string              run_id_;
    std::string              lineage_id_;

    std::atomic<bool>        configured_enabled_{false};
    std::atomic<bool>        runtime_enabled_{true};
    std::atomic<uint64_t>    last_sample_ms_{0};
    std::atomic<uint64_t>    last_obs_sample_ms_{0};
    std::atomic<bool>        has_sampled_any_{false};
    std::atomic<bool>        has_sampled_obs_{false};
    std::atomic<uint64_t>    next_seq_{1ULL};

    std::atomic<uint64_t>    samples_written_{0};
    std::atomic<uint64_t>    dropped_full_{0};
    std::atomic<uint64_t>    dropped_contended_{0};
    std::atomic<uint64_t>    write_errors_{0};
    std::atomic<uint64_t>    partial_records_{0};
    std::atomic<uint64_t>    bytes_total_{0};

    uint64_t                 active_file_bytes_ = 0;
    uint32_t                 consec_write_errs_ = 0;
    uint64_t                 err_backoff_until_ms_ = 0;

    GeometryProfile          geom_;
    GeometryFixture          anchors_;
    std::vector<MicroscopeAnchorMeta> anchor_meta_;
    bool                     anchors_loaded_  = false;
    bool                     manifest_valid_  = false;
    std::string              manifest_model_id_;
    std::string              manifest_snapshot_rev_;
    std::string              manifest_fixture_sha256_;
    std::string              prompt_profile_hash_;
    std::string              last_error_;

    mutable std::mutex       queue_mu_;
    std::condition_variable  queue_cv_;
    std::deque<QueuedRecord> queue_;
    std::atomic<bool>        writer_stop_{false};
    std::thread              writer_thread_;
};

}  // namespace v4
