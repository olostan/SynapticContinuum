#pragma once
// SynapticContinuum V4 — Independent Async Organ Hub, Single-Winner Wait State Machine
// & Shadow Commissioning (W9 / Wave B1.3).
// Provides:
//   - Independent async worker thread with bounded outbox/inbox/feedback/expression queues (cap 64).
//   - Admission caps: 512 open intents/individual, 8 outstanding/capability.
//   - Single-winner WAITING_FOR_ORGAN transition per (IntentId, wait_generation) + fork abandonment.
//   - Bounded tombstone ring (cap 4096) replacing unbounded seen_resp_keys_.
//   - Independent EpisodicRetrievalOrgan state (attention_weight, granularity_level, OrganFeedbackHint,
//     fault injection NONE/REFUSE/TIMEOUT/NOISY, simulated async latency, zero hidden truth access).
//   - Quarantined shadow paired-anchor commissioning lane + full binary serialize/deserialize.

#include "dev_world.hpp"
#include "semantic_organ_protocol.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace v4 {

constexpr size_t V4_MAX_OPEN_INTENTS        = 512u;
constexpr size_t V4_MAX_OUTSTANDING_PER_CAP = 8u;
constexpr size_t V4_MAX_SHADOW_PAIRS        = 256u;
constexpr size_t V4_ORGAN_QUEUE_CAP         = 64u;
constexpr size_t V4_ORGAN_TOMBSTONE_CAP     = 4096u;
constexpr size_t V4_EXT_ORGAN_QUEUE_CAP     = 8u;

enum class OrganFaultMode : uint8_t {
    NONE    = 0,
    REFUSE  = 1,
    TIMEOUT = 2,
    NOISY   = 3
};

struct CapabilityDesc {
    uint32_t    cap_id          = 0;
    uint32_t    version         = 1;
    GeometryKey geom_key;
    uint32_t    max_outstanding = V4_MAX_OUTSTANDING_PER_CAP;
    uint64_t    timeout_ms      = 5000;
    uint32_t    effect_class    = 0;
    bool        enabled         = true;
    char        name[32]        = {0};
};

enum class WaitState : uint8_t {
    REGISTERED = 0,
    RESUMED    = 1,
    EXPIRED    = 2,
    ABANDONED  = 3,
    REFUSED    = 4
};

struct WaitEntry {
    IntentId       intent_id;
    TrajId         traj_id;
    ActId          source_act_id;
    uint64_t       wait_generation   = 0;
    uint32_t       cap_id            = 0;
    uint64_t       created_ms        = 0;
    uint64_t       deadline_ms       = 0;
    uint64_t       as_of_release_seq = 0;
    WaitState      state             = WaitState::REGISTERED;
    uint32_t       winning_status    = 0;
    bool           hint_influenced   = false;
    IntentEnvelope env;
};

enum class ResolveOutcome : uint8_t {
    RESUMED_EXACT            = 0,
    IGNORED_DUPLICATE        = 1,
    LATE_AS_OBSERVATION      = 2,
    REJECTED_CROSS_BRANCH    = 3,
    REJECTED_FOREIGN_SPACE   = 4,
    REJECTED_NONFINITE       = 5,
    REJECTED_UNKNOWN_INTENT  = 6,
    REJECTED_ALREADY_DECIDED = 7,
    RESOLVED_REFUSED         = 8,
    RESOLVED_TIMEOUT         = 9,
    VALIDATED_PENDING_COMMIT = 10
};

struct EpisodicOrganEntry {
    WindowId    window_id;
    GeometryKey geom_key;
    uint64_t    public_release_seq = 0;
    uint64_t    observed_ms        = 0;
    float       attention_weight   = 1.0f;
    float       granularity_level  = 1.0f;
    bool        hint_influenced    = false;
    float       z_256[V4_DIM];

    EpisodicOrganEntry() { std::memset(z_256, 0, sizeof(z_256)); }
};

struct ShadowAnchorPair {
    uint64_t src_space_id       = 0;
    uint64_t dst_space_id       = 0;
    uint64_t public_release_seq = 0;
    float    src_vec[V4_DIM];
    float    dst_vec[V4_DIM];

    ShadowAnchorPair() {
        std::memset(src_vec, 0, sizeof(src_vec));
        std::memset(dst_vec, 0, sizeof(dst_vec));
    }
};

struct ExpressionDelivery {
    IntentId intent_id;
    uint64_t delivered_ms = 0;
    bool     got_reply    = false;
};

struct ExtFeedbackAckEvent {
    uint64_t    feedback_id     = 0;
    IntentId    ref_intent_id;
    ActId       ref_act_id;
    uint64_t    wait_generation = 0;
    uint8_t     accepted        = 0;
    uint8_t     dropped         = 0;
    uint64_t    state_revision  = 0;
    std::string reason;
};

struct OrganHubStats {
    size_t   open_waits           = 0;
    uint64_t dispatched           = 0;
    uint64_t admitted_refused     = 0;
    uint64_t resumed_exact        = 0;
    uint64_t expired              = 0;
    uint64_t abandoned            = 0;
    uint64_t late_as_obs          = 0;
    uint64_t duplicates_dropped   = 0;
    uint64_t cross_branch_rejects = 0;
    uint64_t foreign_rejects      = 0;
    uint64_t nonfinite_rejects    = 0;
    uint64_t feedback_applied     = 0;
    uint64_t feedback_rejected    = 0;
    uint64_t queue_drops          = 0;
    uint64_t expressions_delivered = 0;
    uint64_t refused_responses    = 0;
    uint64_t publish_failures     = 0;
    size_t   shadow_pairs_stored  = 0;
    bool     shadow_validated     = false;
    // External semantic organ transport counters (host-only, Worker B #94)
    uint64_t ext_requests_sent    = 0;
    uint64_t ext_queue_drops      = 0;
    uint64_t ext_errors           = 0;
    uint64_t ext_busy             = 0;
    uint64_t ext_feedback_sent    = 0;
    uint64_t ext_feedback_drops   = 0;
    uint64_t ext_feedback_applied = 0;
    uint64_t ext_feedback_refused = 0;
    uint64_t ext_state_revision   = 0;
    uint8_t  ext_available        = 0;
    double   ext_last_latency_ms  = 0.0;
};

class OrganHub {
public:
    OrganHub();
    ~OrganHub();

    OrganHub(const OrganHub&) = delete;
    OrganHub& operator=(const OrganHub&) = delete;

    // Async independent organ worker thread lifecycle
    void start_worker();
    void stop_worker();
    void set_paused(bool paused) { paused_.store(paused, std::memory_order_relaxed); }
    bool is_paused() const { return paused_.load(std::memory_order_relaxed); }
    bool worker_running() const { return worker_running_.load(std::memory_order_relaxed); }

    // Separate external semantic organ transport worker (strictly off OrganHub::mu_)
    bool configure_external_semantic_organ(const std::string& endpoint,
                                           uint32_t cap_id,
                                           uint64_t timeout_ms,
                                           const std::string& lineage_id,
                                           const std::string& profile_fingerprint,
                                           const GeometryKey& geom_key,
                                           std::string* err = nullptr);
    bool external_configured() const { return ext_configured_.load(std::memory_order_relaxed); }
    // Strict separation: allows disabling external semantic queries (e.g. during sensory silence)
    // while keeping internal episodic recall completely enabled.
    void set_external_queries_enabled(bool enabled) { ext_queries_enabled_.store(enabled, std::memory_order_relaxed); }
    bool external_queries_enabled() const { return ext_queries_enabled_.load(std::memory_order_relaxed); }
    uint64_t ext_silence_suppressed() const { return ext_silence_suppressed_.load(std::memory_order_relaxed); }
    uint32_t external_cap_id() const { return ext_cap_id_.load(std::memory_order_relaxed); }
    uint64_t external_timeout_ms() const { return ext_timeout_ms_.load(std::memory_order_relaxed); }
    const std::string& external_profile_fingerprint() const { return ext_profile_fp_; }
    bool probe_external_hello(SemanticHelloResponse& out_hello, std::string* err = nullptr);
    bool try_submit_external_request(const IntentEnvelope& env,
                                     uint32_t cap_id,
                                     uint64_t now_ms,
                                     const std::vector<SemanticContextMember>& context_members,
                                     uint64_t as_of_release_seq,
                                     bool hint_influenced = false,
                                     std::string* err = nullptr);
    size_t drain_external_bundles(size_t max_n, std::vector<SemanticReplyBundle>& out);
    std::string lookup_response_reason(IntentId intent_id, uint64_t wait_generation) const;
    bool try_send_external_feedback(const OrganFeedbackHint& hint, uint64_t wait_generation = 0);
    size_t drain_external_feedback_acks(size_t max_n, std::vector<ExtFeedbackAckEvent>& out);
    void set_simulated_latency_ms(uint32_t ms) { sim_latency_ms_.store(ms, std::memory_order_relaxed); }
    void set_fault_mode(OrganFaultMode mode) { fault_mode_.store(static_cast<uint8_t>(mode), std::memory_order_relaxed); }
    uint64_t organ_state_version() const { return state_version_.load(std::memory_order_relaxed); }
    uint64_t organ_source_id_hash() const { return organ_source_hash_; }

    bool register_capability(const CapabilityDesc& desc);
    const CapabilityDesc* get_capability(uint32_t cap_id) const;

    // Strictly registers WAITING_FOR_ORGAN wait state BEFORE dispatch.
    bool register_wait_and_dispatch(const IntentEnvelope& env,
                                    uint32_t cap_id,
                                    uint64_t now_ms,
                                    bool hint_influenced = false,
                                    std::string* err = nullptr);

    // Async submission & draining via bounded queues (cap 64)
    bool try_submit_request(const IntentEnvelope& env,
                            uint32_t cap_id,
                            uint64_t now_ms,
                            bool hint_influenced = false,
                            std::string* err = nullptr,
                            uint64_t as_of_release_seq = 0);
    size_t drain_responses(size_t max_n, std::vector<OrganResponse>& out);
    bool try_send_feedback(const OrganFeedbackHint& hint);
    bool try_submit_expression(const IntentEnvelope& env, uint64_t now_ms);
    size_t drain_expressions(size_t max_n, std::vector<ExpressionDelivery>& out);

    // Single-winner response resolution per (IntentId, wait_generation)
    ResolveOutcome resolve_response(const OrganResponse& resp,
                                    uint64_t now_ms,
                                    ObservationPacket* out_late_obs = nullptr,
                                    uint64_t response_dedup_seq = 0);

    // Two-phase response validation & commit so wait is NEVER marked RESUMED before
    // the correlated QUERY_RESULT occurrence is committed to SlabStore & TrajectoryHistoryTable.
    ResolveOutcome validate_response_for_commit(const OrganResponse& resp,
                                                uint64_t now_ms,
                                                WaitEntry* out_wait = nullptr,
                                                ObservationPacket* out_late_obs = nullptr,
                                                uint64_t response_dedup_seq = 0);
    bool commit_resumed_wait(IntentId intent_id,
                             uint64_t wait_generation,
                             uint32_t winning_status,
                             uint64_t response_rel_seq,
                             uint64_t response_dedup_seq);
    bool fail_and_release_wait(IntentId intent_id,
                               uint64_t wait_generation,
                               uint64_t response_rel_seq,
                               uint64_t response_dedup_seq,
                               bool terminal_abandon);
    void record_publish_retry_failure();

    size_t expire_due_waits(uint64_t now_ms);
    size_t abandon_inherited_waits();

    // Independent episodic retrieval organ memory
    void seed_independent_memory(const std::vector<EpisodicOrganEntry>& entries);
    void ingest_public_memory(const EpisodicOrganEntry& entry);
    bool query_episodic_organ(const IntentEnvelope& env,
                              uint64_t max_public_release_seq,
                              uint64_t now_ms,
                              bool weak_hint_applied,
                              OrganResponse& out_resp,
                              bool* out_shared_provenance = nullptr) const;

    // Quarantined shadow paired-anchor commissioning lane
    bool record_shadow_pair(const ShadowAnchorPair& pair);
    bool validate_shadow_commissioning(size_t min_pairs = 8u, float min_mean_cos = 0.7f);

    // Binary persistence (waits, tombstones, organ memory, weights, state version)
    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

    const WaitEntry* find_wait(IntentId id) const;
    size_t open_wait_count() const;
    size_t episodic_memory_count() const;
    OrganHubStats stats() const;
    void reset();

private:
    struct QueuedRequest {
        IntentEnvelope env;
        uint32_t       cap_id            = 0;
        uint64_t       now_ms            = 0;
        uint64_t       as_of_release_seq = 0;
        bool           hint_influenced   = false;
    };

    struct ExtQueuedRequest {
        SemanticQueryPacket query;
        uint64_t            timeout_ms = 30000;
    };

    void ext_worker_loop();
    void stop_ext_worker();
    void start_ext_worker_locked();

    size_t count_open_for_cap_locked(uint32_t cap_id) const;
    size_t open_wait_count_locked() const;
    bool   record_tombstone_locked(uint64_t key);
    void   worker_loop();
    void   apply_feedback_locked(const OrganFeedbackHint& hint);
    bool   eval_query_locked(const IntentEnvelope& env,
                             uint64_t max_public_release_seq,
                             uint64_t now_ms,
                             bool weak_hint_applied,
                             OrganResponse& out_resp,
                             bool* out_shared_provenance) const;

    mutable std::mutex                      mu_;
    std::condition_variable                 cv_;
    std::thread                             worker_;
    std::atomic<bool>                       stop_flag_{false};
    std::atomic<bool>                       worker_running_{false};
    std::atomic<bool>                       paused_{false};
    std::atomic<uint32_t>                   sim_latency_ms_{0};
    std::atomic<uint8_t>                    fault_mode_{0};
    std::atomic<uint64_t>                   state_version_{1};
    uint64_t                                organ_source_hash_ = 0;
    uint64_t                                response_seq_      = 0;

    std::unordered_map<uint32_t, CapabilityDesc> capabilities_;
    std::vector<WaitEntry>                       waits_;
    std::deque<uint64_t>                         tombstone_ring_;
    std::unordered_set<uint64_t>                 tombstone_set_;
    std::vector<EpisodicOrganEntry>              episodic_mem_;
    std::vector<ShadowAnchorPair>                shadow_pairs_;
    std::deque<QueuedRequest>                    request_outbox_;
    std::deque<OrganResponse>                    result_inbox_;
    std::deque<OrganFeedbackHint>                feedback_inbox_;
    std::deque<ExpressionDelivery>               expression_inbox_;
    bool                                         shadow_validated_ = false;
    OrganHubStats                                stats_;

    // External semantic organ worker & queues (all socket I/O runs strictly unlocked!)
    mutable std::mutex                           ext_mu_;
    std::condition_variable                      ext_cv_;
    std::thread                                  ext_worker_;
    std::atomic<bool>                            ext_stop_{false};
    std::atomic<bool>                            ext_running_{false};
    std::atomic<bool>                            ext_configured_{false};
    std::atomic<bool>                            ext_queries_enabled_{true};
    std::atomic<uint64_t>                        ext_silence_suppressed_{0};
    std::atomic<uint32_t>                        ext_cap_id_{0};
    std::atomic<uint64_t>                        ext_timeout_ms_{30000};
    LoopbackEndpoint                             ext_endpoint_;
    std::string                                  ext_endpoint_str_;
    std::string                                  ext_lineage_id_;
    std::string                                  ext_profile_fp_;
    GeometryKey                                  ext_geom_key_;
    uint64_t                                     ext_last_state_rev_ = 0;
    struct ExtQueuedFeedback {
        SemanticFeedbackPacket pkt;
        uint64_t               wait_generation = 0;
    };

    std::deque<ExtQueuedRequest>                 ext_request_outbox_;
    std::deque<SemanticReplyBundle>              ext_result_inbox_;
    std::deque<ExtQueuedFeedback>                ext_feedback_outbox_;
    std::deque<ExtFeedbackAckEvent>              ext_feedback_ack_inbox_;
    // Host-side bounded reason cache keyed by (intent_id, wait_generation) — strictly under ext_mu_.
    void record_ext_reason_locked(IntentId intent_id, uint64_t wait_generation, const std::string& reason);
    std::deque<uint64_t>                         ext_reason_ring_;
    std::unordered_map<uint64_t, std::string>    ext_reason_map_;
};

}  // namespace v4
