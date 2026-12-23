#pragma once
// SynapticContinuum V4 — Situated Developmental World (W5 / Wave B1.3).
// Emits prefix-only public observations (G0 256D) with monotone public_release_seq,
// grouped simultaneous multi-role observations, occasional independent second source
// (confirm/occlude/contradict-correction), async delayed action effects, persistent
// hidden entity/regime state, and full binary serialize/deserialize.
// Hidden entity IDs, switch states, future frames, and ground-truth targets stay
// strictly isolated inside ScientistTruth (never passed to native ingress or matcher).

#include "../common/v4_geometry.hpp"
#include "../common/v4_records.hpp"
#include "../common/v4_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace v4 {

// Observable action codes for action-conditioned episodes (0 = passive/no-op).
enum class WorldAction : uint32_t {
    NONE           = 0,
    PUSH           = 1,
    LIFT           = 2,
    REMOVE_SUPPORT = 3,
    WAIT           = 4,
    INSPECT        = 5,
    PROTECT        = 6
};

enum class WorldRegime : uint8_t {
    NORMAL_GRAVITY  = 0,
    LOW_GRAVITY     = 1,
    HIGH_FRICTION   = 2,
    REVERSE_GRAVITY = 3
};

// Explicit disjoint dataset split selector (Campaign 01 384-item fixture).
enum class WorldSplit : uint8_t {
    ALL             = 0,
    TRAIN_DEV       = 1,
    HOLDOUT_EPISODE = 2,
    HOLDOUT_COMBO   = 3,
    HOLDOUT_REGIME  = 4,
    HOLDOUT_XLING   = 5
};

// Natural-scale multi-track configuration (e.g. 64 / 256 / 1024+ independent active tracks).
struct TrackConfig {
    uint32_t num_tracks          = 1;
    uint32_t step_interval_ms    = 3000;
    uint32_t horizon_ms          = 1000;
    uint32_t min_delay_ms        = 0;
    uint32_t max_delay_ms        = 400;
    float    alt_source_prob     = 0.35f;
    float    contradiction_prob  = 0.15f;
    float    occlusion_prob      = 0.15f;
    float    multi_instance_prob = 0.50f;
    bool     stagger_start       = true;
    bool     diverse_regimes     = false;
    bool     record_truths       = true;
};

struct TrackRuntimeState;

enum class EpisodeKind : uint8_t {
    SUPPORT_REST            = 0,
    MOTION_ROLL_DROP        = 1,
    SUPPORT_LOSS            = 2,
    OCCLUSION_REAPPEAR      = 3,
    SURFACE_SWITCH_REVERSAL = 4,
    FRAGILE_VS_SOFT         = 5,
    DEPICTED_VS_LIVE        = 6,
    NOVEL_TRANSFER          = 7,
    ACTION_CONDITIONED      = 8,
    STRICT_SILENCE          = 9
};

// Persistent hidden physical entity state (scientist-side; never exposed directly).
struct WorldEntityState {
    uint8_t     supported          = 1;
    uint8_t     rolling            = 0;
    uint8_t     falling            = 0;
    uint8_t     occluded           = 0;
    uint8_t     fragile            = 0;
    uint8_t     low_gravity_regime = 0;
    uint8_t     depicted_mode      = 0;
    uint8_t     episode_kind       = 0;
    int32_t     height_step        = 1;
    uint32_t    pending_action     = 0;
    uint64_t    action_due_sim_ms  = 0;
    uint32_t    last_action_code   = 0;
    uint32_t    episode_step       = 0;
};

struct TrackRuntimeState {
    uint64_t         rng_state       = 0;
    uint64_t         episode_seq     = 0;
    uint64_t         next_due_sim_ms = 0;
    uint8_t          regime          = 0;
    uint8_t          active          = 1;
    uint16_t         pad             = 0;
    WorldEntityState entity;
};

struct PendingWorldAction {
    uint32_t action_code  = 0;
    uint64_t issued_ms    = 0;
    uint64_t due_sim_ms   = 0;
    GroupId  group_id;
    uint64_t track_hint   = 0;
};

struct ScheduledPacket {
    uint64_t due_sim_ms          = 0;
    uint32_t item_idx            = 0;
    uint32_t action_code         = 0;
    GroupId  group_id;
    uint64_t track_hint          = 0;
    uint64_t source_override     = 0;
    uint8_t  member_role         = 0;
    uint8_t  depicted_hint       = 0;
    uint8_t  occluded_flag       = 0;
    uint8_t  is_correction       = 0;
    float    reported_confidence = 1.0f;
    int32_t  truth_idx           = -1;  // index into truths_ to finalize target_release_seq
};

// Public prefix-only observation delivered across the declared world->organ boundary.
// Contains NO hidden entity IDs, NO switch labels, and NO future target vectors.
struct ObservationPacket {
    uint64_t    packet_seq          = 0;
    uint64_t    public_release_seq  = 0;  // monotone per epoch, independent of native work
    uint64_t    world_epoch         = 1;
    uint64_t    source_id_hash      = 0;
    GeometryKey geom_key;

    uint64_t    source_time_ms      = 0;  // SIM_MS
    uint64_t    receipt_lifetime_ms = 0;  // LIFETIME_MS
    TimeDomain  time_domain         = TimeDomain::SIM_MS;
    OccRole     role                = OccRole::OBSERVED_REPORT;

    GroupId     group_id;                 // observable episode/co-origin handle
    uint64_t    track_hint          = 0;  // fallible source-scoped track hint (0 = unknown)
    uint32_t    action_code         = 0;  // observable action context (0 = passive)
    uint8_t     member_role         = 0;  // MemberRole (0 = ENTITY)
    uint8_t     depicted_hint       = 0;  // 0=unknown, 1=live, 2=depicted
    uint8_t     occluded_flag       = 0;  // 1=affirmative occlusion/missing
    uint8_t     is_correction       = 0;  // 1=delayed contradictory/revision observation
    uint8_t     shared_provenance   = 0;  // 1=organ/hint-influenced provenance (not independent external truth)
    float       reported_confidence = 1.0f;

    float       z_256[V4_DIM];
    uint16_t    z_fp16[V4_DIM];

    ObservationPacket() {
        std::memset(z_256, 0, sizeof(z_256));
        std::memset(z_fp16, 0, sizeof(z_fp16));
    }
};

// Isolated scientist-only ground truth record (NEVER exposed to native learner or matcher).
struct ScientistTruth {
    uint64_t    world_epoch           = 1;
    uint64_t    anchor_release_seq    = 0;
    uint64_t    target_release_seq    = 0;
    uint64_t    anchor_time_ms        = 0;
    uint64_t    target_time_ms        = 0;
    uint64_t    horizon_ms            = 1000;
    uint64_t    tolerance_ms          = 100;
    EpisodeKind episode_kind          = EpisodeKind::SUPPORT_REST;
    uint32_t    hidden_entity_id      = 0;
    uint32_t    hidden_switch_state   = 0;
    uint32_t    independent_group_key = 0;
    uint32_t    true_item_idx         = 0;
    uint32_t    distractor_idx[4]     = {0, 0, 0, 0};
    bool        is_occluded           = false;
    float       true_z_256[V4_DIM];
    float       distractor_z_256[4][V4_DIM];

    ScientistTruth() {
        std::memset(true_z_256, 0, sizeof(true_z_256));
        std::memset(distractor_z_256, 0, sizeof(distractor_z_256));
    }
};

struct WorldScoreResult {
    float cosine_error         = 1.0f;
    float l2_error             = 2.0f;
    float best_distractor_dot  = -1.0f;
    float margin_vs_distractor = -2.0f;
    bool  forced_choice_hit    = false;
    bool  assessable           = false;
};

class DevWorld {
public:
    DevWorld();

    bool load_fixture(const std::string& fixture_path,
                      const GeometryProfile& profile,
                      std::string* err = nullptr);

    void reset(uint64_t seed,
               uint64_t world_epoch = 1,
               uint64_t silence_start_ms = 0,
               uint64_t silence_end_ms = 0);

    // Advance simulated clock; emits prefix-only public simultaneous observation groups
    // and due async action effects. During [silence_start_ms, silence_end_ms), emits 0 packets.
    void advance_to(uint64_t sim_ms,
                    uint64_t lifetime_ms,
                    std::vector<ObservationPacket>& out_packets);

    // Inject a specific curriculum episode starting at sim_ms.
    // Returns observable GroupId for this episode stream.
    GroupId inject_episode(EpisodeKind kind,
                           uint64_t sim_ms,
                           uint64_t lifetime_ms,
                           std::vector<ObservationPacket>& out_packets,
                           uint32_t horizon_ms = 1000,
                           bool switch_branch_b = false);

    // Legacy immediate action transition (kept for unit tests).
    GroupId apply_action(WorldAction action,
                         uint64_t sim_ms,
                         uint64_t lifetime_ms,
                         std::vector<ObservationPacket>& out_packets);

    // Schedule an asynchronous action whose real state transition and ACTION_EFFECT
    // observation emit on a subsequent advance_to() at issued_sim_ms + delay_ms.
    void enqueue_action(WorldAction action,
                        uint64_t issued_sim_ms,
                        uint64_t delay_ms = 500);

    void set_regime(WorldRegime regime);
    WorldRegime regime() const { return regime_; }
    void set_holdout_split(bool holdout) {
        holdout_split_ = holdout;
        split_ = holdout ? WorldSplit::HOLDOUT_EPISODE : WorldSplit::ALL;
    }
    bool holdout_split() const { return holdout_split_; }
    void set_split(WorldSplit split) {
        split_ = split;
        holdout_split_ = (split != WorldSplit::ALL && split != WorldSplit::TRAIN_DEV);
    }
    WorldSplit split() const { return split_; }
    struct WorldTransitionResult {
        WorldSplit prev_split = WorldSplit::ALL;
        WorldSplit effective_split = WorldSplit::ALL;
        uint32_t   prev_tracks = 1u;
        uint32_t   effective_tracks = 1u;
        uint32_t   drained_pending_packets = 0u;
        uint32_t   drained_pending_actions = 0u;
        uint64_t   release_watermark = 0ULL;
        bool       applied = false;
    };
    WorldTransitionResult apply_prospective_transition(WorldSplit new_split,
                                                       uint32_t new_n_tracks,
                                                       bool diverse_regimes);
    WorldSplit effective_split() const { return split_; }
    uint32_t effective_num_tracks() const { return multi_track_enabled_ ? static_cast<uint32_t>(tracks_.size()) : 1u; }
    static const char* split_name(WorldSplit s);
    const WorldEntityState& entity_state() const { return entity_; }

    // Configure naturally scaled independent concurrent active tracks (Campaign 01).
    void configure_multi_track(const TrackConfig& cfg);
    void disable_multi_track();
    void set_track_regime(uint32_t track_idx, WorldRegime regime);
    uint32_t track_count() const { return multi_track_enabled_ ? static_cast<uint32_t>(tracks_.size()) : 1u; }
    bool multi_track_enabled() const { return multi_track_enabled_; }
    const TrackConfig& track_config() const { return track_cfg_; }
    bool is_c01_384() const { return is_c01_384_; }

    // Emit a raw synthetic/unit-test observation packet with monotone release_seq.
    ObservationPacket emit_custom_packet(const float z_256[V4_DIM],
                                         uint64_t sim_ms,
                                         uint64_t lifetime_ms,
                                         GroupId group_id,
                                         uint64_t track_hint = 0,
                                         uint8_t occluded = 0,
                                         uint64_t source_id_hash = 0,
                                         uint8_t member_role = 0,
                                         uint8_t is_correction = 0);

    // Binary persistence of full world state & monotone release sequence.
    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

    // Clone world state with a new RNG seed for identical-prefix / swapped-future tests.
    DevWorld clone_for_swapped_future(uint64_t new_seed) const;

    // Isolated scientist-only accessors (NEVER wire into native ingress).
    const std::vector<ScientistTruth>& scientist_truths() const { return truths_; }
    WorldScoreResult scientist_score_prediction(const float pred_z[V4_DIM],
                                                const ScientistTruth& truth) const;

    uint64_t current_public_release_seq() const { return release_seq_; }
    uint64_t current_sim_ms() const { return sim_ms_; }
    uint64_t world_epoch() const { return world_epoch_; }
    uint64_t episode_count() const { return episode_seq_; }
    uint64_t silence_packets_emitted() const { return silence_emitted_; }
    uint64_t alt_sensor_hash() const { return alt_source_hash_; }
    uint32_t item_count() const { return fixture_.n_items; }
    bool     is_loaded() const { return loaded_; }
    const GeometryKey& geom_key() const { return profile_.key; }

    // Fetch L2-normalized vector from loaded fixture (wraps safely for 48-item fallback).
    const float* item_vector(uint32_t idx) const;

    bool in_silence_window(uint64_t sim_ms) const {
        return silence_end_ms_ > silence_start_ms_ &&
               sim_ms >= silence_start_ms_ && sim_ms < silence_end_ms_;
    }

private:
    uint64_t next_rand();
    uint64_t next_rand_state(uint64_t& state);
    uint32_t pick_in_range(uint32_t lo, uint32_t hi_inclusive);
    uint32_t pick_in_range_with(uint64_t& state, uint32_t lo, uint32_t hi_inclusive) const;
    uint32_t pick_c01_item(uint64_t& state, const char* role_tag, WorldRegime reg, uint8_t variant = 0) const;
    uint32_t pick_distractor(uint32_t exclude_a, uint32_t exclude_b);
    uint32_t pick_distractor_with(uint64_t& state, uint32_t exclude_a, uint32_t exclude_b) const;
    void advance_multi_track(uint64_t sim_ms,
                             uint64_t lifetime_ms,
                             std::vector<ObservationPacket>& out_packets);
    void emit_track_episode(uint32_t track_idx,
                            uint64_t sim_ms,
                            uint64_t lifetime_ms,
                            std::vector<ObservationPacket>& pending_emit);
    ObservationPacket make_packet(uint32_t item_idx,
                                  uint64_t sim_ms,
                                  uint64_t lifetime_ms,
                                  GroupId group_id,
                                  uint64_t track_hint,
                                  uint32_t action_code,
                                  uint8_t depicted_hint,
                                  uint8_t occluded_flag,
                                  float confidence,
                                  uint8_t member_role = 0,
                                  uint64_t source_override = 0,
                                  uint8_t is_correction = 0);
    void apply_entity_transition(WorldAction action);
    void emit_due_actions(uint64_t sim_ms,
                          uint64_t lifetime_ms,
                          std::vector<ObservationPacket>& out_packets);
    void emit_due_scheduled(uint64_t sim_ms,
                            uint64_t lifetime_ms,
                            std::vector<ObservationPacket>& out_packets);
    void record_truth(uint64_t anchor_rel,
                      uint64_t target_rel,
                      uint64_t anchor_t,
                      uint64_t target_t,
                      uint64_t horizon_ms,
                      EpisodeKind kind,
                      uint32_t entity_id,
                      uint32_t switch_state,
                      uint32_t indep_group,
                      uint32_t true_idx,
                      bool occluded);

    GeometryProfile            profile_;
    GeometryFixture            fixture_;
    bool                       loaded_ = false;
    bool                       is_world_eg2_128_ = false;
    bool                       is_c01_384_ = false;

    uint64_t                   rng_state_ = 0x517CC1B727220A95ULL;
    uint64_t                   world_epoch_ = 1;
    uint64_t                   release_seq_ = 0;
    uint64_t                   packet_seq_ = 0;
    uint64_t                   episode_seq_ = 0;
    uint64_t                   sim_ms_ = 0;
    uint64_t                   next_scheduled_sim_ms_ = 0;
    uint64_t                   silence_start_ms_ = 0;
    uint64_t                   silence_end_ms_ = 0;
    uint64_t                   silence_emitted_ = 0;
    uint64_t                   default_source_hash_ = 0;
    uint64_t                   alt_source_hash_ = 0;

    WorldRegime                regime_ = WorldRegime::NORMAL_GRAVITY;
    WorldSplit                 split_  = WorldSplit::ALL;
    bool                       holdout_split_ = false;
    bool                       multi_track_enabled_ = false;
    TrackConfig                track_cfg_;
    std::vector<TrackRuntimeState> tracks_;
    WorldEntityState                entity_;
    std::vector<PendingWorldAction> pending_actions_;
    std::vector<ScheduledPacket>    scheduled_packets_;
    std::vector<ScientistTruth>     truths_;
};

}  // namespace v4
