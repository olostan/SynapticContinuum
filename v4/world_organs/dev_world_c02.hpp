#pragma once
// SynapticContinuum V4 (Gen-2) — Controlled Campaign 02 Developmental World.
//
// Reads the real v4_world_dev_c02_eg2.bin (256D Matryoshka EG2 vectors) and
// configs/v4_world_dev_c02_items.json (zero hardcoded duplicate tables).
// Emits prefix-only public C02ObservationPacket records carrying ScopeRecord,
// RelationRecord, EpistemicRevision, and TemporalRef.
//
// Hard leak-isolation contract:
//   - Hidden entity IDs, split names, suffix-swap pair labels, and prefix/suffix
//     ground-truth text stay strictly inside C02ScientistTruth (never present in
//     C02ObservationPacket, ScopeRecord, RelationRecord, or EpistemicRevision).
//   - For suffix-swap pairs (arm 0 vs arm 1), the pre-cut public prefix packet
//     is bit-identical across both arms and never touches the opposite arm's data.
//   - During a strict silence window [silence_start_ms, silence_end_ms), step_until()
//     emits 0 packets.

#include "../common/v4_records.hpp"
#include "../common/v4_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace v4 {

enum class C02Split : uint8_t {
    ALL                 = 0,
    TRAIN_DEV           = 1,
    HOLDOUT_RELATION    = 2,
    HOLDOUT_SCOPE       = 3,
    HOLDOUT_TIME        = 4,
    HOLDOUT_SUFFIX_SWAP = 5
};

struct C02WorldConfig {
    uint64_t    seed             = 20261223ULL;
    uint64_t    ns_epoch         = 200ULL;
    uint32_t    num_tracks       = 1u;
    uint32_t    step_interval_ms = 1000u;
    C02Split    split            = C02Split::ALL;
    uint8_t     suffix_swap_arm         = 0u;  // 0 = branch "A", 1 = branch "B"
    bool        strip_metadata          = false;
    uint8_t     flip_source_reliability = 0u;  // 1 = swap source_id_hash reliability in train_dev only
    bool        record_truths           = true;
    GeometryKey geom_key{};
};

// Public-only observation packet emitted to native Continuum.
// Strictly NO split names, NO suffix-swap pair IDs, NO hidden entity IDs, NO strings.
struct C02ObservationPacket {
    ActId             act_id;
    TrajId            traj_id;
    GroupId           group_id;
    GeometryKey       geom_key;
    uint64_t          public_release_seq = 0;
    uint64_t          sim_time_ms        = 0;
    uint64_t          track_hint         = 0;
    uint64_t          source_id_hash     = 0;
    uint32_t          item_idx           = 0;
    OccRole           role               = OccRole::OBSERVED_REPORT;
    MemberRole        member_role        = MemberRole::ENTITY;
    uint8_t           is_silence         = 0;
    uint8_t           is_prefix_packet   = 0;  // 1 for pre-cut shared prefix of a suffix-swap pair
    uint8_t           has_scope          = 0;
    uint8_t           has_relation       = 0;
    uint8_t           has_revision       = 0;
    uint8_t           pad_o              = 0;
    TemporalRef       rep_time;
    ScopeRecord       scope;
    RelationRecord    relation;
    EpistemicRevision revision;
    float             z256[V4_DIM]{};
};

// Scientist-only ground truth — NEVER passed into native ingress, ContextBuilder, or Learner.
struct C02ScientistTruth {
    uint32_t                 item_idx           = 0;
    uint64_t                 public_release_seq = 0;
    uint8_t                  is_prefix_packet   = 0;
    uint8_t                  suffix_swap_arm    = 0;
    std::string              family;
    std::string              subgroup;
    std::string              split;
    std::string              episode_id;
    std::string              suffix_swap_pair_id;
    std::string              pair_branch;
    std::string              prefix_hash;
    std::string              suffix_hash;
    std::vector<std::string> hidden_entity_ids;
};

// Internal parsed item metadata (kept private to DevWorldC02 implementation).
struct C02CatalogItem {
    uint32_t                 id                 = 0;
    std::string              family;
    std::string              subgroup;
    std::string              split;
    std::string              episode_id;
    std::string              rel_role;
    std::string              source_id;
    std::string              independent_group_key;
    std::string              suffix_swap_pair_id;
    std::string              pair_branch;
    std::string              prefix_hash;
    std::string              suffix_hash;
    int32_t                  parent_scope_idx   = -1;
    int32_t                  revision_target_idx = -1;
    int64_t                  signed_rep_time_ms = 0;
    int64_t                  utterance_time_ms  = 0;
    uint32_t                 time_domain_id     = 1u;
    uint8_t                  scope_kind_id      = 0u;
    uint8_t                  assessment_role_id = 0u;
    uint8_t                  rep_time_known     = 1u;
    uint8_t                  utterance_known    = 1u;
    uint8_t                  is_revision        = 0u;
    int32_t                  revision_kind_id   = -1;
    uint8_t                  is_self_echo       = 0u;
    uint8_t                  is_silence         = 0u;
    std::vector<std::string> hidden_entity_ids;
};

class DevWorldC02 {
public:
    DevWorldC02() = default;

    // Load real EG2 fixture binary (uint32 n, uint32 src_dim, float32[n*src_dim], uint32 mod[n])
    // and companion JSON catalog (configs/v4_world_dev_c02_items.json).
    bool load(const std::string& bin_path,
              const std::string& items_json_path,
              const C02WorldConfig& cfg = C02WorldConfig{});

    bool loaded() const { return loaded_; }
    size_t item_count() const { return items_.size(); }
    size_t active_cursor() const { return active_cursor_; }
    size_t active_count() const { return active_indices_.size(); }
    uint64_t public_release_seq() const { return release_seq_; }
    uint64_t saved_sim_ms() const { return last_sim_ms_; }
    C02Split split() const { return cfg_.split; }
    uint8_t suffix_swap_arm() const { return cfg_.suffix_swap_arm; }
    static bool peek_saved_split_arm(const uint8_t* data,
                                     size_t len,
                                     C02Split& out_split,
                                     uint8_t& out_arm);

    // Configure strict silence window [start_ms, end_ms): step_until emits 0 packets inside.
    void set_silence_window(uint64_t start_ms, uint64_t end_ms);
    void clear_silence_window();
    bool in_silence_window(uint64_t now_ms) const;

    // Emit next scheduled observation(s) up to now_ms. Returns packets emitted (0 during silence).
    std::vector<C02ObservationPacket> step_until(uint64_t now_ms);

    // Emit the next single item from the active split (bypassing sim_time gate; useful for tests).
    bool emit_next(C02ObservationPacket& out, uint64_t sim_time_ms);

    // Emit a specific suffix-swap pair in strict prefix -> outcome order for arm 0 ("A") or 1 ("B").
    // prefix_out is guaranteed bit-identical between arm 0 and arm 1.
    bool emit_suffix_swap_pair(const std::string& pair_id,
                               uint8_t arm,
                               uint64_t base_sim_time_ms,
                               C02ObservationPacket& prefix_out,
                               C02ObservationPacket& outcome_out);

    // Access scientist-only truth records (strictly isolated from public packets).
    const std::vector<C02ScientistTruth>& truths() const { return truths_; }
    const C02CatalogItem* item_meta(uint32_t idx) const {
        return (idx < items_.size()) ? &items_[idx] : nullptr;
    }

    // Check whether a string appears in any item's hidden_entity_ids.
    const std::vector<std::string>& all_hidden_entity_ids() const { return all_hidden_ids_; }

    // Deterministic checkpoint serialization (V4C2).
    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

    // Ensure post-restore split transitions advance release_seq_ and next_due_ms_
    // monotonically above restored watermarks and simulation clock.
    void set_release_seq_floor(uint64_t min_seq, uint64_t start_sim_ms);

    // Switch active split/arm schedule cleanly (resets active_cursor_ to 0).
    void select_split_arm(C02Split split, uint8_t arm);

    // Campaign 09: explicit cursor reset for clean full-corpus unseen-world counterfactual forks.
    void reset_cursor() { active_cursor_ = 0; }

private:
    void rebuild_active_schedule();
    C02ObservationPacket build_packet(const C02CatalogItem& it,
                                      uint64_t sim_time_ms,
                                      uint64_t track_idx,
                                      bool prefix_only);
    void derive_prefix_vec(const std::string& prefix_hash, float out[V4_DIM]) const;
    static void write_u32(std::vector<uint8_t>& buf, uint32_t v);
    static void write_u64(std::vector<uint8_t>& buf, uint64_t v);
    static bool read_u32(const uint8_t* d, size_t len, size_t& off, uint32_t& v);
    static bool read_u64(const uint8_t* d, size_t len, size_t& off, uint64_t& v);

    bool                          loaded_ = false;
    C02WorldConfig                cfg_{};
    std::vector<C02CatalogItem>   items_;
    std::vector<float>            emb_256_;  // [n_items * 256] L2-normalized unit sphere
    std::vector<uint32_t>         active_indices_;
    std::vector<std::string>      all_hidden_ids_;
    size_t                        active_cursor_ = 0;
    uint64_t                      release_seq_   = 0;
    uint64_t                      next_id_seq_   = 1;
    uint64_t                      next_due_ms_   = 0;
    uint64_t                      last_sim_ms_   = 0;
    uint64_t                      silence_start_ms_ = 0;
    uint64_t                      silence_end_ms_   = 0;
    bool                          silence_active_   = false;
    std::vector<C02ScientistTruth> truths_;
};

}  // namespace v4
