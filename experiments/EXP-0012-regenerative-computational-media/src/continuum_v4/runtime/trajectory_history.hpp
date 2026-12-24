#pragma once
// SynapticContinuum V4 — Bounded TrajectoryHistoryTable & GroupHistoryIndex (Wave B2).
// Tracks ordered per-trajectory causal steps (with branch ancestry) and simultaneous
// multi-role GroupId members. Zero external deps; binary serialize/deserialize.

#include "../common/v4_records.hpp"
#include "../common/v4_types.hpp"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace v4 {

struct TrajStep {
    ActId      act_id;
    PhysHint   hint;
    GroupId    group_id;
    OccRole    role               = OccRole::OBSERVED_REPORT;
    MemberRole member_role        = MemberRole::ENTITY;
    uint8_t    depicted_hint      = 0;
    uint8_t    pad                = 0;
    uint64_t   source_time_ms     = 0;
    uint64_t   receipt_ms         = 0;
    uint64_t   public_release_seq = 0;
    uint64_t   track_hint         = 0;
    ScopeId    scope_id;
    uint32_t   time_domain_id     = 1u;
    uint8_t    scope_kind         = 0u;  // Explicit ScopeKind provenance (0=UNKNOWN -> fail-closed on cross-traj!)
    uint8_t    pad_td[3]          = {0u, 0u, 0u};
    float      z_256[V4_DIM];

    TrajStep() { std::memset(z_256, 0, sizeof(z_256)); }
};

struct TrajBranchRecord {
    TrajId                traj_id;
    TrajId                parent_traj_id;
    ActId                 fork_act_id;
    PhysHint              fork_hint;
    uint64_t              created_ms = 0;
    uint64_t              last_ms    = 0;
    std::vector<TrajStep> steps;  // oldest -> newest, capped at max_steps_per_traj
};

class TrajectoryHistoryTable {
public:
    static constexpr size_t kMaxTrajectories  = 512u;
    static constexpr size_t kMaxStepsPerTraj  = 32u;

    TrajectoryHistoryTable() = default;

    void register_branch(TrajId traj_id,
                         TrajId parent_traj_id,
                         ActId fork_act_id,
                         const PhysHint& fork_hint,
                         uint64_t created_ms);

    void append_step(TrajId traj_id, const TrajStep& step);

    // Returns up to max_k most recent steps ordered newest -> oldest.
    std::vector<TrajStep> walk_own(TrajId traj_id, size_t max_k = 4u) const;

    // Returns oldest/ancestor step (or parent branch fork step) if available.
    bool walk_ancestor(TrajId traj_id, TrajStep& out_step, size_t skip_recent = 4u) const;

    bool has_trajectory(TrajId traj_id) const;
    size_t size() const;
    void clear();

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    struct IdHash {
        size_t operator()(const LogicalId& id) const noexcept {
            return static_cast<size_t>(hash_logical_id(id));
        }
    };

    void evict_oldest_locked();

    mutable std::shared_mutex mu_;
    std::unordered_map<LogicalId, TrajBranchRecord, IdHash> table_;
};

struct GroupMemberEntry {
    ActId      act_id;
    PhysHint   hint;
    MemberRole member_role        = MemberRole::ENTITY;
    uint8_t    depicted_hint      = 0;
    uint8_t    pad[2]             = {0, 0};
    uint64_t   track_hint         = 0;
    uint64_t   source_time_ms     = 0;
    uint64_t   public_release_seq = 0;
    float      z_256[V4_DIM];

    GroupMemberEntry() { std::memset(z_256, 0, sizeof(z_256)); }
};

class GroupHistoryIndex {
public:
    static constexpr size_t kMaxGroups         = 256u;
    static constexpr size_t kMaxMembersPerGrp  = 8u;

    GroupHistoryIndex() = default;

    void add_member(GroupId group_id, const GroupMemberEntry& entry);
    std::vector<GroupMemberEntry> get_members(GroupId group_id, size_t max_k = 4u) const;
    size_t size() const;
    void clear();

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    struct IdHash {
        size_t operator()(const LogicalId& id) const noexcept {
            return static_cast<size_t>(hash_logical_id(id));
        }
    };
    struct GroupBucket {
        uint64_t                      last_time_ms = 0;
        std::vector<GroupMemberEntry> members;
    };

    mutable std::shared_mutex mu_;
    std::unordered_map<LogicalId, GroupBucket, IdHash> groups_;
};

}  // namespace v4
