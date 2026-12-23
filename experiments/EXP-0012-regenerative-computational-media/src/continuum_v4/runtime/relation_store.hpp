#pragma once
// SynapticContinuum V4 (Gen-2) — ScopeStore, RelationStore, and EpistemicRevisionStore.
// All three stores are thread-safe, bounded (FIFO reclamation), produce immutable
// versioned snapshot views, and support binary serialize_state/deserialize_state
// for V4C2 checkpoints. Hot lookup paths (ScopeView::is_nested_ancestor and
// InterpretationView::lookup) perform ZERO heap allocations.

#include "../common/v4_records.hpp"
#include "../common/v4_types.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace v4 {

struct RelLogicalIdHash {
    size_t operator()(const LogicalId& id) const noexcept {
        return static_cast<size_t>(hash_logical_id(id));
    }
};

struct TaggedRefHash {
    size_t operator()(const TaggedRef& ref) const noexcept {
        return static_cast<size_t>(hash_tagged_ref(ref));
    }
};

// ---------------------------------------------------------------------------
// ScopeStore & immutable ScopeView
// ---------------------------------------------------------------------------
struct ScopeView {
    uint64_t version_seq            = 0;
    uint64_t max_public_release_seq = 0;
    std::vector<ScopeRecord> records;
    std::vector<int32_t>     parent_idx;  // -1 if no parent or parent not retained
    std::unordered_map<LogicalId, uint32_t, RelLogicalIdHash> id_to_idx;

    bool lookup(ScopeId id, ScopeRecord& out) const noexcept;
    // Zero heap allocations; walks at most V4_SCOPE_MAX_DEPTH (8) parent links with cycle guard.
    bool is_nested_ancestor(ScopeId ancestor, ScopeId child) const noexcept;
};

class ScopeStore {
public:
    static constexpr uint32_t kDefaultCapacity = 4096u;

    explicit ScopeStore(uint32_t max_scopes = kDefaultCapacity);

    // Register an immutable ScopeRecord. Computes depth and transitive max_public_release_seq
    // from parent when present. Rejects invalid IDs, self-cycles, ancestor cycles, and depth > 8.
    bool register_scope(ScopeRecord rec);

    bool lookup(ScopeId id, ScopeRecord& out) const;
    bool is_nested_ancestor(ScopeId ancestor, ScopeId child) const;

    std::shared_ptr<const ScopeView> snapshot() const;

    uint64_t version_seq() const;
    uint64_t max_public_release_seq() const;
    size_t   size() const;
    size_t   evicted_count() const;
    void     clear();

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    void evict_if_needed_locked();
    void rebuild_view_locked() const;

    mutable std::mutex                                 mu_;
    uint32_t                                           max_scopes_ = kDefaultCapacity;
    uint64_t                                           version_seq_ = 0;
    uint64_t                                           max_wm_ = 0;
    uint64_t                                           evicted_ = 0;
    std::deque<LogicalId>                              fifo_;
    std::unordered_map<LogicalId, ScopeRecord, RelLogicalIdHash> map_;
    mutable std::shared_ptr<const ScopeView>           cached_view_;
};

// ---------------------------------------------------------------------------
// RelationStore & immutable RelationView
// ---------------------------------------------------------------------------
struct RelationView {
    uint64_t version_seq            = 0;
    uint64_t max_public_release_seq = 0;
    std::vector<RelationRecord> records;
    std::unordered_map<LogicalId, uint32_t, RelLogicalIdHash>              by_rel_id;
    std::unordered_map<TaggedRef, std::vector<uint32_t>, TaggedRefHash> by_participant_ref;
    std::unordered_map<LogicalId, std::vector<uint32_t>, RelLogicalIdHash> by_scope;
    std::unordered_map<uint64_t, std::vector<uint32_t>>                 by_source;
    std::unordered_map<LogicalId, std::vector<uint32_t>, RelLogicalIdHash> by_anchor_act;

    bool find(RelId rel_id, RelationRecord& out) const noexcept;
    void query_by_participant(const TaggedRef& ref,
                              std::vector<RelationRecord>& out,
                              uint32_t max_k = 16u) const;
    void query_meta_relations(RelId target_rel,
                              std::vector<RelationRecord>& out,
                              uint32_t max_k = 16u) const;
    void query_by_scope(ScopeId scope_id,
                        std::vector<RelationRecord>& out,
                        uint32_t max_k = 16u) const;
    void query_by_source(uint64_t source_id_hash,
                         std::vector<RelationRecord>& out,
                         uint32_t max_k = 16u) const;
    void query_by_anchor(ActId anchor_act_id,
                         std::vector<RelationRecord>& out,
                         uint32_t max_k = 16u) const;
};

class RelationStore {
public:
    static constexpr uint32_t kDefaultCapacity = 16384u;

    explicit RelationStore(uint32_t max_relations = kDefaultCapacity);

    // Append an immutable RelationRecord. Computes transitive max_public_release_seq
    // across public_release_seq, anchor/scope (when scopes != nullptr), and nested
    // RefKind::RELATION participants present in the store.
    bool add_relation(RelationRecord rec, const ScopeStore* scopes = nullptr);

    bool find(RelId rel_id, RelationRecord& out) const;
    std::vector<RelationRecord> query_by_participant(const TaggedRef& ref, uint32_t max_k = 16u) const;
    std::vector<RelationRecord> query_meta_relations(RelId target_rel, uint32_t max_k = 16u) const;
    std::vector<RelationRecord> query_by_scope(ScopeId scope_id, uint32_t max_k = 16u) const;
    std::vector<RelationRecord> query_by_source(uint64_t source_id_hash, uint32_t max_k = 16u) const;
    std::vector<RelationRecord> query_by_anchor(ActId anchor_act_id, uint32_t max_k = 16u) const;

    std::shared_ptr<const RelationView> snapshot() const;

    uint64_t version_seq() const;
    uint64_t max_public_release_seq() const;
    size_t   size() const;
    size_t   evicted_count() const;
    void     clear();

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    void evict_if_needed_locked();
    void index_record_locked(const RelationRecord& rec);
    void unindex_record_locked(const RelationRecord& rec);
    void rebuild_view_locked() const;
    static void remove_id_from_vec(std::vector<LogicalId>& vec, LogicalId id);

    mutable std::mutex                                                  mu_;
    uint32_t                                                            max_relations_ = kDefaultCapacity;
    uint64_t                                                            version_seq_ = 0;
    uint64_t                                                            max_wm_ = 0;
    uint64_t                                                            evicted_ = 0;
    std::deque<LogicalId>                                               fifo_;
    std::unordered_map<LogicalId, RelationRecord, RelLogicalIdHash>        by_rel_id_;
    std::unordered_map<TaggedRef, std::vector<LogicalId>, TaggedRefHash> by_participant_ref_;
    std::unordered_map<LogicalId, std::vector<LogicalId>, RelLogicalIdHash> by_scope_;
    std::unordered_map<uint64_t, std::vector<LogicalId>>                by_source_;
    std::unordered_map<LogicalId, std::vector<LogicalId>, RelLogicalIdHash> by_anchor_act_;
    mutable std::shared_ptr<const RelationView>                         cached_view_;
};

// ---------------------------------------------------------------------------
// EpistemicRevisionStore & immutable InterpretationView
// ---------------------------------------------------------------------------
struct InterpretationView {
    uint64_t version_seq            = 0;
    uint64_t max_public_release_seq = 0;
    std::unordered_map<TaggedRef, TargetInterpretation, TaggedRefHash> by_target;

    // Zero heap allocations. Returns false if target_ref has no retained revisions.
    bool lookup(const TaggedRef& ref, TargetInterpretation& out) const noexcept;
};

class EpistemicRevisionStore {
public:
    static constexpr uint32_t kDefaultCapacity = 16384u;

    explicit EpistemicRevisionStore(uint32_t max_revisions = kDefaultCapacity);

    // Append an immutable EpistemicRevision targeting any TaggedRef.
    // Self-echo revisions (is_self_echo == 1) add 0.0 credit.
    // Revisions sharing (target_ref, independent_group_key, kind) keep only the max credit.
    bool append_revision(EpistemicRevision rev);

    bool lookup(const TaggedRef& ref, TargetInterpretation& out) const;
    std::vector<EpistemicRevision> latest_revisions_for(const TaggedRef& ref,
                                                        uint32_t max_k = 16u) const;

    std::shared_ptr<const InterpretationView> snapshot() const;

    uint64_t version_seq() const;
    uint64_t max_public_release_seq() const;
    size_t   size() const;
    size_t   evicted_count() const;
    void     clear();

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    void evict_if_needed_locked();
    void recompute_target_locked(const TaggedRef& target_ref);
    void rebuild_view_locked() const;
    static void remove_id_from_vec(std::vector<LogicalId>& vec, LogicalId id);

    mutable std::mutex                                                  mu_;
    uint32_t                                                            max_revisions_ = kDefaultCapacity;
    uint64_t                                                            version_seq_ = 0;
    uint64_t                                                            max_wm_ = 0;
    uint64_t                                                            evicted_ = 0;
    std::deque<LogicalId>                                               fifo_;
    std::unordered_map<LogicalId, EpistemicRevision, RelLogicalIdHash>     by_rev_id_;
    std::unordered_map<TaggedRef, std::vector<LogicalId>, TaggedRefHash> by_target_ref_;
    std::unordered_map<TaggedRef, TargetInterpretation, TaggedRefHash>  interp_by_target_;
    mutable std::shared_ptr<const InterpretationView>                   cached_view_;
};

}  // namespace v4
