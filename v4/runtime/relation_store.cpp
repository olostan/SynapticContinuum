#include "relation_store.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace v4 {

namespace {

constexpr uint32_t kScopeMagic = 0x53435032u;  // "SCP2"
constexpr uint32_t kRelMagic   = 0x52454C32u;  // "REL2"
constexpr uint32_t kRevMagic   = 0x52455632u;  // "REV2"

template <typename T>
void append_pod(std::vector<uint8_t>& out, const T& val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t* data, size_t len, size_t& off, T& out) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

}  // namespace

// ===========================================================================
// ScopeView & ScopeStore
// ===========================================================================
bool ScopeView::lookup(ScopeId id, ScopeRecord& out) const noexcept {
    if (!id.valid()) return false;
    auto it = id_to_idx.find(id.id);
    if (it == id_to_idx.end()) return false;
    out = records[it->second];
    return true;
}

bool ScopeView::is_nested_ancestor(ScopeId ancestor, ScopeId child) const noexcept {
    if (!ancestor.valid() || !child.valid()) return false;
    auto it_a = id_to_idx.find(ancestor.id);
    auto it_c = id_to_idx.find(child.id);
    if (it_a == id_to_idx.end() || it_c == id_to_idx.end()) return false;
    const int32_t target_idx = static_cast<int32_t>(it_a->second);
    int32_t cur = static_cast<int32_t>(it_c->second);
    if (cur == target_idx) return false;

    for (uint32_t hop = 0; hop < V4_SCOPE_MAX_DEPTH; ++hop) {
        if (cur < 0 || static_cast<size_t>(cur) >= parent_idx.size()) return false;
        int32_t next = parent_idx[static_cast<size_t>(cur)];
        if (next < 0) return false;
        if (next == target_idx) return true;
        if (next == cur) return false;  // self-cycle guard
        cur = next;
    }
    return false;
}

ScopeStore::ScopeStore(uint32_t max_scopes)
    : max_scopes_(max_scopes > 0u ? max_scopes : kDefaultCapacity) {}

bool ScopeStore::register_scope(ScopeRecord rec) {
    if (!rec.scope_id.valid()) return false;
    if (rec.parent_scope_id == rec.scope_id) return false;  // self-cycle

    std::lock_guard<std::mutex> lk(mu_);
    // Immutable: ignore duplicate ScopeId
    if (map_.find(rec.scope_id.id) != map_.end()) return false;

    uint64_t wm = max_u64(rec.public_release_seq, rec.max_public_release_seq);
    uint32_t depth = 0u;

    if (rec.parent_scope_id.valid()) {
        // Walk up parent chain to enforce cycle guard, depth limit, and transitive watermark
        LogicalId cur = rec.parent_scope_id.id;
        uint32_t hops = 0u;
        bool found_direct = false;
        while (cur.valid()) {
            if (cur == rec.scope_id.id) return false;  // cycle
            auto pit = map_.find(cur);
            if (pit == map_.end()) break;
            if (!found_direct) {
                found_direct = true;
                depth = pit->second.depth + 1u;
            }
            wm = max_u64(wm, pit->second.max_public_release_seq);
            ++hops;
            if (hops > V4_SCOPE_MAX_DEPTH) return false;
            cur = pit->second.parent_scope_id.id;
        }
        if (!found_direct) {
            depth = 1u;
        }
        if (depth > V4_SCOPE_MAX_DEPTH) return false;
    }

    rec.depth = depth;
    rec.max_public_release_seq = wm;

    map_.emplace(rec.scope_id.id, rec);
    fifo_.push_back(rec.scope_id.id);
    evict_if_needed_locked();

    ++version_seq_;
    max_wm_ = max_u64(max_wm_, wm);
    cached_view_.reset();
    return true;
}

void ScopeStore::evict_if_needed_locked() {
    while (fifo_.size() > max_scopes_) {
        LogicalId old = fifo_.front();
        fifo_.pop_front();
        if (map_.erase(old) > 0) {
            ++evicted_;
        }
    }
}

void ScopeStore::rebuild_view_locked() const {
    auto v = std::make_shared<ScopeView>();
    v->version_seq            = version_seq_;
    v->max_public_release_seq = max_wm_;
    v->records.reserve(map_.size());
    v->id_to_idx.reserve(map_.size());
    for (const auto& lid : fifo_) {
        auto it = map_.find(lid);
        if (it == map_.end()) continue;
        uint32_t idx = static_cast<uint32_t>(v->records.size());
        v->records.push_back(it->second);
        v->id_to_idx.emplace(lid, idx);
    }
    v->parent_idx.resize(v->records.size(), -1);
    for (size_t i = 0; i < v->records.size(); ++i) {
        if (!v->records[i].parent_scope_id.valid()) continue;
        auto pit = v->id_to_idx.find(v->records[i].parent_scope_id.id);
        if (pit != v->id_to_idx.end()) {
            v->parent_idx[i] = static_cast<int32_t>(pit->second);
        }
    }
    cached_view_ = std::move(v);
}

bool ScopeStore::lookup(ScopeId id, ScopeRecord& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(id.id);
    if (it == map_.end()) return false;
    out = it->second;
    return true;
}

bool ScopeStore::is_nested_ancestor(ScopeId ancestor, ScopeId child) const {
    auto v = snapshot();
    return v->is_nested_ancestor(ancestor, child);
}

std::shared_ptr<const ScopeView> ScopeStore::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cached_view_) rebuild_view_locked();
    return cached_view_;
}

uint64_t ScopeStore::version_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return version_seq_;
}

uint64_t ScopeStore::max_public_release_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_wm_;
}

size_t ScopeStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
}

size_t ScopeStore::evicted_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<size_t>(evicted_);
}

void ScopeStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    fifo_.clear();
    map_.clear();
    max_wm_ = 0;
    evicted_ = 0;
    ++version_seq_;
    cached_view_.reset();
}

void ScopeStore::serialize_state(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    append_pod(out, kScopeMagic);
    append_pod(out, version_seq_);
    append_pod(out, max_wm_);
    append_pod(out, max_scopes_);
    uint32_t count = static_cast<uint32_t>(fifo_.size());
    append_pod(out, count);
    for (const auto& lid : fifo_) {
        auto it = map_.find(lid);
        if (it == map_.end()) continue;
        append_pod(out, it->second);
    }
}

bool ScopeStore::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < sizeof(uint32_t) * 2u) return false;
    size_t off = 0;
    uint32_t magic = 0;
    uint64_t ver = 0, wm = 0;
    uint32_t cap = 0, count = 0;
    if (!read_pod(data, len, off, magic) || magic != kScopeMagic) return false;
    if (!read_pod(data, len, off, ver)) return false;
    if (!read_pod(data, len, off, wm)) return false;
    if (!read_pod(data, len, off, cap)) return false;
    if (!read_pod(data, len, off, count)) return false;
    if (off + static_cast<size_t>(count) * sizeof(ScopeRecord) > len) return false;

    std::lock_guard<std::mutex> lk(mu_);
    fifo_.clear();
    map_.clear();
    max_scopes_ = cap > 0u ? cap : kDefaultCapacity;
    for (uint32_t i = 0; i < count; ++i) {
        ScopeRecord rec;
        if (!read_pod(data, len, off, rec)) return false;
        if (!rec.scope_id.valid()) continue;
        if (map_.emplace(rec.scope_id.id, rec).second) {
            fifo_.push_back(rec.scope_id.id);
        }
    }
    version_seq_ = ver;
    max_wm_ = wm;
    cached_view_.reset();
    return true;
}

// ===========================================================================
// RelationView & RelationStore
// ===========================================================================
bool RelationView::find(RelId rel_id, RelationRecord& out) const noexcept {
    if (!rel_id.valid()) return false;
    auto it = by_rel_id.find(rel_id.id);
    if (it == by_rel_id.end()) return false;
    out = records[it->second];
    return true;
}

void RelationView::query_by_participant(const TaggedRef& ref,
                                        std::vector<RelationRecord>& out,
                                        uint32_t max_k) const {
    out.clear();
    if (!ref.valid() || max_k == 0u) return;
    auto it = by_participant_ref.find(ref);
    if (it == by_participant_ref.end()) return;
    const auto& idxs = it->second;
    uint32_t n = 0;
    for (auto rit = idxs.rbegin(); rit != idxs.rend() && n < max_k; ++rit, ++n) {
        out.push_back(records[*rit]);
    }
}

void RelationView::query_meta_relations(RelId target_rel,
                                        std::vector<RelationRecord>& out,
                                        uint32_t max_k) const {
    TaggedRef ref{target_rel.id, RefKind::RELATION, {0}};
    query_by_participant(ref, out, max_k);
}

void RelationView::query_by_scope(ScopeId scope_id,
                                  std::vector<RelationRecord>& out,
                                  uint32_t max_k) const {
    out.clear();
    if (!scope_id.valid() || max_k == 0u) return;
    auto it = by_scope.find(scope_id.id);
    if (it == by_scope.end()) return;
    const auto& idxs = it->second;
    uint32_t n = 0;
    for (auto rit = idxs.rbegin(); rit != idxs.rend() && n < max_k; ++rit, ++n) {
        out.push_back(records[*rit]);
    }
}

void RelationView::query_by_source(uint64_t source_id_hash,
                                   std::vector<RelationRecord>& out,
                                   uint32_t max_k) const {
    out.clear();
    if (max_k == 0u) return;
    auto it = by_source.find(source_id_hash);
    if (it == by_source.end()) return;
    const auto& idxs = it->second;
    uint32_t n = 0;
    for (auto rit = idxs.rbegin(); rit != idxs.rend() && n < max_k; ++rit, ++n) {
        out.push_back(records[*rit]);
    }
}

void RelationView::query_by_anchor(ActId anchor_act_id,
                                   std::vector<RelationRecord>& out,
                                   uint32_t max_k) const {
    out.clear();
    if (!anchor_act_id.valid() || max_k == 0u) return;
    auto it = by_anchor_act.find(anchor_act_id.id);
    if (it == by_anchor_act.end()) return;
    const auto& idxs = it->second;
    uint32_t n = 0;
    for (auto rit = idxs.rbegin(); rit != idxs.rend() && n < max_k; ++rit, ++n) {
        out.push_back(records[*rit]);
    }
}

RelationStore::RelationStore(uint32_t max_relations)
    : max_relations_(max_relations > 0u ? max_relations : kDefaultCapacity) {}

void RelationStore::remove_id_from_vec(std::vector<LogicalId>& vec, LogicalId id) {
    vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
}

void RelationStore::index_record_locked(const RelationRecord& rec) {
    const uint32_t pcnt = rec.participant_count <= V4_REL_PARTICIPANTS_MAX
                              ? rec.participant_count
                              : V4_REL_PARTICIPANTS_MAX;
    for (uint32_t i = 0; i < pcnt; ++i) {
        if (!rec.participants[i].target.valid()) continue;
        auto& vec = by_participant_ref_[rec.participants[i].target];
        if (std::find(vec.begin(), vec.end(), rec.rel_id.id) == vec.end()) {
            vec.push_back(rec.rel_id.id);
        }
    }
    if (rec.scope_id.valid()) {
        by_scope_[rec.scope_id.id].push_back(rec.rel_id.id);
    }
    by_source_[rec.source_id_hash].push_back(rec.rel_id.id);
    if (rec.anchor_act_id.valid()) {
        by_anchor_act_[rec.anchor_act_id.id].push_back(rec.rel_id.id);
    }
}

void RelationStore::unindex_record_locked(const RelationRecord& rec) {
    const uint32_t pcnt = rec.participant_count <= V4_REL_PARTICIPANTS_MAX
                              ? rec.participant_count
                              : V4_REL_PARTICIPANTS_MAX;
    for (uint32_t i = 0; i < pcnt; ++i) {
        if (!rec.participants[i].target.valid()) continue;
        auto it = by_participant_ref_.find(rec.participants[i].target);
        if (it != by_participant_ref_.end()) {
            remove_id_from_vec(it->second, rec.rel_id.id);
            if (it->second.empty()) by_participant_ref_.erase(it);
        }
    }
    if (rec.scope_id.valid()) {
        auto it = by_scope_.find(rec.scope_id.id);
        if (it != by_scope_.end()) {
            remove_id_from_vec(it->second, rec.rel_id.id);
            if (it->second.empty()) by_scope_.erase(it);
        }
    }
    {
        auto it = by_source_.find(rec.source_id_hash);
        if (it != by_source_.end()) {
            remove_id_from_vec(it->second, rec.rel_id.id);
            if (it->second.empty()) by_source_.erase(it);
        }
    }
    if (rec.anchor_act_id.valid()) {
        auto it = by_anchor_act_.find(rec.anchor_act_id.id);
        if (it != by_anchor_act_.end()) {
            remove_id_from_vec(it->second, rec.rel_id.id);
            if (it->second.empty()) by_anchor_act_.erase(it);
        }
    }
}

bool RelationStore::add_relation(RelationRecord rec, const ScopeStore* scopes) {
    if (!rec.rel_id.valid()) return false;
    if (rec.participant_count > V4_REL_PARTICIPANTS_MAX) {
        rec.participant_count = static_cast<uint8_t>(V4_REL_PARTICIPANTS_MAX);
    }

    uint64_t scope_wm = 0;
    if (scopes && rec.scope_id.valid()) {
        ScopeRecord srec;
        if (scopes->lookup(rec.scope_id, srec)) {
            scope_wm = srec.max_public_release_seq;
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (by_rel_id_.find(rec.rel_id.id) != by_rel_id_.end()) return false;

    // Transitive max_public_release_seq across self, scope, and referenced relations
    uint64_t wm = max_u64(rec.public_release_seq, rec.max_public_release_seq);
    wm = max_u64(wm, scope_wm);
    wm = max_u64(wm, rec.rep_time.public_release_seq);
    for (uint32_t i = 0; i < rec.participant_count; ++i) {
        const auto& tref = rec.participants[i].target;
        if (tref.kind == RefKind::RELATION && tref.id.valid()) {
            auto rit = by_rel_id_.find(tref.id);
            if (rit != by_rel_id_.end()) {
                wm = max_u64(wm, rit->second.max_public_release_seq);
            }
        } else if (tref.kind == RefKind::SCOPE && scopes && tref.id.valid()) {
            ScopeRecord srec;
            if (scopes->lookup(ScopeId(tref.id), srec)) {
                wm = max_u64(wm, srec.max_public_release_seq);
            }
        }
    }
    rec.max_public_release_seq = wm;

    by_rel_id_.emplace(rec.rel_id.id, rec);
    fifo_.push_back(rec.rel_id.id);
    index_record_locked(rec);
    evict_if_needed_locked();

    ++version_seq_;
    max_wm_ = max_u64(max_wm_, wm);
    cached_view_.reset();
    return true;
}

void RelationStore::evict_if_needed_locked() {
    while (fifo_.size() > max_relations_) {
        LogicalId old = fifo_.front();
        fifo_.pop_front();
        auto it = by_rel_id_.find(old);
        if (it != by_rel_id_.end()) {
            unindex_record_locked(it->second);
            by_rel_id_.erase(it);
            ++evicted_;
        }
    }
}

void RelationStore::rebuild_view_locked() const {
    auto v = std::make_shared<RelationView>();
    v->version_seq            = version_seq_;
    v->max_public_release_seq = max_wm_;
    v->records.reserve(fifo_.size());
    v->by_rel_id.reserve(fifo_.size());
    for (const auto& lid : fifo_) {
        auto it = by_rel_id_.find(lid);
        if (it == by_rel_id_.end()) continue;
        uint32_t idx = static_cast<uint32_t>(v->records.size());
        const auto& rec = it->second;
        v->records.push_back(rec);
        v->by_rel_id.emplace(lid, idx);
        const uint32_t pcnt = rec.participant_count <= V4_REL_PARTICIPANTS_MAX
                                  ? rec.participant_count
                                  : V4_REL_PARTICIPANTS_MAX;
        for (uint32_t i = 0; i < pcnt; ++i) {
            if (!rec.participants[i].target.valid()) continue;
            auto& vec = v->by_participant_ref[rec.participants[i].target];
            if (vec.empty() || vec.back() != idx) {
                vec.push_back(idx);
            }
        }
        if (rec.scope_id.valid()) v->by_scope[rec.scope_id.id].push_back(idx);
        v->by_source[rec.source_id_hash].push_back(idx);
        if (rec.anchor_act_id.valid()) v->by_anchor_act[rec.anchor_act_id.id].push_back(idx);
    }
    cached_view_ = std::move(v);
}

bool RelationStore::find(RelId rel_id, RelationRecord& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_rel_id_.find(rel_id.id);
    if (it == by_rel_id_.end()) return false;
    out = it->second;
    return true;
}

std::vector<RelationRecord> RelationStore::query_by_participant(const TaggedRef& ref,
                                                                uint32_t max_k) const {
    std::vector<RelationRecord> out;
    snapshot()->query_by_participant(ref, out, max_k);
    return out;
}

std::vector<RelationRecord> RelationStore::query_meta_relations(RelId target_rel,
                                                                uint32_t max_k) const {
    std::vector<RelationRecord> out;
    snapshot()->query_meta_relations(target_rel, out, max_k);
    return out;
}

std::vector<RelationRecord> RelationStore::query_by_scope(ScopeId scope_id,
                                                          uint32_t max_k) const {
    std::vector<RelationRecord> out;
    snapshot()->query_by_scope(scope_id, out, max_k);
    return out;
}

std::vector<RelationRecord> RelationStore::query_by_source(uint64_t source_id_hash,
                                                           uint32_t max_k) const {
    std::vector<RelationRecord> out;
    snapshot()->query_by_source(source_id_hash, out, max_k);
    return out;
}

std::vector<RelationRecord> RelationStore::query_by_anchor(ActId anchor_act_id,
                                                           uint32_t max_k) const {
    std::vector<RelationRecord> out;
    snapshot()->query_by_anchor(anchor_act_id, out, max_k);
    return out;
}

std::shared_ptr<const RelationView> RelationStore::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cached_view_) rebuild_view_locked();
    return cached_view_;
}

uint64_t RelationStore::version_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return version_seq_;
}

uint64_t RelationStore::max_public_release_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_wm_;
}

size_t RelationStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return by_rel_id_.size();
}

size_t RelationStore::evicted_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<size_t>(evicted_);
}

void RelationStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    fifo_.clear();
    by_rel_id_.clear();
    by_participant_ref_.clear();
    by_scope_.clear();
    by_source_.clear();
    by_anchor_act_.clear();
    max_wm_ = 0;
    evicted_ = 0;
    ++version_seq_;
    cached_view_.reset();
}

void RelationStore::serialize_state(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    append_pod(out, kRelMagic);
    append_pod(out, version_seq_);
    append_pod(out, max_wm_);
    append_pod(out, max_relations_);
    uint32_t count = static_cast<uint32_t>(fifo_.size());
    append_pod(out, count);
    for (const auto& lid : fifo_) {
        auto it = by_rel_id_.find(lid);
        if (it == by_rel_id_.end()) continue;
        append_pod(out, it->second);
    }
}

bool RelationStore::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < sizeof(uint32_t) * 2u) return false;
    size_t off = 0;
    uint32_t magic = 0;
    uint64_t ver = 0, wm = 0;
    uint32_t cap = 0, count = 0;
    if (!read_pod(data, len, off, magic) || magic != kRelMagic) return false;
    if (!read_pod(data, len, off, ver)) return false;
    if (!read_pod(data, len, off, wm)) return false;
    if (!read_pod(data, len, off, cap)) return false;
    if (!read_pod(data, len, off, count)) return false;
    if (off + static_cast<size_t>(count) * sizeof(RelationRecord) > len) return false;

    std::lock_guard<std::mutex> lk(mu_);
    fifo_.clear();
    by_rel_id_.clear();
    by_participant_ref_.clear();
    by_scope_.clear();
    by_source_.clear();
    by_anchor_act_.clear();
    max_relations_ = cap > 0u ? cap : kDefaultCapacity;
    for (uint32_t i = 0; i < count; ++i) {
        RelationRecord rec;
        if (!read_pod(data, len, off, rec)) return false;
        if (!rec.rel_id.valid()) continue;
        if (by_rel_id_.emplace(rec.rel_id.id, rec).second) {
            fifo_.push_back(rec.rel_id.id);
            index_record_locked(rec);
        }
    }
    version_seq_ = ver;
    max_wm_ = wm;
    cached_view_.reset();
    return true;
}

// ===========================================================================
// InterpretationView & EpistemicRevisionStore
// ===========================================================================
bool InterpretationView::lookup(const TaggedRef& ref, TargetInterpretation& out) const noexcept {
    if (!ref.valid()) return false;
    auto it = by_target.find(ref);
    if (it == by_target.end()) return false;
    out = it->second;
    return true;
}

EpistemicRevisionStore::EpistemicRevisionStore(uint32_t max_revisions)
    : max_revisions_(max_revisions > 0u ? max_revisions : kDefaultCapacity) {}

void EpistemicRevisionStore::remove_id_from_vec(std::vector<LogicalId>& vec, LogicalId id) {
    vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
}

void EpistemicRevisionStore::recompute_target_locked(const TaggedRef& target_ref) {
    auto tit = by_target_ref_.find(target_ref);
    if (tit == by_target_ref_.end() || tit->second.empty()) {
        interp_by_target_.erase(target_ref);
        return;
    }

    TargetInterpretation interp;
    interp.target_ref = target_ref;
    interp.effective_applicability = 1.0f;

    // Deduplicate by (independent_group_key, kind): keep MAX contribution.
    struct GroupKindKey {
        uint64_t gkey = 0;
        uint8_t  kind = 0;
        bool operator==(const GroupKindKey& o) const noexcept {
            return gkey == o.gkey && kind == o.kind;
        }
    };
    struct GroupKindHash {
        size_t operator()(const GroupKindKey& k) const noexcept {
            return static_cast<size_t>(fnv1a64(&k.gkey, sizeof(k.gkey)) ^ (k.kind * 0x9e3779b97f4a7c15ULL));
        }
    };

    std::unordered_map<GroupKindKey, float, GroupKindHash> max_contrib;
    std::unordered_set<uint64_t> indep_groups;

    for (const auto& rid : tit->second) {
        auto rit = by_rev_id_.find(rid);
        if (rit == by_rev_id_.end()) continue;
        const auto& rev = rit->second;

        ++interp.revision_count;
        interp.latest_rev_id = rev.rev_id;
        interp.latest_rev_seq = max_u64(interp.latest_rev_seq, rev.public_release_seq);
        interp.max_public_release_seq = max_u64(interp.max_public_release_seq, rev.max_public_release_seq);

        if (rev.kind == RevisionKind::REFERENT_UNIFY) interp.has_referent_unify = 1;
        if (rev.kind == RevisionKind::REFERENT_SPLIT) interp.has_referent_split = 1;
        if (rev.kind == RevisionKind::SCOPE_RECLASSIFY) interp.has_scope_reclassify = 1;
        if (rev.kind == RevisionKind::WITHDRAW) interp.withdrawn = 1;

        // Self-echo rule: contributes 0.0 to support_mass / contradict_mass
        if (rev.is_self_echo != 0u) continue;

        float contrib = v4_maxf(0.0f, rev.confidence) * v4_maxf(0.0f, rev.weight);
        if (!v4_isfinite(contrib)) contrib = 0.0f;

        if (rev.kind == RevisionKind::CORROBORATE || rev.kind == RevisionKind::CONTRADICT) {
            uint64_t gkey = rev.independent_group_key ? rev.independent_group_key : rev.source_id_hash;
            if (contrib > 0.0f) indep_groups.insert(gkey);
            GroupKindKey gk{gkey, static_cast<uint8_t>(rev.kind)};
            auto it = max_contrib.find(gk);
            if (it == max_contrib.end() || contrib > it->second) {
                max_contrib[gk] = contrib;
            }
        }
    }

    float support = 0.0f;
    float contradict = 0.0f;
    for (const auto& kv : max_contrib) {
        if (kv.first.kind == static_cast<uint8_t>(RevisionKind::CORROBORATE)) {
            support += kv.second;
        } else if (kv.first.kind == static_cast<uint8_t>(RevisionKind::CONTRADICT)) {
            contradict += kv.second;
        }
    }

    interp.support_mass = support;
    interp.contradict_mass = contradict;
    interp.independent_source_cnt = static_cast<uint32_t>(indep_groups.size());

    float s_norm = support / (1.0f + support);
    float c_norm = contradict / (1.0f + contradict);
    float conflict = (support > 0.0f && contradict > 0.0f)
                         ? (2.0f * v4_minf(s_norm, c_norm) / (s_norm + c_norm + 1e-6f))
                         : 0.0f;
    float split_bonus = interp.has_referent_split ? 0.25f : 0.0f;
    interp.ambiguity_mass = v4_clamp(conflict + split_bonus, 0.0f, 1.0f);

    float base_app = (1.0f + support) / (1.0f + support + contradict);
    if (interp.withdrawn) base_app *= 0.1f;
    interp.effective_applicability = v4_clamp(base_app, 0.0f, 1.0f);

    interp_by_target_[target_ref] = interp;
}

bool EpistemicRevisionStore::append_revision(EpistemicRevision rev) {
    if (!rev.rev_id.valid() || !rev.target_ref.valid()) return false;

    std::lock_guard<std::mutex> lk(mu_);
    if (by_rev_id_.find(rev.rev_id.id) != by_rev_id_.end()) return false;

    rev.max_public_release_seq = max_u64(
        max_u64(rev.public_release_seq, rev.max_public_release_seq),
        rev.rep_time.public_release_seq);

    by_rev_id_.emplace(rev.rev_id.id, rev);
    fifo_.push_back(rev.rev_id.id);
    by_target_ref_[rev.target_ref].push_back(rev.rev_id.id);
    recompute_target_locked(rev.target_ref);
    evict_if_needed_locked();

    ++version_seq_;
    max_wm_ = max_u64(max_wm_, rev.max_public_release_seq);
    cached_view_.reset();
    return true;
}

void EpistemicRevisionStore::evict_if_needed_locked() {
    while (fifo_.size() > max_revisions_) {
        LogicalId old = fifo_.front();
        fifo_.pop_front();
        auto it = by_rev_id_.find(old);
        if (it != by_rev_id_.end()) {
            TaggedRef tref = it->second.target_ref;
            by_rev_id_.erase(it);
            auto tit = by_target_ref_.find(tref);
            if (tit != by_target_ref_.end()) {
                remove_id_from_vec(tit->second, old);
                if (tit->second.empty()) by_target_ref_.erase(tit);
            }
            recompute_target_locked(tref);
            ++evicted_;
        }
    }
}

void EpistemicRevisionStore::rebuild_view_locked() const {
    auto v = std::make_shared<InterpretationView>();
    v->version_seq            = version_seq_;
    v->max_public_release_seq = max_wm_;
    v->by_target              = interp_by_target_;
    cached_view_ = std::move(v);
}

bool EpistemicRevisionStore::lookup(const TaggedRef& ref, TargetInterpretation& out) const {
    auto v = snapshot();
    return v->lookup(ref, out);
}

std::vector<EpistemicRevision> EpistemicRevisionStore::latest_revisions_for(
    const TaggedRef& ref, uint32_t max_k) const {
    std::vector<EpistemicRevision> out;
    if (!ref.valid() || max_k == 0u) return out;
    std::lock_guard<std::mutex> lk(mu_);
    auto tit = by_target_ref_.find(ref);
    if (tit == by_target_ref_.end()) return out;
    const auto& rids = tit->second;
    uint32_t n = 0;
    for (auto rit = rids.rbegin(); rit != rids.rend() && n < max_k; ++rit, ++n) {
        auto it = by_rev_id_.find(*rit);
        if (it != by_rev_id_.end()) out.push_back(it->second);
    }
    return out;
}

std::shared_ptr<const InterpretationView> EpistemicRevisionStore::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cached_view_) rebuild_view_locked();
    return cached_view_;
}

uint64_t EpistemicRevisionStore::version_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return version_seq_;
}

uint64_t EpistemicRevisionStore::max_public_release_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_wm_;
}

size_t EpistemicRevisionStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return by_rev_id_.size();
}

size_t EpistemicRevisionStore::evicted_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<size_t>(evicted_);
}

void EpistemicRevisionStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    fifo_.clear();
    by_rev_id_.clear();
    by_target_ref_.clear();
    interp_by_target_.clear();
    max_wm_ = 0;
    evicted_ = 0;
    ++version_seq_;
    cached_view_.reset();
}

void EpistemicRevisionStore::serialize_state(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    append_pod(out, kRevMagic);
    append_pod(out, version_seq_);
    append_pod(out, max_wm_);
    append_pod(out, max_revisions_);
    uint32_t count = static_cast<uint32_t>(fifo_.size());
    append_pod(out, count);
    for (const auto& lid : fifo_) {
        auto it = by_rev_id_.find(lid);
        if (it == by_rev_id_.end()) continue;
        append_pod(out, it->second);
    }
}

bool EpistemicRevisionStore::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < sizeof(uint32_t) * 2u) return false;
    size_t off = 0;
    uint32_t magic = 0;
    uint64_t ver = 0, wm = 0;
    uint32_t cap = 0, count = 0;
    if (!read_pod(data, len, off, magic) || magic != kRevMagic) return false;
    if (!read_pod(data, len, off, ver)) return false;
    if (!read_pod(data, len, off, wm)) return false;
    if (!read_pod(data, len, off, cap)) return false;
    if (!read_pod(data, len, off, count)) return false;
    if (off + static_cast<size_t>(count) * sizeof(EpistemicRevision) > len) return false;

    std::lock_guard<std::mutex> lk(mu_);
    fifo_.clear();
    by_rev_id_.clear();
    by_target_ref_.clear();
    interp_by_target_.clear();
    max_revisions_ = cap > 0u ? cap : kDefaultCapacity;
    std::unordered_set<TaggedRef, TaggedRefHash> touched;
    for (uint32_t i = 0; i < count; ++i) {
        EpistemicRevision rev;
        if (!read_pod(data, len, off, rev)) return false;
        if (!rev.rev_id.valid() || !rev.target_ref.valid()) continue;
        if (by_rev_id_.emplace(rev.rev_id.id, rev).second) {
            fifo_.push_back(rev.rev_id.id);
            by_target_ref_[rev.target_ref].push_back(rev.rev_id.id);
            touched.insert(rev.target_ref);
        }
    }
    for (const auto& tref : touched) {
        recompute_target_locked(tref);
    }
    version_seq_ = ver;
    max_wm_ = wm;
    cached_view_.reset();
    return true;
}

}  // namespace v4
