// SynapticContinuum V4 — Bounded TrajectoryHistoryTable & GroupHistoryIndex implementation.

#include "trajectory_history.hpp"

#include <algorithm>
#include <cstring>

namespace v4 {

namespace {

template <typename T>
void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool deser_pod(const uint8_t* data, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

}  // namespace

void TrajectoryHistoryTable::evict_oldest_locked() {
    while (table_.size() >= kMaxTrajectories && !table_.empty()) {
        auto worst = table_.begin();
        for (auto it = std::next(table_.begin()); it != table_.end(); ++it) {
            if (it->second.last_ms < worst->second.last_ms) worst = it;
        }
        table_.erase(worst);
    }
}

void TrajectoryHistoryTable::register_branch(TrajId traj_id,
                                             TrajId parent_traj_id,
                                             ActId fork_act_id,
                                             const PhysHint& fork_hint,
                                             uint64_t created_ms) {
    if (!traj_id.valid()) return;
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = table_.find(traj_id.id);
    if (it != table_.end()) return;
    evict_oldest_locked();
    TrajBranchRecord rec;
    rec.traj_id = traj_id;
    rec.parent_traj_id = parent_traj_id;
    rec.fork_act_id = fork_act_id;
    rec.fork_hint = fork_hint;
    rec.created_ms = created_ms;
    rec.last_ms = created_ms;
    table_.emplace(traj_id.id, std::move(rec));
}

void TrajectoryHistoryTable::append_step(TrajId traj_id, const TrajStep& step) {
    if (!traj_id.valid()) return;
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = table_.find(traj_id.id);
    if (it == table_.end()) {
        evict_oldest_locked();
        TrajBranchRecord rec;
        rec.traj_id = traj_id;
        rec.created_ms = step.receipt_ms;
        rec.last_ms = step.receipt_ms;
        it = table_.emplace(traj_id.id, std::move(rec)).first;
    }
    TrajBranchRecord& rec = it->second;
    rec.last_ms = std::max(rec.last_ms, step.receipt_ms);
    if (rec.steps.size() >= kMaxStepsPerTraj) {
        rec.steps.erase(rec.steps.begin());
    }
    rec.steps.push_back(step);
}

std::vector<TrajStep> TrajectoryHistoryTable::walk_own(TrajId traj_id, size_t max_k) const {
    std::vector<TrajStep> out;
    if (!traj_id.valid() || max_k == 0) return out;
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = table_.find(traj_id.id);
    if (it == table_.end()) return out;
    const auto& steps = it->second.steps;
    const size_t n = std::min(max_k, steps.size());
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(steps[steps.size() - 1u - i]);
    }
    return out;
}

bool TrajectoryHistoryTable::walk_ancestor(TrajId traj_id,
                                           TrajStep& out_step,
                                           size_t skip_recent) const {
    if (!traj_id.valid()) return false;
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = table_.find(traj_id.id);
    if (it == table_.end()) return false;
    const auto& rec = it->second;
    if (rec.steps.size() > skip_recent) {
        out_step = rec.steps[rec.steps.size() - 1u - skip_recent];
        return true;
    }
    if (rec.parent_traj_id.valid()) {
        auto pit = table_.find(rec.parent_traj_id.id);
        if (pit != table_.end() && !pit->second.steps.empty()) {
            // Find exact fork_act_id if still retained, else oldest step in parent.
            for (auto sit = pit->second.steps.rbegin(); sit != pit->second.steps.rend(); ++sit) {
                if (sit->act_id == rec.fork_act_id) {
                    out_step = *sit;
                    return true;
                }
            }
            out_step = pit->second.steps.front();
            return true;
        }
    }
    return false;
}

bool TrajectoryHistoryTable::has_trajectory(TrajId traj_id) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return table_.find(traj_id.id) != table_.end();
}

size_t TrajectoryHistoryTable::size() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return table_.size();
}

void TrajectoryHistoryTable::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    table_.clear();
}

void TrajectoryHistoryTable::serialize_state(std::vector<uint8_t>& out) const {
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint32_t magic = 0x56345448u;  // "V4TH"
    ser_pod(out, magic);
    const uint32_t n = static_cast<uint32_t>(table_.size());
    ser_pod(out, n);
    for (const auto& kv : table_) {
        const TrajBranchRecord& r = kv.second;
        ser_pod(out, r.traj_id);
        ser_pod(out, r.parent_traj_id);
        ser_pod(out, r.fork_act_id);
        ser_pod(out, r.fork_hint);
        ser_pod(out, r.created_ms);
        ser_pod(out, r.last_ms);
        const uint32_t ns = static_cast<uint32_t>(r.steps.size());
        ser_pod(out, ns);
        for (const auto& s : r.steps) ser_pod(out, s);
    }
}

bool TrajectoryHistoryTable::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < 8) return false;
    size_t off = 0;
    uint32_t magic = 0, n = 0;
    if (!deser_pod(data, len, off, magic) || magic != 0x56345448u) return false;
    if (!deser_pod(data, len, off, n) || n > kMaxTrajectories * 4u) return false;
    std::unordered_map<LogicalId, TrajBranchRecord, IdHash> tmp;
    for (uint32_t i = 0; i < n; ++i) {
        TrajBranchRecord r;
        uint32_t ns = 0;
        if (!deser_pod(data, len, off, r.traj_id) ||
            !deser_pod(data, len, off, r.parent_traj_id) ||
            !deser_pod(data, len, off, r.fork_act_id) ||
            !deser_pod(data, len, off, r.fork_hint) ||
            !deser_pod(data, len, off, r.created_ms) ||
            !deser_pod(data, len, off, r.last_ms) ||
            !deser_pod(data, len, off, ns) || ns > kMaxStepsPerTraj * 2u) {
            return false;
        }
        r.steps.resize(ns);
        for (uint32_t j = 0; j < ns; ++j) {
            if (!deser_pod(data, len, off, r.steps[j])) return false;
        }
        tmp.emplace(r.traj_id.id, std::move(r));
    }
    std::unique_lock<std::shared_mutex> lk(mu_);
    table_ = std::move(tmp);
    return true;
}

// ---------------------------------------------------------------------------
// GroupHistoryIndex
// ---------------------------------------------------------------------------
void GroupHistoryIndex::add_member(GroupId group_id, const GroupMemberEntry& entry) {
    if (!group_id.valid()) return;
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = groups_.find(group_id.id);
    if (it == groups_.end()) {
        while (groups_.size() >= kMaxGroups && !groups_.empty()) {
            auto worst = groups_.begin();
            for (auto wit = std::next(groups_.begin()); wit != groups_.end(); ++wit) {
                if (wit->second.last_time_ms < worst->second.last_time_ms) worst = wit;
            }
            groups_.erase(worst);
        }
        it = groups_.emplace(group_id.id, GroupBucket{}).first;
    }
    GroupBucket& b = it->second;
    b.last_time_ms = std::max(b.last_time_ms, entry.source_time_ms);
    if (b.members.size() >= kMaxMembersPerGrp) {
        b.members.erase(b.members.begin());
    }
    b.members.push_back(entry);
}

std::vector<GroupMemberEntry> GroupHistoryIndex::get_members(GroupId group_id, size_t max_k) const {
    std::vector<GroupMemberEntry> out;
    if (!group_id.valid() || max_k == 0) return out;
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = groups_.find(group_id.id);
    if (it == groups_.end()) return out;
    const auto& ms = it->second.members;
    const size_t n = std::min(max_k, ms.size());
    out.assign(ms.end() - static_cast<ptrdiff_t>(n), ms.end());
    return out;
}

size_t GroupHistoryIndex::size() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return groups_.size();
}

void GroupHistoryIndex::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    groups_.clear();
}

void GroupHistoryIndex::serialize_state(std::vector<uint8_t>& out) const {
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint32_t magic = 0x56344748u;  // "V4GH"
    ser_pod(out, magic);
    const uint32_t n = static_cast<uint32_t>(groups_.size());
    ser_pod(out, n);
    for (const auto& kv : groups_) {
        LogicalId gid = kv.first;
        ser_pod(out, gid);
        ser_pod(out, kv.second.last_time_ms);
        const uint32_t nm = static_cast<uint32_t>(kv.second.members.size());
        ser_pod(out, nm);
        for (const auto& m : kv.second.members) ser_pod(out, m);
    }
}

bool GroupHistoryIndex::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < 8) return false;
    size_t off = 0;
    uint32_t magic = 0, n = 0;
    if (!deser_pod(data, len, off, magic) || magic != 0x56344748u) return false;
    if (!deser_pod(data, len, off, n) || n > kMaxGroups * 4u) return false;
    std::unordered_map<LogicalId, GroupBucket, IdHash> tmp;
    for (uint32_t i = 0; i < n; ++i) {
        LogicalId gid;
        GroupBucket b;
        uint32_t nm = 0;
        if (!deser_pod(data, len, off, gid) ||
            !deser_pod(data, len, off, b.last_time_ms) ||
            !deser_pod(data, len, off, nm) || nm > kMaxMembersPerGrp * 2u) {
            return false;
        }
        b.members.resize(nm);
        for (uint32_t j = 0; j < nm; ++j) {
            if (!deser_pod(data, len, off, b.members[j])) return false;
        }
        tmp.emplace(gid, std::move(b));
    }
    std::unique_lock<std::shared_mutex> lk(mu_);
    groups_ = std::move(tmp);
    return true;
}

}  // namespace v4
