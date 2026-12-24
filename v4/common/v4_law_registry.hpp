#pragma once
// SynapticContinuum V4 — Law registry for the 13 law families.
// Supports immutable versioned descriptors, compatibility checks, zero-influence shadow,
// gradual routing (0.1 steps), disable/drain/retire, and fallback policy.

#include "v4_records.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace v4 {

inline const char* law_family_name(LawFamily f) {
    switch (f) {
        case LawFamily::CONTEXT:        return "Context";
        case LawFamily::PREDICTION:     return "Prediction";
        case LawFamily::REPRESENTATION: return "Representation";
        case LawFamily::ASSOCIATION:    return "Association";
        case LawFamily::DISPOSITION:    return "Disposition";
        case LawFamily::SELECTION:      return "Selection";
        case LawFamily::CADENCE:        return "Cadence";
        case LawFamily::INDEX:          return "Index";
        case LawFamily::RETENTION:      return "Retention";
        case LawFamily::EVIDENCE:       return "Evidence";
        case LawFamily::LEARNER:        return "Learner";
        case LawFamily::MODULATION:     return "Modulation";
        case LawFamily::ORGAN_ACTION:   return "OrganAction";
        case LawFamily::ALLOCATION:     return "Allocation";
        default:                        return "Unknown";
    }
}

struct LawAuditEntry {
    uint64_t         seq        = 0;
    uint64_t         time_ms    = 0;
    ProfileId        profile_id;
    LawFamily        family     = LawFamily::CONTEXT;
    std::string      action;
    ControlCmdStatus status     = ControlCmdStatus::EFFECTIVE;
    std::string      detail;
};

struct LawEntrySnapshot {
    LawProfileDesc desc;
    uint32_t       active_leases     = 0;
    uint64_t       routed_count      = 0;
    uint64_t       shadow_eval_count = 0;
};

class LawRegistry {
public:
    LawRegistry() {
        for (uint32_t i = 0; i < static_cast<uint32_t>(LawFamily::COUNT); ++i) {
            fallback_idx_[i] = -1;
            active_refs_[i]  = 0;
        }
    }

    // Register an immutable versioned law descriptor. Returns false on duplicate ID or incompatibility.
    bool register_law(const LawProfileDesc& desc, std::string* err = nullptr) {
        if (static_cast<uint32_t>(desc.family) >= static_cast<uint32_t>(LawFamily::COUNT)) {
            if (err) *err = "invalid law family";
            return false;
        }
        if (desc.profile_id.is_zero()) {
            if (err) *err = "zero ProfileId reserved";
            return false;
        }
        if (desc.schema_version != V4_ABI_VERSION) {
            if (err) *err = "incompatible schema_version";
            return false;
        }
        if (desc.routing_prob < 0.0f || desc.routing_prob > 1.0f) {
            if (err) *err = "routing_prob must be in [0, 1]";
            return false;
        }
        for (const auto& existing : entries_) {
            if (existing.desc.profile_id == desc.profile_id) {
                if (err) *err = "duplicate ProfileId (immutable registry forbids aliasing)";
                return false;
            }
        }
        Entry e;
        e.desc = desc;
        e.active_leases = 0;
        entries_.push_back(e);
        push_audit(0u, desc.profile_id, desc.family, "register", ControlCmdStatus::EFFECTIVE, desc.name);
        return true;
    }

    // Install candidate strictly at zero influence (alias for shadow install).
    bool install_at_zero(LawProfileDesc desc, std::string* err = nullptr) {
        return install_shadow(desc, err);
    }

    // Install a candidate strictly at zero influence (shadow mode).
    bool install_shadow(LawProfileDesc desc, std::string* err = nullptr) {
        desc.shadow_only  = 1;
        desc.routing_prob = 0.0f;
        desc.draining     = 0;
        desc.retired      = 0;
        return register_law(desc, err);
    }

    bool set_fallback(LawFamily family, ProfileId id, std::string* err = nullptr) {
        int idx = find_index(id);
        if (idx < 0 || entries_[idx].desc.family != family || entries_[idx].desc.retired) {
            if (err) *err = "fallback profile not found, wrong family, or retired";
            return false;
        }
        fallback_idx_[static_cast<uint32_t>(family)] = idx;
        return true;
    }

    // Step routing probability in 0.1 increments (clamped to [0, 1]).
    bool step_routing(ProfileId id, int delta_tenths, std::string* err = nullptr) {
        int idx = find_index(id);
        if (idx < 0) {
            if (err) *err = "profile not found";
            return false;
        }
        Entry& e = entries_[idx];
        if (e.desc.draining || e.desc.retired) {
            if (err) *err = "cannot raise/step routing on draining or retired law";
            return false;
        }
        float cur_t = std::round(e.desc.routing_prob * 10.0f);
        float next_t = v4_clamp(cur_t + static_cast<float>(delta_tenths), 0.0f, 10.0f);
        e.desc.routing_prob = next_t * 0.1f;
        if (e.desc.routing_prob > 0.0f) e.desc.shadow_only = 0;
        return true;
    }

    // Disable future eligibility and enter drain state.
    bool begin_drain(ProfileId id) {
        int idx = find_index(id);
        if (idx < 0) return false;
        Entry& e = entries_[idx];
        e.desc.routing_prob = 0.0f;
        e.desc.draining     = 1;
        return true;
    }

    // Retire only after draining and zero outstanding leases.
    bool try_retire(ProfileId id, std::string* err = nullptr) {
        int idx = find_index(id);
        if (idx < 0) {
            if (err) *err = "profile not found";
            return false;
        }
        Entry& e = entries_[idx];
        if (!e.desc.draining) {
            if (err) *err = "must drain before retiring";
            return false;
        }
        if (e.active_leases > 0) {
            if (err) *err = "cannot retire while active leases remain";
            return false;
        }
        e.desc.retired = 1;
        return true;
    }

    bool acquire_lease(ProfileId id) {
        int idx = find_index(id);
        if (idx < 0 || entries_[idx].desc.retired) return false;
        ++entries_[idx].active_leases;
        ++active_refs_[static_cast<uint32_t>(entries_[idx].desc.family)];
        return true;
    }

    bool release_lease(ProfileId id) {
        int idx = find_index(id);
        if (idx < 0 || entries_[idx].active_leases == 0) return false;
        --entries_[idx].active_leases;
        --active_refs_[static_cast<uint32_t>(entries_[idx].desc.family)];
        return true;
    }

    const LawProfileDesc* get(ProfileId id) const {
        int idx = find_index(id);
        return idx < 0 ? nullptr : &entries_[idx].desc;
    }

    const LawProfileDesc* get_fallback(LawFamily family) const {
        uint32_t fi = static_cast<uint32_t>(family);
        if (fi >= static_cast<uint32_t>(LawFamily::COUNT)) return nullptr;
        int idx = fallback_idx_[fi];
        return idx < 0 ? nullptr : &entries_[idx].desc;
    }

    bool check_backend_compatible(ProfileId id, uint32_t backend_bit) const {
        const LawProfileDesc* d = get(id);
        if (!d || d->retired) return false;
        return (d->backend_mask & backend_bit) != 0u;
    }

    bool schedule_ramp(ProfileId id, float target_prob, uint64_t now_ms,
                       uint64_t duration_ms, std::string* err = nullptr) {
        int idx = find_index(id);
        if (idx < 0 || entries_[idx].desc.draining || entries_[idx].desc.retired) {
            if (err) *err = "profile missing, draining, or retired";
            return false;
        }
        if (!v4_isfinite(target_prob) || target_prob < 0.0f || target_prob > 1.0f) {
            if (err) *err = "target_prob must be finite in [0, 1]";
            return false;
        }
        auto& d = entries_[idx].desc;
        d.ramp_start_prob  = d.routing_prob;
        d.ramp_target_prob = target_prob;
        d.ramp_start_ms    = now_ms;
        d.ramp_end_ms      = now_ms + duration_ms;
        if (duration_ms == 0u) {
            d.routing_prob = target_prob;
            if (target_prob > 0.0f) d.shadow_only = 0;
        }
        push_audit(now_ms, id, d.family, "schedule_ramp", ControlCmdStatus::EFFECTIVE, "");
        return true;
    }

    bool cancel_ramp(ProfileId id, uint64_t now_ms = 0) {
        int idx = find_index(id);
        if (idx < 0) return false;
        auto& d = entries_[idx].desc;
        d.ramp_start_prob = d.ramp_target_prob = d.routing_prob;
        d.ramp_start_ms = d.ramp_end_ms = 0;
        push_audit(now_ms, id, d.family, "cancel_ramp", ControlCmdStatus::EFFECTIVE, "");
        return true;
    }

    bool pause_law(ProfileId id, uint64_t now_ms = 0) {
        int idx = find_index(id);
        if (idx < 0) return false;
        auto& d = entries_[idx].desc;
        if (!d.paused) {
            d.paused = 1;
            d.paused_at_ms = now_ms;
        }
        push_audit(now_ms, id, d.family, "pause", ControlCmdStatus::EFFECTIVE, "");
        return true;
    }

    bool resume_law(ProfileId id, uint64_t now_ms = 0) {
        int idx = find_index(id);
        if (idx < 0 || entries_[idx].desc.retired) return false;
        auto& d = entries_[idx].desc;
        if (d.paused) {
            if (d.paused_at_ms > 0 && now_ms > d.paused_at_ms && d.ramp_end_ms > d.ramp_start_ms) {
                uint64_t delta = now_ms - d.paused_at_ms;
                d.ramp_start_ms += delta;
                d.ramp_end_ms   += delta;
            }
            d.paused = 0;
            d.paused_at_ms = 0;
        }
        push_audit(now_ms, id, d.family, "resume", ControlCmdStatus::EFFECTIVE, "");
        return true;
    }

    void advance_ramps(uint64_t now_ms, bool complement_incumbent = false) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            auto& d = entries_[i].desc;
            if (d.paused || d.draining || d.retired || d.ramp_end_ms <= d.ramp_start_ms) continue;
            if (now_ms >= d.ramp_end_ms) {
                d.routing_prob = d.ramp_target_prob;
                d.ramp_start_prob = d.ramp_target_prob;
                d.ramp_start_ms = d.ramp_end_ms = 0;
            } else if (now_ms > d.ramp_start_ms) {
                float t = float(now_ms - d.ramp_start_ms) / float(d.ramp_end_ms - d.ramp_start_ms);
                d.routing_prob = v4_clamp(
                    d.ramp_start_prob + (d.ramp_target_prob - d.ramp_start_prob) * t, 0.0f, 1.0f);
            }
            if (d.routing_prob > 0.0f) d.shadow_only = 0;
            if (complement_incumbent) {
                uint32_t fi = static_cast<uint32_t>(d.family);
                if (fi < static_cast<uint32_t>(LawFamily::COUNT)) {
                    int fb = fallback_idx_[fi];
                    if (fb >= 0 && static_cast<size_t>(fb) != i && !entries_[fb].desc.retired) {
                        entries_[fb].desc.routing_prob = v4_clamp(1.0f - d.routing_prob, 0.0f, 1.0f);
                    }
                }
            }
        }
    }

    // AUD-V4-002: Immutable versioned parameter update.
    // Clones LawProfileDesc with a fresh ProfileId, increments version, transfers routing_prob,
    // and retires the old entry (preserving historical provenance lookup).
    bool set_param(ProfileId id, uint32_t param_idx, float value, float lo, float hi,
                   uint64_t now_ms = 0, std::string* err = nullptr,
                   ProfileId* out_new_id = nullptr) {
        int idx = find_index(id);
        if (idx < 0 || param_idx >= 8u || !v4_isfinite(value) || value < lo || value > hi) {
            if (err) *err = "invalid profile, param_idx, or out-of-bounds value";
            return false;
        }
        Entry old_copy = entries_[idx];
        LawProfileDesc cloned = old_copy.desc;
        cloned.params[param_idx] = value;
        cloned.version = old_copy.desc.version + 1u;
        uint64_t next_seq = ++clone_seq_;
        // Ensure uniqueness even if caller chose overlapping seq numbers
        ProfileId new_id{old_copy.desc.profile_id.id.ns_epoch,
                         (old_copy.desc.profile_id.id.local_seq + next_seq * 1000003ULL) | 1ULL};
        while (find_index(new_id) >= 0) {
            new_id.id.local_seq += 1ULL;
        }
        cloned.profile_id = new_id;

        // Retire old entry (preserving it for historical lookup)
        entries_[idx].desc.draining = 1;
        entries_[idx].desc.routing_prob = 0.0f;
        entries_[idx].desc.retired = 1;

        Entry ne;
        ne.desc = cloned;
        ne.active_leases = 0;
        entries_.push_back(ne);
        uint32_t fi = static_cast<uint32_t>(cloned.family);
        if (fi < static_cast<uint32_t>(LawFamily::COUNT) && fallback_idx_[fi] == idx) {
            fallback_idx_[fi] = static_cast<int>(entries_.size() - 1u);
        }
        if (out_new_id) *out_new_id = new_id;
        push_audit(now_ms, new_id, cloned.family, "set_param", ControlCmdStatus::EFFECTIVE, "");
        return true;
    }

    const LawProfileDesc* sample_route(LawFamily family, uint64_t context_tag,
                                       uint64_t now_ms, float u_rand) {
        advance_ramps(now_ms);
        float u = v4_clamp(u_rand, 0.0f, 0.999999f);
        float total_w = 0.0f;
        for (const auto& e : entries_) {
            const auto& d = e.desc;
            if (d.family != family || d.paused || d.draining || d.retired || d.shadow_only) continue;
            if (d.scope_tag != 0u && d.scope_tag != context_tag) continue;
            if (d.routing_prob > 0.0f) total_w += d.routing_prob;
        }
        if (total_w > 0.0f) {
            float pick = u * total_w, acc = 0.0f;
            for (auto& e : entries_) {
                const auto& d = e.desc;
                if (d.family != family || d.paused || d.draining || d.retired || d.shadow_only) continue;
                if (d.scope_tag != 0u && d.scope_tag != context_tag) continue;
                if (d.routing_prob <= 0.0f) continue;
                acc += d.routing_prob;
                if (pick < acc) { ++e.routed_count; return &e.desc; }
            }
        }
        uint32_t fi = static_cast<uint32_t>(family);
        if (fi < static_cast<uint32_t>(LawFamily::COUNT) && fallback_idx_[fi] >= 0) {
            auto& fb = entries_[fallback_idx_[fi]];
            if (!fb.desc.retired) { ++fb.routed_count; return &fb.desc; }
        }
        return nullptr;
    }

    std::vector<LawProfileDesc> get_shadow_candidates(LawFamily family) const {
        std::vector<LawProfileDesc> out;
        for (const auto& e : entries_) {
            const auto& d = e.desc;
            if (d.family == family && !d.retired && !d.draining &&
                (d.shadow_only != 0 || d.routing_prob <= 0.0f)) {
                out.push_back(d);
            }
        }
        return out;
    }

    void record_shadow_eval(ProfileId id) {
        int idx = find_index(id);
        if (idx >= 0) ++entries_[idx].shadow_eval_count;
    }

    const std::vector<LawAuditEntry>& audit_log() const { return audit_log_; }

    std::vector<LawEntrySnapshot> snapshot_all() const {
        std::vector<LawEntrySnapshot> out;
        out.reserve(entries_.size());
        for (const auto& e : entries_) {
            out.push_back(LawEntrySnapshot{e.desc, e.active_leases, e.routed_count, e.shadow_eval_count});
        }
        return out;
    }

    void restore_all(const std::vector<LawEntrySnapshot>& snaps,
                     const std::vector<std::pair<LawFamily, ProfileId>>& fallbacks) {
        entries_.clear();
        for (uint32_t i = 0; i < static_cast<uint32_t>(LawFamily::COUNT); ++i) {
            fallback_idx_[i] = -1;
            active_refs_[i]  = 0;
        }
        for (const auto& s : snaps) {
            Entry e;
            e.desc = s.desc;
            e.active_leases = s.active_leases;
            e.routed_count = s.routed_count;
            e.shadow_eval_count = s.shadow_eval_count;
            entries_.push_back(e);
            uint32_t fi = static_cast<uint32_t>(s.desc.family);
            if (fi < static_cast<uint32_t>(LawFamily::COUNT)) active_refs_[fi] += s.active_leases;
        }
        for (const auto& kv : fallbacks) set_fallback(kv.first, kv.second);
    }

    size_t count() const { return entries_.size(); }

    // Seed default minimal baseline registry (13 families).
    void seed_defaults(uint64_t ns_epoch = 1ULL) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(LawFamily::COUNT); ++i) {
            LawProfileDesc d;
            d.profile_id      = ProfileId{ns_epoch, static_cast<uint64_t>(i + 1)};
            d.family          = static_cast<LawFamily>(i);
            d.impl_id         = 0;
            d.version         = 1;
            d.schema_version  = V4_ABI_VERSION;
            d.backend_mask    = 0x7u;
            d.routing_prob    = 1.0f;
            d.required_family = (i == static_cast<uint32_t>(LawFamily::DISPOSITION) ||
                                 i == static_cast<uint32_t>(LawFamily::INDEX) ||
                                 i == static_cast<uint32_t>(LawFamily::ORGAN_ACTION)) ? 0 : 1;
            std::strncpy(d.name, law_family_name(d.family), sizeof(d.name) - 1);
            if (register_law(d)) {
                set_fallback(d.family, d.profile_id);
            }
        }
    }

private:
    struct Entry {
        LawProfileDesc desc;
        uint32_t       active_leases     = 0;
        uint64_t       routed_count      = 0;
        uint64_t       shadow_eval_count = 0;
    };

    void push_audit(uint64_t time_ms, ProfileId id, LawFamily fam,
                    const char* action, ControlCmdStatus st, const char* detail) {
        LawAuditEntry a;
        a.seq = ++audit_seq_;
        a.time_ms = time_ms;
        a.profile_id = id;
        a.family = fam;
        a.action = action ? action : "";
        a.status = st;
        a.detail = detail ? detail : "";
        if (audit_log_.size() >= 256u) audit_log_.erase(audit_log_.begin());
        audit_log_.push_back(a);
    }

    int find_index(ProfileId id) const {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].desc.profile_id == id) return static_cast<int>(i);
        }
        return -1;
    }

    std::vector<Entry>         entries_;
    std::vector<LawAuditEntry> audit_log_;
    uint64_t                   audit_seq_ = 0;
    uint64_t                   clone_seq_ = 0;
    int                        fallback_idx_[static_cast<uint32_t>(LawFamily::COUNT)];
    uint32_t                   active_refs_[static_cast<uint32_t>(LawFamily::COUNT)];
};

}  // namespace v4
