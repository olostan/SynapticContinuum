#pragma once
// SynapticContinuum V4 — Organ Hub, Single-Winner Wait State Machine & Shadow Commissioning (W9).
// Enforces:
//   - Admission caps: 512 open intents/individual, 8 outstanding/capability.
//   - Single-winner WAITING_FOR_ORGAN transition per (IntentId, cont_gen).
//   - Fork abandonment: abandon_inherited_waits() prevents forked heads from resuming ancestor waits.
//   - Stateful read-only episodic retrieval organ (zero hidden truth access; hint provenance flag).
//   - Quarantined shadow paired-anchor commissioning lane (never mixes foreign vectors live).

#include "dev_world.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace v4 {

constexpr size_t V4_MAX_OPEN_INTENTS        = 512u;
constexpr size_t V4_MAX_OUTSTANDING_PER_CAP = 8u;
constexpr size_t V4_MAX_SHADOW_PAIRS        = 256u;

struct CapabilityDesc {
    uint32_t    cap_id          = 0;
    uint32_t    version         = 1;
    GeometryKey geom_key;
    uint32_t    max_outstanding = V4_MAX_OUTSTANDING_PER_CAP;
    uint64_t    timeout_ms      = 5000;
    uint32_t    effect_class    = 0;  // 0=read_only, 1=expression, 2=sim_action
    bool        enabled         = true;
    char        name[32]        = {0};
};

enum class WaitState : uint8_t {
    REGISTERED = 0,
    RESUMED    = 1,
    EXPIRED    = 2,
    ABANDONED  = 3
};

struct WaitEntry {
    IntentId intent_id;
    TrajId   traj_id;
    ActId    source_act_id;
    uint64_t wait_generation = 0;
    uint32_t cap_id          = 0;
    uint64_t created_ms      = 0;
    uint64_t deadline_ms     = 0;
    WaitState state          = WaitState::REGISTERED;
    uint32_t winning_status  = 0;
    bool     hint_influenced = false;
};

enum class ResolveOutcome : uint8_t {
    RESUMED_EXACT           = 0,
    IGNORED_DUPLICATE       = 1,
    LATE_AS_OBSERVATION     = 2,
    REJECTED_CROSS_BRANCH   = 3,
    REJECTED_FOREIGN_SPACE  = 4,
    REJECTED_NONFINITE      = 5,
    REJECTED_UNKNOWN_INTENT = 6,
    REJECTED_ALREADY_DECIDED = 7
};

struct EpisodicOrganEntry {
    WindowId    window_id;
    GeometryKey geom_key;
    uint64_t    public_release_seq = 0;
    uint64_t    observed_ms        = 0;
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
    size_t   shadow_pairs_stored  = 0;
    bool     shadow_validated     = false;
};

class OrganHub {
public:
    OrganHub();

    bool register_capability(const CapabilityDesc& desc);
    const CapabilityDesc* get_capability(uint32_t cap_id) const;

    // Strictly registers WAITING_FOR_ORGAN wait state BEFORE dispatch.
    // Enforces 512 open intents/individual and 8 outstanding/capability.
    bool register_wait_and_dispatch(const IntentEnvelope& env,
                                    uint32_t cap_id,
                                    uint64_t now_ms,
                                    bool hint_influenced = false,
                                    std::string* err = nullptr);

    // Single-winner response resolution per (IntentId, wait_generation).
    // Late replies (after EXPIRED/ABANDONED) never resume; they return
    // LATE_AS_OBSERVATION and populate out_late_obs as new OBSERVED_REPORT.
    ResolveOutcome resolve_response(const OrganResponse& resp,
                                    uint64_t now_ms,
                                    ObservationPacket* out_late_obs = nullptr,
                                    uint64_t response_dedup_seq = 0);

    size_t expire_due_waits(uint64_t now_ms);

    // On fork: abandon all currently REGISTERED ancestor waits so late replies
    // cannot resume forked heads with inherited authorization.
    size_t abandon_inherited_waits();

    // Stateful read-only episodic retrieval organ (permitted past observed windows only).
    void ingest_public_memory(const EpisodicOrganEntry& entry);
    bool query_episodic_organ(const IntentEnvelope& env,
                              uint64_t max_public_release_seq,
                              uint64_t now_ms,
                              bool weak_hint_applied,
                              OrganResponse& out_resp,
                              bool* out_shared_provenance = nullptr) const;

    // Quarantined shadow paired-anchor commissioning lane (never mixes live!).
    bool record_shadow_pair(const ShadowAnchorPair& pair);
    bool validate_shadow_commissioning(size_t min_pairs = 8u, float min_mean_cos = 0.7f);

    const WaitEntry* find_wait(IntentId id) const;
    size_t open_wait_count() const;
    OrganHubStats stats() const { return stats_; }
    void reset();

private:
    size_t count_open_for_cap(uint32_t cap_id) const;

    std::unordered_map<uint32_t, CapabilityDesc> capabilities_;
    std::vector<WaitEntry>                       waits_;
    std::unordered_set<uint64_t>                 seen_resp_keys_;
    std::vector<EpisodicOrganEntry>              episodic_mem_;
    std::vector<ShadowAnchorPair>                shadow_pairs_;
    bool                                         shadow_validated_ = false;
    OrganHubStats                                stats_;
};

}  // namespace v4
