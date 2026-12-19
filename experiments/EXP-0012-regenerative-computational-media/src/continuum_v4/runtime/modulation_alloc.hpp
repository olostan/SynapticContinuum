#pragma once
// SynapticContinuum V4 — M6 ModulationController & DeficitLaneAllocator (S3).
// Separates bounded cognitive drive signals from runtime queue demand.
// Supports NORMAL, FIXED, and SHUFFLED control modes for causal ablations.

#include "../common/v4_records.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace v4 {

enum class ModMode : uint8_t {
    NORMAL   = 0,  // Reciprocal dynamics M' = (1-a)M + a*tanh(A*u)
    FIXED    = 1,  // Held constant at fixed_m (neutral 0 or manual override)
    SHUFFLED = 2   // Shuffled channel permutation control
};

// Bounded cognitive drive inputs (distinct from raw runtime queue pressure!)
struct CognitiveDrives {
    float activity_rate   = 0.0f;  // [0,1] imagined / eligible
    float mode_dispersion = 0.0f;  // [0,1] unresolved compatible alternatives
    float residual_err    = 0.0f;  // [0,1] independent recent predictive residual
    float recall_gain     = 0.0f;  // [0,1] useful A1/A3 recall/consolidation rate
    float inquiry_rate    = 0.0f;  // [0,1] recent inquiry/organ outcome rate
    float overload_rate   = 0.0f;  // [0,1] bounded overload/repetition pressure
};

struct ModControllerConfig {
    ModMode mode         = ModMode::NORMAL;
    float   tau_ms[V4_M_DIM] = {1000.0f, 1000.0f, 1000.0f, 1000.0f, 1000.0f, 1000.0f};
    uint64_t min_interval_ms = 100ULL;
    uint32_t shuffle_seed    = 0xA5A51234u;
};

class ModulationController {
public:
    explicit ModulationController(const ModControllerConfig& cfg = ModControllerConfig{});

    // Update M6 from sampled cognitive drives (never integrates across downtime).
    bool update(uint64_t lifetime_ms,
                const CognitiveDrives& drives,
                uint64_t max_public_release_seq,
                bool is_downtime_jump = false);

    // Explicit manual override (sets mode=FIXED or holds exact snapshot).
    void set_fixed_m(const float m[V4_M_DIM], uint64_t lifetime_ms);
    void set_mode(ModMode mode);
    void set_snapshot(const ModulationSnapshot& snap);

    ModMode mode() const { return cfg_.mode; }
    const ModulationSnapshot& snapshot() const { return snap_; }
    float channel(uint32_t idx) const { return idx < V4_M_DIM ? snap_.m[idx] : 0.0f; }

private:
    ModControllerConfig cfg_;
    ModulationSnapshot  snap_;
    uint64_t            last_update_ms_ = 0;
    uint64_t            rng_state_      = 0x9E3779B97F4A7C15ULL;
};

// Work-conserving deficit lane allocator:
//   w_i = clip(w0_i * d_i * exp(clip(a_i . M, -1, 1)), 0.25*w0_i, 4*w0_i)
struct LaneDesc {
    uint32_t lane_id   = 0;
    float    w0        = 1.0f;              // base weight
    float    a[V4_M_DIM] = {0, 0, 0, 0, 0, 0};  // weak M6 sensitivity (~0.2)
    float    demand    = 1.0f;              // queue occupancy hint in [0.5, 2.0]
    uint32_t ready     = 0;                 // >0 if lane has eligible work
    double   deficit   = 0.0;
};

class DeficitLaneAllocator {
public:
    DeficitLaneAllocator() = default;

    void configure_default_lanes();
    size_t add_lane(const LaneDesc& lane);
    void set_lane_ready(size_t idx, uint32_t ready_count, float demand_hint = 1.0f);

    float effective_weight(size_t idx, const ModulationSnapshot& mod) const;

    // Select next ready lane using work-conserving deficit round-robin.
    // Returns -1 if all lanes have ready == 0 (never manufactures work!).
    int pick_next_lane(const ModulationSnapshot& mod, double cost_debit = 1.0);

    size_t lane_count() const { return lanes_.size(); }
    const LaneDesc& lane(size_t idx) const { return lanes_[idx]; }

private:
    std::vector<LaneDesc> lanes_;
};

}  // namespace v4
