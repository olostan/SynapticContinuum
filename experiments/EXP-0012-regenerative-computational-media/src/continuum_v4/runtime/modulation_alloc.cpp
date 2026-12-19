// SynapticContinuum V4 — M6 ModulationController & DeficitLaneAllocator implementation.

#include "modulation_alloc.hpp"

#include "../common/v4_math_hd.hpp"

#include <cmath>
#include <cstring>

namespace v4 {

ModulationController::ModulationController(const ModControllerConfig& cfg)
    : cfg_(cfg), rng_state_(cfg.shuffle_seed ? cfg.shuffle_seed : 0xA5A51234ULL) {}

bool ModulationController::update(uint64_t lifetime_ms,
                                  const CognitiveDrives& drives,
                                  uint64_t max_public_release_seq,
                                  bool is_downtime_jump) {
    if (cfg_.mode == ModMode::FIXED) {
        snap_.stale_flags = 0u;
        return false;
    }
    if (!is_downtime_jump && last_update_ms_ > 0 &&
        lifetime_ms < last_update_ms_ + cfg_.min_interval_ms) {
        return false;
    }
    // Never integrate last sample through offline downtime — decay gently toward neutral!
    const float raw_dt = (last_update_ms_ == 0 || lifetime_ms < last_update_ms_)
                             ? static_cast<float>(cfg_.min_interval_ms)
                             : static_cast<float>(lifetime_ms - last_update_ms_);
    const float dt = is_downtime_jump ? v4_minf(raw_dt, 5000.0f) : raw_dt;
    last_update_ms_ = lifetime_ms;

    // Weak sparse seed couplings A*u (coefficients 0.1–0.2 per 01-NATIVE-MODEL.md §6)
    float target[V4_M_DIM];
    if (is_downtime_jump) {
        for (uint32_t i = 0; i < V4_M_DIM; ++i) target[i] = 0.0f;
    } else {
        target[0] = std::tanh(0.15f * drives.activity_rate - 0.10f * drives.overload_rate);
        target[1] = std::tanh(0.20f * drives.mode_dispersion + 0.10f * drives.recall_gain);
        target[2] = std::tanh(0.18f * drives.residual_err + 0.12f * drives.mode_dispersion);
        target[3] = std::tanh(0.15f * drives.residual_err + 0.10f * drives.recall_gain);
        target[4] = std::tanh(0.18f * drives.residual_err - 0.12f * drives.overload_rate);
        target[5] = std::tanh(0.20f * drives.recall_gain + 0.10f * drives.inquiry_rate);
    }

    if (cfg_.mode == ModMode::SHUFFLED) {
        // Deterministic Fisher-Yates permutation control over channels
        for (uint32_t i = V4_M_DIM - 1u; i > 0u; --i) {
            rng_state_ += 0x9E3779B97F4A7C15ULL;
            uint64_t z = rng_state_;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            uint32_t j = static_cast<uint32_t>((z ^ (z >> 31)) % (i + 1u));
            std::swap(target[i], target[j]);
        }
    }

    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        const float tau = v4_maxf(cfg_.tau_ms[i], 1.0f);
        const float alpha = 1.0f - std::exp(-v4_maxf(dt, 1.0f) / tau);
        snap_.m[i] = v4_clamp((1.0f - alpha) * snap_.m[i] + alpha * target[i], -1.0f, 1.0f);
    }
    snap_.rev += 1ULL;
    snap_.lifetime_ms = lifetime_ms;
    if (max_public_release_seq > snap_.max_public_release_seq) {
        snap_.max_public_release_seq = max_public_release_seq;
    }
    snap_.stale_flags = 0u;
    return true;
}

void ModulationController::set_fixed_m(const float m[V4_M_DIM], uint64_t lifetime_ms) {
    cfg_.mode = ModMode::FIXED;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        snap_.m[i] = m ? v4_clamp(m[i], -1.0f, 1.0f) : 0.0f;
    }
    snap_.rev += 1ULL;
    snap_.lifetime_ms = lifetime_ms;
}

void ModulationController::set_mode(ModMode mode) { cfg_.mode = mode; }

void ModulationController::set_snapshot(const ModulationSnapshot& snap) {
    snap_ = snap;
    last_update_ms_ = snap.lifetime_ms;
}

void DeficitLaneAllocator::configure_default_lanes() {
    lanes_.clear();
    // 0: propagation/context (breadth + exploration)
    LaneDesc l0; l0.lane_id = 0; l0.w0 = 1.0f; l0.a[1] = 0.2f; l0.a[2] = 0.2f;
    // 1: learner/consolidation (learning + consolidation)
    LaneDesc l1; l1.lane_id = 1; l1.w0 = 1.0f; l1.a[3] = 0.2f; l1.a[5] = 0.2f;
    // 2: organ/inquiry readiness
    LaneDesc l2; l2.lane_id = 2; l2.w0 = 1.0f; l2.a[4] = 0.2f;
    lanes_.push_back(l0);
    lanes_.push_back(l1);
    lanes_.push_back(l2);
}

size_t DeficitLaneAllocator::add_lane(const LaneDesc& lane) {
    lanes_.push_back(lane);
    return lanes_.size() - 1u;
}

void DeficitLaneAllocator::set_lane_ready(size_t idx, uint32_t ready_count, float demand_hint) {
    if (idx >= lanes_.size()) return;
    lanes_[idx].ready = ready_count;
    lanes_[idx].demand = v4_clamp(demand_hint, 0.5f, 2.0f);
}

float DeficitLaneAllocator::effective_weight(size_t idx, const ModulationSnapshot& mod) const {
    if (idx >= lanes_.size()) return 0.0f;
    const LaneDesc& l = lanes_[idx];
    float dot = 0.0f;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) dot += l.a[i] * mod.m[i];
    dot = v4_clamp(dot, -1.0f, 1.0f);
    const float raw = l.w0 * l.demand * std::exp(dot);
    return v4_clamp(raw, 0.25f * l.w0, 4.0f * l.w0);
}

int DeficitLaneAllocator::pick_next_lane(const ModulationSnapshot& mod, double cost_debit) {
    int best = -1;
    double best_def = -1e30;
    for (size_t i = 0; i < lanes_.size(); ++i) {
        if (lanes_[i].ready == 0) continue;
        lanes_[i].deficit += static_cast<double>(effective_weight(i, mod));
        if (lanes_[i].deficit > best_def) {
            best_def = lanes_[i].deficit;
            best = static_cast<int>(i);
        }
    }
    if (best >= 0) {
        lanes_[static_cast<size_t>(best)].deficit -= cost_debit;
    }
    return best;
}

}  // namespace v4
