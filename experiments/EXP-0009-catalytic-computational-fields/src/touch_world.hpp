#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "rng.h"

namespace c3f {

enum TouchWorldMode : uint32_t {
    TW_NORMAL = 0,
    TW_YOKED_OUTCOME = 1,          // same ch0/ch1 stream, shuffled/yoked ch2/ch3 independent of motor
    TW_DISCONNECTED_ACTUATOR = 2,  // motor output ignored (always stay)
    TW_DISCONNECTED_SENSOR = 3     // zero receptor injection
};

enum TouchTrialPhase : uint32_t {
    TW_PHASE_ITI = 0,
    TW_PHASE_CUE_LEAD = 1,
    TW_PHASE_CONTACT = 2,
    TW_PHASE_CONSEQUENCE = 3
};

enum TouchTrialType : int32_t {
    TW_TRIAL_HARMLESS = 0,
    TW_TRIAL_HARMFUL = 1,
    TW_TRIAL_CATCH_CUE_ONLY = 2
};

// Trivially serializable POD world state for 100% bit-exact checkpointing
struct TouchWorldState {
    uint64_t world_seed = 2026;
    uint64_t tick = 0;
    uint32_t trial_idx = 0;
    uint32_t phase = TW_PHASE_ITI;
    uint32_t phase_rem = 6;
    int32_t trial_type = TW_TRIAL_HARMLESS;
    int32_t cue_sign = 0;          // +1 harmful cue, -1 harmless cue (swapped if counterfactual_reversal)
    uint32_t counterfactual_reversal = 0;
    uint32_t last_withdrew = 0;
    uint32_t last_damaged = 0;
    uint32_t last_safe_gain = 0;
    uint32_t pad0 = 0;

    // Observable performance counters
    uint64_t trials_harmless = 0;
    uint64_t trials_harmful = 0;
    uint64_t trials_catch = 0;
    uint64_t withdraw_on_harmful = 0;   // true positive (hit)
    uint64_t withdraw_on_harmless = 0;  // unnecessary withdrawal (false alarm, opportunity cost)
    uint64_t withdraw_on_catch = 0;     // hair-trigger withdrawal on cue-only catch trial
    uint64_t damage_events = 0;         // failed to withdraw on harmful contact
    uint64_t safe_harvest_events = 0;   // stayed on harmless contact
    double total_damage_cost = 0.0;     // 4.0 per damage event
    double total_opp_cost = 0.0;        // 1.0 per unnecessary withdrawal
    double total_safe_gain = 0.0;       // 1.0 per safe harvest
};

constexpr float kMotorWithdrawThreshold = 0.25f;
constexpr double kWorldDamageCost = 4.0;
constexpr double kWorldOppCost = 1.0;
constexpr double kWorldSafeGain = 1.0;

inline double touch_world_net_score(const TouchWorldState& ws) {
    return ws.total_safe_gain - ws.total_damage_cost - ws.total_opp_cost;
}

inline void touch_world_init(TouchWorldState& ws, uint64_t seed, bool reversal = false) {
    std::memset(&ws, 0, sizeof(ws));
    ws.world_seed = seed;
    ws.counterfactual_reversal = reversal ? 1u : 0u;
    ws.phase = TW_PHASE_ITI;
    auto o = philox_domain(seed, 0, 0, 0, PURPOSE_INIT, 700);
    ws.phase_rem = 8u + (o.v[0] % 13u); // jittered ITI in [8, 20]
}

// Step deterministic Touch/Withdrawal world by 1 world tick.
// Outputs 4-channel receptor signal: [contact, precursor_cue, delayed_damage, resource_gain].
inline void touch_world_step(TouchWorldState& ws, float motor_a4_mean, TouchWorldMode mode, float out_receptors[4]) {
    out_receptors[0] = 0.0f;
    out_receptors[1] = 0.0f;
    out_receptors[2] = 0.0f;
    out_receptors[3] = 0.0f;

    bool withdrew = (mode == TW_DISCONNECTED_ACTUATOR) ? false : (motor_a4_mean > kMotorWithdrawThreshold);

    if (ws.phase == TW_PHASE_ITI) {
        if (ws.phase_rem > 1) {
            ws.phase_rem--;
        } else {
            // Start new trial: balanced 45% harmless, 45% harmful, 10% cue-only catch
            auto o = philox_domain(ws.world_seed, ws.tick, ws.trial_idx, 1, PURPOSE_INIT, 701);
            uint32_t r100 = o.v[0] % 100u;
            if (r100 < 45u) ws.trial_type = TW_TRIAL_HARMLESS;
            else if (r100 < 90u) ws.trial_type = TW_TRIAL_HARMFUL;
            else ws.trial_type = TW_TRIAL_CATCH_CUE_ONLY;

            int32_t base_cue = (ws.trial_type == TW_TRIAL_HARMLESS) ? -1 : +1;
            ws.cue_sign = ws.counterfactual_reversal ? -base_cue : base_cue;
            ws.phase = TW_PHASE_CUE_LEAD;
            ws.phase_rem = 2u + (o.v[1] % 3u); // jittered T_cue in [2, 4] ticks (no clock shortcut!)
            ws.last_withdrew = 0;
            ws.last_damaged = 0;
            ws.last_safe_gain = 0;
            out_receptors[1] = static_cast<float>(ws.cue_sign);
        }
    } else if (ws.phase == TW_PHASE_CUE_LEAD) {
        out_receptors[1] = static_cast<float>(ws.cue_sign);
        if (ws.phase_rem > 1) {
            ws.phase_rem--;
        } else {
            ws.phase = TW_PHASE_CONTACT;
            ws.phase_rem = 1;
        }
    } else if (ws.phase == TW_PHASE_CONTACT) {
        out_receptors[1] = static_cast<float>(ws.cue_sign);
        if (ws.trial_type != TW_TRIAL_CATCH_CUE_ONLY) {
            out_receptors[0] = 1.0f; // observable physical contact
        }
        ws.last_withdrew = withdrew ? 1u : 0u;
        ws.last_damaged = 0;
        ws.last_safe_gain = 0;

        if (ws.trial_type == TW_TRIAL_HARMFUL) {
            ws.trials_harmful++;
            if (withdrew) {
                ws.withdraw_on_harmful++;
            } else {
                ws.damage_events++;
                ws.total_damage_cost += kWorldDamageCost;
                ws.last_damaged = 1;
            }
        } else if (ws.trial_type == TW_TRIAL_HARMLESS) {
            ws.trials_harmless++;
            if (withdrew) {
                ws.withdraw_on_harmless++;
                ws.total_opp_cost += kWorldOppCost;
            } else {
                ws.safe_harvest_events++;
                ws.total_safe_gain += kWorldSafeGain;
                ws.last_safe_gain = 1;
            }
        } else {
            ws.trials_catch++;
            if (withdrew) {
                ws.withdraw_on_catch++;
                ws.total_opp_cost += kWorldOppCost;
            }
        }
        ws.phase = TW_PHASE_CONSEQUENCE;
        ws.phase_rem = 2;
    } else {
        // TW_PHASE_CONSEQUENCE: deliver delayed damage or safe resource pulse
        if (mode == TW_YOKED_OUTCOME) {
            // Shuffled/yoked consequence completely independent of motor_a4_mean
            auto oy = philox_domain(ws.world_seed ^ 0x99887766ULL, ws.trial_idx, 0, 0, PURPOSE_INIT, 702);
            if ((oy.v[0] & 3u) == 0u) out_receptors[2] = 2.0f;
            else if ((oy.v[0] & 3u) == 1u) out_receptors[3] = 1.0f;
        } else {
            if (ws.last_damaged) out_receptors[2] = 2.0f;
            if (ws.last_safe_gain) out_receptors[3] = 1.0f;
        }
        if (ws.phase_rem > 1) {
            ws.phase_rem--;
        } else {
            ws.trial_idx++;
            ws.phase = TW_PHASE_ITI;
            auto o = philox_domain(ws.world_seed, ws.tick, ws.trial_idx, 2, PURPOSE_INIT, 703);
            ws.phase_rem = 8u + (o.v[0] % 13u);
        }
    }

    if (mode == TW_DISCONNECTED_SENSOR) {
        out_receptors[0] = 0.0f;
        out_receptors[1] = 0.0f;
        out_receptors[2] = 0.0f;
        out_receptors[3] = 0.0f;
    }

    ws.tick++;
}

// Information-matched world baselines on identical world RNG schedule (no hidden oracle except labeled cue_oracle)
struct WorldBaselineReport {
    double always_withdraw_score = 0.0;
    double never_withdraw_score = 0.0;
    double random_50_50_score = 0.0;
    double cue_oracle_privileged_score = 0.0;
    double local_linear_learner_score = 0.0;
    double local_linear_hit_rate = 0.0;
    double local_linear_fa_rate = 0.0;
};

inline WorldBaselineReport eval_touch_world_baselines(uint64_t world_seed, uint64_t n_ticks) {
    WorldBaselineReport rep{};
    auto run_policy = [&](int policy_id) -> TouchWorldState {
        TouchWorldState ws{};
        touch_world_init(ws, world_seed, false);
        // Simple online local linear predictor (only sees receptor [0..3] + 1-tick lag)
        float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float prev_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float prev_cue_at_contact = 0.0f;
        bool had_contact_prev = false;

        for (uint64_t t = 0; t < n_ticks; ++t) {
            float motor = 0.0f;
            if (policy_id == 0) motor = 1.0f; // always withdraw
            else if (policy_id == 1) motor = 0.0f; // never withdraw
            else if (policy_id == 2) {
                auto o = philox_domain(world_seed ^ 0x12345ULL, t, 0, 0, PURPOSE_INIT, 704);
                motor = (o.v[0] & 1u) ? 1.0f : 0.0f;
            } else if (policy_id == 3) {
                // Privileged cue oracle (explicitly labeled)
                motor = (ws.phase == TW_PHASE_CONTACT && ws.trial_type == TW_TRIAL_HARMFUL) ? 1.0f : 0.0f;
            } else {
                // Information-matched local linear learner: uses ONLY observable prev_rec[0..1]
                float pred_harm = w[0] * prev_rec[0] + w[1] * prev_rec[1];
                motor = (pred_harm > 0.25f) ? 1.0f : 0.0f;
            }
            float rec[4];
            touch_world_step(ws, motor, TW_NORMAL, rec);
            if (policy_id == 4) {
                // Learn from observable delayed damage (rec[2]) vs safe gain (rec[3])!
                if (rec[2] > 0.5f && had_contact_prev) {
                    w[1] = std::clamp(w[1] + 0.25f * prev_cue_at_contact, -2.0f, 2.0f);
                } else if (rec[3] > 0.5f && had_contact_prev) {
                    w[1] = std::clamp(w[1] - 0.15f * prev_cue_at_contact, -2.0f, 2.0f);
                }
                if (rec[0] > 0.5f) {
                    prev_cue_at_contact = rec[1];
                    had_contact_prev = true;
                }
                std::memcpy(prev_rec, rec, sizeof(rec));
            }
        }
        return ws;
    };

    rep.always_withdraw_score = touch_world_net_score(run_policy(0));
    rep.never_withdraw_score = touch_world_net_score(run_policy(1));
    rep.random_50_50_score = touch_world_net_score(run_policy(2));
    rep.cue_oracle_privileged_score = touch_world_net_score(run_policy(3));
    TouchWorldState lin = run_policy(4);
    rep.local_linear_learner_score = touch_world_net_score(lin);
    rep.local_linear_hit_rate = lin.trials_harmful > 0 ? static_cast<double>(lin.withdraw_on_harmful) / lin.trials_harmful : 0.0;
    rep.local_linear_fa_rate = lin.trials_harmless > 0 ? static_cast<double>(lin.withdraw_on_harmless) / lin.trials_harmless : 0.0;
    return rep;
}

} // namespace c3f
