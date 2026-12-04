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
    TW_YOKED_OUTCOME = 1,          // same ch0/ch1 stream, incidence-matched shuffled ch2/ch3 independent of motor
    TW_DISCONNECTED_ACTUATOR = 2,  // motor output ignored (always stay)
    TW_DISCONNECTED_SENSOR = 3     // zero receptor injection
};

// Explicit chronology separating cue lead -> contact presentation -> motor scoring -> delayed consequence
enum TouchTrialPhase : uint32_t {
    TW_PHASE_ITI = 0,
    TW_PHASE_CUE_LEAD = 1,
    TW_PHASE_CONTACT_SENSE = 2,    // injects physical contact (ch0=1); allows >=1 full world tick before scoring!
    TW_PHASE_CONTACT_SCORE = 3,    // reads motor a[4] after contact was presented and scores withdraw/damage/harvest
    TW_PHASE_CONSEQUENCE = 4       // delivers delayed damage (ch2=+2) or safe resource pulse (ch3=+1)
};

enum TouchTrialType : int32_t {
    TW_TRIAL_HARMLESS = 0,
    TW_TRIAL_HARMFUL = 1,
    TW_TRIAL_CATCH_CUE_ONLY = 2
};

// Trivially serializable POD sensory-feedback world state for 100% bit-exact checkpointing
struct TouchWorldState {
    uint64_t world_seed = 2026;
    uint64_t tick = 0;
    uint32_t trial_idx = 0;
    uint32_t phase = TW_PHASE_ITI;
    uint32_t phase_rem = 6;
    int32_t trial_type = TW_TRIAL_HARMLESS;
    int32_t cue_sign = 0;
    int32_t harmful_polarity = +1; // arbitrary per-world polarity (+1 or -1 from world_seed & 1)
    uint32_t counterfactual_reversal = 0;
    uint32_t last_withdrew = 0;
    uint32_t last_damaged = 0;
    uint32_t last_safe_gain = 0;
    float last_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // raw transducer output from previous tick (for persistence baseline)

    // Observable performance counters (sensory-feedback world, not ecological r_micro selection)
    uint64_t trials_harmless = 0;
    uint64_t trials_harmful = 0;
    uint64_t trials_catch = 0;
    uint64_t withdraw_on_harmful = 0;
    uint64_t withdraw_on_harmless = 0;
    uint64_t withdraw_on_catch = 0;
    uint64_t damage_events = 0;
    uint64_t safe_harvest_events = 0;
    uint64_t yoked_dmg_pulses = 0;
    uint64_t yoked_gain_pulses = 0;
    double total_damage_cost = 0.0;
    double total_opp_cost = 0.0;
    double total_safe_gain = 0.0;
};

constexpr float kMotorWithdrawThreshold = 0.25f;
constexpr double kWorldDamageCost = 4.0;
constexpr double kWorldOppCost = 1.0;
constexpr double kWorldSafeGain = 1.0;

inline double touch_world_net_score(const TouchWorldState& ws) {
    return ws.total_safe_gain - ws.total_damage_cost - ws.total_opp_cost;
}

inline double touch_world_score_per_trial(const TouchWorldState& ws) {
    uint64_t tot = ws.trials_harmless + ws.trials_harmful + ws.trials_catch;
    return tot > 0 ? (touch_world_net_score(ws) / static_cast<double>(tot)) : 0.0;
}

inline void touch_world_init(TouchWorldState& ws, uint64_t seed, bool reversal = false, int32_t forced_polarity = 0) {
    std::memset(&ws, 0, sizeof(ws));
    ws.world_seed = seed;
    ws.harmful_polarity = (forced_polarity != 0) ? (forced_polarity > 0 ? +1 : -1) : ((seed & 1ULL) ? +1 : -1);
    ws.counterfactual_reversal = reversal ? 1u : 0u;
    ws.phase = TW_PHASE_ITI;
    auto o = philox_domain(seed, 0, 0, 0, PURPOSE_INIT, 700);
    ws.phase_rem = 8u + (o.v[0] % 13u); // jittered ITI in [8, 20]
}

// Step deterministic Touch/Withdrawal sensory-feedback world by 1 world tick.
// Outputs raw 4-channel transducer signal: [contact, precursor_cue, delayed_damage, resource_gain].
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
            auto o = philox_domain(ws.world_seed, ws.tick, ws.trial_idx, 1, PURPOSE_INIT, 701);
            uint32_t r100 = o.v[0] % 100u;
            if (r100 < 45u) ws.trial_type = TW_TRIAL_HARMLESS;
            else if (r100 < 90u) ws.trial_type = TW_TRIAL_HARMFUL;
            else ws.trial_type = TW_TRIAL_CATCH_CUE_ONLY;

            int32_t base_cue = (ws.trial_type == TW_TRIAL_HARMLESS) ? -ws.harmful_polarity : ws.harmful_polarity;
            ws.cue_sign = ws.counterfactual_reversal ? -base_cue : base_cue;
            ws.phase = TW_PHASE_CUE_LEAD;
            ws.phase_rem = 2u + (o.v[1] % 3u); // jittered T_cue in [2, 4] ticks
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
            ws.phase = TW_PHASE_CONTACT_SENSE;
            ws.phase_rem = 2; // 2 world ticks of physical contact exposure before scoring (allows x=0 -> motor_col_x=8 propagation)
        }
    } else if (ws.phase == TW_PHASE_CONTACT_SENSE) {
        // Present physical contact (and cue) BEFORE scoring motor withdrawal!
        out_receptors[1] = static_cast<float>(ws.cue_sign);
        if (ws.trial_type != TW_TRIAL_CATCH_CUE_ONLY) {
            out_receptors[0] = 1.0f;
        }
        if (ws.phase_rem > 1) {
            ws.phase_rem--;
        } else {
            ws.phase = TW_PHASE_CONTACT_SCORE;
            ws.phase_rem = 1;
        }
    } else if (ws.phase == TW_PHASE_CONTACT_SCORE) {
        // Score motor response after >=1 full world tick of physical contact exposure
        out_receptors[1] = static_cast<float>(ws.cue_sign);
        if (ws.trial_type != TW_TRIAL_CATCH_CUE_ONLY) {
            out_receptors[0] = 1.0f;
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
        // TW_PHASE_CONSEQUENCE: deliver delayed damage or safe gain pulse
        if (mode == TW_YOKED_OUTCOME) {
            // Incidence-matched shuffled consequence (45% damage, 45% gain, 10% silent, independent of motor!)
            auto oy = philox_domain(ws.world_seed ^ 0x99887766ULL, ws.trial_idx, 0, 0, PURPOSE_INIT, 702);
            uint32_t r100 = oy.v[0] % 100u;
            if (r100 < 45u) { out_receptors[2] = 2.0f; ws.yoked_dmg_pulses++; }
            else if (r100 < 90u) { out_receptors[3] = 1.0f; ws.yoked_gain_pulses++; }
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

    for (int c = 0; c < 4; ++c) ws.last_rec[c] = out_receptors[c];
    ws.tick++;
}

struct WorldBaselineReport {
    int32_t harmful_polarity = +1;
    double always_withdraw_score = 0.0;
    double never_withdraw_score = 0.0;
    double random_50_50_score = 0.0;
    double direct_cue_threshold_score = 0.0; // fixed +1 cue threshold (no polarity knowledge)
    double cue_oracle_privileged_score = 0.0;
    double local_linear_learner_score = 0.0;
    double local_linear_hit_rate = 0.0;
    double local_linear_fa_rate = 0.0;
};

inline WorldBaselineReport eval_touch_world_baselines(uint64_t world_seed, uint64_t n_ticks) {
    WorldBaselineReport rep{};
    rep.harmful_polarity = ((world_seed & 1ULL) ? +1 : -1);
    auto run_policy = [&](int policy_id) -> TouchWorldState {
        TouchWorldState ws{};
        touch_world_init(ws, world_seed, false);
        float w_cue = 0.0f;
        float prev_rec[4] = {};
        float last_contact_cue = 0.0f;
        bool had_contact = false;

        for (uint64_t t = 0; t < n_ticks; ++t) {
            float motor = 0.0f;
            if (policy_id == 0) motor = 1.0f;
            else if (policy_id == 1) motor = 0.0f;
            else if (policy_id == 2) {
                auto o = philox_domain(world_seed ^ 0x12345ULL, t, 0, 0, PURPOSE_INIT, 704);
                motor = (o.v[0] & 1u) ? 1.0f : 0.0f;
            } else if (policy_id == 3) {
                // Privileged oracle
                motor = (ws.phase == TW_PHASE_CONTACT_SCORE && ws.trial_type == TW_TRIAL_HARMFUL) ? 1.0f : 0.0f;
            } else if (policy_id == 4) {
                // Direct fixed-polarity (+1) cue+contact threshold (succeeds on +1 worlds, fails on -1 worlds)
                motor = (prev_rec[0] > 0.5f && prev_rec[1] > 0.5f) ? 1.0f : 0.0f;
            } else {
                // Information-matched local linear learner (learns arbitrary polarity from delayed rec[2]/rec[3]!)
                float score = (prev_rec[0] > 0.5f) ? (w_cue * prev_rec[1]) : 0.0f;
                motor = (score > 0.25f) ? 1.0f : 0.0f;
            }
            float rec[4];
            touch_world_step(ws, motor, TW_NORMAL, rec);
            if (policy_id == 5) {
                if (rec[2] > 0.5f && had_contact) {
                    w_cue = std::clamp(w_cue + 0.35f * last_contact_cue, -2.0f, 2.0f);
                    had_contact = false;
                } else if (rec[3] > 0.5f && had_contact) {
                    w_cue = std::clamp(w_cue - 0.20f * last_contact_cue, -2.0f, 2.0f);
                    had_contact = false;
                }
                if (rec[0] > 0.5f) {
                    last_contact_cue = rec[1];
                    had_contact = true;
                }
            }
            std::memcpy(prev_rec, rec, sizeof(rec));
        }
        return ws;
    };

    rep.always_withdraw_score = touch_world_net_score(run_policy(0));
    rep.never_withdraw_score = touch_world_net_score(run_policy(1));
    rep.random_50_50_score = touch_world_net_score(run_policy(2));
    rep.cue_oracle_privileged_score = touch_world_net_score(run_policy(3));
    rep.direct_cue_threshold_score = touch_world_net_score(run_policy(4));
    TouchWorldState lin = run_policy(5);
    rep.local_linear_learner_score = touch_world_net_score(lin);
    rep.local_linear_hit_rate = lin.trials_harmful > 0 ? static_cast<double>(lin.withdraw_on_harmful) / lin.trials_harmful : 0.0;
    rep.local_linear_fa_rate = lin.trials_harmless > 0 ? static_cast<double>(lin.withdraw_on_harmless) / lin.trials_harmless : 0.0;
    return rep;
}

} // namespace c3f
