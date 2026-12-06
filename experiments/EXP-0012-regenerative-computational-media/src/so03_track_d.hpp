#pragma once

#include "so03_family_a3.hpp"
#include "so02_p2_medium.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-03 Phase 4B — Track D: Minimal Zero-Oracle Closed-Loop
// Sensorimotor Grounding (Active Predictive Foraging)
//
// 4-State Sensory-Horizon World:
//   - s_world(t) in {0, 1, 2, 3}
//   - Effector position pos(t) in {0, 1, 2, 3}
//   - Zero-oracle sensory coupling:
//       I_SA(t) = pulse(s_world(t)) * I[pos(t) == s_world(t)]
//   - Strictly local WTA motor port on Org B (b_0..b_3):
//       If max_k b_k >= th_act (0.18) AND (b_{k*} - b_{2nd}) >= margin_act (0.08)
//       for >= 5 contiguous steps:
//         pos(t) <- (k* + 1) % 4   (fixed +90 deg body geometry)
// ============================================================================

struct TrackDConfig {
    float th_act         = 0.18f;
    float margin_act     = 0.08f;
    uint32_t min_contig  = 5;
    uint32_t win_start   = 35;
    uint32_t win_end     = 160;
    uint32_t trial_steps = 165;
};

struct MotorPortState {
    int pos = 0;
    int cand_k = -1;
    uint32_t cand_streak = 0;
    int first_move = -1;
    bool moved_to_w = false;
    bool harvested = false;
    int harvest_t = -1;
    uint32_t contact_t_rel = 0;
    bool in_contact = false;
    double sa_contact_energy = 0.0;

    void reset(int init_pos) {
        pos = init_pos;
        cand_k = -1;
        cand_streak = 0;
        first_move = -1;
        moved_to_w = false;
        harvested = false;
        harvest_t = -1;
        contact_t_rel = 0;
        in_contact = false;
        sa_contact_energy = 0.0;
    }

    int update_motor(const FastActSample& sm, const TrackDConfig& tc, bool actuator_connected) {
        if (!actuator_connected) return pos;
        int k1 = 0;
        for (int k = 1; k < 4; ++k) if (sm.b[k] > sm.b[k1]) k1 = k;
        double b1 = sm.b[k1], b2 = 0.0;
        for (int k = 0; k < 4; ++k) if (k != k1 && sm.b[k] > b2) b2 = sm.b[k];
        if (b1 >= tc.th_act && (b1 - b2) >= tc.margin_act) {
            if (cand_k == k1) cand_streak++;
            else { cand_k = k1; cand_streak = 1; }
            if (cand_streak >= tc.min_contig) {
                int new_pos = (k1 + 1) % 4; // Fixed +90 deg Org B -> world body geometry
                if (new_pos != pos && first_move < 0) first_move = new_pos;
                pos = new_pos;
            }
        } else {
            cand_k = -1;
            cand_streak = 0;
        }
        return pos;
    }
};

struct TrackDArmRes {
    double harvest_rate = 0.0;
    double first_move_z = 0.0;
    double false_alarm_w = 0.0;
    double mean_lat_z = 0.0;
    double sa_energy = 0.0;
};

} // namespace exp0012
