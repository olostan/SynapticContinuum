// ============================================================================
// SO-18 Reference Vivarium Runtime: CONTINUOUS_PACKET_CONTINUUM (Cohort C)
// ============================================================================
// Wraps ContinuousPacketContinuum (PACKET_CARRIED, TEMPO_FIXED) from
// src/so18_t4_continuous_history.cpp WITHOUT altering its mathematical dynamics.
//
// Features (VIVARIUM_CONTRACT.md v1.0):
//   - SC18V1 binary checkpoint envelope with substrate_id = 3
//   - 100% full-state serialization (Agent weights, K=4 hub_slots, links,
//     eligibility matrices, World + ActiveEvent queue, EMAs, RNGs, processed_cmd_ids)
//   - Continuous non-resetting multi-regime stream (single, 2-way unequal-dwell
//     dt1-dt2>3, 3-way overlapping, genuine I_ext=0 100-300 tick silent intervals,
//     periodic contingency reversals; zero path_id, zero reset_stream_state)
//   - Sparse read-only telemetry.jsonl with online_acc_ema, rev_acc_ema,
//     post_sil_acc_ema, active_hub_slots_ema, weight_norm, mod_summary
//   - steer_env support: quiet_boost, reversal_shift, concurrency_boost, normal
//     (plus noise_sd, quiet_prob, flip_reversal, regime_override, clear_override)
//   - Full verify-parity, test-recovery, and qualify modes
// ============================================================================

#define main so18_t4_unused_main
#include "so18_t4_continuous_history.cpp"
#undef main

#include "so18_vivarium_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace so18viv;

constexpr uint32_t SC18_SUBSTRATE_PACKET = 3;

inline bool vec_all_finite(const std::vector<double>& v) {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

inline bool elig_all_finite(const PacketElig& e) {
    for (int r = 0; r < N_REG; ++r) {
        if (!vec_all_finite(e.E_sh[r].w)) return false;
    }
    return vec_all_finite(e.E_se.w) && vec_all_finite(e.E_st.w) &&
           vec_all_finite(e.E_sg.w) && vec_all_finite(e.E_bsg.w);
}

bool is_finite_agent(const Agent& ag) {
    if (!std::isfinite(ag.omega_sum_active) || !std::isfinite(ag.omega_sum_silent) ||
        !std::isfinite(ag.train_loss_ema) || !std::isfinite(ag.err_r4_ema) ||
        !std::isfinite(ag.recent_surprise_ema)) {
        return false;
    }
    if (!vec_all_finite(ag.mod_ema) || !vec_all_finite(ag.omega) ||
        !vec_all_finite(ag.local_dwell_age) || !vec_all_finite(ag.act_r2_prev)) {
        return false;
    }
    for (int r = 0; r < N_REG; ++r) {
        if (!vec_all_finite(ag.h[r]) || !vec_all_finite(ag.h_prev[r])) return false;
        if (!vec_all_finite(ag.W_in[r].w) || !vec_all_finite(ag.W_msg[r].w) ||
            !vec_all_finite(ag.W_rec[r].w) || !vec_all_finite(ag.W_out[r].w) ||
            !vec_all_finite(ag.W_xpred[r].w) || !vec_all_finite(ag.W_sh[r].w)) {
            return false;
        }
    }
    if (!vec_all_finite(ag.W_ss.w) || !vec_all_finite(ag.W_se.w) ||
        !vec_all_finite(ag.W_st.w) || !vec_all_finite(ag.W_sg.w) ||
        !vec_all_finite(ag.b_sg) || !vec_all_finite(ag.W_key.w) ||
        !vec_all_finite(ag.W_query.w)) {
        return false;
    }
    for (const auto& rk : ag.recent_keys) {
        if (!vec_all_finite(rk)) return false;
    }
    for (int k = 0; k < K_SLOTS; ++k) {
        const auto& sl = ag.hub_slots[k];
        if (!std::isfinite(sl.age_exp) || !std::isfinite(sl.age_phys) || !std::isfinite(sl.salience)) {
            return false;
        }
        if (!vec_all_finite(sl.p_pkt) || !vec_all_finite(sl.key_ctx) ||
            !vec_all_finite(sl.key_in) || !vec_all_finite(sl.a_arrival) ||
            !elig_all_finite(sl.elig)) {
            return false;
        }
    }
    auto check_lp = [](const LinkPacket& lp) {
        return std::isfinite(lp.age_exp) && std::isfinite(lp.age_phys) && std::isfinite(lp.salience) &&
               vec_all_finite(lp.a_msg) && vec_all_finite(lp.p_pkt) &&
               vec_all_finite(lp.key_ctx) && vec_all_finite(lp.key_in) &&
               elig_all_finite(lp.elig);
    };
    if (!check_lp(ag.link_01) || !check_lp(ag.link_12)) return false;
    if (!vec_all_finite(ag.link_34.z_r3) || !vec_all_finite(ag.link_34.q_in) ||
        !vec_all_finite(ag.link_34.q_ctx) || !vec_all_finite(ag.link_34.alpha) ||
        !vec_all_finite(ag.link_34.slot_valid) || !elig_all_finite(ag.link_34.elig)) {
        return false;
    }
    for (int k = 0; k < K_SLOTS; ++k) {
        if (!vec_all_finite(ag.link_34.slot_p[k]) || !vec_all_finite(ag.link_34.slot_key[k]) ||
            !vec_all_finite(ag.link_34.slot_key_in[k])) {
            return false;
        }
    }
    if (!vec_all_finite(ag.W_ylin_slow.w) || !vec_all_finite(ag.W_ylin_fast.w) ||
        !vec_all_finite(ag.W_y1_slow.w) || !vec_all_finite(ag.W_y1_fast.w) ||
        !vec_all_finite(ag.b_y1) || !vec_all_finite(ag.W_y2_slow.w) ||
        !vec_all_finite(ag.W_y2_fast.w) || !vec_all_finite(ag.b_y2)) {
        return false;
    }
    return true;
}

double compute_packet_weight_norm(const Agent& ag) {
    double s2 = 0.0;
    auto acc = [&](const std::vector<double>& v) {
        for (double x : v) s2 += x * x;
    };
    for (int r = 0; r < N_REG; ++r) {
        acc(ag.W_in[r].w);
        acc(ag.W_msg[r].w);
        acc(ag.W_rec[r].w);
        acc(ag.W_out[r].w);
        acc(ag.W_xpred[r].w);
        acc(ag.W_sh[r].w);
    }
    acc(ag.W_ss.w);
    acc(ag.W_se.w);
    acc(ag.W_st.w);
    acc(ag.W_sg.w);
    acc(ag.b_sg);
    acc(ag.W_key.w);
    acc(ag.W_query.w);
    acc(ag.W_ylin_slow.w);
    acc(ag.W_ylin_fast.w);
    acc(ag.W_y1_slow.w);
    acc(ag.W_y1_fast.w);
    acc(ag.b_y1);
    acc(ag.W_y2_slow.w);
    acc(ag.W_y2_fast.w);
    acc(ag.b_y2);
    return std::sqrt(s2);
}

double compute_readout_fast_norm(const Agent& ag) {
    double s2 = 0.0;
    for (double x : ag.W_ylin_fast.w) s2 += x * x;
    for (double x : ag.W_y1_fast.w) s2 += x * x;
    for (double x : ag.W_y2_fast.w) s2 += x * x;
    return std::sqrt(s2);
}

double compute_readout_slow_norm(const Agent& ag) {
    double s2 = 0.0;
    for (double x : ag.W_ylin_slow.w) s2 += x * x;
    for (double x : ag.W_y1_slow.w) s2 += x * x;
    for (double x : ag.W_y2_slow.w) s2 += x * x;
    return std::sqrt(s2);
}

double compute_kq_norm(const Agent& ag) {
    double s2 = 0.0;
    for (double x : ag.W_key.w) s2 += x * x;
    for (double x : ag.W_query.w) s2 += x * x;
    return std::sqrt(s2);
}

struct ActiveEvent {
    int64_t t_start = 0;
    int32_t u = 0;
    int32_t m = 0;
    int32_t dt = 1;
    int32_t dt_bin = 0;
    int32_t cid_eff = 0;
    int32_t group_tag = 0;      // 0: single, 1: 2way, 2: 3way
    int32_t role_in_group = 0;
    bool is_rev_gt3 = false;
    bool is_post_silence = false;
    std::vector<double> x0;
    std::vector<double> x1;
    std::vector<double> x3;
    std::vector<std::vector<double>> x_hub_seq;
    std::vector<double> y_true;

    int64_t t_r0() const { return t_start; }
    int64_t t_r1() const { return t_start + 1; }
    int64_t t_r2_start() const { return t_start + 2; }
    int64_t t_r2_end() const { return t_start + 1 + dt; }
    int64_t t_r3() const { return t_start + 2 + dt; }
    int64_t t_r4() const { return t_start + 3 + dt; }
};

inline void write_dbl_vec(ByteWriter& w, const std::vector<double>& v) {
    w.write_vec(v);
}

inline void read_dbl_vec(ByteReader& r, std::vector<double>& v) {
    r.read_vec(v);
}

inline void write_dbl_mat2d(ByteWriter& w, const std::vector<std::vector<double>>& vv) {
    uint32_t n = static_cast<uint32_t>(vv.size());
    w.write_pod(n);
    for (const auto& row : vv) write_dbl_vec(w, row);
}

inline void read_dbl_mat2d(ByteReader& r, std::vector<std::vector<double>>& vv) {
    uint32_t n = 0;
    r.read_pod(n);
    if (n > 4096) throw std::runtime_error("Checkpoint invalid 2D vector length");
    vv.resize(n);
    for (uint32_t i = 0; i < n; ++i) read_dbl_vec(r, vv[i]);
}

struct WorldStatePacket {
    uint64_t world_seed = 0;
    World world{1};
    Rng64 env_rng;

    int64_t native_tick = 0;
    int64_t exper_ticks = 0;
    int64_t stim_ticks = 0;
    int64_t quiet_ticks = 0;
    int64_t completed_events = 0;
    int64_t rev_gt3_events = 0;
    int64_t post_sil_events = 0;
    int64_t reversal_count = 0;
    int64_t next_spawn_tick = 0;

    // Continuous multi-regime cursor (NO resets!)
    // 0: mixed_concurrent, 1: silent_consolidation, 2: concurrent_heavy, 3: silent_consolidation_2
    int32_t regime_idx = 0;
    int32_t regime_tick = 0;
    int32_t regime_dur = 1200;
    int32_t cycle_count = 0;
    int32_t rev_phase = 0;
    int32_t silent_rem = 0;
    int32_t post_sil_rem = 0;
    bool draining_for_silence = false;

    // Steerable counterfactual parameters
    float noise_sd = 0.0f;
    float quiet_prob = 0.0f;
    std::string regime_override; // "", "quiet"
    std::string steer_mode = "normal"; // "normal", "quiet_boost", "reversal_shift", "concurrency_boost", "quiet"

    std::vector<ActiveEvent> active_events;

    // Strictly post-step_tick observational EMAs (zero feedback into agent)
    double active_hub_slots_ema = 0.0;
    double online_acc_ema = 0.0;
    double rev_acc_ema = 0.0;
    double post_sil_acc_ema = 0.0;
    double quiet_mean_act_ema = 0.0;
    int64_t online_acc_n = 0;
    int64_t rev_acc_n = 0;
    int64_t post_sil_acc_n = 0;
    int64_t quiet_act_n = 0;

    void init(uint64_t seed) {
        world_seed = seed;
        world = World(seed);
        env_rng = Rng64(seed ^ 0x57BEA300ULL);

        native_tick = 0;
        exper_ticks = 0;
        stim_ticks = 0;
        quiet_ticks = 0;
        completed_events = 0;
        rev_gt3_events = 0;
        post_sil_events = 0;
        reversal_count = 0;
        next_spawn_tick = 0;

        regime_idx = 0;
        regime_tick = 0;
        regime_dur = 1200;
        cycle_count = 0;
        rev_phase = 0;
        silent_rem = 0;
        post_sil_rem = 0;
        draining_for_silence = false;

        noise_sd = 0.0f;
        quiet_prob = 0.0f;
        regime_override.clear();
        steer_mode = "normal";

        active_events.clear();

        active_hub_slots_ema = 0.0;
        online_acc_ema = 0.0;
        rev_acc_ema = 0.0;
        post_sil_acc_ema = 0.0;
        quiet_mean_act_ema = 0.0;
        online_acc_n = 0;
        rev_acc_n = 0;
        post_sil_acc_n = 0;
        quiet_act_n = 0;
    }

    std::string current_regime_name() const {
        if (!regime_override.empty()) return "override_" + regime_override;
        std::string base;
        switch (regime_idx) {
            case 0: base = "mixed_concurrent"; break;
            case 1: base = "silent_consolidation"; break;
            case 2: base = "concurrent_heavy"; break;
            case 3: base = "silent_consolidation_2"; break;
            default: base = "unknown"; break;
        }
        if (steer_mode != "normal" && !steer_mode.empty()) {
            return base + "+" + steer_mode;
        }
        return base;
    }

    int effective_cid(int u, int m, int dt_bin) const {
        if (rev_phase == 0) return World::combo_id(u, m, dt_bin);
        return World::combo_id(u ^ 1, 1 - m, dt_bin);
    }

    ActiveEvent make_active_event(int64_t t_start, int min_dt, int max_dt,
                                  int group_tag, int role_in_group, bool is_rev_gt3,
                                  bool is_post_sil) {
        // Use heldout occasionally (~15%) too, or sample across all combos continuously
        bool want_ho = (env_rng.uniform01() < 0.25);
        WorldEvent we = make_world_event(world, env_rng, 0, want_ho, min_dt, max_dt);
        ActiveEvent ae;
        ae.t_start = t_start;
        ae.u = we.u;
        ae.m = we.m;
        ae.dt = we.dt;
        ae.dt_bin = we.dt_bin;
        ae.cid_eff = effective_cid(ae.u, ae.m, ae.dt_bin);
        ae.group_tag = group_tag;
        ae.role_in_group = role_in_group;
        ae.is_rev_gt3 = is_rev_gt3;
        ae.is_post_silence = is_post_sil;
        ae.x0 = std::move(we.x0);
        ae.x1 = std::move(we.x1);
        ae.x3 = std::move(we.x3);
        ae.x_hub_seq = std::move(we.x_hub_seq);
        ae.y_true = world.Y_combo[ae.cid_eff];
        return ae;
    }

    void spawn_next_group() {
        bool post_sil = (post_sil_rem > 0);
        auto consume_post_sil = [&]() -> bool {
            if (post_sil_rem > 0) {
                post_sil_rem--;
                return true;
            }
            return false;
        };

        // Choose group kind by regime & steer_mode
        double p_single = 0.35;
        double p_2way = 0.35;
        if (regime_idx == 2) {
            p_single = 0.15; p_2way = 0.45;
        }
        if (steer_mode == "concurrency_boost") {
            p_single = 0.10; p_2way = 0.45;
        } else if (steer_mode == "reversal_shift") {
            p_single = 0.20; p_2way = 0.50;
        }

        double u = env_rng.uniform01();
        if (u < p_single) {
            // Single path (include occasional timing dt in {9,10} ~12%)
            int min_dt = 1, max_dt = 8;
            if (env_rng.uniform01() < 0.12) {
                min_dt = 9; max_dt = 10;
            }
            bool ps = consume_post_sil();
            ActiveEvent ae = make_active_event(native_tick, min_dt, max_dt, 0, 0, false, ps);
            next_spawn_tick = ae.t_r4() + env_rng.randint(1, 3);
            active_events.push_back(std::move(ae));
        } else if (u < p_single + p_2way) {
            // 2-way unequal-dwell with frequent dt1 - dt2 > 3 concurrent reversals
            int min_dt1 = (env_rng.uniform01() < 0.65) ? 5 : 4;
            bool ps1 = consume_post_sil();
            bool ps2 = consume_post_sil();
            ActiveEvent e1 = make_active_event(native_tick, min_dt1, 8, 1, 0, false, ps1);
            ActiveEvent e2 = make_active_event(native_tick + 2, 1, 7, 1, 1, false, ps2);
            while (e2.t_r3() == e1.t_r3()) {
                e2 = make_active_event(native_tick + 2, 1, 7, 1, 1, false, ps2);
            }
            bool rev = (e1.dt - e2.dt > 3);
            e1.is_rev_gt3 = rev;
            e2.is_rev_gt3 = rev;
            next_spawn_tick = std::max(e1.t_r4(), e2.t_r4()) + env_rng.randint(2, 4);
            active_events.push_back(std::move(e1));
            active_events.push_back(std::move(e2));
        } else {
            // 3-way overlapping events exercising K=4 hub slots simultaneously
            bool ps1 = consume_post_sil();
            bool ps2 = consume_post_sil();
            bool ps3 = consume_post_sil();
            ActiveEvent e1 = make_active_event(native_tick, 5, 8, 2, 0, false, ps1);
            ActiveEvent e2 = make_active_event(native_tick + 2, 1, 5, 2, 1, false, ps2);
            while (e2.t_r3() == e1.t_r3()) {
                e2 = make_active_event(native_tick + 2, 1, 5, 2, 1, false, ps2);
            }
            ActiveEvent e3 = make_active_event(native_tick + 4, 2, 7, 2, 2, false, ps3);
            while (e3.t_r3() == e1.t_r3() || e3.t_r3() == e2.t_r3()) {
                e3 = make_active_event(native_tick + 4, 2, 7, 2, 2, false, ps3);
            }
            next_spawn_tick = std::max({e1.t_r4(), e2.t_r4(), e3.t_r4()}) + env_rng.randint(2, 4);
            active_events.push_back(std::move(e1));
            active_events.push_back(std::move(e2));
            active_events.push_back(std::move(e3));
        }
        (void)post_sil;
    }

    struct TickOut {
        bool is_silent = true;
        bool has_consequence = false;
        bool last_correct = false;
        int active_slots = 0;
        double mean_abs_act = 0.0;
        double max_abs_act = 0.0;
        std::string regime_name;
    };

    TickOut step_world(Agent& agent) {
        std::string reg_name = current_regime_name();

        TickInput ti;
        for (int r = 0; r < N_REG; ++r) ti.x_ext[r].assign(D_IN, 0.0);

        bool forced_quiet = (regime_override == "quiet");
        if (forced_quiet) {
            // Clear pending events cleanly under explicit quiet override
            active_events.clear();
            next_spawn_tick = native_tick + 1;
        } else {
            bool in_silent_regime = (regime_idx == 1 || regime_idx == 3);
            if (!in_silent_regime && !draining_for_silence && silent_rem <= 0) {
                if (native_tick >= next_spawn_tick) {
                    if (quiet_prob > 0.0f && env_rng.uniform01() < static_cast<double>(quiet_prob)) {
                        // quiet_boost stochastic silent interval (120..240 ticks) after active events drain
                        if (active_events.empty()) {
                            silent_rem = env_rng.randint(120, 240);
                        } else {
                            draining_for_silence = true;
                        }
                    } else {
                        spawn_next_group();
                    }
                }
            } else if (draining_for_silence && active_events.empty()) {
                draining_for_silence = false;
                if (silent_rem <= 0) {
                    silent_rem = env_rng.randint(120, 240);
                }
            }
        }

        const ActiveEvent* conseq_ev = nullptr;
        if (!forced_quiet && silent_rem <= 0) {
            for (const auto& ev : active_events) {
                if (native_tick == ev.t_r0()) {
                    for (int d = 0; d < D_IN; ++d) ti.x_ext[0][d] += ev.x0[d];
                }
                if (native_tick == ev.t_r1()) {
                    for (int d = 0; d < D_IN; ++d) ti.x_ext[1][d] += ev.x1[d];
                }
                if (native_tick >= ev.t_r2_start() && native_tick <= ev.t_r2_end()) {
                    int k = static_cast<int>(native_tick - ev.t_r2_start());
                    if (k >= 0 && k < static_cast<int>(ev.x_hub_seq.size()) &&
                        norm2_v(ti.x_ext[2].data(), D_IN) < 1e-6) {
                        ti.x_ext[2] = ev.x_hub_seq[k];
                    }
                }
                if (native_tick == ev.t_r3()) {
                    for (int d = 0; d < D_IN; ++d) ti.x_ext[3][d] += ev.x3[d];
                }
                if (native_tick == ev.t_r4()) {
                    ti.has_consequence = true;
                    ti.y_obs = ev.y_true;
                    conseq_ev = &ev;
                }
            }
            if (noise_sd > 0.0f) {
                double sc = static_cast<double>(noise_sd) / std::sqrt(static_cast<double>(D_IN));
                for (int r = 0; r < N_REG; ++r) {
                    if (norm2_v(ti.x_ext[r].data(), D_IN) > 1e-6) {
                        for (int d = 0; d < D_IN; ++d) ti.x_ext[r][d] += sc * env_rng.normal();
                    }
                }
            }
        } else if (silent_rem > 0) {
            silent_rem--;
            if (silent_rem == 0) {
                post_sil_rem = 6;
                next_spawn_tick = native_tick + 1;
            }
        }

        double ext_sum = 0.0;
        for (int r = 0; r < N_REG; ++r) ext_sum += norm2_v(ti.x_ext[r].data(), D_IN);
        bool is_silent = (ext_sum < 1e-6);

        // Step ContinuousPacketContinuum by exactly one tick (online plasticity active!)
        std::vector<double> y_pred = agent.step_tick(ti, false);

        // Post-step observational metrics
        int active_slots = 0;
        double sum_abs = 0.0;
        double mx_abs = 0.0;
        for (int r = 0; r < N_REG; ++r) {
            for (double v : agent.h[r]) {
                double av = std::fabs(v);
                sum_abs += av;
                if (av > mx_abs) mx_abs = av;
            }
        }
        for (int k = 0; k < K_SLOTS; ++k) {
            if (agent.hub_slots[k].valid) {
                active_slots++;
                for (double v : agent.hub_slots[k].p_pkt) {
                    double av = std::fabs(v);
                    if (av > mx_abs) mx_abs = av;
                }
            }
        }
        for (double v : agent.act_r2_prev) {
            double av = std::fabs(v);
            if (av > mx_abs) mx_abs = av;
        }
        double mean_abs_act = sum_abs / static_cast<double>(N_REG * D_FAST);

        auto upd_ema = [](double& ema, int64_t& n, double val, double alpha) {
            ema = (n == 0) ? val : ((1.0 - alpha) * ema + alpha * val);
            n++;
        };
        active_hub_slots_ema = (exper_ticks == 0)
            ? static_cast<double>(active_slots)
            : (0.995 * active_hub_slots_ema + 0.005 * static_cast<double>(active_slots));

        if (is_silent) {
            upd_ema(quiet_mean_act_ema, quiet_act_n, mean_abs_act, 0.02);
        }

        bool last_correct = false;
        if (conseq_ev != nullptr) {
            completed_events++;
            int pred_cid = score_combo(y_pred, world);
            last_correct = (pred_cid == conseq_ev->cid_eff);
            double ok_val = last_correct ? 1.0 : 0.0;
            upd_ema(online_acc_ema, online_acc_n, ok_val, 0.02);
            if (conseq_ev->is_rev_gt3) {
                rev_gt3_events++;
                upd_ema(rev_acc_ema, rev_acc_n, ok_val, 0.03);
            }
            if (conseq_ev->is_post_silence) {
                post_sil_events++;
                upd_ema(post_sil_acc_ema, post_sil_acc_n, ok_val, 0.05);
            }
        }

        // Remove completed events whose t_r4 <= native_tick
        if (!active_events.empty()) {
            active_events.erase(
                std::remove_if(active_events.begin(), active_events.end(),
                               [&](const ActiveEvent& ev) { return ev.t_r4() <= native_tick; }),
                active_events.end()
            );
        }

        native_tick++;
        exper_ticks++;
        if (is_silent) quiet_ticks++;
        else stim_ticks++;

        // Advance continuous regime cursor
        if (regime_override.empty()) {
            regime_tick++;
            if (regime_idx == 0 || regime_idx == 2) {
                if (regime_tick >= regime_dur) {
                    // Transition cleanly into silent consolidation once in-flight events finish
                    draining_for_silence = true;
                    if (active_events.empty()) {
                        draining_for_silence = false;
                        regime_idx = (regime_idx + 1) % 4;
                        regime_tick = 0;
                        int lo = (steer_mode == "quiet_boost") ? 180 : 100;
                        int hi = (steer_mode == "quiet_boost") ? 300 : 280;
                        regime_dur = env_rng.randint(lo, hi);
                        silent_rem = regime_dur;
                    }
                }
            } else {
                // Silent consolidation regime (1 or 3)
                if (silent_rem <= 0) {
                    regime_idx = (regime_idx + 1) % 4;
                    regime_tick = 0;
                    if (regime_idx == 0) {
                        cycle_count++;
                        int rev_period_cycles = (steer_mode == "reversal_shift") ? 2 : 8;
                        if (cycle_count % rev_period_cycles == 0) {
                            rev_phase = 1 - rev_phase;
                            reversal_count++;
                        }
                    }
                    regime_dur = (steer_mode == "quiet_boost") ? 700 : 1200;
                    next_spawn_tick = native_tick;
                }
            }
        }

        return {is_silent, ti.has_consequence, last_correct, active_slots, mean_abs_act, mx_abs, reg_name};
    }

    void serialize(ByteWriter& w) const {
        w.write_pod(world_seed);
        write_dbl_mat2d(w, world.P_u);
        write_dbl_mat2d(w, world.P_m);
        write_dbl_vec(w, world.P_hub);
        write_dbl_vec(w, world.P_post);
        write_dbl_mat2d(w, world.P_dist);
        write_dbl_mat2d(w, world.S_bind);
        write_dbl_mat2d(w, world.Y_u);
        write_dbl_mat2d(w, world.Y_m);
        write_dbl_mat2d(w, world.Y_dt);
        write_dbl_mat2d(w, world.Y_ix);
        write_dbl_mat2d(w, world.Y_combo);

        w.write_pod(env_rng.s);
        w.write_pod(native_tick);
        w.write_pod(exper_ticks);
        w.write_pod(stim_ticks);
        w.write_pod(quiet_ticks);
        w.write_pod(completed_events);
        w.write_pod(rev_gt3_events);
        w.write_pod(post_sil_events);
        w.write_pod(reversal_count);
        w.write_pod(next_spawn_tick);

        w.write_pod(regime_idx);
        w.write_pod(regime_tick);
        w.write_pod(regime_dur);
        w.write_pod(cycle_count);
        w.write_pod(rev_phase);
        w.write_pod(silent_rem);
        w.write_pod(post_sil_rem);
        w.write_pod(draining_for_silence);

        w.write_pod(noise_sd);
        w.write_pod(quiet_prob);
        w.write_str(regime_override);
        w.write_str(steer_mode);

        uint32_t na = static_cast<uint32_t>(active_events.size());
        w.write_pod(na);
        for (const auto& ev : active_events) {
            w.write_pod(ev.t_start);
            w.write_pod(ev.u);
            w.write_pod(ev.m);
            w.write_pod(ev.dt);
            w.write_pod(ev.dt_bin);
            w.write_pod(ev.cid_eff);
            w.write_pod(ev.group_tag);
            w.write_pod(ev.role_in_group);
            w.write_pod(ev.is_rev_gt3);
            w.write_pod(ev.is_post_silence);
            write_dbl_vec(w, ev.x0);
            write_dbl_vec(w, ev.x1);
            write_dbl_vec(w, ev.x3);
            write_dbl_mat2d(w, ev.x_hub_seq);
            write_dbl_vec(w, ev.y_true);
        }

        w.write_pod(active_hub_slots_ema);
        w.write_pod(online_acc_ema);
        w.write_pod(rev_acc_ema);
        w.write_pod(post_sil_acc_ema);
        w.write_pod(quiet_mean_act_ema);
        w.write_pod(online_acc_n);
        w.write_pod(rev_acc_n);
        w.write_pod(post_sil_acc_n);
        w.write_pod(quiet_act_n);
    }

    void deserialize(ByteReader& r) {
        r.read_pod(world_seed);
        read_dbl_mat2d(r, world.P_u);
        read_dbl_mat2d(r, world.P_m);
        read_dbl_vec(r, world.P_hub);
        read_dbl_vec(r, world.P_post);
        read_dbl_mat2d(r, world.P_dist);
        read_dbl_mat2d(r, world.S_bind);
        read_dbl_mat2d(r, world.Y_u);
        read_dbl_mat2d(r, world.Y_m);
        read_dbl_mat2d(r, world.Y_dt);
        read_dbl_mat2d(r, world.Y_ix);
        read_dbl_mat2d(r, world.Y_combo);

        r.read_pod(env_rng.s);
        r.read_pod(native_tick);
        r.read_pod(exper_ticks);
        r.read_pod(stim_ticks);
        r.read_pod(quiet_ticks);
        r.read_pod(completed_events);
        r.read_pod(rev_gt3_events);
        r.read_pod(post_sil_events);
        r.read_pod(reversal_count);
        r.read_pod(next_spawn_tick);

        r.read_pod(regime_idx);
        r.read_pod(regime_tick);
        r.read_pod(regime_dur);
        r.read_pod(cycle_count);
        r.read_pod(rev_phase);
        r.read_pod(silent_rem);
        r.read_pod(post_sil_rem);
        r.read_pod(draining_for_silence);

        r.read_pod(noise_sd);
        r.read_pod(quiet_prob);
        regime_override = r.read_str();
        steer_mode = r.read_str();

        uint32_t na = 0;
        r.read_pod(na);
        if (na > 256) throw std::runtime_error("Checkpoint invalid active_events length");
        active_events.resize(na);
        for (uint32_t i = 0; i < na; ++i) {
            auto& ev = active_events[i];
            r.read_pod(ev.t_start);
            r.read_pod(ev.u);
            r.read_pod(ev.m);
            r.read_pod(ev.dt);
            r.read_pod(ev.dt_bin);
            r.read_pod(ev.cid_eff);
            r.read_pod(ev.group_tag);
            r.read_pod(ev.role_in_group);
            r.read_pod(ev.is_rev_gt3);
            r.read_pod(ev.is_post_silence);
            read_dbl_vec(r, ev.x0);
            read_dbl_vec(r, ev.x1);
            read_dbl_vec(r, ev.x3);
            read_dbl_mat2d(r, ev.x_hub_seq);
            read_dbl_vec(r, ev.y_true);
        }

        r.read_pod(active_hub_slots_ema);
        r.read_pod(online_acc_ema);
        r.read_pod(rev_acc_ema);
        r.read_pod(post_sil_acc_ema);
        r.read_pod(quiet_mean_act_ema);
        r.read_pod(online_acc_n);
        r.read_pod(rev_acc_n);
        r.read_pod(post_sil_acc_n);
        r.read_pod(quiet_act_n);
    }
};

struct FullStatePacket {
    uint64_t seed = 228301;
    Agent agent;
    WorldStatePacket world;
    std::set<std::string> processed_cmd_ids;

    void init(uint64_t s) {
        seed = s;
        agent.init(ARM_PACKET_CARRIED, TEMPO_FIXED, s);
        world.init(s);
        processed_cmd_ids.clear();
    }

    std::vector<uint8_t> serialize_payload() const {
        ByteWriter w;
        w.write_pod(seed);
        {
            std::ostringstream oss(std::ios::binary);
            agent.save_ckpt(oss);
            w.write_str(oss.str());
        }
        world.serialize(w);
        w.write_str_set(processed_cmd_ids);
        return std::move(w.buf);
    }

    void deserialize_payload(const std::vector<uint8_t>& payload) {
        ByteReader r(payload.data(), payload.size());
        r.read_pod(seed);
        {
            std::string ab = r.read_str();
            std::istringstream iss(ab, std::ios::binary);
            agent.load_ckpt(iss);
            if (!iss) throw std::runtime_error("Checkpoint rejected: failed loading Agent");
        }
        world.deserialize(r);
        r.read_str_set(processed_cmd_ids);
        if (r.remaining() != 0) {
            throw std::runtime_error("Checkpoint rejected: trailing unparsed payload bytes");
        }
        if (!is_finite_agent(agent)) {
            throw std::runtime_error("Checkpoint rejected: non-finite ContinuousPacketContinuum state");
        }
    }

    std::string compute_rng_sha256() const {
        uint64_t rngs[2] = {agent.rng.s, world.env_rng.s};
        return Sha256::hash_hex(reinterpret_cast<const uint8_t*>(rngs), sizeof(rngs));
    }

    std::string compute_envelope_sha256() const {
        auto env = wrap_checkpoint_envelope(SC18_SUBSTRATE_PACKET, serialize_payload());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

std::string format_telemetry_line(
    const FullStatePacket& st,
    const WorldStatePacket::TickOut& to,
    double active_sec,
    double wall_sec,
    int pending_cmds,
    const std::string& last_ckpt_id,
    bool finite_ok
) {
    double quiet_frac = (st.world.exper_ticks > 0)
        ? (static_cast<double>(st.world.quiet_ticks) / static_cast<double>(st.world.exper_ticks))
        : 0.0;
    double mean_act = 0.0;
    for (int r = 0; r < N_REG; ++r) {
        for (double v : st.agent.h[r]) mean_act += v;
    }
    mean_act /= static_cast<double>(N_REG * D_FAST);
    double w_norm = compute_packet_weight_norm(st.agent);
    double w_fast_norm = compute_readout_fast_norm(st.agent);
    double w_slow_norm = compute_readout_slow_norm(st.agent);
    double w_kq_norm = compute_kq_norm(st.agent);

    double mod_sum = 0.0;
    double mod_max = 0.0;
    for (int r = 0; r < N_REG; ++r) {
        double m = std::fabs(st.agent.mod_ema[r]);
        mod_sum += m;
        if (m > mod_max) mod_max = m;
    }
    double mod_mean = mod_sum / static_cast<double>(N_REG);

    std::ostringstream os;
    os << std::setprecision(7)
       << "{\"wall_utc\":\"" << format_utc_iso8601() << "\""
       << ",\"active_compute_sec\":" << active_sec
       << ",\"wall_elapsed_sec\":" << wall_sec
       << ",\"paused_sec\":0.0"
       << ",\"tick\":" << st.world.native_tick
       << ",\"experiential_events\":" << st.world.stim_ticks
       << ",\"quiet_frac\":" << quiet_frac
       << ",\"mean_act\":" << mean_act
       << ",\"max_abs_act\":" << to.max_abs_act
       << ",\"finite_ok\":" << (finite_ok ? "true" : "false")
       << ",\"weight_norm\":" << w_norm
       << ",\"active_hub_slots_ema\":" << st.world.active_hub_slots_ema
       << ",\"online_acc_ema\":" << st.world.online_acc_ema
       << ",\"rev_acc_ema\":" << st.world.rev_acc_ema
       << ",\"post_sil_acc_ema\":" << st.world.post_sil_acc_ema
       << ",\"mod_summary\":{\"mean\":" << mod_mean << ",\"max\":" << mod_max << "}"
       << ",\"pending_cmds\":" << pending_cmds
       << ",\"last_ckpt_id\":";
    if (last_ckpt_id.empty()) os << "null";
    else os << "\"" << json_escape(last_ckpt_id) << "\"";
    os << ",\"regime\":\"" << json_escape(to.regime_name) << "\""
       << ",\"steer_mode\":\"" << json_escape(st.world.steer_mode) << "\""
       << ",\"rev_phase\":" << st.world.rev_phase
       << ",\"reversal_count\":" << st.world.reversal_count
       << ",\"completed_events\":" << st.world.completed_events
       << ",\"rev_gt3_events\":" << st.world.rev_gt3_events
       << ",\"post_sil_events\":" << st.world.post_sil_events
       << ",\"quiet_mean_act_ema\":" << st.world.quiet_mean_act_ema
       << ",\"train_loss_ema\":" << st.agent.train_loss_ema
       << ",\"err_r4_ema\":" << st.agent.err_r4_ema
       << ",\"recent_surprise_ema\":" << st.agent.recent_surprise_ema
       << ",\"w_fast_norm\":" << w_fast_norm
       << ",\"w_slow_norm\":" << w_slow_norm
       << ",\"w_kq_norm\":" << w_kq_norm
       << "}\n";
    return os.str();
}

int run_trajectory(const VivariumOpts& opt) {
    if (opt.individual_dir.empty()) {
        throw std::runtime_error("--individual-dir is required for mode=" + opt.mode);
    }
    install_signal_handlers();
    std::filesystem::path ind_dir(opt.individual_dir);
    std::filesystem::create_directories(ind_dir);
    IndividualMetaInfo meta = load_individual_meta_info(ind_dir);
    uint64_t ckpt_seq = meta.next_ckpt_seq;
    std::string last_ckpt_id;

    FullStatePacket st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto payload = load_and_verify_checkpoint_fail_closed(opt.resume_ckpt, SC18_SUBSTRATE_PACKET, bin_sha);
            st.deserialize_payload(payload);
            std::filesystem::path rp(opt.resume_ckpt);
            std::string fn = rp.filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                last_ckpt_id = fn.substr(0, fn.size() - 4);
            }
        } catch (const std::exception& e) {
            write_status_json(ind_dir, meta, "faulted", 0, false, "", std::string("resume_failed: ") + e.what());
            throw;
        }
    } else {
        st.init(opt.seed);
    }

    std::ofstream tel_ofs;
    if (!opt.no_telemetry) {
        tel_ofs.open(ind_dir / "telemetry.jsonl", std::ios::app);
        if (!tel_ofs) throw std::runtime_error("Cannot open telemetry.jsonl");
    }

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_hb = t_start;
    int64_t ticks_executed = 0;
    int64_t start_tick = st.world.native_tick;
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason = "";
    bool all_finite = is_finite_agent(st.agent);

    write_status_json(ind_dir, meta, "running", st.world.native_tick, all_finite, last_ckpt_id, "");

    double max_abs_act_seen = 0.0;
    double weight_norm_max = compute_packet_weight_norm(st.agent);

    auto do_apply_steer = [&](const JsonVal& payload, std::string& err) -> bool {
        if (payload.type != JsonVal::Object) {
            err = "payload must be an object";
            return false;
        }
        if (payload.get_bool("clear_override", false)) {
            st.world.regime_override.clear();
            st.world.steer_mode = "normal";
            st.world.quiet_prob = 0.0f;
            st.world.noise_sd = 0.0f;
        }

        std::string requested_mode;
        if (payload.has("mode")) requested_mode = payload.get_str("mode");
        else if (payload.has("regime")) requested_mode = payload.get_str("regime");
        else if (payload.has("regime_override")) requested_mode = payload.get_str("regime_override");

        if (payload.has("mode") || payload.has("regime") || payload.has("regime_override")) {
            if (requested_mode.empty() || requested_mode == "normal") {
                st.world.regime_override.clear();
                st.world.steer_mode = "normal";
                st.world.quiet_prob = 0.0f;
            } else if (requested_mode == "quiet") {
                st.world.regime_override = "quiet";
                st.world.steer_mode = "quiet";
            } else if (requested_mode == "quiet_boost") {
                st.world.regime_override.clear();
                st.world.steer_mode = "quiet_boost";
                st.world.quiet_prob = 0.08f;
            } else if (requested_mode == "reversal_shift") {
                st.world.regime_override.clear();
                st.world.steer_mode = "reversal_shift";
                st.world.rev_phase = 1 - st.world.rev_phase;
                st.world.reversal_count++;
            } else if (requested_mode == "concurrency_boost") {
                st.world.regime_override.clear();
                st.world.steer_mode = "concurrency_boost";
                st.world.quiet_prob = 0.0f;
            } else {
                err = "unsupported steer_env mode: " + requested_mode;
                return false;
            }
        }

        if (payload.has("noise_sd")) {
            double v = payload.get_num("noise_sd", -1.0);
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                err = "noise_sd must be in [0, 1]";
                return false;
            }
            st.world.noise_sd = static_cast<float>(v);
        }
        if (payload.has("quiet_prob")) {
            double v = payload.get_num("quiet_prob", -1.0);
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                err = "quiet_prob must be in [0, 1]";
                return false;
            }
            st.world.quiet_prob = static_cast<float>(v);
        }
        if (payload.get_bool("flip_reversal", false)) {
            st.world.rev_phase = 1 - st.world.rev_phase;
            st.world.reversal_count++;
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto payload = st.serialize_payload();
        auto res = publish_atomic_checkpoint(
            ind_dir, meta, ckpt_seq++, SC18_SUBSTRATE_PACKET, "CONTINUOUS_PACKET_CONTINUUM",
            st.seed, st.world.native_tick, st.world.stim_ticks, elapsed, elapsed, st.compute_rng_sha256(),
            milestone, reason, payload
        );
        last_ckpt_id = res.ckpt_id;
        return res;
    };

    auto trigger_ckpt_cmd = [&](bool milestone, const std::string& reason) {
        return do_publish_ckpt(milestone, reason);
    };

    poll_commands_dir(ind_dir, st.world.native_tick, opt.no_ckpt, st.processed_cmd_ids,
                      stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);

    while (!stop_requested) {
        if (g_sigterm_received) {
            stop_requested = true;
            stop_wants_ckpt = true;
            stop_reason = "sigterm";
            break;
        }
        if (opt.max_ticks > 0 && st.world.native_tick >= opt.max_ticks) {
            stop_reason = "max_ticks";
            break;
        }
        if (opt.add_ticks > 0 && ticks_executed >= opt.add_ticks) {
            stop_reason = "add_ticks";
            break;
        }
        if (opt.max_wall_sec > 0.0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= opt.max_wall_sec) {
                stop_reason = "max_wall_sec";
                break;
            }
        }

        auto to = st.world.step_world(st.agent);
        ticks_executed++;

        if (to.max_abs_act > max_abs_act_seen) max_abs_act_seen = to.max_abs_act;

        if ((st.world.native_tick % 64 == 0) || to.has_consequence) {
            if (!is_finite_agent(st.agent)) {
                all_finite = false;
                write_status_json(ind_dir, meta, "faulted", st.world.native_tick, false, last_ckpt_id, "non_finite_state");
                std::cerr << "ERROR: non-finite state detected at tick " << st.world.native_tick << "\n";
                return 2;
            }
        }

        if (!opt.no_telemetry && (st.world.native_tick % opt.telemetry_interval == 0)) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            int p_cmds = count_pending_commands(ind_dir);
            double wn = compute_packet_weight_norm(st.agent);
            if (wn > weight_norm_max) weight_norm_max = wn;
            tel_ofs << format_telemetry_line(st, to, el, el, p_cmds, last_ckpt_id, all_finite);
        }

        if ((ticks_executed % 64) == 0) {
            poll_commands_dir(ind_dir, st.world.native_tick, opt.no_ckpt, st.processed_cmd_ids,
                              stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);
            if (!opt.no_telemetry) tel_ofs.flush();
            auto now_tp = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_tp - t_last_hb).count() >= 1.0) {
                write_status_json(ind_dir, meta, "running", st.world.native_tick, all_finite, last_ckpt_id, "");
                t_last_hb = now_tp;
            }
        }

        if (!opt.no_ckpt) {
            bool need_ckpt = false;
            if (opt.ckpt_interval_ticks > 0 && (st.world.native_tick % opt.ckpt_interval_ticks == 0)) {
                need_ckpt = true;
            }
            if (!need_ckpt && opt.ckpt_interval_sec > 0.0 && (ticks_executed % 256 == 0)) {
                double since_c = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_last_ckpt).count();
                if (since_c >= opt.ckpt_interval_sec) need_ckpt = true;
            }
            if (need_ckpt) {
                do_publish_ckpt(false, "periodic");
                t_last_ckpt = std::chrono::steady_clock::now();
            }
        }
    }

    if (!is_finite_agent(st.agent)) {
        all_finite = false;
        write_status_json(ind_dir, meta, "faulted", st.world.native_tick, false, last_ckpt_id, "non_finite_state");
        std::cerr << "ERROR: non-finite state detected at exit tick " << st.world.native_tick << "\n";
        return 2;
    }
    if (stop_reason.empty()) stop_reason = "completed";

    poll_commands_dir(ind_dir, st.world.native_tick, opt.no_ckpt, st.processed_cmd_ids,
                      stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);
    if (!opt.no_telemetry) tel_ofs.flush();

    CkptPublishResult final_ckpt;
    if (!opt.no_ckpt && stop_wants_ckpt) {
        final_ckpt = do_publish_ckpt(false, stop_reason);
    }
    write_status_json(ind_dir, meta, "stopped", st.world.native_tick, all_finite, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : st.compute_envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double tps = (wall_sec > 1e-9) ? (static_cast<double>(ticks_executed) / wall_sec) : 0.0;
    double quiet_frac = (st.world.exper_ticks > 0)
        ? (static_cast<double>(st.world.quiet_ticks) / static_cast<double>(st.world.exper_ticks))
        : 0.0;
    double final_wn = compute_packet_weight_norm(st.agent);
    if (final_wn > weight_norm_max) weight_norm_max = final_wn;

    std::ostringstream summary;
    summary << std::fixed << std::setprecision(6)
            << "{"
            << "\"substrate\":\"CONTINUOUS_PACKET_CONTINUUM\","
            << "\"substrate_id\":" << SC18_SUBSTRATE_PACKET << ","
            << "\"seed\":" << st.seed << ","
            << "\"start_tick\":" << start_tick << ","
            << "\"end_tick\":" << st.world.native_tick << ","
            << "\"ticks_executed\":" << ticks_executed << ","
            << "\"wall_sec\":" << wall_sec << ","
            << "\"ticks_per_sec\":" << tps << ","
            << "\"finite_ok\":" << (all_finite ? "true" : "false") << ","
            << "\"quiet_frac\":" << quiet_frac << ","
            << "\"quiet_mean_act_ema\":" << st.world.quiet_mean_act_ema << ","
            << "\"max_abs_act_seen\":" << max_abs_act_seen << ","
            << "\"weight_norm_final\":" << final_wn << ","
            << "\"weight_norm_max\":" << weight_norm_max << ","
            << "\"w_fast_norm\":" << compute_readout_fast_norm(st.agent) << ","
            << "\"w_slow_norm\":" << compute_readout_slow_norm(st.agent) << ","
            << "\"w_kq_norm\":" << compute_kq_norm(st.agent) << ","
            << "\"active_hub_slots_ema\":" << st.world.active_hub_slots_ema << ","
            << "\"online_acc_ema\":" << st.world.online_acc_ema << ","
            << "\"rev_acc_ema\":" << st.world.rev_acc_ema << ","
            << "\"post_sil_acc_ema\":" << st.world.post_sil_acc_ema << ","
            << "\"completed_events\":" << st.world.completed_events << ","
            << "\"rev_gt3_events\":" << st.world.rev_gt3_events << ","
            << "\"post_sil_events\":" << st.world.post_sil_events << ","
            << "\"reversal_count\":" << st.world.reversal_count << ","
            << "\"final_state_sha256\":\"" << final_state_sha << "\","
            << "\"ckpt_path\":\"" << json_escape(final_ckpt.bin_path) << "\""
            << "}\n";

    if (opt.mode == "qualify") {
        atomic_write_string(ind_dir / "qualify_report.json", summary.str());
    }
    std::cout << summary.str();
    return all_finite ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        VivariumOpts opt = parse_vivarium_args(argc, argv);
        if (opt.sc12_variant != "default") {
            throw std::runtime_error("--sc12-variant is only supported by so18_vivarium_sc12");
        }
        if (opt.mode == "run") {
            return run_trajectory(opt);
        } else if (opt.mode == "qualify") {
            VivariumOpts qopt = opt;
            if (qopt.max_ticks <= 0 && qopt.add_ticks <= 0 && qopt.max_wall_sec <= 0.0) {
                qopt.max_ticks = 100000;
            }
            if (qopt.individual_dir.empty()) {
                qopt.individual_dir = (std::filesystem::temp_directory_path() / ("so18_packet_qualify_" + std::to_string(::getpid()))).string();
            }
            return run_trajectory(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_common(argv[0], opt, "CONTINUOUS_PACKET_CONTINUUM", false);
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_common(argv[0], opt, "CONTINUOUS_PACKET_CONTINUUM", SC18_SUBSTRATE_RCOMM);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
