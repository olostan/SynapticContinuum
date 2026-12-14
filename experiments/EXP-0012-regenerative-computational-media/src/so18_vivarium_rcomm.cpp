// ============================================================================
// SO-18 Reference Vivarium Runtime: NATIVE_R_COMM_V2 (ExpressiveContinuumV2)
// ============================================================================
// Wraps so17t1av2::ExpressiveContinuumV2 from src/so17_t1a_longitudinal.cpp
// WITHOUT altering its mathematical dynamics or step_tick(x_in, freeze_plast).
// Adds:
//   - Complete 100% state serialization (including rf_*_idx, rng, world state,
//     pending echo queue, processed_cmd_ids, SC18V1 header substrate_id=2)
//   - Continuous non-resetting mixed-regime world stream (D_IN=64)
//   - Raw expressive event logging (events.jsonl when emitted=true)
//   - Atomic checkpointing, sparse telemetry, command polling, verify-parity,
//     test-recovery, and qualify modes.
// ============================================================================

#define main so17_t1a_longitudinal_unused_main
#include "so17_t1a_longitudinal.cpp"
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

using namespace so17t1av2;
using namespace so18viv;

struct PendingEcho {
    int64_t arrive_tick = 0;
    std::array<float, D_IN> x{};
};

struct WorldStateRComm {
    uint64_t world_seed = 0;
    SensoryWorld world{1};
    std::mt19937_64 env_rng;

    int64_t native_tick = 0;
    int64_t exper_ticks = 0;
    int64_t stim_ticks = 0;
    int64_t quiet_ticks = 0;
    int64_t total_emits = 0;
    int64_t sens_emits = 0;
    int64_t quiet_emits = 0;
    int64_t surprise_shifts = 0;

    // Continuous world cursor & current sub-episode state (NO resets!)
    int32_t regime_idx = 0;   // 0=familiar_contingent, 1=quiet_incubation, 2=surprise_valence_shift, 3=novel_unseen
    int32_t regime_tick = 0;
    int32_t hist_id = 0;

    // Sub-episode state machine inside regimes
    int32_t ep_kind = 0;      // 0=mc+outcome, 1=cue+mc, 2=calm, 3=aversive_burst, 4=novel_blend
    int32_t ep_step = 0;
    int32_t ep_len = 0;
    int32_t cur_m = 0;
    int32_t cur_c = 0;
    bool cur_sig = false;

    // Steerable fork parameters
    float noise_sd = 0.0f;
    float quiet_prob = 0.0f;
    int32_t aversive_burst_rem = 0;
    std::string regime_override; // "", "quiet", "familiar", "surprise", "novel"

    std::vector<PendingEcho> pend_echoes;

    // Non-resetting developmental competence metrics (strictly post-step_tick, observational)
    double fam_surp_ema = 0.0;
    double novel_surp_ema = 0.0;
    double rev_early_surp_ema = 0.0;
    double rev_late_surp_ema = 0.0;
    double fam_sig_ema = 0.0;
    double novel_sig_ema = 0.0;
    int64_t fam_surp_n = 0;
    int64_t novel_surp_n = 0;
    int64_t rev_early_n = 0;
    int64_t rev_late_n = 0;
    int64_t fam_ticks = 0, fam_emits = 0;
    int64_t novel_ticks = 0, novel_emits = 0;
    int64_t rev_ticks = 0, rev_emits = 0;
    int64_t quiet_reg_ticks = 0, quiet_reg_emits = 0;

    void init(uint64_t seed) {
        world_seed = seed;
        world = SensoryWorld(seed);
        env_rng.seed(splitmix64(seed ^ 0x5018B22001ULL));
        native_tick = 0;
        exper_ticks = 0;
        stim_ticks = 0;
        quiet_ticks = 0;
        total_emits = 0;
        sens_emits = 0;
        quiet_emits = 0;
        surprise_shifts = 0;

        regime_idx = 0;
        regime_tick = 0;
        hist_id = 0;

        ep_kind = 0;
        ep_step = 0;
        ep_len = 0;
        cur_m = 0;
        cur_c = 0;
        cur_sig = false;

        noise_sd = 0.0f;
        quiet_prob = 0.0f;
        aversive_burst_rem = 0;
        regime_override.clear();
        pend_echoes.clear();

        fam_surp_ema = 0.0;
        novel_surp_ema = 0.0;
        rev_early_surp_ema = 0.0;
        rev_late_surp_ema = 0.0;
        fam_sig_ema = 0.0;
        novel_sig_ema = 0.0;
        fam_surp_n = 0;
        novel_surp_n = 0;
        rev_early_n = 0;
        rev_late_n = 0;
        fam_ticks = fam_emits = 0;
        novel_ticks = novel_emits = 0;
        rev_ticks = rev_emits = 0;
        quiet_reg_ticks = quiet_reg_emits = 0;
    }

    std::string current_regime_name() const {
        if (!regime_override.empty()) return "override_" + regime_override;
        switch (regime_idx) {
            case 0: return "familiar_contingent";
            case 1: return "quiet_incubation";
            case 2: return "surprise_valence_shift";
            case 3: return "novel_unseen";
            default: return "unknown";
        }
    }

    int effective_regime() const {
        if (regime_override == "familiar") return 0;
        if (regime_override == "quiet") return 1;
        if (regime_override == "surprise") return 2;
        if (regime_override == "novel") return 3;
        return regime_idx;
    }

    void pick_next_subepisode(int eff_reg) {
        ep_step = 0;
        if (eff_reg == 0) {
            // Familiar contingent: mix of (mc -> outcome -> zero_gap), (cue -> mc -> zero_gap), calm -> zero_gap
            int r = static_cast<int>(env_rng() % 10);
            cur_m = static_cast<int>(env_rng() % N_MOD);
            cur_c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(cur_m, cur_c)) cur_c = (cur_c + 1) % N_CONT;
            cur_sig = world.is_sig_for_history(hist_id, cur_c);
            if (r < 5) {
                ep_kind = 0; ep_len = 10; // 4 mc + 3 outcome + 3 zero
            } else if (r < 8) {
                ep_kind = 1; ep_len = 10; // 3 cue + 4 mc + 3 zero
            } else {
                ep_kind = 2; ep_len = 9;  // 6 calm + 3 zero
            }
        } else if (eff_reg == 2) {
            // Surprise / valence shift: periodic aversive overload + shifted hist_id contingencies
            int r = static_cast<int>(env_rng() % 12);
            cur_m = static_cast<int>(env_rng() % N_MOD);
            cur_c = static_cast<int>(env_rng() % N_CONT);
            while (!is_seen_combo(cur_m, cur_c)) cur_c = (cur_c + 1) % N_CONT;
            cur_sig = world.is_sig_for_history(hist_id, cur_c);
            if (r == 0) {
                ep_kind = 3; ep_len = 8; // 4 aversive overload + 4 zero
            } else if (r < 9) {
                ep_kind = 0; ep_len = 10;
            } else {
                ep_kind = 2; ep_len = 8;
            }
        } else {
            // Novel unseen combos & blends
            cur_m = static_cast<int>(env_rng() % N_MOD);
            // Pick unseen combo deterministically from m
            if (cur_m == 0) cur_c = 3;
            else if (cur_m == 1) cur_c = 0;
            else cur_c = 1;
            cur_sig = world.is_sig_for_history(hist_id, cur_c);
            int r = static_cast<int>(env_rng() % 4);
            if (r < 2) {
                ep_kind = 4; ep_len = 10; // 4 novel blend + 3 outcome + 3 zero
            } else if (r == 2) {
                ep_kind = 0; ep_len = 10; // unseen combo mc + outcome + zero
            } else {
                ep_kind = 2; ep_len = 9;  // calm + zero
            }
        }
    }

    struct TickOut {
        StepResult st;
        bool has_sens = false;
        std::string regime_name;
    };

    TickOut step_world(ExpressiveContinuumV2& agent) {
        int eff_reg = effective_regime();
        std::string reg_name = current_regime_name();

        std::array<float, D_IN> x_in{};
        bool allow_echo = false;

        if (aversive_burst_rem > 0) {
            x_in = world.make_aversive_overload(env_rng);
            aversive_burst_rem--;
        } else if (eff_reg == 1) {
            // Prolonged no-input quiet epochs: 300 ticks pure silence, then 4 cycles of (6 cue/calm + 44 silence)
            if (regime_override == "quiet") {
                x_in.fill(0.0f);
            } else {
                if (regime_tick < 300) {
                    x_in.fill(0.0f);
                } else {
                    int sub = (regime_tick - 300) % 50;
                    int cyc = (regime_tick - 300) / 50;
                    if (sub < 6) {
                        int m = cyc % N_MOD;
                        int c = cyc % N_CONT;
                        if (cyc % 3 == 2) x_in = world.make_calm(m, env_rng);
                        else x_in = world.make_cue(m, c, env_rng);
                    } else {
                        x_in.fill(0.0f);
                    }
                }
            }
        } else {
            if (ep_step >= ep_len || ep_len <= 0) {
                pick_next_subepisode(eff_reg);
            }
            if (ep_kind == 0) {
                if (ep_step < 4) {
                    x_in = world.make_mc(cur_m, cur_c, env_rng);
                    allow_echo = true;
                } else if (ep_step < 7) {
                    x_in = world.make_outcome(cur_sig, hist_id, env_rng);
                }
            } else if (ep_kind == 1) {
                if (ep_step < 3) {
                    x_in = world.make_cue(cur_m, cur_c, env_rng);
                } else if (ep_step < 7) {
                    x_in = world.make_mc(cur_m, cur_c, env_rng);
                    allow_echo = true;
                }
            } else if (ep_kind == 2) {
                if (ep_step < 6) {
                    x_in = world.make_calm(cur_m, env_rng);
                }
            } else if (ep_kind == 3) {
                if (ep_step < 4) {
                    x_in = world.make_aversive_overload(env_rng);
                }
            } else if (ep_kind == 4) {
                if (ep_step < 4) {
                    auto a = world.make_mc(cur_m, cur_c, env_rng);
                    auto b = world.make_cue(cur_m, (cur_c + 1) % N_CONT, env_rng);
                    for (int d = 0; d < D_IN; ++d) x_in[d] = 0.65f * a[d] + 0.50f * b[d];
                    allow_echo = true;
                } else if (ep_step < 7) {
                    x_in = world.make_outcome(cur_sig, hist_id, env_rng);
                }
            }
            ep_step++;
        }

        // Apply pending echoes on non-zero sensory ticks
        if (norm_vec(x_in.data(), D_IN) > 1e-5f) {
            for (const auto& pe : pend_echoes) {
                if (pe.arrive_tick == native_tick) {
                    for (int d = 0; d < D_IN; ++d) x_in[d] += pe.x[d];
                }
            }
            if (noise_sd > 0.0f) {
                std::normal_distribution<float> nd(0.0f, noise_sd / std::sqrt(static_cast<float>(D_IN)));
                for (int d = 0; d < D_IN; ++d) x_in[d] += nd(env_rng);
            }
            if (quiet_prob > 0.0f) {
                std::uniform_real_distribution<float> ud(0.0f, 1.0f);
                if (ud(env_rng) < quiet_prob) x_in.fill(0.0f);
            }
        }

        // Prune expired echoes <= native_tick
        if (!pend_echoes.empty()) {
            pend_echoes.erase(
                std::remove_if(pend_echoes.begin(), pend_echoes.end(),
                               [&](const PendingEcho& pe) { return pe.arrive_tick <= native_tick; }),
                pend_echoes.end()
            );
        }

        bool has_sens = (norm_vec(x_in.data(), D_IN) > 1e-5f);
        StepResult st = agent.step_tick(x_in.data(), false);

        if (st.emitted && allow_echo && pend_echoes.size() < 64) {
            int64_t arr = native_tick + 2 + static_cast<int64_t>(env_rng() % 2);
            pend_echoes.push_back({arr, world.make_contingent_echo(st.z_comm, cur_m, cur_c, env_rng)});
        }

        native_tick++;
        exper_ticks++;
        if (has_sens) stim_ticks++;
        else quiet_ticks++;
        if (st.emitted) {
            total_emits++;
            if (has_sens) sens_emits++;
            else quiet_emits++;
        }

        // Observational non-resetting competence telemetry (zero effect on agent dynamics)
        auto upd_ema = [](double& ema, int64_t& n, double val, double alpha) {
            ema = (n == 0) ? val : ((1.0 - alpha) * ema + alpha * val);
            n++;
        };
        if (eff_reg == 0) {
            fam_ticks++;
            if (st.emitted) fam_emits++;
            if (has_sens) {
                double a = 0.01;
                if (fam_surp_n == 0) {
                    fam_surp_ema = agent.sens_surp;
                    fam_sig_ema = agent.sig_curr;
                } else {
                    fam_surp_ema = (1.0 - a) * fam_surp_ema + a * agent.sens_surp;
                    fam_sig_ema = (1.0 - a) * fam_sig_ema + a * agent.sig_curr;
                }
                fam_surp_n++;
            }
        } else if (eff_reg == 1) {
            quiet_reg_ticks++;
            if (st.emitted) quiet_reg_emits++;
        } else if (eff_reg == 2) {
            rev_ticks++;
            if (st.emitted) rev_emits++;
            if (has_sens) {
                if (regime_tick < 200) upd_ema(rev_early_surp_ema, rev_early_n, agent.sens_surp, 0.015);
                else if (regime_tick >= 300) upd_ema(rev_late_surp_ema, rev_late_n, agent.sens_surp, 0.015);
            }
        } else if (eff_reg == 3) {
            novel_ticks++;
            if (st.emitted) novel_emits++;
            if (has_sens) {
                double a = 0.01;
                if (novel_surp_n == 0) {
                    novel_surp_ema = agent.sens_surp;
                    novel_sig_ema = agent.sig_curr;
                } else {
                    novel_surp_ema = (1.0 - a) * novel_surp_ema + a * agent.sens_surp;
                    novel_sig_ema = (1.0 - a) * novel_sig_ema + a * agent.sig_curr;
                }
                novel_surp_n++;
            }
        }

        // Advance regime cursor
        regime_tick++;
        if (regime_override.empty()) {
            int dur = 700;
            if (regime_idx == 1) dur = 500;
            else if (regime_idx == 2) dur = 600;
            else if (regime_idx == 3) dur = 400;

            if (regime_tick >= dur) {
                regime_tick = 0;
                regime_idx = (regime_idx + 1) % 4;
                ep_step = 0;
                ep_len = 0;
                if (regime_idx == 2) {
                    hist_id = 1 - hist_id;
                    surprise_shifts++;
                }
            }
        }

        return {st, has_sens, reg_name};
    }

    void serialize(ByteWriter& w) const {
        w.write_pod(world_seed);
        w.write_vec(world.basis);
        w.write_pod(world.twin_a_sig_pair);
        {
            std::ostringstream oss;
            oss << env_rng;
            w.write_str(oss.str());
        }
        w.write_pod(native_tick);
        w.write_pod(exper_ticks);
        w.write_pod(stim_ticks);
        w.write_pod(quiet_ticks);
        w.write_pod(total_emits);
        w.write_pod(sens_emits);
        w.write_pod(quiet_emits);
        w.write_pod(surprise_shifts);
        w.write_pod(regime_idx);
        w.write_pod(regime_tick);
        w.write_pod(hist_id);
        w.write_pod(ep_kind);
        w.write_pod(ep_step);
        w.write_pod(ep_len);
        w.write_pod(cur_m);
        w.write_pod(cur_c);
        w.write_pod(cur_sig);
        w.write_pod(noise_sd);
        w.write_pod(quiet_prob);
        w.write_pod(aversive_burst_rem);
        w.write_str(regime_override);

        uint32_t np = static_cast<uint32_t>(pend_echoes.size());
        w.write_pod(np);
        for (const auto& pe : pend_echoes) {
            w.write_pod(pe.arrive_tick);
            w.write_bytes(pe.x.data(), sizeof(float) * D_IN);
        }
        w.write_pod(fam_surp_ema);
        w.write_pod(novel_surp_ema);
        w.write_pod(rev_early_surp_ema);
        w.write_pod(rev_late_surp_ema);
        w.write_pod(fam_sig_ema);
        w.write_pod(novel_sig_ema);
        w.write_pod(fam_surp_n);
        w.write_pod(novel_surp_n);
        w.write_pod(rev_early_n);
        w.write_pod(rev_late_n);
        w.write_pod(fam_ticks);
        w.write_pod(fam_emits);
        w.write_pod(novel_ticks);
        w.write_pod(novel_emits);
        w.write_pod(rev_ticks);
        w.write_pod(rev_emits);
        w.write_pod(quiet_reg_ticks);
        w.write_pod(quiet_reg_emits);
    }

    void deserialize(ByteReader& r) {
        r.read_pod(world_seed);
        r.read_vec(world.basis);
        r.read_pod(world.twin_a_sig_pair);
        {
            std::string rs = r.read_str();
            std::istringstream iss(rs);
            if (!(iss >> env_rng)) throw std::runtime_error("World env_rng deserialize failed");
        }
        r.read_pod(native_tick);
        r.read_pod(exper_ticks);
        r.read_pod(stim_ticks);
        r.read_pod(quiet_ticks);
        r.read_pod(total_emits);
        r.read_pod(sens_emits);
        r.read_pod(quiet_emits);
        r.read_pod(surprise_shifts);
        r.read_pod(regime_idx);
        r.read_pod(regime_tick);
        r.read_pod(hist_id);
        r.read_pod(ep_kind);
        r.read_pod(ep_step);
        r.read_pod(ep_len);
        r.read_pod(cur_m);
        r.read_pod(cur_c);
        r.read_pod(cur_sig);
        r.read_pod(noise_sd);
        r.read_pod(quiet_prob);
        r.read_pod(aversive_burst_rem);
        regime_override = r.read_str();

        uint32_t np = 0;
        r.read_pod(np);
        if (np > 1024) throw std::runtime_error("Invalid pend_echoes length");
        pend_echoes.resize(np);
        for (uint32_t i = 0; i < np; ++i) {
            r.read_pod(pend_echoes[i].arrive_tick);
            r.read_bytes(pend_echoes[i].x.data(), sizeof(float) * D_IN);
        }
        r.read_pod(fam_surp_ema);
        r.read_pod(novel_surp_ema);
        r.read_pod(rev_early_surp_ema);
        r.read_pod(rev_late_surp_ema);
        r.read_pod(fam_sig_ema);
        r.read_pod(novel_sig_ema);
        r.read_pod(fam_surp_n);
        r.read_pod(novel_surp_n);
        r.read_pod(rev_early_n);
        r.read_pod(rev_late_n);
        r.read_pod(fam_ticks);
        r.read_pod(fam_emits);
        r.read_pod(novel_ticks);
        r.read_pod(novel_emits);
        r.read_pod(rev_ticks);
        r.read_pod(rev_emits);
        r.read_pod(quiet_reg_ticks);
        r.read_pod(quiet_reg_emits);
    }
};

struct FullStateRComm {
    uint64_t seed = 228001;
    ExpressiveContinuumV2 agent{228001};
    WorldStateRComm world;
    std::set<std::string> processed_cmd_ids;

    void init(uint64_t s) {
        seed = s;
        agent = ExpressiveContinuumV2(s);
        world.init(s);
        processed_cmd_ids.clear();
    }

    std::vector<uint8_t> serialize_payload() const {
        ByteWriter w;
        w.write_pod(seed);
        {
            std::ostringstream oss(std::ios::binary);
            agent.serialize(oss);
            std::string ab = oss.str();
            w.write_str(ab);
        }
        world.serialize(w);
        w.write_str_set(processed_cmd_ids);
        return std::move(w.buf);
    }

    void deserialize_payload(const std::vector<uint8_t>& payload) {
        ByteReader r(payload.data(), payload.size());
        r.read_pod(seed);
        agent = ExpressiveContinuumV2(seed);
        {
            std::string ab = r.read_str();
            std::istringstream iss(ab, std::ios::binary);
            agent.deserialize(iss);
        }
        world.deserialize(r);
        r.read_str_set(processed_cmd_ids);
        if (r.remaining() != 0) {
            throw std::runtime_error("Checkpoint rejected: trailing unparsed payload bytes");
        }
        if (!agent.is_finite_state()) {
            throw std::runtime_error("Checkpoint rejected: non-finite ExpressiveContinuumV2 state");
        }
    }

    std::string compute_rng_sha256() const {
        std::ostringstream oss;
        oss << agent.rng << "|" << world.env_rng;
        std::string s = oss.str();
        return Sha256::hash_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    std::string compute_envelope_sha256() const {
        auto env = wrap_checkpoint_envelope(SC18_SUBSTRATE_RCOMM, serialize_payload());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

double compute_rcomm_weight_norm(const ExpressiveContinuumV2& a) {
    double s2 = 0.0;
    auto acc = [&](const std::vector<float>& v) {
        for (float x : v) s2 += static_cast<double>(x) * x;
    };
    acc(a.W_in); acc(a.W_gen); acc(a.W_attr_s); acc(a.W_rec_s);
    acc(a.W_sd); acc(a.W_dd); acc(a.w_sig);
    acc(a.W_cs_slow); acc(a.W_cs_fast);
    acc(a.W_cm_slow); acc(a.W_cm_fast);
    acc(a.W_cd_slow); acc(a.W_cd_fast);
    acc(a.W_h_attr); acc(a.W_eff_pred);
    return std::sqrt(s2);
}

double compute_vec_l2(const std::vector<float>& v) {
    double s2 = 0.0;
    for (float x : v) s2 += static_cast<double>(x) * x;
    return std::sqrt(s2);
}

double compute_rcomm_comm_weight_norm(const ExpressiveContinuumV2& a) {
    double s2 = 0.0;
    auto acc = [&](const std::vector<float>& v) {
        for (float x : v) s2 += static_cast<double>(x) * x;
    };
    acc(a.W_cs_slow); acc(a.W_cs_fast);
    acc(a.W_cm_slow); acc(a.W_cm_fast);
    acc(a.W_cd_slow); acc(a.W_cd_fast);
    acc(a.W_h_attr);
    return std::sqrt(s2);
}

double compute_rcomm_max_abs_act(const ExpressiveContinuumV2& a) {
    float mx = 0.0f;
    for (float x : a.r_ctx) mx = std::max(mx, std::fabs(x));
    for (float x : a.r_deep) mx = std::max(mx, std::fabs(x));
    for (float x : a.r_comm) mx = std::max(mx, std::fabs(x));
    return static_cast<double>(mx);
}

std::string format_telemetry_line(
    const FullStateRComm& st,
    const WorldStateRComm::TickOut& to,
    double active_sec,
    double wall_sec,
    int pending_cmds,
    const std::string& last_ckpt_id,
    bool finite_ok
) {
    float ctx_norm = norm_vec(st.agent.r_ctx.data(), D_SP);
    float deep_norm = norm_vec(st.agent.r_deep.data(), D_DEEP);
    float comm_norm = norm_vec(st.agent.r_comm.data(), D_COMM);

    double quiet_frac = (st.world.exper_ticks > 0)
        ? (static_cast<double>(st.world.quiet_ticks) / static_cast<double>(st.world.exper_ticks))
        : 0.0;
    double mean_act = 0.0;
    for (float x : st.agent.r_ctx) mean_act += x;
    for (float x : st.agent.r_deep) mean_act += x;
    for (float x : st.agent.r_comm) mean_act += x;
    mean_act /= static_cast<double>(D_SP + D_DEEP + D_COMM);
    double max_abs_act = compute_rcomm_max_abs_act(st.agent);
    double w_norm = compute_rcomm_weight_norm(st.agent);
    double mod_mean = 0.25 * (std::fabs(st.agent.m_vig) + std::fabs(st.agent.m_cur) +
                              std::fabs(st.agent.m_sat) + std::fabs(st.agent.m_avr));
    double mod_max = std::max({std::fabs(st.agent.m_vig), std::fabs(st.agent.m_cur),
                               std::fabs(st.agent.m_sat), std::fabs(st.agent.m_avr)});
    double w_gen_norm = compute_vec_l2(st.agent.W_gen);
    double w_eff_norm = compute_vec_l2(st.agent.W_eff_pred);
    double w_dd_norm = compute_vec_l2(st.agent.W_dd);
    double w_comm_norm = compute_rcomm_comm_weight_norm(st.agent);
    double quiet_emit_ratio = (st.world.total_emits > 0)
        ? (static_cast<double>(st.world.quiet_emits) / static_cast<double>(st.world.total_emits))
        : 0.0;
    double sens_emit_rate = (st.world.stim_ticks > 0)
        ? (static_cast<double>(st.world.sens_emits) / static_cast<double>(st.world.stim_ticks))
        : 0.0;
    double quiet_emit_rate = (st.world.quiet_ticks > 0)
        ? (static_cast<double>(st.world.quiet_emits) / static_cast<double>(st.world.quiet_ticks))
        : 0.0;
    double quiet_vs_active_rate_ratio = (sens_emit_rate > 1e-9) ? (quiet_emit_rate / sens_emit_rate) : 0.0;
    double fam_novel_surp_gap = (st.world.fam_surp_n > 0 && st.world.novel_surp_n > 0)
        ? (st.world.novel_surp_ema - st.world.fam_surp_ema)
        : 0.0;
    double rev_adapt_drop = (st.world.rev_early_n > 0 && st.world.rev_late_n > 0)
        ? (st.world.rev_early_surp_ema - st.world.rev_late_surp_ema)
        : 0.0;
    double fam_emit_rate = (st.world.fam_ticks > 0)
        ? (static_cast<double>(st.world.fam_emits) / static_cast<double>(st.world.fam_ticks)) : 0.0;
    double novel_emit_rate = (st.world.novel_ticks > 0)
        ? (static_cast<double>(st.world.novel_emits) / static_cast<double>(st.world.novel_ticks)) : 0.0;
    double quiet_reg_emit_rate = (st.world.quiet_reg_ticks > 0)
        ? (static_cast<double>(st.world.quiet_reg_emits) / static_cast<double>(st.world.quiet_reg_ticks)) : 0.0;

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
       << ",\"max_abs_act\":" << max_abs_act
       << ",\"finite_ok\":" << (finite_ok ? "true" : "false")
       << ",\"weight_norm\":" << w_norm
       << ",\"mod_summary\":{\"mean\":" << mod_mean << ",\"max\":" << mod_max << "}"
       << ",\"pending_cmds\":" << pending_cmds
       << ",\"last_ckpt_id\":";
    if (last_ckpt_id.empty()) os << "null";
    else os << "\"" << json_escape(last_ckpt_id) << "\"";
    os << ",\"exper_ticks\":" << st.world.exper_ticks
       << ",\"stim_ticks\":" << st.world.stim_ticks
       << ",\"quiet_ticks\":" << st.world.quiet_ticks
       << ",\"regime\":\"" << json_escape(to.regime_name) << "\""
       << ",\"hist_id\":" << st.world.hist_id
       << ",\"has_sens\":" << (to.has_sens ? "true" : "false")
       << ",\"emitted\":" << (to.st.emitted ? "true" : "false")
       << ",\"g_init\":" << to.st.g_init
       << ",\"v_comm\":" << st.agent.v_comm
       << ",\"ctx_norm\":" << ctx_norm
       << ",\"deep_norm\":" << deep_norm
       << ",\"comm_norm\":" << comm_norm
       << ",\"sig_curr\":" << st.agent.sig_curr
       << ",\"sens_surp\":" << st.agent.sens_surp
       << ",\"m_vig\":" << st.agent.m_vig
       << ",\"m_cur\":" << st.agent.m_cur
       << ",\"m_sat\":" << st.agent.m_sat
       << ",\"m_avr\":" << st.agent.m_avr
       << ",\"m_avr_slow\":" << st.agent.m_avr_slow
       << ",\"total_emits\":" << st.world.total_emits
       << ",\"sens_emits\":" << st.world.sens_emits
       << ",\"quiet_emits\":" << st.world.quiet_emits
       << ",\"quiet_emit_ratio\":" << quiet_emit_ratio
       << ",\"quiet_vs_active_rate_ratio\":" << quiet_vs_active_rate_ratio
       << ",\"eff_err\":" << st.agent.err_comm_ema_fast
       << ",\"eff_err_slow\":" << st.agent.err_comm_ema_slow
       << ",\"mat_comm\":" << st.agent.mat_comm
       << ",\"surp_ema\":" << st.agent.surp_ema
       << ",\"outcome_surp_ema\":" << st.agent.outcome_surp_ema
       << ",\"fam_surp_ema\":" << st.world.fam_surp_ema
       << ",\"novel_surp_ema\":" << st.world.novel_surp_ema
       << ",\"fam_novel_surp_gap\":" << fam_novel_surp_gap
       << ",\"rev_early_surp_ema\":" << st.world.rev_early_surp_ema
       << ",\"rev_late_surp_ema\":" << st.world.rev_late_surp_ema
       << ",\"rev_adapt_drop\":" << rev_adapt_drop
       << ",\"fam_sig_ema\":" << st.world.fam_sig_ema
       << ",\"novel_sig_ema\":" << st.world.novel_sig_ema
       << ",\"fam_emit_rate\":" << fam_emit_rate
       << ",\"novel_emit_rate\":" << novel_emit_rate
       << ",\"quiet_reg_emit_rate\":" << quiet_reg_emit_rate
       << ",\"surprise_shifts\":" << st.world.surprise_shifts
       << ",\"w_gen_norm\":" << w_gen_norm
       << ",\"w_eff_norm\":" << w_eff_norm
       << ",\"w_dd_norm\":" << w_dd_norm
       << ",\"w_comm_norm\":" << w_comm_norm
       << "}\n";
    return os.str();
}

std::string format_event_line(const FullStateRComm& st, const WorldStateRComm::TickOut& to) {
    std::ostringstream os;
    os << std::setprecision(7)
       << "{\"tick\":" << st.world.native_tick
       << ",\"regime\":\"" << json_escape(to.regime_name) << "\""
       << ",\"has_sens\":" << (to.has_sens ? "true" : "false")
       << ",\"v_comm\":" << to.st.g_init
       << ",\"v_comm_post_reset\":" << st.agent.v_comm
       << ",\"sig_curr\":" << st.agent.sig_curr
       << ",\"m_vig\":" << st.agent.m_vig
       << ",\"m_cur\":" << st.agent.m_cur
       << ",\"m_sat\":" << st.agent.m_sat
       << ",\"m_avr\":" << st.agent.m_avr
       << ",\"m_avr_slow\":" << st.agent.m_avr_slow
       << ",\"z_comm\":[";
    for (int i = 0; i < D_Z; ++i) {
        if (i > 0) os << ",";
        os << to.st.z_comm[i];
    }
    os << "]}\n";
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

    FullStateRComm st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto payload = load_and_verify_checkpoint_fail_closed(opt.resume_ckpt, SC18_SUBSTRATE_RCOMM, bin_sha);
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

    std::ofstream tel_ofs, evt_ofs;
    if (!opt.no_telemetry) {
        tel_ofs.open(ind_dir / "telemetry.jsonl", std::ios::app);
        evt_ofs.open(ind_dir / "events.jsonl", std::ios::app);
        if (!tel_ofs || !evt_ofs) throw std::runtime_error("Cannot open telemetry/events jsonl");
    }

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_hb = t_start;
    int64_t ticks_executed = 0;
    int64_t start_tick = st.world.native_tick;
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason = "";
    bool all_finite = st.agent.is_finite_state();

    write_status_json(ind_dir, meta, "running", st.world.native_tick, all_finite, last_ckpt_id, "");

    double ctx_norm_sum = 0.0, deep_norm_sum = 0.0, comm_norm_sum = 0.0;
    double ctx_norm_max = 0.0, deep_norm_max = 0.0;

    auto do_apply_steer = [&](const JsonVal& payload, std::string& err) -> bool {
        if (payload.type != JsonVal::Object) {
            err = "payload must be an object";
            return false;
        }
        if (payload.get_bool("clear_override", false)) {
            st.world.regime_override.clear();
            st.world.quiet_prob = 0.0f;
            st.world.noise_sd = 0.0f;
        }
        if (payload.has("regime_override")) {
            std::string ro = payload.get_str("regime_override");
            if (!ro.empty() && ro != "quiet" && ro != "familiar" && ro != "surprise" && ro != "novel") {
                err = "unsupported regime_override: " + ro;
                return false;
            }
            st.world.regime_override = ro;
            st.world.ep_step = 0;
            st.world.ep_len = 0;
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
        if (payload.get_bool("flip_reversal", false) || payload.get_bool("flip_hist", false)) {
            st.world.hist_id = 1 - st.world.hist_id;
            st.world.surprise_shifts++;
        }
        if (payload.get_bool("aversive_pulse", false)) {
            st.world.aversive_burst_rem = 4;
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto payload = st.serialize_payload();
        auto res = publish_atomic_checkpoint(
            ind_dir, meta, ckpt_seq++, SC18_SUBSTRATE_RCOMM, "NATIVE_R_COMM_V2",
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

        if ((st.world.native_tick % 64 == 0) || to.st.emitted) {
            if (!st.agent.is_finite_state()) {
                all_finite = false;
                write_status_json(ind_dir, meta, "faulted", st.world.native_tick, false, last_ckpt_id, "non_finite_state");
                std::cerr << "ERROR: non-finite state detected at tick " << st.world.native_tick << "\n";
                return 2;
            }
        }
        float cn = norm_vec(st.agent.r_ctx.data(), D_SP);
        float dn = norm_vec(st.agent.r_deep.data(), D_DEEP);
        float rn = norm_vec(st.agent.r_comm.data(), D_COMM);
        ctx_norm_sum += cn;
        deep_norm_sum += dn;
        comm_norm_sum += rn;
        ctx_norm_max = std::max(ctx_norm_max, static_cast<double>(cn));
        deep_norm_max = std::max(deep_norm_max, static_cast<double>(dn));

        if (!opt.no_telemetry) {
            if (to.st.emitted) {
                evt_ofs << format_event_line(st, to);
            }
            if (st.world.native_tick % opt.telemetry_interval == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                int p_cmds = count_pending_commands(ind_dir);
                tel_ofs << format_telemetry_line(st, to, el, el, p_cmds, last_ckpt_id, all_finite);
            }
        }

        if ((ticks_executed % 64) == 0) {
            poll_commands_dir(ind_dir, st.world.native_tick, opt.no_ckpt, st.processed_cmd_ids,
                              stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);
            if (!opt.no_telemetry) {
                tel_ofs.flush();
                evt_ofs.flush();
            }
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

    if (!st.agent.is_finite_state()) {
        all_finite = false;
        write_status_json(ind_dir, meta, "faulted", st.world.native_tick, false, last_ckpt_id, "non_finite_state");
        std::cerr << "ERROR: non-finite state detected at exit tick " << st.world.native_tick << "\n";
        return 2;
    }
    if (stop_reason.empty()) stop_reason = "completed";

    poll_commands_dir(ind_dir, st.world.native_tick, opt.no_ckpt, st.processed_cmd_ids,
                      stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);
    if (!opt.no_telemetry) {
        tel_ofs.flush();
        evt_ofs.flush();
    }

    CkptPublishResult final_ckpt;
    if (!opt.no_ckpt && stop_wants_ckpt) {
        final_ckpt = do_publish_ckpt(false, stop_reason);
    }
    write_status_json(ind_dir, meta, "stopped", st.world.native_tick, all_finite, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : st.compute_envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double tps = (wall_sec > 1e-9) ? (static_cast<double>(ticks_executed) / wall_sec) : 0.0;

    std::ostringstream summary;
    summary << std::fixed << std::setprecision(6)
            << "{"
            << "\"substrate\":\"NATIVE_R_COMM_V2\","
            << "\"substrate_id\":" << SC18_SUBSTRATE_RCOMM << ","
            << "\"seed\":" << st.seed << ","
            << "\"start_tick\":" << start_tick << ","
            << "\"end_tick\":" << st.world.native_tick << ","
            << "\"ticks_executed\":" << ticks_executed << ","
            << "\"wall_sec\":" << wall_sec << ","
            << "\"ticks_per_sec\":" << tps << ","
            << "\"finite_ok\":" << (all_finite ? "true" : "false") << ","
            << "\"ctx_norm_avg\":" << (ticks_executed > 0 ? ctx_norm_sum / ticks_executed : 0.0) << ","
            << "\"deep_norm_avg\":" << (ticks_executed > 0 ? deep_norm_sum / ticks_executed : 0.0) << ","
            << "\"comm_norm_avg\":" << (ticks_executed > 0 ? comm_norm_sum / ticks_executed : 0.0) << ","
            << "\"ctx_norm_max\":" << ctx_norm_max << ","
            << "\"deep_norm_max\":" << deep_norm_max << ","
            << "\"total_emits\":" << st.world.total_emits << ","
            << "\"sens_emits\":" << st.world.sens_emits << ","
            << "\"quiet_emits\":" << st.world.quiet_emits << ","
            << "\"quiet_ticks\":" << st.world.quiet_ticks << ","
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
                qopt.max_ticks = 60000;
            }
            if (qopt.individual_dir.empty()) {
                qopt.individual_dir = (std::filesystem::temp_directory_path() / ("so18_rcomm_qualify_" + std::to_string(::getpid()))).string();
            }
            return run_trajectory(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_common(argv[0], opt, "NATIVE_R_COMM_V2", true);
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_common(argv[0], opt, "NATIVE_R_COMM_V2", SC18_SUBSTRATE_SC12);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
