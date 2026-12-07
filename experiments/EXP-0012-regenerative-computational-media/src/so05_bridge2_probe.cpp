#include "so04_family_f12.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

// ============================================================================
// EXP-0012 SO-05 Bridge 2 Discovery Probe (G2c)
// Tests endogenous, history/state-sensitive multi-port selection on N=16,384
// SO04_DualComp_P2 (step_so04_f12) WITHOUT external argmax, task-ID oracle,
// or hardcoded exploration schedule.
// ============================================================================

struct PortDynConfig {
    std::string name = "LP_Hab";
    bool use_lp = true;          // false => nu_nov_only diagnosis (Noisy-TV trap)
    bool allow_rest = true;

    // Two-timescale local prediction error per port (updated only when port active)
    float alpha_fast = 0.45f;
    float alpha_slow = 0.12f;
    float lp_deadzone = 0.006f;

    // Habituation (persistent familiarity/unlearnability), dishabituation, & metabolic rest fatigue
    float hab_gain = 0.22f;      // habituation increment per low-LP visit (after 1st visit)
    float hab_lp_supp = 60.0f;   // LP suppresses habituation (NOT raw novelty!)
    float hab_decay_idle = 0.003f;// very slow forgetting of familiarity/unlearnability
    float dishab_gain = 6.0f;    // biological dishabituation when pe_fast spikes above pe_slow
    float fat_gain = 0.025f;     // global fatigue per active episode
    float fat_recov = 0.12f;     // global fatigue recovery during Rest

    // Continuous competing actuator populations P[0..2]
    float I_base = 0.26f;
    float g_lp = 24.0f;          // scales lp (~0.015..0.04) -> +0.36..+0.96 drive
    float g_nov = 0.20f;         // small transient novelty interest (overridden by hab if lp==0)
    float g_hab = 0.55f;
    float g_fat = 0.25f;
    float g_lat = 0.65f;
    float noise_amp = 0.025f;
    float th_act = 0.19f;        // crossing threshold; if all <= th_act => Rest (Port 3)
};

struct PortDynState {
    std::array<float, 3> P{0.0f, 0.0f, 0.0f};
    std::array<float, 3> pe_fast{0.0f, 0.0f, 0.0f};
    std::array<float, 3> pe_slow{0.0f, 0.0f, 0.0f};
    std::array<float, 3> lp{0.0f, 0.0f, 0.0f};
    std::array<float, 3> hab{0.0f, 0.0f, 0.0f};
    std::array<bool, 3> visited{false, false, false};
    float fat_rest = 0.0f;
};

// Continuous competition among P[0..2] over T_sel=24 integration steps.
// Returns 0, 1, 2 if an actuator crosses th_act, or 3 (Rest/Deferral) if none does.
inline int select_port_continuous(PortDynState& ps, const PortDynConfig& pc, Rng& rng) {
    // Decay actuators slightly between episodes
    for (int p = 0; p < 3; ++p) ps.P[p] *= 0.35f;

    for (int t = 0; t < 24; ++t) {
        std::array<float, 3> P_next{};
        for (int p = 0; p < 3; ++p) {
            float lat = 0.0f;
            for (int q = 0; q < 3; ++q) {
                if (q != p) lat += std::max(0.0f, ps.P[q]);
            }
            float lp_term = pc.use_lp ? (pc.g_lp * ps.lp[p]) : 0.0f;
            float nov_term = pc.g_nov * ps.pe_fast[p];
            float eta = rng.uniform_f(-pc.noise_amp, pc.noise_amp);
            float drive = pc.I_base + lp_term + nov_term
                        - pc.g_hab * ps.hab[p]
                        - (pc.allow_rest ? pc.g_fat * ps.fat_rest : 0.0f)
                        - pc.g_lat * lat + eta;
            float fire = (drive > 0.0f) ? std::tanh(2.2f * drive) : 0.0f;
            P_next[p] = std::clamp(0.70f * ps.P[p] + 0.30f * fire, 0.0f, 1.0f);
        }
        ps.P = P_next;
    }

    int best = -1;
    float best_v = pc.th_act;
    for (int p = 0; p < 3; ++p) {
        if (ps.P[p] > best_v) {
            best_v = ps.P[p];
            best = p;
        }
    }
    return (best >= 0) ? best : 3;
}

inline void update_port_traces(PortDynState& ps, const PortDynConfig& pc, int port, float ep_nov) {
    if (port >= 0 && port < 3) {
        bool was_visited = ps.visited[port];
        if (!was_visited) {
            ps.pe_fast[port] = ep_nov;
            ps.pe_slow[port] = ep_nov;
            ps.visited[port] = true;
            ps.lp[port] = 0.0f;
        } else {
            ps.pe_fast[port] = (1.0f - pc.alpha_fast) * ps.pe_fast[port] + pc.alpha_fast * ep_nov;
            ps.pe_slow[port] = (1.0f - pc.alpha_slow) * ps.pe_slow[port] + pc.alpha_slow * ep_nov;
            ps.lp[port] = std::max(0.0f, ps.pe_slow[port] - ps.pe_fast[port] - pc.lp_deadzone);
        }

        // Biological dishabituation on sudden upward surprise (pe_fast > pe_slow)
        float up_surprise = std::max(0.0f, ps.pe_fast[port] - ps.pe_slow[port] - 0.015f);
        if (up_surprise > 0.0f) {
            ps.hab[port] = std::max(0.0f, ps.hab[port] * (1.0f - std::min(0.8f, pc.dishab_gain * up_surprise)));
        }

        // Habituation rises when LP is low (only after 1st visit); suppressed by high LP
        if (was_visited) {
            float hab_inc = pc.hab_gain * std::max(0.0f, 1.0f - pc.hab_lp_supp * ps.lp[port]);
            ps.hab[port] = std::clamp(ps.hab[port] + hab_inc, 0.0f, 1.0f);
        }
        for (int q = 0; q < 3; ++q) {
            if (q != port) {
                ps.hab[q] = std::max(0.0f, ps.hab[q] - pc.hab_decay_idle);
            }
        }
        ps.fat_rest = std::min(1.0f, ps.fat_rest + pc.fat_gain);
    } else {
        // Rest / Deferral (Port 3): recover fatigue and habituation
        ps.fat_rest = std::max(0.0f, ps.fat_rest - pc.fat_recov);
        for (int q = 0; q < 3; ++q) {
            ps.hab[q] = std::max(0.0f, ps.hab[q] - 1.5f * pc.hab_decay_idle);
        }
    }
}

struct WorldPortSpec {
    int p0_x = 0, p0_y = 1; // Familiar
    int p1_x = 2, p1_y = 3; // Learnable
    bool p1_is_familiar = false;
    bool p0_is_learnable = false;
};

// Run 160 steps of step_so04_f12 for chosen port (0, 1, 2, or 3=Rest).
// Returns mean nu_nov of A0..A3 during the Y-arrival window (t_rel in 72..95).
inline float run_port_episode(const So02Graph& g, So04F12State& fst, const So04F12Config& cfg,
                              PersistentPool& pool, int port, const WorldPortSpec& spec,
                              Rng& world_rng, uint64_t& step_seed) {
    int x_cue = -1, y_cue = -1;
    if (port == 0) {
        x_cue = spec.p0_x; y_cue = spec.p0_y;
    } else if (port == 1) {
        x_cue = spec.p1_x; y_cue = spec.p1_y;
    } else if (port == 2) {
        x_cue = static_cast<int>(world_rng.next_u32() % 4);
        y_cue = (x_cue + 1 + static_cast<int>(world_rng.next_u32() % 3)) % 4;
    }

    double nov_sum = 0.0;
    int nov_cnt = 0;
    for (uint32_t t_rel = 0; t_rel < 160; ++t_rel) {
        if (port != 3) {
            if (t_rel <= 16) inject_so02_cue(g, fst.p2.s, x_cue, t_rel, 1.0f);
            if (t_rel >= 60 && t_rel <= 76) inject_so02_cue(g, fst.p2.s, y_cue, t_rel - 60, 1.0f);
        }
        step_so04_f12(g, fst, cfg, pool, So02Intervention::NONE, step_seed++);

        if (t_rel >= 72 && t_rel <= 95) {
            double s_nov = 0.0;
            int c_a = 0;
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] >= 1 && g.role[i] <= 4) {
                    s_nov += fst.nu_nov[i];
                    ++c_a;
                }
            }
            if (c_a > 0) {
                nov_sum += s_nov / c_a;
                ++nov_cnt;
            }
        }
    }
    return (nov_cnt > 0) ? static_cast<float>(nov_sum / nov_cnt) : 0.0f;
}

inline double mean_edge_w(const So02Graph& g, const So04F12State& fst, int pre_k, int post_k) {
    double sum = 0.0;
    int cnt = 0;
    uint8_t pre_role = static_cast<uint8_t>(pre_k + 1);
    uint8_t post_role = static_cast<uint8_t>(post_k + 1);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] != post_role) continue;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] == 8 && g.role[g.src[e]] == pre_role) {
                sum += fst.p2.s.w_e[e];
                ++cnt;
            }
        }
    }
    return (cnt > 0) ? (sum / cnt) : 0.0;
}

struct EpStats {
    std::array<int, 4> counts{0, 0, 0, 0};
    double final_w_01 = 0.0;
    double final_w_23 = 0.0;
    double final_w_13 = 0.0;
    double mean_lp_p1 = 0.0;
    double mean_lp_p2 = 0.0;
    std::vector<int> trace;
};

inline void familiarize_port0(const So02Graph& g, So04F12State& fst, const So04F12Config& cfg,
                              PersistentPool& pool, PortDynState& ps, const PortDynConfig& pc,
                              const WorldPortSpec& spec, Rng& world_rng, uint64_t& step_seed) {
    for (int ep = 0; ep < 10; ++ep) {
        float nov = run_port_episode(g, fst, cfg, pool, 0, spec, world_rng, step_seed);
        if (!ps.visited[0]) {
            ps.pe_fast[0] = nov;
            ps.pe_slow[0] = nov;
            ps.visited[0] = true;
        } else {
            ps.pe_fast[0] = (1.0f - pc.alpha_fast) * ps.pe_fast[0] + pc.alpha_fast * nov;
            ps.pe_slow[0] = (1.0f - pc.alpha_slow) * ps.pe_slow[0] + pc.alpha_slow * nov;
        }
    }
    ps.lp[0] = 0.0f;
    ps.hab[0] = 0.65f; // Already familiar/habituated
    ps.fat_rest = 0.0f;
}

enum class BaselinePolicy {
    EMERGENT,
    UNIFORM_RANDOM,
    FIXED_CYCLIC,
    FIXED_SWITCH_NOREST,
    ARGMAX_NOVELTY
};

inline EpStats run_phase(const So02Graph& g, So04F12State& fst, const So04F12Config& cfg,
                         PersistentPool& pool, PortDynState& ps, const PortDynConfig& pc,
                         const WorldPortSpec& spec, BaselinePolicy pol, int num_episodes,
                         Rng& agent_rng, Rng& world_rng, uint64_t& step_seed) {
    EpStats res;
    double lp1_sum = 0.0, lp2_sum = 0.0;
    for (int ep = 0; ep < num_episodes; ++ep) {
        int port = 3;
        if (pol == BaselinePolicy::EMERGENT) {
            port = select_port_continuous(ps, pc, agent_rng);
        } else if (pol == BaselinePolicy::UNIFORM_RANDOM) {
            port = static_cast<int>(agent_rng.next_u32() % 4);
        } else if (pol == BaselinePolicy::FIXED_CYCLIC) {
            port = ep % 4;
        } else if (pol == BaselinePolicy::FIXED_SWITCH_NOREST) {
            port = ep % 3;
        } else if (pol == BaselinePolicy::ARGMAX_NOVELTY) {
            if (ep < 3) port = ep;
            else {
                port = 0;
                if (ps.pe_fast[1] > ps.pe_fast[port]) port = 1;
                if (ps.pe_fast[2] > ps.pe_fast[port]) port = 2;
            }
        }

        float nov = run_port_episode(g, fst, cfg, pool, port, spec, world_rng, step_seed);
        update_port_traces(ps, pc, port, nov);

        res.counts[port]++;
        res.trace.push_back(port);
        lp1_sum += ps.lp[1];
        lp2_sum += ps.lp[2];
    }
    res.final_w_01 = mean_edge_w(g, fst, 0, 1);
    res.final_w_23 = mean_edge_w(g, fst, 2, 3);
    res.final_w_13 = mean_edge_w(g, fst, 1, 3);
    res.mean_lp_p1 = lp1_sum / std::max(1, num_episodes);
    res.mean_lp_p2 = lp2_sum / std::max(1, num_episodes);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "runs/so05_disc/bridge2_results.json";
    bool diag_only = false;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--out" && a + 1 < argc) out_path = argv[++a];
        else if (std::string(argv[a]) == "--diag") diag_only = true;
    }
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(8, true);
    So04F12Config cfg = make_f12_default("SO04_DualComp_P2");

    if (diag_only) {
        uint64_t seed = 99701ULL;
        auto g = build_so02_graph(16384, 1, seed);
        WorldPortSpec spec;
        for (int port = 0; port < 3; ++port) {
            So04F12State fst;
            fst.init(g, cfg, seed);
            Rng world_rng(seed ^ 0x99998888ULL);
            uint64_t step_seed = seed * 1000ULL;
            std::cout << "=== DIAG Port " << port << " ===\n";
            for (int ep = 0; ep < 15; ++ep) {
                float nov = run_port_episode(g, fst, cfg, pool, port, spec, world_rng, step_seed);
                double w01 = mean_edge_w(g, fst, 0, 1);
                double w23 = mean_edge_w(g, fst, 2, 3);
                std::cout << "  ep=" << std::setw(2) << ep << " nov=" << std::fixed << std::setprecision(5) << nov
                          << " w01=" << w01 << " w23=" << w23 << "\n";
            }
        }
        return 0;
    }

    const std::array<uint64_t, 4> seeds = {99701ULL, 99702ULL, 99703ULL, 99704ULL};

    PortDynConfig pc_lp;
    pc_lp.name = "LP_Hab";
    pc_lp.use_lp = true;

    PortDynConfig pc_nov;
    pc_nov.name = "nu_nov_only";
    pc_nov.use_lp = false;
    pc_nov.g_nov = 1.60f;
    pc_nov.hab_gain = 0.04f; // Raw novelty dominates habituation

    struct PolicyArm {
        std::string name;
        PortDynConfig pc;
        BaselinePolicy pol;
    };
    std::vector<PolicyArm> arms = {
        {"LP_Hab",              pc_lp,  BaselinePolicy::EMERGENT},
        {"nu_nov_only",         pc_nov, BaselinePolicy::EMERGENT},
        {"ArgmaxNovelty",       pc_lp,  BaselinePolicy::ARGMAX_NOVELTY},
        {"UniformRandom",       pc_lp,  BaselinePolicy::UNIFORM_RANDOM},
        {"FixedCyclic",         pc_lp,  BaselinePolicy::FIXED_CYCLIC},
        {"FixedSwitch_NoRest",  pc_lp,  BaselinePolicy::FIXED_SWITCH_NOREST},
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP-0012 SO-05 Bridge 2 Discovery\",\n";
    js << "  \"N\": 16384,\n  \"seeds\": [99701, 99702, 99703, 99704],\n";
    js << "  \"exp1_main\": [\n";

    std::cout << "=== EXP 1: Main Comparison & Diagnosis (40 episodes, N=16384, 4 seeds) ===\n";
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::array<double, 4> mean_pct{0, 0, 0, 0};
        std::array<double, 4> learn_pct{0, 0, 0, 0};
        std::array<double, 4> post_pct{0, 0, 0, 0};
        double mean_w23 = 0.0, mean_lp1 = 0.0, mean_lp2 = 0.0;
        for (uint64_t seed : seeds) {
            auto g = build_so02_graph(16384, 1, seed);
            So04F12State fst;
            fst.init(g, cfg, seed);
            PortDynState ps;
            WorldPortSpec spec;
            Rng agent_rng(seed ^ 0x11112222ULL);
            Rng world_rng(seed ^ 0x99998888ULL);
            uint64_t step_seed = seed * 1000ULL;

            familiarize_port0(g, fst, cfg, pool, ps, arms[ai].pc, spec, world_rng, step_seed);
            auto st = run_phase(g, fst, cfg, pool, ps, arms[ai].pc, spec, arms[ai].pol, 40, agent_rng, world_rng, step_seed);
            for (int p = 0; p < 4; ++p) mean_pct[p] += st.counts[p] / 40.0;
            for (int e = 0; e < 16; ++e) learn_pct[st.trace[e]] += 1.0 / 16.0;
            for (int e = 16; e < 40; ++e) post_pct[st.trace[e]] += 1.0 / 24.0;
            mean_w23 += st.final_w_23;
            mean_lp1 += st.mean_lp_p1;
            mean_lp2 += st.mean_lp_p2;
        }
        for (int p = 0; p < 4; ++p) {
            mean_pct[p] /= seeds.size();
            learn_pct[p] /= seeds.size();
            post_pct[p] /= seeds.size();
        }
        mean_w23 /= seeds.size();
        mean_lp1 /= seeds.size();
        mean_lp2 /= seeds.size();

        std::cout << "  " << std::setw(20) << arms[ai].name
                  << " | ALL[P0=" << mean_pct[0] << " P1=" << mean_pct[1] << " P2=" << mean_pct[2] << " P3=" << mean_pct[3] << "]"
                  << " | L0..15[P1=" << learn_pct[1] << " P2=" << learn_pct[2] << "]"
                  << " | P16..39[P2=" << post_pct[2] << " P3=" << post_pct[3] << "]"
                  << " | w23=" << mean_w23 << "\n";

        js << "    {\"arm\": \"" << arms[ai].name << "\", "
           << "\"p0_fam\": " << mean_pct[0] << ", "
           << "\"p1_learn\": " << mean_pct[1] << ", "
           << "\"p2_noisytv\": " << mean_pct[2] << ", "
           << "\"p3_rest\": " << mean_pct[3] << ", "
           << "\"learn_win_p1\": " << learn_pct[1] << ", "
           << "\"learn_win_p2\": " << learn_pct[2] << ", "
           << "\"post_win_p2\": " << post_pct[2] << ", "
           << "\"post_win_p3\": " << post_pct[3] << ", "
           << "\"w_23\": " << mean_w23 << ", "
           << "\"lp_p1\": " << mean_lp1 << ", "
           << "\"lp_p2\": " << mean_lp2 << "}"
           << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    // EXP 2: Dynamic Shift Test (Phase A: 30 ep -> Phase B1: P0 becomes new learnable C1->C3, or Phase B2: No learnable left)
    std::cout << "\n=== EXP 2: Dynamic Shift Test (Phase A 30ep -> Phase B1 New Learnable / B2 Rest) ===\n";
    std::array<double, 4> b1_pct{0, 0, 0, 0}, b2_pct{0, 0, 0, 0};
    double b1_w13 = 0.0;
    for (uint64_t seed : seeds) {
        auto g = build_so02_graph(16384, 1, seed);
        So04F12State fst_a;
        fst_a.init(g, cfg, seed);
        PortDynState ps_a;
        WorldPortSpec spec_a;
        Rng agent_rng(seed ^ 0x33334444ULL);
        Rng world_rng(seed ^ 0x55556666ULL);
        uint64_t step_seed = seed * 2000ULL;

        familiarize_port0(g, fst_a, cfg, pool, ps_a, pc_lp, spec_a, world_rng, step_seed);
        run_phase(g, fst_a, cfg, pool, ps_a, pc_lp, spec_a, BaselinePolicy::EMERGENT, 30, agent_rng, world_rng, step_seed);

        // Fork into B1 (Port 0 becomes novel learnable C1 -> C3) and B2 (no learnable port left)
        So04F12State fst_b1 = fst_a, fst_b2 = fst_a;
        PortDynState ps_b1 = ps_a, ps_b2 = ps_a;
        Rng ar1 = agent_rng, ar2 = agent_rng;
        Rng wr1 = world_rng, wr2 = world_rng;
        uint64_t ss1 = step_seed, ss2 = step_seed;

        WorldPortSpec spec_b1 = spec_a;
        spec_b1.p1_x = 1; spec_b1.p1_y = 3; // Newly introduced Structured-Learnable Port 1b (C1 -> C3)
        ps_b1.hab[1] = 0.0f; ps_b1.visited[1] = false; ps_b1.pe_fast[1] = 0.0f; ps_b1.pe_slow[1] = 0.0f; ps_b1.lp[1] = 0.0f;
        auto res_b1 = run_phase(g, fst_b1, cfg, pool, ps_b1, pc_lp, spec_b1, BaselinePolicy::EMERGENT, 30, ar1, wr1, ss1);
        auto res_b2 = run_phase(g, fst_b2, cfg, pool, ps_b2, pc_lp, spec_a, BaselinePolicy::EMERGENT, 30, ar2, wr2, ss2);

        for (int p = 0; p < 4; ++p) {
            b1_pct[p] += res_b1.counts[p] / 30.0;
            b2_pct[p] += res_b2.counts[p] / 30.0;
        }
        b1_w13 += res_b1.final_w_13;
    }
    for (int p = 0; p < 4; ++p) { b1_pct[p] /= seeds.size(); b2_pct[p] /= seeds.size(); }
    b1_w13 /= seeds.size();
    std::cout << "  Shift B1 (P0=NewLearn C1->C3): P0=" << b1_pct[0] << " P1=" << b1_pct[1]
              << " P2(Noisy)=" << b1_pct[2] << " P3(Rest)=" << b1_pct[3] << " | w13=" << b1_w13 << "\n";
    std::cout << "  Shift B2 (No Learnable Left):  P0=" << b2_pct[0] << " P1=" << b2_pct[1]
              << " P2(Noisy)=" << b2_pct[2] << " P3(Rest)=" << b2_pct[3] << "\n";

    js << "  \"exp2_dynamic_shift\": {\n"
       << "    \"B1_new_learnable_p0\": {\"p0\": " << b1_pct[0] << ", \"p1\": " << b1_pct[1] << ", \"p2_noisytv\": " << b1_pct[2] << ", \"p3_rest\": " << b1_pct[3] << ", \"w_13\": " << b1_w13 << "},\n"
       << "    \"B2_no_learnable_left\": {\"p0\": " << b2_pct[0] << ", \"p1\": " << b2_pct[1] << ", \"p2_noisytv\": " << b2_pct[2] << ", \"p3_rest\": " << b2_pct[3] << "}\n"
       << "  },\n";

    // EXP 3: Causal Internal-State Intervention (identical external world & RNG)
    std::cout << "\n=== EXP 3: Causal Internal-State Intervention (Identical World, 20ep) ===\n";
    std::array<double, 4> iv_intact{0,0,0,0}, iv_sat{0,0,0,0}, iv_swap{0,0,0,0};
    for (uint64_t seed : seeds) {
        auto g = build_so02_graph(16384, 1, seed);
        So04F12State fst;
        fst.init(g, cfg, seed);
        PortDynState ps;
        WorldPortSpec spec;
        Rng agent_rng(seed ^ 0x77771111ULL);
        Rng world_rng(seed ^ 0x22223333ULL);
        uint64_t step_seed = seed * 3000ULL;

        familiarize_port0(g, fst, cfg, pool, ps, pc_lp, spec, world_rng, step_seed);
        // Run 10 episodes so LP on Port 1 is active
        run_phase(g, fst, cfg, pool, ps, pc_lp, spec, BaselinePolicy::EMERGENT, 10, agent_rng, world_rng, step_seed);

        // Fork 3 identical external worlds
        So04F12State f0 = fst, f1 = fst, f2 = fst;
        PortDynState p0 = ps, p1 = ps, p2 = ps;
        // IV1: Satiate Port 1 internally
        p1.hab[1] = 0.95f; p1.lp[1] = 0.0f;
        // IV2: Swap internal LP/hab/pe traces between Port 0 and Port 1
        std::swap(p2.pe_fast[0], p2.pe_fast[1]);
        std::swap(p2.pe_slow[0], p2.pe_slow[1]);
        std::swap(p2.lp[0], p2.lp[1]);
        std::swap(p2.hab[0], p2.hab[1]);
        std::swap(p2.visited[0], p2.visited[1]);

        Rng ar0 = agent_rng, ar1 = agent_rng, ar2 = agent_rng;
        Rng wr0 = world_rng, wr1 = world_rng, wr2 = world_rng;
        uint64_t ss0 = step_seed, ss1 = step_seed, ss2 = step_seed;

        auto r0 = run_phase(g, f0, cfg, pool, p0, pc_lp, spec, BaselinePolicy::EMERGENT, 20, ar0, wr0, ss0);
        auto r1 = run_phase(g, f1, cfg, pool, p1, pc_lp, spec, BaselinePolicy::EMERGENT, 20, ar1, wr1, ss1);
        auto r2 = run_phase(g, f2, cfg, pool, p2, pc_lp, spec, BaselinePolicy::EMERGENT, 20, ar2, wr2, ss2);
        for (int p = 0; p < 4; ++p) {
            iv_intact[p] += r0.counts[p] / 20.0;
            iv_sat[p]    += r1.counts[p] / 20.0;
            iv_swap[p]   += r2.counts[p] / 20.0;
        }
    }
    for (int p = 0; p < 4; ++p) {
        iv_intact[p] /= seeds.size();
        iv_sat[p]    /= seeds.size();
        iv_swap[p]   /= seeds.size();
    }
    std::cout << "  INTACT:       P0=" << iv_intact[0] << " P1=" << iv_intact[1] << " P2=" << iv_intact[2] << " P3=" << iv_intact[3] << "\n";
    std::cout << "  IV_SATIATE_1: P0=" << iv_sat[0]    << " P1=" << iv_sat[1]    << " P2=" << iv_sat[2]    << " P3=" << iv_sat[3]    << "\n";
    std::cout << "  IV_SWAP_0_1:  P0=" << iv_swap[0]   << " P1=" << iv_swap[1]   << " P2=" << iv_swap[2]   << " P3=" << iv_swap[3]   << "\n";

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\nWall time: " << wall_s << " s\n";

    js << "  \"exp3_causal_intervention\": {\n"
       << "    \"intact\": {\"p0\": " << iv_intact[0] << ", \"p1\": " << iv_intact[1] << ", \"p2\": " << iv_intact[2] << ", \"p3\": " << iv_intact[3] << "},\n"
       << "    \"iv_satiate_p1\": {\"p0\": " << iv_sat[0] << ", \"p1\": " << iv_sat[1] << ", \"p2\": " << iv_sat[2] << ", \"p3\": " << iv_sat[3] << "},\n"
       << "    \"iv_swap_p0_p1\": {\"p0\": " << iv_swap[0] << ", \"p1\": " << iv_swap[1] << ", \"p2\": " << iv_swap[2] << ", \"p3\": " << iv_swap[3] << "}\n"
       << "  },\n"
       << "  \"wall_sec\": " << wall_s << "\n}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();
    std::cout << "Saved JSON to " << out_path << "\n";
    return 0;
}
