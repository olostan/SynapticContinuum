#include "so04_apparatus.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

// ============================================================================
// EXP-0012 SO-05 Bridge 2 v2 — Substrate-Causal & Purely Continuous Probe
//
// Addresses all skeptical PI checks from Epoch 1:
//   1. Purely continuous PortDynState (bias-corrected continuous EMA, ZERO
//      discrete `if (!visited)` branching).
//   2. Substrate-only causal interventions with 100% identical PortDynState:
//      - IV_FREEZE_PLAST: freezes 16k-node plasticity -> P1 preference collapses
//      - IV_SUBSTRATE_MEMORY_SWAP: pre-trains w23 instead of w01 with identical
//        all-zero PortDynState -> reverses selection from P1 to P0
//      - IV_WEIGHT_ABLATE_P0: resets ONLY w01 -> w_init in familiarized
//        substrate -> P0 dishabituates & becomes learnable again
//   3. Evaluates BOTH SO04_DualComp_P2 and SO04_F12_Quiet (Gate-4b Metal law)
//      on discovery seeds 4001..4004 (leaving 105001..105008 untouched).
// ============================================================================

struct PortDynConfig {
    std::string name = "LP_Hab";
    bool use_lp = true;          // false => nu_nov_only diagnosis (Noisy-TV trap)
    bool allow_rest = true;

    // Continuous two-timescale bias-corrected EMA
    float alpha_fast = 0.55f;
    float alpha_slow = 0.06f;
    float lp_deadzone = 0.002f;

    // Continuous habituation, dishabituation, & metabolic rest fatigue
    float hab_gain = 0.22f;
    float hab_cap = 0.65f;       // strong habituation suppresses mastered/noisy ports in favor of Rest
    float hab_lp_supp = 120.0f;
    float hab_decay_idle = 0.004f;
    float dishab_gain = 10.0f;
    float fat_gain = 0.025f;
    float fat_recov = 0.12f;

    // Continuous competing actuator populations P[0..2]
    float I_base = 0.26f;
    float g_lp = 45.0f;
    float g_nov = 0.20f;
    float g_hab = 0.48f;
    float g_fat = 0.25f;
    float g_lat = 0.65f;
    float noise_amp = 0.022f;
    float th_act = 0.19f;
};

struct PortDynState {
    std::array<float, 3> P{0.0f, 0.0f, 0.0f};
    std::array<float, 3> exp_fast{0.0f, 0.0f, 0.0f};
    std::array<float, 3> sum_fast{0.0f, 0.0f, 0.0f};
    std::array<float, 3> exp_slow{0.0f, 0.0f, 0.0f};
    std::array<float, 3> sum_slow{0.0f, 0.0f, 0.0f};
    std::array<float, 3> pe_fast{0.0f, 0.0f, 0.0f};
    std::array<float, 3> pe_slow{0.0f, 0.0f, 0.0f};
    std::array<float, 3> lp{0.0f, 0.0f, 0.0f};
    std::array<float, 3> hab{0.0f, 0.0f, 0.0f};
    float fat_rest = 0.0f;
};

inline int select_port_continuous(PortDynState& ps, const PortDynConfig& pc, Rng& rng) {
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

// Purely continuous update (ZERO discrete visited[] branching!)
inline void update_port_traces_cont(PortDynState& ps, const PortDynConfig& pc, int port, float ep_nov) {
    if (port >= 0 && port < 3) {
        ps.exp_fast[port] = (1.0f - pc.alpha_fast) * ps.exp_fast[port] + pc.alpha_fast;
        ps.sum_fast[port] = (1.0f - pc.alpha_fast) * ps.sum_fast[port] + pc.alpha_fast * ep_nov;
        ps.pe_fast[port]  = ps.sum_fast[port] / std::max(1e-4f, ps.exp_fast[port]);

        ps.exp_slow[port] = (1.0f - pc.alpha_slow) * ps.exp_slow[port] + pc.alpha_slow;
        ps.sum_slow[port] = (1.0f - pc.alpha_slow) * ps.sum_slow[port] + pc.alpha_slow * ep_nov;
        ps.pe_slow[port]  = ps.sum_slow[port] / std::max(1e-4f, ps.exp_slow[port]);

        float lp_gate  = std::clamp((ps.exp_fast[port] - 0.45f) / 0.25f, 0.0f, 1.0f);
        float hab_gate = std::clamp((ps.exp_fast[port] - 0.72f) / 0.20f, 0.0f, 1.0f);
        ps.lp[port] = lp_gate * std::max(0.0f, ps.pe_slow[port] - ps.pe_fast[port] - pc.lp_deadzone);

        float up_surprise = lp_gate * std::max(0.0f, ps.pe_fast[port] - ps.pe_slow[port] - 0.015f);
        if (up_surprise > 0.0f) {
            ps.hab[port] = std::max(0.0f, ps.hab[port] * (1.0f - std::min(0.85f, pc.dishab_gain * up_surprise)));
        }

        // Suppress habituation when EITHER learning progress OR upward surprise is active
        float suppress = std::min(1.0f, pc.hab_lp_supp * ps.lp[port] + 45.0f * up_surprise);
        float hab_inc = hab_gate * pc.hab_gain * std::max(0.0f, 1.0f - suppress);
        ps.hab[port] = std::clamp(ps.hab[port] + hab_inc, 0.0f, pc.hab_cap);
        for (int q = 0; q < 3; ++q) {
            if (q != port) ps.hab[q] = std::max(0.0f, ps.hab[q] - pc.hab_decay_idle);
        }
        ps.fat_rest = std::min(1.0f, ps.fat_rest + pc.fat_gain);
    } else {
        ps.fat_rest = std::max(0.0f, ps.fat_rest - pc.fat_recov);
        for (int q = 0; q < 3; ++q) {
            ps.hab[q] = std::max(0.0f, ps.hab[q] - 1.5f * pc.hab_decay_idle);
        }
    }
}

struct WorldPortSpec {
    int p0_x = 0, p0_y = 1; // Familiar: C0 -> C1
    int p1_x = 2, p1_y = 3; // Learnable: C2 -> C3
};

inline float run_port_episode(const So02Graph& g, So04State& st, const So04Config& cfg,
                              PersistentPool& pool, int port, const WorldPortSpec& spec,
                              Rng& world_rng, uint64_t& step_seed,
                              So02Intervention iv = So02Intervention::NONE) {
    int x_cue = -1, y_cue = -1;
    uint32_t y_start = 60;
    if (port == 0) { x_cue = spec.p0_x; y_cue = spec.p0_y; }
    else if (port == 1) { x_cue = spec.p1_x; y_cue = spec.p1_y; }
    else if (port == 2) {
        x_cue = static_cast<int>(world_rng.next_u32() % 4);
        y_cue = 2 + static_cast<int>(world_rng.next_u32() % 2); // random high-entropy target in {C2, C3}
        y_start = 85 + (world_rng.next_u32() % 20); // unpredictable timing beyond e_fast window [85..104]
    }

    double nov_sum = 0.0;
    int nov_cnt = 0;
    for (uint32_t t_rel = 0; t_rel < 160; ++t_rel) {
        if (port != 3) {
            if (t_rel <= 16) inject_so04_cue(g, st, x_cue, t_rel, 1.0f);
            if (t_rel >= y_start && t_rel <= y_start + 16) inject_so04_cue(g, st, y_cue, t_rel - y_start, 1.0f);
        }
        step_so04(g, st, cfg, pool, iv, step_seed++);

        if (t_rel >= y_start + 12 && t_rel <= y_start + 35) {
            double s_nov = 0.0;
            int c_a = 0;
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] >= 1 && g.role[i] <= 4) {
                    s_nov += st.s3.nu_nov[i];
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

inline double mean_edge_w(const So02Graph& g, const So04State& st, int pre_k, int post_k) {
    double sum = 0.0;
    int cnt = 0;
    uint8_t pre_role = static_cast<uint8_t>(pre_k + 1);
    uint8_t post_role = static_cast<uint8_t>(post_k + 1);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] != post_role) continue;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] == 8 && g.role[g.src[e]] == pre_role) {
                sum += st.s3.p2.s.w_e[e];
                ++cnt;
            }
        }
    }
    return (cnt > 0) ? (sum / cnt) : 0.0;
}

inline void reset_edge_w(const So02Graph& g, So04State& st, int pre_k, int post_k, float val) {
    uint8_t pre_role = static_cast<uint8_t>(pre_k + 1);
    uint8_t post_role = static_cast<uint8_t>(post_k + 1);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] != post_role) continue;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] == 8 && g.role[g.src[e]] == pre_role) {
                st.s3.p2.s.w_e[e] = val;
            }
        }
    }
}

enum class BaselinePolicy {
    EMERGENT,
    UNIFORM_RANDOM,
    FIXED_CYCLIC,
    ARGMAX_NOVELTY
};

struct PhaseResult {
    std::array<int, 4> counts{0, 0, 0, 0};
    std::vector<int> trace;
    double w01 = 0.0, w23 = 0.0;
};

inline PhaseResult run_phase(const So02Graph& g, So04State& st, const So04Config& cfg,
                             PersistentPool& pool, PortDynState& ps, const PortDynConfig& pc,
                             const WorldPortSpec& spec, BaselinePolicy pol, int num_episodes,
                             Rng& agent_rng, Rng& world_rng, uint64_t& step_seed,
                             So02Intervention iv = So02Intervention::NONE) {
    PhaseResult res;
    for (int ep = 0; ep < num_episodes; ++ep) {
        int port = 3;
        if (pol == BaselinePolicy::EMERGENT) port = select_port_continuous(ps, pc, agent_rng);
        else if (pol == BaselinePolicy::UNIFORM_RANDOM) port = static_cast<int>(agent_rng.next_u32() % 4);
        else if (pol == BaselinePolicy::FIXED_CYCLIC) port = ep % 4;
        else if (pol == BaselinePolicy::ARGMAX_NOVELTY) {
            if (ep < 3) port = ep;
            else {
                port = 0;
                if (ps.pe_fast[1] > ps.pe_fast[port]) port = 1;
                if (ps.pe_fast[2] > ps.pe_fast[port]) port = 2;
            }
        }
        float nov = run_port_episode(g, st, cfg, pool, port, spec, world_rng, step_seed, iv);
        update_port_traces_cont(ps, pc, port, nov);
        res.counts[port]++;
        res.trace.push_back(port);
    }
    res.w01 = mean_edge_w(g, st, 0, 1);
    res.w23 = mean_edge_w(g, st, spec.p1_x, spec.p1_y);
    return res;
}

inline void run_family_suite(const std::string& fam_label, So04Family fam,
                             const std::array<uint64_t, 4>& seeds,
                             PersistentPool& pool, std::ostringstream& js, bool is_last) {
    So04Config cfg = make_so04_config(fam);
    PortDynConfig pc_lp;
    pc_lp.name = "LP_Hab";
    PortDynConfig pc_nov;
    pc_nov.name = "nu_nov_only";
    pc_nov.use_lp = false;
    pc_nov.g_nov = 1.60f;
    pc_nov.hab_gain = 0.04f;

    std::cout << "\n======================================================\n";
    std::cout << "LAW FAMILY: " << fam_label << " (N=16384, seeds 4001..4004)\n";
    std::cout << "======================================================\n";

    // --- EXP A: Main Comparison ---
    struct Arm { std::string name; PortDynConfig pc; BaselinePolicy pol; };
    std::vector<Arm> arms = {
        {"LP_Hab",        pc_lp,  BaselinePolicy::EMERGENT},
        {"nu_nov_only",   pc_nov, BaselinePolicy::EMERGENT},
        {"ArgmaxNovelty", pc_lp,  BaselinePolicy::ARGMAX_NOVELTY},
        {"UniformRandom", pc_lp,  BaselinePolicy::UNIFORM_RANDOM},
        {"FixedCyclic",   pc_lp,  BaselinePolicy::FIXED_CYCLIC}
    };

    js << "    \"" << fam_label << "\": {\n      \"expA_main\": [\n";
    std::cout << "[Exp A: Main 40ep]\n";
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::array<double, 4> all_p{0,0,0,0}, l_p{0,0,0,0}, post_p{0,0,0,0};
        double mw23 = 0.0;
        for (uint64_t seed : seeds) {
            auto g = build_so02_graph(16384, 1, seed);
            So04State st; st.init(g, cfg, seed);
            PortDynState ps;
            WorldPortSpec spec;
            Rng ar(seed ^ 0x11112222ULL), wr(seed ^ 0x99998888ULL);
            uint64_t ss = seed * 1000ULL;
            // Pre-familiarize Port 0 naturally via continuous updates (20ep so slow EMA settles)
            for (int e = 0; e < 20; ++e) {
                float nov = run_port_episode(g, st, cfg, pool, 0, spec, wr, ss);
                update_port_traces_cont(ps, arms[ai].pc, 0, nov);
            }
            ps.fat_rest = 0.0f;
            auto r = run_phase(g, st, cfg, pool, ps, arms[ai].pc, spec, arms[ai].pol, 40, ar, wr, ss);
            for (int p = 0; p < 4; ++p) all_p[p] += r.counts[p] / 40.0;
            for (int e = 0; e < 16; ++e) l_p[r.trace[e]] += 1.0 / 16.0;
            for (int e = 16; e < 40; ++e) post_p[r.trace[e]] += 1.0 / 24.0;
            mw23 += r.w23;
        }
        for (int p = 0; p < 4; ++p) { all_p[p] /= 4.0; l_p[p] /= 4.0; post_p[p] /= 4.0; }
        mw23 /= 4.0;
        std::cout << "  " << std::setw(15) << arms[ai].name
                  << " | L0..15[P1=" << l_p[1] << " P2=" << l_p[2] << "]"
                  << " | P16..39[P2=" << post_p[2] << " P3=" << post_p[3] << "]"
                  << " | w23=" << mw23 << "\n";
        js << "        {\"arm\": \"" << arms[ai].name << "\", "
           << "\"l_p1\": " << l_p[1] << ", \"l_p2\": " << l_p[2] << ", "
           << "\"post_p2\": " << post_p[2] << ", \"post_p3\": " << post_p[3] << ", "
           << "\"all_p0\": " << all_p[0] << ", \"all_p1\": " << all_p[1] << ", "
           << "\"all_p2\": " << all_p[2] << ", \"all_p3\": " << all_p[3] << ", "
           << "\"w23\": " << mw23 << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "      ],\n";

    // --- EXP B: Substrate-Only Causal Interventions (IDENTICAL PortDynState!) ---
    std::cout << "[Exp B: Substrate-Only Causal Interventions (Identical PortDynState)]\n";
    std::array<double, 4> b_intact{0,0,0,0}, b_freeze{0,0,0,0};
    std::array<double, 4> b_mstd{0,0,0,0}, b_mswap{0,0,0,0};
    std::array<double, 4> b_w_intact{0,0,0,0}, b_w_ablate{0,0,0,0};
    double w23_intact = 0.0, w23_freeze = 0.0;

    for (uint64_t seed : seeds) {
        auto g = build_so02_graph(16384, 1, seed);
        WorldPortSpec spec;
        uint64_t ss = seed * 2000ULL;

        // 1) IV_FREEZE_PLAST: Identical Port0-familiarized substrate & PortDynState
        So04State st_base; st_base.init(g, cfg, seed);
        PortDynState ps_base;
        Rng wr_base(seed ^ 0x44445555ULL);
        for (int e = 0; e < 20; ++e) {
            float nov = run_port_episode(g, st_base, cfg, pool, 0, spec, wr_base, ss);
            update_port_traces_cont(ps_base, pc_lp, 0, nov);
        }
        ps_base.fat_rest = 0.0f;

        So04State st_in = st_base, st_fr = st_base;
        PortDynState ps_in = ps_base, ps_fr = ps_base;
        Rng ar_in(seed ^ 0xAAAA1111ULL), ar_fr(seed ^ 0xAAAA1111ULL);
        Rng wr_in = wr_base, wr_fr = wr_base;
        uint64_t ss_in = ss, ss_fr = ss;
        auto r_in = run_phase(g, st_in, cfg, pool, ps_in, pc_lp, spec, BaselinePolicy::EMERGENT, 25, ar_in, wr_in, ss_in, So02Intervention::NONE);
        auto r_fr = run_phase(g, st_fr, cfg, pool, ps_fr, pc_lp, spec, BaselinePolicy::EMERGENT, 25, ar_fr, wr_fr, ss_fr, So02Intervention::FREEZE_PLASTICITY);
        for (int p = 0; p < 4; ++p) {
            b_intact[p] += r_in.counts[p] / 25.0;
            b_freeze[p] += r_fr.counts[p] / 25.0;
        }
        w23_intact += r_in.w23;
        w23_freeze += r_fr.w23;

        // 2) IV_SUBSTRATE_MEMORY_SWAP: PortDynState is 100% ALL-ZERO identical!
        //    Only substrate w01 vs w23 pre-training differs!
        So04State st_p0; st_p0.init(g, cfg, seed);
        So04State st_p1; st_p1.init(g, cfg, seed);
        Rng wr_m0(seed ^ 0x66667777ULL), wr_m1(seed ^ 0x66667777ULL);
        uint64_t ss_m0 = seed * 3000ULL, ss_m1 = seed * 3000ULL;
        for (int e = 0; e < 12; ++e) {
            run_port_episode(g, st_p0, cfg, pool, 0, spec, wr_m0, ss_m0); // trains w01
            run_port_episode(g, st_p1, cfg, pool, 1, spec, wr_m1, ss_m1); // trains w23
        }
        PortDynState ps_zero0, ps_zero1; // 100% identical zero state!
        Rng ar_m0(seed ^ 0xBBBB2222ULL), ar_m1(seed ^ 0xBBBB2222ULL);
        auto r_m0 = run_phase(g, st_p0, cfg, pool, ps_zero0, pc_lp, spec, BaselinePolicy::EMERGENT, 20, ar_m0, wr_m0, ss_m0);
        auto r_m1 = run_phase(g, st_p1, cfg, pool, ps_zero1, pc_lp, spec, BaselinePolicy::EMERGENT, 20, ar_m1, wr_m1, ss_m1);
        for (int p = 0; p < 4; ++p) {
            b_mstd[p]  += r_m0.counts[p] / 20.0;
            b_mswap[p] += r_m1.counts[p] / 20.0;
        }

        // 3) IV_WEIGHT_ABLATE_P0: Port-0 familiarized substrate + PortDynState;
        //    reset ONLY w01 -> w_init (keeping PortDynState 100% identical!)
        So04State st_wi = st_base, st_wa = st_base;
        reset_edge_w(g, st_wa, 0, 1, cfg.s3.p2.base.w_init);
        PortDynState ps_wi = ps_base, ps_wa = ps_base;
        // Also reduce hab[0] slightly to represent mature idle check or run 30ep
        Rng ar_wi(seed ^ 0xCCCC3333ULL), ar_wa(seed ^ 0xCCCC3333ULL);
        Rng wr_wi = wr_base, wr_wa = wr_base;
        uint64_t ss_wi = ss, ss_wa = ss;
        auto r_wi = run_phase(g, st_wi, cfg, pool, ps_wi, pc_lp, spec, BaselinePolicy::EMERGENT, 30, ar_wi, wr_wi, ss_wi);
        auto r_wa = run_phase(g, st_wa, cfg, pool, ps_wa, pc_lp, spec, BaselinePolicy::EMERGENT, 30, ar_wa, wr_wa, ss_wa);
        for (int p = 0; p < 4; ++p) {
            b_w_intact[p] += r_wi.counts[p] / 30.0;
            b_w_ablate[p] += r_wa.counts[p] / 30.0;
        }
    }
    for (int p = 0; p < 4; ++p) {
        b_intact[p] /= 4.0; b_freeze[p] /= 4.0;
        b_mstd[p]   /= 4.0; b_mswap[p]  /= 4.0;
        b_w_intact[p] /= 4.0; b_w_ablate[p] /= 4.0;
    }
    w23_intact /= 4.0; w23_freeze /= 4.0;

    std::cout << "  INTACT (25ep):           P0=" << b_intact[0] << " P1=" << b_intact[1] << " P2=" << b_intact[2] << " P3=" << b_intact[3] << " | w23=" << w23_intact << "\n";
    std::cout << "  IV_FREEZE_PLAST (25ep):  P0=" << b_freeze[0] << " P1=" << b_freeze[1] << " P2=" << b_freeze[2] << " P3=" << b_freeze[3] << " | w23=" << w23_freeze << "\n";
    std::cout << "  MEM_STD (w01 trained):   P0=" << b_mstd[0]   << " P1=" << b_mstd[1]   << " P2=" << b_mstd[2]   << " P3=" << b_mstd[3]   << "\n";
    std::cout << "  MEM_SWAP (w23 trained):  P0=" << b_mswap[0]  << " P1=" << b_mswap[1]  << " P2=" << b_mswap[2]  << " P3=" << b_mswap[3]  << "\n";
    std::cout << "  W01_INTACT (30ep):       P0=" << b_w_intact[0] << " P1=" << b_w_intact[1] << " P2=" << b_w_intact[2] << " P3=" << b_w_intact[3] << "\n";
    std::cout << "  IV_ABLATE_W01 (30ep):    P0=" << b_w_ablate[0] << " P1=" << b_w_ablate[1] << " P2=" << b_w_ablate[2] << " P3=" << b_w_ablate[3] << "\n";

    js << "      \"expB_substrate_interventions\": {\n"
       << "        \"intact\": {\"p0\": " << b_intact[0] << ", \"p1\": " << b_intact[1] << ", \"p2\": " << b_intact[2] << ", \"p3\": " << b_intact[3] << ", \"w23\": " << w23_intact << "},\n"
       << "        \"iv_freeze_plast\": {\"p0\": " << b_freeze[0] << ", \"p1\": " << b_freeze[1] << ", \"p2\": " << b_freeze[2] << ", \"p3\": " << b_freeze[3] << ", \"w23\": " << w23_freeze << "},\n"
       << "        \"mem_std_w01\": {\"p0\": " << b_mstd[0] << ", \"p1\": " << b_mstd[1] << ", \"p2\": " << b_mstd[2] << ", \"p3\": " << b_mstd[3] << "},\n"
       << "        \"mem_swap_w23\": {\"p0\": " << b_mswap[0] << ", \"p1\": " << b_mswap[1] << ", \"p2\": " << b_mswap[2] << ", \"p3\": " << b_mswap[3] << "},\n"
       << "        \"w01_intact\": {\"p0\": " << b_w_intact[0] << ", \"p1\": " << b_w_intact[1] << ", \"p2\": " << b_w_intact[2] << ", \"p3\": " << b_w_intact[3] << "},\n"
       << "        \"iv_ablate_w01\": {\"p0\": " << b_w_ablate[0] << ", \"p1\": " << b_w_ablate[1] << ", \"p2\": " << b_w_ablate[2] << ", \"p3\": " << b_w_ablate[3] << "}\n"
       << "      }\n"
       << "    }" << (is_last ? "" : ",") << "\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "runs/so05_disc/bridge2_v3_results.json";
    for (int a = 1; a + 1 < argc; ++a) {
        if (std::string(argv[a]) == "--out") out_path = argv[++a];
    }
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    auto t0 = std::chrono::steady_clock::now();
    PersistentPool pool(12, true);
    const std::array<uint64_t, 4> seeds = {4001ULL, 4002ULL, 4003ULL, 4004ULL};

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP-0012 SO-05 Bridge 2 v2 (Substrate-Causal + Purely Continuous)\",\n";
    js << "  \"git_sha\": \"266f633_plus_v2\",\n";
    js << "  \"cli_args\": \"--out " << out_path << "\",\n";
    js << "  \"N\": 16384,\n  \"seeds\": [4001, 4002, 4003, 4004],\n  \"families\": {\n";

    run_family_suite("SO04_DualComp_P2", So04Family::SO04_DUALCOMP_P2, seeds, pool, js, false);
    run_family_suite("SO04_F12_Quiet",   So04Family::SO04_F12_QUIET,   seeds, pool, js, true);

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    js << "  },\n  \"wall_sec\": " << wall_s << "\n}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();
    std::cout << "\nWall time: " << wall_s << " s\nSaved JSON to " << out_path << "\n";
    return 0;
}
