#include "so05_metal_engine.hpp"
#include "so03_pool.hpp"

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
// EXP-0012 SO-05 Bridge 2 Metal — Batched GPU Curiosity & Causal Selection
//
// Runs Bridge 2 v2 (purely continuous EMA + substrate-causal interventions)
// on So05MetalEngine with multi-arm batching (B=2..5), plus Exp C
// (No-Oracle-Reset Dynamic Shift: Port 3 C1->C3 unlocks in Phase B with
// zero reset of Ports 0..2).
// ============================================================================

struct PortDynConfig {
    std::string name = "LP_Hab";
    bool use_lp = true;
    bool allow_rest = true;

    float alpha_fast = 0.55f;
    float alpha_slow = 0.06f;
    float lp_deadzone = 0.002f;

    float hab_gain = 0.22f;
    float hab_cap = 0.65f;
    float hab_lp_supp = 120.0f;
    float hab_decay_idle = 0.004f;
    float dishab_gain = 10.0f;
    float fat_gain = 0.025f;
    float fat_recov = 0.12f;

    float I_base = 0.26f;
    float g_lp = 45.0f;
    float g_nov = 0.20f;
    float g_hab = 0.48f;
    float g_fat = 0.25f;
    float g_lat = 0.65f;
    float noise_amp = 0.022f;
    float th_act = 0.19f;
};

template <int K>
struct PortDynStateK {
    std::array<float, K> P{};
    std::array<float, K> exp_fast{};
    std::array<float, K> sum_fast{};
    std::array<float, K> exp_slow{};
    std::array<float, K> sum_slow{};
    std::array<float, K> pe_fast{};
    std::array<float, K> pe_slow{};
    std::array<float, K> lp{};
    std::array<float, K> hab{};
    float fat_rest = 0.0f;
};

template <int K>
inline int select_port_continuous(PortDynStateK<K>& ps, const PortDynConfig& pc, Rng& rng,
                                  int active_ports = K) {
    for (int p = 0; p < K; ++p) ps.P[p] *= 0.35f;

    for (int t = 0; t < 24; ++t) {
        std::array<float, K> P_next{};
        for (int p = 0; p < active_ports; ++p) {
            float lat = 0.0f;
            for (int q = 0; q < active_ports; ++q) {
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
    for (int p = 0; p < active_ports; ++p) {
        if (ps.P[p] > best_v) {
            best_v = ps.P[p];
            best = p;
        }
    }
    return (best >= 0) ? best : K; // K == Rest
}

template <int K>
inline void update_port_traces_cont(PortDynStateK<K>& ps, const PortDynConfig& pc, int port, float ep_nov,
                                    int active_ports = K) {
    if (port >= 0 && port < active_ports) {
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

        float suppress = std::min(1.0f, pc.hab_lp_supp * ps.lp[port] + 45.0f * up_surprise);
        float hab_inc = hab_gate * pc.hab_gain * std::max(0.0f, 1.0f - suppress);
        ps.hab[port] = std::clamp(ps.hab[port] + hab_inc, 0.0f, pc.hab_cap);
        for (int q = 0; q < active_ports; ++q) {
            if (q != port) ps.hab[q] = std::max(0.0f, ps.hab[q] - pc.hab_decay_idle);
        }
        ps.fat_rest = std::min(1.0f, ps.fat_rest + pc.fat_gain);
    } else {
        ps.fat_rest = std::max(0.0f, ps.fat_rest - pc.fat_recov);
        for (int q = 0; q < active_ports; ++q) {
            ps.hab[q] = std::max(0.0f, ps.hab[q] - 1.5f * pc.hab_decay_idle);
        }
    }
}

struct WorldPortSpec {
    int p0_x = 0, p0_y = 1; // Familiar: C0 -> C1
    int p1_x = 2, p1_y = 3; // Learnable: C2 -> C3
    int p3_x = 1, p3_y = 3; // Phase-B unlocked: C1 -> C3
};

enum class BaselinePolicy {
    EMERGENT,
    UNIFORM_RANDOM,
    FIXED_CYCLIC,
    ARGMAX_NOVELTY
};

inline double mean_edge_w_ptr(const So02Graph& g, const float* w_e, int pre_k, int post_k) {
    double sum = 0.0;
    int cnt = 0;
    uint8_t pre_role = static_cast<uint8_t>(pre_k + 1);
    uint8_t post_role = static_cast<uint8_t>(post_k + 1);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] != post_role) continue;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] == 8 && g.role[g.src[e]] == pre_role) {
                sum += w_e[e];
                ++cnt;
            }
        }
    }
    return (cnt > 0) ? (sum / cnt) : 0.0;
}

inline double mean_edge_w_cpu(const So02Graph& g, const So04State& st, int pre_k, int post_k) {
    return mean_edge_w_ptr(g, st.s3.p2.s.w_e.data(), pre_k, post_k);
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

// Execute 160-step episode across all B arms simultaneously in ONE MTLCommandBuffer!
inline void run_batched_episode_gpu(So05MetalEngine& engine,
                                    const std::vector<int>& ports,
                                    int rest_port,
                                    const WorldPortSpec& spec,
                                    std::vector<Rng>& world_rngs,
                                    std::vector<float>& out_novs) {
    const uint32_t B = engine.batch_size();
    const uint32_t ep_steps = 160;
    std::vector<So05ArmInput> inputs(ep_steps * B);
    std::vector<uint32_t> y_starts(B, 60);

    for (uint32_t b = 0; b < B; ++b) {
        int port = ports[b];
        int x_cue = -1, y_cue = -1;
        uint32_t ys = 60;
        if (port == 0) { x_cue = spec.p0_x; y_cue = spec.p0_y; }
        else if (port == 1) { x_cue = spec.p1_x; y_cue = spec.p1_y; }
        else if (port == 2) {
            x_cue = static_cast<int>(world_rngs[b].next_u32() % 4);
            y_cue = (x_cue + 1 + static_cast<int>(world_rngs[b].next_u32() % 3)) % 4;
            ys = 48 + (world_rngs[b].next_u32() % 25);
        } else if (port == 3 && rest_port == 4) {
            x_cue = spec.p3_x; y_cue = spec.p3_y;
        }
        y_starts[b] = ys;

        if (port != rest_port) {
            for (uint32_t t = 0; t <= 16; ++t) {
                inputs[t * B + b].branch = x_cue;
                inputs[t * B + b].t_rel = t;
            }
            for (uint32_t t = ys; t <= ys + 16; ++t) {
                inputs[t * B + b].branch = y_cue;
                inputs[t * B + b].t_rel = t - ys;
            }
        }
    }

    engine.run_steps(ep_steps, ep_steps, true, inputs.data());

    std::vector<So05SampleOut> samples;
    engine.read_samples(samples, ep_steps);
    out_novs.resize(B);
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t ys = y_starts[b];
        double nov_sum = 0.0;
        int nov_cnt = 0;
        for (uint32_t t = ys + 12; t <= ys + 35; ++t) {
            const So05SampleOut& s = samples[t * B + b];
            if (s.nu_nov_cnt > 0) {
                nov_sum += static_cast<double>(s.nu_nov_sum_q) / (10000.0 * s.nu_nov_cnt);
                ++nov_cnt;
            }
        }
        out_novs[b] = (nov_cnt > 0) ? static_cast<float>(nov_sum / nov_cnt) : 0.0f;
    }
}

// CPU episode runner for exact CPU-vs-GPU comparison
inline float run_port_episode_cpu(const So02Graph& g, So04State& st, const So04Config& cfg,
                                  PersistentPool& pool, int port, const WorldPortSpec& spec,
                                  Rng& world_rng, uint64_t& step_seed,
                                  So02Intervention iv = So02Intervention::NONE) {
    int x_cue = -1, y_cue = -1;
    uint32_t y_start = 60;
    if (port == 0) { x_cue = spec.p0_x; y_cue = spec.p0_y; }
    else if (port == 1) { x_cue = spec.p1_x; y_cue = spec.p1_y; }
    else if (port == 2) {
        x_cue = static_cast<int>(world_rng.next_u32() % 4);
        y_cue = (x_cue + 1 + static_cast<int>(world_rng.next_u32() % 3)) % 4;
        y_start = 48 + (world_rng.next_u32() % 25);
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
            if (c_a > 0) { nov_sum += s_nov / c_a; ++nov_cnt; }
        }
    }
    return (nov_cnt > 0) ? static_cast<float>(nov_sum / nov_cnt) : 0.0f;
}

template <int K>
inline int pick_port_policy(BaselinePolicy pol, PortDynStateK<K>& ps, const PortDynConfig& pc,
                            Rng& agent_rng, int ep, int active_ports) {
    if (pol == BaselinePolicy::EMERGENT) return select_port_continuous(ps, pc, agent_rng, active_ports);
    if (pol == BaselinePolicy::UNIFORM_RANDOM) {
        int r = static_cast<int>(agent_rng.next_u32() % (active_ports + 1));
        return (r < active_ports) ? r : K;
    }
    if (pol == BaselinePolicy::FIXED_CYCLIC) {
        int r = ep % (active_ports + 1);
        return (r < active_ports) ? r : K;
    }
    if (pol == BaselinePolicy::ARGMAX_NOVELTY) {
        if (ep < active_ports) return ep;
        int best = 0;
        for (int p = 1; p < active_ports; ++p) {
            if (ps.pe_fast[p] > ps.pe_fast[best]) best = p;
        }
        return best;
    }
    return K;
}

struct ExpASummary {
    std::array<double, 4> l_p{};
    std::array<double, 4> post_p{};
    std::array<double, 4> all_p{};
    double w23 = 0.0;
};

struct ExpBSummary {
    std::array<double, 4> intact{}, freeze{}, mstd{}, mswap{}, w_intact{}, w_ablate{};
    double w23_intact = 0.0, w23_freeze = 0.0;
};

struct ExpCSummary {
    std::array<double, 5> phaseA_p{};
    std::array<double, 5> phaseB_p{};
    double w23_endA = 0.0, w13_endB = 0.0;
};

inline void run_gpu_suite_for_N(uint32_t N, const std::string& fam_label, So04Family fam,
                                const std::vector<uint64_t>& seeds,
                                std::ostringstream& js, bool is_last) {
    So04Config cfg = make_so04_config(fam);
    PortDynConfig pc_lp;
    pc_lp.name = "LP_Hab";
    PortDynConfig pc_nov;
    pc_nov.name = "nu_nov_only";
    pc_nov.use_lp = false;
    pc_nov.g_nov = 1.60f;
    pc_nov.hab_gain = 0.04f;

    struct ArmDef { std::string name; PortDynConfig pc; BaselinePolicy pol; };
    std::vector<ArmDef> arm_defs = {
        {"LP_Hab",        pc_lp,  BaselinePolicy::EMERGENT},
        {"nu_nov_only",   pc_nov, BaselinePolicy::EMERGENT},
        {"ArgmaxNovelty", pc_lp,  BaselinePolicy::ARGMAX_NOVELTY},
        {"UniformRandom", pc_lp,  BaselinePolicy::UNIFORM_RANDOM},
        {"FixedCyclic",   pc_lp,  BaselinePolicy::FIXED_CYCLIC}
    };

    std::vector<ExpASummary> expA(arm_defs.size());
    ExpBSummary expB;
    std::vector<ExpCSummary> expC(3); // LP_Hab, nu_nov_only, UniformRandom

    double gpu_expA_sec = 0.0, gpu_expB_sec = 0.0, gpu_expC_sec = 0.0;
    const uint32_t num_groups = std::max(1u, N / 65536u);
    const double n_seeds = static_cast<double>(seeds.size());

    for (uint64_t seed : seeds) {
        So02Graph g = build_so02_graph(N, num_groups, seed, cfg.s3.p2.base.b_angle_jitter);
        WorldPortSpec spec;

        // --- EXP A: Batched B=5 ---
        {
            auto t0 = std::chrono::steady_clock::now();
            So05MetalEngine eng(g, cfg, 5);
            So04State st0; st0.init(g, cfg, seed);
            for (uint32_t b = 0; b < 5; ++b) eng.upload_arm_state(b, st0);

            std::vector<PortDynStateK<3>> ps(5);
            std::vector<Rng> ar, wr;
            for (uint32_t b = 0; b < 5; ++b) {
                ar.emplace_back(seed ^ 0x11112222ULL);
                wr.emplace_back(seed ^ 0x99998888ULL);
            }

            std::vector<int> p0_ports(5, 0);
            std::vector<float> novs;
            for (int e = 0; e < 20; ++e) {
                run_batched_episode_gpu(eng, p0_ports, 3, spec, wr, novs);
                for (uint32_t b = 0; b < 5; ++b) {
                    update_port_traces_cont(ps[b], arm_defs[b].pc, 0, novs[b]);
                }
            }
            for (uint32_t b = 0; b < 5; ++b) ps[b].fat_rest = 0.0f;

            std::vector<std::vector<int>> traces(5);
            for (int ep = 0; ep < 40; ++ep) {
                std::vector<int> sel(5);
                for (uint32_t b = 0; b < 5; ++b) {
                    sel[b] = pick_port_policy<3>(arm_defs[b].pol, ps[b], arm_defs[b].pc, ar[b], ep, 3);
                }
                run_batched_episode_gpu(eng, sel, 3, spec, wr, novs);
                for (uint32_t b = 0; b < 5; ++b) {
                    update_port_traces_cont(ps[b], arm_defs[b].pc, sel[b], novs[b]);
                    traces[b].push_back(sel[b]);
                    expA[b].all_p[sel[b]] += 1.0 / (40.0 * n_seeds);
                    if (ep < 16) expA[b].l_p[sel[b]] += 1.0 / (16.0 * n_seeds);
                    else expA[b].post_p[sel[b]] += 1.0 / (24.0 * n_seeds);
                }
            }
            for (uint32_t b = 0; b < 5; ++b) {
                expA[b].w23 += mean_edge_w_ptr(g, eng.arm_weights_ptr(b), spec.p1_x, spec.p1_y) / n_seeds;
            }
            gpu_expA_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        // --- EXP B: Batched B=4 (INTACT, FREEZE_PLAST, W01_INTACT, IV_ABLATE_W01) + B=2 (MEM_STD, MEM_SWAP) ---
        {
            auto t0 = std::chrono::steady_clock::now();
            So05MetalEngine eng4(g, cfg, 4);
            So04State st_base; st_base.init(g, cfg, seed);
            for (uint32_t b = 0; b < 4; ++b) eng4.upload_arm_state(b, st_base);

            std::vector<PortDynStateK<3>> ps4(4);
            std::vector<Rng> wr4;
            for (uint32_t b = 0; b < 4; ++b) wr4.emplace_back(seed ^ 0x44445555ULL);
            std::vector<int> p0_ports(4, 0);
            std::vector<float> novs;
            for (int e = 0; e < 20; ++e) {
                run_batched_episode_gpu(eng4, p0_ports, 3, spec, wr4, novs);
                for (uint32_t b = 0; b < 4; ++b) update_port_traces_cont(ps4[b], pc_lp, 0, novs[b]);
            }
            for (uint32_t b = 0; b < 4; ++b) ps4[b].fat_rest = 0.0f;

            // Ablate w01 on arm 3 (IV_ABLATE_W01)
            So04State st_wa; st_wa.init(g, cfg, seed);
            eng4.download_arm_state(3, st_wa);
            reset_edge_w(g, st_wa, 0, 1, cfg.s3.p2.base.w_init);
            eng4.upload_arm_state(3, st_wa);

            eng4.set_arm_control(1, So02Intervention::FREEZE_PLASTICITY);
            std::vector<Rng> ar4 = {
                Rng(seed ^ 0xAAAA1111ULL), Rng(seed ^ 0xAAAA1111ULL),
                Rng(seed ^ 0xCCCC3333ULL), Rng(seed ^ 0xCCCC3333ULL)
            };

            for (int ep = 0; ep < 30; ++ep) {
                std::vector<int> sel(4, 3);
                for (uint32_t b = 0; b < 4; ++b) {
                    if (b < 2 && ep >= 25) sel[b] = 3; // idle for arms 0,1 after 25ep
                    else sel[b] = select_port_continuous(ps4[b], pc_lp, ar4[b]);
                }
                run_batched_episode_gpu(eng4, sel, 3, spec, wr4, novs);
                for (uint32_t b = 0; b < 4; ++b) {
                    if (b < 2 && ep < 25) {
                        update_port_traces_cont(ps4[b], pc_lp, sel[b], novs[b]);
                        if (b == 0) expB.intact[sel[b]] += 1.0 / (25.0 * n_seeds);
                        else expB.freeze[sel[b]] += 1.0 / (25.0 * n_seeds);
                    } else if (b >= 2) {
                        update_port_traces_cont(ps4[b], pc_lp, sel[b], novs[b]);
                        if (b == 2) expB.w_intact[sel[b]] += 1.0 / (30.0 * n_seeds);
                        else expB.w_ablate[sel[b]] += 1.0 / (30.0 * n_seeds);
                    }
                }
                if (ep == 24) {
                    expB.w23_intact += mean_edge_w_ptr(g, eng4.arm_weights_ptr(0), spec.p1_x, spec.p1_y) / n_seeds;
                    expB.w23_freeze += mean_edge_w_ptr(g, eng4.arm_weights_ptr(1), spec.p1_x, spec.p1_y) / n_seeds;
                }
            }

            // MEM_STD vs MEM_SWAP (B=2)
            So05MetalEngine eng2(g, cfg, 2);
            eng2.upload_arm_state(0, st_base);
            eng2.upload_arm_state(1, st_base);
            std::vector<Rng> wr2 = {Rng(seed ^ 0x66667777ULL), Rng(seed ^ 0x66667777ULL)};
            std::vector<int> pre_ports = {0, 1};
            for (int e = 0; e < 12; ++e) {
                run_batched_episode_gpu(eng2, pre_ports, 3, spec, wr2, novs);
            }
            std::vector<PortDynStateK<3>> ps2(2); // 100% ALL-ZERO identical!
            std::vector<Rng> ar2 = {Rng(seed ^ 0xBBBB2222ULL), Rng(seed ^ 0xBBBB2222ULL)};
            for (int ep = 0; ep < 20; ++ep) {
                std::vector<int> sel(2);
                for (uint32_t b = 0; b < 2; ++b) sel[b] = select_port_continuous(ps2[b], pc_lp, ar2[b]);
                run_batched_episode_gpu(eng2, sel, 3, spec, wr2, novs);
                for (uint32_t b = 0; b < 2; ++b) {
                    update_port_traces_cont(ps2[b], pc_lp, sel[b], novs[b]);
                    if (b == 0) expB.mstd[sel[b]] += 1.0 / (20.0 * n_seeds);
                    else expB.mswap[sel[b]] += 1.0 / (20.0 * n_seeds);
                }
            }
            gpu_expB_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        // --- EXP C: No-Oracle-Reset Dynamic Shift (B=3: LP_Hab, nu_nov_only, UniformRandom) ---
        {
            auto t0 = std::chrono::steady_clock::now();
            So05MetalEngine eng3(g, cfg, 3);
            So04State st0; st0.init(g, cfg, seed);
            for (uint32_t b = 0; b < 3; ++b) eng3.upload_arm_state(b, st0);

            std::vector<PortDynStateK<4>> ps3(3);
            std::vector<PortDynConfig> pcs3 = {pc_lp, pc_nov, pc_lp};
            std::vector<BaselinePolicy> pols3 = {BaselinePolicy::EMERGENT, BaselinePolicy::EMERGENT, BaselinePolicy::UNIFORM_RANDOM};
            std::vector<Rng> ar3, wr3;
            for (uint32_t b = 0; b < 3; ++b) {
                ar3.emplace_back(seed ^ 0x77771111ULL);
                wr3.emplace_back(seed ^ 0x88882222ULL);
            }

            // Pre-familiarize P0 (20ep) with active_ports=3 (P3 locked)
            std::vector<int> p0_ports(3, 0);
            std::vector<float> novs;
            for (int e = 0; e < 20; ++e) {
                run_batched_episode_gpu(eng3, p0_ports, 4, spec, wr3, novs);
                for (uint32_t b = 0; b < 3; ++b) update_port_traces_cont(ps3[b], pcs3[b], 0, novs[b], 3);
            }
            for (uint32_t b = 0; b < 3; ++b) ps3[b].fat_rest = 0.0f;

            // Phase A (25ep, active_ports=3: P0, P1, P2 + Rest=4)
            for (int ep = 0; ep < 25; ++ep) {
                std::vector<int> sel(3);
                for (uint32_t b = 0; b < 3; ++b) sel[b] = pick_port_policy<4>(pols3[b], ps3[b], pcs3[b], ar3[b], ep, 3);
                run_batched_episode_gpu(eng3, sel, 4, spec, wr3, novs);
                for (uint32_t b = 0; b < 3; ++b) {
                    update_port_traces_cont(ps3[b], pcs3[b], sel[b], novs[b], 3);
                    expC[b].phaseA_p[sel[b]] += 1.0 / (25.0 * n_seeds);
                }
            }
            for (uint32_t b = 0; b < 3; ++b) {
                expC[b].w23_endA += mean_edge_w_ptr(g, eng3.arm_weights_ptr(b), spec.p1_x, spec.p1_y) / n_seeds;
            }

            // Phase B (25ep, active_ports=4: P3 C1->C3 unlocks with ZERO reset of P0..P2!)
            for (int ep = 0; ep < 25; ++ep) {
                std::vector<int> sel(3);
                for (uint32_t b = 0; b < 3; ++b) sel[b] = pick_port_policy<4>(pols3[b], ps3[b], pcs3[b], ar3[b], ep, 4);
                run_batched_episode_gpu(eng3, sel, 4, spec, wr3, novs);
                for (uint32_t b = 0; b < 3; ++b) {
                    update_port_traces_cont(ps3[b], pcs3[b], sel[b], novs[b], 4);
                    expC[b].phaseB_p[sel[b]] += 1.0 / (25.0 * n_seeds);
                }
            }
            for (uint32_t b = 0; b < 3; ++b) {
                expC[b].w13_endB += mean_edge_w_ptr(g, eng3.arm_weights_ptr(b), spec.p3_x, spec.p3_y) / n_seeds;
            }
            gpu_expC_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    std::cout << "\n=== GPU " << fam_label << " (N=" << N << ", seeds=" << seeds.size() << ") ===\n";
    std::cout << "Wall: ExpA=" << std::fixed << std::setprecision(2) << gpu_expA_sec
              << "s, ExpB=" << gpu_expB_sec << "s, ExpC=" << gpu_expC_sec << "s\n";
    for (size_t i = 0; i < arm_defs.size(); ++i) {
        std::cout << "  ExpA " << std::setw(14) << arm_defs[i].name
                  << " | L0..15[P1=" << std::setprecision(4) << expA[i].l_p[1] << " P2=" << expA[i].l_p[2] << "]"
                  << " | P16..39[P2=" << expA[i].post_p[2] << " P3=" << expA[i].post_p[3] << "]"
                  << " | w23=" << expA[i].w23 << "\n";
    }
    std::cout << "  ExpB INTACT:        P0=" << expB.intact[0] << " P1=" << expB.intact[1] << " P2=" << expB.intact[2] << " P3=" << expB.intact[3] << " w23=" << expB.w23_intact << "\n";
    std::cout << "  ExpB FREEZE_PLAST:  P0=" << expB.freeze[0] << " P1=" << expB.freeze[1] << " P2=" << expB.freeze[2] << " P3=" << expB.freeze[3] << " w23=" << expB.w23_freeze << "\n";
    std::cout << "  ExpB MEM_STD(w01):  P0=" << expB.mstd[0]   << " P1=" << expB.mstd[1]   << " P2=" << expB.mstd[2]   << " P3=" << expB.mstd[3]   << "\n";
    std::cout << "  ExpB MEM_SWAP(w23): P0=" << expB.mswap[0]  << " P1=" << expB.mswap[1]  << " P2=" << expB.mswap[2]  << " P3=" << expB.mswap[3]  << "\n";
    const char* c_names[3] = {"LP_Hab", "nu_nov_only", "UniformRandom"};
    for (int b = 0; b < 3; ++b) {
        std::cout << "  ExpC " << std::setw(14) << c_names[b]
                  << " | PhA[P1=" << expC[b].phaseA_p[1] << " P2=" << expC[b].phaseA_p[2] << " Rest=" << expC[b].phaseA_p[4] << "]"
                  << " | PhB[P3(C1->C3)=" << expC[b].phaseB_p[3] << " P2=" << expC[b].phaseB_p[2] << " Rest=" << expC[b].phaseB_p[4] << "]"
                  << " | w13=" << expC[b].w13_endB << "\n";
    }

    js << "    \"" << fam_label << "_N" << N << "\": {\n"
       << "      \"N\": " << N << ", \"num_seeds\": " << seeds.size() << ",\n"
       << "      \"gpu_wall_sec\": {\"expA\": " << gpu_expA_sec << ", \"expB\": " << gpu_expB_sec << ", \"expC\": " << gpu_expC_sec << "},\n"
       << "      \"expA\": [\n";
    for (size_t i = 0; i < arm_defs.size(); ++i) {
        js << "        {\"arm\": \"" << arm_defs[i].name << "\", \"l_p1\": " << expA[i].l_p[1]
           << ", \"l_p2\": " << expA[i].l_p[2] << ", \"post_p2\": " << expA[i].post_p[2]
           << ", \"post_p3\": " << expA[i].post_p[3] << ", \"w23\": " << expA[i].w23 << "}"
           << (i + 1 < arm_defs.size() ? "," : "") << "\n";
    }
    js << "      ],\n"
       << "      \"expB\": {\n"
       << "        \"intact\": {\"p0\": " << expB.intact[0] << ", \"p1\": " << expB.intact[1] << ", \"p2\": " << expB.intact[2] << ", \"p3\": " << expB.intact[3] << ", \"w23\": " << expB.w23_intact << "},\n"
       << "        \"iv_freeze_plast\": {\"p0\": " << expB.freeze[0] << ", \"p1\": " << expB.freeze[1] << ", \"p2\": " << expB.freeze[2] << ", \"p3\": " << expB.freeze[3] << ", \"w23\": " << expB.w23_freeze << "},\n"
       << "        \"mem_std_w01\": {\"p0\": " << expB.mstd[0] << ", \"p1\": " << expB.mstd[1] << ", \"p2\": " << expB.mstd[2] << ", \"p3\": " << expB.mstd[3] << "},\n"
       << "        \"mem_swap_w23\": {\"p0\": " << expB.mswap[0] << ", \"p1\": " << expB.mswap[1] << ", \"p2\": " << expB.mswap[2] << ", \"p3\": " << expB.mswap[3] << "}\n"
       << "      },\n"
       << "      \"expC_dynamic_shift\": [\n";
    for (int b = 0; b < 3; ++b) {
        js << "        {\"arm\": \"" << c_names[b] << "\", \"phA_p1\": " << expC[b].phaseA_p[1]
           << ", \"phA_p2\": " << expC[b].phaseA_p[2] << ", \"phA_rest\": " << expC[b].phaseA_p[4]
           << ", \"phB_p3\": " << expC[b].phaseB_p[3] << ", \"phB_p2\": " << expC[b].phaseB_p[2]
           << ", \"phB_rest\": " << expC[b].phaseB_p[4] << ", \"w23_endA\": " << expC[b].w23_endA
           << ", \"w13_endB\": " << expC[b].w13_endB << "}" << (b < 2 ? "," : "") << "\n";
    }
    js << "      ]\n    }" << (is_last ? "" : ",") << "\n";
}

// CPU Exp A benchmark for exact speedup comparison (seed 4001)
inline double run_cpu_expA_bench(uint32_t N, So04Family fam, uint64_t seed, PersistentPool& pool) {
    So04Config cfg = make_so04_config(fam);
    PortDynConfig pc_lp, pc_nov;
    pc_nov.use_lp = false; pc_nov.g_nov = 1.60f; pc_nov.hab_gain = 0.04f;
    std::vector<PortDynConfig> pcs = {pc_lp, pc_nov, pc_lp, pc_lp, pc_lp};
    std::vector<BaselinePolicy> pols = {
        BaselinePolicy::EMERGENT, BaselinePolicy::EMERGENT,
        BaselinePolicy::ARGMAX_NOVELTY, BaselinePolicy::UNIFORM_RANDOM, BaselinePolicy::FIXED_CYCLIC
    };

    auto t0 = std::chrono::steady_clock::now();
    So02Graph g = build_so02_graph(N, std::max(1u, N / 65536u), seed, cfg.s3.p2.base.b_angle_jitter);
    WorldPortSpec spec;
    for (size_t b = 0; b < 5; ++b) {
        So04State st; st.init(g, cfg, seed);
        PortDynStateK<3> ps;
        Rng ar(seed ^ 0x11112222ULL), wr(seed ^ 0x99998888ULL);
        uint64_t ss = seed * 1000ULL;
        for (int e = 0; e < 20; ++e) {
            float nov = run_port_episode_cpu(g, st, cfg, pool, 0, spec, wr, ss);
            update_port_traces_cont(ps, pcs[b], 0, nov);
        }
        ps.fat_rest = 0.0f;
        for (int ep = 0; ep < 40; ++ep) {
            int p = pick_port_policy<3>(pols[b], ps, pcs[b], ar, ep, 3);
            float nov = run_port_episode_cpu(g, st, cfg, pool, p, spec, wr, ss);
            update_port_traces_cont(ps, pcs[b], p, nov);
        }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "runs/so05_disc/bridge2_metal_disc.json";
    std::vector<uint64_t> disc_seeds = {4001ULL, 4002ULL, 4003ULL, 4004ULL};
    uint32_t opt_n = 0;
    bool cpu_spotcheck = false;

    for (int a = 1; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--out" && a + 1 < argc) out_path = argv[++a];
        else if (arg == "--n" && a + 1 < argc) opt_n = static_cast<uint32_t>(std::stoul(argv[++a]));
        else if (arg == "--cpu-spotcheck") cpu_spotcheck = true;
        else if (arg == "--seeds" && a + 1 < argc) {
            disc_seeds.clear();
            std::stringstream ss(argv[++a]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) disc_seeds.push_back(std::stoull(tok));
            }
        }
    }
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    std::string cli_args;
    for (int a = 0; a < argc; ++a) {
        if (a > 0) cli_args += " ";
        cli_args += argv[a];
    }

    const uint32_t hw_threads = default_num_threads();
    PersistentPool pool(hw_threads, true);

    auto t_all0 = std::chrono::steady_clock::now();
    std::cout << "=== EXP-0012 SO-05 Bridge 2 Metal ===\n";

    double cpu_16k_1seed = 0.0, cpu_65k_1seed = 0.0;
    if (opt_n == 0 || opt_n == 16384) cpu_16k_1seed = run_cpu_expA_bench(16384, So04Family::SO04_DUALCOMP_P2, disc_seeds[0], pool);
    if (opt_n == 0 || opt_n == 65536) cpu_65k_1seed = run_cpu_expA_bench(65536, So04Family::SO04_DUALCOMP_P2, disc_seeds[0], pool);

    if (cpu_spotcheck) {
        uint32_t sc_n = (opt_n != 0) ? opt_n : 16384u;
        size_t sc_cnt = std::min<size_t>(2, disc_seeds.size());
        std::cout << "\n[CPU_SPOTCHECK N=" << sc_n << " LP_Hab ExpA on " << sc_cnt << " seeds]\n";
        for (size_t i = 0; i < sc_cnt; ++i) {
            uint64_t sd = disc_seeds[i];
            So04Config cfg = make_so04_config(So04Family::SO04_DUALCOMP_P2);
            So02Graph g = build_so02_graph(sc_n, std::max(1u, sc_n / 65536u), sd, cfg.s3.p2.base.b_angle_jitter);
            So04State st; st.init(g, cfg, sd);
            PortDynConfig pc_lp; PortDynStateK<3> ps; WorldPortSpec spec;
            Rng ar(sd ^ 0x11112222ULL), wr(sd ^ 0x99998888ULL);
            uint64_t ss = sd * 1000ULL;
            for (int e = 0; e < 20; ++e) {
                float nov = run_port_episode_cpu(g, st, cfg, pool, 0, spec, wr, ss);
                update_port_traces_cont(ps, pc_lp, 0, nov);
            }
            ps.fat_rest = 0.0f;
            int p1_c = 0, p2_c = 0, p3_c = 0;
            for (int ep = 0; ep < 40; ++ep) {
                int p = pick_port_policy<3>(BaselinePolicy::EMERGENT, ps, pc_lp, ar, ep, 3);
                float nov = run_port_episode_cpu(g, st, cfg, pool, p, spec, wr, ss);
                update_port_traces_cont(ps, pc_lp, p, nov);
                if (ep < 16 && p == 1) p1_c++;
                if (ep >= 16 && p == 2) p2_c++;
                if (ep >= 16 && p == 3) p3_c++;
            }
            double w23 = mean_edge_w_cpu(g, st, 2, 3);
            std::printf("  seed=%llu CPU LP_Hab | L0..15 P1=%.4f | P16..39[P2=%.4f P3=%.4f] | w23=%.4f\n",
                        (unsigned long long)sd, p1_c / 16.0, p2_c / 24.0, p3_c / 24.0, w23);
        }
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP-0012 SO-05 Bridge 2 Metal\",\n"
       << "  \"git_sha\": \"287b892_plus_cli\",\n"
       << "  \"cli_args\": \"" << cli_args << "\",\n"
       << "  \"seeds\": [";
    for (size_t i = 0; i < disc_seeds.size(); ++i) js << disc_seeds[i] << (i + 1 < disc_seeds.size() ? ", " : "");
    js << "],\n"
       << "  \"cpu_18t_expA_1seed_sec\": {\"N16384\": " << cpu_16k_1seed << ", \"N65536\": " << cpu_65k_1seed << "},\n"
       << "  \"runs\": {\n";

    if (opt_n != 0) {
        run_gpu_suite_for_N(opt_n, "SO04_DualComp_P2", So04Family::SO04_DUALCOMP_P2, disc_seeds, js, false);
        run_gpu_suite_for_N(opt_n, "SO04_F12_Quiet",   So04Family::SO04_F12_QUIET,   disc_seeds, js, true);
    } else {
        run_gpu_suite_for_N(16384, "SO04_DualComp_P2", So04Family::SO04_DUALCOMP_P2, disc_seeds, js, false);
        run_gpu_suite_for_N(16384, "SO04_F12_Quiet",   So04Family::SO04_F12_QUIET,   disc_seeds, js, false);
        run_gpu_suite_for_N(65536, "SO04_DualComp_P2", So04Family::SO04_DUALCOMP_P2, disc_seeds, js, false);
        run_gpu_suite_for_N(65536, "SO04_F12_Quiet",   So04Family::SO04_F12_QUIET,   disc_seeds, js, true);
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
    js << "  },\n  \"total_wall_sec\": " << total_wall << "\n}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();

    std::cout << "\nCPU 18T 1-seed ExpA: N=16384 -> " << std::setprecision(2) << cpu_16k_1seed
              << "s | N=65536 -> " << cpu_65k_1seed << "s\n";
    std::cout << "Total wall: " << total_wall << " s | Saved: " << out_path << "\n";
    return 0;
}
