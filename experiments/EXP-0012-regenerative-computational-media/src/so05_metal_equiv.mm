#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "so05_metal_engine.hpp"
#include "so04_apparatus.hpp"
#include "so04_family_f12.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/utsname.h>
#include <vector>

#if !__has_feature(objc_arc)
#error "so05_metal_equiv.mm requires ARC (-fobjc-arc)"
#endif

namespace {

using namespace exp0012;
using Clock = std::chrono::steady_clock;

struct JsonRecords {
    std::vector<std::string> g1, g2, g3, g4;
    std::string device_name;
} g_json;

std::string get_host_os() {
    struct utsname u {};
    if (uname(&u) == 0) {
        return std::string(u.sysname) + " " + u.release + " " + u.machine;
    }
    return "unknown";
}

So04F12Config make_f12_cfg(So04Family fam) {
    auto full = make_so04_config(fam);
    So04F12Config c = make_f12_default(so04_family_name(fam));
    c.p2 = full.s3.p2;
    const auto& p = full.f12;
    c.use_dend_plateau = p.use_dend_plateau;
    c.lam_d = p.lam_d; c.eta_d = p.eta_d; c.gam_d = p.gam_d; c.g_d = p.g_d;
    c.use_bimodal_q = p.use_bimodal_q;
    c.q_recov_fast = p.q_recov_fast; c.q_recov_slow = p.q_recov_slow;
    c.use_vip_mismatch = p.use_vip_mismatch;
    c.alpha_p = p.alpha_p; c.g_vip = p.g_vip; c.a_vip = p.a_vip;
    c.c_vip_yield = p.c_vip_yield; c.c_vip_inh = p.c_vip_inh;
    c.use_nov_gate_fast = p.use_nov_gate_fast;
    c.eta_fast_base = p.eta_fast_base; c.eta_fast_nov = p.eta_fast_nov;
    c.eta_slow_base = p.eta_slow_base;
    c.inter_slow_floor = p.inter_slow_floor; c.inter_slow_th = p.inter_slow_th;
    c.kappa_nov = p.kappa_nov; c.g_nu = p.g_nu; c.a_nu = p.a_nu;
    c.eta_ltd_base = p.eta_ltd_base; c.eta_ltd_nov = p.eta_ltd_nov; c.e_ltd_th = p.e_ltd_th;
    c.use_bore = p.use_bore;
    c.g_h = p.g_h; c.a_h = p.a_h; c.th_h = p.th_h; c.d_h = p.d_h;
    c.c_h = p.c_h; c.c_eta_h_fast = p.c_eta_h_fast;
    c.use_bg_adapt = p.use_bg_adapt;
    c.bg_b_base_rate = p.bg_b_base_rate;
    return c;
}

struct DiffReport {
    double max_node_diff = 0.0;
    double mean_node_diff = 0.0;
    double max_w_diff = 0.0;
    double max_non_ek8_w_diff = 0.0;
    uint32_t nan_count = 0;
    std::string worst_field;
    uint32_t worst_idx = 0;
};

DiffReport compare_states(const So02Graph& g, const So04F12State& cpu, const So04F12State& gpu) {
    DiffReport dr;
    const uint32_t N = g.N;
    double sum_diff = 0.0;
    uint64_t cnt = 0;

    auto cmp_field = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b) {
        for (uint32_t i = 0; i < N; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                dr.nan_count++;
                continue;
            }
            double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            sum_diff += d;
            cnt++;
            if (d > dr.max_node_diff) {
                dr.max_node_diff = d;
                dr.worst_field = name;
                dr.worst_idx = i;
            }
        }
    };

    const auto& cs = cpu.p2.s;
    const auto& gs = gpu.p2.s;
    cmp_field("a", cs.a, gs.a);
    cmp_field("r", cs.r, gs.r);
    cmp_field("m", cs.m, gs.m);
    cmp_field("q", cs.q, gs.q);
    cmp_field("v", cs.v, gs.v);
    cmp_field("e_fast", cs.e_fast, gs.e_fast);
    cmp_field("e_slow", cs.e_slow, gs.e_slow);
    cmp_field("p_coinc", cs.p_coinc, gs.p_coinc);
    cmp_field("s_slow", cs.s_slow, gs.s_slow);
    cmp_field("r_exc", cs.r_exc, gs.r_exc);
    cmp_field("d_dend", cpu.d_dend, gpu.d_dend);
    cmp_field("v_vip", cpu.v_vip, gpu.v_vip);
    cmp_field("nu_nov", cpu.nu_nov, gpu.nu_nov);
    cmp_field("h_bore", cpu.h_bore, gpu.h_bore);
    cmp_field("bg_b_base", cpu.bg_b_base, gpu.bg_b_base);
    cmp_field("r_inter", cpu.r_inter, gpu.r_inter);
    cmp_field("e_sens", cpu.e_sens, gpu.e_sens);

    dr.mean_node_diff = (cnt > 0) ? (sum_diff / static_cast<double>(cnt)) : 0.0;

    const size_t E = g.src.size();
    for (size_t e = 0; e < E; ++e) {
        if (!std::isfinite(cs.w_e[e]) || !std::isfinite(gs.w_e[e])) {
            dr.nan_count++;
            continue;
        }
        double d = std::abs(static_cast<double>(cs.w_e[e]) - static_cast<double>(gs.w_e[e]));
        if (d > dr.max_w_diff) dr.max_w_diff = d;
        if (g.edge_kind[e] != 8 && d > dr.max_non_ek8_w_diff) {
            dr.max_non_ek8_w_diff = d;
        }
    }
    return dr;
}

void seed_nontrivial_state(const So02Graph& g, So04F12State& fst, uint64_t seed) {
    Rng rng(seed);
    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t role = g.role[i];
        if (role == 0) {
            fst.p2.s.a[i] = rng.uniform_f(-0.2f, 0.4f);
            fst.p2.s.r[i] = rng.uniform_f(0.0f, 0.4f);
            fst.p2.s.m[i] = rng.uniform_f(0.0f, 0.3f);
            fst.p2.s.q[i] = rng.uniform_f(0.0f, 0.2f);
            fst.p2.s.v[i] = rng.uniform_f(0.0f, 0.2f);
        } else if (role == 5 || role == 12) {
            fst.p2.s.a[i] = rng.uniform_f(-0.5f, 0.5f);
            fst.p2.s.r[i] = rng.uniform_f(-0.5f, 0.5f);
            fst.p2.s.m[i] = rng.uniform_f(0.0f, 0.4f);
            fst.p2.s.v[i] = rng.uniform_f(0.0f, 0.3f);
        } else if (role == 6 || role == 7) {
            fst.p2.s.a[i] = rng.uniform_f(-0.3f, 0.3f);
            fst.p2.s.r[i] = rng.uniform_f(-0.3f, 0.3f);
            fst.p2.s.m[i] = rng.uniform_f(0.0f, 0.3f);
        } else {
            fst.p2.s.a[i] = rng.uniform_f(0.0f, 0.35f);
            fst.p2.s.m[i] = rng.uniform_f(0.0f, 0.3f);
            fst.p2.s.q[i] = rng.uniform_f(0.0f, 0.2f);
            fst.p2.s.v[i] = rng.uniform_f(0.0f, 0.2f);
            fst.p2.s.e_fast[i] = rng.uniform_f(0.0f, 0.4f);
            fst.p2.s.e_slow[i] = rng.uniform_f(0.0f, 0.3f);
            fst.p2.s.p_coinc[i] = rng.uniform_f(0.0f, 0.5f);
            fst.p2.s.r_exc[i] = rng.uniform_f(0.1f, 0.6f);
            fst.d_dend[i] = rng.uniform_f(0.0f, 0.4f);
            fst.v_vip[i] = rng.uniform_f(0.0f, 0.3f);
            fst.nu_nov[i] = rng.uniform_f(0.0f, 0.4f);
            fst.h_bore[i] = rng.uniform_f(0.0f, 0.3f);
            fst.bg_b_base[i] = rng.uniform_f(0.0f, 0.2f);
            if (role >= 1 && role <= 4) {
                fst.r_inter[i] = rng.uniform_f(0.0f, 0.3f);
                fst.e_sens[i] = rng.uniform_f(0.0f, 0.3f);
            }
        }
    }
}

void make_active_cue_state(const So02Graph& g, So04F12State& fst, const So04F12Config& cfg,
                           PersistentPool& pool, uint64_t seed) {
    fst.init(g, cfg, seed);
    for (uint32_t t = 0; t < 20; ++t) {
        if (t <= 16) inject_so02_cue(g, fst.p2.s, 0, t, 1.0f);
        step_so04_f12(g, fst, cfg, pool);
    }
}

// ============================================================================
// Gate 1: 1-Step Deterministic State Parity
// ============================================================================
bool run_gate1(PersistentPool& pool) {
    std::cout << "\n=== GATE 1: 1-Step Deterministic State Parity ===\n";
    bool all_ok = true;
    const uint32_t Ns[] = {16384, 65536};
    const So04Family fams[] = {So04Family::SO04_DUALCOMP_P2, So04Family::SO04_F12_QUIET};

    for (uint32_t N : Ns) {
        for (So04Family fam : fams) {
            auto cfg = make_f12_cfg(fam);
            So02Graph g = build_so02_graph(N, 1, 7777ULL + N, cfg.p2.base.b_angle_jitter);

            // B=1 active_cue
            {
                So04F12State st_cpu, st_gpu;
                make_active_cue_state(g, st_cpu, cfg, pool, 1001ULL);
                st_gpu = st_cpu;

                So05MetalEngine eng(g, cfg, 1);
                if (!eng.is_ready()) { std::cerr << "Engine err: " << eng.last_error() << "\n"; return false; }
                if (g_json.device_name.empty()) g_json.device_name = eng.stats().device_name;
                eng.upload_arm_state(0, st_gpu);
                eng.step_one();
                eng.download_arm_state(0, st_gpu);

                step_so04_f12(g, st_cpu, cfg, pool);
                DiffReport dr = compare_states(g, st_cpu, st_gpu);
                bool ok = (dr.nan_count == 0 && dr.max_node_diff <= 1e-6 && dr.max_w_diff <= 1e-6 && dr.max_non_ek8_w_diff == 0.0);
                all_ok &= ok;
                {
                    std::ostringstream os;
                    os << "{\"N\":" << N << ",\"family\":\"" << cfg.name << "\",\"B\":1,\"case\":\"active_cue\",\"pass\":" << (ok ? "true" : "false")
                       << ",\"max_node_diff\":" << std::scientific << dr.max_node_diff << ",\"worst_field\":\"" << dr.worst_field << "\""
                       << ",\"max_w_diff\":" << dr.max_w_diff << ",\"non_ek8_w_diff\":" << dr.max_non_ek8_w_diff << ",\"nan_count\":" << dr.nan_count << "}";
                    g_json.g1.push_back(os.str());
                }
                std::cout << "  [N=" << N << " " << cfg.name << " B=1 active_cue] "
                          << (ok ? "PASS" : "FAIL")
                          << " | max_node=" << std::scientific << std::setprecision(3) << dr.max_node_diff
                          << " (" << dr.worst_field << ")"
                          << " | max_w=" << dr.max_w_diff
                          << " | non_ek8_w=" << dr.max_non_ek8_w_diff
                          << " | nan=" << dr.nan_count << "\n";
            }

            // B=4 mixed initial states (0: cold, 1: seeded, 2: active_cue, 3: active_cue + CUT_BG_TO_A)
            {
                std::vector<So04F12State> cpus(4);
                cpus[0].init(g, cfg, 2000ULL);
                cpus[1].init(g, cfg, 2001ULL); seed_nontrivial_state(g, cpus[1], 9991ULL);
                make_active_cue_state(g, cpus[2], cfg, pool, 2002ULL);
                make_active_cue_state(g, cpus[3], cfg, pool, 2003ULL);

                So05MetalEngine eng(g, cfg, 4);
                if (!eng.is_ready()) { std::cerr << "Engine err: " << eng.last_error() << "\n"; return false; }
                for (uint32_t arm = 0; arm < 4; ++arm) eng.upload_arm_state(arm, cpus[arm]);
                eng.set_arm_control(3, So02Intervention::CUT_BG_TO_A);
                eng.step_one();

                for (uint32_t arm = 0; arm < 4; ++arm) {
                    So04F12State st_gpu = cpus[arm];
                    eng.download_arm_state(arm, st_gpu);
                    So02Intervention iv = (arm == 3) ? So02Intervention::CUT_BG_TO_A : So02Intervention::NONE;
                    step_so04_f12(g, cpus[arm], cfg, pool, iv);
                    DiffReport dr = compare_states(g, cpus[arm], st_gpu);
                    bool ok = (dr.nan_count == 0 && dr.max_node_diff <= 1e-6 && dr.max_w_diff <= 1e-6 && dr.max_non_ek8_w_diff == 0.0);
                    all_ok &= ok;
                    {
                        std::ostringstream os;
                        os << "{\"N\":" << N << ",\"family\":\"" << cfg.name << "\",\"B\":4,\"arm\":" << arm << ",\"pass\":" << (ok ? "true" : "false")
                           << ",\"max_node_diff\":" << std::scientific << dr.max_node_diff << ",\"max_w_diff\":" << dr.max_w_diff << ",\"nan_count\":" << dr.nan_count << "}";
                        g_json.g1.push_back(os.str());
                    }
                    std::cout << "  [N=" << N << " " << cfg.name << " B=4 arm=" << arm << "] "
                              << (ok ? "PASS" : "FAIL")
                              << " | max_node=" << std::scientific << std::setprecision(3) << dr.max_node_diff
                              << " | max_w=" << dr.max_w_diff << " | nan=" << dr.nan_count << "\n";
                }
            }
        }
    }
    return all_ok;
}

// ============================================================================
// Gate 2: Multi-Step Trajectory Parity (100, 1000, 5000 steps)
// ============================================================================
bool run_gate2(PersistentPool& pool) {
    std::cout << "\n=== GATE 2: Multi-Step Trajectory Parity ===\n";
    bool all_ok = true;

    struct Case {
        uint32_t N;
        So04Family fam;
        uint32_t T;
        std::string regime; // cold, seeded, active_learn, cut_bg_to_a, cut_a_to_e, cut_bg_b
        double max_node_lim;
        double mean_node_lim;
        double max_w_lim;
    };

    std::vector<Case> cases = {
        {16384, So04Family::SO04_DUALCOMP_P2, 100,  "cold",         1e-6, 1e-7, 1e-6},
        {16384, So04Family::SO04_DUALCOMP_P2, 1000, "cold",         1e-6, 1e-7, 1e-6},
        {16384, So04Family::SO04_DUALCOMP_P2, 5000, "cold",         1e-6, 1e-7, 1e-6},
        {16384, So04Family::SO04_DUALCOMP_P2, 100,  "seeded",       5e-5, 1e-6, 1e-5},
        {16384, So04Family::SO04_DUALCOMP_P2, 1000, "seeded",       5e-4, 1e-5, 1e-4},
        {16384, So04Family::SO04_DUALCOMP_P2, 5000, "seeded",       5e-3, 1e-4, 5e-4},
        {16384, So04Family::SO04_DUALCOMP_P2, 100,  "active_learn", 5e-5, 1e-6, 1e-5},
        {16384, So04Family::SO04_DUALCOMP_P2, 1000, "active_learn", 5e-4, 1e-5, 1e-4},
        {16384, So04Family::SO04_DUALCOMP_P2, 5000, "active_learn", 5e-3, 1e-4, 5e-4},
        {16384, So04Family::SO04_F12_QUIET,   1000, "active_learn", 5e-4, 1e-5, 1e-4},
        {16384, So04Family::SO04_DUALCOMP_P2, 1000, "cut_bg_to_a",  5e-4, 1e-5, 1e-4},
        {16384, So04Family::SO04_DUALCOMP_P2, 1000, "cut_a_to_e",   5e-4, 1e-5, 1e-4},
        {16384, So04Family::SO04_DUALCOMP_P2, 1000, "cut_bg_b",     5e-4, 1e-5, 1e-4},
        {65536, So04Family::SO04_DUALCOMP_P2, 100,  "active_learn", 5e-5, 1e-6, 1e-5},
        {65536, So04Family::SO04_DUALCOMP_P2, 1000, "active_learn", 5e-4, 1e-5, 1e-4},
    };

    for (const auto& cs : cases) {
        auto cfg = make_f12_cfg(cs.fam);
        So02Graph g = build_so02_graph(cs.N, 1, 5555ULL + cs.N, cfg.p2.base.b_angle_jitter);
        So04F12State st_cpu;
        st_cpu.init(g, cfg, 3001ULL);
        if (cs.regime == "seeded") {
            seed_nontrivial_state(g, st_cpu, 4444ULL);
        }

        So02Intervention iv = So02Intervention::NONE;
        if (cs.regime == "cut_bg_to_a") iv = So02Intervention::CUT_BG_TO_A;
        else if (cs.regime == "cut_a_to_e") iv = So02Intervention::CUT_A_TO_E;
        else if (cs.regime == "cut_bg_b") iv = So02Intervention::CUT_BG_B_TO_REC_B;

        So05MetalEngine eng(g, cfg, 1);
        if (!eng.is_ready()) { std::cerr << "Engine err: " << eng.last_error() << "\n"; return false; }
        eng.upload_arm_state(0, st_cpu);
        eng.set_arm_control(0, iv);

        bool is_cue_regime = (cs.regime == "active_learn" || cs.regime.rfind("cut_", 0) == 0);
        std::vector<So05ArmInput> inputs(cs.T);
        for (uint32_t t = 0; t < cs.T; ++t) {
            if (is_cue_regime && t <= 16) {
                inputs[t].branch = 0;
                inputs[t].t_rel = t;
                inputs[t].amp_scale = 1.0f;
            }
        }

        const uint64_t sw0 = st_cpu.p2.s.sensory_writes;
        const uint64_t cw0 = st_cpu.p2.s.ctx_writes;
        uint64_t expected_sw = sw0;

        eng.run_steps(cs.T, 128, false, inputs.data());
        for (uint32_t t = 0; t < cs.T; ++t) {
            if (is_cue_regime && t <= 16) {
                inject_so02_cue(g, st_cpu.p2.s, 0, t, 1.0f);
                expected_sw = st_cpu.p2.s.sensory_writes;
            }
            step_so04_f12(g, st_cpu, cfg, pool, iv);
        }
        bool sw_ok = (st_cpu.p2.s.sensory_writes == expected_sw && st_cpu.p2.s.ctx_writes == cw0);

        So04F12State st_gpu = st_cpu;
        eng.download_arm_state(0, st_gpu);
        DiffReport dr = compare_states(g, st_cpu, st_gpu);

        bool ok = sw_ok && (dr.nan_count == 0)
                  && (dr.max_node_diff <= cs.max_node_lim)
                  && (dr.mean_node_diff <= cs.mean_node_lim)
                  && (dr.max_w_diff <= cs.max_w_lim);
        all_ok &= ok;
        {
            std::ostringstream os;
            os << "{\"N\":" << cs.N << ",\"family\":\"" << cfg.name << "\",\"T\":" << cs.T << ",\"regime\":\"" << cs.regime
               << "\",\"pass\":" << (ok ? "true" : "false") << ",\"max_node_diff\":" << std::scientific << dr.max_node_diff
               << ",\"worst_field\":\"" << dr.worst_field << "\",\"mean_node_diff\":" << dr.mean_node_diff
               << ",\"max_w_diff\":" << dr.max_w_diff << ",\"sw_ok\":" << (sw_ok ? "true" : "false")
               << ",\"nan_count\":" << dr.nan_count << "}";
            g_json.g2.push_back(os.str());
        }
        std::cout << "  [N=" << cs.N << " " << cfg.name << " T=" << cs.T << " " << cs.regime << "] "
                  << (ok ? "PASS" : "FAIL")
                  << " | max_node=" << std::scientific << std::setprecision(3) << dr.max_node_diff
                  << " (" << dr.worst_field << ")"
                  << " | mean_node=" << dr.mean_node_diff
                  << " | max_w=" << dr.max_w_diff
                  << " | sw_ok=" << (sw_ok ? 1 : 0)
                  << " | nan=" << dr.nan_count << "\n";
    }

    // (e) Checkpoint / Fork test (T=500 -> checkpoint -> fork T=500)
    {
        auto cfg = make_f12_cfg(So04Family::SO04_DUALCOMP_P2);
        So02Graph g = build_so02_graph(16384, 1, 8888ULL, cfg.p2.base.b_angle_jitter);
        So04F12State st_cpu;
        st_cpu.init(g, cfg, 6001ULL);

        So05MetalEngine eng1(g, cfg, 1);
        eng1.upload_arm_state(0, st_cpu);
        std::vector<So05ArmInput> pre_in(500);
        for (uint32_t t = 0; t < 17; ++t) { pre_in[t].branch = 0; pre_in[t].t_rel = t; pre_in[t].amp_scale = 1.0f; }
        eng1.run_steps(500, 128, false, pre_in.data());
        for (uint32_t t = 0; t < 500; ++t) {
            if (t <= 16) inject_so02_cue(g, st_cpu.p2.s, 0, t, 1.0f);
            step_so04_f12(g, st_cpu, cfg, pool);
        }
        So04F12State ckpt = st_cpu;
        eng1.download_arm_state(0, ckpt);
        DiffReport dr_pre = compare_states(g, st_cpu, ckpt);

        // Fork from GPU checkpoint into CPU and GPU for 500 more steps
        So04F12State cpu_fork = ckpt;
        So05MetalEngine eng2(g, cfg, 1);
        eng2.upload_arm_state(0, ckpt);
        eng2.run_steps(500, 128, false, nullptr);
        for (uint32_t t = 0; t < 500; ++t) {
            step_so04_f12(g, cpu_fork, cfg, pool);
        }
        So04F12State gpu_fork = ckpt;
        eng2.download_arm_state(0, gpu_fork);
        DiffReport dr_post = compare_states(g, cpu_fork, gpu_fork);

        bool ok = (dr_pre.nan_count == 0 && dr_post.nan_count == 0 && dr_post.max_node_diff <= 5e-4 && dr_post.max_w_diff <= 1e-4);
        all_ok &= ok;
        {
            std::ostringstream os;
            os << "{\"N\":16384,\"family\":\"SO04_DualComp_P2\",\"T\":1000,\"regime\":\"checkpoint_fork\",\"pass\":" << (ok ? "true" : "false")
               << ",\"pre_max_node_diff\":" << std::scientific << dr_pre.max_node_diff
               << ",\"post_max_node_diff\":" << dr_post.max_node_diff << ",\"post_max_w_diff\":" << dr_post.max_w_diff << "}";
            g_json.g2.push_back(os.str());
        }
        std::cout << "  [N=16384 checkpoint/fork T=500+500] " << (ok ? "PASS" : "FAIL")
                  << " | pre_max_node=" << std::scientific << std::setprecision(3) << dr_pre.max_node_diff
                  << " | post_max_node=" << dr_post.max_node_diff
                  << " | post_max_w=" << dr_post.max_w_diff << "\n";
    }

    return all_ok;
}

// ============================================================================
// Gate 3: Batched (B=4, 8) vs Unbatched (B=1) & Zero Cross-Arm Contamination
// ============================================================================
bool run_gate3() {
    std::cout << "\n=== GATE 3: Batched (B=4,8) vs B=1 & Zero Cross-Arm Contamination ===\n";
    bool all_ok = true;
    const uint32_t Ns[] = {16384, 65536};

    for (uint32_t N : Ns) {
        auto cfg = make_f12_cfg(So04Family::SO04_DUALCOMP_P2);
        So02Graph g = build_so02_graph(N, 1, 9191ULL + N, cfg.p2.base.b_angle_jitter);
        So04F12State init_st;
        init_st.init(g, cfg, 7001ULL);
        seed_nontrivial_state(g, init_st, 7002ULL);

        std::vector<So05ArmInput> in1(1000);
        for (uint32_t t = 0; t < 17; ++t) { in1[t].branch = 0; in1[t].t_rel = t; in1[t].amp_scale = 1.0f; }

        // Reference B=1
        So05MetalEngine eng1(g, cfg, 1);
        eng1.upload_arm_state(0, init_st);
        eng1.run_steps(1000, 128, false, in1.data());
        So04F12State ref1 = init_st;
        eng1.download_arm_state(0, ref1);

        // B=4 identical arms -> exact 0.0 diff vs B=1
        for (uint32_t B : {4u, 8u}) {
            So05MetalEngine engB(g, cfg, B);
            for (uint32_t a = 0; a < B; ++a) engB.upload_arm_state(a, init_st);
            std::vector<So05ArmInput> inB(1000 * B);
            for (uint32_t t = 0; t < 1000; ++t) {
                for (uint32_t a = 0; a < B; ++a) inB[t * B + a] = in1[t];
            }
            engB.run_steps(1000, 128, false, inB.data());
            double worst_node = 0.0, worst_w = 0.0;
            for (uint32_t a = 0; a < B; ++a) {
                So04F12State st_a = init_st;
                engB.download_arm_state(a, st_a);
                DiffReport dr = compare_states(g, ref1, st_a);
                worst_node = std::max(worst_node, dr.max_node_diff);
                worst_w = std::max(worst_w, dr.max_w_diff);
            }
            bool ok = (worst_node == 0.0 && worst_w == 0.0);
            all_ok &= ok;
            {
                std::ostringstream os;
                os << "{\"N\":" << N << ",\"case\":\"B" << B << "_vs_B1\",\"T\":1000,\"pass\":" << (ok ? "true" : "false")
                   << ",\"max_node_diff\":" << std::scientific << worst_node << ",\"max_w_diff\":" << worst_w << "}";
                g_json.g3.push_back(os.str());
            }
            std::cout << "  [N=" << N << " B=" << B << " vs B=1 T=1000] " << (ok ? "PASS" : "FAIL")
                      << " | max_node=" << std::scientific << std::setprecision(3) << worst_node
                      << " | max_w=" << worst_w << "\n";
        }

        // Cross-arm contamination: B=8, perturb arm 0 only (high cue + CUT_BG_TO_A + perturbed w_e)
        {
            const uint32_t B = 8;
            So05MetalEngine engC(g, cfg, B);
            So04F12State pert_st = init_st;
            for (size_t e = 0; e < pert_st.p2.s.w_e.size(); ++e) {
                if (g.edge_kind[e] == 8) pert_st.p2.s.w_e[e] = 0.99f;
            }
            engC.upload_arm_state(0, pert_st);
            engC.set_arm_control(0, So02Intervention::CUT_BG_TO_A);
            for (uint32_t a = 1; a < B; ++a) engC.upload_arm_state(a, init_st);

            std::vector<So05ArmInput> inC(1000 * B);
            for (uint32_t t = 0; t < 1000; ++t) {
                for (uint32_t a = 0; a < B; ++a) {
                    inC[t * B + a] = in1[t];
                    if (a == 0 && t < 50) { inC[t * B + a].branch = 1; inC[t * B + a].t_rel = t % 17; inC[t * B + a].amp_scale = 3.0f; }
                }
            }
            engC.run_steps(1000, 128, false, inC.data());

            double worst_contam_node = 0.0, worst_contam_w = 0.0;
            for (uint32_t a = 1; a < B; ++a) {
                So04F12State st_a = init_st;
                engC.download_arm_state(a, st_a);
                DiffReport dr = compare_states(g, ref1, st_a);
                worst_contam_node = std::max(worst_contam_node, dr.max_node_diff);
                worst_contam_w = std::max(worst_contam_w, dr.max_w_diff);
            }
            bool ok = (worst_contam_node == 0.0 && worst_contam_w == 0.0);
            all_ok &= ok;
            {
                std::ostringstream os;
                os << "{\"N\":" << N << ",\"case\":\"B8_cross_arm_contam\",\"T\":1000,\"pass\":" << (ok ? "true" : "false")
                   << ",\"max_node_diff\":" << std::scientific << worst_contam_node << ",\"max_w_diff\":" << worst_contam_w << "}";
                g_json.g3.push_back(os.str());
            }
            std::cout << "  [N=" << N << " B=8 cross-arm contamination T=1000] " << (ok ? "PASS" : "FAIL")
                      << " | arms[1..7]_max_node=" << std::scientific << std::setprecision(3) << worst_contam_node
                      << " | arms[1..7]_max_w=" << worst_contam_w << "\n";
        }
    }
    return all_ok;
}

// ============================================================================
// Gate 4: Long-Horizon Behavioral Endpoint Equivalence (Paired Independent Roots)
// ============================================================================
struct EndpointSummary {
    double a_mean = 0.0;
    double a_p95 = 0.0;
    double b_mean = 0.0;
    double b_p95 = 0.0;
    double w_mean = 0.0;
    double w_pot_frac = 0.0;
    double d_dend_mean = 0.0;
    double v_vip_mean = 0.0;
    double nu_nov_mean = 0.0;
    double h_bore_mean = 0.0;
    double bg_b_base_mean = 0.0;
    double a_recall_win = 0.0;
    double b_recall_win = 0.0;
};

EndpointSummary compute_endpoints(const So02Graph& g, const So04F12State& fst, float w_init) {
    EndpointSummary s;
    std::vector<float> a_vals, b_vals;
    double a_sum = 0.0, b_sum = 0.0;
    double dd = 0.0, vv = 0.0, nn = 0.0, hb = 0.0, bgb = 0.0;
    uint32_t a_cnt = 0, b_cnt = 0;

    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t role = g.role[i];
        if (role >= 1 && role <= 4) {
            a_vals.push_back(fst.p2.s.a[i]);
            a_sum += fst.p2.s.a[i];
            dd += fst.d_dend[i];
            vv += fst.v_vip[i];
            nn += fst.nu_nov[i];
            hb += fst.h_bore[i];
            a_cnt++;
        } else if (role >= 8 && role <= 11) {
            b_vals.push_back(fst.p2.s.a[i]);
            b_sum += fst.p2.s.a[i];
            bgb += fst.bg_b_base[i];
            b_cnt++;
        }
    }
    auto p95 = [](std::vector<float>& v) -> double {
        if (v.empty()) return 0.0;
        size_t idx = static_cast<size_t>(0.95 * (v.size() - 1));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return static_cast<double>(v[idx]);
    };
    s.a_mean = a_sum / std::max(1u, a_cnt);
    s.a_p95 = p95(a_vals);
    s.b_mean = b_sum / std::max(1u, b_cnt);
    s.b_p95 = p95(b_vals);
    s.d_dend_mean = dd / std::max(1u, a_cnt);
    s.v_vip_mean = vv / std::max(1u, a_cnt);
    s.nu_nov_mean = nn / std::max(1u, a_cnt);
    s.h_bore_mean = hb / std::max(1u, a_cnt);
    s.bg_b_base_mean = bgb / std::max(1u, b_cnt);

    double w_sum = 0.0;
    uint64_t w_cnt = 0, w_pot = 0;
    for (size_t e = 0; e < g.src.size(); ++e) {
        if (g.edge_kind[e] == 8) {
            float w = fst.p2.s.w_e[e];
            w_sum += w;
            if (w > w_init + 0.05f) w_pot++;
            w_cnt++;
        }
    }
    s.w_mean = (w_cnt > 0) ? (w_sum / w_cnt) : 0.0;
    s.w_pot_frac = (w_cnt > 0) ? (static_cast<double>(w_pot) / w_cnt) : 0.0;
    return s;
}

bool run_gate4(PersistentPool& pool) {
    std::cout << "\n=== GATE 4: Long-Horizon Behavioral Endpoint Equivalence (n=4 paired roots, T=5000) ===\n";
    bool all_ok = true;
    const uint64_t roots[4] = {101ULL, 202ULL, 303ULL, 404ULL};
    const So02Intervention ivs[4] = {
        So02Intervention::NONE,
        So02Intervention::CUT_BG_TO_A,
        So02Intervention::CUT_A_TO_E,
        So02Intervention::CUT_BG_B_TO_REC_B
    };
    const char* iv_names[4] = {"NONE", "CUT_BG_TO_A", "CUT_A_TO_E", "CUT_BG_B"};
    const uint32_t T = 5000;

    for (uint32_t N : {16384u, 65536u}) {
        auto cfg = make_f12_cfg(So04Family::SO04_DUALCOMP_P2);
        std::vector<So05ArmInput> inputs(T * 4);
        for (uint32_t t = 0; t < T; ++t) {
            int br = -1; uint32_t tr = 0;
            // 3 training blocks + 1 recall probe at t=4900..4916
            if (t >= 500 && t <= 516) { br = 0; tr = t - 500; }
            else if (t >= 600 && t <= 616) { br = 0; tr = t - 600; }
            else if (t >= 700 && t <= 716) { br = 0; tr = t - 700; }
            else if (t >= 4900 && t <= 4916) { br = 0; tr = t - 4900; }
            for (uint32_t a = 0; a < 4; ++a) {
                inputs[t * 4 + a].branch = br;
                inputs[t * 4 + a].t_rel = tr;
                inputs[t * 4 + a].amp_scale = 1.0f;
            }
        }

        double max_mean_err = 0.0;
        double max_tail_err = 0.0;
        bool contrast_sign_ok = true;

        for (int r = 0; r < 4; ++r) {
            So02Graph g = build_so02_graph(N, 1, roots[r] * 1000ULL + N, cfg.p2.base.b_angle_jitter);
            So04F12State init_st;
            init_st.init(g, cfg, roots[r]);

            So05MetalEngine eng(g, cfg, 4);
            for (uint32_t a = 0; a < 4; ++a) {
                eng.upload_arm_state(a, init_st);
                eng.set_arm_control(a, ivs[a]);
            }
            eng.run_steps(T, 128, true, inputs.data());
            std::vector<So05SampleOut> gpu_samples;
            eng.read_samples(gpu_samples, T);

            EndpointSummary cpu_ep[4], gpu_ep[4];
            for (uint32_t a = 0; a < 4; ++a) {
                So04F12State st_cpu = init_st;
                double cpu_a_win = 0.0, cpu_b_win = 0.0;
                double gpu_a_win = 0.0, gpu_b_win = 0.0;
                uint32_t win_cnt = 0;
                for (uint32_t t = 0; t < T; ++t) {
                    if (inputs[t * 4 + a].branch >= 0) {
                        inject_so02_cue(g, st_cpu.p2.s, inputs[t * 4 + a].branch, inputs[t * 4 + a].t_rel, 1.0f);
                    }
                    step_so04_f12(g, st_cpu, cfg, pool, ivs[a]);
                    if (t >= 4900 && t < 4950) {
                        double ca = 0.0, cb = 0.0; uint32_t na = 0, nb = 0;
                        for (uint32_t i = 0; i < g.N; ++i) {
                            if (g.role[i] >= 1 && g.role[i] <= 4) { ca += st_cpu.p2.s.a[i]; ++na; }
                            else if (g.role[i] >= 8 && g.role[i] <= 11) { cb += st_cpu.p2.s.a[i]; ++nb; }
                        }
                        cpu_a_win += ca / std::max(1u, na);
                        cpu_b_win += cb / std::max(1u, nb);

                        const auto& gs = gpu_samples[t * 4 + a];
                        double ga = 0.0, gb = 0.0; uint32_t gna = 0, gnb = 0;
                        for (int k = 0; k < 4; ++k) {
                            ga += gs.a_sum_q[k] / 10000.0; gna += gs.a_cnt[k];
                            gb += gs.b_sum_q[k] / 10000.0; gnb += gs.b_cnt[k];
                        }
                        gpu_a_win += ga / std::max(1u, gna);
                        gpu_b_win += gb / std::max(1u, gnb);
                        win_cnt++;
                    }
                }
                So04F12State st_gpu = init_st;
                eng.download_arm_state(a, st_gpu);
                cpu_ep[a] = compute_endpoints(g, st_cpu, cfg.p2.base.w_init);
                gpu_ep[a] = compute_endpoints(g, st_gpu, cfg.p2.base.w_init);
                cpu_ep[a].a_recall_win = cpu_a_win / std::max(1u, win_cnt);
                cpu_ep[a].b_recall_win = cpu_b_win / std::max(1u, win_cnt);
                gpu_ep[a].a_recall_win = gpu_a_win / std::max(1u, win_cnt);
                gpu_ep[a].b_recall_win = gpu_b_win / std::max(1u, win_cnt);

                max_mean_err = std::max({max_mean_err,
                    std::abs(cpu_ep[a].a_mean - gpu_ep[a].a_mean),
                    std::abs(cpu_ep[a].b_mean - gpu_ep[a].b_mean),
                    std::abs(cpu_ep[a].w_mean - gpu_ep[a].w_mean),
                    std::abs(cpu_ep[a].d_dend_mean - gpu_ep[a].d_dend_mean),
                    std::abs(cpu_ep[a].v_vip_mean - gpu_ep[a].v_vip_mean),
                    std::abs(cpu_ep[a].nu_nov_mean - gpu_ep[a].nu_nov_mean),
                    std::abs(cpu_ep[a].h_bore_mean - gpu_ep[a].h_bore_mean),
                    std::abs(cpu_ep[a].bg_b_base_mean - gpu_ep[a].bg_b_base_mean)});
                max_tail_err = std::max({max_tail_err,
                    std::abs(cpu_ep[a].a_p95 - gpu_ep[a].a_p95),
                    std::abs(cpu_ep[a].b_p95 - gpu_ep[a].b_p95),
                    std::abs(cpu_ep[a].w_pot_frac - gpu_ep[a].w_pot_frac)});
            }

            // Causal contrasts: NONE vs CUT_*
            for (int a = 1; a < 4; ++a) {
                double c_da = cpu_ep[0].a_mean - cpu_ep[a].a_mean;
                double g_da = gpu_ep[0].a_mean - gpu_ep[a].a_mean;
                double c_db = cpu_ep[0].b_mean - cpu_ep[a].b_mean;
                double g_db = gpu_ep[0].b_mean - gpu_ep[a].b_mean;
                if (std::abs(c_da) > 1e-4 && (c_da * g_da <= 0.0)) {
                    contrast_sign_ok = false;
                    std::cout << "  [SIGN_MISMATCH N=" << N << " root=" << roots[r] << " " << iv_names[a] << " dA] cpu=" << c_da << " gpu=" << g_da << "\n";
                }
                if (std::abs(c_db) > 1e-4 && (c_db * g_db <= 0.0)) {
                    contrast_sign_ok = false;
                    std::cout << "  [SIGN_MISMATCH N=" << N << " root=" << roots[r] << " " << iv_names[a] << " dB] cpu=" << c_db << " gpu=" << g_db << "\n";
                }
                std::cout << "  [N=" << N << " root=" << roots[r] << " NONE-" << iv_names[a] << "]"
                          << " dA_snap=" << std::fixed << std::setprecision(4) << c_da << "/" << g_da
                          << " dB_snap=" << c_db << "/" << g_db
                          << " dA_win=" << (cpu_ep[0].a_recall_win - cpu_ep[a].a_recall_win) << "/" << (gpu_ep[0].a_recall_win - gpu_ep[a].a_recall_win)
                          << " dB_win=" << (cpu_ep[0].b_recall_win - cpu_ep[a].b_recall_win) << "/" << (gpu_ep[0].b_recall_win - gpu_ep[a].b_recall_win)
                          << " w=" << cpu_ep[a].w_mean << "/" << gpu_ep[a].w_mean << "\n";
            }
        }
        bool ok = (max_mean_err <= 1e-3 && max_tail_err <= 1e-2 && contrast_sign_ok);
        all_ok &= ok;
        {
            std::ostringstream os;
            os << "{\"N\":" << N << ",\"T\":" << T << ",\"n_roots\":4,\"pass\":" << (ok ? "true" : "false")
               << ",\"max_mean_err\":" << std::scientific << max_mean_err
               << ",\"max_tail_err\":" << max_tail_err
               << ",\"contrast_sign_ok\":" << (contrast_sign_ok ? "true" : "false") << "}";
            g_json.g4.push_back(os.str());
        }
        std::cout << "  [N=" << N << " summary n=4 roots T=" << T << "] " << (ok ? "PASS" : "FAIL")
                  << " | max_mean_err=" << std::scientific << std::setprecision(3) << max_mean_err
                  << " | max_tail_err=" << max_tail_err
                  << " | contrast_sign_ok=" << (contrast_sign_ok ? 1 : 0) << "\n";
    }
    return all_ok;
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out = "runs/so05_disc/metal_equiv_gates1_4.json";
    std::string git_sha = "unknown";
    std::ostringstream cli;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli << " ";
        cli << argv[i];
        if (std::string(argv[i]) == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (std::string(argv[i]) == "--git-sha" && i + 1 < argc) git_sha = argv[++i];
    }

    PersistentPool pool(std::thread::hardware_concurrency());
    auto t0 = Clock::now();
    bool g1 = run_gate1(pool);
    bool g2 = run_gate2(pool);
    bool g3 = run_gate3();
    bool g4 = run_gate4(pool);
    auto t1 = Clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    if (!json_out.empty()) {
        std::ofstream f(json_out);
        if (f) {
            auto write_arr = [&](const char* k, const std::vector<std::string>& v) {
                f << "  \"" << k << "\": [\n";
                for (size_t i = 0; i < v.size(); ++i) {
                    f << "    " << v[i] << (i + 1 < v.size() ? "," : "") << "\n";
                }
                f << "  ]";
            };
            f << "{\n";
            f << "  \"experiment\": \"EXP-0012 SO-05 Metal Equivalence Gates 1-4\",\n";
            f << "  \"git_sha\": \"" << git_sha << "\",\n";
            f << "  \"cli_args\": \"" << cli.str() << "\",\n";
            f << "  \"host_os\": \"" << get_host_os() << "\",\n";
            f << "  \"device_name\": \"" << g_json.device_name << "\",\n";
            f << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << sec << ",\n";
            f << "  \"gate1_pass\": " << (g1 ? "true" : "false") << ",\n";
            f << "  \"gate2_pass\": " << (g2 ? "true" : "false") << ",\n";
            f << "  \"gate3_pass\": " << (g3 ? "true" : "false") << ",\n";
            f << "  \"gate4_pass\": " << (g4 ? "true" : "false") << ",\n";
            f << "  \"overall_pass\": " << ((g1 && g2 && g3 && g4) ? "true" : "false") << ",\n";
            write_arr("gate1", g_json.g1); f << ",\n";
            write_arr("gate2", g_json.g2); f << ",\n";
            write_arr("gate3", g_json.g3); f << ",\n";
            write_arr("gate4", g_json.g4); f << "\n";
            f << "}\n";
            std::cout << "Wrote JSON: " << json_out << "\n";
        }
    }

    std::cout << "\n========================================\n";
    std::cout << "SO-05 METAL EQUIV SUMMARY (" << std::fixed << std::setprecision(2) << sec << " s)\n";
    std::cout << "  Gate 1 (1-step parity):       " << (g1 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Gate 2 (multi-step parity):   " << (g2 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Gate 3 (batch/contam=0.0):    " << (g3 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Gate 4 (long-horizon roots):  " << (g4 ? "PASS" : "FAIL") << "\n";
    std::cout << "  OVERALL:                      " << ((g1 && g2 && g3 && g4) ? "PASS" : "FAIL") << "\n";
    std::cout << "========================================\n";
    return (g1 && g2 && g3 && g4) ? 0 : 1;
}
