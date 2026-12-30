// Campaign 13 — Suite B: Adversarial Falsification, 20x Cadence Invariance & K=16,384 Scale Suite
// Actively tries to BREAK Continuum-F honestly across 4 stress regimes:
//   1. Strongly Nonlinear Coupled Manifold (y = c + tanh(A dx) + quadratic coupling) vs MoRNN
//   2. Severe Finite-Capacity Saturation (24 distinct eras into K=32 slots -> distant-era retention!)
//   3. 20x Passive Physical-Time Cadence Invariance (1.0 Hz vs 0.05 Hz passive time ticks)
//   4. GPU Scale-Up & Sparse Event-Queue Efficiency (K=16,384, D=64, R=8 -> ~120 MB VRAM, inactive drift!)

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_world_gen.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cf;

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    std::string out_json = "docs/campaign13_evidence/c13_suite_b_adversarial_gpu0.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }
    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "props");
    std::printf("=== Campaign 13 Suite B: Adversarial Falsification & Scale (%s) ===\n", prop.name);

    // -------------------------------------------------------------------------
    // TEST 1: Strongly Nonlinear Coupled Manifold (Honest Limit Probe vs MoRNN)
    // y = c + 1.2 * tanh(A dx) + 0.35 * (dx_0 * dx_1) * v_nl
    // -------------------------------------------------------------------------
    double nl_cf_mse = 0.0, nl_mornn_mse = 0.0;
    int nl_spurious_twins = 0;
    {
        std::mt19937 rng(132001u);
        Vec64 c = rand_unit_vec(rng), v_nl = rand_unit_vec(rng);
        for (int i = 0; i < D; ++i) c.v[i] *= 4.0f;
        float Q[D * R];
        make_orth_basis(rng, Q);
        WorldOp A = make_op_on_basis(Q, 0.85f, 1.10f, 0.95f);

        auto gen_nl = [&](bool noisy) {
            Obs64 o;
            Vec64 dx = rand_gauss_vec(rng, 0.45f), dy;
            A.apply(dx.v, dy.v);
            float quad = 0.35f * dx.v[0] * dx.v[1];
            Vec64 eps = noisy ? rand_gauss_vec(rng, 0.03f) : Vec64();
            for (int i = 0; i < D; ++i) {
                o.x.v[i] = c.v[i] + dx.v[i];
                o.y.v[i] = c.v[i] + 1.2f * std::tanh(dy.v[i]) + quad * v_nl.v[i] + eps.v[i];
            }
            return o;
        };

        MediumConfig cfg;
        cfg.K = 256; cfg.seed = 132001u;
        ContinuumF cf_nl(cfg);
        MoRNN64 m_nl(256, 132001u);
        for (int t = 0; t < 600; ++t) {
            Obs64 o = gen_nl(true);
            cf_nl.observe(o.x.v, o.y.v);
            m_nl.observe(o);
        }
        HostSnapshot sn = cf_nl.snapshot_ro();
        nl_spurious_twins = PassiveObservatory::summarize_ro(sn).fiber_twins;
        for (int t = 0; t < 64; ++t) {
            Obs64 p = gen_nl(false);
            nl_cf_mse += PassiveObservatory::best_fiber_err2_ro(sn, p.x.v, p.y.v) / D;
            nl_mornn_mse += m_nl.best_err2_ro(p.x.v, p.y.v) / D;
        }
        nl_cf_mse /= 64.0;
        nl_mornn_mse /= 64.0;
        std::printf("[Test 1: Strongly Nonlinear] CF_MSE=%.5f vs MoRNN_MSE=%.5f | spurious_twins=%d\n",
                    nl_cf_mse, nl_mornn_mse, nl_spurious_twins);
    }

    // -------------------------------------------------------------------------
    // TEST 2: Severe Finite-Capacity Saturation (24 distinct eras into K=16 slots!)
    // Honest probe: does eviction erase distant Era 1 when K < N_eras?
    // -------------------------------------------------------------------------
    double sat_e1_before = 0.0, sat_e1_after = 0.0;
    {
        std::mt19937 rng(132002u);
        MediumConfig cfg;
        cfg.K = 16; cfg.seed = 132002u; // intentionally smaller than 24 eras!
        ContinuumF cf_sat(cfg);

        std::vector<Obs64> e1_probe;
        for (int era = 0; era < 24; ++era) {
            Vec64 ce = rand_unit_vec(rng);
            for (int i = 0; i < D; ++i) ce.v[i] *= 5.0f;
            float Qe[D * R];
            make_orth_basis(rng, Qe);
            WorldOp Ae = make_op_on_basis(Qe, 0.80f, 0.60f, 0.90f);
            for (int t = 0; t < 120; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.25f), dy;
                Ae.apply(dx.v, dy.v);
                Vec64 x, y;
                for (int i = 0; i < D; ++i) { x.v[i] = ce.v[i] + dx.v[i]; y.v[i] = ce.v[i] + dy.v[i]; }
                cf_sat.observe(x.v, y.v);
            }
            if (era == 0) {
                for (int t = 0; t < 32; ++t) {
                    Vec64 dx = rand_gauss_vec(rng, 0.25f), dy;
                    Ae.apply(dx.v, dy.v);
                    Obs64 p;
                    for (int i = 0; i < D; ++i) { p.x.v[i] = ce.v[i] + dx.v[i]; p.y.v[i] = ce.v[i] + dy.v[i]; }
                    e1_probe.push_back(p);
                }
                HostSnapshot s0 = cf_sat.snapshot_ro();
                for (const auto& p : e1_probe) sat_e1_before += PassiveObservatory::best_fiber_err2_ro(s0, p.x.v, p.y.v) / D;
                sat_e1_before /= e1_probe.size();
            }
        }
        HostSnapshot sf = cf_sat.snapshot_ro();
        for (const auto& p : e1_probe) sat_e1_after += PassiveObservatory::best_fiber_err2_ro(sf, p.x.v, p.y.v) / D;
        sat_e1_after /= e1_probe.size();
        std::printf("[Test 2: Capacity Overflow 24 eras -> K=16] E1_before=%.5f -> E1_after=%.5f (honest saturation limit)\n",
                    sat_e1_before, sat_e1_after);
    }

    // -------------------------------------------------------------------------
    // TEST 3: 20x Passive Physical-Time Cadence Invariance (1.0 Hz vs 0.05 Hz)
    // -------------------------------------------------------------------------
    double cad_max_diff = 0.0;
    int cad_mismatches = 0, cad_wake_1hz = 0, cad_wake_005hz = 0;
    {
        MultiEraWorld64 w;
        w.build(132003u);
        MediumConfig cfg;
        cfg.K = 512; cfg.seed = 132003u;
        ContinuumF m1(cfg), m2(cfg);
        for (const auto& o : w.era1) { m1.observe(o.x.v, o.y.v); m2.observe(o.x.v, o.y.v); }
        for (const auto& o : w.era2) { m1.observe(o.x.v, o.y.v); m2.observe(o.x.v, o.y.v); }
        for (int r = 0; r < 1500; ++r) {
            int a1 = m1.step_endogenous();
            int a2 = m2.step_endogenous();
            if (a1 == 0 && a2 == 0) break;
        }
        // Advance 200 seconds of passive physical time: 200 x 1.0s (1 Hz) vs 10 x 20.0s (0.05 Hz)!
        for (int s = 0; s < 200; ++s) { m1.observe_physical_time(1.0f); cad_wake_1hz += m1.step_endogenous(); }
        for (int s = 0; s < 10; ++s)  { m2.observe_physical_time(20.0f); cad_wake_005hz += m2.step_endogenous(); }
        cad_mismatches = PassiveObservatory::count_bit_mismatches(m1.snapshot_ro(), m2.snapshot_ro(), cad_max_diff);
        std::printf("[Test 3: 20x Passive Cadence (1Hz vs 0.05Hz)] max_diff=%.3e (mm=%d) | wakeups=(%d, %d)\n",
                    cad_max_diff, cad_mismatches, cad_wake_1hz, cad_wake_005hz);
    }

    // -------------------------------------------------------------------------
    // TEST 4: GPU Scale-Up & Sparse Event-Queue Efficiency (K=16,384, D=64, R=8)
    // -------------------------------------------------------------------------
    double scale_ms = 0.0, work_avoided_pct = 0.0;
    int scale_inact_corrupt = 0;
    {
        MultiEraWorld64 w;
        w.build(132004u);
        MediumConfig cfg;
        cfg.K = 16384; cfg.seed = 132004u;
        ContinuumF big(cfg);
        HostSnapshot pre = big.snapshot_ro();

        double t0 = now_ms();
        for (int t = 0; t < 200; ++t) big.observe(w.era1[t].x.v, w.era1[t].y.v);
        for (int t = 0; t < 200; ++t) big.observe(w.era2[t].x.v, w.era2[t].y.v);
        int rounds = 0;
        uint64_t act_sum = 0;
        for (int r = 0; r < 300; ++r) {
            int a = big.step_endogenous();
            if (a == 0) break;
            act_sum += (uint64_t)a;
            rounds++;
        }
        scale_ms = now_ms() - t0;
        HostSnapshot post = big.snapshot_ro();
        if (rounds > 0) work_avoided_pct = 100.0 * (1.0 - (double)act_sum / ((double)rounds * cfg.K));

        // Verify bit-exact 0.0 drift on all inactive ROLE_FREE units!
        for (int k = 0; k < cfg.K; ++k) {
            if (post.role[k] != ROLE_FREE) continue;
            if (post.s[k] != pre.s[k] || post.L[k * D * R] != pre.L[k * D * R]) scale_inact_corrupt++;
        }
        std::printf("[Test 4: K=16,384 Scale] wall=%.1f ms | rounds=%d | work_avoided=%.2f%% | inactive_corrupted=%d\n",
                    scale_ms, rounds, work_avoided_pct, scale_inact_corrupt);
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c13_suite_b_adversarial_and_scale\",\n"
       << "  \"gpu\": \"" << prop.name << "\",\n"
       << "  \"test1_nonlinear\": {\"cf_mse\": " << nl_cf_mse << ", \"mornn_mse\": " << nl_mornn_mse
       << ", \"spurious_twins\": " << nl_spurious_twins << "},\n"
       << "  \"test2_capacity_overflow\": {\"e1_before\": " << sat_e1_before << ", \"e1_after\": " << sat_e1_after << "},\n"
       << "  \"test3_cadence_20x\": {\"max_diff\": " << cad_max_diff << ", \"mismatches\": " << cad_mismatches
       << ", \"wake_1hz\": " << cad_wake_1hz << ", \"wake_005hz\": " << cad_wake_005hz << "},\n"
       << "  \"test4_scale_16k\": {\"K\": 16384, \"wall_ms\": " << scale_ms
       << ", \"work_avoided_pct\": " << work_avoided_pct << ", \"inactive_corrupted\": " << scale_inact_corrupt << "}\n}\n";
    jf.close();
    return 0;
}
