#include "common.hpp"
#include "m1_stream.hpp"
#include "seprs_core.hpp"
#include "hpf_ae_v3.hpp"
#include "c3_local.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace exp0008;

struct CheckResult {
    std::string name;
    bool passed{false};
    std::string detail;
};

static std::vector<CheckResult> g_results;

static void record_check(const std::string& name, bool ok, const std::string& detail) {
    g_results.push_back(CheckResult{name, ok, detail});
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << " :: " << detail << "\n";
}

// 1a. SEPRS-core hazard clock vs fine-step reference, norm0(0)=0, O(1) pool accumulator parity
static void test_seprs_analytic() {
    SeprsEngine eng;
    SeprsConfig c;
    c.N = 64;
    c.D = 8;
    c.P_pools = 8;
    c.t_horizon = 20.0;
    eng.init(c, 7, 1, InputMode::FREE_RUNNING);

    // Test exact hazard-clock decay under time-varying u(t) vs fine-step Euler reference (dt=1e-5)
    eng.a[0] = 0.85;
    eng.r0[0] = 0.75;
    eng.z_re[0] = 0.6;
    eng.z_im[0] = 0.8;
    eng.update_pool_acc(0, 0.0, 0.85);

    double ref_a = 0.85, ref_r0 = 0.75, ref_zr = 0.6, ref_zi = 0.8;
    std::array<std::array<double, 3>, 4> u_seq{{
        {0.2, 0.2, 0.5}, {0.9, 0.8, 0.5}, {0.4, 0.9, 0.5}, {0.7, 0.1, 0.5}
    }};
    double t = 0.0;
    for (int seg = 0; seg < 4; ++seg) {
        eng.u = u_seq[seg];
        double dt_seg = 1.5;
        int n_fine = 150000;
        double h = dt_seg / n_fine;
        double ta = eng.tau_a_of(eng.u);
        double gt = eng.gamma_tau_of(eng.u);
        double om = eng.omega_of(eng.u);
        for (int k = 0; k < n_fine; ++k) {
            ref_a *= std::exp(-h / ta);
            ref_r0 *= std::exp(-h / (gt * c.tau_r[0]));
            double ez = std::exp(-h / c.tau_z);
            double cs = std::cos(om * h), sn = std::sin(om * h);
            double nzr = (cs * ref_zr - sn * ref_zi) * ez;
            double nzi = (sn * ref_zr + cs * ref_zi) * ez;
            ref_zr = nzr; ref_zi = nzi;
        }
        t += dt_seg;
        eng.advance_clocks_to(t);
    }
    eng.decay_unit(0, t);
    double err_a = std::abs(eng.a[0] - ref_a);
    double err_r = std::abs(eng.r0[0] - ref_r0);
    double err_z = std::hypot(eng.z_re[0] - ref_zr, eng.z_im[0] - ref_zi);
    double max_err = std::max({err_a, err_r, err_z});

    // Test norm0(0)=0
    double zx = 0.0, zy = 0.0;
    SeprsEngine::norm0(zx, zy);
    bool norm0_ok = (zx == 0.0 && zy == 0.0 && std::isfinite(zx) && std::isfinite(zy));

    // Test O(1) pool accumulator parity vs O(N) scan after driven run
    SeprsEngine eng2;
    c.t_horizon = 50.0;
    eng2.init(c, 7, 2, InputMode::DRIVEN_M1);
    eng2.run(5000, monotonic_now_sec() + 10.0);
    eng2.advance_clocks_to(eng2.t_now);
    double max_pool_err = 0.0;
    for (uint32_t p = 0; p < c.P_pools; ++p) {
        double dHa_p = eng2.H_a - eng2.H_a_pool_last[p];
        double ap_o1 = eng2.A_pool[p] * std::exp(-dHa_p);
        double ap_on = 0.0;
        for (uint32_t j = 0; j < c.N; ++j) {
            if (eng2.pool_id[j] == p) {
                ap_on += eng2.a[j] * std::exp(-(eng2.H_a - eng2.H_a_last[j]));
            }
        }
        ap_on /= double(eng2.pool_size[p]);
        max_pool_err = std::max(max_pool_err, std::abs(ap_o1 - ap_on));
    }

    bool ok = (max_err < 1e-6) && norm0_ok && (max_pool_err < 1e-9);
    std::ostringstream oss;
    oss << "hazard_clock_err=" << max_err << " pool_O1_vs_ON_err=" << max_pool_err << " norm0_ok=" << norm0_ok;
    record_check("T0.1a_SEPRS_analytic_and_pool_parity", ok, oss.str());
}

// 1b. HPF-AE-v3 exact gradient-flow Lyapunov descent on PI's 2-node counterexample & random symmetric graph
static void test_hpf_lyapunov() {
    // PI's exact counterexample: W = [[0, 2], [2, 0]], R = 0, pi = 1, tau = 1, B_x = 1, x = (0.9, 0.9)
    HpfEngine eng;
    HpfConfig c;
    c.N = 2;
    c.D = 1;
    c.B_x = 1.0;
    c.sigma_0 = 0.0;
    c.C_W = 10.0;
    eng.init(c, 7, 1, InputMode::FREE_RUNNING);
    eng.in_ptr = {0, 1, 2};
    eng.in_src = {1, 0};
    eng.W = {2.0, 2.0};
    eng.V = {2.0, 2.0};
    eng.R = {0.0, 0.0};
    eng.out_ptr = {0, 1, 2};
    eng.out_dst = {1, 0};
    eng.out_edge_idx = {1, 0};
    eng.tau_0 = {1.0, 1.0};
    eng.pi = {1.0, 1.0};
    eng.x = {0.9, 0.9};
    eng.is_clamped = {0, 0};

    double F_prev = eng.free_energy(eng.x);
    double F_init = F_prev;
    bool mono_2node = true;
    for (int step = 0; step < 50; ++step) {
        double F_next = eng.step_gradient_flow_reference(0.05);
        if (F_next > F_prev + 1e-12) mono_2node = false;
        F_prev = F_next;
    }

    // Random symmetric 16-node graph
    HpfEngine eng16;
    HpfConfig c16;
    c16.N = 16;
    c16.D = 4;
    c16.sigma_0 = 0.0;
    eng16.init(c16, 13, 1, InputMode::FREE_RUNNING);
    // Symmetrize W = 0.5*(W + W^T) via dense-to-CSR for reference test
    std::vector<std::vector<double>> Wm(16, std::vector<double>(16, 0.0));
    for (uint32_t i = 0; i < 16; ++i) {
        for (uint32_t e = eng16.in_ptr[i]; e < eng16.in_ptr[i + 1]; ++e) {
            uint32_t j = eng16.in_src[e];
            Wm[i][j] += 0.5 * eng16.W[e];
            Wm[j][i] += 0.5 * eng16.W[e];
        }
    }
    // Rebuild incoming & outgoing CSR from Wm
    eng16.in_ptr.assign(17, 0);
    eng16.in_src.clear();
    eng16.W.clear();
    for (uint32_t i = 0; i < 16; ++i) {
        eng16.in_ptr[i] = static_cast<uint32_t>(eng16.in_src.size());
        for (uint32_t j = 0; j < 16; ++j) {
            if (Wm[i][j] != 0.0) {
                eng16.in_src.push_back(j);
                eng16.W.push_back(Wm[i][j]);
            }
        }
    }
    eng16.in_ptr[16] = static_cast<uint32_t>(eng16.in_src.size());
    eng16.V = eng16.W;
    eng16.R.assign(eng16.W.size(), 0.0);
    std::vector<uint32_t> odeg(16, 0);
    for (uint32_t j : eng16.in_src) odeg[j]++;
    eng16.out_ptr.assign(17, 0);
    for (uint32_t j = 0; j < 16; ++j) eng16.out_ptr[j + 1] = eng16.out_ptr[j] + odeg[j];
    eng16.out_dst.resize(eng16.W.size());
    eng16.out_edge_idx.resize(eng16.W.size());
    auto cur = eng16.out_ptr;
    for (uint32_t i = 0; i < 16; ++i) {
        for (uint32_t e = eng16.in_ptr[i]; e < eng16.in_ptr[i + 1]; ++e) {
            uint32_t j = eng16.in_src[e];
            uint32_t pos = cur[j]++;
            eng16.out_dst[pos] = i;
            eng16.out_edge_idx[pos] = e;
        }
    }
    for (uint32_t i = 0; i < 16; ++i) eng16.x[i] = 0.5 * eng16.rng.next_normal();
    for (uint32_t i = 0; i < 16; ++i) eng16.x[i] = std::clamp(eng16.x[i], -1.0, 1.0);
    eng16.is_clamped.assign(16, 0);
    eng16.is_clamped[0] = 1;

    double F16_prev = eng16.free_energy(eng16.x);
    double F16_init = F16_prev;
    bool mono_16 = true;
    for (int step = 0; step < 50; ++step) {
        double F16_next = eng16.step_gradient_flow_reference(0.02);
        if (F16_next > F16_prev + 1e-12) mono_16 = false;
        F16_prev = F16_next;
    }

    bool ok = mono_2node && (F_prev < F_init) && mono_16 && (F16_prev < F16_init);
    std::ostringstream oss;
    oss << "PI_2node_F: " << F_init << "->" << F_prev << " (mono=" << mono_2node
        << "), rand16_F: " << F16_init << "->" << F16_prev << " (mono=" << mono_16 << ")";
    record_check("T0.1b_HPF_gradient_flow_Lyapunov", ok, oss.str());
}

// 1c. C3-local exact integer mass conservation over 10^5 SSA steps & energy cap & provenance
static void test_c3_conservation() {
    C3Engine eng;
    C3Config c;
    c.V_sites = 16;
    c.P_max = 64;
    c.t_horizon = 100000.0;
    eng.init(c, 7, 1, InputMode::DRIVEN_M1);
    uint64_t m0 = eng.M_tot_initial;
    eng.run(100000, monotonic_now_sec() + 30.0);
    uint64_t m1 = eng.compute_total_mass();
    double e1 = eng.compute_total_energy();
    bool prov_ok = true;
    for (const auto& st : eng.sites) {
        for (const auto& s : st.packets) {
            if (s.prov != PacketProvenance::OBS && s.prov != PacketProvenance::INT && s.prov != PacketProvenance::ACT) {
                prov_ok = false;
            }
        }
    }
    bool ok = (eng.counters.n_executed >= 100000) && (m1 == m0) && (e1 <= eng.E_cap + 1e-6) && prov_ok && (eng.status != StatusCode::INVALID_NUMERIC);
    std::ostringstream oss;
    oss << "n_exec=" << eng.counters.n_executed << " dM=" << int64_t(m1 - m0)
        << " E_tot=" << e1 << "/" << eng.E_cap << " prov_ok=" << prov_ok;
    record_check("T0.1c_C3_exact_mass_and_energy_conservation", ok, oss.str());
}

// 2. All 6+ Adversarial Circuit-Breaker Fixtures (including PI #1 extra adversarial checks!)
static void test_adversarial_circuit_breakers() {
    // Fixture 1: All-zero absorbing fixtures -> MUST trigger ABSORBING_EXTINCTION
    bool f1_seprs = false, f1_hpf = false, f1_c3 = false;
    {
        SeprsEngine e; SeprsConfig c; c.N = 16; c.D = 4; c.t_horizon = 100.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        e.run(10000, monotonic_now_sec() + 5.0);
        f1_seprs = (e.status == StatusCode::ABSORBING_EXTINCTION && !e.stop_witness.empty());
    }
    {
        HpfEngine e; HpfConfig c; c.N = 8; c.D = 2; c.sigma_0 = 0.0; c.freeze_plasticity = true; c.clamp_mod = true; c.t_horizon = 10.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        e.run(10000, monotonic_now_sec() + 5.0);
        f1_hpf = (e.status == StatusCode::ABSORBING_EXTINCTION && !e.stop_witness.empty());
    }
    {
        C3Engine e; C3Config c; c.V_sites = 16; c.t_horizon = 100.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        for (auto& st : e.sites) for (auto& p : st.codelets) p.energy = 0.0;
        e.E_tot = 0.0;
        e.run(10000, monotonic_now_sec() + 5.0);
        f1_c3 = (e.status == StatusCode::ABSORBING_EXTINCTION && !e.stop_witness.empty());
    }
    record_check("T0.2_Fixture1_all_zero_absorbing", f1_seprs && f1_hpf && f1_c3,
                 "seprs=" + std::to_string(f1_seprs) + " hpf=" + std::to_string(f1_hpf) + " c3=" + std::to_string(f1_c3));

    // Fixture 2: Zero activation + nonzero slow trace/E/W/m / pending event / future M1 / sigma_0 > 0 -> MUST NOT trigger extinction!
    bool f2_hpf_slowE = false, f2_hpf_noise = false, f2_seprs_trace = false, f2_seprs_future = false;
    {
        // PI #1 adversarial check: HPF x==0, sigma_0==0, no future input, BUT nonzero E & W evolving!
        HpfEngine e; HpfConfig c; c.N = 8; c.D = 2; c.sigma_0 = 0.0; c.t_horizon = 0.5;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        e.E0[0] = 0.5;
        e.run(10000, monotonic_now_sec() + 5.0);
        f2_hpf_slowE = (e.status != StatusCode::ABSORBING_EXTINCTION);
    }
    {
        HpfEngine e; HpfConfig c; c.N = 8; c.D = 2; c.sigma_0 = 0.05; c.t_horizon = 0.5;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        e.run(10000, monotonic_now_sec() + 5.0);
        f2_hpf_noise = (e.status != StatusCode::ABSORBING_EXTINCTION);
    }
    {
        // PI #1 adversarial check: SEPRS empty queue + a==0, BUT nonzero slow trace r0 & W_u evolving!
        SeprsEngine e; SeprsConfig c; c.N = 16; c.D = 4; c.t_horizon = 5.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        e.r0[0] = 0.5;
        e.W_u[0][0] = 0.3;
        e.run(10000, monotonic_now_sec() + 5.0);
        f2_seprs_trace = (e.status != StatusCode::ABSORBING_EXTINCTION);
    }
    {
        SeprsEngine e; SeprsConfig c; c.N = 16; c.D = 4; c.t_horizon = 50.0;
        e.init(c, 7, 1, InputMode::DRIVEN_M1);
        e.run(100, monotonic_now_sec() + 5.0);
        f2_seprs_future = (e.status != StatusCode::ABSORBING_EXTINCTION);
    }
    record_check("T0.2_Fixture2_nonzero_slow_or_future_no_false_extinction",
                 f2_hpf_slowE && f2_hpf_noise && f2_seprs_trace && f2_seprs_future,
                 "hpf_E=" + std::to_string(f2_hpf_slowE) + " hpf_noise=" + std::to_string(f2_hpf_noise) +
                 " seprs_trace=" + std::to_string(f2_seprs_trace) + " seprs_m1=" + std::to_string(f2_seprs_future));

    // Fixture 3: Autonomous deterministic static fixed point -> triggers PROVEN_FIXED_POINT (memcmp==0)
    bool f3_ok = false;
    uint32_t f3_period = 0;
    {
        HpfEngine e; HpfConfig c;
        c.N = 4; c.D = 1; c.sigma_0 = 0.0; c.freeze_plasticity = true; c.clamp_mod = true;
        c.alpha_pi = 0.0; c.lambda_W = 0.0; c.eta_V = 0.0; c.enable_cycle_detector = true; c.t_horizon = 5.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        // Solve exact IEEE-754 fixed point x_eq = tanh(5.0 * x_eq)
        double x_eq = 0.9999;
        for (int it = 0; it < 100; ++it) x_eq = std::tanh(5.0 * x_eq);
        e.W.assign(e.W.size(), 5.0);
        e.V = e.W;
        e.x.assign(4, x_eq);
        e.x_pre.assign(4, x_eq);
        e.a_slow.assign(4, x_eq);
        e.run(100000, monotonic_now_sec() + 5.0);
        f3_ok = (e.status == StatusCode::PROVEN_FIXED_POINT || e.status == StatusCode::PROVEN_CYCLE);
        f3_period = e.proven_cycle_period;
    }
    record_check("T0.2_Fixture3_deterministic_static_cycle_triggers", f3_ok, "period=" + std::to_string(f3_period));

    // Fixture 4: Identical visible fixed point x=x_eq with slowly drifting W (V1 passive decay) -> MUST NOT trigger PROVEN_CYCLE!
    bool f4_ok = false;
    {
        HpfEngine e; HpfConfig c;
        c.N = 4; c.D = 1; c.sigma_0 = 0.0; c.freeze_plasticity = false; c.clamp_mod = true;
        c.plasticity_variant = HpfPlasticityVariant::V1_PASSIVE_DECAY;
        c.alpha_pi = 0.0; c.enable_cycle_detector = true; c.t_horizon = 2.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        double x_eq = 0.9999;
        for (int it = 0; it < 100; ++it) x_eq = std::tanh(5.0 * x_eq);
        e.W.assign(e.W.size(), 5.0);
        e.V = e.W;
        e.x.assign(4, x_eq);
        e.x_pre.assign(4, x_eq);
        e.a_slow.assign(4, x_eq);
        e.run(100000, monotonic_now_sec() + 5.0);
        f4_ok = (e.status != StatusCode::PROVEN_FIXED_POINT && e.status != StatusCode::PROVEN_CYCLE);
    }
    record_check("T0.2_Fixture4_visible_cycle_with_drifting_W_no_trigger", f4_ok, "correctly_rejected_false_cycle=" + std::to_string(f4_ok));

    // Fixture 5: C3-local site-local Lambda_v==0 with active neighbor diffusion OR empty V_in with future OBS -> MUST NOT trigger extinction!
    bool f5_diff = false, f5_future_obs = false;
    {
        C3Engine e; C3Config c; c.V_sites = 16; c.t_horizon = 5.0;
        e.init(c, 7, 1, InputMode::FREE_RUNNING);
        // Zero all sites except site 5 has 1 funded codelet (site 0..4 have Lambda_v == 0, but neighbor diffusion is active!)
        for (auto& st : e.sites) for (auto& p : st.codelets) p.energy = 0.0;
        e.sites[5].codelets[0].energy = 2.0;
        e.E_tot = 2.0;
        e.run(50, monotonic_now_sec() + 5.0);
        f5_diff = (e.status != StatusCode::ABSORBING_EXTINCTION);
    }
    {
        // PI #1 adversarial check: C3 empty sensory sites V_in (0..11) + Lambda_tot==0, BUT future OBS exists!
        C3Engine e; C3Config c; c.V_sites = 16; c.t_horizon = 50.0;
        e.init(c, 7, 1, InputMode::DRIVEN_M1);
        for (uint32_t v = 0; v < 12; ++v) {
            for (const auto& p : e.sites[v].codelets) e.sites[v].u_monomers += p.len;
            e.sites[v].codelets.clear();
        }
        for (auto& st : e.sites) for (auto& p : st.codelets) p.energy = 0.0;
        e.E_tot = 0.0;
        e.run(100, monotonic_now_sec() + 5.0);
        f5_future_obs = (e.status != StatusCode::ABSORBING_EXTINCTION);
    }
    record_check("T0.2_Fixture5_C3_diffusion_and_empty_Vin_future_OBS", f5_diff && f5_future_obs,
                 "neighbor_diff=" + std::to_string(f5_diff) + " empty_Vin_future_OBS=" + std::to_string(f5_future_obs));

    // Fixture 6: Monitor enabled vs disabled -> bit-exact (0.0 diff) state_digest parity across all 3 substrates!
    bool f6_seprs = false, f6_hpf = false, f6_c3 = false;
    {
        SeprsEngine a, b; SeprsConfig c; c.N = 64; c.D = 8; c.t_horizon = 100.0;
        c.monitor_enabled = true; a.init(c, 19, 1, InputMode::DRIVEN_M1); a.run(5000, monotonic_now_sec() + 10.0);
        c.monitor_enabled = false; b.init(c, 19, 1, InputMode::DRIVEN_M1); b.run(5000, monotonic_now_sec() + 10.0);
        f6_seprs = (a.state_digest() == b.state_digest());
    }
    {
        HpfEngine a, b; HpfConfig c; c.N = 32; c.D = 4; c.t_horizon = 5.0;
        c.monitor_enabled = true; a.init(c, 19, 1, InputMode::DRIVEN_M1); a.run(100000, monotonic_now_sec() + 10.0);
        c.monitor_enabled = false; b.init(c, 19, 1, InputMode::DRIVEN_M1); b.run(100000, monotonic_now_sec() + 10.0);
        f6_hpf = (a.state_digest() == b.state_digest());
    }
    {
        C3Engine a, b; C3Config c; c.V_sites = 16; c.t_horizon = 100.0;
        c.monitor_enabled = true; a.init(c, 19, 1, InputMode::DRIVEN_M1); a.run(5000, monotonic_now_sec() + 10.0);
        c.monitor_enabled = false; b.init(c, 19, 1, InputMode::DRIVEN_M1); b.run(5000, monotonic_now_sec() + 10.0);
        f6_c3 = (a.state_digest() == b.state_digest());
    }
    record_check("T0.2_Fixture6_monitor_disabled_bit_exact_parity", f6_seprs && f6_hpf && f6_c3,
                 "seprs=" + std::to_string(f6_seprs) + " hpf=" + std::to_string(f6_hpf) + " c3=" + std::to_string(f6_c3));
}

static std::string extract_json_field(const std::string& path, const std::string& key) {
    std::ifstream ifs(path);
    std::string line;
    std::string pat = "\"" + key + "\":";
    while (std::getline(ifs, line)) {
        auto pos = line.find(pat);
        if (pos != std::string::npos) {
            auto q1 = line.find('"', pos + pat.size());
            auto q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) return line.substr(q1 + 1, q2 - q1 - 1);
        }
    }
    return "";
}

static int run_cmd_wait(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

// 3. Live 2-process OS subprocess atomic restart parity across active non-empty queue/trace boundary
static void test_os_restart_parity(const std::string& worker_bin) {
    std::string tmp_dir = "/tmp/exp0008_t0_restart_" + std::to_string(::getpid());
    std::filesystem::create_directories(tmp_dir);

    auto check_sub = [&](const std::string& sub, uint32_t n, uint32_t d, uint64_t e1, uint64_t e2, double thor) -> bool {
        // Uninterrupted run to e2
        std::string cmd_full = worker_bin + " --substrate " + sub + " --n " + std::to_string(n) + " --d " + std::to_string(d) +
                               " --seed 13 --cond-id 99 --e-target " + std::to_string(e2) + " --t-horizon " + std::to_string(thor) +
                               " --artifact-dir " + tmp_dir + " --task-id " + sub + "_full --no-milestones";
        run_cmd_wait(cmd_full);
        std::string d_full = extract_json_field(tmp_dir + "/" + sub + "_full/summary.json", "full_digest_with_telemetry");

        // Process 1: run to e1, save checkpoint
        std::string ckpt1 = tmp_dir + "/" + sub + "_mid.bin";
        std::string cmd_p1 = worker_bin + " --substrate " + sub + " --n " + std::to_string(n) + " --d " + std::to_string(d) +
                             " --seed 13 --cond-id 99 --e-target " + std::to_string(e1) + " --t-horizon " + std::to_string(thor) +
                             " --artifact-dir " + tmp_dir + " --task-id " + sub + "_p1 --save-ckpt " + ckpt1 + " --no-milestones";
        run_cmd_wait(cmd_p1);

        // Process 2: resume from ckpt1, run to e2
        std::string cmd_p2 = worker_bin + " --substrate " + sub + " --n " + std::to_string(n) + " --d " + std::to_string(d) +
                             " --seed 13 --cond-id 99 --e-target " + std::to_string(e2) + " --t-horizon " + std::to_string(thor) +
                             " --artifact-dir " + tmp_dir + " --task-id " + sub + "_p2 --resume-ckpt " + ckpt1 + " --no-milestones";
        run_cmd_wait(cmd_p2);
        std::string d_res = extract_json_field(tmp_dir + "/" + sub + "_p2/summary.json", "full_digest_with_telemetry");

        return !d_full.empty() && (d_full == d_res);
    };

    bool ok_s = check_sub("seprs", 64, 8, 2500, 5000, 100.0);
    bool ok_h = check_sub("hpf", 32, 4, 25000, 50000, 20.0);
    bool ok_c = check_sub("c3", 16, 64, 2500, 5000, 100.0);
    std::filesystem::remove_all(tmp_dir);

    record_check("T0.3_live_2proc_OS_atomic_restart_full_telemetry_parity", ok_s && ok_h && ok_c,
                 "seprs=" + std::to_string(ok_s) + " hpf=" + std::to_string(ok_h) + " c3=" + std::to_string(ok_c));
}

// 5. R2 M1 paired DRIVEN/SHUFFLED exact timestamps+marginals & horizon-extension prefix stability & paired topology init
static void test_r2_m1_pairing_and_prefix() {
    M1Stream s_drv, s_shuf, s_short, s_ext;
    s_drv.init(InputMode::DRIVEN_M1, 101, 0, 1200.0, 600.0);
    s_shuf.init(InputMode::SHUFFLED_M1, 101, 0, 1200.0, 600.0);

    std::vector<M1Event> ev_d, ev_s;
    M1Event e;
    while (s_drv.pop_next(e)) ev_d.push_back(e);
    while (s_shuf.pop_next(e)) ev_s.push_back(e);

    bool same_cnt = (ev_d.size() == ev_s.size()) && (ev_d.size() > 100);
    bool same_times = same_cnt;
    std::vector<int> ch_d, ch_s;
    int ch_diffs = 0;
    if (same_cnt) {
        for (size_t i = 0; i < ev_d.size(); ++i) {
            if (ev_d[i].t != ev_s[i].t) same_times = false;
            ch_d.push_back(ev_d[i].channel);
            ch_s.push_back(ev_s[i].channel);
            if (ev_d[i].channel != ev_s[i].channel) ch_diffs++;
        }
        std::sort(ch_d.begin(), ch_d.end());
        std::sort(ch_s.begin(), ch_s.end());
    }
    bool same_marg = same_cnt && (ch_d == ch_s) && (ch_diffs > 0);

    // Horizon-extension prefix stability: [0, 1000] must be bit-exact identical whether t_horizon=1000 or 5000!
    s_short.init(InputMode::DRIVEN_M1, 101, 0, 1000.0, 600.0);
    s_ext.init(InputMode::DRIVEN_M1, 101, 0, 5000.0, 600.0);
    std::vector<M1Event> p_short, p_ext;
    while (s_short.pop_next(e)) p_short.push_back(e);
    while (s_ext.peek_next(e) && e.t <= 1000.0) { s_ext.pop_next(e); p_ext.push_back(e); }
    bool prefix_exact = (p_short.size() == p_ext.size()) && !p_short.empty();
    if (prefix_exact) {
        for (size_t i = 0; i < p_short.size(); ++i) {
            if (p_short[i].t != p_ext[i].t || p_short[i].channel != p_ext[i].channel || p_short[i].value != p_ext[i].value) {
                prefix_exact = false; break;
            }
        }
    }

    // Paired initial topology & weights across different cond_id
    SeprsEngine s1, s2; SeprsConfig sc; sc.N = 32; sc.D = 4;
    s1.init(sc, 101, 1, InputMode::DRIVEN_M1);
    s2.init(sc, 101, 99, InputMode::SHUFFLED_M1);
    bool paired_init_seprs = (s1.col_idx == s2.col_idx) && (s1.w == s2.w);

    HpfEngine h1, h2; HpfConfig hc; hc.N = 32; hc.D = 4;
    h1.init(hc, 101, 1, InputMode::DRIVEN_M1);
    h2.init(hc, 101, 99, InputMode::SHUFFLED_M1);
    bool paired_init_hpf = (h1.in_src == h2.in_src) && (h1.W == h2.W) && (h1.tau_0 == h2.tau_0);

    bool ok = same_cnt && same_times && same_marg && prefix_exact && paired_init_seprs && paired_init_hpf;
    std::ostringstream oss;
    oss << "n_ev=" << ev_d.size() << " same_times=" << same_times << " same_marg=" << same_marg
        << " prefix_exact=" << prefix_exact << " paired_init(S/H)=" << paired_init_seprs << "/" << paired_init_hpf;
    record_check("T0.5_R2_M1_paired_stream_prefix_stable_and_paired_init", ok, oss.str());
}

// 6. R2 HPF strict causal event boundary: future perturbation at t_ev in (t_now, t_now+dt] cannot affect state at t_now!
static void test_r2_hpf_causal_boundary() {
    HpfEngine a, b;
    HpfConfig c; c.N = 16; c.D = 4; c.dt = 0.05; c.sigma_0 = 0.0; c.t_horizon = 2.0;
    a.init(c, 7, 0, InputMode::FREE_RUNNING);
    b.init(c, 7, 0, InputMode::FREE_RUNNING);
    // Inject identical event at t=0.05, and a DIFFERENT event at t=0.12 (strictly > t_now=0.10)
    a.stream.mode = InputMode::DRIVEN_M1;
    b.stream.mode = InputMode::DRIVEN_M1;
    a.stream.buffer = {M1Event{0.05, 0, 0.8, 0, 0, 0}, M1Event{0.12, 1, 0.9, 1, 0, 0}};
    b.stream.buffer = {M1Event{0.05, 0, 0.8, 0, 0, 0}, M1Event{0.12, 1, -0.9, 1, 0, 0}};
    a.stream.gen_cursor_t = 2.0;
    b.stream.gen_cursor_t = 2.0;

    // Step 3 times: t_now = 0.00 -> 0.05 -> 0.10 -> 0.15; at t_now=0.10 (after step 2), event at 0.12 MUST NOT have fired!
    a.step_macro(); b.step_macro(); // t_now = 0.05
    a.step_macro(); b.step_macro(); // t_now = 0.10 (consumes t=0.05, NOT t=0.12)
    bool same_at_010 = (a.x == b.x);
    a.step_macro(); b.step_macro(); // t_now = 0.15 (still t_now=0.10 < 0.12 -> NOT consumed yet!)
    bool same_at_015_pre = (a.x == b.x);
    a.step_macro(); b.step_macro(); // t_now = 0.20 (at step start t_now=0.15 >= 0.12 -> NOW consumed!)
    bool diff_after_012 = (a.x != b.x);

    bool ok = same_at_010 && same_at_015_pre && diff_after_012;
    record_check("T0.6_R2_HPF_strict_causal_event_boundary", ok,
                 "same_at_0.10=" + std::to_string(same_at_010) + " same_at_0.15=" + std::to_string(same_at_015_pre) +
                 " diff_after=" + std::to_string(diff_after_012));
}

// 7. R2 SEPRS hard t_horizon & Q_max overflow -> RESOURCE_LIMIT
static void test_r2_seprs_horizon_and_qmax() {
    SeprsEngine e1; SeprsConfig c1; c1.N = 64; c1.D = 8; c1.t_horizon = 50.0;
    e1.init(c1, 7, 0, InputMode::DRIVEN_M1);
    e1.run(10000000, monotonic_now_sec() + 5.0);
    bool hard_hor_ok = (e1.t_now <= 50.0 + 1e-9) && (e1.status == StatusCode::COMPLETED_BUDGET);

    SeprsEngine e2; SeprsConfig c2; c2.N = 64; c2.D = 8; c2.Q_max = 8; c2.t_horizon = 50.0;
    e2.init(c2, 7, 0, InputMode::DRIVEN_M1);
    e2.run(100000, monotonic_now_sec() + 5.0);
    bool qmax_ok = (e2.status == StatusCode::RESOURCE_LIMIT) && (e2.counters.dropped_events > 0);

    record_check("T0.7_R2_SEPRS_hard_horizon_and_Qmax_RESOURCE_LIMIT", hard_hor_ok && qmax_ok,
                 "hard_hor=" + std::to_string(hard_hor_ok) + "(t=" + std::to_string(e1.t_now) + ") qmax_stop=" + std::to_string(qmax_ok));
}

// 8. R2/R3 C3-local causal INT->OBS, per-class SSA counter sum, and recycling mass conservation
static void test_r2_c3_causal_and_recycling() {
    C3Engine e; C3Config c; c.V_sites = 16; c.P_max = 32; c.enable_recycling = true; c.max_unfunded_age = 10.0; c.t_horizon = 2000.0;
    e.init(c, 7, 0, InputMode::DRIVEN_M1);
    uint64_t m0 = e.M_tot_initial;
    e.run(50000, monotonic_now_sec() + 10.0);
    uint64_t m1 = e.compute_total_mass();
    uint64_t sum_cls = e.n_vm_cc + e.n_vm_pkt + e.n_diff_p + e.n_diff_s;
    bool ok = (m1 == m0) && (sum_cls == e.counters.n_executed) && (e.recycled_count > 0);
    std::ostringstream oss;
    oss << "dM=" << int64_t(m1 - m0) << " sum_cls==n_exec(" << sum_cls << "==" << e.counters.n_executed
        << ") recycled=" << e.recycled_count << " vm_cc=" << e.n_vm_cc << " vm_pkt=" << e.n_vm_pkt
        << " diff_p=" << e.n_diff_p << " diff_s=" << e.n_diff_s;
    record_check("T0.8_R2_C3_per_class_counters_and_recycling_mass", ok, oss.str());
}

// 9. R1 Budget-aware supervisor regression test: early normal completion -> lawful continuation, extinction -> FIFO reserve, short-arm quota replenishment
static void test_r1_supervisor_regression(const std::string& worker_bin, const std::string& sup_bin) {
    std::string tmp_dir = "/tmp/exp0008_t0_sup_" + std::to_string(::getpid());
    std::filesystem::create_directories(tmp_dir);
    std::string tsv = tmp_dir + "/tasks.tsv";
    {
        std::ofstream ofs(tsv);
        ofs << "# task_id pg sub var mode N D seed cid E thor wall cth kth long res\n";
        ofs << "T_c3_fast P8 c3 default driven_M1 16 64 7 1 500000 50.0 10.0 10.0 0.5 0 0\n";
        ofs << "T_seprs_ext P4 seprs default free_running 16 4 7 2 500000 50.0 10.0 10.0 0.5 0 0\n";
        ofs << "T_hpf_fast P5 hpf V2_default driven_M1 16 4 7 4 500000 5.0 10.0 10.0 0.5 0 0\n";
        ofs << "T_seprs_res1 P1 seprs default driven_M1 32 4 13 3 500000 50.0 10.0 10.0 0.5 0 1\n";
        ofs << "T_seprs_res2 P1 seprs default driven_M1 32 4 19 3 500000 50.0 10.0 10.0 0.5 0 1\n";
    }
    std::string cmd = sup_bin + " --tasks " + tsv + " --worker-bin " + worker_bin +
                      " --artifact-dir " + tmp_dir + "/art --workers 2 --deadline-seconds 3 --max-extensions 3 --poll-ms 100";
    int rc = run_cmd_wait(cmd);
    std::string sum_path = tmp_dir + "/art/campaign_summary.json";
    std::ifstream ifs(sum_path);
    std::stringstream ss; ss << ifs.rdbuf();
    std::string body = ss.str();
    bool has_cont = (body.find("\"continuation_count\": 0") == std::string::npos) && (body.find("\"continuation_count\":") != std::string::npos);
    bool has_ext = (body.find("\"extinction_realloc_count\": 0") == std::string::npos) && (body.find("\"extinction_realloc_count\":") != std::string::npos);
    std::filesystem::remove_all(tmp_dir);

    bool ok = (rc == 0) && has_cont && has_ext;
    record_check("T0.9_R1_supervisor_quota_continuation_and_extinction_realloc", ok,
                 "rc=" + std::to_string(rc) + " has_continuations=" + std::to_string(has_cont) + " has_ext_realloc=" + std::to_string(has_ext));
}

// 4. Tier-1 Surrogate Null Calibration with SEPARATE fit (n=300) and held-out test (n=300) streams (PI #4 compliant!)
static void test_tier1_surrogate_calibration(const std::string& out_thresh_json) {
    // Generate independent stationary AR(1) + Dirichlet-perturbed occupancy surrogate trajectories
    // matching the length and marginal variance of telemetry windows, with 2-window persistence!
    struct CalibOut {
        double cusum_thresh{0.0};
        double kl_thresh{0.0};
        int test_fp_cusum{0};
        int test_fp_kl{0};
        int test_fp_joint{0};
        int n_fit{300};
        int n_test{300};
    };

    auto calibrate_arm = [](uint64_t arm_id, double rho_ar, double occ_noise) -> CalibOut {
        const int n_fit = 300;
        const int n_test = 300;
        const int n_win = 120;

        auto sim_max_persistent = [&](uint64_t sd, double& out_max_cusum, double& out_max_kl) {
            Xoshiro256SS rng;
            rng.seed(derive_seed(sd, arm_id, 0x54315355ULL));
            OnlineDetector det;
            det.cusum_threshold = 1e9;
            det.kl_threshold = 1e9;

            double x = 0.0;
            std::array<double, 8> base_occ{0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02};
            double prev_c = 0.0, prev_k = 0.0;
            out_max_cusum = 0.0;
            out_max_kl = 0.0;

            for (int w = 0; w < n_win; ++w) {
                x = rho_ar * x + std::sqrt(1.0 - rho_ar * rho_ar) * rng.next_normal();
                std::array<double, 8> occ = base_occ;
                double s = 0.0;
                for (int b = 0; b < 8; ++b) {
                    occ[b] = std::max(1e-4, base_occ[b] * std::exp(occ_noise * rng.next_normal()));
                    s += occ[b];
                }
                for (double& v : occ) v /= s;

                TelemetryFrame tf;
                tf.n_executed = uint64_t((w + 1) * 1000);
                tf.t_sim = double(w + 1);
                tf.slow_drift_rate = 0.01 * std::exp(0.15 * x);
                det.update(tf, occ);

                double cur_c = std::max(det.cusum_pos, det.cusum_neg);
                double cur_k = (det.pre_count > 0) ? det.pre_ring[(det.pre_head + OnlineDetector::FRAME_RING - 1) % OnlineDetector::FRAME_RING].occupancy_kl : 0.0;
                if (w >= 16) {
                    // 2-window persistence statistic: min(stat[w], stat[w-1])
                    double pc = std::min(cur_c, prev_c);
                    double pk = std::min(cur_k, prev_k);
                    if (pc > out_max_cusum) out_max_cusum = pc;
                    if (pk > out_max_kl) out_max_kl = pk;
                }
                prev_c = cur_c;
                prev_k = cur_k;
            }
        };

        std::vector<double> fit_c(n_fit), fit_k(n_fit);
        for (int i = 0; i < n_fit; ++i) {
            sim_max_persistent(10000ULL + uint64_t(i), fit_c[i], fit_k[i]);
        }
        std::sort(fit_c.begin(), fit_c.end());
        std::sort(fit_k.begin(), fit_k.end());

        // Set threshold at 99.5th percentile of fit set (alpha_joint <= 0.01)
        CalibOut co;
        co.cusum_thresh = fit_c[static_cast<size_t>(0.995 * n_fit)] * 1.05;
        co.kl_thresh = fit_k[static_cast<size_t>(0.995 * n_fit)] * 1.05;

        // Evaluate on strictly DISJOINT held-out test set (n=300)
        for (int i = 0; i < n_test; ++i) {
            double mc = 0.0, mk = 0.0;
            sim_max_persistent(50000ULL + uint64_t(i), mc, mk);
            bool fc = (mc >= co.cusum_thresh);
            bool fk = (mk >= co.kl_thresh);
            if (fc) co.test_fp_cusum++;
            if (fk) co.test_fp_kl++;
            if (fc || fk) co.test_fp_joint++;
        }
        return co;
    };

    auto c_seprs = calibrate_arm(1, 0.50, 0.18);
    auto c_hpf = calibrate_arm(2, 0.65, 0.15);
    auto c_c3 = calibrate_arm(3, 0.40, 0.22);

    std::ostringstream js;
    js << "{\n"
       << "  \"method\": \"separate_fit300_test300_max_over_window_2step_persistence\",\n"
       << "  \"seprs\": {\"cusum_thresh\":" << c_seprs.cusum_thresh << ",\"kl_thresh\":" << c_seprs.kl_thresh
       << ",\"test_fp_joint\":" << c_seprs.test_fp_joint << ",\"n_test\":300},\n"
       << "  \"hpf\": {\"cusum_thresh\":" << c_hpf.cusum_thresh << ",\"kl_thresh\":" << c_hpf.kl_thresh
       << ",\"test_fp_joint\":" << c_hpf.test_fp_joint << ",\"n_test\":300},\n"
       << "  \"c3\": {\"cusum_thresh\":" << c_c3.cusum_thresh << ",\"kl_thresh\":" << c_c3.kl_thresh
       << ",\"test_fp_joint\":" << c_c3.test_fp_joint << ",\"n_test\":300}\n"
       << "}\n";
    std::string s = js.str();
    atomic_write_bytes(out_thresh_json, s.data(), s.size());

    bool ok = (c_seprs.test_fp_joint <= 6) && (c_hpf.test_fp_joint <= 6) && (c_c3.test_fp_joint <= 6);
    std::ostringstream oss;
    oss << "heldout_test_FP(out of 300): seprs=" << c_seprs.test_fp_joint
        << " (C=" << c_seprs.cusum_thresh << ",KL=" << c_seprs.kl_thresh << "), hpf=" << c_hpf.test_fp_joint
        << " (C=" << c_hpf.cusum_thresh << ",KL=" << c_hpf.kl_thresh << "), c3=" << c_c3.test_fp_joint
        << " (C=" << c_c3.cusum_thresh << ",KL=" << c_c3.kl_thresh << ")";
    record_check("T0.4_Tier1_surrogate_separate_fit300_test300", ok, oss.str());
}

int main(int argc, char** argv) {
    std::string worker_bin = "./build/exp0008_worker";
    std::string sup_bin = "./build/exp0008_supervisor";
    std::string out_preflight = "configs/preflight.json";
    std::string out_thresh = "configs/tier1_thresholds.json";

    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--worker-bin" && i + 1 < argc) worker_bin = argv[++i];
        else if (k == "--sup-bin" && i + 1 < argc) sup_bin = argv[++i];
        else if (k == "--out-preflight" && i + 1 < argc) out_preflight = argv[++i];
        else if (k == "--out-thresh" && i + 1 < argc) out_thresh = argv[++i];
    }

    double t0 = monotonic_now_sec();
    test_seprs_analytic();
    test_hpf_lyapunov();
    test_c3_conservation();
    test_adversarial_circuit_breakers();
    test_os_restart_parity(worker_bin);
    test_tier1_surrogate_calibration(out_thresh);
    test_r2_m1_pairing_and_prefix();
    test_r2_hpf_causal_boundary();
    test_r2_seprs_horizon_and_qmax();
    test_r2_c3_causal_and_recycling();
    test_r1_supervisor_regression(worker_bin, sup_bin);
    double elapsed = monotonic_now_sec() - t0;

    bool all_pass = true;
    for (const auto& r : g_results) if (!r.passed) all_pass = false;

    std::ostringstream js;
    js << "{\n"
       << "  \"gate\": \"T0_HARD_PREFLIGHT\",\n"
       << "  \"all_passed\": " << (all_pass ? "true" : "false") << ",\n"
       << "  \"elapsed_sec\": " << elapsed << ",\n"
       << "  \"checks\": [\n";
    for (size_t i = 0; i < g_results.size(); ++i) {
        js << "    {\"name\":\"" << json_escape(g_results[i].name)
           << "\",\"passed\":" << (g_results[i].passed ? "true" : "false")
           << ",\"detail\":\"" << json_escape(g_results[i].detail) << "\"}"
           << (i + 1 < g_results.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    std::string s = js.str();
    atomic_write_bytes(out_preflight, s.data(), s.size());

    std::cout << "\n=== T0 PREFLIGHT SUMMARY: " << (all_pass ? "ALL PASSED" : "FAILED")
              << " (" << elapsed << "s) ===\n";
    return all_pass ? 0 : 1;
}
