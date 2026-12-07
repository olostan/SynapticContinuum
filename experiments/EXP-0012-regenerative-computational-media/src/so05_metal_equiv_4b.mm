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
#include <sstream>
#include <string>
#include <sys/utsname.h>
#include <vector>

#if !__has_feature(objc_arc)
#error "so05_metal_equiv_4b.mm requires ARC (-fobjc-arc)"
#endif

namespace {

using namespace exp0012;
using Clock = std::chrono::steady_clock;

std::string g_device_name;
std::vector<std::string> g_family_json;
std::vector<std::string> g_freeze_json;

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

struct TraceStats {
    double bursts_a = 0.0;
    double bursts_b = 0.0;
    double dwell_a = 0.0;
    double dwell_b = 0.0;
    double mean_a = 0.0;
    double mean_b = 0.0;
    double win500_a = 0.0;
    double win500_b = 0.0;
    double mean_w_ek8 = 0.0;
};

TraceStats analyze_trace(const std::vector<double>& a_ts, const std::vector<double>& b_ts,
                         const So02Graph& g, const So04F12State& final_st) {
    TraceStats ts;
    const uint32_t T = static_cast<uint32_t>(a_ts.size());
    const uint32_t t0 = 1000;
    const uint32_t t_win = 4500;
    const double th = 0.05;

    bool in_a = false, in_b = false;
    uint32_t act_a = 0, act_b = 0, cnt_a = 0, cnt_b = 0;
    double sum_a = 0.0, sum_b = 0.0, w_a = 0.0, w_b = 0.0;

    for (uint32_t t = t0; t < T; ++t) {
        double av = a_ts[t], bv = b_ts[t];
        sum_a += av;
        sum_b += bv;
        if (av > th) {
            act_a++;
            if (!in_a) { cnt_a++; in_a = true; }
        } else {
            in_a = false;
        }
        if (bv > th) {
            act_b++;
            if (!in_b) { cnt_b++; in_b = true; }
        } else {
            in_b = false;
        }
        if (t >= t_win) {
            w_a += av;
            w_b += bv;
        }
    }
    double len = static_cast<double>(T - t0);
    double wlen = static_cast<double>(T - t_win);
    ts.bursts_a = static_cast<double>(cnt_a);
    ts.bursts_b = static_cast<double>(cnt_b);
    ts.dwell_a = (cnt_a > 0) ? (static_cast<double>(act_a) / cnt_a) : 0.0;
    ts.dwell_b = (cnt_b > 0) ? (static_cast<double>(act_b) / cnt_b) : 0.0;
    ts.mean_a = sum_a / len;
    ts.mean_b = sum_b / len;
    ts.win500_a = w_a / wlen;
    ts.win500_b = w_b / wlen;

    double w_sum = 0.0; uint64_t w_cnt = 0;
    for (size_t e = 0; e < g.src.size(); ++e) {
        if (g.edge_kind[e] == 8) { w_sum += final_st.p2.s.w_e[e]; w_cnt++; }
    }
    ts.mean_w_ek8 = (w_cnt > 0) ? (w_sum / w_cnt) : 0.0;
    return ts;
}

bool run_freeze_plasticity_check(uint32_t N, PersistentPool& pool) {
    auto cfg = make_f12_cfg(So04Family::SO04_DUALCOMP_P2);
    So02Graph g = build_so02_graph(N, 1, 7171ULL + N, cfg.p2.base.b_angle_jitter);
    So04F12State init_st;
    init_st.init(g, cfg, 7172ULL);

    const uint32_t T = 1000;
    std::vector<So05ArmInput> inputs(T);
    for (uint32_t t = 0; t < 17; ++t) {
        inputs[t].branch = 0; inputs[t].t_rel = t; inputs[t].amp_scale = 1.0f;
    }

    So05MetalEngine eng(g, cfg, 1);
    if (!eng.is_ready()) return false;
    if (g_device_name.empty()) g_device_name = eng.stats().device_name;
    eng.upload_arm_state(0, init_st);
    eng.set_arm_control(0, So02Intervention::FREEZE_PLASTICITY);
    eng.run_steps(T, 128, false, inputs.data());

    So04F12State st_cpu = init_st;
    for (uint32_t t = 0; t < T; ++t) {
        if (t <= 16) inject_so02_cue(g, st_cpu.p2.s, 0, t, 1.0f);
        step_so04_f12(g, st_cpu, cfg, pool, So02Intervention::FREEZE_PLASTICITY);
    }
    So04F12State st_gpu = init_st;
    eng.download_arm_state(0, st_gpu);

    double max_w_init_diff_cpu = 0.0, max_w_init_diff_gpu = 0.0, max_w_cpu_gpu_diff = 0.0;
    for (size_t e = 0; e < g.src.size(); ++e) {
        max_w_init_diff_cpu = std::max(max_w_init_diff_cpu, std::abs(static_cast<double>(st_cpu.p2.s.w_e[e]) - init_st.p2.s.w_e[e]));
        max_w_init_diff_gpu = std::max(max_w_init_diff_gpu, std::abs(static_cast<double>(st_gpu.p2.s.w_e[e]) - init_st.p2.s.w_e[e]));
        max_w_cpu_gpu_diff = std::max(max_w_cpu_gpu_diff, std::abs(static_cast<double>(st_cpu.p2.s.w_e[e]) - st_gpu.p2.s.w_e[e]));
    }
    bool ok = (max_w_init_diff_cpu == 0.0 && max_w_init_diff_gpu == 0.0 && max_w_cpu_gpu_diff == 0.0);
    std::cout << "  [FREEZE_PLASTICITY N=" << N << " T=" << T << "] " << (ok ? "PASS" : "FAIL")
              << " | w_init_diff(cpu/gpu)=" << std::scientific << max_w_init_diff_cpu << "/" << max_w_init_diff_gpu
              << " | cpu_gpu_w_diff=" << max_w_cpu_gpu_diff << "\n";
    std::ostringstream os;
    os << "{\"N\":" << N << ",\"T\":" << T << ",\"pass\":" << (ok ? "true" : "false")
       << ",\"max_w_init_diff_cpu\":" << std::scientific << max_w_init_diff_cpu
       << ",\"max_w_init_diff_gpu\":" << max_w_init_diff_gpu
       << ",\"max_w_cpu_gpu_diff\":" << max_w_cpu_gpu_diff << "}";
    g_freeze_json.push_back(os.str());
    return ok;
}

bool run_family_4b(uint32_t N, So04Family fam, PersistentPool& pool) {
    const uint32_t T = 5000;
    const uint64_t roots[4] = {101ULL, 202ULL, 303ULL, 404ULL};
    const So02Intervention ivs[4] = {
        So02Intervention::NONE,
        So02Intervention::CUT_BG_TO_A,
        So02Intervention::CUT_A_TO_E,
        So02Intervention::CUT_BG_B_TO_REC_B
    };
    const char* iv_names[4] = {"NONE", "CUT_BG_TO_A", "CUT_A_TO_E", "CUT_BG_B"};

    auto cfg = make_f12_cfg(fam);
    std::cout << "\n=== GATE 4b: " << cfg.name << " (N=" << N << ", T=" << T << ", n=4 roots) ===\n";

    std::vector<So05ArmInput> inputs(T * 4);
    for (uint32_t t = 0; t < T; ++t) {
        int br = -1; uint32_t tr = 0;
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

    TraceStats agg_cpu[4], agg_gpu[4];
    std::vector<std::string> per_root_json;

    for (int r = 0; r < 4; ++r) {
        So02Graph g = build_so02_graph(N, 1, roots[r] * 1000ULL + N, cfg.p2.base.b_angle_jitter);
        So04F12State init_st;
        init_st.init(g, cfg, roots[r]);

        std::vector<uint32_t> idx_a, idx_b;
        for (uint32_t i = 0; i < N; ++i) {
            if (g.role[i] >= 1 && g.role[i] <= 4) idx_a.push_back(i);
            else if (g.role[i] >= 8 && g.role[i] <= 11) idx_b.push_back(i);
        }

        So05MetalEngine eng(g, cfg, 4);
        if (!eng.is_ready()) { std::cerr << "Engine err: " << eng.last_error() << "\n"; return false; }
        if (g_device_name.empty()) g_device_name = eng.stats().device_name;
        for (uint32_t a = 0; a < 4; ++a) {
            eng.upload_arm_state(a, init_st);
            eng.set_arm_control(a, ivs[a]);
        }
        eng.run_steps(T, 128, true, inputs.data());
        std::vector<So05SampleOut> gpu_samples;
        eng.read_samples(gpu_samples, T);

        TraceStats r_cpu[4], r_gpu[4];
        for (uint32_t a = 0; a < 4; ++a) {
            So04F12State st_cpu = init_st;
            std::vector<double> ca(T), cb(T), ga(T), gb(T);
            for (uint32_t t = 0; t < T; ++t) {
                if (inputs[t * 4 + a].branch >= 0) {
                    inject_so02_cue(g, st_cpu.p2.s, inputs[t * 4 + a].branch, inputs[t * 4 + a].t_rel, 1.0f);
                }
                step_so04_f12(g, st_cpu, cfg, pool, ivs[a]);
                double sa = 0.0, sb = 0.0;
                for (uint32_t idx : idx_a) sa += st_cpu.p2.s.a[idx];
                for (uint32_t idx : idx_b) sb += st_cpu.p2.s.a[idx];
                ca[t] = sa / std::max<size_t>(1, idx_a.size());
                cb[t] = sb / std::max<size_t>(1, idx_b.size());

                const auto& gs = gpu_samples[t * 4 + a];
                double gsa = 0.0, gsb = 0.0; uint32_t gna = 0, gnb = 0;
                for (int k = 0; k < 4; ++k) {
                    gsa += gs.a_sum_q[k] / 10000.0; gna += gs.a_cnt[k];
                    gsb += gs.b_sum_q[k] / 10000.0; gnb += gs.b_cnt[k];
                }
                ga[t] = gsa / std::max(1u, gna);
                gb[t] = gsb / std::max(1u, gnb);
            }
            So04F12State st_gpu = init_st;
            eng.download_arm_state(a, st_gpu);
            r_cpu[a] = analyze_trace(ca, cb, g, st_cpu);
            r_gpu[a] = analyze_trace(ga, gb, g, st_gpu);

            agg_cpu[a].bursts_a += r_cpu[a].bursts_a * 0.25;
            agg_cpu[a].bursts_b += r_cpu[a].bursts_b * 0.25;
            agg_cpu[a].dwell_a += r_cpu[a].dwell_a * 0.25;
            agg_cpu[a].dwell_b += r_cpu[a].dwell_b * 0.25;
            agg_cpu[a].mean_a += r_cpu[a].mean_a * 0.25;
            agg_cpu[a].mean_b += r_cpu[a].mean_b * 0.25;
            agg_cpu[a].win500_a += r_cpu[a].win500_a * 0.25;
            agg_cpu[a].win500_b += r_cpu[a].win500_b * 0.25;
            agg_cpu[a].mean_w_ek8 += r_cpu[a].mean_w_ek8 * 0.25;

            agg_gpu[a].bursts_a += r_gpu[a].bursts_a * 0.25;
            agg_gpu[a].bursts_b += r_gpu[a].bursts_b * 0.25;
            agg_gpu[a].dwell_a += r_gpu[a].dwell_a * 0.25;
            agg_gpu[a].dwell_b += r_gpu[a].dwell_b * 0.25;
            agg_gpu[a].mean_a += r_gpu[a].mean_a * 0.25;
            agg_gpu[a].mean_b += r_gpu[a].mean_b * 0.25;
            agg_gpu[a].win500_a += r_gpu[a].win500_a * 0.25;
            agg_gpu[a].win500_b += r_gpu[a].win500_b * 0.25;
            agg_gpu[a].mean_w_ek8 += r_gpu[a].mean_w_ek8 * 0.25;
        }

        // Per-root 500-step window contrast reporting
        std::ostringstream ros;
        ros << std::fixed << std::setprecision(5) << "{\"root\":" << roots[r] << ",\"contrasts\":[";
        std::cout << "  [root=" << roots[r] << "] ";
        for (uint32_t a = 1; a < 4; ++a) {
            double c_da = r_cpu[0].win500_a - r_cpu[a].win500_a;
            double g_da = r_gpu[0].win500_a - r_gpu[a].win500_a;
            double c_db = r_cpu[0].win500_b - r_cpu[a].win500_b;
            double g_db = r_gpu[0].win500_b - r_gpu[a].win500_b;
            std::cout << iv_names[a] << "(dA=" << c_da << "/" << g_da << ",dB=" << c_db << "/" << g_db << ") ";
            ros << "{\"iv\":\"" << iv_names[a] << "\",\"dA_cpu\":" << c_da << ",\"dA_gpu\":" << g_da
                << ",\"dB_cpu\":" << c_db << ",\"dB_gpu\":" << g_db << "}" << (a < 3 ? "," : "");
        }
        std::cout << "\n";
        ros << "]}";
        per_root_json.push_back(ros.str());
    }

    bool fam_ok = true;
    auto rel_err = [](double g, double c) { return std::abs(g - c) / std::max(1.0, c); };
    std::vector<std::string> arm_json, contrast_json;

    for (uint32_t a = 0; a < 4; ++a) {
        double rb_a = rel_err(agg_gpu[a].bursts_a, agg_cpu[a].bursts_a);
        double rb_b = rel_err(agg_gpu[a].bursts_b, agg_cpu[a].bursts_b);
        double rd_a = rel_err(agg_gpu[a].dwell_a, agg_cpu[a].dwell_a);
        double rd_b = rel_err(agg_gpu[a].dwell_b, agg_cpu[a].dwell_b);
        double da = std::abs(agg_gpu[a].mean_a - agg_cpu[a].mean_a);
        double db = std::abs(agg_gpu[a].mean_b - agg_cpu[a].mean_b);
        double dw = std::abs(agg_gpu[a].mean_w_ek8 - agg_cpu[a].mean_w_ek8);

        bool arm_ok = (rb_a <= 0.05 && rb_b <= 0.05 && rd_a <= 0.05 && rd_b <= 0.05 && da <= 0.02 && db <= 0.02 && dw <= 0.02);
        fam_ok &= arm_ok;
        std::cout << std::fixed << std::setprecision(4)
                  << "  [" << iv_names[a] << "] " << (arm_ok ? "PASS" : "FAIL")
                  << " | bursts_A(c/g)=" << agg_cpu[a].bursts_a << "/" << agg_gpu[a].bursts_a << " (rel=" << rb_a << ")"
                  << " | bursts_B=" << agg_cpu[a].bursts_b << "/" << agg_gpu[a].bursts_b << " (rel=" << rb_b << ")"
                  << " | dwell_A=" << agg_cpu[a].dwell_a << "/" << agg_gpu[a].dwell_a << " (rel=" << rd_a << ")"
                  << " | dwell_B=" << agg_cpu[a].dwell_b << "/" << agg_gpu[a].dwell_b << " (rel=" << rd_b << ")"
                  << " | mean_a=" << agg_cpu[a].mean_a << "/" << agg_gpu[a].mean_a
                  << " | mean_b=" << agg_cpu[a].mean_b << "/" << agg_gpu[a].mean_b
                  << " | w_ek8=" << agg_cpu[a].mean_w_ek8 << "/" << agg_gpu[a].mean_w_ek8 << "\n";
        std::ostringstream aos;
        aos << std::fixed << std::setprecision(5)
            << "{\"iv\":\"" << iv_names[a] << "\",\"pass\":" << (arm_ok ? "true" : "false")
            << ",\"bursts_a_cpu\":" << agg_cpu[a].bursts_a << ",\"bursts_a_gpu\":" << agg_gpu[a].bursts_a << ",\"rel_bursts_a\":" << rb_a
            << ",\"bursts_b_cpu\":" << agg_cpu[a].bursts_b << ",\"bursts_b_gpu\":" << agg_gpu[a].bursts_b << ",\"rel_bursts_b\":" << rb_b
            << ",\"dwell_a_cpu\":" << agg_cpu[a].dwell_a << ",\"dwell_a_gpu\":" << agg_gpu[a].dwell_a << ",\"rel_dwell_a\":" << rd_a
            << ",\"dwell_b_cpu\":" << agg_cpu[a].dwell_b << ",\"dwell_b_gpu\":" << agg_gpu[a].dwell_b << ",\"rel_dwell_b\":" << rd_b
            << ",\"mean_a_cpu\":" << agg_cpu[a].mean_a << ",\"mean_a_gpu\":" << agg_gpu[a].mean_a
            << ",\"mean_b_cpu\":" << agg_cpu[a].mean_b << ",\"mean_b_gpu\":" << agg_gpu[a].mean_b
            << ",\"w_ek8_cpu\":" << agg_cpu[a].mean_w_ek8 << ",\"w_ek8_gpu\":" << agg_gpu[a].mean_w_ek8 << "}";
        arm_json.push_back(aos.str());
    }

    for (uint32_t a = 1; a < 4; ++a) {
        double c_da = agg_cpu[0].win500_a - agg_cpu[a].win500_a;
        double g_da = agg_gpu[0].win500_a - agg_gpu[a].win500_a;
        double c_db = agg_cpu[0].win500_b - agg_cpu[a].win500_b;
        double g_db = agg_gpu[0].win500_b - agg_gpu[a].win500_b;
        bool sign_a = (std::abs(c_da) <= 1e-3) || (c_da * g_da > 0.0);
        bool sign_b = (std::abs(c_db) <= 1e-3) || (c_db * g_db > 0.0);
        bool mag_ok = (std::abs(g_da - c_da) <= 0.05 && std::abs(g_db - c_db) <= 0.05);
        bool c_ok = (sign_a && sign_b && mag_ok);
        fam_ok &= c_ok;
        std::cout << std::fixed << std::setprecision(5)
                  << "  [Contrast NONE-" << iv_names[a] << " 500-step win] " << (c_ok ? "PASS" : "FAIL")
                  << " | dA(c/g)=" << c_da << "/" << g_da
                  << " | dB(c/g)=" << c_db << "/" << g_db << "\n";
        std::ostringstream cos;
        cos << std::fixed << std::setprecision(5)
            << "{\"contrast\":\"NONE-" << iv_names[a] << "\",\"pass\":" << (c_ok ? "true" : "false")
            << ",\"dA_cpu\":" << c_da << ",\"dA_gpu\":" << g_da
            << ",\"dB_cpu\":" << c_db << ",\"dB_gpu\":" << g_db << "}";
        contrast_json.push_back(cos.str());
    }

    std::ostringstream fos;
    fos << "{\"family\":\"" << cfg.name << "\",\"N\":" << N << ",\"T\":" << T << ",\"n_roots\":4,\"pass\":" << (fam_ok ? "true" : "false") << ",\"arms\":[";
    for (size_t i = 0; i < arm_json.size(); ++i) fos << arm_json[i] << (i + 1 < arm_json.size() ? "," : "");
    fos << "],\"agg_contrasts\":[";
    for (size_t i = 0; i < contrast_json.size(); ++i) fos << contrast_json[i] << (i + 1 < contrast_json.size() ? "," : "");
    fos << "],\"per_root\":[";
    for (size_t i = 0; i < per_root_json.size(); ++i) fos << per_root_json[i] << (i + 1 < per_root_json.size() ? "," : "");
    fos << "]}";
    g_family_json.push_back(fos.str());

    return fam_ok;
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out = "runs/so05_disc/metal_equiv_4b.json";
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
    bool fz16 = run_freeze_plasticity_check(16384, pool);
    bool fz65 = run_freeze_plasticity_check(65536, pool);
    bool ok_p2_16 = run_family_4b(16384, So04Family::SO04_DUALCOMP_P2, pool);
    bool ok_q_16  = run_family_4b(16384, So04Family::SO04_F12_QUIET, pool);
    bool ok_p2_65 = run_family_4b(65536, So04Family::SO04_DUALCOMP_P2, pool);
    bool ok_q_65  = run_family_4b(65536, So04Family::SO04_F12_QUIET, pool);
    auto t1 = Clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    bool overall = (fz16 && fz65 && ok_p2_16 && ok_q_16 && ok_p2_65 && ok_q_65);

    if (!json_out.empty()) {
        std::ofstream f(json_out);
        if (f) {
            f << "{\n";
            f << "  \"experiment\": \"EXP-0012 SO-05 Metal Equivalence Gate 4b\",\n";
            f << "  \"git_sha\": \"" << git_sha << "\",\n";
            f << "  \"cli_args\": \"" << cli.str() << "\",\n";
            f << "  \"host_os\": \"" << get_host_os() << "\",\n";
            f << "  \"device_name\": \"" << g_device_name << "\",\n";
            f << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << sec << ",\n";
            f << "  \"overall_pass\": " << (overall ? "true" : "false") << ",\n";
            f << "  \"freeze_plasticity\": [\n";
            for (size_t i = 0; i < g_freeze_json.size(); ++i) f << "    " << g_freeze_json[i] << (i + 1 < g_freeze_json.size() ? "," : "") << "\n";
            f << "  ],\n";
            f << "  \"families\": [\n";
            for (size_t i = 0; i < g_family_json.size(); ++i) f << "    " << g_family_json[i] << (i + 1 < g_family_json.size() ? "," : "") << "\n";
            f << "  ]\n";
            f << "}\n";
            std::cout << "Wrote JSON: " << json_out << "\n";
        }
    }

    std::cout << "\n========================================\n";
    std::cout << "SO-05 GATE 4b SUMMARY (" << std::fixed << std::setprecision(2) << sec << " s)\n";
    std::cout << "  FREEZE_PLASTICITY (16K/65K): " << ((fz16 && fz65) ? "PASS" : "FAIL") << "\n";
    std::cout << "  N=16384 SO04_DualComp_P2:    " << (ok_p2_16 ? "PASS" : "FAIL") << "\n";
    std::cout << "  N=16384 SO04_F12_Quiet:      " << (ok_q_16  ? "PASS" : "FAIL") << "\n";
    std::cout << "  N=65536 SO04_DualComp_P2:    " << (ok_p2_65 ? "PASS" : "FAIL") << "\n";
    std::cout << "  N=65536 SO04_F12_Quiet:      " << (ok_q_65  ? "PASS" : "FAIL") << "\n";
    std::cout << "  OVERALL GATE 4b:             " << (overall  ? "PASS" : "FAIL") << "\n";
    std::cout << "========================================\n";
    return overall ? 0 : 1;
}
