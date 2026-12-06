#include "so02_medium.hpp"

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

struct TestResult {
    std::string name;
    bool passed = false;
    double elapsed_ms = 0.0;
    std::string detail;
};

template <typename Fn>
TestResult run_test(const std::string& name, Fn&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    TestResult res;
    res.name = name;
    try {
        res.passed = fn(res.detail);
    } catch (const std::exception& e) {
        res.passed = false;
        res.detail = std::string("exception: ") + e.what();
    } catch (...) {
        res.passed = false;
        res.detail = "unknown exception";
    }
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

bool check_state_finite_bounded(const So02State& st, float w_max, std::string& err) {
    auto check_range = [&](const std::vector<float>& v, float lo, float hi, const char* label) -> bool {
        for (size_t i = 0; i < v.size(); ++i) {
            float x = v[i];
            if (!std::isfinite(x) || x < lo || x > hi) {
                std::ostringstream oss;
                oss << label << "[" << i << "]=" << x << " out of [" << lo << ", " << hi << "]";
                err = oss.str();
                return false;
            }
        }
        return true;
    };
    if (!check_range(st.a, -1.5f, 1.5f, "a")) return false;
    if (!check_range(st.r, -1.5f, 1.5f, "r")) return false;
    if (!check_range(st.m, 0.0f, 1.0f, "m")) return false;
    if (!check_range(st.q, 0.0f, 1.0f, "q")) return false;
    if (!check_range(st.v, 0.0f, 1.0f, "v")) return false;
    if (!check_range(st.e_fast, 0.0f, 1.0f, "e_fast")) return false;
    if (!check_range(st.e_slow, 0.0f, 1.0f, "e_slow")) return false;
    if (!check_range(st.p_coinc, 0.0f, 1.0f, "p_coinc")) return false;
    if (!check_range(st.s_slow, 0.0f, 1.0f, "s_slow")) return false;
    if (!check_range(st.r_exc, 0.0f, 1.0f, "r_exc")) return false;
    if (!check_range(st.w_e, 0.0f, w_max, "w_e")) return false;
    return true;
}

// T1: Zero-leakage graph audit + uniform initial ek==8 weights
bool test_t1_zero_leakage_audit(std::string& detail) {
    constexpr uint32_t N = 4096;
    So02Graph g = build_so02_graph(N, 1, 1001ULL);
    So02LawConfig cfg = so02_m1_default();
    So02State st;
    st.init(g, cfg, 1001ULL);

    bool port_ok = !g.port_in.empty();
    for (uint32_t idx : g.port_in) {
        if (idx >= N || g.role[idx] != 0) {
            port_ok = false;
            break;
        }
    }

    bool w_ok = true;
    uint64_t inter_cnt = 0;
    for (size_t e = 0; e < g.edge_kind.size(); ++e) {
        if (g.edge_kind[e] == 8) {
            inter_cnt++;
            if (std::abs(st.w_e[e] - cfg.w_init) > 1e-7f) {
                w_ok = false;
                break;
            }
        } else if (st.w_e[e] != 0.0f) {
            w_ok = false;
            break;
        }
    }

    bool ok = g.audit.zero_leakage_ok() &&
              g.audit.A_to_E_edges > 0 &&
              g.audit.E_to_B_edges > 0 &&
              g.audit.inter_A_edges > 0 &&
              inter_cnt == g.audit.inter_A_edges &&
              port_ok && w_ok;

    std::ostringstream oss;
    oss << "ext_to_B=" << g.audit.ext_port_in_to_B
        << " ext_to_E=" << g.audit.ext_port_in_to_E
        << " S_A_to_E=" << g.audit.S_A_to_E
        << " S_A_to_B=" << g.audit.S_A_to_B
        << " A_to_B=" << g.audit.A_direct_to_B
        << " A_to_E=" << g.audit.A_to_E_edges
        << " E_to_B=" << g.audit.E_to_B_edges
        << " inter_A=" << g.audit.inter_A_edges
        << " port_ok=" << (port_ok ? 1 : 0)
        << " w_init_ok=" << (w_ok ? 1 : 0);
    detail = oss.str();
    return ok;
}

// T2: Exact sham clone bit-for-bit determinism (max abs diff == 0.0)
bool test_t2_exact_sham_clone(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 2002ULL);
    So02LawConfig cfg = so02_m1_default();

    So02State s1, s2;
    s1.init(g, cfg, 2002ULL);
    s2.init(g, cfg, 2002ULL);

    for (uint32_t t = 0; t < 150; ++t) {
        if (t < 20) {
            inject_so02_cue(g, s1, 1, t);
            inject_so02_cue(g, s2, 1, t);
        }
        uint64_t rseed = 777000ULL + t;
        bool ok1 = step_so02(g, s1, cfg, threads, So02Intervention::NONE, rseed);
        bool ok2 = step_so02(g, s2, cfg, threads, So02Intervention::NONE, rseed);
        if (!ok1 || !ok2) {
            detail = "step_so02 returned false";
            return false;
        }
    }

    double max_diff = 0.0;
    auto update_max = [&](const std::vector<float>& u, const std::vector<float>& v) {
        for (size_t i = 0; i < u.size(); ++i) {
            double d = std::abs(static_cast<double>(u[i]) - static_cast<double>(v[i]));
            if (d > max_diff) max_diff = d;
        }
    };
    update_max(s1.a, s2.a);
    update_max(s1.r, s2.r);
    update_max(s1.m, s2.m);
    update_max(s1.q, s2.q);
    update_max(s1.v, s2.v);
    update_max(s1.e_fast, s2.e_fast);
    update_max(s1.e_slow, s2.e_slow);
    update_max(s1.p_coinc, s2.p_coinc);
    update_max(s1.s_slow, s2.s_slow);
    update_max(s1.r_exc, s2.r_exc);
    update_max(s1.w_e, s2.w_e);

    std::ostringstream oss;
    oss << std::setprecision(17) << "max_abs_diff=" << max_diff
        << " step_count=" << s1.step_count;
    detail = oss.str();
    return max_diff == 0.0 && s1.step_count == s2.step_count;
}

// T3: Zero sensory writes in silence
bool test_t3_zero_sensory_writes_in_silence(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 3003ULL);
    So02LawConfig cfg = so02_m1_default();
    So02State st;
    st.init(g, cfg, 3003ULL);

    double max_sa_act = 0.0;
    for (uint32_t t = 0; t < 200; ++t) {
        // Also verify branch 6 (N8 no-cue) performs 0 writes
        double d = inject_so02_cue(g, st, 6, t % 20);
        if (d != 0.0) {
            detail = "N8 no-cue injected non-zero dose";
            return false;
        }
        if (!step_so02(g, st, cfg, threads, So02Intervention::NONE, 33000ULL + t)) {
            detail = "step_so02 returned false";
            return false;
        }
        for (uint32_t i = 0; i < N; ++i) {
            if (g.role[i] == 0) {
                max_sa_act = std::max(max_sa_act, static_cast<double>(std::abs(st.a[i])));
                max_sa_act = std::max(max_sa_act, static_cast<double>(std::abs(st.r[i])));
                max_sa_act = std::max(max_sa_act, static_cast<double>(std::abs(st.m[i])));
                max_sa_act = std::max(max_sa_act, static_cast<double>(std::abs(st.q[i])));
                max_sa_act = std::max(max_sa_act, static_cast<double>(std::abs(st.v[i])));
            }
        }
    }

    std::ostringstream oss;
    oss << "sensory_writes=" << st.sensory_writes
        << " ctx_writes=" << st.ctx_writes
        << " max_sa_act=" << max_sa_act;
    detail = oss.str();
    return st.sensory_writes == 0 && st.ctx_writes == 0 && max_sa_act == 0.0;
}

// T4: Matched external dose across C0..C3 (< 0.1% diff)
bool test_t4_matched_external_dose_4way(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 4004ULL);
    So02LawConfig cfg = so02_m1_default();

    double doses[4] = {0.0, 0.0, 0.0, 0.0};
    uint64_t writes[4] = {0, 0, 0, 0};

    for (int b = 0; b < 4; ++b) {
        So02State st;
        st.init(g, cfg, 4004ULL);
        for (uint32_t t = 0; t < 20; ++t) {
            doses[b] += inject_so02_cue(g, st, b, t);
            if (!step_so02(g, st, cfg, threads, So02Intervention::NONE, 44000ULL + t)) {
                detail = "step_so02 returned false";
                return false;
            }
        }
        writes[b] = st.sensory_writes;
    }

    double min_d = std::min({doses[0], doses[1], doses[2], doses[3]});
    double max_d = std::max({doses[0], doses[1], doses[2], doses[3]});
    double rel_diff = (max_d > 0.0) ? ((max_d - min_d) / max_d) : 1.0;

    bool writes_ok = (writes[0] == 2 && writes[1] == 2 && writes[2] == 2 && writes[3] == 2);
    bool ok = writes_ok && min_d > 0.0 && rel_diff < 0.001;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "doses=[" << doses[0] << "," << doses[1] << "," << doses[2] << "," << doses[3] << "]"
        << " rel_diff=" << rel_diff;
    detail = oss.str();
    return ok;
}

// T5: CUT_BG_TO_A collapses endogenous Org A activity in silence
bool test_t5_cut_bg_collapses_endo(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 5005ULL);
    So02LawConfig cfg = so02_m1_default();

    So02State base;
    base.init(g, cfg, 5005ULL);
    for (uint32_t t = 0; t < 300; ++t) {
        if (!step_so02(g, base, cfg, threads, So02Intervention::CUT_BG_TO_A, 50000ULL + t)) {
            detail = "warmup step_so02 returned false";
            return false;
        }
    }

    So02State st_intact = base;
    So02State st_cut = base;

    double intact_peak_a = 0.0;
    double cut_peak_a = 0.0;

    for (uint32_t t = 0; t < 400; ++t) {
        uint64_t rseed = 55000ULL + t;
        if (!step_so02(g, st_intact, cfg, threads, So02Intervention::NONE, rseed) ||
            !step_so02(g, st_cut, cfg, threads, So02Intervention::CUT_BG_TO_A, rseed)) {
            detail = "step_so02 returned false";
            return false;
        }
        FastActSample s_in = sample_ab_means(g, st_intact);
        FastActSample s_cu = sample_ab_means(g, st_cut);
        for (int k = 0; k < 4; ++k) {
            intact_peak_a = std::max(intact_peak_a, s_in.a[k]);
            cut_peak_a = std::max(cut_peak_a, s_cu.a[k]);
        }
    }

    bool ok = (intact_peak_a > 0.01) && (cut_peak_a == 0.0);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "intact_peak_a=" << intact_peak_a << " cut_peak_a=" << cut_peak_a;
    detail = oss.str();
    return ok;
}

// T6: All state variables remain finite and within bounds
bool test_t6_finite_bounded(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 6006ULL);
    So02LawConfig cfg = so02_m1_default();
    So02State st;
    st.init(g, cfg, 6006ULL);

    std::string err;
    for (uint32_t t = 0; t < 400; ++t) {
        if (t < 20) inject_so02_cue(g, st, 2, t);
        if (!step_so02(g, st, cfg, threads, So02Intervention::NONE, 66000ULL + t)) {
            detail = "step_so02 returned false at t=" + std::to_string(t);
            return false;
        }
        if ((t % 50 == 49 || t == 399) && !check_state_finite_bounded(st, cfg.w_max, err)) {
            detail = "at t=" + std::to_string(t) + ": " + err;
            return false;
        }
    }

    detail = "400 steps finite and bounded";
    return true;
}

// T7: CUT_INTER_A blocks plastic inter-assembly chaining (A0 -> A1)
bool test_t7_cut_inter_a_blocks_chaining(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 7007ULL);
    So02LawConfig cfg = so02_m1_default();
    So02State st;
    st.init(g, cfg, 7007ULL);

    uint64_t rseed = 77000ULL;
    for (uint32_t t = 0; t < 300; ++t) {
        step_so02(g, st, cfg, threads, So02Intervention::CUT_BG_TO_A, rseed++);
    }

    // Train A0 -> A1 transition over 3 paired episodes (C0 then C1 with 100-step spacing),
    // with CUT_INTER_A during training/recovery so A0..A3 settle cleanly to 0 before next pair.
    double train_a0_peak = 0.0, train_a1_peak = 0.0;
    for (int ep = 0; ep < 10; ++ep) {
        for (uint32_t t = 0; t < 100; ++t) {
            if (t <= 16) inject_so02_cue(g, st, 0, t, 1.0f);
            step_so02(g, st, cfg, threads, So02Intervention::CUT_INTER_A, rseed++);
            train_a0_peak = std::max(train_a0_peak, sample_ab_means(g, st).a[0]);
        }
        for (uint32_t t = 0; t < 100; ++t) {
            if (t <= 16) inject_so02_cue(g, st, 1, t, 1.0f);
            step_so02(g, st, cfg, threads, So02Intervention::CUT_INTER_A, rseed++);
            train_a1_peak = std::max(train_a1_peak, sample_ab_means(g, st).a[1]);
        }
        for (uint32_t t = 0; t < 120; ++t) {
            step_so02(g, st, cfg, threads, So02Intervention::CUT_BG_TO_A, rseed++);
        }
    }

    So02Features feat = extract_so02_features(g, st, true);
    double w01 = feat.w_mat[0][1];

    // Clone trained state and test C0 probe: intact ek==8 vs CUT_INTER_A
    So02State st_intact = st;
    So02State st_cut = st;

    double intact_a0_peak = 0.0, intact_a1_peak = 0.0;
    double cut_a0_peak = 0.0, cut_a1_peak = 0.0;

    for (uint32_t t = 0; t < 100; ++t) {
        if (t <= 16) {
            inject_so02_cue(g, st_intact, 0, t, 1.0f);
            inject_so02_cue(g, st_cut, 0, t, 1.0f);
        }
        step_so02(g, st_intact, cfg, threads, So02Intervention::NONE, rseed + t);
        step_so02(g, st_cut, cfg, threads, So02Intervention::CUT_INTER_A, rseed + t);

        FastActSample si = sample_ab_means(g, st_intact);
        FastActSample sc = sample_ab_means(g, st_cut);
        intact_a0_peak = std::max(intact_a0_peak, si.a[0]);
        intact_a1_peak = std::max(intact_a1_peak, si.a[1]);
        cut_a0_peak = std::max(cut_a0_peak, sc.a[0]);
        cut_a1_peak = std::max(cut_a1_peak, sc.a[1]);
    }

    bool ok = (w01 > cfg.w_init * 2.0) &&
              (intact_a0_peak > 0.25) &&
              (cut_a0_peak > 0.25) &&
              (intact_a1_peak > 0.20) &&
              (cut_a1_peak < 0.05) &&
              (intact_a1_peak > cut_a1_peak * 4.0);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "tr=(" << train_a0_peak << "," << train_a1_peak << ") "
        << "w01=" << w01
        << " intact_a0=" << intact_a0_peak << " intact_a1=" << intact_a1_peak
        << " cut_a0=" << cut_a0_peak << " cut_a1=" << cut_a1_peak;
    detail = oss.str();
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_dir = ".";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    std::vector<TestResult> results;
    results.push_back(run_test("T1_ZeroLeakageAudit", test_t1_zero_leakage_audit));
    results.push_back(run_test("T2_ExactShamClone", test_t2_exact_sham_clone));
    results.push_back(run_test("T3_ZeroSensoryWritesInSilence", test_t3_zero_sensory_writes_in_silence));
    results.push_back(run_test("T4_MatchedExternalDose4Way", test_t4_matched_external_dose_4way));
    results.push_back(run_test("T5_CutBGCollapsesEndo", test_t5_cut_bg_collapses_endo));
    results.push_back(run_test("T6_FiniteBounded", test_t6_finite_bounded));
    results.push_back(run_test("T7_CutInterABlocksChaining", test_t7_cut_inter_a_blocks_chaining));
    auto t_end = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    int passed_count = 0;
    for (const auto& r : results) {
        if (r.passed) passed_count++;
        std::cout << (r.passed ? "[PASS] " : "[FAIL] ")
                  << r.name << " (" << std::fixed << std::setprecision(1) << r.elapsed_ms << " ms): "
                  << r.detail << "\n";
    }
    bool all_passed = (passed_count == static_cast<int>(results.size()));
    std::cout << "Summary: " << passed_count << "/" << results.size()
              << " passed in " << std::fixed << std::setprecision(1) << total_ms << " ms\n";

    std::filesystem::create_directories(out_dir);
    std::string json_path = out_dir + "/so02_tests.json";
    std::ofstream jf(json_path);
    if (!jf) {
        std::cerr << "Failed to write " << json_path << "\n";
        return 1;
    }
    jf << "{\n"
       << "  \"n\": 4096,\n"
       << "  \"num_groups\": 1,\n"
       << "  \"all_passed\": " << (all_passed ? "true" : "false") << ",\n"
       << "  \"passed\": " << passed_count << ",\n"
       << "  \"total\": " << results.size() << ",\n"
       << "  \"elapsed_ms\": " << std::fixed << std::setprecision(2) << total_ms << ",\n"
       << "  \"tests\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"name\": \"" << json_escape(r.name) << "\", "
           << "\"passed\": " << (r.passed ? "true" : "false") << ", "
           << "\"elapsed_ms\": " << std::fixed << std::setprecision(2) << r.elapsed_ms << ", "
           << "\"detail\": \"" << json_escape(r.detail) << "\"}"
           << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();

    return all_passed ? 0 : 1;
}
