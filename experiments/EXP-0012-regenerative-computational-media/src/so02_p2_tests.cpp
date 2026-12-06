#include "so02_p2_medium.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

// 1. ContiguousEventDetector: rejects 10 non-contiguous qualifying steps with 1-step gap,
//    accepts 8 contiguous qualifying steps, tracks recovered (< 0.05) and terminal_open.
bool test_t1_contiguous_event_detector(std::string& detail) {
    // Part A: 5 qualifying + 1 gap (>= th_off, < th_on) + 5 qualifying + close
    ContiguousEventDetector det_gap;
    for (uint32_t t = 0; t < 12; ++t) {
        FastActSample s;
        if (t < 5 || (t >= 6 && t < 11)) s.a[0] = 0.30;
        else if (t == 5) s.a[0] = 0.10; // 1-step gap: stays >= th_off (0.08) but < th_on (0.22)
        else s.a[0] = 0.02;
        det_gap.update(t, s);
    }
    det_gap.finalize(12);
    bool gap_rejected = (det_gap.events.empty() && det_gap.terminal_open == 0);

    // Part B: 8 contiguous qualifying steps, close to 0.06 (not yet recovered < 0.05), then 0.04 (recovered)
    ContiguousEventDetector det_ok;
    for (uint32_t t = 0; t < 8; ++t) {
        FastActSample s;
        s.a[1] = 0.30;
        det_ok.update(t, s);
    }
    {
        FastActSample s;
        s.a[1] = 0.06; // < th_off (0.08), >= th_recov (0.05)
        det_ok.update(8, s);
    }
    bool closed_unrecovered = (det_ok.events.size() == 1 && !det_ok.events[0].recovered);
    {
        FastActSample s;
        s.a[1] = 0.04; // < th_recov (0.05)
        det_ok.update(9, s);
    }
    bool now_recovered = (det_ok.events.size() == 1 && det_ok.events[0].recovered);
    det_ok.finalize(10);
    bool no_terminal_open = (det_ok.terminal_open == 0);

    // Part C: terminal_open tracked when episode stays open at finalize()
    ContiguousEventDetector det_open;
    for (uint32_t t = 0; t < 10; ++t) {
        FastActSample s;
        s.a[2] = 0.30;
        det_open.update(t, s);
    }
    det_open.finalize(10);
    bool terminal_ok = (det_open.terminal_open == 1 && det_open.events.empty());

    bool ok = gap_rejected && closed_unrecovered && now_recovered && no_terminal_open && terminal_ok;
    std::ostringstream oss;
    oss << "gap_rejected=" << (gap_rejected ? 1 : 0)
        << " closed_unrec=" << (closed_unrecovered ? 1 : 0)
        << " recovered=" << (now_recovered ? 1 : 0)
        << " terminal_open=" << det_open.terminal_open;
    detail = oss.str();
    return ok;
}

// 2. Strict local L1 synaptic budget: after 200 steps of M5_SYNAPTIC_SCALING at N=4096 with cues,
//    every Org A node's incoming ek==8 weight sum <= m5_w_budget + 1e-5f and weights finite in [0, 1].
bool test_t2_local_l1_budget(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 8002ULL);
    So02P2Config cfg = so02_m5_default();
    So02P2State p2;
    p2.init(g, cfg, 8002ULL);

    for (uint32_t t = 0; t < 560; ++t) {
        uint32_t cyc = t % 200;
        if (cyc <= 16) inject_so02_cue(g, p2.s, 0, cyc, 1.0f);
        if (cyc >= 95 && cyc <= 111) inject_so02_cue(g, p2.s, 1, cyc - 95, 1.0f);
        if (!step_so02_p2(g, p2, cfg, threads, So02Intervention::NONE, 82000ULL + t)) {
            detail = "step_so02_p2 returned false at t=" + std::to_string(t);
            return false;
        }
    }

    float max_w_sum = 0.0f;
    float max_w = 0.0f;
    bool all_valid = true;

    for (uint32_t i = 0; i < N; ++i) {
        if (g.role[i] < 1 || g.role[i] > 4) continue;
        float w_sum = 0.0f;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] == 8) {
                float w = p2.s.w_e[e];
                if (!std::isfinite(w) || w < 0.0f || w > 1.0f) {
                    all_valid = false;
                }
                w_sum += w;
                max_w = std::max(max_w, w);
            }
        }
        max_w_sum = std::max(max_w_sum, w_sum);
        if (w_sum > cfg.m5_w_budget + 1e-5f) {
            all_valid = false;
        }
    }

    bool ok = all_valid && (max_w_sum <= cfg.m5_w_budget + 1e-5f) && (max_w > cfg.base.w_init);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "max_w_sum=" << max_w_sum << " budget=" << cfg.m5_w_budget
        << " max_w=" << max_w << " valid=" << (all_valid ? 1 : 0);
    detail = oss.str();
    return ok;
}

// 3. Silence invariance of sens_gate/sens_ff_inh: with zero sensory input (sw == 0, cw == 0),
//    M5_SYNAPTIC_SCALING is bit-identical to explicit sa=0 on S_A.
bool test_t3_silence_invariance(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 8003ULL);
    So02P2Config cfg = so02_m5_default();

    So02P2State p1, p2;
    p1.init(g, cfg, 8003ULL);
    p2.init(g, cfg, 8003ULL);

    double max_sa_abs = 0.0;
    for (uint32_t t = 0; t < 150; ++t) {
        // Explicitly force S_A (role == 0) to 0 in p2 to represent exact sa=0 baseline
        for (uint32_t i = 0; i < N; ++i) {
            if (g.role[i] == 0) {
                max_sa_abs = std::max(max_sa_abs, static_cast<double>(std::abs(p1.s.a[i])));
                p2.s.a[i] = 0.0f;
                p2.s.r[i] = 0.0f;
                p2.s.m[i] = 0.0f;
                p2.s.q[i] = 0.0f;
                p2.s.v[i] = 0.0f;
            }
        }
        uint64_t rseed = 83000ULL + t;
        if (!step_so02_p2(g, p1, cfg, threads, So02Intervention::NONE, rseed) ||
            !step_so02_p2(g, p2, cfg, threads, So02Intervention::NONE, rseed)) {
            detail = "step_so02_p2 returned false";
            return false;
        }
    }

    double max_diff = 0.0;
    auto upd = [&](const std::vector<float>& u, const std::vector<float>& v) {
        for (size_t i = 0; i < u.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<double>(u[i]) - static_cast<double>(v[i])));
        }
    };
    upd(p1.s.a, p2.s.a);
    upd(p1.s.r, p2.s.r);
    upd(p1.s.m, p2.s.m);
    upd(p1.s.q, p2.s.q);
    upd(p1.s.v, p2.s.v);
    upd(p1.s.e_fast, p2.s.e_fast);
    upd(p1.s.e_slow, p2.s.e_slow);
    upd(p1.s.r_exc, p2.s.r_exc);
    upd(p1.s.w_e, p2.s.w_e);

    bool ok = (p1.s.sensory_writes == 0) && (p1.s.ctx_writes == 0) &&
              (max_sa_abs == 0.0) && (max_diff == 0.0);
    std::ostringstream oss;
    oss << std::setprecision(17)
        << "sw=" << p1.s.sensory_writes << " cw=" << p1.s.ctx_writes
        << " max_sa=" << max_sa_abs << " max_diff=" << max_diff;
    detail = oss.str();
    return ok;
}

// 4. Sham-clone exact determinism (max |a1 - a2| == 0.0 over 60 steps)
bool test_t4_sham_clone_determinism(std::string& detail) {
    constexpr uint32_t N = 4096;
    const uint32_t threads = default_num_threads();
    So02Graph g = build_so02_graph(N, 1, 8004ULL);
    So02P2Config cfg = so02_m5_default();

    So02P2State p1, p2;
    p1.init(g, cfg, 8004ULL);
    p2.init(g, cfg, 8004ULL);

    for (uint32_t t = 0; t < 60; ++t) {
        if (t <= 16) {
            inject_so02_cue(g, p1.s, 0, t, 1.0f);
            inject_so02_cue(g, p2.s, 0, t, 1.0f);
        }
        uint64_t rseed = 84000ULL + t;
        if (!step_so02_p2(g, p1, cfg, threads, So02Intervention::NONE, rseed) ||
            !step_so02_p2(g, p2, cfg, threads, So02Intervention::NONE, rseed)) {
            detail = "step_so02_p2 returned false";
            return false;
        }
    }

    double max_a_diff = 0.0;
    double max_all_diff = 0.0;
    for (size_t i = 0; i < p1.s.a.size(); ++i) {
        max_a_diff = std::max(max_a_diff, std::abs(static_cast<double>(p1.s.a[i]) - static_cast<double>(p2.s.a[i])));
    }
    auto upd = [&](const std::vector<float>& u, const std::vector<float>& v) {
        for (size_t i = 0; i < u.size(); ++i) {
            max_all_diff = std::max(max_all_diff, std::abs(static_cast<double>(u[i]) - static_cast<double>(v[i])));
        }
    };
    upd(p1.s.a, p2.s.a);
    upd(p1.s.r, p2.s.r);
    upd(p1.s.m, p2.s.m);
    upd(p1.s.q, p2.s.q);
    upd(p1.s.v, p2.s.v);
    upd(p1.s.e_fast, p2.s.e_fast);
    upd(p1.s.e_slow, p2.s.e_slow);
    upd(p1.s.p_coinc, p2.s.p_coinc);
    upd(p1.s.s_slow, p2.s.s_slow);
    upd(p1.s.r_exc, p2.s.r_exc);
    upd(p1.s.w_e, p2.s.w_e);
    upd(p1.w_cons, p2.w_cons);
    upd(p1.tag, p2.tag);

    std::ostringstream oss;
    oss << std::setprecision(17) << "max_a_diff=" << max_a_diff << " max_all_diff=" << max_all_diff;
    detail = oss.str();
    return max_a_diff == 0.0 && max_all_diff == 0.0;
}

} // namespace

int main() {
    auto t_start = std::chrono::steady_clock::now();
    std::vector<TestResult> results;
    results.push_back(run_test("T1_ContiguousEventDetector", test_t1_contiguous_event_detector));
    results.push_back(run_test("T2_LocalL1SynapticBudget", test_t2_local_l1_budget));
    results.push_back(run_test("T3_SilenceInvarianceSensGate", test_t3_silence_invariance));
    results.push_back(run_test("T4_ShamCloneDeterminism", test_t4_sham_clone_determinism));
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
    return all_passed ? 0 : 1;
}
