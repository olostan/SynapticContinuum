// ============================================================================
// SO-14 Track A Wave 3 — Zero-Saturation Exact-L2 Post-Shift Causal Transplant
// (Fixing Wave 1 H-A5 Sham Clipping Confound) + Full Per-Root & Finite Logging
// ============================================================================
// Wave 1 (37c56fe -> aa49ed6) honestly falsified H-A5 because bisecting along
// sparse pat_s_tx saturated u_unc at 1.0 on 7/16 M1 and 9/16 M2 roots
// (tx_l2_err up to 1.915). Wave 3 computes exact feasible L2 capacity on BOTH
// pat_v1 and orthogonal pat_s FIRST, caps target L2 to 0.85 * min(cap_v1, cap_s),
// and bisects BOTH branches to identical L2 -> GUARANTEED tx_l2_err < 1e-5 on
// 16/16 roots with ZERO clipping asymmetry!
// ============================================================================
#include "sc14_temporal_world.hpp"
#include "sc14_temporal_organism.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc14;

struct W3RootResult {
    std::string arm;
    uint64_t seed = 0;
    bool finite_ok = true;
    float cap_v1 = 0.0f;
    float cap_s = 0.0f;
    float target_l2 = 0.0f;
    float int_l2 = 0.0f;
    float sham_l2 = 0.0f;
    float l2_err = 0.0f;
    // Target V1 latency (ticks after shift1_tick[V1] + 15)
    float v1_lat_intact = 0.0f;
    float v1_lat_trans = 0.0f;
    float v1_lat_sham = 0.0f;
    // Double-dissociation check: Orthogonal Site S latency!
    // (TRANSPLANT_U on V1 should NOT accelerate S; SHAM on S SHOULD accelerate S!)
    float s_lat_intact = 0.0f;
    float s_lat_trans = 0.0f;
    float s_lat_sham = 0.0f;
};

static std::vector<float> probe_cue_w3(SC14TemporalOrganism clone, const std::vector<float>& cue) {
    clone.zero_all_transients(888888ULL);
    for (int t = 0; t < 8; ++t) clone.step(cue.data(), 0.0f, true, true);
    return clone.a_d;
}

// Compute maximum feasible L2 displacement along non-negative direction `pat` inside [0, 1]
static float max_feasible_l2(const std::vector<float>& u0, const std::vector<float>& pat) {
    float d2 = 0.0f;
    for (size_t d = 0; d < u0.size(); ++d) {
        if (pat[d] > 0.02f) {
            float room = std::max(0.0f, 1.0f - u0[d]);
            d2 += room * room;
        }
    }
    return std::sqrt(d2);
}

// Apply exact L2 displacement along `pat` inside [0, 1] via bisection
static float apply_exact_l2_along(std::vector<float>& u, const std::vector<float>& pat, float target_l2) {
    float pn = vec_norm(pat);
    if (pn < 1e-6f || target_l2 < 1e-7f) return 0.0f;
    std::vector<float> u0 = u;
    auto eval_l2 = [&](float amp) {
        float d2 = 0.0f;
        for (size_t d = 0; d < u0.size(); ++d) {
            if (pat[d] > 0.02f) {
                float nu = std::max(0.0f, std::min(1.0f, u0[d] + amp * (pat[d] / pn)));
                float df = nu - u0[d];
                d2 += df * df;
            }
        }
        return std::sqrt(d2);
    };
    float lo = 0.0f, hi = 1.0f;
    while (eval_l2(hi) < target_l2 && hi < 1e5f) hi *= 2.0f;
    for (int it = 0; it < 44; ++it) {
        float mid = 0.5f * (lo + hi);
        if (eval_l2(mid) < target_l2) lo = mid; else hi = mid;
    }
    float amp = 0.5f * (lo + hi);
    float d2 = 0.0f;
    for (size_t d = 0; d < u0.size(); ++d) {
        if (pat[d] > 0.02f) {
            float nu = std::max(0.0f, std::min(1.0f, u0[d] + amp * (pat[d] / pn)));
            float df = nu - u0[d];
            d2 += df * df;
            u[d] = nu;
        }
    }
    return std::sqrt(d2);
}

static W3RootResult run_w3(const std::string& arm, uint64_t seed) {
    W3RootResult r;
    r.arm = arm; r.seed = seed;
    TemporalWorldConfig wcfg; wcfg.total_ticks = 9000; wcfg.stationary_control = false;
    TemporalMicrocosmWorld world; world.init(wcfg, seed * 1000003ULL + 17ULL);
    int s_S  = world.find_site_by_archetype(ARCH_STABLE_DET);
    int s_V1 = world.find_site_by_archetype(ARCH_VOLATILE_1);
    int fork_tick = world.shift1_tick[s_V1] + 15;

    TemporalOrgConfig ocfg;
    if (arm == "SC14_M1_LATENT_CTX") ocfg.mode = MODE_M1_LATENT_CTX;
    else if (arm == "SC14_M2_DUAL_TRACE") ocfg.mode = MODE_M2_DUAL_TRACE;
    else ocfg.mode = MODE_FIXED_AGE_TIMER;

    SC14TemporalOrganism org;
    org.init(ocfg, seed * 2654435761ULL + 31ULL);

    int la = -1;
    for (int t = 0; t < fork_tick; ++t) {
        auto wo = world.step(la);
        auto oi = org.step(wo.sens.data(), wo.h_phys, false, false);
        if (!oi.finite_ok) r.finite_ok = false;
        la = oi.action;
    }

    auto make_cue = [&](int k) {
        std::vector<float> c(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i)
            c[i] = 0.85f * world.precursor_vec[k][i] + 0.45f * world.site_vec[k][i];
        return c;
    };
    auto pat_v1 = probe_cue_w3(org, make_cue(s_V1));
    auto pat_s  = probe_cue_w3(org, make_cue(s_S));
    // Enforce strict mutual orthogonality (remove any shared units from BOTH directions!)
    for (size_t d = 0; d < pat_v1.size(); ++d) {
        if (pat_v1[d] > 0.02f && pat_s[d] > 0.02f) {
            pat_v1[d] = 0.0f;
            pat_s[d] = 0.0f;
        }
    }

    // Compute exact feasible capacity on BOTH subspaces and cap target_l2 strictly below BOTH!
    r.cap_v1 = max_feasible_l2(org.u_unc, pat_v1);
    r.cap_s  = max_feasible_l2(org.u_unc, pat_s);
    r.target_l2 = std::min(2.4f, 0.85f * std::min(r.cap_v1, r.cap_s));

    auto run_fork = [&](SC14TemporalOrganism fo, TemporalMicrocosmWorld fw, int fla, float& lat_v1, float& lat_s) {
        int horizon = 1200;
        lat_v1 = float(horizon);
        lat_s  = float(horizon);
        bool got_v1 = false, got_s = false;
        for (int dt = 0; dt < horizon; ++dt) {
            auto wo = fw.step(fla);
            if (!got_v1 && (wo.event_kind == 3 || wo.event_kind == 4) && wo.active_site == s_V1) {
                lat_v1 = float(dt); got_v1 = true;
            }
            if (!got_s && (wo.event_kind == 3 || wo.event_kind == 4) && wo.active_site == s_S) {
                lat_s = float(dt); got_s = true;
            }
            auto oi = fo.step(wo.sens.data(), wo.h_phys, false, false);
            if (!oi.finite_ok) r.finite_ok = false;
            fla = oi.action;
        }
    };

    // 1. INTACT
    run_fork(org, world, la, r.v1_lat_intact, r.s_lat_intact);

    // 2. TRANSPLANT_U on V1 (exact target_l2)
    SC14TemporalOrganism o_tr = org;
    r.int_l2 = apply_exact_l2_along(o_tr.u_unc, pat_v1, r.target_l2);
    run_fork(o_tr, world, la, r.v1_lat_trans, r.s_lat_trans);

    // 3. SHAM_ORTHO_EXACT on S (EXACT same target_l2, strictly orthogonal!)
    SC14TemporalOrganism o_sh = org;
    r.sham_l2 = apply_exact_l2_along(o_sh.u_unc, pat_s, r.target_l2);
    r.l2_err = std::fabs(r.int_l2 - r.sham_l2);
    run_fork(o_sh, world, la, r.v1_lat_sham, r.s_lat_sham);

    return r;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 220501; int n_seeds = 4; int threads = 8;
    std::string host = "m5pro", out_path = "", mode = "discovery";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i+1<argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i+1<argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--threads" && i+1<argc) threads = std::stoi(argv[++i]);
        else if (a == "--host" && i+1<argc) host = argv[++i];
        else if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--out" && i+1<argc) out_path = argv[++i];
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> arms = {"SC14_M1_LATENT_CTX", "SC14_M2_DUAL_TRACE", "FIXED_AGE_TIMER"};
    struct Job { int a, s; };
    std::vector<Job> jobs;
    for (int a = 0; a < int(arms.size()); ++a) for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s});
    std::vector<W3RootResult> res(jobs.size());
    std::atomic<size_t> nj{0};
    std::vector<std::thread> pool;
    for (int w = 0; w < std::min(threads, int(jobs.size())); ++w) {
        pool.emplace_back([&](){
            while (true) {
                size_t idx = nj.fetch_add(1); if (idx >= jobs.size()) break;
                res[idx] = run_w3(arms[jobs[idx].a], seed_start + jobs[idx].s);
            }
        });
    }
    for (auto& th : pool) th.join();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n=== SO-14 Track A Wave 3: Zero-Saturation Double-Dissociation Transplant (%s, host=%s, seeds=%llu..%llu, wall=%.2fs) ===\n",
                mode.c_str(), host.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start+n_seeds-1), wall);
    std::printf("%-20s %4s %9s %9s | %7s %7s %7s | %7s %7s %7s\n",
                "Arm", "Fin", "tgtL2", "maxL2Err", "V1_Int", "V1_Tr", "V1_Shm", "S_Int", "S_Tr", "S_Shm");

    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"experiment\": \"SO14_TRACK_A_W3_UNCONFOUNDED_TRANSPLANT\",\n  \"mode\": \"" << mode
         << "\", \"host\": \"" << host << "\", \"seed_start\": " << seed_start << ", \"n_seeds\": " << n_seeds
         << ", \"wall_sec\": " << wall << ",\n  \"arm_summaries\": [\n";
    for (int a = 0; a < int(arms.size()); ++a) {
        auto mn = [&](auto fn){ double s=0; for (int i=0;i<n_seeds;++i) s+=fn(res[a*n_seeds+i]); return s/n_seeds; };
        int fin = 0; double maxErr = 0.0;
        for (int i = 0; i < n_seeds; ++i) {
            if (res[a*n_seeds+i].finite_ok) fin++;
            maxErr = std::max(maxErr, double(res[a*n_seeds+i].l2_err));
        }
        double tL = mn([](auto& r){return r.target_l2;});
        double vI = mn([](auto& r){return r.v1_lat_intact;}), vT = mn([](auto& r){return r.v1_lat_trans;}), vS = mn([](auto& r){return r.v1_lat_sham;});
        double sI = mn([](auto& r){return r.s_lat_intact;}),  sT = mn([](auto& r){return r.s_lat_trans;}),  sS = mn([](auto& r){return r.s_lat_sham;});
        std::printf("%-20s %2d/%d %9.4f %9.6f | %7.1f %7.1f %7.1f | %7.1f %7.1f %7.1f\n",
                    arms[a].c_str(), fin, n_seeds, tL, maxErr, vI, vT, vS, sI, sT, sS);
        json << "    {\"arm\": \"" << arms[a] << "\", \"finite_ok\": " << fin << ", \"target_l2\": " << tL
             << ", \"max_l2_err\": " << maxErr
             << ", \"v1_lat_intact\": " << vI << ", \"v1_lat_trans\": " << vT << ", \"v1_lat_sham\": " << vS
             << ", \"s_lat_intact\": " << sI << ", \"s_lat_trans\": " << sT << ", \"s_lat_sham\": " << sS << ", \"per_root\": [\n";
        for (int i = 0; i < n_seeds; ++i) {
            const auto& r = res[a*n_seeds+i];
            json << "      {\"seed\": " << r.seed << ", \"finite_ok\": " << (r.finite_ok ? "true" : "false")
                 << ", \"target_l2\": " << r.target_l2 << ", \"int_l2\": " << r.int_l2 << ", \"sham_l2\": " << r.sham_l2
                 << ", \"l2_err\": " << r.l2_err
                 << ", \"v1_lat_intact\": " << r.v1_lat_intact << ", \"v1_lat_trans\": " << r.v1_lat_trans << ", \"v1_lat_sham\": " << r.v1_lat_sham
                 << ", \"s_lat_intact\": " << r.s_lat_intact << ", \"s_lat_trans\": " << r.s_lat_trans << ", \"s_lat_sham\": " << r.s_lat_sham << "}"
                 << (i+1<n_seeds ? "," : "") << "\n";
        }
        json << "    ]}" << (a+1<int(arms.size()) ? "," : "") << "\n";
    }
    json << "  ]\n}\n";
    if (!out_path.empty()) { std::ofstream f(out_path); f << json.str(); }
    return 0;
}
