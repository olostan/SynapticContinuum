#include "so01_medium.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <filesystem>

using namespace exp0012;

// ============================================================================
// Frozen linear/centroid readouts for Org B (Regional 9D vs Global Aggregate 3D)
// Fit strictly on discovery roots, exported with full weights before holdout!
// ============================================================================

template<size_t K>
struct CentroidReadout {
    std::array<double, K> mu[3] = {};
    void fit(const std::vector<std::array<double, K>> xs[3]) {
        for (int c = 0; c < 3; ++c) {
            mu[c].fill(0.0);
            for (const auto& v : xs[c]) for (size_t k = 0; k < K; ++k) mu[c][k] += v[k];
            for (size_t k = 0; k < K; ++k) mu[c][k] /= std::max<size_t>(1, xs[c].size());
        }
    }
    int predict(const std::array<double, K>& x) const {
        int best = 0; double bd = 1e18;
        for (int c = 0; c < 3; ++c) {
            double d = l2_rms(x, mu[c]);
            if (d < bd) { bd = d; best = c; }
        }
        return best;
    }
};

struct So01FrozenDecoders {
    CentroidReadout<9> b_reg;
    CentroidReadout<3> b_agg;
    CentroidReadout<9> a_reg;

    void save_json(const std::string& path, const std::string& tag) const {
        std::ofstream ofs(path);
        auto dump_mu = [&](const char* name, auto& ro, size_t K) {
            ofs << "  \"" << name << "\": [";
            for (int c = 0; c < 3; ++c) {
                ofs << (c ? ",[" : "[");
                for (size_t k = 0; k < K; ++k) ofs << (k ? "," : "") << json_num(ro.mu[c][k]);
                ofs << "]";
            }
            ofs << "]";
        };
        ofs << "{\n  \"tag\": \"" << tag << "\",\n";
        dump_mu("b_reg_centroids", b_reg, 9); ofs << ",\n";
        dump_mu("b_agg_centroids", b_agg, 3); ofs << ",\n";
        dump_mu("a_reg_centroids", a_reg, 9); ofs << "\n}\n";
    }
};

// Helper: dominant assembly index (0, 1, or 2) in Org B
inline int b_winner(const So01Features& f) {
    double a0 = f.b_reg[0], a1 = f.b_reg[3], a2 = f.b_reg[6];
    if (a0 >= a1 && a0 >= a2) return 0;
    if (a1 >= a0 && a1 >= a2) return 1;
    return 2;
}

// ============================================================================
// G1 Evaluation: Org A -> E_A -> Org B selectivity, causal cuts, shuffle, rescue
// ============================================================================
struct G1EvalResult {
    bool finite_ok = true;
    bool zero_leak_ok = false;
    bool ext_dose_ok = false;
    double ext_dose_diff = 0.0;
    double emit_doses[9] = {};       // Integrated ||E_A|| over t=10..100 for branches 0..8
    double emit_dose_diff_c012 = 0.0;
    // Intact Org B features at t=80 (post-cue +72, peak internal propagation!)
    So01Features f_intact[9];
    So01Features f_amp_lo[3];
    So01Features f_amp_hi[3];
    double b_btw = 0, b_jit = 0, b_nuis = 0, b_mar = 0;
    double a_mar = 0;
    int winners_c012[3] = {-1, -1, -1};
    // Recovery at t=500 (no reset)
    double a_recov_max_r = 0.0, b_recov_max_r = 0.0;
    // Causal interventions (all probe-only at t >= 14, strictly AFTER external cue ended at t=8!)
    double cut_a2b_btw = 0.0, cut_a2b_max_r = 0.0;
    double shuf_e_mar = 0.0, shuf_e_btw = 0.0;
    double rescue_mar = 0.0, rescue_btw = 0.0;
    int rescue_winners[3] = {-1, -1, -1};
    double sham_diff = 0.0;
};

static G1EvalResult eval_g1(const So01Graph& g, const So01State& base, const So01LawConfig& cfg,
                            uint32_t num_threads, uint64_t seed, bool run_recov_and_rescue = true,
                            Watchdog* wd = nullptr) {
    G1EvalResult out;
    out.zero_leak_ok = g.audit.zero_leakage_ok();
    auto f_base = extract_so01_features(g, base);
    float ton_b = static_cast<float>(f_base.b_bg_act * 0.78); // approx tonic

    const uint32_t T_EVAL = 64;
    double ext_doses[8] = {};
    // Record E_A trajectories for C0, C1, C2 (and J0..J2, N6..N8) for causal rescue replay!
    std::vector<EmissionSample> rec_e[9];

    for (int br = 0; br < 9; ++br) {
        So01State st = base;
        double ed = 0.0, emd = 0.0;
        if (run_recov_and_rescue) rec_e[br].resize(T_EVAL + 1);
        for (uint32_t t = 0; t <= T_EVAL; ++t) {
            if (wd && (t % 40 == 0) && !wd->check()) { out.finite_ok = false; return out; }
            if (t <= 8) ed += inject_so01_cue(g, st, br, t, 1.0f);
            auto em = measure_emission(g, st);
            if (run_recov_and_rescue) rec_e[br][t] = em;
            if (t >= 10) emd += std::hypot(em.ex, em.ey);
            if (t == T_EVAL) out.f_intact[br] = extract_so01_features(g, st);
            if (t < T_EVAL && !step_so01(g, st, cfg, num_threads, So01Intervention::NONE, ton_b)) {
                out.finite_ok = false; return out;
            }
        }
        if (br < 8) ext_doses[br] = ed;
        out.emit_doses[br] = emd;
    }

    // Sham clone check on br=0
    {
        So01State st = base;
        for (uint32_t t = 0; t <= T_EVAL; ++t) {
            if (t <= 8) inject_so01_cue(g, st, 0, t, 1.0f);
            if (t < T_EVAL) step_so01(g, st, cfg, num_threads, So01Intervention::NONE, ton_b);
        }
        auto f_sh = extract_so01_features(g, st);
        out.sham_diff = l2_rms(f_sh.b_reg, out.f_intact[0].b_reg);
    }

    // Amplitude variants (0.80x and 1.20x) for C0, C1, C2
    for (int c = 0; c < 3; ++c) {
        for (int av = 0; av < 2; ++av) {
            float asc = (av == 0) ? 0.80f : 1.20f;
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                if (t <= 8) inject_so01_cue(g, st, c, t, asc);
                if (t == T_EVAL) {
                    if (av == 0) out.f_amp_lo[c] = extract_so01_features(g, st);
                    else out.f_amp_hi[c] = extract_so01_features(g, st);
                }
                if (t < T_EVAL && !step_so01(g, st, cfg, num_threads, So01Intervention::NONE, ton_b)) {
                    out.finite_ok = false; return out;
                }
            }
        }
    }

    double dmin = ext_doses[0], dmax = ext_doses[0];
    for (int b = 1; b < 8; ++b) { dmin = std::min(dmin, ext_doses[b]); dmax = std::max(dmax, ext_doses[b]); }
    out.ext_dose_diff = (dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin));
    out.ext_dose_ok = (out.ext_dose_diff <= kDoseRelTolerance) && (dmin > 1e-4);

    double emin = std::min({out.emit_doses[0], out.emit_doses[1], out.emit_doses[2]});
    double emax = std::max({out.emit_doses[0], out.emit_doses[1], out.emit_doses[2]});
    out.emit_dose_diff_c012 = (emax - emin) / std::max(1e-6, 0.5 * (emax + emin));

    auto calc_mar = [&](const So01Features fs[9], bool use_b, double& btw, double& jit, double& nuis) {
        auto get = [&](int idx) -> const std::array<double, 9>& { return use_b ? fs[idx].b_reg : fs[idx].a_reg; };
        btw = std::min({l2_rms(get(0), get(1)), l2_rms(get(0), get(2)), l2_rms(get(1), get(2))});
        jit = std::max({l2_rms(get(0), get(3)), l2_rms(get(1), get(4)), l2_rms(get(2), get(5))});
        nuis = std::max(l2_rms(get(6), get(8)), l2_rms(get(7), get(8)));
        return btw - std::max(jit, nuis);
    };
    out.b_mar = calc_mar(out.f_intact, true, out.b_btw, out.b_jit, out.b_nuis);
    double ab, aj, an;
    out.a_mar = calc_mar(out.f_intact, false, ab, aj, an);
    for (int c = 0; c < 3; ++c) out.winners_c012[c] = b_winner(out.f_intact[c]);

    // Causal intervention 1: Probe-only CUT_A_TO_B (applied ONLY at t >= 14, AFTER external cue ended at t=8!)
    {
        So01Features fc[3];
        for (int c = 0; c < 3; ++c) {
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                if (t <= 8) inject_so01_cue(g, st, c, t, 1.0f);
                if (t == T_EVAL) fc[c] = extract_so01_features(g, st);
                So01Intervention iv = (t >= 14) ? So01Intervention::CUT_A_TO_B : So01Intervention::NONE;
                if (t < T_EVAL) step_so01(g, st, cfg, num_threads, iv, ton_b);
            }
            out.cut_a2b_max_r = std::max(out.cut_a2b_max_r, fc[c].b_max_r);
        }
        out.cut_a2b_btw = std::min({l2_rms(fc[0].b_reg, fc[1].b_reg),
                                    l2_rms(fc[0].b_reg, fc[2].b_reg),
                                    l2_rms(fc[1].b_reg, fc[2].b_reg)});
    }

    // Causal intervention 2: Energy-matched unstructured SHUFFLE_E_DIRECTION (t >= 14)
    {
        So01Features fs[9];
        for (int br = 0; br < 9; ++br) {
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                if (t <= 8) inject_so01_cue(g, st, br, t, 1.0f);
                if (t == T_EVAL) fs[br] = extract_so01_features(g, st);
                So01Intervention iv = (t >= 14) ? So01Intervention::SHUFFLE_E_DIRECTION : So01Intervention::NONE;
                if (t < T_EVAL) step_so01(g, st, cfg, num_threads, iv, ton_b, seed + br * 1009ULL + t);
            }
        }
        double sj, sn;
        out.shuf_e_mar = calc_mar(fs, true, out.shuf_e_btw, sj, sn);
    }

    // Causal intervention 3: RESCUE_E_REPLAY (ZERO external cue to Org A or Org B! Replay recorded E_A only!)
    if (run_recov_and_rescue) {
        So01Features fr[9];
        for (int br = 0; br < 9; ++br) {
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                // INTENTIONALLY NO inject_so01_cue! External world is completely silent!
                if (t == T_EVAL) fr[br] = extract_so01_features(g, st);
                if (t < T_EVAL) {
                    step_so01(g, st, cfg, num_threads, So01Intervention::RESCUE_E_REPLAY, ton_b, 0, &rec_e[br][t]);
                }
            }
        }
        double rj, rn;
        out.rescue_mar = calc_mar(fr, true, out.rescue_btw, rj, rn);
        for (int c = 0; c < 3; ++c) out.rescue_winners[c] = b_winner(fr[c]);

        // Recovery at t = +500 (no reset)
        for (int c = 0; c < 3; ++c) {
            So01State st = base;
            for (uint32_t t = 0; t <= 508; ++t) {
                if (t <= 8) inject_so01_cue(g, st, c, t, 1.0f);
                if (t < 508) step_so01(g, st, cfg, num_threads, So01Intervention::NONE, ton_b);
            }
            auto f5 = extract_so01_features(g, st);
            out.a_recov_max_r = std::max(out.a_recov_max_r, f5.a_max_r);
            out.b_recov_max_r = std::max(out.b_recov_max_r, f5.b_max_r);
        }
    }
    return out;
}

// ============================================================================
// G2 Evaluation: Source x Context Factorial in Org B
// Mode 1 (orthogonal_ctx = true): Context set in BG_B at t=0 -> wait 180 -> Org A cue at t=180
//   (bit-identical Org A emission across contexts!)
// Mode 2 (orthogonal_ctx = false): Purely internal-history context! Prior Org A cue (C0) at t=0
//   propagates internally to Org B & elevates BG_B -> wait 220 (BOTH Org A & Org B recover to a=0!)
//   -> second Org A cue at t=220. ZERO external input EVER touches Org B!
// ============================================================================
struct G2EvalResult {
    bool finite_ok = true;
    double pre_b_max_r = 0.0;        // Org B active firing right before Org A cue!
    double pre_b_bg_m_ctx0 = 0.0;    // BG_B modulatory state under Ctx_0
    double pre_b_bg_m_ctx1 = 0.0;    // BG_B modulatory state under Ctx_1
    double emit_dose_diff = 0.0;     // Internal emission dose difference between Ctx_0 and Ctx_1!
    double g2_interact = 0.0;        // RMS Source x Context factorial interaction on B0..B2!
    int win_ctx0[3] = {-1, -1, -1};  // Winning B assembly for C0, C1, C2 under Ctx_0
    int win_ctx1[3] = {-1, -1, -1};  // Winning B assembly for C0, C1, C2 under Ctx_1
    double b_mar_ctx0 = 0.0;         // Source selectivity within Ctx_0
    double b_mar_ctx1 = 0.0;         // Source selectivity within Ctx_1
    // Probe-only causal cuts (applied ONLY at t >= t_cue, AFTER context was encoded & Org B recovered!)
    double interact_cut_bgb = 0.0;   // CUT_BG_B_TO_REC_B probe-only
    double interact_cut_a2b = 0.0;   // CUT_A_TO_B probe-only
    double interact_static_bgb = 0.0;// STATIC_BG_B_GAIN probe-only
    double interact_pass_m = 0.0;    // PASSIVE_M_B_ONLY probe-only
    int win_ctx1_cut_bgb[3] = {-1, -1, -1};
};

static G2EvalResult eval_g2(const So01Graph& g, const So01State& base, const So01LawConfig& cfg,
                            uint32_t num_threads, bool orthogonal_ctx, Watchdog* wd = nullptr) {
    G2EvalResult out;
    auto f_base = extract_so01_features(g, base);
    float ton_b = static_cast<float>(f_base.b_bg_act * 0.78);

    const uint32_t T_CUE = orthogonal_ctx ? 100u : 260u;

    // Prepare the two context checkpoints (Ctx_0 = neutral, Ctx_1 = elevated BG_B context)
    So01State st_ctx[2] = {base, base};
    for (int cx = 0; cx < 2; ++cx) {
        if (orthogonal_ctx) {
            if (cx == 1) inject_so01_b_context(g, st_ctx[cx], 0.65f);
            for (uint32_t t = 0; t < T_CUE; ++t) {
                if (!step_so01(g, st_ctx[cx], cfg, num_threads, So01Intervention::NONE, ton_b)) {
                    out.finite_ok = false; return out;
                }
            }
        } else {
            // Purely internal-history context: prior Org A cue (C0) at t=0..8 -> Org A -> E_A -> Org B -> BG_B!
            // Wait 260 steps so BOTH Org A and Org B recover to a = 0!
            for (uint32_t t = 0; t < T_CUE; ++t) {
                if (cx == 1 && t <= 8) inject_so01_cue(g, st_ctx[cx], 0, t, 1.0f);
                if (!step_so01(g, st_ctx[cx], cfg, num_threads, So01Intervention::NONE, ton_b)) {
                    out.finite_ok = false; return out;
                }
            }
        }
    }

    auto fp0 = extract_so01_features(g, st_ctx[0]);
    auto fp1 = extract_so01_features(g, st_ctx[1]);
    out.pre_b_max_r = std::max(fp0.b_max_r, fp1.b_max_r);
    out.pre_b_bg_m_ctx0 = fp0.b_bg_m;
    out.pre_b_bg_m_ctx1 = fp1.b_bg_m;

    auto run_arm = [&](So01Intervention probe_iv, So01Features f_out[2][4], double em_doses[2][3]) {
        for (int cx = 0; cx < 2; ++cx) {
            for (int c = 0; c < 4; ++c) { // 0=C0, 1=C1, 2=C2, 3=no-cue(8)
                int br = (c < 3) ? c : 8;
                So01State st = st_ctx[cx];
                double emd = 0.0;
                for (uint32_t t = 0; t <= 64; ++t) {
                    if (wd && (t % 40 == 0) && !wd->check()) { out.finite_ok = false; return; }
                    if (t <= 8) inject_so01_cue(g, st, br, t, 1.0f);
                    auto em = measure_emission(g, st);
                    if (t >= 10) emd += std::hypot(em.ex, em.ey);
                    if (t == 64) f_out[cx][c] = extract_so01_features(g, st);
                    if (t < 64) step_so01(g, st, cfg, num_threads, probe_iv, ton_b);
                }
                if (c < 3) em_doses[cx][c] = emd;
            }
        }
    };

    auto calc_interact = [&](const So01Features f[2][4]) {
        // Mean over C0, C1, C2 of RMS([f(ctx0, Ck) - f(ctx0, nocue)] - [f(ctx1, Ck) - f(ctx1, nocue)])
        double acc = 0.0;
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (size_t k = 0; k < 9; ++k) {
                double d0 = f[0][c].b_reg[k] - f[0][3].b_reg[k];
                double d1 = f[1][c].b_reg[k] - f[1][3].b_reg[k];
                double diff = d0 - d1;
                s += diff * diff;
            }
            acc += std::sqrt(s / 9.0);
        }
        return acc / 3.0;
    };

    So01Features f_int[2][4]; double em_int[2][3] = {};
    run_arm(So01Intervention::NONE, f_int, em_int);
    out.g2_interact = calc_interact(f_int);
    double max_edd = 0.0;
    for (int c = 0; c < 3; ++c) {
        double edd = std::abs(em_int[0][c] - em_int[1][c]) / std::max(1e-6, 0.5 * (em_int[0][c] + em_int[1][c]));
        max_edd = std::max(max_edd, edd);
        out.win_ctx0[c] = b_winner(f_int[0][c]);
        out.win_ctx1[c] = b_winner(f_int[1][c]);
    }
    out.emit_dose_diff = max_edd;
    out.b_mar_ctx0 = std::min({l2_rms(f_int[0][0].b_reg, f_int[0][1].b_reg),
                               l2_rms(f_int[0][0].b_reg, f_int[0][2].b_reg),
                               l2_rms(f_int[0][1].b_reg, f_int[0][2].b_reg)});
    out.b_mar_ctx1 = std::min({l2_rms(f_int[1][0].b_reg, f_int[1][1].b_reg),
                               l2_rms(f_int[1][0].b_reg, f_int[1][2].b_reg),
                               l2_rms(f_int[1][1].b_reg, f_int[1][2].b_reg)});

    // Probe-only causal interventions!
    So01Features f_iv[2][4]; double em_iv[2][3] = {};
    run_arm(So01Intervention::CUT_BG_B_TO_REC_B, f_iv, em_iv);
    out.interact_cut_bgb = calc_interact(f_iv);
    for (int c = 0; c < 3; ++c) out.win_ctx1_cut_bgb[c] = b_winner(f_iv[1][c]);

    run_arm(So01Intervention::CUT_A_TO_B, f_iv, em_iv);
    out.interact_cut_a2b = calc_interact(f_iv);

    run_arm(So01Intervention::STATIC_BG_B_GAIN, f_iv, em_iv);
    out.interact_static_bgb = calc_interact(f_iv);

    run_arm(So01Intervention::PASSIVE_M_B_ONLY, f_iv, em_iv);
    out.interact_pass_m = calc_interact(f_iv);

    return out;
}

// ============================================================================
// G4 Exploratory: Closed-loop Org A -> E_A -> Org B -> BG_A feedback test!
// ============================================================================
struct G4EvalResult {
    bool finite_ok = true;
    double bga_m_intact = 0.0;
    double bga_m_cut_fb = 0.0;
    double del_a_interact_intact = 0.0;
    double del_a_interact_cut_fb = 0.0;
    double pre_a_max_r = 0.0, pre_b_max_r = 0.0;
};

static G4EvalResult eval_g4(const So01Graph& g, const So01State& base, const So01LawConfig& cfg,
                            uint32_t num_threads) {
    G4EvalResult out;
    auto f_base = extract_so01_features(g, base);
    float ton_b = static_cast<float>(f_base.b_bg_act * 0.78);

    // Measure BG_A modulation & delayed Org A probe at t=220 after C0 vs NoCue, WITH vs WITHOUT B->BG_A feedback!
    auto run_fb = [&](So01Intervention iv, double& bga_m_c0, double& a_inter) {
        So01Features f_c0p, f_c00, f_ncp, f_nc0;
        for (int prior = 0; prior < 2; ++prior) {
            for (int probe = 0; probe < 2; ++probe) {
                So01State st = base;
                for (uint32_t t = 0; t <= 328; ++t) {
                    if (prior == 1 && t <= 8) inject_so01_cue(g, st, 0, t, 1.0f);
                    if (t == 279 && prior == 1 && probe == 0) {
                        auto fp = extract_so01_features(g, st);
                        bga_m_c0 = fp.a_bg_m;
                        out.pre_a_max_r = std::max(out.pre_a_max_r, fp.a_max_r);
                        out.pre_b_max_r = std::max(out.pre_b_max_r, fp.b_max_r);
                    }
                    if (probe == 1 && t >= 280 && t <= 288) inject_so01_cue(g, st, 1, t - 280, 1.0f);
                    if (t < 328) step_so01(g, st, cfg, num_threads, iv, ton_b);
                }
                auto fe = extract_so01_features(g, st);
                if (prior == 1 && probe == 1) f_c0p = fe;
                else if (prior == 1 && probe == 0) f_c00 = fe;
                else if (prior == 0 && probe == 1) f_ncp = fe;
                else f_nc0 = fe;
            }
        }
        double s = 0.0;
        for (size_t k = 0; k < 9; ++k) {
            double d1 = f_c0p.a_reg[k] - f_c00.a_reg[k];
            double d0 = f_ncp.a_reg[k] - f_nc0.a_reg[k];
            double v = d1 - d0;
            s += v * v;
        }
        a_inter = std::sqrt(s / 9.0);
    };
    run_fb(So01Intervention::NONE, out.bga_m_intact, out.del_a_interact_intact);
    run_fb(So01Intervention::CUT_G4_FEEDBACK, out.bga_m_cut_fb, out.del_a_interact_cut_fb);
    return out;
}

// ============================================================================
// Unit Tests (--mode tests)
// ============================================================================
static int run_tests(uint32_t num_threads, const std::string& out_dir) {
    std::filesystem::create_directories(out_dir);
    auto cfg = so01_default_config();
    auto g = build_so01_graph(16384, 16, 16, So01Topology::SHARED_UNTYPED_CARRIER, 3001ULL);
    So01State st; st.init(g, 3001ULL);
    for (uint32_t t = 0; t < 80; ++t) step_so01(g, st, cfg, num_threads);

    auto g1 = eval_g1(g, st, cfg, num_threads, 3001ULL, true);

    bool t1_zero_leak = g.audit.zero_leakage_ok() && g.audit.A_direct_to_B == 0 && g.audit.A_to_E_edges > 0 && g.audit.E_to_B_edges > 0;
    bool t2_sham = (g1.sham_diff == 0.0);
    bool t3_dose = g1.ext_dose_ok && (g1.emit_dose_diff_c012 < 0.08);
    bool t4_cut = (g1.cut_a2b_btw < 1e-4) && (g1.cut_a2b_max_r < 1e-4);
    bool t5_finite = g1.finite_ok;
    bool all_ok = t1_zero_leak && t2_sham && t3_dose && t4_cut && t5_finite;

    std::cout << "=== SO-01 Unit Tests ===\n"
              << "  T1_ZeroLeakageAudit: " << (t1_zero_leak ? "PASS" : "FAIL")
              << " (ext_to_B=" << g.audit.ext_port_in_to_B << " S_A_to_B=" << g.audit.S_A_to_B
              << " A_dir_B=" << g.audit.A_direct_to_B << " A2E=" << g.audit.A_to_E_edges
              << " E2B=" << g.audit.E_to_B_edges << ")\n"
              << "  T2_ExactShamClone:   " << (t2_sham ? "PASS" : "FAIL") << " (diff=" << g1.sham_diff << ")\n"
              << "  T3_DoseBalance:      " << (t3_dose ? "PASS" : "FAIL")
              << " (ext_dd=" << g1.ext_dose_diff << " emit_dd=" << g1.emit_dose_diff_c012 << ")\n"
              << "  T4_ProbeCutCollapses:" << (t4_cut ? "PASS" : "FAIL")
              << " (cut_btw=" << g1.cut_a2b_btw << " cut_max_r=" << g1.cut_a2b_max_r << ")\n"
              << "  T5_FiniteBounded:    " << (t5_finite ? "PASS" : "FAIL") << "\n";

    std::ofstream ofs(out_dir + "/so01_tests.json");
    ofs << "{\"all_pass\":" << (all_ok ? "true" : "false")
        << ",\"T1_ZeroLeakageAudit\":" << (t1_zero_leak ? "true" : "false")
        << ",\"T2_ExactShamClone\":" << (t2_sham ? "true" : "false")
        << ",\"T3_DoseBalance\":" << (t3_dose ? "true" : "false")
        << ",\"T4_ProbeCutCollapses\":" << (t4_cut ? "true" : "false")
        << ",\"T5_FiniteBounded\":" << (t5_finite ? "true" : "false") << "}\n";
    return all_ok ? 0 : 1;
}

// ============================================================================
// Discovery & Holdout Runner
// ============================================================================
static void run_suite(const std::string& mode, uint32_t N, uint32_t M,
                      const std::vector<uint64_t>& seeds, uint32_t num_threads,
                      const std::string& out_dir, bool run_g0_12k,
                      So01FrozenDecoders* fit_dec_out = nullptr,
                      const So01FrozenDecoders* eval_dec_in = nullptr) {
    std::filesystem::create_directories(out_dir);
    auto cfg = so01_default_config();
    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + 1800.0;

    std::ofstream g1_ofs(out_dir + "/" + mode + "_g1_g2_g3_g4.jsonl");
    std::vector<std::array<double, 9>> b_reg_tr[3], a_reg_tr[3];
    std::vector<std::array<double, 3>> b_agg_tr[3];

    int tot_b_reg_ok = 0, tot_b_agg_ok = 0, tot_a_reg_ok = 0, tot_eval = 0;

    std::cout << "\n=== SO-01 Suite [" << mode << "] N=" << N << " M=" << M << " ===\n";

    for (uint64_t sd : seeds) {
        double t0 = now_sec();
        auto g = build_so01_graph(N, M, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd);
        So01State base; base.init(g, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01(g, base, cfg, num_threads);

        // 1. G1
        auto g1 = eval_g1(g, base, cfg, num_threads, sd, true, &wd);
        if (fit_dec_out) {
            for (int c = 0; c < 3; ++c) {
                b_reg_tr[c].push_back(g1.f_intact[c].b_reg);
                b_reg_tr[c].push_back(g1.f_intact[c + 3].b_reg);
                b_reg_tr[c].push_back(g1.f_amp_lo[c].b_reg);
                b_reg_tr[c].push_back(g1.f_amp_hi[c].b_reg);
                b_agg_tr[c].push_back(g1.f_intact[c].b_agg);
                b_agg_tr[c].push_back(g1.f_intact[c + 3].b_agg);
                b_agg_tr[c].push_back(g1.f_amp_lo[c].b_agg);
                b_agg_tr[c].push_back(g1.f_amp_hi[c].b_agg);
                a_reg_tr[c].push_back(g1.f_intact[c].a_reg);
                a_reg_tr[c].push_back(g1.f_intact[c + 3].a_reg);
                a_reg_tr[c].push_back(g1.f_amp_lo[c].a_reg);
                a_reg_tr[c].push_back(g1.f_amp_hi[c].a_reg);
            }
        }
        int seed_b_reg = 0, seed_b_agg = 0, seed_a_reg = 0;
        if (eval_dec_in) {
            auto chk = [&](const So01Features& f, int c) {
                if (eval_dec_in->b_reg.predict(f.b_reg) == c) { ++seed_b_reg; ++tot_b_reg_ok; }
                if (eval_dec_in->b_agg.predict(f.b_agg) == c) { ++seed_b_agg; ++tot_b_agg_ok; }
                if (eval_dec_in->a_reg.predict(f.a_reg) == c) { ++seed_a_reg; ++tot_a_reg_ok; }
                ++tot_eval;
            };
            for (int c = 0; c < 3; ++c) {
                chk(g1.f_intact[c], c);
                chk(g1.f_intact[c + 3], c);
                chk(g1.f_amp_lo[c], c);
                chk(g1.f_amp_hi[c], c);
            }
        }

        // 2. G2a (orthogonal BG_B context) & G2b (purely internal-history context, ZERO external input to Org B!)
        auto g2_orth = eval_g2(g, base, cfg, num_threads, true, &wd);
        auto g2_int  = eval_g2(g, base, cfg, num_threads, false, &wd);

        // 3. G3 Comparators: (a) FIXED_TYPED_BRIDGE, (b) ±20 deg angle heterogeneity (0.35 rad)
        auto g_typed = build_so01_graph(N, M, 16, So01Topology::FIXED_TYPED_BRIDGE, sd);
        So01State base_t; base_t.init(g_typed, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01(g_typed, base_t, cfg, num_threads);
        auto g2_typed = eval_g2(g_typed, base_t, cfg, num_threads, true, &wd);

        auto g_jit = build_so01_graph(N, M, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd, 0.35f);
        So01State base_j; base_j.init(g_jit, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01(g_jit, base_j, cfg, num_threads);
        auto g1_jit = eval_g1(g_jit, base_j, cfg, num_threads, sd, false, &wd);
        auto g2_jit = eval_g2(g_jit, base_j, cfg, num_threads, true, &wd);

        // 4. G4 Exploratory closed-loop feedback (B -> BG_A)
        auto cfg_g4 = cfg; cfg_g4.g4_b_to_bga = 0.35f;
        auto g_fb = build_so01_graph(N, M, 16, So01Topology::WITH_G4_FEEDBACK, sd);
        So01State base_fb; base_fb.init(g_fb, sd);
        for (uint32_t t = 0; t < 80; ++t) step_so01(g_fb, base_fb, cfg_g4, num_threads);
        auto g4 = eval_g4(g_fb, base_fb, cfg_g4, num_threads);

        std::cout << "  [sd=" << sd << " wall=" << std::fixed << std::setprecision(1) << (now_sec() - t0) << "s]\n"
                  << "    G1: leak=" << (g1.zero_leak_ok ? "0" : "FAIL")
                  << " B_mar=" << std::setprecision(4) << g1.b_mar
                  << " (btw=" << g1.b_btw << " jit=" << g1.b_jit << " nuis=" << g1.b_nuis << ")"
                  << " win=[" << g1.winners_c012[0] << "," << g1.winners_c012[1] << "," << g1.winners_c012[2] << "]"
                  << " emit_dd=" << g1.emit_dose_diff_c012
                  << " | cutA2B=" << g1.cut_a2b_btw << " shufE=" << g1.shuf_e_mar
                  << " rescue=" << g1.rescue_mar << " recov(A/B)=" << g1.a_recov_max_r << "/" << g1.b_recov_max_r;
        if (eval_dec_in) {
            std::cout << " | acc(B_reg/B_agg)=" << seed_b_reg << "/" << seed_b_agg << " of 12";
        }
        std::cout << "\n    G2_orth: pre_B=" << g2_orth.pre_b_max_r
                  << " bgm=" << g2_orth.pre_b_bg_m_ctx0 << "->" << g2_orth.pre_b_bg_m_ctx1
                  << " emit_dd=" << g2_orth.emit_dose_diff
                  << " interact=" << g2_orth.g2_interact
                  << " mar(c0/c1)=" << g2_orth.b_mar_ctx0 << "/" << g2_orth.b_mar_ctx1
                  << " win0=[" << g2_orth.win_ctx0[0] << "," << g2_orth.win_ctx0[1] << "," << g2_orth.win_ctx0[2] << "]"
                  << " win1=[" << g2_orth.win_ctx1[0] << "," << g2_orth.win_ctx1[1] << "," << g2_orth.win_ctx1[2] << "]"
                  << " cutBGb_win1=[" << g2_orth.win_ctx1_cut_bgb[0] << "," << g2_orth.win_ctx1_cut_bgb[1] << "," << g2_orth.win_ctx1_cut_bgb[2] << "]"
                  << " | cutBGb=" << g2_orth.interact_cut_bgb << " statBGb=" << g2_orth.interact_static_bgb
                  << " passM=" << g2_orth.interact_pass_m << " cutA2B=" << g2_orth.interact_cut_a2b
                  << "\n    G2_intHist (0 ext to B!): pre_B=" << g2_int.pre_b_max_r
                  << " bgm=" << g2_int.pre_b_bg_m_ctx0 << "->" << g2_int.pre_b_bg_m_ctx1
                  << " interact=" << g2_int.g2_interact
                  << " win0=[" << g2_int.win_ctx0[0] << "," << g2_int.win_ctx0[1] << "," << g2_int.win_ctx0[2] << "]"
                  << " win1=[" << g2_int.win_ctx1[0] << "," << g2_int.win_ctx1[1] << "," << g2_int.win_ctx1[2] << "]"
                  << " | cutBGb=" << g2_int.interact_cut_bgb
                  << "\n    G3: typed_bridge_interact=" << g2_typed.g2_interact
                  << " (win1=[" << g2_typed.win_ctx1[0] << "," << g2_typed.win_ctx1[1] << "," << g2_typed.win_ctx1[2] << "])"
                  << " | jit20deg B_mar=" << g1_jit.b_mar << " G2_interact=" << g2_jit.g2_interact
                  << "\n    G4: bga_m(int/cut)=" << g4.bga_m_intact << "/" << g4.bga_m_cut_fb
                  << " delA(int/cut)=" << g4.del_a_interact_intact << "/" << g4.del_a_interact_cut_fb
                  << " pre(A/B)=" << g4.pre_a_max_r << "/" << g4.pre_b_max_r << "\n";

        g1_ofs << "{\"mode\":\"" << mode << "\",\"N\":" << N << ",\"M\":" << M << ",\"seed\":" << sd
               << ",\"zero_leak\":" << (g1.zero_leak_ok ? "true" : "false")
               << ",\"g1_b_mar\":" << json_num(g1.b_mar) << ",\"g1_b_btw\":" << json_num(g1.b_btw)
               << ",\"g1_b_jit\":" << json_num(g1.b_jit) << ",\"g1_b_nuis\":" << json_num(g1.b_nuis)
               << ",\"g1_emit_dd\":" << json_num(g1.emit_dose_diff_c012)
               << ",\"g1_emit_doses\":[" << json_num(g1.emit_doses[0]) << "," << json_num(g1.emit_doses[1]) << "," << json_num(g1.emit_doses[2]) << "," << json_num(g1.emit_doses[6]) << "," << json_num(g1.emit_doses[8]) << "]"
               << ",\"g1_win\":[" << g1.winners_c012[0] << "," << g1.winners_c012[1] << "," << g1.winners_c012[2] << "]"
               << ",\"g1_cut_a2b_btw\":" << json_num(g1.cut_a2b_btw) << ",\"g1_shuf_e_mar\":" << json_num(g1.shuf_e_mar)
               << ",\"g1_rescue_mar\":" << json_num(g1.rescue_mar)
               << ",\"g1_recov_a\":" << json_num(g1.a_recov_max_r) << ",\"g1_recov_b\":" << json_num(g1.b_recov_max_r)
               << ",\"g1_sham\":" << json_num(g1.sham_diff)
               << ",\"g1_b_reg_ok\":" << seed_b_reg << ",\"g1_b_agg_ok\":" << seed_b_agg
               << ",\"g2o_pre_b\":" << json_num(g2_orth.pre_b_max_r) << ",\"g2o_emit_dd\":" << json_num(g2_orth.emit_dose_diff)
               << ",\"g2o_interact\":" << json_num(g2_orth.g2_interact)
               << ",\"g2o_win0\":[" << g2_orth.win_ctx0[0] << "," << g2_orth.win_ctx0[1] << "," << g2_orth.win_ctx0[2] << "]"
               << ",\"g2o_win1\":[" << g2_orth.win_ctx1[0] << "," << g2_orth.win_ctx1[1] << "," << g2_orth.win_ctx1[2] << "]"
               << ",\"g2o_cut_bgb\":" << json_num(g2_orth.interact_cut_bgb)
               << ",\"g2o_stat_bgb\":" << json_num(g2_orth.interact_static_bgb)
               << ",\"g2o_pass_m\":" << json_num(g2_orth.interact_pass_m)
               << ",\"g2o_cut_a2b\":" << json_num(g2_orth.interact_cut_a2b)
               << ",\"g2i_pre_b\":" << json_num(g2_int.pre_b_max_r) << ",\"g2i_interact\":" << json_num(g2_int.g2_interact)
               << ",\"g2i_win0\":[" << g2_int.win_ctx0[0] << "," << g2_int.win_ctx0[1] << "," << g2_int.win_ctx0[2] << "]"
               << ",\"g2i_win1\":[" << g2_int.win_ctx1[0] << "," << g2_int.win_ctx1[1] << "," << g2_int.win_ctx1[2] << "]"
               << ",\"g2i_cut_bgb\":" << json_num(g2_int.interact_cut_bgb)
               << ",\"g3_typed_interact\":" << json_num(g2_typed.g2_interact)
               << ",\"g3_jit20_b_mar\":" << json_num(g1_jit.b_mar) << ",\"g3_jit20_g2_int\":" << json_num(g2_jit.g2_interact)
               << ",\"g4_bga_m_int\":" << json_num(g4.bga_m_intact) << ",\"g4_bga_m_cut\":" << json_num(g4.bga_m_cut_fb)
               << ",\"g4_delA_int\":" << json_num(g4.del_a_interact_intact) << ",\"g4_delA_cut\":" << json_num(g4.del_a_interact_cut_fb)
               << "}\n";
        g1_ofs.flush();
    }

    if (fit_dec_out) {
        fit_dec_out->b_reg.fit(b_reg_tr);
        fit_dec_out->b_agg.fit(b_agg_tr);
        fit_dec_out->a_reg.fit(a_reg_tr);
        fit_dec_out->save_json(out_dir + "/so01_frozen_decoders.json", mode);
    }
    if (eval_dec_in && tot_eval > 0) {
        std::cout << "  Frozen Readout Totals: B_reg=" << tot_b_reg_ok << "/" << tot_eval
                  << " (" << std::fixed << std::setprecision(1) << (100.0 * tot_b_reg_ok / tot_eval) << "%)"
                  << " vs B_agg=" << tot_b_agg_ok << "/" << tot_eval
                  << " (" << (100.0 * tot_b_agg_ok / tot_eval) << "%)"
                  << " [excess=+" << (100.0 * (tot_b_reg_ok - tot_b_agg_ok) / tot_eval) << "pp]\n";
    }

    // 5. Same-lifetime G0 12,000-step continuously stimulated stress test in FULL multi-org medium!
    if (run_g0_12k) {
        std::ofstream g0_ofs(out_dir + "/" + mode + "_g0_stress_12k.jsonl");
        std::cout << "\n=== Same-Lifetime G0 12,000-Step Continuously Stimulated Stress Test (Org A + Org B) ===\n";
        const uint32_t diag_ages[5] = {0, 3000, 6000, 9000, 12000};
        for (size_t si = 0; si < std::min<size_t>(2, seeds.size()); ++si) {
            uint64_t sd = seeds[si];
            auto g = build_so01_graph(N, M, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd);
            So01State st; st.init(g, sd);
            for (uint32_t t = 0; t < 80; ++t) step_so01(g, st, cfg, num_threads);

            std::vector<uint8_t> prev_a(g.N, 0);
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] == 4 || g.role[i] == 9) prev_a[i] = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
            }
            double a2d_acc = 0, d2a_acc = 0; int wc = 0;
            bool fin_ok = true;

            for (uint32_t t = 0; t <= 12000 && fin_ok; ++t) {
                for (uint32_t age : diag_ages) {
                    if (t == age) {
                        auto f = extract_so01_features(g, st);
                        auto g1_age = eval_g1(g, st, cfg, num_threads, sd + age, false, &wd);
                        int b_reg_ok = 0, b_agg_ok = 0;
                        if (eval_dec_in) {
                            for (int c = 0; c < 3; ++c) {
                                if (eval_dec_in->b_reg.predict(g1_age.f_intact[c].b_reg) == c) ++b_reg_ok;
                                if (eval_dec_in->b_reg.predict(g1_age.f_intact[c + 3].b_reg) == c) ++b_reg_ok;
                                if (eval_dec_in->b_reg.predict(g1_age.f_amp_lo[c].b_reg) == c) ++b_reg_ok;
                                if (eval_dec_in->b_reg.predict(g1_age.f_amp_hi[c].b_reg) == c) ++b_reg_ok;
                                if (eval_dec_in->b_agg.predict(g1_age.f_intact[c].b_agg) == c) ++b_agg_ok;
                                if (eval_dec_in->b_agg.predict(g1_age.f_intact[c + 3].b_agg) == c) ++b_agg_ok;
                                if (eval_dec_in->b_agg.predict(g1_age.f_amp_lo[c].b_agg) == c) ++b_agg_ok;
                                if (eval_dec_in->b_agg.predict(g1_age.f_amp_hi[c].b_agg) == c) ++b_agg_ok;
                            }
                        }
                        double ma2d = wc ? a2d_acc / wc : 0.0, md2a = wc ? d2a_acc / wc : 0.0;
                        a2d_acc = 0; d2a_acc = 0; wc = 0;
                        std::cout << "  sd=" << sd << " age=" << std::setw(5) << age
                                  << " bgA(act/R)=" << std::fixed << std::setprecision(4) << f.a_bg_act << "/" << f.a_bg_R
                                  << " bgB(act/R)=" << f.b_bg_act << "/" << f.b_bg_R
                                  << " turn=" << ma2d << "/" << md2a
                                  << " rec(A/B)=" << f.a_max_r << "/" << f.b_max_r
                                  << " A_mar=" << g1_age.a_mar << " B_mar=" << g1_age.b_mar;
                        if (eval_dec_in) std::cout << " earlyB=" << b_reg_ok << "/" << b_agg_ok << " of 12";
                        std::cout << "\n";

                        g0_ofs << "{\"mode\":\"" << mode << "\",\"N\":" << N << ",\"seed\":" << sd << ",\"age\":" << age
                               << ",\"a_bg_act\":" << json_num(f.a_bg_act) << ",\"a_bg_R\":" << json_num(f.a_bg_R)
                               << ",\"b_bg_act\":" << json_num(f.b_bg_act) << ",\"b_bg_R\":" << json_num(f.b_bg_R)
                               << ",\"a2d\":" << json_num(ma2d) << ",\"d2a\":" << json_num(md2a)
                               << ",\"a_max_r\":" << json_num(f.a_max_r) << ",\"b_max_r\":" << json_num(f.b_max_r)
                               << ",\"a_mar\":" << json_num(g1_age.a_mar) << ",\"b_mar\":" << json_num(g1_age.b_mar)
                               << ",\"early_b_reg_ok\":" << b_reg_ok << ",\"early_b_agg_ok\":" << b_agg_ok << "}\n";
                        g0_ofs.flush();
                    }
                }
                if (t == 12000) break;
                uint32_t et = t % 3000;
                if (et >= 100 && et <= 108)        inject_so01_cue(g, st, 0, et - 100, 1.0f);
                else if (et >= 450 && et <= 458)   inject_so01_cue(g, st, 1, et - 450, 0.80f);
                else if (et >= 800 && et <= 808)   inject_so01_cue(g, st, 2, et - 800, 1.20f);
                else if (et >= 1200 && et <= 1208) inject_so01_cue(g, st, 0, et - 1200, 1.0f);
                else if (et >= 1260 && et <= 1268) inject_so01_cue(g, st, 1, et - 1260, 1.0f);
                else if (et >= 1320 && et <= 1328) inject_so01_cue(g, st, 2, et - 1320, 1.0f);
                else if (et >= 1800 && et <= 1808) inject_so01_cue(g, st, 1, et - 1800, 1.0f);
                else if (et >= 2200 && et <= 2208) inject_so01_cue(g, st, 0, et - 2200, 1.20f);

                if (!step_so01(g, st, cfg, num_threads)) { fin_ok = false; break; }
                if ((t + 1) % 200 == 0) {
                    uint32_t cnt = 0, a2d = 0, d2a = 0;
                    for (uint32_t i = 0; i < g.N; ++i) {
                        if (g.role[i] == 4 || g.role[i] == 9) {
                            ++cnt;
                            uint8_t ca = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
                            if (prev_a[i] && !ca) ++a2d;
                            if (!prev_a[i] && ca) ++d2a;
                            prev_a[i] = ca;
                        }
                    }
                    a2d_acc += static_cast<double>(a2d) / std::max(1u, cnt);
                    d2a_acc += static_cast<double>(d2a) / std::max(1u, cnt);
                    ++wc;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string mode = "tests";
    std::string out_dir = "runs/so01";
    uint32_t threads = default_num_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoul(argv[++i]);
    }

    if (mode == "tests") {
        return run_tests(threads, out_dir);
    } else if (mode == "discovery") {
        So01FrozenDecoders dec;
        run_suite("disc_16k", 16384, 16, {3001ULL, 3002ULL}, threads, out_dir, false, &dec, nullptr);
        run_suite("disc_65k", 65536, 16, {3001ULL, 3002ULL, 3003ULL, 3004ULL}, threads, out_dir, true, &dec, &dec);
    } else if (mode == "holdout") {
        // Fit frozen decoders strictly on discovery 65k (3001..3004), then evaluate on sealed fresh holdout roots!
        So01FrozenDecoders frozen_dec;
        run_suite("fit_disc_65k", 65536, 16, {3001ULL, 3002ULL, 3003ULL, 3004ULL}, threads, out_dir, false, &frozen_dec, nullptr);
        run_suite("holdout_65k",  65536, 16, {96001ULL, 96002ULL, 96003ULL, 96004ULL}, threads, out_dir, true,  nullptr, &frozen_dec);
        run_suite("holdout_256k", 262144, 64, {96101ULL, 96102ULL}, threads, out_dir, false, nullptr, &frozen_dec);
        run_suite("holdout_1m",   1048576, 64, {96201ULL}, threads, out_dir, false, nullptr, &frozen_dec);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
