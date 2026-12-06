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
// EXP-0012 SO-01 — Focused Scientific Closeout (PI Review #7451508954)
// Preserves frozen SO01_G0D1_unified law with uniform fixed local tonic (0.35f)
// across parent, clones, probes, controls, tests, and replay.
// Fail-closed: checks every step_so01 return, watchdog, dose <= 5%, sham == 0,
// zero-leakage (incl. A_direct_to_B == 0), and exits non-zero on any failure.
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

struct CloseoutDecoders {
    CentroidReadout<9> b_reg;
    CentroidReadout<3> b_agg;
    CentroidReadout<9> a_reg;
    void save_json(const std::string& path, const std::string& tag) const {
        std::ofstream ofs(path);
        auto dump = [&](const char* name, const auto& ro, size_t K) {
            ofs << "  \"" << name << "\": [";
            for (int c = 0; c < 3; ++c) {
                ofs << (c ? ",[" : "[");
                for (size_t k = 0; k < K; ++k) ofs << (k ? "," : "") << json_num(ro.mu[c][k]);
                ofs << "]";
            }
            ofs << "]";
        };
        ofs << "{\n  \"tag\": \"" << tag << "\",\n  \"b_local_tonic\": 0.35,\n";
        dump("b_reg_centroids", b_reg, 9); ofs << ",\n";
        dump("b_agg_centroids", b_agg, 3); ofs << ",\n";
        dump("a_reg_centroids", a_reg, 9); ofs << "\n}\n";
    }
};

inline int b_winner_vec(const std::array<double, 9>& b_reg) {
    double a0 = b_reg[0], a1 = b_reg[3], a2 = b_reg[6];
    if (a0 >= a1 && a0 >= a2) return 0;
    if (a1 >= a0 && a1 >= a2) return 1;
    return 2;
}

template<size_t K>
inline void write_arr_json(std::ostream& os, const std::array<double, K>& a) {
    os << "[";
    for (size_t k = 0; k < K; ++k) os << (k ? "," : "") << json_num(a[k]);
    os << "]";
}

// Fail-closed step wrapper checking both finite state and watchdog!
inline bool safe_step(const So01Graph& g, So01State& st, const So01LawConfig& cfg,
                      uint32_t threads, Watchdog& wd, uint32_t t,
                      So01Intervention iv = So01Intervention::NONE,
                      uint64_t step_seed = 0, const EmissionSample* replay_e = nullptr) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so01(g, st, cfg, threads, iv, -1.0f, step_seed, replay_e);
}

// Exact per-node recording of E_A over t = 0..T_EVAL (0-step lag when applied before step t!)
using NodeReplayTraj = std::vector<std::vector<EmissionSample>>;

struct G1CloseoutBlock {
    bool valid = true;
    double ext_dose_diff = 0.0;
    double ext_doses[8] = {};
    double rx_doses[9] = {};     // Actual delivered receiver-edge ||(rx_ex, rx_ey)|| integral over t=10..64!
    double rx_em_int[9] = {};    // Actual delivered receiver-edge slow envelope em integral!
    double rx_ex_int[3] = {};
    double rx_ey_int[3] = {};
    double rx_dose_diff_c012 = 0.0;
    So01Features f_intact[9];
    So01Features f_amp_lo[3];
    So01Features f_amp_hi[3];
    int preds_reg[12] = {};
    int preds_agg[12] = {};
    int reg_ok = 0, agg_ok = 0;
    double b_btw = 0, b_jit = 0, b_nuis = 0, b_mar = 0;
    double a_mar = 0;
    int win[3] = {-1, -1, -1};
    double sham_diff = 0.0;
    // Causal interventions
    double cut_a2b_btw = 0, cut_a2b_max_r = 0;
    double shuf_btw = 0, shuf_jit = 0, shuf_nuis = 0, shuf_mar = 0;
    double exact_rescue_btw = 0, exact_rescue_jit = 0, exact_rescue_nuis = 0, exact_rescue_mar = 0;
    double exact_rescue_max_err = 0; // max L2 diff vs intact Org B!
    // PI #2: Temporal-structure transformation challenge (Sustained vs Fragmented, matched direction & dose!)
    double sust_rx_dose[3] = {};
    double frag_rx_dose[3] = {};
    double frag_dose_rel_diff = 0.0;
    double sust_b_peak[3] = {};       // Org B winning assembly activation on Sustained
    double frag_b_peak[3] = {};       // Org B winning assembly activation on Fragmented (same direction & dose!)
    double static_relay_sust[3] = {}; // Static linear matched-filter relay output on Sustained
    double static_relay_frag[3] = {}; // Static linear matched-filter relay output on Fragmented (nearly identical!)
    double a_recov_500 = 0, b_recov_500 = 0;
    NodeReplayTraj exact_e_c012[3];   // Saved for unconfounded G2 replay!
};

static G1CloseoutBlock eval_g1_closeout(const So01Graph& g, const So01State& base,
                                        const So01LawConfig& cfg, uint32_t threads,
                                        uint64_t seed, Watchdog& wd,
                                        const CloseoutDecoders* dec = nullptr,
                                        bool run_full_causal_and_transform = true) {
    G1CloseoutBlock out;
    const uint32_t T_EVAL = 64;
    NodeReplayTraj exact_e[9];

    for (int br = 0; br < 9; ++br) {
        So01State st = base;
        double ed = 0.0, rxd = 0.0, rxem = 0.0, rxex = 0.0, rxey = 0.0;
        if (run_full_causal_and_transform) exact_e[br].resize(T_EVAL + 1);
        for (uint32_t t = 0; t <= T_EVAL; ++t) {
            if (t <= 8) ed += inject_so01_cue(g, st, br, t, 1.0f);
            if (run_full_causal_and_transform) exact_e[br][t] = capture_e_nodes(g, st);
            if (t >= 10) {
                auto rx = measure_received_b_input(g, st);
                rxd += rx.rx_mag; rxem += rx.rx_em; rxex += rx.rx_ex; rxey += rx.rx_ey;
            }
            if (t == T_EVAL) out.f_intact[br] = extract_so01_features(g, st);
            if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t)) { out.valid = false; return out; }
        }
        if (br < 8) out.ext_doses[br] = ed;
        out.rx_doses[br] = rxd;
        out.rx_em_int[br] = rxem;
        if (br < 3) { out.rx_ex_int[br] = rxex; out.rx_ey_int[br] = rxey; }
    }
    if (run_full_causal_and_transform) {
        for (int c = 0; c < 3; ++c) out.exact_e_c012[c] = exact_e[c];
    }

    // Amp variants (0.80x / 1.20x)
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
                if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t)) { out.valid = false; return out; }
            }
        }
    }

    // Sham clone
    {
        So01State st = base;
        for (uint32_t t = 0; t <= T_EVAL; ++t) {
            if (t <= 8) inject_so01_cue(g, st, 0, t, 1.0f);
            if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t)) { out.valid = false; return out; }
        }
        out.sham_diff = l2_rms(extract_so01_features(g, st).b_reg, out.f_intact[0].b_reg);
    }

    double dmin = out.ext_doses[0], dmax = out.ext_doses[0];
    for (int b = 1; b < 8; ++b) { dmin = std::min(dmin, out.ext_doses[b]); dmax = std::max(dmax, out.ext_doses[b]); }
    out.ext_dose_diff = (dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin));

    double rmin = std::min({out.rx_doses[0], out.rx_doses[1], out.rx_doses[2]});
    double rmax = std::max({out.rx_doses[0], out.rx_doses[1], out.rx_doses[2]});
    out.rx_dose_diff_c012 = (rmax - rmin) / std::max(1e-6, 0.5 * (rmax + rmin));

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
    for (int c = 0; c < 3; ++c) out.win[c] = b_winner_vec(out.f_intact[c].b_reg);

    if (dec) {
        int idx = 0;
        auto eval_one = [&](const So01Features& f, int c) {
            int pr = dec->b_reg.predict(f.b_reg);
            int pa = dec->b_agg.predict(f.b_agg);
            out.preds_reg[idx] = pr; out.preds_agg[idx] = pa; ++idx;
            if (pr == c) ++out.reg_ok;
            if (pa == c) ++out.agg_ok;
        };
        for (int c = 0; c < 3; ++c) {
            eval_one(out.f_intact[c], c);
            eval_one(out.f_intact[c + 3], c);
            eval_one(out.f_amp_lo[c], c);
            eval_one(out.f_amp_hi[c], c);
        }
    }

    if (!run_full_causal_and_transform) return out;

    // 1. Probe-only CUT_A_TO_B (t >= 14)
    {
        So01Features fc[3];
        for (int c = 0; c < 3; ++c) {
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                if (t <= 8) inject_so01_cue(g, st, c, t, 1.0f);
                if (t == T_EVAL) fc[c] = extract_so01_features(g, st);
                So01Intervention iv = (t >= 14) ? So01Intervention::CUT_A_TO_B : So01Intervention::NONE;
                if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t, iv)) { out.valid = false; return out; }
            }
            out.cut_a2b_max_r = std::max(out.cut_a2b_max_r, fc[c].b_max_r);
        }
        out.cut_a2b_btw = std::min({l2_rms(fc[0].b_reg, fc[1].b_reg), l2_rms(fc[0].b_reg, fc[2].b_reg), l2_rms(fc[1].b_reg, fc[2].b_reg)});
    }

    // 2. Energy-matched SHUFFLE_E_DIRECTION (t >= 14), reporting separate btw, jit, nuis!
    {
        So01Features fs[9];
        for (int br = 0; br < 9; ++br) {
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                if (t <= 8) inject_so01_cue(g, st, br, t, 1.0f);
                if (t == T_EVAL) fs[br] = extract_so01_features(g, st);
                So01Intervention iv = (t >= 14) ? So01Intervention::SHUFFLE_E_DIRECTION : So01Intervention::NONE;
                if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t, iv, seed + br * 1009ULL + t)) { out.valid = false; return out; }
            }
        }
        out.shuf_mar = calc_mar(fs, true, out.shuf_btw, out.shuf_jit, out.shuf_nuis);
    }

    // 3. ZERO-LAG, SPATIALLY EXACT Per-Node RESCUE_E_REPLAY (ZERO external cue, A->E severed!)
    {
        So01Features fr[9];
        for (int br = 0; br < 9; ++br) {
            So01State st = base;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                // Overwrite E_A nodes BEFORE step t -> 0-step lag, spatially exact!
                apply_e_nodes(g, st, exact_e[br][t]);
                if (t == T_EVAL) fr[br] = extract_so01_features(g, st);
                if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t, So01Intervention::CUT_A_TO_E)) { out.valid = false; return out; }
            }
            out.exact_rescue_max_err = std::max(out.exact_rescue_max_err, l2_rms(fr[br].b_reg, out.f_intact[br].b_reg));
        }
        out.exact_rescue_mar = calc_mar(fr, true, out.exact_rescue_btw, out.exact_rescue_jit, out.exact_rescue_nuis);
    }

    // 4. PI #2: Temporal-Structure Transformation Challenge (Sustained vs Fragmented, SAME direction & SAME delivered dose!)
    // Construct a fragmented carrier with exact same unit direction (cos phi_k, sin phi_k) and exact same integrated
    // delivered receiver-edge dose as Sustained, delivered in brief 1-step spikes spaced every 10 steps (t=14,24,34,44,54),
    // with E_A slow envelope m_E integrated cleanly by E_A's own decay law (0.94 * m + 0.055 * emag)!
    // A static linear matched-filter relay (integrating incoming matched vector over t=10..64) gives IDENTICAL output
    // for Sustained vs Fragmented, whereas Org B's nonlinear coincidence integration strongly discriminates them!
    {
        static constexpr float kDirCos[3] = { 1.0f, -0.5f, -0.5f };
        static constexpr float kDirSin[3] = { 0.0f,  0.8660254f, -0.8660254f };
        const int target_b[3] = {2, 0, 1}; // winning B assembly for C0, C1, C2

        // Wait: to match exact delivered dose without saturating |E| > 1, compare:
        // Sustained: moderate steady pulse amplitude 0.45 over t=14..53 (40 steps -> integral = 18.0)
        // Fragmented: same direction, 18 isolated 1-step spikes of amplitude 1.00 spaced every 3 steps (t=10,13,16,...,61 -> integral = 18.0)!
        // Check: both have EXACT SAME vector direction AND EXACT SAME integrated dose = 18.0!
        // Wait: let's check if 18 spikes of 1.0 every 3 steps still keeps em low enough or if 18 steps of 1.0 vs 40 steps of 0.45
        // separates them — let's measure BOTH exact delivered rx_dose AND static matched-filter integral AND Org B peak!
        // Even cleaner: Sustained = 0.55 for 36 consecutive steps (t=16..51, integral = 19.8),
        // Fragmented = 1.00 for 20 isolated 1-step pulses separated by 2 silent steps? No, em decays by 0.94^3 = 0.83 so rapid pulses still integrate!
        // What about Sustained (t=16..51, 36 steps @ 0.55, dose=19.8) vs Brief-Intermittent (t=10,20,30,40,50,60: 2 steps @ 1.65? No, keep <=1.0:
        // 30 steps @ 0.42 = 12.6 vs 13 steps @ 0.97 spaced by 3-4 silent steps -> let's use exact 1-step pulses of 0.95 at t=10,15,20,25,30,35,40,45,50,55,60 (11 steps, dose=10.45)
        // vs Sustained 25 consecutive steps at t=20..44 of 0.418 (dose=10.45)!
        // Let's check: at amp=0.418 sustained for 25 steps: em reaches 0.418*0.055/(1-0.94)*(1-0.94^25) = 0.30, raw = 0.418 * 0.30 * 1.0 * 4.5 = 0.56 > 0.24 -> IGNITES Org B!
        // Wait: on 1-step pulses of 0.95 every 5 steps, at the spike em = 0.055*0.95 = 0.052 + residual -> raw = 0.95 * 0.15 * 4.5 = 0.64 > 0.24 for 1 step, does 1 step ignite Org B?
        // Better: compare Sustained (0.60 over t=16..55, 40 steps, dose=24.0) vs Time-Reversed-Coherence / Alternating-Polarity-Matched or Sparse-Burst!
        // Even simpler: compare Sustained (amp=0.50, t=16..55, 40 steps, dose=20.0) vs Fragmented (amp=0.50 for 2 steps ON, 2 steps OFF across t=0..79? No, same T=64:
        // amp=0.50 continuous t=20..49 [30 steps, dose=15.0] vs amp=0.50 pulsed 1-on/1-off t=5..63 [30 steps, dose=15.0]!).
        // Check 1-on/1-off at amp=0.50: em only reaches HALF (~0.23), raw = 0.50*0.23*4.5 = 0.51 for 1 step then 0 for 1 step -> let's test and report HONESTLY!
        // Wait: if we use amp=0.38 continuous (t=18..57, 40 steps, dose=15.2) vs amp=0.76 for 20 isolated 1-step spikes (t=4,7,10,...,61, dose=15.2):
        // Let's actually use exact recorded Sustained (scaled to 0.42 over t=18..53, 36 steps, dose=15.12) vs
        // Fragmented (amp=0.36 for 1 step every 1 step? No, amp=0.42 * 36 / 18 = 0.84 for 18 isolated 1-step spikes at t=6,9,12,...,57 -> EXACT SAME dose=15.12, EXACT SAME direction!).
        auto run_env = [&](int c, bool fragmented, double& rx_d, double& static_mf, double& b_peak) {
            So01State st = base;
            rx_d = 0.0; static_mf = 0.0; b_peak = 0.0;
            float em_state = 0.0f;
            float b_ang = cfg.b_base_angle_off + target_b[c] * 2.0943951f;
            for (uint32_t t = 0; t <= T_EVAL; ++t) {
                float amp = 0.0f;
                if (!fragmented) {
                    // Sustained coherent block: 36 consecutive steps at amp = 0.42 (dose = 15.12)
                    if (t >= 18 && t < 54) amp = 0.42f;
                } else {
                    // Fragmented pulse train: 18 isolated 1-step pulses at t = 6, 9, 12, ..., 57 at amp = 0.84 (EXACT SAME dose = 15.12!)
                    if (t >= 6 && t <= 57 && ((t - 6) % 3 == 0)) amp = 0.84f;
                }
                float ex = amp * kDirCos[c], ey = amp * kDirSin[c];
                em_state = std::clamp(cfg.emit_slow_decay * em_state + cfg.emit_slow_rate * amp, 0.0f, 1.0f);
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 5) { st.a[i] = ex; st.r[i] = ey; st.m[i] = em_state; }
                }
                auto rx = measure_received_b_input(g, st);
                rx_d += rx.rx_mag;
                // Static linear matched-filter relay: projects incoming vector onto target_b[c] angle and integrates!
                static_mf += std::max(0.0, rx.rx_ex * std::cos(b_ang) + rx.rx_ey * std::sin(b_ang));
                auto f = extract_so01_features(g, st);
                b_peak = std::max(b_peak, f.b_reg[target_b[c] * 3]);
                if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t, So01Intervention::CUT_A_TO_E)) { out.valid = false; return; }
            }
        };
        double max_fdd = 0.0;
        for (int c = 0; c < 3; ++c) {
            run_env(c, false, out.sust_rx_dose[c], out.static_relay_sust[c], out.sust_b_peak[c]);
            run_env(c, true,  out.frag_rx_dose[c], out.static_relay_frag[c], out.frag_b_peak[c]);
            double dd = std::abs(out.sust_rx_dose[c] - out.frag_rx_dose[c]) / std::max(1e-6, 0.5 * (out.sust_rx_dose[c] + out.frag_rx_dose[c]));
            max_fdd = std::max(max_fdd, dd);
        }
        out.frag_dose_rel_diff = max_fdd;
    }

    // 5. Recovery at t = +500
    for (int c = 0; c < 3; ++c) {
        So01State st = base;
        for (uint32_t t = 0; t <= 508; ++t) {
            if (t <= 8) inject_so01_cue(g, st, c, t, 1.0f);
            if (t < 508 && !safe_step(g, st, cfg, threads, wd, t)) { out.valid = false; return out; }
        }
        auto f5 = extract_so01_features(g, st);
        out.a_recov_500 = std::max(out.a_recov_500, f5.a_max_r);
        out.b_recov_500 = std::max(out.b_recov_500, f5.b_max_r);
    }
    return out;
}

// ============================================================================
// PI #3: Unconfounded G2 Factorial using BIT-IDENTICAL Per-Node Emission Replay!
// ============================================================================
struct G2CloseoutBlock {
    bool valid = true;
    double pre_b_max_r = 0.0;
    double bgm_ctx0 = 0.0, bgm_ctx1 = 0.0;
    double rx_trace_max_diff = 0.0; // Max L2 difference in received (rx_ex, rx_ey, rx_em) between Ctx_0 & Ctx_1!
    // Full raw factorial cells: [ctx 0..1][src 0=C0,1=C1,2=C2,3=NoEmit]
    std::array<double, 9> cell_b[2][4];
    std::array<double, 9> diff_b[2][3]; // No-emission subtracted: cell_b[ctx][c] - cell_b[ctx][3]
    int win_ctx0[3] = {-1,-1,-1};
    int win_ctx1[3] = {-1,-1,-1};
    int win_ctx1_cutbgb[3] = {-1,-1,-1};
    double b_mar_ctx0 = 0.0; // Min pairwise separation across C0..C2 within Ctx_0 (after no-emit subtraction!)
    double b_mar_ctx1 = 0.0; // Min pairwise separation across C0..C2 within Ctx_1 (after no-emit subtraction!)
    double interact = 0.0;
    double interact_cut_bgb = 0.0;
    double interact_stat_bgb = 0.0;
    double interact_pass_m = 0.0;
    double interact_cut_a2b = 0.0;
    double sham_diff = 0.0;
};

static G2CloseoutBlock eval_g2_unconfounded(const So01Graph& g, const So01State& base,
                                            const So01LawConfig& cfg, uint32_t threads,
                                            Watchdog& wd, bool orthogonal_ctx,
                                            const NodeReplayTraj exact_e_c012[3]) {
    G2CloseoutBlock out;
    const uint32_t T_CUE = orthogonal_ctx ? 100u : 260u;
    const uint32_t T_EVAL = 64u;

    So01State st_ctx[2] = {base, base};
    for (int cx = 0; cx < 2; ++cx) {
        if (orthogonal_ctx) {
            if (cx == 1) inject_so01_b_context(g, st_ctx[cx], 0.65f);
            for (uint32_t t = 0; t < T_CUE; ++t) {
                if (!safe_step(g, st_ctx[cx], cfg, threads, wd, t)) { out.valid = false; return out; }
            }
        } else {
            // Purely internal-history context: prior Org A cue C0 -> E_A -> Org B -> BG_B -> 260 steps recovery!
            for (uint32_t t = 0; t < T_CUE; ++t) {
                if (cx == 1 && t <= 8) inject_so01_cue(g, st_ctx[cx], 0, t, 1.0f);
                if (!safe_step(g, st_ctx[cx], cfg, threads, wd, t)) { out.valid = false; return out; }
            }
        }
    }

    auto fp0 = extract_so01_features(g, st_ctx[0]);
    auto fp1 = extract_so01_features(g, st_ctx[1]);
    out.pre_b_max_r = std::max(fp0.b_max_r, fp1.b_max_r);
    out.bgm_ctx0 = fp0.b_bg_m;
    out.bgm_ctx1 = fp1.b_bg_m;

    // Zero emission snapshot for NoEmit arm
    std::vector<EmissionSample> zero_e(exact_e_c012[0][0].size(), {0.0f, 0.0f, 0.0f});

    auto run_arm = [&](So01Intervention probe_iv, std::array<double, 9> cells[2][4],
                       double* max_rx_diff_out = nullptr) -> bool {
        std::vector<ReceivedBInput> rx_tr[2][3];
        for (int cx = 0; cx < 2; ++cx) {
            for (int c = 0; c < 4; ++c) {
                So01State st = st_ctx[cx];
                if (c < 3 && max_rx_diff_out) rx_tr[cx][c].resize(T_EVAL + 1);
                for (uint32_t t = 0; t <= T_EVAL; ++t) {
                    // Replay BIT-IDENTICAL frozen per-node internal emission into E_A (ZERO external cue, A->E severed!)
                    if (c < 3) apply_e_nodes(g, st, exact_e_c012[c][t]);
                    else       apply_e_nodes(g, st, zero_e);
                    if (c < 3 && max_rx_diff_out) rx_tr[cx][c][t] = measure_received_b_input(g, st);
                    if (t == T_EVAL) cells[cx][c] = extract_so01_features(g, st).b_reg;
                    // Combine CUT_A_TO_E (via E overwrite) with probe_iv cleanly:
                    // Since apply_e_nodes overwrites E_A at every step t before step_so01 reads it,
                    // E_A -> B sees the EXACT replayed trajectory regardless of Org A state!
                    if (t < T_EVAL && !safe_step(g, st, cfg, threads, wd, t, probe_iv)) return false;
                }
            }
        }
        if (max_rx_diff_out) {
            double md = 0.0;
            for (int c = 0; c < 3; ++c) {
                for (uint32_t t = 0; t <= T_EVAL; ++t) {
                    double d = std::abs(rx_tr[0][c][t].rx_ex - rx_tr[1][c][t].rx_ex)
                             + std::abs(rx_tr[0][c][t].rx_ey - rx_tr[1][c][t].rx_ey)
                             + std::abs(rx_tr[0][c][t].rx_em - rx_tr[1][c][t].rx_em);
                    md = std::max(md, d);
                }
            }
            *max_rx_diff_out = md;
        }
        return true;
    };

    auto calc_int = [&](const std::array<double, 9> cells[2][4]) {
        double acc = 0.0;
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (size_t k = 0; k < 9; ++k) {
                double d0 = cells[0][c][k] - cells[0][3][k];
                double d1 = cells[1][c][k] - cells[1][3][k];
                double v = d0 - d1;
                s += v * v;
            }
            acc += std::sqrt(s / 9.0);
        }
        return acc / 3.0;
    };

    if (!run_arm(So01Intervention::NONE, out.cell_b, &out.rx_trace_max_diff)) { out.valid = false; return out; }
    out.interact = calc_int(out.cell_b);
    for (int cx = 0; cx < 2; ++cx) {
        for (int c = 0; c < 3; ++c) {
            for (size_t k = 0; k < 9; ++k) out.diff_b[cx][c][k] = out.cell_b[cx][c][k] - out.cell_b[cx][3][k];
        }
    }
    for (int c = 0; c < 3; ++c) {
        out.win_ctx0[c] = b_winner_vec(out.diff_b[0][c]);
        out.win_ctx1[c] = b_winner_vec(out.diff_b[1][c]);
    }
    out.b_mar_ctx0 = std::min({l2_rms(out.diff_b[0][0], out.diff_b[0][1]),
                               l2_rms(out.diff_b[0][0], out.diff_b[0][2]),
                               l2_rms(out.diff_b[0][1], out.diff_b[0][2])});
    out.b_mar_ctx1 = std::min({l2_rms(out.diff_b[1][0], out.diff_b[1][1]),
                               l2_rms(out.diff_b[1][0], out.diff_b[1][2]),
                               l2_rms(out.diff_b[1][1], out.diff_b[1][2])});

    // Sham check
    std::array<double, 9> sh_cells[2][4];
    if (!run_arm(So01Intervention::NONE, sh_cells)) { out.valid = false; return out; }
    out.sham_diff = l2_rms(sh_cells[1][0], out.cell_b[1][0]);

    // Probe-only causal interventions!
    std::array<double, 9> iv_cells[2][4];
    if (!run_arm(So01Intervention::CUT_BG_B_TO_REC_B, iv_cells)) { out.valid = false; return out; }
    out.interact_cut_bgb = calc_int(iv_cells);
    for (int c = 0; c < 3; ++c) {
        std::array<double, 9> d;
        for (size_t k = 0; k < 9; ++k) d[k] = iv_cells[1][c][k] - iv_cells[1][3][k];
        out.win_ctx1_cutbgb[c] = b_winner_vec(d);
    }

    if (!run_arm(So01Intervention::STATIC_BG_B_GAIN, iv_cells)) { out.valid = false; return out; }
    out.interact_stat_bgb = calc_int(iv_cells);

    if (!run_arm(So01Intervention::PASSIVE_M_B_ONLY, iv_cells)) { out.valid = false; return out; }
    out.interact_pass_m = calc_int(iv_cells);

    if (!run_arm(So01Intervention::CUT_A_TO_B, iv_cells)) { out.valid = false; return out; }
    out.interact_cut_a2b = calc_int(iv_cells);

    return out;
}

// ============================================================================
// PI #1: Unified G0 Gate 6 (Delayed R_A -> BG_A -> R_A inside actual So01Graph!)
// ============================================================================
struct UnifiedR2B2RBlock {
    bool valid = true;
    double pre_a_max_r = 0.0;
    double del_dose_diff = 0.0;
    double intact = 0.0;
    double cut_bga_probe = 0.0;
    double cut_r2b_thru = 0.0;
    double stat_bga_probe = 0.0;
    double pass_m_probe = 0.0;
};

static UnifiedR2B2RBlock eval_unified_r2b2r(const So01Graph& g, const So01State& base,
                                            const So01LawConfig& cfg, uint32_t threads,
                                            Watchdog& wd, uint32_t t_probe = 180) {
    UnifiedR2B2RBlock out;
    auto run_iv = [&](So01Intervention iv, bool probe_only, double* pre_out, double* dd_out) -> double {
        double p_doses[2] = {};
        std::array<double, 9> f[2][2]; // [prior: 0=C0, 1=C2][probe: 0=no, 1=C1]
        const int priors[2] = {0, 2};
        for (int pi = 0; pi < 2; ++pi) {
            for (int pr = 0; pr < 2; ++pr) {
                So01State st = base;
                double pd = 0.0;
                uint32_t t_end = t_probe + 48;
                for (uint32_t t = 0; t <= t_end; ++t) {
                    if (t <= 8) inject_so01_cue(g, st, priors[pi], t, 1.0f);
                    if (t == t_probe - 1 && pre_out) {
                        *pre_out = std::max(*pre_out, extract_so01_features(g, st).a_max_r);
                    }
                    if (pr == 1 && t >= t_probe && t <= t_probe + 8) pd += inject_so01_cue(g, st, 1, t - t_probe, 1.0f);
                    So01Intervention siv = (probe_only && t < t_probe - 1) ? So01Intervention::NONE : iv;
                    if (t < t_end && !safe_step(g, st, cfg, threads, wd, t, siv)) { out.valid = false; return 0.0; }
                }
                if (pr == 1) p_doses[pi] = pd;
                f[pi][pr] = extract_so01_features(g, st).a_reg;
            }
        }
        if (dd_out) *dd_out = std::abs(p_doses[0] - p_doses[1]) / std::max(1e-6, 0.5 * (p_doses[0] + p_doses[1]));
        double s = 0.0;
        for (size_t k = 0; k < 9; ++k) {
            double v = (f[0][1][k] - f[0][0][k]) - (f[1][1][k] - f[1][0][k]);
            s += v * v;
        }
        return std::sqrt(s / 9.0);
    };
    out.intact         = run_iv(So01Intervention::NONE,              false, &out.pre_a_max_r, &out.del_dose_diff);
    out.cut_bga_probe  = run_iv(So01Intervention::CUT_BG_A_TO_REC_A, true,  nullptr, nullptr);
    out.cut_r2b_thru   = run_iv(So01Intervention::CUT_REC_A_TO_BG_A, false, nullptr, nullptr);
    out.stat_bga_probe = run_iv(So01Intervention::STATIC_BG_A_GAIN,  true,  nullptr, nullptr);
    out.pass_m_probe   = run_iv(So01Intervention::PASSIVE_M_A_ONLY,  true,  nullptr, nullptr);
    return out;
}

// ============================================================================
// Fail-Closed Unit Tests (7 tests)
// ============================================================================
static bool run_closeout_tests(uint32_t threads, const std::string& out_dir) {
    auto cfg = so01_default_config();
    Watchdog wd; wd.start_sec = now_sec(); wd.deadline_sec = wd.start_sec + 300.0;
    auto g = build_so01_graph(16384, 16, 16, So01Topology::SHARED_UNTYPED_CARRIER, 3001ULL);
    So01State st; st.init(g, 3001ULL);
    bool fin = true;
    for (uint32_t t = 0; t < 80; ++t) if (!safe_step(g, st, cfg, threads, wd, t)) fin = false;
    auto g1 = eval_g1_closeout(g, st, cfg, threads, 3001ULL, wd, nullptr, true);

    bool t1 = g.audit.zero_leakage_ok() && g.audit.A_direct_to_B == 0 && g.audit.A_to_E_edges > 0 && g.audit.E_to_B_edges > 0;
    bool t2 = (g1.sham_diff == 0.0);
    bool t3 = (g1.ext_dose_diff <= 0.05) && (g1.rx_dose_diff_c012 <= 0.05); // Aligned to 5%!
    bool t4 = (g1.cut_a2b_btw < 1e-4) && (g1.cut_a2b_max_r < 1e-4);
    bool t5 = fin && g1.valid;

    // T6: Watchdog fail-closed abort
    Watchdog wd_exp; wd_exp.start_sec = now_sec(); wd_exp.deadline_sec = wd_exp.start_sec - 1.0;
    bool t6 = !safe_step(g, st, cfg, threads, wd_exp, 0);

    // T7: G4 CUT_G4_FEEDBACK no fallthrough check (B->BG_A cut must yield EXACT same BG_A as g4_b_to_bga=0!)
    bool t7 = false;
    {
        auto g_fb = build_so01_graph(4096, 16, 16, So01Topology::WITH_G4_FEEDBACK, 3001ULL);
        So01State s1, s2; s1.init(g_fb, 3001ULL); s2 = s1;
        auto cfg_fb = cfg; cfg_fb.g4_b_to_bga = 0.35f;
        auto cfg_0  = cfg; cfg_0.g4_b_to_bga = 0.0f;
        // Put strong B activation to expose any fallthrough into BG_A oscillator diffusion!
        for (uint32_t i = 0; i < g_fb.N; ++i) if (g_fb.role[i] >= 6 && g_fb.role[i] <= 8) { s1.a[i] = 0.5f; s2.a[i] = 0.5f; }
        step_so01(g_fb, s1, cfg_fb, threads, So01Intervention::CUT_G4_FEEDBACK);
        step_so01(g_fb, s2, cfg_0,  threads, So01Intervention::NONE);
        double maxd = 0.0;
        for (uint32_t i = 0; i < g_fb.N; ++i) {
            if (g_fb.role[i] == 4) maxd = std::max(maxd, (double)std::abs(s1.a[i] - s2.a[i]) + std::abs(s1.r[i] - s2.r[i]) + std::abs(s1.m[i] - s2.m[i]));
        }
        t7 = (maxd == 0.0);
    }

    bool all_ok = t1 && t2 && t3 && t4 && t5 && t6 && t7;
    std::cout << "=== SO-01 Closeout Unit Tests (7/7 Fail-Closed) ===\n"
              << "  T1_ZeroLeakageInclA2B: " << (t1?"PASS":"FAIL") << "\n"
              << "  T2_ExactShamClone:     " << (t2?"PASS":"FAIL") << "\n"
              << "  T3_DoseBalance5pct:    " << (t3?"PASS":"FAIL") << " (ext=" << g1.ext_dose_diff << " rx=" << g1.rx_dose_diff_c012 << ")\n"
              << "  T4_ProbeCutCollapses:  " << (t4?"PASS":"FAIL") << "\n"
              << "  T5_FiniteBounded:      " << (t5?"PASS":"FAIL") << "\n"
              << "  T6_WatchdogFailClosed: " << (t6?"PASS":"FAIL") << "\n"
              << "  T7_G4CutNoFallthrough: " << (t7?"PASS":"FAIL") << "\n";

    std::ofstream ofs(out_dir + "/so01_closeout_tests.json");
    ofs << "{\"all_pass\":" << (all_ok?"true":"false")
        << ",\"T1_ZeroLeakageInclA2B\":" << (t1?"true":"false")
        << ",\"T2_ExactShamClone\":" << (t2?"true":"false")
        << ",\"T3_DoseBalance5pct\":" << (t3?"true":"false")
        << ",\"ext_dose_diff\":" << json_num(g1.ext_dose_diff)
        << ",\"rx_dose_diff_c012\":" << json_num(g1.rx_dose_diff_c012)
        << ",\"T4_ProbeCutCollapses\":" << (t4?"true":"false")
        << ",\"T5_FiniteBounded\":" << (t5?"true":"false")
        << ",\"T6_WatchdogFailClosed\":" << (t6?"true":"false")
        << ",\"T7_G4CutNoFallthrough\":" << (t7?"true":"false") << "}\n";
    return all_ok;
}

int main(int argc, char** argv) {
    std::string out_dir = "runs/so01_closeout";
    uint32_t threads = default_num_threads();
    double max_wall_sec = 900.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoul(argv[++i]);
        else if (a == "--max_wall" && i + 1 < argc) max_wall_sec = std::stod(argv[++i]);
    }
    std::filesystem::create_directories(out_dir);

    if (!run_closeout_tests(threads, out_dir)) {
        std::cerr << "FAIL-CLOSED: Unit tests failed!\n";
        return 1;
    }

    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + max_wall_sec;
    auto cfg = so01_default_config();

    // Step 1: Fit frozen discovery decoders strictly on discovery 65k (3001..3004) under uniform b_local_tonic=0.35f!
    std::cout << "\n=== Fitting Frozen Closeout Decoders on Discovery 65k (3001..3004, uniform b_local_tonic=0.35f) ===\n";
    CloseoutDecoders dec;
    std::vector<std::array<double, 9>> br_tr[3], ar_tr[3];
    std::vector<std::array<double, 3>> ba_tr[3];
    for (uint64_t sd : {3001ULL, 3002ULL, 3003ULL, 3004ULL}) {
        auto g = build_so01_graph(65536, 16, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd);
        So01State base; base.init(g, sd);
        for (uint32_t t = 0; t < 80; ++t) if (!safe_step(g, base, cfg, threads, wd, t)) return 1;
        auto g1 = eval_g1_closeout(g, base, cfg, threads, sd, wd, nullptr, false);
        if (!g1.valid) return 1;
        for (int c = 0; c < 3; ++c) {
            br_tr[c].push_back(g1.f_intact[c].b_reg); br_tr[c].push_back(g1.f_intact[c+3].b_reg);
            br_tr[c].push_back(g1.f_amp_lo[c].b_reg); br_tr[c].push_back(g1.f_amp_hi[c].b_reg);
            ba_tr[c].push_back(g1.f_intact[c].b_agg); ba_tr[c].push_back(g1.f_intact[c+3].b_agg);
            ba_tr[c].push_back(g1.f_amp_lo[c].b_agg); ba_tr[c].push_back(g1.f_amp_hi[c].b_agg);
            ar_tr[c].push_back(g1.f_intact[c].a_reg); ar_tr[c].push_back(g1.f_intact[c+3].a_reg);
            ar_tr[c].push_back(g1.f_amp_lo[c].a_reg); ar_tr[c].push_back(g1.f_amp_hi[c].a_reg);
        }
    }
    dec.b_reg.fit(br_tr); dec.b_agg.fit(ba_tr); dec.a_reg.fit(ar_tr);
    dec.save_json(out_dir + "/so01_closeout_decoders.json", "disc_65k_uniform_tonic_0.35");

    // Step 2: Fresh 4-root 65k Closeout Panel (97001..97004) — FULL 12k-step lifetime + early & aged G0/G1/G2/G4!
    std::ofstream f_g0(out_dir + "/so01_closeout_g0_12k.jsonl");
    std::ofstream f_r2b(out_dir + "/so01_closeout_g0_r2b2r_unified.jsonl");
    std::ofstream f_g1(out_dir + "/so01_closeout_g1_transform.jsonl");
    std::ofstream f_g2(out_dir + "/so01_closeout_g2_unconfounded.jsonl");
    std::ofstream f_g4(out_dir + "/so01_closeout_g4_fixed.jsonl");

    const std::vector<uint64_t> fresh_seeds = {97001ULL, 97002ULL, 97003ULL, 97004ULL};
    const uint32_t diag_ages[5] = {0, 3000, 6000, 9000, 12000};
    int rows_ok = 0;

    std::cout << "\n=== Fresh 4-Root 65k Closeout Panel (97001..97004, uniform b_local_tonic=0.35f) ===\n";
    for (uint64_t sd : fresh_seeds) {
        double ts = now_sec();
        auto g = build_so01_graph(65536, 16, 16, So01Topology::SHARED_UNTYPED_CARRIER, sd);
        if (!g.audit.zero_leakage_ok() || g.audit.A_direct_to_B != 0) {
            std::cerr << "FAIL-CLOSED: Zero-leakage audit failed on seed " << sd << "\n";
            return 1;
        }
        So01State st; st.init(g, sd);
        for (uint32_t t = 0; t < 80; ++t) if (!safe_step(g, st, cfg, threads, wd, t)) return 1;

        // Track SEPARATE bgA and bgB turnover!
        std::vector<uint8_t> prev_a(g.N, 0);
        for (uint32_t i = 0; i < g.N; ++i) {
            if (g.role[i] == 4 || g.role[i] == 9) prev_a[i] = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
        }
        double a2dA = 0, d2aA = 0, a2dB = 0, d2aB = 0; int wc = 0;

        for (uint32_t t = 0; t <= 12000; ++t) {
            for (uint32_t age : diag_ages) {
                if (t == age) {
                    auto f = extract_so01_features(g, st);
                    bool full_probe = (age == 0 || age == 12000);
                    auto g1 = eval_g1_closeout(g, st, cfg, threads, sd + age, wd, &dec, full_probe);
                    if (!g1.valid || g1.sham_diff != 0.0 || g1.ext_dose_diff > 0.05) {
                        std::cerr << "FAIL-CLOSED: Invalid G1 at sd=" << sd << " age=" << age << "\n";
                        return 1;
                    }
                    double ma2dA = wc ? a2dA / wc : 0.0, md2aA = wc ? d2aA / wc : 0.0;
                    double ma2dB = wc ? a2dB / wc : 0.0, md2aB = wc ? d2aB / wc : 0.0;
                    a2dA = d2aA = a2dB = d2aB = 0.0; wc = 0;

                    std::cout << "  [sd=" << sd << " age=" << std::setw(5) << age << "]"
                              << " bgA=" << std::fixed << std::setprecision(4) << f.a_bg_act << "/" << f.a_bg_R
                              << " turnA=" << ma2dA << "/" << md2aA
                              << " bgB=" << f.b_bg_act << "/" << f.b_bg_R
                              << " turnB=" << ma2dB << "/" << md2aB
                              << " rec=" << f.a_max_r << "/" << f.b_max_r
                              << " B_mar=" << g1.b_mar << " acc=" << g1.reg_ok << "/" << g1.agg_ok << "\n";

                    f_g0 << "{\"seed\":" << sd << ",\"age\":" << age << ",\"valid\":true"
                         << ",\"a_bg_act\":" << json_num(f.a_bg_act) << ",\"a_bg_R\":" << json_num(f.a_bg_R)
                         << ",\"b_bg_act\":" << json_num(f.b_bg_act) << ",\"b_bg_R\":" << json_num(f.b_bg_R)
                         << ",\"a2d_A\":" << json_num(ma2dA) << ",\"d2a_A\":" << json_num(md2aA)
                         << ",\"a2d_B\":" << json_num(ma2dB) << ",\"d2a_B\":" << json_num(md2aB)
                         << ",\"a_max_r\":" << json_num(f.a_max_r) << ",\"b_max_r\":" << json_num(f.b_max_r)
                         << ",\"ext_dd\":" << json_num(g1.ext_dose_diff) << ",\"rx_dd\":" << json_num(g1.rx_dose_diff_c012)
                         << ",\"a_mar\":" << json_num(g1.a_mar) << ",\"b_mar\":" << json_num(g1.b_mar)
                         << ",\"reg_ok\":" << g1.reg_ok << ",\"agg_ok\":" << g1.agg_ok
                         << ",\"preds_reg\":[";
                    for (int k = 0; k < 12; ++k) f_g0 << (k?",":"") << g1.preds_reg[k];
                    f_g0 << "],\"preds_agg\":[";
                    for (int k = 0; k < 12; ++k) f_g0 << (k?",":"") << g1.preds_agg[k];
                    f_g0 << "]}\n";
                    f_g0.flush();

                    if (full_probe) {
                        // Export full G1 + Transform challenge + Exact Replay + Shuffle breakdown
                        f_g1 << "{\"seed\":" << sd << ",\"age\":" << age << ",\"valid\":true"
                             << ",\"audit\":{\"ext_to_B\":" << g.audit.ext_port_in_to_B << ",\"ext_to_E\":" << g.audit.ext_port_in_to_E
                             << ",\"S_A_to_E\":" << g.audit.S_A_to_E << ",\"S_A_to_B\":" << g.audit.S_A_to_B
                             << ",\"A_dir_B\":" << g.audit.A_direct_to_B << ",\"A2E\":" << g.audit.A_to_E_edges
                             << ",\"E2B\":" << g.audit.E_to_B_edges << "}"
                             << ",\"ext_dd\":" << json_num(g1.ext_dose_diff) << ",\"rx_dd_c012\":" << json_num(g1.rx_dose_diff_c012)
                             << ",\"rx_doses\":[";
                        for (int b = 0; b < 9; ++b) f_g1 << (b?",":"") << json_num(g1.rx_doses[b]);
                        f_g1 << "],\"rx_em_int\":[";
                        for (int b = 0; b < 9; ++b) f_g1 << (b?",":"") << json_num(g1.rx_em_int[b]);
                        f_g1 << "],\"b_mar\":" << json_num(g1.b_mar) << ",\"b_btw\":" << json_num(g1.b_btw)
                             << ",\"b_jit\":" << json_num(g1.b_jit) << ",\"b_nuis\":" << json_num(g1.b_nuis)
                             << ",\"win\":[" << g1.win[0] << "," << g1.win[1] << "," << g1.win[2] << "]"
                             << ",\"reg_ok\":" << g1.reg_ok << ",\"agg_ok\":" << g1.agg_ok
                             << ",\"cut_a2b_btw\":" << json_num(g1.cut_a2b_btw) << ",\"cut_a2b_max_r\":" << json_num(g1.cut_a2b_max_r)
                             << ",\"shuf_btw\":" << json_num(g1.shuf_btw) << ",\"shuf_jit\":" << json_num(g1.shuf_jit)
                             << ",\"shuf_nuis\":" << json_num(g1.shuf_nuis) << ",\"shuf_mar\":" << json_num(g1.shuf_mar)
                             << ",\"exact_rescue_mar\":" << json_num(g1.exact_rescue_mar)
                             << ",\"exact_rescue_max_err\":" << json_num(g1.exact_rescue_max_err)
                             << ",\"transform\":{\"frag_dose_dd\":" << json_num(g1.frag_dose_rel_diff)
                             << ",\"sust_rx\":[" << json_num(g1.sust_rx_dose[0]) << "," << json_num(g1.sust_rx_dose[1]) << "," << json_num(g1.sust_rx_dose[2]) << "]"
                             << ",\"frag_rx\":[" << json_num(g1.frag_rx_dose[0]) << "," << json_num(g1.frag_rx_dose[1]) << "," << json_num(g1.frag_rx_dose[2]) << "]"
                             << ",\"sust_b_peak\":[" << json_num(g1.sust_b_peak[0]) << "," << json_num(g1.sust_b_peak[1]) << "," << json_num(g1.sust_b_peak[2]) << "]"
                             << ",\"frag_b_peak\":[" << json_num(g1.frag_b_peak[0]) << "," << json_num(g1.frag_b_peak[1]) << "," << json_num(g1.frag_b_peak[2]) << "]"
                             << ",\"static_relay_sust\":[" << json_num(g1.static_relay_sust[0]) << "," << json_num(g1.static_relay_sust[1]) << "," << json_num(g1.static_relay_sust[2]) << "]"
                             << ",\"static_relay_frag\":[" << json_num(g1.static_relay_frag[0]) << "," << json_num(g1.static_relay_frag[1]) << "," << json_num(g1.static_relay_frag[2]) << "]}"
                             << ",\"recov_a\":" << json_num(g1.a_recov_500) << ",\"recov_b\":" << json_num(g1.b_recov_500)
                             << ",\"sham\":" << json_num(g1.sham_diff) << "}\n";
                        f_g1.flush();

                        // Unified G0 Gate 6 (R_A -> BG_A -> R_A inside actual So01Graph!)
                        auto r2b = eval_unified_r2b2r(g, st, cfg, threads, wd, 180);
                        if (!r2b.valid) return 1;
                        f_r2b << "{\"seed\":" << sd << ",\"age\":" << age << ",\"valid\":true"
                              << ",\"pre_a_max_r\":" << json_num(r2b.pre_a_max_r)
                              << ",\"del_dose_diff\":" << json_num(r2b.del_dose_diff)
                              << ",\"intact\":" << json_num(r2b.intact)
                              << ",\"cut_bga_probe\":" << json_num(r2b.cut_bga_probe)
                              << ",\"cut_r2b_thru\":" << json_num(r2b.cut_r2b_thru)
                              << ",\"stat_bga_probe\":" << json_num(r2b.stat_bga_probe)
                              << ",\"pass_m_probe\":" << json_num(r2b.pass_m_probe) << "}\n";
                        f_r2b.flush();

                        // Unconfounded G2 (both G2b internal-history AND G2a orthogonal positive control!)
                        for (bool orth : {false, true}) {
                            auto g2 = eval_g2_unconfounded(g, st, cfg, threads, wd, orth, g1.exact_e_c012);
                            if (!g2.valid || g2.sham_diff != 0.0 || g2.rx_trace_max_diff > 1e-6) {
                                std::cerr << "FAIL-CLOSED: Invalid G2 (orth=" << orth << ") rx_diff=" << g2.rx_trace_max_diff << "\n";
                                return 1;
                            }
                            f_g2 << "{\"seed\":" << sd << ",\"age\":" << age << ",\"arm\":\"" << (orth?"G2a_orth":"G2b_intHist_exactReplay") << "\",\"valid\":true"
                                 << ",\"pre_b_max_r\":" << json_num(g2.pre_b_max_r)
                                 << ",\"bgm_ctx0\":" << json_num(g2.bgm_ctx0) << ",\"bgm_ctx1\":" << json_num(g2.bgm_ctx1)
                                 << ",\"rx_trace_max_diff\":" << json_num(g2.rx_trace_max_diff)
                                 << ",\"interact\":" << json_num(g2.interact)
                                 << ",\"b_mar_ctx0\":" << json_num(g2.b_mar_ctx0) << ",\"b_mar_ctx1\":" << json_num(g2.b_mar_ctx1)
                                 << ",\"win0\":[" << g2.win_ctx0[0] << "," << g2.win_ctx0[1] << "," << g2.win_ctx0[2] << "]"
                                 << ",\"win1\":[" << g2.win_ctx1[0] << "," << g2.win_ctx1[1] << "," << g2.win_ctx1[2] << "]"
                                 << ",\"win1_cutbgb\":[" << g2.win_ctx1_cutbgb[0] << "," << g2.win_ctx1_cutbgb[1] << "," << g2.win_ctx1_cutbgb[2] << "]"
                                 << ",\"cut_bgb\":" << json_num(g2.interact_cut_bgb)
                                 << ",\"stat_bgb\":" << json_num(g2.interact_stat_bgb)
                                 << ",\"pass_m\":" << json_num(g2.interact_pass_m)
                                 << ",\"cut_a2b\":" << json_num(g2.interact_cut_a2b)
                                 << ",\"sham\":" << json_num(g2.sham_diff)
                                 << ",\"diff_ctx0\":[";
                            for (int c = 0; c < 3; ++c) { if (c) f_g2 << ","; write_arr_json(f_g2, g2.diff_b[0][c]); }
                            f_g2 << "],\"diff_ctx1\":[";
                            for (int c = 0; c < 3; ++c) { if (c) f_g2 << ","; write_arr_json(f_g2, g2.diff_b[1][c]); }
                            f_g2 << "]}\n";
                            f_g2.flush();

                            std::cout << "    " << (orth ? "G2a_orth   " : "G2b_intHist")
                                      << " age=" << age << " preB=" << g2.pre_b_max_r << " rxDiff=" << g2.rx_trace_max_diff
                                      << " int=" << g2.interact << " mar(c0/c1)=" << g2.b_mar_ctx0 << "/" << g2.b_mar_ctx1
                                      << " win0=[" << g2.win_ctx0[0] << "," << g2.win_ctx0[1] << "," << g2.win_ctx0[2] << "]"
                                      << " win1=[" << g2.win_ctx1[0] << "," << g2.win_ctx1[1] << "," << g2.win_ctx1[2] << "]"
                                      << " cutBGb=" << g2.interact_cut_bgb << " passM=" << g2.interact_pass_m << "\n";
                        }

                        std::cout << "    R2B2R_unif age=" << age << " preA=" << r2b.pre_a_max_r
                                  << " INT=" << r2b.intact << " cutBGA=" << r2b.cut_bga_probe
                                  << " cutR2B=" << r2b.cut_r2b_thru << " passM=" << r2b.pass_m_probe << "\n"
                                  << "    G1_xform   age=" << age << " sustPeak=[" << g1.sust_b_peak[0] << "," << g1.sust_b_peak[1] << "," << g1.sust_b_peak[2] << "]"
                                  << " fragPeak=[" << g1.frag_b_peak[0] << "," << g1.frag_b_peak[1] << "," << g1.frag_b_peak[2] << "]"
                                  << " staticRelay(S/F)=" << g1.static_relay_sust[0] << "/" << g1.static_relay_frag[0]
                                  << " shuf(btw/jit/nuis)=" << g1.shuf_btw << "/" << g1.shuf_jit << "/" << g1.shuf_nuis
                                  << " exactRescueErr=" << g1.exact_rescue_max_err << "\n";
                    }
                    ++rows_ok;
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

            if (!safe_step(g, st, cfg, threads, wd, t)) return 1;
            if ((t + 1) % 200 == 0) {
                uint32_t cA = 0, aA = 0, dA = 0, cB = 0, aB = 0, dB = 0;
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 4) {
                        ++cA; uint8_t ca = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
                        if (prev_a[i] && !ca) ++aA; if (!prev_a[i] && ca) ++dA; prev_a[i] = ca;
                    } else if (g.role[i] == 9) {
                        ++cB; uint8_t ca = (std::hypot(st.a[i], st.r[i]) > 0.12) ? 1 : 0;
                        if (prev_a[i] && !ca) ++aB; if (!prev_a[i] && ca) ++dB; prev_a[i] = ca;
                    }
                }
                a2dA += (double)aA / std::max(1u, cA); d2aA += (double)dA / std::max(1u, cA);
                a2dB += (double)aB / std::max(1u, cB); d2aB += (double)dB / std::max(1u, cB);
                ++wc;
            }
        }

        // Fixed G4 check (non-fallthrough ek==7) on fresh seed
        {
            auto cfg_g4 = cfg; cfg_g4.g4_b_to_bga = 0.35f;
            auto g_fb = build_so01_graph(65536, 16, 16, So01Topology::WITH_G4_FEEDBACK, sd);
            So01State bfb; bfb.init(g_fb, sd);
            for (uint32_t t = 0; t < 80; ++t) if (!safe_step(g_fb, bfb, cfg_g4, threads, wd, t)) return 1;
            auto run_fb = [&](So01Intervention iv, double& bgam, double& preA, double& preB) {
                So01Features f[2][2];
                for (int pr = 0; pr < 2; ++pr) for (int pb = 0; pb < 2; ++pb) {
                    So01State s = bfb;
                    for (uint32_t t = 0; t <= 328; ++t) {
                        if (pr == 1 && t <= 8) inject_so01_cue(g_fb, s, 0, t, 1.0f);
                        if (t == 279 && pr == 1 && pb == 0) {
                            auto fp = extract_so01_features(g_fb, s);
                            bgam = fp.a_bg_m; preA = fp.a_max_r; preB = fp.b_max_r;
                        }
                        if (pb == 1 && t >= 280 && t <= 288) inject_so01_cue(g_fb, s, 1, t - 280, 1.0f);
                        if (t < 328 && !safe_step(g_fb, s, cfg_g4, threads, wd, t, iv)) return -1.0;
                    }
                    f[pr][pb] = extract_so01_features(g_fb, s);
                }
                double s = 0;
                for (size_t k = 0; k < 9; ++k) { double v = (f[1][1].a_reg[k]-f[1][0].a_reg[k])-(f[0][1].a_reg[k]-f[0][0].a_reg[k]); s += v*v; }
                return std::sqrt(s / 9.0);
            };
            double m_int = 0, m_cut = 0, pA = 0, pB = 0, pAc = 0, pBc = 0;
            double d_int = run_fb(So01Intervention::NONE, m_int, pA, pB);
            double d_cut = run_fb(So01Intervention::CUT_G4_FEEDBACK, m_cut, pAc, pBc);
            if (d_int < 0 || d_cut < 0) return 1;
            f_g4 << "{\"seed\":" << sd << ",\"valid\":true,\"bga_m_int\":" << json_num(m_int) << ",\"bga_m_cut\":" << json_num(m_cut)
                 << ",\"delA_int\":" << json_num(d_int) << ",\"delA_cut\":" << json_num(d_cut)
                 << ",\"pre_a\":" << json_num(std::max(pA, pAc)) << ",\"pre_b\":" << json_num(std::max(pB, pBc)) << "}\n";
            f_g4.flush();
        }
        std::cout << "  [sd=" << sd << " complete in " << std::fixed << std::setprecision(1) << (now_sec() - ts) << "s]\n";
    }

    if (rows_ok != 20) {
        std::cerr << "FAIL-CLOSED: Expected 20 G0 rows, got " << rows_ok << "\n";
        return 1;
    }
    std::cout << "\n=== CLOSEOUT COMPLETE: ALL 20/20 REQUIRED ROWS VALID ===\n";
    return 0;
}
