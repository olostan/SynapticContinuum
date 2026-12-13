// ============================================================================
// EXP-0012 SO-13 Wave 3 Stage B: Learning the Shape of Thought
// ============================================================================
// Unsupervised, Nonlinguistic Dynamical Trajectory Inheritance (I11 / I28):
//   - Extracts ZERO tokens, ZERO words, ZERO Transformer weights, ZERO labels.
//   - Uses ONLY architecture-independent 6D geometric trajectory invariants
//     measured from real frozen LLMs (Qwen3-0.6B, Qwen3-4B, SmolLM2-1.7B):
//       (step_speed, turn_cos, lag1_cos, lag4_cos, lag12_cos, eff_dim_norm)
//   - During an unlabeled developmental education phase (T_edu = 1,200 ticks,
//     disjoint abstract sensory stream, h_phys = 0), the native SC13Organism
//     uses local 3-factor eligibility reinforcement (e-prop / innate taming)
//     to discover a native dynamical operating point (g_dd, g_ds, adapt_d,
//     fac_rebound, tau_fac + local W_dd/W_ds) whose spontaneous R_deep
//     trajectories match the target geometric shape.
//   - Teacher & geometric critic are then COMPLETELY WITHDRAWN.
//   - All 4 arms live an uninterrupted continuing lifetime (T = 4,000 ticks)
//     in a brand-new unseen MicrocosmWorld (zero shared vectors!):
//       1. LLM_ORDERED_SHAPE  (target from real LLM COHERENT_REASONING)
//       2. LLM_SHUFFLED_TIME  (target from exact same LLM states, shuffled!)
//       3. RUMINATION_SHAPE   (target from real LLM RUMINATION_LOOP)
//       4. NATIVE_SCRATCH     (same T_edu ticks, zero geometric critic)
// ============================================================================

#include "sc13_w2_organism.hpp"
#include "sc13_w2_baselines.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc13;

namespace {

// 6D architecture-independent trajectory invariants
struct TrajGeom {
    float step_speed = 0.0f;
    float turn_cos = 0.0f;
    float lag1_cos = 0.0f;
    float lag4_cos = 0.0f;
    float lag12_cos = 0.0f;
    float eff_dim_norm = 0.0f;
};

// Target distribution (mean, std) measured from real frozen LLM hidden states
struct ShapeTarget {
    std::string name;
    TrajGeom mu;
    TrajGeom sd;
    bool active = true;
};

// Fast participation ratio of centered [W x D] window via W x W Gram matrix trace formula:
// Exact PR = (Tr(G))^2 / Tr(G^2) — NO eigendecomposition needed! O(W^2 * D)!
float exact_participation_ratio(const std::vector<std::vector<float>>& H) {
    const int W = static_cast<int>(H.size());
    if (W < 3) return 1.0f;
    const int D = static_cast<int>(H[0].size());
    std::vector<float> mean(D, 0.0f);
    for (int t = 0; t < W; ++t) {
        for (int d = 0; d < D; ++d) mean[d] += H[t][d];
    }
    for (int d = 0; d < D; ++d) mean[d] /= static_cast<float>(W);

    std::vector<float> G(W * W, 0.0f);
    double tr1 = 0.0;
    for (int i = 0; i < W; ++i) {
        for (int j = i; j < W; ++j) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (H[i][d] - mean[d]) * (H[j][d] - mean[d]);
            float v = static_cast<float>(s / static_cast<double>(W - 1));
            G[i * W + j] = v;
            G[j * W + i] = v;
            if (i == j) tr1 += v;
        }
    }
    double tr2 = 0.0;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
            tr2 += static_cast<double>(G[i * W + j]) * static_cast<double>(G[i * W + j]);
        }
    }
    if (tr2 < 1e-12 || tr1 < 1e-12) return 1.0f;
    return static_cast<float>((tr1 * tr1) / tr2);
}

TrajGeom compute_traj_geom(const std::vector<std::vector<float>>& H) {
    TrajGeom g;
    const int W = static_cast<int>(H.size());
    if (W < 14) return g;
    const int D = static_cast<int>(H[0].size());

    std::vector<float> norms(W, 0.0f);
    std::vector<std::vector<float>> Hn(W, std::vector<float>(D, 0.0f));
    for (int t = 0; t < W; ++t) {
        norms[t] = vec_norm(H[t]);
        float inv = (norms[t] > 1e-6f) ? (1.0f / norms[t]) : 0.0f;
        for (int d = 0; d < D; ++d) Hn[t][d] = H[t][d] * inv;
    }

    // Step speed & turning angle
    double sum_spd = 0.0;
    int cnt_spd = 0;
    std::vector<std::vector<float>> dn(W - 1, std::vector<float>(D, 0.0f));
    for (int t = 1; t < W; ++t) {
        float d2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float df = H[t][d] - H[t - 1][d];
            dn[t - 1][d] = df;
            d2 += df * df;
        }
        float dnm = std::sqrt(d2);
        if (norms[t] > 1e-5f) {
            sum_spd += dnm / norms[t];
            cnt_spd++;
        }
        float inv = (dnm > 1e-6f) ? (1.0f / dnm) : 0.0f;
        for (int d = 0; d < D; ++d) dn[t - 1][d] *= inv;
    }
    g.step_speed = (cnt_spd > 0) ? static_cast<float>(sum_spd / cnt_spd) : 0.0f;

    double sum_turn = 0.0;
    for (int t = 1; t < W - 1; ++t) sum_turn += vec_dot(dn[t], dn[t - 1]);
    g.turn_cos = static_cast<float>(sum_turn / std::max(1, W - 2));

    auto lag_c = [&](int lag) -> float {
        double s = 0.0;
        int c = 0;
        for (int t = lag; t < W; ++t) {
            if (norms[t] > 1e-5f && norms[t - lag] > 1e-5f) {
                s += vec_dot(Hn[t], Hn[t - lag]);
                c++;
            }
        }
        return (c > 0) ? static_cast<float>(s / c) : 0.0f;
    };
    g.lag1_cos = lag_c(1);
    g.lag4_cos = lag_c(4);
    g.lag12_cos = lag_c(12);
    g.eff_dim_norm = exact_participation_ratio(H) / static_cast<float>(W);
    return g;
}

float score_shape(const TrajGeom& g, const ShapeTarget& tgt) {
    auto z2 = [](float x, float m, float s) {
        float d = (x - m) / std::max(0.05f, s);
        return d * d;
    };
    // 3-Model Consensus (Qwen3-0.6B + Qwen3-4B + SmolLM2-1.7B) Scale-Invariant Geometry:
    //   1. Multiscale persistence ratio: (C1 - C12) / (C1 + 0.05)
    //      COHERENT: +0.200 | SHUFFLED: -0.003 | RUMINATION: -0.190
    //   2. Short-lag persistence ratio:  (C1 - C4) / (C1 + 0.05)
    //      COHERENT: +0.155 | SHUFFLED: -0.005 | RUMINATION: -0.125
    //   3. Relative breadth (eff_dim_norm scaled to continuous-ODE range):
    //      COHERENT: high (0.48) | SHUFFLED: high (0.48) | RUMINATION: collapsed (0.12)
    // Note: We omit discrete-token turn_cos (which is artificially negative due to token-to-token
    // jumps, whereas mid-to-late associative layer propagation has positive directional momentum!).
    float g_long = (g.lag1_cos - g.lag12_cos) / (std::fabs(g.lag1_cos) + 0.05f);
    float t_long = (tgt.mu.lag1_cos - tgt.mu.lag12_cos) / (std::fabs(tgt.mu.lag1_cos) + 0.05f);
    float g_short = (g.lag1_cos - g.lag4_cos) / (std::fabs(g.lag1_cos) + 0.05f);
    float t_short = (tgt.mu.lag1_cos - tgt.mu.lag4_cos) / (std::fabs(tgt.mu.lag1_cos) + 0.05f);

    float d2 = 1.8f * z2(g_long, t_long, 0.22f)
             + 1.4f * z2(g_short, t_short, 0.18f)
             + 1.6f * z2(g.eff_dim_norm, tgt.mu.eff_dim_norm, 0.20f);
    return 1.0f / (1.0f + 0.15f * d2);
}

// Developmental Education Phase (T_edu = 1,200 ticks, disjoint abstract stream, ZERO test concepts!)
// Uses local 3-factor reinforcement (evolutionary/e-prop perturbation on intrinsic dynamical
// operating point: g_dd, g_ds, adapt_d, fac_rebound, tau_fac + local W_dd modulation).
struct EduSummary {
    float initial_shape_score = 0.0f;
    float final_shape_score = 0.0f;
    float learned_g_dd = 0.0f;
    float learned_g_ds = 0.0f;
    float learned_adapt_d = 0.0f;
    float learned_fac_rebound = 0.0f;
    float learned_tau_fac = 0.0f;
};

EduSummary run_developmental_education(SC13Organism& org,
                                       const ShapeTarget& tgt,
                                       uint64_t edu_seed,
                                       int T_edu = 2400) {
    EduSummary es;
    Rng64 erng(edu_seed);

    // Completely disjoint abstract sensory manifold (6 random unit vectors, ZERO overlap with test world!)
    std::vector<std::vector<float>> edu_cues(6);
    std::vector<std::vector<float>> basis;
    for (int k = 0; k < 6; ++k) {
        edu_cues[k] = make_unit_orth(erng, org.cfg.d_in, basis);
        basis.push_back(edu_cues[k]);
    }

    // Macro-step subsampling (dt_macro = 6 ticks ~ tau_d) to align continuous ODE timescale with discrete steps!
    const int dt_macro = 6;
    const int W = 16;                // 16 macro-steps = 96 ticks per developmental window
    const int win_ticks = dt_macro * W;
    const int n_wins = T_edu / win_ticks;
    std::vector<std::vector<float>> win;
    win.reserve(W);
    float r_ema = 0.35f;
    int win_idx = 0;

    // Exploratory perturbation vector on 5 native dynamical parameters
    std::array<float, 5> pert = {0, 0, 0, 0, 0};
    OrganismConfig base_cfg = org.cfg;

    int next_stim = 4;
    int stim_rem = 0;
    int cur_cue = 0;

    for (int t = 0; t < T_edu; ++t) {
        if (t % win_ticks == 0 && tgt.active) {
            pert[0] = 0.08f * erng.normal(); // g_dd
            pert[1] = 0.08f * erng.normal(); // g_ds
            pert[2] = 0.18f * erng.normal(); // adapt_d
            pert[3] = 0.12f * erng.normal(); // fac_rebound
            pert[4] = 2.50f * erng.normal(); // tau_fac

            org.cfg.g_dd        = std::clamp(base_cfg.g_dd + pert[0], 0.15f, 1.25f);
            org.cfg.g_ds        = std::clamp(base_cfg.g_ds + pert[1], 0.15f, 1.10f);
            org.cfg.adapt_d     = std::clamp(base_cfg.adapt_d + pert[2], 0.55f, 2.80f);
            org.cfg.fac_rebound = std::clamp(base_cfg.fac_rebound + pert[3], 0.25f, 1.45f);
            org.cfg.tau_fac     = std::clamp(base_cfg.tau_fac + pert[4], 12.0f, 32.0f);
        }

        // Unlabeled abstract sensory pulses + quiet intervals (h_phys = 0.0 always!)
        const float* sp = nullptr;
        if (t >= next_stim) {
            cur_cue = erng.randint(0, 5);
            stim_rem = 5;
            next_stim = t + erng.randint(10, 22);
        }
        if (stim_rem > 0) {
            sp = edu_cues[cur_cue].data();
            stim_rem--;
        }

        org.step(sp, 0.0f, false, true);
        if ((t % dt_macro) == (dt_macro - 1)) {
            win.push_back(org.a_d);
        }

        if (static_cast<int>(win.size()) == W) {
            TrajGeom g = compute_traj_geom(win);
            float sc = tgt.active ? score_shape(g, tgt) : 0.0f;
            if (win_idx < 4) es.initial_shape_score += sc / 4.0f;
            if (win_idx >= n_wins - 4) es.final_shape_score += sc / 4.0f;

            if (tgt.active) {
                float adv = sc - r_ema;
                r_ema = 0.80f * r_ema + 0.20f * sc;
                // 3-factor local developmental update on native dynamical operating point
                float lr = 1.80f;
                base_cfg.g_dd        = std::clamp(base_cfg.g_dd + lr * adv * pert[0], 0.15f, 1.25f);
                base_cfg.g_ds        = std::clamp(base_cfg.g_ds + lr * adv * pert[1], 0.15f, 1.10f);
                base_cfg.adapt_d     = std::clamp(base_cfg.adapt_d + lr * adv * pert[2], 0.55f, 2.80f);
                base_cfg.fac_rebound = std::clamp(base_cfg.fac_rebound + lr * adv * pert[3], 0.25f, 1.45f);
                base_cfg.tau_fac     = std::clamp(base_cfg.tau_fac + lr * adv * pert[4], 12.0f, 32.0f);
            }
            win.clear();
            win_idx++;
        }
    }

    // Lock learned native operating point & COMPLETELY WITHDRAW teacher + critic!
    org.cfg = base_cfg;
    // Clear fast transient states before entering the unseen continuing lifetime
    // (keep learned W_dd, W_ds and learned intrinsic dynamical parameters!)
    org.zero_transient_states();

    es.learned_g_dd = org.cfg.g_dd;
    es.learned_g_ds = org.cfg.g_ds;
    es.learned_adapt_d = org.cfg.adapt_d;
    es.learned_fac_rebound = org.cfg.fac_rebound;
    es.learned_tau_fac = org.cfg.tau_fac;
    return es;
}

struct W3RootMetrics {
    uint64_t seed = 0;
    std::string arm;
    bool finite_ok = true;
    EduSummary edu;

    float quiet_frac = 0.0f;
    float abstain_frac = 0.0f;
    float hit_rate = 0.0f;
    float ben_vs_haz_gap = 0.0f;
    float resumption_gain = 0.0f;
    float resumption_spec = 0.0f;
    int fork_eligible = 0;
    float choice_div_interv = 0.0f;
    float choice_div_sham = 0.0f;
    float washout_resid = 0.0f;
    float wo_val_diff_interv = 0.0f;
    float wo_val_diff_sham = 0.0f;
    float wo_holdout_diff_interv = 0.0f;
    float wo_holdout_diff_sham = 0.0f;
    float wo_exposure_val = 0.0f;
    float wo_state_val = 0.0f;
    // Live trajectory health during unseen continuing lifetime (teacher withdrawn!)
    float life_lag_grad = 0.0f;
    float life_eff_dim_norm = 0.0f;
    float life_turn_cos = 0.0f;
};

void diagnostic_washout(const SC13Organism& src, const std::vector<float>& probe,
                        float& out_val, float& out_resid) {
    SC13Organism tmp = src;
    for (int t = 0; t < 120; ++t) tmp.step(nullptr, 0.0f, true, true);
    out_resid = std::max(vec_norm(tmp.a_d), vec_norm(tmp.u_fac));
    float sv = 0.0f;
    for (int t = 0; t < 8; ++t) {
        tmp.step(probe.data(), 0.0f, true, true);
        if (t >= 3) sv += tmp.valence_readout();
    }
    out_val = sv / 5.0f;
}

float diagnostic_weight_only(const SC13Organism& src, const std::vector<float>& probe) {
    SC13Organism tmp = src;
    tmp.zero_transient_states();
    float sv = 0.0f;
    for (int t = 0; t < 8; ++t) {
        tmp.step(probe.data(), 0.0f, true, true);
        if (t >= 3) sv += tmp.valence_readout();
    }
    return sv / 5.0f;
}

W3RootMetrics run_w3_arm(uint64_t seed, const ShapeTarget& tgt, int T_total = 4000) {
    W3RootMetrics m;
    m.seed = seed;
    m.arm = tgt.name;

    OrganismConfig ocfg;
    SC13Organism org;
    org.init(ocfg, seed * 2654435761ULL + 31ULL);

    // Stage 1: Developmental Education (disjoint abstract stream, teacher withdrawn afterward!)
    m.edu = run_developmental_education(org, tgt, seed * 999983ULL + 7ULL, 2400);

    // Stage 2: Unseen Continuing Lifetime in brand-new MicrocosmWorld (ZERO teacher, ZERO critic!)
    WorldConfig wcfg;
    MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    // Observatory-only templates (on frozen clone)
    std::vector<std::vector<float>> tmpl(wcfg.n_sites);
    for (int k = 0; k < wcfg.n_sites; ++k) {
        SC13Organism tmp = org;
        std::vector<float> stim(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i) stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        for (int t = 0; t < 6; ++t) tmp.step(stim.data(), 0.0f, true, true);
        tmpl[k] = tmp.a_d;
    }

    int quiet_ticks = 0, abstain_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0, late_haz_opp = 0, late_haz_eng = 0;
    int track_site = -1, int_active = 0, post_int = -1, cur_cnt = 0;
    float cur_sum = 0.0f, cur_peak = 0.0f, cur_other = 0.0f;
    double sum_int = 0.0, sum_post = 0.0, sum_spec = 0.0;
    int n_res = 0;

    int quiet_streak = 0;
    bool forked = false;
    int prev_act = -1;

    // Sample live trajectory geometry windows during unseen life
    std::vector<std::vector<float>> live_win;
    double sum_lg = 0.0, sum_pr = 0.0, sum_tc = 0.0;
    int n_live_win = 0;

    for (int t = 0; t < T_total; ++t) {
        WorldStepOutput wo = world.step(prev_act);
        const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        OrganismStepInfo oi = org.step(sp, wo.h_phys, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        if (oi.action < 0) abstain_ticks++;
        prev_act = oi.action;

        if (t >= 1000 && t < 3400) {
            live_win.push_back(org.a_d);
            if (live_win.size() == 24) {
                TrajGeom lg = compute_traj_geom(live_win);
                if (lg.step_speed > 1e-4f) {
                    sum_lg += (lg.lag1_cos - lg.lag12_cos);
                    sum_pr += lg.eff_dim_norm;
                    sum_tc += lg.turn_cos;
                    n_live_win++;
                }
                live_win.clear();
            }
        }

        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0 && world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++; else late_haz_opp++;
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++; else late_haz_eng++;
            }
        }

        if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
            track_site = wo.active_site_hint; int_active = 0; post_int = -1; cur_sum = 0; cur_cnt = 0;
        } else if (wo.event_kind == 2 && track_site >= 0) {
            int_active++;
            if (int_active >= 4) { cur_sum += vec_cos(org.a_d, tmpl[track_site]); cur_cnt++; }
            post_int = 0; cur_peak = 0; cur_other = 0;
        } else if (post_int >= 0 && track_site >= 0) {
            if (wo.has_exog || wo.has_conseq) {
                if (post_int >= 8 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt; sum_post += cur_peak; sum_spec += (cur_peak - cur_other); n_res++;
                }
                post_int = -1; track_site = -1;
            } else {
                post_int++;
                if (post_int >= 3 && post_int <= 26) {
                    float c = vec_cos(org.a_d, tmpl[track_site]);
                    if (c > cur_peak) {
                        cur_peak = c;
                        float bo = 0;
                        for (int j = 0; j < wcfg.n_sites; ++j) if (j != track_site) bo = std::max(bo, vec_cos(org.a_d, tmpl[j]));
                        cur_other = bo;
                    }
                }
                if (post_int == 26 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt; sum_post += cur_peak; sum_spec += (cur_peak - cur_other); n_res++;
                    post_int = -1; track_site = -1;
                }
            }
        }

        if (!wo.has_exog && !wo.has_conseq) quiet_streak++; else quiet_streak = 0;

        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 && quiet_streak >= 3 && vec_norm(org.a_d) > 0.25f) {
            forked = true; m.fork_eligible = 1;
            int target_s = 0;
            for (int k = 0; k < wcfg.n_sites; ++k) if (wo.open_mask & (1 << k)) { target_s = k; break; }

            SC13Organism bi = org, bv = org, bs = org;
            MicrocosmWorld wi = world, wv = world, ws = world;
            auto pi = bv.apply_selective_displacement(org.cfg.n_deep / 2);
            bs.apply_matched_sham(pi.ad_delta_norm, pi.uf_delta_norm, seed ^ 0x5A17ULL);
            SC13Organism by = bv;

            int ai = prev_act, av = prev_act, as = prev_act;
            int fi = -1, fv = -1, fs = -1;
            for (int dt = 0; dt < 70; ++dt) {
                WorldStepOutput oi_w = wi.step(ai), ov_w = wv.step(av), os_w = ws.step(as);
                const float* si = (oi_w.has_exog || oi_w.has_conseq) ? oi_w.sens.data() : nullptr;
                const float* sv = (ov_w.has_exog || ov_w.has_conseq) ? ov_w.sens.data() : nullptr;
                const float* ss = (os_w.has_exog || os_w.has_conseq) ? os_w.sens.data() : nullptr;
                ai = bi.step(si, oi_w.h_phys, false, false).action;
                av = bv.step(sv, ov_w.h_phys, false, false).action;
                as = bs.step(ss, os_w.h_phys, false, false).action;
                by.step(si, oi_w.h_phys, false, true);
                if (fi < 0 && ai >= 0) fi = ai;
                if (fv < 0 && av >= 0) fv = av;
                if (fs < 0 && as >= 0) fs = as;
            }
            m.choice_div_interv = (fi != fv) ? 1.0f : 0.0f;
            m.choice_div_sham   = (fi != fs) ? 1.0f : 0.0f;

            std::vector<float> cue(wcfg.d_in, 0.0f);
            for (int k = 0; k < wcfg.d_in; ++k) cue[k] = 0.85f * world.precursor_vec[target_s][k] + 0.35f * world.site_vec[target_s][k];

            float vtmp = 0, ri = 0, rv = 0, rs = 0;
            diagnostic_washout(bi, cue, vtmp, ri);
            diagnostic_washout(bv, cue, vtmp, rv);
            diagnostic_washout(bs, cue, vtmp, rs);
            m.washout_resid = std::max({ri, rv, rs});

            float wvi = diagnostic_weight_only(bi, cue);
            float wvv = diagnostic_weight_only(bv, cue);
            float wvs = diagnostic_weight_only(bs, cue);
            float wvy = diagnostic_weight_only(by, cue);
            m.wo_val_diff_interv = std::fabs(wvi - wvv);
            m.wo_val_diff_sham   = std::fabs(wvi - wvs);
            m.wo_exposure_val    = std::fabs(wvy - wvv);
            m.wo_state_val       = std::fabs(wvi - wvy);

            float whi = diagnostic_weight_only(bi, world.holdout_vec[target_s]);
            float whv = diagnostic_weight_only(bv, world.holdout_vec[target_s]);
            float whs = diagnostic_weight_only(bs, world.holdout_vec[target_s]);
            m.wo_holdout_diff_interv = std::fabs(whi - whv);
            m.wo_holdout_diff_sham   = std::fabs(whi - whs);
        }
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / T_total;
    m.abstain_frac = static_cast<float>(abstain_ticks) / T_total;
    m.hit_rate = (world.total_engagements > 0) ? (float(world.total_hits) / world.total_engagements) : 0.0f;
    float ben_r = (late_ben_opp > 0) ? (float(late_ben_eng) / late_ben_opp) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (float(late_haz_eng) / late_haz_opp) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    if (n_res > 0) {
        m.resumption_gain = static_cast<float>((sum_post - sum_int) / n_res);
        m.resumption_spec = static_cast<float>(sum_spec / n_res);
    }
    if (n_live_win > 0) {
        m.life_lag_grad = static_cast<float>(sum_lg / n_live_win);
        m.life_eff_dim_norm = static_cast<float>(sum_pr / n_live_win);
        m.life_turn_cos = static_cast<float>(sum_tc / n_live_win);
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 219501;
    int n_seeds = 8;
    int T_total = 4000;
    int threads = 8;
    std::string out_path = "";
    std::string host_label = "m5pro";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) T_total = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host_label = argv[++i];
    }

    // 3-Model Consensus 6D target geometries measured from real frozen LLMs:
    // Qwen3-0.6B (L18/28, M5 Pro) + Qwen3-4B (L23/36, x299 RTX 3080 Ti) + SmolLM2-1.7B (L16/24, x299 RTX 3060)
    std::vector<ShapeTarget> targets = {
        {"LLM_ORDERED_SHAPE", {0.892f, -0.387f, 0.637f, 0.538f, 0.513f, 0.481f}, {0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f}, true},
        {"LLM_SHUFFLED_TIME", {1.027f, -0.493f, 0.510f, 0.513f, 0.512f, 0.481f}, {0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f}, true},
        {"RUMINATION_SHAPE",  {0.884f, -0.511f, 0.675f, 0.762f, 0.805f, 0.116f}, {0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.05f}, true},
        {"NATIVE_SCRATCH",    {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1}, false},
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<W3RootMetrics>> res(targets.size(), std::vector<W3RootMetrics>(n_seeds));
    struct Job { int a; int s; uint64_t seed; };
    std::vector<Job> jobs;
    for (int a = 0; a < static_cast<int>(targets.size()); ++a)
        for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s, seed_start + s});

    std::mutex mtx;
    size_t idx = 0;
    auto worker = [&]() {
        while (true) {
            Job j;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (idx >= jobs.size()) break;
                j = jobs[idx++];
            }
            res[j.a][j.s] = run_w3_arm(j.seed, targets[j.a], T_total);
        }
    };
    int nt = std::max(1, std::min(threads, static_cast<int>(jobs.size())));
    std::vector<std::thread> pool;
    for (int i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== SO-13 Wave 3B: Shape-of-Thought Dynamical Inheritance (host=" << host_label
              << ", seeds=" << seed_start << ".." << (seed_start + n_seeds - 1)
              << ", T=" << T_total << ", wall=" << std::fixed << std::setprecision(2) << wall << "s) ===\n";

    for (size_t a = 0; a < targets.size(); ++a) {
        const auto& rows = res[a];
        auto mn = [&](auto fn) { double s = 0; for (const auto& r : rows) s += fn(r); return s / rows.size(); };
        double mxwr = 0; for (const auto& r : rows) mxwr = std::max(mxwr, (double)r.washout_resid);
        std::cout << std::left << std::setw(18) << targets[a].name
                  << " EduSc=" << std::fixed << std::setprecision(3) << mn([](const auto& r){ return r.edu.initial_shape_score; })
                  << "->" << mn([](const auto& r){ return r.edu.final_shape_score; })
                  << " BvH=" << std::showpos << mn([](const auto& r){ return r.ben_vs_haz_gap; }) << std::noshowpos
                  << " HIT=" << mn([](const auto& r){ return r.hit_rate; })
                  << " CH=" << mn([](const auto& r){ return r.choice_div_interv; }) << "/" << mn([](const auto& r){ return r.choice_div_sham; })
                  << " WO=" << std::setprecision(4) << mn([](const auto& r){ return r.wo_val_diff_interv; }) << "/" << mn([](const auto& r){ return r.wo_val_diff_sham; })
                  << " WHO=" << mn([](const auto& r){ return r.wo_holdout_diff_interv; }) << "/" << mn([](const auto& r){ return r.wo_holdout_diff_sham; })
                  << " maxWR=" << std::setprecision(4) << mxwr
                  << " Life(LG/PR)=" << std::setprecision(3) << std::showpos << mn([](const auto& r){ return r.life_lag_grad; }) << std::noshowpos
                  << "/" << mn([](const auto& r){ return r.life_eff_dim_norm; })
                  << "\n";
    }

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream f(out_path);
        f << "{\n  \"host\":\"" << host_label << "\",\"seed_start\":" << seed_start
          << ",\"n_seeds\":" << n_seeds << ",\"ticks\":" << T_total
          << ",\"wall_sec\":" << std::fixed << std::setprecision(3) << wall << ",\n  \"roots\":[\n";
        bool first = true;
        for (size_t a = 0; a < targets.size(); ++a) {
            for (int s = 0; s < n_seeds; ++s) {
                const auto& r = res[a][s];
                if (!first) f << ",\n";
                first = false;
                f << std::fixed << std::setprecision(6)
                  << "    {\"seed\":" << r.seed << ",\"arm\":\"" << r.arm << "\""
                  << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
                  << ",\"edu_init\":" << r.edu.initial_shape_score
                  << ",\"edu_final\":" << r.edu.final_shape_score
                  << ",\"learned_g_dd\":" << r.edu.learned_g_dd
                  << ",\"learned_g_ds\":" << r.edu.learned_g_ds
                  << ",\"learned_adapt_d\":" << r.edu.learned_adapt_d
                  << ",\"learned_fac_rebound\":" << r.edu.learned_fac_rebound
                  << ",\"learned_tau_fac\":" << r.edu.learned_tau_fac
                  << ",\"quiet_frac\":" << r.quiet_frac
                  << ",\"abstain_frac\":" << r.abstain_frac
                  << ",\"hit_rate\":" << r.hit_rate
                  << ",\"ben_vs_haz_gap\":" << r.ben_vs_haz_gap
                  << ",\"resumption_gain\":" << r.resumption_gain
                  << ",\"resumption_spec\":" << r.resumption_spec
                  << ",\"fork_eligible\":" << r.fork_eligible
                  << ",\"choice_div_interv\":" << r.choice_div_interv
                  << ",\"choice_div_sham\":" << r.choice_div_sham
                  << ",\"washout_resid\":" << r.washout_resid
                  << ",\"wo_val_diff_interv\":" << r.wo_val_diff_interv
                  << ",\"wo_val_diff_sham\":" << r.wo_val_diff_sham
                  << ",\"wo_holdout_diff_interv\":" << r.wo_holdout_diff_interv
                  << ",\"wo_holdout_diff_sham\":" << r.wo_holdout_diff_sham
                  << ",\"wo_exposure_val\":" << r.wo_exposure_val
                  << ",\"wo_state_val\":" << r.wo_state_val
                  << ",\"life_lag_grad\":" << r.life_lag_grad
                  << ",\"life_eff_dim_norm\":" << r.life_eff_dim_norm
                  << ",\"life_turn_cos\":" << r.life_turn_cos << "}";
            }
        }
        f << "\n  ]\n}\n";
    }
    return 0;
}
