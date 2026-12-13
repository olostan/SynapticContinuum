// ============================================================================
// EXP-0012 SO-13: The Continuing Laboratory Organism
// ============================================================================
// Single executable supporting:
//   --mode discover|sealed   Run full suite (SC13_FULL + 3 ablations + 3 comparators)
//   --mode ckpt_save         Run ticks 0..t_mid, save full Organism+World+RNG snapshot
//   --mode ckpt_resume       Load snapshot in a SEPARATE OS PROCESS, run t_mid..T
//   --mode ckpt_uninterrupted Run ticks 0..T uninterrupted for bit-exact comparison
//   --mode trace_check       Verify Observatory ON vs OFF bit-exact zero perturbation
//   --mode export_trace      Export compact representative/failed JSONL trace
// ============================================================================

#include "sc13_w2_organism.hpp"
#include "sc13_w2_baselines.hpp"

#include <algorithm>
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

struct RootMetrics {
    uint64_t seed = 0;
    std::string arm;
    bool finite_ok = true;

    // Continuing lifetime ecology (T=4000)
    float quiet_frac = 0.0f;
    float abstain_frac = 0.0f;
    float hit_rate = 0.0f;
    int total_engagements = 0;
    int total_hits = 0;
    float ben_vs_haz_gap = 0.0f;

    // Link 1 & 2: Activity-silent resumption after exogenous interruption
    int n_interrupt_events = 0;
    float cos_during_int = 0.0f;
    float cos_post_res = 0.0f;
    float resumption_gain = 0.0f;
    float resumption_spec = 0.0f;

    // Link 3: Causal branching lifetime (Internal -> Self-selected experience)
    int fork_eligible = 0;
    int fork_tick = -1;
    int fork_target_site = -1;
    float fork_ad_norm_diff = 0.0f; // verify energy preservation (interv)
    float fork_sham_norm_diff = 0.0f; // verify energy preservation (sham)
    float fork_delta_interv = 0.0f; // logged L2 delta of TRAJ_INTERVENE
    float fork_delta_sham = 0.0f;   // logged L2 delta of SHAM_MATCHED on a_d
    float choice_div_interv = 0.0f;
    float choice_div_sham = 0.0f;
    float exp_div_interv = 0.0f;
    float exp_div_sham = 0.0f;

    // Link 4 & 5: Durable native change (post-120-tick washout) + Yoked decomposition
    float washout_resid = 0.0f;
    float durable_val_diff_interv = 0.0f;
    float durable_val_diff_sham = 0.0f;
    float durable_rep_diff_interv = 0.0f;
    float durable_rep_diff_sham = 0.0f;
    float holdout_val_diff_interv = 0.0f;
    float holdout_val_diff_sham = 0.0f;
    float exposure_mediated_val = 0.0f;
    float state_conditioned_val = 0.0f;
    float exposure_mediated_holdout = 0.0f;
    float state_conditioned_holdout = 0.0f;
    // Pure-weight-only diagnostic clone (ALL transient states explicitly zeroed!)
    float wo_val_diff_interv = 0.0f;
    float wo_val_diff_sham = 0.0f;
    float wo_holdout_diff_interv = 0.0f;
    float wo_holdout_diff_sham = 0.0f;
    float wo_exposure_val = 0.0f;
    float wo_state_val = 0.0f;
    // Non-stationary mid-lifetime reversal metrics (when shift_tick > 0)
    float pre_shift_bvh = 0.0f;
    float post_shift_bvh = 0.0f;
    float long_horizon_val_diff = 0.0f;
    uint64_t final_digest = 0;
};

template <typename AgentT>
void diagnostic_weight_only_probe(const AgentT& agent_src,
                                  const std::vector<float>& probe_vec,
                                  float& out_val) {
    AgentT tmp = agent_src;
    tmp.zero_transient_states();
    float sv = 0.0f;
    int cnt = 0;
    for (int t = 0; t < 8; ++t) {
        tmp.step(probe_vec.data(), 0.0f, true, true);
        if (t >= 3) { sv += tmp.valence_readout(); cnt++; }
    }
    out_val = (cnt > 0) ? (sv / static_cast<float>(cnt)) : 0.0f;
}

// Diagnostic washout + probe helper (runs strictly on a CLONE, never resets primary!)
template <typename AgentT>
void diagnostic_washout_and_probe(const AgentT& agent_src,
                                  const std::vector<float>& probe_vec,
                                  float& out_val,
                                  std::vector<float>& out_rep,
                                  float& out_resid) {
    AgentT tmp = agent_src;
    // 120 quiet ticks with frozen plasticity & suppressed action to clear all fast traces & u_fac
    for (int t = 0; t < 120; ++t) {
        tmp.step(nullptr, 0.0f, true, true);
    }
    if constexpr (std::is_same_v<AgentT, SC13Organism>) {
        out_resid = std::max(vec_norm(tmp.a_d), vec_norm(tmp.u_fac));
    } else if constexpr (std::is_same_v<AgentT, GruOnlineAgent>) {
        out_resid = vec_norm(tmp.h);
    } else {
        out_resid = vec_norm(tmp.trace_x);
    }

    float sv = 0.0f;
    int cnt = 0;
    for (int t = 0; t < 8; ++t) {
        tmp.step(probe_vec.data(), 0.0f, true, true);
        if (t >= 3) {
            sv += tmp.valence_readout();
            cnt++;
        }
    }
    out_val = (cnt > 0) ? (sv / static_cast<float>(cnt)) : 0.0f;
    if constexpr (std::is_same_v<AgentT, SC13Organism>) {
        out_rep = tmp.a_d;
    } else if constexpr (std::is_same_v<AgentT, GruOnlineAgent>) {
        out_rep = tmp.h;
    } else {
        out_rep = tmp.trace_x;
    }
}

// Record read-only templates of each site precursor in a fresh clone (OBSERVATORY ONLY)
std::vector<std::vector<float>> compute_site_templates(const SC13Organism& org_init,
                                                       const MicrocosmWorld& world) {
    std::vector<std::vector<float>> tmpl(world.cfg.n_sites);
    for (int k = 0; k < world.cfg.n_sites; ++k) {
        SC13Organism tmp = org_init;
        std::vector<float> stim(world.cfg.d_in, 0.0f);
        for (int i = 0; i < world.cfg.d_in; ++i) {
            stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        }
        for (int t = 0; t < 6; ++t) tmp.step(stim.data(), 0.0f, true, true);
        tmpl[k] = tmp.a_d;
    }
    return tmpl;
}

// Run one complete continuing lifetime (T=4000) for SC13Organism (or an ablation arm)
RootMetrics run_sc13_arm(uint64_t seed, const std::string& arm_name,
                         const OrganismConfig& ocfg,
                         int T_total = 4000,
                         int shift_tick = -1,
                         Observatory* obs_out = nullptr) {
    RootMetrics m;
    m.seed = seed;
    m.arm = arm_name;

    WorldConfig wcfg;
    wcfg.shift_tick = shift_tick;
    MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    SC13Organism org;
    org.init(ocfg, seed * 2654435761ULL + 31ULL);

    // Observatory-only templates (read-only on clone; never exposed to org)
    auto tmpl = compute_site_templates(org, world);

    int quiet_ticks = 0;
    int abstain_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0;
    int late_haz_opp = 0, late_haz_eng = 0;
    int pre_ben_opp = 0, pre_ben_eng = 0, pre_haz_opp = 0, pre_haz_eng = 0;
    int post_ben_opp = 0, post_ben_eng = 0, post_haz_opp = 0, post_haz_eng = 0;

    // Resumption observatory state (strictly read-only!)
    int track_site = -1;
    int int_active_ticks = 0;
    int post_int_ticks = -1;
    float cur_int_cos_sum = 0.0f;
    int cur_int_cos_cnt = 0;
    float cur_post_peak = 0.0f;
    float cur_post_other_peak = 0.0f;
    double sum_int_cos = 0.0, sum_post_cos = 0.0, sum_post_spec = 0.0;
    int n_res_events = 0;

    // Causal fork tracking
    int quiet_streak = 0;
    bool forked = false;
    SC13Organism fork_interv_org;
    MicrocosmWorld fork_interv_world;
    bool has_long_interv = false;

    int prev_action = -1;
    for (int t = 0; t < T_total; ++t) {
        WorldStepOutput wo = world.step(prev_action);
        const float* sens_ptr = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        OrganismStepInfo oi = org.step(sens_ptr, wo.h_phys, false, false);
        if (obs_out) obs_out->record(t, wo, oi, 0);

        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        if (oi.action < 0) abstain_ticks++;
        prev_action = oi.action;

        // Track late-life beneficial vs hazardous engagement rates (t >= 2000) and pre/post shift
        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
                if (world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++;
                    else late_haz_opp++;
                    if (shift_tick > 0 && t < shift_tick) {
                        if (world.phys_val[wo.active_site_hint] > 0.0f) pre_ben_opp++; else pre_haz_opp++;
                    } else if (shift_tick > 0 && t >= shift_tick + 1500) {
                        if (world.phys_val[wo.active_site_hint] > 0.0f) post_ben_opp++; else post_haz_opp++;
                    }
                }
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++;
                else late_haz_eng++;
                if (shift_tick > 0 && t < shift_tick) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) pre_ben_eng++; else pre_haz_eng++;
                } else if (shift_tick > 0 && t >= shift_tick + 1500) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) post_ben_eng++; else post_haz_eng++;
                }
            }
        }

        // Observatory measurement of Link 1 & 2: activity-silent resumption after exogenous interrupter
        if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
            track_site = wo.active_site_hint;
            int_active_ticks = 0;
            post_int_ticks = -1;
            cur_int_cos_sum = 0.0f;
            cur_int_cos_cnt = 0;
        } else if (wo.event_kind == 2 && track_site >= 0) {
            int_active_ticks++;
            if (int_active_ticks >= 4) {
                cur_int_cos_sum += vec_cos(org.a_d, tmpl[track_site]);
                cur_int_cos_cnt++;
            }
            post_int_ticks = 0;
            cur_post_peak = 0.0f;
            cur_post_other_peak = 0.0f;
        } else if (post_int_ticks >= 0 && track_site >= 0) {
            if (wo.has_exog || wo.has_conseq) {
                // Window ended by new event or action; finalize if we had >= 8 quiet ticks
                if (post_int_ticks >= 8 && cur_int_cos_cnt > 0) {
                    float c_int = cur_int_cos_sum / static_cast<float>(cur_int_cos_cnt);
                    sum_int_cos += c_int;
                    sum_post_cos += cur_post_peak;
                    sum_post_spec += (cur_post_peak - cur_post_other_peak);
                    n_res_events++;
                }
                post_int_ticks = -1;
                track_site = -1;
            } else {
                post_int_ticks++;
                if (post_int_ticks >= 3 && post_int_ticks <= 26) {
                    float c_t = vec_cos(org.a_d, tmpl[track_site]);
                    if (c_t > cur_post_peak) {
                        cur_post_peak = c_t;
                        float best_o = 0.0f;
                        for (int j = 0; j < world.cfg.n_sites; ++j) {
                            if (j != track_site) best_o = std::max(best_o, vec_cos(org.a_d, tmpl[j]));
                        }
                        cur_post_other_peak = best_o;
                    }
                }
                if (post_int_ticks == 26 && cur_int_cos_cnt > 0) {
                    float c_int = cur_int_cos_sum / static_cast<float>(cur_int_cos_cnt);
                    sum_int_cos += c_int;
                    sum_post_cos += cur_post_peak;
                    sum_post_spec += (cur_post_peak - cur_post_other_peak);
                    n_res_events++;
                    post_int_ticks = -1;
                    track_site = -1;
                }
            }
        }

        // Update quiet streak for preregistered fork eligibility
        if (!wo.has_exog && !wo.has_conseq) quiet_streak++;
        else quiet_streak = 0;

        // ====================================================================
        // PREREGISTERED CAUSAL BRANCHING LIFETIME FORK (Link 3, 4, 5)
        // ====================================================================
        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 &&
            quiet_streak >= 3 && vec_norm(org.a_d) > 0.25f) {
            forked = true;
            m.fork_eligible = 1;
            m.fork_tick = t;
            // Identify which site window is currently open (observatory only!)
            int target_s = 0;
            for (int k = 0; k < world.cfg.n_sites; ++k) {
                if (wo.open_mask & (1 << k)) { target_s = k; break; }
            }
            m.fork_target_site = target_s;

            // Snapshot full Organism + World + RNG into 3 parallel branches
            SC13Organism b_intact = org;        MicrocosmWorld w_intact = world;
            SC13Organism b_interv = org;        MicrocosmWorld w_interv = world;
            SC13Organism b_sham   = org;        MicrocosmWorld w_sham   = world;

            auto pst_i = b_interv.apply_selective_displacement(org.cfg.n_deep / 2);
            auto pst_s = b_sham.apply_matched_sham(pst_i.ad_delta_norm, pst_i.uf_delta_norm, seed ^ 0x5A17ULL);
            m.fork_ad_norm_diff = std::fabs(pst_i.ad_norm_after - pst_i.ad_norm_before);
            m.fork_sham_norm_diff = std::fabs(pst_s.ad_norm_after - pst_s.ad_norm_before);
            m.fork_delta_interv = pst_i.ad_delta_norm;
            m.fork_delta_sham = pst_s.ad_delta_norm;

            // Also keep a copy of post-intervention b_interv for YOKED_CROSS_REPLAY
            SC13Organism b_yoked = b_interv;

            const int W_act = 70;
            int act_i = prev_action, act_v = prev_action, act_s = prev_action;
            int first_act_i = -1, first_act_v = -1, first_act_s = -1;
            float exp_l2_iv = 0.0f, exp_l2_is = 0.0f;

            for (int dt = 0; dt < W_act; ++dt) {
                WorldStepOutput wi = w_intact.step(act_i);
                WorldStepOutput wv = w_interv.step(act_v);
                WorldStepOutput ws = w_sham.step(act_s);

                const float* si = (wi.has_exog || wi.has_conseq) ? wi.sens.data() : nullptr;
                const float* sv = (wv.has_exog || wv.has_conseq) ? wv.sens.data() : nullptr;
                const float* ss = (ws.has_exog || ws.has_conseq) ? ws.sens.data() : nullptr;

                OrganismStepInfo oi_b = b_intact.step(si, wi.h_phys, false, false);
                OrganismStepInfo ov_b = b_interv.step(sv, wv.h_phys, false, false);
                OrganismStepInfo os_b = b_sham.step(ss, ws.h_phys, false, false);
                // YOKED_CROSS_REPLAY: b_interv state fed INTACT's exact realized (si, wi.h_phys), action suppressed!
                b_yoked.step(si, wi.h_phys, false, true);

                act_i = oi_b.action;
                act_v = ov_b.action;
                act_s = os_b.action;
                if (first_act_i < 0 && act_i >= 0) first_act_i = act_i;
                if (first_act_v < 0 && act_v >= 0) first_act_v = act_v;
                if (first_act_s < 0 && act_s >= 0) first_act_s = act_s;

                float d_iv = (wi.h_phys - wv.h_phys) * (wi.h_phys - wv.h_phys);
                float d_is = (wi.h_phys - ws.h_phys) * (wi.h_phys - ws.h_phys);
                for (int k = 0; k < world.cfg.d_in; ++k) {
                    float a = wi.sens[k] - wv.sens[k];
                    float b = wi.sens[k] - ws.sens[k];
                    d_iv += a * a;
                    d_is += b * b;
                }
                exp_l2_iv += std::sqrt(d_iv);
                exp_l2_is += std::sqrt(d_is);
            }

            m.choice_div_interv = (first_act_i != first_act_v) ? 1.0f : 0.0f;
            m.choice_div_sham   = (first_act_i != first_act_s) ? 1.0f : 0.0f;
            m.exp_div_interv = exp_l2_iv;
            m.exp_div_sham   = exp_l2_is;

            // Link 4 & 5: Separate diagnostic fork with 120-tick frozen washout!
            float val_i = 0, val_v = 0, val_s = 0, val_y = 0;
            std::vector<float> rep_i, rep_v, rep_s, rep_y;
            float res_i = 0, res_v = 0, res_s = 0, res_y = 0;
            std::vector<float> common_cue(world.cfg.d_in, 0.0f);
            for (int k = 0; k < world.cfg.d_in; ++k) {
                common_cue[k] = 0.85f * world.precursor_vec[target_s][k] + 0.35f * world.site_vec[target_s][k];
            }
            diagnostic_washout_and_probe(b_intact, common_cue, val_i, rep_i, res_i);
            diagnostic_washout_and_probe(b_interv, common_cue, val_v, rep_v, res_v);
            diagnostic_washout_and_probe(b_sham,   common_cue, val_s, rep_s, res_s);
            diagnostic_washout_and_probe(b_yoked,  common_cue, val_y, rep_y, res_y);

            m.washout_resid = std::max({res_i, res_v, res_s, res_y});
            m.durable_val_diff_interv = std::fabs(val_i - val_v);
            m.durable_val_diff_sham   = std::fabs(val_i - val_s);
            float rep_iv2 = 0.0f, rep_is2 = 0.0f;
            for (size_t idx = 0; idx < rep_i.size(); ++idx) {
                float a = rep_i[idx] - rep_v[idx];
                float b = rep_i[idx] - rep_s[idx];
                rep_iv2 += a * a;
                rep_is2 += b * b;
            }
            m.durable_rep_diff_interv = std::sqrt(rep_iv2);
            m.durable_rep_diff_sham   = std::sqrt(rep_is2);
            m.exposure_mediated_val   = std::fabs(val_y - val_v);
            m.state_conditioned_val   = std::fabs(val_i - val_y);

            // Held-out compositional relational probe (unseen novel_ctx + prop_vec!)
            float hv_i = 0, hv_v = 0, hv_s = 0, hv_y = 0;
            std::vector<float> hr_i, hr_v, hr_s, hr_y;
            float hres = 0;
            diagnostic_washout_and_probe(b_intact, world.holdout_vec[target_s], hv_i, hr_i, hres);
            diagnostic_washout_and_probe(b_interv, world.holdout_vec[target_s], hv_v, hr_v, hres);
            diagnostic_washout_and_probe(b_sham,   world.holdout_vec[target_s], hv_s, hr_s, hres);
            diagnostic_washout_and_probe(b_yoked,  world.holdout_vec[target_s], hv_y, hr_y, hres);

            m.holdout_val_diff_interv   = std::fabs(hv_i - hv_v);
            m.holdout_val_diff_sham     = std::fabs(hv_i - hv_s);
            m.exposure_mediated_holdout = std::fabs(hv_y - hv_v);
            m.state_conditioned_holdout = std::fabs(hv_i - hv_y);

            // Strict pure-weight-only diagnostic clone (ALL transient states zeroed!)
            float wvi = 0, wvv = 0, wvs = 0, wvy = 0;
            diagnostic_weight_only_probe(b_intact, common_cue, wvi);
            diagnostic_weight_only_probe(b_interv, common_cue, wvv);
            diagnostic_weight_only_probe(b_sham,   common_cue, wvs);
            diagnostic_weight_only_probe(b_yoked,  common_cue, wvy);
            m.wo_val_diff_interv = std::fabs(wvi - wvv);
            m.wo_val_diff_sham   = std::fabs(wvi - wvs);
            m.wo_exposure_val    = std::fabs(wvy - wvv);
            m.wo_state_val       = std::fabs(wvi - wvy);

            float whi = 0, whv = 0, whs = 0;
            diagnostic_weight_only_probe(b_intact, world.holdout_vec[target_s], whi);
            diagnostic_weight_only_probe(b_interv, world.holdout_vec[target_s], whv);
            diagnostic_weight_only_probe(b_sham,   world.holdout_vec[target_s], whs);
            m.wo_holdout_diff_interv = std::fabs(whi - whv);
            m.wo_holdout_diff_sham   = std::fabs(whi - whs);

            // Save intervened branch at t_fork+W_act to continue unreset to t=3800
            fork_interv_org = b_interv;
            fork_interv_world = w_interv;
            has_long_interv = true;
        }
    }

    // Long-horizon unreset durability check: continue fork_interv_org to t=3800 and compare to org
    if (has_long_interv && m.fork_target_site >= 0) {
        int la = fork_interv_org.last_action;
        while (fork_interv_world.tick < T_total) {
            WorldStepOutput wo = fork_interv_world.step(la);
            const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
            OrganismStepInfo oi = fork_interv_org.step(sp, wo.h_phys, false, false);
            la = oi.action;
        }
        float v_pri = 0, v_int = 0, r1 = 0, r2 = 0;
        std::vector<float> rp1, rp2;
        diagnostic_washout_and_probe(org, world.holdout_vec[m.fork_target_site], v_pri, rp1, r1);
        diagnostic_washout_and_probe(fork_interv_org, world.holdout_vec[m.fork_target_site], v_int, rp2, r2);
        m.long_horizon_val_diff = std::fabs(v_pri - v_int);
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / static_cast<float>(T_total);
    m.abstain_frac = static_cast<float>(abstain_ticks) / static_cast<float>(T_total);
    m.total_engagements = world.total_engagements;
    m.total_hits = world.total_hits;
    m.hit_rate = (world.total_engagements > 0)
                 ? (static_cast<float>(world.total_hits) / static_cast<float>(world.total_engagements))
                 : 0.0f;
    float ben_r = (late_ben_opp > 0) ? (static_cast<float>(late_ben_eng) / static_cast<float>(late_ben_opp)) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (static_cast<float>(late_haz_eng) / static_cast<float>(late_haz_opp)) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    if (shift_tick > 0) {
        float pb = (pre_ben_opp > 0) ? (float(pre_ben_eng) / pre_ben_opp) : 0.0f;
        float ph = (pre_haz_opp > 0) ? (float(pre_haz_eng) / pre_haz_opp) : 0.0f;
        float ab = (post_ben_opp > 0) ? (float(post_ben_eng) / post_ben_opp) : 0.0f;
        float ah = (post_haz_opp > 0) ? (float(post_haz_eng) / post_haz_opp) : 0.0f;
        m.pre_shift_bvh = pb - ph;
        m.post_shift_bvh = ab - ah;
    }

    m.n_interrupt_events = n_res_events;
    if (n_res_events > 0) {
        m.cos_during_int = static_cast<float>(sum_int_cos / n_res_events);
        m.cos_post_res = static_cast<float>(sum_post_cos / n_res_events);
        m.resumption_gain = m.cos_post_res - m.cos_during_int;
        m.resumption_spec = static_cast<float>(sum_post_spec / n_res_events);
    }
    m.final_digest = org.state_digest();
    return m;
}

// Run GRU_ONLINE comparator with identical world & causal fork protocol
RootMetrics run_gru_arm(uint64_t seed, int T_total = 4000, int shift_tick = -1) {
    RootMetrics m;
    m.seed = seed;
    m.arm = "GRU_ONLINE";

    WorldConfig wcfg;
    wcfg.shift_tick = shift_tick;
    MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    GruOnlineAgent gru;
    gru.init(wcfg.d_in, 64, wcfg.n_sites, seed * 2654435761ULL + 31ULL);

    // Observatory templates for GRU resumption measurement
    std::vector<std::vector<float>> tmpl(wcfg.n_sites);
    for (int k = 0; k < wcfg.n_sites; ++k) {
        GruOnlineAgent tmp = gru;
        std::vector<float> stim(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i) stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        for (int t = 0; t < 6; ++t) tmp.step(stim.data(), 0.0f, true, true);
        tmpl[k] = tmp.h;
    }

    int quiet_ticks = 0, abstain_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0, late_haz_opp = 0, late_haz_eng = 0;
    int pre_ben_opp = 0, pre_ben_eng = 0, pre_haz_opp = 0, pre_haz_eng = 0;
    int post_ben_opp = 0, post_ben_eng = 0, post_haz_opp = 0, post_haz_eng = 0;
    int track_site = -1, int_active = 0, post_int = -1, cur_cnt = 0;
    float cur_sum = 0.0f, cur_peak = 0.0f, cur_other = 0.0f;
    double sum_int = 0.0, sum_post = 0.0, sum_spec = 0.0;
    int n_res = 0;
    int quiet_streak = 0;
    bool forked = false;
    int prev_action = -1;

    for (int t = 0; t < T_total; ++t) {
        WorldStepOutput wo = world.step(prev_action);
        const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        OrganismStepInfo oi = gru.step(sp, wo.h_phys, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        if (oi.action < 0) abstain_ticks++;
        prev_action = oi.action;

        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0 && world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++; else late_haz_opp++;
                if (shift_tick > 0 && t < shift_tick) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) pre_ben_opp++; else pre_haz_opp++;
                } else if (shift_tick > 0 && t >= shift_tick + 1500) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) post_ben_opp++; else post_haz_opp++;
                }
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++; else late_haz_eng++;
                if (shift_tick > 0 && t < shift_tick) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) pre_ben_eng++; else pre_haz_eng++;
                } else if (shift_tick > 0 && t >= shift_tick + 1500) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) post_ben_eng++; else post_haz_eng++;
                }
            }
        }

        if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
            track_site = wo.active_site_hint; int_active = 0; post_int = -1; cur_sum = 0; cur_cnt = 0;
        } else if (wo.event_kind == 2 && track_site >= 0) {
            int_active++;
            if (int_active >= 4) { cur_sum += vec_cos(gru.h, tmpl[track_site]); cur_cnt++; }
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
                    float c = vec_cos(gru.h, tmpl[track_site]);
                    if (c > cur_peak) {
                        cur_peak = c;
                        float bo = 0;
                        for (int j = 0; j < wcfg.n_sites; ++j) if (j != track_site) bo = std::max(bo, vec_cos(gru.h, tmpl[j]));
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

        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 && quiet_streak >= 3 && vec_norm(gru.h) > 0.25f) {
            forked = true; m.fork_eligible = 1; m.fork_tick = t;
            int target_s = 0;
            for (int k = 0; k < wcfg.n_sites; ++k) if (wo.open_mask & (1 << k)) { target_s = k; break; }
            m.fork_target_site = target_s;

            GruOnlineAgent b_i = gru, b_v = gru, b_s = gru;
            MicrocosmWorld w_i = world, w_v = world, w_s = world;
            float delta = b_v.apply_selective_displacement(gru.nh / 2);
            float d_sham = b_s.apply_matched_sham(delta, seed ^ 0x5A17ULL);
            m.fork_delta_interv = delta;
            m.fork_delta_sham = d_sham;
            GruOnlineAgent b_y = b_v;

            int ai = prev_action, av = prev_action, as = prev_action;
            int fi = -1, fv = -1, fs = -1;
            float eiv = 0, eis = 0;
            for (int dt = 0; dt < 70; ++dt) {
                WorldStepOutput wi = w_i.step(ai), wv = w_v.step(av), ws = w_s.step(as);
                const float* si = (wi.has_exog || wi.has_conseq) ? wi.sens.data() : nullptr;
                const float* sv = (wv.has_exog || wv.has_conseq) ? wv.sens.data() : nullptr;
                const float* ss = (ws.has_exog || ws.has_conseq) ? ws.sens.data() : nullptr;
                ai = b_i.step(si, wi.h_phys, false, false).action;
                av = b_v.step(sv, wv.h_phys, false, false).action;
                as = b_s.step(ss, ws.h_phys, false, false).action;
                b_y.step(si, wi.h_phys, false, true);
                if (fi < 0 && ai >= 0) fi = ai;
                if (fv < 0 && av >= 0) fv = av;
                if (fs < 0 && as >= 0) fs = as;
                float div2 = (wi.h_phys - wv.h_phys) * (wi.h_phys - wv.h_phys);
                float dis2 = (wi.h_phys - ws.h_phys) * (wi.h_phys - ws.h_phys);
                for (int k = 0; k < wcfg.d_in; ++k) {
                    div2 += (wi.sens[k] - wv.sens[k]) * (wi.sens[k] - wv.sens[k]);
                    dis2 += (wi.sens[k] - ws.sens[k]) * (wi.sens[k] - ws.sens[k]);
                }
                eiv += std::sqrt(div2); eis += std::sqrt(dis2);
            }
            m.choice_div_interv = (fi != fv) ? 1.0f : 0.0f;
            m.choice_div_sham   = (fi != fs) ? 1.0f : 0.0f;
            m.exp_div_interv = eiv; m.exp_div_sham = eis;

            float vi, vv, vs, vy, ri, rv, rs, ry;
            std::vector<float> rpi, rpv, rps, rpy;
            std::vector<float> cue(wcfg.d_in, 0.0f);
            for (int k = 0; k < wcfg.d_in; ++k) cue[k] = 0.85f * world.precursor_vec[target_s][k] + 0.35f * world.site_vec[target_s][k];
            diagnostic_washout_and_probe(b_i, cue, vi, rpi, ri);
            diagnostic_washout_and_probe(b_v, cue, vv, rpv, rv);
            diagnostic_washout_and_probe(b_s, cue, vs, rps, rs);
            diagnostic_washout_and_probe(b_y, cue, vy, rpy, ry);
            m.washout_resid = std::max({ri, rv, rs, ry});
            m.durable_val_diff_interv = std::fabs(vi - vv);
            m.durable_val_diff_sham   = std::fabs(vi - vs);
            float rep_iv2 = 0.0f, rep_is2 = 0.0f;
            for (size_t idx = 0; idx < rpi.size(); ++idx) {
                float a = rpi[idx] - rpv[idx], b = rpi[idx] - rps[idx];
                rep_iv2 += a * a; rep_is2 += b * b;
            }
            m.durable_rep_diff_interv = std::sqrt(rep_iv2);
            m.durable_rep_diff_sham   = std::sqrt(rep_is2);
            m.exposure_mediated_val   = std::fabs(vy - vv);
            m.state_conditioned_val   = std::fabs(vi - vy);

            float hvi, hvv, hvs, hvy, hr;
            std::vector<float> hri, hrv, hrs, hry;
            diagnostic_washout_and_probe(b_i, world.holdout_vec[target_s], hvi, hri, hr);
            diagnostic_washout_and_probe(b_v, world.holdout_vec[target_s], hvv, hrv, hr);
            diagnostic_washout_and_probe(b_s, world.holdout_vec[target_s], hvs, hrs, hr);
            diagnostic_washout_and_probe(b_y, world.holdout_vec[target_s], hvy, hry, hr);
            m.holdout_val_diff_interv   = std::fabs(hvi - hvv);
            m.holdout_val_diff_sham     = std::fabs(hvi - hvs);
            m.exposure_mediated_holdout = std::fabs(hvy - hvv);
            m.state_conditioned_holdout = std::fabs(hvi - hvy);
        }
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / T_total;
    m.abstain_frac = static_cast<float>(abstain_ticks) / T_total;
    m.total_engagements = world.total_engagements;
    m.total_hits = world.total_hits;
    m.hit_rate = (world.total_engagements > 0) ? (float(world.total_hits) / world.total_engagements) : 0.0f;
    float ben_r = (late_ben_opp > 0) ? (float(late_ben_eng) / late_ben_opp) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (float(late_haz_eng) / late_haz_opp) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    if (shift_tick > 0) {
        float pb = (pre_ben_opp > 0) ? (float(pre_ben_eng) / pre_ben_opp) : 0.0f;
        float ph = (pre_haz_opp > 0) ? (float(pre_haz_eng) / pre_haz_opp) : 0.0f;
        float ab = (post_ben_opp > 0) ? (float(post_ben_eng) / post_ben_opp) : 0.0f;
        float ah = (post_haz_opp > 0) ? (float(post_haz_eng) / post_haz_opp) : 0.0f;
        m.pre_shift_bvh = pb - ph;
        m.post_shift_bvh = ab - ah;
    }
    m.n_interrupt_events = n_res;
    if (n_res > 0) {
        m.cos_during_int = static_cast<float>(sum_int / n_res);
        m.cos_post_res = static_cast<float>(sum_post / n_res);
        m.resumption_gain = m.cos_post_res - m.cos_during_int;
        m.resumption_spec = static_cast<float>(sum_spec / n_res);
    }
    return m;
}

// Run LP_EXPLORER or RANDOM_DRIFT comparator in identical MicrocosmWorld
template <typename AgentT>
RootMetrics run_simple_comparator(uint64_t seed, const std::string& arm_name, int T_total = 4000, int shift_tick = -1) {
    RootMetrics m;
    m.seed = seed;
    m.arm = arm_name;
    WorldConfig wcfg;
    wcfg.shift_tick = shift_tick;
    MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);
    AgentT ag;
    ag.init(wcfg.d_in, wcfg.n_sites, seed * 2654435761ULL + 31ULL);

    int quiet_ticks = 0, abstain_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0, late_haz_opp = 0, late_haz_eng = 0;
    int pre_ben_opp = 0, pre_ben_eng = 0, pre_haz_opp = 0, pre_haz_eng = 0;
    int post_ben_opp = 0, post_ben_eng = 0, post_haz_opp = 0, post_haz_eng = 0;
    int prev_action = -1;
    for (int t = 0; t < T_total; ++t) {
        WorldStepOutput wo = world.step(prev_action);
        const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        OrganismStepInfo oi = ag.step(sp, wo.h_phys, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        if (oi.action < 0) abstain_ticks++;
        prev_action = oi.action;
        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0 && world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++; else late_haz_opp++;
                if (shift_tick > 0 && t < shift_tick) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) pre_ben_opp++; else pre_haz_opp++;
                } else if (shift_tick > 0 && t >= shift_tick + 1500) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) post_ben_opp++; else post_haz_opp++;
                }
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++; else late_haz_eng++;
                if (shift_tick > 0 && t < shift_tick) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) pre_ben_eng++; else pre_haz_eng++;
                } else if (shift_tick > 0 && t >= shift_tick + 1500) {
                    if (world.phys_val[wo.active_site_hint] > 0.0f) post_ben_eng++; else post_haz_eng++;
                }
            }
        }
    }
    m.quiet_frac = static_cast<float>(quiet_ticks) / T_total;
    m.abstain_frac = static_cast<float>(abstain_ticks) / T_total;
    m.total_engagements = world.total_engagements;
    m.total_hits = world.total_hits;
    m.hit_rate = (world.total_engagements > 0) ? (float(world.total_hits) / world.total_engagements) : 0.0f;
    float ben_r = (late_ben_opp > 0) ? (float(late_ben_eng) / late_ben_opp) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (float(late_haz_eng) / late_haz_opp) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    if (shift_tick > 0) {
        float pb = (pre_ben_opp > 0) ? (float(pre_ben_eng) / pre_ben_opp) : 0.0f;
        float ph = (pre_haz_opp > 0) ? (float(pre_haz_eng) / pre_haz_opp) : 0.0f;
        float ab = (post_ben_opp > 0) ? (float(post_ben_eng) / post_ben_opp) : 0.0f;
        float ah = (post_haz_opp > 0) ? (float(post_haz_eng) / post_haz_opp) : 0.0f;
        m.pre_shift_bvh = pb - ph;
        m.post_shift_bvh = ab - ah;
    }
    return m;
}

std::string json_root(const RootMetrics& m) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(6);
    o << "{\"seed\":" << m.seed
      << ",\"arm\":\"" << m.arm << "\""
      << ",\"finite_ok\":" << (m.finite_ok ? "true" : "false")
      << ",\"quiet_frac\":" << m.quiet_frac
      << ",\"abstain_frac\":" << m.abstain_frac
      << ",\"total_engagements\":" << m.total_engagements
      << ",\"total_hits\":" << m.total_hits
      << ",\"hit_rate\":" << m.hit_rate
      << ",\"ben_vs_haz_gap\":" << m.ben_vs_haz_gap
      << ",\"n_interrupt_events\":" << m.n_interrupt_events
      << ",\"cos_during_int\":" << m.cos_during_int
      << ",\"cos_post_res\":" << m.cos_post_res
      << ",\"resumption_gain\":" << m.resumption_gain
      << ",\"resumption_spec\":" << m.resumption_spec
      << ",\"fork_eligible\":" << m.fork_eligible
      << ",\"fork_tick\":" << m.fork_tick
      << ",\"fork_target_site\":" << m.fork_target_site
      << ",\"fork_ad_norm_diff\":" << m.fork_ad_norm_diff
      << ",\"fork_sham_norm_diff\":" << m.fork_sham_norm_diff
      << ",\"fork_delta_interv\":" << m.fork_delta_interv
      << ",\"fork_delta_sham\":" << m.fork_delta_sham
      << ",\"choice_div_interv\":" << m.choice_div_interv
      << ",\"choice_div_sham\":" << m.choice_div_sham
      << ",\"exp_div_interv\":" << m.exp_div_interv
      << ",\"exp_div_sham\":" << m.exp_div_sham
      << ",\"washout_resid\":" << m.washout_resid
      << ",\"durable_val_diff_interv\":" << m.durable_val_diff_interv
      << ",\"durable_val_diff_sham\":" << m.durable_val_diff_sham
      << ",\"durable_rep_diff_interv\":" << m.durable_rep_diff_interv
      << ",\"durable_rep_diff_sham\":" << m.durable_rep_diff_sham
      << ",\"holdout_val_diff_interv\":" << m.holdout_val_diff_interv
      << ",\"holdout_val_diff_sham\":" << m.holdout_val_diff_sham
      << ",\"exposure_mediated_val\":" << m.exposure_mediated_val
      << ",\"state_conditioned_val\":" << m.state_conditioned_val
      << ",\"exposure_mediated_holdout\":" << m.exposure_mediated_holdout
      << ",\"state_conditioned_holdout\":" << m.state_conditioned_holdout
      << ",\"wo_val_diff_interv\":" << m.wo_val_diff_interv
      << ",\"wo_val_diff_sham\":" << m.wo_val_diff_sham
      << ",\"wo_holdout_diff_interv\":" << m.wo_holdout_diff_interv
      << ",\"wo_holdout_diff_sham\":" << m.wo_holdout_diff_sham
      << ",\"wo_exposure_val\":" << m.wo_exposure_val
      << ",\"wo_state_val\":" << m.wo_state_val
      << ",\"pre_shift_bvh\":" << m.pre_shift_bvh
      << ",\"post_shift_bvh\":" << m.post_shift_bvh
      << ",\"long_horizon_val_diff\":" << m.long_horizon_val_diff
      << ",\"final_digest\":\"" << std::hex << m.final_digest << std::dec << "\"}";
    return o.str();
}

void print_arm_summary(const std::string& arm, const std::vector<RootMetrics>& rows) {
    auto mean = [&](auto fn) {
        double s = 0; for (const auto& r : rows) s += fn(r);
        return rows.empty() ? 0.0 : s / rows.size();
    };
    auto maxv = [&](auto fn) {
        double mx = 0; for (const auto& r : rows) mx = std::max(mx, static_cast<double>(fn(r)));
        return mx;
    };
    int elig = 0;
    for (const auto& r : rows) elig += r.fork_eligible;
    std::cout << std::left << std::setw(16) << arm
              << " n=" << std::setw(2) << rows.size()
              << " QT=" << std::fixed << std::setprecision(3) << mean([](const auto& r){ return r.quiet_frac; })
              << " BvH=" << std::showpos << mean([](const auto& r){ return r.ben_vs_haz_gap; }) << std::noshowpos
              << " RES=" << std::showpos << mean([](const auto& r){ return r.resumption_gain; }) << std::noshowpos
              << " CH=" << mean([](const auto& r){ return r.choice_div_interv; }) << "/" << mean([](const auto& r){ return r.choice_div_sham; })
              << " DV=" << std::setprecision(4) << mean([](const auto& r){ return r.durable_val_diff_interv; }) << "/" << mean([](const auto& r){ return r.durable_val_diff_sham; })
              << " WO=" << mean([](const auto& r){ return r.wo_val_diff_interv; }) << "/" << mean([](const auto& r){ return r.wo_val_diff_sham; })
              << " WHO=" << mean([](const auto& r){ return r.wo_holdout_diff_interv; }) << "/" << mean([](const auto& r){ return r.wo_holdout_diff_sham; })
              << " WEx/St=" << mean([](const auto& r){ return r.wo_exposure_val; }) << "/" << mean([](const auto& r){ return r.wo_state_val; })
              << " maxWR=" << std::setprecision(4) << maxv([](const auto& r){ return r.washout_resid; })
              << " Pre/Post=" << std::setprecision(2) << std::showpos << mean([](const auto& r){ return r.pre_shift_bvh; }) << "/" << mean([](const auto& r){ return r.post_shift_bvh; }) << std::noshowpos
              << "\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "discover";
    uint64_t seed_start = 219101;
    int n_seeds = 4;
    int T_total = 4000;
    int t_mid = 2000;
    int shift_tick = -1;
    int threads = 8;
    std::string out_path = "";
    std::string ckpt_path = "";
    std::string host_label = "local";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) T_total = std::stoi(argv[++i]);
        else if (a == "--t-mid" && i + 1 < argc) t_mid = std::stoi(argv[++i]);
        else if (a == "--shift-tick" && i + 1 < argc) shift_tick = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host_label = argv[++i];
    }

    // Separate-OS-process checkpoint verification modes
    if (mode == "ckpt_save" || mode == "ckpt_resume" || mode == "ckpt_uninterrupted") {
        OrganismConfig ocfg;
        WorldConfig wcfg;
        SC13Organism org;
        MicrocosmWorld world;
        int start_t = 0, end_t = T_total;

        if (mode == "ckpt_resume") {
            if (!load_joint_snapshot(ckpt_path, org, world)) {
                std::cerr << "ERROR: failed to load snapshot " << ckpt_path << "\n";
                return 1;
            }
            start_t = world.tick;
        } else {
            world.init(wcfg, seed_start * 1315423911ULL + 17ULL);
            org.init(ocfg, seed_start * 2654435761ULL + 31ULL);
            if (mode == "ckpt_save") end_t = t_mid;
        }

        int prev_act = org.last_action;
        for (int t = start_t; t < end_t; ++t) {
            WorldStepOutput wo = world.step(prev_act);
            const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
            OrganismStepInfo oi = org.step(sp, wo.h_phys, false, false);
            prev_act = oi.action;
        }
        if (mode == "ckpt_save") {
            if (!save_joint_snapshot(ckpt_path, org, world)) {
                std::cerr << "ERROR: failed to save snapshot " << ckpt_path << "\n";
                return 1;
            }
        }
        std::cout << "{\"mode\":\"" << mode << "\",\"seed\":" << seed_start
                  << ",\"tick\":" << world.tick
                  << ",\"total_engagements\":" << world.total_engagements
                  << ",\"total_hits\":" << world.total_hits
                  << ",\"mu_val\":" << std::fixed << std::setprecision(8) << org.mu_val
                  << ",\"mu_int\":" << org.mu_int
                  << ",\"digest\":\"" << std::hex << org.state_digest() << std::dec << "\"}\n";
        return 0;
    }

    // Instrumentation side-effect check: Observatory ON vs OFF
    if (mode == "trace_check") {
        OrganismConfig ocfg;
        RootMetrics m_off = run_sc13_arm(seed_start, "SC13_FULL", ocfg, T_total, shift_tick, nullptr);
        Observatory obs;
        obs.enabled = true;
        RootMetrics m_on = run_sc13_arm(seed_start, "SC13_FULL", ocfg, T_total, shift_tick, &obs);
        bool exact = (m_off.final_digest == m_on.final_digest &&
                      m_off.total_engagements == m_on.total_engagements &&
                      m_off.total_hits == m_on.total_hits);
        std::cout << "{\"mode\":\"trace_check\",\"seed\":" << seed_start
                  << ",\"records\":" << obs.records.size()
                  << ",\"digest_off\":\"" << std::hex << m_off.final_digest << "\""
                  << ",\"digest_on\":\"" << m_on.final_digest << std::dec << "\""
                  << ",\"exact_zero_diff\":" << (exact ? "true" : "false") << "}\n";
        return exact ? 0 : 2;
    }

    // Export compact observatory trace for representative trajectory inspection
    if (mode == "export_trace") {
        OrganismConfig ocfg;
        Observatory obs;
        obs.enabled = true;
        RootMetrics m = run_sc13_arm(seed_start, "SC13_FULL", ocfg, T_total, shift_tick, &obs);
        std::ofstream f(out_path);
        for (const auto& r : obs.records) {
            f << "{\"t\":" << r.tick << ",\"ev\":" << r.event_kind
              << ",\"om\":" << r.open_mask << ",\"act\":" << r.action
              << ",\"hp\":" << std::fixed << std::setprecision(4) << r.h_phys
              << ",\"sm\":" << r.s_mean << ",\"dm\":" << r.d_mean
              << ",\"uf\":" << r.u_fac_mean << ",\"pe\":" << r.pred_error
              << ",\"vr\":" << r.val_readout << ",\"mv\":" << r.mu_val
              << ",\"mi\":" << r.mu_int << ",\"pd\":" << r.plast_delta << "}\n";
        }
        std::cout << "Exported " << obs.records.size() << " trace ticks to " << out_path
                  << " (fork_tick=" << m.fork_tick << ")\n";
        return 0;
    }

    // Main Suite (discover / sealed)
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> arm_names = {
        "SC13_FULL",
        "NO_RECIPROCAL",
        "NO_FACILITATION",
        "NO_SILENT_PLAST",
        "NO_MUSHROOM",
        "GRU_ONLINE",
        "LP_EXPLORER",
        "RANDOM_DRIFT"
    };

    struct Job { int arm_idx; int seed_idx; uint64_t seed; };
    std::vector<Job> jobs;
    for (int a = 0; a < static_cast<int>(arm_names.size()); ++a) {
        for (int s = 0; s < n_seeds; ++s) {
            jobs.push_back({a, s, seed_start + static_cast<uint64_t>(s)});
        }
    }

    std::vector<std::vector<RootMetrics>> results(arm_names.size(), std::vector<RootMetrics>(n_seeds));
    std::mutex mtx;
    size_t next_job = 0;

    auto worker = [&]() {
        while (true) {
            Job j;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (next_job >= jobs.size()) break;
                j = jobs[next_job++];
            }
            const std::string& an = arm_names[j.arm_idx];
            RootMetrics r;
            if (an == "SC13_FULL") {
                OrganismConfig c;
                r = run_sc13_arm(j.seed, an, c, T_total, shift_tick);
            } else if (an == "NO_RECIPROCAL") {
                OrganismConfig c; c.enable_reciprocal = false;
                r = run_sc13_arm(j.seed, an, c, T_total, shift_tick);
            } else if (an == "NO_FACILITATION") {
                OrganismConfig c; c.enable_facilitation = false;
                r = run_sc13_arm(j.seed, an, c, T_total, shift_tick);
            } else if (an == "NO_SILENT_PLAST") {
                OrganismConfig c; c.enable_silent_plast = false;
                r = run_sc13_arm(j.seed, an, c, T_total, shift_tick);
            } else if (an == "NO_MUSHROOM") {
                OrganismConfig c; c.enable_mushroom = false;
                r = run_sc13_arm(j.seed, an, c, T_total, shift_tick);
            } else if (an == "GRU_ONLINE") {
                r = run_gru_arm(j.seed, T_total, shift_tick);
            } else if (an == "LP_EXPLORER") {
                r = run_simple_comparator<LpExplorerAgent>(j.seed, an, T_total, shift_tick);
            } else if (an == "RANDOM_DRIFT") {
                r = run_simple_comparator<RandomDriftAgent>(j.seed, an, T_total, shift_tick);
            }
            results[j.arm_idx][j.seed_idx] = r;
        }
    };

    int n_th = std::max(1, std::min(threads, static_cast<int>(jobs.size())));
    std::vector<std::thread> pool;
    for (int i = 0; i < n_th; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== SO-13 Laboratory Organism (" << mode << ", host=" << host_label
              << ", seeds=" << seed_start << ".." << (seed_start + n_seeds - 1)
              << ", T=" << T_total << ", wall=" << std::fixed << std::setprecision(2) << wall_s << "s) ===\n";
    for (size_t a = 0; a < arm_names.size(); ++a) {
        print_arm_summary(arm_names[a], results[a]);
    }

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream f(out_path);
        f << "{\n  \"mode\":\"" << mode << "\",\n"
          << "  \"host\":\"" << host_label << "\",\n"
          << "  \"seed_start\":" << seed_start << ",\n"
          << "  \"n_seeds\":" << n_seeds << ",\n"
          << "  \"ticks\":" << T_total << ",\n"
          << "  \"wall_sec\":" << std::fixed << std::setprecision(3) << wall_s << ",\n"
          << "  \"roots\":[\n";
        bool first = true;
        for (size_t a = 0; a < arm_names.size(); ++a) {
            for (int s = 0; s < n_seeds; ++s) {
                if (!first) f << ",\n";
                first = false;
                f << "    " << json_root(results[a][s]);
            }
        }
        f << "\n  ]\n}\n";
    }
    return 0;
}
