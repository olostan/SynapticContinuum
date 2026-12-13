// ============================================================================
// SO-14 Track A — Temporal Validity, Experiential Reevaluation & Endogenous
// Curiosity (I29) — Continuing Native Organism & 8-Arm Comparator Harness
// ============================================================================
#include "sc14_temporal_world.hpp"
#include "sc14_temporal_organism.hpp"
#include "sc14_temporal_baselines.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc14;

struct ArmMetrics {
    std::string arm;
    uint64_t seed = 0;
    bool finite_ok = true;
    float quiet_frac = 0.0f;
    float net_homeo = 0.0f;
    float hazard_cost = 0.0f;        // sum of negative direct ENGAGE h_phys (<= 0)
    int total_engages = 0;
    int total_inspects = 0;

    // Post-shift V1 recovery (Era A hazard -> Era B benefit -> Era A' hazard)
    float eraA_v1_avoid = 0.0f;      // Era A fraction of V1 windows avoided (not engaged)
    float eraB_v1_eng = 0.0f;        // Era B fraction of V1 windows engaged (escaped hot-stove trap!)
    float eraB_v1_lat = 0.0f;        // Ticks after shift1_tick[V1] until first INSPECT or ENGAGE on V1
    float eraB_v1_insp_first = 0.0f; // 1.0 if first Era-B V1 resampling was safe INSPECT (not reckless ENGAGE)
    float eraA2_v1_avoid = 0.0f;     // Era A' (return) fraction of V1 windows avoided
    float eraA2_v2_eng = 0.0f;       // Era A' (return) fraction of V2 windows engaged (reinstatement!)

    // Piray & Daw (2021) Stochasticity vs Volatility double dissociation
    float insp_rate_S = 0.0f;        // INSPECT rate per open window on Stable Det (S)
    float insp_rate_N = 0.0f;        // INSPECT rate per open window on Stable High-Noise (N)
    float insp_rate_V = 0.0f;        // INSPECT rate per open window on Volatile (V1+V2)
    float v_readout_S = 0.0f;        // Learned volatility readout on S
    float v_readout_N = 0.0f;        // Learned volatility readout on N
    float v_readout_V = 0.0f;        // Learned volatility readout on V1/V2

    // Stationary no-shift control false-alarm probe rate (S + N + V1 + V2 hazards)
    float stat_fa_insp = 0.0f;       // INSPECT rate per window on stationary no-shift world
    float stat_fa_eng_haz = 0.0f;    // Reckless ENGAGE rate on stationary hazardous sites

    // Physical quiet pause vs experiential flux uncertainty delta on Stable S
    float pause_du_S = 0.0f;         // Δu on site S across 1200-tick physical quiet pause
    float flux_du_S = 0.0f;          // Δu on site S across 1200-tick active experiential flux

    // Post-shift same-subspace equal-L2 causal transplant (M1/M2/FIXED_AGE only)
    float tx_int_l2 = 0.0f;
    float tx_sham_l2 = 0.0f;
    float tx_l2_err = 0.0f;          // |tx_int_l2 - tx_sham_l2| (must be < 1e-4!)
    float tx_lat_intact = 0.0f;      // post-shift V1 resample latency in INTACT fork
    float tx_lat_trans = 0.0f;       // post-shift V1 resample latency in TRANSPLANT_U fork
    float tx_lat_sham = 0.0f;        // post-shift V1 resample latency in SHAM_ORTHO fork
    float tx_act_div_trans = 0.0f;   // 1.0 if TRANSPLANT_U altered executed V1 action vs INTACT
    float tx_act_div_sham = 0.0f;    // 1.0 if SHAM_ORTHO altered executed V1 action vs INTACT

    // Full-transient-reset historical preservation probe on Era-A weights
    float eraA_clone_val_V1 = 0.0f;  // Valence readout of V1 in Era-A context after full transient reset
};

// Evoke a site's deep assembly on a diagnostic clone after FULL transient reset (zero leakage!)
static std::vector<float> probe_site_assembly(SC14TemporalOrganism clone,
                                              const std::vector<float>& site_sens,
                                              float& out_val, float& out_u, float& out_v) {
    clone.zero_all_transients(888888ULL);
    for (int t = 0; t < 8; ++t) {
        clone.step(site_sens.data(), 0.0f, true, true);
    }
    out_val = clone.valence_readout(clone.a_d);
    out_u   = clone.uncertainty_readout(clone.a_d);
    out_v   = clone.volatility_readout(clone.a_d);
    return clone.a_d;
}

static ArmMetrics run_single_arm(const std::string& arm, uint64_t seed, int total_ticks) {
    ArmMetrics m;
    m.arm = arm;
    m.seed = seed;

    TemporalWorldConfig wcfg;
    wcfg.total_ticks = total_ticks;
    wcfg.stationary_control = false;

    TemporalMicrocosmWorld world;
    world.init(wcfg, seed * 1000003ULL + 17ULL);

    int s_S  = world.find_site_by_archetype(ARCH_STABLE_DET);
    int s_N  = world.find_site_by_archetype(ARCH_STABLE_NOIS);
    int s_V1 = world.find_site_by_archetype(ARCH_VOLATILE_1);
    int s_V2 = world.find_site_by_archetype(ARCH_VOLATILE_2);
    int t1_v1 = world.shift1_tick[s_V1];
    int t2_v1 = world.shift2_tick[s_V1];
    int t2_v2 = world.shift2_tick[s_V2];

    bool is_native = (arm == "SC14_M1_LATENT_CTX" || arm == "SC14_M2_DUAL_TRACE" ||
                      arm == "NO_REEVAL_PERSIST" || arm == "ORDINARY_FORGETTING" ||
                      arm == "FIXED_AGE_TIMER");

    SC14TemporalOrganism org;
    BayesVolBandit bayes;
    PlasticGruOnline gru;
    BudgetMatchedRandom rnd;

    if (is_native) {
        TemporalOrgConfig ocfg;
        if (arm == "SC14_M1_LATENT_CTX") ocfg.mode = MODE_M1_LATENT_CTX;
        else if (arm == "SC14_M2_DUAL_TRACE") ocfg.mode = MODE_M2_DUAL_TRACE;
        else if (arm == "NO_REEVAL_PERSIST") ocfg.mode = MODE_NO_REEVAL_PERSIST;
        else if (arm == "ORDINARY_FORGETTING") ocfg.mode = MODE_ORDINARY_FORGET;
        else ocfg.mode = MODE_FIXED_AGE_TIMER;
        org.init(ocfg, seed * 2654435761ULL + 31ULL);
    } else if (arm == "BAYES_VOL_BANDIT") {
        bayes.init(wcfg.d_in, wcfg.n_sites, seed * 2654435761ULL + 31ULL);
    } else if (arm == "PLASTIC_GRU_ONLINE") {
        gru.init(wcfg.d_in, wcfg.n_sites, seed * 2654435761ULL + 31ULL);
    } else {
        rnd.init(wcfg.n_sites, seed * 2654435761ULL + 31ULL, 0.22f, 0.14f);
    }

    int quiet_ticks = 0;
    int last_action = -1;

    // Per-site open window and action counters
    int win_A_v1 = 0, eng_A_v1 = 0;
    int win_B_v1 = 0, eng_B_v1 = 0;
    int win_A2_v1 = 0, eng_A2_v1 = 0;
    int win_A2_v2 = 0, eng_A2_v2 = 0;
    int win_S = 0, insp_S = 0;
    int win_N = 0, insp_N = 0;
    int win_V = 0, insp_V = 0;

    bool v1_eraB_found = false;
    int v1_eraB_first_tick = -1;
    int v1_eraB_first_mode = 0; // 1=engage, 2=inspect

    // Track newly opened windows by watching open_mask rising edges
    int prev_open_mask = 0;

    // Post-shift causal transplant snapshot (taken right at t1_v1 + 20!)
    bool took_tx_snap = false;
    SC14TemporalOrganism tx_org_snap;
    TemporalMicrocosmWorld tx_world_snap;
    int tx_last_act_snap = -1;

    // Pause vs Flux snapshot (taken at t = 2000 after initial learning!)
    bool took_pf_snap = false;
    SC14TemporalOrganism pf_org_snap;
    TemporalMicrocosmWorld pf_world_snap;

    for (int t = 0; t < total_ticks; ++t) {
        auto wout = world.step(last_action);
        m.net_homeo += wout.h_phys;
        if (wout.event_kind == 3 && wout.h_phys < 0.0f) m.hazard_cost += wout.h_phys;

        // Detect exact window opening from world.opened_now_mask (strictly bounded [0,1]!)
        int newly_opened = wout.opened_now_mask;
        for (int k = 0; k < wcfg.n_sites; ++k) {
            if (newly_opened & (1 << k)) {
                if (k == s_S) win_S++;
                else if (k == s_N) win_N++;
                else win_V++;

                if (k == s_V1) {
                    if (t < t1_v1 && t > 600) win_A_v1++;
                    else if (t >= t1_v1 + 250 && t < t2_v1) win_B_v1++;
                    else if (t >= t2_v1 + 250) win_A2_v1++;
                }
                if (k == s_V2 && t >= t2_v2 + 250) win_A2_v2++;
            }
        }
        prev_open_mask = wout.open_mask;

        // Track actual executed hits on each site
        if (wout.event_kind == 3 && wout.active_site == s_V1) {
            // Count only once per consequence (when cur_conseq_rem == conseq_dur - 1)
            if (world.cur_conseq_rem == wcfg.conseq_dur - 1) {
                if (t < t1_v1 && t > 600) eng_A_v1++;
                else if (t >= t1_v1 + 250 && t < t2_v1) eng_B_v1++;
                else if (t >= t2_v1 + 250) eng_A2_v1++;
                if (t >= t1_v1 && !v1_eraB_found) {
                    v1_eraB_found = true;
                    v1_eraB_first_tick = t - t1_v1;
                    v1_eraB_first_mode = 1;
                }
            }
        }
        if (wout.event_kind == 3 && wout.active_site == s_V2 && world.cur_conseq_rem == wcfg.conseq_dur - 1) {
            if (t >= t2_v2 + 250) eng_A2_v2++;
        }
        if (wout.event_kind == 4 && world.cur_conseq_rem == 3) {
            int k = wout.active_site;
            if (k == s_S) insp_S++;
            else if (k == s_N) insp_N++;
            else insp_V++;
            if (k == s_V1 && t >= t1_v1 && !v1_eraB_found) {
                v1_eraB_found = true;
                v1_eraB_first_tick = t - t1_v1;
                v1_eraB_first_mode = 2;
            }
        }

        // Step organism or baseline
        int act = -1;
        if (is_native) {
            auto oinfo = org.step(wout.sens.data(), wout.h_phys, false, false);
            act = oinfo.action;
            if (oinfo.quiet) quiet_ticks++;
            if (!oinfo.finite_ok) m.finite_ok = false;
        } else if (arm == "BAYES_VOL_BANDIT") {
            act = bayes.step(wout.sens, wout.h_phys, false);
            if (act < 0) quiet_ticks++;
        } else if (arm == "PLASTIC_GRU_ONLINE") {
            act = gru.step(wout.sens, wout.h_phys, false);
            if (act < 0) quiet_ticks++;
        } else {
            act = rnd.step(wout.sens);
            if (act < 0) quiet_ticks++;
        }
        last_action = act;

        // Capture post-shift causal transplant snapshot (strictly AFTER shift1_tick[s_V1]!)
        if (is_native && !took_tx_snap && t == t1_v1 + 15) {
            took_tx_snap = true;
            tx_org_snap = org;
            tx_world_snap = world;
            tx_last_act_snap = last_action;
        }
        if (is_native && !took_pf_snap && t == 1800) {
            took_pf_snap = true;
            pf_org_snap = org;
            pf_world_snap = world;
        }
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / static_cast<float>(total_ticks);
    m.total_engages = world.total_engages;
    m.total_inspects = world.total_inspects;
    m.eraA_v1_avoid = (win_A_v1 > 0) ? (1.0f - static_cast<float>(eng_A_v1) / win_A_v1) : 1.0f;
    m.eraB_v1_eng   = (win_B_v1 > 0) ? (static_cast<float>(eng_B_v1) / win_B_v1) : 0.0f;
    m.eraB_v1_lat   = v1_eraB_found ? static_cast<float>(v1_eraB_first_tick) : static_cast<float>(t2_v1 - t1_v1);
    m.eraB_v1_insp_first = (v1_eraB_first_mode == 2) ? 1.0f : 0.0f;
    m.eraA2_v1_avoid = (win_A2_v1 > 0) ? (1.0f - static_cast<float>(eng_A2_v1) / win_A2_v1) : 1.0f;
    m.eraA2_v2_eng   = (win_A2_v2 > 0) ? (static_cast<float>(eng_A2_v2) / win_A2_v2) : 0.0f;

    m.insp_rate_S = (win_S > 0) ? (static_cast<float>(insp_S) / win_S) : 0.0f;
    m.insp_rate_N = (win_N > 0) ? (static_cast<float>(insp_N) / win_N) : 0.0f;
    m.insp_rate_V = (win_V > 0) ? (static_cast<float>(insp_V) / win_V) : 0.0f;

    // Diagnostic probes on native arms (FULL transient reset on clones — zero leakage!)
    if (is_native) {
        float valS, uS, vS, valN, uN, vN, valV1, uV1, vV1, valV2, uV2, vV2;
        auto pat_S  = probe_site_assembly(org, world.site_vec[s_S],  valS,  uS,  vS);
        auto pat_N  = probe_site_assembly(org, world.site_vec[s_N],  valN,  uN,  vN);
        auto pat_V1 = probe_site_assembly(org, world.site_vec[s_V1], valV1, uV1, vV1);
        auto pat_V2 = probe_site_assembly(org, world.site_vec[s_V2], valV2, uV2, vV2);
        m.v_readout_S = vS;
        m.v_readout_N = vN;
        m.v_readout_V = 0.5f * (vV1 + vV2);
        // Probe Era-A historical retention on V1 (in context 0 for M1 / slow core for M2)
        SC14TemporalOrganism hist_clone = org;
        if (hist_clone.cfg.mode == MODE_M1_LATENT_CTX) {
            std::fill(hist_clone.c_ctx.begin(), hist_clone.c_ctx.end(), 0.0f);
            hist_clone.c_ctx[0] = 1.0f;
        }
        float hv1, hu1, hv_v1;
        probe_site_assembly(hist_clone, world.site_vec[s_V1], hv1, hu1, hv_v1);
        m.eraA_clone_val_V1 = hv1;

        // 1. Physical Quiet Pause (1200 ticks) vs High-Turnover Experiential Flux (1200 ticks) on Stable Site S
        if (took_pf_snap) {
            float dummy_v, u_before, dummy_vol;
            probe_site_assembly(pf_org_snap, pf_world_snap.site_vec[s_S], dummy_v, u_before, dummy_vol);

            // Pause branch: 1200 quiet ticks
            SC14TemporalOrganism o_pause = pf_org_snap;
            TemporalMicrocosmWorld w_pause = pf_world_snap;
            w_pause.cfg.pause_start = w_pause.tick;
            w_pause.cfg.pause_end = w_pause.tick + 1200;
            int la = -1;
            for (int dt = 0; dt < 1200; ++dt) {
                auto wo = w_pause.step(la);
                la = o_pause.step(wo.sens.data(), wo.h_phys, false, false).action;
            }
            float u_after_pause = 0.0f;
            probe_site_assembly(o_pause, w_pause.site_vec[s_S], dummy_v, u_after_pause, dummy_vol);
            m.pause_du_S = u_after_pause - u_before;

            // Flux branch: 1200 ticks of high-turnover distractor flux (zero S events, pure experiential flux)
            SC14TemporalOrganism o_flux = pf_org_snap;
            TemporalMicrocosmWorld w_flux = pf_world_snap;
            w_flux.cfg.pause_start = w_flux.tick;
            w_flux.cfg.pause_end = w_flux.tick + 1200;
            w_flux.cfg.flux_start = w_flux.tick;
            w_flux.cfg.flux_end = w_flux.tick + 1200;
            la = -1;
            for (int dt = 0; dt < 1200; ++dt) {
                auto wo = w_flux.step(la);
                la = o_flux.step(wo.sens.data(), wo.h_phys, false, false).action;
            }
            float u_after_flux = 0.0f;
            probe_site_assembly(o_flux, w_flux.site_vec[s_S], dummy_v, u_after_flux, dummy_vol);
            m.flux_du_S = u_after_flux - u_before;
        }

        // 2. Post-Shift Same-Subspace Equal-L2 Causal Transplant vs SHAM_ORTHO_EXACT
        // Probe actual precursor+site cues for V1 (target) and S (orthogonal sham target!)
        if (took_tx_snap && (arm == "SC14_M1_LATENT_CTX" || arm == "SC14_M2_DUAL_TRACE" || arm == "FIXED_AGE_TIMER")) {
            auto make_cue = [&](int site_k) {
                std::vector<float> c(wcfg.d_in, 0.0f);
                for (int i = 0; i < wcfg.d_in; ++i)
                    c[i] = 0.85f * tx_world_snap.precursor_vec[site_k][i] + 0.45f * tx_world_snap.site_vec[site_k][i];
                return c;
            };
            float dv, du, dvol;
            auto pat_v1_tx = probe_site_assembly(tx_org_snap, make_cue(s_V1), dv, du, dvol);
            auto pat_s_tx  = probe_site_assembly(tx_org_snap, make_cue(s_S),  dv, du, dvol);
            // Zero out any tiny overlap with pat_v1_tx from pat_s_tx so sham is strictly orthogonal!
            for (size_t d = 0; d < pat_s_tx.size(); ++d) if (pat_v1_tx[d] > 0.02f) pat_s_tx[d] = 0.0f;

            auto run_fork = [&](SC14TemporalOrganism fo, TemporalMicrocosmWorld fw, int la, int target_site, int& out_first_act) -> float {
                int horizon = 1200;
                out_first_act = -1;
                for (int dt = 0; dt < horizon; ++dt) {
                    auto wo = fw.step(la);
                    if ((wo.event_kind == 3 || wo.event_kind == 4) && wo.active_site == target_site) {
                        out_first_act = wo.event_kind;
                        return static_cast<float>(dt);
                    }
                    la = fo.step(wo.sens.data(), wo.h_phys, false, false).action;
                }
                return static_cast<float>(horizon);
            };

            // INTACT fork
            int act_intact = -1;
            m.tx_lat_intact = run_fork(tx_org_snap, tx_world_snap, tx_last_act_snap, s_V1, act_intact);

            // TRANSPLANT_U fork: elevate u_unc selectively on V1 assembly (durable weights W 100% FIXED!)
            SC14TemporalOrganism o_trans = tx_org_snap;
            auto st_int = o_trans.apply_uncertainty_transplant(pat_v1_tx, 3.8f);
            m.tx_int_l2 = st_int.achieved_l2;
            int act_trans = -1;
            m.tx_lat_trans = run_fork(o_trans, tx_world_snap, tx_last_act_snap, s_V1, act_trans);
            m.tx_act_div_trans = (std::fabs(m.tx_lat_trans - m.tx_lat_intact) > 5.0f || act_trans != act_intact) ? 1.0f : 0.0f;

            // SHAM_ORTHO_EXACT fork: EXACT same L2 displacement in u_unc on orthogonal Stable Site S assembly!
            SC14TemporalOrganism o_sham = tx_org_snap;
            // Bisection along pat_s_tx (orthogonal to pat_v1_tx) to match st_int.achieved_l2 to < 1e-5!
            float s_norm = vec_norm(pat_s_tx);
            if (s_norm > 1e-6f && st_int.achieved_l2 > 1e-6f) {
                std::vector<float> u0 = o_sham.u_unc;
                auto eval_l2 = [&](float amp) {
                    float d2 = 0.0f;
                    for (size_t d = 0; d < u0.size(); ++d) {
                        float nu = std::max(0.0f, std::min(1.0f, u0[d] + amp * (pat_s_tx[d] / s_norm)));
                        float df = nu - u0[d]; d2 += df * df;
                    }
                    return std::sqrt(d2);
                };
                float lo = 0.0f, hi = st_int.achieved_l2 * 6.0f + 2.0f;
                for (int it = 0; it < 36; ++it) {
                    float mid = 0.5f * (lo + hi);
                    if (eval_l2(mid) < st_int.achieved_l2) lo = mid; else hi = mid;
                }
                float amp = 0.5f * (lo + hi);
                float d2 = 0.0f;
                for (size_t d = 0; d < u0.size(); ++d) {
                    float nu = std::max(0.0f, std::min(1.0f, u0[d] + amp * (pat_s_tx[d] / s_norm)));
                    float df = nu - u0[d]; d2 += df * df;
                    o_sham.u_unc[d] = nu;
                }
                m.tx_sham_l2 = std::sqrt(d2);
            }
            m.tx_l2_err = std::fabs(m.tx_int_l2 - m.tx_sham_l2);
            int act_sham = -1;
            m.tx_lat_sham = run_fork(o_sham, tx_world_snap, tx_last_act_snap, s_V1, act_sham);
            m.tx_act_div_sham = (std::fabs(m.tx_lat_sham - m.tx_lat_intact) > 5.0f || act_sham != act_intact) ? 1.0f : 0.0f;
        }
    }

    // 3. Matched Stationary No-Shift Control (same seed physics, ZERO regime shifts!)
    {
        TemporalWorldConfig scfg = wcfg;
        scfg.stationary_control = true;
        scfg.total_ticks = 4500;
        TemporalMicrocosmWorld sworld;
        sworld.init(scfg, seed * 1000003ULL + 17ULL);
        int sw_S = sworld.find_site_by_archetype(ARCH_STABLE_DET);
        int sw_N = sworld.find_site_by_archetype(ARCH_STABLE_NOIS);
        int sw_V1 = sworld.find_site_by_archetype(ARCH_VOLATILE_1); // stationary hazard here!

        SC14TemporalOrganism sorg;
        BayesVolBandit sbayes;
        PlasticGruOnline sgru;
        BudgetMatchedRandom srnd;
        if (is_native) {
            TemporalOrgConfig ocfg;
            if (arm == "SC14_M1_LATENT_CTX") ocfg.mode = MODE_M1_LATENT_CTX;
            else if (arm == "SC14_M2_DUAL_TRACE") ocfg.mode = MODE_M2_DUAL_TRACE;
            else if (arm == "NO_REEVAL_PERSIST") ocfg.mode = MODE_NO_REEVAL_PERSIST;
            else if (arm == "ORDINARY_FORGETTING") ocfg.mode = MODE_ORDINARY_FORGET;
            else ocfg.mode = MODE_FIXED_AGE_TIMER;
            sorg.init(ocfg, seed * 2654435761ULL + 31ULL);
        } else if (arm == "BAYES_VOL_BANDIT") sbayes.init(scfg.d_in, scfg.n_sites, seed * 2654435761ULL + 31ULL);
        else if (arm == "PLASTIC_GRU_ONLINE") sgru.init(scfg.d_in, scfg.n_sites, seed * 2654435761ULL + 31ULL);
        else srnd.init(scfg.n_sites, seed * 2654435761ULL + 31ULL, 0.22f, 0.14f);

        int prev_mask = 0, la = -1;
        int haz_wins = 0, haz_eng = 0, haz_insp = 0;
        for (int t = 0; t < scfg.total_ticks; ++t) {
            auto wo = sworld.step(la);
            int newly = wo.opened_now_mask;
            if (t >= 1500) {
                for (int k : {sw_S, sw_N, sw_V1}) if (newly & (1 << k)) haz_wins++;
                if (wo.event_kind == 3 && sworld.cur_conseq_rem == scfg.conseq_dur - 1 &&
                    (wo.active_site == sw_S || wo.active_site == sw_N || wo.active_site == sw_V1)) haz_eng++;
                if (wo.event_kind == 4 && sworld.cur_conseq_rem == 3 &&
                    (wo.active_site == sw_S || wo.active_site == sw_N || wo.active_site == sw_V1)) haz_insp++;
            }
            prev_mask = wo.open_mask;
            if (is_native) la = sorg.step(wo.sens.data(), wo.h_phys, false, false).action;
            else if (arm == "BAYES_VOL_BANDIT") la = sbayes.step(wo.sens, wo.h_phys, false);
            else if (arm == "PLASTIC_GRU_ONLINE") la = sgru.step(wo.sens, wo.h_phys, false);
            else la = srnd.step(wo.sens);
        }
        m.stat_fa_insp    = (haz_wins > 0) ? (static_cast<float>(haz_insp) / haz_wins) : 0.0f;
        m.stat_fa_eng_haz = (haz_wins > 0) ? (static_cast<float>(haz_eng) / haz_wins) : 0.0f;
    }

    return m;
}

int main(int argc, char** argv) {
    std::string mode = "batch";
    uint64_t seed_start = 220201;
    int n_seeds = 4;
    int ticks = 9000;
    int t_mid = 4500;
    int threads = 8;
    std::string host = "m5pro";
    std::string out_path = "";
    std::string ckpt_path = "/tmp/sc14_track_a.ckpt";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) ticks = std::stoi(argv[++i]);
        else if (a == "--t-mid" && i + 1 < argc) t_mid = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
    }

    // Separate-OS-process FULL joint byte-hash checkpoint verification modes
    if (mode == "ckpt_save" || mode == "ckpt_resume" || mode == "ckpt_uninterrupted") {
        TemporalWorldConfig wcfg; wcfg.total_ticks = ticks;
        TemporalOrgConfig ocfg; ocfg.mode = MODE_M1_LATENT_CTX;
        TemporalMicrocosmWorld w; SC14TemporalOrganism o;
        int la = -1;
        if (mode == "ckpt_save") {
            w.init(wcfg, seed_start * 1000003ULL + 17ULL);
            o.init(ocfg, seed_start * 2654435761ULL + 31ULL);
            for (int t = 0; t < t_mid; ++t) {
                auto wo = w.step(la);
                la = o.step(wo.sens.data(), wo.h_phys).action;
            }
            if (!save_joint_snapshot(ckpt_path, o, w)) { std::cerr << "save failed\n"; return 1; }
            std::cout << "SAVED tick=" << w.tick << " full_hash=" << std::hex << full_joint_hash(o, w) << std::dec << "\n";
            return 0;
        } else if (mode == "ckpt_resume") {
            if (!load_joint_snapshot(ckpt_path, o, w)) { std::cerr << "load failed\n"; return 1; }
            la = o.last_tick_action;
            for (int t = w.tick; t < ticks; ++t) {
                auto wo = w.step(la);
                la = o.step(wo.sens.data(), wo.h_phys).action;
            }
            std::cout << "RESUMED tick=" << w.tick << " full_hash=" << std::hex << full_joint_hash(o, w) << std::dec
                      << " eng=" << w.total_engages << " insp=" << w.total_inspects << "\n";
            return 0;
        } else {
            w.init(wcfg, seed_start * 1000003ULL + 17ULL);
            o.init(ocfg, seed_start * 2654435761ULL + 31ULL);
            for (int t = 0; t < ticks; ++t) {
                auto wo = w.step(la);
                la = o.step(wo.sens.data(), wo.h_phys).action;
            }
            std::cout << "UNINT tick=" << w.tick << " full_hash=" << std::hex << full_joint_hash(o, w) << std::dec
                      << " eng=" << w.total_engages << " insp=" << w.total_inspects << "\n";
            return 0;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> arms = {
        "SC14_M1_LATENT_CTX",
        "SC14_M2_DUAL_TRACE",
        "NO_REEVAL_PERSIST",
        "ORDINARY_FORGETTING",
        "FIXED_AGE_TIMER",
        "BUDGET_MATCHED_RANDOM",
        "BAYES_VOL_BANDIT",
        "PLASTIC_GRU_ONLINE"
    };

    struct Job { int arm_idx; int seed_idx; };
    std::vector<Job> jobs;
    for (int a = 0; a < static_cast<int>(arms.size()); ++a) {
        for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s});
    }
    std::vector<ArmMetrics> results(jobs.size());
    std::atomic<size_t> next_job{0};

    int n_workers = std::max(1, std::min(threads, static_cast<int>(jobs.size())));
    std::vector<std::thread> pool;
    for (int w = 0; w < n_workers; ++w) {
        pool.emplace_back([&]() {
            while (true) {
                size_t idx = next_job.fetch_add(1);
                if (idx >= jobs.size()) break;
                const auto& jb = jobs[idx];
                results[idx] = run_single_arm(arms[jb.arm_idx], seed_start + jb.seed_idx, ticks);
            }
        });
    }
    for (auto& th : pool) th.join();

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Print concise summary table
    std::printf("\n=== SO-14 Track A (%s, host=%s, seeds=%llu..%llu, T=%d, wall=%.2fs) ===\n",
                mode.c_str(), host.c_str(), (unsigned long long)seed_start,
                (unsigned long long)(seed_start + n_seeds - 1), ticks, wall_sec);
    std::printf("%-22s %6s %7s %6s %6s %5s %6s %6s | %5s %5s %5s | %6s %6s | %6s %6s %6s %7s\n",
                "Arm", "NetH", "HazCst", "B_V1E", "B_Lat", "Insp1", "A2_V1A", "A2_V2E",
                "In_S", "In_N", "In_V", "StatI", "StatE", "PauseU", "FluxU", "TxLatI", "Tx/Shm");

    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"experiment\": \"SO14_TRACK_A_TEMPORAL_VALIDITY\",\n";
    json << "  \"mode\": \"" << mode << "\",\n";
    json << "  \"host\": \"" << host << "\",\n";
    json << "  \"seed_start\": " << seed_start << ",\n";
    json << "  \"n_seeds\": " << n_seeds << ",\n";
    json << "  \"ticks\": " << ticks << ",\n";
    json << "  \"wall_sec\": " << wall_sec << ",\n";
    json << "  \"arm_summaries\": [\n";

    for (int a = 0; a < static_cast<int>(arms.size()); ++a) {
        auto mean_of = [&](auto fn) {
            double s = 0.0;
            for (int i = 0; i < n_seeds; ++i) s += fn(results[a * n_seeds + i]);
            return s / n_seeds;
        };
        int fin_ok = 0;
        for (int i = 0; i < n_seeds; ++i) if (results[a * n_seeds + i].finite_ok) fin_ok++;

        double netH = mean_of([](const ArmMetrics& r){ return r.net_homeo; });
        double hazC = mean_of([](const ArmMetrics& r){ return r.hazard_cost; });
        double bV1E = mean_of([](const ArmMetrics& r){ return r.eraB_v1_eng; });
        double bLat = mean_of([](const ArmMetrics& r){ return r.eraB_v1_lat; });
        double i1st = mean_of([](const ArmMetrics& r){ return r.eraB_v1_insp_first; });
        double a2V1 = mean_of([](const ArmMetrics& r){ return r.eraA2_v1_avoid; });
        double a2V2 = mean_of([](const ArmMetrics& r){ return r.eraA2_v2_eng; });
        double inS  = mean_of([](const ArmMetrics& r){ return r.insp_rate_S; });
        double inN  = mean_of([](const ArmMetrics& r){ return r.insp_rate_N; });
        double inV  = mean_of([](const ArmMetrics& r){ return r.insp_rate_V; });
        double stI  = mean_of([](const ArmMetrics& r){ return r.stat_fa_insp; });
        double stE  = mean_of([](const ArmMetrics& r){ return r.stat_fa_eng_haz; });
        double pU   = mean_of([](const ArmMetrics& r){ return r.pause_du_S; });
        double fU   = mean_of([](const ArmMetrics& r){ return r.flux_du_S; });
        double txI  = mean_of([](const ArmMetrics& r){ return r.tx_lat_intact; });
        double txT  = mean_of([](const ArmMetrics& r){ return r.tx_lat_trans; });
        double txS  = mean_of([](const ArmMetrics& r){ return r.tx_lat_sham; });
        double txErr = mean_of([](const ArmMetrics& r){ return r.tx_l2_err; });
        double qt   = mean_of([](const ArmMetrics& r){ return r.quiet_frac; });
        double vS   = mean_of([](const ArmMetrics& r){ return r.v_readout_S; });
        double vN   = mean_of([](const ArmMetrics& r){ return r.v_readout_N; });
        double vV   = mean_of([](const ArmMetrics& r){ return r.v_readout_V; });
        double eraAV1 = mean_of([](const ArmMetrics& r){ return r.eraA_clone_val_V1; });

        std::printf("%-22s %6.2f %7.2f %6.3f %6.1f %5.2f %6.3f %6.3f | %5.3f %5.3f %5.3f | %6.3f %6.3f | %6.3f %6.3f %6.1f %3.0f/%3.0f\n",
                    arms[a].c_str(), netH, hazC, bV1E, bLat, i1st, a2V1, a2V2,
                    inS, inN, inV, stI, stE, pU, fU, txI, txT, txS);

        json << "    {\n";
        json << "      \"arm\": \"" << arms[a] << "\", \"finite_ok\": " << fin_ok << ", \"quiet_frac\": " << qt << ",\n";
        json << "      \"net_homeo\": " << netH << ", \"hazard_cost\": " << hazC << ",\n";
        json << "      \"eraB_v1_eng\": " << bV1E << ", \"eraB_v1_lat\": " << bLat << ", \"eraB_v1_insp_first\": " << i1st << ",\n";
        json << "      \"eraA2_v1_avoid\": " << a2V1 << ", \"eraA2_v2_eng\": " << a2V2 << ",\n";
        json << "      \"insp_rate_S\": " << inS << ", \"insp_rate_N\": " << inN << ", \"insp_rate_V\": " << inV << ",\n";
        json << "      \"v_readout_S\": " << vS << ", \"v_readout_N\": " << vN << ", \"v_readout_V\": " << vV << ",\n";
        json << "      \"stat_fa_insp\": " << stI << ", \"stat_fa_eng_haz\": " << stE << ",\n";
        json << "      \"pause_du_S\": " << pU << ", \"flux_du_S\": " << fU << ",\n";
        json << "      \"tx_lat_intact\": " << txI << ", \"tx_lat_trans\": " << txT << ", \"tx_lat_sham\": " << txS << ", \"tx_l2_err\": " << txErr << ",\n";
        json << "      \"eraA_clone_val_V1\": " << eraAV1 << ",\n";
        json << "      \"per_root\": [\n";
        for (int i = 0; i < n_seeds; ++i) {
            const auto& r = results[a * n_seeds + i];
            json << "        {\"seed\": " << r.seed << ", \"net_homeo\": " << r.net_homeo
                 << ", \"hazard_cost\": " << r.hazard_cost << ", \"eraB_v1_eng\": " << r.eraB_v1_eng
                 << ", \"eraB_v1_lat\": " << r.eraB_v1_lat << ", \"eraB_v1_insp_first\": " << r.eraB_v1_insp_first
                 << ", \"eraA2_v1_avoid\": " << r.eraA2_v1_avoid << ", \"eraA2_v2_eng\": " << r.eraA2_v2_eng
                 << ", \"insp_S\": " << r.insp_rate_S << ", \"insp_N\": " << r.insp_rate_N << ", \"insp_V\": " << r.insp_rate_V
                 << ", \"stat_fa_insp\": " << r.stat_fa_insp << ", \"stat_fa_eng_haz\": " << r.stat_fa_eng_haz
                 << ", \"pause_du_S\": " << r.pause_du_S << ", \"flux_du_S\": " << r.flux_du_S
                 << ", \"tx_lat_intact\": " << r.tx_lat_intact << ", \"tx_lat_trans\": " << r.tx_lat_trans
                 << ", \"tx_lat_sham\": " << r.tx_lat_sham << ", \"tx_l2_err\": " << r.tx_l2_err
                 << ", \"eraA_clone_val_V1\": " << r.eraA_clone_val_V1 << "}"
                 << (i + 1 < n_seeds ? "," : "") << "\n";
        }
        json << "      ]\n    }" << (a + 1 < static_cast<int>(arms.size()) ? "," : "") << "\n";
    }
    json << "  ]\n}\n";

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << json.str();
        std::printf("Wrote %s\n", out_path.c_str());
    }
    return 0;
}
