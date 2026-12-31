// Campaign 14 — "The First Childhood" Causal Sibling, Recurrent Comparator, Inquiry & Capacity Suite
// Runs 4 matched-seed evaluations on Continuum-F v3:
//   E1a/E1b: Deterministic sibling contrasts (FULL_V3 vs NO_SILENCE vs PASSIVE_ONLY vs NO_RETRO_ABLAT)
//            testing silence transfer-assisted learning (E1a) and selective pre-return retro splits (E1b)
//   E2: Streaming evaluation vs OnlineGRU64 (28,928p) & OnlineLinearSSM64 (12,416p) comparators
//       (Orchard reversal = prequential; Riverbank last-80 = replay target-blind; Clearing/Meadow/Riverbank cov = oracle branch-coverage)
//   E3: Harness-mediated source-feedback loop (snapshot-derived inquiry proposal, refractory, source credibility)
//   E4: Opt-in experimental slot-recycling consolidation (disabled by default in MediumConfig) vs Fail-Closed

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_baselines.hpp"
#include "../worlds/cf_childhood_world.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace cf;

static int drain_sil(ContinuumF& m, int max_r, float passive_dt = 1.0f) {
    int rr = 0;
    for (int r = 0; r < max_r; ++r) {
        if (m.step_endogenous() == 0) break;
        rr++;
        if ((r % 20) == 19 && passive_dt > 0.0f) m.observe_physical_time(passive_dt);
    }
    return rr;
}

static void feed_stream(ContinuumF& m, const std::vector<StreamStep>& ep) {
    m.mark_stream_break();
    for (const auto& st : ep) {
        if (st.new_ep) m.mark_stream_break();
        m.observe_stream(st.z.v);
    }
}

static double eval_probe_cov_mse(const HostSnapshot& h, const std::vector<Obs64>& ps) {
    double s = 0.0;
    for (const auto& p : ps) s += PassiveObservatory::best_fiber_err2_ro(h, p.x.v, p.y.v) / (double)D;
    return s / (double)ps.size();
}

static double eval_probe_both_mse(const HostSnapshot& h, const std::vector<Obs64>& pos, const std::vector<Obs64>& neg) {
    return std::max(eval_probe_cov_mse(h, pos), eval_probe_cov_mse(h, neg));
}

struct E1SeedResult {
    int full_retro_twins = 0, nosil_retro_twins = 0, pass_retro_twins = 0, noretro_retro_twins = 0;
    double full_pre_mse = 0, nosil_pre_mse = 0, pass_pre_mse = 0, noretro_pre_mse = 0;
    double full_post_mse = 0, nosil_post_mse = 0, pass_post_mse = 0, noretro_post_mse = 0;
    double full_lens_cos = 0, nosil_lens_cos = 0, noretro_lens_cos = 0;
    int full_confirmed_grounded = 0;
    int false_canyon_twins = 0, false_clearing_twins = 0;
    int sil_rounds = 0;
};

static E1SeedResult run_e1_seed(uint32_t seed) {
    E1SeedResult r;
    LivingValleyWorld w;
    w.build(seed, 0.03f); // imperfect Riverbank-Meadow conjugacy (damping mismatch = 0.03!)

    MediumConfig cfg;
    cfg.K = 512; cfg.seed = seed;
    MediumConfig cfg_noretro = cfg;
    cfg_noretro.enable_retro_silence = false;

    // 4 matched-prefix siblings: identical birth seed & identical open experience!
    ContinuumF m_full(cfg), m_nosil(cfg), m_pass(cfg), m_noretro(cfg_noretro);

    auto feed_all = [&](const std::vector<StreamStep>& ep) {
        feed_stream(m_full, ep);
        feed_stream(m_nosil, ep);
        feed_stream(m_pass, ep);
        feed_stream(m_noretro, ep);
    };

    // Open childhood: Meadow Early -> Clearing -> Canyon (Noisy TV) -> Riverbank (Contradiction)
    feed_all(w.ep_meadow_early);
    feed_all(w.ep_clearing);
    feed_all(w.ep_canyon_noisy);
    feed_all(w.ep_river_contra);

    // Closed Silence Period (ONLY m_full and m_noretro run endogenous silence; m_pass gets passive time only!)
    r.sil_rounds = drain_sil(m_full, 1200, 1.0f);
    drain_sil(m_noretro, 1200, 1.0f);
    m_pass.observe_physical_time((float)(r.sil_rounds / 20));

    // Measure PRE-RETURN Meadow state (ZERO new Meadow observations since Era 1!)
    HostSnapshot sf = m_full.snapshot_ro();
    HostSnapshot sn = m_nosil.snapshot_ro();
    HostSnapshot sp = m_pass.snapshot_ro();
    HostSnapshot sr = m_noretro.snapshot_ro();

    auto count_locale_twins = [&](const HostSnapshot& h, const Vec64& c, bool retro_only) {
        int cnt = 0;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] == ROLE_FIBER_TWIN && vec_dist2(c.v, &h.center[k * D]) < 12.0f) {
                if (!retro_only || h.grounded[k] == 0) cnt++;
            }
        }
        return cnt;
    };
    auto best_meadow_lens_cos = [&](const HostSnapshot& h) {
        double best = 0.0;
        for (int k = 0; k < h.K; ++k) {
            if ((h.role[k] == ROLE_EMPIRICAL || h.role[k] == ROLE_FIBER_TWIN) &&
                vec_dist2(w.c_meadow.v, &h.center[k * D]) < 12.0f && h.lens_w[k] > 0.1f) {
                double c = std::fabs(vec_dot(&h.lens_q[k * D], w.v_meadow.v));
                if (c > best) best = c;
            }
        }
        return best;
    };

    r.full_retro_twins    = count_locale_twins(sf, w.c_meadow, true);
    r.nosil_retro_twins   = count_locale_twins(sn, w.c_meadow, true);
    r.pass_retro_twins    = count_locale_twins(sp, w.c_meadow, true);
    r.noretro_retro_twins = count_locale_twins(sr, w.c_meadow, true);
    r.false_canyon_twins   = count_locale_twins(sf, w.c_canyon, false);
    r.false_clearing_twins = count_locale_twins(sf, w.c_clearing, false);

    r.full_lens_cos    = best_meadow_lens_cos(sf);
    r.nosil_lens_cos   = best_meadow_lens_cos(sn);
    r.noretro_lens_cos = best_meadow_lens_cos(sr);

    r.full_pre_mse    = eval_probe_both_mse(sf, w.probe_meadow_pos, w.probe_meadow_neg);
    r.nosil_pre_mse   = eval_probe_both_mse(sn, w.probe_meadow_pos, w.probe_meadow_neg);
    r.pass_pre_mse    = eval_probe_both_mse(sp, w.probe_meadow_pos, w.probe_meadow_neg);
    r.noretro_pre_mse = eval_probe_both_mse(sr, w.probe_meadow_pos, w.probe_meadow_neg);

    // Now RETURN to Meadow (120 steps) -> does retrospective hypothesis get empirically confirmed (grounded 0->1)?
    feed_all(w.ep_meadow_return);
    HostSnapshot sf2 = m_full.snapshot_ro();
    HostSnapshot sn2 = m_nosil.snapshot_ro();
    HostSnapshot sp2 = m_pass.snapshot_ro();
    HostSnapshot sr2 = m_noretro.snapshot_ro();

    r.full_post_mse    = eval_probe_both_mse(sf2, w.probe_meadow_pos, w.probe_meadow_neg);
    r.nosil_post_mse   = eval_probe_both_mse(sn2, w.probe_meadow_pos, w.probe_meadow_neg);
    r.pass_post_mse    = eval_probe_both_mse(sp2, w.probe_meadow_pos, w.probe_meadow_neg);
    r.noretro_post_mse = eval_probe_both_mse(sr2, w.probe_meadow_pos, w.probe_meadow_neg);

    for (int k = 0; k < sf2.K; ++k) {
        if (sf2.role[k] == ROLE_FIBER_TWIN && sf2.grounded[k] == 1 &&
            vec_dist2(w.c_meadow.v, &sf2.center[k * D]) < 12.0f) r.full_confirmed_grounded++;
    }
    return r;
}

struct E2SeedResult {
    // Streaming evaluation metrics (Orchard prequential, Riverbank replay target-blind, Clearing/Riverbank/Meadow oracle cov)
    double cf_clear_ret = 0, gru_clear_ret = 0, ssm_clear_ret = 0;
    double cf_river_prosp = 0, gru_river_prosp = 0, ssm_river_prosp = 0;
    double cf_river_cov = 0, gru_river_cov = 0, ssm_river_cov = 0;
    double cf_orch_rev_prosp = 0, gru_orch_rev_prosp = 0, ssm_orch_rev_prosp = 0;
    double cf_meadow_ret_cov = 0, gru_meadow_ret_cov = 0, ssm_meadow_ret_cov = 0;
    int cf_valid_forecasts = 0, cf_total_forecasts = 0;
};

static E2SeedResult run_e2_seed(uint32_t seed) {
    E2SeedResult r;
    LivingValleyWorld w;
    w.build(seed + 1000, 0.03f);

    MediumConfig cfg;
    cfg.K = 512; cfg.seed = seed + 1000;
    ContinuumF cf_m(cfg);
    OnlineGRU64 gru(seed + 1000);
    OnlineLinearSSM64 ssm(seed + 1000);

    auto run_ep = [&](const std::vector<StreamStep>& ep, bool score_prosp,
                      double& cf_mse, double& gru_mse, double& ssm_mse) {
        cf_m.mark_stream_break(); gru.mark_stream_break(); ssm.mark_stream_break();
        double sc = 0, sg = 0, ss = 0;
        int cnt = 0, cf_cnt = 0;
        for (size_t t = 0; t < ep.size(); ++t) {
            if (ep[t].new_ep) { cf_m.mark_stream_break(); gru.mark_stream_break(); ssm.mark_stream_break(); }
            if (score_prosp && t > 0 && !ep[t].new_ep) {
                // SEAL prospective forecasts BEFORE revealing ep[t].z!
                HostSnapshot h = cf_m.snapshot_ro();
                ProspectiveForecast pf = PassiveObservatory::sealed_prospective_forecast_ro(h, ep[t - 1].z.v);
                float pg[D], ps[D];
                gru.forward_ro(ep[t - 1].z.v, pg);
                ssm.forward_ro(ep[t - 1].z.v, ps);
                if (pf.valid) { sc += vec_dist2(pf.pred_map, ep[t].z.v) / (double)D; cf_cnt++; }
                sg += vec_dist2(pg, ep[t].z.v) / (double)D;
                ss += vec_dist2(ps, ep[t].z.v) / (double)D;
                cnt++;
            }
            cf_m.observe_stream(ep[t].z.v);
            gru.observe_stream(ep[t].z.v);
            ssm.observe_stream(ep[t].z.v);
        }
        // Fail closed on missing CF forecasts (track valid/total counts and mark NaN!)
        if (cnt > 0) {
            r.cf_valid_forecasts += cf_cnt;
            r.cf_total_forecasts += cnt;
            cf_mse = (cf_cnt == cnt) ? (sc / cf_cnt) : std::numeric_limits<double>::quiet_NaN();
            gru_mse = sg / cnt;
            ssm_mse = ss / cnt;
        }
    };

    double d1, d2, d3;
    run_ep(w.ep_meadow_early, false, d1, d2, d3);
    run_ep(w.ep_clearing, false, d1, d2, d3);
    run_ep(w.ep_river_contra, false, d1, d2, d3);
    drain_sil(cf_m, 900, 1.0f);
    // Score target-blind replay prediction on last 80 steps of previously-trained ep_river_contra
    std::vector<StreamStep> river_tail(w.ep_river_contra.end() - 80, w.ep_river_contra.end());
    run_ep(river_tail, true, r.cf_river_prosp, r.gru_river_prosp, r.ssm_river_prosp);

    // Orchard initial + reversal (score prospective adaptation during reversal!)
    run_ep(w.ep_orchard_init, false, d1, d2, d3);
    run_ep(w.ep_orchard_rev, true, r.cf_orch_rev_prosp, r.gru_orch_rev_prosp, r.ssm_orch_rev_prosp);

    // Retention probes AFTER all intervening eras (catastrophic forgetting check!)
    HostSnapshot hf = cf_m.snapshot_ro();
    auto eval_single_model = [&](auto& model, const std::vector<Obs64>& ps) {
        double s = 0;
        for (const auto& p : ps) {
            float pred[D]; model.forward_ro(p.x.v, pred);
            s += vec_dist2(pred, p.y.v) / (double)D;
        }
        return s / (double)ps.size();
    };
    r.cf_clear_ret  = eval_probe_cov_mse(hf, w.probe_clearing);
    r.gru_clear_ret = eval_single_model(gru, w.probe_clearing);
    r.ssm_clear_ret = eval_single_model(ssm, w.probe_clearing);

    r.cf_river_cov  = eval_probe_both_mse(hf, w.probe_river_pos, w.probe_river_neg);
    r.gru_river_cov = std::max(eval_single_model(gru, w.probe_river_pos), eval_single_model(gru, w.probe_river_neg));
    r.ssm_river_cov = std::max(eval_single_model(ssm, w.probe_river_pos), eval_single_model(ssm, w.probe_river_neg));

    r.cf_meadow_ret_cov  = eval_probe_both_mse(hf, w.probe_meadow_pos, w.probe_meadow_neg);
    r.gru_meadow_ret_cov = std::max(eval_single_model(gru, w.probe_meadow_pos), eval_single_model(gru, w.probe_meadow_neg));
    r.ssm_meadow_ret_cov = std::max(eval_single_model(ssm, w.probe_meadow_pos), eval_single_model(ssm, w.probe_meadow_neg));
    return r;
}

struct E3SeedResult {
    int refrain_on_calm = 0;     // 1 if medium natively declines to query on consistent/noisy locales
    int active_on_contra = 0;    // 1 if medium natively emits inquiry on contradictory locale
    double query_align = 0.0;    // |cos(native_query_dir, v_river)|
    int unav_stopped_nag = 0;    // 1 if RESP_UNAVAILABLE raised refractory -> stopped querying while preserving doubt
    double cred_truthful = 0.0;  // learned credibility of truthful sensor (src 0)
    double cred_liar = 0.0;      // learned credibility of misleading source (src 2)
};

static E3SeedResult run_e3_seed(uint32_t seed) {
    E3SeedResult r;
    LivingValleyWorld w;
    w.build(seed + 2000, 0.03f);
    MediumConfig cfg;
    cfg.K = 256; cfg.seed = seed + 2000;
    ContinuumF m(cfg);

    // Phase A: calm Clearing + Noisy Canyon -> medium MUST refrain from querying!
    feed_stream(m, w.ep_clearing);
    feed_stream(m, w.ep_canyon_noisy);
    drain_sil(m, 300, 1.0f);
    NativeInquiry inq_calm = PassiveObservatory::extract_native_inquiry_ro(m.snapshot_ro());
    r.refrain_on_calm = (!inq_calm.active) ? 1 : 0;

    // Phase B: Riverbank contradiction -> medium MUST natively emit targeted inquiry!
    feed_stream(m, w.ep_river_contra);
    HostSnapshot sb = m.snapshot_ro();
    NativeInquiry inq_b = PassiveObservatory::extract_native_inquiry_ro(sb);
    r.active_on_contra = inq_b.active ? 1 : 0;
    if (inq_b.active) {
        r.query_align = std::fabs(vec_dot(inq_b.query_dir, w.v_river.v));
        // Fork 1: Unavailable sensor (src 1) -> must raise refractory and refrain while keeping doubt!
        std::string ck_inq = "/tmp/c14_e3_fork.cf01";
        m.save_checkpoint(ck_inq);
        ContinuumF m_unav(cfg);
        m_unav.load_checkpoint(ck_inq);
        m_unav.receive_inquiry_response(inq_b.chart_id, RESP_UNAVAILABLE, 0.0f, 1);
        m_unav.receive_inquiry_response(inq_b.chart_id, RESP_UNAVAILABLE, 0.0f, 1);
        HostSnapshot su = m_unav.snapshot_ro();
        NativeInquiry inq_after_u = PassiveObservatory::extract_native_inquiry_ro(su);
        r.unav_stopped_nag = (!inq_after_u.active && su.doubt[inq_b.chart_id] >= sb.doubt[inq_b.chart_id] - 1e-4f) ? 1 : 0;

        // Phase C: Interleave truthful sensor (src 0) and misleading source (src 2) followed by direct grounded outcome!
        std::mt19937 rng(seed + 2099);
        std::normal_distribution<float> nd(0.0f, 0.06f);
        for (int trial = 0; trial < 12; ++trial) {
            const Obs64& obs = (trial % 2 == 0) ? w.probe_river_pos[trial] : w.probe_river_neg[trial];
            HostSnapshot hcur = m.snapshot_ro();
            // Compute true scalar projection along native query_dir
            float y1[D], y2[D], mid[D], diff_y[D];
            PassiveObservatory::predict_chart_ro(hcur, inq_b.chart_id, obs.x.v, y1);
            PassiveObservatory::predict_chart_ro(hcur, inq_b.twin_id, obs.x.v, y2);
            for (int i = 0; i < D; ++i) { mid[i] = 0.5f * (y1[i] + y2[i]); diff_y[i] = obs.y.v[i] - mid[i]; }
            float true_proj = vec_dot(diff_y, inq_b.query_dir);
            if (trial % 2 == 0) {
                // Truthful sensor (src 0)
                m.receive_inquiry_response(inq_b.chart_id, RESP_VALUE, true_proj + nd(rng), 0);
            } else {
                // Misleading source (src 2) returns inverted sign!
                m.receive_inquiry_response(inq_b.chart_id, RESP_VALUE, -true_proj + nd(rng), 2);
            }
            // Direct grounded observation arrives -> verifies or disconfirms provisional claim!
            m.observe(obs.x.v, obs.y.v);
        }
        HostSnapshot sc = m.snapshot_ro();
        r.cred_truthful = sc.source_cred[0];
        r.cred_liar     = sc.source_cred[2];
    }
    return r;
}

// E1b: Direct Pre-Return Retrospective Reinterpretation Isolation (4 matched siblings!)
// Early A has subtle +-0.65 v1 event outcomes buried in orthogonal nuisance (norm ~1.76 -> stays unsplit!).
// Later B (imperfectly conjugated Q2, damping mismatch=0.03) has clear +-1.15 v2 contradiction.
// Closed silence -> isolates FULL_V3 (retro ON) vs NO_RETRO_ABLAT (bridge+lens ON, retro OFF)
// vs PASSIVE_ONLY (time only) vs NO_SILENCE — measured BEFORE ever revisiting A!
struct E1bSeedResult {
    int full_retro = 0, noretro_retro = 0, pass_retro = 0, nosil_retro = 0;
    double full_pre_mse = 0, noretro_pre_mse = 0, pass_pre_mse = 0, nosil_pre_mse = 0;
    double full_lens_cos = 0, noretro_lens_cos = 0;
};

static E1bSeedResult run_e1b_seed(uint32_t seed) {
    E1bSeedResult r;
    std::mt19937 rng(seed + 5000);
    Vec64 c1 = rand_unit_vec(rng), c2 = rand_unit_vec(rng);
    for (int i = 0; i < D; ++i) { c1.v[i] *= 4.5f; c2.v[i] *= 4.5f; }
    float Q16[D * 16], Q1[D * R], Q2[D * R];
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int c = 0; c < 16; ++c) {
        float v[D]; for (int j = 0; j < D; ++j) v[j] = nd(rng);
        for (int p = 0; p < c; ++p) {
            float dp = 0; for (int j = 0; j < D; ++j) dp += v[j] * Q16[j * 16 + p];
            for (int j = 0; j < D; ++j) v[j] -= dp * Q16[j * 16 + p];
        }
        float inv = 1.0f / (vec_norm(v) + 1e-8f);
        for (int j = 0; j < D; ++j) Q16[j * 16 + c] = v[j] * inv;
    }
    for (int i = 0; i < D; ++i) for (int j = 0; j < R; ++j) {
        Q1[i * R + j] = Q16[i * 16 + j]; Q2[i * R + j] = Q16[i * 16 + R + j];
    }
    WorldOp A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
    WorldOp A2 = make_op_on_basis(Q2, 0.82f, 0.88f, 0.89f); // imperfect conjugacy!
    Vec64 v1, v2;
    for (int i = 0; i < D; ++i) { v1.v[i] = Q1[i * R + 0]; v2.v[i] = Q2[i * R + 0]; }

    MediumConfig cfg; cfg.K = 128; cfg.seed = seed + 5000;
    MediumConfig cfg_nr = cfg; cfg_nr.enable_retro_silence = false;
    ContinuumF m_full(cfg), m_nr(cfg_nr), m_pass(cfg), m_nosil(cfg);

    for (int t = 0; t < 720; ++t) {
        Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, x, y;
        A1.apply(dx.v, dy.v);
        float sh = (t >= 560) ? ((t % 2) ? 0.65f : -0.65f) : 0.0f;
        Vec64 nuis = rand_gauss_vec(rng, (t >= 560) ? 0.22f : 0.03f);
        float p = vec_dot(nuis.v, v1.v);
        for (int i = 0; i < D; ++i) { x.v[i] = c1.v[i] + dx.v[i]; y.v[i] = c1.v[i] + dy.v[i] + sh * v1.v[i] + (nuis.v[i] - p * v1.v[i]); }
        m_full.observe(x.v, y.v); m_nr.observe(x.v, y.v); m_pass.observe(x.v, y.v); m_nosil.observe(x.v, y.v);
    }
    for (int t = 0; t < 780; ++t) {
        Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y;
        A2.apply(dx.v, dy.v);
        float sh = (t >= 560) ? (((t / 6) % 2) ? 1.15f : -1.15f) : 0.0f;
        for (int i = 0; i < D; ++i) { x.v[i] = c2.v[i] + dx.v[i]; y.v[i] = c2.v[i] + dy.v[i] + sh * v2.v[i] + eps.v[i]; }
        m_full.observe(x.v, y.v); m_nr.observe(x.v, y.v); m_pass.observe(x.v, y.v); m_nosil.observe(x.v, y.v);
    }

    int sr = drain_sil(m_full, 1200, 1.0f);
    drain_sil(m_nr, 1200, 1.0f);
    m_pass.observe_physical_time((float)(sr / 20));

    std::vector<Obs64> p_pos, p_neg;
    for (int t = 0; t < 48; ++t) {
        Vec64 dx = rand_gauss_vec(rng, 0.28f), dy; A1.apply(dx.v, dy.v);
        Obs64 op, on;
        for (int i = 0; i < D; ++i) {
            op.x.v[i] = c1.v[i] + dx.v[i]; on.x.v[i] = c1.v[i] + dx.v[i];
            op.y.v[i] = c1.v[i] + dy.v[i] + 0.65f * v1.v[i];
            on.y.v[i] = c1.v[i] + dy.v[i] - 0.65f * v1.v[i];
        }
        p_pos.push_back(op); p_neg.push_back(on);
    }
    HostSnapshot sf = m_full.snapshot_ro(), snr = m_nr.snapshot_ro(), sp = m_pass.snapshot_ro(), sns = m_nosil.snapshot_ro();
    auto cnt_ret = [&](const HostSnapshot& h) {
        int c = 0;
        for (int k = 0; k < h.K; ++k)
            if (h.role[k] == ROLE_FIBER_TWIN && h.grounded[k] == 0 && vec_dist2(c1.v, &h.center[k * D]) < 12.0f) c++;
        return c;
    };
    auto best_cos = [&](const HostSnapshot& h) {
        double b = 0;
        for (int k = 0; k < h.K; ++k)
            if ((h.role[k] == ROLE_EMPIRICAL || h.role[k] == ROLE_FIBER_TWIN) && vec_dist2(c1.v, &h.center[k * D]) < 12.0f && h.lens_w[k] > 0.1f)
                b = std::max(b, (double)std::fabs(vec_dot(&h.lens_q[k * D], v1.v)));
        return b;
    };
    r.full_retro = cnt_ret(sf); r.noretro_retro = cnt_ret(snr); r.pass_retro = cnt_ret(sp); r.nosil_retro = cnt_ret(sns);
    r.full_pre_mse = eval_probe_both_mse(sf, p_pos, p_neg);
    r.noretro_pre_mse = eval_probe_both_mse(snr, p_pos, p_neg);
    r.pass_pre_mse = eval_probe_both_mse(sp, p_pos, p_neg);
    r.nosil_pre_mse = eval_probe_both_mse(sns, p_pos, p_neg);
    r.full_lens_cos = best_cos(sf);
    r.noretro_lens_cos = best_cos(snr);
    return r;
}

struct E4SeedResult {
    uint64_t cons_merges = 0, cons_exhaust = 0, fc_exhaust = 0;
    int cons_twins_preserved = 0;
    double cons_contra_mse = 0, fc_contra_mse = 0;
};

static E4SeedResult run_e4_seed(uint32_t seed) {
    E4SeedResult r;
    std::mt19937 rng(seed + 3000);
    MediumConfig cfg_c;
    cfg_c.K = 8; cfg_c.seed = seed + 3000; cfg_c.enable_consolidation = true;
    MediumConfig cfg_f = cfg_c;
    cfg_f.enable_consolidation = false;

    ContinuumF mc(cfg_c), mf(cfg_f);
    // 1. One contradictory rare exception locale (uses 2 slots: empirical + twin!)
    Vec64 c_ex = rand_unit_vec(rng); for (int i = 0; i < D; ++i) c_ex.v[i] *= 4.5f;
    Vec64 v_ex = rand_unit_vec(rng);
    std::vector<Obs64> p_pos, p_neg;
    for (int t = 0; t < 240; ++t) {
        Vec64 dx = rand_gauss_vec(rng, 0.25f), eps = rand_gauss_vec(rng, 0.03f);
        float sh = (t >= 80) ? (((t / 6) % 2) ? 1.15f : -1.15f) : 0.0f;
        Obs64 o;
        for (int i = 0; i < D; ++i) {
            o.x.v[i] = c_ex.v[i] + dx.v[i];
            o.y.v[i] = c_ex.v[i] + 0.82f * dx.v[i] + sh * v_ex.v[i] + eps.v[i];
        }
        mc.observe(o.x.v, o.y.v); mf.observe(o.x.v, o.y.v);
        if (t >= 200) { if (sh > 0) p_pos.push_back(o); else p_neg.push_back(o); }
    }
    // 2. 10 overlapping/redundant calm regions (pairs within new_region_dist2*0.85 so consolidation can safely merge!)
    for (int g = 0; g < 5; ++g) {
        Vec64 base = rand_unit_vec(rng); for (int i = 0; i < D; ++i) base.v[i] *= 4.5f;
        Vec64 shift = rand_unit_vec(rng);
        for (int sub = 0; sub < 2; ++sub) {
            Vec64 cs;
            for (int i = 0; i < D; ++i) cs.v[i] = base.v[i] + (sub ? 5.0f : 0.0f) * shift.v[i]; // dist2 = 25.0 > 22.0, < 34.1!
            for (int t = 0; t < 40; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.20f);
                Vec64 x, y;
                for (int i = 0; i < D; ++i) { x.v[i] = cs.v[i] + dx.v[i]; y.v[i] = cs.v[i] + 0.82f * dx.v[i]; }
                mc.observe(x.v, y.v); mf.observe(x.v, y.v);
            }
        }
    }
    HostSnapshot sc = mc.snapshot_ro(), sf = mf.snapshot_ro();
    r.cons_merges = sc.consolidations;
    r.cons_exhaust = sc.capacity_exhausted_events;
    r.fc_exhaust = sf.capacity_exhausted_events;
    for (int k = 0; k < sc.K; ++k)
        if (sc.role[k] == ROLE_FIBER_TWIN && vec_dist2(c_ex.v, &sc.center[k * D]) < 12.0f) r.cons_twins_preserved++;
    r.cons_contra_mse = eval_probe_both_mse(sc, p_pos, p_neg);
    r.fc_contra_mse   = eval_probe_both_mse(sf, p_pos, p_neg);
    return r;
}

int main(int argc, char** argv) {
    int gpu_id = 0, n_seeds = 6;
    uint32_t seed_base = 141001u;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--seeds" && i + 1 < argc) n_seeds = std::atoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }
    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "props");
    std::printf("=== Campaign 14 Childhood Causal Suite (GPU %d: %s, n=%d seeds, base=%u) ===\n",
        gpu_id, prop.name, n_seeds, seed_base);

    // Aggregate E1..E4
    int e1_full_ret = 0, e1_nosil_ret = 0, e1_pass_ret = 0, e1_noret_ret = 0, e1_conf = 0, e1_fp_can = 0, e1_fp_clr = 0;
    double e1_f_pre = 0, e1_n_pre = 0, e1_p_pre = 0, e1_r_pre = 0;
    double e1_f_post = 0, e1_n_post = 0, e1_p_post = 0, e1_r_post = 0;
    double e1_f_cos = 0, e1_n_cos = 0, e1_r_cos = 0;

    double e2_cf_clr = 0, e2_gru_clr = 0, e2_ssm_clr = 0;
    double e2_cf_riv_p = 0, e2_gru_riv_p = 0, e2_ssm_riv_p = 0;
    double e2_cf_riv_c = 0, e2_gru_riv_c = 0, e2_ssm_riv_c = 0;
    double e2_cf_orc = 0, e2_gru_orc = 0, e2_ssm_orc = 0;
    double e2_cf_mea = 0, e2_gru_mea = 0, e2_ssm_mea = 0;
    int e2_cf_valid_fc = 0, e2_cf_total_fc = 0;

    int e3_ref = 0, e3_act = 0, e3_unav = 0;
    double e3_aln = 0, e3_ct = 0, e3_cl = 0;

    uint64_t e4_merges = 0, e4_cexh = 0, e4_fexh = 0;
    int e4_twins = 0;
    double e4_cmse = 0, e4_fmse = 0;

    int e1b_f_ret = 0, e1b_nr_ret = 0, e1b_p_ret = 0, e1b_ns_ret = 0;
    double e1b_f_mse = 0, e1b_nr_mse = 0, e1b_p_mse = 0, e1b_ns_mse = 0, e1b_f_cos = 0, e1b_nr_cos = 0;

    for (int s = 0; s < n_seeds; ++s) {
        uint32_t sd = seed_base + (uint32_t)(s * 37);
        E1SeedResult r1 = run_e1_seed(sd);
        E1bSeedResult r1b = run_e1b_seed(sd);
        E2SeedResult r2 = run_e2_seed(sd);
        E3SeedResult r3 = run_e3_seed(sd);
        E4SeedResult r4 = run_e4_seed(sd);

        e1b_f_ret += (r1b.full_retro > 0); e1b_nr_ret += (r1b.noretro_retro > 0);
        e1b_p_ret += (r1b.pass_retro > 0); e1b_ns_ret += (r1b.nosil_retro > 0);
        e1b_f_mse += r1b.full_pre_mse; e1b_nr_mse += r1b.noretro_pre_mse;
        e1b_p_mse += r1b.pass_pre_mse; e1b_ns_mse += r1b.nosil_pre_mse;
        e1b_f_cos += r1b.full_lens_cos; e1b_nr_cos += r1b.noretro_lens_cos;

        e1_full_ret += (r1.full_retro_twins > 0);
        e1_nosil_ret += (r1.nosil_retro_twins > 0);
        e1_pass_ret += (r1.pass_retro_twins > 0);
        e1_noret_ret += (r1.noretro_retro_twins > 0);
        e1_conf += (r1.full_confirmed_grounded > 0);
        e1_fp_can += r1.false_canyon_twins;
        e1_fp_clr += r1.false_clearing_twins;
        e1_f_pre += r1.full_pre_mse; e1_n_pre += r1.nosil_pre_mse; e1_p_pre += r1.pass_pre_mse; e1_r_pre += r1.noretro_pre_mse;
        e1_f_post += r1.full_post_mse; e1_n_post += r1.nosil_post_mse; e1_p_post += r1.pass_post_mse; e1_r_post += r1.noretro_post_mse;
        e1_f_cos += r1.full_lens_cos; e1_n_cos += r1.nosil_lens_cos; e1_r_cos += r1.noretro_lens_cos;

        e2_cf_clr += r2.cf_clear_ret; e2_gru_clr += r2.gru_clear_ret; e2_ssm_clr += r2.ssm_clear_ret;
        e2_cf_riv_p += r2.cf_river_prosp; e2_gru_riv_p += r2.gru_river_prosp; e2_ssm_riv_p += r2.ssm_river_prosp;
        e2_cf_riv_c += r2.cf_river_cov; e2_gru_riv_c += r2.gru_river_cov; e2_ssm_riv_c += r2.ssm_river_cov;
        e2_cf_orc += r2.cf_orch_rev_prosp; e2_gru_orc += r2.gru_orch_rev_prosp; e2_ssm_orc += r2.ssm_orch_rev_prosp;
        e2_cf_mea += r2.cf_meadow_ret_cov; e2_gru_mea += r2.gru_meadow_ret_cov; e2_ssm_mea += r2.ssm_meadow_ret_cov;
        e2_cf_valid_fc += r2.cf_valid_forecasts; e2_cf_total_fc += r2.cf_total_forecasts;

        e3_ref += r3.refrain_on_calm; e3_act += r3.active_on_contra; e3_unav += r3.unav_stopped_nag;
        e3_aln += r3.query_align; e3_ct += r3.cred_truthful; e3_cl += r3.cred_liar;

        e4_merges += r4.cons_merges; e4_cexh += r4.cons_exhaust; e4_fexh += r4.fc_exhaust;
        e4_twins += (r4.cons_twins_preserved > 0);
        e4_cmse += r4.cons_contra_mse; e4_fmse += r4.fc_contra_mse;

        std::printf("  seed=%u | E1 retro=%d (pre=%.4f vs NoSil=%.4f, cos=%.3f) | E2 RivCov CF=%.4f GRU=%.4f SSM=%.4f | E3 ref=%d act=%d cred(T=%.2f,L=%.2f) | E4 merges=%llu\n",
            sd, r1.full_retro_twins, r1.full_pre_mse, r1.nosil_pre_mse, r1.full_lens_cos,
            r2.cf_river_cov, r2.gru_river_cov, r2.ssm_river_cov,
            r3.refrain_on_calm, r3.active_on_contra, r3.cred_truthful, r3.cred_liar,
            (unsigned long long)r4.cons_merges);
    }

    double N = (double)n_seeds;
    std::printf("\n=== Campaign 14 Aggregate Results (n=%d seeds, %s) ===\n", n_seeds, prop.name);
    std::printf("E1 Retrospective Silence Reinterpretation (Living Valley, damping mismatch=0.03):\n");
    std::printf("  Retro hyp twin spawned (grounded=0): FULL=%d/%d | NO_SIL=%d/%d | PASSIVE=%d/%d | NO_RETRO=%d/%d | Confirmed on return=%d/%d\n",
        e1_full_ret, n_seeds, e1_nosil_ret, n_seeds, e1_pass_ret, n_seeds, e1_noret_ret, n_seeds, e1_conf, n_seeds);
    std::printf("  Pre-return Meadow MSE (0 new obs!):  FULL=%.5f | NO_SIL=%.5f | PASSIVE=%.5f | NO_RETRO=%.5f\n",
        e1_f_pre/N, e1_n_pre/N, e1_p_pre/N, e1_r_pre/N);
    std::printf("  Post-return Meadow MSE:              FULL=%.5f | NO_SIL=%.5f | PASSIVE=%.5f | NO_RETRO=%.5f\n",
        e1_f_post/N, e1_n_post/N, e1_p_post/N, e1_r_post/N);
    std::printf("  Meadow lens |cos(q, v_meadow)|:      FULL=%.4f | NO_SIL=%.4f | NO_RETRO=%.4f | False splits Canyon=%d Clearing=%d\n",
        e1_f_cos/N, e1_n_cos/N, e1_r_cos/N, e1_fp_can, e1_fp_clr);

    std::printf("E1b Pre-Return Retrospective Hypothesis Bifurcation in Pure Silence (0 new obs of A, damping mismatch=0.03):\n");
    std::printf("  Retro hyp twin (grounded=0): FULL=%d/%d | NO_RETRO=%d/%d | PASSIVE=%d/%d | NO_SIL=%d/%d\n",
        e1b_f_ret, n_seeds, e1b_nr_ret, n_seeds, e1b_p_ret, n_seeds, e1b_ns_ret, n_seeds);
    std::printf("  Pre-return A MSE (0 obs!):   FULL=%.5f | NO_RETRO=%.5f | PASSIVE=%.5f | NO_SIL=%.5f (%.2fx vs NO_RETRO)\n",
        e1b_f_mse/N, e1b_nr_mse/N, e1b_p_mse/N, e1b_ns_mse/N, (e1b_nr_mse/N)/std::max(1e-6, e1b_f_mse/N));
    std::printf("  Refined |cos(lens_q, v1)|:   FULL=%.4f vs NO_RETRO=%.4f\n", e1b_f_cos/N, e1b_nr_cos/N);

    std::printf("E2 Streaming Evaluation vs Recurrent/SSM Comparators (GRU=28928p, SSM=12416p):\n");
    std::printf("  Clearing retention (oracle cov):  CF=%.5f | OnlineGRU=%.5f | OnlineSSM=%.5f\n", e2_cf_clr/N, e2_gru_clr/N, e2_ssm_clr/N);
    std::printf("  Riverbank replay target-blind:    CF=%.5f | OnlineGRU=%.5f | OnlineSSM=%.5f\n", e2_cf_riv_p/N, e2_gru_riv_p/N, e2_ssm_riv_p/N);
    std::printf("  Riverbank 2-branch (oracle cov):  CF=%.5f | OnlineGRU=%.5f | OnlineSSM=%.5f\n", e2_cf_riv_c/N, e2_gru_riv_c/N, e2_ssm_riv_c/N);
    std::printf("  Meadow retention (oracle cov):    CF=%.5f | OnlineGRU=%.5f | OnlineSSM=%.5f\n", e2_cf_mea/N, e2_gru_mea/N, e2_ssm_mea/N);
    std::printf("  Orchard reversal (prequential):   CF=%.5f | OnlineGRU=%.5f | OnlineSSM=%.5f\n", e2_cf_orc/N, e2_gru_orc/N, e2_ssm_orc/N);

    std::printf("E3 Native Epistemic Inquiry, Refraining & Fallible-Source Vigilance:\n");
    std::printf("  Refrain on calm/noisy=%d/%d | Active on contra=%d/%d (align=%.4f) | Unavail stops nag=%d/%d\n",
        e3_ref, n_seeds, e3_act, n_seeds, e3_aln/N, e3_unav, n_seeds);
    std::printf("  Learned Source Credibility: Truthful(src0)=%.3f vs Misleading(src2)=%.3f\n", e3_ct/N, e3_cl/N);

    std::printf("E4 Opt-In Experimental Slot-Recycling Consolidation vs Fail-Closed (K=8):\n");
    std::printf("  Safe merges=%llu | CapExhaust(Cons=%llu vs FailClosed=%llu) | RareTwinPreserved=%d/%d | ContraMSE(Cons=%.5f vs FC=%.5f)\n",
        (unsigned long long)e4_merges, (unsigned long long)e4_cexh, (unsigned long long)e4_fexh,
        e4_twins, n_seeds, e4_cmse/N, e4_fmse/N);

    bool eval_failed = (e2_cf_valid_fc != e2_cf_total_fc) ||
                       !std::isfinite(e2_cf_riv_p) || !std::isfinite(e2_cf_orc);
    if (eval_failed) {
        std::fprintf(stderr, "ERROR: E2 evaluation failed closed (valid_forecasts=%d/%d)\n",
                     e2_cf_valid_fc, e2_cf_total_fc);
    }

    auto json_num = [](double v) -> std::string {
        if (!std::isfinite(v)) return "null";
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.10g", v);
        return std::string(buf);
    };

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << "{\n"
           << "  \"gpu\": \"" << prop.name << "\",\n"
           << "  \"n_seeds\": " << n_seeds << ", \"seed_base\": " << seed_base << ",\n"
           << "  \"eval_failed\": " << (eval_failed ? "true" : "false") << ",\n"
           << "  \"e2_valid_forecasts\": " << e2_cf_valid_fc << ", \"e2_total_forecasts\": " << e2_cf_total_fc << ",\n"
           << "  \"e1_full_retro_rate\": " << json_num(e1_full_ret/N) << ", \"e1_nosil_retro_rate\": " << json_num(e1_nosil_ret/N) << ",\n"
           << "  \"e1_pass_retro_rate\": " << json_num(e1_pass_ret/N) << ", \"e1_noretro_retro_rate\": " << json_num(e1_noret_ret/N) << ",\n"
           << "  \"e1_full_pre_mse\": " << json_num(e1_f_pre/N) << ", \"e1_nosil_pre_mse\": " << json_num(e1_n_pre/N) << ",\n"
           << "  \"e1_pass_pre_mse\": " << json_num(e1_p_pre/N) << ", \"e1_noretro_pre_mse\": " << json_num(e1_r_pre/N) << ",\n"
           << "  \"e1_full_post_mse\": " << json_num(e1_f_post/N) << ", \"e1_nosil_post_mse\": " << json_num(e1_n_post/N) << ",\n"
           << "  \"e1_full_lens_cos\": " << json_num(e1_f_cos/N) << ", \"e1_nosil_lens_cos\": " << json_num(e1_n_cos/N) << ",\n"
           << "  \"e1_false_canyon\": " << e1_fp_can << ", \"e1_false_clearing\": " << e1_fp_clr << ",\n"
           << "  \"e1b_full_retro_rate\": " << json_num(e1b_f_ret/N) << ", \"e1b_noretro_retro_rate\": " << json_num(e1b_nr_ret/N) << ",\n"
           << "  \"e1b_full_pre_mse\": " << json_num(e1b_f_mse/N) << ", \"e1b_noretro_pre_mse\": " << json_num(e1b_nr_mse/N) << ",\n"
           << "  \"e1b_pass_pre_mse\": " << json_num(e1b_p_mse/N) << ", \"e1b_nosil_pre_mse\": " << json_num(e1b_ns_mse/N) << ",\n"
           << "  \"e1b_full_lens_cos\": " << json_num(e1b_f_cos/N) << ", \"e1b_noretro_lens_cos\": " << json_num(e1b_nr_cos/N) << ",\n"
           << "  \"e2_cf_clear_ret\": " << json_num(e2_cf_clr/N) << ", \"e2_gru_clear_ret\": " << json_num(e2_gru_clr/N) << ", \"e2_ssm_clear_ret\": " << json_num(e2_ssm_clr/N) << ",\n"
           << "  \"e2_cf_river_prosp\": " << json_num(e2_cf_riv_p/N) << ", \"e2_gru_river_prosp\": " << json_num(e2_gru_riv_p/N) << ", \"e2_ssm_river_prosp\": " << json_num(e2_ssm_riv_p/N) << ",\n"
           << "  \"e2_cf_river_cov\": " << json_num(e2_cf_riv_c/N) << ", \"e2_gru_river_cov\": " << json_num(e2_gru_riv_c/N) << ", \"e2_ssm_river_cov\": " << json_num(e2_ssm_riv_c/N) << ",\n"
           << "  \"e2_cf_meadow_ret_cov\": " << json_num(e2_cf_mea/N) << ", \"e2_gru_meadow_ret_cov\": " << json_num(e2_gru_mea/N) << ", \"e2_ssm_meadow_ret_cov\": " << json_num(e2_ssm_mea/N) << ",\n"
           << "  \"e2_cf_orch_rev\": " << json_num(e2_cf_orc/N) << ", \"e2_gru_orch_rev\": " << json_num(e2_gru_orc/N) << ", \"e2_ssm_orch_rev\": " << json_num(e2_ssm_orc/N) << ",\n"
           << "  \"e3_refrain_rate\": " << json_num(e3_ref/N) << ", \"e3_active_rate\": " << json_num(e3_act/N) << ", \"e3_query_align\": " << json_num(e3_aln/N) << ",\n"
           << "  \"e3_unav_stop_nag_rate\": " << json_num(e3_unav/N) << ", \"e3_cred_truthful\": " << json_num(e3_ct/N) << ", \"e3_cred_liar\": " << json_num(e3_cl/N) << ",\n"
           << "  \"e4_merges\": " << e4_merges << ", \"e4_cons_exhaust\": " << e4_cexh << ", \"e4_fc_exhaust\": " << e4_fexh << ", \"e4_twins_preserved\": " << e4_twins << "\n"
           << "}\n";
    }
    return eval_failed ? 1 : 0;
}
