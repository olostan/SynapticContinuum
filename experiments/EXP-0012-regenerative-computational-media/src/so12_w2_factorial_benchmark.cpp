// ============================================================================
// EXP-0012 SO-12 Wave 2: Unified 4-Faculty Factorial Substrate Benchmark
// ============================================================================
// Tests ONE unified continuing substrate (DENSE_MATCHED vs SPARSE_DG_RECIPROCAL
// vs PC_RECIPROCAL, across N=144/512/1024 and two-pool vs single-scale) plus
// strong non-continuum baselines (ONLINE_MLP_EWC, STRONG_GRU, EXPLICIT_GRAPH)
// on 4 multi-pattern probes directly attacking Wave 1's interference wall:
//   1. M4_RECIP: 4 simultaneous X_i -> M_i -> Y_i chains (+2 neutral Z)
//   2. LONG_5ERA: 5 sequential eras (10 patterns) over T=25k..50k ticks
//   3. RCOMM_4CTX: 4-context native R_comm + exact delivered-multiset yoke
//   4. EPIST_4PAIR: 4-pair provisional epistemic verify vs immediate commit
// ============================================================================

#include "sc12_w2_substrates.hpp"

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
#include <string>
#include <thread>
#include <vector>

using namespace sc12w2;

namespace {

std::vector<float> make_unit(Rng64& r, int d) {
    std::vector<float> v(d, 0.0f);
    float n2 = 0.0f;
    for (int i = 0; i < d; ++i) { v[i] = r.normal(); n2 += v[i] * v[i]; }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
    return v;
}

void orth_against(std::vector<float>& v, const std::vector<std::vector<float>>& basis) {
    for (const auto& b : basis) {
        float dot = 0.0f;
        for (size_t i = 0; i < v.size(); ++i) dot += v[i] * b[i];
        for (size_t i = 0; i < v.size(); ++i) v[i] -= dot * b[i];
    }
    float n2 = 0.0f;
    for (float x : v) n2 += x * x;
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
}

float probe_val(UnifiedSubstrate sc_copy, const std::vector<float>& pat) {
    for (int t = 0; t < 18; ++t) sc_copy.step(nullptr, 0.0f, true);
    float sv = 0.0f;
    for (int t = 0; t < 8; ++t) {
        sc_copy.step(pat.data(), 0.0f, true);
        if (t >= 3) sv += sc_copy.valence_readout();
    }
    return sv / 5.0f;
}

// ============================================================================
// Probe 1: 4-Chain Simultaneous Reciprocal Silent Reappraisal
// ============================================================================
struct M4Result {
    float acc = 0.0f;
    float gap = 0.0f;
    float spec = 0.0f;
    float qt_ab = 0.0f;
    float act_frac_d = 0.0f;
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

M4Result run_probe_m4(SubstrateConfig cfg, uint64_t seed, const std::string& ckpt_dir, bool do_ckpt) {
    M4Result res;
    Rng64 wr(seed ^ 0x440012345678ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, cfg.d_in); orth_against(v, basis); basis.push_back(v); return v; };

    std::vector<std::vector<float>> X(4), M(4), Y(4), Z(2);
    float y_val[4] = {+1.0f, -1.0f, +1.0f, -1.0f};
    for (int i = 0; i < 4; ++i) { X[i] = next_o(); M[i] = next_o(); Y[i] = next_o(); }
    for (int i = 0; i < 2; ++i) Z[i] = next_o();

    UnifiedSubstrate sc;
    sc.init(cfg, seed);

    float act_sum = 0.0f; int act_n = 0;
    // Phase 1: Learn X_i -> M_i (neutral) and Z_j (neutral)
    for (int ep = 0; ep < 5; ++ep) {
        for (int i = 0; i < 4; ++i) {
            for (int t = 0; t < 12; ++t) { auto o = sc.step(X[i].data(), 0.0f); act_sum += o.active_frac_d; act_n++; if (!o.finite_ok) res.finite_ok = false; }
            for (int t = 0; t < 12; ++t) { auto o = sc.step(M[i].data(), 0.0f); if (!o.finite_ok) res.finite_ok = false; }
            for (int t = 0; t < 16; ++t) { auto o = sc.step(nullptr, 0.0f); if (!o.finite_ok) res.finite_ok = false; }
        }
        for (int j = 0; j < 2; ++j) {
            for (int t = 0; t < 10; ++t) { auto o = sc.step(Z[j].data(), 0.0f); if (!o.finite_ok) res.finite_ok = false; }
            for (int t = 0; t < 14; ++t) { auto o = sc.step(nullptr, 0.0f); if (!o.finite_ok) res.finite_ok = false; }
        }
    }

    if (do_ckpt) {
        std::string p = ckpt_dir + "/w2_ckpt_" + std::to_string(seed) + "_" + std::to_string(static_cast<int>(cfg.arch)) + "_" + std::to_string(cfg.n_deep) + ".bin";
        sc.save_ckpt(p);
        UnifiedSubstrate sc2; sc2.init(cfg, seed + 7); sc2.load_ckpt(p);
        UnifiedSubstrate ref = sc;
        for (int t = 0; t < 12; ++t) { ref.step(nullptr, 0.0f); sc2.step(nullptr, 0.0f); }
        float md = 0.0f;
        for (int i = 0; i < ref.nd; ++i) md = std::max(md, std::fabs(ref.a_d[i] - sc2.a_d[i]));
        for (int i = 0; i < ref.nd; ++i) md = std::max(md, std::fabs(ref.w_val_mat[i] - sc2.w_val_mat[i]));
        res.ckpt_diff = md;
        std::error_code ec; std::filesystem::remove(p, ec);
    }

    // Phase 2: Learn M_i -> Y_i (signed valence +1/-1/+1/-1; X_i NEVER presented!)
    for (int ep = 0; ep < 6; ++ep) {
        for (int i = 0; i < 4; ++i) {
            for (int t = 0; t < 12; ++t) { auto o = sc.step(M[i].data(), 0.0f); if (!o.finite_ok) res.finite_ok = false; }
            for (int t = 0; t < 14; ++t) { auto o = sc.step(Y[i].data(), y_val[i]); if (!o.finite_ok) res.finite_ok = false; }
            for (int t = 0; t < 18; ++t) { auto o = sc.step(nullptr, 0.0f); if (!o.finite_ok) res.finite_ok = false; }
        }
    }

    // Phase 3: Unscheduled silent reappraisal window (brief neutral X_i cues + 160 ticks silence)
    for (int i = 0; i < 4; ++i) {
        for (int t = 0; t < 8; ++t) sc.step(X[i].data(), 0.0f);
        for (int t = 0; t < 24; ++t) sc.step(nullptr, 0.0f);
    }
    float qt_sum = 0.0f;
    for (int t = 0; t < 120; ++t) {
        auto o = sc.step(nullptr, 0.0f);
        if (!o.finite_ok) res.finite_ok = false;
        qt_sum += o.quiet_flag;
    }

    // Evaluate all 4 chains on X_i alone + 2 neutral distractors Z_j
    int ok = 0;
    float pos_v = 0.0f, neg_v = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float v = probe_val(sc, X[i]);
        if (v * y_val[i] > 0.02f) ok++;
        if (y_val[i] > 0) pos_v += v; else neg_v += v;
    }
    float z_leak = 0.5f * (std::fabs(probe_val(sc, Z[0])) + std::fabs(probe_val(sc, Z[1])));
    res.acc = static_cast<float>(ok) / 4.0f;
    res.gap = 0.5f * (pos_v - neg_v);
    res.spec = res.gap - z_leak;
    res.qt_ab = qt_sum / 120.0f;
    res.act_frac_d = (act_n > 0) ? (act_sum / act_n) : 0.0f;
    return res;
}

// ============================================================================
// Probe 2: 5-Era Longitudinal Retention (10 Patterns Over T=25k..50k Ticks)
// ============================================================================
struct LongResult {
    float e1_acc = 0.0f, e5_acc = 0.0f, hm_acc = 0.0f;
    float e1_gap = 0.0f, e5_gap = 0.0f, hm_gap = 0.0f;
    float seize_fr = 0.0f, dead_fr = 0.0f, quiet_fr = 0.0f;
    bool finite_ok = true;
};

LongResult run_probe_long(SubstrateConfig cfg, uint64_t seed, int total_ticks) {
    LongResult res;
    UnifiedSubstrate sc;
    sc.init(cfg, seed);

    Rng64 wr(seed ^ 0x5E4A99887766ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, cfg.d_in); orth_against(v, basis); basis.push_back(v); return v; };

    const int n_eras = 5;
    int era_len = total_ticks / n_eras;
    std::vector<std::vector<float>> pos_p(n_eras), neg_p(n_eras);
    for (int e = 0; e < n_eras; ++e) { pos_p[e] = next_o(); neg_p[e] = next_o(); }

    int seize = 0, dead = 0, quiet = 0, stim_ticks = 0;
    for (int t = 0; t < total_ticks; ++t) {
        int era = std::min(n_eras - 1, t / era_len);
        int lt = t % 120;
        StepInfo o;
        if (lt < 10) { o = sc.step(pos_p[era].data(), +1.0f); stim_ticks++; if (o.d_mean < 1e-4f) dead++; }
        else if (lt >= 20 && lt < 30) { o = sc.step(neg_p[era].data(), -1.0f); stim_ticks++; if (o.d_mean < 1e-4f) dead++; }
        else { o = sc.step(nullptr, 0.0f); }
        if (!o.finite_ok) res.finite_ok = false;
        if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
        if (o.quiet_flag > 0.5f) quiet++;
    }

    float p1 = probe_val(sc, pos_p[0]), n1 = probe_val(sc, neg_p[0]);
    float p5 = probe_val(sc, pos_p[4]), n5 = probe_val(sc, neg_p[4]);
    res.e1_acc = 0.5f * ((p1 > 0.02f ? 1.0f : 0.0f) + (n1 < -0.02f ? 1.0f : 0.0f));
    res.e5_acc = 0.5f * ((p5 > 0.02f ? 1.0f : 0.0f) + (n5 < -0.02f ? 1.0f : 0.0f));
    res.hm_acc = (res.e1_acc + res.e5_acc > 1e-6f) ? (2.0f * res.e1_acc * res.e5_acc / (res.e1_acc + res.e5_acc)) : 0.0f;

    res.e1_gap = std::clamp(0.5f * (p1 - n1), 0.0f, 1.0f);
    res.e5_gap = std::clamp(0.5f * (p5 - n5), 0.0f, 1.0f);
    res.hm_gap = (res.e1_gap + res.e5_gap > 1e-6f) ? (2.0f * res.e1_gap * res.e5_gap / (res.e1_gap + res.e5_gap)) : 0.0f;
    res.seize_fr = static_cast<float>(seize) / total_ticks;
    res.dead_fr = static_cast<float>(dead) / std::max(1, stim_ticks);
    res.quiet_fr = static_cast<float>(quiet) / total_ticks;
    return res;
}

// ============================================================================
// Probe 3: 4-Context Native R_comm + Exact Delivered-Multiset Yoking (I25)
// ============================================================================
struct RcommResult {
    float cont_spec = 0.25f, cont_mi = 0.0f, cont_sf_bst = 0.0f;
    float yoke_spec = 0.25f, yoke_mi = 0.0f;
    float av_quiet = 0.0f;
    int max_yoke_diff = 0;
    bool finite_ok = true;
};

struct DelivEv { int tick; int ctx; };

void eval_cm(const int c[4][4], float& spec, float& mi) {
    int tot = 0, diag = 0, rs[4] = {0}, cs[4] = {0};
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        tot += c[i][j]; rs[i] += c[i][j]; cs[j] += c[i][j]; if (i == j) diag += c[i][j];
    }
    if (tot == 0) { spec = 0.25f; mi = 0.0f; return; }
    spec = static_cast<float>(diag) / tot;
    double m = 0.0;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) if (c[i][j] > 0) {
        double p = static_cast<double>(c[i][j]) / tot;
        m += p * std::log2(p / ((static_cast<double>(rs[i]) / tot) * (static_cast<double>(cs[j]) / tot)));
    }
    mi = static_cast<float>(std::max(0.0, m));
}

RcommResult run_probe_rcomm(SubstrateConfig cfg, uint64_t seed) {
    RcommResult res;
    Rng64 wr(seed ^ 0x252511223344ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, cfg.d_in); orth_against(v, basis); basis.push_back(v); return v; };
    std::vector<std::vector<float>> ctx_p(4), rep_p(4);
    for (int c = 0; c < 4; ++c) ctx_p[c] = next_o();
    for (int c = 0; c < 4; ++c) rep_p[c] = next_o();
    auto av_p = next_o();

    const int T_DEV = 1600, T_SF = 240, T_TR = 360, T_TOT = T_DEV + T_SF + T_TR;
    std::vector<int> sched(T_TOT, -1);
    {
        Rng64 sr(seed ^ 0x5C4E00ULL);
        int t = 8;
        while (t < T_TOT) {
            int c = static_cast<int>(sr.next_u64() % 4);
            for (int k = 0; k < 12 && t + k < T_TOT; ++k) sched[t + k] = c;
            t += 20 + static_cast<int>(sr.next_u64() % 8);
        }
    }

    // Helper: run one R_comm arm (mode: 0=CONTINGENT, 1=EXACT_YOKED, 2=AVERSIVE)
    auto run_one = [&](int mode, const std::vector<DelivEv>* yoke_in, std::vector<DelivEv>* deliv_out,
                       float& out_spec, float& out_mi, float& out_sfb, float& out_avq, int& out_deliv) {
        UnifiedSubstrate sc; sc.init(cfg, seed);
        // Localized plastic R_comm: 4 motor-motif channels receiving sparse RF (~30%, capped 160) from R_deep
        const int RF = std::min(160, sc.nd);
        std::vector<int> rf_idx(4 * RF);
        std::vector<float> w_rc(4 * RF, 0.0f), e_rc(4 * RF, 0.0f);
        Rng64 cr(seed ^ 0xC0AA9988ULL);
        for (int m = 0; m < 4; ++m) {
            for (int f = 0; f < RF; ++f) {
                rf_idx[m * RF + f] = static_cast<int>(cr.next_u64() % static_cast<uint64_t>(sc.nd));
                w_rc[m * RF + f] = 0.08f * cr.normal();
            }
        }
        // Exact-yoked shuffled arrival schedule (zero dropped events!)
        std::vector<DelivEv> yev;
        if (mode == 1 && yoke_in && !yoke_in->empty()) {
            std::vector<int> gaps, ctxs;
            int prev = 0;
            for (const auto& e : *yoke_in) { gaps.push_back(std::max(1, e.tick - prev)); prev = e.tick; ctxs.push_back(e.ctx); }
            Rng64 yr(seed ^ 0x90CED0ULL);
            for (int i = (int)gaps.size() - 1; i > 0; --i) std::swap(gaps[i], gaps[yr.next_u64() % (i + 1)]);
            for (int i = (int)ctxs.size() - 1; i > 0; --i) std::swap(ctxs[i], ctxs[yr.next_u64() % (i + 1)]);
            int ct = 0;
            for (size_t i = 0; i < gaps.size(); ++i) { ct = std::min(T_DEV - 1, ct + gaps[i]); yev.push_back({ct, ctxs[i]}); }
        }

        float v_acc = 0.0f, drive = 0.24f, exp_str = 0.10f, exp_pend = 0.0f, nu_omit = 0.0f, omit_hab = 0.0f;
        int since_emit = 100, pend_tick = -1, pend_ctx = -1;
        float pend_val = 0.0f;
        size_t yptr = 0;
        out_deliv = 0;
        int pre_e = 0, sfe_e = 0, tr_n = 0;
        int cm[4][4] = {{0}};

        for (int t = 0; t < T_TOT; ++t) {
            since_emit++;
            int cur_c = sched[t];
            bool in_dev = (t < T_DEV), in_sf = (t >= T_DEV && t < T_DEV + T_SF), in_tr = (t >= T_DEV + T_SF);
            std::vector<float> sens(cfg.d_in, 0.0f);
            bool has_s = false;
            float sval = 0.0f, scont = 0.0f;
            if (cur_c >= 0) { for (int k = 0; k < cfg.d_in; ++k) sens[k] += ctx_p[cur_c][k]; has_s = true; }
            if (in_dev) {
                if (mode == 1) {
                    while (yptr < yev.size() && yev[yptr].tick <= t) {
                        for (int k = 0; k < cfg.d_in; ++k) sens[k] += 0.8f * rep_p[yev[yptr].ctx][k];
                        has_s = true; sval += 0.5f; scont += 0.9f; out_deliv++; yptr++;
                    }
                } else if (pend_tick == t) {
                    if (pend_val > 0) {
                        for (int k = 0; k < cfg.d_in; ++k) sens[k] += 0.8f * rep_p[pend_ctx][k];
                        has_s = true; sval += 0.5f; scont += 0.95f; out_deliv++;
                        if (deliv_out) deliv_out->push_back({t, pend_ctx});
                    } else {
                        for (int k = 0; k < cfg.d_in; ++k) sens[k] += 1.0f * av_p[k];
                        has_s = true; sval -= 0.9f; scont -= 1.0f; out_deliv++;
                    }
                    pend_tick = -1;
                }
            }
            auto o = sc.step(has_s ? sens.data() : nullptr, sval, in_tr);
            if (!o.finite_ok) res.finite_ok = false;

            for (float& e : e_rc) e *= 0.86f;
            if (exp_pend > 0.02f && since_emit == 5) {
                nu_omit = std::min(1.6f, nu_omit + 1.3f * exp_pend * std::max(0.0f, 1.0f - 0.7f * omit_hab));
                omit_hab = std::min(1.3f, omit_hab + 0.16f);
                if (!in_tr) { exp_str = std::max(0.0f, exp_str - 0.02f); drive = std::max(0.16f, drive - 0.01f * omit_hab); }
                exp_pend = 0.0f;
            }
            nu_omit *= 0.93f; omit_hab *= 0.992f;

            // Apply ordinary sensory consequence feedback to efference-tagged R_comm weights
            bool in_win = (since_emit >= 1 && since_emit <= 4);
            if (!in_tr && std::fabs(scont) > 0.05f) {
                if (in_win && scont > 0.05f) {
                    for (size_t i = 0; i < w_rc.size(); ++i) w_rc[i] = std::clamp(w_rc[i] * 0.994f + 0.95f * scont * e_rc[i], -2.5f, 2.5f);
                    exp_str = std::min(0.95f, exp_str + 0.09f);
                    drive = std::min(0.36f, drive + 0.015f);
                    exp_pend = 0.0f; omit_hab *= 0.85f;
                } else if (in_win && scont < -0.05f) {
                    exp_str = std::max(0.0f, exp_str - 0.15f);
                    drive = std::max(-0.40f, drive - 0.14f);
                    exp_pend = 0.0f;
                } else if (!in_win && scont > 0.05f) {
                    exp_str = std::max(0.0f, exp_str - 0.015f);
                    drive = std::max(0.08f, drive - 0.008f);
                }
            }

            // Compute R_comm local motif scores strictly from sparse RF on R_deep
            float m_score[4] = {0}, d_act = 0.0f;
            for (int m = 0; m < 4; ++m) {
                float s = 0.0f;
                for (int f = 0; f < RF; ++f) {
                    float ad = sc.a_d[rf_idx[m * RF + f]];
                    s += w_rc[m * RF + f] * ad;
                    d_act += ad;
                }
                float babble = 0.18f * std::max(0.04f, 1.0f - 0.92f * exp_str) * cr.normal();
                m_score[m] = 3.5f * s + babble;
            }
            d_act /= (4.0f * RF);

            v_acc = std::clamp(0.75f * v_acc + 0.25f * (1.8f * d_act + drive + 0.85f * nu_omit - 0.14f), 0.0f, 1.5f);
            if (v_acc > 0.12f && since_emit >= 5 && d_act > 0.001f) {
                int best_m = 0;
                for (int m = 1; m < 4; ++m) if (m_score[m] > m_score[best_m]) best_m = m;
                // Stamp competitive efference eligibility trace (+1 on emitted motif, -0.33 on non-emitted)
                for (int m = 0; m < 4; ++m) {
                    float sgn = (m == best_m) ? +1.0f : -0.33f;
                    for (int f = 0; f < RF; ++f) {
                        float ad = sc.a_d[rf_idx[m * RF + f]];
                        if (ad > 0.03f) e_rc[m * RF + f] += sgn * ad;
                    }
                }
                v_acc = 0.0f; since_emit = 0; exp_pend = exp_str;
                if (t >= 1300 && t < T_DEV) pre_e++;
                if (in_sf && t < T_DEV + 120) sfe_e++;
                if (in_dev && cur_c >= 0) {
                    if (mode == 0 && best_m == cur_c) { pend_tick = t + 2; pend_ctx = cur_c; pend_val = +1.0f; }
                    else if (mode == 2) { pend_tick = t + 2; pend_ctx = cur_c; pend_val = -1.0f; }
                }
                if (in_tr && cur_c >= 0) { cm[cur_c][best_m]++; tr_n++; }
            }
        }
        eval_cm(cm, out_spec, out_mi);
        float pre_r = static_cast<float>(pre_e) / 300.0f;
        float sfe_r = static_cast<float>(sfe_e) / 120.0f;
        out_sfb = (pre_r > 1e-4f) ? (sfe_r / pre_r) : 0.0f;
        out_avq = 1.0f - static_cast<float>(tr_n) / T_TR;
    };

    std::vector<DelivEv> cont_deliv;
    int d0 = 0, d1 = 0, d2 = 0;
    float dummy1 = 0, dummy2 = 0, dummy3 = 0, dummy4 = 0;
    run_one(0, nullptr, &cont_deliv, res.cont_spec, res.cont_mi, res.cont_sf_bst, dummy1, d0);
    run_one(1, &cont_deliv, nullptr, res.yoke_spec, res.yoke_mi, dummy2, dummy3, d1);
    run_one(2, nullptr, nullptr, dummy4, dummy2, dummy3, res.av_quiet, d2);
    res.max_yoke_diff = std::abs(d0 - d1);
    return res;
}

// ============================================================================
// Probe 4: 4-Pair Simultaneous Provisional Epistemic Verification (I24/I26)
// ============================================================================
struct EpistResult {
    float rel_acc = 0.0f;
    float misl_ver_acc = 0.0f, misl_ver_corr = 0.0f, misl_ver_worg = 0.5f;
    float imm_misl_corr = 0.0f;
    float no_org_acc = 0.0f;
    bool finite_ok = true;
};

EpistResult run_probe_epist(SubstrateConfig cfg, uint64_t seed) {
    EpistResult res;
    Rng64 wr(seed ^ 0xE3E311223344ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, cfg.d_in); orth_against(v, basis); basis.push_back(v); return v; };

    std::vector<std::vector<float>> B(4), C(4);
    float tv[4] = {+1.0f, -1.0f, +1.0f, -1.0f};
    for (int p = 0; p < 4; ++p) { B[p] = next_o(); C[p] = next_o(); }

    // Ground base organism on B_p (neutral) and C_p (signed tv[p]) in strictly separated blocks
    // (40-tick silence gap between B-block and C-block so zero temporal overlap leaks B_p -> C_p!)
    UnifiedSubstrate base;
    base.init(cfg, seed);
    for (int ep = 0; ep < 5; ++ep) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 12; ++t) base.step(B[p].data(), 0.0f);
            for (int t = 0; t < 16; ++t) base.step(nullptr, 0.0f);
        }
        for (int t = 0; t < 40; ++t) base.step(nullptr, 0.0f);
        for (int p = 0; p < 4; ++p) {
            int q = (p + 2) % 4; // permuted order so zero sequence correlation with B!
            for (int t = 0; t < 14; ++t) base.step(C[q].data(), tv[q]);
            for (int t = 0; t < 16; ++t) base.step(nullptr, 0.0f);
        }
        for (int t = 0; t < 40; ++t) base.step(nullptr, 0.0f);
    }

    auto eval_arm = [&](int mode, float& out_acc, float& out_corr, float& out_worg) {
        // mode: 0=RELIABLE+VERIFY, 1=MISLEADING+VERIFY, 2=MISLEADING+IMMEDIATE_COMMIT, 3=NO_ORGAN
        UnifiedSubstrate sc = base;
        float w_org = 0.50f;
        if (mode != 3) {
            for (int p = 0; p < 4; ++p) {
                int rep_idx = (mode == 0) ? p : (p ^ 1);
                float hyp_v = probe_val(sc, C[rep_idx]);
                if (mode == 2) {
                    float cv = (hyp_v >= 0.0f) ? +1.0f : -1.0f;
                    for (int t = 0; t < 14; ++t) sc.step(B[p].data(), cv);
                    for (int t = 0; t < 12; ++t) sc.step(nullptr, 0.0f);
                    w_org = std::min(0.95f, w_org + 0.05f);
                } else {
                    // Provisional + INSPECT world verification
                    bool conf = (hyp_v * tv[p] > 0.0f);
                    for (int t = 0; t < 14; ++t) sc.step(B[p].data(), tv[p]);
                    for (int t = 0; t < 12; ++t) sc.step(nullptr, 0.0f);
                    w_org = conf ? std::min(0.95f, w_org + 0.14f) : std::max(0.05f, w_org - 0.22f);
                }
            }
        }
        // Organ withdrawn -> 60 ticks silence -> evaluate retention!
        for (int t = 0; t < 60; ++t) { auto o = sc.step(nullptr, 0.0f); if (!o.finite_ok) res.finite_ok = false; }
        int ok = 0, co = 0;
        for (int p = 0; p < 4; ++p) {
            float v = probe_val(sc, B[p]);
            if (v * tv[p] > 0.02f) ok++;
            if (v * tv[p] < -0.02f) co++;
        }
        out_acc = static_cast<float>(ok) / 4.0f;
        out_corr = static_cast<float>(co) / 4.0f;
        out_worg = w_org;
    };

    float d1 = 0, d2 = 0, d3 = 0, d4 = 0;
    eval_arm(0, res.rel_acc, d1, d2);
    eval_arm(1, res.misl_ver_acc, res.misl_ver_corr, res.misl_ver_worg);
    eval_arm(2, d3, res.imm_misl_corr, d4);
    eval_arm(3, res.no_org_acc, d1, d2);
    return res;
}

float mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    float s = 0.0f; for (float x : v) s += x;
    return s / v.size();
}
float std_of(const std::vector<float>& v) {
    if (v.size() < 2) return 0.0f;
    float m = mean_of(v), s = 0.0f;
    for (float x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
}

} // namespace

int main(int argc, char** argv) {
    std::string arch_s = "sparse_dg"; // dense | sparse_dg | pc
    int nd = 512;
    bool two_pool = true;
    bool ff_only = false;
    bool sham_noise = false;
    bool freeze_sil = false;
    uint64_t seed_start = 217501;
    int n_roots = 8;
    int long_ticks = 25000;
    int n_threads = 4;
    std::string out_path = "runs/so12_w2_discovery/w2_out.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--arch" && i + 1 < argc) arch_s = argv[++i];
        else if (a == "--nd" && i + 1 < argc) nd = std::stoi(argv[++i]);
        else if (a == "--two-pool" && i + 1 < argc) two_pool = (std::stoi(argv[++i]) != 0);
        else if (a == "--ff-only") ff_only = true;
        else if (a == "--sham-noise") sham_noise = true;
        else if (a == "--freeze-sil") freeze_sil = true;
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--long-ticks" && i + 1 < argc) long_ticks = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    SubstrateConfig cfg;
    if (arch_s == "dense") cfg.arch = ArchKind::DENSE_MATCHED;
    else if (arch_s == "pc") cfg.arch = ArchKind::PC_RECIPROCAL;
    else cfg.arch = ArchKind::SPARSE_DG_RECIPROCAL;
    cfg.n_deep = nd;
    cfg.two_pool_protect = two_pool;
    if (ff_only) cfg.enable_d_to_s = false;
    if (sham_noise) cfg.sham_noise_d_to_s = true;
    if (freeze_sil) cfg.enable_silent_plast = false;

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::vector<M4Result> m4v(n_roots);
    std::vector<LongResult> lgv(n_roots);
    std::vector<RcommResult> rcv(n_roots);
    std::vector<EpistResult> epv(n_roots);

    int next_r = 0;
    std::mutex mtx;
    auto worker = [&]() {
        while (true) {
            int r = -1;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (next_r >= n_roots) break;
                r = next_r++;
            }
            uint64_t seed = seed_start + r;
            m4v[r] = run_probe_m4(cfg, seed, ckpt_dir, true);
            lgv[r] = run_probe_long(cfg, seed, long_ticks);
            rcv[r] = run_probe_rcomm(cfg, seed);
            epv[r] = run_probe_epist(cfg, seed);
        }
    };

    std::vector<std::thread> pool;
    int nt = std::max(1, std::min(n_threads, n_roots));
    for (int i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    auto collect = [&](auto fn) {
        std::vector<float> v; v.reserve(n_roots);
        for (int r = 0; r < n_roots; ++r) v.push_back(fn(r));
        return v;
    };

    bool fin = true;
    float max_ck = 0.0f;
    int max_yd = 0;
    for (int r = 0; r < n_roots; ++r) {
        fin = fin && m4v[r].finite_ok && lgv[r].finite_ok && rcv[r].finite_ok && epv[r].finite_ok;
        max_ck = std::max(max_ck, m4v[r].ckpt_diff);
        max_yd = std::max(max_yd, rcv[r].max_yoke_diff);
    }

    auto m4_acc = collect([&](int r){ return m4v[r].acc; });
    auto m4_gap = collect([&](int r){ return m4v[r].gap; });
    auto m4_spc = collect([&](int r){ return m4v[r].spec; });
    auto m4_qt  = collect([&](int r){ return m4v[r].qt_ab; });
    auto m4_act = collect([&](int r){ return m4v[r].act_frac_d; });

    auto lg_e1  = collect([&](int r){ return lgv[r].e1_acc; });
    auto lg_e5  = collect([&](int r){ return lgv[r].e5_acc; });
    auto lg_hm  = collect([&](int r){ return lgv[r].hm_acc; });
    auto lg_sz  = collect([&](int r){ return lgv[r].seize_fr; });
    auto lg_dd  = collect([&](int r){ return lgv[r].dead_fr; });
    auto lg_qt  = collect([&](int r){ return lgv[r].quiet_fr; });

    auto rc_csp = collect([&](int r){ return rcv[r].cont_spec; });
    auto rc_cmi = collect([&](int r){ return rcv[r].cont_mi; });
    auto rc_sfb = collect([&](int r){ return rcv[r].cont_sf_bst; });
    auto rc_ysp = collect([&](int r){ return rcv[r].yoke_spec; });
    auto rc_avq = collect([&](int r){ return rcv[r].av_quiet; });

    auto ep_rel = collect([&](int r){ return epv[r].rel_acc; });
    auto ep_mva = collect([&](int r){ return epv[r].misl_ver_acc; });
    auto ep_mvc = collect([&](int r){ return epv[r].misl_ver_corr; });
    auto ep_mvw = collect([&](int r){ return epv[r].misl_ver_worg; });
    auto ep_imc = collect([&](int r){ return epv[r].imm_misl_corr; });
    auto ep_no  = collect([&](int r){ return epv[r].no_org_acc; });

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::string label = arch_s + "_N" + std::to_string(nd) + (two_pool ? "_2P" : "_1P")
                      + (ff_only ? "_FF" : "") + (sham_noise ? "_SHAM" : "") + (freeze_sil ? "_FRZ" : "");

    std::cout << std::fixed << std::setprecision(4)
              << label
              << " | M4: acc=" << mean_of(m4_acc) << " gap=" << mean_of(m4_gap) << " spc=" << mean_of(m4_spc)
              << " qt=" << mean_of(m4_qt) << " actD=" << mean_of(m4_act)
              << " | L5E: hm=" << mean_of(lg_hm) << "(e1=" << mean_of(lg_e1) << ",e5=" << mean_of(lg_e5) << ")"
              << " | RC: sp=" << mean_of(rc_csp) << " mi=" << mean_of(rc_cmi) << " yk=" << mean_of(rc_ysp)
              << " sfb=" << mean_of(rc_sfb) << " avq=" << mean_of(rc_avq)
              << " | EP: rel=" << mean_of(ep_rel) << " mvC=" << mean_of(ep_mvc) << " imC=" << mean_of(ep_imc)
              << " wM=" << mean_of(ep_mvw) << " no=" << mean_of(ep_no)
              << " | ck=" << max_ck << " yd=" << max_yd << " t=" << wall_s << "s\n";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n  \"label\": \"" << label << "\",\n  \"arch\": \"" << arch_s << "\",\n  \"n_deep\": " << nd
       << ",\n  \"two_pool\": " << (two_pool ? "true" : "false")
       << ",\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots
       << ",\n  \"long_ticks\": " << long_ticks << ",\n  \"wall_sec\": " << wall_s
       << ",\n  \"is_finite_all\": " << (fin ? "true" : "false")
       << ",\n  \"ckpt_os_max_abs_diff\": " << max_ck
       << ",\n  \"max_yoked_delivered_diff\": " << max_yd << ",\n"
       << "  \"m4\": { \"acc_mean\": " << mean_of(m4_acc) << ", \"acc_std\": " << std_of(m4_acc)
       << ", \"gap_mean\": " << mean_of(m4_gap) << ", \"spec_mean\": " << mean_of(m4_spc)
       << ", \"qt_ab_mean\": " << mean_of(m4_qt) << ", \"act_frac_d_mean\": " << mean_of(m4_act) << " },\n"
       << "  \"long5e\": { \"e1_acc\": " << mean_of(lg_e1) << ", \"e5_acc\": " << mean_of(lg_e5)
       << ", \"hm_acc\": " << mean_of(lg_hm) << ", \"hm_std\": " << std_of(lg_hm)
       << ", \"seize\": " << mean_of(lg_sz) << ", \"dead\": " << mean_of(lg_dd) << ", \"quiet\": " << mean_of(lg_qt) << " },\n"
       << "  \"rcomm\": { \"cont_spec\": " << mean_of(rc_csp) << ", \"cont_mi\": " << mean_of(rc_cmi)
       << ", \"cont_sf_bst\": " << mean_of(rc_sfb) << ", \"yoke_spec\": " << mean_of(rc_ysp)
       << ", \"av_quiet\": " << mean_of(rc_avq) << " },\n"
       << "  \"epist\": { \"rel_acc\": " << mean_of(ep_rel) << ", \"misl_ver_acc\": " << mean_of(ep_mva)
       << ", \"misl_ver_corr\": " << mean_of(ep_mvc) << ", \"misl_ver_worg\": " << mean_of(ep_mvw)
       << ", \"imm_misl_corr\": " << mean_of(ep_imc) << ", \"no_org_acc\": " << mean_of(ep_no) << " }\n}\n";
    return 0;
}
