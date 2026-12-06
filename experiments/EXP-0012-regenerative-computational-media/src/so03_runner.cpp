#include "so03_apparatus.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

static inline bool safe_so03(const So02Graph& g, So03State& st, const So03Config& cfg,
                             PersistentPool& pool, Watchdog& wd, uint32_t t,
                             So02Intervention iv = So02Intervention::NONE,
                             uint64_t step_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so03(g, st, cfg, pool, iv, step_seed, shuf_target_a, shuf_drive_mag);
}

static bool cue_so03(const So02Graph& g, So03State& st, const So03Config& cfg,
                     PersistentPool& pool, Watchdog& wd, int branch, uint32_t steps,
                     uint64_t seed_base, float amp_scale = 1.0f,
                     So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so03_cue(g, st, branch, t, amp_scale);
        if (!safe_so03(g, st, cfg, pool, wd, t, iv, seed_base + t)) return false;
    }
    return true;
}

struct TransSummary {
    int ev = 0;
    int e_early = 0, e_mid = 0, e_late = 0;
    int latched = 0;
    double H = 0.0;
    double D_dir = 0.0;
    double b_rec_rate = 0.0;
};

static TransSummary summarize_contig(const ContiguousEventDetector& det, uint32_t t_sil,
                                     const std::array<int, 4>& fwd_next) {
    TransSummary s;
    s.ev = static_cast<int>(det.events.size());
    s.latched = static_cast<int>(det.latched_count);
    uint32_t t1 = t_sil / 3, t2 = (2 * t_sil) / 3;
    int counts[4] = {0, 0, 0, 0};
    int b_ev = 0;
    for (const auto& ev : det.events) {
        counts[ev.winner]++;
        if (ev.t_start < t1) s.e_early++;
        else if (ev.t_start < t2) s.e_mid++;
        else s.e_late++;
        if (ev.b_winner >= 0) b_ev++;
    }
    if (s.ev > 0) {
        s.b_rec_rate = static_cast<double>(b_ev) / s.ev;
        for (int k = 0; k < 4; ++k) {
            if (counts[k] > 0) {
                double p = static_cast<double>(counts[k]) / s.ev;
                s.H -= p * std::log2(p);
            }
        }
    }
    int fwd_c = 0, rev_c = 0;
    std::array<int, 4> rev_next = {};
    for (int k = 0; k < 4; ++k) rev_next[fwd_next[k]] = k;
    for (size_t i = 1; i < det.events.size(); ++i) {
        int a = det.events[i - 1].winner, b = det.events[i].winner;
        if (b == fwd_next[a]) fwd_c++;
        else if (b == rev_next[a]) rev_c++;
    }
    int n_tr = s.ev - 1;
    if (n_tr > 0) s.D_dir = static_cast<double>(fwd_c - rev_c) / n_tr;
    return s;
}

struct PhaseProbeRes {
    double min_a = 0.0, mean_a = 0.0, min_b = 0.0, mean_b = 0.0;
    double acc_a = 0.0;
    int phase_4of4 = 0;
};

static bool run_aged_probe(const So02Graph& g, const So03State& st_in, const So03Config& cfg,
                           PersistentPool& pool, Watchdog& wd, uint64_t sb, PhaseProbeRes& out) {
    So03State anchor = st_in;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_so03(g, anchor);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        if (!safe_so03(g, anchor, cfg, pool, wd, t, So02Intervention::NONE, sb + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    out.min_a = 1e9; out.min_b = 1e9;
    double sum_a = 0.0, sum_b = 0.0;
    int ok_cnt = 0, tot = 0, p4 = 0;
    for (size_t pi = 0; pi < waits.size(); ++pi) {
        So03State ph = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!safe_so03(g, ph, cfg, pool, wd, w, So02Intervention::NONE, sb + 1000 + pi * 100 + w)) return false;
        }
        int br_w = 0;
        for (int br = 0; br < 4; ++br) {
            So03State pr = ph;
            double best_a = -1e9, best_b = -1e9;
            int best_aw = -1;
            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so03_cue(g, pr, br, t, 1.0f);
                if (t >= 18 && t <= 42) {
                    auto sm = sample_so03(g, pr);
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (t >= 32 && t <= 55) {
                    auto sm = sample_so03(g, pr);
                    double b1 = 0, b2 = 0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    best_b = std::max(best_b, b1 - b2);
                }
                if (!safe_so03(g, pr, cfg, pool, wd, t, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t)) return false;
            }
            out.min_a = std::min(out.min_a, best_a);
            out.min_b = std::min(out.min_b, best_b);
            sum_a += best_a; sum_b += best_b;
            if (best_aw == br && best_a > 0.0) { ok_cnt++; br_w++; }
            tot++;
        }
        if (br_w == 4) p4++;
    }
    out.mean_a = sum_a / std::max(1, tot);
    out.mean_b = sum_b / std::max(1, tot);
    out.acc_a  = static_cast<double>(ok_cnt) / std::max(1, tot);
    out.phase_4of4 = p4;
    return true;
}

struct G0Res {
    double min_a = 1e9, min_b = 1e9, nuis = 0.0, recov_a = 0.0, recov_b = 0.0;
    double bgA_act = 0.0, bgB_act = 0.0, bgA_R = 0.0, bgB_R = 0.0;
};

static bool run_g0(const So02Graph& g, const So03State& base, const So03Config& cfg,
                   PersistentPool& pool, Watchdog& wd, uint64_t seed, G0Res& out) {
    for (int br = 0; br < 6; ++br) {
        So03State st = base;
        double pk_a = 0.0, pk_b = 0.0;
        if (br < 4) {
            double best_am = -1e9, best_bm = -1e9;
            for (uint32_t t = 0; t <= 48; ++t) {
                if (t <= 16) inject_so03_cue(g, st, br, t, 1.0f);
                if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 10000 + br * 100 + t)) return false;
                auto sm = sample_so03(g, st);
                if (t >= 18 && t <= 36) {
                    double a1 = sm.a[br], a2 = 0.0;
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    best_am = std::max(best_am, a1 - a2);
                }
                if (t >= 28 && t <= 48) {
                    double b1 = 0, b2 = 0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    best_bm = std::max(best_bm, b1 - b2);
                }
            }
            out.min_a = std::min(out.min_a, best_am);
            out.min_b = std::min(out.min_b, best_bm);
            for (uint32_t t = 0; t < 60; ++t) {
                if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 12000 + br * 100 + t)) return false;
                if (t >= 45) {
                    auto sm = sample_so03(g, st);
                    for (int k = 0; k < 4; ++k) { out.recov_a = std::max(out.recov_a, sm.a[k]); out.recov_b = std::max(out.recov_b, sm.b[k]); }
                }
            }
        } else {
            for (uint32_t t = 0; t <= 48; ++t) {
                if (t <= 16) inject_so03_cue(g, st, br, t, 1.0f);
                if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 10000 + br * 100 + t)) return false;
                auto sm = sample_so03(g, st);
                for (int k = 0; k < 4; ++k) { pk_a = std::max(pk_a, sm.a[k]); pk_b = std::max(pk_b, sm.b[k]); }
            }
            out.nuis = std::max(out.nuis, std::max(pk_a, pk_b));
        }
    }
    auto fb = extract_so02_features(g, base.p2.s);
    out.bgA_act = fb.a_bg_act; out.bgB_act = fb.b_bg_act;
    out.bgA_R = fb.a_bg_R; out.bgB_R = fb.b_bg_R;
    return true;
}

struct G2Res {
    double tf_slow = 0, tf_fast = 0, lin_slow = 0, lin_fast = 0, nl1_slow = 0, nl1_fast = 0;
    double rx_diff = 0, interact = 0, cut_bgb = 0, cut_a2b = 0, shuf_e = 0;
};

static bool run_g2(const So02Graph& g, const So03State& base, const So03Config& cfg,
                   PersistentPool& pool, Watchdog& wd, uint64_t seed, G2Res& out) {
    std::vector<double> ea_slow(120, 0.0), ea_fast(120, 0.0);
    auto run_pulse = [&](bool fast_p, double& pk_b, std::vector<double>& ea_tr) -> bool {
        So03State st = base;
        pk_b = 0.0;
        for (uint32_t t = 0; t < 120; ++t) {
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] == 6) {
                    if (fast_p) { if (t >= 10 && t < 13) { st.p2.s.a[i] = 0.95f; st.p2.s.r[i] = 0.0f; } }
                    else        { if (t >= 10 && t < 44) { st.p2.s.a[i] = 0.50f; st.p2.s.r[i] = 0.0f; } }
                }
            }
            if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::CUT_A_TO_E, seed + 80000 + t)) return false;
            double ea_m = 0; uint32_t ec = 0;
            for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) { ea_m += std::hypot(st.p2.s.a[i], st.p2.s.r[i]); ec++; }
            ea_tr[t] = ec ? ea_m / ec : 0.0;
            auto sm = sample_so03(g, st);
            for (int k = 0; k < 4; ++k) pk_b = std::max(pk_b, sm.b[k]);
        }
        return true;
    };
    if (!run_pulse(false, out.tf_slow, ea_slow)) return false;
    if (!run_pulse(true,  out.tf_fast, ea_fast)) return false;
    out.lin_slow = *std::max_element(ea_slow.begin(), ea_slow.end());
    out.lin_fast = *std::max_element(ea_fast.begin(), ea_fast.end());
    double best_sep = -1e9;
    for (double alpha : {0.80, 0.85, 0.90, 0.93, 0.95, 0.97}) {
        double zs = 0, zf = 0, pks = 0, pkf = 0;
        for (size_t t = 0; t < 120; ++t) {
            zs = alpha * zs + (1.0 - alpha) * ea_slow[t];
            zf = alpha * zf + (1.0 - alpha) * ea_fast[t];
            pks = std::max(pks, zs); pkf = std::max(pkf, zf);
        }
        for (double th : {0.10, 0.15, 0.20, 0.25, 0.30, 0.35}) {
            double ys = (pks > th) ? std::tanh(3.2 * (pks - th)) : 0.0;
            double yf = (pkf > th) ? std::tanh(3.2 * (pkf - th)) : 0.0;
            if (ys - yf > best_sep) { best_sep = ys - yf; out.nl1_slow = ys; out.nl1_fast = yf; }
        }
    }

    // Fixed t=0 exact 0-lag E_A replay
    std::vector<uint32_t> ea_nodes;
    for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
    std::vector<std::vector<float>> rec_x(160), rec_y(160);
    So03State s_live = base;
    std::vector<std::array<double, 4>> live_b(160);
    for (uint32_t t = 0; t < 160; ++t) {
        if (t <= 16) inject_so03_cue(g, s_live, 0, t, 1.0f);
        rec_x[t].resize(ea_nodes.size()); rec_y[t].resize(ea_nodes.size());
        for (size_t k = 0; k < ea_nodes.size(); ++k) { rec_x[t][k] = s_live.p2.s.a[ea_nodes[k]]; rec_y[t][k] = s_live.p2.s.r[ea_nodes[k]]; }
        if (!safe_so03(g, s_live, cfg, pool, wd, t, So02Intervention::NONE, seed + 86000 + t)) return false;
        live_b[t] = sample_so03(g, s_live).b;
    }
    auto replay_b = [&](So02Intervention iv, float boost, std::vector<std::array<double, 4>>& out_b) -> bool {
        So03State sr = base;
        if (boost > 0.0f) for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 12) sr.p2.s.m[i] = std::min(1.0f, sr.p2.s.m[i] + boost);
        out_b.resize(160);
        for (uint32_t t = 0; t < 160; ++t) {
            if (t <= 16) inject_so03_cue(g, sr, 0, t, 1.0f);
            for (size_t k = 0; k < ea_nodes.size(); ++k) { sr.p2.s.a[ea_nodes[k]] = rec_x[t][k]; sr.p2.s.r[ea_nodes[k]] = rec_y[t][k]; }
            if (!safe_so03(g, sr, cfg, pool, wd, t, iv, seed + 86000 + t)) return false;
            out_b[t] = sample_so03(g, sr).b;
        }
        return true;
    };
    std::vector<std::array<double, 4>> rb, rc, rbg, rab, rsh;
    if (!replay_b(So02Intervention::NONE,               0.0f,  rb))  return false;
    if (!replay_b(So02Intervention::NONE,               0.35f, rc))  return false;
    if (!replay_b(So02Intervention::CUT_BG_B_TO_REC_B,  0.0f,  rbg)) return false;
    if (!replay_b(So02Intervention::CUT_A_TO_B,         0.0f,  rab)) return false;
    if (!replay_b(So02Intervention::SHUFFLE_E_DIRECTION,0.0f,  rsh)) return false;
    for (uint32_t t = 0; t < 160; ++t) for (int k = 0; k < 4; ++k) {
        out.rx_diff  = std::max(out.rx_diff,  std::abs(live_b[t][k] - rb[t][k]));
        out.interact = std::max(out.interact, std::abs(rc[t][k] - rb[t][k]));
        out.cut_bgb  = std::max(out.cut_bgb,  rbg[t][k]);
        out.cut_a2b  = std::max(out.cut_a2b,  rab[t][k]);
        out.shuf_e   = std::max(out.shuf_e,   std::abs(rsh[t][k] - rb[t][k]));
    }
    return true;
}

struct G4ArmRes {
    double ua_sub = 0, ub_sub = 0, w_xz = 0, w_xw = 0, pdose = 0;
};
struct G4Summary {
    G4ArmRes no_idle, intact, cut, passive, shuf;
    double shuf_dose_ratio = 0.0;
    double xz_xw_ratio = 0.0;
    bool shuf_dose_ok = true;
    bool sw_ok = true;
};

static bool run_g4_suite(const So02Graph& g, const So03State& base, const So03Config& cfg,
                         PersistentPool& pool, Watchdog& wd, uint64_t seed,
                         const std::vector<std::array<int, 4>>& perms, G4Summary& out) {
    for (size_t vi = 0; vi < perms.size(); ++vi) {
        int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
        uint64_t vb = seed + 300000 + vi * 80000;
        So03State exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            if (!cue_so03(g, exp, cfg, pool, wd, X, 105, sc)) return false; sc += 200;
            if (!cue_so03(g, exp, cfg, pool, wd, Y, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!safe_so03(g, exp, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, sc++)) return false;
            if (!cue_so03(g, exp, cfg, pool, wd, Y, 105, sc)) return false; sc += 200;
            if (!cue_so03(g, exp, cfg, pool, wd, Z, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!safe_so03(g, exp, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, sc++)) return false;
            if (!cue_so03(g, exp, cfg, pool, wd, W, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!safe_so03(g, exp, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, sc++)) return false;
        }

        auto run_arm = [&](uint32_t t_sil, So02Intervention iv, float smag, uint64_t sb, G4ArmRes& res, bool& arm_sw_ok) -> bool {
            So03State st = exp;
            st.p2.s.plastic_dose_accum = 0.0;
            uint64_t sw0 = st.p2.s.sensory_writes, cw0 = st.p2.s.ctx_writes;
            Rng srng(sb ^ 0x9999ULL);
            int cur_shuf = -1, shuf_rem = 0;
            for (uint32_t t = 0; t < t_sil; ++t) {
                int tgt = -1;
                if (iv == So02Intervention::SHUFFLE_INTER_A) {
                    if (shuf_rem <= 0) { if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; } else cur_shuf = -1; }
                    else shuf_rem--;
                    tgt = cur_shuf;
                }
                if (!safe_so03(g, st, cfg, pool, wd, t, iv, sb + t, tgt, smag)) return false;
            }
            if (st.p2.s.sensory_writes != sw0 || st.p2.s.ctx_writes != cw0) {
                arm_sw_ok = false;
                return false;
            }
            res.pdose = st.p2.s.plastic_dose_accum;
            auto wf = extract_so03_w(g, st, cfg);
            res.w_xz = wf[X][Z]; res.w_xw = wf[X][W];

            So03State cur = st;
            double s_ua = 0, s_ub = 0;
            int bz = (Z + 3) % 4, bw = (W + 3) % 4;
            for (int ph = 0; ph < 3; ++ph) {
                if (t_sil > 0 || ph > 0) {
                    for (uint32_t w = 0; w < 220; ++w) {
                        auto sm = sample_so03(g, cur);
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        if (!safe_so03(g, cur, cfg, pool, wd, w, So02Intervention::NONE, sb + 10000 + ph * 800 + w)) return false;
                    }
                }
                So03State sp = cur, snp = cur;
                double za = 0, wa = 0, zan = 0, wan = 0, zb = 0, wb = 0, zbn = 0, wbn = 0;
                for (uint32_t t = 0; t < 225; ++t) {
                    if (t <= 16) inject_so03_cue(g, sp, X, t, 1.0f);
                    if (!safe_so03(g, sp,  cfg, pool, wd, t, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                    if (!safe_so03(g, snp, cfg, pool, wd, t, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                    if (t >= 60 && t <= 220) {
                        auto mp = sample_so03(g, sp), mnp = sample_so03(g, snp);
                        if (t <= 160) { za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]); zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]); }
                        zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]); zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                    }
                }
                s_ua += ((za - zan) - (wa - wan));
                s_ub += ((zb - zbn) - (wb - wbn));
                for (uint32_t adv = 0; adv < 80; ++adv) {
                    if (!safe_so03(g, cur, cfg, pool, wd, adv, So02Intervention::NONE, sb + 16000 + ph * 800 + adv)) return false;
                }
            }
            res.ua_sub = s_ua / 3.0;
            res.ub_sub = s_ub / 3.0;
            return true;
        };

        G4ArmRes a_no, a_int, a_cut, a_pas, a_shuf;
        if (!run_arm(0,    So02Intervention::NONE,        0.0f,  vb + 10000, a_no,  out.sw_ok)) return false;
        if (!run_arm(3500, So02Intervention::NONE,        0.0f,  vb + 20000, a_int, out.sw_ok)) return false;
        if (!run_arm(3500, So02Intervention::CUT_INTER_A, 0.0f,  vb + 30000, a_cut, out.sw_ok)) return false;
        if (!run_arm(3500, So02Intervention::CUT_BG_TO_A, 0.0f,  vb + 40000, a_pas, out.sw_ok)) return false;

        float smag = 0.32f, lo_m = 0.02f, hi_m = 2.50f;
        double sratio = 1.0;
        bool matched = false;
        for (int it = 0; it < 10; ++it) {
            if (!run_arm(3500, So02Intervention::SHUFFLE_INTER_A, smag, vb + 50000, a_shuf, out.sw_ok)) return false;
            if (a_int.pdose > 1e-6 && a_shuf.pdose > 1e-6) {
                sratio = a_shuf.pdose / a_int.pdose;
                if (std::abs(sratio - 1.0) <= 0.05) { matched = true; break; }
                if (sratio > 1.0) hi_m = std::min(hi_m, smag);
                else              lo_m = std::max(lo_m, smag);
                if (it >= 4) {
                    smag = 0.5f * (lo_m + hi_m);
                } else {
                    float step_m = static_cast<float>(smag * std::pow(1.0 / sratio, 0.75));
                    smag = std::clamp(step_m, lo_m, hi_m);
                }
            } else break;
        }
        out.shuf_dose_ok = out.shuf_dose_ok && matched;
        auto add = [](G4ArmRes& dst, const G4ArmRes& src) {
            dst.ua_sub += src.ua_sub; dst.ub_sub += src.ub_sub;
            dst.w_xz += src.w_xz; dst.w_xw += src.w_xw; dst.pdose += src.pdose;
        };
        add(out.no_idle, a_no); add(out.intact, a_int); add(out.cut, a_cut); add(out.passive, a_pas); add(out.shuf, a_shuf);
        out.shuf_dose_ratio += sratio;
        out.xz_xw_ratio += a_int.w_xz / std::max(1e-4, a_int.w_xw);
    }
    double inv = 1.0 / perms.size();
    auto div = [inv](G4ArmRes& r) { r.ua_sub *= inv; r.ub_sub *= inv; r.w_xz *= inv; r.w_xw *= inv; r.pdose *= inv; };
    div(out.no_idle); div(out.intact); div(out.cut); div(out.passive); div(out.shuf);
    out.shuf_dose_ratio *= inv;
    out.xz_xw_ratio *= inv;
    return true;
}

static bool run_track_d_suite(const So02Graph& g, const So03State& base, const So03Config& cfg,
                              PersistentPool& pool, uint64_t seed,
                              const std::vector<std::array<int, 4>>& perms, So03TrackDPairRes& out) {
    out = So03TrackDPairRes{};
    for (size_t vi = 0; vi < perms.size(); ++vi) {
        So03TrackDPairRes pr;
        if (!run_track_d_pair(g, base, cfg, pool, perms[vi], seed + 500000 + vi * 100000, pr, 8)) return false;
        auto acc = [](So03TrackDArmRes& d, const So03TrackDArmRes& s) {
            d.harvest_rate += s.harvest_rate; d.first_move_z += s.first_move_z;
            d.false_alarm_w += s.false_alarm_w; d.mean_lat_z += s.mean_lat_z; d.sa_energy += s.sa_energy;
        };
        acc(out.intact, pr.intact); acc(out.open_loop, pr.open_loop); acc(out.sham_act, pr.sham_act);
        acc(out.cut_a2b, pr.cut_a2b); acc(out.cut_inter, pr.cut_inter); acc(out.passive, pr.passive); acc(out.no_idle, pr.no_idle);
    }
    double inv = 1.0 / perms.size();
    auto div = [inv](So03TrackDArmRes& d) {
        d.harvest_rate *= inv; d.first_move_z *= inv; d.false_alarm_w *= inv; d.mean_lat_z *= inv; d.sa_energy *= inv;
    };
    div(out.intact); div(out.open_loop); div(out.sham_act);
    div(out.cut_a2b); div(out.cut_inter); div(out.passive); div(out.no_idle);
    return true;
}

static std::string json_arm(const G4ArmRes& a) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(5)
       << "{\"ua_sub\":" << a.ua_sub << ",\"ub_sub\":" << a.ub_sub
       << ",\"w_xz\":" << a.w_xz << ",\"w_xw\":" << a.w_xw << "}";
    return os.str();
}

static std::string json_td(const So03TrackDArmRes& a) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4)
       << "{\"harvest\":" << a.harvest_rate << ",\"first_z\":" << a.first_move_z
       << ",\"false_w\":" << a.false_alarm_w << ",\"lat_z\":" << a.mean_lat_z
       << ",\"sa_energy\":" << a.sa_energy << "}";
    return os.str();
}

static std::string json_ts(const TransSummary& t) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4)
       << "{\"ev\":" << t.ev << ",\"e_early\":" << t.e_early << ",\"e_mid\":" << t.e_mid
       << ",\"e_late\":" << t.e_late << ",\"latched\":" << t.latched
       << ",\"H\":" << t.H << ",\"D_dir\":" << t.D_dir << ",\"b_rec\":" << t.b_rec_rate << "}";
    return os.str();
}

struct ModelEval {
    std::string name;
    bool has_g0 = false, has_g1 = false, has_g2 = false, has_g3 = false, has_g4 = false, has_cr = false, has_td = false, has_aged = false;
    bool sw_ok = true;
    bool rescue_ok = true;
    G0Res g0;
    TransSummary g1_cold, g1_seed, g1_cutbg, g1_resbg;
    int g1_res_ev_before = 0, g1_res_ev_after = 0;
    double g1_cuta2b_b = 0.0;
    G2Res g2;
    TransSummary h_none, h_shuf, q1_fwd, q1_rev, q2_fwd, q2_rev;
    G4Summary g4;
    TransSummary cr_sil1, cr_sil2;
    PhaseProbeRes aged;
    So03TrackDPairRes td;
    double wall_sec = 0.0;
};

static std::string model_to_json(const ModelEval& m) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(5) << "{\n";
    os << "      \"name\": \"" << m.name << "\",\n";
    os << "      \"sw_ok\": " << (m.sw_ok ? "true" : "false") << ",\n";
    os << "      \"wall_sec\": " << m.wall_sec;
    if (m.has_g0) {
        os << ",\n      \"g0\": {\"min_a\":" << m.g0.min_a << ",\"min_b\":" << m.g0.min_b
           << ",\"nuis\":" << m.g0.nuis << ",\"bgA_act\":" << m.g0.bgA_act << ",\"bgB_act\":" << m.g0.bgB_act
           << ",\"bgA_R\":" << m.g0.bgA_R << ",\"bgB_R\":" << m.g0.bgB_R << "}";
    }
    if (m.has_g1) {
        os << ",\n      \"g1\": {\"cold\":" << json_ts(m.g1_cold) << ",\"seeded\":" << json_ts(m.g1_seed)
           << ",\"cut_bg\":" << json_ts(m.g1_cutbg) << ",\"rescue_bg\":" << json_ts(m.g1_resbg)
           << ",\"rescue_ev_before\":" << m.g1_res_ev_before << ",\"rescue_ev_after\":" << m.g1_res_ev_after
           << ",\"rescue_ok\":" << (m.rescue_ok ? "true" : "false")
           << ",\"cut_a2b_max_b\":" << m.g1_cuta2b_b << "}";
    }
    if (m.has_g2) {
        os << ",\n      \"g2\": {\"tf_slow\":" << m.g2.tf_slow << ",\"tf_fast\":" << m.g2.tf_fast
           << ",\"lin_slow\":" << m.g2.lin_slow << ",\"lin_fast\":" << m.g2.lin_fast
           << ",\"nl1_slow\":" << m.g2.nl1_slow << ",\"nl1_fast\":" << m.g2.nl1_fast
           << ",\"rx_diff\":" << m.g2.rx_diff << ",\"interact\":" << m.g2.interact
           << ",\"cut_bgb\":" << m.g2.cut_bgb << ",\"cut_a2b\":" << m.g2.cut_a2b << ",\"shuf_e\":" << m.g2.shuf_e << "}";
    }
    if (m.has_g3) {
        os << ",\n      \"g3\": {\"h_none\":" << json_ts(m.h_none) << ",\"h_shuf\":" << json_ts(m.h_shuf)
           << ",\"c1_fwd\":" << json_ts(m.q1_fwd) << ",\"c1_rev\":" << json_ts(m.q1_rev)
           << ",\"c2_fwd\":" << json_ts(m.q2_fwd) << ",\"c2_rev\":" << json_ts(m.q2_rev) << "}";
    }
    if (m.has_g4) {
        os << ",\n      \"g4\": {\"no_idle\":" << json_arm(m.g4.no_idle) << ",\"intact\":" << json_arm(m.g4.intact)
           << ",\"cut\":" << json_arm(m.g4.cut) << ",\"passive\":" << json_arm(m.g4.passive)
           << ",\"shuf\":" << json_arm(m.g4.shuf) << ",\"shuf_dose_ratio\":" << m.g4.shuf_dose_ratio
           << ",\"shuf_dose_ok\":" << (m.g4.shuf_dose_ok ? "true" : "false")
           << ",\"xz_xw_ratio\":" << m.g4.xz_xw_ratio << "}";
    }
    if (m.has_cr) {
        os << ",\n      \"cr\": {\"sil1\":" << json_ts(m.cr_sil1) << ",\"sil2\":" << json_ts(m.cr_sil2) << "}";
    }
    if (m.has_aged) {
        os << ",\n      \"aged_intact\": {\"min_a\":" << m.aged.min_a << ",\"mean_a\":" << m.aged.mean_a
           << ",\"min_b\":" << m.aged.min_b << ",\"acc_a\":" << m.aged.acc_a << ",\"phase_4of4\":" << m.aged.phase_4of4 << "}";
    }
    if (m.has_td) {
        os << ",\n      \"track_d\": {\"intact\":" << json_td(m.td.intact) << ",\"open_loop\":" << json_td(m.td.open_loop)
           << ",\"sham\":" << json_td(m.td.sham_act) << ",\"cut_a2b\":" << json_td(m.td.cut_a2b)
           << ",\"cut_inter\":" << json_td(m.td.cut_inter) << ",\"passive\":" << json_td(m.td.passive)
           << ",\"no_idle\":" << json_td(m.td.no_idle) << "}";
    }
    os << "\n    }";
    return os.str();
}

static bool write_json_file(const std::string& path, const std::string& mode, uint32_t N, uint64_t seed,
                            const std::vector<ModelEval>& evals) {
    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << "{\n  \"mode\": \"" << mode << "\",\n  \"N\": " << N << ",\n  \"seed\": " << seed << ",\n  \"models\": [\n";
    for (size_t i = 0; i < evals.size(); ++i) {
        ofs << "    " << model_to_json(evals[i]) << (i + 1 < evals.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return true;
}

static bool run_full_battery(uint32_t N, uint64_t seed, const So03Config& cfg, const std::string& mname,
                             PersistentPool& pool, Watchdog& wd, bool full_g1_12k, bool do_g3,
                             const std::vector<std::array<int, 4>>& g4_perms, bool do_cr, bool do_td,
                             const std::array<int, 4>& c1, const std::array<int, 4>& c2, ModelEval& me) {
    auto tm0 = std::chrono::steady_clock::now();
    me.name = mname;
    uint32_t num_groups = std::max(1u, N / 65536u);
    So02Graph g = build_so02_graph(N, num_groups, seed, cfg.p2.base.b_angle_jitter);
    if (!g.audit.zero_leakage_ok()) {
        std::cerr << "[FAIL] Graph zero-leakage audit failed for N=" << N << " seed=" << seed << "\n";
        return false;
    }

    So03State base;
    base.init(g, cfg, seed + 111);
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_so03(g, base, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, seed + 1000 + t)) return false;
    }

    if (!run_g0(g, base, cfg, pool, wd, seed, me.g0)) return false;
    me.has_g0 = true;

    // G1
    {
        uint32_t t_g1 = full_g1_12k ? 12000 : 6000;
        const std::array<int, 4> cfwd = {1, 2, 3, 0};
        auto run_g1_arm = [&](uint32_t t_sil, bool seeded, So02Intervention iv, bool rescue_mode, uint64_t sb, TransSummary& ts, double* max_b) -> bool {
            So03State st = base;
            if (seeded) if (!cue_so03(g, st, cfg, pool, wd, 0, 80, sb)) return false;
            uint64_t sw0 = st.p2.s.sensory_writes, cw0 = st.p2.s.ctx_writes;
            ContiguousEventDetector det;
            for (uint32_t t = 0; t < t_sil; ++t) {
                So02Intervention step_iv = rescue_mode ? ((t < 1500) ? So02Intervention::CUT_BG_TO_A : So02Intervention::NONE) : iv;
                if (!safe_so03(g, st, cfg, pool, wd, t, step_iv, sb + 1000 + t)) return false;
                auto sm = sample_so03(g, st);
                det.update(t, sm);
                if (max_b) for (int k = 0; k < 4; ++k) *max_b = std::max(*max_b, sm.b[k]);
            }
            if (st.p2.s.sensory_writes != sw0 || st.p2.s.ctx_writes != cw0) {
                me.sw_ok = false;
                return false;
            }
            det.finalize(t_sil);
            ts = summarize_contig(det, t_sil, cfwd);
            if (rescue_mode) {
                int ev_b = 0, ev_a = 0;
                for (const auto& ev : det.events) {
                    if (ev.t_start < 1500) ev_b++;
                    else ev_a++;
                }
                me.g1_res_ev_before = ev_b;
                me.g1_res_ev_after = ev_a;
                me.rescue_ok = (ev_b == 0 && ev_a > 0);
            }
            return true;
        };
        if (!run_g1_arm(t_g1, false, So02Intervention::NONE, false, seed + 20000, me.g1_cold, nullptr)) return false;
        if (!run_g1_arm(t_g1, true,  So02Intervention::NONE, false, seed + 30000, me.g1_seed, nullptr)) return false;
        if (full_g1_12k) {
            if (!run_g1_arm(4000, true, So02Intervention::CUT_BG_TO_A, false, seed + 40000, me.g1_cutbg, nullptr)) return false;
            if (!run_g1_arm(4000, true, So02Intervention::NONE,        true,  seed + 50000, me.g1_resbg, nullptr)) return false;
            TransSummary dum;
            if (!run_g1_arm(4000, true, So02Intervention::CUT_A_TO_B,  false, seed + 60000, dum, &me.g1_cuta2b_b)) return false;
        }
        me.has_g1 = true;
    }

    if (!run_g2(g, base, cfg, pool, wd, seed, me.g2)) return false;
    me.has_g2 = true;

    if (do_g3) {
        auto run_g3_arm = [&](const std::array<int, 4>& cyc, bool rev, bool shuf, bool none, uint64_t sb, TransSummary& out) -> bool {
            std::array<int, 4> fwd_next = {};
            for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
            So03State st = base;
            uint64_t sc = sb;
            if (none) {
                for (uint32_t t = 0; t < 2100; ++t) if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::NONE, sc++)) return false;
            } else {
                std::vector<int> seq;
                if (shuf) { std::array<int, 20> bal = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2}; for (int idx : bal) seq.push_back(cyc[idx]); }
                else { for (int r = 0; r < 5; ++r) { if (!rev) for (int k = 0; k < 4; ++k) seq.push_back(cyc[k]); else for (int k = 3; k >= 0; --k) seq.push_back(cyc[k]); } }
                for (int c : seq) { if (!cue_so03(g, st, cfg, pool, wd, c, 105, sc)) return false; sc += 200; }
            }
            uint64_t sw0 = st.p2.s.sensory_writes, cw0 = st.p2.s.ctx_writes;
            ContiguousEventDetector det;
            for (uint32_t t = 0; t < 4000; ++t) {
                if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::NONE, sc++)) return false;
                det.update(t, sample_so03(g, st));
            }
            if (st.p2.s.sensory_writes != sw0 || st.p2.s.ctx_writes != cw0) {
                me.sw_ok = false;
                return false;
            }
            det.finalize(4000);
            out = summarize_contig(det, 4000, fwd_next);
            return true;
        };
        if (!run_g3_arm(c1, false, false, true,  seed + 100000, me.h_none)) return false;
        if (!run_g3_arm(c1, false, true,  false, seed + 120000, me.h_shuf)) return false;
        if (!run_g3_arm(c1, false, false, false, seed + 140000, me.q1_fwd)) return false;
        if (!run_g3_arm(c1, true,  false, false, seed + 160000, me.q1_rev)) return false;
        if (!run_g3_arm(c2, false, false, false, seed + 180000, me.q2_fwd)) return false;
        if (!run_g3_arm(c2, true,  false, false, seed + 200000, me.q2_rev)) return false;
        me.has_g3 = true;
    }

    if (!g4_perms.empty()) {
        if (!run_g4_suite(g, base, cfg, pool, wd, seed, g4_perms, me.g4)) return false;
        me.sw_ok = me.sw_ok && me.g4.sw_ok;
        me.has_g4 = true;
    }

    if (do_cr) {
        const std::array<int, 4> cfwd = {1, 2, 3, 0};
        So03State st = base; uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { if (!cue_so03(g, st, cfg, pool, wd, c, 105, sc)) return false; sc += 200; }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 4000; ++t) { if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::NONE, sc++)) return false; d1.update(t, sample_so03(g, st)); }
        d1.finalize(4000); me.cr_sil1 = summarize_contig(d1, 4000, cfwd);

        for (int r = 0; r < 8; ++r) for (int c : {3,2,1,0}) { if (!cue_so03(g, st, cfg, pool, wd, c, 105, sc)) return false; sc += 200; }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 5000; ++t) { if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::NONE, sc++)) return false; d2.update(t, sample_so03(g, st)); }
        d2.finalize(5000); me.cr_sil2 = summarize_contig(d2, 5000, cfwd);
        me.has_cr = true;

        if (!run_aged_probe(g, st, cfg, pool, wd, seed + 740000, me.aged)) return false;
        me.has_aged = true;
    } else {
        // Standalone 4-phase Aged_INTACT after Sil1
        So03State st = base; uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) for (int c : {0,1,2,3}) { if (!cue_so03(g, st, cfg, pool, wd, c, 105, sc)) return false; sc += 200; }
        for (uint32_t t = 0; t < 2000; ++t) if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::NONE, sc++)) return false;
        if (!run_aged_probe(g, st, cfg, pool, wd, seed + 740000, me.aged)) return false;
        me.has_aged = true;
    }

    if (do_td && !g4_perms.empty()) {
        if (!run_track_d_suite(g, base, cfg, pool, seed, g4_perms, me.td)) return false;
        me.has_td = true;
    }

    me.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "discovery";
    std::string out_dir = "runs/so03_disc";
    double max_wall = 300.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if ((a == "--max_wall" || a == "--max-wall") && i + 1 < argc) max_wall = std::stod(argv[++i]);
    }
    std::filesystem::create_directories(out_dir);

    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + max_wall;
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    PersistentPool pool(18, true);

    const std::array<int, 4> disc_c1 = {0, 2, 1, 3}, disc_c2 = {2, 0, 3, 1};
    const std::vector<std::array<int, 4>> disc_perms = {{0,1,2,3}, {1,2,3,0}};

    const std::array<int, 4> hold_q1 = {0, 3, 1, 2}, hold_q2 = {1, 0, 3, 2};
    const std::vector<std::array<int, 4>> hold_perms4 = {{0,3,2,1}, {1,2,0,3}, {2,0,3,1}, {3,1,0,2}};
    const std::vector<std::array<int, 4>> hold_perms2 = {{0,3,2,1}, {1,2,0,3}};

    if (mode == "discovery") {
        uint64_t sd = 4001ULL;
        std::vector<ModelEval> evals;
        for (auto cand : {So03Candidate::M5_REF, So03Candidate::P1_MOD_STP, So03Candidate::P2_BG_ADAPT, So03Candidate::P3_TWOPOOL_GEN}) {
            So03Config cfg = make_so03_config(cand);
            ModelEval me;
            bool do_td = (cand != So03Candidate::P1_MOD_STP);
            if (!run_full_battery(65536, sd, cfg, so03_candidate_name(cand), pool, wd, false, true, disc_perms, true, do_td, disc_c1, disc_c2, me)) {
                std::cerr << "[ABORT] discovery failed on " << so03_candidate_name(cand) << "\n";
                return 1;
            }
            std::printf("[DISC 65k] %-18s | G0(minA=%.3f nuis=%.5f) | Aged(minA=%.3f acc=%.3f) | G3(P1f=%.3f P2f=%.3f) | G4(UA=%.3f UB=%.3f %.2fx shufR=%.3f ok=%d) | CR(%.2f->%.2f) | TD(int=%.3f sham=%.3f) | sw_ok=%d | %.1fs\n",
                        me.name.c_str(), me.g0.min_a, me.g0.nuis, me.aged.min_a, me.aged.acc_a, me.q1_fwd.D_dir, me.q2_fwd.D_dir,
                        me.g4.intact.ua_sub, me.g4.intact.ub_sub, me.g4.xz_xw_ratio, me.g4.shuf_dose_ratio, (int)me.g4.shuf_dose_ok,
                        me.cr_sil1.D_dir, me.cr_sil2.D_dir,
                        me.has_td ? me.td.intact.harvest_rate : -1.0, me.has_td ? me.td.sham_act.harvest_rate : -1.0,
                        (int)me.sw_ok, me.wall_sec);
            std::fflush(stdout);
            evals.push_back(me);
        }
        write_json_file(out_dir + "/disc_65k_seed4001.json", mode, 65536, sd, evals);
    } else if (mode == "holdout65k") {
        for (uint64_t sd : {99501ULL, 99502ULL, 99503ULL, 99504ULL}) {
            std::vector<ModelEval> evals;
            for (auto cand : {So03Candidate::M5_REF, So03Candidate::P1_MOD_STP, So03Candidate::P2_BG_ADAPT, So03Candidate::P3_TWOPOOL_GEN}) {
                So03Config cfg = make_so03_config(cand);
                ModelEval me;
                bool do_td = (cand != So03Candidate::P1_MOD_STP);
                if (!run_full_battery(65536, sd, cfg, so03_candidate_name(cand), pool, wd, true, true, hold_perms4, true, do_td, hold_q1, hold_q2, me)) return 1;
                evals.push_back(me);
            }
            write_json_file(out_dir + "/holdout65k_seed" + std::to_string(sd) + ".json", mode, 65536, sd, evals);
        }
    } else if (mode == "holdout256k") {
        for (uint64_t sd : {99601ULL, 99602ULL}) {
            std::vector<ModelEval> evals;
            for (auto cand : {So03Candidate::M5_REF, So03Candidate::P1_MOD_STP, So03Candidate::P2_BG_ADAPT}) {
                So03Config cfg = make_so03_config(cand);
                ModelEval me;
                if (!run_full_battery(262144, sd, cfg, so03_candidate_name(cand), pool, wd, false, false, hold_perms2, false, true, hold_q1, hold_q2, me)) return 1;
                evals.push_back(me);
            }
            write_json_file(out_dir + "/holdout256k_seed" + std::to_string(sd) + ".json", mode, 262144, sd, evals);
        }
    } else if (mode == "long50k") {
        for (uint64_t sd : {99501ULL, 99502ULL}) {
            So02Graph g = build_so02_graph(65536, 1, sd, so02_m5_default().base.b_angle_jitter);
            if (!g.audit.zero_leakage_ok()) return 1;
            std::ofstream ofs(out_dir + "/long50k_seed" + std::to_string(sd) + ".json");
            ofs << "{\n  \"mode\": \"long50k\", \"N\": 65536, \"seed\": " << sd << ", \"models\": [\n";
            int mi = 0;
            for (auto cand : {So03Candidate::P1_MOD_STP, So03Candidate::P2_BG_ADAPT}) {
                So03Config cfg = make_so03_config(cand);
                So03State st; st.init(g, cfg, sd + 111);
                for (uint32_t t = 0; t < 400; ++t) if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, sd + 1000 + t)) return 1;
                uint64_t sw0 = st.p2.s.sensory_writes, cw0 = st.p2.s.ctx_writes;
                std::array<ContiguousEventDetector, 5> wins;
                for (uint32_t t = 0; t < 50000; ++t) {
                    if (!safe_so03(g, st, cfg, pool, wd, t, So02Intervention::NONE, sd + 50000 + t)) return 1;
                    wins[t / 10000].update(t % 10000, sample_so03(g, st));
                }
                bool l_sw_ok = (st.p2.s.sensory_writes == sw0 && st.p2.s.ctx_writes == cw0);
                if (!l_sw_ok) return 1;
                PhaseProbeRes aged50k;
                if (!run_aged_probe(g, st, cfg, pool, wd, sd + 900000, aged50k)) return 1;
                auto fb = extract_so02_features(g, st.p2.s);
                ofs << "    {\"name\":\"" << so03_candidate_name(cand) << "\",\"sw_ok\":" << (l_sw_ok ? "true" : "false")
                    << ",\"bgA_act\":" << fb.a_bg_act << ",\"bgB_act\":" << fb.b_bg_act
                    << ",\"bgA_R\":" << fb.a_bg_R << ",\"bgB_R\":" << fb.b_bg_R
                    << ",\"aged50k\":{\"min_a\":" << aged50k.min_a << ",\"mean_a\":" << aged50k.mean_a << ",\"acc_a\":" << aged50k.acc_a << ",\"phase_4of4\":" << aged50k.phase_4of4 << "}"
                    << ",\"windows\":[";
                for (int w = 0; w < 5; ++w) {
                    wins[w].finalize(10000);
                    auto ts = summarize_contig(wins[w], 10000, {1,2,3,0});
                    ofs << json_ts(ts) << (w < 4 ? "," : "");
                }
                ofs << "]}" << (mi == 0 ? "," : "") << "\n";
                mi++;
            }
            ofs << "  ]\n}\n";
        }
    } else if (mode == "ablation65k") {
        for (uint64_t sd : {99501ULL, 99502ULL, 99503ULL, 99504ULL}) {
            So02Graph g = build_so02_graph(65536, 1, sd, so02_m5_default().base.b_angle_jitter);
            if (!g.audit.zero_leakage_ok()) return 1;
            std::vector<ModelEval> evals;
            auto run_p1_abl = [&](const std::string& nm, So03Ablation abl) -> bool {
                So03Config cfg = make_so03_config(So03Candidate::P1_MOD_STP, abl);
                ModelEval me;
                return run_full_battery(65536, sd, cfg, nm, pool, wd, false, false, {}, false, false, hold_q1, hold_q2, me) && (evals.push_back(me), true);
            };
            if (!run_p1_abl("P1_intact",   So03Ablation{})) return 1;
            if (!run_p1_abl("P1_no_stp",   So03Ablation{true,  false, false, false})) return 1;
            if (!run_p1_abl("P1_no_bore",  So03Ablation{false, true,  false, false})) return 1;
            if (!run_p1_abl("P1_no_nov",   So03Ablation{false, false, true,  false})) return 1;

            auto run_p2_abl = [&](const std::string& nm, So03Ablation abl) -> bool {
                So03Config cfg = make_so03_config(So03Candidate::P2_BG_ADAPT, abl);
                ModelEval me;
                return run_full_battery(65536, sd, cfg, nm, pool, wd, false, false, hold_perms2, false, true, hold_q1, hold_q2, me) && (evals.push_back(me), true);
            };
            if (!run_p2_abl("P2_intact",      So03Ablation{})) return 1;
            if (!run_p2_abl("P2_no_bg_adapt", So03Ablation{false, false, false, true})) return 1;

            write_json_file(out_dir + "/ablation65k_seed" + std::to_string(sd) + ".json", mode, 65536, sd, evals);
        }
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    return 0;
}
