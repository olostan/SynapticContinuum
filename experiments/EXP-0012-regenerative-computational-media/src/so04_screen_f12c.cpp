#include "so04_family_f12.hpp"
#include "so03_track_d.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

inline bool cue_f12(const So02Graph& g, So04F12State& st, const So04F12Config& cfg,
                    PersistentPool& pool, int br, uint32_t steps, uint64_t sb) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.p2.s, br, t, 1.0f);
        if (!step_so04_f12(g, st, cfg, pool, So02Intervention::NONE, sb + t)) return false;
    }
    return true;
}

inline FastActSample sample_f12(const So02Graph& g, const So04F12State& st) {
    return sample_ab_means(g, st.p2.s);
}

struct AgedRes {
    double acc_a = 0.0, min_a = 0.0;
    int pass = 0, self_refract = 0, rival_preempt = 0, late_arrival = 0;
};

static bool run_aged_f12(const So02Graph& g, const So04F12State& base, const So04F12Config& cfg,
                         PersistentPool& pool, uint64_t seed, AgedRes& out) {
    So04F12State st = base;
    uint64_t sc = seed + 700000;
    int k_last = -1;
    auto track_last = [&](const FastActSample& sm) {
        int km = 0;
        for (int k = 1; k < 4; ++k) if (sm.a[k] > sm.a[km]) km = k;
        if (sm.a[km] >= 0.22) k_last = km;
    };
    for (int r = 0; r < 5; ++r) {
        for (int c : {0, 1, 2, 3}) {
            for (uint32_t t = 0; t < 105; ++t) {
                if (t <= 16) inject_so02_cue(g, st.p2.s, c, t, 1.0f);
                if (!step_so04_f12(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                track_last(sample_f12(g, st));
            }
            sc += 95;
        }
    }
    for (uint32_t t = 0; t < 2000; ++t) {
        if (!step_so04_f12(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
        track_last(sample_f12(g, st));
    }

    uint64_t sb = seed + 740000;
    So04F12State anchor = st;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_f12(g, anchor);
        track_last(sm);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        if (!step_so04_f12(g, anchor, cfg, pool, So02Intervention::NONE, sb + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    out = AgedRes{};
    out.min_a = 1e9;
    for (size_t pi = 0; pi < waits.size(); ++pi) {
        So04F12State ph = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!step_so04_f12(g, ph, cfg, pool, So02Intervention::NONE, sb + 1000 + pi * 100 + w)) return false;
        }
        std::array<double, 4> q_mean{};
        std::array<int, 4> q_cnt{};
        for (uint32_t i = 0; i < g.N; ++i) {
            if (g.role[i] >= 1 && g.role[i] <= 4) {
                int k = static_cast<int>(g.role[i]) - 1;
                q_mean[k] += ph.p2.s.q[i];
                q_cnt[k]++;
            }
        }
        for (int k = 0; k < 4; ++k) if (q_cnt[k] > 0) q_mean[k] /= q_cnt[k];

        for (int br = 0; br < 4; ++br) {
            So04F12State pr = ph;
            double best_a = -1e9;
            int best_aw = -1;
            std::array<double, 4> pk{};
            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so02_cue(g, pr.p2.s, br, t, 1.0f);
                auto sm = sample_f12(g, pr);
                for (int k = 0; k < 4; ++k) pk[k] = std::max(pk[k], sm.a[k]);
                if (t >= 18 && t <= 42) {
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (!step_so04_f12(g, pr, cfg, pool, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t)) return false;
            }
            int k_win = static_cast<int>(std::max_element(pk.begin(), pk.end()) - pk.begin());
            if (best_aw == br && best_a > 0.0) out.pass++;
            else if (br == k_last || q_mean[br] > 0.25) out.self_refract++;
            else if (k_win != br && pk[k_win] > 0.12) out.rival_preempt++;
            else out.late_arrival++;
            out.min_a = std::min(out.min_a, best_a);
        }
    }
    out.acc_a = static_cast<double>(out.pass) / 16.0;
    return true;
}

struct G4Arm {
    double ua = 0, ub = 0;
    double w_xy = 0, w_yz = 0, w_xz = 0, w_xw = 0;
    double za = 0, wa = 0, zan = 0, wan = 0, zb = 0, wb = 0;
};
struct G4Res { G4Arm intact, cut, passive; };

static bool run_g4_diag_f12(const So02Graph& g, const So04F12State& base, const So04F12Config& cfg,
                            PersistentPool& pool, uint64_t seed, const std::vector<std::array<int, 4>>& perms,
                            So02Intervention iti_iv, G4Res& out) {
    out = G4Res{};
    for (size_t vi = 0; vi < perms.size(); ++vi) {
        int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
        uint64_t vb = seed + 300000 + vi * 80000 + ((iti_iv == So02Intervention::NONE) ? 0 : 400000);
        So04F12State exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            if (!cue_f12(g, exp, cfg, pool, X, 105, sc)) return false; sc += 200;
            if (!cue_f12(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!step_so04_f12(g, exp, cfg, pool, iti_iv, sc++)) return false;
            if (!cue_f12(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
            if (!cue_f12(g, exp, cfg, pool, Z, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!step_so04_f12(g, exp, cfg, pool, iti_iv, sc++)) return false;
            if (!cue_f12(g, exp, cfg, pool, W, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!step_so04_f12(g, exp, cfg, pool, iti_iv, sc++)) return false;
        }

        auto run_arm = [&](uint32_t t_sil, So02Intervention iv, uint64_t sb, G4Arm& res) -> bool {
            So04F12State st = exp;
            for (uint32_t t = 0; t < t_sil; ++t) {
                if (!step_so04_f12(g, st, cfg, pool, iv, sb + t)) return false;
            }
            auto wf = extract_p2_total_w(g, st.p2, cfg.p2);
            res.w_xy = wf[X][Y]; res.w_yz = wf[Y][Z];
            res.w_xz = wf[X][Z]; res.w_xw = wf[X][W];

            So04F12State cur = st;
            double s_ua = 0, s_ub = 0, s_za = 0, s_wa = 0, s_zan = 0, s_wan = 0, s_zb = 0, s_wb = 0;
            int bz = (Z + 3) % 4, bw = (W + 3) % 4;
            for (int ph = 0; ph < 3; ++ph) {
                if (t_sil > 0 || ph > 0) {
                    for (uint32_t w = 0; w < 220; ++w) {
                        auto sm = sample_f12(g, cur);
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + 10000 + ph * 800 + w)) return false;
                    }
                }
                So04F12State sp = cur, snp = cur;
                double za = 0, wa = 0, zan = 0, wan = 0, zb = 0, wb = 0, zbn = 0, wbn = 0;
                for (uint32_t t = 0; t < 225; ++t) {
                    if (t <= 16) inject_so02_cue(g, sp.p2.s, X, t, 1.0f);
                    if (!step_so04_f12(g, sp,  cfg, pool, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                    if (!step_so04_f12(g, snp, cfg, pool, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                    if (t >= 60 && t <= 220) {
                        auto mp = sample_f12(g, sp), mnp = sample_f12(g, snp);
                        if (t <= 160) { za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]); zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]); }
                        zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]); zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                    }
                }
                s_ua += ((za - zan) - (wa - wan));
                s_ub += ((zb - zbn) - (wb - wbn));
                s_za += za; s_wa += wa; s_zan += zan; s_wan += wan; s_zb += zb; s_wb += wb;
                for (uint32_t adv = 0; adv < 80; ++adv) {
                    if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + 16000 + ph * 800 + adv)) return false;
                }
            }
            res.ua = s_ua / 3.0; res.ub = s_ub / 3.0;
            res.za = s_za / 3.0; res.wa = s_wa / 3.0; res.zan = s_zan / 3.0; res.wan = s_wan / 3.0;
            res.zb = s_zb / 3.0; res.wb = s_wb / 3.0;
            return true;
        };

        G4Arm a_int, a_cut, a_pas;
        if (!run_arm(3500, So02Intervention::NONE,        vb + 20000, a_int)) return false;
        if (!run_arm(3500, So02Intervention::CUT_INTER_A, vb + 30000, a_cut)) return false;
        if (!run_arm(3500, So02Intervention::CUT_BG_TO_A, vb + 40000, a_pas)) return false;

        auto add = [](G4Arm& d, const G4Arm& s) {
            d.ua += s.ua; d.ub += s.ub;
            d.w_xy += s.w_xy; d.w_yz += s.w_yz; d.w_xz += s.w_xz; d.w_xw += s.w_xw;
            d.za += s.za; d.wa += s.wa; d.zan += s.zan; d.wan += s.wan; d.zb += s.zb; d.wb += s.wb;
        };
        add(out.intact, a_int); add(out.cut, a_cut); add(out.passive, a_pas);
    }
    double inv = 1.0 / perms.size();
    auto div = [inv](G4Arm& d) {
        d.ua *= inv; d.ub *= inv; d.w_xy *= inv; d.w_yz *= inv; d.w_xz *= inv; d.w_xw *= inv;
        d.za *= inv; d.wa *= inv; d.zan *= inv; d.wan *= inv; d.zb *= inv; d.wb *= inv;
    };
    div(out.intact); div(out.cut); div(out.passive);
    return true;
}

struct G2FactRes { double bgb_m_h0 = 0, bgb_m_h1 = 0, intact_ctx = 0, cut_bgb_ctx = 0; };

static bool run_g2_fact_f12(const So02Graph& g, const So04F12State& base, const So04F12Config& cfg,
                            PersistentPool& pool, uint64_t seed, G2FactRes& out) {
    std::vector<uint32_t> ea_nodes;
    for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
    std::vector<std::vector<float>> rec_x(160), rec_y(160);
    So04F12State s_live = base;
    for (uint32_t t = 0; t < 160; ++t) {
        if (t <= 16) inject_so02_cue(g, s_live.p2.s, 0, t, 1.0f);
        rec_x[t].resize(ea_nodes.size()); rec_y[t].resize(ea_nodes.size());
        for (size_t k = 0; k < ea_nodes.size(); ++k) {
            rec_x[t][k] = s_live.p2.s.a[ea_nodes[k]];
            rec_y[t][k] = s_live.p2.s.r[ea_nodes[k]];
        }
        if (!step_so04_f12(g, s_live, cfg, pool, So02Intervention::NONE, seed + 86000 + t)) return false;
    }

    auto mean_bgb_m = [&](const So04F12State& st) {
        double s = 0; int c = 0;
        for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 12) { s += st.p2.s.m[i]; c++; }
        return c ? s / c : 0.0;
    };

    So04F12State h0 = base, h1 = base;
    uint64_t sh = seed + 90000;
    for (int r = 0; r < 2; ++r) for (int c : {0, 1, 2, 3}) { if (!cue_f12(g, h1, cfg, pool, c, 105, sh)) return false; sh += 200; }
    for (uint32_t t = 0; t < 120; ++t) {
        auto sm = sample_f12(g, h1);
        if (t >= 30 && std::max({sm.b[0], sm.b[1], sm.b[2], sm.b[3]}) < 0.05) break;
        if (!step_so04_f12(g, h1, cfg, pool, So02Intervention::NONE, sh++)) return false;
    }
    out.bgb_m_h0 = mean_bgb_m(h0);
    out.bgb_m_h1 = mean_bgb_m(h1);

    auto replay = [&](const So04F12State& init_st, bool emit_on, bool cut_bgb,
                      std::vector<std::array<double, 4>>& out_b) -> bool {
        So04F12State sr = init_st;
        out_b.resize(160);
        So02Intervention iv = cut_bgb ? So02Intervention::CUT_BG_B_TO_REC_B : So02Intervention::CUT_A_TO_E;
        for (uint32_t t = 0; t < 160; ++t) {
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                sr.p2.s.a[ea_nodes[k]] = emit_on ? rec_x[t][k] : 0.0f;
                sr.p2.s.r[ea_nodes[k]] = emit_on ? rec_y[t][k] : 0.0f;
            }
            if (!step_so04_f12(g, sr, cfg, pool, iv, seed + 88000 + t)) return false;
            out_b[t] = sample_f12(g, sr).b;
        }
        return true;
    };

    std::vector<std::array<double, 4>> h0e, h0n, h1e, h1n, ch0e, ch0n, ch1e, ch1n;
    if (!replay(h0, true,  false, h0e)) return false;
    if (!replay(h0, false, false, h0n)) return false;
    if (!replay(h1, true,  false, h1e)) return false;
    if (!replay(h1, false, false, h1n)) return false;
    if (!replay(h0, true,  true,  ch0e)) return false;
    if (!replay(h0, false, true,  ch0n)) return false;
    if (!replay(h1, true,  true,  ch1e)) return false;
    if (!replay(h1, false, true,  ch1n)) return false;

    out.intact_ctx = 0; out.cut_bgb_ctx = 0;
    for (uint32_t t = 0; t < 160; ++t) for (int k = 0; k < 4; ++k) {
        out.intact_ctx = std::max(out.intact_ctx, std::abs((h1e[t][k] - h1n[t][k]) - (h0e[t][k] - h0n[t][k])));
        out.cut_bgb_ctx = std::max(out.cut_bgb_ctx, std::abs((ch1e[t][k] - ch1n[t][k]) - (ch0e[t][k] - ch0n[t][k])));
    }
    return true;
}

struct TdRes { double harv = 0, fmz = 0, faw = 0, sham_harv = 0; };

static bool run_td_f12(const So02Graph& g, const So04F12State& base, const So04F12Config& cfg,
                       PersistentPool& pool, uint64_t seed, const std::vector<std::array<int, 4>>& perms,
                       TdRes& out) {
    out = TdRes{};
    const So03TrackDConfig tc;
    for (size_t vi = 0; vi < perms.size(); ++vi) {
        int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
        uint64_t vb = seed + 500000 + vi * 100000;
        So04F12State exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            if (!cue_f12(g, exp, cfg, pool, X, 105, sc)) return false; sc += 200;
            if (!cue_f12(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!step_so04_f12(g, exp, cfg, pool, So02Intervention::NONE, sc++)) return false;
            if (!cue_f12(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
            if (!cue_f12(g, exp, cfg, pool, Z, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!step_so04_f12(g, exp, cfg, pool, So02Intervention::NONE, sc++)) return false;
            if (!cue_f12(g, exp, cfg, pool, W, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t) if (!step_so04_f12(g, exp, cfg, pool, So02Intervention::NONE, sc++)) return false;
        }

        auto eval_td = [&](const std::vector<std::vector<int>>* sham_pos, uint64_t sb,
                           std::vector<std::vector<int>>* rec_pos, double& hr, double& fz, double& fw) -> bool {
            So04F12State cur = exp;
            for (uint32_t t = 0; t < 3500; ++t) if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + t)) return false;
            const int ntr = 8;
            if (rec_pos) rec_pos->resize(ntr);
            double hh = 0, ffz = 0, ffw = 0;
            for (int tr = 0; tr < ntr; ++tr) {
                for (uint32_t w = 0; w < 220; ++w) {
                    auto sm = sample_f12(g, cur);
                    if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                    if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + 5000 + tr * 500 + w)) return false;
                }
                So04F12State st = cur;
                So03MotorPort mp;
                mp.reset(X);
                if (rec_pos) (*rec_pos)[tr].resize(tc.trial_steps, X);
                for (uint32_t t = 0; t < tc.trial_steps; ++t) {
                    int s_world = (t <= 16) ? X : ((t >= tc.win_start && t <= tc.win_end) ? Z : -1);
                    if (sham_pos) {
                        mp.pos = (*sham_pos)[tr][t];
                        if (mp.pos != X && mp.first_move < 0) mp.first_move = mp.pos;
                    }
                    if (rec_pos) (*rec_pos)[tr][t] = mp.pos;
                    if (mp.pos == W && mp.pos != X) mp.moved_to_w = true;
                    if (s_world == X && mp.pos == X && t <= 16) inject_so02_cue(g, st.p2.s, X, t, 1.0f);
                    else if (s_world == Z && mp.pos == Z) {
                        if (!mp.in_contact) { mp.in_contact = true; mp.contact_t_rel = 0; mp.harvested = true; }
                        if (mp.contact_t_rel <= 16) { inject_so02_cue(g, st.p2.s, Z, mp.contact_t_rel, 1.0f); mp.contact_t_rel++; }
                    }
                    if (!step_so04_f12(g, st, cfg, pool, So02Intervention::NONE, sb + 10000 + tr * 500 + t)) return false;
                    if (!sham_pos) mp.update_motor(sample_f12(g, st).b, tc, true);
                }
                if (mp.harvested) hh += 1.0;
                if (mp.first_move == Z) ffz += 1.0;
                if (mp.moved_to_w) ffw += 1.0;
                for (uint32_t adv = 0; adv < 80; ++adv) if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + 20000 + tr * 500 + adv)) return false;
            }
            hr = hh / ntr; fz = ffz / ntr; fw = ffw / ntr;
            return true;
        };

        std::vector<std::vector<int>> ipos;
        double hr = 0, fz = 0, fw = 0, shr = 0, d1 = 0, d2 = 0;
        if (!eval_td(nullptr, vb + 10000, &ipos, hr, fz, fw)) return false;
        auto sham_pos = make_yoked_zw_sham(ipos, Z, W);
        if (!eval_td(&sham_pos, vb + 30000, nullptr, shr, d1, d2)) return false;
        out.harv += hr; out.fmz += fz; out.faw += fw; out.sham_harv += shr;
    }
    double inv = 1.0 / perms.size();
    out.harv *= inv; out.fmz *= inv; out.faw *= inv; out.sham_harv *= inv;
    return true;
}

static std::string json_g4(const G4Res& r) {
    auto jarm = [](const G4Arm& a) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(5)
           << "{\"ua\":" << a.ua << ",\"ub\":" << a.ub
           << ",\"w_xy\":" << a.w_xy << ",\"w_yz\":" << a.w_yz
           << ",\"w_xz\":" << a.w_xz << ",\"w_xw\":" << a.w_xw
           << ",\"za\":" << a.za << ",\"wa\":" << a.wa
           << ",\"zan\":" << a.zan << ",\"wan\":" << a.wan
           << ",\"zb\":" << a.zb << ",\"wb\":" << a.wb << "}";
        return os.str();
    };
    return std::string("{\"intact\":") + jarm(r.intact) + ",\"cut\":" + jarm(r.cut) + ",\"passive\":" + jarm(r.passive) + "}";
}

} // namespace

int main() {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t N = 16384;
    const std::array<uint64_t, 2> seeds = {4001, 4002};
    const std::vector<std::array<int, 4>> perms = {{0,1,2,3}, {1,2,3,0}};

    std::vector<So04F12Config> variants;
    auto base_cfg = [&](const std::string& nm) {
        auto c = make_f12_default(nm);
        c.bg_b_base_rate = 0.0012f;
        c.g_d = 1.35f; c.lam_d = 0.968f; c.q_recov_fast = 0.055f;
        c.inter_slow_th = 0.10f;
        c.eta_ltd_base = 0.008f; c.p2.m5_w_decay = 0.00036f;
        return c;
    };
    { auto c = base_cfg("F12c_fl02");     c.inter_slow_floor = 0.02f; variants.push_back(c); }
    { auto c = base_cfg("F12c_fl04");     c.inter_slow_floor = 0.04f; variants.push_back(c); }
    { auto c = base_cfg("F12c_fl06");     c.inter_slow_floor = 0.06f; variants.push_back(c); }
    { auto c = base_cfg("F12c_fl04_hiS"); c.inter_slow_floor = 0.04f; c.p2.m5_eta_slow = 0.085f; variants.push_back(c); }

    PersistentPool pool;
    std::filesystem::create_directories("runs/so04_disc");
    std::ofstream jf("runs/so04_disc/screen_f12c.json");
    jf << "{\n  \"N\": " << N << ",\n  \"seeds\": [4001, 4002],\n  \"results\": [\n";

    bool first = true;
    for (uint64_t seed : seeds) {
        So02Graph g = build_so02_graph(N, 1, seed, variants[0].p2.base.b_angle_jitter);
        if (!g.audit.zero_leakage_ok()) return 1;
        for (const auto& cfg : variants) {
            auto tm0 = std::chrono::steady_clock::now();
            So04F12State base;
            base.init(g, cfg, seed + 111);
            for (uint32_t t = 0; t < 400; ++t) {
                if (!step_so04_f12(g, base, cfg, pool, So02Intervention::CUT_BG_TO_A, seed + 1000 + t)) return 1;
            }

            AgedRes aged;
            if (!run_aged_f12(g, base, cfg, pool, seed, aged)) return 1;
            G4Res g4_full, g4_std;
            if (!run_g4_diag_f12(g, base, cfg, pool, seed, perms, So02Intervention::NONE,        g4_full)) return 1;
            if (!run_g4_diag_f12(g, base, cfg, pool, seed, perms, So02Intervention::CUT_BG_TO_A, g4_std))  return 1;
            G2FactRes g2;
            if (!run_g2_fact_f12(g, base, cfg, pool, seed, g2)) return 1;
            TdRes td;
            if (!run_td_f12(g, base, cfg, pool, seed, perms, td)) return 1;

            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
            std::printf("[%llu %-14s %.1fs] Aged(%.3f min=%.3f) | G4_full(int=%.3f/%.3f cut=%.3f pas=%.3f w=[%.2f,%.2f,%.2f,%.2f] za=%.2f wa=%.2f zan=%.2f) | G4_std(int=%.3f/%.3f w=[%.2f,%.2f]) | G2(%.3f/%.4f) | TD(h=%.2f shm=%.2f fmZ=%.2f faW=%.2f)\n",
                        (unsigned long long)seed, cfg.name.c_str(), sec, aged.acc_a, aged.min_a,
                        g4_full.intact.ua, g4_full.intact.ub, g4_full.cut.ua, g4_full.passive.ua,
                        g4_full.intact.w_xy, g4_full.intact.w_yz, g4_full.intact.w_xz, g4_full.intact.w_xw,
                        g4_full.intact.za, g4_full.intact.wa, g4_full.intact.zan,
                        g4_std.intact.ua, g4_std.intact.ub, g4_std.intact.w_xz, g4_std.intact.w_xw,
                        g2.intact_ctx, g2.cut_bgb_ctx,
                        td.harv, td.sham_harv, td.fmz, td.faw);

            if (!first) jf << ",\n";
            first = false;
            jf << std::fixed << std::setprecision(5)
               << "    {\"seed\":" << seed << ",\"variant\":\"" << cfg.name << "\",\"wall_sec\":" << sec
               << ",\"aged\":{\"acc\":" << aged.acc_a << ",\"min_a\":" << aged.min_a
               << ",\"pass\":" << aged.pass << ",\"self\":" << aged.self_refract << ",\"rival\":" << aged.rival_preempt << "}"
               << ",\"g4_full\":" << json_g4(g4_full)
               << ",\"g4_std\":" << json_g4(g4_std)
               << ",\"g2\":{\"bgb_m_h0\":" << g2.bgb_m_h0 << ",\"bgb_m_h1\":" << g2.bgb_m_h1
               << ",\"intact_ctx\":" << g2.intact_ctx << ",\"cut_bgb_ctx\":" << g2.cut_bgb_ctx << "}"
               << ",\"track_d\":{\"harv\":" << td.harv << ",\"sham_harv\":" << td.sham_harv
               << ",\"fmZ\":" << td.fmz << ",\"faW\":" << td.faw << "}}";
        }
    }
    double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jf << "\n  ],\n  \"total_wall_sec\": " << std::fixed << std::setprecision(2) << tot << "\n}\n";
    jf.close();
    std::printf("Done in %.2fs -> runs/so04_disc/screen_f12c.json\n", tot);
    return 0;
}
