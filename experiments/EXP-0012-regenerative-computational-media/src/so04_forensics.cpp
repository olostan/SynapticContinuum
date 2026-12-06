#include "so03_apparatus.hpp"
#include "so03_pool.hpp"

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

// Helper: run cue for `steps` (injecting cue for t <= 16)
inline bool cue_so03(const So02Graph& g, So03State& st, const So03Config& cfg,
                     PersistentPool& pool, int br, uint32_t steps, uint64_t sb) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so03_cue(g, st, br, t, 1.0f);
        if (!step_so03(g, st, cfg, pool, So02Intervention::NONE, sb + t)) return false;
    }
    return true;
}

struct OrgATerms {
    std::array<double, 4> a{};
    std::array<double, 4> fat_q{};
    std::array<double, 4> rec_v{};
    std::array<double, 4> inter_drive{};
    std::array<double, 4> endo_in{};
    std::array<double, 4> intra_a{};
    std::array<double, 4> plastic_in{};
};

// Read-only diagnostic mirror of role 1..4 local terms at current state `fst`
static OrgATerms compute_org_a_terms(const So02Graph& g, const So03State& fst, const So03Config& cfg_a) {
    OrgATerms out;
    std::array<int, 4> cnt_n{};
    const So02State& st = fst.p2.s;
    const So02P2Config& pc = cfg_a.p2;
    const So02LawConfig& c = pc.base;
    const So01LawConfig& scfg = c.so01;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;
    const bool is_m5 = (cfg_a.candidate == So03Candidate::M5_REF);
    const bool stp_on = !cfg_a.ablation.no_stp;
    const bool bore_on = !cfg_a.ablation.no_bore;
    const bool nov_on = !cfg_a.ablation.no_nov;

    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t role = g.role[i];
        if (role < 1 || role > 4) continue;
        int k = static_cast<int>(role) - 1;
        uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

        float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
        float nu_nbr_sum = 0.0f, bg_in = 0.0f, bg_x = 0.0f, inter_drive = 0.0f;
        int c_in = 0, c_s = 0, c_b = 0, c_lat = 0;

        for (uint64_t e = e0; e < e1; ++e) {
            uint32_t j = g.src[e];
            int8_t ek = g.edge_kind[e];
            if (ek == 0) { intra_a += st.a[j]; ++c_in; }
            else if (ek == 1) {
                sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j];
                sens_q += st.q[j]; sens_v += st.v[j]; ++c_s;
            } else if (ek == 2) {
                nu_nbr_sum += fst.nu_nov[j];
                ++c_lat;
            } else if (ek == 3) {
                bg_in += std::hypot(st.a[j], st.r[j]);
                bg_x += st.a[j];
                ++c_b;
            } else if (ek == 8) {
                float eff_w = st.w_e[e];
                if (!is_m5 && stp_on) {
                    if (cfg_a.use_fast_stp) eff_w *= fst.x_stp[e];
                    else if (cfg_a.use_rep_e) {
                        float g_rep = std::max(cfg_a.x_min, 1.0f - cfg_a.rep_gain * std::max(0.0f, fst.rep_e[e] - cfg_a.rep_th));
                        eff_w *= g_rep;
                    }
                }
                inter_drive += eff_w * st.e_fast[j];
            }
        }
        if (c_in > 0) intra_a /= c_in;
        if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
        if (c_b > 0) { bg_in /= c_b; bg_x /= c_b; }

        float sa = std::max(0.0f, sens_a);
        float coinc = 0.0f;
        if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
        else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
        else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
        else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
        coinc = (coinc > 0.20f) ? (pc.sens_salience * cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

        float mod_suppress = 1.0f;
        if (is_m5) {
            float s_pres = std::max(sa, std::max(sens_r, sens_m));
            if (s_pres > 0.04f) mod_suppress = std::max(0.0f, 1.0f - 10.0f * (s_pres - 0.04f));
        } else {
            float nu_nbr = (nov_on && c_lat > 0) ? (nu_nbr_sum / c_lat) : 0.0f;
            float nu_nov_n = 0.0f;
            if (nov_on) {
                float delta_nov = std::max(0.0f, coinc - cfg_a.kappa * inter_drive);
                nu_nov_n = std::clamp((1.0f - cfg_a.g_nu) * fst.nu_nov[i] + cfg_a.a_nu * delta_nov, 0.0f, 1.0f);
            }
            (void)nu_nov_n;
            float h_cur = bore_on ? fst.h_bore[i] : 0.0f;
            float bore_term = std::max(cfg_a.min_mod_suppress, 1.0f - cfg_a.c_h * h_cur);
            mod_suppress = bore_term / (1.0f + cfg_a.c_nu * nu_nbr);
        }

        float rec = st.v[i], fat_q = st.q[i];
        float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
        ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);

        float endo_in = 0.0f;
        if (c.endo_bg_gain > 0.0f && bg_in > 0.05f) {
            float bg_gate = std::min(1.0f, bg_in / 0.45f);
            float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
            endo_in = mod_suppress * ready * bg_gate * (c.endo_bg_gain * st.r_exc[i] * local_pos);
        }
        float bg_gate_p = (bg_in > 0.05f) ? std::min(1.0f, bg_in / 0.45f) : 0.0f;
        float plastic_in = mod_suppress * ready * bg_gate_p * c.w_drive_gain * inter_drive;

        out.a[k] += st.a[i];
        out.fat_q[k] += fat_q;
        out.rec_v[k] += rec;
        out.inter_drive[k] += inter_drive;
        out.endo_in[k] += endo_in;
        out.intra_a[k] += intra_a;
        out.plastic_in[k] += plastic_in;
        cnt_n[k]++;
    }
    for (int k = 0; k < 4; ++k) {
        if (cnt_n[k] > 0) {
            double inv = 1.0 / cnt_n[k];
            out.a[k] *= inv;
            out.fat_q[k] *= inv;
            out.rec_v[k] *= inv;
            out.inter_drive[k] *= inv;
            out.endo_in[k] *= inv;
            out.intra_a[k] *= inv;
            out.plastic_in[k] *= inv;
        }
    }
    return out;
}

struct BgBStats {
    double bgb_m_mean = 0.0, bgb_m_std = 0.0, bgb_m_p10 = 0.0, bgb_m_p90 = 0.0;
    double bgb_in_mean = 0.0, bgb_in_std = 0.0;
    double bgb_base_mean = 0.0;
    double recb_a_max = 0.0;
    double ctx_sig_mean = 0.0;
    double d_psi_rad = 0.0;
    double d_psi_deg = 0.0;
};

static BgBStats compute_bgb_stats(const So02Graph& g, const So03State& fst, const So03Config& cfg_a) {
    BgBStats out;
    const So02State& st = fst.p2.s;
    const So02P2Config& pc = cfg_a.p2;
    const So02LawConfig& c = pc.base;
    const So01LawConfig& scfg = c.so01;
    const float local_tonic = scfg.b_local_tonic;
    const bool bg_adapt_on = (cfg_a.candidate != So03Candidate::M5_REF) && !cfg_a.ablation.no_bg_adapt;

    std::vector<double> ms;
    double sum_in = 0, sum_in2 = 0, sum_base = 0, sum_ctx = 0;
    int cnt_b = 0;
    std::array<double, 4> b_mean{};
    std::array<int, 4> b_cnt{};

    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t role = g.role[i];
        if (role == 12) {
            ms.push_back(st.m[i]);
        } else if (role >= 8 && role <= 11) {
            int bi = static_cast<int>(role) - 8;
            b_mean[bi] += st.a[i];
            b_cnt[bi]++;

            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
            float bg_in = 0.0f, bg_m = 0.0f;
            int cb = 0;
            for (uint64_t e = e0; e < e1; ++e) {
                if (g.edge_kind[e] == 3) {
                    uint32_t j = g.src[e];
                    bg_in += std::hypot(st.a[j], st.r[j]);
                    bg_m += st.m[j];
                    ++cb;
                }
            }
            if (cb > 0) { bg_in /= cb; bg_m /= cb; }
            float base_b = bg_adapt_on ? fst.bg_b_base[i] : 0.0f;
            float bg_m_rel = std::max(0.0f, bg_m - base_b);
            float ctx_sig = bg_m_rel + scfg.b_ctx_amp_weight * std::max(0.0f, bg_in - local_tonic);
            sum_in += bg_in;
            sum_in2 += bg_in * bg_in;
            sum_base += base_b;
            sum_ctx += ctx_sig;
            cnt_b++;
        }
    }

    if (!ms.empty()) {
        std::sort(ms.begin(), ms.end());
        double sm = 0, sm2 = 0;
        for (double v : ms) { sm += v; sm2 += v * v; }
        double mean = sm / ms.size();
        out.bgb_m_mean = mean;
        out.bgb_m_std = std::sqrt(std::max(0.0, sm2 / ms.size() - mean * mean));
        out.bgb_m_p10 = ms[ms.size() * 10 / 100];
        out.bgb_m_p90 = ms[ms.size() * 90 / 100];
    }
    if (cnt_b > 0) {
        double m_in = sum_in / cnt_b;
        out.bgb_in_mean = m_in;
        out.bgb_in_std = std::sqrt(std::max(0.0, sum_in2 / cnt_b - m_in * m_in));
        out.bgb_base_mean = sum_base / cnt_b;
        out.ctx_sig_mean = sum_ctx / cnt_b;
        out.d_psi_rad = c.b_ctx_rot_gain * out.ctx_sig_mean;
        out.d_psi_deg = out.d_psi_rad * 180.0 / 3.14159265358979323846;
    }
    for (int k = 0; k < 4; ++k) {
        if (b_cnt[k] > 0) out.recb_a_max = std::max(out.recb_a_max, b_mean[k] / b_cnt[k]);
    }
    return out;
}

// ============================================================================
// Q1: Aged_INTACT Failure-Mode Decomposition
// ============================================================================
struct Q1Cell {
    uint32_t t_wait = 0;
    int br = 0;
    int k_last = -1;
    int dt_last = -1;
    double fat_q_br = 0.0;
    double rec_v_br = 0.0;
    int k_win = -1;
    double kwin_inter_drive = 0.0;
    double kwin_endo_in = 0.0;
    double kwin_intra_a = 0.0;
    double kwin_a = 0.0;
    double best_a = 0.0;
    int best_aw = -1;
    double peak_a_br = 0.0;
    int t_peak_br = -1;
    double peak_a_kwin = 0.0;
    bool pass = false;
    std::string fail_mode = "PASS";
};

struct Q1Result {
    double acc_a = 0.0;
    double min_a = 0.0;
    int pass_cnt = 0;
    int self_refract_cnt = 0;
    int rival_preempt_cnt = 0;
    int late_arrival_cnt = 0;
    std::vector<Q1Cell> cells;
};

static bool run_q1_aged(const So02Graph& g, const So03State& base, const So03Config& cfg,
                        PersistentPool& pool, uint64_t seed, Q1Result& out) {
    So03State st = base;
    uint64_t sc = seed + 700000;
    int k_last = -1;
    int step_idx = 0, last_fire_step = -1;

    auto track_last = [&](const FastActSample& sm) {
        int km = 0;
        for (int k = 1; k < 4; ++k) if (sm.a[k] > sm.a[km]) km = k;
        if (sm.a[km] >= 0.22) {
            k_last = km;
            last_fire_step = step_idx;
        }
        step_idx++;
    };

    for (int r = 0; r < 5; ++r) {
        for (int c : {0, 1, 2, 3}) {
            for (uint32_t t = 0; t < 105; ++t) {
                if (t <= 16) inject_so03_cue(g, st, c, t, 1.0f);
                if (!step_so03(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
                track_last(sample_so03(g, st));
            }
            sc += 95;
        }
    }
    for (uint32_t t = 0; t < 2000; ++t) {
        if (!step_so03(g, st, cfg, pool, So02Intervention::NONE, sc++)) return false;
        track_last(sample_so03(g, st));
    }

    // Anchor search (exact match to run_aged_probe)
    uint64_t sb = seed + 740000;
    So03State anchor = st;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_so03(g, anchor);
        track_last(sm);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        if (!step_so03(g, anchor, cfg, pool, So02Intervention::NONE, sb + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    out.min_a = 1e9;
    out.cells.clear();

    for (size_t pi = 0; pi < waits.size(); ++pi) {
        So03State ph = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!step_so03(g, ph, cfg, pool, So02Intervention::NONE, sb + 1000 + pi * 100 + w)) return false;
        }
        OrgATerms onset_terms = compute_org_a_terms(g, ph, cfg);

        for (int br = 0; br < 4; ++br) {
            So03State pr = ph;
            double best_a = -1e9;
            int best_aw = -1;
            std::array<double, 4> peak_a{};
            std::array<int, 4> t_peak{};
            t_peak.fill(-1);

            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so03_cue(g, pr, br, t, 1.0f);
                auto sm = sample_so03(g, pr);
                for (int k = 0; k < 4; ++k) {
                    if (sm.a[k] > peak_a[k]) { peak_a[k] = sm.a[k]; t_peak[k] = static_cast<int>(t); }
                }
                if (t >= 18 && t <= 42) {
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (!step_so03(g, pr, cfg, pool, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t)) return false;
            }

            int k_win = static_cast<int>(std::max_element(peak_a.begin(), peak_a.end()) - peak_a.begin());
            bool pass = (best_aw == br && best_a > 0.0);

            Q1Cell cell;
            cell.t_wait = waits[pi];
            cell.br = br;
            cell.k_last = k_last;
            cell.dt_last = (last_fire_step >= 0) ? (step_idx - last_fire_step + static_cast<int>(waits[pi])) : -1;
            cell.fat_q_br = onset_terms.fat_q[br];
            cell.rec_v_br = onset_terms.rec_v[br];
            cell.k_win = k_win;
            cell.kwin_inter_drive = onset_terms.inter_drive[k_win];
            cell.kwin_endo_in = onset_terms.endo_in[k_win];
            cell.kwin_intra_a = onset_terms.intra_a[k_win];
            cell.kwin_a = onset_terms.a[k_win];
            cell.best_a = best_a;
            cell.best_aw = best_aw;
            cell.peak_a_br = peak_a[br];
            cell.t_peak_br = t_peak[br];
            cell.peak_a_kwin = peak_a[k_win];
            cell.pass = pass;

            if (pass) {
                cell.fail_mode = "PASS";
                out.pass_cnt++;
            } else if (br == k_last || cell.fat_q_br > 0.25) {
                cell.fail_mode = "SELF_REFRACTORY";
                out.self_refract_cnt++;
            } else if (k_win != br && peak_a[k_win] > 0.12) {
                cell.fail_mode = "RIVAL_PREEMPTION";
                out.rival_preempt_cnt++;
            } else {
                cell.fail_mode = "LATE_ARRIVAL";
                out.late_arrival_cnt++;
            }

            out.min_a = std::min(out.min_a, best_a);
            out.cells.push_back(cell);
        }
    }
    out.acc_a = static_cast<double>(out.pass_cnt) / 16.0;
    return true;
}

// ============================================================================
// Q2: 100% Full-Law G4 Baseline (CUT_BG_TO_A ITI vs NONE ITI)
// ============================================================================
struct Q2Arm {
    double ua_sub = 0.0, ub_sub = 0.0, w_xz = 0.0, w_xw = 0.0;
};

struct Q2Result {
    Q2Arm no_idle, intact, passive;
    double iti_pdose = 0.0;
    int iti_events = 0;
};

static bool run_q2_g4(const So02Graph& g, const So03State& base, const So03Config& cfg,
                      PersistentPool& pool, uint64_t seed, const std::array<int, 4>& perm,
                      So02Intervention iti_iv, Q2Result& out) {
    int X = perm[0], Y = perm[1], Z = perm[2], W = perm[3];
    uint64_t vb = seed + 300000 + ((iti_iv == So02Intervention::NONE) ? 40000 : 0);
    So03State exp = base;
    exp.p2.s.plastic_dose_accum = 0.0;
    uint64_t sc = vb;
    double iti_pdose = 0.0;
    int iti_events = 0;

    auto run_iti = [&](uint32_t steps) -> bool {
        double p0 = exp.p2.s.plastic_dose_accum;
        bool in_ev = false;
        for (uint32_t t = 0; t < steps; ++t) {
            if (!step_so03(g, exp, cfg, pool, iti_iv, sc++)) return false;
            auto sm = sample_so03(g, exp);
            double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
            if (!in_ev && mx >= 0.22) { in_ev = true; iti_events++; }
            else if (in_ev && mx < 0.08) { in_ev = false; }
        }
        iti_pdose += (exp.p2.s.plastic_dose_accum - p0);
        return true;
    };

    for (int rep = 0; rep < 3; ++rep) {
        if (!cue_so03(g, exp, cfg, pool, X, 105, sc)) return false; sc += 200;
        if (!cue_so03(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
        if (!run_iti(550)) return false;
        if (!cue_so03(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
        if (!cue_so03(g, exp, cfg, pool, Z, 105, sc)) return false; sc += 200;
        if (!run_iti(550)) return false;
        if (!cue_so03(g, exp, cfg, pool, W, 105, sc)) return false; sc += 200;
        if (!run_iti(550)) return false;
    }
    out.iti_pdose = iti_pdose;
    out.iti_events = iti_events;

    auto run_arm = [&](uint32_t t_sil, So02Intervention iv, uint64_t sb, Q2Arm& res) -> bool {
        So03State st = exp;
        for (uint32_t t = 0; t < t_sil; ++t) {
            if (!step_so03(g, st, cfg, pool, iv, sb + t)) return false;
        }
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
                    if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + 10000 + ph * 800 + w)) return false;
                }
            }
            So03State sp = cur, snp = cur;
            double za = 0, wa = 0, zan = 0, wan = 0, zb = 0, wb = 0, zbn = 0, wbn = 0;
            for (uint32_t t = 0; t < 225; ++t) {
                if (t <= 16) inject_so03_cue(g, sp, X, t, 1.0f);
                if (!step_so03(g, sp,  cfg, pool, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                if (!step_so03(g, snp, cfg, pool, So02Intervention::NONE, sb + 13000 + ph * 800 + t)) return false;
                if (t >= 60 && t <= 220) {
                    auto mp = sample_so03(g, sp), mnp = sample_so03(g, snp);
                    if (t <= 160) {
                        za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                        zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                    }
                    zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]);
                    zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                }
            }
            s_ua += ((za - zan) - (wa - wan));
            s_ub += ((zb - zbn) - (wb - wbn));
            for (uint32_t adv = 0; adv < 80; ++adv) {
                if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + 16000 + ph * 800 + adv)) return false;
            }
        }
        res.ua_sub = s_ua / 3.0;
        res.ub_sub = s_ub / 3.0;
        return true;
    };

    if (!run_arm(0,    So02Intervention::NONE,        vb + 10000, out.no_idle)) return false;
    if (!run_arm(3500, So02Intervention::NONE,        vb + 20000, out.intact))  return false;
    if (!run_arm(3500, So02Intervention::CUT_BG_TO_A, vb + 40000, out.passive)) return false;
    return true;
}

// ============================================================================
// Q3: Endogenous BG_B Context Spread for True Factorial G2
// ============================================================================
struct Q3Result {
    BgBStats h0_stats, h1_stats;
    double max_sub_h0 = 0.0, max_sub_h1 = 0.0;
    double max_diff_h1_h0 = 0.0, l2_diff_h1_h0 = 0.0;
    double max_sub_cut_h0 = 0.0, max_sub_cut_h1 = 0.0;
    double max_diff_cut_h1_h0 = 0.0, l2_diff_cut_h1_h0 = 0.0;
};

static bool run_q3_g2(const So02Graph& g, const So03State& base, const So03Config& cfg,
                      PersistentPool& pool, uint64_t seed, Q3Result& out) {
    // Record canonical E_A(t) from live cue-0 run on base
    std::vector<uint32_t> ea_nodes;
    for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
    std::vector<std::vector<float>> rec_x(160), rec_y(160);
    So03State s_live = base;
    for (uint32_t t = 0; t < 160; ++t) {
        if (t <= 16) inject_so03_cue(g, s_live, 0, t, 1.0f);
        rec_x[t].resize(ea_nodes.size()); rec_y[t].resize(ea_nodes.size());
        for (size_t k = 0; k < ea_nodes.size(); ++k) {
            rec_x[t][k] = s_live.p2.s.a[ea_nodes[k]];
            rec_y[t][k] = s_live.p2.s.r[ea_nodes[k]];
        }
        if (!step_so03(g, s_live, cfg, pool, So02Intervention::NONE, seed + 86000 + t)) return false;
    }

    // H0: quiet/unprimed Org B (base)
    So03State h0 = base;
    out.h0_stats = compute_bgb_stats(g, h0, cfg);

    // H1: naturally driven Org B via prior sensory sequence (2 cycles of {0,1,2,3}) + 80 steps settle
    So03State h1 = base;
    uint64_t sh = seed + 90000;
    for (int r = 0; r < 2; ++r) {
        for (int c : {0, 1, 2, 3}) {
            if (!cue_so03(g, h1, cfg, pool, c, 105, sh)) return false;
            sh += 200;
        }
    }
    for (uint32_t t = 0; t < 80; ++t) {
        if (!step_so03(g, h1, cfg, pool, So02Intervention::NONE, sh++)) return false;
    }
    out.h1_stats = compute_bgb_stats(g, h1, cfg);

    auto replay_ea = [&](const So03State& init_st, bool emit_on, bool cut_bgb,
                         std::vector<std::array<double, 4>>& out_b) -> bool {
        So03State sr = init_st;
        out_b.resize(160);
        // Note: CUT_A_TO_E prevents A->E; if cut_bgb is true, use CUT_BG_B_TO_REC_B and zero E_A->A?
        // Wait: step_so03 takes a single So02Intervention!
        // When CUT_BG_B_TO_REC_B is active, we still overwrite E_A(t) every step BEFORE step_so03,
        // and E_A->B only reads st.a[ea], st.r[ea] BEFORE E_A updates!
        // Wait: during step_so03, E_A updates st.a_n[ea], which swaps at end of step, and we overwrite st.a[ea]
        // at the start of the NEXT step! So E_A->B sees the exact clamped rec_x[t], rec_y[t] every step!
        So02Intervention iv = cut_bgb ? So02Intervention::CUT_BG_B_TO_REC_B : So02Intervention::CUT_A_TO_E;
        for (uint32_t t = 0; t < 160; ++t) {
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                sr.p2.s.a[ea_nodes[k]] = emit_on ? rec_x[t][k] : 0.0f;
                sr.p2.s.r[ea_nodes[k]] = emit_on ? rec_y[t][k] : 0.0f;
            }
            if (!step_so03(g, sr, cfg, pool, iv, seed + 88000 + t)) return false;
            out_b[t] = sample_so03(g, sr).b;
        }
        return true;
    };

    std::vector<std::array<double, 4>> h0_em, h0_no, h1_em, h1_no;
    std::vector<std::array<double, 4>> h0_cut_em, h0_cut_no, h1_cut_em, h1_cut_no;
    if (!replay_ea(h0, true,  false, h0_em)) return false;
    if (!replay_ea(h0, false, false, h0_no)) return false;
    if (!replay_ea(h1, true,  false, h1_em)) return false;
    if (!replay_ea(h1, false, false, h1_no)) return false;
    if (!replay_ea(h0, true,  true,  h0_cut_em)) return false;
    if (!replay_ea(h0, false, true,  h0_cut_no)) return false;
    if (!replay_ea(h1, true,  true,  h1_cut_em)) return false;
    if (!replay_ea(h1, false, true,  h1_cut_no)) return false;

    double sum_sq = 0.0, sum_sq_cut = 0.0;
    for (uint32_t t = 0; t < 160; ++t) {
        for (int k = 0; k < 4; ++k) {
            double s0 = h0_em[t][k] - h0_no[t][k];
            double s1 = h1_em[t][k] - h1_no[t][k];
            out.max_sub_h0 = std::max(out.max_sub_h0, std::abs(s0));
            out.max_sub_h1 = std::max(out.max_sub_h1, std::abs(s1));
            double d = std::abs(s1 - s0);
            out.max_diff_h1_h0 = std::max(out.max_diff_h1_h0, d);
            sum_sq += d * d;

            double sc0 = h0_cut_em[t][k] - h0_cut_no[t][k];
            double sc1 = h1_cut_em[t][k] - h1_cut_no[t][k];
            out.max_sub_cut_h0 = std::max(out.max_sub_cut_h0, std::abs(sc0));
            out.max_sub_cut_h1 = std::max(out.max_sub_cut_h1, std::abs(sc1));
            double dc = std::abs(sc1 - sc0);
            out.max_diff_cut_h1_h0 = std::max(out.max_diff_cut_h1_h0, dc);
            sum_sq_cut += dc * dc;
        }
    }
    out.l2_diff_h1_h0 = std::sqrt(sum_sq / (160.0 * 4.0));
    out.l2_diff_cut_h1_h0 = std::sqrt(sum_sq_cut / (160.0 * 4.0));
    return true;
}

// ============================================================================
// Q4: Track D Cycling & Org B Angle Alignment
// ============================================================================
struct Q4Result {
    double harvest_rate = 0.0, first_move_z = 0.0, false_alarm_w = 0.0, mean_lat_z = 0.0;
    int fm_x = 0, fm_y = 0, fm_z = 0, fm_w = 0, fm_none = 0;
    double mean_fa_w_t = 0.0;
    BgBStats trial0_bgb;
    std::array<double, 4> cue_win_b{}; // mapped to X, Y, Z, W
    std::array<double, 4> z_win_b{};   // mapped to X, Y, Z, W
};

static bool run_q4_track_d(const So02Graph& g, const So03State& base, const So03Config& cfg,
                           PersistentPool& pool, const std::array<int, 4>& perm, uint64_t vb,
                           Q4Result& out) {
    const int X = perm[0], Y = perm[1], Z = perm[2], W = perm[3];
    const So03TrackDConfig tc;

    So03State exp = base;
    uint64_t sc = vb;
    for (int rep = 0; rep < 3; ++rep) {
        if (!cue_so03(g, exp, cfg, pool, X, 105, sc)) return false; sc += 200;
        if (!cue_so03(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!step_so03(g, exp, cfg, pool, So02Intervention::CUT_BG_TO_A, sc++)) return false;
        if (!cue_so03(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
        if (!cue_so03(g, exp, cfg, pool, Z, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!step_so03(g, exp, cfg, pool, So02Intervention::CUT_BG_TO_A, sc++)) return false;
        if (!cue_so03(g, exp, cfg, pool, W, 105, sc)) return false; sc += 200;
        for (uint32_t t = 0; t < 550; ++t) if (!step_so03(g, exp, cfg, pool, So02Intervention::CUT_BG_TO_A, sc++)) return false;
    }

    uint64_t sb = vb + 10000;
    So03State cur = exp;
    for (uint32_t t = 0; t < 3500; ++t) {
        if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + t)) return false;
    }

    const int num_trials = 8;
    double harv = 0, fmz = 0, faw = 0, lat = 0, fa_t_sum = 0;
    int harv_cnt = 0, fa_cnt = 0;
    std::array<double, 4> cue_b_sum{}, z_b_sum{};

    for (int tr = 0; tr < num_trials; ++tr) {
        for (uint32_t w = 0; w < 220; ++w) {
            auto sm = sample_so03(g, cur);
            if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
            if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + 5000 + tr * 500 + w)) return false;
        }
        if (tr == 0) out.trial0_bgb = compute_bgb_stats(g, cur, cfg);

        So03State st = cur;
        So03MotorPort mp;
        mp.reset(X);
        int fa_t = -1;
        std::array<double, 4> tr_cue_b{}, tr_z_b{};

        for (uint32_t t = 0; t < tc.trial_steps; ++t) {
            int s_world = (t <= 16) ? X : ((t >= tc.win_start && t <= tc.win_end) ? Z : -1);
            if (mp.pos == W && mp.pos != X) {
                if (!mp.moved_to_w) fa_t = static_cast<int>(t);
                mp.moved_to_w = true;
            }
            if (s_world == X && mp.pos == X && t <= 16) {
                inject_so03_cue(g, st, X, t, 1.0f);
            } else if (s_world == Z && mp.pos == Z) {
                if (!mp.in_contact) { mp.in_contact = true; mp.contact_t_rel = 0; mp.harvested = true; mp.harvest_t = static_cast<int>(t); }
                if (mp.contact_t_rel <= 16) {
                    inject_so03_cue(g, st, Z, mp.contact_t_rel, 1.0f);
                    mp.contact_t_rel++;
                }
            }
            if (!step_so03(g, st, cfg, pool, So02Intervention::NONE, sb + 10000 + tr * 500 + t)) return false;
            auto sm = sample_so03(g, st);
            mp.update_motor(sm.b, tc, true);
            for (int pi = 0; pi < 4; ++pi) {
                int role_b = perm[pi];
                if (t < 35) tr_cue_b[pi] = std::max(tr_cue_b[pi], sm.b[role_b]);
                else if (t <= 160) tr_z_b[pi] = std::max(tr_z_b[pi], sm.b[role_b]);
            }
        }
        for (int pi = 0; pi < 4; ++pi) {
            cue_b_sum[pi] += tr_cue_b[pi];
            z_b_sum[pi] += tr_z_b[pi];
        }
        if (mp.harvested) { harv += 1.0; lat += mp.harvest_t; harv_cnt++; }
        if (mp.first_move == Z) { fmz += 1.0; out.fm_z++; }
        else if (mp.first_move == W) out.fm_w++;
        else if (mp.first_move == Y) out.fm_y++;
        else if (mp.first_move == X) out.fm_x++;
        else out.fm_none++;

        if (mp.moved_to_w) { faw += 1.0; fa_t_sum += fa_t; fa_cnt++; }

        for (uint32_t adv = 0; adv < 80; ++adv) {
            if (!step_so03(g, cur, cfg, pool, So02Intervention::NONE, sb + 20000 + tr * 500 + adv)) return false;
        }
    }
    out.harvest_rate = harv / num_trials;
    out.first_move_z = fmz / num_trials;
    out.false_alarm_w = faw / num_trials;
    out.mean_lat_z = harv_cnt ? (lat / harv_cnt) : 0.0;
    out.mean_fa_w_t = fa_cnt ? (fa_t_sum / fa_cnt) : 0.0;
    for (int pi = 0; pi < 4; ++pi) {
        out.cue_win_b[pi] = cue_b_sum[pi] / num_trials;
        out.z_win_b[pi] = z_b_sum[pi] / num_trials;
    }
    return true;
}

static std::string json_bgb(const BgBStats& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(5)
       << "{\"m_mean\":" << s.bgb_m_mean << ",\"m_std\":" << s.bgb_m_std
       << ",\"m_p10\":" << s.bgb_m_p10 << ",\"m_p90\":" << s.bgb_m_p90
       << ",\"in_mean\":" << s.bgb_in_mean << ",\"in_std\":" << s.bgb_in_std
       << ",\"base_mean\":" << s.bgb_base_mean << ",\"recb_a_max\":" << s.recb_a_max
       << ",\"ctx_sig\":" << s.ctx_sig_mean << ",\"d_psi_rad\":" << s.d_psi_rad
       << ",\"d_psi_deg\":" << std::setprecision(2) << s.d_psi_deg << "}";
    return os.str();
}

} // namespace

int main() {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t N = 16384;
    const std::array<uint64_t, 2> seeds = {4001, 4002};
    const std::array<int, 4> V_A = {0, 1, 2, 3};
    const std::array<int, 4> V_B = {1, 2, 3, 0};

    struct ModelSpec {
        std::string name;
        So03Config cfg;
    };
    So03Ablation no_bga; no_bga.no_bg_adapt = true;
    std::vector<ModelSpec> models = {
        {"M5_REF",          make_so03_config(So03Candidate::M5_REF)},
        {"SO03_P1_ModSTP",  make_so03_config(So03Candidate::P1_MOD_STP)},
        {"SO03_P2_BGAdapt", make_so03_config(So03Candidate::P2_BG_ADAPT)},
        {"P2_no_bg_adapt",  make_so03_config(So03Candidate::P2_BG_ADAPT, no_bga)},
    };

    PersistentPool pool;
    std::filesystem::create_directories("runs/so04_disc");
    std::ofstream jf("runs/so04_disc/forensics_epoch0.json");
    jf << "{\n  \"N\": " << N << ",\n  \"seeds\": [4001, 4002],\n  \"results\": [\n";

    bool first_entry = true;
    for (uint64_t seed : seeds) {
        So02Graph g = build_so02_graph(N, 1, seed, models[0].cfg.p2.base.b_angle_jitter);
        if (!g.audit.zero_leakage_ok()) {
            std::cerr << "Zero-leakage audit failed!\n";
            return 1;
        }
        for (const auto& ms : models) {
            auto tm0 = std::chrono::steady_clock::now();
            So03State base;
            base.init(g, ms.cfg, seed + 111);
            for (uint32_t t = 0; t < 400; ++t) {
                if (!step_so03(g, base, ms.cfg, pool, So02Intervention::CUT_BG_TO_A, seed + 1000 + t)) return 1;
            }

            Q1Result q1;
            if (!run_q1_aged(g, base, ms.cfg, pool, seed, q1)) return 1;

            Q2Result q2_cut_a, q2_none_a, q2_cut_b, q2_none_b;
            if (!run_q2_g4(g, base, ms.cfg, pool, seed, V_A, So02Intervention::CUT_BG_TO_A, q2_cut_a)) return 1;
            if (!run_q2_g4(g, base, ms.cfg, pool, seed, V_A, So02Intervention::NONE,        q2_none_a)) return 1;
            if (!run_q2_g4(g, base, ms.cfg, pool, seed, V_B, So02Intervention::CUT_BG_TO_A, q2_cut_b)) return 1;
            if (!run_q2_g4(g, base, ms.cfg, pool, seed, V_B, So02Intervention::NONE,        q2_none_b)) return 1;

            Q3Result q3;
            if (!run_q3_g2(g, base, ms.cfg, pool, seed, q3)) return 1;

            Q4Result q4_a, q4_b;
            if (!run_q4_track_d(g, base, ms.cfg, pool, V_A, seed + 500000, q4_a)) return 1;
            if (!run_q4_track_d(g, base, ms.cfg, pool, V_B, seed + 600000, q4_b)) return 1;

            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
            std::printf("[%llu %-16s %.2fs] Q1(acc=%.3f pass=%d self=%d rival=%d late=%d) | "
                        "Q2_UA(cut=%.3f->%.3f full=%.3f->%.3f) | "
                        "Q3(m:%.3f->%.3f diff=%.4f cut=%.4f) | "
                        "Q4(fmZ=%.2f faW=%.2f dpsi=%.1fdeg)\n",
                        (unsigned long long)seed, ms.name.c_str(), sec,
                        q1.acc_a, q1.pass_cnt, q1.self_refract_cnt, q1.rival_preempt_cnt, q1.late_arrival_cnt,
                        0.5 * (q2_cut_a.no_idle.ua_sub + q2_cut_b.no_idle.ua_sub),
                        0.5 * (q2_cut_a.intact.ua_sub + q2_cut_b.intact.ua_sub),
                        0.5 * (q2_none_a.no_idle.ua_sub + q2_none_b.no_idle.ua_sub),
                        0.5 * (q2_none_a.intact.ua_sub + q2_none_b.intact.ua_sub),
                        q3.h0_stats.bgb_m_mean, q3.h1_stats.bgb_m_mean, q3.max_diff_h1_h0, q3.max_diff_cut_h1_h0,
                        0.5 * (q4_a.first_move_z + q4_b.first_move_z),
                        0.5 * (q4_a.false_alarm_w + q4_b.false_alarm_w),
                        0.5 * (q4_a.trial0_bgb.d_psi_deg + q4_b.trial0_bgb.d_psi_deg));

            if (!first_entry) jf << ",\n";
            first_entry = false;
            jf << std::fixed << std::setprecision(5);
            jf << "    {\n"
               << "      \"seed\": " << seed << ",\n"
               << "      \"model\": \"" << ms.name << "\",\n"
               << "      \"wall_sec\": " << sec << ",\n"
               << "      \"q1_aged\": {\n"
               << "        \"acc_a\": " << q1.acc_a << ", \"min_a\": " << q1.min_a
               << ", \"pass\": " << q1.pass_cnt << ", \"self_refract\": " << q1.self_refract_cnt
               << ", \"rival_preempt\": " << q1.rival_preempt_cnt << ", \"late_arrival\": " << q1.late_arrival_cnt << ",\n"
               << "        \"cells\": [\n";
            for (size_t ci = 0; ci < q1.cells.size(); ++ci) {
                const auto& c = q1.cells[ci];
                jf << "          {\"t_wait\":" << c.t_wait << ",\"br\":" << c.br
                   << ",\"k_last\":" << c.k_last << ",\"dt_last\":" << c.dt_last
                   << ",\"fat_q\":" << c.fat_q_br << ",\"rec_v\":" << c.rec_v_br
                   << ",\"k_win\":" << c.k_win << ",\"kwin_inter\":" << c.kwin_inter_drive
                   << ",\"kwin_endo\":" << c.kwin_endo_in << ",\"kwin_intra\":" << c.kwin_intra_a
                   << ",\"kwin_a\":" << c.kwin_a << ",\"best_a\":" << c.best_a
                   << ",\"best_aw\":" << c.best_aw << ",\"pk_br\":" << c.peak_a_br
                   << ",\"tpk_br\":" << c.t_peak_br << ",\"pk_kwin\":" << c.peak_a_kwin
                   << ",\"mode\":\"" << c.fail_mode << "\"}" << (ci + 1 < q1.cells.size() ? "," : "") << "\n";
            }
            jf << "        ]\n      },\n";

            auto write_q2 = [&](const char* lbl, const Q2Result& r) {
                jf << "\"" << lbl << "\":{\"no_idle\":{\"ua\":" << r.no_idle.ua_sub << ",\"ub\":" << r.no_idle.ub_sub
                   << ",\"wxz\":" << r.no_idle.w_xz << ",\"wxw\":" << r.no_idle.w_xw << "}"
                   << ",\"intact\":{\"ua\":" << r.intact.ua_sub << ",\"ub\":" << r.intact.ub_sub
                   << ",\"wxz\":" << r.intact.w_xz << ",\"wxw\":" << r.intact.w_xw << "}"
                   << ",\"passive\":{\"ua\":" << r.passive.ua_sub << ",\"ub\":" << r.passive.ub_sub << "}"
                   << ",\"iti_pdose\":" << r.iti_pdose << ",\"iti_events\":" << r.iti_events << "}";
            };
            jf << "      \"q2_g4\": {\n        ";
            write_q2("V_A_cut", q2_cut_a); jf << ",\n        ";
            write_q2("V_A_full", q2_none_a); jf << ",\n        ";
            write_q2("V_B_cut", q2_cut_b); jf << ",\n        ";
            write_q2("V_B_full", q2_none_b); jf << "\n      },\n";

            jf << "      \"q3_g2\": {\n"
               << "        \"h0\": " << json_bgb(q3.h0_stats) << ",\n"
               << "        \"h1\": " << json_bgb(q3.h1_stats) << ",\n"
               << "        \"max_sub_h0\": " << q3.max_sub_h0 << ", \"max_sub_h1\": " << q3.max_sub_h1 << ",\n"
               << "        \"max_diff_h1_h0\": " << q3.max_diff_h1_h0 << ", \"l2_diff_h1_h0\": " << q3.l2_diff_h1_h0 << ",\n"
               << "        \"max_sub_cut_h0\": " << q3.max_sub_cut_h0 << ", \"max_sub_cut_h1\": " << q3.max_sub_cut_h1 << ",\n"
               << "        \"max_diff_cut_h1_h0\": " << q3.max_diff_cut_h1_h0 << ", \"l2_diff_cut_h1_h0\": " << q3.l2_diff_cut_h1_h0 << "\n"
               << "      },\n";

            auto write_q4 = [&](const char* lbl, const Q4Result& r) {
                jf << "\"" << lbl << "\":{\"harv\":" << r.harvest_rate << ",\"fmZ\":" << r.first_move_z
                   << ",\"faW\":" << r.false_alarm_w << ",\"latZ\":" << r.mean_lat_z << ",\"faW_t\":" << r.mean_fa_w_t
                   << ",\"fm_counts\":{\"X\":" << r.fm_x << ",\"Y\":" << r.fm_y << ",\"Z\":" << r.fm_z
                   << ",\"W\":" << r.fm_w << ",\"none\":" << r.fm_none << "}"
                   << ",\"trial0_bgb\":" << json_bgb(r.trial0_bgb)
                   << ",\"cue_win_b\":[" << r.cue_win_b[0] << "," << r.cue_win_b[1] << "," << r.cue_win_b[2] << "," << r.cue_win_b[3] << "]"
                   << ",\"z_win_b\":[" << r.z_win_b[0] << "," << r.z_win_b[1] << "," << r.z_win_b[2] << "," << r.z_win_b[3] << "]}";
            };
            jf << "      \"q4_track_d\": {\n        ";
            write_q4("V_A", q4_a); jf << ",\n        ";
            write_q4("V_B", q4_b); jf << "\n      }\n    }";
        }
    }
    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jf << "\n  ],\n  \"total_wall_sec\": " << std::fixed << std::setprecision(2) << tot_sec << "\n}\n";
    jf.close();
    std::printf("Done in %.2fs -> runs/so04_disc/forensics_epoch0.json\n", tot_sec);
    return 0;
}
