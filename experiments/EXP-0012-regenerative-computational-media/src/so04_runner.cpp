#include "so04_apparatus.hpp"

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

struct G0Res {
    bool executed = false;
    double min_a = 1e9, min_b = 1e9, nuis = 0.0, recov_a = 0.0, recov_b = 0.0;
    double bgA_act = 0.0, bgB_act = 0.0, bgA_R = 0.0, bgB_R = 0.0;
};

static bool run_so04_g0(const So02Graph& g, const So04State& base, const So04Config& cfg,
                        PersistentPool& pool, Watchdog& wd, uint64_t seed, G0Res& out) {
    out = G0Res{};
    for (int br = 0; br < 6; ++br) {
        So04State st = base;
        double pk_a = 0.0, pk_b = 0.0;
        if (br < 4) {
            double best_am = -1e9, best_bm = -1e9;
            for (uint32_t t = 0; t <= 48; ++t) {
                if (t <= 16) inject_so04_cue(g, st, br, t, 1.0f);
                if (!safe_step_so04(g, st, cfg, pool, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 10000 + br * 100 + t)) return false;
                auto sm = sample_so04(g, st);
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
                if (!safe_step_so04(g, st, cfg, pool, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 12000 + br * 100 + t)) return false;
                if (t >= 45) {
                    auto sm = sample_so04(g, st);
                    for (int k = 0; k < 4; ++k) {
                        out.recov_a = std::max(out.recov_a, sm.a[k]);
                        out.recov_b = std::max(out.recov_b, sm.b[k]);
                    }
                }
            }
        } else {
            for (uint32_t t = 0; t <= 48; ++t) {
                if (t <= 16) inject_so04_cue(g, st, br, t, 1.0f);
                if (!safe_step_so04(g, st, cfg, pool, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 10000 + br * 100 + t)) return false;
                auto sm = sample_so04(g, st);
                for (int k = 0; k < 4; ++k) { pk_a = std::max(pk_a, sm.a[k]); pk_b = std::max(pk_b, sm.b[k]); }
            }
            out.nuis = std::max(out.nuis, std::max(pk_a, pk_b));
        }
    }
    auto fb = extract_so02_features(g, base.s3.p2.s);
    out.bgA_act = fb.a_bg_act; out.bgB_act = fb.b_bg_act;
    out.bgA_R = fb.a_bg_R; out.bgB_R = fb.b_bg_R;
    out.executed = true;
    return true;
}

struct PhaseProbeRes {
    bool executed = false;
    double min_a = 0.0, mean_a = 0.0, min_b = 0.0, mean_b = 0.0;
    double acc_a = 0.0;
    int phase_4of4 = 0;
};

static bool run_so04_aged_probe(const So02Graph& g, const So04State& st_in, const So04Config& cfg,
                                PersistentPool& pool, Watchdog& wd, uint64_t sb, PhaseProbeRes& out) {
    out = PhaseProbeRes{};
    So04State anchor = st_in;
    bool in_ev = false;
    uint32_t low_cnt = 0;
    for (uint32_t t = 0; t < 400; ++t) {
        auto sm = sample_so04(g, anchor);
        double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
        if (mx >= 0.22) { in_ev = true; low_cnt = 0; }
        else if (in_ev && mx < 0.08) { if (++low_cnt >= 2) break; }
        if (!safe_step_so04(g, anchor, cfg, pool, wd, t, So02Intervention::NONE, sb + t)) return false;
    }

    const std::array<uint32_t, 4> waits = {0, 15, 35, 60};
    out.min_a = 1e9; out.min_b = 1e9;
    double sum_a = 0.0, sum_b = 0.0;
    int ok_cnt = 0, tot = 0, p4 = 0;
    for (size_t pi = 0; pi < waits.size(); ++pi) {
        So04State ph = anchor;
        for (uint32_t w = 0; w < waits[pi]; ++w) {
            if (!safe_step_so04(g, ph, cfg, pool, wd, w, So02Intervention::NONE, sb + 1000 + pi * 100 + w)) return false;
        }
        int br_w = 0;
        for (int br = 0; br < 4; ++br) {
            So04State pr = ph;
            double best_a = -1e9, best_b = -1e9;
            int best_aw = -1;
            for (uint32_t t = 0; t <= 55; ++t) {
                if (t <= 16) inject_so04_cue(g, pr, br, t, 1.0f);
                if (t >= 18 && t <= 42) {
                    auto sm = sample_so04(g, pr);
                    double a1 = sm.a[br], a2 = 0.0;
                    int aw = static_cast<int>(std::max_element(sm.a.begin(), sm.a.end()) - sm.a.begin());
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    if (a1 - a2 > best_a) { best_a = a1 - a2; best_aw = aw; }
                }
                if (t >= 32 && t <= 55) {
                    auto sm = sample_so04(g, pr);
                    double b1 = 0, b2 = 0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    best_b = std::max(best_b, b1 - b2);
                }
                if (!safe_step_so04(g, pr, cfg, pool, wd, t, So02Intervention::NONE, sb + 2000 + pi * 500 + br * 80 + t)) return false;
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
    out.executed = true;
    return true;
}

struct So04G3Res {
    bool executed = false;
    bool sw_ok = true;
    So04RichSummary h_none, h_shuf, q1_fwd, q1_rev, q2_fwd, q2_rev;
};

static bool run_so04_g3(const So02Graph& g, const So04State& base, const So04Config& cfg,
                        PersistentPool& pool, Watchdog& wd, uint64_t seed,
                        const std::array<int, 4>& c1, const std::array<int, 4>& c2, So04G3Res& out) {
    out = So04G3Res{};
    auto run_arm = [&](const std::array<int, 4>& cyc, bool rev, bool shuf, bool none,
                       uint64_t sb, So04RichSummary& res) -> bool {
        std::array<int, 4> fwd_next = {};
        for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
        So04State st = base;
        uint64_t sc = sb;
        if (none) {
            for (uint32_t t = 0; t < 2100; ++t) {
                if (!safe_step_so04(g, st, cfg, pool, wd, t, So02Intervention::NONE, sc++)) return false;
            }
        } else {
            std::vector<int> seq;
            if (shuf) {
                std::array<int, 20> bal = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2};
                for (int idx : bal) seq.push_back(cyc[idx]);
            } else {
                for (int r = 0; r < 5; ++r) {
                    if (!rev) for (int k = 0; k < 4; ++k) seq.push_back(cyc[k]);
                    else      for (int k = 3; k >= 0; --k) seq.push_back(cyc[k]);
                }
            }
            for (int c : seq) {
                if (!cue_so04(g, st, cfg, pool, wd, c, 105, sc)) return false;
                sc += 200;
            }
        }
        So04ContinuousDetector det;
        if (!run_silent_audited(g, st, cfg, pool, wd, 4000, So02Intervention::NONE, sc, out.sw_ok,
                                [&](uint32_t t, const So04State& cur) { det.update(t, sample_so04(g, cur)); })) {
            return false;
        }
        det.finalize(4000);
        res = det.summarize_all(fwd_next);
        return true;
    };

    if (!run_arm(c1, false, false, true,  seed + 100000, out.h_none)) return false;
    if (!run_arm(c1, false, true,  false, seed + 120000, out.h_shuf)) return false;
    if (!run_arm(c1, false, false, false, seed + 140000, out.q1_fwd)) return false;
    if (!run_arm(c1, true,  false, false, seed + 160000, out.q1_rev)) return false;
    if (!run_arm(c2, false, false, false, seed + 180000, out.q2_fwd)) return false;
    if (!run_arm(c2, true,  false, false, seed + 200000, out.q2_rev)) return false;
    out.executed = true;
    return true;
}

// ============================================================================
// JSON Serialization (explicit executed / NOT_EXECUTED markers everywhere)
// ============================================================================

static std::string json_perm(const std::array<int, 4>& p) {
    std::ostringstream os;
    os << "[" << p[0] << "," << p[1] << "," << p[2] << "," << p[3] << "]";
    return os.str();
}

static std::string json_rich(const So04RichSummary& t) {
    if (!t.executed) return "{\"executed\":false,\"status\":\"NOT_EXECUTED\"}";
    std::ostringstream os;
    os << std::fixed << std::setprecision(4)
       << "{\"executed\":true,\"ev\":" << t.ev
       << ",\"e_early\":" << t.e_early << ",\"e_mid\":" << t.e_mid << ",\"e_late\":" << t.e_late
       << ",\"latched\":" << t.latched_count << ",\"terminal_open\":" << t.terminal_open
       << ",\"unrecovered\":" << t.unrecovered_count << ",\"boundary_spanning\":" << t.boundary_spanning_count
       << ",\"H_visit\":" << t.H_visit << ",\"H_trans\":" << t.H_trans
       << ",\"self_repeat_rate\":" << t.self_repeat_rate << ",\"two_cycle_rate\":" << t.two_cycle_rate
       << ",\"repeat_rate\":" << t.repeat_rate << ",\"D_dir\":" << t.D_dir
       << ",\"dwell_mean\":" << t.dwell_mean << ",\"dwell_sd\":" << t.dwell_sd
       << ",\"gap_mean\":" << t.gap_mean << ",\"gap_sd\":" << t.gap_sd
       << ",\"b_rec\":" << t.b_rec_rate << "}";
    return os.str();
}

static std::string json_g4_arm(const So04G4ArmRes& a) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(5)
       << "{\"ua_sub\":" << a.ua_sub << ",\"ua_dir\":" << a.ua_dir
       << ",\"ub_sub\":" << a.ub_sub
       << ",\"w_xz\":" << a.w_xz << ",\"w_xw\":" << a.w_xw << ",\"pdose\":" << a.pdose << "}";
    return os.str();
}

static std::string json_td_arm(const So04TrackDArmRes& a) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4)
       << "{\"harvest\":" << a.harvest_rate << ",\"first_z\":" << a.first_move_z
       << ",\"false_w\":" << a.false_alarm_w << ",\"switch_count\":" << a.switch_count
       << ",\"lat_z\":" << a.mean_lat_z << ",\"sa_energy\":" << a.sa_energy << "}";
    return os.str();
}

struct So04ModelEval {
    std::string name;
    bool sw_ok = true;
    G0Res g0;
    So04G1Res g1;
    So04G2FactorialRes g2_fact;
    So04G2PulseRes g2_pulse;
    So04G3Res g3;
    So04G4Res g4;
    So04CrRes cr;
    PhaseProbeRes aged;
    So04TrackDRes td;
    double wall_sec = 0.0;
};

static std::string model_to_json(const So04ModelEval& m) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(5) << "{\n";
    os << "      \"name\": \"" << m.name << "\",\n";
    os << "      \"sw_ok\": " << (m.sw_ok ? "true" : "false") << ",\n";
    os << "      \"wall_sec\": " << m.wall_sec << ",\n";

    os << "      \"g0\": ";
    if (!m.g0.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"min_a\":" << m.g0.min_a << ",\"min_b\":" << m.g0.min_b
           << ",\"nuis\":" << m.g0.nuis << ",\"recov_a\":" << m.g0.recov_a << ",\"recov_b\":" << m.g0.recov_b
           << ",\"bgA_act\":" << m.g0.bgA_act << ",\"bgB_act\":" << m.g0.bgB_act
           << ",\"bgA_R\":" << m.g0.bgA_R << ",\"bgB_R\":" << m.g0.bgB_R << "},\n";
    }

    os << "      \"g1\": ";
    if (!m.g1.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"sw_ok\":" << (m.g1.sw_ok ? "true" : "false")
           << ",\"cold\":" << json_rich(m.g1.cold) << ",\"seeded\":" << json_rich(m.g1.seeded)
           << ",\"cut_bg\":" << json_rich(m.g1.cut_bg) << ",\"rescue_bg\":" << json_rich(m.g1.rescue_bg)
           << ",\"rescue_ev_before\":" << m.g1.rescue_ev_before << ",\"rescue_ev_after\":" << m.g1.rescue_ev_after
           << ",\"rescue_ok\":";
        if (m.g1.rescue_bg.executed) os << (m.g1.rescue_ok ? "true" : "false");
        else os << "\"NOT_EXECUTED\"";
        os << ",\"cut_a2b_executed\":" << (m.g1.cut_a2b_executed ? "true" : "false");
        if (m.g1.cut_a2b_executed) {
            os << ",\"cut_a2b_max_b\":" << m.g1.cut_a2b_max_b
               << ",\"cut_a2b_transient_b\":" << m.g1.cut_a2b_transient_b
               << ",\"cut_a2b_post_transient_b\":" << m.g1.cut_a2b_post_transient_b;
        } else {
            os << ",\"cut_a2b_status\":\"NOT_EXECUTED\"";
        }
        os << "},\n";
    }

    os << "      \"g2_factorial\": ";
    if (!m.g2_fact.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"zero_artificial_boost\":" << (m.g2_fact.zero_artificial_boost ? "true" : "false")
           << ",\"intact_ctx_diff\":" << m.g2_fact.intact_ctx_diff
           << ",\"cut_bgb_ctx_diff\":" << m.g2_fact.cut_bgb_ctx_diff
           << ",\"rx_ea_diff\":" << m.g2_fact.rx_ea_diff
           << ",\"bgb_m_H0\":" << m.g2_fact.bgb_m_H0 << ",\"bgb_m_H1\":" << m.g2_fact.bgb_m_H1
           << ",\"cut_a2b\":" << m.g2_fact.cut_a2b << ",\"shuf_e\":" << m.g2_fact.shuf_e
           << ",\"max_delivered_ea_diff\":" << m.g2_fact.max_delivered_ea_diff << "},\n";
    }

    os << "      \"g2_pulse\": ";
    if (!m.g2_pulse.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"tf_slow\":" << m.g2_pulse.tf_slow << ",\"tf_fast\":" << m.g2_pulse.tf_fast
           << ",\"lin_slow\":" << m.g2_pulse.lin_slow << ",\"lin_fast\":" << m.g2_pulse.lin_fast
           << ",\"nl1_slow\":" << m.g2_pulse.nl1_slow << ",\"nl1_fast\":" << m.g2_pulse.nl1_fast
           << ",\"dose_slow\":" << m.g2_pulse.dose_slow << ",\"dose_fast\":" << m.g2_pulse.dose_fast
           << ",\"dose_ratio\":" << m.g2_pulse.dose_ratio
           << ",\"dose_matched_ok\":" << (m.g2_pulse.dose_matched_ok ? "true" : "false") << "},\n";
    }

    os << "      \"g3\": ";
    if (!m.g3.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"sw_ok\":" << (m.g3.sw_ok ? "true" : "false")
           << ",\"h_none\":" << json_rich(m.g3.h_none) << ",\"h_shuf\":" << json_rich(m.g3.h_shuf)
           << ",\"c1_fwd\":" << json_rich(m.g3.q1_fwd) << ",\"c1_rev\":" << json_rich(m.g3.q1_rev)
           << ",\"c2_fwd\":" << json_rich(m.g3.q2_fwd) << ",\"c2_rev\":" << json_rich(m.g3.q2_rev) << "},\n";
    }

    os << "      \"g4\": ";
    if (!m.g4.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"full_law_iti\":" << (m.g4.full_law_iti ? "true" : "false")
           << ",\"sw_ok\":" << (m.g4.sw_ok ? "true" : "false")
           << ",\"no_idle\":" << json_g4_arm(m.g4.no_idle) << ",\"intact\":" << json_g4_arm(m.g4.intact)
           << ",\"cut\":" << json_g4_arm(m.g4.cut) << ",\"passive\":" << json_g4_arm(m.g4.passive)
           << ",\"shuf\":" << json_g4_arm(m.g4.shuf) << ",\"shuf_dose_ratio\":" << m.g4.shuf_dose_ratio
           << ",\"shuf_dose_ok\":" << (m.g4.shuf_dose_ok ? "true" : "false")
           << ",\"xz_xw_ratio\":" << m.g4.xz_xw_ratio << ",\"variants\":[";
        for (size_t vi = 0; vi < m.g4.variants.size(); ++vi) {
            const auto& v = m.g4.variants[vi];
            os << "{\"perm\":" << json_perm(v.perm) << ",\"sw_ok\":" << (v.sw_ok ? "true" : "false")
               << ",\"no_idle\":" << json_g4_arm(v.no_idle) << ",\"intact\":" << json_g4_arm(v.intact)
               << ",\"cut\":" << json_g4_arm(v.cut) << ",\"passive\":" << json_g4_arm(v.passive)
               << ",\"shuf\":" << json_g4_arm(v.shuf) << ",\"shuf_dose_ratio\":" << v.shuf_dose_ratio
               << ",\"shuf_dose_ok\":" << (v.shuf_dose_ok ? "true" : "false")
               << ",\"xz_xw_ratio\":" << v.xz_xw_ratio << "}" << (vi + 1 < m.g4.variants.size() ? "," : "");
        }
        os << "]},\n";
    }

    os << "      \"cr\": ";
    if (!m.cr.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"sw_ok\":" << (m.cr.sw_ok ? "true" : "false")
           << ",\"sil1\":" << json_rich(m.cr.sil1) << ",\"sil2\":" << json_rich(m.cr.sil2) << "},\n";
    }

    os << "      \"aged_intact\": ";
    if (!m.aged.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"},\n";
    else {
        os << "{\"executed\":true,\"min_a\":" << m.aged.min_a << ",\"mean_a\":" << m.aged.mean_a
           << ",\"min_b\":" << m.aged.min_b << ",\"mean_b\":" << m.aged.mean_b
           << ",\"acc_a\":" << m.aged.acc_a << ",\"phase_4of4\":" << m.aged.phase_4of4 << "},\n";
    }

    os << "      \"track_d\": ";
    if (!m.td.executed) os << "{\"executed\":false,\"status\":\"NOT_EXECUTED\"}\n";
    else {
        os << "{\"executed\":true,\"sw_ok\":" << (m.td.sw_ok ? "true" : "false")
           << ",\"intact\":" << json_td_arm(m.td.intact) << ",\"open_loop\":" << json_td_arm(m.td.open_loop)
           << ",\"sham\":" << json_td_arm(m.td.sham_act) << ",\"cut_a2b\":" << json_td_arm(m.td.cut_a2b)
           << ",\"cut_inter\":" << json_td_arm(m.td.cut_inter) << ",\"passive\":" << json_td_arm(m.td.passive)
           << ",\"no_idle\":" << json_td_arm(m.td.no_idle) << ",\"variants\":[";
        for (size_t vi = 0; vi < m.td.variants.size(); ++vi) {
            const auto& v = m.td.variants[vi];
            os << "{\"perm\":" << json_perm(v.perm) << ",\"sw_ok\":" << (v.sw_ok ? "true" : "false")
               << ",\"intact\":" << json_td_arm(v.intact) << ",\"open_loop\":" << json_td_arm(v.open_loop)
               << ",\"sham\":" << json_td_arm(v.sham_act) << ",\"cut_a2b\":" << json_td_arm(v.cut_a2b)
               << ",\"cut_inter\":" << json_td_arm(v.cut_inter) << ",\"passive\":" << json_td_arm(v.passive)
               << ",\"no_idle\":" << json_td_arm(v.no_idle) << "}" << (vi + 1 < m.td.variants.size() ? "," : "");
        }
        os << "]}\n";
    }

    os << "    }";
    return os.str();
}

static bool write_json_file(const std::string& path, const std::string& mode, uint32_t N, uint64_t seed,
                            const std::vector<So04ModelEval>& evals) {
    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << "{\n  \"mode\": \"" << mode << "\",\n  \"N\": " << N << ",\n  \"seed\": " << seed << ",\n  \"models\": [\n";
    for (size_t i = 0; i < evals.size(); ++i) {
        ofs << "    " << model_to_json(evals[i]) << (i + 1 < evals.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return true;
}

static bool run_full_battery(uint32_t N, uint64_t seed, const So04Config& cfg, const std::string& mname,
                             PersistentPool& pool, Watchdog& wd, bool full_g1_12k, bool do_g3,
                             const std::vector<std::array<int, 4>>& g4_perms, bool do_cr, bool do_td,
                             bool full_law_iti, const std::array<int, 4>& c1, const std::array<int, 4>& c2,
                             So04ModelEval& me) {
    auto tm0 = std::chrono::steady_clock::now();
    me.name = mname;
    uint32_t num_groups = std::max(1u, N / 65536u);
    So02Graph g = build_so02_graph(N, num_groups, seed, cfg.s3.p2.base.b_angle_jitter);
    if (!g.audit.zero_leakage_ok()) {
        std::cerr << "[FAIL] Graph zero-leakage audit failed for N=" << N << " seed=" << seed << "\n";
        return false;
    }

    So04State base;
    base.init(g, cfg, seed + 111);
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_step_so04(g, base, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, seed + 1000 + t)) return false;
    }

    if (!run_so04_g0(g, base, cfg, pool, wd, seed, me.g0)) return false;
    if (!run_so04_g1(g, base, cfg, pool, wd, seed, full_g1_12k, me.g1)) return false;
    me.sw_ok = me.sw_ok && me.g1.sw_ok;

    if (!run_so04_g2_factorial(g, base, cfg, pool, wd, seed, me.g2_fact)) return false;
    if (!run_so04_g2_pulse(g, base, cfg, pool, wd, seed, me.g2_pulse)) return false;

    if (do_g3) {
        if (!run_so04_g3(g, base, cfg, pool, wd, seed, c1, c2, me.g3)) return false;
        me.sw_ok = me.sw_ok && me.g3.sw_ok;
    }

    if (!g4_perms.empty()) {
        if (!run_so04_g4(g, base, cfg, pool, wd, seed, g4_perms, me.g4, full_law_iti)) return false;
        me.sw_ok = me.sw_ok && me.g4.sw_ok;
    }

    if (do_cr) {
        So04State cr_end;
        if (!run_so04_cross_regime(g, base, cfg, pool, wd, seed, me.cr, &cr_end)) return false;
        me.sw_ok = me.sw_ok && me.cr.sw_ok;
        if (!run_so04_aged_probe(g, cr_end, cfg, pool, wd, seed + 740000, me.aged)) return false;
    } else {
        So04State st = base;
        uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r) {
            for (int c : {0, 1, 2, 3}) {
                if (!cue_so04(g, st, cfg, pool, wd, c, 105, sc)) return false;
                sc += 200;
            }
        }
        if (!run_silent_audited(g, st, cfg, pool, wd, 2000, So02Intervention::NONE, sc, me.sw_ok,
                                [&](uint32_t, const So04State&) {})) return false;
        if (!run_so04_aged_probe(g, st, cfg, pool, wd, seed + 740000, me.aged)) return false;
    }

    if (do_td && !g4_perms.empty()) {
        if (!run_so04_track_d(g, base, cfg, pool, wd, seed, g4_perms, me.td, 8, full_law_iti)) return false;
        me.sw_ok = me.sw_ok && me.td.sw_ok;
    }

    me.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "disc16k";
    std::string out_dir = "runs/so04_disc";
    double max_wall = 300.0;
    bool full_law_iti = true;
    std::string seeds_arg = "";
    std::string models_arg = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if ((a == "--max_wall" || a == "--max-wall") && i + 1 < argc) max_wall = std::stod(argv[++i]);
        else if (a == "--full_law_iti" && i + 1 < argc) full_law_iti = (std::stoi(argv[++i]) != 0);
        else if (a == "--seeds" && i + 1 < argc) seeds_arg = argv[++i];
        else if (a == "--models" && i + 1 < argc) models_arg = argv[++i];
    }
    std::filesystem::create_directories(out_dir);

    auto parse_seeds = [&](std::vector<uint64_t> def_seeds) {
        if (seeds_arg.empty()) return def_seeds;
        std::vector<uint64_t> out;
        std::stringstream ss(seeds_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::stoull(tok));
        return out.empty() ? def_seeds : out;
    };
    auto model_selected = [&](const std::string& name) {
        if (models_arg.empty()) return true;
        std::stringstream ss(models_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (tok == name) return true;
        return false;
    };

    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + max_wall;
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    PersistentPool pool(18, true);

    const std::array<int, 4> disc_c1 = {0, 2, 1, 3}, disc_c2 = {2, 0, 3, 1};
    const std::vector<std::array<int, 4>> disc_perms = {{0, 1, 2, 3}, {1, 2, 3, 0}};

    // Fresh SO-04 holdout cycles (SetR1, SetR2) and permutations (V_M, V_N, V_O, V_P):
    // all 4 are in Class 3, zero exact overlap with V_A..V_L and zero cyclic equivalence
    // with any SO-02/SO-03 G3 cycle (SetA, SetP1, SetP2, SetQ1, SetQ2).
    const std::array<int, 4> hold_r1 = {0, 2, 3, 1}, hold_r2 = {1, 3, 2, 0};
    const std::vector<std::array<int, 4>> hold_perms4 = {{0, 2, 3, 1}, {1, 3, 2, 0}, {2, 3, 1, 0}, {3, 2, 0, 1}};
    const std::vector<std::array<int, 4>> hold_perms2 = {{0, 2, 3, 1}, {1, 3, 2, 0}};

    const std::vector<So04Family> disc_portfolio = {
        So04Family::M5_REF,
        So04Family::SO03_P1_MOD_STP,
        So04Family::SO03_P2_BG_ADAPT,
        So04Family::P2_NO_BG_ADAPT,
        So04Family::SO04_F12_DUALCOMP,
        So04Family::SO04_F12_QUIET,
        So04Family::SO04_DUALCOMP_P2
    };
    const std::vector<So04Family> holdout_portfolio = {
        So04Family::M5_REF,
        So04Family::SO03_P1_MOD_STP,
        So04Family::SO03_P2_BG_ADAPT,
        So04Family::P2_NO_BG_ADAPT,
        So04Family::SO04_F12_DUALCOMP,
        So04Family::SO04_F12_QUIET,
        So04Family::SO04_DUALCOMP_P2
    };

    if (mode == "disc16k" || mode == "disc65k") {
        uint32_t N = (mode == "disc16k") ? 16384 : 65536;
        std::vector<uint64_t> def_s = (mode == "disc16k") ? std::vector<uint64_t>{4001ULL} : std::vector<uint64_t>{4001ULL, 4002ULL};
        for (uint64_t sd : parse_seeds(def_s)) {
            std::vector<So04ModelEval> evals;
            for (auto fam : disc_portfolio) {
                if (!model_selected(so04_family_name(fam))) continue;
                So04Config cfg = make_so04_config(fam);
                So04ModelEval me;
                bool do_td = (fam != So04Family::SO03_P1_MOD_STP);
                if (!run_full_battery(N, sd, cfg, so04_family_name(fam), pool, wd, false, true, disc_perms,
                                      true, do_td, full_law_iti, disc_c1, disc_c2, me)) {
                    std::cerr << "[ABORT] " << mode << " failed on " << so04_family_name(fam) << "\n";
                    return 1;
                }
                std::printf("[%s s=%llu] %-18s | G0(minA=%.3f) | Aged(minA=%.3f acc=%.3f) | G2(ctx=%.3f cut=%.4f dr=%.4f) | G4(UA=%.3f dir=%.3f UB=%.3f) | TD(int=%.3f sham=%.3f) | sw_ok=%d | %.1fs\n",
                            mode.c_str(), (unsigned long long)sd, me.name.c_str(), me.g0.min_a, me.aged.min_a, me.aged.acc_a,
                            me.g2_fact.intact_ctx_diff, me.g2_fact.cut_bgb_ctx_diff, me.g2_pulse.dose_ratio,
                            me.g4.intact.ua_sub, me.g4.intact.ua_dir, me.g4.intact.ub_sub,
                            me.td.executed ? me.td.intact.harvest_rate : -1.0,
                            me.td.executed ? me.td.sham_act.harvest_rate : -1.0,
                            (int)me.sw_ok, me.wall_sec);
                std::fflush(stdout);
                evals.push_back(std::move(me));
            }
            write_json_file(out_dir + "/" + mode + "_seed" + std::to_string(sd) + ".json", mode, N, sd, evals);
        }
    } else if (mode == "holdout65k") {
        for (uint64_t sd : parse_seeds({99701ULL, 99702ULL, 99703ULL, 99704ULL})) {
            std::vector<So04ModelEval> evals;
            for (auto fam : holdout_portfolio) {
                if (!model_selected(so04_family_name(fam))) continue;
                So04Config cfg = make_so04_config(fam);
                So04ModelEval me;
                bool do_td = (fam != So04Family::SO03_P1_MOD_STP);
                if (!run_full_battery(65536, sd, cfg, so04_family_name(fam), pool, wd, true, true, hold_perms4,
                                      true, do_td, full_law_iti, hold_r1, hold_r2, me)) return 1;
                evals.push_back(std::move(me));
            }
            write_json_file(out_dir + "/holdout65k_seed" + std::to_string(sd) + ".json", mode, 65536, sd, evals);
        }
    } else if (mode == "holdout256k") {
        for (uint64_t sd : parse_seeds({99801ULL, 99802ULL})) {
            std::vector<So04ModelEval> evals;
            for (auto fam : {So04Family::M5_REF, So04Family::SO03_P1_MOD_STP, So04Family::SO03_P2_BG_ADAPT, So04Family::P2_NO_BG_ADAPT, So04Family::SO04_F12_DUALCOMP, So04Family::SO04_DUALCOMP_P2}) {
                if (!model_selected(so04_family_name(fam))) continue;
                So04Config cfg = make_so04_config(fam);
                So04ModelEval me;
                if (!run_full_battery(262144, sd, cfg, so04_family_name(fam), pool, wd, false, false, hold_perms2,
                                      false, true, full_law_iti, hold_r1, hold_r2, me)) return 1;
                evals.push_back(std::move(me));
            }
            write_json_file(out_dir + "/holdout256k_seed" + std::to_string(sd) + ".json", mode, 262144, sd, evals);
        }
    } else if (mode == "long50k") {
        for (uint64_t sd : parse_seeds({99701ULL, 99702ULL})) {
            So02Graph g = build_so02_graph(65536, 1, sd, so02_m5_default().base.b_angle_jitter);
            if (!g.audit.zero_leakage_ok()) return 1;
            std::ofstream ofs(out_dir + "/long50k_seed" + std::to_string(sd) + ".json");
            ofs << "{\n  \"mode\": \"long50k\", \"N\": 65536, \"seed\": " << sd << ", \"models\": [\n";
            const std::vector<So04Family> l50_fams = {
                So04Family::SO03_P1_MOD_STP, So04Family::SO03_P2_BG_ADAPT,
                So04Family::P2_NO_BG_ADAPT, So04Family::SO04_F12_DUALCOMP,
                So04Family::SO04_DUALCOMP_P2
            };
            bool first_m = true;
            for (auto fam : l50_fams) {
                if (!model_selected(so04_family_name(fam))) continue;
                So04Config cfg = make_so04_config(fam);
                So04State st;
                st.init(g, cfg, sd + 111);
                for (uint32_t t = 0; t < 400; ++t) {
                    if (!safe_step_so04(g, st, cfg, pool, wd, t, So02Intervention::CUT_BG_TO_A, sd + 1000 + t)) return 1;
                }
                bool l_sw_ok = true;
                So04ContinuousDetector det;
                if (!run_silent_audited(g, st, cfg, pool, wd, 50000, So02Intervention::NONE, sd + 50000, l_sw_ok,
                                        [&](uint32_t t, const So04State& cur) { det.update(t, sample_so04(g, cur)); })) {
                    return 1;
                }
                det.finalize(50000);
                auto full_sum = det.summarize_all({1, 2, 3, 0});
                auto wins = det.bin_windows(10000, {1, 2, 3, 0});

                PhaseProbeRes aged50k;
                if (!run_so04_aged_probe(g, st, cfg, pool, wd, sd + 900000, aged50k)) return 1;
                auto fb = extract_so02_features(g, st.s3.p2.s);
                if (!first_m) ofs << ",\n";
                first_m = false;
                ofs << "    {\"name\":\"" << so04_family_name(fam) << "\",\"sw_ok\":" << (l_sw_ok ? "true" : "false")
                    << ",\"bgA_act\":" << fb.a_bg_act << ",\"bgB_act\":" << fb.b_bg_act
                    << ",\"bgA_R\":" << fb.a_bg_R << ",\"bgB_R\":" << fb.b_bg_R
                    << ",\"aged50k\":{\"min_a\":" << aged50k.min_a << ",\"mean_a\":" << aged50k.mean_a
                    << ",\"acc_a\":" << aged50k.acc_a << ",\"phase_4of4\":" << aged50k.phase_4of4 << "}"
                    << ",\"full_summary\":" << json_rich(full_sum)
                    << ",\"windows\":[";
                for (size_t w = 0; w < wins.size(); ++w) {
                    ofs << json_rich(wins[w]) << (w + 1 < wins.size() ? "," : "");
                }
                ofs << "]}";
            }
            ofs << "\n  ]\n}\n";
        }
    } else if (mode == "ablation65k") {
        for (uint64_t sd : parse_seeds({99701ULL, 99702ULL, 99703ULL, 99704ULL})) {
            std::vector<So04ModelEval> evals;
            auto run_abl = [&](const std::string& nm, So04Family fam, So03Ablation abl, So04Ablation abl4, bool do_td) -> bool {
                if (!model_selected(nm)) return true;
                So04Config cfg = make_so04_config(fam, abl, abl4);
                So04ModelEval me;
                if (!run_full_battery(65536, sd, cfg, nm, pool, wd, false, false, hold_perms2,
                                      false, do_td, full_law_iti, hold_r1, hold_r2, me)) return false;
                evals.push_back(std::move(me));
                return true;
            };
            if (!run_abl("P1_intact",       So04Family::SO03_P1_MOD_STP,   So03Ablation{}, So04Ablation{}, false)) return 1;
            if (!run_abl("P1_no_stp",       So04Family::SO03_P1_MOD_STP,   So03Ablation{true, false, false, false}, So04Ablation{}, false)) return 1;
            if (!run_abl("P1_no_bore",      So04Family::SO03_P1_MOD_STP,   So03Ablation{false, true, false, false}, So04Ablation{}, false)) return 1;
            if (!run_abl("P1_no_nov",       So04Family::SO03_P1_MOD_STP,   So03Ablation{false, false, true, false}, So04Ablation{}, false)) return 1;
            if (!run_abl("P2_intact",       So04Family::SO03_P2_BG_ADAPT,  So03Ablation{}, So04Ablation{}, true)) return 1;
            if (!run_abl("P2_no_bg_adapt",  So04Family::P2_NO_BG_ADAPT,    So03Ablation{}, So04Ablation{}, true)) return 1;
            if (!run_abl("F12_intact",      So04Family::SO04_F12_DUALCOMP, So03Ablation{}, So04Ablation{}, true)) return 1;
            if (!run_abl("F12_no_dend",     So04Family::SO04_F12_DUALCOMP, So03Ablation{}, So04Ablation{true, false, false, false}, true)) return 1;
            if (!run_abl("F12_no_vip",      So04Family::SO04_F12_DUALCOMP, So03Ablation{}, So04Ablation{false, true, false, false}, true)) return 1;
            if (!run_abl("F12_no_nov_fast", So04Family::SO04_F12_DUALCOMP, So03Ablation{}, So04Ablation{false, false, true, false}, true)) return 1;
            if (!run_abl("F12_no_bga",      So04Family::SO04_F12_DUALCOMP, So03Ablation{}, So04Ablation{false, false, false, true}, true)) return 1;
            if (!run_abl("DCP2_intact",     So04Family::SO04_DUALCOMP_P2,  So03Ablation{}, So04Ablation{}, true)) return 1;
            if (!run_abl("DCP2_no_dend",    So04Family::SO04_DUALCOMP_P2,  So03Ablation{}, So04Ablation{true, false, false, false}, true)) return 1;
            if (!run_abl("DCP2_no_vip",     So04Family::SO04_DUALCOMP_P2,  So03Ablation{}, So04Ablation{false, true, false, false}, true)) return 1;
            if (!run_abl("DCP2_no_bga",     So04Family::SO04_DUALCOMP_P2,  So03Ablation{}, So04Ablation{false, false, false, true}, true)) return 1;

            write_json_file(out_dir + "/ablation65k_seed" + std::to_string(sd) + ".json", mode, 65536, sd, evals);
        }
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    return 0;
}
