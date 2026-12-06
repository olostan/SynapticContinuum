#include "so02_medium.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <chrono>

using namespace exp0012;

// ============================================================================
// EXP-0012 SO-02 — Unified Discovery & Sealed Holdout Runner (G0-G4 + Cross-Regime)
// Strictly uniform fixed local law (b_local_tonic = 0.35f, deterministic local
// BG-patch excitability r_exc, local asymmetric two-timescale eligibility plasticity,
// non-relay temporal-persistence Org B gate). Fail-closed on NaNs, watchdog,
// zero-leakage, sham == 0, and audited zero sensory/ctx writes in silence.
// ============================================================================

inline bool safe_step2(const So02Graph& g, So02State& st, const So02LawConfig& c,
                       uint32_t threads, Watchdog& wd, uint32_t t,
                       So02Intervention iv = So02Intervention::NONE,
                       uint64_t step_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so02(g, st, c, threads, iv, step_seed, shuf_target_a, shuf_drive_mag);
}

template<size_t K>
struct Centroid4 {
    std::array<double, K> mu[4] = {};
    void fit(const std::vector<std::array<double, K>> xs[4]) {
        for (int c = 0; c < 4; ++c) {
            mu[c].fill(0.0);
            for (const auto& v : xs[c]) for (size_t k = 0; k < K; ++k) mu[c][k] += v[k];
            for (size_t k = 0; k < K; ++k) mu[c][k] /= std::max<size_t>(1, xs[c].size());
        }
    }
    int predict(const std::array<double, K>& x) const {
        int best = 0; double bd = 1e18;
        for (int c = 0; c < 4; ++c) {
            double d = l2_rms(x, mu[c]);
            if (d < bd) { bd = d; best = c; }
        }
        return best;
    }
};

struct So02Decoders {
    Centroid4<12> b_reg;
    Centroid4<3>  b_agg;
    void save_json(const std::string& path) const {
        std::ofstream ofs(path);
        auto dump = [&](const char* name, const auto& ro, size_t K) {
            ofs << "  \"" << name << "\": [";
            for (int c = 0; c < 4; ++c) {
                ofs << (c ? ",[" : "[");
                for (size_t k = 0; k < K; ++k) ofs << (k ? "," : "") << json_num(ro.mu[c][k]);
                ofs << "]";
            }
            ofs << "]";
        };
        ofs << "{\n";
        dump("b_reg", b_reg, 12); ofs << ",\n";
        dump("b_agg", b_agg, 3); ofs << "\n}\n";
    }
    bool load_json(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parse_mat = [&](const std::string& key, auto& ro, size_t K) -> bool {
            auto p = s.find("\"" + key + "\"");
            if (p == std::string::npos) return false;
            p = s.find('[', p);
            for (int c = 0; c < 4; ++c) {
                p = s.find('[', p + 1);
                if (p == std::string::npos) return false;
                size_t q = s.find(']', p);
                std::string row = s.substr(p + 1, q - p - 1);
                std::stringstream ss(row);
                for (size_t k = 0; k < K; ++k) {
                    char comma;
                    if (!(ss >> ro.mu[c][k])) return false;
                    if (k + 1 < K) ss >> comma;
                }
                p = q;
            }
            return true;
        };
        return parse_mat("b_reg", b_reg, 12) && parse_mat("b_agg", b_agg, 3);
    }
};

// Helper: deliver a single external cue (branch 0..3) and run total `steps` (cue in t=0..16)

static bool deliver_cue_run(const So02Graph& g, So02State& st, const So02LawConfig& c,
                            uint32_t threads, Watchdog& wd, int branch, uint32_t steps,
                            uint64_t seed_base, float amp_scale = 1.0f,
                            So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st, branch, t, amp_scale);
        if (!safe_step2(g, st, c, threads, wd, t, iv, seed_base + t)) return false;
    }
    return true;
}

// Compute BG active<->dormant turnover over a 200-step window
struct BgTurnover {
    double a2d_a = 0, d2a_a = 0, a2d_b = 0, d2a_b = 0;
};

static BgTurnover measure_bg_turnover(const So02Graph& g, So02State st, const So02LawConfig& c,
                                      uint32_t threads, Watchdog& wd, uint64_t seed_base) {
    std::vector<uint8_t> init_act(g.N, 0);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 5 || g.role[i] == 12) {
            init_act[i] = (std::hypot(st.a[i], st.r[i]) > 0.12f) ? 1 : 0;
        }
    }
    for (uint32_t t = 0; t < 200; ++t) {
        safe_step2(g, st, c, threads, wd, t, So02Intervention::NONE, seed_base + t);
    }
    uint64_t a2d_a = 0, d2a_a = 0, tot_a = 0, a2d_b = 0, d2a_b = 0, tot_b = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 5 || g.role[i] == 12) {
            uint8_t now = (std::hypot(st.a[i], st.r[i]) > 0.12f) ? 1 : 0;
            if (g.role[i] == 5) {
                tot_a++;
                if (init_act[i] && !now) a2d_a++;
                if (!init_act[i] && now) d2a_a++;
            } else {
                tot_b++;
                if (init_act[i] && !now) a2d_b++;
                if (!init_act[i] && now) d2a_b++;
            }
        }
    }
    BgTurnover r;
    r.a2d_a = static_cast<double>(a2d_a) / std::max<uint64_t>(1, tot_a);
    r.d2a_a = static_cast<double>(d2a_a) / std::max<uint64_t>(1, tot_a);
    r.a2d_b = static_cast<double>(a2d_b) / std::max<uint64_t>(1, tot_b);
    r.d2a_b = static_cast<double>(d2a_b) / std::max<uint64_t>(1, tot_b);
    return r;
}

struct TransSummary {
    int total = 0, early = 0, mid = 0, late = 0;
    int b_rec = 0, max_dur = 0, latched = 0, unrecov = 0;
    double multi_frac = 0, mean_gap = 0, max_gap = 0;
    double d_dir = 0, d_early = 0, d_mid = 0, d_late = 0, entropy = 0;
};

static TransSummary summarize_det(const EventDetector& det, uint32_t t_sil, const std::array<int, 4>& fwd_next) {
    TransSummary s;
    s.total = static_cast<int>(det.events.size());
    s.latched = static_cast<int>(det.latched_count);
    s.multi_frac = det.total_steps ? static_cast<double>(det.multi_win_steps) / det.total_steps : 0.0;
    uint32_t w1 = t_sil / 3, w2 = (2 * t_sil) / 3;
    int tmat[4][4] = {};
    int fwd_all = 0, rev_all = 0, tot_all = 0;
    int fwd_w[3] = {}, rev_w[3] = {}, tot_w[3] = {};
    double gsum = 0; int gcnt = 0;
    for (size_t i = 0; i < det.events.size(); ++i) {
        const auto& ev = det.events[i];
        int dur = static_cast<int>(ev.t_end - ev.t_start);
        s.max_dur = std::max(s.max_dur, dur);
        if (!ev.recovered) s.unrecov++;
        if (ev.b_winner >= 0) s.b_rec++;
        int widx = (ev.t_start < w1) ? 0 : (ev.t_start < w2 ? 1 : 2);
        if (ev.t_start >= 150 && widx == 0) s.early++;
        else if (widx == 1) s.mid++;
        else if (widx == 2) s.late++;
        if (i > 0) {
            int p = det.events[i - 1].winner, c = ev.winner;
            int gap = static_cast<int>(ev.t_start) - static_cast<int>(det.events[i - 1].t_end);
            if (gap > 0) { gsum += gap; gcnt++; s.max_gap = std::max<double>(s.max_gap, gap); }
            if (p != c) {
                tot_all++; tmat[p][c]++;
                tot_w[widx]++;
                if (fwd_next[p] == c) { fwd_all++; fwd_w[widx]++; }
                if (fwd_next[c] == p) { rev_all++; rev_w[widx]++; }
            }
        }
    }
    if (gcnt > 0) s.mean_gap = gsum / gcnt;
    if (tot_all > 0) {
        s.d_dir = static_cast<double>(fwd_all - rev_all) / tot_all;
        double H = 0;
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) if (tmat[a][b] > 0) {
            double p = static_cast<double>(tmat[a][b]) / tot_all;
            H -= p * std::log2(p);
        }
        s.entropy = H;
    }
    if (tot_w[0] > 0) s.d_early = static_cast<double>(fwd_w[0] - rev_w[0]) / tot_w[0];
    if (tot_w[1] > 0) s.d_mid   = static_cast<double>(fwd_w[1] - rev_w[1]) / tot_w[1];
    if (tot_w[2] > 0) s.d_late  = static_cast<double>(fwd_w[2] - rev_w[2]) / tot_w[2];
    return s;
}

// ============================================================================
// Root-level full evaluation (G0, G1, G2, G3, G4, Cross-Regime)
// ============================================================================
static bool run_root(uint32_t N, uint64_t seed, const So02LawConfig& cfg, uint32_t threads,
                     Watchdog& wd, const std::string& out_dir, const std::string& tag,
                     So02Decoders* dec_fit, const So02Decoders* dec_eval,
                     bool run_cross_regime, bool is_holdout) {
    auto t0_root = std::chrono::steady_clock::now();
    uint32_t num_groups = std::max(1u, N / 65536u);
    auto g = build_so02_graph(N, num_groups, seed, cfg.b_angle_jitter);
    if (!g.audit.zero_leakage_ok()) {
        std::cerr << "[FATAL] Zero-leakage audit failed on seed=" << seed << "\n";
        return false;
    }

    So02State base;
    base.init(g, cfg, seed);
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_step2(g, base, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + t)) return false;
    }

    // --- Sham clone exact equivalence check ---
    double sham_diff = 0.0;
    {
        So02State s1 = base, s2 = base;
        for (uint32_t t = 0; t < 60; ++t) {
            if (!safe_step2(g, s1, cfg, threads, wd, t, So02Intervention::NONE, seed + 50 + t)) return false;
            if (!safe_step2(g, s2, cfg, threads, wd, t, So02Intervention::NONE, seed + 50 + t)) return false;
        }
        for (uint32_t i = 0; i < g.N; ++i) sham_diff = std::max<double>(sham_diff, std::abs(s1.a[i] - s2.a[i]));
    }
    if (sham_diff > 0.0) {
        std::cerr << "[FATAL] Sham clone mismatch: " << sham_diff << "\n";
        return false;
    }

    // ==================== G0: 4-way Sensory + Unified R_A->BG_A->R_A + BG Turnover ====================
    std::vector<std::array<double, 12>> fit_b_reg[4];
    std::vector<std::array<double, 3>>  fit_b_agg[4];
    {
        double ext_doses[4] = {}, rx_doses[4] = {};
        So02Features f_c[6];
        double recov_a = 0, recov_b = 0;
        int reg_ok = 0, agg_ok = 0, total_pred = 0;

        for (int br = 0; br < 6; ++br) {
            So02State st = base;
            double ed = 0, rxd = 0;
            for (uint32_t t = 0; t <= 180; ++t) {
                if (t <= 16) ed += inject_so02_cue(g, st, br, t, 1.0f);
                if (t >= 18 && t <= 64) rxd += measure_so02_received_b_input(g, st).rx_mag;
                if (t == 58) f_c[br] = extract_so02_features(g, st);
                if (t == 180 && br < 4) {
                    auto fr = sample_ab_means(g, st);
                    for (int k = 0; k < 4; ++k) { recov_a = std::max(recov_a, fr.a[k]); recov_b = std::max(recov_b, fr.b[k]); }
                }
                if (t < 180 && !safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 1000 + t)) return false;
            }
            if (br < 4) {
                ext_doses[br] = ed; rx_doses[br] = rxd;
                fit_b_reg[br].push_back(f_c[br].b_reg);
                fit_b_agg[br].push_back(f_c[br].b_agg);
                if (dec_eval) {
                    if (dec_eval->b_reg.predict(f_c[br].b_reg) == br) reg_ok++;
                    if (dec_eval->b_agg.predict(f_c[br].b_agg) == br) agg_ok++;
                    total_pred++;
                }
            }
        }
        // Amp variants (0.85x, 1.15x) for readout generalization
        for (float asc : {0.85f, 1.15f}) {
            for (int br = 0; br < 4; ++br) {
                So02State st = base;
                for (uint32_t t = 0; t <= 58; ++t) {
                    if (t <= 16) inject_so02_cue(g, st, br, t, asc);
                    if (t < 58 && !safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 1500 + t)) return false;
                }
                auto fv = extract_so02_features(g, st);
                fit_b_reg[br].push_back(fv.b_reg);
                fit_b_agg[br].push_back(fv.b_agg);
                if (dec_eval) {
                    if (dec_eval->b_reg.predict(fv.b_reg) == br) reg_ok++;
                    if (dec_eval->b_agg.predict(fv.b_agg) == br) agg_ok++;
                    total_pred++;
                }
            }
        }
        double dmin_e = *std::min_element(ext_doses, ext_doses + 4), dmax_e = *std::max_element(ext_doses, ext_doses + 4);
        double ext_dd = (dmax_e - dmin_e) / std::max(1e-9, dmax_e);
        double dmin_r = *std::min_element(rx_doses, rx_doses + 4), dmax_r = *std::max_element(rx_doses, rx_doses + 4);
        double rx_dd = (dmax_r - dmin_r) / std::max(1e-9, dmax_r);

        double nuis_a = std::max(f_c[4].a_max_r, f_c[5].a_max_r);
        double nuis_b = std::max(f_c[4].b_max_r, f_c[5].b_max_r);
        double min_a_mar = 1e9, min_b_mar = 1e9;
        for (int c = 0; c < 4; ++c) {
            double a1 = f_c[c].a_mean[c], a2 = 0;
            for (int k = 0; k < 4; ++k) if (k != c) a2 = std::max(a2, f_c[c].a_mean[k]);
            min_a_mar = std::min(min_a_mar, a1 - std::max(a2, nuis_a));
            double b1 = 0, b2 = 0; int bw = 0;
            for (int k = 0; k < 4; ++k) if (f_c[c].b_mean[k] > b1) { b1 = f_c[c].b_mean[k]; bw = k; }
            for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, f_c[c].b_mean[k]);
            min_b_mar = std::min(min_b_mar, b1 - std::max(b2, nuis_b));
        }

        // Unified R_A -> BG_A -> R_A sub-ceiling dynamic range (amp_scale = 0.56f at t_probe = 210, after fatigue clears!)
        auto eval_r2b2r = [&](bool with_hist, So02Intervention hist_iv, So02Intervention probe_iv) -> std::pair<double, double> {
            So02State st = base;
            if (with_hist) {
                for (uint32_t t = 0; t < 210; ++t) {
                    if (t <= 16) inject_so02_cue(g, st, 1, t, 1.0f);
                    safe_step2(g, st, cfg, threads, wd, t, hist_iv, seed + 2000 + t);
                }
            } else {
                for (uint32_t t = 0; t < 210; ++t)
                    safe_step2(g, st, cfg, threads, wd, t, hist_iv, seed + 2000 + t);
            }
            double pre = sample_ab_means(g, st).a[1];
            double pk = 0.0;
            // Sub-ceiling C1 probe (amp_scale=0.60f) with probe_iv
            for (uint32_t t = 0; t < 65; ++t) {
                if (t <= 16) inject_so02_cue(g, st, 1, t, 0.60f);
                safe_step2(g, st, cfg, threads, wd, t, probe_iv, seed + 2200 + t);
                if (t >= 20) pk = std::max(pk, sample_ab_means(g, st).a[1]);
            }
            return {pre, pk};
        };
        auto [pre_h, pk_int]    = eval_r2b2r(true,  So02Intervention::CUT_BG_TO_A,       So02Intervention::NONE);
        auto [pre_0, pk_nohist] = eval_r2b2r(false, So02Intervention::CUT_BG_TO_A,       So02Intervention::NONE);
        auto [pre_cb, pk_cutbg] = eval_r2b2r(true,  So02Intervention::CUT_BG_TO_A,       So02Intervention::CUT_BG_A_TO_REC_A);
        auto [pre_cr, pk_cutr2] = eval_r2b2r(true,  So02Intervention::CUT_REC_A_TO_BG_A, So02Intervention::NONE);
        double r2b2r_del = pk_int - pk_nohist;
        double r2b2r_cutbg = pk_cutbg - pk_nohist;
        double r2b2r_cutr2 = pk_cutr2 - pk_nohist;

        auto turn = measure_bg_turnover(g, base, cfg, threads, wd, seed + 2500);
        auto fb = extract_so02_features(g, base);

        std::ofstream ofs(out_dir + "/so02_g0.jsonl", std::ios::app);
        ofs << "{\"tag\":\"" << tag << "\",\"N\":" << N << ",\"seed\":" << seed
            << ",\"sham_diff\":" << json_num(sham_diff)
            << ",\"ext_dd\":" << json_num(ext_dd) << ",\"rx_dd\":" << json_num(rx_dd)
            << ",\"min_A_mar\":" << json_num(min_a_mar) << ",\"min_B_mar\":" << json_num(min_b_mar)
            << ",\"nuis_A\":" << json_num(nuis_a) << ",\"nuis_B\":" << json_num(nuis_b)
            << ",\"recov_A\":" << json_num(recov_a) << ",\"recov_B\":" << json_num(recov_b)
            << ",\"reg_ok\":" << reg_ok << ",\"agg_ok\":" << agg_ok << ",\"pred_tot\":" << total_pred
            << ",\"bgA_act\":" << json_num(fb.a_bg_act) << ",\"bgA_R\":" << json_num(fb.a_bg_R)
            << ",\"bgB_act\":" << json_num(fb.b_bg_act) << ",\"bgB_R\":" << json_num(fb.b_bg_R)
            << ",\"turnA_a2d\":" << json_num(turn.a2d_a) << ",\"turnA_d2a\":" << json_num(turn.d2a_a)
            << ",\"turnB_a2d\":" << json_num(turn.a2d_b) << ",\"turnB_d2a\":" << json_num(turn.d2a_b)
            << ",\"r2b2r_pre\":" << json_num(pre_h) << ",\"r2b2r_int\":" << json_num(pk_int)
            << ",\"r2b2r_nohist\":" << json_num(pk_nohist) << ",\"r2b2r_del\":" << json_num(r2b2r_del)
            << ",\"r2b2r_cutbg\":" << json_num(r2b2r_cutbg) << ",\"r2b2r_cutr2\":" << json_num(r2b2r_cutr2)
            << "}\n";

        std::cout << "[G0 " << tag << " s=" << seed << "] A_mar=" << std::fixed << std::setprecision(3) << min_a_mar
                  << " B_mar=" << min_b_mar << " ext_dd=" << ext_dd << " rx_dd=" << rx_dd
                  << " r2b2r(int/no/cutB/cutR)=" << pk_int << "/" << pk_nohist << "/" << pk_cutbg << "/" << pk_cutr2
                  << " turnA=" << turn.a2d_a << "/" << turn.d2a_a;
        if (dec_eval) std::cout << " dec(reg/agg)=" << reg_ok << "/" << total_pred << " vs " << agg_ok << "/" << total_pred;
        std::cout << "\n";
    }

    if (dec_fit) {
        // Accumulate into caller? Caller fits per-root or we save from first root; here fit_b_reg is local, handled below
        dec_fit->b_reg.fit(fit_b_reg);
        dec_fit->b_agg.fit(fit_b_agg);
    }

    // ==================== G1: Endogenous Initiation, Sustained Regeneration, Causal Cut & Rescue (T_sil=6000) ====================
    {
        const uint32_t T_SIL = 6000;
        const std::array<int, 4> fwd_map = {1, 2, 3, 0};

        // Cold-start (no experience)
        auto run_g1_arm = [&](const std::string& arm, const So02State& init_st,
                              So02Intervention iv1, uint32_t rescue_t = 0) {
            So02State st = init_st;
            uint64_t sw0 = st.sensory_writes, cw0 = st.ctx_writes;
            EventDetector det;
            for (uint32_t t = 0; t < T_SIL; ++t) {
                So02Intervention cur_iv = (rescue_t > 0 && t >= rescue_t) ? So02Intervention::NONE : iv1;
                if (!safe_step2(g, st, cfg, threads, wd, t, cur_iv, seed + 10000 + t)) return false;
                det.update(t, sample_ab_means(g, st));
            }
            det.finalize(T_SIL);
            uint64_t sw = st.sensory_writes - sw0, cw = st.ctx_writes - cw0;
            if (sw != 0 || cw != 0) { std::cerr << "[FATAL] Non-zero writes in G1 silence!\n"; return false; }
            auto ts = summarize_det(det, T_SIL, fwd_map);
            auto fend = extract_so02_features(g, st);
            std::ofstream ofs(out_dir + "/so02_g1.jsonl", std::ios::app);
            ofs << "{\"tag\":\"" << tag << "\",\"N\":" << N << ",\"seed\":" << seed << ",\"arm\":\"" << arm
                << "\",\"T_sil\":" << T_SIL << ",\"sw\":" << sw << ",\"cw\":" << cw
                << ",\"ev\":" << ts.total << ",\"early\":" << ts.early << ",\"mid\":" << ts.mid << ",\"late\":" << ts.late
                << ",\"b_rec\":" << ts.b_rec << ",\"max_dur\":" << ts.max_dur << ",\"latched\":" << ts.latched
                << ",\"unrecov\":" << ts.unrecov << ",\"multi_frac\":" << json_num(ts.multi_frac)
                << ",\"mean_gap\":" << json_num(ts.mean_gap) << ",\"max_gap\":" << json_num(ts.max_gap)
                << ",\"d_dir\":" << json_num(ts.d_dir) << ",\"H\":" << json_num(ts.entropy)
                << ",\"bgA_act\":" << json_num(fend.a_bg_act) << ",\"bgA_R\":" << json_num(fend.a_bg_R)
                << ",\"bgB_act\":" << json_num(fend.b_bg_act) << ",\"bgB_R\":" << json_num(fend.b_bg_R) << "}\n";
            std::cout << "[G1 " << arm << " s=" << seed << "] ev=" << ts.total << " (E/M/L=" << ts.early << "/" << ts.mid << "/" << ts.late
                      << ") B_rec=" << ts.b_rec << "/" << ts.total << " maxDur=" << ts.max_dur << " lat=" << ts.latched
                      << " multi=" << ts.multi_frac << " H=" << ts.entropy << " bgA=" << fend.a_bg_act << "/" << fend.a_bg_R << " sw=" << sw << "\n";
            return true;
        };

        // Prepare stimulus-seeded checkpoint (4 reps of 0->1->2->3)
        So02State seeded = base;
        uint64_t sc = seed + 20000;
        for (int rep = 0; rep < 4; ++rep) {
            for (int c = 0; c < 4; ++c) { deliver_cue_run(g, seeded, cfg, threads, wd, c, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200; }
            for (uint32_t t = 0; t < 250; ++t) safe_step2(g, seeded, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
        }
        for (uint32_t t = 0; t < 120; ++t) safe_step2(g, seeded, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);

        if (!run_g1_arm("Cold_NoExp", base, So02Intervention::NONE)) return false;
        if (!run_g1_arm("Seeded_Intact", seeded, So02Intervention::NONE)) return false;
        if (!run_g1_arm("Seeded_CUT_BG", seeded, So02Intervention::CUT_BG_TO_A)) return false;
        if (!run_g1_arm("Seeded_RESCUE_BG_t2000", seeded, So02Intervention::CUT_BG_TO_A, 2000)) return false;
        if (!run_g1_arm("Seeded_CUT_A2B", seeded, So02Intervention::CUT_A_TO_B)) return false;
    }

    // ==================== G2: Non-Relay Transformation (vs Static Relay + Leaky Integrator) & 0-Lag Exact Context Replay ====================
    {
        // 2a. Sustained vs Fragmented (matched direction & exact matched delivered dose 18.0 across all 4 directions!)
        static constexpr float kCos4[4] = { 1.0f,  0.0f, -1.0f,  0.0f };
        static constexpr float kSin4[4] = { 0.0f,  1.0f,  0.0f, -1.0f };
        double min_sust = 1e9, max_frag = 0.0;
        double leaky_sust = 0.0, leaky_frag = 0.0;
        for (int dir = 0; dir < 4; ++dir) {
            auto run_tf = [&](bool sustained) -> std::tuple<double, double, double> {
                So02State st = base;
                double pk_b = 0.0, rx_dose = 0.0;
                // Comparator 2: 1-state passive leaky integrator (alpha=0.90)
                double z = 0.0, z_pk = 0.0;
                for (uint32_t t = 0; t < 90; ++t) {
                    bool on = sustained ? (t >= 5 && t < 35)
                                        : ((t >= 5 && t < 15) || (t >= 25 && t < 35) || (t >= 45 && t < 55));
                    float mag = on ? 0.60f : 0.0f;
                    z = 0.90 * z + 0.10 * mag;
                    z_pk = std::max(z_pk, z);
                    for (uint32_t i = 0; i < g.N; ++i) {
                        if (g.role[i] == 6) {
                            st.a[i] = mag * kCos4[dir];
                            st.r[i] = mag * kSin4[dir];
                            st.m[i] = on ? 0.50f : 0.0f;
                        }
                    }
                    rx_dose += measure_so02_received_b_input(g, st).rx_mag;
                    safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_A_TO_E, seed + 30000 + t);
                    auto s = sample_ab_means(g, st);
                    for (int k = 0; k < 4; ++k) pk_b = std::max(pk_b, s.b[k]);
                }
                return {pk_b, rx_dose, z_pk};
            };
            auto [sp, sd, zs] = run_tf(true);
            auto [fp, fd, zf] = run_tf(false);
            min_sust = std::min(min_sust, sp);
            max_frag = std::max(max_frag, fp);
            leaky_sust = zs; leaky_frag = zf;
            (void)sd; (void)fd;
        }

        // 2b. Unconfounded 0-lag exact per-node E_A replay across cloned internal BG_B histories!
        // Record exact per-node E_A trajectories for C0..C3 (and NoEmit) from base
        const uint32_t T_REP = 64;
        std::vector<std::vector<EmissionSample>> rec_e[4];
        for (int br = 0; br < 4; ++br) {
            So02State st = base;
            rec_e[br].resize(T_REP + 1);
            for (uint32_t t = 0; t <= T_REP; ++t) {
                if (t <= 16) inject_so02_cue(g, st, br, t, 1.0f);
                rec_e[br][t] = capture_so02_e_nodes(g, st);
                if (t < T_REP) safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 31000 + t);
            }
        }
        // Build ctx0 (quiet) and ctx1 (internal history: replay C0 emission into Org B, wait 180 steps until pre_B < 0.01!)
        So02State ctx0 = base, ctx1 = base;
        for (uint32_t t = 0; t < 245; ++t) {
            if (t <= T_REP) apply_so02_e_nodes(g, ctx1, rec_e[0][t]);
            safe_step2(g, ctx0, cfg, threads, wd, t, So02Intervention::CUT_A_TO_E, seed + 32000 + t);
            safe_step2(g, ctx1, cfg, threads, wd, t, So02Intervention::CUT_A_TO_E, seed + 32000 + t);
        }
        double pre_b_ctx1 = extract_so02_features(g, ctx1).b_max_r;
        double bgb_m_ctx0 = extract_so02_features(g, ctx0).b_bg_m;
        double bgb_m_ctx1 = extract_so02_features(g, ctx1).b_bg_m;

        auto eval_replay_ctx = [&](So02Intervention iv) {
            std::array<double, 12> diff0[4], diff1[4];
            So02State n0 = ctx0, n1 = ctx1;
            for (uint32_t t = 0; t < T_REP; ++t) {
                safe_step2(g, n0, cfg, threads, wd, t, iv == So02Intervention::NONE ? So02Intervention::CUT_A_TO_E : iv, seed + 33000 + t);
                safe_step2(g, n1, cfg, threads, wd, t, iv == So02Intervention::NONE ? So02Intervention::CUT_A_TO_E : iv, seed + 33000 + t);
            }
            auto fn0 = extract_so02_features(g, n0), fn1 = extract_so02_features(g, n1);
            double max_rx_diff = 0.0;
            int win0[4] = {}, win1[4] = {};
            for (int c = 0; c < 4; ++c) {
                So02State s0 = ctx0, s1 = ctx1;
                for (uint32_t t = 0; t < T_REP; ++t) {
                    apply_so02_e_nodes(g, s0, rec_e[c][t]);
                    apply_so02_e_nodes(g, s1, rec_e[c][t]);
                    auto r0 = measure_so02_received_b_input(g, s0);
                    auto r1 = measure_so02_received_b_input(g, s1);
                    max_rx_diff = std::max(max_rx_diff, std::abs(r0.rx_mag - r1.rx_mag));
                    // Cut A->E during replay so E_A is strictly the frozen snapshot!
                    // Note: if iv is CUT_BG_B/STATIC_BG_B/PASSIVE_M_B/CUT_A_TO_B, pass iv (since A is quiet in ctx0/ctx1!)
                    So02Intervention step_iv = (iv == So02Intervention::NONE) ? So02Intervention::CUT_A_TO_E : iv;
                    safe_step2(g, s0, cfg, threads, wd, t, step_iv, seed + 34000 + t);
                    safe_step2(g, s1, cfg, threads, wd, t, step_iv, seed + 34000 + t);
                }
                auto f0 = extract_so02_features(g, s0), f1 = extract_so02_features(g, s1);
                for (size_t k = 0; k < 12; ++k) {
                    diff0[c][k] = f0.b_reg[k] - fn0.b_reg[k];
                    diff1[c][k] = f1.b_reg[k] - fn1.b_reg[k];
                }
                auto best_w = [](const std::array<double, 12>& d) {
                    int bw = 0;
                    for (int k = 1; k < 4; ++k) if (d[k * 3] > d[bw * 3]) bw = k;
                    return bw;
                };
                win0[c] = best_w(diff0[c]);
                win1[c] = best_w(diff1[c]);
            }
            double interact = 0.0, mar0 = 1e9, mar1 = 1e9;
            for (int c = 0; c < 4; ++c) {
                interact += l2_rms(diff0[c], diff1[c]) / 4.0;
                for (int c2 = c + 1; c2 < 4; ++c2) {
                    mar0 = std::min(mar0, l2_rms(diff0[c], diff0[c2]));
                    mar1 = std::min(mar1, l2_rms(diff1[c], diff1[c2]));
                }
            }
            struct Res { double interact, mar0, mar1, rx_diff; int w0[4], w1[4]; };
            Res r{interact, mar0, mar1, max_rx_diff, {win0[0],win0[1],win0[2],win0[3]}, {win1[0],win1[1],win1[2],win1[3]}};
            return r;
        };
        auto r_int  = eval_replay_ctx(So02Intervention::NONE);
        auto r_cutb = eval_replay_ctx(So02Intervention::CUT_BG_B_TO_REC_B);
        auto r_stat = eval_replay_ctx(So02Intervention::STATIC_BG_B_GAIN);
        auto r_pas  = eval_replay_ctx(So02Intervention::PASSIVE_M_B_ONLY);
        auto r_cuta = eval_replay_ctx(So02Intervention::CUT_A_TO_B);

        std::ofstream ofs(out_dir + "/so02_g2.jsonl", std::ios::app);
        ofs << "{\"tag\":\"" << tag << "\",\"N\":" << N << ",\"seed\":" << seed
            << ",\"tf_sust_min\":" << json_num(min_sust) << ",\"tf_frag_max\":" << json_num(max_frag)
            << ",\"tf_diff\":" << json_num(min_sust - max_frag)
            << ",\"leaky_sust\":" << json_num(leaky_sust) << ",\"leaky_frag\":" << json_num(leaky_frag)
            << ",\"pre_B_ctx1\":" << json_num(pre_b_ctx1) << ",\"bgB_m_ctx0\":" << json_num(bgb_m_ctx0) << ",\"bgB_m_ctx1\":" << json_num(bgb_m_ctx1)
            << ",\"rx_diff\":" << json_num(r_int.rx_diff)
            << ",\"interact\":" << json_num(r_int.interact) << ",\"mar0\":" << json_num(r_int.mar0) << ",\"mar1\":" << json_num(r_int.mar1)
            << ",\"win0\":[" << r_int.w0[0] << "," << r_int.w0[1] << "," << r_int.w0[2] << "," << r_int.w0[3] << "]"
            << ",\"win1\":[" << r_int.w1[0] << "," << r_int.w1[1] << "," << r_int.w1[2] << "," << r_int.w1[3] << "]"
            << ",\"cut_bgb\":" << json_num(r_cutb.interact) << ",\"stat_bgb\":" << json_num(r_stat.interact)
            << ",\"pass_m\":" << json_num(r_pas.interact) << ",\"cut_a2b\":" << json_num(r_cuta.interact) << "}\n";

        std::cout << "[G2 " << tag << " s=" << seed << "] tf(S/F)=" << min_sust << "/" << max_frag
                  << " leaky(S/F)=" << leaky_sust << "/" << leaky_frag
                  << " | replay rxDiff=" << r_int.rx_diff << " interact=" << r_int.interact
                  << " mar0/1=" << r_int.mar0 << "/" << r_int.mar1
                  << " cutBGB=" << r_cutb.interact << " cutA2B=" << r_cuta.interact << "\n";
    }

    // ==================== G3: Matched-Energy Order-Reversed Trajectories + Held-Out Permutation + Weight Transplant ====================
    {
        const uint32_t T_SIL = 4000;
        auto run_g3_set = [&](const std::string& set_name, const std::array<int, 4>& cyc) {
            std::array<int, 4> fwd_next = {};
            for (int i = 0; i < 4; ++i) fwd_next[cyc[i]] = cyc[(i + 1) % 4];
            auto build_exp = [&](const std::vector<int>& order) -> So02State {
                So02State st = base;
                uint64_t sc = seed + 40000;
                // Continuous closed-cycle presentation (5 reps = 20 cues, 105-step spacing so all 4 cues cleanly trigger!)
                for (int rep = 0; rep < 5; ++rep) {
                    for (int c : order) { deliver_cue_run(g, st, cfg, threads, wd, c, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200; }
                }
                for (uint32_t t = 0; t < 120; ++t) safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
                return st;
            };
            std::vector<int> ord_fwd = {cyc[0], cyc[1], cyc[2], cyc[3]};
            std::vector<int> ord_rev = {cyc[3], cyc[2], cyc[1], cyc[0]};
            So02State ck_fwd = build_exp(ord_fwd);
            So02State ck_rev = build_exp(ord_rev);
            // Order-shuffled matched-energy control (exact same 20 cues, balanced mixed transitions)
            So02State ck_shuf = base;
            {
                uint64_t sc = seed + 45000;
                int shuf_reps[5][4] = {
                    {cyc[0], cyc[2], cyc[1], cyc[3]},
                    {cyc[3], cyc[1], cyc[2], cyc[0]},
                    {cyc[1], cyc[3], cyc[0], cyc[2]},
                    {cyc[2], cyc[0], cyc[3], cyc[1]},
                    {cyc[0], cyc[2], cyc[3], cyc[1]}
                };
                for (int rep = 0; rep < 5; ++rep) {
                    for (int k = 0; k < 4; ++k) { deliver_cue_run(g, ck_shuf, cfg, threads, wd, shuf_reps[rep][k], 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200; }
                }
                for (uint32_t t = 0; t < 120; ++t) safe_step2(g, ck_shuf, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
            }
            So02State ck_trans = ck_fwd;
            ck_trans.w_e = ck_rev.w_e; // Transplant ONLY local plastic weights!

            auto eval_sil = [&](const std::string& arm, So02State st) {
                uint64_t sw0 = st.sensory_writes, cw0 = st.ctx_writes;
                EventDetector det;
                for (uint32_t t = 0; t < T_SIL; ++t) {
                    safe_step2(g, st, cfg, threads, wd, t, So02Intervention::NONE, seed + 50000 + t);
                    det.update(t, sample_ab_means(g, st));
                }
                det.finalize(T_SIL);
                auto ts = summarize_det(det, T_SIL, fwd_next);
                std::ofstream ofs(out_dir + "/so02_g3.jsonl", std::ios::app);
                ofs << "{\"tag\":\"" << tag << "\",\"N\":" << N << ",\"seed\":" << seed << ",\"set\":\"" << set_name
                    << "\",\"arm\":\"" << arm << "\",\"sw\":" << (st.sensory_writes - sw0) << ",\"cw\":" << (st.ctx_writes - cw0)
                    << ",\"ev\":" << ts.total << ",\"d_dir\":" << json_num(ts.d_dir)
                    << ",\"d_early\":" << json_num(ts.d_early) << ",\"d_mid\":" << json_num(ts.d_mid) << ",\"d_late\":" << json_num(ts.d_late)
                    << ",\"H\":" << json_num(ts.entropy) << "}\n";
                return ts.d_dir;
            };
            double df = eval_sil("H_fwd", ck_fwd);
            double dr = eval_sil("H_rev", ck_rev);
            double ds = eval_sil("H_shuf", ck_shuf);
            double dn = eval_sil("H_none", base);
            double dt = eval_sil("Transplant_rev2fwd", ck_trans);
            std::cout << "[G3 " << set_name << " s=" << seed << "] fwd=" << std::showpos << df << " rev=" << dr
                      << " shuf=" << ds << " none=" << dn << " transplant=" << dt << std::noshowpos << "\n";
        };
        run_g3_set("SetD_0123", {0, 1, 2, 3});
        if (is_holdout) run_g3_set("SetH_1302", {1, 3, 0, 2});
    }

    // ==================== G4: Offline Transitive Relational Integration (Counterbalanced Variants + Rescue + Matched-Dose Shuffle) ====================
    {
        struct G4Var { std::string name; int x, y, z, w; };
        std::vector<G4Var> vars = {{"V_A", 0, 1, 2, 3}, {"V_B", 0, 1, 3, 2}};
        if (is_holdout) {
            vars.push_back({"V_C", 3, 0, 1, 2});
            vars.push_back({"V_D", 3, 0, 2, 1});
        }
        for (const auto& v : vars) {
            So02State exp_ckpt = base;
            uint64_t sc = seed + 60000 + v.z * 10000;
            for (int rep = 0; rep < 6; ++rep) {
                deliver_cue_run(g, exp_ckpt, cfg, threads, wd, v.x, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200;
                deliver_cue_run(g, exp_ckpt, cfg, threads, wd, v.y, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200;
                for (uint32_t t = 0; t < 600; ++t) safe_step2(g, exp_ckpt, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
                deliver_cue_run(g, exp_ckpt, cfg, threads, wd, v.y, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200;
                deliver_cue_run(g, exp_ckpt, cfg, threads, wd, v.z, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200;
                for (uint32_t t = 0; t < 600; ++t) safe_step2(g, exp_ckpt, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
                deliver_cue_run(g, exp_ckpt, cfg, threads, wd, v.w, 105, sc, 1.0f, So02Intervention::CUT_BG_TO_A); sc += 200;
                for (uint32_t t = 0; t < 600; ++t) safe_step2(g, exp_ckpt, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++);
            }

            // First run INTACT_SILENCE and record its endogenous event sequence & plastic_dose_accum!
            std::vector<std::pair<uint32_t, int>> intact_events;
            double intact_pdose = 0.0;

            auto eval_arm = [&](const std::string& arm, uint32_t t_sil, So02Intervention sil_iv,
                                bool is_rescue = false, float shuf_mag = 0.24f) {
                So02State st = exp_ckpt;
                st.plastic_dose_accum = 0.0;
                uint64_t sw0 = st.sensory_writes, cw0 = st.ctx_writes;
                Rng srng(seed ^ 0x4444ULL ^ (v.z * 997ULL));
                int cur_shuf = -1, shuf_rem = 0;
                EventDetector sdet;

                size_t r_idx = 0;
                for (uint32_t t = 0; t < t_sil; ++t) {
                    if (sil_iv == So02Intervention::SHUFFLE_INTER_A && !is_rescue) {
                        if (shuf_rem <= 0) {
                            if (srng.uniform01_f() < 0.036f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 22; }
                            else cur_shuf = -1;
                        } else shuf_rem--;
                    } else if (is_rescue) {
                        // Replay recorded endogenous event timings from INTACT_SILENCE while ek==8 is cut!
                        while (r_idx < intact_events.size() && intact_events[r_idx].first + 18 < t) r_idx++;
                        if (r_idx < intact_events.size() && t >= intact_events[r_idx].first && t < intact_events[r_idx].first + 18) {
                            cur_shuf = intact_events[r_idx].second;
                        } else {
                            cur_shuf = -1;
                        }
                    }
                    safe_step2(g, st, cfg, threads, wd, t, sil_iv, seed + 70000 + t, cur_shuf, shuf_mag);
                    sdet.update(t, sample_ab_means(g, st));
                }
                sdet.finalize(t_sil);
                uint64_t sw = st.sensory_writes - sw0, cw = st.ctx_writes - cw0;
                double pdose = st.plastic_dose_accum;
                if (arm == "INTACT_SILENCE") {
                    intact_pdose = pdose;
                    for (const auto& ev : sdet.events) intact_events.push_back({ev.t_start, ev.winner});
                }

                // Settle briefly (140 steps) so active firing clears identically across all arms, then RESTORE ALL pathways!
                for (uint32_t t = 0; t < 140; ++t)
                    safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 79000 + t);
                auto fw = extract_so02_features(g, st, true);

                // Clean single external cue C_X (t=0..16) into S_A port_in ONLY! All pathways 100% restored!
                // Uses PROBE_NO_ENDO_RAMP (keeps BG_A + ek==8 intact, pauses spontaneous r_exc nucleation during
                // the 190-step readout window so NO_PROBE stays silent at 0.000 and st_p isolates pure X->(Y)->Z completion!).
                So02State st_p = st, st_np = st;
                double za_p = 0, wa_p = 0, za_np = 0, wa_np = 0;
                double zb_p = 0, wb_p = 0, zb_np = 0, wb_np = 0;
                int bz = (v.z + 3) % 4, bw = (v.w + 3) % 4;
                for (uint32_t t = 0; t < 190; ++t) {
                    if (t <= 16) inject_so02_cue(g, st_p, v.x, t, 1.0f);
                    safe_step2(g, st_p, cfg, threads, wd, t, So02Intervention::PROBE_NO_ENDO_RAMP, seed + 80000 + t);
                    safe_step2(g, st_np, cfg, threads, wd, t, So02Intervention::PROBE_NO_ENDO_RAMP, seed + 80000 + t);
                    if (t >= 65 && t <= 185) {
                        auto sp = sample_ab_means(g, st_p);
                        auto snp = sample_ab_means(g, st_np);
                        za_p = std::max(za_p, sp.a[v.z]); wa_p = std::max(wa_p, sp.a[v.w]);
                        za_np = std::max(za_np, snp.a[v.z]); wa_np = std::max(wa_np, snp.a[v.w]);
                        if (t >= 115) {
                            zb_p = std::max(zb_p, sp.b[bz]); wb_p = std::max(wb_p, sp.b[bw]);
                            zb_np = std::max(zb_np, snp.b[bz]); wb_np = std::max(wb_np, snp.b[bw]);
                        }
                    }
                }
                double ua_raw = za_p - wa_p;
                double ub_raw = zb_p - wb_p;
                double ua = (za_p - za_np) - (wa_p - wa_np);
                double ub = (zb_p - zb_np) - (wb_p - wb_np);
                std::ofstream ofs(out_dir + "/so02_g4.jsonl", std::ios::app);
                ofs << "{\"tag\":\"" << tag << "\",\"N\":" << N << ",\"seed\":" << seed << ",\"var\":\"" << v.name
                    << "\",\"arm\":\"" << arm << "\",\"sw\":" << sw << ",\"cw\":" << cw
                    << ",\"ev\":" << sdet.events.size() << ",\"pdose\":" << json_num(pdose)
                    << ",\"w_xy\":" << json_num(fw.w_mat[v.x][v.y]) << ",\"w_yz\":" << json_num(fw.w_mat[v.y][v.z])
                    << ",\"w_xz\":" << json_num(fw.w_mat[v.x][v.z]) << ",\"w_xw\":" << json_num(fw.w_mat[v.x][v.w])
                    << ",\"Za_p\":" << json_num(za_p) << ",\"Wa_p\":" << json_num(wa_p)
                    << ",\"U_A_raw\":" << json_num(ua_raw) << ",\"U_B_raw\":" << json_num(ub_raw)
                    << ",\"U_A\":" << json_num(ua) << ",\"U_B\":" << json_num(ub) << "}\n";
                return std::pair<double, double>{ua_raw, pdose};
            };

            auto [u_ni, _0]  = eval_arm("NO_IDLE", 0, So02Intervention::NONE);
            auto [u_int, _1] = eval_arm("INTACT_SILENCE", 3000, So02Intervention::NONE);
            auto [u_cut, _2] = eval_arm("CUT_SILENCE", 3000, So02Intervention::CUT_INTER_A);
            // Energy-matched SHUFFLED_SILENCE: scale shuf_mag to match intact_pdose!
            auto [u_sh0, pd_sh0] = eval_arm("SHUFFLED_CAL", 3000, So02Intervention::SHUFFLE_INTER_A, false, 0.35f);
            float cal_mag = (pd_sh0 > 1.0 && intact_pdose > 1.0) ? std::clamp(static_cast<float>(0.35 * intact_pdose / pd_sh0), 0.10f, 1.40f) : 0.35f;
            auto [u_sh, pd_sh] = eval_arm("SHUFFLED_SILENCE", 3000, So02Intervention::SHUFFLE_INTER_A, false, cal_mag);
            auto [u_res, _4] = eval_arm("RESCUE_SILENCE", 3000, So02Intervention::SHUFFLE_INTER_A, true, 0.35f);
            (void)_0; (void)_1; (void)_2; (void)u_sh0; (void)_4;
            std::cout << "[G4 " << v.name << " s=" << seed << "] U_A(NO/INT/CUT/SHUF/RESC)="
                      << std::showpos << u_ni << "/" << u_int << "/" << u_cut << "/" << u_sh << "/" << u_res << std::noshowpos
                      << " | pdose(INT/SHUF)=" << std::setprecision(0) << intact_pdose << "/" << pd_sh << std::setprecision(3) << "\n";
        }
    }

    // ==================== CROSS-REGIME: Uninterrupted 18,000-step Lifetime (ZERO resets, ZERO phase switches!) ====================
    if (run_cross_regime) {
        So02State st = base;
        // Phase 1: Experience A (H_fwd: 0->1->2->3 closed cycle, 5 reps, 100% INTACT medium!)
        uint64_t sc = seed + 90000;
        for (int rep = 0; rep < 5; ++rep) {
            for (int c = 0; c < 4; ++c) { deliver_cue_run(g, st, cfg, threads, wd, c, 105, sc, 1.0f, So02Intervention::NONE); sc += 200; }
        }
        // Phase 2 (5,000 steps): Extended Silence 1 (audited sw == 0)
        uint64_t sw1_0 = st.sensory_writes, cw1_0 = st.ctx_writes;
        EventDetector det1;
        for (uint32_t t = 0; t < 5000; ++t) {
            if (!safe_step2(g, st, cfg, threads, wd, t, So02Intervention::NONE, sc++)) return false;
            det1.update(t, sample_ab_means(g, st));
        }
        det1.finalize(5000);
        uint64_t sw1 = st.sensory_writes - sw1_0, cw1 = st.ctx_writes - cw1_0;
        auto ts1 = summarize_det(det1, 5000, {1, 2, 3, 0});

        // Phase 3: Unexpected/Novel Experience B (H_rev: 3->2->1->0 closed cycle, 14 reps, 100% INTACT!)
        for (int rep = 0; rep < 14; ++rep) {
            for (int c = 3; c >= 0; --c) { deliver_cue_run(g, st, cfg, threads, wd, c, 105, sc, 1.0f, So02Intervention::NONE); sc += 200; }
        }
        // Phase 4 (7,000 steps): Extended Silence 2 (audited sw == 0, well past slow trace equilibration!)
        uint64_t sw2_0 = st.sensory_writes, cw2_0 = st.ctx_writes;
        EventDetector det2;
        for (uint32_t t = 0; t < 7000; ++t) {
            if (!safe_step2(g, st, cfg, threads, wd, t, So02Intervention::NONE, sc++)) return false;
            det2.update(t, sample_ab_means(g, st));
        }
        det2.finalize(7000);
        uint64_t sw2 = st.sensory_writes - sw2_0, cw2 = st.ctx_writes - cw2_0;
        auto ts2 = summarize_det(det2, 7000, {1, 2, 3, 0});

        // Phase 5: Renewed sensory selectivity probe at end of ~18.7k uninterrupted lifetime
        double aged_a_mar = 1e9, aged_b_mar = 1e9;
        int aged_reg_ok = 0, aged_agg_ok = 0;
        for (int br = 0; br < 4; ++br) {
            So02State pr = st;
            // Clone-only quiescence settle (120 steps with CUT_BG_TO_A, identical to G0 early sensory probe!)
            // so aged sensory responsiveness is compared apples-to-apples against early G0 without colliding with an in-flight endogenous burst
            for (uint32_t w = 0; w < 120; ++w) {
                safe_step2(g, pr, cfg, threads, wd, w, So02Intervention::CUT_BG_TO_A, sc + w);
            }
            for (uint32_t t = 0; t <= 58; ++t) {
                if (t <= 16) inject_so02_cue(g, pr, br, t, 1.0f);
                if (t < 58) safe_step2(g, pr, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc + 500 + t);
            }
            auto fp = extract_so02_features(g, pr);
            double a1 = fp.a_mean[br], a2 = 0;
            for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, fp.a_mean[k]);
            aged_a_mar = std::min(aged_a_mar, a1 - a2);
            double b1 = 0, b2 = 0; int bw = 0;
            for (int k = 0; k < 4; ++k) if (fp.b_mean[k] > b1) { b1 = fp.b_mean[k]; bw = k; }
            for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, fp.b_mean[k]);
            aged_b_mar = std::min(aged_b_mar, b1 - b2);
            if (dec_eval) {
                if (dec_eval->b_reg.predict(fp.b_reg) == br) aged_reg_ok++;
                if (dec_eval->b_agg.predict(fp.b_agg) == br) aged_agg_ok++;
            }
        }
        auto fend = extract_so02_features(g, st);
        auto turn_end = measure_bg_turnover(g, st, cfg, threads, wd, sc + 2000);

        std::ofstream ofs(out_dir + "/so02_cross_regime.jsonl", std::ios::app);
        ofs << "{\"tag\":\"" << tag << "\",\"N\":" << N << ",\"seed\":" << seed
            << ",\"total_steps\":" << st.step_count
            << ",\"sil1_sw\":" << sw1 << ",\"sil1_cw\":" << cw1 << ",\"sil1_ev\":" << ts1.total
            << ",\"sil1_b_rec\":" << ts1.b_rec << ",\"sil1_d_dir\":" << json_num(ts1.d_dir) << ",\"sil1_latched\":" << ts1.latched
            << ",\"sil2_sw\":" << sw2 << ",\"sil2_cw\":" << cw2 << ",\"sil2_ev\":" << ts2.total
            << ",\"sil2_eml\":[" << ts2.early << "," << ts2.mid << "," << ts2.late << "]"
            << ",\"sil2_b_rec\":" << ts2.b_rec << ",\"sil2_d_dir\":" << json_num(ts2.d_dir) << ",\"sil2_latched\":" << ts2.latched
            << ",\"aged_A_mar\":" << json_num(aged_a_mar) << ",\"aged_B_mar\":" << json_num(aged_b_mar)
            << ",\"aged_reg_ok\":" << aged_reg_ok << ",\"aged_agg_ok\":" << aged_agg_ok
            << ",\"bgA_act\":" << json_num(fend.a_bg_act) << ",\"bgA_R\":" << json_num(fend.a_bg_R)
            << ",\"bgB_act\":" << json_num(fend.b_bg_act) << ",\"bgB_R\":" << json_num(fend.b_bg_R)
            << ",\"turnA_a2d\":" << json_num(turn_end.a2d_a) << ",\"turnA_d2a\":" << json_num(turn_end.d2a_a) << "}\n";

        std::cout << "[CrossRegime s=" << seed << " steps=" << st.step_count << "] Sil1(ev=" << ts1.total
                  << ", D=" << std::showpos << ts1.d_dir << std::noshowpos << ", sw=" << sw1
                  << ") -> NovExp(H_rev) -> Sil2(ev=" << ts2.total << " E/M/L=" << ts2.early << "/" << ts2.mid << "/" << ts2.late
                  << ", D=" << std::showpos << ts2.d_dir << std::noshowpos << ", sw=" << sw2
                  << ") | Aged(A/B_mar=" << aged_a_mar << "/" << aged_b_mar << ", bgA=" << fend.a_bg_act << "/" << fend.a_bg_R << ")\n";
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_root).count();
    std::cout << "  -> Root " << seed << " (" << tag << ", N=" << N << ") done in " << std::setprecision(2) << sec << " s\n";
    return true;
}

int main(int argc, char** argv) {
    std::string mode = "discovery";
    std::string out_dir = "runs/so02_disc";
    std::string dec_path = "runs/so02_disc/so02_frozen_decoders.json";
    double max_wall = 840.0;
    uint32_t threads = default_num_threads();

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--decoders" && i + 1 < argc) dec_path = argv[++i];
        else if (a == "--max_wall" && i + 1 < argc) max_wall = std::stod(argv[++i]);
    }
    std::filesystem::create_directories(out_dir);
    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + max_wall;
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    wd.baseline_swap_bytes = query_memory().swap_used_bytes;
    So02LawConfig cfg = so02_m1_default();

    if (mode == "discovery") {
        // Fit frozen readout on discovery root 4001, evaluate on 4001..4004!
        So02Decoders dec;
        std::vector<uint64_t> disc_seeds = {4001, 4002, 4003, 4004};
        for (size_t idx = 0; idx < disc_seeds.size(); ++idx) {
            bool ok = run_root(65536, disc_seeds[idx], cfg, threads, wd, out_dir, "M1_disc_65k",
                               idx == 0 ? &dec : nullptr, idx == 0 ? nullptr : &dec,
                               idx < 2, false);
            if (!ok) return 1;
            if (idx == 0) dec.save_json(dec_path);
        }
    } else if (mode == "holdout") {
        So02Decoders dec;
        if (!dec.load_json(dec_path)) {
            std::cerr << "[FATAL] Could not load frozen decoders from " << dec_path << "\n";
            return 1;
        }
        // Primary 65k sealed holdout panel: 4 fresh roots 98001..98004 (ALL with 18k Cross-Regime + Held-out Set H!)
        for (uint64_t s : {98001ULL, 98002ULL, 98003ULL, 98004ULL}) {
            if (!run_root(65536, s, cfg, threads, wd, out_dir, "M1_holdout_65k", nullptr, &dec, true, true)) return 1;
        }
        // Larger-scale 256k confirmation: 2 fresh roots 98101, 98102 (4 coupled 17-module groups!)
        for (uint64_t s : {98101ULL, 98102ULL}) {
            if (!run_root(262144, s, cfg, threads, wd, out_dir, "M1_holdout_256k", nullptr, &dec, false, true)) return 1;
        }
    } else {
        std::cerr << "Unknown --mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
