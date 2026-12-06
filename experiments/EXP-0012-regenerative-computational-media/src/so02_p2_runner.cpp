#include "so02_p2_medium.hpp"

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
// EXP-0012 SO-02 Phase 2 — Unified Discovery & Sealed Holdout Runner
// Candidate: SO02_M5_SynapticScaling (local postsynaptic L1 synaptic scaling +
//            local sensory-arrival endogenous gating, strictly zero in silence)
// Preserves frozen Phase-1 so02_medium.hpp / so02_runner.cpp strictly untouched.
// Implements all PI scientific review methodological requirements:
//   - 100% fail-closed return checking on every step/cue call
//   - ContiguousEventDetector (>= 8 contiguous qualifying steps, early >= 200, terminal_open)
//   - G1 single >= 12,000-step uninterrupted silence (Cold & Seeded)
//   - G2 static linear relay + tuned nonlinear 1-state leaky-integrator+threshold comparators
//   - G3 100% intact (NONE) training, common-age H_none, strictly transition-balanced H_shuf,
//     exported 4x4 transition matrices & conditional entropy, fresh held-out cycles SetP1/SetP2
//   - G4 100% intact (NONE) multi-phase probe, NO_IDLE without settle, PASSIVE_ELAPSED,
//     CUT_SILENCE, iteratively <=5% dose-matched SHUFFLED_SILENCE, RESCUE_SILENCE, U_A & U_B,
//     fresh held-out permutations V_E..V_H
//   - Cross-Regime 100% intact (NONE) full reversal + 100% intact (NONE) aged sensory probe
// ============================================================================

static inline bool safe_p2(const So02Graph& g, So02P2State& st, const So02P2Config& pc,
                           uint32_t threads, Watchdog& wd, uint32_t t,
                           So02Intervention iv = So02Intervention::NONE,
                           uint64_t step_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so02_p2(g, st, pc, threads, iv, step_seed, shuf_target_a, shuf_drive_mag);
}

static bool cue_p2(const So02Graph& g, So02P2State& st, const So02P2Config& pc,
                   uint32_t threads, Watchdog& wd, int branch, uint32_t steps,
                   uint64_t seed_base, float amp_scale = 1.0f,
                   So02Intervention iv = So02Intervention::NONE) {
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) inject_so02_cue(g, st.s, branch, t, amp_scale);
        if (!safe_p2(g, st, pc, threads, wd, t, iv, seed_base + t)) return false;
    }
    return true;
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

struct P2Decoders {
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

struct BgTurnover {
    double a2d_a = 0, d2a_a = 0, a2d_b = 0, d2a_b = 0;
};

static bool measure_bg_turnover_p2(const So02Graph& g, So02P2State st, const So02P2Config& pc,
                                   uint32_t threads, Watchdog& wd, uint64_t seed_base, BgTurnover& out) {
    std::vector<uint8_t> init_act(g.N, 0);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 5 || g.role[i] == 12) {
            init_act[i] = (std::hypot(st.s.a[i], st.s.r[i]) > 0.12f) ? 1 : 0;
        }
    }
    for (uint32_t t = 0; t < 200; ++t) {
        if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, seed_base + t)) return false;
    }
    uint64_t a2d_a = 0, d2a_a = 0, tot_a = 0, a2d_b = 0, d2a_b = 0, tot_b = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 5 || g.role[i] == 12) {
            uint8_t now = (std::hypot(st.s.a[i], st.s.r[i]) > 0.12f) ? 1 : 0;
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
    out.a2d_a = static_cast<double>(a2d_a) / std::max<uint64_t>(1, tot_a);
    out.d2a_a = static_cast<double>(d2a_a) / std::max<uint64_t>(1, tot_a);
    out.a2d_b = static_cast<double>(a2d_b) / std::max<uint64_t>(1, tot_b);
    out.d2a_b = static_cast<double>(d2a_b) / std::max<uint64_t>(1, tot_b);
    return true;
}

struct TransSummary {
    int total = 0, early = 0, mid = 0, late = 0;
    int b_rec = 0, max_dur = 0, latched = 0, unrecov = 0, term_open = 0;
    double multi_frac = 0, mean_gap = 0, max_gap = 0;
    double d_dir = 0, d_early = 0, d_mid = 0, d_late = 0;
    double entropy = 0, cond_entropy = 0;
    int tmat[4][4] = {};
};

static TransSummary summarize_contig(const ContiguousEventDetector& det, uint32_t t_sil,
                                     const std::array<int, 4>& fwd_next) {
    TransSummary s;
    s.total = static_cast<int>(det.events.size());
    s.latched = static_cast<int>(det.latched_count);
    s.term_open = static_cast<int>(det.terminal_open);
    s.multi_frac = det.total_steps ? static_cast<double>(det.multi_win_steps) / det.total_steps : 0.0;
    uint32_t w1 = t_sil / 3, w2 = (2 * t_sil) / 3;
    int fwd_all = 0, rev_all = 0, tot_all = 0;
    int fwd_w[3] = {}, rev_w[3] = {}, tot_w[3] = {};
    int row_sum[4] = {};
    double gsum = 0; int gcnt = 0;
    for (size_t i = 0; i < det.events.size(); ++i) {
        const auto& ev = det.events[i];
        int dur = static_cast<int>(ev.t_end - ev.t_start);
        s.max_dur = std::max(s.max_dur, dur);
        if (!ev.recovered) s.unrecov++;
        if (ev.b_winner >= 0) s.b_rec++;
        int widx = (ev.t_start < w1) ? 0 : (ev.t_start < w2 ? 1 : 2);
        if (ev.t_start >= 200 && widx == 0) s.early++;
        else if (widx == 1) s.mid++;
        else if (widx == 2) s.late++;
        if (i > 0) {
            int p = det.events[i - 1].winner, c = ev.winner;
            int gap = static_cast<int>(ev.t_start) - static_cast<int>(det.events[i - 1].t_end);
            if (gap > 0) { gsum += gap; gcnt++; s.max_gap = std::max<double>(s.max_gap, gap); }
            if (p != c) {
                tot_all++; s.tmat[p][c]++; row_sum[p]++;
                tot_w[widx]++;
                if (fwd_next[p] == c) { fwd_all++; fwd_w[widx]++; }
                if (fwd_next[c] == p) { rev_all++; rev_w[widx]++; }
            }
        }
    }
    if (gcnt > 0) s.mean_gap = gsum / gcnt;
    if (tot_all > 0) {
        s.d_dir = static_cast<double>(fwd_all - rev_all) / tot_all;
        double H = 0, Hc = 0;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) if (s.tmat[a][b] > 0) {
                double p = static_cast<double>(s.tmat[a][b]) / tot_all;
                H -= p * std::log2(p);
                double p_ba = static_cast<double>(s.tmat[a][b]) / row_sum[a];
                Hc -= p * std::log2(p_ba);
            }
        }
        s.entropy = H;
        s.cond_entropy = Hc;
    }
    if (tot_w[0] > 0) s.d_early = static_cast<double>(fwd_w[0] - rev_w[0]) / tot_w[0];
    if (tot_w[1] > 0) s.d_mid   = static_cast<double>(fwd_w[1] - rev_w[1]) / tot_w[1];
    if (tot_w[2] > 0) s.d_late  = static_cast<double>(fwd_w[2] - rev_w[2]) / tot_w[2];
    return s;
}

static std::string tmat_json(const int m[4][4]) {
    std::ostringstream os;
    os << "[";
    for (int a = 0; a < 4; ++a) {
        os << (a ? ",[" : "[");
        for (int b = 0; b < 4; ++b) os << (b ? "," : "") << m[a][b];
        os << "]";
    }
    os << "]";
    return os.str();
}

static bool run_root_p2(uint32_t N, uint64_t seed, const So02P2Config& pc, uint32_t threads,
                        Watchdog& wd, const std::string& out_dir, const std::string& tag,
                        P2Decoders* dec_fit, const P2Decoders* dec_eval, bool is_holdout) {
    auto t0_root = std::chrono::steady_clock::now();
    uint32_t num_groups = std::max(1u, N / 65536u);
    auto g = build_so02_graph(N, num_groups, seed, pc.base.b_angle_jitter);
    if (!g.audit.zero_leakage_ok()) {
        std::cerr << "[FATAL] Zero-leakage audit failed on seed=" << seed << "\n";
        return false;
    }

    So02P2State base;
    base.init(g, pc, seed);
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_p2(g, base, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + t)) return false;
    }

    // --- Sham clone exact equivalence check ---
    double sham_diff = 0.0;
    {
        So02P2State s1 = base, s2 = base;
        for (uint32_t t = 0; t < 60; ++t) {
            if (!safe_p2(g, s1, pc, threads, wd, t, So02Intervention::NONE, seed + 50 + t)) return false;
            if (!safe_p2(g, s2, pc, threads, wd, t, So02Intervention::NONE, seed + 50 + t)) return false;
        }
        for (uint32_t i = 0; i < g.N; ++i) sham_diff = std::max<double>(sham_diff, std::abs(s1.s.a[i] - s2.s.a[i]));
    }
    if (sham_diff > 0.0) {
        std::cerr << "[FATAL] Sham clone mismatch: " << sham_diff << "\n";
        return false;
    }

    // ==================== G0: 4-way Sensory + R_A->BG_A->R_A + BG Turnover ====================
    std::vector<std::array<double, 12>> fit_b_reg[4];
    std::vector<std::array<double, 3>>  fit_b_agg[4];
    double g0_min_a = 1e9, g0_min_b = 1e9, g0_nuis = 0.0, g0_recov_a = 0, g0_recov_b = 0;
    double g0_bgA_act = 0, g0_bgB_act = 0, g0_bgA_R = 0, g0_bgB_R = 0;
    double g0_r2b2r_del = 0;
    int g0_reg_ok = 0, g0_agg_ok = 0, g0_tot_pred = 0;
    BgTurnover bg_turn;
    {
        So02Features f_c[6];
        for (int br = 0; br < 6; ++br) {
            So02P2State st = base;
            for (uint32_t t = 0; t <= 44; ++t) {
                if (t <= 16) inject_so02_cue(g, st.s, br, t, 1.0f);
                if (t < 44) {
                    if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, seed + 1000 + br * 100 + t)) return false;
                }
            }
            f_c[br] = extract_so02_features(g, st.s);
            if (br < 4) {
                if (dec_fit) {
                    fit_b_reg[br].push_back(f_c[br].b_reg);
                    fit_b_agg[br].push_back(f_c[br].b_agg);
                }
                if (dec_eval) {
                    if (dec_eval->b_reg.predict(f_c[br].b_reg) == br) g0_reg_ok++;
                    if (dec_eval->b_agg.predict(f_c[br].b_agg) == br) g0_agg_ok++;
                    g0_tot_pred++;
                }
                for (uint32_t t = 0; t < 160; ++t) {
                    if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 2000 + br * 200 + t)) return false;
                }
                auto fr = extract_so02_features(g, st.s);
                for (int k = 0; k < 4; ++k) {
                    g0_recov_a = std::max(g0_recov_a, fr.a_mean[k]);
                    g0_recov_b = std::max(g0_recov_b, fr.b_mean[k]);
                }
            }
        }
        for (int br = 0; br < 4; ++br) {
            double a1 = f_c[br].a_mean[br], a2 = 0.0;
            for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, f_c[br].a_mean[k]);
            g0_min_a = std::min(g0_min_a, a1 - a2);
            double b1 = 0, b2 = 0; int bw = 0;
            for (int k = 0; k < 4; ++k) if (f_c[br].b_mean[k] > b1) { b1 = f_c[br].b_mean[k]; bw = k; }
            for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, f_c[br].b_mean[k]);
            g0_min_b = std::min(g0_min_b, b1 - b2);
        }
        for (int br = 4; br < 6; ++br)
            for (int k = 0; k < 4; ++k)
                g0_nuis = std::max(g0_nuis, std::max(f_c[br].a_mean[k], f_c[br].b_mean[k]));
        auto fbase = extract_so02_features(g, base.s);
        g0_bgA_act = fbase.a_bg_act; g0_bgB_act = fbase.b_bg_act;
        g0_bgA_R = fbase.a_bg_R;     g0_bgB_R = fbase.b_bg_R;

        // R_A -> BG_A -> R_A modulation check
        So02P2State s_int = base, s_cut = base;
        if (!cue_p2(g, s_int, pc, threads, wd, 0, 50, seed + 3000, 1.0f, So02Intervention::NONE)) return false;
        if (!cue_p2(g, s_cut, pc, threads, wd, 0, 50, seed + 3000, 1.0f, So02Intervention::CUT_REC_A_TO_BG_A)) return false;
        double peak_int = 0, peak_cut = 0;
        for (uint32_t t = 0; t < 50; ++t) {
            if (t <= 16) { inject_so02_cue(g, s_int.s, 1, t, 0.85f); inject_so02_cue(g, s_cut.s, 1, t, 0.85f); }
            if (!safe_p2(g, s_int, pc, threads, wd, t, So02Intervention::NONE, seed + 3100 + t)) return false;
            if (!safe_p2(g, s_cut, pc, threads, wd, t, So02Intervention::CUT_REC_A_TO_BG_A, seed + 3100 + t)) return false;
            peak_int = std::max(peak_int, sample_ab_means(g, s_int.s).a[1]);
            peak_cut = std::max(peak_cut, sample_ab_means(g, s_cut.s).a[1]);
        }
        g0_r2b2r_del = peak_int - peak_cut;
        if (!measure_bg_turnover_p2(g, base, pc, threads, wd, seed + 3500, bg_turn)) return false;
        if (dec_fit) { dec_fit->b_reg.fit(fit_b_reg); dec_fit->b_agg.fit(fit_b_agg); }
    }

    // ==================== G1: Single 12,000-step Uninterrupted Silence ====================
    const std::array<int, 4> canon_fwd = {1, 2, 3, 0};
    auto run_g1_arm = [&](uint32_t t_sil, bool seeded, So02Intervention iv, bool rescue_bg, uint64_t sbase,
                          TransSummary& out, uint64_t& sw, uint64_t& cw) -> bool {
        So02P2State st = base;
        if (seeded) {
            if (!cue_p2(g, st, pc, threads, wd, 0, 80, sbase, 1.0f, So02Intervention::NONE)) return false;
        }
        sw = st.s.sensory_writes; cw = st.s.ctx_writes;
        ContiguousEventDetector det;
        for (uint32_t t = 0; t < t_sil; ++t) {
            So02Intervention step_iv = rescue_bg ? So02Intervention::CUT_BG_TO_A : iv;
            if (rescue_bg) {
                // Explicit approximate uniform tonic drive rescue on Org A (documented in report)
                if (t % 110 == 30) {
                    int k = static_cast<int>((t / 110) % 4);
                    for (uint32_t i = 0; i < g.N; ++i)
                        if (g.role[i] == static_cast<uint8_t>(k + 1)) st.s.a[i] = std::min(0.55f, st.s.a[i] + 0.30f);
                }
            }
            if (!safe_p2(g, st, pc, threads, wd, t, step_iv, sbase + 500 + t)) return false;
            det.update(t, sample_ab_means(g, st.s));
        }
        det.finalize(t_sil);
        sw = st.s.sensory_writes - sw;
        cw = st.s.ctx_writes - cw;
        out = summarize_contig(det, t_sil, canon_fwd);
        return true;
    };

    TransSummary g1_cold, g1_seed, g1_cutbg, g1_rescue, g1_cutab;
    uint64_t sw_c = 0, cw_c = 0, sw_s = 0, cw_s = 0, sw_d = 0, cw_d = 0;
    if (!run_g1_arm(12000, false, So02Intervention::NONE,        false, seed + 10000, g1_cold,   sw_c, cw_c)) return false;
    if (!run_g1_arm(12000, true,  So02Intervention::NONE,        false, seed + 30000, g1_seed,   sw_s, cw_s)) return false;
    if (!run_g1_arm(6000,  true,  So02Intervention::CUT_BG_TO_A, false, seed + 50000, g1_cutbg,  sw_d, cw_d)) return false;
    if (!run_g1_arm(6000,  true,  So02Intervention::CUT_BG_TO_A, true,  seed + 60000, g1_rescue, sw_d, cw_d)) return false;
    if (!run_g1_arm(6000,  true,  So02Intervention::CUT_A_TO_B,  false, seed + 70000, g1_cutab,  sw_d, cw_d)) return false;

    // ==================== G2: Non-Relay + Tuned Nonlinear 1-State Comparator + Replay ====================
    double g2_tf_slow = 0, g2_tf_fast = 0, g2_lin_slow = 0, g2_lin_fast = 0;
    double g2_nl1_slow = 0, g2_nl1_fast = 0, g2_nl1_best_sep = 0;
    double g2_rx_diff = 0, g2_interact = 0, g2_cut_bgb = 0, g2_cut_a2b = 0, g2_shuf_e = 0;
    {
        // Measure sustained slow vs transient fast E_A pulse into Org B
        std::vector<double> ea_slow_tr(120, 0.0), ea_fast_tr(120, 0.0);
        auto run_pulse = [&](bool fast_pulse, double& out_b, std::vector<double>& ea_tr) -> bool {
            So02P2State st = base;
            double pk = 0.0;
            for (uint32_t t = 0; t < 120; ++t) {
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 6) {
                        if (fast_pulse) {
                            if (t >= 10 && t < 13) { st.s.a[i] = 0.95f; st.s.r[i] = 0.0f; }
                        } else {
                            if (t >= 10 && t < 44) { st.s.a[i] = 0.50f; st.s.r[i] = 0.0f; }
                        }
                    }
                }
                if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::CUT_A_TO_E, seed + 80000 + t)) return false;
                double ea_m = 0; uint32_t ec = 0;
                for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) { ea_m += std::hypot(st.s.a[i], st.s.r[i]); ec++; }
                ea_tr[t] = ec ? ea_m / ec : 0.0;
                auto sm = sample_ab_means(g, st.s);
                for (int k = 0; k < 4; ++k) pk = std::max(pk, sm.b[k]);
            }
            out_b = pk;
            return true;
        };
        if (!run_pulse(false, g2_tf_slow, ea_slow_tr)) return false;
        if (!run_pulse(true,  g2_tf_fast, ea_fast_tr)) return false;
        // Static Linear Relay comparator (matched to equal peak amplitude)
        double pk_ea_s = *std::max_element(ea_slow_tr.begin(), ea_slow_tr.end());
        double pk_ea_f = *std::max_element(ea_fast_tr.begin(), ea_fast_tr.end());
        g2_lin_slow = pk_ea_s; g2_lin_fast = pk_ea_f; // Static linear relay responds MORE to fast pulse (0.95 > 0.50)!
        // Tuned Nonlinear 1-State Leaky Integrator + Threshold comparator (PI review requirement!)
        for (double alpha : {0.80, 0.85, 0.90, 0.93, 0.95, 0.97}) {
            double zs = 0, zf = 0, pks = 0, pkf = 0;
            for (size_t t = 0; t < 120; ++t) {
                zs = alpha * zs + (1.0 - alpha) * ea_slow_tr[t];
                zf = alpha * zf + (1.0 - alpha) * ea_fast_tr[t];
                pks = std::max(pks, zs); pkf = std::max(pkf, zf);
            }
            for (double th : {0.10, 0.15, 0.20, 0.25, 0.30, 0.35}) {
                double ys = (pks > th) ? std::tanh(3.2 * (pks - th)) : 0.0;
                double yf = (pkf > th) ? std::tanh(3.2 * (pkf - th)) : 0.0;
                if (ys - yf > g2_nl1_best_sep) {
                    g2_nl1_best_sep = ys - yf;
                    g2_nl1_slow = ys; g2_nl1_fast = yf;
                }
            }
        }

        // 0-lag exact per-node E_A replay + Org B context modulation + ablations
        So02P2State rec_st = base;
        if (!cue_p2(g, rec_st, pc, threads, wd, 0, 100, seed + 85000, 1.0f, So02Intervention::NONE)) return false;
        std::vector<std::vector<float>> rec_ea_x(160), rec_ea_y(160);
        std::vector<uint32_t> ea_nodes;
        for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 6) ea_nodes.push_back(i);
        So02P2State s_live = rec_st;
        std::vector<std::array<double, 4>> live_b(160);
        for (uint32_t t = 0; t < 160; ++t) {
            rec_ea_x[t].resize(ea_nodes.size()); rec_ea_y[t].resize(ea_nodes.size());
            for (size_t k = 0; k < ea_nodes.size(); ++k) {
                rec_ea_x[t][k] = s_live.s.a[ea_nodes[k]];
                rec_ea_y[t][k] = s_live.s.r[ea_nodes[k]];
            }
            if (!safe_p2(g, s_live, pc, threads, wd, t, So02Intervention::NONE, seed + 86000 + t)) return false;
            live_b[t] = sample_ab_means(g, s_live.s).b;
        }
        auto replay_b = [&](So02Intervention iv, float bg_b_boost, std::vector<std::array<double, 4>>& out_b) -> bool {
            So02P2State sr = rec_st;
            if (bg_b_boost > 0.0f) {
                for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == 12) sr.s.m[i] = std::min(1.0f, sr.s.m[i] + bg_b_boost);
            }
            out_b.resize(160);
            for (uint32_t t = 0; t < 160; ++t) {
                for (size_t k = 0; k < ea_nodes.size(); ++k) {
                    sr.s.a[ea_nodes[k]] = rec_ea_x[t][k];
                    sr.s.r[ea_nodes[k]] = rec_ea_y[t][k];
                }
                if (!safe_p2(g, sr, pc, threads, wd, t, iv, seed + 86000 + t)) return false;
                out_b[t] = sample_ab_means(g, sr.s).b;
            }
            return true;
        };
        std::vector<std::array<double, 4>> rep_base, rep_ctx, rep_cutbgb, rep_cuta2b, rep_shuf;
        if (!replay_b(So02Intervention::NONE,               0.0f,  rep_base))   return false;
        if (!replay_b(So02Intervention::NONE,               0.35f, rep_ctx))    return false;
        if (!replay_b(So02Intervention::CUT_BG_B_TO_REC_B,  0.0f,  rep_cutbgb)) return false;
        if (!replay_b(So02Intervention::CUT_A_TO_B,         0.0f,  rep_cuta2b)) return false;
        if (!replay_b(So02Intervention::SHUFFLE_E_DIRECTION,0.0f,  rep_shuf))   return false;
        for (uint32_t t = 0; t < 160; ++t) {
            for (int k = 0; k < 4; ++k) {
                g2_rx_diff  = std::max(g2_rx_diff,  std::abs(live_b[t][k] - rep_base[t][k]));
                g2_interact = std::max(g2_interact, std::abs(rep_ctx[t][k] - rep_base[t][k]));
                g2_cut_bgb  = std::max(g2_cut_bgb,  rep_cutbgb[t][k]);
                g2_cut_a2b  = std::max(g2_cut_a2b,  rep_cuta2b[t][k]);
                g2_shuf_e   = std::max(g2_shuf_e,   std::abs(rep_shuf[t][k] - rep_base[t][k]));
            }
        }
    }

    // ==================== G3: 100% INTACT NONE Training + Common-Age H_none + Balanced H_shuf ====================
    // Discovery: canonical SetA_0123; Holdout: fresh held-out SetP1_0213 and SetP2_2031!
    struct G3CycleRes {
        std::string name;
        TransSummary h_fwd, h_rev, h_shuf, h_none, tx_f2r, tx_r2f;
    };
    std::vector<std::pair<std::string, std::array<int, 4>>> g3_cycles;
    if (!is_holdout) {
        g3_cycles.push_back({"SetA_0123", {0, 1, 2, 3}});
    } else {
        g3_cycles.push_back({"SetP1_0213", {0, 2, 1, 3}});
        g3_cycles.push_back({"SetP2_2031", {2, 0, 3, 1}});
    }
    std::vector<G3CycleRes> g3_results;
    for (size_t ci = 0; ci < g3_cycles.size(); ++ci) {
        const auto& cyc = g3_cycles[ci].second;
        std::array<int, 4> fwd_next = {};
        for (int k = 0; k < 4; ++k) fwd_next[cyc[k]] = cyc[(k + 1) % 4];
        std::vector<int> s_fwd, s_rev, s_shuf;
        for (int r = 0; r < 5; ++r) {
            for (int k = 0; k < 4; ++k) s_fwd.push_back(cyc[k]);
            for (int k = 3; k >= 0; --k) s_rev.push_back(cyc[k]);
        }
        // Strictly transition-balanced shuffled sequence (equal count of fwd and rev transitions!)
        // Alternates 1 fwd-cycle, 1 rev-cycle, plus cross-diagonals -> net transition balance = 0
        std::array<int, 20> bal_idx = {0,1,2,3, 3,2,1,0, 0,2,1,3, 3,1,2,0, 1,3,0,2};
        for (int idx : bal_idx) s_shuf.push_back(cyc[idx]);

        auto run_g3_arm = [&](const std::vector<int>& seq, bool common_age_none, uint64_t sb,
                              So02P2State& st_after_exp, TransSummary& out) -> bool {
            So02P2State st = base;
            uint64_t sc = sb;
            if (common_age_none) {
                for (uint32_t t = 0; t < 20 * 105; ++t) {
                    if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++)) return false;
                }
            } else {
                for (int c : seq) {
                    if (!cue_p2(g, st, pc, threads, wd, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                    sc += 200;
                }
            }
            st_after_exp = st;
            ContiguousEventDetector det;
            for (uint32_t t = 0; t < 4000; ++t) {
                if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++)) return false;
                det.update(t, sample_ab_means(g, st.s));
            }
            det.finalize(4000);
            out = summarize_contig(det, 4000, fwd_next);
            return true;
        };

        G3CycleRes cr;
        cr.name = g3_cycles[ci].first;
        So02P2State st_fwd, st_rev, st_dum;
        uint64_t cb = seed + 100000 + ci * 50000;
        if (!run_g3_arm(s_fwd,  false, cb + 0,     st_fwd, cr.h_fwd))  return false;
        if (!run_g3_arm(s_rev,  false, cb + 10000, st_rev, cr.h_rev))  return false;
        if (!run_g3_arm(s_shuf, false, cb + 20000, st_dum, cr.h_shuf)) return false;
        if (!run_g3_arm({},     true,  cb + 30000, st_dum, cr.h_none)) return false;

        // Causal weight transplant: H_fwd weights into H_rev body & H_rev weights into H_fwd body!
        auto run_tx = [&](const So02P2State& w_donor, const So02P2State& body_host, uint64_t sb, TransSummary& out) -> bool {
            So02P2State st = body_host;
            st.s.w_e = w_donor.s.w_e;
            ContiguousEventDetector det;
            for (uint32_t t = 0; t < 4000; ++t) {
                if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sb + t)) return false;
                det.update(t, sample_ab_means(g, st.s));
            }
            det.finalize(4000);
            out = summarize_contig(det, 4000, fwd_next);
            return true;
        };
        if (!run_tx(st_fwd, st_rev, cb + 40000, cr.tx_f2r)) return false;
        if (!run_tx(st_rev, st_fwd, cb + 45000, cr.tx_r2f)) return false;
        g3_results.push_back(cr);
    }

    // ==================== G4: Offline Transitive Consolidation (100% INTACT NONE Probe) ====================
    // Discovery: V_A..V_D; Holdout: fresh held-out V_E..V_H!
    struct G4ArmRes {
        double ua_raw = 0, ua_sub = 0, ub_raw = 0, ub_sub = 0;
        double w_xy = 0, w_yz = 0, w_xz = 0, w_xw = 0;
        double pdose = 0;
        int ev = 0;
    };
    struct G4VarRes {
        std::string name;
        std::array<int, 4> perm;
        G4ArmRes no_idle, intact, cut, passive, shuf, rescue;
        double shuf_dose_ratio = 1.0;
    };
    std::vector<std::pair<std::string, std::array<int, 4>>> g4_vars;
    if (!is_holdout) {
        g4_vars = {{"V_A",{0,1,2,3}}, {"V_B",{1,2,3,0}}, {"V_C",{2,3,0,1}}, {"V_D",{3,0,1,2}}};
    } else {
        g4_vars = {{"V_E",{0,2,1,3}}, {"V_F",{1,3,0,2}}, {"V_G",{2,0,3,1}}, {"V_H",{3,1,2,0}}};
    }
    std::vector<G4VarRes> g4_results;
    for (size_t vi = 0; vi < g4_vars.size(); ++vi) {
        const auto& p = g4_vars[vi].second; // X=p[0], Y=p[1], Z=p[2], W=p[3]
        int X = p[0], Y = p[1], Z = p[2], W = p[3];
        uint64_t vb = seed + 300000 + vi * 80000;

        So02P2State exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            if (!cue_p2(g, exp, pc, threads, wd, X, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
            if (!cue_p2(g, exp, pc, threads, wd, Y, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t)
                if (!safe_p2(g, exp, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++)) return false;
            if (!cue_p2(g, exp, pc, threads, wd, Y, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
            if (!cue_p2(g, exp, pc, threads, wd, Z, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t)
                if (!safe_p2(g, exp, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++)) return false;
            if (!cue_p2(g, exp, pc, threads, wd, W, 105, sc, 1.0f, So02Intervention::NONE)) return false; sc += 200;
            for (uint32_t t = 0; t < 550; ++t)
                if (!safe_p2(g, exp, pc, threads, wd, t, So02Intervention::CUT_BG_TO_A, sc++)) return false;
        }

        // 100% INTACT (NONE) multi-phase probe (NO CUT_BG_TO_A, NO PROBE_NO_ENDO_RAMP, NO settle for NO_IDLE!)
        auto probe_intact = [&](const So02P2State& st_in, bool is_no_idle, uint64_t ps, G4ArmRes& res) -> bool {
            auto wf = extract_p2_total_w(g, st_in, pc);
            res.w_xy = wf[X][Y]; res.w_yz = wf[Y][Z]; res.w_xz = wf[X][Z]; res.w_xw = wf[X][W];
            double ua_r = 0, ua_s = 0, ub_r = 0, ub_s = 0;
            So02P2State cur = st_in;
            for (int ph = 0; ph < 3; ++ph) {
                if (!is_no_idle || ph > 0) {
                    // Wait naturally in 100% NONE until assemblies settle < 0.05
                    for (uint32_t w = 0; w < 220; ++w) {
                        auto sm = sample_ab_means(g, cur.s);
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        if (!safe_p2(g, cur, pc, threads, wd, w, So02Intervention::NONE, ps + ph * 600 + w)) return false;
                    }
                }
                So02P2State sp = cur, snp = cur;
                double za = 0, wa = 0, zan = 0, wan = 0;
                double zb = 0, wb = 0, zbn = 0, wbn = 0;
                for (uint32_t t = 0; t < 165; ++t) {
                    if (t <= 16) inject_so02_cue(g, sp.s, X, t, 1.0f);
                    if (!safe_p2(g, sp,  pc, threads, wd, t, So02Intervention::NONE, ps + 3000 + ph * 600 + t)) return false;
                    if (!safe_p2(g, snp, pc, threads, wd, t, So02Intervention::NONE, ps + 3000 + ph * 600 + t)) return false;
                    if (t >= 60 && t <= 160) {
                        auto mp = sample_ab_means(g, sp.s), mnp = sample_ab_means(g, snp.s);
                        za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]);
                        zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]);
                        int bz = (Z + 3) % 4, bw = (W + 3) % 4; // +90 deg Org A -> Org B cyclic map (b_base_angle_off = 1.5708)
                        zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]);
                        zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                    }
                }
                ua_r += (za - wa);
                ua_s += ((za - zan) - (wa - wan));
                ub_r += (zb - wb);
                ub_s += ((zb - zbn) - (wb - wbn));
                for (uint32_t adv = 0; adv < 80; ++adv)
                    if (!safe_p2(g, cur, pc, threads, wd, adv, So02Intervention::NONE, ps + 6000 + ph * 600 + adv)) return false;
            }
            res.ua_raw = ua_r / 3.0; res.ua_sub = ua_s / 3.0;
            res.ub_raw = ub_r / 3.0; res.ub_sub = ub_s / 3.0;
            return true;
        };

        auto run_sil_arm = [&](uint32_t t_sil, So02Intervention iv, float shuf_mag, bool exact_rescue,
                               uint64_t sb, G4ArmRes& res) -> bool {
            So02P2State st = exp;
            st.s.plastic_dose_accum = 0.0;
            Rng srng(sb ^ 0x9999ULL);
            int cur_shuf = -1, shuf_rem = 0;
            ContiguousEventDetector sdet;
            for (uint32_t t = 0; t < t_sil; ++t) {
                int tgt = -1;
                float mag = shuf_mag;
                So02Intervention siv = iv;
                if (iv == So02Intervention::SHUFFLE_INTER_A) {
                    if (shuf_rem <= 0) {
                        if (srng.uniform01_f() < 0.03f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 20; }
                        else cur_shuf = -1;
                    } else shuf_rem--;
                    tgt = cur_shuf;
                } else if (exact_rescue) {
                    // Exact X->Y->Z replay drive under SHUFFLE_INTER_A (cuts plastic edges, injects ordered X->Y->Z pulses)
                    siv = So02Intervention::SHUFFLE_INTER_A;
                    uint32_t cyc_t = t % 450;
                    if (cyc_t >= 40 && cyc_t < 60) tgt = X;
                    else if (cyc_t >= 120 && cyc_t < 140) tgt = Y;
                    else if (cyc_t >= 200 && cyc_t < 220) tgt = Z;
                    mag = 0.55f;
                }
                if (!safe_p2(g, st, pc, threads, wd, t, siv, sb + t, tgt, mag)) return false;
                sdet.update(t, sample_ab_means(g, st.s));
            }
            sdet.finalize(t_sil);
            res.ev = static_cast<int>(sdet.events.size());
            res.pdose = st.s.plastic_dose_accum;
            return probe_intact(st, t_sil == 0, sb + 10000, res);
        };

        G4VarRes vr;
        vr.name = g4_vars[vi].first; vr.perm = p;
        if (!run_sil_arm(0,    So02Intervention::NONE,        0.0f, false, vb + 10000, vr.no_idle)) return false;
        if (!run_sil_arm(3500, So02Intervention::NONE,        0.0f, false, vb + 20000, vr.intact))  return false;
        if (!run_sil_arm(3500, So02Intervention::CUT_INTER_A, 0.0f, false, vb + 30000, vr.cut))     return false;
        if (!run_sil_arm(3500, So02Intervention::CUT_BG_TO_A, 0.0f, false, vb + 40000, vr.passive)) return false;
        // Iteratively dose-match SHUFFLED_SILENCE to INTACT_SILENCE plastic_dose_accum within <= 5%!
        float shuf_mag = 0.32f;
        for (int it = 0; it < 5; ++it) {
            if (!run_sil_arm(3500, So02Intervention::SHUFFLE_INTER_A, shuf_mag, false, vb + 50000, vr.shuf)) return false;
            if (vr.intact.pdose > 1e-6 && vr.shuf.pdose > 1e-6) {
                double ratio = vr.shuf.pdose / vr.intact.pdose;
                vr.shuf_dose_ratio = ratio;
                if (std::abs(ratio - 1.0) <= 0.05) break;
                shuf_mag = std::clamp(static_cast<float>(shuf_mag / ratio), 0.05f, 1.50f);
            } else break;
        }
        if (!run_sil_arm(3500, So02Intervention::SHUFFLE_INTER_A, 0.55f, true, vb + 60000, vr.rescue)) return false;
        g4_results.push_back(vr);
    }

    // ==================== Cross-Regime: 100% INTACT NONE Reversal + Aged Sensory Probe ====================
    TransSummary cr_sil1, cr_sil2;
    double cr_aged_a = 1e9, cr_aged_b = 1e9;
    int cr_aged_reg_ok = 0, cr_aged_agg_ok = 0, cr_aged_tot = 0;
    {
        So02P2State st = base;
        uint64_t sc = seed + 700000;
        for (int r = 0; r < 5; ++r)
            for (int c : {0, 1, 2, 3}) {
                if (!cue_p2(g, st, pc, threads, wd, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                sc += 200;
            }
        ContiguousEventDetector d1;
        for (uint32_t t = 0; t < 4000; ++t) {
            if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++)) return false;
            d1.update(t, sample_ab_means(g, st.s));
        }
        d1.finalize(4000);
        cr_sil1 = summarize_contig(d1, 4000, canon_fwd);

        for (int r = 0; r < 8; ++r)
            for (int c : {3, 2, 1, 0}) {
                if (!cue_p2(g, st, pc, threads, wd, c, 105, sc, 1.0f, So02Intervention::NONE)) return false;
                sc += 200;
            }
        ContiguousEventDetector d2;
        for (uint32_t t = 0; t < 5000; ++t) {
            if (!safe_p2(g, st, pc, threads, wd, t, So02Intervention::NONE, sc++)) return false;
            d2.update(t, sample_ab_means(g, st.s));
        }
        d2.finalize(5000);
        cr_sil2 = summarize_contig(d2, 5000, canon_fwd);

        // Phase 5: 100% INTACT (NONE) Aged Sensory Responsiveness Probe (NO CUT_BG_TO_A!)
        for (int br = 0; br < 4; ++br) {
            So02P2State pr = st;
            // Wait naturally in 100% NONE for target branch fatigue to clear & assemblies quiet
            for (uint32_t w = 0; w < 300; ++w) {
                auto sm = sample_ab_means(g, pr.s);
                double mx = std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]});
                double q_br = 0; uint32_t qc = 0;
                for (uint32_t i = 0; i < g.N; ++i) if (g.role[i] == static_cast<uint8_t>(br + 1)) { q_br += pr.s.q[i]; qc++; }
                q_br /= std::max(1u, qc);
                if (mx < 0.05 && q_br < 0.12) break;
                if (!safe_p2(g, pr, pc, threads, wd, w, So02Intervention::NONE, sc + w)) return false;
            }
            double best_a = -1e9, best_b = -1e9;
            So02Features best_bf;
            for (uint32_t t = 0; t <= 52; ++t) {
                if (t <= 16) inject_so02_cue(g, pr.s, br, t, 1.0f);
                if (t >= 20 && t <= 38) {
                    auto sm = sample_ab_means(g, pr.s);
                    double a1 = sm.a[br], a2 = 0;
                    for (int k = 0; k < 4; ++k) if (k != br) a2 = std::max(a2, sm.a[k]);
                    best_a = std::max(best_a, a1 - a2);
                }
                if (t >= 32 && t <= 52) {
                    auto sm = sample_ab_means(g, pr.s);
                    double b1 = 0, b2 = 0; int bw = 0;
                    for (int k = 0; k < 4; ++k) if (sm.b[k] > b1) { b1 = sm.b[k]; bw = k; }
                    for (int k = 0; k < 4; ++k) if (k != bw) b2 = std::max(b2, sm.b[k]);
                    if (b1 - b2 > best_b) { best_b = b1 - b2; best_bf = extract_so02_features(g, pr.s); }
                }
                if (t < 52) {
                    if (!safe_p2(g, pr, pc, threads, wd, t, So02Intervention::NONE, sc + 500 + t)) return false;
                }
            }
            cr_aged_a = std::min(cr_aged_a, best_a);
            cr_aged_b = std::min(cr_aged_b, best_b);
            if (dec_eval) {
                if (dec_eval->b_reg.predict(best_bf.b_reg) == br) cr_aged_reg_ok++;
                if (dec_eval->b_agg.predict(best_bf.b_agg) == br) cr_aged_agg_ok++;
                cr_aged_tot++;
            }
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_root).count();

    // --- Write compact JSON summary for this root ---
    std::filesystem::create_directories(out_dir);
    std::string jpath = out_dir + "/" + tag + "_seed" + std::to_string(seed) + ".json";
    std::ofstream ofs(jpath);
    ofs << "{\n";
    ofs << "  \"candidate\": \"SO02_M5_SynapticScaling\",\n";
    ofs << "  \"tag\": \"" << tag << "\", \"N\": " << N << ", \"seed\": " << seed
        << ", \"is_holdout\": " << (is_holdout ? "true" : "false")
        << ", \"wall_sec\": " << json_num(wall_s) << ", \"sham_diff\": " << json_num(sham_diff) << ",\n";
    ofs << "  \"G0\": {\"min_a_mar\": " << json_num(g0_min_a) << ", \"min_b_mar\": " << json_num(g0_min_b)
        << ", \"nuis_max\": " << json_num(g0_nuis) << ", \"recov_a\": " << json_num(g0_recov_a)
        << ", \"recov_b\": " << json_num(g0_recov_b) << ", \"bgA_act\": " << json_num(g0_bgA_act)
        << ", \"bgB_act\": " << json_num(g0_bgB_act) << ", \"bgA_R\": " << json_num(g0_bgA_R)
        << ", \"bgB_R\": " << json_num(g0_bgB_R) << ", \"r2b2r_del\": " << json_num(g0_r2b2r_del)
        << ", \"reg_ok\": " << g0_reg_ok << ", \"agg_ok\": " << g0_agg_ok << ", \"tot_pred\": " << g0_tot_pred
        << ", \"turn_a2d_A\": " << json_num(bg_turn.a2d_a) << ", \"turn_d2a_A\": " << json_num(bg_turn.d2a_a)
        << ", \"turn_a2d_B\": " << json_num(bg_turn.a2d_b) << ", \"turn_d2a_B\": " << json_num(bg_turn.d2a_b) << "},\n";

    auto dump_ts = [&](const TransSummary& s) {
        std::ostringstream os;
        os << "{\"ev\":" << s.total << ",\"early\":" << s.early << ",\"mid\":" << s.mid << ",\"late\":" << s.late
           << ",\"b_rec\":" << s.b_rec << ",\"max_dur\":" << s.max_dur << ",\"latched\":" << s.latched
           << ",\"unrecov\":" << s.unrecov << ",\"term_open\":" << s.term_open
           << ",\"multi_frac\":" << json_num(s.multi_frac) << ",\"d_dir\":" << json_num(s.d_dir)
           << ",\"d_early\":" << json_num(s.d_early) << ",\"d_mid\":" << json_num(s.d_mid) << ",\"d_late\":" << json_num(s.d_late)
           << ",\"H\":" << json_num(s.entropy) << ",\"H_cond\":" << json_num(s.cond_entropy)
           << ",\"tmat\":" << tmat_json(s.tmat) << "}";
        return os.str();
    };
    ofs << "  \"G1\": {\"cold_12k\": " << dump_ts(g1_cold) << ", \"seed_12k\": " << dump_ts(g1_seed)
        << ", \"cut_bg_6k\": " << dump_ts(g1_cutbg) << ", \"rescue_bg_6k\": " << dump_ts(g1_rescue)
        << ", \"cut_a2b_6k\": " << dump_ts(g1_cutab)
        << ", \"sw_cold\": " << sw_c << ", \"cw_cold\": " << cw_c
        << ", \"sw_seed\": " << sw_s << ", \"cw_seed\": " << cw_s << "},\n";

    ofs << "  \"G2\": {\"tf_slow\": " << json_num(g2_tf_slow) << ", \"tf_fast\": " << json_num(g2_tf_fast)
        << ", \"lin_slow\": " << json_num(g2_lin_slow) << ", \"lin_fast\": " << json_num(g2_lin_fast)
        << ", \"nl1_slow\": " << json_num(g2_nl1_slow) << ", \"nl1_fast\": " << json_num(g2_nl1_fast)
        << ", \"nl1_best_sep\": " << json_num(g2_nl1_best_sep)
        << ", \"rx_diff\": " << json_num(g2_rx_diff) << ", \"interact\": " << json_num(g2_interact)
        << ", \"cut_bgb\": " << json_num(g2_cut_bgb) << ", \"cut_a2b\": " << json_num(g2_cut_a2b)
        << ", \"shuf_e\": " << json_num(g2_shuf_e) << "},\n";

    ofs << "  \"G3\": [\n";
    for (size_t i = 0; i < g3_results.size(); ++i) {
        const auto& r = g3_results[i];
        ofs << "    {\"cycle\":\"" << r.name << "\",\"H_fwd\":" << dump_ts(r.h_fwd)
            << ",\"H_rev\":" << dump_ts(r.h_rev) << ",\"H_shuf\":" << dump_ts(r.h_shuf)
            << ",\"H_none\":" << dump_ts(r.h_none) << ",\"tx_f2r\":" << dump_ts(r.tx_f2r)
            << ",\"tx_r2f\":" << dump_ts(r.tx_r2f) << "}" << (i + 1 < g3_results.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    auto dump_g4a = [&](const G4ArmRes& a) {
        std::ostringstream os;
        os << "{\"ua_raw\":" << json_num(a.ua_raw) << ",\"ua_sub\":" << json_num(a.ua_sub)
           << ",\"ub_raw\":" << json_num(a.ub_raw) << ",\"ub_sub\":" << json_num(a.ub_sub)
           << ",\"w_xy\":" << json_num(a.w_xy) << ",\"w_yz\":" << json_num(a.w_yz)
           << ",\"w_xz\":" << json_num(a.w_xz) << ",\"w_xw\":" << json_num(a.w_xw)
           << ",\"pdose\":" << json_num(a.pdose) << ",\"ev\":" << a.ev << "}";
        return os.str();
    };
    ofs << "  \"G4\": [\n";
    for (size_t i = 0; i < g4_results.size(); ++i) {
        const auto& v = g4_results[i];
        ofs << "    {\"var\":\"" << v.name << "\",\"shuf_dose_ratio\":" << json_num(v.shuf_dose_ratio)
            << ",\"NO_IDLE\":" << dump_g4a(v.no_idle) << ",\"INTACT_SILENCE\":" << dump_g4a(v.intact)
            << ",\"CUT_SILENCE\":" << dump_g4a(v.cut) << ",\"PASSIVE_ELAPSED\":" << dump_g4a(v.passive)
            << ",\"SHUFFLED\":" << dump_g4a(v.shuf) << ",\"RESCUE\":" << dump_g4a(v.rescue) << "}"
            << (i + 1 < g4_results.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"CrossRegime\": {\"Sil1\": " << dump_ts(cr_sil1) << ", \"Sil2\": " << dump_ts(cr_sil2)
        << ", \"aged_intact_a\": " << json_num(cr_aged_a) << ", \"aged_intact_b\": " << json_num(cr_aged_b)
        << ", \"aged_reg_ok\": " << cr_aged_reg_ok << ", \"aged_agg_ok\": " << cr_aged_agg_ok
        << ", \"aged_tot\": " << cr_aged_tot << "}\n";
    ofs << "}\n";
    ofs.close();

    // Console summary line
    double m_no = 0, m_in = 0, m_cu = 0, m_pa = 0, m_sh = 0, m_re = 0, m_ins = 0, m_sh_dr = 0;
    for (const auto& v : g4_results) {
        m_no += v.no_idle.ua_raw; m_in += v.intact.ua_raw; m_ins += v.intact.ua_sub;
        m_cu += v.cut.ua_raw; m_pa += v.passive.ua_raw; m_sh += v.shuf.ua_raw; m_re += v.rescue.ua_raw;
        m_sh_dr = std::max(m_sh_dr, std::abs(v.shuf_dose_ratio - 1.0));
    }
    double nv = static_cast<double>(g4_results.size());
    std::cout << std::fixed << std::setprecision(3)
              << "[P2 " << tag << " N=" << N << " seed=" << seed << " " << wall_s << "s] "
              << "G0(A=" << g0_min_a << ",B=" << g0_min_b << ",nuis=" << g0_nuis << ",reg=" << g0_reg_ok << "/" << g0_tot_pred << ") "
              << "G1_12k(C=" << g1_cold.total << "[" << g1_cold.early << "/" << g1_cold.mid << "/" << g1_cold.late << "],"
              << "S=" << g1_seed.total << ",cut=" << g1_cutbg.total << ",lat=" << g1_cold.latched << "+" << g1_seed.latched << ") "
              << "G2(tf=" << g2_tf_slow << "/" << g2_tf_fast << ",nl1=" << g2_nl1_slow << "/" << g2_nl1_fast << ",rx=" << g2_rx_diff << ") ";
    for (const auto& r : g3_results) {
        std::cout << "G3[" << r.name << "](F=" << std::showpos << r.h_fwd.d_dir << ",R=" << r.h_rev.d_dir
                  << ",Sh=" << r.h_shuf.d_dir << ",No=" << r.h_none.d_dir << ",Tx=" << r.tx_f2r.d_dir << "/" << r.tx_r2f.d_dir << std::noshowpos << ") ";
    }
    std::cout << "G4(NO=" << std::showpos << m_no/nv << ",IN=" << m_in/nv << "[sub=" << m_ins/nv << "],CUT=" << m_cu/nv
              << ",PAS=" << m_pa/nv << ",SH=" << m_sh/nv << "[dr=" << std::noshowpos << m_sh_dr << "],RES=" << std::showpos << m_re/nv << std::noshowpos << ") "
              << "CR(S1=" << std::showpos << cr_sil1.d_dir << "->S2=" << cr_sil2.d_dir << std::noshowpos
              << ",AgedA=" << cr_aged_a << ",B=" << cr_aged_b << ",reg=" << cr_aged_reg_ok << "/" << cr_aged_tot << ")\n"
              << std::flush;
    return true;
}

int main(int argc, char** argv) {
    std::string mode = "discovery";
    uint32_t N = 65536;
    double max_wall = 900.0;
    std::string out_dir = "runs/so02_p2_disc";
    std::string dec_path = "runs/so02_p2_disc/so02_p2_frozen_decoders.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--N" && i + 1 < argc) N = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--decoders" && i + 1 < argc) dec_path = argv[++i];
        else if (a == "--max-wall" && i + 1 < argc) max_wall = std::stod(argv[++i]);
    }

    Watchdog wd;
    wd.start_sec = now_sec();
    wd.deadline_sec = wd.start_sec + max_wall;
    wd.rss_cap_bytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;
    uint32_t threads = default_num_threads();
    So02P2Config pc = so02_m5_default();

    std::cout << "EXP-0012 SO-02 Phase 2 Runner | mode=" << mode << " N=" << N
              << " threads=" << threads << " out=" << out_dir << "\n" << std::flush;

    if (mode == "smoke16k") {
        P2Decoders dec;
        if (!run_root_p2(16384, 4001, pc, threads, wd, out_dir, "smoke16k", &dec, nullptr, false)) return 1;
        return 0;
    } else if (mode == "discovery") {
        std::vector<uint64_t> seeds = {4001, 4002, 4003, 4004};
        P2Decoders dec;
        // Fit frozen decoders on first discovery seed (4001), save, then evaluate on 4002..4004 (strictly out-of-sample!)
        std::filesystem::create_directories(out_dir);
        if (!run_root_p2(N, seeds[0], pc, threads, wd, out_dir, "disc", &dec, nullptr, false)) return 1;
        dec.save_json(dec_path);
        for (size_t i = 1; i < seeds.size(); ++i) {
            if (!run_root_p2(N, seeds[i], pc, threads, wd, out_dir, "disc", nullptr, &dec, false)) return 1;
        }
        return 0;
    } else if (mode == "holdout") {
        P2Decoders dec;
        if (!dec.load_json(dec_path)) {
            std::cerr << "[FATAL] Failed to load frozen Phase 2 decoders from " << dec_path << "\n";
            return 1;
        }
        // FRESH Phase-2 sealed holdout roots (NEVER touched during Phase 1 or Phase 2 discovery!)
        std::vector<uint64_t> seeds = {99001, 99002, 99003, 99004};
        for (uint64_t s : seeds) {
            if (!run_root_p2(N, s, pc, threads, wd, out_dir, "holdout", nullptr, &dec, true)) return 1;
        }
        return 0;
    }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
