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

using namespace exp0012;

// ============================================================================
// EXP-0012 SO-02 — Fast Discovery & Competing-Mechanism Screening Harness
// Evaluates Baseline 0 (no endo), M1 (PlasticRecurrentBG), M2 (NonPlasticRebound),
// and M3 (CrossOrgReciprocal) on G0, G1, G2, G3, and G4!
// ============================================================================

inline bool safe_step2(const So02Graph& g, So02State& st, const So02LawConfig& c,
                       uint32_t threads, Watchdog& wd, uint32_t t,
                       So02Intervention iv = So02Intervention::NONE,
                       uint64_t step_seed = 0, int shuf_target_a = -1) {
    if ((t % 32 == 0) && !wd.check()) return false;
    return step_so02(g, st, c, threads, iv, step_seed, shuf_target_a);
}

// Helper: deliver a single external cue (branch 0..3) and run total `steps` (with cue in t=0..16)
static bool deliver_cue(const So02Graph& g, So02State& st, const So02LawConfig& c,
                        uint32_t threads, Watchdog& wd, int branch, uint32_t steps,
                        uint64_t seed_base, float amp_scale = 1.0f,
                        So02Intervention iv = So02Intervention::NONE, double* ext_dose = nullptr) {
    double d = 0.0;
    for (uint32_t t = 0; t < steps; ++t) {
        if (t <= 16) d += inject_so02_cue(g, st, branch, t, amp_scale);
        if (!safe_step2(g, st, c, threads, wd, t, iv, seed_base + t)) return false;
    }
    if (ext_dose) *ext_dose = d;
    return true;
}

// Compute directional transition stats for an event sequence
struct TransStats {
    int total_events = 0;
    int early = 0, mid = 0, late = 0;
    int b_recruited = 0;
    int max_dur = 0;
    double mean_gap = 0.0;
    double multi_win_frac = 0.0;
    int fwd_trans = 0, rev_trans = 0, total_trans = 0;
    double d_dir = 0.0;
    double trans_entropy = 0.0;
};

static TransStats analyze_events(const EventDetector& det, uint32_t t_sil,
                                 const std::array<int, 4>& fwd_next) {
    TransStats ts;
    ts.total_events = static_cast<int>(det.events.size());
    ts.multi_win_frac = det.total_steps ? static_cast<double>(det.multi_win_steps) / det.total_steps : 0.0;
    uint32_t w1 = t_sil / 3, w2 = (2 * t_sil) / 3;
    int trans_mat[4][4] = {};
    double gap_sum = 0.0;
    int gap_cnt = 0;
    for (size_t i = 0; i < det.events.size(); ++i) {
        const auto& ev = det.events[i];
        int dur = static_cast<int>(ev.t_end - ev.t_start);
        if (dur > ts.max_dur) ts.max_dur = dur;
        if (ev.t_start >= 150 && ev.t_start < w1) ts.early++;
        else if (ev.t_start >= w1 && ev.t_start < w2) ts.mid++;
        else if (ev.t_start >= w2) ts.late++;
        if (ev.b_winner >= 0) ts.b_recruited++;
        if (i > 0) {
            int prev = det.events[i - 1].winner;
            int cur = ev.winner;
            int gap = static_cast<int>(ev.t_start) - static_cast<int>(det.events[i - 1].t_end);
            if (gap > 0) { gap_sum += gap; gap_cnt++; }
            if (prev != cur) {
                ts.total_trans++;
                trans_mat[prev][cur]++;
                if (fwd_next[prev] == cur) ts.fwd_trans++;
                if (fwd_next[cur] == prev) ts.rev_trans++;
            }
        }
    }
    if (gap_cnt > 0) ts.mean_gap = gap_sum / gap_cnt;
    if (ts.total_trans > 0) {
        ts.d_dir = static_cast<double>(ts.fwd_trans - ts.rev_trans) / ts.total_trans;
        double H = 0.0;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                if (trans_mat[a][b] > 0) {
                    double p = static_cast<double>(trans_mat[a][b]) / ts.total_trans;
                    H -= p * std::log2(p);
                }
            }
        }
        ts.trans_entropy = H;
    }
    return ts;
}

static void run_family_screen(const std::string& name, So02LawConfig cfg,
                              uint32_t N, uint64_t seed, uint32_t threads, Watchdog& wd) {
    std::cout << "\n==================== " << name << " (N=" << N << ", seed=" << seed << ") ====================\n";
    auto g = build_so02_graph(N, std::max(1u, N / 65536u), seed, cfg.b_angle_jitter);
    if (!g.audit.zero_leakage_ok()) {
        std::cerr << "FATAL: zero_leakage_ok failed!\n";
        return;
    }

    So02State base;
    base.init(g, cfg, seed);
    // Warmup BG for 400 steps with plasticity frozen and endo off? No, uniform law!
    // Just run 400 steps of warm-up (zero sensory input) with FREEZE_PLASTICITY=false (no firing anyway or cold).
    // Actually run 400 steps with CUT_BG_TO_A ONLY during initial BG equilibration so base starts warm & quiet!
    for (uint32_t t = 0; t < 400; ++t) {
        if (!safe_step2(g, base, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + t)) return;
    }
    auto fb = extract_so02_features(g, base);
    std::cout << "Warmup BG: bgA=(" << std::fixed << std::setprecision(3) << fb.a_bg_act << ", R=" << fb.a_bg_R
              << ") bgB=(" << fb.b_bg_act << ", R=" << fb.b_bg_R << ")\n";

    // --- 1. G0: 4-way Sensory Selectivity & Matched Dose ---
    double doses[4] = {};
    double a_peaks[4][4] = {}, b_peaks[4][4] = {};
    double nuis_peak_a = 0, nuis_peak_b = 0;
    for (int br = 0; br < 6; ++br) {
        So02State st = base;
        double ed = 0;
        for (uint32_t t = 0; t <= 75; ++t) {
            if (t <= 16) ed += inject_so02_cue(g, st, br, t, 1.0f);
            if (!safe_step2(g, st, cfg, threads, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 1000 + t)) return;
            if (t == 58) {
                auto s = sample_ab_means(g, st);
                if (br < 4) {
                    doses[br] = ed;
                    for (int k = 0; k < 4; ++k) { a_peaks[br][k] = s.a[k]; b_peaks[br][k] = s.b[k]; }
                } else {
                    for (int k = 0; k < 4; ++k) {
                        nuis_peak_a = std::max(nuis_peak_a, s.a[k]);
                        nuis_peak_b = std::max(nuis_peak_b, s.b[k]);
                    }
                }
            }
        }
    }
    double min_a_mar = 1e9, min_b_mar = 1e9;
    std::cout << "G0 4-way sensory (t=58): ";
    for (int c = 0; c < 4; ++c) {
        double a_win = a_peaks[c][c], a_2nd = 0;
        for (int k = 0; k < 4; ++k) if (k != c) a_2nd = std::max(a_2nd, a_peaks[c][k]);
        double b_best = 0, b_2nd = 0; int bw = -1;
        for (int k = 0; k < 4; ++k) if (b_peaks[c][k] > b_best) { b_best = b_peaks[c][k]; bw = k; }
        for (int k = 0; k < 4; ++k) if (k != bw) b_2nd = std::max(b_2nd, b_peaks[c][k]);
        min_a_mar = std::min(min_a_mar, a_win - std::max(a_2nd, nuis_peak_a));
        min_b_mar = std::min(min_b_mar, b_best - std::max(b_2nd, nuis_peak_b));
        std::cout << "C" << c << "(A=" << a_win << ",B" << bw << "=" << b_best << ") ";
    }
    std::cout << "| min_A_mar=" << min_a_mar << " min_B_mar=" << min_b_mar << " nuis(A/B)=" << nuis_peak_a << "/" << nuis_peak_b << "\n";

    // --- 2. G2 Non-Relay Temporal Transformation (Sustained vs Fragmented matched delivered dose!) ---
    {
        // Sustained: 30 continuous steps at (1,0) mag=0.60 -> dose = 18.0
        // Fragmented: 3 bursts of 10 steps at (1,0) mag=0.60 separated by 10-step gaps -> exact same dose = 18.0!
        auto run_tf = [&](bool sustained) -> std::pair<double, double> {
            So02State st = base;
            double peak_b = 0.0, rx_dose = 0.0;
            uint32_t T = 90;
            for (uint32_t t = 0; t < T; ++t) {
                bool on = sustained ? (t >= 5 && t < 35)
                                    : ((t >= 5 && t < 15) || (t >= 25 && t < 35) || (t >= 45 && t < 55));
                float val = on ? 0.60f : 0.0f;
                for (uint32_t i = 0; i < g.N; ++i) {
                    if (g.role[i] == 6) { st.a[i] = val; st.r[i] = 0.0f; st.m[i] = on ? 0.50f : 0.0f; }
                }
                auto rx = measure_so02_received_b_input(g, st);
                rx_dose += rx.rx_mag;
                if (!safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_A_TO_E, seed + 2000 + t)) break;
                auto s = sample_ab_means(g, st);
                for (int k = 0; k < 4; ++k) peak_b = std::max(peak_b, s.b[k]);
            }
            return {peak_b, rx_dose};
        };
        auto [s_pk, s_ds] = run_tf(true);
        auto [f_pk, f_ds] = run_tf(false);
        std::cout << "G2 Transform (Sust vs Frag): sust_B=" << s_pk << " (dose=" << s_ds << ") vs frag_B=" << f_pk
                  << " (dose=" << f_ds << ") | diff=" << (s_pk - f_pk) << " (static relay diff=0.000)\n";
    }

    // --- 3. G1 Cold-Start vs Seeded + G3 Order-Reversed Trajectories ---
    auto run_g1_g3 = [&](const std::string& label, const std::vector<int>& exp_seq,
                         So02Intervention sil_iv, uint32_t t_sil,
                         const std::array<int, 4>& fwd_next, So02State* out_exp_ckpt = nullptr) -> TransStats {
        So02State st = base;
        // Experience phase: consecutive cues separated by 65 steps (within e_fast/e_slow window!)
        // separated by 350-step ITI between repetitions
        for (size_t idx = 0; idx < exp_seq.size(); ++idx) {
            int br = exp_seq[idx];
            if (br < 0) {
                // ITI rest
                for (uint32_t t = 0; t < 300; ++t)
                    safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 3000 + idx * 500 + t);
            } else {
                deliver_cue(g, st, cfg, threads, wd, br, 105, seed + 3000 + idx * 500, 1.0f, So02Intervention::CUT_BG_TO_A);
            }
        }
        // Let fast activity recover for 120 steps before silence begins
        for (uint32_t t = 0; t < 120; ++t)
            safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 9000 + t);
        if (out_exp_ckpt) *out_exp_ckpt = st;

        uint64_t sw_before = st.sensory_writes;
        EventDetector det;
        for (uint32_t t = 0; t < t_sil; ++t) {
            if (!safe_step2(g, st, cfg, threads, wd, t, sil_iv, seed + 100000 + t)) break;
            det.update(t, sample_ab_means(g, st));
        }
        uint64_t sw_during = st.sensory_writes - sw_before;
        auto ts = analyze_events(det, t_sil, fwd_next);
        auto fend = extract_so02_features(g, st, true);
        std::cout << "  " << std::setw(18) << label << ": ev=" << ts.total_events
                  << " (E/M/L=" << ts.early << "/" << ts.mid << "/" << ts.late << ")"
                  << " B_rec=" << ts.b_recruited << "/" << ts.total_events
                  << " maxDur=" << ts.max_dur << " multi=" << ts.multi_win_frac
                  << " D_dir=" << std::showpos << ts.d_dir << std::noshowpos
                  << " H=" << ts.trans_entropy << " bgA=" << fend.a_bg_act << "/" << fend.a_bg_R
                  << " sw=" << sw_during << "\n";
        return ts;
    };

    const std::array<int, 4> fwd_map = {1, 2, 3, 0};
    std::vector<int> seq_none = {};
    std::vector<int> seq_fwd = {0, 1, 2, 3, -1, 0, 1, 2, 3, -1, 0, 1, 2, 3, -1, 0, 1, 2, 3};
    std::vector<int> seq_rev = {3, 2, 1, 0, -1, 3, 2, 1, 0, -1, 3, 2, 1, 0, -1, 3, 2, 1, 0};
    std::vector<int> seq_shuf = {0, 2, 1, 3, -1, 3, 1, 2, 0, -1, 1, 3, 0, 2, -1, 2, 0, 3, 1};

    std::cout << "G1 & G3 (T_sil=3000):\n";
    run_g1_g3("Cold_NoExp", seq_none, So02Intervention::NONE, 3000, fwd_map);
    So02State ckpt_fwd, ckpt_rev;
    run_g1_g3("Seeded_H_fwd", seq_fwd, So02Intervention::NONE, 3000, fwd_map, &ckpt_fwd);
    run_g1_g3("Seeded_CUT_BG", seq_fwd, So02Intervention::CUT_BG_TO_A, 3000, fwd_map);
    run_g1_g3("Seeded_H_rev", seq_rev, So02Intervention::NONE, 3000, fwd_map, &ckpt_rev);
    run_g1_g3("Seeded_H_shuf", seq_shuf, So02Intervention::NONE, 3000, fwd_map);

    // G3 Weight Transplant (put H_rev weights into H_fwd active/BG state!)
    {
        So02State st = ckpt_fwd;
        st.w_e = ckpt_rev.w_e;
        EventDetector det;
        for (uint32_t t = 0; t < 3000; ++t) {
            safe_step2(g, st, cfg, threads, wd, t, So02Intervention::NONE, seed + 100000 + t);
            det.update(t, sample_ab_means(g, st));
        }
        auto ts = analyze_events(det, 3000, fwd_map);
        std::cout << "  " << std::setw(18) << "Transplant(rev->fwd)" << ": ev=" << ts.total_events
                  << " D_dir=" << std::showpos << ts.d_dir << std::noshowpos << "\n";
    }

    // --- 4. G4 Offline Transitive Relational Integration: (0->1), (1->2), iso 3 ---
    {
        So02State exp_ckpt = base;
        // 3 brief repetitions of separated pairs: (0->1), ITI=550, (1->2), ITI=550, (3), ITI=550
        uint64_t s_cur = seed + 500000;
        for (int rep = 0; rep < 3; ++rep) {
            deliver_cue(g, exp_ckpt, cfg, threads, wd, 0, 105, s_cur, 1.0f, So02Intervention::CUT_BG_TO_A); s_cur += 200;
            deliver_cue(g, exp_ckpt, cfg, threads, wd, 1, 105, s_cur, 1.0f, So02Intervention::CUT_BG_TO_A); s_cur += 200;
            for (uint32_t t = 0; t < 550; ++t) safe_step2(g, exp_ckpt, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, s_cur++);
            deliver_cue(g, exp_ckpt, cfg, threads, wd, 1, 105, s_cur, 1.0f, So02Intervention::CUT_BG_TO_A); s_cur += 200;
            deliver_cue(g, exp_ckpt, cfg, threads, wd, 2, 105, s_cur, 1.0f, So02Intervention::CUT_BG_TO_A); s_cur += 200;
            for (uint32_t t = 0; t < 550; ++t) safe_step2(g, exp_ckpt, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, s_cur++);
            deliver_cue(g, exp_ckpt, cfg, threads, wd, 3, 105, s_cur, 1.0f, So02Intervention::CUT_BG_TO_A); s_cur += 200;
            for (uint32_t t = 0; t < 550; ++t) safe_step2(g, exp_ckpt, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, s_cur++);
        }
        auto f_pre = extract_so02_features(g, exp_ckpt, true);
        std::cout << "G4 Post-Exp weights: w(0->1)=" << f_pre.w_mat[0][1] << " w(1->2)=" << f_pre.w_mat[1][2]
                  << " w(0->2)=" << f_pre.w_mat[0][2] << " w(0->3)=" << f_pre.w_mat[0][3] << "\n";

        auto eval_g4_arm = [&](const std::string& arm_name, uint32_t t_sil, So02Intervention sil_iv) {
            So02State st = exp_ckpt;
            st.plastic_dose_accum = 0.0;
            Rng srng(seed ^ 0x4444ULL);
            int cur_shuf = -1;
            int shuf_rem = 0;
            EventDetector sdet;
            for (uint32_t t = 0; t < t_sil; ++t) {
                if (sil_iv == So02Intervention::SHUFFLE_INTER_A) {
                    if (shuf_rem <= 0) {
                        if (srng.uniform01_f() < 0.015f) { cur_shuf = static_cast<int>(srng.randint(4)); shuf_rem = 15; }
                        else cur_shuf = -1;
                    } else { shuf_rem--; }
                }
                safe_step2(g, st, cfg, threads, wd, t, sil_iv, seed + 700000 + t, cur_shuf);
                sdet.update(t, sample_ab_means(g, st));
            }
            double pdose = st.plastic_dose_accum;
            // Brief 140-step quiet settle (all pathways intact except BG_A_TO_A paused for clean quiescent probe readiness across ALL arms identically!)
            // Wait: to avoid ANY artificial pause, let's check both immediate probe AND quiet-settled probe!
            for (uint32_t t = 0; t < 140; ++t) {
                safe_step2(g, st, cfg, threads, wd, t, So02Intervention::CUT_BG_TO_A, seed + 790000 + t);
            }
            auto fw = extract_so02_features(g, st, true);
            So02State st_p = st, st_np = st;
            double peak_z_p = 0, peak_w_p = 0, peak_z_np = 0, peak_w_np = 0;
            // Restored probe: C0 at t=0..16, followed by balanced ambiguous Z(2)/W(3) 3-pulse cue at t=95..111 (t_rel=0,7,16)
            // into S_A port_in ONLY! All pathways 100% intact!
            for (uint32_t t = 0; t < 200; ++t) {
                if (t <= 16) inject_so02_cue(g, st_p, 0, t, 1.0f);
                if (t >= 95 && t <= 111) {
                    uint32_t tr = t - 95;
                    // Balanced ambiguous 3-pulse cue (gaps 9 and 16 simultaneously into S_A port_in!)
                    if (tr == 0 || tr == 7 || tr == 16) {
                        for (uint32_t idx : g.port_in) {
                            st_p.a[idx] = std::clamp(st_p.a[idx] + 0.36f, -1.0f, 1.0f);
                        }
                        st_p.sensory_writes++;
                    }
                }
                safe_step2(g, st_p, cfg, threads, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 800000 + t);
                safe_step2(g, st_np, cfg, threads, wd, t, So02Intervention::FREEZE_PLASTICITY, seed + 800000 + t);
                auto sp = sample_ab_means(g, st_p);
                auto snp = sample_ab_means(g, st_np);
                if (t >= 115 && t <= 185) {
                    peak_z_p = std::max(peak_z_p, sp.a[2]);
                    peak_w_p = std::max(peak_w_p, sp.a[3]);
                    peak_z_np = std::max(peak_z_np, snp.a[2]);
                    peak_w_np = std::max(peak_w_np, snp.a[3]);
                }
            }
            double dz = peak_z_p - peak_z_np;
            double dw = peak_w_p - peak_w_np;
            std::cout << "  G4 " << std::setw(16) << arm_name
                      << ": ev=" << sdet.events.size() << " pdose=" << std::setprecision(1) << pdose << std::setprecision(3)
                      << " w(0->1,1->2,0->2,0->3)=(" << fw.w_mat[0][1] << "," << fw.w_mat[1][2] << "," << fw.w_mat[0][2] << "," << fw.w_mat[0][3] << ")"
                      << " | Zp=" << peak_z_p << " Wp=" << peak_w_p << " dZ=" << dz << " dW=" << dw << " U=" << (dz - dw) << "\n";
        };
        eval_g4_arm("NO_IDLE", 0, So02Intervention::NONE);
        eval_g4_arm("INTACT_SILENCE", 3000, So02Intervention::NONE);
        eval_g4_arm("CUT_SILENCE", 3000, So02Intervention::CUT_INTER_A);
        eval_g4_arm("SHUFFLED_SILENCE", 3000, So02Intervention::SHUFFLE_INTER_A);
    }
}

int main(int argc, char** argv) {
    uint32_t N = 16384;
    uint64_t seed = 4001;
    uint32_t threads = default_num_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--N" && i + 1 < argc) N = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    Watchdog wd(600.0, 40.0);

    // Baseline 0: SO-01-like dormant medium (no endo, no plasticity)
    So02LawConfig b0 = so02_m1_default();
    b0.endo_bg_gain = 0.0f; b0.eta_fast = 0.0f; b0.eta_slow = 0.0f; b0.w_init = 0.0f; b0.w_drive_gain = 0.0f;
    run_family_screen("Baseline0_Dormant", b0, N, seed, threads, wd);
    run_family_screen("M1_PlasticRecurrentBG", so02_m1_default(), N, seed, threads, wd);
    run_family_screen("M2_NonPlasticRebound", so02_m2_nonplastic(), N, seed, threads, wd);
    run_family_screen("M3_CrossOrgReciprocal", so02_m3_crossorg(), N, seed, threads, wd);
    return 0;
}
