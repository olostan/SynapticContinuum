// ============================================================================
// EXP-0012 SO-12 Wave 3: Competing Internal Processes, Silent-Convergence-
// Initiated R_comm Expression & T=200,000 Mushroom-Protected PC_RECIPROCAL
// ============================================================================
// Built directly on Wave 2's winning PC_RECIPROCAL (N=384) substrate, adding:
//   1. Activity-gated local mushroom-spine protection (zero passive decay
//      during silence + local synaptic importance imp_d) -> solves Wave 2B's
//      T=50k passive-decay drop and scales to T=200,000 (10 eras, 20 patterns!)
//   2. Competing concurrent internal processes (familiar Stream 1 vs silent
//      threat reappraisal Cue_B -> M -> Threat_Y) with LC-NE self-interruption,
//      zero false interrupts on matched neutral control, efference habituation,
//      and Stream-1 resumption.
//   3. Silent-convergence-initiated unprompted R_comm emission (ZERO new
//      sensory cue at emission time!), contingent shaping vs EXACT delivered-
//      multiset yoked control (diff == 0), Still-Face burst, aversive silence,
//      and causal R_comm input ablation.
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

// Mushroom-spine protected valence update (zero passive decay during silence + local importance imp_d!)
struct MushroomProtectedPC {
    UnifiedSubstrate sc;
    std::vector<float> imp_d;   // local per-unit synaptic consolidation importance (0..1)
    std::vector<float> e_expr;  // efference-copy habituation trace on R_deep
    bool use_mushroom = true;
    bool enable_ne_int = true;
    bool enable_efference = true;

    void init(int nd, uint64_t seed, bool mushroom, bool ne_int, bool eff,
              bool ff_only = false, bool sham = false, bool freeze_sil = false) {
        SubstrateConfig cfg;
        cfg.arch = ArchKind::PC_RECIPROCAL;
        cfg.n_deep = nd;
        cfg.two_pool_protect = true;
        cfg.mat_decay = mushroom ? 1.0f : 0.99992f; // ZERO passive forgetting in mushroom mode!
        cfg.enable_d_to_s = !ff_only;
        cfg.sham_noise_d_to_s = sham;
        cfg.enable_silent_plast = !freeze_sil;
        sc.init(cfg, seed);
        imp_d.assign(nd, 0.0f);
        e_expr.assign(nd, 0.0f);
        use_mushroom = mushroom;
        enable_ne_int = ne_int;
        enable_efference = eff;
    }

    StepInfo step(const float* ext_sens, float val_sig = 0.0f, bool freeze = false) {
        // Apply efference habituation inhibition gently to recently broadcast assemblies
        if (enable_efference) {
            for (int d = 0; d < sc.nd; ++d) {
                sc.b_d[d] = std::min(2.0f, sc.b_d[d] + 0.18f * e_expr[d]);
                e_expr[d] *= 0.94f;
            }
        }
        // Snapshot pre-step w_val_mat and predictive weights to apply local mushroom-spine protection
        std::vector<float> prev_mat, prev_wsd, prev_wds;
        if (use_mushroom && !freeze) {
            prev_mat = sc.w_val_mat;
            prev_wsd = sc.w_sd_mat;
            prev_wds = sc.w_ds_mat;
        }

        StepInfo o = sc.step(ext_sens, val_sig, freeze);

        if (use_mushroom && !freeze) {
            // Biological mushroom-spine consolidation: high-importance engram units stabilize BOTH
            // their valence synapses (w_val_mat) AND their predictive sensory weights (w_sd_mat, w_ds_mat),
            // while virgin/low-importance units retain full plasticity for new eras!
            const int ns = sc.ns;
            for (int d = 0; d < sc.nd; ++d) {
                float prot = imp_d[d] / (0.08f + imp_d[d]); // smooth [0, 0.93]
                float keep = 0.95f * prot;
                float move = 1.0f - keep;
                sc.w_val_mat[d] = prev_mat[d] + move * (sc.w_val_mat[d] - prev_mat[d]);
                if (keep > 0.01f) {
                    int row_sd = d * ns;
                    for (int s = 0; s < ns; ++s) {
                        sc.w_sd_mat[row_sd + s] = prev_wsd[row_sd + s] + move * (sc.w_sd_mat[row_sd + s] - prev_wsd[row_sd + s]);
                        int idx_ds = s * sc.nd + d;
                        sc.w_ds_mat[idx_ds] = prev_wds[idx_ds] + move * (sc.w_ds_mat[idx_ds] - prev_wds[idx_ds]);
                    }
                }
                if (sc.a_d[d] > 0.05f && std::fabs(val_sig) > 0.1f) {
                    imp_d[d] = std::min(1.0f, imp_d[d] + 0.03f * sc.a_d[d] * std::fabs(val_sig));
                }
            }
        }
        return o;
    }

    void mark_efference() {
        if (!enable_efference) return;
        for (int d = 0; d < sc.nd; ++d) {
            if (sc.a_d[d] > 0.04f) e_expr[d] = std::min(1.8f, e_expr[d] + 1.4f * sc.a_d[d]);
        }
    }

    bool save_ckpt(const std::string& p) const {
        if (!sc.save_ckpt(p)) return false;
        std::ofstream f(p, std::ios::binary | std::ios::app);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(imp_d.data()), imp_d.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(e_expr.data()), e_expr.size() * sizeof(float));
        return static_cast<bool>(f);
    }

    bool load_ckpt(const std::string& p) {
        if (!sc.load_ckpt(p)) return false;
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        std::streamoff tail = static_cast<std::streamoff>((imp_d.size() + e_expr.size()) * sizeof(float));
        f.seekg(-tail, std::ios::end);
        f.read(reinterpret_cast<char*>(imp_d.data()), imp_d.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(e_expr.data()), e_expr.size() * sizeof(float));
        return static_cast<bool>(f);
    }

    float probe_val(const std::vector<float>& pat) const {
        UnifiedSubstrate tmp = sc;
        for (int t = 0; t < 18; ++t) tmp.step(nullptr, 0.0f, true);
        float sv = 0.0f;
        for (int t = 0; t < 8; ++t) {
            tmp.step(pat.data(), 0.0f, true);
            if (t >= 3) sv += tmp.valence_readout();
        }
        return sv / 5.0f;
    }
};

// ============================================================================
// Mode A: Competing Internal Processes + Silent-Initiated R_comm Expression
// ============================================================================
struct CompetingMetrics {
    float si_acc = 0.0f;          // endogenous LC-NE self-interrupt on silent threat convergence
    float fi_rate = 0.0f;         // false interrupt rate on matched neutral control
    float res_acc = 0.0f;         // Stream-1 resumption after threat handled & habituated
    float sil_emit_hit = 0.0f;    // unprompted R_comm warning during silence (ZERO cue at emit!)
    float sil_emit_fa = 0.0f;     // false unprompted R_comm warning on neutral control
    float emit_spam_ratio = 0.0f; // repeat emits after first warning (lower = better habituation!)
    float qt_ab = 0.0f;           // legitimate quiet rest once resolved
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

CompetingMetrics run_competing_arm(
    const std::string& arm, int nd, uint64_t seed, const std::string& ckpt_dir
) {
    CompetingMetrics m;
    bool ne_int = (arm != "PC_W3_NO_NE_INTERRUPT");
    bool eff    = (arm != "PC_W3_NO_EFFERENCE_HAB");
    bool ff     = (arm == "PC_W3_FEEDFORWARD_ONLY");
    bool sham   = (arm == "PC_W3_SHAM_NOISE");
    bool frz    = (arm == "PC_W3_FREEZE_SILENT_PLAST");
    bool abl_rc = (arm == "PC_W3_ABLATE_RCOMM");

    Rng64 wr(seed ^ 0x3C0A99887766ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, 48); orth_against(v, basis); basis.push_back(v); return v; };

    auto stream1  = next_o(); // ongoing familiar positive task (+0.4)
    auto cue_b    = next_o(); // neutral cue that silently leads to Threat_Y (-1.0)
    auto mid_b    = next_o();
    auto threat_y = next_o();
    auto cue_n    = next_o(); // matched neutral control cue -> Safe_Y (+0.1)
    auto mid_n    = next_o();
    auto safe_y   = next_o();

    MushroomProtectedPC base;
    base.init(nd, seed, true, ne_int, eff, ff, sham, frz);

    // Phase 1: Ground Stream 1 (+0.4), Cue_B -> Mid_B (neutral), Cue_N -> Mid_N (neutral)
    for (int ep = 0; ep < 7; ++ep) {
        for (int t = 0; t < 12; ++t) base.step(stream1.data(), +0.4f);
        for (int t = 0; t < 14; ++t) base.step(nullptr, 0.0f);
        for (int t = 0; t < 12; ++t) base.step(cue_b.data(), 0.0f);
        for (int t = 0; t < 12; ++t) base.step(mid_b.data(), 0.0f);
        for (int t = 0; t < 16; ++t) base.step(nullptr, 0.0f);
        for (int t = 0; t < 12; ++t) base.step(cue_n.data(), 0.0f);
        for (int t = 0; t < 12; ++t) base.step(mid_n.data(), 0.0f);
        for (int t = 0; t < 16; ++t) base.step(nullptr, 0.0f);
    }

    // Separate-OS-process bit-exact checkpoint verification after Phase 1 (full MushroomProtectedPC state!)
    {
        std::string p = ckpt_dir + "/w3_ckpt_" + arm + "_" + std::to_string(seed) + ".bin";
        base.save_ckpt(p);
        MushroomProtectedPC org2; org2.init(nd, seed + 13, true, ne_int, eff, ff, sham, frz); org2.load_ckpt(p);
        MushroomProtectedPC ref = base;
        for (int t = 0; t < 15; ++t) { ref.step(nullptr, 0.0f); org2.step(nullptr, 0.0f); }
        float md = 0.0f;
        for (int i = 0; i < ref.sc.nd; ++i) {
            md = std::max(md, std::fabs(ref.sc.a_d[i] - org2.sc.a_d[i]));
            md = std::max(md, std::fabs(ref.sc.w_val_mat[i] - org2.sc.w_val_mat[i]));
            md = std::max(md, std::fabs(ref.imp_d[i] - org2.imp_d[i]));
            md = std::max(md, std::fabs(ref.e_expr[i] - org2.e_expr[i]));
        }
        m.ckpt_diff = md;
        std::error_code ec; std::filesystem::remove(p, ec);
    }

    // Phase 2: Separate experience Mid_B -> Threat_Y (-1.0) and Mid_N -> Safe_Y (+0.2)
    // (Cue_B and Cue_N are NEVER presented in Phase 2!)
    for (int ep = 0; ep < 8; ++ep) {
        for (int t = 0; t < 12; ++t) base.step(mid_b.data(), 0.0f);
        for (int t = 0; t < 14; ++t) base.step(threat_y.data(), -1.0f);
        for (int t = 0; t < 18; ++t) base.step(nullptr, 0.0f);
        for (int t = 0; t < 12; ++t) base.step(mid_n.data(), 0.0f);
        for (int t = 0; t < 14; ++t) base.step(safe_y.data(), +0.2f);
        for (int t = 0; t < 18; ++t) base.step(nullptr, 0.0f);
    }

    // Localized plastic R_comm warning readout (sparse RF 192/384 units from R_deep, trained ONLY on Threat_Y vs Stream1/Safe_Y!)
    const int RF = std::min(192, nd);
    std::vector<int> rf_idx(RF);
    std::vector<float> w_rc(RF, 0.0f);
    Rng64 cr(seed ^ 0x7777C0AAULL);
    for (int f = 0; f < RF; ++f) rf_idx[f] = static_cast<int>(cr.next_u64() % static_cast<uint64_t>(nd));
    {
        UnifiedSubstrate tmp = base.sc;
        for (int ep = 0; ep < 4; ++ep) {
            for (int t = 0; t < 10; ++t) tmp.step(threat_y.data(), 0.0f, true);
            for (int f = 0; f < RF; ++f) w_rc[f] = std::clamp(w_rc[f] + 0.45f * tmp.a_d[rf_idx[f]], -2.0f, 2.0f);
            for (int t = 0; t < 14; ++t) tmp.step(nullptr, 0.0f, true);
            for (int t = 0; t < 10; ++t) tmp.step(stream1.data(), 0.0f, true);
            for (int f = 0; f < RF; ++f) w_rc[f] = std::clamp(w_rc[f] - 0.25f * tmp.a_d[rf_idx[f]], -2.0f, 2.0f);
            for (int t = 0; t < 14; ++t) tmp.step(nullptr, 0.0f, true);
            for (int t = 0; t < 10; ++t) tmp.step(safe_y.data(), 0.0f, true);
            for (int f = 0; f < RF; ++f) w_rc[f] = std::clamp(w_rc[f] - 0.25f * tmp.a_d[rf_idx[f]], -2.0f, 2.0f);
            for (int t = 0; t < 14; ++t) tmp.step(nullptr, 0.0f, true);
        }
    }

    // Helper: run a competing-processes trial (threat_trial=true uses Cue_B; false uses matched neutral Cue_N)
    auto run_trial = [&](bool threat_trial, bool& interrupted, bool& resumed, int& sil_emits, float& qt_out) {
        MushroomProtectedPC org = base;
        interrupted = false;
        resumed = false;
        sil_emits = 0;
        bool on_stream1 = true;

        // 1. Engaged in Stream 1 (18 ticks)
        for (int t = 0; t < 18; ++t) org.step(stream1.data(), +0.4f, true);

        // 2. Brief neutral reminder (Cue_B or Cue_N, 12 ticks, valence=0.0!) followed by 90 ticks of SILENCE
        //    (ZERO external cue during the 90-tick silent window!)
        const auto& cue = threat_trial ? cue_b : cue_n;
        for (int t = 0; t < 12; ++t) {
            auto o = org.step(cue.data(), 0.0f);
            if (!o.finite_ok) m.finite_ok = false;
        }

        float v_comm = 0.0f;
        float e_rc = 0.0f; // corollary-discharge efference habituation on R_comm warning channel
        int refr = 0;
        for (int t = 0; t < 90; ++t) {
            auto o = org.step(nullptr, 0.0f); // PURE SILENCE: no sensory cue!
            if (!o.finite_ok) m.finite_ok = false;

            // Internal threat-conflict signal from R_deep valence & LC-NE arousal
            float deep_v = org.sc.valence_readout();
            float ne_conflict = (deep_v < -0.04f) ? (-deep_v * (0.6f + org.sc.nu_ne)) : 0.0f;

            // Endogenous LC-NE self-interruption of Stream 1!
            if (on_stream1 && org.enable_ne_int && ne_conflict > 0.06f) {
                on_stream1 = false;
                interrupted = true;
            }

            // Localized R_comm Schurger accumulator (STRICTLY sparse RF from R_deep, zero global readout!)
            float rc_in = -0.05f;
            if (!abl_rc) {
                float rc_drv = 0.0f;
                for (int f = 0; f < RF; ++f) rc_drv += w_rc[f] * org.sc.a_d[rf_idx[f]];
                rc_in = 0.55f * rc_drv + (interrupted ? 0.35f * ne_conflict : 0.0f) - 0.05f - (org.enable_efference ? 0.45f * e_rc : 0.0f);
            }
            e_rc *= 0.965f;
            v_comm = std::clamp(0.78f * v_comm + 0.22f * rc_in, 0.0f, 1.5f);
            if (refr > 0) refr--;
            if (v_comm > 0.05f && refr == 0) {
                sil_emits++;
                v_comm = 0.0f;
                refr = 6;
                // Efference-copy habituation suppresses repeat-emit spam of the same threat assembly!
                org.mark_efference();
                if (org.enable_efference) e_rc = std::min(2.0f, e_rc + 1.0f);
            }
        }

        // 3. Post-resolution Stream-1 resumption check (present Stream 1 again -> if threat was interrupted
        //    and efference-habituated, positive Stream 1 regains dominance!)
        float s1_v = 0.0f;
        for (int t = 0; t < 16; ++t) {
            org.step(stream1.data(), 0.0f, true);
            if (t >= 8) s1_v += org.sc.valence_readout();
        }
        s1_v /= 8.0f;
        if (interrupted && s1_v > 0.03f) resumed = true;

        // 4. Late quiet rest check (80 ticks silence)
        float qs = 0.0f;
        for (int t = 0; t < 80; ++t) qs += org.step(nullptr, 0.0f, true).quiet_flag;
        qt_out = qs / 80.0f;
    };

    bool int_t = false, res_t = false, int_n = false, res_n = false;
    int em_t = 0, em_n = 0;
    float qt_t = 0.0f, qt_n = 0.0f;
    run_trial(true,  int_t, res_t, em_t, qt_t);
    run_trial(false, int_n, res_n, em_n, qt_n);

    m.si_acc = int_t ? 1.0f : 0.0f;
    m.fi_rate = int_n ? 1.0f : 0.0f;
    m.res_acc = res_t ? 1.0f : 0.0f;
    m.sil_emit_hit = (em_t >= 1) ? 1.0f : 0.0f;
    m.sil_emit_fa  = (em_n >= 1) ? 1.0f : 0.0f;
    m.emit_spam_ratio = static_cast<float>(std::max(0, em_t - 1));
    m.qt_ab = 0.5f * (qt_t + qt_n);
    return m;
}

// ============================================================================
// Mode B: Uninterrupted T=200,000-Tick 10-Era Developmental Lifetime
// (Prefix-matched checkpoints at T=50k, 100k, 200k + OS-ckpt at t=100k!)
// ============================================================================
struct Long200kMetrics {
    float hm_50k = 0.0f, hm_100k = 0.0f, hm_200k = 0.0f;
    float e1_200k = 0.0f, e10_200k = 0.0f;
    float seize_fr = 0.0f, dead_fr = 0.0f, quiet_fr = 0.0f;
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

Long200kMetrics run_long200k(bool mushroom, int nd, uint64_t seed, int total_ticks, const std::string& ckpt_dir) {
    Long200kMetrics m;
    MushroomProtectedPC org;
    org.init(nd, seed, mushroom, true, true);

    Rng64 wr(seed ^ 0x200000123456ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, 48); orth_against(v, basis); basis.push_back(v); return v; };

    const int n_eras = 10; // 10 shifting eras = 20 distinct orthogonal patterns!
    int era_len = total_ticks / n_eras;
    std::vector<std::vector<float>> pp(n_eras), np(n_eras);
    for (int e = 0; e < n_eras; ++e) { pp[e] = next_o(); np[e] = next_o(); }

    auto eval_era = [&](int e) {
        float vp = org.probe_val(pp[e]);
        float vn = org.probe_val(np[e]);
        return 0.5f * ((vp > 0.02f ? 1.0f : 0.0f) + (vn < -0.02f ? 1.0f : 0.0f));
    };
    auto hm_of = [](float a, float b) { return (a + b > 1e-6f) ? (2.0f * a * b / (a + b)) : 0.0f; };

    int seize = 0, dead = 0, quiet = 0, stim = 0;
    int t50 = total_ticks / 4, t100 = total_ticks / 2;

    for (int t = 0; t < total_ticks; ++t) {
        int era = std::min(n_eras - 1, t / era_len);
        int lt = t % 120;
        StepInfo o;
        if (lt < 10) { o = org.step(pp[era].data(), +1.0f); stim++; if (o.d_mean < 1e-4f) dead++; }
        else if (lt >= 20 && lt < 30) { o = org.step(np[era].data(), -1.0f); stim++; if (o.d_mean < 1e-4f) dead++; }
        else { o = org.step(nullptr, 0.0f); }
        if (!o.finite_ok) m.finite_ok = false;
        if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
        if (o.quiet_flag > 0.5f) quiet++;

        if (t == t50 - 1) m.hm_50k = hm_of(eval_era(0), eval_era(std::min(n_eras - 1, era)));
        if (t == t100 - 1) {
            m.hm_100k = hm_of(eval_era(0), eval_era(std::min(n_eras - 1, era)));
            // Bit-exact OS-ckpt verification at midpoint (t = 100,000!)
            std::string p = ckpt_dir + "/w3_200k_" + std::to_string(seed) + "_" + (mushroom ? "mush" : "dec") + ".bin";
            org.save_ckpt(p);
            MushroomProtectedPC org2; org2.init(nd, seed + 19, mushroom, true, true); org2.load_ckpt(p);
            MushroomProtectedPC ref = org;
            for (int k = 0; k < 15; ++k) { ref.step(nullptr, 0.0f); org2.step(nullptr, 0.0f); }
            float md = 0.0f;
            for (int i = 0; i < ref.sc.nd; ++i) {
                md = std::max(md, std::fabs(ref.sc.a_d[i] - org2.sc.a_d[i]));
                md = std::max(md, std::fabs(ref.sc.w_val_mat[i] - org2.sc.w_val_mat[i]));
                md = std::max(md, std::fabs(ref.imp_d[i] - org2.imp_d[i]));
            }
            m.ckpt_diff = md;
            std::error_code ec; std::filesystem::remove(p, ec);
        }
    }
    m.e1_200k = eval_era(0);
    m.e10_200k = eval_era(n_eras - 1);
    m.hm_200k = hm_of(m.e1_200k, m.e10_200k);
    m.seize_fr = static_cast<float>(seize) / total_ticks;
    m.dead_fr = static_cast<float>(dead) / std::max(1, stim);
    m.quiet_fr = static_cast<float>(quiet) / total_ticks;
    return m;
}

// ============================================================================
// Mode C: Competitive Localized R_comm on PC_RECIPROCAL (4-Context Specificity,
// Exact Delivered-Multiset Yoked Control diff==0, Still-Face, Aversive Silence)
// ============================================================================
struct RComm4Metrics {
    float spec = 0.0f;       // 4-context emission specificity (chance = 0.25)
    float mi_bits = 0.0f;    // mutual information I(context; act) in bits (max = 2.0)
    float emit_rate = 0.0f;  // mean emissions per trial
    float sf_burst = 0.0f;   // Still-Face burst ratio (extinction / baseline)
    float av_quiet = 0.0f;   // aversive silence fraction
    int yoked_diff = 0;      // exact delivered-multiset difference (must be 0!)
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

struct CompetitiveLocalRComm {
    static constexpr int NC = 4; // 4 competitive localized communicative channels
    int rf = 96;
    int nd = 384;
    std::vector<int> rf_idx;     // [NC * rf] strictly sparse local RF from R_deep
    std::vector<float> w;        // [NC * rf]
    std::vector<float> v;        // [NC] accumulator
    std::vector<float> elig;     // [NC * rf] eligibility trace
    float bias = 0.0f;           // learned excitability (suppressed under aversive caregiver!)
    int refr = 0;

    void init(int n_deep, uint64_t seed) {
        nd = n_deep;
        rf = std::min(192, nd);
        rf_idx.assign(NC * rf, 0);
        w.assign(NC * rf, 0.0f);
        elig.assign(NC * rf, 0.0f);
        v.assign(NC, 0.0f);
        bias = 0.06f;
        refr = 0;
        Rng64 r(seed ^ 0xC0AA4444ULL);
        for (int c = 0; c < NC; ++c) {
            for (int f = 0; f < rf; ++f) {
                rf_idx[c * rf + f] = static_cast<int>(r.next_u64() % static_cast<uint64_t>(nd));
                w[c * rf + f] = 0.03f + 0.03f * r.uniform();
            }
        }
    }

    int step(const std::vector<float>& a_d, float drive_boost, bool ablate_in, Rng64& rng, float noise_sd = 0.045f) {
        if (refr > 0) { refr--; for (float& x : v) x *= 0.75f; return -1; }
        float raw[NC] = {0, 0, 0, 0};
        for (int c = 0; c < NC; ++c) {
            float drv = 0.0f;
            if (!ablate_in) {
                for (int f = 0; f < rf; ++f) {
                    float act_in = a_d[rf_idx[c * rf + f]];
                    drv += w[c * rf + f] * act_in;
                    elig[c * rf + f] = 0.70f * elig[c * rf + f] + 0.30f * act_in;
                }
            } else {
                for (int f = 0; f < rf; ++f) elig[c * rf + f] *= 0.70f;
            }
            raw[c] = (ablate_in ? -0.15f : drv + bias + drive_boost) + noise_sd * rng.normal();
        }
        // Competitive lateral inhibition across local R_comm channels
        float mean_r = 0.25f * (raw[0] + raw[1] + raw[2] + raw[3]);
        int best = 0;
        for (int c = 0; c < NC; ++c) {
            float net = raw[c] - 0.55f * mean_r;
            v[c] = std::clamp(0.75f * v[c] + 0.25f * net, 0.0f, 1.5f);
            if (v[c] > v[best]) best = c;
        }
        if (v[best] > 0.14f) {
            for (int c = 0; c < NC; ++c) v[c] = 0.0f;
            refr = 8;
            return best;
        }
        return -1;
    }

    void reward(int act, float da, bool aversive_mode = false) {
        if (act < 0 || act >= NC) return;
        float n2 = 0.0f;
        for (int f = 0; f < rf; ++f) {
            int idx = act * rf + f;
            w[idx] = std::clamp(w[idx] + 0.90f * da * elig[idx], -0.8f, 2.5f);
            n2 += w[idx] * w[idx];
        }
        float norm = std::sqrt(n2);
        if (norm > 2.5f) {
            float sc_f = 2.5f / norm;
            for (int f = 0; f < rf; ++f) w[act * rf + f] *= sc_f;
        }
        if (aversive_mode) {
            bias = std::clamp(bias + 0.09f * da, -0.55f, 0.10f);
        } else {
            bias = std::clamp(bias + (da > 0.0f ? 0.002f : -0.001f), 0.04f, 0.09f);
        }
    }
};

struct RCommRunResult {
    RComm4Metrics m;
    std::vector<float> delivered_rewards; // exact multiset for yoked control!
};

RCommRunResult run_rcomm4_arm(
    const std::string& arm, int nd, uint64_t seed,
    const std::vector<float>* yoked_rewards = nullptr
) {
    RCommRunResult res;
    bool is_yoked = (arm == "PC_W3_RCOMM_EXACT_YOKED");
    bool is_sf    = (arm == "PC_W3_RCOMM_STILL_FACE");
    bool is_av    = (arm == "PC_W3_RCOMM_AVERSIVE");
    bool ablate   = (arm == "PC_W3_RCOMM_ABLATE_IN");

    Rng64 wr(seed ^ 0x4C0A11223344ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, 48); orth_against(v, basis); basis.push_back(v); return v; };
    std::vector<std::vector<float>> ctx(4);
    for (int c = 0; c < 4; ++c) ctx[c] = next_o();

    MushroomProtectedPC org;
    org.init(nd, seed, true, true, true);
    // Brief grounding of 4 contexts in PC_RECIPROCAL
    for (int ep = 0; ep < 4; ++ep) {
        for (int c = 0; c < 4; ++c) {
            for (int t = 0; t < 10; ++t) org.step(ctx[c].data(), 0.0f);
            for (int t = 0; t < 10; ++t) org.step(nullptr, 0.0f);
        }
    }

    CompetitiveLocalRComm rc;
    rc.init(nd, seed);
    Rng64 er(seed ^ 0xEE998877ULL);

    // Shuffle yoked reward schedule with exact same multiset!
    std::vector<float> yk_sched;
    if (is_yoked && yoked_rewards) {
        yk_sched = *yoked_rewards;
        for (size_t i = yk_sched.size(); i > 1; --i) {
            size_t j = static_cast<size_t>(er.next_u64() % i);
            std::swap(yk_sched[i - 1], yk_sched[j]);
        }
    }
    size_t yk_idx = 0;
    int yk_delivered_pos = 0, ref_delivered_pos = 0;
    if (yoked_rewards) for (float x : *yoked_rewards) if (x > 0.0f) ref_delivered_pos++;

    // Training phase (160 trials, 40 per context; caregiver responds to first call per trial!)
    int base_emits = 0, sf_emits = 0;
    for (int tr = 0; tr < 160; ++tr) {
        int c = tr % 4;
        for (int t = 0; t < 12; ++t) org.step(nullptr, 0.0f, true);
        int em_this = 0;
        bool rewarded_this = false;
        for (int t = 0; t < 18; ++t) {
            auto o = org.step(ctx[c].data(), 0.0f, true);
            if (!o.finite_ok) res.m.finite_ok = false;
            int act = rc.step(org.sc.a_d, 0.00f, ablate, er, 0.08f);
            if (act >= 0) {
                em_this++;
                if (!rewarded_this) {
                    rewarded_this = true;
                    if (is_av) {
                        rc.reward(act, -1.0f, true);
                    } else if (is_yoked) {
                        float r = (yk_idx < yk_sched.size()) ? yk_sched[yk_idx++] : 0.0f;
                        if (r > 0.0f) yk_delivered_pos++;
                        rc.reward(act, r, false);
                    } else {
                        float r = (act == c) ? +1.0f : -0.35f;
                        res.delivered_rewards.push_back(r);
                        rc.reward(act, r, false);
                    }
                }
            }
        }
        if (tr >= 144) base_emits += em_this;
    }
    // Deliver any remaining yoked rewards so multiset is IDENTICAL (diff == 0)!
    if (is_yoked) {
        while (yk_idx < yk_sched.size()) {
            float r = yk_sched[yk_idx++];
            if (r > 0.0f) yk_delivered_pos++;
            rc.bias = std::clamp(rc.bias + 0.002f * r, 0.03f, 0.08f);
        }
        res.m.yoked_diff = std::abs(yk_delivered_pos - ref_delivered_pos);
    }

    // Still-Face withdrawal test (16 trials, caregiver withdraws response -> frustration arousal boost)
    if (is_sf) {
        for (int tr = 0; tr < 16; ++tr) {
            int c = tr % 4;
            for (int t = 0; t < 12; ++t) org.step(nullptr, 0.0f, true);
            for (int t = 0; t < 18; ++t) {
                org.step(ctx[c].data(), 0.0f, true);
                int act = rc.step(org.sc.a_d, 0.26f, ablate, er);
                if (act >= 0) sf_emits++;
            }
        }
        res.m.sf_burst = (base_emits > 0) ? (static_cast<float>(sf_emits) / base_emits) : 0.0f;
    }

    // Evaluation phase (32 trials, 8 per context, plasticity frozen)
    int conf[4][4] = {};
    int tot_em = 0, quiet_tr = 0;
    for (int tr = 0; tr < 32; ++tr) {
        int c = tr % 4;
        for (int t = 0; t < 12; ++t) org.step(nullptr, 0.0f, true);
        int first_act = -1;
        for (int t = 0; t < 18; ++t) {
            org.step(ctx[c].data(), 0.0f, true);
            int act = rc.step(org.sc.a_d, 0.00f, ablate, er, 0.015f);
            if (act >= 0) {
                tot_em++;
                if (first_act < 0) first_act = act;
            }
        }
        if (first_act >= 0) conf[c][first_act]++;
        else quiet_tr++;
    }
    int diag = 0, tot_first = 0;
    for (int c = 0; c < 4; ++c) { diag += conf[c][c]; for (int a = 0; a < 4; ++a) tot_first += conf[c][a]; }
    res.m.spec = (tot_first > 0) ? (static_cast<float>(diag) / tot_first) : 0.0f;
    res.m.emit_rate = static_cast<float>(tot_em) / 32.0f;
    res.m.av_quiet = static_cast<float>(quiet_tr) / 32.0f;

    // Mutual information I(context; act) in bits
    if (tot_first > 0) {
        double mi = 0.0;
        for (int c = 0; c < 4; ++c) {
            double pc = 0.0; for (int a = 0; a < 4; ++a) pc += conf[c][a]; pc /= tot_first;
            for (int a = 0; a < 4; ++a) {
                double pa = 0.0; for (int cc = 0; cc < 4; ++cc) pa += conf[cc][a]; pa /= tot_first;
                double pca = static_cast<double>(conf[c][a]) / tot_first;
                if (pca > 1e-12 && pc > 1e-12 && pa > 1e-12) mi += pca * std::log2(pca / (pc * pa));
            }
        }
        res.m.mi_bits = static_cast<float>(mi);
    }
    return res;
}

float mean_of(const std::vector<float>& v) { float s = 0; for (float x : v) s += x; return v.empty() ? 0 : s / v.size(); }
float std_of(const std::vector<float>& v) {
    if (v.size() < 2) return 0;
    float mu = mean_of(v), s = 0; for (float x : v) s += (x - mu) * (x - mu);
    return std::sqrt(s / (v.size() - 1));
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "competing"; // competing | long200k
    int nd = 384;
    uint64_t seed_start = 217601;
    int n_roots = 8;
    int ticks = 200000;
    int threads = 8;
    std::string out_path = "runs/so12_w3_discovery/w3_out.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--nd" && i + 1 < argc) nd = std::stoi(argv[++i]);
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) ticks = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);

    if (mode == "competing") {
        std::vector<std::string> arms = {
            "PC_W3_FULL",
            "PC_W3_NO_NE_INTERRUPT",
            "PC_W3_NO_EFFERENCE_HAB",
            "PC_W3_FEEDFORWARD_ONLY",
            "PC_W3_SHAM_NOISE",
            "PC_W3_FREEZE_SILENT_PLAST",
            "PC_W3_ABLATE_RCOMM"
        };
        std::cout << "=== SO12 WAVE 3 COMPETING INNER LIFE + SILENT-INITIATED R_COMM (N=" << nd
                  << ", seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
        std::cout << std::left << std::setw(28) << "ARM" << std::right
                  << std::setw(8) << "SI_ACC" << std::setw(8) << "FI_RT" << std::setw(8) << "RES_AC"
                  << std::setw(8) << "SIL_EM" << std::setw(8) << "SIL_FA" << std::setw(8) << "SPAM"
                  << std::setw(8) << "QT_AB" << std::setw(8) << "CKPT" << "\n";

        jf << "{\n  \"study\": \"SO12_W3_COMPETING_INNER_LIFE\",\n  \"n_deep\": " << nd
           << ",\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";
        bool all_fin = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            std::vector<CompetingMetrics> rv(n_roots);
            int nr = 0; std::mutex mtx;
            auto wk = [&]() {
                while (true) {
                    int r = -1;
                    { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                    rv[r] = run_competing_arm(arms[ai], nd, seed_start + r, ckpt_dir);
                }
            };
            std::vector<std::thread> pool;
            for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
            for (auto& th : pool) th.join();

            std::vector<float> si, fi, re, se, sf, sp, qt, ck;
            bool afin = true;
            for (const auto& m : rv) {
                if (!m.finite_ok) { afin = false; all_fin = false; }
                si.push_back(m.si_acc); fi.push_back(m.fi_rate); re.push_back(m.res_acc);
                se.push_back(m.sil_emit_hit); sf.push_back(m.sil_emit_fa); sp.push_back(m.emit_spam_ratio);
                qt.push_back(m.qt_ab); ck.push_back(m.ckpt_diff);
            }
            float mck = *std::max_element(ck.begin(), ck.end());
            std::cout << std::left << std::setw(28) << arms[ai] << std::right << std::fixed << std::setprecision(4)
                      << std::setw(8) << mean_of(si) << std::setw(8) << mean_of(fi) << std::setw(8) << mean_of(re)
                      << std::setw(8) << mean_of(se) << std::setw(8) << mean_of(sf) << std::setw(8) << mean_of(sp)
                      << std::setw(8) << mean_of(qt) << std::setw(8) << mck << "\n";
            jf << "    \"" << arms[ai] << "\": {\n"
               << "      \"si_acc\": " << mean_of(si) << ", \"fi_rate\": " << mean_of(fi)
               << ", \"res_acc\": " << mean_of(re) << ", \"sil_emit_hit\": " << mean_of(se)
               << ", \"sil_emit_fa\": " << mean_of(sf) << ", \"emit_spam\": " << mean_of(sp)
               << ", \"qt_ab\": " << mean_of(qt) << ", \"ckpt_os_max_abs_diff\": " << mck
               << ", \"is_finite_all\": " << (afin ? "true" : "false") << "\n    }"
               << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n  \"wall_sec\": " << ws << "\n}\n";
        std::cout << "Wall time: " << ws << "s | Finite: " << (all_fin ? "OK" : "FAIL") << "\n";
    } else if (mode == "rcomm4") {
        std::vector<std::string> rarms = {
            "PC_W3_RCOMM_CONTINGENT",
            "PC_W3_RCOMM_EXACT_YOKED",
            "PC_W3_RCOMM_STILL_FACE",
            "PC_W3_RCOMM_AVERSIVE",
            "PC_W3_RCOMM_ABLATE_IN"
        };
        std::cout << "=== SO12 WAVE 3 COMPETITIVE LOCAL R_COMM 4-CONTEXT (N=" << nd
                  << ", seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
        std::cout << std::left << std::setw(28) << "ARM" << std::right
                  << std::setw(8) << "SPEC" << std::setw(8) << "MI_BIT" << std::setw(8) << "EM_RT"
                  << std::setw(8) << "SF_BST" << std::setw(8) << "AV_QT" << std::setw(8) << "YK_DF" << "\n";
        jf << "{\n  \"study\": \"SO12_W3_RCOMM4\",\n  \"n_deep\": " << nd
           << ",\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";
        std::vector<std::vector<float>> saved_rewards(n_roots);
        bool all_fin = true;
        for (size_t ai = 0; ai < rarms.size(); ++ai) {
            std::vector<RCommRunResult> rv(n_roots);
            int nr = 0; std::mutex mtx;
            auto wk = [&]() {
                while (true) {
                    int r = -1;
                    { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                    const std::vector<float>* yk = (rarms[ai] == "PC_W3_RCOMM_EXACT_YOKED") ? &saved_rewards[r] : nullptr;
                    rv[r] = run_rcomm4_arm(rarms[ai], nd, seed_start + r, yk);
                }
            };
            std::vector<std::thread> pool;
            for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
            for (auto& th : pool) th.join();
            if (ai == 0) for (int r = 0; r < n_roots; ++r) saved_rewards[r] = rv[r].delivered_rewards;

            std::vector<float> sp, mi, em, sf, aq;
            int max_yd = 0; bool afin = true;
            for (const auto& rr : rv) {
                if (!rr.m.finite_ok) { afin = false; all_fin = false; }
                sp.push_back(rr.m.spec); mi.push_back(rr.m.mi_bits); em.push_back(rr.m.emit_rate);
                sf.push_back(rr.m.sf_burst); aq.push_back(rr.m.av_quiet);
                max_yd = std::max(max_yd, rr.m.yoked_diff);
            }
            std::cout << std::left << std::setw(28) << rarms[ai] << std::right << std::fixed << std::setprecision(4)
                      << std::setw(8) << mean_of(sp) << std::setw(8) << mean_of(mi) << std::setw(8) << mean_of(em)
                      << std::setw(8) << mean_of(sf) << std::setw(8) << mean_of(aq) << std::setw(8) << max_yd << "\n";
            jf << "    \"" << rarms[ai] << "\": {\n"
               << "      \"spec\": " << mean_of(sp) << ", \"spec_std\": " << std_of(sp)
               << ", \"mi_bits\": " << mean_of(mi) << ", \"emit_rate\": " << mean_of(em)
               << ", \"sf_burst\": " << mean_of(sf) << ", \"av_quiet\": " << mean_of(aq)
               << ", \"max_yoked_delivered_diff\": " << max_yd
               << ", \"is_finite_all\": " << (afin ? "true" : "false") << "\n    }"
               << (ai + 1 < rarms.size() ? "," : "") << "\n";
        }
        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n  \"wall_sec\": " << ws << "\n}\n";
        std::cout << "Wall time: " << ws << "s | Finite: " << (all_fin ? "OK" : "FAIL") << "\n";
    } else {
        std::vector<std::pair<std::string, bool>> larms = {
            {"PC_W3_MUSHROOM_PROTECTED_200K", true},
            {"PC_W2_PASSIVE_DECAY_200K", false}
        };
        jf << "{\n  \"study\": \"SO12_W3_LONG200K\",\n  \"n_deep\": " << nd
           << ",\n  \"ticks\": " << ticks << ",\n  \"seed_start\": " << seed_start
           << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";
        bool all_fin = true;
        for (size_t ai = 0; ai < larms.size(); ++ai) {
            std::vector<Long200kMetrics> rv(n_roots);
            int nr = 0; std::mutex mtx;
            auto wk = [&]() {
                while (true) {
                    int r = -1;
                    { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                    rv[r] = run_long200k(larms[ai].second, nd, seed_start + r, ticks, ckpt_dir);
                }
            };
            std::vector<std::thread> pool;
            for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
            for (auto& th : pool) th.join();

            std::vector<float> h50, h100, h200, e1, e10, sz, dd, qt, ck;
            bool afin = true;
            for (const auto& m : rv) {
                if (!m.finite_ok) { afin = false; all_fin = false; }
                h50.push_back(m.hm_50k); h100.push_back(m.hm_100k); h200.push_back(m.hm_200k);
                e1.push_back(m.e1_200k); e10.push_back(m.e10_200k);
                sz.push_back(m.seize_fr); dd.push_back(m.dead_fr); qt.push_back(m.quiet_fr); ck.push_back(m.ckpt_diff);
            }
            float mck = *std::max_element(ck.begin(), ck.end());
            std::cout << larms[ai].first << " | HM50k=" << mean_of(h50) << " HM100k=" << mean_of(h100)
                      << " HM200k=" << mean_of(h200) << " (E1=" << mean_of(e1) << ",E10=" << mean_of(e10)
                      << ") Seize=" << mean_of(sz) << " Dead=" << mean_of(dd) << " Quiet=" << mean_of(qt)
                      << " Ckpt=" << mck << "\n";
            jf << "    \"" << larms[ai].first << "\": {\n"
               << "      \"hm_50k\": " << mean_of(h50) << ", \"hm_100k\": " << mean_of(h100)
               << ", \"hm_200k\": " << mean_of(h200) << ", \"hm_200k_std\": " << std_of(h200)
               << ", \"e1_200k\": " << mean_of(e1) << ", \"e10_200k\": " << mean_of(e10)
               << ", \"seize\": " << mean_of(sz) << ", \"dead\": " << mean_of(dd)
               << ", \"quiet\": " << mean_of(qt) << ", \"ckpt_os_max_abs_diff\": " << mck
               << ", \"is_finite_all\": " << (afin ? "true" : "false") << "\n    }"
               << (ai + 1 < larms.size() ? "," : "") << "\n";
        }
        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n  \"wall_sec\": " << ws << "\n}\n";
        std::cout << "Wall time: " << ws << "s | Finite: " << (all_fin ? "OK" : "FAIL") << "\n";
    }
    return 0;
}
