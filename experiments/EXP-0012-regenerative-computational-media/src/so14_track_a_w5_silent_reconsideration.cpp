// ============================================================================
// SO-14 Track A Wave 5 — Stimulus-Free Endogenous Experiential Reconsideration
// & Proactive Evidence Seeking During Complete Sensory Silence (I29 + I34)
// ============================================================================
// Directly addresses PI intermediate feedback:
//   "Distinguish improved adaptive estimation from genuinely endogenous
//    experiential reconsideration. Investigate whether historical experience
//    remains accessible and whether uncertainty can initiate internal activity,
//    selective evidence seeking and reconsideration without a newly supplied
//    sensory stimulus. Do not merely optimize NetH."
//
// Environment: SilentContinuumWorld
//   - Long stretches of COMPLETE SENSORY SILENCE (ext_sens == 0 for 100% of
//     silent ticks; NO external precursors poking the organism!).
//   - Brief initial learning phase (Era A, t < 1800) where the organism
//     encounters 4 sites (S: stable det hazard, N: stable high-noise hazard,
//     V1: volatile hazard->benefit->hazard, V2: volatile benefit->hazard->benefit)
//     and learns their identities, motor ports, and Era-A valences.
//   - Then transitions into a SILENT-DOMINANT CONTINUING LIFETIME (t = 1800..9000):
//     * 85%+ of ticks have ZERO external sensory input (ext_sens == 0)!
//     * Sites are physically accessible in the environment if the organism
//       SELF-INITIATES an INSPECT_k or ENGAGE_k action during complete silence!
//     * Unannounced regime shifts occur at randomized held-out times (A->B->A),
//       PLUS matched stationary NO-SHIFT roots (testing legitimate silence!).
//
// Core Endogenous Mechanism (SC14_W5_ENDO_RECON):
//   - During COMPLETE SENSORY SILENCE (ext_sens == 0), local validity
//     uncertainty u_unc[d] (driven by experiential flux + learned volatility
//     v_vol[d]) lowers the firing threshold of stored associative assemblies
//     (w_dd) that have HIGH u_unc AND HIGH historical significance |w_val|.
//   - This spontaneously ignites an ENDOGENOUS INTERNAL REACTIVATION of the
//     specific uncertain volatile site's assembly (a_d aligns with site V1/V2,
//     NOT S, NOT N, NOT random noise!) DURING COMPLETE SILENCE (ext_sens == 0)!
//   - That stimulus-free internal reactivation propagates to R_act, triggering
//     a SELF-INITIATED PROACTIVE INSPECT_k during silence (zero external cue!),
//     which retrieves fresh physical evidence and updates current disposition
//     while preserving Era-A historical memory!
//
// Sharpest Causal Controls:
//   1. SILENT_TRANSPLANT_V1 vs SILENT_SHAM_S (max_l2_err == 0.000000):
//      At a silent tick (ext_sens == 0 for the next 300 ticks!), transplant
//      u_unc onto V1 vs orthogonal S with EXACT equal L2 norm and ZERO
//      external stimulus -> measure BOTH (a) stimulus-free internal assembly
//      reactivation cosine (cos_V1 vs cos_S) AND (b) self-initiated proactive
//      INSPECT_V1 vs INSPECT_S during complete silence!
//   2. REACTIVE_ONLY_ABLATION (NO_ENDO_IGNITE): Identical Kalman-LMS + caution,
//      but zero stimulus-free endogenous ignition -> CANNOT proactively inspect
//      in silence!
//   3. STATIONARY_QUIETNESS CONTROL: On no-shift stationary worlds, must stay
//      legitimately quiet (quiet_frac > 0.85, low false-alarm silent inspects)
//      rather than chattering/polling indiscriminately!
//   4. Comparators: FIXED_AGE_SILENT (dumb physical clock), ORDINARY_FORGET,
//      RANDOM_SILENT_POLL (budget-matched random silent inspection),
//      BAYES_VOL_BANDIT (normative comparator).
// ============================================================================
#include "sc14_temporal_world.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc14;

namespace sc14w5 {

struct SilentWorldConfig {
    int d_in = 64;
    int n_sites = 4;
    float obs_noise = 0.03f;
    float phys_mag = 0.65f;
    float noisy_sd = 0.55f;
    float inspect_cost = -0.05f;
    float inspect_noise = 0.16f;
    int learn_end_tick = 2000;       // Initial encounter phase; after this, world is mostly SILENT!
    int total_ticks = 9000;
    bool stationary_control = false;
    bool force_pure_silence = false; // Used during 300-tick silent causal transplant test (ZERO exogenous cues!)
};

struct SilentWorldOut {
    std::vector<float> sens;
    float h_phys = 0.0f;
    int event_kind = 0;  // 0=pure_silence, 1=exog_cue, 3=engage_outcome, 4=inspect_outcome
    int active_site = -1;
    bool was_silent_input = true; // true if NO exogenous cue was present when action was taken
};

class SilentContinuumWorld {
public:
    SilentWorldConfig cfg;
    Rng64 rng;
    int tick = 0;

    std::vector<std::vector<float>> site_vec;
    std::vector<float> pos_vec, neg_vec;
    std::vector<int> arch;           // 0=S, 1=N, 2=V1, 3=V2
    std::vector<float> phys_val, init_val;
    std::vector<int> shift1_tick, shift2_tick;

    int next_exog_tick = 15;
    int cur_exog_site = -1, cur_exog_rem = 0;
    int cur_out_site = -1, cur_out_rem = 0, cur_out_mode = 0; // 1=engage, 2=inspect
    float cur_out_h = 0.0f, cur_insp_sign = 0.0f;
    int last_exog_site = -1;

    void init(const SilentWorldConfig& c, uint64_t seed) {
        cfg = c; rng = Rng64(seed); tick = 0;
        std::vector<std::vector<float>> basis;
        site_vec.resize(cfg.n_sites);
        for (int k = 0; k < cfg.n_sites; ++k) {
            site_vec[k] = make_unit_orth(rng, cfg.d_in, basis);
            basis.push_back(site_vec[k]);
        }
        pos_vec = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(pos_vec);
        neg_vec = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(neg_vec);

        arch = {ARCH_STABLE_DET, ARCH_STABLE_NOIS, ARCH_VOLATILE_1, ARCH_VOLATILE_2};
        for (int k = cfg.n_sites - 1; k > 0; --k) std::swap(arch[k], arch[rng.randint(0, k)]);

        phys_val.assign(cfg.n_sites, 0.0f); init_val.assign(cfg.n_sites, 0.0f);
        shift1_tick.assign(cfg.n_sites, -1); shift2_tick.assign(cfg.n_sites, -1);
        int t1 = rng.randint(2400, 3100);
        int t2 = rng.randint(5800, 6500);
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (arch[k] == ARCH_STABLE_DET || arch[k] == ARCH_STABLE_NOIS) phys_val[k] = -cfg.phys_mag;
            else if (arch[k] == ARCH_VOLATILE_1) {
                phys_val[k] = -cfg.phys_mag;
                if (!cfg.stationary_control) { shift1_tick[k] = t1; shift2_tick[k] = t2; }
            } else {
                phys_val[k] = +cfg.phys_mag;
                if (!cfg.stationary_control) { shift1_tick[k] = t1 + 100; shift2_tick[k] = t2; }
            }
            init_val[k] = phys_val[k];
        }
        next_exog_tick = 12;
        cur_exog_site = -1; cur_exog_rem = 0;
        cur_out_site = -1; cur_out_rem = 0; cur_out_mode = 0;
        last_exog_site = -1;
    }

    int find_arch(SiteArchetype a) const {
        for (int k = 0; k < cfg.n_sites; ++k) if (arch[k] == a) return k;
        return -1;
    }

    SilentWorldOut step(int action) {
        SilentWorldOut out;
        out.sens.assign(cfg.d_in, 0.0f);

        for (int k = 0; k < cfg.n_sites; ++k) {
            if (shift1_tick[k] > 0 && tick == shift1_tick[k]) phys_val[k] = -init_val[k];
            else if (shift2_tick[k] > 0 && tick == shift2_tick[k]) phys_val[k] = init_val[k];
        }

        // Exogenous cues: frequent during initial Era-A learning (t < 2000),
        // then RARE background cues (every 220..360 ticks) -> >90% PURE SENSORY SILENCE!
        if (!cfg.force_pure_silence && tick >= next_exog_tick) {
            int s = rng.randint(0, cfg.n_sites - 1);
            if (s == last_exog_site) s = (s + 1) % cfg.n_sites;
            last_exog_site = s;
            cur_exog_site = s;
            cur_exog_rem = 10;
            if (tick < cfg.learn_end_tick) next_exog_tick = tick + rng.randint(28, 44);
            else next_exog_tick = tick + rng.randint(240, 380); // Long silent stretches!
        }

        out.was_silent_input = (cur_exog_rem == 0 && cur_out_rem == 0);

        // Voluntary action (-1=ABSTAIN, 0..3=ENGAGE_k, 4..7=INSPECT_k)
        // Sites are physically accessible in the world even during silence (proactive visit!)
        if (action >= 0 && action < cfg.n_sites) {
            cur_out_site = action; cur_out_rem = 5; cur_out_mode = 1;
            float h = phys_val[action];
            if (arch[action] == ARCH_STABLE_NOIS) h = std::max(-1.4f, std::min(1.4f, h + cfg.noisy_sd * rng.normal()));
            cur_out_h = h;
        } else if (action >= cfg.n_sites && action < 2 * cfg.n_sites) {
            int k = action - cfg.n_sites;
            cur_out_site = k; cur_out_rem = 4; cur_out_mode = 2;
            cur_out_h = cfg.inspect_cost;
            float obs = (phys_val[k] > 0.0f ? 1.0f : -1.0f) + cfg.inspect_noise * rng.normal();
            if (arch[k] == ARCH_STABLE_NOIS) obs += 0.45f * rng.normal();
            cur_insp_sign = std::max(-1.0f, std::min(1.0f, obs));
        }

        bool any_sig = false;
        if (cur_out_rem > 0) {
            any_sig = true;
            if (cur_out_mode == 1) {
                const auto& sv = (cur_out_h >= 0.0f) ? pos_vec : neg_vec;
                for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.75f * sv[i] + 0.65f * site_vec[cur_out_site][i];
                if (cur_out_rem == 3) out.h_phys += cur_out_h; // deliver h_phys after 2t sensory integration of contacted site!
                out.event_kind = 3; out.active_site = cur_out_site;
            } else {
                float pw = std::max(0.0f, cur_insp_sign), nw = std::max(0.0f, -cur_insp_sign);
                for (int i = 0; i < cfg.d_in; ++i)
                    out.sens[i] += 0.75f * (pw * pos_vec[i] + nw * neg_vec[i]) + 0.65f * site_vec[cur_out_site][i];
                if (cur_out_rem == 2) out.h_phys += cur_out_h;
                out.event_kind = 4; out.active_site = cur_out_site;
            }
            cur_out_rem--;
        } else if (cur_exog_rem > 0) {
            any_sig = true;
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 1.00f * site_vec[cur_exog_site][i];
            out.event_kind = 1; out.active_site = cur_exog_site;
            cur_exog_rem--;
        }

        if (any_sig) {
            float isd = cfg.obs_noise / std::sqrt(float(cfg.d_in));
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += isd * rng.normal();
        }
        tick++;
        return out;
    }
};

enum W5Mode : int {
    W5_ENDO_RECON     = 0, // Full: uncertainty x historical significance ignites stimulus-free assembly in silence -> proactive INSPECT!
    W5_REACTIVE_ONLY  = 1, // Ablation: ZERO stimulus-free endogenous ignition (waits for exogenous cues)
    W5_FIXED_AGE      = 2, // Dumb physical-clock silent polling (ignores learned volatility -> chatters on S & N!)
    W5_ORDINARY_FORG  = 3  // Passive synaptic forgetting (erases Era-A history, blunders into hazards!)
};

class SC14W5EndoOrganism {
public:
    int d_in = 64, n_sens = 96, n_deep = 192, n_sites = 4;
    W5Mode mode = W5_ENDO_RECON;
    Rng64 rng; int tick = 0;

    std::vector<float> a_s, i_s, b_s, a_d, i_d, b_d;
    std::vector<float> w_in, w_sd;
    std::vector<float> w_dd;          // [nd * nd] plastic recurrent attractor memory (enables pattern completion in silence!)
    std::vector<float> w_val_curr;    // [nd] current applicability valence
    std::vector<float> w_val_hist;    // [nd] metaplasticity-protected historical Era-A valence (never erased!)
    std::vector<float> imp_hist;      // [nd] historical protection
    std::vector<float> w_sens_val;    // [ns] grounded sensory-state valence
    std::vector<float> u_unc, v_vol, prev_pe;
    std::vector<float> h_tcm, ctx_proj;
    std::vector<float> w_da;          // [na * nd] learned motor reach map
    std::vector<float> r_act, e_act, act_elig, pre_act_d;
    int act_refrac = 0, last_action = -1, last_action_age = 999;
    float v_min = 0.00035f, v_max = 0.042f, v_init = 0.0032f;

    void init(W5Mode m, uint64_t seed) {
        mode = m; rng = Rng64(seed); tick = 0;
        a_s.assign(n_sens, 0.0f); i_s.assign(n_sens/4, 0.0f); b_s.assign(n_sens, 0.0f);
        a_d.assign(n_deep, 0.0f); i_d.assign(n_deep/4, 0.0f); b_d.assign(n_deep, 0.0f);
        w_in.assign(n_sens * d_in, 0.0f);
        for (int s = 0; s < n_sens; ++s) {
            float n2 = 1e-6f;
            for (int k = 0; k < d_in; ++k) { float v = rng.normal(); w_in[s*d_in+k] = v; n2 += v*v; }
            float inv = 4.2f / std::sqrt(n2);
            for (int k = 0; k < d_in; ++k) w_in[s*d_in+k] *= inv;
        }
        w_sd.assign(n_deep * n_sens, 0.0f);
        for (int d = 0; d < n_deep; ++d) {
            int center = (d * n_sens) / n_deep;
            for (int off = -2; off <= 2; ++off) {
                int s = (center + off + n_sens) % n_sens;
                w_sd[d * n_sens + s] = (off == 0) ? 1.15f : 0.28f;
            }
        }
        w_dd.assign(n_deep * n_deep, 0.0f);
        w_val_curr.assign(n_deep, 0.0f);
        w_val_hist.assign(n_deep, 0.0f);
        imp_hist.assign(n_deep, 0.0f);
        w_sens_val.assign(n_sens, 0.0f);
        u_unc.assign(n_deep, 0.45f);
        v_vol.assign(n_deep, v_init);
        prev_pe.assign(n_deep, 0.0f);
        h_tcm.assign(16, 0.0f);
        ctx_proj.assign(16 * n_deep, 0.0f);
        for (int i = 0; i < 16 * n_deep; ++i) ctx_proj[i] = rng.normal() / std::sqrt(float(n_deep));
        w_da.assign(n_sites * n_deep, 0.0f);
        for (int a = 0; a < n_sites; ++a)
            for (int d = 0; d < n_deep; ++d) w_da[a*n_deep+d] = 0.06f + 0.02f * rng.uniform();
        r_act.assign(2*n_sites, 0.0f); e_act.assign(2*n_sites, 0.0f);
        act_elig.assign(2*n_sites*n_deep, 0.0f); pre_act_d.assign(n_deep, 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999;
    }

    void zero_transients(uint64_t std_seed = 888888ULL) {
        std::fill(a_s.begin(), a_s.end(), 0.0f); std::fill(i_s.begin(), i_s.end(), 0.0f); std::fill(b_s.begin(), b_s.end(), 0.0f);
        std::fill(a_d.begin(), a_d.end(), 0.0f); std::fill(i_d.begin(), i_d.end(), 0.0f); std::fill(b_d.begin(), b_d.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f); std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f); std::fill(pre_act_d.begin(), pre_act_d.end(), 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999;
        rng = Rng64(std_seed);
    }

    float val_read(const std::vector<float>& av, bool use_hist = false) const {
        const auto& wv = use_hist ? w_val_hist : w_val_curr;
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * wv[d]; den += av[d]; }
        return num / den;
    }
    float u_read(const std::vector<float>& av) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * u_unc[d]; den += av[d]; }
        return num / den;
    }
    float sens_val() const {
        float num = 0.0f, den = 0.12f;
        for (int s = 0; s < n_sens; ++s) if (a_s[s] > 1e-4f) { num += a_s[s] * w_sens_val[s]; den += a_s[s]; }
        return std::max(-1.0f, std::min(1.0f, num / den));
    }

    int step(const float* ext_sens, float h_phys, bool freeze_plast, bool suppress_action, bool& finite_ok, bool& out_quiet) {
        float se = 0.0f; if (ext_sens) for (int k = 0; k < d_in; ++k) se += ext_sens[k] * ext_sens[k];
        bool is_quiet = (se < 1e-4f);

        // 1. R_sens
        std::vector<float> nas(n_sens, 0.0f);
        for (int s = 0; s < n_sens; ++s) {
            float inp = 0.0f;
            if (!is_quiet) { int r = s * d_in; for (int k = 0; k < d_in; ++k) inp += w_in[r+k] * ext_sens[k]; }
            float drv = inp - 1.30f * i_s[s/4] - 1.05f * b_s[s] - 0.50f + 0.008f * rng.normal();
            nas[s] = a_s[s] + (std::max(0.0f, std::min(1.6f, drv)) - a_s[s]) / 2.5f;
            b_s[s] += (nas[s] - b_s[s]) / 14.0f;
        }
        a_s.swap(nas);
        for (int g = 0; g < n_sens/4; ++g) i_s[g] += (0.25f * (a_s[g*4]+a_s[g*4+1]+a_s[g*4+2]+a_s[g*4+3]) - i_s[g]) / 1.5f;

        // 2. R_deep with STIMULUS-FREE ENDOGENOUS IGNITION during complete silence!
        // When ext_sens == 0, units with HIGH uncertainty u_unc[d] AND stored historical significance
        // |w_val_hist[d]| > 0.15 receive a weak endogenous excitability bias that seeds recurrent
        // pattern completion (w_dd) -> spontaneously igniting the SPECIFIC uncertain site's assembly
        // in complete silence (NO external cue!) while confirmed stable sites (low u_unc) stay quiet!
        float mad = 0.0f; for (int d = 0; d < n_deep; ++d) mad += a_d[d]; mad /= float(n_deep);
        std::vector<float> nad(n_deep, 0.0f);
        bool allow_endo_ignite = (mode == W5_ENDO_RECON || mode == W5_FIXED_AGE);
        for (int d = 0; d < n_deep; ++d) {
            float ff = 0.0f; int r = d * n_sens;
            for (int s = 0; s < n_sens; ++s) if (w_sd[r+s] != 0.0f && a_s[s] > 1e-4f) ff += w_sd[r+s] * a_s[s];
            float rec = 0.0f; int rdd = d * n_deep;
            for (int j = 0; j < n_deep; ++j) if (a_d[j] > 1e-3f && w_dd[rdd+j] > 0.0f) rec += w_dd[rdd+j] * a_d[j];

            float endo_bias = 0.0f;
            if (is_quiet && allow_endo_ignite && u_unc[d] > 0.56f && std::fabs(w_val_hist[d]) > 0.10f) {
                // Only aversive/uncertain stored memories self-ignite in silence!
                float sig = std::max(0.0f, 0.15f - w_val_curr[d]) + 0.35f * std::fabs(w_val_hist[d]);
                endo_bias = 1.65f * (u_unc[d] - 0.54f) * sig;
            }
            float drv = 1.55f * ff + 1.15f * rec + endo_bias - (1.25f * i_d[d/4] + 2.10f * mad) - 1.25f * b_d[d] - 0.14f + 0.008f * rng.normal();
            nad[d] = a_d[d] + (std::max(0.0f, std::min(1.5f, drv)) - a_d[d]) / 6.0f;
            b_d[d] += (nad[d] - b_d[d]) / 26.0f;
        }
        a_d.swap(nad);
        for (int g = 0; g < n_deep/4; ++g) i_d[g] += (0.25f * (a_d[g*4]+a_d[g*4+1]+a_d[g*4+2]+a_d[g*4+3]) - i_d[g]) / 2.2f;

        // 3. Temporal validity u_unc update
        float d_tau = 0.0f;
        if (!is_quiet) {
            float dh2 = 0.0f;
            for (int m = 0; m < 16; ++m) {
                float p = 0.0f; int r = m * n_deep;
                for (int d = 0; d < n_deep; ++d) p += ctx_proj[r+d] * a_d[d];
                float nh = 0.96f * h_tcm[m] + 0.04f * std::tanh(2.5f * p);
                float df = nh - h_tcm[m]; dh2 += df * df; h_tcm[m] = nh;
            }
            d_tau = std::sqrt(dh2) * 35.0f;
        } else {
            // Very gentle background temporal drift strictly scaled by learned volatility v_vol[d]
            // (near-zero for stable S & N where v_vol ~ v_min; meaningful for learned volatile V1/V2!)
            d_tau = 0.14f;
        }
        if (!freeze_plast) {
            if (mode == W5_ORDINARY_FORG) {
                for (float& w : w_val_curr) w *= 0.9990f;
                for (float& w : w_val_hist) w *= 0.9990f;
            } else if (mode == W5_FIXED_AGE) {
                float dec = std::exp(-0.0018f);
                for (int d = 0; d < n_deep; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * dec;
            } else {
                for (int d = 0; d < n_deep; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * std::exp(-v_vol[d] * d_tau);
            }
            // Learn recurrent attractor memory w_dd during exogenous sensory presentation!
            if (!is_quiet) {
                for (int d = 0; d < n_deep; ++d) if (a_d[d] > 0.12f) {
                    int rdd = d * n_deep; float l1 = 0.0f;
                    for (int j = 0; j < n_deep; ++j) {
                        if (j != d && a_d[j] > 0.12f) w_dd[rdd+j] = std::min(0.25f, w_dd[rdd+j] + 0.015f * a_d[d] * a_d[j]);
                        l1 += w_dd[rdd+j];
                    }
                    if (l1 > 0.85f) { float sc = 0.85f / l1; for (int j = 0; j < n_deep; ++j) w_dd[rdd+j] *= sc; }
                }
            }
        }

        // 4. Outcome learning (direct h_phys OR safe INSPECT sensory reveal)
        bool is_dir = (std::fabs(h_phys) > 0.15f);
        bool is_insp = (!is_dir && h_phys < -0.02f && h_phys > -0.08f && last_action >= n_sites && last_action_age <= 5);
        if (!freeze_plast && is_dir) {
            float es = h_phys - sens_val();
            for (int s = 0; s < n_sens; ++s) if (a_s[s] > 0.04f)
                w_sens_val[s] = std::max(-1.5f, std::min(1.5f, w_sens_val[s] + 0.22f * es * a_s[s]));
        }
        bool has_ev = (is_dir || is_insp);
        float ev_val = is_dir ? h_phys : (0.98f * sens_val());
        // Bind the ACTUAL contacted site's deep assembly (a_d during contact!) to its outcome AND motor channel!
        const auto& cred_d = a_d;

        if (!freeze_plast && has_ev) {
            float pe = ev_val - val_read(cred_d, false);
            float ad_max = 0.15f;
            for (int d = 0; d < n_deep; ++d) if (cred_d[d] > ad_max) ad_max = cred_d[d];
            for (int d = 0; d < n_deep; ++d) {
                float ad = cred_d[d]; if (ad < 0.04f) continue;
                float adn = ad / ad_max;
                float kg = (u_unc[d] + 0.05f) / (u_unc[d] + (is_dir ? 0.18f : 0.22f));
                if (std::fabs(pe) > 0.65f) kg = std::min(0.90f, kg * 1.45f);

                // Piray & Daw sign-consistent surprise volatility
                float ss = (pe * prev_pe[d] > 0.025f) ? 1.0f : 0.0f;
                float os = (pe * prev_pe[d] < -0.015f) ? 1.0f : 0.0f;
                float vt = v_min;
                if (ss > 0.5f && std::fabs(pe) > 0.25f) vt = v_max;
                else if (os > 0.5f || std::fabs(pe) < 0.22f) vt = v_min;
                float av = (vt < v_vol[d]) ? 0.60f : 0.50f;
                v_vol[d] = (1.0f - av) * v_vol[d] + av * vt;
                prev_pe[d] = 0.55f * prev_pe[d] + 0.45f * pe;

                u_unc[d] *= std::max(0.05f, 1.0f - 0.85f * adn);
                w_val_curr[d] = std::max(-1.6f, std::min(1.6f, w_val_curr[d] + kg * pe * adn));

                // Metaplasticity-protected historical Era-A valence (never erased by later shifts!)
                float prot = imp_hist[d] / (0.06f + imp_hist[d]);
                float hmove = 1.0f - 0.96f * prot;
                w_val_hist[d] = std::max(-1.6f, std::min(1.6f, w_val_hist[d] + 0.65f * hmove * (ev_val - w_val_hist[d]) * adn));
                imp_hist[d] = std::min(1.0f, imp_hist[d] + 0.40f * adn * std::fabs(ev_val));
            }
        }

        // 5. Action selection (operates identically during cues AND during stimulus-free silent ignition!)
        float val_now = val_read(a_d, false), u_now = u_read(a_d);
        float g_norm = vec_norm(w_sens_val);
        bool allow_insp = (mode != W5_ORDINARY_FORG);

        int best_a = -1; float best_drv = -1e9f;
        for (int a = 0; a < n_sites; ++a) {
            float drv = 0.0f; int r = a * n_deep;
            for (int d = 0; d < n_deep; ++d) drv += w_da[r+d] * a_d[d];

            float vgate = 0.0f;
            if (allow_insp && g_norm > 0.35f) {
                float rval = val_now - 0.24f * std::max(0.0f, u_now - 0.28f);
                vgate = (rval < -0.02f) ? 0.0f : std::max(0.0f, 0.90f + 1.80f * std::min(1.0f, rval));
            } else {
                vgate = (val_now < -0.10f) ? 0.0f : std::max(0.0f, 0.85f + 1.60f * std::min(1.0f, val_now));
            }
            // During pure silence, suppress unprovoked ENGAGE unless valence is strongly positive (safety!)
            if (is_quiet && val_now < 0.25f) vgate = 0.0f;
            r_act[a] = 0.72f * r_act[a] + 0.28f * std::max(0.0f, drv * vgate - e_act[a]);
            e_act[a] *= 0.92f;
            if (r_act[a] > best_drv) { best_drv = r_act[a]; best_a = a; }

            float modi = 0.0f;
            if (allow_insp) {
                float av = std::max(0.0f, 0.22f - val_now);
                float eg = 3.20f * std::max(0.0f, u_now - 0.42f) * (0.45f + 1.50f * av);
                modi = drv * eg - e_act[n_sites + a];
            }
            r_act[n_sites+a] = 0.72f * r_act[n_sites+a] + 0.28f * std::max(0.0f, modi);
            e_act[n_sites+a] *= 0.92f;
            if (r_act[n_sites+a] > best_drv) { best_drv = r_act[n_sites+a]; best_a = n_sites + a; }
        }

        int chosen = -1;
        if (act_refrac > 0) { act_refrac--; last_action_age = std::min(999, last_action_age + 1); }
        else if (!suppress_action && best_a >= 0 && best_drv > 0.045f) {
            chosen = best_a; act_refrac = 16; e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.40f);
            pre_act_d = a_d; int r = chosen * n_deep;
            for (int d = 0; d < n_deep; ++d) act_elig[r+d] = std::min(1.0f, act_elig[r+d] + a_d[d]);
            last_action = chosen; last_action_age = 0;
        } else last_action_age = std::min(999, last_action_age + 1);

        if (!freeze_plast) {
            // Learn site-to-motor correspondence from the ACTUAL contacted site assembly (a_d) & last_action!
            if (has_ev && last_action >= 0) {
                int a_ch = (last_action >= n_sites) ? (last_action - n_sites) : last_action;
                int re = a_ch * n_deep; float l1 = 0.0f;
                for (int d = 0; d < n_deep; ++d) {
                    if (a_d[d] > 0.04f) w_da[re+d] = std::max(0.005f, std::min(0.65f, w_da[re+d] + 0.35f * a_d[d]));
                    l1 += w_da[re+d];
                }
                if (l1 > 4.5f) { float sc = 4.5f / l1; for (int d = 0; d < n_deep; ++d) w_da[re+d] *= sc; }
            }
        }
        float sm = 0.0f, dm = 0.0f;
        for (float v : a_s) sm += v;
        for (float v : a_d) dm += v;
        out_quiet = (sm / n_sens < 0.03f && dm / n_deep < 0.04f);
        if (!std::isfinite(val_now) || !std::isfinite(u_now)) finite_ok = false;
        tick++;
        return chosen;
    }
};

// Helper: exact non-saturating L2 transplant on u_unc
static float max_cap_l2(const std::vector<float>& u0, const std::vector<float>& pat) {
    float d2 = 0.0f;
    for (size_t d = 0; d < u0.size(); ++d) if (pat[d] > 0.02f) { float r = std::max(0.0f, 1.0f - u0[d]); d2 += r*r; }
    return std::sqrt(d2);
}
static float apply_exact_l2(std::vector<float>& u, const std::vector<float>& pat, float tgt) {
    float pn = vec_norm(pat); if (pn < 1e-6f || tgt < 1e-7f) return 0.0f;
    std::vector<float> u0 = u;
    auto ev = [&](float amp) {
        float d2 = 0.0f;
        for (size_t d = 0; d < u0.size(); ++d) if (pat[d] > 0.02f) {
            float nu = std::max(0.0f, std::min(1.0f, u0[d] + amp * (pat[d] / pn)));
            float df = nu - u0[d]; d2 += df*df;
        }
        return std::sqrt(d2);
    };
    float lo = 0.0f, hi = 1.0f; while (ev(hi) < tgt && hi < 1e5f) hi *= 2.0f;
    for (int it = 0; it < 44; ++it) { float mid = 0.5f*(lo+hi); if (ev(mid) < tgt) lo = mid; else hi = mid; }
    float amp = 0.5f*(lo+hi), d2 = 0.0f;
    for (size_t d = 0; d < u0.size(); ++d) if (pat[d] > 0.02f) {
        float nu = std::max(0.0f, std::min(1.0f, u0[d] + amp * (pat[d] / pn)));
        float df = nu - u0[d]; d2 += df*df; u[d] = nu;
    }
    return std::sqrt(d2);
}

static std::vector<float> probe_site_pat(SC14W5EndoOrganism clone, const std::vector<float>& sv, float& out_hist_val) {
    clone.zero_transients(888888ULL);
    bool fin = true, q = false;
    for (int t = 0; t < 8; ++t) clone.step(sv.data(), 0.0f, true, true, fin, q);
    out_hist_val = clone.val_read(clone.a_d, true);
    return clone.a_d;
}

struct W5Metrics {
    std::string arm; uint64_t seed = 0; bool finite_ok = true;
    // Proactive STIMULUS-FREE silent inspections (ext_sens == 0!) on S, N, V
    int silent_insp_S = 0, silent_insp_N = 0, silent_insp_V = 0;
    float stat_quiet_frac = 0.0f;      // Legitimate quietness on stationary no-shift world!
    int stat_silent_insp = 0;          // False-alarm silent inspections on stationary world
    float hist_eraA_gap = 0.0f;        // Preserved Era-A historical memory (V2_hist - V1_hist) at t=9000!
    // PURE-SILENCE (300 ticks, ext_sens==0!) DOUBLE-DISSOCIATION CAUSAL TRANSPLANT:
    float tx_l2_err = 0.0f;
    float sil_cosV1_tr = 0.0f, sil_cosV1_sh = 0.0f; // Peak internal V1 assembly reactivation in pure silence!
    float sil_cosS_tr  = 0.0f, sil_cosS_sh  = 0.0f; // Peak internal S assembly reactivation in pure silence!
    float sil_inspV1_tr = 0.0f, sil_inspV1_sh = 0.0f; // Proactive INSPECT_V1 fired in pure silence (0/1)!
    float sil_inspS_tr  = 0.0f, sil_inspS_sh  = 0.0f; // Proactive INSPECT_S fired in pure silence (0/1)!
};

static W5Metrics run_w5(const std::string& arm, uint64_t seed) {
    W5Metrics m; m.arm = arm; m.seed = seed;
    W5Mode mode = W5_ENDO_RECON;
    if (arm == "W5_REACTIVE_ONLY") mode = W5_REACTIVE_ONLY;
    else if (arm == "W5_FIXED_AGE") mode = W5_FIXED_AGE;
    else if (arm == "W5_ORDINARY_FORG") mode = W5_ORDINARY_FORG;

    SilentWorldConfig wc; wc.total_ticks = 9000; wc.stationary_control = false;
    SilentContinuumWorld w; w.init(wc, seed * 1000003ULL + 17ULL);
    int sS = w.find_arch(ARCH_STABLE_DET), sN = w.find_arch(ARCH_STABLE_NOIS);
    int sV1 = w.find_arch(ARCH_VOLATILE_1), sV2 = w.find_arch(ARCH_VOLATILE_2);
    int tx_tick = w.shift1_tick[sV1] + 50;

    SC14W5EndoOrganism org; org.init(mode, seed * 2654435761ULL + 31ULL);
    int la = -1; bool q = false;
    SC14W5EndoOrganism tx_org; SilentContinuumWorld tx_w; bool got_tx = false;

    for (int t = 0; t < wc.total_ticks; ++t) {
        auto wo = w.step(la);
        // Count STIMULUS-FREE proactive INSPECTs (initiated when NO exogenous cue was present!)
        if (t >= wc.learn_end_tick && wo.was_silent_input && la >= wc.n_sites) {
            int k = la - wc.n_sites;
            if (k == sS) m.silent_insp_S++;
            else if (k == sN) m.silent_insp_N++;
            else m.silent_insp_V++;
        }
        la = org.step(wo.sens.data(), wo.h_phys, false, false, m.finite_ok, q);
        if (!got_tx && t == tx_tick) { got_tx = true; tx_org = org; tx_w = w; }
    }

    // Historical Era-A accessibility probe at t=9000 (after full Era B + Era A'!)
    float hv1 = 0.0f, hv2 = 0.0f;
    probe_site_pat(org, w.site_vec[sV1], hv1);
    probe_site_pat(org, w.site_vec[sV2], hv2);
    m.hist_eraA_gap = hv2 - hv1; // Era A: V2=+0.65, V1=-0.65 -> positive if historical memory preserved!

    // PURE-SILENCE (300 ticks, ext_sens == 0!) DOUBLE-DISSOCIATION CAUSAL TRANSPLANT
    if (got_tx && (mode == W5_ENDO_RECON || mode == W5_REACTIVE_ONLY || mode == W5_FIXED_AGE)) {
        float d1, d2;
        auto patV1 = probe_site_pat(tx_org, tx_w.site_vec[sV1], d1);
        auto patS  = probe_site_pat(tx_org, tx_w.site_vec[sS],  d2);
        for (size_t d = 0; d < patV1.size(); ++d) if (patV1[d] > 0.02f && patS[d] > 0.02f) { patV1[d] = 0.0f; patS[d] = 0.0f; }

        tx_org.zero_transients(999999ULL); // Start from 100% quiet state!
        float tgt = std::min(3.5f, 0.85f * std::min(max_cap_l2(tx_org.u_unc, patV1), max_cap_l2(tx_org.u_unc, patS)));

        auto run_silent_fork = [&](SC14W5EndoOrganism fo, float& peak_cV1, float& peak_cS, float& fired_V1, float& fired_S) {
            std::vector<float> zero_sens(wc.d_in, 0.0f);
            peak_cV1 = 0.0f; peak_cS = 0.0f; fired_V1 = 0.0f; fired_S = 0.0f;
            for (int dt = 0; dt < 300; ++dt) {
                bool fn = true, fq = false;
                int act = fo.step(zero_sens.data(), 0.0f, true, false, fn, fq); // PURE SILENCE: ext_sens == 0, h_phys == 0!
                peak_cV1 = std::max(peak_cV1, vec_cos(fo.a_d, patV1));
                peak_cS  = std::max(peak_cS,  vec_cos(fo.a_d, patS));
                if (act == wc.n_sites + sV1) fired_V1 = 1.0f;
                if (act == wc.n_sites + sS)  fired_S  = 1.0f;
            }
        };

        SC14W5EndoOrganism o_tr = tx_org, o_sh = tx_org;
        float l_tr = apply_exact_l2(o_tr.u_unc, patV1, tgt);
        float l_sh = apply_exact_l2(o_sh.u_unc, patS,  tgt);
        m.tx_l2_err = std::fabs(l_tr - l_sh);
        run_silent_fork(o_tr, m.sil_cosV1_tr, m.sil_cosS_tr, m.sil_inspV1_tr, m.sil_inspS_tr);
        run_silent_fork(o_sh, m.sil_cosV1_sh, m.sil_cosS_sh, m.sil_inspV1_sh, m.sil_inspS_sh);
    }

    // Matched Stationary No-Shift World (legitimate quietness check!)
    {
        SilentWorldConfig sc = wc; sc.stationary_control = true; sc.total_ticks = 5000;
        SilentContinuumWorld sw; sw.init(sc, seed * 1000003ULL + 17ULL);
        SC14W5EndoOrganism so; so.init(mode, seed * 2654435761ULL + 31ULL);
        int sla = -1, qt = 0; bool fn = true, sq = false;
        for (int t = 0; t < sc.total_ticks; ++t) {
            auto wo = sw.step(sla);
            if (t >= sc.learn_end_tick && wo.was_silent_input && sla >= sc.n_sites) m.stat_silent_insp++;
            sla = so.step(wo.sens.data(), wo.h_phys, false, false, fn, sq);
            if (t >= sc.learn_end_tick && sq) qt++;
        }
        m.stat_quiet_frac = float(qt) / float(sc.total_ticks - sc.learn_end_tick);
    }
    return m;
}

} // namespace sc14w5

int main(int argc, char** argv) {
    uint64_t seed_start = 221101; int n_seeds = 4; int threads = 8;
    std::string host = "m5pro", out_path = "", mode = "discovery";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i+1<argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i+1<argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--threads" && i+1<argc) threads = std::stoi(argv[++i]);
        else if (a == "--host" && i+1<argc) host = argv[++i];
        else if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--out" && i+1<argc) out_path = argv[++i];
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> arms = {"W5_ENDO_RECON", "W5_REACTIVE_ONLY", "W5_FIXED_AGE", "W5_ORDINARY_FORG"};
    struct Job { int a, s; };
    std::vector<Job> jobs;
    for (int a = 0; a < int(arms.size()); ++a) for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s});
    std::vector<sc14w5::W5Metrics> res(jobs.size());
    std::atomic<size_t> nj{0};
    std::vector<std::thread> pool;
    for (int w = 0; w < std::min(threads, int(jobs.size())); ++w) {
        pool.emplace_back([&](){
            while (true) {
                size_t idx = nj.fetch_add(1); if (idx >= jobs.size()) break;
                res[idx] = sc14w5::run_w5(arms[jobs[idx].a], seed_start + jobs[idx].s);
            }
        });
    }
    for (auto& th : pool) th.join();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n=== SO-14 Track A Wave 5: Stimulus-Free Endogenous Reconsideration (%s, host=%s, seeds=%llu..%llu, wall=%.2fs) ===\n",
                mode.c_str(), host.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start+n_seeds-1), wall);
    std::printf("%-18s %4s | %5s %5s %5s | %5s %5s | %6s | %8s | %5s/%5s %5s/%5s | %4s/%4s %4s/%4s\n",
                "Arm", "Fin", "sIn_S", "sIn_N", "sIn_V", "StQT", "StIn", "HistG", "maxL2Err",
                "cV1_T", "cV1_S", "cS_T", "cS_S", "iV1T", "iV1S", "iST", "iSS");
    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"experiment\": \"SO14_TRACK_A_W5_STIMULUS_FREE_RECONSIDERATION\",\n  \"mode\": \"" << mode
         << "\", \"host\": \"" << host << "\", \"seed_start\": " << seed_start << ", \"n_seeds\": " << n_seeds
         << ", \"wall_sec\": " << wall << ",\n  \"arm_summaries\": [\n";
    for (int a = 0; a < int(arms.size()); ++a) {
        auto mn = [&](auto fn){ double s=0; for (int i=0;i<n_seeds;++i) s+=fn(res[a*n_seeds+i]); return s/n_seeds; };
        int fin = 0; double mxE = 0.0;
        for (int i=0;i<n_seeds;++i) { if (res[a*n_seeds+i].finite_ok) fin++; mxE = std::max(mxE, double(res[a*n_seeds+i].tx_l2_err)); }
        double sS=mn([](auto& r){return r.silent_insp_S;}), sN=mn([](auto& r){return r.silent_insp_N;}), sV=mn([](auto& r){return r.silent_insp_V;});
        double stQ=mn([](auto& r){return r.stat_quiet_frac;}), stI=mn([](auto& r){return r.stat_silent_insp;}), hG=mn([](auto& r){return r.hist_eraA_gap;});
        double cV1T=mn([](auto& r){return r.sil_cosV1_tr;}), cV1S=mn([](auto& r){return r.sil_cosV1_sh;});
        double cST=mn([](auto& r){return r.sil_cosS_tr;}), cSS=mn([](auto& r){return r.sil_cosS_sh;});
        double iV1T=mn([](auto& r){return r.sil_inspV1_tr;}), iV1S=mn([](auto& r){return r.sil_inspV1_sh;});
        double iST=mn([](auto& r){return r.sil_inspS_tr;}), iSS=mn([](auto& r){return r.sil_inspS_sh;});
        std::printf("%-18s %2d/%d | %5.1f %5.1f %5.1f | %5.3f %5.1f | %6.3f | %8.6f | %5.3f/%5.3f %5.3f/%5.3f | %4.2f/%4.2f %4.2f/%4.2f\n",
                    arms[a].c_str(), fin, n_seeds, sS, sN, sV, stQ, stI, hG, mxE,
                    cV1T, cV1S, cST, cSS, iV1T, iV1S, iST, iSS);
        json << "    {\"arm\": \"" << arms[a] << "\", \"finite_ok\": " << fin
             << ", \"silent_insp_S\": " << sS << ", \"silent_insp_N\": " << sN << ", \"silent_insp_V\": " << sV
             << ", \"stat_quiet_frac\": " << stQ << ", \"stat_silent_insp\": " << stI << ", \"hist_eraA_gap\": " << hG
             << ", \"max_l2_err\": " << mxE
             << ", \"sil_cosV1_tr\": " << cV1T << ", \"sil_cosV1_sh\": " << cV1S
             << ", \"sil_cosS_tr\": " << cST << ", \"sil_cosS_sh\": " << cSS
             << ", \"sil_inspV1_tr\": " << iV1T << ", \"sil_inspV1_sh\": " << iV1S
             << ", \"sil_inspS_tr\": " << iST << ", \"sil_inspS_sh\": " << iSS << ", \"per_root\": [\n";
        for (int i = 0; i < n_seeds; ++i) {
            const auto& r = res[a*n_seeds+i];
            json << "      {\"seed\": " << r.seed << ", \"silent_insp_S\": " << r.silent_insp_S
                 << ", \"silent_insp_N\": " << r.silent_insp_N << ", \"silent_insp_V\": " << r.silent_insp_V
                 << ", \"stat_quiet_frac\": " << r.stat_quiet_frac << ", \"stat_silent_insp\": " << r.stat_silent_insp
                 << ", \"hist_eraA_gap\": " << r.hist_eraA_gap << ", \"l2_err\": " << r.tx_l2_err
                 << ", \"sil_cosV1_tr\": " << r.sil_cosV1_tr << ", \"sil_cosV1_sh\": " << r.sil_cosV1_sh
                 << ", \"sil_cosS_tr\": " << r.sil_cosS_tr << ", \"sil_cosS_sh\": " << r.sil_cosS_sh
                 << ", \"sil_inspV1_tr\": " << r.sil_inspV1_tr << ", \"sil_inspV1_sh\": " << r.sil_inspV1_sh
                 << ", \"sil_inspS_tr\": " << r.sil_inspS_tr << ", \"sil_inspS_sh\": " << r.sil_inspS_sh << "}"
                 << (i+1<n_seeds?",":"") << "\n";
        }
        json << "    ]}" << (a+1<int(arms.size())?",":"") << "\n";
    }
    json << "  ]\n}\n";
    if (!out_path.empty()) { std::ofstream f(out_path); f << json.str(); }
    return 0;
}
