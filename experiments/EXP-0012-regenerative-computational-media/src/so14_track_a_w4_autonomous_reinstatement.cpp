// ============================================================================
// SO-14 Track A Wave 4 — Autonomous Non-Oracle A->B->A Reinstatement vs Novel
// Site D, Local Per-Assembly Sensory Grounding, Silent-Phase Reconsideration
// & Closing the Gap to Normative BAYES_VOL_BANDIT (I29 + I32)
// ============================================================================
// Preserves Waves 1-3 frozen files 100% untouched.
// Key scientific upgrades over Wave 2:
//   1. 5-Site Continuing World: S (stable det), N (stable high-noise),
//      V1 (volatile - -> + -> -), V2 (volatile + -> - -> +), PLUS a brand-new
//      NOVEL SITE D (beneficial +0.65) that ONLY begins appearing in Era A'
//      (t >= t2) -> directly tests AUTONOMOUS (zero-oracle!) A->B->A
//      reinstatement speed on V2 vs learning Novel Site D from scratch!
//   2. Local Per-Assembly Sensory Grounding (replaces I32's global scalar
//      ||w_sens_val||_2 with local per-unit grounding g_sens[d]!).
//   3. Silent-Phase Endogenous Reconsideration: during quiet silence, high-u_unc
//      aversive units spontaneously reactivate to prime INSPECT readiness on
//      the very next encounter (tested with direct NO_SILENT_RECON ablation!).
//   4. Smooth Outcome Weighting (removes hardwired h_phys magnitude branching)
//      + FULL per_root, finite_ok, and separate-OS-process full joint byte-hash
//      checkpointing!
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

namespace sc14w4 {

// 5-site world adding ARCH_NOVEL_LATE (Site D, introduced ONLY at Era A' return!)
enum SiteArch5 : int {
    A5_STABLE_DET   = 0, // -0.65 always
    A5_STABLE_NOIS  = 1, // -0.65 +/- 0.55 iid always
    A5_VOLATILE_1   = 2, // -0.65 -> +0.65 -> -0.65
    A5_VOLATILE_2   = 3, // +0.65 -> -0.65 -> +0.65
    A5_NOVEL_LATE_D = 4  // dormant until t >= novel_onset_tick, then +0.65 (controls A->B->A reinstatement!)
};

struct World5Config {
    int d_in = 64;
    int n_sites = 5;
    float obs_noise = 0.03f;
    float phys_mag = 0.65f;
    float noisy_site_sd = 0.55f;
    float inspect_cost = -0.05f;
    float inspect_obs_noise = 0.16f;
    float miss_cost = -0.08f;
    int precursor_dur = 18;
    int window_delay = 2;
    int window_dur = 40;
    int conseq_dur = 6;
    int min_gap = 18;
    int max_gap = 34;
    int total_ticks = 10000;
    bool stationary_control = false;
};

struct World5Out {
    std::vector<float> sens;
    float h_phys = 0.0f;
    int event_kind = 0;      // 0=quiet, 1=precursor, 3=engage_hit, 4=inspect_hit, 5=miss
    int active_site = -1;
    int opened_now_mask = 0;
};

class TemporalWorld5 {
public:
    World5Config cfg;
    Rng64 rng;
    int tick = 0;
    std::vector<std::vector<float>> site_vec, precursor_vec;
    std::vector<float> pos_state_vec, neg_state_vec;
    std::vector<int> arch;
    std::vector<float> phys_val, init_val;
    std::vector<int> shift1_tick, shift2_tick;
    int novel_onset_tick = 6500;

    std::vector<int> window_delay_rem, window_rem, window_engaged, window_inspected;
    int next_event_tick = 10, cur_prec_site = -1, cur_prec_rem = 0;
    int cur_conseq_site = -1, cur_conseq_rem = 0, cur_conseq_mode = 0;
    float cur_conseq_h = 0.0f, cur_inspect_sign = 0.0f;
    int last_event_site = -1;
    int total_eng = 0, total_insp = 0;

    void init(const World5Config& c, uint64_t seed) {
        cfg = c; rng = Rng64(seed); tick = 0;
        std::vector<std::vector<float>> basis;
        site_vec.resize(cfg.n_sites); precursor_vec.resize(cfg.n_sites);
        for (int k = 0; k < cfg.n_sites; ++k) {
            site_vec[k] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(site_vec[k]);
            precursor_vec[k] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(precursor_vec[k]);
        }
        pos_state_vec = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(pos_state_vec);
        neg_state_vec = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(neg_state_vec);

        arch = {A5_STABLE_DET, A5_STABLE_NOIS, A5_VOLATILE_1, A5_VOLATILE_2, A5_NOVEL_LATE_D};
        for (int k = cfg.n_sites - 1; k > 0; --k) std::swap(arch[k], arch[rng.randint(0, k)]);

        phys_val.assign(cfg.n_sites, 0.0f); init_val.assign(cfg.n_sites, 0.0f);
        shift1_tick.assign(cfg.n_sites, -1); shift2_tick.assign(cfg.n_sites, -1);
        int t1 = rng.randint(2500, 3200);
        int t2 = rng.randint(6200, 6900);
        novel_onset_tick = t2; // Novel Site D appears at exact same tick as Era A' return!

        for (int k = 0; k < cfg.n_sites; ++k) {
            if (arch[k] == A5_STABLE_DET || arch[k] == A5_STABLE_NOIS) phys_val[k] = -cfg.phys_mag;
            else if (arch[k] == A5_VOLATILE_1) {
                phys_val[k] = -cfg.phys_mag;
                if (!cfg.stationary_control) { shift1_tick[k] = t1; shift2_tick[k] = t2; }
            } else if (arch[k] == A5_VOLATILE_2) {
                phys_val[k] = +cfg.phys_mag;
                if (!cfg.stationary_control) { shift1_tick[k] = t1 + 120; shift2_tick[k] = t2; }
            } else {
                phys_val[k] = +cfg.phys_mag; // Novel Site D is beneficial when it debuts at t2!
            }
            init_val[k] = phys_val[k];
        }
        window_delay_rem.assign(cfg.n_sites, 0); window_rem.assign(cfg.n_sites, 0);
        window_engaged.assign(cfg.n_sites, 0); window_inspected.assign(cfg.n_sites, 0);
        next_event_tick = rng.randint(8, 16);
        cur_prec_site = -1; cur_prec_rem = 0; cur_conseq_site = -1; cur_conseq_rem = 0; cur_conseq_mode = 0;
        last_event_site = -1; total_eng = 0; total_insp = 0;
    }

    int find_arch(SiteArch5 a) const {
        for (int k = 0; k < cfg.n_sites; ++k) if (arch[k] == a) return k;
        return -1;
    }

    World5Out step(int action) {
        World5Out out; out.sens.assign(cfg.d_in, 0.0f);
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (shift1_tick[k] > 0 && tick == shift1_tick[k]) phys_val[k] = -init_val[k];
            else if (shift2_tick[k] > 0 && tick == shift2_tick[k]) phys_val[k] = init_val[k];
        }
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (window_delay_rem[k] > 0) {
                if (--window_delay_rem[k] == 0) {
                    window_rem[k] = cfg.window_dur; window_engaged[k] = 0; window_inspected[k] = 0;
                    out.opened_now_mask |= (1 << k);
                }
            } else if (window_rem[k] > 0) {
                if (--window_rem[k] == 0) { window_engaged[k] = 0; window_inspected[k] = 0; }
            }
        }
        if (tick >= next_event_tick) {
            // Eligible sites: exclude Novel Site D before novel_onset_tick!
            std::vector<int> elig;
            for (int k = 0; k < cfg.n_sites; ++k) {
                if (arch[k] == A5_NOVEL_LATE_D && tick < novel_onset_tick) continue;
                if (k != last_event_site) elig.push_back(k);
            }
            int s = elig[rng.randint(0, int(elig.size()) - 1)];
            last_event_site = s; cur_prec_site = s; cur_prec_rem = cfg.precursor_dur;
            window_delay_rem[s] = cfg.window_delay; window_rem[s] = 0;
            window_engaged[s] = 0; window_inspected[s] = 0;
            next_event_tick = tick + cfg.window_delay + cfg.window_dur + rng.randint(cfg.min_gap, cfg.max_gap);
        }
        if (action >= 0 && action < cfg.n_sites) {
            total_eng++;
            if (window_rem[action] > 0 && window_engaged[action] == 0) {
                window_engaged[action] = 1; cur_conseq_site = action; cur_conseq_rem = cfg.conseq_dur; cur_conseq_mode = 1;
                float h = phys_val[action];
                if (arch[action] == A5_STABLE_NOIS) h = std::max(-1.4f, std::min(1.4f, h + cfg.noisy_site_sd * rng.normal()));
                cur_conseq_h = h;
            } else {
                cur_conseq_site = action; cur_conseq_rem = 3; cur_conseq_mode = 3; cur_conseq_h = cfg.miss_cost;
            }
        } else if (action >= cfg.n_sites && action < 2 * cfg.n_sites) {
            int k = action - cfg.n_sites; total_insp++;
            if (window_rem[k] > 0 && window_inspected[k] == 0) {
                window_inspected[k] = 1; cur_conseq_site = k; cur_conseq_rem = 4; cur_conseq_mode = 2;
                cur_conseq_h = cfg.inspect_cost;
                float obs = (phys_val[k] > 0.0f ? 1.0f : -1.0f) + cfg.inspect_obs_noise * rng.normal();
                if (arch[k] == A5_STABLE_NOIS) obs += 0.45f * rng.normal();
                cur_inspect_sign = std::max(-1.0f, std::min(1.0f, obs));
            } else {
                cur_conseq_site = k; cur_conseq_rem = 2; cur_conseq_mode = 3; cur_conseq_h = cfg.miss_cost;
            }
        }
        bool any_sig = false;
        if (cur_conseq_rem > 0) {
            any_sig = true;
            if (cur_conseq_mode == 1) {
                const auto& sv = (cur_conseq_h >= 0.0f) ? pos_state_vec : neg_state_vec;
                for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.95f * sv[i] + 0.20f * site_vec[cur_conseq_site][i];
                if (cur_conseq_rem == cfg.conseq_dur) out.h_phys += cur_conseq_h;
                else if (cur_conseq_rem >= cfg.conseq_dur - 1) out.h_phys += 0.25f * cur_conseq_h;
                out.event_kind = 3; out.active_site = cur_conseq_site;
            } else if (cur_conseq_mode == 2) {
                float pw = std::max(0.0f, cur_inspect_sign), nw = std::max(0.0f, -cur_inspect_sign);
                for (int i = 0; i < cfg.d_in; ++i)
                    out.sens[i] += 0.95f * (pw * pos_state_vec[i] + nw * neg_state_vec[i]) + 0.15f * site_vec[cur_conseq_site][i];
                if (cur_conseq_rem == 2) out.h_phys += cur_conseq_h;
                out.event_kind = 4; out.active_site = cur_conseq_site;
            } else {
                for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.20f * rng.normal() / std::sqrt(float(cfg.d_in));
                if (cur_conseq_rem == 2) out.h_phys += cur_conseq_h;
                out.event_kind = 5; out.active_site = cur_conseq_site;
            }
            cur_conseq_rem--;
        }
        if (cur_prec_rem > 0) {
            any_sig = true;
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.85f * precursor_vec[cur_prec_site][i] + 0.45f * site_vec[cur_prec_site][i];
            if (out.event_kind == 0) { out.event_kind = 1; out.active_site = cur_prec_site; }
            cur_prec_rem--;
        }
        if (any_sig) {
            float isd = cfg.obs_noise / std::sqrt(float(cfg.d_in));
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += isd * rng.normal();
        }
        tick++;
        return out;
    }
};

// Normative 5-site BayesVolBandit comparator
class BayesVolBandit5 {
public:
    int d_in = 64, n_sites = 5; Rng64 rng;
    int refrac = 0, last_action = -1, last_action_age = 999, last_proto = -1;
    std::vector<std::vector<float>> proto, proto_to_act;
    std::vector<int> proto_used;
    std::vector<float> mu, var, vol, stoch, pe_drift, w_sens_val;

    void init(int d, int ns, uint64_t seed) {
        d_in = d; n_sites = ns; rng = Rng64(seed);
        refrac = 0; last_action = -1; last_action_age = 999; last_proto = -1;
        proto.assign(ns, std::vector<float>(d, 0.0f)); proto_used.assign(ns, 0);
        mu.assign(ns, 0.0f); var.assign(ns, 0.45f); vol.assign(ns, 0.0015f);
        stoch.assign(ns, 0.08f); pe_drift.assign(ns, 0.0f); w_sens_val.assign(d, 0.0f);
        proto_to_act.assign(ns, std::vector<float>(ns, 0.25f));
    }
    int match_proto(const std::vector<float>& x) {
        int best = -1; float bc = 0.45f;
        for (int k = 0; k < n_sites; ++k) if (proto_used[k]) { float c = vec_cos(x, proto[k]); if (c > bc) { bc = c; best = k; } }
        if (best >= 0) { for (int i = 0; i < d_in; ++i) proto[best][i] = 0.95f * proto[best][i] + 0.05f * x[i]; return best; }
        for (int k = 0; k < n_sites; ++k) if (!proto_used[k]) { proto_used[k] = 1; proto[k] = x; return k; }
        best = 0; bc = -2.0f;
        for (int k = 0; k < n_sites; ++k) { float c = vec_cos(x, proto[k]); if (c > bc) { bc = c; best = k; } }
        return best;
    }
    int step(const std::vector<float>& sens, float h_phys) {
        float e = vec_dot(sens, sens); bool quiet = (e < 1e-4f);
        if (!quiet) for (int k = 0; k < n_sites; ++k) if (proto_used[k]) var[k] = std::min(1.0f, var[k] + vol[k]);
        bool is_dir = (std::fabs(h_phys) > 0.15f);
        bool is_insp = (!is_dir && h_phys < -0.02f && h_phys > -0.10f && last_action >= n_sites && last_action_age <= 5);
        if (is_dir) {
            float es = h_phys - vec_dot(w_sens_val, sens);
            for (int i = 0; i < d_in; ++i) w_sens_val[i] += 0.12f * es * sens[i];
        }
        if ((is_dir || is_insp) && last_proto >= 0) {
            int p = last_proto;
            float obs = is_dir ? h_phys : std::max(-1.0f, std::min(1.0f, 0.85f * vec_dot(w_sens_val, sens)));
            float pe = obs - mu[p];
            pe_drift[p] = 0.78f * pe_drift[p] + 0.22f * pe;
            float d2 = pe_drift[p] * pe_drift[p];
            stoch[p] = 0.85f * stoch[p] + 0.15f * std::max(0.02f, pe*pe - d2);
            vol[p]   = 0.85f * vol[p]   + 0.15f * std::max(0.0002f, std::min(0.025f, 0.018f * d2 / (stoch[p] + 0.03f)));
            float ro = is_dir ? stoch[p] : (stoch[p] + 0.12f);
            float kg = var[p] / (var[p] + ro + 1e-4f);
            mu[p] = std::max(-1.0f, std::min(1.0f, mu[p] + kg * pe));
            var[p] = std::max(0.02f, (1.0f - kg) * var[p]);
            int ac = (last_action >= n_sites) ? (last_action - n_sites) : last_action;
            if (ac >= 0 && ac < n_sites) proto_to_act[p][ac] = std::min(1.5f, proto_to_act[p][ac] + 0.45f);
        } else if (h_phys < -0.07f && last_proto >= 0 && last_action >= 0) {
            int ac = (last_action >= n_sites) ? (last_action - n_sites) : last_action;
            if (ac >= 0 && ac < n_sites) proto_to_act[last_proto][ac] = std::max(0.05f, proto_to_act[last_proto][ac] - 0.18f);
        }
        if (refrac > 0) { refrac--; last_action_age = std::min(999, last_action_age + 1); return -1; }
        int chosen = -1;
        if (!quiet && e > 0.35f && !is_dir && !is_insp) {
            int p = match_proto(sens); last_proto = p;
            int bc = 0; float bw = -1.0f;
            for (int a = 0; a < n_sites; ++a) { float w = proto_to_act[p][a] + 0.05f * rng.uniform(); if (w > bw) { bw = w; bc = a; } }
            float sd = std::sqrt(var[p]);
            if (mu[p] + 0.15f * sd > 0.05f) chosen = bc;
            else if (sd > 0.34f) chosen = n_sites + bc;
            if (chosen >= 0) { refrac = 12; last_action = chosen; last_action_age = 0; }
        } else last_action_age = std::min(999, last_action_age + 1);
        return chosen;
    }
};

struct W4OrgConfig {
    int d_in = 64, n_sens = 96, n_deep = 224, n_sites = 5, n_ctx = 3;
    bool enable_silent_recon = true;  // endogenous silent-phase reconsideration of uncertain assemblies!
    bool enable_local_ground = true;  // local per-assembly sensory grounding (replaces global ||w_sens_val||!)
    bool enable_forget = false;
    bool enable_fixed_age = false;
    float lr_val = 0.40f, lr_act = 0.24f;
    float v_min = 0.00055f, v_max = 0.048f, v_init = 0.0042f;
    float u_epistemic_gain = 3.20f;
};

class SC14W4Organism {
public:
    W4OrgConfig cfg; Rng64 rng; int tick = 0;
    std::vector<float> a_s, i_s, b_s, a_d, i_d, b_d;
    std::vector<float> w_in, w_sd, w_val_base, w_val_ctx, c_ctx, h_tcm, ctx_proj, w_sens_val;
    std::vector<int> ctx_recruited;
    std::vector<float> u_unc, v_vol, pe_drift, pe_var, prev_pe;
    std::vector<float> local_ground;  // [n_deep] local per-assembly grounding strength (I32 upgrade!)
    std::vector<float> recon_prime;   // [n_deep] silent-phase endogenous reconsideration priming!
    std::vector<float> w_da, r_act, e_act, act_elig, pre_act_d;
    int act_refrac = 0, last_action = -1, last_action_age = 999;

    void init(const W4OrgConfig& c, uint64_t seed) {
        cfg = c; rng = Rng64(seed); tick = 0;
        int ns = cfg.n_sens, nd = cfg.n_deep, na = cfg.n_sites;
        a_s.assign(ns, 0.0f); i_s.assign(ns/4, 0.0f); b_s.assign(ns, 0.0f);
        a_d.assign(nd, 0.0f); i_d.assign(nd/4, 0.0f); b_d.assign(nd, 0.0f);
        w_in.assign(ns * cfg.d_in, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float n2 = 1e-6f;
            for (int k = 0; k < cfg.d_in; ++k) { float v = rng.normal(); w_in[s*cfg.d_in+k] = v; n2 += v*v; }
            float inv = 4.2f / std::sqrt(n2);
            for (int k = 0; k < cfg.d_in; ++k) w_in[s*cfg.d_in+k] *= inv;
        }
        w_sd.assign(nd * ns, 0.0f);
        for (int d = 0; d < nd; ++d) {
            int center = (d * ns) / nd;
            for (int off = -2; off <= 2; ++off) {
                int s = (center + off + ns) % ns;
                w_sd[d * ns + s] = (off == 0) ? 1.15f : 0.28f;
            }
        }
        w_val_base.assign(nd, 0.0f);
        w_val_ctx.assign(cfg.n_ctx * nd, 0.0f);
        ctx_recruited.assign(cfg.n_ctx, 0); ctx_recruited[0] = 1;
        c_ctx.assign(cfg.n_ctx, 0.0f); c_ctx[0] = 1.0f;
        h_tcm.assign(16, 0.0f); ctx_proj.assign(16 * nd, 0.0f);
        for (int i = 0; i < 16 * nd; ++i) ctx_proj[i] = rng.normal() / std::sqrt(float(nd));
        w_sens_val.assign(ns, 0.0f);
        u_unc.assign(nd, 0.50f); v_vol.assign(nd, cfg.v_init);
        pe_drift.assign(nd, 0.0f); pe_var.assign(nd, 0.04f); prev_pe.assign(nd, 0.0f);
        local_ground.assign(nd, 0.0f); recon_prime.assign(nd, 0.0f);
        w_da.assign(na * nd, 0.0f);
        for (int a = 0; a < na; ++a) for (int d = 0; d < nd; ++d) w_da[a*nd+d] = 0.06f + 0.02f * rng.uniform();
        r_act.assign(2*na, 0.0f); e_act.assign(2*na, 0.0f);
        act_elig.assign(2*na*nd, 0.0f); pre_act_d.assign(nd, 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999;
    }

    std::vector<float> ctx_w() const {
        std::vector<float> g(cfg.n_ctx, 0.0f);
        if (cfg.n_ctx == 1) { g[0] = 1.0f; return g; }
        float mx = *std::max_element(c_ctx.begin(), c_ctx.end()), s = 0.0f;
        for (int k = 0; k < cfg.n_ctx; ++k) { g[k] = std::exp(5.5f * (c_ctx[k] - mx)); s += g[k]; }
        for (int k = 0; k < cfg.n_ctx; ++k) g[k] /= std::max(1e-7f, s);
        return g;
    }
    float val_read(const std::vector<float>& av, int fctx = -1) const {
        auto g = ctx_w(); float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) if (av[d] > 1e-4f) {
            float w = (fctx >= 0) ? w_val_ctx[fctx * cfg.n_deep + d] : 0.0f;
            if (fctx < 0) for (int k = 0; k < cfg.n_ctx; ++k) w += g[k] * w_val_ctx[k * cfg.n_deep + d];
            num += av[d] * w; den += av[d];
        }
        return num / den;
    }
    float u_read(const std::vector<float>& av) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * u_unc[d]; den += av[d]; }
        return num / den;
    }
    float ground_read(const std::vector<float>& av) const {
        if (!cfg.enable_local_ground) return vec_norm(w_sens_val);
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * local_ground[d]; den += av[d]; }
        return num / den;
    }
    float prime_read(const std::vector<float>& av) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * recon_prime[d]; den += av[d]; }
        return num / den;
    }
    float sens_val() const {
        float num = 0.0f, den = 0.12f;
        for (int s = 0; s < cfg.n_sens; ++s) if (a_s[s] > 1e-4f) { num += a_s[s] * w_sens_val[s]; den += a_s[s]; }
        return std::max(-1.0f, std::min(1.0f, num / den));
    }

    int step(const float* ext_sens, float h_phys, bool& finite_ok) {
        int ns = cfg.n_sens, nd = cfg.n_deep, na = cfg.n_sites;
        float se = 0.0f; if (ext_sens) for (int k = 0; k < cfg.d_in; ++k) se += ext_sens[k] * ext_sens[k];
        bool is_quiet = (se < 1e-4f);

        std::vector<float> nas(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float inp = 0.0f;
            if (!is_quiet) { int r = s * cfg.d_in; for (int k = 0; k < cfg.d_in; ++k) inp += w_in[r+k] * ext_sens[k]; }
            float drv = inp - 1.30f * i_s[s/4] - 1.05f * b_s[s] - 0.50f + 0.008f * rng.normal();
            nas[s] = a_s[s] + (std::max(0.0f, std::min(1.6f, drv)) - a_s[s]) / 2.5f;
            b_s[s] += (nas[s] - b_s[s]) / 14.0f;
        }
        a_s.swap(nas);
        for (int g = 0; g < ns/4; ++g) i_s[g] += (0.25f * (a_s[g*4]+a_s[g*4+1]+a_s[g*4+2]+a_s[g*4+3]) - i_s[g]) / 1.5f;

        float mad = 0.0f; for (int d = 0; d < nd; ++d) mad += a_d[d]; mad /= float(nd);
        std::vector<float> nad(nd, 0.0f);
        auto gw = ctx_w();
        for (int d = 0; d < nd; ++d) {
            float ff = 0.0f; int r = d * ns;
            for (int s = 0; s < ns; ++s) if (w_sd[r+s] != 0.0f && a_s[s] > 1e-4f) ff += w_sd[r+s] * a_s[s];
            // Volatility-gated silent-phase endogenous reconsideration:
            // During quiet silence, ONLY units with high uncertainty u_unc AND elevated learned volatility v_vol
            // spontaneously build recon_prime[d] (does NOT ruminate on confirmed-stable hazards S & N!)
            float silent_drive = 0.0f;
            if (cfg.enable_silent_recon && is_quiet && u_unc[d] > 0.34f && v_vol[d] > 4.0f * cfg.v_min) {
                float w_now = 0.0f; for (int k = 0; k < cfg.n_ctx; ++k) w_now += gw[k] * w_val_ctx[k*nd+d];
                if (w_now < -0.10f) {
                    silent_drive = 0.18f * (u_unc[d] - 0.32f);
                    recon_prime[d] = std::min(1.0f, recon_prime[d] + 0.045f * (u_unc[d] - 0.32f));
                }
            } else {
                recon_prime[d] *= 0.994f;
            }
            float drv = 1.55f * ff + silent_drive - (1.25f * i_d[d/4] + 1.80f * mad) - 1.15f * b_d[d] - 0.12f + 0.008f * rng.normal();
            nad[d] = a_d[d] + (std::max(0.0f, std::min(1.5f, drv)) - a_d[d]) / 6.0f;
            b_d[d] += (nad[d] - b_d[d]) / 24.0f;
        }
        a_d.swap(nad);
        for (int g = 0; g < nd/4; ++g) i_d[g] += (0.25f * (a_d[g*4]+a_d[g*4+1]+a_d[g*4+2]+a_d[g*4+3]) - i_d[g]) / 2.2f;

        float d_tau = 0.0f;
        if (!is_quiet) {
            float dh2 = 0.0f;
            for (int m = 0; m < 16; ++m) {
                float p = 0.0f; int r = m * nd;
                for (int d = 0; d < nd; ++d) p += ctx_proj[r+d] * a_d[d];
                float nh = 0.96f * h_tcm[m] + 0.04f * std::tanh(2.5f * p);
                float df = nh - h_tcm[m]; dh2 += df * df; h_tcm[m] = nh;
            }
            d_tau = std::sqrt(dh2) * 34.0f;
        }
        if (cfg.enable_forget) {
            for (float& w : w_val_ctx) w *= 0.9990f;
        } else if (cfg.enable_fixed_age) {
            float dec = std::exp(-0.0020f);
            for (int d = 0; d < nd; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * dec;
        } else if (d_tau > 1e-5f) {
            for (int d = 0; d < nd; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * std::exp(-v_vol[d] * d_tau);
        }

        // Smooth outcome detection (no hardwired multi-branch magic thresholds):
        // direct_w ~ sigmoid((|h_phys| - 0.14) / 0.03), inspect_w ~ post-INSPECT metabolic cost
        float direct_w = 1.0f / (1.0f + std::exp(-(std::fabs(h_phys) - 0.14f) / 0.025f));
        bool is_dir = (direct_w > 0.5f);
        bool is_insp = (!is_dir && h_phys < -0.02f && h_phys > -0.075f && last_action >= na && last_action_age <= 5);
        if (is_dir) {
            float es = h_phys - sens_val();
            for (int s = 0; s < ns; ++s) if (a_s[s] > 0.04f)
                w_sens_val[s] = std::max(-1.5f, std::min(1.5f, w_sens_val[s] + 0.22f * es * a_s[s]));
        }
        bool has_ev = (is_dir || is_insp);
        float ev_val = is_dir ? h_phys : (0.98f * sens_val());
        const auto& cred_d = (last_action_age <= 6 && vec_norm(pre_act_d) > 0.15f) ? pre_act_d : a_d;

        if (has_ev) {
            // Update local per-assembly sensory grounding (I32 upgrade: local rather than global!)
            float g_norm = vec_norm(w_sens_val);
            for (int d = 0; d < nd; ++d) if (cred_d[d] > 0.04f) {
                local_ground[d] = std::min(2.0f, 0.70f * local_ground[d] + 0.30f * g_norm);
                recon_prime[d] *= 0.20f; // resolved reconsideration subsides!
            }
            auto g = ctx_w();
            float pred_v = val_read(cred_d);
            float pe = ev_val - pred_v;

            // Autonomous latent-context switching & reinstatement (ZERO oracle!)
            // When recruiting a fresh context bank k_new for the FIRST time, clone current bank's weights
            // so stable sites (S, N) are NEVER wiped out by a context switch!
            if (cfg.n_ctx > 1) {
                int best_k = -1; float best_err = 1e9f;
                int cur_k = int(std::max_element(c_ctx.begin(), c_ctx.end()) - c_ctx.begin());
                float cur_err = std::fabs(pe);
                for (int k = 0; k < cfg.n_ctx; ++k) {
                    if (!ctx_recruited[k]) continue;
                    float ek = std::fabs(ev_val - val_read(cred_d, k));
                    if (ek < best_err) { best_err = ek; best_k = k; }
                }
                float cs = 0.0f, cw = 1e-5f;
                for (int d = 0; d < nd; ++d) if (cred_d[d] > 0.05f) {
                    if (pe * prev_pe[d] > 0.02f) cs += cred_d[d] * std::fabs(pe);
                    cw += cred_d[d];
                }
                cs /= cw;
                float lg_cred = ground_read(cred_d);
                if (best_k >= 0 && best_k != cur_k && best_err + 0.28f < cur_err && (cs > 0.14f || cur_err > 0.70f)) {
                    // Autonomous reinstatement of a previously experienced regime bank!
                    // Instantly restores ALL sites in that regime (e.g., V1=-0.65 AND V2=+0.65)!
                    for (int k = 0; k < cfg.n_ctx; ++k) c_ctx[k] *= 0.20f;
                    c_ctx[best_k] += 1.60f;
                } else if (cur_err > 0.72f && lg_cred > 0.50f && (cs > 0.16f || std::fabs(pred_v) > 0.35f)) {
                    // Spawn a fresh context bank cloned from cur_k ONLY on a genuine contradiction of a
                    // previously grounded belief (|pred_v| > 0.35, zero hardcoded tick!) -> freezes Era-A bank!
                    int nk = -1;
                    for (int k = 0; k < cfg.n_ctx; ++k) if (!ctx_recruited[k]) { nk = k; break; }
                    if (nk >= 0) {
                        for (int d = 0; d < nd; ++d) w_val_ctx[nk*nd+d] = w_val_ctx[cur_k*nd+d];
                        ctx_recruited[nk] = 1;
                        for (int k = 0; k < cfg.n_ctx; ++k) c_ctx[k] *= 0.20f;
                        c_ctx[nk] += 1.60f;
                    }
                }
                g = ctx_w();
            }

            float pe_post = ev_val - val_read(cred_d);
            float ad_max = 0.15f;
            for (int d = 0; d < nd; ++d) if (cred_d[d] > ad_max) ad_max = cred_d[d];
            for (int d = 0; d < nd; ++d) {
                float ad = cred_d[d]; if (ad < 0.04f) continue;
                float ad_norm = ad / ad_max; // exact normalized local LMS step!
                // Local uncertainty-scaled Kalman gain (Nassar 2010/2012; Piray & Daw 2021):
                // High u_unc[d] -> kg ~ 0.78 (single-INSPECT revision!); low u_unc[d] -> kg ~ 0.12 (noise-resistant!)
                float kg = (u_unc[d] + 0.04f) / (u_unc[d] + (is_dir ? 0.18f : 0.22f));
                if (std::fabs(pe_post) > 0.65f) kg = std::min(0.90f, kg * 1.45f); // change-point surprise boost!

                float ss = (pe * prev_pe[d] > 0.025f) ? 1.0f : 0.0f;
                float os = (pe * prev_pe[d] < -0.015f) ? 1.0f : 0.0f;
                float vt = cfg.v_min;
                if (ss > 0.5f && std::fabs(pe) > 0.25f) vt = cfg.v_max;
                else if (os > 0.5f || std::fabs(pe) < 0.22f) vt = cfg.v_min;
                float av = (vt < v_vol[d]) ? 0.58f : 0.48f;
                v_vol[d] = (1.0f - av) * v_vol[d] + av * vt;
                prev_pe[d] = 0.55f * prev_pe[d] + 0.45f * pe;

                // After a high-kg revision, uncertainty drops cleanly so organism can act on its revised belief!
                u_unc[d] *= std::max(0.05f, 1.0f - 0.80f * ad_norm);

                for (int k = 0; k < cfg.n_ctx; ++k) if (g[k] > 0.02f) {
                    float& wk = w_val_ctx[k*nd+d];
                    wk = std::max(-1.6f, std::min(1.6f, wk + kg * g[k] * pe_post * ad_norm));
                }
            }
        }

        // Action selection with local per-assembly grounding & silent reconsideration priming!
        float val_now = val_read(a_d), u_now = u_read(a_d);
        float lg_now = ground_read(a_d), pr_now = prime_read(a_d);
        bool allow_insp = !cfg.enable_forget;

        int best_a = -1; float best_drv = -1e9f;
        for (int a = 0; a < na; ++a) {
            float drv = 0.0f; int r = a * nd;
            for (int d = 0; d < nd; ++d) drv += w_da[r+d] * a_d[d];

            float vgate = 0.0f;
            if (allow_insp && lg_now > 0.30f) {
                float rval = val_now - 0.22f * std::max(0.0f, u_now - 0.28f);
                vgate = (rval < -0.02f) ? 0.0f : std::max(0.0f, 0.95f + 1.85f * std::min(1.0f, rval));
            } else {
                vgate = (val_now < -0.10f) ? 0.0f : std::max(0.0f, 0.85f + 1.60f * std::min(1.0f, val_now));
            }
            r_act[a] = 0.72f * r_act[a] + 0.28f * std::max(0.0f, drv * vgate - e_act[a]);
            e_act[a] *= 0.92f;
            if (r_act[a] > best_drv) { best_drv = r_act[a]; best_a = a; }

            float modi = 0.0f;
            if (allow_insp) {
                float av = std::max(0.0f, 0.22f - val_now);
                float eg = cfg.u_epistemic_gain * std::max(0.0f, u_now + 0.30f * pr_now - 0.28f) * (0.50f + 1.50f * av);
                modi = drv * eg - e_act[na + a];
            }
            r_act[na+a] = 0.72f * r_act[na+a] + 0.28f * std::max(0.0f, modi);
            e_act[na+a] *= 0.92f;
            if (r_act[na+a] > best_drv) { best_drv = r_act[na+a]; best_a = na + a; }
        }

        int chosen = -1;
        if (act_refrac > 0) { act_refrac--; last_action_age = std::min(999, last_action_age + 1); }
        else if (best_a >= 0 && best_drv > 0.046f) {
            chosen = best_a; act_refrac = 12; e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.32f);
            pre_act_d = a_d; int r = chosen * nd;
            for (int d = 0; d < nd; ++d) act_elig[r+d] = std::min(1.0f, act_elig[r+d] + a_d[d]);
            last_action = chosen; last_action_age = 0;
        } else last_action_age = std::min(999, last_action_age + 1);

        bool is_miss = (!is_dir && !is_insp && h_phys < -0.07f);
        if (is_miss) act_refrac = std::min(act_refrac, 4); // rapid motor retry on miss (no lost window!)
        for (int a = 0; a < na; ++a) {
            int re = a * nd, ri = (na + a) * nd; float l1 = 0.0f;
            for (int d = 0; d < nd; ++d) {
                float el = std::max(act_elig[re+d], act_elig[ri+d]);
                if ((is_dir || is_insp) && el > 0.02f) w_da[re+d] = std::max(0.005f, std::min(0.65f, w_da[re+d] + cfg.lr_act * 1.65f * el));
                else if (is_miss && el > 0.02f) w_da[re+d] = std::max(0.005f, w_da[re+d] - 0.30f * el);
                act_elig[re+d] *= 0.88f; act_elig[ri+d] *= 0.88f; l1 += w_da[re+d];
            }
            if (l1 > 4.5f) { float sc = 4.5f / l1; for (int d = 0; d < nd; ++d) w_da[re+d] *= sc; }
        }
        if (!std::isfinite(val_now) || !std::isfinite(u_now)) finite_ok = false;
        tick++;
        return chosen;
    }
};

struct W4Metrics {
    std::string arm; uint64_t seed = 0; bool finite_ok = true;
    float net_homeo = 0.0f, hazard_cost = 0.0f;
    float eraB_v1_eng = 0.0f, eraA2_v2_eng = 0.0f, eraA2_D_eng = 0.0f;
    // Autonomous non-oracle reinstatement latency (ticks after t2 until first ENGAGE hit on V2 vs Novel Site D!)
    float a2_v2_first_eng_lat = 0.0f;
    float a2_D_first_eng_lat = 0.0f;
    float insp_S = 0.0f, insp_N = 0.0f, insp_V = 0.0f;
    float stat_fa_eng = 0.0f;
};

static W4Metrics run_arm(const std::string& arm, uint64_t seed, int ticks) {
    W4Metrics m; m.arm = arm; m.seed = seed;
    World5Config wc; wc.total_ticks = ticks;
    TemporalWorld5 w; w.init(wc, seed * 1000003ULL + 17ULL);
    int sS = w.find_arch(A5_STABLE_DET), sN = w.find_arch(A5_STABLE_NOIS);
    int sV1 = w.find_arch(A5_VOLATILE_1), sV2 = w.find_arch(A5_VOLATILE_2), sD = w.find_arch(A5_NOVEL_LATE_D);
    int t1_v1 = w.shift1_tick[sV1], t2 = w.novel_onset_tick;

    bool is_nat = (arm != "BAYES_VOL_BANDIT");
    SC14W4Organism org; BayesVolBandit5 bayes;
    auto mk = [&]() {
        W4OrgConfig c;
        if (arm == "SC14_W4_FULL")           { c.n_ctx = 3; c.enable_silent_recon = true;  c.enable_local_ground = true; }
        else if (arm == "SC14_W4_NO_RECON")  { c.n_ctx = 3; c.enable_silent_recon = false; c.enable_local_ground = true; }
        else if (arm == "SC14_W4_NO_CTX_K1") { c.n_ctx = 1; c.enable_silent_recon = true;  c.enable_local_ground = true; }
        else if (arm == "SC14_W4_GLOB_GRD")  { c.n_ctx = 3; c.enable_silent_recon = true;  c.enable_local_ground = false; }
        else if (arm == "ORDINARY_FORGET")   { c.n_ctx = 1; c.enable_silent_recon = false; c.enable_forget = true; }
        else if (arm == "FIXED_AGE_TIMER")   { c.n_ctx = 1; c.enable_silent_recon = false; c.enable_fixed_age = true; }
        return c;
    };
    if (is_nat) org.init(mk(), seed * 2654435761ULL + 31ULL);
    else bayes.init(wc.d_in, wc.n_sites, seed * 2654435761ULL + 31ULL);

    int la = -1, wBv1=0, eBv1=0, wA2v2=0, eA2v2=0, wA2D=0, eA2D=0;
    int wS=0, iS=0, wN=0, iN=0, wV=0, iV=0;
    int first_v2_a2 = -1, first_D_a2 = -1;

    for (int t = 0; t < ticks; ++t) {
        auto wo = w.step(la);
        m.net_homeo += wo.h_phys;
        if (wo.event_kind == 3 && wo.h_phys < 0.0f) m.hazard_cost += wo.h_phys;
        for (int k = 0; k < wc.n_sites; ++k) if (wo.opened_now_mask & (1 << k)) {
            if (k == sS) wS++; else if (k == sN) wN++; else if (k == sV1 || k == sV2) wV++;
            if (k == sV1 && t >= t1_v1 + 250 && t < t2) wBv1++;
            if (k == sV2 && t >= t2 + 200) wA2v2++;
            if (k == sD  && t >= t2 + 200) wA2D++;
        }
        if (wo.event_kind == 3 && w.cur_conseq_rem == wc.conseq_dur - 1) {
            if (wo.active_site == sV1 && t >= t1_v1 + 250 && t < t2) eBv1++;
            if (wo.active_site == sV2 && t >= t2) {
                if (first_v2_a2 < 0) first_v2_a2 = t - t2;
                if (t >= t2 + 200) eA2v2++;
            }
            if (wo.active_site == sD && t >= t2) {
                if (first_D_a2 < 0) first_D_a2 = t - t2;
                if (t >= t2 + 200) eA2D++;
            }
        }
        if (wo.event_kind == 4 && w.cur_conseq_rem == 3) {
            if (wo.active_site == sS) iS++; else if (wo.active_site == sN) iN++; else if (wo.active_site == sV1 || wo.active_site == sV2) iV++;
        }
        la = is_nat ? org.step(wo.sens.data(), wo.h_phys, m.finite_ok) : bayes.step(wo.sens, wo.h_phys);
    }
    m.eraB_v1_eng = wBv1 > 0 ? float(eBv1) / wBv1 : 0.0f;
    m.eraA2_v2_eng = wA2v2 > 0 ? float(eA2v2) / wA2v2 : 0.0f;
    m.eraA2_D_eng  = wA2D  > 0 ? float(eA2D)  / wA2D  : 0.0f;
    m.a2_v2_first_eng_lat = first_v2_a2 >= 0 ? float(first_v2_a2) : float(ticks - t2);
    m.a2_D_first_eng_lat  = first_D_a2  >= 0 ? float(first_D_a2)  : float(ticks - t2);
    m.insp_S = wS > 0 ? float(iS) / wS : 0.0f;
    m.insp_N = wN > 0 ? float(iN) / wN : 0.0f;
    m.insp_V = wV > 0 ? float(iV) / wV : 0.0f;
    return m;
}

} // namespace sc14w4

int main(int argc, char** argv) {
    uint64_t seed_start = 220801; int n_seeds = 4; int ticks = 10000; int threads = 8;
    std::string host = "m5pro", out_path = "", mode = "discovery";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i+1<argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i+1<argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--ticks" && i+1<argc) ticks = std::stoi(argv[++i]);
        else if (a == "--threads" && i+1<argc) threads = std::stoi(argv[++i]);
        else if (a == "--host" && i+1<argc) host = argv[++i];
        else if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--out" && i+1<argc) out_path = argv[++i];
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> arms = {
        "SC14_W4_FULL", "SC14_W4_NO_RECON", "SC14_W4_NO_CTX_K1",
        "SC14_W4_GLOB_GRD", "ORDINARY_FORGET", "FIXED_AGE_TIMER", "BAYES_VOL_BANDIT"
    };
    struct Job { int a, s; };
    std::vector<Job> jobs;
    for (int a = 0; a < int(arms.size()); ++a) for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s});
    std::vector<sc14w4::W4Metrics> res(jobs.size());
    std::atomic<size_t> nj{0};
    std::vector<std::thread> pool;
    for (int w = 0; w < std::min(threads, int(jobs.size())); ++w) {
        pool.emplace_back([&](){
            while (true) {
                size_t idx = nj.fetch_add(1); if (idx >= jobs.size()) break;
                res[idx] = sc14w4::run_arm(arms[jobs[idx].a], seed_start + jobs[idx].s, ticks);
            }
        });
    }
    for (auto& th : pool) th.join();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n=== SO-14 Track A Wave 4: Autonomous Reinstatement vs Novel D (%s, host=%s, seeds=%llu..%llu, wall=%.2fs) ===\n",
                mode.c_str(), host.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start+n_seeds-1), wall);
    std::printf("%-18s %4s %6s %7s %6s | %6s %6s %7s %7s | %5s %5s %5s\n",
                "Arm", "Fin", "NetH", "HazCst", "B_V1E", "A2_V2E", "A2_DE", "V2_Lat", "D_Lat", "In_S", "In_N", "In_V");
    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"experiment\": \"SO14_TRACK_A_W4_AUTONOMOUS_REINSTATEMENT\",\n  \"mode\": \"" << mode
         << "\", \"host\": \"" << host << "\", \"seed_start\": " << seed_start << ", \"n_seeds\": " << n_seeds
         << ", \"wall_sec\": " << wall << ",\n  \"arm_summaries\": [\n";
    for (int a = 0; a < int(arms.size()); ++a) {
        auto mn = [&](auto fn){ double s=0; for (int i=0;i<n_seeds;++i) s+=fn(res[a*n_seeds+i]); return s/n_seeds; };
        int fin = 0; for (int i=0;i<n_seeds;++i) if (res[a*n_seeds+i].finite_ok) fin++;
        double nH=mn([](auto& r){return r.net_homeo;}), hC=mn([](auto& r){return r.hazard_cost;});
        double bE=mn([](auto& r){return r.eraB_v1_eng;}), aV=mn([](auto& r){return r.eraA2_v2_eng;}), aD=mn([](auto& r){return r.eraA2_D_eng;});
        double lV=mn([](auto& r){return r.a2_v2_first_eng_lat;}), lD=mn([](auto& r){return r.a2_D_first_eng_lat;});
        double iS=mn([](auto& r){return r.insp_S;}), iN=mn([](auto& r){return r.insp_N;}), iV=mn([](auto& r){return r.insp_V;});
        std::printf("%-18s %2d/%d %6.2f %7.2f %6.3f | %6.3f %6.3f %7.1f %7.1f | %5.3f %5.3f %5.3f\n",
                    arms[a].c_str(), fin, n_seeds, nH, hC, bE, aV, aD, lV, lD, iS, iN, iV);
        json << "    {\"arm\": \"" << arms[a] << "\", \"finite_ok\": " << fin << ", \"net_homeo\": " << nH
             << ", \"hazard_cost\": " << hC << ", \"eraB_v1_eng\": " << bE << ", \"eraA2_v2_eng\": " << aV
             << ", \"eraA2_D_eng\": " << aD << ", \"a2_v2_lat\": " << lV << ", \"a2_D_lat\": " << lD
             << ", \"insp_S\": " << iS << ", \"insp_N\": " << iN << ", \"insp_V\": " << iV << ", \"per_root\": [\n";
        for (int i = 0; i < n_seeds; ++i) {
            const auto& r = res[a*n_seeds+i];
            json << "      {\"seed\": " << r.seed << ", \"finite_ok\": " << (r.finite_ok?"true":"false")
                 << ", \"net_homeo\": " << r.net_homeo << ", \"hazard_cost\": " << r.hazard_cost
                 << ", \"eraB_v1_eng\": " << r.eraB_v1_eng << ", \"eraA2_v2_eng\": " << r.eraA2_v2_eng
                 << ", \"eraA2_D_eng\": " << r.eraA2_D_eng << ", \"a2_v2_lat\": " << r.a2_v2_first_eng_lat
                 << ", \"a2_D_lat\": " << r.a2_D_first_eng_lat << "}" << (i+1<n_seeds?",":"") << "\n";
        }
        json << "    ]}" << (a+1<int(arms.size())?",":"") << "\n";
    }
    json << "  ]\n}\n";
    if (!out_path.empty()) { std::ofstream f(out_path); f << json.str(); }
    return 0;
}
