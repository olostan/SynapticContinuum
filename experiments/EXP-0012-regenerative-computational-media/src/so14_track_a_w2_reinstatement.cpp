// ============================================================================
// SO-14 Track A Wave 2 — Epistemic Caution, Latent-Context A->B->A Historical
// Preservation (K=3 vs K=1 Ablation), Piray & Daw Sign-Autocorr Volatility,
// and OOD Timing Generalization (Fast-Shift & Slow-Shift Regimes)
// ============================================================================
// Preserves Wave 1 frozen files (37c56fe) 100% untouched; imports read-only
// sc14_temporal_world.hpp and sc14_temporal_baselines.hpp.
// ============================================================================
#include "sc14_temporal_world.hpp"
#include "sc14_temporal_baselines.hpp"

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

namespace sc14w2 {

struct W2OrgConfig {
    int d_in = 64;
    int n_sens = 96;
    int n_deep = 192;
    int n_sites = 4;
    int n_ctx = 3;                    // K=3 for UNIFIED; K=1 for NO_CTX_K1 ablation
    bool enable_epistemic_caution = true; // prefer safe INSPECT over risky ENGAGE when uncertain!
    bool enable_sign_vol = true;      // Piray & Daw sign-consistent surprise autocorrelation volatility
    bool enable_reeval = true;        // false -> NO_REEVAL_PERSIST
    bool enable_forget = false;       // true -> ORDINARY_FORGETTING
    bool enable_fixed_age = false;    // true -> FIXED_AGE_TIMER

    float tau_s = 2.5f, tau_is = 1.5f, tau_bs = 14.0f;
    float tau_d = 6.0f, tau_id = 2.2f, tau_bd = 24.0f;
    float g_sd = 1.55f, g_ei_s = 1.30f, g_ei_d = 1.25f;
    float adapt_s = 1.05f, adapt_d = 1.15f, bg_noise = 0.008f;

    float lr_val = 0.36f, lr_act = 0.20f;
    float forget_decay = 0.9990f;
    float fixed_v0 = 0.0020f;
    float v_min = 0.00004f;
    float v_max = 0.0360f;
    float v_init = 0.0032f;
    float u_epistemic_gain = 2.80f;

    float act_thresh = 0.048f;
    int act_refrac_ticks = 12;
    float eff_hab_decay = 0.92f;
    float eff_hab_add = 0.32f;
};

class SC14W2Organism {
public:
    W2OrgConfig cfg;
    Rng64 rng;
    int tick = 0;

    std::vector<float> a_s, i_s, b_s, a_d, i_d, b_d;
    std::vector<float> w_in, w_sd;
    std::vector<float> w_val_ctx;     // [n_ctx * n_deep]
    std::vector<float> c_ctx;         // [n_ctx]
    std::vector<float> h_tcm, ctx_proj;
    std::vector<float> w_sens_val;    // [n_sens]
    std::vector<float> u_unc, v_vol, pe_drift, pe_var, prev_pe;
    std::vector<float> w_da;          // [n_sites * n_deep]
    std::vector<float> r_act, e_act, act_elig, pre_act_d;
    int act_refrac = 0, last_action = -1, last_action_age = 999, last_tick_action = -1;

    void init(const W2OrgConfig& c, uint64_t seed) {
        cfg = c; rng = Rng64(seed); tick = 0;
        const int ns = cfg.n_sens, nd = cfg.n_deep, na = cfg.n_sites;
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
        w_val_ctx.assign(cfg.n_ctx * nd, 0.0f);
        c_ctx.assign(cfg.n_ctx, 0.0f); c_ctx[0] = 1.0f;
        h_tcm.assign(16, 0.0f);
        ctx_proj.assign(16 * nd, 0.0f);
        for (int i = 0; i < 16 * nd; ++i) ctx_proj[i] = rng.normal() / std::sqrt(float(nd));
        w_sens_val.assign(ns, 0.0f);
        u_unc.assign(nd, 0.50f);
        v_vol.assign(nd, cfg.v_init);
        pe_drift.assign(nd, 0.0f);
        pe_var.assign(nd, 0.04f);
        prev_pe.assign(nd, 0.0f);
        w_da.assign(na * nd, 0.0f);
        for (int a = 0; a < na; ++a)
            for (int d = 0; d < nd; ++d) w_da[a * nd + d] = 0.06f + 0.02f * rng.uniform();
        r_act.assign(2 * na, 0.0f); e_act.assign(2 * na, 0.0f);
        act_elig.assign(2 * na * nd, 0.0f); pre_act_d.assign(nd, 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999; last_tick_action = -1;
    }

    void zero_all_transients(uint64_t std_seed = 888888ULL) {
        std::fill(a_s.begin(), a_s.end(), 0.0f); std::fill(i_s.begin(), i_s.end(), 0.0f); std::fill(b_s.begin(), b_s.end(), 0.0f);
        std::fill(a_d.begin(), a_d.end(), 0.0f); std::fill(i_d.begin(), i_d.end(), 0.0f); std::fill(b_d.begin(), b_d.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f); std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f); std::fill(pre_act_d.begin(), pre_act_d.end(), 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999; last_tick_action = -1;
        rng = Rng64(std_seed);
    }

    std::vector<float> ctx_weights() const {
        std::vector<float> g(cfg.n_ctx, 0.0f);
        if (cfg.n_ctx == 1) { g[0] = 1.0f; return g; }
        float mx = *std::max_element(c_ctx.begin(), c_ctx.end());
        float s = 0.0f;
        for (int k = 0; k < cfg.n_ctx; ++k) { g[k] = std::exp(5.0f * (c_ctx[k] - mx)); s += g[k]; }
        for (int k = 0; k < cfg.n_ctx; ++k) g[k] /= std::max(1e-7f, s);
        return g;
    }

    float val_readout(const std::vector<float>& act_vec, int forced_ctx = -1) const {
        auto g = ctx_weights();
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) {
            if (act_vec[d] > 1e-4f) {
                float w = 0.0f;
                if (forced_ctx >= 0 && forced_ctx < cfg.n_ctx) w = w_val_ctx[forced_ctx * cfg.n_deep + d];
                else for (int k = 0; k < cfg.n_ctx; ++k) w += g[k] * w_val_ctx[k * cfg.n_deep + d];
                num += act_vec[d] * w;
                den += act_vec[d];
            }
        }
        return num / den;
    }

    float u_readout(const std::vector<float>& act_vec) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) if (act_vec[d] > 1e-4f) { num += act_vec[d] * u_unc[d]; den += act_vec[d]; }
        return num / den;
    }

    float sens_val_est() const {
        float num = 0.0f, den = 0.12f;
        for (int s = 0; s < cfg.n_sens; ++s) if (a_s[s] > 1e-4f) { num += a_s[s] * w_sens_val[s]; den += a_s[s]; }
        return std::max(-1.0f, std::min(1.0f, num / den));
    }

    int step(const float* ext_sens, float h_phys = 0.0f, bool freeze_plast = false, bool suppress_action = false) {
        const int ns = cfg.n_sens, nd = cfg.n_deep, na = cfg.n_sites;
        float se = 0.0f;
        if (ext_sens) for (int k = 0; k < cfg.d_in; ++k) se += ext_sens[k] * ext_sens[k];
        bool is_quiet = (se < 1e-4f);

        std::vector<float> next_as(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float inp = 0.0f;
            if (!is_quiet) { const int r = s * cfg.d_in; for (int k = 0; k < cfg.d_in; ++k) inp += w_in[r+k] * ext_sens[k]; }
            float drv = inp - cfg.g_ei_s * i_s[s/4] - cfg.adapt_s * b_s[s] - 0.50f + cfg.bg_noise * rng.normal();
            next_as[s] = a_s[s] + (std::max(0.0f, std::min(1.6f, drv)) - a_s[s]) / cfg.tau_s;
            b_s[s] += (next_as[s] - b_s[s]) / cfg.tau_bs;
        }
        a_s.swap(next_as);
        for (int g = 0; g < ns/4; ++g) i_s[g] += (0.25f * (a_s[g*4]+a_s[g*4+1]+a_s[g*4+2]+a_s[g*4+3]) - i_s[g]) / cfg.tau_is;

        float mean_ad = 0.0f;
        for (int d = 0; d < nd; ++d) mean_ad += a_d[d];
        mean_ad /= float(nd);

        std::vector<float> next_ad(nd, 0.0f);
        for (int d = 0; d < nd; ++d) {
            float ff = 0.0f; const int r = d * ns;
            for (int s = 0; s < ns; ++s) if (w_sd[r+s] != 0.0f && a_s[s] > 1e-4f) ff += w_sd[r+s] * a_s[s];
            float drv = cfg.g_sd * ff - (cfg.g_ei_d * i_d[d/4] + 1.80f * mean_ad) - cfg.adapt_d * b_d[d] - 0.12f + cfg.bg_noise * rng.normal();
            next_ad[d] = a_d[d] + (std::max(0.0f, std::min(1.5f, drv)) - a_d[d]) / cfg.tau_d;
            b_d[d] += (next_ad[d] - b_d[d]) / cfg.tau_bd;
        }
        a_d.swap(next_ad);
        for (int g = 0; g < nd/4; ++g) i_d[g] += (0.25f * (a_d[g*4]+a_d[g*4+1]+a_d[g*4+2]+a_d[g*4+3]) - i_d[g]) / cfg.tau_id;

        // Experiential flux from TCM transitions (zero during quiet pause!)
        float d_tau_exp = 0.0f;
        if (!is_quiet) {
            float dh2 = 0.0f;
            for (int m = 0; m < 16; ++m) {
                float p = 0.0f; const int r = m * nd;
                for (int d = 0; d < nd; ++d) p += ctx_proj[r+d] * a_d[d];
                float nh = 0.96f * h_tcm[m] + 0.04f * std::tanh(2.5f * p);
                float df = nh - h_tcm[m]; dh2 += df * df; h_tcm[m] = nh;
            }
            d_tau_exp = std::sqrt(dh2) * 32.0f;
        }

        if (!freeze_plast) {
            if (cfg.enable_forget) {
                for (float& w : w_val_ctx) w *= cfg.forget_decay;
            } else if (cfg.enable_fixed_age) {
                float dec = std::exp(-cfg.fixed_v0);
                for (int d = 0; d < nd; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * dec;
            } else if (cfg.enable_reeval && d_tau_exp > 1e-5f) {
                for (int d = 0; d < nd; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * std::exp(-v_vol[d] * d_tau_exp);
            }
        }

        bool is_direct = (std::fabs(h_phys) > 0.15f);
        bool is_inspect = (!is_direct && h_phys < -0.02f && h_phys > -0.10f && last_action >= na && last_action_age <= 5);

        if (!freeze_plast && is_direct) {
            float sv = sens_val_est();
            float err_sv = h_phys - sv;
            for (int s = 0; s < ns; ++s) if (a_s[s] > 0.04f)
                w_sens_val[s] = std::max(-1.5f, std::min(1.5f, w_sens_val[s] + 0.20f * err_sv * a_s[s]));
        }

        bool has_ev = (is_direct || is_inspect);
        float ev_val = is_direct ? h_phys : (0.95f * sens_val_est());
        const std::vector<float>& cred_d = (last_action_age <= 6 && vec_norm(pre_act_d) > 0.15f) ? pre_act_d : a_d;

        if (!freeze_plast && has_ev) {
            auto g = ctx_weights();
            float pred_v = val_readout(cred_d);
            float pe = ev_val - pred_v;

            // Competitive latent context switching & reinstatement (ONLY when n_ctx > 1!)
            if (cfg.n_ctx > 1) {
                int best_k = 0; float best_err = 1e9f;
                int cur_k = int(std::max_element(c_ctx.begin(), c_ctx.end()) - c_ctx.begin());
                float cur_err = std::fabs(pe);
                for (int k = 0; k < cfg.n_ctx; ++k) {
                    float err_k = std::fabs(ev_val - val_readout(cred_d, k));
                    if (err_k < best_err) { best_err = err_k; best_k = k; }
                }
                // Check sign-consistent surprise (blocks switching on single iid noise sample!)
                float consistent_surp = 0.0f, cw = 1e-5f;
                for (int d = 0; d < nd; ++d) {
                    if (cred_d[d] > 0.05f) {
                        if (pe * prev_pe[d] > 0.02f) consistent_surp += cred_d[d] * std::fabs(pe);
                        cw += cred_d[d];
                    }
                }
                consistent_surp /= cw;
                // Reinstate existing context if it matches strongly OR spawn fresh context on confirmed shift
                if (best_k != cur_k && best_err + 0.25f < cur_err && (consistent_surp > 0.18f || cur_err > 0.72f)) {
                    for (int k = 0; k < cfg.n_ctx; ++k) c_ctx[k] *= 0.45f;
                    c_ctx[best_k] += 0.90f;
                } else if (cur_err > 0.58f && consistent_surp > 0.22f) {
                    int next_k = (cur_k + 1) % cfg.n_ctx;
                    for (int k = 0; k < cfg.n_ctx; ++k) c_ctx[k] *= 0.50f;
                    c_ctx[next_k] += 0.85f;
                }
                g = ctx_weights();
            }

            float pe_post = ev_val - val_readout(cred_d);
            float cpp_boost = (std::fabs(pe_post) > 0.45f) ? 2.2f : 1.0f;
            float eff_lr = (is_direct ? cfg.lr_val : (1.10f * cfg.lr_val)) * cpp_boost;

            for (int d = 0; d < nd; ++d) {
                float ad = cred_d[d];
                if (ad < 0.04f) continue;

                // Volatility update: Piray & Daw sign-consistent surprise autocorrelation vs drift/var
                if (cfg.enable_sign_vol) {
                    float same_sign = (pe * prev_pe[d] > 0.025f) ? 1.0f : 0.0f;
                    float opp_sign  = (pe * prev_pe[d] < -0.015f) ? 1.0f : 0.0f;
                    float v_target = cfg.v_min;
                    if (same_sign > 0.5f && std::fabs(pe) > 0.26f) v_target = cfg.v_max;
                    else if (opp_sign > 0.5f || std::fabs(pe) < 0.22f) v_target = cfg.v_min;
                    float av = (v_target < v_vol[d]) ? 0.58f : 0.45f;
                    v_vol[d] = (1.0f - av) * v_vol[d] + av * v_target;
                } else {
                    pe_drift[d] = 0.65f * pe_drift[d] + 0.35f * pe;
                    pe_var[d]   = 0.70f * pe_var[d]   + 0.30f * (pe * pe);
                    float ratio = (pe_drift[d] * pe_drift[d]) / (pe_var[d] + 0.04f);
                    float dsig  = std::max(0.0f, std::fabs(pe_drift[d]) - 0.18f) * 3.2f;
                    float v_target = cfg.v_min + (cfg.v_max - cfg.v_min) * std::min(1.0f, ratio * dsig);
                    float av = (v_target < v_vol[d]) ? 0.55f : 0.45f;
                    v_vol[d] = (1.0f - av) * v_vol[d] + av * v_target;
                }
                prev_pe[d] = 0.55f * prev_pe[d] + 0.45f * pe;

                if (std::fabs(pe) > 0.55f) u_unc[d] = std::min(1.0f, std::max(u_unc[d], 0.55f));
                else u_unc[d] *= std::max(0.04f, 1.0f - 0.85f * std::min(1.0f, ad));

                for (int k = 0; k < cfg.n_ctx; ++k) {
                    if (g[k] > 0.02f) {
                        float& wk = w_val_ctx[k * nd + d];
                        wk = std::max(-1.6f, std::min(1.6f, wk + eff_lr * g[k] * pe_post * ad));
                    }
                }
            }
        }

        // Bounded 8-channel action port with Epistemic Caution (INSPECT-first when uncertain & non-positive!)
        float val_now = val_readout(a_d);
        float u_now = u_readout(a_d);
        bool allow_insp = (cfg.enable_reeval || cfg.enable_fixed_age) && !cfg.enable_forget;

        int best_a = -1; float best_drive = -1e9f;
        for (int a = 0; a < na; ++a) {
            float drv = 0.0f; const int r = a * nd;
            for (int d = 0; d < nd; ++d) drv += w_da[r+d] * a_d[d];

            // Epistemic caution: once sensory-valence grounding exists (||w_sens_val|| > 0.35),
            // prefer safe INSPECT over risky ENGAGE when uncertain & non-positive!
            // Before grounding (brand-new infant organism), allow direct exploration to ground w_sens_val!
            float sens_grounded = vec_norm(w_sens_val);
            float val_gate = 0.0f;
            if (cfg.enable_epistemic_caution && allow_insp && sens_grounded > 0.35f) {
                float risk_adj_val = val_now - 0.25f * std::max(0.0f, u_now - 0.30f);
                val_gate = (risk_adj_val < -0.02f) ? 0.0f : std::max(0.0f, 0.90f + 1.80f * std::min(1.0f, risk_adj_val));
            } else {
                val_gate = (val_now < -0.10f) ? 0.0f : std::max(0.0f, 0.85f + 1.60f * std::min(1.0f, val_now));
            }
            r_act[a] = 0.72f * r_act[a] + 0.28f * std::max(0.0f, drv * val_gate - e_act[a]);
            e_act[a] *= cfg.eff_hab_decay;
            if (r_act[a] > best_drive) { best_drive = r_act[a]; best_a = a; }

            float mod_i = 0.0f;
            if (allow_insp) {
                float aversive_or_unfam = std::max(0.0f, 0.22f - val_now);
                float e_gate = cfg.u_epistemic_gain * std::max(0.0f, u_now - 0.30f) * (0.50f + 1.45f * aversive_or_unfam);
                mod_i = drv * e_gate - e_act[na + a];
            }
            r_act[na + a] = 0.72f * r_act[na + a] + 0.28f * std::max(0.0f, mod_i);
            e_act[na + a] *= cfg.eff_hab_decay;
            if (r_act[na + a] > best_drive) { best_drive = r_act[na + a]; best_a = na + a; }
        }

        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
            last_action_age = std::min(999, last_action_age + 1);
        } else if (!suppress_action && best_a >= 0 && best_drive > cfg.act_thresh) {
            chosen = best_a;
            act_refrac = cfg.act_refrac_ticks;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + cfg.eff_hab_add);
            pre_act_d = a_d;
            const int r = chosen * nd;
            for (int d = 0; d < nd; ++d) act_elig[r+d] = std::min(1.0f, act_elig[r+d] + a_d[d]);
            last_action = chosen;
            last_action_age = 0;
        } else {
            last_action_age = std::min(999, last_action_age + 1);
        }

        if (!freeze_plast) {
            bool is_miss = (!is_direct && !is_inspect && h_phys < -0.07f);
            for (int a = 0; a < na; ++a) {
                const int re = a * nd, ri = (na + a) * nd;
                float l1 = 0.0f;
                for (int d = 0; d < nd; ++d) {
                    float el = std::max(act_elig[re+d], act_elig[ri+d]);
                    if ((is_direct || is_inspect) && el > 0.02f)
                        w_da[re+d] = std::max(0.005f, std::min(0.65f, w_da[re+d] + cfg.lr_act * 1.15f * el));
                    else if (is_miss && el > 0.02f)
                        w_da[re+d] = std::max(0.005f, w_da[re+d] - 0.24f * el);
                    act_elig[re+d] *= 0.88f; act_elig[ri+d] *= 0.88f;
                    l1 += w_da[re+d];
                }
                if (l1 > 4.5f) { float sc = 4.5f / l1; for (int d = 0; d < nd; ++d) w_da[re+d] *= sc; }
            }
        }
        last_tick_action = chosen;
        tick++;
        return chosen;
    }
};

struct W2Metrics {
    std::string arm;
    uint64_t seed = 0;
    float net_homeo = 0.0f;
    float hazard_cost = 0.0f;
    float eraB_v1_eng = 0.0f;
    float eraB_v1_insp_first = 0.0f;
    float eraA2_v2_eng = 0.0f;
    float eraA2_v1_avoid = 0.0f;
    float insp_S = 0.0f, insp_N = 0.0f, insp_V = 0.0f;
    float stat_fa_insp = 0.0f, stat_fa_eng = 0.0f;
    // Direct Historical Preservation probe right at end of Era B (BEFORE Era A' returns!):
    // Does Context 0 STILL preserve Era-A's original sign (V1 < 0 AND V2 > 0) after full transient reset?
    float eraA_preserved_gap = 0.0f; // (val_ctx0(V2) - val_ctx0(V1)) probed at end of Era B!
    // OOD Fast-Shift generalization (unseen 2x faster shift schedule, ZERO retuning!)
    float ood_fast_netH = 0.0f;
};

static float probe_ctx0_val(SC14W2Organism clone, const std::vector<float>& cue) {
    clone.zero_all_transients(888888ULL);
    for (int t = 0; t < 8; ++t) clone.step(cue.data(), 0.0f, true, true);
    return clone.val_readout(clone.a_d, 0);
}

static W2Metrics run_arm(const std::string& arm, uint64_t seed, int ticks) {
    W2Metrics m; m.arm = arm; m.seed = seed;
    TemporalWorldConfig wcfg; wcfg.total_ticks = ticks; wcfg.stationary_control = false;
    TemporalMicrocosmWorld world; world.init(wcfg, seed * 1000003ULL + 17ULL);

    int s_S = world.find_site_by_archetype(ARCH_STABLE_DET);
    int s_N = world.find_site_by_archetype(ARCH_STABLE_NOIS);
    int s_V1 = world.find_site_by_archetype(ARCH_VOLATILE_1);
    int s_V2 = world.find_site_by_archetype(ARCH_VOLATILE_2);
    int t1_v1 = world.shift1_tick[s_V1], t2_v1 = world.shift2_tick[s_V1], t2_v2 = world.shift2_tick[s_V2];

    bool is_nat = (arm != "BAYES_VOL_BANDIT");
    SC14W2Organism org; BayesVolBandit bayes;
    auto make_cfg = [&]() {
        W2OrgConfig c;
        if (arm == "SC14_W2_UNIFIED")       { c.n_ctx = 3; c.enable_epistemic_caution = true;  c.enable_sign_vol = true; }
        else if (arm == "SC14_W2_NO_CTX_K1"){ c.n_ctx = 1; c.enable_epistemic_caution = true;  c.enable_sign_vol = true; }
        else if (arm == "SC14_W2_NO_SIGN")  { c.n_ctx = 3; c.enable_epistemic_caution = true;  c.enable_sign_vol = false; }
        else if (arm == "SC14_W2_NO_CAUT")  { c.n_ctx = 3; c.enable_epistemic_caution = false; c.enable_sign_vol = true; }
        else if (arm == "ORDINARY_FORGET")  { c.n_ctx = 1; c.enable_epistemic_caution = false; c.enable_reeval = false; c.enable_forget = true; }
        else if (arm == "FIXED_AGE_TIMER")  { c.n_ctx = 1; c.enable_epistemic_caution = true;  c.enable_reeval = false; c.enable_fixed_age = true; }
        return c;
    };
    if (is_nat) org.init(make_cfg(), seed * 2654435761ULL + 31ULL);
    else bayes.init(wcfg.d_in, wcfg.n_sites, seed * 2654435761ULL + 31ULL);

    int la = -1, wBv1=0, eBv1=0, wA2v1=0, eA2v1=0, wA2v2=0, eA2v2=0;
    int wS=0, iS=0, wN=0, iN=0, wV=0, iV=0;
    bool v1_found = false; int v1_mode = 0;
    bool probed_eraB = false;

    for (int t = 0; t < ticks; ++t) {
        auto wo = world.step(la);
        m.net_homeo += wo.h_phys;
        if (wo.event_kind == 3 && wo.h_phys < 0.0f) m.hazard_cost += wo.h_phys;
        int op = wo.opened_now_mask;
        for (int k = 0; k < wcfg.n_sites; ++k) if (op & (1 << k)) {
            if (k == s_S) wS++; else if (k == s_N) wN++; else wV++;
            if (k == s_V1) {
                if (t >= t1_v1 + 250 && t < t2_v1) wBv1++;
                else if (t >= t2_v1 + 250) wA2v1++;
            }
            if (k == s_V2 && t >= t2_v2 + 250) wA2v2++;
        }
        if (wo.event_kind == 3 && world.cur_conseq_rem == wcfg.conseq_dur - 1) {
            if (wo.active_site == s_V1) {
                if (t >= t1_v1 + 250 && t < t2_v1) eBv1++;
                else if (t >= t2_v1 + 250) eA2v1++;
                if (t >= t1_v1 && !v1_found) { v1_found = true; v1_mode = 1; }
            }
            if (wo.active_site == s_V2 && t >= t2_v2 + 250) eA2v2++;
        }
        if (wo.event_kind == 4 && world.cur_conseq_rem == 3) {
            if (wo.active_site == s_S) iS++; else if (wo.active_site == s_N) iN++; else iV++;
            if (wo.active_site == s_V1 && t >= t1_v1 && !v1_found) { v1_found = true; v1_mode = 2; }
        }
        if (is_nat) la = org.step(wo.sens.data(), wo.h_phys);
        else la = bayes.step(wo.sens, wo.h_phys);

        // Right BEFORE Era A' returns (end of Era B), probe preserved Era-A memory in Context 0!
        if (is_nat && !probed_eraB && t == std::min(t2_v1, t2_v2) - 20) {
            probed_eraB = true;
            float v_v2 = probe_ctx0_val(org, world.site_vec[s_V2]); // Era-A was +0.65
            float v_v1 = probe_ctx0_val(org, world.site_vec[s_V1]); // Era-A was -0.65
            m.eraA_preserved_gap = v_v2 - v_v1;
        }
    }
    m.eraB_v1_eng = wBv1 > 0 ? float(eBv1) / wBv1 : 0.0f;
    m.eraB_v1_insp_first = (v1_mode == 2) ? 1.0f : 0.0f;
    m.eraA2_v1_avoid = wA2v1 > 0 ? 1.0f - float(eA2v1) / wA2v1 : 1.0f;
    m.eraA2_v2_eng = wA2v2 > 0 ? float(eA2v2) / wA2v2 : 0.0f;
    m.insp_S = wS > 0 ? float(iS) / wS : 0.0f;
    m.insp_N = wN > 0 ? float(iN) / wN : 0.0f;
    m.insp_V = wV > 0 ? float(iV) / wV : 0.0f;

    // Stationary no-shift control
    {
        TemporalWorldConfig sc = wcfg; sc.stationary_control = true; sc.total_ticks = 4500;
        TemporalMicrocosmWorld sw; sw.init(sc, seed * 1000003ULL + 17ULL);
        int swS = sw.find_site_by_archetype(ARCH_STABLE_DET), swN = sw.find_site_by_archetype(ARCH_STABLE_NOIS), swV1 = sw.find_site_by_archetype(ARCH_VOLATILE_1);
        SC14W2Organism so; BayesVolBandit sb;
        if (is_nat) so.init(make_cfg(), seed * 2654435761ULL + 31ULL); else sb.init(sc.d_in, sc.n_sites, seed * 2654435761ULL + 31ULL);
        int sla = -1, hw=0, he=0, hi=0;
        for (int t = 0; t < sc.total_ticks; ++t) {
            auto wo = sw.step(sla);
            if (t >= 1500) {
                for (int k : {swS, swN, swV1}) if (wo.opened_now_mask & (1 << k)) hw++;
                if (wo.event_kind == 3 && sw.cur_conseq_rem == sc.conseq_dur - 1 && (wo.active_site==swS||wo.active_site==swN||wo.active_site==swV1)) he++;
                if (wo.event_kind == 4 && sw.cur_conseq_rem == 3 && (wo.active_site==swS||wo.active_site==swN||wo.active_site==swV1)) hi++;
            }
            sla = is_nat ? so.step(wo.sens.data(), wo.h_phys) : sb.step(wo.sens, wo.h_phys);
        }
        m.stat_fa_insp = hw > 0 ? float(hi) / hw : 0.0f;
        m.stat_fa_eng  = hw > 0 ? float(he) / hw : 0.0f;
    }

    // OOD Fast-Shift Generalization (unseen 2x faster shift timing, T=6000, ZERO retuning!)
    {
        TemporalWorldConfig fc = wcfg; fc.total_ticks = 6000;
        TemporalMicrocosmWorld fw; fw.init(fc, seed * 999983ULL + 43ULL);
        SC14W2Organism fo; BayesVolBandit fb;
        if (is_nat) fo.init(make_cfg(), seed * 2654435761ULL + 31ULL); else fb.init(fc.d_in, fc.n_sites, seed * 2654435761ULL + 31ULL);
        int fla = -1;
        for (int t = 0; t < fc.total_ticks; ++t) {
            auto wo = fw.step(fla);
            m.ood_fast_netH += wo.h_phys;
            fla = is_nat ? fo.step(wo.sens.data(), wo.h_phys) : fb.step(wo.sens, wo.h_phys);
        }
    }
    return m;
}

} // namespace sc14w2

int main(int argc, char** argv) {
    uint64_t seed_start = 220401; int n_seeds = 4; int ticks = 9000; int threads = 8;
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
        "SC14_W2_UNIFIED", "SC14_W2_NO_CTX_K1", "SC14_W2_NO_SIGN",
        "SC14_W2_NO_CAUT", "ORDINARY_FORGET", "FIXED_AGE_TIMER", "BAYES_VOL_BANDIT"
    };
    struct Job { int a, s; };
    std::vector<Job> jobs;
    for (int a = 0; a < int(arms.size()); ++a) for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s});
    std::vector<sc14w2::W2Metrics> res(jobs.size());
    std::atomic<size_t> nj{0};
    std::vector<std::thread> pool;
    for (int w = 0; w < std::min(threads, int(jobs.size())); ++w) {
        pool.emplace_back([&](){
            while (true) {
                size_t idx = nj.fetch_add(1); if (idx >= jobs.size()) break;
                res[idx] = sc14w2::run_arm(arms[jobs[idx].a], seed_start + jobs[idx].s, ticks);
            }
        });
    }
    for (auto& th : pool) th.join();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n=== SO-14 Track A Wave 2 (%s, host=%s, seeds=%llu..%llu, wall=%.2fs) ===\n",
                mode.c_str(), host.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start+n_seeds-1), wall);
    std::printf("%-19s %6s %7s %6s %5s %6s %6s | %5s %5s %5s | %5s %5s | %7s %7s\n",
                "Arm", "NetH", "HazCst", "B_V1E", "Insp1", "A2_V1A", "A2_V2E",
                "In_S", "In_N", "In_V", "StatI", "StatE", "EraA_G", "OOD_NetH");

    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"experiment\": \"SO14_TRACK_A_W2_REINSTATEMENT\",\n  \"mode\": \"" << mode << "\", \"host\": \"" << host
         << "\", \"seed_start\": " << seed_start << ", \"n_seeds\": " << n_seeds << ", \"wall_sec\": " << wall << ",\n  \"arm_summaries\": [\n";
    for (int a = 0; a < int(arms.size()); ++a) {
        auto mn = [&](auto fn){ double s=0; for (int i=0;i<n_seeds;++i) s+=fn(res[a*n_seeds+i]); return s/n_seeds; };
        double nH=mn([](auto& r){return r.net_homeo;}), hC=mn([](auto& r){return r.hazard_cost;});
        double bE=mn([](auto& r){return r.eraB_v1_eng;}), i1=mn([](auto& r){return r.eraB_v1_insp_first;});
        double a1=mn([](auto& r){return r.eraA2_v1_avoid;}), a2=mn([](auto& r){return r.eraA2_v2_eng;});
        double iS=mn([](auto& r){return r.insp_S;}), iN=mn([](auto& r){return r.insp_N;}), iV=mn([](auto& r){return r.insp_V;});
        double sI=mn([](auto& r){return r.stat_fa_insp;}), sE=mn([](auto& r){return r.stat_fa_eng;});
        double eG=mn([](auto& r){return r.eraA_preserved_gap;}), oH=mn([](auto& r){return r.ood_fast_netH;});
        std::printf("%-19s %6.2f %7.2f %6.3f %5.2f %6.3f %6.3f | %5.3f %5.3f %5.3f | %5.3f %5.3f | %7.3f %7.2f\n",
                    arms[a].c_str(), nH, hC, bE, i1, a1, a2, iS, iN, iV, sI, sE, eG, oH);
        json << "    {\"arm\": \"" << arms[a] << "\", \"net_homeo\": " << nH << ", \"hazard_cost\": " << hC
             << ", \"eraB_v1_eng\": " << bE << ", \"eraB_v1_insp_first\": " << i1
             << ", \"eraA2_v1_avoid\": " << a1 << ", \"eraA2_v2_eng\": " << a2
             << ", \"insp_S\": " << iS << ", \"insp_N\": " << iN << ", \"insp_V\": " << iV
             << ", \"stat_fa_insp\": " << sI << ", \"stat_fa_eng\": " << sE
             << ", \"eraA_preserved_gap\": " << eG << ", \"ood_fast_netH\": " << oH << "}"
             << (a+1<int(arms.size()) ? "," : "") << "\n";
    }
    json << "  ]\n}\n";
    if (!out_path.empty()) { std::ofstream f(out_path); f << json.str(); }
    return 0;
}
