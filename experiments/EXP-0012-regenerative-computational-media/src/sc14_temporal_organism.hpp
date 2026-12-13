#pragma once
// ============================================================================
// SC14_TEMPORAL_ORGANISM — Continuing Native Medium with Temporal Validity,
// Experiential Reevaluation, Latent-Context / Dual-Trace Preservation &
// Endogenous Epistemic Inspection (I29)
// ============================================================================
// Strictly nonlinguistic: receives ONLY continuous ext_sens[d_in] and scalar
// h_phys. Zero host regime IDs, zero site indices, zero volatility labels.
// ============================================================================

#include "sc14_temporal_world.hpp"
#include <cmath>
#include <numeric>

namespace sc14 {

enum OrganismMode : int {
    MODE_M1_LATENT_CTX      = 0, // Competitive slow-attractor context c[K] + drift/var volatility + experiential flux
    MODE_M2_DUAL_TRACE      = 1, // Protected slow core + TCM-drifting fast overlay + sign-autocorr volatility
    MODE_NO_REEVAL_PERSIST  = 2, // Persistent memory, zero temporal validity / epistemic INSPECT (SO-13 trap)
    MODE_ORDINARY_FORGET    = 3, // Uniform passive synaptic weight decay (tests owner's anti-forgetting hypothesis)
    MODE_FIXED_AGE_TIMER    = 4  // Naive physical-clock hazard u(t+1)=1-(1-u)*exp(-v0*dt_phys) with fixed v0
};

struct TemporalOrgConfig {
    int d_in = 64;
    int n_sens = 96;
    int n_deep = 192;
    int n_sites = 4;             // 4 ENGAGE channels (0..3) + 4 INSPECT channels (4..7) = 8 motor channels
    int n_ctx = 3;               // Latent context attractors for M1 (unlabeled!)
    OrganismMode mode = MODE_M1_LATENT_CTX;

    // Fast/slow regional timescales
    float tau_s = 2.5f;
    float tau_is = 1.5f;
    float tau_bs = 14.0f;
    float tau_d = 6.0f;
    float tau_id = 2.2f;
    float tau_bd = 24.0f;

    // Gains & local E/I
    float g_sd = 1.55f;
    float g_ei_s = 1.30f;
    float g_ei_d = 1.25f;
    float adapt_s = 1.05f;
    float adapt_d = 1.15f;
    float bg_noise = 0.008f;

    // Plasticity & temporal validity parameters
    float lr_val = 0.34f;
    float lr_act = 0.18f;
    float lr_insp = 0.16f;
    float forget_decay = 0.9990f;    // used ONLY in MODE_ORDINARY_FORGET (~half-life ~700 ticks)
    float fixed_v0 = 0.0020f;        // used ONLY in MODE_FIXED_AGE_TIMER (physical tick hazard)
    float v_min = 0.00005f;          // floor volatility for confirmed stable/noisy-stable relations
    float v_max = 0.0320f;           // ceiling volatility for learned volatile relations
    float v_init = 0.0035f;          // initial prior volatility before experience distinguishes S/N/V
    float u_epistemic_gain = 2.60f;  // gain from local uncertainty u_unc to INSPECT motor channel

    // Bounded action port
    float act_thresh = 0.050f;
    int act_refrac_ticks = 12;
    float eff_hab_decay = 0.92f;
    float eff_hab_add = 0.32f;
};

struct TemporalStepInfo {
    int action = -1;                 // -1=ABSTAIN, 0..3=ENGAGE_k, 4..7=INSPECT_k
    float s_mean = 0.0f;
    float d_mean = 0.0f;
    float val_readout = 0.0f;
    float u_readout = 0.0f;
    float v_readout = 0.0f;
    float max_eng_drive = 0.0f;
    float max_insp_drive = 0.0f;
    bool quiet = false;
    bool finite_ok = true;
};

class SC14TemporalOrganism {
public:
    TemporalOrgConfig cfg;
    Rng64 rng;
    int tick = 0;

    // Regional fast/slow activity
    std::vector<float> a_s, i_s, b_s;
    std::vector<float> a_d, i_d, b_d;

    // Fixed sparse sensory receptive fields & S->D projection
    std::vector<float> w_in;         // [n_sens * d_in]
    std::vector<float> w_sd;         // [n_deep * n_sens]

    // Value memory:
    // - M1 uses K context-gated banks w_val_ctx[n_ctx * n_deep] + slow context state c_ctx[n_ctx]
    // - M2 uses protected slow core w_val_slow[n_deep] + TCM-drifting fast overlay w_val_fast[n_deep]
    // - Other modes use w_val_ctx[0..n_deep-1]
    std::vector<float> w_val_ctx;    // [n_ctx * n_deep]
    std::vector<float> w_val_slow;   // [n_deep] (M2 protected slow core)
    std::vector<float> w_val_fast;   // [n_deep] (M2 context-gated fast overlay)
    std::vector<float> imp_d;        // [n_deep] metaplastic protection
    std::vector<float> c_ctx;        // [n_ctx] M1 competitive latent context
    std::vector<float> h_tcm;        // [16] M2/M1 drifting temporal context vector (experiential flux!)
    std::vector<float> ctx_proj;     // [16 * n_deep] fixed random projection for TCM context
    std::vector<float> ctx_key;      // [16 * n_deep] M2 learned context gate for fast overlay

    // Learned sensory-state valence (allows INSPECT sensory reveal to inform value without hazard!)
    std::vector<float> w_sens_val;   // [n_sens]

    // Local temporal validity & volatility state (per deep unit — distributed, no site IDs!)
    std::vector<float> u_unc;        // [n_deep] current applicability uncertainty in [0, 1]
    std::vector<float> v_vol;        // [n_deep] learned local volatility (drift-to-noise or sign-autocorr)
    std::vector<float> pe_drift;     // [n_deep] slow signed PE EMA (M1 drift detector)
    std::vector<float> pe_var;       // [n_deep] fast PE^2 EMA (M1 stochasticity detector)
    std::vector<float> prev_pe;      // [n_deep] previous PE sign (M2 sign-consistency detector)
    std::vector<float> conf_count;   // [n_deep] local evidential confirmation count

    // Bounded 8-channel motor port: 0..3 ENGAGE, 4..7 INSPECT
    std::vector<float> w_da_eng;     // [n_sites * n_deep]
    std::vector<float> w_da_insp;    // [n_sites * n_deep]
    std::vector<float> r_act;        // [2 * n_sites]
    std::vector<float> e_act;        // [2 * n_sites]
    std::vector<float> act_elig;     // [2 * n_sites * n_deep]
    std::vector<float> pre_act_d;    // [n_deep] deep snapshot right before action for credit assignment
    int act_refrac = 0;
    int last_action = -1;
    int last_action_age = 999;
    int last_tick_action = -1; // exact action emitted on most recent tick (for bit-exact resume!)

    // Neuromodulators & experiential flux trackers
    float nu_ne = 0.0f;
    float nu_da = 0.0f;
    float pe_ema = 0.10f;
    float prev_pe_ema = 0.10f;
    float exp_flux_ema = 0.0f;

    SC14TemporalOrganism() = default;

    void init(const TemporalOrgConfig& c, uint64_t org_seed) {
        cfg = c;
        rng = Rng64(org_seed);
        tick = 0;

        const int ns = cfg.n_sens;
        const int nd = cfg.n_deep;
        const int na = cfg.n_sites;

        a_s.assign(ns, 0.0f);
        i_s.assign(ns / 4, 0.0f);
        b_s.assign(ns, 0.0f);
        a_d.assign(nd, 0.0f);
        i_d.assign(nd / 4, 0.0f);
        b_d.assign(nd, 0.0f);

        w_in.assign(ns * cfg.d_in, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float n2 = 1e-6f;
            for (int k = 0; k < cfg.d_in; ++k) {
                float v = rng.normal();
                w_in[s * cfg.d_in + k] = v;
                n2 += v * v;
            }
            float inv = 4.2f / std::sqrt(n2);
            for (int k = 0; k < cfg.d_in; ++k) w_in[s * cfg.d_in + k] *= inv;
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
        w_val_slow.assign(nd, 0.0f);
        w_val_fast.assign(nd, 0.0f);
        imp_d.assign(nd, 0.0f);
        c_ctx.assign(cfg.n_ctx, 0.0f);
        c_ctx[0] = 1.0f; // start in first context attractor
        h_tcm.assign(16, 0.0f);
        ctx_proj.assign(16 * nd, 0.0f);
        for (int i = 0; i < 16 * nd; ++i) ctx_proj[i] = rng.normal() / std::sqrt(static_cast<float>(nd));
        ctx_key.assign(16 * nd, 0.0f);

        w_sens_val.assign(ns, 0.0f);

        u_unc.assign(nd, 0.45f); // initially uncertain about unfamiliar world
        v_vol.assign(nd, cfg.v_init);
        pe_drift.assign(nd, 0.0f);
        pe_var.assign(nd, 0.04f);
        prev_pe.assign(nd, 0.0f);
        conf_count.assign(nd, 0.0f);

        w_da_eng.assign(na * nd, 0.0f);
        w_da_insp.assign(na * nd, 0.0f);
        for (int a = 0; a < na; ++a) {
            for (int d = 0; d < nd; ++d) {
                float w0 = 0.06f + 0.02f * rng.uniform();
                w_da_eng[a * nd + d] = w0;
                w_da_insp[a * nd + d] = w0;
            }
        }
        r_act.assign(2 * na, 0.0f);
        e_act.assign(2 * na, 0.0f);
        act_elig.assign(2 * na * nd, 0.0f);
        pre_act_d.assign(nd, 0.0f);
        act_refrac = 0;
        last_action = -1;
        last_action_age = 999;
        last_tick_action = -1;

        nu_ne = 0.0f;
        nu_da = 0.0f;
        pe_ema = 0.10f;
        prev_pe_ema = 0.10f;
        exp_flux_ema = 0.0f;
    }

    // FULL transient reset on diagnostic clones (fixes SO-13's incomplete reset!)
    void zero_all_transients(uint64_t std_rng_seed = 777777ULL) {
        std::fill(a_s.begin(), a_s.end(), 0.0f);
        std::fill(i_s.begin(), i_s.end(), 0.0f);
        std::fill(b_s.begin(), b_s.end(), 0.0f);
        std::fill(a_d.begin(), a_d.end(), 0.0f);
        std::fill(i_d.begin(), i_d.end(), 0.0f);
        std::fill(b_d.begin(), b_d.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f);
        std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        std::fill(pre_act_d.begin(), pre_act_d.end(), 0.0f);
        act_refrac = 0;
        last_action = -1;
        last_action_age = 999;
        last_tick_action = -1;
        nu_ne = 0.0f;
        nu_da = 0.0f;
        pe_ema = 0.10f;
        prev_pe_ema = 0.10f;
        exp_flux_ema = 0.0f;
        rng = Rng64(std_rng_seed);
    }

    std::vector<float> context_weights() const {
        std::vector<float> g(cfg.n_ctx, 0.0f);
        if (cfg.mode != MODE_M1_LATENT_CTX) {
            g[0] = 1.0f;
            return g;
        }
        float mx = *std::max_element(c_ctx.begin(), c_ctx.end());
        float s = 0.0f;
        for (int k = 0; k < cfg.n_ctx; ++k) {
            g[k] = std::exp(4.5f * (c_ctx[k] - mx));
            s += g[k];
        }
        for (int k = 0; k < cfg.n_ctx; ++k) g[k] /= std::max(1e-7f, s);
        return g;
    }

    float effective_val_weight(int d, const std::vector<float>& g) const {
        if (cfg.mode == MODE_M1_LATENT_CTX) {
            float w = 0.0f;
            for (int k = 0; k < cfg.n_ctx; ++k) w += g[k] * w_val_ctx[k * cfg.n_deep + d];
            return w;
        } else if (cfg.mode == MODE_M2_DUAL_TRACE) {
            float gate = 0.0f;
            for (int m = 0; m < 16; ++m) gate += h_tcm[m] * ctx_key[m * cfg.n_deep + d];
            gate = std::tanh(2.5f * gate);
            return w_val_slow[d] + gate * w_val_fast[d];
        } else {
            return w_val_ctx[d];
        }
    }

    float valence_readout(const std::vector<float>& act_vec) const {
        auto g = context_weights();
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) {
            if (act_vec[d] > 1e-4f) {
                num += act_vec[d] * effective_val_weight(d, g);
                den += act_vec[d];
            }
        }
        return num / den;
    }

    float uncertainty_readout(const std::vector<float>& act_vec) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) {
            if (act_vec[d] > 1e-4f) {
                num += act_vec[d] * u_unc[d];
                den += act_vec[d];
            }
        }
        return num / den;
    }

    float volatility_readout(const std::vector<float>& act_vec) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) {
            if (act_vec[d] > 1e-4f) {
                num += act_vec[d] * v_vol[d];
                den += act_vec[d];
            }
        }
        return num / den;
    }

    // Readout sensory-grounded valence estimate (learned purely from prior ENGAGE h_phys!)
    float sensory_value_estimate() const {
        float num = 0.0f, den = 0.12f;
        for (int s = 0; s < cfg.n_sens; ++s) {
            if (a_s[s] > 1e-4f) {
                num += a_s[s] * w_sens_val[s];
                den += a_s[s];
            }
        }
        return std::max(-1.0f, std::min(1.0f, num / den));
    }

    TemporalStepInfo step(const float* ext_sens, float h_phys = 0.0f,
                          bool freeze_plast = false, bool suppress_action = false) {
        TemporalStepInfo info;
        const int ns = cfg.n_sens;
        const int nd = cfg.n_deep;
        const int na = cfg.n_sites;

        float sens_energy = 0.0f;
        if (ext_sens != nullptr) {
            for (int k = 0; k < cfg.d_in; ++k) sens_energy += ext_sens[k] * ext_sens[k];
        }
        bool is_quiet = (sens_energy < 1e-4f);

        // 1. Update R_sens (fast local E/I sheet)
        std::vector<float> next_as(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float inp = 0.0f;
            if (!is_quiet) {
                const int row = s * cfg.d_in;
                for (int k = 0; k < cfg.d_in; ++k) inp += w_in[row + k] * ext_sens[k];
            }
            float inh = cfg.g_ei_s * i_s[s / 4];
            float drive = inp - inh - cfg.adapt_s * b_s[s] - 0.50f + cfg.bg_noise * rng.normal();
            float target = std::max(0.0f, std::min(1.6f, drive));
            next_as[s] = a_s[s] + (target - a_s[s]) / cfg.tau_s;
            b_s[s] += (next_as[s] - b_s[s]) / cfg.tau_bs;
        }
        a_s.swap(next_as);
        for (int g = 0; g < ns / 4; ++g) {
            float sum_e = a_s[g*4] + a_s[g*4+1] + a_s[g*4+2] + a_s[g*4+3];
            i_s[g] += (0.25f * sum_e - i_s[g]) / cfg.tau_is;
        }

        // 2. Update R_deep (slow associative sheet)
        float mean_ad = 0.0f;
        for (int d = 0; d < nd; ++d) mean_ad += a_d[d];
        mean_ad /= static_cast<float>(nd);

        std::vector<float> next_ad(nd, 0.0f);
        for (int d = 0; d < nd; ++d) {
            float ff = 0.0f;
            const int row = d * ns;
            for (int s = 0; s < ns; ++s) {
                if (w_sd[row + s] != 0.0f && a_s[s] > 1e-4f) ff += w_sd[row + s] * a_s[s];
            }
            ff *= cfg.g_sd;
            float inh = cfg.g_ei_d * i_d[d / 4] + 1.80f * mean_ad;
            float drive = ff - inh - cfg.adapt_d * b_d[d] - 0.12f + cfg.bg_noise * rng.normal();
            float target = std::max(0.0f, std::min(1.5f, drive));
            next_ad[d] = a_d[d] + (target - a_d[d]) / cfg.tau_d;
            b_d[d] += (next_ad[d] - b_d[d]) / cfg.tau_bd;
        }
        a_d.swap(next_ad);
        for (int g = 0; g < nd / 4; ++g) {
            float sum_e = a_d[g*4] + a_d[g*4+1] + a_d[g*4+2] + a_d[g*4+3];
            i_d[g] += (0.25f * sum_e - i_d[g]) / cfg.tau_id;
        }

        // 3. Drifting Temporal Context h_tcm & Experiential Flux (separates physical vs experiential time!)
        float d_tau_exp = 0.0f;
        if (!is_quiet) {
            float d_h2 = 0.0f;
            for (int m = 0; m < 16; ++m) {
                float proj = 0.0f;
                const int row = m * nd;
                for (int d = 0; d < nd; ++d) proj += ctx_proj[row + d] * a_d[d];
                float nh = 0.96f * h_tcm[m] + 0.04f * std::tanh(2.5f * proj);
                float diff = nh - h_tcm[m];
                d_h2 += diff * diff;
                h_tcm[m] = nh;
            }
            d_tau_exp = std::sqrt(d_h2) * 32.0f; // experiential flux strictly from sensory/context transitions!
        } else {
            // During physical quiet pause, experiential flux is ~0 (does NOT advance experiential clock!)
            d_tau_exp = 0.0f;
        }
        exp_flux_ema = 0.95f * exp_flux_ema + 0.05f * d_tau_exp;

        // 4. Advance Temporal Validity Uncertainty u_unc (mode-dependent!)
        if (!freeze_plast) {
            if (cfg.mode == MODE_ORDINARY_FORGET) {
                // Ordinary synaptic forgetting: uniform passive decay of durable weights!
                for (int d = 0; d < nd; ++d) w_val_ctx[d] *= cfg.forget_decay;
                for (int i = 0; i < na * nd; ++i) w_da_eng[i] = 0.08f + cfg.forget_decay * (w_da_eng[i] - 0.08f);
            } else if (cfg.mode == MODE_FIXED_AGE_TIMER) {
                // Naive physical-time hazard: advances EVERY physical tick (even in quiet pause!) with fixed v0
                float decay = std::exp(-cfg.fixed_v0);
                for (int d = 0; d < nd; ++d) {
                    u_unc[d] = 1.0f - (1.0f - u_unc[d]) * decay;
                }
            } else if (cfg.mode == MODE_M1_LATENT_CTX || cfg.mode == MODE_M2_DUAL_TRACE) {
                // Predictive x Experiential time: advances ONLY with experiential flux scaled by learned local volatility v_vol[d]!
                if (d_tau_exp > 1e-5f) {
                    for (int d = 0; d < nd; ++d) {
                        float hazard = std::exp(-v_vol[d] * d_tau_exp);
                        u_unc[d] = 1.0f - (1.0f - u_unc[d]) * hazard;
                    }
                }
            }
        }

        // 5. Outcome-Driven Learning, Volatility Estimation & Context Switching
        // Detect either direct physical outcome (|h_phys| > 0.15) OR safe INSPECT sensory outcome
        // (small metabolic cost h_phys ~ -0.06 right after an INSPECT action, with sensory state readout!)
        bool is_direct_outcome = (std::fabs(h_phys) > 0.15f);
        bool is_inspect_outcome = (!is_direct_outcome && h_phys < -0.02f && h_phys > -0.10f &&
                                   last_action >= na && last_action_age <= 5);

        // Learn grounded sensory-state valence from direct physical outcomes (zero labels!)
        if (!freeze_plast && is_direct_outcome) {
            float sv = sensory_value_estimate();
            float err_sv = h_phys - sv;
            for (int s = 0; s < ns; ++s) {
                if (a_s[s] > 0.04f) {
                    w_sens_val[s] = std::max(-1.5f, std::min(1.5f, w_sens_val[s] + 0.18f * err_sv * a_s[s]));
                }
            }
        }

        // Target evidence value: direct h_phys OR sensory-grounded INSPECT readout
        bool has_evidence = (is_direct_outcome || is_inspect_outcome);
        float ev_val = is_direct_outcome ? h_phys : (0.95f * sensory_value_estimate());
        // Use pre-action deep representation if available (binds site precursor -> consequence!)
        const std::vector<float>& cred_d = (last_action_age <= 6 && vec_norm(pre_act_d) > 0.15f) ? pre_act_d : a_d;

        if (!freeze_plast && has_evidence) {
            auto g = context_weights();
            float pred_v = valence_readout(cred_d);
            float pe = ev_val - pred_v;

            // M1: Latent-Context Switching & Reinstatement (Bouton 2004 / Gershman et al. 2010)
            if (cfg.mode == MODE_M1_LATENT_CTX) {
                int best_k = 0;
                float best_err = 1e9f;
                int cur_k = static_cast<int>(std::max_element(c_ctx.begin(), c_ctx.end()) - c_ctx.begin());
                float cur_err = std::fabs(pe);

                for (int k = 0; k < cfg.n_ctx; ++k) {
                    float num = 0.0f, den = 0.08f;
                    for (int d = 0; d < nd; ++d) {
                        if (cred_d[d] > 1e-4f) { num += cred_d[d] * w_val_ctx[k * nd + d]; den += cred_d[d]; }
                    }
                    float err_k = std::fabs(ev_val - num / den);
                    if (err_k < best_err) { best_err = err_k; best_k = k; }
                }

                float active_drift = 0.0f, active_w = 1e-5f;
                for (int d = 0; d < nd; ++d) {
                    if (cred_d[d] > 0.05f) {
                        active_drift += cred_d[d] * std::fabs(pe_drift[d]);
                        active_w += cred_d[d];
                    }
                }
                active_drift /= active_w;

                // Switch / reinstate context when another bank matches much better OR sustained directional drift confirms shift
                if (best_k != cur_k && best_err + 0.25f < cur_err && (active_drift > 0.18f || cur_err > 0.70f)) {
                    for (int k = 0; k < cfg.n_ctx; ++k) c_ctx[k] *= 0.55f;
                    c_ctx[best_k] += 0.75f;
                } else if (cur_err > 0.60f && active_drift > 0.24f) {
                    int next_k = (cur_k + 1) % cfg.n_ctx;
                    for (int k = 0; k < cfg.n_ctx; ++k) c_ctx[k] *= 0.60f;
                    c_ctx[next_k] += 0.65f;
                }
                g = context_weights();
            }

            float pred_v_post = valence_readout(cred_d);
            float pe_post = ev_val - pred_v_post;
            // Nassar (2010/2012) surprise-boosted learning rate: strong contradictory INSPECT/ENGAGE revises rapidly!
            float cpp_boost = (std::fabs(pe_post) > 0.45f) ? 2.2f : 1.0f;
            float eff_lr = (is_direct_outcome ? cfg.lr_val : (1.05f * cfg.lr_val)) * cpp_boost;

            for (int d = 0; d < nd; ++d) {
                float ad = cred_d[d];
                if (ad < 0.04f) continue;

                // Update local volatility estimator (Piray & Daw 2021 separation!)
                if (cfg.mode == MODE_M1_LATENT_CTX) {
                    pe_drift[d] = 0.65f * pe_drift[d] + 0.35f * pe;
                    pe_var[d]   = 0.70f * pe_var[d]   + 0.30f * (pe * pe);
                    float ratio = (pe_drift[d] * pe_drift[d]) / (pe_var[d] + 0.04f);
                    // Elevated ONLY when directional drift dominates variance AND |pe_drift| is non-trivial!
                    float drift_sig = std::max(0.0f, std::fabs(pe_drift[d]) - 0.18f) * 3.2f;
                    float v_target = cfg.v_min + (cfg.v_max - cfg.v_min) * std::min(1.0f, ratio * drift_sig);
                    float alpha_v = (v_target < v_vol[d]) ? 0.55f : 0.45f;
                    v_vol[d] = (1.0f - alpha_v) * v_vol[d] + alpha_v * v_target;
                } else if (cfg.mode == MODE_M2_DUAL_TRACE) {
                    float same_sign = (pe * prev_pe[d] > 0.03f) ? 1.0f : 0.0f;
                    float opp_sign  = (pe * prev_pe[d] < -0.02f) ? 1.0f : 0.0f;
                    float v_target = cfg.v_min;
                    if (same_sign > 0.5f && std::fabs(pe) > 0.28f) v_target = cfg.v_max;
                    else if (opp_sign > 0.5f || std::fabs(pe) < 0.22f) v_target = cfg.v_min;
                    float alpha_v = (v_target < v_vol[d]) ? 0.55f : 0.45f;
                    v_vol[d] = (1.0f - alpha_v) * v_vol[d] + alpha_v * v_target;
                    prev_pe[d] = 0.60f * prev_pe[d] + 0.40f * pe;
                }

                // Confirming evidence lowers current validity uncertainty u_unc[d];
                // strong contradictory evidence keeps uncertainty elevated until resolved!
                conf_count[d] += ad;
                if (std::fabs(pe) > 0.55f) {
                    u_unc[d] = std::min(1.0f, std::max(u_unc[d], 0.55f));
                } else {
                    u_unc[d] *= std::max(0.04f, 1.0f - 0.85f * std::min(1.0f, ad));
                }

                // Update durable value weights according to mode
                if (cfg.mode == MODE_M1_LATENT_CTX) {
                    for (int k = 0; k < cfg.n_ctx; ++k) {
                        if (g[k] > 0.02f) {
                            float& wk = w_val_ctx[k * nd + d];
                            wk = std::max(-1.6f, std::min(1.6f, wk + eff_lr * g[k] * pe_post * ad));
                        }
                    }
                } else if (cfg.mode == MODE_M2_DUAL_TRACE) {
                    // Protected slow core learns initially and becomes metaplastic; fast overlay handles context reversal
                    float prot = imp_d[d] / (0.18f + imp_d[d]);
                    float slow_move = 1.0f - 0.88f * prot;
                    w_val_slow[d] = std::max(-1.5f, std::min(1.5f, w_val_slow[d] + eff_lr * 0.75f * slow_move * pe_post * ad));
                    imp_d[d] = std::min(1.0f, imp_d[d] + 0.06f * ad * std::fabs(ev_val));

                    float gate = 0.0f;
                    for (int m = 0; m < 16; ++m) gate += h_tcm[m] * ctx_key[m * nd + d];
                    float g_t = std::tanh(2.5f * gate);
                    // Update fast overlay & its context key toward current TCM context
                    w_val_fast[d] = std::max(-1.8f, std::min(1.8f, w_val_fast[d] + eff_lr * 1.15f * pe_post * ad * (g_t >= 0.0f ? 1.0f : -1.0f)));
                    for (int m = 0; m < 16; ++m) {
                        ctx_key[m * nd + d] = std::max(-1.0f, std::min(1.0f, ctx_key[m * nd + d] + 0.06f * ad * h_tcm[m] * (pe_post * w_val_fast[d] >= 0.0f ? 1.0f : -1.0f)));
                    }
                } else {
                    // Single-bank persistent / forgetting / fixed-age
                    w_val_ctx[d] = std::max(-1.6f, std::min(1.6f, w_val_ctx[d] + eff_lr * pe_post * ad));
                }
            }
        }

        // 6. Bounded 8-Channel Action Port (0..3 ENGAGE, 4..7 INSPECT)
        float val_now = valence_readout(a_d);
        float u_now   = uncertainty_readout(a_d);
        float v_now   = volatility_readout(a_d);
        bool allow_epistemic = (cfg.mode == MODE_M1_LATENT_CTX || cfg.mode == MODE_M2_DUAL_TRACE || cfg.mode == MODE_FIXED_AGE_TIMER);

        float best_eng = -1e9f, best_insp = -1e9f;
        int best_a = -1;
        float best_drive = -1e9f;

        for (int a = 0; a < na; ++a) {
            float drv = 0.0f;
            const int row = a * nd;
            for (int d = 0; d < nd; ++d) drv += w_da_eng[row + d] * a_d[d];
            // ENGAGE gated by positive predicted valence (strong avoidance when val_now < -0.10!)
            float val_gate = (val_now < -0.10f) ? 0.0f : std::max(0.0f, 0.85f + 1.60f * std::min(1.0f, val_now));
            float mod_e = drv * val_gate - e_act[a];
            r_act[a] = 0.72f * r_act[a] + 0.28f * std::max(0.0f, mod_e);
            e_act[a] *= cfg.eff_hab_decay;
            if (r_act[a] > best_eng) best_eng = r_act[a];
            if (r_act[a] > best_drive) { best_drive = r_act[a]; best_a = a; }

            // INSPECT uses the SAME learned spatial target map (w_da_eng) gated by epistemic uncertainty u_now
            // when valence is aversive or ambiguous (dorsal target map + ventral epistemic gate)!
            float mod_i = 0.0f;
            if (allow_epistemic) {
                float aversive_doubt = std::max(0.0f, 0.15f - val_now);
                float epist_gate = cfg.u_epistemic_gain * std::max(0.0f, u_now - 0.34f) * (0.45f + 1.45f * aversive_doubt);
                mod_i = drv * epist_gate - e_act[na + a];
            }
            r_act[na + a] = 0.72f * r_act[na + a] + 0.28f * std::max(0.0f, mod_i);
            e_act[na + a] *= cfg.eff_hab_decay;
            if (r_act[na + a] > best_insp) best_insp = r_act[na + a];
            if (r_act[na + a] > best_drive) { best_drive = r_act[na + a]; best_a = na + a; }
        }

        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_drive > cfg.act_thresh) {
            chosen = best_a;
            act_refrac = cfg.act_refrac_ticks;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + cfg.eff_hab_add);
            pre_act_d = a_d;
            const int row = chosen * nd;
            for (int d = 0; d < nd; ++d) act_elig[row + d] = std::min(1.0f, act_elig[row + d] + a_d[d]);
            last_action = chosen;
            last_action_age = 0;
        } else {
            last_action_age = std::min(999, last_action_age + 1);
        }

        // Local motor-port plasticity (learns which motor channel reaches which sensory assembly!)
        if (!freeze_plast) {
            bool is_miss = (!is_direct_outcome && !is_inspect_outcome && h_phys < -0.07f);
            for (int a = 0; a < na; ++a) {
                const int row_e = a * nd;
                const int row_i = (na + a) * nd;
                float l1_e = 0.0f;
                for (int d = 0; d < nd; ++d) {
                    float el = std::max(act_elig[row_e + d], act_elig[row_i + d]);
                    if ((is_direct_outcome || is_inspect_outcome) && el > 0.02f) {
                        w_da_eng[row_e + d] = std::max(0.005f, std::min(0.65f, w_da_eng[row_e + d] + cfg.lr_act * 1.10f * el));
                    } else if (is_miss && el > 0.02f) {
                        w_da_eng[row_e + d] = std::max(0.005f, w_da_eng[row_e + d] - 0.22f * el);
                    }
                    act_elig[row_e + d] *= 0.88f;
                    act_elig[row_i + d] *= 0.88f;
                    l1_e += w_da_eng[row_e + d];
                }
                if (l1_e > 4.5f) { float sc = 4.5f / l1_e; for (int d = 0; d < nd; ++d) w_da_eng[row_e + d] *= sc; }
            }
        }

        // 7. Summaries & real std::isfinite check
        float sm = 0.0f, dm = 0.0f;
        bool fin = std::isfinite(val_now) && std::isfinite(u_now) && std::isfinite(v_now);
        for (int s = 0; s < ns; ++s) { sm += a_s[s]; fin = fin && std::isfinite(a_s[s]); }
        for (int d = 0; d < nd; ++d) { dm += a_d[d]; fin = fin && std::isfinite(a_d[d]) && std::isfinite(u_unc[d]); }
        info.action = chosen;
        last_tick_action = chosen;
        info.s_mean = sm / static_cast<float>(ns);
        info.d_mean = dm / static_cast<float>(nd);
        info.val_readout = val_now;
        info.u_readout = u_now;
        info.v_readout = v_now;
        info.max_eng_drive = std::max(0.0f, best_eng);
        info.max_insp_drive = std::max(0.0f, best_insp);
        info.quiet = (info.s_mean < 0.035f && info.d_mean < 0.045f);
        info.finite_ok = fin;
        tick++;
        return info;
    }

    // ========================================================================
    // UNCONFOUNDED SAME-SUBSPACE EQUAL-L2 CAUSAL TRANSPLANT vs SHAM_ORTHO
    // Fixes SO-13's unequal deep displacement (zero 0.5*norm cap, zero b_s dump!)
    // ========================================================================
    struct TransplantStats {
        float target_l2 = 0.0f;
        float achieved_l2 = 0.0f;
    };

    // Elevate uncertainty u_unc selectively along a target assembly pattern (e.g., volatile site V1)
    // and return the EXACT achieved L2 displacement ||Δu_unc||_2!
    TransplantStats apply_uncertainty_transplant(const std::vector<float>& target_pattern, float delta_amp) {
        TransplantStats st;
        const int nd = cfg.n_deep;
        float pn = vec_norm(target_pattern);
        if (pn < 1e-6f) return st;
        std::vector<float> old_u = u_unc;
        for (int d = 0; d < nd; ++d) {
            float dir = target_pattern[d] / pn;
            u_unc[d] = std::max(0.0f, std::min(1.0f, u_unc[d] + delta_amp * dir));
        }
        float d2 = 0.0f;
        for (int d = 0; d < nd; ++d) {
            float diff = u_unc[d] - old_u[d];
            d2 += diff * diff;
        }
        st.target_l2 = delta_amp;
        st.achieved_l2 = std::sqrt(d2);
        return st;
    }

    // Strict same-subspace, exact-L2 orthogonal sham in u_unc (zero spillover to b_s!)
    // Finds a non-target unit direction orthogonal to target_pattern inside u_unc and
    // scales it via bisection so ||Δu_unc_sham||_2 == exact_target_l2 to < 1e-5!
    TransplantStats apply_matched_sham_exact(const std::vector<float>& target_pattern,
                                             float exact_target_l2, uint64_t sham_seed) {
        TransplantStats st;
        st.target_l2 = exact_target_l2;
        const int nd = cfg.n_deep;
        if (exact_target_l2 < 1e-7f) return st;

        Rng64 srng(sham_seed);
        std::vector<float> dir(nd, 0.0f);
        // Orthogonal to target_pattern: strictly zero where target_pattern > 0.03
        for (int d = 0; d < nd; ++d) {
            if (target_pattern[d] < 0.03f) dir[d] = std::fabs(srng.normal());
        }
        float dn = vec_norm(dir);
        if (dn < 1e-6f) {
            for (int d = 0; d < nd; ++d) dir[d] = std::fabs(srng.normal());
            dn = vec_norm(dir);
        }
        for (int d = 0; d < nd; ++d) dir[d] /= dn;

        // Bisection on scale alpha so clipped ||clip(u_unc + alpha*dir, 0, 1) - u_unc||_2 == exact_target_l2
        auto eval_l2 = [&](float alpha) {
            float d2 = 0.0f;
            for (int d = 0; d < nd; ++d) {
                float nu = std::max(0.0f, std::min(1.0f, u_unc[d] + alpha * dir[d]));
                float diff = nu - u_unc[d];
                d2 += diff * diff;
            }
            return std::sqrt(d2);
        };
        float lo = 0.0f, hi = exact_target_l2 * 4.0f + 1.0f;
        for (int it = 0; it < 32; ++it) {
            float mid = 0.5f * (lo + hi);
            if (eval_l2(mid) < exact_target_l2) lo = mid;
            else hi = mid;
        }
        float alpha = 0.5f * (lo + hi);
        float d2 = 0.0f;
        for (int d = 0; d < nd; ++d) {
            float nu = std::max(0.0f, std::min(1.0f, u_unc[d] + alpha * dir[d]));
            float diff = nu - u_unc[d];
            d2 += diff * diff;
            u_unc[d] = nu;
        }
        st.achieved_l2 = std::sqrt(d2);
        return st;
    }

    // FULL byte-hash of ALL organism fields (fixes SO-13's partial digest!)
    void hash_into(ByteHasher& bh) const {
        bh.mix_pod(cfg); bh.mix_pod(rng); bh.mix_pod(tick);
        bh.mix_vec(a_s); bh.mix_vec(i_s); bh.mix_vec(b_s);
        bh.mix_vec(a_d); bh.mix_vec(i_d); bh.mix_vec(b_d);
        bh.mix_vec(w_in); bh.mix_vec(w_sd);
        bh.mix_vec(w_val_ctx); bh.mix_vec(w_val_slow); bh.mix_vec(w_val_fast);
        bh.mix_vec(imp_d); bh.mix_vec(c_ctx); bh.mix_vec(h_tcm);
        bh.mix_vec(ctx_proj); bh.mix_vec(ctx_key); bh.mix_vec(w_sens_val);
        bh.mix_vec(u_unc); bh.mix_vec(v_vol); bh.mix_vec(pe_drift);
        bh.mix_vec(pe_var); bh.mix_vec(prev_pe); bh.mix_vec(conf_count);
        bh.mix_vec(w_da_eng); bh.mix_vec(w_da_insp);
        bh.mix_vec(r_act); bh.mix_vec(e_act); bh.mix_vec(act_elig); bh.mix_vec(pre_act_d);
        bh.mix_pod(act_refrac); bh.mix_pod(last_action); bh.mix_pod(last_action_age); bh.mix_pod(last_tick_action);
        bh.mix_pod(nu_ne); bh.mix_pod(nu_da); bh.mix_pod(pe_ema);
        bh.mix_pod(prev_pe_ema); bh.mix_pod(exp_flux_ema);
    }

    void serialize(std::ofstream& f) const {
        write_pod(f, cfg); write_pod(f, rng); write_pod(f, tick);
        write_vec(f, a_s); write_vec(f, i_s); write_vec(f, b_s);
        write_vec(f, a_d); write_vec(f, i_d); write_vec(f, b_d);
        write_vec(f, w_in); write_vec(f, w_sd);
        write_vec(f, w_val_ctx); write_vec(f, w_val_slow); write_vec(f, w_val_fast);
        write_vec(f, imp_d); write_vec(f, c_ctx); write_vec(f, h_tcm);
        write_vec(f, ctx_proj); write_vec(f, ctx_key); write_vec(f, w_sens_val);
        write_vec(f, u_unc); write_vec(f, v_vol); write_vec(f, pe_drift);
        write_vec(f, pe_var); write_vec(f, prev_pe); write_vec(f, conf_count);
        write_vec(f, w_da_eng); write_vec(f, w_da_insp);
        write_vec(f, r_act); write_vec(f, e_act); write_vec(f, act_elig); write_vec(f, pre_act_d);
        write_pod(f, act_refrac); write_pod(f, last_action); write_pod(f, last_action_age); write_pod(f, last_tick_action);
        write_pod(f, nu_ne); write_pod(f, nu_da); write_pod(f, pe_ema);
        write_pod(f, prev_pe_ema); write_pod(f, exp_flux_ema);
    }

    bool deserialize(std::ifstream& f) {
        if (!read_pod(f, cfg) || !read_pod(f, rng) || !read_pod(f, tick)) return false;
        if (!read_vec(f, a_s) || !read_vec(f, i_s) || !read_vec(f, b_s)) return false;
        if (!read_vec(f, a_d) || !read_vec(f, i_d) || !read_vec(f, b_d)) return false;
        if (!read_vec(f, w_in) || !read_vec(f, w_sd)) return false;
        if (!read_vec(f, w_val_ctx) || !read_vec(f, w_val_slow) || !read_vec(f, w_val_fast)) return false;
        if (!read_vec(f, imp_d) || !read_vec(f, c_ctx) || !read_vec(f, h_tcm)) return false;
        if (!read_vec(f, ctx_proj) || !read_vec(f, ctx_key) || !read_vec(f, w_sens_val)) return false;
        if (!read_vec(f, u_unc) || !read_vec(f, v_vol) || !read_vec(f, pe_drift)) return false;
        if (!read_vec(f, pe_var) || !read_vec(f, prev_pe) || !read_vec(f, conf_count)) return false;
        if (!read_vec(f, w_da_eng) || !read_vec(f, w_da_insp)) return false;
        if (!read_vec(f, r_act) || !read_vec(f, e_act) || !read_vec(f, act_elig) || !read_vec(f, pre_act_d)) return false;
        return read_pod(f, act_refrac) && read_pod(f, last_action) && read_pod(f, last_action_age) && read_pod(f, last_tick_action) &&
               read_pod(f, nu_ne) && read_pod(f, nu_da) && read_pod(f, pe_ema) &&
               read_pod(f, prev_pe_ema) && read_pod(f, exp_flux_ema);
    }
};

inline uint64_t full_joint_hash(const SC14TemporalOrganism& org, const TemporalMicrocosmWorld& world) {
    ByteHasher bh;
    org.hash_into(bh);
    world.hash_into(bh);
    return bh.h;
}

inline bool save_joint_snapshot(const std::string& path,
                                const SC14TemporalOrganism& org,
                                const TemporalMicrocosmWorld& world) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    uint32_t magic = 0x53433134U; // "SC14"
    write_pod(f, magic);
    org.serialize(f);
    world.serialize(f);
    return static_cast<bool>(f);
}

inline bool load_joint_snapshot(const std::string& path,
                                SC14TemporalOrganism& org,
                                TemporalMicrocosmWorld& world) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0;
    if (!read_pod(f, magic) || magic != 0x53433134U) return false;
    return org.deserialize(f) && world.deserialize(f);
}

} // namespace sc14
