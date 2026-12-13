// ============================================================================
// EXP-0012 SO-14 Track C1: Forensic Diagnosis & Recovery of SO-13 W2 Loop
// ============================================================================
// Self-contained forensic micro-experiment testing:
//   1. Exact same-subspace, equal-L2 sham (apply_matched_sham_exact in R_deep:
//      ||d_ad_sham||_2 == ||d_ad_int||_2 and ||d_uf_sham||_2 == ||d_uf_int||_2
//      to < 1e-5, zero 0.5*norm cap, zero spillover to b_s) + complete
//      zero_transient_states() (pe_ema, prev_pe_ema, tag_dd, act_elig,
//      last_action, RNG).
//   2. Fix 1: Sustained-integration & surprise-gated u_fac (s_int low-pass
//      trace tau_int=12 + 1/(1 + k_ne * nu_ne) gating so brief high-surprise
//      interrupters do not hijack u_fac; strictly ff-driven -> zero attractor).
//   3. Fix 2: PE-preserving feedforward (ff driven by a_s, err_s routed to
//      nu_ne and top-down W_ds plasticity so predicted cues are not attenuated).
// ============================================================================

#include "sc13_w2_organism.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc13;

namespace {

struct ForensicConfig {
    std::string name;
    bool use_exact_sham_and_reset = false;
    bool enable_fix1_ufac_gate = false;
    bool enable_fix2_pe_ff = false;
    float tau_int = 12.0f;
    float s_int_thresh = 0.04f;
    float k_ne = 4.5f;
};

struct ForensicOrganism : public SC13Organism {
    ForensicConfig fcfg;
    std::vector<float> s_int; // low-pass presynaptic integration trace [n_deep]

    void init_forensic(const OrganismConfig& ocfg, const ForensicConfig& fc, uint64_t org_seed) {
        init(ocfg, org_seed);
        fcfg = fc;
        s_int.assign(cfg.n_deep, 0.0f);
    }

    // Complete transient state reset (leaves ONLY durable weights + imp_d)
    void zero_transient_states_full(uint64_t probe_rng_seed = 0xC1FACE123456789ULL) {
        zero_transient_states();
        std::fill(s_int.begin(), s_int.end(), 0.0f);
        std::fill(tag_dd.begin(), tag_dd.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        last_action = -1;
        pe_ema = 0.12f;
        prev_pe_ema = 0.12f;
        rng = Rng64(probe_rng_seed);
    }

    // Exact same-subspace, equal-L2 norm-preserving sham strictly inside R_deep
    // Guarantees: ||v_after||_2 == ||v_before||_2 AND ||v_after - v_before||_2 == target_delta
    // to < 1e-5 with ZERO spillover to b_s or any other variable!
    PerturbStats apply_matched_sham_exact(float target_ad_delta, float target_uf_delta, uint64_t sham_seed) {
        PerturbStats st;
        const int nd = cfg.n_deep;
        st.ad_norm_before = vec_norm(a_d);
        st.uf_norm_before = vec_norm(u_fac);
        Rng64 srng(sham_seed);

        auto exact_sphere_sham = [&](std::vector<float>& v, float target_delta) -> float {
            const float n0 = vec_norm(v);
            if (n0 < 1e-7f || target_delta < 1e-7f) return 0.0f;

            // Target cosine cos(v', v) = 1 - target_delta^2 / (2 * n0^2)
            float c_target = 1.0f - (target_delta * target_delta) / (2.0f * n0 * n0);
            c_target = std::max(0.0f, std::min(1.0f, c_target));

            // Normalized v_hat
            std::vector<float> vh(nd);
            for (int d = 0; d < nd; ++d) vh[d] = v[d] / n0;

            // Sort indices by v[d] ascending to pick lowest-activity support for diffuse u >= 0
            std::vector<int> idx(nd);
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; });

            // Build diffuse non-negative unit vector u_hat with <u_hat, v_hat> <= c_target
            std::vector<float> uh(nd, 0.0f);
            int half = nd / 2;
            for (int k = 0; k < half; ++k) {
                uh[idx[k]] = std::fabs(srng.normal()) + 0.05f;
            }
            float un = vec_norm(uh);
            for (int d = 0; d < nd; ++d) uh[d] /= std::max(1e-7f, un);

            float rho = vec_dot(uh, vh);
            // If rho > c_target (rare when v is nearly uniform), shrink support to lowest quarter/eighth
            for (int div = 4; div <= 32 && rho > c_target; div *= 2) {
                std::fill(uh.begin(), uh.end(), 0.0f);
                int kmax = std::max(1, nd / div);
                for (int k = 0; k < kmax; ++k) uh[idx[k]] = std::fabs(srng.normal()) + 0.05f;
                un = vec_norm(uh);
                for (int d = 0; d < nd; ++d) uh[d] /= std::max(1e-7f, un);
                rho = vec_dot(uh, vh);
            }

            // Bisection for alpha in [0, 1] such that cos(norm(alpha*vh + (1-alpha)*uh), vh) == c_target
            double lo = 0.0, hi = 1.0;
            for (int iter = 0; iter < 50; ++iter) {
                double mid = 0.5 * (lo + hi);
                double a = mid, b = 1.0 - mid;
                double denom = std::sqrt(std::max(1e-18, a * a + b * b + 2.0 * a * b * rho));
                double c_mid = (a + b * rho) / denom;
                if (c_mid < c_target) lo = mid;
                else hi = mid;
            }
            double alpha = 0.5 * (lo + hi);
            double beta = 1.0 - alpha;

            std::vector<float> vn(nd, 0.0f);
            for (int d = 0; d < nd; ++d) {
                vn[d] = static_cast<float>(alpha * vh[d] + beta * uh[d]);
            }
            float nn = vec_norm(vn);
            float sc = (nn > 1e-7f) ? (n0 / nn) : 1.0f;
            float d2 = 0.0f;
            for (int d = 0; d < nd; ++d) {
                vn[d] *= sc;
                float diff = vn[d] - v[d];
                d2 += diff * diff;
            }
            v.swap(vn);
            return std::sqrt(d2);
        };

        st.ad_delta_norm = exact_sphere_sham(a_d, target_ad_delta);
        st.uf_delta_norm = exact_sphere_sham(u_fac, target_uf_delta);
        st.ad_norm_after = vec_norm(a_d);
        st.uf_norm_after = vec_norm(u_fac);
        return st;
    }

    // Step function matching SC13Organism with optional Fix 1 & Fix 2
    OrganismStepInfo step_forensic(const float* ext_sens, float h_phys = 0.0f,
                                   bool freeze_plast = false, bool suppress_action = false) {
        if (!fcfg.enable_fix1_ufac_gate && !fcfg.enable_fix2_pe_ff) {
            return step(ext_sens, h_phys, freeze_plast, suppress_action);
        }

        OrganismStepInfo info;
        const int ns = cfg.n_sens;
        const int nd = cfg.n_deep;
        const int nis = ns / 4;
        const int nid = nd / 4;

        float sens_energy = 0.0f;
        if (ext_sens != nullptr) {
            for (int k = 0; k < cfg.d_in; ++k) sens_energy += ext_sens[k] * ext_sens[k];
        }
        bool is_quiet_input = (sens_energy < 1e-4f);

        // 1. Top-down predictive coding D -> S
        float pe_sq = 0.0f;
        for (int s = 0; s < ns; ++s) {
            float p = 0.0f;
            if (cfg.enable_reciprocal) {
                const int row = s * nd;
                for (int d = 0; d < nd; ++d) {
                    if (a_d[d] > 1e-4f) {
                        p += (w_ds_mat[row + d] + w_ds_plast[row + d]) * a_d[d];
                    }
                }
            }
            pred_s[s] = std::max(0.0f, p);
        }

        // 2. Update R_sens
        std::vector<float> next_as(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float inp = 0.0f;
            if (!is_quiet_input) {
                const int row = s * cfg.d_in;
                for (int k = 0; k < cfg.d_in; ++k) inp += w_in[row + k] * ext_sens[k];
            }
            int ig = s / 4;
            float inh = cfg.g_ei_s * i_s[ig];
            float td_prime = (cfg.enable_reciprocal && is_quiet_input) ? (0.28f * pred_s[s]) : 0.0f;
            float drive = inp + td_prime - inh - cfg.adapt_s * b_s[s] - 0.55f + cfg.bg_noise * rng.normal();
            float target = std::max(0.0f, std::min(1.6f, drive));
            next_as[s] = a_s[s] + (target - a_s[s]) / cfg.tau_s;
            b_s[s] += (next_as[s] - b_s[s]) / cfg.tau_bs;
        }
        a_s.swap(next_as);
        for (int g = 0; g < nis; ++g) {
            float sum_e = 0.0f;
            for (int m = 0; m < 4; ++m) sum_e += a_s[g * 4 + m];
            float target_i = 0.25f * sum_e;
            i_s[g] += (target_i - i_s[g]) / cfg.tau_is;
        }

        // Sensory prediction error
        for (int s = 0; s < ns; ++s) {
            err_s[s] = cfg.enable_reciprocal ? (a_s[s] - cfg.g_ds * pred_s[s]) : a_s[s];
            pe_sq += err_s[s] * err_s[s];
        }
        float pe_rms = std::sqrt(pe_sq / static_cast<float>(ns));
        info.pred_error = pe_rms;

        // 3. Update R_mod
        prev_pe_ema = pe_ema;
        pe_ema = 0.90f * pe_ema + 0.10f * pe_rms;
        float lp_sig = std::max(0.0f, prev_pe_ema - pe_ema) * 6.0f;
        float ne_drive = std::max(0.0f, pe_rms - 0.10f) * 2.5f;
        nu_ne += (ne_drive - nu_ne) / 5.0f;
        nu_ne = std::min(1.5f, std::max(0.0f, nu_ne));

        float da_drive = std::fabs(h_phys) + 0.5f * lp_sig;
        nu_da += (da_drive - nu_da) / 6.0f;
        nu_da = std::min(1.5f, std::max(0.0f, nu_da));

        if (cfg.enable_mood) {
            mu_val += (h_phys - 0.15f * mu_val) / 55.0f;
            mu_val = std::max(-1.0f, std::min(1.0f, mu_val));
            float int_target = 0.22f + 0.45f * nu_da + 0.20f * nu_ne + 0.15f * std::max(0.0f, mu_val);
            mu_int += (int_target - mu_int) / 35.0f;
            mu_int = std::max(0.05f, std::min(1.0f, mu_int));
        }

        // 4. Update R_deep
        std::vector<float> next_ad(nd, 0.0f);
        float ff_gain = cfg.g_sd * (1.0f + 0.45f * nu_ne);
        float mean_ad = 0.0f;
        for (int d = 0; d < nd; ++d) mean_ad += a_d[d];
        mean_ad /= static_cast<float>(nd);

        // Fix 1 surprise-rejection factor for u_fac loading
        float ne_gate = fcfg.enable_fix1_ufac_gate ? (1.0f / (1.0f + fcfg.k_ne * nu_ne)) : 1.0f;

        for (int d = 0; d < nd; ++d) {
            float ff = 0.0f;
            const int row_sd = d * ns;
            for (int s = 0; s < ns; ++s) {
                float w = w_sd_mat[row_sd + s] + w_sd_plast[row_sd + s];
                if (w != 0.0f) {
                    // Fix 2: keep ff driven by a_s while err_s drives nu_ne and W_ds!
                    float drive_s = (cfg.enable_reciprocal && !fcfg.enable_fix2_pe_ff)
                                    ? (0.60f * a_s[s] + 0.40f * err_s[s])
                                    : a_s[s];
                    ff += w * drive_s;
                }
            }
            ff *= ff_gain;

            float rec = 0.0f;
            const int row_dd = d * nd;
            for (int j = 0; j < nd; ++j) {
                if (a_d[j] > 1e-4f) {
                    float w = w_dd_mat[row_dd + j] + w_dd_plast[row_dd + j];
                    if (w != 0.0f) {
                        float fac_mult = cfg.enable_facilitation ? (1.0f + cfg.fac_gain * u_fac[j]) : 1.0f;
                        rec += w * a_d[j] * fac_mult;
                    }
                }
            }
            rec *= cfg.g_dd;

            float rebound = 0.0f;
            if (cfg.enable_facilitation && u_fac[d] > 0.02f) {
                float bg_readout = is_quiet_input ? (0.85f + 0.50f * mu_int) : 0.25f;
                rebound = cfg.fac_rebound * bg_readout * u_fac[d];
            }

            int ig = d / 4;
            float local_inh = cfg.g_ei_d * i_d[ig] + 2.40f * mean_ad;
            float mood_bias = cfg.enable_mood ? (0.03f * mu_int) : 0.0f;
            float drive = ff + rec + rebound + mood_bias - local_inh - cfg.adapt_d * b_d[d]
                        - 0.14f + cfg.bg_noise * rng.normal();
            float target = std::max(0.0f, std::min(1.5f, drive));
            next_ad[d] = a_d[d] + (target - a_d[d]) / cfg.tau_d;
            b_d[d] += (next_ad[d] - b_d[d]) / cfg.tau_bd;

            if (cfg.enable_facilitation) {
                if (fcfg.enable_fix1_ufac_gate) {
                    // Fix 1: low-pass presynaptic integration trace s_int (strictly from ff -> 0 in quiet!)
                    // + surprise-rejection ne_gate = 1 / (1 + k_ne * nu_ne)
                    s_int[d] += (std::max(0.0f, ff) - s_int[d]) / fcfg.tau_int;
                    float ca_in = std::max(0.0f, s_int[d] - fcfg.s_int_thresh) * ne_gate;
                    float du = (cfg.fac_load * 1.35f) * ca_in * (1.0f - u_fac[d]) - u_fac[d] / cfg.tau_fac;
                    u_fac[d] = std::max(0.0f, std::min(1.0f, u_fac[d] + du));
                } else {
                    float ca_in = std::max(0.0f, ff - cfg.fac_ca_thresh);
                    float du = cfg.fac_load * ca_in * (1.0f - u_fac[d]) - u_fac[d] / cfg.tau_fac;
                    u_fac[d] = std::max(0.0f, std::min(1.0f, u_fac[d] + du));
                }
            } else {
                u_fac[d] = 0.0f;
            }
        }
        a_d.swap(next_ad);
        for (int g = 0; g < nid; ++g) {
            float sum_e = 0.0f;
            for (int m = 0; m < 4; ++m) sum_e += a_d[g * 4 + m];
            float target_i = 0.25f * sum_e;
            i_d[g] += (target_i - i_d[g]) / cfg.tau_id;
        }

        // 5. Local plasticity
        float plast_delta_sq = 0.0f;
        bool do_plast = !freeze_plast && (cfg.enable_silent_plast || !is_quiet_input);
        if (do_plast) {
            float val_r = valence_readout();
            float mod_gate = 0.35f + 0.65f * nu_da + (is_quiet_input ? 0.25f : 0.15f);

            for (int d = 0; d < nd; ++d) {
                float ad = a_d[d];
                float prot = cfg.enable_mushroom ? (imp_d[d] / (0.10f + imp_d[d])) : 0.0f;
                float move = 1.0f - 0.90f * prot;

                if (std::fabs(h_phys) > 1e-4f && ad > 0.03f) {
                    float err_v = h_phys - val_r;
                    float dv = cfg.lr_val * err_v * ad * move;
                    w_val_plast[d] = std::max(-1.5f, std::min(1.5f, w_val_plast[d] + dv));
                    plast_delta_sq += dv * dv;
                    if (cfg.enable_mushroom) {
                        imp_d[d] = std::min(1.0f, imp_d[d] + 0.04f * ad * std::fabs(h_phys));
                    }
                }
                if (std::fabs(w_val_plast[d]) > 1e-5f) {
                    float c = cfg.mat_consolidate * w_val_plast[d];
                    w_val_mat[d] = std::max(-1.8f, std::min(1.8f, w_val_mat[d] + c));
                    w_val_plast[d] *= cfg.plast_decay;
                }

                if (cfg.enable_reciprocal && ad > 0.04f) {
                    for (int s = 0; s < ns; ++s) {
                        if (std::fabs(err_s[s]) > 0.02f) {
                            int idx = s * nd + d;
                            float dw = cfg.lr_ds * err_s[s] * ad * move;
                            w_ds_plast[idx] = std::max(-0.5f, std::min(0.8f, w_ds_plast[idx] + dw));
                            plast_delta_sq += dw * dw;
                        }
                    }
                }

                if (ad > 0.04f) {
                    const int row_dd = d * nd;
                    for (int j = 0; j < nd; ++j) {
                        if (j == d) continue;
                        float aj = a_d[j];
                        float uj = cfg.enable_facilitation ? u_fac[j] : 0.0f;
                        float pre = std::max(aj, 0.55f * uj);
                        if (pre > 0.05f) {
                            int idx = row_dd + j;
                            tag_dd[idx] = std::min(1.0f, tag_dd[idx] + 0.15f * ad * pre);
                            float dw = cfg.lr_dd * mod_gate * tag_dd[idx] * move;
                            w_dd_plast[idx] = std::min(0.45f, w_dd_plast[idx] + dw);
                            plast_delta_sq += dw * dw;
                        }
                    }
                }
            }

            for (int d = 0; d < nd; ++d) {
                const int row_dd = d * nd;
                float l1 = 0.0f;
                for (int j = 0; j < nd; ++j) {
                    if (w_dd_plast[row_dd + j] > 1e-5f) {
                        w_dd_mat[row_dd + j] += cfg.mat_consolidate * w_dd_plast[row_dd + j];
                        w_dd_plast[row_dd + j] *= cfg.plast_decay;
                    }
                    tag_dd[row_dd + j] *= cfg.tag_decay;
                    l1 += std::fabs(w_dd_mat[row_dd + j] + w_dd_plast[row_dd + j]);
                }
                if (l1 > cfg.w_dd_row_cap) {
                    float sc = cfg.w_dd_row_cap / l1;
                    for (int j = 0; j < nd; ++j) {
                        w_dd_mat[row_dd + j] *= sc;
                        w_dd_plast[row_dd + j] *= sc;
                    }
                }
            }
            if (cfg.enable_reciprocal) {
                for (int s = 0; s < ns; ++s) {
                    const int row_ds = s * nd;
                    float l1 = 0.0f;
                    for (int d = 0; d < nd; ++d) {
                        if (std::fabs(w_ds_plast[row_ds + d]) > 1e-5f) {
                            w_ds_mat[row_ds + d] += cfg.mat_consolidate * w_ds_plast[row_ds + d];
                            w_ds_plast[row_ds + d] *= cfg.plast_decay;
                        }
                        l1 += std::fabs(w_ds_mat[row_ds + d] + w_ds_plast[row_ds + d]);
                    }
                    if (l1 > cfg.w_ds_row_cap) {
                        float sc = cfg.w_ds_row_cap / l1;
                        for (int d = 0; d < nd; ++d) {
                            w_ds_mat[row_ds + d] *= sc;
                            w_ds_plast[row_ds + d] *= sc;
                        }
                    }
                }
            }
        }

        // 6. Action port
        float val_now = valence_readout();
        float best_drive = -1e9f;
        int best_a = -1;
        for (int a = 0; a < cfg.n_act; ++a) {
            float drv = 0.0f;
            const int row = a * nd;
            for (int d = 0; d < nd; ++d) drv += w_da[row + d] * a_d[d];
            float val_gate = std::max(0.05f, 1.0f + 1.15f * std::max(-1.0f, std::min(1.0f, val_now)));
            float mod_drv = drv * val_gate * (0.75f + 0.65f * mu_int) - e_act[a];
            r_act[a] = 0.82f * r_act[a] + 0.18f * std::max(0.0f, mod_drv);
            e_act[a] *= cfg.eff_hab_decay;
            if (r_act[a] > best_drive) {
                best_drive = r_act[a];
                best_a = a;
            }
        }

        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_drive > cfg.act_thresh) {
            chosen = best_a;
            act_refrac = cfg.act_refrac_ticks;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + cfg.eff_hab_add);
            const int row = chosen * nd;
            for (int d = 0; d < nd; ++d) {
                act_elig[row + d] = std::min(1.0f, act_elig[row + d] + a_d[d]);
            }
        }
        last_action = chosen;

        if (!freeze_plast) {
            for (int a = 0; a < cfg.n_act; ++a) {
                const int row = a * nd;
                float l1 = 0.0f;
                for (int d = 0; d < nd; ++d) {
                    if (std::fabs(h_phys) > 1e-4f && act_elig[row + d] > 0.02f) {
                        float dw = cfg.lr_act * h_phys * act_elig[row + d];
                        w_da[row + d] = std::max(0.0f, std::min(0.65f, w_da[row + d] + dw));
                        plast_delta_sq += dw * dw;
                    }
                    act_elig[row + d] *= 0.90f;
                    l1 += w_da[row + d];
                }
                if (l1 > 4.5f) {
                    float sc = 4.5f / l1;
                    for (int d = 0; d < nd; ++d) w_da[row + d] *= sc;
                }
            }
        }

        float sm = 0.0f, dm = 0.0f, um = 0.0f;
        bool fin = std::isfinite(nu_ne) && std::isfinite(nu_da) && std::isfinite(mu_val) && std::isfinite(mu_int);
        for (int s = 0; s < ns; ++s) { sm += a_s[s]; fin = fin && std::isfinite(a_s[s]); }
        for (int d = 0; d < nd; ++d) { dm += a_d[d]; um += u_fac[d]; fin = fin && std::isfinite(a_d[d]) && std::isfinite(u_fac[d]); }
        info.action = chosen;
        info.s_mean = sm / static_cast<float>(ns);
        info.d_mean = dm / static_cast<float>(nd);
        info.u_fac_mean = um / static_cast<float>(nd);
        info.val_readout = val_now;
        info.max_act_drive = std::max(0.0f, best_drive);
        info.plast_delta_norm = std::sqrt(plast_delta_sq);
        info.nu_ne = nu_ne;
        info.mu_val = mu_val;
        info.mu_int = mu_int;
        info.quiet = (info.s_mean < 0.035f && info.d_mean < 0.045f);
        info.finite_ok = fin;
        tick++;
        return info;
    }
};

struct C1Metrics {
    uint64_t seed = 0;
    bool finite_ok = true;
    float quiet_frac = 0.0f;
    float hit_rate = 0.0f;
    float ben_vs_haz_gap = 0.0f;
    int n_res_events = 0;
    float cos_during_int = 0.0f;
    float cos_post_res = 0.0f;
    float res_gain = 0.0f;
    float res_spec = 0.0f;
    int fork_eligible = 0;
    float sham_ad_err = 0.0f;
    float sham_uf_err = 0.0f;
    float ch_i = 0.0f;
    float ch_s = 0.0f;
    float washout_resid = 0.0f;
    float wo_i = 0.0f;
    float wo_s = 0.0f;
    float who_i = 0.0f;
    float who_s = 0.0f;
};

void probe_weight_only(const ForensicOrganism& src, const std::vector<float>& cue,
                       bool full_reset, float& out_val) {
    ForensicOrganism tmp = src;
    if (full_reset) tmp.zero_transient_states_full(0x987654321ULL);
    else tmp.zero_transient_states();
    float sv = 0.0f;
    int cnt = 0;
    for (int t = 0; t < 8; ++t) {
        tmp.step_forensic(cue.data(), 0.0f, true, true);
        if (t >= 3) { sv += tmp.valence_readout(); cnt++; }
    }
    out_val = (cnt > 0) ? (sv / static_cast<float>(cnt)) : 0.0f;
}

float measure_washout_resid(const ForensicOrganism& src) {
    ForensicOrganism tmp = src;
    for (int t = 0; t < 120; ++t) tmp.step_forensic(nullptr, 0.0f, true, true);
    return std::max({vec_norm(tmp.a_d), vec_norm(tmp.u_fac), vec_norm(tmp.s_int)});
}

C1Metrics run_seed(uint64_t seed, const ForensicConfig& fcfg, int T_total = 4000) {
    C1Metrics m;
    m.seed = seed;

    WorldConfig wcfg;
    MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    OrganismConfig ocfg;
    ForensicOrganism org;
    org.init_forensic(ocfg, fcfg, seed * 2654435761ULL + 31ULL);

    // Read-only site templates
    std::vector<std::vector<float>> tmpl(wcfg.n_sites);
    for (int k = 0; k < wcfg.n_sites; ++k) {
        ForensicOrganism tmp = org;
        std::vector<float> stim(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i) {
            stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        }
        for (int t = 0; t < 6; ++t) tmp.step_forensic(stim.data(), 0.0f, true, true);
        tmpl[k] = tmp.a_d;
    }

    int quiet_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0, late_haz_opp = 0, late_haz_eng = 0;
    int track_site = -1, int_active = 0, post_int = -1, cur_cnt = 0;
    float cur_sum = 0.0f, cur_peak = 0.0f, cur_other = 0.0f;
    double sum_int = 0.0, sum_post = 0.0, sum_spec = 0.0;
    int n_res = 0;
    int quiet_streak = 0;
    bool forked = false;
    int prev_action = -1;

    for (int t = 0; t < T_total; ++t) {
        WorldStepOutput wo = world.step(prev_action);
        const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        OrganismStepInfo oi = org.step_forensic(sp, wo.h_phys, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        prev_action = oi.action;

        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0 && world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++; else late_haz_opp++;
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++; else late_haz_eng++;
            }
        }

        if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
            track_site = wo.active_site_hint;
            int_active = 0; post_int = -1; cur_sum = 0.0f; cur_cnt = 0;
        } else if (wo.event_kind == 2 && track_site >= 0) {
            int_active++;
            if (int_active >= 4) { cur_sum += vec_cos(org.a_d, tmpl[track_site]); cur_cnt++; }
            post_int = 0; cur_peak = 0.0f; cur_other = 0.0f;
        } else if (post_int >= 0 && track_site >= 0) {
            if (wo.has_exog || wo.has_conseq) {
                if (post_int >= 8 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt;
                    sum_post += cur_peak;
                    sum_spec += (cur_peak - cur_other);
                    n_res++;
                }
                post_int = -1; track_site = -1;
            } else {
                post_int++;
                if (post_int >= 3 && post_int <= 26) {
                    float c = vec_cos(org.a_d, tmpl[track_site]);
                    if (c > cur_peak) {
                        cur_peak = c;
                        float bo = 0.0f;
                        for (int j = 0; j < wcfg.n_sites; ++j) {
                            if (j != track_site) bo = std::max(bo, vec_cos(org.a_d, tmpl[j]));
                        }
                        cur_other = bo;
                    }
                }
                if (post_int == 26 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt;
                    sum_post += cur_peak;
                    sum_spec += (cur_peak - cur_other);
                    n_res++;
                    post_int = -1; track_site = -1;
                }
            }
        }

        if (!wo.has_exog && !wo.has_conseq) quiet_streak++; else quiet_streak = 0;

        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 &&
            quiet_streak >= 3 && vec_norm(org.a_d) > 0.25f) {
            forked = true;
            m.fork_eligible = 1;
            int target_s = 0;
            for (int k = 0; k < wcfg.n_sites; ++k) if (wo.open_mask & (1 << k)) { target_s = k; break; }

            ForensicOrganism b_i = org, b_v = org, b_s = org;
            MicrocosmWorld w_i = world, w_v = world, w_s = world;

            auto pst_i = b_v.apply_selective_displacement(org.cfg.n_deep / 2);
            auto pst_s = fcfg.use_exact_sham_and_reset
                         ? b_s.apply_matched_sham_exact(pst_i.ad_delta_norm, pst_i.uf_delta_norm, seed ^ 0x5A17ULL)
                         : b_s.apply_matched_sham(pst_i.ad_delta_norm, pst_i.uf_delta_norm, seed ^ 0x5A17ULL);
            m.sham_ad_err = std::fabs(pst_s.ad_delta_norm - pst_i.ad_delta_norm);
            m.sham_uf_err = std::fabs(pst_s.uf_delta_norm - pst_i.uf_delta_norm);

            int ai = prev_action, av = prev_action, as = prev_action;
            int fi = -1, fv = -1, fs = -1;
            for (int dt = 0; dt < 70; ++dt) {
                WorldStepOutput wi = w_i.step(ai), wv = w_v.step(av), ws = w_s.step(as);
                const float* si = (wi.has_exog || wi.has_conseq) ? wi.sens.data() : nullptr;
                const float* sv = (wv.has_exog || wv.has_conseq) ? wv.sens.data() : nullptr;
                const float* ss = (ws.has_exog || ws.has_conseq) ? ws.sens.data() : nullptr;
                ai = b_i.step_forensic(si, wi.h_phys, false, false).action;
                av = b_v.step_forensic(sv, wv.h_phys, false, false).action;
                as = b_s.step_forensic(ss, ws.h_phys, false, false).action;
                if (fi < 0 && ai >= 0) fi = ai;
                if (fv < 0 && av >= 0) fv = av;
                if (fs < 0 && as >= 0) fs = as;
            }
            m.ch_i = (fi != fv) ? 1.0f : 0.0f;
            m.ch_s = (fi != fs) ? 1.0f : 0.0f;

            m.washout_resid = std::max({measure_washout_resid(b_i),
                                        measure_washout_resid(b_v),
                                        measure_washout_resid(b_s)});

            std::vector<float> cue(wcfg.d_in, 0.0f);
            for (int k = 0; k < wcfg.d_in; ++k) {
                cue[k] = 0.85f * world.precursor_vec[target_s][k] + 0.35f * world.site_vec[target_s][k];
            }
            float wvi = 0, wvv = 0, wvs = 0;
            probe_weight_only(b_i, cue, fcfg.use_exact_sham_and_reset, wvi);
            probe_weight_only(b_v, cue, fcfg.use_exact_sham_and_reset, wvv);
            probe_weight_only(b_s, cue, fcfg.use_exact_sham_and_reset, wvs);
            m.wo_i = std::fabs(wvi - wvv);
            m.wo_s = std::fabs(wvi - wvs);

            float whi = 0, whv = 0, whs = 0;
            probe_weight_only(b_i, world.holdout_vec[target_s], fcfg.use_exact_sham_and_reset, whi);
            probe_weight_only(b_v, world.holdout_vec[target_s], fcfg.use_exact_sham_and_reset, whv);
            probe_weight_only(b_s, world.holdout_vec[target_s], fcfg.use_exact_sham_and_reset, whs);
            m.who_i = std::fabs(whi - whv);
            m.who_s = std::fabs(whi - whs);
        }
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / T_total;
    m.hit_rate = (world.total_engagements > 0)
                 ? (static_cast<float>(world.total_hits) / world.total_engagements) : 0.0f;
    float ben_r = (late_ben_opp > 0) ? (float(late_ben_eng) / late_ben_opp) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (float(late_haz_eng) / late_haz_opp) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    m.n_res_events = n_res;
    if (n_res > 0) {
        m.cos_during_int = static_cast<float>(sum_int / n_res);
        m.cos_post_res = static_cast<float>(sum_post / n_res);
        m.res_gain = m.cos_post_res - m.cos_during_int;
        m.res_spec = static_cast<float>(sum_spec / n_res);
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    int n_threads = 4;
    int T_total = 4000;
    uint64_t seed_start = 220101;
    int n_seeds = 4;
    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) n_threads = std::min(4, std::max(1, std::atoi(argv[++i])));
        else if (a == "--ticks" && i + 1 < argc) T_total = std::atoi(argv[++i]);
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<uint64_t> seeds;
    for (int i = 0; i < n_seeds; ++i) seeds.push_back(seed_start + static_cast<uint64_t>(i));

    const std::vector<ForensicConfig> arms = {
        {"SC13_W2_ORIG_SHAM",   false, false, false, 12.0f, 0.04f,  4.5f},
        {"SC13_W2_EXACT_SHAM",  true,  false, false, 12.0f, 0.04f,  4.5f},
        {"C1_FIX1_UFAC_GATE",   true,  true,  false, 12.0f, 0.04f,  4.5f},
        {"C1_FIX2_PE_FF",       true,  false, true,  12.0f, 0.04f,  4.5f},
        {"C1_FIX1_AND_FIX2",    true,  true,  true,  12.0f, 0.04f,  4.5f},
        {"C1_FIX1_STRONG_NE",   true,  true,  true,  10.0f, 0.10f, 12.0f},
    };

    std::cout << "=== SO-14 Track C1: Forensic Loop Recovery (n=" << n_seeds << ": "
              << seed_start << ".." << (seed_start + n_seeds - 1) << ", T="
              << T_total << ", threads=" << n_threads << ") ===\n";
    std::cout << std::left << std::setw(20) << "ARM"
              << std::right << std::setw(7) << "maxWR"
              << std::setw(9) << "shamErr"
              << std::setw(7) << "cInt"
              << std::setw(7) << "cPost"
              << std::setw(8) << "RES"
              << std::setw(7) << "RSp"
              << std::setw(11) << "CH_I/CH_S"
              << std::setw(15) << "WO_I / WO_S"
              << std::setw(15) << "WHO_I / WHO_S"
              << std::setw(7) << "BvH"
              << std::setw(6) << "QT" << "\n";
    std::cout << std::string(120, '-') << "\n";

    std::ostringstream jout;
    jout << std::fixed << std::setprecision(6);
    jout << "{\n  \"track\": \"SO14_C1_LOOP_FORENSICS\",\n"
         << "  \"seed_start\": " << seed_start << ",\n"
         << "  \"n_seeds\": " << n_seeds << ",\n"
         << "  \"ticks\": " << T_total << ",\n"
         << "  \"arms\": [\n";

    auto t0 = std::chrono::steady_clock::now();
    for (size_t aidx = 0; aidx < arms.size(); ++aidx) {
        const auto& arm = arms[aidx];
        std::vector<C1Metrics> res(seeds.size());
        std::vector<std::thread> workers;
        for (size_t i = 0; i < seeds.size(); ++i) {
            workers.emplace_back([&, i]() {
                res[i] = run_seed(seeds[i], arm, T_total);
            });
            if (static_cast<int>(workers.size()) >= n_threads || i + 1 == seeds.size()) {
                for (auto& w : workers) w.join();
                workers.clear();
            }
        }

        float maxWR = 0.0f, maxShamErr = 0.0f;
        double sCInt = 0, sCPost = 0, sRES = 0, sRSp = 0, sCHI = 0, sCHS = 0, sWOI = 0, sWOS = 0, sWHOI = 0, sWHOS = 0, sBvH = 0, sQT = 0;
        int nFork = 0;
        bool allFin = true;
        for (const auto& r : res) {
            allFin = allFin && r.finite_ok;
            maxWR = std::max(maxWR, r.washout_resid);
            maxShamErr = std::max({maxShamErr, r.sham_ad_err, r.sham_uf_err});
            sCInt += r.cos_during_int;
            sCPost += r.cos_post_res;
            sRES += r.res_gain;
            sRSp += r.res_spec;
            sBvH += r.ben_vs_haz_gap;
            sQT += r.quiet_frac;
            if (r.fork_eligible) {
                nFork++;
                sCHI += r.ch_i; sCHS += r.ch_s;
                sWOI += r.wo_i; sWOS += r.wo_s;
                sWHOI += r.who_i; sWHOS += r.who_s;
            }
        }
        double invN = 1.0 / seeds.size();
        double invF = (nFork > 0) ? (1.0 / nFork) : 0.0;

        std::cout << std::left << std::setw(20) << arm.name
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(7) << maxWR
                  << std::setw(9) << std::setprecision(5) << maxShamErr
                  << std::setprecision(3)
                  << std::setw(7) << (sCInt * invN)
                  << std::setw(7) << (sCPost * invN)
                  << std::setw(8) << (sRES * invN)
                  << std::setw(7) << (sRSp * invN)
                  << "  " << std::setprecision(2) << std::setw(4) << (sCHI * invF) << "/" << std::setw(4) << (sCHS * invF)
                  << "  " << std::setprecision(4) << std::setw(6) << (sWOI * invF) << "/" << std::setw(6) << (sWOS * invF)
                  << "  " << std::setw(6) << (sWHOI * invF) << "/" << std::setw(6) << (sWHOS * invF)
                  << std::setprecision(3)
                  << std::setw(7) << (sBvH * invN)
                  << std::setw(6) << (sQT * invN)
                  << (allFin ? "" : " [NON-FINITE!]")
                  << "\n";

        jout << "    {\"arm\": \"" << arm.name << "\""
             << ", \"finite_all\": " << (allFin ? "true" : "false")
             << ", \"n_fork\": " << nFork
             << ", \"max_washout_resid\": " << maxWR
             << ", \"max_sham_err\": " << maxShamErr
             << ", \"cos_during_int\": " << (sCInt * invN)
             << ", \"cos_post_res\": " << (sCPost * invN)
             << ", \"res_gain\": " << (sRES * invN)
             << ", \"res_spec\": " << (sRSp * invN)
             << ", \"ch_i\": " << (sCHI * invF)
             << ", \"ch_s\": " << (sCHS * invF)
             << ", \"wo_i\": " << (sWOI * invF)
             << ", \"wo_s\": " << (sWOS * invF)
             << ", \"who_i\": " << (sWHOI * invF)
             << ", \"who_s\": " << (sWHOS * invF)
             << ", \"bvh\": " << (sBvH * invN)
             << ", \"quiet_frac\": " << (sQT * invN)
             << ", \"per_seed\": [";
        for (size_t i = 0; i < res.size(); ++i) {
            const auto& r = res[i];
            jout << "{\"seed\":" << r.seed << ",\"wr\":" << r.washout_resid
                 << ",\"sham_err\":" << std::max(r.sham_ad_err, r.sham_uf_err)
                 << ",\"res\":" << r.res_gain << ",\"rsp\":" << r.res_spec
                 << ",\"ch_i\":" << r.ch_i << ",\"ch_s\":" << r.ch_s
                 << ",\"wo_i\":" << r.wo_i << ",\"wo_s\":" << r.wo_s
                 << ",\"who_i\":" << r.who_i << ",\"who_s\":" << r.who_s
                 << ",\"bvh\":" << r.ben_vs_haz_gap << "}";
            if (i + 1 < res.size()) jout << ",";
        }
        jout << "]}" << (aidx + 1 < arms.size() ? "," : "") << "\n";
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jout << "  ],\n  \"wall_sec\": " << wall << "\n}\n";
    std::cout << "Total wall time: " << std::fixed << std::setprecision(2) << wall << " s\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        if (!ofs) {
            std::cerr << "Failed to write JSON to " << out_json << "\n";
            return 1;
        }
        ofs << jout.str();
        std::cout << "Wrote JSON report to " << out_json << "\n";
    }
    return 0;
}
