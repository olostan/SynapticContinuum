#pragma once
// ============================================================================
// SC14_TEMPORAL_BASELINES — Strong Honest Conventional Comparators for Track A
// ============================================================================
// 1. BayesVolBandit: Piray & Daw (2021) / Nassar (2010) volatility-stochasticity
//    Kalman filter + Value-of-Information (VOI) over INSPECT vs ENGAGE!
//    Operates on raw continuous ext_sens[d_in] (learns prototype clusters online,
//    NO host site IDs or regime labels!).
// 2. PlasticGruOnline: Fixes SO-13's frozen-recurrent-weight flaw! Updates BOTH
//    recurrent weights (W_hh, W_xh) AND policy/value heads via online truncated
//    BPTT/eligibility gradients on the exact same 8-channel ENGAGE/INSPECT port!
// 3. BudgetMatchedRandom: Matches total INSPECT/ENGAGE exploration rate randomly
//    across active precursors to isolate directed epistemic selectivity.
// ============================================================================

#include "sc14_temporal_world.hpp"
#include <cmath>
#include <vector>

namespace sc14 {

// ----------------------------------------------------------------------------
// 1. Strong Normative Comparator: BayesVolBandit (Kalman + Volatility/Noise + VOI)
// ----------------------------------------------------------------------------
class BayesVolBandit {
public:
    int d_in = 64;
    int n_sites = 4;
    Rng64 rng;
    int refrac = 0;
    int last_action = -1;
    int last_action_age = 999;

    // Online unsupervised prototype discovery (no site IDs!)
    std::vector<std::vector<float>> proto; // [n_sites][d_in]
    std::vector<int> proto_used;
    std::vector<float> mu;                 // posterior mean valence
    std::vector<float> var;                // posterior variance (epistemic uncertainty)
    std::vector<float> vol;                // learned volatility (process noise q)
    std::vector<float> stoch;              // learned stochasticity (observation noise r)
    std::vector<float> pe_drift;           // slow signed PE for drift vs noise
    std::vector<float> w_sens_val;         // learned linear sensory-valence readout for INSPECT
    std::vector<std::vector<float>> proto_to_act; // [n_sites][n_sites] learned motor mapping
    int last_proto = -1;

    void init(int d, int ns, uint64_t seed) {
        d_in = d; n_sites = ns; rng = Rng64(seed);
        refrac = 0; last_action = -1; last_action_age = 999; last_proto = -1;
        proto.assign(ns, std::vector<float>(d, 0.0f));
        proto_used.assign(ns, 0);
        mu.assign(ns, 0.0f);
        var.assign(ns, 0.45f);
        vol.assign(ns, 0.0015f);
        stoch.assign(ns, 0.08f);
        pe_drift.assign(ns, 0.0f);
        w_sens_val.assign(d, 0.0f);
        proto_to_act.assign(ns, std::vector<float>(ns, 0.25f));
    }

    int match_or_alloc_proto(const std::vector<float>& x) {
        int best = -1;
        float best_c = 0.45f;
        for (int k = 0; k < n_sites; ++k) {
            if (!proto_used[k]) continue;
            float c = vec_cos(x, proto[k]);
            if (c > best_c) { best_c = c; best = k; }
        }
        if (best >= 0) {
            for (int i = 0; i < d_in; ++i) proto[best][i] = 0.95f * proto[best][i] + 0.05f * x[i];
            return best;
        }
        for (int k = 0; k < n_sites; ++k) {
            if (!proto_used[k]) {
                proto_used[k] = 1;
                proto[k] = x;
                return k;
            }
        }
        // Fallback nearest
        best = 0; best_c = -2.0f;
        for (int k = 0; k < n_sites; ++k) {
            float c = vec_cos(x, proto[k]);
            if (c > best_c) { best_c = c; best = k; }
        }
        return best;
    }

    int step(const std::vector<float>& sens, float h_phys, bool freeze_plast = false) {
        float e = vec_dot(sens, sens);
        bool quiet = (e < 1e-4f);

        // Kalman process-noise prediction step (increases variance by learned volatility vol[k])
        if (!freeze_plast && !quiet) {
            for (int k = 0; k < n_sites; ++k) {
                if (proto_used[k]) var[k] = std::min(1.0f, var[k] + vol[k]);
            }
        }

        // Learn sensory value readout from direct physical outcomes
        bool is_direct = (std::fabs(h_phys) > 0.15f);
        bool is_inspect = (!is_direct && h_phys < -0.02f && h_phys > -0.10f &&
                           last_action >= n_sites && last_action_age <= 5);
        if (!freeze_plast && is_direct) {
            float pred_s = vec_dot(w_sens_val, sens);
            float err_s = h_phys - pred_s;
            for (int i = 0; i < d_in; ++i) w_sens_val[i] += 0.12f * err_s * sens[i];
        }

        // Kalman measurement update
        if (!freeze_plast && (is_direct || is_inspect) && last_proto >= 0) {
            int p = last_proto;
            float obs = is_direct ? h_phys : std::max(-1.0f, std::min(1.0f, 0.85f * vec_dot(w_sens_val, sens)));
            float pe = obs - mu[p];
            pe_drift[p] = 0.78f * pe_drift[p] + 0.22f * pe;
            float pe2 = pe * pe;
            // Separate volatility (drift^2) vs stochasticity (residual variance)
            float drift2 = pe_drift[p] * pe_drift[p];
            stoch[p] = 0.85f * stoch[p] + 0.15f * std::max(0.02f, pe2 - drift2);
            vol[p]   = 0.85f * vol[p]   + 0.15f * std::max(0.0002f, std::min(0.025f, 0.018f * drift2 / (stoch[p] + 0.03f)));

            float r_obs = is_direct ? stoch[p] : (stoch[p] + 0.12f);
            float kg = var[p] / (var[p] + r_obs + 1e-4f);
            mu[p] = std::max(-1.0f, std::min(1.0f, mu[p] + kg * pe));
            var[p] = std::max(0.02f, (1.0f - kg) * var[p]);

            int a_ch = (last_action >= n_sites) ? (last_action - n_sites) : last_action;
            if (a_ch >= 0 && a_ch < n_sites) {
                proto_to_act[p][a_ch] = std::min(1.5f, proto_to_act[p][a_ch] + 0.45f);
            }
        } else if (!freeze_plast && h_phys < -0.07f && last_proto >= 0 && last_action >= 0) {
            int a_ch = (last_action >= n_sites) ? (last_action - n_sites) : last_action;
            if (a_ch >= 0 && a_ch < n_sites) {
                proto_to_act[last_proto][a_ch] = std::max(0.05f, proto_to_act[last_proto][a_ch] - 0.18f);
            }
        }

        int chosen = -1;
        if (refrac > 0) {
            refrac--;
            last_action_age = std::min(999, last_action_age + 1);
            return -1;
        }
        if (!quiet && e > 0.35f && !is_direct && !is_inspect) {
            int p = match_or_alloc_proto(sens);
            last_proto = p;
            // Pick best learned motor channel for this prototype (with small epsilon exploration for motor mapping)
            int best_ch = 0;
            float best_w = -1.0f;
            for (int a = 0; a < n_sites; ++a) {
                float w = proto_to_act[p][a] + 0.05f * rng.uniform();
                if (w > best_w) { best_w = w; best_ch = a; }
            }
            // Normative Value of Information (VOI):
            // ENGAGE if expected value > 0.02; INSPECT if expected value <= 0.02 AND epistemic std > 0.34; else ABSTAIN!
            float sd = std::sqrt(var[p]);
            if (mu[p] + 0.15f * sd > 0.05f) {
                chosen = best_ch; // ENGAGE
            } else if (sd > 0.34f) {
                chosen = n_sites + best_ch; // INSPECT (low-cost information gathering!)
            }
            if (chosen >= 0) {
                refrac = 12;
                last_action = chosen;
                last_action_age = 0;
            }
        } else {
            last_action_age = std::min(999, last_action_age + 1);
        }
        return chosen;
    }
};

// ----------------------------------------------------------------------------
// 2. Fair Online Plastic GRU (Trains BOTH Recurrent Weights & Policy/Value Heads!)
// ----------------------------------------------------------------------------
class PlasticGruOnline {
public:
    int d_in = 64;
    int h_dim = 48;
    int n_sites = 4;
    Rng64 rng;
    int refrac = 0;
    int last_action = -1;
    int last_action_age = 999;

    std::vector<float> h, h_prev, x_prev;
    std::vector<float> w_xh, w_hh, b_h; // plastic recurrent weights (updated online!)
    std::vector<float> w_val;           // [h_dim] value readout
    std::vector<float> w_act;           // [2*n_sites * h_dim] action readout
    std::vector<float> elig_act;        // [2*n_sites * h_dim]
    std::vector<float> elig_hh;         // [h_dim * h_dim] truncated-BPTT eligibility for W_hh!
    std::vector<float> elig_xh;         // [h_dim * d_in] truncated-BPTT eligibility for W_xh!

    void init(int d, int ns, uint64_t seed) {
        d_in = d; n_sites = ns; rng = Rng64(seed);
        refrac = 0; last_action = -1; last_action_age = 999;
        h.assign(h_dim, 0.0f); h_prev.assign(h_dim, 0.0f); x_prev.assign(d_in, 0.0f);
        w_xh.resize(h_dim * d_in);
        w_hh.resize(h_dim * h_dim);
        b_h.assign(h_dim, 0.0f);
        float s_x = 1.0f / std::sqrt(static_cast<float>(d_in));
        float s_h = 0.65f / std::sqrt(static_cast<float>(h_dim));
        for (auto& v : w_xh) v = s_x * rng.normal();
        for (auto& v : w_hh) v = s_h * rng.normal();
        w_val.assign(h_dim, 0.0f);
        w_act.assign(2 * ns * h_dim, 0.0f);
        for (auto& v : w_act) v = 0.08f * rng.normal();
        elig_act.assign(2 * ns * h_dim, 0.0f);
        elig_hh.assign(h_dim * h_dim, 0.0f);
        elig_xh.assign(h_dim * d_in, 0.0f);
    }

    int step(const std::vector<float>& sens, float h_phys, bool freeze_plast = false) {
        float e = vec_dot(sens, sens);
        bool quiet = (e < 1e-4f);
        h_prev = h;

        std::vector<float> next_h(h_dim, 0.0f);
        std::vector<float> dtanh(h_dim, 0.0f);
        for (int i = 0; i < h_dim; ++i) {
            float pre = b_h[i];
            if (!quiet) {
                const int rx = i * d_in;
                for (int k = 0; k < d_in; ++k) pre += w_xh[rx + k] * sens[k];
            }
            const int rh = i * h_dim;
            for (int j = 0; j < h_dim; ++j) pre += w_hh[rh + j] * h_prev[j];
            float y = std::tanh(pre);
            // Leaky GRU-like state update
            next_h[i] = 0.72f * h_prev[i] + 0.28f * y;
            dtanh[i] = 0.28f * (1.0f - y * y);
        }
        h.swap(next_h);

        // Online eligibility traces for BOTH recurrent W_hh and input W_xh (real recurrent learning!)
        if (!freeze_plast) {
            for (int i = 0; i < h_dim; ++i) {
                const int rh = i * h_dim;
                for (int j = 0; j < h_dim; ++j) {
                    elig_hh[rh + j] = 0.85f * elig_hh[rh + j] + dtanh[i] * h_prev[j];
                }
                const int rx = i * d_in;
                if (!quiet) {
                    for (int k = 0; k < d_in; ++k) {
                        elig_xh[rx + k] = 0.85f * elig_xh[rx + k] + dtanh[i] * sens[k];
                    }
                } else {
                    for (int k = 0; k < d_in; ++k) elig_xh[rx + k] *= 0.85f;
                }
            }
        }

        // Value prediction & online weight updates (including recurrent W_hh, W_xh!)
        float v_pred = vec_dot(w_val, h);
        if (!freeze_plast && std::fabs(h_phys) > 0.02f) {
            float td = h_phys - v_pred;
            for (int i = 0; i < h_dim; ++i) {
                float grad_h = td * w_val[i];
                w_val[i] = std::max(-1.5f, std::min(1.5f, w_val[i] + 0.08f * td * h[i]));
                // Backprop value error into recurrent W_hh and input W_xh!
                const int rh = i * h_dim;
                for (int j = 0; j < h_dim; ++j) {
                    w_hh[rh + j] = std::max(-1.0f, std::min(1.0f, w_hh[rh + j] + 0.015f * grad_h * elig_hh[rh + j]));
                }
                const int rx = i * d_in;
                for (int k = 0; k < d_in; ++k) {
                    w_xh[rx + k] = std::max(-1.0f, std::min(1.0f, w_xh[rx + k] + 0.015f * grad_h * elig_xh[rx + k]));
                }
            }
            for (int a = 0; a < 2 * n_sites; ++a) {
                const int ra = a * h_dim;
                for (int i = 0; i < h_dim; ++i) {
                    w_act[ra + i] = std::max(-1.5f, std::min(1.5f, w_act[ra + i] + 0.08f * td * elig_act[ra + i]));
                }
            }
        }
        for (auto& v : elig_act) v *= 0.86f;

        int chosen = -1;
        if (refrac > 0) {
            refrac--;
            last_action_age = std::min(999, last_action_age + 1);
            return -1;
        }
        if (!quiet && e > 0.30f) {
            int best_a = -1;
            float best_q = 0.05f;
            for (int a = 0; a < 2 * n_sites; ++a) {
                float q = 0.0f;
                const int ra = a * h_dim;
                for (int i = 0; i < h_dim; ++i) q += w_act[ra + i] * h[i];
                q += 0.10f * rng.normal(); // exploration noise
                if (q > best_q) { best_q = q; best_a = a; }
            }
            if (best_a >= 0) {
                chosen = best_a;
                refrac = 12;
                const int ra = chosen * h_dim;
                for (int i = 0; i < h_dim; ++i) elig_act[ra + i] = std::min(1.0f, elig_act[ra + i] + h[i]);
                last_action = chosen;
                last_action_age = 0;
            }
        } else {
            last_action_age = std::min(999, last_action_age + 1);
        }
        return chosen;
    }
};

// ----------------------------------------------------------------------------
// 3. Budget-Matched Random Probing Comparator
// ----------------------------------------------------------------------------
class BudgetMatchedRandom {
public:
    int n_sites = 4;
    Rng64 rng;
    int refrac = 0;
    float p_engage = 0.22f;
    float p_inspect = 0.14f;

    void init(int ns, uint64_t seed, float pe = 0.22f, float pi = 0.14f) {
        n_sites = ns; rng = Rng64(seed); refrac = 0; p_engage = pe; p_inspect = pi;
    }

    int step(const std::vector<float>& sens) {
        if (refrac > 0) { refrac--; return -1; }
        float e = vec_dot(sens, sens);
        if (e < 0.30f) return -1;
        float u = rng.uniform();
        if (u < p_engage) {
            refrac = 12;
            return rng.randint(0, n_sites - 1);
        } else if (u < p_engage + p_inspect) {
            refrac = 12;
            return n_sites + rng.randint(0, n_sites - 1);
        }
        return -1;
    }
};

} // namespace sc14
