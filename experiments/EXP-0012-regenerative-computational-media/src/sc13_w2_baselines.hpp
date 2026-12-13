#pragma once
// ============================================================================
// SC13_BASELINES — Honest Stateful Comparators in Identical MicrocosmWorld
// ============================================================================
// 1. GruOnlineAgent  (GRU_ONLINE): Standard gated recurrent unit (H=64) with
//    online eligibility-trace learning from raw sensory vectors + h_phys, and
//    identical 4-channel bounded engagement port + causal fork support.
// 2. LpExplorerAgent (LP_EXPLORER): Oudeyer, Kaplan & Hafner (2007) Learning-
//    Progress intrinsic motivation comparator with associative value/sensory
//    predictor and per-channel LP tracking.
// 3. RandomDriftAgent (RANDOM_DRIFT): Rate-matched random engagement baseline
//    with online linear homeostatic readout.
// ============================================================================

#include "sc13_w2_organism.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sc13 {

inline float sigmoidf(float x) {
    if (x > 12.0f) return 1.0f;
    if (x < -12.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

// ============================================================================
// 1. GRU_ONLINE Comparator
// ============================================================================
class GruOnlineAgent {
public:
    int d_in = 64;
    int nh = 64;
    int n_act = 4;
    Rng64 rng;
    int tick = 0;

    std::vector<float> h;          // [nh]
    std::vector<float> w_z, u_z, b_z;
    std::vector<float> w_r, u_r, b_r;
    std::vector<float> w_h, u_h, b_h;
    std::vector<float> w_val;      // [nh]
    std::vector<float> w_act;      // [n_act * nh]
    std::vector<float> act_elig;   // [n_act * nh]
    std::vector<float> r_act;      // [n_act] temporal integrator (exact parity with SC13)
    std::vector<float> e_act;      // [n_act]
    int act_refrac = 0;
    float act_thresh = 0.025f;

    void init(int din, int hidden, int nact, uint64_t seed) {
        d_in = din; nh = hidden; n_act = nact;
        rng = Rng64(seed);
        tick = 0;
        h.assign(nh, 0.0f);
        float s_in = 1.0f / std::sqrt(static_cast<float>(d_in));
        float s_h = 0.7f / std::sqrt(static_cast<float>(nh));
        auto mk = [&](std::vector<float>& v, int n, float sc) {
            v.resize(n);
            for (int i = 0; i < n; ++i) v[i] = sc * rng.normal();
        };
        mk(w_z, nh * d_in, s_in); mk(u_z, nh * nh, s_h); b_z.assign(nh, -1.2f);
        mk(w_r, nh * d_in, s_in); mk(u_r, nh * nh, s_h); b_r.assign(nh, 0.0f);
        mk(w_h, nh * d_in, s_in); mk(u_h, nh * nh, s_h); b_h.assign(nh, 0.0f);
        w_val.assign(nh, 0.0f);
        w_act.assign(n_act * nh, 0.0f);
        for (int i = 0; i < n_act * nh; ++i) w_act[i] = 0.12f * rng.normal();
        act_elig.assign(n_act * nh, 0.0f);
        r_act.assign(n_act, 0.0f);
        e_act.assign(n_act, 0.0f);
        act_refrac = 0;
    }

    void zero_transient_states() {
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f);
        std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        act_refrac = 0;
    }

    float valence_readout() const {
        float s = 0.0f;
        for (int i = 0; i < nh; ++i) s += w_val[i] * h[i];
        return std::tanh(s);
    }

    OrganismStepInfo step(const float* ext_sens, float h_phys = 0.0f,
                          bool freeze_plast = false, bool suppress_action = false) {
        OrganismStepInfo info;
        float sens_e = 0.0f;
        if (ext_sens) {
            for (int k = 0; k < d_in; ++k) sens_e += ext_sens[k] * ext_sens[k];
        }
        bool quiet_in = (sens_e < 1e-4f);

        std::vector<float> z(nh, 0.0f), r(nh, 0.0f), h_cand(nh, 0.0f), next_h(nh, 0.0f);
        for (int i = 0; i < nh; ++i) {
            float sz = b_z[i], sr = b_r[i];
            if (!quiet_in) {
                const int row = i * d_in;
                for (int k = 0; k < d_in; ++k) {
                    sz += w_z[row + k] * ext_sens[k];
                    sr += w_r[row + k] * ext_sens[k];
                }
            }
            const int rrow = i * nh;
            for (int j = 0; j < nh; ++j) {
                sz += u_z[rrow + j] * h[j];
                sr += u_r[rrow + j] * h[j];
            }
            z[i] = sigmoidf(sz);
            r[i] = sigmoidf(sr);
        }
        for (int i = 0; i < nh; ++i) {
            float sh = b_h[i];
            if (!quiet_in) {
                const int row = i * d_in;
                for (int k = 0; k < d_in; ++k) sh += w_h[row + k] * ext_sens[k];
            }
            const int rrow = i * nh;
            for (int j = 0; j < nh; ++j) sh += u_h[rrow + j] * (r[j] * h[j]);
            h_cand[i] = std::tanh(sh);
            // Gentle leak during zero input so GRU can maintain working state across quiet gaps & still washout in 120 ticks
            float leak = quiet_in ? 0.97f : 1.0f;
            next_h[i] = leak * ((1.0f - z[i]) * h[i] + z[i] * h_cand[i]);
        }
        h.swap(next_h);

        float val_r = valence_readout();
        if (!freeze_plast && std::fabs(h_phys) > 1e-4f) {
            float err = h_phys - val_r;
            for (int i = 0; i < nh; ++i) {
                w_val[i] = std::max(-2.0f, std::min(2.0f, w_val[i] + 0.08f * err * h[i]));
            }
        }

        // Identical 4-channel bounded engagement port
        float best_d = -1e9f;
        int best_a = -1;
        for (int a = 0; a < n_act; ++a) {
            float d = 0.0f;
            const int row = a * nh;
            for (int i = 0; i < nh; ++i) d += w_act[row + i] * h[i];
            float gate = std::max(0.05f, 1.0f + 1.15f * val_r);
            float drv = std::max(0.0f, d * gate - e_act[a]);
            r_act[a] = 0.82f * r_act[a] + 0.18f * drv;
            e_act[a] *= 0.93f;
            if (r_act[a] > best_d) { best_d = r_act[a]; best_a = a; }
        }
        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_d > act_thresh) {
            chosen = best_a;
            act_refrac = 14;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.45f);
            const int row = chosen * nh;
            for (int i = 0; i < nh; ++i) act_elig[row + i] += h[i];
        }
        if (!freeze_plast) {
            for (int a = 0; a < n_act; ++a) {
                const int row = a * nh;
                for (int i = 0; i < nh; ++i) {
                    if (std::fabs(h_phys) > 1e-4f) {
                        w_act[row + i] = std::max(-1.0f, std::min(1.0f, w_act[row + i] + 0.06f * h_phys * act_elig[row + i]));
                    }
                    act_elig[row + i] *= 0.90f;
                }
            }
        }

        float hm = 0.0f;
        bool fin = true;
        for (int i = 0; i < nh; ++i) { hm += std::fabs(h[i]); fin = fin && std::isfinite(h[i]); }
        info.action = chosen;
        info.d_mean = hm / static_cast<float>(nh);
        info.val_readout = val_r;
        info.max_act_drive = std::max(0.0f, best_d);
        info.quiet = (info.d_mean < 0.05f);
        info.finite_ok = fin;
        tick++;
        return info;
    }

    // Energy-preserving displacement for matched causal fork comparison
    float apply_selective_displacement(int shift) {
        std::vector<float> nh_v(nh, 0.0f);
        int s = ((shift % nh) + nh) % nh;
        if (s == 0) s = nh / 2;
        float d2 = 0.0f;
        for (int i = 0; i < nh; ++i) {
            nh_v[(i + s) % nh] = h[i];
        }
        for (int i = 0; i < nh; ++i) {
            float df = nh_v[i] - h[i];
            d2 += df * df;
        }
        h.swap(nh_v);
        return std::sqrt(d2);
    }

    float apply_matched_sham(float target_delta, uint64_t sham_seed) {
        float n0 = vec_norm(h);
        if (n0 < 1e-6f) return 0.0f;
        Rng64 srng(sham_seed);
        std::vector<float> u(nh, 0.0f);
        for (int i = 0; i < nh; ++i) u[i] = srng.normal();
        float dot = vec_dot(u, h) / (n0 * n0);
        for (int i = 0; i < nh; ++i) u[i] -= dot * h[i];
        float un = vec_norm(u);
        if (un < 1e-6f) return 0.0f;
        float d_use = std::min(target_delta, 0.50f * n0);
        float sin_half = std::min(0.49f, d_use / (2.0f * n0));
        float cos_th = 1.0f - 2.0f * sin_half * sin_half;
        float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
        float d2 = 0.0f;
        for (int i = 0; i < nh; ++i) {
            float vn = cos_th * h[i] + sin_th * n0 * (u[i] / un);
            d2 += (vn - h[i]) * (vn - h[i]);
            h[i] = vn;
        }
        return std::sqrt(d2);
    }
};

// ============================================================================
// 2. LP_EXPLORER Comparator (Oudeyer, Kaplan & Hafner 2007)
// ============================================================================
class LpExplorerAgent {
public:
    int d_in = 64;
    int n_act = 4;
    Rng64 rng;
    int tick = 0;

    std::vector<float> trace_x;      // decaying sensory trace [d_in]
    std::vector<float> w_val;        // linear associative value predictor [d_in]
    std::vector<float> w_act;        // [n_act * d_in]
    std::vector<float> err_ema;      // per-channel error EMA [n_act]
    std::vector<float> prev_err_ema; // [n_act]
    std::vector<float> lp_score;     // learning progress [n_act]
    int last_act = -1;
    int last_act_age = 999;
    int act_refrac = 0;

    void init(int din, int nact, uint64_t seed) {
        d_in = din; n_act = nact;
        rng = Rng64(seed);
        tick = 0;
        trace_x.assign(d_in, 0.0f);
        w_val.assign(d_in, 0.0f);
        w_act.assign(n_act * d_in, 0.0f);
        for (int i = 0; i < n_act * d_in; ++i) w_act[i] = 0.10f * rng.normal();
        err_ema.assign(n_act, 0.5f);
        prev_err_ema.assign(n_act, 0.5f);
        lp_score.assign(n_act, 0.12f);
        last_act = -1;
        last_act_age = 999;
        act_refrac = 0;
    }

    void zero_transient_states() {
        std::fill(trace_x.begin(), trace_x.end(), 0.0f);
        act_refrac = 0;
    }

    float valence_readout() const {
        return std::tanh(vec_dot(w_val, trace_x));
    }

    OrganismStepInfo step(const float* ext_sens, float h_phys = 0.0f,
                          bool freeze_plast = false, bool suppress_action = false) {
        OrganismStepInfo info;
        float sens_e = 0.0f;
        if (ext_sens) {
            for (int k = 0; k < d_in; ++k) sens_e += ext_sens[k] * ext_sens[k];
        }
        bool quiet_in = (sens_e < 1e-4f);
        for (int k = 0; k < d_in; ++k) {
            trace_x[k] = 0.90f * trace_x[k] + (quiet_in ? 0.0f : 0.35f * ext_sens[k]);
        }
        float val_r = valence_readout();

        if (!freeze_plast && std::fabs(h_phys) > 1e-4f) {
            float err = h_phys - val_r;
            for (int k = 0; k < d_in; ++k) {
                w_val[k] = std::max(-2.0f, std::min(2.0f, w_val[k] + 0.15f * err * trace_x[k]));
            }
            if (last_act >= 0 && last_act_age <= 12) {
                prev_err_ema[last_act] = err_ema[last_act];
                err_ema[last_act] = 0.75f * err_ema[last_act] + 0.25f * std::fabs(err);
                lp_score[last_act] = 0.80f * lp_score[last_act] + 0.20f * (prev_err_ema[last_act] - err_ema[last_act]);
                const int row = last_act * d_in;
                for (int k = 0; k < d_in; ++k) {
                    w_act[row + k] = std::max(-1.0f, std::min(1.0f, w_act[row + k] + 0.12f * h_phys * trace_x[k]));
                }
            }
        }

        float tr_norm = vec_norm(trace_x);
        float best_s = -1e9f;
        int best_a = -1;
        for (int a = 0; a < n_act; ++a) {
            const int row = a * d_in;
            float assoc = 0.0f;
            for (int k = 0; k < d_in; ++k) assoc += w_act[row + k] * trace_x[k];
            // Oudeyer LP + learned association (only active when sensory trace is non-trivial)
            float sc = tr_norm * (0.35f + 1.5f * std::max(0.0f, lp_score[a]) + 0.6f * assoc);
            if (sc > best_s) { best_s = sc; best_a = a; }
        }

        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_s > 0.30f) {
            chosen = best_a;
            act_refrac = 14;
            last_act = chosen;
            last_act_age = 0;
        }
        last_act_age++;

        info.action = chosen;
        info.d_mean = tr_norm / std::sqrt(static_cast<float>(d_in));
        info.val_readout = val_r;
        info.max_act_drive = std::max(0.0f, best_s);
        info.quiet = (tr_norm < 0.08f);
        info.finite_ok = std::isfinite(val_r) && std::isfinite(tr_norm);
        tick++;
        return info;
    }
};

// ============================================================================
// 3. RANDOM_DRIFT Comparator (Rate-Matched Random Action + Linear Value)
// ============================================================================
class RandomDriftAgent {
public:
    int d_in = 64;
    int n_act = 4;
    Rng64 rng;
    std::vector<float> trace_x;
    std::vector<float> w_val;
    int act_refrac = 0;
    float p_act = 0.015f; // matched ~1.5% per-tick engagement rate

    void init(int din, int nact, uint64_t seed, float rate = 0.015f) {
        d_in = din; n_act = nact; p_act = rate;
        rng = Rng64(seed);
        trace_x.assign(d_in, 0.0f);
        w_val.assign(d_in, 0.0f);
        act_refrac = 0;
    }

    void zero_transient_states() {
        std::fill(trace_x.begin(), trace_x.end(), 0.0f);
        act_refrac = 0;
    }

    float valence_readout() const {
        return std::tanh(vec_dot(w_val, trace_x));
    }

    OrganismStepInfo step(const float* ext_sens, float h_phys = 0.0f,
                          bool freeze_plast = false, bool suppress_action = false) {
        OrganismStepInfo info;
        float sens_e = 0.0f;
        if (ext_sens) for (int k = 0; k < d_in; ++k) sens_e += ext_sens[k] * ext_sens[k];
        bool quiet_in = (sens_e < 1e-4f);
        for (int k = 0; k < d_in; ++k) {
            trace_x[k] = 0.90f * trace_x[k] + (quiet_in ? 0.0f : 0.35f * ext_sens[k]);
        }
        float val_r = valence_readout();
        if (!freeze_plast && std::fabs(h_phys) > 1e-4f) {
            float err = h_phys - val_r;
            for (int k = 0; k < d_in; ++k) {
                w_val[k] = std::max(-2.0f, std::min(2.0f, w_val[k] + 0.15f * err * trace_x[k]));
            }
        }
        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && rng.uniform() < p_act) {
            chosen = rng.randint(0, n_act - 1);
            act_refrac = 14;
        }
        info.action = chosen;
        info.val_readout = val_r;
        info.quiet = (vec_norm(trace_x) < 0.08f);
        info.finite_ok = std::isfinite(val_r);
        return info;
    }
};

} // namespace sc13
