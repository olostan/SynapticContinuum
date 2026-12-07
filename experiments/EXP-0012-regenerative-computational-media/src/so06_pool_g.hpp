#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace so06 {

// Reusable Substrate-Embedded Gating & Initiative Sheet (Pool_G)
// Symmetric competing sub-populations: 0..(n_ports-2) are sensory ports, (n_ports-1) is Quiet/Rest.
// Zero external EMA/LP/episode-clock controller and zero hardcoded port biases.
struct PoolGConfig {
    uint32_t n_g_per_pop = 64;
    float nu_scale       = 14.0f;   // maps Pool_A active-window mean_err into [0..1]
    float alpha_fast     = 0.045f;  // ~22 active-step local trace
    float alpha_slow     = 0.0065f; // ~150 active-step local trace
    float lp_deadzone    = 0.012f;
    float eta_hab        = 0.013f;  // builds when active & unreduced error
    float hab_lp_supp    = 18.0f;   // LP suppresses habituation
    float dishab_gain    = 2.00f;   // upward surprise against slow trace dishabituates newly changed ports
    float gamma_hab      = 0.00025f;// slow recovery when silent
    float hab_cap        = 1.0f;

    float eta_fat        = 0.0022f; // firing fatigue creates endogenous dwell time (~60-150 steps)
    float gamma_fat      = 0.011f;  // recovery when silent

    float I_base         = 0.14f;
    float I_rest         = 0.24f;   // non-inhibiting Rest baseline (disinhibited when sensory ports quiet)
    float w_self         = 0.40f;   // hysteresis / dwell stability
    float w_lp           = 3.40f;   // curiosity / learning progress drive
    float w_nov          = 0.65f;   // novelty drive
    float w_hab          = 0.85f;   // habituation suppression
    float w_fat          = 0.36f;   // fatigue -> endogenous switching / rest
    float w_lat          = 0.50f;   // winner-take-all lateral inhibition among sensory ports
    float noise          = 0.016f;
    float act_th         = 0.18f;
};

struct PoolGState {
    PoolGConfig cfg;
    int n_ports = 4;
    std::vector<float> a, exp_f, sum_f, exp_s, sum_s, hab, fat, jit;
    std::vector<float> mean_a;

    template <typename RngT>
    void init(const PoolGConfig& c, RngT& rng, int num_ports = 4) {
        cfg = c;
        n_ports = num_ports;
        uint32_t ng = static_cast<uint32_t>(n_ports) * c.n_g_per_pop;
        a.assign(ng, 0.0f);
        exp_f.assign(ng, 0.0f);
        sum_f.assign(ng, 0.0f);
        exp_s.assign(ng, 0.0f);
        sum_s.assign(ng, 0.0f);
        hab.assign(ng, 0.0f);
        fat.assign(ng, 0.0f);
        jit.resize(ng);
        for (uint32_t i = 0; i < ng; ++i) jit[i] = rng.uniform_f(0.95f, 1.05f);
        mean_a.assign(n_ports, 0.0f);
    }

    void zero_state() {
        std::fill(a.begin(), a.end(), 0.0f);
        std::fill(exp_f.begin(), exp_f.end(), 0.0f);
        std::fill(sum_f.begin(), sum_f.end(), 0.0f);
        std::fill(exp_s.begin(), exp_s.end(), 0.0f);
        std::fill(sum_s.begin(), sum_s.end(), 0.0f);
        std::fill(hab.begin(), hab.end(), 0.0f);
        std::fill(fat.begin(), fat.end(), 0.0f);
        std::fill(mean_a.begin(), mean_a.end(), 0.0f);
    }

    void copy_state_from(const PoolGState& src) {
        a = src.a; exp_f = src.exp_f; sum_f = src.sum_f;
        exp_s = src.exp_s; sum_s = src.sum_s;
        hab = src.hab; fat = src.fat; mean_a = src.mean_a;
    }

    // Step Pool_G one continuous timestep; returns active port in [0, n_ports-1] (n_ports-1 = Rest).
    template <typename RngT>
    int step(double last_mean_err, bool sens_active, RngT& rng, bool allow_rest = true) {
        const auto& c = cfg;
        const int rest_idx = n_ports - 1;
        const float nu_obs = std::clamp(static_cast<float>(last_mean_err) * c.nu_scale, 0.0f, 1.0f);
        const float sens_gate = sens_active ? 1.0f : 0.0f;

        float sum_sens = 0.0f;
        for (int p = 0; p < rest_idx; ++p) sum_sens += mean_a[p];

        std::vector<float> new_means(n_ports, 0.0f);
        for (int p = 0; p < n_ports; ++p) {
            if (p == rest_idx && !allow_rest) {
                for (uint32_t m = 0; m < c.n_g_per_pop; ++m) a[p * c.n_g_per_pop + m] = 0.0f;
                continue;
            }
            float lat = (p < rest_idx) ? (sum_sens - mean_a[p]) : sum_sens;
            float self_exc = (p < rest_idx) ? (c.w_self * mean_a[p]) : 0.0f;
            float m_sum = 0.0f;
            for (uint32_t m = 0; m < c.n_g_per_pop; ++m) {
                uint32_t idx = static_cast<uint32_t>(p) * c.n_g_per_pop + m;
                float g = a[idx];
                float noise = rng.uniform_f(-c.noise, c.noise);
                float drive = 0.0f;
                if (p < rest_idx) {
                    // Sensory-window-gated local bias-corrected error traces (no silent-settle dilution)
                    float wf = g * sens_gate * c.alpha_fast;
                    float ws = g * sens_gate * c.alpha_slow;
                    exp_f[idx] = std::clamp((1.0f - wf) * exp_f[idx] + wf, 0.0f, 1.0f);
                    sum_f[idx] = std::clamp((1.0f - wf) * sum_f[idx] + wf * nu_obs, 0.0f, 1.0f);
                    exp_s[idx] = std::clamp((1.0f - ws) * exp_s[idx] + ws, 0.0f, 1.0f);
                    sum_s[idx] = std::clamp((1.0f - ws) * sum_s[idx] + ws * nu_obs, 0.0f, 1.0f);

                    float ef = (exp_f[idx] > 1e-4f) ? (sum_f[idx] / exp_f[idx]) : 0.40f;
                    float es = (exp_s[idx] > 1e-4f) ? (sum_s[idx] / exp_s[idx]) : 0.40f;
                    float lp_gate = std::clamp((exp_f[idx] - 0.15f) / 0.15f, 0.0f, 1.0f);
                    float lp = lp_gate * std::max(0.0f, es - ef - c.lp_deadzone);

                    // Upward surprise (ef rising sharply above slow baseline es) dishabituates changed ports
                    float up_surp = lp_gate * g * std::max(0.0f, ef - es - 0.14f);
                    float hab_cur = hab[idx];
                    if (up_surp > 0.0f) {
                        hab_cur *= std::max(0.20f, 1.0f - c.dishab_gain * up_surp);
                    }

                    float suppress = std::min(1.0f, c.hab_lp_supp * lp + 10.0f * up_surp);
                    float h_n = hab_cur + g * sens_gate * c.eta_hab * (1.0f - suppress) * (0.15f + nu_obs)
                                        - (1.0f - g) * c.gamma_hab * hab_cur;
                    hab[idx] = std::clamp(h_n, 0.0f, c.hab_cap);

                    float f_n = fat[idx] + g * c.eta_fat * (1.0f - fat[idx])
                                         - (1.0f - g) * c.gamma_fat * fat[idx];
                    fat[idx] = std::clamp(f_n, 0.0f, 1.0f);

                    drive = c.I_base * jit[idx] + self_exc + c.w_lp * lp + c.w_nov * ef
                          - c.w_hab * hab[idx] - c.w_fat * fat[idx] - c.w_lat * lat + noise;
                } else {
                    drive = c.I_rest * jit[idx] + self_exc - c.w_lat * lat + noise;
                }
                float fire = (drive > 0.0f) ? std::tanh(2.4f * drive) : 0.0f;
                float gn = std::clamp(0.75f * g + 0.25f * fire, 0.0f, 1.0f);
                a[idx] = gn;
                m_sum += gn;
            }
            new_means[p] = m_sum / c.n_g_per_pop;
        }
        mean_a = new_means;

        int best = rest_idx;
        float best_v = c.act_th;
        for (int p = 0; p < n_ports; ++p) {
            if (p == rest_idx && !allow_rest) continue;
            if (mean_a[p] > best_v) { best_v = mean_a[p]; best = p; }
        }
        return best;
    }
};

} // namespace so06
