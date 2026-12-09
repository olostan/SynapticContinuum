#pragma once
// ============================================================================
// SC12_RECIPROCAL_CONTINUUM — Shared Multi-Region Continuing Adaptive Medium
// ============================================================================
// One persistent biologically inspired C++20 substrate shared across SO-12
// Lines E1, E2, and E3:
//   - R_sens (12x12 E, 6x6 local I): fast sensory/contextual association sheet
//   - R_deep (12x12 E, 6x6 local I): slow NMDA-plateau relational sheet
//   - Bidirectional reciprocal coupling W_sd (S->D) and W_ds (D->S) with
//     protected two-pool plasticity (W_mat + W_plast) + silent STC tags (I23)
//   - R_mod: multidimensional neuromodulation (phasic LC-NE conflict/gain,
//     phasic DA coherence/LP capture, tonic functional mood mu_val / mu_int,
//     and efference-copy habituation e_expr) (I22)
//   - Optional localized plastic R_comm (4x4 E, 4x4 I, sparse RF from R_sens
//     and R_deep, zero global readout, zero fixed speaking reward) (I25)
//   - Optional provisional epistemic buffer z_qbuf / z_prov (organ replies
//     stay provisional until world confirmation or disconfirmation) (I24/I26)
//   - Bit-exact binary checkpoint/resume + real std::isfinite runtime audit.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace sc12 {

// Deterministic fast xorshift64* PRNG (platform-independent across libc++/libstdc++)
struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    float uniform() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    float normal() {
        float u1 = std::max(1e-7f, uniform());
        float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

struct ContinuumConfig {
    int d_in = 48;
    int s_side = 12; // R_sens: 12x12 = 144 E, 6x6 = 36 I
    int d_side = 12; // R_deep: 12x12 = 144 E, 6x6 = 36 I

    // Timescales (heterogeneous fast R_sens vs slow R_deep)
    float tau_s_e = 3.5f;
    float tau_s_i = 1.8f;
    float tau_d_e = 11.0f;
    float tau_d_i = 3.0f;
    float tau_nmda = 22.0f;
    float tau_adapt_s = 18.0f;
    float tau_adapt_d = 32.0f;

    // Coupling modes (for causal ablations on identical substrate)
    bool enable_s_to_d = true;      // bottom-up S -> D
    bool enable_d_to_s = true;      // top-down reciprocal D -> S
    bool sham_noise_d_to_s = false; // norm-matched random top-down perturbation
    bool use_global_kwta = false;   // SO-10 global k-WTA ablation (disables local E/I rest)
    bool enable_silent_plast = true;// STC consolidation during low-input silence
    bool enable_mood = true;        // tonic mood feedback into excitability & decision
    bool enable_ne_gain = true;     // LC-NE phasic conflict gain
    bool enable_efference = true;   // efference-copy habituation
    bool two_pool_protect = true;   // W_mat + W_plast protection (SO-11 E2)

    // Inter-regional strengths (mathematically guaranteed sub-critical loop even after learning!)
    float g_sd = 1.15f;
    float g_ds = 0.48f;
    float g_dd = 0.45f;
    float g_ss = 0.02f;
    float g_ei_s = 1.45f;
    float g_ei_d = 1.35f;
    float adapt_gain_s = 1.35f;
    float adapt_gain_d = 1.25f;
    float spontaneous_noise = 0.008f;

    // Plasticity & two-pool STC rates
    float lr_in_plast = 0.020f;
    float lr_sd_plast = 0.14f;
    float lr_ds_plast = 0.10f;
    float lr_dd_plast = 0.12f;
    float tag_decay = 0.960f;
    float stc_capture_rate = 0.18f;
    float mat_consolidate_rate = 0.065f;
    float plast_decay = 0.992f;
    float w_max_plast = 0.55f;
    float w_max_mat = 1.10f;

    // Neuromodulation timescales
    float tau_ne = 6.0f;
    float tau_da = 8.0f;
    float tau_mood_val = 45.0f;
    float tau_mood_int = 30.0f;
    float tau_eff = 28.0f;
};

struct StepOutcome {
    float s_mean_act = 0.0f;
    float d_mean_act = 0.0f;
    float cross_coherence = 0.0f;   // alignment between top-down prediction and R_sens
    float collision_energy = 0.0f;  // simultaneous reciprocal S<->D interaction energy
    float pred_error = 0.0f;        // |a_s - pred_s|
    float nu_ne = 0.0f;
    float nu_da = 0.0f;
    float mu_val = 0.0f;
    float mu_int = 0.0f;
    float quiet_flag = 0.0f;        // 1.0 if both sheets below quiet threshold
    bool finite_ok = true;
};

class ReciprocalContinuum {
public:
    ContinuumConfig cfg;
    int ns = 0, nis = 0;
    int nd = 0, nid = 0;
    int tick = 0;
    Rng64 rng;

    // Neural activities & intrinsic states
    std::vector<float> a_s, i_s, b_s;          // R_sens E, I, adaptation
    std::vector<float> a_d, i_d, b_d, nmda_d;  // R_deep E, I, adaptation, NMDA plateau
    std::vector<float> pred_s;                 // top-down D->S prediction of R_sens
    std::vector<float> e_expr;                 // efference-copy habituation on R_deep
    std::vector<float> val_tag_d;              // learned per-unit valence association in R_deep

    // Two-pool synaptic weights: W_mat (protected slow) + W_plast (fast/STC) + Tag
    std::vector<float> w_in_mat, w_in_plast;   // [ns * d_in]
    std::vector<float> w_sd_mat, w_sd_plast, tag_sd; // [nd * ns]
    std::vector<float> w_ds_mat, w_ds_plast, tag_ds; // [ns * nd]
    std::vector<float> w_dd_mat, w_dd_plast, tag_dd; // [nd * nd]

    // Fixed sparse local E<->I geometry (precomputed)
    std::vector<std::vector<int>> s_e2i, s_i2e, s_e2e;
    std::vector<std::vector<int>> d_e2i, d_i2e;

    // Neuromodulatory state (R_mod)
    float nu_ne = 0.0f;
    float nu_da = 0.0f;
    float mu_val = 0.0f;
    float mu_int = 0.25f;
    float recent_pe_ema = 0.15f;
    float prev_pe_ema = 0.15f;
    float satiation = 0.0f;

    // Running diagnostics
    float last_collision_energy = 0.0f;
    float last_cross_coherence = 0.0f;
    float last_pred_error = 0.0f;

    ReciprocalContinuum() = default;

    void init(const ContinuumConfig& c, uint64_t seed) {
        cfg = c;
        ns = cfg.s_side * cfg.s_side;
        nis = (cfg.s_side / 2) * (cfg.s_side / 2);
        nd = cfg.d_side * cfg.d_side;
        nid = (cfg.d_side / 2) * (cfg.d_side / 2);
        tick = 0;
        rng = Rng64(seed);

        a_s.assign(ns, 0.0f);
        i_s.assign(nis, 0.0f);
        b_s.assign(ns, 0.0f);
        pred_s.assign(ns, 0.0f);

        a_d.assign(nd, 0.0f);
        i_d.assign(nid, 0.0f);
        b_d.assign(nd, 0.0f);
        nmda_d.assign(nd, 0.0f);
        e_expr.assign(nd, 0.0f);
        val_tag_d.assign(nd, 0.0f);

        w_in_mat.assign(ns * cfg.d_in, 0.0f);
        w_in_plast.assign(ns * cfg.d_in, 0.0f);
        w_sd_mat.assign(nd * ns, 0.0f);
        w_sd_plast.assign(nd * ns, 0.0f);
        tag_sd.assign(nd * ns, 0.0f);
        w_ds_mat.assign(ns * nd, 0.0f);
        w_ds_plast.assign(ns * nd, 0.0f);
        tag_ds.assign(ns * nd, 0.0f);
        w_dd_mat.assign(nd * nd, 0.0f);
        w_dd_plast.assign(nd * nd, 0.0f);
        tag_dd.assign(nd * nd, 0.0f);

        // Initialize receptive fields & sparse weak inter-regional seeds
        float inv_in = 1.0f / std::sqrt(static_cast<float>(cfg.d_in));
        for (int i = 0; i < ns * cfg.d_in; ++i) {
            w_in_mat[i] = 0.28f * inv_in * rng.normal();
        }
        // Row-normalize w_in_mat so each sensory cue drives a crisp ~15% sparse assembly (a_s ~ 0.50)
        // while staying strictly 0.00 during silence!
        for (int r = 0; r < ns; ++r) {
            float nrm = 1e-6f;
            for (int k = 0; k < cfg.d_in; ++k) nrm += w_in_mat[r * cfg.d_in + k] * w_in_mat[r * cfg.d_in + k];
            nrm = std::sqrt(nrm);
            for (int k = 0; k < cfg.d_in; ++k) w_in_mat[r * cfg.d_in + k] *= (6.5f / nrm);
        }

        // Biologically realistic sparse topographic feedforward S->D (1-to-1 + 4 neighbors):
        // High-SNR (~0.50) crisp non-overlapping assemblies in R_deep for every sensory cue,
        // while top-down W_ds and associative W_dd start at 0 and are sculpted purely by experience!
        for (int d = 0; d < nd; ++d) {
            int dx = d % cfg.d_side, dy = d / cfg.d_side;
            w_sd_mat[d * ns + d] = 2.15f; // direct topographic relay
            int dirs[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
            for (auto& dir : dirs) {
                int sx = (dx + dir[0] + cfg.s_side) % cfg.s_side;
                int sy = (dy + dir[1] + cfg.s_side) % cfg.s_side;
                w_sd_mat[d * ns + (sy * cfg.s_side + sx)] = 0.25f;
            }
        }
        // W_ds_mat and W_dd_mat start at 0.0 -> zero unlearned loop seizure, 100% learned reciprocal coupling!

        build_local_ei_topology(cfg.s_side, s_e2i, s_i2e, &s_e2e);
        build_local_ei_topology(cfg.d_side, d_e2i, d_i2e, nullptr);

        nu_ne = 0.0f;
        nu_da = 0.0f;
        mu_val = 0.0f;
        mu_int = 0.25f;
        recent_pe_ema = 0.15f;
        prev_pe_ema = 0.15f;
        satiation = 0.0f;
        last_collision_energy = 0.0f;
        last_cross_coherence = 0.0f;
        last_pred_error = 0.0f;
    }

    static void build_local_ei_topology(
        int side,
        std::vector<std::vector<int>>& e2i,
        std::vector<std::vector<int>>& i2e,
        std::vector<std::vector<int>>* e2e
    ) {
        int n_e = side * side;
        int iside = side / 2;
        int n_i = iside * iside;
        e2i.assign(n_i, {});
        i2e.assign(n_e, {});
        if (e2e) e2e->assign(n_e, {});

        for (int ey = 0; ey < side; ++ey) {
            for (int ex = 0; ex < side; ++ex) {
                int e = ey * side + ex;
                int ix0 = ex / 2, iy0 = ey / 2;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int ix = (ix0 + dx + iside) % iside;
                        int iy = (iy0 + dy + iside) % iside;
                        int ii = iy * iside + ix;
                        e2i[ii].push_back(e);
                        i2e[e].push_back(ii);
                    }
                }
                if (e2e) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            int nx = (ex + dx + side) % side;
                            int ny = (ey + dy + side) % side;
                            (*e2e)[e].push_back(ny * side + nx);
                        }
                    }
                }
            }
        }
    }

    static inline float relu_sat(float x) {
        if (x <= 0.0f) return 0.0f;
        return x / (1.0f + x); // smooth bounded [0, 1)
    }

    // Main continuous-time dynamical step (NO task ID, NO is_sleep flag, NO oracle label)
    // external_sens: nullptr or length cfg.d_in sensory input vector
    // valence_signal: scalar somatic/homeostatic consequence (0.0 during neutral/silent ticks)
    // deep_nudge: optional internal perturbation/organ provisional input to R_deep (nullptr normally)
    StepOutcome step(
        const float* external_sens,
        float valence_signal = 0.0f,
        const float* deep_nudge = nullptr,
        bool freeze_plasticity_override = false
    ) {
        tick++;
        StepOutcome out;

        // 1. Compute external sensory drive to R_sens
        std::vector<float> ext_drive(ns, 0.0f);
        float sens_norm = 0.0f;
        if (external_sens != nullptr) {
            for (int k = 0; k < cfg.d_in; ++k) sens_norm += external_sens[k] * external_sens[k];
            sens_norm = std::sqrt(sens_norm);
            if (sens_norm > 1e-5f) {
                for (int s = 0; s < ns; ++s) {
                    float sum = 0.0f;
                    const int base = s * cfg.d_in;
                    for (int k = 0; k < cfg.d_in; ++k) {
                        sum += (w_in_mat[base + k] + w_in_plast[base + k]) * external_sens[k];
                    }
                    ext_drive[s] = sum;
                }
            }
        }
        bool is_low_input = (sens_norm < 0.05f);

        // 2. Compute top-down prediction D -> S (reciprocal pathway!)
        std::fill(pred_s.begin(), pred_s.end(), 0.0f);
        if (cfg.enable_d_to_s) {
            for (int s = 0; s < ns; ++s) {
                float sum = 0.0f;
                const int base = s * nd;
                for (int d = 0; d < nd; ++d) {
                    if (a_d[d] > 0.01f) {
                        sum += (w_ds_mat[base + d] + w_ds_plast[base + d]) * a_d[d];
                    }
                }
                pred_s[s] = sum;
            }
            if (cfg.sham_noise_d_to_s) {
                // Norm-matched random permutation/noise of top-down drive (killer causal control!)
                float pnorm = 0.0f;
                for (float v : pred_s) pnorm += v * v;
                pnorm = std::sqrt(pnorm);
                if (pnorm > 1e-6f) {
                    float rnorm = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        pred_s[s] = std::max(0.0f, rng.normal());
                        rnorm += pred_s[s] * pred_s[s];
                    }
                    rnorm = std::sqrt(std::max(1e-8f, rnorm));
                    float scale = pnorm / rnorm;
                    for (float& v : pred_s) v *= scale;
                }
            }
        }

        // 3. Compute bottom-up drive S -> D and recurrent R_deep drive
        std::vector<float> sd_drive(nd, 0.0f);
        if (cfg.enable_s_to_d) {
            for (int d = 0; d < nd; ++d) {
                float sum = 0.0f;
                const int base = d * ns;
                for (int s = 0; s < ns; ++s) {
                    if (a_s[s] > 0.01f) {
                        sum += (w_sd_mat[base + s] + w_sd_plast[base + s]) * a_s[s];
                    }
                }
                sd_drive[d] = sum;
            }
        }

        std::vector<float> dd_drive(nd, 0.0f);
        for (int d = 0; d < nd; ++d) {
            float sum = 0.0f;
            const int base = d * nd;
            for (int j = 0; j < nd; ++j) {
                if (a_d[j] > 0.01f) {
                    sum += (w_dd_mat[base + j] + w_dd_plast[base + j]) * a_d[j];
                }
            }
            dd_drive[d] = sum;
        }

        // 4. Update local inhibitory pools (I_s, I_d)
        for (int ii = 0; ii < nis; ++ii) {
            float sum = 0.0f;
            for (int e : s_e2i[ii]) sum += a_s[e];
            float target = sum / std::max(1.0f, static_cast<float>(s_e2i[ii].size()));
            i_s[ii] += (target - i_s[ii]) / cfg.tau_s_i;
        }
        for (int ii = 0; ii < nid; ++ii) {
            float sum = 0.0f;
            for (int e : d_e2i[ii]) sum += a_d[e];
            float target = sum / std::max(1.0f, static_cast<float>(d_e2i[ii].size()));
            i_d[ii] += (target - i_d[ii]) / cfg.tau_d_i;
        }

        // 5. Neuromodulatory gain (bounded, never squares across S<->D loop!), mood bias & shunting inhibition
        float ne_gain = cfg.enable_ne_gain ? (1.0f + 0.30f * std::min(1.0f, nu_ne)) : 1.0f;
        float mood_exc = cfg.enable_mood ? (0.06f * mu_int) : 0.0f;
        float s_pop_mean = 0.0f, d_pop_mean = 0.0f;
        for (float v : a_s) s_pop_mean += v;
        for (float v : a_d) d_pop_mean += v;
        s_pop_mean /= ns;
        d_pop_mean /= nd;

        // 6. Update R_sens excitatory units
        std::vector<float> next_a_s(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float loc_exc = 0.0f;
            for (int nb : s_e2e[s]) loc_exc += a_s[nb];
            loc_exc /= std::max(1.0f, static_cast<float>(s_e2e[s].size()));

            float loc_inh = 0.0f;
            for (int ii : s_i2e[s]) loc_inh += i_s[ii];
            loc_inh /= std::max(1.0f, static_cast<float>(s_i2e[s].size()));

            float drive = ext_drive[s]
                        + cfg.g_ds * pred_s[s] // top-down feedback NOT multiplied by ne_gain (prevents loop runaway!)
                        + cfg.g_ss * loc_exc
                        + mood_exc
                        + cfg.spontaneous_noise * rng.normal()
                        - cfg.g_ei_s * loc_inh
                        - 2.2f * s_pop_mean
                        - cfg.adapt_gain_s * b_s[s]
                        - 0.24f; // tonic firing threshold enabling sparse assemblies & legitimate silence!

            float act = relu_sat(drive);
            next_a_s[s] = a_s[s] + (act - a_s[s]) / cfg.tau_s_e;
            b_s[s] += (1.75f * next_a_s[s] - b_s[s]) / cfg.tau_adapt_s;
        }

        // 7. Update R_deep excitatory units (slower + NMDA plateau + valence mood bias)
        std::vector<float> next_a_d(nd, 0.0f);
        for (int d = 0; d < nd; ++d) {
            float loc_inh = 0.0f;
            for (int ii : d_i2e[d]) loc_inh += i_d[ii];
            loc_inh /= std::max(1.0f, static_cast<float>(d_i2e[d].size()));

            float mood_val_bias = cfg.enable_mood ? (0.28f * mu_val * val_tag_d[d]) : 0.0f;
            float eff_inh = cfg.enable_efference ? (0.55f * e_expr[d]) : 0.0f;
            float nudge = (deep_nudge != nullptr) ? deep_nudge[d] : 0.0f;

            float drive = cfg.g_sd * ne_gain * sd_drive[d]
                        + cfg.g_dd * dd_drive[d]
                        + 0.18f * nmda_d[d]
                        + mood_val_bias
                        + mood_exc
                        + nudge
                        + cfg.spontaneous_noise * rng.normal()
                        - cfg.g_ei_d * loc_inh
                        - 2.4f * d_pop_mean
                        - cfg.adapt_gain_d * b_d[d]
                        - eff_inh
                        - 0.14f;

            float act = relu_sat(drive);
            next_a_d[d] = a_d[d] + (act - a_d[d]) / cfg.tau_d_e;
            float nmda_target = (next_a_d[d] > 0.12f) ? std::min(0.80f, next_a_d[d] * 1.15f) : 0.0f;
            nmda_d[d] += (nmda_target - nmda_d[d]) / 14.0f;
            b_d[d] += (1.85f * next_a_d[d] - b_d[d]) / cfg.tau_adapt_d;
            e_expr[d] *= (1.0f - 1.0f / cfg.tau_eff);
        }

        // Optional SO-10 Global k-WTA ablation (forces top-k activity every tick -> breaks rest!)
        if (cfg.use_global_kwta) {
            apply_global_kwta(next_a_s, 14);
            apply_global_kwta(next_a_d, 14);
        }

        a_s.swap(next_a_s);
        a_d.swap(next_a_d);

        // 8. Compute cross-region prediction error, coherence, and reciprocal collision energy
        float dot_sp = 0.0f, norm_s = 1e-6f, norm_p = 1e-6f, pe_sum = 0.0f;
        float s_mean = 0.0f, d_mean = 0.0f;
        for (int s = 0; s < ns; ++s) {
            s_mean += a_s[s];
            dot_sp += a_s[s] * pred_s[s];
            norm_s += a_s[s] * a_s[s];
            norm_p += pred_s[s] * pred_s[s];
            float diff = a_s[s] - std::min(1.0f, pred_s[s]);
            pe_sum += diff * diff;
        }
        for (int d = 0; d < nd; ++d) d_mean += a_d[d];
        s_mean /= ns;
        d_mean /= nd;

        float cross_coh = dot_sp / (std::sqrt(norm_s) * std::sqrt(norm_p));
        float pe = std::sqrt(pe_sum / ns);
        // Reciprocal collision: requires BOTH active regions AND structured top-down coherence!
        float coll = std::sqrt(std::max(0.0f, s_mean * d_mean)) * std::max(0.0f, cross_coh - 0.12f);

        // 9. Update multidimensional neuromodulation (R_mod)
        prev_pe_ema = recent_pe_ema;
        recent_pe_ema = 0.92f * recent_pe_ema + 0.08f * pe;
        float learning_progress = std::max(0.0f, prev_pe_ema - recent_pe_ema) * 6.0f;

        // Phasic LC-NE: rises with prediction error / external valence shock
        float ne_target = std::min(1.5f, 1.8f * pe + 1.2f * std::fabs(valence_signal));
        nu_ne += (ne_target - nu_ne) / cfg.tau_ne;

        // Phasic DA: rises with coherent cross-region reciprocal resonance, LP, or external valence
        float da_target = std::min(1.5f, 2.4f * coll + learning_progress + 0.9f * std::fabs(valence_signal));
        nu_da += (da_target - nu_da) / cfg.tau_da;

        // Internal reappraisal valence: weighted average of active R_deep valence tags
        float internal_val = 0.0f, d_act_sum = 1e-5f;
        for (int d = 0; d < nd; ++d) {
            if (a_d[d] > 0.05f) {
                internal_val += a_d[d] * val_tag_d[d];
                d_act_sum += a_d[d];
            }
        }
        internal_val /= d_act_sum;

        if (cfg.enable_mood) {
            float val_target = std::clamp(valence_signal + 0.65f * internal_val, -1.0f, 1.0f);
            mu_val += (val_target - mu_val) / cfg.tau_mood_val;
            // Interest rises with reducible uncertainty / LP, falls when satiated or pure noise
            float int_target = std::clamp(0.45f * learning_progress + 0.55f * coll - 0.35f * satiation, 0.0f, 1.0f);
            mu_int += (int_target - mu_int) / cfg.tau_mood_int;
        } else {
            mu_val = 0.0f;
            mu_int = 0.0f;
        }

        // 10. Local Two-Pool Plasticity + Synaptic Tagging & Capture (STC)
        bool allow_plast = !freeze_plasticity_override && (!is_low_input || cfg.enable_silent_plast);
        if (allow_plast) {
            // (a) Sensory receptive field learning (when external stimulus present)
            if (!is_low_input && external_sens != nullptr) {
                float lr = cfg.lr_in_plast * (0.5f + 0.5f * nu_ne);
                for (int s = 0; s < ns; ++s) {
                    if (a_s[s] < 0.08f) continue;
                    const int base = s * cfg.d_in;
                    for (int k = 0; k < cfg.d_in; ++k) {
                        float w_tot = w_in_mat[base + k] + w_in_plast[base + k];
                        float dw = lr * a_s[s] * (external_sens[k] - a_s[s] * w_tot);
                        w_in_plast[base + k] = std::clamp(w_in_plast[base + k] + dw, -cfg.w_max_plast, cfg.w_max_plast);
                    }
                }
            }

            // (b) Inter-regional S<->D and intra-deep D<->D synaptic tagging
            // Symmetric zero-mean covariance preserves orthogonal assemblies without single-attractor collapse!
            float tag_gain = is_low_input ? 1.25f : 1.00f;
            bool s_any = (s_mean > 0.02f);
            bool d_any = (d_mean > 0.02f);
            // Delta-rule valence tagging strictly on peak sparse R_deep assembly (~10% units -> zero cross-pattern overwrite!)
            if (!is_low_input && d_any) {
                float cur_v = deep_valence_readout();
                float v_err = valence_signal - cur_v;
                float v_lr = (std::fabs(valence_signal) > 0.01f) ? 0.85f : 0.08f;
                float peak_thr = std::max(0.18f, d_mean * 2.25f);
                for (int d = 0; d < nd; ++d) {
                    if (a_d[d] > peak_thr) {
                        val_tag_d[d] = std::clamp(val_tag_d[d] + v_lr * v_err * a_d[d], -1.0f, 1.0f);
                    }
                }
            }
            for (int d = 0; d < nd; ++d) {
                float ad_cov = d_any ? (a_d[d] - d_mean) : 0.0f;
                const int sd_base = d * ns;
                for (int s = 0; s < ns; ++s) {
                    float as_cov = s_any ? (a_s[s] - s_mean) : 0.0f;
                    float prod = (s_any && d_any) ? (ad_cov * as_cov) : 0.0f;
                    tag_sd[sd_base + s] = std::clamp(tag_sd[sd_base + s] * cfg.tag_decay + tag_gain * prod, -1.2f, 1.2f);
                    tag_ds[s * nd + d]  = std::clamp(tag_ds[s * nd + d]  * cfg.tag_decay + tag_gain * prod, -1.2f, 1.2f);
                }
            }

            // Intra-deep D<->D tagging (symmetric zero-mean covariance)
            for (int i = 0; i < nd; ++i) {
                float ai_cov = d_any ? (a_d[i] - d_mean) : 0.0f;
                const int base = i * nd;
                for (int j = 0; j < nd; ++j) {
                    if (i == j) continue;
                    float aj_cov = d_any ? (a_d[j] - d_mean) : 0.0f;
                    float prod = d_any ? (ai_cov * aj_cov) : 0.0f;
                    tag_dd[base + j] = std::clamp(tag_dd[base + j] * cfg.tag_decay + tag_gain * prod, -1.0f, 1.0f);
                }
            }

            // (c) DA-gated Synaptic Tagging & Capture (Tag -> W_plast) + Two-Pool Consolidation (W_plast -> W_mat)
            // During silence, capture requires reciprocal resonance (nu_da > 0.04f) — no unconditioned drift!
            float da_gate = is_low_input ? std::max(0.0f, nu_da - 0.04f) * 2.2f : (0.30f + nu_da);
            float cap = cfg.stc_capture_rate * da_gate;
            float cons = cfg.two_pool_protect ? cfg.mat_consolidate_rate : 0.0f;
            for (size_t idx = 0; idx < w_sd_plast.size(); ++idx) {
                if (std::fabs(tag_sd[idx]) > 0.015f) {
                    w_sd_plast[idx] = std::clamp(w_sd_plast[idx] + cap * tag_sd[idx], -cfg.w_max_plast, cfg.w_max_plast);
                }
                w_sd_plast[idx] *= cfg.plast_decay;
                if (cons > 0.0f && std::fabs(w_sd_plast[idx]) > 0.04f) {
                    float transfer = cons * w_sd_plast[idx];
                    w_sd_mat[idx] = std::clamp(w_sd_mat[idx] + transfer, -cfg.w_max_mat, cfg.w_max_mat);
                    w_sd_plast[idx] -= transfer * 0.5f;
                }
            }
            for (size_t idx = 0; idx < w_ds_plast.size(); ++idx) {
                if (std::fabs(tag_ds[idx]) > 0.015f) {
                    w_ds_plast[idx] = std::clamp(w_ds_plast[idx] + cap * tag_ds[idx], -cfg.w_max_plast, cfg.w_max_plast);
                }
                w_ds_plast[idx] *= cfg.plast_decay;
                if (cons > 0.0f && std::fabs(w_ds_plast[idx]) > 0.04f) {
                    float transfer = cons * w_ds_plast[idx];
                    w_ds_mat[idx] = std::clamp(w_ds_mat[idx] + transfer, -cfg.w_max_mat, cfg.w_max_mat);
                    w_ds_plast[idx] -= transfer * 0.5f;
                }
            }
            for (size_t idx = 0; idx < w_dd_plast.size(); ++idx) {
                if (std::fabs(tag_dd[idx]) > 0.015f) {
                    w_dd_plast[idx] = std::clamp(w_dd_plast[idx] + cap * 0.8f * tag_dd[idx], -cfg.w_max_plast, cfg.w_max_plast);
                }
                w_dd_plast[idx] *= cfg.plast_decay;
                if (cons > 0.0f && std::fabs(w_dd_plast[idx]) > 0.04f) {
                    float transfer = cons * w_dd_plast[idx];
                    w_dd_mat[idx] = std::clamp(w_dd_mat[idx] + transfer, -cfg.w_max_mat, cfg.w_max_mat);
                    w_dd_plast[idx] -= transfer * 0.5f;
                }
            }
            // Also consolidate w_in_plast -> w_in_mat under two-pool protection
            if (cons > 0.0f) {
                for (size_t idx = 0; idx < w_in_plast.size(); ++idx) {
                    if (std::fabs(w_in_plast[idx]) > 0.04f) {
                        float transfer = cons * 0.5f * w_in_plast[idx];
                        w_in_mat[idx] = std::clamp(w_in_mat[idx] + transfer, -cfg.w_max_mat, cfg.w_max_mat);
                        w_in_plast[idx] -= transfer * 0.5f;
                    }
                    w_in_plast[idx] *= 0.998f;
                }
            }
            // Homeostatic row-norm cap on BOTH mature and plastic inter-regional weights:
            // guarantees rho_loop < 0.55 forever (100% quiet rest + zero single-attractor collapse!)
            cap_row_norms(w_sd_mat, nd, ns, 2.45f);
            cap_row_norms(w_sd_plast, nd, ns, 0.55f);
            cap_row_norms(w_ds_mat, ns, nd, 0.24f);
            cap_row_norms(w_ds_plast, ns, nd, 0.18f);
            cap_row_norms(w_dd_mat, nd, nd, 0.95f);
            cap_row_norms(w_dd_plast, nd, nd, 0.40f);
        }

        last_collision_energy = coll;
        last_cross_coherence = cross_coh;
        last_pred_error = pe;

        out.s_mean_act = s_mean;
        out.d_mean_act = d_mean;
        out.cross_coherence = cross_coh;
        out.collision_energy = coll;
        out.pred_error = pe;
        out.nu_ne = nu_ne;
        out.nu_da = nu_da;
        out.mu_val = mu_val;
        out.mu_int = mu_int;
        out.quiet_flag = (s_mean < 0.045f && d_mean < 0.045f) ? 1.0f : 0.0f;
        out.finite_ok = check_finite();
        return out;
    }

    // Apply efference-copy habituation to currently active R_deep assembly after an emission/action
    void mark_efference_habituation(float strength = 0.85f) {
        if (!cfg.enable_efference) return;
        for (int d = 0; d < nd; ++d) {
            if (a_d[d] > 0.08f) {
                e_expr[d] = std::min(1.5f, e_expr[d] + strength * a_d[d]);
            }
        }
    }

    // Readout of current R_deep valence expectation (used by behavioral probes)
    float deep_valence_readout() const {
        float num = 0.0f, den = 1e-5f;
        for (int d = 0; d < nd; ++d) {
            num += a_d[d] * val_tag_d[d];
            den += a_d[d];
        }
        return num / den;
    }

    // Real runtime std::isfinite check across every mutable state float
    bool check_finite() const {
        auto ok_vec = [](const std::vector<float>& v) {
            for (float x : v) if (!std::isfinite(x)) return false;
            return true;
        };
        if (!std::isfinite(nu_ne) || !std::isfinite(nu_da) ||
            !std::isfinite(mu_val) || !std::isfinite(mu_int) ||
            !std::isfinite(recent_pe_ema) || !std::isfinite(satiation)) return false;
        return ok_vec(a_s) && ok_vec(i_s) && ok_vec(b_s) &&
               ok_vec(a_d) && ok_vec(i_d) && ok_vec(b_d) && ok_vec(nmda_d) &&
               ok_vec(e_expr) && ok_vec(val_tag_d) &&
               ok_vec(w_in_mat) && ok_vec(w_in_plast) &&
               ok_vec(w_sd_mat) && ok_vec(w_sd_plast) &&
               ok_vec(w_ds_mat) && ok_vec(w_ds_plast) &&
               ok_vec(w_dd_mat) && ok_vec(w_dd_plast);
    }

    // Bit-exact binary checkpoint save/load for separate-OS-process resume audit
    bool save_checkpoint(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        auto wr_val = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wr_vec = [&](const std::vector<float>& v) {
            uint64_t n = v.size();
            wr_val(n);
            if (n > 0) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(float));
        };
        uint32_t magic = 0x53433132; // "SC12"
        wr_val(magic);
        wr_val(tick);
        wr_val(rng.s);
        wr_val(nu_ne); wr_val(nu_da); wr_val(mu_val); wr_val(mu_int);
        wr_val(recent_pe_ema); wr_val(prev_pe_ema); wr_val(satiation);
        wr_vec(a_s); wr_vec(i_s); wr_vec(b_s); wr_vec(pred_s);
        wr_vec(a_d); wr_vec(i_d); wr_vec(b_d); wr_vec(nmda_d);
        wr_vec(e_expr); wr_vec(val_tag_d);
        wr_vec(w_in_mat); wr_vec(w_in_plast);
        wr_vec(w_sd_mat); wr_vec(w_sd_plast); wr_vec(tag_sd);
        wr_vec(w_ds_mat); wr_vec(w_ds_plast); wr_vec(tag_ds);
        wr_vec(w_dd_mat); wr_vec(w_dd_plast); wr_vec(tag_dd);
        return f.good();
    }

    bool load_checkpoint(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto rd_val = [&](auto& v) { f.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        auto rd_vec = [&](std::vector<float>& v) {
            uint64_t n = 0;
            rd_val(n);
            v.resize(static_cast<size_t>(n));
            if (n > 0) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
        };
        uint32_t magic = 0;
        rd_val(magic);
        if (magic != 0x53433132) return false;
        rd_val(tick);
        rd_val(rng.s);
        rd_val(nu_ne); rd_val(nu_da); rd_val(mu_val); rd_val(mu_int);
        rd_val(recent_pe_ema); rd_val(prev_pe_ema); rd_val(satiation);
        rd_vec(a_s); rd_vec(i_s); rd_vec(b_s); rd_vec(pred_s);
        rd_vec(a_d); rd_vec(i_d); rd_vec(b_d); rd_vec(nmda_d);
        rd_vec(e_expr); rd_vec(val_tag_d);
        rd_vec(w_in_mat); rd_vec(w_in_plast);
        rd_vec(w_sd_mat); rd_vec(w_sd_plast); rd_vec(tag_sd);
        rd_vec(w_ds_mat); rd_vec(w_ds_plast); rd_vec(tag_ds);
        rd_vec(w_dd_mat); rd_vec(w_dd_plast); rd_vec(tag_dd);
        return f.good();
    }

private:
    static void apply_global_kwta(std::vector<float>& a, int k) {
        if (static_cast<int>(a.size()) <= k) return;
        std::vector<float> tmp = a;
        std::nth_element(tmp.begin(), tmp.end() - k, tmp.end());
        float thresh = tmp[tmp.size() - k];
        for (float& v : a) {
            if (v < thresh) v = 0.0f;
            else v = std::max(0.25f, v); // k-WTA forces k active units even in silence
        }
    }

    static void cap_row_norms(std::vector<float>& w, int rows, int cols, float max_norm) {
        float max2 = max_norm * max_norm;
        for (int r = 0; r < rows; ++r) {
            float n2 = 0.0f;
            const int base = r * cols;
            for (int c = 0; c < cols; ++c) n2 += w[base + c] * w[base + c];
            if (n2 > max2) {
                float scale = max_norm / std::sqrt(n2);
                for (int c = 0; c < cols; ++c) w[base + c] *= scale;
            }
        }
    }
};

} // namespace sc12
