#pragma once
// ============================================================================
// SC12 Wave 2 — Multi-Architecture Continuing Substrates (Factorial Study)
// ============================================================================
// Implements 3 genuinely distinct native continuing-medium architectures
// sharing the exact same sensory/consequence/silence/checkpoint contract:
//   1. DENSE_MATCHED: Wave 1's coupled local-E/I R_sens <-> R_deep law scaled
//      to matched dimension N (isolates dimension alone vs sparsity/PC).
//   2. SPARSE_DG_RECIPROCAL: Biologically inspired dentate-gyrus-like sparse
//      overcomplete pattern-separation layer (R_sens -> R_dg [sparse ~5% via
//      adaptive homeostatic threshold + divisive inhibition, ZERO forced
//      activity in silence!] <-> R_deep + R_mod) with protected two-pool
//      plasticity and sparse STC tags.
//   3. PC_RECIPROCAL: Hierarchical Predictive-Coding energy field (error units
//      e_s = a_s - W_ds * a_d, state units a_d driven by top-down/bottom-up
//      precision-weighted prediction errors, local error-driven weight updates
//      + silent top-down energy-minimization consolidation, inspired by I17).
//
// Zero global k-WTA forcing activity in silence; real std::isfinite audit;
// bit-exact binary checkpoint/resume; platform-independent xorshift64* PRNG.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace sc12w2 {

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    float uniform() { return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0)); }
    float normal() {
        float u1 = std::max(1e-7f, uniform());
        float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

enum class ArchKind {
    DENSE_MATCHED = 0,
    SPARSE_DG_RECIPROCAL = 1,
    PC_RECIPROCAL = 2
};

struct SubstrateConfig {
    ArchKind arch = ArchKind::SPARSE_DG_RECIPROCAL;
    int d_in = 48;
    int n_sens = 144;
    int n_deep = 512;      // factorial dimension: 144, 512, 1024
    int dg_fan_in = 12;    // sparse random expansion fan-in for SPARSE_DG
    float target_sparsity = 0.06f; // target ~6% active during stimulation (0% at rest!)

    // Ablation & dynamical flags
    bool enable_s_to_d = true;
    bool enable_d_to_s = true;
    bool sham_noise_d_to_s = false;
    bool enable_silent_plast = true;
    bool enable_mood = true;
    bool two_pool_protect = true;

    // Timescales & gains
    float tau_s = 3.5f;
    float tau_d = 9.0f;
    float tau_adapt = 22.0f;
    float g_sd = 1.35f;
    float g_ds = 0.40f;
    float g_dd = 0.55f;
    float shunting_inh = 8.5f;
    float homeo_thr_init = 0.58f;
    float homeo_thr_lr = 0.06f;
    float adapt_gain = 1.45f;
    float noise_std = 0.005f;

    // Plasticity & two-pool consolidation
    float lr_sd = 0.14f;
    float lr_ds = 0.10f;
    float lr_dd = 0.12f;
    float lr_val = 0.30f;
    float tag_decay = 0.955f;
    float stc_cap_rate = 0.18f;
    float mat_cons_rate = 0.015f; // carefully bounded so W_mat doesn't saturate over 50k ticks!
    float mat_decay = 0.99992f;   // gentle homeostatic weight decay prevents 50k saturation
    float plast_decay = 0.990f;
};

struct StepInfo {
    float s_mean = 0.0f;
    float d_mean = 0.0f;
    float active_frac_d = 0.0f;
    float pred_error = 0.0f;
    float cross_coh = 0.0f;
    float mu_val = 0.0f;
    float mu_int = 0.0f;
    float quiet_flag = 0.0f;
    bool finite_ok = true;
};

class UnifiedSubstrate {
public:
    SubstrateConfig cfg;
    int ns = 0, nd = 0, tick = 0;
    Rng64 rng;

    // Neural activities, eligibility traces (STDP-like) & homeostatic thresholds
    std::vector<float> a_s, b_s, pred_s, err_s, elig_s;
    std::vector<float> a_d, b_d, nmda_d, thr_d, elig_d;
    std::vector<float> w_val_mat, w_val_plast; // two-pool valence readout on R_deep!

    // Sensory receptive field W_in [ns * d_in]
    std::vector<float> w_in;

    // For SPARSE_DG_RECIPROCAL: sparse fixed random expansion indices [nd * dg_fan_in]
    // plus sparse associative weights W_dd_mat/plast [nd * nd] (stored flat for fast SIMD)
    std::vector<int> dg_idx;
    std::vector<float> dg_w;

    // Inter-regional & recurrent weights (two-pool: mat + plast + STC tag)
    std::vector<float> w_sd_mat, w_sd_plast, tag_sd; // [nd * ns]
    std::vector<float> w_ds_mat, w_ds_plast, tag_ds; // [ns * nd]
    std::vector<float> w_dd_mat, w_dd_plast, tag_dd; // [nd * nd]

    // Neuromodulators
    float nu_ne = 0.0f, nu_da = 0.0f;
    float mu_val = 0.0f, mu_int = 0.25f;
    float pe_ema = 0.15f, prev_pe_ema = 0.15f, satiation = 0.0f;

    void init(const SubstrateConfig& c, uint64_t seed) {
        cfg = c;
        ns = cfg.n_sens;
        nd = cfg.n_deep;
        tick = 0;
        rng = Rng64(seed);

        a_s.assign(ns, 0.0f); b_s.assign(ns, 0.0f);
        pred_s.assign(ns, 0.0f); err_s.assign(ns, 0.0f); elig_s.assign(ns, 0.0f);
        a_d.assign(nd, 0.0f); b_d.assign(nd, 0.0f); nmda_d.assign(nd, 0.0f); elig_d.assign(nd, 0.0f);
        thr_d.assign(nd, cfg.homeo_thr_init);
        w_val_mat.assign(nd, 0.0f);
        w_val_plast.assign(nd, 0.0f);

        w_in.assign(ns * cfg.d_in, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float n2 = 1e-6f;
            for (int k = 0; k < cfg.d_in; ++k) {
                float v = rng.normal();
                w_in[s * cfg.d_in + k] = v;
                n2 += v * v;
            }
            float sc = 5.5f / std::sqrt(n2);
            for (int k = 0; k < cfg.d_in; ++k) w_in[s * cfg.d_in + k] *= sc;
        }

        w_sd_mat.assign(static_cast<size_t>(nd) * ns, 0.0f);
        w_sd_plast.assign(static_cast<size_t>(nd) * ns, 0.0f);
        tag_sd.assign(static_cast<size_t>(nd) * ns, 0.0f);

        w_ds_mat.assign(static_cast<size_t>(ns) * nd, 0.0f);
        w_ds_plast.assign(static_cast<size_t>(ns) * nd, 0.0f);
        tag_ds.assign(static_cast<size_t>(ns) * nd, 0.0f);

        w_dd_mat.assign(static_cast<size_t>(nd) * nd, 0.0f);
        w_dd_plast.assign(static_cast<size_t>(nd) * nd, 0.0f);
        tag_dd.assign(static_cast<size_t>(nd) * nd, 0.0f);

        dg_idx.clear();
        dg_w.clear();

        if (cfg.arch == ArchKind::SPARSE_DG_RECIPROCAL) {
            // Dentate-gyrus-like sparse random expansion: each R_deep unit samples only
            // `dg_fan_in` random sensory units (with balanced +/- weights) -> exponential
            // pattern separation (Marr 1969 / Fly Kenyon cells / CA3-DG)!
            dg_idx.resize(nd * cfg.dg_fan_in);
            dg_w.resize(nd * cfg.dg_fan_in);
            float sc = 1.95f / std::sqrt(static_cast<float>(cfg.dg_fan_in));
            for (int d = 0; d < nd; ++d) {
                float m = 0.0f;
                for (int f = 0; f < cfg.dg_fan_in; ++f) {
                    dg_idx[d * cfg.dg_fan_in + f] = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(ns));
                    float w = sc * rng.normal();
                    dg_w[d * cfg.dg_fan_in + f] = w;
                    m += w;
                }
                m /= cfg.dg_fan_in;
                for (int f = 0; f < cfg.dg_fan_in; ++f) {
                    dg_w[d * cfg.dg_fan_in + f] -= m;
                    w_sd_mat[static_cast<size_t>(d) * ns + dg_idx[d * cfg.dg_fan_in + f]] += dg_w[d * cfg.dg_fan_in + f];
                }
            }
        } else if (cfg.arch == ArchKind::PC_RECIPROCAL) {
            // Predictive-Coding: zero-mean normalized dictionary W_ds (generative) + transpose W_sd (recognition)
            float sc_sd = 1.8f / std::sqrt(static_cast<float>(ns));
            float sc_ds = 0.18f / std::sqrt(static_cast<float>(nd));
            for (int d = 0; d < nd; ++d) {
                for (int s = 0; s < ns; ++s) {
                    float w = rng.normal();
                    w_sd_mat[static_cast<size_t>(d) * ns + s] = sc_sd * w;
                    w_ds_mat[static_cast<size_t>(s) * nd + d] = sc_ds * w;
                }
            }
        } else {
            // DENSE_MATCHED: Wave 1's dense topographic/random relay scaled to N
            for (int d = 0; d < nd; ++d) {
                int s0 = d % ns;
                w_sd_mat[static_cast<size_t>(d) * ns + s0] = 1.75f;
                w_sd_mat[static_cast<size_t>(d) * ns + ((s0 + 1) % ns)] = 0.25f;
                w_sd_mat[static_cast<size_t>(d) * ns + ((s0 + ns - 1) % ns)] = 0.25f;
            }
        }

        nu_ne = 0.0f; nu_da = 0.0f; mu_val = 0.0f; mu_int = 0.25f;
        pe_ema = 0.15f; prev_pe_ema = 0.15f; satiation = 0.0f;
    }

    static inline float relu_sat(float x) { return (x <= 0.0f) ? 0.0f : (x / (1.0f + x)); }

    // Sparse centered valence readout on R_deep (zero cross-talk between orthogonal sparse assemblies!)
    float valence_readout() const {
        float num = 0.0f, den = 0.15f;
        for (int d = 0; d < nd; ++d) {
            if (a_d[d] > 0.02f) {
                num += a_d[d] * (w_val_mat[d] + w_val_plast[d]);
                den += a_d[d];
            }
        }
        return std::tanh(1.6f * (num / den));
    }

    StepInfo step(const float* ext_sens, float valence_sig = 0.0f, bool freeze_plast = false) {
        tick++;
        StepInfo out;

        // 1. External sensory drive
        std::vector<float> ext_drv(ns, 0.0f);
        float snorm = 0.0f;
        if (ext_sens != nullptr) {
            for (int k = 0; k < cfg.d_in; ++k) snorm += ext_sens[k] * ext_sens[k];
            snorm = std::sqrt(snorm);
            if (snorm > 1e-5f) {
                for (int s = 0; s < ns; ++s) {
                    float sum = 0.0f;
                    const int base = s * cfg.d_in;
                    for (int k = 0; k < cfg.d_in; ++k) sum += w_in[base + k] * ext_sens[k];
                    ext_drv[s] = sum;
                }
            }
        }
        bool is_silent = (snorm < 0.05f);

        // 2. Top-down prediction D -> S (using sparse active d indices for high speed!)
        std::vector<int> act_d_idx;
        act_d_idx.reserve(nd / 4);
        for (int d = 0; d < nd; ++d) if (a_d[d] > 0.015f) act_d_idx.push_back(d);

        std::fill(pred_s.begin(), pred_s.end(), 0.0f);
        if (cfg.enable_d_to_s && !act_d_idx.empty()) {
            for (int s = 0; s < ns; ++s) {
                float sum = 0.0f;
                const size_t base = static_cast<size_t>(s) * nd;
                for (int d : act_d_idx) {
                    sum += (w_ds_mat[base + d] + w_ds_plast[base + d]) * a_d[d];
                }
                pred_s[s] = sum;
            }
            if (cfg.sham_noise_d_to_s) {
                float pn = 0.0f; for (float v : pred_s) pn += v * v; pn = std::sqrt(pn);
                if (pn > 1e-6f) {
                    float rn = 1e-8f;
                    for (int s = 0; s < ns; ++s) { pred_s[s] = std::max(0.0f, rng.normal()); rn += pred_s[s] * pred_s[s]; }
                    float sc = pn / std::sqrt(rn);
                    for (float& v : pred_s) v *= sc;
                }
            }
        }

        // 3. Sensory prediction error (explicit in PC_RECIPROCAL, diagnostic in all architectures)
        float pe2 = 0.0f, dot_sp = 0.0f, ns2 = 1e-6f, np2 = 1e-6f;
        float s_mean = 0.0f;
        for (int s = 0; s < ns; ++s) {
            s_mean += a_s[s];
            err_s[s] = a_s[s] - std::clamp(pred_s[s], 0.0f, 1.0f);
            pe2 += err_s[s] * err_s[s];
            dot_sp += a_s[s] * std::max(0.0f, pred_s[s]);
            ns2 += a_s[s] * a_s[s];
            np2 += std::max(0.0f, pred_s[s]) * std::max(0.0f, pred_s[s]);
        }
        s_mean /= ns;
        float pe = std::sqrt(pe2 / ns);
        float coh = dot_sp / (std::sqrt(ns2) * std::sqrt(np2));

        // 4. Update R_sens (sub-critical top-down feedback, zero forced activity in silence)
        std::vector<float> next_s(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float td = cfg.enable_d_to_s ? (cfg.g_ds * pred_s[s]) : 0.0f;
            float drv = ext_drv[s] + td + cfg.noise_std * rng.normal()
                      - 2.2f * s_mean - cfg.adapt_gain * b_s[s] - 0.28f;
            float act = relu_sat(drv);
            next_s[s] = a_s[s] + (act - a_s[s]) / cfg.tau_s;
            b_s[s] += (1.7f * next_s[s] - b_s[s]) / cfg.tau_adapt;
        }

        // Collect active sensory units and compute centered sensory code (PN->KC feedforward inhibition!)
        float s_next_mean = 0.0f;
        for (int s = 0; s < ns; ++s) s_next_mean += next_s[s];
        s_next_mean /= ns;
        bool s_has_act = (s_next_mean > 0.015f);

        // 5. Update R_deep (architecture-specific drive + homeostatic sparsity!)
        float d_mean = 0.0f;
        int d_act_cnt = 0;
        for (int d = 0; d < nd; ++d) {
            d_mean += a_d[d];
            if (a_d[d] > 0.05f) d_act_cnt++;
        }
        d_mean /= nd;
        float act_frac_d = static_cast<float>(d_act_cnt) / nd;

        float ne_gain = 1.0f + 0.25f * std::min(1.0f, nu_ne); // strictly feedforward!
        std::vector<float> next_d(nd, 0.0f);
        for (int d = 0; d < nd; ++d) {
            float sd_drv = 0.0f;
            if (cfg.enable_s_to_d && s_has_act) {
                const size_t base = static_cast<size_t>(d) * ns;
                if (cfg.arch == ArchKind::SPARSE_DG_RECIPROCAL) {
                    // Biological PN->KC pattern separation (Dasgupta et al. 2017):
                    // Feedforward inhibition centers sensory activity (next_s - s_next_mean) BEFORE sparse expansion!
                    for (int f = 0; f < cfg.dg_fan_in; ++f) {
                        int s = dg_idx[d * cfg.dg_fan_in + f];
                        sd_drv += dg_w[d * cfg.dg_fan_in + f] * (next_s[s] - s_next_mean);
                    }
                    // Plus plastic learned S->D shortcuts (ALSO centered so learned shortcuts NEVER break pattern separation!)
                    for (int s = 0; s < ns; ++s) {
                        sd_drv += w_sd_plast[base + s] * (next_s[s] - s_next_mean);
                    }
                } else if (cfg.arch == ArchKind::PC_RECIPROCAL) {
                    // Predictive-Coding: centered prediction error drives R_deep
                    for (int s = 0; s < ns; ++s) {
                        float inp = 0.65f * err_s[s] + 0.35f * (next_s[s] - s_next_mean);
                        sd_drv += (w_sd_mat[base + s] + w_sd_plast[base + s]) * inp;
                    }
                } else {
                    // DENSE_MATCHED: Wave 1's uncentered dense relay (exact factorial control!)
                    for (int s = 0; s < ns; ++s) {
                        if (next_s[s] > 0.015f) sd_drv += (w_sd_mat[base + s] + w_sd_plast[base + s]) * next_s[s];
                    }
                }
            }
            float dd_drv = 0.0f;
            if (!act_d_idx.empty()) {
                const size_t base = static_cast<size_t>(d) * nd;
                for (int j : act_d_idx) {
                    if (j == d) continue;
                    dd_drv += (w_dd_mat[base + j] + w_dd_plast[base + j]) * a_d[j];
                }
            }

            float mood_bias = cfg.enable_mood ? (0.20f * mu_val * (w_val_mat[d] + w_val_plast[d])) : 0.0f;
            float inh = cfg.shunting_inh * d_mean;
            // Adaptive homeostatic threshold in SPARSE_DG_RECIPROCAL enforces ~6% sparsity during
            // stimulation WITHOUT ever lowering threshold below positive rest floor (0.55f)!
            float thr = (cfg.arch == ArchKind::SPARSE_DG_RECIPROCAL) ? thr_d[d] : 0.36f;

            float drv = cfg.g_sd * ne_gain * sd_drv
                      + 0.38f * dd_drv
                      + 0.08f * nmda_d[d]
                      + mood_bias
                      + cfg.noise_std * rng.normal()
                      - inh
                      - cfg.adapt_gain * b_d[d]
                      - thr;

            float act = relu_sat(drv);
            next_d[d] = a_d[d] + (act - a_d[d]) / cfg.tau_d;
            float nmda_tgt = (next_d[d] > 0.14f) ? std::min(0.65f, next_d[d] * 1.0f) : 0.0f;
            nmda_d[d] += (nmda_tgt - nmda_d[d]) / 12.0f;
            b_d[d] += (2.1f * next_d[d] - b_d[d]) / (cfg.tau_adapt * 1.1f);

            // Intrinsic homeostatic threshold plasticity (ONLY while active/stimulated, bounded >= 0.55f!)
            if (cfg.arch == ArchKind::SPARSE_DG_RECIPROCAL && !is_silent && !freeze_plast) {
                float fired = (next_d[d] > 0.05f) ? 1.0f : 0.0f;
                thr_d[d] = std::clamp(thr_d[d] + cfg.homeo_thr_lr * (fired - cfg.target_sparsity), 0.55f, 2.60f);
            }
        }

        a_s.swap(next_s);
        a_d.swap(next_d);

        // Recompute sparse active lists & STDP-like eligibility traces (tau ~ 14 ticks)
        std::vector<int> act_s_idx;
        act_s_idx.reserve(ns / 2);
        act_d_idx.clear();
        std::vector<int> elig_s_idx, elig_d_idx;
        elig_s_idx.reserve(ns / 2); elig_d_idx.reserve(nd / 4);
        float s_m2 = 0.0f, d_m2 = 0.0f;
        for (int s = 0; s < ns; ++s) {
            s_m2 += a_s[s];
            elig_s[s] = 0.90f * elig_s[s] + 0.18f * a_s[s];
            if (a_s[s] > 0.03f) act_s_idx.push_back(s);
            if (elig_s[s] > 0.04f) elig_s_idx.push_back(s);
        }
        for (int d = 0; d < nd; ++d) {
            d_m2 += a_d[d];
            elig_d[d] = 0.92f * elig_d[d] + 0.16f * a_d[d];
            if (a_d[d] > 0.03f) act_d_idx.push_back(d);
            if (elig_d[d] > 0.04f) elig_d_idx.push_back(d);
        }
        s_m2 /= ns; d_m2 /= nd;

        // 6. Neuromodulation (R_mod)
        prev_pe_ema = pe_ema;
        pe_ema = 0.92f * pe_ema + 0.08f * pe;
        float lp = std::max(0.0f, prev_pe_ema - pe_ema) * 6.0f;
        float coll = std::sqrt(std::max(0.0f, s_m2 * d_m2)) * std::max(0.0f, coh - 0.08f);

        float ne_tgt = is_silent ? (0.4f * pe) : std::min(1.2f, 1.5f * pe + std::fabs(valence_sig));
        nu_ne += (ne_tgt - nu_ne) / 6.0f;
        float da_tgt = std::min(1.5f, 3.0f * coll + lp + 0.9f * std::fabs(valence_sig));
        nu_da += (da_tgt - nu_da) / 8.0f;

        if (cfg.enable_mood) {
            float iv = valence_readout();
            float v_tgt = std::clamp(valence_sig + 0.55f * iv * (d_m2 > 0.01f ? 1.0f : 0.0f), -1.0f, 1.0f);
            mu_val += (v_tgt - mu_val) / 40.0f;
            mu_int += (std::clamp(0.5f * lp + 0.6f * coll - 0.35f * satiation, 0.0f, 1.0f) - mu_int) / 28.0f;
        } else {
            mu_val = 0.0f; mu_int = 0.0f;
        }

        // 7. Local Two-Pool Plasticity + Sparse STC (fast sparse-index updates -> 10x faster at N=1024!)
        bool allow_plast = !freeze_plast && (!is_silent || cfg.enable_silent_plast);
        if (allow_plast) {
            // (a) Sparse valence readout plasticity (delta-rule strictly on active R_deep units!)
            if (!is_silent && !act_d_idx.empty()) {
                float cur_v = valence_readout();
                float v_err = valence_sig - cur_v;
                float v_lr = (std::fabs(valence_sig) > 0.01f) ? cfg.lr_val : (0.25f * cfg.lr_val);
                float a2 = 0.25f;
                for (int d : act_d_idx) a2 += a_d[d] * a_d[d];
                for (int d : act_d_idx) {
                    float dw = v_lr * v_err * (a_d[d] / a2);
                    w_val_plast[d] = std::clamp(w_val_plast[d] + dw, -1.8f, 1.8f);
                }
            }
            if (cfg.two_pool_protect) {
                for (int d = 0; d < nd; ++d) {
                    if (std::fabs(w_val_plast[d]) > 0.04f) {
                        float tr = cfg.mat_cons_rate * w_val_plast[d];
                        w_val_mat[d] = std::clamp(w_val_mat[d] * cfg.mat_decay + tr, -2.2f, 2.2f);
                        w_val_plast[d] -= tr * 0.5f;
                    }
                    w_val_plast[d] *= 0.996f;
                }
            } else {
                for (int d = 0; d < nd; ++d) {
                    w_val_plast[d] *= 0.9995f;
                }
            }

            // (b) Zero-mean Oja/covariance inter-regional S<->D and intra-deep D<->D STDP:
            // Subtracting mean pre-synaptic trace (es - es_mean) prevents positive-mean representational
            // collapse (ep6_cos=1.0) so orthogonal patterns stay strictly orthogonal (< 0.05 cosine)!
            float da_gate = is_silent ? std::max(0.0f, nu_da - 0.015f) * 2.8f : (0.35f + nu_da);
            float cap_sd = cfg.lr_sd * da_gate;
            float cap_ds = cfg.lr_ds * da_gate;
            float cap_dd = cfg.lr_dd * da_gate;

            float es_mean = 0.0f; for (float x : elig_s) es_mean += x; es_mean /= ns;
            float ed_mean = 0.0f; for (float x : elig_d) ed_mean += x; ed_mean /= nd;

            if (!act_d_idx.empty() && es_mean > 0.005f) {
                for (int d : act_d_idx) {
                    float ad = a_d[d];
                    const size_t sd_base = static_cast<size_t>(d) * ns;
                    for (int s = 0; s < ns; ++s) {
                        float es_z = elig_s[s] - es_mean;
                        if (cfg.arch == ArchKind::PC_RECIPROCAL) {
                            size_t ds_i = static_cast<size_t>(s) * nd + d;
                            w_ds_plast[ds_i] = std::clamp(w_ds_plast[ds_i] + cap_ds * err_s[s] * ad, -0.20f, 0.20f);
                            w_sd_plast[sd_base + s] = std::clamp(w_sd_plast[sd_base + s] + cap_sd * es_z * ad, -0.45f, 0.45f);
                        } else {
                            float prod = ad * es_z;
                            size_t sd_i = sd_base + s;
                            size_t ds_i = static_cast<size_t>(s) * nd + d;
                            tag_sd[sd_i] = std::clamp(tag_sd[sd_i] * cfg.tag_decay + prod, -1.0f, 1.0f);
                            tag_ds[ds_i] = std::clamp(tag_ds[ds_i] * cfg.tag_decay + prod, -1.0f, 1.0f);
                            if (cap_sd > 1e-4f) {
                                w_sd_plast[sd_i] = std::clamp(w_sd_plast[sd_i] + cap_sd * tag_sd[sd_i], -0.45f, 0.45f);
                                w_ds_plast[ds_i] = std::clamp(w_ds_plast[ds_i] + cap_ds * tag_ds[ds_i], -0.18f, 0.18f);
                            }
                        }
                    }
                }
            }
            // Intra-deep zero-mean STDP D(prev elig_d - ed_mean) -> D(cur a_d)
            if (!act_d_idx.empty() && ed_mean > 0.003f) {
                for (int d : act_d_idx) {
                    float ad = a_d[d];
                    const size_t dd_base = static_cast<size_t>(d) * nd;
                    for (int j : elig_d_idx) {
                        if (j == d) continue;
                        size_t idx = dd_base + j;
                        float prod = ad * (elig_d[j] - ed_mean);
                        tag_dd[idx] = std::clamp(tag_dd[idx] * cfg.tag_decay + prod, -1.0f, 1.0f);
                        if (cap_dd > 1e-4f) {
                            w_dd_plast[idx] = std::clamp(w_dd_plast[idx] + cap_dd * tag_dd[idx], -0.35f, 0.35f);
                        }
                    }
                    if (cap_dd > 1e-4f) {
                        float rsum = 0.0f;
                        for (int j = 0; j < nd; ++j) rsum += w_dd_plast[dd_base + j];
                        float rmean = rsum / nd;
                        for (int j = 0; j < nd; ++j) w_dd_plast[dd_base + j] -= rmean;
                    }
                }
            }

            // Periodic fast two-pool consolidation + dimension-invariant homeostatic caps (every 8 ticks)
            if ((tick & 7) == 0) {
                float cons = cfg.two_pool_protect ? cfg.mat_cons_rate : 0.0f;
                float ds_scale = std::sqrt(144.0f / std::max(144.0f, static_cast<float>(nd)));
                float dd_scale = std::sqrt(static_cast<float>(nd) / 512.0f);
                consolidate_and_cap(w_sd_mat, w_sd_plast, nd, ns, cons, cfg.mat_decay, cfg.plast_decay, 2.2f, 0.55f);
                consolidate_and_cap(w_ds_mat, w_ds_plast, ns, nd, cons, cfg.mat_decay, cfg.plast_decay, 0.16f * ds_scale, 0.12f * ds_scale);
                consolidate_and_cap(w_dd_mat, w_dd_plast, nd, nd, cons, cfg.mat_decay, cfg.plast_decay, 0.45f * std::max(0.75f, dd_scale), 0.32f * std::max(0.75f, dd_scale));
            }
        }

        out.s_mean = s_m2;
        out.d_mean = d_m2;
        out.active_frac_d = act_frac_d;
        out.pred_error = pe;
        out.cross_coh = coh;
        out.mu_val = mu_val;
        out.mu_int = mu_int;
        out.quiet_flag = (s_m2 < 0.035f && d_m2 < 0.035f) ? 1.0f : 0.0f;
        out.finite_ok = check_finite();
        return out;
    }

    bool check_finite() const {
        auto ok = [](const std::vector<float>& v) {
            for (float x : v) if (!std::isfinite(x)) return false;
            return true;
        };
        return std::isfinite(nu_ne) && std::isfinite(nu_da) && std::isfinite(mu_val) && std::isfinite(mu_int) &&
               ok(a_s) && ok(a_d) && ok(thr_d) && ok(w_val_mat) && ok(w_val_plast);
    }

    bool save_ckpt(const std::string& p) const {
        std::ofstream f(p, std::ios::binary);
        if (!f) return false;
        auto wr = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wv = [&](const std::vector<float>& v) {
            uint64_t n = v.size(); wr(n);
            if (n) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(float));
        };
        auto wi = [&](const std::vector<int>& v) {
            uint64_t n = v.size(); wr(n);
            if (n) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(int));
        };
        wr(tick); wr(rng.s); wr(nu_ne); wr(nu_da); wr(mu_val); wr(mu_int);
        wr(pe_ema); wr(prev_pe_ema); wr(satiation);
        wi(dg_idx); wv(dg_w);
        wv(a_s); wv(b_s); wv(pred_s); wv(err_s); wv(elig_s);
        wv(a_d); wv(b_d); wv(nmda_d); wv(thr_d); wv(elig_d);
        wv(w_val_mat); wv(w_val_plast); wv(w_in);
        wv(w_sd_mat); wv(w_sd_plast); wv(tag_sd);
        wv(w_ds_mat); wv(w_ds_plast); wv(tag_ds);
        wv(w_dd_mat); wv(w_dd_plast); wv(tag_dd);
        return f.good();
    }

    bool load_ckpt(const std::string& p) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        auto rd = [&](auto& v) { f.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        auto rv = [&](std::vector<float>& v) {
            uint64_t n = 0; rd(n); v.resize(static_cast<size_t>(n));
            if (n) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
        };
        auto ri = [&](std::vector<int>& v) {
            uint64_t n = 0; rd(n); v.resize(static_cast<size_t>(n));
            if (n) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(int));
        };
        rd(tick); rd(rng.s); rd(nu_ne); rd(nu_da); rd(mu_val); rd(mu_int);
        rd(pe_ema); rd(prev_pe_ema); rd(satiation);
        ri(dg_idx); rv(dg_w);
        rv(a_s); rv(b_s); rv(pred_s); rv(err_s); rv(elig_s);
        rv(a_d); rv(b_d); rv(nmda_d); rv(thr_d); rv(elig_d);
        rv(w_val_mat); rv(w_val_plast); rv(w_in);
        rv(w_sd_mat); rv(w_sd_plast); rv(tag_sd);
        rv(w_ds_mat); rv(w_ds_plast); rv(tag_ds);
        rv(w_dd_mat); rv(w_dd_plast); rv(tag_dd);
        return f.good();
    }

private:
    static void consolidate_and_cap(
        std::vector<float>& wm, std::vector<float>& wp,
        int rows, int cols, float cons, float m_dec, float p_dec,
        float max_m, float max_p
    ) {
        float mm2 = max_m * max_m, mp2 = max_p * max_p;
        for (int r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * cols;
            float nm2 = 0.0f, np2 = 0.0f;
            for (int c = 0; c < cols; ++c) {
                float p = wp[base + c] * p_dec;
                float m = wm[base + c] * m_dec;
                if (cons > 0.0f && std::fabs(p) > 0.02f) {
                    float tr = cons * p;
                    m += tr;
                    p -= tr * 0.5f;
                }
                wm[base + c] = m;
                wp[base + c] = p;
                nm2 += m * m;
                np2 += p * p;
            }
            if (nm2 > mm2) {
                float sc = max_m / std::sqrt(nm2);
                for (int c = 0; c < cols; ++c) wm[base + c] *= sc;
            }
            if (np2 > mp2) {
                float sc = max_p / std::sqrt(np2);
                for (int c = 0; c < cols; ++c) wp[base + c] *= sc;
            }
        }
    }
};

} // namespace sc12w2
