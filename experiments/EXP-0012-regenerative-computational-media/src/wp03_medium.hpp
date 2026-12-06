#pragma once

#include "wp02_org.hpp"

#include <cmath>
#include <algorithm>
#include <numeric>

namespace exp0012 {

// ============================================================================
// EXP-0012 WP03 — Autonomous Computational Medium Refinement
// Preserves exact WP02 C1 (recovered Wave A 5-parameter law) as immutable v0
// baseline, and adds modular, individually toggleable local computational laws:
//   1. Local background homeostasis (activity-dependent fatigue/resource v[i],
//      local neighbor amplitude inhibition, phase-frustrated coupling)
//   2. Local recipient recovery/anti-latching (slow fatigue/resource q[i])
//   3. Reciprocal modulation as receptivity/threshold/competition redistribution
//   4. Local state-based receptive filtering for bridge/role robustness
// No centralized occupancy controller, no cue-ID rules, no decoder leakage.
// ============================================================================

struct Wp03LawConfig {
    std::string version = "v0_wp02_baseline";

    // Exact recovered Wave A 5-param + fixed 3-param WP02 C1 baseline
    float rec_gain    = 2.52693963f;
    float rec_inh     = 0.732210755f;
    float lat_inh     = 1.24159658f;
    float div_norm    = 1.81398022f;
    float coinc_scale = 0.807009101f;
    float bg_diff     = 0.0500000007f;
    float bg_to_rec   = 0.349999994f;
    float rec_to_bg   = 0.400000006f;

    // --- Mechanism Group A: Local Background Homeostasis (role == 4) ---
    // Uses unused v[i] channel as local fatigue/resource-depletion variable in [0, 1].
    float bg_fatigue_rate  = 0.0f;  // accumulation rate when amp > bg_fatigue_th
    float bg_fatigue_recov = 0.0f;  // recovery decay rate toward 0
    float bg_fatigue_th    = 0.35f; // amplitude threshold for fatigue accumulation
    float bg_fatigue_gain  = 0.0f;  // radial suppression (-bg_fatigue_gain * v[i])
    float bg_amp_inh       = 0.0f;  // local neighbor amplitude inhibition on rad (-bg_amp_inh * nbr_amp)
    float bg_phase_frust   = 0.0f;  // Sakaguchi-Kuramoto phase frustration angle (rad) on diffusive coupling
    float bg_dormant_boost = 0.0f;  // local excitability boost when recovered (low v) & neighbor active
    float bg_rad_base      = -0.04f;// base Hopf radial linear term (WP02 = -0.04)

    // --- Mechanism Group B: Local Recipient Recovery / Anti-Latching (role 1..3) ---
    // Uses unused q[i] channel as slow local fatigue/adaptation in [0, 1].
    float rec_fatigue_rate  = 0.0f; // slow accumulation when u > rec_fatigue_th
    float rec_fatigue_recov = 0.0f; // recovery decay rate
    float rec_fatigue_th    = 0.15f;// activation threshold for slow fatigue
    float rec_fatigue_gain  = 0.0f; // suppression of recurrent drive (-rec_fatigue_gain * q[i])
    float rec_m_decay       = 0.988f; // WP02 default = 0.988
    float bg_m_decay        = 0.985f; // WP02 default = 0.985

    // --- Mechanism Group C: Modulation as Receptivity/Threshold/Competition ---
    float bg_mod_coinc_gain = 0.0f; // multiplies coinc by (1 + bg_mod_coinc_gain * bg_m_eff)
    float bg_mod_th_shift   = 0.0f; // shifts recipient threshold: th_eff = th - bg_mod_th_shift * bg_m_eff
    float bg_mod_lat_gain   = 0.0f; // modulates lateral inhibition: lat_inh * (1 + bg_mod_lat_gain * bg_m_eff)
    float bg_osc_to_rec     = 0.0f; // local oscillatory coherence/signed influence from bg -> rec receptivity
    float rec_to_bg_kick    = 0.0f; // recipient activity kicks dormant/active bg oscillators directly

    // --- Mechanism Group D: Local State-Based Receptive Filtering ---
    // Purely local filter on incoming ek==1 neighbor channels (a_j, r_j, m_j, q_j) — NO role lookup!
    float sens_receptive_gate = 0.0f; // 0 = off (WP02 exact); >0 = gate out negative-r / oscillatory outliers
};

inline Wp03LawConfig wp02_exact_baseline_config() {
    return Wp03LawConfig{};
}

enum class Wp03Intervention {
    NONE,
    CUT_BG_TO_REC,
    CUT_REC_TO_BG,
    CUT_BOTH,
    STATIC_BG_GAIN,
    PASSIVE_M_ONLY,     // Replaces dynamic bg_in/bg_osc with static tonic, keeps dynamic bg_m
    PHASE_SHUFFLED_BG,  // Quadrature/state shuffle: permutes whole (a,r) pairs among bg nodes
    PHASE_ONLY_SHUFFLE  // Amplitude-preserving phase-only shuffle: randomizes phase, keeps exact amp & active/dormant placement
};

inline const char* wp03_intervention_name(Wp03Intervention iv) {
    switch (iv) {
        case Wp03Intervention::NONE: return "NONE";
        case Wp03Intervention::CUT_BG_TO_REC: return "CUT_BG_TO_REC";
        case Wp03Intervention::CUT_REC_TO_BG: return "CUT_REC_TO_BG";
        case Wp03Intervention::CUT_BOTH: return "CUT_BOTH";
        case Wp03Intervention::STATIC_BG_GAIN: return "STATIC_BG_GAIN";
        case Wp03Intervention::PASSIVE_M_ONLY: return "PASSIVE_M_ONLY";
        case Wp03Intervention::PHASE_SHUFFLED_BG: return "QUADRATURE_SHUFFLE_BG";
        case Wp03Intervention::PHASE_ONLY_SHUFFLE: return "PHASE_ONLY_SHUFFLE_BG";
    }
    return "UNKNOWN";
}

inline void shuffle_bg_phases(const Wp02Graph& g, Wp02State& st, uint64_t seed) {
    std::vector<uint32_t> bg_idx;
    bg_idx.reserve(g.N / 2);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 4) bg_idx.push_back(i);
    }
    Rng rng(seed ^ 0x5A5A3333ULL);
    for (size_t k = bg_idx.size(); k > 1; --k) {
        size_t j = rng.randint(static_cast<uint32_t>(k));
        uint32_t u = bg_idx[k - 1], v = bg_idx[j];
        std::swap(st.a[u], st.a[v]);
        std::swap(st.r[u], st.r[v]);
    }
}

// Amplitude-preserving, placement-preserving phase-only randomization on bg oscillators
inline void shuffle_bg_phase_only(const Wp02Graph& g, Wp02State& st, uint64_t seed) {
    Rng rng(seed ^ 0x7171A5A5ULL);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] != 4) continue;
        float amp = std::hypot(st.a[i], st.r[i]);
        if (amp > 1e-6f) {
            float ph = rng.uniform_f(0.0f, 6.2831853f);
            st.a[i] = amp * std::cos(ph);
            st.r[i] = amp * std::sin(ph);
        }
    }
}

inline bool step_wp03(const Wp02Graph& g, Wp02State& st, const Wp03LawConfig& cfg,
                      uint32_t num_threads, Wp03Intervention iv = Wp03Intervention::NONE,
                      float static_bg_tonic = 0.45f) {
    const uint32_t N = g.N;
    const float cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    const float sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    const bool use_frust = (cfg.bg_phase_frust != 0.0f);

    std::atomic<bool> ok{true};
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint8_t role = g.role[i];
            float jit = g.coeff_jitter[i];
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

            if (role == 0) {
                float nbr_a = 0.0f; int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                nbr_a /= std::max(1, cnt);
                float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = 0.0f;
            } else if (role >= 1 && role <= 3) {
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_ax = 0.0f, bg_ay = 0.0f;
                int c_in = 0, c_s = 0, c_l = 0, c_b = 0;
                float w_s_sum = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        if (cfg.sens_receptive_gate > 0.0f) {
                            // Purely local state-based bandpass receptive matching (NO role lookup):
                            // Sensory temporal cascades have non-negative r_j >= 0, low v_j, and bounded
                            // energy (a_j^2 + r_j^2 < 0.55), whereas active Hopf oscillators have high
                            // limit-cycle energy (~0.85) and/or negative r_j.
                            float aj = st.a[j], rj = st.r[j], vj = st.v[j];
                            float e2 = aj * aj + rj * rj;
                            float w = 1.0f;
                            if (rj < -0.01f || vj > 0.05f || e2 > 0.55f) w = 0.0f;
                            sens_a += w * aj; sens_r += w * rj;
                            sens_m += w * st.m[j]; sens_q += w * st.q[j];
                            w_s_sum += w;
                            ++c_s;
                        } else {
                            sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j]; sens_q += st.q[j]; ++c_s;
                        }
                    } else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); ++c_l; }
                    else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_ax += st.a[j];
                        bg_ay += st.r[j];
                        bg_m += st.m[j];
                        ++c_b;
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (cfg.sens_receptive_gate > 0.0f) {
                    float denom = (w_s_sum > 0.5f) ? w_s_sum : static_cast<float>(std::max(1, c_s));
                    sens_a /= denom; sens_r /= denom; sens_m /= denom; sens_q /= denom;
                } else if (c_s > 0) {
                    sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s;
                }
                if (c_l > 0) lat_inh /= c_l;
                float bg_coh = 0.0f;
                if (c_b > 0) {
                    bg_in /= c_b; bg_m /= c_b;
                    bg_coh = std::hypot(bg_ax / c_b, bg_ay / c_b);
                }

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * 22.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * 48.0f;
                coinc = (coinc > 0.22f) ? (cfg.coinc_scale * (coinc - 0.22f)) : 0.0f;

                // Background -> Recipient modulation pathways
                float bg_in_eff = 0.0f;
                float bg_m_eff = 0.0f;
                float bg_osc_eff = 0.0f;
                if (iv == Wp03Intervention::NONE || iv == Wp03Intervention::CUT_REC_TO_BG ||
                    iv == Wp03Intervention::PHASE_SHUFFLED_BG || iv == Wp03Intervention::PHASE_ONLY_SHUFFLE) {
                    bg_in_eff = bg_in;
                    bg_m_eff = bg_m;
                    bg_osc_eff = bg_coh;
                } else if (iv == Wp03Intervention::STATIC_BG_GAIN) {
                    bg_in_eff = static_bg_tonic;
                    bg_m_eff = 0.0f;
                    bg_osc_eff = 0.0f;
                } else if (iv == Wp03Intervention::PASSIVE_M_ONLY) {
                    bg_in_eff = static_bg_tonic;
                    bg_m_eff = bg_m;
                    bg_osc_eff = 0.0f;
                }
                // CUT_BG_TO_REC and CUT_BOTH leave bg_in_eff = bg_m_eff = bg_osc_eff = 0

                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_eff + 1.4f * bg_m_eff);

                // Modulation of receptivity (coinc), threshold (th), and lateral competition (lat_inh)
                float coinc_eff = coinc * std::max(0.1f, 1.0f + cfg.bg_mod_coinc_gain * bg_m_eff + cfg.bg_osc_to_rec * bg_osc_eff);
                float lat_eff = cfg.lat_inh * std::max(0.2f, 1.0f + cfg.bg_mod_lat_gain * bg_m_eff);

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                // Cooperative quadratic fatigue: negligible during early (+30/+60) selectivity window,
                // decisive after sustained firing (>120 steps) to prevent permanent latching!
                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc_eff + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - lat_eff * lat_inh
                                     - fat_term);
                float th = std::max(0.05f, (0.15f - cfg.bg_mod_th_shift * bg_m_eff) * jit);
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float qn = 0.0f;
                if (cfg.rec_fatigue_rate > 0.0f || cfg.rec_fatigue_recov > 0.0f) {
                    float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                    qn = std::clamp((1.0f - cfg.rec_fatigue_recov) * fat_q + cfg.rec_fatigue_rate * f_in, 0.0f, 1.0f);
                }
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
            } else if (role == 4) {
                float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    if (g.edge_kind[e] == 3) { rec_mod += st.a[j] + 0.7f * st.m[j]; ++c_rm; }
                    else {
                        float xj = st.a[j], yj = st.r[j];
                        sx += (xj - x);
                        sy += (yj - y);
                        if (cfg.bg_amp_inh > 0.0f || cfg.bg_dormant_boost > 0.0f) {
                            nbr_amp += std::hypot(xj, yj);
                        }
                        ++c_bg;
                    }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;

                bool allow_r2b = (iv != Wp03Intervention::CUT_REC_TO_BG && iv != Wp03Intervention::CUT_BOTH);
                float rm_eff = allow_r2b ? (cfg.rec_to_bg * rec_mod) : 0.0f;
                float r2 = x * x + y * y;
                float amp = std::sqrt(r2);

                // Local homeostasis on radial excitability:
                // - Activity-dependent fatigue (-bg_fatigue_gain * fat_v) enables active -> dormant transitions
                // - Local neighbor amplitude inhibition (-bg_amp_inh * nbr_amp) prevents global oversaturation
                // - Dormant excitability boost (+bg_dormant_boost * (1 - fat_v) * nbr_amp) enables dormant -> active recruitment
                float homeo = -cfg.bg_fatigue_gain * fat_v
                              - cfg.bg_amp_inh * nbr_amp
                              + cfg.bg_dormant_boost * (1.0f - fat_v) * nbr_amp;
                float rad = (cfg.bg_rad_base + rm_eff + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rm_eff);

                float csx = use_frust ? (cos_frust * sx - sin_frust * sy) : sx;
                float csy = use_frust ? (sin_frust * sx + cos_frust * sy) : sy;

                // Optional recipient kick to awaken dormant oscillators or perturb phase
                float kick_x = 0.0f, kick_y = 0.0f;
                if (cfg.rec_to_bg_kick > 0.0f && rm_eff > 0.01f) {
                    float ph_k = st.omega[i] * 50.0f + static_cast<float>(i & 63) * 0.1f;
                    kick_x = cfg.rec_to_bg_kick * rm_eff * (1.0f - fat_v) * std::cos(ph_k);
                    kick_y = cfg.rec_to_bg_kick * rm_eff * (1.0f - fat_v) * std::sin(ph_k);
                }

                float dx = rad * x - om * y + cfg.bg_diff * csx + kick_x;
                float dy = om * x + rad * y + cfg.bg_diff * csy + kick_y;
                float xn = std::clamp(x + 0.10f * dx, -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * dy, -1.5f, 1.5f);
                float mn = std::clamp(cfg.bg_m_decay * st.m[i] + 0.14f * rm_eff, 0.0f, 1.0f);

                float vn = 0.0f;
                if (cfg.bg_fatigue_rate > 0.0f || cfg.bg_fatigue_recov > 0.0f) {
                    float act_exc = std::max(0.0f, amp - cfg.bg_fatigue_th);
                    vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                }
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
            } else {
                // Keep compatibility with C2a/C2b roles if ever invoked
                st.a_n[i] = st.a[i]; st.r_n[i] = st.r[i]; st.m_n[i] = st.m[i]; st.q_n[i] = st.q[i]; st.v_n[i] = st.v[i];
            }

            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i]) ||
                !std::isfinite(st.m_n[i]) || !std::isfinite(st.q_n[i]) || !std::isfinite(st.v_n[i])) {
                lok = false;
            }
        }
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });
    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    return ok.load(std::memory_order_relaxed);
}

// Inject cue with arbitrary amplitude multiplier (for amplitude-invariance variants)
inline double inject_wp03_cue(const Wp02Graph& g, Wp02State& st, int branch, uint32_t t_rel, float amp_scale = 1.0f) {
    bool fire = (branch == 0 && (t_rel == 7 || t_rel == 8)) ||
                (branch == 1 && (t_rel == 4 || t_rel == 8)) ||
                (branch == 2 && (t_rel == 0 || t_rel == 8)) ||
                (branch == 3 && (t_rel == 6 || t_rel == 8)) ||
                (branch == 4 && (t_rel == 5 || t_rel == 8)) ||
                (branch == 5 && (t_rel == 1 || t_rel == 8)) ||
                (branch == 6 && (t_rel == 4 || t_rel == 8)) ||
                (branch == 7 && (t_rel == 4 || t_rel == 8));
    if (!fire) return 0.0;
    double dose = 0.0;
    const float mag = 0.42f * amp_scale;
    for (size_t k = 0; k < g.port_in.size(); ++k) {
        uint32_t idx = g.port_in[k];
        float sign = 1.0f;
        if (branch == 6 && (k % 2 == 1)) sign = -1.0f;
        else if (branch == 7 && t_rel == 8) sign = -1.0f;
        float before = st.a[idx];
        st.a[idx] = std::clamp(st.a[idx] + sign * mag, -1.0f, 1.0f);
        dose += std::abs(st.a[idx] - before);
    }
    return dose;
}

struct BgStats {
    double act_frac = 0.0;
    double mean_amp = 0.0;
    double std_amp = 0.0;
    double kuramoto_R = 0.0;   // |mean(exp(i*phi))| over active oscillators
    double mean_vec_mag = 0.0; // |mean(a, r)| over all bg oscillators
    double mean_m = 0.0;
    double mean_v = 0.0;       // fatigue/resource state
    double mod_amp_std = 0.0;  // std of mean amp across the 4 bg modules
    double local_corr = 0.0;   // mean neighbor phase/vector alignment (vs 0 for phase-shuffled)
};

inline BgStats compute_bg_stats(const Wp02Graph& g, const Wp02State& st) {
    BgStats s;
    double amp_sum = 0, amp_sum2 = 0, a_sum = 0, r_sum = 0, cos_sum = 0, sin_sum = 0;
    double m_sum = 0, v_sum = 0;
    double mod_amp[4] = {};
    uint32_t mod_cnt[4] = {};
    uint32_t bg_cnt = 0, act_cnt = 0;

    // Sample local neighbor alignment on stride for speed
    double corr_sum = 0.0;
    uint32_t corr_cnt = 0;

    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] != 4) continue;
        double x = st.a[i], y = st.r[i];
        double amp = std::hypot(x, y);
        amp_sum += amp;
        amp_sum2 += amp * amp;
        a_sum += x;
        r_sum += y;
        m_sum += st.m[i];
        v_sum += st.v[i];
        uint32_t sub = g.mod_id[i] % 8;
        if (sub >= 4 && sub < 8) { mod_amp[sub - 4] += amp; mod_cnt[sub - 4]++; }
        if (amp > 0.12) {
            ++act_cnt;
            cos_sum += x / amp;
            sin_sum += y / amp;
        }
        if ((i & 7) == 0 && amp > 0.12) {
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
            double dot = 0.0; int nc = 0;
            for (uint64_t e = e0; e < e1; ++e) {
                if (g.edge_kind[e] == 0) {
                    uint32_t j = g.src[e];
                    double aj = std::hypot(st.a[j], st.r[j]);
                    if (aj > 0.12) {
                        dot += (x * st.a[j] + y * st.r[j]) / (amp * aj);
                        ++nc;
                    }
                }
            }
            if (nc > 0) { corr_sum += dot / nc; ++corr_cnt; }
        }
        ++bg_cnt;
    }
    if (bg_cnt > 0) {
        s.act_frac = static_cast<double>(act_cnt) / bg_cnt;
        s.mean_amp = amp_sum / bg_cnt;
        s.std_amp = std::sqrt(std::max(0.0, amp_sum2 / bg_cnt - s.mean_amp * s.mean_amp));
        s.mean_vec_mag = std::hypot(a_sum / bg_cnt, r_sum / bg_cnt);
        s.mean_m = m_sum / bg_cnt;
        s.mean_v = v_sum / bg_cnt;
    }
    if (act_cnt > 0) {
        s.kuramoto_R = std::hypot(cos_sum / act_cnt, sin_sum / act_cnt);
    }
    double ma_mean = 0.0;
    for (int k = 0; k < 4; ++k) { mod_amp[k] /= std::max(1u, mod_cnt[k]); ma_mean += mod_amp[k]; }
    ma_mean /= 4.0;
    double ma_var = 0.0;
    for (int k = 0; k < 4; ++k) { double d = mod_amp[k] - ma_mean; ma_var += d * d; }
    s.mod_amp_std = std::sqrt(ma_var / 4.0);
    s.local_corr = (corr_cnt > 0) ? (corr_sum / corr_cnt) : 0.0;
    return s;
}

// Standard 9-branch cue evaluation from a given warm state checkpoint
struct CueEvalBlock {
    bool finite_ok = true;
    bool all_dose_balanced = false;
    double max_dose_diff = 0.0;
    double branch_doses[8] = {};
    double amp_lo_doses[3] = {};
    double amp_hi_doses[3] = {};
    InvariantFeatures f_h[4][9]; // horizons: 0=+30, 1=+60, 2=+120, 3=+240
    InvariantFeatures f_amp_lo[3]; // +30 for 0.80x amplitude variants of C0,C1,C2
    InvariantFeatures f_amp_hi[3]; // +30 for 1.20x amplitude variants of C0,C1,C2
    double btw_30 = 0, jit_30 = 0, nuis_30 = 0, mar_30 = 0;
    double btw_60 = 0, jit_60 = 0, nuis_60 = 0, mar_60 = 0;
    double btw_120 = 0, btw_240 = 0;
    double c0_r0_240 = 0, c1_r1_240 = 0, c2_r2_240 = 0;
};

inline CueEvalBlock eval_cues_from_checkpoint(const Wp02Graph& g, const Wp02State& base,
                                              const Wp03LawConfig& cfg, uint32_t num_threads,
                                              Wp03Intervention iv, float mean_bg_tonic,
                                              uint32_t max_horizon = 240, bool eval_amp_variants = false,
                                              Watchdog* wd = nullptr) {
    CueEvalBlock out;
    const uint32_t h_steps[4] = {38, 68, 128, 248};
    uint32_t sim_end = std::min(248u, 8u + max_horizon);
    double doses[8] = {};

    for (int br = 0; br < 9; ++br) {
        Wp02State st = base;
        double dtot = 0.0;
        for (uint32_t t = 0; t <= sim_end; ++t) {
            if (wd && (t % 40 == 0) && !wd->check()) { out.finite_ok = false; return out; }
            if (t <= 8) dtot += inject_wp03_cue(g, st, br, t, 1.0f);
            for (int hi = 0; hi < 4; ++hi) {
                if (t == h_steps[hi]) out.f_h[hi][br] = extract_wp02_features(g, st);
            }
            if (t < sim_end && !step_wp03(g, st, cfg, num_threads, iv, mean_bg_tonic)) {
                out.finite_ok = false; return out;
            }
        }
        if (br < 8) { doses[br] = dtot; out.branch_doses[br] = dtot; }
    }

    if (eval_amp_variants) {
        for (int c = 0; c < 3; ++c) {
            for (int av = 0; av < 2; ++av) {
                float asc = (av == 0) ? 0.80f : 1.20f;
                Wp02State st = base;
                double adose = 0.0;
                for (uint32_t t = 0; t <= 38; ++t) {
                    if (t <= 8) adose += inject_wp03_cue(g, st, c, t, asc);
                    if (t == 38) {
                        if (av == 0) { out.f_amp_lo[c] = extract_wp02_features(g, st); out.amp_lo_doses[c] = adose; }
                        else { out.f_amp_hi[c] = extract_wp02_features(g, st); out.amp_hi_doses[c] = adose; }
                    }
                    if (t < 38 && !step_wp03(g, st, cfg, num_threads, iv, mean_bg_tonic)) {
                        out.finite_ok = false; return out;
                    }
                }
            }
        }
    }

    double dmin = doses[0], dmax = doses[0];
    for (int b = 1; b < 8; ++b) { dmin = std::min(dmin, doses[b]); dmax = std::max(dmax, doses[b]); }
    out.max_dose_diff = (dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin));
    out.all_dose_balanced = (out.max_dose_diff <= kDoseRelTolerance) && (dmin > 1e-4);

    auto min_btw = [&](int hi) {
        return std::min({feat_dist(out.f_h[hi][0].reg, out.f_h[hi][1].reg),
                         feat_dist(out.f_h[hi][0].reg, out.f_h[hi][2].reg),
                         feat_dist(out.f_h[hi][1].reg, out.f_h[hi][2].reg)});
    };
    auto max_jit = [&](int hi) {
        return std::max({feat_dist(out.f_h[hi][0].reg, out.f_h[hi][3].reg),
                         feat_dist(out.f_h[hi][1].reg, out.f_h[hi][4].reg),
                         feat_dist(out.f_h[hi][2].reg, out.f_h[hi][5].reg)});
    };
    auto max_nuis = [&](int hi) {
        return std::max(feat_dist(out.f_h[hi][6].reg, out.f_h[hi][8].reg),
                        feat_dist(out.f_h[hi][7].reg, out.f_h[hi][8].reg));
    };

    out.btw_30 = min_btw(0); out.jit_30 = max_jit(0); out.nuis_30 = max_nuis(0);
    out.mar_30 = out.btw_30 - std::max(out.jit_30, out.nuis_30);
    if (sim_end >= 68) {
        out.btw_60 = min_btw(1); out.jit_60 = max_jit(1); out.nuis_60 = max_nuis(1);
        out.mar_60 = out.btw_60 - std::max(out.jit_60, out.nuis_60);
    }
    if (sim_end >= 128) out.btw_120 = min_btw(2);
    if (sim_end >= 248) {
        out.btw_240 = min_btw(3);
        out.c0_r0_240 = out.f_h[3][0].reg[0];
        out.c1_r1_240 = out.f_h[3][1].reg[3];
        out.c2_r2_240 = out.f_h[3][2].reg[6];
    }
    return out;
}

// Full 2x2 (+ neutral) factorial history interaction measuring BOTH bg AND downstream rec!
struct HistoryEvalBlock {
    bool finite_ok = true;
    double hist_2x2_all = 0.0;
    double hist_2x2_bg = 0.0;
    double hist_2x2_rec = 0.0;   // Downstream R0..R2 interaction at t_probe=50
    double hist_del_rec = 0.0;   // Delayed downstream R0..R2 interaction at t_probe=del_t_probe
    double hist_del_bg = 0.0;
    double del_dose_diff = 0.0;
    double del_probe_doses[2] = {};
    double del_pre_max_r = 0.0;  // Measured max recipient activity right before delayed probe!
    double del_signed_rec_h0 = 0.0, del_signed_rec_h2 = 0.0;
    double hist_neut_bg = 0.0;
    double hist_neut_rec = 0.0;
    double hist_sham = 0.0;
    double hist_dose_diff = 0.0;
    double probe_doses[3] = {};
    double signed_bg_h0 = 0.0, signed_bg_h2 = 0.0, signed_bg_hn = 0.0;
    double signed_rec_h0 = 0.0, signed_rec_h2 = 0.0, signed_rec_hn = 0.0;
};

inline HistoryEvalBlock eval_history_2x2(const Wp02Graph& g, const Wp02State& base,
                                         const Wp03LawConfig& cfg, uint32_t num_threads,
                                         Wp03Intervention iv, float mean_bg_tonic,
                                         uint64_t seed, bool run_delayed = false,
                                         uint32_t del_t_probe = 180, bool probe_only_iv = false) {
    HistoryEvalBlock out;
    auto run_fact = [&](int prior_br, bool with_probe, uint32_t t_probe, uint32_t t_end,
                        double& p_dose, double* pre_max_r = nullptr) -> InvariantFeatures {
        Wp02State st = base;
        p_dose = 0.0;
        for (uint32_t t = 0; t <= t_end; ++t) {
            if (t <= 8) inject_wp03_cue(g, st, prior_br, t);
            if (t == t_probe - 1) {
                if (pre_max_r) {
                    auto fp = extract_wp02_features(g, st);
                    *pre_max_r = std::max({*pre_max_r, fp.reg[0], fp.reg[3], fp.reg[6]});
                }
                if (iv == Wp03Intervention::PHASE_SHUFFLED_BG) {
                    shuffle_bg_phases(g, st, seed + static_cast<uint64_t>(prior_br) * 17);
                } else if (iv == Wp03Intervention::PHASE_ONLY_SHUFFLE) {
                    shuffle_bg_phase_only(g, st, seed + static_cast<uint64_t>(prior_br) * 17);
                }
            }
            if (with_probe && t >= t_probe && t <= t_probe + 8) p_dose += inject_wp03_cue(g, st, 1, t - t_probe);
            Wp03Intervention step_iv = (probe_only_iv && t < t_probe - 1) ? Wp03Intervention::NONE : iv;
            if (t < t_end && !step_wp03(g, st, cfg, num_threads, step_iv, mean_bg_tonic)) {
                out.finite_ok = false; break;
            }
        }
        return extract_wp02_features(g, st);
    };
    double d_h0p = 0, d_h00 = 0, d_h2p = 0, d_h20 = 0, d_sh = 0, d_hnp = 0, d_hn0 = 0;
    auto f_h0p = run_fact(0, true,  50, 98, d_h0p);
    auto f_h00 = run_fact(0, false, 50, 98, d_h00);
    auto f_h2p = run_fact(2, true,  50, 98, d_h2p);
    auto f_h20 = run_fact(2, false, 50, 98, d_h20);
    auto f_sh  = run_fact(0, true,  50, 98, d_sh);
    auto f_hnp = run_fact(8, true,  50, 98, d_hnp);
    auto f_hn0 = run_fact(8, false, 50, 98, d_hn0);

    out.probe_doses[0] = d_h0p; out.probe_doses[1] = d_h2p; out.probe_doses[2] = d_hnp;
    out.hist_dose_diff = std::abs(d_h0p - d_h2p) / std::max(1e-6, 0.5 * (d_h0p + d_h2p));

    double all_acc = 0, bg_acc = 0, rec_acc = 0, nbg_acc = 0, nrec_acc = 0, sh_acc = 0;
    double sb0 = 0, sb2 = 0, sbn = 0, sr0 = 0, sr2 = 0, srn = 0;
    for (size_t k = 0; k < 21; ++k) {
        double d0 = f_h0p.reg[k] - f_h00.reg[k];
        double d2 = f_h2p.reg[k] - f_h20.reg[k];
        double dn = f_hnp.reg[k] - f_hn0.reg[k];
        double vint = d0 - d2;
        double vn = d0 - dn;
        all_acc += vint * vint;
        if (k < 9) {
            rec_acc += vint * vint;
            nrec_acc += vn * vn;
            sr0 += d0; sr2 += d2; srn += dn;
        } else {
            bg_acc += vint * vint;
            nbg_acc += vn * vn;
            sb0 += d0; sb2 += d2; sbn += dn;
        }
        double sh = f_h0p.reg[k] - f_sh.reg[k];
        sh_acc += sh * sh;
    }
    out.hist_2x2_all = std::sqrt(all_acc / 21.0);
    out.hist_2x2_rec = std::sqrt(rec_acc / 9.0);
    out.hist_2x2_bg  = std::sqrt(bg_acc / 12.0);
    out.hist_neut_rec = std::sqrt(nrec_acc / 9.0);
    out.hist_neut_bg  = std::sqrt(nbg_acc / 12.0);
    out.hist_sham = std::sqrt(sh_acc / 21.0);
    out.signed_bg_h0 = sb0 / 12.0; out.signed_bg_h2 = sb2 / 12.0; out.signed_bg_hn = sbn / 12.0;
    out.signed_rec_h0 = sr0 / 9.0; out.signed_rec_h2 = sr2 / 9.0; out.signed_rec_hn = srn / 9.0;

    if (run_delayed) {
        double dd0p = 0, dd00 = 0, dd2p = 0, dd20 = 0, pre_mr = 0.0;
        uint32_t t_end = del_t_probe + 48;
        auto fd0p = run_fact(0, true,  del_t_probe, t_end, dd0p, &pre_mr);
        auto fd00 = run_fact(0, false, del_t_probe, t_end, dd00, &pre_mr);
        auto fd2p = run_fact(2, true,  del_t_probe, t_end, dd2p, &pre_mr);
        auto fd20 = run_fact(2, false, del_t_probe, t_end, dd20, &pre_mr);
        out.del_pre_max_r = pre_mr;
        out.del_probe_doses[0] = dd0p; out.del_probe_doses[1] = dd2p;
        out.del_dose_diff = std::abs(dd0p - dd2p) / std::max(1e-6, 0.5 * (dd0p + dd2p));
        double drec = 0, dbg = 0, dsr0 = 0, dsr2 = 0;
        for (size_t k = 0; k < 21; ++k) {
            double d0 = fd0p.reg[k] - fd00.reg[k];
            double d2 = fd2p.reg[k] - fd20.reg[k];
            double v = d0 - d2;
            if (k < 9) { drec += v * v; dsr0 += d0; dsr2 += d2; } else dbg += v * v;
        }
        out.hist_del_rec = std::sqrt(drec / 9.0);
        out.hist_del_bg  = std::sqrt(dbg / 12.0);
        out.del_signed_rec_h0 = dsr0 / 9.0;
        out.del_signed_rec_h2 = dsr2 / 9.0;
    }
    return out;
}

// Longitudinal checkpoint record
struct LongCheckpoint {
    uint32_t t = 0;
    BgStats bg;
    double mean_cycles = 0.0;
    double a2d_frac = 0.0; // fraction of bg nodes active at prev cp now dormant
    double d2a_frac = 0.0; // fraction of bg nodes dormant at prev cp now active
};

struct LongitudinalResult {
    bool finite_ok = true;
    std::vector<LongCheckpoint> cps;
    // Early (t_warm=80) vs Late (t_warm=long_probe_t) cue responsiveness
    CueEvalBlock early_cue;
    CueEvalBlock late_cue;
    // Single-stimulus recipient recovery at t=+500 (no external reset!)
    double recov_c0_r0 = 0, recov_c1_r1 = 0, recov_c2_r2 = 0;
    double recov_max_r = 0;
    double recov_btw_500 = 0;
    // Alternating stimulus test: prior C2 -> 250 steps -> probe C0/C1/C2/jit/nuis/nocue
    double alt_mar30 = 0, alt_btw30 = 0, alt_max_dd = 0;
    bool alt_ok = true;
    // Burst (3 cues at t=0,60,120) + silence (400 steps) -> probe
    double burst_recov_mar30 = 0, burst_max_dd = 0;
    bool burst_ok = true;
    double burst_recov_bg_act = 0;
    double burst_recov_max_r = 0;
    // History 2x2 (intact + cuts)
    HistoryEvalBlock hist_intact;
    double wall_sec = 0.0;
};

inline LongitudinalResult run_wp03_longitudinal(uint32_t N, uint32_t M, uint32_t deg,
                                                const Wp03LawConfig& cfg, uint64_t seed,
                                                uint32_t num_threads, uint32_t long_steps = 2000,
                                                uint32_t sample_every = 200,
                                                bool run_extended_stim = true,
                                                Watchdog* wd = nullptr) {
    double t0 = now_sec();
    LongitudinalResult res;
    auto g = build_wp02_graph(N, M, deg, Wp02Arm::C1_REF_COUPLED, 0.0f, seed);
    Wp02State base;
    base.init(g, seed);

    for (uint32_t t = 0; t < 80; ++t) {
        if (!step_wp03(g, base, cfg, num_threads, Wp03Intervention::NONE)) {
            res.finite_ok = false; return res;
        }
    }
    auto bg0 = compute_bg_stats(g, base);
    float tonic0 = static_cast<float>(bg0.mean_amp);

    // 1. Early cue evaluation (at t_warm = 80)
    res.early_cue = eval_cues_from_checkpoint(g, base, cfg, num_threads, Wp03Intervention::NONE, tonic0, 240, true, wd);
    if (!res.early_cue.finite_ok) { res.finite_ok = false; return res; }

    // 2. Intact history 2x2 at t_warm = 80
    res.hist_intact = eval_history_2x2(g, base, cfg, num_threads, Wp03Intervention::NONE, tonic0, seed);
    if (!res.hist_intact.finite_ok) { res.finite_ok = false; return res; }

    // 3. Autonomous no-cue evolution for long_steps (e.g., 2000 or 3000 steps)
    Wp02State st_long = base;
    std::vector<double> prev_ph(N, 0.0), cum_ph(N, 0.0);
    std::vector<uint8_t> prev_act(N, 0);
    for (uint32_t i = 0; i < N; ++i) {
        if (g.role[i] == 4) {
            double amp = std::hypot(st_long.a[i], st_long.r[i]);
            prev_ph[i] = std::atan2(st_long.r[i], st_long.a[i]);
            prev_act[i] = (amp > 0.12) ? 1 : 0;
        }
    }

    for (uint32_t t = 0; t <= long_steps; ++t) {
        if (wd && (t % 100 == 0) && !wd->check()) { res.finite_ok = false; return res; }
        if (t > 0) {
            for (uint32_t i = 0; i < N; ++i) {
                if (g.role[i] == 4) {
                    double amp = std::hypot(st_long.a[i], st_long.r[i]);
                    double ph = std::atan2(st_long.r[i], st_long.a[i]);
                    if (amp > 0.12) {
                        double dph = ph - prev_ph[i];
                        while (dph >  3.141592653589793) dph -= 6.283185307179586;
                        while (dph < -3.141592653589793) dph += 6.283185307179586;
                        cum_ph[i] += dph;
                    }
                    prev_ph[i] = ph;
                }
            }
        }
        if (t % sample_every == 0) {
            LongCheckpoint cp;
            cp.t = t;
            cp.bg = compute_bg_stats(g, st_long);
            double cph_sum = 0.0; uint32_t act_cnt = 0, bg_cnt = 0, a2d = 0, d2a = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (g.role[i] == 4) {
                    ++bg_cnt;
                    uint8_t cur_a = (std::hypot(st_long.a[i], st_long.r[i]) > 0.12) ? 1 : 0;
                    if (cur_a) { ++act_cnt; cph_sum += cum_ph[i]; }
                    if (t > 0) {
                        if (prev_act[i] && !cur_a) ++a2d;
                        if (!prev_act[i] && cur_a) ++d2a;
                    }
                    prev_act[i] = cur_a;
                }
            }
            cp.mean_cycles = (act_cnt > 0) ? (cph_sum / act_cnt) / 6.283185307179586 : 0.0;
            cp.a2d_frac = (bg_cnt > 0) ? static_cast<double>(a2d) / bg_cnt : 0.0;
            cp.d2a_frac = (bg_cnt > 0) ? static_cast<double>(d2a) / bg_cnt : 0.0;
            res.cps.push_back(cp);
        }
        if (t < long_steps && !step_wp03(g, st_long, cfg, num_threads, Wp03Intervention::NONE)) {
            res.finite_ok = false; return res;
        }
    }

    // 4. Late-stage matched-dose cue evaluation (after long_steps of autonomous activity!)
    auto bg_late = compute_bg_stats(g, st_long);
    res.late_cue = eval_cues_from_checkpoint(g, st_long, cfg, num_threads, Wp03Intervention::NONE,
                                             static_cast<float>(bg_late.mean_amp), 60, false, wd);
    if (!res.late_cue.finite_ok) { res.finite_ok = false; return res; }

    if (run_extended_stim) {
        // 5. Single-stimulus recipient recovery at t=+500 (no external reset)
        InvariantFeatures f500[3];
        for (int c = 0; c < 3; ++c) {
            Wp02State st = base;
            for (uint32_t t = 0; t <= 508; ++t) {
                if (t <= 8) inject_wp03_cue(g, st, c, t);
                if (t == 508) f500[c] = extract_wp02_features(g, st);
                if (t < 508 && !step_wp03(g, st, cfg, num_threads, Wp03Intervention::NONE)) {
                    res.finite_ok = false; return res;
                }
            }
        }
        res.recov_c0_r0 = f500[0].reg[0];
        res.recov_c1_r1 = f500[1].reg[3];
        res.recov_c2_r2 = f500[2].reg[6];
        res.recov_max_r = std::max({res.recov_c0_r0, res.recov_c1_r1, res.recov_c2_r2});
        res.recov_btw_500 = std::min({feat_dist(f500[0].reg, f500[1].reg),
                                      feat_dist(f500[0].reg, f500[2].reg),
                                      feat_dist(f500[1].reg, f500[2].reg)});

        // 6. Alternating stimulus test: deliver C2, wait 250 steps, then evaluate full 9-branch selectivity!
        Wp02State st_alt = base;
        for (uint32_t t = 0; t < 258; ++t) {
            if (t <= 8) inject_wp03_cue(g, st_alt, 2, t);
            if (!step_wp03(g, st_alt, cfg, num_threads, Wp03Intervention::NONE)) {
                res.finite_ok = false; return res;
            }
        }
        auto alt_cues = eval_cues_from_checkpoint(g, st_alt, cfg, num_threads, Wp03Intervention::NONE, tonic0, 30, false, wd);
        res.alt_mar30 = alt_cues.mar_30;
        res.alt_btw30 = alt_cues.btw_30;
        res.alt_max_dd = alt_cues.max_dose_diff;
        res.alt_ok = alt_cues.finite_ok && alt_cues.all_dose_balanced;
        if (!alt_cues.finite_ok) res.finite_ok = false;

        // 7. Burst (C0 @ 0, C1 @ 60, C2 @ 120) + silence (400 steps) -> probe selectivity
        Wp02State st_burst = base;
        for (uint32_t t = 0; t < 528; ++t) {
            if (t <= 8) inject_wp03_cue(g, st_burst, 0, t);
            if (t >= 60 && t <= 68) inject_wp03_cue(g, st_burst, 1, t - 60);
            if (t >= 120 && t <= 128) inject_wp03_cue(g, st_burst, 2, t - 120);
            if (!step_wp03(g, st_burst, cfg, num_threads, Wp03Intervention::NONE)) {
                res.finite_ok = false; return res;
            }
        }
        auto bg_b = compute_bg_stats(g, st_burst);
        auto fb = extract_wp02_features(g, st_burst);
        res.burst_recov_bg_act = bg_b.act_frac;
        res.burst_recov_max_r = std::max({fb.reg[0], fb.reg[3], fb.reg[6]});
        auto burst_cues = eval_cues_from_checkpoint(g, st_burst, cfg, num_threads, Wp03Intervention::NONE,
                                                    static_cast<float>(bg_b.mean_amp), 30, false, wd);
        res.burst_recov_mar30 = burst_cues.mar_30;
        res.burst_max_dd = burst_cues.max_dose_diff;
        res.burst_ok = burst_cues.finite_ok && burst_cues.all_dose_balanced;
        if (!burst_cues.finite_ok) res.finite_ok = false;
    }

    res.wall_sec = now_sec() - t0;
    return res;
}

} // namespace exp0012
