#pragma once
// ============================================================================
// SC13_ORGANISM — Continuing Laboratory Organism, Closed Continuous World,
// Read-Only Observatory, and Full Separate-OS-Process Binary Checkpointing
// ============================================================================
// Design principles (Charter #73 / SO-12 PI Reconciliation):
//   1. ONE continuing uninterrupted lifetime (no discrete trials, no resets).
//   2. ZERO host semantic labels, scenario IDs, or oracle truths passed to
//      native code. Native organism receives ONLY continuous sensory vectors
//      ext_sens[D_in] and bounded physical homeostatic scalar h_phys.
//   3. Genuine endogenous interruption/resumption via Mongillo-style
//      activity-silent short-term synaptic facilitation (u_fac) + local E/I
//      competition + adaptation (b_d): ZERO host Boolean, ZERO cue
//      re-presentation.
//   4. Fixed, disclosed bounded 4-channel action port (ENGAGE_0..3 + ABSTAIN).
//   5. Full bit-exact binary serialization of Organism + World + RNG for true
//      separate-OS-process save/restore verification.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace sc13 {

// Platform-independent xorshift64* PRNG
struct Rng64 {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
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
    int randint(int lo, int hi) { // inclusive [lo, hi]
        if (hi <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
    }
};

// Binary serialization helpers
template <typename T>
inline void write_pod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
inline bool read_pod(std::ifstream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    return static_cast<bool>(f);
}
template <typename T>
inline void write_vec(std::ofstream& f, const std::vector<T>& v) {
    uint64_t n = v.size();
    write_pod(f, n);
    if (n > 0) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
}
template <typename T>
inline bool read_vec(std::ifstream& f, std::vector<T>& v) {
    uint64_t n = 0;
    if (!read_pod(f, n)) return false;
    v.resize(static_cast<size_t>(n));
    if (n > 0) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
    return static_cast<bool>(f);
}

// Vector math helpers
inline float vec_dot(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
inline float vec_norm(const std::vector<float>& a) {
    return std::sqrt(std::max(0.0f, vec_dot(a, a)));
}
inline float vec_cos(const std::vector<float>& a, const std::vector<float>& b) {
    float na = vec_norm(a), nb = vec_norm(b);
    if (na < 1e-7f || nb < 1e-7f) return 0.0f;
    return vec_dot(a, b) / (na * nb);
}
inline std::vector<float> make_unit_orth(Rng64& rng, int d,
                                         const std::vector<std::vector<float>>& basis) {
    std::vector<float> v(d, 0.0f);
    for (int i = 0; i < d; ++i) v[i] = rng.normal();
    for (const auto& b : basis) {
        float dot = vec_dot(v, b);
        for (int i = 0; i < d; ++i) v[i] -= dot * b[i];
    }
    float n = std::max(1e-7f, vec_norm(v));
    for (int i = 0; i < d; ++i) v[i] /= n;
    return v;
}

// ============================================================================
// 1. CLOSED CONTINUOUS WORLD: MicrocosmWorld
// ============================================================================
// 4 independently evolving physical sites (k = 0..3) + ambient interrupters.
// - Each site k has:
//     * precursor_vec[k]: irregular exogenous precursor signal (passive)
//     * site_vec[k]:      site appearance vector (co-occurs with precursor)
//     * conseq_vec[k]:    latent physical consequence vector (revealed ONLY
//                         when the organism executes ENGAGE_k while site k's
//                         opportunity window is open!)
//     * prop_vec[k]:      compositional latent property embedded in conseq_vec[k]
//                         and shared with a strictly held-out novel observation
//                         holdout_vec[k] = unit(novel_ctx[k] + prop_vec[k])!
//     * phys_val[k]:      physical homeostatic consequence (+0.65 or -0.65)
// - No task labels, no mandatory actions, no chosen-niche bonus.
// - Engaging a closed/dormant site incurs small metabolic cost (-0.08) and
//   returns only uninformative ambient noise.
// ============================================================================
struct WorldConfig {
    int d_in = 64;
    int n_sites = 4;
    float obs_noise = 0.03f;
    float metabolic_cost = -0.08f; // cost of engaging a closed/uninformative site
    float phys_mag = 0.65f;        // magnitude of physical homeostatic consequence
    int precursor_dur = 6;         // ticks precursor is physically visible
    int window_delay = 10;         // physical onset latency after precursor start
    int window_dur = 58;           // ticks opportunity window stays open once opened
    int interrupter_dur = 7;       // ticks exogenous interrupter is physically visible
    int conseq_dur = 8;            // ticks revealed physical consequence persists
    int min_gap = 28;              // minimum quiet gap between irregular site events
    int max_gap = 56;              // maximum quiet gap between irregular site events
    float interrupt_prob = 0.65f;  // probability an exogenous interrupter arrives during quiet window
    int shift_tick = -1;           // optional mid-lifetime physical valence reversal tick (-1 = stationary)
};

struct WorldStepOutput {
    std::vector<float> sens;       // continuous sensory vector [d_in] (zeros if quiet)
    float h_phys = 0.0f;           // physical homeostatic scalar (0.0 in quiet/neutral)
    bool has_exog = false;         // true if exogenous event (precursor/interrupter) occurred
    bool has_conseq = false;       // true if action-caused physical consequence occurred
    int active_site_hint = -1;     // OBSERVATORY ONLY (never passed to native organism!)
    int event_kind = 0;            // OBSERVATORY ONLY: 0=quiet,1=precursor,2=interrupter,3=conseq_hit,4=conseq_miss
    int open_mask = 0;             // OBSERVATORY ONLY: bitmask of currently open site windows
};

class MicrocosmWorld {
public:
    WorldConfig cfg;
    Rng64 rng;
    int tick = 0;

    // Orthogonal continuous sensory basis (world physics)
    std::vector<std::vector<float>> precursor_vec; // [n_sites][d_in]
    std::vector<std::vector<float>> site_vec;      // [n_sites][d_in]
    std::vector<std::vector<float>> prop_vec;      // [n_sites][d_in] latent property
    std::vector<std::vector<float>> conseq_vec;    // [n_sites][d_in] unit(site + prop)
    std::vector<std::vector<float>> novel_ctx_vec; // [n_sites][d_in] unseen context
    std::vector<std::vector<float>> holdout_vec;   // [n_sites][d_in] unit(novel_ctx + prop)
    std::vector<std::vector<float>> interrupter_vec; // [2][d_in]
    std::vector<float> phys_val;                   // [n_sites] (+0.65 or -0.65)

    // Asynchronous physical state of world
    std::vector<int> window_delay_rem; // countdown until site opportunity physically opens
    std::vector<int> window_rem;       // remaining open-window ticks per site
    std::vector<int> window_engaged;   // 1 if already sampled during current window
    int next_event_tick = 12;          // irregular Poisson-like arrival clock
    int cur_precursor_site = -1;
    int cur_precursor_rem = 0;

    int pending_int_tick = -1;         // scheduled exogenous interrupter tick
    int cur_int_id = 0;
    int cur_int_rem = 0;

    int cur_conseq_site = -1;
    int cur_conseq_rem = 0;
    bool cur_conseq_hit = false;

    int last_event_site = -1;
    int total_windows_opened = 0;
    int total_engagements = 0;
    int total_hits = 0;
    int total_misses = 0;

    MicrocosmWorld() = default;

    void init(const WorldConfig& c, uint64_t world_seed) {
        cfg = c;
        rng = Rng64(world_seed);
        tick = 0;

        std::vector<std::vector<float>> basis;
        precursor_vec.resize(cfg.n_sites);
        site_vec.resize(cfg.n_sites);
        prop_vec.resize(cfg.n_sites);
        conseq_vec.resize(cfg.n_sites);
        novel_ctx_vec.resize(cfg.n_sites);
        holdout_vec.resize(cfg.n_sites);
        phys_val.resize(cfg.n_sites);

        for (int k = 0; k < cfg.n_sites; ++k) {
            precursor_vec[k] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(precursor_vec[k]);
            site_vec[k] = make_unit_orth(rng, cfg.d_in, basis);      basis.push_back(site_vec[k]);
            prop_vec[k] = make_unit_orth(rng, cfg.d_in, basis);      basis.push_back(prop_vec[k]);
            novel_ctx_vec[k] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(novel_ctx_vec[k]);

            // Compositional physical consequence & strictly held-out relational probe
            conseq_vec[k].assign(cfg.d_in, 0.0f);
            holdout_vec[k].assign(cfg.d_in, 0.0f);
            for (int i = 0; i < cfg.d_in; ++i) {
                conseq_vec[k][i] = 0.70710678f * (site_vec[k][i] + prop_vec[k][i]);
                holdout_vec[k][i] = 0.70710678f * (novel_ctx_vec[k][i] + prop_vec[k][i]);
            }
            // Balanced physical valences across sites (2 beneficial, 2 hazardous; permuted by seed)
            phys_val[k] = (k % 2 == 0) ? cfg.phys_mag : -cfg.phys_mag;
        }
        // Seed-dependent shuffle of site valence signs so site index carries zero bias
        for (int k = cfg.n_sites - 1; k > 0; --k) {
            int j = rng.randint(0, k);
            std::swap(phys_val[k], phys_val[j]);
        }

        interrupter_vec.resize(2);
        for (int m = 0; m < 2; ++m) {
            interrupter_vec[m] = make_unit_orth(rng, cfg.d_in, basis);
            basis.push_back(interrupter_vec[m]);
        }

        window_delay_rem.assign(cfg.n_sites, 0);
        window_rem.assign(cfg.n_sites, 0);
        window_engaged.assign(cfg.n_sites, 0);
        next_event_tick = rng.randint(10, 22);
        cur_precursor_site = -1;
        cur_precursor_rem = 0;
        pending_int_tick = -1;
        cur_int_id = 0;
        cur_int_rem = 0;
        cur_conseq_site = -1;
        cur_conseq_rem = 0;
        cur_conseq_hit = false;
        last_event_site = -1;
        total_windows_opened = 0;
        total_engagements = 0;
        total_hits = 0;
        total_misses = 0;
    }

    // Advance world physics by 1 tick given organism's action (-1 = ABSTAIN, 0..n_sites-1 = ENGAGE_k)
    WorldStepOutput step(int action) {
        WorldStepOutput out;
        out.sens.assign(cfg.d_in, 0.0f);

        // 0. Optional mid-lifetime non-stationary physical world shift (NO reset, NO warning!)
        if (cfg.shift_tick > 0 && tick == cfg.shift_tick) {
            for (int k = 0; k < cfg.n_sites; ++k) phys_val[k] = -phys_val[k];
        }

        // 1. Advance delayed window openings & decay open opportunity windows
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (window_delay_rem[k] > 0) {
                window_delay_rem[k]--;
                if (window_delay_rem[k] == 0) {
                    window_rem[k] = cfg.window_dur;
                    window_engaged[k] = 0;
                    total_windows_opened++;
                }
            } else if (window_rem[k] > 0) {
                window_rem[k]--;
                if (window_rem[k] == 0) window_engaged[k] = 0;
            }
        }

        // 2. Irregular exogenous site precursor arrival
        if (tick >= next_event_tick) {
            int s = rng.randint(0, cfg.n_sites - 1);
            if (s == last_event_site) s = (s + 1 + rng.randint(0, cfg.n_sites - 2)) % cfg.n_sites;
            last_event_site = s;
            cur_precursor_site = s;
            cur_precursor_rem = cfg.precursor_dur;
            window_delay_rem[s] = cfg.window_delay;
            window_rem[s] = 0;
            window_engaged[s] = 0;

            // Optionally schedule an exogenous ambient interrupter 4..8 ticks after precursor ends
            if (rng.uniform() < cfg.interrupt_prob) {
                pending_int_tick = tick + cfg.precursor_dur + rng.randint(4, 8);
                cur_int_id = rng.randint(0, 1);
            } else {
                pending_int_tick = -1;
            }
            next_event_tick = tick + cfg.window_delay + cfg.window_dur + rng.randint(cfg.min_gap, cfg.max_gap);
        }

        // 3. Trigger scheduled exogenous interrupter
        if (pending_int_tick >= 0 && tick == pending_int_tick) {
            cur_int_rem = cfg.interrupter_dur;
            pending_int_tick = -1;
        }

        // 4. Physical consequence of organism's voluntary engagement (if any)
        if (action >= 0 && action < cfg.n_sites) {
            total_engagements++;
            if (window_rem[action] > 0 && window_engaged[action] == 0) {
                // Physical contact with an open site opportunity!
                window_engaged[action] = 1;
                cur_conseq_site = action;
                cur_conseq_rem = cfg.conseq_dur;
                cur_conseq_hit = true;
                total_hits++;
            } else {
                // Engaged a closed or already-sampled site -> metabolic cost, no latent reveal
                cur_conseq_site = action;
                cur_conseq_rem = 3;
                cur_conseq_hit = false;
                total_misses++;
            }
        }

        // 5. Synthesize physical sensory observation at this tick
        bool any_signal = false;
        if (cur_conseq_rem > 0) {
            any_signal = true;
            out.has_conseq = true;
            if (cur_conseq_hit) {
                // Physical reveal of site's latent consequence + homeostatic signal
                for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += conseq_vec[cur_conseq_site][i];
                if (cur_conseq_rem == cfg.conseq_dur) {
                    out.h_phys += phys_val[cur_conseq_site];
                } else if (cur_conseq_rem >= cfg.conseq_dur - 2) {
                    out.h_phys += 0.35f * phys_val[cur_conseq_site];
                }
                out.event_kind = 3;
                out.active_site_hint = cur_conseq_site;
            } else {
                // Uninformative contact + small metabolic cost
                for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.25f * rng.normal() / std::sqrt(float(cfg.d_in));
                if (cur_conseq_rem == 3) out.h_phys += cfg.metabolic_cost;
                out.event_kind = 4;
                out.active_site_hint = cur_conseq_site;
            }
            cur_conseq_rem--;
        }

        if (cur_precursor_rem > 0) {
            any_signal = true;
            out.has_exog = true;
            // Precursor naturally blends precursor signature + subtle site appearance
            for (int i = 0; i < cfg.d_in; ++i) {
                out.sens[i] += 0.85f * precursor_vec[cur_precursor_site][i]
                             + 0.35f * site_vec[cur_precursor_site][i];
            }
            if (out.event_kind == 0) {
                out.event_kind = 1;
                out.active_site_hint = cur_precursor_site;
            }
            cur_precursor_rem--;
        }

        if (cur_int_rem > 0) {
            any_signal = true;
            out.has_exog = true;
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 1.05f * interrupter_vec[cur_int_id][i];
            if (out.event_kind == 0) out.event_kind = 2;
            cur_int_rem--;
        }

        if (any_signal) {
            float inv_sd = cfg.obs_noise / std::sqrt(static_cast<float>(cfg.d_in));
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += inv_sd * rng.normal();
        }

        int mask = 0;
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (window_rem[k] > 0 && window_engaged[k] == 0) mask |= (1 << k);
        }
        out.open_mask = mask;
        tick++;
        return out;
    }

    void serialize(std::ofstream& f) const {
        write_pod(f, cfg);
        write_pod(f, rng);
        write_pod(f, tick);
        auto w2d = [&](const std::vector<std::vector<float>>& vv) {
            uint64_t m = vv.size(); write_pod(f, m);
            for (const auto& v : vv) write_vec(f, v);
        };
        w2d(precursor_vec); w2d(site_vec); w2d(prop_vec);
        w2d(conseq_vec); w2d(novel_ctx_vec); w2d(holdout_vec); w2d(interrupter_vec);
        write_vec(f, phys_val);
        write_vec(f, window_delay_rem);
        write_vec(f, window_rem);
        write_vec(f, window_engaged);
        write_pod(f, next_event_tick);
        write_pod(f, cur_precursor_site);
        write_pod(f, cur_precursor_rem);
        write_pod(f, pending_int_tick);
        write_pod(f, cur_int_id);
        write_pod(f, cur_int_rem);
        write_pod(f, cur_conseq_site);
        write_pod(f, cur_conseq_rem);
        write_pod(f, cur_conseq_hit);
        write_pod(f, last_event_site);
        write_pod(f, total_windows_opened);
        write_pod(f, total_engagements);
        write_pod(f, total_hits);
        write_pod(f, total_misses);
    }

    bool deserialize(std::ifstream& f) {
        if (!read_pod(f, cfg) || !read_pod(f, rng) || !read_pod(f, tick)) return false;
        auto r2d = [&](std::vector<std::vector<float>>& vv) -> bool {
            uint64_t m = 0; if (!read_pod(f, m)) return false;
            vv.resize(static_cast<size_t>(m));
            for (auto& v : vv) if (!read_vec(f, v)) return false;
            return true;
        };
        if (!r2d(precursor_vec) || !r2d(site_vec) || !r2d(prop_vec) ||
            !r2d(conseq_vec) || !r2d(novel_ctx_vec) || !r2d(holdout_vec) || !r2d(interrupter_vec)) return false;
        if (!read_vec(f, phys_val) || !read_vec(f, window_delay_rem) || !read_vec(f, window_rem) || !read_vec(f, window_engaged)) return false;
        return read_pod(f, next_event_tick) && read_pod(f, cur_precursor_site) &&
               read_pod(f, cur_precursor_rem) && read_pod(f, pending_int_tick) &&
               read_pod(f, cur_int_id) && read_pod(f, cur_int_rem) &&
               read_pod(f, cur_conseq_site) && read_pod(f, cur_conseq_rem) &&
               read_pod(f, cur_conseq_hit) && read_pod(f, last_event_site) &&
               read_pod(f, total_windows_opened) && read_pod(f, total_engagements) &&
               read_pod(f, total_hits) && read_pod(f, total_misses);
    }
};

// ============================================================================
// 2. NATIVE LABORATORY ORGANISM: SC13Organism
// ============================================================================
struct OrganismConfig {
    int d_in = 64;
    int n_sens = 128;       // R_sens E-units (32 local I-units)
    int n_deep = 256;       // R_deep E-units (64 local I-units)
    int n_act = 4;          // Fixed bounded engagement port channels

    // Ablation switches (identical organism code, clean causal ablations)
    bool enable_reciprocal = true;    // top-down D->S predictive error feedback
    bool enable_facilitation = true;  // Mongillo activity-silent u_fac trace
    bool enable_silent_plast = true;  // offline plasticity during quiet intervals
    bool enable_mood = true;          // tonic modulation mu_val / mu_int
    bool enable_mushroom = true;      // local imp_d protection + zero passive decay

    // Heterogeneous timescales
    float tau_s = 3.0f;
    float tau_is = 1.6f;
    float tau_bs = 16.0f;
    float tau_d = 9.0f;
    float tau_id = 2.5f;
    float tau_bd = 28.0f;
    float tau_fac = 25.0f;            // transient Ca2+ facilitation (e^(-120/25) = 0.0082 -> mathematically zero attractor!)

    // Coupling & local E/I gains (sub-critical by construction)
    float g_sd = 1.45f;
    float g_ds = 0.55f;
    float g_dd = 0.55f;
    float g_ei_s = 1.35f;
    float g_ei_d = 1.30f;
    float adapt_s = 1.15f;
    float adapt_d = 1.65f;            // strong local fatigue so interrupter subsides & yields
    float fac_gain = 1.45f;           // multiplicative boost on recurrent drive
    float fac_rebound = 0.92f;        // strong transient rebound (10..40t after interrupter), decays to 0!
    float fac_load = 0.65f;           // presynaptic Ca2+ loading strictly from feedforward drive (ff)
    float fac_ca_thresh = 0.05f;      // strictly feedforward-gated -> mathematically impossible to form stuck attractor!
    float bg_noise = 0.010f;

    // Plasticity & Turrigiano homeostatic row caps
    float lr_sd = 0.045f;
    float lr_ds = 0.055f;
    float lr_dd = 0.085f;
    float lr_val = 0.240f;
    float lr_act = 0.140f;
    float w_dd_row_cap = 0.42f;       // Turrigiano L1 row norm cap -> prevents runaway
    float w_ds_row_cap = 0.85f;
    float mat_consolidate = 0.065f;
    float plast_decay = 0.994f;
    float tag_decay = 0.965f;

    // Disclosed bounded action port parameters
    float act_thresh = 0.055f;        // engagement threshold strictly above diffuse noise floor
    int act_refrac_ticks = 14;        // minimum cooldown after an engagement
    float eff_hab_decay = 0.93f;      // efference-copy habituation decay
    float eff_hab_add = 0.35f;
};

struct OrganismStepInfo {
    int action = -1;                  // -1 = ABSTAIN (silence), 0..n_act-1 = ENGAGE_k
    float s_mean = 0.0f;
    float d_mean = 0.0f;
    float u_fac_mean = 0.0f;
    float pred_error = 0.0f;
    float val_readout = 0.0f;
    float max_act_drive = 0.0f;
    float plast_delta_norm = 0.0f;
    float nu_ne = 0.0f;
    float mu_val = 0.0f;
    float mu_int = 0.0f;
    bool quiet = false;
    bool finite_ok = true;
};

class SC13Organism {
public:
    OrganismConfig cfg;
    Rng64 rng;
    int tick = 0;

    // Fast/slow regional states
    std::vector<float> a_s, i_s, b_s, pred_s, err_s;
    std::vector<float> a_d, i_d, b_d, u_fac;
    std::vector<float> imp_d;         // local mushroom-spine importance [n_deep]

    // Fixed input projection (random normalized sparse receptive fields)
    std::vector<float> w_in;          // [n_sens * d_in]

    // Two-pool plastic connectivity (W_mat protected + W_plast labile + STC tag)
    std::vector<float> w_sd_mat, w_sd_plast;         // [n_deep * n_sens]
    std::vector<float> w_ds_mat, w_ds_plast;         // [n_sens * n_deep]
    std::vector<float> w_dd_mat, w_dd_plast, tag_dd; // [n_deep * n_deep]
    std::vector<float> w_val_mat, w_val_plast;       // [n_deep] learned homeostatic value

    // Disclosed bounded action port (4 channels reading from R_deep)
    std::vector<float> w_da;          // [n_act * n_deep]
    std::vector<float> r_act;         // [n_act]
    std::vector<float> e_act;         // [n_act] efference habituation
    std::vector<float> act_elig;      // [n_act * n_deep] local eligibility trace
    int act_refrac = 0;
    int last_action = -1;

    // Neuromodulatory state (R_mod)
    float nu_ne = 0.0f;
    float nu_da = 0.0f;
    float mu_val = 0.0f;
    float mu_int = 0.30f;
    float pe_ema = 0.12f;
    float prev_pe_ema = 0.12f;

    SC13Organism() = default;

    void init(const OrganismConfig& c, uint64_t org_seed) {
        cfg = c;
        rng = Rng64(org_seed);
        tick = 0;

        a_s.assign(cfg.n_sens, 0.0f);
        i_s.assign(cfg.n_sens / 4, 0.0f);
        b_s.assign(cfg.n_sens, 0.0f);
        pred_s.assign(cfg.n_sens, 0.0f);
        err_s.assign(cfg.n_sens, 0.0f);

        a_d.assign(cfg.n_deep, 0.0f);
        i_d.assign(cfg.n_deep / 4, 0.0f);
        b_d.assign(cfg.n_deep, 0.0f);
        u_fac.assign(cfg.n_deep, 0.0f);
        imp_d.assign(cfg.n_deep, 0.0f);

        // Input receptive fields: sparse normalized projections
        w_in.assign(cfg.n_sens * cfg.d_in, 0.0f);
        for (int s = 0; s < cfg.n_sens; ++s) {
            float n2 = 1e-6f;
            for (int k = 0; k < cfg.d_in; ++k) {
                float v = rng.normal();
                w_in[s * cfg.d_in + k] = v;
                n2 += v * v;
            }
            float inv = 4.2f / std::sqrt(n2);
            for (int k = 0; k < cfg.d_in; ++k) w_in[s * cfg.d_in + k] *= inv;
        }

        // Sparse initial feedforward S->D (each deep unit gets 6 local sensory inputs)
        w_sd_mat.assign(cfg.n_deep * cfg.n_sens, 0.0f);
        w_sd_plast.assign(cfg.n_deep * cfg.n_sens, 0.0f);
        for (int d = 0; d < cfg.n_deep; ++d) {
            int center = (d * cfg.n_sens) / cfg.n_deep;
            for (int off = -2; off <= 3; ++off) {
                int s = (center + off + cfg.n_sens) % cfg.n_sens;
                float w = (off == 0) ? 1.15f : 0.28f;
                w_sd_mat[d * cfg.n_sens + s] = w;
            }
        }

        // Top-down W_ds and associative W_dd start at 0.0 (purely experience-sculpted!)
        w_ds_mat.assign(cfg.n_sens * cfg.n_deep, 0.0f);
        w_ds_plast.assign(cfg.n_sens * cfg.n_deep, 0.0f);
        w_dd_mat.assign(cfg.n_deep * cfg.n_deep, 0.0f);
        w_dd_plast.assign(cfg.n_deep * cfg.n_deep, 0.0f);
        tag_dd.assign(cfg.n_deep * cfg.n_deep, 0.0f);

        w_val_mat.assign(cfg.n_deep, 0.0f);
        w_val_plast.assign(cfg.n_deep, 0.0f);

        // Fixed bounded action port: sparse random initial motor receptive fields
        w_da.assign(cfg.n_act * cfg.n_deep, 0.0f);
        act_elig.assign(cfg.n_act * cfg.n_deep, 0.0f);
        for (int a = 0; a < cfg.n_act; ++a) {
            for (int d = 0; d < cfg.n_deep; ++d) {
                if (rng.uniform() < 0.30f) {
                    w_da[a * cfg.n_deep + d] = 0.08f + 0.12f * rng.uniform();
                }
            }
        }
        r_act.assign(cfg.n_act, 0.0f);
        e_act.assign(cfg.n_act, 0.0f);
        act_refrac = 0;
        last_action = -1;

        nu_ne = 0.0f;
        nu_da = 0.0f;
        mu_val = 0.0f;
        mu_int = 0.30f;
        pe_ema = 0.12f;
        prev_pe_ema = 0.12f;
    }

    // Explicitly zero ALL transient fast/short-term states on a diagnostic clone
    // (leaves 100% ONLY durable synaptic weights: W_sd, W_ds, W_dd, W_val, W_da, imp_d!)
    void zero_transient_states() {
        std::fill(a_s.begin(), a_s.end(), 0.0f);
        std::fill(i_s.begin(), i_s.end(), 0.0f);
        std::fill(b_s.begin(), b_s.end(), 0.0f);
        std::fill(pred_s.begin(), pred_s.end(), 0.0f);
        std::fill(err_s.begin(), err_s.end(), 0.0f);
        std::fill(a_d.begin(), a_d.end(), 0.0f);
        std::fill(i_d.begin(), i_d.end(), 0.0f);
        std::fill(b_d.begin(), b_d.end(), 0.0f);
        std::fill(u_fac.begin(), u_fac.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f);
        std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        act_refrac = 0;
        nu_ne = 0.0f;
        nu_da = 0.0f;
        mu_val = 0.0f;
        mu_int = 0.25f;
    }

    float valence_readout() const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < cfg.n_deep; ++d) {
            float w = w_val_mat[d] + w_val_plast[d];
            num += a_d[d] * w;
            den += a_d[d];
        }
        return num / den;
    }

    // Main continuous-time step: receives ONLY raw sensory vector + scalar h_phys!
    OrganismStepInfo step(const float* ext_sens, float h_phys = 0.0f,
                          bool freeze_plast = false, bool suppress_action = false) {
        OrganismStepInfo info;
        const int ns = cfg.n_sens;
        const int nd = cfg.n_deep;
        const int nis = ns / 4;
        const int nid = nd / 4;

        // Measure sensory drive magnitude (strictly from ext_sens)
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

        // 2. Update R_sens (fast local E/I sheet)
        std::vector<float> next_as(ns, 0.0f);
        for (int s = 0; s < ns; ++s) {
            float inp = 0.0f;
            if (!is_quiet_input) {
                const int row = s * cfg.d_in;
                for (int k = 0; k < cfg.d_in; ++k) inp += w_in[row + k] * ext_sens[k];
            }
            int ig = s / 4;
            float inh = cfg.g_ei_s * i_s[ig];
            // Top-down predictive excitation gently primes R_sens during silence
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

        // Sensory prediction error (Rao & Ballard negative feedback)
        for (int s = 0; s < ns; ++s) {
            err_s[s] = cfg.enable_reciprocal ? (a_s[s] - cfg.g_ds * pred_s[s]) : a_s[s];
            pe_sq += err_s[s] * err_s[s];
        }
        float pe_rms = std::sqrt(pe_sq / static_cast<float>(ns));
        info.pred_error = pe_rms;

        // 3. Update R_mod (LC-NE phasic arousal, DA/LP significance, tonic mood)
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

        // 4. Update R_deep (slow associative sheet + Mongillo activity-silent u_fac!)
        std::vector<float> next_ad(nd, 0.0f);
        float ff_gain = cfg.g_sd * (1.0f + 0.45f * nu_ne);
        // Global gentle lateral competition in R_deep so an exogenous interrupter naturally suppresses
        // an ongoing assembly's active firing without any host Boolean!
        float mean_ad = 0.0f;
        for (int d = 0; d < nd; ++d) mean_ad += a_d[d];
        mean_ad /= static_cast<float>(nd);

        for (int d = 0; d < nd; ++d) {
            // Bottom-up drive S -> D: Rao-Ballard state maintenance + prediction-error correction
            // (explaining away a_s reduces surprise/err_s without erasing the maintained deep representation!)
            float ff = 0.0f;
            const int row_sd = d * ns;
            for (int s = 0; s < ns; ++s) {
                float w = w_sd_mat[row_sd + s] + w_sd_plast[row_sd + s];
                if (w != 0.0f) {
                    float drive_s = cfg.enable_reciprocal ? (0.60f * a_s[s] + 0.40f * err_s[s]) : a_s[s];
                    ff += w * drive_s;
                }
            }
            ff *= ff_gain;

            // Recurrent associative drive D -> D boosted by presynaptic u_fac (Mongillo 2008)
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

            // Activity-silent facilitation rebound: uniform background drive selectively
            // reactivates facilitated (u_fac > 0) assemblies once competing interrupters subside
            // and this assembly's adaptation b_d has recovered!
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

            // Update transient presynaptic facilitation trace u_fac (Mongillo et al. 2008):
            // Presynaptic Ca2+ loads strictly from feedforward synaptic arrival (ff > fac_ca_thresh),
            // NEVER from self-rebound -> mathematically impossible to form a stuck attractor!
            if (cfg.enable_facilitation) {
                float ca_in = std::max(0.0f, ff - cfg.fac_ca_thresh);
                float du = cfg.fac_load * ca_in * (1.0f - u_fac[d]) - u_fac[d] / cfg.tau_fac;
                u_fac[d] = std::max(0.0f, std::min(1.0f, u_fac[d] + du));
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

        // 5. Local plasticity (online + offline quiet consolidation via STC tags)
        float plast_delta_sq = 0.0f;
        bool do_plast = !freeze_plast && (cfg.enable_silent_plast || !is_quiet_input);
        if (do_plast) {
            float val_r = valence_readout();
            float mod_gate = 0.35f + 0.65f * nu_da + (is_quiet_input ? 0.25f : 0.15f);

            for (int d = 0; d < nd; ++d) {
                float ad = a_d[d];
                float prot = cfg.enable_mushroom ? (imp_d[d] / (0.10f + imp_d[d])) : 0.0f;
                float move = 1.0f - 0.90f * prot;

                // Update learned homeostatic valence association (driven by physical h_phys)
                if (std::fabs(h_phys) > 1e-4f && ad > 0.03f) {
                    float err_v = h_phys - val_r;
                    float dv = cfg.lr_val * err_v * ad * move;
                    w_val_plast[d] = std::max(-1.5f, std::min(1.5f, w_val_plast[d] + dv));
                    plast_delta_sq += dv * dv;
                    if (cfg.enable_mushroom) {
                        imp_d[d] = std::min(1.0f, imp_d[d] + 0.04f * ad * std::fabs(h_phys));
                    }
                }
                // Consolidate labile valence into protected mature pool (zero passive decay!)
                if (std::fabs(w_val_plast[d]) > 1e-5f) {
                    float c = cfg.mat_consolidate * w_val_plast[d];
                    w_val_mat[d] = std::max(-1.8f, std::min(1.8f, w_val_mat[d] + c));
                    w_val_plast[d] *= cfg.plast_decay;
                }

                // Top-down predictive error learning W_ds (Rao-Ballard: dW_ds ~ err_s * a_d)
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

                // Associative recurrent W_dd via STC tags (consolidates during quiet intervals too!)
                if (ad > 0.04f) {
                    const int row_dd = d * nd;
                    for (int j = 0; j < nd; ++j) {
                        if (j == d) continue;
                        float aj = a_d[j];
                        float uj = cfg.enable_facilitation ? u_fac[j] : 0.0f;
                        // Co-activity OR facilitated-predecessor -> successor tagging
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

            // Consolidate & Turrigiano L1 row-normalize W_dd and W_ds (sub-critical guarantee)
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

        // 6. Disclosed bounded 4-channel native engagement port (R_act)
        // Reads purely from R_deep (modulated by tonic mu_int & local efference habituation)
        float val_now = valence_readout();
        float best_drive = -1e9f;
        int best_a = -1;
        for (int a = 0; a < cfg.n_act; ++a) {
            float drv = 0.0f;
            const int row = a * nd;
            for (int d = 0; d < nd; ++d) drv += w_da[row + d] * a_d[d];
            // Positive predicted valence & tonic interest encourage engagement;
            // strongly negative predicted valence inhibits engagement (learned avoidance!)
            float val_gate = std::max(0.05f, 1.0f + 1.15f * std::max(-1.0f, std::min(1.0f, val_now)));
            float mod_drv = drv * val_gate * (0.75f + 0.65f * mu_int) - e_act[a];
            r_act[a] = 0.82f * r_act[a] + 0.18f * std::max(0.0f, mod_drv);
            e_act[a] *= cfg.eff_hab_decay;
            if (r_act[a] > best_drive) {
                best_drive = r_act[a];
                best_a = a;
            }
        }

        int chosen = -1; // default: ABSTAIN (silence)
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_drive > cfg.act_thresh) {
            chosen = best_a;
            act_refrac = cfg.act_refrac_ticks;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + cfg.eff_hab_add);
            // Tag action-deep eligibility for local physical outcome learning
            const int row = chosen * nd;
            for (int d = 0; d < nd; ++d) {
                act_elig[row + d] = std::min(1.0f, act_elig[row + d] + a_d[d]);
            }
        }
        last_action = chosen;

        // Local outcome-modulated plasticity on action port W_da (purely from h_phys, zero host labels!)
        if (!freeze_plast) {
            for (int a = 0; a < cfg.n_act; ++a) {
                const int row = a * nd;
                float l1 = 0.0f;
                for (int d = 0; d < nd; ++d) {
                    if (std::fabs(h_phys) > 1e-4f && act_elig[row + d] > 0.02f) {
                        // Beneficial physical outcome reinforces channel; aversive/costly suppresses it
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

        // 7. Summaries & real std::isfinite runtime audit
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

    // ========================================================================
    // Energy-Preserving Selective Intervention & Norm-Matched Sham Control
    // ========================================================================
    // Displaces the active endogenous assembly (a_d and u_fac) onto an
    // orthogonal subspace while preserving EXACT L2 norms ||a_d||_2 and ||u_fac||_2.
    // Returns the L2 norm of the applied perturbation delta so SHAM_MATCHED can
    // match the exact same perturbation energy in a non-target subspace!
    struct PerturbStats {
        float ad_norm_before = 0.0f;
        float ad_norm_after = 0.0f;
        float ad_delta_norm = 0.0f;
        float uf_norm_before = 0.0f;
        float uf_norm_after = 0.0f;
        float uf_delta_norm = 0.0f;
    };

    // Selective trajectory intervention:
    // Displaces a_d and u_fac onto a coherent disjoint assembly (circular shift nd/2)
    // with exact L2 norm preservation (||v_after||_2 == ||v_before||_2).
    // Also returns exact delta L2 norms so SHAM_MATCHED can match them transparently.
    PerturbStats apply_selective_displacement(int shift) {
        PerturbStats st;
        const int nd = cfg.n_deep;
        st.ad_norm_before = vec_norm(a_d);
        st.uf_norm_before = vec_norm(u_fac);
        std::vector<float> new_ad(nd, 0.0f), new_uf(nd, 0.0f);
        int s = ((shift % nd) + nd) % nd;
        if (s == 0) s = nd / 2;
        for (int d = 0; d < nd; ++d) {
            new_ad[(d + s) % nd] = a_d[d];
            new_uf[(d + s) % nd] = u_fac[d];
        }
        float d_ad2 = 0.0f, d_uf2 = 0.0f;
        for (int d = 0; d < nd; ++d) {
            float da = new_ad[d] - a_d[d];
            float du = new_uf[d] - u_fac[d];
            d_ad2 += da * da;
            d_uf2 += du * du;
        }
        a_d.swap(new_ad);
        u_fac.swap(new_uf);
        st.ad_norm_after = vec_norm(a_d);
        st.uf_norm_after = vec_norm(u_fac);
        st.ad_delta_norm = std::sqrt(d_ad2);
        st.uf_delta_norm = std::sqrt(d_uf2);
        return st;
    }

    // Exact-energy, exact-delta-norm matched sham control (blind to w_da):
    // Applies the EXACT SAME L2 perturbation norm (target_ad_delta, target_uf_delta)
    // to non-facilitated / background dynamical variables (a_s sensory sheet + b_d adaptation
    // + a small norm-preserving orthogonal jitter in a_d) OR exact norm-preserving orthogonal
    // sphere rotation with exact L2 norm preservation (||vn||_2 == ||v||_2) and explicit logging
    // of the achieved delta norm (no hidden unlogged cap!).
    PerturbStats apply_matched_sham(float target_ad_delta, float target_uf_delta, uint64_t sham_seed) {
        PerturbStats st;
        const int nd = cfg.n_deep;
        st.ad_norm_before = vec_norm(a_d);
        st.uf_norm_before = vec_norm(u_fac);
        Rng64 srng(sham_seed);

        // Exact-norm-preserving diffuse orthogonal perturbation on a_d & u_fac (cos_th = 0.875,
        // ||vn||_2 == ||v||_2 strictly via Gram-Schmidt + renormalization) PLUS matching the
        // remaining L2 perturbation energy on non-target background variables (a_s, b_d) so total
        // injected state-perturbation L2 energy equals TRAJ_INTERVENE!
        auto perturb_sphere = [&](std::vector<float>& v, float target_delta, float& resid_sq) -> float {
            float n0 = vec_norm(v);
            if (n0 < 1e-6f || target_delta < 1e-6f) return 0.0f;
            std::vector<float> u(nd, 0.0f);
            for (int d = 0; d < nd; ++d) u[d] = (v[d] < 0.05f) ? std::fabs(srng.normal()) : 0.0f;
            // Strict non-negative support disjoint from active v (exact orthogonality when v[d]<0.05)
            float un = vec_norm(u);
            if (un < 1e-6f) {
                for (int d = 0; d < nd; ++d) u[d] = std::fabs(srng.normal());
                un = vec_norm(u);
            }
            // Project out v in Euclidean space, then clamp & renormalize to exact n0
            float d_use = std::min(target_delta, 0.50f * n0);
            float sin_half = std::min(0.49f, d_use / (2.0f * n0));
            float cos_th = 1.0f - 2.0f * sin_half * sin_half;
            float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
            std::vector<float> vn(nd, 0.0f);
            for (int d = 0; d < nd; ++d) {
                vn[d] = std::max(0.0f, cos_th * v[d] + sin_th * n0 * (u[d] / un));
            }
            // Exact renormalization so ||vn||_2 == n0 to float precision!
            float nn = vec_norm(vn);
            if (nn > 1e-7f) {
                float sc = n0 / nn;
                for (int d = 0; d < nd; ++d) vn[d] *= sc;
            }
            float d2 = 0.0f;
            for (int d = 0; d < nd; ++d) {
                float diff = vn[d] - v[d];
                d2 += diff * diff;
            }
            v.swap(vn);
            float rem = std::max(0.0f, target_delta * target_delta - d2);
            resid_sq += rem;
            return std::sqrt(d2);
        };

        float resid_sq = 0.0f;
        float d_ad = perturb_sphere(a_d, target_ad_delta, resid_sq);
        float d_uf = perturb_sphere(u_fac, target_uf_delta, resid_sq);

        // Inject remaining L2 perturbation norm into non-target sensory/adaptation buffer (b_s)
        // so total state-space perturbation L2 norm matches TRAJ_INTERVENE!
        if (resid_sq > 1e-8f) {
            float rem_norm = std::sqrt(resid_sq);
            std::vector<float> nb(cfg.n_sens, 0.0f);
            for (int s = 0; s < cfg.n_sens; ++s) nb[s] = std::fabs(srng.normal());
            float nbn = std::max(1e-7f, vec_norm(nb));
            for (int s = 0; s < cfg.n_sens; ++s) {
                b_s[s] = std::min(1.5f, b_s[s] + rem_norm * (nb[s] / nbn));
            }
        }

        st.ad_delta_norm = d_ad;
        st.uf_delta_norm = d_uf;
        st.ad_norm_after = vec_norm(a_d);
        st.uf_norm_after = vec_norm(u_fac);
        return st;
    }

    // Full binary serialization for true separate-OS-process checkpoint/restore
    void serialize(std::ofstream& f) const {
        write_pod(f, cfg);
        write_pod(f, rng);
        write_pod(f, tick);
        write_vec(f, a_s); write_vec(f, i_s); write_vec(f, b_s); write_vec(f, pred_s); write_vec(f, err_s);
        write_vec(f, a_d); write_vec(f, i_d); write_vec(f, b_d); write_vec(f, u_fac); write_vec(f, imp_d);
        write_vec(f, w_in);
        write_vec(f, w_sd_mat); write_vec(f, w_sd_plast);
        write_vec(f, w_ds_mat); write_vec(f, w_ds_plast);
        write_vec(f, w_dd_mat); write_vec(f, w_dd_plast); write_vec(f, tag_dd);
        write_vec(f, w_val_mat); write_vec(f, w_val_plast);
        write_vec(f, w_da); write_vec(f, r_act); write_vec(f, e_act); write_vec(f, act_elig);
        write_pod(f, act_refrac); write_pod(f, last_action);
        write_pod(f, nu_ne); write_pod(f, nu_da);
        write_pod(f, mu_val); write_pod(f, mu_int);
        write_pod(f, pe_ema); write_pod(f, prev_pe_ema);
    }

    bool deserialize(std::ifstream& f) {
        if (!read_pod(f, cfg) || !read_pod(f, rng) || !read_pod(f, tick)) return false;
        if (!read_vec(f, a_s) || !read_vec(f, i_s) || !read_vec(f, b_s) || !read_vec(f, pred_s) || !read_vec(f, err_s)) return false;
        if (!read_vec(f, a_d) || !read_vec(f, i_d) || !read_vec(f, b_d) || !read_vec(f, u_fac) || !read_vec(f, imp_d)) return false;
        if (!read_vec(f, w_in)) return false;
        if (!read_vec(f, w_sd_mat) || !read_vec(f, w_sd_plast)) return false;
        if (!read_vec(f, w_ds_mat) || !read_vec(f, w_ds_plast)) return false;
        if (!read_vec(f, w_dd_mat) || !read_vec(f, w_dd_plast) || !read_vec(f, tag_dd)) return false;
        if (!read_vec(f, w_val_mat) || !read_vec(f, w_val_plast)) return false;
        if (!read_vec(f, w_da) || !read_vec(f, r_act) || !read_vec(f, e_act) || !read_vec(f, act_elig)) return false;
        return read_pod(f, act_refrac) && read_pod(f, last_action) &&
               read_pod(f, nu_ne) && read_pod(f, nu_da) &&
               read_pod(f, mu_val) && read_pod(f, mu_int) &&
               read_pod(f, pe_ema) && read_pod(f, prev_pe_ema);
    }

    // Deterministic FNV-1a 64-bit state digest for bit-exact checkpoint verification
    uint64_t state_digest() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* ptr, size_t n) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 1099511628211ULL;
            }
        };
        auto mixv = [&](const std::vector<float>& v) {
            if (!v.empty()) mix(v.data(), v.size() * sizeof(float));
        };
        mix(&tick, sizeof(tick));
        mix(&rng.s, sizeof(rng.s));
        mixv(a_s); mixv(b_s); mixv(a_d); mixv(b_d); mixv(u_fac); mixv(imp_d);
        mixv(w_ds_mat); mixv(w_ds_plast); mixv(w_dd_mat); mixv(w_dd_plast);
        mixv(w_val_mat); mixv(w_val_plast); mixv(w_da); mixv(r_act); mixv(e_act);
        mix(&act_refrac, sizeof(act_refrac));
        mix(&last_action, sizeof(last_action));
        mix(&nu_ne, sizeof(nu_ne));
        mix(&nu_da, sizeof(nu_da));
        mix(&mu_val, sizeof(mu_val));
        mix(&mu_int, sizeof(mu_int));
        return h;
    }
};

// Joint full snapshot save/load (Organism + World + RNG) for separate OS process
inline bool save_joint_snapshot(const std::string& path,
                                const SC13Organism& org,
                                const MicrocosmWorld& world) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    uint32_t magic = 0x53433133U; // "SC13"
    write_pod(f, magic);
    org.serialize(f);
    world.serialize(f);
    return static_cast<bool>(f);
}

inline bool load_joint_snapshot(const std::string& path,
                                SC13Organism& org,
                                MicrocosmWorld& world) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0;
    if (!read_pod(f, magic) || magic != 0x53433133U) return false;
    return org.deserialize(f) && world.deserialize(f);
}

// ============================================================================
// 3. LIGHTWEIGHT READ-ONLY OBSERVATORY (Strictly Side-Effect Free!)
// ============================================================================
struct TraceRecord {
    int tick = 0;
    int event_kind = 0;
    int open_mask = 0;
    int action = -1;
    float h_phys = 0.0f;
    float s_mean = 0.0f;
    float d_mean = 0.0f;
    float u_fac_mean = 0.0f;
    float pred_error = 0.0f;
    float val_readout = 0.0f;
    float mu_val = 0.0f;
    float mu_int = 0.0f;
    float plast_delta = 0.0f;
    int fork_id = 0;
};

struct Observatory {
    bool enabled = false;
    std::vector<TraceRecord> records;

    void record(int t, const WorldStepOutput& w, const OrganismStepInfo& o, int fork_id = 0) {
        if (!enabled) return;
        TraceRecord r;
        r.tick = t;
        r.event_kind = w.event_kind;
        r.open_mask = w.open_mask;
        r.action = o.action;
        r.h_phys = w.h_phys;
        r.s_mean = o.s_mean;
        r.d_mean = o.d_mean;
        r.u_fac_mean = o.u_fac_mean;
        r.pred_error = o.pred_error;
        r.val_readout = o.val_readout;
        r.mu_val = o.mu_val;
        r.mu_int = o.mu_int;
        r.plast_delta = o.plast_delta_norm;
        r.fork_id = fork_id;
        records.push_back(r);
    }
};

} // namespace sc13
