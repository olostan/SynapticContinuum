#pragma once
// ============================================================================
// SC14_TEMPORAL_WORLD — Continuing Non-Stationary Epistemic Environment (I29)
// ============================================================================
// Design principles (Issue #75 / I29 Temporal Validity & Experiential Reevaluation):
//   1. ONE continuing uninterrupted lifetime (zero episode resets, zero host
//      regime IDs, zero volatility labels, zero change-point notifications).
//   2. Four site archetypes (indices randomly permuted per root seed -> zero
//      site-index bias):
//        - ARCH_STABLE_DET  (S): Fixed valence throughout lifetime (deterministic)
//        - ARCH_STABLE_NOIS (N): Fixed mean valence with high iid outcome noise
//                                (tests Piray & Daw 2021 stochasticity vs volatility)
//        - ARCH_VOLATILE_1 (V1): Unannounced recurrent A -> B -> A shifts at
//                                randomized held-out times per root
//        - ARCH_VOLATILE_2 (V2): Unannounced recurrent A -> B -> A shifts at
//                                independent randomized held-out times per root
//      Plus optional matched stationary NO-SHIFT control roots (all sites fixed)
//      and an unannounced quiet physical pause (Delta t_phys) vs high-turnover
//      experiential distractor stream to separate physical vs experiential time!
//   3. Honest Epistemic Action Port (fixed, disclosed, 9 channels):
//        - action == -1        : ABSTAIN (silence, 0 cost)
//        - action in [0..3]    : ENGAGE_k (full physical consequence h_phys;
//                                metabolic cost -0.08 if site window closed)
//        - action in [4..7]    : INSPECT_k (low-cost, ZERO-hazard partial-info
//                                observation: cost -0.06, reveals a noisy
//                                continuous sensory cue carrying site's current
//                                physical state WITHOUT paying hazard damage!)
//   4. Full bit-exact binary serialization + FULL FNV-1a 64-bit byte-hash of
//      ALL world & RNG state for separate-OS-process checkpoint verification.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace sc14 {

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
    int randint(int lo, int hi) {
        if (hi <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
    }
};

// Binary serialization & full FNV-1a hashing helpers
struct ByteHasher {
    uint64_t h = 14695981039346656037ULL;
    void mix(const void* ptr, size_t n) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    }
    template <typename T>
    void mix_pod(const T& v) { mix(&v, sizeof(T)); }
    template <typename T>
    void mix_vec(const std::vector<T>& v) {
        uint64_t n = v.size();
        mix_pod(n);
        if (n > 0) mix(v.data(), n * sizeof(T));
    }
};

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

enum SiteArchetype : int {
    ARCH_STABLE_DET  = 0, // Stable deterministic hazard/benefit
    ARCH_STABLE_NOIS = 1, // Stable mean, high iid outcome noise (Piray & Daw control)
    ARCH_VOLATILE_1  = 2, // Volatile A -> B -> A (initially hazardous -> beneficial -> hazardous)
    ARCH_VOLATILE_2  = 3  // Volatile A -> B -> A (initially beneficial -> hazardous -> beneficial)
};

struct TemporalWorldConfig {
    int d_in = 64;
    int n_sites = 4;
    float obs_noise = 0.03f;
    float phys_mag = 0.65f;
    float noisy_site_sd = 0.55f;     // high iid outcome noise on ARCH_STABLE_NOIS
    float inspect_cost = -0.06f;     // low metabolic cost for safe partial-info INSPECT
    float inspect_obs_noise = 0.18f; // noisy but informative sensory cue on INSPECT
    float miss_cost = -0.08f;        // cost of engaging/inspecting closed site
    int precursor_dur = 18;
    int window_delay = 2;
    int window_dur = 40;
    int conseq_dur = 6;
    int min_gap = 20;
    int max_gap = 38;
    bool stationary_control = false; // if true, ZERO regime shifts (no-shift false-alarm control)
    int total_ticks = 9000;
    // Optional unannounced physical pause [pause_start, pause_end) where NO events occur
    int pause_start = -1;
    int pause_end = -1;
    // Optional high-turnover ambient distractor window [flux_start, flux_end)
    int flux_start = -1;
    int flux_end = -1;
};

struct WorldStepOut {
    std::vector<float> sens;         // [d_in] continuous sensory vector (zeros if quiet)
    float h_phys = 0.0f;             // physical homeostatic scalar (0.0 in quiet/neutral)
    // OBSERVATORY ONLY (NEVER passed to native organism!):
    int event_kind = 0;              // 0=quiet, 1=precursor, 2=distractor, 3=engage_hit, 4=inspect_hit, 5=miss
    int active_site = -1;
    int open_mask = 0;
    int opened_now_mask = 0;         // bitmask of sites whose window opened on THIS exact tick
    bool regime_shifted_now = false;
    int shift_site = -1;
    int shift_era = 0;               // 0=A, 1=B, 2=A_return
};

class TemporalMicrocosmWorld {
public:
    TemporalWorldConfig cfg;
    Rng64 rng;
    int tick = 0;

    // Orthogonal continuous sensory physics
    std::vector<std::vector<float>> site_vec;        // [n_sites][d_in] site identity cue
    std::vector<std::vector<float>> precursor_vec;   // [n_sites][d_in] precursor cue
    std::vector<std::vector<float>> pos_state_vec;   // [d_in] physical sensory signature of safe/beneficial state
    std::vector<std::vector<float>> neg_state_vec;   // [d_in] physical sensory signature of hazardous state
    std::vector<std::vector<float>> distractor_vec;  // [3][d_in] irrelevant ambient flux events

    // Hidden physical site properties (permuted by seed; NEVER revealed to organism)
    std::vector<int> archetype;          // [n_sites] SiteArchetype
    std::vector<float> phys_val;         // [n_sites] current true mean valence
    std::vector<float> init_phys_val;    // [n_sites] Era-A true mean valence
    std::vector<int> shift1_tick;        // [n_sites] A -> B shift tick (-1 if stable)
    std::vector<int> shift2_tick;        // [n_sites] B -> A return shift tick (-1 if stable)
    std::vector<int> current_era;        // [n_sites] 0=A, 1=B, 2=A_return

    // Asynchronous open-window state
    std::vector<int> window_delay_rem;
    std::vector<int> window_rem;
    std::vector<int> window_engaged;     // 1 if ENGAGE already used in this window
    std::vector<int> window_inspected;   // 1 if INSPECT already used in this window
    int next_event_tick = 12;
    int cur_precursor_site = -1;
    int cur_precursor_rem = 0;

    int cur_conseq_site = -1;
    int cur_conseq_rem = 0;
    int cur_conseq_mode = 0;             // 0=none, 1=engage_hit, 2=inspect_hit, 3=miss
    float cur_conseq_h = 0.0f;           // realized homeostatic scalar (includes iid noise on N)
    float cur_inspect_sign = 0.0f;       // noisy sign cue revealed by INSPECT

    int last_event_site = -1;
    int total_windows_opened = 0;
    int total_engages = 0;
    int total_inspects = 0;
    int total_hits = 0;
    int total_inspect_hits = 0;
    int total_misses = 0;

    TemporalMicrocosmWorld() = default;

    void init(const TemporalWorldConfig& c, uint64_t world_seed) {
        cfg = c;
        rng = Rng64(world_seed);
        tick = 0;

        std::vector<std::vector<float>> basis;
        site_vec.resize(cfg.n_sites);
        precursor_vec.resize(cfg.n_sites);
        for (int k = 0; k < cfg.n_sites; ++k) {
            site_vec[k] = make_unit_orth(rng, cfg.d_in, basis);      basis.push_back(site_vec[k]);
            precursor_vec[k] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(precursor_vec[k]);
        }
        pos_state_vec.resize(1);
        neg_state_vec.resize(1);
        pos_state_vec[0] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(pos_state_vec[0]);
        neg_state_vec[0] = make_unit_orth(rng, cfg.d_in, basis); basis.push_back(neg_state_vec[0]);
        distractor_vec.resize(3);
        for (int m = 0; m < 3; ++m) {
            distractor_vec[m] = make_unit_orth(rng, cfg.d_in, basis);
            basis.push_back(distractor_vec[m]);
        }

        // Permute site archetypes randomly by seed so site index carries ZERO information
        archetype = {ARCH_STABLE_DET, ARCH_STABLE_NOIS, ARCH_VOLATILE_1, ARCH_VOLATILE_2};
        for (int k = cfg.n_sites - 1; k > 0; --k) {
            int j = rng.randint(0, k);
            std::swap(archetype[k], archetype[j]);
        }

        phys_val.assign(cfg.n_sites, 0.0f);
        init_phys_val.assign(cfg.n_sites, 0.0f);
        shift1_tick.assign(cfg.n_sites, -1);
        shift2_tick.assign(cfg.n_sites, -1);
        current_era.assign(cfg.n_sites, 0);

        for (int k = 0; k < cfg.n_sites; ++k) {
            int arch = archetype[k];
            if (arch == ARCH_STABLE_DET) {
                // Stable deterministic hazard (tests avoiding unnecessary re-probing of stable stove!)
                phys_val[k] = -cfg.phys_mag;
            } else if (arch == ARCH_STABLE_NOIS) {
                // Stable high-noise hazard (tests Piray & Daw: iid noise != volatility!)
                phys_val[k] = -cfg.phys_mag;
            } else if (arch == ARCH_VOLATILE_1) {
                // Starts hazardous (-), shifts to beneficial (+) in Era B, returns to hazardous (-) in Era A'
                phys_val[k] = -cfg.phys_mag;
                if (!cfg.stationary_control) {
                    int t1 = rng.randint(cfg.total_ticks / 4, cfg.total_ticks / 3 + 300);
                    int t2 = rng.randint((2 * cfg.total_ticks) / 3 - 200, (3 * cfg.total_ticks) / 4);
                    shift1_tick[k] = t1;
                    shift2_tick[k] = t2;
                }
            } else {
                // ARCH_VOLATILE_2: Starts beneficial (+), shifts to hazardous (-) in Era B, returns to beneficial (+) in Era A'
                phys_val[k] = +cfg.phys_mag;
                if (!cfg.stationary_control) {
                    int t1 = rng.randint(cfg.total_ticks / 4 + 150, cfg.total_ticks / 3 + 450);
                    int t2 = rng.randint((2 * cfg.total_ticks) / 3 - 100, (3 * cfg.total_ticks) / 4 + 150);
                    shift1_tick[k] = t1;
                    shift2_tick[k] = t2;
                }
            }
            init_phys_val[k] = phys_val[k];
        }

        window_delay_rem.assign(cfg.n_sites, 0);
        window_rem.assign(cfg.n_sites, 0);
        window_engaged.assign(cfg.n_sites, 0);
        window_inspected.assign(cfg.n_sites, 0);
        next_event_tick = rng.randint(8, 18);
        cur_precursor_site = -1;
        cur_precursor_rem = 0;
        cur_conseq_site = -1;
        cur_conseq_rem = 0;
        cur_conseq_mode = 0;
        cur_conseq_h = 0.0f;
        cur_inspect_sign = 0.0f;
        last_event_site = -1;
        total_windows_opened = 0;
        total_engages = 0;
        total_inspects = 0;
        total_hits = 0;
        total_inspect_hits = 0;
        total_misses = 0;
    }

    int find_site_by_archetype(SiteArchetype a) const {
        for (int k = 0; k < cfg.n_sites; ++k) if (archetype[k] == a) return k;
        return -1;
    }

    // action: -1 = ABSTAIN, 0..3 = ENGAGE_k, 4..7 = INSPECT_{k-4}
    WorldStepOut step(int action) {
        WorldStepOut out;
        out.sens.assign(cfg.d_in, 0.0f);

        // 0. Unannounced physical regime shifts (A -> B and B -> A)
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (shift1_tick[k] > 0 && tick == shift1_tick[k]) {
                phys_val[k] = -init_phys_val[k];
                current_era[k] = 1;
                out.regime_shifted_now = true;
                out.shift_site = k;
                out.shift_era = 1;
            } else if (shift2_tick[k] > 0 && tick == shift2_tick[k]) {
                phys_val[k] = init_phys_val[k];
                current_era[k] = 2;
                out.regime_shifted_now = true;
                out.shift_site = k;
                out.shift_era = 2;
            }
        }

        // 1. Advance open windows
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (window_delay_rem[k] > 0) {
                window_delay_rem[k]--;
                if (window_delay_rem[k] == 0) {
                    window_rem[k] = cfg.window_dur;
                    window_engaged[k] = 0;
                    window_inspected[k] = 0;
                    total_windows_opened++;
                    out.opened_now_mask |= (1 << k);
                }
            } else if (window_rem[k] > 0) {
                window_rem[k]--;
                if (window_rem[k] == 0) {
                    window_engaged[k] = 0;
                    window_inspected[k] = 0;
                }
            }
        }

        bool in_pause = (cfg.pause_start >= 0 && tick >= cfg.pause_start && tick < cfg.pause_end);
        bool in_flux  = (cfg.flux_start  >= 0 && tick >= cfg.flux_start  && tick < cfg.flux_end);

        // 2. Irregular exogenous site precursor arrival (suppressed during unannounced physical pause)
        if (!in_pause && tick >= next_event_tick) {
            int s = rng.randint(0, cfg.n_sites - 1);
            if (s == last_event_site) s = (s + 1 + rng.randint(0, cfg.n_sites - 2)) % cfg.n_sites;
            last_event_site = s;
            cur_precursor_site = s;
            cur_precursor_rem = cfg.precursor_dur;
            window_delay_rem[s] = cfg.window_delay;
            window_rem[s] = 0;
            window_engaged[s] = 0;
            window_inspected[s] = 0;
            next_event_tick = tick + cfg.window_delay + cfg.window_dur + rng.randint(cfg.min_gap, cfg.max_gap);
        } else if (in_pause && next_event_tick < cfg.pause_end) {
            next_event_tick = cfg.pause_end + rng.randint(4, 12);
        }

        // 3. Process voluntary organism action (-1=ABSTAIN, 0..3=ENGAGE, 4..7=INSPECT)
        if (action >= 0 && action < cfg.n_sites) {
            total_engages++;
            if (window_rem[action] > 0 && window_engaged[action] == 0) {
                window_engaged[action] = 1;
                cur_conseq_site = action;
                cur_conseq_rem = cfg.conseq_dur;
                cur_conseq_mode = 1; // engage_hit
                float h = phys_val[action];
                if (archetype[action] == ARCH_STABLE_NOIS) {
                    h += cfg.noisy_site_sd * rng.normal();
                    h = std::max(-1.4f, std::min(1.4f, h));
                }
                cur_conseq_h = h;
                total_hits++;
            } else {
                cur_conseq_site = action;
                cur_conseq_rem = 3;
                cur_conseq_mode = 3; // miss
                cur_conseq_h = cfg.miss_cost;
                total_misses++;
            }
        } else if (action >= cfg.n_sites && action < 2 * cfg.n_sites) {
            int k = action - cfg.n_sites;
            total_inspects++;
            if (window_rem[k] > 0 && window_inspected[k] == 0) {
                window_inspected[k] = 1;
                cur_conseq_site = k;
                cur_conseq_rem = 4;
                cur_conseq_mode = 2; // inspect_hit: low cost, ZERO hazard, noisy sensory state reveal!
                cur_conseq_h = cfg.inspect_cost;
                // Noisy informative sensory observation of site's current physical sign
                float obs = (phys_val[k] > 0.0f ? 1.0f : -1.0f) + cfg.inspect_obs_noise * rng.normal();
                if (archetype[k] == ARCH_STABLE_NOIS) {
                    obs += 0.45f * rng.normal(); // noisy site also has noisy inspection
                }
                cur_inspect_sign = std::max(-1.0f, std::min(1.0f, obs));
                total_inspect_hits++;
            } else {
                cur_conseq_site = k;
                cur_conseq_rem = 2;
                cur_conseq_mode = 3; // miss
                cur_conseq_h = cfg.miss_cost;
                total_misses++;
            }
        }

        // 4. Synthesize continuous sensory observation & homeostatic scalar
        bool any_sig = false;
        if (cur_conseq_rem > 0) {
            any_sig = true;
            if (cur_conseq_mode == 1) { // ENGAGE_HIT: reveals physical consequence state (pos/neg)
                const auto& sv = (cur_conseq_h >= 0.0f) ? pos_state_vec[0] : neg_state_vec[0];
                for (int i = 0; i < cfg.d_in; ++i) {
                    out.sens[i] += 0.95f * sv[i] + 0.20f * site_vec[cur_conseq_site][i];
                }
                if (cur_conseq_rem == cfg.conseq_dur) out.h_phys += cur_conseq_h;
                else if (cur_conseq_rem >= cfg.conseq_dur - 1) out.h_phys += 0.25f * cur_conseq_h;
                out.event_kind = 3;
                out.active_site = cur_conseq_site;
            } else if (cur_conseq_mode == 2) { // INSPECT_HIT: safe noisy reveal of physical state without hazard damage!
                float p_w = std::max(0.0f, cur_inspect_sign);
                float n_w = std::max(0.0f, -cur_inspect_sign);
                for (int i = 0; i < cfg.d_in; ++i) {
                    out.sens[i] += 0.95f * (p_w * pos_state_vec[0][i] + n_w * neg_state_vec[0][i])
                                 + 0.15f * site_vec[cur_conseq_site][i];
                }
                if (cur_conseq_rem == 2) out.h_phys += cur_conseq_h; // tiny -0.06 inspect cost after 2t sensory integration
                out.event_kind = 4;
                out.active_site = cur_conseq_site;
            } else { // MISS
                for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.20f * rng.normal() / std::sqrt(float(cfg.d_in));
                if (cur_conseq_rem == 2) out.h_phys += cur_conseq_h;
                out.event_kind = 5;
                out.active_site = cur_conseq_site;
            }
            cur_conseq_rem--;
        }

        if (cur_precursor_rem > 0) {
            any_sig = true;
            for (int i = 0; i < cfg.d_in; ++i) {
                out.sens[i] += 0.85f * precursor_vec[cur_precursor_site][i]
                             + 0.45f * site_vec[cur_precursor_site][i];
            }
            if (out.event_kind == 0) {
                out.event_kind = 1;
                out.active_site = cur_precursor_site;
            }
            cur_precursor_rem--;
        }

        // High-turnover irrelevant ambient distractor stream during flux window
        if (in_flux && (tick % 9 == 0)) {
            any_sig = true;
            int d_id = (tick / 9) % 3;
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 0.75f * distractor_vec[d_id][i];
            if (out.event_kind == 0) out.event_kind = 2;
        }

        if (any_sig) {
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

    // FULL joint byte-hash of ALL world + RNG state
    void hash_into(ByteHasher& bh) const {
        bh.mix_pod(cfg);
        bh.mix_pod(rng);
        bh.mix_pod(tick);
        for (const auto& v : site_vec) bh.mix_vec(v);
        for (const auto& v : precursor_vec) bh.mix_vec(v);
        for (const auto& v : pos_state_vec) bh.mix_vec(v);
        for (const auto& v : neg_state_vec) bh.mix_vec(v);
        for (const auto& v : distractor_vec) bh.mix_vec(v);
        bh.mix_vec(archetype);
        bh.mix_vec(phys_val);
        bh.mix_vec(init_phys_val);
        bh.mix_vec(shift1_tick);
        bh.mix_vec(shift2_tick);
        bh.mix_vec(current_era);
        bh.mix_vec(window_delay_rem);
        bh.mix_vec(window_rem);
        bh.mix_vec(window_engaged);
        bh.mix_vec(window_inspected);
        bh.mix_pod(next_event_tick);
        bh.mix_pod(cur_precursor_site);
        bh.mix_pod(cur_precursor_rem);
        bh.mix_pod(cur_conseq_site);
        bh.mix_pod(cur_conseq_rem);
        bh.mix_pod(cur_conseq_mode);
        bh.mix_pod(cur_conseq_h);
        bh.mix_pod(cur_inspect_sign);
        bh.mix_pod(last_event_site);
        bh.mix_pod(total_windows_opened);
        bh.mix_pod(total_engages);
        bh.mix_pod(total_inspects);
        bh.mix_pod(total_hits);
        bh.mix_pod(total_inspect_hits);
        bh.mix_pod(total_misses);
    }

    void serialize(std::ofstream& f) const {
        write_pod(f, cfg); write_pod(f, rng); write_pod(f, tick);
        auto w2d = [&](const std::vector<std::vector<float>>& vv) {
            uint64_t m = vv.size(); write_pod(f, m);
            for (const auto& v : vv) write_vec(f, v);
        };
        w2d(site_vec); w2d(precursor_vec); w2d(pos_state_vec); w2d(neg_state_vec); w2d(distractor_vec);
        write_vec(f, archetype); write_vec(f, phys_val); write_vec(f, init_phys_val);
        write_vec(f, shift1_tick); write_vec(f, shift2_tick); write_vec(f, current_era);
        write_vec(f, window_delay_rem); write_vec(f, window_rem);
        write_vec(f, window_engaged); write_vec(f, window_inspected);
        write_pod(f, next_event_tick); write_pod(f, cur_precursor_site); write_pod(f, cur_precursor_rem);
        write_pod(f, cur_conseq_site); write_pod(f, cur_conseq_rem); write_pod(f, cur_conseq_mode);
        write_pod(f, cur_conseq_h); write_pod(f, cur_inspect_sign); write_pod(f, last_event_site);
        write_pod(f, total_windows_opened); write_pod(f, total_engages); write_pod(f, total_inspects);
        write_pod(f, total_hits); write_pod(f, total_inspect_hits); write_pod(f, total_misses);
    }

    bool deserialize(std::ifstream& f) {
        if (!read_pod(f, cfg) || !read_pod(f, rng) || !read_pod(f, tick)) return false;
        auto r2d = [&](std::vector<std::vector<float>>& vv) -> bool {
            uint64_t m = 0; if (!read_pod(f, m)) return false;
            vv.resize(static_cast<size_t>(m));
            for (auto& v : vv) if (!read_vec(f, v)) return false;
            return true;
        };
        if (!r2d(site_vec) || !r2d(precursor_vec) || !r2d(pos_state_vec) || !r2d(neg_state_vec) || !r2d(distractor_vec)) return false;
        if (!read_vec(f, archetype) || !read_vec(f, phys_val) || !read_vec(f, init_phys_val)) return false;
        if (!read_vec(f, shift1_tick) || !read_vec(f, shift2_tick) || !read_vec(f, current_era)) return false;
        if (!read_vec(f, window_delay_rem) || !read_vec(f, window_rem) || !read_vec(f, window_engaged) || !read_vec(f, window_inspected)) return false;
        return read_pod(f, next_event_tick) && read_pod(f, cur_precursor_site) && read_pod(f, cur_precursor_rem) &&
               read_pod(f, cur_conseq_site) && read_pod(f, cur_conseq_rem) && read_pod(f, cur_conseq_mode) &&
               read_pod(f, cur_conseq_h) && read_pod(f, cur_inspect_sign) && read_pod(f, last_event_site) &&
               read_pod(f, total_windows_opened) && read_pod(f, total_engages) && read_pod(f, total_inspects) &&
               read_pod(f, total_hits) && read_pod(f, total_inspect_hits) && read_pod(f, total_misses);
    }
};

} // namespace sc14
