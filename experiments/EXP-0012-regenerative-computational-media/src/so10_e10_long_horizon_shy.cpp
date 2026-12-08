// SO-10 Wave 2 — Epoch 10: Ultra-Long Continuing Life (T=4000) & Tononi's Synaptic Homeostasis Hypothesis (SHY)
//
// Scientific Questions:
// 1) Over T=4000 ticks with 8 sequential novel cue families (every 500 ticks), mid-epoch reversals,
//    old-family revisits (t=3500..4000), depleting rich zones, and a Noisy-TV distractor zone,
//    do continuous neural media (CEF and Unified PC) suffer progressive plasticity loss
//    (declining late-life learning, weight norm explosion, dead/saturated neurons)?
// 2) Can Tononi's SHY during endogenous silent rest (multiplicative global synaptic downscaling +
//    intrinsic excitability homeostasis + spontaneous excitability-driven reactivation, ZERO replay buffer)
//    rescue BOTH late-life plasticity (Families 7-8) AND old-family retention (Families 1-2 revisit at t=3500..4000)?
// 3) In a depleting-resource + Noisy-TV ecology, does LP_ADAPT_DRIVE decisively beat RAW_PE_CURIOSITY
//    (testing the Epoch 8 non-depleting camping hypothesis)?

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10e10 {

static constexpr int D_IN = 64;
static constexpr int D_SP = 256;
static constexpr int K_SP = 16;
static constexpr int D_HID = 48;
static constexpr int D_H2 = 24;
static constexpr int H_MLP = 128;

static constexpr int T_LIFE = 4000;
static constexpr int EPOCH_LEN = 500;
static constexpr int N_FAMILIES = 8;
static constexpr int N_ZONES = 5; // Z0, Z1: rich depleting; Z2: moderate; Z3: Noisy-TV; Z4: quiet sanctuary

enum Action { ACT_APPROACH = 0, ACT_AVOID = 1, ACT_INSPECT = 2 };
enum DriveMode { DRV_LP_ADAPT = 0, DRV_RAW_PE = 1 };

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float norm_vec(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

template <size_t N>
static bool finite_arr(const std::array<float, N>& a) {
    for (float x : a) if (!std::isfinite(x)) return false;
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[static_cast<size_t>(r) * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[static_cast<size_t>(p) * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[static_cast<size_t>(p) * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// Continuing Life World (T=4000, 8 Sequential Novel Cue Families, Depleting Zones,
// Mid-Epoch Reversals, Old-Family Revisits at t=3500..4000, Noisy-TV Z3)
// ============================================================================
struct ContinuingLifeWorld {
    uint64_t world_seed = 0;
    // Prototypes:
    // - 5 zones: zone_proto[0..4]
    // - 8 families x 4 cues (2 multi-hop pairs: A->B->outcome, C->D->outcome, plus 2 direct cues E, F)
    //   Wait: let's have 4 stimuli per family: stim[f][0..3], mid[f][0..1], outcome_pos, outcome_neg, fam_amb[f]
    //   Total prototypes needed: 5 + 8*(1 + 4 + 2) + 2 = 63 <= D_IN=64 -> near-orthogonal!
    std::array<std::array<float, D_IN>, N_ZONES> zone_proto{};
    std::array<std::array<float, D_IN>, N_FAMILIES> fam_amb{};
    std::array<std::array<std::array<float, D_IN>, 4>, N_FAMILIES> stim_proto{};
    std::array<std::array<std::array<float, D_IN>, 2>, N_FAMILIES> mid_proto{};
    std::array<float, D_IN> out_safe{};
    std::array<float, D_IN> out_hazard{};

    int cur_zone = 0;
    int tick = 0;
    std::array<float, N_ZONES> zone_resource{{1.0f, 1.0f, 1.0f, 0.0f, 1.0f}};

    explicit ContinuingLifeWorld(uint64_t seed) : world_seed(seed) {
        auto M = make_ortho(63, D_IN, seed ^ 0xE10001ULL);
        int idx = 0;
        for (int z = 0; z < N_ZONES; ++z, ++idx)
            std::copy_n(&M[idx * D_IN], D_IN, zone_proto[z].data());
        for (int f = 0; f < N_FAMILIES; ++f, ++idx)
            std::copy_n(&M[idx * D_IN], D_IN, fam_amb[f].data());
        for (int f = 0; f < N_FAMILIES; ++f) {
            for (int c = 0; c < 4; ++c, ++idx)
                std::copy_n(&M[idx * D_IN], D_IN, stim_proto[f][c].data());
            for (int m = 0; m < 2; ++m, ++idx)
                std::copy_n(&M[idx * D_IN], D_IN, mid_proto[f][m].data());
        }
        std::copy_n(&M[idx * D_IN], D_IN, out_safe.data()); ++idx;
        std::copy_n(&M[idx * D_IN], D_IN, out_hazard.data()); ++idx;
    }

    std::mt19937_64 tick_rng(uint64_t salt) const {
        return std::mt19937_64(splitmix64(world_seed ^ (uint64_t(tick) * 0x9E3779B97F4A7C15ULL) ^ salt));
    }

    std::array<float, D_IN> add_noise(const std::array<float, D_IN>& base, uint64_t salt, float sigma_scale = 0.28f) const {
        auto rng = tick_rng(salt);
        float sigma = sigma_scale / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> sample_noise(uint64_t salt) const {
        auto rng = tick_rng(salt ^ 0xBEEFDEADULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    int active_family() const {
        return std::min(N_FAMILIES - 1, tick / EPOCH_LEN);
    }

    std::array<float, D_IN> ambient_cue(int zone, int fam) const {
        std::array<float, D_IN> mix{};
        for (int d = 0; d < D_IN; ++d) {
            mix[d] = 0.65f * zone_proto[zone][d] + 0.35f * fam_amb[fam][d];
        }
        l2_normalize(mix.data(), D_IN);
        return add_noise(mix, 0xA11B00ULL + uint64_t(zone) * 31ULL + uint64_t(fam), 0.18f);
    }

    void step_regeneration() {
        for (int z = 0; z < 3; ++z) {
            float regen = (z == cur_zone) ? 0.002f : 0.012f;
            zone_resource[z] = clampf(zone_resource[z] + regen, 0.12f, 1.0f);
        }
    }

    void deplete_zone(int z) {
        if (z == 0 || z == 1) {
            zone_resource[z] = clampf(zone_resource[z] - 0.045f, 0.12f, 1.0f);
        } else if (z == 2) {
            zone_resource[z] = clampf(zone_resource[z] - 0.025f, 0.15f, 1.0f);
        }
    }

    struct Encounter {
        int zone;
        int family;
        int cue_idx;          // 0..3
        bool is_passive;
        bool is_noisy_tv;
        bool is_revisit;      // true if revisiting F0/F1 during t=3500..4000
        bool is_reversed;
        float true_valence;   // +1.0 or -1.0 (or +0.25 for sanctuary, 0.0 for TV)
        float approach_rew;   // scaled by zone_resource
        float hazard_pen;
        std::array<float, D_IN> x_stim;
        std::array<float, D_IN> x_mid;
        std::array<float, D_IN> x_out;
        bool has_mid;
    };

    // Cue valence in family f at tick t:
    // cue 0: +1.0 (flips to -1.0 after mid-epoch t%500 >= 250)
    // cue 1: -1.0 (flips to +1.0 after mid-epoch t%500 >= 250)
    // cue 2: +1.0 (stable across epoch!)
    // cue 3: -1.0 (stable across epoch!)
    // Note: during old-family revisit at t=3500..4000, we test stable cues 2 & 3 (and/or pre-reversal ground truth)
    // so that retention of original contingency is cleanly defined!
    bool is_cue_reversed(int f, int cue, int t) const {
        if (cue >= 2) return false;
        int epoch_start = f * EPOCH_LEN;
        if (t >= epoch_start + 250 && t < epoch_start + EPOCH_LEN) return true;
        return false;
    }

    float cue_true_valence(int f, int cue, int t) const {
        float base_v = (cue % 2 == 0) ? +1.0f : -1.0f;
        return is_cue_reversed(f, cue, t) ? -base_v : base_v;
    }

    Encounter next_encounter() const {
        auto rng = tick_rng(0xE1C000ULL + uint64_t(cur_zone));
        uint64_t r = rng() % 100;
        int fam = active_family();

        if (cur_zone == 3) {
            // Noisy-TV distractor zone: purely random unlearnable transitions, zero utility
            return {3, fam, 0, true, true, false, false, 0.0f, 0.0f, 0.0f,
                    sample_noise(0x1111ULL), sample_noise(0x2222ULL), sample_noise(0x3333ULL), false};
        }

        if (cur_zone == 4) {
            // Quiet Sanctuary: calm, low-PE, small non-depleting reward
            int c = 2; // stable positive
            bool passive = (r < 60);
            return {4, fam, c, passive, false, false, false, +0.25f, +0.20f, -0.50f,
                    add_noise(stim_proto[fam][c], 0x4401ULL),
                    add_noise(mid_proto[fam][0], 0x4402ULL),
                    add_noise(out_safe, 0x4403ULL), false};
        }

        // Zones 0, 1, 2: active continual-novelty zones
        // In Z0/Z1/Z2, during t=3500..4000, 15% of encounters are revisits to F0 or F1 (cues 2 & 3, stable valence!)
        // Wait: to keep revisit retention clean without re-teaching, we also run an explicit non-mutating probe
        // at t=3500 AND measure first-contact revisit accuracy!
        int chosen_fam = fam;
        bool is_rev_visit = false;
        int cue = static_cast<int>((rng() >> 8) % 4);
        if (tick >= 3500 && (r < 16)) {
            chosen_fam = static_cast<int>((rng() >> 12) % 2); // F0 or F1
            cue = 2 + static_cast<int>((rng() >> 14) % 2);     // stable cues 2 or 3
            is_rev_visit = true;
        }

        bool flipped = is_cue_reversed(chosen_fam, cue, tick);
        float tv = cue_true_valence(chosen_fam, cue, tick);
        bool passive = ((rng() >> 16) % 100) < 35;

        float base_rew = (cur_zone == 2) ? 0.70f : 1.00f;
        float rew = base_rew * zone_resource[cur_zone];
        float haz = (cur_zone == 2) ? -1.40f : -1.80f;

        auto xs = add_noise(stim_proto[chosen_fam][cue], 0x5501ULL + uint64_t(cue));
        int mid_idx = cue / 2;
        auto xm = add_noise(mid_proto[chosen_fam][mid_idx], 0x5502ULL + uint64_t(mid_idx));
        auto xo = add_noise(tv > 0.0f ? out_safe : out_hazard, 0x5503ULL);

        return {cur_zone, chosen_fam, cue, passive, false, is_rev_visit, flipped, tv, rew, haz,
                xs, xm, xo, (cue < 2)};
    }
};

// ============================================================================
// Common Agent Interface
// ============================================================================
class ILongLifeAgent {
public:
    virtual ~ILongLifeAgent() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool is_terminal) = 0;
    virtual float predict_valence(const float* x_stim) const = 0;
    virtual float predict_valence_with_amb(const float* x_stim, const float* x_amb) const = 0;
    virtual Action decide_encounter(const float* x_stim, std::mt19937_64& rng) = 0;
    virtual bool wants_to_rest() const = 0;
    virtual void step_silent_tick() = 0;
    virtual bool wants_to_move_zone(std::mt19937_64& rng) = 0;
    virtual void notify_zone_switch(int new_zone, float cur_res) = 0;
    virtual void record_reward(float r) = 0;
    virtual void on_epoch_boundary(int /*epoch*/) {}

    // Diagnostics
    virtual bool check_finite_runtime() const = 0;
    virtual double weight_norm() const = 0;
    virtual double dead_neuron_fraction() const = 0;
    virtual double saturated_neuron_fraction() const = 0;
};

// ============================================================================
// 1. List-Free Sparse Dendritic CEF (with / without SHY + Rest)
// ============================================================================
class DendriticCEFLongLife : public ILongLifeAgent {
public:
    std::string label;
    bool enable_shy;
    bool enable_rest;
    DriveMode drive_mode;

    std::vector<float> W_in;     // [D_SP x D_IN]
    std::vector<float> P_amb;    // [D_HID x D_IN]
    std::vector<float> W_dend;   // [D_SP x D_HID]

    std::vector<float> W_lat;    // [D_SP x D_SP]
    std::vector<float> W_back;   // [D_SP x D_SP]
    std::vector<float> W_attr;   // [D_SP x D_SP]
    std::vector<float> w_val;    // [D_SP]

    std::vector<float> e_exc;    // [D_SP]
    std::vector<float> h_hab;    // [D_SP]
    std::vector<float> b_homeo;  // [D_SP]
    std::vector<float> r_ema;    // [D_SP] long-term firing rate EMA for SHY homeostasis
    std::array<float, D_HID> h_ctx{};

    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    // Zone-level endogenous drive tracking (for LP_ADAPT vs RAW_PE)
    int cur_zone_id = 0;
    int ticks_in_zone = 0;
    std::array<float, N_ZONES> z_pe_fast{};
    std::array<float, N_ZONES> z_pe_slow{};
    std::array<float, N_ZONES> z_val_ema{};
    std::array<float, N_ZONES> z_hab{};
    float epistemic_gain = 1.0f;

    DendriticCEFLongLife(std::string lbl, uint64_t seed, bool shy, bool rest, DriveMode drv)
        : label(std::move(lbl)), enable_shy(shy), enable_rest(rest), drive_mode(drv),
          silent_rng(seed ^ 0xCE7D00ULL) {
        std::mt19937_64 rg(seed ^ 0x7101ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7102ULL);
        W_dend.resize(D_SP * D_HID);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_HID; ++c) W_dend[i * D_HID + c] = nd(rg);
            l2_normalize(&W_dend[i * D_HID], D_HID);
        }

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        r_ema.assign(D_SP, static_cast<float>(K_SP) / static_cast<float>(D_SP));
        h_ctx.fill(0.0f);
        z_pe_fast.fill(0.30f);
        z_pe_slow.fill(0.35f);
        z_val_ema.fill(0.20f);
        z_hab.fill(0.0f);
    }

    std::string name() const override { return label; }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.25f * h_ctx[i] + 0.75f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        int cnt = 0;
        for (int i = 0; i < D_SP && cnt < k; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (norm_vec(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    void encode(const float* x, std::vector<float>& z, bool include_excitability) const {
        std::vector<float> u(D_SP, 0.0f);
        const float alpha_dend = 0.85f;
        const float beta_dend = 8.0f;
        for (int i = 0; i < D_SP; ++i) {
            float sx = dot_vec(&W_in[i * D_IN], x, D_IN);
            float dc = dot_vec(&W_dend[i * D_HID], h_ctx.data(), D_HID);
            float gate = 1.0f + alpha_dend * std::tanh(beta_dend * dc);
            float ui = sx * gate + b_homeo[i];
            if (include_excitability) ui += 0.05f * e_exc[i];
            u[i] = ui;
        }
        kwta_select(u, z, K_SP);
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -2.5f, 2.5f);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool is_terminal) override {
        ticks_since_rest++;
        ticks_in_zone++;
        std::vector<float> zs, zd;
        encode(x_src, zs, false);
        encode(x_dst, zd, false);

        std::vector<int> act_s, act_d;
        act_s.reserve(K_SP);
        act_d.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) {
            bool active = (zs[i] > 1e-5f);
            r_ema[i] = 0.996f * r_ema[i] + 0.004f * (active ? 1.0f : 0.0f);
            if (active) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        // Without SHY, no intrinsic excitability homeostasis -> Hebbian runaway on early winners!
        if (enable_shy) {
            float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
            for (int i = 0; i < D_SP; ++i) {
                b_homeo[i] = clampf(b_homeo[i] + 0.015f * (target_act - r_ema[i]), -0.35f, 0.35f);
            }
        } else {
            // Without SHY, use-dependent excitability drift causes early-winner saturation
            for (int i : act_s) {
                b_homeo[i] = clampf(b_homeo[i] + 0.006f, -1.20f, 1.20f);
            }
        }

        // Forward prediction z_pred = W_lat * zs
        std::vector<float> z_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < D_SP; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2));
        float pred_norm = norm_vec(z_pred.data(), D_SP);
        bool noisy_tv = (!is_terminal && pred_norm > 0.20f && pe_lat > 0.85f);

        // Update zone-level LP & PE statistics
        z_pe_fast[cur_zone_id] = 0.25f * pe_lat + 0.75f * z_pe_fast[cur_zone_id];
        z_pe_slow[cur_zone_id] = 0.04f * pe_lat + 0.96f * z_pe_slow[cur_zone_id];
        float lp_zone = std::max(0.0f, z_pe_slow[cur_zone_id] - z_pe_fast[cur_zone_id]);
        for (int z = 0; z < N_ZONES; ++z) {
            if (z != cur_zone_id) z_hab[z] *= 0.985f;
        }
        if (drive_mode == DRV_LP_ADAPT && lp_zone <= 0.008f && z_pe_fast[cur_zone_id] > 0.60f && !is_terminal) {
            z_hab[cur_zone_id] += 0.25f;
        } else {
            z_hab[cur_zone_id] += 0.022f;
        }

        float prev_v = eval_z(zs);
        bool contradiction = (is_terminal && prev_v * v_ext < -0.15f);
        if (contradiction) {
            z_hab[cur_zone_id] = std::max(0.0f, z_hab[cur_zone_id] - 0.30f);
            epistemic_gain = clampf(epistemic_gain + 0.05f, 0.3f, 2.2f);
        }

        // Update W_lat
        // Notice: WITHOUT SHY, there is no global downscaling (decay=1.0), so weights accumulate!
        // WITH SHY, awake learning uses mild stabilization and sleep SHY performs global downscaling + pruning.
        float eta_lat = noisy_tv ? 0.08f : 0.45f;
        float awake_decay = enable_shy ? 0.9997f : 1.0f;
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f && awake_decay == 1.0f) continue;
            float* row = &W_lat[i * D_SP];
            for (int j : act_s) {
                row[j] = clampf(awake_decay * row[j] + eta_lat * err * zs[j], -4.0f, 4.0f);
            }
        }

        // Update W_back
        if (!is_terminal && !noisy_tv) {
            std::vector<float> z_back(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_back[i * D_SP];
                for (int j : act_d) s += row[j] * zd[j];
                z_back[i] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                float err = zs[i] - z_back[i];
                float* row = &W_back[i * D_SP];
                for (int j : act_d) {
                    row[j] = clampf(awake_decay * row[j] + 0.42f * err * zd[j], -4.0f, 4.0f);
                }
            }
        }

        // Update W_attr (auto-associative attractor)
        if (!noisy_tv) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_s) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    W_attr[i * D_SP + j] = clampf(awake_decay * W_attr[i * D_SP + j] + 0.35f * err * zs[j], -4.0f, 4.0f);
                }
            }
        }

        // Update w_val
        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float eta_v = contradiction ? 0.65f : 0.45f;
            for (int i : act_s) {
                w_val[i] = clampf(w_val[i] + eta_v * err_v * zs[i], -4.0f, 4.0f);
            }
        } else if (!noisy_tv) {
            float vd = eval_z(zd);
            if (std::fabs(vd) > 0.15f) {
                float err_v = 0.92f * vd - prev_v;
                for (int i : act_s) {
                    w_val[i] = clampf(w_val[i] + 0.14f * err_v * zs[i], -4.0f, 4.0f);
                }
            }
        }

        // Excitability & habituation
        for (int i = 0; i < D_SP; ++i) {
            e_exc[i] *= 0.992f;
            h_hab[i] *= 0.992f;
        }
        if (!noisy_tv) {
            float boost = is_terminal ? (contradiction ? 1.15f : 0.45f * clampf(std::fabs(v_ext - prev_v), 0.1f, 1.0f))
                                      : 0.35f * pe_lat;
            for (int i : act_s) {
                e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
                if (contradiction) h_hab[i] = 0.0f;
            }
        }

        // Rest pressure
        bool valence_unresolved = (is_terminal && prev_v * v_ext < 0.25f);
        if (contradiction) rest_pressure += 1.05f;
        else if (valence_unresolved && pe_lat > 0.20f) rest_pressure += 0.60f;
        else if (!noisy_tv && !is_terminal && pe_lat > 0.35f) rest_pressure += 0.24f;
        else rest_pressure *= 0.88f;

        return pe_lat;
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> z;
        encode(x_stim, z, false);
        return eval_z(z);
    }

    float predict_valence_with_amb(const float* x_stim, const float* x_amb) const override {
        std::array<float, D_HID> tmp_ctx{};
        for (int i = 0; i < D_HID; ++i) tmp_ctx[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(tmp_ctx.data(), D_HID);
        std::vector<float> u(D_SP, 0.0f), z;
        for (int i = 0; i < D_SP; ++i) {
            float sx = dot_vec(&W_in[i * D_IN], x_stim, D_IN);
            float dc = dot_vec(&W_dend[i * D_HID], tmp_ctx.data(), D_HID);
            float gate = 1.0f + 0.85f * std::tanh(8.0f * dc);
            u[i] = sx * gate + b_homeo[i];
        }
        kwta_select(u, z, K_SP);
        return eval_z(z);
    }

    Action decide_encounter(const float* x_stim, std::mt19937_64& rng) override {
        float v = predict_valence(x_stim);
        if (std::fabs(v) < 0.18f && (rng() % 100) < 25) return ACT_INSPECT;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool wants_to_rest() const override {
        if (!enable_rest) return false;
        return (rest_pressure >= 1.25f && ticks_since_rest >= 3);
    }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.55f);
        if (!enable_rest) return;

        // 1. Spontaneous excitability-driven reactivation (ZERO replay buffer!)
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> z0(D_SP, 0.0f), nxt(D_SP, 0.0f);

        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < D_SP; ++i) {
                z0[i] = ud(silent_rng) * ((0.02f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
            }
            kwta_select(z0, nxt, 4);
            z0 = nxt;
            for (int it = 0; it < 5; ++it) {
                for (int i = 0; i < D_SP; ++i) {
                    float js = dot_vec(&W_attr[i * D_SP], z0.data(), D_SP);
                    nxt[i] = std::max(0.0f, 0.15f * z0[i] + 1.8f * js - 0.08f * h_hab[i] * z0[i]);
                }
                kwta_select(nxt, z0, K_SP);
            }
            if (norm_vec(z0.data(), D_SP) < 0.35f) continue;

            // Forward cascade through W_lat (up to 2 hops)
            std::vector<float> z1(D_SP, 0.0f), z2(D_SP, 0.0f);
            auto fwd_step = [&](const std::vector<float>& src, std::vector<float>& dst) -> bool {
                std::vector<float> raw(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) raw[i] = dot_vec(&W_lat[i * D_SP], src.data(), D_SP);
                if (norm_vec(raw.data(), D_SP) < 0.30f) return false;
                kwta_select(raw, dst, K_SP);
                return norm_vec(dst.data(), D_SP) >= 0.30f;
            };

            bool ok1 = fwd_step(z0, z1);
            bool ok2 = ok1 ? fwd_step(z1, z2) : false;

            if (ok2) {
                float v2 = eval_z(z2);
                if (std::fabs(v2) >= 0.25f) {
                    float v1 = eval_z(z1);
                    float e1 = 0.92f * v2 - v1;
                    for (int i = 0; i < D_SP; ++i)
                        if (z1[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.30f * e1 * z1[i], -4.0f, 4.0f);
                }
            }
            if (ok1) {
                float v1 = eval_z(z1);
                if (std::fabs(v1) >= 0.25f) {
                    float v0 = eval_z(z0);
                    float e0 = 0.92f * v1 - v0;
                    for (int i = 0; i < D_SP; ++i)
                        if (z0[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.30f * e0 * z0[i], -4.0f, 4.0f);
                }
            }

            // Reconsolidate strong coherent engram against SHY downscaling
            if (enable_shy) {
                float v0 = eval_z(z0);
                for (int i = 0; i < D_SP; ++i) {
                    if (z0[i] <= 1e-5f) continue;
                    if (std::fabs(v0) >= 0.25f) {
                        w_val[i] = clampf(w_val[i] + 0.015f * (v0 > 0.0f ? 1.0f : -1.0f) * z0[i], -4.0f, 4.0f);
                    }
                    for (int j = 0; j < D_SP; ++j) {
                        if (z0[j] > 1e-5f) {
                            W_attr[i * D_SP + j] = clampf(W_attr[i * D_SP + j] + 0.04f * z0[i] * z0[j], -4.0f, 4.0f);
                        }
                        if (ok1 && z1[j] > 1e-5f) {
                            W_lat[j * D_SP + i] = clampf(W_lat[j * D_SP + i] + 0.04f * z1[j] * z0[i], -4.0f, 4.0f);
                        }
                    }
                }
            }

            for (int i = 0; i < D_SP; ++i) {
                if (z0[i] > 1e-5f) {
                    h_hab[i] = clampf(h_hab[i] + 0.45f * z0[i], 0.0f, 3.0f);
                    e_exc[i] *= (1.0f - 0.18f * z0[i]);
                }
            }
        }

        // 2. Tononi's SHY: Multiplicative Global Synaptic Downscaling + Weak-Noise Soft Pruning + Excitability Homeostasis
        if (enable_shy) {
            const float gamma_shy = 0.985f;
            const float tau_prune = 0.0015f;
            auto downscale_mat = [&](std::vector<float>& M) {
                for (float& w : M) {
                    float s = w * gamma_shy;
                    if (s > tau_prune) w = s - tau_prune;
                    else if (s < -tau_prune) w = s + tau_prune;
                    else w = 0.0f;
                }
            };
            downscale_mat(W_lat);
            downscale_mat(W_back);
            downscale_mat(W_attr);
            for (float& w : w_val) {
                w *= 0.9992f;
            }

            // Intrinsic excitability homeostasis during sleep
            float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
            for (int i = 0; i < D_SP; ++i) {
                b_homeo[i] = clampf(b_homeo[i] + 0.025f * (target_act - r_ema[i]), -0.35f, 0.35f);
            }
        }
    }

    bool wants_to_move_zone(std::mt19937_64&) override {
        if (ticks_in_zone < 3) return false;
        float lp_amb = std::max(0.0f, z_pe_slow[cur_zone_id] - z_pe_fast[cur_zone_id]);
        float stay_drive = 0.0f;
        if (drive_mode == DRV_LP_ADAPT) {
            stay_drive = 0.55f * z_val_ema[cur_zone_id] + 2.8f * epistemic_gain * lp_amb - 0.85f * z_hab[cur_zone_id];
        } else { // DRV_RAW_PE
            stay_drive = 0.55f * z_val_ema[cur_zone_id] + 1.05f * z_pe_fast[cur_zone_id] - 0.85f * z_hab[cur_zone_id];
        }
        return stay_drive < -0.20f;
    }

    void notify_zone_switch(int new_zone, float) override {
        cur_zone_id = new_zone;
        ticks_in_zone = 0;
    }

    void record_reward(float r) override {
        z_val_ema[cur_zone_id] = 0.20f * r + 0.80f * z_val_ema[cur_zone_id];
    }

    bool check_finite_runtime() const override {
        return finite_vec(W_lat) && finite_vec(W_back) && finite_vec(W_attr) &&
               finite_vec(w_val) && finite_vec(e_exc) && finite_vec(h_hab) &&
               finite_vec(b_homeo) && finite_vec(r_ema) && finite_arr(h_ctx) &&
               std::isfinite(rest_pressure) && std::isfinite(epistemic_gain);
    }

    double weight_norm() const override {
        double s = 0.0;
        for (float w : W_lat) s += double(w) * w;
        for (float w : W_attr) s += double(w) * w;
        for (float w : w_val) s += double(w) * w;
        return std::sqrt(s);
    }

    double dead_neuron_fraction() const override {
        float target = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        int dead = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (r_ema[i] < 0.15f * target) dead++;
        }
        return static_cast<double>(dead) / D_SP;
    }

    double saturated_neuron_fraction() const override {
        float target = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        int sat = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (r_ema[i] > 3.0f * target) sat++;
        }
        return static_cast<double>(sat) / D_SP;
    }
};

// ============================================================================
// 2. Unified PC Field (with / without SHY)
// ============================================================================
class UnifiedPCFieldLongLife : public ILongLifeAgent {
public:
    std::string label;
    bool enable_shy;

    std::vector<float> P_in, P_h2, P_amb, W_ctx;
    std::vector<float> W2;
    std::vector<float> T_fast, T_slow, W_back;
    std::vector<float> w_val;
    std::array<float, D_HID> amb_trace{};
    std::array<float, D_H2> h2_act_ema{};
    std::array<float, D_H2> h2_bias{};

    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    int cur_zone_id = 0;
    int ticks_in_zone = 0;
    std::array<float, N_ZONES> z_pe_fast{};
    std::array<float, N_ZONES> z_pe_slow{};
    std::array<float, N_ZONES> z_val_ema{};
    std::array<float, N_ZONES> z_hab{};

    struct Cause {
        std::array<float, D_H2> h2{};
        std::array<float, D_HID> amb{};
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<Cause> causes;

    UnifiedPCFieldLongLife(std::string lbl, uint64_t seed, bool shy)
        : label(std::move(lbl)), enable_shy(shy) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0x1102ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1103ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1104ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        w_val.assign(D_HID, 0.0f);
        amb_trace.fill(0.0f);
        h2_act_ema.fill(0.25f);
        h2_bias.fill(0.0f);
        z_pe_fast.fill(0.10f);
        z_pe_slow.fill(0.12f);
        z_val_ema.fill(0.20f);
        z_hab.fill(0.0f);
    }

    std::string name() const override { return label; }

    void proj_h1(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void settle_h2(const float* h1, float* h2) const {
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1, D_HID) + h2_bias[j];
        for (int it = 0; it < 5; ++it) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float g = 0.0f;
                for (int i = 0; i < D_HID; ++i) g += W2[i * D_H2 + j] * (h1[i] - rec[i]);
                h2[j] = std::tanh(h2[j] + 0.30f * g + h2_bias[j]);
            }
        }
        l2_normalize(h2, D_H2);
    }

    void decode_h2(const float* h2, float* h1) const {
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
        l2_normalize(h1, D_HID);
    }

    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.45f * std::tanh(3.0f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }

    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool is_terminal) override {
        ticks_since_rest++;
        ticks_in_zone++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data());
        proj_h1(x_dst, hd.data());
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe_slow2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float es = hd[i] - ps[i];
            pe_slow2 += es * es;
        }
        float pe_slow = std::sqrt(pe_slow2 / D_HID);
        bool noisy_tv = (!is_terminal && pe_slow > 0.145f);

        z_pe_fast[cur_zone_id] = 0.25f * pe_slow + 0.75f * z_pe_fast[cur_zone_id];
        z_pe_slow[cur_zone_id] = 0.04f * pe_slow + 0.96f * z_pe_slow[cur_zone_id];
        float lp_zone = std::max(0.0f, z_pe_slow[cur_zone_id] - z_pe_fast[cur_zone_id]);
        for (int z = 0; z < N_ZONES; ++z) if (z != cur_zone_id) z_hab[z] *= 0.985f;
        if (lp_zone <= 0.003f && z_pe_fast[cur_zone_id] > 0.12f && !is_terminal) z_hab[cur_zone_id] += 0.25f;
        else z_hab[cur_zone_id] += 0.015f;

        float prev_vs = clampf(dot_vec(w_val.data(), ps.data(), D_HID), -2.5f, 2.5f);
        bool contradiction = (is_terminal && prev_vs * v_ext < -0.15f);

        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());
        for (int j = 0; j < D_H2; ++j) {
            h2_act_ema[j] = 0.995f * h2_act_ema[j] + 0.005f * std::fabs(h2s[j]);
        }
        if (enable_shy) {
            for (int j = 0; j < D_H2; ++j) {
                h2_bias[j] = clampf(h2_bias[j] + 0.012f * (0.20f - h2_act_ema[j]), -0.4f, 0.4f);
            }
        } else {
            for (int j = 0; j < D_H2; ++j) {
                h2_bias[j] = clampf(h2_bias[j] + 0.004f * h2s[j], -1.2f, 1.2f);
            }
        }

        std::array<float, D_HID> rec{};
        decode_h2(h2s.data(), rec.data());
        float awake_decay = enable_shy ? 0.9997f : 1.0f;
        for (int i = 0; i < D_HID; ++i) {
            float er = hs[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) {
                W2[i * D_H2 + j] = clampf(awake_decay * W2[i * D_H2 + j] + 0.06f * er * h2s[j], -3.0f, 3.0f);
            }
        }

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float eta_f = 0.50f / n2, eta_s = 0.05f / n2, eta_b = 0.40f / n2b;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = clampf(0.994f * T_fast[idx] + eta_f * ef * hg[j], -3.5f, 3.5f);
                T_slow[idx] = clampf(awake_decay * T_slow[idx] + eta_s * es * hg[j], -3.5f, 3.5f);
                if (!is_terminal) {
                    W_back[idx] = clampf(awake_decay * W_back[idx] + eta_b * eb * hdg[j], -3.5f, 3.5f);
                }
            }
        }

        if (is_terminal) {
            float pred_h = clampf(dot_vec(w_val.data(), hd.data(), D_HID), -2.5f, 2.5f);
            float err_hd = v_ext - pred_h;
            for (int i = 0; i < D_HID; ++i) {
                w_val[i] = clampf(w_val[i] + 0.25f * err_hd * hd[i], -3.5f, 3.5f);
            }
            float err_hs = v_ext - prev_vs;
            for (int i = 0; i < D_HID; ++i) {
                w_val[i] = clampf(w_val[i] + 0.35f * err_hs * ps[i], -3.5f, 3.5f);
            }
        } else {
            float vd = clampf(dot_vec(w_val.data(), hd.data(), D_HID), -2.5f, 2.5f);
            if (std::fabs(vd) > 0.15f) {
                float err_v = 0.92f * vd - prev_vs;
                for (int i = 0; i < D_HID; ++i) {
                    w_val[i] = clampf(w_val[i] + 0.10f * err_v * ps[i], -3.5f, 3.5f);
                }
            }
        }

        if (contradiction) rest_pressure += 1.05f;
        else if (!noisy_tv && pe_slow > 0.08f) rest_pressure += 0.30f;
        else rest_pressure *= 0.88f;

        // Update causes for spontaneous reactivation
        for (auto& ce : causes) ce.hab *= 0.992f;
        int match = -1; float bs = 0.78f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            float s = 0.65f * cosine_sim(h2s.data(), causes[m].h2.data(), D_H2) +
                      0.35f * cosine_sim(amb_trace.data(), causes[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe_slow;
            if (noisy_tv) causes[match].hab += 0.8f;
            else if (contradiction) causes[match].hab = 0.0f;
        } else {
            Cause ce{h2s, amb_trace, pe_slow, 0.0f};
            if ((int)causes.size() < MAX_CAUSES) causes.push_back(ce);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = ce;
            }
        }
        return pe_slow;
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data());
        amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return clampf(dot_vec(w_val.data(), ps.data(), D_HID), -2.5f, 2.5f);
    }

    float predict_valence_with_amb(const float* x_stim, const float* x_amb) const override {
        std::array<float, D_HID> hs{}, a{}, g{}, ps{};
        proj_h1(x_stim, hs.data());
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        amb_gate(a.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return clampf(dot_vec(w_val.data(), ps.data(), D_HID), -2.5f, 2.5f);
    }

    Action decide_encounter(const float* x_stim, std::mt19937_64& rng) override {
        float v = predict_valence(x_stim);
        if (std::fabs(v) < 0.18f && (rng() % 100) < 25) return ACT_INSPECT;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool wants_to_rest() const override {
        return (!causes.empty() && rest_pressure >= 1.25f && ticks_since_rest >= 3);
    }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.55f);
        if (!causes.empty()) {
            for (int k = 0; k < 4; ++k) {
                int chosen = 0; float bsc = -1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = (0.04f + causes[m].pe) / (1.0f + 1.8f * causes[m].hab);
                    if (sc > bsc) { bsc = sc; chosen = m; }
                }
                const auto& ce = causes[chosen];
                std::array<float, D_HID> h0{}, g{}, h1{}, h2{};
                decode_h2(ce.h2.data(), h0.data());
                amb_gate(ce.amb.data(), g.data());
                matvec_g(T_fast, h0.data(), g.data(), h1.data());
                if (norm_vec(h1.data(), D_HID) < 0.28f) { causes[chosen].hab += 0.45f; continue; }
                l2_normalize(h1.data(), D_HID);

                matvec_g(T_fast, h1.data(), g.data(), h2.data());
                bool ok2 = (norm_vec(h2.data(), D_HID) >= 0.30f);
                if (ok2) l2_normalize(h2.data(), D_HID);
                const float* target = (ok2 && std::fabs(dot_vec(w_val.data(), h2.data(), D_HID)) >= 0.20f)
                                      ? h2.data() : h1.data();

                std::array<float, D_HID> ps{}, hg{};
                matvec_g(T_slow, h0.data(), g.data(), ps.data());
                float n2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
                float eta = 0.28f / n2;
                for (int i = 0; i < D_HID; ++i) {
                    float e = target[i] - ps[i];
                    for (int j = 0; j < D_HID; ++j) {
                        T_slow[i * D_HID + j] = clampf(T_slow[i * D_HID + j] + eta * e * hg[j], -3.5f, 3.5f);
                    }
                }
                causes[chosen].hab += 0.40f;
                causes[chosen].pe *= 0.85f;
            }
        }

        if (enable_shy) {
            const float gamma_shy = 0.995f;
            const float tau_prune = 0.0002f;
            auto downscale = [&](std::vector<float>& M) {
                for (float& w : M) {
                    float s = w * gamma_shy;
                    if (s > tau_prune) w = s - tau_prune;
                    else if (s < -tau_prune) w = s + tau_prune;
                    else w = 0.0f;
                }
            };
            downscale(T_slow);
            downscale(W_back);
            downscale(W2);
            for (float& w : w_val) w *= 0.9965f;
        }
    }

    bool wants_to_move_zone(std::mt19937_64&) override {
        if (ticks_in_zone < 3) return false;
        float lp_amb = std::max(0.0f, z_pe_slow[cur_zone_id] - z_pe_fast[cur_zone_id]);
        float stay_drive = 0.55f * z_val_ema[cur_zone_id] + 3.2f * lp_amb - 0.85f * z_hab[cur_zone_id];
        return stay_drive < -0.20f;
    }

    void notify_zone_switch(int new_zone, float) override {
        cur_zone_id = new_zone;
        ticks_in_zone = 0;
    }

    void record_reward(float r) override {
        z_val_ema[cur_zone_id] = 0.20f * r + 0.80f * z_val_ema[cur_zone_id];
    }

    bool check_finite_runtime() const override {
        return finite_vec(T_fast) && finite_vec(T_slow) && finite_vec(W_back) &&
               finite_vec(W2) && finite_vec(w_val) && finite_arr(amb_trace) &&
               finite_arr(h2_act_ema) && finite_arr(h2_bias) && std::isfinite(rest_pressure);
    }

    double weight_norm() const override {
        double s = 0.0;
        for (float w : T_slow) s += double(w) * w;
        for (float w : W2) s += double(w) * w;
        for (float w : w_val) s += double(w) * w;
        return std::sqrt(s);
    }

    double dead_neuron_fraction() const override {
        int dead = 0;
        for (int j = 0; j < D_H2; ++j) if (h2_act_ema[j] < 0.05f) dead++;
        return static_cast<double>(dead) / D_H2;
    }

    double saturated_neuron_fraction() const override {
        int sat = 0;
        for (int j = 0; j < D_H2; ++j) if (h2_act_ema[j] > 0.75f) sat++;
        return static_cast<double>(sat) / D_H2;
    }
};

// ============================================================================
// 3. ONLINE_MLP_EWC_LIGHT (2-layer MLP + Diagonal EWC penalty, ZERO replay buffer!)
// ============================================================================
class OnlineMLPEWCLight : public ILongLifeAgent {
public:
    std::string label;
    std::vector<float> W1, W1_star, F1; // [H_MLP x D_IN]
    std::vector<float> b1, b1_star, Fb1; // [H_MLP]
    std::vector<float> w2, w2_star, F2; // [H_MLP]
    std::vector<float> h_ema;
    std::array<float, D_IN> cur_amb{};

    int cur_zone_id = 0;
    int ticks_in_zone = 0;
    std::array<float, N_ZONES> z_val_ema{};
    std::array<float, N_ZONES> z_hab{};

    OnlineMLPEWCLight(std::string lbl, uint64_t seed) : label(std::move(lbl)) {
        std::mt19937_64 rg(seed ^ 0xEFC001ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H_MLP * D_IN);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(H_MLP * D_IN, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);
        w2.assign(H_MLP, 0.0f);
        w2_star = w2;
        F2.assign(H_MLP, 0.0f);
        h_ema.assign(H_MLP, 0.25f);
        cur_amb.fill(0.0f);
        z_val_ema.fill(0.20f);
        z_hab.fill(0.0f);
    }

    std::string name() const override { return label; }

    void sense_ambient(const float* x_amb) override {
        for (int i = 0; i < D_IN; ++i) cur_amb[i] = 0.3f * cur_amb[i] + 0.7f * x_amb[i];
    }

    float forward_mlp(const float* x, std::vector<float>& h) const {
        h.resize(H_MLP);
        for (int i = 0; i < H_MLP; ++i) {
            float z = b1[i] + dot_vec(&W1[i * D_IN], x, D_IN);
            h[i] = std::max(0.0f, z);
        }
        return clampf(dot_vec(w2.data(), h.data(), H_MLP), -2.5f, 2.5f);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool is_terminal) override {
        ticks_in_zone++;
        for (int z = 0; z < N_ZONES; ++z) if (z != cur_zone_id) z_hab[z] *= 0.985f;
        z_hab[cur_zone_id] += 0.015f;

        std::vector<float> hs, hd;
        float vs = forward_mlp(x_src, hs);
        float target = is_terminal ? v_ext : 0.92f * forward_mlp(x_dst, hd);
        float err = target - vs;

        for (int i = 0; i < H_MLP; ++i) {
            h_ema[i] = 0.995f * h_ema[i] + 0.005f * (hs[i] > 0.0f ? 1.0f : 0.0f);
        }

        if (is_terminal || std::fabs(target) > 0.15f) {
            const float lr = is_terminal ? 0.045f : 0.015f;
            const float lambda_ewc = 2.5f;
            for (int i = 0; i < H_MLP; ++i) {
                float g2 = -err * hs[i];
                float reg2 = lambda_ewc * F2[i] * (w2[i] - w2_star[i]);
                F2[i] = 0.995f * F2[i] + 0.005f * (g2 * g2);

                if (hs[i] > 0.0f) {
                    float dh = -err * w2[i];
                    float reg_b = lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]);
                    Fb1[i] = 0.995f * Fb1[i] + 0.005f * (dh * dh);
                    b1[i] = clampf(b1[i] - lr * (dh + reg_b), -2.0f, 2.0f);
                    for (int c = 0; c < D_IN; ++c) {
                        int idx = i * D_IN + c;
                        float gw = dh * x_src[c];
                        float reg_w = lambda_ewc * F1[idx] * (W1[idx] - W1_star[idx]);
                        F1[idx] = 0.995f * F1[idx] + 0.005f * (gw * gw);
                        W1[idx] = clampf(W1[idx] - lr * (gw + reg_w), -3.0f, 3.0f);
                    }
                }
                w2[i] = clampf(w2[i] - lr * (g2 + reg2), -3.0f, 3.0f);
            }
        }
        return std::fabs(err);
    }

    void on_epoch_boundary(int) override {
        W1_star = W1;
        b1_star = b1;
        w2_star = w2;
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> h;
        return forward_mlp(x_stim, h);
    }

    float predict_valence_with_amb(const float* x_stim, const float*) const override {
        return predict_valence(x_stim);
    }

    Action decide_encounter(const float* x_stim, std::mt19937_64& rng) override {
        float v = predict_valence(x_stim);
        if (std::fabs(v) < 0.18f && (rng() % 100) < 25) return ACT_INSPECT;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool wants_to_rest() const override { return false; }
    void step_silent_tick() override {}

    bool wants_to_move_zone(std::mt19937_64&) override {
        if (ticks_in_zone < 3) return false;
        return (0.55f * z_val_ema[cur_zone_id] - 0.85f * z_hab[cur_zone_id]) < -0.20f;
    }

    void notify_zone_switch(int new_zone, float) override {
        cur_zone_id = new_zone;
        ticks_in_zone = 0;
    }

    void record_reward(float r) override {
        z_val_ema[cur_zone_id] = 0.20f * r + 0.80f * z_val_ema[cur_zone_id];
    }

    bool check_finite_runtime() const override {
        return finite_vec(W1) && finite_vec(b1) && finite_vec(w2) &&
               finite_vec(F1) && finite_vec(F2) && finite_vec(h_ema);
    }

    double weight_norm() const override {
        double s = 0.0;
        for (float w : W1) s += double(w) * w;
        for (float w : w2) s += double(w) * w;
        return std::sqrt(s);
    }

    double dead_neuron_fraction() const override {
        int dead = 0;
        for (float h : h_ema) if (h < 0.03f) dead++;
        return static_cast<double>(dead) / H_MLP;
    }

    double saturated_neuron_fraction() const override {
        int sat = 0;
        for (float h : h_ema) if (h > 0.90f) sat++;
        return static_cast<double>(sat) / H_MLP;
    }
};

// ============================================================================
// Evaluation Metrics & Runner
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    std::string arm;
    double early_acc = 0.0;           // Families 1-2 (t=0..1000)
    double late_acc = 0.0;            // Families 7-8 (t=3000..4000)
    double plasticity_ratio = 0.0;    // late_acc / early_acc
    double revisit_retention = 0.0;   // Families 1-2 probe at t=3500 before re-teaching
    double weight_norm_500 = 0.0;
    double weight_norm_4000 = 0.0;
    double weight_norm_growth = 0.0;
    double dead_neuron_frac = 0.0;
    double sat_neuron_frac = 0.0;
    double cum_reward = 0.0;
    double noisy_tv_frac = 0.0;
    int rest_ticks = 0;
    bool all_finite = true;
};

static double evaluate_family_probe(const ILongLifeAgent& agent, const ContinuingLifeWorld& world, int fam) {
    int correct = 0, total = 0;
    auto x_amb = world.ambient_cue(0, fam);
    for (int c = 2; c < 4; ++c) {
        float tv = (c % 2 == 0) ? +1.0f : -1.0f;
        float pred = agent.predict_valence_with_amb(world.stim_proto[fam][c].data(), x_amb.data());
        if ((pred >= 0.0f && tv > 0.0f) || (pred < 0.0f && tv < 0.0f)) correct++;
        total++;
    }
    return static_cast<double>(correct) / total;
}

static SeedResult run_single(const std::string& arm_name, uint64_t seed) {
    ContinuingLifeWorld world(seed);
    std::mt19937_64 agent_rng(splitmix64(seed ^ 0xA9E170ULL));

    std::unique_ptr<ILongLifeAgent> agent;
    if (arm_name == "CEF_SHY_FULL") {
        agent = std::make_unique<DendriticCEFLongLife>(arm_name, seed, true, true, DRV_LP_ADAPT);
    } else if (arm_name == "CEF_NO_SHY") {
        agent = std::make_unique<DendriticCEFLongLife>(arm_name, seed, false, true, DRV_LP_ADAPT);
    } else if (arm_name == "CEF_NO_REST") {
        agent = std::make_unique<DendriticCEFLongLife>(arm_name, seed, true, false, DRV_LP_ADAPT);
    } else if (arm_name == "PC_SHY_FULL") {
        agent = std::make_unique<UnifiedPCFieldLongLife>(arm_name, seed, true);
    } else if (arm_name == "PC_NO_SHY") {
        agent = std::make_unique<UnifiedPCFieldLongLife>(arm_name, seed, false);
    } else if (arm_name == "LP_ADAPT_DEPLETING") {
        agent = std::make_unique<DendriticCEFLongLife>(arm_name, seed, true, true, DRV_LP_ADAPT);
    } else if (arm_name == "RAW_PE_DEPLETING") {
        agent = std::make_unique<DendriticCEFLongLife>(arm_name, seed, true, true, DRV_RAW_PE);
    } else {
        agent = std::make_unique<OnlineMLPEWCLight>(arm_name, seed);
    }

    SeedResult res;
    res.seed = seed;
    res.arm = arm_name;

    int early_ok = 0, early_n = 0;
    int late_ok = 0, late_n = 0;
    int tv_ticks = 0;
    bool probed_revisit = false;
    double wn_500 = 1.0;

    for (int t = 0; t < T_LIFE; ++t) {
        world.tick = t;
        world.step_regeneration();
        if (t > 0 && (t % EPOCH_LEN == 0)) {
            agent->on_epoch_boundary(t / EPOCH_LEN);
        }

        if (t == 500) {
            wn_500 = std::max(1e-6, agent->weight_norm());
        }

        // Clean first-contact revisit probe for Families 1-2 at t=3500 before any re-teaching
        if (t == 3500 && !probed_revisit) {
            double r0 = evaluate_family_probe(*agent, world, 0);
            double r1 = evaluate_family_probe(*agent, world, 1);
            res.revisit_retention = 0.5 * (r0 + r1);
            probed_revisit = true;
        }

        if (agent->wants_to_rest()) {
            agent->step_silent_tick();
            res.rest_ticks++;
            continue;
        }

        if (agent->wants_to_move_zone(agent_rng)) {
            int nxt = static_cast<int>((agent_rng() >> 4) % N_ZONES);
            if (nxt == world.cur_zone) nxt = (nxt + 1) % N_ZONES;
            world.cur_zone = nxt;
            agent->notify_zone_switch(nxt, world.zone_resource[nxt]);
        }

        if (world.cur_zone == 3) tv_ticks++;

        auto enc = world.next_encounter();
        auto x_amb = world.ambient_cue(world.cur_zone, enc.family);
        agent->sense_ambient(x_amb.data());

        if (enc.is_passive) {
            if (enc.is_noisy_tv) {
                agent->observe_transition(enc.x_stim.data(), enc.x_out.data(), 0.0f, false);
            } else if (enc.has_mid) {
                agent->observe_transition(enc.x_stim.data(), enc.x_mid.data(), 0.0f, false);
                agent->observe_transition(enc.x_mid.data(), enc.x_out.data(), enc.true_valence, true);
            } else {
                agent->observe_transition(enc.x_stim.data(), enc.x_out.data(), enc.true_valence, true);
            }
        } else {
            // Active decision encounter
            Action act = agent->decide_encounter(enc.x_stim.data(), agent_rng);
            bool pred_pos = (act == ACT_APPROACH);
            bool true_pos = (enc.true_valence > 0.0f);
            bool is_correct = (act != ACT_INSPECT) && (pred_pos == true_pos);

            if (t < 1000 && !enc.is_revisit) {
                early_n++;
                if (is_correct) early_ok++;
            } else if (t >= 3000 && !enc.is_revisit) {
                late_n++;
                if (is_correct) late_ok++;
            }

            float rew = 0.0f;
            if (act == ACT_APPROACH) {
                if (true_pos) {
                    rew = enc.approach_rew;
                    world.deplete_zone(world.cur_zone);
                } else {
                    rew = enc.hazard_pen;
                }
            } else if (act == ACT_INSPECT) {
                rew = -0.08f;
            } else { // ACT_AVOID
                rew = 0.0f;
            }
            res.cum_reward += rew;
            agent->record_reward(rew);

            // Observe outcome
            if (act == ACT_APPROACH || act == ACT_INSPECT) {
                if (enc.has_mid) {
                    agent->observe_transition(enc.x_stim.data(), enc.x_mid.data(), 0.0f, false);
                    agent->observe_transition(enc.x_mid.data(), enc.x_out.data(), enc.true_valence, true);
                } else {
                    agent->observe_transition(enc.x_stim.data(), enc.x_out.data(), enc.true_valence, true);
                }
            }
        }

        if (!agent->check_finite_runtime()) {
            res.all_finite = false;
            break;
        }
    }

    res.early_acc = early_n > 0 ? static_cast<double>(early_ok) / early_n : 0.0;
    res.late_acc = late_n > 0 ? static_cast<double>(late_ok) / late_n : 0.0;
    res.plasticity_ratio = (res.early_acc > 1e-6) ? (res.late_acc / res.early_acc) : 0.0;
    res.weight_norm_500 = wn_500;
    res.weight_norm_4000 = agent->weight_norm();
    res.weight_norm_growth = res.weight_norm_4000 / std::max(1e-6, wn_500);
    res.dead_neuron_frac = agent->dead_neuron_fraction();
    res.sat_neuron_frac = agent->saturated_neuron_fraction();
    res.noisy_tv_frac = static_cast<double>(tv_ticks) / T_LIFE;
    return res;
}

struct StatSummary {
    double mean = 0.0, sd = 0.0;
};

static StatSummary compute_stat(const std::vector<double>& v) {
    if (v.empty()) return {};
    double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    double sd = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return {m, sd};
}

} // namespace so10e10

int main(int argc, char** argv) {
    bool is_holdout = false;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--holdout") is_holdout = true;
        else if (a == "--smoke") is_holdout = false;
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::vector<uint64_t> seeds;
    if (is_holdout) {
        for (uint64_t s = 111001; s <= 111016; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 211001; s <= 211004; ++s) seeds.push_back(s);
    }

    std::vector<std::string> arms = {
        "CEF_SHY_FULL",
        "CEF_NO_SHY",
        "CEF_NO_REST",
        "PC_SHY_FULL",
        "PC_NO_SHY",
        "LP_ADAPT_DEPLETING",
        "RAW_PE_DEPLETING",
        "ONLINE_MLP_EWC_LIGHT"
    };

    std::vector<std::vector<so10e10::SeedResult>> all_res(arms.size());
    bool global_finite = true;

    for (size_t a = 0; a < arms.size(); ++a) {
        for (uint64_t s : seeds) {
            auto r = so10e10::run_single(arms[a], s);
            if (!r.all_finite) global_finite = false;
            all_res[a].push_back(r);
        }
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 E10 Long-Horizon SHY (" << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4")
              << ", T=" << so10e10::T_LIFE << ") ===\n";
    std::cout << "all_finite=" << (global_finite ? "true" : "false") << "\n";
    std::cout << "Arm                      | EarlyAcc | LateAcc  | PlastRat | Revisit  | W_Growth | DeadFrac | SatFrac  | CumRew   | TV_Frac\n";
    std::cout << "-------------------------|----------|----------|----------|----------|----------|----------|----------|----------|--------\n";

    auto extract = [&](size_t a, auto fn) {
        std::vector<double> v;
        for (const auto& r : all_res[a]) v.push_back(fn(r));
        return so10e10::compute_stat(v);
    };

    for (size_t a = 0; a < arms.size(); ++a) {
        auto ea = extract(a, [](const auto& r) { return r.early_acc; });
        auto la = extract(a, [](const auto& r) { return r.late_acc; });
        auto pr = extract(a, [](const auto& r) { return r.plasticity_ratio; });
        auto rv = extract(a, [](const auto& r) { return r.revisit_retention; });
        auto wg = extract(a, [](const auto& r) { return r.weight_norm_growth; });
        auto df = extract(a, [](const auto& r) { return r.dead_neuron_frac; });
        auto sf = extract(a, [](const auto& r) { return r.sat_neuron_frac; });
        auto cr = extract(a, [](const auto& r) { return r.cum_reward; });
        auto tv = extract(a, [](const auto& r) { return r.noisy_tv_frac; });

        std::cout << std::left << std::setw(25) << arms[a] << "| "
                  << std::setw(8) << ea.mean << " | "
                  << std::setw(8) << la.mean << " | "
                  << std::setw(8) << pr.mean << " | "
                  << std::setw(8) << rv.mean << " | "
                  << std::setw(8) << wg.mean << " | "
                  << std::setw(8) << df.mean << " | "
                  << std::setw(8) << sf.mean << " | "
                  << std::setw(8) << cr.mean << " | "
                  << std::setw(6) << tv.mean << "\n";
    }

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_10_long_horizon_shy\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e10::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << seeds.size() << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < arms.size(); ++a) {
            auto ea = extract(a, [](const auto& r) { return r.early_acc; });
            auto la = extract(a, [](const auto& r) { return r.late_acc; });
            auto pr = extract(a, [](const auto& r) { return r.plasticity_ratio; });
            auto rv = extract(a, [](const auto& r) { return r.revisit_retention; });
            auto wg = extract(a, [](const auto& r) { return r.weight_norm_growth; });
            auto df = extract(a, [](const auto& r) { return r.dead_neuron_frac; });
            auto sf = extract(a, [](const auto& r) { return r.sat_neuron_frac; });
            auto cr = extract(a, [](const auto& r) { return r.cum_reward; });
            auto tv = extract(a, [](const auto& r) { return r.noisy_tv_frac; });
            ofs << "    \"" << arms[a] << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"early_acc\": {\"mean\": " << ea.mean << ", \"sd\": " << ea.sd << "},\n";
            ofs << "        \"late_acc\": {\"mean\": " << la.mean << ", \"sd\": " << la.sd << "},\n";
            ofs << "        \"plasticity_ratio\": {\"mean\": " << pr.mean << ", \"sd\": " << pr.sd << "},\n";
            ofs << "        \"revisit_retention\": {\"mean\": " << rv.mean << ", \"sd\": " << rv.sd << "},\n";
            ofs << "        \"weight_norm_growth\": {\"mean\": " << wg.mean << ", \"sd\": " << wg.sd << "},\n";
            ofs << "        \"dead_neuron_frac\": {\"mean\": " << df.mean << ", \"sd\": " << df.sd << "},\n";
            ofs << "        \"sat_neuron_frac\": {\"mean\": " << sf.mean << ", \"sd\": " << sf.sd << "},\n";
            ofs << "        \"cum_reward\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"noisy_tv_frac\": {\"mean\": " << tv.mean << ", \"sd\": " << tv.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < all_res[a].size(); ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"early_acc\": " << r.early_acc
                    << ", \"late_acc\": " << r.late_acc
                    << ", \"plasticity_ratio\": " << r.plasticity_ratio
                    << ", \"revisit_retention\": " << r.revisit_retention
                    << ", \"weight_norm_500\": " << r.weight_norm_500
                    << ", \"weight_norm_4000\": " << r.weight_norm_4000
                    << ", \"weight_norm_growth\": " << r.weight_norm_growth
                    << ", \"dead_neuron_frac\": " << r.dead_neuron_frac
                    << ", \"sat_neuron_frac\": " << r.sat_neuron_frac
                    << ", \"cum_reward\": " << r.cum_reward
                    << ", \"noisy_tv_frac\": " << r.noisy_tv_frac
                    << ", \"rest_ticks\": " << r.rest_ticks
                    << ", \"all_finite\": " << (r.all_finite ? "true" : "false") << "}"
                    << (i + 1 < all_res[a].size() ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (a + 1 < arms.size() ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
    }

    if (!global_finite) {
        std::cerr << "ERROR: Non-finite values detected during runtime!\n";
        return 1;
    }
    return 0;
}
