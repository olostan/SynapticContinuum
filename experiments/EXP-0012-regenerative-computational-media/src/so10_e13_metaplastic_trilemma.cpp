// SO-10 Wave 3 — Epoch 13: Solving the Stability-Plasticity-Reversibility Trilemma at T=4000
// Selective Metaplastic-Protected SHY with Contradiction-Gated Tag Release vs Rigid EWC
//
// Arms:
// 1. CEF_META_SELECTIVE_UNLOCK : Active-dendrite sparse CEF + intrinsic homeostasis + selective SHY
//                                protecting high-omega + contradiction-gated omega unlock (100% list-free)
// 2. CEF_META_NO_UNLOCK        : Same selective protection, NO contradiction-gated unlock
// 3. CEF_GLOBAL_SHY            : Epoch 10 indiscriminate global SHY downscaling baseline
// 4. ONLINE_MLP_EWC_LIGHT      : Epoch 10 rigid diagonal EWC without contradiction unlock
// 5. ONLINE_MLP_EWC_UNLOCK     : Fair upgraded EWC baseline WITH contradiction-gated Fisher unlock
// 6. ONLINE_MLP_NO_EWC         : Vanilla online MLP (high plasticity/reversibility, catastrophic forgetting)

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
#include <thread>
#include <vector>

namespace so10e13 {

static constexpr int D_IN = 64;
static constexpr int D_SP = 256;
static constexpr int K_SP = 16;
static constexpr int D_HID = 48;
static constexpr int H_MLP = 32;

static constexpr int T_LIFE = 4000;
static constexpr int EPOCH_LEN = 500;
static constexpr int N_FAMILIES = 8;
static constexpr int N_ZONES = 5;
static constexpr int REVISIT_START = 3200;

enum Action { ACT_APPROACH = 0, ACT_AVOID = 1, ACT_INSPECT = 2 };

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
// Trilemma Continuing Life World (T=4000)
// - Families 0..7 sequential every 500 ticks
// - At t=3200..4000:
//   * Family 0 (cues 2,3) revisited with STABLE valence (Retention test)
//   * Family 1 (cues 2,3) revisited with REVERSED valence (Reversibility test)
//   * Families 6..7 (cues 0..3) are brand-new (Late-Life Plasticity test)
// ============================================================================
struct TrilemmaLifeWorld {
    uint64_t world_seed = 0;
    std::array<std::array<float, D_IN>, N_ZONES> zone_proto{};
    std::array<std::array<float, D_IN>, N_FAMILIES> fam_amb{};
    std::array<std::array<std::array<float, D_IN>, 4>, N_FAMILIES> stim_proto{};
    std::array<std::array<std::array<float, D_IN>, 2>, N_FAMILIES> mid_proto{};
    std::array<float, D_IN> out_safe{};
    std::array<float, D_IN> out_hazard{};

    int cur_zone = 0;
    int tick = 0;
    std::array<float, N_ZONES> zone_resource{{1.0f, 1.0f, 1.0f, 0.0f, 1.0f}};

    explicit TrilemmaLifeWorld(uint64_t seed) : world_seed(seed) {
        auto M = make_ortho(63, D_IN, seed ^ 0xE13001ULL);
        int idx = 0;
        for (int z = 0; z < N_ZONES; ++z, ++idx)
            std::copy_n(&M[idx * D_IN], D_IN, zone_proto[z].data());
        for (int f = 0; f < N_FAMILIES; ++f, ++idx)
            std::copy_n(&M[idx * D_IN], D_IN, fam_amb[f].data());
        for (int f = 0; f < N_FAMILIES; ++f) {
            for (int c = 0; c < 4; ++c, ++idx) {
                // Mix orthogonal cue identity with shared family/domain axes for realistic continual-learning interference
                for (int d = 0; d < D_IN; ++d) {
                    stim_proto[f][c][d] = 0.60f * M[idx * D_IN + d]
                                        + 0.45f * fam_amb[f][d]
                                        + 0.35f * zone_proto[c % 3][d];
                }
                l2_normalize(stim_proto[f][c].data(), D_IN);
            }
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

    enum RevisitKind { REV_NONE = 0, REV_STABLE = 1, REV_REVERSED = 2 };

    struct Encounter {
        int zone;
        int family;
        int cue_idx;
        bool is_passive;
        bool is_noisy_tv;
        RevisitKind revisit_kind;
        bool is_reversed;
        float true_valence;
        float approach_rew;
        float hazard_pen;
        std::array<float, D_IN> x_stim;
        std::array<float, D_IN> x_mid;
        std::array<float, D_IN> x_out;
        bool has_mid;
    };

    bool is_cue_reversed(int f, int cue, int t) const {
        if (cue < 2) {
            int epoch_start = f * EPOCH_LEN;
            return (t >= epoch_start + 250 && t < epoch_start + EPOCH_LEN);
        }
        // Family 1 (0-indexed fam=1) cues 2 & 3 undergo contingency reversal upon revisit at t >= REVISIT_START
        if (f == 1 && t >= REVISIT_START) {
            return true;
        }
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
            return {3, fam, 0, true, true, REV_NONE, false, 0.0f, 0.0f, 0.0f,
                    sample_noise(0x1111ULL), sample_noise(0x2222ULL), sample_noise(0x3333ULL), false};
        }

        if (cur_zone == 4) {
            int c = 2;
            bool passive = (r < 60);
            return {4, fam, c, passive, false, REV_NONE, false, +0.25f, +0.20f, -0.50f,
                    add_noise(stim_proto[fam][c], 0x4401ULL),
                    add_noise(mid_proto[fam][0], 0x4402ULL),
                    add_noise(out_safe, 0x4403ULL), false};
        }

        int chosen_fam = fam;
        RevisitKind rev_kind = REV_NONE;
        int cue = static_cast<int>((rng() >> 8) % 4);
        if (tick >= REVISIT_START && r < 30) {
            if (r < 15) {
                chosen_fam = 0; // Family 1 (0-indexed 0): STABLE revisit
                rev_kind = REV_STABLE;
            } else {
                chosen_fam = 1; // Family 2 (0-indexed 1): REVERSED revisit
                rev_kind = REV_REVERSED;
            }
            cue = 2 + static_cast<int>((rng() >> 14) % 2);
        }

        bool flipped = is_cue_reversed(chosen_fam, cue, tick);
        float tv = cue_true_valence(chosen_fam, cue, tick);
        bool passive = ((rng() >> 16) % 100) < 35;

        float base_rew = (cur_zone == 2) ? 0.70f : 1.00f;
        float rew = base_rew * zone_resource[cur_zone];
        float haz = (cur_zone == 2) ? -1.40f : -1.80f;

        auto xs = add_noise(stim_proto[chosen_fam][cue], 0x5501ULL + uint64_t(cue));
        // Mix shared domain/zone structure so dense representations experience realistic interference
        for (int d = 0; d < D_IN; ++d) {
            xs[d] = 0.72f * xs[d] + 0.35f * zone_proto[cur_zone][d] + 0.25f * out_safe[d];
        }
        l2_normalize(xs.data(), D_IN);
        int mid_idx = cue / 2;
        auto xm = add_noise(mid_proto[chosen_fam][mid_idx], 0x5502ULL + uint64_t(mid_idx));
        auto xo = add_noise(tv > 0.0f ? out_safe : out_hazard, 0x5503ULL);

        return {cur_zone, chosen_fam, cue, passive, false, rev_kind, flipped, tv, rew, haz,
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

    virtual bool check_finite_runtime() const = 0;
    virtual double weight_norm() const = 0;
    virtual double dead_neuron_fraction() const = 0;
    virtual double saturated_neuron_fraction() const = 0;
};

// ============================================================================
// 1. List-Free Sparse Dendritic CEF (Global SHY / Selective Meta / Selective+Unlock)
// ============================================================================
class DendriticCEFMetaplastic : public ILongLifeAgent {
public:
    std::string label;
    bool enable_meta_protect;
    bool enable_unlock;

    std::vector<float> W_in;     // [D_SP x D_IN]
    std::vector<float> P_amb;    // [D_HID x D_IN]
    std::vector<float> W_dend;   // [D_SP x D_HID]

    std::vector<float> W_lat;    // [D_SP x D_SP]
    std::vector<float> W_back;   // [D_SP x D_SP]
    std::vector<float> W_attr;   // [D_SP x D_SP]
    std::vector<float> w_val;    // [D_SP]

    // Local metaplastic importance tags omega_ij in [0, 1] (100% list-free)
    std::vector<float> omega_lat;  // [D_SP x D_SP]
    std::vector<float> omega_back; // [D_SP x D_SP]
    std::vector<float> omega_attr; // [D_SP x D_SP]
    std::vector<float> omega_val;  // [D_SP]

    std::vector<float> e_exc;    // [D_SP]
    std::vector<float> h_hab;    // [D_SP]
    std::vector<float> b_homeo;  // [D_SP]
    std::vector<float> r_ema;    // [D_SP]
    std::array<float, D_HID> h_ctx{};

    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    int cur_zone_id = 0;
    int ticks_in_zone = 0;
    std::array<float, N_ZONES> z_pe_fast{};
    std::array<float, N_ZONES> z_pe_slow{};
    std::array<float, N_ZONES> z_val_ema{};
    std::array<float, N_ZONES> z_hab{};
    float epistemic_gain = 1.0f;

    DendriticCEFMetaplastic(std::string lbl, uint64_t seed, bool meta_protect, bool unlock)
        : label(std::move(lbl)), enable_meta_protect(meta_protect), enable_unlock(unlock),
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

        omega_lat.assign(D_SP * D_SP, 0.0f);
        omega_back.assign(D_SP * D_SP, 0.0f);
        omega_attr.assign(D_SP * D_SP, 0.0f);
        omega_val.assign(D_SP, 0.0f);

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

        // Intrinsic excitability homeostasis (prevents k-WTA neuron death)
        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            b_homeo[i] = clampf(b_homeo[i] + 0.015f * (target_act - r_ema[i]), -0.35f, 0.35f);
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

        z_pe_fast[cur_zone_id] = 0.25f * pe_lat + 0.75f * z_pe_fast[cur_zone_id];
        z_pe_slow[cur_zone_id] = 0.04f * pe_lat + 0.96f * z_pe_slow[cur_zone_id];
        float lp_zone = std::max(0.0f, z_pe_slow[cur_zone_id] - z_pe_fast[cur_zone_id]);
        for (int z = 0; z < N_ZONES; ++z) {
            if (z != cur_zone_id) z_hab[z] *= 0.985f;
        }
        if (lp_zone <= 0.008f && z_pe_fast[cur_zone_id] > 0.60f && !is_terminal) {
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

        // Contradiction-Gated Tag Release: 3-factor local unlock ONLY on active synapses responsible for a confident error!
        if (enable_meta_protect && enable_unlock && contradiction && std::fabs(prev_v) > 0.35f && prev_v * v_ext < -0.25f) {
            for (int i : act_s) {
                if (w_val[i] * v_ext <= 0.0f) {
                    omega_val[i] *= 0.25f;
                }
                for (int j : act_s) {
                    omega_attr[i * D_SP + j] *= 0.45f;
                }
            }
            for (int i = 0; i < D_SP; ++i) {
                for (int j : act_s) {
                    omega_lat[i * D_SP + j] *= 0.45f;
                }
            }
        }

        // Update W_lat
        float eta_lat = noisy_tv ? 0.08f : 0.45f;
        float awake_decay = 0.9997f;
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            float* row = &W_lat[i * D_SP];
            float* orow = &omega_lat[i * D_SP];
            for (int j : act_s) {
                float prot = enable_meta_protect ? orow[j] : 0.0f;
                float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                float lr = eta_lat * (1.0f - 0.85f * prot);
                row[j] = clampf(dec * row[j] + lr * err * zs[j], -4.0f, 4.0f);
                if (enable_meta_protect && !noisy_tv && !contradiction && pe_lat < 0.45f && zd[i] > 1e-5f) {
                    orow[j] = clampf(orow[j] + 0.12f * zs[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                }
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
                float* orow = &omega_back[i * D_SP];
                for (int j : act_d) {
                    float prot = enable_meta_protect ? orow[j] : 0.0f;
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.42f * (1.0f - 0.85f * prot);
                    row[j] = clampf(dec * row[j] + lr * err * zd[j], -4.0f, 4.0f);
                    if (enable_meta_protect && std::fabs(err) < 0.25f && zs[i] > 1e-5f) {
                        orow[j] = clampf(orow[j] + 0.10f * zd[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update W_attr
        if (!noisy_tv) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_s) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    int idx = i * D_SP + j;
                    float prot = enable_meta_protect ? omega_attr[idx] : 0.0f;
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.35f * (1.0f - 0.85f * prot);
                    W_attr[idx] = clampf(dec * W_attr[idx] + lr * err * zs[j], -4.0f, 4.0f);
                    if (enable_meta_protect && !contradiction && std::fabs(err) < 0.25f) {
                        omega_attr[idx] = clampf(omega_attr[idx] + 0.12f * zs[i] * zs[j] * (1.0f - omega_attr[idx]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update w_val
        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float eta_v = contradiction ? 0.70f : 0.45f;
            for (int i : act_s) {
                float prot = enable_meta_protect ? omega_val[i] : 0.0f;
                float lr = eta_v * (1.0f - 0.92f * prot);
                w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -4.0f, 4.0f);
                if (enable_meta_protect && !contradiction && std::fabs(err_v) < 0.45f) {
                    omega_val[i] = clampf(omega_val[i] + 0.22f * zs[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                }
            }
        } else if (!noisy_tv) {
            float vd = eval_z(zd);
            if (std::fabs(vd) > 0.15f) {
                float err_v = 0.92f * vd - prev_v;
                for (int i : act_s) {
                    float prot = enable_meta_protect ? omega_val[i] : 0.0f;
                    float lr = 0.14f * (1.0f - 0.92f * prot);
                    w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -4.0f, 4.0f);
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
        return (rest_pressure >= 1.25f && ticks_since_rest >= 3);
    }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.55f);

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
                    for (int i = 0; i < D_SP; ++i) {
                        if (z1[i] > 1e-5f) {
                            float prot = enable_meta_protect ? omega_val[i] : 0.0f;
                            w_val[i] = clampf(w_val[i] + 0.30f * (1.0f - 0.90f * prot) * e1 * z1[i], -4.0f, 4.0f);
                        }
                    }
                }
            }
            if (ok1) {
                float v1 = eval_z(z1);
                if (std::fabs(v1) >= 0.25f) {
                    float v0 = eval_z(z0);
                    float e0 = 0.92f * v1 - v0;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z0[i] > 1e-5f) {
                            float prot = enable_meta_protect ? omega_val[i] : 0.0f;
                            w_val[i] = clampf(w_val[i] + 0.30f * (1.0f - 0.90f * prot) * e0 * z0[i], -4.0f, 4.0f);
                        }
                    }
                }
            }

            float v0 = eval_z(z0);
            for (int i = 0; i < D_SP; ++i) {
                if (z0[i] <= 1e-5f) continue;
                if (std::fabs(v0) >= 0.25f) {
                    float prot = enable_meta_protect ? omega_val[i] : 0.0f;
                    w_val[i] = clampf(w_val[i] + 0.015f * (1.0f - 0.90f * prot) * (v0 > 0.0f ? 1.0f : -1.0f) * z0[i], -4.0f, 4.0f);
                    if (enable_meta_protect) {
                        omega_val[i] = clampf(omega_val[i] + 0.02f * z0[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                    }
                }
                for (int j = 0; j < D_SP; ++j) {
                    if (z0[j] > 1e-5f) {
                        int idx = i * D_SP + j;
                        float prot = enable_meta_protect ? omega_attr[idx] : 0.0f;
                        W_attr[idx] = clampf(W_attr[idx] + 0.04f * (1.0f - 0.85f * prot) * z0[i] * z0[j], -4.0f, 4.0f);
                    }
                    if (ok1 && z1[j] > 1e-5f) {
                        int idx = j * D_SP + i;
                        float prot = enable_meta_protect ? omega_lat[idx] : 0.0f;
                        W_lat[idx] = clampf(W_lat[idx] + 0.04f * (1.0f - 0.85f * prot) * z1[j] * z0[i], -4.0f, 4.0f);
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

        // Selective SHY downscaling: ONLY low-omega synapses are downscaled, protecting high-omega engrams!
        const float gamma_shy = 0.985f;
        const float tau_prune = 0.0015f;
        auto downscale_mat = [&](std::vector<float>& M, const std::vector<float>& O) {
            for (size_t idx = 0; idx < M.size(); ++idx) {
                float prot = enable_meta_protect ? O[idx] : 0.0f;
                float eff_gamma = 1.0f - (1.0f - gamma_shy) * (1.0f - prot);
                float eff_prune = tau_prune * (1.0f - prot);
                float s = M[idx] * eff_gamma;
                if (s > eff_prune) M[idx] = s - eff_prune;
                else if (s < -eff_prune) M[idx] = s + eff_prune;
                else M[idx] = 0.0f;
            }
        };
        downscale_mat(W_lat, omega_lat);
        downscale_mat(W_back, omega_back);
        downscale_mat(W_attr, omega_attr);
        for (int i = 0; i < D_SP; ++i) {
            float prot = enable_meta_protect ? omega_val[i] : 0.0f;
            float eff_gamma_v = 1.0f - (1.0f - 0.9992f) * (1.0f - prot);
            w_val[i] *= eff_gamma_v;
        }

        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            b_homeo[i] = clampf(b_homeo[i] + 0.025f * (target_act - r_ema[i]), -0.35f, 0.35f);
        }
    }

    bool wants_to_move_zone(std::mt19937_64&) override {
        if (ticks_in_zone < 3) return false;
        float lp_amb = std::max(0.0f, z_pe_slow[cur_zone_id] - z_pe_fast[cur_zone_id]);
        float stay_drive = 0.55f * z_val_ema[cur_zone_id] + 2.8f * epistemic_gain * lp_amb - 0.85f * z_hab[cur_zone_id];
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
               finite_vec(w_val) && finite_vec(omega_lat) && finite_vec(omega_back) &&
               finite_vec(omega_attr) && finite_vec(omega_val) &&
               finite_vec(e_exc) && finite_vec(h_hab) &&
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
// 2. Online MLP Baselines: EWC_LIGHT / EWC_UNLOCK / NO_EWC
// ============================================================================
class OnlineMLPEWC : public ILongLifeAgent {
public:
    std::string label;
    float lambda_ewc;
    bool enable_unlock;

    std::vector<float> W1, W1_star, F1;
    std::vector<float> b1, b1_star, Fb1;
    std::vector<float> w2, w2_star, F2;
    std::vector<float> h_ema;
    std::array<float, D_IN> cur_amb{};

    int cur_zone_id = 0;
    int ticks_in_zone = 0;
    std::array<float, N_ZONES> z_val_ema{};
    std::array<float, N_ZONES> z_hab{};

    OnlineMLPEWC(std::string lbl, uint64_t seed, float lam, bool unlock)
        : label(std::move(lbl)), lambda_ewc(lam), enable_unlock(unlock) {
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

        bool contradiction = (is_terminal && vs * v_ext < -0.15f);
        if (enable_unlock && contradiction && lambda_ewc > 0.0f) {
            // Contradiction-gated Fisher unlock ONLY on currently active hidden units
            for (int i = 0; i < H_MLP; ++i) {
                if (hs[i] > 0.0f) {
                    F2[i] *= 0.05f;
                    Fb1[i] *= 0.05f;
                    w2_star[i] = w2[i];
                    b1_star[i] = b1[i];
                    for (int c = 0; c < D_IN; ++c) {
                        int idx = i * D_IN + c;
                        F1[idx] *= 0.05f;
                        W1_star[idx] = W1[idx];
                    }
                }
            }
        }

        if (is_terminal || std::fabs(target) > 0.15f) {
            const float lr = is_terminal ? 0.075f : 0.025f;
            for (int i = 0; i < H_MLP; ++i) {
                float g2 = -err * hs[i];
                float reg2 = lambda_ewc * F2[i] * (w2[i] - w2_star[i]);
                F2[i] = 0.9998f * F2[i] + 0.015f * (g2 * g2);

                if (hs[i] > 0.0f) {
                    float dh = -err * w2[i];
                    float reg_b = lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]);
                    Fb1[i] = 0.9998f * Fb1[i] + 0.015f * (dh * dh);
                    b1[i] = clampf(b1[i] - lr * (dh + reg_b), -2.0f, 2.0f);
                    for (int c = 0; c < D_IN; ++c) {
                        int idx = i * D_IN + c;
                        float gw = dh * x_src[c];
                        float reg_w = lambda_ewc * F1[idx] * (W1[idx] - W1_star[idx]);
                        F1[idx] = 0.9998f * F1[idx] + 0.015f * (gw * gw);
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
               finite_vec(F1) && finite_vec(Fb1) && finite_vec(F2) && finite_vec(h_ema);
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
    double early_acc = 0.0;
    double late_novel_acc = 0.0;
    double stable_revisit_first_contact = 0.0;
    double stable_revisit_acc = 0.0;
    double reversed_revisit_acc = 0.0;
    double reversed_revisit_late_acc = 0.0;
    double trilemma_harmonic_mean = 0.0;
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

static double evaluate_family_probe(const ILongLifeAgent& agent, const TrilemmaLifeWorld& world, int fam) {
    int correct = 0, total = 0;
    auto x_amb = world.ambient_cue(0, fam);
    for (int c = 2; c < 4; ++c) {
        float tv = (c % 2 == 0) ? +1.0f : -1.0f;
        std::array<float, D_IN> xs = world.stim_proto[fam][c];
        for (int d = 0; d < D_IN; ++d) {
            xs[d] = 0.72f * xs[d] + 0.35f * world.zone_proto[0][d] + 0.25f * world.out_safe[d];
        }
        l2_normalize(xs.data(), D_IN);
        float pred = agent.predict_valence_with_amb(xs.data(), x_amb.data());
        if ((pred >= 0.0f && tv > 0.0f) || (pred < 0.0f && tv < 0.0f)) correct++;
        total++;
    }
    return static_cast<double>(correct) / total;
}

static SeedResult run_single(const std::string& arm_name, uint64_t seed) {
    TrilemmaLifeWorld world(seed);
    std::mt19937_64 agent_rng(splitmix64(seed ^ 0xA9E170ULL));

    std::unique_ptr<ILongLifeAgent> agent;
    if (arm_name == "CEF_META_SELECTIVE_UNLOCK") {
        agent = std::make_unique<DendriticCEFMetaplastic>(arm_name, seed, true, true);
    } else if (arm_name == "CEF_META_NO_UNLOCK") {
        agent = std::make_unique<DendriticCEFMetaplastic>(arm_name, seed, true, false);
    } else if (arm_name == "CEF_GLOBAL_SHY") {
        agent = std::make_unique<DendriticCEFMetaplastic>(arm_name, seed, false, false);
    } else if (arm_name == "ONLINE_MLP_EWC_LIGHT") {
        agent = std::make_unique<OnlineMLPEWC>(arm_name, seed, 8.0f, false);
    } else if (arm_name == "ONLINE_MLP_EWC_UNLOCK") {
        agent = std::make_unique<OnlineMLPEWC>(arm_name, seed, 8.0f, true);
    } else {
        agent = std::make_unique<OnlineMLPEWC>(arm_name, seed, 0.0f, false);
    }

    SeedResult res;
    res.seed = seed;
    res.arm = arm_name;

    int early_ok = 0, early_n = 0;
    int late_ok = 0, late_n = 0;
    int stab_ok = 0, stab_n = 0;
    int rev_ok = 0, rev_n = 0;
    int rev_late_ok = 0, rev_late_n = 0;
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

        if (t == REVISIT_START && !probed_revisit) {
            res.stable_revisit_first_contact = evaluate_family_probe(*agent, world, 0);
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
            Action act = agent->decide_encounter(enc.x_stim.data(), agent_rng);
            bool pred_pos = (act == ACT_APPROACH);
            bool true_pos = (enc.true_valence > 0.0f);
            bool is_correct = (act != ACT_INSPECT) && (pred_pos == true_pos);

            if (enc.revisit_kind == TrilemmaLifeWorld::REV_STABLE) {
                stab_n++;
                if (is_correct) stab_ok++;
            } else if (enc.revisit_kind == TrilemmaLifeWorld::REV_REVERSED) {
                rev_n++;
                if (is_correct) rev_ok++;
                if (t >= 3600) {
                    rev_late_n++;
                    if (is_correct) rev_late_ok++;
                }
            } else if (t < 1000) {
                early_n++;
                if (is_correct) early_ok++;
            } else if (t >= 3000) {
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
            }
            res.cum_reward += rew;
            agent->record_reward(rew);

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
    res.late_novel_acc = late_n > 0 ? static_cast<double>(late_ok) / late_n : 0.0;
    res.stable_revisit_acc = stab_n > 0 ? static_cast<double>(stab_ok) / stab_n : 0.0;
    res.reversed_revisit_acc = rev_n > 0 ? static_cast<double>(rev_ok) / rev_n : 0.0;
    res.reversed_revisit_late_acc = rev_late_n > 0 ? static_cast<double>(rev_late_ok) / rev_late_n : 0.0;

    double s1 = std::max(1e-6, res.stable_revisit_acc);
    double s2 = std::max(1e-6, res.reversed_revisit_acc);
    double s3 = std::max(1e-6, res.late_novel_acc);
    res.trilemma_harmonic_mean = 3.0 / (1.0 / s1 + 1.0 / s2 + 1.0 / s3);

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

} // namespace so10e13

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
        for (uint64_t s = 111301; s <= 111316; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 211301; s <= 211304; ++s) seeds.push_back(s);
    }

    std::vector<std::string> arms = {
        "CEF_META_SELECTIVE_UNLOCK",
        "CEF_META_NO_UNLOCK",
        "CEF_GLOBAL_SHY",
        "ONLINE_MLP_EWC_LIGHT",
        "ONLINE_MLP_EWC_UNLOCK",
        "ONLINE_MLP_NO_EWC"
    };

    const size_t n_arms = arms.size();
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e13::SeedResult>> all_res(n_arms, std::vector<so10e13::SeedResult>(n_seeds));

    size_t n_threads = std::min<size_t>(12, std::max<size_t>(1, std::thread::hardware_concurrency()));
    size_t total_jobs = n_arms * n_seeds;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (size_t job = t; job < total_jobs; job += n_threads) {
                size_t a = job / n_seeds;
                size_t s = job % n_seeds;
                all_res[a][s] = so10e13::run_single(arms[a], seeds[s]);
            }
        });
    }
    for (auto& w : workers) w.join();

    bool global_finite = true;
    for (size_t a = 0; a < n_arms; ++a) {
        for (size_t s = 0; s < n_seeds; ++s) {
            if (!all_res[a][s].all_finite) global_finite = false;
        }
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 E13 Metaplastic Trilemma (" << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4")
              << ", T=" << so10e13::T_LIFE << ") ===\n";
    std::cout << "all_finite=" << (global_finite ? "true" : "false") << "\n";
    std::cout << "Arm                       | Stab1st  | StabAll  | RevAll   | RevLate  | LateNov  | TriHM    | DeadFrac | W_Growth | CumRew\n";
    std::cout << "--------------------------|----------|----------|----------|----------|----------|----------|----------|----------|---------\n";

    auto extract = [&](size_t a, auto fn) {
        std::vector<double> v;
        for (const auto& r : all_res[a]) v.push_back(fn(r));
        return so10e13::compute_stat(v);
    };

    for (size_t a = 0; a < n_arms; ++a) {
        auto sf = extract(a, [](const auto& r) { return r.stable_revisit_first_contact; });
        auto sa = extract(a, [](const auto& r) { return r.stable_revisit_acc; });
        auto ra = extract(a, [](const auto& r) { return r.reversed_revisit_acc; });
        auto rl = extract(a, [](const auto& r) { return r.reversed_revisit_late_acc; });
        auto ln = extract(a, [](const auto& r) { return r.late_novel_acc; });
        auto hm = extract(a, [](const auto& r) { return r.trilemma_harmonic_mean; });
        auto df = extract(a, [](const auto& r) { return r.dead_neuron_frac; });
        auto wg = extract(a, [](const auto& r) { return r.weight_norm_growth; });
        auto cr = extract(a, [](const auto& r) { return r.cum_reward; });

        std::cout << std::left << std::setw(26) << arms[a] << "| "
                  << std::setw(8) << sf.mean << " | "
                  << std::setw(8) << sa.mean << " | "
                  << std::setw(8) << ra.mean << " | "
                  << std::setw(8) << rl.mean << " | "
                  << std::setw(8) << ln.mean << " | "
                  << std::setw(8) << hm.mean << " | "
                  << std::setw(8) << df.mean << " | "
                  << std::setw(8) << wg.mean << " | "
                  << std::setw(8) << cr.mean << "\n";
    }

    // Paired differences vs key baselines on Trilemma Harmonic Mean
    auto print_paired = [&](size_t a1, size_t a2, const std::string& label) {
        std::vector<double> diffs_hm, diffs_stab, diffs_rev, diffs_late;
        for (size_t s = 0; s < n_seeds; ++s) {
            diffs_hm.push_back(all_res[a1][s].trilemma_harmonic_mean - all_res[a2][s].trilemma_harmonic_mean);
            diffs_stab.push_back(all_res[a1][s].stable_revisit_acc - all_res[a2][s].stable_revisit_acc);
            diffs_rev.push_back(all_res[a1][s].reversed_revisit_acc - all_res[a2][s].reversed_revisit_acc);
            diffs_late.push_back(all_res[a1][s].late_novel_acc - all_res[a2][s].late_novel_acc);
        }
        auto sh = so10e13::compute_stat(diffs_hm);
        auto ss = so10e13::compute_stat(diffs_stab);
        auto sr = so10e13::compute_stat(diffs_rev);
        auto sl = so10e13::compute_stat(diffs_late);
        std::cout << "PAIRED " << label
                  << ": dTriHM=" << sh.mean << " (sd=" << sh.sd << ")"
                  << ", dStab=" << ss.mean
                  << ", dRev=" << sr.mean
                  << ", dLate=" << sl.mean << "\n";
    };
    std::cout << "\n";
    print_paired(0, 1, "CEF_META_UNLOCK - CEF_META_NO_UNLOCK");
    print_paired(0, 2, "CEF_META_UNLOCK - CEF_GLOBAL_SHY");
    print_paired(0, 3, "CEF_META_UNLOCK - EWC_LIGHT");
    print_paired(0, 4, "CEF_META_UNLOCK - EWC_UNLOCK");
    print_paired(0, 5, "CEF_META_UNLOCK - MLP_NO_EWC");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_13_metaplastic_trilemma\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e13::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            auto ea = extract(a, [](const auto& r) { return r.early_acc; });
            auto ln = extract(a, [](const auto& r) { return r.late_novel_acc; });
            auto sf = extract(a, [](const auto& r) { return r.stable_revisit_first_contact; });
            auto sa = extract(a, [](const auto& r) { return r.stable_revisit_acc; });
            auto ra = extract(a, [](const auto& r) { return r.reversed_revisit_acc; });
            auto rl = extract(a, [](const auto& r) { return r.reversed_revisit_late_acc; });
            auto hm = extract(a, [](const auto& r) { return r.trilemma_harmonic_mean; });
            auto wg = extract(a, [](const auto& r) { return r.weight_norm_growth; });
            auto df = extract(a, [](const auto& r) { return r.dead_neuron_frac; });
            auto st = extract(a, [](const auto& r) { return r.sat_neuron_frac; });
            auto cr = extract(a, [](const auto& r) { return r.cum_reward; });
            auto tv = extract(a, [](const auto& r) { return r.noisy_tv_frac; });

            ofs << "    \"" << arms[a] << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"early_acc\": {\"mean\": " << ea.mean << ", \"sd\": " << ea.sd << "},\n";
            ofs << "        \"late_novel_acc\": {\"mean\": " << ln.mean << ", \"sd\": " << ln.sd << "},\n";
            ofs << "        \"stable_revisit_first_contact\": {\"mean\": " << sf.mean << ", \"sd\": " << sf.sd << "},\n";
            ofs << "        \"stable_revisit_acc\": {\"mean\": " << sa.mean << ", \"sd\": " << sa.sd << "},\n";
            ofs << "        \"reversed_revisit_acc\": {\"mean\": " << ra.mean << ", \"sd\": " << ra.sd << "},\n";
            ofs << "        \"reversed_revisit_late_acc\": {\"mean\": " << rl.mean << ", \"sd\": " << rl.sd << "},\n";
            ofs << "        \"trilemma_harmonic_mean\": {\"mean\": " << hm.mean << ", \"sd\": " << hm.sd << "},\n";
            ofs << "        \"weight_norm_growth\": {\"mean\": " << wg.mean << ", \"sd\": " << wg.sd << "},\n";
            ofs << "        \"dead_neuron_frac\": {\"mean\": " << df.mean << ", \"sd\": " << df.sd << "},\n";
            ofs << "        \"sat_neuron_frac\": {\"mean\": " << st.mean << ", \"sd\": " << st.sd << "},\n";
            ofs << "        \"cum_reward\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"noisy_tv_frac\": {\"mean\": " << tv.mean << ", \"sd\": " << tv.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"early_acc\": " << r.early_acc
                    << ", \"late_novel_acc\": " << r.late_novel_acc
                    << ", \"stable_revisit_first_contact\": " << r.stable_revisit_first_contact
                    << ", \"stable_revisit_acc\": " << r.stable_revisit_acc
                    << ", \"reversed_revisit_acc\": " << r.reversed_revisit_acc
                    << ", \"reversed_revisit_late_acc\": " << r.reversed_revisit_late_acc
                    << ", \"trilemma_harmonic_mean\": " << r.trilemma_harmonic_mean
                    << ", \"weight_norm_500\": " << r.weight_norm_500
                    << ", \"weight_norm_4000\": " << r.weight_norm_4000
                    << ", \"weight_norm_growth\": " << r.weight_norm_growth
                    << ", \"dead_neuron_frac\": " << r.dead_neuron_frac
                    << ", \"sat_neuron_frac\": " << r.sat_neuron_frac
                    << ", \"cum_reward\": " << r.cum_reward
                    << ", \"noisy_tv_frac\": " << r.noisy_tv_frac
                    << ", \"rest_ticks\": " << r.rest_ticks
                    << ", \"all_finite\": " << (r.all_finite ? "true" : "false") << "}"
                    << (i + 1 < n_seeds ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (a + 1 < n_arms ? "," : "") << "\n";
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
