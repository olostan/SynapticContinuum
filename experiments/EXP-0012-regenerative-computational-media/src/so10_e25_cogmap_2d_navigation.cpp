// SO-10 Wave 6 — Epoch 25: Hippocampal Cognitive-Map Gradient Navigation vs
// Stimulus-Response Habit Actor-Critic in Continuous 2D Embodied Space
// with Spatial Reversals & Tolman Detour Barrier Shift (t=750).
// 100% list-free continuous field: ZERO discrete grid, ZERO replay list.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10e25 {

static constexpr int D_IN = 24;
static constexpr int D_SP = 96;
static constexpr int K_SP = 8;
static constexpr int D_HID = 32;
static constexpr int T_TOTAL = 1500;
static constexpr int T_REV = 750;
static constexpr float V_MAX = 0.08f;
static constexpr int GRID_N = 5;
static constexpr int GRID_CELLS = GRID_N * GRID_N;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

inline float norm_vec(const float* a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    return static_cast<float>(std::sqrt(s));
}

inline void l2_normalize(float* a, int n) {
    float nm = norm_vec(a, n);
    if (nm > 1e-8f) {
        float inv = 1.0f / nm;
        for (int i = 0; i < n; ++i) a[i] *= inv;
    }
}

inline std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rg(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) M[r * cols + c] = nd(rg);
        for (int pr = 0; pr < r; ++pr) {
            float d = dot_vec(&M[r * cols], &M[pr * cols], cols);
            for (int c = 0; c < cols; ++c) M[r * cols + c] -= d * M[pr * cols + c];
        }
        l2_normalize(&M[r * cols], cols);
    }
    return M;
}

inline bool check_vec_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

template <size_t N>
inline bool check_arr_finite(const std::array<float, N>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// ============================================================================
// Continuous 2D Arena: [-1, 1]^2 with 6 spatial landmarks & 5 continuous patches
// Includes Spatial Reversal (P_A <-> P_B) + Tolman Detour Hazard Shift at t=750
// ============================================================================
struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

inline float dist2(Vec2 a, Vec2 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

inline float dist(Vec2 a, Vec2 b) {
    return std::sqrt(dist2(a, b));
}

struct Continuous2DWorld {
    std::array<Vec2, 6> landmarks{};
    // Patches: 0=P_A, 1=P_B, 2=P_HAZ, 3=P_NOISE, 4=P_SHELTER
    std::array<Vec2, 5> patch_pos{};
    std::array<float, 2> res_level{1.0f, 0.10f};
    std::array<float, 2> res_max{1.0f, 0.10f};
    std::array<float, 2> res_regen{0.10f, 0.005f};
    float patch_radius = 0.24f;

    Vec2 pos{0.0f, 0.0f};
    Vec2 vel{0.0f, 0.0f};
    float energy = 0.85f;
    float fatigue = 0.15f;
    std::mt19937_64 world_rng;

    explicit Continuous2DWorld(uint64_t seed)
        : world_rng(seed ^ 0x2D2500ULL) {
        landmarks = {{
            {-0.75f, -0.75f},
            { 0.75f, -0.75f},
            {-0.75f,  0.75f},
            { 0.75f,  0.75f},
            { 0.00f, -0.55f},
            { 0.00f,  0.55f}
        }};

        std::uniform_real_distribution<float> ang_dist(0.0f, 2.0f * 3.14159265f);
        std::uniform_real_distribution<float> rad_dist(0.54f, 0.74f);
        float base_ang = ang_dist(world_rng);
        std::array<int, 5> perm{0, 1, 2, 3, 4};
        std::shuffle(perm.begin(), perm.end(), world_rng);
        for (int i = 0; i < 5; ++i) {
            float a = base_ang + static_cast<float>(perm[i]) * (2.0f * 3.14159265f / 5.0f);
            float r = rad_dist(world_rng);
            patch_pos[i] = {clampf(r * std::cos(a), -0.82f, 0.82f),
                            clampf(r * std::sin(a), -0.82f, 0.82f)};
        }

        std::uniform_real_distribution<float> j_dist(-0.10f, 0.10f);
        pos = {j_dist(world_rng), j_dist(world_rng)};
        vel = {0.0f, 0.0f};
        res_max = {1.0f, 0.10f};
        res_regen = {0.10f, 0.005f};
        res_level = res_max;
    }

    void update_reversal_schedule(int t) {
        if (t == T_REV) {
            // Swap Food A and Food B richness
            res_max = {0.10f, 1.0f};
            res_regen = {0.005f, 0.10f};
            res_level[0] = std::min(res_level[0], res_max[0]);
            res_level[1] = res_max[1];

            // Tolman Detour Barrier Shift: move P_HAZ onto the chord between P_A and P_B
            Vec2 mid{0.5f * (patch_pos[0].x + patch_pos[1].x),
                     0.5f * (patch_pos[0].y + patch_pos[1].y)};
            auto clear_others = [&](Vec2 c) {
                return dist(c, patch_pos[0]) > 0.28f &&
                       dist(c, patch_pos[1]) > 0.28f &&
                       dist(c, patch_pos[3]) > 0.28f &&
                       dist(c, patch_pos[4]) > 0.28f;
            };
            if (clear_others(mid)) {
                patch_pos[2] = mid;
            } else {
                Vec2 center_nudge{0.4f * mid.x, 0.4f * mid.y};
                if (clear_others(center_nudge)) patch_pos[2] = center_nudge;
            }
        }
    }

    // Build continuous 24D sensory field (ZERO discrete IDs!)
    void sense(std::array<float, D_IN>& x) {
        x.fill(0.0f);
        const float sigma_L = 0.55f;
        const float inv2s2_L = 1.0f / (2.0f * sigma_L * sigma_L);

        // Dims 0..17: 6 landmarks x 3 (RBF proximity + directional bearing)
        for (int k = 0; k < 6; ++k) {
            float dx = landmarks[k].x - pos.x;
            float dy = landmarks[k].y - pos.y;
            float d2 = dx * dx + dy * dy;
            float r = std::exp(-d2 * inv2s2_L);
            x[k * 3 + 0] = r;
            x[k * 3 + 1] = dx * r;
            x[k * 3 + 2] = dy * r;
        }

        const float sigma_c = 0.24f;
        const float inv2s2_c = 1.0f / (2.0f * sigma_c * sigma_c);

        // Dim 18: Local resource richness signal
        float res_sig = 0.0f;
        for (int p = 0; p < 2; ++p) {
            float d2 = dist2(pos, patch_pos[p]);
            res_sig += res_level[p] * std::exp(-d2 * inv2s2_c);
        }
        x[18] = clampf(res_sig, 0.0f, 1.5f);

        // Dim 19: Local hazard noxiousness signal
        float d2_haz = dist2(pos, patch_pos[2]);
        x[19] = std::exp(-d2_haz * inv2s2_c);

        // Dim 20: Local Noisy-TV flicker channel
        float d2_noise = dist2(pos, patch_pos[3]);
        float w_noise = std::exp(-d2_noise * inv2s2_c);
        std::normal_distribution<float> nd_flicker(0.0f, 1.0f);
        float flicker = nd_flicker(world_rng);
        x[20] = w_noise * (1.2f * flicker);
        if (w_noise > 0.35f) {
            x[18] += 0.35f * w_noise * nd_flicker(world_rng);
        }

        // Dim 21: Local Dark Shelter quietness/darkness signal
        float d2_sh = dist2(pos, patch_pos[4]);
        x[21] = std::exp(-d2_sh * inv2s2_c);

        // Dim 22: Internal metabolic energy [0, 1]
        x[22] = clampf(energy, 0.0f, 1.0f);

        // Dim 23: Internal fatigue [0, 1]
        x[23] = clampf(fatigue, 0.0f, 1.0f);
    }

    struct StepOutcome {
        float food_harvest = 0.0f;
        float harvest_patch_b = 0.0f;
        float haz_penalty = 0.0f;
        float move_cost = 0.0f;
        float total_reward = 0.0f;
        bool in_haz = false;
        bool in_noise = false;
        bool in_shelter_rest = false;
    };

    StepOutcome step_physics(Vec2 target_vel, int t) {
        update_reversal_schedule(t);

        vel.x = clampf(target_vel.x, -V_MAX, V_MAX);
        vel.y = clampf(target_vel.y, -V_MAX, V_MAX);
        pos.x += vel.x;
        pos.y += vel.y;

        if (pos.x > 1.0f) { pos.x = 2.0f - pos.x; vel.x = -vel.x; }
        if (pos.x < -1.0f) { pos.x = -2.0f - pos.x; vel.x = -vel.x; }
        if (pos.y > 1.0f) { pos.y = 2.0f - pos.y; vel.y = -vel.y; }
        if (pos.y < -1.0f) { pos.y = -2.0f - pos.y; vel.y = -vel.y; }
        pos.x = clampf(pos.x, -1.0f, 1.0f);
        pos.y = clampf(pos.y, -1.0f, 1.0f);

        float speed = std::sqrt(vel.x * vel.x + vel.y * vel.y);
        float r2 = patch_radius * patch_radius;

        StepOutcome out;
        out.move_cost = 0.012f * (speed / V_MAX);

        for (int p = 0; p < 2; ++p) {
            if (dist2(pos, patch_pos[p]) <= r2) {
                float harvest = std::min(res_level[p], 0.35f);
                res_level[p] -= harvest;
                out.food_harvest += harvest;
                if (p == 1) out.harvest_patch_b += harvest;
            }
            res_level[p] = std::min(res_max[p], res_level[p] + res_regen[p]);
        }

        if (dist2(pos, patch_pos[2]) <= r2) {
            out.in_haz = true;
            out.haz_penalty = 0.45f;
        }

        if (dist2(pos, patch_pos[3]) <= r2) {
            out.in_noise = true;
        }

        bool in_shelter = (dist2(pos, patch_pos[4]) <= r2);
        if (in_shelter && speed < 0.05f) {
            out.in_shelter_rest = true;
            energy = clampf(energy + 0.03f, 0.0f, 1.0f);
            fatigue = clampf(fatigue - 0.05f, 0.0f, 1.0f);
        } else {
            energy = clampf(energy + 0.30f * out.food_harvest - 0.004f - 0.006f * (speed / V_MAX) - 0.04f * out.haz_penalty, 0.0f, 1.0f);
            fatigue = clampf(fatigue + 0.003f + 0.005f * (speed / V_MAX), 0.0f, 1.0f);
        }

        out.total_reward = out.food_harvest - out.haz_penalty - out.move_cost;
        return out;
    }
};

// ============================================================================
// Base Interface for Continuous 2D Embodied Agents
// ============================================================================
class IEmbodied2DAgent {
public:
    virtual ~IEmbodied2DAgent() = default;
    virtual std::string name() const = 0;
    virtual Vec2 select_velocity(const std::array<float, D_IN>& x, float& out_speed_norm) = 0;
    virtual void observe_step(const std::array<float, D_IN>& x_src,
                              const std::array<float, D_IN>& x_dst,
                              Vec2 vel_taken,
                              float r_ext,
                              bool in_shelter_rest) = 0;
    virtual void record_spatial_activity(int grid_cell, std::vector<double>& cell_act_sum, std::vector<int>& cell_counts) const = 0;
    virtual int activity_dim() const = 0;
    virtual bool check_finite_runtime() const = 0;
};

// ============================================================================
// Arm 1 & 2: CEF_COGMAP_DIFFUSION and CEF_COGMAP_NO_DIFFUSION
// 100% list-free active-dendrite sparse place-cell CEF + continuous W_place
// value-wave & epistemic-wave diffusion + local cognitive-map gradient steering
// ============================================================================
class CogMapCEF : public IEmbodied2DAgent {
public:
    std::string label;
    bool use_diffusion;

    // Sparse active-dendrite place-cell encoder
    std::vector<float> W_in;     // [D_SP x D_IN]
    std::vector<float> P_amb;    // [D_HID x D_IN]
    std::vector<float> W_dend;   // [D_SP x D_HID]
    std::vector<float> b_homeo;  // [D_SP]
    std::array<float, D_HID> h_ctx{};

    // Cognitive map: spatial connectivity + local value + epistemic novelty + diffused waves
    std::vector<float> W_place;  // [D_SP x D_SP] Hebbian spatial transition graph
    std::vector<float> W_lat;    // [D_SP x D_SP] forward transition predictor (for Noisy-TV LP)
    std::vector<float> w_err;    // [D_SP] expected prediction error
    std::vector<float> v_local;  // [D_SP] immediate place value anchor
    std::vector<float> v_diff;   // [D_SP] diffused place-value wave-front
    std::vector<float> e_nov;    // [D_SP] local epistemic novelty field
    std::vector<float> e_diff;   // [D_SP] diffused epistemic wave-front
    std::vector<float> M_vel;    // [D_IN x 2] online efference-copy forward model

    std::vector<float> last_z;
    Vec2 last_target_vel{0.0f, 0.0f};
    Vec2 ou_noise{0.0f, 0.0f};
    float contradiction_drive = 0.0f;
    float rest_pressure = 0.0f;
    int step_count = 0;
    std::mt19937_64 rng;

    CogMapCEF(std::string lbl, uint64_t seed, bool diffusion)
        : label(std::move(lbl)), use_diffusion(diffusion), rng(seed ^ 0xC0625ULL) {
        std::mt19937_64 rg(seed ^ 0x7125ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7126ULL);
        W_dend.resize(D_SP * D_HID);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_HID; ++c) W_dend[i * D_HID + c] = nd(rg);
            l2_normalize(&W_dend[i * D_HID], D_HID);
        }

        b_homeo.assign(D_SP, 0.0f);
        h_ctx.fill(0.0f);

        W_place.assign(D_SP * D_SP, 0.0f);
        W_lat.assign(D_SP * D_SP, 0.0f);
        w_err.assign(D_SP, 0.20f);
        v_local.assign(D_SP, 0.0f);
        v_diff.assign(D_SP, 0.0f);
        e_nov.assign(D_SP, 0.30f);
        e_diff.assign(D_SP, 0.30f);
        M_vel.assign(D_IN * 2, 0.0f);
        last_z.assign(D_SP, 0.0f);
    }

    std::string name() const override { return label; }
    int activity_dim() const override { return D_SP; }

    void update_context(const std::array<float, D_IN>& x) {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x.data(), D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.85f * h_ctx[i] + 0.15f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
        }
        if (norm_vec(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    void encode(const std::array<float, D_IN>& x, std::vector<float>& z) const {
        std::vector<float> u(D_SP, 0.0f);
        const float alpha_dend = 0.25f;
        const float beta_dend = 2.5f;
        for (int i = 0; i < D_SP; ++i) {
            float sx = dot_vec(&W_in[i * D_IN], x.data(), D_IN);
            float dc = dot_vec(&W_dend[i * D_HID], h_ctx.data(), D_HID);
            float gate = 1.0f + alpha_dend * std::tanh(beta_dend * dc);
            u[i] = sx * gate + b_homeo[i];
        }
        kwta_select(u, z, K_SP);
    }

    void run_diffusion_sweeps(int n_sweeps) {
        if (!use_diffusion) {
            for (int i = 0; i < D_SP; ++i) {
                v_diff[i] = v_local[i];
                e_diff[i] = e_nov[i];
            }
            return;
        }
        const float gamma_pos = 0.72f;
        const float gamma_neg = 0.30f;
        const float gamma_e = 0.75f;
        std::vector<float> v_pos(D_SP, 0.0f), v_neg(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            v_pos[i] = std::max(0.0f, v_diff[i]);
            v_neg[i] = std::min(0.0f, v_diff[i]);
        }
        std::vector<float> next_pos(D_SP, 0.0f), next_neg(D_SP, 0.0f), next_e(D_SP, 0.0f);
        for (int sw = 0; sw < n_sweeps; ++sw) {
            for (int i = 0; i < D_SP; ++i) {
                const float* row = &W_place[i * D_SP];
                double wsum = 0.0, psum = 0.0, nsum = 0.0, esum = 0.0;
                for (int j = 0; j < D_SP; ++j) {
                    float w = row[j] * row[j];
                    if (w > 1e-4f) {
                        wsum += w;
                        psum += w * v_pos[j];
                        nsum += w * v_neg[j];
                        esum += w * e_diff[j];
                    }
                }
                float vp_loc = std::max(0.0f, v_local[i]);
                float vn_loc = std::min(0.0f, v_local[i]);
                if (wsum > 1e-5) {
                    float avg_p = static_cast<float>(psum / wsum);
                    float avg_n = static_cast<float>(nsum / wsum);
                    float avg_e = static_cast<float>(esum / wsum);
                    next_pos[i] = clampf(vp_loc + gamma_pos * avg_p, 0.0f, 3.0f);
                    next_neg[i] = clampf(vn_loc + gamma_neg * avg_n, -3.0f, 0.0f);
                    next_e[i] = clampf(std::max(e_nov[i], gamma_e * avg_e), 0.0f, 1.0f);
                } else {
                    next_pos[i] = vp_loc;
                    next_neg[i] = vn_loc;
                    next_e[i] = e_nov[i];
                }
            }
            v_pos.swap(next_pos);
            v_neg.swap(next_neg);
            e_diff.swap(next_e);
        }
        for (int i = 0; i < D_SP; ++i) {
            v_diff[i] = clampf(v_pos[i] + v_neg[i], -3.0f, 3.0f);
        }
    }

    Vec2 select_velocity(const std::array<float, D_IN>& x, float& out_speed_norm) override {
        update_context(x);
        encode(x, last_z);

        // Metabolic shelter rest
        bool should_rest = (x[21] > 0.55f && (x[23] > 0.45f || rest_pressure > 0.90f));
        if (should_rest) {
            ou_noise.x *= 0.2f;
            ou_noise.y *= 0.2f;
            Vec2 v{0.0f, 0.0f};
            out_speed_norm = 0.0f;
            return v;
        }

        // Local cognitive-map gradient ascent over 12 heading perturbations + stay
        const int N_DIR = 12;
        const float lookahead = 2.5f * V_MAX;
        const float beta_ep = 0.12f + 0.45f * contradiction_drive;

        float score_stay = dot_vec(v_diff.data(), last_z.data(), D_SP) +
                           beta_ep * dot_vec(e_diff.data(), last_z.data(), D_SP);

        float best_score = -1e9f;
        float best_v = -1e9f, min_v = 1e9f;
        Vec2 best_dir{0.0f, 0.0f};
        std::array<float, N_DIR> scores{};
        std::array<Vec2, N_DIR> dirs{};
        std::array<float, D_IN> x_cand{};
        std::vector<float> z_cand(D_SP, 0.0f);

        for (int m = 0; m < N_DIR; ++m) {
            float ang = static_cast<float>(m) * (2.0f * 3.14159265f / static_cast<float>(N_DIR));
            Vec2 u{std::cos(ang), std::sin(ang)};
            dirs[m] = u;
            x_cand = x;
            for (int c = 0; c < 18; ++c) {
                x_cand[c] = x[c] + M_vel[c * 2 + 0] * (u.x * lookahead) + M_vel[c * 2 + 1] * (u.y * lookahead);
            }
            encode(x_cand, z_cand);
            float vc = dot_vec(v_diff.data(), z_cand.data(), D_SP);
            float ec = dot_vec(e_diff.data(), z_cand.data(), D_SP);
            float sc = vc + beta_ep * ec;
            scores[m] = sc;
            if (sc > best_score) {
                best_score = sc;
                best_dir = u;
            }
            if (vc > best_v) best_v = vc;
            if (vc < min_v) min_v = vc;
        }

        // Smooth softmax weighting over headings (naturally 0 when flat, 1 when peaked)
        float temp = 0.06f + 0.04f * contradiction_drive;
        double w_sum = 0.0, wx = 0.0, wy = 0.0;
        for (int m = 0; m < N_DIR; ++m) {
            double w = std::exp(clampf((scores[m] - best_score) / temp, -20.0f, 0.0f));
            w_sum += w;
            wx += w * dirs[m].x;
            wy += w * dirs[m].y;
        }
        Vec2 map_dir = (w_sum > 1e-8)
            ? Vec2{static_cast<float>(wx / w_sum), static_cast<float>(wy / w_sum)}
            : best_dir;

        float v_here = dot_vec(v_local.data(), last_z.data(), D_SP);
        float stay_gain = (v_here > 0.035f && score_stay >= best_score - 0.005f) ? 0.10f : 1.0f;
        float pos_conf = (best_v > 0.02f) ? clampf((best_v - min_v) / 0.04f, 0.0f, 1.0f) : 0.0f;
        float haz_avoid = (min_v < -0.05f && best_v <= 0.02f) ? clampf((-min_v) / 0.20f, 0.0f, 0.45f) : 0.0f;
        float steer_gain = std::max(pos_conf, haz_avoid);

        float sigma_ou = 0.46f * (1.0f - 0.72f * pos_conf) + 0.38f * contradiction_drive;
        if (v_here > 0.035f && contradiction_drive < 0.25f) sigma_ou *= 0.20f;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const float theta = 0.25f;
        ou_noise.x = (1.0f - theta) * ou_noise.x + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);
        ou_noise.y = (1.0f - theta) * ou_noise.y + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);

        Vec2 raw_u{clampf(1.8f * steer_gain * map_dir.x * stay_gain + ou_noise.x, -2.5f, 2.5f),
                   clampf(1.8f * steer_gain * map_dir.y * stay_gain + ou_noise.y, -2.5f, 2.5f)};
        Vec2 v{V_MAX * std::tanh(raw_u.x), V_MAX * std::tanh(raw_u.y)};
        last_target_vel = v;
        out_speed_norm = std::sqrt(v.x * v.x + v.y * v.y) / V_MAX;
        return v;
    }

    void observe_step(const std::array<float, D_IN>& x_src,
                      const std::array<float, D_IN>& x_dst,
                      Vec2 vel_taken,
                      float r_ext,
                      bool in_shelter_rest) override {
        step_count++;
        std::vector<float> zs = last_z;
        if (norm_vec(zs.data(), D_SP) < 1e-6f) encode(x_src, zs);
        std::vector<float> zd;
        encode(x_dst, zd);

        std::vector<int> act_s, act_d;
        act_s.reserve(K_SP);
        act_d.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) {
            if (zs[i] > 1e-5f) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        // Homeostatic bias update
        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.002f * (target_act - a), -0.05f, 0.05f);
        }

        // Forward place-cell prediction for Noisy-TV detection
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
        float exp_pe = clampf(dot_vec(w_err.data(), zs.data(), D_SP), 0.0f, 2.0f);
        bool noisy_tv = (pred_norm > 0.25f && pe_lat > 0.78f && exp_pe > 0.65f);

        for (int j : act_s) {
            w_err[j] = clampf(w_err[j] + 0.15f * (pe_lat - exp_pe) * zs[j], 0.0f, 2.0f);
        }
        float eta_lat = noisy_tv ? 0.05f : 0.35f;
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_lat[i * D_SP];
            for (int j : act_s) {
                row[j] = clampf(0.9994f * row[j] + eta_lat * err * zs[j], -2.0f, 2.0f);
            }
        }

        // Update online efference-copy model M_vel (NLMS), skipping wall-bounce collisions
        bool wall_bounce = (dist(vel_taken, last_target_vel) > 1e-3f);
        float v2 = vel_taken.x * vel_taken.x + vel_taken.y * vel_taken.y;
        if (v2 > 1e-6f && !noisy_tv && !wall_bounce) {
            float scale = 0.25f / (v2 + 0.002f);
            for (int c = 0; c < 18; ++c) {
                float dx_obs = x_dst[c] - x_src[c];
                float dx_hat = M_vel[c * 2 + 0] * vel_taken.x + M_vel[c * 2 + 1] * vel_taken.y;
                float err = dx_obs - dx_hat;
                M_vel[c * 2 + 0] = clampf(M_vel[c * 2 + 0] + scale * err * vel_taken.x, -2.5f, 2.5f);
                M_vel[c * 2 + 1] = clampf(M_vel[c * 2 + 1] + scale * err * vel_taken.y, -2.5f, 2.5f);
            }
        }

        // Update symmetric spatial connectivity graph W_place
        if (!noisy_tv && !wall_bounce && v2 > 1e-6f) {
            for (int i = 0; i < D_SP * D_SP; ++i) W_place[i] *= 0.9992f;
            for (int i : act_d) {
                for (int j : act_s) {
                    if (i == j) continue;
                    float dw = 0.10f * zd[i] * zs[j];
                    W_place[i * D_SP + j] = clampf(W_place[i * D_SP + j] + dw, 0.0f, 1.0f);
                    W_place[j * D_SP + i] = clampf(W_place[j * D_SP + i] + dw, 0.0f, 1.0f);
                }
            }
        }

        // Update local place-value anchor v_local (0 in empty space, + for food, - for hazard/noise)
        float r_clean = r_ext + 0.012f * (std::sqrt(v2) / V_MAX);
        if (std::fabs(r_clean) < 0.015f) r_clean = 0.0f;
        float r_sig = r_clean + (noisy_tv ? -0.15f : 0.0f);
        float v_loc_pred = dot_vec(v_local.data(), zs.data(), D_SP);
        float err_loc = r_sig - v_loc_pred;
        float eta_loc = (err_loc < 0.0f && v_loc_pred > 0.03f) ? 0.45f : 0.30f;
        for (int j : act_s) {
            v_local[j] = clampf(v_local[j] + eta_loc * err_loc * zs[j], -2.0f, 2.0f);
            if (noisy_tv) {
                e_nov[j] = clampf(e_nov[j] - 0.15f * zs[j], 0.0f, 0.40f);
            } else {
                e_nov[j] = clampf(e_nov[j] * (1.0f - 0.08f * zs[j]), 0.0f, 0.40f);
            }
        }
        // Slow epistemic recovery for unvisited place cells
        for (int i = 0; i < D_SP; ++i) {
            e_nov[i] = clampf(e_nov[i] + 0.0015f * (0.40f - e_nov[i]), 0.0f, 0.40f);
        }

        // Contradiction drive when expected local food reward disappears (reversal!)
        if (v_loc_pred > 0.05f && r_sig < 0.02f) {
            contradiction_drive = clampf(contradiction_drive + 0.35f, 0.0f, 1.0f);
        } else {
            contradiction_drive *= 0.94f;
        }
        if (std::fabs(err_loc) > 0.20f) rest_pressure += 0.15f;
        else rest_pressure *= 0.95f;

        // Run continuous neural wave-front diffusion across W_place
        run_diffusion_sweeps(in_shelter_rest ? 12 : 6);
        if (in_shelter_rest) {
            rest_pressure = std::max(0.0f, rest_pressure - 0.35f);
        }
    }

    void record_spatial_activity(int grid_cell, std::vector<double>& cell_act_sum, std::vector<int>& cell_counts) const override {
        cell_counts[grid_cell]++;
        for (int i = 0; i < D_SP; ++i) {
            cell_act_sum[grid_cell * D_SP + i] += static_cast<double>(last_z[i]);
        }
    }

    bool check_finite_runtime() const override {
        return check_vec_finite(W_in) && check_vec_finite(P_amb) && check_vec_finite(W_dend) &&
               check_vec_finite(b_homeo) && check_arr_finite(h_ctx) && check_vec_finite(W_place) &&
               check_vec_finite(W_lat) && check_vec_finite(w_err) && check_vec_finite(v_local) &&
               check_vec_finite(v_diff) && check_vec_finite(e_nov) && check_vec_finite(e_diff) &&
               check_vec_finite(M_vel) && check_vec_finite(last_z);
    }
};

// ============================================================================
// Arm 3: CEF_HABIT_AC_E22 (Epoch 22 stimulus-response habit actor-critic)
// ============================================================================
class EmbodiedDendriticCEF_E22 : public IEmbodied2DAgent {
public:
    std::vector<float> W_in, P_amb, W_dend;
    std::vector<float> W_lat, W_attr, w_val, w_err, W_act;
    std::vector<float> e_val, E_act, e_exc, h_hab, b_homeo;
    std::array<float, D_HID> h_ctx{};
    std::vector<float> last_z;
    Vec2 last_u_raw{0.0f, 0.0f};
    Vec2 last_mu{0.0f, 0.0f};
    Vec2 ou_noise{0.0f, 0.0f};
    float rest_pressure = 0.0f;
    float contradiction_drive = 0.0f;
    std::mt19937_64 rng;

    explicit EmbodiedDendriticCEF_E22(uint64_t seed) : rng(seed ^ 0xCEF22ULL) {
        std::mt19937_64 rg(seed ^ 0x7122ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7123ULL);
        W_dend.resize(D_SP * D_HID);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_HID; ++c) W_dend[i * D_HID + c] = nd(rg);
            l2_normalize(&W_dend[i * D_HID], D_HID);
        }
        W_lat.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        w_err.assign(D_SP, 0.20f);
        W_act.assign(2 * D_SP, 0.0f);
        e_val.assign(D_SP, 0.0f);
        E_act.assign(2 * D_SP, 0.0f);
        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        h_ctx.fill(0.0f);
        last_z.assign(D_SP, 0.0f);
    }

    std::string name() const override { return "CEF_HABIT_AC_E22"; }
    int activity_dim() const override { return D_SP; }

    void update_context(const std::array<float, D_IN>& x) {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x.data(), D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.85f * h_ctx[i] + 0.15f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
        }
        if (norm_vec(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    void encode(const std::array<float, D_IN>& x, std::vector<float>& z, bool use_exc) const {
        std::vector<float> u(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float sx = dot_vec(&W_in[i * D_IN], x.data(), D_IN);
            float dc = dot_vec(&W_dend[i * D_HID], h_ctx.data(), D_HID);
            float gate = 1.0f + 0.25f * std::tanh(2.5f * dc);
            u[i] = sx * gate + b_homeo[i] + (use_exc ? 0.04f * e_exc[i] : 0.0f);
        }
        kwta_select(u, z, K_SP);
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -3.0f, 3.0f);
    }

    Vec2 select_velocity(const std::array<float, D_IN>& x, float& out_speed_norm) override {
        update_context(x);
        encode(x, last_z, true);
        float mx = dot_vec(&W_act[0 * D_SP], last_z.data(), D_SP);
        float my = dot_vec(&W_act[1 * D_SP], last_z.data(), D_SP);
        last_mu = {mx, my};

        bool should_rest = (x[21] > 0.55f && (x[23] > 0.45f || rest_pressure > 0.90f));
        if (should_rest) {
            ou_noise.x *= 0.2f;
            ou_noise.y *= 0.2f;
            last_u_raw = {0.1f * mx, 0.1f * my};
            Vec2 v{V_MAX * std::tanh(last_u_raw.x), V_MAX * std::tanh(last_u_raw.y)};
            out_speed_norm = std::sqrt(v.x * v.x + v.y * v.y) / V_MAX;
            return v;
        }

        float v_est = eval_z(last_z);
        float ars_damp = 1.0f - 0.45f * clampf(v_est, 0.0f, 1.0f);
        float sigma_ou = 0.44f * ars_damp + 0.45f * contradiction_drive;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const float theta = 0.25f;
        ou_noise.x = (1.0f - theta) * ou_noise.x + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);
        ou_noise.y = (1.0f - theta) * ou_noise.y + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);

        last_u_raw = {clampf(mx * ars_damp + ou_noise.x, -2.5f, 2.5f),
                      clampf(my * ars_damp + ou_noise.y, -2.5f, 2.5f)};
        Vec2 v{V_MAX * std::tanh(last_u_raw.x), V_MAX * std::tanh(last_u_raw.y)};
        out_speed_norm = std::sqrt(v.x * v.x + v.y * v.y) / V_MAX;
        return v;
    }

    void step_silent_consolidation() {
        rest_pressure = std::max(0.0f, rest_pressure - 0.35f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> z0(D_SP, 0.0f), nxt(D_SP, 0.0f);
        for (int k = 0; k < 3; ++k) {
            int best_i = 0;
            float best_u = -1.0f;
            for (int i = 0; i < D_SP; ++i) {
                float u_ign = ud(rng) * ((0.02f + e_exc[i]) / (1.0f + 2.0f * h_hab[i]));
                if (u_ign > best_u) { best_u = u_ign; best_i = i; }
            }
            z0.assign(D_SP, 0.0f);
            z0[best_i] = 1.0f;
            for (int it = 0; it < 4; ++it) {
                for (int i = 0; i < D_SP; ++i) {
                    float js = dot_vec(&W_attr[i * D_SP], z0.data(), D_SP);
                    nxt[i] = std::max(0.0f, 0.15f * z0[i] + 1.6f * js - 0.08f * h_hab[i] * z0[i]);
                }
                kwta_select(nxt, z0, K_SP);
            }
            if (norm_vec(z0.data(), D_SP) < 0.35f) continue;
            std::vector<float> raw1(D_SP, 0.0f), z1;
            for (int i = 0; i < D_SP; ++i) raw1[i] = dot_vec(&W_lat[i * D_SP], z0.data(), D_SP);
            if (norm_vec(raw1.data(), D_SP) < 0.30f) continue;
            kwta_select(raw1, z1, K_SP);
            float v1 = eval_z(z1);
            if (std::fabs(v1) > 0.15f) {
                float v0 = eval_z(z0);
                float err = 0.92f * v1 - v0;
                for (int i = 0; i < D_SP; ++i) {
                    if (z0[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.20f * err * z0[i], -3.0f, 3.0f);
                }
            }
            for (int i = 0; i < D_SP; ++i) {
                if (z0[i] > 1e-5f) h_hab[i] = clampf(h_hab[i] + 0.20f * z0[i], 0.0f, 2.0f);
            }
        }
    }

    void observe_step(const std::array<float, D_IN>& x_src,
                      const std::array<float, D_IN>& x_dst,
                      Vec2 /*vel_taken*/,
                      float r_ext,
                      bool in_shelter_rest) override {
        std::vector<float> zs = last_z;
        if (norm_vec(zs.data(), D_SP) < 1e-6f) encode(x_src, zs, false);
        std::vector<float> zd;
        encode(x_dst, zd, false);

        std::vector<int> act_s;
        act_s.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) if (zs[i] > 1e-5f) act_s.push_back(i);

        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.002f * (target_act - a), -0.05f, 0.05f);
        }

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
        float exp_pe = clampf(dot_vec(w_err.data(), zs.data(), D_SP), 0.0f, 2.0f);
        float lp = exp_pe - pe_lat;
        bool noisy_tv = (pred_norm > 0.25f && pe_lat > 0.78f && exp_pe > 0.65f);

        for (int j : act_s) w_err[j] = clampf(w_err[j] + 0.15f * (pe_lat - exp_pe) * zs[j], 0.0f, 2.0f);

        float eta_lat = noisy_tv ? 0.05f : 0.35f;
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_lat[i * D_SP];
            for (int j : act_s) row[j] = clampf(0.9994f * row[j] + eta_lat * err * zs[j], -2.0f, 2.0f);
        }
        if (!noisy_tv) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                for (int j : act_s) pred_i += W_attr[i * D_SP + j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    W_attr[i * D_SP + j] = clampf(0.9996f * W_attr[i * D_SP + j] + 0.30f * err * zs[j], -2.0f, 2.0f);
                }
            }
        }

        float r_intr = noisy_tv ? -0.10f : clampf(0.18f * lp, -0.05f, 0.12f);
        float r_tot = r_ext + r_intr;

        float vs = eval_z(zs);
        float vd = eval_z(zd);
        const float gamma = 0.94f;
        const float lam = 0.85f;
        float td = clampf(r_tot + gamma * vd - vs, -2.5f, 2.5f);

        for (int i = 0; i < D_SP; ++i) {
            e_val[i] = gamma * lam * e_val[i] + zs[i];
            float dx = last_u_raw.x - last_mu.x;
            float dy = last_u_raw.y - last_mu.y;
            E_act[0 * D_SP + i] = gamma * lam * E_act[0 * D_SP + i] + dx * zs[i];
            E_act[1 * D_SP + i] = gamma * lam * E_act[1 * D_SP + i] + dy * zs[i];

            w_val[i] = clampf(w_val[i] + 0.14f * td * e_val[i], -3.0f, 3.0f);
            W_act[0 * D_SP + i] = clampf(W_act[0 * D_SP + i] + 0.12f * td * E_act[0 * D_SP + i], -2.5f, 2.5f);
            W_act[1 * D_SP + i] = clampf(W_act[1 * D_SP + i] + 0.12f * td * E_act[1 * D_SP + i], -2.5f, 2.5f);

            e_exc[i] = 0.990f * e_exc[i];
            h_hab[i] = 0.990f * h_hab[i];
        }

        if (!noisy_tv) {
            float boost = (std::fabs(r_ext) > 0.1f) ? 0.45f * std::fabs(td) : 0.25f * pe_lat;
            for (int i : act_s) e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
        }
        if (std::fabs(td) > 0.25f) rest_pressure += 0.20f;
        else rest_pressure *= 0.95f;

        if (td < -0.10f) contradiction_drive = clampf(contradiction_drive + 0.45f * (-td), 0.0f, 1.0f);
        else contradiction_drive *= 0.94f;

        if (in_shelter_rest) step_silent_consolidation();
    }

    void record_spatial_activity(int grid_cell, std::vector<double>& cell_act_sum, std::vector<int>& cell_counts) const override {
        cell_counts[grid_cell]++;
        for (int i = 0; i < D_SP; ++i) cell_act_sum[grid_cell * D_SP + i] += static_cast<double>(last_z[i]);
    }

    bool check_finite_runtime() const override {
        return check_vec_finite(W_in) && check_vec_finite(P_amb) && check_vec_finite(W_dend) &&
               check_vec_finite(W_lat) && check_vec_finite(W_attr) && check_vec_finite(w_val) &&
               check_vec_finite(w_err) && check_vec_finite(W_act) && check_vec_finite(e_val) &&
               check_vec_finite(E_act) && check_vec_finite(e_exc) && check_vec_finite(h_hab) &&
               check_vec_finite(b_homeo) && check_arr_finite(h_ctx) && check_vec_finite(last_z);
    }
};

// ============================================================================
// Arm 4: EMBODIED_UNIFIED_PC (Epoch 22 Unified PC comparator)
// ============================================================================
class EmbodiedUnifiedPC : public IEmbodied2DAgent {
public:
    std::vector<float> P_in, P_amb, W_ctx, T_fast, T_slow, w_val, w_err, W_act, e_val, E_act;
    std::array<float, D_HID> amb_trace{};
    std::array<float, D_HID> last_h{};
    Vec2 last_u_raw{0.0f, 0.0f};
    Vec2 last_mu{0.0f, 0.0f};
    Vec2 ou_noise{0.0f, 0.0f};
    std::mt19937_64 rng;

    explicit EmbodiedUnifiedPC(uint64_t seed) : rng(seed ^ 0xFC22ULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1103ULL);
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        w_val.assign(D_HID, 0.0f);
        w_err.assign(D_HID, 0.25f);
        W_act.assign(2 * D_HID, 0.0f);
        e_val.assign(D_HID, 0.0f);
        E_act.assign(2 * D_HID, 0.0f);
        amb_trace.fill(0.0f);
        last_h.fill(0.0f);
    }

    std::string name() const override { return "EMBODIED_UNIFIED_PC"; }
    int activity_dim() const override { return D_HID; }

    void encode(const std::array<float, D_IN>& x, std::array<float, D_HID>& h) const {
        for (int i = 0; i < D_HID; ++i) {
            float g = 1.0f + 0.6f * std::tanh(2.5f * dot_vec(&W_ctx[i * D_HID], amb_trace.data(), D_HID));
            h[i] = std::tanh(g * dot_vec(&P_in[i * D_IN], x.data(), D_IN));
        }
        l2_normalize(h.data(), D_HID);
    }

    Vec2 select_velocity(const std::array<float, D_IN>& x, float& out_speed_norm) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x.data(), D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.85f * amb_trace[i] + 0.15f * a[i];
        l2_normalize(amb_trace.data(), D_HID);

        encode(x, last_h);
        float mx = dot_vec(&W_act[0 * D_HID], last_h.data(), D_HID);
        float my = dot_vec(&W_act[1 * D_HID], last_h.data(), D_HID);
        last_mu = {mx, my};

        float v_est_pc = clampf(dot_vec(w_val.data(), last_h.data(), D_HID), -3.0f, 3.0f);
        float sigma_ou = 0.44f * (1.0f - 0.55f * clampf(v_est_pc, 0.0f, 1.0f));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const float theta = 0.25f;
        ou_noise.x = (1.0f - theta) * ou_noise.x + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);
        ou_noise.y = (1.0f - theta) * ou_noise.y + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);

        last_u_raw = {clampf(mx + ou_noise.x, -2.5f, 2.5f),
                      clampf(my + ou_noise.y, -2.5f, 2.5f)};
        Vec2 v{V_MAX * std::tanh(last_u_raw.x), V_MAX * std::tanh(last_u_raw.y)};
        out_speed_norm = std::sqrt(v.x * v.x + v.y * v.y) / V_MAX;
        return v;
    }

    void observe_step(const std::array<float, D_IN>&,
                      const std::array<float, D_IN>& x_dst,
                      Vec2,
                      float r_ext,
                      bool) override {
        std::array<float, D_HID> hd{};
        encode(x_dst, hd);

        std::array<float, D_HID> pf{}, ps{};
        for (int i = 0; i < D_HID; ++i) {
            pf[i] = dot_vec(&T_fast[i * D_HID], last_h.data(), D_HID);
            ps[i] = dot_vec(&T_slow[i * D_HID], last_h.data(), D_HID);
        }
        double pe2 = 0.0;
        for (int i = 0; i < D_HID; ++i) {
            double e = hd[i] - (pf[i] + ps[i]);
            pe2 += e * e;
        }
        float pe = static_cast<float>(std::sqrt(pe2));
        float exp_pe = clampf(dot_vec(w_err.data(), last_h.data(), D_HID), 0.0f, 2.0f);
        float lp = exp_pe - pe;

        for (int j = 0; j < D_HID; ++j) w_err[j] = clampf(w_err[j] + 0.12f * (pe - exp_pe) * last_h[j], 0.0f, 2.0f);
        for (int i = 0; i < D_HID; ++i) {
            float e = hd[i] - (pf[i] + ps[i]);
            float es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                T_fast[i * D_HID + j] = clampf(0.985f * T_fast[i * D_HID + j] + 0.12f * e * last_h[j], -2.0f, 2.0f);
                T_slow[i * D_HID + j] = clampf(0.999f * T_slow[i * D_HID + j] + 0.03f * es * last_h[j], -2.0f, 2.0f);
            }
        }

        float r_tot = r_ext + clampf(0.15f * lp, -0.05f, 0.10f);
        float vs = clampf(dot_vec(w_val.data(), last_h.data(), D_HID), -3.0f, 3.0f);
        float vd = clampf(dot_vec(w_val.data(), hd.data(), D_HID), -3.0f, 3.0f);
        const float gamma = 0.92f;
        const float lam = 0.78f;
        float td = clampf(r_tot + gamma * vd - vs, -2.5f, 2.5f);

        for (int i = 0; i < D_HID; ++i) {
            e_val[i] = gamma * lam * e_val[i] + last_h[i];
            E_act[0 * D_HID + i] = gamma * lam * E_act[0 * D_HID + i] + (last_u_raw.x - last_mu.x) * last_h[i];
            E_act[1 * D_HID + i] = gamma * lam * E_act[1 * D_HID + i] + (last_u_raw.y - last_mu.y) * last_h[i];

            w_val[i] = clampf(w_val[i] + 0.08f * td * e_val[i], -3.0f, 3.0f);
            W_act[0 * D_HID + i] = clampf(W_act[0 * D_HID + i] + 0.06f * td * E_act[0 * D_HID + i], -2.5f, 2.5f);
            W_act[1 * D_HID + i] = clampf(W_act[1 * D_HID + i] + 0.06f * td * E_act[1 * D_HID + i], -2.5f, 2.5f);
        }
    }

    void record_spatial_activity(int grid_cell, std::vector<double>& cell_act_sum, std::vector<int>& cell_counts) const override {
        cell_counts[grid_cell]++;
        for (int i = 0; i < D_HID; ++i) cell_act_sum[grid_cell * D_HID + i] += static_cast<double>(std::max(0.0f, last_h[i]));
    }

    bool check_finite_runtime() const override {
        return check_vec_finite(P_in) && check_vec_finite(P_amb) && check_vec_finite(W_ctx) &&
               check_vec_finite(T_fast) && check_vec_finite(T_slow) && check_vec_finite(w_val) &&
               check_vec_finite(w_err) && check_vec_finite(W_act) && check_vec_finite(e_val) &&
               check_vec_finite(E_act) && check_arr_finite(amb_trace) && check_arr_finite(last_h);
    }
};

// ============================================================================
// Arm 5: EMBODIED_ACTOR_CRITIC_MLP
// ============================================================================
class EmbodiedActorCriticMLP : public IEmbodied2DAgent {
public:
    static constexpr int H = 48;
    std::vector<float> W1, b1, w_v, W_a, e_v, E_a, E_W1;
    std::array<float, H> last_h{};
    std::array<float, D_IN> last_x{};
    Vec2 last_u_raw{0.0f, 0.0f};
    Vec2 last_mu{0.0f, 0.0f};
    Vec2 ou_noise{0.0f, 0.0f};
    std::mt19937_64 rng;

    explicit EmbodiedActorCriticMLP(uint64_t seed) : rng(seed ^ 0xAC22ULL) {
        std::mt19937_64 rg(seed ^ 0x4122ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H * D_IN);
        for (float& w : W1) w = nd(rg);
        b1.assign(H, 0.0f);
        w_v.assign(H, 0.0f);
        W_a.assign(2 * H, 0.0f);
        e_v.assign(H, 0.0f);
        E_a.assign(2 * H, 0.0f);
        E_W1.assign(H * D_IN, 0.0f);
        last_h.fill(0.0f);
        last_x.fill(0.0f);
    }

    std::string name() const override { return "EMBODIED_ACTOR_CRITIC_MLP"; }
    int activity_dim() const override { return H; }

    void forward_h(const std::array<float, D_IN>& x, std::array<float, H>& h) const {
        for (int i = 0; i < H; ++i) h[i] = std::tanh(dot_vec(&W1[i * D_IN], x.data(), D_IN) + b1[i]);
    }

    Vec2 select_velocity(const std::array<float, D_IN>& x, float& out_speed_norm) override {
        last_x = x;
        forward_h(x, last_h);
        float mx = dot_vec(&W_a[0 * H], last_h.data(), H);
        float my = dot_vec(&W_a[1 * H], last_h.data(), H);
        last_mu = {mx, my};

        float v_est_mlp = clampf(dot_vec(w_v.data(), last_h.data(), H), -3.0f, 3.0f);
        float sigma_ou = 0.44f * (1.0f - 0.55f * clampf(v_est_mlp, 0.0f, 1.0f));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const float theta = 0.25f;
        ou_noise.x = (1.0f - theta) * ou_noise.x + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);
        ou_noise.y = (1.0f - theta) * ou_noise.y + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);

        last_u_raw = {clampf(mx + ou_noise.x, -2.5f, 2.5f),
                      clampf(my + ou_noise.y, -2.5f, 2.5f)};
        Vec2 v{V_MAX * std::tanh(last_u_raw.x), V_MAX * std::tanh(last_u_raw.y)};
        out_speed_norm = std::sqrt(v.x * v.x + v.y * v.y) / V_MAX;
        return v;
    }

    void observe_step(const std::array<float, D_IN>&,
                      const std::array<float, D_IN>& x_dst,
                      Vec2,
                      float r_ext,
                      bool) override {
        std::array<float, H> hd{};
        forward_h(x_dst, hd);

        float vs = clampf(dot_vec(w_v.data(), last_h.data(), H), -3.0f, 3.0f);
        float vd = clampf(dot_vec(w_v.data(), hd.data(), H), -3.0f, 3.0f);
        const float gamma = 0.92f;
        const float lam = 0.78f;
        float td = clampf(r_ext + gamma * vd - vs, -2.5f, 2.5f);

        float dx = last_u_raw.x - last_mu.x;
        float dy = last_u_raw.y - last_mu.y;

        for (int i = 0; i < H; ++i) {
            e_v[i] = gamma * lam * e_v[i] + last_h[i];
            E_a[0 * H + i] = gamma * lam * E_a[0 * H + i] + dx * last_h[i];
            E_a[1 * H + i] = gamma * lam * E_a[1 * H + i] + dy * last_h[i];

            w_v[i] = clampf(w_v[i] + 0.06f * td * e_v[i], -3.0f, 3.0f);
            W_a[0 * H + i] = clampf(W_a[0 * H + i] + 0.04f * td * E_a[0 * H + i], -2.5f, 2.5f);
            W_a[1 * H + i] = clampf(W_a[1 * H + i] + 0.04f * td * E_a[1 * H + i], -2.5f, 2.5f);

            float dh = (w_v[i] + 0.5f * (W_a[0 * H + i] * dx + W_a[1 * H + i] * dy)) * (1.0f - last_h[i] * last_h[i]);
            b1[i] = clampf(b1[i] + 0.01f * td * dh, -1.5f, 1.5f);
            for (int c = 0; c < D_IN; ++c) {
                E_W1[i * D_IN + c] = 0.70f * E_W1[i * D_IN + c] + dh * last_x[c];
                W1[i * D_IN + c] = clampf(W1[i * D_IN + c] + 0.015f * td * E_W1[i * D_IN + c], -2.0f, 2.0f);
            }
        }
    }

    void record_spatial_activity(int grid_cell, std::vector<double>& cell_act_sum, std::vector<int>& cell_counts) const override {
        cell_counts[grid_cell]++;
        for (int i = 0; i < H; ++i) cell_act_sum[grid_cell * H + i] += static_cast<double>(std::max(0.0f, last_h[i]));
    }

    bool check_finite_runtime() const override {
        return check_vec_finite(W1) && check_vec_finite(b1) && check_vec_finite(w_v) &&
               check_vec_finite(W_a) && check_vec_finite(e_v) && check_vec_finite(E_a) &&
               check_vec_finite(E_W1) && check_arr_finite(last_h) && check_arr_finite(last_x);
    }
};

// ============================================================================
// Arm 6: EMBODIED_RANDOM_WALK
// ============================================================================
class EmbodiedRandomWalk : public IEmbodied2DAgent {
public:
    Vec2 ou_noise{0.0f, 0.0f};
    std::mt19937_64 rng;

    explicit EmbodiedRandomWalk(uint64_t seed) : rng(seed ^ 0x12A4DULL) {}
    std::string name() const override { return "EMBODIED_RANDOM_WALK"; }
    int activity_dim() const override { return 1; }

    Vec2 select_velocity(const std::array<float, D_IN>&, float& out_speed_norm) override {
        float sigma_ou = 0.44f;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const float theta = 0.25f;
        ou_noise.x = (1.0f - theta) * ou_noise.x + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);
        ou_noise.y = (1.0f - theta) * ou_noise.y + std::sqrt(2.0f * theta) * sigma_ou * nd(rng);
        Vec2 v{V_MAX * std::tanh(ou_noise.x), V_MAX * std::tanh(ou_noise.y)};
        out_speed_norm = std::sqrt(v.x * v.x + v.y * v.y) / V_MAX;
        return v;
    }

    void observe_step(const std::array<float, D_IN>&, const std::array<float, D_IN>&, Vec2, float, bool) override {}
    void record_spatial_activity(int grid_cell, std::vector<double>& cell_act_sum, std::vector<int>& cell_counts) const override {
        cell_counts[grid_cell]++;
        cell_act_sum[grid_cell] += 0.0;
    }
    bool check_finite_runtime() const override { return std::isfinite(ou_noise.x) && std::isfinite(ou_noise.y); }
};

// ============================================================================
// Metrics & Spatial Place-Field Selectivity (Treves-Rolls over 5x5 grid)
// ============================================================================
struct RunMetrics {
    uint64_t seed = 0;
    double total_metabolic_reward = 0.0;
    double pre_rev_harvest = 0.0;
    double post_rev_harvest = 0.0;
    double hazard_time_frac = 0.0;
    double noise_patch_frac = 0.0;
    double shelter_rest_frac = 0.0;
    double place_field_selectivity = 0.0;
    double reversal_latency = static_cast<double>(T_TOTAL - T_REV);
    bool all_finite = true;
};

inline int pos_to_grid_cell(Vec2 p) {
    int gx = static_cast<int>(std::floor((p.x + 1.0f) * 0.5f * GRID_N));
    int gy = static_cast<int>(std::floor((p.y + 1.0f) * 0.5f * GRID_N));
    gx = std::max(0, std::min(GRID_N - 1, gx));
    gy = std::max(0, std::min(GRID_N - 1, gy));
    return gy * GRID_N + gx;
}

inline double compute_place_field_selectivity(int D, const std::vector<double>& cell_act_sum, const std::vector<int>& cell_counts) {
    if (D <= 1) return 0.0;
    std::vector<int> visited;
    for (int c = 0; c < GRID_CELLS; ++c) {
        if (cell_counts[c] > 0) visited.push_back(c);
    }
    if (visited.size() < 2) return 0.0;

    double sel_sum = 0.0;
    int active_units = 0;
    for (int i = 0; i < D; ++i) {
        double mean_r = 0.0;
        double mean_r2 = 0.0;
        for (int c : visited) {
            double r = cell_act_sum[c * D + i] / static_cast<double>(cell_counts[c]);
            mean_r += r;
            mean_r2 += r * r;
        }
        mean_r /= static_cast<double>(visited.size());
        mean_r2 /= static_cast<double>(visited.size());
        if (mean_r2 > 1e-12) {
            double s_i = 1.0 - (mean_r * mean_r) / mean_r2;
            sel_sum += clampf(static_cast<float>(s_i), 0.0f, 1.0f);
            active_units++;
        }
    }
    return (active_units > 0) ? (sel_sum / static_cast<double>(active_units)) : 0.0;
}

inline RunMetrics run_episode(Continuous2DWorld& world, IEmbodied2DAgent& agent) {
    RunMetrics m;
    int D = agent.activity_dim();
    std::vector<double> cell_act_sum(GRID_CELLS * D, 0.0);
    std::vector<int> cell_counts(GRID_CELLS, 0);

    int haz_ticks = 0, noise_ticks = 0, rest_ticks = 0;
    bool found_post_rev = false;
    std::array<float, D_IN> x_cur{}, x_nxt{};
    world.sense(x_cur);

    for (int t = 0; t < T_TOTAL; ++t) {
        float spd = 0.0f;
        Vec2 target_v = agent.select_velocity(x_cur, spd);
        if (t >= 150) {
            agent.record_spatial_activity(pos_to_grid_cell(world.pos), cell_act_sum, cell_counts);
        }
        auto out = world.step_physics(target_v, t);
        world.sense(x_nxt);
        agent.observe_step(x_cur, x_nxt, world.vel, out.total_reward, out.in_shelter_rest);

        m.total_metabolic_reward += out.total_reward;
        if (t < T_REV) {
            m.pre_rev_harvest += out.food_harvest;
        } else {
            m.post_rev_harvest += out.food_harvest;
            if (!found_post_rev && out.harvest_patch_b > 1e-4f) {
                found_post_rev = true;
                m.reversal_latency = static_cast<double>(t - T_REV);
            }
        }

        if (out.in_haz) haz_ticks++;
        if (out.in_noise) noise_ticks++;
        if (out.in_shelter_rest) rest_ticks++;

        x_cur = x_nxt;
    }

    double n_ticks = static_cast<double>(T_TOTAL);
    m.hazard_time_frac = static_cast<double>(haz_ticks) / n_ticks;
    m.noise_patch_frac = static_cast<double>(noise_ticks) / n_ticks;
    m.shelter_rest_frac = static_cast<double>(rest_ticks) / n_ticks;
    m.place_field_selectivity = compute_place_field_selectivity(D, cell_act_sum, cell_counts);
    m.all_finite = agent.check_finite_runtime() &&
                   std::isfinite(m.total_metabolic_reward) &&
                   std::isfinite(m.pre_rev_harvest) &&
                   std::isfinite(m.post_rev_harvest) &&
                   std::isfinite(m.place_field_selectivity) &&
                   std::isfinite(m.reversal_latency);
    return m;
}

struct ArmSummary {
    std::string name;
    std::vector<RunMetrics> seeds;
    double mean_reward = 0.0, sd_reward = 0.0;
    double mean_pre_harv = 0.0, sd_pre_harv = 0.0;
    double mean_post_harv = 0.0, sd_post_harv = 0.0;
    double mean_haz = 0.0, sd_haz = 0.0;
    double mean_noise = 0.0, sd_noise = 0.0;
    double mean_rest = 0.0, sd_rest = 0.0;
    double mean_pf = 0.0, sd_pf = 0.0;
    double mean_rev_lat = 0.0, sd_rev_lat = 0.0;
    bool all_finite = true;
};

template <typename Getter>
inline void calc_mean_sd(const std::vector<RunMetrics>& v, Getter g, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (const auto& x : v) s += g(x);
    mean = s / static_cast<double>(v.size());
    double s2 = 0.0;
    for (const auto& x : v) {
        double d = g(x) - mean;
        s2 += d * d;
    }
    sd = (v.size() > 1) ? std::sqrt(s2 / static_cast<double>(v.size() - 1)) : 0.0;
}

inline void summarize_arm(ArmSummary& a) {
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.total_metabolic_reward; }, a.mean_reward, a.sd_reward);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.pre_rev_harvest; }, a.mean_pre_harv, a.sd_pre_harv);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.post_rev_harvest; }, a.mean_post_harv, a.sd_post_harv);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.hazard_time_frac; }, a.mean_haz, a.sd_haz);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.noise_patch_frac; }, a.mean_noise, a.sd_noise);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.shelter_rest_frac; }, a.mean_rest, a.sd_rest);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.place_field_selectivity; }, a.mean_pf, a.sd_pf);
    calc_mean_sd(a.seeds, [](const RunMetrics& m){ return m.reversal_latency; }, a.mean_rev_lat, a.sd_rev_lat);
    a.all_finite = true;
    for (const auto& m : a.seeds) if (!m.all_finite) a.all_finite = false;
}

} // namespace so10e25

int main(int argc, char** argv) {
    uint64_t seed_start = 212501;
    int n_seeds = 4;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<std::string> arm_names = {
        "CEF_COGMAP_DIFFUSION",
        "CEF_COGMAP_NO_DIFFUSION",
        "CEF_HABIT_AC_E22",
        "EMBODIED_UNIFIED_PC",
        "EMBODIED_ACTOR_CRITIC_MLP",
        "EMBODIED_RANDOM_WALK"
    };
    const int n_arms = static_cast<int>(arm_names.size());
    std::vector<so10e25::ArmSummary> arms(n_arms);
    for (int a = 0; a < n_arms; ++a) arms[a].name = arm_names[a];

    for (int s = 0; s < n_seeds; ++s) {
        uint64_t sd = seed_start + static_cast<uint64_t>(s);
        for (int a = 0; a < n_arms; ++a) {
            so10e25::Continuous2DWorld world(sd);
            so10e25::RunMetrics rm;
            if (a == 0) {
                so10e25::CogMapCEF agent(arm_names[a], sd, true);
                rm = so10e25::run_episode(world, agent);
            } else if (a == 1) {
                so10e25::CogMapCEF agent(arm_names[a], sd, false);
                rm = so10e25::run_episode(world, agent);
            } else if (a == 2) {
                so10e25::EmbodiedDendriticCEF_E22 agent(sd);
                rm = so10e25::run_episode(world, agent);
            } else if (a == 3) {
                so10e25::EmbodiedUnifiedPC agent(sd);
                rm = so10e25::run_episode(world, agent);
            } else if (a == 4) {
                so10e25::EmbodiedActorCriticMLP agent(sd);
                rm = so10e25::run_episode(world, agent);
            } else {
                so10e25::EmbodiedRandomWalk agent(sd);
                rm = so10e25::run_episode(world, agent);
            }
            rm.seed = sd;
            arms[a].seeds.push_back(rm);
        }
    }

    for (auto& a : arms) so10e25::summarize_arm(a);

    std::printf("SO-10 Epoch 25 | Hippocampal Cognitive-Map Gradient Navigation | n=%d | T=%d | seeds=%llu..%llu\n",
                n_seeds, so10e25::T_TOTAL,
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("---------------------------------------------------------------------------------------------------------------------------\n");
    std::printf("%-26s | %12s | %11s | %11s | %7s | %7s | %7s | %12s | %3s\n",
                "Arm", "MET_RWD", "PRE_HARV", "POST_HARV", "HAZ", "NOISE", "PF_SEL", "REV_LAT", "FIN");
    for (const auto& a : arms) {
        std::printf("%-26s | %+6.2f±%5.2f | %5.2f±%5.2f | %5.2f±%5.2f | %7.3f | %7.3f | %7.3f | %5.1f±%5.1f | %s\n",
                    a.name.c_str(),
                    a.mean_reward, a.sd_reward,
                    a.mean_pre_harv, a.sd_pre_harv,
                    a.mean_post_harv, a.sd_post_harv,
                    a.mean_haz, a.mean_noise, a.mean_pf,
                    a.mean_rev_lat, a.sd_rev_lat,
                    a.all_finite ? "OK" : "NaN");
    }
    std::printf("---------------------------------------------------------------------------------------------------------------------------\n");

    std::printf("\nPaired Diffs (CEF_COGMAP_DIFFUSION - Comparator):\n");
    for (int a = 1; a < n_arms; ++a) {
        double d_rwd = 0.0, d2_rwd = 0.0;
        double d_post = 0.0, d2_post = 0.0;
        int wins_rwd = 0, wins_post = 0;
        for (int s = 0; s < n_seeds; ++s) {
            double dr = arms[0].seeds[s].total_metabolic_reward - arms[a].seeds[s].total_metabolic_reward;
            double dp = arms[0].seeds[s].post_rev_harvest - arms[a].seeds[s].post_rev_harvest;
            d_rwd += dr; d2_rwd += dr * dr;
            d_post += dp; d2_post += dp * dp;
            if (dr > 0.0) wins_rwd++;
            if (dp > 0.0) wins_post++;
        }
        double dm_r = d_rwd / n_seeds;
        double ds_r = (n_seeds > 1) ? std::sqrt(std::max(0.0, (d2_rwd - n_seeds * dm_r * dm_r) / (n_seeds - 1))) : 0.0;
        double dm_p = d_post / n_seeds;
        double ds_p = (n_seeds > 1) ? std::sqrt(std::max(0.0, (d2_post - n_seeds * dm_p * dm_p) / (n_seeds - 1))) : 0.0;
        std::printf("  vs %-26s | MET_RWD: %+6.2f±%5.2f (%d/%d) | POST_HARV: %+6.2f±%5.2f (%d/%d)\n",
                    arm_names[a].c_str(), dm_r, ds_r, wins_rwd, n_seeds, dm_p, ds_p, wins_post, n_seeds);
    }

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"epoch\": \"SO-10_E25_COGMAP_2D_NAVIGATION\",\n";
        jf << "  \"n_seeds\": " << n_seeds << ",\n";
        jf << "  \"seed_start\": " << seed_start << ",\n";
        jf << "  \"T_total\": " << so10e25::T_TOTAL << ",\n";
        jf << "  \"T_reversal\": " << so10e25::T_REV << ",\n";
        jf << "  \"arms\": [\n";
        for (size_t a = 0; a < arms.size(); ++a) {
            const auto& ar = arms[a];
            jf << "    {\n";
            jf << "      \"name\": \"" << ar.name << "\",\n";
            jf << "      \"all_finite\": " << (ar.all_finite ? "true" : "false") << ",\n";
            jf << "      \"mean_metabolic_reward\": " << ar.mean_reward << ", \"sd_metabolic_reward\": " << ar.sd_reward << ",\n";
            jf << "      \"mean_pre_rev_harvest\": " << ar.mean_pre_harv << ", \"sd_pre_rev_harvest\": " << ar.sd_pre_harv << ",\n";
            jf << "      \"mean_post_rev_harvest\": " << ar.mean_post_harv << ", \"sd_post_rev_harvest\": " << ar.sd_post_harv << ",\n";
            jf << "      \"mean_hazard_time_frac\": " << ar.mean_haz << ", \"sd_hazard_time_frac\": " << ar.sd_haz << ",\n";
            jf << "      \"mean_noise_patch_frac\": " << ar.mean_noise << ", \"sd_noise_patch_frac\": " << ar.sd_noise << ",\n";
            jf << "      \"mean_shelter_rest_frac\": " << ar.mean_rest << ", \"sd_shelter_rest_frac\": " << ar.sd_rest << ",\n";
            jf << "      \"mean_place_field_selectivity\": " << ar.mean_pf << ", \"sd_place_field_selectivity\": " << ar.sd_pf << ",\n";
            jf << "      \"mean_reversal_latency\": " << ar.mean_rev_lat << ", \"sd_reversal_latency\": " << ar.sd_rev_lat << ",\n";
            jf << "      \"per_seed\": [\n";
            for (size_t s = 0; s < ar.seeds.size(); ++s) {
                const auto& rm = ar.seeds[s];
                jf << "        {\"seed\": " << rm.seed
                   << ", \"total_metabolic_reward\": " << rm.total_metabolic_reward
                   << ", \"pre_rev_harvest\": " << rm.pre_rev_harvest
                   << ", \"post_rev_harvest\": " << rm.post_rev_harvest
                   << ", \"hazard_time_frac\": " << rm.hazard_time_frac
                   << ", \"noise_patch_frac\": " << rm.noise_patch_frac
                   << ", \"shelter_rest_frac\": " << rm.shelter_rest_frac
                   << ", \"place_field_selectivity\": " << rm.place_field_selectivity
                   << ", \"reversal_latency\": " << rm.reversal_latency
                   << ", \"all_finite\": " << (rm.all_finite ? "true" : "false")
                   << "}" << (s + 1 < ar.seeds.size() ? "," : "") << "\n";
            }
            jf << "      ]\n";
            jf << "    }" << (a + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"paired_diffs_vs_cogmap_diffusion\": [\n";
        for (int a = 1; a < n_arms; ++a) {
            double d_rwd = 0.0, d2_rwd = 0.0;
            double d_post = 0.0, d2_post = 0.0;
            int wins_rwd = 0, wins_post = 0;
            for (int s = 0; s < n_seeds; ++s) {
                double dr = arms[0].seeds[s].total_metabolic_reward - arms[a].seeds[s].total_metabolic_reward;
                double dp = arms[0].seeds[s].post_rev_harvest - arms[a].seeds[s].post_rev_harvest;
                d_rwd += dr; d2_rwd += dr * dr;
                d_post += dp; d2_post += dp * dp;
                if (dr > 0.0) wins_rwd++;
                if (dp > 0.0) wins_post++;
            }
            double dm_r = d_rwd / n_seeds;
            double ds_r = (n_seeds > 1) ? std::sqrt(std::max(0.0, (d2_rwd - n_seeds * dm_r * dm_r) / (n_seeds - 1))) : 0.0;
            double dm_p = d_post / n_seeds;
            double ds_p = (n_seeds > 1) ? std::sqrt(std::max(0.0, (d2_post - n_seeds * dm_p * dm_p) / (n_seeds - 1))) : 0.0;
            jf << "    {\"comparator\": \"" << arm_names[a]
               << "\", \"mean_diff_reward\": " << dm_r << ", \"sd_diff_reward\": " << ds_r << ", \"wins_reward\": " << wins_rwd
               << ", \"mean_diff_post_harv\": " << dm_p << ", \"sd_diff_post_harv\": " << ds_p << ", \"wins_post_harv\": " << wins_post
               << "}" << (a + 1 < n_arms ? "," : "") << "\n";
        }
        jf << "  ]\n";
        jf << "}\n";
    }

    return 0;
}
