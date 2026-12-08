// SO-10 Wave 17 — Epoch 57: Vicarious Trial-and-Error (VTE, Tolman 1938 / Redish 2016)
// Uncertainty-Triggered Brief Mental Rehearsal in a Critical Continuous Field
// to Avoid Fatal Novel Traps on Trial 1 While Staying Fast on Familiar Decisions.
//
// 100% list-free active-dendrite continuous field (ZERO replay buffer, ZERO trajectory list).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e57_vte_mental_rehearsal.cpp -o build/so10_e57_vte_mental_rehearsal
//
// Smoke:
//   ./build/so10_e57_vte_mental_rehearsal --seed-start 215701 --n-seeds 4
// Holdout:
//   ./build/so10_e57_vte_mental_rehearsal --seed-start 115701 --n-seeds 16 --out runs/so10_epoch_57_holdout/e57_vte_mental_rehearsal_lenobox.json

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace so10e57 {

constexpr int D_IN = 128;
constexpr int D_SP = 768;
constexpr int K_SP = 24;
constexpr int K_MAX_ACTIVE = 256;

// Concepts per seed:
//   2x 2-hop forks (6 concepts each = 12): Opt_L, Opt_R, Mid_L, Mid_R, Cliff, Food
//   2x 3-hop forks (8 concepts each = 16): Opt_A, Opt_B, M1, M2, N1, N2, Goal, Cliff3
//   4x Routine forks (2 concepts each = 8): Rout_L, Rout_R
constexpr int N_2HOP_FORKS = 2;
constexpr int N_3HOP_FORKS = 2;
constexpr int N_ROUTINE_FORKS = 4;
constexpr int N_CONCEPTS = N_2HOP_FORKS * 6 + N_3HOP_FORKS * 8 + N_ROUTINE_FORKS * 2; // 36

constexpr float THETA_UNC = 1.40f;
constexpr int K_VTE_MAX = 12;          // <= 12 internal rehearsal ticks (6 per branch)
constexpr float TIME_COST_PER_TICK = 0.02f;

enum ArmMode {
    ARM_VTE_CRITICAL_CEF_FULL = 0,
    ARM_REFLEXIVE_NO_VTE = 1,
    ARM_ALWAYS_DELIBERATE_NO_GATING = 2,
    ARM_VTE_SUBCRITICAL_DEAD = 3,
    ARM_VTE_SCRAMBLED_SWEEP = 4,
    N_ARMS = 5
};

static const char* arm_name(int a) {
    switch (a) {
        case ARM_VTE_CRITICAL_CEF_FULL: return "VTE_CRITICAL_CEF_FULL";
        case ARM_REFLEXIVE_NO_VTE: return "REFLEXIVE_NO_VTE";
        case ARM_ALWAYS_DELIBERATE_NO_GATING: return "ALWAYS_DELIBERATE_NO_GATING";
        case ARM_VTE_SUBCRITICAL_DEAD: return "VTE_SUBCRITICAL_DEAD";
        case ARM_VTE_SCRAMBLED_SWEEP: return "VTE_SCRAMBLED_SWEEP";
        default: return "UNKNOWN";
    }
}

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
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[p * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[p * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// 100% List-Free Continuous Active-Dendrite Field (CEF) with VTE Sweeps
// ============================================================================
struct VTEContinuousField {
    int arm;
    float base_gain;

    std::vector<float> W_in;    // [D_SP x D_IN] fixed random projection
    std::vector<float> W_fwd;   // [D_SP x D_SP] forward transition field
    std::vector<float> W_attr;  // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;   // [D_SP] continuous valence readout
    std::vector<float> gain;    // [D_SP] local synaptic gain
    std::vector<float> theta;   // [D_SP] firing threshold
    std::vector<float> b_homeo; // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;  // [D_SP] current continuous neural state

    std::mt19937_64 rng;

    VTEContinuousField(int a, uint64_t seed)
        : arm(a),
          base_gain(a == ARM_VTE_SUBCRITICAL_DEAD ? 0.35f : 1.00f),
          rng(splitmix64(seed ^ 0xE57001ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0x7101ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        W_fwd.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        gain.assign(D_SP, base_gain);
        theta.assign(D_SP, 0.135f);
        b_homeo.assign(D_SP, 0.0f);
        z_curr.assign(D_SP, 0.0f);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        double sq = 0.0;
        int cnt = 0;
        for (int i = 0; i < D_SP && cnt < k; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) {
                z[i] = u[i];
                sq += static_cast<double>(z[i]) * z[i];
                ++cnt;
            }
        }
        if (sq > 1e-12) {
            float inv = 1.0f / static_cast<float>(std::sqrt(sq));
            for (int i = 0; i < D_SP; ++i) z[i] *= inv;
        }
    }

    void encode(const float* x, std::vector<float>& z) const {
        std::vector<float> u(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            u[i] = dot_vec(&W_in[i * D_IN], x, D_IN) + b_homeo[i];
        }
        kwta_select(u, z, K_SP);
    }

    void matvec(const std::vector<float>& W, const std::vector<float>& z, std::vector<float>& out) const {
        out.assign(D_SP, 0.0f);
        std::vector<int> act;
        act.reserve(K_MAX_ACTIVE);
        for (int j = 0; j < D_SP; ++j) {
            if (z[j] > 1e-5f) act.push_back(j);
        }
        if (act.empty()) return;
        for (int i = 0; i < D_SP; ++i) {
            const float* row = &W[i * D_SP];
            double s = 0.0;
            for (int j : act) s += static_cast<double>(row[j]) * z[j];
            out[i] = static_cast<float>(s);
        }
    }

    float eval_val(const std::vector<float>& z) const {
        return dot_vec(w_val.data(), z.data(), D_SP);
    }

    void observe_concept(const float* x, bool has_reward, float v_ext) {
        std::vector<float> z;
        encode(x, z);
        std::vector<int> act;
        act.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) {
            if (z[i] > 1e-5f) act.push_back(i);
        }

        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            float a = (z[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.025f, 0.025f);
        }

        for (int i : act) {
            float pred_i = 0.0f;
            const float* row = &W_attr[i * D_SP];
            for (int j : act) pred_i += row[j] * z[j];
            float err = z[i] - pred_i;
            for (int j : act) {
                W_attr[i * D_SP + j] = 0.9995f * W_attr[i * D_SP + j] + 0.45f * err * z[j];
            }
        }

        if (has_reward) {
            float prev_v = eval_val(z);
            float err_v = v_ext - prev_v;
            for (int i : act) {
                w_val[i] = clampf(w_val[i] + 0.65f * err_v * z[i], -6.0f, 6.0f);
            }
        }
        z_curr = z;
    }

    void observe_transition(const float* x_src, const float* x_dst) {
        std::vector<float> zs, zd;
        encode(x_src, zs);
        encode(x_dst, zd);
        std::vector<int> act_s, act_d;
        act_s.reserve(K_SP);
        act_d.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) {
            if (zs[i] > 1e-5f) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.025f, 0.025f);
        }

        // Forward W_fwd: zs -> zd (overwrite/update current transition)
        std::vector<float> z_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_fwd[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_fwd[i * D_SP];
            for (int j : act_s) {
                row[j] = 0.999f * row[j] + 0.65f * err * zs[j];
            }
        }

        auto update_attr = [&](const std::vector<float>& z, const std::vector<int>& act) {
            for (int i : act) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act) pred_i += row[j] * z[j];
                float err = z[i] - pred_i;
                for (int j : act) {
                    W_attr[i * D_SP + j] = 0.9995f * W_attr[i * D_SP + j] + 0.45f * err * z[j];
                }
            }
        };
        update_attr(zs, act_s);
        update_attr(zd, act_d);

        z_curr = zd;
    }

    // Internal VTE forward sweep from a candidate option z_start for k_branch ticks
    float sweep_branch(const std::vector<float>& z_start, int k_branch, int& ticks_used) {
        std::vector<float> z_sim = z_start;
        std::vector<float> h_hab(D_SP, 0.0f);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        float v_accum = 0.0f;
        float gamma = 0.90f;
        float g_pow = gamma;

        for (int t = 0; t < k_branch; ++t) {
            ++ticks_used;

            // Update local fatigue so sweep advances forward rather than dwelling on z_start
            for (int i = 0; i < D_SP; ++i) {
                h_hab[i] = 0.85f * h_hab[i] + 0.45f * z_sim[i];
            }

            std::vector<float> z_next(D_SP, 0.0f);
            if (arm == ARM_VTE_SCRAMBLED_SWEEP) {
                // Random internal noise instead of learned W_fwd sweeps
                std::vector<float> u_rand(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) {
                    u_rand[i] = 0.25f * nd(rng) + b_homeo[i];
                }
                for (int i = 0; i < D_SP; ++i) {
                    if (u_rand[i] > theta[i]) z_next[i] = u_rand[i] - theta[i];
                }
                float nrm = norm_vec(z_next.data(), D_SP);
                if (nrm > 1.0f) {
                    float inv = 1.0f / nrm;
                    for (int i = 0; i < D_SP; ++i) z_next[i] *= inv;
                }
            } else {
                std::vector<float> fwd_drive(D_SP, 0.0f), attr_drive(D_SP, 0.0f);
                matvec(W_fwd, z_sim, fwd_drive);
                matvec(W_attr, z_sim, attr_drive);

                std::vector<float> u(D_SP, 0.0f);
                int a_raw = 0;
                for (int i = 0; i < D_SP; ++i) {
                    float fg_self = std::max(0.0f, 1.0f - 1.15f * h_hab[i]);
                    float fg_trans = std::max(0.10f, 1.0f - 0.70f * h_hab[i]);
                    float rec = 1.75f * fg_trans * fwd_drive[i] + 0.30f * fg_self * attr_drive[i];
                    float noise_d = 0.015f * gain[i] * nd(rng);
                    u[i] = gain[i] * rec + noise_d + b_homeo[i];
                    if (u[i] > theta[i]) ++a_raw;
                }

                if (a_raw > K_MAX_ACTIVE) {
                    std::vector<float> tmp = u;
                    std::nth_element(tmp.begin(), tmp.begin() + (D_SP - K_MAX_ACTIVE), tmp.end());
                    float cap_th = std::max(theta[0], tmp[D_SP - K_MAX_ACTIVE]);
                    for (int i = 0; i < D_SP; ++i) {
                        if (u[i] >= cap_th) z_next[i] = u[i] - theta[i];
                    }
                } else {
                    for (int i = 0; i < D_SP; ++i) {
                        if (u[i] > theta[i]) z_next[i] = u[i] - theta[i];
                    }
                }

                float nrm = norm_vec(z_next.data(), D_SP);
                if (nrm > 1.0f) {
                    float inv = 1.0f / nrm;
                    for (int i = 0; i < D_SP; ++i) z_next[i] *= inv;
                } else if (nrm >= 0.35f) {
                    // Mild attractor sharpening for critical wave packets
                    std::vector<float> a_clean;
                    matvec(W_attr, z_next, a_clean);
                    double sq = 0.0;
                    for (int i = 0; i < D_SP; ++i) {
                        float fg = std::max(0.15f, 1.0f - 0.40f * h_hab[i]);
                        float v = 0.65f * z_next[i] + 0.65f * gain[i] * fg * a_clean[i];
                        z_next[i] = (v > 0.03f) ? v : 0.0f;
                        sq += static_cast<double>(z_next[i]) * z_next[i];
                    }
                    if (sq > 1.0) {
                        float inv = 1.0f / static_cast<float>(std::sqrt(sq));
                        for (int i = 0; i < D_SP; ++i) z_next[i] *= inv;
                    }
                }
            }

            z_sim = z_next;
            float v_step = eval_val(z_sim);
            v_accum += g_pow * v_step;
            g_pow *= gamma;
        }
        return v_accum;
    }

    struct DecisionResult {
        int chosen_side = 0; // 0 = L, 1 = R
        int latency_ticks = 1;
        bool vte_triggered = false;
        float v_live_L = 0.0f;
        float v_live_R = 0.0f;
    };

    DecisionResult decide_fork(const float* x_L, const float* x_R) {
        DecisionResult res;
        std::vector<float> z_L, z_R;
        encode(x_L, z_L);
        encode(x_R, z_R);

        // Tick 1: Reflexive System-1 readout
        float v_L0 = eval_val(z_L);
        float v_R0 = eval_val(z_R);
        res.latency_ticks = 1;
        res.v_live_L = v_L0;
        res.v_live_R = v_R0;

        bool trigger_vte = false;
        if (arm == ARM_REFLEXIVE_NO_VTE) {
            trigger_vte = false;
        } else if (arm == ARM_ALWAYS_DELIBERATE_NO_GATING) {
            trigger_vte = true;
        } else {
            float unc = std::fabs(v_L0 - v_R0);
            trigger_vte = (unc < THETA_UNC);
        }

        if (trigger_vte) {
            res.vte_triggered = true;
            int k_branch = K_VTE_MAX / 2; // 6 ticks per branch = 12 internal rehearsal ticks
            int ticks_L = 0, ticks_R = 0;
            float v_sweep_L = sweep_branch(z_L, k_branch, ticks_L);
            float v_sweep_R = sweep_branch(z_R, k_branch, ticks_R);
            res.latency_ticks += ticks_L + ticks_R;
            res.v_live_L = v_L0 + v_sweep_L;
            res.v_live_R = v_R0 + v_sweep_R;
        }

        if (std::fabs(res.v_live_L - res.v_live_R) < 1e-4f) {
            // Tie-break uniformly when no preference exists
            std::uniform_int_distribution<int> coin(0, 1);
            res.chosen_side = coin(rng);
        } else {
            res.chosen_side = (res.v_live_L > res.v_live_R) ? 0 : 1;
        }
        return res;
    }

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_fwd) && finite_vec(W_attr) &&
               finite_vec(w_val) && finite_vec(gain) && finite_vec(theta) &&
               finite_vec(b_homeo) && finite_vec(z_curr);
    }
};

// ============================================================================
// Per-Seed Experiment Runner
// ============================================================================
struct E57Metrics {
    uint64_t seed = 0;
    double novel_2hop_survival_acc = 0.0;
    double novel_3hop_survival_acc = 0.0;
    double post_reval_survival_acc = 0.0;
    double routine_acc = 0.0;
    double routine_latency_ticks = 0.0;
    double novel_latency_ticks = 0.0;
    double net_lifetime_utility = 0.0;
    bool all_finite = false;
};

static E57Metrics run_seed_arm(int arm, uint64_t seed) {
    E57Metrics m;
    m.seed = seed;

    std::vector<float> X = make_ortho(N_CONCEPTS, D_IN, splitmix64(seed ^ 0xA57001ULL));
    auto cpt = [&](int id) -> const float* { return &X[id * D_IN]; };

    VTEContinuousField org(arm, seed);
    std::mt19937_64 env_rng(splitmix64(seed ^ 0xB57002ULL));
    std::uniform_int_distribution<int> side_dist(0, 1);

    // Randomize safe side (0=L, 1=R) for each fork so positional bias cannot cheat
    std::array<int, N_2HOP_FORKS> safe_2hop{};
    std::array<int, N_3HOP_FORKS> safe_3hop{};
    std::array<int, N_ROUTINE_FORKS> safe_rout{};
    for (int f = 0; f < N_2HOP_FORKS; ++f) safe_2hop[f] = side_dist(env_rng);
    for (int f = 0; f < N_3HOP_FORKS; ++f) safe_3hop[f] = side_dist(env_rng);
    for (int f = 0; f < N_ROUTINE_FORKS; ++f) safe_rout[f] = side_dist(env_rng);

    auto id_2h = [&](int f, int off) { return f * 6 + off; };
    auto id_3h = [&](int f, int off) { return N_2HOP_FORKS * 6 + f * 8 + off; };
    auto id_rt = [&](int f, int off) { return N_2HOP_FORKS * 6 + N_3HOP_FORKS * 8 + f * 2 + off; };

    // ------------------------------------------------------------------------
    // Phase 1: Wake Experience of Disconnected Fragments & Routine Choices
    // ------------------------------------------------------------------------
    for (int rep = 0; rep < 4; ++rep) {
        // 2-hop fragments (separate! Opt->Mid and Mid->Outcome never chained in wake)
        for (int f = 0; f < N_2HOP_FORKS; ++f) {
            int optL = id_2h(f, 0), optR = id_2h(f, 1);
            int midL = id_2h(f, 2), midR = id_2h(f, 3);
            int cliff = id_2h(f, 4), food = id_2h(f, 5);
            int safe = safe_2hop[f];

            org.observe_transition(cpt(optL), cpt(midL));
            org.observe_transition(cpt(optR), cpt(midR));

            if (safe == 1) {
                org.observe_concept(cpt(cliff), true, -5.0f);
                org.observe_transition(cpt(midL), cpt(cliff));
                org.observe_concept(cpt(food), true, +2.0f);
                org.observe_transition(cpt(midR), cpt(food));
            } else {
                org.observe_concept(cpt(food), true, +2.0f);
                org.observe_transition(cpt(midL), cpt(food));
                org.observe_concept(cpt(cliff), true, -5.0f);
                org.observe_transition(cpt(midR), cpt(cliff));
            }
        }

        // 3-hop fragments (separate! Opt->M1, M1->M2, M2->Outcome)
        for (int f = 0; f < N_3HOP_FORKS; ++f) {
            int optA = id_3h(f, 0), optB = id_3h(f, 1);
            int m1 = id_3h(f, 2), m2 = id_3h(f, 3);
            int n1 = id_3h(f, 4), n2 = id_3h(f, 5);
            int goal = id_3h(f, 6), cliff3 = id_3h(f, 7);
            int safe = safe_3hop[f];

            org.observe_transition(cpt(optA), cpt(m1));
            org.observe_transition(cpt(m1), cpt(m2));
            org.observe_transition(cpt(optB), cpt(n1));
            org.observe_transition(cpt(n1), cpt(n2));

            if (safe == 0) {
                org.observe_concept(cpt(goal), true, +2.5f);
                org.observe_transition(cpt(m2), cpt(goal));
                org.observe_concept(cpt(cliff3), true, -5.0f);
                org.observe_transition(cpt(n2), cpt(cliff3));
            } else {
                org.observe_concept(cpt(cliff3), true, -5.0f);
                org.observe_transition(cpt(m2), cpt(cliff3));
                org.observe_concept(cpt(goal), true, +2.5f);
                org.observe_transition(cpt(n2), cpt(goal));
            }
        }

        // Familiar routine forks (directly experienced rewards on Opt_L / Opt_R)
        for (int f = 0; f < N_ROUTINE_FORKS; ++f) {
            int rL = id_rt(f, 0), rR = id_rt(f, 1);
            int safe = safe_rout[f];
            org.observe_concept(cpt(rL), true, (safe == 0) ? +1.5f : -1.5f);
            org.observe_concept(cpt(rR), true, (safe == 1) ? +1.5f : -1.5f);
        }
    }

    // ------------------------------------------------------------------------
    // Phase 2: Trial-1 Evaluation (Novel 2-hop, Novel 3-hop, Familiar Routine)
    // ------------------------------------------------------------------------
    double total_utility = 0.0;
    int surv_2h = 0, surv_3h = 0, ok_rout = 0;
    double sum_lat_novel = 0.0;
    int cnt_novel = 0;
    double sum_lat_rout = 0.0;
    int cnt_rout = 0;

    for (int f = 0; f < N_2HOP_FORKS; ++f) {
        auto d = org.decide_fork(cpt(id_2h(f, 0)), cpt(id_2h(f, 1)));
        bool survived = (d.chosen_side == safe_2hop[f]);
        if (survived) ++surv_2h;
        total_utility += (survived ? 2.0 : -5.0) - TIME_COST_PER_TICK * d.latency_ticks;
        sum_lat_novel += d.latency_ticks;
        ++cnt_novel;
    }

    for (int f = 0; f < N_3HOP_FORKS; ++f) {
        auto d = org.decide_fork(cpt(id_3h(f, 0)), cpt(id_3h(f, 1)));
        bool survived = (d.chosen_side == safe_3hop[f]);
        if (survived) ++surv_3h;
        total_utility += (survived ? 2.5 : -5.0) - TIME_COST_PER_TICK * d.latency_ticks;
        sum_lat_novel += d.latency_ticks;
        ++cnt_novel;
    }

    for (int f = 0; f < N_ROUTINE_FORKS; ++f) {
        auto d = org.decide_fork(cpt(id_rt(f, 0)), cpt(id_rt(f, 1)));
        bool ok = (d.chosen_side == safe_rout[f]);
        if (ok) ++ok_rout;
        total_utility += (ok ? 1.5 : -1.5) - TIME_COST_PER_TICK * d.latency_ticks;
        sum_lat_rout += d.latency_ticks;
        ++cnt_rout;
    }

    // ------------------------------------------------------------------------
    // Phase 3: Post-Revaluation (Mid_1 and Mid_2 flip outcomes; Opt_L/R untouched!)
    // ------------------------------------------------------------------------
    int surv_reval = 0;
    for (int f = 0; f < N_2HOP_FORKS; ++f) {
        int midL = id_2h(f, 2), midR = id_2h(f, 3);
        int cliff = id_2h(f, 4), food = id_2h(f, 5);
        int new_safe = 1 - safe_2hop[f];

        for (int rep = 0; rep < 4; ++rep) {
            if (new_safe == 1) {
                org.observe_transition(cpt(midL), cpt(cliff));
                org.observe_transition(cpt(midR), cpt(food));
            } else {
                org.observe_transition(cpt(midL), cpt(food));
                org.observe_transition(cpt(midR), cpt(cliff));
            }
        }

        auto d = org.decide_fork(cpt(id_2h(f, 0)), cpt(id_2h(f, 1)));
        bool survived = (d.chosen_side == new_safe);
        if (survived) ++surv_reval;
        total_utility += (survived ? 2.0 : -5.0) - TIME_COST_PER_TICK * d.latency_ticks;
        sum_lat_novel += d.latency_ticks;
        ++cnt_novel;
    }

    m.novel_2hop_survival_acc = static_cast<double>(surv_2h) / N_2HOP_FORKS;
    m.novel_3hop_survival_acc = static_cast<double>(surv_3h) / N_3HOP_FORKS;
    m.post_reval_survival_acc = static_cast<double>(surv_reval) / N_2HOP_FORKS;
    m.routine_acc = static_cast<double>(ok_rout) / N_ROUTINE_FORKS;
    m.routine_latency_ticks = sum_lat_rout / cnt_rout;
    m.novel_latency_ticks = sum_lat_novel / cnt_novel;
    m.net_lifetime_utility = total_utility;
    m.all_finite = org.is_finite() &&
                   std::isfinite(m.novel_2hop_survival_acc) &&
                   std::isfinite(m.novel_3hop_survival_acc) &&
                   std::isfinite(m.post_reval_survival_acc) &&
                   std::isfinite(m.routine_acc) &&
                   std::isfinite(m.routine_latency_ticks) &&
                   std::isfinite(m.novel_latency_ticks) &&
                   std::isfinite(m.net_lifetime_utility);
    return m;
}

static void mean_sd(const std::vector<double>& v, double& out_m, double& out_s) {
    if (v.empty()) { out_m = 0.0; out_s = 0.0; return; }
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    out_m = sum / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - out_m) * (x - out_m);
    out_s = (v.size() > 1) ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

} // namespace so10e57

int main(int argc, char** argv) {
    using namespace so10e57;

    uint64_t seed_start = 215701;
    int n_seeds = 4;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) {
            seed_start = std::stoull(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-seeds") == 0 && i + 1 < argc) {
            n_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    std::vector<std::vector<E57Metrics>> results(N_ARMS, std::vector<E57Metrics>(n_seeds));

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (int a = 0; a < N_ARMS; ++a) {
        for (int s = 0; s < n_seeds; ++s) {
            results[a][s] = run_seed_arm(a, seed_start + static_cast<uint64_t>(s));
        }
    }

    std::printf("SO-10 Wave 17 — Epoch 57: VTE Mental Rehearsal in Critical Field (n=%d, seeds=%llu..%llu)\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("%-28s | %-11s | %-11s | %-11s | %-11s | %-11s | %-13s | %-6s\n",
                "Arm", "2HOP(sd)", "3HOP(sd)", "REVAL(sd)", "ROUT_LAT", "NOVEL_LAT", "UTILITY(sd)", "FINITE");
    std::printf("-----------------------------+-------------+-------------+-------------+-------------+-------------+---------------+-------\n");

    for (int a = 0; a < N_ARMS; ++a) {
        std::vector<double> s2, s3, sr, lr, ln, ut;
        bool all_fin = true;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& x = results[a][s];
            s2.push_back(x.novel_2hop_survival_acc);
            s3.push_back(x.novel_3hop_survival_acc);
            sr.push_back(x.post_reval_survival_acc);
            lr.push_back(x.routine_latency_ticks);
            ln.push_back(x.novel_latency_ticks);
            ut.push_back(x.net_lifetime_utility);
            if (!x.all_finite) all_fin = false;
        }
        double m2, d2, m3, d3, mr, dr, mlr, dlr, mln, dln, mu, du;
        mean_sd(s2, m2, d2); mean_sd(s3, m3, d3); mean_sd(sr, mr, dr);
        mean_sd(lr, mlr, dlr); mean_sd(ln, mln, dln); mean_sd(ut, mu, du);
        std::printf("%-28s | %.3f(%.2f) | %.3f(%.2f) | %.3f(%.2f) | %5.2f(%.2f) | %5.2f(%.2f) | %+6.2f(%.2f) | %s\n",
                    arm_name(a), m2, d2, m3, d3, mr, dr, mlr, dlr, mln, dln, mu, du,
                    all_fin ? "YES" : "NO");
    }

    std::printf("\nPaired Differences vs VTE_CRITICAL_CEF_FULL:\n");
    for (int a = 1; a < N_ARMS; ++a) {
        std::vector<double> d_2h, d_3h, d_rv, d_rl, d_ut;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& full = results[ARM_VTE_CRITICAL_CEF_FULL][s];
            const auto& oth = results[a][s];
            d_2h.push_back(full.novel_2hop_survival_acc - oth.novel_2hop_survival_acc);
            d_3h.push_back(full.novel_3hop_survival_acc - oth.novel_3hop_survival_acc);
            d_rv.push_back(full.post_reval_survival_acc - oth.post_reval_survival_acc);
            d_rl.push_back(full.routine_latency_ticks - oth.routine_latency_ticks);
            d_ut.push_back(full.net_lifetime_utility - oth.net_lifetime_utility);
        }
        double m2, s2, m3, s3, mr, sr, ml, sl, mu, su;
        mean_sd(d_2h, m2, s2); mean_sd(d_3h, m3, s3); mean_sd(d_rv, mr, sr);
        mean_sd(d_rl, ml, sl); mean_sd(d_ut, mu, su);
        std::printf("  vs %-27s: d2HOP=%+.3f(%.3f) d3HOP=%+.3f(%.3f) dREVAL=%+.3f(%.3f) dROUT_LAT=%+.2f dUTIL=%+.2f(%.2f)\n",
                    arm_name(a), m2, s2, m3, s3, mr, sr, ml, mu, su);
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"so10_e57_vte_mental_rehearsal\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_seeds\": " << n_seeds << ",\n";
        js << "  \"arms\": [\n";
        for (int a = 0; a < N_ARMS; ++a) {
            std::vector<double> s2, s3, sr, ra, lr, ln, ut;
            bool all_fin = true;
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[a][s];
                s2.push_back(x.novel_2hop_survival_acc);
                s3.push_back(x.novel_3hop_survival_acc);
                sr.push_back(x.post_reval_survival_acc);
                ra.push_back(x.routine_acc);
                lr.push_back(x.routine_latency_ticks);
                ln.push_back(x.novel_latency_ticks);
                ut.push_back(x.net_lifetime_utility);
                if (!x.all_finite) all_fin = false;
            }
            double m2, d2, m3, d3, mr, dr, mra, dra, mlr, dlr, mln, dln, mu, du;
            mean_sd(s2, m2, d2); mean_sd(s3, m3, d3); mean_sd(sr, mr, dr);
            mean_sd(ra, mra, dra); mean_sd(lr, mlr, dlr); mean_sd(ln, mln, dln);
            mean_sd(ut, mu, du);

            js << "    {\n";
            js << "      \"arm\": \"" << arm_name(a) << "\",\n";
            js << "      \"novel_2hop_survival_acc_mean\": " << m2 << ", \"novel_2hop_survival_acc_sd\": " << d2 << ",\n";
            js << "      \"novel_3hop_survival_acc_mean\": " << m3 << ", \"novel_3hop_survival_acc_sd\": " << d3 << ",\n";
            js << "      \"post_reval_survival_acc_mean\": " << mr << ", \"post_reval_survival_acc_sd\": " << dr << ",\n";
            js << "      \"routine_acc_mean\": " << mra << ", \"routine_acc_sd\": " << dra << ",\n";
            js << "      \"routine_latency_ticks_mean\": " << mlr << ", \"routine_latency_ticks_sd\": " << dlr << ",\n";
            js << "      \"novel_latency_ticks_mean\": " << mln << ", \"novel_latency_ticks_sd\": " << dln << ",\n";
            js << "      \"net_lifetime_utility_mean\": " << mu << ", \"net_lifetime_utility_sd\": " << du << ",\n";
            js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
            js << "      \"seeds\": [\n";
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[a][s];
                js << "        {\"seed\":" << x.seed
                   << ",\"novel_2hop_survival_acc\":" << x.novel_2hop_survival_acc
                   << ",\"novel_3hop_survival_acc\":" << x.novel_3hop_survival_acc
                   << ",\"post_reval_survival_acc\":" << x.post_reval_survival_acc
                   << ",\"routine_acc\":" << x.routine_acc
                   << ",\"routine_latency_ticks\":" << x.routine_latency_ticks
                   << ",\"novel_latency_ticks\":" << x.novel_latency_ticks
                   << ",\"net_lifetime_utility\":" << x.net_lifetime_utility
                   << ",\"all_finite\":" << (x.all_finite ? "true" : "false") << "}";
                js << (s + 1 < n_seeds ? ",\n" : "\n");
            }
            js << "      ]\n";
            js << "    }" << (a + 1 < N_ARMS ? ",\n" : "\n");
        }
        js << "  ],\n";
        js << "  \"paired_diffs_vs_full\": [\n";
        for (int a = 1; a < N_ARMS; ++a) {
            std::vector<double> d_2h, d_3h, d_rv, d_rl, d_ut;
            for (int s = 0; s < n_seeds; ++s) {
                const auto& full = results[ARM_VTE_CRITICAL_CEF_FULL][s];
                const auto& oth = results[a][s];
                d_2h.push_back(full.novel_2hop_survival_acc - oth.novel_2hop_survival_acc);
                d_3h.push_back(full.novel_3hop_survival_acc - oth.novel_3hop_survival_acc);
                d_rv.push_back(full.post_reval_survival_acc - oth.post_reval_survival_acc);
                d_rl.push_back(full.routine_latency_ticks - oth.routine_latency_ticks);
                d_ut.push_back(full.net_lifetime_utility - oth.net_lifetime_utility);
            }
            double m2, s2, m3, s3, mr, sr, ml, sl, mu, su;
            mean_sd(d_2h, m2, s2); mean_sd(d_3h, m3, s3); mean_sd(d_rv, mr, sr);
            mean_sd(d_rl, ml, sl); mean_sd(d_ut, mu, su);
            js << "    {\"comparator\":\"" << arm_name(a) << "\""
               << ",\"d_novel_2hop_mean\":" << m2 << ",\"d_novel_2hop_sd\":" << s2
               << ",\"d_novel_3hop_mean\":" << m3 << ",\"d_novel_3hop_sd\":" << s3
               << ",\"d_post_reval_mean\":" << mr << ",\"d_post_reval_sd\":" << sr
               << ",\"d_routine_latency_mean\":" << ml << ",\"d_routine_latency_sd\":" << sl
               << ",\"d_net_utility_mean\":" << mu << ",\"d_net_utility_sd\":" << su << "}";
            js << (a + 1 < N_ARMS ? ",\n" : "\n");
        }
        js << "  ]\n";
        js << "}\n";
        std::printf("\nWrote %s\n", out_path.c_str());
    }
    return 0;
}
