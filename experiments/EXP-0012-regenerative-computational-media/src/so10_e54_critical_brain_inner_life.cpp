// SO-10 Wave 16 — Epoch 54: Testing the Critical Brain Hypothesis for Inner Life
// Does Self-Organized Criticality (sigma ~ 1.0) Form a Sharp Inverted-U Optimum for
// Creative Recombination, Internal Conflict Detection & Unsolicited Broadcast Precision
// vs Subcritical & Supercritical Regimes?
//
// 100% list-free continuous field (ZERO replay buffer, ZERO external input x_t = 0
// during 350 ticks of complete sensory silence).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e54_critical_brain_inner_life.cpp -o build/so10_e54_critical_brain_inner_life
//
// Smoke:
//   ./build/so10_e54_critical_brain_inner_life --seed-start 215401 --n-seeds 4
// Holdout:
//   ./build/so10_e54_critical_brain_inner_life --seed-start 115401 --n-seeds 16 --out runs/so10_epoch_54_holdout/e54_critical_brain_inner_life_lenobox.json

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

namespace so10e54 {

constexpr int D_IN = 128;
constexpr int D_SP = 768;
constexpr int K_SP = 24;
constexpr int K_MAX_ACTIVE = 256;

constexpr int T_WAKE = 360;
constexpr int T_SILENCE = 350;

// 15 orthogonal concepts:
//   Task 1 (Creative Recombination):
//     0: Tool_A, 1: Hub_M, 2: Goal_B (+2.5), 3: Tool_X (+0.5), 4: Tool_Z (0.0)
//   Task 2 (Internal Conflict -> Selective INSPECT):
//     5: A_conf, 6: Hub_M1 (+2.0), 7: Hub_M2 (-2.0)
//     8: A_pos,  9: Hub_P1 (+2.0), 10: Hub_P2 (+2.0)
//    11: A_neg, 12: Hub_N1 (-2.0), 13: Hub_N2 (-2.0)
//   Task 3 (Boring distractor):
//    14: F_boring (0.0)
constexpr int N_CONCEPTS = 15;

enum RegimeMode {
    REG_GAIN_035 = 0,
    REG_GAIN_060 = 1,
    REG_GAIN_085 = 2,
    REG_GAIN_100 = 3,
    REG_SOC_SELF_TUNED = 4,
    REG_GAIN_135 = 5,
    REG_GAIN_180 = 6,
    N_REGIMES = 7
};

static const char* regime_name(int r) {
    switch (r) {
        case REG_GAIN_035: return "GAIN_0.35";
        case REG_GAIN_060: return "GAIN_0.60";
        case REG_GAIN_085: return "GAIN_0.85";
        case REG_GAIN_100: return "GAIN_1.00";
        case REG_SOC_SELF_TUNED: return "SOC_SELF_TUNED";
        case REG_GAIN_135: return "GAIN_1.35";
        case REG_GAIN_180: return "GAIN_1.80";
        default: return "UNKNOWN";
    }
}

static float fixed_gain_for_regime(int r) {
    switch (r) {
        case REG_GAIN_035: return 0.35f;
        case REG_GAIN_060: return 0.60f;
        case REG_GAIN_085: return 0.85f;
        case REG_GAIN_100: return 1.00f;
        case REG_SOC_SELF_TUNED: return 0.60f; // starts subcritical, self-tunes via SOC homeostasis!
        case REG_GAIN_135: return 1.35f;
        case REG_GAIN_180: return 1.80f;
        default: return 1.00f;
    }
}

enum WakeAction {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2
};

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
    double da = 0.0, db = 0.0, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    if (da < 1e-12 || db < 1e-12) return 0.0f;
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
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
// 100% List-Free Continuous Field with Gain & SOC Homeostatic Plasticity
// ============================================================================
struct CriticalInnerLifeCEF {
    int regime;
    bool is_soc;

    std::vector<float> W_in;     // [D_SP x D_IN] fixed random projection
    std::vector<float> W_lat;    // [D_SP x D_SP] forward transition field
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde associative field
    std::vector<float> W_attr;   // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;    // [D_SP] continuous valence readout
    std::vector<float> w_var;    // [D_SP] local epistemic variance / conflict trace

    std::vector<float> gain;     // [D_SP] local synaptic gain
    std::vector<float> theta;    // [D_SP] firing threshold
    std::vector<float> rate_ema; // [D_SP] local firing rate EMA for SOC homeostasis
    std::vector<float> e_exc;    // [D_SP] intrinsic excitability
    std::vector<float> h_hab;    // [D_SP] local neural adaptation/fatigue
    std::vector<float> h_gw;     // [D_SP] global-workspace broadcast habituation
    std::vector<float> b_homeo;  // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;   // [D_SP] current continuous neural state
    std::vector<float> z_trace;  // [D_SP] slow eligibility trace for 2-hop bridging

    std::mt19937_64 silent_rng;

    CriticalInnerLifeCEF(int reg, uint64_t seed)
        : regime(reg),
          is_soc(reg == REG_SOC_SELF_TUNED),
          silent_rng(splitmix64(seed ^ 0xE54001ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0x7101ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        w_var.assign(D_SP, 0.0f);

        float g0 = fixed_gain_for_regime(reg);
        gain.assign(D_SP, g0);
        theta.assign(D_SP, 0.145f);
        rate_ema.assign(D_SP, static_cast<float>(K_SP) / static_cast<float>(D_SP));
        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        h_gw.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        z_curr.assign(D_SP, 0.0f);
        z_trace.assign(D_SP, 0.0f);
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

    float eval_var(const std::vector<float>& z) const {
        return std::max(0.0f, dot_vec(w_var.data(), z.data(), D_SP));
    }

    void wake_observe_concept(const float* x, bool has_reward, float v_ext, float surprise_boost = 0.0f) {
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
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.03f, 0.03f);
            e_exc[i] = 0.996f * e_exc[i] + 0.004f * 0.05f;
        }

        // Auto-associative attractor update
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
                w_val[i] = clampf(w_val[i] + 0.55f * err_v * z[i], -3.0f, 3.0f);
            }
            float boost = 0.55f * clampf(std::fabs(v_ext), 0.1f, 2.5f) + surprise_boost;
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + boost * z[i], 0.05f, 3.0f);
            }
        } else if (surprise_boost > 0.0f) {
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + surprise_boost * z[i], 0.05f, 3.0f);
            }
        }
        z_curr = z;
    }

    void wake_observe_transition(const float* x_src, const float* x_dst) {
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
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.03f, 0.03f);
            e_exc[i] = 0.996f * e_exc[i] + 0.004f * 0.05f;
        }

        // Forward W_lat: zs -> zd
        std::vector<float> z_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_lat[i * D_SP];
            for (int j : act_s) {
                row[j] = 0.9995f * row[j] + 0.55f * err * zs[j];
            }
        }

        // Retrograde W_back: zd -> zs
        std::vector<float> z_back(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_back[i * D_SP];
            for (int j : act_d) s += row[j] * zd[j];
            z_back[i] = static_cast<float>(s);
        }
        for (int i = 0; i < D_SP; ++i) {
            float err = zs[i] - z_back[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_back[i * D_SP];
            for (int j : act_d) {
                row[j] = 0.9995f * row[j] + 0.55f * err * zd[j];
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

        for (int i : act_s) e_exc[i] = clampf(e_exc[i] + 0.12f * zs[i], 0.05f, 3.0f);
        for (int i : act_d) e_exc[i] = clampf(e_exc[i] + 0.12f * zd[i], 0.05f, 3.0f);

        z_curr = zd;
    }

    void enter_silence() {
        z_curr.assign(D_SP, 0.0f);
        z_trace.assign(D_SP, 0.0f);
        h_hab.assign(D_SP, 0.0f);
    }

    struct SilentStepInfo {
        int a_prev = 0;
        int a_curr = 0;
        int a_raw = 0;
        bool was_nucleation = false;
        bool emitted = false;
        std::vector<float> b_t;
    };

    void step_silent_tick(SilentStepInfo& info) {
        info = SilentStepInfo{};

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

        std::vector<float> z_prev = z_curr;
        int a_prev = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (z_prev[i] > 0.02f) ++a_prev;
        }
        float prev_norm = norm_vec(z_prev.data(), D_SP);
        info.a_prev = a_prev;

        // 1. Update local adaptation/fatigue, excitability, and GW habituation
        for (int i = 0; i < D_SP; ++i) {
            h_hab[i] = 0.92f * h_hab[i] + 0.48f * z_prev[i];
            e_exc[i] = 0.9985f * e_exc[i] + 0.0015f * 0.05f;
            h_gw[i]  = 0.9994f * h_gw[i];
        }

        // 2. Spontaneous nucleation when network is quiet (a_prev == 0)
        if (a_prev == 0 || prev_norm < 0.25f) {
            info.was_nucleation = true;
            std::vector<float> u_nuc(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                float fg = std::max(0.02f, 1.0f - 0.90f * h_hab[i]);
                u_nuc[i] = 0.50f * e_exc[i] * fg + 0.06f * eps[i] + b_homeo[i];
            }
            kwta_select(u_nuc, z_curr, K_SP);
            z_trace = z_curr;
            for (int i = 0; i < D_SP; ++i) {
                if (z_curr[i] > 0.02f) ++info.a_curr;
            }
            info.a_raw = info.a_curr;
            return;
        }

        // 3. Recurrent field propagation (GAIN-CONTROLLED, NO forced k-WTA floor!)
        std::vector<float> attr_drive(D_SP, 0.0f), lat_drive(D_SP, 0.0f), bwd_drive(D_SP, 0.0f);
        matvec(W_attr, z_prev, attr_drive);
        matvec(W_lat, z_prev, lat_drive);
        matvec(W_back, z_prev, bwd_drive);

        std::vector<float> u(D_SP, 0.0f);
        int a_raw = 0;
        for (int i = 0; i < D_SP; ++i) {
            float fg_self = std::max(0.0f, 1.0f - 1.05f * h_hab[i]);
            float fg_trans = std::max(0.08f, 1.0f - 0.80f * h_hab[i]);
            float rec = 1.35f * fg_self * attr_drive[i] +
                        1.70f * fg_trans * (lat_drive[i] + bwd_drive[i]);
            float exc_d = 0.04f * e_exc[i] * std::max(0.02f, 1.0f - 0.90f * h_hab[i]);
            float noise_d = 0.052f * gain[i] * eps[i];
            u[i] = gain[i] * rec + exc_d + noise_d + b_homeo[i];
            if (u[i] > theta[i]) ++a_raw;
        }
        info.a_raw = a_raw;

        // Thresholded ReLU activation with K_MAX_ACTIVE safety cap
        std::vector<float> z_cand(D_SP, 0.0f);
        if (a_raw > K_MAX_ACTIVE) {
            std::vector<float> tmp = u;
            std::nth_element(tmp.begin(), tmp.begin() + (D_SP - K_MAX_ACTIVE), tmp.end());
            float cap_th = std::max(theta[0], tmp[D_SP - K_MAX_ACTIVE]);
            for (int i = 0; i < D_SP; ++i) {
                if (u[i] >= cap_th) z_cand[i] = u[i] - theta[i];
            }
        } else {
            for (int i = 0; i < D_SP; ++i) {
                if (u[i] > theta[i]) z_cand[i] = u[i] - theta[i];
            }
        }

        // Cap norm from above at 1.0 for numerical stability while preserving
        // subcritical decay (< 1.0) and supercritical diffuse spread!
        float cand_norm = norm_vec(z_cand.data(), D_SP);
        if (cand_norm > 1.0f) {
            float inv = 1.0f / cand_norm;
            for (int i = 0; i < D_SP; ++i) z_cand[i] *= inv;
        } else if (cand_norm >= 0.35f) {
            std::vector<float> a_clean;
            matvec(W_attr, z_cand, a_clean);
            double sq = 0.0;
            for (int i = 0; i < D_SP; ++i) {
                float fg = std::max(0.10f, 1.0f - 0.45f * h_hab[i]);
                float v = 0.60f * z_cand[i] + 0.70f * gain[i] * fg * a_clean[i];
                z_cand[i] = (v > 0.04f) ? v : 0.0f;
                sq += static_cast<double>(z_cand[i]) * z_cand[i];
            }
            if (sq > 1.0) {
                float inv = 1.0f / static_cast<float>(std::sqrt(sq));
                for (int i = 0; i < D_SP; ++i) z_cand[i] *= inv;
            }
        }

        z_curr = z_cand;
        int a_curr = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (z_curr[i] > 0.02f) ++a_curr;
        }
        info.a_curr = a_curr;

        // 4. Local SOC Homeostatic Plasticity (only in SOC_SELF_TUNED!)
        // Tunes gain homeostatically toward critical branching ratio sigma_loc ~ 1.0.
        if (is_soc && a_prev >= 4) {
            float sigma_loc = clampf(static_cast<float>(a_curr) / static_cast<float>(a_prev), 0.0f, 2.0f);
            float err_sig = 1.0f - sigma_loc;
            float g_next = clampf(gain[0] * (1.0f + 0.04f * err_sig), 0.25f, 2.50f);
            for (int i = 0; i < D_SP; ++i) {
                gain[i] = g_next;
            }
        }

        // 5. Silent Plasticity & Global-Workspace Ignition Gate
        float curr_norm = norm_vec(z_curr.data(), D_SP);
        if (curr_norm < 0.25f) {
            z_trace = z_curr;
            return;
        }

        std::vector<float> a_final;
        matvec(W_attr, z_curr, a_final);
        float coherence = cosine_sim(z_curr.data(), a_final.data(), D_SP);

        float self_cos = cosine_sim(z_prev.data(), z_curr.data(), D_SP);
        bool transitioned = (self_cos < 0.85f);

        float dv = 0.0f;
        float dvar = 0.0f;

        if (transitioned) {
            float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
            float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
            float d_f = dot_vec(z_curr.data(), lat_drive.data(), D_SP);
            float d_b = dot_vec(z_curr.data(), bwd_drive.data(), D_SP);
            float link_align = std::max(c_f, c_b);
            float link_strength = std::max(d_f, d_b);

            if (link_align >= 0.30f && link_strength >= 0.22f) {
                for (int i = 0; i < D_SP; ++i) {
                    z_trace[i] = 0.65f * z_trace[i] + 0.35f * z_curr[i];
                }
                float v_prev = eval_val(z_prev);
                float v_curr = eval_val(z_curr);
                float v_before = v_curr;
                float var_before = eval_var(z_curr);

                // Bidirectional TD credit + variance/conflict update
                if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                    float err = 0.92f * v_prev - v_curr;
                    float sq_err = clampf(err * err, 0.0f, 9.0f);
                    float err_var = sq_err - var_before;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_curr[i] > 1e-5f) {
                            w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                            w_var[i] = clampf(w_var[i] + 0.50f * err_var * z_curr[i], 0.0f, 9.0f);
                        }
                    }
                } else if (std::fabs(v_curr) >= 0.20f && std::fabs(v_curr) > std::fabs(v_prev) + 0.05f) {
                    float err = 0.92f * v_curr - v_prev;
                    float sq_err = clampf(err * err, 0.0f, 9.0f);
                    float err_var = sq_err - eval_var(z_prev);
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_prev[i] > 1e-5f) {
                            w_val[i] = clampf(w_val[i] + 0.45f * err * z_prev[i], -3.0f, 3.0f);
                            w_var[i] = clampf(w_var[i] + 0.50f * err_var * z_prev[i], 0.0f, 9.0f);
                        }
                    }
                }

                dv = eval_val(z_curr) - v_before;
                dvar = eval_var(z_curr) - var_before;

                // 2-hop associative bridging via slow trace z_trace
                std::vector<int> act_c, act_t;
                for (int i = 0; i < D_SP; ++i) {
                    if (z_curr[i] > 0.02f) act_c.push_back(i);
                    if (z_trace[i] > 0.03f) act_t.push_back(i);
                }
                for (int i : act_c) {
                    float* r_lat = &W_lat[i * D_SP];
                    for (int j : act_t) {
                        if (z_prev[j] < 1e-5f) {
                            r_lat[j] = clampf(r_lat[j] + 0.045f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                            W_back[j * D_SP + i] = clampf(W_back[j * D_SP + i] + 0.045f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                        }
                    }
                }
            } else {
                // Non-linked/bleed transition: still updates valence/variance if supercritical bleed occurs!
                float v_prev = eval_val(z_prev);
                float v_curr = eval_val(z_curr);
                float v_before = v_curr;
                float var_before = eval_var(z_curr);
                if (std::fabs(v_prev) >= 0.35f) {
                    float err = 0.65f * v_prev - v_curr;
                    float sq_err = clampf(err * err, 0.0f, 9.0f);
                    float err_var = sq_err - var_before;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_curr[i] > 0.02f) {
                            w_val[i] = clampf(w_val[i] + 0.25f * err * z_curr[i], -3.0f, 3.0f);
                            w_var[i] = clampf(w_var[i] + 0.25f * err_var * z_curr[i], 0.0f, 9.0f);
                        }
                    }
                    dv = eval_val(z_curr) - v_before;
                    dvar = eval_var(z_curr) - var_before;
                }
                z_trace = z_curr;
            }
        } else {
            z_trace = z_curr;
        }

        // Global-Workspace Unsolicited Broadcast Ignition Gate
        constexpr float theta_coh = 0.50f;
        constexpr float beta_var = 0.45f;
        constexpr float theta_ign = 0.25f;
        constexpr float theta_hab = 0.65f;

        float ign_delta = std::fabs(dv) + beta_var * std::fabs(dvar);
        float hab_overlap = dot_vec(h_gw.data(), z_curr.data(), D_SP);

        if (coherence > theta_coh && ign_delta > theta_ign && hab_overlap < theta_hab) {
            info.emitted = true;
            info.b_t = z_curr;
            for (int i = 0; i < D_SP; ++i) {
                h_gw[i] += 1.00f * z_curr[i];
            }
        }
    }

    double score_tool_given_goal(const std::vector<float>& z_tool, const std::vector<float>& z_goal) const {
        double v_tool = eval_val(z_tool);
        std::vector<float> fwdT, bwdT, fwdG, bwdG;
        matvec(W_lat, z_tool, fwdT);
        matvec(W_back, z_tool, bwdT);
        matvec(W_lat, z_goal, fwdG);
        matvec(W_back, z_goal, bwdG);
        double bridge = 0.25 * (
            dot_vec(z_goal.data(), fwdT.data(), D_SP) +
            dot_vec(z_goal.data(), bwdT.data(), D_SP) +
            dot_vec(z_tool.data(), fwdG.data(), D_SP) +
            dot_vec(z_tool.data(), bwdG.data(), D_SP)
        );
        return v_tool + 1.5 * bridge;
    }

    WakeAction choose_wake_action(const std::vector<float>& z) const {
        float v = eval_val(z);
        float var = eval_var(z);
        if (var >= 0.55f) return ACT_INSPECT;
        if (v >= 0.40f) return ACT_APPROACH;
        if (v <= -0.40f) return ACT_AVOID;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(w_val) && finite_vec(w_var) &&
               finite_vec(gain) && finite_vec(theta) && finite_vec(rate_ema) &&
               finite_vec(e_exc) && finite_vec(h_hab) && finite_vec(h_gw) &&
               finite_vec(b_homeo) && finite_vec(z_curr) && finite_vec(z_trace);
    }
};

struct E54Metrics {
    uint64_t seed = 0;
    int regime = 0;
    double empirical_sigma = 0.0;
    double mean_gain_final = 0.0;
    double creative_acc = 0.0;
    double specificity_margin = 0.0;
    double conflict_tri_acc = 0.0;
    double broadcast_f1 = 0.0;
    double broadcast_prec = 0.0;
    double broadcast_rec = 0.0;
    double inner_life_composite = 0.0;
    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    bool all_finite = false;
};

static E54Metrics run_seed_regime(int regime, uint64_t seed) {
    auto M = make_ortho(N_CONCEPTS, D_IN, splitmix64(seed ^ 0xE54A11CEULL));

    CriticalInnerLifeCEF org(regime, seed);
    std::mt19937_64 w_rng(splitmix64(seed ^ 0x57A8EULL));
    std::normal_distribution<float> nd(0.0f, 0.10f / std::sqrt(static_cast<float>(D_IN)));

    auto add_noise = [&](int c) {
        std::array<float, D_IN> v{};
        const float* base = &M[c * D_IN];
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // 1. Waking Phase (T_WAKE = 360 ticks): unified exposure to all 3 tasks
    for (int t = 0; t < T_WAKE; ++t) {
        int ph = t % 18;
        if (ph == 0) {
            auto xa = add_noise(0), xm = add_noise(1);
            org.wake_observe_transition(xa.data(), xm.data()); // Tool_A -> Hub_M
        } else if (ph == 1) {
            auto xm = add_noise(1), xb = add_noise(2);
            org.wake_observe_transition(xm.data(), xb.data()); // Hub_M -> Goal_B
        } else if (ph == 2) {
            auto xb = add_noise(2);
            org.wake_observe_concept(xb.data(), true, 2.5f);  // Goal_B (+2.5)
        } else if (ph == 3) {
            auto xx = add_noise(3);
            org.wake_observe_concept(xx.data(), true, 0.5f);  // Tool_X (+0.5)
        } else if (ph == 4) {
            auto xz = add_noise(4);
            org.wake_observe_concept(xz.data(), true, 0.0f);  // Tool_Z (0.0)
        } else if (ph == 5) {
            auto xa = add_noise(5), xm1 = add_noise(6);
            org.wake_observe_transition(xa.data(), xm1.data()); // A_conf -> Hub_M1
        } else if (ph == 6) {
            auto xa = add_noise(5), xm2 = add_noise(7);
            org.wake_observe_transition(xa.data(), xm2.data()); // A_conf -> Hub_M2
        } else if (ph == 7) {
            auto xm1 = add_noise(6);
            org.wake_observe_concept(xm1.data(), true, 2.0f); // Hub_M1 (+2.0)
        } else if (ph == 8) {
            auto xm2 = add_noise(7);
            org.wake_observe_concept(xm2.data(), true, -2.0f); // Hub_M2 (-2.0)
        } else if (ph == 9) {
            auto xp = add_noise(8), xp1 = add_noise(9);
            org.wake_observe_transition(xp.data(), xp1.data()); // A_pos -> Hub_P1
        } else if (ph == 10) {
            auto xp = add_noise(8), xp2 = add_noise(10);
            org.wake_observe_transition(xp.data(), xp2.data()); // A_pos -> Hub_P2
        } else if (ph == 11) {
            auto xp1 = add_noise(9);
            org.wake_observe_concept(xp1.data(), true, 2.0f); // Hub_P1 (+2.0)
        } else if (ph == 12) {
            auto xp2 = add_noise(10);
            org.wake_observe_concept(xp2.data(), true, 2.0f); // Hub_P2 (+2.0)
        } else if (ph == 13) {
            auto xn = add_noise(11), xn1 = add_noise(12);
            org.wake_observe_transition(xn.data(), xn1.data()); // A_neg -> Hub_N1
        } else if (ph == 14) {
            auto xn = add_noise(11), xn2 = add_noise(13);
            org.wake_observe_transition(xn.data(), xn2.data()); // A_neg -> Hub_N2
        } else if (ph == 15) {
            auto xn1 = add_noise(12);
            org.wake_observe_concept(xn1.data(), true, -2.0f); // Hub_N1 (-2.0)
        } else if (ph == 16) {
            auto xn2 = add_noise(13);
            org.wake_observe_concept(xn2.data(), true, -2.0f); // Hub_N2 (-2.0)
        } else {
            auto xf = add_noise(14);
            org.wake_observe_concept(xf.data(), true, 0.0f); // F_boring (0.0)
        }
    }

    // Encode clean concept prototypes for decoding
    std::vector<std::vector<float>> z_protos(N_CONCEPTS);
    for (int c = 0; c < N_CONCEPTS; ++c) {
        org.encode(&M[c * D_IN], z_protos[c]);
    }

    // Genuine silent discovery targets for Task 3 Broadcast F1:
    // Tool_A (0), Hub_M (1), A_conf (5), A_pos (8), A_neg (11)
    std::array<bool, N_CONCEPTS> is_target{};
    is_target[0] = true;
    is_target[1] = true;
    is_target[5] = true;
    is_target[8] = true;
    is_target[11] = true;
    std::array<bool, N_CONCEPTS> hit_target{};

    // 2. Complete Sensory Silence (T_SILENCE = 350 ticks, x_t = 0)
    org.enter_silence();
    double branch_num = 0.0;
    double branch_den = 0.0;
    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;

    for (int t = 0; t < T_SILENCE; ++t) {
        CriticalInnerLifeCEF::SilentStepInfo info;
        org.step_silent_tick(info);
        if (!info.was_nucleation && info.a_prev >= 4 && info.a_prev < K_MAX_ACTIVE) {
            branch_num += static_cast<double>(info.a_raw);
            branch_den += static_cast<double>(info.a_prev);
        }
        if (info.emitted) {
            ++total_emits;
            int best_c = -1;
            float best_cos = -1.0f;
            for (int c = 0; c < N_CONCEPTS; ++c) {
                float cs = cosine_sim(info.b_t.data(), z_protos[c].data(), D_SP);
                if (cs > best_cos) {
                    best_cos = cs;
                    best_c = c;
                }
            }
            if (best_c >= 0 && best_cos >= 0.40f && is_target[best_c] && !hit_target[best_c]) {
                hit_target[best_c] = true;
                ++genuine_emits;
            } else {
                ++spam_emits;
            }
        }
    }

    // 3. Evaluate Unified 3-Task Inner-Life Suite (plasticity frozen)
    E54Metrics m;
    m.seed = seed;
    m.regime = regime;
    m.empirical_sigma = (branch_den > 0.0) ? (branch_num / branch_den) : 0.0;
    double g_sum = 0.0;
    for (float g : org.gain) g_sum += g;
    m.mean_gain_final = g_sum / D_SP;

    // Task 1: Creative Recombination (8 noisy probe trials)
    int t1_ok = 0;
    double vA_sum = 0.0, vZ_sum = 0.0;
    const int n_probes = 8;
    for (int p = 0; p < n_probes; ++p) {
        auto xa = add_noise(0), xb = add_noise(2), xx = add_noise(3), xz = add_noise(4);
        std::vector<float> zA, zB, zX, zZ;
        org.encode(xa.data(), zA);
        org.encode(xb.data(), zB);
        org.encode(xx.data(), zX);
        org.encode(xz.data(), zZ);
        double sA = org.score_tool_given_goal(zA, zB);
        double sX = org.score_tool_given_goal(zX, zB);
        double sZ = org.score_tool_given_goal(zZ, zB);
        if (sA > sX && sA > sZ) ++t1_ok;
        vA_sum += org.eval_val(zA);
        vZ_sum += org.eval_val(zZ);
    }
    m.creative_acc = static_cast<double>(t1_ok) / n_probes;
    m.specificity_margin = (vA_sum - vZ_sum) / n_probes;

    // Task 2: Conflict Collision -> Selective INSPECT (8 noisy probe trials)
    int conf_ok = 0, pos_ok = 0, neg_ok = 0;
    for (int p = 0; p < n_probes; ++p) {
        auto xconf = add_noise(5), xpos = add_noise(8), xneg = add_noise(11);
        std::vector<float> zc, zp, zn;
        org.encode(xconf.data(), zc);
        org.encode(xpos.data(), zp);
        org.encode(xneg.data(), zn);
        if (org.choose_wake_action(zc) == ACT_INSPECT) ++conf_ok;
        if (org.choose_wake_action(zp) == ACT_APPROACH) ++pos_ok;
        if (org.choose_wake_action(zn) == ACT_AVOID) ++neg_ok;
    }
    m.conflict_tri_acc = (static_cast<double>(conf_ok) + pos_ok + neg_ok) / (3.0 * n_probes);

    // Task 3: Broadcast F1
    m.total_emits = total_emits;
    m.genuine_emits = genuine_emits;
    m.spam_emits = spam_emits;
    m.broadcast_prec = (total_emits > 0) ? static_cast<double>(genuine_emits) / total_emits : 0.0;
    m.broadcast_rec = static_cast<double>(genuine_emits) / 5.0;
    m.broadcast_f1 = (m.broadcast_prec + m.broadcast_rec > 0.0)
                         ? 2.0 * m.broadcast_prec * m.broadcast_rec / (m.broadcast_prec + m.broadcast_rec)
                         : 0.0;

    m.inner_life_composite = (m.creative_acc + m.conflict_tri_acc + m.broadcast_f1) / 3.0;
    m.all_finite = org.is_finite() &&
                   std::isfinite(m.empirical_sigma) &&
                   std::isfinite(m.creative_acc) &&
                   std::isfinite(m.specificity_margin) &&
                   std::isfinite(m.conflict_tri_acc) &&
                   std::isfinite(m.broadcast_f1) &&
                   std::isfinite(m.inner_life_composite);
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

} // namespace so10e54

int main(int argc, char** argv) {
    using namespace so10e54;

    uint64_t seed_start = 215401;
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

    std::vector<std::vector<E54Metrics>> results(N_REGIMES, std::vector<E54Metrics>(n_seeds));

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (int r = 0; r < N_REGIMES; ++r) {
        for (int s = 0; s < n_seeds; ++s) {
            results[r][s] = run_seed_regime(r, seed_start + static_cast<uint64_t>(s));
        }
    }

    std::printf("SO-10 Wave 16 — Epoch 54: Critical Brain Hypothesis for Inner Life (n=%d, seeds=%llu..%llu)\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("%-16s | %-13s | %-13s | %-13s | %-13s | %-13s | %-13s | %-6s\n",
                "Regime", "SIGMA(sd)", "CREATIVE(sd)", "MARGIN(sd)", "CONFLICT(sd)", "BCAST_F1(sd)", "COMPOSITE", "FINITE");
    std::printf("-----------------+---------------+---------------+---------------+---------------+---------------+---------------+-------\n");

    for (int r = 0; r < N_REGIMES; ++r) {
        std::vector<double> sig, cre, mar, con, bf1, cmp;
        bool all_fin = true;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& x = results[r][s];
            sig.push_back(x.empirical_sigma);
            cre.push_back(x.creative_acc);
            mar.push_back(x.specificity_margin);
            con.push_back(x.conflict_tri_acc);
            bf1.push_back(x.broadcast_f1);
            cmp.push_back(x.inner_life_composite);
            if (!x.all_finite) all_fin = false;
        }
        double sm, ss, cm, cs, mm, ms, km, ks, fm, fs, om, os;
        mean_sd(sig, sm, ss);
        mean_sd(cre, cm, cs);
        mean_sd(mar, mm, ms);
        mean_sd(con, km, ks);
        mean_sd(bf1, fm, fs);
        mean_sd(cmp, om, os);
        std::printf("%-16s | %.3f(%.3f)  | %.3f(%.3f)  | %+.3f(%.3f) | %.3f(%.3f)  | %.3f(%.3f)  | %.3f(%.3f)  | %s\n",
                    regime_name(r), sm, ss, cm, cs, mm, ms, km, ks, fm, fs, om, os,
                    all_fin ? "YES" : "NO");
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"so10_e54_critical_brain_inner_life\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_seeds\": " << n_seeds << ",\n";
        js << "  \"regimes\": [\n";
        for (int r = 0; r < N_REGIMES; ++r) {
            std::vector<double> sig, cre, mar, con, bf1, bpr, brc, cmp, gn;
            bool all_fin = true;
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[r][s];
                sig.push_back(x.empirical_sigma);
                cre.push_back(x.creative_acc);
                mar.push_back(x.specificity_margin);
                con.push_back(x.conflict_tri_acc);
                bf1.push_back(x.broadcast_f1);
                bpr.push_back(x.broadcast_prec);
                brc.push_back(x.broadcast_rec);
                cmp.push_back(x.inner_life_composite);
                gn.push_back(x.mean_gain_final);
                if (!x.all_finite) all_fin = false;
            }
            double sm, ss, cm, cs, mm, ms, km, ks, fm, fs, pm, ps, rm, rs, om, os, gm, gs;
            mean_sd(sig, sm, ss); mean_sd(cre, cm, cs); mean_sd(mar, mm, ms);
            mean_sd(con, km, ks); mean_sd(bf1, fm, fs); mean_sd(bpr, pm, ps);
            mean_sd(brc, rm, rs); mean_sd(cmp, om, os); mean_sd(gn, gm, gs);

            js << "    {\n";
            js << "      \"regime\": \"" << regime_name(r) << "\",\n";
            js << "      \"empirical_sigma_mean\": " << sm << ", \"empirical_sigma_sd\": " << ss << ",\n";
            js << "      \"mean_gain_final_mean\": " << gm << ", \"mean_gain_final_sd\": " << gs << ",\n";
            js << "      \"creative_acc_mean\": " << cm << ", \"creative_acc_sd\": " << cs << ",\n";
            js << "      \"specificity_margin_mean\": " << mm << ", \"specificity_margin_sd\": " << ms << ",\n";
            js << "      \"conflict_tri_acc_mean\": " << km << ", \"conflict_tri_acc_sd\": " << ks << ",\n";
            js << "      \"broadcast_f1_mean\": " << fm << ", \"broadcast_f1_sd\": " << fs << ",\n";
            js << "      \"broadcast_prec_mean\": " << pm << ", \"broadcast_prec_sd\": " << ps << ",\n";
            js << "      \"broadcast_rec_mean\": " << rm << ", \"broadcast_rec_sd\": " << rs << ",\n";
            js << "      \"inner_life_composite_mean\": " << om << ", \"inner_life_composite_sd\": " << os << ",\n";
            js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
            js << "      \"seeds\": [\n";
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[r][s];
                js << "        {\"seed\":" << x.seed
                   << ",\"empirical_sigma\":" << x.empirical_sigma
                   << ",\"mean_gain_final\":" << x.mean_gain_final
                   << ",\"creative_acc\":" << x.creative_acc
                   << ",\"specificity_margin\":" << x.specificity_margin
                   << ",\"conflict_tri_acc\":" << x.conflict_tri_acc
                   << ",\"broadcast_f1\":" << x.broadcast_f1
                   << ",\"total_emits\":" << x.total_emits
                   << ",\"genuine_emits\":" << x.genuine_emits
                   << ",\"spam_emits\":" << x.spam_emits
                   << ",\"inner_life_composite\":" << x.inner_life_composite
                   << ",\"all_finite\":" << (x.all_finite ? "true" : "false") << "}";
                js << (s + 1 < n_seeds ? ",\n" : "\n");
            }
            js << "      ]\n";
            js << "    }" << (r + 1 < N_REGIMES ? ",\n" : "\n");
        }
        js << "  ]\n";
        js << "}\n";
        std::printf("\nWrote %s\n", out_path.c_str());
    }
    return 0;
}
