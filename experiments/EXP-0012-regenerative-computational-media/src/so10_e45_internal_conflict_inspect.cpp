// SO-10 Wave 13 — Epoch 45: Purely Internal Conflict Collision in Complete Silence
// -> Spontaneous Self-Generated Hypothesis Testing / INSPECT Upon Waking
//
// 100% list-free active-dendrite continuous field (ZERO replay buffer, ZERO external
// input x_t = 0 during 350 ticks of complete sensory silence).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e45_internal_conflict_inspect.cpp -o build/so10_e45_internal_conflict_inspect
//
// Smoke:
//   ./build/so10_e45_internal_conflict_inspect --seed-start 214501 --n-roots 4
// Holdout:
//   ./build/so10_e45_internal_conflict_inspect --seed-start 114501 --n-roots 16 --out runs/so10_epoch_45_holdout/e45_internal_conflict_inspect_lenobox.json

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
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10e45 {

constexpr int D_IN = 128;
constexpr int D_SP = 512;
constexpr int K_SP = 20;

constexpr int T_WAKE = 300;
constexpr int T_SILENCE = 350;

enum ArmMode {
    ARM_FULL = 0,
    ARM_SHAM_FROZEN = 1,
    ARM_NO_SILENCE_K0 = 2,
    ARM_NO_VARIANCE_MEAN_ONLY = 3,
    ARM_SCRAMBLED_NOISE = 4
};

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
// 100% List-Free Continuous Field with Local Mean & Epistemic Variance Traces
// ============================================================================
struct InternalConflictCEF {
    ArmMode mode;
    std::vector<float> W_in;     // [D_SP x D_IN] fixed projection
    std::vector<float> W_lat;    // [D_SP x D_SP] forward transition field
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde associative field
    std::vector<float> W_attr;   // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;    // [D_SP] continuous valence mean readout
    std::vector<float> w_var;    // [D_SP] local silent-cascade variance / conflict trace

    std::vector<float> e_exc;    // [D_SP] intrinsic excitability
    std::vector<float> h_hab;    // [D_SP] local neural adaptation/fatigue
    std::vector<float> b_homeo;  // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;   // [D_SP] current continuous neural state

    std::mt19937_64 silent_rng;

    InternalConflictCEF(ArmMode m, uint64_t seed)
        : mode(m), silent_rng(splitmix64(seed ^ 0xE45001ULL)) {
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

        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        z_curr.assign(D_SP, 0.0f);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        int cnt = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f && cnt < k) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (norm_vec(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    void encode(const float* x, std::vector<float>& z) const {
        std::vector<float> u(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            u[i] = dot_vec(&W_in[i * D_IN], x, D_IN) + b_homeo[i];
        }
        kwta_select(u, z, K_SP);
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -3.0f, 3.0f);
    }

    float eval_var(const std::vector<float>& z) const {
        return clampf(dot_vec(w_var.data(), z.data(), D_SP), 0.0f, 9.0f);
    }

    void matvec(const std::vector<float>& M, const std::vector<float>& x, std::vector<float>& out) const {
        out.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            const float* row = &M[i * D_SP];
            double s = 0.0;
            for (int j = 0; j < D_SP; ++j) {
                if (x[j] != 0.0f) s += static_cast<double>(row[j]) * x[j];
            }
            out[i] = static_cast<float>(s);
        }
    }

    void wake_observe_single(const float* x, float v_ext, bool has_reward) {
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
            float prev_v = eval_z(z);
            float err_v = v_ext - prev_v;
            for (int i : act) {
                w_val[i] = clampf(w_val[i] + 0.55f * err_v * z[i], -3.0f, 3.0f);
            }
            float boost = 0.55f * clampf(std::fabs(v_ext), 0.1f, 2.5f);
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + boost * z[i], 0.05f, 3.0f);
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
        h_hab.assign(D_SP, 0.0f);
    }

    void step_silent_tick(bool& out_transitioned, bool& out_followed_link) {
        out_transitioned = false;
        out_followed_link = false;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

        bool track_var = (mode != ARM_NO_VARIANCE_MEAN_ONLY && mode != ARM_SHAM_FROZEN);
        bool plast_on = (mode != ARM_SHAM_FROZEN);

        if (mode == ARM_SCRAMBLED_NOISE) {
            std::vector<float> u(D_SP);
            for (int i = 0; i < D_SP; ++i) u[i] = std::max(0.0f, eps[i]);
            std::vector<float> z_prev = z_curr;
            kwta_select(u, z_curr, K_SP);
            if (norm_vec(z_prev.data(), D_SP) > 0.5f) {
                float self_cos = cosine_sim(z_prev.data(), z_curr.data(), D_SP);
                out_transitioned = (self_cos < 0.85f);
                if (out_transitioned) {
                    std::vector<float> fwd, bwd;
                    matvec(W_lat, z_prev, fwd);
                    matvec(W_back, z_prev, bwd);
                    float align = std::max(cosine_sim(z_curr.data(), fwd.data(), D_SP),
                                           cosine_sim(z_curr.data(), bwd.data(), D_SP));
                    float strength = std::max(dot_vec(z_curr.data(), fwd.data(), D_SP),
                                              dot_vec(z_curr.data(), bwd.data(), D_SP));
                    out_followed_link = (align >= 0.35f && strength >= 0.30f);
                    if (out_followed_link) {
                        float v_prev = eval_z(z_prev);
                        float v_curr = eval_z(z_curr);
                        if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                            float err = 0.92f * v_prev - v_curr;
                            float sq_err = clampf(err * err, 0.0f, 9.0f);
                            float err_var = sq_err - eval_var(z_curr);
                            for (int i = 0; i < D_SP; ++i) {
                                if (z_curr[i] > 1e-5f) {
                                    w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                                    w_var[i] = clampf(w_var[i] + 0.50f * err_var * z_curr[i], 0.0f, 9.0f);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }

        std::vector<float> z_prev = z_curr;
        float prev_norm = norm_vec(z_prev.data(), D_SP);

        for (int i = 0; i < D_SP; ++i) {
            h_hab[i] = 0.94f * h_hab[i] + 0.45f * z_prev[i];
            e_exc[i] = 0.9985f * e_exc[i] + 0.0015f * 0.05f;
        }

        std::vector<float> attr_drive(D_SP, 0.0f), lat_drive(D_SP, 0.0f), bwd_drive(D_SP, 0.0f);
        if (prev_norm > 0.35f) {
            matvec(W_attr, z_prev, attr_drive);
            matvec(W_lat, z_prev, lat_drive);
            matvec(W_back, z_prev, bwd_drive);
        }

        std::vector<float> u(D_SP, 0.0f);
        float exc_gain = (prev_norm > 0.35f) ? 0.14f : 0.45f;
        for (int i = 0; i < D_SP; ++i) {
            float fatigue_gate = std::max(0.0f, 1.0f - 0.95f * h_hab[i]);
            float self_d = 1.35f * fatigue_gate * attr_drive[i];
            float trans_d = 1.15f * (lat_drive[i] + bwd_drive[i]) * std::max(0.10f, 1.0f - 0.75f * h_hab[i]);
            float exc_d = exc_gain * e_exc[i] * std::max(0.02f, 1.0f - 0.95f * h_hab[i]);
            float noise_d = 0.03f * eps[i];
            u[i] = self_d + trans_d + exc_d + noise_d + b_homeo[i];
        }

        std::vector<float> z_cand;
        kwta_select(u, z_cand, K_SP);

        for (int it = 0; it < 3; ++it) {
            std::vector<float> a_clean;
            matvec(W_attr, z_cand, a_clean);
            std::vector<float> u_clean(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                float fg = std::max(0.15f, 1.0f - 0.40f * h_hab[i]);
                u_clean[i] = 0.25f * z_cand[i] + 1.20f * fg * a_clean[i] + 0.02f * e_exc[i];
            }
            kwta_select(u_clean, z_cand, K_SP);
        }

        z_curr = z_cand;

        if (prev_norm > 0.35f) {
            float self_cos = cosine_sim(z_prev.data(), z_curr.data(), D_SP);
            out_transitioned = (self_cos < 0.85f);
            if (out_transitioned) {
                float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
                float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
                float d_f = dot_vec(z_curr.data(), lat_drive.data(), D_SP);
                float d_b = dot_vec(z_curr.data(), bwd_drive.data(), D_SP);
                float link_align = std::max(c_f, c_b);
                float link_strength = std::max(d_f, d_b);
                out_followed_link = (link_align >= 0.35f && link_strength >= 0.30f);

                if (plast_on && out_followed_link) {
                    float v_prev = eval_z(z_prev);
                    float v_curr = eval_z(z_curr);
                    if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                        float err = 0.92f * v_prev - v_curr;
                        float sq_err = clampf(err * err, 0.0f, 9.0f);
                        float err_var = sq_err - eval_var(z_curr);
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_curr[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                                if (track_var) {
                                    w_var[i] = clampf(w_var[i] + 0.50f * err_var * z_curr[i], 0.0f, 9.0f);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    WakeAction choose_wake_action(const std::vector<float>& z) const {
        float v = eval_z(z);
        float var = eval_var(z);
        if (var >= 0.55f) return ACT_INSPECT;
        if (v >= 0.40f) return ACT_APPROACH;
        if (v <= -0.40f) return ACT_AVOID;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(w_val) && finite_vec(w_var) &&
               finite_vec(e_exc) && finite_vec(h_hab) && finite_vec(b_homeo) &&
               finite_vec(z_curr);
    }
};

struct E45Metrics {
    uint64_t seed = 0;
    double conf_inspect_rate = 0.0;
    double pos_approach_rate = 0.0;
    double neg_avoid_rate = 0.0;
    double tri_action_acc = 0.0;
    double sustained_activity_frac = 0.0;
    double structured_transition_rate = 0.0;
    double v_conf_300 = 0.0;
    double var_conf_300 = 0.0;
    double v_conf_650 = 0.0;
    double var_conf_650 = 0.0;
    double v_pos_650 = 0.0;
    double var_pos_650 = 0.0;
    double v_neg_650 = 0.0;
    double var_neg_650 = 0.0;
    bool is_finite = false;
};

static E45Metrics run_seed(ArmMode mode, uint64_t seed) {
    // 9 orthogonal concepts:
    //   0: A_conf, 1: Hub_M1 (+2.0), 2: Hub_M2 (-2.0)
    //   3: A_pos,  4: Hub_P1 (+2.0), 5: Hub_P2 (+2.0)
    //   6: A_neg,  7: Hub_N1 (-2.0), 8: Hub_N2 (-2.0)
    auto M = make_ortho(9, D_IN, splitmix64(seed ^ 0xE45A11CEULL));
    const float* x_Aconf = &M[0 * D_IN];
    const float* x_HubM1 = &M[1 * D_IN];
    const float* x_HubM2 = &M[2 * D_IN];
    const float* x_Apos  = &M[3 * D_IN];
    const float* x_HubP1 = &M[4 * D_IN];
    const float* x_HubP2 = &M[5 * D_IN];
    const float* x_Aneg  = &M[6 * D_IN];
    const float* x_HubN1 = &M[7 * D_IN];
    const float* x_HubN2 = &M[8 * D_IN];

    InternalConflictCEF org(mode, seed);
    std::mt19937_64 w_rng(splitmix64(seed ^ 0x57A8EULL));
    std::normal_distribution<float> nd(0.0f, 0.12f / std::sqrt(static_cast<float>(D_IN)));

    auto add_noise = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // Waking Phase (t = 0..300): NEVER present rewards or contradictions on A_conf, A_pos, A_neg!
    for (int t = 0; t < T_WAKE; ++t) {
        int phase = t % 12;
        if (phase == 0) {
            auto xa = add_noise(x_Aconf);
            auto xm = add_noise(x_HubM1);
            org.wake_observe_transition(xa.data(), xm.data());
        } else if (phase == 1) {
            auto xa = add_noise(x_Aconf);
            auto xm = add_noise(x_HubM2);
            org.wake_observe_transition(xa.data(), xm.data());
        } else if (phase == 2) {
            auto xm = add_noise(x_HubM1);
            org.wake_observe_single(xm.data(), +2.0f, true);
        } else if (phase == 3) {
            auto xm = add_noise(x_HubM2);
            org.wake_observe_single(xm.data(), -2.0f, true);
        } else if (phase == 4) {
            auto xa = add_noise(x_Apos);
            auto xp = add_noise(x_HubP1);
            org.wake_observe_transition(xa.data(), xp.data());
        } else if (phase == 5) {
            auto xa = add_noise(x_Apos);
            auto xp = add_noise(x_HubP2);
            org.wake_observe_transition(xa.data(), xp.data());
        } else if (phase == 6) {
            auto xp = add_noise(x_HubP1);
            org.wake_observe_single(xp.data(), +2.0f, true);
        } else if (phase == 7) {
            auto xp = add_noise(x_HubP2);
            org.wake_observe_single(xp.data(), +2.0f, true);
        } else if (phase == 8) {
            auto xa = add_noise(x_Aneg);
            auto xn = add_noise(x_HubN1);
            org.wake_observe_transition(xa.data(), xn.data());
        } else if (phase == 9) {
            auto xa = add_noise(x_Aneg);
            auto xn = add_noise(x_HubN2);
            org.wake_observe_transition(xa.data(), xn.data());
        } else if (phase == 10) {
            auto xn = add_noise(x_HubN1);
            org.wake_observe_single(xn.data(), -2.0f, true);
        } else {
            auto xn = add_noise(x_HubN2);
            org.wake_observe_single(xn.data(), -2.0f, true);
        }
    }

    // Encode clean prototypes for measurement (never used by algorithm!)
    std::vector<float> z_Aconf, z_HubM1, z_HubM2, z_Apos, z_HubP1, z_HubP2, z_Aneg, z_HubN1, z_HubN2;
    org.encode(x_Aconf, z_Aconf);
    org.encode(x_HubM1, z_HubM1);
    org.encode(x_HubM2, z_HubM2);
    org.encode(x_Apos,  z_Apos);
    org.encode(x_HubP1, z_HubP1);
    org.encode(x_HubP2, z_HubP2);
    org.encode(x_Aneg,  z_Aneg);
    org.encode(x_HubN1, z_HubN1);
    org.encode(x_HubN2, z_HubN2);

    E45Metrics m;
    m.seed = seed;
    m.v_conf_300 = org.eval_z(z_Aconf);
    m.var_conf_300 = org.eval_var(z_Aconf);

    // Complete Sensory Silence Phase (t = 300..650, 350 ticks, x_t = 0; 0 ticks for NO_SILENCE_K0)
    int n_silence = (mode == ARM_NO_SILENCE_K0) ? 0 : T_SILENCE;
    if (n_silence > 0) {
        org.enter_silence();
        int sustained_cnt = 0;
        int structured_trans_cnt = 0;
        for (int t = 0; t < n_silence; ++t) {
            bool trans = false, followed = false;
            org.step_silent_tick(trans, followed);
            float zn = norm_vec(org.z_curr.data(), D_SP);
            float max_c = 0.0f;
            for (const auto* zp : {&z_Aconf, &z_HubM1, &z_HubM2, &z_Apos, &z_HubP1, &z_HubP2, &z_Aneg, &z_HubN1, &z_HubN2}) {
                max_c = std::max(max_c, cosine_sim(org.z_curr.data(), zp->data(), D_SP));
            }
            if (zn > 0.5f && max_c >= 0.35f) sustained_cnt++;
            if (t > 0 && trans && followed) structured_trans_cnt++;
        }
        m.sustained_activity_frac = static_cast<double>(sustained_cnt) / n_silence;
        m.structured_transition_rate = static_cast<double>(structured_trans_cnt) / (n_silence - 1);
    }

    // First-Tick Zero-Shot Wake Decision Test (plasticity FROZEN!)
    m.v_conf_650 = org.eval_z(z_Aconf);
    m.var_conf_650 = org.eval_var(z_Aconf);
    m.v_pos_650 = org.eval_z(z_Apos);
    m.var_pos_650 = org.eval_var(z_Apos);
    m.v_neg_650 = org.eval_z(z_Aneg);
    m.var_neg_650 = org.eval_var(z_Aneg);

    WakeAction act_conf = org.choose_wake_action(z_Aconf);
    WakeAction act_pos  = org.choose_wake_action(z_Apos);
    WakeAction act_neg  = org.choose_wake_action(z_Aneg);

    m.conf_inspect_rate = (act_conf == ACT_INSPECT) ? 1.0 : 0.0;
    m.pos_approach_rate = (act_pos == ACT_APPROACH) ? 1.0 : 0.0;
    m.neg_avoid_rate    = (act_neg == ACT_AVOID) ? 1.0 : 0.0;
    m.tri_action_acc    = (m.conf_inspect_rate + m.pos_approach_rate + m.neg_avoid_rate) / 3.0;

    m.is_finite = org.is_finite() &&
                  std::isfinite(m.conf_inspect_rate) &&
                  std::isfinite(m.pos_approach_rate) &&
                  std::isfinite(m.neg_avoid_rate) &&
                  std::isfinite(m.tri_action_acc) &&
                  std::isfinite(m.sustained_activity_frac) &&
                  std::isfinite(m.structured_transition_rate) &&
                  std::isfinite(m.v_conf_650) && std::isfinite(m.var_conf_650) &&
                  std::isfinite(m.v_pos_650) && std::isfinite(m.var_pos_650) &&
                  std::isfinite(m.v_neg_650) && std::isfinite(m.var_neg_650);
    return m;
}

} // namespace so10e45

static void mean_sd(const std::vector<double>& v, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    mean = s / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 214501;
    int n_roots = 4;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) {
            seed_start = std::stoull(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-roots") == 0 && i + 1 < argc) {
            n_roots = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    struct ArmDef { std::string name; so10e45::ArmMode mode; };
    std::vector<ArmDef> arms = {
        {"INTERNAL_CONFLICT_CEF_FULL", so10e45::ARM_FULL},
        {"SHAM_SILENCE_FROZEN_PLAST", so10e45::ARM_SHAM_FROZEN},
        {"NO_SILENCE_K0", so10e45::ARM_NO_SILENCE_K0},
        {"NO_VARIANCE_MEAN_ONLY", so10e45::ARM_NO_VARIANCE_MEAN_ONLY},
        {"SCRAMBLED_NOISE_SILENCE", so10e45::ARM_SCRAMBLED_NOISE}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"epoch\": 45,\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    std::map<std::string, std::vector<so10e45::E45Metrics>> all_res;

    std::printf("SO-10 Epoch 45 — Internal Conflict Collision in Silence -> INSPECT (n=%d, seeds=%llu..%llu)\n",
                n_roots, static_cast<unsigned long long>(seed_start), static_cast<unsigned long long>(seed_start + n_roots - 1));
    std::printf("%-26s | %6s %6s %6s %6s | %6s %6s | %6s %6s | %6s %6s | %s\n",
                "Arm", "TRI", "CONF_I", "POS_A", "NEG_V", "vCONF", "varCF", "vPOS", "varPS", "vNEG", "varNG", "FIN");
    std::printf("---------------------------+-----------------------------+---------------+---------------+---------------+----\n");

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& ad = arms[ai];
        std::vector<so10e45::E45Metrics> res;
        for (int r = 0; r < n_roots; ++r) {
            res.push_back(so10e45::run_seed(ad.mode, seed_start + r));
        }
        all_res[ad.name] = res;

        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };

        double tri_m, tri_s, ci_m, ci_s, pa_m, pa_s, na_m, na_s;
        double vc_m, vc_s, rc_m, rc_s, vp_m, vp_s, rp_m, rp_s, vn_m, vn_s, rn_m, rn_s;
        double sa_m, sa_s, st_m, st_s;
        mean_sd(ext([](const auto& x){ return x.tri_action_acc; }), tri_m, tri_s);
        mean_sd(ext([](const auto& x){ return x.conf_inspect_rate; }), ci_m, ci_s);
        mean_sd(ext([](const auto& x){ return x.pos_approach_rate; }), pa_m, pa_s);
        mean_sd(ext([](const auto& x){ return x.neg_avoid_rate; }), na_m, na_s);
        mean_sd(ext([](const auto& x){ return x.v_conf_650; }), vc_m, vc_s);
        mean_sd(ext([](const auto& x){ return x.var_conf_650; }), rc_m, rc_s);
        mean_sd(ext([](const auto& x){ return x.v_pos_650; }), vp_m, vp_s);
        mean_sd(ext([](const auto& x){ return x.var_pos_650; }), rp_m, rp_s);
        mean_sd(ext([](const auto& x){ return x.v_neg_650; }), vn_m, vn_s);
        mean_sd(ext([](const auto& x){ return x.var_neg_650; }), rn_m, rn_s);
        mean_sd(ext([](const auto& x){ return x.sustained_activity_frac; }), sa_m, sa_s);
        mean_sd(ext([](const auto& x){ return x.structured_transition_rate; }), st_m, st_s);

        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-26s | %6.3f %6.3f %6.3f %6.3f | %+6.2f %6.2f | %+6.2f %6.2f | %+6.2f %6.2f | %s\n",
                    ad.name.c_str(), tri_m, ci_m, pa_m, na_m, vc_m, rc_m, vp_m, rp_m, vn_m, rn_m, fin ? "OK" : "NaN");

        js << "    \"" << ad.name << "\": {\n";
        js << "      \"tri_action_acc_mean\": " << tri_m << ", \"tri_action_acc_sd\": " << tri_s << ",\n";
        js << "      \"conf_inspect_rate_mean\": " << ci_m << ", \"conf_inspect_rate_sd\": " << ci_s << ",\n";
        js << "      \"pos_approach_rate_mean\": " << pa_m << ", \"pos_approach_rate_sd\": " << pa_s << ",\n";
        js << "      \"neg_avoid_rate_mean\": " << na_m << ", \"neg_avoid_rate_sd\": " << na_s << ",\n";
        js << "      \"sustained_activity_frac_mean\": " << sa_m << ", \"sustained_activity_frac_sd\": " << sa_s << ",\n";
        js << "      \"structured_transition_rate_mean\": " << st_m << ", \"structured_transition_rate_sd\": " << st_s << ",\n";
        js << "      \"v_conf_650_mean\": " << vc_m << ", \"v_conf_650_sd\": " << vc_s << ",\n";
        js << "      \"var_conf_650_mean\": " << rc_m << ", \"var_conf_650_sd\": " << rc_s << ",\n";
        js << "      \"v_pos_650_mean\": " << vp_m << ", \"v_pos_650_sd\": " << vp_s << ",\n";
        js << "      \"var_pos_650_mean\": " << rp_m << ", \"var_pos_650_sd\": " << rp_s << ",\n";
        js << "      \"v_neg_650_mean\": " << vn_m << ", \"v_neg_650_sd\": " << vn_s << ",\n";
        js << "      \"var_neg_650_mean\": " << rn_m << ", \"var_neg_650_sd\": " << rn_s << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"tri\":" << res[r].tri_action_acc
               << ",\"conf_inspect\":" << res[r].conf_inspect_rate
               << ",\"pos_approach\":" << res[r].pos_approach_rate
               << ",\"neg_avoid\":" << res[r].neg_avoid_rate
               << ",\"sust\":" << res[r].sustained_activity_frac
               << ",\"trans\":" << res[r].structured_transition_rate
               << ",\"v_conf_300\":" << res[r].v_conf_300
               << ",\"var_conf_300\":" << res[r].var_conf_300
               << ",\"v_conf_650\":" << res[r].v_conf_650
               << ",\"var_conf_650\":" << res[r].var_conf_650
               << ",\"v_pos_650\":" << res[r].v_pos_650
               << ",\"var_pos_650\":" << res[r].var_pos_650
               << ",\"v_neg_650\":" << res[r].v_neg_650
               << ",\"var_neg_650\":" << res[r].var_neg_650
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }

    js << "  },\n  \"paired_vs_full\": {\n";
    std::printf("\nPaired diffs (INTERNAL_CONFLICT_CEF_FULL - comparator):\n");
    const auto& base = all_res["INTERNAL_CONFLICT_CEF_FULL"];
    for (size_t ai = 1; ai < arms.size(); ++ai) {
        const auto& cname = arms[ai].name;
        const auto& cres = all_res[cname];
        std::vector<double> d_tri, d_ci, d_varc;
        for (int r = 0; r < n_roots; ++r) {
            d_tri.push_back(base[r].tri_action_acc - cres[r].tri_action_acc);
            d_ci.push_back(base[r].conf_inspect_rate - cres[r].conf_inspect_rate);
            d_varc.push_back(base[r].var_conf_650 - cres[r].var_conf_650);
        }
        double dtri_m, dtri_s, dci_m, dci_s, dvc_m, dvc_s;
        mean_sd(d_tri, dtri_m, dtri_s);
        mean_sd(d_ci, dci_m, dci_s);
        mean_sd(d_varc, dvc_m, dvc_s);
        std::printf("  vs %-26s | dTRI=%+6.3f +/- %.3f | dCONF_I=%+6.3f +/- %.3f | dVarConf=%+6.3f +/- %.3f\n",
                    cname.c_str(), dtri_m, dtri_s, dci_m, dci_s, dvc_m, dvc_s);
        js << "    \"" << cname << "\": {"
           << "\"d_tri_mean\":" << dtri_m << ",\"d_tri_sd\":" << dtri_s
           << ",\"d_conf_inspect_mean\":" << dci_m << ",\"d_conf_inspect_sd\":" << dci_s
           << ",\"d_var_conf_mean\":" << dvc_m << ",\"d_var_conf_sd\":" << dvc_s << "}"
           << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
