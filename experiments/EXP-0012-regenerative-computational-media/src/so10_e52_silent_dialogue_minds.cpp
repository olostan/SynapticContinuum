// SO-10 Wave 15 — Epoch 52: Unsolicited Spontaneous Nonlinguistic Dialogue Between Two Silent Continuous Minds
// -> Solving a Distributed Two-Half Puzzle Purely Through Unsolicited Broadcasts During Complete Environmental Silence!
//
// Combines:
//   - Epoch 43: Creative recombination in complete silence (100% list-free CEF)
//   - Epoch 47: Global-Workspace unsolicited broadcasts with habituation & spam penalty
//   - Epoch 15: Orthogonal rotated continuous channel between two separate minds with local Hebbian port alignment
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e52_silent_dialogue_minds.cpp -o build/so10_e52_silent_dialogue_minds
//
// Smoke (4 seeds):
//   ./build/so10_e52_silent_dialogue_minds --seed-start 215201 --n-roots 4
// Holdout (16 seeds):
//   ./build/so10_e52_silent_dialogue_minds --seed-start 115201 --n-roots 16 --out runs/so10_epoch_52_holdout/e52_silent_dialogue_minds_lenobox.json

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

namespace so10e52 {

constexpr int D_IN = 128;
constexpr int D_SP = 512;
constexpr int K_SP = 20;
constexpr int D_MSG = 64;

constexpr int T_WAKE = 300;
constexpr int T_SILENCE = 400;
constexpr int T_END = T_WAKE + T_SILENCE; // 700

constexpr double REWARD_HIT = 1.0;
constexpr double PENALTY_SPAM = 0.5;

enum ArmMode {
    ARM_FULL = 0,
    ARM_ISOLATED = 1,
    ARM_SCRAMBLED_CHANNEL = 2,
    ARM_FROZEN_PLAST = 3,
    ARM_NO_HUB_LINK = 4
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
// Independent List-Free Continuous Field Mind (Zero Weight Sharing!)
// ============================================================================
struct SilentMindCEF {
    std::vector<float> W_in;     // [D_SP x D_IN] private sensory projection
    std::vector<float> W_lat;    // [D_SP x D_SP] forward transition field
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde associative field
    std::vector<float> W_attr;   // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;    // [D_SP] continuous valence readout

    std::vector<float> e_exc;    // [D_SP] intrinsic excitability
    std::vector<float> h_hab;    // [D_SP] local neural adaptation/fatigue
    std::vector<float> h_gw;     // [D_SP] global-workspace broadcast habituation
    std::vector<float> b_homeo;  // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;   // [D_SP] current continuous neural state

    // Channel projections (private to each mind)
    std::vector<float> P_emit;   // [D_MSG x D_SP] Mind_B emission projection
    std::vector<float> W_port;   // [D_SP x D_MSG] Mind_A local Hebbian port

    std::mt19937_64 silent_rng;

    SilentMindCEF(uint64_t seed) : silent_rng(splitmix64(seed ^ 0xE52001ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0x7101ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        P_emit.resize(D_MSG * D_SP);
        std::normal_distribution<float> nd_p(0.0f, 1.0f / std::sqrt(static_cast<float>(D_MSG)));
        for (auto& x : P_emit) x = nd_p(rg);

        W_port.assign(D_SP * D_MSG, 0.0f);

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);

        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        h_gw.assign(D_SP, 0.0f);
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

    float predict_valence(const float* x) const {
        std::vector<float> z;
        encode(x, z);
        return eval_z(z);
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

    // Compute unit-norm continuous broadcast vector from internal sparse state z
    std::array<float, D_MSG> project_to_msg(const std::vector<float>& z) const {
        std::array<float, D_MSG> b{};
        for (int i = 0; i < D_MSG; ++i) {
            const float* row = &P_emit[i * D_SP];
            double s = 0.0;
            for (int j = 0; j < D_SP; ++j) {
                if (z[j] != 0.0f) s += static_cast<double>(row[j]) * z[j];
            }
            b[i] = static_cast<float>(s);
        }
        l2_normalize(b.data(), D_MSG);
        return b;
    }

    // Local online Hebbian port alignment during shared waking perception
    void align_port(const std::vector<float>& z_local, const std::array<float, D_MSG>& m_t) {
        std::vector<float> pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            pred[i] = dot_vec(&W_port[i * D_MSG], m_t.data(), D_MSG);
        }
        const float eta_port = 0.35f;
        for (int i = 0; i < D_SP; ++i) {
            float err = z_local[i] - pred[i];
            float* row = &W_port[i * D_MSG];
            for (int j = 0; j < D_MSG; ++j) {
                row[j] = 0.999f * row[j] + eta_port * err * m_t[j];
            }
        }
    }

    // Decode incoming channel packet through local port
    void decode_port(const std::array<float, D_MSG>& m_t,
                     std::vector<float>& z_port,
                     float& out_norm_u,
                     float& out_coh) const {
        std::vector<float> u(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            u[i] = dot_vec(&W_port[i * D_MSG], m_t.data(), D_MSG);
        }
        out_norm_u = norm_vec(u.data(), D_SP);
        kwta_select(u, z_port, K_SP);
        out_coh = cosine_sim(u.data(), z_port.data(), D_SP);
    }

    void wake_observe_single(const float* x, float v_ext, bool has_reward, float surprise_boost = 0.0f) {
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
            bool contra = (prev_v * v_ext < -0.10f);
            float eta_v = contra ? 0.75f : 0.55f;
            for (int i : act) {
                w_val[i] = clampf(w_val[i] + eta_v * err_v * z[i], -3.0f, 3.0f);
            }
            float boost = (contra ? 1.35f : 0.55f * clampf(std::fabs(v_ext), 0.1f, 2.5f)) + surprise_boost;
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
        h_gw.assign(D_SP, 0.0f);
    }

    // Autonomous silent tick with optional incoming channel packet and optional GW emission
    void step_silent_tick(bool plast_on,
                          bool can_emit,
                          bool has_incoming,
                          const std::array<float, D_MSG>& incoming_m,
                          bool& out_emit,
                          std::array<float, D_MSG>& out_bt) {
        out_emit = false;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

        // Check if a coherent incoming broadcast arrives via local port
        if (has_incoming) {
            std::vector<float> z_port;
            float norm_u = 0.0f;
            float coh_port = 0.0f;
            decode_port(incoming_m, z_port, norm_u, coh_port);
            if (norm_u >= 0.75f && coh_port >= 0.55f) {
                // Coherent broadcast! Inject into current state & excitability
                z_curr = z_port;
                for (int i = 0; i < D_SP; ++i) {
                    if (z_port[i] > 1e-5f) {
                        e_exc[i] = clampf(e_exc[i] + 1.20f * z_port[i], 0.05f, 3.0f);
                        h_hab[i] = 0.0f; // fresh salience
                    }
                }
                if (plast_on) {
                    float v_target = clampf(norm_u, 0.0f, 2.5f);
                    float v_now = eval_z(z_port);
                    if (v_target > v_now) {
                        float err = v_target - v_now;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_port[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.65f * err * z_port[i], -3.0f, 3.0f);
                            }
                        }
                    }
                }
                return;
            }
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

        std::vector<float> attr_curr;
        matvec(W_attr, z_curr, attr_curr);
        float coherence = cosine_sim(z_curr.data(), attr_curr.data(), D_SP);

        float dv = 0.0f;
        bool out_transitioned = false;
        if (prev_norm > 0.35f) {
            float self_cos = cosine_sim(z_prev.data(), z_curr.data(), D_SP);
            out_transitioned = (self_cos < 0.85f);
        }

        if (plast_on && prev_norm > 0.35f && out_transitioned) {
            float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
            float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
            float d_f = dot_vec(z_curr.data(), lat_drive.data(), D_SP);
            float d_b = dot_vec(z_curr.data(), bwd_drive.data(), D_SP);
            float link_align = std::max(c_f, c_b);
            float link_strength = std::max(d_f, d_b);

            if (link_align >= 0.35f && link_strength >= 0.30f) {
                float v_prev = eval_z(z_prev);
                float v_curr = eval_z(z_curr);
                if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                    float v_before = v_curr;
                    float err = 0.92f * v_prev - v_curr;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_curr[i] > 1e-5f) {
                            w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                        }
                    }
                    dv = eval_z(z_curr) - v_before;
                } else if (std::fabs(v_curr) >= 0.20f && std::fabs(v_curr) > std::fabs(v_prev) + 0.05f) {
                    float err = 0.92f * v_curr - v_prev;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_prev[i] > 1e-5f) {
                            w_val[i] = clampf(w_val[i] + 0.45f * err * z_prev[i], -3.0f, 3.0f);
                        }
                    }
                }
            }
        }

        // Endogenous Global-Workspace Ignition Gate (Mind_B)
        if (can_emit) {
            constexpr float theta_coh = 0.42f;
            constexpr float theta_ign = 0.20f;
            constexpr float theta_val = 0.85f;
            constexpr float theta_hab = 0.55f;

            float v_now = eval_z(z_curr);
            float hab_overlap = dot_vec(h_gw.data(), z_curr.data(), D_SP);

            if (coherence > theta_coh && dv > theta_ign && v_now > theta_val && hab_overlap < theta_hab) {
                out_emit = true;
                auto unit_b = project_to_msg(z_curr);
                float amp = clampf(v_now, 0.5f, 2.5f);
                for (int d = 0; d < D_MSG; ++d) out_bt[d] = amp * unit_b[d];
                for (int i = 0; i < D_SP; ++i) {
                    h_gw[i] += 1.25f * z_curr[i];
                }
            }
        }
    }

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(w_val) && finite_vec(e_exc) &&
               finite_vec(h_hab) && finite_vec(h_gw) && finite_vec(b_homeo) &&
               finite_vec(z_curr) && finite_vec(P_emit) && finite_vec(W_port);
    }
};

struct E52Metrics {
    uint64_t seed = 0;
    double mind_a_tool_choice_acc = 0.0;
    double pre_silence_prefers_x = 0.0;
    double mind_a_val_tool_a = 0.0;
    double mind_a_val_tool_x = 0.0;
    double mind_a_val_tool_z = 0.0;
    double mind_a_val_hub_m = 0.0;
    double mind_b_val_hub_m = 0.0;
    int unsolicited_emit_count = 0;
    int genuine_emit_count = 0;
    int spam_emit_count = 0;
    double broadcast_spam_rate = 0.0;
    double unsolicited_net_utility = 0.0;
    double channel_hub_decode_acc = 0.0;
    bool is_finite = false;
};

static E52Metrics run_seed(ArmMode mode, uint64_t seed) {
    // 7 orthogonal concepts:
    //   0: Tool_A, 1: Hub_M, 2: Goal_B
    //   3: Tool_X, 4: Hub_N, 5: Goal_Y
    //   6: Tool_Z (unlinked distractor)
    auto M = make_ortho(7, D_IN, splitmix64(seed ^ 0xE52A11CEULL));
    const float* x_ToolA = &M[0 * D_IN];
    const float* x_HubM  = &M[1 * D_IN];
    const float* x_GoalB = &M[2 * D_IN];
    const float* x_ToolX = &M[3 * D_IN];
    const float* x_HubN  = &M[4 * D_IN];
    const float* x_GoalY = &M[5 * D_IN];
    const float* x_ToolZ = &M[6 * D_IN];

    // Orthogonal rotated continuous channel R [D_MSG x D_MSG]
    auto R_channel = make_ortho(D_MSG, D_MSG, splitmix64(seed ^ 0xE52C4A01ULL));

    // Two completely separate minds (different seeds, zero weight sharing!)
    SilentMindCEF mind_A(splitmix64(seed ^ 0xAAA111ULL));
    SilentMindCEF mind_B(splitmix64(seed ^ 0xBBB222ULL));

    std::mt19937_64 w_rng_A(splitmix64(seed ^ 0x57A8EAULL));
    std::mt19937_64 w_rng_B(splitmix64(seed ^ 0x57A8EBULL));
    std::mt19937_64 ch_rng(splitmix64(seed ^ 0xC4A01ULL));
    std::normal_distribution<float> nd_in(0.0f, 0.10f / std::sqrt(static_cast<float>(D_IN)));
    std::normal_distribution<float> nd_ch(0.0f, 0.06f / std::sqrt(static_cast<float>(D_MSG)));

    auto add_noise_A = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd_in(w_rng_A);
        l2_normalize(v.data(), D_IN);
        return v;
    };
    auto add_noise_B = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd_in(w_rng_B);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    auto transmit_channel = [&](const std::array<float, D_MSG>& b) {
        std::array<float, D_MSG> m{};
        for (int i = 0; i < D_MSG; ++i) {
            m[i] = dot_vec(&R_channel[i * D_MSG], b.data(), D_MSG) + nd_ch(ch_rng);
        }
        return m;
    };

    // Waking Phase (t = 0..300): SEPARATE experiences + shared perceptual grounding of Hub_M, Hub_N
    for (int t = 0; t < T_WAKE; ++t) {
        int phase = t % 8;
        if (phase == 0) {
            // Shared perceptual grounding of Hub_M -> local Hebbian port alignment
            auto xmA = add_noise_A(x_HubM);
            auto xmB = add_noise_B(x_HubM);
            mind_A.wake_observe_single(xmA.data(), 0.0f, false);
            mind_B.wake_observe_single(xmB.data(), 0.0f, false);
            auto bB = mind_B.project_to_msg(mind_B.z_curr);
            auto m_t = transmit_channel(bB);
            mind_A.align_port(mind_A.z_curr, m_t);
        } else if (phase == 1) {
            // Shared perceptual grounding of Hub_N -> local Hebbian port alignment
            auto xnA = add_noise_A(x_HubN);
            auto xnB = add_noise_B(x_HubN);
            mind_A.wake_observe_single(xnA.data(), 0.0f, false);
            mind_B.wake_observe_single(xnB.data(), 0.0f, false);
            auto bB = mind_B.project_to_msg(mind_B.z_curr);
            auto m_t = transmit_channel(bB);
            mind_A.align_port(mind_A.z_curr, m_t);
        } else if (phase == 2) {
            // Mind_A ALONE: Tool_A <-> Hub_M (zero reward) -- OMITTED in NO_HUB_LINK_CONTROL!
            if (mode != ARM_NO_HUB_LINK) {
                auto xa = add_noise_A(x_ToolA);
                auto xm = add_noise_A(x_HubM);
                mind_A.wake_observe_transition(xa.data(), xm.data());
            } else {
                auto xa = add_noise_A(x_ToolA);
                mind_A.wake_observe_single(xa.data(), 0.0f, false);
            }
        } else if (phase == 3) {
            // Mind_A ALONE: Tool_X -> +0.5 (familiar safe tool!)
            auto xx = add_noise_A(x_ToolX);
            mind_A.wake_observe_single(xx.data(), 0.50f, true);
        } else if (phase == 4) {
            // Mind_A ALONE: Tool_Z -> 0.0 (unlinked distractor)
            auto xz = add_noise_A(x_ToolZ);
            mind_A.wake_observe_single(xz.data(), 0.00f, true);
        } else if (phase == 5) {
            // Mind_B ALONE: Hub_M <-> Goal_B (zero reward)
            auto xm = add_noise_B(x_HubM);
            auto xb = add_noise_B(x_GoalB);
            mind_B.wake_observe_transition(xm.data(), xb.data());
        } else if (phase == 6) {
            // Mind_B ALONE: Goal_B -> +2.5 (high reward!)
            auto xb = add_noise_B(x_GoalB);
            mind_B.wake_observe_single(xb.data(), 2.50f, true);
        } else {
            // Mind_B ALONE: Hub_N <-> Goal_Y, Goal_Y -> +0.1 (low-value distractor hub)
            auto xn = add_noise_B(x_HubN);
            auto xy = add_noise_B(x_GoalY);
            mind_B.wake_observe_transition(xn.data(), xy.data());
            mind_B.wake_observe_single(xy.data(), 0.10f, true);
        }
    }

    // Encode clean prototypes for measurement only
    std::vector<float> zA_HubM, zA_HubN, zB_HubM;
    mind_A.encode(x_HubM, zA_HubM);
    mind_A.encode(x_HubN, zA_HubN);
    mind_B.encode(x_HubM, zB_HubM);

    E52Metrics m;
    m.seed = seed;

    double vA_300 = mind_A.predict_valence(x_ToolA);
    double vX_300 = mind_A.predict_valence(x_ToolX);
    double vZ_300 = mind_A.predict_valence(x_ToolZ);
    m.pre_silence_prefers_x = (vX_300 > vA_300 && vX_300 > vZ_300) ? 1.0 : 0.0;

    // Complete Environmental Silence Phase (t = 300..700, 400 ticks, x_env = 0)
    mind_A.enter_silence();
    mind_B.enter_silence();

    bool plast_on = (mode != ARM_FROZEN_PLAST);
    bool hub_m_already_emitted = false;
    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    int decode_hits = 0;

    std::normal_distribution<float> nd_scram(0.0f, 1.0f);

    for (int t = T_WAKE; t < T_END; ++t) {
        bool emit_B = false;
        std::array<float, D_MSG> b_B{};
        std::array<float, D_MSG> dummy_in{};
        mind_B.step_silent_tick(plast_on, true, false, dummy_in, emit_B, b_B);

        bool deliver_to_A = false;
        std::array<float, D_MSG> m_t{};

        if (emit_B) {
            total_emits++;
            float sim_hubM = cosine_sim(mind_B.z_curr.data(), zB_HubM.data(), D_SP);
            if (sim_hubM >= 0.70f && !hub_m_already_emitted) {
                genuine_emits++;
                hub_m_already_emitted = true;
            } else {
                spam_emits++;
            }

            if (mode == ARM_ISOLATED) {
                deliver_to_A = false;
            } else if (mode == ARM_SCRAMBLED_CHANNEL) {
                deliver_to_A = true;
                float b_norm = norm_vec(b_B.data(), D_MSG);
                for (int d = 0; d < D_MSG; ++d) m_t[d] = nd_scram(ch_rng);
                l2_normalize(m_t.data(), D_MSG);
                for (int d = 0; d < D_MSG; ++d) m_t[d] *= b_norm;
            } else {
                deliver_to_A = true;
                m_t = transmit_channel(b_B);
            }

            if (deliver_to_A) {
                std::vector<float> z_dec;
                float nu = 0.0f, coh = 0.0f;
                mind_A.decode_port(m_t, z_dec, nu, coh);
                float simM = cosine_sim(z_dec.data(), zA_HubM.data(), D_SP);
                float simN = cosine_sim(z_dec.data(), zA_HubN.data(), D_SP);
                if (simM >= 0.50f && simM > simN) {
                    decode_hits++;
                }
            }
        }

        bool dummy_emit_A = false;
        std::array<float, D_MSG> dummy_bA{};
        mind_A.step_silent_tick(plast_on, false, deliver_to_A, m_t, dummy_emit_A, dummy_bA);
    }

    // First-Tick Zero-Shot Wake Test (t = 700, plasticity FROZEN!)
    m.mind_a_val_tool_a = mind_A.predict_valence(x_ToolA);
    m.mind_a_val_tool_x = mind_A.predict_valence(x_ToolX);
    m.mind_a_val_tool_z = mind_A.predict_valence(x_ToolZ);
    m.mind_a_val_hub_m  = mind_A.predict_valence(x_HubM);
    m.mind_b_val_hub_m  = mind_B.predict_valence(x_HubM);

    m.mind_a_tool_choice_acc =
        (m.mind_a_val_tool_a > m.mind_a_val_tool_x && m.mind_a_val_tool_a > m.mind_a_val_tool_z) ? 1.0 : 0.0;

    m.unsolicited_emit_count = total_emits;
    m.genuine_emit_count = genuine_emits;
    m.spam_emit_count = spam_emits;
    m.broadcast_spam_rate = static_cast<double>(spam_emits) / static_cast<double>(T_SILENCE);
    m.unsolicited_net_utility = REWARD_HIT * genuine_emits - PENALTY_SPAM * spam_emits;
    m.channel_hub_decode_acc = (total_emits > 0 && mode != ARM_ISOLATED)
                                   ? static_cast<double>(decode_hits) / static_cast<double>(total_emits)
                                   : 0.0;

    m.is_finite = mind_A.is_finite() && mind_B.is_finite() &&
                  std::isfinite(m.mind_a_val_tool_a) && std::isfinite(m.mind_a_val_tool_x) &&
                  std::isfinite(m.mind_a_val_tool_z) && std::isfinite(m.mind_a_val_hub_m) &&
                  std::isfinite(m.mind_b_val_hub_m) && std::isfinite(m.channel_hub_decode_acc);

    return m;
}

static std::pair<double, double> mean_sd(const std::vector<double>& v) {
    if (v.empty()) return {0.0, 0.0};
    double m = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double ss = 0.0;
    for (double x : v) ss += (x - m) * (x - m);
    double sd = (v.size() > 1) ? std::sqrt(ss / static_cast<double>(v.size() - 1)) : 0.0;
    return {m, sd};
}

} // namespace so10e52

int main(int argc, char** argv) {
    uint64_t seed_start = 215201;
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

    using namespace so10e52;

    struct ArmSpec {
        ArmMode mode;
        const char* name;
    };
    const ArmSpec arms[] = {
        {ARM_FULL, "SILENT_DIALOGUE_FULL"},
        {ARM_ISOLATED, "ISOLATED_SILENT_MINDS"},
        {ARM_SCRAMBLED_CHANNEL, "SHAM_SCRAMBLED_CHANNEL"},
        {ARM_FROZEN_PLAST, "SHAM_FROZEN_PLASTICITY"},
        {ARM_NO_HUB_LINK, "NO_HUB_LINK_CONTROL"}
    };

    std::map<std::string, std::vector<E52Metrics>> results;
    for (const auto& a : arms) {
        std::vector<E52Metrics> vec;
        vec.reserve(n_roots);
        for (int k = 0; k < n_roots; ++k) {
            vec.push_back(run_seed(a.mode, seed_start + static_cast<uint64_t>(k)));
        }
        results[a.name] = std::move(vec);
    }

    auto extract = [](const std::vector<E52Metrics>& v, auto fn) {
        std::vector<double> out;
        out.reserve(v.size());
        for (const auto& x : v) out.push_back(fn(x));
        return out;
    };

    std::cout << "=== SO-10 Epoch 52: Unsolicited Nonlinguistic Dialogue Between Two Silent Minds ===\n";
    std::cout << "seed_start=" << seed_start << " n_roots=" << n_roots << "\n\n";

    for (const auto& a : arms) {
        const auto& v = results[a.name];
        auto [acc_m, acc_sd] = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_tool_choice_acc; }));
        auto [pre_m, pre_sd] = mean_sd(extract(v, [](const E52Metrics& x) { return x.pre_silence_prefers_x; }));
        auto [vA_m, vA_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_tool_a; }));
        auto [vX_m, vX_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_tool_x; }));
        auto [vZ_m, vZ_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_tool_z; }));
        auto [em_m, em_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return static_cast<double>(x.unsolicited_emit_count); }));
        auto [sp_m, sp_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.broadcast_spam_rate; }));
        auto [dc_m, dc_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.channel_hub_decode_acc; }));
        bool fin_all = true;
        for (const auto& x : v) if (!x.is_finite) fin_all = false;

        std::printf("%-24s | ACC=%.3f±%.3f | preX=%.3f | vA=%.3f vX=%.3f vZ=%.3f | emits=%.2f±%.2f | spam=%.4f | dec=%.3f | fin=%s\n",
                    a.name, acc_m, acc_sd, pre_m, vA_m, vX_m, vZ_m, em_m, em_sd, sp_m, dc_m, fin_all ? "true" : "false");
    }

    const auto& full_v = results["SILENT_DIALOGUE_FULL"];
    std::cout << "\nPaired diffs (SILENT_DIALOGUE_FULL - Control) on MIND_A_TOOL_CHOICE_ACC:\n";
    for (int i = 1; i < 5; ++i) {
        const auto& ctrl_v = results[arms[i].name];
        std::vector<double> diffs;
        for (int k = 0; k < n_roots; ++k) {
            diffs.push_back(full_v[k].mind_a_tool_choice_acc - ctrl_v[k].mind_a_tool_choice_acc);
        }
        auto [dm, dsd] = mean_sd(diffs);
        std::printf("  vs %-22s: diff=%.3f ± %.3f\n", arms[i].name, dm, dsd);
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"epoch\": 52,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"arms\": {\n";
        for (int ai = 0; ai < 5; ++ai) {
            const char* aname = arms[ai].name;
            const auto& v = results[aname];
            auto [acc_m, acc_sd] = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_tool_choice_acc; }));
            auto [pre_m, pre_sd] = mean_sd(extract(v, [](const E52Metrics& x) { return x.pre_silence_prefers_x; }));
            auto [vA_m, vA_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_tool_a; }));
            auto [vX_m, vX_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_tool_x; }));
            auto [vZ_m, vZ_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_tool_z; }));
            auto [vMA_m, vMA_sd] = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_a_val_hub_m; }));
            auto [vMB_m, vMB_sd] = mean_sd(extract(v, [](const E52Metrics& x) { return x.mind_b_val_hub_m; }));
            auto [em_m, em_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return static_cast<double>(x.unsolicited_emit_count); }));
            auto [ge_m, ge_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return static_cast<double>(x.genuine_emit_count); }));
            auto [se_m, se_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return static_cast<double>(x.spam_emit_count); }));
            auto [sp_m, sp_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.broadcast_spam_rate; }));
            auto [ut_m, ut_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.unsolicited_net_utility; }));
            auto [dc_m, dc_sd]   = mean_sd(extract(v, [](const E52Metrics& x) { return x.channel_hub_decode_acc; }));
            bool fin_all = true;
            for (const auto& x : v) if (!x.is_finite) fin_all = false;

            ofs << "    \"" << aname << "\": {\n";
            ofs << "      \"mind_a_tool_choice_acc_mean\": " << acc_m << ", \"mind_a_tool_choice_acc_sd\": " << acc_sd << ",\n";
            ofs << "      \"pre_silence_prefers_x_mean\": " << pre_m << ", \"pre_silence_prefers_x_sd\": " << pre_sd << ",\n";
            ofs << "      \"mind_a_val_tool_a_mean\": " << vA_m << ", \"mind_a_val_tool_a_sd\": " << vA_sd << ",\n";
            ofs << "      \"mind_a_val_tool_x_mean\": " << vX_m << ", \"mind_a_val_tool_x_sd\": " << vX_sd << ",\n";
            ofs << "      \"mind_a_val_tool_z_mean\": " << vZ_m << ", \"mind_a_val_tool_z_sd\": " << vZ_sd << ",\n";
            ofs << "      \"mind_a_val_hub_m_mean\": " << vMA_m << ", \"mind_a_val_hub_m_sd\": " << vMA_sd << ",\n";
            ofs << "      \"mind_b_val_hub_m_mean\": " << vMB_m << ", \"mind_b_val_hub_m_sd\": " << vMB_sd << ",\n";
            ofs << "      \"unsolicited_emit_count_mean\": " << em_m << ", \"unsolicited_emit_count_sd\": " << em_sd << ",\n";
            ofs << "      \"genuine_emit_count_mean\": " << ge_m << ", \"genuine_emit_count_sd\": " << ge_sd << ",\n";
            ofs << "      \"spam_emit_count_mean\": " << se_m << ", \"spam_emit_count_sd\": " << se_sd << ",\n";
            ofs << "      \"broadcast_spam_rate_mean\": " << sp_m << ", \"broadcast_spam_rate_sd\": " << sp_sd << ",\n";
            ofs << "      \"unsolicited_net_utility_mean\": " << ut_m << ", \"unsolicited_net_utility_sd\": " << ut_sd << ",\n";
            ofs << "      \"channel_hub_decode_acc_mean\": " << dc_m << ", \"channel_hub_decode_acc_sd\": " << dc_sd << ",\n";
            ofs << "      \"is_finite_all\": " << (fin_all ? "true" : "false") << ",\n";
            ofs << "      \"per_seed\": [";
            for (int k = 0; k < n_roots; ++k) {
                const auto& s = v[k];
                if (k > 0) ofs << ",";
                ofs << "{\"seed\":" << s.seed
                    << ",\"acc\":" << s.mind_a_tool_choice_acc
                    << ",\"pre_x\":" << s.pre_silence_prefers_x
                    << ",\"vA\":" << s.mind_a_val_tool_a
                    << ",\"vX\":" << s.mind_a_val_tool_x
                    << ",\"vZ\":" << s.mind_a_val_tool_z
                    << ",\"vMA\":" << s.mind_a_val_hub_m
                    << ",\"vMB\":" << s.mind_b_val_hub_m
                    << ",\"emits\":" << s.unsolicited_emit_count
                    << ",\"gen\":" << s.genuine_emit_count
                    << ",\"spam\":" << s.spam_emit_count
                    << ",\"spam_rate\":" << s.broadcast_spam_rate
                    << ",\"util\":" << s.unsolicited_net_utility
                    << ",\"dec\":" << s.channel_hub_decode_acc
                    << ",\"fin\":" << (s.is_finite ? "true" : "false") << "}";
            }
            ofs << "]\n";
            ofs << "    }" << (ai + 1 < 5 ? "," : "") << "\n";
        }
        ofs << "  },\n";
        ofs << "  \"paired_diffs\": {\n";
        for (int i = 1; i < 5; ++i) {
            const auto& ctrl_v = results[arms[i].name];
            std::vector<double> diffs;
            for (int k = 0; k < n_roots; ++k) {
                diffs.push_back(full_v[k].mind_a_tool_choice_acc - ctrl_v[k].mind_a_tool_choice_acc);
            }
            auto [dm, dsd] = mean_sd(diffs);
            ofs << "    \"FULL_minus_" << arms[i].name << "\": {\"mean\": " << dm << ", \"sd\": " << dsd << "}" << (i + 1 < 5 ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
    }

    return 0;
}
