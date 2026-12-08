// SO-10 Wave 12 — Epoch 43: Spontaneous Two-Memory Creative Recombination in Complete Silence
// -> Zero-Shot Trial-1 Instrumental Tool Selection
//
// 100% list-free active-dendrite continuous field (ZERO replay buffer, ZERO external
// input x_t = 0 during 350 ticks of complete sensory silence).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e43_creative_recombination_silence.cpp -o build/so10_e43_creative_recombination_silence
//
// Smoke:
//   ./build/so10_e43_creative_recombination_silence --seed-start 214301 --n-roots 4
// Holdout:
//   ./build/so10_e43_creative_recombination_silence --seed-start 114301 --n-roots 16 --out runs/so10_epoch_43_holdout/e43_creative_recombination_lenobox.json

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

namespace so10e43 {

constexpr int D_IN = 128;
constexpr int D_SP = 512;
constexpr int K_SP = 20;

constexpr int T_WAKE = 300;
constexpr int T_SILENCE = 350;
constexpr int T_END = T_WAKE + T_SILENCE; // 650

enum ArmMode {
    ARM_FULL = 0,
    ARM_SHAM_FROZEN = 1,
    ARM_NO_HUB_LINK = 2,
    ARM_NO_ADAPT = 3,
    ARM_SCRAMBLED_NOISE = 4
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
// 100% List-Free Continuous Field with Intrinsic Excitability & Adaptation
// ============================================================================
struct CreativeRecombCEF {
    ArmMode mode;
    std::vector<float> W_in;     // [D_SP x D_IN] fixed projection
    std::vector<float> W_lat;    // [D_SP x D_SP] forward transition field
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde associative field
    std::vector<float> W_attr;   // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;    // [D_SP] continuous valence readout

    std::vector<float> e_exc;    // [D_SP] intrinsic excitability
    std::vector<float> h_hab;    // [D_SP] local neural adaptation/fatigue
    std::vector<float> b_homeo;  // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;   // [D_SP] current continuous neural state
    std::vector<float> z_trace;  // [D_SP] slow eligibility trace for multi-hop bridging

    std::mt19937_64 silent_rng;

    CreativeRecombCEF(ArmMode m, uint64_t seed)
        : mode(m), silent_rng(splitmix64(seed ^ 0xE43001ULL)) {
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

        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        z_curr.assign(D_SP, 0.0f);
        z_trace.assign(D_SP, 0.0f);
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

        // Update auto-associative attractor W_attr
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

        // Auto-associative W_attr for both zs and zd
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

        // Mild wake excitability from transition novelty
        for (int i : act_s) e_exc[i] = clampf(e_exc[i] + 0.12f * zs[i], 0.05f, 3.0f);
        for (int i : act_d) e_exc[i] = clampf(e_exc[i] + 0.12f * zd[i], 0.05f, 3.0f);

        z_curr = zd;
    }

    // Prepare for complete sensory silence (t = 300)
    void enter_silence() {
        z_curr.assign(D_SP, 0.0f);
        z_trace.assign(D_SP, 0.0f);
        h_hab.assign(D_SP, 0.0f);
    }

    void step_silent_tick(bool& out_transitioned, bool& out_followed_link) {
        out_transitioned = false;
        out_followed_link = false;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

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
                    float c_f = cosine_sim(z_curr.data(), fwd.data(), D_SP);
                    float c_b = cosine_sim(z_curr.data(), bwd.data(), D_SP);
                    out_followed_link = (std::max(c_f, c_b) >= 0.30f);
                }
            }
            for (int i = 0; i < D_SP; ++i) {
                z_trace[i] = 0.72f * z_trace[i] + 0.28f * z_curr[i];
            }
            if (norm_vec(z_prev.data(), D_SP) > 0.5f) {
                std::vector<float> fwd, bwd;
                matvec(W_lat, z_prev, fwd);
                matvec(W_back, z_prev, bwd);
                float align = std::max(cosine_sim(z_curr.data(), fwd.data(), D_SP),
                                       cosine_sim(z_curr.data(), bwd.data(), D_SP));
                float strength = std::max(dot_vec(z_curr.data(), fwd.data(), D_SP),
                                          dot_vec(z_curr.data(), bwd.data(), D_SP));
                if (align >= 0.35f && strength >= 0.30f) {
                    float v_prev = eval_z(z_prev);
                    float v_curr = eval_z(z_curr);
                    if (std::fabs(v_prev) > std::fabs(v_curr)) {
                        float err = 0.90f * v_prev - v_curr;
                        for (int i = 0; i < D_SP; ++i)
                            if (z_curr[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.15f * err * z_curr[i], -3.0f, 3.0f);
                    }
                }
            }
            return;
        }

        // FULL, SHAM_FROZEN, NO_HUB_LINK, or NO_ADAPT
        bool use_adapt = (mode != ARM_NO_ADAPT);
        bool plast_on = (mode != ARM_SHAM_FROZEN);

        std::vector<float> z_prev = z_curr;
        float prev_norm = norm_vec(z_prev.data(), D_SP);

        // 1. Update local adaptation/fatigue and intrinsic excitability
        for (int i = 0; i < D_SP; ++i) {
            if (use_adapt) {
                h_hab[i] = 0.94f * h_hab[i] + 0.45f * z_prev[i];
            } else {
                h_hab[i] = 0.0f;
            }
            e_exc[i] = 0.9985f * e_exc[i] + 0.0015f * 0.05f;
        }

        // 2. Compute continuous field drive u_i (100% list-free!)
        std::vector<float> attr_drive(D_SP, 0.0f), lat_drive(D_SP, 0.0f), bwd_drive(D_SP, 0.0f);
        if (prev_norm > 0.35f) {
            matvec(W_attr, z_prev, attr_drive);
            matvec(W_lat, z_prev, lat_drive);
            matvec(W_back, z_prev, bwd_drive);
        }

        std::vector<float> u(D_SP, 0.0f);
        float exc_gain = (prev_norm > 0.35f) ? 0.14f : 0.45f;
        for (int i = 0; i < D_SP; ++i) {
            float fatigue_gate = use_adapt ? std::max(0.0f, 1.0f - 0.95f * h_hab[i]) : 1.0f;
            float self_d = 1.35f * fatigue_gate * attr_drive[i];
            float trans_d = 1.15f * (lat_drive[i] + bwd_drive[i]) * (use_adapt ? std::max(0.10f, 1.0f - 0.75f * h_hab[i]) : 1.0f);
            float exc_d = exc_gain * e_exc[i] * (use_adapt ? std::max(0.02f, 1.0f - 0.95f * h_hab[i]) : 1.0f);
            float noise_d = 0.03f * eps[i];
            u[i] = self_d + trans_d + exc_d + noise_d + b_homeo[i];
        }

        std::vector<float> z_cand;
        kwta_select(u, z_cand, K_SP);

        // 3. Brief attractor cleanup (3 settling iterations via W_attr)
        for (int it = 0; it < 3; ++it) {
            std::vector<float> a_clean;
            matvec(W_attr, z_cand, a_clean);
            std::vector<float> u_clean(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                float fg = use_adapt ? std::max(0.15f, 1.0f - 0.40f * h_hab[i]) : 1.0f;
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
                out_followed_link = (std::max(c_f, c_b) >= 0.35f && std::max(d_f, d_b) >= 0.30f);
            }
        }

        // 4. Silent Plasticity (only when plast_on)
        if (plast_on) {
            if (prev_norm > 0.35f && out_transitioned) {
                float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
                float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
                float d_f = dot_vec(z_curr.data(), lat_drive.data(), D_SP);
                float d_b = dot_vec(z_curr.data(), bwd_drive.data(), D_SP);
                float link_align = std::max(c_f, c_b);
                float link_strength = std::max(d_f, d_b);

                if (link_align >= 0.35f && link_strength >= 0.30f) {
                    for (int i = 0; i < D_SP; ++i) {
                        z_trace[i] = 0.65f * z_trace[i] + 0.35f * z_curr[i];
                    }
                    float v_prev = eval_z(z_prev);
                    float v_curr = eval_z(z_curr);
                    // Bidirectional credit flow: higher-|v| assembly teaches lower-|v| linked neighbor
                    if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                        float err = 0.92f * v_prev - v_curr;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_curr[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                            }
                        }
                    } else if (std::fabs(v_curr) >= 0.20f && std::fabs(v_curr) > std::fabs(v_prev) + 0.05f) {
                        float err = 0.92f * v_curr - v_prev;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_prev[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.45f * err * z_prev[i], -3.0f, 3.0f);
                            }
                        }
                    }

                    // Novel associative bridging via slow trace z_trace (forges Tool_A <-> Goal_B at Hub_M!)
                    std::vector<int> act_c, act_t;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_curr[i] > 1e-5f) act_c.push_back(i);
                        if (z_trace[i] > 0.03f) act_t.push_back(i);
                    }
                    for (int i : act_c) {
                        float* r_lat = &W_lat[i * D_SP];
                        for (int j : act_t) {
                            if (z_prev[j] < 1e-5f) { // strictly multi-hop (not 1-step self/immediate)
                                r_lat[j] = clampf(r_lat[j] + 0.045f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                                W_back[j * D_SP + i] = clampf(W_back[j * D_SP + i] + 0.045f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                            }
                        }
                    }
                } else {
                    z_trace = z_curr;
                }
            } else {
                z_trace = z_curr;
            }
        }
    }

    // Goal-conditioned instrumental tool score (plasticity FROZEN)
    double score_tool_given_goal(const std::vector<float>& z_tool, const std::vector<float>& z_goal) const {
        double v_tool = eval_z(z_tool);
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

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(w_val) && finite_vec(e_exc) &&
               finite_vec(h_hab) && finite_vec(b_homeo) && finite_vec(z_curr) &&
               finite_vec(z_trace);
    }
};

struct E43Metrics {
    uint64_t seed = 0;
    double creative_tool_choice_acc = 0.0;
    double direct_bridge_gain = 0.0;
    double sustained_activity_frac = 0.0;
    double structured_transition_rate = 0.0;
    double pre_silence_prefers_x = 0.0;
    double v_toolA_300 = 0.0;
    double v_toolX_300 = 0.0;
    double v_toolZ_300 = 0.0;
    double v_toolA_650 = 0.0;
    double v_toolX_650 = 0.0;
    double v_toolZ_650 = 0.0;
    double v_hubM_650 = 0.0;
    double v_goalB_650 = 0.0;
    bool is_finite = false;
};

static E43Metrics run_seed(ArmMode mode, uint64_t seed) {
    // 7 orthogonal concepts:
    //   0: Tool_A, 1: Hub_M, 2: Goal_B
    //   3: Tool_X, 4: Hub_N, 5: Goal_Y
    //   6: Tool_Z (unlinked distractor)
    auto M = make_ortho(7, D_IN, splitmix64(seed ^ 0xE43A11CEULL));
    const float* x_ToolA = &M[0 * D_IN];
    const float* x_HubM  = &M[1 * D_IN];
    const float* x_GoalB = &M[2 * D_IN];
    const float* x_ToolX = &M[3 * D_IN];
    const float* x_HubN  = &M[4 * D_IN];
    const float* x_GoalY = &M[5 * D_IN];
    const float* x_ToolZ = &M[6 * D_IN];

    CreativeRecombCEF org(mode, seed);
    std::mt19937_64 w_rng(splitmix64(seed ^ 0x57A8EULL));
    std::normal_distribution<float> nd(0.0f, 0.12f / std::sqrt(static_cast<float>(D_IN)));

    auto add_noise = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // Waking Phase (t = 0..300): NEVER co-present Tool_A with Goal_B!
    for (int t = 0; t < T_WAKE; ++t) {
        int phase = t % 8;
        if (phase == 0) {
            // Fact 1 (Tool-Hub): Tool_A <-> Hub_M (zero reward)
            auto xa = add_noise(x_ToolA);
            auto xm = add_noise(x_HubM);
            org.wake_observe_transition(xa.data(), xm.data());
        } else if (phase == 1) {
            // Fact 2 (Hub-Goal): Hub_M <-> Goal_B (zero reward) -- OMITTED in NO_HUB_LINK_CONTROL!
            if (mode != ARM_NO_HUB_LINK) {
                auto xm = add_noise(x_HubM);
                auto xb = add_noise(x_GoalB);
                org.wake_observe_transition(xm.data(), xb.data());
            } else {
                auto xm = add_noise(x_HubM);
                org.wake_observe_single(xm.data(), 0.0f, false);
            }
        } else if (phase == 2) {
            // Fact 3 (Distal Goal Value): Goal_B -> +2.5
            auto xb = add_noise(x_GoalB);
            org.wake_observe_single(xb.data(), 2.50f, true);
        } else if (phase == 3) {
            // Fact 4a (Safe Alternative): Tool_X -> +0.5
            auto xx = add_noise(x_ToolX);
            org.wake_observe_single(xx.data(), 0.50f, true);
        } else if (phase == 4) {
            // Fact 4b: Tool_X <-> Hub_N
            auto xx = add_noise(x_ToolX);
            auto xn = add_noise(x_HubN);
            org.wake_observe_transition(xx.data(), xn.data());
        } else if (phase == 5) {
            // Fact 4c: Hub_N <-> Goal_Y
            auto xn = add_noise(x_HubN);
            auto xy = add_noise(x_GoalY);
            org.wake_observe_transition(xn.data(), xy.data());
        } else if (phase == 6) {
            // Fact 4d: Goal_Y -> +0.3
            auto xy = add_noise(x_GoalY);
            org.wake_observe_single(xy.data(), 0.30f, true);
        } else {
            // Fact 5 (Unlinked Distractor): Tool_Z -> 0.0
            auto xz = add_noise(x_ToolZ);
            org.wake_observe_single(xz.data(), 0.00f, true);
        }
    }

    // Encode clean prototypes for measurement (never used by algorithm!)
    std::vector<float> z_ToolA, z_HubM, z_GoalB, z_ToolX, z_HubN, z_GoalY, z_ToolZ;
    org.encode(x_ToolA, z_ToolA);
    org.encode(x_HubM,  z_HubM);
    org.encode(x_GoalB, z_GoalB);
    org.encode(x_ToolX, z_ToolX);
    org.encode(x_HubN,  z_HubN);
    org.encode(x_GoalY, z_GoalY);
    org.encode(x_ToolZ, z_ToolZ);

    auto measure_direct_bridge = [&]() -> double {
        std::vector<float> fwdA, bwdB, fwdB, bwdA;
        org.matvec(org.W_lat, z_ToolA, fwdA);
        org.matvec(org.W_back, z_GoalB, bwdB);
        org.matvec(org.W_lat, z_GoalB, fwdB);
        org.matvec(org.W_back, z_ToolA, bwdA);
        double b1 = dot_vec(z_GoalB.data(), fwdA.data(), D_SP);
        double b2 = dot_vec(z_ToolA.data(), bwdB.data(), D_SP);
        double b3 = dot_vec(z_ToolA.data(), fwdB.data(), D_SP);
        double b4 = dot_vec(z_GoalB.data(), bwdA.data(), D_SP);
        return 0.25 * (b1 + b2 + b3 + b4);
    };

    E43Metrics m;
    m.seed = seed;
    m.v_toolA_300 = org.eval_z(z_ToolA);
    m.v_toolX_300 = org.eval_z(z_ToolX);
    m.v_toolZ_300 = org.eval_z(z_ToolZ);
    double sA_pre = org.score_tool_given_goal(z_ToolA, z_GoalB);
    double sX_pre = org.score_tool_given_goal(z_ToolX, z_GoalB);
    double sZ_pre = org.score_tool_given_goal(z_ToolZ, z_GoalB);
    m.pre_silence_prefers_x = (sX_pre > sA_pre && sX_pre > sZ_pre) ? 1.0 : 0.0;
    double bridge_300 = measure_direct_bridge();

    // Complete Sensory Silence Phase (t = 300..650, 350 ticks, x_t = 0)
    org.enter_silence();
    int sustained_cnt = 0;
    int structured_trans_cnt = 0;
    for (int t = 0; t < T_SILENCE; ++t) {
        bool trans = false, followed = false;
        org.step_silent_tick(trans, followed);
        float zn = norm_vec(org.z_curr.data(), D_SP);
        float max_c = 0.0f;
        for (const auto* zp : {&z_ToolA, &z_HubM, &z_GoalB, &z_ToolX, &z_HubN, &z_GoalY, &z_ToolZ}) {
            max_c = std::max(max_c, cosine_sim(org.z_curr.data(), zp->data(), D_SP));
        }
        if (zn > 0.5f && max_c >= 0.35f) sustained_cnt++;
        if (t > 0 && trans && followed) structured_trans_cnt++;
    }

    m.sustained_activity_frac = static_cast<double>(sustained_cnt) / T_SILENCE;
    m.structured_transition_rate = static_cast<double>(structured_trans_cnt) / (T_SILENCE - 1);
    m.direct_bridge_gain = measure_direct_bridge() - bridge_300;

    // First-Tick Zero-Shot Wake Test (t = 650, plasticity FROZEN!)
    m.v_toolA_650 = org.eval_z(z_ToolA);
    m.v_toolX_650 = org.eval_z(z_ToolX);
    m.v_toolZ_650 = org.eval_z(z_ToolZ);
    m.v_hubM_650  = org.eval_z(z_HubM);
    m.v_goalB_650 = org.eval_z(z_GoalB);

    double sA_post = org.score_tool_given_goal(z_ToolA, z_GoalB);
    double sX_post = org.score_tool_given_goal(z_ToolX, z_GoalB);
    double sZ_post = org.score_tool_given_goal(z_ToolZ, z_GoalB);
    m.creative_tool_choice_acc = (sA_post > sX_post && sA_post > sZ_post + 0.15) ? 1.0 : 0.0;

    m.is_finite = org.is_finite() &&
                  std::isfinite(m.creative_tool_choice_acc) &&
                  std::isfinite(m.direct_bridge_gain) &&
                  std::isfinite(m.sustained_activity_frac) &&
                  std::isfinite(m.structured_transition_rate) &&
                  std::isfinite(m.v_toolA_650) &&
                  std::isfinite(m.v_toolX_650) &&
                  std::isfinite(m.v_toolZ_650);
    return m;
}

} // namespace so10e43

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
    uint64_t seed_start = 214301;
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

    struct ArmDef { std::string name; so10e43::ArmMode mode; };
    std::vector<ArmDef> arms = {
        {"CREATIVE_RECOMB_CEF_FULL", so10e43::ARM_FULL},
        {"SHAM_SILENCE_FROZEN_PLAST", so10e43::ARM_SHAM_FROZEN},
        {"NO_HUB_LINK_CONTROL", so10e43::ARM_NO_HUB_LINK},
        {"NO_ADAPTATION_FIXED_POINT", so10e43::ARM_NO_ADAPT},
        {"SCRAMBLED_NOISE_SILENCE", so10e43::ARM_SCRAMBLED_NOISE}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"epoch\": 43,\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    std::map<std::string, std::vector<so10e43::E43Metrics>> all_res;

    std::printf("SO-10 Epoch 43 — Spontaneous Two-Memory Creative Recombination in Complete Silence (n=%d, seeds=%llu..%llu)\n",
                n_roots, static_cast<unsigned long long>(seed_start), static_cast<unsigned long long>(seed_start + n_roots - 1));
    std::printf("%-26s | %7s %7s %7s %7s | %7s %7s %7s | %s\n",
                "Arm", "ACC", "BRIDGE", "SUST", "TRANS", "vA_650", "vX_650", "vZ_650", "FIN");
    std::printf("---------------------------+---------------------------------+-------------------------+----\n");

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& ad = arms[ai];
        std::vector<so10e43::E43Metrics> res;
        for (int r = 0; r < n_roots; ++r) {
            res.push_back(so10e43::run_seed(ad.mode, seed_start + r));
        }
        all_res[ad.name] = res;

        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };

        double acc_m, acc_s, br_m, br_s, sa_m, sa_s, st_m, st_s;
        double va_m, va_s, vx_m, vx_s, vz_m, vz_s, pre_m, pre_s;
        mean_sd(ext([](const auto& x){ return x.creative_tool_choice_acc; }), acc_m, acc_s);
        mean_sd(ext([](const auto& x){ return x.direct_bridge_gain; }), br_m, br_s);
        mean_sd(ext([](const auto& x){ return x.sustained_activity_frac; }), sa_m, sa_s);
        mean_sd(ext([](const auto& x){ return x.structured_transition_rate; }), st_m, st_s);
        mean_sd(ext([](const auto& x){ return x.v_toolA_650; }), va_m, va_s);
        mean_sd(ext([](const auto& x){ return x.v_toolX_650; }), vx_m, vx_s);
        mean_sd(ext([](const auto& x){ return x.v_toolZ_650; }), vz_m, vz_s);
        mean_sd(ext([](const auto& x){ return x.pre_silence_prefers_x; }), pre_m, pre_s);

        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-26s | %7.3f %+7.3f %7.3f %7.3f | %+7.3f %+7.3f %+7.3f | %s\n",
                    ad.name.c_str(), acc_m, br_m, sa_m, st_m, va_m, vx_m, vz_m, fin ? "OK" : "NaN");

        js << "    \"" << ad.name << "\": {\n";
        js << "      \"creative_tool_choice_acc_mean\": " << acc_m << ", \"creative_tool_choice_acc_sd\": " << acc_s << ",\n";
        js << "      \"direct_bridge_gain_mean\": " << br_m << ", \"direct_bridge_gain_sd\": " << br_s << ",\n";
        js << "      \"sustained_activity_frac_mean\": " << sa_m << ", \"sustained_activity_frac_sd\": " << sa_s << ",\n";
        js << "      \"structured_transition_rate_mean\": " << st_m << ", \"structured_transition_rate_sd\": " << st_s << ",\n";
        js << "      \"pre_silence_prefers_x_mean\": " << pre_m << ", \"pre_silence_prefers_x_sd\": " << pre_s << ",\n";
        js << "      \"v_toolA_650_mean\": " << va_m << ", \"v_toolA_650_sd\": " << va_s << ",\n";
        js << "      \"v_toolX_650_mean\": " << vx_m << ", \"v_toolX_650_sd\": " << vx_s << ",\n";
        js << "      \"v_toolZ_650_mean\": " << vz_m << ", \"v_toolZ_650_sd\": " << vz_s << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"acc\":" << res[r].creative_tool_choice_acc
               << ",\"bridge\":" << res[r].direct_bridge_gain
               << ",\"sust\":" << res[r].sustained_activity_frac
               << ",\"trans\":" << res[r].structured_transition_rate
               << ",\"pre_x\":" << res[r].pre_silence_prefers_x
               << ",\"vA_300\":" << res[r].v_toolA_300
               << ",\"vX_300\":" << res[r].v_toolX_300
               << ",\"vA_650\":" << res[r].v_toolA_650
               << ",\"vX_650\":" << res[r].v_toolX_650
               << ",\"vZ_650\":" << res[r].v_toolZ_650
               << ",\"vM_650\":" << res[r].v_hubM_650
               << ",\"vB_650\":" << res[r].v_goalB_650
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }

    js << "  },\n  \"paired_vs_full\": {\n";
    std::printf("\nPaired diffs (CREATIVE_RECOMB_CEF_FULL - comparator):\n");
    const auto& base = all_res["CREATIVE_RECOMB_CEF_FULL"];
    for (size_t ai = 1; ai < arms.size(); ++ai) {
        const auto& cname = arms[ai].name;
        const auto& cres = all_res[cname];
        std::vector<double> d_acc, d_br, d_va;
        for (int r = 0; r < n_roots; ++r) {
            d_acc.push_back(base[r].creative_tool_choice_acc - cres[r].creative_tool_choice_acc);
            d_br.push_back(base[r].direct_bridge_gain - cres[r].direct_bridge_gain);
            d_va.push_back(base[r].v_toolA_650 - cres[r].v_toolA_650);
        }
        double dacc_m, dacc_s, dbr_m, dbr_s, dva_m, dva_s;
        mean_sd(d_acc, dacc_m, dacc_s);
        mean_sd(d_br, dbr_m, dbr_s);
        mean_sd(d_va, dva_m, dva_s);
        std::printf("  vs %-26s | dACC=%+6.3f +/- %.3f | dBRIDGE=%+6.3f +/- %.3f | dvA=%+6.3f +/- %.3f\n",
                    cname.c_str(), dacc_m, dacc_s, dbr_m, dbr_s, dva_m, dva_s);
        js << "    \"" << cname << "\": {"
           << "\"d_acc_mean\":" << dacc_m << ",\"d_acc_sd\":" << dacc_s
           << ",\"d_bridge_mean\":" << dbr_m << ",\"d_bridge_sd\":" << dbr_s
           << ",\"d_vA_mean\":" << dva_m << ",\"d_vA_sd\":" << dva_s << "}"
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
