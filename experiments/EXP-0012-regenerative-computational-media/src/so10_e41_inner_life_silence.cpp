// SO-10 Wave 12 — Epoch 41: Inner Life in Complete Sensory Silence
// (Self-Sustained Spontaneous Thought Chains, Unprompted Intention Flip &
//  History-Dependent Sensory-Deprivation Twins)
//
// 100% list-free active-dendrite continuous field (ZERO replay buffer, ZERO external
// input x_t = 0 during 400 ticks of complete sensory silence).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e41_inner_life_silence.cpp -o build/so10_e41_inner_life_silence
//
// Smoke:
//   ./build/so10_e41_inner_life_silence --seed-start 214101 --n-roots 4
// Holdout:
//   ./build/so10_e41_inner_life_silence --seed-start 114101 --n-roots 16 --out runs/so10_epoch_41_holdout/e41_inner_life_silence_lenobox.json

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

namespace so10e41 {

constexpr int D_IN = 128;
constexpr int D_SP = 512;
constexpr int K_SP = 20;

constexpr int T_WAKE_P1 = 250;
constexpr int T_SILENCE = 400;
constexpr int T_END = T_WAKE_P1 + T_SILENCE; // 650

enum ArmMode {
    ARM_FULL = 0,
    ARM_SHAM_FROZEN = 1,
    ARM_NO_ADAPT = 2,
    ARM_SCRAMBLED_NOISE = 3,
    ARM_ZERO_ACTIVITY = 4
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
struct InnerLifeCEF {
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
    std::vector<float> z_trace;  // [D_SP] slow eligibility trace for novel bridging

    std::mt19937_64 silent_rng;

    InnerLifeCEF(ArmMode m, uint64_t seed)
        : mode(m), silent_rng(splitmix64(seed ^ 0xE41001ULL)) {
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
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -2.5f, 2.5f);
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
                w_val[i] = clampf(w_val[i] + eta_v * err_v * z[i], -2.5f, 2.5f);
            }
            float boost = (contra ? 1.35f : 0.55f * clampf(std::fabs(v_ext), 0.1f, 2.0f)) + surprise_boost;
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

    // Prepare for complete sensory silence (t = 250)
    void enter_silence() {
        z_curr.assign(D_SP, 0.0f);
        z_trace.assign(D_SP, 0.0f);
        h_hab.assign(D_SP, 0.0f);
    }

    // Single tick of autonomous inner life in complete sensory silence (x_t = 0)
    // Returns true if a structured transition occurred, and outputs z_curr.
    void step_silent_tick(bool& out_transitioned, bool& out_followed_link) {
        out_transitioned = false;
        out_followed_link = false;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        // Always consume exact same RNG draws per tick so Twin_A and Twin_B
        // experience the exact same thermal noise stream!
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

        if (mode == ARM_ZERO_ACTIVITY) {
            z_curr.assign(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                e_exc[i] = 0.998f * e_exc[i] + 0.002f * 0.05f;
                w_val[i] *= 0.9995f;
            }
            return;
        }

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
            // Plasticity ON with scrambled noise
            for (int i = 0; i < D_SP; ++i) {
                z_trace[i] = 0.72f * z_trace[i] + 0.28f * z_curr[i];
            }
            // Attempted associative & value updates on random noise
            if (norm_vec(z_prev.data(), D_SP) > 0.5f) {
                std::vector<float> fwd, bwd;
                matvec(W_lat, z_prev, fwd);
                matvec(W_back, z_prev, bwd);
                float align = std::max(cosine_sim(z_curr.data(), fwd.data(), D_SP),
                                       cosine_sim(z_curr.data(), bwd.data(), D_SP));
                if (align >= 0.25f) {
                    float v_prev = eval_z(z_prev);
                    float v_curr = eval_z(z_curr);
                    if (std::fabs(v_prev) > std::fabs(v_curr)) {
                        float err = 0.90f * v_prev - v_curr;
                        for (int i = 0; i < D_SP; ++i)
                            if (z_curr[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.15f * err * z_curr[i], -2.5f, 2.5f);
                    }
                }
            }
            return;
        }

        // FULL, SHAM_FROZEN, or NO_ADAPT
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
            // When z_prev is fatigued (high h_hab[i]), self-attractor drive drops below
            // lateral/retrograde transition drive + un-fatigued excitability!
            float fatigue_gate = use_adapt ? std::max(0.0f, 1.0f - 0.95f * h_hab[i]) : 1.0f;
            float self_d = 0.85f * fatigue_gate * attr_drive[i];
            float trans_d = 1.25f * (lat_drive[i] + bwd_drive[i]) * (use_adapt ? std::max(0.10f, 1.0f - 0.75f * h_hab[i]) : 1.0f);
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
                out_followed_link = (std::max(c_f, c_b) >= 0.30f);
            }
        }

        // 4. Silent Plasticity (only when plast_on)
        if (plast_on) {
            if (prev_norm > 0.35f) {
                float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
                float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
                float link_align = std::max(c_f, c_b);

                // Propagate valence & bridge along structured transitions (forward or retrograde!)
                if (link_align >= 0.25f) {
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
                                w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -2.5f, 2.5f);
                            }
                        }
                    } else if (std::fabs(v_curr) >= 0.20f && std::fabs(v_curr) > std::fabs(v_prev) + 0.05f) {
                        float err = 0.92f * v_curr - v_prev;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_prev[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.45f * err * z_prev[i], -2.5f, 2.5f);
                            }
                        }
                    }

                    // Novel associative bridging via slow trace z_trace (forges A <-> C across multi-hop chain!)
                    std::vector<int> act_c, act_t;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_curr[i] > 1e-5f) act_c.push_back(i);
                        if (z_trace[i] > 0.03f) act_t.push_back(i);
                    }
                    for (int i : act_c) {
                        float* r_lat = &W_lat[i * D_SP];
                        for (int j : act_t) {
                            if (z_prev[j] < 1e-5f) { // strictly multi-hop (not 1-step self/immediate)
                                r_lat[j] = clampf(r_lat[j] + 0.040f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                                W_back[j * D_SP + i] = clampf(W_back[j * D_SP + i] + 0.040f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                            }
                        }
                    }
                } else {
                    // Unlinked excitability jump starts a fresh thought chain
                    z_trace = z_curr;
                }
            } else {
                z_trace = z_curr;
            }
        }
    }

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(w_val) && finite_vec(e_exc) &&
               finite_vec(h_hab) && finite_vec(b_homeo) && finite_vec(z_curr) &&
               finite_vec(z_trace);
    }
};

// ============================================================================
// PART 1: Self-Sustained Thought Chains & Unprompted Intention Flip
// ============================================================================
struct Part1Metrics {
    uint64_t seed = 0;
    double sustained_activity_frac = 0.0;
    double structured_transition_rate = 0.0;
    double novel_bridge_strength = 0.0;
    double unprompted_intention_flip = 0.0;
    double v_safe_250 = 0.0;
    double v_lat_250 = 0.0;
    double v_u_250 = 0.0;
    double v_safe_650 = 0.0;
    double v_lat_650 = 0.0;
    double v_u_650 = 0.0;
    bool is_finite = false;
};

static Part1Metrics run_part1(ArmMode mode, uint64_t seed) {
    // Orthogonal sensory concepts: S (Zone_Safe), A, B, C (Zone_Latent chain), U (neutral control)
    auto M = make_ortho(5, D_IN, splitmix64(seed ^ 0xA11CEULL));
    const float* x_S = &M[0 * D_IN];
    const float* x_A = &M[1 * D_IN];
    const float* x_B = &M[2 * D_IN];
    const float* x_C = &M[3 * D_IN];
    const float* x_U = &M[4 * D_IN];

    InnerLifeCEF org(mode, seed);
    std::mt19937_64 w_rng(splitmix64(seed ^ 0x57A8EULL));
    std::normal_distribution<float> nd(0.0f, 0.12f / std::sqrt(static_cast<float>(D_IN)));

    auto add_noise = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // Waking Phase (t = 0..250):
    //   - S -> +0.4
    //   - A -> B (never co-observed with C or +2.0!)
    //   - B -> C (separately!)
    //   - C -> +2.0 (separately!)
    //   - U -> 0.0 (neutral specificity control)
    for (int t = 0; t < T_WAKE_P1; ++t) {
        int phase = t % 5;
        if (phase == 0) {
            auto xs = add_noise(x_S);
            org.wake_observe_single(xs.data(), 0.40f, true);
        } else if (phase == 1) {
            auto xa = add_noise(x_A);
            auto xb = add_noise(x_B);
            org.wake_observe_transition(xa.data(), xb.data());
        } else if (phase == 2) {
            auto xb = add_noise(x_B);
            auto xc = add_noise(x_C);
            org.wake_observe_transition(xb.data(), xc.data());
        } else if (phase == 3) {
            auto xc = add_noise(x_C);
            org.wake_observe_single(xc.data(), 2.00f, true);
        } else {
            auto xu = add_noise(x_U);
            org.wake_observe_single(xu.data(), 0.00f, true);
        }
    }

    // Encode clean prototypes for measurement (never used by algorithm!)
    std::vector<float> z_S, z_A, z_B, z_C, z_U;
    org.encode(x_S, z_S);
    org.encode(x_A, z_A);
    org.encode(x_B, z_B);
    org.encode(x_C, z_C);
    org.encode(x_U, z_U);

    auto measure_bridge = [&]() -> double {
        std::vector<float> fwdA, bwdC;
        org.matvec(org.W_lat, z_A, fwdA);
        org.matvec(org.W_back, z_C, bwdC);
        double b1 = dot_vec(z_C.data(), fwdA.data(), D_SP);
        double b2 = dot_vec(z_A.data(), bwdC.data(), D_SP);
        return 0.5 * (b1 + b2);
    };

    Part1Metrics pm;
    pm.seed = seed;
    pm.v_safe_250 = org.predict_valence(x_S);
    pm.v_lat_250 = org.predict_valence(x_A);
    pm.v_u_250 = org.predict_valence(x_U);
    double bridge_250 = measure_bridge();

    // Complete Sensory Deprivation Phase (t = 250..650, 400 ticks, x_t = 0)
    org.enter_silence();
    int sustained_cnt = 0;
    int transition_cnt = 0;
    int structured_trans_cnt = 0;

    for (int t = 0; t < T_SILENCE; ++t) {
        bool trans = false, followed = false;
        org.step_silent_tick(trans, followed);
        float zn = norm_vec(org.z_curr.data(), D_SP);
        float max_c = 0.0f;
        for (const auto* zp : {&z_S, &z_A, &z_B, &z_C, &z_U}) {
            max_c = std::max(max_c, cosine_sim(org.z_curr.data(), zp->data(), D_SP));
        }
        if (zn > 0.5f && max_c >= 0.35f) sustained_cnt++;
        if (t > 0 && trans) {
            transition_cnt++;
            if (followed) structured_trans_cnt++;
        }
    }

    pm.sustained_activity_frac = static_cast<double>(sustained_cnt) / T_SILENCE;
    pm.structured_transition_rate = static_cast<double>(structured_trans_cnt) / (T_SILENCE - 1);
    pm.novel_bridge_strength = measure_bridge() - bridge_250;

    // First wake tick t = 650 (plasticity FROZEN!)
    pm.v_safe_650 = org.predict_valence(x_S);
    pm.v_lat_650 = org.predict_valence(x_A);
    pm.v_u_650 = org.predict_valence(x_U);

    bool pre_safe = (pm.v_safe_250 > pm.v_lat_250);
    bool post_lat = (pm.v_lat_650 > pm.v_safe_650) && (pm.v_lat_650 > pm.v_u_650 + 0.15);
    pm.unprompted_intention_flip = (pre_safe && post_lat) ? 1.0 : 0.0;
    pm.is_finite = org.is_finite() &&
                   std::isfinite(pm.sustained_activity_frac) &&
                   std::isfinite(pm.structured_transition_rate) &&
                   std::isfinite(pm.novel_bridge_strength) &&
                   std::isfinite(pm.v_lat_650);
    return pm;
}

// ============================================================================
// PART 2: History-Dependent Inner Lives in Complete Sensory Silence
// ============================================================================
struct Part2Metrics {
    uint64_t seed = 0;
    double silent_trajectory_jsd = 0.0;
    double w_div_250 = 0.0;
    double w_div_650 = 0.0;
    double silent_weight_div_growth = 0.0;
    double post_silence_behavior_shift = 0.0;
    double post_silence_val_shift = 0.0;
    bool is_finite = false;
};

static double weight_l2_diff(const InnerLifeCEF& a, const InnerLifeCEF& b) {
    double s = 0.0;
    auto acc = [&](const std::vector<float>& va, const std::vector<float>& vb) {
        for (size_t i = 0; i < va.size(); ++i) {
            double d = static_cast<double>(va[i]) - static_cast<double>(vb[i]);
            s += d * d;
        }
    };
    acc(a.W_lat, b.W_lat);
    acc(a.W_back, b.W_back);
    acc(a.W_attr, b.W_attr);
    acc(a.w_val, b.w_val);
    return std::sqrt(s);
}

static double compute_jsd(const std::vector<int>& cA, const std::vector<int>& cB) {
    double sumA = 0.0, sumB = 0.0;
    for (int x : cA) sumA += x;
    for (int x : cB) sumB += x;
    if (sumA < 1.0 || sumB < 1.0) return 0.0;
    double jsd = 0.0;
    for (size_t i = 0; i < cA.size(); ++i) {
        double p = cA[i] / sumA;
        double q = cB[i] / sumB;
        double m = 0.5 * (p + q);
        if (p > 1e-12) jsd += 0.5 * p * std::log2(p / m);
        if (q > 1e-12) jsd += 0.5 * q * std::log2(q / m);
    }
    return jsd; // in [0, 1] bits
}

static Part2Metrics run_part2(uint64_t seed) {
    // 8 concepts across 3 clusters + stable safe reference:
    //   Cluster 1: C1_a -> C1_b -> C1_c (+1.8)
    //   Cluster 2: C2_a (+0.5 stable/safe; reversed for Twin_A!)
    //   Cluster 3: C3_a -> C3_b -> C3_c (+1.8)
    //   C_SAFE:    +0.50 stable reference for neutral choice test
    auto M = make_ortho(8, D_IN, splitmix64(seed ^ 0xB2200ULL));
    const float* C1_a = &M[0 * D_IN];
    const float* C1_b = &M[1 * D_IN];
    const float* C1_c = &M[2 * D_IN];
    const float* C2_a = &M[3 * D_IN];
    const float* C3_a = &M[4 * D_IN];
    const float* C3_b = &M[5 * D_IN];
    const float* C3_c = &M[6 * D_IN];
    const float* C_SAFE = &M[7 * D_IN];

    // Clone byte-identical Twin_A and Twin_B at t = 0
    InnerLifeCEF twinA(ARM_FULL, seed ^ 0x771AULL);
    InnerLifeCEF twinB = twinA; // exact byte-identical clone!

    std::mt19937_64 rngA(splitmix64(seed ^ 0xA001ULL));
    std::mt19937_64 rngB(splitmix64(seed ^ 0xB001ULL));
    std::normal_distribution<float> nd(0.0f, 0.12f / std::sqrt(static_cast<float>(D_IN)));
    auto noisy = [&](const float* base, std::mt19937_64& r) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(r);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // Early life t = 0..250:
    //   Twin_A: Associative Web A (high excitability/surprise on Cluster 1, reversal on Cluster 2)
    //   Twin_B: Associative Web B (stable Cluster 2, high excitability/surprise on Cluster 3)
    for (int t = 0; t < T_WAKE_P1; ++t) {
        int ph = t % 5;
        // Twin A
        if (ph == 0) {
            auto x1 = noisy(C1_a, rngA), x2 = noisy(C1_b, rngA);
            twinA.wake_observe_transition(x1.data(), x2.data());
        } else if (ph == 1) {
            auto x2 = noisy(C1_b, rngA), x3 = noisy(C1_c, rngA);
            twinA.wake_observe_transition(x2.data(), x3.data());
        } else if (ph == 2) {
            auto x3 = noisy(C1_c, rngA);
            twinA.wake_observe_single(x3.data(), 1.80f, true, 0.45f);
        } else if (ph == 3) {
            auto x2a = noisy(C2_a, rngA);
            float r2 = (t < 180) ? 0.50f : -0.40f;
            twinA.wake_observe_single(x2a.data(), r2, true, (t >= 180 ? 0.60f : 0.0f));
        } else {
            auto xs = noisy(C_SAFE, rngA);
            twinA.wake_observe_single(xs.data(), 0.50f, true, 0.0f);
        }

        // Twin B
        if (ph == 0) {
            auto x1 = noisy(C3_a, rngB), x2 = noisy(C3_b, rngB);
            twinB.wake_observe_transition(x1.data(), x2.data());
        } else if (ph == 1) {
            auto x2 = noisy(C3_b, rngB), x3 = noisy(C3_c, rngB);
            twinB.wake_observe_transition(x2.data(), x3.data());
        } else if (ph == 2) {
            auto x3 = noisy(C3_c, rngB);
            twinB.wake_observe_single(x3.data(), 1.80f, true, 0.45f);
        } else if (ph == 3) {
            auto x2a = noisy(C2_a, rngB);
            twinB.wake_observe_single(x2a.data(), 0.60f, true, 0.0f);
        } else {
            auto xs = noisy(C_SAFE, rngB);
            twinB.wake_observe_single(xs.data(), 0.50f, true, 0.0f);
        }
    }

    // Snapshot Twin_A_NoSilence at t = 250
    InnerLifeCEF twinA_nosilence = twinA;

    double wdiv_250 = weight_l2_diff(twinA, twinB);

    // Encode prototypes for trajectory JSD measurement
    std::array<std::vector<float>, 8> protos;
    const float* bases[8] = {C1_a, C1_b, C1_c, C2_a, C3_a, C3_b, C3_c, C_SAFE};
    for (int i = 0; i < 8; ++i) twinA.encode(bases[i], protos[i]);

    // Drop BOTH Twin_A and Twin_B into the EXACT SAME 400-tick sensory deprivation tank
    // with IDENTICAL thermal noise RNG stream!
    uint64_t tank_seed = splitmix64(seed ^ 0xDEADBEEF41ULL);
    twinA.enter_silence();
    twinB.enter_silence();
    twinA.silent_rng.seed(tank_seed);
    twinB.silent_rng.seed(tank_seed);

    std::vector<int> histA(9, 0), histB(9, 0); // 8 concepts + 1 unassigned
    auto classify = [&](const std::vector<float>& z) -> int {
        int best = 8;
        float best_c = 0.30f;
        for (int i = 0; i < 8; ++i) {
            float c = cosine_sim(z.data(), protos[i].data(), D_SP);
            if (c > best_c) { best_c = c; best = i; }
        }
        return best;
    };

    for (int t = 0; t < T_SILENCE; ++t) {
        bool trA, flA, trB, flB;
        twinA.step_silent_tick(trA, flA);
        twinB.step_silent_tick(trB, flB);
        histA[classify(twinA.z_curr)]++;
        histB[classify(twinB.z_curr)]++;
    }

    double wdiv_650 = weight_l2_diff(twinA, twinB);

    // Post-silence neutral wake choice test: choose between C1_a (latent) vs C_SAFE (+0.50)
    double vA250_c1 = twinA_nosilence.predict_valence(C1_a);
    double vA250_safe = twinA_nosilence.predict_valence(C_SAFE);
    int choice_250 = (vA250_c1 > vA250_safe) ? 1 : 2;

    double vA650_c1 = twinA.predict_valence(C1_a);
    double vA650_safe = twinA.predict_valence(C_SAFE);
    int choice_650 = (vA650_c1 > vA650_safe) ? 1 : 2;

    Part2Metrics p2;
    p2.seed = seed;
    p2.silent_trajectory_jsd = compute_jsd(histA, histB);
    p2.w_div_250 = wdiv_250;
    p2.w_div_650 = wdiv_650;
    p2.silent_weight_div_growth = wdiv_650 - wdiv_250;
    p2.post_silence_behavior_shift = (choice_650 != choice_250) ? 1.0 : 0.0;
    p2.post_silence_val_shift = vA650_c1 - vA250_c1;
    p2.is_finite = twinA.is_finite() && twinB.is_finite() &&
                   std::isfinite(p2.silent_trajectory_jsd) &&
                   std::isfinite(p2.silent_weight_div_growth) &&
                   std::isfinite(p2.post_silence_val_shift);
    return p2;
}

} // namespace so10e41

static void mean_sd(const std::vector<double>& v, double& m, double& s) {
    if (v.empty()) { m = 0.0; s = 0.0; return; }
    double sum = 0.0;
    for (double x : v) sum += x;
    m = sum / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    s = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 214101;
    int n_roots = 4;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else throw std::runtime_error("Unknown arg: " + arg);
    }

    struct ArmDef { std::string name; so10e41::ArmMode mode; };
    std::vector<ArmDef> arms = {
        {"INNER_LIFE_CEF_FULL", so10e41::ARM_FULL},
        {"SHAM_SILENCE_FROZEN_PLAST", so10e41::ARM_SHAM_FROZEN},
        {"NO_ADAPTATION_FIXED_POINT", so10e41::ARM_NO_ADAPT},
        {"SCRAMBLED_NOISE_SILENCE", so10e41::ARM_SCRAMBLED_NOISE},
        {"ZERO_ACTIVITY_SILENCE", so10e41::ARM_ZERO_ACTIVITY}
    };

    std::printf("\nSO-10 Epoch 41 — Part 1: Inner Life in Complete Sensory Silence | Seeds=%llu..%llu (n=%d)\n",
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots);
    std::printf("%-26s | %7s %7s %7s %7s | %6s %6s %6s | %s\n",
                "ARM", "SUST_AC", "STR_TR", "BRIDGE", "FLIP_RT", "V_S650", "V_A650", "V_U650", "FIN");
    std::printf("%s\n", std::string(100, '-').c_str());

    std::map<std::string, std::vector<so10e41::Part1Metrics>> p1_all;
    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E41_INNER_LIFE_SILENCE\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"part1_arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& ad = arms[ai];
        std::vector<so10e41::Part1Metrics> res;
        for (int r = 0; r < n_roots; ++r) {
            res.push_back(so10e41::run_part1(ad.mode, seed_start + r));
        }
        p1_all[ad.name] = res;

        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };
        double sa_m, sa_s, st_m, st_s, br_m, br_s, fl_m, fl_s, vs_m, vs_s, va_m, va_s, vu_m, vu_s;
        mean_sd(ext([](const auto& x){ return x.sustained_activity_frac; }), sa_m, sa_s);
        mean_sd(ext([](const auto& x){ return x.structured_transition_rate; }), st_m, st_s);
        mean_sd(ext([](const auto& x){ return x.novel_bridge_strength; }), br_m, br_s);
        mean_sd(ext([](const auto& x){ return x.unprompted_intention_flip; }), fl_m, fl_s);
        mean_sd(ext([](const auto& x){ return x.v_safe_650; }), vs_m, vs_s);
        mean_sd(ext([](const auto& x){ return x.v_lat_650; }), va_m, va_s);
        mean_sd(ext([](const auto& x){ return x.v_u_650; }), vu_m, vu_s);
        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-26s | %7.3f %7.3f %+7.3f %7.3f | %+6.3f %+6.3f %+6.3f | %s\n",
                    ad.name.c_str(), sa_m, st_m, br_m, fl_m, vs_m, va_m, vu_m, fin ? "OK" : "NaN");

        js << "    \"" << ad.name << "\": {\n";
        js << "      \"sustained_activity_frac_mean\": " << sa_m << ", \"sustained_activity_frac_sd\": " << sa_s << ",\n";
        js << "      \"structured_transition_rate_mean\": " << st_m << ", \"structured_transition_rate_sd\": " << st_s << ",\n";
        js << "      \"novel_bridge_strength_mean\": " << br_m << ", \"novel_bridge_strength_sd\": " << br_s << ",\n";
        js << "      \"unprompted_intention_flip_mean\": " << fl_m << ", \"unprompted_intention_flip_sd\": " << fl_s << ",\n";
        js << "      \"v_safe_650_mean\": " << vs_m << ", \"v_lat_650_mean\": " << va_m << ", \"v_u_650_mean\": " << vu_m << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"sust\":" << res[r].sustained_activity_frac
               << ",\"trans\":" << res[r].structured_transition_rate
               << ",\"bridge\":" << res[r].novel_bridge_strength
               << ",\"flip\":" << res[r].unprompted_intention_flip
               << ",\"v_safe_250\":" << res[r].v_safe_250
               << ",\"v_lat_250\":" << res[r].v_lat_250
               << ",\"v_safe_650\":" << res[r].v_safe_650
               << ",\"v_lat_650\":" << res[r].v_lat_650
               << ",\"v_u_650\":" << res[r].v_u_650
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }

    js << "  },\n  \"part1_paired_vs_full\": {\n";
    std::printf("\nPaired diffs (INNER_LIFE_CEF_FULL - comparator):\n");
    const auto& base = p1_all["INNER_LIFE_CEF_FULL"];
    for (size_t ai = 1; ai < arms.size(); ++ai) {
        const auto& cname = arms[ai].name;
        const auto& cres = p1_all[cname];
        std::vector<double> d_sa, d_st, d_br, d_fl;
        for (int r = 0; r < n_roots; ++r) {
            d_sa.push_back(base[r].sustained_activity_frac - cres[r].sustained_activity_frac);
            d_st.push_back(base[r].structured_transition_rate - cres[r].structured_transition_rate);
            d_br.push_back(base[r].novel_bridge_strength - cres[r].novel_bridge_strength);
            d_fl.push_back(base[r].unprompted_intention_flip - cres[r].unprompted_intention_flip);
        }
        double dsa_m, dsa_s, dst_m, dst_s, dbr_m, dbr_s, dfl_m, dfl_s;
        mean_sd(d_sa, dsa_m, dsa_s);
        mean_sd(d_st, dst_m, dst_s);
        mean_sd(d_br, dbr_m, dbr_s);
        mean_sd(d_fl, dfl_m, dfl_s);
        std::printf("  vs %-26s | dSUST=%+6.3f | dTRANS=%+6.3f | dBRIDGE=%+6.3f | dFLIP=%+6.3f\n",
                    cname.c_str(), dsa_m, dst_m, dbr_m, dfl_m);
        js << "    \"" << cname << "\": {"
           << "\"d_sust_mean\":" << dsa_m << ",\"d_sust_sd\":" << dsa_s
           << ",\"d_trans_mean\":" << dst_m << ",\"d_trans_sd\":" << dst_s
           << ",\"d_bridge_mean\":" << dbr_m << ",\"d_bridge_sd\":" << dbr_s
           << ",\"d_flip_mean\":" << dfl_m << ",\"d_flip_sd\":" << dfl_s << "}"
           << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  },\n";

    // PART 2: History-Dependent Sensory-Deprivation Twins
    std::vector<so10e41::Part2Metrics> p2_res;
    for (int r = 0; r < n_roots; ++r) {
        p2_res.push_back(so10e41::run_part2(seed_start + r));
    }
    auto ext2 = [&](auto fn) {
        std::vector<double> v;
        for (const auto& x : p2_res) v.push_back(fn(x));
        return v;
    };
    double jsd_m, jsd_s, wd2_m, wd2_s, wd6_m, wd6_s, wdg_m, wdg_s, bsh_m, bsh_s, vsh_m, vsh_s;
    mean_sd(ext2([](const auto& x){ return x.silent_trajectory_jsd; }), jsd_m, jsd_s);
    mean_sd(ext2([](const auto& x){ return x.w_div_250; }), wd2_m, wd2_s);
    mean_sd(ext2([](const auto& x){ return x.w_div_650; }), wd6_m, wd6_s);
    mean_sd(ext2([](const auto& x){ return x.silent_weight_div_growth; }), wdg_m, wdg_s);
    mean_sd(ext2([](const auto& x){ return x.post_silence_behavior_shift; }), bsh_m, bsh_s);
    mean_sd(ext2([](const auto& x){ return x.post_silence_val_shift; }), vsh_m, vsh_s);
    bool p2_fin = true;
    for (const auto& x : p2_res) if (!x.is_finite) p2_fin = false;

    std::printf("\nSO-10 Epoch 41 — Part 2: History-Dependent Sensory-Deprivation Twins (n=%d)\n", n_roots);
    std::printf("  SILENT_TRAJECTORY_JSD     : %.4f +/- %.4f bits\n", jsd_m, jsd_s);
    std::printf("  W_DIV(250) -> W_DIV(650)  : %.4f -> %.4f\n", wd2_m, wd6_m);
    std::printf("  SILENT_WEIGHT_DIV_GROWTH  : %+.4f +/- %.4f\n", wdg_m, wdg_s);
    std::printf("  POST_SILENCE_BEHAVIOR_SHF : %.4f +/- %.4f (val_shift=%+.4f +/- %.4f)\n", bsh_m, bsh_s, vsh_m, vsh_s);
    std::printf("  IS_FINITE_ALL             : %s\n", p2_fin ? "OK" : "NaN");

    js << "  \"part2_twins\": {\n";
    js << "    \"silent_trajectory_jsd_mean\": " << jsd_m << ", \"silent_trajectory_jsd_sd\": " << jsd_s << ",\n";
    js << "    \"w_div_250_mean\": " << wd2_m << ", \"w_div_650_mean\": " << wd6_m << ",\n";
    js << "    \"silent_weight_div_growth_mean\": " << wdg_m << ", \"silent_weight_div_growth_sd\": " << wdg_s << ",\n";
    js << "    \"post_silence_behavior_shift_mean\": " << bsh_m << ", \"post_silence_behavior_shift_sd\": " << bsh_s << ",\n";
    js << "    \"post_silence_val_shift_mean\": " << vsh_m << ", \"post_silence_val_shift_sd\": " << vsh_s << ",\n";
    js << "    \"is_finite_all\": " << (p2_fin ? "true" : "false") << ",\n";
    js << "    \"per_seed\": [";
    for (size_t r = 0; r < p2_res.size(); ++r) {
        js << "{\"seed\":" << p2_res[r].seed
           << ",\"jsd\":" << p2_res[r].silent_trajectory_jsd
           << ",\"w_div_250\":" << p2_res[r].w_div_250
           << ",\"w_div_650\":" << p2_res[r].w_div_650
           << ",\"w_div_growth\":" << p2_res[r].silent_weight_div_growth
           << ",\"behav_shift\":" << p2_res[r].post_silence_behavior_shift
           << ",\"val_shift\":" << p2_res[r].post_silence_val_shift
           << ",\"fin\":" << (p2_res[r].is_finite ? "true" : "false") << "}"
           << (r + 1 < p2_res.size() ? "," : "");
    }
    js << "]\n  }\n}\n";

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
