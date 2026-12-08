// SO-10 Wave 18 — Epoch 59: Unsupervised Analogical / Latent Category Abstraction
// Born Purely From Internal Silence: Forging Novel Structural Cliques Among
// Never-Co-Presented Entities -> Zero-Shot Analogical Transfer!
//
// 100% list-free active-dendrite continuous field (ZERO replay buffer, ZERO trajectory list,
// ZERO category labels, ZERO co-presentation of group members during waking).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e59_silent_analogy_abstraction.cpp -o build/so10_e59_silent_analogy_abstraction
//
// Smoke:
//   ./build/so10_e59_silent_analogy_abstraction --seed-start 215901 --n-seeds 4
// Holdout:
//   ./build/so10_e59_silent_analogy_abstraction --seed-start 115901 --n-seeds 16 --out runs/so10_epoch_59_holdout/e59_silent_analogy_abstraction_lenobox.json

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

namespace so10e59 {

constexpr int D_IN = 128;
constexpr int D_SP = 1024;
constexpr int K_SP = 20;

constexpr int T_WAKE1_CYCLES = 30; // 30 * 13 = 390 structural role exposures
constexpr int T_SILENCE1 = 400;    // 400 ticks of complete sensory silence (x_t = 0)
constexpr int T_WAKE2_STEPS = 20;  // 1-entity teaching: A1 -> +2.5, B1 -> -2.5 (10 each)
constexpr int T_SILENCE2 = 100;    // 100 ticks of brief sensory silence (x_t = 0)

enum ArmMode {
    ARM_SILENT_ANALOGY_CEF_FULL = 0,
    ARM_SHAM_SILENCE_FROZEN_PLAST = 1,
    ARM_NO_SILENCE_K0 = 2,
    ARM_NO_SHARED_ROLES_CONTROL = 3,
    ARM_SCRAMBLED_NOISE_SILENCE = 4,
    N_ARMS = 5
};

static const char* arm_name(int a) {
    switch (a) {
        case ARM_SILENT_ANALOGY_CEF_FULL:   return "SILENT_ANALOGY_CEF_FULL";
        case ARM_SHAM_SILENCE_FROZEN_PLAST: return "SHAM_SILENCE_FROZEN_PLAST";
        case ARM_NO_SILENCE_K0:             return "NO_SILENCE_K0";
        case ARM_NO_SHARED_ROLES_CONTROL:   return "NO_SHARED_ROLES_CONTROL";
        case ARM_SCRAMBLED_NOISE_SILENCE:   return "SCRAMBLED_NOISE_SILENCE";
        default:                            return "UNKNOWN";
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
// 100% List-Free Critical Continuous Field (CEF)
// ============================================================================
struct SilentAnalogyCEF {
    int arm;
    std::vector<float> W_in;     // [D_SP x D_IN] fixed projection
    std::vector<float> W_lat;    // [D_SP x D_SP] forward/lateral associative field
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde associative field
    std::vector<float> W_attr;   // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;    // [D_SP] continuous valence readout

    std::vector<float> e_exc;    // [D_SP] intrinsic excitability
    std::vector<float> h_hab;    // [D_SP] local neural adaptation/fatigue
    std::vector<float> b_homeo;  // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;   // [D_SP] current continuous neural state
    std::vector<float> z_trace;  // [D_SP] slow eligibility trace for multi-hop clique bridging

    std::mt19937_64 silent_rng;

    SilentAnalogyCEF(int a, uint64_t seed)
        : arm(a), silent_rng(splitmix64(seed ^ 0xE59001ULL)) {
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
            bool contra = (prev_v * v_ext < -0.10f);
            float eta_v = contra ? 0.75f : 0.55f;
            for (int i : act) {
                w_val[i] = clampf(w_val[i] + eta_v * err_v * z[i], -3.0f, 3.0f);
            }
            float boost = (contra ? 1.35f : 0.55f * clampf(std::fabs(v_ext), 0.1f, 2.5f));
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + boost * z[i], 0.05f, 3.0f);
            }
        } else {
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + 0.12f * z[i], 0.05f, 3.0f);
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

    void step_silent_tick(bool& out_transitioned, bool& out_followed_link) {
        out_transitioned = false;
        out_followed_link = false;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

        if (arm == ARM_SCRAMBLED_NOISE_SILENCE) {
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
                    float d_f = dot_vec(z_curr.data(), fwd.data(), D_SP);
                    float d_b = dot_vec(z_curr.data(), bwd.data(), D_SP);
                    float align = std::max(c_f, c_b);
                    float strength = std::max(d_f, d_b);
                    out_followed_link = (align >= 0.35f && strength >= 0.25f);
                    if (out_followed_link) {
                        for (int i = 0; i < D_SP; ++i) {
                            z_trace[i] = 0.65f * z_trace[i] + 0.35f * z_curr[i];
                        }
                        float v_prev = eval_z(z_prev);
                        float v_curr = eval_z(z_curr);
                        if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                            float err = 0.92f * v_prev - v_curr;
                            for (int i = 0; i < D_SP; ++i) {
                                if (z_curr[i] > 1e-5f) {
                                    w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                                }
                            }
                        }
                        std::vector<int> act_c, act_t;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_curr[i] > 1e-5f) act_c.push_back(i);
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
                        z_trace = z_curr;
                    }
                } else {
                    z_trace = z_curr;
                }
            } else {
                z_trace = z_curr;
            }
            return;
        }

        bool plast_on = (arm != ARM_SHAM_SILENCE_FROZEN_PLAST);

        std::vector<float> z_prev = z_curr;
        float prev_norm = norm_vec(z_prev.data(), D_SP);

        // 1. Update local adaptation/fatigue and intrinsic excitability
        for (int i = 0; i < D_SP; ++i) {
            h_hab[i] = 0.955f * h_hab[i] + 0.50f * z_prev[i];
            e_exc[i] = 0.9985f * e_exc[i] + 0.0015f * 0.05f;
        }

        // 2. Compute continuous field drive u_i (100% list-free)
        std::vector<float> attr_drive(D_SP, 0.0f), lat_drive(D_SP, 0.0f), bwd_drive(D_SP, 0.0f);
        if (prev_norm > 0.35f) {
            matvec(W_attr, z_prev, attr_drive);
            matvec(W_lat, z_prev, lat_drive);
            matvec(W_back, z_prev, bwd_drive);
        }

        std::vector<float> u(D_SP, 0.0f);
        float exc_gain = (prev_norm > 0.35f) ? 0.08f : 0.45f;
        for (int i = 0; i < D_SP; ++i) {
            float fatigue_gate = std::max(0.0f, 1.0f - 1.10f * h_hab[i]);
            float self_d = 1.35f * fatigue_gate * attr_drive[i];
            float trans_d = 1.15f * (lat_drive[i] + bwd_drive[i]) * std::max(0.0f, 1.0f - 1.10f * h_hab[i]);
            float exc_d = exc_gain * e_exc[i] * std::max(0.0f, 1.0f - 1.20f * h_hab[i]);
            float noise_d = 0.06f * eps[i];
            u[i] = self_d + trans_d + exc_d + noise_d + b_homeo[i];
        }

        std::vector<float> z_cand;
        kwta_select(u, z_cand, K_SP);

        // 3. Attractor cleanup (6 settling iterations via W_attr, pure attractor snap)
        for (int it = 0; it < 6; ++it) {
            std::vector<float> a_clean;
            matvec(W_attr, z_cand, a_clean);
            std::vector<float> u_clean(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                u_clean[i] = 0.05f * z_cand[i] + 1.50f * a_clean[i];
            }
            kwta_select(u_clean, z_cand, K_SP);
        }

        z_curr = z_cand;

        if (prev_norm > 0.35f) {
            float self_cos = cosine_sim(z_prev.data(), z_curr.data(), D_SP);
            out_transitioned = (self_cos < 0.85f);
            if (out_transitioned) {
                std::vector<float> a_self;
                matvec(W_attr, z_curr, a_self);
                float attr_cos = cosine_sim(z_curr.data(), a_self.data(), D_SP);
                float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
                float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
                float d_f = dot_vec(z_curr.data(), lat_drive.data(), D_SP);
                float d_b = dot_vec(z_curr.data(), bwd_drive.data(), D_SP);
                out_followed_link = (self_cos < 0.40f &&
                                     attr_cos >= 0.60f &&
                                     std::max(c_f, c_b) >= 0.40f &&
                                     std::max(d_f, d_b) >= 0.22f);
            }
        }

        // 4. Silent Plasticity: Structural Clique Formation + Valence Propagation
        if (plast_on) {
            if (prev_norm > 0.35f && out_transitioned && out_followed_link) {
                // Silent structural Hebbian clique formation via slow trace z_trace (BEFORE adding z_curr):
                // bridges never-co-presented A_i <-> A_j and B_i <-> B_j across shared roles,
                // strictly excluding z_prev (1-hop) and z_curr (self-loop)!
                std::vector<int> act_c, act_t;
                for (int i = 0; i < D_SP; ++i) {
                    if (z_curr[i] > 1e-5f) act_c.push_back(i);
                    if (z_trace[i] > 0.03f && z_prev[i] < 1e-5f && z_curr[i] < 1e-5f) act_t.push_back(i);
                }
                for (int i : act_c) {
                    float* r_lat = &W_lat[i * D_SP];
                    for (int j : act_t) {
                        r_lat[j] = clampf(r_lat[j] + 0.45f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                        W_back[j * D_SP + i] = clampf(W_back[j * D_SP + i] + 0.45f * z_curr[i] * z_trace[j], -1.0f, 1.0f);
                    }
                }

                for (int i = 0; i < D_SP; ++i) {
                    z_trace[i] = 0.72f * z_trace[i] + 0.28f * z_curr[i];
                }
                float v_prev = eval_z(z_prev);
                float v_curr = eval_z(z_curr);
                if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.05f) {
                    float err = 0.92f * v_prev - v_curr;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_curr[i] > 1e-5f) {
                            w_val[i] = clampf(w_val[i] + 0.65f * err * z_curr[i], -3.0f, 3.0f);
                        }
                    }
                } else if (std::fabs(v_curr) >= 0.20f && std::fabs(v_curr) > std::fabs(v_prev) + 0.05f) {
                    float err = 0.92f * v_curr - v_prev;
                    for (int i = 0; i < D_SP; ++i) {
                        if (z_prev[i] > 1e-5f) {
                            w_val[i] = clampf(w_val[i] + 0.65f * err * z_prev[i], -3.0f, 3.0f);
                        }
                    }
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

struct E59Metrics {
    uint64_t seed = 0;
    double analogical_transfer_acc = 0.0;
    double emergent_clique_modularity = 0.0;
    double latent_clique_ratio = 0.0;
    double mean_within_w_lat = 0.0;
    double mean_between_w_lat = 0.0;
    double specificity_u = 0.0;
    double abs_v_U = 0.0;
    double v_A1 = 0.0, v_A2 = 0.0, v_A3 = 0.0;
    double v_B1 = 0.0, v_B2 = 0.0, v_B3 = 0.0;
    double v_U  = 0.0;
    double structured_trans_rate = 0.0;
    bool all_finite = false;
};

static E59Metrics run_seed_arm(int arm, uint64_t seed) {
    // 19 orthogonal concepts:
    //   0..2: A1, A2, A3
    //   3..5: B1, B2, B3
    //   6:    U (unlinked control)
    //   7..8: R_A1, R_A2 (shared roles for A in normal arms; unique to A1 in NO_SHARED_ROLES_CONTROL)
    //   9..10: R_B1, R_B2 (shared roles for B in normal arms; unique to B1 in NO_SHARED_ROLES_CONTROL)
    //   11..14: R_A2_1, R_A2_2, R_A3_1, R_A3_2 (unique roles for A2, A3 in NO_SHARED_ROLES_CONTROL)
    //   15..18: R_B2_1, R_B2_2, R_B3_1, R_B3_2 (unique roles for B2, B3 in NO_SHARED_ROLES_CONTROL)
    auto M = make_ortho(19, D_IN, splitmix64(seed ^ 0xE59A11CEULL));
    const float* x_A1 = &M[0 * D_IN];
    const float* x_A2 = &M[1 * D_IN];
    const float* x_A3 = &M[2 * D_IN];
    const float* x_B1 = &M[3 * D_IN];
    const float* x_B2 = &M[4 * D_IN];
    const float* x_B3 = &M[5 * D_IN];
    const float* x_U  = &M[6 * D_IN];

    const float* x_RA1 = &M[7 * D_IN];
    const float* x_RA2 = &M[8 * D_IN];
    const float* x_RB1 = &M[9 * D_IN];
    const float* x_RB2 = &M[10 * D_IN];

    const float* x_RA2_1 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[11 * D_IN] : x_RA1;
    const float* x_RA2_2 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[12 * D_IN] : x_RA2;
    const float* x_RA3_1 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[13 * D_IN] : x_RA1;
    const float* x_RA3_2 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[14 * D_IN] : x_RA2;

    const float* x_RB2_1 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[15 * D_IN] : x_RB1;
    const float* x_RB2_2 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[16 * D_IN] : x_RB2;
    const float* x_RB3_1 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[17 * D_IN] : x_RB1;
    const float* x_RB3_2 = (arm == ARM_NO_SHARED_ROLES_CONTROL) ? &M[18 * D_IN] : x_RB2;

    SilentAnalogyCEF org(arm, seed);
    std::mt19937_64 w_rng(splitmix64(seed ^ 0x57A8EULL));
    std::normal_distribution<float> nd(0.0f, 0.12f / std::sqrt(static_cast<float>(D_IN)));

    auto add_noise = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    auto observe_pair = [&](const float* p, const float* q) {
        auto xp1 = add_noise(p);
        auto xq1 = add_noise(q);
        org.wake_observe_transition(xp1.data(), xq1.data());
        auto xp2 = add_noise(p);
        auto xq2 = add_noise(q);
        org.wake_observe_transition(xq2.data(), xp2.data());
    };

    // Waking Phase 1: Structural Role Exposure (ZERO category labels, ZERO co-presentation!)
    for (int cyc = 0; cyc < T_WAKE1_CYCLES; ++cyc) {
        observe_pair(x_A1, x_RA1);
        observe_pair(x_A2, x_RA2_1);
        observe_pair(x_A3, x_RA3_1);
        observe_pair(x_A1, x_RA2);
        observe_pair(x_A2, x_RA2_2);
        observe_pair(x_A3, x_RA3_2);

        observe_pair(x_B1, x_RB1);
        observe_pair(x_B2, x_RB2_1);
        observe_pair(x_B3, x_RB3_1);
        observe_pair(x_B1, x_RB2);
        observe_pair(x_B2, x_RB2_2);
        observe_pair(x_B3, x_RB3_2);

        auto xu = add_noise(x_U);
        org.wake_observe_single(xu.data(), 0.0f, false);
    }

    // Complete Sensory Silence Phase 1 (400 ticks of x_t = 0, ZERO replay buffer!)
    int trans_cnt = 0;
    if (arm != ARM_NO_SILENCE_K0) {
        org.enter_silence();
        for (int t = 0; t < T_SILENCE1; ++t) {
            bool trans = false, followed = false;
            org.step_silent_tick(trans, followed);
            if (t > 0 && trans && followed) trans_cnt++;
        }
    }

    // Encode clean prototypes for structural clique measurement (never used by algorithm!)
    std::vector<float> z_A1, z_A2, z_A3, z_B1, z_B2, z_B3, z_U;
    org.encode(x_A1, z_A1);
    org.encode(x_A2, z_A2);
    org.encode(x_A3, z_A3);
    org.encode(x_B1, z_B1);
    org.encode(x_B2, z_B2);
    org.encode(x_B3, z_B3);
    org.encode(x_U,  z_U);

    auto wlat_sym = [&](const std::vector<float>& za, const std::vector<float>& zb) -> double {
        std::vector<float> fa, fb;
        org.matvec(org.W_lat, za, fa);
        org.matvec(org.W_lat, zb, fb);
        return 0.5 * (dot_vec(zb.data(), fa.data(), D_SP) + dot_vec(za.data(), fb.data(), D_SP));
    };

    double sum_within = wlat_sym(z_A1, z_A2) + wlat_sym(z_A1, z_A3) + wlat_sym(z_A2, z_A3) +
                        wlat_sym(z_B1, z_B2) + wlat_sym(z_B1, z_B3) + wlat_sym(z_B2, z_B3);
    double mean_within = sum_within / 6.0;

    const std::vector<float>* grpA[3] = {&z_A1, &z_A2, &z_A3};
    const std::vector<float>* grpB[3] = {&z_B1, &z_B2, &z_B3};
    double sum_between = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            sum_between += wlat_sym(*grpA[i], *grpB[j]);
        }
    }
    double mean_between = sum_between / 9.0;

    // Waking Phase 2: 1-Entity Teaching (ONLY A1 -> +2.5, ONLY B1 -> -2.5)
    for (int s = 0; s < T_WAKE2_STEPS; ++s) {
        if (s % 2 == 0) {
            auto xa1 = add_noise(x_A1);
            org.wake_observe_single(xa1.data(), 2.5f, true);
        } else {
            auto xb1 = add_noise(x_B1);
            org.wake_observe_single(xb1.data(), -2.5f, true);
        }
    }

    // Brief Silence Phase 2 (100 ticks of x_t = 0)
    if (arm != ARM_NO_SILENCE_K0) {
        org.enter_silence();
        for (int t = 0; t < T_SILENCE2; ++t) {
            bool trans = false, followed = false;
            org.step_silent_tick(trans, followed);
            if (t > 0 && trans && followed) trans_cnt++;
        }
    }

    // Zero-Shot Analogical Transfer Test (plasticity FROZEN!)
    E59Metrics m;
    m.seed = seed;
    m.v_A1 = org.predict_valence(x_A1);
    m.v_A2 = org.predict_valence(x_A2);
    m.v_A3 = org.predict_valence(x_A3);
    m.v_B1 = org.predict_valence(x_B1);
    m.v_B2 = org.predict_valence(x_B2);
    m.v_B3 = org.predict_valence(x_B3);
    m.v_U  = org.predict_valence(x_U);

    auto score_pos = [](double v) -> double {
        if (v > 0.05) return 1.0;
        if (v < -0.05) return 0.0;
        return 0.5;
    };
    auto score_neg = [](double v) -> double {
        if (v < -0.05) return 1.0;
        if (v > 0.05) return 0.0;
        return 0.5;
    };

    m.analogical_transfer_acc = 0.25 * (score_pos(m.v_A2) + score_pos(m.v_A3) +
                                        score_neg(m.v_B2) + score_neg(m.v_B3));
    m.mean_within_w_lat = mean_within;
    m.mean_between_w_lat = mean_between;
    m.emergent_clique_modularity = (mean_within - mean_between) /
                                   (std::fabs(mean_within) + std::fabs(mean_between) + 1e-6);
    m.latent_clique_ratio = mean_within / std::max(1e-4, std::fabs(mean_between));
    m.abs_v_U = std::fabs(m.v_U);
    m.specificity_u = clampf(1.0f - static_cast<float>(m.abs_v_U / 2.5), 0.0f, 1.0f);
    m.structured_trans_rate = (arm == ARM_NO_SILENCE_K0)
                                  ? 0.0
                                  : static_cast<double>(trans_cnt) / static_cast<double>(T_SILENCE1 + T_SILENCE2 - 2);

    m.all_finite = org.is_finite() &&
                   std::isfinite(m.analogical_transfer_acc) &&
                   std::isfinite(m.emergent_clique_modularity) &&
                   std::isfinite(m.latent_clique_ratio) &&
                   std::isfinite(m.mean_within_w_lat) &&
                   std::isfinite(m.mean_between_w_lat) &&
                   std::isfinite(m.specificity_u) &&
                   std::isfinite(m.v_A1) && std::isfinite(m.v_A2) && std::isfinite(m.v_A3) &&
                   std::isfinite(m.v_B1) && std::isfinite(m.v_B2) && std::isfinite(m.v_B3) &&
                   std::isfinite(m.v_U);
    return m;
}

} // namespace so10e59

static void mean_sd(const std::vector<double>& v, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    mean = s / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = v.size() > 1 ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 215901;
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

    std::vector<std::vector<so10e59::E59Metrics>> results(so10e59::N_ARMS,
                                                         std::vector<so10e59::E59Metrics>(n_seeds));

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (int a = 0; a < so10e59::N_ARMS; ++a) {
        for (int s = 0; s < n_seeds; ++s) {
            results[a][s] = so10e59::run_seed_arm(a, seed_start + static_cast<uint64_t>(s));
        }
    }

    std::printf("SO-10 Wave 18 — Epoch 59: Silent Analogy & Latent Category Abstraction (n=%d, seeds=%llu..%llu)\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("%-27s | %-11s | %-11s | %-11s | %-10s | %-10s | %-10s | %-6s\n",
                "Arm", "ACC(sd)", "MOD(sd)", "RATIO", "W_IN", "W_BET", "SPEC_U", "FINITE");
    std::printf("----------------------------+-------------+-------------+-------------+------------+------------+------------+-------\n");

    for (int a = 0; a < so10e59::N_ARMS; ++a) {
        std::vector<double> acc, mod, rat, win, wbt, spu;
        bool all_fin = true;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& x = results[a][s];
            acc.push_back(x.analogical_transfer_acc);
            mod.push_back(x.emergent_clique_modularity);
            rat.push_back(x.latent_clique_ratio);
            win.push_back(x.mean_within_w_lat);
            wbt.push_back(x.mean_between_w_lat);
            spu.push_back(x.specificity_u);
            if (!x.all_finite) all_fin = false;
        }
        double ma, sa, mm, sm, mr, sr, mwi, swi, mwb, swb, msp, ssp;
        mean_sd(acc, ma, sa); mean_sd(mod, mm, sm); mean_sd(rat, mr, sr);
        mean_sd(win, mwi, swi); mean_sd(wbt, mwb, swb); mean_sd(spu, msp, ssp);
        std::printf("%-27s | %.3f(%.2f) | %+.3f(%.2f)| %7.1f     | %+6.4f    | %+6.4f    | %.3f      | %s\n",
                    so10e59::arm_name(a), ma, sa, mm, sm, mr, mwi, mwb, msp, all_fin ? "YES" : "NO");
    }

    std::printf("\nValence Breakdown (mean across seeds):\n");
    for (int a = 0; a < so10e59::N_ARMS; ++a) {
        std::vector<double> va1, va2, va3, vb1, vb2, vb3, vu, tr;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& x = results[a][s];
            va1.push_back(x.v_A1); va2.push_back(x.v_A2); va3.push_back(x.v_A3);
            vb1.push_back(x.v_B1); vb2.push_back(x.v_B2); vb3.push_back(x.v_B3);
            vu.push_back(x.v_U);   tr.push_back(x.structured_trans_rate);
        }
        double m1,s1,m2,s2,m3,s3,n1,t1,n2,t2,n3,t3,mu,su,mt,st;
        mean_sd(va1,m1,s1); mean_sd(va2,m2,s2); mean_sd(va3,m3,s3);
        mean_sd(vb1,n1,t1); mean_sd(vb2,n2,t2); mean_sd(vb3,n3,t3);
        mean_sd(vu,mu,su);  mean_sd(tr,mt,st);
        std::printf("  %-27s: A=[%+.2f,%+.2f,%+.2f] B=[%+.2f,%+.2f,%+.2f] U=%+.3f trans=%.3f\n",
                    so10e59::arm_name(a), m1, m2, m3, n1, n2, n3, mu, mt);
    }

    std::printf("\nPaired Differences vs SILENT_ANALOGY_CEF_FULL:\n");
    for (int a = 1; a < so10e59::N_ARMS; ++a) {
        std::vector<double> d_acc, d_mod, d_win, d_spu;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& full = results[so10e59::ARM_SILENT_ANALOGY_CEF_FULL][s];
            const auto& oth = results[a][s];
            d_acc.push_back(full.analogical_transfer_acc - oth.analogical_transfer_acc);
            d_mod.push_back(full.emergent_clique_modularity - oth.emergent_clique_modularity);
            d_win.push_back(full.mean_within_w_lat - oth.mean_within_w_lat);
            d_spu.push_back(full.specificity_u - oth.specificity_u);
        }
        double ma, sa, mm, sm, mw, sw, ms, ss;
        mean_sd(d_acc, ma, sa); mean_sd(d_mod, mm, sm);
        mean_sd(d_win, mw, sw); mean_sd(d_spu, ms, ss);
        std::printf("  vs %-27s: dACC=%+.3f(%.3f) dMOD=%+.3f(%.3f) dW_IN=%+.4f(%.4f) dSPEC_U=%+.3f\n",
                    so10e59::arm_name(a), ma, sa, mm, sm, mw, sw, ms);
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"so10_e59_silent_analogy_abstraction\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_seeds\": " << n_seeds << ",\n";
        js << "  \"arms\": [\n";
        for (int a = 0; a < so10e59::N_ARMS; ++a) {
            std::vector<double> acc, mod, rat, win, wbt, spu, tr;
            bool all_fin = true;
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[a][s];
                acc.push_back(x.analogical_transfer_acc);
                mod.push_back(x.emergent_clique_modularity);
                rat.push_back(x.latent_clique_ratio);
                win.push_back(x.mean_within_w_lat);
                wbt.push_back(x.mean_between_w_lat);
                spu.push_back(x.specificity_u);
                tr.push_back(x.structured_trans_rate);
                if (!x.all_finite) all_fin = false;
            }
            double ma, sa, mm, sm, mr, sr, mwi, swi, mwb, swb, msp, ssp, mt, st;
            mean_sd(acc, ma, sa); mean_sd(mod, mm, sm); mean_sd(rat, mr, sr);
            mean_sd(win, mwi, swi); mean_sd(wbt, mwb, swb); mean_sd(spu, msp, ssp);
            mean_sd(tr, mt, st);

            js << "    {\n";
            js << "      \"arm\": \"" << so10e59::arm_name(a) << "\",\n";
            js << "      \"analogical_transfer_acc_mean\": " << ma << ", \"analogical_transfer_acc_sd\": " << sa << ",\n";
            js << "      \"emergent_clique_modularity_mean\": " << mm << ", \"emergent_clique_modularity_sd\": " << sm << ",\n";
            js << "      \"latent_clique_ratio_mean\": " << mr << ", \"latent_clique_ratio_sd\": " << sr << ",\n";
            js << "      \"mean_within_w_lat_mean\": " << mwi << ", \"mean_within_w_lat_sd\": " << swi << ",\n";
            js << "      \"mean_between_w_lat_mean\": " << mwb << ", \"mean_between_w_lat_sd\": " << swb << ",\n";
            js << "      \"specificity_u_mean\": " << msp << ", \"specificity_u_sd\": " << ssp << ",\n";
            js << "      \"structured_trans_rate_mean\": " << mt << ", \"structured_trans_rate_sd\": " << st << ",\n";
            js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
            js << "      \"seeds\": [\n";
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[a][s];
                js << "        {\"seed\":" << x.seed
                   << ",\"analogical_transfer_acc\":" << x.analogical_transfer_acc
                   << ",\"emergent_clique_modularity\":" << x.emergent_clique_modularity
                   << ",\"latent_clique_ratio\":" << x.latent_clique_ratio
                   << ",\"mean_within_w_lat\":" << x.mean_within_w_lat
                   << ",\"mean_between_w_lat\":" << x.mean_between_w_lat
                   << ",\"specificity_u\":" << x.specificity_u
                   << ",\"abs_v_U\":" << x.abs_v_U
                   << ",\"v_A1\":" << x.v_A1 << ",\"v_A2\":" << x.v_A2 << ",\"v_A3\":" << x.v_A3
                   << ",\"v_B1\":" << x.v_B1 << ",\"v_B2\":" << x.v_B2 << ",\"v_B3\":" << x.v_B3
                   << ",\"v_U\":" << x.v_U
                   << ",\"structured_trans_rate\":" << x.structured_trans_rate
                   << ",\"all_finite\":" << (x.all_finite ? "true" : "false") << "}";
                js << (s + 1 < n_seeds ? ",\n" : "\n");
            }
            js << "      ]\n";
            js << "    }" << (a + 1 < so10e59::N_ARMS ? ",\n" : "\n");
        }
        js << "  ],\n";
        js << "  \"paired_diffs_vs_full\": [\n";
        for (int a = 1; a < so10e59::N_ARMS; ++a) {
            std::vector<double> d_acc, d_mod, d_win, d_spu;
            for (int s = 0; s < n_seeds; ++s) {
                const auto& full = results[so10e59::ARM_SILENT_ANALOGY_CEF_FULL][s];
                const auto& oth = results[a][s];
                d_acc.push_back(full.analogical_transfer_acc - oth.analogical_transfer_acc);
                d_mod.push_back(full.emergent_clique_modularity - oth.emergent_clique_modularity);
                d_win.push_back(full.mean_within_w_lat - oth.mean_within_w_lat);
                d_spu.push_back(full.specificity_u - oth.specificity_u);
            }
            double ma, sa, mm, sm, mw, sw, ms, ss;
            mean_sd(d_acc, ma, sa); mean_sd(d_mod, mm, sm);
            mean_sd(d_win, mw, sw); mean_sd(d_spu, ms, ss);
            js << "    {\"comparator\":\"" << so10e59::arm_name(a) << "\""
               << ",\"d_acc_mean\":" << ma << ",\"d_acc_sd\":" << sa
               << ",\"d_modularity_mean\":" << mm << ",\"d_modularity_sd\":" << sm
               << ",\"d_within_w_lat_mean\":" << mw << ",\"d_within_w_lat_sd\":" << sw
               << ",\"d_specificity_u_mean\":" << ms << ",\"d_specificity_u_sd\":" << ss << "}";
            js << (a + 1 < so10e59::N_ARMS ? ",\n" : "\n");
        }
        js << "  ]\n";
        js << "}\n";
        std::printf("\nWrote %s\n", out_path.c_str());
    }
    return 0;
}
