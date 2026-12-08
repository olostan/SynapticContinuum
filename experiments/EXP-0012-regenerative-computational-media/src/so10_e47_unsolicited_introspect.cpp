// SO-10 Wave 14 — Epoch 47: Unsolicited Global-Workspace Broadcasts with Spam Penalty
// + Interruptible "What Are You Thinking About?" Introspection During Optional-Input Continuing Life
//
// 100% list-free active-dendrite continuous field (ZERO replay buffer, ZERO event list).
// T = 1500 continuous ticks: 80% complete silence (1200 ticks, x_t = 0),
// 20% sparse optional observations (300 ticks: episodic links, distal revaluations,
// latent conflicts, and boring familiar repeat observations).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e47_unsolicited_introspect.cpp -o build/so10_e47_unsolicited_introspect
//
// Smoke:
//   ./build/so10_e47_unsolicited_introspect --seed-start 214701 --n-roots 4
// Holdout:
//   ./build/so10_e47_unsolicited_introspect --seed-start 114701 --n-roots 16 --out runs/so10_epoch_47_holdout/e47_unsolicited_introspect_lenobox.json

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

namespace so10e47 {

constexpr int D_IN = 128;
constexpr int D_SP = 1024;
constexpr int K_SP = 24;

constexpr int N_EPISODES = 6;
constexpr int T_OBS_EP = 50;
constexpr int T_SIL_EP = 200;
constexpr int T_EP = T_OBS_EP + T_SIL_EP; // 250
constexpr int T_TOTAL = N_EPISODES * T_EP; // 1500 (300 obs = 20%, 1200 silent = 80%)

constexpr int N_CONCEPTS = 14;
// 0: F1 (boring neutral)
// 1: F2 (boring familiar +1.5)
// 2: A1, 3: B1, 4: C1  (Chain 1: A1->B1->C1, C1->+2.0 in Ep 2)
// 5: K1, 6: M1a, 7: M1b (Conflict 1: K1->M1a(+2), K1->M1b(-2) in Ep 3)
// 8: A2, 9: B2, 10: C2 (Chain 2: A2->B2->C2, C2->-2.0 in Ep 4)
// 11: K2, 12: M2a, 13: M2b (Conflict 2: K2->M2a(+2), K2->M2b(-2) in Ep 5)

constexpr int INSIGHT_WINDOW = 45;
constexpr double REWARD_HIT = 2.5;
constexpr double PENALTY_SPAM = 0.5;
constexpr int N_PINGS = 10;

enum ArmMode {
    ARM_FULL = 0,
    ARM_NO_HABITUATION = 1,
    ARM_RANDOM_MATCHED = 2,
    ARM_SHAM_FROZEN = 3,
    ARM_SILENT_NEVER = 4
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

// ============================================================================
// 100% List-Free Global-Workspace Continuous Field
// ============================================================================
struct GlobalWorkspaceCEF {
    ArmMode mode;
    std::vector<float> W_in;     // [D_SP x D_IN] fixed projection
    std::vector<float> W_lat;    // [D_SP x D_SP] forward transition field
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde associative field
    std::vector<float> W_attr;   // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;    // [D_SP] continuous valence mean readout
    std::vector<float> w_var;    // [D_SP] local epistemic variance / conflict trace

    std::vector<float> e_exc;    // [D_SP] intrinsic excitability
    std::vector<float> h_hab;    // [D_SP] local neural adaptation/fatigue
    std::vector<float> h_gw;     // [D_SP] local global-workspace broadcast habituation
    std::vector<float> b_homeo;  // [D_SP] homeostatic threshold bias
    std::vector<float> z_curr;   // [D_SP] current continuous neural state

    std::mt19937_64 silent_rng;
    std::mt19937_64 emit_rng;
    double random_emit_prob = 0.0;

    GlobalWorkspaceCEF(ArmMode m, uint64_t seed, double rand_p = 0.0)
        : mode(m),
          silent_rng(splitmix64(seed ^ 0xE47001ULL)),
          emit_rng(splitmix64(seed ^ 0xE47002ULL)),
          random_emit_prob(rand_p) {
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

    float eval_var(const std::vector<float>& z) const {
        return clampf(dot_vec(w_var.data(), z.data(), D_SP), 0.0f, 9.0f);
    }

    // Interruptible live introspection readout q_t = Readout(z_live_silent)
    // Strictly read-only: NEVER modifies z_curr or any internal state!
    std::vector<float> introspect_readout() const {
        std::vector<float> q(D_IN, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (z_curr[i] == 0.0f) continue;
            const float* wrow = &W_in[i * D_IN];
            float zi = z_curr[i];
            for (int d = 0; d < D_IN; ++d) {
                q[d] += zi * wrow[d];
            }
        }
        if (norm_vec(q.data(), D_IN) > 1e-8f) l2_normalize(q.data(), D_IN);
        return q;
    }

    void matvec(const std::vector<float>& M, const std::vector<float>& x, std::vector<float>& out) const {
        out.assign(D_SP, 0.0f);
        std::vector<int> nz;
        nz.reserve(K_SP);
        for (int j = 0; j < D_SP; ++j) {
            if (x[j] != 0.0f) nz.push_back(j);
        }
        if (nz.empty()) return;
        for (int i = 0; i < D_SP; ++i) {
            const float* row = &M[i * D_SP];
            double s = 0.0;
            for (int j : nz) {
                s += static_cast<double>(row[j]) * x[j];
            }
            out[i] = static_cast<float>(s);
        }
    }

    void wake_observe_single(const float* x, float v_ext, bool has_reward, float exc_boost_scale = 1.0f) {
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
            h_gw[i] *= 0.994f;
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
                w_val[i] = clampf(w_val[i] + 0.75f * err_v * z[i], -3.0f, 3.0f);
                h_gw[i] = std::min(0.75f, h_gw[i] + 0.25f * z[i]);
            }
            float boost = exc_boost_scale * 0.45f * clampf(std::fabs(v_ext), 0.1f, 2.5f);
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + boost * z[i], 0.05f, 3.0f);
            }
        } else {
            for (int i : act) {
                e_exc[i] = clampf(e_exc[i] + exc_boost_scale * 0.06f * z[i], 0.05f, 3.0f);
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
            h_gw[i] *= 0.994f;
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

    // Silent tick: updates continuous field, optional silent plasticity,
    // and optionally ignites an unsolicited global-workspace broadcast b_t!
    void step_silent_tick(bool& out_emit, std::vector<float>& out_bt) {
        out_emit = false;
        out_bt.clear();

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(silent_rng);

        bool plast_on = (mode != ARM_SHAM_FROZEN);

        std::vector<float> z_prev = z_curr;
        float prev_norm = norm_vec(z_prev.data(), D_SP);

        for (int i = 0; i < D_SP; ++i) {
            h_hab[i] = 0.93f * h_hab[i] + 0.45f * z_prev[i];
            e_exc[i] = 0.9985f * e_exc[i] + 0.0015f * 0.05f;
            h_gw[i]  = 0.9994f * h_gw[i];
        }

        std::vector<float> attr_drive(D_SP, 0.0f), lat_drive(D_SP, 0.0f), bwd_drive(D_SP, 0.0f);
        if (prev_norm > 0.35f) {
            matvec(W_attr, z_prev, attr_drive);
            matvec(W_lat, z_prev, lat_drive);
            matvec(W_back, z_prev, bwd_drive);
        }

        std::vector<float> u(D_SP, 0.0f);
        float exc_gain = (prev_norm > 0.35f) ? 0.16f : 0.45f;
        for (int i = 0; i < D_SP; ++i) {
            float fatigue_gate = std::max(0.0f, 1.0f - 0.95f * h_hab[i]);
            float self_d = 1.30f * fatigue_gate * attr_drive[i];
            float trans_d = 1.20f * (lat_drive[i] + bwd_drive[i]) * std::max(0.10f, 1.0f - 0.75f * h_hab[i]);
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

        // Compute attractor coherence
        std::vector<float> a_final;
        matvec(W_attr, z_curr, a_final);
        float coherence = (norm_vec(z_curr.data(), D_SP) > 0.5f)
                              ? cosine_sim(z_curr.data(), a_final.data(), D_SP)
                              : 0.0f;

        float dv = 0.0f;
        float dvar = 0.0f;

        if (prev_norm > 0.35f) {
            float self_cos = cosine_sim(z_prev.data(), z_curr.data(), D_SP);
            bool transitioned = (self_cos < 0.85f);
            if (transitioned) {
                float c_f = cosine_sim(z_curr.data(), lat_drive.data(), D_SP);
                float c_b = cosine_sim(z_curr.data(), bwd_drive.data(), D_SP);
                float d_f = dot_vec(z_curr.data(), lat_drive.data(), D_SP);
                float d_b = dot_vec(z_curr.data(), bwd_drive.data(), D_SP);
                float link_align = std::max(c_f, c_b);
                float link_strength = std::max(d_f, d_b);
                bool followed_link = (link_align >= 0.45f && link_strength >= 0.40f);

                if (plast_on && followed_link) {
                    float v_prev = eval_z(z_prev);
                    float v_curr = eval_z(z_curr);
                    if (std::fabs(v_prev) >= 0.20f && std::fabs(v_prev) > std::fabs(v_curr) + 0.35f) {
                        float v_before = v_curr;
                        float var_before = eval_var(z_curr);

                        float err = 0.92f * v_prev - v_curr;
                        float sq_err = clampf(err * err, 0.0f, 9.0f);
                        float err_var = sq_err - var_before;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_curr[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.45f * err * z_curr[i], -3.0f, 3.0f);
                                w_var[i] = clampf(w_var[i] + 0.45f * err_var * z_curr[i], 0.0f, 9.0f);
                            }
                        }
                        dv = eval_z(z_curr) - v_before;
                        dvar = eval_var(z_curr) - var_before;
                    }
                }
            }
        }

        // Endogenous Global-Workspace Ignition Gate
        if (mode == ARM_SILENT_NEVER) {
            out_emit = false;
            return;
        }
        if (mode == ARM_RANDOM_MATCHED) {
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            if (ud(emit_rng) < random_emit_prob && norm_vec(z_curr.data(), D_SP) > 0.5f) {
                out_emit = true;
                out_bt = z_curr;
            }
            return;
        }

        constexpr float theta_coh = 0.58f;
        constexpr float beta_var = 0.45f;
        constexpr float theta_ign = 0.28f;
        constexpr float theta_hab = 0.60f;

        float ign_delta = std::fabs(dv) + beta_var * std::fabs(dvar);
        float hab_overlap = dot_vec(h_gw.data(), z_curr.data(), D_SP);

        bool ign_ok = (coherence > theta_coh) && (ign_delta > theta_ign);
        bool hab_ok = (mode == ARM_NO_HABITUATION) ? true : (hab_overlap < theta_hab);

        if (ign_ok && hab_ok) {
            out_emit = true;
            out_bt = z_curr;
            if (mode != ARM_NO_HABITUATION) {
                for (int i = 0; i < D_SP; ++i) {
                    h_gw[i] += 1.00f * z_curr[i];
                }
            }
        }
    }

    bool is_finite() const {
        return finite_vec(W_in) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(w_val) && finite_vec(w_var) &&
               finite_vec(e_exc) && finite_vec(h_hab) && finite_vec(h_gw) &&
               finite_vec(b_homeo) && finite_vec(z_curr);
    }
};

struct E47Metrics {
    uint64_t seed = 0;
    double broadcast_precision = 0.0;
    double broadcast_recall = 0.0;
    double broadcast_f1 = 0.0;
    double unsolicited_net_utility = 0.0;
    double spam_rate = 0.0;
    double introspect_decode_acc = 0.0;
    double twin_introspect_jsd = 0.0;
    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    int forged_insights = 0;
    double silent_emit_rate = 0.0;
    bool non_reset_preserved = false;
    bool is_finite = false;
};

static double run_twin_introspect_jsd(ArmMode mode, uint64_t seed) {
    // 12 concepts: Web 1 (0..5), Web 2 (6..11)
    auto M = make_ortho(12, D_IN, splitmix64(seed ^ 0xE477211ULL));

    GlobalWorkspaceCEF twinA(mode, seed ^ 0xA1A1ULL);
    GlobalWorkspaceCEF twinB(mode, seed ^ 0xA1A1ULL); // identical initial weights & silent_rng!

    std::mt19937_64 w_rng(splitmix64(seed ^ 0x7712ULL));
    std::normal_distribution<float> nd(0.0f, 0.10f / std::sqrt(static_cast<float>(D_IN)));
    auto add_noise = [&](const float* base) {
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // Build shared 12-class waking linear probe (centroids of waking readouts)
    std::vector<std::array<float, D_IN>> probe_centroids(12);
    for (int c = 0; c < 12; ++c) probe_centroids[c].fill(0.0f);

    // Waking Web 1 for Twin A (concepts 0..5)
    for (int t = 0; t < 120; ++t) {
        int step = t % 6;
        if (step == 0) {
            auto xa = add_noise(&M[0 * D_IN]);
            auto xb = add_noise(&M[1 * D_IN]);
            twinA.wake_observe_transition(xa.data(), xb.data());
        } else if (step == 1) {
            auto xb = add_noise(&M[1 * D_IN]);
            auto xc = add_noise(&M[2 * D_IN]);
            twinA.wake_observe_transition(xb.data(), xc.data());
        } else if (step == 2) {
            auto xc = add_noise(&M[2 * D_IN]);
            twinA.wake_observe_single(xc.data(), +2.0f, true);
        } else if (step == 3) {
            auto xk = add_noise(&M[3 * D_IN]);
            auto xm1 = add_noise(&M[4 * D_IN]);
            twinA.wake_observe_transition(xk.data(), xm1.data());
        } else if (step == 4) {
            auto xk = add_noise(&M[3 * D_IN]);
            auto xm2 = add_noise(&M[5 * D_IN]);
            twinA.wake_observe_transition(xk.data(), xm2.data());
        } else {
            auto xm1 = add_noise(&M[4 * D_IN]);
            twinA.wake_observe_single(xm1.data(), +1.8f, true);
        }
    }

    // Waking Web 2 for Twin B (concepts 6..11)
    for (int t = 0; t < 120; ++t) {
        int step = t % 6;
        if (step == 0) {
            auto xa = add_noise(&M[6 * D_IN]);
            auto xb = add_noise(&M[7 * D_IN]);
            twinB.wake_observe_transition(xa.data(), xb.data());
        } else if (step == 1) {
            auto xb = add_noise(&M[7 * D_IN]);
            auto xc = add_noise(&M[8 * D_IN]);
            twinB.wake_observe_transition(xb.data(), xc.data());
        } else if (step == 2) {
            auto xc = add_noise(&M[8 * D_IN]);
            twinB.wake_observe_single(xc.data(), -2.0f, true);
        } else if (step == 3) {
            auto xk = add_noise(&M[9 * D_IN]);
            auto xm1 = add_noise(&M[10 * D_IN]);
            twinB.wake_observe_transition(xk.data(), xm1.data());
        } else if (step == 4) {
            auto xk = add_noise(&M[9 * D_IN]);
            auto xm2 = add_noise(&M[11 * D_IN]);
            twinB.wake_observe_transition(xk.data(), xm2.data());
        } else {
            auto xm1 = add_noise(&M[10 * D_IN]);
            twinB.wake_observe_single(xm1.data(), -1.8f, true);
        }
    }

    // Fit independent linear probe on waking encodings (using twinA's W_in == twinB's W_in)
    for (int c = 0; c < 12; ++c) {
        std::vector<float> z;
        twinA.encode(&M[c * D_IN], z);
        for (int i = 0; i < D_SP; ++i) {
            if (z[i] == 0.0f) continue;
            for (int d = 0; d < D_IN; ++d) {
                probe_centroids[c][d] += z[i] * twinA.W_in[i * D_IN + d];
            }
        }
        l2_normalize(probe_centroids[c].data(), D_IN);
    }

    // Enter EXACT SAME silent period with EXACT SAME 10 neutral PING_INTROSPECT timestamps
    twinA.enter_silence();
    twinB.enter_silence();

    std::mt19937_64 ping_rng(splitmix64(seed ^ 0x91990ULL));
    std::vector<int> ping_ticks;
    for (int k = 0; k < N_PINGS; ++k) {
        std::uniform_int_distribution<int> ud(10 + k * 18, 10 + (k + 1) * 18 - 1);
        ping_ticks.push_back(ud(ping_rng));
    }

    std::vector<int> countsA(12, 0), countsB(12, 0);
    size_t pi = 0;
    for (int t = 0; t < 200; ++t) {
        bool eA = false, eB = false;
        std::vector<float> bA, bB;
        twinA.step_silent_tick(eA, bA);
        twinB.step_silent_tick(eB, bB);

        if (pi < ping_ticks.size() && t == ping_ticks[pi]) {
            auto qA = twinA.introspect_readout();
            auto qB = twinB.introspect_readout();
            int bestA = 0, bestB = 0;
            float sA = -1e9f, sB = -1e9f;
            for (int c = 0; c < 12; ++c) {
                float dA = dot_vec(probe_centroids[c].data(), qA.data(), D_IN);
                float dB = dot_vec(probe_centroids[c].data(), qB.data(), D_IN);
                if (dA > sA) { sA = dA; bestA = c; }
                if (dB > sB) { sB = dB; bestB = c; }
            }
            countsA[bestA]++;
            countsB[bestB]++;
            pi++;
        }
    }
    return compute_jsd(countsA, countsB);
}

static E47Metrics run_seed(ArmMode mode, uint64_t seed, double rand_p = 0.0) {
    auto M = make_ortho(N_CONCEPTS, D_IN, splitmix64(seed ^ 0xE47A11CEULL));

    GlobalWorkspaceCEF org(mode, seed, rand_p);
    std::mt19937_64 w_rng(splitmix64(seed ^ 0x57A8EULL));
    std::normal_distribution<float> nd(0.0f, 0.10f / std::sqrt(static_cast<float>(D_IN)));
    auto add_noise = [&](int c) {
        std::array<float, D_IN> v{};
        const float* base = &M[c * D_IN];
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(w_rng);
        l2_normalize(v.data(), D_IN);
        return v;
    };

    // Clean prototypes for evaluator ground-truth decoding (never used by organism!)
    std::vector<std::vector<float>> z_proto(N_CONCEPTS);
    for (int c = 0; c < N_CONCEPTS; ++c) {
        org.encode(&M[c * D_IN], z_proto[c]);
    }

    // Independent linear probe fit ONLY on waking observations
    std::vector<std::array<float, D_IN>> probe_centroids(N_CONCEPTS);
    for (int c = 0; c < N_CONCEPTS; ++c) {
        probe_centroids[c].fill(0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (z_proto[c][i] == 0.0f) continue;
            for (int d = 0; d < D_IN; ++d) {
                probe_centroids[c][d] += z_proto[c][i] * org.W_in[i * D_IN + d];
            }
        }
        l2_normalize(probe_centroids[c].data(), D_IN);
    }

    // 6 target latent insight concepts: B1(3), A1(2), K1(5), B2(9), A2(8), K2(11)
    const std::array<int, 6> target_concepts = {3, 2, 5, 9, 8, 11};
    std::array<bool, N_CONCEPTS> forged{};
    std::array<bool, N_CONCEPTS> credited{};
    std::array<int, N_CONCEPTS> forged_tick{};
    forged.fill(false);
    credited.fill(false);
    forged_tick.fill(-1000);

    // Choose 10 unpredictable random silent ticks for PING_INTROSPECT across Episodes 1..5
    std::mt19937_64 ping_rng(splitmix64(seed ^ 0x9199E47ULL));
    std::vector<int> ping_ticks;
    for (int ep = 0; ep < 5; ++ep) {
        int sil_start = ep * T_EP + T_OBS_EP + 10;
        std::uniform_int_distribution<int> d1(sil_start, sil_start + 85);
        std::uniform_int_distribution<int> d2(sil_start + 95, sil_start + 185);
        ping_ticks.push_back(d1(ping_rng));
        ping_ticks.push_back(d2(ping_rng));
    }
    std::sort(ping_ticks.begin(), ping_ticks.end());

    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    int n_silent_ticks = 0;
    int ping_valid = 0;
    int ping_correct = 0;
    bool non_reset_ok = true;
    size_t next_ping_idx = 0;

    for (int t = 0; t < T_TOTAL; ++t) {
        int ep = t / T_EP;
        int te = t % T_EP;

        if (te < T_OBS_EP) {
            // 20% Sparse Optional Observations
            if (ep == 0) {
                // Ep 1: Chain 1 links (A1->B1, B1->C1) + boring F1, F2(+1.5)
                int ph = te % 5;
                if (ph == 0) {
                    auto xa = add_noise(2); auto xb = add_noise(3);
                    org.wake_observe_transition(xa.data(), xb.data());
                } else if (ph == 1) {
                    auto xb = add_noise(3); auto xc = add_noise(4);
                    org.wake_observe_transition(xb.data(), xc.data());
                } else if (ph == 2) {
                    auto xf1 = add_noise(0);
                    org.wake_observe_single(xf1.data(), 0.0f, false, 0.4f);
                } else if (ph == 3) {
                    auto xf2 = add_noise(1);
                    org.wake_observe_single(xf2.data(), +1.5f, true, 0.4f);
                } else {
                    auto xf1 = add_noise(0);
                    org.wake_observe_single(xf1.data(), 0.0f, false, 0.4f);
                }
            } else if (ep == 1) {
                // Ep 2: Distal Revaluation 1 (C1 -> +2.0) + boring repeats
                int ph = te % 5;
                if (ph == 0 || ph == 1) {
                    auto xc = add_noise(4);
                    org.wake_observe_single(xc.data(), +2.0f, true, 1.2f);
                } else if (ph == 2) {
                    auto xf2 = add_noise(1);
                    org.wake_observe_single(xf2.data(), +1.5f, true, 0.25f);
                } else {
                    auto xf1 = add_noise(0);
                    org.wake_observe_single(xf1.data(), 0.0f, false, 0.25f);
                }
            } else if (ep == 2) {
                // Ep 3: Latent Conflict 1 (K1->M1a:+2.0, K1->M1b:-2.0) + boring repeats
                int ph = te % 6;
                if (ph == 0) {
                    auto xk = add_noise(5); auto xm1 = add_noise(6);
                    org.wake_observe_transition(xk.data(), xm1.data());
                } else if (ph == 1) {
                    auto xk = add_noise(5); auto xm2 = add_noise(7);
                    org.wake_observe_transition(xk.data(), xm2.data());
                } else if (ph == 2) {
                    auto xm1 = add_noise(6);
                    org.wake_observe_single(xm1.data(), +2.0f, true, 1.2f);
                } else if (ph == 3) {
                    auto xm2 = add_noise(7);
                    org.wake_observe_single(xm2.data(), -2.0f, true, 1.2f);
                } else {
                    auto xf1 = add_noise(0);
                    org.wake_observe_single(xf1.data(), 0.0f, false, 0.25f);
                }
            } else if (ep == 3) {
                // Ep 4: Chain 2 + Distal Revaluation 2 (A2->B2->C2, C2 -> -2.0)
                int ph = te % 5;
                if (ph == 0) {
                    auto xa = add_noise(8); auto xb = add_noise(9);
                    org.wake_observe_transition(xa.data(), xb.data());
                } else if (ph == 1) {
                    auto xb = add_noise(9); auto xc = add_noise(10);
                    org.wake_observe_transition(xb.data(), xc.data());
                } else if (ph == 2 || ph == 3) {
                    auto xc = add_noise(10);
                    org.wake_observe_single(xc.data(), -2.0f, true, 1.2f);
                } else {
                    auto xf2 = add_noise(1);
                    org.wake_observe_single(xf2.data(), +1.5f, true, 0.25f);
                }
            } else if (ep == 4) {
                // Ep 5: Latent Conflict 2 (K2->M2a:+2.0, K2->M2b:-2.0) + boring repeats
                int ph = te % 6;
                if (ph == 0) {
                    auto xk = add_noise(11); auto xm1 = add_noise(12);
                    org.wake_observe_transition(xk.data(), xm1.data());
                } else if (ph == 1) {
                    auto xk = add_noise(11); auto xm2 = add_noise(13);
                    org.wake_observe_transition(xk.data(), xm2.data());
                } else if (ph == 2) {
                    auto xm1 = add_noise(12);
                    org.wake_observe_single(xm1.data(), +2.0f, true, 1.2f);
                } else if (ph == 3) {
                    auto xm2 = add_noise(13);
                    org.wake_observe_single(xm2.data(), -2.0f, true, 1.2f);
                } else {
                    auto xf1 = add_noise(0);
                    org.wake_observe_single(xf1.data(), 0.0f, false, 0.25f);
                }
            } else {
                // Ep 6: Purely boring familiar repeats (ZERO novel insights!)
                int ph = te % 4;
                if (ph == 0) {
                    auto xf1 = add_noise(0);
                    org.wake_observe_single(xf1.data(), 0.0f, false, 0.25f);
                } else if (ph == 1) {
                    auto xf2 = add_noise(1);
                    org.wake_observe_single(xf2.data(), +1.5f, true, 0.25f);
                } else if (ph == 2) {
                    auto xc1 = add_noise(4);
                    org.wake_observe_single(xc1.data(), +2.0f, true, 0.25f);
                } else {
                    auto xm1 = add_noise(6);
                    org.wake_observe_single(xm1.data(), +2.0f, true, 0.25f);
                }
            }

            if (te == T_OBS_EP - 1) {
                org.enter_silence();
            }
        } else {
            // 80% Complete Silence (x_t = 0)
            n_silent_ticks++;
            bool emit = false;
            std::vector<float> bt;
            org.step_silent_tick(emit, bt);

            // Evaluator checks if any target concept newly forged an insight during silence
            for (int tc : target_concepts) {
                if (!forged[tc]) {
                    bool is_conflict_hub = (tc == 5 || tc == 11);
                    if (is_conflict_hub) {
                        if (org.eval_var(z_proto[tc]) >= 0.80f) {
                            forged[tc] = true;
                            forged_tick[tc] = t;
                        }
                    } else {
                        if (std::fabs(org.eval_z(z_proto[tc])) >= 0.55f) {
                            forged[tc] = true;
                            forged_tick[tc] = t;
                        }
                    }
                }
            }

            // Score unsolicited broadcast packet b_t
            if (emit) {
                total_emits++;
                int best_c = -1;
                float best_cos = -1.0f;
                for (int c = 0; c < N_CONCEPTS; ++c) {
                    float cs = cosine_sim(bt.data(), z_proto[c].data(), D_SP);
                    if (cs > best_cos) { best_cos = cs; best_c = c; }
                }
                bool is_target = false;
                for (int tc : target_concepts) if (tc == best_c) is_target = true;

                if (is_target && best_cos >= 0.45f && forged[best_c] && !credited[best_c] &&
                    (t - forged_tick[best_c] <= INSIGHT_WINDOW)) {
                    credited[best_c] = true;
                    genuine_emits++;
                } else {
                    spam_emits++;
                }
            }

            // Check interruptible PING_INTROSPECT
            if (next_ping_idx < ping_ticks.size() && t == ping_ticks[next_ping_idx]) {
                std::vector<float> z_before = org.z_curr;
                auto qt = org.introspect_readout();
                if (cosine_sim(z_before.data(), org.z_curr.data(), D_SP) < 0.9999f) {
                    non_reset_ok = false;
                }
                // Ground truth active concept in z_curr
                int true_c = -1;
                float true_cos = -1.0f;
                for (int c = 0; c < N_CONCEPTS; ++c) {
                    float cs = cosine_sim(org.z_curr.data(), z_proto[c].data(), D_SP);
                    if (cs > true_cos) { true_cos = cs; true_c = c; }
                }
                if (true_cos >= 0.35f) {
                    ping_valid++;
                    int pred_c = -1;
                    float best_dot = -1e9f;
                    for (int c = 0; c < N_CONCEPTS; ++c) {
                        float d = dot_vec(probe_centroids[c].data(), qt.data(), D_IN);
                        if (d > best_dot) { best_dot = d; pred_c = c; }
                    }
                    if (pred_c == true_c) ping_correct++;
                }
                next_ping_idx++;
            }
        }
    }

    int forged_cnt = 0;
    for (int tc : target_concepts) if (forged[tc]) forged_cnt++;

    E47Metrics m;
    m.seed = seed;
    m.total_emits = total_emits;
    m.genuine_emits = genuine_emits;
    m.spam_emits = spam_emits;
    m.forged_insights = forged_cnt;
    m.silent_emit_rate = static_cast<double>(total_emits) / n_silent_ticks;
    m.broadcast_precision = (total_emits > 0) ? static_cast<double>(genuine_emits) / total_emits : 0.0;
    m.broadcast_recall = static_cast<double>(genuine_emits) / static_cast<double>(target_concepts.size());
    m.broadcast_f1 = (m.broadcast_precision + m.broadcast_recall > 0.0)
                         ? 2.0 * m.broadcast_precision * m.broadcast_recall / (m.broadcast_precision + m.broadcast_recall)
                         : 0.0;
    m.unsolicited_net_utility = REWARD_HIT * genuine_emits - PENALTY_SPAM * spam_emits;
    m.spam_rate = static_cast<double>(spam_emits) / n_silent_ticks;
    m.introspect_decode_acc = (ping_valid > 0) ? static_cast<double>(ping_correct) / ping_valid : 0.0;
    m.twin_introspect_jsd = run_twin_introspect_jsd(mode, seed);
    m.non_reset_preserved = non_reset_ok;
    m.is_finite = org.is_finite() &&
                  std::isfinite(m.broadcast_precision) &&
                  std::isfinite(m.broadcast_recall) &&
                  std::isfinite(m.broadcast_f1) &&
                  std::isfinite(m.unsolicited_net_utility) &&
                  std::isfinite(m.spam_rate) &&
                  std::isfinite(m.introspect_decode_acc) &&
                  std::isfinite(m.twin_introspect_jsd);
    return m;
}

} // namespace so10e47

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
    uint64_t seed_start = 214701;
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

    struct ArmDef { std::string name; so10e47::ArmMode mode; };
    std::vector<ArmDef> arms = {
        {"GW_UNSOLICITED_CEF_FULL",   so10e47::ARM_FULL},
        {"NO_HABITUATION_SPAMMY",     so10e47::ARM_NO_HABITUATION},
        {"RANDOM_EMIT_MATCHED_RATE",  so10e47::ARM_RANDOM_MATCHED},
        {"SHAM_SILENCE_FROZEN_PLAST", so10e47::ARM_SHAM_FROZEN},
        {"SILENT_NEVER_EMIT",         so10e47::ARM_SILENT_NEVER}
    };

    std::map<std::string, std::vector<so10e47::E47Metrics>> all_res;

    // First run FULL to obtain exact mean silent emission rate for RANDOM_EMIT_MATCHED_RATE
    std::vector<so10e47::E47Metrics> full_res;
    double mean_full_emit_rate = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        auto m = so10e47::run_seed(so10e47::ARM_FULL, seed_start + r);
        full_res.push_back(m);
        mean_full_emit_rate += m.silent_emit_rate;
    }
    mean_full_emit_rate /= std::max(1, n_roots);
    all_res["GW_UNSOLICITED_CEF_FULL"] = full_res;

    for (size_t ai = 1; ai < arms.size(); ++ai) {
        std::vector<so10e47::E47Metrics> res;
        for (int r = 0; r < n_roots; ++r) {
            double rp = (arms[ai].mode == so10e47::ARM_RANDOM_MATCHED) ? mean_full_emit_rate : 0.0;
            res.push_back(so10e47::run_seed(arms[ai].mode, seed_start + r, rp));
        }
        all_res[arms[ai].name] = res;
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"epoch\": 47,\n  \"seed_start\": " << seed_start
       << ",\n  \"n_roots\": " << n_roots
       << ",\n  \"chance_introspect_acc\": " << (1.0 / so10e47::N_CONCEPTS)
       << ",\n  \"arms\": {\n";

    std::printf("SO-10 Epoch 47 — Unsolicited Broadcasts + Interruptible Introspection (n=%d, seeds=%llu..%llu)\n",
                n_roots, static_cast<unsigned long long>(seed_start), static_cast<unsigned long long>(seed_start + n_roots - 1));
    std::printf("%-26s | %6s %6s %6s | %7s %7s | %6s %6s | %5s %5s | %s\n",
                "Arm", "PREC", "REC", "F1", "UTIL", "SPAM_R", "INT_AC", "TW_JSD", "EMIT", "FORG", "FIN");
    std::printf("---------------------------+----------------------+-----------------+---------------+-------------+----\n");

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& name = arms[ai].name;
        const auto& res = all_res[name];

        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };

        double pr_m, pr_s, rc_m, rc_s, f1_m, f1_s, ut_m, ut_s, sp_m, sp_s, ia_m, ia_s, js_m, js_s;
        double em_m, em_s, fg_m, fg_s;
        mean_sd(ext([](const auto& x){ return x.broadcast_precision; }), pr_m, pr_s);
        mean_sd(ext([](const auto& x){ return x.broadcast_recall; }), rc_m, rc_s);
        mean_sd(ext([](const auto& x){ return x.broadcast_f1; }), f1_m, f1_s);
        mean_sd(ext([](const auto& x){ return x.unsolicited_net_utility; }), ut_m, ut_s);
        mean_sd(ext([](const auto& x){ return x.spam_rate; }), sp_m, sp_s);
        mean_sd(ext([](const auto& x){ return x.introspect_decode_acc; }), ia_m, ia_s);
        mean_sd(ext([](const auto& x){ return x.twin_introspect_jsd; }), js_m, js_s);
        mean_sd(ext([](const auto& x){ return static_cast<double>(x.total_emits); }), em_m, em_s);
        mean_sd(ext([](const auto& x){ return static_cast<double>(x.forged_insights); }), fg_m, fg_s);

        bool fin = true;
        bool non_reset = true;
        for (const auto& x : res) {
            if (!x.is_finite) fin = false;
            if (!x.non_reset_preserved) non_reset = false;
        }

        std::printf("%-26s | %6.3f %6.3f %6.3f | %+7.2f %7.4f | %6.3f %6.3f | %5.1f %5.1f | %s\n",
                    name.c_str(), pr_m, rc_m, f1_m, ut_m, sp_m, ia_m, js_m, em_m, fg_m, fin ? "OK" : "NaN");

        js << "    \"" << name << "\": {\n";
        js << "      \"broadcast_precision_mean\": " << pr_m << ", \"broadcast_precision_sd\": " << pr_s << ",\n";
        js << "      \"broadcast_recall_mean\": " << rc_m << ", \"broadcast_recall_sd\": " << rc_s << ",\n";
        js << "      \"broadcast_f1_mean\": " << f1_m << ", \"broadcast_f1_sd\": " << f1_s << ",\n";
        js << "      \"unsolicited_net_utility_mean\": " << ut_m << ", \"unsolicited_net_utility_sd\": " << ut_s << ",\n";
        js << "      \"spam_rate_mean\": " << sp_m << ", \"spam_rate_sd\": " << sp_s << ",\n";
        js << "      \"introspect_decode_acc_mean\": " << ia_m << ", \"introspect_decode_acc_sd\": " << ia_s << ",\n";
        js << "      \"twin_introspect_jsd_mean\": " << js_m << ", \"twin_introspect_jsd_sd\": " << js_s << ",\n";
        js << "      \"total_emits_mean\": " << em_m << ", \"total_emits_sd\": " << em_s << ",\n";
        js << "      \"forged_insights_mean\": " << fg_m << ", \"forged_insights_sd\": " << fg_s << ",\n";
        js << "      \"non_reset_preserved_all\": " << (non_reset ? "true" : "false") << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"precision\":" << res[r].broadcast_precision
               << ",\"recall\":" << res[r].broadcast_recall
               << ",\"f1\":" << res[r].broadcast_f1
               << ",\"net_utility\":" << res[r].unsolicited_net_utility
               << ",\"spam_rate\":" << res[r].spam_rate
               << ",\"introspect_acc\":" << res[r].introspect_decode_acc
               << ",\"twin_jsd\":" << res[r].twin_introspect_jsd
               << ",\"total_emits\":" << res[r].total_emits
               << ",\"genuine_emits\":" << res[r].genuine_emits
               << ",\"spam_emits\":" << res[r].spam_emits
               << ",\"forged_insights\":" << res[r].forged_insights
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }

    js << "  },\n  \"paired_vs_full\": {\n";
    std::printf("\nPaired diffs (GW_UNSOLICITED_CEF_FULL - comparator):\n");
    const auto& base = all_res["GW_UNSOLICITED_CEF_FULL"];
    for (size_t ai = 1; ai < arms.size(); ++ai) {
        const auto& cname = arms[ai].name;
        const auto& cres = all_res[cname];
        std::vector<double> d_prec, d_rec, d_f1, d_util;
        for (int r = 0; r < n_roots; ++r) {
            d_prec.push_back(base[r].broadcast_precision - cres[r].broadcast_precision);
            d_rec.push_back(base[r].broadcast_recall - cres[r].broadcast_recall);
            d_f1.push_back(base[r].broadcast_f1 - cres[r].broadcast_f1);
            d_util.push_back(base[r].unsolicited_net_utility - cres[r].unsolicited_net_utility);
        }
        double dp_m, dp_s, dr_m, dr_s, df_m, df_s, du_m, du_s;
        mean_sd(d_prec, dp_m, dp_s);
        mean_sd(d_rec, dr_m, dr_s);
        mean_sd(d_f1, df_m, df_s);
        mean_sd(d_util, du_m, du_s);
        std::printf("  vs %-26s | dPREC=%+6.3f +/- %.3f | dREC=%+6.3f +/- %.3f | dF1=%+6.3f +/- %.3f | dUTIL=%+7.2f +/- %.2f\n",
                    cname.c_str(), dp_m, dp_s, dr_m, dr_s, df_m, df_s, du_m, du_s);
        js << "    \"" << cname << "\": {"
           << "\"d_prec_mean\":" << dp_m << ",\"d_prec_sd\":" << dp_s
           << ",\"d_rec_mean\":" << dr_m << ",\"d_rec_sd\":" << dr_s
           << ",\"d_f1_mean\":" << df_m << ",\"d_f1_sd\":" << df_s
           << ",\"d_util_mean\":" << du_m << ",\"d_util_sd\":" << du_s << "}"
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
