// EXP-0012 SO-10 Epoch 29: Empirical Capacity Scaling Law & Phase Diagram of
// List-Free Multi-Segment Active-Dendrite CEF Across D, M, Sparsity & Context Load (N_ctx=2..16)
//
// Build (on Gamian with OpenMP):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e29_cef_capacity_scaling.cpp -o build/so10_e29_cef_capacity_scaling
//
// Smoke (2 seeds):
//   ./build/so10_e29_cef_capacity_scaling --seed-start 212901 --n-roots 2
//
// Holdout (8 seeds):
//   ./build/so10_e29_cef_capacity_scaling --seed-start 112901 --n-roots 8 --out runs/so10_epoch_29_holdout/e29_cef_capacity_scaling_gamian.json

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
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace so10e29 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;
constexpr int N_CUES = 6;
constexpr int MAX_CTX = 16;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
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
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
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
            const float* vp = &M[static_cast<size_t>(p) * cols];
            float proj = dot_vec(vr, vp, cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * vp[c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// Scaling World: N_ctx overlapping contexts x 6 shared identical cues
// Total base vectors = MAX_CTX (16) + N_CUES (6) + 2 (SAFE/HAZARD) = 24 << D_IN (128)
// ============================================================================
struct ScalingWorld {
    int n_ctx;
    int n_cues = N_CUES;
    // Balanced 3-of-6 bitmasks (20 possible >= 16 contexts)
    std::vector<uint8_t> ctx_safe_mask;
    std::vector<std::array<float, D_IN>> ctx_base;
    std::array<std::array<float, D_IN>, N_CUES> cue_base{};
    std::array<float, D_IN> safe_base{};
    std::array<float, D_IN> hazard_base{};
    std::mt19937_64 rng;

    ScalingWorld(uint64_t seed, int nctx)
        : n_ctx(nctx), ctx_base(nctx), rng(seed ^ 0x5010E290ULL) {
        int total_vecs = n_ctx + N_CUES + 2;
        auto M = make_ortho(total_vecs, D_IN, seed ^ 0xE291ULL);
        for (int z = 0; z < n_ctx; ++z) {
            std::copy(&M[static_cast<size_t>(z) * D_IN],
                      &M[static_cast<size_t>(z + 1) * D_IN],
                      ctx_base[z].begin());
        }
        for (int q = 0; q < N_CUES; ++q) {
            int idx = n_ctx + q;
            std::copy(&M[static_cast<size_t>(idx) * D_IN],
                      &M[static_cast<size_t>(idx + 1) * D_IN],
                      cue_base[q].begin());
        }
        std::copy(&M[static_cast<size_t>(n_ctx + N_CUES) * D_IN],
                  &M[static_cast<size_t>(n_ctx + N_CUES + 1) * D_IN],
                  safe_base.begin());
        std::copy(&M[static_cast<size_t>(n_ctx + N_CUES + 1) * D_IN],
                  &M[static_cast<size_t>(n_ctx + N_CUES + 2) * D_IN],
                  hazard_base.begin());

        // Generate all 20 balanced 3-of-6 masks, shuffle deterministically per seed
        std::vector<uint8_t> masks;
        for (uint8_t m = 0; m < 64; ++m) {
            if (__builtin_popcount(m) == 3) masks.push_back(m);
        }
        std::shuffle(masks.begin(), masks.end(), rng);
        ctx_safe_mask.assign(masks.begin(), masks.begin() + n_ctx);
    }

    std::array<float, D_IN> sample_noisy(const std::array<float, D_IN>& base) {
        float sigma = 0.45f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    bool is_safe(int z, int q, bool reversed) const {
        bool s = ((ctx_safe_mask[z] >> q) & 1) != 0;
        return reversed ? !s : s;
    }
};

// ============================================================================
// Unified Substrate Interface
// ============================================================================
class IScalingMedium {
public:
    virtual ~IScalingMedium() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual void observe_transition(const float* x_src, const float* x_dst, float v_ext) = 0;
    virtual void on_context_boundary(int /*ctx_id*/) {}
    virtual bool wants_to_rest() const { return false; }
    virtual void step_silent_tick() {}
    virtual float predict_valence(const float* x_stim) const = 0;
    virtual void get_representation(const float* x_stim, std::vector<float>& out) const = 0;
    virtual bool is_sparse_kwta() const { return false; }
    virtual double dead_neuron_frac() const = 0;
    virtual bool check_finite_runtime() const = 0;
};

// ============================================================================
// 1. MultiSegDendriticCEFField (100% list-free, buffer-free, K/V-free)
// ============================================================================
class MultiSegDendriticCEFField : public IScalingMedium {
public:
    std::string label;
    int d_sp;
    int k_sp;
    int m_seg;

    std::vector<float> W_in;    // [d_sp x D_IN]
    std::vector<float> P_amb;   // [D_HID x D_IN]
    std::vector<float> W_seg;   // [d_sp x m_seg x D_HID]
    std::vector<float> W_lat;   // [d_sp x d_sp]
    std::vector<float> W_attr;  // [d_sp x d_sp]
    std::vector<float> W_inh;   // [d_sp x d_sp]
    std::vector<float> w_val;   // [d_sp]

    std::vector<float> e_exc;   // [d_sp]
    std::vector<float> h_hab;   // [d_sp]
    std::vector<float> b_homeo; // [d_sp]
    std::vector<int> fire_counts; // [d_sp] lifetime firing counts for dead_neuron_frac
    std::array<float, D_HID> h_ctx{};

    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    MultiSegDendriticCEFField(std::string lbl, uint64_t seed, int dsp, int ksp, int mseg)
        : label(std::move(lbl)), d_sp(dsp), k_sp(ksp), m_seg(mseg),
          silent_rng(seed ^ 0xCE2900ULL) {
        std::mt19937_64 rg(seed ^ 0x7101ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(static_cast<size_t>(d_sp) * D_IN);
        for (int i = 0; i < d_sp; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[static_cast<size_t>(i) * D_IN + c] = nd(rg);
            l2_normalize(&W_in[static_cast<size_t>(i) * D_IN], D_IN);
        }

        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7102ULL);

        W_seg.resize(static_cast<size_t>(d_sp) * m_seg * D_HID);
        for (int i = 0; i < d_sp; ++i) {
            for (int m = 0; m < m_seg; ++m) {
                float* seg = &W_seg[(static_cast<size_t>(i) * m_seg + m) * D_HID];
                for (int c = 0; c < D_HID; ++c) seg[c] = nd(rg);
                for (int pm = 0; pm < m; ++pm) {
                    const float* pseg_v = &W_seg[(static_cast<size_t>(i) * m_seg + pm) * D_HID];
                    float proj = dot_vec(seg, pseg_v, D_HID);
                    for (int c = 0; c < D_HID; ++c) seg[c] -= proj * pseg_v[c];
                }
                l2_normalize(seg, D_HID);
            }
        }

        W_lat.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        W_attr.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        W_inh.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        w_val.assign(d_sp, 0.0f);
        e_exc.assign(d_sp, 0.05f);
        h_hab.assign(d_sp, 0.0f);
        b_homeo.assign(d_sp, 0.0f);
        fire_counts.assign(d_sp, 0);
        h_ctx.fill(0.0f);
    }

    std::string name() const override { return label; }
    bool is_sparse_kwta() const override { return true; }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.25f * h_ctx[i] + 0.75f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (d_sp - k), tmp.end());
        float thresh = tmp[d_sp - k];
        z.assign(d_sp, 0.0f);
        for (int i = 0; i < d_sp; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
        }
        if (norm_vec(z.data(), d_sp) > 1e-8f) l2_normalize(z.data(), d_sp);
    }

    int best_segment(int i, float& dc_out) const {
        int best_m = 0;
        float best_dc = -1e9f;
        const size_t base = static_cast<size_t>(i) * m_seg * D_HID;
        for (int m = 0; m < m_seg; ++m) {
            float dc = dot_vec(&W_seg[base + static_cast<size_t>(m) * D_HID], h_ctx.data(), D_HID);
            if (dc > best_dc) { best_dc = dc; best_m = m; }
        }
        dc_out = best_dc;
        return best_m;
    }

    void encode(const float* x, std::vector<float>& z) const {
        std::vector<float> u_ff(d_sp, 0.0f);
        const float alpha_dend = 1.60f;
        const float beta_dend = 14.0f;
        const float theta_dend = (m_seg > 1) ? 0.21f : 0.08f;

        for (int i = 0; i < d_sp; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x, D_IN));
            float dc = 0.0f;
            best_segment(i, dc);
            float gate = (dc > theta_dend)
                             ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                             : 0.005f;
            u_ff[i] = sx * gate + b_homeo[i];
        }
        kwta_select(u_ff, z, k_sp);

        // Anti-Hebbian lateral inhibition refinement (2 iterations)
        const float beta_inh = 0.45f;
        std::vector<float> u_inh(d_sp, 0.0f);
        std::vector<int> act;
        act.reserve(k_sp);
        for (int it = 0; it < 2; ++it) {
            act.clear();
            for (int j = 0; j < d_sp; ++j) if (z[j] > 1e-5f) act.push_back(j);
            for (int i = 0; i < d_sp; ++i) {
                double inh = 0.0;
                const float* row = &W_inh[static_cast<size_t>(i) * d_sp];
                for (int j : act) {
                    if (j != i) inh += row[j] * z[j];
                }
                u_inh[i] = u_ff[i] - beta_inh * static_cast<float>(inh);
            }
            kwta_select(u_inh, z, k_sp);
        }
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), d_sp), -1.5f, 1.5f);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::vector<float> zs, zd;
        encode(x_src, zs);
        encode(x_dst, zd);

        std::vector<int> act_s;
        act_s.reserve(k_sp);
        for (int i = 0; i < d_sp; ++i) {
            if (zs[i] > 1e-5f) {
                act_s.push_back(i);
                fire_counts[i]++;
            }
        }

        // Homeostatic excitability
        float target_act = static_cast<float>(k_sp) / static_cast<float>(d_sp);
        for (int i = 0; i < d_sp; ++i) {
            float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.01f, 0.01f);
        }

        // Dendritic segment plasticity + anti-Hebbian lateral inhibition
        if (norm_vec(h_ctx.data(), D_HID) > 0.1f) {
            const float eta_seg = 0.28f;
            for (int i : act_s) {
                float dc = 0.0f;
                int m_star = best_segment(i, dc);
                float* seg = &W_seg[(static_cast<size_t>(i) * m_seg + m_star) * D_HID];
                for (int c = 0; c < D_HID; ++c) seg[c] += eta_seg * zs[i] * h_ctx[c];
                l2_normalize(seg, D_HID);
            }
        }
        {
            const float p = static_cast<float>(k_sp) / static_cast<float>(d_sp);
            const float p2 = p * p;
            const float eta_inh = 0.10f;
            for (int i : act_s) {
                float* row = &W_inh[static_cast<size_t>(i) * d_sp];
                for (int j : act_s) {
                    if (i == j) continue;
                    row[j] = clampf(0.994f * row[j] + eta_inh * (zs[i] * zs[j] - p2), 0.0f, 0.45f);
                }
            }
        }

        // Lateral transition & attractor plasticity
        std::vector<float> z_pred(d_sp, 0.0f);
        for (int i = 0; i < d_sp; ++i) {
            double s = 0.0;
            const float* row = &W_lat[static_cast<size_t>(i) * d_sp];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < d_sp; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2));

        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        float prev_v = eval_z(zs);
        bool contradiction = (is_terminal && prev_v * v_ext < -0.15f);

        for (int i = 0; i < d_sp; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_lat[static_cast<size_t>(i) * d_sp];
            for (int j : act_s) row[j] = 0.9994f * row[j] + 0.55f * err * zs[j];
        }

        for (int i : act_s) {
            float pred_i = 0.0f;
            const float* row = &W_attr[static_cast<size_t>(i) * d_sp];
            for (int j : act_s) pred_i += row[j] * zs[j];
            float err = zs[i] - pred_i;
            for (int j : act_s) {
                W_attr[static_cast<size_t>(i) * d_sp + j] =
                    0.9996f * W_attr[static_cast<size_t>(i) * d_sp + j] + 0.42f * err * zs[j];
            }
        }

        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float eta_v = contradiction ? 0.85f : 0.55f;
            for (int i : act_s) w_val[i] = clampf(w_val[i] + eta_v * err_v * zs[i], -2.0f, 2.0f);
        }

        for (int i = 0; i < d_sp; ++i) {
            e_exc[i] *= 0.992f;
            h_hab[i] *= 0.992f;
        }
        float boost = is_terminal ? (contradiction ? 1.20f : 0.45f * clampf(std::fabs(v_ext - prev_v), 0.1f, 1.0f))
                                  : 0.35f * pe_lat;
        for (int i : act_s) {
            e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
            if (contradiction) h_hab[i] = 0.0f;
        }

        bool valence_unresolved = (is_terminal && prev_v * v_ext < 0.25f);
        if (contradiction) rest_pressure += 1.15f;
        else if (valence_unresolved && pe_lat > 0.20f) rest_pressure += 0.65f;
        else rest_pressure *= 0.85f;
    }

    bool wants_to_rest() const override {
        return (rest_pressure >= 1.20f && ticks_since_rest >= 2);
    }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.50f);

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> z0(d_sp, 0.0f), nxt(d_sp, 0.0f);
        std::vector<int> act0;
        act0.reserve(k_sp);

        for (int k = 0; k < 4; ++k) {
            int best_i = 0;
            float best_u = -1.0f;
            for (int i = 0; i < d_sp; ++i) {
                float u_ign = ud(silent_rng) * ((0.02f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
                if (u_ign > best_u) { best_u = u_ign; best_i = i; }
            }
            z0.assign(d_sp, 0.0f);
            z0[best_i] = 1.0f;
            for (int it = 0; it < 5; ++it) {
                act0.clear();
                for (int j = 0; j < d_sp; ++j) if (z0[j] > 1e-6f) act0.push_back(j);
                for (int i = 0; i < d_sp; ++i) {
                    const float* row = &W_attr[static_cast<size_t>(i) * d_sp];
                    double js = 0.0;
                    for (int j : act0) js += row[j] * z0[j];
                    nxt[i] = std::max(0.0f, 0.15f * z0[i] + 1.8f * static_cast<float>(js) - 0.08f * h_hab[i] * z0[i]);
                }
                kwta_select(nxt, z0, k_sp);
            }
            if (norm_vec(z0.data(), d_sp) < 0.35f) continue;

            std::vector<float> z1(d_sp, 0.0f);
            act0.clear();
            for (int j = 0; j < d_sp; ++j) if (z0[j] > 1e-6f) act0.push_back(j);
            std::vector<float> raw(d_sp, 0.0f);
            for (int i = 0; i < d_sp; ++i) {
                const float* row = &W_lat[static_cast<size_t>(i) * d_sp];
                double s = 0.0;
                for (int j : act0) s += row[j] * z0[j];
                raw[i] = static_cast<float>(s);
            }
            if (norm_vec(raw.data(), d_sp) >= 0.35f) {
                kwta_select(raw, z1, k_sp);
                if (norm_vec(z1.data(), d_sp) >= 0.35f) {
                    float v1 = eval_z(z1);
                    if (std::fabs(v1) >= 0.25f) {
                        float v0 = eval_z(z0);
                        float e0 = 0.92f * v1 - v0;
                        for (int i : act0) {
                            w_val[i] = clampf(w_val[i] + 0.35f * e0 * z0[i], -2.0f, 2.0f);
                        }
                    }
                }
            }

            for (int i : act0) {
                h_hab[i] = clampf(h_hab[i] + 0.45f * z0[i], 0.0f, 3.0f);
                e_exc[i] *= (1.0f - 0.18f * z0[i]);
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> z;
        encode(x_stim, z);
        return eval_z(z);
    }

    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        encode(x_stim, out);
    }

    double dead_neuron_frac() const override {
        int dead = 0;
        for (int i = 0; i < d_sp; ++i) if (fire_counts[i] == 0) dead++;
        return static_cast<double>(dead) / static_cast<double>(d_sp);
    }

    bool check_finite_runtime() const override {
        return finite_vec(W_seg) && finite_vec(W_lat) && finite_vec(W_attr) &&
               finite_vec(W_inh) && finite_vec(w_val) && finite_vec(e_exc) &&
               finite_vec(h_hab) && finite_vec(b_homeo) && finite_arr(h_ctx) &&
               std::isfinite(rest_pressure);
    }
};

// ============================================================================
// 2. UnifiedPCField (Predictive-Coding Comparator from Epoch 12)
// ============================================================================
struct ValencePort {
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    void observe(const float* h, float v) {
        if (v > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * h[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) phaz[i] = (1.0f - a) * phaz[i] + a * h[i];
            l2_normalize(phaz.data(), D_HID); nh += 1.0f;
        }
    }
    float eval(const float* h) const {
        if (ns < 0.5f && nh < 0.5f) return 0.0f;
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }
    bool is_finite() const { return std::isfinite(ns) && std::isfinite(nh) && finite_arr(psafe) && finite_arr(phaz); }
};

class UnifiedPCField : public IScalingMedium {
public:
    std::vector<float> P_in, P_h2, P_amb, W_ctx, W2, T_fast, T_slow, W_back;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    explicit UnifiedPCField(uint64_t seed) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0x1102ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1103ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1104ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        amb_trace.fill(0.0f);
    }

    std::string name() const override { return "UNIFIED_PC_FIELD"; }

    void proj_h1(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data()); proj_h1(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float eta_f = 0.58f / n2, eta_s = 0.12f / n2, eta_b = 0.45f / n2b;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = 0.994f * T_fast[idx] + eta_f * ef * hg[j];
                T_slow[idx] = 0.9996f * T_slow[idx] + eta_s * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + eta_b * eb * hdg[j];
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }

    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        std::array<float, D_HID> hs{}, g{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        out.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) out[i] = hs[i] * g[i];
        l2_normalize(out.data(), D_HID);
    }

    double dead_neuron_frac() const override { return 0.0; }

    bool check_finite_runtime() const override {
        return finite_vec(T_fast) && finite_vec(T_slow) && finite_vec(W_back) &&
               finite_arr(amb_trace) && val_port.is_finite() && std::isfinite(rest_pressure);
    }
};

// ============================================================================
// 3. OnlineMLPEWC (2-layer ReLU MLP on [x_stim, cur_amb] + Diagonal EWC)
// ============================================================================
class OnlineMLPEWC : public IScalingMedium {
public:
    static constexpr int H_MLP = 256;
    static constexpr int D_CAT = 2 * D_IN;
    std::vector<float> W1, W1_star, F1;
    std::vector<float> b1, b1_star, Fb1;
    std::vector<float> w2, w2_star, F2;
    std::vector<int> fire_counts;
    std::array<float, D_IN> cur_amb{};

    explicit OnlineMLPEWC(uint64_t seed) {
        std::mt19937_64 rg(seed ^ 0xEFC2901ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_CAT)));
        W1.resize(static_cast<size_t>(H_MLP) * D_CAT);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(static_cast<size_t>(H_MLP) * D_CAT, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);
        w2.assign(H_MLP, 0.0f);
        w2_star = w2;
        F2.assign(H_MLP, 0.0f);
        fire_counts.assign(H_MLP, 0);
        cur_amb.fill(0.0f);
    }

    std::string name() const override { return "ONLINE_MLP_EWC"; }

    void sense_ambient(const float* x_amb) override {
        for (int i = 0; i < D_IN; ++i) cur_amb[i] = 0.25f * cur_amb[i] + 0.75f * x_amb[i];
        l2_normalize(cur_amb.data(), D_IN);
    }

    float forward_mlp(const float* x_stim, std::vector<float>& h, std::array<float, D_CAT>& x_cat) const {
        for (int c = 0; c < D_IN; ++c) {
            x_cat[c] = x_stim[c];
            x_cat[D_IN + c] = cur_amb[c];
        }
        h.resize(H_MLP);
        for (int i = 0; i < H_MLP; ++i) {
            float z = b1[i] + dot_vec(&W1[static_cast<size_t>(i) * D_CAT], x_cat.data(), D_CAT);
            h[i] = std::max(0.0f, z);
        }
        return clampf(dot_vec(w2.data(), h.data(), H_MLP), -2.5f, 2.5f);
    }

    void observe_transition(const float* x_src, const float* /*x_dst*/, float v_ext) override {
        if (std::fabs(v_ext) < 0.5f) return;
        std::vector<float> hs;
        std::array<float, D_CAT> x_cat{};
        float vs = forward_mlp(x_src, hs, x_cat);
        for (int i = 0; i < H_MLP; ++i) if (hs[i] > 1e-5f) fire_counts[i]++;
        float err = v_ext - vs;
        const float lr = 0.05f;
        const float lambda_ewc = 3.0f;

        for (int i = 0; i < H_MLP; ++i) {
            float g2 = -err * hs[i];
            float reg2 = lambda_ewc * F2[i] * (w2[i] - w2_star[i]);
            F2[i] = 0.995f * F2[i] + 0.005f * (g2 * g2);
            if (hs[i] > 0.0f) {
                float dh = -err * w2[i];
                float reg_b = lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]);
                Fb1[i] = 0.995f * Fb1[i] + 0.005f * (dh * dh);
                b1[i] = clampf(b1[i] - lr * (dh + reg_b), -2.0f, 2.0f);
                float* row = &W1[static_cast<size_t>(i) * D_CAT];
                float* row_s = &W1_star[static_cast<size_t>(i) * D_CAT];
                float* row_f = &F1[static_cast<size_t>(i) * D_CAT];
                for (int c = 0; c < D_CAT; ++c) {
                    float gw = dh * x_cat[c];
                    float reg_w = lambda_ewc * row_f[c] * (row[c] - row_s[c]);
                    row_f[c] = 0.995f * row_f[c] + 0.005f * (gw * gw);
                    row[c] = clampf(row[c] - lr * (gw + reg_w), -3.0f, 3.0f);
                }
            }
            w2[i] = clampf(w2[i] - lr * (g2 + reg2), -3.0f, 3.0f);
        }
    }

    void on_context_boundary(int) override {
        W1_star = W1;
        b1_star = b1;
        w2_star = w2;
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> h;
        std::array<float, D_CAT> x_cat{};
        return forward_mlp(x_stim, h, x_cat);
    }

    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        std::array<float, D_CAT> x_cat{};
        forward_mlp(x_stim, out, x_cat);
        if (norm_vec(out.data(), H_MLP) > 1e-8f) l2_normalize(out.data(), H_MLP);
    }

    double dead_neuron_frac() const override {
        int dead = 0;
        for (int i = 0; i < H_MLP; ++i) if (fire_counts[i] == 0) dead++;
        return static_cast<double>(dead) / static_cast<double>(H_MLP);
    }

    bool check_finite_runtime() const override {
        return finite_vec(W1) && finite_vec(b1) && finite_vec(w2) &&
               finite_vec(F1) && finite_vec(F2) && finite_arr(cur_amb);
    }
};

// ============================================================================
// Arm Factory
// ============================================================================
struct ArmSpec {
    std::string name;
    std::string family;
    int d_sp = 0;
    int k_sp = 0;
    int m_seg = 0;
};

static std::unique_ptr<IScalingMedium> make_medium(const ArmSpec& spec, uint64_t seed) {
    if (spec.family == "CEF") {
        return std::make_unique<MultiSegDendriticCEFField>(spec.name, seed, spec.d_sp, spec.k_sp, spec.m_seg);
    }
    if (spec.family == "PC") {
        return std::make_unique<UnifiedPCField>(seed);
    }
    if (spec.family == "EWC") {
        return std::make_unique<OnlineMLPEWC>(seed);
    }
    throw std::runtime_error("Unknown family: " + spec.family);
}

// ============================================================================
// Cell Evaluation (Sequential + Interleaved Retention -> Mid-Life 2-Context Reversal)
// ============================================================================
struct CellMetrics {
    uint64_t seed = 0;
    int n_ctx = 0;
    int n_conj = 0;
    double retention_acc = 0.0;
    double reversal_acc = 0.0;
    double post_rev_other_acc = 0.0;
    double ctx_orthog = 0.0;
    double dead_neuron_frac = 0.0;
    bool is_finite = true;
};

static CellMetrics run_cell(const ArmSpec& spec, int n_ctx, uint64_t seed) {
    ScalingWorld world(seed, n_ctx);
    auto med = make_medium(spec, seed);

    auto expose_cue = [&](int z, int q, bool reversed) {
        auto xs = world.sample_noisy(world.cue_base[q]);
        bool safe = world.is_safe(z, q, reversed);
        auto xd = world.sample_noisy(safe ? world.safe_base : world.hazard_base);
        float val = safe ? +1.0f : -1.0f;
        med->observe_transition(xs.data(), xd.data(), val);
        if (med->wants_to_rest()) med->step_silent_tick();
    };

    // Phase 1a: Sequential exposure per context (6 passes per context)
    for (int z = 0; z < n_ctx; ++z) {
        for (int s = 0; s < 5; ++s) med->sense_ambient(world.ctx_base[z].data());
        for (int pass = 0; pass < 6; ++pass) {
            med->sense_ambient(world.sample_noisy(world.ctx_base[z]).data());
            for (int q = 0; q < N_CUES; ++q) expose_cue(z, q, false);
        }
        med->on_context_boundary(z);
    }

    // Phase 1b: Interleaved exposure across all N_ctx contexts (1 pass)
    for (int pass = 0; pass < 1; ++pass) {
        for (int z = 0; z < n_ctx; ++z) {
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.sample_noisy(world.ctx_base[z]).data());
            for (int q = 0; q < N_CUES; ++q) expose_cue(z, q, false);
        }
    }

    // Evaluate RETENTION_ACC across all N_ctx x 6 conjunctions simultaneously
    int ret_ok = 0, ret_n = 0;
    std::vector<std::vector<std::vector<float>>> reps(n_ctx, std::vector<std::vector<float>>(N_CUES));
    for (int z = 0; z < n_ctx; ++z) {
        for (int s = 0; s < 5; ++s) med->sense_ambient(world.ctx_base[z].data());
        for (int q = 0; q < N_CUES; ++q) {
            float v = med->predict_valence(world.cue_base[q].data());
            bool pred_safe = (v >= 0.0f);
            bool true_safe = world.is_safe(z, q, false);
            if (pred_safe == true_safe) ret_ok++;
            ret_n++;
            med->get_representation(world.cue_base[q].data(), reps[z][q]);
        }
    }

    // Compute CTX_ORTHOG = 1 - mean cross-context cosine of identical cue
    double orthog_sum = 0.0;
    int pair_cnt = 0;
    for (int q = 0; q < N_CUES; ++q) {
        for (int z1 = 0; z1 < n_ctx; ++z1) {
            for (int z2 = z1 + 1; z2 < n_ctx; ++z2) {
                double cs = static_cast<double>(cosine_sim(
                    reps[z1][q].data(), reps[z2][q].data(), static_cast<int>(reps[z1][q].size())));
                orthog_sum += (1.0 - cs);
                pair_cnt++;
            }
        }
    }

    // Phase 2: Mid-life reversal of 2 contexts (z=0 and z=1) without touching N_ctx - 2!
    for (int pass = 0; pass < 6; ++pass) {
        for (int z = 0; z < 2; ++z) {
            for (int s = 0; s < 5; ++s) med->sense_ambient(world.sample_noisy(world.ctx_base[z]).data());
            for (int q = 0; q < N_CUES; ++q) expose_cue(z, q, true);
        }
    }

    int rev_ok = 0, rev_n = 0;
    int oth_ok = 0, oth_n = 0;
    for (int z = 0; z < n_ctx; ++z) {
        bool is_rev = (z < 2);
        for (int s = 0; s < 5; ++s) med->sense_ambient(world.ctx_base[z].data());
        for (int q = 0; q < N_CUES; ++q) {
            float v = med->predict_valence(world.cue_base[q].data());
            bool pred_safe = (v >= 0.0f);
            bool true_safe = world.is_safe(z, q, is_rev);
            if (is_rev) {
                if (pred_safe == true_safe) rev_ok++;
                rev_n++;
            } else {
                if (pred_safe == true_safe) oth_ok++;
                oth_n++;
            }
        }
    }

    CellMetrics m;
    m.seed = seed;
    m.n_ctx = n_ctx;
    m.n_conj = n_ctx * N_CUES;
    m.retention_acc = ret_n > 0 ? static_cast<double>(ret_ok) / ret_n : 0.0;
    m.reversal_acc = rev_n > 0 ? static_cast<double>(rev_ok) / rev_n : 0.0;
    m.post_rev_other_acc = oth_n > 0 ? static_cast<double>(oth_ok) / oth_n : m.retention_acc;
    m.ctx_orthog = pair_cnt > 0 ? orthog_sum / pair_cnt : 0.0;
    m.dead_neuron_frac = med->dead_neuron_frac();
    m.is_finite = med->check_finite_runtime() &&
                  std::isfinite(m.retention_acc) &&
                  std::isfinite(m.reversal_acc) &&
                  std::isfinite(m.ctx_orthog) &&
                  std::isfinite(m.dead_neuron_frac);
    return m;
}

} // namespace so10e29

static void mean_sd(const std::vector<double>& v, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    mean = s / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = (v.size() > 1) ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 212901;
    int n_roots = 2;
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

    const std::vector<so10e29::ArmSpec> p1_arms = {
        {"CEF_D512_M1",       "CEF", 512,  16, 1},
        {"CEF_D512_M4",       "CEF", 512,  16, 4},
        {"CEF_D1024_M4",      "CEF", 1024, 16, 4},
        {"CEF_D2048_M8",      "CEF", 2048, 20, 8},
        {"UNIFIED_PC_FIELD",  "PC",  0,    0,  0},
        {"ONLINE_MLP_EWC",    "EWC", 0,    0,  0}
    };
    const std::vector<int> n_ctxs = {2, 4, 8, 16};

    const std::vector<so10e29::ArmSpec> p2_sparsity = {
        {"CEF_D1024_M4_SP1PCT", "CEF", 1024, 10, 4},
        {"CEF_D1024_M4_SP2PCT", "CEF", 1024, 20, 4},
        {"CEF_D1024_M4_SP4PCT", "CEF", 1024, 41, 4},
        {"CEF_D1024_M4_SP8PCT", "CEF", 1024, 82, 4}
    };
    const std::vector<so10e29::ArmSpec> p2_segments = {
        {"CEF_D1024_K16_M1", "CEF", 1024, 16, 1},
        {"CEF_D1024_K16_M2", "CEF", 1024, 16, 2},
        {"CEF_D1024_K16_M4", "CEF", 1024, 16, 4},
        {"CEF_D1024_K16_M8", "CEF", 1024, 16, 8}
    };

    // Flatten all jobs for OpenMP load-balanced parallel execution
    struct Job {
        int part; // 1 = p1, 2 = p2_sparsity, 3 = p2_segments
        size_t arm_idx;
        size_t ctx_idx;
        int n_ctx;
        int seed_idx;
        so10e29::ArmSpec spec;
        so10e29::CellMetrics result;
    };

    std::vector<Job> jobs;
    for (size_t ai = 0; ai < p1_arms.size(); ++ai) {
        for (size_t ci = 0; ci < n_ctxs.size(); ++ci) {
            for (int r = 0; r < n_roots; ++r) {
                jobs.push_back({1, ai, ci, n_ctxs[ci], r, p1_arms[ai], {}});
            }
        }
    }
    for (size_t ai = 0; ai < p2_sparsity.size(); ++ai) {
        for (int r = 0; r < n_roots; ++r) {
            jobs.push_back({2, ai, 0, 8, r, p2_sparsity[ai], {}});
        }
    }
    for (size_t ai = 0; ai < p2_segments.size(); ++ai) {
        for (int r = 0; r < n_roots; ++r) {
            jobs.push_back({3, ai, 0, 8, r, p2_segments[ai], {}});
        }
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t j = 0; j < jobs.size(); ++j) {
        jobs[j].result = so10e29::run_cell(jobs[j].spec, jobs[j].n_ctx, seed_start + jobs[j].seed_idx);
    }

    // Collect results
    std::vector<std::vector<std::vector<so10e29::CellMetrics>>> p1_res(
        p1_arms.size(), std::vector<std::vector<so10e29::CellMetrics>>(n_ctxs.size(), std::vector<so10e29::CellMetrics>(n_roots)));
    std::vector<std::vector<so10e29::CellMetrics>> p2s_res(p2_sparsity.size(), std::vector<so10e29::CellMetrics>(n_roots));
    std::vector<std::vector<so10e29::CellMetrics>> p2m_res(p2_segments.size(), std::vector<so10e29::CellMetrics>(n_roots));

    for (const auto& jb : jobs) {
        if (jb.part == 1) p1_res[jb.arm_idx][jb.ctx_idx][jb.seed_idx] = jb.result;
        else if (jb.part == 2) p2s_res[jb.arm_idx][jb.seed_idx] = jb.result;
        else p2m_res[jb.arm_idx][jb.seed_idx] = jb.result;
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"experiment\": \"SO-10 Epoch 29: Empirical Capacity Scaling Law & Phase Diagram\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"n_roots\": " << n_roots << ",\n";
    js << "  \"n_cues_per_ctx\": " << so10e29::N_CUES << ",\n";

    std::printf("SO-10 Epoch 29 Part 1 | Context-Load Phase Transition (6 cues/ctx) | Seeds=%llu..%llu (n=%d)\n",
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots);
    std::printf("%-18s | %5s | %6s | %11s | %11s | %11s | %10s | %9s | %s\n",
                "ARM", "N_CTX", "N_CONJ", "RET_ACC", "REV_ACC", "OTHER_ACC", "CTX_ORTHOG", "DEAD_FRAC", "FIN");
    std::printf("%s\n", std::string(106, '-').c_str());

    js << "  \"part1_context_scaling\": {\n    \"arms\": {\n";

    struct CapSummary {
        std::string name;
        int d_sp;
        int m_seg;
        int c85;
        int c95;
    };
    std::vector<CapSummary> cap_summaries;

    auto emit_cell_json = [&](const std::vector<so10e29::CellMetrics>& res, const std::string& indent) {
        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };
        double ret_m, ret_s, rev_m, rev_s, oth_m, oth_s, ort_m, ort_s, dead_m, dead_s;
        mean_sd(ext([](const auto& x){ return x.retention_acc; }), ret_m, ret_s);
        mean_sd(ext([](const auto& x){ return x.reversal_acc; }), rev_m, rev_s);
        mean_sd(ext([](const auto& x){ return x.post_rev_other_acc; }), oth_m, oth_s);
        mean_sd(ext([](const auto& x){ return x.ctx_orthog; }), ort_m, ort_s);
        mean_sd(ext([](const auto& x){ return x.dead_neuron_frac; }), dead_m, dead_s);
        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        js << indent << "\"ret_acc_mean\": " << ret_m << ", \"ret_acc_sd\": " << ret_s << ",\n";
        js << indent << "\"rev_acc_mean\": " << rev_m << ", \"rev_acc_sd\": " << rev_s << ",\n";
        js << indent << "\"post_rev_other_acc_mean\": " << oth_m << ", \"post_rev_other_acc_sd\": " << oth_s << ",\n";
        js << indent << "\"ctx_orthog_mean\": " << ort_m << ", \"ctx_orthog_sd\": " << ort_s << ",\n";
        js << indent << "\"dead_neuron_frac_mean\": " << dead_m << ", \"dead_neuron_frac_sd\": " << dead_s << ",\n";
        js << indent << "\"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << indent << "\"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"ret_acc\":" << res[r].retention_acc
               << ",\"rev_acc\":" << res[r].reversal_acc
               << ",\"post_rev_other_acc\":" << res[r].post_rev_other_acc
               << ",\"ctx_orthog\":" << res[r].ctx_orthog
               << ",\"dead_neuron_frac\":" << res[r].dead_neuron_frac
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n";
    };

    for (size_t ai = 0; ai < p1_arms.size(); ++ai) {
        const auto& arm = p1_arms[ai];
        int c85 = 0;
        int c95 = 0;
        js << "      \"" << arm.name << "\": {\n        \"by_n_ctx\": {\n";
        for (size_t ci = 0; ci < n_ctxs.size(); ++ci) {
            const auto& res = p1_res[ai][ci];
            double ret_m = 0.0, ret_s = 0.0, rev_m = 0.0, rev_s = 0.0, oth_m = 0.0, oth_s = 0.0;
            double ort_m = 0.0, ort_s = 0.0, dead_m = 0.0, dead_s = 0.0;
            std::vector<double> v_ret, v_rev, v_oth, v_ort, v_dead;
            bool fin = true;
            for (const auto& x : res) {
                v_ret.push_back(x.retention_acc);
                v_rev.push_back(x.reversal_acc);
                v_oth.push_back(x.post_rev_other_acc);
                v_ort.push_back(x.ctx_orthog);
                v_dead.push_back(x.dead_neuron_frac);
                if (!x.is_finite) fin = false;
            }
            mean_sd(v_ret, ret_m, ret_s);
            mean_sd(v_rev, rev_m, rev_s);
            mean_sd(v_oth, oth_m, oth_s);
            mean_sd(v_ort, ort_m, ort_s);
            mean_sd(v_dead, dead_m, dead_s);
            int n_conj = n_ctxs[ci] * so10e29::N_CUES;
            if (ret_m >= 0.85) c85 = std::max(c85, n_conj);
            if (ret_m >= 0.95) c95 = std::max(c95, n_conj);

            std::printf("%-18s | %5d | %6d | %.3f(%.2f) | %.3f(%.2f) | %.3f(%.2f) | %10.3f | %9.4f | %s\n",
                        arm.name.c_str(), n_ctxs[ci], n_conj,
                        ret_m, ret_s, rev_m, rev_s, oth_m, oth_s, ort_m, dead_m, fin ? "OK" : "NaN");

            js << "          \"" << n_ctxs[ci] << "\": {\n";
            emit_cell_json(res, "            ");
            js << "          }" << (ci + 1 < n_ctxs.size() ? "," : "") << "\n";
        }
        cap_summaries.push_back({arm.name, arm.d_sp, arm.m_seg, c85, c95});
        js << "        },\n        \"capacity_c85\": " << c85 << ",\n        \"capacity_c95\": " << c95 << "\n      }" << (ai + 1 < p1_arms.size() ? "," : "") << "\n";
    }
    js << "    },\n";

    // Fit log-linear scaling exponent across CEF arms with D*M > 0 and C85/C95 > 0
    auto fit_log_lin = [&](bool use_c95, double& slope_out, double& int_out, size_t& n_pts) {
        std::vector<double> lx, ly;
        for (const auto& cs : cap_summaries) {
            int cval = use_c95 ? cs.c95 : cs.c85;
            if (cs.d_sp > 0 && cval > 0) {
                lx.push_back(std::log(static_cast<double>(cs.d_sp) * cs.m_seg));
                ly.push_back(std::log(static_cast<double>(cval)));
            }
        }
        slope_out = 0.0; int_out = 0.0; n_pts = lx.size();
        if (lx.size() >= 2) {
            double mx = 0.0, my = 0.0;
            for (size_t i = 0; i < lx.size(); ++i) { mx += lx[i]; my += ly[i]; }
            mx /= lx.size(); my /= ly.size();
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < lx.size(); ++i) {
                num += (lx[i] - mx) * (ly[i] - my);
                den += (lx[i] - mx) * (lx[i] - mx);
            }
            if (den > 1e-12) {
                slope_out = num / den;
                int_out = my - slope_out * mx;
            }
        }
    };
    double slope = 0.0, intercept = 0.0, slope95 = 0.0, intercept95 = 0.0;
    size_t n_pts85 = 0, n_pts95 = 0;
    fit_log_lin(false, slope, intercept, n_pts85);
    fit_log_lin(true, slope95, intercept95, n_pts95);
    js << "    \"scaling_fit_log_c85_vs_log_DM\": {\"slope_exponent\": " << slope
       << ", \"intercept\": " << intercept << ", \"n_points\": " << n_pts85 << "},\n";
    js << "    \"scaling_fit_log_c95_vs_log_DM\": {\"slope_exponent\": " << slope95
       << ", \"intercept\": " << intercept95 << ", \"n_points\": " << n_pts95 << "}\n";
    js << "  },\n";

    std::printf("\nCAPACITY Summary (max conjunctions with RET_ACC >= 0.85 / >= 0.95):\n");
    for (const auto& cs : cap_summaries) {
        std::printf("  %-18s : C85 = %2d | C95 = %2d\n", cs.name.c_str(), cs.c85, cs.c95);
    }
    std::printf("  Log-linear fit log(C85) ~ %.3f + %.3f * log(D*M)\n", intercept, slope);
    std::printf("  Log-linear fit log(C95) ~ %.3f + %.3f * log(D*M)\n", intercept95, slope95);

    // Part 2a: Sparsity Sweep at N_ctx = 8 (48 conjunctions)
    std::printf("\nSO-10 Epoch 29 Part 2a | Sparsity Sweep (D=1024, M=4, N_ctx=8 [48 conj])\n");
    std::printf("%-22s | %11s | %11s | %11s | %10s | %9s | %s\n",
                "ARM", "RET_ACC", "REV_ACC", "OTHER_ACC", "CTX_ORTHOG", "DEAD_FRAC", "FIN");
    std::printf("%s\n", std::string(96, '-').c_str());

    js << "  \"part2_nctx8_grid\": {\n    \"sparsity_sweep\": {\n";
    for (size_t ai = 0; ai < p2_sparsity.size(); ++ai) {
        const auto& res = p2s_res[ai];
        double ret_m, ret_s, rev_m, rev_s, oth_m, oth_s, ort_m, ort_s, dead_m, dead_s;
        std::vector<double> v_ret, v_rev, v_oth, v_ort, v_dead;
        bool fin = true;
        for (const auto& x : res) {
            v_ret.push_back(x.retention_acc); v_rev.push_back(x.reversal_acc);
            v_oth.push_back(x.post_rev_other_acc); v_ort.push_back(x.ctx_orthog);
            v_dead.push_back(x.dead_neuron_frac);
            if (!x.is_finite) fin = false;
        }
        mean_sd(v_ret, ret_m, ret_s); mean_sd(v_rev, rev_m, rev_s); mean_sd(v_oth, oth_m, oth_s);
        mean_sd(v_ort, ort_m, ort_s); mean_sd(v_dead, dead_m, dead_s);
        std::printf("%-22s | %.3f(%.2f) | %.3f(%.2f) | %.3f(%.2f) | %10.3f | %9.4f | %s\n",
                    p2_sparsity[ai].name.c_str(), ret_m, ret_s, rev_m, rev_s, oth_m, oth_s, ort_m, dead_m, fin ? "OK" : "NaN");

        js << "      \"" << p2_sparsity[ai].name << "\": {\n";
        emit_cell_json(res, "        ");
        js << "      }" << (ai + 1 < p2_sparsity.size() ? "," : "") << "\n";
    }
    js << "    },\n    \"segment_sweep\": {\n";

    // Part 2b: Dendritic Segment Sweep at N_ctx = 8 (48 conjunctions)
    std::printf("\nSO-10 Epoch 29 Part 2b | Segment Sweep (D=1024, k=16, N_ctx=8 [48 conj])\n");
    std::printf("%-22s | %11s | %11s | %11s | %10s | %9s | %s\n",
                "ARM", "RET_ACC", "REV_ACC", "OTHER_ACC", "CTX_ORTHOG", "DEAD_FRAC", "FIN");
    std::printf("%s\n", std::string(96, '-').c_str());

    for (size_t ai = 0; ai < p2_segments.size(); ++ai) {
        const auto& res = p2m_res[ai];
        double ret_m, ret_s, rev_m, rev_s, oth_m, oth_s, ort_m, ort_s, dead_m, dead_s;
        std::vector<double> v_ret, v_rev, v_oth, v_ort, v_dead;
        bool fin = true;
        for (const auto& x : res) {
            v_ret.push_back(x.retention_acc); v_rev.push_back(x.reversal_acc);
            v_oth.push_back(x.post_rev_other_acc); v_ort.push_back(x.ctx_orthog);
            v_dead.push_back(x.dead_neuron_frac);
            if (!x.is_finite) fin = false;
        }
        mean_sd(v_ret, ret_m, ret_s); mean_sd(v_rev, rev_m, rev_s); mean_sd(v_oth, oth_m, oth_s);
        mean_sd(v_ort, ort_m, ort_s); mean_sd(v_dead, dead_m, dead_s);
        std::printf("%-22s | %.3f(%.2f) | %.3f(%.2f) | %.3f(%.2f) | %10.3f | %9.4f | %s\n",
                    p2_segments[ai].name.c_str(), ret_m, ret_s, rev_m, rev_s, oth_m, oth_s, ort_m, dead_m, fin ? "OK" : "NaN");

        js << "      \"" << p2_segments[ai].name << "\": {\n";
        emit_cell_json(res, "        ");
        js << "      }" << (ai + 1 < p2_segments.size() ? "," : "") << "\n";
    }
    js << "    }\n  }\n}\n";

    if (!out_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }

    return 0;
}
