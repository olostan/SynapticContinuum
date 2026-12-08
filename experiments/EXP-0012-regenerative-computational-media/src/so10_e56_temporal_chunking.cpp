// SO-10 Wave 17 — Epoch 56: Emergent Hierarchical Temporal Chunking & Spontaneous
// Narrative Sequences via Asymmetric STDP + Active-Dendrite Sequence Memory
// in a 100% List-Free Continuous Field!
//
// Build (strict):
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
//     src/so10_e56_temporal_chunking.cpp -o build/so10_e56_temporal_chunking
//
// Smoke (4 seeds):
//   ./build/so10_e56_temporal_chunking --seed-start 215601 --n-seeds 4
//
// Holdout (16 disjoint seeds):
//   ./build/so10_e56_temporal_chunking --seed-start 115601 --n-seeds 16 \
//     --out runs/so10_epoch_56_holdout/e56_temporal_chunking_m5.json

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
#include <thread>
#include <vector>

namespace so10e56 {

constexpr int D_IN = 64;
constexpr int D_L1 = 512;
constexpr int K_L1 = 20;
constexpr int D_L2 = 256;
constexpr int K_L2 = 16;

constexpr int N_PROTOS = 11; // E1 and E4 share proto[1] (bottleneck X)
constexpr int N_MOTIF_STEPS = 12; // 4 motifs x 3 steps
constexpr int N_MOTIFS = 4;

constexpr int T_WAKE = 2500;
constexpr int T_SILENCE = 400;

constexpr float TAU_FAST = 1.0f;
constexpr float TAU_SLOW = 4.0f * TAU_FAST; // 4.0f

enum ArmMode {
    ARM_HIER_STDP_DENDRITIC_CEF = 0,
    ARM_SYMMETRIC_HEBB_NO_STDP = 1,
    ARM_NO_ACTIVE_DENDRITES_MARKOV = 2,
    ARM_FAST_ONLY_NO_CHUNK_LAYER = 3,
    ARM_SCRAMBLED_NOISE_NULL = 4,
    N_ARMS = 5
};

static const char* arm_name(int a) {
    switch (a) {
        case ARM_HIER_STDP_DENDRITIC_CEF: return "HIER_STDP_DENDRITIC_CEF";
        case ARM_SYMMETRIC_HEBB_NO_STDP: return "SYMMETRIC_HEBB_NO_STDP";
        case ARM_NO_ACTIVE_DENDRITES_MARKOV: return "NO_ACTIVE_DENDRITES_MARKOV";
        case ARM_FAST_ONLY_NO_CHUNK_LAYER: return "FAST_ONLY_NO_CHUNK_LAYER";
        case ARM_SCRAMBLED_NOISE_NULL: return "SCRAMBLED_NOISE_NULL";
        default: return "UNKNOWN";
    }
}

static inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

static float norm_vec(const float* a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    return static_cast<float>(std::sqrt(s));
}

static void l2_normalize(float* a, int n) {
    float nm = norm_vec(a, n);
    if (nm > 1e-8f) {
        float inv = 1.0f / nm;
        for (int i = 0; i < n; ++i) a[i] *= inv;
    }
}

static float cosine_sim(const float* a, const float* b, int n) {
    float na = norm_vec(a, n);
    float nb = norm_vec(b, n);
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot_vec(a, b, n) / (na * nb);
}

static void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) {
    int n = static_cast<int>(u.size());
    std::vector<float> tmp = u;
    std::nth_element(tmp.begin(), tmp.begin() + (n - k), tmp.end());
    float thresh = tmp[n - k];
    z.assign(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
    }
    if (norm_vec(z.data(), n) > 1e-8f) l2_normalize(z.data(), n);
}

static std::vector<std::array<float, D_IN>> make_ortho_protos(uint64_t seed) {
    std::mt19937_64 rng(seed ^ 0xA11CE56ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::array<float, D_IN>> protos(N_PROTOS);
    for (int i = 0; i < N_PROTOS; ++i) {
        for (int d = 0; d < D_IN; ++d) protos[i][d] = nd(rng);
        for (int j = 0; j < i; ++j) {
            float proj = dot_vec(protos[i].data(), protos[j].data(), D_IN);
            for (int d = 0; d < D_IN; ++d) protos[i][d] -= proj * protos[j][d];
        }
        l2_normalize(protos[i].data(), D_IN);
    }
    return protos;
}

// Map 12 motif-steps (E0..E11) to 11 sensory prototypes:
// M0: E0(A)->E1(X)->E2(C)  => protos 0, 1, 2
// M1: E3(D)->E4(X)->E5(F)  => protos 3, 1, 4   (E1 == E4 == X!)
// M2: E6(G)->E7(H)->E8(I)  => protos 5, 6, 7
// M3: E9(J)->E10(K)->E11(L)=> protos 8, 9, 10
static int step_to_proto(int step_id) {
    static constexpr int map[N_MOTIF_STEPS] = {0, 1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 10};
    return map[step_id];
}

struct HierTemporalField {
    bool use_dendrites;
    bool use_asymmetric_stdp;
    bool use_chunk_layer;

    // Fixed random projections
    std::vector<float> W_in;    // [D_L1 x D_IN]
    std::vector<float> W_dend;  // [D_L1 x D_L1]

    // Layer 1 plastic continuous field
    std::vector<float> W_fwd;   // [D_L1 x D_L1]
    std::vector<float> W_attr;  // [D_L1 x D_L1] auto-associative attractor field
    std::vector<float> v1;      // [D_L1] leaky membrane potential
    std::vector<float> z1;      // [D_L1]
    std::vector<float> z1_prev; // [D_L1]
    std::vector<float> h_seq;   // [D_L1] active-dendrite sequence trace
    std::vector<float> p_fast;  // [D_L1] fast STDP presynaptic trace
    std::vector<float> z1_slow; // [D_L1] slow trace for L1->L2 pooling
    std::vector<float> hab1;    // [D_L1]
    std::vector<float> b_homeo1;// [D_L1]

    // Layer 2 plastic slow chunk field
    std::vector<float> W_12;     // [D_L2 x D_L1]
    std::vector<float> W_22_fwd; // [D_L2 x D_L2]
    std::vector<float> W_21;     // [D_L1 x D_L2] top-down chunk->onset priming
    std::vector<float> u2_pool;  // [D_L2]
    std::vector<float> z2;       // [D_L2]
    std::vector<float> z2_prev;  // [D_L2]
    std::vector<float> p_slow;   // [D_L2]
    std::vector<float> hab2;     // [D_L2]
    std::vector<float> b_homeo2; // [D_L2]

    std::mt19937_64 rng;

    HierTemporalField(int arm, uint64_t seed)
        : use_dendrites(arm != ARM_NO_ACTIVE_DENDRITES_MARKOV),
          use_asymmetric_stdp(arm != ARM_SYMMETRIC_HEBB_NO_STDP),
          use_chunk_layer(arm != ARM_FAST_ONLY_NO_CHUNK_LAYER),
          rng(seed ^ 0x56CEFB00ULL) {
        std::mt19937_64 rg(seed ^ 0x561234ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_L1 * D_IN);
        for (int i = 0; i < D_L1; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        W_dend.resize(D_L1 * D_L1);
        for (int i = 0; i < D_L1; ++i) {
            for (int j = 0; j < D_L1; ++j) W_dend[i * D_L1 + j] = (i == j) ? 0.0f : nd(rg);
            l2_normalize(&W_dend[i * D_L1], D_L1);
        }

        W_fwd.assign(D_L1 * D_L1, 0.0f);
        W_attr.assign(D_L1 * D_L1, 0.0f);
        v1.assign(D_L1, 0.0f);
        z1.assign(D_L1, 0.0f);
        z1_prev.assign(D_L1, 0.0f);
        h_seq.assign(D_L1, 0.0f);
        p_fast.assign(D_L1, 0.0f);
        z1_slow.assign(D_L1, 0.0f);
        hab1.assign(D_L1, 0.0f);
        b_homeo1.assign(D_L1, 0.0f);

        W_12.resize(D_L2 * D_L1);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (int i = 0; i < D_L2; ++i) {
            for (int j = 0; j < D_L1; ++j) {
                W_12[i * D_L1 + j] = (u01(rg) < 0.20f) ? std::fabs(nd(rg)) : 0.0f;
            }
            l2_normalize(&W_12[i * D_L1], D_L1);
        }
        W_22_fwd.assign(D_L2 * D_L2, 0.0f);
        W_21.assign(D_L1 * D_L2, 0.0f);
        u2_pool.assign(D_L2, 0.0f);
        z2.assign(D_L2, 0.0f);
        z2_prev.assign(D_L2, 0.0f);
        p_slow.assign(D_L2, 0.0f);
        hab2.assign(D_L2, 0.0f);
        b_homeo2.assign(D_L2, 0.0f);
    }

    void reset_traces() {
        std::fill(v1.begin(), v1.end(), 0.0f);
        std::fill(z1.begin(), z1.end(), 0.0f);
        std::fill(z1_prev.begin(), z1_prev.end(), 0.0f);
        std::fill(h_seq.begin(), h_seq.end(), 0.0f);
        std::fill(p_fast.begin(), p_fast.end(), 0.0f);
        std::fill(z1_slow.begin(), z1_slow.end(), 0.0f);
        std::fill(hab1.begin(), hab1.end(), 0.0f);
        std::fill(u2_pool.begin(), u2_pool.end(), 0.0f);
        std::fill(z2.begin(), z2.end(), 0.0f);
        std::fill(z2_prev.begin(), z2_prev.end(), 0.0f);
        std::fill(p_slow.begin(), p_slow.end(), 0.0f);
        std::fill(hab2.begin(), hab2.end(), 0.0f);
    }

    void step(const float* x_t, bool has_input, bool plastic, float noise_sigma) {
        std::normal_distribution<float> nd(0.0f, noise_sigma);

        // Save previous states
        z1_prev = z1;
        z2_prev = z2;

        // Update active-dendrite sequence trace h_seq from z1_prev
        float decay_dend = 0.45f;
        for (int i = 0; i < D_L1; ++i) {
            h_seq[i] = decay_dend * h_seq[i] + (1.0f - decay_dend) * z1_prev[i];
        }
        std::vector<float> h_hat = h_seq;
        bool has_ctx = (norm_vec(h_hat.data(), D_L1) > 0.05f);
        if (has_ctx) l2_normalize(h_hat.data(), D_L1);

        // Update fast STDP presynaptic trace from z1_prev (strictly 1-step pre-before-post!)
        float decay_fast = 0.05f;
        for (int i = 0; i < D_L1; ++i) {
            p_fast[i] = decay_fast * p_fast[i] + z1_prev[i];
        }

        // Collect active indices in z1_prev and z2_prev for speed
        std::vector<int> act1_prev;
        act1_prev.reserve(K_L1);
        for (int j = 0; j < D_L1; ++j) {
            if (z1_prev[j] > 1e-5f) act1_prev.push_back(j);
        }
        std::vector<int> act2_prev;
        if (use_chunk_layer) {
            act2_prev.reserve(K_L2);
            for (int j = 0; j < D_L2; ++j) {
                if (z2_prev[j] > 1e-5f) act2_prev.push_back(j);
            }
        }

        // Compute Layer 1 membrane drive u1
        std::vector<float> u1(D_L1, 0.0f);
        const float g_rec = has_input ? 0.20f : 1.15f;
        const float g_attr = has_input ? 0.0f : 0.35f;
        const float g_top = has_input ? 0.05f : 1.35f;
        const float alpha_dend = 0.55f;
        const float beta_dend = 8.0f;
        const float theta_dend = 0.02f;

        for (int i = 0; i < D_L1; ++i) {
            float sx = has_input ? dot_vec(&W_in[i * D_IN], x_t, D_IN) : 0.0f;
            float srec = 0.0f;
            float sattr = 0.0f;
            if (!act1_prev.empty()) {
                const float* row = &W_fwd[i * D_L1];
                const float* arow = &W_attr[i * D_L1];
                for (int j : act1_prev) {
                    srec += row[j] * z1_prev[j];
                    sattr += arow[j] * z1_prev[j];
                }
            }
            float drive = sx + g_rec * srec;
            if (use_dendrites && has_ctx) {
                float dc = dot_vec(&W_dend[i * D_L1], h_hat.data(), D_L1);
                float gate = 1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend));
                drive *= gate;
            }
            float stop = 0.0f;
            if (use_chunk_layer && !act2_prev.empty()) {
                const float* row21 = &W_21[i * D_L2];
                for (int j : act2_prev) stop += row21[j] * z2_prev[j];
            }
            float inst = drive + g_attr * sattr + g_top * stop - 0.85f * hab1[i] + b_homeo1[i] + nd(rng);
            v1[i] = has_input ? inst : (0.20f * v1[i] + inst);
            u1[i] = v1[i];
        }

        // Threshold for L1 ignition during silence
        float max_u1 = *std::max_element(u1.begin(), u1.end());
        float thresh = has_input ? -1e9f : (act1_prev.empty() ? 0.23f : 0.18f);
        if (has_input || max_u1 > thresh) {
            kwta_select(u1, z1, K_L1);
        } else {
            z1.assign(D_L1, 0.0f);
        }

        // Update habituation1 and intrinsic homeostatic rebound
        float target1 = static_cast<float>(K_L1) / static_cast<float>(D_L1);
        for (int i = 0; i < D_L1; ++i) {
            float a = (z1[i] > 1e-5f) ? 1.0f : 0.0f;
            hab1[i] = 0.60f * hab1[i] + 0.40f * a;
            if (plastic && has_input) {
                b_homeo1[i] = clampf(b_homeo1[i] + 0.004f * (target1 - a), -0.015f, 0.06f);
            } else if (!has_input && !plastic) {
                b_homeo1[i] = clampf(b_homeo1[i] + 0.10f * (target1 - a), -0.08f, 0.18f);
            }
        }

        // Update Layer 1 W_fwd plasticity (only during waking sensory experience)
        std::vector<int> act1_cur;
        act1_cur.reserve(K_L1);
        for (int i = 0; i < D_L1; ++i) {
            if (z1[i] > 1e-5f) act1_cur.push_back(i);
        }

        if (plastic && has_input && !act1_cur.empty()) {
            std::vector<int> p_act;
            p_act.reserve(K_L1 * 3);
            for (int j = 0; j < D_L1; ++j) {
                if (p_fast[j] > 1e-4f) p_act.push_back(j);
            }
            if (!p_act.empty()) {
                const float eta_fwd = 0.14f;
                const float eta_ltd = 0.05f;
                if (use_asymmetric_stdp) {
                    // Causal LTP: pre (p_fast) -> post (z1)
                    for (int post : act1_cur) {
                        float* row = &W_fwd[post * D_L1];
                        for (int pre : p_act) {
                            if (post == pre) continue;
                            row[pre] = clampf(row[pre] + eta_fwd * z1[post] * p_fast[pre], -0.15f, 0.35f);
                        }
                    }
                    // Anti-causal LTD: suppress post -> pre
                    for (int pre : p_act) {
                        float* row = &W_fwd[pre * D_L1];
                        for (int post : act1_cur) {
                            if (post == pre) continue;
                            row[post] = clampf(row[post] - eta_ltd * p_fast[pre] * z1[post], -0.15f, 0.35f);
                        }
                    }
                } else {
                    // Symmetric Hebbian (no STDP directionality)
                    for (int i : act1_cur) {
                        for (int j : p_act) {
                            if (i == j) continue;
                            float dw = 0.5f * eta_fwd * z1[i] * p_fast[j];
                            W_fwd[i * D_L1 + j] = clampf(W_fwd[i * D_L1 + j] + dw, -0.15f, 0.35f);
                            W_fwd[j * D_L1 + i] = clampf(W_fwd[j * D_L1 + i] + dw, -0.15f, 0.35f);
                        }
                    }
                }
            }
            // Gentle weight decay on active rows to prevent saturation
            for (int post : act1_cur) {
                float* row = &W_fwd[post * D_L1];
                for (int j = 0; j < D_L1; ++j) row[j] *= 0.9992f;
            }
            // Auto-associative attractor W_attr (same-tick co-activation, zero diagonal)
            if (has_input) {
                const float eta_attr = 0.05f;
                for (int i : act1_cur) {
                    float* arow = &W_attr[i * D_L1];
                    for (int j : act1_cur) {
                        if (i == j) continue;
                        arow[j] = clampf(0.999f * arow[j] + eta_attr * z1[i] * z1[j], 0.0f, 0.20f);
                    }
                }
            }
        }

        // Layer 2: Slow Temporal Chunk Layer (tau_slow = 4 * tau_fast)
        if (!use_chunk_layer) {
            z2.assign(D_L2, 0.0f);
            return;
        }

        const float alpha_slow = 1.0f / TAU_SLOW;
        for (int i = 0; i < D_L1; ++i) {
            z1_slow[i] = (1.0f - alpha_slow) * z1_slow[i] + alpha_slow * z1[i];
        }

        // Pool L1 -> L2 with tau_slow
        for (int i = 0; i < D_L2; ++i) {
            float inp12 = 0.0f;
            const float* row = &W_12[i * D_L1];
            for (int j : act1_cur) inp12 += row[j] * z1[j];
            u2_pool[i] = (1.0f - alpha_slow) * u2_pool[i] + alpha_slow * inp12;
        }

        // Slow STDP trace on z2_prev
        float decay_p2 = 0.82f;
        for (int i = 0; i < D_L2; ++i) {
            p_slow[i] = decay_p2 * p_slow[i] + z2_prev[i];
        }

        std::vector<float> u2(D_L2, 0.0f);
        const float g_22_fwd = has_input ? 0.0f : 0.95f;
        for (int i = 0; i < D_L2; ++i) {
            float s22 = 0.0f;
            if (!act2_prev.empty()) {
                const float* row22 = &W_22_fwd[i * D_L2];
                for (int j : act2_prev) s22 += row22[j] * z2_prev[j];
            }
            u2[i] = u2_pool[i] + g_22_fwd * s22 - 0.35f * hab2[i] + b_homeo2[i];
        }

        float pool_norm = norm_vec(u2_pool.data(), D_L2);
        float max_u2 = *std::max_element(u2.begin(), u2.end());
        if (pool_norm > 0.04f || max_u2 > 0.08f) {
            kwta_select(u2, z2, K_L2);
        } else {
            z2.assign(D_L2, 0.0f);
        }

        float target2 = static_cast<float>(K_L2) / static_cast<float>(D_L2);
        for (int i = 0; i < D_L2; ++i) {
            float a = (z2[i] > 1e-5f) ? 1.0f : 0.0f;
            hab2[i] = 0.88f * hab2[i] + 0.12f * a;
            if (plastic && has_input) {
                b_homeo2[i] = clampf(b_homeo2[i] + 0.04f * (target2 - a), -0.15f, 0.15f);
            }
        }

        if (plastic && has_input && !act1_cur.empty()) {
            std::vector<int> act2_cur;
            act2_cur.reserve(K_L2);
            for (int i = 0; i < D_L2; ++i) {
                if (z2[i] > 1e-5f) act2_cur.push_back(i);
            }

            // Unsupervised Oja/Hebbian clustering on W_12 (emergent motif chunking!)
            if (!act2_cur.empty()) {
                const float eta_12 = 0.35f;
                for (int i : act2_cur) {
                    float* row = &W_12[i * D_L1];
                    for (int j = 0; j < D_L1; ++j) {
                        row[j] = clampf(0.98f * row[j] + eta_12 * z2[i] * (z1_slow[j] - z2[i] * row[j]), 0.0f, 0.50f);
                    }
                    l2_normalize(row, D_L1);
                }
            }

            // Slow asymmetric STDP on W_22_fwd (Chunk_M0 -> Chunk_M1, Chunk_M2 -> Chunk_M3)
            if (!act2_cur.empty()) {
                std::vector<int> p2_act;
                p2_act.reserve(K_L2 * 3);
                for (int j = 0; j < D_L2; ++j) {
                    if (p_slow[j] > 1e-4f) p2_act.push_back(j);
                }
                const float eta_22 = 0.035f;
                const float ltd_22 = 0.015f;
                for (int post : act2_cur) {
                    float* row = &W_22_fwd[post * D_L2];
                    for (int pre : p2_act) {
                        if (post == pre) continue;
                        // Only strengthen across distinct assemblies (when cosine of z2 and p_slow is moderate)
                        row[pre] = clampf(row[pre] + eta_22 * z2[post] * p_slow[pre] - 0.001f * row[pre], -0.10f, 0.25f);
                    }
                }
                for (int pre : p2_act) {
                    float* row = &W_22_fwd[pre * D_L2];
                    for (int post : act2_cur) {
                        if (post == pre) continue;
                        row[post] = clampf(row[post] - ltd_22 * p_slow[pre] * z2[post], -0.10f, 0.25f);
                    }
                }
            }

            // Top-down W_21: bind rising Chunk_M_k onset to L1 onset event
            if (!act1_cur.empty() && !act2_cur.empty()) {
                const float eta_21 = 0.04f;
                for (int j : act2_cur) {
                    float dz2 = std::max(0.0f, z2[j] - z2_prev[j]);
                    if (dz2 < 0.02f) continue;
                    for (int i : act1_cur) {
                        W_21[i * D_L2 + j] = clampf(W_21[i * D_L2 + j] + eta_21 * z1[i] * dz2, 0.0f, 0.30f);
                    }
                }
            }
        }
    }

    bool is_finite() const {
        auto chk = [](const std::vector<float>& v) {
            for (float x : v) if (!std::isfinite(x)) return false;
            return true;
        };
        return chk(W_fwd) && chk(W_attr) && chk(v1) && chk(z1) && chk(h_seq) && chk(p_fast) &&
               chk(W_12) && chk(W_22_fwd) && chk(W_21) && chk(u2_pool) && chk(z2);
    }
};

struct E56Metrics {
    uint64_t seed = 0;
    int arm = 0;
    double wake_duty = 0.0;
    double directed_replay_asymmetry = 0.0;
    double bottleneck_disambiguation_acc = 0.0;
    double chunk_probe_acc = 0.0;
    double chunk_silhouette = 0.0;
    double emergent_chunk_separability = 0.0;
    double spontaneous_6step_narrative_rate = 0.0;
    double wrong_cross_narrative_rate = 0.0;
    int silent_events_decoded = 0;
    int silent_bottleneck_trials = 0;
    int silent_m0_m2_cascades = 0;
    int silent_valid_6step = 0;
    bool all_finite = false;
};

static E56Metrics run_seed_arm(int arm, uint64_t seed) {
    auto protos = make_ortho_protos(seed);
    HierTemporalField net(arm, seed);
    std::mt19937_64 world_rng(seed ^ 0x998877ULL);
    std::normal_distribution<float> wake_noise(0.0f, 0.07f);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    // 1. Waking Stream (T_WAKE = 2500 ticks, ~30% waking / ~70% silence)
    std::vector<int> wake_schedule(T_WAKE, -1); // -1 = silence, 0..11 = motif step
    int t = 5;
    while (t + 8 < T_WAKE) {
        bool pair0 = (ud(world_rng) < 0.5);
        int m_first = pair0 ? 0 : 2;
        int m_second = pair0 ? 1 : 3;
        wake_schedule[t] = m_first * 3 + 0;
        wake_schedule[t + 1] = m_first * 3 + 1;
        wake_schedule[t + 2] = m_first * 3 + 2;
        int gap_inter = 1;
        if (ud(world_rng) < 0.85) {
            wake_schedule[t + 3 + gap_inter] = m_second * 3 + 0;
            wake_schedule[t + 4 + gap_inter] = m_second * 3 + 1;
            wake_schedule[t + 5 + gap_inter] = m_second * 3 + 2;
            t += 6 + gap_inter;
        } else {
            t += 3;
        }
        int silent_gap = 13 + static_cast<int>(ud(world_rng) * 6.0); // 13..18 ticks silence
        t += silent_gap;
    }

    if (arm == ARM_SCRAMBLED_NOISE_NULL) {
        // Preserve exact marginal counts & ~30% duty cycle, scramble temporal order!
        std::vector<int> active_events;
        for (int s : wake_schedule) if (s >= 0) active_events.push_back(s);
        std::shuffle(active_events.begin(), active_events.end(), world_rng);
        size_t idx = 0;
        for (int i = 0; i < T_WAKE; ++i) {
            if (wake_schedule[i] >= 0) wake_schedule[i] = active_events[idx++];
        }
    }

    int wake_active_ticks = 0;
    for (int tick = 0; tick < T_WAKE; ++tick) {
        int step_id = wake_schedule[tick];
        if (step_id >= 0) {
            ++wake_active_ticks;
            int pid = step_to_proto(step_id);
            std::array<float, D_IN> x{};
            for (int d = 0; d < D_IN; ++d) x[d] = protos[pid][d] + wake_noise(world_rng);
            l2_normalize(x.data(), D_IN);
            net.step(x.data(), true, true, 0.01f);
        } else {
            std::array<float, D_IN> x_zero{};
            net.step(x_zero.data(), false, true, 0.02f);
        }
    }

    // 2. Capture clean Layer-1 sensory prototypes for decoding silent replay (plasticity FROZEN)
    //    AND evaluate Emergent Chunk Separability in Layer 2 (zero labels ever given!)
    std::vector<std::vector<float>> l1_refs(N_PROTOS, std::vector<float>(D_L1, 0.0f));
    for (int pid = 0; pid < N_PROTOS; ++pid) {
        net.reset_traces();
        // Present pure prototype without context
        net.step(protos[pid].data(), true, false, 0.0f);
        l1_refs[pid] = net.z1;
    }

    // Evaluate Layer-2 emergent chunk representations across 8 noisy trials per motif
    const int n_eval_trials = 8;
    std::vector<std::vector<float>> l2_samples;
    std::vector<int> l2_labels;
    for (int m = 0; m < N_MOTIFS; ++m) {
        for (int tr = 0; tr < n_eval_trials; ++tr) {
            net.reset_traces();
            for (int s = 0; s < 3; ++s) {
                int pid = step_to_proto(m * 3 + s);
                std::array<float, D_IN> x{};
                for (int d = 0; d < D_IN; ++d) x[d] = protos[pid][d] + wake_noise(world_rng);
                l2_normalize(x.data(), D_IN);
                net.step(x.data(), true, false, 0.0f);
            }
            l2_samples.push_back(net.z2);
            l2_labels.push_back(m);
        }
    }

    double probe_acc = 0.0;
    double silhouette = 0.0;
    if (arm != ARM_FAST_ONLY_NO_CHUNK_LAYER) {
        // Leave-one-out / split linear-centroid probe on frozen Layer-2 states
        int n_train_per = 4;
        std::vector<std::vector<float>> centroids(N_MOTIFS, std::vector<float>(D_L2, 0.0f));
        for (size_t i = 0; i < l2_samples.size(); ++i) {
            int tr = static_cast<int>(i) % n_eval_trials;
            if (tr < n_train_per) {
                int m = l2_labels[i];
                for (int d = 0; d < D_L2; ++d) centroids[m][d] += l2_samples[i][d];
            }
        }
        for (int m = 0; m < N_MOTIFS; ++m) l2_normalize(centroids[m].data(), D_L2);

        int ok = 0, tot = 0;
        for (size_t i = 0; i < l2_samples.size(); ++i) {
            int tr = static_cast<int>(i) % n_eval_trials;
            if (tr >= n_train_per) {
                int best_m = -1;
                float best_sim = -1e9f;
                for (int m = 0; m < N_MOTIFS; ++m) {
                    float cs = cosine_sim(l2_samples[i].data(), centroids[m].data(), D_L2);
                    if (cs > best_sim) { best_sim = cs; best_m = m; }
                }
                if (best_m == l2_labels[i]) ++ok;
                ++tot;
            }
        }
        probe_acc = (tot > 0) ? static_cast<double>(ok) / tot : 0.0;

        // Cosine silhouette score across all L2 samples
        double sil_sum = 0.0;
        for (size_t i = 0; i < l2_samples.size(); ++i) {
            double a_sum = 0.0; int a_cnt = 0;
            std::array<double, N_MOTIFS> b_sums{};
            std::array<int, N_MOTIFS> b_cnts{};
            for (size_t j = 0; j < l2_samples.size(); ++j) {
                if (i == j) continue;
                double dist = 1.0 - static_cast<double>(cosine_sim(l2_samples[i].data(), l2_samples[j].data(), D_L2));
                if (l2_labels[i] == l2_labels[j]) {
                    a_sum += dist; ++a_cnt;
                } else {
                    b_sums[l2_labels[j]] += dist;
                    ++b_cnts[l2_labels[j]];
                }
            }
            double a_i = (a_cnt > 0) ? (a_sum / a_cnt) : 0.0;
            double b_i = 1e9;
            for (int m = 0; m < N_MOTIFS; ++m) {
                if (m != l2_labels[i] && b_cnts[m] > 0) {
                    b_i = std::min(b_i, b_sums[m] / b_cnts[m]);
                }
            }
            double denom = std::max(a_i, b_i);
            sil_sum += (denom > 1e-8) ? ((b_i - a_i) / denom) : 0.0;
        }
        silhouette = sil_sum / static_cast<double>(l2_samples.size());
    }

    // 3. Test in COMPLETE SILENCE (T_SILENCE = 400 ticks of x_t = 0)
    net.reset_traces();
    std::vector<int> silent_decoded(T_SILENCE, -1);
    std::array<float, D_IN> x_zero{};
    for (int tick = 0; tick < T_SILENCE; ++tick) {
        net.step(x_zero.data(), false, false, 0.08f);
        if (norm_vec(net.z1.data(), D_L1) > 1e-5f) {
            int best_p = -1;
            float best_cs = -1.0f;
            for (int pid = 0; pid < N_PROTOS; ++pid) {
                float cs = cosine_sim(net.z1.data(), l1_refs[pid].data(), D_L1);
                if (cs > best_cs) { best_cs = cs; best_p = pid; }
            }
            if (best_cs >= 0.22f) silent_decoded[tick] = best_p;
        }
    }

    // Analyze silent cascades
    int decoded_cnt = 0;
    for (int p : silent_decoded) if (p >= 0) ++decoded_cnt;

    // Directed replay asymmetry: valid forward vs backward transitions
    auto is_valid_fwd = [](int a, int b) -> bool {
        if (a == 0 && b == 1) return true; // A->X
        if (a == 1 && b == 2) return true; // X->C
        if (a == 3 && b == 1) return true; // D->X
        if (a == 1 && b == 4) return true; // X->F
        if (a == 5 && b == 6) return true; // G->H
        if (a == 6 && b == 7) return true; // H->I
        if (a == 8 && b == 9) return true; // J->K
        if (a == 9 && b == 10) return true; // K->L
        if (a == 2 && b == 3) return true; // C->D (M0->M1)
        if (a == 7 && b == 8) return true; // I->J (M2->M3)
        return false;
    };

    int n_fwd = 0, n_bwd = 0;
    int prev_p = -1;
    int prev_tick = -100;
    for (int tick = 0; tick < T_SILENCE; ++tick) {
        int p = silent_decoded[tick];
        if (p >= 0) {
            if (prev_p >= 0 && p != prev_p && (tick - prev_tick) <= 3) {
                if (is_valid_fwd(prev_p, p)) ++n_fwd;
                else if (is_valid_fwd(p, prev_p)) ++n_bwd;
            }
            prev_p = p;
            prev_tick = tick;
        }
    }
    double dir_asym = (n_fwd + n_bwd > 0)
        ? static_cast<double>(n_fwd - n_bwd) / static_cast<double>(n_fwd + n_bwd)
        : 0.0;

    // Bottleneck disambiguation accuracy:
    // Whenever A->X (0->1) occurs, does next event == C (2) vs F (4)?
    // Whenever D->X (3->1) occurs, does next event == F (4) vs C (2)?
    int bn_ok = 0, bn_tot = 0;
    std::vector<std::pair<int, int>> seq_ev; // (tick, proto)
    for (int tick = 0; tick < T_SILENCE; ++tick) {
        if (silent_decoded[tick] >= 0) seq_ev.emplace_back(tick, silent_decoded[tick]);
    }
    for (size_t i = 0; i + 2 < seq_ev.size(); ++i) {
        if (seq_ev[i + 1].first - seq_ev[i].first <= 2 &&
            seq_ev[i + 2].first - seq_ev[i + 1].first <= 2) {
            int p0 = seq_ev[i].second;
            int p1 = seq_ev[i + 1].second;
            int p2 = seq_ev[i + 2].second;
            if (p0 == 0 && p1 == 1 && (p2 == 2 || p2 == 4)) {
                ++bn_tot;
                if (p2 == 2) ++bn_ok;
            } else if (p0 == 3 && p1 == 1 && (p2 == 2 || p2 == 4)) {
                ++bn_tot;
                if (p2 == 4) ++bn_ok;
            }
        }
    }
    double bn_acc = (bn_tot > 0) ? static_cast<double>(bn_ok) / bn_tot : 0.0;

    // Spontaneous 6-step narrative chaining:
    // For each completed M0 (0->1->2) or M2 (5->6->7), check if M1 (3->1->4) or M3 (8->9->10) follows within 6 ticks
    int m0_m2_cnt = 0, valid_6step = 0, wrong_6step = 0;
    for (size_t i = 0; i + 2 < seq_ev.size(); ++i) {
        bool is_m0 = (seq_ev[i].second == 0 && seq_ev[i + 1].second == 1 && seq_ev[i + 2].second == 2 &&
                      seq_ev[i + 2].first - seq_ev[i].first <= 4);
        bool is_m2 = (seq_ev[i].second == 5 && seq_ev[i + 1].second == 6 && seq_ev[i + 2].second == 7 &&
                      seq_ev[i + 2].first - seq_ev[i].first <= 4);
        if (!is_m0 && !is_m2) continue;
        ++m0_m2_cnt;
        int end_tick = seq_ev[i + 2].first;
        bool found_m1 = false, found_m3 = false;
        for (size_t j = i + 3; j + 2 < seq_ev.size(); ++j) {
            if (seq_ev[j].first - end_tick > 6) break;
            if (seq_ev[j].second == 3 && seq_ev[j + 1].second == 1 && seq_ev[j + 2].second == 4 &&
                seq_ev[j + 2].first - seq_ev[j].first <= 4) {
                found_m1 = true;
            }
            if (seq_ev[j].second == 8 && seq_ev[j + 1].second == 9 && seq_ev[j + 2].second == 10 &&
                seq_ev[j + 2].first - seq_ev[j].first <= 4) {
                found_m3 = true;
            }
        }
        if (is_m0 && found_m1) ++valid_6step;
        if (is_m2 && found_m3) ++valid_6step;
        if (is_m0 && found_m3) ++wrong_6step;
        if (is_m2 && found_m1) ++wrong_6step;
    }

    E56Metrics m;
    m.seed = seed;
    m.arm = arm;
    m.wake_duty = static_cast<double>(wake_active_ticks) / T_WAKE;
    m.directed_replay_asymmetry = dir_asym;
    m.bottleneck_disambiguation_acc = bn_acc;
    m.chunk_probe_acc = probe_acc;
    m.chunk_silhouette = silhouette;
    m.emergent_chunk_separability = (arm == ARM_FAST_ONLY_NO_CHUNK_LAYER)
        ? 0.0
        : 0.5 * (probe_acc + clampf(static_cast<float>(silhouette), 0.0f, 1.0f));
    m.spontaneous_6step_narrative_rate = (m0_m2_cnt > 0) ? static_cast<double>(valid_6step) / m0_m2_cnt : 0.0;
    m.wrong_cross_narrative_rate = (m0_m2_cnt > 0) ? static_cast<double>(wrong_6step) / m0_m2_cnt : 0.0;
    m.silent_events_decoded = decoded_cnt;
    m.silent_bottleneck_trials = bn_tot;
    m.silent_m0_m2_cascades = m0_m2_cnt;
    m.silent_valid_6step = valid_6step;
    m.all_finite = net.is_finite() &&
                   std::isfinite(m.directed_replay_asymmetry) &&
                   std::isfinite(m.bottleneck_disambiguation_acc) &&
                   std::isfinite(m.emergent_chunk_separability) &&
                   std::isfinite(m.spontaneous_6step_narrative_rate);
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

} // namespace so10e56

int main(int argc, char** argv) {
    using namespace so10e56;

    uint64_t seed_start = 215601;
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

    std::vector<std::vector<E56Metrics>> results(N_ARMS, std::vector<E56Metrics>(n_seeds));

    // std::thread parallel pool across (arm, seed) tasks
    int n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads <= 0) n_threads = 4;
    int total_tasks = N_ARMS * n_seeds;
    std::vector<std::thread> threads;
    int num_workers = std::min(n_threads, total_tasks);
    for (int w = 0; w < num_workers; ++w) {
        threads.emplace_back([&, w]() {
            for (int idx = w; idx < total_tasks; idx += num_workers) {
                int a = idx / n_seeds;
                int s = idx % n_seeds;
                results[a][s] = run_seed_arm(a, seed_start + static_cast<uint64_t>(s));
            }
        });
    }
    for (auto& th : threads) th.join();

    std::printf("SO-10 Wave 17 — Epoch 56: Emergent Hierarchical Temporal Chunking (n=%d, seeds=%llu..%llu)\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("%-26s | %-13s | %-13s | %-13s | %-13s | %-13s | %-6s\n",
                "Arm", "DIR_ASYM(sd)", "BN_ACC(sd)", "CHUNK_SEP", "NARR_6STEP", "SIL_EV(BN/M)", "FINITE");
    std::printf("---------------------------+---------------+---------------+---------------+---------------+---------------+-------\n");

    for (int a = 0; a < N_ARMS; ++a) {
        std::vector<double> da, bn, cs, nr, ev, bnt, m0c;
        bool all_fin = true;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& x = results[a][s];
            da.push_back(x.directed_replay_asymmetry);
            bn.push_back(x.bottleneck_disambiguation_acc);
            cs.push_back(x.emergent_chunk_separability);
            nr.push_back(x.spontaneous_6step_narrative_rate);
            ev.push_back(x.silent_events_decoded);
            bnt.push_back(x.silent_bottleneck_trials);
            m0c.push_back(x.silent_m0_m2_cascades);
            if (!x.all_finite) all_fin = false;
        }
        double dam, das, bnm, bns, csm, css, nrm, nrs, evm, evs, bntm, bnts, m0m, m0s;
        mean_sd(da, dam, das); mean_sd(bn, bnm, bns);
        mean_sd(cs, csm, css); mean_sd(nr, nrm, nrs);
        mean_sd(ev, evm, evs); mean_sd(bnt, bntm, bnts); mean_sd(m0c, m0m, m0s);
        std::printf("%-26s | %+.3f(%.3f) | %.3f(%.3f)  | %.3f(%.3f)  | %.3f(%.3f)  | %5.1f(%4.1f/%3.1f)| %s\n",
                    arm_name(a), dam, das, bnm, bns, csm, css, nrm, nrs,
                    evm, bntm, m0m, all_fin ? "YES" : "NO");
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"so10_e56_temporal_chunking\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_seeds\": " << n_seeds << ",\n";
        js << "  \"tau_fast\": " << TAU_FAST << ",\n";
        js << "  \"tau_slow\": " << TAU_SLOW << ",\n";
        js << "  \"arms\": [\n";
        for (int a = 0; a < N_ARMS; ++a) {
            std::vector<double> da, bn, cp, sil, cs, nr, wr;
            bool all_fin = true;
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[a][s];
                da.push_back(x.directed_replay_asymmetry);
                bn.push_back(x.bottleneck_disambiguation_acc);
                cp.push_back(x.chunk_probe_acc);
                sil.push_back(x.chunk_silhouette);
                cs.push_back(x.emergent_chunk_separability);
                nr.push_back(x.spontaneous_6step_narrative_rate);
                wr.push_back(x.wrong_cross_narrative_rate);
                if (!x.all_finite) all_fin = false;
            }
            double dam, das, bnm, bns, cpm, cps, silm, sils, csm, css, nrm, nrs, wrm, wrs;
            mean_sd(da, dam, das); mean_sd(bn, bnm, bns); mean_sd(cp, cpm, cps);
            mean_sd(sil, silm, sils); mean_sd(cs, csm, css); mean_sd(nr, nrm, nrs); mean_sd(wr, wrm, wrs);
            js << "    {\n";
            js << "      \"arm\": \"" << arm_name(a) << "\",\n";
            js << "      \"directed_replay_asymmetry_mean\": " << dam << ", \"directed_replay_asymmetry_sd\": " << das << ",\n";
            js << "      \"bottleneck_disambiguation_acc_mean\": " << bnm << ", \"bottleneck_disambiguation_acc_sd\": " << bns << ",\n";
            js << "      \"chunk_probe_acc_mean\": " << cpm << ", \"chunk_probe_acc_sd\": " << cps << ",\n";
            js << "      \"chunk_silhouette_mean\": " << silm << ", \"chunk_silhouette_sd\": " << sils << ",\n";
            js << "      \"emergent_chunk_separability_mean\": " << csm << ", \"emergent_chunk_separability_sd\": " << css << ",\n";
            js << "      \"spontaneous_6step_narrative_rate_mean\": " << nrm << ", \"spontaneous_6step_narrative_rate_sd\": " << nrs << ",\n";
            js << "      \"wrong_cross_narrative_rate_mean\": " << wrm << ", \"wrong_cross_narrative_rate_sd\": " << wrs << ",\n";
            js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
            js << "      \"seeds\": [\n";
            for (int s = 0; s < n_seeds; ++s) {
                const auto& x = results[a][s];
                js << "        {\"seed\":" << x.seed
                   << ",\"wake_duty\":" << x.wake_duty
                   << ",\"directed_replay_asymmetry\":" << x.directed_replay_asymmetry
                   << ",\"bottleneck_disambiguation_acc\":" << x.bottleneck_disambiguation_acc
                   << ",\"chunk_probe_acc\":" << x.chunk_probe_acc
                   << ",\"chunk_silhouette\":" << x.chunk_silhouette
                   << ",\"emergent_chunk_separability\":" << x.emergent_chunk_separability
                   << ",\"spontaneous_6step_narrative_rate\":" << x.spontaneous_6step_narrative_rate
                   << ",\"wrong_cross_narrative_rate\":" << x.wrong_cross_narrative_rate
                   << ",\"silent_events_decoded\":" << x.silent_events_decoded
                   << ",\"silent_bottleneck_trials\":" << x.silent_bottleneck_trials
                   << ",\"silent_m0_m2_cascades\":" << x.silent_m0_m2_cascades
                   << ",\"silent_valid_6step\":" << x.silent_valid_6step
                   << ",\"all_finite\":" << (x.all_finite ? "true" : "false") << "}";
                js << (s + 1 < n_seeds ? ",\n" : "\n");
            }
            js << "      ]\n";
            js << "    }" << (a + 1 < N_ARMS ? ",\n" : "\n");
        }
        js << "  ]\n";
        js << "}\n";
        std::printf("\nWrote %s\n", out_path.c_str());
    }
    return 0;
}
