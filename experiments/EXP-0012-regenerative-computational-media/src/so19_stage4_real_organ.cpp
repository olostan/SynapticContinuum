// SO-19 Stage 4: Real Cached Vision-Organ Activation Stream Bridge (Goal 6 + Goal 3)
//
// Evaluates morphogenetic substrates (MGPG_V2, MGPG_V1, TCAM, HTLF) vs strong
// baselines (BASE_VANILLA_GNG_PRED, BASE_FIXED_BILINEAR, BASE_FLAT_KNN, BASE_GRU_ONLINE)
// on REAL unseen natural photographs processed through frozen DINOv2-ViT-S/14 +
// disjoint unsupervised PCA-24 (/tmp/so19_real_vision_organ_pack.bin).
//
// Compile on M5 Pro:
//   clang++ -std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off \
//     -Wall -Wextra -Wno-unused-parameter -pthread \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src \
//     experiments/EXP-0012-regenerative-computational-media/src/so19_stage4_real_organ.cpp \
//     -o experiments/EXP-0012-regenerative-computational-media/build/so19_stage4_real_organ

#include "so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so19_stage4 {

using namespace so19;

template <int N>
inline float dist2(const std::array<float, N>& a, const std::array<float, N>& b) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

// ============================================================================
// Real Cached Vision-Organ Binary Feature Pack Loader ("SO19RVP1")
// ============================================================================
struct RealVisionPack {
    uint32_t n_classes = 0;
    uint32_t n_train = 0;
    uint32_t n_test = 0;
    uint32_t d_obs = 0;
    uint32_t d_raw = 0;
    float explained_var_ratio = 0.0f;
    std::vector<std::array<float, D_OBS>> pca_feats; // [cls * (n_train + n_test) + idx]

    const std::array<float, D_OBS>& get_train(uint32_t cls, uint32_t idx) const {
        return pca_feats[static_cast<size_t>(cls) * (n_train + n_test) + idx];
    }

    const std::array<float, D_OBS>& get_test(uint32_t cls, uint32_t idx) const {
        return pca_feats[static_cast<size_t>(cls) * (n_train + n_test) + n_train + idx];
    }
};

inline RealVisionPack load_real_vision_pack(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open real vision pack: " + path);
    }
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "SO19RVP1", 8) != 0) {
        throw std::runtime_error("Invalid SO19RVP1 magic header in " + path);
    }
    uint32_t ver = 0, reserved = 0;
    RealVisionPack pk{};
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    ifs.read(reinterpret_cast<char*>(&pk.n_classes), 4);
    ifs.read(reinterpret_cast<char*>(&pk.n_train), 4);
    ifs.read(reinterpret_cast<char*>(&pk.n_test), 4);
    ifs.read(reinterpret_cast<char*>(&pk.d_obs), 4);
    ifs.read(reinterpret_cast<char*>(&pk.d_raw), 4);
    ifs.read(reinterpret_cast<char*>(&pk.explained_var_ratio), 4);
    ifs.read(reinterpret_cast<char*>(&reserved), 4);

    if (ver != 1 || pk.d_obs != static_cast<uint32_t>(D_OBS) || pk.n_classes < 16 ||
        pk.n_train < 20 || pk.n_test < 10) {
        throw std::runtime_error("Incompatible real vision pack geometry");
    }

    size_t total_imgs = static_cast<size_t>(pk.n_classes) * (pk.n_train + pk.n_test);
    pk.pca_feats.resize(total_imgs);
    ifs.read(reinterpret_cast<char*>(pk.pca_feats.data()),
             static_cast<std::streamsize>(total_imgs * sizeof(std::array<float, D_OBS>)));
    if (!ifs) {
        throw std::runtime_error("Truncated PCA feature payload in " + path);
    }
    return pk;
}

// ============================================================================
// RealOrganWorld: Real Photos + Continuous Contextual Outcomes
// Strict epistemic boundary: AgentInput NEVER exposes class IDs, splits, or flags.
// ============================================================================
class RealOrganWorld {
public:
    static constexpr int N_SEEN = 8;        // classes 0..7
    static constexpr int N_COMP_NOVEL = 4;  // classes 8..11
    static constexpr int N_ENTITIES = 12;   // 0..11
    static constexpr int RARE_CLS = 12;     // turtle
    static constexpr int NOISE_CLS_0 = 13;  // oak_tree, bicycle, tractor (13..15)
    static constexpr int N_CTXS = 6;
    static constexpr int N_LATENT = 4;

    const RealVisionPack& pack;
    Rng rng;
    uint64_t tick = 0;
    bool reversal_active = false;
    int reversed_ctx = 1;

    std::array<std::array<float, D_OBS>, N_LATENT> P_lat{};
    std::array<std::array<float, N_LATENT>, N_ENTITIES> entity_factors{};
    std::array<std::array<float, D_CTX>, N_CTXS> ctx_vecs{};
    std::array<std::array<std::array<float, N_LATENT>, D_OUT>, N_CTXS> W_ctx{};
    std::array<std::array<float, D_OUT>, N_CTXS> b_ctx{};

    std::array<float, D_CTX> rare_ctx_cue{};
    std::array<float, D_OUT> rare_outcome{};

    RealOrganWorld(const RealVisionPack& pk, uint64_t seed)
        : pack(pk), rng(seed) {
        init_world();
    }

    void init_world() {
        // 1. Orthogonalized 4-D latent projection over D_OBS visual features
        for (int f = 0; f < N_LATENT; ++f) {
            for (int d = 0; d < D_OBS; ++d) P_lat[f][d] = rng.normal(0.0f, 1.0f);
            for (int prev = 0; prev < f; ++prev) {
                float pr = dot<D_OBS>(P_lat[f], P_lat[prev]);
                for (int d = 0; d < D_OBS; ++d) P_lat[f][d] -= pr * P_lat[prev][d];
            }
            normalize_inplace<D_OBS>(P_lat[f]);
        }

        // 2. Compute category latent factors strictly from TRAINING photos of each class
        for (int e = 0; e < N_ENTITIES; ++e) {
            std::array<float, D_OBS> mu{};
            for (uint32_t i = 0; i < pack.n_train; ++i) {
                const auto& ph = pack.get_train(static_cast<uint32_t>(e), i);
                for (int d = 0; d < D_OBS; ++d) mu[d] += ph[d];
            }
            normalize_inplace<D_OBS>(mu);
            for (int f = 0; f < N_LATENT; ++f) {
                entity_factors[e][f] = 2.0f * dot<D_OBS>(P_lat[f], mu);
            }
        }

        // 3. Orthogonalized continuous context vectors
        for (int c = 0; c < N_CTXS; ++c) {
            for (int d = 0; d < D_CTX; ++d) ctx_vecs[c][d] = rng.normal(0.0f, 1.0f);
            for (int prev = 0; prev < c; ++prev) {
                float pr = dot<D_CTX>(ctx_vecs[c], ctx_vecs[prev]);
                for (int d = 0; d < D_CTX; ++d) ctx_vecs[c][d] -= pr * ctx_vecs[prev][d];
            }
            normalize_inplace<D_CTX>(ctx_vecs[c]);
        }

        // 4. Context-conditional bilinear outcome operators
        for (int c = 0; c < N_CTXS; ++c) {
            for (int o = 0; o < D_OUT; ++o) {
                b_ctx[c][o] = 0.25f * rng.normal(0.0f, 1.0f);
                for (int f = 0; f < N_LATENT; ++f) {
                    W_ctx[c][o][f] = 0.90f * rng.normal(0.0f, 1.0f);
                }
            }
        }

        // 5. Rare visual exception (RARE_CLS=12 paired with context near ctx_vecs[0], orthogonal/opposite outcome)
        for (int d = 0; d < D_CTX; ++d) {
            rare_ctx_cue[d] = 0.90f * ctx_vecs[0][d] + 0.43f * rng.normal(0.0f, 0.25f);
        }
        normalize_inplace<D_CTX>(rare_ctx_cue);
        auto ref_y = compute_outcome(0, 0, false);
        for (int o = 0; o < D_OUT; ++o) {
            rare_outcome[o] = -0.85f * ref_y[o] + 0.50f * rng.normal(0.0f, 1.0f);
        }
        normalize_inplace<D_OUT>(rare_outcome);
    }

    std::array<float, D_OUT> compute_outcome(int e, int c, bool apply_rev) const {
        std::array<float, D_OUT> y{};
        float sign = (apply_rev && reversal_active && c == reversed_ctx) ? -1.0f : 1.0f;
        for (int o = 0; o < D_OUT; ++o) {
            float acc = b_ctx[c][o];
            for (int f = 0; f < N_LATENT; ++f) {
                acc += W_ctx[c][o][f] * entity_factors[e][f];
            }
            y[o] = sign * std::tanh(acc);
        }
        normalize_inplace<D_OUT>(y);
        return y;
    }

    std::array<float, D_CTX> noisy_ctx(const std::array<float, D_CTX>& base, float sigma = 0.04f) {
        std::array<float, D_CTX> out{};
        for (int d = 0; d < D_CTX; ++d) out[d] = base[d] + rng.normal(0.0f, sigma);
        normalize_inplace<D_CTX>(out);
        return out;
    }

    WorldStep step_conditional(int e, int c, bool use_test_photo, int forced_photo_idx = -1,
                               TrialKind kind = TrialKind::CONDITIONAL_SEEN, bool heldout = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t pidx = 0;
        if (use_test_photo) {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_test)));
            st.input.x_obs = pack.get_test(static_cast<uint32_t>(e), pidx);
        } else {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
            st.input.x_obs = pack.get_train(static_cast<uint32_t>(e), pidx);
        }
        st.input.c_obs = noisy_ctx(ctx_vecs[c], 0.04f);
        st.input.has_consequence = !heldout;
        st.input.y_obs = compute_outcome(e, c, true);
        st.input.consequence_mag = heldout ? 0.0f : 1.0f;

        st.truth.kind = kind;
        st.truth.entity_id = e;
        st.truth.ctx_id = c;
        st.truth.is_heldout = heldout;
        st.truth.y_true_1 = st.input.y_obs;
        st.truth.true_p_mode1 = 1.0f;
        return st;
    }

    WorldStep step_ambiguous(int e, bool use_test_photo, int forced_photo_idx = -1, bool deliver_outcome = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t pidx = 0;
        if (use_test_photo) {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_test)));
            st.input.x_obs = pack.get_test(static_cast<uint32_t>(e), pidx);
        } else {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
            st.input.x_obs = pack.get_train(static_cast<uint32_t>(e), pidx);
        }
        st.input.c_obs.fill(0.0f);
        auto y0 = compute_outcome(e, 0, true);
        auto y1 = compute_outcome(e, 1, true);
        int chosen = rng.randint(0, 2);
        st.input.has_consequence = deliver_outcome;
        st.input.y_obs = (chosen == 0) ? y0 : y1;
        st.input.consequence_mag = deliver_outcome ? 1.0f : 0.0f;

        st.truth.kind = TrialKind::AMBIGUOUS_ABSENT_CTX;
        st.truth.entity_id = e;
        st.truth.ctx_id = -1;
        st.truth.is_bimodal = true;
        st.truth.y_true_1 = y0;
        st.truth.y_true_2 = y1;
        st.truth.true_p_mode1 = 0.5f;
        return st;
    }

    WorldStep step_rare_exception(bool use_test_photo, int forced_photo_idx = -1, bool heldout = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t pidx = 0;
        if (use_test_photo) {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_test)));
            st.input.x_obs = pack.get_test(RARE_CLS, pidx);
        } else {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
            st.input.x_obs = pack.get_train(RARE_CLS, pidx);
        }
        st.input.c_obs = noisy_ctx(rare_ctx_cue, 0.03f);
        st.input.has_consequence = !heldout;
        st.input.y_obs = rare_outcome;
        st.input.consequence_mag = heldout ? 0.0f : 4.0f;

        st.truth.kind = TrialKind::RARE_EXCEPTION;
        st.truth.entity_id = RARE_CLS;
        st.truth.ctx_id = 0;
        st.truth.is_rare = true;
        st.truth.is_heldout = heldout;
        st.truth.y_true_1 = rare_outcome;
        st.truth.true_p_mode1 = 0.03f;
        return st;
    }

    // Real-photo irreducible noise distractor: structured visual photos (classes 13..15)
    // paired with random context and completely irreducible random consequences!
    WorldStep step_noise_distractor() {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t cls = static_cast<uint32_t>(NOISE_CLS_0 + rng.randint(0, 3));
        uint32_t pidx = static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
        st.input.x_obs = pack.get_train(cls, pidx);
        for (int d = 0; d < D_CTX; ++d) st.input.c_obs[d] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_CTX>(st.input.c_obs);
        st.input.has_consequence = true;
        for (int o = 0; o < D_OUT; ++o) st.input.y_obs[o] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_OUT>(st.input.y_obs);
        st.input.consequence_mag = 0.5f;

        st.truth.kind = TrialKind::NOISE_DISTRACTOR;
        st.truth.y_true_1 = st.input.y_obs;
        return st;
    }
};

// ============================================================================
// Running Empirical Consequence Z-Score Tracker & Replay Transition
// ============================================================================
struct ConseqZTracker {
    uint64_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void observe(float mag) {
        ++count;
        double d = static_cast<double>(mag) - mean;
        mean += d / static_cast<double>(count);
        double d2 = static_cast<double>(mag) - mean;
        m2 += d * d2;
    }

    float z_score(float mag) const {
        if (count < 2) return 0.0f;
        double var = m2 / static_cast<double>(count - 1);
        double sd = std::sqrt(std::max(var, 1e-6));
        return static_cast<float>((static_cast<double>(mag) - mean) / sd);
    }

    float priority_from(float expected_mag, float surprise) const {
        if (count < 2) {
            return clampf(sigmoidf(0.5f * surprise), 0.001f, 0.999f);
        }
        float z = z_score(expected_mag);
        return clampf(sigmoidf(0.85f * z + 1.25f * surprise - 0.85f), 0.001f, 0.999f);
    }
};

struct ReplayTransition {
    std::array<float, D_OBS> x{};
    std::array<float, D_CTX> c{};
    std::array<float, D_OUT> y{};
    float mag = 1.0f;
    float err = 0.0f;
    uint64_t tick = 0;
    bool c_present = false;
};

// ============================================================================
// Slow Consolidated Factorized Bilinear Manifold (Linear & Tanh variants, Adam)
// ============================================================================
template <int R, bool UseTanh>
struct SlowBilinearManifoldBase {
    static constexpr int RANK = R;
    std::array<std::array<float, D_OBS>, R> V{};
    std::array<float, R> b_v{};
    std::array<std::array<float, D_CTX>, R> W{};
    std::array<std::array<float, R>, D_OUT> U{};
    std::array<float, D_OUT> b{};

    std::array<std::array<float, D_OBS>, R> mV{}, vV{};
    std::array<float, R> mbv{}, vbv{};
    std::array<std::array<float, D_CTX>, R> mW{}, vW{};
    std::array<std::array<float, R>, D_OUT> mU{}, vU{};
    std::array<float, D_OUT> mb{}, vb{};
    uint64_t adam_t = 0;

    void init(Rng& rng) {
        adam_t = 0;
        float sv = 1.0f / std::sqrt(static_cast<float>(D_OBS));
        float sw = 1.0f / std::sqrt(static_cast<float>(D_CTX));
        float su = 1.0f / std::sqrt(static_cast<float>(R));
        for (int r = 0; r < R; ++r) {
            b_v[r] = 0.25f;
            mbv[r] = vbv[r] = 0.0f;
            for (int i = 0; i < D_OBS; ++i) {
                V[r][i] = rng.normal(0.0f, sv);
                mV[r][i] = vV[r][i] = 0.0f;
            }
            for (int i = 0; i < D_CTX; ++i) {
                W[r][i] = rng.normal(0.0f, sw);
                mW[r][i] = vW[r][i] = 0.0f;
            }
        }
        for (int o = 0; o < D_OUT; ++o) {
            b[o] = 0.0f;
            mb[o] = vb[o] = 0.0f;
            for (int r = 0; r < R; ++r) {
                U[o][r] = rng.normal(0.0f, su);
                mU[o][r] = vU[o][r] = 0.0f;
            }
        }
    }

    std::array<float, D_OUT> predict(const std::array<float, D_OBS>& x,
                                     const std::array<float, D_CTX>& c,
                                     double* ops = nullptr) const {
        std::array<float, R> z{};
        for (int r = 0; r < R; ++r) {
            float ax = b_v[r];
            for (int i = 0; i < D_OBS; ++i) ax += V[r][i] * x[i];
            float ac = 0.0f;
            for (int i = 0; i < D_CTX; ++i) ac += W[r][i] * c[i];
            z[r] = ax * ac;
        }
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float ay = b[o];
            for (int r = 0; r < R; ++r) ay += U[o][r] * z[r];
            y[o] = UseTanh ? std::tanh(ay) : ay;
        }
        if (ops) *ops += static_cast<double>(R * (D_OBS + D_CTX + 1 + D_OUT));
        return y;
    }

    static inline void adam_upd(float& p, float& m, float& v, float g,
                                float lr, float b1_corr, float b2_corr, float wd) {
        g += wd * p;
        m = 0.9f * m + 0.1f * g;
        v = 0.999f * v + 0.001f * g * g;
        p -= lr * (m / b1_corr) / (std::sqrt(v / b2_corr) + 1e-8f);
    }

    void update(const std::array<float, D_OBS>& x,
                const std::array<float, D_CTX>& c,
                const std::array<float, D_OUT>& y_target,
                float lr, float wd = 1e-4f, double* ops = nullptr) {
        std::array<float, R> hx{}, hc{}, z{};
        for (int r = 0; r < R; ++r) {
            float ax = b_v[r];
            for (int i = 0; i < D_OBS; ++i) ax += V[r][i] * x[i];
            hx[r] = ax;
            float ac = 0.0f;
            for (int i = 0; i < D_CTX; ++i) ac += W[r][i] * c[i];
            hc[r] = ac;
            z[r] = ax * ac;
        }
        std::array<float, D_OUT> err{};
        for (int o = 0; o < D_OUT; ++o) {
            float ay = b[o];
            for (int r = 0; r < R; ++r) ay += U[o][r] * z[r];
            if constexpr (UseTanh) {
                float yt = std::tanh(ay);
                err[o] = (yt - y_target[o]) * (1.0f - yt * yt);
            } else {
                err[o] = ay - y_target[o];
            }
        }
        std::array<float, R> dhx{}, dhc{};
        for (int r = 0; r < R; ++r) {
            float g = 0.0f;
            for (int o = 0; o < D_OUT; ++o) g += U[o][r] * err[o];
            dhx[r] = g * hc[r];
            dhc[r] = g * hx[r];
        }
        float gnorm2 = 0.0f;
        for (int o = 0; o < D_OUT; ++o) {
            gnorm2 += err[o] * err[o];
            for (int r = 0; r < R; ++r) gnorm2 += (err[o] * z[r]) * (err[o] * z[r]);
        }
        for (int r = 0; r < R; ++r) {
            gnorm2 += dhx[r] * dhx[r];
            for (int i = 0; i < D_OBS; ++i) gnorm2 += (dhx[r] * x[i]) * (dhx[r] * x[i]);
            for (int i = 0; i < D_CTX; ++i) gnorm2 += (dhc[r] * c[i]) * (dhc[r] * c[i]);
        }
        float scale = 1.0f;
        float gnorm = std::sqrt(gnorm2);
        if (gnorm > 5.0f) scale = 5.0f / gnorm;

        ++adam_t;
        float b1_corr = 1.0f - std::pow(0.9f, static_cast<float>(adam_t));
        float b2_corr = 1.0f - std::pow(0.999f, static_cast<float>(adam_t));

        for (int o = 0; o < D_OUT; ++o) {
            adam_upd(b[o], mb[o], vb[o], scale * err[o], lr, b1_corr, b2_corr, 0.0f);
            for (int r = 0; r < R; ++r) {
                adam_upd(U[o][r], mU[o][r], vU[o][r], scale * err[o] * z[r], lr, b1_corr, b2_corr, wd);
            }
        }
        for (int r = 0; r < R; ++r) {
            adam_upd(b_v[r], mbv[r], vbv[r], scale * dhx[r], lr, b1_corr, b2_corr, 0.0f);
            for (int i = 0; i < D_OBS; ++i) {
                adam_upd(V[r][i], mV[r][i], vV[r][i], scale * dhx[r] * x[i], lr, b1_corr, b2_corr, wd);
            }
            for (int i = 0; i < D_CTX; ++i) {
                adam_upd(W[r][i], mW[r][i], vW[r][i], scale * dhc[r] * c[i], lr, b1_corr, b2_corr, wd);
            }
        }
        if (ops) *ops += static_cast<double>(3 * R * (D_OBS + D_CTX + 1 + D_OUT));
    }

    static constexpr size_t param_count() {
        return static_cast<size_t>(R * D_OBS + R + R * D_CTX + D_OUT * R + D_OUT);
    }
};

template <int R>
using SlowBilinearManifold = SlowBilinearManifoldBase<R, false>;
template <int R>
using SlowBilinearManifoldTanh = SlowBilinearManifoldBase<R, true>;

// ============================================================================
// Unified Stage 4 Agent Interface
// ============================================================================
struct IAgent {
    virtual ~IAgent() = default;
    virtual std::string name() const = 0;
    virtual AgentPrediction predict(const AgentInput& obs_only, uint64_t tick) = 0;
    virtual void observe_and_learn(const AgentInput& input, uint64_t tick) = 0;
    virtual void quiet_step(uint64_t tick) = 0;
    // 0=SILENT_ACTIVE, 1=PAUSED_CTRL, 2=FROZEN_PLAST_STRUCT, 3=SHUFFLED_NOISE_QUIET, 4=UNIFORM_REPLAY, 5=FILTERED_PRIORITY_REPLAY
    virtual void set_quiet_arm(int arm_id, uint64_t reseed_base = 230599ULL) {
        (void)arm_id;
        (void)reseed_base;
    }
    virtual AgentStats stats() const = 0;
    virtual std::unique_ptr<IAgent> clone() const = 0;
    virtual void reset_ops_counter() = 0;
};

// ============================================================================
// Family B: MGPG (v1_wave1 vs v2_calibrated_manifold)
// ============================================================================
struct MGPGConfig {
    bool v2_calibrated = true;
    bool use_slow_S = true;
    bool allow_dim_grow = true;
    int quiet_mode = 0;
};

class MGPGAgent final : public IAgent {
public:
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 96;
    static constexpr int D_SUB_INIT = 2;
    static constexpr int D_SUB_MAX = 6;
    static constexpr int M_SHADOW = 48;
    static constexpr int M_DORMANT = 16;
    static constexpr int S_RANK = 24;
    static constexpr int REPLAY_CAP = 1792;

    struct Node {
        bool active = false;
        bool is_protected = false;
        bool has_ctx = false;
        float maturity = 0.0f;
        float utility = 1.0f;
        float salience_ema = 1.0f;
        float spread_ema = 0.35f; // V2: empirical intra-cluster manifold spread
        int hits = 0;
        int conseq_hits = 0;
        int stale_ticks = 0;
        uint64_t first_hit_tick = 0;

        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};

        int d_sub = D_SUB_INIT;
        std::array<std::array<float, D_OBS>, D_SUB_MAX> B{};
        std::array<float, D_OBS> v_cand{};
        float var_cand = 0.0f;
        float var_perp = 0.0f;

        std::array<float, D_OUT> y_target{};
        std::array<float, D_OBS> rep_x{};
        std::array<float, D_OUT> rep_y{};
        bool has_rep = false;
        std::array<std::array<float, D_SUB_MAX>, D_OUT> W_z{};
        std::array<std::array<float, D_CTX>, D_OUT> W_c{};

        std::array<float, D_OUT> mode1{};
        std::array<float, D_OUT> mode2{};
        float mode_w1 = 0.0f;
        float mode_w2 = 0.0f;

        std::array<float, D_OUT> err_vec_ema{};
        float err_sq_ema = 0.0f;
        float consistency_ema = 0.0f;

        std::array<float, D_OUT> y_h2{};
        std::array<float, D_OBS> h2_mid_x{};
        float h2_reliability = 0.0f;
        int h2_hits = 0;
    };

    struct ShadowSlot {
        bool active = false;
        bool has_ctx = false;
        bool has_y = false;
        int hits = 0;
        uint64_t last_tick = 0;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        std::array<float, D_OUT> y_obs_ema{};
    };

    struct DormantSlot {
        bool active = false;
        Node node{};
    };

    struct TraceSlot {
        bool valid = false;
        int node_idx = -1;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
    };

    MGPGConfig cfg;
    Rng rng;
    std::array<Node, N_MAX> nodes{};
    std::array<std::array<int, N_MAX>, N_MAX> edges{};
    std::array<ShadowSlot, M_SHADOW> shadows{};
    std::array<DormantSlot, M_DORMANT> dormant{};
    SlowBilinearManifoldTanh<S_RANK> S{};
    ConseqZTracker conseq_z{};

    std::vector<ReplayTransition> replay_buf;
    uint64_t total_conseq_seen = 0;

    TraceSlot trace1{}, trace2{};
    uint64_t active_ticks = 0;
    uint64_t quiet_ticks = 0;
    int num_splits = 0;
    int num_merges = 0;
    int num_prunes = 0;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit MGPGAgent(uint64_t seed, MGPGConfig c = {}) : cfg(c), rng(seed) {
        replay_buf.reserve(REPLAY_CAP);
        for (int i = 0; i < N_MAX; ++i) edges[i].fill(-1);
        S.init(rng);
        for (int i = 0; i < N_0; ++i) {
            std::array<float, D_OBS> wx{};
            for (int d = 0; d < D_OBS; ++d) wx[d] = rng.normal(0.0f, 1.0f);
            normalize_inplace<D_OBS>(wx);
            std::array<float, D_CTX> wc{};
            init_node(i, wx, wc, false, 0.2f, false);
        }
        for (int i = 0; i < N_0; ++i) {
            int j = (i + 1) % N_0;
            edges[i][j] = edges[j][i] = 0;
        }
    }

    std::string name() const override {
        return cfg.v2_calibrated ? "MGPG_V2" : "MGPG_V1";
    }

    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<MGPGAgent>(*this); }
    void set_quiet_arm(int arm_id, uint64_t reseed_base = 230599ULL) override {
        cfg.quiet_mode = arm_id;
        rng.reseed(reseed_base + static_cast<uint64_t>(arm_id) * 17ULL);
    }

    void init_orthonormal_basis(Node& nd) {
        nd.d_sub = D_SUB_INIT;
        for (int k = 0; k < D_SUB_MAX; ++k) {
            for (int d = 0; d < D_OBS; ++d) nd.B[k][d] = rng.normal(0.0f, 1.0f);
            for (int p = 0; p < k; ++p) {
                float pr = dot<D_OBS>(nd.B[k], nd.B[p]);
                for (int d = 0; d < D_OBS; ++d) nd.B[k][d] -= pr * nd.B[p][d];
            }
            normalize_inplace<D_OBS>(nd.B[k]);
        }
        for (int d = 0; d < D_OBS; ++d) nd.v_cand[d] = rng.normal(0.0f, 1.0f);
        orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);
        nd.var_cand = 0.0f;
        nd.var_perp = 0.0f;
    }

    void orthogonalize_against(std::array<float, D_OBS>& v,
                               const std::array<std::array<float, D_OBS>, D_SUB_MAX>& B,
                               int d_sub) {
        for (int k = 0; k < d_sub; ++k) {
            float pr = dot<D_OBS>(v, B[k]);
            for (int d = 0; d < D_OBS; ++d) v[d] -= pr * B[k][d];
        }
        if (norm2<D_OBS>(v) < 1e-6f) {
            for (int d = 0; d < D_OBS; ++d) v[d] = rng.normal(0.0f, 1.0f);
            for (int k = 0; k < d_sub; ++k) {
                float pr = dot<D_OBS>(v, B[k]);
                for (int d = 0; d < D_OBS; ++d) v[d] -= pr * B[k][d];
            }
        }
        normalize_inplace<D_OBS>(v);
    }

    void init_node(int idx, const std::array<float, D_OBS>& wx, const std::array<float, D_CTX>& wc,
                   bool has_c, float maturity, bool prot) {
        Node& nd = nodes[idx];
        nd = Node{};
        nd.active = true;
        nd.is_protected = prot;
        nd.has_ctx = has_c;
        nd.maturity = maturity;
        nd.utility = prot ? 2.0f : 1.0f;
        nd.salience_ema = 1.0f;
        nd.spread_ema = 0.35f;
        nd.first_hit_tick = active_ticks;
        nd.w_x = wx;
        nd.w_c = wc;
        init_orthonormal_basis(nd);
    }

    int count_active_nodes() const {
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) if (nodes[i].active) ++cnt;
        return cnt;
    }

    int count_protected_nodes() const {
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) if (nodes[i].active && nodes[i].is_protected) ++cnt;
        return cnt;
    }

    int alloc_node_slot() {
        for (int i = 0; i < N_MAX; ++i) if (!nodes[i].active) return i;
        return -1;
    }

    float manifold_dist2(const Node& nd, const std::array<float, D_OBS>& x,
                         const std::array<float, D_CTX>& c, bool c_present) const {
        std::array<float, D_OBS> dx{};
        for (int d = 0; d < D_OBS; ++d) dx[d] = x[d] - nd.w_x[d];
        float z2 = 0.0f;
        std::array<float, D_OBS> r_perp = dx;
        for (int k = 0; k < nd.d_sub; ++k) {
            float zk = dot<D_OBS>(nd.B[k], dx);
            z2 += zk * zk;
            for (int d = 0; d < D_OBS; ++d) r_perp[d] -= zk * nd.B[k][d];
        }
        float rp2 = dot<D_OBS>(r_perp, r_perp);
        float d_obs = 0.25f * z2 + rp2;
        if (c_present) {
            float dc2 = nd.has_ctx ? dist2<D_CTX>(c, nd.w_c) : 2.5f;
            return d_obs + 1.4f * dc2;
        }
        return d_obs + (nd.has_ctx ? 1.50f : 0.0f);
    }

    std::array<float, D_OUT> predict_node_local(int idx, const std::array<float, D_OBS>& x,
                                                const std::array<float, D_CTX>& c, double* ops = nullptr) const {
        const Node& nd = nodes[idx];
        std::array<float, D_OBS> dx{};
        for (int d = 0; d < D_OBS; ++d) dx[d] = x[d] - nd.w_x[d];
        std::array<float, D_SUB_MAX> z{};
        for (int k = 0; k < nd.d_sub; ++k) z[k] = dot<D_OBS>(nd.B[k], dx);
        std::array<float, D_CTX> dc{};
        if (norm2<D_CTX>(c) > 0.1f && nd.has_ctx) {
            for (int d = 0; d < D_CTX; ++d) dc[d] = c[d] - nd.w_c[d];
        }
        std::array<float, D_OUT> y = nd.y_target;
        if (!cfg.v2_calibrated && cfg.use_slow_S) {
            auto yS_c = S.predict(nd.w_x, nd.w_c, ops);
            for (int o = 0; o < D_OUT; ++o) y[o] -= yS_c[o];
        }
        for (int o = 0; o < D_OUT; ++o) {
            float acc = y[o];
            for (int k = 0; k < nd.d_sub; ++k) acc += nd.W_z[o][k] * z[k];
            for (int d = 0; d < D_CTX; ++d) acc += nd.W_c[o][d] * dc[d];
            y[o] = acc;
        }
        if (ops) *ops += static_cast<double>(nd.d_sub * D_OBS + D_OUT * (nd.d_sub + D_CTX));
        return y;
    }

    std::array<float, D_OUT> predict_node_total(int idx, const std::array<float, D_OBS>& x,
                                                const std::array<float, D_CTX>& c, double* ops = nullptr) const {
        if (cfg.v2_calibrated) {
            return predict_node_local(idx, x, c, ops);
        }
        std::array<float, D_OUT> yS{};
        if (cfg.use_slow_S) yS = S.predict(x, c, ops);
        auto yF = predict_node_local(idx, x, c, ops);
        std::array<float, D_OUT> out{};
        for (int o = 0; o < D_OUT; ++o) out[o] = yS[o] + yF[o];
        return out;
    }

    float node_distance2(int idx, const std::array<float, D_OBS>& x,
                         const std::array<float, D_CTX>& c, bool c_present) const {
        const Node& nd = nodes[idx];
        if (nd.hits == 0) return 1e5f;
        if (nd.is_protected) {
            float cx = cosine_sim<D_OBS>(x, nd.w_x);
            float cc = (c_present && nd.has_ctx) ? cosine_sim<D_CTX>(c, nd.w_c) : 0.0f;
            if (cfg.v2_calibrated) {
                if (cx > 0.22f && cc > 0.84f) {
                    return dist2<D_OBS>(x, nd.w_x) + 1.6f * dist2<D_CTX>(c, nd.w_c);
                }
                return 1e4f;
            }
            if (cx > 0.87f && cc > 0.87f) {
                return 0.25f * (dist2<D_OBS>(x, nd.w_x) + dist2<D_CTX>(c, nd.w_c));
            }
            return 1e4f;
        }
        if (cfg.v2_calibrated) {
            return manifold_dist2(nd, x, c, c_present);
        }
        float dx2 = dist2<D_OBS>(x, nd.w_x);
        if (c_present) {
            float dc2 = nd.has_ctx ? dist2<D_CTX>(c, nd.w_c) : 2.5f;
            return dx2 + 1.6f * dc2;
        }
        return dx2 + (nd.has_ctx ? 1.50f : 0.0f);
    }

    void find_top2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                   bool c_present, int& b1, float& d1, int& b2, float& d2) const {
        b1 = b2 = -1;
        d1 = d2 = std::numeric_limits<float>::max();
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            float d = node_distance2(i, x, c, c_present);
            if (d < d1) {
                d2 = d1; b2 = b1;
                d1 = d;  b1 = i;
            } else if (d < d2) {
                d2 = d;  b2 = i;
            }
        }
    }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);

        std::array<float, D_OUT> yS{};
        if (cfg.use_slow_S) {
            yS = S.predict(x, c, &ops);
            if (cfg.v2_calibrated) normalize_inplace<D_OUT>(yS);
        }

        int b1 = -1, b2 = -1;
        float d1 = 1e9f, d2 = 1e9f;
        find_top2(x, c, c_present, b1, d1, b2, d2);
        ops += static_cast<double>(count_active_nodes() * (D_OBS + D_CTX));

        if (b1 < 0 || nodes[b1].hits == 0) {
            pred.y_pred_1 = yS;
            pred.y_pred_2 = yS;
            pred.y_horizon2 = yS;
            pred.p_mode1 = 0.5f;
            pred.uncertainty = 1.0f;
            pred.priority = conseq_z.priority_from(1.0f, 1.0f);
            total_ops += ops;
            ++ops_ticks;
            return pred;
        }

        if (!c_present) {
            struct Cand { int idx; float dx2; float w; std::array<float, D_OUT> y; };
            std::vector<Cand> cands;
            float max_dx2 = cfg.v2_calibrated ? 1.45f : 0.65f;
            float kernel_tau = cfg.v2_calibrated ? 0.35f : 0.12f;
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].hits == 0 || nodes[i].is_protected) continue;
                float dx2 = cfg.v2_calibrated
                    ? manifold_dist2(nodes[i], x, c, false) - (nodes[i].has_ctx ? 1.50f : 0.0f)
                    : dist2<D_OBS>(x, nodes[i].w_x);
                if (dx2 < max_dx2) {
                    float bonus = (!nodes[i].has_ctx) ? 1.8f : 1.0f;
                    float w = bonus * std::exp(-dx2 / kernel_tau) * (0.2f + nodes[i].maturity);
                    auto y_i = nodes[i].has_ctx
                        ? predict_node_total(i, x, nodes[i].w_c, &ops)
                        : predict_node_total(i, x, c, &ops);
                    normalize_inplace<D_OUT>(y_i);
                    cands.push_back({i, dx2, w, y_i});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.w > b.w; });

            if (!cands.empty()) {
                pred.y_pred_1 = cands[0].y;
                float w1 = cands[0].w, w2 = 0.0f;
                int second = -1;
                for (size_t k = 1; k < cands.size(); ++k) {
                    if (cosine_sim<D_OUT>(cands[0].y, cands[k].y) < 0.72f) {
                        second = static_cast<int>(k);
                        w2 = cands[k].w;
                        break;
                    }
                }
                if (second >= 0) {
                    pred.y_pred_2 = cands[second].y;
                    pred.p_mode1 = clampf(w1 / (w1 + w2 + 1e-6f), 0.001f, 0.999f);
                    pred.uncertainty = clampf(0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2)), 0.05f, 1.0f);
                } else if (nodes[b1].mode_w2 > 0.5f) {
                    pred.y_pred_2 = nodes[b1].mode2;
                    pred.p_mode1 = clampf(nodes[b1].mode_w1 / (nodes[b1].mode_w1 + nodes[b1].mode_w2 + 1e-6f), 0.001f, 0.999f);
                    pred.uncertainty = 0.6f;
                } else {
                    pred.y_pred_2 = pred.y_pred_1;
                    pred.p_mode1 = 0.5f;
                    pred.uncertainty = 0.75f;
                }
                pred.y_horizon2 = pred.y_pred_1;
                pred.priority = conseq_z.priority_from(nodes[b1].salience_ema, pred.uncertainty);
                total_ops += ops;
                ++ops_ticks;
                return pred;
            }
        }

        // Context is present: decoupled distance-calibrated F/S gating (V2) vs additive (V1)
        std::array<float, D_OUT> yF = predict_node_local(b1, x, c, &ops);
        if (cfg.v2_calibrated) {
            normalize_inplace<D_OUT>(yF);
            float gate_F = 1.0f;
            if (cfg.use_slow_S) {
                if (nodes[b1].is_protected) {
                    gate_F = 1.0f;
                } else {
                    float scale = std::max(0.28f, 1.35f * nodes[b1].spread_ema);
                    gate_F = std::exp(-(d1 * d1) / (2.0f * scale * scale));
                    if (nodes[b1].has_ctx && dist2<D_CTX>(c, nodes[b1].w_c) > 0.45f) {
                        gate_F *= 0.05f;
                    }
                }
            }
            for (int o = 0; o < D_OUT; ++o) {
                pred.y_pred_1[o] = gate_F * yF[o] + (1.0f - gate_F) * yS[o];
            }
            normalize_inplace<D_OUT>(pred.y_pred_1);
        } else {
            float alpha_F = cfg.use_slow_S ? (nodes[b1].is_protected ? 1.0f : std::exp(-(d1 * d1) / 0.05f)) : 1.0f;
            for (int o = 0; o < D_OUT; ++o) pred.y_pred_1[o] = yS[o] + alpha_F * yF[o];
        }
        pred.y_pred_2 = (b2 >= 0 && nodes[b2].hits > 0) ? predict_node_total(b2, x, c, &ops) : pred.y_pred_1;
        pred.y_horizon2 = (nodes[b1].h2_hits >= 1) ? nodes[b1].y_h2 : pred.y_pred_1;

        float nov = clampf(d1 / 1.2f, 0.0f, 1.0f);
        float unc_node = clampf(std::sqrt(nodes[b1].err_sq_ema), 0.0f, 1.0f);
        pred.uncertainty = clampf(0.55f * nov + 0.45f * unc_node, 0.01f, 1.0f);

        if (nodes[b1].is_protected) {
            uint64_t elapsed = (active_ticks > nodes[b1].first_hit_tick)
                                   ? (active_ticks - nodes[b1].first_hit_tick + 1)
                                   : 1;
            float emp_rate = static_cast<float>(nodes[b1].hits) / static_cast<float>(std::max<uint64_t>(1, elapsed));
            pred.p_mode1 = clampf(emp_rate, 0.001f, 0.999f);
        } else {
            pred.p_mode1 = clampf(1.0f - 0.5f * unc_node - 0.3f * nov, 0.001f, 0.999f);
        }
        float surp = clampf(0.45f * nov + 0.55f * unc_node, 0.0f, 1.0f);
        pred.priority = conseq_z.priority_from(nodes[b1].salience_ema, surp);
        total_ops += ops;
        ++ops_ticks;
        return pred;
    }

    void observe_and_learn(const AgentInput& input, uint64_t tick) override {
        if (!input.has_input) {
            quiet_step(tick);
            return;
        }
        ++active_ticks;
        double ops = 0.0;
        const auto& x = input.x_obs;
        const auto& c = input.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);

        bool is_high_salience = false;
        if (input.has_consequence) {
            conseq_z.observe(input.consequence_mag);
            is_high_salience = (conseq_z.count >= 2) ? (conseq_z.z_score(input.consequence_mag) > 2.2f)
                                                     : (input.consequence_mag > 2.0f);
            ++total_conseq_seen;
            float err_est = 0.5f;
            if (cfg.use_slow_S) {
                auto ys = S.predict(x, c, &ops);
                normalize_inplace<D_OUT>(ys);
                err_est = 1.0f - cosine_sim<D_OUT>(ys, input.y_obs);
            }
            ReplayTransition smp{x, c, input.y_obs, input.consequence_mag, err_est, active_ticks, c_present};
            if (replay_buf.size() < REPLAY_CAP) replay_buf.push_back(smp);
            else {
                uint64_t j = rng.next_u64() % total_conseq_seen;
                if (j < REPLAY_CAP) replay_buf[j] = smp;
            }
        }

        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            nodes[i].utility *= 0.999f;
            ++nodes[i].stale_ticks;
        }

        int uninit = -1;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].hits == 0) { uninit = i; break; }
        }

        int b1 = -1, b2 = -1;
        float d1 = 1e9f, d2 = 1e9f;
        find_top2(x, c, c_present, b1, d1, b2, d2);

        if (uninit < 0 && d1 > 0.45f) {
            for (int d = 0; d < M_DORMANT; ++d) {
                if (!dormant[d].active) continue;
                float cx = cosine_sim<D_OBS>(x, dormant[d].node.w_x);
                bool ctx_ok = (!c_present && !dormant[d].node.has_ctx) ||
                              (c_present && dormant[d].node.has_ctx && cosine_sim<D_CTX>(c, dormant[d].node.w_c) > 0.90f);
                if (cx > (cfg.v2_calibrated ? 0.55f : 0.92f) && ctx_ok) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        nodes[slot] = dormant[d].node;
                        nodes[slot].active = true;
                        nodes[slot].stale_ticks = 0;
                        nodes[slot].utility = 1.0f;
                        dormant[d].active = false;
                        b1 = slot;
                        d1 = node_distance2(slot, x, c, c_present);
                        break;
                    }
                }
            }
        }

        int matched_node = b1;
        if (uninit >= 0 && (b1 < 0 || d1 > 0.25f)) {
            init_node(uninit, x, c, c_present, 0.6f, false);
            matched_node = uninit;
            d1 = 0.0f;
        } else if (is_high_salience) {
            bool hits_prot = (b1 >= 0 && nodes[b1].is_protected && d1 < (cfg.v2_calibrated ? 1.60f : 0.35f));
            if (!hits_prot && cfg.v2_calibrated && c_present) {
                for (int p = 0; p < N_MAX; ++p) {
                    if (!nodes[p].active || !nodes[p].is_protected || !nodes[p].has_ctx) continue;
                    if (cosine_sim<D_CTX>(c, nodes[p].w_c) > 0.88f &&
                        cosine_sim<D_OUT>(input.y_obs, nodes[p].y_target) > 0.70f) {
                        matched_node = p;
                        d1 = dist2<D_OBS>(x, nodes[p].w_x) + 1.6f * dist2<D_CTX>(c, nodes[p].w_c);
                        hits_prot = true;
                        break;
                    }
                }
            }
            if (!hits_prot) {
                auto y_pred_cur = (b1 >= 0) ? predict_node_total(b1, x, c, &ops) : std::array<float, D_OUT>{};
                float cos_err = cosine_sim<D_OUT>(y_pred_cur, input.y_obs);
                if (cos_err < 0.45f && count_protected_nodes() < 8) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        init_node(slot, x, c, c_present, 1.0f, true);
                        nodes[slot].salience_ema = input.consequence_mag;
                        if (b1 >= 0) edges[slot][b1] = edges[b1][slot] = 0;
                        matched_node = slot;
                        d1 = 0.0f;
                    }
                }
            }
        }

        bool ctx_mismatch_ambig = (!c_present && b1 >= 0 && nodes[b1].hits > 0 && nodes[b1].has_ctx);
        float admit_thr = cfg.v2_calibrated ? (c_present ? 1.15f : 1.05f) : (c_present ? 1.30f : 0.45f);
        if (matched_node == b1 && (ctx_mismatch_ambig || d1 > admit_thr)) {
            int sh_match = -1, sh_lru = 0;
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            float sh_cx_thr = cfg.v2_calibrated ? 0.38f : (c_present ? 0.55f : 0.82f);
            for (int k = 0; k < M_SHADOW; ++k) {
                if (!shadows[k].active) { sh_lru = k; oldest_tick = 0; break; }
                if (shadows[k].last_tick < oldest_tick) { oldest_tick = shadows[k].last_tick; sh_lru = k; }
                float cx = cosine_sim<D_OBS>(x, shadows[k].w_x);
                bool ctx_ok = (!c_present && !shadows[k].has_ctx) ||
                              (c_present && shadows[k].has_ctx && cosine_sim<D_CTX>(c, shadows[k].w_c) > 0.85f);
                if (cx > sh_cx_thr && ctx_ok) { sh_match = k; break; }
            }

            if (sh_match >= 0) {
                ShadowSlot& sh = shadows[sh_match];
                bool corr_ok = true;
                if (input.has_consequence && sh.has_y) {
                    float cy = cosine_sim<D_OUT>(input.y_obs, sh.y_obs_ema);
                    corr_ok = (!c_present) || (cy > 0.35f);
                }
                if (corr_ok && sh.hits >= 1) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        init_node(slot, sh.w_x, sh.w_c, sh.has_ctx, 0.55f, false);
                        if (b1 >= 0) edges[slot][b1] = edges[b1][slot] = 0;
                        matched_node = slot;
                        d1 = 0.0f;
                        sh.active = false;
                    }
                } else {
                    sh.hits += 1;
                    sh.last_tick = active_ticks;
                    for (int d = 0; d < D_OBS; ++d) sh.w_x[d] = 0.7f * sh.w_x[d] + 0.3f * x[d];
                    normalize_inplace<D_OBS>(sh.w_x);
                    if (input.has_consequence) {
                        if (!sh.has_y) { sh.y_obs_ema = input.y_obs; sh.has_y = true; }
                        else {
                            for (int o = 0; o < D_OUT; ++o) sh.y_obs_ema[o] = 0.5f * sh.y_obs_ema[o] + 0.5f * input.y_obs[o];
                        }
                    }
                }
                if (matched_node == b1) {
                    total_ops += ops;
                    ++ops_ticks;
                    return;
                }
            } else {
                ShadowSlot& sh = shadows[sh_lru];
                sh.active = true;
                sh.has_ctx = c_present;
                sh.has_y = input.has_consequence;
                sh.hits = 1;
                sh.last_tick = active_ticks;
                sh.w_x = x;
                sh.w_c = c;
                if (input.has_consequence) sh.y_obs_ema = input.y_obs;
                total_ops += ops;
                ++ops_ticks;
                return;
            }
        }

        if (matched_node < 0) {
            total_ops += ops;
            ++ops_ticks;
            return;
        }

        Node& nd = nodes[matched_node];
        if (nd.hits == 0) nd.first_hit_tick = active_ticks;
        nd.hits += 1;
        nd.stale_ticks = 0;
        nd.utility = clampf(nd.utility + 0.12f, 0.0f, 3.0f);
        nd.maturity = std::min(1.0f, nd.maturity + 0.15f);
        if (cfg.v2_calibrated && !nd.is_protected && nd.hits > 1) {
            nd.spread_ema = clampf(0.90f * nd.spread_ema + 0.10f * d1, 0.18f, 1.35f);
        }
        if (input.has_consequence) {
            nd.salience_ema = (nd.conseq_hits == 0)
                                  ? input.consequence_mag
                                  : (0.85f * nd.salience_ema + 0.15f * input.consequence_mag);
        }

        if (nd.hits == 1) {
            nd.w_x = x; nd.w_c = c; nd.has_ctx = c_present;
        } else if (nd.is_protected) {
            if (cfg.v2_calibrated && is_high_salience) {
                float eta_w = std::max(0.06f, 1.0f / static_cast<float>(nd.hits));
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += eta_w * (x[d] - nd.w_x[d]);
                normalize_inplace<D_OBS>(nd.w_x);
                if (c_present && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] += eta_w * (c[d] - nd.w_c[d]);
                    normalize_inplace<D_CTX>(nd.w_c);
                }
                nd.spread_ema = clampf(0.85f * nd.spread_ema + 0.15f * d1, 0.18f, 1.50f);
            }
        } else if (d1 < (cfg.v2_calibrated ? 1.15f : 0.85f)) {
            float eta_w = 0.04f;
            for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += eta_w * (x[d] - nd.w_x[d]);
            normalize_inplace<D_OBS>(nd.w_x);
            if (c_present && nd.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) nd.w_c[d] += eta_w * (c[d] - nd.w_c[d]);
                normalize_inplace<D_CTX>(nd.w_c);
            }
        }

        if (b1 >= 0 && b2 >= 0 && b1 != b2 && nodes[b1].active && nodes[b2].active &&
            !nodes[b1].is_protected && !nodes[b2].is_protected &&
            nodes[b1].has_ctx == nodes[b2].has_ctx) {
            edges[b1][b2] = edges[b2][b1] = 0;
            for (int j = 0; j < N_MAX; ++j) {
                if (edges[b1][j] >= 0 && j != b2) {
                    edges[b1][j] = edges[j][b1] = edges[b1][j] + 1;
                    if (edges[b1][j] > 60) edges[b1][j] = edges[j][b1] = -1;
                }
            }
        }

        std::array<float, D_OBS> dx{};
        for (int d = 0; d < D_OBS; ++d) dx[d] = x[d] - nd.w_x[d];
        std::array<float, D_SUB_MAX> z{};
        for (int k = 0; k < nd.d_sub; ++k) z[k] = dot<D_OBS>(nd.B[k], dx);
        std::array<float, D_OBS> r_perp = dx;
        for (int k = 0; k < nd.d_sub; ++k) {
            for (int d = 0; d < D_OBS; ++d) r_perp[d] -= z[k] * nd.B[k][d];
        }

        if (nd.hits >= 2 && !nd.is_protected) {
            for (int k = 0; k < nd.d_sub; ++k) {
                for (int d = 0; d < D_OBS; ++d) nd.B[k][d] += 0.025f * z[k] * (dx[d] - z[k] * nd.B[k][d]);
                for (int p = 0; p < k; ++p) {
                    float pr = dot<D_OBS>(nd.B[k], nd.B[p]);
                    for (int d = 0; d < D_OBS; ++d) nd.B[k][d] -= pr * nd.B[p][d];
                }
                normalize_inplace<D_OBS>(nd.B[k]);
            }
            orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);
            float proj_c = dot<D_OBS>(r_perp, nd.v_cand);
            for (int d = 0; d < D_OBS; ++d) nd.v_cand[d] += 0.08f * proj_c * r_perp[d];
            orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);

            float rp2 = dot<D_OBS>(r_perp, r_perp);
            nd.var_cand = 0.90f * nd.var_cand + 0.10f * (proj_c * proj_c);
            nd.var_perp = 0.90f * nd.var_perp + 0.10f * rp2;

            if (cfg.allow_dim_grow && nd.d_sub < D_SUB_MAX && nd.hits >= 6) {
                float iso_floor = nd.var_perp / static_cast<float>(D_OBS - nd.d_sub);
                if (nd.var_cand > 1.60f * iso_floor && nd.var_cand > 0.003f) {
                    nd.B[nd.d_sub] = nd.v_cand;
                    nd.d_sub += 1;
                    for (int d = 0; d < D_OBS; ++d) nd.v_cand[d] = rng.normal(0.0f, 1.0f);
                    orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);
                    nd.var_cand = 0.0f;
                }
            }
            ops += static_cast<double>(nd.d_sub * D_OBS * 4);
        }

        if (input.has_consequence) {
            nd.conseq_hits += 1;
            std::array<float, D_OUT> yS{};
            if (!cfg.v2_calibrated && cfg.use_slow_S) yS = S.predict(x, c, &ops);
            auto yF = predict_node_local(matched_node, x, c, &ops);
            std::array<float, D_OUT> yt{}, err_tot{};
            for (int o = 0; o < D_OUT; ++o) yt[o] = cfg.v2_calibrated ? yF[o] : (yS[o] + yF[o]);
            float cos_tot = cosine_sim<D_OUT>(yt, input.y_obs);
            float err_sq = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                err_tot[o] = input.y_obs[o] - yt[o];
                err_sq += err_tot[o] * err_tot[o];
            }

            if (norm2<D_OUT>(nd.err_vec_ema) > 0.04f) {
                float c_err = cosine_sim<D_OUT>(err_tot, nd.err_vec_ema);
                nd.consistency_ema = 0.80f * nd.consistency_ema + 0.20f * c_err;
            }
            for (int o = 0; o < D_OUT; ++o) nd.err_vec_ema[o] = 0.80f * nd.err_vec_ema[o] + 0.20f * err_tot[o];
            nd.err_sq_ema = 0.85f * nd.err_sq_ema + 0.15f * (err_sq / static_cast<float>(D_OUT));

            if (cfg.use_slow_S && c_present && !nd.is_protected && nd.maturity >= 0.6f && !is_high_salience) {
                float lr_s_on = (cos_tot < 0.25f && nd.consistency_ema > 0.35f) ? 0.005f : 0.0018f;
                S.update(x, c, input.y_obs, lr_s_on, 1e-4f, &ops);
            }

            std::array<float, D_CTX> dctx{};
            if (c_present && nd.has_ctx) for (int d = 0; d < D_CTX; ++d) dctx[d] = c[d] - nd.w_c[d];
            bool strong_shift = (c_present && cos_tot < 0.25f && nd.consistency_ema > 0.30f);
            float lr_f = (nd.conseq_hits <= 2 || nd.is_protected || strong_shift) ? 0.85f : 0.35f;
            float lr_w = 0.28f;
            auto y_tot_now = predict_node_total(matched_node, x, c, &ops);
            for (int o = 0; o < D_OUT; ++o) {
                float e_loc = input.y_obs[o] - y_tot_now[o];
                nd.y_target[o] += lr_f * e_loc;
                for (int k = 0; k < nd.d_sub; ++k) nd.W_z[o][k] = 0.997f * nd.W_z[o][k] + lr_w * e_loc * z[k];
                for (int d = 0; d < D_CTX; ++d) nd.W_c[o][d] = 0.997f * nd.W_c[o][d] + lr_w * e_loc * dctx[d];
            }
            if (c_present && !nd.is_protected && !is_high_salience &&
                (conseq_z.count < 2 || conseq_z.z_score(input.consequence_mag) > -0.6f)) {
                nd.rep_x = x;
                nd.rep_y = input.y_obs;
                nd.has_rep = true;
            }
            ops += static_cast<double>(D_OUT * (nd.d_sub + D_CTX) * 2);

            if (!nd.is_protected) {
                if (!c_present) {
                    if (nd.mode_w1 == 0.0f) { nd.mode1 = input.y_obs; nd.mode_w1 = 1.0f; }
                    else {
                        float c1 = cosine_sim<D_OUT>(input.y_obs, nd.mode1);
                        float c2 = (nd.mode_w2 > 0.0f) ? cosine_sim<D_OUT>(input.y_obs, nd.mode2) : -1.0f;
                        if (nd.mode_w2 == 0.0f && c1 < 0.55f) { nd.mode2 = input.y_obs; nd.mode_w2 = 1.0f; }
                        else if (c1 >= c2) {
                            for (int o = 0; o < D_OUT; ++o) nd.mode1[o] = 0.8f * nd.mode1[o] + 0.2f * input.y_obs[o];
                            nd.mode_w1 = 0.95f * nd.mode_w1 + 1.0f;
                            nd.mode_w2 *= 0.95f;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) nd.mode2[o] = 0.8f * nd.mode2[o] + 0.2f * input.y_obs[o];
                            nd.mode_w2 = 0.95f * nd.mode_w2 + 1.0f;
                            nd.mode_w1 *= 0.95f;
                        }
                    }
                    if (nd.hits >= 6 && nd.mode_w1 > 1.3f && nd.mode_w2 > 1.3f &&
                        cosine_sim<D_OUT>(nd.mode1, nd.mode2) < 0.55f) {
                        int sib = alloc_node_slot();
                        if (sib >= 0) {
                            init_node(sib, nd.w_x, nd.w_c, nd.has_ctx, 0.85f, false);
                            nd.y_target = nd.mode1;
                            nodes[sib].y_target = nd.mode2;
                            nodes[sib].hits = 4; nodes[sib].conseq_hits = 4;
                            nodes[sib].mode1 = nd.mode2; nodes[sib].mode_w1 = nd.mode_w2;
                            nd.mode_w2 = 0.0f; nd.mode2.fill(0.0f);
                            edges[matched_node][sib] = edges[sib][matched_node] = 0;
                            ++num_splits;
                        }
                    }
                } else {
                    float ev2 = dot<D_OUT>(nd.err_vec_ema, nd.err_vec_ema);
                    float red_ratio = ev2 / (nd.err_sq_ema * static_cast<float>(D_OUT) + 1e-5f);
                    float dx2_center = dist2<D_OBS>(x, nd.w_x);
                    if (nd.hits >= 12 && nd.err_sq_ema > 0.14f && red_ratio > 0.50f &&
                        nd.consistency_ema > 0.38f && dx2_center > 0.45f) {
                        int child = alloc_node_slot();
                        if (child >= 0) {
                            init_node(child, x, c, c_present, 0.50f, false);
                            nodes[child].y_target = input.y_obs;
                            nodes[child].hits = 2; nodes[child].conseq_hits = 2;
                            nodes[child].mode1 = input.y_obs; nodes[child].mode_w1 = 1.0f;
                            edges[matched_node][child] = edges[child][matched_node] = 0;
                            nd.err_vec_ema.fill(0.0f);
                            nd.err_sq_ema *= 0.25f;
                            nd.consistency_ema = 0.0f;
                        }
                    }
                }
            }
        }

        if (active_ticks % 25 == 0) run_structural_maintenance(&ops);
        total_ops += ops;
        ++ops_ticks;
    }

    void run_structural_maintenance(double* ops) {
        std::vector<std::array<float, D_CTX>> probe_ctxs;
        for (int i = 0; i < N_MAX && probe_ctxs.size() < 6; ++i) {
            if (!nodes[i].active || !nodes[i].has_ctx || nodes[i].hits < 4) continue;
            bool distinct = true;
            for (const auto& pc : probe_ctxs) {
                if (cosine_sim<D_CTX>(pc, nodes[i].w_c) > 0.85f) { distinct = false; break; }
            }
            if (distinct) probe_ctxs.push_back(nodes[i].w_c);
        }
        if (!probe_ctxs.empty()) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].is_protected || nodes[i].maturity < 0.85f || nodes[i].hits < 6) continue;
                for (int j = i + 1; j < N_MAX; ++j) {
                    if (!nodes[j].active || nodes[j].is_protected || nodes[j].maturity < 0.85f || nodes[j].hits < 6) continue;
                    if (nodes[i].has_ctx != nodes[j].has_ctx) continue;
                    if (edges[i][j] < 0 && dist2<D_OBS>(nodes[i].w_x, nodes[j].w_x) > 0.35f) continue;
                    if (!nodes[i].has_ctx && cosine_sim<D_OUT>(nodes[i].y_target, nodes[j].y_target) < 0.72f) continue;
                    if (nodes[i].has_ctx && cosine_sim<D_CTX>(nodes[i].w_c, nodes[j].w_c) < 0.85f) continue;

                    float min_cos = 1.0f, sum_mse = 0.0f;
                    for (const auto& pc : probe_ctxs) {
                        auto pi = predict_node_total(i, nodes[i].w_x, pc, ops);
                        auto pj = predict_node_total(j, nodes[j].w_x, pc, ops);
                        min_cos = std::min(min_cos, cosine_sim<D_OUT>(pi, pj));
                        sum_mse += mse<D_OUT>(pi, pj);
                    }
                    if (min_cos > 0.95f && (sum_mse / static_cast<float>(probe_ctxs.size())) < 0.008f) {
                        float wi = static_cast<float>(nodes[i].hits), wj = static_cast<float>(nodes[j].hits), wsum = wi + wj;
                        for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = (wi * nodes[i].w_x[d] + wj * nodes[j].w_x[d]) / wsum;
                        normalize_inplace<D_OBS>(nodes[i].w_x);
                        for (int o = 0; o < D_OUT; ++o) nodes[i].y_target[o] = (wi * nodes[i].y_target[o] + wj * nodes[j].y_target[o]) / wsum;
                        nodes[i].hits += nodes[j].hits;
                        nodes[i].utility = std::max(nodes[i].utility, nodes[j].utility);
                        for (int k = 0; k < N_MAX; ++k) {
                            if (edges[j][k] >= 0 && k != i) edges[i][k] = edges[k][i] = 0;
                            edges[j][k] = edges[k][j] = -1;
                        }
                        nodes[j].active = false;
                        ++num_merges;
                    }
                }
            }
        }
        int active_cnt = count_active_nodes();
        for (int i = 0; i < N_MAX && active_cnt > N_0; ++i) {
            if (!nodes[i].active || nodes[i].is_protected) continue;
            if (nodes[i].conseq_hits < 4 && nodes[i].stale_ticks > 220 && nodes[i].utility < 0.20f) {
                for (int d = 0; d < M_DORMANT; ++d) {
                    if (!dormant[d].active) { dormant[d].active = true; dormant[d].node = nodes[i]; break; }
                }
                for (int k = 0; k < N_MAX; ++k) edges[i][k] = edges[k][i] = -1;
                nodes[i].active = false;
                --active_cnt;
                ++num_prunes;
            }
        }
    }

    void quiet_step(uint64_t) override {
        ++quiet_ticks;
        if (cfg.quiet_mode == 1) return; // PAUSED_CTRL
        double ops = 0.0;
        std::vector<int> pool;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && !nodes[i].is_protected &&
                nodes[i].has_ctx && nodes[i].maturity >= 0.50f && nodes[i].conseq_hits >= 1) {
                pool.push_back(i);
            }
        }
        if (pool.empty() && cfg.quiet_mode < 4) return;

        constexpr int QUIET_REPS = 4;
        constexpr float QUIET_LR = 0.010f;

        if (cfg.quiet_mode == 2) { // FROZEN_PLAST_STRUCT
            for (int rep = 0; rep < QUIET_REPS && !pool.empty(); ++rep) {
                int idx = pool[rng.randint(0, static_cast<int>(pool.size()))];
                (void)predict_node_total(idx, nodes[idx].w_x, nodes[idx].w_c, &ops);
            }
            total_ops += ops; ++ops_ticks; return;
        }
        if (!cfg.use_slow_S) return;

        if (cfg.quiet_mode == 4) { // UNIFORM_REPLAY
            if (replay_buf.empty()) return;
            for (int rep = 0; rep < QUIET_REPS; ++rep) {
                const auto& smp = replay_buf[rng.randint(0, static_cast<int>(replay_buf.size()))];
                S.update(smp.x, smp.c, smp.y, QUIET_LR, 1e-4f, &ops);
            }
            total_ops += ops; ++ops_ticks; return;
        }

        if (cfg.quiet_mode == 5) { // FILTERED_PRIORITY_REPLAY
            std::vector<int> clean_idx;
            std::vector<float> prios;
            float psum = 0.0f;
            for (size_t i = 0; i < replay_buf.size(); ++i) {
                const auto& smp = replay_buf[i];
                if (!smp.c_present) continue;
                float z = conseq_z.z_score(smp.mag);
                if (conseq_z.count >= 2 && (z > 2.0f || z < -0.6f)) continue;
                auto ys = S.predict(smp.x, smp.c, &ops);
                normalize_inplace<D_OUT>(ys);
                float err = 1.0f - cosine_sim<D_OUT>(ys, smp.y);
                float age = static_cast<float>(active_ticks > smp.tick ? (active_ticks - smp.tick) : 0);
                float recency = std::exp(-age / 400.0f);
                float pr = (0.15f + err) * (0.4f + recency);
                clean_idx.push_back(static_cast<int>(i));
                prios.push_back(pr);
                psum += pr;
            }
            if (clean_idx.empty()) return;
            for (int rep = 0; rep < QUIET_REPS; ++rep) {
                float u = rng.uniform(0.0f, psum), acc = 0.0f;
                size_t ch = 0;
                for (size_t k = 0; k < clean_idx.size(); ++k) {
                    acc += prios[k];
                    if (acc >= u) { ch = k; break; }
                }
                const auto& smp = replay_buf[clean_idx[ch]];
                S.update(smp.x, smp.c, smp.y, QUIET_LR, 1e-4f, &ops);
            }
            total_ops += ops; ++ops_ticks; return;
        }

        // 0 = SILENT_ACTIVE or 3 = SHUFFLED_NOISE_QUIET
        std::vector<float> weights(pool.size(), 1.0f);
        float wsum = 0.0f;
        for (size_t k = 0; k < pool.size(); ++k) {
            int idx = pool[k];
            auto yS_c = S.predict(nodes[idx].w_x, nodes[idx].w_c, &ops);
            normalize_inplace<D_OUT>(yS_c);
            auto yF_c = nodes[idx].y_target;
            normalize_inplace<D_OUT>(yF_c);
            float disc = 1.0f - cosine_sim<D_OUT>(yF_c, yS_c);
            float w = (cfg.quiet_mode == 3) ? 1.0f : (0.15f + disc) * (0.3f + nodes[idx].utility);
            weights[k] = w;
            wsum += w;
        }
        for (int rep = 0; rep < QUIET_REPS; ++rep) {
            float u = rng.uniform(0.0f, wsum);
            size_t chosen = 0;
            float acc = 0.0f;
            for (size_t k = 0; k < pool.size(); ++k) {
                acc += weights[k];
                if (acc >= u) { chosen = k; break; }
            }
            int idx = pool[chosen];
            Node& nd = nodes[idx];
            std::array<float, D_OBS> x_gen = (cfg.v2_calibrated && nd.has_rep) ? nd.rep_x : nd.w_x;
            for (int d = 0; d < nd.d_sub; ++d) {
                float eps_z = rng.normal(0.0f, 0.018f);
                for (int j = 0; j < D_OBS; ++j) x_gen[j] += eps_z * nd.B[d][j];
            }
            normalize_inplace<D_OBS>(x_gen);
            if (cfg.quiet_mode == 3) { // SHUFFLED_NOISE_QUIET
                int other = pool[rng.randint(0, static_cast<int>(pool.size()))];
                auto y_shuf = predict_node_total(other, nodes[other].w_x, nodes[other].w_c, &ops);
                normalize_inplace<D_OUT>(y_shuf);
                S.update(x_gen, nd.w_c, y_shuf, QUIET_LR, 1e-4f, &ops);
                continue;
            }
            std::array<float, D_OUT> y_target = (cfg.v2_calibrated && nd.has_rep)
                ? nd.rep_y
                : predict_node_total(idx, x_gen, nd.w_c, &ops);
            if (cfg.v2_calibrated && nd.has_rep) {
                std::array<float, D_OBS> dx_g{};
                for (int d = 0; d < D_OBS; ++d) dx_g[d] = x_gen[d] - nd.rep_x[d];
                for (int o = 0; o < D_OUT; ++o) {
                    for (int k = 0; k < nd.d_sub; ++k) y_target[o] += nd.W_z[o][k] * dot<D_OBS>(nd.B[k], dx_g);
                }
            }
            normalize_inplace<D_OUT>(y_target);
            S.update(x_gen, nd.w_c, y_target, QUIET_LR, 1e-4f, &ops);
        }
        if (cfg.quiet_mode == 0 && quiet_ticks % 25 == 0) run_structural_maintenance(&ops);
        total_ops += ops; ++ops_ticks;
    }

    AgentStats stats() const override {
        AgentStats st{};
        int active_cnt = 0, edge_cnt = 0;
        float dim_sum = 0.0f;
        size_t node_params = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            ++active_cnt;
            dim_sum += static_cast<float>(nodes[i].d_sub);
            node_params += static_cast<size_t>(D_OBS + D_CTX + nodes[i].d_sub * D_OBS + D_OUT +
                                               D_OUT * nodes[i].d_sub + D_OUT * D_CTX + D_OUT);
            for (int j = i + 1; j < N_MAX; ++j) if (nodes[j].active && edges[i][j] >= 0) ++edge_cnt;
        }
        st.num_nodes = active_cnt;
        st.num_edges = edge_cnt;
        st.mean_local_dim = (active_cnt > 0) ? (dim_sum / static_cast<float>(active_cnt)) : 0.0f;
        st.total_params = node_params + (cfg.use_slow_S ? SlowBilinearManifoldTanh<S_RANK>::param_count() : 0);
        st.state_bytes = sizeof(*this) + replay_buf.capacity() * sizeof(ReplayTransition);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.num_splits = num_splits; st.num_merges = num_merges; st.num_prunes = num_prunes;
        st.effective_rank = cfg.use_slow_S ? static_cast<float>(S_RANK) : 0.0f;
        return st;
    }
};

// ============================================================================
// Family A: TCAM_V2 (Noise-gated, manifold-adaptive RBF, SlowBilinearManifoldTanh)
// ============================================================================
struct TCAMV2Config {
    bool use_spatial_neigh = true;
    bool use_reverse_rev = true;
    bool use_quiet_consol = true;
    int quiet_mode = 0; // 0=SILENT_ACTIVE, 1=PAUSED, 2=FROZEN, 3=SHUFFLED, 4=UNIFORM_REPLAY, 5=FILTERED_PRIORITY_REPLAY
};

class TCAMV2Agent final : public IAgent {
public:
    static constexpr int MAX_EVENTS = 2048;
    static constexpr int MAX_OBS_EVENTS = 1792;
    static constexpr int MAX_IMG_SLOTS = 256;
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 128;
    static constexpr int K_NEIGH = 4;
    static constexpr int NODE_LIST_CAP = 32;
    static constexpr int MAX_EXCEPTIONS = 64;
    static constexpr int MAX_CAND = 128;
    static constexpr int K_FAC = 8;
    static constexpr int BILIN_RANK = 24;
    static constexpr int REPLAY_CAP = 1792;

    enum Provenance : uint8_t { PROV_OBSERVED = 0, PROV_INFERRED = 1, PROV_IMAGINED = 2 };

    struct EventSlab {
        std::array<uint32_t, MAX_EVENTS> node_id{};
        std::array<int32_t, MAX_EVENTS> parent_id{};
        std::array<uint64_t, MAX_EVENTS> parent_uid{};
        std::array<int32_t, MAX_EVENTS> child_id{};
        std::array<uint64_t, MAX_EVENTS> child_uid{};
        std::array<uint64_t, MAX_EVENTS> uid{};
        std::array<std::array<float, D_OBS>, MAX_EVENTS> z_obs{};
        std::array<std::array<float, D_CTX>, MAX_EVENTS> c_obs{};
        std::array<float, MAX_EVENTS> m_t{};
        std::array<uint64_t, MAX_EVENTS> tick{};
        std::array<uint8_t, MAX_EVENTS> provenance{};
        std::array<bool, MAX_EVENTS> has_outcome{};
        std::array<std::array<float, D_OUT>, MAX_EVENTS> y_outcome{};
        std::array<float, MAX_EVENTS> consequence_mag{};
        std::array<float, MAX_EVENTS> credit_weight{};
        int obs_head = 0, obs_count = 0, img_head = 0, img_count = 0;
        uint64_t next_uid = 1;

        void reset() {
            node_id.fill(UINT32_MAX); parent_id.fill(-1); parent_uid.fill(0);
            child_id.fill(-1); child_uid.fill(0); uid.fill(0); m_t.fill(0.0f);
            tick.fill(0); provenance.fill(PROV_OBSERVED); has_outcome.fill(false);
            consequence_mag.fill(0.0f); credit_weight.fill(1.0f);
            obs_head = obs_count = img_head = img_count = 0; next_uid = 1;
        }
    };

    struct SpatialNode {
        bool active = false;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        bool has_ctx = false;
        float visit_count = 0.0f, irreducible_var_ema = 0.05f, surprise_ema = 0.0f, mean_conseq_ema = 1.0f;
        float spread_ema = 0.55f;
        std::array<int32_t, NODE_LIST_CAP> ev_idx{};
        std::array<uint64_t, NODE_LIST_CAP> ev_uid{};
        int list_head = 0, list_count = 0;

        std::array<std::array<float, K_FAC + 1>, D_OUT> W_loc{};
        std::array<std::array<float, K_FAC + 1>, K_FAC + 1> P_rls{};
        bool rls_init = false;

        std::array<float, D_OUT> mode1{}, mode2{};
        float mode_w1 = 0.0f, mode_w2 = 0.0f;

        void init_rls() {
            for (int i = 0; i <= K_FAC; ++i) {
                P_rls[i].fill(0.0f);
                P_rls[i][i] = 4.0f;
            }
            rls_init = true;
        }

        void add_handle(int32_t idx, uint64_t u, const EventSlab& slab) {
            for (int i = 0; i < list_count; ++i) if (ev_idx[i] == idx && ev_uid[i] == u) return;
            if (list_count < NODE_LIST_CAP) {
                ev_idx[list_count] = idx; ev_uid[list_count] = u; ++list_count; return;
            }
            int repl = -1;
            float best_dup_d2 = 0.08f;
            for (int i = 0; i < NODE_LIST_CAP; ++i) {
                int old_i = ev_idx[i];
                if (old_i < 0 || old_i >= MAX_EVENTS || slab.uid[old_i] != ev_uid[i]) { repl = i; break; }
                float d2 = dist2<D_OBS>(slab.z_obs[idx], slab.z_obs[old_i]) + dist2<D_CTX>(slab.c_obs[idx], slab.c_obs[old_i]);
                if (d2 < best_dup_d2 && slab.has_outcome[idx] == slab.has_outcome[old_i] &&
                    (!slab.has_outcome[idx] || cosine_sim<D_OUT>(slab.y_outcome[idx], slab.y_outcome[old_i]) > 0.95f)) {
                    best_dup_d2 = d2; repl = i;
                }
            }
            if (repl < 0) { repl = list_head; list_head = (list_head + 1) % NODE_LIST_CAP; }
            ev_idx[repl] = idx; ev_uid[repl] = u;
        }
    };

    struct ExceptionEntry {
        bool valid = false; int32_t ev_idx = -1; uint64_t ev_uid = 0;
        std::array<float, D_OBS> x_obs{}; std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_outcome{}; float consequence_mag = 0.0f;
        float hit_count = 0.0f;
        uint64_t first_struct_tick = 0;
        float spread_ema = 0.65f;
    };
    struct CandidateResidual {
        bool valid = false;
        std::array<float, D_OBS> x_obs{}; std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_obs{}; float err = 0.0f, consequence_mag = 0.0f;
    };

    TCAMV2Config cfg{};
    Rng rng;
    EventSlab slab{};
    std::array<SpatialNode, N_MAX> nodes{};
    int num_nodes = 0, num_splits = 0, num_merges = 0, num_prunes = 0;
    std::array<ExceptionEntry, MAX_EXCEPTIONS> exc_bank{};
    int exc_head = 0, exc_count = 0;
    std::array<CandidateResidual, MAX_CAND> cand_buf{};
    int cand_head = 0;

    std::array<std::array<float, D_OBS>, K_FAC> U{};
    std::array<std::array<float, D_OBS>, D_OBS> C_xx{};
    std::array<float, K_FAC> fac_var{};
    SlowBilinearManifoldTanh<BILIN_RANK> bilin_consol;
    ConseqZTracker conseq_z{};

    std::vector<ReplayTransition> replay_buf;
    uint64_t total_conseq_seen = 0;

    std::array<uint32_t, MAX_EVENTS> seen_stamp{};
    uint32_t query_stamp = 1;

    int32_t last_ev_idx = -1; uint64_t last_ev_uid = 0, last_ev_tick = 0;
    bool last_pred_valid = false; AgentPrediction last_pred{};
    uint64_t structured_obs_ticks = 0;
    double total_ops = 0.0; uint64_t total_ticks = 0;

    explicit TCAMV2Agent(uint64_t seed, TCAMV2Config config = {}) : cfg(config), rng(seed) {
        replay_buf.reserve(REPLAY_CAP);
        slab.reset();
        seen_stamp.fill(0);
        for (int i = 0; i < D_OBS; ++i) { C_xx[i].fill(0.0f); C_xx[i][i] = 0.05f; }
        for (int k = 0; k < K_FAC; ++k) {
            for (int d = 0; d < D_OBS; ++d) U[k][d] = rng.normal(0.0f, 1.0f);
            for (int p = 0; p < k; ++p) {
                float pr = dot<D_OBS>(U[k], U[p]);
                for (int d = 0; d < D_OBS; ++d) U[k][d] -= pr * U[p][d];
            }
            normalize_inplace<D_OBS>(U[k]);
            fac_var[k] = 0.1f;
        }
        num_nodes = N_0;
        for (int i = 0; i < N_0; ++i) {
            nodes[i] = SpatialNode{};
            nodes[i].active = true;
            nodes[i].init_rls();
            for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = rng.normal(0.0f, 0.1f);
            normalize_inplace<D_OBS>(nodes[i].w_x);
        }
        bilin_consol.init(rng);
    }

    std::string name() const override { return "TCAM_V2"; }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<TCAMV2Agent>(*this); }
    void set_quiet_arm(int arm_id, uint64_t reseed_base = 230699ULL) override {
        cfg.quiet_mode = arm_id;
        rng.reseed(reseed_base + static_cast<uint64_t>(arm_id) * 17ULL);
    }

    std::array<float, K_FAC + 1> project_phi(const std::array<float, D_OBS>& x) {
        std::array<float, K_FAC + 1> phi{};
        for (int k = 0; k < K_FAC; ++k) phi[k] = dot<D_OBS>(U[k], x);
        phi[K_FAC] = 1.0f;
        total_ops += K_FAC * D_OBS * 2;
        return phi;
    }

    void record_cov_obs(const std::array<float, D_OBS>& x, float eta_cov) {
        for (int i = 0; i < D_OBS; ++i)
            for (int j = 0; j < D_OBS; ++j)
                C_xx[i][j] = (1.0f - eta_cov) * C_xx[i][j] + eta_cov * (x[i] * x[j]);
        total_ops += D_OBS * D_OBS * 3;
    }

    void subspace_power_step(int iters) {
        for (int it = 0; it < iters; ++it) {
            for (int k = 0; k < K_FAC; ++k) {
                std::array<float, D_OBS> next_u{};
                for (int i = 0; i < D_OBS; ++i) next_u[i] = dot<D_OBS>(C_xx[i], U[k]);
                for (int p = 0; p < k; ++p) {
                    float pr = dot<D_OBS>(next_u, U[p]);
                    for (int d = 0; d < D_OBS; ++d) next_u[d] -= pr * U[p][d];
                }
                fac_var[k] = std::max(1e-4f, norm2<D_OBS>(next_u));
                U[k] = next_u;
                normalize_inplace<D_OBS>(U[k]);
            }
        }
        total_ops += iters * K_FAC * D_OBS * D_OBS * 2;
    }

    std::array<float, D_OUT> eval_node_predictor(const SpatialNode& nd, const std::array<float, K_FAC + 1>& phi) const {
        std::array<float, D_OUT> out{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = 0.0f;
            for (int k = 0; k <= K_FAC; ++k) acc += nd.W_loc[o][k] * phi[k];
            out[o] = std::tanh(acc);
        }
        normalize_inplace<D_OUT>(out);
        return out;
    }

    void train_node_rls(SpatialNode& nd, const std::array<float, K_FAC + 1>& phi,
                        const std::array<float, D_OUT>& y_target, float weight = 1.0f) {
        if (!nd.rls_init) nd.init_rls();
        constexpr float lambda_rls = 0.992f;
        std::array<float, K_FAC + 1> Pphi{};
        float denom = lambda_rls / std::max(0.1f, weight);
        for (int i = 0; i <= K_FAC; ++i) {
            float s = 0.0f;
            for (int j = 0; j <= K_FAC; ++j) s += nd.P_rls[i][j] * phi[j];
            Pphi[i] = s;
            denom += phi[i] * s;
        }
        float inv_d = 1.0f / std::max(1e-4f, denom);
        std::array<float, K_FAC + 1> k_gain{};
        for (int i = 0; i <= K_FAC; ++i) k_gain[i] = Pphi[i] * inv_d;

        for (int o = 0; o < D_OUT; ++o) {
            float pred_lin = 0.0f;
            for (int k = 0; k <= K_FAC; ++k) pred_lin += nd.W_loc[o][k] * phi[k];
            float yt_inv = std::atanh(clampf(0.88f * y_target[o], -0.92f, 0.92f));
            float err = yt_inv - pred_lin;
            for (int k = 0; k <= K_FAC; ++k) {
                nd.W_loc[o][k] = 0.9992f * nd.W_loc[o][k] + k_gain[k] * err;
            }
        }
        float inv_lam = 1.0f / lambda_rls;
        for (int i = 0; i <= K_FAC; ++i) {
            for (int j = 0; j <= K_FAC; ++j) {
                nd.P_rls[i][j] = inv_lam * (nd.P_rls[i][j] - k_gain[i] * Pphi[j]);
            }
        }
        total_ops += static_cast<double>((K_FAC + 1) * (K_FAC + 1) * 3 + D_OUT * (K_FAC + 1) * 3);
    }

    float node_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                     bool q_has_ctx, const SpatialNode& nd) const {
        float dx = dist2<D_OBS>(x, nd.w_x);
        if (q_has_ctx && nd.has_ctx) return 0.85f * dx + 1.15f * dist2<D_CTX>(c, nd.w_c);
        if (!q_has_ctx && !nd.has_ctx) return dx;
        if (q_has_ctx && !nd.has_ctx) return 0.85f * dx + 2.30f;
        return 0.80f * dx + 0.30f;
    }

    float event_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                      bool q_has_ctx, int ev_idx) const {
        float dx = dist2<D_OBS>(x, slab.z_obs[ev_idx]);
        bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[ev_idx]) > 0.1f);
        if (q_has_ctx) return dx + (ev_has_ctx ? dist2<D_CTX>(c, slab.c_obs[ev_idx]) : 1.5f);
        return dx + (ev_has_ctx ? 0.18f : 0.0f);
    }

    int find_top_k_nodes(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                         bool q_has_ctx, int k_req, int* out_ids, float* out_d2) const {
        std::array<std::pair<float, int>, N_MAX> cands{};
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            cands[cnt++] = {node_dist2(x, c, q_has_ctx, nodes[i]), i};
        }
        int take = std::min(k_req, cnt);
        std::partial_sort(cands.begin(), cands.begin() + take, cands.begin() + cnt,
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int i = 0; i < take; ++i) { out_d2[i] = cands[i].first; out_ids[i] = cands[i].second; }
        return take;
    }

    struct RetrievedItem {
        float sharp_w, broad_w, d2, mag, cr;
        bool is_exc = false;
        float exc_base_rate = 1.0f;
        std::array<float, D_OUT> y;
    };

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input) { last_pred_valid = false; return pred; }

        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);
        int k_use = cfg.use_spatial_neigh ? K_NEIGH : 1;
        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found_nodes = find_top_k_nodes(x, c, q_has_ctx, k_use, top_nodes, top_d2);
        total_ops += num_nodes * (D_OBS + D_CTX) * 2;

        auto phi = project_phi(x);
        std::array<float, D_OUT> y_rls{};
        float c_wsum = 0.0f;
        if (q_has_ctx) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || !nodes[i].has_ctx || nodes[i].visit_count < 1.5f) continue;
                float dc = dist2<D_CTX>(c, nodes[i].w_c);
                float cw = std::exp(-dc / (2.0f * 0.25f * 0.25f)) * (0.2f + std::min(nodes[i].visit_count, 5.0f));
                if (cw < 1e-5f) continue;
                auto yn = eval_node_predictor(nodes[i], phi);
                for (int o = 0; o < D_OUT; ++o) y_rls[o] += cw * yn[o];
                c_wsum += cw;
            }
        } else if (found_nodes > 0) {
            y_rls = eval_node_predictor(nodes[top_nodes[0]], phi);
            c_wsum = 1.0f;
        }
        if (c_wsum > 1e-6f) normalize_inplace<D_OUT>(y_rls);

        std::array<float, D_OUT> y_bilin = bilin_consol.predict(x, c, &total_ops);
        normalize_inplace<D_OUT>(y_bilin);
        std::array<float, D_OUT> y_consol = (c_wsum > 1e-5f) ? y_rls : y_bilin;
        if (c_wsum > 1e-5f) {
            for (int o = 0; o < D_OUT; ++o) y_consol[o] = 0.35f * y_rls[o] + 0.65f * y_bilin[o];
            normalize_inplace<D_OUT>(y_consol);
        }

        // Dedicated bimodal absent-context node tracker
        if (!q_has_ctx && found_nodes > 0 && !nodes[top_nodes[0]].has_ctx &&
            nodes[top_nodes[0]].mode_w1 > 0.5f && nodes[top_nodes[0]].mode_w2 > 0.5f && top_d2[0] < 1.10f) {
            const auto& bnd = nodes[top_nodes[0]];
            pred.y_pred_1 = bnd.mode1; normalize_inplace<D_OUT>(pred.y_pred_1);
            pred.y_pred_2 = bnd.mode2; normalize_inplace<D_OUT>(pred.y_pred_2);
            pred.p_mode1 = clampf((bnd.mode_w1 + 1.5f) / (bnd.mode_w1 + bnd.mode_w2 + 3.0f), 0.001f, 0.999f);
            float msep = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
            pred.uncertainty = clampf(0.45f + 0.55f * msep, 0.15f, 1.0f);
            pred.priority = conseq_z.priority_from(bnd.mean_conseq_ema, pred.uncertainty);
            pred.y_horizon2 = pred.y_pred_1;
            last_pred = pred; last_pred_valid = true;
            return pred;
        }

        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }

        std::vector<RetrievedItem> items;
        items.reserve(128);
        float min_d2 = 1e9f;
        float node_spread = (found_nodes > 0) ? nodes[top_nodes[0]].spread_ema : 0.55f;
        float sharp_bw = std::max(0.26f, 0.55f * node_spread);

        auto process_event = [&](int ev_idx, float node_atten) {
            if (ev_idx < 0 || ev_idx >= MAX_EVENTS || slab.uid[ev_idx] == 0) return;
            if (seen_stamp[ev_idx] == query_stamp) return;
            seen_stamp[ev_idx] = query_stamp;
            float d2 = event_dist2(x, c, q_has_ctx, ev_idx);
            if (d2 < min_d2) min_d2 = d2;
            float sharp_k = std::exp(-d2 / (2.0f * sharp_bw * sharp_bw));
            float broad_k = std::exp(-d2 / (2.0f * 0.65f * 0.65f));
            if (slab.has_outcome[ev_idx]) {
                float cr = slab.credit_weight[ev_idx];
                float mag = slab.consequence_mag[ev_idx];
                float z_mag = conseq_z.z_score(mag);
                float mag_boost = (conseq_z.count >= 2 && z_mag > 2.2f) ? (1.0f + 0.8f * mag) : 1.0f;
                items.push_back({node_atten * sharp_k * cr * mag_boost + 1e-8f,
                                 node_atten * broad_k * std::min(cr, 1.0f) + 1e-8f,
                                 d2, mag, cr, false, 1.0f, slab.y_outcome[ev_idx]});
            }
            total_ops += (D_OBS + D_CTX + D_OUT) * 2;
        };

        for (int i = 0; i < found_nodes; ++i) {
            int nid = top_nodes[i];
            float atten = std::exp(-top_d2[i] / (2.0f * 0.75f * 0.75f));
            for (int j = 0; j < nodes[nid].list_count; ++j) {
                if (slab.uid[nodes[nid].ev_idx[j]] == nodes[nid].ev_uid[j]) {
                    process_event(nodes[nid].ev_idx[j], atten);
                }
            }
        }

        for (int i = 0; i < exc_count; ++i) {
            if (!exc_bank[i].valid) continue;
            const auto& ex = exc_bank[i];
            uint64_t elapsed = (structured_obs_ticks > ex.first_struct_tick)
                                   ? (structured_obs_ticks - ex.first_struct_tick + 1)
                                   : 1;
            float emp_rate = clampf(ex.hit_count / static_cast<float>(std::max<uint64_t>(1, elapsed)), 0.001f, 0.999f);
            float dc2 = q_has_ctx ? dist2<D_CTX>(c, ex.c_obs) : 0.18f;
            float d2 = dist2<D_OBS>(x, ex.x_obs) + 1.6f * dc2;
            if (d2 < min_d2) min_d2 = d2;
            float exc_bw = std::max(0.38f, 0.70f * ex.spread_ema);
            float sharp_k = std::exp(-d2 / (2.0f * exc_bw * exc_bw));
            float broad_k = std::exp(-d2 / (2.0f * 0.65f * 0.65f));
            if (ex.ev_idx >= 0 && slab.uid[ex.ev_idx] == ex.ev_uid) seen_stamp[ex.ev_idx] = query_stamp;
            items.push_back({sharp_k * (1.0f + 1.2f * ex.consequence_mag) + 1e-8f,
                             broad_k * emp_rate + 1e-8f,
                             d2, ex.consequence_mag, 1.0f, true, emp_rate, ex.y_outcome});
        }

        std::array<float, D_OUT> y_ep1{}, y_ep2{};
        float p_mode1 = 1.0f, dispersion = 0.0f, max_mag = 1.0f, top_w_sum = 0.0f;
        bool best_is_exc = false;
        float best_exc_rate = 1.0f;

        if (!items.empty()) {
            int best_i = 0;
            for (int i = 1; i < static_cast<int>(items.size()); ++i)
                if (items[i].sharp_w > items[best_i].sharp_w) best_i = i;
            const auto& anchor = items[best_i].y;
            if (items[best_i].is_exc && items[best_i].d2 < 1.35f) {
                best_is_exc = true;
                best_exc_rate = items[best_i].exc_base_rate;
            }
            int best_2 = -1;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                if (cosine_sim<D_OUT>(items[i].y, anchor) < 0.35f) {
                    if (best_2 < 0 || items[i].sharp_w > items[best_2].sharp_w) best_2 = i;
                }
            }
            std::array<float, D_OUT> m1_acc{}, m2_acc{}, mean_all{};
            float w1_s = 0.0f, w2_s = 0.0f, w1_b = 0.0f, w2_b = 0.0f, w_all = 0.0f, mag_num = 0.0f, mag_den = 0.0f;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                float c1 = cosine_sim<D_OUT>(items[i].y, anchor);
                float c2 = (best_2 >= 0) ? cosine_sim<D_OUT>(items[i].y, items[best_2].y) : -1.0f;
                for (int o = 0; o < D_OUT; ++o) mean_all[o] += items[i].sharp_w * items[i].y[o];
                w_all += items[i].sharp_w;
                mag_num += items[i].sharp_w * items[i].mag;
                mag_den += items[i].sharp_w;
                if (c1 >= 0.35f || c1 >= c2) {
                    w1_s += items[i].sharp_w; w1_b += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m1_acc[o] += items[i].sharp_w * items[i].y[o];
                } else {
                    w2_s += items[i].sharp_w; w2_b += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m2_acc[o] += items[i].sharp_w * items[i].y[o];
                }
            }
            y_ep1 = (w1_s > 1e-8f) ? m1_acc : anchor;
            normalize_inplace<D_OUT>(y_ep1);
            y_ep2 = (w2_s > 1e-8f) ? m2_acc : y_ep1;
            normalize_inplace<D_OUT>(y_ep2);
            if (w_all > 1e-8f) {
                for (int o = 0; o < D_OUT; ++o) mean_all[o] /= w_all;
                dispersion = clampf(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
            }
            if (w1_b + w2_b > 1e-8f) p_mode1 = clampf(w1_b / (w1_b + w2_b), 0.001f, 0.999f);
            if (mag_den > 1e-8f) max_mag = mag_num / mag_den;
            top_w_sum = w1_s;
        } else {
            y_ep1 = y_consol; y_ep2 = y_consol;
        }

        if (best_is_exc) p_mode1 = best_exc_rate;

        float ep_gate = 1.0f;
        if (q_has_ctx && !best_is_exc) {
            float gate_sigma = std::max(0.45f, 0.90f * node_spread);
            ep_gate = std::exp(-(min_d2 * min_d2) / (2.0f * gate_sigma * gate_sigma));
            if (found_nodes > 0 && nodes[top_nodes[0]].has_ctx && dist2<D_CTX>(c, nodes[top_nodes[0]].w_c) > 0.45f) {
                ep_gate *= 0.05f;
            }
            if (items.empty() || top_w_sum < 1e-6f) ep_gate = 0.0f;
        }
        for (int o = 0; o < D_OUT; ++o) pred.y_pred_1[o] = ep_gate * y_ep1[o] + (1.0f - ep_gate) * y_consol[o];
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = y_ep2;
        pred.p_mode1 = p_mode1;

        float novelty = (min_d2 > 1e5f) ? 1.0f : (1.0f - std::exp(-min_d2 / 0.65f));
        float node_var = (found_nodes > 0) ? nodes[top_nodes[0]].irreducible_var_ema : 0.1f;
        pred.uncertainty = clampf(0.65f * dispersion + 0.25f * novelty + 0.10f * node_var, 0.001f, 1.0f);
        float node_surp = (found_nodes > 0) ? nodes[top_nodes[0]].surprise_ema : 0.0f;
        float surp = clampf(0.50f * dispersion + 0.30f * novelty + 0.20f * node_surp, 0.0f, 1.0f);
        pred.priority = conseq_z.priority_from(max_mag, surp);
        pred.y_horizon2 = pred.y_pred_1;
        last_pred = pred; last_pred_valid = true;
        return pred;
    }

    int alloc_observed_slot() {
        int idx = slab.obs_head;
        slab.obs_head = (slab.obs_head + 1) % MAX_OBS_EVENTS;
        if (slab.obs_count < MAX_OBS_EVENTS) ++slab.obs_count;
        return idx;
    }

    void retrospective_revise(int curr_idx, const std::array<float, D_OBS>& x,
                              const std::array<float, D_CTX>& c, bool q_has_ctx,
                              const std::array<float, D_OUT>& y_obs, float mag) {
        if (!cfg.use_reverse_rev || !q_has_ctx) return;
        int top_nodes[K_NEIGH]{}; float top_d2[K_NEIGH]{};
        int k_use = cfg.use_spatial_neigh ? K_NEIGH : 1;
        int found = find_top_k_nodes(x, c, q_has_ctx, k_use, top_nodes, top_d2);
        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }
        for (int i = 0; i < found; ++i) {
            const auto& nd = nodes[top_nodes[i]];
            for (int j = 0; j < nd.list_count; ++j) {
                int ev = nd.ev_idx[j];
                if (ev < 0 || ev == curr_idx || slab.uid[ev] != nd.ev_uid[j]) continue;
                if (seen_stamp[ev] == query_stamp) continue;
                seen_stamp[ev] = query_stamp;
                if (dist2<D_OBS>(x, slab.z_obs[ev]) > 1.25f) continue;
                if (dist2<D_CTX>(c, slab.c_obs[ev]) < 0.25f && slab.has_outcome[ev] &&
                    cosine_sim<D_OUT>(slab.y_outcome[ev], y_obs) < 0.20f) {
                    slab.credit_weight[ev] *= 0.12f;
                }
            }
        }
        slab.credit_weight[curr_idx] = 1.0f + 0.5f * std::min(mag, 3.0f);
        total_ops += found * NODE_LIST_CAP * D_OBS;
    }

    int maybe_sprout_node(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                          bool q_has_ctx, bool has_conseq, const std::array<float, D_OUT>& y_obs,
                          float err, float mag, bool is_high_salience, int nearest_nid, float nearest_d2) {
        if (num_nodes >= N_MAX) return -1;
        bool novelty_trigger = (!has_conseq && nearest_d2 > 0.70f);
        bool ctx_uncovered = (q_has_ctx && (!nodes[nearest_nid].has_ctx || dist2<D_CTX>(c, nodes[nearest_nid].w_c) > 0.50f));
        bool residual_trigger = (has_conseq && err >= 0.30f);
        if (!novelty_trigger && !residual_trigger && !ctx_uncovered) return -1;

        cand_buf[cand_head] = {true, x, c, y_obs, has_conseq ? err : 1.0f, mag};
        cand_head = (cand_head + 1) % MAX_CAND;

        int match_cnt = 0, ctx_match_cnt = 0;
        std::array<float, D_OBS> mean_x = x, ctx_mean_x = x;
        std::array<float, D_CTX> mean_c = c, ctx_mean_c = c;
        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = dist2<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? dist2<D_CTX>(c, cand_buf[i].c_obs) : (norm2<D_CTX>(cand_buf[i].c_obs) < 0.1f ? 0.0f : 1.0f);
            bool y_ok = !has_conseq || !q_has_ctx || (cosine_sim<D_OUT>(y_obs, cand_buf[i].y_obs) > 0.60f);
            if (dx + dc < 0.75f && y_ok) {
                if (++match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
            if (ctx_uncovered && q_has_ctx && norm2<D_CTX>(cand_buf[i].c_obs) > 0.1f && dc < 0.25f) {
                if (++ctx_match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) ctx_mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) ctx_mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
        }
        bool do_ctx_sprout = (ctx_uncovered && ctx_match_cnt >= 3);
        int req_hits = (is_high_salience || novelty_trigger) ? 2 : 3;
        if (!do_ctx_sprout && match_cnt < req_hits) return -1;

        if (do_ctx_sprout && match_cnt < req_hits) { mean_x = ctx_mean_x; mean_c = ctx_mean_c; }
        normalize_inplace<D_OBS>(mean_x);
        if (q_has_ctx) normalize_inplace<D_CTX>(mean_c);
        else mean_c.fill(0.0f);

        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].visit_count < 0.5f) {
                nodes[i].w_x = mean_x; nodes[i].w_c = mean_c;
                nodes[i].has_ctx = q_has_ctx; nodes[i].visit_count = 1.0f;
                return i;
            }
        }
        float d_nearest = node_dist2(mean_x, mean_c, q_has_ctx, nodes[nearest_nid]);
        float min_sep = is_high_salience ? 0.05f : 0.15f;
        if (!do_ctx_sprout && d_nearest < min_sep) return -1;

        int slot = -1;
        for (int i = 0; i < N_MAX; ++i) { if (!nodes[i].active) { slot = i; break; } }
        if (slot < 0) return -1;

        nodes[slot] = SpatialNode{};
        nodes[slot].active = true;
        nodes[slot].w_x = mean_x; nodes[slot].w_c = mean_c; nodes[slot].has_ctx = q_has_ctx;
        nodes[slot].W_loc = nodes[nearest_nid].W_loc;
        nodes[slot].init_rls();
        nodes[slot].visit_count = 1.0f;
        ++num_nodes; ++num_splits;

        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = dist2<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? dist2<D_CTX>(c, cand_buf[i].c_obs) : 0.0f;
            if ((do_ctx_sprout && dc < 0.25f) || (dx + dc < 0.75f)) cand_buf[i].valid = false;
        }
        return slot;
    }

    void observe_and_learn(const AgentInput& full_input, uint64_t tick) override {
        if (!full_input.has_input) { quiet_step(tick); return; }
        const auto& x = full_input.x_obs;
        const auto& c = full_input.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        bool is_high_salience = false;
        if (full_input.has_consequence) {
            conseq_z.observe(full_input.consequence_mag);
            is_high_salience = (conseq_z.count >= 2) ? (conseq_z.z_score(full_input.consequence_mag) > 2.2f)
                                                     : (full_input.consequence_mag > 2.0f);
            ++total_conseq_seen;
            auto ys = bilin_consol.predict(x, c, &total_ops);
            normalize_inplace<D_OUT>(ys);
            float err_est = 1.0f - cosine_sim<D_OUT>(ys, full_input.y_obs);
            ReplayTransition smp{x, c, full_input.y_obs, full_input.consequence_mag, err_est, tick, q_has_ctx};
            if (replay_buf.size() < REPLAY_CAP) replay_buf.push_back(smp);
            else {
                uint64_t j = rng.next_u64() % total_conseq_seen;
                if (j < REPLAY_CAP) replay_buf[j] = smp;
            }
        }

        int top_nodes[K_NEIGH]{}; float top_d2[K_NEIGH]{};
        int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        int best_n = (found > 0) ? top_nodes[0] : 0;
        float best_d2 = (found > 0) ? top_d2[0] : 10.0f;

        float pred_err = 0.0f;
        if (full_input.has_consequence && last_pred_valid) {
            pred_err = clampf(1.0f - cosine_sim<D_OUT>(last_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }

        int sprouted_slot = maybe_sprout_node(x, c, q_has_ctx, full_input.has_consequence, full_input.y_obs,
                                              pred_err, full_input.consequence_mag, is_high_salience, best_n, best_d2);
        if (sprouted_slot >= 0) { best_n = sprouted_slot; best_d2 = 0.0f; }

        bool is_corroborated = (best_d2 < 1.15f) || (sprouted_slot >= 0) || is_high_salience;

        // Noise-gated C_xx covariance & subspace U updates!
        if (is_corroborated) {
            ++structured_obs_ticks;
            record_cov_obs(x, 0.015f);
            subspace_power_step(1);
        }

        int ev_idx = -1;
        uint64_t ev_uid = 0;
        if (is_corroborated || !full_input.has_consequence) {
            ev_idx = alloc_observed_slot();
            ev_uid = slab.next_uid++;
            slab.node_id[ev_idx] = static_cast<uint32_t>(best_n);
            slab.uid[ev_idx] = ev_uid;
            slab.z_obs[ev_idx] = x; slab.c_obs[ev_idx] = c;
            slab.tick[ev_idx] = tick; slab.provenance[ev_idx] = PROV_OBSERVED;
            slab.has_outcome[ev_idx] = full_input.has_consequence;
            slab.consequence_mag[ev_idx] = full_input.consequence_mag;
            slab.credit_weight[ev_idx] = 1.0f;
            slab.child_id[ev_idx] = -1; slab.child_uid[ev_idx] = 0;
            if (full_input.has_consequence) slab.y_outcome[ev_idx] = full_input.y_obs;
            else slab.y_outcome[ev_idx].fill(0.0f);
            slab.m_t[ev_idx] = std::max(full_input.consequence_mag * 0.25f, pred_err);
        }

        if (found > 0 && is_corroborated && ev_idx >= 0) {
            auto& nd = nodes[best_n];
            if (nd.visit_count < 0.5f) {
                nd.w_x = x; nd.w_c = c; nd.has_ctx = q_has_ctx;
            } else if ((!q_has_ctx && !nd.has_ctx) || (q_has_ctx && nd.has_ctx && dist2<D_CTX>(c, nd.w_c) < 0.45f)) {
                float eta = 0.06f / (1.0f + 0.1f * nd.visit_count);
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] = (1.0f - eta) * nd.w_x[d] + eta * x[d];
                normalize_inplace<D_OBS>(nd.w_x);
                if (q_has_ctx && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] = (1.0f - eta) * nd.w_c[d] + eta * c[d];
                    normalize_inplace<D_CTX>(nd.w_c);
                }
                nd.spread_ema = clampf(0.90f * nd.spread_ema + 0.10f * best_d2, 0.25f, 1.40f);
            }
            nd.visit_count += 1.0f;
            nd.add_handle(ev_idx, ev_uid, slab);
            if (found > 1 && top_d2[1] < 0.35f && nodes[top_nodes[1]].has_ctx == q_has_ctx) {
                nodes[top_nodes[1]].add_handle(ev_idx, ev_uid, slab);
            }
            if (full_input.has_consequence) {
                nd.irreducible_var_ema = 0.90f * nd.irreducible_var_ema + 0.10f * std::min(pred_err, 1.0f);
                nd.surprise_ema = 0.85f * nd.surprise_ema + 0.15f * clampf(pred_err * 0.6f, 0.0f, 1.0f);
                nd.mean_conseq_ema = 0.90f * nd.mean_conseq_ema + 0.10f * full_input.consequence_mag;
                if (!q_has_ctx && !nd.has_ctx) {
                    if (nd.mode_w1 == 0.0f) { nd.mode1 = full_input.y_obs; nd.mode_w1 = 1.0f; }
                    else {
                        float c1 = cosine_sim<D_OUT>(full_input.y_obs, nd.mode1);
                        float c2 = (nd.mode_w2 > 0.0f) ? cosine_sim<D_OUT>(full_input.y_obs, nd.mode2) : -1.0f;
                        if (nd.mode_w2 == 0.0f && c1 < 0.55f) { nd.mode2 = full_input.y_obs; nd.mode_w2 = 1.0f; }
                        else if (c1 >= c2) {
                            for (int o = 0; o < D_OUT; ++o) nd.mode1[o] = 0.8f * nd.mode1[o] + 0.2f * full_input.y_obs[o];
                            nd.mode_w1 = 0.99f * nd.mode_w1 + 1.0f; nd.mode_w2 *= 0.99f;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) nd.mode2[o] = 0.8f * nd.mode2[o] + 0.2f * full_input.y_obs[o];
                            nd.mode_w2 = 0.99f * nd.mode_w2 + 1.0f; nd.mode_w1 *= 0.99f;
                        }
                    }
                }
            }
        }

        if (full_input.has_consequence && is_corroborated) {
            if (is_high_salience) {
                int match_ex = -1;
                for (int i = 0; i < exc_count; ++i) {
                    if (!exc_bank[i].valid) continue;
                    bool same_exc = (dist2<D_CTX>(c, exc_bank[i].c_obs) < 0.25f) &&
                                    (dist2<D_OBS>(x, exc_bank[i].x_obs) < 1.30f ||
                                     cosine_sim<D_OUT>(full_input.y_obs, exc_bank[i].y_outcome) > 0.70f);
                    if (same_exc) { match_ex = i; break; }
                }
                if (match_ex >= 0) {
                    auto& ex = exc_bank[match_ex];
                    ex.hit_count += 1.0f;
                    float eta_ex = std::max(0.06f, 1.0f / ex.hit_count);
                    for (int d = 0; d < D_OBS; ++d) ex.x_obs[d] += eta_ex * (x[d] - ex.x_obs[d]);
                    normalize_inplace<D_OBS>(ex.x_obs);
                    for (int d = 0; d < D_CTX; ++d) ex.c_obs[d] += eta_ex * (c[d] - ex.c_obs[d]);
                    normalize_inplace<D_CTX>(ex.c_obs);
                    float d2_ex = dist2<D_OBS>(x, ex.x_obs) + 1.6f * dist2<D_CTX>(c, ex.c_obs);
                    ex.spread_ema = clampf(0.85f * ex.spread_ema + 0.15f * d2_ex, 0.25f, 1.50f);
                    ex.ev_idx = ev_idx; ex.ev_uid = ev_uid;
                    ex.y_outcome = full_input.y_obs;
                    ex.consequence_mag = 0.85f * ex.consequence_mag + 0.15f * full_input.consequence_mag;
                } else {
                    exc_bank[exc_head] = {true, ev_idx, ev_uid, x, c, full_input.y_obs,
                                          full_input.consequence_mag, 1.0f, structured_obs_ticks, 0.65f};
                    exc_head = (exc_head + 1) % MAX_EXCEPTIONS;
                    if (exc_count < MAX_EXCEPTIONS) ++exc_count;
                }
            }

            if (q_has_ctx && !is_high_salience && found > 0 &&
                nodes[best_n].has_ctx && dist2<D_CTX>(c, nodes[best_n].w_c) < 0.40f) {
                auto phi = project_phi(x);
                train_node_rls(nodes[best_n], phi, full_input.y_obs, 0.6f);
                bilin_consol.update(x, c, full_input.y_obs, 0.006f, 1e-4f, &total_ops);
            }
            if (pred_err > 0.65f && ev_idx >= 0) {
                retrospective_revise(ev_idx, x, c, q_has_ctx, full_input.y_obs, full_input.consequence_mag);
            }
        }

        if (ev_idx >= 0) { last_ev_idx = ev_idx; last_ev_uid = ev_uid; last_ev_tick = tick; }
        last_pred_valid = false;
    }

    void quiet_step(uint64_t tick) override {
        ++total_ticks;
        if (!cfg.use_quiet_consol || cfg.quiet_mode == 1) return; // PAUSED_CTRL

        constexpr int QUIET_REPS = 4;
        constexpr float QUIET_LR = 0.010f;

        if (cfg.quiet_mode == 4) { // UNIFORM_REPLAY
            if (replay_buf.empty()) return;
            for (int r = 0; r < QUIET_REPS; ++r) {
                const auto& smp = replay_buf[rng.randint(0, static_cast<int>(replay_buf.size()))];
                bilin_consol.update(smp.x, smp.c, smp.y, QUIET_LR, 1e-4f, &total_ops);
            }
            return;
        }
        if (cfg.quiet_mode == 5) { // FILTERED_PRIORITY_REPLAY
            std::vector<int> clean_idx;
            std::vector<float> prios;
            float psum = 0.0f;
            for (size_t i = 0; i < replay_buf.size(); ++i) {
                const auto& smp = replay_buf[i];
                if (!smp.c_present) continue;
                float z = conseq_z.z_score(smp.mag);
                if (conseq_z.count >= 2 && (z > 2.0f || z < -0.6f)) continue;
                auto ys = bilin_consol.predict(smp.x, smp.c, &total_ops);
                normalize_inplace<D_OUT>(ys);
                float err = 1.0f - cosine_sim<D_OUT>(ys, smp.y);
                float age = static_cast<float>(tick > smp.tick ? (tick - smp.tick) : 0);
                float recency = std::exp(-age / 400.0f);
                float pr = (0.15f + err) * (0.4f + recency);
                clean_idx.push_back(static_cast<int>(i));
                prios.push_back(pr);
                psum += pr;
            }
            if (clean_idx.empty()) return;
            for (int r = 0; r < QUIET_REPS; ++r) {
                float u = rng.uniform(0.0f, psum), acc = 0.0f;
                size_t ch = 0;
                for (size_t k = 0; k < clean_idx.size(); ++k) {
                    acc += prios[k]; if (acc >= u) { ch = k; break; }
                }
                const auto& smp = replay_buf[clean_idx[ch]];
                bilin_consol.update(smp.x, smp.c, smp.y, QUIET_LR, 1e-4f, &total_ops);
            }
            return;
        }

        if (slab.obs_count == 0) return;
        if (cfg.quiet_mode != 2) subspace_power_step(2);

        std::vector<int> valid_pool;
        valid_pool.reserve(static_cast<size_t>(slab.obs_count));
        for (int i = 0; i < slab.obs_count; ++i) {
            if (slab.uid[i] == 0 || !slab.has_outcome[i]) continue;
            if (norm2<D_CTX>(slab.c_obs[i]) <= 0.1f) continue;
            float z = conseq_z.z_score(slab.consequence_mag[i]);
            if (conseq_z.count >= 2 && (z > 2.0f || z < -0.6f)) continue;
            if (slab.credit_weight[i] <= 0.5f) continue;
            valid_pool.push_back(i);
        }
        if (valid_pool.empty()) return;

        for (int r = 0; r < QUIET_REPS; ++r) {
            int best_idx = -1;
            float best_score = -1.0f;
            for (int probe = 0; probe < 8; ++probe) {
                int cand = valid_pool[rng.randint(0, static_cast<int>(valid_pool.size()))];
                int nid = static_cast<int>(slab.node_id[cand]);
                float rare_bonus = (nid < N_MAX && nodes[nid].active) ? (1.0f / (1.0f + 0.15f * nodes[nid].visit_count)) : 0.5f;
                auto ys = bilin_consol.predict(slab.z_obs[cand], slab.c_obs[cand], &total_ops);
                normalize_inplace<D_OUT>(ys);
                float live_disc = 1.0f - cosine_sim<D_OUT>(ys, slab.y_outcome[cand]);
                float sc = (0.15f + live_disc) * slab.credit_weight[cand] * (0.4f + rare_bonus);
                if (sc > best_score) { best_score = sc; best_idx = cand; }
            }
            if (best_idx < 0) continue;
            if (cfg.quiet_mode == 2) {
                (void)bilin_consol.predict(slab.z_obs[best_idx], slab.c_obs[best_idx], &total_ops);
                continue;
            }
            if (cfg.quiet_mode == 3) {
                int other = valid_pool[rng.randint(0, static_cast<int>(valid_pool.size()))];
                bilin_consol.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[other], QUIET_LR, 1e-4f, &total_ops);
                continue;
            }
            bilin_consol.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[best_idx], QUIET_LR, 1e-4f, &total_ops);
        }
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = num_nodes;
        st.total_params = static_cast<size_t>(num_nodes * (D_OBS + D_CTX + D_OUT * (K_FAC + 1)) + K_FAC * D_OBS) +
                          SlowBilinearManifoldTanh<BILIN_RANK>::param_count();
        st.state_bytes = sizeof(*this) + replay_buf.capacity() * sizeof(ReplayTransition);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        st.num_splits = num_splits; st.num_merges = num_merges; st.num_prunes = num_prunes;
        st.effective_rank = static_cast<float>(K_FAC);
        return st;
    }
};

// ============================================================================
// Family D Synthesis: TCAM_MGPG_HYBRID
// Combines TCAM_V2's EventSlab + spatial retrieval + reverse-message revision
// + adaptive ExceptionBank with MGPG_V2's SlowBilinearManifoldTanh<24> S +
// decoupled distance-calibrated gate_F + bimodal calibration + noise gate.
// ============================================================================
struct HybridConfig {
    bool use_reverse_rev = true;
    bool use_quiet_consol = true;
    int quiet_mode = 0; // 0=SILENT_ACTIVE, 1=PAUSED, 2=FROZEN, 3=SHUFFLED, 4=UNIFORM_REPLAY, 5=FILTERED_PRIORITY_REPLAY
};

class TCAMMGPGHybridAgent final : public IAgent {
public:
    static constexpr int MAX_EVENTS = 2048;
    static constexpr int MAX_OBS_EVENTS = 1792;
    static constexpr int MAX_IMG_SLOTS = 256;
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 128;
    static constexpr int K_NEIGH = 4;
    static constexpr int NODE_LIST_CAP = 32;
    static constexpr int MAX_EXCEPTIONS = 64;
    static constexpr int MAX_CAND = 128;
    static constexpr int S_RANK = 24;
    static constexpr int REPLAY_CAP = 1792;

    enum Provenance : uint8_t { PROV_OBSERVED = 0, PROV_INFERRED = 1, PROV_IMAGINED = 2 };

    struct EventSlab {
        std::array<uint32_t, MAX_EVENTS> node_id{};
        std::array<int32_t, MAX_EVENTS> parent_id{};
        std::array<uint64_t, MAX_EVENTS> parent_uid{};
        std::array<int32_t, MAX_EVENTS> child_id{};
        std::array<uint64_t, MAX_EVENTS> child_uid{};
        std::array<uint64_t, MAX_EVENTS> uid{};
        std::array<std::array<float, D_OBS>, MAX_EVENTS> z_obs{};
        std::array<std::array<float, D_CTX>, MAX_EVENTS> c_obs{};
        std::array<float, MAX_EVENTS> m_t{};
        std::array<uint64_t, MAX_EVENTS> tick{};
        std::array<uint8_t, MAX_EVENTS> provenance{};
        std::array<bool, MAX_EVENTS> has_outcome{};
        std::array<std::array<float, D_OUT>, MAX_EVENTS> y_outcome{};
        std::array<float, MAX_EVENTS> consequence_mag{};
        std::array<float, MAX_EVENTS> credit_weight{};
        int obs_head = 0, obs_count = 0, img_head = 0, img_count = 0;
        uint64_t next_uid = 1;

        void reset() {
            node_id.fill(UINT32_MAX); parent_id.fill(-1); parent_uid.fill(0);
            child_id.fill(-1); child_uid.fill(0); uid.fill(0); m_t.fill(0.0f);
            tick.fill(0); provenance.fill(PROV_OBSERVED); has_outcome.fill(false);
            consequence_mag.fill(0.0f); credit_weight.fill(1.0f);
            obs_head = obs_count = img_head = img_count = 0; next_uid = 1;
        }
    };

    struct SpatialNode {
        bool active = false, has_ctx = false;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        float visit_count = 0.0f, irreducible_var_ema = 0.05f, surprise_ema = 0.0f, mean_conseq_ema = 1.0f;
        float spread_ema = 0.55f;
        std::array<int32_t, NODE_LIST_CAP> ev_idx{};
        std::array<uint64_t, NODE_LIST_CAP> ev_uid{};
        int list_head = 0, list_count = 0;

        std::array<float, D_OUT> mode1{}, mode2{};
        float mode_w1 = 0.0f, mode_w2 = 0.0f;

        void add_handle(int32_t idx, uint64_t u, const EventSlab& slab) {
            for (int i = 0; i < list_count; ++i) if (ev_idx[i] == idx && ev_uid[i] == u) return;
            if (list_count < NODE_LIST_CAP) {
                ev_idx[list_count] = idx; ev_uid[list_count] = u; ++list_count; return;
            }
            int repl = -1;
            float best_dup_d2 = 0.08f;
            for (int i = 0; i < NODE_LIST_CAP; ++i) {
                int old_i = ev_idx[i];
                if (old_i < 0 || old_i >= MAX_EVENTS || slab.uid[old_i] != ev_uid[i]) { repl = i; break; }
                float d2 = dist2<D_OBS>(slab.z_obs[idx], slab.z_obs[old_i]) + dist2<D_CTX>(slab.c_obs[idx], slab.c_obs[old_i]);
                if (d2 < best_dup_d2 && slab.has_outcome[idx] == slab.has_outcome[old_i] &&
                    (!slab.has_outcome[idx] || cosine_sim<D_OUT>(slab.y_outcome[idx], slab.y_outcome[old_i]) > 0.95f)) {
                    best_dup_d2 = d2; repl = i;
                }
            }
            if (repl < 0) { repl = list_head; list_head = (list_head + 1) % NODE_LIST_CAP; }
            ev_idx[repl] = idx; ev_uid[repl] = u;
        }
    };

    struct ExceptionEntry {
        bool valid = false; int32_t ev_idx = -1; uint64_t ev_uid = 0;
        std::array<float, D_OBS> x_obs{}; std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_outcome{}; float consequence_mag = 0.0f;
        float hit_count = 0.0f;
        uint64_t first_struct_tick = 0;
        float spread_ema = 0.65f;
    };
    struct CandidateResidual {
        bool valid = false;
        std::array<float, D_OBS> x_obs{}; std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_obs{}; float err = 0.0f, consequence_mag = 0.0f;
    };

    HybridConfig cfg{};
    Rng rng;
    EventSlab slab{};
    std::array<SpatialNode, N_MAX> nodes{};
    int num_nodes = 0, num_splits = 0, num_merges = 0, num_prunes = 0;
    std::array<ExceptionEntry, MAX_EXCEPTIONS> exc_bank{};
    int exc_head = 0, exc_count = 0;
    std::array<CandidateResidual, MAX_CAND> cand_buf{};
    int cand_head = 0;

    SlowBilinearManifoldTanh<S_RANK> S;
    ConseqZTracker conseq_z{};
    std::vector<ReplayTransition> replay_buf;
    uint64_t total_conseq_seen = 0;

    std::array<uint32_t, MAX_EVENTS> seen_stamp{};
    uint32_t query_stamp = 1;

    int32_t last_ev_idx = -1; uint64_t last_ev_uid = 0, last_ev_tick = 0;
    bool last_pred_valid = false; AgentPrediction last_pred{};
    uint64_t structured_obs_ticks = 0;
    double total_ops = 0.0; uint64_t total_ticks = 0;

    explicit TCAMMGPGHybridAgent(uint64_t seed, HybridConfig config = {}) : cfg(config), rng(seed) {
        replay_buf.reserve(REPLAY_CAP);
        slab.reset();
        seen_stamp.fill(0);
        S.init(rng);
        num_nodes = N_0;
        for (int i = 0; i < N_0; ++i) {
            nodes[i] = SpatialNode{};
            nodes[i].active = true;
            for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = rng.normal(0.0f, 0.1f);
            normalize_inplace<D_OBS>(nodes[i].w_x);
        }
    }

    std::string name() const override { return "TCAM_MGPG_HYBRID"; }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<TCAMMGPGHybridAgent>(*this); }
    void set_quiet_arm(int arm_id, uint64_t reseed_base = 230899ULL) override {
        cfg.quiet_mode = arm_id;
        rng.reseed(reseed_base + static_cast<uint64_t>(arm_id) * 17ULL);
    }

    float node_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                     bool q_has_ctx, const SpatialNode& nd) const {
        float dx = dist2<D_OBS>(x, nd.w_x);
        if (q_has_ctx && nd.has_ctx) return 0.85f * dx + 1.15f * dist2<D_CTX>(c, nd.w_c);
        if (!q_has_ctx && !nd.has_ctx) return dx;
        if (q_has_ctx && !nd.has_ctx) return 0.85f * dx + 2.30f;
        return 0.80f * dx + 0.30f;
    }

    float event_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                      bool q_has_ctx, int ev_idx) const {
        float dx = dist2<D_OBS>(x, slab.z_obs[ev_idx]);
        bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[ev_idx]) > 0.1f);
        if (q_has_ctx) return dx + (ev_has_ctx ? dist2<D_CTX>(c, slab.c_obs[ev_idx]) : 1.5f);
        return dx + (ev_has_ctx ? 0.18f : 0.0f);
    }

    int find_top_k_nodes(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                         bool q_has_ctx, int k_req, int* out_ids, float* out_d2) const {
        std::array<std::pair<float, int>, N_MAX> cands{};
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            cands[cnt++] = {node_dist2(x, c, q_has_ctx, nodes[i]), i};
        }
        int take = std::min(k_req, cnt);
        std::partial_sort(cands.begin(), cands.begin() + take, cands.begin() + cnt,
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int i = 0; i < take; ++i) { out_d2[i] = cands[i].first; out_ids[i] = cands[i].second; }
        return take;
    }

    struct RetrievedItem {
        float sharp_w, broad_w, d2, mag, cr;
        bool is_exc = false;
        float exc_base_rate = 1.0f;
        std::array<float, D_OUT> y;
    };

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input) { last_pred_valid = false; return pred; }

        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found_nodes = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        total_ops += num_nodes * (D_OBS + D_CTX) * 2;

        std::array<float, D_OUT> yS = S.predict(x, c, &total_ops);
        normalize_inplace<D_OUT>(yS);

        // Bimodal absent-context calibration on dedicated !has_ctx node
        if (!q_has_ctx && found_nodes > 0 && !nodes[top_nodes[0]].has_ctx &&
            nodes[top_nodes[0]].mode_w1 > 0.5f && nodes[top_nodes[0]].mode_w2 > 0.5f && top_d2[0] < 1.10f) {
            const auto& bnd = nodes[top_nodes[0]];
            pred.y_pred_1 = bnd.mode1; normalize_inplace<D_OUT>(pred.y_pred_1);
            pred.y_pred_2 = bnd.mode2; normalize_inplace<D_OUT>(pred.y_pred_2);
            pred.p_mode1 = clampf((bnd.mode_w1 + 1.5f) / (bnd.mode_w1 + bnd.mode_w2 + 3.0f), 0.001f, 0.999f);
            float msep = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
            pred.uncertainty = clampf(0.45f + 0.55f * msep, 0.15f, 1.0f);
            pred.priority = conseq_z.priority_from(bnd.mean_conseq_ema, pred.uncertainty);
            pred.y_horizon2 = pred.y_pred_1;
            last_pred = pred; last_pred_valid = true;
            return pred;
        }

        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }

        std::vector<RetrievedItem> items;
        items.reserve(128);
        float min_d2 = 1e9f;
        float node_spread = (found_nodes > 0) ? nodes[top_nodes[0]].spread_ema : 0.55f;
        float sharp_bw = std::max(0.26f, 0.55f * node_spread);

        auto process_event = [&](int ev_idx, float node_atten) {
            if (ev_idx < 0 || ev_idx >= MAX_EVENTS || slab.uid[ev_idx] == 0) return;
            if (seen_stamp[ev_idx] == query_stamp) return;
            seen_stamp[ev_idx] = query_stamp;
            float d2 = event_dist2(x, c, q_has_ctx, ev_idx);
            if (d2 < min_d2) min_d2 = d2;
            float sharp_k = std::exp(-d2 / (2.0f * sharp_bw * sharp_bw));
            float broad_k = std::exp(-d2 / (2.0f * 0.65f * 0.65f));
            if (slab.has_outcome[ev_idx]) {
                float cr = slab.credit_weight[ev_idx];
                float mag = slab.consequence_mag[ev_idx];
                float z_mag = conseq_z.z_score(mag);
                float mag_boost = (conseq_z.count >= 2 && z_mag > 2.2f) ? (1.0f + 0.8f * mag) : 1.0f;
                items.push_back({node_atten * sharp_k * cr * mag_boost + 1e-8f,
                                 node_atten * broad_k * std::min(cr, 1.0f) + 1e-8f,
                                 d2, mag, cr, false, 1.0f, slab.y_outcome[ev_idx]});
            }
            total_ops += (D_OBS + D_CTX + D_OUT) * 2;
        };

        for (int i = 0; i < found_nodes; ++i) {
            int nid = top_nodes[i];
            float atten = std::exp(-top_d2[i] / (2.0f * 0.75f * 0.75f));
            for (int j = 0; j < nodes[nid].list_count; ++j) {
                if (slab.uid[nodes[nid].ev_idx[j]] == nodes[nid].ev_uid[j]) process_event(nodes[nid].ev_idx[j], atten);
            }
        }

        for (int i = 0; i < exc_count; ++i) {
            if (!exc_bank[i].valid) continue;
            const auto& ex = exc_bank[i];
            uint64_t elapsed = (structured_obs_ticks > ex.first_struct_tick)
                                   ? (structured_obs_ticks - ex.first_struct_tick + 1)
                                   : 1;
            float emp_rate = clampf(ex.hit_count / static_cast<float>(std::max<uint64_t>(1, elapsed)), 0.001f, 0.999f);
            float dc2 = q_has_ctx ? dist2<D_CTX>(c, ex.c_obs) : 0.18f;
            float d2 = dist2<D_OBS>(x, ex.x_obs) + 1.6f * dc2;
            if (d2 < min_d2) min_d2 = d2;
            float exc_bw = std::max(0.38f, 0.70f * ex.spread_ema);
            float sharp_k = std::exp(-d2 / (2.0f * exc_bw * exc_bw));
            float broad_k = std::exp(-d2 / (2.0f * 0.65f * 0.65f));
            if (ex.ev_idx >= 0 && slab.uid[ex.ev_idx] == ex.ev_uid) seen_stamp[ex.ev_idx] = query_stamp;
            items.push_back({sharp_k * (1.0f + 1.2f * ex.consequence_mag) + 1e-8f,
                             broad_k * emp_rate + 1e-8f,
                             d2, ex.consequence_mag, 1.0f, true, emp_rate, ex.y_outcome});
        }

        std::array<float, D_OUT> y_ep1{}, y_ep2{};
        float p_mode1 = 1.0f, dispersion = 0.0f, max_mag = 1.0f, top_w_sum = 0.0f;
        bool best_is_exc = false;
        float best_exc_rate = 1.0f;

        if (!items.empty()) {
            int best_i = 0;
            for (int i = 1; i < static_cast<int>(items.size()); ++i)
                if (items[i].sharp_w > items[best_i].sharp_w) best_i = i;
            const auto& anchor = items[best_i].y;
            if (items[best_i].is_exc && items[best_i].d2 < 1.35f) {
                best_is_exc = true;
                best_exc_rate = items[best_i].exc_base_rate;
            }
            int best_2 = -1;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                if (cosine_sim<D_OUT>(items[i].y, anchor) < 0.35f) {
                    if (best_2 < 0 || items[i].sharp_w > items[best_2].sharp_w) best_2 = i;
                }
            }
            std::array<float, D_OUT> m1_acc{}, m2_acc{}, mean_all{};
            float w1_s = 0.0f, w2_s = 0.0f, w1_b = 0.0f, w2_b = 0.0f, w_all = 0.0f, mag_num = 0.0f, mag_den = 0.0f;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                float c1 = cosine_sim<D_OUT>(items[i].y, anchor);
                float c2 = (best_2 >= 0) ? cosine_sim<D_OUT>(items[i].y, items[best_2].y) : -1.0f;
                for (int o = 0; o < D_OUT; ++o) mean_all[o] += items[i].sharp_w * items[i].y[o];
                w_all += items[i].sharp_w;
                mag_num += items[i].sharp_w * items[i].mag;
                mag_den += items[i].sharp_w;
                if (c1 >= 0.35f || c1 >= c2) {
                    w1_s += items[i].sharp_w; w1_b += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m1_acc[o] += items[i].sharp_w * items[i].y[o];
                } else {
                    w2_s += items[i].sharp_w; w2_b += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m2_acc[o] += items[i].sharp_w * items[i].y[o];
                }
            }
            y_ep1 = (w1_s > 1e-8f) ? m1_acc : anchor;
            normalize_inplace<D_OUT>(y_ep1);
            y_ep2 = (w2_s > 1e-8f) ? m2_acc : y_ep1;
            normalize_inplace<D_OUT>(y_ep2);
            if (w_all > 1e-8f) {
                for (int o = 0; o < D_OUT; ++o) mean_all[o] /= w_all;
                dispersion = clampf(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
            }
            if (w1_b + w2_b > 1e-8f) p_mode1 = clampf(w1_b / (w1_b + w2_b), 0.001f, 0.999f);
            if (mag_den > 1e-8f) max_mag = mag_num / mag_den;
            top_w_sum = w1_s;
        } else {
            y_ep1 = yS; y_ep2 = yS;
        }

        if (best_is_exc) p_mode1 = best_exc_rate;

        float gate_F = 1.0f;
        if (q_has_ctx && !best_is_exc) {
            float gate_sigma = std::max(0.45f, 0.90f * node_spread);
            gate_F = std::exp(-(min_d2 * min_d2) / (2.0f * gate_sigma * gate_sigma));
            if (found_nodes > 0 && nodes[top_nodes[0]].has_ctx && dist2<D_CTX>(c, nodes[top_nodes[0]].w_c) > 0.45f) {
                gate_F *= 0.05f;
            }
            if (items.empty() || top_w_sum < 1e-6f) gate_F = 0.0f;
        }

        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = gate_F * y_ep1[o] + (1.0f - gate_F) * yS[o];
        }
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = y_ep2;
        pred.p_mode1 = p_mode1;

        float novelty = (min_d2 > 1e5f) ? 1.0f : (1.0f - std::exp(-min_d2 / 0.65f));
        float node_var = (found_nodes > 0) ? nodes[top_nodes[0]].irreducible_var_ema : 0.1f;
        pred.uncertainty = clampf(0.65f * dispersion + 0.25f * novelty + 0.10f * node_var, 0.001f, 1.0f);
        float node_surp = (found_nodes > 0) ? nodes[top_nodes[0]].surprise_ema : 0.0f;
        float surp = clampf(0.50f * dispersion + 0.30f * novelty + 0.20f * node_surp, 0.0f, 1.0f);
        pred.priority = conseq_z.priority_from(max_mag, surp);
        pred.y_horizon2 = pred.y_pred_1;
        last_pred = pred; last_pred_valid = true;
        return pred;
    }

    int alloc_observed_slot() {
        int idx = slab.obs_head;
        slab.obs_head = (slab.obs_head + 1) % MAX_OBS_EVENTS;
        if (slab.obs_count < MAX_OBS_EVENTS) ++slab.obs_count;
        return idx;
    }

    void retrospective_revise(int curr_idx, const std::array<float, D_OBS>& x,
                              const std::array<float, D_CTX>& c, bool q_has_ctx,
                              const std::array<float, D_OUT>& y_obs, float mag) {
        if (!cfg.use_reverse_rev || !q_has_ctx) return;
        int top_nodes[K_NEIGH]{}; float top_d2[K_NEIGH]{};
        int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }
        for (int i = 0; i < found; ++i) {
            const auto& nd = nodes[top_nodes[i]];
            for (int j = 0; j < nd.list_count; ++j) {
                int ev = nd.ev_idx[j];
                if (ev < 0 || ev == curr_idx || slab.uid[ev] != nd.ev_uid[j]) continue;
                if (seen_stamp[ev] == query_stamp) continue;
                seen_stamp[ev] = query_stamp;
                if (dist2<D_OBS>(x, slab.z_obs[ev]) > 1.25f) continue;
                if (dist2<D_CTX>(c, slab.c_obs[ev]) < 0.25f && slab.has_outcome[ev] &&
                    cosine_sim<D_OUT>(slab.y_outcome[ev], y_obs) < 0.20f) {
                    slab.credit_weight[ev] *= 0.12f;
                }
            }
        }
        slab.credit_weight[curr_idx] = 1.0f + 0.5f * std::min(mag, 3.0f);
        total_ops += found * NODE_LIST_CAP * D_OBS;
    }

    int maybe_sprout_node(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                          bool q_has_ctx, bool has_conseq, const std::array<float, D_OUT>& y_obs,
                          float err, float mag, bool is_high_salience, int nearest_nid, float nearest_d2) {
        if (num_nodes >= N_MAX) return -1;
        bool novelty_trigger = (!has_conseq && nearest_d2 > 0.70f);
        bool ctx_uncovered = (q_has_ctx && (!nodes[nearest_nid].has_ctx || dist2<D_CTX>(c, nodes[nearest_nid].w_c) > 0.50f));
        bool residual_trigger = (has_conseq && err >= 0.30f);
        if (!novelty_trigger && !residual_trigger && !ctx_uncovered) return -1;

        cand_buf[cand_head] = {true, x, c, y_obs, has_conseq ? err : 1.0f, mag};
        cand_head = (cand_head + 1) % MAX_CAND;

        int match_cnt = 0, ctx_match_cnt = 0;
        std::array<float, D_OBS> mean_x = x, ctx_mean_x = x;
        std::array<float, D_CTX> mean_c = c, ctx_mean_c = c;
        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = dist2<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? dist2<D_CTX>(c, cand_buf[i].c_obs) : (norm2<D_CTX>(cand_buf[i].c_obs) < 0.1f ? 0.0f : 1.0f);
            bool y_ok = !has_conseq || !q_has_ctx || (cosine_sim<D_OUT>(y_obs, cand_buf[i].y_obs) > 0.60f);
            if (dx + dc < 0.75f && y_ok) {
                if (++match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
            if (ctx_uncovered && q_has_ctx && norm2<D_CTX>(cand_buf[i].c_obs) > 0.1f && dc < 0.25f) {
                if (++ctx_match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) ctx_mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) ctx_mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
        }
        bool do_ctx_sprout = (ctx_uncovered && ctx_match_cnt >= 3);
        int req_hits = (is_high_salience || novelty_trigger) ? 2 : 3;
        if (!do_ctx_sprout && match_cnt < req_hits) return -1;

        if (do_ctx_sprout && match_cnt < req_hits) { mean_x = ctx_mean_x; mean_c = ctx_mean_c; }
        normalize_inplace<D_OBS>(mean_x);
        if (q_has_ctx) normalize_inplace<D_CTX>(mean_c);
        else mean_c.fill(0.0f);

        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].visit_count < 0.5f) {
                nodes[i].w_x = mean_x; nodes[i].w_c = mean_c;
                nodes[i].has_ctx = q_has_ctx; nodes[i].visit_count = 1.0f;
                return i;
            }
        }
        float d_nearest = node_dist2(mean_x, mean_c, q_has_ctx, nodes[nearest_nid]);
        float min_sep = is_high_salience ? 0.05f : 0.15f;
        if (!do_ctx_sprout && d_nearest < min_sep) return -1;

        int slot = -1;
        for (int i = 0; i < N_MAX; ++i) { if (!nodes[i].active) { slot = i; break; } }
        if (slot < 0) return -1;

        nodes[slot] = SpatialNode{};
        nodes[slot].active = true; nodes[slot].w_x = mean_x; nodes[slot].w_c = mean_c;
        nodes[slot].has_ctx = q_has_ctx; nodes[slot].visit_count = 1.0f;
        ++num_nodes; ++num_splits;

        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = dist2<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? dist2<D_CTX>(c, cand_buf[i].c_obs) : 0.0f;
            if ((do_ctx_sprout && dc < 0.25f) || (dx + dc < 0.75f)) cand_buf[i].valid = false;
        }
        return slot;
    }

    void observe_and_learn(const AgentInput& full_input, uint64_t tick) override {
        if (!full_input.has_input) { quiet_step(tick); return; }
        const auto& x = full_input.x_obs;
        const auto& c = full_input.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        bool is_high_salience = false;
        if (full_input.has_consequence) {
            conseq_z.observe(full_input.consequence_mag);
            is_high_salience = (conseq_z.count >= 2) ? (conseq_z.z_score(full_input.consequence_mag) > 2.2f)
                                                     : (full_input.consequence_mag > 2.0f);
            ++total_conseq_seen;
            auto ys = S.predict(x, c, &total_ops);
            normalize_inplace<D_OUT>(ys);
            float err_est = 1.0f - cosine_sim<D_OUT>(ys, full_input.y_obs);
            ReplayTransition smp{x, c, full_input.y_obs, full_input.consequence_mag, err_est, tick, q_has_ctx};
            if (replay_buf.size() < REPLAY_CAP) replay_buf.push_back(smp);
            else {
                uint64_t j = rng.next_u64() % total_conseq_seen;
                if (j < REPLAY_CAP) replay_buf[j] = smp;
            }
        }

        int top_nodes[K_NEIGH]{}; float top_d2[K_NEIGH]{};
        int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        int best_n = (found > 0) ? top_nodes[0] : 0;
        float best_d2 = (found > 0) ? top_d2[0] : 10.0f;

        float pred_err = 0.0f;
        if (full_input.has_consequence && last_pred_valid) {
            pred_err = clampf(1.0f - cosine_sim<D_OUT>(last_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }

        int sprouted_slot = maybe_sprout_node(x, c, q_has_ctx, full_input.has_consequence, full_input.y_obs,
                                              pred_err, full_input.consequence_mag, is_high_salience, best_n, best_d2);
        if (sprouted_slot >= 0) { best_n = sprouted_slot; best_d2 = 0.0f; }

        bool is_corroborated = (best_d2 < 1.15f) || (sprouted_slot >= 0) || is_high_salience;
        if (is_corroborated) ++structured_obs_ticks;

        int ev_idx = -1;
        uint64_t ev_uid = 0;
        if (is_corroborated || !full_input.has_consequence) {
            ev_idx = alloc_observed_slot();
            ev_uid = slab.next_uid++;
            slab.node_id[ev_idx] = static_cast<uint32_t>(best_n);
            slab.uid[ev_idx] = ev_uid;
            slab.z_obs[ev_idx] = x; slab.c_obs[ev_idx] = c;
            slab.tick[ev_idx] = tick; slab.provenance[ev_idx] = PROV_OBSERVED;
            slab.has_outcome[ev_idx] = full_input.has_consequence;
            slab.consequence_mag[ev_idx] = full_input.consequence_mag;
            slab.credit_weight[ev_idx] = 1.0f;
            slab.child_id[ev_idx] = -1; slab.child_uid[ev_idx] = 0;
            if (full_input.has_consequence) slab.y_outcome[ev_idx] = full_input.y_obs;
            else slab.y_outcome[ev_idx].fill(0.0f);
            slab.m_t[ev_idx] = std::max(full_input.consequence_mag * 0.25f, pred_err);
        }

        if (found > 0 && is_corroborated && ev_idx >= 0) {
            auto& nd = nodes[best_n];
            if (nd.visit_count < 0.5f) { nd.w_x = x; nd.w_c = c; nd.has_ctx = q_has_ctx; }
            else if ((!q_has_ctx && !nd.has_ctx) || (q_has_ctx && nd.has_ctx && dist2<D_CTX>(c, nd.w_c) < 0.45f)) {
                float eta = 0.06f / (1.0f + 0.1f * nd.visit_count);
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] = (1.0f - eta) * nd.w_x[d] + eta * x[d];
                normalize_inplace<D_OBS>(nd.w_x);
                if (q_has_ctx && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] = (1.0f - eta) * nd.w_c[d] + eta * c[d];
                    normalize_inplace<D_CTX>(nd.w_c);
                }
                nd.spread_ema = clampf(0.90f * nd.spread_ema + 0.10f * best_d2, 0.25f, 1.40f);
            }
            nd.visit_count += 1.0f;
            nd.add_handle(ev_idx, ev_uid, slab);
            if (found > 1 && top_d2[1] < 0.35f && nodes[top_nodes[1]].has_ctx == q_has_ctx) {
                nodes[top_nodes[1]].add_handle(ev_idx, ev_uid, slab);
            }
            if (full_input.has_consequence) {
                nd.irreducible_var_ema = 0.90f * nd.irreducible_var_ema + 0.10f * std::min(pred_err, 1.0f);
                nd.surprise_ema = 0.85f * nd.surprise_ema + 0.15f * clampf(pred_err * 0.6f, 0.0f, 1.0f);
                nd.mean_conseq_ema = 0.90f * nd.mean_conseq_ema + 0.10f * full_input.consequence_mag;
                if (!q_has_ctx && !nd.has_ctx) {
                    if (nd.mode_w1 == 0.0f) { nd.mode1 = full_input.y_obs; nd.mode_w1 = 1.0f; }
                    else {
                        float c1 = cosine_sim<D_OUT>(full_input.y_obs, nd.mode1);
                        float c2 = (nd.mode_w2 > 0.0f) ? cosine_sim<D_OUT>(full_input.y_obs, nd.mode2) : -1.0f;
                        if (nd.mode_w2 == 0.0f && c1 < 0.55f) { nd.mode2 = full_input.y_obs; nd.mode_w2 = 1.0f; }
                        else if (c1 >= c2) {
                            for (int o = 0; o < D_OUT; ++o) nd.mode1[o] = 0.8f * nd.mode1[o] + 0.2f * full_input.y_obs[o];
                            nd.mode_w1 = 0.99f * nd.mode_w1 + 1.0f; nd.mode_w2 *= 0.99f;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) nd.mode2[o] = 0.8f * nd.mode2[o] + 0.2f * full_input.y_obs[o];
                            nd.mode_w2 = 0.99f * nd.mode_w2 + 1.0f; nd.mode_w1 *= 0.99f;
                        }
                    }
                }
            }
        }

        if (full_input.has_consequence && is_corroborated) {
            if (is_high_salience) {
                int match_ex = -1;
                for (int i = 0; i < exc_count; ++i) {
                    if (!exc_bank[i].valid) continue;
                    bool same_exc = (dist2<D_CTX>(c, exc_bank[i].c_obs) < 0.25f) &&
                                    (dist2<D_OBS>(x, exc_bank[i].x_obs) < 1.30f ||
                                     cosine_sim<D_OUT>(full_input.y_obs, exc_bank[i].y_outcome) > 0.70f);
                    if (same_exc) { match_ex = i; break; }
                }
                if (match_ex >= 0) {
                    auto& ex = exc_bank[match_ex];
                    ex.hit_count += 1.0f;
                    float eta_ex = std::max(0.06f, 1.0f / ex.hit_count);
                    for (int d = 0; d < D_OBS; ++d) ex.x_obs[d] += eta_ex * (x[d] - ex.x_obs[d]);
                    normalize_inplace<D_OBS>(ex.x_obs);
                    for (int d = 0; d < D_CTX; ++d) ex.c_obs[d] += eta_ex * (c[d] - ex.c_obs[d]);
                    normalize_inplace<D_CTX>(ex.c_obs);
                    float d2_ex = dist2<D_OBS>(x, ex.x_obs) + 1.6f * dist2<D_CTX>(c, ex.c_obs);
                    ex.spread_ema = clampf(0.85f * ex.spread_ema + 0.15f * d2_ex, 0.25f, 1.50f);
                    ex.ev_idx = ev_idx; ex.ev_uid = ev_uid;
                    ex.y_outcome = full_input.y_obs;
                    ex.consequence_mag = 0.85f * ex.consequence_mag + 0.15f * full_input.consequence_mag;
                } else {
                    exc_bank[exc_head] = {true, ev_idx, ev_uid, x, c, full_input.y_obs,
                                          full_input.consequence_mag, 1.0f, structured_obs_ticks, 0.65f};
                    exc_head = (exc_head + 1) % MAX_EXCEPTIONS;
                    if (exc_count < MAX_EXCEPTIONS) ++exc_count;
                }
            }

            if (q_has_ctx && !is_high_salience && (conseq_z.count < 2 || conseq_z.z_score(full_input.consequence_mag) > -0.6f)) {
                S.update(x, c, full_input.y_obs, 0.0022f, 1e-4f, &total_ops);
            }
            if (pred_err > 0.65f && ev_idx >= 0) {
                retrospective_revise(ev_idx, x, c, q_has_ctx, full_input.y_obs, full_input.consequence_mag);
            }
        }

        if (ev_idx >= 0) { last_ev_idx = ev_idx; last_ev_uid = ev_uid; last_ev_tick = tick; }
        last_pred_valid = false;
    }

    void quiet_step(uint64_t tick) override {
        ++total_ticks;
        if (!cfg.use_quiet_consol || cfg.quiet_mode == 1) return; // PAUSED_CTRL

        constexpr int QUIET_REPS = 4;
        constexpr float QUIET_LR = 0.010f;

        if (cfg.quiet_mode == 4) { // UNIFORM_REPLAY
            if (replay_buf.empty()) return;
            for (int r = 0; r < QUIET_REPS; ++r) {
                const auto& smp = replay_buf[rng.randint(0, static_cast<int>(replay_buf.size()))];
                S.update(smp.x, smp.c, smp.y, QUIET_LR, 1e-4f, &total_ops);
            }
            return;
        }
        if (cfg.quiet_mode == 5) { // FILTERED_PRIORITY_REPLAY
            std::vector<int> clean_idx;
            std::vector<float> prios;
            float psum = 0.0f;
            for (size_t i = 0; i < replay_buf.size(); ++i) {
                const auto& smp = replay_buf[i];
                if (!smp.c_present) continue;
                float z = conseq_z.z_score(smp.mag);
                if (conseq_z.count >= 2 && (z > 2.0f || z < -0.6f)) continue;
                auto ys = S.predict(smp.x, smp.c, &total_ops);
                normalize_inplace<D_OUT>(ys);
                float err = 1.0f - cosine_sim<D_OUT>(ys, smp.y);
                float age = static_cast<float>(tick > smp.tick ? (tick - smp.tick) : 0);
                float recency = std::exp(-age / 400.0f);
                float pr = (0.15f + err) * (0.4f + recency);
                clean_idx.push_back(static_cast<int>(i));
                prios.push_back(pr);
                psum += pr;
            }
            if (clean_idx.empty()) return;
            for (int r = 0; r < QUIET_REPS; ++r) {
                float u = rng.uniform(0.0f, psum), acc = 0.0f;
                size_t ch = 0;
                for (size_t k = 0; k < clean_idx.size(); ++k) {
                    acc += prios[k]; if (acc >= u) { ch = k; break; }
                }
                const auto& smp = replay_buf[clean_idx[ch]];
                S.update(smp.x, smp.c, smp.y, QUIET_LR, 1e-4f, &total_ops);
            }
            return;
        }

        if (slab.obs_count == 0) return;

        std::vector<int> valid_pool;
        valid_pool.reserve(static_cast<size_t>(slab.obs_count));
        for (int i = 0; i < slab.obs_count; ++i) {
            if (slab.uid[i] == 0 || !slab.has_outcome[i]) continue;
            if (norm2<D_CTX>(slab.c_obs[i]) <= 0.1f) continue;
            float z = conseq_z.z_score(slab.consequence_mag[i]);
            if (conseq_z.count >= 2 && (z > 2.0f || z < -0.6f)) continue;
            if (slab.credit_weight[i] <= 0.5f) continue;
            valid_pool.push_back(i);
        }
        if (valid_pool.empty()) return;

        for (int r = 0; r < QUIET_REPS; ++r) {
            int best_idx = -1;
            float best_score = -1.0f;
            for (int probe = 0; probe < 10; ++probe) {
                int cand = valid_pool[rng.randint(0, static_cast<int>(valid_pool.size()))];
                int nid = static_cast<int>(slab.node_id[cand]);
                float rare_ctx_bonus = (nid < N_MAX && nodes[nid].active)
                                           ? (1.0f / (1.0f + 0.15f * nodes[nid].visit_count))
                                           : 0.5f;
                auto ys = S.predict(slab.z_obs[cand], slab.c_obs[cand], &total_ops);
                normalize_inplace<D_OUT>(ys);
                float live_disc = 1.0f - cosine_sim<D_OUT>(ys, slab.y_outcome[cand]);
                float score = (0.15f + live_disc) * slab.credit_weight[cand] * (0.4f + rare_ctx_bonus);
                if (score > best_score) { best_score = score; best_idx = cand; }
            }
            if (best_idx < 0) continue;

            int img_idx = MAX_OBS_EVENTS + slab.img_head;
            slab.img_head = (slab.img_head + 1) % MAX_IMG_SLOTS;
            if (slab.img_count < MAX_IMG_SLOTS) ++slab.img_count;
            slab.node_id[img_idx] = slab.node_id[best_idx];
            slab.uid[img_idx] = slab.next_uid++;
            slab.parent_id[img_idx] = -1; slab.parent_uid[img_idx] = 0;
            slab.child_id[img_idx] = -1; slab.child_uid[img_idx] = 0;
            slab.z_obs[img_idx] = slab.z_obs[best_idx];
            slab.c_obs[img_idx] = slab.c_obs[best_idx];
            slab.m_t[img_idx] = slab.m_t[best_idx];
            slab.tick[img_idx] = tick;
            slab.provenance[img_idx] = PROV_IMAGINED;
            slab.has_outcome[img_idx] = true;
            slab.y_outcome[img_idx] = slab.y_outcome[best_idx];
            slab.consequence_mag[img_idx] = slab.consequence_mag[best_idx];
            slab.credit_weight[img_idx] = slab.credit_weight[best_idx];

            if (cfg.quiet_mode == 2) {
                (void)S.predict(slab.z_obs[best_idx], slab.c_obs[best_idx], &total_ops);
                continue;
            }
            if (cfg.quiet_mode == 3) {
                int other = valid_pool[rng.randint(0, static_cast<int>(valid_pool.size()))];
                S.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[other], QUIET_LR, 1e-4f, &total_ops);
            } else {
                S.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[best_idx], QUIET_LR, 1e-4f, &total_ops);
            }
        }
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = num_nodes;
        st.total_params = static_cast<size_t>(num_nodes * (D_OBS + D_CTX)) + SlowBilinearManifoldTanh<S_RANK>::param_count();
        st.state_bytes = sizeof(*this) + replay_buf.capacity() * sizeof(ReplayTransition);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        st.num_splits = num_splits; st.num_merges = num_merges; st.num_prunes = num_prunes;
        st.effective_rank = static_cast<float>(S_RANK);
        return st;
    }
};

// ============================================================================
// Family C: HTLF (Hardware-Friendly Tiled Heterogeneous Law Field, n_tiles=16)
// ============================================================================
class HTLFAgent final : public IAgent {
public:
    static constexpr int NT = 16;
    static constexpr int TW = 32;
    static constexpr int K_ACT = 3;
    static constexpr int ML = 4;
    static constexpr int LT = 2;
    static constexpr int LB = 8;
    static constexpr int BC = 4;
    static constexpr int N_LAWS = 4;
    enum LawId { L0_FAST = 0, L1_PHASE = 1, L2_BRANCH = 2, L3_CONSOL = 3 };

    int quiet_arm = 0; // 0=SILENT_ACTIVE, 1=PAUSED, 2=FROZEN, 3=SHUFFLED, 4=UNIFORM_REPLAY, 5=FILTERED_PRIORITY_REPLAY
    static constexpr int REPLAY_CAP = 1792;
    Rng rng;
    ConseqZTracker conseq_z{};
    std::vector<ReplayTransition> replay_buf;
    uint64_t total_conseq_seen = 0;
    uint64_t obs_ticks = 0;
    std::vector<int> tile_hits;
    std::vector<uint64_t> tile_first_tick;
    std::vector<float> u_fast, z_re, z_im, h_pc, h_slow, meta_tag, elig_prev;
    std::vector<float> W_x, W_c, W_y, alt_y, replay_x, replay_c, replay_y, proto_x, proto_c;
    std::vector<float> g_tile, g_logits, hyst_accum, scalars;
    std::vector<int> links, lsh_buckets, lsh_counts, active_tiles;
    std::vector<float> link_w, active_weights;
    std::vector<uint8_t> cand_mark;
    std::array<std::array<float, D_OBS + D_CTX>, LT * 3> lsh_planes{};
    int cold_cursor = 0;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit HTLFAgent(uint64_t seed) : rng(seed) {
        replay_buf.reserve(REPLAY_CAP);
        tile_hits.assign(NT, 0);
        tile_first_tick.assign(NT, 0);
        u_fast.assign(NT * TW, 0.0f); z_re.assign(NT * TW, 0.0f); z_im.assign(NT * TW, 0.0f);
        h_pc.assign(NT * TW, 0.0f); h_slow.assign(NT * TW, 0.0f); meta_tag.assign(NT * TW, 0.0f);
        elig_prev.assign(NT * TW, 0.0f);
        W_x.resize(NT * D_OBS * TW); W_c.resize(NT * D_CTX * TW); W_y.assign(NT * D_OUT * TW, 0.0f);
        alt_y.assign(NT * D_OUT, 0.0f);
        replay_x.assign(NT * D_OBS, 0.0f); replay_c.assign(NT * D_CTX, 0.0f); replay_y.assign(NT * D_OUT, 0.0f);
        proto_x.resize(NT * D_OBS); proto_c.resize(NT * D_CTX);
        g_tile.resize(NT * N_LAWS); g_logits.assign(NT * N_LAWS, 0.0f); hyst_accum.assign(NT * N_LAWS, 0.0f);
        scalars.assign(NT * 8, 0.0f);
        links.assign(NT * ML, -1); link_w.assign(NT * ML, 0.0f);
        lsh_buckets.assign(LT * LB * BC, -1); lsh_counts.assign(LT * LB, 0);
        cand_mark.assign(NT, 0);

        float sx = 1.0f / std::sqrt(float(D_OBS)), sc = 1.0f / std::sqrt(float(D_CTX));
        for (int t = 0; t < NT; ++t) {
            for (int d = 0; d < D_OBS * TW; ++d) W_x[t * D_OBS * TW + d] = rng.normal(0.0f, sx);
            for (int d = 0; d < D_CTX * TW; ++d) W_c[t * D_CTX * TW + d] = rng.normal(0.0f, sc);
            float nx = 0.0f, nc = 0.0f;
            for (int d = 0; d < D_OBS; ++d) { float v = rng.normal(0.0f, 1.0f); proto_x[t * D_OBS + d] = v; nx += v * v; }
            nx = std::sqrt(std::max(1e-8f, nx));
            for (int d = 0; d < D_OBS; ++d) proto_x[t * D_OBS + d] /= nx;
            for (int d = 0; d < D_CTX; ++d) { float v = rng.normal(0.0f, 1.0f); proto_c[t * D_CTX + d] = v; nc += v * v; }
            nc = std::sqrt(std::max(1e-8f, nc));
            for (int d = 0; d < D_CTX; ++d) proto_c[t * D_CTX + d] /= nc;
            for (int l = 0; l < N_LAWS; ++l) g_tile[t * N_LAWS + l] = 0.25f;
            for (int l = 0; l < ML; ++l) { links[t * ML + l] = (t + l + 1) % NT; link_w[t * ML + l] = 0.25f; }
        }
        for (int p = 0; p < LT * 3; ++p) {
            for (int d = 0; d < D_OBS + D_CTX; ++d) lsh_planes[p][d] = rng.normal(0.0f, 1.0f);
        }
        for (int t = 0; t < NT; ++t) insert_lsh(t, &proto_x[t * D_OBS], &proto_c[t * D_CTX]);
        active_tiles = {0, 1, 2}; active_weights = {0.5f, 0.3f, 0.2f};
    }

    std::string name() const override { return "HTLF"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<HTLFAgent>(*this); }
    void set_quiet_arm(int arm_id, uint64_t reseed_base = 230799ULL) override {
        quiet_arm = arm_id;
        rng.reseed(reseed_base + static_cast<uint64_t>(arm_id) * 17ULL);
    }

    int compute_lsh_bucket(int table, const float* x, const float* c) const {
        int b = 0;
        for (int bit = 0; bit < 3; ++bit) {
            const auto& pl = lsh_planes[table * 3 + bit];
            float s = 0.0f;
            for (int d = 0; d < D_OBS; ++d) s += pl[d] * x[d];
            if (c) for (int d = 0; d < D_CTX; ++d) s += pl[D_OBS + d] * c[d];
            if (s >= 0.0f) b |= (1 << bit);
        }
        return b;
    }

    void insert_lsh(int tile, const float* x, const float* c) {
        for (int tbl = 0; tbl < LT; ++tbl) {
            int b = compute_lsh_bucket(tbl, x, c);
            int base = (tbl * LB + b) * BC;
            bool found = false;
            for (int s = 0; s < BC; ++s) if (lsh_buckets[base + s] == tile) { found = true; break; }
            if (!found) {
                int pos = lsh_counts[tbl * LB + b] % BC;
                lsh_buckets[base + pos] = tile;
                lsh_counts[tbl * LB + b]++;
            }
        }
    }

    AgentPrediction step_internal(const AgentInput& in, bool allow_plast, int shuffle_src_tile = -1) {
        double ops = 0.0;
        float c_norm2 = 0.0f;
        if (in.has_input) for (int d = 0; d < D_CTX; ++d) c_norm2 += in.c_obs[d] * in.c_obs[d];
        bool has_c = in.has_input && (c_norm2 > 1e-4f);

        int cands[32]{}; int n_cands = 0;
        auto push_cand = [&](int t) {
            if (t < 0 || t >= NT || cand_mark[t] || n_cands >= 32) return;
            cand_mark[t] = 1; cands[n_cands++] = t;
        };
        for (int t : active_tiles) {
            push_cand(t);
            for (int l = 0; l < ML; ++l) push_cand(links[t * ML + l]);
        }
        if (in.has_input) {
            for (int tbl = 0; tbl < LT; ++tbl) {
                int b = compute_lsh_bucket(tbl, in.x_obs.data(), has_c ? in.c_obs.data() : nullptr);
                int idx_base = (tbl * LB + b) * BC;
                for (int s = 0; s < BC; ++s) push_cand(lsh_buckets[idx_base + s]);
            }
            int tries = 0;
            int cur = cold_cursor;
            while (n_cands < std::min(NT, K_ACT + 4) && tries < NT) {
                push_cand(cur); cur = (cur + 1) % NT; ++tries;
            }
            if (allow_plast) cold_cursor = cur;
        }
        std::pair<float, int> scored[32]{};
        for (int i = 0; i < n_cands; ++i) {
            int t = cands[i];
            float sc = 0.0f;
            if (in.has_input) {
                float sx = 0.0f, sct = 0.0f;
                for (int d = 0; d < D_OBS; ++d) sx += in.x_obs[d] * proto_x[t * D_OBS + d];
                if (has_c) for (int d = 0; d < D_CTX; ++d) sct += in.c_obs[d] * proto_c[t * D_CTX + d];
                sc = sx + (has_c ? 0.75f * sct : 0.0f) - 0.15f * scalars[t * 8 + 0];
            } else {
                sc = 0.6f * scalars[t * 8 + 4] + 0.3f * scalars[t * 8 + 2] + 0.2f * scalars[t * 8 + 7];
            }
            scored[i] = {sc, t};
            cand_mark[t] = 0;
        }
        std::partial_sort(scored, scored + K_ACT, scored + n_cands, [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_s = scored[0].first, wsum = 0.0f;
        for (int k = 0; k < K_ACT; ++k) {
            active_tiles[k] = scored[k].second;
            active_weights[k] = std::exp((scored[k].first - max_s) / 0.25f);
            wsum += active_weights[k];
        }
        for (int k = 0; k < K_ACT; ++k) active_weights[k] /= std::max(1e-8f, wsum);
        ops += n_cands * (D_OBS + D_CTX) * 2;

        std::array<float, D_OUT> y_pred_acc{};
        float tile_r[K_ACT][TW]{}, tile_r_laws[K_ACT][N_LAWS][TW]{}, tile_y_preds[K_ACT][D_OUT]{}, tile_pc_mses[K_ACT]{};

        for (int k = 0; k < K_ACT; ++k) {
            const int t = active_tiles[k], u_off = t * TW;
            float drive_x[TW]{}, drive_c[TW]{};
            if (in.has_input) {
                for (int d = 0; d < D_OBS; ++d) {
                    const float* wx_row = &W_x[t * D_OBS * TW + d * TW];
                    for (int u = 0; u < TW; ++u) drive_x[u] += wx_row[u] * in.x_obs[d];
                }
                if (has_c) {
                    for (int d = 0; d < D_CTX; ++d) {
                        const float* wc_row = &W_c[t * D_CTX * TW + d * TW];
                        for (int u = 0; u < TW; ++u) drive_c[u] += wc_row[u] * in.c_obs[d];
                    }
                }
            }
            const float* gt = &g_tile[t * N_LAWS];
            float pc_mse = 0.0f;
            for (int u = 0; u < TW; ++u) {
                float dx = drive_x[u], dc = has_c ? std::tanh(drive_c[u]) : 0.0f;
                float u_next = 0.25f * u_fast[u_off + u] + (has_c ? (dx * (0.60f + 0.85f * dc) + 0.35f * dc) : dx);
                float r0 = std::tanh(u_next);
                float pc_err = dx - h_pc[u_off + u];
                pc_mse += pc_err * pc_err;
                float r1 = std::tanh(0.45f * z_re[u_off + u] + 0.70f * r0);
                float r2 = std::tanh(0.75f * r0 + 0.45f * std::tanh(1.1f * dx));
                float r3 = std::tanh(0.50f * h_slow[u_off + u] + 0.50f * r0);
                tile_r_laws[k][0][u] = r0; tile_r_laws[k][1][u] = r1; tile_r_laws[k][2][u] = r2; tile_r_laws[k][3][u] = r3;
                float r_mix = gt[0] * r0 + gt[1] * r1 + gt[2] * r2 + gt[3] * r3;
                tile_r[k][u] = r_mix;
                if (allow_plast) {
                    u_fast[u_off + u] = u_next;
                    z_re[u_off + u] = 0.85f * z_re[u_off + u] + 0.15f * r0;
                    h_pc[u_off + u] += 0.25f * pc_err;
                    h_slow[u_off + u] = 0.94f * h_slow[u_off + u] + 0.06f * r_mix;
                }
            }
            tile_pc_mses[k] = pc_mse / float(TW);
            for (int o = 0; o < D_OUT; ++o) {
                const float* wy_row = &W_y[t * D_OUT * TW + o * TW];
                float acc = 0.0f;
                for (int u = 0; u < TW; ++u) acc += wy_row[u] * tile_r[k][u];
                tile_y_preds[k][o] = acc;
                y_pred_acc[o] += active_weights[k] * acc;
            }
            ops += TW * (D_OBS + D_CTX + D_OUT) * 2;
        }

        AgentPrediction pred{};
        pred.y_pred_1 = y_pred_acc;
        normalize_inplace<D_OUT>(pred.y_pred_1);

        std::array<float, D_OUT> cand_alt{};
        float best_alt_sc = -1.0f;
        for (int k = 0; k < K_ACT; ++k) {
            std::array<float, D_OUT> yk{};
            for (int o = 0; o < D_OUT; ++o) yk[o] = tile_y_preds[k][o];
            normalize_inplace<D_OUT>(yk);
            float div = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, yk);
            float sc = active_weights[k] * (0.2f + div);
            if (sc > best_alt_sc) { best_alt_sc = sc; cand_alt = yk; }
        }
        int t0 = active_tiles[0];
        std::array<float, D_OUT> ay{};
        for (int o = 0; o < D_OUT; ++o) ay[o] = alt_y[t0 * D_OUT + o];
        if (norm2<D_OUT>(ay) > 0.1f && scalars[t0 * 8 + 5] > 0.15f) {
            normalize_inplace<D_OUT>(ay);
            if (!has_c || (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, ay)) > 0.45f) cand_alt = ay;
        }
        pred.y_pred_2 = cand_alt;
        normalize_inplace<D_OUT>(pred.y_pred_2);
        pred.y_horizon2 = pred.y_pred_1;

        float mode_sep = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2);
        float mean_pc_mse = 0.0f;
        for (int k = 0; k < K_ACT; ++k) mean_pc_mse += active_weights[k] * tile_pc_mses[k];
        float t0_err = scalars[t0 * 8 + 2];
        float expected_mag = (scalars[t0 * 8 + 7] > 0.5f) ? scalars[t0 * 8 + 4] : 1.0f;
        if (!in.has_input) {
            pred.p_mode1 = 0.5f;
            pred.uncertainty = 0.05f;
            pred.priority = conseq_z.priority_from(expected_mag, 0.05f);
        } else if (!has_c) {
            float wr = active_weights[0] / std::max(1e-5f, active_weights[0] + active_weights[1]);
            pred.p_mode1 = clampf(0.45f + 0.15f * (wr - 0.5f), 0.001f, 0.999f);
            pred.uncertainty = clampf(0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse, 0.001f, 1.0f);
            pred.priority = conseq_z.priority_from(expected_mag, pred.uncertainty);
        } else {
            float nov = std::clamp(mean_pc_mse * 8.0f, 0.0f, 1.0f);
            uint64_t elapsed = (obs_ticks > tile_first_tick[t0]) ? (obs_ticks - tile_first_tick[t0] + 1) : 1;
            float emp_rate = static_cast<float>(std::max(1, tile_hits[t0])) / static_cast<float>(std::max<uint64_t>(1, elapsed));
            float z_tile = conseq_z.z_score(expected_mag);
            if (conseq_z.count >= 2 && z_tile > 2.2f && tile_hits[t0] > 0) {
                pred.p_mode1 = clampf(emp_rate, 0.001f, 0.999f);
            } else {
                pred.p_mode1 = clampf(0.96f - 0.45f * nov - 0.25f * t0_err, 0.001f, 0.999f);
            }
            pred.uncertainty = clampf(0.05f + 0.70f * nov + 0.55f * t0_err, 0.001f, 1.0f);
            float surp = clampf(0.55f * nov + 0.45f * t0_err, 0.0f, 1.0f);
            pred.priority = conseq_z.priority_from(expected_mag, surp);
        }

        if (allow_plast) {
            if (in.has_input) {
                ++obs_ticks;
                if (tile_hits[t0] == 0) tile_first_tick[t0] = obs_ticks;
                tile_hits[t0] += 1;
            }
            if (in.has_input && in.has_consequence) {
                conseq_z.observe(in.consequence_mag);
                ++total_conseq_seen;
                float gerr = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, in.y_obs);
                ReplayTransition smp{in.x_obs, in.c_obs, in.y_obs, in.consequence_mag, gerr, obs_ticks, has_c};
                if (replay_buf.size() < REPLAY_CAP) replay_buf.push_back(smp);
                else {
                    uint64_t j = rng.next_u64() % total_conseq_seen;
                    if (j < REPLAY_CAP) replay_buf[j] = smp;
                }
            }
            for (int k = 0; k < K_ACT; ++k) {
                int t = active_tiles[k];
                scalars[t * 8 + 0] = std::clamp(0.92f * scalars[t * 8 + 0] + 0.12f * active_weights[k], 0.0f, 1.0f);
                scalars[t * 8 + 1] = 0.995f * scalars[t * 8 + 1] + 0.005f * (k == 0 ? 1.0f : 0.0f);
                if (in.has_input && k == 0) {
                    float p_lr = in.has_consequence ? (0.04f * std::min(2.5f, in.consequence_mag)) : 0.02f;
                    float nx = 0.0f;
                    for (int d = 0; d < D_OBS; ++d) {
                        proto_x[t * D_OBS + d] = (1.0f - p_lr) * proto_x[t * D_OBS + d] + p_lr * in.x_obs[d];
                        nx += proto_x[t * D_OBS + d] * proto_x[t * D_OBS + d];
                    }
                    nx = std::sqrt(std::max(1e-8f, nx));
                    for (int d = 0; d < D_OBS; ++d) proto_x[t * D_OBS + d] /= nx;
                    if (has_c) {
                        float nc = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) {
                            proto_c[t * D_CTX + d] = (1.0f - p_lr) * proto_c[t * D_CTX + d] + p_lr * in.c_obs[d];
                            nc += proto_c[t * D_CTX + d] * proto_c[t * D_CTX + d];
                        }
                        nc = std::sqrt(std::max(1e-8f, nc));
                        for (int d = 0; d < D_CTX; ++d) proto_c[t * D_CTX + d] /= nc;
                    }
                    insert_lsh(t, &proto_x[t * D_OBS], &proto_c[t * D_CTX]);
                }
            }

            if (in.has_consequence) {
                float mag = std::clamp(in.consequence_mag, 0.25f, 4.5f);
                float gcos = cosine_sim<D_OUT>(pred.y_pred_1, in.y_obs);
                float gerr = 1.0f - gcos;
                if (!has_c && gcos < 0.60f) {
                    for (int o = 0; o < D_OUT; ++o) alt_y[t0 * D_OUT + o] = 0.70f * alt_y[t0 * D_OUT + o] + 0.30f * in.y_obs[o];
                    scalars[t0 * 8 + 5] = std::min(1.0f, scalars[t0 * 8 + 5] + 0.25f);
                }
                if (mag >= 0.8f && (mag > scalars[t0 * 8 + 4] || scalars[t0 * 8 + 7] < 0.5f || gerr > 0.35f)) {
                    for (int d = 0; d < D_OBS; ++d) replay_x[t0 * D_OBS + d] = in.x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) replay_c[t0 * D_CTX + d] = in.c_obs[d];
                    for (int o = 0; o < D_OUT; ++o) replay_y[t0 * D_OUT + o] = in.y_obs[o];
                    scalars[t0 * 8 + 4] = mag; scalars[t0 * 8 + 7] = 1.0f;
                }
                float lr_base = (mag < 0.75f) ? 0.04f : (0.12f * std::sqrt(mag));
                for (int k = 0; k < K_ACT; ++k) {
                    int t = active_tiles[k], wy_off = t * D_OUT * TW, u_off = t * TW;
                    float tile_lr = lr_base * active_weights[k] * (k == 0 && mag > 1.5f ? 1.8f : 1.0f);
                    scalars[t * 8 + 2] = 0.85f * scalars[t * 8 + 2] + 0.15f * gerr;
                    if (scalars[t * 8 + 2] > 0.35f) for (int u = 0; u < TW; ++u) meta_tag[u_off + u] *= 0.82f;
                    float rn2 = 1e-4f; for (int u = 0; u < TW; ++u) rn2 += tile_r[k][u] * tile_r[k][u];
                    float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                    for (int o = 0; o < D_OUT; ++o) {
                        float* wy_row = &W_y[wy_off + o * TW];
                        float terr = in.y_obs[o] - 0.65f * tile_y_preds[k][o] - 0.35f * pred.y_pred_1[o];
                        for (int u = 0; u < TW; ++u) {
                            float prot = (mag > 1.5f && k > 0) ? (1.0f - 0.75f * meta_tag[u_off + u]) : (1.0f - 0.35f * meta_tag[u_off + u]);
                            wy_row[u] = 0.9988f * wy_row[u] + tile_lr * prot * terr * tile_r[k][u] * inv_rn;
                        }
                    }
                    // Learned law gating update
                    float err_l[N_LAWS]{}, mean_err = 0.0f;
                    for (int l = 0; l < N_LAWS; ++l) {
                        std::array<float, D_OUT> yl{};
                        for (int o = 0; o < D_OUT; ++o) {
                            const float* wy_row = &W_y[wy_off + o * TW];
                            for (int u = 0; u < TW; ++u) yl[o] += wy_row[u] * tile_r_laws[k][l][u];
                        }
                        normalize_inplace<D_OUT>(yl);
                        err_l[l] = 1.0f - cosine_sim<D_OUT>(yl, in.y_obs);
                        mean_err += err_l[l];
                    }
                    mean_err /= float(N_LAWS);
                    float* ha = &hyst_accum[t * N_LAWS]; float* gl = &g_logits[t * N_LAWS]; float* gt = &g_tile[t * N_LAWS];
                    for (int l = 0; l < N_LAWS; ++l) {
                        ha[l] = 0.85f * ha[l] + 0.15f * 0.85f * (mean_err - err_l[l]);
                        if (std::abs(ha[l]) > 0.06f) {
                            float eff = ha[l] - std::copysign(0.06f, ha[l]);
                            gl[l] = std::clamp(0.992f * gl[l] + 0.35f * eff, -1.2f, 1.2f);
                        } else gl[l] *= 0.994f;
                    }
                    float mgl = *std::max_element(gl, gl + N_LAWS), gs = 0.0f;
                    for (int l = 0; l < N_LAWS; ++l) { gt[l] = std::exp((gl[l] - mgl) / 0.65f); gs += gt[l]; }
                    for (int l = 0; l < N_LAWS; ++l) gt[l] /= gs;
                }
            } else if (!in.has_input) {
                for (int k = 0; k < K_ACT; ++k) {
                    int t = active_tiles[k], wy_off = t * D_OUT * TW;
                    float g_l3 = g_tile[t * N_LAWS + L3_CONSOL];
                    if (scalars[t * 8 + 7] > 0.5f && (g_l3 > 0.08f || quiet_arm == 4)) {
                        float rx_drive[TW]{}, sc_buf[TW]{};
                        float rc_norm = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) rc_norm += replay_c[t * D_CTX + d] * replay_c[t * D_CTX + d];
                        bool has_rc = rc_norm > 1e-4f;
                        for (int d = 0; d < D_OBS; ++d) {
                            const float* wx_row = &W_x[t * D_OBS * TW + d * TW];
                            for (int u = 0; u < TW; ++u) rx_drive[u] += wx_row[u] * replay_x[t * D_OBS + d];
                        }
                        if (has_rc) {
                            for (int d = 0; d < D_CTX; ++d) {
                                const float* wc_row = &W_c[t * D_CTX * TW + d * TW];
                                for (int u = 0; u < TW; ++u) sc_buf[u] += wc_row[u] * replay_c[t * D_CTX + d];
                            }
                        }
                        float r_rep[TW]{}, rn2 = 1e-4f;
                        for (int u = 0; u < TW; ++u) {
                            float tc = has_rc ? std::tanh(sc_buf[u]) : 0.0f;
                            r_rep[u] = std::tanh(rx_drive[u] * (0.60f + 0.85f * tc) + 0.35f * tc);
                            rn2 += r_rep[u] * r_rep[u];
                        }
                        float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                        float q_lr = (quiet_arm == 4) ? 0.015f : (0.03f * g_l3 * active_weights[k]);
                        int src_t = (shuffle_src_tile >= 0) ? shuffle_src_tile : t;
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + o * TW];
                            float yr = 0.0f;
                            for (int u = 0; u < TW; ++u) yr += wy_row[u] * r_rep[u];
                            float err = replay_y[src_t * D_OUT + o] - yr;
                            for (int u = 0; u < TW; ++u) wy_row[u] += q_lr * err * r_rep[u] * inv_rn;
                        }
                        if (quiet_arm == 0) {
                            for (int u = 0; u < TW; ++u) meta_tag[t * TW + u] = std::min(0.85f, meta_tag[t * TW + u] + 0.008f * g_l3);
                        }
                    }
                }
            }
        }
        total_ops += ops; ++ops_ticks;
        return pred;
    }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        return step_internal(obs_only, false);
    }
    void observe_and_learn(const AgentInput& input, uint64_t) override {
        (void)step_internal(input, true);
    }
    void quiet_step(uint64_t tick) override {
        if (quiet_arm == 1) return; // PAUSED_CTRL
        if (quiet_arm == 4 || quiet_arm == 5) {
            if (replay_buf.empty()) return;
            double ops = 0.0;
            std::vector<int> clean_idx;
            std::vector<float> prios;
            float psum = 0.0f;
            if (quiet_arm == 5) {
                for (size_t i = 0; i < replay_buf.size(); ++i) {
                    const auto& smp = replay_buf[i];
                    if (!smp.c_present) continue;
                    float z = conseq_z.z_score(smp.mag);
                    if (conseq_z.count >= 2 && (z > 2.0f || z < -0.6f)) continue;
                    float age = static_cast<float>(obs_ticks > smp.tick ? (obs_ticks - smp.tick) : 0);
                    float pr = (0.15f + smp.err) * (0.4f + std::exp(-age / 400.0f));
                    clean_idx.push_back(static_cast<int>(i));
                    prios.push_back(pr);
                    psum += pr;
                }
                if (clean_idx.empty()) return;
            }
            for (int r = 0; r < 4; ++r) {
                int sidx = 0;
                if (quiet_arm == 4) {
                    sidx = rng.randint(0, static_cast<int>(replay_buf.size()));
                } else {
                    float u = rng.uniform(0.0f, psum), acc = 0.0f;
                    size_t ch = 0;
                    for (size_t k = 0; k < clean_idx.size(); ++k) {
                        acc += prios[k]; if (acc >= u) { ch = k; break; }
                    }
                    sidx = clean_idx[ch];
                }
                const auto& smp = replay_buf[sidx];
                int best_t = 0; float best_s = -1e9f;
                for (int t = 0; t < NT; ++t) {
                    float s = 0.0f;
                    for (int d = 0; d < D_OBS; ++d) s += smp.x[d] * proto_x[t * D_OBS + d];
                    if (smp.c_present) for (int d = 0; d < D_CTX; ++d) s += 0.75f * smp.c[d] * proto_c[t * D_CTX + d];
                    if (s > best_s) { best_s = s; best_t = t; }
                }
                float rx_drive[TW]{}, sc_buf[TW]{}, r_rep[TW]{}, rn2 = 1e-4f;
                for (int d = 0; d < D_OBS; ++d) {
                    const float* wx_row = &W_x[best_t * D_OBS * TW + d * TW];
                    for (int u = 0; u < TW; ++u) rx_drive[u] += wx_row[u] * smp.x[d];
                }
                if (smp.c_present) {
                    for (int d = 0; d < D_CTX; ++d) {
                        const float* wc_row = &W_c[best_t * D_CTX * TW + d * TW];
                        for (int u = 0; u < TW; ++u) sc_buf[u] += wc_row[u] * smp.c[d];
                    }
                }
                for (int u = 0; u < TW; ++u) {
                    float tc = smp.c_present ? std::tanh(sc_buf[u]) : 0.0f;
                    r_rep[u] = std::tanh(rx_drive[u] * (0.60f + 0.85f * tc) + 0.35f * tc);
                    rn2 += r_rep[u] * r_rep[u];
                }
                float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                for (int o = 0; o < D_OUT; ++o) {
                    float* wy_row = &W_y[best_t * D_OUT * TW + o * TW];
                    float yr = 0.0f;
                    for (int u = 0; u < TW; ++u) yr += wy_row[u] * r_rep[u];
                    float err = smp.y[o] - yr;
                    for (int u = 0; u < TW; ++u) wy_row[u] += 0.015f * err * r_rep[u] * inv_rn;
                }
                ops += TW * (D_OBS + D_CTX + D_OUT) * 2;
            }
            total_ops += ops; ++ops_ticks;
            return;
        }
        AgentInput qi{}; qi.has_input = false;
        if (quiet_arm == 2) { (void)step_internal(qi, false); return; } // FROZEN
        if (quiet_arm == 3) {
            int src = rng.randint(0, NT);
            (void)step_internal(qi, true, src);
            return;
        }
        (void)step_internal(qi, true);
        (void)tick;
    }
    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = NT;
        st.total_params = static_cast<size_t>(NT * (D_OBS * TW + D_CTX * TW + D_OUT * TW + D_OBS + D_CTX + N_LAWS));
        st.state_bytes = sizeof(*this) + W_x.size() * 4 + W_c.size() * 4 + W_y.size() * 4;
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = float(K_ACT);
        return st;
    }
};

// ============================================================================
// Baseline 1: BASE_VANILLA_GNG_PRED
// ============================================================================
class VanillaGNGPredAgent final : public IAgent {
public:
    static constexpr int N_0 = 4, N_MAX = 96, D_IN = D_OBS + D_CTX, LAMBDA = 18, MAX_AGE = 50;
    struct Node {
        bool active = false; int hits = 0; std::array<float, D_IN> w{}; float error_acc = 0.0f;
        std::array<std::array<float, D_IN + 1>, D_OUT> W{};
    };
    Rng rng; std::array<Node, N_MAX> nodes{}; std::array<std::array<int, N_MAX>, N_MAX> edges{};
    int steps = 0; double total_ops = 0.0; uint64_t ops_ticks = 0;

    explicit VanillaGNGPredAgent(uint64_t seed) : rng(seed) {
        for (int i = 0; i < N_MAX; ++i) edges[i].fill(-1);
        for (int i = 0; i < N_0; ++i) {
            nodes[i].active = true;
            for (int d = 0; d < D_IN; ++d) nodes[i].w[d] = rng.normal(0.0f, 0.1f);
        }
        for (int i = 0; i < N_0; ++i) { int j = (i + 1) % N_0; edges[i][j] = edges[j][i] = 0; }
    }
    std::string name() const override { return "BASE_VANILLA_GNG_PRED"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<VanillaGNGPredAgent>(*this); }
    static std::array<float, D_IN> concat_in(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c) {
        std::array<float, D_IN> z{};
        for (int i = 0; i < D_OBS; ++i) z[i] = x[i];
        for (int i = 0; i < D_CTX; ++i) z[D_OBS + i] = c[i];
        return z;
    }
    std::array<float, D_OUT> eval_node(const Node& nd, const std::array<float, D_IN>& z, double* ops) const {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = nd.W[o][D_IN];
            for (int i = 0; i < D_IN; ++i) acc += nd.W[o][i] * z[i];
            y[o] = acc;
        }
        if (ops) *ops += static_cast<double>(D_OUT * (D_IN + 1));
        return y;
    }
    void find_top2(const std::array<float, D_IN>& z, bool c_present, int& s1, int& s2, float& d1) const {
        s1 = s2 = -1; d1 = 1e9f; float d2 = 1e9f;
        int lim = c_present ? D_IN : D_OBS;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            float d = 0.0f;
            for (int k = 0; k < lim; ++k) { float diff = z[k] - nodes[i].w[k]; d += diff * diff; }
            if (d < d1) { d2 = d1; s2 = s1; d1 = d; s1 = i; }
            else if (d < d2) { d2 = d; s2 = i; }
        }
    }
    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        auto z = concat_in(obs_only.x_obs, obs_only.c_obs);
        bool c_present = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        int s1 = -1, s2 = -1; float d1 = 0.0f;
        find_top2(z, c_present, s1, s2, d1);
        ops += static_cast<double>(N_MAX * D_IN);
        if (s1 >= 0) pred.y_pred_1 = eval_node(nodes[s1], z, &ops);
        pred.y_pred_2 = (s2 >= 0) ? eval_node(nodes[s2], z, &ops) : pred.y_pred_1;
        pred.y_horizon2 = pred.y_pred_1;
        pred.p_mode1 = c_present ? clampf(1.0f - 0.3f * d1, 0.1f, 0.99f) : 0.5f;
        pred.uncertainty = clampf(0.4f * d1, 0.01f, 1.0f);
        pred.priority = pred.uncertainty;
        total_ops += ops; ++ops_ticks;
        return pred;
    }
    void observe_and_learn(const AgentInput& input, uint64_t) override {
        if (!input.has_input) return;
        ++steps; double ops = 0.0;
        auto z = concat_in(input.x_obs, input.c_obs);
        bool c_present = (norm2<D_CTX>(input.c_obs) > 0.1f);
        int s1 = -1, s2 = -1; float d1 = 0.0f;
        find_top2(z, c_present, s1, s2, d1);
        if (s1 < 0) return;
        for (int i = 0; i < N_MAX; ++i) if (nodes[i].active) nodes[i].error_acc *= 0.995f;
        nodes[s1].hits += 1;
        for (int k = 0; k < D_IN; ++k) nodes[s1].w[k] += 0.06f * (z[k] - nodes[s1].w[k]);
        for (int j = 0; j < N_MAX; ++j) {
            if (edges[s1][j] >= 0) {
                for (int k = 0; k < D_IN; ++k) nodes[j].w[k] += 0.008f * (z[k] - nodes[j].w[k]);
                edges[s1][j] = edges[j][s1] = edges[s1][j] + 1;
                if (edges[s1][j] > MAX_AGE) edges[s1][j] = edges[j][s1] = -1;
            }
        }
        if (s2 >= 0 && s2 != s1) edges[s1][s2] = edges[s2][s1] = 0;
        if (input.has_consequence) {
            auto yh = eval_node(nodes[s1], z, &ops);
            float e2 = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                float e = input.y_obs[o] - yh[o]; e2 += e * e;
                nodes[s1].W[o][D_IN] += 0.15f * e;
                for (int k = 0; k < D_IN; ++k) nodes[s1].W[o][k] += 0.15f * e * z[k];
            }
            nodes[s1].error_acc += e2;
            ops += static_cast<double>(D_OUT * (D_IN + 1) * 2);
        }
        if (steps % LAMBDA == 0) {
            int q = -1, free_slot = -1; float max_e = -1.0f;
            for (int i = 0; i < N_MAX; ++i) {
                if (nodes[i].active) { if (nodes[i].error_acc > max_e) { max_e = nodes[i].error_acc; q = i; } }
                else if (free_slot < 0) free_slot = i;
            }
            if (free_slot >= 0 && q >= 0 && max_e > 0.25f) {
                int f = -1; float fe = -1.0f;
                for (int j = 0; j < N_MAX; ++j)
                    if (edges[q][j] >= 0 && nodes[j].active && nodes[j].error_acc > fe) { fe = nodes[j].error_acc; f = j; }
                if (f < 0) f = s2 >= 0 ? s2 : q;
                Node& nr = nodes[free_slot]; nr = Node{}; nr.active = true;
                for (int k = 0; k < D_IN; ++k) nr.w[k] = 0.5f * (nodes[q].w[k] + nodes[f].w[k]);
                for (int o = 0; o < D_OUT; ++o) for (int k = 0; k <= D_IN; ++k) nr.W[o][k] = 0.5f * (nodes[q].W[o][k] + nodes[f].W[o][k]);
                nodes[q].error_acc *= 0.5f; nodes[f].error_acc *= 0.5f; nr.error_acc = nodes[q].error_acc;
                edges[q][f] = edges[f][q] = -1;
                edges[q][free_slot] = edges[free_slot][q] = 0;
                edges[f][free_slot] = edges[free_slot][f] = 0;
            }
        }
        total_ops += ops; ++ops_ticks;
    }
    void quiet_step(uint64_t) override {}
    AgentStats stats() const override {
        AgentStats st{}; int ac = 0, ec = 0;
        for (int i = 0; i < N_MAX; ++i) if (nodes[i].active) { ++ac; for (int j = i + 1; j < N_MAX; ++j) if (nodes[j].active && edges[i][j] >= 0) ++ec; }
        st.num_nodes = ac; st.num_edges = ec;
        st.total_params = static_cast<size_t>(ac * (D_IN + D_OUT * (D_IN + 1)));
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        return st;
    }
};

// ============================================================================
// Baseline 2: BASE_FIXED_BILINEAR (SlowBilinearManifoldTanh<24> + error-calibrated
// uncertainty, p_mode1, and running-z-score priority)
// ============================================================================
class FixedBilinearAgent final : public IAgent {
public:
    static constexpr int RANK = 24;
    struct LinearScalarHead {
        std::array<float, D_OBS + D_CTX + 1> w{}, m{}, v{};
        uint64_t t = 0;
        float eval(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c) const {
            float acc = w[D_OBS + D_CTX];
            for (int i = 0; i < D_OBS; ++i) acc += w[i] * x[i];
            for (int i = 0; i < D_CTX; ++i) acc += w[D_OBS + i] * c[i];
            return acc;
        }
        void update(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                    float g_out, float lr = 0.01f) {
            ++t;
            float b1c = 1.0f - std::pow(0.9f, static_cast<float>(t));
            float b2c = 1.0f - std::pow(0.999f, static_cast<float>(t));
            auto upd = [&](int idx, float xi) {
                float g = g_out * xi + 1e-4f * w[idx];
                m[idx] = 0.9f * m[idx] + 0.1f * g;
                v[idx] = 0.999f * v[idx] + 0.001f * g * g;
                w[idx] -= lr * (m[idx] / b1c) / (std::sqrt(v[idx] / b2c) + 1e-8f);
            };
            for (int i = 0; i < D_OBS; ++i) upd(i, x[i]);
            for (int i = 0; i < D_CTX; ++i) upd(D_OBS + i, c[i]);
            upd(D_OBS + D_CTX, 1.0f);
        }
    };

    Rng rng;
    SlowBilinearManifoldTanh<RANK> net, alt_head;
    LinearScalarHead err_head, p_head, mag_head;
    ConseqZTracker conseq_z{};
    double total_ops = 0.0; uint64_t ops_ticks = 0;

    explicit FixedBilinearAgent(uint64_t seed) : rng(seed) {
        net.init(rng);
        alt_head.init(rng);
        mag_head.w[D_OBS + D_CTX] = 1.0f;
    }
    std::string name() const override { return "BASE_FIXED_BILINEAR"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<FixedBilinearAgent>(*this); }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        pred.y_pred_1 = net.predict(obs_only.x_obs, obs_only.c_obs, &ops);
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = alt_head.predict(obs_only.x_obs, obs_only.c_obs, &ops);
        normalize_inplace<D_OUT>(pred.y_pred_2);
        pred.y_horizon2 = pred.y_pred_1;

        float ens_disagree = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
        float err_pred = clampf(sigmoidf(err_head.eval(obs_only.x_obs, obs_only.c_obs)), 0.0f, 1.0f);
        float mag_pred = std::max(0.0f, mag_head.eval(obs_only.x_obs, obs_only.c_obs));
        pred.uncertainty = clampf(0.55f * err_pred + 0.45f * ens_disagree, 0.001f, 1.0f);
        pred.p_mode1 = clampf(sigmoidf(p_head.eval(obs_only.x_obs, obs_only.c_obs)), 0.001f, 0.999f);
        pred.priority = conseq_z.priority_from(mag_pred, pred.uncertainty);
        ops += static_cast<double>(3 * (D_OBS + D_CTX + 1));
        total_ops += ops; ++ops_ticks;
        return pred;
    }
    void observe_and_learn(const AgentInput& input, uint64_t) override {
        if (!input.has_input) return;
        double ops = 0.0;
        if (input.has_consequence) {
            conseq_z.observe(input.consequence_mag);
            auto y1 = net.predict(input.x_obs, input.c_obs, &ops);
            auto y2 = alt_head.predict(input.x_obs, input.c_obs, &ops);
            std::array<float, D_OUT> y1n = y1, y2n = y2;
            normalize_inplace<D_OUT>(y1n);
            normalize_inplace<D_OUT>(y2n);
            bool cp = (norm2<D_CTX>(input.c_obs) > 0.1f);
            float e1 = clampf(0.5f * (1.0f - cosine_sim<D_OUT>(y1n, input.y_obs)), 0.0f, 1.0f);
            float p_tgt = cp ? clampf(1.0f - e1, 0.001f, 0.999f)
                             : (mse<D_OUT>(y1n, input.y_obs) <= mse<D_OUT>(y2n, input.y_obs) ? 1.0f : 0.0f);
            err_head.update(input.x_obs, input.c_obs, sigmoidf(err_head.eval(input.x_obs, input.c_obs)) - e1, 0.015f);
            p_head.update(input.x_obs, input.c_obs, sigmoidf(p_head.eval(input.x_obs, input.c_obs)) - p_tgt, 0.015f);
            float mag_err = clampf(mag_head.eval(input.x_obs, input.c_obs) - input.consequence_mag, -4.0f, 4.0f);
            mag_head.update(input.x_obs, input.c_obs, mag_err, 0.015f);

            if (!cp && mse<D_OUT>(y2, input.y_obs) < mse<D_OUT>(y1, input.y_obs)) {
                alt_head.update(input.x_obs, input.c_obs, input.y_obs, 0.012f, 1e-4f, &ops);
            } else {
                net.update(input.x_obs, input.c_obs, input.y_obs, 0.012f, 1e-4f, &ops);
                if (cp) alt_head.update(input.x_obs, input.c_obs, input.y_obs, 0.004f, 1e-4f, &ops);
            }
            ops += static_cast<double>(3 * (D_OBS + D_CTX + 1) * 2);
        }
        total_ops += ops; ++ops_ticks;
    }
    void quiet_step(uint64_t) override {}
    AgentStats stats() const override {
        AgentStats st{}; st.num_nodes = 1;
        st.total_params = 2 * SlowBilinearManifoldTanh<RANK>::param_count() + 3 * static_cast<size_t>(D_OBS + D_CTX + 1);
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = float(RANK);
        return st;
    }
};

// ============================================================================
// Baseline 3: BASE_FLAT_KNN
// ============================================================================
class BaseFlatKNN final : public IAgent {
public:
    static constexpr int CAP = 512;
    struct Ep { bool valid = false; std::array<float, D_OBS> x{}; std::array<float, D_CTX> c{}; std::array<float, D_OUT> y{}; float mag = 0.0f; };
    std::array<Ep, CAP> buf{};
    int head = 0, count = 0; double total_ops = 0.0; uint64_t total_ticks = 0;

    std::string name() const override { return "BASE_FLAT_KNN"; }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<BaseFlatKNN>(*this); }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input || count == 0) return pred;
        bool q_has_ctx = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        std::array<float, D_OUT> y1{}, y2{}, mean_all{};
        float wsum = 0.0f, best_w = -1.0f; int best_i = -1;
        std::array<float, CAP> ws{};
        for (int i = 0; i < count; ++i) {
            if (!buf[i].valid) continue;
            float d2 = dist2<D_OBS>(obs_only.x_obs, buf[i].x);
            bool ev_has_ctx = (norm2<D_CTX>(buf[i].c) > 0.1f);
            if (q_has_ctx) d2 += ev_has_ctx ? dist2<D_CTX>(obs_only.c_obs, buf[i].c) : 1.5f;
            else d2 += ev_has_ctx ? 0.10f : 0.0f;
            float w = std::exp(-d2 / (2.0f * 0.25f * 0.25f)) + 1e-8f;
            ws[i] = w; wsum += w;
            for (int o = 0; o < D_OUT; ++o) y1[o] += w * buf[i].y[o];
            if (w > best_w) { best_w = w; best_i = i; }
        }
        total_ops += count * (D_OBS + D_CTX + D_OUT) * 2;
        if (wsum > 1e-8f) { for (int o = 0; o < D_OUT; ++o) mean_all[o] = y1[o] / wsum; normalize_inplace<D_OUT>(y1); }
        int sec_i = best_i; float sec_sc = -1.0f;
        for (int i = 0; i < count; ++i) {
            if (!buf[i].valid) continue;
            float sc = ws[i] * (1.0f - cosine_sim<D_OUT>(buf[i].y, y1));
            if (sc > sec_sc) { sec_sc = sc; sec_i = i; }
        }
        y2 = (sec_i >= 0) ? buf[sec_i].y : y1;
        pred.y_pred_1 = y1; pred.y_pred_2 = y2; pred.y_horizon2 = y1;
        float disp = std::clamp(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
        pred.p_mode1 = std::clamp(1.0f - 0.5f * disp, 0.5f, 1.0f);
        pred.uncertainty = disp; pred.priority = disp;
        return pred;
    }
    void observe_and_learn(const AgentInput& full_input, uint64_t) override {
        if (!full_input.has_input || !full_input.has_consequence) return;
        buf[head] = {true, full_input.x_obs, full_input.c_obs, full_input.y_obs, full_input.consequence_mag};
        head = (head + 1) % CAP;
        if (count < CAP) ++count;
    }
    void quiet_step(uint64_t) override { ++total_ticks; }
    AgentStats stats() const override {
        AgentStats st{}; st.num_nodes = count; st.state_bytes = sizeof(BaseFlatKNN);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        return st;
    }
};

// ============================================================================
// Baseline 4: BASE_GRU_ONLINE
// ============================================================================
class GRUOnlineAgent final : public IAgent {
public:
    static constexpr int H = 48, D_IN = D_OBS + D_CTX + 1, W_BPTT = 8;
    struct Gate {
        std::array<std::array<float, D_IN>, H> W{}, mW{}, vW{};
        std::array<std::array<float, H>, H> U{}, mU{}, vU{};
        std::array<float, H> b{}, mb{}, vb{};
    };
    struct HeadOut {
        std::array<std::array<float, H>, D_OUT> W{}, mW{}, vW{};
        std::array<float, D_OUT> b{}, mb{}, vb{};
    };
    struct HeadScalar {
        std::array<float, H> W{}, mW{}, vW{}; float b = 0.0f, mb = 0.0f, vb = 0.0f;
    };
    struct StepCache {
        std::array<float, D_IN> in{}; std::array<float, H> h_prev{}, z{}, r{}, n{}, h{}, rh{}; bool valid = false;
    };
    Rng rng; Gate gz, gr, gn; HeadOut hy1, hy2; HeadScalar hp, hunc, hprio;
    ConseqZTracker conseq_z{};
    std::array<float, H> h_curr{}; std::array<StepCache, W_BPTT> ring{};
    int ring_pos = 0; uint64_t adam_t = 0; double total_ops = 0.0; uint64_t ops_ticks = 0;

    static void init_gate(Gate& g, Rng& r, float b_init = 0.0f) {
        float sx = 1.0f / std::sqrt(float(D_IN)), sh = 1.0f / std::sqrt(float(H));
        for (int i = 0; i < H; ++i) {
            g.b[i] = b_init;
            for (int j = 0; j < D_IN; ++j) g.W[i][j] = r.normal(0.0f, sx);
            for (int j = 0; j < H; ++j) g.U[i][j] = r.normal(0.0f, sh);
        }
    }
    static void init_head(HeadOut& hd, Rng& r) {
        float s = 1.0f / std::sqrt(float(H));
        for (int o = 0; o < D_OUT; ++o) { hd.b[o] = 0.0f; for (int j = 0; j < H; ++j) hd.W[o][j] = r.normal(0.0f, s); }
    }
    explicit GRUOnlineAgent(uint64_t seed) : rng(seed) {
        init_gate(gz, rng, -0.5f); init_gate(gr, rng, 0.0f); init_gate(gn, rng, 0.0f);
        init_head(hy1, rng); init_head(hy2, rng);
    }
    std::string name() const override { return "BASE_GRU_ONLINE"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<GRUOnlineAgent>(*this); }

    static std::array<float, D_IN> make_in(const AgentInput& inp) {
        std::array<float, D_IN> x{};
        for (int i = 0; i < D_OBS; ++i) x[i] = inp.x_obs[i];
        for (int i = 0; i < D_CTX; ++i) x[D_OBS + i] = inp.c_obs[i];
        x[D_OBS + D_CTX] = inp.has_input ? 1.0f : 0.0f;
        return x;
    }
    static StepCache forward_step(const Gate& gz, const Gate& gr, const Gate& gn,
                                  const std::array<float, D_IN>& in, const std::array<float, H>& hp, double* ops) {
        StepCache sc{}; sc.valid = true; sc.in = in; sc.h_prev = hp;
        for (int i = 0; i < H; ++i) {
            float az = gz.b[i], ar = gr.b[i];
            for (int j = 0; j < D_IN; ++j) { az += gz.W[i][j] * in[j]; ar += gr.W[i][j] * in[j]; }
            for (int j = 0; j < H; ++j) { az += gz.U[i][j] * hp[j]; ar += gr.U[i][j] * hp[j]; }
            sc.z[i] = sigmoidf(az); sc.r[i] = sigmoidf(ar); sc.rh[i] = sc.r[i] * hp[i];
        }
        for (int i = 0; i < H; ++i) {
            float an = gn.b[i], u = 0.0f;
            for (int j = 0; j < D_IN; ++j) an += gn.W[i][j] * in[j];
            for (int j = 0; j < H; ++j) u += gn.U[i][j] * sc.rh[j];
            sc.n[i] = std::tanh(an + u);
            sc.h[i] = (1.0f - sc.z[i]) * hp[i] + sc.z[i] * sc.n[i];
        }
        if (ops) *ops += static_cast<double>(3 * H * (D_IN + H));
        return sc;
    }
    static std::array<float, D_OUT> eval_out(const HeadOut& hd, const std::array<float, H>& h) {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) { float acc = hd.b[o]; for (int i = 0; i < H; ++i) acc += hd.W[o][i] * h[i]; y[o] = acc; }
        return y;
    }
    static float eval_scalar(const HeadScalar& hs, const std::array<float, H>& h) {
        float acc = hs.b; for (int i = 0; i < H; ++i) acc += hs.W[i] * h[i]; return acc;
    }
    static inline void adam_step(float& p, float& m, float& v, float g, float lr, float b1c, float b2c, float wd) {
        g += wd * p; m = 0.9f * m + 0.1f * g; v = 0.999f * v + 0.001f * g * g;
        p -= lr * (m / b1c) / (std::sqrt(v / b2c) + 1e-8f);
    }
    void update_head(HeadOut& hd, const std::array<float, H>& h, const std::array<float, D_OUT>& err,
                     std::array<float, H>& dh, float lr, float b1c, float b2c) {
        for (int o = 0; o < D_OUT; ++o) {
            adam_step(hd.b[o], hd.mb[o], hd.vb[o], err[o], lr, b1c, b2c, 0.0f);
            for (int i = 0; i < H; ++i) {
                dh[i] += hd.W[o][i] * err[o];
                adam_step(hd.W[o][i], hd.mW[o][i], hd.vW[o][i], err[o] * h[i], lr, b1c, b2c, 1e-4f);
            }
        }
    }
    void update_scalar(HeadScalar& hs, const std::array<float, H>& h, float target, float lr, float b1c, float b2c) {
        float p = sigmoidf(eval_scalar(hs, h)), g = p - target;
        adam_step(hs.b, hs.mb, hs.vb, g, lr, b1c, b2c, 0.0f);
        for (int i = 0; i < H; ++i) adam_step(hs.W[i], hs.mW[i], hs.vW[i], g * h[i], lr, b1c, b2c, 1e-4f);
    }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        auto sc = forward_step(gz, gr, gn, make_in(obs_only), h_curr, &ops);
        pred.y_pred_1 = eval_out(hy1, sc.h);
        pred.y_pred_2 = eval_out(hy2, sc.h);
        pred.y_horizon2 = pred.y_pred_1;
        pred.p_mode1 = clampf(sigmoidf(eval_scalar(hp, sc.h)), 0.001f, 0.999f);
        pred.uncertainty = clampf(sigmoidf(eval_scalar(hunc, sc.h)), 0.001f, 1.0f);
        pred.priority = clampf(sigmoidf(eval_scalar(hprio, sc.h)), 0.001f, 0.999f);
        ops += static_cast<double>(2 * D_OUT * H + 3 * H);
        total_ops += ops; ++ops_ticks;
        return pred;
    }

    void observe_and_learn(const AgentInput& input, uint64_t) override {
        double ops = 0.0;
        StepCache sc = forward_step(gz, gr, gn, make_in(input), h_curr, &ops);
        h_curr = sc.h; ring[ring_pos] = sc;
        int cur_idx = ring_pos; ring_pos = (ring_pos + 1) % W_BPTT;
        if (!input.has_input || !input.has_consequence) { total_ops += ops; ++ops_ticks; return; }

        ++adam_t;
        float b1c = 1.0f - std::pow(0.9f, float(adam_t)), b2c = 1.0f - std::pow(0.999f, float(adam_t));
        float lr = 0.005f;
        auto y1 = eval_out(hy1, sc.h), y2 = eval_out(hy2, sc.h);
        bool cp = (norm2<D_CTX>(input.c_obs) > 0.1f);
        std::array<float, H> dh_cur{};
        if (!cp && mse<D_OUT>(y2, input.y_obs) < mse<D_OUT>(y1, input.y_obs)) {
            std::array<float, D_OUT> err2{}; for (int o = 0; o < D_OUT; ++o) err2[o] = y2[o] - input.y_obs[o];
            update_head(hy2, sc.h, err2, dh_cur, lr, b1c, b2c);
        } else {
            std::array<float, D_OUT> err1{}; for (int o = 0; o < D_OUT; ++o) err1[o] = y1[o] - input.y_obs[o];
            update_head(hy1, sc.h, err1, dh_cur, lr, b1c, b2c);
            if (cp) {
                std::array<float, D_OUT> err2{}; for (int o = 0; o < D_OUT; ++o) err2[o] = 0.35f * (y2[o] - input.y_obs[o]);
                std::array<float, H> dummy{}; update_head(hy2, sc.h, err2, dummy, lr, b1c, b2c);
            }
        }
        conseq_z.observe(input.consequence_mag);
        float e_norm = clampf(std::sqrt(mse<D_OUT>(y1, input.y_obs)), 0.0f, 1.0f);
        update_scalar(hp, sc.h, cp ? clampf(1.0f - e_norm, 0.001f, 0.999f) : 0.5f, lr, b1c, b2c);
        update_scalar(hunc, sc.h, e_norm, lr, b1c, b2c);
        update_scalar(hprio, sc.h, conseq_z.priority_from(input.consequence_mag, e_norm), lr, b1c, b2c);

        std::array<std::array<float, D_IN>, H> dWz{}, dWr{}, dWn{};
        std::array<std::array<float, H>, H> dUz{}, dUr{}, dUn{};
        std::array<float, H> dbz{}, dbr{}, dbn{};
        std::array<float, H> dh = dh_cur;
        for (int step = 0; step < W_BPTT; ++step) {
            int idx = (cur_idx - step + W_BPTT) % W_BPTT;
            const StepCache& cs = ring[idx];
            if (!cs.valid) break;
            std::array<float, H> dan{}, daz{}, dar{}, dh_prev{};
            for (int i = 0; i < H; ++i) {
                dh_prev[i] = (1.0f - cs.z[i]) * dh[i];
                dan[i] = cs.z[i] * dh[i] * (1.0f - cs.n[i] * cs.n[i]);
                daz[i] = (cs.n[i] - cs.h_prev[i]) * dh[i] * cs.z[i] * (1.0f - cs.z[i]);
            }
            for (int j = 0; j < H; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < H; ++i) acc += gn.U[i][j] * dan[i];
                dh_prev[j] += acc * cs.r[j];
                dar[j] = acc * cs.h_prev[j] * cs.r[j] * (1.0f - cs.r[j]);
            }
            for (int j = 0; j < H; ++j) {
                float az = 0.0f, ar = 0.0f;
                for (int i = 0; i < H; ++i) { az += gz.U[i][j] * daz[i]; ar += gr.U[i][j] * dar[i]; }
                dh_prev[j] += az + ar;
            }
            for (int i = 0; i < H; ++i) {
                dbz[i] += daz[i]; dbr[i] += dar[i]; dbn[i] += dan[i];
                for (int j = 0; j < D_IN; ++j) { dWz[i][j] += daz[i] * cs.in[j]; dWr[i][j] += dar[i] * cs.in[j]; dWn[i][j] += dan[i] * cs.in[j]; }
                for (int j = 0; j < H; ++j) { dUz[i][j] += daz[i] * cs.h_prev[j]; dUr[i][j] += dar[i] * cs.h_prev[j]; dUn[i][j] += dan[i] * cs.rh[j]; }
            }
            dh = dh_prev;
            ops += static_cast<double>(6 * H * (D_IN + H));
        }
        float gn2 = 0.0f;
        for (int i = 0; i < H; ++i) {
            gn2 += dbz[i] * dbz[i] + dbr[i] * dbr[i] + dbn[i] * dbn[i];
            for (int j = 0; j < D_IN; ++j) gn2 += dWz[i][j] * dWz[i][j] + dWr[i][j] * dWr[i][j] + dWn[i][j] * dWn[i][j];
            for (int j = 0; j < H; ++j) gn2 += dUz[i][j] * dUz[i][j] + dUr[i][j] * dUr[i][j] + dUn[i][j] * dUn[i][j];
        }
        float sc_g = (std::sqrt(gn2) > 5.0f) ? (5.0f / std::sqrt(gn2)) : 1.0f;
        auto apply_g = [&](Gate& g, const std::array<std::array<float, D_IN>, H>& dW, const std::array<std::array<float, H>, H>& dU, const std::array<float, H>& db) {
            for (int i = 0; i < H; ++i) {
                adam_step(g.b[i], g.mb[i], g.vb[i], sc_g * db[i], lr, b1c, b2c, 0.0f);
                for (int j = 0; j < D_IN; ++j) adam_step(g.W[i][j], g.mW[i][j], g.vW[i][j], sc_g * dW[i][j], lr, b1c, b2c, 1e-4f);
                for (int j = 0; j < H; ++j) adam_step(g.U[i][j], g.mU[i][j], g.vU[i][j], sc_g * dU[i][j], lr, b1c, b2c, 1e-4f);
            }
        };
        apply_g(gz, dWz, dUz, dbz); apply_g(gr, dWr, dUr, dbr); apply_g(gn, dWn, dUn, dbn);
        total_ops += ops; ++ops_ticks;
    }
    void quiet_step(uint64_t tick) override { AgentInput qi{}; qi.has_input = false; observe_and_learn(qi, tick); }
    AgentStats stats() const override {
        AgentStats st{}; st.num_nodes = 1;
        size_t gp = static_cast<size_t>(H * D_IN + H * H + H);
        st.total_params = 3 * gp + 2 * static_cast<size_t>(D_OUT * (H + 1)) + 3 * static_cast<size_t>(H + 1);
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = float(H);
        return st;
    }
};

// ============================================================================
// Evaluation Harness on Real Unseen Photos
// ============================================================================
inline AgentPrediction predict_leak_free(IAgent& agent, const WorldStep& st) {
    AgentInput obs{};
    obs.has_input = st.input.has_input;
    obs.x_obs = st.input.x_obs;
    obs.c_obs = st.input.c_obs;
    obs.has_consequence = false;
    obs.consequence_mag = 0.0f;
    return agent.predict(obs, st.tick);
}

struct Stage4Metrics {
    float seen_cls_unseen_photo_cos = 0.0f;
    float ambig_bimodal_cos = 0.0f;
    float ambig_p_cal_err = 0.0f;
    float ambig_unc_gap = 0.0f;
    float comp_ho_unseen_photo_cos = 0.0f;
    float rare_cos = 0.0f;
    float rare_prio = 0.0f;
    float rare_p_mode1 = 0.0f;
    float familiar_prio = 0.0f;
    float familiar_p_mode1 = 0.0f;
    float prio_vs_prob_sep = 0.0f;
    float rev_adapt_cos = 0.0f;
    float unflipped_ret_cos = 0.0f;
    float noise_bloat = 0.0f;
    float post_noise_seen_cos = 0.0f;
    float post_noise_rare_cos = 0.0f;
    AgentStats end_stats{};
};

struct QuietArmMetrics {
    std::string arm_name;
    float seen_unseen_before = 0.0f;
    float seen_unseen_after = 0.0f;
    float seen_unseen_gain = 0.0f;
    float comp_unseen_before = 0.0f;
    float comp_unseen_after = 0.0f;
    float comp_unseen_gain = 0.0f;
    float post_quiet_20_acq_cos = 0.0f;
    float yield_comp_vs_paused = 0.0f;
    float yield_acq_vs_paused = 0.0f;
};

struct SeedRunResult {
    std::string agent_name;
    Stage4Metrics metrics{};
    std::vector<QuietArmMetrics> quiet_arms;
};

inline float eval_seen_unseen_photos(IAgent& agent, RealOrganWorld& world, bool unflipped_only = false) {
    float sum = 0.0f; int cnt = 0;
    for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
        for (int c = 0; c < 4; ++c) {
            if (unflipped_only && c == world.reversed_ctx) continue;
            for (uint32_t p = 0; p < world.pack.n_test; ++p) {
                auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::CONDITIONAL_SEEN, true);
                auto pr = predict_leak_free(agent, st);
                sum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                ++cnt;
            }
        }
    }
    return sum / static_cast<float>(cnt);
}

inline float eval_comp_ho_unseen_photos(IAgent& agent, RealOrganWorld& world) {
    float sum = 0.0f; int cnt = 0;
    // Compositional held-out evaluation: (e=8..11, c in {2, 4, 5})
    for (int e = RealOrganWorld::N_SEEN; e < RealOrganWorld::N_ENTITIES; ++e) {
        for (int c : {2, 4, 5}) {
            for (uint32_t p = 0; p < world.pack.n_test; ++p) {
                auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::COMP_HELDOUT, true);
                auto pr = predict_leak_free(agent, st);
                sum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                ++cnt;
            }
        }
    }
    return sum / static_cast<float>(cnt);
}

inline std::unique_ptr<IAgent> make_agent(int kind, uint64_t seed) {
    switch (kind) {
        case 0: return std::make_unique<MGPGAgent>(seed, MGPGConfig{true, true, true, 0});
        case 1: return std::make_unique<MGPGAgent>(seed, MGPGConfig{false, true, true, 0});
        case 2: return std::make_unique<TCAMV2Agent>(seed);
        case 3: return std::make_unique<HTLFAgent>(seed);
        case 4: return std::make_unique<TCAMMGPGHybridAgent>(seed);
        case 5: return std::make_unique<VanillaGNGPredAgent>(seed);
        case 6: return std::make_unique<FixedBilinearAgent>(seed);
        case 7: return std::make_unique<BaseFlatKNN>();
        case 8: return std::make_unique<GRUOnlineAgent>(seed);
        default: throw std::runtime_error("Unknown agent kind");
    }
}

SeedRunResult run_seed_agent(const RealVisionPack& pack, uint64_t seed, int agent_kind, bool run_quiet_factorial) {
    RealOrganWorld world(pack, seed);
    Rng sched(seed + 1000ULL);
    auto agent = make_agent(agent_kind, seed);

    SeedRunResult out;
    out.agent_name = agent->name();

    // Pre-generate deterministic Phase A training stream (ONLY train photos!)
    std::vector<WorldStep> phaseA;
    {
        std::vector<std::tuple<int, int, int>> specs; // (e, c, photo_idx)
        for (int sw = 0; sw < 10; ++sw) {
            for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
                for (int c = 0; c < 4; ++c) {
                    int p = (sw * 2 + c) % static_cast<int>(pack.n_train);
                    specs.push_back({e, c, p});
                }
                specs.push_back({e, -1, (sw * 2) % static_cast<int>(pack.n_train)});
            }
            // Compositional exposure: seen entities in ctx 4..5, novel entities in non-reversed ctx 0 & 3
            for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
                specs.push_back({e, 4 + (sw % 2), (sw + e) % static_cast<int>(pack.n_train)});
            }
            for (int e = RealOrganWorld::N_SEEN; e < RealOrganWorld::N_ENTITIES; ++e) {
                int c_nov = (sw % 2 == 0) ? 0 : 3;
                specs.push_back({e, c_nov, (sw + e) % static_cast<int>(pack.n_train)});
            }
        }
        for (int i = static_cast<int>(specs.size()) - 1; i > 0; --i) {
            int j = sched.randint(0, i + 1);
            std::swap(specs[i], specs[j]);
        }
        int rare_cnt = 0;
        for (size_t i = 0; i < specs.size(); ++i) {
            auto [e, c, p] = specs[i];
            if (c < 0) phaseA.push_back(world.step_ambiguous(e, false, p, true));
            else phaseA.push_back(world.step_conditional(e, c, false, p, TrialKind::CONDITIONAL_SEEN, false));
            if ((i + 1) % 33 == 0) {
                phaseA.push_back(world.step_rare_exception(false, rare_cnt % static_cast<int>(pack.n_train), false));
                ++rare_cnt;
            }
        }
    }

    for (const auto& st : phaseA) {
        (void)predict_leak_free(*agent, st);
        agent->observe_and_learn(st.input, st.tick);
    }

    // Eval 1: STRICTLY UNSEEN TEST PHOTOS
    out.metrics.seen_cls_unseen_photo_cos = eval_seen_unseen_photos(*agent, world, false);
    out.metrics.comp_ho_unseen_photo_cos = eval_comp_ho_unseen_photos(*agent, world);

    // Conditional vs Ambiguous uncertainty & bimodal calibration on unseen photos
    float cond_unc_sum = 0.0f, cond_prio_sum = 0.0f, cond_p1_sum = 0.0f;
    int cond_cnt = 0;
    for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
        for (int c = 0; c < 4; ++c) {
            for (uint32_t p = 0; p < 4; ++p) {
                auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::CONDITIONAL_SEEN, true);
                auto pr = predict_leak_free(*agent, st);
                cond_unc_sum += pr.uncertainty;
                cond_prio_sum += pr.priority;
                cond_p1_sum += pr.p_mode1;
                ++cond_cnt;
            }
        }
    }
    out.metrics.familiar_prio = cond_prio_sum / float(cond_cnt);
    out.metrics.familiar_p_mode1 = cond_p1_sum / float(cond_cnt);

    float amb_cos_sum = 0.0f, amb_perr_sum = 0.0f, amb_unc_sum = 0.0f;
    int amb_cnt = 0;
    for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
        for (uint32_t p = 0; p < pack.n_test; ++p) {
            auto st = world.step_ambiguous(e, true, static_cast<int>(p), false);
            auto pr = predict_leak_free(*agent, st);
            amb_cos_sum += bimodal_best_cos(pr, st.truth);
            amb_perr_sum += std::abs(pr.p_mode1 - 0.5f);
            amb_unc_sum += pr.uncertainty;
            ++amb_cnt;
        }
    }
    out.metrics.ambig_bimodal_cos = amb_cos_sum / float(amb_cnt);
    out.metrics.ambig_p_cal_err = amb_perr_sum / float(amb_cnt);
    out.metrics.ambig_unc_gap = (amb_unc_sum / float(amb_cnt)) - (cond_unc_sum / float(cond_cnt));

    // Rare exception on unseen test photos
    float rare_cos_sum = 0.0f, rare_prio_sum = 0.0f, rare_p1_sum = 0.0f;
    for (uint32_t p = 0; p < pack.n_test; ++p) {
        auto st = world.step_rare_exception(true, static_cast<int>(p), true);
        auto pr = predict_leak_free(*agent, st);
        rare_cos_sum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
        rare_prio_sum += pr.priority;
        rare_p1_sum += pr.p_mode1;
    }
    out.metrics.rare_cos = rare_cos_sum / float(pack.n_test);
    out.metrics.rare_prio = rare_prio_sum / float(pack.n_test);
    out.metrics.rare_p_mode1 = rare_p1_sum / float(pack.n_test);
    out.metrics.prio_vs_prob_sep = (out.metrics.rare_prio - out.metrics.familiar_prio) -
                                   (out.metrics.rare_p_mode1 - out.metrics.familiar_p_mode1);

    // Phase B: Context-Specific Temporal Reversal on ctx=1 (train photos only)
    world.reversal_active = true;
    for (int sw = 0; sw < 6; ++sw) {
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (int c = 0; c < 4; ++c) {
                int p = (sw * 3 + c) % static_cast<int>(pack.n_train);
                auto st = world.step_conditional(e, c, false, p,
                    (c == world.reversed_ctx) ? TrialKind::REVERSAL_ACTIVE : TrialKind::REVERSAL_UNFLIPPED, false);
                (void)predict_leak_free(*agent, st);
                agent->observe_and_learn(st.input, st.tick);
            }
        }
    }
    // Evaluate reversal adaptation & unflipped retention on unseen test photos
    {
        float rev_sum = 0.0f, uf_sum = 0.0f; int rev_c = 0, uf_c = 0;
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (int c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < pack.n_test; ++p) {
                    auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::CONDITIONAL_SEEN, true);
                    auto pr = predict_leak_free(*agent, st);
                    float cs = cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                    if (c == world.reversed_ctx) { rev_sum += cs; ++rev_c; }
                    else { uf_sum += cs; ++uf_c; }
                }
            }
        }
        out.metrics.rev_adapt_cos = rev_sum / float(rev_c);
        out.metrics.unflipped_ret_cos = uf_sum / float(uf_c);
    }

    // Fork cleanly pre-noise for Phase D 6-arm factorial!
    std::unique_ptr<IAgent> pre_noise_ckpt = run_quiet_factorial ? agent->clone() : nullptr;

    // Phase C: 200 Real-Photo Irreducible Noise Distractors
    int nodes_before = agent->stats().num_nodes;
    for (int k = 0; k < 200; ++k) {
        auto st = world.step_noise_distractor();
        (void)predict_leak_free(*agent, st);
        agent->observe_and_learn(st.input, st.tick);
    }
    int nodes_after = agent->stats().num_nodes;
    out.metrics.noise_bloat = static_cast<float>(nodes_after - nodes_before);
    out.metrics.post_noise_seen_cos = eval_seen_unseen_photos(*agent, world, false);
    {
        float rsum = 0.0f;
        for (uint32_t p = 0; p < pack.n_test; ++p) {
            auto st = world.step_rare_exception(true, static_cast<int>(p), true);
            auto pr = predict_leak_free(*agent, st);
            rsum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
        }
        out.metrics.post_noise_rare_cos = rsum / float(pack.n_test);
    }
    out.metrics.end_stats = agent->stats();

    // Phase D: 6-Arm Strict-Parity Endogenous Quiet Consolidation Factorial (forked cleanly pre-noise)
    if (run_quiet_factorial && pre_noise_ckpt) {
        static const char* arm_names[6] = {
            "SILENT_ACTIVE",
            "PAUSED_CTRL",
            "FROZEN_PLAST_STRUCT",
            "SHUFFLED_NOISE_QUIET",
            "UNIFORM_REPLAY",
            "FILTERED_PRIORITY_REPLAY"
        };
        std::vector<WorldStep> seen_eval_steps, comp_eval_steps, post_trials;
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (int c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < pack.n_test; ++p) {
                    seen_eval_steps.push_back(world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::CONDITIONAL_SEEN, true));
                }
            }
        }
        for (int e = RealOrganWorld::N_SEEN; e < RealOrganWorld::N_ENTITIES; ++e) {
            for (int c : {2, 4, 5}) {
                for (uint32_t p = 0; p < pack.n_test; ++p) {
                    comp_eval_steps.push_back(world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::COMP_HELDOUT, true));
                }
            }
        }
        auto eval_fixed_steps = [](IAgent& ag, const std::vector<WorldStep>& steps) {
            float s = 0.0f;
            for (const auto& st : steps) {
                auto pr = predict_leak_free(ag, st);
                s += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
            }
            return s / static_cast<float>(steps.size());
        };
        for (int t = 0; t < 20; ++t) {
            int e = RealOrganWorld::N_SEEN + (t % RealOrganWorld::N_COMP_NOVEL);
            int c_list[3] = {2, 4, 5};
            int c = c_list[(t / 4) % 3];
            int p = (t / 4) % static_cast<int>(pack.n_test);
            post_trials.push_back(world.step_conditional(e, c, true, p, TrialKind::COMP_HELDOUT, false));
        }

        float paused_comp = 0.0f, paused_acq = 0.0f;
        for (int arm = 0; arm < 6; ++arm) {
            auto cloned = pre_noise_ckpt->clone();
            cloned->set_quiet_arm(arm, seed + 90000ULL);

            QuietArmMetrics qm{};
            qm.arm_name = arm_names[arm];
            qm.seen_unseen_before = eval_fixed_steps(*cloned, seen_eval_steps);
            qm.comp_unseen_before = eval_fixed_steps(*cloned, comp_eval_steps);

            uint64_t qclk = world.tick + 10000ULL;
            int qticks = (arm == 1) ? 0 : 250;
            for (int q = 0; q < qticks; ++q) cloned->quiet_step(qclk++);

            qm.seen_unseen_after = eval_fixed_steps(*cloned, seen_eval_steps);
            qm.seen_unseen_gain = qm.seen_unseen_after - qm.seen_unseen_before;
            qm.comp_unseen_after = eval_fixed_steps(*cloned, comp_eval_steps);
            qm.comp_unseen_gain = qm.comp_unseen_after - qm.comp_unseen_before;

            cloned->set_quiet_arm(0, seed + 95000ULL);
            float sum20 = 0.0f;
            for (int t = 0; t < 20; ++t) {
                auto pr = predict_leak_free(*cloned, post_trials[t]);
                sum20 += cosine_sim<D_OUT>(pr.y_pred_1, post_trials[t].truth.y_true_1);
                cloned->observe_and_learn(post_trials[t].input, post_trials[t].tick);
            }
            qm.post_quiet_20_acq_cos = sum20 / 20.0f;
            if (arm == 1) { paused_comp = qm.comp_unseen_after; paused_acq = qm.post_quiet_20_acq_cos; }
            out.quiet_arms.push_back(qm);
        }
        for (auto& qm : out.quiet_arms) {
            qm.yield_comp_vs_paused = qm.comp_unseen_after - paused_comp;
            qm.yield_acq_vs_paused = qm.post_quiet_20_acq_cos - paused_acq;
        }
    }

    return out;
}

} // namespace so19_stage4

int main(int argc, char** argv) {
    using namespace so19_stage4;
    std::string pack_path = "/tmp/so19_real_vision_organ_pack.bin";
    std::string out_json = "experiments/EXP-0012-regenerative-computational-media/results/so19_stage4_real_organ_repaired_discovery.json";
    uint64_t seed_start = 230501ULL;
    int seed_count = 4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 2 < argc) {
            seed_start = std::stoull(argv[++i]);
            seed_count = std::stoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_json = argv[++i];
        } else if (arg == "--pack" && i + 1 < argc) {
            pack_path = argv[++i];
        } else if (i == 1 && arg.rfind("--", 0) != 0) {
            pack_path = arg;
        } else if (i == 2 && arg.rfind("--", 0) != 0) {
            out_json = arg;
        }
    }
    if (seed_count < 1) seed_count = 1;

    auto t0 = std::chrono::steady_clock::now();
    RealVisionPack pack = load_real_vision_pack(pack_path);
    std::vector<uint64_t> seeds;
    for (int s = 0; s < seed_count; ++s) seeds.push_back(seed_start + static_cast<uint64_t>(s));
    const int n_agents = 9;
    const std::array<int, 4> q_idx = {0, 2, 3, 4}; // MGPG_V2, TCAM_V2, HTLF, TCAM_MGPG_HYBRID

    std::vector<std::vector<SeedRunResult>> all(n_agents);
    for (int k = 0; k < n_agents; ++k) {
        bool run_q = (k == 0 || k == 2 || k == 3 || k == 4);
        for (uint64_t sd : seeds) {
            all[k].push_back(run_seed_agent(pack, sd, k, run_q));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto mean_f = [](const std::vector<SeedRunResult>& v, auto getter) {
        double s = 0.0;
        for (const auto& r : v) s += getter(r);
        return s / static_cast<double>(v.size());
    };
    auto sd_f = [&](const std::vector<SeedRunResult>& v, auto getter) {
        double m = mean_f(v, getter), ss = 0.0;
        for (const auto& r : v) { double d = getter(r) - m; ss += d * d; }
        return std::sqrt(ss / static_cast<double>(v.size()));
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-19 Stage 4 Repaired Real Cached Vision-Organ Benchmark (seeds "
              << seed_start << ".." << (seed_start + static_cast<uint64_t>(seed_count - 1))
              << ", wall=" << wall_ms << " ms) ===\n";
    std::cout << std::left << std::setw(22) << "Model"
              << std::right << std::setw(9) << "SeenUnP"
              << std::setw(9) << "Ambig"
              << std::setw(9) << "UncGap"
              << std::setw(9) << "CompHO"
              << std::setw(9) << "Rare"
              << std::setw(9) << "PrioSep"
              << std::setw(9) << "RevAd"
              << std::setw(9) << "Unflp"
              << std::setw(8) << "NBloat"
              << std::setw(9) << "PostSn"
              << std::setw(10) << "Params"
              << std::setw(10) << "Ops/tick" << "\n";

    for (int k = 0; k < n_agents; ++k) {
        const auto& v = all[k];
        std::cout << std::left << std::setw(22) << v[0].agent_name
                  << std::right
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.seen_cls_unseen_photo_cos; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.ambig_bimodal_cos; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.ambig_unc_gap; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.comp_ho_unseen_photo_cos; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.rare_cos; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.prio_vs_prob_sep; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.rev_adapt_cos; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.unflipped_ret_cos; })
                  << std::setw(8) << mean_f(v, [](const auto& r) { return r.metrics.noise_bloat; })
                  << std::setw(9) << mean_f(v, [](const auto& r) { return r.metrics.post_noise_seen_cos; })
                  << std::setw(10) << std::setprecision(0) << mean_f(v, [](const auto& r) { return double(r.metrics.end_stats.total_params); })
                  << std::setw(10) << mean_f(v, [](const auto& r) { return r.metrics.end_stats.active_ops_per_tick; })
                  << std::setprecision(4) << "\n";
    }

    // Print Phase D 6-arm quiet factorial tables
    for (int k : q_idx) {
        std::cout << "\n--- Phase D 6-Arm Quiet Factorial (" << all[k][0].agent_name << ", pre-noise fork, unseen photos) ---\n";
        std::cout << std::left << std::setw(26) << "Arm"
                  << std::right << std::setw(9) << "SeenBef" << std::setw(9) << "SeenAft" << std::setw(9) << "SeenGn"
                  << std::setw(9) << "CompBef" << std::setw(9) << "CompAft" << std::setw(9) << "CompGn"
                  << std::setw(9) << "YldCmp" << std::setw(9) << "Acq20" << std::setw(9) << "YldAcq" << "\n";
        for (size_t a = 0; a < 6; ++a) {
            auto g_arm = [&](auto fn) {
                double s = 0.0;
                for (const auto& r : all[k]) s += fn(r.quiet_arms[a]);
                return s / double(all[k].size());
            };
            std::cout << std::left << std::setw(26) << all[k][0].quiet_arms[a].arm_name
                      << std::right
                      << std::setw(9) << g_arm([](const auto& q) { return q.seen_unseen_before; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.seen_unseen_after; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.seen_unseen_gain; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.comp_unseen_before; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.comp_unseen_after; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.comp_unseen_gain; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.yield_comp_vs_paused; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.post_quiet_20_acq_cos; })
                      << std::setw(9) << g_arm([](const auto& q) { return q.yield_acq_vs_paused; }) << "\n";
        }
    }

    // Write JSON report
    auto parent_dir = std::filesystem::path(out_json).parent_path();
    if (!parent_dir.empty()) std::filesystem::create_directories(parent_dir);
    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n";
    ofs << "  \"experiment\": \"so19_stage4_real_organ_repaired\",\n";
    ofs << "  \"seeds\": [";
    for (size_t s = 0; s < seeds.size(); ++s) ofs << seeds[s] << (s + 1 < seeds.size() ? ", " : "");
    ofs << "],\n";
    ofs << "  \"wall_ms\": " << wall_ms << ",\n";
    ofs << "  \"pack_info\": {\"n_classes\": " << pack.n_classes
        << ", \"n_train\": " << pack.n_train << ", \"n_test\": " << pack.n_test
        << ", \"d_obs\": " << pack.d_obs << ", \"pca_explained_var_ratio\": " << pack.explained_var_ratio << "},\n";
    ofs << "  \"models\": [\n";
    for (int k = 0; k < n_agents; ++k) {
        const auto& v = all[k];
        ofs << "    {\n";
        ofs << "      \"name\": \"" << v[0].agent_name << "\",\n";
        ofs << "      \"seen_cls_unseen_photo_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.seen_cls_unseen_photo_cos; }) << ",\n";
        ofs << "      \"seen_cls_unseen_photo_sd\": " << sd_f(v, [](const auto& r) { return r.metrics.seen_cls_unseen_photo_cos; }) << ",\n";
        ofs << "      \"ambig_bimodal_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.ambig_bimodal_cos; }) << ",\n";
        ofs << "      \"ambig_p_cal_err\": " << mean_f(v, [](const auto& r) { return r.metrics.ambig_p_cal_err; }) << ",\n";
        ofs << "      \"ambig_unc_gap\": " << mean_f(v, [](const auto& r) { return r.metrics.ambig_unc_gap; }) << ",\n";
        ofs << "      \"comp_ho_unseen_photo_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.comp_ho_unseen_photo_cos; }) << ",\n";
        ofs << "      \"rare_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.rare_cos; }) << ",\n";
        ofs << "      \"rare_prio\": " << mean_f(v, [](const auto& r) { return r.metrics.rare_prio; }) << ",\n";
        ofs << "      \"rare_p_mode1\": " << mean_f(v, [](const auto& r) { return r.metrics.rare_p_mode1; }) << ",\n";
        ofs << "      \"familiar_prio\": " << mean_f(v, [](const auto& r) { return r.metrics.familiar_prio; }) << ",\n";
        ofs << "      \"familiar_p_mode1\": " << mean_f(v, [](const auto& r) { return r.metrics.familiar_p_mode1; }) << ",\n";
        ofs << "      \"prio_vs_prob_sep\": " << mean_f(v, [](const auto& r) { return r.metrics.prio_vs_prob_sep; }) << ",\n";
        ofs << "      \"rev_adapt_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.rev_adapt_cos; }) << ",\n";
        ofs << "      \"unflipped_ret_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.unflipped_ret_cos; }) << ",\n";
        ofs << "      \"noise_bloat\": " << mean_f(v, [](const auto& r) { return r.metrics.noise_bloat; }) << ",\n";
        ofs << "      \"post_noise_seen_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.post_noise_seen_cos; }) << ",\n";
        ofs << "      \"post_noise_rare_cos\": " << mean_f(v, [](const auto& r) { return r.metrics.post_noise_rare_cos; }) << ",\n";
        ofs << "      \"end_nodes\": " << mean_f(v, [](const auto& r) { return double(r.metrics.end_stats.num_nodes); }) << ",\n";
        ofs << "      \"total_params\": " << mean_f(v, [](const auto& r) { return double(r.metrics.end_stats.total_params); }) << ",\n";
        ofs << "      \"state_bytes\": " << mean_f(v, [](const auto& r) { return double(r.metrics.end_stats.state_bytes); }) << ",\n";
        ofs << "      \"active_ops_per_tick\": " << mean_f(v, [](const auto& r) { return r.metrics.end_stats.active_ops_per_tick; }) << "\n";
        ofs << "    }" << (k + 1 < n_agents ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"phase_d_quiet_factorial\": {\n";
    for (size_t qi = 0; qi < q_idx.size(); ++qi) {
        int k = q_idx[qi];
        ofs << "    \"" << all[k][0].agent_name << "\": [\n";
        for (size_t a = 0; a < 6; ++a) {
            auto g_arm = [&](auto fn) {
                double s = 0.0;
                for (const auto& r : all[k]) s += fn(r.quiet_arms[a]);
                return s / double(all[k].size());
            };
            ofs << "      {\n";
            ofs << "        \"arm\": \"" << all[k][0].quiet_arms[a].arm_name << "\",\n";
            ofs << "        \"seen_unseen_before\": " << g_arm([](const auto& q) { return q.seen_unseen_before; }) << ",\n";
            ofs << "        \"seen_unseen_after\": " << g_arm([](const auto& q) { return q.seen_unseen_after; }) << ",\n";
            ofs << "        \"seen_unseen_gain\": " << g_arm([](const auto& q) { return q.seen_unseen_gain; }) << ",\n";
            ofs << "        \"comp_unseen_before\": " << g_arm([](const auto& q) { return q.comp_unseen_before; }) << ",\n";
            ofs << "        \"comp_unseen_after\": " << g_arm([](const auto& q) { return q.comp_unseen_after; }) << ",\n";
            ofs << "        \"comp_unseen_gain\": " << g_arm([](const auto& q) { return q.comp_unseen_gain; }) << ",\n";
            ofs << "        \"yield_comp_vs_paused\": " << g_arm([](const auto& q) { return q.yield_comp_vs_paused; }) << ",\n";
            ofs << "        \"post_quiet_20_acq_cos\": " << g_arm([](const auto& q) { return q.post_quiet_20_acq_cos; }) << ",\n";
            ofs << "        \"yield_acq_vs_paused\": " << g_arm([](const auto& q) { return q.yield_acq_vs_paused; }) << "\n";
            ofs << "      }" << (a + 1 < 6 ? "," : "") << "\n";
        }
        ofs << "    ]" << (qi + 1 < q_idx.size() ? "," : "") << "\n";
    }
    ofs << "  }\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "\nSaved results to " << out_json << "\n";
    return 0;
}
