// SO-19 Family B: MGPG (Morphogenetic Growing Predictive Gas with Complementary
// Fast/Slow Dual Memories) + Strong Conventional Baselines & Ablations.
//
// Compile on M5 Pro:
//   clang++ -std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off \
//     -Wall -Wextra -Wno-unused-parameter -pthread \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src \
//     experiments/EXP-0012-regenerative-computational-media/src/so19_mgpg_discovery.cpp \
//     -o experiments/EXP-0012-regenerative-computational-media/build/so19_mgpg_discovery

#include "so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace so19_mgpg {

using namespace so19;

// ============================================================================
// Common Utilities
// ============================================================================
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
// Slow Consolidated Factorized Bilinear Manifold S
// y_hat_S = U * ((V * x + b_v) \odot (W * c)) + b
// ============================================================================
template <int R>
struct SlowBilinearManifold {
    static constexpr int RANK = R;

    std::array<std::array<float, D_OBS>, R> V{};
    std::array<float, R> b_v{};
    std::array<std::array<float, D_CTX>, R> W{};
    std::array<std::array<float, R>, D_OUT> U{};
    std::array<float, D_OUT> b{};

    // Adam moments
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
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float ay = b[o];
            for (int r = 0; r < R; ++r) ay += U[o][r] * z[r];
            y[o] = ay;
        }
        if (ops) {
            *ops += static_cast<double>(R * (D_OBS + D_CTX + 1 + D_OUT));
        }
        return y;
    }

    static inline void adam_upd(float& p, float& m, float& v, float g,
                                float lr, float b1_corr, float b2_corr, float wd) {
        g += wd * p;
        m = 0.9f * m + 0.1f * g;
        v = 0.999f * v + 0.001f * g * g;
        float mhat = m / b1_corr;
        float vhat = v / b2_corr;
        p -= lr * mhat / (std::sqrt(vhat) + 1e-8f);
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
            err[o] = ay - y_target[o];
        }

        // Backprop
        std::array<float, R> dz{}, dhx{}, dhc{};
        for (int r = 0; r < R; ++r) {
            float g = 0.0f;
            for (int o = 0; o < D_OUT; ++o) g += U[o][r] * err[o];
            dz[r] = g;
            dhx[r] = g * hc[r];
            dhc[r] = g * hx[r];
        }

        // Gradient norm clip across batch-1 step
        float gnorm2 = 0.0f;
        for (int o = 0; o < D_OUT; ++o) {
            gnorm2 += err[o] * err[o];
            for (int r = 0; r < R; ++r) {
                float gu = err[o] * z[r];
                gnorm2 += gu * gu;
            }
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
        if (ops) {
            *ops += static_cast<double>(3 * R * (D_OBS + D_CTX + 1 + D_OUT));
        }
    }

    static constexpr size_t param_count() {
        return static_cast<size_t>(R * D_OBS + R + R * D_CTX + D_OUT * R + D_OUT);
    }

    size_t state_bytes() const {
        return sizeof(*this);
    }
};

// ============================================================================
// Agent Interface
// ============================================================================
struct IAgent {
    virtual ~IAgent() = default;
    virtual std::string name() const = 0;
    virtual AgentPrediction predict(const AgentInput& obs_only) = 0;
    virtual void observe_and_learn(const AgentInput& input) = 0;
    virtual void quiet_step() = 0;
    virtual AgentStats stats() const = 0;
    virtual std::unique_ptr<IAgent> clone() const = 0;
    virtual void reset_ops_counter() = 0;
};

// ============================================================================
// Family B: MGPG (Morphogenetic Growing Predictive Gas)
// ============================================================================
struct MGPGConfig {
    bool use_slow_S = true;
    bool allow_dim_grow = true;
    int quiet_mode = 0; // 0=SILENT_ACTIVE, 1=PAUSED, 2=FROZEN_PLAST_STRUCT, 3=SHUFFLED_NOISE, 4=CONVENTIONAL_REPLAY
};

class MGPGAgent final : public IAgent {
public:
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 96;
    static constexpr int D_SUB_INIT = 2;
    static constexpr int D_SUB_MAX = 6;
    static constexpr int M_SHADOW = 48;
    static constexpr int M_DORMANT = 16;
    static constexpr int S_RANK = 12;
    static constexpr int REPLAY_CAP = 128;

    struct Node {
        bool active = false;
        bool is_protected = false;
        bool has_ctx = false;
        float maturity = 0.0f;
        float utility = 1.0f;
        float base_rate_ema = 0.1f;
        float salience_ema = 1.0f;
        int hits = 0;
        int conseq_hits = 0;
        int stale_ticks = 0;

        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};

        // Local dynamic subspace B[0..d_sub-1]
        int d_sub = D_SUB_INIT;
        std::array<std::array<float, D_OBS>, D_SUB_MAX> B{};
        std::array<float, D_OBS> v_cand{};
        float var_cand = 0.0f;
        float var_perp = 0.0f;

        // Local residual predictor:
        // y_target is the node's fast episodic target at (w_x, w_c).
        // Residual relative to S is computed live: y_res_center = y_target - yS(w_x, w_c),
        // preventing staleness when S updates elsewhere!
        std::array<float, D_OUT> y_target{};
        std::array<std::array<float, D_SUB_MAX>, D_OUT> W_z{};
        std::array<std::array<float, D_CTX>, D_OUT> W_c{};

        // Bimodal conditional cluster tracker
        std::array<float, D_OUT> mode1{};
        std::array<float, D_OUT> mode2{};
        float mode_w1 = 0.0f;
        float mode_w2 = 0.0f;

        // Reducible vs irreducible error tracker
        std::array<float, D_OUT> err_vec_ema{};
        float err_sq_ema = 0.0f;
        float consistency_ema = 0.0f;

        // 2-step horizon associative trace (from node active at t-2 to y_obs at t)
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

    struct ReplaySample {
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
        std::array<float, D_OUT> y{};
    };

    MGPGConfig cfg;
    Rng rng;
    SlowBilinearManifold<S_RANK> S;
    std::array<Node, N_MAX> nodes{};
    std::array<std::array<int, N_MAX>, N_MAX> edges{}; // -1 = none, >=0 = age
    std::array<ShadowSlot, M_SHADOW> shadows{};
    std::array<DormantSlot, M_DORMANT> dormant{};

    // Reservoir replay buffer (used ONLY when quiet_mode == 4 CONVENTIONAL_REPLAY)
    std::vector<ReplaySample> replay_buf;
    uint64_t total_conseq_seen = 0;

    // 2-step carried activation trace
    struct TraceStep {
        bool valid = false;
        int node_idx = -1;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
    };
    TraceStep trace1{}; // t - 1
    TraceStep trace2{}; // t - 2

    uint64_t active_ticks = 0;
    uint64_t quiet_ticks = 0;
    int num_splits = 0;
    int num_merges = 0;
    int num_prunes = 0;

    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit MGPGAgent(uint64_t seed, MGPGConfig c = {}) : cfg(c), rng(seed) {
        S.init(rng);
        for (int i = 0; i < N_MAX; ++i) {
            edges[i].fill(-1);
        }
        // Minimal seed N_0 = 4 nodes
        for (int i = 0; i < N_0; ++i) {
            init_node(i, std::array<float, D_OBS>{}, std::array<float, D_CTX>{}, false, 1.0f, false);
            nodes[i].hits = 0;
            nodes[i].maturity = 0.3f;
        }
        // Connect initial seed ring
        for (int i = 0; i < N_0; ++i) {
            int j = (i + 1) % N_0;
            edges[i][j] = edges[j][i] = 0;
        }
    }

    std::string name() const override {
        if (!cfg.use_slow_S) return "MGPG_SINGLE_MEM";
        if (!cfg.allow_dim_grow) return "MGPG_NO_DIM_GROW";
        return "MGPG";
    }

    void reset_ops_counter() override {
        total_ops = 0.0;
        ops_ticks = 0;
    }

    std::unique_ptr<IAgent> clone() const override {
        return std::make_unique<MGPGAgent>(*this);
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

    void init_node(int idx,
                   const std::array<float, D_OBS>& wx,
                   const std::array<float, D_CTX>& wc,
                   bool has_c,
                   float maturity,
                   bool prot) {
        Node& nd = nodes[idx];
        nd = Node{};
        nd.active = true;
        nd.is_protected = prot;
        nd.has_ctx = has_c;
        nd.maturity = maturity;
        nd.utility = prot ? 2.0f : 1.0f;
        nd.base_rate_ema = prot ? 0.03f : 0.12f;
        nd.salience_ema = 1.0f;
        nd.w_x = wx;
        nd.w_c = wc;
        init_orthonormal_basis(nd);
    }

    int count_active_nodes() const {
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active) ++cnt;
        }
        return cnt;
    }

    int count_protected_nodes() const {
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].is_protected) ++cnt;
        }
        return cnt;
    }

    int alloc_node_slot() {
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) return i;
        }
        return -1;
    }

    std::array<float, D_OUT> predict_node_local(int idx,
                                                const std::array<float, D_OBS>& x,
                                                const std::array<float, D_CTX>& c,
                                                double* ops = nullptr) const {
        const Node& nd = nodes[idx];
        std::array<float, D_OBS> dx{};
        for (int d = 0; d < D_OBS; ++d) dx[d] = x[d] - nd.w_x[d];

        std::array<float, D_SUB_MAX> z{};
        for (int k = 0; k < nd.d_sub; ++k) {
            z[k] = dot<D_OBS>(nd.B[k], dx);
        }
        std::array<float, D_CTX> dc{};
        if (norm2<D_CTX>(c) > 0.1f && nd.has_ctx) {
            for (int d = 0; d < D_CTX; ++d) dc[d] = c[d] - nd.w_c[d];
        }
        std::array<float, D_OUT> y = nd.y_target;
        if (cfg.use_slow_S) {
            auto yS_c = S.predict(nd.w_x, nd.w_c, ops);
            for (int o = 0; o < D_OUT; ++o) y[o] -= yS_c[o];
        }
        for (int o = 0; o < D_OUT; ++o) {
            float acc = y[o];
            for (int k = 0; k < nd.d_sub; ++k) acc += nd.W_z[o][k] * z[k];
            for (int d = 0; d < D_CTX; ++d) acc += nd.W_c[o][d] * dc[d];
            y[o] = acc;
        }
        if (ops) {
            *ops += static_cast<double>(nd.d_sub * D_OBS + D_OUT * (nd.d_sub + D_CTX));
        }
        return y;
    }

    std::array<float, D_OUT> predict_node_total(int idx,
                                                const std::array<float, D_OBS>& x,
                                                const std::array<float, D_CTX>& c,
                                                double* ops = nullptr) const {
        std::array<float, D_OUT> yS{};
        if (cfg.use_slow_S) yS = S.predict(x, c, ops);
        std::array<float, D_OUT> yF = predict_node_local(idx, x, c, ops);
        std::array<float, D_OUT> out{};
        for (int o = 0; o < D_OUT; ++o) out[o] = yS[o] + yF[o];
        return out;
    }

    // Distance metric between query (x, c) and node i
    float node_distance2(int idx,
                         const std::array<float, D_OBS>& x,
                         const std::array<float, D_CTX>& c,
                         bool c_present) const {
        const Node& nd = nodes[idx];
        if (nd.hits == 0) return 1e5f; // uninitialized seed
        float dx2 = dist2<D_OBS>(x, nd.w_x);
        if (nd.is_protected) {
            // Protected exception slot matches ONLY within tight receptive radius
            float cx = cosine_sim<D_OBS>(x, nd.w_x);
            float cc = (c_present && nd.has_ctx) ? cosine_sim<D_CTX>(c, nd.w_c) : 0.0f;
            if (cx > 0.87f && cc > 0.87f) {
                return 0.25f * (dx2 + dist2<D_CTX>(c, nd.w_c));
            }
            return 1e4f;
        }
        if (c_present) {
            float dc2 = nd.has_ctx ? dist2<D_CTX>(c, nd.w_c) : 2.5f;
            return dx2 + 1.6f * dc2;
        }
        // When context is absent (c_obs == 0), strongly prefer !has_ctx nodes so
        // ambiguous trials never hijack/corrupt contextual nodes!
        return dx2 + (nd.has_ctx ? 1.50f : 0.0f);
    }

    void find_top2(const std::array<float, D_OBS>& x,
                   const std::array<float, D_CTX>& c,
                   bool c_present,
                   int& b1, float& d1,
                   int& b2, float& d2) const {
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

    AgentPrediction predict(const AgentInput& obs_only) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;

        double ops = 0.0;
        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);

        std::array<float, D_OUT> yS{};
        if (cfg.use_slow_S) {
            yS = S.predict(x, c, &ops);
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
            pred.priority = 0.8f;
            total_ops += ops;
            ++ops_ticks;
            return pred;
        }

        // Case A: c_obs == 0 -> check 2-step trajectory trace continuation first, else bimodal ambiguity!
        if (!c_present) {
            // Check carried 1-step-ago prefix node (trace1)
            if (trace1.valid && trace1.node_idx >= 0 && nodes[trace1.node_idx].active) {
                const Node& tnode = nodes[trace1.node_idx];
                if (tnode.h2_hits >= 1 &&
                    cosine_sim<D_OBS>(x, tnode.h2_mid_x) > 0.80f &&
                    tnode.h2_reliability > 0.30f) {
                    pred.y_pred_1 = tnode.y_h2;
                    pred.y_pred_2 = predict_node_total(b1, x, c, &ops);
                    pred.y_horizon2 = tnode.y_h2;
                    pred.p_mode1 = clampf(0.5f + 0.45f * tnode.h2_reliability, 0.5f, 0.98f);
                    pred.uncertainty = clampf(1.0f - tnode.h2_reliability, 0.05f, 0.8f);
                    pred.priority = 0.35f;
                    total_ops += ops;
                    ++ops_ticks;
                    return pred;
                }
            }

            // Ambiguous absent context: gather x-closest nodes to extract top 2 distinct modes
            struct Cand { int idx; float dx2; float w; std::array<float, D_OUT> y; };
            std::vector<Cand> cands;
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].hits == 0 || nodes[i].is_protected) continue;
                float dx2 = dist2<D_OBS>(x, nodes[i].w_x);
                if (dx2 < 0.65f) {
                    float bonus = (!nodes[i].has_ctx) ? 1.8f : 1.0f;
                    float w = bonus * std::exp(-dx2 / 0.12f) * (0.2f + nodes[i].maturity);
                    // Evaluate using stored context w_c if node is contextual, or c=0 if ambiguous node
                    auto y_i = nodes[i].has_ctx
                        ? predict_node_total(i, x, nodes[i].w_c, &ops)
                        : predict_node_total(i, x, c, &ops);
                    normalize_inplace<D_OUT>(y_i);
                    cands.push_back({i, dx2, w, y_i});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return a.w > b.w;
            });

            if (!cands.empty()) {
                pred.y_pred_1 = cands[0].y;
                float w1 = cands[0].w;
                float w2 = 0.0f;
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
                    pred.p_mode1 = clampf(w1 / (w1 + w2 + 1e-6f), 0.1f, 0.9f);
                    pred.uncertainty = clampf(0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2)), 0.1f, 1.0f);
                } else if (nodes[b1].mode_w2 > 0.5f) {
                    pred.y_pred_2 = nodes[b1].mode2;
                    pred.p_mode1 = clampf(nodes[b1].mode_w1 / (nodes[b1].mode_w1 + nodes[b1].mode_w2 + 1e-6f), 0.1f, 0.9f);
                    pred.uncertainty = 0.6f;
                } else {
                    pred.y_pred_2 = pred.y_pred_1;
                    pred.p_mode1 = 0.5f;
                    pred.uncertainty = 0.75f;
                }
                pred.y_horizon2 = pred.y_pred_1;
                pred.priority = clampf(0.3f + 0.5f * pred.uncertainty, 0.0f, 1.0f);
                total_ops += ops;
                ++ops_ticks;
                return pred;
            }
        }

        // Case B: Context is present (standard conditional, compositional, rare, trajectory prefix/outcome, noise)
        std::array<float, D_OUT> yF = predict_node_local(b1, x, c, &ops);
        float alpha_F = 1.0f;
        if (cfg.use_slow_S) {
            // Receptive-field gate: F dominates inside seen neighborhood (d1 small),
            // and cleanly hands off to factorized S for out-of-distribution novel compositions!
            alpha_F = nodes[b1].is_protected ? 1.0f : std::exp(-(d1 * d1) / 0.05f);
        }
        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = yS[o] + alpha_F * yF[o];
        }
        pred.y_pred_2 = (b2 >= 0 && nodes[b2].hits > 0)
            ? predict_node_total(b2, x, c, &ops)
            : pred.y_pred_1;

        // 2-step horizon continuation from matched node
        if (nodes[b1].h2_hits >= 1) {
            pred.y_horizon2 = nodes[b1].y_h2;
        } else {
            pred.y_horizon2 = pred.y_pred_1;
        }

        // Calibrated probability vs separate priority/significance!
        float nov = clampf(d1 / 1.0f, 0.0f, 1.0f);
        float unc_node = clampf(std::sqrt(nodes[b1].err_sq_ema), 0.0f, 1.0f);
        pred.uncertainty = clampf(0.55f * nov + 0.45f * unc_node, 0.01f, 1.0f);

        if (nodes[b1].is_protected) {
            // Rare high-significance exception: LOW probability, HIGH priority!
            pred.p_mode1 = clampf(nodes[b1].base_rate_ema, 0.02f, 0.25f);
            pred.priority = clampf(0.45f + 0.14f * nodes[b1].salience_ema, 0.6f, 1.0f);
        } else {
            pred.p_mode1 = clampf(1.0f - 0.5f * unc_node - 0.3f * nov, 0.05f, 0.99f);
            float base_prio = 0.20f * nov + 0.35f * unc_node + 0.12f * (nodes[b1].salience_ema - 1.0f);
            // Contradiction check against carried 2-step trace (t - 2)
            if (trace2.valid && trace2.node_idx >= 0 && nodes[trace2.node_idx].active) {
                const Node& t2 = nodes[trace2.node_idx];
                if (t2.h2_hits >= 1 && cosine_sim<D_OBS>(x, t2.h2_mid_x) > 0.78f) {
                    float conflict = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, t2.y_h2));
                    if (conflict > 0.35f) {
                        base_prio = std::max(base_prio, 0.75f + 0.25f * conflict);
                        pred.uncertainty = std::max(pred.uncertainty, 0.65f);
                    }
                }
            }
            pred.priority = clampf(base_prio, 0.02f, 1.0f);
        }

        total_ops += ops;
        ++ops_ticks;
        return pred;
    }

    void observe_and_learn(const AgentInput& input) override {
        if (!input.has_input) {
            quiet_step();
            return;
        }
        ++active_ticks;
        double ops = 0.0;
        const auto& x = input.x_obs;
        const auto& c = input.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);

        // Reservoir replay update (for CONVENTIONAL_REPLAY arm fairness)
        if (input.has_consequence) {
            ++total_conseq_seen;
            ReplaySample smp{x, c, input.y_obs};
            if (replay_buf.size() < REPLAY_CAP) {
                replay_buf.push_back(smp);
            } else {
                uint64_t j = rng.next_u64() % total_conseq_seen;
                if (j < REPLAY_CAP) replay_buf[j] = smp;
            }
        }

        // Decay base rate; only decay utility / increment stale_ticks on non-noise or uncorroborated nodes
        // Wait: to keep genuinely consolidated long-term nodes from being wiped out during a 200-step noise burst,
        // decay utility very gently and only prune low-hit / low-maturity unused nodes.
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            nodes[i].base_rate_ema *= 0.985f;
            nodes[i].utility *= 0.999f;
            ++nodes[i].stale_ticks;
        }

        // Find uninitialized seed node if any
        int uninit = -1;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].hits == 0) {
                uninit = i;
                break;
            }
        }

        int b1 = -1, b2 = -1;
        float d1 = 1e9f, d2 = 1e9f;
        find_top2(x, c, c_present, b1, d1, b2, d2);

        // Check dormant archive for reversible reactivation if far from active nodes
        if (uninit < 0 && d1 > 0.45f) {
            for (int d = 0; d < M_DORMANT; ++d) {
                if (!dormant[d].active) continue;
                float cx = cosine_sim<D_OBS>(x, dormant[d].node.w_x);
                bool ctx_ok = (!c_present && !dormant[d].node.has_ctx) ||
                              (c_present && dormant[d].node.has_ctx && cosine_sim<D_CTX>(c, dormant[d].node.w_c) > 0.90f);
                if (cx > 0.92f && ctx_ok) {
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

        // 1. If uninitialized seed exists and input doesn't closely match an existing node
        if (uninit >= 0 && (b1 < 0 || d1 > 0.25f)) {
            init_node(uninit, x, c, c_present, 0.6f, false);
            matched_node = uninit;
            d1 = 0.0f;
        } else if (input.has_consequence && input.consequence_mag > 2.0f) {
            // High-significance rare exception or contradiction cue:
            // Check if already close to a protected slot
            bool hits_prot = (b1 >= 0 && nodes[b1].is_protected && d1 < 0.35f);
            if (!hits_prot) {
                // Compute prediction error against current best node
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
        // Also check: if !c_present (ambiguous) matched a contextual node (d1 includes 1.50 penalty),
        // route through ShadowBuffer to create a dedicated !has_ctx node instead of corrupting contextual node!
        bool ctx_mismatch_ambig = (!c_present && b1 >= 0 && nodes[b1].hits > 0 && nodes[b1].has_ctx);
        if (matched_node == b1 && (ctx_mismatch_ambig || d1 > (c_present ? 1.30f : 0.45f))) {
            // Novel region outside existing receptive fields -> route through ShadowBuffer
            // so irreducible Gaussian noise distractors NEVER bloat F!
            int sh_match = -1;
            int sh_lru = 0;
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (int k = 0; k < M_SHADOW; ++k) {
                if (!shadows[k].active) {
                    sh_lru = k;
                    oldest_tick = 0;
                    break;
                }
                if (shadows[k].last_tick < oldest_tick) {
                    oldest_tick = shadows[k].last_tick;
                    sh_lru = k;
                }
                float cx = cosine_sim<D_OBS>(x, shadows[k].w_x);
                bool ctx_ok = (!c_present && !shadows[k].has_ctx) ||
                              (c_present && shadows[k].has_ctx && cosine_sim<D_CTX>(c, shadows[k].w_c) > 0.85f);
                if (cx > (c_present ? 0.55f : 0.82f) && ctx_ok) {
                    sh_match = k;
                    break;
                }
            }

            if (sh_match >= 0) {
                ShadowSlot& sh = shadows[sh_match];
                bool corr_ok = true;
                if (input.has_consequence && sh.has_y) {
                    // Require outcome consistency OR ambiguous (!c_present) to confirm reducible structure!
                    float cy = cosine_sim<D_OUT>(input.y_obs, sh.y_obs_ema);
                    corr_ok = (!c_present) || (cy > 0.35f);
                }
                if (corr_ok && sh.hits >= 1) {
                    // Corroborated repeatable pattern -> promote to F!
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
                        if (!sh.has_y) {
                            sh.y_obs_ema = input.y_obs;
                            sh.has_y = true;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) sh.y_obs_ema[o] = 0.5f * sh.y_obs_ema[o] + 0.5f * input.y_obs[o];
                        }
                    }
                }
                // Do NOT corrupt b1 with an unpromoted novel shadow trial
                if (matched_node != b1) {
                    // Promoted! Proceed to update matched_node below
                } else {
                    update_trace_and_delayed(matched_node, x, c, input, &ops);
                    total_ops += ops;
                    ++ops_ticks;
                    return;
                }
            } else {
                // Insert new candidate into shadow buffer (LRU)
                ShadowSlot& sh = shadows[sh_lru];
                sh.active = true;
                sh.has_ctx = c_present;
                sh.has_y = input.has_consequence;
                sh.hits = 1;
                sh.last_tick = active_ticks;
                sh.w_x = x;
                sh.w_c = c;
                if (input.has_consequence) sh.y_obs_ema = input.y_obs;
                update_trace_and_delayed(-1, x, c, input, &ops);
                total_ops += ops;
                ++ops_ticks;
                return;
            }
        }

        if (matched_node < 0) {
            update_trace_and_delayed(-1, x, c, input, &ops);
            total_ops += ops;
            ++ops_ticks;
            return;
        }

        Node& nd = nodes[matched_node];
        nd.hits += 1;
        nd.stale_ticks = 0;
        nd.base_rate_ema = clampf(nd.base_rate_ema + 0.03f, 0.0f, 1.0f);
        nd.utility = clampf(nd.utility + 0.12f, 0.0f, 3.0f);
        nd.maturity = std::min(1.0f, nd.maturity + 0.15f);
        if (input.has_consequence) {
            nd.salience_ema = 0.85f * nd.salience_ema + 0.15f * input.consequence_mag;
        }

        // Update prototype smoothly (unless protected or uninitialized first hit)
        if (nd.hits == 1) {
            nd.w_x = x;
            nd.w_c = c;
            nd.has_ctx = c_present;
        } else if (!nd.is_protected && d1 < 0.85f) {
            float eta_w = 0.04f;
            for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += eta_w * (x[d] - nd.w_x[d]);
            normalize_inplace<D_OBS>(nd.w_x);
            if (c_present && nd.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) nd.w_c[d] += eta_w * (c[d] - nd.w_c[d]);
                normalize_inplace<D_CTX>(nd.w_c);
            }
        }

        // Update GNG topology edge between b1 and b2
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

        // Subspace update & Oja incremental PCA dim expansion (2 -> 6)
        std::array<float, D_OBS> dx{};
        for (int d = 0; d < D_OBS; ++d) dx[d] = x[d] - nd.w_x[d];
        std::array<float, D_SUB_MAX> z{};
        for (int k = 0; k < nd.d_sub; ++k) z[k] = dot<D_OBS>(nd.B[k], dx);
        std::array<float, D_OBS> r_perp = dx;
        for (int k = 0; k < nd.d_sub; ++k) {
            for (int d = 0; d < D_OBS; ++d) r_perp[d] -= z[k] * nd.B[k][d];
        }

        if (nd.hits >= 2 && !nd.is_protected) {
            // Oja update on B[0..d_sub-1] + Gram-Schmidt
            for (int k = 0; k < nd.d_sub; ++k) {
                for (int d = 0; d < D_OBS; ++d) {
                    nd.B[k][d] += 0.025f * z[k] * (dx[d] - z[k] * nd.B[k][d]);
                }
                for (int p = 0; p < k; ++p) {
                    float pr = dot<D_OBS>(nd.B[k], nd.B[p]);
                    for (int d = 0; d < D_OBS; ++d) nd.B[k][d] -= pr * nd.B[p][d];
                }
                normalize_inplace<D_OBS>(nd.B[k]);
            }
            // Candidate extra component on r_perp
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

        // Update predictors when consequence arrives
        if (input.has_consequence) {
            nd.conseq_hits += 1;
            std::array<float, D_OUT> yS{};
            if (cfg.use_slow_S) yS = S.predict(x, c, &ops);

            std::array<float, D_OUT> yF = predict_node_local(matched_node, x, c, &ops);
            std::array<float, D_OUT> err_tot{};
            float err_sq = 0.0f;
            float cos_tot = cosine_sim<D_OUT>([&]() {
                std::array<float, D_OUT> yt{};
                for (int o = 0; o < D_OUT; ++o) yt[o] = yS[o] + yF[o];
                return yt;
            }(), input.y_obs);
            for (int o = 0; o < D_OUT; ++o) {
                err_tot[o] = input.y_obs[o] - (yS[o] + yF[o]);
                err_sq += err_tot[o] * err_tot[o];
            }

            // Track reducible bias vs random variance
            float prev_norm = norm2<D_OUT>(nd.err_vec_ema);
            if (prev_norm > 0.04f) {
                float c_err = cosine_sim<D_OUT>(err_tot, nd.err_vec_ema);
                nd.consistency_ema = 0.80f * nd.consistency_ema + 0.20f * c_err;
            }
            for (int o = 0; o < D_OUT; ++o) {
                nd.err_vec_ema[o] = 0.80f * nd.err_vec_ema[o] + 0.20f * err_tot[o];
            }
            nd.err_sq_ema = 0.85f * nd.err_sq_ema + 0.15f * (err_sq / static_cast<float>(D_OUT));

            // Slow S online update (only on mature unprotected contextual hits so noise & rare exceptions don't corrupt S!)
            if (cfg.use_slow_S && c_present && !nd.is_protected && nd.maturity >= 0.7f) {
                float lr_s_on = (cos_tot < 0.25f && nd.consistency_ema > 0.35f) ? 0.008f : 0.0025f;
                S.update(x, c, input.y_obs, lr_s_on, 1e-4f, &ops);
            }

            // Update fast F episodic target y_target and local subspace slopes W_z, W_c
            std::array<float, D_CTX> dctx{};
            if (c_present && nd.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) dctx[d] = c[d] - nd.w_c[d];
            }
            bool strong_shift = (c_present && cos_tot < 0.25f && nd.consistency_ema > 0.30f);
            float lr_f = (nd.conseq_hits <= 2 || nd.is_protected || strong_shift) ? 0.85f : 0.35f;
            float lr_w = 0.28f;
            auto y_tot_now = predict_node_total(matched_node, x, c, &ops);
            for (int o = 0; o < D_OUT; ++o) {
                float e_loc = input.y_obs[o] - y_tot_now[o];
                nd.y_target[o] += lr_f * e_loc;
                for (int k = 0; k < nd.d_sub; ++k) {
                    nd.W_z[o][k] = 0.997f * nd.W_z[o][k] + lr_w * e_loc * z[k];
                }
                for (int d = 0; d < D_CTX; ++d) {
                    nd.W_c[o][d] = 0.997f * nd.W_c[o][d] + lr_w * e_loc * dctx[d];
                }
            }
            ops += static_cast<double>(D_OUT * (nd.d_sub + D_CTX) * 2);

            // Bimodal cluster tracker & Split test (stationary bimodal when !c_present!)
            if (!nd.is_protected) {
                if (!c_present) {
                    if (nd.mode_w1 == 0.0f) {
                        nd.mode1 = input.y_obs;
                        nd.mode_w1 = 1.0f;
                    } else {
                        float c1 = cosine_sim<D_OUT>(input.y_obs, nd.mode1);
                        float c2 = (nd.mode_w2 > 0.0f) ? cosine_sim<D_OUT>(input.y_obs, nd.mode2) : -1.0f;
                        if (nd.mode_w2 == 0.0f && c1 < 0.55f) {
                            nd.mode2 = input.y_obs;
                            nd.mode_w2 = 1.0f;
                        } else if (c1 >= c2) {
                            for (int o = 0; o < D_OUT; ++o) nd.mode1[o] = 0.8f * nd.mode1[o] + 0.2f * input.y_obs[o];
                            nd.mode_w1 = 0.95f * nd.mode_w1 + 1.0f;
                            nd.mode_w2 *= 0.95f;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) nd.mode2[o] = 0.8f * nd.mode2[o] + 0.2f * input.y_obs[o];
                            nd.mode_w2 = 0.95f * nd.mode_w2 + 1.0f;
                            nd.mode_w1 *= 0.95f;
                        }
                    }

                    // Split node if conditional error is genuinely bimodal
                    if (nd.hits >= 6 && nd.mode_w1 > 1.3f && nd.mode_w2 > 1.3f &&
                        cosine_sim<D_OUT>(nd.mode1, nd.mode2) < 0.55f) {
                        int sib = alloc_node_slot();
                        if (sib >= 0) {
                            init_node(sib, nd.w_x, nd.w_c, nd.has_ctx, 0.85f, false);
                            nd.y_target = nd.mode1;
                            nodes[sib].y_target = nd.mode2;
                            nodes[sib].hits = 4;
                            nodes[sib].conseq_hits = 4;
                            nodes[sib].mode1 = nd.mode2;
                            nodes[sib].mode_w1 = nd.mode_w2;
                            nd.mode_w2 = 0.0f;
                            nd.mode2.fill(0.0f);
                            edges[matched_node][sib] = edges[sib][matched_node] = 0;
                            ++num_splits;
                        }
                    }
                } else {
                    // Contextual node: grow a child node ONLY if sustained reducible error remains high
                    // after local subspace expansion, and input is well separated from node center!
                    float ev2 = dot<D_OUT>(nd.err_vec_ema, nd.err_vec_ema);
                    float red_ratio = ev2 / (nd.err_sq_ema * static_cast<float>(D_OUT) + 1e-5f);
                    float dx2_center = dist2<D_OBS>(x, nd.w_x);
                    if (nd.hits >= 12 && nd.err_sq_ema > 0.14f && red_ratio > 0.50f &&
                        nd.consistency_ema > 0.38f && dx2_center > 0.45f) {
                        int child = alloc_node_slot();
                        if (child >= 0) {
                            init_node(child, x, c, c_present, 0.50f, false);
                            nodes[child].y_target = input.y_obs;
                            nodes[child].hits = 2;
                            nodes[child].conseq_hits = 2;
                            nodes[child].mode1 = input.y_obs;
                            nodes[child].mode_w1 = 1.0f;
                            edges[matched_node][child] = edges[child][matched_node] = 0;
                            nd.err_vec_ema.fill(0.0f);
                            nd.err_sq_ema *= 0.25f;
                            nd.consistency_ema = 0.0f;
                        }
                    }
                }
            }
        }

        // Update 2-step trajectory trace
        update_trace_and_delayed(matched_node, x, c, input, &ops);

        // Periodic structural maintenance (merge by contextual predictive equivalence + reversible prune)
        if (active_ticks % 25 == 0) {
            run_structural_maintenance(&ops);
        }

        total_ops += ops;
        ++ops_ticks;
    }

    void update_trace_and_delayed(int matched_node,
                                  const std::array<float, D_OBS>& x,
                                  const std::array<float, D_CTX>& c,
                                  const AgentInput& input,
                                  double* ops) {
        if (input.has_consequence && trace2.valid && trace2.node_idx >= 0 && nodes[trace2.node_idx].active) {
            Node& t2 = nodes[trace2.node_idx];
            // Only learn/update 2-step trace if NOT a high-salience contradiction (consequence_mag <= 1.5),
            // or if this is the first time t2 observes a delayed outcome!
            if (t2.h2_hits == 0 || input.consequence_mag <= 1.5f) {
                if (t2.h2_hits == 0) {
                    t2.y_h2 = input.y_obs;
                    if (trace1.valid) t2.h2_mid_x = trace1.x;
                    t2.h2_reliability = 0.65f;
                } else {
                    float c_h2 = cosine_sim<D_OUT>(input.y_obs, t2.y_h2);
                    t2.h2_reliability = 0.8f * t2.h2_reliability + 0.2f * c_h2;
                    for (int o = 0; o < D_OUT; ++o) {
                        t2.y_h2[o] = 0.75f * t2.y_h2[o] + 0.25f * input.y_obs[o];
                    }
                    if (trace1.valid) {
                        for (int d = 0; d < D_OBS; ++d) {
                            t2.h2_mid_x[d] = 0.8f * t2.h2_mid_x[d] + 0.2f * trace1.x[d];
                        }
                        normalize_inplace<D_OBS>(t2.h2_mid_x);
                    }
                }
                t2.h2_hits += 1;
            }
        }
        (void)ops;
        trace2 = trace1;
        trace1.valid = true;
        trace1.node_idx = matched_node;
        trace1.x = x;
        trace1.c = c;
    }

    void run_structural_maintenance(double* ops) {
        // 1. Collect probe contexts from mature contextual nodes
        std::vector<std::array<float, D_CTX>> probe_ctxs;
        for (int i = 0; i < N_MAX && probe_ctxs.size() < 6; ++i) {
            if (!nodes[i].active || !nodes[i].has_ctx || nodes[i].hits < 4) continue;
            bool distinct = true;
            for (const auto& pc : probe_ctxs) {
                if (cosine_sim<D_CTX>(pc, nodes[i].w_c) > 0.85f) {
                    distinct = false;
                    break;
                }
            }
            if (distinct) probe_ctxs.push_back(nodes[i].w_c);
        }

        // 2. Merge ONLY on contextual predictive equivalence (NOT input cosine!)
        if (!probe_ctxs.empty()) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].is_protected || nodes[i].maturity < 0.85f || nodes[i].hits < 6) continue;
                for (int j = i + 1; j < N_MAX; ++j) {
                    if (!nodes[j].active || nodes[j].is_protected || nodes[j].maturity < 0.85f || nodes[j].hits < 6) continue;
                    if (nodes[i].has_ctx != nodes[j].has_ctx) continue;
                    if (edges[i][j] < 0 && dist2<D_OBS>(nodes[i].w_x, nodes[j].w_x) > 0.35f) continue;

                    // Do not merge bimodal siblings!
                    if (!nodes[i].has_ctx &&
                        cosine_sim<D_OUT>(nodes[i].y_target, nodes[j].y_target) < 0.72f) {
                        continue;
                    }
                    if (nodes[i].has_ctx && cosine_sim<D_CTX>(nodes[i].w_c, nodes[j].w_c) < 0.85f) {
                        continue;
                    }

                    // Contextual predictive equivalence test across probe contexts!
                    std::array<float, D_OBS> x_mid{};
                    for (int d = 0; d < D_OBS; ++d) x_mid[d] = 0.5f * (nodes[i].w_x[d] + nodes[j].w_x[d]);
                    normalize_inplace<D_OBS>(x_mid);

                    float min_cos = 1.0f;
                    float sum_mse = 0.0f;
                    for (const auto& pc : probe_ctxs) {
                        auto pi = predict_node_total(i, nodes[i].w_x, pc, ops);
                        auto pj = predict_node_total(j, nodes[j].w_x, pc, ops);
                        min_cos = std::min(min_cos, cosine_sim<D_OUT>(pi, pj));
                        sum_mse += mse<D_OUT>(pi, pj);
                    }
                    float mean_mse = sum_mse / static_cast<float>(probe_ctxs.size());
                    if (min_cos > 0.95f && mean_mse < 0.008f) {
                        // Merge j into i
                        float wi = static_cast<float>(nodes[i].hits);
                        float wj = static_cast<float>(nodes[j].hits);
                        float wsum = wi + wj;
                        for (int d = 0; d < D_OBS; ++d) {
                            nodes[i].w_x[d] = (wi * nodes[i].w_x[d] + wj * nodes[j].w_x[d]) / wsum;
                        }
                        normalize_inplace<D_OBS>(nodes[i].w_x);
                        for (int o = 0; o < D_OUT; ++o) {
                            nodes[i].y_target[o] = (wi * nodes[i].y_target[o] + wj * nodes[j].y_target[o]) / wsum;
                        }
                        nodes[i].hits += nodes[j].hits;
                        nodes[i].utility = std::max(nodes[i].utility, nodes[j].utility);
                        for (int k = 0; k < N_MAX; ++k) {
                            if (edges[j][k] >= 0 && k != i) {
                                edges[i][k] = edges[k][i] = 0;
                            }
                            edges[j][k] = edges[k][j] = -1;
                        }
                        nodes[j].active = false;
                        ++num_merges;
                    }
                }
            }
        }

        // 3. Reversible prune of genuinely low-hit / unused low-utility nodes (preserve consolidated mature nodes!)
        int active_cnt = count_active_nodes();
        for (int i = 0; i < N_MAX && active_cnt > N_0; ++i) {
            if (!nodes[i].active || nodes[i].is_protected) continue;
            if (nodes[i].conseq_hits < 4 && nodes[i].stale_ticks > 220 && nodes[i].utility < 0.20f) {
                for (int d = 0; d < M_DORMANT; ++d) {
                    if (!dormant[d].active) {
                        dormant[d].active = true;
                        dormant[d].node = nodes[i];
                        break;
                    }
                }
                for (int k = 0; k < N_MAX; ++k) edges[i][k] = edges[k][i] = -1;
                nodes[i].active = false;
                --active_cnt;
                ++num_prunes;
            }
        }
    }

    void quiet_step() override {
        ++quiet_ticks;
        // 1=PAUSED_CTRL: zero computation
        if (cfg.quiet_mode == 1) return;

        double ops = 0.0;

        // Clear carried trajectory trace during genuine quiet intervals
        if (quiet_ticks == 1) {
            trace1.valid = false;
            trace2.valid = false;
        }

        // Gather mature unprotected contextual nodes that actually observed consequences
        std::vector<int> pool;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && !nodes[i].is_protected &&
                nodes[i].has_ctx && nodes[i].maturity >= 0.75f && nodes[i].conseq_hits >= 2) {
                pool.push_back(i);
            }
        }
        if (pool.empty()) return;

        // 2=FROZEN_PLAST_STRUCT: internal activation/replay runs, but ZERO plasticity and ZERO structural ops
        if (cfg.quiet_mode == 2) {
            for (int rep = 0; rep < 3; ++rep) {
                int idx = pool[rng.randint(0, static_cast<int>(pool.size()))];
                (void)predict_node_total(idx, nodes[idx].w_x, nodes[idx].w_c, &ops);
            }
            total_ops += ops;
            ++ops_ticks;
            return;
        }

        if (!cfg.use_slow_S) return;

        // 4=CONVENTIONAL_REPLAY: uniform replay from reservoir buffer directly into S (no F subspace, no residual transfer, no merge)
        if (cfg.quiet_mode == 4) {
            if (replay_buf.empty()) return;
            for (int rep = 0; rep < 3; ++rep) {
                const auto& smp = replay_buf[rng.randint(0, static_cast<int>(replay_buf.size()))];
                S.update(smp.x, smp.c, smp.y, 0.008f, 1e-4f, &ops);
            }
            total_ops += ops;
            ++ops_ticks;
            return;
        }

        // Compute priority weights based on live discrepancy between F and S
        std::vector<float> weights(pool.size(), 1.0f);
        float wsum = 0.0f;
        for (size_t k = 0; k < pool.size(); ++k) {
            int idx = pool[k];
            auto yS_c = S.predict(nodes[idx].w_x, nodes[idx].w_c, &ops);
            float disc2 = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                float d = nodes[idx].y_target[o] - yS_c[o];
                disc2 += d * d;
            }
            float w = (cfg.quiet_mode == 3) ? 1.0f : (0.15f + std::sqrt(disc2)) * (0.3f + nodes[idx].utility);
            weights[k] = w;
            wsum += w;
        }

        for (int rep = 0; rep < 3; ++rep) {
            float u = rng.uniform(0.0f, wsum);
            size_t chosen = 0;
            float acc = 0.0f;
            for (size_t k = 0; k < pool.size(); ++k) {
                acc += weights[k];
                if (acc >= u) { chosen = k; break; }
            }
            int idx = pool[chosen];
            Node& nd = nodes[idx];

            // Sample around node's local subspace manifold B_i
            std::array<float, D_OBS> x_gen = nd.w_x;
            for (int d = 0; d < nd.d_sub; ++d) {
                float eps_z = rng.normal(0.0f, 0.06f);
                for (int j = 0; j < D_OBS; ++j) x_gen[j] += eps_z * nd.B[d][j];
            }
            normalize_inplace<D_OBS>(x_gen);
            std::array<float, D_CTX> c_gen = nd.w_c;

            if (cfg.quiet_mode == 3) {
                // 3=SHUFFLED_NOISE_QUIET: matched compute & marginal stats, shuffled target from random other node!
                int other = pool[rng.randint(0, static_cast<int>(pool.size()))];
                auto y_shuf = predict_node_total(other, nodes[other].w_x, nodes[other].w_c, &ops);
                normalize_inplace<D_OUT>(y_shuf);
                S.update(x_gen, c_gen, y_shuf, 0.008f, 1e-4f, &ops);
                continue;
            }

            // 0=SILENT_ACTIVE: Endogenous structured consolidation from F -> S
            auto y_target = predict_node_total(idx, x_gen, c_gen, &ops);
            normalize_inplace<D_OUT>(y_target);
            S.update(x_gen, c_gen, y_target, 0.008f, 1e-4f, &ops);
        }

        if (cfg.quiet_mode == 0 && quiet_ticks % 25 == 0) {
            run_structural_maintenance(&ops);
        }

        total_ops += ops;
        ++ops_ticks;
    }

    AgentStats stats() const override {
        AgentStats st{};
        int active_cnt = 0;
        int edge_cnt = 0;
        float dim_sum = 0.0f;
        size_t node_params = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            ++active_cnt;
            dim_sum += static_cast<float>(nodes[i].d_sub);
            // Active node params: w_x + w_c + B[d_sub] + y_target + W_z[d_sub] + W_c + y_h2
            node_params += static_cast<size_t>(
                D_OBS + D_CTX + nodes[i].d_sub * D_OBS + D_OUT +
                D_OUT * nodes[i].d_sub + D_OUT * D_CTX + D_OUT);
            for (int j = i + 1; j < N_MAX; ++j) {
                if (nodes[j].active && edges[i][j] >= 0) ++edge_cnt;
            }
        }
        st.num_nodes = active_cnt;
        st.num_edges = edge_cnt;
        st.mean_local_dim = (active_cnt > 0) ? (dim_sum / static_cast<float>(active_cnt)) : 0.0f;
        st.total_params = node_params + (cfg.use_slow_S ? SlowBilinearManifold<S_RANK>::param_count() : 0);
        st.state_bytes = sizeof(*this) + replay_buf.capacity() * sizeof(ReplaySample);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.num_splits = num_splits;
        st.num_merges = num_merges;
        st.num_prunes = num_prunes;
        st.effective_rank = cfg.use_slow_S ? static_cast<float>(S_RANK) : 0.0f;
        return st;
    }
};

// ============================================================================
// Baseline 1: BASE_VANILLA_GNG_PRED (Standard Fritzke GNG + Local Linear Readout)
// ============================================================================
class VanillaGNGPredAgent final : public IAgent {
public:
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 96;
    static constexpr int D_IN = D_OBS + D_CTX;
    static constexpr int LAMBDA = 18;
    static constexpr int MAX_AGE = 50;

    struct Node {
        bool active = false;
        int hits = 0;
        std::array<float, D_IN> w{};
        float error_acc = 0.0f;
        std::array<std::array<float, D_IN + 1>, D_OUT> W{};
        std::array<float, D_OUT> y_h2{};
    };

    Rng rng;
    std::array<Node, N_MAX> nodes{};
    std::array<std::array<int, N_MAX>, N_MAX> edges{};
    int steps = 0;
    int num_prunes = 0;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit VanillaGNGPredAgent(uint64_t seed) : rng(seed) {
        for (int i = 0; i < N_MAX; ++i) edges[i].fill(-1);
        for (int i = 0; i < N_0; ++i) {
            nodes[i].active = true;
            for (int d = 0; d < D_IN; ++d) nodes[i].w[d] = rng.normal(0.0f, 0.1f);
        }
        for (int i = 0; i < N_0; ++i) {
            int j = (i + 1) % N_0;
            edges[i][j] = edges[j][i] = 0;
        }
    }

    std::string name() const override { return "BASE_VANILLA_GNG_PRED"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<VanillaGNGPredAgent>(*this); }

    static std::array<float, D_IN> concat_in(const std::array<float, D_OBS>& x,
                                             const std::array<float, D_CTX>& c) {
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
        s1 = s2 = -1;
        d1 = 1e9f;
        float d2 = 1e9f;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            float d = 0.0f;
            int lim = c_present ? D_IN : D_OBS;
            for (int k = 0; k < lim; ++k) {
                float diff = z[k] - nodes[i].w[k];
                d += diff * diff;
            }
            if (d < d1) {
                d2 = d1; s2 = s1;
                d1 = d;  s1 = i;
            } else if (d < d2) {
                d2 = d;  s2 = i;
            }
        }
    }

    AgentPrediction predict(const AgentInput& obs_only) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        auto z = concat_in(obs_only.x_obs, obs_only.c_obs);
        bool c_present = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        int s1 = -1, s2 = -1;
        float d1 = 0.0f;
        find_top2(z, c_present, s1, s2, d1);
        ops += static_cast<double>(N_MAX * D_IN);
        if (s1 >= 0) pred.y_pred_1 = eval_node(nodes[s1], z, &ops);
        if (s2 >= 0) pred.y_pred_2 = eval_node(nodes[s2], z, &ops);
        else pred.y_pred_2 = pred.y_pred_1;
        pred.y_horizon2 = pred.y_pred_1;
        pred.p_mode1 = c_present ? clampf(1.0f - 0.3f * d1, 0.1f, 0.99f) : 0.5f;
        pred.uncertainty = clampf(0.4f * d1, 0.01f, 1.0f);
        pred.priority = pred.uncertainty;
        total_ops += ops;
        ++ops_ticks;
        return pred;
    }

    void observe_and_learn(const AgentInput& input) override {
        if (!input.has_input) return;
        ++steps;
        double ops = 0.0;
        auto z = concat_in(input.x_obs, input.c_obs);
        bool c_present = (norm2<D_CTX>(input.c_obs) > 0.1f);
        int s1 = -1, s2 = -1;
        float d1 = 0.0f;
        find_top2(z, c_present, s1, s2, d1);
        if (s1 < 0) return;

        // Decay error accumulators
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active) nodes[i].error_acc *= 0.995f;
        }

        // Standard Fritzke GNG weight adaptation
        nodes[s1].hits += 1;
        for (int k = 0; k < D_IN; ++k) nodes[s1].w[k] += 0.06f * (z[k] - nodes[s1].w[k]);
        for (int j = 0; j < N_MAX; ++j) {
            if (edges[s1][j] >= 0) {
                for (int k = 0; k < D_IN; ++k) nodes[j].w[k] += 0.008f * (z[k] - nodes[j].w[k]);
                edges[s1][j] = edges[j][s1] = edges[s1][j] + 1;
                if (edges[s1][j] > MAX_AGE) {
                    edges[s1][j] = edges[j][s1] = -1;
                }
            }
        }
        if (s2 >= 0 && s2 != s1) edges[s1][s2] = edges[s2][s1] = 0;

        // Train local linear readout on input & accumulate raw prediction error (NO noise gate!)
        if (input.has_consequence) {
            auto y_hat = eval_node(nodes[s1], z, &ops);
            float e2 = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                float e = input.y_obs[o] - y_hat[o];
                e2 += e * e;
                nodes[s1].W[o][D_IN] += 0.15f * e;
                for (int k = 0; k < D_IN; ++k) {
                    nodes[s1].W[o][k] += 0.15f * e * z[k];
                }
            }
            nodes[s1].error_acc += e2;
            ops += static_cast<double>(D_OUT * (D_IN + 1) * 2);
        } else {
            nodes[s1].error_acc += 0.1f * d1;
        }

        // Every LAMBDA steps, insert new node at max-error node q
        if (steps % LAMBDA == 0) {
            int q = -1;
            float max_e = -1.0f;
            int free_slot = -1;
            for (int i = 0; i < N_MAX; ++i) {
                if (nodes[i].active) {
                    if (nodes[i].error_acc > max_e) {
                        max_e = nodes[i].error_acc;
                        q = i;
                    }
                } else if (free_slot < 0) {
                    free_slot = i;
                }
            }
            if (free_slot >= 0 && q >= 0 && max_e > 0.25f) {
                int f = -1;
                float f_e = -1.0f;
                for (int j = 0; j < N_MAX; ++j) {
                    if (edges[q][j] >= 0 && nodes[j].active && nodes[j].error_acc > f_e) {
                        f_e = nodes[j].error_acc;
                        f = j;
                    }
                }
                if (f < 0) f = s2 >= 0 ? s2 : q;
                Node& nr = nodes[free_slot];
                nr = Node{};
                nr.active = true;
                for (int k = 0; k < D_IN; ++k) nr.w[k] = 0.5f * (nodes[q].w[k] + nodes[f].w[k]);
                for (int o = 0; o < D_OUT; ++o) {
                    for (int k = 0; k <= D_IN; ++k) {
                        nr.W[o][k] = 0.5f * (nodes[q].W[o][k] + nodes[f].W[o][k]);
                    }
                }
                nodes[q].error_acc *= 0.5f;
                nodes[f].error_acc *= 0.5f;
                nr.error_acc = nodes[q].error_acc;
                edges[q][f] = edges[f][q] = -1;
                edges[q][free_slot] = edges[free_slot][q] = 0;
                edges[f][free_slot] = edges[free_slot][f] = 0;
            }
        }
        total_ops += ops;
        ++ops_ticks;
    }

    void quiet_step() override {}

    AgentStats stats() const override {
        AgentStats st{};
        int active_cnt = 0;
        int edge_cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            ++active_cnt;
            for (int j = i + 1; j < N_MAX; ++j) {
                if (nodes[j].active && edges[i][j] >= 0) ++edge_cnt;
            }
        }
        st.num_nodes = active_cnt;
        st.num_edges = edge_cnt;
        st.total_params = static_cast<size_t>(active_cnt * (D_IN + D_OUT * (D_IN + 1)));
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.num_prunes = num_prunes;
        return st;
    }
};

// ============================================================================
// Baseline 2: BASE_FIXED_BILINEAR (Rank-24 Bilinear + 2nd-mode & h2 heads, Adam)
// ============================================================================
class FixedBilinearAgent final : public IAgent {
public:
    static constexpr int RANK = 24;
    Rng rng;
    SlowBilinearManifold<RANK> net;
    SlowBilinearManifold<RANK> alt_head; // second mode head for bimodal c==0

    // Linear 2-step horizon head on (x, c)
    std::array<std::array<float, D_OBS + D_CTX + 1>, D_OUT> W_h2{};
    std::array<float, D_OBS> prev2_x{}, prev1_x{};
    std::array<float, D_CTX> prev2_c{}, prev1_c{};
    bool prev2_valid = false, prev1_valid = false;

    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit FixedBilinearAgent(uint64_t seed) : rng(seed) {
        net.init(rng);
        alt_head.init(rng);
    }

    std::string name() const override { return "BASE_FIXED_BILINEAR"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<FixedBilinearAgent>(*this); }

    std::array<float, D_OUT> eval_h2(const std::array<float, D_OBS>& x,
                                     const std::array<float, D_CTX>& c) const {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = W_h2[o][D_OBS + D_CTX];
            for (int i = 0; i < D_OBS; ++i) acc += W_h2[o][i] * x[i];
            for (int i = 0; i < D_CTX; ++i) acc += W_h2[o][D_OBS + i] * c[i];
            y[o] = acc;
        }
        return y;
    }

    AgentPrediction predict(const AgentInput& obs_only) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        pred.y_pred_1 = net.predict(obs_only.x_obs, obs_only.c_obs, &ops);
        pred.y_pred_2 = alt_head.predict(obs_only.x_obs, obs_only.c_obs, &ops);
        pred.y_horizon2 = eval_h2(obs_only.x_obs, obs_only.c_obs);
        bool c_present = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        pred.p_mode1 = c_present ? 0.90f : 0.50f;
        pred.uncertainty = c_present ? 0.25f : 0.65f;
        pred.priority = pred.uncertainty;
        total_ops += ops;
        ++ops_ticks;
        return pred;
    }

    void observe_and_learn(const AgentInput& input) override {
        if (!input.has_input) return;
        double ops = 0.0;
        if (input.has_consequence) {
            auto y1 = net.predict(input.x_obs, input.c_obs, &ops);
            auto y2 = alt_head.predict(input.x_obs, input.c_obs, &ops);
            bool c_present = (norm2<D_CTX>(input.c_obs) > 0.1f);
            if (!c_present && mse<D_OUT>(y2, input.y_obs) < mse<D_OUT>(y1, input.y_obs)) {
                alt_head.update(input.x_obs, input.c_obs, input.y_obs, 0.012f, 1e-4f, &ops);
            } else {
                net.update(input.x_obs, input.c_obs, input.y_obs, 0.012f, 1e-4f, &ops);
                if (c_present) {
                    // Keep alt_head initialized near main predictions when context present
                    alt_head.update(input.x_obs, input.c_obs, input.y_obs, 0.004f, 1e-4f, &ops);
                }
            }
            if (prev2_valid) {
                auto yh = eval_h2(prev2_x, prev2_c);
                for (int o = 0; o < D_OUT; ++o) {
                    float e = input.y_obs[o] - yh[o];
                    W_h2[o][D_OBS + D_CTX] += 0.05f * e;
                    for (int i = 0; i < D_OBS; ++i) W_h2[o][i] += 0.05f * e * prev2_x[i];
                    for (int i = 0; i < D_CTX; ++i) W_h2[o][D_OBS + i] += 0.05f * e * prev2_c[i];
                }
            }
        }
        prev2_x = prev1_x; prev2_c = prev1_c; prev2_valid = prev1_valid;
        prev1_x = input.x_obs; prev1_c = input.c_obs; prev1_valid = true;
        total_ops += ops;
        ++ops_ticks;
    }

    void quiet_step() override {}

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = 1;
        st.total_params = 2 * SlowBilinearManifold<RANK>::param_count() + D_OUT * (D_OBS + D_CTX + 1);
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = static_cast<float>(RANK);
        return st;
    }
};

// ============================================================================
// Baseline 3: BASE_GRU_ONLINE (Unhandicapped GRU H=48, Truncated BPTT W=8, Adam)
// ============================================================================
class GRUOnlineAgent final : public IAgent {
public:
    static constexpr int H = 48;
    static constexpr int D_IN = D_OBS + D_CTX + 1;
    static constexpr int W_BPTT = 8;

    struct Gate {
        std::array<std::array<float, D_IN>, H> W{};
        std::array<std::array<float, H>, H> U{};
        std::array<float, H> b{};
        // Adam moments
        std::array<std::array<float, D_IN>, H> mW{}, vW{};
        std::array<std::array<float, H>, H> mU{}, vU{};
        std::array<float, H> mb{}, vb{};
    };

    struct HeadOut {
        std::array<std::array<float, H>, D_OUT> W{};
        std::array<float, D_OUT> b{};
        std::array<std::array<float, H>, D_OUT> mW{}, vW{};
        std::array<float, D_OUT> mb{}, vb{};
    };

    struct HeadScalar {
        std::array<float, H> W{};
        float b = 0.0f;
        std::array<float, H> mW{}, vW{};
        float mb = 0.0f, vb = 0.0f;
    };

    struct StepCache {
        std::array<float, D_IN> in{};
        std::array<float, H> h_prev{};
        std::array<float, H> z{}, r{}, n{}, h{};
        std::array<float, H> rh{};
        std::array<float, H> un_rh{};
        bool valid = false;
    };

    Rng rng;
    Gate gz, gr, gn;
    HeadOut hy1, hy2, hh2;
    HeadScalar hp, hunc, hprio;
    std::array<float, H> h_curr{};
    std::array<StepCache, W_BPTT> ring{};
    int ring_pos = 0;
    uint64_t adam_t = 0;

    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    static void init_gate(Gate& g, Rng& r, float b_init = 0.0f) {
        float sx = 1.0f / std::sqrt(static_cast<float>(D_IN));
        float sh = 1.0f / std::sqrt(static_cast<float>(H));
        for (int i = 0; i < H; ++i) {
            g.b[i] = b_init;
            for (int j = 0; j < D_IN; ++j) g.W[i][j] = r.normal(0.0f, sx);
            for (int j = 0; j < H; ++j) g.U[i][j] = r.normal(0.0f, sh);
        }
    }

    static void init_head(HeadOut& hd, Rng& r) {
        float s = 1.0f / std::sqrt(static_cast<float>(H));
        for (int o = 0; o < D_OUT; ++o) {
            hd.b[o] = 0.0f;
            for (int j = 0; j < H; ++j) hd.W[o][j] = r.normal(0.0f, s);
        }
    }

    explicit GRUOnlineAgent(uint64_t seed) : rng(seed) {
        init_gate(gz, rng, -0.5f);
        init_gate(gr, rng, 0.0f);
        init_gate(gn, rng, 0.0f);
        init_head(hy1, rng);
        init_head(hy2, rng);
        init_head(hh2, rng);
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
                                  const std::array<float, D_IN>& in,
                                  const std::array<float, H>& h_prev,
                                  double* ops) {
        StepCache sc{};
        sc.valid = true;
        sc.in = in;
        sc.h_prev = h_prev;
        for (int i = 0; i < H; ++i) {
            float az = gz.b[i], ar = gr.b[i];
            for (int j = 0; j < D_IN; ++j) {
                az += gz.W[i][j] * in[j];
                ar += gr.W[i][j] * in[j];
            }
            for (int j = 0; j < H; ++j) {
                az += gz.U[i][j] * h_prev[j];
                ar += gr.U[i][j] * h_prev[j];
            }
            sc.z[i] = sigmoidf(az);
            sc.r[i] = sigmoidf(ar);
            sc.rh[i] = sc.r[i] * h_prev[i];
        }
        for (int i = 0; i < H; ++i) {
            float an = gn.b[i];
            for (int j = 0; j < D_IN; ++j) an += gn.W[i][j] * in[j];
            float u = 0.0f;
            for (int j = 0; j < H; ++j) u += gn.U[i][j] * sc.rh[j];
            sc.un_rh[i] = u;
            sc.n[i] = std::tanh(an + u);
            sc.h[i] = (1.0f - sc.z[i]) * h_prev[i] + sc.z[i] * sc.n[i];
        }
        if (ops) *ops += static_cast<double>(3 * H * (D_IN + H));
        return sc;
    }

    static std::array<float, D_OUT> eval_out(const HeadOut& hd, const std::array<float, H>& h) {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = hd.b[o];
            for (int i = 0; i < H; ++i) acc += hd.W[o][i] * h[i];
            y[o] = acc;
        }
        return y;
    }

    static float eval_scalar(const HeadScalar& hs, const std::array<float, H>& h) {
        float acc = hs.b;
        for (int i = 0; i < H; ++i) acc += hs.W[i] * h[i];
        return acc;
    }

    AgentPrediction predict(const AgentInput& obs_only) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        auto in = make_in(obs_only);
        auto sc = forward_step(gz, gr, gn, in, h_curr, &ops);
        pred.y_pred_1 = eval_out(hy1, sc.h);
        pred.y_pred_2 = eval_out(hy2, sc.h);
        pred.y_horizon2 = eval_out(hh2, sc.h);
        pred.p_mode1 = clampf(sigmoidf(eval_scalar(hp, sc.h)), 0.02f, 0.99f);
        pred.uncertainty = clampf(sigmoidf(eval_scalar(hunc, sc.h)), 0.01f, 1.0f);
        pred.priority = clampf(sigmoidf(eval_scalar(hprio, sc.h)), 0.01f, 1.0f);
        ops += static_cast<double>(3 * D_OUT * H + 3 * H);
        total_ops += ops;
        ++ops_ticks;
        return pred;
    }

    static inline void adam_step(float& p, float& m, float& v, float g,
                                 float lr, float b1c, float b2c, float wd) {
        g += wd * p;
        m = 0.9f * m + 0.1f * g;
        v = 0.999f * v + 0.001f * g * g;
        p -= lr * (m / b1c) / (std::sqrt(v / b2c) + 1e-8f);
    }

    void update_head(HeadOut& hd, const std::array<float, H>& h,
                     const std::array<float, D_OUT>& err,
                     std::array<float, H>& dh, float lr, float b1c, float b2c) {
        for (int o = 0; o < D_OUT; ++o) {
            adam_step(hd.b[o], hd.mb[o], hd.vb[o], err[o], lr, b1c, b2c, 0.0f);
            for (int i = 0; i < H; ++i) {
                dh[i] += hd.W[o][i] * err[o];
                adam_step(hd.W[o][i], hd.mW[o][i], hd.vW[o][i], err[o] * h[i], lr, b1c, b2c, 1e-4f);
            }
        }
    }

    void update_scalar(HeadScalar& hs, const std::array<float, H>& h,
                       float target, float lr, float b1c, float b2c) {
        float p = sigmoidf(eval_scalar(hs, h));
        float g = (p - target);
        adam_step(hs.b, hs.mb, hs.vb, g, lr, b1c, b2c, 0.0f);
        for (int i = 0; i < H; ++i) {
            adam_step(hs.W[i], hs.mW[i], hs.vW[i], g * h[i], lr, b1c, b2c, 1e-4f);
        }
    }

    void observe_and_learn(const AgentInput& input) override {
        double ops = 0.0;
        auto in = make_in(input);
        StepCache sc = forward_step(gz, gr, gn, in, h_curr, &ops);
        h_curr = sc.h;
        ring[ring_pos] = sc;
        int cur_idx = ring_pos;
        ring_pos = (ring_pos + 1) % W_BPTT;

        if (!input.has_input || !input.has_consequence) {
            total_ops += ops;
            ++ops_ticks;
            return;
        }

        ++adam_t;
        float b1c = 1.0f - std::pow(0.9f, static_cast<float>(adam_t));
        float b2c = 1.0f - std::pow(0.999f, static_cast<float>(adam_t));
        float lr = 0.005f;

        auto y1 = eval_out(hy1, sc.h);
        auto y2 = eval_out(hy2, sc.h);
        bool c_present = (norm2<D_CTX>(input.c_obs) > 0.1f);

        std::array<float, H> dh_cur{};
        if (!c_present && mse<D_OUT>(y2, input.y_obs) < mse<D_OUT>(y1, input.y_obs)) {
            std::array<float, D_OUT> err2{};
            for (int o = 0; o < D_OUT; ++o) err2[o] = y2[o] - input.y_obs[o];
            update_head(hy2, sc.h, err2, dh_cur, lr, b1c, b2c);
        } else {
            std::array<float, D_OUT> err1{};
            for (int o = 0; o < D_OUT; ++o) err1[o] = y1[o] - input.y_obs[o];
            update_head(hy1, sc.h, err1, dh_cur, lr, b1c, b2c);
            if (c_present) {
                std::array<float, D_OUT> err2{};
                for (int o = 0; o < D_OUT; ++o) err2[o] = 0.35f * (y2[o] - input.y_obs[o]);
                std::array<float, H> dummy{};
                update_head(hy2, sc.h, err2, dummy, lr, b1c, b2c);
            }
        }

        // Scalar heads calibration
        float e_norm = clampf(std::sqrt(mse<D_OUT>(y1, input.y_obs)), 0.0f, 1.0f);
        float target_p = c_present ? clampf(1.0f - e_norm, 0.05f, 0.98f) : 0.5f;
        float target_prio = clampf(0.25f * input.consequence_mag + 0.3f * e_norm, 0.05f, 1.0f);
        update_scalar(hp, sc.h, target_p, lr, b1c, b2c);
        update_scalar(hunc, sc.h, e_norm, lr, b1c, b2c);
        update_scalar(hprio, sc.h, target_prio, lr, b1c, b2c);

        // Also train hh2 at t-2 slot if valid!
        int t2_idx = (cur_idx - 2 + W_BPTT) % W_BPTT;
        std::array<float, H> dh_t2{};
        if (ring[t2_idx].valid) {
            auto yh = eval_out(hh2, ring[t2_idx].h);
            std::array<float, D_OUT> errh{};
            for (int o = 0; o < D_OUT; ++o) errh[o] = 0.35f * (yh[o] - input.y_obs[o]);
            update_head(hh2, ring[t2_idx].h, errh, dh_t2, lr, b1c, b2c);
        }

        // Truncated BPTT over W_BPTT = 8 steps
        std::array<std::array<float, D_IN>, H> dWz{}, dWr{}, dWn{};
        std::array<std::array<float, H>, H> dUz{}, dUr{}, dUn{};
        std::array<float, H> dbz{}, dbr{}, dbn{};

        std::array<float, H> dh = dh_cur;
        for (int step = 0; step < W_BPTT; ++step) {
            int idx = (cur_idx - step + W_BPTT) % W_BPTT;
            const StepCache& cstep = ring[idx];
            if (!cstep.valid) break;
            if (step == 2) {
                for (int i = 0; i < H; ++i) dh[i] += dh_t2[i];
            }

            std::array<float, H> dan{}, daz{}, dar{}, drh{}, dh_prev{};
            for (int i = 0; i < H; ++i) {
                dh_prev[i] = (1.0f - cstep.z[i]) * dh[i];
                float dn = cstep.z[i] * dh[i];
                dan[i] = dn * (1.0f - cstep.n[i] * cstep.n[i]);
                daz[i] = (cstep.n[i] - cstep.h_prev[i]) * dh[i] * cstep.z[i] * (1.0f - cstep.z[i]);
            }
            for (int j = 0; j < H; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < H; ++i) acc += gn.U[i][j] * dan[i];
                drh[j] = acc;
                dh_prev[j] += acc * cstep.r[j];
                dar[j] = acc * cstep.h_prev[j] * cstep.r[j] * (1.0f - cstep.r[j]);
            }
            for (int j = 0; j < H; ++j) {
                float acc_z = 0.0f, acc_r = 0.0f;
                for (int i = 0; i < H; ++i) {
                    acc_z += gz.U[i][j] * daz[i];
                    acc_r += gr.U[i][j] * dar[i];
                }
                dh_prev[j] += acc_z + acc_r;
            }

            for (int i = 0; i < H; ++i) {
                dbz[i] += daz[i];
                dbr[i] += dar[i];
                dbn[i] += dan[i];
                for (int j = 0; j < D_IN; ++j) {
                    dWz[i][j] += daz[i] * cstep.in[j];
                    dWr[i][j] += dar[i] * cstep.in[j];
                    dWn[i][j] += dan[i] * cstep.in[j];
                }
                for (int j = 0; j < H; ++j) {
                    dUz[i][j] += daz[i] * cstep.h_prev[j];
                    dUr[i][j] += dar[i] * cstep.h_prev[j];
                    dUn[i][j] += dan[i] * cstep.rh[j];
                }
            }
            dh = dh_prev;
            ops += static_cast<double>(W_BPTT > 0 ? 6 * H * (D_IN + H) : 0);
        }

        // Global gradient norm clip (5.0)
        float gn2 = 0.0f;
        for (int i = 0; i < H; ++i) {
            gn2 += dbz[i] * dbz[i] + dbr[i] * dbr[i] + dbn[i] * dbn[i];
            for (int j = 0; j < D_IN; ++j) {
                gn2 += dWz[i][j] * dWz[i][j] + dWr[i][j] * dWr[i][j] + dWn[i][j] * dWn[i][j];
            }
            for (int j = 0; j < H; ++j) {
                gn2 += dUz[i][j] * dUz[i][j] + dUr[i][j] * dUr[i][j] + dUn[i][j] * dUn[i][j];
            }
        }
        float sc_g = 1.0f;
        float gnorm = std::sqrt(gn2);
        if (gnorm > 5.0f) sc_g = 5.0f / gnorm;

        auto apply_gate = [&](Gate& g,
                              const std::array<std::array<float, D_IN>, H>& dW,
                              const std::array<std::array<float, H>, H>& dU,
                              const std::array<float, H>& db) {
            for (int i = 0; i < H; ++i) {
                adam_step(g.b[i], g.mb[i], g.vb[i], sc_g * db[i], lr, b1c, b2c, 0.0f);
                for (int j = 0; j < D_IN; ++j) {
                    adam_step(g.W[i][j], g.mW[i][j], g.vW[i][j], sc_g * dW[i][j], lr, b1c, b2c, 1e-4f);
                }
                for (int j = 0; j < H; ++j) {
                    adam_step(g.U[i][j], g.mU[i][j], g.vU[i][j], sc_g * dU[i][j], lr, b1c, b2c, 1e-4f);
                }
            }
        };
        apply_gate(gz, dWz, dUz, dbz);
        apply_gate(gr, dWr, dUr, dbr);
        apply_gate(gn, dWn, dUn, dbn);

        total_ops += ops;
        ++ops_ticks;
    }

    void quiet_step() override {
        // Standard GRU has no endogenous consolidation; just advances one quiet tick
        AgentInput qi{};
        qi.has_input = false;
        observe_and_learn(qi);
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = 1;
        size_t gate_p = static_cast<size_t>(H * D_IN + H * H + H);
        st.total_params = 3 * gate_p + 3 * static_cast<size_t>(D_OUT * (H + 1)) + 3 * static_cast<size_t>(H + 1);
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = static_cast<float>(H);
        return st;
    }
};

// ============================================================================
// Evaluation Harness (4-Phase MorphoWorld Discovery Curriculum)
// ============================================================================
struct PhaseMetrics {
    // Phase A
    float s1_seen_cos = 0.0f;
    float s1_ambig_cos = 0.0f;
    float s1_p_cal_err = 0.0f;
    int s1_plateau_nodes_before = 0;
    int s1_plateau_nodes_after = 0;

    // Phase B
    float comp_seen_cos = 0.0f;
    float comp_ho_cos = 0.0f;

    // Phase C
    float traj_h2_cos = 0.0f;
    float traj_mid_cos = 0.0f;
    float traj_out_cos = 0.0f;
    float contradict_prio_delta = 0.0f;
    float rare_cos = 0.0f;
    float rare_prio = 0.0f;
    float rare_p_mode1 = 0.0f;
    float familiar_prio = 0.0f;
    float rev_flipped_cos = 0.0f;
    float rev_unflipped_cos = 0.0f;
    int noise_node_bloat = 0;
    float post_noise_s1_cos = 0.0f;
    float post_noise_rare_cos = 0.0f;

    // Resource stats at end of Phase C
    AgentStats end_stats{};
};

struct QuietArmMetrics {
    std::string arm_name;
    float comp_ho_cos_before = 0.0f;
    float comp_ho_cos_after = 0.0f;
    float comp_ho_gain = 0.0f;
    float post_quiet_20_mean_cos = 0.0f;
    float post_quiet_20_final5_cos = 0.0f;
    int post_quiet_trials_to_75 = 21;
    int nodes_before = 0;
    int nodes_after = 0;
    int merges_delta = 0;
};

struct SeedResult {
    uint64_t seed = 0;
    std::string agent_name;
    PhaseMetrics pm{};
    std::vector<QuietArmMetrics> quiet_arms;
};

// Leak-free prediction wrapper (ALWAYS zeroes out y_obs, has_consequence, consequence_mag!)
inline AgentPrediction predict_leak_free(IAgent& agent, const WorldStep& st) {
    AgentInput obs = st.input;
    obs.has_consequence = false;
    obs.y_obs.fill(0.0f);
    obs.consequence_mag = 0.0f;
    return agent.predict(obs);
}

inline float eval_s1_seen(IAgent& agent, MorphoWorld world_copy) {
    float sum = 0.0f;
    int cnt = 0;
    for (int e = 0; e < 8; ++e) {
        for (int c = 0; c < 4; ++c) {
            auto st = world_copy.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true);
            auto p = predict_leak_free(agent, st);
            sum += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
            ++cnt;
        }
    }
    return sum / static_cast<float>(cnt);
}

inline void eval_s1_ambig(IAgent& agent, MorphoWorld world_copy, float& out_cos, float& out_p_err) {
    float sum_c = 0.0f, sum_pe = 0.0f;
    int cnt = 0;
    for (int rep = 0; rep < 2; ++rep) {
        for (int e = 0; e < 8; ++e) {
            auto st = world_copy.step_ambiguous(e, false);
            auto p = predict_leak_free(agent, st);
            sum_c += bimodal_best_cos(p, st.truth);
            sum_pe += std::abs(p.p_mode1 - st.truth.true_p_mode1);
            ++cnt;
        }
    }
    out_cos = sum_c / static_cast<float>(cnt);
    out_p_err = sum_pe / static_cast<float>(cnt);
}

inline float eval_comp_heldout(IAgent& agent, MorphoWorld world_copy) {
    float sum = 0.0f;
    int cnt = 0;
    // Novel entities 8..11 across contexts 0..5, plus held-out (6..7, 4..5)
    for (int e = 8; e < 12; ++e) {
        for (int c = 0; c < 6; ++c) {
            auto st = world_copy.step_conditional(e, c, TrialKind::COMP_HELDOUT, true);
            auto p = predict_leak_free(agent, st);
            sum += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
            ++cnt;
        }
    }
    for (int e = 6; e <= 7; ++e) {
        for (int c = 4; c <= 5; ++c) {
            auto st = world_copy.step_conditional(e, c, TrialKind::COMP_HELDOUT, true);
            auto p = predict_leak_free(agent, st);
            sum += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
            ++cnt;
        }
    }
    return sum / static_cast<float>(cnt);
}

inline float eval_comp_seen(IAgent& agent, MorphoWorld world_copy) {
    float sum = 0.0f;
    int cnt = 0;
    for (int e = 0; e < 8; ++e) {
        for (int c = 0; c < 6; ++c) {
            if (e >= 6 && c >= 4) continue;
            auto st = world_copy.step_conditional(e, c, TrialKind::COMP_TRAIN, true);
            auto p = predict_leak_free(agent, st);
            sum += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
            ++cnt;
        }
    }
    return sum / static_cast<float>(cnt);
}

SeedResult run_seed_for_agent(uint64_t seed, std::unique_ptr<IAgent> agent_ptr, bool run_phase_d) {
    SeedResult res;
    res.seed = seed;
    res.agent_name = agent_ptr->name();
    IAgent& agent = *agent_ptr;

    MorphoWorld world(seed);
    Rng sched_rng(seed + 10000ULL);

    // ------------------------------------------------------------------------
    // Phase A: Stage 1 (Conditional + Bimodal Absent-Ctx + Familiar Plateau)
    // ------------------------------------------------------------------------
    for (int step = 0; step < 600; ++step) {
        WorldStep st;
        if (step % 5 == 4) {
            int e = sched_rng.randint(0, 8);
            st = world.step_ambiguous(e, true);
        } else {
            int e = sched_rng.randint(0, 8);
            int c = sched_rng.randint(0, 4);
            st = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
        }
        (void)predict_leak_free(agent, st);
        agent.observe_and_learn(st.input);
    }

    res.pm.s1_seen_cos = eval_s1_seen(agent, world);
    eval_s1_ambig(agent, world, res.pm.s1_ambig_cos, res.pm.s1_p_cal_err);
    res.pm.s1_plateau_nodes_before = agent.stats().num_nodes;

    // 120 Familiar Redundant steps (entities 0..3, contexts 0..1)
    float fam_prio_sum = 0.0f;
    for (int step = 0; step < 120; ++step) {
        int e = sched_rng.randint(0, 4);
        int c = sched_rng.randint(0, 2);
        auto st = world.step_conditional(e, c, TrialKind::FAMILIAR_REDUNDANT, false);
        auto p = predict_leak_free(agent, st);
        fam_prio_sum += p.priority;
        agent.observe_and_learn(st.input);
    }
    res.pm.s1_plateau_nodes_after = agent.stats().num_nodes;
    res.pm.familiar_prio = fam_prio_sum / 120.0f;

    // ------------------------------------------------------------------------
    // Phase B: Stage 2 (Compositional Training & Held-out Generalization)
    // ------------------------------------------------------------------------
    for (int step = 0; step < 360; ++step) {
        int e = sched_rng.randint(0, 8);
        int c = sched_rng.randint(0, 6);
        if (e >= 6 && c >= 4) c = sched_rng.randint(0, 4); // hold out (6..7, 4..5)
        auto st = world.step_conditional(e, c, TrialKind::COMP_TRAIN, false);
        (void)predict_leak_free(agent, st);
        agent.observe_and_learn(st.input);
    }
    res.pm.comp_seen_cos = eval_comp_seen(agent, world);
    res.pm.comp_ho_cos = eval_comp_heldout(agent, world);

    // ------------------------------------------------------------------------
    // Phase C: Stage 3 (Trajectories + Contradiction + Rare Exception + Reversal + 200 Noise)
    // ------------------------------------------------------------------------
    world.reversal_active = true; // Flip context 1!

    float h2_sum = 0.0f, mid_sum = 0.0f, out_sum = 0.0f;
    int h2_cnt = 0, mid_cnt = 0, out_cnt = 0;
    float norm_prio_sum = 0.0f, contr_prio_sum = 0.0f;
    int norm_prio_cnt = 0, contr_prio_cnt = 0;

    for (int block = 0; block < 100; ++block) {
        // Interleave a 3-step trajectory episode
        int branch = sched_rng.randint(0, 2);
        bool contradict = (block >= 20 && block % 7 == 0);
        auto eps = world.generate_trajectory_episode(branch, contradict, false);
        for (int t = 0; t < 3; ++t) {
            auto p = predict_leak_free(agent, eps[t]);
            if (block >= 50) {
                if (t == 0 && !contradict) {
                    h2_sum += cosine_sim<D_OUT>(p.y_horizon2, eps[t].truth.y_true_h2);
                    ++h2_cnt;
                } else if (t == 1 && !contradict) {
                    mid_sum += cosine_sim<D_OUT>(p.y_pred_1, eps[t].truth.y_true_1);
                    ++mid_cnt;
                } else if (t == 2) {
                    if (!contradict) {
                        out_sum += cosine_sim<D_OUT>(p.y_pred_1, eps[t].truth.y_true_1);
                        ++out_cnt;
                        norm_prio_sum += p.priority;
                        ++norm_prio_cnt;
                    } else {
                        contr_prio_sum += p.priority;
                        ++contr_prio_cnt;
                    }
                }
            }
            agent.observe_and_learn(eps[t].input);
        }

        // Rare exception (~3% of total Phase C steps)
        if (block % 6 == 3) {
            auto st_rare = world.step_rare_exception(false);
            (void)predict_leak_free(agent, st_rare);
            agent.observe_and_learn(st_rare.input);
        }

        // Reversal training trials (flipped c=1 and unflipped c=0,2,3)
        for (int r = 0; r < 2; ++r) {
            int e = sched_rng.randint(0, 8);
            int c = (r == 0) ? 1 : sched_rng.randint(0, 4);
            auto st_rev = world.step_conditional(e, c,
                (c == 1) ? TrialKind::REVERSAL_ACTIVE : TrialKind::REVERSAL_UNFLIPPED, false);
            (void)predict_leak_free(agent, st_rev);
            agent.observe_and_learn(st_rev.input);
        }
    }

    res.pm.traj_h2_cos = (h2_cnt > 0) ? (h2_sum / static_cast<float>(h2_cnt)) : 0.0f;
    res.pm.traj_mid_cos = (mid_cnt > 0) ? (mid_sum / static_cast<float>(mid_cnt)) : 0.0f;
    res.pm.traj_out_cos = (out_cnt > 0) ? (out_sum / static_cast<float>(out_cnt)) : 0.0f;
    float m_norm_p = (norm_prio_cnt > 0) ? (norm_prio_sum / static_cast<float>(norm_prio_cnt)) : 0.0f;
    float m_cont_p = (contr_prio_cnt > 0) ? (contr_prio_sum / static_cast<float>(contr_prio_cnt)) : 0.0f;
    res.pm.contradict_prio_delta = m_cont_p - m_norm_p;

    // Evaluate rare exception (held-out probe)
    {
        float rc_sum = 0.0f, rp_sum = 0.0f, rpm_sum = 0.0f;
        for (int k = 0; k < 10; ++k) {
            auto st_r = world.step_rare_exception(true);
            auto p = predict_leak_free(agent, st_r);
            rc_sum += cosine_sim<D_OUT>(p.y_pred_1, st_r.truth.y_true_1);
            rp_sum += p.priority;
            rpm_sum += p.p_mode1;
        }
        res.pm.rare_cos = rc_sum / 10.0f;
        res.pm.rare_prio = rp_sum / 10.0f;
        res.pm.rare_p_mode1 = rpm_sum / 10.0f;
    }

    // Evaluate reversal flipped (c=1) vs unflipped (c=0,2,3)
    {
        float fl_sum = 0.0f, uf_sum = 0.0f;
        int fl_cnt = 0, uf_cnt = 0;
        for (int e = 0; e < 8; ++e) {
            for (int c = 0; c < 4; ++c) {
                auto st = world.step_conditional(e, c, TrialKind::REVERSAL_ACTIVE, true);
                auto p = predict_leak_free(agent, st);
                float cs = cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
                if (c == 1) { fl_sum += cs; ++fl_cnt; }
                else { uf_sum += cs; ++uf_cnt; }
            }
        }
        res.pm.rev_flipped_cos = fl_sum / static_cast<float>(fl_cnt);
        res.pm.rev_unflipped_cos = uf_sum / static_cast<float>(uf_cnt);
    }

    // 200 Irreducible Noise Distractors
    int nodes_before_noise = agent.stats().num_nodes;
    for (int k = 0; k < 200; ++k) {
        auto st_n = world.step_noise_distractor();
        (void)predict_leak_free(agent, st_n);
        agent.observe_and_learn(st_n.input);
    }
    int nodes_after_noise = agent.stats().num_nodes;
    res.pm.noise_node_bloat = nodes_after_noise - nodes_before_noise;

    // Post-noise retention check
    {
        float uf_sum = 0.0f;
        int uf_cnt = 0;
        for (int e = 0; e < 8; ++e) {
            for (int c = 0; c < 4; ++c) {
                if (c == 1) continue;
                auto st = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true);
                auto p = predict_leak_free(agent, st);
                uf_sum += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
                ++uf_cnt;
            }
        }
        res.pm.post_noise_s1_cos = uf_sum / static_cast<float>(uf_cnt);

        float rc_sum = 0.0f;
        for (int k = 0; k < 10; ++k) {
            auto st_r = world.step_rare_exception(true);
            auto p = predict_leak_free(agent, st_r);
            rc_sum += cosine_sim<D_OUT>(p.y_pred_1, st_r.truth.y_true_1);
        }
        res.pm.post_noise_rare_cos = rc_sum / 10.0f;
    }

    res.pm.end_stats = agent.stats();

    // ------------------------------------------------------------------------
    // Phase D: 5-Arm Endogenous Quiet Yield Factorial (from exact MGPG ckpt)
    // ------------------------------------------------------------------------
    if (run_phase_d) {
        static const char* arm_names[5] = {
            "SILENT_ACTIVE",
            "PAUSED_CTRL",
            "FROZEN_PLAST_STRUCT",
            "SHUFFLED_NOISE_QUIET",
            "CONVENTIONAL_REPLAY"
        };

        // Pre-generate exact same 20 post-quiet novel acquisition trials across all 5 arms
        std::vector<WorldStep> post_trials;
        for (int t = 0; t < 20; ++t) {
            int e = 8 + (t % 4);
            int c = 2 + ((t / 4) % 4); // contexts 2..5
            post_trials.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, false));
        }

        for (int arm = 0; arm < 5; ++arm) {
            auto cloned = agent.clone();
            auto* mgpg_ptr = dynamic_cast<MGPGAgent*>(cloned.get());
            if (mgpg_ptr) {
                mgpg_ptr->cfg.quiet_mode = arm;
                mgpg_ptr->rng.reseed(seed + 90000ULL);
            }

            QuietArmMetrics qm;
            qm.arm_name = arm_names[arm];
            qm.comp_ho_cos_before = eval_comp_heldout(*cloned, world);
            auto st_b = cloned->stats();
            qm.nodes_before = st_b.num_nodes;
            int merges_before = st_b.num_merges;

            for (int q = 0; q < 250; ++q) {
                cloned->quiet_step();
            }

            qm.comp_ho_cos_after = eval_comp_heldout(*cloned, world);
            qm.comp_ho_gain = qm.comp_ho_cos_after - qm.comp_ho_cos_before;
            auto st_a = cloned->stats();
            qm.nodes_after = st_a.num_nodes;
            qm.merges_delta = st_a.num_merges - merges_before;

            // Post-quiet acquisition speed on 20 new trials (test before learn on each trial)
            float sum20 = 0.0f, sum_last5 = 0.0f;
            int t_to_75 = 21;
            for (int t = 0; t < 20; ++t) {
                auto p = predict_leak_free(*cloned, post_trials[t]);
                float cs = cosine_sim<D_OUT>(p.y_pred_1, post_trials[t].truth.y_true_1);
                sum20 += cs;
                if (t >= 15) sum_last5 += cs;
                if (t_to_75 == 21 && cs >= 0.75f) t_to_75 = t + 1;
                cloned->observe_and_learn(post_trials[t].input);
            }
            qm.post_quiet_20_mean_cos = sum20 / 20.0f;
            qm.post_quiet_20_final5_cos = sum_last5 / 5.0f;
            qm.post_quiet_trials_to_75 = t_to_75;

            res.quiet_arms.push_back(qm);
        }
    }

    return res;
}

// ============================================================================
// Aggregation & Reporting
// ============================================================================
struct AggregatedAgent {
    std::string name;
    int n_seeds = 0;
    float s1_seen_cos = 0, s1_ambig_cos = 0, s1_p_cal_err = 0;
    float plateau_delta = 0;
    float comp_seen_cos = 0, comp_ho_cos = 0;
    float traj_h2_cos = 0, traj_mid_cos = 0, traj_out_cos = 0, contradict_prio_delta = 0;
    float rare_cos = 0, rare_prio = 0, rare_p_mode1 = 0, familiar_prio = 0;
    float rev_flipped_cos = 0, rev_unflipped_cos = 0;
    float noise_node_bloat = 0, post_noise_s1_cos = 0, post_noise_rare_cos = 0;
    float end_nodes = 0, end_edges = 0, end_dim = 0, end_params = 0, end_bytes = 0, end_ops = 0;
    float end_splits = 0, end_merges = 0, end_prunes = 0;
};

int main() {
    auto t0 = std::chrono::steady_clock::now();

    const std::vector<uint64_t> seeds = {230201ULL, 230202ULL, 230203ULL, 230204ULL};
    const int n_models = 6;

    std::vector<std::vector<SeedResult>> all_results(n_models);

    for (uint64_t seed : seeds) {
        all_results[0].push_back(run_seed_for_agent(seed, std::make_unique<MGPGAgent>(seed, MGPGConfig{true, true, 0}), true));
        all_results[1].push_back(run_seed_for_agent(seed, std::make_unique<MGPGAgent>(seed, MGPGConfig{false, true, 0}), false));
        all_results[2].push_back(run_seed_for_agent(seed, std::make_unique<MGPGAgent>(seed, MGPGConfig{true, false, 0}), false));
        all_results[3].push_back(run_seed_for_agent(seed, std::make_unique<VanillaGNGPredAgent>(seed), false));
        all_results[4].push_back(run_seed_for_agent(seed, std::make_unique<FixedBilinearAgent>(seed), false));
        all_results[5].push_back(run_seed_for_agent(seed, std::make_unique<GRUOnlineAgent>(seed), false));
    }

    std::vector<AggregatedAgent> aggs;
    for (int m = 0; m < n_models; ++m) {
        AggregatedAgent ag;
        ag.name = all_results[m][0].agent_name;
        ag.n_seeds = static_cast<int>(seeds.size());
        float inv = 1.0f / static_cast<float>(ag.n_seeds);
        for (const auto& sr : all_results[m]) {
            ag.s1_seen_cos += sr.pm.s1_seen_cos * inv;
            ag.s1_ambig_cos += sr.pm.s1_ambig_cos * inv;
            ag.s1_p_cal_err += sr.pm.s1_p_cal_err * inv;
            ag.plateau_delta += static_cast<float>(sr.pm.s1_plateau_nodes_after - sr.pm.s1_plateau_nodes_before) * inv;
            ag.comp_seen_cos += sr.pm.comp_seen_cos * inv;
            ag.comp_ho_cos += sr.pm.comp_ho_cos * inv;
            ag.traj_h2_cos += sr.pm.traj_h2_cos * inv;
            ag.traj_mid_cos += sr.pm.traj_mid_cos * inv;
            ag.traj_out_cos += sr.pm.traj_out_cos * inv;
            ag.contradict_prio_delta += sr.pm.contradict_prio_delta * inv;
            ag.rare_cos += sr.pm.rare_cos * inv;
            ag.rare_prio += sr.pm.rare_prio * inv;
            ag.rare_p_mode1 += sr.pm.rare_p_mode1 * inv;
            ag.familiar_prio += sr.pm.familiar_prio * inv;
            ag.rev_flipped_cos += sr.pm.rev_flipped_cos * inv;
            ag.rev_unflipped_cos += sr.pm.rev_unflipped_cos * inv;
            ag.noise_node_bloat += static_cast<float>(sr.pm.noise_node_bloat) * inv;
            ag.post_noise_s1_cos += sr.pm.post_noise_s1_cos * inv;
            ag.post_noise_rare_cos += sr.pm.post_noise_rare_cos * inv;
            ag.end_nodes += static_cast<float>(sr.pm.end_stats.num_nodes) * inv;
            ag.end_edges += static_cast<float>(sr.pm.end_stats.num_edges) * inv;
            ag.end_dim += sr.pm.end_stats.mean_local_dim * inv;
            ag.end_params += static_cast<float>(sr.pm.end_stats.total_params) * inv;
            ag.end_bytes += static_cast<float>(sr.pm.end_stats.state_bytes) * inv;
            ag.end_ops += static_cast<float>(sr.pm.end_stats.active_ops_per_tick) * inv;
            ag.end_splits += static_cast<float>(sr.pm.end_stats.num_splits) * inv;
            ag.end_merges += static_cast<float>(sr.pm.end_stats.num_merges) * inv;
            ag.end_prunes += static_cast<float>(sr.pm.end_stats.num_prunes) * inv;
        }
        aggs.push_back(ag);
    }

    // Aggregate Phase D (5-arm quiet factorial on MGPG)
    std::vector<QuietArmMetrics> agg_arms(5);
    for (int a = 0; a < 5; ++a) {
        agg_arms[a].arm_name = all_results[0][0].quiet_arms[a].arm_name;
        float inv = 1.0f / static_cast<float>(seeds.size());
        float nb = 0, na = 0, md = 0, tt = 0;
        for (size_t s = 0; s < seeds.size(); ++s) {
            const auto& qm = all_results[0][s].quiet_arms[a];
            agg_arms[a].comp_ho_cos_before += qm.comp_ho_cos_before * inv;
            agg_arms[a].comp_ho_cos_after += qm.comp_ho_cos_after * inv;
            agg_arms[a].comp_ho_gain += qm.comp_ho_gain * inv;
            agg_arms[a].post_quiet_20_mean_cos += qm.post_quiet_20_mean_cos * inv;
            agg_arms[a].post_quiet_20_final5_cos += qm.post_quiet_20_final5_cos * inv;
            tt += static_cast<float>(qm.post_quiet_trials_to_75) * inv;
            nb += static_cast<float>(qm.nodes_before) * inv;
            na += static_cast<float>(qm.nodes_after) * inv;
            md += static_cast<float>(qm.merges_delta) * inv;
        }
        agg_arms[a].post_quiet_trials_to_75 = static_cast<int>(std::round(tt));
        agg_arms[a].nodes_before = static_cast<int>(std::round(nb));
        agg_arms[a].nodes_after = static_cast<int>(std::round(na));
        agg_arms[a].merges_delta = static_cast<int>(std::round(md));
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Console summary
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-19 MGPG Discovery Benchmark (seeds 230201..230204, wall=" << wall_ms << " ms) ===\n\n";
    std::cout << std::left << std::setw(24) << "Model"
              << std::right << std::setw(8) << "S1Seen"
              << std::setw(8) << "S1Ambg"
              << std::setw(8) << "CmpHO"
              << std::setw(8) << "TrjH2"
              << std::setw(8) << "TrjMid"
              << std::setw(8) << "Rare"
              << std::setw(8) << "RevFlp"
              << std::setw(8) << "RevUnf"
              << std::setw(8) << "Bloat"
              << std::setw(8) << "Nodes"
              << std::setw(7) << "Dim"
              << std::setw(9) << "Params"
              << std::setw(9) << "Ops/tk" << "\n";
    for (const auto& ag : aggs) {
        std::cout << std::left << std::setw(24) << ag.name
                  << std::right << std::setw(8) << ag.s1_seen_cos
                  << std::setw(8) << ag.s1_ambig_cos
                  << std::setw(8) << ag.comp_ho_cos
                  << std::setw(8) << ag.traj_h2_cos
                  << std::setw(8) << ag.traj_mid_cos
                  << std::setw(8) << ag.rare_cos
                  << std::setw(8) << ag.rev_flipped_cos
                  << std::setw(8) << ag.rev_unflipped_cos
                  << std::setw(8) << ag.noise_node_bloat
                  << std::setw(8) << ag.end_nodes
                  << std::setw(7) << ag.end_dim
                  << std::setw(9) << static_cast<int>(ag.end_params)
                  << std::setw(9) << static_cast<int>(ag.end_ops) << "\n";
    }

    std::cout << "\n=== Additional Diagnostics (Calibration, Priority, Plateau, Retention, Morphology, Bytes) ===\n";
    std::cout << std::left << std::setw(24) << "Model"
              << std::right << std::setw(8) << "pCalErr"
              << std::setw(8) << "PlatD"
              << std::setw(8) << "CmpSeen"
              << std::setw(8) << "TrjOut"
              << std::setw(8) << "CntrDP"
              << std::setw(8) << "RareP"
              << std::setw(8) << "RarePr"
              << std::setw(8) << "FamPr"
              << std::setw(8) << "PostS1"
              << std::setw(8) << "PostRr"
              << std::setw(7) << "Spl"
              << std::setw(7) << "Mrg"
              << std::setw(7) << "Prn"
              << std::setw(10) << "Bytes" << "\n";
    for (const auto& ag : aggs) {
        std::cout << std::left << std::setw(24) << ag.name
                  << std::right << std::setw(8) << ag.s1_p_cal_err
                  << std::setw(8) << ag.plateau_delta
                  << std::setw(8) << ag.comp_seen_cos
                  << std::setw(8) << ag.traj_out_cos
                  << std::setw(8) << ag.contradict_prio_delta
                  << std::setw(8) << ag.rare_p_mode1
                  << std::setw(8) << ag.rare_prio
                  << std::setw(8) << ag.familiar_prio
                  << std::setw(8) << ag.post_noise_s1_cos
                  << std::setw(8) << ag.post_noise_rare_cos
                  << std::setw(7) << ag.end_splits
                  << std::setw(7) << ag.end_merges
                  << std::setw(7) << ag.end_prunes
                  << std::setw(10) << static_cast<size_t>(ag.end_bytes) << "\n";
    }

    std::cout << "\n=== Phase D: 5-Arm Endogenous Quiet Yield Factorial (from identical MGPG checkpoint) ===\n";
    std::cout << std::left << std::setw(24) << "Arm"
              << std::right << std::setw(10) << "HO_Before"
              << std::setw(10) << "HO_After"
              << std::setw(10) << "HO_Gain"
              << std::setw(10) << "PQ20_Mean"
              << std::setw(10) << "PQ20_Fin5"
              << std::setw(10) << "MergesD" << "\n";
    for (const auto& qm : agg_arms) {
        std::cout << std::left << std::setw(24) << qm.arm_name
                  << std::right << std::setw(10) << qm.comp_ho_cos_before
                  << std::setw(10) << qm.comp_ho_cos_after
                  << std::setw(10) << qm.comp_ho_gain
                  << std::setw(10) << qm.post_quiet_20_mean_cos
                  << std::setw(10) << qm.post_quiet_20_final5_cos
                  << std::setw(10) << qm.merges_delta << "\n";
    }

    // Write compact JSON output
    const std::string out_path =
        "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so19_mgpg_discovery.json";
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n";
    jf << "  \"experiment\": \"so19_mgpg_discovery\",\n";
    jf << "  \"seeds\": [230201, 230202, 230203, 230204],\n";
    jf << "  \"wall_ms\": " << wall_ms << ",\n";
    jf << "  \"models\": [\n";
    for (size_t i = 0; i < aggs.size(); ++i) {
        const auto& ag = aggs[i];
        jf << "    {\n";
        jf << "      \"name\": \"" << ag.name << "\",\n";
        jf << "      \"s1_seen_cos\": " << ag.s1_seen_cos << ",\n";
        jf << "      \"s1_ambig_cos\": " << ag.s1_ambig_cos << ",\n";
        jf << "      \"s1_p_cal_err\": " << ag.s1_p_cal_err << ",\n";
        jf << "      \"s1_plateau_delta\": " << ag.plateau_delta << ",\n";
        jf << "      \"comp_seen_cos\": " << ag.comp_seen_cos << ",\n";
        jf << "      \"comp_ho_cos\": " << ag.comp_ho_cos << ",\n";
        jf << "      \"traj_h2_cos\": " << ag.traj_h2_cos << ",\n";
        jf << "      \"traj_mid_cos\": " << ag.traj_mid_cos << ",\n";
        jf << "      \"traj_out_cos\": " << ag.traj_out_cos << ",\n";
        jf << "      \"contradict_prio_delta\": " << ag.contradict_prio_delta << ",\n";
        jf << "      \"rare_cos\": " << ag.rare_cos << ",\n";
        jf << "      \"rare_prio\": " << ag.rare_prio << ",\n";
        jf << "      \"rare_p_mode1\": " << ag.rare_p_mode1 << ",\n";
        jf << "      \"familiar_prio\": " << ag.familiar_prio << ",\n";
        jf << "      \"rev_flipped_cos\": " << ag.rev_flipped_cos << ",\n";
        jf << "      \"rev_unflipped_cos\": " << ag.rev_unflipped_cos << ",\n";
        jf << "      \"noise_node_bloat\": " << ag.noise_node_bloat << ",\n";
        jf << "      \"post_noise_s1_cos\": " << ag.post_noise_s1_cos << ",\n";
        jf << "      \"post_noise_rare_cos\": " << ag.post_noise_rare_cos << ",\n";
        jf << "      \"end_nodes\": " << ag.end_nodes << ",\n";
        jf << "      \"end_edges\": " << ag.end_edges << ",\n";
        jf << "      \"end_mean_local_dim\": " << ag.end_dim << ",\n";
        jf << "      \"total_params\": " << ag.end_params << ",\n";
        jf << "      \"state_bytes\": " << ag.end_bytes << ",\n";
        jf << "      \"active_ops_per_tick\": " << ag.end_ops << ",\n";
        jf << "      \"num_splits\": " << ag.end_splits << ",\n";
        jf << "      \"num_merges\": " << ag.end_merges << ",\n";
        jf << "      \"num_prunes\": " << ag.end_prunes << "\n";
        jf << "    }" << (i + 1 < aggs.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"phase_d_quiet_factorial\": [\n";
    for (size_t a = 0; a < agg_arms.size(); ++a) {
        const auto& qm = agg_arms[a];
        jf << "    {\n";
        jf << "      \"arm\": \"" << qm.arm_name << "\",\n";
        jf << "      \"comp_ho_cos_before\": " << qm.comp_ho_cos_before << ",\n";
        jf << "      \"comp_ho_cos_after\": " << qm.comp_ho_cos_after << ",\n";
        jf << "      \"comp_ho_gain\": " << qm.comp_ho_gain << ",\n";
        jf << "      \"post_quiet_20_mean_cos\": " << qm.post_quiet_20_mean_cos << ",\n";
        jf << "      \"post_quiet_20_final5_cos\": " << qm.post_quiet_20_final5_cos << ",\n";
        jf << "      \"nodes_before\": " << qm.nodes_before << ",\n";
        jf << "      \"nodes_after\": " << qm.nodes_after << ",\n";
        jf << "      \"merges_delta\": " << qm.merges_delta << "\n";
        jf << "    }" << (a + 1 < agg_arms.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    return 0;
}
} // namespace so19_mgpg

int main() {
    return so19_mgpg::main();
}
