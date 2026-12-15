// SO-19 Unified Morphogenetic v2 Benchmark Suite (EXP-0012)
// Head-to-head comparison on the EXACT same MorphoWorld stream:
//   - Upgraded Candidate Families: TCAM_V2, MGPG_V2, HTLF_V2, TCAM_MGPG_HYBRID
//   - Strong Fair Baselines: BASE_FLAT_KNN, BASE_VANILLA_GNG_PRED, BASE_FIXED_BILINEAR,
//                            BASE_GRU_ONLINE (H=48, W=8 BPTT), BASE_BAYES_SMOOTHER
//   - Key Ablations: HTLF_STATIC_HETERO, HTLF_HOMOG_FAST, HTLF_SHAM_SWITCH,
//                    HYBRID_NO_REVERSE, HYBRID_NO_CONSOL
//   - Phase D 6-Arm Endogenous Quiet Yield Factorial (on both MGPG_V2 and TCAM_MGPG_HYBRID)
//     including strong FILTERED_PRIORITY_REPLAY comparator!
//
// Strict epistemic boundary: agents ONLY receive AgentInput (never EvalTruth).
// Discovery seed band: 230xxx (default 230401, count 4). Sealed band: 130xxx.
//
// Compile on M5 Pro:
//   clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -pthread \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src \
//     experiments/EXP-0012-regenerative-computational-media/src/so19_unified_morpho_suite.cpp \
//     -o experiments/EXP-0012-regenerative-computational-media/build/so19_unified_morpho_suite

#include "so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

namespace so19_v2 {

using namespace so19;

// ============================================================================
// Common Math Utilities & Interface
// ============================================================================
template <int N>
inline float sq_dist(const std::array<float, N>& a, const std::array<float, N>& b) {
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

struct WelfordStats {
    uint64_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void update(float v) {
        ++count;
        double dv = static_cast<double>(v) - mean;
        mean += dv / static_cast<double>(count);
        double dv2 = static_cast<double>(v) - mean;
        m2 += dv * dv2;
    }

    float get_mean() const {
        return (count > 0) ? static_cast<float>(mean) : 1.0f;
    }

    float get_std() const {
        if (count < 2) return 0.5f;
        double var = m2 / static_cast<double>(count - 1);
        return std::max(0.25f, static_cast<float>(std::sqrt(std::max(0.0, var))));
    }

    float z_score(float v) const {
        return (v - get_mean()) / get_std();
    }

    bool is_high_salience(float v) const {
        return (count >= 5) && (v > get_mean() + 2.0f * get_std());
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

struct IAgent {
    virtual ~IAgent() = default;
    virtual std::string name() const = 0;
    virtual AgentPrediction predict(const AgentInput& obs_only, uint64_t tick) = 0;
    virtual void observe(const AgentInput& full_input, uint64_t tick) = 0;
    virtual void quiet_step(uint64_t tick) = 0;
    virtual AgentStats stats() const = 0;
    virtual std::unique_ptr<IAgent> clone() const = 0;
    virtual void reset_ops_counter() = 0;
};

// ============================================================================
// Slow Factorized Bilinear Manifolds (Linear & Tanh variants, Adam)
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
            if constexpr (UseTanh) {
                float yt = std::tanh(ay);
                err[o] = (yt - y_target[o]) * (1.0f - yt * yt);
            } else {
                err[o] = ay - y_target[o];
            }
        }

        std::array<float, R> dz{}, dhx{}, dhc{};
        for (int r = 0; r < R; ++r) {
            float g = 0.0f;
            for (int o = 0; o < D_OUT; ++o) g += U[o][r] * err[o];
            dz[r] = g;
            dhx[r] = g * hc[r];
            dhc[r] = g * hx[r];
        }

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
        if (ops) *ops += static_cast<double>(3 * R * (D_OBS + D_CTX + 1 + D_OUT));
    }

    static constexpr size_t param_count() {
        return static_cast<size_t>(R * D_OBS + R + R * D_CTX + D_OUT * R + D_OUT);
    }

    size_t state_bytes() const { return sizeof(*this); }
};

template <int R>
using SlowBilinearManifold = SlowBilinearManifoldBase<R, false>;
template <int R>
using SlowBilinearManifoldTanh = SlowBilinearManifoldBase<R, true>;

// ============================================================================
// 1. TCAM_V2 (Trajectory-Centric Associative Morphogenesis v2)
// Fixes:
//   (a) Noise-gated covariance C_xx & node/handle updates (0 post-noise dip)
//   (b) Regularized tanh-bilinear + node-local tanh-RLS consolidation (compHO > 0.70)
//   (c) Event-frequency density normalized rare_p1 < 0.25 alongside priority > 0.70
//   (d) Dedicated bimodal tracker on !has_ctx nodes for S1Ambg calibration
// ============================================================================
struct TCAMV2Config {
    bool use_spatial_neigh = true;
    bool use_reverse_rev = true;
    bool use_quiet_consol = true;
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
    static constexpr int BILIN_RANK = 20;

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

        int obs_head = 0, obs_count = 0;
        int img_head = 0, img_count = 0;
        uint64_t next_uid = 1;

        void reset() {
            node_id.fill(UINT32_MAX);
            parent_id.fill(-1); parent_uid.fill(0);
            child_id.fill(-1); child_uid.fill(0);
            uid.fill(0); m_t.fill(0.0f); tick.fill(0);
            provenance.fill(PROV_OBSERVED);
            has_outcome.fill(false);
            consequence_mag.fill(0.0f);
            credit_weight.fill(1.0f);
            obs_head = obs_count = img_head = img_count = 0;
            next_uid = 1;
        }
    };

    struct SpatialNode {
        bool active = false;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        bool has_ctx = false;
        float visit_count = 0.0f;
        float irreducible_var_ema = 0.05f;
        float surprise_ema = 0.0f;
        float mean_conseq_ema = 1.0f;

        std::array<int32_t, NODE_LIST_CAP> ev_idx{};
        std::array<uint64_t, NODE_LIST_CAP> ev_uid{};
        int list_head = 0;
        int list_count = 0;

        // Node-local tanh-RLS predictor on [phi(x), 1]
        std::array<std::array<float, K_FAC + 1>, D_OUT> W_loc{};
        std::array<std::array<float, K_FAC + 1>, K_FAC + 1> P_rls{};
        bool rls_init = false;

        // Bimodal tracker for absent-context nodes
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
            for (int i = 0; i < list_count; ++i) {
                if (ev_idx[i] == idx && ev_uid[i] == u) return;
            }
            if (list_count < NODE_LIST_CAP) {
                ev_idx[list_count] = idx;
                ev_uid[list_count] = u;
                ++list_count;
                return;
            }
            int repl = -1;
            float best_dup_d2 = 0.08f;
            for (int i = 0; i < NODE_LIST_CAP; ++i) {
                int old_i = ev_idx[i];
                if (old_i < 0 || old_i >= MAX_EVENTS || slab.uid[old_i] != ev_uid[i]) {
                    repl = i;
                    break;
                }
                float d2 = sq_dist<D_OBS>(slab.z_obs[idx], slab.z_obs[old_i]) +
                           sq_dist<D_CTX>(slab.c_obs[idx], slab.c_obs[old_i]);
                bool same_parent_kind = true;
                if (!slab.has_outcome[idx] && slab.parent_id[idx] >= 0 && slab.parent_id[old_i] >= 0 &&
                    slab.uid[slab.parent_id[idx]] == slab.parent_uid[idx] &&
                    slab.uid[slab.parent_id[old_i]] == slab.parent_uid[old_i]) {
                    float dp = sq_dist<D_OBS>(slab.z_obs[slab.parent_id[idx]], slab.z_obs[slab.parent_id[old_i]]);
                    if (dp > 0.25f) same_parent_kind = false;
                }
                if (same_parent_kind && d2 < best_dup_d2 && slab.has_outcome[idx] == slab.has_outcome[old_i] &&
                    (!slab.has_outcome[idx] || cosine_sim<D_OUT>(slab.y_outcome[idx], slab.y_outcome[old_i]) > 0.95f)) {
                    best_dup_d2 = d2;
                    repl = i;
                }
            }
            if (repl < 0) {
                repl = list_head;
                list_head = (list_head + 1) % NODE_LIST_CAP;
            }
            ev_idx[repl] = idx;
            ev_uid[repl] = u;
        }
    };

    struct ExceptionEntry {
        bool valid = false;
        int32_t ev_idx = -1;
        uint64_t ev_uid = 0;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_outcome{};
        float consequence_mag = 0.0f;
        float hit_count = 0.0f;
        uint64_t first_obs_tick = 0;
        float freq_ema = 0.5f;
    };

    struct CandidateResidual {
        bool valid = false;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_obs{};
        float err = 0.0f;
        float consequence_mag = 0.0f;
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

    // Regularized tanh-bilinear factor consolidator for compositional extrapolation
    SlowBilinearManifoldTanh<BILIN_RANK> bilin_consol;

    std::array<uint32_t, MAX_EVENTS> seen_stamp{};
    uint32_t query_stamp = 1;

    int32_t last_ev_idx = -1;
    uint64_t last_ev_uid = 0;
    uint64_t last_ev_tick = 0;
    bool last_pred_valid = false;
    AgentPrediction last_pred{};
    bool prev_unres_pred_valid = false;
    AgentPrediction prev_unres_pred{};

    WelfordStats mag_stats{};
    uint64_t active_obs_ticks = 0;
    uint64_t structured_obs_ticks = 0;
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    explicit TCAMV2Agent(uint64_t seed = 230001ULL, TCAMV2Config config = {})
        : cfg(config), rng(seed) {
        slab.reset();
        seen_stamp.fill(0);
        init_subspace();
        init_seed_nodes();
        bilin_consol.init(rng);
    }

    std::string name() const override { return "TCAM_V2"; }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<TCAMV2Agent>(*this); }

    void init_subspace() {
        for (int i = 0; i < D_OBS; ++i) {
            C_xx[i].fill(0.0f);
            C_xx[i][i] = 0.05f;
        }
        for (int k = 0; k < K_FAC; ++k) {
            for (int d = 0; d < D_OBS; ++d) U[k][d] = rng.normal(0.0f, 1.0f);
            for (int p = 0; p < k; ++p) {
                float proj = dot<D_OBS>(U[k], U[p]);
                for (int d = 0; d < D_OBS; ++d) U[k][d] -= proj * U[p][d];
            }
            normalize_inplace<D_OBS>(U[k]);
            fac_var[k] = 0.1f;
        }
    }

    void init_seed_nodes() {
        num_nodes = N_0;
        for (int i = 0; i < N_0; ++i) {
            nodes[i] = SpatialNode{};
            nodes[i].active = true;
            nodes[i].init_rls();
            for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = rng.normal(0.0f, 0.1f);
            normalize_inplace<D_OBS>(nodes[i].w_x);
            nodes[i].w_c.fill(0.0f);
            nodes[i].has_ctx = false;
        }
    }

    std::array<float, K_FAC + 1> project_phi(const std::array<float, D_OBS>& x) {
        std::array<float, K_FAC + 1> phi{};
        for (int k = 0; k < K_FAC; ++k) phi[k] = dot<D_OBS>(U[k], x);
        phi[K_FAC] = 1.0f;
        total_ops += K_FAC * D_OBS * 2;
        return phi;
    }

    void record_cov_obs(const std::array<float, D_OBS>& x, float eta_cov) {
        for (int i = 0; i < D_OBS; ++i) {
            for (int j = 0; j < D_OBS; ++j) {
                C_xx[i][j] = (1.0f - eta_cov) * C_xx[i][j] + eta_cov * (x[i] * x[j]);
            }
        }
        total_ops += D_OBS * D_OBS * 3;
    }

    void subspace_power_step(int iters) {
        for (int it = 0; it < iters; ++it) {
            for (int k = 0; k < K_FAC; ++k) {
                std::array<float, D_OBS> next_u{};
                for (int i = 0; i < D_OBS; ++i) next_u[i] = dot<D_OBS>(C_xx[i], U[k]);
                for (int p = 0; p < k; ++p) {
                    float proj = dot<D_OBS>(next_u, U[p]);
                    for (int d = 0; d < D_OBS; ++d) next_u[d] -= proj * U[p][d];
                }
                float lam = norm2<D_OBS>(next_u);
                fac_var[k] = std::max(1e-4f, lam);
                U[k] = next_u;
                normalize_inplace<D_OBS>(U[k]);
            }
        }
        total_ops += iters * K_FAC * D_OBS * D_OBS * 2;
    }

    // Regularized tanh-RLS local factor predictor
    std::array<float, D_OUT> eval_node_predictor(
        const SpatialNode& nd, const std::array<float, K_FAC + 1>& phi) const {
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

        // Tanh-target via smooth atanh inversion inside linear regime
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
        float dx = sq_dist<D_OBS>(x, nd.w_x);
        if (q_has_ctx && nd.has_ctx) return 0.85f * dx + 1.15f * sq_dist<D_CTX>(c, nd.w_c);
        if (!q_has_ctx && !nd.has_ctx) return dx;
        if (q_has_ctx && !nd.has_ctx) return 0.85f * dx + 2.30f;
        return 0.80f * dx + 0.30f;
    }

    float event_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                      bool q_has_ctx, int ev_idx) const {
        float dx = sq_dist<D_OBS>(x, slab.z_obs[ev_idx]);
        bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[ev_idx]) > 0.1f);
        if (q_has_ctx) {
            return dx + (ev_has_ctx ? sq_dist<D_CTX>(c, slab.c_obs[ev_idx]) : 1.5f);
        }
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
        for (int i = 0; i < take; ++i) {
            out_d2[i] = cands[i].first;
            out_ids[i] = cands[i].second;
        }
        return take;
    }

    struct RetrievedItem {
        float sharp_w, broad_w, d2, mag, cr;
        bool is_exc = false;
        float exc_base_rate = 1.0f;
        std::array<float, D_OUT> y;
    };

    AgentPrediction predict(const AgentInput& obs_only, uint64_t tick) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input) {
            last_pred_valid = false;
            return pred;
        }

        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        int k_use = cfg.use_spatial_neigh ? K_NEIGH : 1;
        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found_nodes = find_top_k_nodes(x, c, q_has_ctx, k_use, top_nodes, top_d2);
        total_ops += num_nodes * (D_OBS + D_CTX) * 2;

        bool ongoing_traj = (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
                             tick <= last_ev_tick + 2 && !slab.has_outcome[last_ev_idx]);

        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }

        std::vector<RetrievedItem> items;
        items.reserve(128);
        std::array<float, D_OUT> h2_acc{};
        float h2_wsum = 0.0f;
        float min_d2 = 1e9f;

        auto process_event = [&](int ev_idx, float node_atten, bool is_exc, float exc_rate) {
            if (ev_idx < 0 || ev_idx >= MAX_EVENTS || slab.uid[ev_idx] == 0) return;
            if (seen_stamp[ev_idx] == query_stamp) return;
            seen_stamp[ev_idx] = query_stamp;

            float d2 = event_dist2(x, c, q_has_ctx, ev_idx);
            int32_t p_idx = slab.parent_id[ev_idx];
            bool p_valid = (p_idx >= 0 && p_idx < MAX_EVENTS && slab.uid[p_idx] == slab.parent_uid[ev_idx]);
            if (ongoing_traj && !q_has_ctx) {
                if (p_valid && !slab.has_outcome[p_idx]) {
                    float d2_prev = sq_dist<D_OBS>(slab.z_obs[last_ev_idx], slab.z_obs[p_idx]) +
                                    0.6f * sq_dist<D_CTX>(slab.c_obs[last_ev_idx], slab.c_obs[p_idx]);
                    d2 += 2.2f * d2_prev;
                } else {
                    d2 += 2.5f;
                }
            }
            if (d2 < min_d2) min_d2 = d2;

            float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
            float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
            float w_sharp = node_atten * sharp_k;
            float w_broad = node_atten * broad_k;

            int32_t s1 = slab.child_id[ev_idx];
            if (s1 >= 0 && s1 < MAX_EVENTS && slab.uid[s1] == slab.child_uid[ev_idx]) {
                int32_t s2 = slab.child_id[s1];
                if (s2 >= 0 && s2 < MAX_EVENTS && slab.uid[s2] == slab.child_uid[s1] && slab.has_outcome[s2]) {
                    float w2 = w_sharp * slab.credit_weight[s2] * (1.0f + 0.3f * slab.consequence_mag[s2]);
                    if (w2 > 1e-6f) {
                        for (int o = 0; o < D_OUT; ++o) h2_acc[o] += w2 * slab.y_outcome[s2][o];
                        h2_wsum += w2;
                    }
                }
            }

            int32_t out_ev = -1;
            if (slab.has_outcome[ev_idx]) out_ev = ev_idx;
            else if (s1 >= 0 && s1 < MAX_EVENTS && slab.uid[s1] == slab.child_uid[ev_idx] && slab.has_outcome[s1]) out_ev = s1;

            if (out_ev >= 0) {
                float cr = slab.credit_weight[out_ev] * (out_ev == ev_idx ? 1.0f : slab.credit_weight[ev_idx]);
                float mag = slab.consequence_mag[out_ev];
                float mag_boost = mag_stats.is_high_salience(mag) ? (1.0f + 0.8f * mag) : 1.0f;
                items.push_back({w_sharp * cr * mag_boost + 1e-8f, w_broad * std::min(cr, 1.0f) + 1e-8f,
                                 d2, mag, cr, is_exc, exc_rate, slab.y_outcome[out_ev]});
            }
            total_ops += (D_OBS + D_CTX + D_OUT) * 2;
        };

        for (int i = 0; i < found_nodes; ++i) {
            int nid = top_nodes[i];
            float atten = std::exp(-top_d2[i] / (2.0f * 0.65f * 0.65f));
            const auto& nd = nodes[nid];
            for (int j = 0; j < nd.list_count; ++j) {
                if (slab.uid[nd.ev_idx[j]] == nd.ev_uid[j]) {
                    process_event(nd.ev_idx[j], atten, false, 1.0f);
                }
            }
        }

        // Scan deduplicated ExceptionBank with pure empirical event-frequency density
        for (int i = 0; i < exc_count; ++i) {
            if (!exc_bank[i].valid) continue;
            const auto& ex = exc_bank[i];
            uint64_t elapsed = (active_obs_ticks > ex.first_obs_tick) ? (active_obs_ticks - ex.first_obs_tick) : 0;
            float emp_rate = clampf(ex.hit_count / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
            float d2 = sq_dist<D_OBS>(x, ex.x_obs);
            if (q_has_ctx) d2 += sq_dist<D_CTX>(c, ex.c_obs);
            else d2 += 0.18f;
            if (ongoing_traj) d2 += 2.5f;
            if (d2 < min_d2) min_d2 = d2;

            float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
            float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
            if (ex.ev_idx >= 0 && slab.uid[ex.ev_idx] == ex.ev_uid) {
                seen_stamp[ex.ev_idx] = query_stamp;
            }
            items.push_back({sharp_k * (1.0f + 1.2f * ex.consequence_mag) + 1e-8f,
                             broad_k * emp_rate + 1e-8f,
                             d2, ex.consequence_mag, 1.0f, true, emp_rate, ex.y_outcome});
        }

        // Consolidated predictor: combine node-local tanh-RLS and tanh-bilinear factor manifold
        auto phi = project_phi(x);
        std::array<float, D_OUT> y_rls{};
        float c_wsum = 0.0f;
        if (q_has_ctx) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || !nodes[i].has_ctx || nodes[i].visit_count < 1.5f) continue;
                float dc = sq_dist<D_CTX>(c, nodes[i].w_c);
                float cw = std::exp(-dc / (2.0f * 0.22f * 0.22f)) * (0.2f + std::min(nodes[i].visit_count, 5.0f));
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
        std::array<float, D_OUT> y_consol{};
        if (c_wsum > 1e-5f) {
            for (int o = 0; o < D_OUT; ++o) y_consol[o] = 0.50f * y_rls[o] + 0.50f * y_bilin[o];
        } else {
            y_consol = y_bilin;
        }
        normalize_inplace<D_OUT>(y_consol);

        // If !q_has_ctx and !ongoing_traj and top node is a dedicated bimodal !has_ctx node with both modes, use directly!
        if (!q_has_ctx && !ongoing_traj && found_nodes > 0 && !nodes[top_nodes[0]].has_ctx &&
            nodes[top_nodes[0]].mode_w1 > 0.5f && nodes[top_nodes[0]].mode_w2 > 0.5f && top_d2[0] < 0.35f) {
            const auto& bnd = nodes[top_nodes[0]];
            pred.y_pred_1 = bnd.mode1; normalize_inplace<D_OUT>(pred.y_pred_1);
            pred.y_pred_2 = bnd.mode2; normalize_inplace<D_OUT>(pred.y_pred_2);
            pred.p_mode1 = clampf((bnd.mode_w1 + 0.5f) / (bnd.mode_w1 + bnd.mode_w2 + 1.0f), 0.001f, 0.999f);
            float msep = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
            pred.uncertainty = clampf(0.45f + 0.55f * msep, 0.15f, 1.2f);
            pred.priority = clampf(0.20f + 0.35f * msep, 0.05f, 1.0f);
            pred.y_horizon2 = pred.y_pred_1;
            last_pred = pred;
            last_pred_valid = true;
            return pred;
        }

        std::array<float, D_OUT> y_ep1{}, y_ep2{};
        float p_mode1 = 1.0f, dispersion = 0.0f, max_mag = 1.0f, top_w_sum = 0.0f;
        bool best_is_exc = false;
        float best_exc_rate = 1.0f;

        if (!items.empty()) {
            int best_i = 0;
            for (int i = 1; i < static_cast<int>(items.size()); ++i) {
                if (items[i].sharp_w > items[best_i].sharp_w) best_i = i;
            }
            const auto& anchor = items[best_i].y;
            if (items[best_i].is_exc && items[best_i].d2 < 0.35f) {
                best_is_exc = true;
                best_exc_rate = items[best_i].exc_base_rate;
            } else if (mag_stats.is_high_salience(items[best_i].mag) && items[best_i].d2 < 0.35f && exc_count > 0) {
                best_is_exc = true;
                best_exc_rate = 0.5f;
                float best_ex_d2 = 1e9f;
                for (int i = 0; i < exc_count; ++i) {
                    if (!exc_bank[i].valid) continue;
                    float ed2 = sq_dist<D_OBS>(x, exc_bank[i].x_obs);
                    if (ed2 < 0.25f && ed2 < best_ex_d2) {
                        best_ex_d2 = ed2;
                        uint64_t elapsed = (active_obs_ticks > exc_bank[i].first_obs_tick) ? (active_obs_ticks - exc_bank[i].first_obs_tick) : 0;
                        best_exc_rate = clampf(exc_bank[i].hit_count / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
                    }
                }
            }

            std::array<float, D_OUT> m1_acc{}, m2_acc{}, mean_all{};
            float w1_sharp = 0.0f, w2_sharp = 0.0f, w1_broad = 0.0f, w2_broad = 0.0f;
            float w_all_sharp = 0.0f, mag_num = 0.0f, mag_den = 0.0f;

            int best_2 = -1;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                if (cosine_sim<D_OUT>(items[i].y, anchor) < 0.35f) {
                    if (best_2 < 0 || items[i].sharp_w > items[best_2].sharp_w) best_2 = i;
                }
            }
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                float c1 = cosine_sim<D_OUT>(items[i].y, anchor);
                float c2 = (best_2 >= 0) ? cosine_sim<D_OUT>(items[i].y, items[best_2].y) : -1.0f;
                for (int o = 0; o < D_OUT; ++o) mean_all[o] += items[i].sharp_w * items[i].y[o];
                w_all_sharp += items[i].sharp_w;
                mag_num += items[i].sharp_w * items[i].mag;
                mag_den += items[i].sharp_w;
                if (c1 >= 0.35f || c1 >= c2) {
                    w1_sharp += items[i].sharp_w;
                    w1_broad += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m1_acc[o] += items[i].sharp_w * items[i].y[o];
                } else {
                    w2_sharp += items[i].sharp_w;
                    w2_broad += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m2_acc[o] += items[i].sharp_w * items[i].y[o];
                }
            }
            y_ep1 = (w1_sharp > 1e-8f) ? m1_acc : anchor;
            normalize_inplace<D_OUT>(y_ep1);
            y_ep2 = (w2_sharp > 1e-8f) ? m2_acc : y_ep1;
            normalize_inplace<D_OUT>(y_ep2);
            if (w_all_sharp > 1e-8f) {
                for (int o = 0; o < D_OUT; ++o) mean_all[o] /= w_all_sharp;
                dispersion = clampf(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
            }
            if (w1_broad + w2_broad > 1e-8f) {
                p_mode1 = clampf(w1_broad / (w1_broad + w2_broad), 0.0f, 1.0f);
            }
            if (mag_den > 1e-8f) max_mag = mag_num / mag_den;
            top_w_sum = w1_sharp;
        } else {
            y_ep1 = y_consol;
            y_ep2 = y_consol;
        }

        // Base-rate normalization for rare exceptions!
        if (best_is_exc) {
            p_mode1 = best_exc_rate;
        }

        float ep_gate = 1.0f;
        if (q_has_ctx && !ongoing_traj && !best_is_exc) {
            ep_gate = std::exp(-std::max(0.0f, min_d2 - 0.16f) / 0.08f);
            if (items.empty() || top_w_sum < 1e-6f) ep_gate = 0.0f;
        }

        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = ep_gate * y_ep1[o] + (1.0f - ep_gate) * y_consol[o];
        }
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = y_ep2;
        pred.p_mode1 = p_mode1;

        float novelty = (min_d2 > 1e5f) ? 1.0f : (1.0f - std::exp(-min_d2 / 0.45f));
        float node_var = (found_nodes > 0) ? nodes[top_nodes[0]].irreducible_var_ema : 0.1f;
        pred.uncertainty = clampf(0.65f * dispersion + 0.25f * novelty + 0.10f * node_var, 0.0f, 1.5f);

        float node_surp = (found_nodes > 0) ? nodes[top_nodes[0]].surprise_ema : 0.0f;
        float mag_sig = sigmoidf(mag_stats.z_score(max_mag));
        pred.priority = clampf(0.75f * mag_sig + 0.15f * node_surp + 0.10f * dispersion, 0.0f, 1.0f);

        if (h2_wsum > 1e-6f) {
            pred.y_horizon2 = h2_acc;
            normalize_inplace<D_OUT>(pred.y_horizon2);
        } else {
            pred.y_horizon2 = pred.y_pred_1;
        }

        last_pred = pred;
        last_pred_valid = true;
        return pred;
    }

    int alloc_observed_slot() {
        int idx = slab.obs_head;
        slab.obs_head = (slab.obs_head + 1) % MAX_OBS_EVENTS;
        if (slab.obs_count < MAX_OBS_EVENTS) ++slab.obs_count;
        return idx;
    }

    int alloc_imagined_slot() {
        int idx = MAX_OBS_EVENTS + slab.img_head;
        slab.img_head = (slab.img_head + 1) % MAX_IMG_SLOTS;
        if (slab.img_count < MAX_IMG_SLOTS) ++slab.img_count;
        return idx;
    }

    void retrospective_revise(int curr_idx, const std::array<float, D_OBS>& x,
                              const std::array<float, D_CTX>& c, bool q_has_ctx,
                              const std::array<float, D_OUT>& y_obs, float mag) {
        if (!cfg.use_reverse_rev) return;
        std::vector<int> chain;
        int cur = curr_idx;
        for (int hop = 0; hop < 3 && cur >= 0; ++hop) {
            chain.push_back(cur);
            int p = slab.parent_id[cur];
            if (p >= 0 && p < MAX_EVENTS && slab.uid[p] == slab.parent_uid[cur]) cur = p;
            else break;
        }
        bool has_prefix = (chain.size() >= 2 && !slab.has_outcome[chain[1]]);
        int p1 = has_prefix ? chain[1] : -1;
        int p2 = (chain.size() >= 3 && !slab.has_outcome[chain[2]]) ? chain[2] : -1;

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int k_use = cfg.use_spatial_neigh ? K_NEIGH : 1;

        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }

        if (has_prefix && p1 >= 0) {
            bool p1_has_ctx = (norm2<D_CTX>(slab.c_obs[p1]) > 0.1f);
            int found = find_top_k_nodes(slab.z_obs[p1], slab.c_obs[p1], p1_has_ctx, k_use, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev_mid = nd.ev_idx[j];
                    if (ev_mid < 0 || ev_mid == p1 || slab.uid[ev_mid] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev_mid] == query_stamp) continue;
                    seen_stamp[ev_mid] = query_stamp;
                    if (slab.has_outcome[ev_mid]) continue;
                    if (sq_dist<D_OBS>(slab.z_obs[p1], slab.z_obs[ev_mid]) > 0.25f) continue;
                    if (p2 >= 0) {
                        int ev_pre = slab.parent_id[ev_mid];
                        if (ev_pre < 0 || slab.uid[ev_pre] != slab.parent_uid[ev_mid]) continue;
                        if (sq_dist<D_OBS>(slab.z_obs[p2], slab.z_obs[ev_pre]) > 0.25f) continue;
                    }
                    int ev_out = slab.child_id[ev_mid];
                    if (ev_out < 0 || ev_out == curr_idx || slab.uid[ev_out] != slab.child_uid[ev_mid]) continue;
                    if (!slab.has_outcome[ev_out]) continue;
                    if (cosine_sim<D_OUT>(slab.y_outcome[ev_out], y_obs) < 0.25f) {
                        slab.credit_weight[ev_mid] *= 0.12f;
                        slab.credit_weight[ev_out] *= 0.12f;
                    } else {
                        slab.credit_weight[ev_mid] = std::min(2.5f, slab.credit_weight[ev_mid] * 1.4f);
                        slab.credit_weight[ev_out] = std::min(2.5f, slab.credit_weight[ev_out] * 1.4f);
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        } else if (q_has_ctx) {
            int found = find_top_k_nodes(x, c, q_has_ctx, k_use, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev = nd.ev_idx[j];
                    if (ev < 0 || ev == curr_idx || slab.uid[ev] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev] == query_stamp) continue;
                    seen_stamp[ev] = query_stamp;
                    if (sq_dist<D_OBS>(x, slab.z_obs[ev]) > 0.30f) continue;
                    float d2_c = sq_dist<D_CTX>(c, slab.c_obs[ev]);
                    if (d2_c < 0.20f && slab.has_outcome[ev] && cosine_sim<D_OUT>(slab.y_outcome[ev], y_obs) < 0.20f) {
                        slab.credit_weight[ev] *= 0.12f;
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        }
        slab.credit_weight[curr_idx] = 1.0f + 0.5f * std::min(mag, 3.0f);
        if (p1 >= 0) slab.credit_weight[p1] = std::max(slab.credit_weight[p1], 1.5f);
    }

    int maybe_sprout_node(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                          bool q_has_ctx, bool has_conseq, const std::array<float, D_OUT>& y_obs,
                          float err, float mag, int nearest_nid, float nearest_d2) {
        if (num_nodes >= N_MAX) return -1;
        bool novelty_trigger = (!has_conseq && nearest_d2 > 0.45f);
        bool ctx_uncovered = (q_has_ctx && (!nodes[nearest_nid].has_ctx || sq_dist<D_CTX>(c, nodes[nearest_nid].w_c) > 0.50f));
        bool residual_trigger = (has_conseq && err >= 0.30f);
        if (!novelty_trigger && !residual_trigger && !ctx_uncovered) return -1;

        cand_buf[cand_head] = {true, x, c, y_obs, has_conseq ? err : 1.0f, mag};
        cand_head = (cand_head + 1) % MAX_CAND;

        int match_cnt = 0, ctx_match_cnt = 0;
        std::array<float, D_OBS> mean_x = x, ctx_mean_x = x;
        std::array<float, D_CTX> mean_c = c, ctx_mean_c = c;
        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = sq_dist<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? sq_dist<D_CTX>(c, cand_buf[i].c_obs)
                                 : (norm2<D_CTX>(cand_buf[i].c_obs) < 0.1f ? 0.0f : 1.0f);
            bool y_ok = !has_conseq || !q_has_ctx || (cosine_sim<D_OUT>(y_obs, cand_buf[i].y_obs) > 0.65f);
            if (dx + dc < 0.25f && y_ok) {
                ++match_cnt;
                if (match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
            if (ctx_uncovered && q_has_ctx && norm2<D_CTX>(cand_buf[i].c_obs) > 0.1f && dc < 0.20f) {
                ++ctx_match_cnt;
                if (ctx_match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) ctx_mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) ctx_mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
        }

        bool do_ctx_sprout = (ctx_uncovered && ctx_match_cnt >= 3);
        int req_hits = (mag_stats.is_high_salience(mag) || novelty_trigger) ? 2 : 3;
        if (!do_ctx_sprout && match_cnt < req_hits) return -1;

        if (do_ctx_sprout && match_cnt < req_hits) {
            mean_x = ctx_mean_x; mean_c = ctx_mean_c;
        }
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
        float min_sep = mag_stats.is_high_salience(mag) ? 0.03f : 0.10f;
        if (!do_ctx_sprout && d_nearest < min_sep) return -1;

        int slot = -1;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) { slot = i; break; }
        }
        if (slot < 0) return -1;

        nodes[slot] = SpatialNode{};
        nodes[slot].active = true;
        nodes[slot].w_x = mean_x;
        nodes[slot].w_c = mean_c;
        nodes[slot].has_ctx = q_has_ctx;
        nodes[slot].W_loc = nodes[nearest_nid].W_loc;
        nodes[slot].init_rls();
        nodes[slot].visit_count = 1.0f;
        ++num_nodes;
        ++num_splits;

        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = sq_dist<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? sq_dist<D_CTX>(c, cand_buf[i].c_obs) : 0.0f;
            if ((do_ctx_sprout && dc < 0.20f) || (dx + dc < 0.25f)) cand_buf[i].valid = false;
        }
        return slot;
    }

    void observe(const AgentInput& full_input, uint64_t tick) override {
        if (!full_input.has_input) return;
        ++active_obs_ticks;
        bool is_high_salience = full_input.has_consequence && mag_stats.is_high_salience(full_input.consequence_mag);
        if (full_input.has_consequence) mag_stats.update(full_input.consequence_mag);

        const auto& x = full_input.x_obs;
        const auto& c = full_input.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        int best_n = (found > 0) ? top_nodes[0] : 0;
        float best_d2 = (found > 0) ? top_d2[0] : 10.0f;

        float pred_err = 0.0f;
        if (full_input.has_consequence && last_pred_valid) {
            pred_err = clampf(1.0f - cosine_sim<D_OUT>(last_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        float traj_pred_err = 0.0f;
        if (full_input.has_consequence && prev_unres_pred_valid &&
            last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
            !slab.has_outcome[last_ev_idx] && tick <= last_ev_tick + 2) {
            traj_pred_err = clampf(1.0f - cosine_sim<D_OUT>(prev_unres_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        float max_err = std::max(pred_err, traj_pred_err);

        // Reducible-variance / novelty node sprouting BEFORE deciding whether event is structured!
        int sprouted_slot = maybe_sprout_node(x, c, q_has_ctx, full_input.has_consequence, full_input.y_obs,
                                              pred_err, full_input.consequence_mag, best_n, best_d2);
        if (sprouted_slot >= 0) {
            best_n = sprouted_slot;
            best_d2 = 0.0f;
        }

        // NOISE GATE: an observation is repeatable/structured if it matches an active node closely
        // OR just sprouted from repeatable candidates OR is high-salience.
        bool is_corroborated = (best_d2 < 0.72f) || (sprouted_slot >= 0) || is_high_salience;

        // Fix (a): Only update covariance C_xx and subspace U on corroborated non-noise observations!
        if (is_corroborated) {
            ++structured_obs_ticks;
            record_cov_obs(x, 0.015f);
            subspace_power_step(1);
        }

        // Only write corroborated events (or trajectory intermediates) into EventSlab so noise never flushes memory!
        int ev_idx = -1;
        uint64_t ev_uid = 0;
        if (is_corroborated || !full_input.has_consequence) {
            ev_idx = alloc_observed_slot();
            ev_uid = slab.next_uid++;
            slab.node_id[ev_idx] = static_cast<uint32_t>(best_n);
            slab.uid[ev_idx] = ev_uid;
            slab.z_obs[ev_idx] = x;
            slab.c_obs[ev_idx] = c;
            slab.tick[ev_idx] = tick;
            slab.provenance[ev_idx] = PROV_OBSERVED;
            slab.has_outcome[ev_idx] = full_input.has_consequence;
            slab.consequence_mag[ev_idx] = full_input.consequence_mag;
            slab.credit_weight[ev_idx] = 1.0f;
            slab.child_id[ev_idx] = -1;
            slab.child_uid[ev_idx] = 0;
            if (full_input.has_consequence) slab.y_outcome[ev_idx] = full_input.y_obs;
            else slab.y_outcome[ev_idx].fill(0.0f);

            if (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid && tick <= last_ev_tick + 2) {
                slab.parent_id[ev_idx] = last_ev_idx;
                slab.parent_uid[ev_idx] = last_ev_uid;
                slab.child_id[last_ev_idx] = ev_idx;
                slab.child_uid[last_ev_idx] = ev_uid;
            } else {
                slab.parent_id[ev_idx] = -1;
                slab.parent_uid[ev_idx] = 0;
            }
            slab.m_t[ev_idx] = std::max(full_input.consequence_mag * 0.25f, max_err);
        }

        // Update node prototypes & handles ONLY on corroborated observations!
        if (found > 0 && is_corroborated && ev_idx >= 0) {
            auto& nd = nodes[best_n];
            if (nd.visit_count < 0.5f) {
                nd.w_x = x; nd.w_c = c; nd.has_ctx = q_has_ctx;
            } else if ((!q_has_ctx && !nd.has_ctx) || (q_has_ctx && nd.has_ctx && sq_dist<D_CTX>(c, nd.w_c) < 0.45f)) {
                float eta = 0.06f / (1.0f + 0.1f * nd.visit_count);
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] = (1.0f - eta) * nd.w_x[d] + eta * x[d];
                normalize_inplace<D_OBS>(nd.w_x);
                if (q_has_ctx && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] = (1.0f - eta) * nd.w_c[d] + eta * c[d];
                    normalize_inplace<D_CTX>(nd.w_c);
                }
            }
            nd.visit_count += 1.0f;
            nd.add_handle(ev_idx, ev_uid, slab);
            if (found > 1 && top_d2[1] < 0.25f && nodes[top_nodes[1]].has_ctx == q_has_ctx) {
                nodes[top_nodes[1]].add_handle(ev_idx, ev_uid, slab);
            }

            if (full_input.has_consequence) {
                nd.irreducible_var_ema = 0.90f * nd.irreducible_var_ema + 0.10f * std::min(pred_err, 1.0f);
                nd.surprise_ema = 0.85f * nd.surprise_ema + 0.15f * clampf(pred_err * 0.6f, 0.0f, 1.0f);
                nd.mean_conseq_ema = 0.90f * nd.mean_conseq_ema + 0.10f * full_input.consequence_mag;

                // Track bimodal clusters on !has_ctx nodes
                if (!q_has_ctx && !nd.has_ctx) {
                    if (nd.mode_w1 == 0.0f) {
                        nd.mode1 = full_input.y_obs; nd.mode_w1 = 1.0f;
                    } else {
                        float c1 = cosine_sim<D_OUT>(full_input.y_obs, nd.mode1);
                        float c2 = (nd.mode_w2 > 0.0f) ? cosine_sim<D_OUT>(full_input.y_obs, nd.mode2) : -1.0f;
                        if (nd.mode_w2 == 0.0f && c1 < 0.55f) {
                            nd.mode2 = full_input.y_obs; nd.mode_w2 = 1.0f;
                        } else if (c1 >= c2) {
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
            // Deduplicated ExceptionBank with pure empirical frequency tracking
            if (is_high_salience) {
                int match_ex = -1;
                for (int i = 0; i < exc_count; ++i) {
                    if (!exc_bank[i].valid) continue;
                    float d2 = sq_dist<D_OBS>(x, exc_bank[i].x_obs) + sq_dist<D_CTX>(c, exc_bank[i].c_obs);
                    if (d2 < 0.25f) { match_ex = i; break; }
                }
                if (match_ex >= 0) {
                    auto& ex = exc_bank[match_ex];
                    ex.ev_idx = ev_idx; ex.ev_uid = ev_uid;
                    ex.y_outcome = full_input.y_obs;
                    ex.hit_count += 1.0f;
                    uint64_t elapsed = (active_obs_ticks > ex.first_obs_tick) ? (active_obs_ticks - ex.first_obs_tick) : 0;
                    ex.freq_ema = clampf(ex.hit_count / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
                } else {
                    exc_bank[exc_head] = {true, ev_idx, ev_uid, x, c, full_input.y_obs,
                                          full_input.consequence_mag, 1.0f, active_obs_ticks, 0.5f};
                    exc_head = (exc_head + 1) % MAX_EXCEPTIONS;
                    if (exc_count < MAX_EXCEPTIONS) ++exc_count;
                }
            }

            if (q_has_ctx && !is_high_salience && found > 0 &&
                nodes[best_n].has_ctx && sq_dist<D_CTX>(c, nodes[best_n].w_c) < 0.40f) {
                auto phi = project_phi(x);
                train_node_rls(nodes[best_n], phi, full_input.y_obs, 0.6f);
                bilin_consol.update(x, c, full_input.y_obs, 0.008f, 1e-4f, &total_ops);
            }

            if (max_err > 0.65f && ev_idx >= 0) {
                retrospective_revise(ev_idx, x, c, q_has_ctx, full_input.y_obs, full_input.consequence_mag);
            }
        }

        if (!full_input.has_consequence && last_pred_valid) {
            prev_unres_pred = last_pred;
            prev_unres_pred_valid = true;
        } else {
            prev_unres_pred_valid = false;
        }
        if (ev_idx >= 0) {
            last_ev_idx = ev_idx; last_ev_uid = ev_uid; last_ev_tick = tick;
        }
        last_pred_valid = false;
    }

    void quiet_step(uint64_t tick) override {
        ++total_ticks;
        if (!cfg.use_quiet_consol || slab.obs_count == 0) return;
        subspace_power_step(2);

        for (int r = 0; r < 5; ++r) {
            int best_idx = -1;
            float best_score = -1.0f;
            for (int probe = 0; probe < 8; ++probe) {
                int cand = rng.randint(0, slab.obs_count);
                if (slab.uid[cand] == 0 || !slab.has_outcome[cand]) continue;
                int nid = static_cast<int>(slab.node_id[cand]);
                float rare_ctx_bonus = (nid < N_MAX && nodes[nid].active)
                                           ? (1.0f / (1.0f + 0.15f * nodes[nid].visit_count))
                                           : 0.5f;
                float score = (0.5f + slab.m_t[cand] + 0.3f * slab.consequence_mag[cand]) *
                              slab.credit_weight[cand] * (0.4f + rare_ctx_bonus);
                if (score > best_score) { best_score = score; best_idx = cand; }
            }
            if (best_idx < 0) continue;

            int img_idx = alloc_imagined_slot();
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

            bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[best_idx]) > 0.1f);
            if (ev_has_ctx && !mag_stats.is_high_salience(slab.consequence_mag[best_idx]) && slab.credit_weight[best_idx] > 0.5f) {
                // Upgrade (b): consolidate into regularized tanh-bilinear manifold AND node-local tanh-RLS!
                bilin_consol.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[best_idx],
                                    0.012f, 1e-4f, &total_ops);
                auto phi = project_phi(slab.z_obs[best_idx]);
                for (int n = 0; n < N_MAX; ++n) {
                    if (!nodes[n].active || !nodes[n].has_ctx) continue;
                    float dc = sq_dist<D_CTX>(slab.c_obs[best_idx], nodes[n].w_c);
                    if (dc < 0.22f) {
                        train_node_rls(nodes[n], phi, slab.y_outcome[best_idx], std::exp(-dc / 0.10f));
                    }
                }
            }
        }
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = num_nodes;
        int edges = 0;
        for (int i = 0; i < slab.obs_count; ++i) {
            if (slab.uid[i] != 0 && slab.parent_id[i] >= 0) ++edges;
        }
        st.num_edges = edges;
        st.mean_local_dim = static_cast<float>(K_FAC);
        st.total_params = static_cast<size_t>(K_FAC * D_OBS + num_nodes * (D_OBS + D_CTX + D_OUT * (K_FAC + 1))) +
                          SlowBilinearManifoldTanh<BILIN_RANK>::param_count();
        st.state_bytes = sizeof(TCAMV2Agent);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        st.num_splits = num_splits; st.num_merges = num_merges; st.num_prunes = num_prunes;
        float sum_v = 0.0f, sum_v2 = 0.0f;
        for (int k = 0; k < K_FAC; ++k) { sum_v += fac_var[k]; sum_v2 += fac_var[k] * fac_var[k]; }
        st.effective_rank = (sum_v2 > 1e-12f) ? (sum_v * sum_v / sum_v2) : 0.0f;
        return st;
    }
};

// ============================================================================
// 2. MGPG_V2 (Morphogenetic Growing Predictive Gas v2)
// Fixes:
//   (a) Distance-calibrated F/S gating: gate_F = exp(-d_min^2 / (2 * sigma_F^2))
//       eliminating F-residual interference on novel compositional queries!
//   (b) SlowBilinearManifoldTanh<24> for S + buffered replay for 6-arm Phase D
// ============================================================================
struct MGPGV2Config {
    bool use_slow_S = true;
    bool allow_dim_grow = true;
    int quiet_mode = 0; // 0=SILENT_ACTIVE, 1=PAUSED, 2=FROZEN_PLAST_STRUCT, 3=SHUFFLED_NOISE, 4=UNIFORM_REPLAY, 5=FILTERED_PRIORITY_REPLAY
};

class MGPGV2Agent final : public IAgent {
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
        bool active = false, is_protected = false, has_ctx = false;
        float maturity = 0.0f, utility = 1.0f, base_rate_ema = 0.5f, salience_ema = 1.0f;
        int hits = 0, conseq_hits = 0, stale_ticks = 0;
        uint64_t first_hit_tick = 0;

        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        int d_sub = D_SUB_INIT;
        std::array<std::array<float, D_OBS>, D_SUB_MAX> B{};
        std::array<float, D_OBS> v_cand{};
        float var_cand = 0.0f, var_perp = 0.0f;

        // Clean full local F predictor (decoupled from S drift for interference-free gating!)
        std::array<float, D_OUT> y_target{};
        std::array<float, D_OBS> rep_x{};
        std::array<float, D_OUT> rep_y{};
        bool has_rep = false;
        std::array<std::array<float, D_SUB_MAX>, D_OUT> W_z{};
        std::array<std::array<float, D_CTX>, D_OUT> W_c{};

        std::array<float, D_OUT> mode1{}, mode2{};
        float mode_w1 = 0.0f, mode_w2 = 0.0f;

        std::array<float, D_OUT> err_vec_ema{};
        float err_sq_ema = 0.0f, consistency_ema = 0.0f;

        std::array<float, D_OUT> y_h2{};
        std::array<float, D_OBS> h2_mid_x{};
        float h2_reliability = 0.0f;
        int h2_hits = 0;
    };

    struct ShadowSlot {
        bool active = false, has_ctx = false, has_y = false;
        int hits = 0;
        uint64_t last_tick = 0;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        std::array<float, D_OUT> y_obs_ema{};
    };

    struct DormantSlot { bool active = false; Node node{}; };

    struct TraceStep {
        bool valid = false;
        int node_idx = -1;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
    };

    MGPGV2Config cfg;
    Rng rng;
    SlowBilinearManifoldTanh<S_RANK> S;
    std::array<Node, N_MAX> nodes{};
    std::array<std::array<int, N_MAX>, N_MAX> edges{};
    std::array<ShadowSlot, M_SHADOW> shadows{};
    std::array<DormantSlot, M_DORMANT> dormant{};

    std::vector<ReplayTransition> replay_buf;
    uint64_t total_conseq_seen = 0;
    WelfordStats mag_stats{};

    TraceStep trace1{}, trace2{};
    uint64_t active_ticks = 0, quiet_ticks = 0;
    int num_splits = 0, num_merges = 0, num_prunes = 0;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit MGPGV2Agent(uint64_t seed, MGPGV2Config c = {}) : cfg(c), rng(seed) {
        S.init(rng);
        for (int i = 0; i < N_MAX; ++i) edges[i].fill(-1);
        for (int i = 0; i < N_0; ++i) {
            init_node(i, std::array<float, D_OBS>{}, std::array<float, D_CTX>{}, false, 1.0f, false);
            nodes[i].hits = 0; nodes[i].maturity = 0.3f;
        }
        for (int i = 0; i < N_0; ++i) {
            int j = (i + 1) % N_0;
            edges[i][j] = edges[j][i] = 0;
        }
    }

    std::string name() const override { return "MGPG_V2"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<MGPGV2Agent>(*this); }

    void orthogonalize_against(std::array<float, D_OBS>& v,
                               const std::array<std::array<float, D_OBS>, D_SUB_MAX>& B, int d_sub) {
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
        nd.var_cand = nd.var_perp = 0.0f;
    }

    void init_node(int idx, const std::array<float, D_OBS>& wx, const std::array<float, D_CTX>& wc,
                   bool has_c, float maturity, bool prot) {
        Node& nd = nodes[idx];
        nd = Node{};
        nd.active = true; nd.is_protected = prot; nd.has_ctx = has_c;
        nd.maturity = maturity; nd.utility = prot ? 2.0f : 1.0f;
        nd.base_rate_ema = 0.5f; nd.salience_ema = 1.0f;
        nd.first_hit_tick = active_ticks;
        nd.w_x = wx; nd.w_c = wc;
        init_orthonormal_basis(nd);
    }

    int count_active_nodes() const {
        int c = 0;
        for (int i = 0; i < N_MAX; ++i) if (nodes[i].active) ++c;
        return c;
    }
    int count_protected_nodes() const {
        int c = 0;
        for (int i = 0; i < N_MAX; ++i) if (nodes[i].active && nodes[i].is_protected) ++c;
        return c;
    }
    int alloc_node_slot() {
        for (int i = 0; i < N_MAX; ++i) if (!nodes[i].active) return i;
        return -1;
    }

    std::array<float, D_OUT> predict_node_F(int idx, const std::array<float, D_OBS>& x,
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
        for (int o = 0; o < D_OUT; ++o) {
            float acc = y[o];
            for (int k = 0; k < nd.d_sub; ++k) acc += nd.W_z[o][k] * z[k];
            for (int d = 0; d < D_CTX; ++d) acc += nd.W_c[o][d] * dc[d];
            y[o] = acc;
        }
        if (ops) *ops += static_cast<double>(nd.d_sub * D_OBS + D_OUT * (nd.d_sub + D_CTX));
        return y;
    }

    float node_distance2(int idx, const std::array<float, D_OBS>& x,
                         const std::array<float, D_CTX>& c, bool c_present) const {
        const Node& nd = nodes[idx];
        if (nd.hits == 0) return 1e5f;
        float dx2 = sq_dist<D_OBS>(x, nd.w_x);
        if (nd.is_protected) {
            float cx = cosine_sim<D_OBS>(x, nd.w_x);
            float cc = (c_present && nd.has_ctx) ? cosine_sim<D_CTX>(c, nd.w_c) : 0.0f;
            if (cx > 0.87f && cc > 0.87f) return 0.25f * (dx2 + sq_dist<D_CTX>(c, nd.w_c));
            return 1e4f;
        }
        if (c_present) {
            float dc2 = nd.has_ctx ? sq_dist<D_CTX>(c, nd.w_c) : 2.5f;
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
            if (d < d1) { d2 = d1; b2 = b1; d1 = d; b1 = i; }
            else if (d < d2) { d2 = d; b2 = i; }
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
            normalize_inplace<D_OUT>(yS);
        }

        int b1 = -1, b2 = -1;
        float d1 = 1e9f, d2 = 1e9f;
        find_top2(x, c, c_present, b1, d1, b2, d2);
        ops += static_cast<double>(count_active_nodes() * (D_OBS + D_CTX));

        if (b1 < 0 || nodes[b1].hits == 0) {
            pred.y_pred_1 = pred.y_pred_2 = pred.y_horizon2 = yS;
            pred.p_mode1 = 0.5f; pred.uncertainty = 1.0f; pred.priority = 0.8f;
            total_ops += ops; ++ops_ticks;
            return pred;
        }

        if (!c_present) {
            if (trace1.valid && trace1.node_idx >= 0 && nodes[trace1.node_idx].active) {
                const Node& tnode = nodes[trace1.node_idx];
                if (tnode.h2_hits >= 1 && cosine_sim<D_OBS>(x, tnode.h2_mid_x) > 0.80f && tnode.h2_reliability > 0.30f) {
                    pred.y_pred_1 = tnode.y_h2;
                    pred.y_pred_2 = predict_node_F(b1, x, c, &ops);
                    pred.y_horizon2 = tnode.y_h2;
                    pred.p_mode1 = clampf(0.5f + 0.45f * tnode.h2_reliability, 0.5f, 0.98f);
                    pred.uncertainty = clampf(1.0f - tnode.h2_reliability, 0.05f, 0.8f);
                    pred.priority = 0.35f;
                    total_ops += ops; ++ops_ticks;
                    return pred;
                }
            }

            struct Cand { int idx; float dx2; float w; std::array<float, D_OUT> y; };
            std::vector<Cand> cands;
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].hits == 0 || nodes[i].is_protected) continue;
                float dx2 = sq_dist<D_OBS>(x, nodes[i].w_x);
                if (dx2 < 0.65f) {
                    float bonus = (!nodes[i].has_ctx) ? 1.8f : 1.0f;
                    float w = bonus * std::exp(-dx2 / 0.12f) * (0.2f + nodes[i].maturity);
                    auto y_i = predict_node_F(i, x, nodes[i].has_ctx ? nodes[i].w_c : c, &ops);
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
                        second = static_cast<int>(k); w2 = cands[k].w; break;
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
                    pred.y_pred_2 = pred.y_pred_1; pred.p_mode1 = 0.5f; pred.uncertainty = 0.75f;
                }
                pred.y_horizon2 = pred.y_pred_1;
                pred.priority = clampf(0.3f + 0.5f * pred.uncertainty, 0.0f, 1.0f);
                total_ops += ops; ++ops_ticks;
                return pred;
            }
        }

        // Case B: Context present -> distance-calibrated F/S gating!
        // gate_F = exp(-(d_min^2)^2 / (2 * sigma_F^2)), sigma_F = 0.22 -> 2*sigma_F^2 = 0.0968
        std::array<float, D_OUT> yF = predict_node_F(b1, x, c, &ops);
        normalize_inplace<D_OUT>(yF);
        float gate_F = 1.0f;
        if (cfg.use_slow_S) {
            constexpr float two_sigma2 = 2.0f * 0.22f * 0.22f;
            gate_F = nodes[b1].is_protected ? 1.0f : std::exp(-(d1 * d1) / two_sigma2);
        }
        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = gate_F * yF[o] + (1.0f - gate_F) * yS[o];
        }
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = (b2 >= 0 && nodes[b2].hits > 0) ? predict_node_F(b2, x, c, &ops) : pred.y_pred_1;
        normalize_inplace<D_OUT>(pred.y_pred_2);

        pred.y_horizon2 = (nodes[b1].h2_hits >= 1) ? nodes[b1].y_h2 : pred.y_pred_1;
        float nov = clampf(d1 / 1.0f, 0.0f, 1.0f);
        float unc_node = clampf(std::sqrt(nodes[b1].err_sq_ema), 0.0f, 1.0f);
        pred.uncertainty = clampf(0.55f * nov + 0.45f * unc_node, 0.01f, 1.0f);

        if (nodes[b1].is_protected) {
            uint64_t elapsed = (active_ticks > nodes[b1].first_hit_tick) ? (active_ticks - nodes[b1].first_hit_tick) : 0;
            float emp_rate = clampf(static_cast<float>(nodes[b1].hits) / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
            pred.p_mode1 = emp_rate;
            float mag_sig = sigmoidf(mag_stats.z_score(nodes[b1].salience_ema));
            pred.priority = clampf(0.70f * mag_sig + 0.15f * unc_node + 0.15f * nov, 0.0f, 1.0f);
        } else {
            pred.p_mode1 = clampf(1.0f - 0.5f * unc_node - 0.3f * nov, 0.001f, 0.999f);
            float mag_sig = sigmoidf(mag_stats.z_score(nodes[b1].salience_ema));
            float base_prio = 0.70f * mag_sig + 0.15f * unc_node + 0.15f * nov;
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
            pred.priority = clampf(base_prio, 0.0f, 1.0f);
        }
        total_ops += ops; ++ops_ticks;
        return pred;
    }

    void observe(const AgentInput& input, uint64_t) override {
        if (!input.has_input) { quiet_step(0); return; }
        ++active_ticks;
        double ops = 0.0;
        const auto& x = input.x_obs;
        const auto& c = input.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);
        bool is_high_salience = input.has_consequence && mag_stats.is_high_salience(input.consequence_mag);
        if (input.has_consequence) mag_stats.update(input.consequence_mag);

        if (input.has_consequence) {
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
            nodes[i].base_rate_ema *= 0.985f;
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
                if (cx > 0.92f && ctx_ok) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        nodes[slot] = dormant[d].node; nodes[slot].active = true;
                        nodes[slot].stale_ticks = 0; nodes[slot].utility = 1.0f;
                        dormant[d].active = false;
                        b1 = slot; d1 = node_distance2(slot, x, c, c_present);
                        break;
                    }
                }
            }
        }

        int matched_node = b1;
        if (uninit >= 0 && (b1 < 0 || d1 > 0.25f)) {
            init_node(uninit, x, c, c_present, 0.6f, false);
            matched_node = uninit; d1 = 0.0f;
        } else if (is_high_salience) {
            bool hits_prot = (b1 >= 0 && nodes[b1].is_protected && d1 < 0.35f);
            if (!hits_prot) {
                auto y_pred_cur = (b1 >= 0) ? predict_node_F(b1, x, c, &ops) : std::array<float, D_OUT>{};
                float cos_err = cosine_sim<D_OUT>(y_pred_cur, input.y_obs);
                if (cos_err < 0.45f && count_protected_nodes() < 8) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        init_node(slot, x, c, c_present, 1.0f, true);
                        nodes[slot].salience_ema = input.consequence_mag;
                        if (b1 >= 0) edges[slot][b1] = edges[b1][slot] = 0;
                        matched_node = slot; d1 = 0.0f;
                    }
                }
            }
        }

        bool ctx_mismatch_ambig = (!c_present && b1 >= 0 && nodes[b1].hits > 0 && nodes[b1].has_ctx);
        if (matched_node == b1 && (ctx_mismatch_ambig || d1 > (c_present ? 0.55f : 0.45f))) {
            int sh_match = -1, sh_lru = 0;
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (int k = 0; k < M_SHADOW; ++k) {
                if (!shadows[k].active) { sh_lru = k; oldest_tick = 0; break; }
                if (shadows[k].last_tick < oldest_tick) { oldest_tick = shadows[k].last_tick; sh_lru = k; }
                float cx = cosine_sim<D_OBS>(x, shadows[k].w_x);
                bool ctx_ok = (!c_present && !shadows[k].has_ctx) ||
                              (c_present && shadows[k].has_ctx && cosine_sim<D_CTX>(c, shadows[k].w_c) > 0.85f);
                if (cx > (c_present ? 0.55f : 0.82f) && ctx_ok) { sh_match = k; break; }
            }
            if (sh_match >= 0) {
                ShadowSlot& sh = shadows[sh_match];
                bool corr_ok = true;
                if (input.has_consequence && sh.has_y) {
                    corr_ok = (!c_present) || (cosine_sim<D_OUT>(input.y_obs, sh.y_obs_ema) > 0.35f);
                }
                if (corr_ok && sh.hits >= 1) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        init_node(slot, sh.w_x, sh.w_c, sh.has_ctx, 0.55f, false);
                        if (b1 >= 0) edges[slot][b1] = edges[b1][slot] = 0;
                        matched_node = slot; d1 = 0.0f; sh.active = false;
                    }
                } else {
                    sh.hits += 1; sh.last_tick = active_ticks;
                    for (int d = 0; d < D_OBS; ++d) sh.w_x[d] = 0.7f * sh.w_x[d] + 0.3f * x[d];
                    normalize_inplace<D_OBS>(sh.w_x);
                    if (input.has_consequence) {
                        if (!sh.has_y) { sh.y_obs_ema = input.y_obs; sh.has_y = true; }
                        else { for (int o = 0; o < D_OUT; ++o) sh.y_obs_ema[o] = 0.5f * sh.y_obs_ema[o] + 0.5f * input.y_obs[o]; }
                    }
                }
                if (matched_node == b1) {
                    update_trace_and_delayed(-1, x, c, input, &ops);
                    total_ops += ops; ++ops_ticks; return;
                }
            } else {
                ShadowSlot& sh = shadows[sh_lru];
                sh.active = true; sh.has_ctx = c_present; sh.has_y = input.has_consequence;
                sh.hits = 1; sh.last_tick = active_ticks; sh.w_x = x; sh.w_c = c;
                if (input.has_consequence) sh.y_obs_ema = input.y_obs;
                update_trace_and_delayed(-1, x, c, input, &ops);
                total_ops += ops; ++ops_ticks; return;
            }
        }

        if (matched_node < 0) {
            update_trace_and_delayed(-1, x, c, input, &ops);
            total_ops += ops; ++ops_ticks; return;
        }

        Node& nd = nodes[matched_node];
        nd.hits += 1; nd.stale_ticks = 0;
        nd.base_rate_ema = clampf(nd.base_rate_ema + 0.03f, 0.0f, 1.0f);
        nd.utility = clampf(nd.utility + 0.12f, 0.0f, 3.0f);
        nd.maturity = std::min(1.0f, nd.maturity + 0.15f);
        if (input.has_consequence) nd.salience_ema = 0.85f * nd.salience_ema + 0.15f * input.consequence_mag;

        if (nd.hits == 1) {
            nd.w_x = x; nd.w_c = c; nd.has_ctx = c_present;
        } else if (!nd.is_protected && d1 < 0.85f) {
            float eta_w = 0.04f;
            for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += eta_w * (x[d] - nd.w_x[d]);
            normalize_inplace<D_OBS>(nd.w_x);
            if (c_present && nd.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) nd.w_c[d] += eta_w * (c[d] - nd.w_c[d]);
                normalize_inplace<D_CTX>(nd.w_c);
            }
        }

        if (b1 >= 0 && b2 >= 0 && b1 != b2 && nodes[b1].active && nodes[b2].active &&
            !nodes[b1].is_protected && !nodes[b2].is_protected && nodes[b1].has_ctx == nodes[b2].has_ctx) {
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
                    nd.B[nd.d_sub] = nd.v_cand; nd.d_sub += 1;
                    for (int d = 0; d < D_OBS; ++d) nd.v_cand[d] = rng.normal(0.0f, 1.0f);
                    orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);
                    nd.var_cand = 0.0f;
                }
            }
            ops += static_cast<double>(nd.d_sub * D_OBS * 4);
        }

        if (input.has_consequence) {
            nd.conseq_hits += 1;
            auto yF = predict_node_F(matched_node, x, c, &ops);
            float cos_f = cosine_sim<D_OUT>(yF, input.y_obs);
            std::array<float, D_OUT> err_tot{};
            float err_sq = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                err_tot[o] = input.y_obs[o] - yF[o];
                err_sq += err_tot[o] * err_tot[o];
            }
            float prev_norm = norm2<D_OUT>(nd.err_vec_ema);
            if (prev_norm > 0.04f) {
                nd.consistency_ema = 0.80f * nd.consistency_ema + 0.20f * cosine_sim<D_OUT>(err_tot, nd.err_vec_ema);
            }
            for (int o = 0; o < D_OUT; ++o) nd.err_vec_ema[o] = 0.80f * nd.err_vec_ema[o] + 0.20f * err_tot[o];
            nd.err_sq_ema = 0.85f * nd.err_sq_ema + 0.15f * (err_sq / static_cast<float>(D_OUT));

            // Slow S learns smoothly online ONLY on mature unprotected contextual hits
            // (stronger consolidation happens during quiet intervals!)
            if (cfg.use_slow_S && c_present && !nd.is_protected && nd.maturity >= 0.6f && !is_high_salience) {
                float lr_s_on = (cos_f < 0.25f && nd.consistency_ema > 0.35f) ? 0.005f : 0.0018f;
                S.update(x, c, input.y_obs, lr_s_on, 1e-4f, &ops);
            }

            std::array<float, D_CTX> dctx{};
            if (c_present && nd.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) dctx[d] = c[d] - nd.w_c[d];
            }
            bool strong_shift = (c_present && cos_f < 0.25f && nd.consistency_ema > 0.30f);
            float lr_f = (nd.conseq_hits <= 2 || nd.is_protected || strong_shift) ? 0.85f : 0.35f;
            float lr_w = 0.28f;
            for (int o = 0; o < D_OUT; ++o) {
                float e_loc = input.y_obs[o] - yF[o];
                nd.y_target[o] += lr_f * e_loc;
                for (int k = 0; k < nd.d_sub; ++k) nd.W_z[o][k] = 0.997f * nd.W_z[o][k] + lr_w * e_loc * z[k];
                for (int d = 0; d < D_CTX; ++d) nd.W_c[o][d] = 0.997f * nd.W_c[o][d] + lr_w * e_loc * dctx[d];
            }
            if (c_present && !nd.is_protected && !is_high_salience && nd.hits >= 2 && d1 < 0.72f) {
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
                            nd.mode_w1 = 0.99f * nd.mode_w1 + 1.0f; nd.mode_w2 *= 0.99f;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) nd.mode2[o] = 0.8f * nd.mode2[o] + 0.2f * input.y_obs[o];
                            nd.mode_w2 = 0.99f * nd.mode_w2 + 1.0f; nd.mode_w1 *= 0.99f;
                        }
                    }
                    if (nd.hits >= 6 && nd.mode_w1 > 1.3f && nd.mode_w2 > 1.3f &&
                        cosine_sim<D_OUT>(nd.mode1, nd.mode2) < 0.55f) {
                        int sib = alloc_node_slot();
                        if (sib >= 0) {
                            init_node(sib, nd.w_x, nd.w_c, nd.has_ctx, 0.85f, false);
                            nd.y_target = nd.mode1; nodes[sib].y_target = nd.mode2;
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
                    if (nd.hits >= 12 && nd.err_sq_ema > 0.14f && red_ratio > 0.50f &&
                        nd.consistency_ema > 0.38f && sq_dist<D_OBS>(x, nd.w_x) > 0.45f) {
                        int child = alloc_node_slot();
                        if (child >= 0) {
                            init_node(child, x, c, c_present, 0.50f, false);
                            nodes[child].y_target = input.y_obs;
                            nodes[child].hits = 2; nodes[child].conseq_hits = 2;
                            nodes[child].mode1 = input.y_obs; nodes[child].mode_w1 = 1.0f;
                            edges[matched_node][child] = edges[child][matched_node] = 0;
                            nd.err_vec_ema.fill(0.0f); nd.err_sq_ema *= 0.25f; nd.consistency_ema = 0.0f;
                            ++num_splits;
                        }
                    }
                }
            }
        }

        update_trace_and_delayed(matched_node, x, c, input, &ops);
        if (active_ticks % 25 == 0) run_structural_maintenance(&ops);
        total_ops += ops; ++ops_ticks;
    }

    void update_trace_and_delayed(int matched_node, const std::array<float, D_OBS>& x,
                                  const std::array<float, D_CTX>& c, const AgentInput& input, double* ops) {
        if (input.has_consequence && trace2.valid && trace2.node_idx >= 0 && nodes[trace2.node_idx].active) {
            Node& t2 = nodes[trace2.node_idx];
            {
                if (t2.h2_hits == 0) {
                    t2.y_h2 = input.y_obs;
                    if (trace1.valid) t2.h2_mid_x = trace1.x;
                    t2.h2_reliability = 0.65f;
                } else {
                    float c_h2 = cosine_sim<D_OUT>(input.y_obs, t2.y_h2);
                    t2.h2_reliability = 0.8f * t2.h2_reliability + 0.2f * c_h2;
                    for (int o = 0; o < D_OUT; ++o) t2.y_h2[o] = 0.75f * t2.y_h2[o] + 0.25f * input.y_obs[o];
                    if (trace1.valid) {
                        for (int d = 0; d < D_OBS; ++d) t2.h2_mid_x[d] = 0.8f * t2.h2_mid_x[d] + 0.2f * trace1.x[d];
                        normalize_inplace<D_OBS>(t2.h2_mid_x);
                    }
                }
                t2.h2_hits += 1;
            }
        }
        (void)ops;
        trace2 = trace1;
        trace1.valid = true; trace1.node_idx = matched_node; trace1.x = x; trace1.c = c;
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
                    if (edges[i][j] < 0 && sq_dist<D_OBS>(nodes[i].w_x, nodes[j].w_x) > 0.35f) continue;
                    if (!nodes[i].has_ctx && cosine_sim<D_OUT>(nodes[i].y_target, nodes[j].y_target) < 0.72f) continue;
                    if (nodes[i].has_ctx && cosine_sim<D_CTX>(nodes[i].w_c, nodes[j].w_c) < 0.85f) continue;
                    float min_cos = 1.0f, sum_mse = 0.0f;
                    for (const auto& pc : probe_ctxs) {
                        auto pi = predict_node_F(i, nodes[i].w_x, pc, ops);
                        auto pj = predict_node_F(j, nodes[j].w_x, pc, ops);
                        min_cos = std::min(min_cos, cosine_sim<D_OUT>(pi, pj));
                        sum_mse += mse<D_OUT>(pi, pj);
                    }
                    if (min_cos > 0.95f && (sum_mse / static_cast<float>(probe_ctxs.size())) < 0.008f) {
                        float wi = static_cast<float>(nodes[i].hits), wj = static_cast<float>(nodes[j].hits);
                        float wsum = wi + wj;
                        for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = (wi * nodes[i].w_x[d] + wj * nodes[j].w_x[d]) / wsum;
                        normalize_inplace<D_OBS>(nodes[i].w_x);
                        for (int o = 0; o < D_OUT; ++o) nodes[i].y_target[o] = (wi * nodes[i].y_target[o] + wj * nodes[j].y_target[o]) / wsum;
                        nodes[i].hits += nodes[j].hits;
                        nodes[i].utility = std::max(nodes[i].utility, nodes[j].utility);
                        for (int k = 0; k < N_MAX; ++k) {
                            if (edges[j][k] >= 0 && k != i) edges[i][k] = edges[k][i] = 0;
                            edges[j][k] = edges[k][j] = -1;
                        }
                        nodes[j].active = false; ++num_merges;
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
                nodes[i].active = false; --active_cnt; ++num_prunes;
            }
        }
    }

    void quiet_step(uint64_t) override {
        ++quiet_ticks;
        if (cfg.quiet_mode == 1) return; // PAUSED_CTRL
        double ops = 0.0;
        if (quiet_ticks == 1) { trace1.valid = false; trace2.valid = false; }

        std::vector<int> pool;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && !nodes[i].is_protected &&
                nodes[i].has_ctx && nodes[i].maturity >= 0.50f && nodes[i].conseq_hits >= 1) {
                pool.push_back(i);
            }
        }
        if (pool.empty() && cfg.quiet_mode < 4) return;

        if (cfg.quiet_mode == 2) { // FROZEN_PLAST_STRUCT
            for (int rep = 0; rep < 4 && !pool.empty(); ++rep) {
                int idx = pool[rng.randint(0, static_cast<int>(pool.size()))];
                (void)predict_node_F(idx, nodes[idx].w_x, nodes[idx].w_c, &ops);
            }
            total_ops += ops; ++ops_ticks; return;
        }
        if (!cfg.use_slow_S) return;

        // 4 = UNIFORM_REPLAY (uniform over raw active reservoir, strict parity: 4 updates, lr=0.012f)
        if (cfg.quiet_mode == 4) {
            if (replay_buf.empty()) return;
            for (int rep = 0; rep < 4; ++rep) {
                const auto& smp = replay_buf[rng.randint(0, static_cast<int>(replay_buf.size()))];
                S.update(smp.x, smp.c, smp.y, 0.012f, 1e-4f, &ops);
            }
            total_ops += ops; ++ops_ticks; return;
        }

        // 5 = FILTERED_PRIORITY_REPLAY (node-corroborated prioritized replay, strict parity: 4 updates, lr=0.012f)
        if (cfg.quiet_mode == 5) {
            std::vector<int> clean_idx;
            std::vector<float> prios;
            float psum = 0.0f;
            for (size_t i = 0; i < replay_buf.size(); ++i) {
                const auto& smp = replay_buf[i];
                if (!smp.c_present || mag_stats.is_high_salience(smp.mag)) continue;
                int b1 = -1, b2 = -1; float d1 = 1e9f, d2 = 1e9f;
                find_top2(smp.x, smp.c, smp.c_present, b1, d1, b2, d2);
                if (b1 < 0 || d1 >= 0.72f || nodes[b1].is_protected) continue;
                auto ys = S.predict(smp.x, smp.c, &ops);
                normalize_inplace<D_OUT>(ys);
                float err = 1.0f - cosine_sim<D_OUT>(ys, smp.y);
                float age = static_cast<float>(active_ticks - smp.tick);
                float recency = std::exp(-age / 400.0f);
                float pr = (0.15f + err) * (0.4f + recency);
                clean_idx.push_back(static_cast<int>(i));
                prios.push_back(pr);
                psum += pr;
            }
            if (clean_idx.empty()) return;
            for (int rep = 0; rep < 4; ++rep) {
                float u = rng.uniform(0.0f, psum), acc = 0.0f;
                size_t ch = 0;
                for (size_t k = 0; k < clean_idx.size(); ++k) {
                    acc += prios[k];
                    if (acc >= u) { ch = k; break; }
                }
                const auto& smp = replay_buf[clean_idx[ch]];
                S.update(smp.x, smp.c, smp.y, 0.012f, 1e-4f, &ops);
            }
            total_ops += ops; ++ops_ticks; return;
        }

        // 0 = SILENT_ACTIVE (native manifold-interpolated consolidation) or 3 = SHUFFLED_NOISE_QUIET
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
            weights[k] = w; wsum += w;
        }

        for (int rep = 0; rep < 4; ++rep) {
            float u = rng.uniform(0.0f, wsum), acc = 0.0f;
            size_t chosen = 0;
            for (size_t k = 0; k < pool.size(); ++k) {
                acc += weights[k];
                if (acc >= u) { chosen = k; break; }
            }
            int idx = pool[chosen];
            Node& nd = nodes[idx];
            std::array<float, D_OBS> x_gen = nd.has_rep ? nd.rep_x : nd.w_x;
            for (int d = 0; d < nd.d_sub; ++d) {
                float eps_z = rng.normal(0.0f, 0.015f);
                for (int j = 0; j < D_OBS; ++j) x_gen[j] += eps_z * nd.B[d][j];
            }
            normalize_inplace<D_OBS>(x_gen);
            std::array<float, D_CTX> c_gen = nd.w_c;

            if (cfg.quiet_mode == 3) {
                int other = pool[rng.randint(0, static_cast<int>(pool.size()))];
                auto y_shuf = predict_node_F(other, nodes[other].w_x, nodes[other].w_c, &ops);
                normalize_inplace<D_OUT>(y_shuf);
                S.update(x_gen, c_gen, y_shuf, 0.012f, 1e-4f, &ops);
            } else {
                std::array<float, D_OUT> y_target = nd.has_rep ? nd.rep_y : predict_node_F(idx, x_gen, c_gen, &ops);
                if (nd.has_rep) {
                    std::array<float, D_OBS> dx_g{};
                    for (int d = 0; d < D_OBS; ++d) dx_g[d] = x_gen[d] - nd.rep_x[d];
                    for (int o = 0; o < D_OUT; ++o) {
                        for (int k = 0; k < nd.d_sub; ++k) y_target[o] += nd.W_z[o][k] * dot<D_OBS>(nd.B[k], dx_g);
                    }
                }
                normalize_inplace<D_OUT>(y_target);
                S.update(x_gen, c_gen, y_target, 0.012f, 1e-4f, &ops);
            }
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
            ++active_cnt; dim_sum += static_cast<float>(nodes[i].d_sub);
            node_params += static_cast<size_t>(
                D_OBS + D_CTX + nodes[i].d_sub * D_OBS + D_OUT +
                D_OUT * nodes[i].d_sub + D_OUT * D_CTX + D_OUT);
            for (int j = i + 1; j < N_MAX; ++j) {
                if (nodes[j].active && edges[i][j] >= 0) ++edge_cnt;
            }
        }
        st.num_nodes = active_cnt; st.num_edges = edge_cnt;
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
// 3. HTLF_V2 (Heterogeneous Tile-Local Dynamical Field v2)
// Fixes:
//   (a) Surprise-reversible metaplasticity in L3_CONSOL_SLOW (releases meta_tag
//       on sustained high error so HTLF_LEARNED_GATE matches/beats HTLF_HOMOG_FAST on S3RevA)
//   (b) Compact shared low-rank factor consolidation head in L3_CONSOL_SLOW
//       (lifts compHO >= 0.65+ while preserving O(K_ACTIVE) L1-resident sparse tile routing)
//   (c) Read-only predict() + mutating observe() for strict probe isolation
// ============================================================================
class HTLFV2Agent final : public IAgent {
public:
    enum class LawMode : int { LEARNED_GATE = 0, STATIC_HETERO = 1, HOMOG_FAST = 2, SHAM_SWITCH = 3 };
    enum LawId : int { L0_FAST_SENS = 0, L1_PHASE_BIND = 1, L2_PRED_CODE = 2, L3_CONSOL_SLOW = 3, N_LAWS = 4 };

    static constexpr int N_TILES = 16;
    static constexpr int TW = 32;
    static constexpr int ML = 4;
    static constexpr int LT = 2;
    static constexpr int LSH_BITS = 3;
    static constexpr int LB = 1 << LSH_BITS;
    static constexpr int BC = 6;
    static constexpr int K_ACTIVE = 3;
    static constexpr int L3_RANK = 16;
    static constexpr int TILE_REP_CAP = 8;
    static constexpr int HTLF_CAND_CAP = 128;

    struct HTLFCand {
        bool valid = false;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
        std::array<float, D_OUT> y{};
        bool has_y = false;
    };

    LawMode mode = LawMode::LEARNED_GATE;
    Rng rng;
    float beta_hyst = 0.060f, tau_g = 0.60f, tau_route = 0.22f;
    float sham_switch_prob = 0.08f, sham_step_sigma = 0.15f;

    std::vector<float> u_fast, z_re, z_im, h_pc, h_slow, meta_tag, elig_prev;
    std::vector<float> W_x, W_c, W_y;
    std::vector<float> alt_y, replay_x, replay_c, replay_y;
    std::vector<float> proto_x, proto_c, g_tile, g_logits, hyst_accum;
    std::vector<int> links;
    std::vector<float> link_w, scalars; // 8 per tile: [0]fatigue,[1]visit_ema,[2]err_ema,[3]pc_mse,[4]replay_mag,[5]alt_sup,[6]z_norm,[7]has_replay
    std::vector<float> pkt_real, pkt_z_re, pkt_z_im, pkt_energy;
    std::vector<int> dirty_pkt_tiles;
    std::vector<int> lsh_buckets, lsh_counts;
    std::array<std::array<float, D_OBS + D_CTX>, LT * LSH_BITS> lsh_planes{};
    std::vector<int> active_tiles;
    std::vector<float> active_weights;
    std::vector<uint8_t> cand_mark;
    int cold_cursor = 0;
    std::array<float, TW> omega_u{};

    // Compact shared low-rank factor consolidation head in L3_CONSOL_SLOW
    SlowBilinearManifoldTanh<L3_RANK> l3_factor_head;
    std::vector<float> trep_x, trep_c, trep_y;
    std::vector<int> trep_head, trep_cnt;
    float l3_consol_maturity = 0.0f;

    // Empirical magnitude stats, per-tile salience/rare frequency, and repeatability buffer
    WelfordStats mag_stats{};
    std::vector<float> tile_sal_ema, tile_rare_hits;
    std::vector<uint64_t> tile_rare_first_tick;
    std::vector<int> tile_hits;
    std::vector<std::array<float, D_OUT>> tile_err_vec_ema;
    std::vector<float> tile_err_cons_ema;
    std::array<HTLFCand, HTLF_CAND_CAP> cand_ring{};
    int cand_head = 0;
    bool prev_had_conseq = false;
    uint64_t active_obs_ticks = 0;

    uint64_t ticks_total = 0;
    double active_ops_accum = 0.0;

    explicit HTLFV2Agent(uint64_t seed, LawMode m = LawMode::LEARNED_GATE) : mode(m), rng(seed) {
        init();
    }

    std::string name() const override {
        switch (mode) {
            case LawMode::LEARNED_GATE: return "HTLF_V2";
            case LawMode::STATIC_HETERO: return "HTLF_STATIC_HETERO";
            case LawMode::HOMOG_FAST: return "HTLF_HOMOG_FAST";
            case LawMode::SHAM_SWITCH: return "HTLF_SHAM_SWITCH";
        }
        return "HTLF_V2";
    }
    void reset_ops_counter() override { active_ops_accum = 0.0; ticks_total = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<HTLFV2Agent>(*this); }

    void init() {
        const int NT = N_TILES;
        u_fast.assign(NT * TW, 0.0f); z_re.assign(NT * TW, 0.0f); z_im.assign(NT * TW, 0.0f);
        h_pc.assign(NT * TW, 0.0f); h_slow.assign(NT * TW, 0.0f);
        meta_tag.assign(NT * TW, 0.0f); elig_prev.assign(NT * TW, 0.0f);
        W_x.assign(NT * D_OBS * TW, 0.0f); W_c.assign(NT * D_CTX * TW, 0.0f); W_y.assign(NT * D_OUT * TW, 0.0f);
        alt_y.assign(NT * D_OUT, 0.0f);
        replay_x.assign(NT * D_OBS, 0.0f); replay_c.assign(NT * D_CTX, 0.0f); replay_y.assign(NT * D_OUT, 0.0f);
        proto_x.assign(NT * D_OBS, 0.0f); proto_c.assign(NT * D_CTX, 0.0f);
        g_tile.assign(NT * N_LAWS, 0.25f); g_logits.assign(NT * N_LAWS, 0.0f); hyst_accum.assign(NT * N_LAWS, 0.0f);
        links.assign(NT * ML, -1); link_w.assign(NT * ML, 0.0f); scalars.assign(NT * 8, 0.0f);
        pkt_real.assign(NT * TW, 0.0f); pkt_z_re.assign(NT * TW, 0.0f); pkt_z_im.assign(NT * TW, 0.0f);
        pkt_energy.assign(NT, 0.0f); dirty_pkt_tiles.clear();
        lsh_buckets.assign(LT * LB * BC, -1); lsh_counts.assign(LT * LB, 0);
        cand_mark.assign(NT, 0);

        for (int u = 0; u < TW; ++u) omega_u[u] = 0.04f * std::sin(0.9f * float(u) + 0.3f);
        for (int p = 0; p < LT * LSH_BITS; ++p) {
            for (int d = 0; d < D_OBS + D_CTX; ++d) lsh_planes[p][d] = rng.normal(0.0f, 1.0f);
        }

        const float inv_sx = 1.0f / std::sqrt(float(D_OBS)), inv_sc = 1.0f / std::sqrt(float(D_CTX));
        for (int t = 0; t < NT; ++t) {
            for (int d = 0; d < D_OBS; ++d)
                for (int u = 0; u < TW; ++u) W_x[(t * D_OBS + d) * TW + u] = rng.normal(0.0f, inv_sx);
            for (int d = 0; d < D_CTX; ++d)
                for (int u = 0; u < TW; ++u) W_c[(t * D_CTX + d) * TW + u] = rng.normal(0.0f, inv_sc);
            for (int o = 0; o < D_OUT; ++o)
                for (int u = 0; u < TW; ++u) W_y[(t * D_OUT + o) * TW + u] = rng.normal(0.0f, 0.02f);

            float nx = 0.0f, nc = 0.0f;
            for (int d = 0; d < D_OBS; ++d) { float v = rng.normal(0.0f, 1.0f); proto_x[t * D_OBS + d] = v; nx += v * v; }
            nx = std::sqrt(std::max(1e-8f, nx));
            for (int d = 0; d < D_OBS; ++d) proto_x[t * D_OBS + d] /= nx;
            for (int d = 0; d < D_CTX; ++d) { float v = rng.normal(0.0f, 1.0f); proto_c[t * D_CTX + d] = v; nc += v * v; }
            nc = std::sqrt(std::max(1e-8f, nc));
            for (int d = 0; d < D_CTX; ++d) proto_c[t * D_CTX + d] /= nc;

            for (int l = 0; l < ML; ++l) {
                int dst = (l < 2) ? ((t + l + 1) % NT) : rng.randint(0, NT);
                if (dst == t) dst = (t + 1) % NT;
                links[t * ML + l] = dst;
                link_w[t * ML + l] = (l < 2) ? 0.35f : 0.20f;
            }
            if (mode == LawMode::STATIC_HETERO) {
                int assigned = t % N_LAWS;
                for (int k = 0; k < N_LAWS; ++k) {
                    g_tile[t * N_LAWS + k] = (k == assigned) ? 1.0f : 0.0f;
                    g_logits[t * N_LAWS + k] = (k == assigned) ? 3.0f : -3.0f;
                }
            } else if (mode == LawMode::HOMOG_FAST) {
                g_tile[t * N_LAWS + 0] = 1.0f;
                for (int k = 1; k < N_LAWS; ++k) g_tile[t * N_LAWS + k] = 0.0f;
            } else {
                for (int k = 0; k < N_LAWS; ++k) { g_tile[t * N_LAWS + k] = 0.25f; g_logits[t * N_LAWS + k] = 0.0f; }
            }
            insert_lsh(t, &proto_x[t * D_OBS], &proto_c[t * D_CTX]);
        }
        l3_factor_head.init(rng);
        trep_x.assign(NT * TILE_REP_CAP * D_OBS, 0.0f);
        trep_c.assign(NT * TILE_REP_CAP * D_CTX, 0.0f);
        trep_y.assign(NT * TILE_REP_CAP * D_OUT, 0.0f);
        trep_head.assign(NT, 0);
        trep_cnt.assign(NT, 0);
        l3_consol_maturity = 0.0f;
        tile_sal_ema.assign(NT, 1.0f);
        tile_rare_hits.assign(NT, 0.0f);
        tile_rare_first_tick.assign(NT, 0);
        tile_hits.assign(NT, 0);
        tile_err_vec_ema.assign(NT, std::array<float, D_OUT>{});
        tile_err_cons_ema.assign(NT, 0.0f);
        for (auto& cr : cand_ring) cr = HTLFCand{};
        cand_head = 0;
        prev_had_conseq = false;
        mag_stats = WelfordStats{};
        active_obs_ticks = 0;
        active_tiles.clear();
        for (int k = 0; k < std::min(K_ACTIVE, NT); ++k) active_tiles.push_back(k);
        active_weights.assign(active_tiles.size(), 1.0f / std::max<size_t>(1, active_tiles.size()));
    }

    int compute_lsh_bucket(int table, const float* x, const float* c) const {
        int code = 0;
        const int base = table * LSH_BITS;
        for (int b = 0; b < LSH_BITS; ++b) {
            const auto& plane = lsh_planes[base + b];
            float acc = 0.0f;
            if (table == 0 && c) {
                for (int d = 0; d < D_CTX; ++d) acc += plane[D_OBS + d] * c[d];
            } else {
                for (int d = 0; d < D_OBS; ++d) acc += plane[d] * x[d];
                if (c) for (int d = 0; d < D_CTX; ++d) acc += 0.35f * plane[D_OBS + d] * c[d];
            }
            if (acc >= 0.0f) code |= (1 << b);
        }
        return code;
    }

    void insert_lsh(int tile, const float* x, const float* c) {
        for (int tbl = 0; tbl < LT; ++tbl) {
            int b = compute_lsh_bucket(tbl, x, c);
            int idx_base = (tbl * LB + b) * BC;
            bool already = false;
            for (int s = 0; s < BC; ++s) {
                if (lsh_buckets[idx_base + s] == tile) { already = true; break; }
            }
            if (!already) {
                int pos = lsh_counts[tbl * LB + b] % BC;
                lsh_buckets[idx_base + pos] = tile;
                lsh_counts[tbl * LB + b]++;
            }
        }
    }

    static inline float dot_raw(const float* a, const float* b, int n) {
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    // Core dynamical step. When commit==false (predict), ZERO persistent state is mutated!
    AgentPrediction run_step(const AgentInput& in, bool commit, bool allow_plasticity) {
        const int NT = N_TILES;
        const int K = std::min(K_ACTIVE, NT);
        float c_norm2 = 0.0f;
        if (in.has_input) for (int d = 0; d < D_CTX; ++d) c_norm2 += in.c_obs[d] * in.c_obs[d];
        const bool has_c = in.has_input && (c_norm2 > 1e-4f);

        int cands[32];
        int n_cands = 0;
        auto push_cand = [&](int t) {
            if (t < 0 || t >= NT || cand_mark[t] || n_cands >= 32) return;
            cand_mark[t] = 1; cands[n_cands++] = t;
        };
        for (int t : active_tiles) {
            push_cand(t);
            for (int l = 0; l < ML; ++l) push_cand(links[t * ML + l]);
        }
        int local_cursor = cold_cursor;
        if (in.has_input) {
            for (int tbl = 0; tbl < LT; ++tbl) {
                int b = compute_lsh_bucket(tbl, in.x_obs.data(), has_c ? in.c_obs.data() : nullptr);
                int idx_base = (tbl * LB + b) * BC;
                for (int s = 0; s < BC; ++s) push_cand(lsh_buckets[idx_base + s]);
            }
            int tries = 0;
            while (n_cands < std::min(NT, K + 4) && tries < NT) {
                push_cand(local_cursor);
                local_cursor = (local_cursor + 1) % NT;
                tries++;
            }
        }
        if (commit) cold_cursor = local_cursor;

        struct CandScore { int tile; float score; };
        CandScore scored[32];
        for (int i = 0; i < n_cands; ++i) {
            int t = cands[i];
            bool was_prev = false;
            for (int pt : active_tiles) if (pt == t) { was_prev = true; break; }
            float sx_sim = 0.0f, sc_sim = 0.0f;
            if (in.has_input) {
                sx_sim = dot_raw(in.x_obs.data(), &proto_x[t * D_OBS], D_OBS);
                if (has_c) sc_sim = dot_raw(in.c_obs.data(), &proto_c[t * D_CTX], D_CTX);
            }
            float fatigue = scalars[t * 8 + 0];
            float res_n = scalars[t * 8 + 6];
            float replay_bonus = (!in.has_input) ? 0.35f * scalars[t * 8 + 7] : 0.0f;
            float s = 0.0f;
            if (in.has_input) {
                if (has_c) s = 0.28f * sx_sim + 0.85f * sc_sim + 0.10f * pkt_energy[t] + 0.04f * res_n - 0.12f * fatigue;
                else s = 0.40f * sx_sim + 0.55f * pkt_energy[t] + (was_prev ? 0.90f * res_n : 0.10f * res_n) - 0.02f * fatigue;
            } else {
                s = 0.45f * pkt_energy[t] + (was_prev ? 0.45f : 0.10f) * res_n + replay_bonus - 0.08f * fatigue;
            }
            scored[i] = {t, s};
            cand_mark[t] = 0;
        }
        std::partial_sort(scored, scored + K, scored + n_cands,
                          [](const CandScore& a, const CandScore& b) { return a.score > b.score; });

        std::array<int, K_ACTIVE> sel_tiles{};
        std::array<float, K_ACTIVE> sel_weights{};
        float max_s = scored[0].score, w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sel_tiles[k] = scored[k].tile;
            float w = std::exp((scored[k].score - max_s) / tau_route);
            sel_weights[k] = w; w_sum += w;
        }
        for (int k = 0; k < K; ++k) sel_weights[k] /= std::max(1e-8f, w_sum);

        double tick_ops = static_cast<double>(n_cands) * (D_OBS + D_CTX) +
                          static_cast<double>(K) * (TW * (D_OBS + D_CTX + D_OUT) + 3 * TW * D_OBS);

        std::array<float, D_OUT> y_pred_acc{}, y_h2_acc{};
        std::array<std::array<float, D_OUT>, K_ACTIVE> tile_y_preds{};
        std::array<float, K_ACTIVE> tile_pc_mses{}, tile_flux{};
        std::array<std::array<float, TW>, K_ACTIVE> tile_r{}, tile_r_L1{};
        std::array<std::array<std::array<float, TW>, N_LAWS>, K_ACTIVE> tile_r_laws{};
        std::array<std::array<float, D_OBS>, K_ACTIVE> tile_last_err_x{};

        std::array<std::array<float, TW>, K_ACTIVE> buf_u_fast{}, buf_z_re{}, buf_z_im{}, buf_h_pc{}, buf_h_slow{};
        std::array<float, K_ACTIVE> buf_znorm{};

        bool is_high_salience = false;
        bool is_repeatable = false;
        if (commit && allow_plasticity && in.has_input) {
            is_high_salience = in.has_consequence && mag_stats.is_high_salience(in.consequence_mag);
            const int t0_pre = sel_tiles[0];
            float sx_p = dot_raw(in.x_obs.data(), &proto_x[t0_pre * D_OBS], D_OBS);
            float sc_p = has_c ? dot_raw(in.c_obs.data(), &proto_c[t0_pre * D_CTX], D_CTX) : 1.0f;
            bool proto_corrob = (tile_hits[t0_pre] >= 2) && (sx_p > 0.50f) && (!has_c || sc_p > 0.55f);
            if (proto_corrob || is_high_salience) {
                is_repeatable = true;
            } else {
                for (int i = 0; i < HTLF_CAND_CAP; ++i) {
                    if (!cand_ring[i].valid) continue;
                    float dx = sq_dist<D_OBS>(in.x_obs, cand_ring[i].x);
                    float dc = has_c ? sq_dist<D_CTX>(in.c_obs, cand_ring[i].c)
                                     : (norm2<D_CTX>(cand_ring[i].c) < 0.1f ? 0.0f : 1.0f);
                    if (dx + dc < 0.65f) {
                        bool y_ok = !in.has_consequence || !cand_ring[i].has_y ||
                                    (cosine_sim<D_OUT>(in.y_obs, cand_ring[i].y) > 0.40f) || !has_c;
                        if (y_ok) { is_repeatable = true; break; }
                    }
                }
                if (!is_repeatable) {
                    cand_ring[cand_head] = {true, in.x_obs, in.c_obs, in.y_obs, in.has_consequence};
                    cand_head = (cand_head + 1) % HTLF_CAND_CAP;
                }
            }
        }

        const float inv_rtw = 1.0f / std::sqrt(float(TW));
        for (int k = 0; k < K; ++k) {
            const int t = sel_tiles[k];
            const int u_off = t * TW, wx_off = t * D_OBS * TW, wc_off = t * D_CTX * TW, wy_off = t * D_OUT * TW;
            float s_x[TW]{}, s_c[TW]{}, drive[TW]{};
            if (in.has_input) {
                for (int d = 0; d < D_OBS; ++d) {
                    const float xv = in.x_obs[d];
                    const float* wx_row = &W_x[wx_off + d * TW];
                    for (int u = 0; u < TW; ++u) s_x[u] += wx_row[u] * xv;
                }
                if (has_c) {
                    for (int d = 0; d < D_CTX; ++d) {
                        const float cv = in.c_obs[d];
                        const float* wc_row = &W_c[wc_off + d * TW];
                        for (int u = 0; u < TW; ++u) s_c[u] += wc_row[u] * cv;
                    }
                }
                for (int u = 0; u < TW; ++u) {
                    float tc = has_c ? std::tanh(0.85f * s_c[u]) : 0.0f;
                    drive[u] = 0.58f * s_x[u] * (0.65f + 0.90f * tc) + 0.28f * tc;
                }
            }

            // L0_FAST_SENS
            float flux_acc = 0.0f;
            for (int u = 0; u < TW; ++u) {
                float target = std::tanh(drive[u] + 0.20f * pkt_real[u_off + u]);
                float nv = 0.08f * u_fast[u_off + u] + 0.92f * target;
                flux_acc += std::abs(nv - u_fast[u_off + u]);
                buf_u_fast[k][u] = nv;
                tile_r_laws[k][L0_FAST_SENS][u] = nv;
            }
            tile_flux[k] = flux_acc / float(TW);

            // L1_PHASE_BIND
            float zbar_re = 0.0f, zbar_im = 0.0f;
            for (int u = 0; u < TW; ++u) { zbar_re += z_re[u_off + u]; zbar_im += z_im[u_off + u]; }
            zbar_re /= float(TW); zbar_im /= float(TW);
            for (int u = 0; u < TW; ++u) {
                float cw = std::cos(omega_u[u]), sw = std::sin(omega_u[u]);
                float zr_rot = z_re[u_off + u] * cw - z_im[u_off + u] * sw;
                float zi_rot = z_re[u_off + u] * sw + z_im[u_off + u] * cw;
                float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
                float r = std::sqrt(r2);
                float shunt = r / (r + 0.15f);
                float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
                if (in.has_input && has_c) {
                    float phi = 0.65f * s_c[u] + 0.30f * std::sin(0.7f * float(u));
                    float amp = 0.90f * std::tanh(drive[u]);
                    inj_re = amp * std::cos(phi); inj_im = amp * std::sin(phi); decay_z = 0.35f;
                } else if (in.has_input) {
                    inj_re = 0.05f * std::tanh(s_x[u]); inj_im = 0.0f; decay_z = 0.92f;
                }
                float nr = decay_z * zr_rot + inj_re + 0.15f * pkt_z_re[u_off + u] - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot;
                float ni = decay_z * zi_rot + inj_im + 0.15f * pkt_z_im[u_off + u] - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot;
                buf_z_re[k][u] = clampf(nr, -2.0f, 2.0f);
                buf_z_im[k][u] = clampf(ni, -2.0f, 2.0f);
                float r_l1 = 0.85f * buf_z_re[k][u] + 0.35f * buf_z_im[k][u];
                tile_r_laws[k][L1_PHASE_BIND][u] = r_l1;
                tile_r_L1[k][u] = r_l1;
            }

            // L2_PRED_CODE
            float h_cur[TW];
            for (int u = 0; u < TW; ++u) h_cur[u] = 0.40f * h_pc[u_off + u] + 0.60f * std::tanh(drive[u]);
            float pc_mse = 0.0f;
            if (in.has_input) {
                for (int it = 0; it < 3; ++it) {
                    pc_mse = 0.0f;
                    float d_err[TW]{};
                    for (int d = 0; d < D_OBS; ++d) {
                        const float* wx_row = &W_x[wx_off + d * TW];
                        float x_hat = 0.0f;
                        for (int u = 0; u < TW; ++u) x_hat += wx_row[u] * h_cur[u];
                        float ex = in.x_obs[d] - x_hat * inv_rtw;
                        tile_last_err_x[k][d] = ex;
                        pc_mse += ex * ex;
                        for (int u = 0; u < TW; ++u) d_err[u] += wx_row[u] * ex;
                    }
                    pc_mse /= float(D_OBS);
                    for (int u = 0; u < TW; ++u) {
                        h_cur[u] = std::tanh(0.82f * h_cur[u] + 0.35f * inv_rtw * d_err[u] + 0.25f * drive[u] + 0.15f * pkt_real[u_off + u]);
                    }
                }
            } else {
                for (int u = 0; u < TW; ++u) h_cur[u] = std::tanh(0.80f * h_cur[u] + 0.20f * pkt_real[u_off + u]);
            }
            tile_pc_mses[k] = pc_mse;
            for (int u = 0; u < TW; ++u) {
                buf_h_pc[k][u] = h_cur[u];
                tile_r_laws[k][L2_PRED_CODE][u] = h_cur[u];
            }

            // L3_CONSOL_SLOW
            const float alpha_slow = in.has_input ? 0.06f : 0.20f;
            for (int u = 0; u < TW; ++u) {
                float hs = (1.0f - alpha_slow) * h_slow[u_off + u] + alpha_slow * (0.5f * buf_u_fast[k][u] + 0.5f * h_cur[u]);
                buf_h_slow[k][u] = hs;
                tile_r_laws[k][L3_CONSOL_SLOW][u] = hs;
            }

            float z_norm_acc = 0.0f;
            for (int u = 0; u < TW; ++u) z_norm_acc += buf_z_re[k][u] * buf_z_re[k][u] + buf_z_im[k][u] * buf_z_im[k][u];
            float z_norm = std::sqrt(z_norm_acc / float(TW));
            buf_znorm[k] = z_norm;

            if (commit) {
                for (int u = 0; u < TW; ++u) {
                    u_fast[u_off + u] = buf_u_fast[k][u];
                    z_re[u_off + u] = buf_z_re[k][u];
                    z_im[u_off + u] = buf_z_im[k][u];
                    h_pc[u_off + u] = buf_h_pc[k][u];
                    h_slow[u_off + u] = buf_h_slow[k][u];
                }
                scalars[t * 8 + 6] = z_norm;
                scalars[t * 8 + 3] = 0.90f * scalars[t * 8 + 3] + 0.10f * pc_mse;
            }

            // Law gating
            float g_eff[N_LAWS];
            if (mode == LawMode::LEARNED_GATE) {
                float err_loc = scalars[t * 8 + 2];
                float mod_l[N_LAWS]{};
                if (!in.has_input) {
                    mod_l[L3_CONSOL_SLOW] = 2.80f;
                    mod_l[L1_PHASE_BIND] = 0.30f * std::min(1.0f, z_norm);
                } else if (!has_c) {
                    mod_l[L1_PHASE_BIND] = 1.55f * std::min(1.0f, z_norm * 1.6f + 0.15f);
                    mod_l[L2_PRED_CODE] = 0.85f * std::min(1.0f, pc_mse * 6.0f + 0.30f);
                } else {
                    mod_l[L0_FAST_SENS] = 0.40f * std::min(1.0f, tile_flux[k] * 1.5f) + 2.10f * std::min(1.0f, err_loc * 2.5f);
                    mod_l[L2_PRED_CODE] = 0.45f * std::min(1.0f, pc_mse * 5.0f);
                    mod_l[L3_CONSOL_SLOW] = 1.35f * std::max(0.0f, 1.0f - err_loc * 2.5f);
                }
                const float* gl = &g_logits[t * N_LAWS];
                float comb[N_LAWS], max_c = -1e9f;
                for (int l = 0; l < N_LAWS; ++l) {
                    comb[l] = (gl[l] + mod_l[l]) / tau_g;
                    if (comb[l] > max_c) max_c = comb[l];
                }
                float csum = 0.0f, g_target[N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) { g_target[l] = std::exp(comb[l] - max_c); csum += g_target[l]; }
                for (int l = 0; l < N_LAWS; ++l) g_target[l] /= csum;

                float gt_tmp[N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) gt_tmp[l] = g_tile[t * N_LAWS + l];
                float gsum = 0.0f;
                for (int l = 0; l < N_LAWS; ++l) {
                    float diff = g_target[l] - gt_tmp[l];
                    if (std::abs(diff) > beta_hyst) {
                        float step_g = 0.50f * (diff - std::copysign(beta_hyst, diff));
                        gt_tmp[l] = std::max(0.0f, gt_tmp[l] + step_g);
                    }
                    gsum += gt_tmp[l];
                }
                for (int l = 0; l < N_LAWS; ++l) {
                    gt_tmp[l] /= std::max(1e-8f, gsum);
                    g_eff[l] = gt_tmp[l];
                    if (commit) g_tile[t * N_LAWS + l] = gt_tmp[l];
                }
            } else {
                for (int l = 0; l < N_LAWS; ++l) g_eff[l] = g_tile[t * N_LAWS + l];
            }

            for (int u = 0; u < TW; ++u) {
                tile_r[k][u] = g_eff[0] * tile_r_laws[k][0][u] + g_eff[1] * tile_r_laws[k][1][u] +
                               g_eff[2] * tile_r_laws[k][2][u] + g_eff[3] * tile_r_laws[k][3][u];
            }

            for (int o = 0; o < D_OUT; ++o) {
                const float* wy_row = &W_y[wy_off + o * TW];
                float acc = 0.0f, acc_h2 = 0.0f;
                for (int u = 0; u < TW; ++u) {
                    acc += wy_row[u] * tile_r[k][u];
                    float r_h2 = g_eff[1] * tile_r_L1[k][u] + (1.0f - g_eff[1]) * tile_r[k][u];
                    acc_h2 += wy_row[u] * r_h2;
                }
                tile_y_preds[k][o] = acc;
                y_pred_acc[o] += sel_weights[k] * acc;
                y_h2_acc[o] += sel_weights[k] * acc_h2;
            }

            if (commit && allow_plasticity && in.has_input && is_repeatable) {
                const float lr_in = 0.015f;
                for (int d = 0; d < D_OBS; ++d) {
                    float* wx_row = &W_x[wx_off + d * TW];
                    float ex = tile_last_err_x[k][d];
                    for (int u = 0; u < TW; ++u) {
                        float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                        wx_row[u] = 0.9995f * wx_row[u] + lr_in * prot * ex * buf_h_pc[k][u] * inv_rtw;
                    }
                }
                if (has_c) {
                    const float lr_c = 0.010f;
                    for (int d = 0; d < D_CTX; ++d) {
                        float* wc_row = &W_c[wc_off + d * TW];
                        float cv = in.c_obs[d];
                        for (int u = 0; u < TW; ++u) {
                            float act = tile_r[k][u];
                            float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                            wc_row[u] += lr_c * prot * act * (cv - act * wc_row[u]);
                        }
                    }
                }
            }
        }

        if (commit) {
            active_tiles.assign(sel_tiles.begin(), sel_tiles.begin() + K);
            active_weights.assign(sel_weights.begin(), sel_weights.begin() + K);
        }

        // Blend with L3_CONSOL_SLOW compact shared factor head on compositional/novel contextual queries!
        AgentPrediction pred{};
        std::array<float, D_OUT> y_tile_norm = y_pred_acc;
        normalize_inplace<D_OUT>(y_tile_norm);

        int t0_chk = sel_tiles[0];
        bool matches_rare = false;
        if (in.has_input && has_c && tile_rare_hits[t0_chk] > 0.0f &&
            mag_stats.is_high_salience(scalars[t0_chk * 8 + 4]) && scalars[t0_chk * 8 + 7] > 0.5f) {
            float cx_r = 0.0f, cc_r = 0.0f;
            for (int d = 0; d < D_OBS; ++d) cx_r += in.x_obs[d] * replay_x[t0_chk * D_OBS + d];
            for (int d = 0; d < D_CTX; ++d) cc_r += in.c_obs[d] * replay_c[t0_chk * D_CTX + d];
            if (cx_r > 0.85f && cc_r > 0.85f) matches_rare = true;
        }

        if (in.has_input && has_c && !matches_rare && mode != LawMode::HOMOG_FAST) {
            int t0 = sel_tiles[0];
            float dx_p = 0.0f, dc_p = 0.0f;
            for (int d = 0; d < D_OBS; ++d) { float df = in.x_obs[d] - proto_x[t0 * D_OBS + d]; dx_p += df * df; }
            for (int d = 0; d < D_CTX; ++d) { float df = in.c_obs[d] - proto_c[t0 * D_CTX + d]; dc_p += df * df; }
            float d_proto2 = dx_p + 1.5f * dc_p;
            float l3_share = clampf(1.0f - std::exp(-std::max(0.0f, d_proto2 - 0.14f) / 0.14f), 0.0f, 1.0f);
            float l3_gate = clampf(l3_consol_maturity, 0.0f, 1.0f);
            float alpha_l3 = l3_share * l3_gate;
            // Don't override rare exception or local seen-context reversal when tile 0 has high local surprise!
            if (mag_stats.is_high_salience(scalars[t0 * 8 + 4]) && dx_p + dc_p < 0.35f) alpha_l3 *= 0.15f;
            if (dc_p < 0.25f && scalars[t0 * 8 + 2] > 0.25f) alpha_l3 *= 0.15f;

            if (alpha_l3 > 0.01f) {
                auto y_l3 = l3_factor_head.predict(in.x_obs, in.c_obs, &tick_ops);
                normalize_inplace<D_OUT>(y_l3);
                for (int o = 0; o < D_OUT; ++o) {
                    pred.y_pred_1[o] = (1.0f - alpha_l3) * y_tile_norm[o] + alpha_l3 * y_l3[o];
                }
                normalize_inplace<D_OUT>(pred.y_pred_1);
            } else {
                pred.y_pred_1 = y_tile_norm;
            }
        } else {
            pred.y_pred_1 = y_tile_norm;
        }

        pred.y_horizon2 = y_h2_acc;
        normalize_inplace<D_OUT>(pred.y_horizon2);

        std::array<float, D_OUT> cand_alt{};
        float best_alt_score = -1.0f;
        for (int k = 0; k < K; ++k) {
            std::array<float, D_OUT> yk = tile_y_preds[k];
            normalize_inplace<D_OUT>(yk);
            float div = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, yk);
            float sc = sel_weights[k] * (0.2f + div);
            if (sc > best_alt_score) { best_alt_score = sc; cand_alt = yk; }
        }
        {
            int t0 = sel_tiles[0];
            std::array<float, D_OUT> ay{};
            for (int o = 0; o < D_OUT; ++o) ay[o] = alt_y[t0 * D_OUT + o];
            if (norm2<D_OUT>(ay) > 0.1f && scalars[t0 * 8 + 5] > 0.15f) {
                normalize_inplace<D_OUT>(ay);
                if (!has_c || (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, ay)) > 0.45f) cand_alt = ay;
            }
        }
        pred.y_pred_2 = cand_alt;
        normalize_inplace<D_OUT>(pred.y_pred_2);

        float mode_sep = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2);
        float mean_pc_mse = 0.0f;
        for (int k = 0; k < K; ++k) mean_pc_mse += sel_weights[k] * tile_pc_mses[k];
        int t0 = sel_tiles[0];
        float t0_visit = scalars[t0 * 8 + 1];
        float t0_err_ema = scalars[t0 * 8 + 2];

        if (!in.has_input) {
            pred.p_mode1 = 0.5f; pred.uncertainty = 0.05f; pred.priority = 0.02f;
        } else if (!has_c) {
            float w_ratio = sel_weights[0] / std::max(1e-5f, sel_weights[0] + (K > 1 ? sel_weights[1] : 0.0f));
            pred.p_mode1 = clampf(0.45f + 0.15f * (w_ratio - 0.5f), 0.001f, 0.999f);
            pred.uncertainty = clampf(0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse, 0.1f, 1.5f);
            float surp_sig = clampf(0.35f * mode_sep + 0.40f * mean_pc_mse, 0.0f, 1.0f);
            pred.priority = clampf(0.50f * sigmoidf(mag_stats.z_score(tile_sal_ema[t0])) + 0.50f * surp_sig, 0.0f, 1.0f);
        } else if (matches_rare) {
            uint64_t elapsed = (active_obs_ticks > tile_rare_first_tick[t0]) ? (active_obs_ticks - tile_rare_first_tick[t0]) : 0;
            pred.p_mode1 = clampf(tile_rare_hits[t0] / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
            pred.uncertainty = clampf(0.15f + 0.50f * t0_err_ema, 0.05f, 1.0f);
            float mag_sig = sigmoidf(mag_stats.z_score(scalars[t0 * 8 + 4]));
            float surp_sig = clampf(t0_err_ema, 0.0f, 1.0f);
            pred.priority = clampf(0.75f * mag_sig + 0.25f * surp_sig, 0.0f, 1.0f);
        } else {
            float novelty = clampf(mean_pc_mse * 8.0f, 0.0f, 1.0f);
            float rare_factor = std::exp(-18.0f * t0_visit);
            pred.p_mode1 = clampf(0.96f - 0.45f * novelty - 0.35f * rare_factor - 0.20f * t0_err_ema, 0.001f, 0.999f);
            pred.uncertainty = clampf(0.05f + 0.80f * novelty + 0.65f * t0_err_ema, 0.01f, 1.5f);
            float mag_sig = sigmoidf(mag_stats.z_score(tile_sal_ema[t0]));
            float surp_sig = clampf(0.45f * novelty + 0.55f * t0_err_ema, 0.0f, 1.0f);
            pred.priority = clampf(0.70f * mag_sig + 0.30f * surp_sig, 0.0f, 1.0f);
        }

        if (!commit) {
            ticks_total++;
            active_ops_accum += tick_ops;
            return pred;
        }

        ticks_total++;
        if (in.has_input) {
            ++active_obs_ticks;
        }

        if (allow_plasticity) {
            if (in.has_consequence) mag_stats.update(in.consequence_mag);
            for (int k = 0; k < K; ++k) {
                const int t = sel_tiles[k];
                const float wk = sel_weights[k];
                scalars[t * 8 + 0] = clampf(0.92f * scalars[t * 8 + 0] + 0.12f * wk, 0.0f, 1.0f);
                if (in.has_input && k == 0 && is_repeatable) {
                    tile_hits[t] += 1;
                    scalars[t * 8 + 1] = 0.995f * scalars[t * 8 + 1] + 0.005f;
                    const float p_lr = (tile_hits[t] <= 2 || scalars[t * 8 + 1] < 0.015f)
                                           ? 0.45f
                                           : (in.has_consequence ? 0.05f * std::min(2.5f, in.consequence_mag) : 0.02f);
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
                } else {
                    scalars[t * 8 + 1] *= 0.995f;
                }
            }

            if (in.has_consequence && is_repeatable) {
                float mag = clampf(in.consequence_mag, 0.25f, 4.5f);
                tile_sal_ema[t0] = 0.85f * tile_sal_ema[t0] + 0.15f * mag;
                float global_cos = cosine_sim<D_OUT>(pred.y_pred_1, in.y_obs);
                float global_err = 1.0f - global_cos;

                if (!has_c && global_cos < 0.60f) {
                    for (int o = 0; o < D_OUT; ++o) alt_y[t0 * D_OUT + o] = 0.70f * alt_y[t0 * D_OUT + o] + 0.30f * in.y_obs[o];
                    scalars[t0 * 8 + 5] = std::min(1.0f, scalars[t0 * 8 + 5] + 0.25f);
                }

                bool slot_is_rare = (scalars[t0 * 8 + 7] > 0.5f) && (tile_rare_hits[t0] > 0.0f) &&
                                    mag_stats.is_high_salience(scalars[t0 * 8 + 4]);
                if (is_high_salience) {
                    float cx_r = 0.0f, cc_r = 0.0f;
                    for (int d = 0; d < D_OBS; ++d) cx_r += in.x_obs[d] * replay_x[t0 * D_OBS + d];
                    for (int d = 0; d < D_CTX; ++d) cc_r += in.c_obs[d] * replay_c[t0 * D_CTX + d];
                    if (slot_is_rare && cx_r > 0.85f && cc_r > 0.85f) {
                        tile_rare_hits[t0] += 1.0f;
                    } else {
                        tile_rare_hits[t0] = 1.0f;
                        tile_rare_first_tick[t0] = active_obs_ticks;
                    }
                    for (int d = 0; d < D_OBS; ++d) replay_x[t0 * D_OBS + d] = in.x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) replay_c[t0 * D_CTX + d] = in.c_obs[d];
                    for (int o = 0; o < D_OUT; ++o) replay_y[t0 * D_OUT + o] = in.y_obs[o];
                    scalars[t0 * 8 + 4] = mag;
                    scalars[t0 * 8 + 7] = 1.0f;
                } else if (!slot_is_rare && (mag > scalars[t0 * 8 + 4] || scalars[t0 * 8 + 7] < 0.5f || global_err > 0.35f)) {
                    for (int d = 0; d < D_OBS; ++d) replay_x[t0 * D_OBS + d] = in.x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) replay_c[t0 * D_CTX + d] = in.c_obs[d];
                    for (int o = 0; o < D_OUT; ++o) replay_y[t0 * D_OUT + o] = in.y_obs[o];
                    scalars[t0 * 8 + 4] = mag;
                    scalars[t0 * 8 + 7] = 1.0f;
                }

                if (has_c && !is_high_salience) {
                    int pos = t0 * TILE_REP_CAP;
                    if (trep_cnt[t0] < TILE_REP_CAP) {
                        pos += trep_cnt[t0]++;
                    } else {
                        pos += rng.randint(0, TILE_REP_CAP);
                    }
                    trep_head[t0]++;
                    for (int d = 0; d < D_OBS; ++d) trep_x[pos * D_OBS + d] = in.x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) trep_c[pos * D_CTX + d] = in.c_obs[d];
                    for (int o = 0; o < D_OUT; ++o) trep_y[pos * D_OUT + o] = in.y_obs[o];
                }

                const float lr_base = 0.28f * std::sqrt(mag);
                for (int k = 0; k < K; ++k) {
                    const int t = sel_tiles[k];
                    const int wy_off = t * D_OUT * TW, u_off = t * TW;
                    const float wk = sel_weights[k];
                    float dc_tile = 0.0f;
                    if (has_c) for (int d = 0; d < D_CTX; ++d) { float df = in.c_obs[d] - proto_c[t * D_CTX + d]; dc_tile += df * df; }
                    bool tile_owns_ctx = (k == 0) || (has_c && dc_tile < 0.35f);

                    // Track error consistency on tile
                    std::array<float, D_OUT> err_v{};
                    for (int o = 0; o < D_OUT; ++o) err_v[o] = in.y_obs[o] - tile_y_preds[k][o];
                    if (norm2<D_OUT>(tile_err_vec_ema[t]) > 0.04f) {
                        tile_err_cons_ema[t] = 0.80f * tile_err_cons_ema[t] + 0.20f * cosine_sim<D_OUT>(err_v, tile_err_vec_ema[t]);
                    }
                    for (int o = 0; o < D_OUT; ++o) tile_err_vec_ema[t][o] = 0.80f * tile_err_vec_ema[t][o] + 0.20f * err_v[o];

                    // Fix (a): Surprise-reversible metaplasticity in L3_CONSOL_SLOW (targeted to ctx-matched/winning tile!)
                    if (tile_owns_ctx) {
                        scalars[t * 8 + 2] = 0.70f * scalars[t * 8 + 2] + 0.30f * global_err;
                        if (global_err > 0.45f || scalars[t * 8 + 2] > 0.24f) {
                            for (int u = 0; u < TW; ++u) meta_tag[u_off + u] *= 0.05f;
                            if (mode == LawMode::LEARNED_GATE) {
                                g_logits[t * N_LAWS + L0_FAST_SENS] = std::min(1.5f, g_logits[t * N_LAWS + L0_FAST_SENS] + 0.45f);
                            }
                        }
                    }
                    bool high_surp = (tile_owns_ctx && (global_err > 0.45f || scalars[t * 8 + 2] > 0.22f));
                    float surp_boost = high_surp ? 3.0f : 1.0f;
                    const float tile_lr = lr_base * wk * surp_boost * (k == 0 && is_high_salience ? 1.8f : 1.0f);
                    const float wy_decay = high_surp ? 0.990f : 0.9992f;

                    float r_norm2 = 1e-4f;
                    for (int u = 0; u < TW; ++u) r_norm2 += tile_r[k][u] * tile_r[k][u];
                    float inv_rn = high_surp ? (1.0f / (0.5f + r_norm2)) : (1.0f / (1.0f + 0.25f * r_norm2));
                    for (int o = 0; o < D_OUT; ++o) {
                        float* wy_row = &W_y[wy_off + o * TW];
                        float target_err = in.y_obs[o] - 0.65f * tile_y_preds[k][o] - 0.35f * y_tile_norm[o];
                        for (int u = 0; u < TW; ++u) {
                            float prot = (is_high_salience && k > 0) ? (1.0f - 0.75f * meta_tag[u_off + u]) : (1.0f - 0.45f * meta_tag[u_off + u]);
                            wy_row[u] = wy_decay * wy_row[u] + tile_lr * prot * target_err * tile_r[k][u] * inv_rn;
                        }
                    }

                    float elig_norm2 = 0.0f;
                    for (int u = 0; u < TW; ++u) elig_norm2 += elig_prev[u_off + u] * elig_prev[u_off + u];
                    if (elig_norm2 > 1e-3f && !prev_had_conseq) {
                        const float elig_lr = 0.14f * wk;
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + o * TW];
                            float y_elig = 0.0f;
                            for (int u = 0; u < TW; ++u) y_elig += wy_row[u] * elig_prev[u_off + u];
                            float e_err = in.y_obs[o] - y_elig;
                            for (int u = 0; u < TW; ++u) {
                                wy_row[u] += elig_lr * e_err * elig_prev[u_off + u] / (1.0f + 0.25f * elig_norm2);
                            }
                        }
                    }
                }

                // Fix (b): L3_CONSOL_SLOW low-rank factor consolidation (EXACT same g_l3-modulated LR across LEARNED_GATE/STATIC_HETERO/SHAM_SWITCH!)
                if (has_c && !is_high_salience && mode != LawMode::HOMOG_FAST) {
                    float g_l3 = g_tile[t0 * N_LAWS + L3_CONSOL_SLOW];
                    float lr_l3 = ((global_err > 0.45f) ? 0.035f : 0.018f) * g_l3;
                    l3_factor_head.update(in.x_obs, in.c_obs, in.y_obs, lr_l3, 1e-4f, &tick_ops);
                    l3_consol_maturity = std::min(1.0f, l3_consol_maturity + 0.40f * lr_l3);
                }
            } else if (!in.has_input) {
                for (int k = 0; k < K; ++k) {
                    const int t = sel_tiles[k];
                    const int u_off = t * TW, wy_off = t * D_OUT * TW;
                    const float g_l3 = g_tile[t * N_LAWS + L3_CONSOL_SLOW];
                    if (trep_cnt[t] > 0 && g_l3 > 0.02f && mode != LawMode::HOMOG_FAST) {
                        int r = rng.randint(0, trep_cnt[t]);
                        int pos = t * TILE_REP_CAP + r;
                        std::array<float, D_OBS> rx{};
                        std::array<float, D_CTX> rc{};
                        std::array<float, D_OUT> ry{};
                        for (int d = 0; d < D_OBS; ++d) rx[d] = trep_x[pos * D_OBS + d];
                        for (int d = 0; d < D_CTX; ++d) rc[d] = trep_c[pos * D_CTX + d];
                        for (int o = 0; o < D_OUT; ++o) ry[o] = trep_y[pos * D_OUT + o];
                        float q_l3_lr = 0.020f * g_l3;
                        l3_factor_head.update(rx, rc, ry, q_l3_lr, 1e-4f, &tick_ops);
                        l3_consol_maturity = std::min(1.0f, l3_consol_maturity + 1.20f * q_l3_lr);
                    }
                    if (scalars[t * 8 + 7] > 0.5f && g_l3 > 0.06f) {
                        float rc_norm = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) rc_norm += replay_c[t * D_CTX + d] * replay_c[t * D_CTX + d];
                        bool has_rc = rc_norm > 1e-4f;
                        float rx_drive[TW]{}, sc_buf[TW]{}, r_rep[TW]{}, rn2 = 1e-4f;
                        for (int d = 0; d < D_OBS; ++d) {
                            float xv = replay_x[t * D_OBS + d];
                            const float* wx_row = &W_x[t * D_OBS * TW + d * TW];
                            for (int u = 0; u < TW; ++u) rx_drive[u] += wx_row[u] * xv;
                        }
                        if (has_rc) {
                            for (int d = 0; d < D_CTX; ++d) {
                                float cv = replay_c[t * D_CTX + d];
                                const float* wc_row = &W_c[t * D_CTX * TW + d * TW];
                                for (int u = 0; u < TW; ++u) sc_buf[u] += wc_row[u] * cv;
                            }
                        }
                        for (int u = 0; u < TW; ++u) {
                            float tc = has_rc ? std::tanh(sc_buf[u]) : 0.0f;
                            r_rep[u] = std::tanh(rx_drive[u] * (0.60f + 0.85f * tc) + 0.35f * tc);
                            rn2 += r_rep[u] * r_rep[u];
                        }
                        float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                        float q_lr = 0.03f * g_l3 * sel_weights[k];
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + o * TW];
                            float yhat = 0.0f;
                            for (int u = 0; u < TW; ++u) yhat += wy_row[u] * r_rep[u];
                            float err = replay_y[t * D_OUT + o] - yhat;
                            for (int u = 0; u < TW; ++u) wy_row[u] = 0.9996f * wy_row[u] + q_lr * err * r_rep[u] * inv_rn;
                        }
                        for (int u = 0; u < TW; ++u) meta_tag[u_off + u] = std::min(0.85f, meta_tag[u_off + u] + 0.008f * g_l3 * std::abs(r_rep[u]));
                    }
                }
            }

            if (in.has_input) prev_had_conseq = in.has_consequence;
            for (int k = 0; k < K; ++k) {
                const int t = sel_tiles[k], u_off = t * TW;
                for (int u = 0; u < TW; ++u) elig_prev[u_off + u] = 0.55f * elig_prev[u_off + u] + 0.45f * tile_r[k][u];
            }

            if (mode == LawMode::LEARNED_GATE) {
                for (int k = 0; k < K; ++k) {
                    const int t = sel_tiles[k], wy_off = t * D_OUT * TW;
                    float adv[N_LAWS]{};
                    if (in.has_consequence) {
                        float err_l[N_LAWS]{}, mean_err = 0.0f;
                        for (int l = 0; l < N_LAWS; ++l) {
                            std::array<float, D_OUT> yl{};
                            for (int o = 0; o < D_OUT; ++o) {
                                const float* wy_row = &W_y[wy_off + o * TW];
                                float acc = 0.0f;
                                for (int u = 0; u < TW; ++u) acc += wy_row[u] * tile_r_laws[k][l][u];
                                yl[o] = acc;
                            }
                            normalize_inplace<D_OUT>(yl);
                            err_l[l] = 1.0f - cosine_sim<D_OUT>(yl, in.y_obs);
                            mean_err += err_l[l];
                        }
                        mean_err /= float(N_LAWS);
                        for (int l = 0; l < N_LAWS; ++l) adv[l] += 0.85f * (mean_err - err_l[l]);
                    } else if (!in.has_input) {
                        adv[L3_CONSOL_SLOW] += 0.60f;
                    } else if (!has_c) {
                        adv[L1_PHASE_BIND] += 0.22f * std::min(1.0f, scalars[t * 8 + 6]);
                    }
                    float mean_adv = 0.25f * (adv[0] + adv[1] + adv[2] + adv[3]);
                    float* ha = &hyst_accum[t * N_LAWS];
                    float* gl = &g_logits[t * N_LAWS];
                    for (int l = 0; l < N_LAWS; ++l) {
                        ha[l] = 0.85f * ha[l] + 0.15f * (adv[l] - mean_adv);
                        if (std::abs(ha[l]) > beta_hyst) {
                            float eff = ha[l] - std::copysign(beta_hyst, ha[l]);
                            gl[l] = clampf(0.992f * gl[l] + 0.35f * eff, -1.2f, 1.2f);
                        } else {
                            gl[l] *= 0.994f;
                        }
                    }
                }
            } else if (mode == LawMode::SHAM_SWITCH) {
                for (int k = 0; k < K; ++k) {
                    const int t = sel_tiles[k];
                    float* gl = &g_logits[t * N_LAWS];
                    float* gt = &g_tile[t * N_LAWS];
                    if (rng.uniform01() < sham_switch_prob) {
                        int pick = rng.randint(0, N_LAWS);
                        for (int l = 0; l < N_LAWS; ++l) gl[l] = (l == pick) ? 1.5f : rng.normal(0.0f, sham_step_sigma);
                    } else {
                        for (int l = 0; l < N_LAWS; ++l) gl[l] = clampf(0.99f * gl[l] + rng.normal(0.0f, sham_step_sigma * 0.25f), -2.5f, 2.5f);
                    }
                    float max_gl = *std::max_element(gl, gl + N_LAWS), gsum = 0.0f;
                    for (int l = 0; l < N_LAWS; ++l) { gt[l] = std::exp((gl[l] - max_gl) / tau_g); gsum += gt[l]; }
                    for (int l = 0; l < N_LAWS; ++l) gt[l] /= gsum;
                }
            }
        }

        for (int dt : dirty_pkt_tiles) {
            std::memset(&pkt_real[dt * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_re[dt * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_im[dt * TW], 0, TW * sizeof(float));
            pkt_energy[dt] = 0.0f;
        }
        dirty_pkt_tiles.clear();

        for (int k = 0; k < K; ++k) {
            const int src = sel_tiles[k], s_off = src * TW;
            const float wk = sel_weights[k];
            for (int l = 0; l < ML; ++l) {
                const int dst = links[src * ML + l];
                if (dst < 0 || dst >= NT) continue;
                const float lw = link_w[src * ML + l] * wk;
                const int d_off = dst * TW;
                if (pkt_energy[dst] == 0.0f) dirty_pkt_tiles.push_back(dst);
                float e_acc = 0.0f;
                for (int u = 0; u < TW; ++u) {
                    float pr = u_fast[s_off + u] + 0.5f * h_pc[s_off + u];
                    pkt_real[d_off + u] += lw * pr;
                    pkt_z_re[d_off + u] += lw * z_re[s_off + u];
                    pkt_z_im[d_off + u] += lw * z_im[s_off + u];
                    e_acc += std::abs(pr);
                }
                pkt_energy[dst] += lw * (e_acc / float(TW));
                tick_ops += 3.0 * TW;
            }
        }
        active_ops_accum += tick_ops;
        return pred;
    }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        return run_step(obs_only, false, false);
    }
    void observe(const AgentInput& full_input, uint64_t) override {
        (void)run_step(full_input, true, true);
    }
    void quiet_step(uint64_t) override {
        AgentInput qi{};
        qi.has_input = false;
        (void)run_step(qi, true, true);
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = N_TILES * TW;
        st.num_edges = N_TILES * ML;
        st.mean_local_dim = float(TW);
        st.total_params = size_t(N_TILES) * (size_t(D_OBS + D_CTX + D_OUT) * TW + D_OUT + D_OBS + D_CTX + 4 + ML) +
                          (mode != LawMode::HOMOG_FAST ? SlowBilinearManifoldTanh<L3_RANK>::param_count() : 0);
        size_t per_tile_b = (7ULL * TW + size_t(D_OBS + D_CTX + D_OUT) * TW + D_OUT + D_OBS + D_CTX + D_OUT + D_OBS + D_CTX + 28) * sizeof(float);
        st.state_bytes = size_t(N_TILES) * per_tile_b + size_t(N_TILES) * (3ULL * TW + 1ULL) * sizeof(float) +
                         (lsh_buckets.size() + lsh_counts.size()) * sizeof(int) +
                         (mode != LawMode::HOMOG_FAST ? sizeof(l3_factor_head) : 0);
        st.active_ops_per_tick = ticks_total > 0 ? (active_ops_accum / double(ticks_total)) : 0.0;
        st.effective_rank = float(L3_RANK);
        return st;
    }
};

// ============================================================================
// 4. TCAM_MGPG_HYBRID (NEW Synthesis!)
// Combines:
//   - TCAM_V2's causal event DAG + spatial neighborhood retrieval + reverse-message
//     retrospective revision + deduplicated frequency-calibrated ExceptionBank
//   - MGPG_V2's complementary slow tanh-bilinear manifold S + distance-calibrated
//     F/S gating + bimodal absent-context calibration + ShadowBuffer noise gate
// Supports ablations: HYBRID_NO_REVERSE, HYBRID_NO_CONSOL, and 6-arm Phase D!
// ============================================================================
struct HybridConfig {
    bool use_reverse_rev = true;
    bool use_quiet_consol = true;
    int quiet_mode = 0; // 0=SILENT_ACTIVE, 1=PAUSED, 2=FROZEN_PLAST_STRUCT, 3=SHUFFLED_NOISE, 4=UNIFORM_REPLAY, 5=FILTERED_PRIORITY_REPLAY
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
            node_id.fill(UINT32_MAX);
            parent_id.fill(-1); parent_uid.fill(0);
            child_id.fill(-1); child_uid.fill(0);
            uid.fill(0); m_t.fill(0.0f); tick.fill(0);
            provenance.fill(PROV_OBSERVED);
            has_outcome.fill(false);
            consequence_mag.fill(0.0f);
            credit_weight.fill(1.0f);
            obs_head = obs_count = img_head = img_count = 0;
            next_uid = 1;
        }
    };

    struct SpatialNode {
        bool active = false;
        bool has_ctx = false;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        float visit_count = 0.0f;
        float irreducible_var_ema = 0.05f;
        float surprise_ema = 0.0f;

        std::array<int32_t, NODE_LIST_CAP> ev_idx{};
        std::array<uint64_t, NODE_LIST_CAP> ev_uid{};
        int list_head = 0, list_count = 0;

        // Bimodal absent-context cluster tracker (from MGPG)
        std::array<float, D_OUT> mode1{}, mode2{};
        float mode_w1 = 0.0f, mode_w2 = 0.0f;

        void add_handle(int32_t idx, uint64_t u, const EventSlab& slab) {
            for (int i = 0; i < list_count; ++i) {
                if (ev_idx[i] == idx && ev_uid[i] == u) return;
            }
            if (list_count < NODE_LIST_CAP) {
                ev_idx[list_count] = idx; ev_uid[list_count] = u; ++list_count; return;
            }
            int repl = -1;
            float best_dup_d2 = 0.08f;
            for (int i = 0; i < NODE_LIST_CAP; ++i) {
                int old_i = ev_idx[i];
                if (old_i < 0 || old_i >= MAX_EVENTS || slab.uid[old_i] != ev_uid[i]) { repl = i; break; }
                float d2 = sq_dist<D_OBS>(slab.z_obs[idx], slab.z_obs[old_i]) +
                           sq_dist<D_CTX>(slab.c_obs[idx], slab.c_obs[old_i]);
                bool same_parent_kind = true;
                if (!slab.has_outcome[idx] && slab.parent_id[idx] >= 0 && slab.parent_id[old_i] >= 0 &&
                    slab.uid[slab.parent_id[idx]] == slab.parent_uid[idx] &&
                    slab.uid[slab.parent_id[old_i]] == slab.parent_uid[old_i]) {
                    if (sq_dist<D_OBS>(slab.z_obs[slab.parent_id[idx]], slab.z_obs[slab.parent_id[old_i]]) > 0.25f) {
                        same_parent_kind = false;
                    }
                }
                if (same_parent_kind && d2 < best_dup_d2 && slab.has_outcome[idx] == slab.has_outcome[old_i] &&
                    (!slab.has_outcome[idx] || cosine_sim<D_OUT>(slab.y_outcome[idx], slab.y_outcome[old_i]) > 0.95f)) {
                    best_dup_d2 = d2; repl = i;
                }
            }
            if (repl < 0) { repl = list_head; list_head = (list_head + 1) % NODE_LIST_CAP; }
            ev_idx[repl] = idx; ev_uid[repl] = u;
        }
    };

    struct ExceptionEntry {
        bool valid = false;
        int32_t ev_idx = -1;
        uint64_t ev_uid = 0;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_outcome{};
        float consequence_mag = 0.0f;
        float hit_count = 0.0f;
        uint64_t first_obs_tick = 0;
        float freq_ema = 0.5f;
    };

    struct CandidateResidual {
        bool valid = false;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_obs{};
        float err = 0.0f, consequence_mag = 0.0f;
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

    // Complementary Slow Bilinear Manifold S (from MGPG_V2)
    SlowBilinearManifoldTanh<S_RANK> S;

    // Reservoir replay buffer (for Phase D UNIFORM_REPLAY and FILTERED_PRIORITY_REPLAY arms)
    std::vector<ReplayTransition> replay_buf;
    uint64_t total_conseq_seen = 0;

    std::array<uint32_t, MAX_EVENTS> seen_stamp{};
    uint32_t query_stamp = 1;

    int32_t last_ev_idx = -1;
    uint64_t last_ev_uid = 0;
    uint64_t last_ev_tick = 0;
    bool last_pred_valid = false;
    AgentPrediction last_pred{};
    bool prev_unres_pred_valid = false;
    AgentPrediction prev_unres_pred{};

    WelfordStats mag_stats{};
    uint64_t active_obs_ticks = 0;
    uint64_t structured_obs_ticks = 0;
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    explicit TCAMMGPGHybridAgent(uint64_t seed = 230001ULL, HybridConfig config = {})
        : cfg(config), rng(seed) {
        slab.reset();
        seen_stamp.fill(0);
        S.init(rng);
        init_seed_nodes();
    }

    std::string name() const override {
        if (!cfg.use_reverse_rev) return "HYBRID_NO_REVERSE";
        if (!cfg.use_quiet_consol) return "HYBRID_NO_CONSOL";
        return "TCAM_MGPG_HYBRID";
    }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<TCAMMGPGHybridAgent>(*this); }

    void init_seed_nodes() {
        num_nodes = N_0;
        for (int i = 0; i < N_0; ++i) {
            nodes[i] = SpatialNode{};
            nodes[i].active = true;
            for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = rng.normal(0.0f, 0.1f);
            normalize_inplace<D_OBS>(nodes[i].w_x);
            nodes[i].w_c.fill(0.0f);
            nodes[i].has_ctx = false;
        }
    }

    float node_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                     bool q_has_ctx, const SpatialNode& nd) const {
        float dx = sq_dist<D_OBS>(x, nd.w_x);
        if (q_has_ctx && nd.has_ctx) return 0.85f * dx + 1.15f * sq_dist<D_CTX>(c, nd.w_c);
        if (!q_has_ctx && !nd.has_ctx) return dx;
        if (q_has_ctx && !nd.has_ctx) return 0.85f * dx + 2.30f;
        return 0.80f * dx + 0.30f;
    }

    float event_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                      bool q_has_ctx, int ev_idx) const {
        float dx = sq_dist<D_OBS>(x, slab.z_obs[ev_idx]);
        bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[ev_idx]) > 0.1f);
        if (q_has_ctx) return dx + (ev_has_ctx ? sq_dist<D_CTX>(c, slab.c_obs[ev_idx]) : 1.5f);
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

    AgentPrediction predict(const AgentInput& obs_only, uint64_t tick) override {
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

        bool ongoing_traj = (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
                             tick <= last_ev_tick + 2 && !slab.has_outcome[last_ev_idx]);

        // Slow bilinear manifold S prediction
        std::array<float, D_OUT> yS = S.predict(x, c, &total_ops);
        normalize_inplace<D_OUT>(yS);

        // Bimodal absent-context calibration from dedicated !has_ctx node when not in ongoing trajectory
        if (!q_has_ctx && !ongoing_traj && found_nodes > 0 && !nodes[top_nodes[0]].has_ctx &&
            nodes[top_nodes[0]].mode_w1 > 0.5f && nodes[top_nodes[0]].mode_w2 > 0.5f && top_d2[0] < 0.35f) {
            const auto& bnd = nodes[top_nodes[0]];
            pred.y_pred_1 = bnd.mode1; normalize_inplace<D_OUT>(pred.y_pred_1);
            pred.y_pred_2 = bnd.mode2; normalize_inplace<D_OUT>(pred.y_pred_2);
            pred.p_mode1 = clampf((bnd.mode_w1 + 0.5f) / (bnd.mode_w1 + bnd.mode_w2 + 1.0f), 0.001f, 0.999f);
            float msep = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
            pred.uncertainty = clampf(0.45f + 0.55f * msep, 0.15f, 1.2f);
            pred.priority = clampf(0.20f + 0.35f * msep, 0.05f, 1.0f);
            pred.y_horizon2 = pred.y_pred_1;
            last_pred = pred; last_pred_valid = true;
            return pred;
        }

        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }

        std::vector<RetrievedItem> items;
        items.reserve(128);
        std::array<float, D_OUT> h2_acc{};
        float h2_wsum = 0.0f;
        float min_d2 = 1e9f;

        auto process_event = [&](int ev_idx, float node_atten) {
            if (ev_idx < 0 || ev_idx >= MAX_EVENTS || slab.uid[ev_idx] == 0) return;
            if (seen_stamp[ev_idx] == query_stamp) return;
            seen_stamp[ev_idx] = query_stamp;

            float d2 = event_dist2(x, c, q_has_ctx, ev_idx);
            int32_t p_idx = slab.parent_id[ev_idx];
            bool p_valid = (p_idx >= 0 && p_idx < MAX_EVENTS && slab.uid[p_idx] == slab.parent_uid[ev_idx]);
            if (ongoing_traj && !q_has_ctx) {
                if (p_valid && !slab.has_outcome[p_idx]) {
                    float d2_prev = sq_dist<D_OBS>(slab.z_obs[last_ev_idx], slab.z_obs[p_idx]) +
                                    0.6f * sq_dist<D_CTX>(slab.c_obs[last_ev_idx], slab.c_obs[p_idx]);
                    d2 += 2.2f * d2_prev;
                } else {
                    d2 += 2.5f;
                }
            }
            if (d2 < min_d2) min_d2 = d2;

            float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
            float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
            float w_sharp = node_atten * sharp_k;
            float w_broad = node_atten * broad_k;

            int32_t s1 = slab.child_id[ev_idx];
            if (s1 >= 0 && s1 < MAX_EVENTS && slab.uid[s1] == slab.child_uid[ev_idx]) {
                int32_t s2 = slab.child_id[s1];
                if (s2 >= 0 && s2 < MAX_EVENTS && slab.uid[s2] == slab.child_uid[s1] && slab.has_outcome[s2]) {
                    float w2 = w_sharp * slab.credit_weight[s2] * (1.0f + 0.3f * slab.consequence_mag[s2]);
                    if (w2 > 1e-6f) {
                        for (int o = 0; o < D_OUT; ++o) h2_acc[o] += w2 * slab.y_outcome[s2][o];
                        h2_wsum += w2;
                    }
                }
            }

            int32_t out_ev = -1;
            if (slab.has_outcome[ev_idx]) out_ev = ev_idx;
            else if (s1 >= 0 && s1 < MAX_EVENTS && slab.uid[s1] == slab.child_uid[ev_idx] && slab.has_outcome[s1]) out_ev = s1;

            if (out_ev >= 0) {
                float cr = slab.credit_weight[out_ev] * (out_ev == ev_idx ? 1.0f : slab.credit_weight[ev_idx]);
                float mag = slab.consequence_mag[out_ev];
                float mag_boost = mag_stats.is_high_salience(mag) ? (1.0f + 0.8f * mag) : 1.0f;
                items.push_back({w_sharp * cr * mag_boost + 1e-8f, w_broad * std::min(cr, 1.0f) + 1e-8f,
                                 d2, mag, cr, false, 1.0f, slab.y_outcome[out_ev]});
            }
            total_ops += (D_OBS + D_CTX + D_OUT) * 2;
        };

        for (int i = 0; i < found_nodes; ++i) {
            int nid = top_nodes[i];
            float atten = std::exp(-top_d2[i] / (2.0f * 0.65f * 0.65f));
            const auto& nd = nodes[nid];
            for (int j = 0; j < nd.list_count; ++j) {
                if (slab.uid[nd.ev_idx[j]] == nd.ev_uid[j]) process_event(nd.ev_idx[j], atten);
            }
        }

        for (int i = 0; i < exc_count; ++i) {
            if (!exc_bank[i].valid) continue;
            const auto& ex = exc_bank[i];
            uint64_t elapsed = (active_obs_ticks > ex.first_obs_tick) ? (active_obs_ticks - ex.first_obs_tick) : 0;
            float emp_rate = clampf(ex.hit_count / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
            float d2 = sq_dist<D_OBS>(x, ex.x_obs);
            if (q_has_ctx) d2 += sq_dist<D_CTX>(c, ex.c_obs);
            else d2 += 0.18f;
            if (ongoing_traj) d2 += 2.5f;
            if (d2 < min_d2) min_d2 = d2;

            float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
            float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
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
            for (int i = 1; i < static_cast<int>(items.size()); ++i) {
                if (items[i].sharp_w > items[best_i].sharp_w) best_i = i;
            }
            const auto& anchor = items[best_i].y;
            if (items[best_i].is_exc && items[best_i].d2 < 0.35f) {
                best_is_exc = true;
                best_exc_rate = items[best_i].exc_base_rate;
            } else if (mag_stats.is_high_salience(items[best_i].mag) && items[best_i].d2 < 0.35f && exc_count > 0) {
                best_is_exc = true;
                best_exc_rate = 0.5f;
                float best_ex_d2 = 1e9f;
                for (int i = 0; i < exc_count; ++i) {
                    if (!exc_bank[i].valid) continue;
                    float ed2 = sq_dist<D_OBS>(x, exc_bank[i].x_obs);
                    if (ed2 < 0.25f && ed2 < best_ex_d2) {
                        best_ex_d2 = ed2;
                        uint64_t elapsed = (active_obs_ticks > exc_bank[i].first_obs_tick) ? (active_obs_ticks - exc_bank[i].first_obs_tick) : 0;
                        best_exc_rate = clampf(exc_bank[i].hit_count / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
                    }
                }
            }
            std::array<float, D_OUT> m1_acc{}, m2_acc{}, mean_all{};
            float w1_sharp = 0.0f, w2_sharp = 0.0f, w1_broad = 0.0f, w2_broad = 0.0f;
            float w_all_sharp = 0.0f, mag_num = 0.0f, mag_den = 0.0f;
            int best_2 = -1;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                if (cosine_sim<D_OUT>(items[i].y, anchor) < 0.35f) {
                    if (best_2 < 0 || items[i].sharp_w > items[best_2].sharp_w) best_2 = i;
                }
            }
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                float c1 = cosine_sim<D_OUT>(items[i].y, anchor);
                float c2 = (best_2 >= 0) ? cosine_sim<D_OUT>(items[i].y, items[best_2].y) : -1.0f;
                for (int o = 0; o < D_OUT; ++o) mean_all[o] += items[i].sharp_w * items[i].y[o];
                w_all_sharp += items[i].sharp_w;
                mag_num += items[i].sharp_w * items[i].mag;
                mag_den += items[i].sharp_w;
                if (c1 >= 0.35f || c1 >= c2) {
                    w1_sharp += items[i].sharp_w; w1_broad += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m1_acc[o] += items[i].sharp_w * items[i].y[o];
                } else {
                    w2_sharp += items[i].sharp_w; w2_broad += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m2_acc[o] += items[i].sharp_w * items[i].y[o];
                }
            }
            y_ep1 = (w1_sharp > 1e-8f) ? m1_acc : anchor;
            normalize_inplace<D_OUT>(y_ep1);
            y_ep2 = (w2_sharp > 1e-8f) ? m2_acc : y_ep1;
            normalize_inplace<D_OUT>(y_ep2);
            if (w_all_sharp > 1e-8f) {
                for (int o = 0; o < D_OUT; ++o) mean_all[o] /= w_all_sharp;
                dispersion = clampf(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
            }
            if (w1_broad + w2_broad > 1e-8f) p_mode1 = clampf(w1_broad / (w1_broad + w2_broad), 0.0f, 1.0f);
            if (mag_den > 1e-8f) max_mag = mag_num / mag_den;
            top_w_sum = w1_sharp;
        } else {
            y_ep1 = yS;
            y_ep2 = yS;
        }

        if (best_is_exc) p_mode1 = best_exc_rate;

        // Distance-calibrated F/S gating (from MGPG_V2): gate_F = exp(-(d_min^2)^2 / (2*sigma_F^2))
        float gate_F = 1.0f;
        if (q_has_ctx && !ongoing_traj && !best_is_exc) {
            constexpr float two_sigma2 = 2.0f * 0.22f * 0.22f;
            gate_F = std::exp(-(min_d2 * min_d2) / two_sigma2);
            if (items.empty() || top_w_sum < 1e-6f) gate_F = 0.0f;
        }

        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = gate_F * y_ep1[o] + (1.0f - gate_F) * yS[o];
        }
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = y_ep2;
        pred.p_mode1 = p_mode1;

        float novelty = (min_d2 > 1e5f) ? 1.0f : (1.0f - std::exp(-min_d2 / 0.45f));
        float node_var = (found_nodes > 0) ? nodes[top_nodes[0]].irreducible_var_ema : 0.1f;
        pred.uncertainty = clampf(0.65f * dispersion + 0.25f * novelty + 0.10f * node_var, 0.0f, 1.5f);

        float node_surp = (found_nodes > 0) ? nodes[top_nodes[0]].surprise_ema : 0.0f;
        float mag_sig = sigmoidf(mag_stats.z_score(max_mag));
        pred.priority = clampf(0.75f * mag_sig + 0.15f * node_surp + 0.10f * dispersion, 0.0f, 1.0f);

        if (h2_wsum > 1e-6f) { pred.y_horizon2 = h2_acc; normalize_inplace<D_OUT>(pred.y_horizon2); }
        else pred.y_horizon2 = pred.y_pred_1;

        last_pred = pred; last_pred_valid = true;
        return pred;
    }

    int alloc_observed_slot() {
        int idx = slab.obs_head;
        slab.obs_head = (slab.obs_head + 1) % MAX_OBS_EVENTS;
        if (slab.obs_count < MAX_OBS_EVENTS) ++slab.obs_count;
        return idx;
    }
    int alloc_imagined_slot() {
        int idx = MAX_OBS_EVENTS + slab.img_head;
        slab.img_head = (slab.img_head + 1) % MAX_IMG_SLOTS;
        if (slab.img_count < MAX_IMG_SLOTS) ++slab.img_count;
        return idx;
    }

    void retrospective_revise(int curr_idx, const std::array<float, D_OBS>& x,
                              const std::array<float, D_CTX>& c, bool q_has_ctx,
                              const std::array<float, D_OUT>& y_obs, float mag) {
        if (!cfg.use_reverse_rev) return;
        std::vector<int> chain;
        int cur = curr_idx;
        for (int hop = 0; hop < 3 && cur >= 0; ++hop) {
            chain.push_back(cur);
            int p = slab.parent_id[cur];
            if (p >= 0 && p < MAX_EVENTS && slab.uid[p] == slab.parent_uid[cur]) cur = p;
            else break;
        }
        bool has_prefix = (chain.size() >= 2 && !slab.has_outcome[chain[1]]);
        int p1 = has_prefix ? chain[1] : -1;
        int p2 = (chain.size() >= 3 && !slab.has_outcome[chain[2]]) ? chain[2] : -1;

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        ++query_stamp;
        if (query_stamp == 0) { seen_stamp.fill(0); query_stamp = 1; }

        if (has_prefix && p1 >= 0) {
            bool p1_has_ctx = (norm2<D_CTX>(slab.c_obs[p1]) > 0.1f);
            int found = find_top_k_nodes(slab.z_obs[p1], slab.c_obs[p1], p1_has_ctx, K_NEIGH, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev_mid = nd.ev_idx[j];
                    if (ev_mid < 0 || ev_mid == p1 || slab.uid[ev_mid] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev_mid] == query_stamp) continue;
                    seen_stamp[ev_mid] = query_stamp;
                    if (slab.has_outcome[ev_mid] || sq_dist<D_OBS>(slab.z_obs[p1], slab.z_obs[ev_mid]) > 0.25f) continue;
                    if (p2 >= 0) {
                        int ev_pre = slab.parent_id[ev_mid];
                        if (ev_pre < 0 || slab.uid[ev_pre] != slab.parent_uid[ev_mid]) continue;
                        if (sq_dist<D_OBS>(slab.z_obs[p2], slab.z_obs[ev_pre]) > 0.25f) continue;
                    }
                    int ev_out = slab.child_id[ev_mid];
                    if (ev_out < 0 || ev_out == curr_idx || slab.uid[ev_out] != slab.child_uid[ev_mid]) continue;
                    if (!slab.has_outcome[ev_out]) continue;
                    if (cosine_sim<D_OUT>(slab.y_outcome[ev_out], y_obs) < 0.25f) {
                        slab.credit_weight[ev_mid] *= 0.12f; slab.credit_weight[ev_out] *= 0.12f;
                    } else {
                        slab.credit_weight[ev_mid] = std::min(2.5f, slab.credit_weight[ev_mid] * 1.4f);
                        slab.credit_weight[ev_out] = std::min(2.5f, slab.credit_weight[ev_out] * 1.4f);
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        } else if (q_has_ctx) {
            int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev = nd.ev_idx[j];
                    if (ev < 0 || ev == curr_idx || slab.uid[ev] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev] == query_stamp) continue;
                    seen_stamp[ev] = query_stamp;
                    if (sq_dist<D_OBS>(x, slab.z_obs[ev]) > 0.30f) continue;
                    float d2_c = sq_dist<D_CTX>(c, slab.c_obs[ev]);
                    if (d2_c < 0.20f && slab.has_outcome[ev] && cosine_sim<D_OUT>(slab.y_outcome[ev], y_obs) < 0.20f) {
                        slab.credit_weight[ev] *= 0.12f;
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        }
        slab.credit_weight[curr_idx] = 1.0f + 0.5f * std::min(mag, 3.0f);
        if (p1 >= 0) slab.credit_weight[p1] = std::max(slab.credit_weight[p1], 1.5f);
    }

    int maybe_sprout_node(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                          bool q_has_ctx, bool has_conseq, const std::array<float, D_OUT>& y_obs,
                          float err, float mag, int nearest_nid, float nearest_d2) {
        if (num_nodes >= N_MAX) return -1;
        bool novelty_trigger = (!has_conseq && nearest_d2 > 0.45f);
        bool ctx_uncovered = (q_has_ctx && (!nodes[nearest_nid].has_ctx || sq_dist<D_CTX>(c, nodes[nearest_nid].w_c) > 0.50f));
        bool residual_trigger = (has_conseq && err >= 0.30f);
        if (!novelty_trigger && !residual_trigger && !ctx_uncovered) return -1;

        cand_buf[cand_head] = {true, x, c, y_obs, has_conseq ? err : 1.0f, mag};
        cand_head = (cand_head + 1) % MAX_CAND;

        int match_cnt = 0, ctx_match_cnt = 0;
        std::array<float, D_OBS> mean_x = x, ctx_mean_x = x;
        std::array<float, D_CTX> mean_c = c, ctx_mean_c = c;
        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = sq_dist<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? sq_dist<D_CTX>(c, cand_buf[i].c_obs)
                                 : (norm2<D_CTX>(cand_buf[i].c_obs) < 0.1f ? 0.0f : 1.0f);
            bool y_ok = !has_conseq || !q_has_ctx || (cosine_sim<D_OUT>(y_obs, cand_buf[i].y_obs) > 0.65f);
            if (dx + dc < 0.25f && y_ok) {
                ++match_cnt;
                if (match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
            if (ctx_uncovered && q_has_ctx && norm2<D_CTX>(cand_buf[i].c_obs) > 0.1f && dc < 0.20f) {
                ++ctx_match_cnt;
                if (ctx_match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) ctx_mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) ctx_mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
        }
        bool do_ctx_sprout = (ctx_uncovered && ctx_match_cnt >= 3);
        int req_hits = (mag_stats.is_high_salience(mag) || novelty_trigger) ? 2 : 3;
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
        float min_sep = mag_stats.is_high_salience(mag) ? 0.03f : 0.10f;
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
            float dx = sq_dist<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? sq_dist<D_CTX>(c, cand_buf[i].c_obs) : 0.0f;
            if ((do_ctx_sprout && dc < 0.20f) || (dx + dc < 0.25f)) cand_buf[i].valid = false;
        }
        return slot;
    }

    void observe(const AgentInput& full_input, uint64_t tick) override {
        if (!full_input.has_input) return;
        ++active_obs_ticks;
        bool is_high_salience = full_input.has_consequence && mag_stats.is_high_salience(full_input.consequence_mag);
        if (full_input.has_consequence) mag_stats.update(full_input.consequence_mag);

        const auto& x = full_input.x_obs;
        const auto& c = full_input.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        if (full_input.has_consequence) {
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

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        int best_n = (found > 0) ? top_nodes[0] : 0;
        float best_d2 = (found > 0) ? top_d2[0] : 10.0f;

        float pred_err = 0.0f;
        if (full_input.has_consequence && last_pred_valid) {
            pred_err = clampf(1.0f - cosine_sim<D_OUT>(last_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        float traj_pred_err = 0.0f;
        if (full_input.has_consequence && prev_unres_pred_valid &&
            last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
            !slab.has_outcome[last_ev_idx] && tick <= last_ev_tick + 2) {
            traj_pred_err = clampf(1.0f - cosine_sim<D_OUT>(prev_unres_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        float max_err = std::max(pred_err, traj_pred_err);

        int sprouted_slot = maybe_sprout_node(x, c, q_has_ctx, full_input.has_consequence, full_input.y_obs,
                                              pred_err, full_input.consequence_mag, best_n, best_d2);
        if (sprouted_slot >= 0) { best_n = sprouted_slot; best_d2 = 0.0f; }

        bool is_corroborated = (best_d2 < 0.72f) || (sprouted_slot >= 0) || is_high_salience;

        if (is_corroborated) {
            ++structured_obs_ticks;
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

            if (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid && tick <= last_ev_tick + 2) {
                slab.parent_id[ev_idx] = last_ev_idx; slab.parent_uid[ev_idx] = last_ev_uid;
                slab.child_id[last_ev_idx] = ev_idx; slab.child_uid[last_ev_idx] = ev_uid;
            } else {
                slab.parent_id[ev_idx] = -1; slab.parent_uid[ev_idx] = 0;
            }
            slab.m_t[ev_idx] = std::max(full_input.consequence_mag * 0.25f, max_err);
        }

        if (found > 0 && is_corroborated && ev_idx >= 0) {
            auto& nd = nodes[best_n];
            if (nd.visit_count < 0.5f) { nd.w_x = x; nd.w_c = c; nd.has_ctx = q_has_ctx; }
            else if ((!q_has_ctx && !nd.has_ctx) || (q_has_ctx && nd.has_ctx && sq_dist<D_CTX>(c, nd.w_c) < 0.45f)) {
                float eta = 0.06f / (1.0f + 0.1f * nd.visit_count);
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] = (1.0f - eta) * nd.w_x[d] + eta * x[d];
                normalize_inplace<D_OBS>(nd.w_x);
                if (q_has_ctx && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] = (1.0f - eta) * nd.w_c[d] + eta * c[d];
                    normalize_inplace<D_CTX>(nd.w_c);
                }
            }
            nd.visit_count += 1.0f;
            nd.add_handle(ev_idx, ev_uid, slab);
            if (found > 1 && top_d2[1] < 0.25f && nodes[top_nodes[1]].has_ctx == q_has_ctx) {
                nodes[top_nodes[1]].add_handle(ev_idx, ev_uid, slab);
            }

            if (full_input.has_consequence) {
                nd.irreducible_var_ema = 0.90f * nd.irreducible_var_ema + 0.10f * std::min(pred_err, 1.0f);
                nd.surprise_ema = 0.85f * nd.surprise_ema + 0.15f * clampf(pred_err * 0.6f, 0.0f, 1.0f);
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
                    if (sq_dist<D_OBS>(x, exc_bank[i].x_obs) + sq_dist<D_CTX>(c, exc_bank[i].c_obs) < 0.25f) {
                        match_ex = i; break;
                    }
                }
                if (match_ex >= 0) {
                    auto& ex = exc_bank[match_ex];
                    ex.ev_idx = ev_idx; ex.ev_uid = ev_uid; ex.y_outcome = full_input.y_obs;
                    ex.hit_count += 1.0f;
                    uint64_t elapsed = (active_obs_ticks > ex.first_obs_tick) ? (active_obs_ticks - ex.first_obs_tick) : 0;
                    ex.freq_ema = clampf(ex.hit_count / static_cast<float>(elapsed + 2), 0.001f, 0.999f);
                } else {
                    exc_bank[exc_head] = {true, ev_idx, ev_uid, x, c, full_input.y_obs,
                                          full_input.consequence_mag, 1.0f, active_obs_ticks, 0.5f};
                    exc_head = (exc_head + 1) % MAX_EXCEPTIONS;
                    if (exc_count < MAX_EXCEPTIONS) ++exc_count;
                }
            }

            // Slow S learns gently online ONLY on corroborated contextual non-rare events
            if (q_has_ctx && !is_high_salience) {
                S.update(x, c, full_input.y_obs, 0.0018f, 1e-4f, &total_ops);
            }

            if (max_err > 0.65f && ev_idx >= 0) {
                retrospective_revise(ev_idx, x, c, q_has_ctx, full_input.y_obs, full_input.consequence_mag);
            }
        }

        if (!full_input.has_consequence && last_pred_valid) {
            prev_unres_pred = last_pred; prev_unres_pred_valid = true;
        } else {
            prev_unres_pred_valid = false;
        }
        if (ev_idx >= 0) { last_ev_idx = ev_idx; last_ev_uid = ev_uid; last_ev_tick = tick; }
        last_pred_valid = false;
    }

    void quiet_step(uint64_t tick) override {
        ++total_ticks;
        if (!cfg.use_quiet_consol || cfg.quiet_mode == 1) return;

        // 4 = UNIFORM_REPLAY (strict parity: 4 updates/tick, lr=0.012f)
        if (cfg.quiet_mode == 4) {
            if (replay_buf.empty()) return;
            for (int r = 0; r < 4; ++r) {
                const auto& smp = replay_buf[rng.randint(0, static_cast<int>(replay_buf.size()))];
                S.update(smp.x, smp.c, smp.y, 0.012f, 1e-4f, &total_ops);
            }
            return;
        }

        // 5 = FILTERED_PRIORITY_REPLAY (node-corroborated prioritized replay, strict parity: 4 updates/tick, lr=0.012f)
        if (cfg.quiet_mode == 5) {
            std::vector<int> clean_idx;
            std::vector<float> prios;
            float psum = 0.0f;
            for (size_t i = 0; i < replay_buf.size(); ++i) {
                const auto& smp = replay_buf[i];
                if (!smp.c_present || mag_stats.is_high_salience(smp.mag)) continue;
                int tn[1]{}; float td[1]{};
                int fn = find_top_k_nodes(smp.x, smp.c, smp.c_present, 1, tn, td);
                if (fn == 0 || td[0] >= 0.72f) continue;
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
            for (int r = 0; r < 4; ++r) {
                float u = rng.uniform(0.0f, psum), acc = 0.0f;
                size_t ch = 0;
                for (size_t k = 0; k < clean_idx.size(); ++k) {
                    acc += prios[k]; if (acc >= u) { ch = k; break; }
                }
                const auto& smp = replay_buf[clean_idx[ch]];
                S.update(smp.x, smp.c, smp.y, 0.012f, 1e-4f, &total_ops);
            }
            return;
        }

        if (slab.obs_count == 0) return;

        // 0 = SILENT_ACTIVE, 2 = FROZEN_PLAST_STRUCT, 3 = SHUFFLED_NOISE_QUIET (strict parity: 4 updates/tick, lr=0.012f)
        for (int r = 0; r < 4; ++r) {
            int best_idx = -1;
            float best_score = -1.0f;
            for (int probe = 0; probe < 10; ++probe) {
                int cand = rng.randint(0, slab.obs_count);
                if (slab.uid[cand] == 0 || !slab.has_outcome[cand]) continue;
                bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[cand]) > 0.1f);
                if (!ev_has_ctx || mag_stats.is_high_salience(slab.consequence_mag[cand]) || slab.credit_weight[cand] <= 0.5f) continue;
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

            int img_idx = alloc_imagined_slot();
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

            if (cfg.quiet_mode == 2) continue; // FROZEN_PLAST_STRUCT

            if (cfg.quiet_mode == 3) {
                // SHUFFLED_NOISE_QUIET: matched compute & LR, mismatched target from random other event
                int other = -1;
                for (int tr = 0; tr < 12; ++tr) {
                    int cand_o = rng.randint(0, slab.obs_count);
                    if (slab.uid[cand_o] != 0 && slab.has_outcome[cand_o]) { other = cand_o; break; }
                }
                if (other >= 0) {
                    S.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[other], 0.012f, 1e-4f, &total_ops);
                }
            } else {
                // SILENT_ACTIVE: consolidate F -> S
                S.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[best_idx], 0.012f, 1e-4f, &total_ops);
            }
        }
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = num_nodes;
        int edges = 0;
        for (int i = 0; i < slab.obs_count; ++i) if (slab.uid[i] != 0 && slab.parent_id[i] >= 0) ++edges;
        st.num_edges = edges;
        st.mean_local_dim = static_cast<float>(S_RANK);
        st.total_params = static_cast<size_t>(num_nodes * (D_OBS + D_CTX)) + SlowBilinearManifoldTanh<S_RANK>::param_count();
        st.state_bytes = sizeof(TCAMMGPGHybridAgent) + replay_buf.capacity() * sizeof(ReplayTransition);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        st.num_splits = num_splits; st.num_merges = num_merges; st.num_prunes = num_prunes;
        st.effective_rank = static_cast<float>(S_RANK);
        return st;
    }
};

// ============================================================================
// Strong, Fair Baselines (Faithful to Wave 1)
// ============================================================================

// Baseline 1: BASE_FLAT_KNN
class BaseFlatKNN final : public IAgent {
public:
    static constexpr int CAP = 512;
    struct Ep {
        bool valid = false;
        std::array<float, D_OBS> x{}; std::array<float, D_CTX> c{}; std::array<float, D_OUT> y{};
        float mag = 0.0f;
    };
    std::array<Ep, CAP> buf{};
    int head = 0, count = 0;
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    std::string name() const override { return "BASE_FLAT_KNN"; }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<BaseFlatKNN>(*this); }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input || count == 0) return pred;
        bool q_has_ctx = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        std::array<float, D_OUT> y1{}, y2{}, mean_all{};
        float wsum = 0.0f, best_w = -1.0f;
        int best_i = -1;
        std::array<float, CAP> ws{};
        for (int i = 0; i < count; ++i) {
            if (!buf[i].valid) continue;
            float d2 = sq_dist<D_OBS>(obs_only.x_obs, buf[i].x);
            bool ev_has_ctx = (norm2<D_CTX>(buf[i].c) > 0.1f);
            if (q_has_ctx) d2 += ev_has_ctx ? sq_dist<D_CTX>(obs_only.c_obs, buf[i].c) : 1.5f;
            else d2 += ev_has_ctx ? 0.10f : 0.0f;
            float w = std::exp(-d2 / (2.0f * 0.25f * 0.25f)) + 1e-8f;
            ws[i] = w; wsum += w;
            for (int o = 0; o < D_OUT; ++o) y1[o] += w * buf[i].y[o];
            if (w > best_w) { best_w = w; best_i = i; }
        }
        total_ops += count * (D_OBS + D_CTX + D_OUT) * 2;
        if (wsum > 1e-8f) {
            for (int o = 0; o < D_OUT; ++o) mean_all[o] = y1[o] / wsum;
            normalize_inplace<D_OUT>(y1);
        }
        int sec_i = best_i;
        float sec_score = -1.0f;
        for (int i = 0; i < count; ++i) {
            if (!buf[i].valid) continue;
            float sc = ws[i] * (1.0f - cosine_sim<D_OUT>(buf[i].y, y1));
            if (sc > sec_score) { sec_score = sc; sec_i = i; }
        }
        y2 = (sec_i >= 0) ? buf[sec_i].y : y1;
        pred.y_pred_1 = y1; pred.y_pred_2 = y2; pred.y_horizon2 = y1;
        float disp = clampf(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
        pred.p_mode1 = clampf(1.0f - 0.5f * disp, 0.5f, 1.0f);
        pred.uncertainty = disp; pred.priority = disp;
        return pred;
    }

    void observe(const AgentInput& full_input, uint64_t) override {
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

// Baseline 2: BASE_VANILLA_GNG_PRED
class VanillaGNGPredAgent final : public IAgent {
public:
    static constexpr int N_0 = 4, N_MAX = 96, D_IN = D_OBS + D_CTX, LAMBDA = 18, MAX_AGE = 50;
    struct Node {
        bool active = false; int hits = 0;
        std::array<float, D_IN> w{}; float error_acc = 0.0f;
        std::array<std::array<float, D_IN + 1>, D_OUT> W{};
    };
    Rng rng;
    std::array<Node, N_MAX> nodes{};
    std::array<std::array<int, N_MAX>, N_MAX> edges{};
    int steps = 0;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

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
            for (int k = 0; k < lim; ++k) { float df = z[k] - nodes[i].w[k]; d += df * df; }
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
        if (s2 >= 0) pred.y_pred_2 = eval_node(nodes[s2], z, &ops);
        else pred.y_pred_2 = pred.y_pred_1;
        pred.y_horizon2 = pred.y_pred_1;
        pred.p_mode1 = c_present ? clampf(1.0f - 0.3f * d1, 0.1f, 0.99f) : 0.5f;
        pred.uncertainty = clampf(0.4f * d1, 0.01f, 1.0f);
        pred.priority = pred.uncertainty;
        total_ops += ops; ++ops_ticks;
        return pred;
    }
    void observe(const AgentInput& input, uint64_t) override {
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
            auto y_hat = eval_node(nodes[s1], z, &ops);
            float e2 = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                float e = input.y_obs[o] - y_hat[o]; e2 += e * e;
                nodes[s1].W[o][D_IN] += 0.15f * e;
                for (int k = 0; k < D_IN; ++k) nodes[s1].W[o][k] += 0.15f * e * z[k];
            }
            nodes[s1].error_acc += e2;
            ops += static_cast<double>(D_OUT * (D_IN + 1) * 2);
        } else {
            nodes[s1].error_acc += 0.1f * d1;
        }
        if (steps % LAMBDA == 0) {
            int q = -1, free_slot = -1; float max_e = -1.0f;
            for (int i = 0; i < N_MAX; ++i) {
                if (nodes[i].active) { if (nodes[i].error_acc > max_e) { max_e = nodes[i].error_acc; q = i; } }
                else if (free_slot < 0) free_slot = i;
            }
            if (free_slot >= 0 && q >= 0 && max_e > 0.25f) {
                int f = -1; float f_e = -1.0f;
                for (int j = 0; j < N_MAX; ++j) {
                    if (edges[q][j] >= 0 && nodes[j].active && nodes[j].error_acc > f_e) { f_e = nodes[j].error_acc; f = j; }
                }
                if (f < 0) f = s2 >= 0 ? s2 : q;
                Node& nr = nodes[free_slot]; nr = Node{}; nr.active = true;
                for (int k = 0; k < D_IN; ++k) nr.w[k] = 0.5f * (nodes[q].w[k] + nodes[f].w[k]);
                for (int o = 0; o < D_OUT; ++o)
                    for (int k = 0; k <= D_IN; ++k) nr.W[o][k] = 0.5f * (nodes[q].W[o][k] + nodes[f].W[o][k]);
                nodes[q].error_acc *= 0.5f; nodes[f].error_acc *= 0.5f; nr.error_acc = nodes[q].error_acc;
                edges[q][f] = edges[f][q] = -1;
                edges[q][free_slot] = edges[free_slot][q] = 0;
                edges[f][free_slot] = edges[free_slot][f] = 0;
            }
        }
        total_ops += ops; ++ops_ticks;
    }
    void quiet_step(uint64_t) override { ++ops_ticks; }
    AgentStats stats() const override {
        AgentStats st{}; int active_cnt = 0, edge_cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            ++active_cnt;
            for (int j = i + 1; j < N_MAX; ++j) if (nodes[j].active && edges[i][j] >= 0) ++edge_cnt;
        }
        st.num_nodes = active_cnt; st.num_edges = edge_cnt;
        st.total_params = static_cast<size_t>(active_cnt * (D_IN + D_OUT * (D_IN + 1)));
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        return st;
    }
};

// Baseline 3: BASE_FIXED_BILINEAR (SlowBilinearManifoldTanh<24> + calibrated p/uncertainty/priority)
class FixedBilinearAgent final : public IAgent {
public:
    static constexpr int RANK = 24;
    Rng rng;
    SlowBilinearManifoldTanh<RANK> net, alt_head;
    std::array<std::array<float, D_OBS + D_CTX + 1>, D_OUT> W_h2{};
    std::array<float, D_OBS + D_CTX + 1> w_mag{};
    std::array<float, D_OBS> prev2_x{}, prev1_x{};
    std::array<float, D_CTX> prev2_c{}, prev1_c{};
    bool prev2_valid = false, prev1_valid = false;
    WelfordStats mag_stats{};
    float err_ctx_ema = 0.25f;
    float e1_amb_ema = 0.50f, e2_amb_ema = 0.50f;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

    explicit FixedBilinearAgent(uint64_t seed) : rng(seed) {
        net.init(rng); alt_head.init(rng);
        w_mag[D_OBS + D_CTX] = 1.0f;
    }
    std::string name() const override { return "BASE_FIXED_BILINEAR"; }
    void reset_ops_counter() override { total_ops = 0.0; ops_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<FixedBilinearAgent>(*this); }

    std::array<float, D_OUT> eval_h2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c) const {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = W_h2[o][D_OBS + D_CTX];
            for (int i = 0; i < D_OBS; ++i) acc += W_h2[o][i] * x[i];
            for (int i = 0; i < D_CTX; ++i) acc += W_h2[o][D_OBS + i] * c[i];
            y[o] = acc;
        }
        return y;
    }
    float eval_mag(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c) const {
        float acc = w_mag[D_OBS + D_CTX];
        for (int i = 0; i < D_OBS; ++i) acc += w_mag[i] * x[i];
        for (int i = 0; i < D_CTX; ++i) acc += w_mag[D_OBS + i] * c[i];
        return acc;
    }
    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        pred.y_pred_1 = net.predict(obs_only.x_obs, obs_only.c_obs, &ops);
        pred.y_pred_2 = alt_head.predict(obs_only.x_obs, obs_only.c_obs, &ops);
        pred.y_horizon2 = eval_h2(obs_only.x_obs, obs_only.c_obs);
        bool c_present = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        float mode_sep = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
        pred.p_mode1 = c_present
            ? clampf(1.0f - 0.5f * err_ctx_ema, 0.001f, 0.999f)
            : clampf(e2_amb_ema / std::max(1e-4f, e1_amb_ema + e2_amb_ema), 0.001f, 0.999f);
        float unc_est = c_present ? err_ctx_ema : std::max(0.5f * (e1_amb_ema + e2_amb_ema), mode_sep);
        pred.uncertainty = clampf(unc_est, 0.001f, 1.5f);
        float mag_hat = eval_mag(obs_only.x_obs, obs_only.c_obs);
        pred.priority = clampf(0.75f * sigmoidf(mag_stats.z_score(mag_hat)) + 0.25f * clampf(unc_est, 0.0f, 1.0f), 0.0f, 1.0f);
        total_ops += ops; ++ops_ticks;
        return pred;
    }
    void observe(const AgentInput& input, uint64_t) override {
        if (!input.has_input) return;
        double ops = 0.0;
        if (input.has_consequence) {
            mag_stats.update(input.consequence_mag);
            auto y1 = net.predict(input.x_obs, input.c_obs, &ops);
            auto y2 = alt_head.predict(input.x_obs, input.c_obs, &ops);
            bool c_present = (norm2<D_CTX>(input.c_obs) > 0.1f);
            float e1 = 0.5f * (1.0f - cosine_sim<D_OUT>(y1, input.y_obs));
            float e2 = 0.5f * (1.0f - cosine_sim<D_OUT>(y2, input.y_obs));
            if (c_present) {
                err_ctx_ema = 0.92f * err_ctx_ema + 0.08f * e1;
            } else {
                e1_amb_ema = 0.90f * e1_amb_ema + 0.10f * e1;
                e2_amb_ema = 0.90f * e2_amb_ema + 0.10f * e2;
            }
            if (!c_present && mse<D_OUT>(y2, input.y_obs) < mse<D_OUT>(y1, input.y_obs)) {
                alt_head.update(input.x_obs, input.c_obs, input.y_obs, 0.012f, 1e-4f, &ops);
            } else {
                net.update(input.x_obs, input.c_obs, input.y_obs, 0.012f, 1e-4f, &ops);
                if (c_present) alt_head.update(input.x_obs, input.c_obs, input.y_obs, 0.004f, 1e-4f, &ops);
            }
            float mag_err = input.consequence_mag - eval_mag(input.x_obs, input.c_obs);
            w_mag[D_OBS + D_CTX] += 0.03f * mag_err;
            for (int i = 0; i < D_OBS; ++i) w_mag[i] += 0.03f * mag_err * input.x_obs[i];
            for (int i = 0; i < D_CTX; ++i) w_mag[D_OBS + i] += 0.03f * mag_err * input.c_obs[i];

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
        total_ops += ops; ++ops_ticks;
    }
    void quiet_step(uint64_t) override { ++ops_ticks; }
    AgentStats stats() const override {
        AgentStats st{}; st.num_nodes = 1;
        st.total_params = 2 * SlowBilinearManifoldTanh<RANK>::param_count() + (D_OUT + 1) * (D_OBS + D_CTX + 1);
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = static_cast<float>(RANK);
        return st;
    }
};

// Baseline 4: BASE_GRU_ONLINE (H=48, W=8 truncated BPTT, Adam)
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
        std::array<float, H> W{}, mW{}, vW{};
        float b = 0.0f, mb = 0.0f, vb = 0.0f;
    };
    struct StepCache {
        std::array<float, D_IN> in{};
        std::array<float, H> h_prev{}, z{}, r{}, n{}, h{}, rh{}, un_rh{};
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
        float sx = 1.0f / std::sqrt(static_cast<float>(D_IN)), sh = 1.0f / std::sqrt(static_cast<float>(H));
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
        init_gate(gz, rng, -0.5f); init_gate(gr, rng, 0.0f); init_gate(gn, rng, 0.0f);
        init_head(hy1, rng); init_head(hy2, rng); init_head(hh2, rng);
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
                                  const std::array<float, D_IN>& in, const std::array<float, H>& h_prev, double* ops) {
        StepCache sc{}; sc.valid = true; sc.in = in; sc.h_prev = h_prev;
        for (int i = 0; i < H; ++i) {
            float az = gz.b[i], ar = gr.b[i];
            for (int j = 0; j < D_IN; ++j) { az += gz.W[i][j] * in[j]; ar += gr.W[i][j] * in[j]; }
            for (int j = 0; j < H; ++j) { az += gz.U[i][j] * h_prev[j]; ar += gr.U[i][j] * h_prev[j]; }
            sc.z[i] = sigmoidf(az); sc.r[i] = sigmoidf(ar); sc.rh[i] = sc.r[i] * h_prev[i];
        }
        for (int i = 0; i < H; ++i) {
            float an = gn.b[i];
            for (int j = 0; j < D_IN; ++j) an += gn.W[i][j] * in[j];
            float u = 0.0f;
            for (int j = 0; j < H; ++j) u += gn.U[i][j] * sc.rh[j];
            sc.un_rh[i] = u; sc.n[i] = std::tanh(an + u);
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
    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;
        double ops = 0.0;
        auto sc = forward_step(gz, gr, gn, make_in(obs_only), h_curr, &ops);
        pred.y_pred_1 = eval_out(hy1, sc.h);
        pred.y_pred_2 = eval_out(hy2, sc.h);
        pred.y_horizon2 = eval_out(hh2, sc.h);
        pred.p_mode1 = clampf(sigmoidf(eval_scalar(hp, sc.h)), 0.02f, 0.99f);
        pred.uncertainty = clampf(sigmoidf(eval_scalar(hunc, sc.h)), 0.01f, 1.0f);
        pred.priority = clampf(sigmoidf(eval_scalar(hprio, sc.h)), 0.01f, 1.0f);
        ops += static_cast<double>(3 * D_OUT * H + 3 * H);
        total_ops += ops; ++ops_ticks;
        return pred;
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
        float g = sigmoidf(eval_scalar(hs, h)) - target;
        adam_step(hs.b, hs.mb, hs.vb, g, lr, b1c, b2c, 0.0f);
        for (int i = 0; i < H; ++i) adam_step(hs.W[i], hs.mW[i], hs.vW[i], g * h[i], lr, b1c, b2c, 1e-4f);
    }
    void observe(const AgentInput& input, uint64_t) override {
        double ops = 0.0;
        StepCache sc = forward_step(gz, gr, gn, make_in(input), h_curr, &ops);
        h_curr = sc.h;
        ring[ring_pos] = sc;
        int cur_idx = ring_pos;
        ring_pos = (ring_pos + 1) % W_BPTT;
        if (!input.has_input || !input.has_consequence) { total_ops += ops; ++ops_ticks; return; }

        ++adam_t;
        float b1c = 1.0f - std::pow(0.9f, static_cast<float>(adam_t));
        float b2c = 1.0f - std::pow(0.999f, static_cast<float>(adam_t));
        float lr = 0.005f;
        auto y1 = eval_out(hy1, sc.h), y2 = eval_out(hy2, sc.h);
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
        float e_norm = clampf(std::sqrt(mse<D_OUT>(y1, input.y_obs)), 0.0f, 1.0f);
        update_scalar(hp, sc.h, c_present ? clampf(1.0f - e_norm, 0.05f, 0.98f) : 0.5f, lr, b1c, b2c);
        update_scalar(hunc, sc.h, e_norm, lr, b1c, b2c);
        update_scalar(hprio, sc.h, clampf(0.25f * input.consequence_mag + 0.3f * e_norm, 0.05f, 1.0f), lr, b1c, b2c);

        int t2_idx = (cur_idx - 2 + W_BPTT) % W_BPTT;
        std::array<float, H> dh_t2{};
        if (ring[t2_idx].valid) {
            auto yh = eval_out(hh2, ring[t2_idx].h);
            std::array<float, D_OUT> errh{};
            for (int o = 0; o < D_OUT; ++o) errh[o] = 0.35f * (yh[o] - input.y_obs[o]);
            update_head(hh2, ring[t2_idx].h, errh, dh_t2, lr, b1c, b2c);
        }

        std::array<std::array<float, D_IN>, H> dWz{}, dWr{}, dWn{};
        std::array<std::array<float, H>, H> dUz{}, dUr{}, dUn{};
        std::array<float, H> dbz{}, dbr{}, dbn{};
        std::array<float, H> dh = dh_cur;
        for (int step = 0; step < W_BPTT; ++step) {
            int idx = (cur_idx - step + W_BPTT) % W_BPTT;
            const StepCache& cstep = ring[idx];
            if (!cstep.valid) break;
            if (step == 2) for (int i = 0; i < H; ++i) dh[i] += dh_t2[i];
            std::array<float, H> dan{}, daz{}, dar{}, dh_prev{};
            for (int i = 0; i < H; ++i) {
                dh_prev[i] = (1.0f - cstep.z[i]) * dh[i];
                float dn = cstep.z[i] * dh[i];
                dan[i] = dn * (1.0f - cstep.n[i] * cstep.n[i]);
                daz[i] = (cstep.n[i] - cstep.h_prev[i]) * dh[i] * cstep.z[i] * (1.0f - cstep.z[i]);
            }
            for (int j = 0; j < H; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < H; ++i) acc += gn.U[i][j] * dan[i];
                dh_prev[j] += acc * cstep.r[j];
                dar[j] = acc * cstep.h_prev[j] * cstep.r[j] * (1.0f - cstep.r[j]);
            }
            for (int j = 0; j < H; ++j) {
                float az = 0.0f, ar = 0.0f;
                for (int i = 0; i < H; ++i) { az += gz.U[i][j] * daz[i]; ar += gr.U[i][j] * dar[i]; }
                dh_prev[j] += az + ar;
            }
            for (int i = 0; i < H; ++i) {
                dbz[i] += daz[i]; dbr[i] += dar[i]; dbn[i] += dan[i];
                for (int j = 0; j < D_IN; ++j) {
                    dWz[i][j] += daz[i] * cstep.in[j]; dWr[i][j] += dar[i] * cstep.in[j]; dWn[i][j] += dan[i] * cstep.in[j];
                }
                for (int j = 0; j < H; ++j) {
                    dUz[i][j] += daz[i] * cstep.h_prev[j]; dUr[i][j] += dar[i] * cstep.h_prev[j]; dUn[i][j] += dan[i] * cstep.rh[j];
                }
            }
            dh = dh_prev;
            ops += static_cast<double>(6 * H * (D_IN + H));
        }
        float gn2 = 0.0f;
        for (int i = 0; i < H; ++i) {
            gn2 += dbz[i]*dbz[i] + dbr[i]*dbr[i] + dbn[i]*dbn[i];
            for (int j = 0; j < D_IN; ++j) gn2 += dWz[i][j]*dWz[i][j] + dWr[i][j]*dWr[i][j] + dWn[i][j]*dWn[i][j];
            for (int j = 0; j < H; ++j) gn2 += dUz[i][j]*dUz[i][j] + dUr[i][j]*dUr[i][j] + dUn[i][j]*dUn[i][j];
        }
        float sc_g = (std::sqrt(gn2) > 5.0f) ? (5.0f / std::sqrt(gn2)) : 1.0f;
        auto apply_gate = [&](Gate& g, const std::array<std::array<float, D_IN>, H>& dW,
                              const std::array<std::array<float, H>, H>& dU, const std::array<float, H>& db) {
            for (int i = 0; i < H; ++i) {
                adam_step(g.b[i], g.mb[i], g.vb[i], sc_g * db[i], lr, b1c, b2c, 0.0f);
                for (int j = 0; j < D_IN; ++j) adam_step(g.W[i][j], g.mW[i][j], g.vW[i][j], sc_g * dW[i][j], lr, b1c, b2c, 1e-4f);
                for (int j = 0; j < H; ++j) adam_step(g.U[i][j], g.mU[i][j], g.vU[i][j], sc_g * dU[i][j], lr, b1c, b2c, 1e-4f);
            }
        };
        apply_gate(gz, dWz, dUz, dbz); apply_gate(gr, dWr, dUr, dbr); apply_gate(gn, dWn, dUn, dbn);
        total_ops += ops; ++ops_ticks;
    }
    void quiet_step(uint64_t tick) override { AgentInput qi{}; qi.has_input = false; observe(qi, tick); }
    AgentStats stats() const override {
        AgentStats st{}; st.num_nodes = 1;
        size_t gate_p = static_cast<size_t>(H * D_IN + H * H + H);
        st.total_params = 3 * gate_p + 3 * static_cast<size_t>(D_OUT * (H + 1)) + 3 * static_cast<size_t>(H + 1);
        st.state_bytes = sizeof(*this);
        st.active_ops_per_tick = (ops_ticks > 0) ? (total_ops / static_cast<double>(ops_ticks)) : 0.0;
        st.effective_rank = static_cast<float>(H);
        return st;
    }
};

// Baseline 5: BASE_BAYES_SMOOTHER
class BaseBayesSmoother final : public IAgent {
public:
    static constexpr int M = 96;
    struct StateComp {
        bool active = false, has_ctx = false;
        std::array<float, D_OBS> mu_x{}; std::array<float, D_CTX> mu_c{};
        float count = 0.0f;
        std::array<std::array<float, D_OBS + 1>, D_OUT> W{};
    };
    Rng rng;
    std::array<StateComp, M> comps{};
    int num_active = 0;
    std::array<std::array<float, M>, M> T{};
    std::array<float, M> bel_curr{};
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    explicit BaseBayesSmoother(uint64_t seed = 230001ULL) : rng(seed) {
        for (int i = 0; i < M; ++i) {
            bel_curr[i] = 1.0f / static_cast<float>(M);
            for (int j = 0; j < M; ++j) T[i][j] = 1.0f / static_cast<float>(M);
        }
    }
    std::string name() const override { return "BASE_BAYES_SMOOTHER"; }
    void reset_ops_counter() override { total_ops = 0.0; total_ticks = 0; }
    std::unique_ptr<IAgent> clone() const override { return std::make_unique<BaseBayesSmoother>(*this); }

    std::array<float, D_OUT> comp_pred(const StateComp& comp, const std::array<float, D_OBS>& x) const {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = comp.W[o][D_OBS];
            for (int d = 0; d < D_OBS; ++d) acc += comp.W[o][d] * x[d];
            y[o] = acc;
        }
        normalize_inplace<D_OUT>(y);
        return y;
    }
    std::array<float, M> compute_lik(const AgentInput& in) const {
        std::array<float, M> lik{}, logs{};
        bool q_has_ctx = (norm2<D_CTX>(in.c_obs) > 0.1f);
        float max_log = -1e9f;
        for (int i = 0; i < num_active; ++i) {
            float d2 = sq_dist<D_OBS>(in.x_obs, comps[i].mu_x) / 0.12f;
            if (q_has_ctx && comps[i].has_ctx) d2 += sq_dist<D_CTX>(in.c_obs, comps[i].mu_c) / 0.08f;
            else if (q_has_ctx != comps[i].has_ctx) d2 += 3.0f;
            logs[i] = -0.5f * d2;
            if (logs[i] > max_log) max_log = logs[i];
        }
        float sum = 0.0f;
        for (int i = 0; i < num_active; ++i) { lik[i] = std::exp(logs[i] - max_log); sum += lik[i]; }
        if (sum > 1e-12f) for (int i = 0; i < num_active; ++i) lik[i] /= sum;
        return lik;
    }
    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input || num_active == 0) return pred;
        std::array<float, M> prior{};
        float uni = 0.35f / static_cast<float>(std::max(1, num_active));
        for (int k = 0; k < num_active; ++k) {
            float acc = 0.0f;
            for (int j = 0; j < num_active; ++j) acc += bel_curr[j] * T[j][k];
            prior[k] = uni + 0.65f * acc + 1e-4f;
        }
        auto lik = compute_lik(obs_only);
        std::array<float, M> post{};
        float psum = 0.0f;
        for (int k = 0; k < num_active; ++k) { post[k] = prior[k] * lik[k] + 1e-9f; psum += post[k]; }
        for (int k = 0; k < num_active; ++k) post[k] /= psum;
        total_ops += num_active * (num_active + D_OBS + D_CTX) * 2;
        int top1 = 0, top2 = 0;
        for (int k = 1; k < num_active; ++k) {
            if (post[k] > post[top1]) { top2 = top1; top1 = k; }
            else if (k != top1 && (top2 == top1 || post[k] > post[top2])) top2 = k;
        }
        auto y1 = comp_pred(comps[top1], obs_only.x_obs);
        auto y2 = comp_pred(comps[top2], obs_only.x_obs);
        std::array<float, D_OUT> y_mix{};
        float ent = 0.0f;
        for (int k = 0; k < num_active; ++k) {
            if (post[k] < 1e-4f) continue;
            ent -= post[k] * std::log(post[k]);
            auto yk = comp_pred(comps[k], obs_only.x_obs);
            for (int o = 0; o < D_OUT; ++o) y_mix[o] += post[k] * yk[o];
        }
        normalize_inplace<D_OUT>(y_mix);
        pred.y_pred_1 = (post[top1] > 0.25f) ? y1 : y_mix;
        pred.y_pred_2 = y2;
        pred.p_mode1 = clampf(post[top1] / std::max(post[top1] + post[top2], 1e-6f), 0.0f, 1.0f);
        pred.uncertainty = clampf(ent / std::log(static_cast<float>(std::max(2, num_active))), 0.0f, 1.0f);
        pred.priority = pred.uncertainty;
        std::array<float, M> bel1{}, bel2{};
        for (int k = 0; k < num_active; ++k) for (int j = 0; j < num_active; ++j) bel1[k] += post[j] * T[j][k];
        for (int k = 0; k < num_active; ++k) for (int j = 0; j < num_active; ++j) bel2[k] += bel1[j] * T[j][k];
        std::array<float, D_OUT> yh2{};
        for (int k = 0; k < num_active; ++k) {
            if (bel2[k] < 1e-4f) continue;
            auto yk = comp_pred(comps[k], comps[k].mu_x);
            for (int o = 0; o < D_OUT; ++o) yh2[o] += bel2[k] * yk[o];
        }
        normalize_inplace<D_OUT>(yh2);
        pred.y_horizon2 = yh2;
        return pred;
    }
    void observe(const AgentInput& full_input, uint64_t) override {
        if (!full_input.has_input) return;
        bool q_has_ctx = (norm2<D_CTX>(full_input.c_obs) > 0.1f);
        int best = -1; float best_d2 = 1e9f;
        for (int i = 0; i < num_active; ++i) {
            float d2 = sq_dist<D_OBS>(full_input.x_obs, comps[i].mu_x);
            if (q_has_ctx && comps[i].has_ctx) d2 += sq_dist<D_CTX>(full_input.c_obs, comps[i].mu_c);
            else if (q_has_ctx != comps[i].has_ctx) d2 += 1.5f;
            if (d2 < best_d2) { best_d2 = d2; best = i; }
        }
        if ((best < 0 || best_d2 > 0.22f) && num_active < M) {
            best = num_active++;
            comps[best].active = true; comps[best].mu_x = full_input.x_obs; comps[best].mu_c = full_input.c_obs;
            comps[best].has_ctx = q_has_ctx; comps[best].count = 1.0f;
            for (int o = 0; o < D_OUT; ++o) for (int d = 0; d <= D_OBS; ++d) comps[best].W[o][d] = rng.normal(0.0f, 0.05f);
        }
        std::array<float, M> prior{}, new_bel{};
        for (int k = 0; k < num_active; ++k) {
            float acc = 1e-4f;
            for (int j = 0; j < num_active; ++j) acc += bel_curr[j] * T[j][k];
            prior[k] = acc;
        }
        auto lik = compute_lik(full_input);
        float psum = 0.0f;
        for (int k = 0; k < num_active; ++k) { new_bel[k] = prior[k] * lik[k] + 1e-9f; psum += new_bel[k]; }
        for (int k = 0; k < num_active; ++k) new_bel[k] /= psum;
        for (int j = 0; j < num_active; ++j) {
            if (bel_curr[j] < 1e-3f) continue;
            float row_sum = 0.0f;
            for (int k = 0; k < num_active; ++k) {
                T[j][k] = 0.92f * T[j][k] + 0.08f * (bel_curr[j] * new_bel[k] * num_active);
                row_sum += T[j][k];
            }
            if (row_sum > 1e-9f) for (int k = 0; k < num_active; ++k) T[j][k] /= row_sum;
        }
        bel_curr = new_bel;
        if (best >= 0) {
            auto& cp = comps[best];
            float eta = 0.05f / (1.0f + 0.05f * cp.count);
            for (int d = 0; d < D_OBS; ++d) cp.mu_x[d] = (1.0f - eta) * cp.mu_x[d] + eta * full_input.x_obs[d];
            if (q_has_ctx && cp.has_ctx) for (int d = 0; d < D_CTX; ++d) cp.mu_c[d] = (1.0f - eta) * cp.mu_c[d] + eta * full_input.c_obs[d];
            cp.count += 1.0f;
            if (full_input.has_consequence) {
                float lr = 0.25f * std::min(full_input.consequence_mag, 2.0f);
                float inv_x = 1.0f / (dot<D_OBS>(full_input.x_obs, full_input.x_obs) + 1.0f);
                for (int o = 0; o < D_OUT; ++o) {
                    float pred = cp.W[o][D_OBS];
                    for (int d = 0; d < D_OBS; ++d) pred += cp.W[o][d] * full_input.x_obs[d];
                    float err = pred - full_input.y_obs[o];
                    for (int d = 0; d < D_OBS; ++d) cp.W[o][d] -= lr * (err * full_input.x_obs[d] * inv_x + 0.002f * cp.W[o][d]);
                    cp.W[o][D_OBS] -= lr * (err * inv_x + 0.001f * cp.W[o][D_OBS]);
                }
            }
        }
        total_ops += num_active * num_active * 4;
    }
    void quiet_step(uint64_t) override { ++total_ticks; }
    AgentStats stats() const override {
        AgentStats st{}; st.num_nodes = num_active;
        st.total_params = static_cast<size_t>(num_active * (D_OBS + D_CTX + D_OUT * (D_OBS + 1)) + M * M);
        st.state_bytes = sizeof(BaseBayesSmoother);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        return st;
    }
};

// ============================================================================
// Unified Curriculum Harness & Phase D 6-Arm Factorial
// ============================================================================
struct CurriculumMetrics {
    std::string agent_name;
    double wall_ms = 0.0;
    float cond_cos = 0.0f, ambig_bimodal_cos = 0.0f, ambig_p1_err = 0.0f, ambig_unc_gap = 0.0f;
    int fam_delta_nodes = 0;
    float fam_prio = 0.0f;
    float comp_ho_entity_cos = 0.0f, comp_ho_combo_cos = 0.0f, comp_ho_cos = 0.0f, comp_seen_cos = 0.0f;
    float traj_h2_cos = 0.0f, traj_mid_cos = 0.0f, traj_rev_cos = 0.0f;
    float rare_cos = 0.0f, rare_prio = 0.0f, rare_p1 = 0.0f, seen_prio = 0.0f, seen_p1 = 0.0f, rare_prio_vs_prob_sep = 0.0f;
    float rev_adapt_cos = 0.0f, unflipped_ret_cos = 0.0f;
    int noise_node_bloat = 0;
    float post_noise_cond_cos = 0.0f, post_noise_rare_cos = 0.0f;
    AgentStats final_stats{};
};

struct QuietArmMetrics {
    std::string model_name;
    std::string arm_name;
    float comp_ho_before = 0.0f, comp_ho_after = 0.0f, yield_comp_vs_paused = 0.0f;
    float acq20_online_cos = 0.0f, acq20_late_cos = 0.0f, acq20_post_probe_cos = 0.0f, yield_acq_vs_paused = 0.0f;
    int final_nodes = 0;
};

struct SeedResult {
    uint64_t seed = 0;
    std::vector<CurriculumMetrics> agents;
    std::vector<QuietArmMetrics> quiet_arms_mgpg;
    std::vector<QuietArmMetrics> quiet_arms_hybrid;
};

inline AgentInput make_query(const WorldStep& st) {
    AgentInput q = st.input;
    q.has_consequence = false;
    q.y_obs.fill(0.0f);
    q.consequence_mag = 0.0f;
    return q;
}

struct WorldStream {
    std::vector<WorldStep> phaseA_train, phaseA_fam, phaseA_probe_cond, phaseA_probe_ambig;
    std::vector<WorldStep> phaseB_train, phaseB_probe, phaseB_seen_probe;
    std::vector<WorldStep> phaseC_main, phaseC_rare_probe, phaseC_seen_probe;
    std::vector<std::array<WorldStep, 3>> phaseC_traj_probe, phaseC_contradict, phaseC_contradict_probe;
    std::vector<WorldStep> phaseC_rev_train, phaseC_rev_probe, phaseC_unflipped_probe;
    std::vector<WorldStep> phaseC_noise, phaseC_post_noise_probe;
    std::vector<WorldStep> quiet_shuffled_noise, acq20_trials, acq20_probe;
};

WorldStream generate_world_stream(uint64_t seed) {
    MorphoWorld world(seed);
    Rng sched_rng(seed + 1000ULL);
    WorldStream ws;

    // Phase A train: 10 sweeps of (e=0..7, c=0..3) + 10 sweeps of ambiguous(e=0..7, deliver=true), shuffled
    {
        std::vector<std::pair<int, int>> pairs;
        for (int sw = 0; sw < 10; ++sw) {
            for (int e = 0; e < 8; ++e) {
                for (int c = 0; c < 4; ++c) pairs.push_back({e, c});
                pairs.push_back({e, -1});
            }
        }
        for (int i = static_cast<int>(pairs.size()) - 1; i > 0; --i) {
            int j = sched_rng.randint(0, i + 1);
            std::swap(pairs[i], pairs[j]);
        }
        int step_cnt = 0;
        for (auto [e, c] : pairs) {
            if (c >= 0) ws.phaseA_train.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false));
            else ws.phaseA_train.push_back(world.step_ambiguous(e, true));
            if (++step_cnt % 25 == 0) ws.phaseA_train.push_back(world.step_quiet());
        }
    }

    for (int i = 0; i < 120; ++i) {
        ws.phaseA_fam.push_back(world.step_conditional(i % 4, (i / 4) % 2, TrialKind::FAMILIAR_REDUNDANT, false));
    }
    for (int e = 0; e < 8; ++e) {
        for (int c = 0; c < 4; ++c) ws.phaseA_probe_cond.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true));
    }
    for (int r = 0; r < 3; ++r) {
        for (int e = 0; e < 8; ++e) ws.phaseA_probe_ambig.push_back(world.step_ambiguous(e, false));
    }

    // Phase B train: 8 sweeps (e=0..7, c=0..3) + 18 sweeps (e=0..5, c=4..5), shuffled -> 472 steps
    {
        std::vector<std::pair<int, int>> pairs;
        for (int sw = 0; sw < 8; ++sw)
            for (int e = 0; e < 8; ++e)
                for (int c = 0; c < 4; ++c) pairs.push_back({e, c});
        for (int sw = 0; sw < 18; ++sw)
            for (int e = 0; e < 6; ++e)
                for (int c = 4; c < 6; ++c) pairs.push_back({e, c});
        for (int i = static_cast<int>(pairs.size()) - 1; i > 0; --i) {
            int j = sched_rng.randint(0, i + 1);
            std::swap(pairs[i], pairs[j]);
        }
        for (auto [e, c] : pairs) ws.phaseB_train.push_back(world.step_conditional(e, c, TrialKind::COMP_TRAIN, false));
    }
    for (int e = 8; e < 12; ++e) {
        for (int c = 0; c < 4; ++c) ws.phaseB_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
    }
    for (int e = 6; e < 8; ++e) {
        for (int c = 4; c < 6; ++c) ws.phaseB_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
    }
    for (int e = 0; e < 6; ++e) {
        for (int c = 4; c < 6; ++c) ws.phaseB_seen_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_TRAIN, true));
    }

    // Phase D datasets
    for (int i = 0; i < 200; ++i) ws.quiet_shuffled_noise.push_back(world.step_noise_distractor());
    for (int i = 0; i < 20; ++i) {
        ws.acq20_trials.push_back(world.step_conditional(8 + (i % 4), 4 + ((i / 4) % 2), TrialKind::COMP_TRAIN, false));
    }
    for (int e = 8; e < 12; ++e) {
        for (int c = 4; c < 6; ++c) ws.acq20_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
    }

    // Phase C1: 180 blocks of 3-step trajectories + conditional refresh + ~3% rare exception (22 rare steps)
    for (int i = 0; i < 180; ++i) {
        auto ep = world.generate_trajectory_episode(i % 2, false, false);
        for (int s = 0; s < 3; ++s) ws.phaseC_main.push_back(ep[s]);
        ws.phaseC_main.push_back(world.step_conditional(i % 8, (i / 8) % 4, TrialKind::CONDITIONAL_SEEN, false));
        if ((i % 8) == 3) ws.phaseC_main.push_back(world.step_rare_exception(false));
        if ((i % 15) == 7) ws.phaseC_main.push_back(world.step_quiet());
    }
    for (int i = 0; i < 12; ++i) ws.phaseC_traj_probe.push_back(world.generate_trajectory_episode(i % 2, false, true));
    for (int i = 0; i < 10; ++i) ws.phaseC_rare_probe.push_back(world.step_rare_exception(true));
    for (int i = 0; i < 24; ++i) ws.phaseC_seen_probe.push_back(world.step_conditional(i % 8, (i / 8) % 4, TrialKind::CONDITIONAL_SEEN, true));

    // Phase C2: Contradiction episodes
    for (int i = 0; i < 2; ++i) ws.phaseC_contradict.push_back(world.generate_trajectory_episode(0, true, false));
    for (int i = 0; i < 6; ++i) ws.phaseC_contradict_probe.push_back(world.generate_trajectory_episode(0, true, true));

    // Phase C3: Temporal Reversal (context 1 flips!)
    world.reversal_active = true;
    for (int sw = 0; sw < 4; ++sw) {
        for (int e = 0; e < 8; ++e) {
            ws.phaseC_rev_train.push_back(world.step_conditional(e, 1, TrialKind::REVERSAL_ACTIVE, false));
            int c_other = (e % 3 == 0) ? 0 : ((e % 3 == 1) ? 2 : 3);
            ws.phaseC_rev_train.push_back(world.step_conditional(e, c_other, TrialKind::REVERSAL_UNFLIPPED, false));
        }
    }
    for (int r = 0; r < 2; ++r)
        for (int e = 0; e < 8; ++e) ws.phaseC_rev_probe.push_back(world.step_conditional(e, 1, TrialKind::REVERSAL_ACTIVE, true));
    for (int e = 0; e < 8; ++e)
        for (int c : {0, 2, 3}) ws.phaseC_unflipped_probe.push_back(world.step_conditional(e, c, TrialKind::REVERSAL_UNFLIPPED, true));

    // Phase C4: 200 Irreducible Noise Distractors
    for (int i = 0; i < 200; ++i) ws.phaseC_noise.push_back(world.step_noise_distractor());
    for (int e = 0; e < 8; ++e)
        for (int c : {0, 2, 3}) ws.phaseC_post_noise_probe.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true));

    return ws;
}

CurriculumMetrics run_curriculum(IAgent& agent, const WorldStream& ws, std::unique_ptr<IAgent>* out_phaseB_ckpt = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    CurriculumMetrics m{};
    m.agent_name = agent.name();
    uint64_t clk = 0;

    // Phase A
    for (const auto& st : ws.phaseA_train) {
        if (st.input.has_input) { (void)agent.predict(make_query(st), clk); agent.observe(st.input, clk++); }
        else agent.quiet_step(clk++);
    }
    int nodes_before_fam = agent.stats().num_nodes;
    double fam_prio_sum = 0.0;
    for (const auto& st : ws.phaseA_fam) {
        auto p = agent.predict(make_query(st), clk);
        fam_prio_sum += p.priority;
        agent.observe(st.input, clk++);
    }
    m.fam_delta_nodes = agent.stats().num_nodes - nodes_before_fam;
    m.fam_prio = static_cast<float>(fam_prio_sum / ws.phaseA_fam.size());

    for (int q = 0; q < 3; ++q) agent.quiet_step(clk++);

    double sum_cond = 0.0, sum_uc = 0.0;
    for (const auto& st : ws.phaseA_probe_cond) {
        auto p = agent.predict(make_query(st), clk);
        sum_cond += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        sum_uc += p.uncertainty;
    }
    m.cond_cos = static_cast<float>(sum_cond / ws.phaseA_probe_cond.size());
    float mean_uc = static_cast<float>(sum_uc / ws.phaseA_probe_cond.size());

    double sum_amb = 0.0, sum_pe = 0.0, sum_ua = 0.0;
    for (const auto& st : ws.phaseA_probe_ambig) {
        auto p = agent.predict(make_query(st), clk);
        sum_amb += bimodal_best_cos(p, st.truth);
        sum_pe += std::abs(p.p_mode1 - st.truth.true_p_mode1);
        sum_ua += p.uncertainty;
    }
    m.ambig_bimodal_cos = static_cast<float>(sum_amb / ws.phaseA_probe_ambig.size());
    m.ambig_p1_err = static_cast<float>(sum_pe / ws.phaseA_probe_ambig.size());
    m.ambig_unc_gap = static_cast<float>(sum_ua / ws.phaseA_probe_ambig.size()) - mean_uc;

    // Phase B
    for (const auto& st : ws.phaseB_train) {
        (void)agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    if (out_phaseB_ckpt) *out_phaseB_ckpt = agent.clone();

    // 60 natural quiet consolidation ticks before Phase B probe
    for (int q = 0; q < 60; ++q) agent.quiet_step(clk++);

    double sum_ent = 0.0, sum_cmb = 0.0;
    int cnt_ent = 0, cnt_cmb = 0;
    for (const auto& st : ws.phaseB_probe) {
        auto p = agent.predict(make_query(st), clk);
        float cs = cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        if (st.truth.entity_id >= 8) { sum_ent += cs; ++cnt_ent; }
        else { sum_cmb += cs; ++cnt_cmb; }
    }
    m.comp_ho_entity_cos = static_cast<float>(sum_ent / std::max(1, cnt_ent));
    m.comp_ho_combo_cos = static_cast<float>(sum_cmb / std::max(1, cnt_cmb));
    m.comp_ho_cos = static_cast<float>((sum_ent + sum_cmb) / std::max(1, cnt_ent + cnt_cmb));

    double sum_seen_b = 0.0;
    for (const auto& st : ws.phaseB_seen_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_seen_b += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
    }
    m.comp_seen_cos = static_cast<float>(sum_seen_b / ws.phaseB_seen_probe.size());

    // Phase C1
    for (const auto& st : ws.phaseC_main) {
        if (st.input.has_input) { (void)agent.predict(make_query(st), clk); agent.observe(st.input, clk++); }
        else agent.quiet_step(clk++);
    }
    for (int q = 0; q < 3; ++q) agent.quiet_step(clk++);

    {
        double sum_h2 = 0.0, sum_mid = 0.0;
        for (const auto& ep : ws.phaseC_traj_probe) {
            auto snap = agent.clone();
            uint64_t pclk = clk;
            auto p0 = snap->predict(make_query(ep[0]), pclk);
            sum_h2 += cosine_sim<D_OUT>(p0.y_horizon2, ep[0].truth.y_true_h2);
            snap->observe(make_query(ep[0]), pclk++);
            auto p1 = snap->predict(make_query(ep[1]), pclk);
            sum_mid += cosine_sim<D_OUT>(p1.y_pred_1, ep[1].truth.y_true_1);
        }
        m.traj_h2_cos = static_cast<float>(sum_h2 / ws.phaseC_traj_probe.size());
        m.traj_mid_cos = static_cast<float>(sum_mid / ws.phaseC_traj_probe.size());
    }

    double sum_rc = 0.0, sum_rp = 0.0, sum_rp1 = 0.0, sum_sp = 0.0, sum_sp1 = 0.0;
    for (const auto& st : ws.phaseC_rare_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_rc += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        sum_rp += p.priority; sum_rp1 += p.p_mode1;
    }
    for (const auto& st : ws.phaseC_seen_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_sp += p.priority; sum_sp1 += p.p_mode1;
    }
    m.rare_cos = static_cast<float>(sum_rc / ws.phaseC_rare_probe.size());
    m.rare_prio = static_cast<float>(sum_rp / ws.phaseC_rare_probe.size());
    m.rare_p1 = static_cast<float>(sum_rp1 / ws.phaseC_rare_probe.size());
    m.seen_prio = static_cast<float>(sum_sp / ws.phaseC_seen_probe.size());
    m.seen_p1 = static_cast<float>(sum_sp1 / ws.phaseC_seen_probe.size());
    m.rare_prio_vs_prob_sep = (m.rare_prio - m.seen_prio) - (m.rare_p1 - m.seen_p1);

    // Phase C2: Contradiction & retrospective revision
    for (const auto& ep : ws.phaseC_contradict) {
        for (int s = 0; s < 3; ++s) { (void)agent.predict(make_query(ep[s]), clk); agent.observe(ep[s].input, clk++); }
    }
    {
        double sum_rev = 0.0;
        for (const auto& ep : ws.phaseC_contradict_probe) {
            auto snap = agent.clone();
            uint64_t pclk = clk;
            (void)snap->predict(make_query(ep[0]), pclk);
            snap->observe(make_query(ep[0]), pclk++);
            auto p1 = snap->predict(make_query(ep[1]), pclk);
            sum_rev += cosine_sim<D_OUT>(p1.y_pred_1, ep[2].truth.y_true_1);
        }
        m.traj_rev_cos = static_cast<float>(sum_rev / ws.phaseC_contradict_probe.size());
    }

    // Phase C3: Temporal Reversal
    for (const auto& st : ws.phaseC_rev_train) {
        (void)agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    for (int q = 0; q < 3; ++q) agent.quiet_step(clk++);

    double sum_ra = 0.0, sum_ur = 0.0;
    for (const auto& st : ws.phaseC_rev_probe) {
        sum_ra += cosine_sim<D_OUT>(agent.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
    }
    for (const auto& st : ws.phaseC_unflipped_probe) {
        sum_ur += cosine_sim<D_OUT>(agent.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
    }
    m.rev_adapt_cos = static_cast<float>(sum_ra / ws.phaseC_rev_probe.size());
    m.unflipped_ret_cos = static_cast<float>(sum_ur / ws.phaseC_unflipped_probe.size());

    // Phase C4: 200 Noise Distractors
    int nodes_pre_noise = agent.stats().num_nodes;
    for (const auto& st : ws.phaseC_noise) {
        (void)agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    m.noise_node_bloat = agent.stats().num_nodes - nodes_pre_noise;
    for (int q = 0; q < 3; ++q) agent.quiet_step(clk++);

    double sum_pn = 0.0, sum_pr = 0.0;
    for (const auto& st : ws.phaseC_post_noise_probe) {
        sum_pn += cosine_sim<D_OUT>(agent.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
    }
    for (const auto& st : ws.phaseC_rare_probe) {
        sum_pr += cosine_sim<D_OUT>(agent.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
    }
    m.post_noise_cond_cos = static_cast<float>(sum_pn / ws.phaseC_post_noise_probe.size());
    m.post_noise_rare_cos = static_cast<float>(sum_pr / ws.phaseC_rare_probe.size());
    m.final_stats = agent.stats();

    auto t1 = std::chrono::steady_clock::now();
    m.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return m;
}

template <typename TAgent>
std::vector<QuietArmMetrics> run_phaseD_6arm(const TAgent& base_ckpt, uint64_t seed, const WorldStream& ws) {
    struct ArmSpec { std::string name; int quiet_ticks; int mode; bool use_noise; };
    const std::vector<ArmSpec> specs = {
        {"SILENT_ACTIVE",            200, 0, false},
        {"PAUSED_CTRL",                0, 1, false},
        {"FROZEN_PLAST_STRUCT",      200, 2, false},
        {"SHUFFLED_NOISE_QUIET",     200, 3, false},
        {"UNIFORM_REPLAY",           200, 4, false},
        {"FILTERED_PRIORITY_REPLAY", 200, 5, false}
    };

    std::vector<QuietArmMetrics> results;
    float paused_comp = 0.0f, paused_acq = 0.0f;

    for (const auto& sp : specs) {
        TAgent fork = base_ckpt;
        fork.rng.reseed(seed + 90000ULL);
        fork.cfg.quiet_mode = sp.mode;

        uint64_t clk = 5000;
        double sum_before = 0.0;
        for (const auto& st : ws.phaseB_probe) {
            sum_before += cosine_sim<D_OUT>(fork.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
        }
        float comp_before = static_cast<float>(sum_before / ws.phaseB_probe.size());

        for (int t = 0; t < sp.quiet_ticks; ++t) {
            if (sp.use_noise) {
                // SHUFFLED_NOISE_QUIET: matched activity on shuffled noise (for MGPG_V2/Hybrid, feed shuffled noise stream)
                (void)fork.predict(make_query(ws.quiet_shuffled_noise[t]), clk);
                fork.observe(ws.quiet_shuffled_noise[t].input, clk++);
            } else {
                fork.quiet_step(clk++);
            }
        }

        // Restore online defaults for post-quiet acquisition
        fork.cfg.quiet_mode = 0;
        if constexpr (std::is_same_v<TAgent, TCAMMGPGHybridAgent>) fork.cfg.use_quiet_consol = true;

        double sum_after = 0.0;
        for (const auto& st : ws.phaseB_probe) {
            sum_after += cosine_sim<D_OUT>(fork.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
        }
        float comp_after = static_cast<float>(sum_after / ws.phaseB_probe.size());

        double sum_acq_all = 0.0, sum_acq_late = 0.0;
        for (int i = 0; i < static_cast<int>(ws.acq20_trials.size()); ++i) {
            auto p = fork.predict(make_query(ws.acq20_trials[i]), clk);
            float cs = cosine_sim<D_OUT>(p.y_pred_1, ws.acq20_trials[i].truth.y_true_1);
            sum_acq_all += cs;
            if (i >= 10) sum_acq_late += cs;
            fork.observe(ws.acq20_trials[i].input, clk++);
        }
        double sum_post = 0.0;
        for (const auto& st : ws.acq20_probe) {
            sum_post += cosine_sim<D_OUT>(fork.predict(make_query(st), clk).y_pred_1, st.truth.y_true_1);
        }

        QuietArmMetrics qm{};
        qm.model_name = fork.name();
        qm.arm_name = sp.name;
        qm.comp_ho_before = comp_before;
        qm.comp_ho_after = comp_after;
        qm.acq20_online_cos = static_cast<float>(sum_acq_all / ws.acq20_trials.size());
        qm.acq20_late_cos = static_cast<float>(sum_acq_late / std::max(1, static_cast<int>(ws.acq20_trials.size()) - 10));
        qm.acq20_post_probe_cos = static_cast<float>(sum_post / ws.acq20_probe.size());
        qm.final_nodes = fork.stats().num_nodes;
        if (sp.name == "PAUSED_CTRL") { paused_comp = qm.comp_ho_after; paused_acq = qm.acq20_online_cos; }
        results.push_back(qm);
    }
    for (auto& r : results) {
        r.yield_comp_vs_paused = r.comp_ho_after - paused_comp;
        r.yield_acq_vs_paused = r.acq20_online_cos - paused_acq;
    }
    return results;
}

SeedResult run_seed(uint64_t seed) {
    WorldStream ws = generate_world_stream(seed);
    SeedResult res{};
    res.seed = seed;

    std::vector<std::unique_ptr<IAgent>> agents;
    // 4 Upgraded Candidate Families
    agents.push_back(std::make_unique<TCAMV2Agent>(seed + 11));
    agents.push_back(std::make_unique<MGPGV2Agent>(seed + 22));
    agents.push_back(std::make_unique<HTLFV2Agent>(seed + 33, HTLFV2Agent::LawMode::LEARNED_GATE));
    agents.push_back(std::make_unique<TCAMMGPGHybridAgent>(seed + 44, HybridConfig{true, true, 0}));
    // 5 Strong Fair Baselines
    agents.push_back(std::make_unique<BaseFlatKNN>());
    agents.push_back(std::make_unique<VanillaGNGPredAgent>(seed + 55));
    agents.push_back(std::make_unique<FixedBilinearAgent>(seed + 66));
    agents.push_back(std::make_unique<GRUOnlineAgent>(seed + 77));
    agents.push_back(std::make_unique<BaseBayesSmoother>(seed + 88));
    // 5 Key Ablations
    agents.push_back(std::make_unique<HTLFV2Agent>(seed + 33, HTLFV2Agent::LawMode::STATIC_HETERO));
    agents.push_back(std::make_unique<HTLFV2Agent>(seed + 33, HTLFV2Agent::LawMode::HOMOG_FAST));
    agents.push_back(std::make_unique<HTLFV2Agent>(seed + 33, HTLFV2Agent::LawMode::SHAM_SWITCH));
    agents.push_back(std::make_unique<TCAMMGPGHybridAgent>(seed + 44, HybridConfig{false, true, 0}));
    agents.push_back(std::make_unique<TCAMMGPGHybridAgent>(seed + 44, HybridConfig{true, false, 0}));

    std::unique_ptr<IAgent> mgpg_ckpt, hybrid_ckpt;
    for (size_t i = 0; i < agents.size(); ++i) {
        std::unique_ptr<IAgent>* ckpt_ptr = nullptr;
        if (i == 1) ckpt_ptr = &mgpg_ckpt;
        else if (i == 3) ckpt_ptr = &hybrid_ckpt;
        res.agents.push_back(run_curriculum(*agents[i], ws, ckpt_ptr));
    }

    if (auto* mp = dynamic_cast<MGPGV2Agent*>(mgpg_ckpt.get())) {
        res.quiet_arms_mgpg = run_phaseD_6arm(*mp, seed, ws);
    }
    if (auto* hp = dynamic_cast<TCAMMGPGHybridAgent*>(hybrid_ckpt.get())) {
        res.quiet_arms_hybrid = run_phaseD_6arm(*hp, seed, ws);
    }
    return res;
}

} // namespace so19_v2

int main(int argc, char** argv) {
    using namespace so19_v2;

    uint64_t seed_start = 230401ULL;
    int seed_count = 4;
    std::string out_path =
        "experiments/EXP-0012-regenerative-computational-media/results/so19_unified_v2_discovery.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 2 < argc) {
            seed_start = std::stoull(argv[++i]);
            seed_count = std::stoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--seeds <start> <count>] [--out <json_path>]\n", argv[0]);
            return 1;
        }
    }

    std::vector<uint64_t> seeds;
    for (int i = 0; i < seed_count; ++i) seeds.push_back(seed_start + static_cast<uint64_t>(i));

    auto t_start = std::chrono::steady_clock::now();
    std::vector<SeedResult> all_res;
    all_res.reserve(seeds.size());
    for (uint64_t s : seeds) all_res.push_back(run_seed(s));
    auto t_end = std::chrono::steady_clock::now();
    double total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    const int n_seeds = static_cast<int>(all_res.size());
    const int n_agents = static_cast<int>(all_res[0].agents.size());

    auto mean_ag = [&](int a, auto getter) {
        double s = 0.0;
        for (int i = 0; i < n_seeds; ++i) s += static_cast<double>(getter(all_res[i].agents[a]));
        return s / n_seeds;
    };
    auto sd_ag = [&](int a, auto getter) {
        double m = mean_ag(a, getter), v = 0.0;
        for (int i = 0; i < n_seeds; ++i) {
            double d = static_cast<double>(getter(all_res[i].agents[a])) - m;
            v += d * d;
        }
        return std::sqrt(v / std::max(1, n_seeds - 1));
    };

    std::printf("=== SO-19 Unified Morphogenetic v2 Suite (%d seeds: %llu..%llu) | wall: %.1f ms ===\n\n",
                n_seeds, static_cast<unsigned long long>(seeds.front()),
                static_cast<unsigned long long>(seeds.back()), total_wall_ms);

    std::printf("%-22s | cond  ambig pCalE uncGp famdN | cmpHO entHO cmbHO | trjH2 trjMd trjRv | rare  rarP1 rarPr prSep | revAd unflip ns dN postNs | nodes   ops/tk    KB\n",
                "Model");
    std::printf("%s\n", std::string(166, '-').c_str());
    for (int a = 0; a < n_agents; ++a) {
        const auto& nm = all_res[0].agents[a].agent_name;
        std::printf("%-22s | %.3f %.3f %.3f %+.3f %+5.1f | %.3f %.3f %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f %+.3f | %.3f  %.3f %+5.1f  %.3f | %5.1f %8.0f %5.0f\n",
            nm.c_str(),
            mean_ag(a, [](const auto& m){ return m.cond_cos; }),
            mean_ag(a, [](const auto& m){ return m.ambig_bimodal_cos; }),
            mean_ag(a, [](const auto& m){ return m.ambig_p1_err; }),
            mean_ag(a, [](const auto& m){ return m.ambig_unc_gap; }),
            mean_ag(a, [](const auto& m){ return m.fam_delta_nodes; }),
            mean_ag(a, [](const auto& m){ return m.comp_ho_cos; }),
            mean_ag(a, [](const auto& m){ return m.comp_ho_entity_cos; }),
            mean_ag(a, [](const auto& m){ return m.comp_ho_combo_cos; }),
            mean_ag(a, [](const auto& m){ return m.traj_h2_cos; }),
            mean_ag(a, [](const auto& m){ return m.traj_mid_cos; }),
            mean_ag(a, [](const auto& m){ return m.traj_rev_cos; }),
            mean_ag(a, [](const auto& m){ return m.rare_cos; }),
            mean_ag(a, [](const auto& m){ return m.rare_p1; }),
            mean_ag(a, [](const auto& m){ return m.rare_prio; }),
            mean_ag(a, [](const auto& m){ return m.rare_prio_vs_prob_sep; }),
            mean_ag(a, [](const auto& m){ return m.rev_adapt_cos; }),
            mean_ag(a, [](const auto& m){ return m.unflipped_ret_cos; }),
            mean_ag(a, [](const auto& m){ return m.noise_node_bloat; }),
            mean_ag(a, [](const auto& m){ return m.post_noise_cond_cos; }),
            mean_ag(a, [](const auto& m){ return m.final_stats.num_nodes; }),
            mean_ag(a, [](const auto& m){ return m.final_stats.active_ops_per_tick; }),
            mean_ag(a, [](const auto& m){ return m.final_stats.state_bytes / 1024.0; }));
    }

    auto print_phaseD = [&](const char* title, auto vec_getter) {
        const auto& v0 = vec_getter(all_res[0]);
        int n_arms = static_cast<int>(v0.size());
        std::printf("\n=== Phase D (200 quiet ticks + 20 acq trials): %s ===\n", title);
        std::printf("%-25s | cmpBefore cmpAfter yieldCmp | acq20All acq20Late acqPost yieldAcq | nodes\n", "Arm");
        std::printf("%s\n", std::string(100, '-').c_str());
        for (int k = 0; k < n_arms; ++k) {
            auto mq = [&](auto f) {
                double s = 0.0;
                for (int i = 0; i < n_seeds; ++i) s += static_cast<double>(f(vec_getter(all_res[i])[k]));
                return s / n_seeds;
            };
            std::printf("%-25s |   %.4f   %.4f  %+.4f |   %.4f    %.4f   %.4f %+.4f | %5.1f\n",
                v0[k].arm_name.c_str(),
                mq([](const auto& q){ return q.comp_ho_before; }),
                mq([](const auto& q){ return q.comp_ho_after; }),
                mq([](const auto& q){ return q.yield_comp_vs_paused; }),
                mq([](const auto& q){ return q.acq20_online_cos; }),
                mq([](const auto& q){ return q.acq20_late_cos; }),
                mq([](const auto& q){ return q.acq20_post_probe_cos; }),
                mq([](const auto& q){ return q.yield_acq_vs_paused; }),
                mq([](const auto& q){ return q.final_nodes; }));
        }
    };

    print_phaseD("MGPG_V2", [](const SeedResult& r) -> const auto& { return r.quiet_arms_mgpg; });
    print_phaseD("TCAM_MGPG_HYBRID", [](const SeedResult& r) -> const auto& { return r.quiet_arms_hybrid; });

    // JSON Export
    auto parent = std::filesystem::path(out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream jf(out_path);
    if (!jf) {
        std::fprintf(stderr, "ERROR: failed to open %s\n", out_path.c_str());
        return 1;
    }
    jf << std::fixed << std::setprecision(5);
    jf << "{\n";
    jf << "  \"experiment\": \"SO-19_Unified_Morpho_v2\",\n";
    jf << "  \"seeds\": [";
    for (int i = 0; i < n_seeds; ++i) jf << seeds[i] << (i + 1 < n_seeds ? ", " : "");
    jf << "],\n";
    jf << "  \"total_wall_ms\": " << total_wall_ms << ",\n";
    jf << "  \"agents_summary\": [\n";
    for (int a = 0; a < n_agents; ++a) {
        const auto& m0 = all_res[0].agents[a];
        jf << "    {\n      \"name\": \"" << m0.agent_name << "\",\n";
        auto emit = [&](const char* k, auto g, bool comma = true) {
            jf << "      \"" << k << "\": {\"mean\": " << mean_ag(a, g) << ", \"sd\": " << sd_ag(a, g) << "}"
               << (comma ? "," : "") << "\n";
        };
        emit("cond_cos", [](const auto& m){ return m.cond_cos; });
        emit("ambig_bimodal_cos", [](const auto& m){ return m.ambig_bimodal_cos; });
        emit("ambig_p1_err", [](const auto& m){ return m.ambig_p1_err; });
        emit("ambig_unc_gap", [](const auto& m){ return m.ambig_unc_gap; });
        emit("fam_delta_nodes", [](const auto& m){ return m.fam_delta_nodes; });
        emit("fam_prio", [](const auto& m){ return m.fam_prio; });
        emit("comp_ho_cos", [](const auto& m){ return m.comp_ho_cos; });
        emit("comp_ho_entity_cos", [](const auto& m){ return m.comp_ho_entity_cos; });
        emit("comp_ho_combo_cos", [](const auto& m){ return m.comp_ho_combo_cos; });
        emit("comp_seen_cos", [](const auto& m){ return m.comp_seen_cos; });
        emit("traj_h2_cos", [](const auto& m){ return m.traj_h2_cos; });
        emit("traj_mid_cos", [](const auto& m){ return m.traj_mid_cos; });
        emit("traj_rev_cos", [](const auto& m){ return m.traj_rev_cos; });
        emit("rare_cos", [](const auto& m){ return m.rare_cos; });
        emit("rare_prio", [](const auto& m){ return m.rare_prio; });
        emit("rare_p1", [](const auto& m){ return m.rare_p1; });
        emit("seen_prio", [](const auto& m){ return m.seen_prio; });
        emit("seen_p1", [](const auto& m){ return m.seen_p1; });
        emit("rare_prio_vs_prob_sep", [](const auto& m){ return m.rare_prio_vs_prob_sep; });
        emit("rev_adapt_cos", [](const auto& m){ return m.rev_adapt_cos; });
        emit("unflipped_ret_cos", [](const auto& m){ return m.unflipped_ret_cos; });
        emit("noise_node_bloat", [](const auto& m){ return m.noise_node_bloat; });
        emit("post_noise_cond_cos", [](const auto& m){ return m.post_noise_cond_cos; });
        emit("post_noise_rare_cos", [](const auto& m){ return m.post_noise_rare_cos; });
        emit("wall_ms", [](const auto& m){ return m.wall_ms; });
        jf << "      \"resources\": {\"nodes\": " << mean_ag(a, [](const auto& m){ return m.final_stats.num_nodes; })
           << ", \"edges\": " << mean_ag(a, [](const auto& m){ return m.final_stats.num_edges; })
           << ", \"splits\": " << mean_ag(a, [](const auto& m){ return m.final_stats.num_splits; })
           << ", \"merges\": " << mean_ag(a, [](const auto& m){ return m.final_stats.num_merges; })
           << ", \"prunes\": " << mean_ag(a, [](const auto& m){ return m.final_stats.num_prunes; })
           << ", \"total_params\": " << mean_ag(a, [](const auto& m){ return m.final_stats.total_params; })
           << ", \"state_bytes\": " << m0.final_stats.state_bytes
           << ", \"active_ops_per_tick\": " << mean_ag(a, [](const auto& m){ return m.final_stats.active_ops_per_tick; })
           << ", \"effective_rank\": " << mean_ag(a, [](const auto& m){ return m.final_stats.effective_rank; }) << "}\n";
        jf << "    }" << (a + 1 < n_agents ? "," : "") << "\n";
    }
    jf << "  ],\n";

    auto emit_phaseD_json = [&](const char* key, auto vec_getter, bool comma) {
        const auto& v0 = vec_getter(all_res[0]);
        int n_arms = static_cast<int>(v0.size());
        jf << "  \"" << key << "\": [\n";
        for (int k = 0; k < n_arms; ++k) {
            auto mq = [&](auto f) {
                double s = 0.0;
                for (int i = 0; i < n_seeds; ++i) s += static_cast<double>(f(vec_getter(all_res[i])[k]));
                return s / n_seeds;
            };
            auto sq = [&](auto f) {
                double m = mq(f), v = 0.0;
                for (int i = 0; i < n_seeds; ++i) {
                    double d = static_cast<double>(f(vec_getter(all_res[i])[k])) - m;
                    v += d * d;
                }
                return std::sqrt(v / std::max(1, n_seeds - 1));
            };
            jf << "    {\n      \"arm\": \"" << v0[k].arm_name << "\",\n";
            jf << "      \"comp_ho_before\": {\"mean\": " << mq([](const auto& q){ return q.comp_ho_before; })
               << ", \"sd\": " << sq([](const auto& q){ return q.comp_ho_before; }) << "},\n";
            jf << "      \"comp_ho_after\": {\"mean\": " << mq([](const auto& q){ return q.comp_ho_after; })
               << ", \"sd\": " << sq([](const auto& q){ return q.comp_ho_after; }) << "},\n";
            jf << "      \"yield_comp_vs_paused\": " << mq([](const auto& q){ return q.yield_comp_vs_paused; }) << ",\n";
            jf << "      \"acq20_online_cos\": {\"mean\": " << mq([](const auto& q){ return q.acq20_online_cos; })
               << ", \"sd\": " << sq([](const auto& q){ return q.acq20_online_cos; }) << "},\n";
            jf << "      \"acq20_late_cos\": {\"mean\": " << mq([](const auto& q){ return q.acq20_late_cos; })
               << ", \"sd\": " << sq([](const auto& q){ return q.acq20_late_cos; }) << "},\n";
            jf << "      \"acq20_post_probe_cos\": {\"mean\": " << mq([](const auto& q){ return q.acq20_post_probe_cos; })
               << ", \"sd\": " << sq([](const auto& q){ return q.acq20_post_probe_cos; }) << "},\n";
            jf << "      \"yield_acq_vs_paused\": " << mq([](const auto& q){ return q.yield_acq_vs_paused; }) << ",\n";
            jf << "      \"final_nodes\": " << mq([](const auto& q){ return q.final_nodes; }) << "\n";
            jf << "    }" << (k + 1 < n_arms ? "," : "") << "\n";
        }
        jf << "  ]" << (comma ? "," : "") << "\n";
    };

    emit_phaseD_json("phase_d_mgpg_v2", [](const SeedResult& r) -> const auto& { return r.quiet_arms_mgpg; }, true);
    emit_phaseD_json("phase_d_hybrid", [](const SeedResult& r) -> const auto& { return r.quiet_arms_hybrid; }, false);
    jf << "}\n";
    jf.close();
    std::printf("\nSaved JSON summary to %s\n", out_path.c_str());
    return 0;
}
