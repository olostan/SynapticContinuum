// ============================================================================
// SO-19 Vivarium v2 Native Runtime: HYBRID (TCAM_MGPG_HYBRID)
// ============================================================================
// Combines TCAM_V2's bounded SoA EventSlab causal DAG + spatial neighborhood
// retrieval (with O(1) stamp deduplication) + reverse-message retrospective
// credit revision + deduplicated ExceptionBank WITH MGPG_V2's complementary
// slow tanh-bilinear manifold S + distance-calibrated F/S gating + quiet
// EventSlab -> S consolidation + zero-bloat noise gating, coupled to the
// continuous multi-regime MorphoWorldDriver with full SC19V2 dynamic-morphology
// checkpointing, RamTelemetryRing gzip telemetry, and live typed SC19 controls.
//
// Compile (M5 Pro):
//   clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra \
//     -Wno-unused-parameter -lz -Isrc src/so19_vivarium_hybrid.cpp \
//     -o build/so19_vivarium_hybrid
// ============================================================================

#include "so19_morpho_world.hpp"
#include "so19_vivarium_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace so19;
using namespace so19viv;

static constexpr const char* SUBSTRATE_NAME = "SO19_HYBRID_V2";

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

// ============================================================================
// Typed Law Profiles & Dynamic Steering Parameterization for HYBRID
// ============================================================================
struct HybridLawParams {
    double rev_strength = 1.0;   // >0 enables retrospective_revise
    double s_weight = 1.0;       // 0 = fast_only, 1 = standard F/S gating
    double f_gate_sigma = 0.22;  // distance-calibrated F/S gating width
    double lr_s_scale = 1.0;     // slow manifold S learning rate multiplier
    double lr_node_scale = 1.0;  // spatial node prototype adaptation multiplier
    double sprout_thresh = 0.30; // residual error threshold for node sprouting
    int consol_reps = 5;         // quiet EventSlab -> S consolidation reps
};

inline bool lookup_hybrid_law(const std::string& law, HybridLawParams& out) {
    if (law == "default" || law == "hybrid" || law == "tcam_mgpg_hybrid") {
        out = {1.0, 1.0, 0.22, 1.0, 1.0, 0.30, 5};
        return true;
    }
    if (law == "no_reverse") {
        out = {0.0, 1.0, 0.22, 1.0, 1.0, 0.30, 5};
        return true;
    }
    if (law == "no_consol") {
        out = {1.0, 1.0, 0.22, 1.0, 1.0, 0.30, 0};
        return true;
    }
    if (law == "fast_only") {
        out = {1.0, 0.0, 1e3, 0.0, 1.25, 0.25, 0};
        return true;
    }
    if (law == "slow_consol" || law == "quiet_consol") {
        out = {1.0, 1.0, 0.14, 1.60, 0.80, 0.35, 7};
        return true;
    }
    if (law == "oja_bcm") {
        out = {1.0, 0.85, 0.26, 0.90, 1.35, 0.26, 4};
        return true;
    }
    if (law == "predictive_hebb") {
        out = {1.0, 1.15, 0.28, 1.50, 1.15, 0.28, 6};
        return true;
    }
    return false;
}

inline HybridLawParams resolve_hybrid_law(const Sc19ControlState& ctrl) {
    HybridLawParams base{};
    if (!lookup_hybrid_law(ctrl.active_law, base)) {
        lookup_hybrid_law("default", base);
    }
    if (!ctrl.blend_law_target.empty() && ctrl.law_blend_alpha > 0.0) {
        HybridLawParams tgt{};
        if (lookup_hybrid_law(ctrl.blend_law_target, tgt)) {
            double a = std::clamp(ctrl.law_blend_alpha, 0.0, 1.0);
            double b = 1.0 - a;
            base.rev_strength = b * base.rev_strength + a * tgt.rev_strength;
            base.s_weight = b * base.s_weight + a * tgt.s_weight;
            base.f_gate_sigma = b * base.f_gate_sigma + a * tgt.f_gate_sigma;
            base.lr_s_scale = b * base.lr_s_scale + a * tgt.lr_s_scale;
            base.lr_node_scale = b * base.lr_node_scale + a * tgt.lr_node_scale;
            base.sprout_thresh = b * base.sprout_thresh + a * tgt.sprout_thresh;
            base.consol_reps = static_cast<int>(std::llround(b * base.consol_reps + a * tgt.consol_reps));
        }
    }
    return base;
}

// ============================================================================
// Slow Consolidated Factorized Bilinear Manifold S (Tanh + Adam)
// ============================================================================
template <int R>
struct SlowBilinearManifoldTanh {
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
            y[o] = std::tanh(ay);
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
        if (lr <= 0.0f) return;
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
            float yt = std::tanh(ay);
            err[o] = (yt - y_target[o]) * (1.0f - yt * yt);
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
        if (ops) {
            *ops += static_cast<double>(3 * R * (D_OBS + D_CTX + 1 + D_OUT));
        }
    }

    float effective_rank() const {
        std::array<std::array<double, D_OUT>, D_OUT> G{};
        double tr = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            for (int j = i; j < D_OUT; ++j) {
                double s = 0.0;
                for (int r = 0; r < R; ++r) s += double(U[i][r]) * double(U[j][r]);
                G[i][j] = G[j][i] = s;
            }
            tr += G[i][i];
        }
        if (tr < 1e-12) return 1.0f;
        double tr2 = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            for (int j = 0; j < D_OUT; ++j) tr2 += G[i][j] * G[i][j];
        }
        return static_cast<float>((tr * tr) / std::max(1e-12, tr2));
    }

    double weight_norm2() const {
        double acc = 0.0;
        for (int r = 0; r < R; ++r) {
            acc += double(b_v[r]) * double(b_v[r]);
            for (float v : V[r]) acc += double(v) * double(v);
            for (float v : W[r]) acc += double(v) * double(v);
        }
        for (int o = 0; o < D_OUT; ++o) {
            acc += double(b[o]) * double(b[o]);
            for (float v : U[o]) acc += double(v) * double(v);
        }
        return acc;
    }

    bool all_finite() const {
        for (int r = 0; r < R; ++r) {
            if (!std::isfinite(b_v[r]) || !std::isfinite(mbv[r]) || !std::isfinite(vbv[r])) return false;
            for (int i = 0; i < D_OBS; ++i) {
                if (!std::isfinite(V[r][i]) || !std::isfinite(mV[r][i]) || !std::isfinite(vV[r][i])) return false;
            }
            for (int i = 0; i < D_CTX; ++i) {
                if (!std::isfinite(W[r][i]) || !std::isfinite(mW[r][i]) || !std::isfinite(vW[r][i])) return false;
            }
        }
        for (int o = 0; o < D_OUT; ++o) {
            if (!std::isfinite(b[o]) || !std::isfinite(mb[o]) || !std::isfinite(vb[o])) return false;
            for (int r = 0; r < R; ++r) {
                if (!std::isfinite(U[o][r]) || !std::isfinite(mU[o][r]) || !std::isfinite(vU[o][r])) return false;
            }
        }
        return true;
    }

    void serialize(ByteWriter& w) const {
        w.write_pod(V);
        w.write_pod(b_v);
        w.write_pod(W);
        w.write_pod(U);
        w.write_pod(b);
        w.write_pod(mV);
        w.write_pod(vV);
        w.write_pod(mbv);
        w.write_pod(vbv);
        w.write_pod(mW);
        w.write_pod(vW);
        w.write_pod(mU);
        w.write_pod(vU);
        w.write_pod(mb);
        w.write_pod(vb);
        w.write_pod(adam_t);
    }

    void deserialize(ByteReader& r) {
        r.read_pod(V);
        r.read_pod(b_v);
        r.read_pod(W);
        r.read_pod(U);
        r.read_pod(b);
        r.read_pod(mV);
        r.read_pod(vV);
        r.read_pod(mbv);
        r.read_pod(vbv);
        r.read_pod(mW);
        r.read_pod(vW);
        r.read_pod(mU);
        r.read_pod(vU);
        r.read_pod(mb);
        r.read_pod(vb);
        r.read_pod(adam_t);
    }
};

// ============================================================================
// Continuous Multi-Regime MorphoWorld Driver (identical schedule to MGPG/HTLF)
// ============================================================================
struct MorphoWorldDriver {
    static constexpr int64_t CYCLE_LEN = 1000;

    MorphoWorld world;
    Rng sched_rng;
    int64_t cycle_idx = 0;
    int64_t cycle_tick = 0;
    std::array<WorldStep, 3> traj_buf{};
    int32_t traj_buf_len = 0;
    int32_t traj_buf_pos = 0;
    int32_t current_regime = 0;

    void init(uint64_t seed) {
        world = MorphoWorld(seed);
        sched_rng = Rng(seed + 10000ULL);
        cycle_idx = 0;
        cycle_tick = 0;
        traj_buf = {};
        traj_buf_len = 0;
        traj_buf_pos = 0;
        current_regime = 0;
    }

    WorldStep next_step() {
        if (traj_buf_pos < traj_buf_len) {
            WorldStep ws = traj_buf[traj_buf_pos++];
            advance_cycle();
            return ws;
        }
        traj_buf_len = 0;
        traj_buf_pos = 0;

        WorldStep ws{};
        if (cycle_tick < 200) {
            current_regime = 0;
            double u = sched_rng.uniform01();
            if (u < 0.15) {
                int e = sched_rng.randint(0, 4);
                int c = sched_rng.randint(0, 2);
                ws = world.step_conditional(e, c, TrialKind::FAMILIAR_REDUNDANT, false);
            } else if (u < 0.30) {
                int e = sched_rng.randint(0, 8);
                ws = world.step_ambiguous(e, true);
            } else {
                int e = sched_rng.randint(0, 8);
                int c = sched_rng.randint(0, 4);
                ws = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
            }
        } else if (cycle_tick < 300) {
            current_regime = 1;
            ws = world.step_quiet();
        } else if (cycle_tick < 500) {
            current_regime = 2;
            double u = sched_rng.uniform01();
            if (u < 0.15) {
                int br = sched_rng.randint(0, 2);
                traj_buf = world.generate_trajectory_episode(br, false, false);
                traj_buf_len = 3;
                traj_buf_pos = 1;
                ws = traj_buf[0];
            } else if (u < 0.70) {
                int e = sched_rng.randint(0, 6);
                int c = sched_rng.randint(4, 6);
                ws = world.step_conditional(e, c, TrialKind::COMP_TRAIN, false);
            } else {
                int e = sched_rng.randint(0, 8);
                int c = sched_rng.randint(0, 4);
                ws = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
            }
        } else if (cycle_tick < 580) {
            current_regime = 1;
            ws = world.step_quiet();
        } else if (cycle_tick < 760) {
            if (cycle_tick == 580) {
                world.reversal_active = !world.reversal_active;
            }
            current_regime = 3;
            double u = sched_rng.uniform01();
            if (u < 0.50) {
                int e = sched_rng.randint(0, 8);
                ws = world.step_conditional(e, world.reversed_ctx, TrialKind::REVERSAL_ACTIVE, false);
            } else {
                int e = sched_rng.randint(0, 8);
                static constexpr int cs[3] = {0, 2, 3};
                int c = cs[sched_rng.randint(0, 3)];
                ws = world.step_conditional(e, c, TrialKind::REVERSAL_UNFLIPPED, false);
            }
        } else if (cycle_tick < 840) {
            current_regime = 4;
            double u = sched_rng.uniform01();
            if (u < 0.25) {
                ws = world.step_rare_exception(false);
            } else if (u < 0.65) {
                int br = sched_rng.randint(0, 2);
                bool contradict = sched_rng.uniform01() < 0.20;
                traj_buf = world.generate_trajectory_episode(br, contradict, false);
                traj_buf_len = 3;
                traj_buf_pos = 1;
                ws = traj_buf[0];
            } else {
                int e = sched_rng.randint(0, 8);
                int c = sched_rng.randint(0, 4);
                ws = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
            }
        } else if (cycle_tick < 920) {
            current_regime = 5;
            double u = sched_rng.uniform01();
            if (u < 0.85) {
                ws = world.step_noise_distractor();
            } else {
                int e = sched_rng.randint(0, 4);
                int c = sched_rng.randint(0, 2);
                ws = world.step_conditional(e, c, TrialKind::FAMILIAR_REDUNDANT, false);
            }
        } else {
            current_regime = 1;
            ws = world.step_quiet();
        }
        advance_cycle();
        return ws;
    }

    void advance_cycle() {
        cycle_tick++;
        if (cycle_tick >= CYCLE_LEN) {
            cycle_tick = 0;
            cycle_idx++;
        }
    }

    static void serialize_step(ByteWriter& w, const WorldStep& s) {
        w.write_pod(s.tick);
        uint8_t hi = s.input.has_input ? 1 : 0;
        uint8_t hc = s.input.has_consequence ? 1 : 0;
        w.write_pod(hi);
        w.write_pod(s.input.x_obs);
        w.write_pod(s.input.c_obs);
        w.write_pod(hc);
        w.write_pod(s.input.y_obs);
        w.write_pod(s.input.consequence_mag);
        int32_t tk = static_cast<int32_t>(s.truth.kind);
        int32_t eid = static_cast<int32_t>(s.truth.entity_id);
        int32_t cid = static_cast<int32_t>(s.truth.ctx_id);
        uint8_t bm = s.truth.is_bimodal ? 1 : 0;
        uint8_t rr = s.truth.is_rare ? 1 : 0;
        uint8_t ct = s.truth.is_contradiction ? 1 : 0;
        uint8_t ho = s.truth.is_heldout ? 1 : 0;
        w.write_pod(tk);
        w.write_pod(eid);
        w.write_pod(cid);
        w.write_pod(bm);
        w.write_pod(rr);
        w.write_pod(ct);
        w.write_pod(ho);
        w.write_pod(s.truth.y_true_1);
        w.write_pod(s.truth.y_true_2);
        w.write_pod(s.truth.true_p_mode1);
        w.write_pod(s.truth.y_true_h2);
    }

    static void deserialize_step(ByteReader& r, WorldStep& s) {
        r.read_pod(s.tick);
        uint8_t hi = 0, hc = 0;
        r.read_pod(hi);
        s.input.has_input = (hi != 0);
        r.read_pod(s.input.x_obs);
        r.read_pod(s.input.c_obs);
        r.read_pod(hc);
        s.input.has_consequence = (hc != 0);
        r.read_pod(s.input.y_obs);
        r.read_pod(s.input.consequence_mag);
        int32_t tk = 0, eid = -1, cid = -1;
        uint8_t bm = 0, rr = 0, ct = 0, ho = 0;
        r.read_pod(tk);
        r.read_pod(eid);
        r.read_pod(cid);
        r.read_pod(bm);
        r.read_pod(rr);
        r.read_pod(ct);
        r.read_pod(ho);
        s.truth.kind = static_cast<TrialKind>(tk);
        s.truth.entity_id = eid;
        s.truth.ctx_id = cid;
        s.truth.is_bimodal = (bm != 0);
        s.truth.is_rare = (rr != 0);
        s.truth.is_contradiction = (ct != 0);
        s.truth.is_heldout = (ho != 0);
        r.read_pod(s.truth.y_true_1);
        r.read_pod(s.truth.y_true_2);
        r.read_pod(s.truth.true_p_mode1);
        r.read_pod(s.truth.y_true_h2);
    }

    void serialize(ByteWriter& w) const {
        w.write_pod(world.rng.s);
        w.write_pod(world.tick);
        uint8_t rev = world.reversal_active ? 1 : 0;
        w.write_pod(rev);
        w.write_pod(world.reversed_ctx);
        w.write_pod(world.entity_factors);
        w.write_pod(world.entity_base_obs);
        w.write_pod(world.factor_obs_basis);
        w.write_pod(world.ctx_vecs);
        w.write_pod(world.W_ctx);
        w.write_pod(world.b_ctx);
        w.write_pod(world.rare_obs_cue);
        w.write_pod(world.rare_ctx_cue);
        w.write_pod(world.rare_outcome);
        w.write_pod(world.traj_prefix);
        w.write_pod(world.traj_mid);
        w.write_pod(world.traj_ctx);
        w.write_pod(world.traj_out);
        w.write_pod(world.traj_stage);
        w.write_pod(world.traj_branch);
        uint8_t tc = world.traj_contradict ? 1 : 0;
        w.write_pod(tc);

        w.write_pod(sched_rng.s);
        w.write_pod(cycle_idx);
        w.write_pod(cycle_tick);
        w.write_pod(traj_buf_len);
        w.write_pod(traj_buf_pos);
        for (int i = 0; i < 3; ++i) serialize_step(w, traj_buf[i]);
        w.write_pod(current_regime);
    }

    void deserialize(ByteReader& r) {
        r.read_pod(world.rng.s);
        r.read_pod(world.tick);
        uint8_t rev = 0;
        r.read_pod(rev);
        world.reversal_active = (rev != 0);
        r.read_pod(world.reversed_ctx);
        r.read_pod(world.entity_factors);
        r.read_pod(world.entity_base_obs);
        r.read_pod(world.factor_obs_basis);
        r.read_pod(world.ctx_vecs);
        r.read_pod(world.W_ctx);
        r.read_pod(world.b_ctx);
        r.read_pod(world.rare_obs_cue);
        r.read_pod(world.rare_ctx_cue);
        r.read_pod(world.rare_outcome);
        r.read_pod(world.traj_prefix);
        r.read_pod(world.traj_mid);
        r.read_pod(world.traj_ctx);
        r.read_pod(world.traj_out);
        r.read_pod(world.traj_stage);
        r.read_pod(world.traj_branch);
        uint8_t tc = 0;
        r.read_pod(tc);
        world.traj_contradict = (tc != 0);

        r.read_pod(sched_rng.s);
        r.read_pod(cycle_idx);
        r.read_pod(cycle_tick);
        r.read_pod(traj_buf_len);
        r.read_pod(traj_buf_pos);
        if (traj_buf_len < 0 || traj_buf_len > 3 || traj_buf_pos < 0 || traj_buf_pos > 3) {
            throw std::runtime_error("Corrupt MorphoWorldDriver trajectory cursor");
        }
        for (int i = 0; i < 3; ++i) deserialize_step(r, traj_buf[i]);
        r.read_pod(current_regime);
    }
};

inline void serialize_pred(ByteWriter& w, const AgentPrediction& p) {
    w.write_pod(p.y_pred_1);
    w.write_pod(p.y_pred_2);
    w.write_pod(p.p_mode1);
    w.write_pod(p.uncertainty);
    w.write_pod(p.priority);
    w.write_pod(p.y_horizon2);
}

inline void deserialize_pred(ByteReader& r, AgentPrediction& p) {
    r.read_pod(p.y_pred_1);
    r.read_pod(p.y_pred_2);
    r.read_pod(p.p_mode1);
    r.read_pod(p.uncertainty);
    r.read_pod(p.priority);
    r.read_pod(p.y_horizon2);
}

// ============================================================================
// HYBRID (TCAM_MGPG_HYBRID) Vivarium v2 Agent State
// ============================================================================
struct HybridRuntime {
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

        int32_t obs_head = 0, obs_count = 0, img_head = 0, img_count = 0;
        uint64_t next_uid = 1;

        void reset() {
            node_id.fill(UINT32_MAX);
            parent_id.fill(-1);
            parent_uid.fill(0);
            child_id.fill(-1);
            child_uid.fill(0);
            uid.fill(0);
            for (auto& v : z_obs) v.fill(0.0f);
            for (auto& v : c_obs) v.fill(0.0f);
            m_t.fill(0.0f);
            tick.fill(0);
            provenance.fill(PROV_OBSERVED);
            has_outcome.fill(false);
            for (auto& v : y_outcome) v.fill(0.0f);
            consequence_mag.fill(0.0f);
            credit_weight.fill(1.0f);
            obs_head = 0;
            obs_count = 0;
            img_head = 0;
            img_count = 0;
            next_uid = 1;
        }

        void serialize(ByteWriter& w) const {
            w.write_pod(obs_head);
            w.write_pod(obs_count);
            w.write_pod(img_head);
            w.write_pod(img_count);
            w.write_pod(next_uid);
            uint32_t active_cnt = 0;
            for (int i = 0; i < MAX_EVENTS; ++i) {
                if (uid[i] != 0) ++active_cnt;
            }
            w.write_pod(active_cnt);
            for (int32_t i = 0; i < MAX_EVENTS; ++i) {
                if (uid[i] == 0) continue;
                w.write_pod(i);
                w.write_pod(node_id[i]);
                w.write_pod(parent_id[i]);
                w.write_pod(parent_uid[i]);
                w.write_pod(child_id[i]);
                w.write_pod(child_uid[i]);
                w.write_pod(uid[i]);
                w.write_pod(z_obs[i]);
                w.write_pod(c_obs[i]);
                w.write_pod(m_t[i]);
                w.write_pod(tick[i]);
                w.write_pod(provenance[i]);
                uint8_t ho = has_outcome[i] ? 1 : 0;
                w.write_pod(ho);
                w.write_pod(y_outcome[i]);
                w.write_pod(consequence_mag[i]);
                w.write_pod(credit_weight[i]);
            }
        }

        void deserialize(ByteReader& r) {
            reset();
            r.read_pod(obs_head);
            r.read_pod(obs_count);
            r.read_pod(img_head);
            r.read_pod(img_count);
            r.read_pod(next_uid);
            if (obs_head < 0 || obs_head >= MAX_OBS_EVENTS ||
                obs_count < 0 || obs_count > MAX_OBS_EVENTS ||
                img_head < 0 || img_head >= MAX_IMG_SLOTS ||
                img_count < 0 || img_count > MAX_IMG_SLOTS) {
                throw std::runtime_error("Corrupt EventSlab cursors");
            }
            uint32_t active_cnt = 0;
            r.read_pod(active_cnt);
            if (active_cnt > static_cast<uint32_t>(MAX_EVENTS)) {
                throw std::runtime_error("Invalid EventSlab active_cnt");
            }
            for (uint32_t c = 0; c < active_cnt; ++c) {
                int32_t i = -1;
                r.read_pod(i);
                if (i < 0 || i >= MAX_EVENTS) {
                    throw std::runtime_error("Invalid EventSlab slot index");
                }
                r.read_pod(node_id[i]);
                r.read_pod(parent_id[i]);
                r.read_pod(parent_uid[i]);
                r.read_pod(child_id[i]);
                r.read_pod(child_uid[i]);
                r.read_pod(uid[i]);
                if (parent_id[i] < -1 || parent_id[i] >= MAX_EVENTS ||
                    child_id[i] < -1 || child_id[i] >= MAX_EVENTS ||
                    (node_id[i] != UINT32_MAX && node_id[i] >= static_cast<uint32_t>(N_MAX))) {
                    throw std::runtime_error("Corrupt EventSlab link or node_id");
                }
                r.read_pod(z_obs[i]);
                r.read_pod(c_obs[i]);
                r.read_pod(m_t[i]);
                r.read_pod(tick[i]);
                r.read_pod(provenance[i]);
                uint8_t ho = 0;
                r.read_pod(ho);
                has_outcome[i] = (ho != 0);
                r.read_pod(y_outcome[i]);
                r.read_pod(consequence_mag[i]);
                r.read_pod(credit_weight[i]);
            }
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
        int32_t list_head = 0, list_count = 0;

        std::array<float, D_OUT> mode1{}, mode2{};
        float mode_w1 = 0.0f, mode_w2 = 0.0f;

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
                    if (sq_dist<D_OBS>(slab.z_obs[slab.parent_id[idx]], slab.z_obs[slab.parent_id[old_i]]) > 0.25f) {
                        same_parent_kind = false;
                    }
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

        void serialize(ByteWriter& w) const {
            uint8_t flags = (active ? 1u : 0u) | (has_ctx ? 2u : 0u);
            w.write_pod(flags);
            w.write_pod(w_x);
            w.write_pod(w_c);
            w.write_pod(visit_count);
            w.write_pod(irreducible_var_ema);
            w.write_pod(surprise_ema);
            w.write_pod(ev_idx);
            w.write_pod(ev_uid);
            w.write_pod(list_head);
            w.write_pod(list_count);
            w.write_pod(mode1);
            w.write_pod(mode2);
            w.write_pod(mode_w1);
            w.write_pod(mode_w2);
        }

        void deserialize(ByteReader& r) {
            uint8_t flags = 0;
            r.read_pod(flags);
            active = (flags & 1u) != 0;
            has_ctx = (flags & 2u) != 0;
            r.read_pod(w_x);
            r.read_pod(w_c);
            r.read_pod(visit_count);
            r.read_pod(irreducible_var_ema);
            r.read_pod(surprise_ema);
            r.read_pod(ev_idx);
            r.read_pod(ev_uid);
            r.read_pod(list_head);
            r.read_pod(list_count);
            if (list_head < 0 || list_head >= NODE_LIST_CAP ||
                list_count < 0 || list_count > NODE_LIST_CAP) {
                throw std::runtime_error("Corrupt SpatialNode handle list");
            }
            for (int j = 0; j < list_count; ++j) {
                if (ev_idx[j] < 0 || ev_idx[j] >= MAX_EVENTS) {
                    throw std::runtime_error("Corrupt SpatialNode ev_idx");
                }
            }
            r.read_pod(mode1);
            r.read_pod(mode2);
            r.read_pod(mode_w1);
            r.read_pod(mode_w2);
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
        uint64_t first_struct_tick = 0;
        float freq_ema = 0.03f;

        void serialize(ByteWriter& w) const {
            uint8_t v = valid ? 1 : 0;
            w.write_pod(v);
            w.write_pod(ev_idx);
            w.write_pod(ev_uid);
            w.write_pod(x_obs);
            w.write_pod(c_obs);
            w.write_pod(y_outcome);
            w.write_pod(consequence_mag);
            w.write_pod(hit_count);
            w.write_pod(first_struct_tick);
            w.write_pod(freq_ema);
        }

        void deserialize(ByteReader& r) {
            uint8_t v = 0;
            r.read_pod(v);
            valid = (v != 0);
            r.read_pod(ev_idx);
            if (ev_idx < -1 || ev_idx >= MAX_EVENTS) {
                throw std::runtime_error("Corrupt ExceptionEntry ev_idx");
            }
            r.read_pod(ev_uid);
            r.read_pod(x_obs);
            r.read_pod(c_obs);
            r.read_pod(y_outcome);
            r.read_pod(consequence_mag);
            r.read_pod(hit_count);
            r.read_pod(first_struct_tick);
            r.read_pod(freq_ema);
        }
    };

    struct CandidateResidual {
        bool valid = false;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_obs{};
        float err = 0.0f, consequence_mag = 0.0f;

        void serialize(ByteWriter& w) const {
            uint8_t v = valid ? 1 : 0;
            w.write_pod(v);
            w.write_pod(x_obs);
            w.write_pod(c_obs);
            w.write_pod(y_obs);
            w.write_pod(err);
            w.write_pod(consequence_mag);
        }

        void deserialize(ByteReader& r) {
            uint8_t v = 0;
            r.read_pod(v);
            valid = (v != 0);
            r.read_pod(x_obs);
            r.read_pod(c_obs);
            r.read_pod(y_obs);
            r.read_pod(err);
            r.read_pod(consequence_mag);
        }
    };

    // Runtime & World State
    uint64_t seed = 230001;
    int64_t tick = 0;
    int64_t exper_events = 0;
    int64_t quiet_ticks = 0;
    MorphoWorldDriver driver;
    Rng agent_rng;

    // Hybrid Substrate Core & Dynamic Morphology State
    EventSlab slab{};
    std::array<SpatialNode, N_MAX> nodes{};
    int32_t num_nodes = 0, num_splits = 0, num_merges = 0, num_prunes = 0;

    std::array<ExceptionEntry, MAX_EXCEPTIONS> exc_bank{};
    int32_t exc_head = 0, exc_count = 0;

    std::array<CandidateResidual, MAX_CAND> cand_buf{};
    int32_t cand_head = 0;

    SlowBilinearManifoldTanh<S_RANK> S;

    std::array<uint32_t, MAX_EVENTS> seen_stamp{};
    uint32_t query_stamp = 1;

    int32_t last_ev_idx = -1;
    uint64_t last_ev_uid = 0;
    uint64_t last_ev_tick = 0;
    bool last_pred_valid = false;
    AgentPrediction last_pred{};
    bool prev_unres_pred_valid = false;
    AgentPrediction prev_unres_pred{};

    uint64_t structured_obs_ticks = 0;
    uint64_t agent_quiet_ticks = 0;
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    // Control & Idempotency
    Sc19ControlState ctrl;
    std::set<std::string> processed_cmd_ids;

    // Telemetry Metrics
    double last_mean_act = 0.0;
    double last_max_abs_act = 0.0;
    double last_weight_norm = 0.0;
    double last_primary_metric = 0.0;
    double primary_metric_ema = 0.0;
    int64_t metric_ema_samples = 0;
    double last_step_ops = 0.0;
    bool finite_ok = true;

    void init(uint64_t s, const std::string& variant = "default") {
        seed = s;
        tick = 0;
        exper_events = 0;
        quiet_ticks = 0;
        driver.init(seed);
        agent_rng = Rng(seed ^ 0x9e3779b97f4a7c15ULL);

        slab.reset();
        for (int i = 0; i < N_MAX; ++i) nodes[i] = SpatialNode{};
        num_nodes = 0;
        num_splits = 0;
        num_merges = 0;
        num_prunes = 0;

        for (auto& ex : exc_bank) ex = ExceptionEntry{};
        exc_head = 0;
        exc_count = 0;

        for (auto& cb : cand_buf) cb = CandidateResidual{};
        cand_head = 0;

        S.init(agent_rng);
        seen_stamp.fill(0);
        query_stamp = 1;

        last_ev_idx = -1;
        last_ev_uid = 0;
        last_ev_tick = 0;
        last_pred_valid = false;
        last_pred = AgentPrediction{};
        prev_unres_pred_valid = false;
        prev_unres_pred = AgentPrediction{};

        structured_obs_ticks = 0;
        agent_quiet_ticks = 0;
        total_ops = 0.0;
        total_ticks = 0;

        init_seed_nodes();

        ctrl = Sc19ControlState{};
        if (variant != "default") {
            HybridLawParams lp{};
            if (lookup_hybrid_law(variant, lp)) ctrl.active_law = variant;
        }
        processed_cmd_ids.clear();

        last_mean_act = 0.0;
        last_max_abs_act = 0.0;
        last_primary_metric = 0.0;
        primary_metric_ema = 0.0;
        metric_ema_samples = 0;
        last_step_ops = 0.0;
        recompute_weight_norm_and_finite();
    }

    void init_seed_nodes() {
        num_nodes = N_0;
        for (int i = 0; i < N_0; ++i) {
            nodes[i] = SpatialNode{};
            nodes[i].active = true;
            for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = agent_rng.normal(0.0f, 0.1f);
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

    AgentPrediction predict(const AgentInput& obs_only, uint64_t current_tick, const HybridLawParams& lp) {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input) {
            last_pred_valid = false;
            return pred;
        }

        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found_nodes = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        total_ops += num_nodes * (D_OBS + D_CTX) * 2;

        bool ongoing_traj = (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
                             current_tick <= last_ev_tick + 2 && !slab.has_outcome[last_ev_idx]);

        std::array<float, D_OUT> yS{};
        if (lp.s_weight > 0.0) {
            yS = S.predict(x, c, &total_ops);
            normalize_inplace<D_OUT>(yS);
        }

        if (!q_has_ctx && !ongoing_traj && found_nodes > 0 && !nodes[top_nodes[0]].has_ctx &&
            nodes[top_nodes[0]].mode_w1 > 0.5f && nodes[top_nodes[0]].mode_w2 > 0.5f && top_d2[0] < 0.35f) {
            const auto& bnd = nodes[top_nodes[0]];
            pred.y_pred_1 = bnd.mode1;
            normalize_inplace<D_OUT>(pred.y_pred_1);
            pred.y_pred_2 = bnd.mode2;
            normalize_inplace<D_OUT>(pred.y_pred_2);
            pred.p_mode1 = clampf((bnd.mode_w1 + 1.5f) / (bnd.mode_w1 + bnd.mode_w2 + 3.0f), 0.1f, 0.9f);
            float msep = 0.5f * (1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2));
            pred.uncertainty = clampf(0.45f + 0.55f * msep, 0.15f, 1.2f);
            pred.priority = clampf(0.20f + 0.35f * msep, 0.05f, 1.0f);
            pred.y_horizon2 = pred.y_pred_1;
            last_pred = pred;
            last_pred_valid = true;
            return pred;
        }

        ++query_stamp;
        if (query_stamp == 0) {
            seen_stamp.fill(0);
            query_stamp = 1;
        }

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
                float mag_boost = (mag > 3.0f) ? (1.0f + 0.8f * mag) : 1.0f;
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
                int ev_j = nd.ev_idx[j];
                if (ev_j >= 0 && ev_j < MAX_EVENTS && slab.uid[ev_j] == nd.ev_uid[j]) {
                    process_event(ev_j, atten);
                }
            }
        }

        for (int i = 0; i < exc_count; ++i) {
            if (!exc_bank[i].valid) continue;
            const auto& ex = exc_bank[i];
            float emp_rate = clampf(
                0.5f * ex.freq_ema +
                    0.5f * (ex.hit_count / std::max(60.0f, static_cast<float>(structured_obs_ticks - ex.first_struct_tick + 25))),
                0.015f, 0.22f);
            float d2 = sq_dist<D_OBS>(x, ex.x_obs);
            if (q_has_ctx) d2 += sq_dist<D_CTX>(c, ex.c_obs);
            else d2 += 0.18f;
            if (ongoing_traj) d2 += 2.5f;
            if (d2 < min_d2) min_d2 = d2;

            float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
            float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
            if (ex.ev_idx >= 0 && ex.ev_idx < MAX_EVENTS && slab.uid[ex.ev_idx] == ex.ev_uid) {
                seen_stamp[ex.ev_idx] = query_stamp;
            }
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
            } else if (items[best_i].mag > 2.5f && items[best_i].d2 < 0.35f && exc_count > 0) {
                best_is_exc = true;
                best_exc_rate = exc_bank[0].freq_ema;
                for (int i = 0; i < exc_count; ++i) {
                    if (exc_bank[i].valid && sq_dist<D_OBS>(x, exc_bank[i].x_obs) < 0.25f) {
                        best_exc_rate = clampf(
                            0.5f * exc_bank[i].freq_ema +
                                0.5f * (exc_bank[i].hit_count / std::max(60.0f, static_cast<float>(structured_obs_ticks - exc_bank[i].first_struct_tick + 25))),
                            0.015f, 0.20f);
                        break;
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
            if (w1_broad + w2_broad > 1e-8f) p_mode1 = clampf(w1_broad / (w1_broad + w2_broad), 0.0f, 1.0f);
            if (mag_den > 1e-8f) max_mag = mag_num / mag_den;
            top_w_sum = w1_sharp;
        } else {
            y_ep1 = yS;
            y_ep2 = yS;
        }

        if (best_is_exc) p_mode1 = best_exc_rate;

        float gate_F = 1.0f;
        if (q_has_ctx && !ongoing_traj && !best_is_exc && lp.s_weight > 0.0) {
            float sigma = static_cast<float>(std::max(0.02, lp.f_gate_sigma));
            float two_sigma2 = 2.0f * sigma * sigma;
            gate_F = std::exp(-(min_d2 * min_d2) / two_sigma2);
            if (items.empty() || top_w_sum < 1e-6f) gate_F = 0.0f;
        }
        float w_S = (lp.s_weight > 0.0) ? ((1.0f - gate_F) * static_cast<float>(std::clamp(lp.s_weight, 0.0, 2.0))) : 0.0f;
        float w_F = (lp.s_weight > 0.0) ? gate_F : 1.0f;

        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = w_F * y_ep1[o] + w_S * yS[o];
        }
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = y_ep2;
        pred.p_mode1 = p_mode1;

        float novelty = (min_d2 > 1e5f) ? 1.0f : (1.0f - std::exp(-min_d2 / 0.45f));
        float node_var = (found_nodes > 0) ? nodes[top_nodes[0]].irreducible_var_ema : 0.1f;
        pred.uncertainty = clampf(0.65f * dispersion + 0.25f * novelty + 0.10f * node_var, 0.0f, 1.5f);

        float node_surp = (found_nodes > 0) ? nodes[top_nodes[0]].surprise_ema : 0.0f;
        float mag_sig = clampf((max_mag - 0.5f) / 3.5f, 0.0f, 1.0f);
        pred.priority = clampf(0.75f * mag_sig + 0.15f * node_surp + 0.10f * dispersion, 0.0f, 1.0f);
        if (best_is_exc) pred.priority = clampf(std::max(pred.priority, 0.78f + 0.05f * max_mag), 0.72f, 1.0f);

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
                              const std::array<float, D_OUT>& y_obs, float mag,
                              double rev_strength) {
        if (rev_strength <= 0.0) return;
        float rs = static_cast<float>(std::clamp(rev_strength, 0.0, 1.0));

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
        if (query_stamp == 0) {
            seen_stamp.fill(0);
            query_stamp = 1;
        }

        float down_factor = 1.0f - rs * (1.0f - 0.12f);
        float up_factor = 1.0f + rs * (1.4f - 1.0f);

        if (has_prefix && p1 >= 0) {
            bool p1_has_ctx = (norm2<D_CTX>(slab.c_obs[p1]) > 0.1f);
            int found = find_top_k_nodes(slab.z_obs[p1], slab.c_obs[p1], p1_has_ctx, K_NEIGH, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev_mid = nd.ev_idx[j];
                    if (ev_mid < 0 || ev_mid >= MAX_EVENTS || ev_mid == p1 || slab.uid[ev_mid] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev_mid] == query_stamp) continue;
                    seen_stamp[ev_mid] = query_stamp;
                    if (slab.has_outcome[ev_mid] || sq_dist<D_OBS>(slab.z_obs[p1], slab.z_obs[ev_mid]) > 0.25f) continue;
                    if (p2 >= 0) {
                        int ev_pre = slab.parent_id[ev_mid];
                        if (ev_pre < 0 || ev_pre >= MAX_EVENTS || slab.uid[ev_pre] != slab.parent_uid[ev_mid]) continue;
                        if (sq_dist<D_OBS>(slab.z_obs[p2], slab.z_obs[ev_pre]) > 0.25f) continue;
                    }
                    int ev_out = slab.child_id[ev_mid];
                    if (ev_out < 0 || ev_out >= MAX_EVENTS || ev_out == curr_idx || slab.uid[ev_out] != slab.child_uid[ev_mid]) continue;
                    if (!slab.has_outcome[ev_out]) continue;
                    if (cosine_sim<D_OUT>(slab.y_outcome[ev_out], y_obs) < 0.25f) {
                        slab.credit_weight[ev_mid] *= down_factor;
                        slab.credit_weight[ev_out] *= down_factor;
                    } else {
                        slab.credit_weight[ev_mid] = std::min(2.5f, slab.credit_weight[ev_mid] * up_factor);
                        slab.credit_weight[ev_out] = std::min(2.5f, slab.credit_weight[ev_out] * up_factor);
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
                    if (ev < 0 || ev >= MAX_EVENTS || ev == curr_idx || slab.uid[ev] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev] == query_stamp) continue;
                    seen_stamp[ev] = query_stamp;
                    if (sq_dist<D_OBS>(x, slab.z_obs[ev]) > 0.30f) continue;
                    float d2_c = sq_dist<D_CTX>(c, slab.c_obs[ev]);
                    if (d2_c < 0.20f && slab.has_outcome[ev] && cosine_sim<D_OUT>(slab.y_outcome[ev], y_obs) < 0.20f) {
                        slab.credit_weight[ev] *= down_factor;
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        }
        slab.credit_weight[curr_idx] = 1.0f + rs * 0.5f * std::min(mag, 3.0f);
        if (p1 >= 0) slab.credit_weight[p1] = std::max(slab.credit_weight[p1], 1.0f + 0.5f * rs);
    }

    int maybe_sprout_node(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                          bool q_has_ctx, bool has_conseq, const std::array<float, D_OUT>& y_obs,
                          float err, float mag, int nearest_nid, float nearest_d2,
                          double sprout_thresh) {
        if (ctrl.morphology_frozen || num_nodes >= N_MAX) return -1;
        bool novelty_trigger = (!has_conseq && nearest_d2 > 0.45f);
        bool ctx_uncovered = (q_has_ctx && (!nodes[nearest_nid].has_ctx || sq_dist<D_CTX>(c, nodes[nearest_nid].w_c) > 0.50f));
        bool residual_trigger = (has_conseq && err >= static_cast<float>(sprout_thresh));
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
        int req_hits = (mag > 2.0f || novelty_trigger) ? 2 : 3;
        if (!do_ctx_sprout && match_cnt < req_hits) return -1;

        if (do_ctx_sprout && match_cnt < req_hits) {
            mean_x = ctx_mean_x;
            mean_c = ctx_mean_c;
        }
        normalize_inplace<D_OBS>(mean_x);
        if (q_has_ctx) normalize_inplace<D_CTX>(mean_c);
        else mean_c.fill(0.0f);

        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].visit_count < 0.5f) {
                nodes[i].w_x = mean_x;
                nodes[i].w_c = mean_c;
                nodes[i].has_ctx = q_has_ctx;
                nodes[i].visit_count = 1.0f;
                return i;
            }
        }
        float d_nearest = node_dist2(mean_x, mean_c, q_has_ctx, nodes[nearest_nid]);
        float min_sep = (mag > 2.0f) ? 0.03f : 0.10f;
        if (!do_ctx_sprout && d_nearest < min_sep) return -1;

        int slot = -1;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) {
                slot = i;
                break;
            }
        }
        if (slot < 0) return -1;

        nodes[slot] = SpatialNode{};
        nodes[slot].active = true;
        nodes[slot].w_x = mean_x;
        nodes[slot].w_c = mean_c;
        nodes[slot].has_ctx = q_has_ctx;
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

    void observe(const AgentInput& full_input, uint64_t current_tick, const HybridLawParams& lp) {
        if (!full_input.has_input) return;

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
            !slab.has_outcome[last_ev_idx] && current_tick <= last_ev_tick + 2) {
            traj_pred_err = clampf(1.0f - cosine_sim<D_OUT>(prev_unres_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        float max_err = std::max(pred_err, traj_pred_err);

        int sprouted_slot = -1;
        if (!ctrl.plasticity_frozen) {
            sprouted_slot = maybe_sprout_node(
                x, c, q_has_ctx, full_input.has_consequence, full_input.y_obs,
                pred_err, full_input.consequence_mag, best_n, best_d2, lp.sprout_thresh);
        }
        if (sprouted_slot >= 0) {
            best_n = sprouted_slot;
            best_d2 = 0.0f;
        }

        double mod_g = std::clamp(ctrl.modulation_gain, 0.1, 10.0);
        double tv = std::clamp(ctrl.tempo_vs_tau, 0.05, 20.0);
        float mag_eff = full_input.consequence_mag * static_cast<float>(mod_g);

        bool is_corroborated = (best_d2 < 0.72f) || (sprouted_slot >= 0) ||
                               (full_input.has_consequence && mag_eff > 1.5f);

        if (is_corroborated) {
            ++structured_obs_ticks;
            if (!ctrl.plasticity_frozen) {
                for (int i = 0; i < exc_count; ++i) {
                    if (exc_bank[i].valid) exc_bank[i].freq_ema *= 0.996f;
                }
            }
        }

        int ev_idx = -1;
        uint64_t ev_uid = 0;
        if ((is_corroborated || !full_input.has_consequence) && !ctrl.plasticity_frozen) {
            ev_idx = alloc_observed_slot();
            ev_uid = slab.next_uid++;
            slab.node_id[ev_idx] = static_cast<uint32_t>(best_n);
            slab.uid[ev_idx] = ev_uid;
            slab.z_obs[ev_idx] = x;
            slab.c_obs[ev_idx] = c;
            slab.tick[ev_idx] = current_tick;
            slab.provenance[ev_idx] = PROV_OBSERVED;
            slab.has_outcome[ev_idx] = full_input.has_consequence;
            slab.consequence_mag[ev_idx] = full_input.consequence_mag;
            slab.credit_weight[ev_idx] = 1.0f;
            slab.child_id[ev_idx] = -1;
            slab.child_uid[ev_idx] = 0;
            if (full_input.has_consequence) slab.y_outcome[ev_idx] = full_input.y_obs;
            else slab.y_outcome[ev_idx].fill(0.0f);

            if (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid && current_tick <= last_ev_tick + 2) {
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

        if (!ctrl.plasticity_frozen && found > 0 && is_corroborated && ev_idx >= 0) {
            auto& nd = nodes[best_n];
            if (nd.visit_count < 0.5f) {
                nd.w_x = x;
                nd.w_c = c;
                nd.has_ctx = q_has_ctx;
            } else if ((!q_has_ctx && !nd.has_ctx) || (q_has_ctx && nd.has_ctx && sq_dist<D_CTX>(c, nd.w_c) < 0.45f)) {
                float eta = (0.06f / (1.0f + 0.1f * nd.visit_count)) *
                            static_cast<float>(lp.lr_node_scale) *
                            static_cast<float>(std::clamp(tv, 0.25, 2.5));
                eta = clampf(eta, 0.001f, 0.5f);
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
                    if (nd.mode_w1 == 0.0f) {
                        nd.mode1 = full_input.y_obs;
                        nd.mode_w1 = 1.0f;
                    } else {
                        float c1 = cosine_sim<D_OUT>(full_input.y_obs, nd.mode1);
                        float c2 = (nd.mode_w2 > 0.0f) ? cosine_sim<D_OUT>(full_input.y_obs, nd.mode2) : -1.0f;
                        if (nd.mode_w2 == 0.0f && c1 < 0.55f) {
                            nd.mode2 = full_input.y_obs;
                            nd.mode_w2 = 1.0f;
                        } else if (c1 >= c2) {
                            for (int o = 0; o < D_OUT; ++o) nd.mode1[o] = 0.8f * nd.mode1[o] + 0.2f * full_input.y_obs[o];
                            nd.mode_w1 = 0.99f * nd.mode_w1 + 1.0f;
                            nd.mode_w2 *= 0.99f;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) nd.mode2[o] = 0.8f * nd.mode2[o] + 0.2f * full_input.y_obs[o];
                            nd.mode_w2 = 0.99f * nd.mode_w2 + 1.0f;
                            nd.mode_w1 *= 0.99f;
                        }
                    }
                }
            }
        }

        if (!ctrl.plasticity_frozen && full_input.has_consequence && is_corroborated) {
            if (full_input.consequence_mag > 2.0f) {
                int match_ex = -1;
                for (int i = 0; i < exc_count; ++i) {
                    if (!exc_bank[i].valid) continue;
                    if (sq_dist<D_OBS>(x, exc_bank[i].x_obs) + sq_dist<D_CTX>(c, exc_bank[i].c_obs) < 0.25f) {
                        match_ex = i;
                        break;
                    }
                }
                if (match_ex >= 0) {
                    auto& ex = exc_bank[match_ex];
                    ex.ev_idx = ev_idx;
                    ex.ev_uid = ev_uid;
                    ex.y_outcome = full_input.y_obs;
                    ex.hit_count += 1.0f;
                    ex.freq_ema = clampf(ex.freq_ema + 0.004f, 0.01f, 0.30f);
                } else {
                    exc_bank[exc_head] = {true, ev_idx, ev_uid, x, c, full_input.y_obs,
                                          full_input.consequence_mag, 1.0f, structured_obs_ticks, 0.03f};
                    exc_head = (exc_head + 1) % MAX_EXCEPTIONS;
                    if (exc_count < MAX_EXCEPTIONS) ++exc_count;
                }
            }

            if (lp.s_weight > 0.0 && lp.lr_s_scale > 0.0 && q_has_ctx &&
                full_input.consequence_mag < 3.0f && full_input.consequence_mag >= 0.75f) {
                float lr_s_on = 0.0018f * static_cast<float>(lp.lr_s_scale) *
                                static_cast<float>(std::sqrt(tv)) * static_cast<float>(mod_g);
                lr_s_on = clampf(lr_s_on, 0.0001f, 0.02f);
                S.update(x, c, full_input.y_obs, lr_s_on, 1e-4f, &total_ops);
            }

            if (max_err > 0.65f && ev_idx >= 0) {
                retrospective_revise(ev_idx, x, c, q_has_ctx, full_input.y_obs,
                                     full_input.consequence_mag, lp.rev_strength);
            }
        }

        if (!full_input.has_consequence && last_pred_valid) {
            prev_unres_pred = last_pred;
            prev_unres_pred_valid = true;
        } else {
            prev_unres_pred_valid = false;
        }
        if (ev_idx >= 0) {
            last_ev_idx = ev_idx;
            last_ev_uid = ev_uid;
            last_ev_tick = current_tick;
        }
        last_pred_valid = false;
    }

    void quiet_step(uint64_t current_tick, const HybridLawParams& lp) {
        ++total_ticks;
        ++agent_quiet_ticks;
        if (ctrl.plasticity_frozen || lp.consol_reps <= 0 || lp.s_weight <= 0.0 || lp.lr_s_scale <= 0.0) {
            return;
        }
        if (slab.obs_count == 0) return;

        double tv = std::clamp(ctrl.tempo_vs_tau, 0.05, 20.0);
        double mod_g = std::clamp(ctrl.modulation_gain, 0.1, 10.0);
        float q_lr = 0.012f * static_cast<float>(lp.lr_s_scale) *
                     static_cast<float>(std::sqrt(tv)) * static_cast<float>(mod_g);
        q_lr = clampf(q_lr, 0.0005f, 0.05f);

        for (int r = 0; r < lp.consol_reps; ++r) {
            int best_idx = -1;
            float best_score = -1.0f;
            for (int probe = 0; probe < 10; ++probe) {
                int cand = agent_rng.randint(0, slab.obs_count);
                if (slab.uid[cand] == 0 || !slab.has_outcome[cand]) continue;
                bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[cand]) > 0.1f);
                if (!ev_has_ctx || slab.consequence_mag[cand] >= 3.0f || slab.credit_weight[cand] <= 0.5f) continue;
                int nid = static_cast<int>(slab.node_id[cand]);
                float rare_ctx_bonus = (nid >= 0 && nid < N_MAX && nodes[nid].active)
                                           ? (1.0f / (1.0f + 0.15f * nodes[nid].visit_count))
                                           : 0.5f;
                auto ys = S.predict(slab.z_obs[cand], slab.c_obs[cand], &total_ops);
                normalize_inplace<D_OUT>(ys);
                float live_disc = 1.0f - cosine_sim<D_OUT>(ys, slab.y_outcome[cand]);
                float score = (0.15f + live_disc) * slab.credit_weight[cand] * (0.4f + rare_ctx_bonus);
                if (score > best_score) {
                    best_score = score;
                    best_idx = cand;
                }
            }
            if (best_idx < 0) continue;

            int img_idx = alloc_imagined_slot();
            slab.node_id[img_idx] = slab.node_id[best_idx];
            slab.uid[img_idx] = slab.next_uid++;
            slab.parent_id[img_idx] = -1;
            slab.parent_uid[img_idx] = 0;
            slab.child_id[img_idx] = -1;
            slab.child_uid[img_idx] = 0;
            slab.z_obs[img_idx] = slab.z_obs[best_idx];
            slab.c_obs[img_idx] = slab.c_obs[best_idx];
            slab.m_t[img_idx] = slab.m_t[best_idx];
            slab.tick[img_idx] = current_tick;
            slab.provenance[img_idx] = PROV_IMAGINED;
            slab.has_outcome[img_idx] = true;
            slab.y_outcome[img_idx] = slab.y_outcome[best_idx];
            slab.consequence_mag[img_idx] = slab.consequence_mag[best_idx];
            slab.credit_weight[img_idx] = slab.credit_weight[best_idx];

            S.update(slab.z_obs[best_idx], slab.c_obs[best_idx], slab.y_outcome[best_idx], q_lr, 1e-4f, &total_ops);
        }
    }

    int count_active_nodes() const {
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active) ++cnt;
        }
        return cnt;
    }

    int count_active_edges() const {
        int edges = 0;
        for (int i = 0; i < slab.obs_count; ++i) {
            int p = slab.parent_id[i];
            if (slab.uid[i] != 0 && p >= 0 && p < MAX_EVENTS && slab.uid[p] == slab.parent_uid[i]) {
                ++edges;
            }
        }
        return edges;
    }

    double compute_mean_local_dim() const {
        auto lp = resolve_hybrid_law(ctrl);
        if (lp.s_weight <= 0.0) return 1.0;
        return static_cast<double>(S_RANK);
    }

    double compute_effective_rank() const {
        auto lp = resolve_hybrid_law(ctrl);
        if (lp.s_weight <= 0.0) return 1.0;
        return static_cast<double>(S.effective_rank());
    }

    void recompute_weight_norm_and_finite() {
        double acc = S.weight_norm2();
        bool ok = std::isfinite(acc) && S.all_finite();
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            for (float v : nodes[i].w_x) {
                acc += double(v) * double(v);
                ok = ok && std::isfinite(v);
            }
            for (float v : nodes[i].w_c) {
                acc += double(v) * double(v);
                ok = ok && std::isfinite(v);
            }
            for (float v : nodes[i].mode1) ok = ok && std::isfinite(v);
            for (float v : nodes[i].mode2) ok = ok && std::isfinite(v);
            ok = ok && std::isfinite(nodes[i].visit_count) &&
                 std::isfinite(nodes[i].irreducible_var_ema) &&
                 std::isfinite(nodes[i].surprise_ema);
        }
        last_weight_norm = std::sqrt(std::max(0.0, acc));
        finite_ok = ok && std::isfinite(last_mean_act) &&
                    std::isfinite(last_max_abs_act) &&
                    std::isfinite(last_weight_norm) &&
                    std::isfinite(last_primary_metric);
    }

    void step() {
        tick++;
        double ops_before = total_ops;
        WorldStep ws = driver.next_step();
        HybridLawParams lp = resolve_hybrid_law(ctrl);

        if (!ws.input.has_input) {
            quiet_ticks++;
            quiet_step(static_cast<uint64_t>(tick), lp);
            last_mean_act *= 0.85;
            last_max_abs_act *= 0.90;
            last_step_ops = total_ops - ops_before;
            recompute_weight_norm_and_finite();
            return;
        }
        agent_quiet_ticks = 0;
        exper_events++;

        // Leak-free online prediction (never receives ws.truth)
        AgentInput obs_only = ws.input;
        obs_only.has_consequence = false;
        obs_only.y_obs.fill(0.0f);
        obs_only.consequence_mag = 0.0f;
        AgentPrediction pred = predict(obs_only, static_cast<uint64_t>(tick), lp);

        // Activity metrics from active spatial prototype affinities
        double act_sum = 0.0;
        double max_act = 0.0;
        int act_cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active || nodes[i].visit_count < 0.5f) continue;
            float s = dot<D_OBS>(nodes[i].w_x, ws.input.x_obs) * static_cast<float>(ctrl.modulation_gain) +
                      static_cast<float>(ctrl.modulation_bias);
            double a = std::abs(std::tanh(static_cast<double>(s)));
            act_sum += a;
            max_act = std::max(max_act, a);
            act_cnt++;
        }
        last_mean_act = act_cnt > 0 ? (act_sum / static_cast<double>(act_cnt)) : 0.0;
        last_max_abs_act = max_act;

        // External evaluator metric (strictly isolated from agent update!)
        if (ws.truth.kind != TrialKind::NOISE_DISTRACTOR) {
            double step_cos = static_cast<double>(bimodal_best_cos(pred, ws.truth));
            if (metric_ema_samples == 0) {
                primary_metric_ema = step_cos;
            } else {
                primary_metric_ema = 0.96 * primary_metric_ema + 0.04 * step_cos;
            }
            metric_ema_samples++;
            last_primary_metric = primary_metric_ema;
        }

        observe(ws.input, static_cast<uint64_t>(tick), lp);
        last_step_ops = total_ops - ops_before;
        recompute_weight_norm_and_finite();
    }

    Sc19MorphologyMeta morpho_meta() const {
        Sc19MorphologyMeta m;
        m.node_count = static_cast<uint32_t>(count_active_nodes());
        m.edge_count = static_cast<uint32_t>(count_active_edges());
        m.mean_local_dim = compute_mean_local_dim();
        m.effective_rank = compute_effective_rank();
        m.num_splits = static_cast<uint64_t>(num_splits);
        m.num_merges = static_cast<uint64_t>(num_merges);
        m.num_prunes = static_cast<uint64_t>(num_prunes);
        m.active_law = ctrl.active_law;
        m.law_blend_alpha = ctrl.law_blend_alpha;
        m.tempo_vs_tau = ctrl.tempo_vs_tau;
        m.modulation_gain = ctrl.modulation_gain;
        m.plasticity_frozen = ctrl.plasticity_frozen;
        m.morphology_frozen = ctrl.morphology_frozen;
        return m;
    }

    std::vector<uint8_t> serialize_core() const {
        ByteWriter w;
        w.write_pod(seed);
        w.write_pod(tick);
        w.write_pod(exper_events);
        w.write_pod(quiet_ticks);
        driver.serialize(w);
        w.write_pod(agent_rng.s);
        S.serialize(w);
        w.write_pod(query_stamp);
        w.write_pod(seen_stamp);
        w.write_pod(last_ev_idx);
        w.write_pod(last_ev_uid);
        w.write_pod(last_ev_tick);
        uint8_t lpv = last_pred_valid ? 1 : 0;
        w.write_pod(lpv);
        serialize_pred(w, last_pred);
        uint8_t pupv = prev_unres_pred_valid ? 1 : 0;
        w.write_pod(pupv);
        serialize_pred(w, prev_unres_pred);
        w.write_pod(structured_obs_ticks);
        w.write_pod(agent_quiet_ticks);
        w.write_pod(total_ops);
        w.write_pod(total_ticks);
        ctrl.serialize(w);
        w.write_str_set(processed_cmd_ids);
        w.write_pod(last_mean_act);
        w.write_pod(last_max_abs_act);
        w.write_pod(last_weight_norm);
        w.write_pod(last_primary_metric);
        w.write_pod(primary_metric_ema);
        w.write_pod(metric_ema_samples);
        w.write_pod(last_step_ops);
        uint8_t fok = finite_ok ? 1 : 0;
        w.write_pod(fok);
        return w.buf;
    }

    std::vector<uint8_t> serialize_morpho() const {
        ByteWriter w;
        slab.serialize(w);

        w.write_pod(num_nodes);
        w.write_pod(num_splits);
        w.write_pod(num_merges);
        w.write_pod(num_prunes);

        uint32_t nn = static_cast<uint32_t>(count_active_nodes());
        w.write_pod(nn);
        for (int32_t i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            w.write_pod(i);
            nodes[i].serialize(w);
        }

        w.write_pod(exc_head);
        w.write_pod(exc_count);
        uint32_t ne = 0;
        for (int i = 0; i < MAX_EXCEPTIONS; ++i) {
            if (exc_bank[i].valid) ++ne;
        }
        w.write_pod(ne);
        for (int32_t i = 0; i < MAX_EXCEPTIONS; ++i) {
            if (!exc_bank[i].valid) continue;
            w.write_pod(i);
            exc_bank[i].serialize(w);
        }

        w.write_pod(cand_head);
        uint32_t nc = 0;
        for (int i = 0; i < MAX_CAND; ++i) {
            if (cand_buf[i].valid) ++nc;
        }
        w.write_pod(nc);
        for (int32_t i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            w.write_pod(i);
            cand_buf[i].serialize(w);
        }

        return w.buf;
    }

    void deserialize(const Sc19Unwrapped& u) {
        ByteReader r(u.core_payload.data(), u.core_payload.size());
        r.read_pod(seed);
        r.read_pod(tick);
        r.read_pod(exper_events);
        r.read_pod(quiet_ticks);
        driver.deserialize(r);
        r.read_pod(agent_rng.s);
        S.deserialize(r);
        r.read_pod(query_stamp);
        r.read_pod(seen_stamp);
        r.read_pod(last_ev_idx);
        if (last_ev_idx < -1 || last_ev_idx >= MAX_EVENTS) {
            throw std::runtime_error("Invalid HYBRID last_ev_idx");
        }
        r.read_pod(last_ev_uid);
        r.read_pod(last_ev_tick);
        uint8_t lpv = 0;
        r.read_pod(lpv);
        last_pred_valid = (lpv != 0);
        deserialize_pred(r, last_pred);
        uint8_t pupv = 0;
        r.read_pod(pupv);
        prev_unres_pred_valid = (pupv != 0);
        deserialize_pred(r, prev_unres_pred);
        r.read_pod(structured_obs_ticks);
        r.read_pod(agent_quiet_ticks);
        r.read_pod(total_ops);
        r.read_pod(total_ticks);
        ctrl.deserialize(r);
        r.read_str_set(processed_cmd_ids);
        r.read_pod(last_mean_act);
        r.read_pod(last_max_abs_act);
        r.read_pod(last_weight_norm);
        r.read_pod(last_primary_metric);
        r.read_pod(primary_metric_ema);
        r.read_pod(metric_ema_samples);
        r.read_pod(last_step_ops);
        uint8_t fok = 1;
        r.read_pod(fok);
        finite_ok = (fok != 0);
        if (r.remaining() != 0) throw std::runtime_error("Trailing bytes in HYBRID core payload");

        for (int i = 0; i < N_MAX; ++i) nodes[i] = SpatialNode{};
        for (auto& ex : exc_bank) ex = ExceptionEntry{};
        for (auto& cb : cand_buf) cb = CandidateResidual{};

        ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
        slab.deserialize(mr);

        mr.read_pod(num_nodes);
        mr.read_pod(num_splits);
        mr.read_pod(num_merges);
        mr.read_pod(num_prunes);
        if (num_nodes < 0 || num_nodes > N_MAX) {
            throw std::runtime_error("Invalid HYBRID num_nodes");
        }

        uint32_t nn = 0;
        mr.read_pod(nn);
        if (nn > static_cast<uint32_t>(N_MAX) || nn != static_cast<uint32_t>(num_nodes)) {
            throw std::runtime_error("Invalid HYBRID active node count");
        }
        for (uint32_t c = 0; c < nn; ++c) {
            int32_t idx = -1;
            mr.read_pod(idx);
            if (idx < 0 || idx >= N_MAX) throw std::runtime_error("Invalid HYBRID node index");
            nodes[idx].deserialize(mr);
        }

        mr.read_pod(exc_head);
        mr.read_pod(exc_count);
        if (exc_head < 0 || exc_head >= MAX_EXCEPTIONS ||
            exc_count < 0 || exc_count > MAX_EXCEPTIONS) {
            throw std::runtime_error("Invalid HYBRID exception cursors");
        }
        uint32_t ne = 0;
        mr.read_pod(ne);
        if (ne > static_cast<uint32_t>(MAX_EXCEPTIONS)) {
            throw std::runtime_error("Invalid HYBRID exception count");
        }
        for (uint32_t c = 0; c < ne; ++c) {
            int32_t idx = -1;
            mr.read_pod(idx);
            if (idx < 0 || idx >= MAX_EXCEPTIONS) throw std::runtime_error("Invalid HYBRID exception index");
            exc_bank[idx].deserialize(mr);
        }

        mr.read_pod(cand_head);
        if (cand_head < 0 || cand_head >= MAX_CAND) {
            throw std::runtime_error("Invalid HYBRID cand_head");
        }
        uint32_t nc = 0;
        mr.read_pod(nc);
        if (nc > static_cast<uint32_t>(MAX_CAND)) {
            throw std::runtime_error("Invalid HYBRID cand count");
        }
        for (uint32_t c = 0; c < nc; ++c) {
            int32_t idx = -1;
            mr.read_pod(idx);
            if (idx < 0 || idx >= MAX_CAND) throw std::runtime_error("Invalid HYBRID cand index");
            cand_buf[idx].deserialize(mr);
        }

        if (mr.remaining() != 0) throw std::runtime_error("Trailing bytes in HYBRID morpho payload");
    }

    std::string rng_sha256() const {
        ByteWriter w;
        w.write_pod(driver.world.rng.s);
        w.write_pod(driver.sched_rng.s);
        w.write_pod(agent_rng.s);
        return Sha256::hash_hex(w.buf.data(), w.buf.size());
    }

    std::string envelope_sha256() const {
        auto env = wrap_sc19_envelope(SC19_SUBSTRATE_HYBRID, serialize_core(), serialize_morpho(), morpho_meta());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

int run_runtime(const VivariumOptsV2& opt) {
    if (opt.individual_dir.empty()) {
        throw std::runtime_error("--individual-dir is required for mode=" + opt.mode);
    }
    install_signal_handlers();
    std::filesystem::path ind_dir(opt.individual_dir);
    std::filesystem::create_directories(ind_dir);
    IndividualMetaInfo meta = load_individual_meta_info(ind_dir);
    uint64_t ckpt_seq = meta.next_ckpt_seq;
    std::string last_ckpt_id;

    HybridRuntime st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto unwrapped = load_and_verify_checkpoint_fail_closed_v2(opt.resume_ckpt, SC19_SUBSTRATE_HYBRID, bin_sha);
            st.deserialize(unwrapped);
            std::filesystem::path rp(opt.resume_ckpt);
            std::string fn = rp.filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                last_ckpt_id = fn.substr(0, fn.size() - 4);
            }
        } catch (const std::exception& e) {
            write_status_json(ind_dir, meta, "faulted", 0, false, "", std::string("resume_failed: ") + e.what());
            throw;
        }
    } else {
        st.init(opt.seed, opt.variant);
    }

    RamTelemetryRing tel_ring(opt.telemetry_ring_cap, !opt.no_telemetry);

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_hb = t_start;
    int64_t ticks_executed = 0;
    int64_t start_tick = st.tick;
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason;

    write_status_json(ind_dir, meta, "running", st.tick, st.finite_ok, last_ckpt_id, "");
    if (!opt.no_telemetry) {
        write_capability_manifest_json(ind_dir, meta, SUBSTRATE_NAME, st.ctrl, st.morpho_meta());
    }

    auto apply_ctrl = [&](const std::string& type, const JsonVal& /*payload*/, const Sc19ControlState& next, std::string& err) -> bool {
        if (type == "set_law") {
            HybridLawParams lp{};
            if (!lookup_hybrid_law(next.active_law, lp)) {
                err = "unsupported HYBRID law: " + next.active_law +
                      " (supported: default|hybrid|no_reverse|no_consol|fast_only|slow_consol|oja_bcm|predictive_hebb)";
                return false;
            }
        } else if (type == "blend_law") {
            HybridLawParams lp1{}, lp2{};
            if (!lookup_hybrid_law(next.active_law, lp1)) {
                err = "unsupported HYBRID base_law: " + next.active_law;
                return false;
            }
            if (!lookup_hybrid_law(next.blend_law_target, lp2)) {
                err = "unsupported HYBRID target_law: " + next.blend_law_target;
                return false;
            }
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto res = publish_atomic_checkpoint_v2(
            ind_dir, meta, ckpt_seq++, SC19_SUBSTRATE_HYBRID, SUBSTRATE_NAME,
            st.seed, st.tick, st.exper_events, elapsed, elapsed, st.rng_sha256(),
            milestone, reason, st.serialize_core(), st.serialize_morpho(), st.morpho_meta()
        );
        last_ckpt_id = res.ckpt_id;
        return res;
    };

    auto trigger_ckpt_cmd = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
        return do_publish_ckpt(milestone, reason);
    };

    auto inspect_fn = [&]() -> std::string {
        auto mm = st.morpho_meta();
        std::ostringstream os;
        os << std::fixed << std::setprecision(4)
           << "substrate=" << SUBSTRATE_NAME
           << ",tick=" << st.tick
           << ",regime=" << st.driver.current_regime
           << ",nodes=" << mm.node_count
           << ",edges=" << mm.edge_count
           << ",events=" << (st.slab.obs_count + st.slab.img_count)
           << ",exceptions=" << st.exc_count
           << ",local_dim=" << mm.mean_local_dim
           << ",eff_rank=" << mm.effective_rank
           << ",splits=" << mm.num_splits
           << ",merges=" << mm.num_merges
           << ",prunes=" << mm.num_prunes
           << ",law=" << st.ctrl.active_law
           << ",primary=" << st.last_primary_metric
           << ",dropped=" << tel_ring.dropped_records();
        return os.str();
    };

    poll_commands_dir_v2(ind_dir, st.tick, opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    while (!stop_requested) {
        if (g_sigterm_received) {
            stop_requested = true;
            stop_wants_ckpt = true;
            stop_reason = "sigterm";
            break;
        }
        if (opt.max_ticks > 0 && st.tick >= opt.max_ticks) {
            stop_reason = "max_ticks";
            break;
        }
        if (opt.add_ticks > 0 && ticks_executed >= opt.add_ticks) {
            stop_reason = "add_ticks";
            break;
        }
        if (opt.max_wall_sec > 0.0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= opt.max_wall_sec) {
                stop_reason = "max_wall_sec";
                break;
            }
        }

        st.step();
        ticks_executed++;
        if (!st.finite_ok) {
            write_status_json(ind_dir, meta, "faulted", st.tick, false, last_ckpt_id, "non_finite_state");
            return 2;
        }

        if (!opt.no_telemetry && (st.tick % opt.telemetry_interval == 0)) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            auto mm = st.morpho_meta();
            TelemetryRecord rec;
            rec.wall_utc = format_utc_iso8601();
            rec.active_compute_sec = el;
            rec.wall_elapsed_sec = el;
            rec.tick = st.tick;
            rec.experiential_events = st.exper_events;
            rec.quiet_frac = (st.tick > 0) ? static_cast<double>(st.quiet_ticks) / static_cast<double>(st.tick) : 0.0;
            rec.mean_act = st.last_mean_act;
            rec.max_abs_act = st.last_max_abs_act;
            rec.finite_ok = st.finite_ok;
            rec.weight_norm = st.last_weight_norm;
            rec.mod_mean = st.ctrl.modulation_gain;
            rec.mod_max = st.ctrl.modulation_gain;
            rec.pending_cmds = count_pending_commands(ind_dir);
            rec.last_ckpt_id = last_ckpt_id;
            rec.num_nodes = static_cast<int32_t>(mm.node_count);
            rec.num_edges = static_cast<int32_t>(mm.edge_count);
            rec.mean_local_dim = mm.mean_local_dim;
            rec.effective_rank = mm.effective_rank;
            rec.num_splits = st.num_splits;
            rec.num_merges = st.num_merges;
            rec.num_prunes = st.num_prunes;
            rec.active_ops_per_tick = st.last_step_ops;
            rec.state_bytes = st.serialize_core().size() + st.serialize_morpho().size();
            rec.active_law = st.ctrl.active_law;
            rec.law_blend_alpha = st.ctrl.law_blend_alpha;
            rec.tempo_vs_tau = st.ctrl.tempo_vs_tau;
            rec.modulation_gain = st.ctrl.modulation_gain;
            rec.plasticity_frozen = st.ctrl.plasticity_frozen;
            rec.morphology_frozen = st.ctrl.morphology_frozen;
            rec.primary_metric = st.last_primary_metric;
            rec.anomaly = !st.finite_ok || (st.last_max_abs_act > 100.0);
            tel_ring.push(rec);

            bool should_flush = (opt.telemetry_flush_interval > 0)
                ? (tel_ring.size() >= static_cast<size_t>(opt.telemetry_flush_interval))
                : tel_ring.full();
            if (should_flush) {
                tel_ring.flush_gzip_chunk(ind_dir);
            }
        }

        if ((ticks_executed % 64) == 0) {
            std::string prev_cmd = st.ctrl.last_control_cmd_id;
            poll_commands_dir_v2(ind_dir, st.tick, opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                                 stop_requested, stop_wants_ckpt, stop_reason,
                                 apply_ctrl, trigger_ckpt_cmd, inspect_fn);
            if (!opt.no_telemetry && st.ctrl.last_control_cmd_id != prev_cmd) {
                write_capability_manifest_json(ind_dir, meta, SUBSTRATE_NAME, st.ctrl, st.morpho_meta());
            }
            auto now_tp = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_tp - t_last_hb).count() >= 1.0) {
                write_status_json(ind_dir, meta, "running", st.tick, st.finite_ok, last_ckpt_id, "");
                t_last_hb = now_tp;
            }
        }

        if (!opt.no_ckpt) {
            bool need_ckpt = false;
            if (opt.ckpt_interval_ticks > 0 && (st.tick % opt.ckpt_interval_ticks == 0)) need_ckpt = true;
            if (!need_ckpt && opt.ckpt_interval_sec > 0.0 && (ticks_executed % 256 == 0)) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_last_ckpt).count() >= opt.ckpt_interval_sec) {
                    need_ckpt = true;
                }
            }
            if (need_ckpt) {
                if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
                do_publish_ckpt(false, "periodic");
                t_last_ckpt = std::chrono::steady_clock::now();
            }
        }
    }

    if (stop_reason.empty()) stop_reason = "completed";

    poll_commands_dir_v2(ind_dir, st.tick, opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    CkptPublishResult final_ckpt;
    if (!opt.no_ckpt && stop_wants_ckpt) {
        if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
        final_ckpt = do_publish_ckpt(false, stop_reason);
    }
    if (!opt.no_telemetry) {
        tel_ring.flush_gzip_chunk(ind_dir);
        write_capability_manifest_json(ind_dir, meta, SUBSTRATE_NAME, st.ctrl, st.morpho_meta());
    }
    write_status_json(ind_dir, meta, "stopped", st.tick, st.finite_ok, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : st.envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    auto mm = st.morpho_meta();

    std::cout << std::fixed << std::setprecision(6)
              << "{"
              << "\"substrate\":\"" << SUBSTRATE_NAME << "\","
              << "\"seed\":" << st.seed << ","
              << "\"start_tick\":" << start_tick << ","
              << "\"end_tick\":" << st.tick << ","
              << "\"ticks_executed\":" << ticks_executed << ","
              << "\"wall_sec\":" << wall_sec << ","
              << "\"finite_ok\":" << (st.finite_ok ? "true" : "false") << ","
              << "\"nodes\":" << mm.node_count << ","
              << "\"edges\":" << mm.edge_count << ","
              << "\"mean_local_dim\":" << mm.mean_local_dim << ","
              << "\"effective_rank\":" << mm.effective_rank << ","
              << "\"splits\":" << mm.num_splits << ","
              << "\"merges\":" << mm.num_merges << ","
              << "\"prunes\":" << mm.num_prunes << ","
              << "\"weight_norm\":" << st.last_weight_norm << ","
              << "\"primary_metric\":" << st.last_primary_metric << ","
              << "\"dropped_records\":" << tel_ring.dropped_records() << ","
              << "\"final_state_sha256\":\"" << final_state_sha << "\","
              << "\"ckpt_path\":\"" << json_escape(final_ckpt.bin_path) << "\""
              << "}\n";
    return st.finite_ok ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        VivariumOptsV2 opt = parse_vivarium_args_v2(argc, argv);
        if (opt.mode == "run") {
            return run_runtime(opt);
        } else if (opt.mode == "qualify") {
            VivariumOptsV2 qopt = opt;
            if (qopt.max_ticks <= 0 && qopt.add_ticks <= 0 && qopt.max_wall_sec <= 0.0) {
                qopt.max_ticks = 2000;
            }
            if (qopt.individual_dir.empty()) {
                qopt.individual_dir = create_isolated_scratch_dir("").string();
            }
            return run_runtime(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_v2(argv[0], opt, SUBSTRATE_NAME);
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_v2(argv[0], opt, SUBSTRATE_NAME, SC19_SUBSTRATE_MGPG);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
