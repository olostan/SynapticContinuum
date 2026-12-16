// ============================================================================
// SO-19 Vivarium v2 Native Runtime: MGPG (Morphogenetic Growing Predictive Gas)
// ============================================================================
// Complementary fast/slow morphogenetic gas (distance-calibrated F/S gating,
// growing/splitting/merging F nodes, slow bilinear manifold S, quiet
// consolidation, 0.0 noise bloat) coupled to continuous multi-regime
// MorphoWorld lifetimes with full SC19V2 dynamic-morphology checkpointing,
// RamTelemetryRing gzip telemetry, and live typed SC19 dynamic controls.
//
// Compile (M5 Pro):
//   clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -lz \
//     -Isrc src/so19_vivarium_mgpg.cpp -o build/so19_vivarium_mgpg
// ============================================================================

#include "so19_morpho_world.hpp"
#include "so19_vivarium_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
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

static constexpr const char* SUBSTRATE_NAME = "SO19_MGPG_V2";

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

// ============================================================================
// Typed Law Profiles & Dynamic Steering Parameterization for MGPG
// ============================================================================
struct MgpgLawParams {
    double s_weight = 1.0;
    double f_gate_width = 0.05;
    double lr_s_scale = 1.0;
    double lr_f_scale = 1.0;
    double oja_scale = 1.0;
    double dim_thresh = 1.60;
    int quiet_reps = 3;
};

inline bool lookup_mgpg_law(const std::string& law, MgpgLawParams& out) {
    if (law == "default" || law == "mgpg" || law == "fast_slow") {
        out = {1.0, 0.05, 1.0, 1.0, 1.0, 1.60, 3};
        return true;
    }
    if (law == "oja_bcm") {
        out = {1.0, 0.06, 0.90, 1.15, 1.60, 1.35, 3};
        return true;
    }
    if (law == "predictive_hebb") {
        out = {1.15, 0.08, 1.65, 1.10, 1.10, 1.55, 4};
        return true;
    }
    if (law == "fast_only") {
        out = {0.0, 1e6, 0.0, 1.20, 1.20, 1.50, 0};
        return true;
    }
    if (law == "slow_consol" || law == "quiet_consol") {
        out = {1.0, 0.015, 1.80, 0.70, 0.80, 1.70, 5};
        return true;
    }
    return false;
}

inline MgpgLawParams resolve_mgpg_law(const Sc19ControlState& ctrl) {
    MgpgLawParams base{};
    if (!lookup_mgpg_law(ctrl.active_law, base)) {
        lookup_mgpg_law("default", base);
    }
    if (!ctrl.blend_law_target.empty() && ctrl.law_blend_alpha > 0.0) {
        MgpgLawParams tgt{};
        if (lookup_mgpg_law(ctrl.blend_law_target, tgt)) {
            double a = std::clamp(ctrl.law_blend_alpha, 0.0, 1.0);
            double b = 1.0 - a;
            base.s_weight = b * base.s_weight + a * tgt.s_weight;
            base.f_gate_width = b * base.f_gate_width + a * tgt.f_gate_width;
            base.lr_s_scale = b * base.lr_s_scale + a * tgt.lr_s_scale;
            base.lr_f_scale = b * base.lr_f_scale + a * tgt.lr_f_scale;
            base.oja_scale = b * base.oja_scale + a * tgt.oja_scale;
            base.dim_thresh = b * base.dim_thresh + a * tgt.dim_thresh;
            base.quiet_reps = static_cast<int>(std::llround(b * base.quiet_reps + a * tgt.quiet_reps));
        }
    }
    return base;
}

// ============================================================================
// Slow Consolidated Factorized Bilinear Manifold S
// ============================================================================
template <int R>
struct SlowBilinearManifold {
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
            err[o] = ay - y_target[o];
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
// Continuous Multi-Regime MorphoWorld Driver
// ============================================================================
// Regimes per 1000-tick cycle:
//   0..199   : familiar + ambiguous (absent-context bimodal)
//   200..299 : quiet_consolidation (I_ext = 0)
//   300..499 : compositional + 3-step trajectories
//   500..579 : quiet_consolidation (I_ext = 0)
//   580..759 : reversal (toggles reversed_ctx=1 polarity, trains flipped + unflipped)
//   760..839 : rare_exception (3% / 4.0x) + trajectory contradictions
//   840..919 : noise_distractor (irreducible Gaussian anti-bloat check)
//   920..999 : quiet_consolidation (I_ext = 0)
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
            current_regime = 0; // familiar + ambiguous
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
            current_regime = 1; // quiet_consolidation (I_ext = 0)
            ws = world.step_quiet();
        } else if (cycle_tick < 500) {
            current_regime = 2; // compositional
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
            current_regime = 1; // quiet_consolidation (I_ext = 0)
            ws = world.step_quiet();
        } else if (cycle_tick < 760) {
            if (cycle_tick == 580) {
                world.reversal_active = !world.reversal_active;
            }
            current_regime = 3; // reversal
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
            current_regime = 4; // rare_exception + trajectories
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
            current_regime = 5; // noise_distractor
            double u = sched_rng.uniform01();
            if (u < 0.85) {
                ws = world.step_noise_distractor();
            } else {
                int e = sched_rng.randint(0, 4);
                int c = sched_rng.randint(0, 2);
                ws = world.step_conditional(e, c, TrialKind::FAMILIAR_REDUNDANT, false);
            }
        } else {
            current_regime = 1; // quiet_consolidation (I_ext = 0)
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

// ============================================================================
// MGPG Vivarium v2 Agent State
// ============================================================================
struct MGPGRuntime {
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 96;
    static constexpr int D_SUB_INIT = 2;
    static constexpr int D_SUB_MAX = 6;
    static constexpr int M_SHADOW = 48;
    static constexpr int M_DORMANT = 16;
    static constexpr int S_RANK = 12;

    struct Node {
        bool active = false;
        bool is_protected = false;
        bool has_ctx = false;
        float maturity = 0.0f;
        float utility = 1.0f;
        float base_rate_ema = 0.1f;
        float salience_ema = 1.0f;
        int32_t hits = 0;
        int32_t conseq_hits = 0;
        int32_t stale_ticks = 0;

        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};

        int32_t d_sub = D_SUB_INIT;
        std::array<std::array<float, D_OBS>, D_SUB_MAX> B{};
        std::array<float, D_OBS> v_cand{};
        float var_cand = 0.0f;
        float var_perp = 0.0f;

        std::array<float, D_OUT> y_target{};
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
        int32_t h2_hits = 0;

        void serialize(ByteWriter& w) const {
            uint8_t flags = (active ? 1u : 0u) | (is_protected ? 2u : 0u) | (has_ctx ? 4u : 0u);
            w.write_pod(flags);
            w.write_pod(maturity);
            w.write_pod(utility);
            w.write_pod(base_rate_ema);
            w.write_pod(salience_ema);
            w.write_pod(hits);
            w.write_pod(conseq_hits);
            w.write_pod(stale_ticks);
            w.write_pod(w_x);
            w.write_pod(w_c);
            w.write_pod(d_sub);
            for (int k = 0; k < d_sub; ++k) w.write_pod(B[k]);
            w.write_pod(v_cand);
            w.write_pod(var_cand);
            w.write_pod(var_perp);
            w.write_pod(y_target);
            for (int o = 0; o < D_OUT; ++o) {
                for (int k = 0; k < d_sub; ++k) w.write_pod(W_z[o][k]);
            }
            w.write_pod(W_c);
            w.write_pod(mode1);
            w.write_pod(mode2);
            w.write_pod(mode_w1);
            w.write_pod(mode_w2);
            w.write_pod(err_vec_ema);
            w.write_pod(err_sq_ema);
            w.write_pod(consistency_ema);
            w.write_pod(y_h2);
            w.write_pod(h2_mid_x);
            w.write_pod(h2_reliability);
            w.write_pod(h2_hits);
        }

        void deserialize(ByteReader& r) {
            *this = Node{};
            uint8_t flags = 0;
            r.read_pod(flags);
            active = (flags & 1u) != 0;
            is_protected = (flags & 2u) != 0;
            has_ctx = (flags & 4u) != 0;
            r.read_pod(maturity);
            r.read_pod(utility);
            r.read_pod(base_rate_ema);
            r.read_pod(salience_ema);
            r.read_pod(hits);
            r.read_pod(conseq_hits);
            r.read_pod(stale_ticks);
            r.read_pod(w_x);
            r.read_pod(w_c);
            r.read_pod(d_sub);
            if (d_sub < 1 || d_sub > D_SUB_MAX) {
                throw std::runtime_error("Corrupt node d_sub in SC19V2 payload");
            }
            for (int k = 0; k < d_sub; ++k) r.read_pod(B[k]);
            r.read_pod(v_cand);
            r.read_pod(var_cand);
            r.read_pod(var_perp);
            r.read_pod(y_target);
            for (int o = 0; o < D_OUT; ++o) {
                for (int k = 0; k < d_sub; ++k) r.read_pod(W_z[o][k]);
            }
            r.read_pod(W_c);
            r.read_pod(mode1);
            r.read_pod(mode2);
            r.read_pod(mode_w1);
            r.read_pod(mode_w2);
            r.read_pod(err_vec_ema);
            r.read_pod(err_sq_ema);
            r.read_pod(consistency_ema);
            r.read_pod(y_h2);
            r.read_pod(h2_mid_x);
            r.read_pod(h2_reliability);
            r.read_pod(h2_hits);
        }
    };

    struct ShadowSlot {
        bool active = false;
        bool has_ctx = false;
        bool has_y = false;
        int32_t hits = 0;
        uint64_t last_tick = 0;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        std::array<float, D_OUT> y_obs_ema{};

        void serialize(ByteWriter& w) const {
            uint8_t flags = (active ? 1u : 0u) | (has_ctx ? 2u : 0u) | (has_y ? 4u : 0u);
            w.write_pod(flags);
            w.write_pod(hits);
            w.write_pod(last_tick);
            w.write_pod(w_x);
            w.write_pod(w_c);
            w.write_pod(y_obs_ema);
        }

        void deserialize(ByteReader& r) {
            *this = ShadowSlot{};
            uint8_t flags = 0;
            r.read_pod(flags);
            active = (flags & 1u) != 0;
            has_ctx = (flags & 2u) != 0;
            has_y = (flags & 4u) != 0;
            r.read_pod(hits);
            r.read_pod(last_tick);
            r.read_pod(w_x);
            r.read_pod(w_c);
            r.read_pod(y_obs_ema);
        }
    };

    struct DormantSlot {
        bool active = false;
        Node node{};

        void serialize(ByteWriter& w) const {
            uint8_t a = active ? 1 : 0;
            w.write_pod(a);
            node.serialize(w);
        }

        void deserialize(ByteReader& r) {
            uint8_t a = 0;
            r.read_pod(a);
            active = (a != 0);
            node.deserialize(r);
        }
    };

    struct TraceStep {
        bool valid = false;
        int32_t node_idx = -1;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};

        void serialize(ByteWriter& w) const {
            uint8_t v = valid ? 1 : 0;
            w.write_pod(v);
            w.write_pod(node_idx);
            w.write_pod(x);
            w.write_pod(c);
        }

        void deserialize(ByteReader& r) {
            uint8_t v = 0;
            r.read_pod(v);
            valid = (v != 0);
            r.read_pod(node_idx);
            if (node_idx < -1 || node_idx >= N_MAX) {
                throw std::runtime_error("Corrupt trace node_idx");
            }
            r.read_pod(x);
            r.read_pod(c);
        }
    };

    // Runtime & World State
    uint64_t seed = 230001;
    int64_t tick = 0;
    int64_t exper_events = 0;
    int64_t quiet_ticks = 0;
    MorphoWorldDriver driver;
    Rng agent_rng;

    // Substrate Core & Dynamic Morphology State
    SlowBilinearManifold<S_RANK> S;
    std::array<Node, N_MAX> nodes{};
    std::array<std::array<int32_t, N_MAX>, N_MAX> edges{};
    std::array<ShadowSlot, M_SHADOW> shadows{};
    std::array<DormantSlot, M_DORMANT> dormant{};
    TraceStep trace1{};
    TraceStep trace2{};
    uint64_t active_ticks = 0;
    uint64_t agent_quiet_ticks = 0;
    int64_t num_splits = 0;
    int64_t num_merges = 0;
    int64_t num_prunes = 0;
    double total_ops = 0.0;
    uint64_t ops_ticks = 0;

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

        S.init(agent_rng);
        for (int i = 0; i < N_MAX; ++i) {
            nodes[i] = Node{};
            edges[i].fill(-1);
        }
        for (auto& sh : shadows) sh = ShadowSlot{};
        for (auto& dm : dormant) dm = DormantSlot{};
        trace1 = TraceStep{};
        trace2 = TraceStep{};
        active_ticks = 0;
        agent_quiet_ticks = 0;
        num_splits = 0;
        num_merges = 0;
        num_prunes = 0;
        total_ops = 0.0;
        ops_ticks = 0;

        for (int i = 0; i < N_0; ++i) {
            init_node(i, std::array<float, D_OBS>{}, std::array<float, D_CTX>{}, false, 0.3f, false);
            nodes[i].hits = 0;
        }
        for (int i = 0; i < N_0; ++i) {
            int j = (i + 1) % N_0;
            edges[i][j] = edges[j][i] = 0;
        }

        ctrl = Sc19ControlState{};
        if (variant != "default") {
            MgpgLawParams lp{};
            if (!lookup_mgpg_law(variant, lp)) {
                throw std::runtime_error("unknown MGPG --variant: " + variant);
            }
            ctrl.active_law = variant;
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

    void orthogonalize_against(std::array<float, D_OBS>& v,
                               const std::array<std::array<float, D_OBS>, D_SUB_MAX>& B,
                               int d_sub) {
        for (int k = 0; k < d_sub; ++k) {
            float pr = dot<D_OBS>(v, B[k]);
            for (int d = 0; d < D_OBS; ++d) v[d] -= pr * B[k][d];
        }
        if (norm2<D_OBS>(v) < 1e-6f) {
            for (int d = 0; d < D_OBS; ++d) v[d] = agent_rng.normal(0.0f, 1.0f);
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
            for (int d = 0; d < D_OBS; ++d) nd.B[k][d] = agent_rng.normal(0.0f, 1.0f);
            for (int p = 0; p < k; ++p) {
                float pr = dot<D_OBS>(nd.B[k], nd.B[p]);
                for (int d = 0; d < D_OBS; ++d) nd.B[k][d] -= pr * nd.B[p][d];
            }
            normalize_inplace<D_OBS>(nd.B[k]);
        }
        for (int d = 0; d < D_OBS; ++d) nd.v_cand[d] = agent_rng.normal(0.0f, 1.0f);
        orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);
        nd.var_cand = 0.0f;
        nd.var_perp = 0.0f;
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

    int count_active_edges() const {
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            for (int j = i + 1; j < N_MAX; ++j) {
                if (nodes[j].active && edges[i][j] >= 0) ++cnt;
            }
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

    int alloc_node_slot() const {
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) return i;
        }
        return -1;
    }

    double compute_mean_local_dim() const {
        int cnt = 0;
        double sum = 0.0;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active) {
                sum += static_cast<double>(nodes[i].d_sub);
                cnt++;
            }
        }
        return cnt > 0 ? (sum / static_cast<double>(cnt)) : 0.0;
    }

    double compute_effective_rank() const {
        auto lp = resolve_mgpg_law(ctrl);
        if (lp.s_weight <= 0.0) return compute_mean_local_dim();
        return static_cast<double>(S.effective_rank());
    }

    void recompute_weight_norm_and_finite() {
        double acc = S.weight_norm2();
        bool ok = std::isfinite(acc);
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            for (float v : nodes[i].w_x) { acc += double(v) * double(v); ok = ok && std::isfinite(v); }
            for (float v : nodes[i].y_target) { acc += double(v) * double(v); ok = ok && std::isfinite(v); }
            for (int o = 0; o < D_OUT; ++o) {
                for (int k = 0; k < nodes[i].d_sub; ++k) {
                    float v = nodes[i].W_z[o][k];
                    acc += double(v) * double(v);
                    ok = ok && std::isfinite(v);
                }
            }
        }
        last_weight_norm = std::sqrt(std::max(0.0, acc));
        finite_ok = ok && std::isfinite(last_mean_act) && std::isfinite(last_max_abs_act) && std::isfinite(last_weight_norm);
    }

    std::array<float, D_OUT> predict_node_local(int idx,
                                                const std::array<float, D_OBS>& x,
                                                const std::array<float, D_CTX>& c,
                                                float s_weight,
                                                double* ops = nullptr) const {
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
        if (s_weight > 0.0f) {
            auto yS_c = S.predict(nd.w_x, nd.w_c, ops);
            for (int o = 0; o < D_OUT; ++o) y[o] -= s_weight * yS_c[o];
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
                                                float s_weight,
                                                double* ops = nullptr) const {
        std::array<float, D_OUT> yS{};
        if (s_weight > 0.0f) yS = S.predict(x, c, ops);
        std::array<float, D_OUT> yF = predict_node_local(idx, x, c, s_weight, ops);
        std::array<float, D_OUT> out{};
        for (int o = 0; o < D_OUT; ++o) out[o] = s_weight * yS[o] + yF[o];
        return out;
    }

    float node_distance2(int idx,
                         const std::array<float, D_OBS>& x,
                         const std::array<float, D_CTX>& c,
                         bool c_present) const {
        const Node& nd = nodes[idx];
        if (nd.hits == 0) return 1e5f;
        float dx2 = dist2<D_OBS>(x, nd.w_x);
        if (nd.is_protected) {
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

    AgentPrediction predict(const AgentInput& obs_only, const MgpgLawParams& lp) {
        AgentPrediction pred{};
        if (!obs_only.has_input) return pred;

        double ops = 0.0;
        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);
        float s_w = static_cast<float>(lp.s_weight);

        std::array<float, D_OUT> yS{};
        if (s_w > 0.0f) yS = S.predict(x, c, &ops);

        int b1 = -1, b2 = -1;
        float d1 = 1e9f, d2 = 1e9f;
        find_top2(x, c, c_present, b1, d1, b2, d2);
        ops += static_cast<double>(count_active_nodes() * (D_OBS + D_CTX));

        if (b1 < 0 || nodes[b1].hits == 0) {
            for (int o = 0; o < D_OUT; ++o) pred.y_pred_1[o] = s_w * yS[o];
            pred.y_pred_2 = pred.y_pred_1;
            pred.y_horizon2 = pred.y_pred_1;
            pred.p_mode1 = 0.5f;
            pred.uncertainty = 1.0f;
            pred.priority = clampf(0.8f * static_cast<float>(ctrl.modulation_gain) + static_cast<float>(ctrl.modulation_bias), 0.01f, 5.0f);
            total_ops += ops;
            ++ops_ticks;
            last_step_ops += ops;
            return pred;
        }

        if (!c_present) {
            if (trace1.valid && trace1.node_idx >= 0 && nodes[trace1.node_idx].active) {
                const Node& tnode = nodes[trace1.node_idx];
                if (tnode.h2_hits >= 1 &&
                    cosine_sim<D_OBS>(x, tnode.h2_mid_x) > 0.80f &&
                    tnode.h2_reliability > 0.30f) {
                    pred.y_pred_1 = tnode.y_h2;
                    pred.y_pred_2 = predict_node_total(b1, x, c, s_w, &ops);
                    pred.y_horizon2 = tnode.y_h2;
                    pred.p_mode1 = clampf(0.5f + 0.45f * tnode.h2_reliability, 0.5f, 0.98f);
                    pred.uncertainty = clampf(1.0f - tnode.h2_reliability, 0.05f, 0.8f);
                    pred.priority = clampf(0.35f * static_cast<float>(ctrl.modulation_gain) + static_cast<float>(ctrl.modulation_bias), 0.01f, 5.0f);
                    total_ops += ops;
                    ++ops_ticks;
                    last_step_ops += ops;
                    return pred;
                }
            }

            struct Cand { int idx; float dx2; float w; std::array<float, D_OUT> y; };
            std::vector<Cand> cands;
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].hits == 0 || nodes[i].is_protected) continue;
                float dx2 = dist2<D_OBS>(x, nodes[i].w_x);
                if (dx2 < 0.65f) {
                    float bonus = (!nodes[i].has_ctx) ? 1.8f : 1.0f;
                    float w = bonus * std::exp(-dx2 / 0.12f) * (0.2f + nodes[i].maturity);
                    auto y_i = nodes[i].has_ctx
                        ? predict_node_total(i, x, nodes[i].w_c, s_w, &ops)
                        : predict_node_total(i, x, c, s_w, &ops);
                    normalize_inplace<D_OUT>(y_i);
                    cands.push_back({i, dx2, w, y_i});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.w > b.w; });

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
                pred.priority = clampf((0.3f + 0.5f * pred.uncertainty) * static_cast<float>(ctrl.modulation_gain) + static_cast<float>(ctrl.modulation_bias), 0.0f, 5.0f);
                total_ops += ops;
                ++ops_ticks;
                last_step_ops += ops;
                return pred;
            }
        }

        std::array<float, D_OUT> yF = predict_node_local(b1, x, c, s_w, &ops);
        float alpha_F = 1.0f;
        if (s_w > 0.0f) {
            float gw = static_cast<float>(std::max(1e-4, lp.f_gate_width));
            alpha_F = nodes[b1].is_protected ? 1.0f : std::exp(-(d1 * d1) / gw);
        }
        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = s_w * yS[o] + alpha_F * yF[o];
        }
        pred.y_pred_2 = (b2 >= 0 && nodes[b2].hits > 0)
            ? predict_node_total(b2, x, c, s_w, &ops)
            : pred.y_pred_1;
        pred.y_horizon2 = (nodes[b1].h2_hits >= 1) ? nodes[b1].y_h2 : pred.y_pred_1;

        float nov = clampf(d1, 0.0f, 1.0f);
        float unc_node = clampf(std::sqrt(nodes[b1].err_sq_ema), 0.0f, 1.0f);
        pred.uncertainty = clampf(0.55f * nov + 0.45f * unc_node, 0.01f, 1.0f);

        float mod_g = static_cast<float>(std::clamp(ctrl.modulation_gain, 0.0, 20.0));
        float mod_b = static_cast<float>(ctrl.modulation_bias);
        if (nodes[b1].is_protected) {
            pred.p_mode1 = clampf(nodes[b1].base_rate_ema, 0.02f, 0.25f);
            pred.priority = clampf((0.45f + 0.14f * nodes[b1].salience_ema) * mod_g + mod_b, 0.01f, 5.0f);
        } else {
            pred.p_mode1 = clampf(1.0f - 0.5f * unc_node - 0.3f * nov, 0.05f, 0.99f);
            float base_prio = 0.20f * nov + 0.35f * unc_node + 0.12f * (nodes[b1].salience_ema - 1.0f);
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
            pred.priority = clampf(base_prio * mod_g + mod_b, 0.02f, 5.0f);
        }

        total_ops += ops;
        ++ops_ticks;
        last_step_ops += ops;
        return pred;
    }

    void update_trace_and_delayed(int matched_node,
                                  const std::array<float, D_OBS>& x,
                                  const std::array<float, D_CTX>& c,
                                  const AgentInput& input,
                                  float mag_eff) {
        if (!ctrl.plasticity_frozen && input.has_consequence && trace2.valid &&
            trace2.node_idx >= 0 && nodes[trace2.node_idx].active) {
            Node& t2 = nodes[trace2.node_idx];
            if (t2.h2_hits == 0 || mag_eff <= 1.5f) {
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
        trace2 = trace1;
        trace1.valid = true;
        trace1.node_idx = matched_node;
        trace1.x = x;
        trace1.c = c;
    }

    void run_structural_maintenance(const MgpgLawParams& lp, double* ops) {
        if (ctrl.morphology_frozen) return;
        float s_w = static_cast<float>(lp.s_weight);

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

        if (!probe_ctxs.empty()) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || nodes[i].is_protected || nodes[i].maturity < 0.85f || nodes[i].hits < 6) continue;
                for (int j = i + 1; j < N_MAX; ++j) {
                    if (!nodes[j].active || nodes[j].is_protected || nodes[j].maturity < 0.85f || nodes[j].hits < 6) continue;
                    if (nodes[i].has_ctx != nodes[j].has_ctx) continue;
                    if (edges[i][j] < 0 && dist2<D_OBS>(nodes[i].w_x, nodes[j].w_x) > 0.35f) continue;

                    if (!nodes[i].has_ctx && cosine_sim<D_OUT>(nodes[i].y_target, nodes[j].y_target) < 0.72f) continue;
                    if (nodes[i].has_ctx && cosine_sim<D_CTX>(nodes[i].w_c, nodes[j].w_c) < 0.85f) continue;

                    float min_cos = 1.0f;
                    float sum_mse = 0.0f;
                    for (const auto& pc : probe_ctxs) {
                        auto pi = predict_node_total(i, nodes[i].w_x, pc, s_w, ops);
                        auto pj = predict_node_total(j, nodes[j].w_x, pc, s_w, ops);
                        min_cos = std::min(min_cos, cosine_sim<D_OUT>(pi, pj));
                        sum_mse += mse<D_OUT>(pi, pj);
                    }
                    float mean_mse = sum_mse / static_cast<float>(probe_ctxs.size());
                    if (min_cos > 0.95f && mean_mse < 0.008f) {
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

    void observe_and_learn(const AgentInput& input, const MgpgLawParams& lp) {
        ++active_ticks;
        double ops = 0.0;
        const auto& x = input.x_obs;
        const auto& c = input.c_obs;
        bool c_present = (norm2<D_CTX>(c) > 0.1f);
        float s_w = static_cast<float>(lp.s_weight);

        double tv = std::clamp(ctrl.tempo_vs_tau, 0.05, 20.0);
        float tempo_lr = static_cast<float>(std::sqrt(tv));
        float tau_sens = static_cast<float>(1.0 / std::sqrt(tv));
        float mag_eff = input.consequence_mag * static_cast<float>(std::clamp(ctrl.modulation_gain, 0.0, 20.0));

        if (!ctrl.plasticity_frozen) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active) continue;
                nodes[i].base_rate_ema *= 0.985f;
                nodes[i].utility *= 0.999f;
                ++nodes[i].stale_ticks;
            }
        }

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

        if (!ctrl.morphology_frozen && uninit < 0 && d1 > 0.45f) {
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

        if (!ctrl.plasticity_frozen && uninit >= 0 && (b1 < 0 || d1 > 0.25f)) {
            init_node(uninit, x, c, c_present, 0.6f, false);
            matched_node = uninit;
            d1 = 0.0f;
        } else if (!ctrl.morphology_frozen && input.has_consequence && mag_eff > 2.0f) {
            bool hits_prot = (b1 >= 0 && nodes[b1].is_protected && d1 < 0.35f);
            if (!hits_prot) {
                auto y_pred_cur = (b1 >= 0) ? predict_node_total(b1, x, c, s_w, &ops) : std::array<float, D_OUT>{};
                float cos_err = cosine_sim<D_OUT>(y_pred_cur, input.y_obs);
                if (cos_err < 0.45f && count_protected_nodes() < 8) {
                    int slot = alloc_node_slot();
                    if (slot >= 0) {
                        init_node(slot, x, c, c_present, 1.0f, true);
                        nodes[slot].salience_ema = mag_eff;
                        if (b1 >= 0) edges[slot][b1] = edges[b1][slot] = 0;
                        matched_node = slot;
                        d1 = 0.0f;
                    }
                }
            }
        }

        bool ctx_mismatch_ambig = (!c_present && b1 >= 0 && nodes[b1].hits > 0 && nodes[b1].has_ctx);
        if (!ctrl.morphology_frozen && matched_node == b1 && (ctx_mismatch_ambig || d1 > (c_present ? 1.30f : 0.45f))) {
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
                        if (!sh.has_y) {
                            sh.y_obs_ema = input.y_obs;
                            sh.has_y = true;
                        } else {
                            for (int o = 0; o < D_OUT; ++o) sh.y_obs_ema[o] = 0.5f * sh.y_obs_ema[o] + 0.5f * input.y_obs[o];
                        }
                    }
                }
                if (matched_node == b1) {
                    update_trace_and_delayed(matched_node, x, c, input, mag_eff);
                    total_ops += ops;
                    ++ops_ticks;
                    last_step_ops += ops;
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
                update_trace_and_delayed(-1, x, c, input, mag_eff);
                total_ops += ops;
                ++ops_ticks;
                last_step_ops += ops;
                return;
            }
        }

        if (matched_node < 0) {
            update_trace_and_delayed(-1, x, c, input, mag_eff);
            total_ops += ops;
            ++ops_ticks;
            last_step_ops += ops;
            return;
        }

        Node& nd = nodes[matched_node];
        if (!ctrl.plasticity_frozen) {
            nd.hits += 1;
            nd.stale_ticks = 0;
            nd.base_rate_ema = clampf(nd.base_rate_ema + 0.03f, 0.0f, 1.0f);
            nd.utility = clampf(nd.utility + 0.12f, 0.0f, 3.0f);
            nd.maturity = std::min(1.0f, nd.maturity + 0.15f);
            if (input.has_consequence) {
                nd.salience_ema = 0.85f * nd.salience_ema + 0.15f * mag_eff;
            }

            if (nd.hits == 1) {
                nd.w_x = x;
                nd.w_c = c;
                nd.has_ctx = c_present;
            } else if (!nd.is_protected && d1 < 0.85f) {
                float eta_w = clampf(0.04f * tau_sens, 0.005f, 0.25f);
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += eta_w * (x[d] - nd.w_x[d]);
                normalize_inplace<D_OBS>(nd.w_x);
                if (c_present && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] += eta_w * (c[d] - nd.w_c[d]);
                    normalize_inplace<D_CTX>(nd.w_c);
                }
            }
        }

        if (!ctrl.morphology_frozen && b1 >= 0 && b2 >= 0 && b1 != b2 &&
            nodes[b1].active && nodes[b2].active &&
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

        if (!ctrl.plasticity_frozen && nd.hits >= 2 && !nd.is_protected) {
            float oja_lr = 0.025f * static_cast<float>(lp.oja_scale) * tempo_lr;
            for (int k = 0; k < nd.d_sub; ++k) {
                for (int d = 0; d < D_OBS; ++d) {
                    nd.B[k][d] += oja_lr * z[k] * (dx[d] - z[k] * nd.B[k][d]);
                }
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

            if (!ctrl.morphology_frozen && nd.d_sub < D_SUB_MAX && nd.hits >= 6) {
                float iso_floor = nd.var_perp / static_cast<float>(D_OBS - nd.d_sub);
                if (nd.var_cand > static_cast<float>(lp.dim_thresh) * iso_floor && nd.var_cand > 0.003f) {
                    nd.B[nd.d_sub] = nd.v_cand;
                    nd.d_sub += 1;
                    for (int d = 0; d < D_OBS; ++d) nd.v_cand[d] = agent_rng.normal(0.0f, 1.0f);
                    orthogonalize_against(nd.v_cand, nd.B, nd.d_sub);
                    nd.var_cand = 0.0f;
                }
            }
            ops += static_cast<double>(nd.d_sub * D_OBS * 4);
        }

        if (!ctrl.plasticity_frozen && input.has_consequence) {
            nd.conseq_hits += 1;
            std::array<float, D_OUT> yS{};
            if (s_w > 0.0f) yS = S.predict(x, c, &ops);
            std::array<float, D_OUT> yF = predict_node_local(matched_node, x, c, s_w, &ops);
            std::array<float, D_OUT> y_comb{};
            for (int o = 0; o < D_OUT; ++o) y_comb[o] = s_w * yS[o] + yF[o];
            float cos_tot = cosine_sim<D_OUT>(y_comb, input.y_obs);

            std::array<float, D_OUT> err_tot{};
            float err_sq = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                err_tot[o] = input.y_obs[o] - y_comb[o];
                err_sq += err_tot[o] * err_tot[o];
            }

            float prev_norm = norm2<D_OUT>(nd.err_vec_ema);
            if (prev_norm > 0.04f) {
                float c_err = cosine_sim<D_OUT>(err_tot, nd.err_vec_ema);
                nd.consistency_ema = 0.80f * nd.consistency_ema + 0.20f * c_err;
            }
            for (int o = 0; o < D_OUT; ++o) nd.err_vec_ema[o] = 0.80f * nd.err_vec_ema[o] + 0.20f * err_tot[o];
            nd.err_sq_ema = 0.85f * nd.err_sq_ema + 0.15f * (err_sq / static_cast<float>(D_OUT));

            if (s_w > 0.0f && lp.lr_s_scale > 0.0 && c_present && !nd.is_protected && nd.maturity >= 0.7f) {
                float lr_s_on = ((cos_tot < 0.25f && nd.consistency_ema > 0.35f) ? 0.008f : 0.0025f) *
                                static_cast<float>(lp.lr_s_scale) * tempo_lr;
                S.update(x, c, input.y_obs, lr_s_on, 1e-4f, &ops);
            }

            std::array<float, D_CTX> dctx{};
            if (c_present && nd.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) dctx[d] = c[d] - nd.w_c[d];
            }
            bool strong_shift = (c_present && cos_tot < 0.25f && nd.consistency_ema > 0.30f);
            float lr_f = ((nd.conseq_hits <= 2 || nd.is_protected || strong_shift) ? 0.85f : 0.35f) *
                         static_cast<float>(lp.lr_f_scale) * tempo_lr;
            lr_f = clampf(lr_f, 0.01f, 1.0f);
            float lr_w = clampf(0.28f * static_cast<float>(lp.lr_f_scale) * tempo_lr, 0.01f, 0.8f);
            auto y_tot_now = predict_node_total(matched_node, x, c, s_w, &ops);
            for (int o = 0; o < D_OUT; ++o) {
                float e_loc = input.y_obs[o] - y_tot_now[o];
                nd.y_target[o] += lr_f * e_loc;
                for (int k = 0; k < nd.d_sub; ++k) nd.W_z[o][k] = 0.997f * nd.W_z[o][k] + lr_w * e_loc * z[k];
                for (int d = 0; d < D_CTX; ++d) nd.W_c[o][d] = 0.997f * nd.W_c[o][d] + lr_w * e_loc * dctx[d];
            }
            ops += static_cast<double>(D_OUT * (nd.d_sub + D_CTX) * 2);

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

                    if (!ctrl.morphology_frozen && nd.hits >= 6 && nd.mode_w1 > 1.3f && nd.mode_w2 > 1.3f &&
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
                } else if (!ctrl.morphology_frozen) {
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

        update_trace_and_delayed(matched_node, x, c, input, mag_eff);

        if (!ctrl.morphology_frozen && active_ticks % 25 == 0) {
            run_structural_maintenance(lp, &ops);
        }

        total_ops += ops;
        ++ops_ticks;
        last_step_ops += ops;
    }

    void quiet_step(const MgpgLawParams& lp) {
        ++agent_quiet_ticks;
        double ops = 0.0;
        if (agent_quiet_ticks == 1) {
            trace1.valid = false;
            trace2.valid = false;
        }
        if (ctrl.plasticity_frozen || lp.s_weight <= 0.0 || lp.lr_s_scale <= 0.0 || lp.quiet_reps <= 0) {
            return;
        }

        std::vector<int> pool;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && !nodes[i].is_protected &&
                nodes[i].has_ctx && nodes[i].maturity >= 0.75f && nodes[i].conseq_hits >= 2) {
                pool.push_back(i);
            }
        }
        if (pool.empty()) return;

        float s_w = static_cast<float>(lp.s_weight);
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
            float w = (0.15f + std::sqrt(disc2)) * (0.3f + nodes[idx].utility);
            weights[k] = w;
            wsum += w;
        }

        double tv = std::clamp(ctrl.tempo_vs_tau, 0.05, 20.0);
        float mod_q = static_cast<float>(std::clamp(ctrl.modulation_gain, 0.1, 10.0));
        float q_lr = 0.008f * static_cast<float>(lp.lr_s_scale) * static_cast<float>(std::sqrt(tv)) * mod_q;
        q_lr = clampf(q_lr, 0.0005f, 0.04f);

        for (int rep = 0; rep < lp.quiet_reps; ++rep) {
            float u = agent_rng.uniform(0.0f, wsum);
            size_t chosen = 0;
            float acc = 0.0f;
            for (size_t k = 0; k < pool.size(); ++k) {
                acc += weights[k];
                if (acc >= u) { chosen = k; break; }
            }
            int idx = pool[chosen];
            const Node& nd = nodes[idx];

            std::array<float, D_OBS> x_gen = nd.w_x;
            for (int d = 0; d < nd.d_sub; ++d) {
                float eps_z = agent_rng.normal(0.0f, 0.06f);
                for (int j = 0; j < D_OBS; ++j) x_gen[j] += eps_z * nd.B[d][j];
            }
            normalize_inplace<D_OBS>(x_gen);
            std::array<float, D_CTX> c_gen = nd.w_c;

            auto y_target = predict_node_total(idx, x_gen, c_gen, s_w, &ops);
            normalize_inplace<D_OUT>(y_target);
            S.update(x_gen, c_gen, y_target, q_lr, 1e-4f, &ops);
        }

        if (!ctrl.morphology_frozen && agent_quiet_ticks % 25 == 0) {
            run_structural_maintenance(lp, &ops);
        }

        total_ops += ops;
        ++ops_ticks;
        last_step_ops += ops;
    }

    void step() {
        tick++;
        last_step_ops = 0.0;
        WorldStep ws = driver.next_step();
        MgpgLawParams lp = resolve_mgpg_law(ctrl);

        if (!ws.input.has_input) {
            quiet_ticks++;
            quiet_step(lp);
            last_mean_act *= 0.85;
            last_max_abs_act *= 0.90;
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
        AgentPrediction pred = predict(obs_only, lp);

        // Compute activity metrics from active prototype affinities
        double act_sum = 0.0;
        double max_act = 0.0;
        int act_cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active || nodes[i].hits == 0) continue;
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

        observe_and_learn(ws.input, lp);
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
        trace1.serialize(w);
        trace2.serialize(w);
        w.write_pod(active_ticks);
        w.write_pod(agent_quiet_ticks);
        w.write_pod(total_ops);
        w.write_pod(ops_ticks);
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
        uint32_t nn = static_cast<uint32_t>(count_active_nodes());
        w.write_pod(nn);
        for (int32_t i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            w.write_pod(i);
            nodes[i].serialize(w);
        }

        uint32_t ne = static_cast<uint32_t>(count_active_edges());
        w.write_pod(ne);
        for (int32_t i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            for (int32_t j = i + 1; j < N_MAX; ++j) {
                if (nodes[j].active && edges[i][j] >= 0) {
                    w.write_pod(i);
                    w.write_pod(j);
                    w.write_pod(edges[i][j]);
                }
            }
        }

        uint32_t ns = 0;
        for (int k = 0; k < M_SHADOW; ++k) if (shadows[k].active) ns++;
        w.write_pod(ns);
        for (int32_t k = 0; k < M_SHADOW; ++k) {
            if (!shadows[k].active) continue;
            w.write_pod(k);
            shadows[k].serialize(w);
        }

        uint32_t nd = 0;
        for (int d = 0; d < M_DORMANT; ++d) if (dormant[d].active) nd++;
        w.write_pod(nd);
        for (int32_t d = 0; d < M_DORMANT; ++d) {
            if (!dormant[d].active) continue;
            w.write_pod(d);
            dormant[d].serialize(w);
        }

        w.write_pod(num_splits);
        w.write_pod(num_merges);
        w.write_pod(num_prunes);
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
        trace1.deserialize(r);
        trace2.deserialize(r);
        r.read_pod(active_ticks);
        r.read_pod(agent_quiet_ticks);
        r.read_pod(total_ops);
        r.read_pod(ops_ticks);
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
        if (r.remaining() != 0) throw std::runtime_error("Trailing bytes in MGPG core payload");

        for (int i = 0; i < N_MAX; ++i) {
            nodes[i] = Node{};
            edges[i].fill(-1);
        }
        for (auto& sh : shadows) sh = ShadowSlot{};
        for (auto& dm : dormant) dm = DormantSlot{};

        ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
        uint32_t nn = 0;
        mr.read_pod(nn);
        if (nn > static_cast<uint32_t>(N_MAX)) throw std::runtime_error("Invalid MGPG node count");
        for (uint32_t c = 0; c < nn; ++c) {
            int32_t idx = -1;
            mr.read_pod(idx);
            if (idx < 0 || idx >= N_MAX) throw std::runtime_error("Invalid MGPG node index");
            nodes[idx].deserialize(mr);
        }

        uint32_t ne = 0;
        mr.read_pod(ne);
        if (ne > static_cast<uint32_t>(N_MAX * N_MAX)) throw std::runtime_error("Invalid MGPG edge count");
        for (uint32_t c = 0; c < ne; ++c) {
            int32_t i = -1, j = -1, age = -1;
            mr.read_pod(i);
            mr.read_pod(j);
            mr.read_pod(age);
            if (i < 0 || i >= N_MAX || j < 0 || j >= N_MAX || age < 0) {
                throw std::runtime_error("Invalid MGPG edge record");
            }
            edges[i][j] = edges[j][i] = age;
        }

        uint32_t ns = 0;
        mr.read_pod(ns);
        if (ns > static_cast<uint32_t>(M_SHADOW)) throw std::runtime_error("Invalid MGPG shadow count");
        for (uint32_t c = 0; c < ns; ++c) {
            int32_t k = -1;
            mr.read_pod(k);
            if (k < 0 || k >= M_SHADOW) throw std::runtime_error("Invalid MGPG shadow index");
            shadows[k].deserialize(mr);
        }

        uint32_t nd = 0;
        mr.read_pod(nd);
        if (nd > static_cast<uint32_t>(M_DORMANT)) throw std::runtime_error("Invalid MGPG dormant count");
        for (uint32_t c = 0; c < nd; ++c) {
            int32_t d = -1;
            mr.read_pod(d);
            if (d < 0 || d >= M_DORMANT) throw std::runtime_error("Invalid MGPG dormant index");
            dormant[d].deserialize(mr);
        }

        mr.read_pod(num_splits);
        mr.read_pod(num_merges);
        mr.read_pod(num_prunes);
        if (mr.remaining() != 0) throw std::runtime_error("Trailing bytes in MGPG morpho payload");
    }

    std::string rng_sha256() const {
        ByteWriter w;
        w.write_pod(driver.world.rng.s);
        w.write_pod(driver.sched_rng.s);
        w.write_pod(agent_rng.s);
        return Sha256::hash_hex(w.buf.data(), w.buf.size());
    }

    std::string envelope_sha256() const {
        auto env = wrap_sc19_envelope(SC19_SUBSTRATE_MGPG, serialize_core(), serialize_morpho(), morpho_meta());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

int run_runtime(const VivariumOptsV2& opt) {
    if (opt.variant != "default") {
        MgpgLawParams lp{};
        if (!lookup_mgpg_law(opt.variant, lp)) {
            throw std::runtime_error("unknown MGPG --variant: " + opt.variant);
        }
    }
    if (opt.individual_dir.empty()) {
        throw std::runtime_error("--individual-dir is required for mode=" + opt.mode);
    }
    install_signal_handlers();
    std::filesystem::path ind_dir(opt.individual_dir);
    std::filesystem::create_directories(ind_dir);
    IndividualMetaInfo meta = load_individual_meta_info(ind_dir);
    uint64_t ckpt_seq = meta.next_ckpt_seq;
    std::string last_ckpt_id;

    MGPGRuntime st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto unwrapped = load_and_verify_checkpoint_fail_closed_v2(opt.resume_ckpt, SC19_SUBSTRATE_MGPG, bin_sha);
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
            MgpgLawParams lp{};
            if (!lookup_mgpg_law(next.active_law, lp)) {
                err = "unsupported MGPG law: " + next.active_law + " (supported: default|mgpg|fast_slow|oja_bcm|predictive_hebb|fast_only|slow_consol)";
                return false;
            }
        } else if (type == "blend_law") {
            MgpgLawParams lp1{}, lp2{};
            if (!lookup_mgpg_law(next.active_law, lp1)) {
                err = "unsupported MGPG base_law: " + next.active_law;
                return false;
            }
            if (!lookup_mgpg_law(next.blend_law_target, lp2)) {
                err = "unsupported MGPG target_law: " + next.blend_law_target;
                return false;
            }
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto res = publish_atomic_checkpoint_v2(
            ind_dir, meta, ckpt_seq++, SC19_SUBSTRATE_MGPG, SUBSTRATE_NAME,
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
        if (opt.variant != "default") {
            MgpgLawParams lp{};
            if (!lookup_mgpg_law(opt.variant, lp)) {
                throw std::runtime_error("unknown MGPG --variant: " + opt.variant);
            }
        }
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
            return run_test_recovery_v2(argv[0], opt, SUBSTRATE_NAME, SC19_SUBSTRATE_HTLF);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
