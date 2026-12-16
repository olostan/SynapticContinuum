// ============================================================================
// SO-19 Vivarium v2 Native Runtime: HTLF (Heterogeneous Tile-Local Field)
// ============================================================================
// Hardware-friendly SoA tile-local dynamical field (N_TILES=16, TILE_W=32),
// 4 selectable local laws (L0_FAST_SENS, L1_PHASE_BIND, L2_PRED_CODE,
// L3_CONSOL_SLOW), surprise-reversible metaplasticity, O(1) LSH routing,
// learned local law-gating with hysteresis, and sparse inter-tile packet
// links coupled to continuous multi-regime MorphoWorld lifetimes with full
// SC19V2 dynamic-morphology checkpointing, RamTelemetryRing gzip telemetry,
// and live typed SC19 dynamic controls.
//
// Compile (M5 Pro):
//   clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -lz \
//     -Isrc src/so19_vivarium_htlf.cpp -o build/so19_vivarium_htlf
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

static constexpr const char* SUBSTRATE_NAME = "SO19_HTLF_V2";

enum class LawMode : int32_t {
    LEARNED_GATE = 0,
    STATIC_HETERO = 1,
    FIXED_MIX = 2
};

enum LawId : int {
    L0_FAST_SENS = 0,
    L1_PHASE_BIND = 1,
    L2_PRED_CODE = 2,
    L3_CONSOL_SLOW = 3,
    N_LAWS = 4
};

struct HtlfLawSpec {
    bool use_learned_gate = false;
    bool use_static_hetero = false;
    std::array<float, N_LAWS> weights{0.25f, 0.25f, 0.25f, 0.25f};
    float wx_lr_mult = 1.0f;
};

inline bool lookup_htlf_law(const std::string& law, HtlfLawSpec& out) {
    if (law == "default" || law == "learned_gate") {
        out = {true, false, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f};
        return true;
    }
    if (law == "static_hetero") {
        out = {false, true, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f};
        return true;
    }
    if (law == "L0" || law == "L0_FAST_SENS" || law == "homog_fast") {
        out = {false, false, {1.0f, 0.0f, 0.0f, 0.0f}, 1.0f};
        return true;
    }
    if (law == "L1" || law == "L1_PHASE_BIND") {
        out = {false, false, {0.0f, 1.0f, 0.0f, 0.0f}, 1.0f};
        return true;
    }
    if (law == "L2" || law == "L2_PRED_CODE" || law == "predictive_hebb") {
        out = {false, false, {0.0f, 0.0f, 1.0f, 0.0f}, 1.25f};
        return true;
    }
    if (law == "L3" || law == "L3_CONSOL_SLOW") {
        out = {false, false, {0.0f, 0.0f, 0.0f, 1.0f}, 0.85f};
        return true;
    }
    if (law == "oja_bcm") {
        out = {false, false, {0.45f, 0.10f, 0.45f, 0.00f}, 1.60f};
        return true;
    }
    return false;
}

// ============================================================================
// Continuous Multi-Regime MorphoWorld Driver (identical schedule to MGPG)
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
// HTLF Config & Runtime Field (N_TILES=16, TILE_W=32)
// ============================================================================
struct HTLFConfig {
    int32_t n_tiles = 16;
    static constexpr int TILE_W = 32;
    static constexpr int MAX_LINKS_PER_TILE = 4;
    static constexpr int LSH_TABLES = 2;
    static constexpr int LSH_BITS = 3;
    static constexpr int LSH_BUCKETS = 1 << LSH_BITS; // 8
    static constexpr int BUCKET_CAP = 4;
    int32_t k_active = 3;
    float beta_hyst = 0.060f;
    float tau_g = 0.65f;
    float tau_route = 0.25f;
};

struct HTLFRuntime {
    static constexpr int TW = HTLFConfig::TILE_W;
    static constexpr int ML = HTLFConfig::MAX_LINKS_PER_TILE;
    static constexpr int LT = HTLFConfig::LSH_TABLES;
    static constexpr int LB = HTLFConfig::LSH_BUCKETS;
    static constexpr int BC = HTLFConfig::BUCKET_CAP;

    uint64_t seed = 230001;
    int64_t tick = 0;
    int64_t exper_events = 0;
    int64_t quiet_ticks = 0;
    MorphoWorldDriver driver;

    HTLFConfig cfg;
    Rng rng;

    // Unit-level state [N_TILES * TW]
    std::vector<float> u_fast;
    std::vector<float> z_re;
    std::vector<float> z_im;
    std::vector<float> h_pc;
    std::vector<float> h_slow;
    std::vector<float> meta_tag;
    std::vector<float> elig_prev;

    // Tile-local synaptic matrices
    std::vector<float> W_x;
    std::vector<float> W_c;
    std::vector<float> W_y;

    // Secondary hypothesis & quiet replay slots
    std::vector<float> alt_y;
    std::vector<float> replay_x;
    std::vector<float> replay_c;
    std::vector<float> replay_y;

    // Dynamic morphology / routing / law state
    std::vector<float> proto_x;
    std::vector<float> proto_c;
    std::vector<float> g_tile;
    std::vector<float> g_logits;
    std::vector<float> hyst_accum;

    // Sparse inter-tile links
    std::vector<int32_t> links;
    std::vector<float> link_w;

    // Tile scalars [N_TILES * 8]
    std::vector<float> scalars;

    // Sparse packet accumulation buffers
    std::vector<float> pkt_real;
    std::vector<float> pkt_z_re;
    std::vector<float> pkt_z_im;
    std::vector<float> pkt_energy;
    std::vector<int32_t> dirty_pkt_tiles;

    // LSH routing index
    std::vector<int32_t> lsh_buckets;
    std::vector<int32_t> lsh_counts;
    std::array<std::array<float, D_OBS + D_CTX>, LT * HTLFConfig::LSH_BITS> lsh_planes{};

    // Active frontier & scratch
    std::vector<int32_t> active_tiles;
    std::vector<float> active_weights;
    std::vector<uint8_t> cand_mark;
    int32_t cold_cursor = 0;

    std::array<float, TW> omega_u{};

    // Counters
    uint64_t ticks_total = 0;
    uint64_t active_bytes_accum = 0;
    uint64_t active_ops_accum = 0;
    uint64_t law_switch_events = 0;
    double law_delta_l1_accum = 0.0;
    uint64_t law_updates_count = 0;
    int64_t num_splits = 0; // sparse inter-tile link sprouts
    int64_t num_merges = 0; // consolidated tile synchronizations
    int64_t num_prunes = 0; // sparse inter-tile link prunes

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

    static inline float fast_tanh(float x) { return std::tanh(x); }

    static inline float dot_raw(const float* a, const float* b, int n) {
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    int compute_lsh_bucket(int table, const float* x, const float* c) const {
        int code = 0;
        const int base = table * HTLFConfig::LSH_BITS;
        for (int b = 0; b < HTLFConfig::LSH_BITS; ++b) {
            const auto& plane = lsh_planes[base + b];
            float acc = 0.0f;
            if (table == 0 && c) {
                for (int d = 0; d < D_CTX; ++d) acc += plane[D_OBS + d] * c[d];
            } else {
                for (int d = 0; d < D_OBS; ++d) acc += plane[d] * x[d];
                if (c) {
                    for (int d = 0; d < D_CTX; ++d) acc += 0.35f * plane[D_OBS + d] * c[d];
                }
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
                if (lsh_buckets[idx_base + s] == tile) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                int pos = lsh_counts[tbl * LB + b] % BC;
                lsh_buckets[idx_base + pos] = tile;
                lsh_counts[tbl * LB + b]++;
            }
        }
    }

    void init(uint64_t s, const std::string& variant = "default") {
        seed = s;
        tick = 0;
        exper_events = 0;
        quiet_ticks = 0;
        driver.init(seed);

        cfg = HTLFConfig{};
        cfg.n_tiles = 16;
        cfg.k_active = 3;
        rng = Rng(seed + 10000ULL);

        const int NT = cfg.n_tiles;
        u_fast.assign(NT * TW, 0.0f);
        z_re.assign(NT * TW, 0.0f);
        z_im.assign(NT * TW, 0.0f);
        h_pc.assign(NT * TW, 0.0f);
        h_slow.assign(NT * TW, 0.0f);
        meta_tag.assign(NT * TW, 0.0f);
        elig_prev.assign(NT * TW, 0.0f);

        W_x.assign(NT * D_OBS * TW, 0.0f);
        W_c.assign(NT * D_CTX * TW, 0.0f);
        W_y.assign(NT * D_OUT * TW, 0.0f);

        alt_y.assign(NT * D_OUT, 0.0f);
        replay_x.assign(NT * D_OBS, 0.0f);
        replay_c.assign(NT * D_CTX, 0.0f);
        replay_y.assign(NT * D_OUT, 0.0f);

        proto_x.assign(NT * D_OBS, 0.0f);
        proto_c.assign(NT * D_CTX, 0.0f);
        g_tile.assign(NT * N_LAWS, 0.25f);
        g_logits.assign(NT * N_LAWS, 0.0f);
        hyst_accum.assign(NT * N_LAWS, 0.0f);

        links.assign(NT * ML, -1);
        link_w.assign(NT * ML, 0.0f);
        scalars.assign(NT * 8, 0.0f);

        pkt_real.assign(NT * TW, 0.0f);
        pkt_z_re.assign(NT * TW, 0.0f);
        pkt_z_im.assign(NT * TW, 0.0f);
        pkt_energy.assign(NT, 0.0f);
        dirty_pkt_tiles.clear();

        lsh_buckets.assign(LT * LB * BC, -1);
        lsh_counts.assign(LT * LB, 0);
        cand_mark.assign(NT, 0);
        cold_cursor = 0;

        for (int u = 0; u < TW; ++u) {
            omega_u[u] = 0.04f * std::sin(0.9f * float(u) + 0.3f);
        }
        for (int p = 0; p < LT * HTLFConfig::LSH_BITS; ++p) {
            for (int d = 0; d < D_OBS + D_CTX; ++d) {
                lsh_planes[p][d] = rng.normal(0.0f, 1.0f);
            }
        }

        const float inv_sqrt_x = 1.0f / std::sqrt(float(D_OBS));
        const float inv_sqrt_c = 1.0f / std::sqrt(float(D_CTX));
        for (int t = 0; t < NT; ++t) {
            for (int d = 0; d < D_OBS; ++d) {
                for (int u = 0; u < TW; ++u) {
                    W_x[(t * D_OBS + d) * TW + u] = rng.normal(0.0f, inv_sqrt_x);
                }
            }
            for (int d = 0; d < D_CTX; ++d) {
                for (int u = 0; u < TW; ++u) {
                    W_c[(t * D_CTX + d) * TW + u] = rng.normal(0.0f, inv_sqrt_c);
                }
            }
            for (int o = 0; o < D_OUT; ++o) {
                for (int u = 0; u < TW; ++u) {
                    W_y[(t * D_OUT + o) * TW + u] = rng.normal(0.0f, 0.02f);
                }
            }

            float nx = 0.0f, nc = 0.0f;
            for (int d = 0; d < D_OBS; ++d) {
                float v = rng.normal(0.0f, 1.0f);
                proto_x[t * D_OBS + d] = v;
                nx += v * v;
            }
            nx = std::sqrt(std::max(1e-8f, nx));
            for (int d = 0; d < D_OBS; ++d) proto_x[t * D_OBS + d] /= nx;

            for (int d = 0; d < D_CTX; ++d) {
                float v = rng.normal(0.0f, 1.0f);
                proto_c[t * D_CTX + d] = v;
                nc += v * v;
            }
            nc = std::sqrt(std::max(1e-8f, nc));
            for (int d = 0; d < D_CTX; ++d) proto_c[t * D_CTX + d] /= nc;

            // 2 ring links + 1 small-world link; slot 3 open for dynamic sprouting
            for (int l = 0; l < 3; ++l) {
                int dst = (l < 2) ? ((t + l + 1) % NT) : rng.randint(0, NT);
                if (dst == t) dst = (t + 1) % NT;
                links[t * ML + l] = dst;
                link_w[t * ML + l] = (l < 2) ? 0.35f : 0.20f;
            }
            links[t * ML + 3] = -1;
            link_w[t * ML + 3] = 0.0f;

            for (int k = 0; k < N_LAWS; ++k) {
                g_tile[t * N_LAWS + k] = 0.25f;
                g_logits[t * N_LAWS + k] = 0.0f;
            }
            insert_lsh(t, &proto_x[t * D_OBS], &proto_c[t * D_CTX]);
        }

        active_tiles.clear();
        for (int k = 0; k < std::min(cfg.k_active, NT); ++k) active_tiles.push_back(k);
        active_weights.assign(active_tiles.size(), 1.0f / std::max<size_t>(1, active_tiles.size()));

        ticks_total = 0;
        active_bytes_accum = 0;
        active_ops_accum = 0;
        law_switch_events = 0;
        law_delta_l1_accum = 0.0;
        law_updates_count = 0;
        num_splits = 0;
        num_merges = 0;
        num_prunes = 0;

        ctrl = Sc19ControlState{};
        if (variant != "default") {
            HtlfLawSpec ls{};
            if (!lookup_htlf_law(variant, ls)) {
                throw std::runtime_error("unknown HTLF --variant: " + variant);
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

    int count_active_edges() const {
        int cnt = 0;
        for (int idx = 0; idx < cfg.n_tiles * ML; ++idx) {
            if (links[idx] >= 0 && links[idx] < cfg.n_tiles) cnt++;
        }
        return cnt;
    }

    float compute_effective_rank() const {
        std::array<std::array<double, D_OUT>, D_OUT> G{};
        double tr = 0.0;
        for (int t = 0; t < cfg.n_tiles; ++t) {
            const int wy_off = t * D_OUT * TW;
            for (int i = 0; i < D_OUT; ++i) {
                for (int j = i; j < D_OUT; ++j) {
                    double s = 0.0;
                    for (int u = 0; u < TW; ++u) {
                        s += double(W_y[wy_off + i * TW + u]) * double(W_y[wy_off + j * TW + u]);
                    }
                    G[i][j] += s;
                    if (i != j) G[j][i] += s;
                }
            }
        }
        for (int i = 0; i < D_OUT; ++i) tr += G[i][i];
        if (tr < 1e-12) return 1.0f;
        double tr2 = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            for (int j = 0; j < D_OUT; ++j) tr2 += G[i][j] * G[i][j];
        }
        return static_cast<float>((tr * tr) / std::max(1e-12, tr2));
    }

    void recompute_weight_norm_and_finite() {
        double acc = 0.0;
        bool ok = true;
        for (float v : W_x) { acc += double(v) * double(v); ok = ok && std::isfinite(v); }
        for (float v : W_c) { acc += double(v) * double(v); ok = ok && std::isfinite(v); }
        for (float v : W_y) { acc += double(v) * double(v); ok = ok && std::isfinite(v); }
        for (float v : u_fast) ok = ok && std::isfinite(v);
        for (float v : g_tile) ok = ok && std::isfinite(v);
        last_weight_norm = std::sqrt(std::max(0.0, acc));
        finite_ok = ok && std::isfinite(last_mean_act) && std::isfinite(last_max_abs_act) && std::isfinite(last_weight_norm);
    }

    void resolve_tile_law_weights(int t, const float* g_learned, float* g_out, float& out_wx_mult) const {
        HtlfLawSpec base{};
        if (!lookup_htlf_law(ctrl.active_law, base)) {
            lookup_htlf_law("default", base);
        }
        auto get_vec = [&](const HtlfLawSpec& sp) -> std::array<float, N_LAWS> {
            if (sp.use_learned_gate) {
                return {g_learned[0], g_learned[1], g_learned[2], g_learned[3]};
            }
            if (sp.use_static_hetero) {
                std::array<float, N_LAWS> v{0.0f, 0.0f, 0.0f, 0.0f};
                v[t % N_LAWS] = 1.0f;
                return v;
            }
            return sp.weights;
        };

        auto v1 = get_vec(base);
        out_wx_mult = base.wx_lr_mult;
        if (!ctrl.blend_law_target.empty() && ctrl.law_blend_alpha > 0.0) {
            HtlfLawSpec tgt{};
            if (lookup_htlf_law(ctrl.blend_law_target, tgt)) {
                auto v2 = get_vec(tgt);
                float a = static_cast<float>(std::clamp(ctrl.law_blend_alpha, 0.0, 1.0));
                float b = 1.0f - a;
                for (int l = 0; l < N_LAWS; ++l) v1[l] = b * v1[l] + a * v2[l];
                out_wx_mult = b * out_wx_mult + a * tgt.wx_lr_mult;
            }
        }
        float sum = 0.0f;
        for (int l = 0; l < N_LAWS; ++l) sum += std::max(0.0f, v1[l]);
        if (sum > 1e-8f) {
            for (int l = 0; l < N_LAWS; ++l) g_out[l] = std::max(0.0f, v1[l]) / sum;
        } else {
            for (int l = 0; l < N_LAWS; ++l) g_out[l] = 0.25f;
        }
    }

    void step() {
        tick++;
        ticks_total++;
        WorldStep ws = driver.next_step();
        const AgentInput& in = ws.input;
        const bool allow_plasticity = !ctrl.plasticity_frozen;
        const bool allow_morphology = !ctrl.morphology_frozen;

        if (!in.has_input) quiet_ticks++;
        else exper_events++;

        const int NT = cfg.n_tiles;
        const int K = std::min<int>(cfg.k_active, NT);

        const float tv = static_cast<float>(std::clamp(ctrl.tempo_vs_tau, 0.05, 20.0));
        const float mod_gain = static_cast<float>(std::clamp(ctrl.modulation_gain, 0.0, 20.0));
        const float mod_bias = static_cast<float>(std::clamp(ctrl.modulation_bias, -10.0, 10.0));
        const float alpha_fast_eff = std::clamp(0.92f / std::sqrt(tv), 0.15f, 0.99f);

        float c_norm2 = 0.0f;
        if (in.has_input) {
            for (int d = 0; d < D_CTX; ++d) c_norm2 += in.c_obs[d] * in.c_obs[d];
        }
        const bool has_c = in.has_input && (c_norm2 > 1e-4f);

        // 1. Gather O(1) candidate tiles
        int cands[32];
        int n_cands = 0;
        auto push_cand = [&](int t) {
            if (t < 0 || t >= NT || cand_mark[t] || n_cands >= 32) return;
            cand_mark[t] = 1;
            cands[n_cands++] = t;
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
            while (n_cands < std::min(NT, K + 3) && tries < NT) {
                push_cand(cold_cursor);
                cold_cursor = (cold_cursor + 1) % NT;
                tries++;
            }
        }

        // 2. Score ONLY candidate tiles
        struct CandScore { int tile; float score; };
        CandScore scored[32];
        for (int i = 0; i < n_cands; ++i) {
            int t = cands[i];
            bool was_prev_active = false;
            for (int pt : active_tiles) {
                if (pt == t) { was_prev_active = true; break; }
            }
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
                if (has_c) {
                    s = 0.10f * sx_sim + 0.90f * sc_sim + 0.12f * pkt_energy[t]
                      + 0.04f * res_n - 0.10f * fatigue;
                } else {
                    s = 0.40f * sx_sim + 0.55f * pkt_energy[t]
                      + (was_prev_active ? 0.90f * res_n : 0.10f * res_n) - 0.02f * fatigue;
                }
            } else {
                s = 0.45f * pkt_energy[t] + (was_prev_active ? 0.45f : 0.10f) * res_n + replay_bonus - 0.08f * fatigue;
            }
            scored[i] = {t, s};
            cand_mark[t] = 0;
        }

        std::partial_sort(scored, scored + K, scored + n_cands,
                          [](const CandScore& a, const CandScore& b) { return a.score > b.score; });

        active_tiles.resize(K);
        active_weights.resize(K);
        float max_s = scored[0].score;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            active_tiles[k] = scored[k].tile;
            float w = std::exp((scored[k].score - max_s) / cfg.tau_route);
            active_weights[k] = w;
            w_sum += w;
        }
        for (int k = 0; k < K; ++k) active_weights[k] /= std::max(1e-8f, w_sum);

        size_t tick_bytes = size_t(n_cands) * (D_OBS + D_CTX + 16) * sizeof(float) + size_t(K) * 8080ULL;
        uint64_t tick_ops = uint64_t(n_cands) * (D_OBS + D_CTX) + uint64_t(K) * (TW * (D_OBS + D_CTX + D_OUT) + 3 * TW * D_OBS);

        // 3. Run Tile-Local Heterogeneous Dynamical Laws on K active tiles
        std::array<float, D_OUT> y_pred_acc{};
        std::array<float, D_OUT> y_h2_acc{};
        std::array<std::array<float, D_OUT>, 3> tile_y_preds{};
        std::array<float, 3> tile_pc_mses{};
        std::array<std::array<float, TW>, 3> tile_r{};
        std::array<std::array<float, TW>, 3> tile_r_L1{};
        std::array<std::array<std::array<float, TW>, N_LAWS>, 3> tile_r_laws{};
        std::array<float, 3> tile_flux{};

        double act_abs_sum = 0.0;
        double act_max = 0.0;

        for (int k = 0; k < K; ++k) {
            const int t = active_tiles[k];
            const int u_off = t * TW;
            const int wx_off = t * D_OBS * TW;
            const int wc_off = t * D_CTX * TW;
            const int wy_off = t * D_OUT * TW;

            float s_x[TW]{};
            float s_c[TW]{};
            float drive[TW]{};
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
                    float tc = has_c ? fast_tanh(0.85f * s_c[u]) : 0.0f;
                    drive[u] = (0.58f * s_x[u] * (0.65f + 0.90f * tc) + 0.28f * tc) * mod_gain + 0.05f * mod_bias;
                }
            }

            // LAW 0: L0_FAST_SENS
            float flux_acc = 0.0f;
            float u_fast_new[TW];
            for (int u = 0; u < TW; ++u) {
                float target = fast_tanh(drive[u] + 0.20f * pkt_real[u_off + u]);
                float nv = (1.0f - alpha_fast_eff) * u_fast[u_off + u] + alpha_fast_eff * target;
                flux_acc += std::abs(nv - u_fast[u_off + u]);
                u_fast_new[u] = nv;
                tile_r_laws[k][L0_FAST_SENS][u] = nv;
            }
            tile_flux[k] = flux_acc / float(TW);

            // LAW 1: L1_PHASE_BIND (with tempo omega_u * tv)
            float zbar_re = 0.0f, zbar_im = 0.0f;
            for (int u = 0; u < TW; ++u) {
                zbar_re += z_re[u_off + u];
                zbar_im += z_im[u_off + u];
            }
            zbar_re /= float(TW);
            zbar_im /= float(TW);

            float z_re_new[TW], z_im_new[TW];
            for (int u = 0; u < TW; ++u) {
                float om = omega_u[u] * tv;
                float cw = std::cos(om);
                float sw = std::sin(om);
                float zr_rot = z_re[u_off + u] * cw - z_im[u_off + u] * sw;
                float zi_rot = z_re[u_off + u] * sw + z_im[u_off + u] * cw;
                float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
                float r = std::sqrt(r2);
                float shunt = r / (r + 0.15f);

                float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
                if (in.has_input && has_c) {
                    float phi = 0.65f * s_c[u] + 0.30f * std::sin(0.7f * float(u));
                    float amp = 0.90f * fast_tanh(drive[u]);
                    inj_re = amp * std::cos(phi);
                    inj_im = amp * std::sin(phi);
                    decay_z = 0.35f;
                } else if (in.has_input) {
                    inj_re = 0.05f * fast_tanh(s_x[u]);
                    inj_im = 0.0f;
                    decay_z = 0.92f;
                }
                float nr = decay_z * zr_rot + inj_re + 0.15f * pkt_z_re[u_off + u]
                         - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot;
                float ni = decay_z * zi_rot + inj_im + 0.15f * pkt_z_im[u_off + u]
                         - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot;
                z_re_new[u] = std::clamp(nr, -2.0f, 2.0f);
                z_im_new[u] = std::clamp(ni, -2.0f, 2.0f);
                float r_l1 = 0.85f * z_re_new[u] + 0.35f * z_im_new[u];
                tile_r_laws[k][L1_PHASE_BIND][u] = r_l1;
                tile_r_L1[k][u] = r_l1;
            }

            // LAW 2: L2_PRED_CODE
            float h_cur[TW];
            for (int u = 0; u < TW; ++u) {
                h_cur[u] = 0.40f * h_pc[u_off + u] + 0.60f * fast_tanh(drive[u]);
            }
            float pc_mse = 0.0f;
            float last_err_x[D_OBS]{};
            const float inv_rtw = 1.0f / std::sqrt(float(TW));
            if (in.has_input) {
                for (int it = 0; it < 3; ++it) {
                    pc_mse = 0.0f;
                    float d_err[TW]{};
                    for (int d = 0; d < D_OBS; ++d) {
                        const float* wx_row = &W_x[wx_off + d * TW];
                        float x_hat = 0.0f;
                        for (int u = 0; u < TW; ++u) x_hat += wx_row[u] * h_cur[u];
                        float ex = in.x_obs[d] - x_hat * inv_rtw;
                        last_err_x[d] = ex;
                        pc_mse += ex * ex;
                        for (int u = 0; u < TW; ++u) d_err[u] += wx_row[u] * ex;
                    }
                    pc_mse /= float(D_OBS);
                    for (int u = 0; u < TW; ++u) {
                        h_cur[u] = fast_tanh(0.82f * h_cur[u] + 0.35f * inv_rtw * d_err[u]
                                             + 0.25f * drive[u] + 0.15f * pkt_real[u_off + u]);
                    }
                }
            } else {
                for (int u = 0; u < TW; ++u) {
                    h_cur[u] = fast_tanh(0.80f * h_cur[u] + 0.20f * pkt_real[u_off + u]);
                }
            }
            tile_pc_mses[k] = pc_mse;
            for (int u = 0; u < TW; ++u) tile_r_laws[k][L2_PRED_CODE][u] = h_cur[u];

            // LAW 3: L3_CONSOL_SLOW
            const float alpha_slow = in.has_input ? 0.06f : std::clamp(0.20f * std::sqrt(mod_gain), 0.05f, 0.50f);
            float h_slow_new[TW];
            for (int u = 0; u < TW; ++u) {
                float hs = (1.0f - alpha_slow) * h_slow[u_off + u]
                         + alpha_slow * (0.5f * u_fast_new[u] + 0.5f * h_cur[u]);
                h_slow_new[u] = hs;
                tile_r_laws[k][L3_CONSOL_SLOW][u] = hs;
            }

            float z_norm_acc = 0.0f;
            for (int u = 0; u < TW; ++u) {
                u_fast[u_off + u] = u_fast_new[u];
                z_re[u_off + u] = z_re_new[u];
                z_im[u_off + u] = z_im_new[u];
                h_pc[u_off + u] = h_cur[u];
                h_slow[u_off + u] = h_slow_new[u];
                z_norm_acc += z_re_new[u] * z_re_new[u] + z_im_new[u] * z_im_new[u];
            }
            scalars[t * 8 + 6] = std::sqrt(z_norm_acc / float(TW));
            scalars[t * 8 + 3] = 0.90f * scalars[t * 8 + 3] + 0.10f * pc_mse;

            // Update learned local law gate g_tile (guarded by allow_morphology!)
            if (allow_morphology) {
                float z_norm = std::sqrt(z_norm_acc / float(TW));
                float err_loc = scalars[t * 8 + 2];
                float mod_l[N_LAWS]{};
                if (!in.has_input) {
                    mod_l[L3_CONSOL_SLOW] = 1.60f * std::clamp(mod_gain, 0.2f, 3.0f);
                    mod_l[L1_PHASE_BIND] = 0.30f * std::min(1.0f, z_norm);
                } else if (!has_c) {
                    mod_l[L1_PHASE_BIND] = 1.45f * std::min(1.0f, z_norm * 1.6f + 0.15f);
                    mod_l[L2_PRED_CODE] = 0.90f * std::min(1.0f, pc_mse * 6.0f + 0.30f);
                } else {
                    mod_l[L0_FAST_SENS] = 0.80f * std::min(1.0f, tile_flux[k] * 2.0f + 0.30f)
                                        + 1.65f * std::min(1.0f, err_loc * 2.0f);
                    mod_l[L2_PRED_CODE] = 0.65f * std::min(1.0f, pc_mse * 5.0f + 0.15f);
                    mod_l[L3_CONSOL_SLOW] = 0.25f * std::max(0.0f, 1.0f - err_loc * 3.0f);
                }
                const float* gl = &g_logits[t * N_LAWS];
                float comb[N_LAWS];
                float max_c = -1e9f;
                for (int l = 0; l < N_LAWS; ++l) {
                    comb[l] = (gl[l] + mod_l[l]) / cfg.tau_g;
                    if (comb[l] > max_c) max_c = comb[l];
                }
                float csum = 0.0f;
                float g_target[N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) {
                    g_target[l] = std::exp(comb[l] - max_c);
                    csum += g_target[l];
                }
                for (int l = 0; l < N_LAWS; ++l) g_target[l] /= csum;

                float* gt_mut = &g_tile[t * N_LAWS];
                int prev_dom = 0, new_dom = 0;
                for (int l = 1; l < N_LAWS; ++l) {
                    if (gt_mut[l] > gt_mut[prev_dom]) prev_dom = l;
                }
                float gsum = 0.0f;
                float dl1 = 0.0f;
                for (int l = 0; l < N_LAWS; ++l) {
                    float diff = g_target[l] - gt_mut[l];
                    if (std::abs(diff) > cfg.beta_hyst) {
                        float step_g = 0.45f * (diff - std::copysign(cfg.beta_hyst, diff));
                        float nv = std::max(0.0f, gt_mut[l] + step_g);
                        dl1 += std::abs(nv - gt_mut[l]);
                        gt_mut[l] = nv;
                    }
                    gsum += gt_mut[l];
                }
                for (int l = 0; l < N_LAWS; ++l) {
                    gt_mut[l] /= std::max(1e-8f, gsum);
                    if (gt_mut[l] > gt_mut[new_dom]) new_dom = l;
                }
                if (allow_plasticity) {
                    if (new_dom != prev_dom) law_switch_events++;
                    law_delta_l1_accum += dl1;
                    law_updates_count++;
                }
            }

            float gt[N_LAWS]{};
            float wx_mult = 1.0f;
            resolve_tile_law_weights(t, &g_tile[t * N_LAWS], gt, wx_mult);

            for (int u = 0; u < TW; ++u) {
                float rv = gt[0] * tile_r_laws[k][0][u]
                         + gt[1] * tile_r_laws[k][1][u]
                         + gt[2] * tile_r_laws[k][2][u]
                         + gt[3] * tile_r_laws[k][3][u];
                tile_r[k][u] = rv;
                double av = std::abs(static_cast<double>(rv));
                act_abs_sum += av;
                act_max = std::max(act_max, av);
            }

            for (int o = 0; o < D_OUT; ++o) {
                const float* wy_row = &W_y[wy_off + o * TW];
                float acc = 0.0f, acc_h2 = 0.0f;
                for (int u = 0; u < TW; ++u) {
                    acc += wy_row[u] * tile_r[k][u];
                    float r_h2 = gt[L1_PHASE_BIND] * tile_r_L1[k][u] + (1.0f - gt[L1_PHASE_BIND]) * tile_r[k][u];
                    acc_h2 += wy_row[u] * r_h2;
                }
                tile_y_preds[k][o] = acc;
                y_pred_acc[o] += active_weights[k] * acc;
                y_h2_acc[o] += active_weights[k] * acc_h2;
            }

            if (allow_plasticity && in.has_input) {
                const float lr_in = 0.015f * wx_mult;
                for (int d = 0; d < D_OBS; ++d) {
                    float* wx_row = &W_x[wx_off + d * TW];
                    float ex = last_err_x[d];
                    for (int u = 0; u < TW; ++u) {
                        float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                        wx_row[u] = 0.9995f * wx_row[u] + lr_in * prot * ex * h_cur[u] * inv_rtw;
                    }
                }
                if (has_c) {
                    const float lr_c = 0.010f * wx_mult;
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

        last_mean_act = act_abs_sum / static_cast<double>(std::max(1, K * TW));
        last_max_abs_act = act_max;

        // 4. Construct calibrated AgentPrediction
        AgentPrediction pred{};
        pred.y_pred_1 = y_pred_acc;
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_horizon2 = y_h2_acc;
        normalize_inplace<D_OUT>(pred.y_horizon2);

        std::array<float, D_OUT> cand_alt{};
        float best_alt_score = -1.0f;
        for (int k = 0; k < K; ++k) {
            std::array<float, D_OUT> yk = tile_y_preds[k];
            normalize_inplace<D_OUT>(yk);
            float div = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, yk);
            float sc = active_weights[k] * (0.2f + div);
            if (sc > best_alt_score) {
                best_alt_score = sc;
                cand_alt = yk;
            }
        }
        {
            int t0 = active_tiles[0];
            std::array<float, D_OUT> ay{};
            for (int o = 0; o < D_OUT; ++o) ay[o] = alt_y[t0 * D_OUT + o];
            if (norm2<D_OUT>(ay) > 0.1f && scalars[t0 * 8 + 5] > 0.15f) {
                normalize_inplace<D_OUT>(ay);
                float div = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, ay);
                if (!has_c || div > 0.45f) cand_alt = ay;
            }
        }
        pred.y_pred_2 = cand_alt;
        normalize_inplace<D_OUT>(pred.y_pred_2);

        float mode_sep = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2);
        float mean_pc_mse = 0.0f;
        for (int k = 0; k < K; ++k) mean_pc_mse += active_weights[k] * tile_pc_mses[k];
        float t0_visit = scalars[active_tiles[0] * 8 + 1];
        float t0_err_ema = scalars[active_tiles[0] * 8 + 2];

        if (!in.has_input) {
            pred.p_mode1 = 0.5f;
            pred.uncertainty = 0.05f;
            pred.priority = 0.02f;
        } else if (!has_c) {
            float w_ratio = active_weights[0] / std::max(1e-5f, active_weights[0] + (K > 1 ? active_weights[1] : 0.0f));
            pred.p_mode1 = std::clamp(0.45f + 0.15f * (w_ratio - 0.5f), 0.35f, 0.65f);
            pred.uncertainty = std::clamp(0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse, 0.1f, 1.5f);
            pred.priority = std::clamp(0.25f + 0.35f * mode_sep + 0.40f * mean_pc_mse, 0.05f, 2.0f);
        } else {
            float novelty = std::clamp(mean_pc_mse * 8.0f, 0.0f, 1.0f);
            float rare_factor = std::exp(-18.0f * t0_visit);
            pred.p_mode1 = std::clamp(0.96f - 0.45f * novelty - 0.35f * rare_factor - 0.20f * t0_err_ema, 0.05f, 0.99f);
            pred.uncertainty = std::clamp(0.05f + 0.80f * novelty + 0.65f * t0_err_ema, 0.01f, 2.0f);
            pred.priority = std::clamp((0.10f + 1.20f * novelty + 1.50f * t0_err_ema + 1.20f * rare_factor * scalars[active_tiles[0] * 8 + 4]) * mod_gain, 0.02f, 5.0f);
        }

        // External online accuracy metric (observer-neutral: computed on every active tick regardless of telemetry flags)
        if (in.has_input && ws.truth.kind != TrialKind::NOISE_DISTRACTOR) {
            double step_cos = static_cast<double>(bimodal_best_cos(pred, ws.truth));
            if (metric_ema_samples == 0) primary_metric_ema = step_cos;
            else primary_metric_ema = 0.96 * primary_metric_ema + 0.04 * step_cos;
            metric_ema_samples++;
            last_primary_metric = primary_metric_ema;
        }

        // 5. Learning, Prototypes, Link Morphology, and Quiet Consolidation
        if (allow_plasticity) {
            for (int k = 0; k < K; ++k) {
                const int t = active_tiles[k];
                const float wk = active_weights[k];
                scalars[t * 8 + 0] = std::clamp(0.92f * scalars[t * 8 + 0] + 0.12f * wk, 0.0f, 1.0f);
                scalars[t * 8 + 1] = 0.995f * scalars[t * 8 + 1] + 0.005f * (k == 0 ? 1.0f : 0.0f);

                if (allow_morphology && in.has_input && k == 0) {
                    const float p_lr = in.has_consequence ? (0.04f * std::min(2.5f, in.consequence_mag * mod_gain)) : 0.02f;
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
                float mag = std::clamp(in.consequence_mag * mod_gain, 0.25f, 4.5f);
                float global_cos = cosine_sim<D_OUT>(pred.y_pred_1, in.y_obs);
                float global_err = 1.0f - global_cos;

                if (!has_c && global_cos < 0.60f) {
                    int t0 = active_tiles[0];
                    for (int o = 0; o < D_OUT; ++o) {
                        alt_y[t0 * D_OUT + o] = 0.70f * alt_y[t0 * D_OUT + o] + 0.30f * in.y_obs[o];
                    }
                    scalars[t0 * 8 + 5] = std::min(1.0f, scalars[t0 * 8 + 5] + 0.25f);
                }

                {
                    int t0 = active_tiles[0];
                    if (mag >= 0.8f && (mag > scalars[t0 * 8 + 4] || scalars[t0 * 8 + 7] < 0.5f || global_err > 0.35f)) {
                        for (int d = 0; d < D_OBS; ++d) replay_x[t0 * D_OBS + d] = in.x_obs[d];
                        for (int d = 0; d < D_CTX; ++d) replay_c[t0 * D_CTX + d] = in.c_obs[d];
                        for (int o = 0; o < D_OUT; ++o) replay_y[t0 * D_OUT + o] = in.y_obs[o];
                        scalars[t0 * 8 + 4] = mag;
                        scalars[t0 * 8 + 7] = 1.0f;
                    }
                }

                const float lr_base = (mag < 0.75f) ? 0.04f : (0.12f * std::sqrt(mag));
                const float err_unlock_thresh = std::clamp(0.35f - 0.08f * mod_bias, 0.05f, 0.85f);
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    const int wy_off = t * D_OUT * TW;
                    const int u_off = t * TW;
                    const float wk = active_weights[k];
                    const float tile_lr = lr_base * wk * (k == 0 && mag > 1.5f ? 1.8f : 1.0f);

                    scalars[t * 8 + 2] = 0.85f * scalars[t * 8 + 2] + 0.15f * global_err;
                    if (scalars[t * 8 + 2] > err_unlock_thresh) {
                        for (int u = 0; u < TW; ++u) meta_tag[u_off + u] *= 0.82f;
                    }

                    float r_norm2 = 1e-4f;
                    for (int u = 0; u < TW; ++u) r_norm2 += tile_r[k][u] * tile_r[k][u];
                    float inv_rn = 1.0f / (1.0f + 0.25f * r_norm2);

                    for (int o = 0; o < D_OUT; ++o) {
                        float* wy_row = &W_y[wy_off + o * TW];
                        float target_err = in.y_obs[o] - 0.65f * tile_y_preds[k][o] - 0.35f * pred.y_pred_1[o];
                        for (int u = 0; u < TW; ++u) {
                            float prot = (mag > 1.5f && k > 0) ? (1.0f - 0.75f * meta_tag[u_off + u]) : (1.0f - 0.35f * meta_tag[u_off + u]);
                            wy_row[u] = 0.9988f * wy_row[u] + tile_lr * prot * target_err * tile_r[k][u] * inv_rn;
                        }
                    }

                    float elig_norm2 = 0.0f;
                    for (int u = 0; u < TW; ++u) elig_norm2 += elig_prev[u_off + u] * elig_prev[u_off + u];
                    if (elig_norm2 > 1e-3f && mag < 2.0f) {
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
            } else if (!in.has_input) {
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    const int u_off = t * TW;
                    const int wy_off = t * D_OUT * TW;
                    float gt_eff[N_LAWS]{};
                    float wx_m = 1.0f;
                    resolve_tile_law_weights(t, &g_tile[t * N_LAWS], gt_eff, wx_m);
                    const float g_l3 = gt_eff[L3_CONSOL_SLOW];
                    if (scalars[t * 8 + 7] > 0.5f && g_l3 > 0.08f) {
                        float rx_drive[TW]{};
                        float rc_norm = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) rc_norm += replay_c[t * D_CTX + d] * replay_c[t * D_CTX + d];
                        bool has_rc = rc_norm > 1e-4f;
                        for (int d = 0; d < D_OBS; ++d) {
                            float xv = replay_x[t * D_OBS + d];
                            const float* wx_row = &W_x[t * D_OBS * TW + d * TW];
                            for (int u = 0; u < TW; ++u) rx_drive[u] += wx_row[u] * xv;
                        }
                        float sc_buf[TW]{};
                        if (has_rc) {
                            for (int d = 0; d < D_CTX; ++d) {
                                float cv = replay_c[t * D_CTX + d];
                                const float* wc_row = &W_c[t * D_CTX * TW + d * TW];
                                for (int u = 0; u < TW; ++u) sc_buf[u] += wc_row[u] * cv;
                            }
                        }
                        float r_rep[TW]{};
                        float rn2 = 1e-4f;
                        for (int u = 0; u < TW; ++u) {
                            float tc = has_rc ? fast_tanh(sc_buf[u]) : 0.0f;
                            r_rep[u] = fast_tanh(rx_drive[u] * (0.60f + 0.85f * tc) + 0.35f * tc);
                            rn2 += r_rep[u] * r_rep[u];
                        }
                        float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                        float q_lr = 0.03f * g_l3 * active_weights[k] * std::clamp(mod_gain, 0.1f, 4.0f);
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + o * TW];
                            float yhat = 0.0f;
                            for (int u = 0; u < TW; ++u) yhat += wy_row[u] * r_rep[u];
                            float err = replay_y[t * D_OUT + o] - yhat;
                            for (int u = 0; u < TW; ++u) {
                                wy_row[u] = 0.9996f * wy_row[u] + q_lr * err * r_rep[u] * inv_rn;
                            }
                        }
                        for (int u = 0; u < TW; ++u) {
                            meta_tag[u_off + u] = std::min(0.85f, meta_tag[u_off + u] + 0.008f * g_l3 * std::abs(r_rep[u]));
                        }
                    }
                }
            }

            for (int k = 0; k < K; ++k) {
                const int t = active_tiles[k];
                const int u_off = t * TW;
                for (int u = 0; u < TW; ++u) {
                    elig_prev[u_off + u] = 0.55f * elig_prev[u_off + u] + 0.45f * tile_r[k][u];
                }
            }

            // Update specialization logits (guarded by allow_morphology for gate structure)
            if (allow_morphology) {
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    const int wy_off = t * D_OUT * TW;
                    float adv[N_LAWS]{};

                    if (in.has_consequence) {
                        float err_l[N_LAWS]{};
                        float mean_err = 0.0f;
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
                        adv[L3_CONSOL_SLOW] += 0.15f * std::clamp(mod_gain, 0.2f, 3.0f);
                    } else if (!has_c) {
                        adv[L1_PHASE_BIND] += 0.20f * std::min(1.0f, scalars[t * 8 + 6]);
                    }

                    float mean_adv = 0.25f * (adv[0] + adv[1] + adv[2] + adv[3]);
                    float* ha = &hyst_accum[t * N_LAWS];
                    float* gl = &g_logits[t * N_LAWS];
                    for (int l = 0; l < N_LAWS; ++l) {
                        ha[l] = 0.85f * ha[l] + 0.15f * (adv[l] - mean_adv);
                        if (std::abs(ha[l]) > cfg.beta_hyst) {
                            float eff = ha[l] - std::copysign(cfg.beta_hyst, ha[l]);
                            gl[l] = std::clamp(0.992f * gl[l] + 0.35f * eff, -1.2f, 1.2f);
                        } else {
                            gl[l] *= 0.994f;
                        }
                    }
                }
            }
        }

        // Dynamic sparse inter-tile link adaptation (guarded by allow_morphology!)
        if (allow_morphology && K >= 2) {
            int t0 = active_tiles[0];
            int t1 = active_tiles[1];
            if (t0 != t1) {
                int found_slot = -1;
                int free_slot = -1;
                for (int l = 0; l < ML; ++l) {
                    int dst = links[t0 * ML + l];
                    if (dst == t1) { found_slot = l; break; }
                    if (dst < 0 && free_slot < 0) free_slot = l;
                }
                if (found_slot >= 0) {
                    link_w[t0 * ML + found_slot] = std::min(0.60f, link_w[t0 * ML + found_slot] + 0.02f);
                } else if (free_slot >= 0 && in.has_input) {
                    links[t0 * ML + free_slot] = t1;
                    link_w[t0 * ML + free_slot] = 0.22f;
                    num_splits++;
                }
            }
            if ((ticks_total % 50) == 0) {
                for (int t = 0; t < NT; ++t) {
                    for (int l = 2; l < ML; ++l) {
                        int idx = t * ML + l;
                        if (links[idx] >= 0) {
                            link_w[idx] *= 0.94f;
                            if (link_w[idx] < 0.06f) {
                                links[idx] = -1;
                                link_w[idx] = 0.0f;
                                num_prunes++;
                            }
                        }
                    }
                }
            }
        }

        // 6. Clear previous dirty packets ONLY & emit outgoing packets
        for (int dt : dirty_pkt_tiles) {
            std::memset(&pkt_real[dt * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_re[dt * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_im[dt * TW], 0, TW * sizeof(float));
            pkt_energy[dt] = 0.0f;
        }
        dirty_pkt_tiles.clear();

        for (int k = 0; k < K; ++k) {
            const int src = active_tiles[k];
            const int s_off = src * TW;
            const float wk = active_weights[k];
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
                tick_bytes += 3ULL * TW * sizeof(float);
                tick_ops += 3ULL * TW;
            }
        }

        active_bytes_accum += tick_bytes;
        active_ops_accum += tick_ops;
        last_step_ops = static_cast<double>(tick_ops);
        recompute_weight_norm_and_finite();
    }

    Sc19MorphologyMeta morpho_meta() const {
        Sc19MorphologyMeta m;
        m.node_count = static_cast<uint32_t>(cfg.n_tiles * TW);
        m.edge_count = static_cast<uint32_t>(count_active_edges());
        m.mean_local_dim = static_cast<double>(TW);
        m.effective_rank = static_cast<double>(compute_effective_rank());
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

        w.write_pod(cfg.n_tiles);
        w.write_pod(cfg.k_active);
        w.write_pod(cfg.beta_hyst);
        w.write_pod(cfg.tau_g);
        w.write_pod(cfg.tau_route);
        w.write_pod(rng.s);

        w.write_vec(u_fast);
        w.write_vec(z_re);
        w.write_vec(z_im);
        w.write_vec(h_pc);
        w.write_vec(h_slow);
        w.write_vec(meta_tag);
        w.write_vec(elig_prev);
        w.write_vec(W_x);
        w.write_vec(W_c);
        w.write_vec(W_y);
        w.write_vec(alt_y);
        w.write_vec(replay_x);
        w.write_vec(replay_c);
        w.write_vec(replay_y);
        w.write_vec(scalars);
        w.write_vec(pkt_real);
        w.write_vec(pkt_z_re);
        w.write_vec(pkt_z_im);
        w.write_vec(pkt_energy);
        w.write_vec(dirty_pkt_tiles);
        w.write_pod(lsh_planes);
        w.write_pod(omega_u);
        w.write_pod(cold_cursor);

        w.write_pod(ticks_total);
        w.write_pod(active_bytes_accum);
        w.write_pod(active_ops_accum);
        w.write_pod(law_switch_events);
        w.write_pod(law_delta_l1_accum);
        w.write_pod(law_updates_count);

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
        w.write_vec(proto_x);
        w.write_vec(proto_c);
        w.write_vec(g_tile);
        w.write_vec(g_logits);
        w.write_vec(hyst_accum);

        // Variable-length active sparse inter-tile links
        uint32_t ne = static_cast<uint32_t>(count_active_edges());
        w.write_pod(ne);
        for (int32_t t = 0; t < cfg.n_tiles; ++t) {
            for (int32_t l = 0; l < ML; ++l) {
                int32_t dst = links[t * ML + l];
                if (dst >= 0 && dst < cfg.n_tiles) {
                    w.write_pod(t);
                    w.write_pod(l);
                    w.write_pod(dst);
                    w.write_pod(link_w[t * ML + l]);
                }
            }
        }

        w.write_vec(lsh_buckets);
        w.write_vec(lsh_counts);
        w.write_vec(active_tiles);
        w.write_vec(active_weights);
        w.write_vec(cand_mark);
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

        r.read_pod(cfg.n_tiles);
        r.read_pod(cfg.k_active);
        if (cfg.n_tiles <= 0 || cfg.n_tiles > 1024 || cfg.k_active <= 0 || cfg.k_active > 32) {
            throw std::runtime_error("Corrupt HTLF tile config");
        }
        r.read_pod(cfg.beta_hyst);
        r.read_pod(cfg.tau_g);
        r.read_pod(cfg.tau_route);
        r.read_pod(rng.s);

        const int NT = cfg.n_tiles;
        auto chk = [&](const std::vector<float>& v, size_t expected, const char* name) {
            if (v.size() != expected) throw std::runtime_error(std::string("HTLF vector size mismatch: ") + name);
        };

        r.read_vec(u_fast);   chk(u_fast, size_t(NT * TW), "u_fast");
        r.read_vec(z_re);     chk(z_re, size_t(NT * TW), "z_re");
        r.read_vec(z_im);     chk(z_im, size_t(NT * TW), "z_im");
        r.read_vec(h_pc);     chk(h_pc, size_t(NT * TW), "h_pc");
        r.read_vec(h_slow);   chk(h_slow, size_t(NT * TW), "h_slow");
        r.read_vec(meta_tag); chk(meta_tag, size_t(NT * TW), "meta_tag");
        r.read_vec(elig_prev);chk(elig_prev, size_t(NT * TW), "elig_prev");
        r.read_vec(W_x);      chk(W_x, size_t(NT * D_OBS * TW), "W_x");
        r.read_vec(W_c);      chk(W_c, size_t(NT * D_CTX * TW), "W_c");
        r.read_vec(W_y);      chk(W_y, size_t(NT * D_OUT * TW), "W_y");
        r.read_vec(alt_y);    chk(alt_y, size_t(NT * D_OUT), "alt_y");
        r.read_vec(replay_x); chk(replay_x, size_t(NT * D_OBS), "replay_x");
        r.read_vec(replay_c); chk(replay_c, size_t(NT * D_CTX), "replay_c");
        r.read_vec(replay_y); chk(replay_y, size_t(NT * D_OUT), "replay_y");
        r.read_vec(scalars);  chk(scalars, size_t(NT * 8), "scalars");
        r.read_vec(pkt_real); chk(pkt_real, size_t(NT * TW), "pkt_real");
        r.read_vec(pkt_z_re); chk(pkt_z_re, size_t(NT * TW), "pkt_z_re");
        r.read_vec(pkt_z_im); chk(pkt_z_im, size_t(NT * TW), "pkt_z_im");
        r.read_vec(pkt_energy); chk(pkt_energy, size_t(NT), "pkt_energy");
        r.read_vec(dirty_pkt_tiles);
        for (int32_t dt : dirty_pkt_tiles) {
            if (dt < 0 || dt >= NT) throw std::runtime_error("Invalid dirty_pkt_tile");
        }
        r.read_pod(lsh_planes);
        r.read_pod(omega_u);
        r.read_pod(cold_cursor);
        if (cold_cursor < 0 || cold_cursor >= NT) throw std::runtime_error("Invalid cold_cursor");

        r.read_pod(ticks_total);
        r.read_pod(active_bytes_accum);
        r.read_pod(active_ops_accum);
        r.read_pod(law_switch_events);
        r.read_pod(law_delta_l1_accum);
        r.read_pod(law_updates_count);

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
        if (r.remaining() != 0) throw std::runtime_error("Trailing bytes in HTLF core payload");

        ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
        mr.read_vec(proto_x);    chk(proto_x, size_t(NT * D_OBS), "proto_x");
        mr.read_vec(proto_c);    chk(proto_c, size_t(NT * D_CTX), "proto_c");
        mr.read_vec(g_tile);     chk(g_tile, size_t(NT * N_LAWS), "g_tile");
        mr.read_vec(g_logits);   chk(g_logits, size_t(NT * N_LAWS), "g_logits");
        mr.read_vec(hyst_accum); chk(hyst_accum, size_t(NT * N_LAWS), "hyst_accum");

        links.assign(NT * ML, -1);
        link_w.assign(NT * ML, 0.0f);
        uint32_t ne = 0;
        mr.read_pod(ne);
        if (ne > static_cast<uint32_t>(NT * ML)) throw std::runtime_error("Invalid HTLF edge count");
        for (uint32_t c = 0; c < ne; ++c) {
            int32_t t = -1, l = -1, dst = -1;
            float wv = 0.0f;
            mr.read_pod(t);
            mr.read_pod(l);
            mr.read_pod(dst);
            mr.read_pod(wv);
            if (t < 0 || t >= NT || l < 0 || l >= ML || dst < 0 || dst >= NT) {
                throw std::runtime_error("Invalid HTLF link record");
            }
            links[t * ML + l] = dst;
            link_w[t * ML + l] = wv;
        }

        mr.read_vec(lsh_buckets);
        if (lsh_buckets.size() != size_t(LT * LB * BC)) throw std::runtime_error("HTLF lsh_buckets mismatch");
        mr.read_vec(lsh_counts);
        if (lsh_counts.size() != size_t(LT * LB)) throw std::runtime_error("HTLF lsh_counts mismatch");
        mr.read_vec(active_tiles);
        mr.read_vec(active_weights);
        if (active_tiles.size() != active_weights.size() || active_tiles.empty()) {
            throw std::runtime_error("HTLF active_tiles mismatch");
        }
        for (int32_t at : active_tiles) {
            if (at < 0 || at >= NT) throw std::runtime_error("Invalid active tile id");
        }
        mr.read_vec(cand_mark);
        if (cand_mark.size() != size_t(NT)) throw std::runtime_error("HTLF cand_mark mismatch");
        mr.read_pod(num_splits);
        mr.read_pod(num_merges);
        mr.read_pod(num_prunes);
        if (mr.remaining() != 0) throw std::runtime_error("Trailing bytes in HTLF morpho payload");
    }

    std::string rng_sha256() const {
        ByteWriter w;
        w.write_pod(driver.world.rng.s);
        w.write_pod(driver.sched_rng.s);
        w.write_pod(rng.s);
        return Sha256::hash_hex(w.buf.data(), w.buf.size());
    }

    std::string envelope_sha256() const {
        auto env = wrap_sc19_envelope(SC19_SUBSTRATE_HTLF, serialize_core(), serialize_morpho(), morpho_meta());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

int run_runtime(const VivariumOptsV2& opt) {
    if (opt.variant != "default") {
        HtlfLawSpec ls{};
        if (!lookup_htlf_law(opt.variant, ls)) {
            throw std::runtime_error("unknown HTLF --variant: " + opt.variant);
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

    HTLFRuntime st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto unwrapped = load_and_verify_checkpoint_fail_closed_v2(opt.resume_ckpt, SC19_SUBSTRATE_HTLF, bin_sha);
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
            HtlfLawSpec ls{};
            if (!lookup_htlf_law(next.active_law, ls)) {
                err = "unsupported HTLF law: " + next.active_law +
                      " (supported: default|learned_gate|static_hetero|L0|L1|L2|L3|L0_FAST_SENS|L1_PHASE_BIND|L2_PRED_CODE|L3_CONSOL_SLOW|oja_bcm|predictive_hebb)";
                return false;
            }
        } else if (type == "blend_law") {
            HtlfLawSpec ls1{}, ls2{};
            if (!lookup_htlf_law(next.active_law, ls1)) {
                err = "unsupported HTLF base_law: " + next.active_law;
                return false;
            }
            if (!lookup_htlf_law(next.blend_law_target, ls2)) {
                err = "unsupported HTLF target_law: " + next.blend_law_target;
                return false;
            }
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto res = publish_atomic_checkpoint_v2(
            ind_dir, meta, ckpt_seq++, SC19_SUBSTRATE_HTLF, SUBSTRATE_NAME,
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
        std::array<double, N_LAWS> mean_g{};
        for (int t = 0; t < st.cfg.n_tiles; ++t) {
            float gt[N_LAWS]{};
            float wm = 1.0f;
            st.resolve_tile_law_weights(t, &st.g_tile[t * N_LAWS], gt, wm);
            for (int l = 0; l < N_LAWS; ++l) mean_g[l] += gt[l];
        }
        for (int l = 0; l < N_LAWS; ++l) mean_g[l] /= static_cast<double>(st.cfg.n_tiles);
        std::ostringstream os;
        os << std::fixed << std::setprecision(4)
           << "substrate=" << SUBSTRATE_NAME
           << ",tick=" << st.tick
           << ",regime=" << st.driver.current_regime
           << ",tiles=" << st.cfg.n_tiles
           << ",tile_w=" << HTLFConfig::TILE_W
           << ",nodes=" << mm.node_count
           << ",edges=" << mm.edge_count
           << ",eff_rank=" << mm.effective_rank
           << ",law_switches=" << st.law_switch_events
           << ",g=[" << mean_g[0] << "," << mean_g[1] << "," << mean_g[2] << "," << mean_g[3] << "]"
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
              << "\"law_switch_events\":" << st.law_switch_events << ","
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
            HtlfLawSpec ls{};
            if (!lookup_htlf_law(opt.variant, ls)) {
                throw std::runtime_error("unknown HTLF --variant: " + opt.variant);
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
            return run_test_recovery_v2(argv[0], opt, SUBSTRATE_NAME, SC19_SUBSTRATE_MGPG);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
