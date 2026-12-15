// ============================================================================
// SO-19 Vivarium v2 Native Runtime: CONTINUUM (ContinuumCore Unified Medium)
// ============================================================================
// Wraps ContinuumEngine (all 4 ContinuumCore modules unified) in Vivarium v2
// over the multi-regime cyclic MorphoWorld stream, with:
//   - 100% full-state SC19V2 binary checkpointing (atomic tmp->fsync->rename)
//   - RAM-first bounded typed telemetry + lossless gzip flush (0 dropped)
//   - Live atomic continuum_snapshot.json on ckpt / inspect_summary / stop
//   - All typed SC19 Vivarium v2 controls (set_law, blend_law, set_modulation,
//     set_tempo_vs_tau, freeze_plasticity, freeze_morphology, attach_organ,
//     detach_organ, inspect_summary, checkpoint, stop)
//
// Compile (M5 Pro):
//   clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra \
//     -Wno-unused-parameter -lz -Isrc src/so19_vivarium_continuum.cpp \
//     -o build/so19_vivarium_continuum
// ============================================================================

#include "so19_morpho_world.hpp"
#include "so19_vivarium_common.hpp"
#include "continuum/continuum_engine.hpp"
#include "continuum/continuum_serialize.hpp"

#include <algorithm>
#include <array>
#include <cctype>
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
using namespace so19::continuum;
using namespace so19viv;

static constexpr const char* SUBSTRATE_NAME = "SO19_CONTINUUM_V2";

// ============================================================================
// Multi-Regime Cyclic MorphoWorld Driver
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
            throw std::runtime_error("Invalid MorphoWorldDriver traj_buf cursors");
        }
        for (int i = 0; i < 3; ++i) deserialize_step(r, traj_buf[i]);
        r.read_pod(current_regime);
    }
};

// ============================================================================
// Law Mixture Presets for Typed Vivarium v2 Control
// ============================================================================
inline bool lookup_continuum_law(const std::string& law,
                                 std::array<float, NUM_LAWS>& out_mix,
                                 bool& out_fixed) {
    if (law == "default" || law == "heterogeneous") {
        out_mix = {0.20f, 0.20f, 0.20f, 0.20f, 0.20f};
        out_fixed = false;
        return true;
    }
    out_fixed = true;
    if (law == "fast_sens") {
        out_mix = {0.80f, 0.05f, 0.10f, 0.03f, 0.02f};
        return true;
    }
    if (law == "phase_bind") {
        out_mix = {0.10f, 0.75f, 0.05f, 0.05f, 0.05f};
        return true;
    }
    if (law == "pred_code") {
        out_mix = {0.05f, 0.10f, 0.75f, 0.05f, 0.05f};
        return true;
    }
    if (law == "consol_slow" || law == "slow_consol") {
        out_mix = {0.05f, 0.05f, 0.10f, 0.75f, 0.05f};
        return true;
    }
    if (law == "retro_credit") {
        out_mix = {0.05f, 0.10f, 0.10f, 0.05f, 0.70f};
        return true;
    }
    if (law == "oja_bcm") {
        out_mix = {0.25f, 0.25f, 0.35f, 0.10f, 0.05f};
        return true;
    }
    if (law == "predictive_hebb") {
        out_mix = {0.10f, 0.20f, 0.45f, 0.15f, 0.10f};
        return true;
    }
    if (law == "hybrid") {
        out_mix = {0.20f, 0.20f, 0.25f, 0.20f, 0.15f};
        return true;
    }
    return false;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline OrganRole parse_organ_role(const std::string& role_s, const std::string& name_s) {
    std::string r = to_lower_ascii(role_s);
    if (r == "sensory") return OrganRole::SENSORY;
    if (r == "associative") return OrganRole::ASSOCIATIVE;
    if (r == "expressive") return OrganRole::EXPRESSIVE;
    std::string n = to_lower_ascii(name_s);
    if (n.find("sens") != std::string::npos || n.find("dino") != std::string::npos ||
        n.find("vision") != std::string::npos) {
        return OrganRole::SENSORY;
    }
    if (n.find("expr") != std::string::npos || n.find("voice") != std::string::npos) {
        return OrganRole::EXPRESSIVE;
    }
    return OrganRole::ASSOCIATIVE;
}

// ============================================================================
// ContinuumRuntime: Unified Medium + Vivarium v2 Infrastructure
// ============================================================================
struct ContinuumRuntime {
    uint64_t seed = 230901;
    int64_t exper_events = 0;
    int64_t quiet_ticks = 0;

    MorphoWorldDriver driver;
    ContinuumEngine engine;

    Sc19ControlState ctrl;
    std::set<std::string> processed_cmd_ids;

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
        exper_events = 0;
        quiet_ticks = 0;
        driver.init(seed);
        engine.init(seed);

        ctrl = Sc19ControlState{};
        if (variant != "default") {
            std::array<float, NUM_LAWS> mix{};
            bool fixed = false;
            if (lookup_continuum_law(variant, mix, fixed)) {
                ctrl.active_law = variant;
                for (int r = 0; r < MAX_REGIONS; ++r) {
                    engine.st.regions[r].law_mix = mix;
                    engine.st.regions[r].investigator_fixed = fixed;
                }
                engine.st.law_version++;
            }
        }
        processed_cmd_ids.clear();

        last_mean_act = 0.0;
        last_max_abs_act = 0.0;
        last_primary_metric = 0.0;
        primary_metric_ema = 0.0;
        metric_ema_samples = 0;
        last_step_ops = 0.0;
        refresh_observables();
    }

    void refresh_observables() {
        const ContinuumState& st = engine.st;
        last_weight_norm = static_cast<double>(st.metrics.weight_norm);
        finite_ok = st.metrics.finite_ok &&
                    std::isfinite(last_mean_act) &&
                    std::isfinite(last_max_abs_act) &&
                    std::isfinite(last_weight_norm) &&
                    std::isfinite(last_primary_metric);
        for (int d = 0; d < D_MOD; ++d) {
            if (!std::isfinite(st.global_mod[d])) finite_ok = false;
        }
    }

    void step() {
        WorldStep ws = driver.next_step();

        if (!ws.input.has_input) {
            quiet_ticks++;
            engine.step(ws.input);
            last_mean_act *= 0.85;
            last_max_abs_act *= 0.90;
            last_step_ops = static_cast<double>(engine.st.metrics.active_nodes) * 16.0;
            refresh_observables();
            return;
        }

        exper_events++;
        // engine.step runs leak-free predict(obs_only) internally BEFORE seeing y_obs
        AgentPrediction pred = engine.step(ws.input);

        // Activity metrics from active node prototypes (strictly read-only observer)
        double act_sum = 0.0;
        double max_act = 0.0;
        int act_cnt = 0;
        for (int i = 0; i < MAX_NODES; ++i) {
            const Node& nd = engine.st.nodes[i];
            if (nd.status != NodeStatus::ACTIVE && nd.status != NodeStatus::PROTECTED_EXCEPTION) continue;
            float s = dot<D_OBS>(nd.w_x, ws.input.x_obs) * static_cast<float>(ctrl.modulation_gain) +
                      static_cast<float>(ctrl.modulation_bias);
            double a = std::abs(std::tanh(static_cast<double>(s)));
            act_sum += a;
            max_act = std::max(max_act, a);
            act_cnt++;
        }
        last_mean_act = (act_cnt > 0) ? (act_sum / static_cast<double>(act_cnt)) : 0.0;
        last_max_abs_act = max_act;
        last_step_ops = static_cast<double>(engine.st.cfg.k_active_segments * 32 +
                                            engine.st.cfg.k_spatial_neighbors * MAX_NODE_REFS * 8);

        // External evaluator metric (strictly isolated from engine state!)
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

        refresh_observables();
    }

    int64_t tick() const { return static_cast<int64_t>(engine.st.tick); }

    uint64_t total_organ_quiet_ticks() const {
        uint64_t q = 0;
        for (int p = 0; p < MAX_ORGANS; ++p) {
            if (engine.st.organs[p].attached) q += engine.st.organs[p].quiet_ticks;
        }
        return q;
    }

    uint32_t valid_exceptions_count() const {
        uint32_t c = 0;
        for (int i = 0; i < MAX_EXCEPTIONS; ++i) {
            if (engine.st.exceptions[i].valid) c++;
        }
        return c;
    }

    Sc19MorphologyMeta morpho_meta() const {
        const ContinuumMetrics& cm = engine.st.metrics;
        Sc19MorphologyMeta m;
        m.node_count = cm.active_nodes + cm.tentative_nodes;
        m.edge_count = cm.active_edges;
        m.mean_local_dim = static_cast<double>(cm.mean_local_dim);
        m.effective_rank = static_cast<double>(cm.effective_rank);
        m.num_splits = static_cast<uint64_t>(cm.splits);
        m.num_merges = static_cast<uint64_t>(cm.merges);
        m.num_prunes = static_cast<uint64_t>(cm.prunes);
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
        w.write_pod(exper_events);
        w.write_pod(quiet_ticks);
        driver.serialize(w);
        serialize_continuum_core(engine.st, w);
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
        serialize_continuum_morpho(engine.st, w);
        return w.buf;
    }

    void deserialize(const Sc19Unwrapped& u) {
        ByteReader r(u.core_payload.data(), u.core_payload.size());
        r.read_pod(seed);
        r.read_pod(exper_events);
        r.read_pod(quiet_ticks);
        driver.deserialize(r);
        deserialize_continuum_core(r, engine.st);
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
        if (r.remaining() != 0) {
            throw std::runtime_error("Trailing bytes in CONTINUUM core payload");
        }

        ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
        deserialize_continuum_morpho(mr, engine.st);
        if (mr.remaining() != 0) {
            throw std::runtime_error("Trailing bytes in CONTINUUM morpho payload");
        }
    }

    std::string rng_sha256() const {
        ByteWriter w;
        w.write_pod(driver.world.rng.s);
        w.write_pod(driver.sched_rng.s);
        w.write_pod(engine.st.rng.s);
        return Sha256::hash_hex(w.buf.data(), w.buf.size());
    }

    std::string envelope_sha256() const {
        auto env = wrap_sc19_envelope(
            SC19_SUBSTRATE_CONTINUUM, serialize_core(), serialize_morpho(), morpho_meta());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

// ============================================================================
// Vivarium v2 Runtime Loop
// ============================================================================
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

    ContinuumRuntime st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto unwrapped = load_and_verify_checkpoint_fail_closed_v2(
                opt.resume_ckpt, SC19_SUBSTRATE_CONTINUUM, bin_sha);
            st.deserialize(unwrapped);
            std::filesystem::path rp(opt.resume_ckpt);
            std::string fn = rp.filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                last_ckpt_id = fn.substr(0, fn.size() - 4);
            }
        } catch (const std::exception& e) {
            write_status_json(
                ind_dir, meta, "faulted", 0, false, "", std::string("resume_failed: ") + e.what());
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
    int64_t start_tick = st.tick();
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason;

    const std::vector<std::string> extra_caps = {"attach_organ", "detach_organ"};
    write_status_json(ind_dir, meta, "running", st.tick(), st.finite_ok, last_ckpt_id, "");
    if (!opt.no_telemetry) {
        write_capability_manifest_json(
            ind_dir, meta, SUBSTRATE_NAME, st.ctrl, st.morpho_meta(), extra_caps);
    }

    auto write_snapshot = [&]() {
        st.engine.write_snapshot_json((ind_dir / "continuum_snapshot.json").string());
    };

    auto apply_ctrl = [&](const std::string& type,
                          const JsonVal& payload,
                          const Sc19ControlState& next,
                          std::string& err) -> bool {
        if (type == "set_law") {
            std::array<float, NUM_LAWS> mix{};
            bool fixed = false;
            if (!lookup_continuum_law(next.active_law, mix, fixed)) {
                err = "unsupported CONTINUUM law: " + next.active_law +
                      " (supported: default|heterogeneous|fast_sens|phase_bind|pred_code|"
                      "consol_slow|slow_consol|retro_credit|oja_bcm|predictive_hebb|hybrid)";
                return false;
            }
            if (!fixed) {
                static constexpr std::array<std::array<float, NUM_LAWS>, MAX_REGIONS> kDefaultMix{{
                    {0.45f, 0.15f, 0.25f, 0.10f, 0.05f},
                    {0.15f, 0.45f, 0.15f, 0.10f, 0.15f},
                    {0.10f, 0.15f, 0.45f, 0.20f, 0.10f},
                    {0.05f, 0.10f, 0.15f, 0.45f, 0.25f}
                }};
                for (int r = 0; r < MAX_REGIONS; ++r) {
                    st.engine.st.regions[r].investigator_fixed = false;
                    st.engine.st.regions[r].law_mix = kDefaultMix[r];
                    for (int l = 0; l < NUM_LAWS; ++l) {
                        st.engine.st.regions[r].law_logits[l] = std::log(std::max(1e-4f, kDefaultMix[r][l]));
                    }
                }
            } else {
                for (int r = 0; r < MAX_REGIONS; ++r) {
                    st.engine.st.regions[r].investigator_fixed = true;
                    st.engine.st.regions[r].law_mix = mix;
                }
            }
            st.engine.st.law_version++;
            return true;
        }
        if (type == "blend_law") {
            std::array<float, NUM_LAWS> mix_a{}, mix_b{};
            bool fa = false, fb = false;
            if (!lookup_continuum_law(next.active_law, mix_a, fa)) {
                err = "unsupported CONTINUUM base_law: " + next.active_law;
                return false;
            }
            if (!lookup_continuum_law(next.blend_law_target, mix_b, fb)) {
                err = "unsupported CONTINUUM target_law: " + next.blend_law_target;
                return false;
            }
            float alpha = static_cast<float>(std::clamp(next.law_blend_alpha, 0.0, 1.0));
            std::array<float, NUM_LAWS> blended{};
            for (int l = 0; l < NUM_LAWS; ++l) {
                blended[l] = (1.0f - alpha) * mix_a[l] + alpha * mix_b[l];
            }
            for (int r = 0; r < MAX_REGIONS; ++r) {
                st.engine.st.regions[r].investigator_fixed = true;
                st.engine.st.regions[r].law_mix = blended;
            }
            st.engine.st.law_version++;
            return true;
        }
        if (type == "set_modulation") {
            st.engine.st.cfg.global_mod_override = static_cast<float>(next.modulation_gain);
            if (std::abs(next.modulation_bias) > 1e-9) {
                for (int d = 0; d < D_MOD; ++d) {
                    st.engine.st.global_mod[d] = std::clamp(
                        st.engine.st.global_mod[d] + static_cast<float>(next.modulation_bias),
                        0.0f, 3.0f);
                }
            }
            return true;
        }
        if (type == "set_tempo_vs_tau") {
            static constexpr std::array<float, MAX_REGIONS> kBaseOmega{1.60f, 1.25f, 0.90f, 0.45f};
            static constexpr std::array<float, MAX_REGIONS> kBaseTau{0.25f, 0.85f, 0.55f, 2.40f};
            double tv = std::clamp(next.tempo_vs_tau, 0.01, 1000.0);
            float scale = static_cast<float>(std::sqrt(tv));
            for (int r = 0; r < MAX_REGIONS; ++r) {
                st.engine.st.regions[r].omega = kBaseOmega[r] * scale;
                st.engine.st.regions[r].tau_sens = std::max(0.05f, kBaseTau[r] / scale);
            }
            return true;
        }
        if (type == "freeze_plasticity") {
            if (payload.has("region_id")) {
                int rid = static_cast<int>(payload.get_num("region_id", -1.0));
                if (rid < 0 || rid >= MAX_REGIONS) {
                    err = "region_id out of range [0, 3]";
                    return false;
                }
                st.engine.st.regions[rid].plasticity_frozen = next.plasticity_frozen;
            } else {
                st.engine.st.cfg.global_plasticity_frozen = next.plasticity_frozen;
            }
            return true;
        }
        if (type == "freeze_morphology") {
            if (payload.has("region_id")) {
                int rid = static_cast<int>(payload.get_num("region_id", -1.0));
                if (rid < 0 || rid >= MAX_REGIONS) {
                    err = "region_id out of range [0, 3]";
                    return false;
                }
                st.engine.st.regions[rid].morphology_frozen = next.morphology_frozen;
            } else {
                st.engine.st.cfg.global_morphology_frozen = next.morphology_frozen;
            }
            return true;
        }
        if (type == "attach_organ") {
            std::string name = payload.get_str("name");
            if (name.empty()) name = payload.get_str("organ");
            uint32_t port_id = static_cast<uint32_t>(MAX_ORGANS);
            if (payload.has("port_id")) {
                double pid = payload.get_num("port_id", -1.0);
                if (pid < 0.0 || pid >= static_cast<double>(MAX_ORGANS)) {
                    err = "attach_organ port_id out of range";
                    return false;
                }
                port_id = static_cast<uint32_t>(pid);
            } else {
                for (uint32_t p = 0; p < static_cast<uint32_t>(MAX_ORGANS); ++p) {
                    if (st.engine.st.organs[p].attached && !name.empty() &&
                        std::string(st.engine.st.organs[p].name) == name) {
                        port_id = p;
                        break;
                    }
                }
                if (port_id >= static_cast<uint32_t>(MAX_ORGANS)) {
                    for (uint32_t p = 0; p < static_cast<uint32_t>(MAX_ORGANS); ++p) {
                        if (!st.engine.st.organs[p].attached) {
                            port_id = p;
                            break;
                        }
                    }
                }
            }
            if (port_id >= static_cast<uint32_t>(MAX_ORGANS)) {
                err = "no free OrganPort slots available (MAX_ORGANS=6)";
                return false;
            }
            if (name.empty()) name = "organ_port_" + std::to_string(port_id);
            OrganRole role = parse_organ_role(payload.get_str("role"), name);
            uint32_t ver = static_cast<uint32_t>(std::max(1.0, payload.get_num("version", 1.0)));
            if (!attach_organ(st.engine.st, port_id, role, name, ver)) {
                err = "attach_organ failed";
                return false;
            }
            return true;
        }
        if (type == "detach_organ") {
            uint32_t port_id = static_cast<uint32_t>(MAX_ORGANS);
            if (payload.has("port_id")) {
                double pid = payload.get_num("port_id", -1.0);
                if (pid < 0.0 || pid >= static_cast<double>(MAX_ORGANS)) {
                    err = "detach_organ port_id out of range";
                    return false;
                }
                port_id = static_cast<uint32_t>(pid);
            } else {
                std::string name = payload.get_str("name");
                if (name.empty()) name = payload.get_str("organ");
                if (!name.empty()) {
                    for (uint32_t p = 0; p < static_cast<uint32_t>(MAX_ORGANS); ++p) {
                        if (st.engine.st.organs[p].attached &&
                            std::string(st.engine.st.organs[p].name) == name) {
                            port_id = p;
                            break;
                        }
                    }
                    if (port_id >= static_cast<uint32_t>(MAX_ORGANS)) {
                        err = "organ not attached: " + name;
                        return false;
                    }
                } else {
                    std::string role_s = to_lower_ascii(payload.get_str("role"));
                    if (role_s.empty()) {
                        err = "detach_organ requires payload.port_id, payload.role, or payload.name/organ";
                        return false;
                    }
                    OrganRole target_role = OrganRole::NONE;
                    if (role_s == "sensory") target_role = OrganRole::SENSORY;
                    else if (role_s == "associative") target_role = OrganRole::ASSOCIATIVE;
                    else if (role_s == "expressive") target_role = OrganRole::EXPRESSIVE;
                    else {
                        err = "detach_organ invalid payload.role: " + role_s;
                        return false;
                    }
                    for (uint32_t p = 0; p < static_cast<uint32_t>(MAX_ORGANS); ++p) {
                        if (st.engine.st.organs[p].attached &&
                            st.engine.st.organs[p].role == target_role) {
                            port_id = p;
                            break;
                        }
                    }
                    if (port_id >= static_cast<uint32_t>(MAX_ORGANS)) {
                        err = "no attached organ with role: " + role_s;
                        return false;
                    }
                }
            }
            if (!detach_organ(st.engine.st, port_id)) {
                err = "detach_organ failed";
                return false;
            }
            return true;
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto res = publish_atomic_checkpoint_v2(
            ind_dir, meta, ckpt_seq++, SC19_SUBSTRATE_CONTINUUM, SUBSTRATE_NAME,
            st.seed, st.tick(), st.exper_events, elapsed, elapsed, st.rng_sha256(),
            milestone, reason, st.serialize_core(), st.serialize_morpho(), st.morpho_meta()
        );
        last_ckpt_id = res.ckpt_id;
        return res;
    };

    auto trigger_ckpt_cmd = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
        write_snapshot();
        return do_publish_ckpt(milestone, reason);
    };

    auto inspect_fn = [&]() -> std::string {
        write_snapshot();
        const ContinuumMetrics& m = st.engine.st.metrics;
        std::ostringstream os;
        os << std::fixed << std::setprecision(4)
           << "substrate=" << SUBSTRATE_NAME
           << ",tick=" << st.tick()
           << ",regime=" << st.driver.current_regime
           << ",acts=" << m.total_activations
           << ",trajs=" << m.total_trajectories
           << ",int=" << m.interrupted_trajectories
           << ",react=" << m.reactivated_trajectories
           << ",conv=" << m.converged_trajectories
           << ",retro=" << m.retrospective_revisions
           << ",branches=" << m.alternative_branches
           << ",recomb=" << m.quiet_recombinations
           << ",nodes=" << m.active_nodes
           << ",edges=" << m.active_edges
           << ",splits=" << m.splits
           << ",merges=" << m.merges
           << ",dim_exp=" << m.dim_expansions
           << ",local_dim=" << m.mean_local_dim
           << ",eff_rank=" << m.effective_rank
           << ",seg_msgs=" << m.seg_messages_sent << "/" << m.seg_messages_delivered
           << ",org_consult=" << m.organ_consultations
           << ",org_emit=" << m.organ_emissions
           << ",law=" << st.ctrl.active_law
           << ",primary=" << st.last_primary_metric
           << ",dropped=" << tel_ring.dropped_records();
        return os.str();
    };

    poll_commands_dir_v2(ind_dir, st.tick(), opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    while (!stop_requested) {
        if (g_sigterm_received) {
            stop_requested = true;
            stop_wants_ckpt = true;
            stop_reason = "sigterm";
            break;
        }
        if (opt.max_ticks > 0 && st.tick() >= opt.max_ticks) {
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
            write_status_json(ind_dir, meta, "faulted", st.tick(), false, last_ckpt_id, "non_finite_state");
            return 2;
        }

        if (!opt.no_telemetry && (st.tick() % opt.telemetry_interval == 0)) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            auto mm = st.morpho_meta();
            double mod_sum = 0.0, mod_mx = 0.0;
            for (int d = 0; d < D_MOD; ++d) {
                double v = static_cast<double>(st.engine.st.global_mod[d]);
                mod_sum += v;
                if (v > mod_mx) mod_mx = v;
            }

            TelemetryRecord rec;
            rec.wall_utc = format_utc_iso8601();
            rec.active_compute_sec = el;
            rec.wall_elapsed_sec = el;
            rec.tick = st.tick();
            rec.experiential_events = st.exper_events;
            rec.quiet_frac = (st.tick() > 0) ? static_cast<double>(st.quiet_ticks) / static_cast<double>(st.tick()) : 0.0;
            rec.mean_act = st.last_mean_act;
            rec.max_abs_act = st.last_max_abs_act;
            rec.finite_ok = st.finite_ok;
            rec.weight_norm = st.last_weight_norm;
            rec.mod_mean = mod_sum / static_cast<double>(D_MOD);
            rec.mod_max = mod_mx;
            rec.pending_cmds = count_pending_commands(ind_dir);
            rec.last_ckpt_id = last_ckpt_id;
            rec.num_nodes = static_cast<int32_t>(mm.node_count);
            rec.num_edges = static_cast<int32_t>(mm.edge_count);
            rec.mean_local_dim = mm.mean_local_dim;
            rec.effective_rank = mm.effective_rank;
            rec.num_splits = static_cast<int64_t>(mm.num_splits);
            rec.num_merges = static_cast<int64_t>(mm.num_merges);
            rec.num_prunes = static_cast<int64_t>(mm.num_prunes);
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
            poll_commands_dir_v2(ind_dir, st.tick(), opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                                 stop_requested, stop_wants_ckpt, stop_reason,
                                 apply_ctrl, trigger_ckpt_cmd, inspect_fn);
            if (!opt.no_telemetry && st.ctrl.last_control_cmd_id != prev_cmd) {
                write_capability_manifest_json(
                    ind_dir, meta, SUBSTRATE_NAME, st.ctrl, st.morpho_meta(), extra_caps);
            }
            auto now_tp = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_tp - t_last_hb).count() >= 1.0) {
                write_status_json(ind_dir, meta, "running", st.tick(), st.finite_ok, last_ckpt_id, "");
                t_last_hb = now_tp;
            }
        }

        if (!opt.no_ckpt) {
            bool need_ckpt = false;
            if (opt.ckpt_interval_ticks > 0 && (st.tick() % opt.ckpt_interval_ticks == 0)) need_ckpt = true;
            if (!need_ckpt && opt.ckpt_interval_sec > 0.0 && (ticks_executed % 256 == 0)) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_last_ckpt).count() >= opt.ckpt_interval_sec) {
                    need_ckpt = true;
                }
            }
            if (need_ckpt) {
                if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
                write_snapshot();
                do_publish_ckpt(false, "periodic");
                t_last_ckpt = std::chrono::steady_clock::now();
            }
        }
    }

    if (stop_reason.empty()) stop_reason = "completed";

    poll_commands_dir_v2(ind_dir, st.tick(), opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    CkptPublishResult final_ckpt;
    if (!opt.no_ckpt && stop_wants_ckpt) {
        if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
        write_snapshot();
        final_ckpt = do_publish_ckpt(false, stop_reason);
    } else if (!opt.no_telemetry) {
        write_snapshot();
    }
    if (!opt.no_telemetry) {
        tel_ring.flush_gzip_chunk(ind_dir);
        write_capability_manifest_json(
            ind_dir, meta, SUBSTRATE_NAME, st.ctrl, st.morpho_meta(), extra_caps);
    }
    write_status_json(ind_dir, meta, "stopped", st.tick(), st.finite_ok, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : st.envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    auto mm = st.morpho_meta();
    const ContinuumMetrics& cm = st.engine.st.metrics;

    std::cout << std::fixed << std::setprecision(6)
              << "{"
              << "\"substrate\":\"" << SUBSTRATE_NAME << "\","
              << "\"seed\":" << st.seed << ","
              << "\"start_tick\":" << start_tick << ","
              << "\"end_tick\":" << st.tick() << ","
              << "\"ticks_executed\":" << ticks_executed << ","
              << "\"wall_sec\":" << wall_sec << ","
              << "\"finite_ok\":" << (st.finite_ok ? "true" : "false") << ","
              << "\"nodes\":" << mm.node_count << ","
              << "\"active_nodes\":" << cm.active_nodes << ","
              << "\"tentative_nodes\":" << cm.tentative_nodes << ","
              << "\"dormant_nodes\":" << cm.dormant_nodes << ","
              << "\"tombstone_nodes\":" << cm.tombstone_nodes << ","
              << "\"remaps\":" << st.engine.st.remaps.size() << ","
              << "\"edges\":" << mm.edge_count << ","
              << "\"mean_local_dim\":" << mm.mean_local_dim << ","
              << "\"effective_rank\":" << mm.effective_rank << ","
              << "\"splits\":" << mm.num_splits << ","
              << "\"merges\":" << mm.num_merges << ","
              << "\"prunes\":" << mm.num_prunes << ","
              << "\"dim_expansions\":" << cm.dim_expansions << ","
              << "\"total_activations\":" << cm.total_activations << ","
              << "\"total_trajectories\":" << cm.total_trajectories << ","
              << "\"active_trajectories\":" << cm.active_trajectories << ","
              << "\"interrupted_trajectories\":" << cm.interrupted_trajectories << ","
              << "\"reactivated_trajectories\":" << cm.reactivated_trajectories << ","
              << "\"converged_trajectories\":" << cm.converged_trajectories << ","
              << "\"retrospective_revisions\":" << cm.retrospective_revisions << ","
              << "\"alternative_branches\":" << cm.alternative_branches << ","
              << "\"quiet_recombinations\":" << cm.quiet_recombinations << ","
              << "\"seg_messages_sent\":" << cm.seg_messages_sent << ","
              << "\"seg_messages_delivered\":" << cm.seg_messages_delivered << ","
              << "\"organ_consultations\":" << cm.organ_consultations << ","
              << "\"organ_emissions\":" << cm.organ_emissions << ","
              << "\"organ_quiet_ticks\":" << st.total_organ_quiet_ticks() << ","
              << "\"exceptions\":" << st.valid_exceptions_count() << ","
              << "\"slow_manifold_steps\":" << st.engine.st.slow_manifold.step_count << ","
              << "\"slow_manifold_maturity\":" << st.engine.st.slow_manifold.maturity << ","
              << "\"pred_cos_ema\":" << cm.pred_cos_ema << ","
              << "\"h2_cos_ema\":" << cm.h2_cos_ema << ","
              << "\"retro_gain_ema\":" << cm.retro_gain_ema << ","
              << "\"diversity_entropy\":" << cm.diversity_entropy << ","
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
                qopt.max_ticks = 6000;
            }
            if (qopt.individual_dir.empty()) {
                qopt.individual_dir = create_isolated_scratch_dir("").string();
            }
            return run_runtime(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_v2(argv[0], opt, SUBSTRATE_NAME);
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_v2(argv[0], opt, SUBSTRATE_NAME, SC19_SUBSTRATE_HYBRID);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
