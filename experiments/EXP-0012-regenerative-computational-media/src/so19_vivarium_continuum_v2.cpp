// ============================================================================
// SO-19 Vivarium v2 Native Runtime: CONTINUUM_V2 (ContinuumCore v2 Medium)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Features:
//   - SC19_SUBSTRATE_CONTINUUM_V2 = 106
//   - Clean compute backend dispatch: --backend cpu|cuda|metal
//   - SC19V3 versioned full-state binary checkpointing (atomic tmp->fsync->
//     rename + dir fsync, FIPS SHA-256, fail-closed .manifest.json verification,
//     schema/capacity migration across ResourceBudget & segment count)
//   - RAM-first bounded typed telemetry (RamTelemetryRing) + lossless gzip flush
//   - Live atomic continuum_v2_snapshot.json exposing runnable frontier queues,
//     weak speculative forks, geometric predictions, remaps, regional
//     cadence/omega/tau, backend placement table & residency counters
//   - All 16 granular Vivarium v2 controls:
//       set_law, blend_law, set_modulation, set_tempo_vs_tau,
//       set_region_cadence, set_history_influence, set_branch_budget,
//       set_temporal_decay, set_freeze_mask, freeze_plasticity,
//       freeze_morphology, attach_organ, detach_organ, inspect_summary,
//       checkpoint, stop
//   - Scratch-isolated verify-parity & test-recovery modes (including SC19V3
//     budget/segment migration verification)
// ============================================================================

#include "so19_morpho_world.hpp"
#include "so19_vivarium_common.hpp"
#include "continuum/continuum_arena.hpp"
#include "continuum/continuum_math_common.hpp"
#include "continuum/continuum_v2_engine.hpp"
#include "continuum/continuum_v2_serialize.hpp"
#include "continuum/backends/backend_cpu.hpp"
#include "continuum/backends/backend_cuda.hpp"
#include "continuum/backends/backend_metal.hpp"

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
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace so19;
using namespace so19::continuum::v2;
using namespace so19viv;

static constexpr const char* SUBSTRATE_NAME_V2 = "SO19_CONTINUUM_V2";

// ============================================================================
// Extended CLI Options (--backend cpu|cuda|metal + migration overrides)
// ============================================================================
struct ContinuumV2Opts {
    VivariumOptsV2 base{};
    std::string backend = "cpu";
    std::string import_v2_ckpt;
    uint32_t migrate_max_node_pages = 0;
    uint32_t migrate_max_act_pages = 0;
    uint32_t migrate_segments = 0;
};

inline ContinuumV2Opts parse_continuum_v2_args(int argc, char** argv) {
    ContinuumV2Opts out;
    std::vector<char*> base_argv;
    base_argv.reserve(static_cast<size_t>(argc));
    base_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return std::string(argv[++i]);
        };
        if (a == "--backend") {
            out.backend = need(a);
        } else if (a == "--import-v2-ckpt") {
            out.import_v2_ckpt = need(a);
        } else if (a == "--migrate-node-pages") {
            out.migrate_max_node_pages = static_cast<uint32_t>(std::stoul(need(a)));
        } else if (a == "--migrate-act-pages") {
            out.migrate_max_act_pages = static_cast<uint32_t>(std::stoul(need(a)));
        } else if (a == "--migrate-segments") {
            out.migrate_segments = static_cast<uint32_t>(std::stoul(need(a)));
        } else {
            base_argv.push_back(argv[i]);
        }
    }

    if (out.backend != "cpu" && out.backend != "cuda" && out.backend != "metal") {
        throw std::runtime_error("Invalid --backend '" + out.backend + "'; expected cpu|cuda|metal");
    }
    out.base = parse_vivarium_args_v2(static_cast<int>(base_argv.size()), base_argv.data());
    return out;
}

inline BackendKind parse_backend_kind(const std::string& b) {
    if (b == "cuda") return BackendKind::CUDA_GPU;
    if (b == "metal") return BackendKind::METAL_GPU;
    return BackendKind::CPU_REF;
}

inline const char* backend_cli_name(BackendKind k) {
    switch (k) {
        case BackendKind::CUDA_GPU:  return "cuda";
        case BackendKind::METAL_GPU: return "metal";
        default:                     return "cpu";
    }
}

inline std::unique_ptr<IContinuumBackend> create_backend_instance(const std::string& backend_name) {
    if (backend_name == "cpu") {
        return std::make_unique<CpuContinuumBackend>();
    }
    if (backend_name == "cuda") {
#ifdef SC_ENABLE_CUDA
        return std::make_unique<CudaContinuumBackend>(0);
#else
        throw std::runtime_error(
            "Backend 'cuda' requested (--backend cuda), but binary was compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
#endif
    }
    if (backend_name == "metal") {
#ifdef SC_ENABLE_METAL
        auto b = std::make_unique<MetalContinuumBackend>();
        if (!b->is_available()) {
            throw std::runtime_error("Metal device unavailable for --backend metal (zero silent CPU fallback)");
        }
        return b;
#else
        throw std::runtime_error(
            "Backend 'metal' requested (--backend metal), but binary was compiled without SC_ENABLE_METAL (zero silent CPU fallback)");
#endif
    }
    throw std::runtime_error("Invalid --backend '" + backend_name + "'; expected cpu|cuda|metal");
}

// ============================================================================
// Multi-Regime Cyclic MorphoWorld Driver (Deterministic Serializable Stream)
// ============================================================================
struct MorphoWorldDriverV2 {
    static constexpr int64_t CYCLE_LEN = 1000;

    MorphoWorld world;
    so19::Rng sched_rng;
    int64_t cycle_idx = 0;
    int64_t cycle_tick = 0;
    std::array<WorldStep, 3> traj_buf{};
    int32_t traj_buf_len = 0;
    int32_t traj_buf_pos = 0;
    int32_t current_regime = 0;

    void init(uint64_t seed) {
        world = MorphoWorld(seed);
        sched_rng = so19::Rng(seed + 10000ULL);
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
                ws = world.step_conditional(sched_rng.randint(0, 4), sched_rng.randint(0, 2),
                                            TrialKind::FAMILIAR_REDUNDANT, false);
            } else if (u < 0.30) {
                ws = world.step_ambiguous(sched_rng.randint(0, 8), true);
            } else {
                ws = world.step_conditional(sched_rng.randint(0, 8), sched_rng.randint(0, 4),
                                            TrialKind::CONDITIONAL_SEEN, false);
            }
        } else if (cycle_tick < 300) {
            current_regime = 1;
            ws = world.step_quiet();
        } else if (cycle_tick < 500) {
            current_regime = 2;
            double u = sched_rng.uniform01();
            if (u < 0.15) {
                traj_buf = world.generate_trajectory_episode(sched_rng.randint(0, 2), false, false);
                traj_buf_len = 3;
                traj_buf_pos = 1;
                ws = traj_buf[0];
            } else if (u < 0.70) {
                ws = world.step_conditional(sched_rng.randint(0, 6), sched_rng.randint(4, 6),
                                            TrialKind::COMP_TRAIN, false);
            } else {
                ws = world.step_conditional(sched_rng.randint(0, 8), sched_rng.randint(0, 4),
                                            TrialKind::CONDITIONAL_SEEN, false);
            }
        } else if (cycle_tick < 580) {
            current_regime = 1;
            ws = world.step_quiet();
        } else if (cycle_tick < 760) {
            if (cycle_tick == 580) world.reversal_active = !world.reversal_active;
            current_regime = 3;
            double u = sched_rng.uniform01();
            if (u < 0.50) {
                ws = world.step_conditional(sched_rng.randint(0, 8), world.reversed_ctx,
                                            TrialKind::REVERSAL_ACTIVE, false);
            } else {
                static constexpr int cs[3] = {0, 2, 3};
                ws = world.step_conditional(sched_rng.randint(0, 8), cs[sched_rng.randint(0, 3)],
                                            TrialKind::REVERSAL_UNFLIPPED, false);
            }
        } else if (cycle_tick < 840) {
            current_regime = 4;
            double u = sched_rng.uniform01();
            if (u < 0.25) {
                ws = world.step_rare_exception(false);
            } else if (u < 0.65) {
                bool contradict = sched_rng.uniform01() < 0.20;
                traj_buf = world.generate_trajectory_episode(sched_rng.randint(0, 2), contradict, false);
                traj_buf_len = 3;
                traj_buf_pos = 1;
                ws = traj_buf[0];
            } else {
                ws = world.step_conditional(sched_rng.randint(0, 8), sched_rng.randint(0, 4),
                                            TrialKind::CONDITIONAL_SEEN, false);
            }
        } else if (cycle_tick < 920) {
            current_regime = 5;
            if (sched_rng.uniform01() < 0.85) {
                ws = world.step_noise_distractor();
            } else {
                ws = world.step_conditional(sched_rng.randint(0, 4), sched_rng.randint(0, 2),
                                            TrialKind::FAMILIAR_REDUNDANT, false);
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
            throw std::runtime_error("Invalid MorphoWorldDriverV2 traj_buf cursors");
        }
        for (int i = 0; i < 3; ++i) deserialize_step(r, traj_buf[i]);
        r.read_pod(current_regime);
    }
};

// ============================================================================
// Law Mixture Presets & FreezeMask Parsing Helpers
// ============================================================================
inline bool lookup_continuum_v2_law(const std::string& law,
                                    std::array<float, NUM_LAWS_V2>& out_mix,
                                    bool& out_fixed) {
    if (law == "default" || law == "heterogeneous") {
        out_mix = {0.18f, 0.16f, 0.20f, 0.14f, 0.14f, 0.18f};
        out_fixed = false;
        return true;
    }
    out_fixed = true;
    if (law == "fast_sens")   { out_mix = {0.74f, 0.05f, 0.08f, 0.03f, 0.03f, 0.07f}; return true; }
    if (law == "phase_bind")  { out_mix = {0.08f, 0.70f, 0.06f, 0.04f, 0.05f, 0.07f}; return true; }
    if (law == "pred_code")   { out_mix = {0.05f, 0.08f, 0.70f, 0.05f, 0.05f, 0.07f}; return true; }
    if (law == "consol_slow" || law == "slow_consol") {
        out_mix = {0.05f, 0.05f, 0.08f, 0.70f, 0.05f, 0.07f}; return true;
    }
    if (law == "retro_credit")    { out_mix = {0.05f, 0.08f, 0.08f, 0.05f, 0.67f, 0.07f}; return true; }
    if (law == "geom_flow")       { out_mix = {0.06f, 0.06f, 0.10f, 0.05f, 0.05f, 0.68f}; return true; }
    if (law == "oja_bcm")         { out_mix = {0.22f, 0.22f, 0.30f, 0.08f, 0.05f, 0.13f}; return true; }
    if (law == "predictive_hebb") { out_mix = {0.10f, 0.16f, 0.40f, 0.12f, 0.08f, 0.14f}; return true; }
    if (law == "hybrid")          { out_mix = {0.17f, 0.17f, 0.21f, 0.15f, 0.13f, 0.17f}; return true; }
    return false;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline OrganRoleV2 parse_organ_role_v2(const std::string& role_s, const std::string& name_s) {
    std::string r = to_lower_ascii(role_s);
    if (r == "sensory") return OrganRoleV2::SENSORY;
    if (r == "associative") return OrganRoleV2::ASSOCIATIVE;
    if (r == "expressive") return OrganRoleV2::EXPRESSIVE;
    std::string n = to_lower_ascii(name_s);
    if (n.find("sens") != std::string::npos || n.find("dino") != std::string::npos ||
        n.find("vision") != std::string::npos) {
        return OrganRoleV2::SENSORY;
    }
    if (n.find("expr") != std::string::npos || n.find("voice") != std::string::npos) {
        return OrganRoleV2::EXPRESSIVE;
    }
    return OrganRoleV2::ASSOCIATIVE;
}

inline uint32_t freeze_flag_bit_from_name(const std::string& raw) {
    std::string k = to_lower_ascii(raw);
    if (k == "weights") return FREEZE_WEIGHTS;
    if (k == "geometry") return FREEZE_GEOMETRY;
    if (k == "retro_credit" || k == "retro") return FREEZE_RETRO_CREDIT;
    if (k == "edges") return FREEZE_EDGES;
    if (k == "dim_expansion" || k == "dim") return FREEZE_DIM_EXPANSION;
    if (k == "consolidation" || k == "consol") return FREEZE_CONSOLIDATION;
    if (k == "morpho_topo" || k == "morphology") return FREEZE_MORPHO_TOPO;
    if (k == "organ_trust" || k == "organs") return FREEZE_ORGAN_TRUST;
    if (k == "law_selection" || k == "laws") return FREEZE_LAW_SELECTION;
    return 0u;
}

// ============================================================================
// Granular Control State & Capability Manifest (v2 + 5 new granular controls)
// ============================================================================
struct ControlStateV3 {
    Sc19ControlState base{};
    uint32_t global_freeze_mask = FREEZE_NONE;
    double   branch_budget_scale = 1.0;
    double   history_influence_scale = 1.0;
    double   temporal_decay_scale = 1.0;
    std::string backend = "cpu";
};

inline void write_capability_manifest_v3_json(
    const std::filesystem::path& ind_dir,
    const IndividualMetaInfo& info,
    const ControlStateV3& ctrl,
    const Sc19MorphologyMeta& morpho
) {
    std::ostringstream os;
    os << std::setprecision(9);
    os << "{\n"
       << "  \"schema_version\": \"2.0\",\n"
       << "  \"individual_id\": \"" << json_escape(info.individual_id) << "\",\n"
       << "  \"substrate_name\": \"" << json_escape(SUBSTRATE_NAME_V2) << "\",\n"
       << "  \"substrate_version\": \"" << json_escape(info.substrate_version) << "\",\n"
       << "  \"backend\": \"" << json_escape(ctrl.backend) << "\",\n"
       << "  \"updated_utc\": \"" << format_utc_iso8601() << "\",\n"
       << "  \"capabilities\": [\n"
       << "    \"set_law\",\n"
       << "    \"blend_law\",\n"
       << "    \"set_modulation\",\n"
       << "    \"set_tempo_vs_tau\",\n"
       << "    \"set_region_cadence\",\n"
       << "    \"set_history_influence\",\n"
       << "    \"set_branch_budget\",\n"
       << "    \"set_temporal_decay\",\n"
       << "    \"set_freeze_mask\",\n"
       << "    \"freeze_plasticity\",\n"
       << "    \"freeze_morphology\",\n"
       << "    \"attach_organ\",\n"
       << "    \"detach_organ\",\n"
       << "    \"inspect_summary\",\n"
       << "    \"checkpoint\",\n"
       << "    \"stop\"\n"
       << "  ],\n"
       << "  \"control_state\": {\n"
       << "    \"active_law\": \"" << json_escape(ctrl.base.active_law) << "\",\n"
       << "    \"blend_law_target\": \"" << json_escape(ctrl.base.blend_law_target) << "\",\n"
       << "    \"law_blend_alpha\": " << ctrl.base.law_blend_alpha << ",\n"
       << "    \"modulation_gain\": " << ctrl.base.modulation_gain << ",\n"
       << "    \"modulation_bias\": " << ctrl.base.modulation_bias << ",\n"
       << "    \"tempo_vs_tau\": " << ctrl.base.tempo_vs_tau << ",\n"
       << "    \"plasticity_frozen\": " << (ctrl.base.plasticity_frozen ? "true" : "false") << ",\n"
       << "    \"morphology_frozen\": " << (ctrl.base.morphology_frozen ? "true" : "false") << ",\n"
       << "    \"global_freeze_mask\": " << ctrl.global_freeze_mask << ",\n"
       << "    \"branch_budget_scale\": " << ctrl.branch_budget_scale << ",\n"
       << "    \"history_influence_scale\": " << ctrl.history_influence_scale << ",\n"
       << "    \"temporal_decay_scale\": " << ctrl.temporal_decay_scale << ",\n"
       << "    \"last_control_tick\": " << ctrl.base.last_control_tick << ",\n"
       << "    \"last_control_cmd_id\": \"" << json_escape(ctrl.base.last_control_cmd_id) << "\"\n"
       << "  },\n"
       << "  \"morphology\": {\n"
       << "    \"node_count\": " << morpho.node_count << ",\n"
       << "    \"edge_count\": " << morpho.edge_count << ",\n"
       << "    \"mean_local_dim\": " << morpho.mean_local_dim << ",\n"
       << "    \"effective_rank\": " << morpho.effective_rank << ",\n"
       << "    \"num_splits\": " << morpho.num_splits << ",\n"
       << "    \"num_merges\": " << morpho.num_merges << ",\n"
       << "    \"num_prunes\": " << morpho.num_prunes << "\n"
       << "  }\n"
       << "}\n";
    atomic_write_string(ind_dir / "capability_manifest.json", os.str());
}

// ============================================================================
// Extended Command Polling Loop Supporting All 16 Granular Controls
// ============================================================================
template <typename ApplyControlFn, typename TriggerCkptFn, typename InspectFn>
inline void poll_commands_dir_v3(
    const std::filesystem::path& ind_dir,
    int64_t current_tick,
    bool no_ckpt,
    std::set<std::string>& processed_cmd_ids,
    Sc19ControlState& ctrl,
    bool& stop_requested,
    bool& stop_wants_ckpt,
    std::string& stop_reason,
    ApplyControlFn&& apply_control,
    TriggerCkptFn&& trigger_ckpt,
    InspectFn&& inspect_summary_fn
) {
    std::filesystem::path cmd_dir = ind_dir / "commands";
    std::filesystem::path ack_dir = ind_dir / "acks";
    if (!std::filesystem::exists(cmd_dir)) return;

    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(cmd_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) continue;
        if (fname.size() > 9 && fname.compare(fname.size() - 9, 9, ".cmd.json") == 0) {
            files.push_back(entry.path());
        }
    }
    if (files.empty()) return;
    std::sort(files.begin(), files.end());
    std::filesystem::create_directories(ack_dir, ec);

    for (const auto& fpath : files) {
        std::string fname = fpath.filename().string();
        std::string stem = fname.substr(0, fname.size() - 9);
        std::string status = "error";
        std::string detail;
        std::string cmd_id;
        std::string type;
        uint64_t seq = 0;

        try {
            JsonVal j = JsonParser(read_file_string(fpath)).parse();
            if (j.type != JsonVal::Object) throw std::runtime_error("command must be JSON object");
            cmd_id = j.get_str("cmd_id");
            type = j.get_str("type");
            seq = static_cast<uint64_t>(std::max(0.0, j.get_num("seq", 0.0)));
            std::string schema_v = j.get_str("schema_version", "1.0");

            if (cmd_id.empty() || type.empty()) {
                status = "error";
                detail = "missing cmd_id or type";
            } else if (schema_v != "1.0" && schema_v != "2.0") {
                status = "rejected_unsupported";
                detail = "unsupported schema_version: " + schema_v;
            } else if (processed_cmd_ids.count(cmd_id) > 0) {
                status = "rejected_duplicate";
                detail = "cmd_id already processed";
            } else {
                double now_s = now_epoch_sec();
                bool is_stale = false;
                if (j.has("ttl_sec")) {
                    double ttl = j.get_num("ttl_sec", 0.0);
                    if (ttl < 0.0) {
                        is_stale = true;
                        detail = "negative ttl_sec";
                    } else if (ttl > 0.0) {
                        double issued_s = 0.0;
                        bool has_ts = false;
                        if (j.has("issued_utc")) {
                            has_ts = parse_utc_iso8601_epoch(j.get_str("issued_utc"), issued_s);
                        } else if (j.has("created_at_epoch_sec")) {
                            issued_s = j.get_num("created_at_epoch_sec", 0.0);
                            has_ts = true;
                        }
                        if (has_ts && now_s > issued_s + ttl) {
                            is_stale = true;
                            detail = "command exceeded ttl_sec";
                        }
                    }
                }
                if (!is_stale && j.has("expires_at_epoch_sec")) {
                    if (now_s > j.get_num("expires_at_epoch_sec", 0.0)) {
                        is_stale = true;
                        detail = "command past expires_at_epoch_sec";
                    }
                }

                const JsonVal* payload_ptr = j.get("payload");
                JsonVal empty_obj;
                empty_obj.type = JsonVal::Object;
                const JsonVal& payload = (payload_ptr && payload_ptr->type == JsonVal::Object) ? *payload_ptr : empty_obj;

                if (is_stale) {
                    status = "rejected_stale";
                } else if (type == "noop") {
                    processed_cmd_ids.insert(cmd_id);
                    status = "applied";
                    detail = "ok";
                } else if (type == "stop") {
                    processed_cmd_ids.insert(cmd_id);
                    stop_wants_ckpt = payload.get_bool("checkpoint", true);
                    stop_reason = payload.get_str("reason", "command_stop");
                    if (stop_reason.empty()) stop_reason = "command_stop";
                    stop_requested = true;
                    status = "applied";
                    detail = stop_reason;
                } else if (type == "checkpoint") {
                    if (no_ckpt) {
                        status = "rejected_unsupported";
                        detail = "checkpointing disabled via --no-ckpt";
                    } else {
                        processed_cmd_ids.insert(cmd_id);
                        bool milestone = payload.get_bool("milestone", false);
                        std::string reason = payload.get_str("reason", "command");
                        if (reason.empty()) reason = "command";
                        CkptPublishResult res = trigger_ckpt(milestone, reason);
                        status = "applied";
                        detail = res.ckpt_id;
                    }
                } else if (type == "inspect_summary") {
                    processed_cmd_ids.insert(cmd_id);
                    status = "applied";
                    detail = inspect_summary_fn();
                } else if (type == "set_law" || type == "blend_law" || type == "set_modulation" ||
                           type == "set_tempo_vs_tau" || type == "set_region_cadence" ||
                           type == "set_history_influence" || type == "set_branch_budget" ||
                           type == "set_temporal_decay" || type == "set_freeze_mask" ||
                           type == "freeze_plasticity" || type == "freeze_morphology" ||
                           type == "attach_organ" || type == "detach_organ" || type == "steer_env") {
                    Sc19ControlState next = ctrl;
                    next.last_control_tick = current_tick;
                    next.last_control_cmd_id = cmd_id;

                    if (type == "set_law") {
                        next.active_law = payload.get_str("law");
                        next.blend_law_target.clear();
                        next.law_blend_alpha = 0.0;
                    } else if (type == "blend_law") {
                        if (payload.has("base_law") && !payload.get_str("base_law").empty()) {
                            next.active_law = payload.get_str("base_law");
                        }
                        next.blend_law_target = payload.get_str("target_law");
                        if (next.blend_law_target.empty()) next.blend_law_target = payload.get_str("law_b");
                        next.law_blend_alpha = payload.get_num("alpha", 0.0);
                    } else if (type == "set_modulation") {
                        if (payload.has("gain")) next.modulation_gain = payload.get_num("gain", next.modulation_gain);
                        if (payload.has("bias")) next.modulation_bias = payload.get_num("bias", next.modulation_bias);
                    } else if (type == "set_tempo_vs_tau") {
                        next.tempo_vs_tau = payload.get_num("tempo_vs_tau", next.tempo_vs_tau);
                    } else if (type == "freeze_plasticity") {
                        next.plasticity_frozen = payload.get_bool("frozen", next.plasticity_frozen);
                    } else if (type == "freeze_morphology") {
                        next.morphology_frozen = payload.get_bool("frozen", next.morphology_frozen);
                    }

                    std::string err_msg;
                    if (apply_control(type, payload, next, err_msg)) {
                        ctrl = next;
                        processed_cmd_ids.insert(cmd_id);
                        status = "applied";
                        detail = err_msg.empty() ? (type + "_applied") : err_msg;
                    } else if (err_msg.rfind("unsupported", 0) == 0) {
                        status = "rejected_unsupported";
                        detail = err_msg;
                    } else {
                        status = "error";
                        detail = err_msg.empty() ? ("invalid " + type + " payload") : err_msg;
                    }
                } else {
                    status = "rejected_unsupported";
                    detail = "unsupported command type: " + type;
                }
            }
        } catch (const std::exception& e) {
            status = "error";
            detail = e.what();
        }

        std::string ack_id = cmd_id.empty() ? stem : cmd_id;
        std::filesystem::path ack_p = ack_dir / (ack_id + ".ack.json");
        if (!(status == "rejected_duplicate" && std::filesystem::exists(ack_p))) {
            std::ostringstream ack;
            ack << "{\n"
                << "  \"schema_version\": \"1.0\",\n"
                << "  \"cmd_id\": \"" << json_escape(ack_id) << "\",\n"
                << "  \"seq\": " << seq << ",\n"
                << "  \"type\": \"" << json_escape(type) << "\",\n"
                << "  \"applied_tick\": " << current_tick << ",\n"
                << "  \"applied_utc\": \"" << format_utc_iso8601() << "\",\n"
                << "  \"status\": \"" << status << "\",\n"
                << "  \"detail\": \"" << json_escape(detail) << "\"\n"
                << "}\n";
            atomic_write_string(ack_p, ack.str());
        }
        std::filesystem::remove(fpath, ec);
    }
}

// ============================================================================
// ContinuumV2Runtime: Unified Canonical Engine + Backends + SC19V3 + Controls
// ============================================================================
struct ContinuumV2Runtime {
    uint64_t seed = 230901;
    int64_t current_tick = 0;
    int64_t exper_events = 0;
    int64_t quiet_ticks = 0;

    MorphoWorldDriverV2 driver;
    std::unique_ptr<IContinuumBackend> backend_owner;
    ContinuumV2Engine engine;

    ControlStateV3 ctrl;
    std::set<std::string> processed_cmd_ids;

    double last_mean_act = 0.0;
    double last_max_abs_act = 0.0;
    double last_weight_norm = 0.0;
    double last_primary_metric = 0.0;
    double primary_metric_ema = 0.0;
    int64_t metric_ema_samples = 0;
    double last_step_ops = 0.0;
    bool finite_ok = true;

    struct StateSummary {
        uint32_t active_nodes = 0;
        uint32_t tentative_nodes = 0;
        uint32_t dormant_nodes = 0;
        uint32_t tombstone_nodes = 0;
        uint32_t protected_exception_nodes = 0;
        uint32_t active_edges = 0;
        uint64_t total_activations = 0;
        uint64_t total_trajectories = 0;
        uint64_t active_trajectories = 0;
        uint64_t weak_speculative_trajectories = 0;
        double mean_local_dim = 2.0;
        double effective_rank = 0.0;
        double weight_norm = 0.0;
        double mod_mean = 0.0;
        double mod_max = 0.0;
        bool state_finite = true;
    };

    StateSummary compute_state_summary() const {
        const ContinuumV2State& s = engine.state();
        StateSummary sum{};

        double wnorm_sq = 0.0;
        double ldim_sum = 0.0;
        for (const NodePage& np : s.node_pages) {
            for (uint32_t i = 0; i < NODE_PAGE_CAP; ++i) {
                const uint8_t st_v = np.status[i];
                if (st_v == static_cast<uint8_t>(NodeStatusV2::UNUSED)) continue;
                switch (static_cast<NodeStatusV2>(st_v)) {
                    case NodeStatusV2::ACTIVE:              sum.active_nodes++; break;
                    case NodeStatusV2::TENTATIVE_SHADOW:    sum.tentative_nodes++; break;
                    case NodeStatusV2::DORMANT:             sum.dormant_nodes++; break;
                    case NodeStatusV2::MERGED_TOMBSTONE:    sum.tombstone_nodes++; break;
                    case NodeStatusV2::PROTECTED_EXCEPTION: sum.protected_exception_nodes++; break;
                    default: break;
                }
                ldim_sum += static_cast<double>(np.local_dim[i]);
                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                    const float yv = np.y_proto[i][o];
                    if (!std::isfinite(yv)) sum.state_finite = false;
                    wnorm_sq += static_cast<double>(yv) * static_cast<double>(yv);
                }
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    if (!std::isfinite(np.embed[i][d])) sum.state_finite = false;
                }
            }
        }
        const uint32_t live_n = sum.active_nodes + sum.tentative_nodes + sum.protected_exception_nodes;
        sum.mean_local_dim = (live_n > 0) ? (ldim_sum / static_cast<double>(live_n)) : 2.0;
        sum.effective_rank = static_cast<double>(live_n) * sum.mean_local_dim * 0.25;
        sum.weight_norm = std::sqrt(std::max(0.0, wnorm_sq));

        for (const EdgePage& ep : s.edge_pages) {
            for (uint32_t i = 0; i < EDGE_PAGE_CAP; ++i) {
                if (ep.active[i]) sum.active_edges++;
            }
        }

        uint64_t live_acts = 0;
        for (const ActivationPage& ap : s.act_pages) {
            for (uint32_t i = 0; i < ACT_PAGE_CAP; ++i) {
                if (ap.logical_id[i] != 0) live_acts++;
            }
        }
        sum.total_activations = live_acts + s.stats.hot_acts_reclaimed;

        for (const TrajectoryPage& tp : s.traj_pages) {
            for (uint32_t i = 0; i < TRAJ_PAGE_CAP; ++i) {
                if (tp.logical_id[i] == 0) continue;
                sum.total_trajectories++;
                if (tp.status[i] == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) {
                    sum.active_trajectories++;
                } else if (tp.status[i] == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                    sum.weak_speculative_trajectories++;
                }
            }
        }

        const uint32_t rcnt = std::min<uint32_t>(s.active_region_count, MAX_REGIONS_V2);
        double mod_sum = 0.0;
        uint32_t mod_cnt = 0;
        for (uint32_t r = 0; r < rcnt; ++r) {
            for (uint32_t d = 0; d < D_MOD_V2; ++d) {
                const float mv = s.regions[r].mod_local[d] * s.cfg.global_mod_override;
                if (!std::isfinite(mv)) sum.state_finite = false;
                const double amv = static_cast<double>(std::abs(mv));
                mod_sum += amv;
                if (amv > sum.mod_max) sum.mod_max = amv;
                mod_cnt++;
            }
        }
        sum.mod_mean = (mod_cnt > 0) ? (mod_sum / static_cast<double>(mod_cnt)) : 0.0;
        return sum;
    }

    void init(uint64_t s, const std::string& variant = "default", const std::string& backend_name = "cpu") {
        seed = s;
        current_tick = 0;
        exper_events = 0;
        quiet_ticks = 0;
        driver.init(seed);

        backend_owner = create_backend_instance(backend_name);
        ResourceBudget budget{};
        engine.init(seed, budget, backend_owner.get());

        ctrl = ControlStateV3{};
        ctrl.backend = backend_name;
        if (variant != "default") {
            std::array<float, NUM_LAWS_V2> mix{};
            bool fixed = false;
            if (lookup_continuum_v2_law(variant, mix, fixed)) {
                ctrl.base.active_law = variant;
                ContinuumV2State& st = engine.mutable_state();
                const uint32_t rcnt = std::min<uint32_t>(st.active_region_count, MAX_REGIONS_V2);
                for (uint32_t r = 0; r < rcnt; ++r) {
                    for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                        st.regions[r].law_mix[l] = mix[l];
                        st.regions[r].law_logits[l] = std::log(std::max(1e-4f, mix[l]));
                    }
                    st.regions[r].investigator_fixed = fixed ? 1 : 0;
                }
                st.law_version++;
                backend_owner->sync_host_to_device();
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
        const StateSummary sum = compute_state_summary();
        last_weight_norm = sum.weight_norm;
        finite_ok = sum.state_finite &&
                    std::isfinite(last_mean_act) &&
                    std::isfinite(last_max_abs_act) &&
                    std::isfinite(last_weight_norm) &&
                    std::isfinite(last_primary_metric);
    }

    void advance_region_oscillators() {
        ContinuumV2State& st = engine.mutable_state();
        const uint32_t rcnt = std::min<uint32_t>(st.active_region_count, MAX_REGIONS_V2);
        for (uint32_t r = 0; r < rcnt; ++r) {
            RegionV2& reg = st.regions[r];
            const float dtheta = 0.05f * reg.omega_phase;
            const float c = std::cos(dtheta);
            const float s = std::sin(dtheta);
            const float nre = reg.phase_re * c - reg.phase_im * s;
            const float nim = reg.phase_re * s + reg.phase_im * c;
            reg.phase_re = nre;
            reg.phase_im = nim;
        }
    }

    void step() {
        WorldStep ws = driver.next_step();
        const uint64_t ops_before = engine.state().stats.total_ops_executed;
        const double ev_time = engine.state().native_time + 1.0;

        if (!ws.input.has_input) {
            quiet_ticks++;
            engine.advance_native_work(4u);
            if (engine.state().ownership.regions_mod != DomainOwner::DEVICE) {
                advance_region_oscillators();
            }
            current_tick++;
            last_mean_act *= 0.85;
            last_max_abs_act *= 0.90;
            last_step_ops = static_cast<double>(engine.state().stats.total_ops_executed - ops_before);
            refresh_observables();
            return;
        }

        exper_events++;

        // Review 3 P0 #4 / Review 4 Blocker #3 — Staged Prediction Publication Order:
        //   1) Call predict_for_sensory_event() FIRST (runs geometric + historical attention
        //      operators to completion BEFORE publishing AgentPrediction and BEFORE revealing y_obs!)
        uint64_t event_corr_id = engine.mutable_state().allocate_host_logical_id();
        const bool has_ctx = (detail::norm2_arr<D_CTX_V2>(ws.input.c_obs.data()) > 1e-6f);
        AgentPrediction pred{};
        pred.p_mode1 = 0.5f;
        pred.uncertainty = 0.5f;
        pred.priority = 0.25f;
        bool pred_ready = false;

        const uint64_t act_id = engine.predict_for_sensory_event(
            ws.input.x_obs,
            ws.input.c_obs,
            has_ctx,
            event_corr_id,
            pred,
            ev_time,
            0ULL,
            &pred_ready);
        (void)act_id;
        if (!pred_ready) {
            pred_ready = engine.resume_pending_prediction(event_corr_id, pred, 4u);
        }

        //   2) Record published prediction BEFORE revealing y_obs (ONLY when READOUT_READY!)
        if (pred_ready && ws.truth.kind != TrialKind::NOISE_DISTRACTOR) {
            double step_cos = static_cast<double>(bimodal_best_cos(pred, ws.truth));
            primary_metric_ema = (metric_ema_samples == 0)
                ? step_cos
                : (0.96 * primary_metric_ema + 0.04 * step_cos);
            metric_ema_samples++;
            last_primary_metric = primary_metric_ema;
        }

        //   3) ONLY THEN ground observed consequence y_obs and advance remaining native work
        if (ws.input.has_consequence) {
            engine.ground_sensory_outcome(
                event_corr_id,
                ws.input.y_obs,
                ws.input.consequence_mag,
                true);
        }

        engine.advance_native_work(8u);
        if (engine.state().ownership.regions_mod != DomainOwner::DEVICE) {
            advance_region_oscillators();
        }
        current_tick++;

        double act_sum = 0.0, max_act = 0.0;
        int act_cnt = 0;
        for (const NodePage& np : engine.state().node_pages) {
            for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                uint8_t stv = np.status[s];
                if (stv != static_cast<uint8_t>(NodeStatusV2::ACTIVE) &&
                    stv != static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION)) {
                    continue;
                }
                float dot_x = 0.0f;
                for (uint32_t d = 0; d < D_OBS_V2; ++d) dot_x += np.w_x[s][d] * ws.input.x_obs[d];
                float v = dot_x * static_cast<float>(ctrl.base.modulation_gain) +
                          static_cast<float>(ctrl.base.modulation_bias);
                double a = std::abs(std::tanh(static_cast<double>(v)));
                act_sum += a;
                max_act = std::max(max_act, a);
                act_cnt++;
            }
        }
        last_mean_act = (act_cnt > 0) ? (act_sum / static_cast<double>(act_cnt)) : 0.0;
        last_max_abs_act = max_act;
        last_step_ops = static_cast<double>(engine.state().stats.total_ops_executed - ops_before);
        refresh_observables();
    }

    int64_t tick() const { return current_tick; }

    Sc19MorphologyMeta morpho_meta() const {
        const StateSummary sum = compute_state_summary();
        const ContinuumV2State& st = engine.state();
        Sc19MorphologyMeta m;
        m.node_count = sum.active_nodes + sum.tentative_nodes + sum.protected_exception_nodes;
        m.edge_count = sum.active_edges;
        m.mean_local_dim = sum.mean_local_dim;
        m.effective_rank = sum.effective_rank;
        m.num_splits = st.stats.splits;
        m.num_merges = st.stats.merges;
        m.num_prunes = st.stats.prunes;
        m.active_law = ctrl.base.active_law;
        m.law_blend_alpha = ctrl.base.law_blend_alpha;
        m.tempo_vs_tau = ctrl.base.tempo_vs_tau;
        m.modulation_gain = ctrl.base.modulation_gain;
        m.plasticity_frozen = ctrl.base.plasticity_frozen || ((ctrl.global_freeze_mask & FREEZE_WEIGHTS) != 0u);
        m.morphology_frozen = ctrl.base.morphology_frozen || ((ctrl.global_freeze_mask & FREEZE_MORPHO_TOPO) != 0u);
        return m;
    }

    std::vector<uint8_t> serialize_core() {
        engine.sync_for_host_boundary();
        return serialize_core_synced();
    }

    std::vector<uint8_t> serialize_core_synced() const {
        ByteWriter w;
        w.write_pod(seed);
        w.write_pod(current_tick);
        w.write_pod(exper_events);
        w.write_pod(quiet_ticks);
        driver.serialize(w);
        serialize_continuum_v3_core(engine.state(), w);
        ctrl.base.serialize(w);
        w.write_pod(ctrl.global_freeze_mask);
        w.write_pod(ctrl.branch_budget_scale);
        w.write_pod(ctrl.history_influence_scale);
        w.write_pod(ctrl.temporal_decay_scale);
        w.write_str(ctrl.backend);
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

    std::vector<uint8_t> serialize_morpho() {
        engine.sync_for_host_boundary();
        return serialize_morpho_synced();
    }

    std::vector<uint8_t> serialize_morpho_synced() const {
        ByteWriter w;
        serialize_continuum_v3_morpho(engine.state(), w);
        return w.buf;
    }

    void deserialize_from_v3(
        const Sc19V3Unwrapped& u,
        const MigrationOptionsV3* mig_opts = nullptr,
        MigrationReportV3* mig_rep = nullptr,
        const std::string& backend_override = ""
    ) {
        ByteReader r(u.core_payload.data(), u.core_payload.size());
        r.read_pod(seed);
        r.read_pod(current_tick);
        r.read_pod(exper_events);
        r.read_pod(quiet_ticks);
        driver.deserialize(r);

        // Extract ContinuumV2State core + runtime metadata tail cleanly
        size_t core_state_start = r.pos;
        deserialize_continuum_v3_core(r, engine.mutable_state());
        size_t core_state_end = r.pos;

        ctrl.base.deserialize(r);
        r.read_pod(ctrl.global_freeze_mask);
        r.read_pod(ctrl.branch_budget_scale);
        r.read_pod(ctrl.history_influence_scale);
        r.read_pod(ctrl.temporal_decay_scale);
        ctrl.backend = r.read_str();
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
            throw std::runtime_error("Trailing bytes in CONTINUUM_V2 SC19V3 core payload");
        }

        if (mig_opts != nullptr && (mig_opts->apply_target_budget || mig_opts->repartition_segments)) {
            Sc19V3Unwrapped state_only;
            state_only.header = u.header;
            state_only.core_payload.assign(u.core_payload.begin() + static_cast<ptrdiff_t>(core_state_start),
                                           u.core_payload.begin() + static_cast<ptrdiff_t>(core_state_end));
            state_only.morpho_payload = u.morpho_payload;
            migrate_and_restore_v3(state_only, engine.mutable_state(), *mig_opts, mig_rep);
        } else {
            ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
            deserialize_continuum_v3_morpho(mr, engine.mutable_state(), true);
            if (mr.remaining() != 0) {
                throw std::runtime_error("Trailing bytes in CONTINUUM_V2 SC19V3 morpho payload");
            }
        }

        const std::string active_backend = backend_override.empty() ? ctrl.backend : backend_override;
        ctrl.backend = active_backend;
        backend_owner = create_backend_instance(active_backend);
        engine.set_backend(backend_owner.get());
        backend_owner->sync_host_to_device();
    }

    std::string rng_sha256() const {
        ByteWriter w;
        w.write_pod(driver.world.rng.s);
        w.write_pod(driver.sched_rng.s);
        w.write_pod(engine.state().rng.s);
        return Sha256::hash_hex(w.buf.data(), w.buf.size());
    }

    std::string envelope_sha256() {
        engine.sync_for_host_boundary();
        auto env = wrap_sc19_v3_checkpoint(
            engine.state(), serialize_core_synced(), serialize_morpho_synced(), morpho_meta(),
            SC19_SUBSTRATE_CONTINUUM_V2, static_cast<uint64_t>(std::max<int64_t>(0, current_tick)));
        return Sha256::hash_hex(env.data(), env.size());
    }
};

// ============================================================================
// Apply Granular Vivarium v2 Control Commands
// ============================================================================
inline bool apply_v2_control(
    ContinuumV2Runtime& rt,
    const std::string& type,
    const JsonVal& payload,
    const Sc19ControlState& next,
    std::string& err
) {
    ContinuumV2State& s = rt.engine.mutable_state();
    auto resolve_region_range = [&](uint32_t& r_begin, uint32_t& r_end) -> bool {
        const uint32_t rcnt = std::min<uint32_t>(s.active_region_count, MAX_REGIONS_V2);
        if (payload.has("region_id")) {
            int rid = static_cast<int>(payload.get_num("region_id", -1.0));
            if (rid < 0 || rid >= static_cast<int>(rcnt)) {
                err = "region_id out of range";
                return false;
            }
            r_begin = static_cast<uint32_t>(rid);
            r_end = r_begin + 1u;
        } else {
            r_begin = 0u;
            r_end = rcnt;
        }
        return true;
    };

    auto sync_ctrl = [&]() {
        if (rt.engine.backend() != nullptr) {
            rt.engine.backend()->sync_host_to_device();
        }
    };

    if (type == "set_law") {
        std::array<float, NUM_LAWS_V2> mix{};
        bool fixed = false;
        if (!lookup_continuum_v2_law(next.active_law, mix, fixed)) {
            err = "unsupported CONTINUUM_V2 law: " + next.active_law;
            return false;
        }
        uint32_t r0 = 0, r1 = 0;
        if (!resolve_region_range(r0, r1)) return false;
        for (uint32_t r = r0; r < r1; ++r) {
            s.regions[r].investigator_fixed = fixed ? 1 : 0;
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                s.regions[r].law_mix[l] = mix[l];
                s.regions[r].law_logits[l] = std::log(std::max(1e-4f, mix[l]));
            }
        }
        s.law_version++;
        sync_ctrl();
        return true;
    }

    if (type == "blend_law") {
        std::array<float, NUM_LAWS_V2> mix_a{}, mix_b{};
        bool fa = false, fb = false;
        if (!lookup_continuum_v2_law(next.active_law, mix_a, fa) ||
            !lookup_continuum_v2_law(next.blend_law_target, mix_b, fb)) {
            err = "unsupported CONTINUUM_V2 law in blend_law";
            return false;
        }
        uint32_t r0 = 0, r1 = 0;
        if (!resolve_region_range(r0, r1)) return false;
        float alpha = static_cast<float>(std::clamp(next.law_blend_alpha, 0.0, 1.0));
        for (uint32_t r = r0; r < r1; ++r) {
            s.regions[r].investigator_fixed = 1;
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                s.regions[r].law_mix[l] = (1.0f - alpha) * mix_a[l] + alpha * mix_b[l];
            }
        }
        s.law_version++;
        sync_ctrl();
        return true;
    }

    if (type == "set_modulation") {
        s.cfg.global_mod_override = static_cast<float>(next.modulation_gain);
        if (std::abs(next.modulation_bias) > 1e-9) {
            const uint32_t rcnt = std::min<uint32_t>(s.active_region_count, MAX_REGIONS_V2);
            for (uint32_t r = 0; r < rcnt; ++r) {
                for (uint32_t d = 0; d < D_MOD_V2; ++d) {
                    s.regions[r].mod_local[d] = std::clamp(
                        s.regions[r].mod_local[d] + static_cast<float>(next.modulation_bias), 0.0f, 3.0f);
                }
            }
        }
        sync_ctrl();
        return true;
    }

    if (type == "set_tempo_vs_tau") {
        static constexpr std::array<float, 4> kBaseOmega{0.35f, 0.85f, 0.55f, 1.20f};
        static constexpr std::array<float, 4> kBaseTau{0.60f, 1.20f, 1.80f, 0.95f};
        uint32_t r0 = 0, r1 = 0;
        if (!resolve_region_range(r0, r1)) return false;
        float scale = static_cast<float>(std::sqrt(std::clamp(next.tempo_vs_tau, 0.01, 1000.0)));
        for (uint32_t r = r0; r < r1; ++r) {
            s.regions[r].omega_phase = kBaseOmega[r % 4u] * scale;
            s.regions[r].tau_sens = std::max(0.05f, kBaseTau[r % 4u] / scale);
        }
        sync_ctrl();
        return true;
    }

    if (type == "set_region_cadence") {
        uint32_t r0 = 0, r1 = 0;
        if (!resolve_region_range(r0, r1)) return false;
        bool has_cad = payload.has("cadence_rate") || payload.has("cadence");
        bool has_om  = payload.has("omega_phase") || payload.has("omega");
        bool has_tau = payload.has("tau_sens");
        if (!has_cad && !has_om && !has_tau) {
            err = "set_region_cadence requires cadence_rate/cadence, omega_phase/omega, and/or tau_sens";
            return false;
        }
        for (uint32_t r = r0; r < r1; ++r) {
            if (has_cad) {
                double v = payload.has("cadence_rate") ? payload.get_num("cadence_rate", 1.0)
                                                       : payload.get_num("cadence", 1.0);
                s.regions[r].cadence_rate = static_cast<float>(std::clamp(v, 0.01, 1000.0));
            }
            if (has_om) {
                double v = payload.has("omega_phase") ? payload.get_num("omega_phase", 1.0)
                                                      : payload.get_num("omega", 1.0);
                s.regions[r].omega_phase = static_cast<float>(std::clamp(v, 0.0, 1000.0));
            }
            if (has_tau) {
                s.regions[r].tau_sens = static_cast<float>(std::clamp(payload.get_num("tau_sens", 1.0), 0.01, 1000.0));
            }
        }
        sync_ctrl();
        return true;
    }

    if (type == "set_history_influence") {
        uint32_t r0 = 0, r1 = 0;
        if (!resolve_region_range(r0, r1)) return false;
        bool has_inf = payload.has("history_influence") || payload.has("influence") || payload.has("scale");
        bool has_kd  = payload.has("k_deref_trajectories");
        if (!has_inf && !has_kd) {
            err = "set_history_influence requires history_influence (or influence/scale) and/or k_deref_trajectories";
            return false;
        }
        if (has_inf) {
            double v = payload.has("history_influence") ? payload.get_num("history_influence", 1.0)
                     : (payload.has("influence") ? payload.get_num("influence", 1.0)
                                                 : payload.get_num("scale", 1.0));
            float fv = static_cast<float>(std::clamp(v, 0.0, 100.0));
            for (uint32_t r = r0; r < r1; ++r) s.regions[r].history_influence = fv;
            if (!payload.has("region_id")) {
                s.cfg.history_influence_scale = fv;
                rt.ctrl.history_influence_scale = v;
            }
        }
        if (has_kd) {
            s.cfg.k_deref_trajectories = static_cast<uint32_t>(std::clamp(payload.get_num("k_deref_trajectories", 4.0), 0.0, 64.0));
        }
        sync_ctrl();
        return true;
    }

    if (type == "set_branch_budget") {
        bool has_sc = payload.has("branch_budget_scale") || payload.has("budget_scale") || payload.has("scale");
        bool has_wf = payload.has("max_weak_forks_per_traj");
        bool has_hz = payload.has("max_horizon_cap");
        bool has_en = payload.has("weak_fork_energy");
        bool has_cd = payload.has("weak_fork_cadence");
        if (!has_sc && !has_wf && !has_hz && !has_en && !has_cd) {
            err = "set_branch_budget requires branch_budget_scale, max_weak_forks_per_traj, max_horizon_cap, weak_fork_energy, or weak_fork_cadence";
            return false;
        }
        if (has_sc) {
            double v = payload.has("branch_budget_scale") ? payload.get_num("branch_budget_scale", 1.0)
                     : (payload.has("budget_scale") ? payload.get_num("budget_scale", 1.0)
                                                    : payload.get_num("scale", 1.0));
            s.cfg.branch_budget_scale = static_cast<float>(std::clamp(v, 0.01, 100.0));
            rt.ctrl.branch_budget_scale = v;
        }
        if (has_wf) {
            s.budget.max_weak_forks_per_traj = static_cast<uint32_t>(std::clamp(payload.get_num("max_weak_forks_per_traj", 3.0), 0.0, 64.0));
        }
        if (has_hz) {
            s.budget.max_horizon_cap = static_cast<uint32_t>(std::clamp(payload.get_num("max_horizon_cap", 12.0), 1.0, 64.0));
        }
        if (has_en) {
            s.cfg.weak_fork_energy = static_cast<float>(std::clamp(payload.get_num("weak_fork_energy", 0.25), 0.001, 10.0));
        }
        if (has_cd) {
            s.cfg.weak_fork_cadence = static_cast<float>(std::clamp(payload.get_num("weak_fork_cadence", 0.35), 0.001, 10.0));
        }
        sync_ctrl();
        return true;
    }

    if (type == "set_temporal_decay") {
        uint32_t r0 = 0, r1 = 0;
        if (!resolve_region_range(r0, r1)) return false;
        bool has_tau = payload.has("temporal_decay_tau") || payload.has("tau");
        bool has_sc  = payload.has("temporal_decay_scale") || payload.has("scale");
        bool has_lam = payload.has("depth_lambda") || payload.has("lambda");
        if (!has_tau && !has_sc && !has_lam) {
            err = "set_temporal_decay requires temporal_decay_tau/tau, temporal_decay_scale/scale, and/or depth_lambda/lambda";
            return false;
        }
        if (has_tau) {
            double v = payload.has("temporal_decay_tau") ? payload.get_num("temporal_decay_tau", 20.0)
                                                         : payload.get_num("tau", 20.0);
            float ftau = static_cast<float>(std::clamp(v, 0.25, 10000.0));
            for (uint32_t r = r0; r < r1; ++r) s.regions[r].temporal_decay_tau = ftau;
        }
        if (has_sc) {
            double v = payload.has("temporal_decay_scale") ? payload.get_num("temporal_decay_scale", 1.0)
                                                           : payload.get_num("scale", 1.0);
            s.cfg.temporal_decay_scale = static_cast<float>(std::clamp(v, 0.01, 100.0));
            rt.ctrl.temporal_decay_scale = v;
        }
        if (has_lam) {
            double v = payload.has("depth_lambda") ? payload.get_num("depth_lambda", 4.0)
                                                   : payload.get_num("lambda", 4.0);
            float flam = static_cast<float>(std::clamp(v, 0.25, 1000.0));
            for (TrajectoryPage& tp : s.traj_pages) {
                for (uint32_t slot = 0; slot < TRAJ_PAGE_CAP; ++slot) {
                    if (tp.logical_id[slot] != 0) tp.depth_lambda[slot] = flam;
                }
            }
        }
        sync_ctrl();
        return true;
    }

    if (type == "set_freeze_mask") {
        uint32_t bits = 0u;
        uint32_t clear_bits = 0u;
        bool has_mask = payload.has("freeze_mask") || payload.has("mask");
        if (has_mask) {
            double m = payload.has("freeze_mask") ? payload.get_num("freeze_mask", 0.0)
                                                  : payload.get_num("mask", 0.0);
            bits = static_cast<uint32_t>(std::max(0.0, m));
        }
        if (const JsonVal* fv = payload.get("flags")) {
            if (fv->type == JsonVal::Array) {
                for (const JsonVal& item : fv->arr) {
                    uint32_t b = freeze_flag_bit_from_name(item.str);
                    if (b == 0u) { err = "unknown freeze flag: " + item.str; return false; }
                    bits |= b;
                }
            } else if (fv->type == JsonVal::Object) {
                for (const auto& kv : fv->obj) {
                    uint32_t b = freeze_flag_bit_from_name(kv.first);
                    if (b == 0u) { err = "unknown freeze flag: " + kv.first; return false; }
                    if (kv.second.b) bits |= b;
                    else clear_bits |= b;
                }
            }
        }
        std::string mode = to_lower_ascii(payload.get_str("mode", "set"));
        auto apply_mode = [&](uint32_t& target) {
            if (mode == "or" || mode == "add") target = (target | bits) & ~clear_bits;
            else if (mode == "clear") target &= ~bits;
            else target = bits & ~clear_bits;
        };
        if (payload.has("region_id")) {
            uint32_t r0 = 0, r1 = 0;
            if (!resolve_region_range(r0, r1)) return false;
            for (uint32_t r = r0; r < r1; ++r) apply_mode(s.regions[r].freeze_mask);
        } else {
            apply_mode(s.cfg.global_freeze_mask);
            rt.ctrl.global_freeze_mask = s.cfg.global_freeze_mask;
        }
        sync_ctrl();
        return true;
    }

    if (type == "freeze_plasticity") {
        uint32_t pbits = FREEZE_WEIGHTS | FREEZE_RETRO_CREDIT | FREEZE_CONSOLIDATION;
        if (payload.has("region_id")) {
            uint32_t r0 = 0, r1 = 0;
            if (!resolve_region_range(r0, r1)) return false;
            for (uint32_t r = r0; r < r1; ++r) {
                if (next.plasticity_frozen) s.regions[r].freeze_mask |= pbits;
                else s.regions[r].freeze_mask &= ~pbits;
            }
        } else {
            if (next.plasticity_frozen) s.cfg.global_freeze_mask |= pbits;
            else s.cfg.global_freeze_mask &= ~pbits;
            rt.ctrl.global_freeze_mask = s.cfg.global_freeze_mask;
        }
        sync_ctrl();
        return true;
    }

    if (type == "freeze_morphology") {
        uint32_t mbits = FREEZE_MORPHO_TOPO | FREEZE_EDGES | FREEZE_DIM_EXPANSION;
        if (payload.has("region_id")) {
            uint32_t r0 = 0, r1 = 0;
            if (!resolve_region_range(r0, r1)) return false;
            for (uint32_t r = r0; r < r1; ++r) {
                if (next.morphology_frozen) s.regions[r].freeze_mask |= mbits;
                else s.regions[r].freeze_mask &= ~mbits;
            }
        } else {
            if (next.morphology_frozen) s.cfg.global_freeze_mask |= mbits;
            else s.cfg.global_freeze_mask &= ~mbits;
            rt.ctrl.global_freeze_mask = s.cfg.global_freeze_mask;
        }
        sync_ctrl();
        return true;
    }

    if (type == "attach_organ") {
        std::string name = payload.get_str("name");
        if (name.empty()) name = payload.get_str("organ");
        uint32_t port_id = MAX_ORGANS_V2;
        if (payload.has("port_id")) {
            double pid = payload.get_num("port_id", -1.0);
            if (pid < 0.0 || pid >= static_cast<double>(MAX_ORGANS_V2)) {
                err = "attach_organ port_id out of range";
                return false;
            }
            port_id = static_cast<uint32_t>(pid);
        } else {
            for (uint32_t p = 0; p < MAX_ORGANS_V2; ++p) {
                if (!s.organs[p].attached) { port_id = p; break; }
            }
        }
        if (port_id >= MAX_ORGANS_V2) {
            err = "no free OrganPortV2 slots available";
            return false;
        }
        if (name.empty()) name = "organ_port_" + std::to_string(port_id);
        OrganRoleV2 role = parse_organ_role_v2(payload.get_str("role"), name);
        uint32_t ver = static_cast<uint32_t>(std::max(1.0, payload.get_num("version", 1.0)));

        OrganPortV2& op = s.organs[port_id];
        op.attached = 1;
        op.port_id = port_id;
        op.role = static_cast<uint8_t>(role);
        std::memset(op.name, 0, sizeof(op.name));
        std::strncpy(op.name, name.c_str(), sizeof(op.name) - 1);
        op.version = ver;
        op.trust_evidence = 0.5f;
        op.trust_weight = 0.5f;
        op.expr_threshold = 0.62f;
        op.expr_habituation = 0.0f;
        op.proposal_pending = 0;
        for (uint32_t d = 0; d < D_OBS_V2; ++d) op.align_gain[d] = 1.0f;
        sync_ctrl();
        return true;
    }

    if (type == "detach_organ") {
        uint32_t port_id = MAX_ORGANS_V2;
        if (payload.has("port_id")) {
            double pid = payload.get_num("port_id", -1.0);
            if (pid < 0.0 || pid >= static_cast<double>(MAX_ORGANS_V2)) {
                err = "detach_organ port_id out of range";
                return false;
            }
            port_id = static_cast<uint32_t>(pid);
        } else {
            std::string name = payload.get_str("name");
            if (name.empty()) name = payload.get_str("organ");
            for (uint32_t p = 0; p < MAX_ORGANS_V2; ++p) {
                if (s.organs[p].attached && !name.empty() && std::string(s.organs[p].name) == name) {
                    port_id = p;
                    break;
                }
            }
        }
        if (port_id >= MAX_ORGANS_V2) {
            err = "detach_organ failed: target not found";
            return false;
        }
        s.organs[port_id].attached = 0;
        s.organs[port_id].proposal_pending = 0;
        sync_ctrl();
        return true;
    }

    return true;
}

inline void write_v2_import_report_json(const std::filesystem::path& path, const V2ImportReport& rep) {
    std::ostringstream os;
    os << std::setprecision(9);
    os << "{\n"
       << "  \"source_path\": \"" << json_escape(rep.source_path) << "\",\n"
       << "  \"source_schema_version\": " << rep.source_schema_version << ",\n"
       << "  \"source_substrate_id\": " << rep.source_substrate_id << ",\n"
       << "  \"source_tick\": " << rep.source_tick << ",\n"
       << "  \"source_phys_time\": " << rep.source_phys_time << ",\n"
       << "  \"source_seed\": " << rep.source_seed << ",\n"
       << "  \"has_runtime_wrapper\": " << (rep.has_runtime_wrapper ? "true" : "false") << ",\n"
       << "  \"envelope_sha256_verified\": " << (rep.envelope_sha256_verified ? "true" : "false") << ",\n"
       << "  \"manifest_sha256_verified\": " << (rep.manifest_sha256_verified ? "true" : "false") << ",\n"
       << "  \"source_bin_sha256\": \"" << json_escape(rep.source_bin_sha256) << "\",\n"
       << "  \"counts_imported\": {\n"
       << "    \"nodes\": " << rep.nodes_imported << ",\n"
       << "    \"activations\": " << rep.activations_imported << ",\n"
       << "    \"grounded_activations\": " << rep.grounded_activations_imported << ",\n"
       << "    \"imagined_activations\": " << rep.imagined_activations_imported << ",\n"
       << "    \"trajectories\": " << rep.trajectories_imported << ",\n"
       << "    \"weak_forks\": " << rep.weak_forks_imported << ",\n"
       << "    \"edges\": " << rep.edges_imported << ",\n"
       << "    \"remaps\": " << rep.remaps_imported << ",\n"
       << "    \"regions\": " << rep.regions_imported << ",\n"
       << "    \"segments\": " << rep.segments_imported << ",\n"
       << "    \"organs\": " << rep.organs_imported << ",\n"
       << "    \"exceptions\": " << rep.exceptions_imported << ",\n"
       << "    \"causal_links_reconstructed\": " << rep.causal_links_reconstructed << "\n"
       << "  },\n"
       << "  \"max_imported_logical_id\": " << rep.max_imported_logical_id << ",\n"
       << "  \"initialized_next_host_logical_id\": " << rep.initialized_next_host_logical_id << ",\n"
       << "  \"initialized_next_device_logical_id\": " << rep.initialized_next_device_logical_id << ",\n"
       << "  \"id_maps_verified\": " << (rep.id_maps_verified ? "true" : "false") << ",\n"
       << "  \"defaults_applied\": {\n"
       << "    \"cadence_rate\": " << rep.default_cadence_rate << ",\n"
       << "    \"history_influence\": " << rep.default_history_influence << ",\n"
       << "    \"temporal_decay_tau\": " << rep.default_temporal_decay_tau << ",\n"
       << "    \"law_geom_flow_weight\": " << rep.default_law_geom_flow_weight << ",\n"
       << "    \"diag_precision\": " << rep.default_diag_precision << ",\n"
       << "    \"prob_env\": " << rep.default_prob_env << ",\n"
       << "    \"fresh_pending_predictions\": " << (rep.fresh_pending_predictions ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"unavoidable_defaults\": [";
    for (size_t i = 0; i < rep.unavoidable_defaults.size(); ++i) {
        os << (i > 0 ? ", " : "") << "\"" << json_escape(rep.unavoidable_defaults[i]) << "\"";
    }
    os << "]\n}\n";
    atomic_write_string(path, os.str());
}

// ============================================================================
// Vivarium v2 Runtime Loop
// ============================================================================
int run_runtime_v2(const ContinuumV2Opts& copt) {
    const VivariumOptsV2& opt = copt.base;
    if (opt.individual_dir.empty()) {
        throw std::runtime_error("--individual-dir is required for mode=" + opt.mode);
    }
    if (!opt.resume_ckpt.empty() && !copt.import_v2_ckpt.empty()) {
        throw std::runtime_error("Cannot specify both --resume-ckpt and --import-v2-ckpt");
    }

    install_signal_handlers();
    std::filesystem::path ind_dir(opt.individual_dir);
    std::filesystem::create_directories(ind_dir);
    IndividualMetaInfo meta = load_individual_meta_info(ind_dir);
    uint64_t ckpt_seq = meta.next_ckpt_seq;
    std::string last_ckpt_id;

    ContinuumV2Runtime rt;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            Sc19V3Unwrapped unwrapped = load_and_verify_checkpoint_fail_closed_v3(
                opt.resume_ckpt, SC19_SUBSTRATE_CONTINUUM_V2, bin_sha);

            MigrationOptionsV3 mig{};
            if (copt.migrate_max_node_pages > 0 || copt.migrate_max_act_pages > 0) {
                mig.apply_target_budget = true;
                mig.target_budget = unwrapped.header.budget;
                if (copt.migrate_max_node_pages > 0) mig.target_budget.max_node_pages = copt.migrate_max_node_pages;
                if (copt.migrate_max_act_pages > 0) mig.target_budget.max_act_pages = copt.migrate_max_act_pages;
            }
            if (copt.migrate_segments > 0) {
                mig.repartition_segments = true;
                mig.target_segment_count = copt.migrate_segments;
            }

            rt.deserialize_from_v3(unwrapped, &mig, nullptr, copt.backend);

            std::filesystem::path rp(opt.resume_ckpt);
            std::string fn = rp.filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                last_ckpt_id = fn.substr(0, fn.size() - 4);
            }
        } catch (const std::exception& e) {
            write_status_json(ind_dir, meta, "faulted", 0, false, "", std::string("resume_failed: ") + e.what());
            throw;
        }
    } else if (!copt.import_v2_ckpt.empty()) {
        try {
            V2ImportReport imp_rep{};
            import_sc19_v2_to_v3(copt.import_v2_ckpt, rt.engine.mutable_state(), imp_rep);

            if (copt.migrate_max_node_pages > 0) {
                rt.engine.mutable_state().budget.max_node_pages = std::max(
                    rt.engine.mutable_state().budget.max_node_pages, copt.migrate_max_node_pages);
            }
            if (copt.migrate_max_act_pages > 0) {
                rt.engine.mutable_state().budget.max_act_pages = std::max(
                    rt.engine.mutable_state().budget.max_act_pages, copt.migrate_max_act_pages);
            }
            if (copt.migrate_segments > 0 &&
                copt.migrate_segments != rt.engine.state().active_segment_count) {
                repartition_segments_preserve_identity(
                    rt.engine.mutable_state(),
                    rt.engine.state().active_segment_count,
                    copt.migrate_segments);
            }

            rt.seed = (imp_rep.source_seed != 0) ? imp_rep.source_seed : opt.seed;
            rt.current_tick = static_cast<int64_t>(imp_rep.source_tick);
            rt.exper_events = 0;
            rt.quiet_ticks = 0;
            rt.driver.init(rt.seed);
            rt.ctrl = ControlStateV3{};
            rt.ctrl.backend = copt.backend;
            rt.ctrl.global_freeze_mask = rt.engine.state().cfg.global_freeze_mask;
            rt.ctrl.base.plasticity_frozen = (rt.ctrl.global_freeze_mask & FREEZE_WEIGHTS) != 0u;
            rt.ctrl.base.morphology_frozen = (rt.ctrl.global_freeze_mask & FREEZE_MORPHO_TOPO) != 0u;
            rt.processed_cmd_ids.clear();
            rt.backend_owner = create_backend_instance(copt.backend);
            rt.engine.set_backend(rt.backend_owner.get());
            rt.backend_owner->sync_host_to_device();
            rt.refresh_observables();

            if (!opt.no_telemetry) {
                write_v2_import_report_json(ind_dir / "import_v2_report.json", imp_rep);
            }
        } catch (const std::exception& e) {
            write_status_json(ind_dir, meta, "faulted", 0, false, "", std::string("import_v2_failed: ") + e.what());
            throw;
        }
    } else {
        rt.init(opt.seed, opt.variant, copt.backend);
    }

    RamTelemetryRing tel_ring(opt.telemetry_ring_cap, !opt.no_telemetry);

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_hb = t_start;
    int64_t ticks_executed = 0;
    int64_t start_tick = rt.tick();
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason;

    write_status_json(ind_dir, meta, "running", rt.tick(), rt.finite_ok, last_ckpt_id, "");
    if (!opt.no_telemetry) {
        write_capability_manifest_v3_json(ind_dir, meta, rt.ctrl, rt.morpho_meta());
    }

    auto write_snapshot = [&]() {
        rt.engine.sync_for_host_boundary();
        atomic_write_string(ind_dir / "continuum_v2_snapshot.json", rt.engine.inspect_snapshot_json());
    };

    auto apply_ctrl = [&](const std::string& type,
                          const JsonVal& payload,
                          const Sc19ControlState& next,
                          std::string& err) -> bool {
        return apply_v2_control(rt, type, payload, next, err);
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        rt.engine.sync_for_host_boundary();
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto res = publish_atomic_checkpoint_v3(
            ind_dir, meta, ckpt_seq++, SC19_SUBSTRATE_CONTINUUM_V2, SUBSTRATE_NAME_V2,
            rt.ctrl.backend, rt.seed, rt.tick(), rt.exper_events, elapsed, elapsed,
            rt.rng_sha256(), milestone, reason, rt.engine.state(),
            rt.serialize_core(), rt.serialize_morpho(), rt.morpho_meta()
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
        rt.engine.sync_for_host_boundary();
        const ContinuumV2State& s = rt.engine.state();
        const auto sum = rt.compute_state_summary();
        std::ostringstream os;
        os << std::fixed << std::setprecision(4)
           << "substrate=" << SUBSTRATE_NAME_V2
           << ",backend=" << rt.ctrl.backend
           << ",tick=" << rt.tick()
           << ",native_time=" << s.native_time
           << ",acts=" << sum.total_activations
           << ",trajs=" << sum.total_trajectories
           << ",weak_forks=" << sum.weak_speculative_trajectories
           << ",frontier=" << s.frontier.size()
           << ",nodes=" << sum.active_nodes
           << ",remaps=" << s.remaps.size()
           << ",law=" << rt.ctrl.base.active_law
           << ",freeze_mask=" << rt.ctrl.global_freeze_mask
           << ",primary=" << rt.last_primary_metric
           << ",dropped=" << tel_ring.dropped_records();
        return os.str();
    };

    poll_commands_dir_v3(ind_dir, rt.tick(), opt.no_ckpt, rt.processed_cmd_ids, rt.ctrl.base,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    while (!stop_requested) {
        if (g_sigterm_received) {
            stop_requested = true;
            stop_wants_ckpt = true;
            stop_reason = "sigterm";
            break;
        }
        if (opt.max_ticks > 0 && rt.tick() >= opt.max_ticks) {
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

        rt.step();
        ticks_executed++;
        if (!rt.finite_ok) {
            write_status_json(ind_dir, meta, "faulted", rt.tick(), false, last_ckpt_id, "non_finite_state");
            return 2;
        }

        if (!opt.no_telemetry && (rt.tick() % opt.telemetry_interval == 0)) {
            rt.engine.sync_for_host_boundary();
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            auto mm = rt.morpho_meta();
            auto sum = rt.compute_state_summary();

            TelemetryRecord rec;
            rec.wall_utc = format_utc_iso8601();
            rec.active_compute_sec = el;
            rec.wall_elapsed_sec = el;
            rec.tick = rt.tick();
            rec.experiential_events = rt.exper_events;
            rec.quiet_frac = (rt.tick() > 0) ? static_cast<double>(rt.quiet_ticks) / static_cast<double>(rt.tick()) : 0.0;
            rec.mean_act = rt.last_mean_act;
            rec.max_abs_act = rt.last_max_abs_act;
            rec.finite_ok = rt.finite_ok;
            rec.weight_norm = rt.last_weight_norm;
            rec.mod_mean = sum.mod_mean;
            rec.mod_max = sum.mod_max;
            rec.pending_cmds = count_pending_commands(ind_dir);
            rec.last_ckpt_id = last_ckpt_id;
            rec.num_nodes = static_cast<int32_t>(mm.node_count);
            rec.num_edges = static_cast<int32_t>(mm.edge_count);
            rec.mean_local_dim = mm.mean_local_dim;
            rec.effective_rank = mm.effective_rank;
            rec.num_splits = static_cast<int64_t>(mm.num_splits);
            rec.num_merges = static_cast<int64_t>(mm.num_merges);
            rec.num_prunes = static_cast<int64_t>(mm.num_prunes);
            rec.active_ops_per_tick = rt.last_step_ops;
            rec.state_bytes = rt.serialize_core().size() + rt.serialize_morpho().size();
            rec.active_law = rt.ctrl.base.active_law;
            rec.law_blend_alpha = rt.ctrl.base.law_blend_alpha;
            rec.tempo_vs_tau = rt.ctrl.base.tempo_vs_tau;
            rec.modulation_gain = rt.ctrl.base.modulation_gain;
            rec.plasticity_frozen = mm.plasticity_frozen;
            rec.morphology_frozen = mm.morphology_frozen;
            rec.primary_metric = rt.last_primary_metric;
            rec.anomaly = !rt.finite_ok || (rt.last_max_abs_act > 100.0);
            tel_ring.push(rec);

            bool should_flush = (opt.telemetry_flush_interval > 0)
                ? (tel_ring.size() >= static_cast<size_t>(opt.telemetry_flush_interval))
                : tel_ring.full();
            if (should_flush) tel_ring.flush_gzip_chunk(ind_dir);
        }

        if ((ticks_executed % 64) == 0) {
            std::string prev_cmd = rt.ctrl.base.last_control_cmd_id;
            poll_commands_dir_v3(ind_dir, rt.tick(), opt.no_ckpt, rt.processed_cmd_ids, rt.ctrl.base,
                                 stop_requested, stop_wants_ckpt, stop_reason,
                                 apply_ctrl, trigger_ckpt_cmd, inspect_fn);
            if (!opt.no_telemetry && rt.ctrl.base.last_control_cmd_id != prev_cmd) {
                rt.engine.sync_for_host_boundary();
                write_capability_manifest_v3_json(ind_dir, meta, rt.ctrl, rt.morpho_meta());
            }
            auto now_tp = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_tp - t_last_hb).count() >= 1.0) {
                write_status_json(ind_dir, meta, "running", rt.tick(), rt.finite_ok, last_ckpt_id, "");
                t_last_hb = now_tp;
            }
        }

        if (!opt.no_ckpt) {
            bool need_ckpt = false;
            if (opt.ckpt_interval_ticks > 0 && (rt.tick() % opt.ckpt_interval_ticks == 0)) need_ckpt = true;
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

    poll_commands_dir_v3(ind_dir, rt.tick(), opt.no_ckpt, rt.processed_cmd_ids, rt.ctrl.base,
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
        write_capability_manifest_v3_json(ind_dir, meta, rt.ctrl, rt.morpho_meta());
    }
    write_status_json(ind_dir, meta, "stopped", rt.tick(), rt.finite_ok, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : rt.envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    auto mm = rt.morpho_meta();
    auto sum = rt.compute_state_summary();
    const ContinuumV2State& st = rt.engine.state();

    std::cout << std::fixed << std::setprecision(6)
              << "{"
              << "\"substrate\":\"" << SUBSTRATE_NAME_V2 << "\","
              << "\"backend\":\"" << json_escape(rt.ctrl.backend) << "\","
              << "\"schema_version\":3,"
              << "\"seed\":" << rt.seed << ","
              << "\"start_tick\":" << start_tick << ","
              << "\"end_tick\":" << rt.tick() << ","
              << "\"ticks_executed\":" << ticks_executed << ","
              << "\"wall_sec\":" << wall_sec << ","
              << "\"finite_ok\":" << (rt.finite_ok ? "true" : "false") << ","
              << "\"nodes\":" << mm.node_count << ","
              << "\"active_nodes\":" << sum.active_nodes << ","
              << "\"edges\":" << mm.edge_count << ","
              << "\"remaps\":" << st.remaps.size() << ","
              << "\"total_activations\":" << sum.total_activations << ","
              << "\"total_trajectories\":" << sum.total_trajectories << ","
              << "\"weak_forks_spawned\":" << st.stats.weak_forks_spawned << ","
              << "\"frontier_overflow_dropped\":" << st.stats.frontier_overflow_dropped << ","
              << "\"cold_summaries_written\":" << st.stats.cold_summaries_written << ","
              << "\"primary_metric\":" << rt.last_primary_metric << ","
              << "\"dropped_records\":" << tel_ring.dropped_records() << ","
              << "\"final_state_sha256\":\"" << final_state_sha << "\","
              << "\"ckpt_path\":\"" << json_escape(final_ckpt.bin_path) << "\""
              << "}\n";
    return rt.finite_ok ? 0 : 2;
}

// ============================================================================
// Scratch-Isolated SC19V3 Parity Verification (Forwards --backend cpu|cuda|metal)
// ============================================================================
int run_verify_parity_v3(const std::string& exe_path, const ContinuumV2Opts& copt) {
    const VivariumOptsV2& opt = copt.base;
    std::filesystem::path base_dir = create_isolated_scratch_dir(opt.individual_dir);

    auto run_dir_a = base_dir / "uninterrupted";
    auto run_dir_b = base_dir / "split_2hop";
    auto run_dir_c = base_dir / "notel";
    auto run_dir_d = base_dir / "nockpt";
    auto run_dir_e = base_dir / "hop3";

    std::string seed_s = std::to_string(opt.seed);
    auto append_common = [&](std::vector<std::string>& args) {
        args.push_back("--backend");
        args.push_back(copt.backend);
        if (opt.variant != "default") {
            args.push_back("--variant");
            args.push_back(opt.variant);
        }
    };

    // 1. Uninterrupted t=0..2000
    std::vector<std::string> args_a = {
        "--individual-dir", run_dir_a.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000"
    };
    append_common(args_a);
    auto res_a = run_self_subprocess(exe_path, args_a);
    if (res_a.exit_code != 0) throw std::runtime_error("Uninterrupted run failed: " + res_a.stdout_text);

    // 2. Split OS processes: B1 (0..1000) -> SC19V3 ckpt -> B2 (1000..2000)
    std::vector<std::string> args_b1 = {
        "--individual-dir", run_dir_b.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "1000"
    };
    append_common(args_b1);
    auto res_b1 = run_self_subprocess(exe_path, args_b1);
    if (res_b1.exit_code != 0) throw std::runtime_error("Split B1 failed: " + res_b1.stdout_text);
    auto ckpt_1000 = find_ckpt_for_tick(run_dir_b, 1000);

    std::vector<std::string> args_b2 = {
        "--individual-dir", run_dir_b.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000",
        "--resume-ckpt", ckpt_1000.string()
    };
    append_common(args_b2);
    auto res_b2 = run_self_subprocess(exe_path, args_b2);
    if (res_b2.exit_code != 0) throw std::runtime_error("Split B2 failed: " + res_b2.stdout_text);

    std::string sha_bin_a = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_a, 2000));
    std::string sha_bin_b = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_b, 2000));
    auto tel_a = strip_nondet_telemetry_chunks(run_dir_a);
    auto tel_b = strip_nondet_telemetry_chunks(run_dir_b);
    bool parity_2hop = (sha_bin_a == sha_bin_b) && (tel_a == tel_b) && !tel_a.empty();

    // 3. Observer neutrality: --no-telemetry
    std::vector<std::string> args_c = {
        "--individual-dir", run_dir_c.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000", "--no-telemetry"
    };
    append_common(args_c);
    auto res_c = run_self_subprocess(exe_path, args_c);
    if (res_c.exit_code != 0) throw std::runtime_error("--no-telemetry failed: " + res_c.stdout_text);
    std::string sha_bin_c = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_c, 2000));
    bool neutral_tel = (sha_bin_a == sha_bin_c) &&
                       !std::filesystem::exists(run_dir_c / "telemetry.jsonl") &&
                       !std::filesystem::exists(run_dir_c / "telemetry_chunks") &&
                       !std::filesystem::exists(run_dir_c / "telemetry_summary.json");

    // 4. Observer neutrality: --no-ckpt
    std::vector<std::string> args_d = {
        "--individual-dir", run_dir_d.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000", "--no-ckpt"
    };
    append_common(args_d);
    auto res_d = run_self_subprocess(exe_path, args_d);
    if (res_d.exit_code != 0) throw std::runtime_error("--no-ckpt failed: " + res_d.stdout_text);
    std::string sha_bin_d = JsonParser(res_d.stdout_text).parse().get_str("final_state_sha256");
    auto tel_d = strip_nondet_telemetry_chunks(run_dir_d);
    bool neutral_ckpt = (sha_bin_a == sha_bin_d) && (tel_a == tel_d) &&
                        !std::filesystem::exists(run_dir_d / "checkpoints");

    // 5. 3-hop save/restore (0..500 -> 500..1000 -> 1000..1500 -> 1500..2000)
    for (int hop = 0; hop < 4; ++hop) {
        int target = (hop + 1) * 500;
        std::vector<std::string> args = {
            "--individual-dir", run_dir_e.string(), "--seed", seed_s, "--mode", "run",
            "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", std::to_string(target)
        };
        append_common(args);
        if (hop > 0) {
            args.push_back("--resume-ckpt");
            args.push_back(find_ckpt_for_tick(run_dir_e, hop * 500).string());
        }
        auto rh = run_self_subprocess(exe_path, args);
        if (rh.exit_code != 0) throw std::runtime_error("3-hop failed at hop " + std::to_string(hop));
    }
    std::string sha_bin_e = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_e, 2000));
    auto tel_e = strip_nondet_telemetry_chunks(run_dir_e);
    bool parity_3hop = (sha_bin_a == sha_bin_e) && (tel_a == tel_e);

    bool all_pass = parity_2hop && neutral_tel && neutral_ckpt && parity_3hop;
    std::cout << "{"
              << "\"scratch_dir\":\"" << json_escape(base_dir.string()) << "\","
              << "\"substrate\":\"" << SUBSTRATE_NAME_V2 << "\","
              << "\"backend\":\"" << json_escape(copt.backend) << "\","
              << "\"parity_2hop_pass\":" << (parity_2hop ? "true" : "false") << ","
              << "\"telemetry_rows_checked\":" << tel_a.size() << ","
              << "\"neutral_no_telemetry_pass\":" << (neutral_tel ? "true" : "false") << ","
              << "\"neutral_no_ckpt_pass\":" << (neutral_ckpt ? "true" : "false") << ","
              << "\"parity_3hop_pass\":" << (parity_3hop ? "true" : "false") << ","
              << "\"ckpt_sha256_uninterrupted\":\"" << sha_bin_a << "\","
              << "\"ckpt_sha256_2hop\":\"" << sha_bin_b << "\","
              << "\"ckpt_sha256_notel\":\"" << sha_bin_c << "\","
              << "\"ckpt_sha256_3hop\":\"" << sha_bin_e << "\","
              << "\"all_pass\":" << (all_pass ? "true" : "false")
              << "}\n";
    return all_pass ? 0 : 1;
}

// ============================================================================
// Scratch-Isolated SC19V3 Recovery, Granular Control & Migration Verification
// ============================================================================
int run_test_recovery_v3(const std::string& exe_path, const ContinuumV2Opts& copt) {
    const VivariumOptsV2& opt = copt.base;
    std::filesystem::path base_dir = create_isolated_scratch_dir(opt.individual_dir);

    auto seed_dir = base_dir / "valid_seed";
    std::string seed_s = std::to_string(opt.seed);
    auto r0 = run_self_subprocess(exe_path, {
        "--individual-dir", seed_dir.string(), "--seed", seed_s, "--backend", copt.backend,
        "--mode", "run", "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "200"
    });
    if (r0.exit_code != 0) throw std::runtime_error("Initial valid SC19V3 ckpt failed: " + r0.stdout_text);
    std::string unsteered_sha = JsonParser(r0.stdout_text).parse().get_str("final_state_sha256");
    auto valid_bin = find_ckpt_for_tick(seed_dir, 200);
    auto valid_man = manifest_path_for_bin(valid_bin);
    auto raw_valid = read_file_bytes(valid_bin);
    auto raw_man = read_file_string(valid_man);

    auto check_rejected = [&](const std::string& name, const std::vector<uint8_t>& bytes, bool update_man_sha) {
        auto rec_dir = base_dir / ("rec_" + name);
        std::filesystem::create_directories(rec_dir);
        auto p = rec_dir / "test_ckpt.bin";
        atomic_write_bytes(p, bytes.data(), bytes.size());
        if (update_man_sha) {
            std::string new_sha = Sha256::hash_hex(bytes.data(), bytes.size());
            std::ostringstream ms;
            ms << "{\"schema_version\":\"3.0\",\"envelope_format\":\"SC19V3\",\"ckpt_id\":\"test_ckpt\",\"seq\":1,\"tick\":200,"
               << "\"bin_filename\":\"test_ckpt.bin\",\"bin_sha256\":\"" << new_sha << "\","
               << "\"bin_bytes\":" << bytes.size() << "}\n";
            atomic_write_string(manifest_path_for_bin(p), ms.str());
        } else {
            atomic_write_string(manifest_path_for_bin(p), raw_man);
        }
        auto res = run_self_subprocess(exe_path, {
            "--individual-dir", rec_dir.string(), "--backend", copt.backend,
            "--mode", "run", "--resume-ckpt", p.string(), "--add-ticks", "10"
        });
        JsonVal stj = JsonParser(read_file_string(rec_dir / "status.json")).parse();
        return (res.exit_code != 0) && (stj.get_str("state") == "faulted");
    };

    auto b_corrupt = raw_valid;
    if (b_corrupt.size() > sizeof(Sc19V3Header) + 2) b_corrupt[sizeof(Sc19V3Header) + 1] ^= 0xFFu;
    bool reject_corrupt_man = check_rejected("corrupt_man", b_corrupt, false);
    bool reject_corrupt_env = check_rejected("corrupt_env", b_corrupt, true);

    auto b_morpho = raw_valid;
    b_morpho[b_morpho.size() - 1] ^= 0x5Au;
    bool reject_corrupt_morpho = check_rejected("corrupt_morpho", b_morpho, true);

    auto b_magic = raw_valid;
    b_magic[0] = 'X';
    bool reject_magic = check_rejected("bad_magic", b_magic, true);

    auto b_trunc = raw_valid;
    b_trunc.resize(b_trunc.size() - 13);
    bool reject_trunc = check_rejected("truncated", b_trunc, true);

    auto b_ver = raw_valid;
    uint32_t bad_v = 999;
    std::memcpy(b_ver.data() + offsetof(Sc19V3Header, schema_version), &bad_v, sizeof(bad_v));
    bool reject_schema = check_rejected("bad_schema", b_ver, true);

    auto b_sub = raw_valid;
    uint32_t bad_sub = SC19_SUBSTRATE_HYBRID;
    std::memcpy(b_sub.data() + offsetof(Sc19V3Header, substrate_id), &bad_sub, sizeof(bad_sub));
    bool reject_substrate = check_rejected("bad_sub", b_sub, true);

    // Granular v2 controls test (all 5 new controls + existing v2 controls)
    auto cmd_dir_test = base_dir / "cmd_test";
    std::filesystem::create_directories(cmd_dir_test / "commands");
    std::string now_iso = format_utc_iso8601();
    auto write_cmd = [&](const std::string& fname, const std::string& json_body) {
        atomic_write_string(cmd_dir_test / "commands" / fname, json_body);
    };
    write_cmd("000001_c1.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-law\",\"seq\":1,\"type\":\"set_law\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{\"law\":\"geom_flow\"}}");
    write_cmd("000002_c2.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-cad\",\"seq\":2,\"type\":\"set_region_cadence\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{\"region_id\":0,\"cadence_rate\":2.5,\"omega_phase\":1.8}}");
    write_cmd("000003_c3.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-hist\",\"seq\":3,\"type\":\"set_history_influence\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{\"history_influence\":1.4,\"k_deref_trajectories\":6}}");
    write_cmd("000004_c4.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-br\",\"seq\":4,\"type\":\"set_branch_budget\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{\"branch_budget_scale\":1.5,\"max_weak_forks_per_traj\":4}}");
    write_cmd("000005_c5.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-td\",\"seq\":5,\"type\":\"set_temporal_decay\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{\"temporal_decay_tau\":32.0,\"depth_lambda\":6.0}}");
    write_cmd("000006_c6.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-fm\",\"seq\":6,\"type\":\"set_freeze_mask\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{\"flags\":[\"geometry\",\"dim_expansion\"],\"mode\":\"set\"}}");
    write_cmd("000007_c7.cmd.json", "{\"schema_version\":\"2.0\",\"cmd_id\":\"c-insp\",\"seq\":7,\"type\":\"inspect_summary\",\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{}}");

    auto r_cmd = run_self_subprocess(exe_path, {
        "--individual-dir", cmd_dir_test.string(), "--seed", seed_s, "--backend", copt.backend,
        "--mode", "run", "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "200"
    });
    if (r_cmd.exit_code != 0) throw std::runtime_error("Granular command test failed: " + r_cmd.stdout_text);
    std::string steered_sha = JsonParser(r_cmd.stdout_text).parse().get_str("final_state_sha256");
    bool ctrl_changed_state = (!steered_sha.empty() && steered_sha != unsteered_sha);

    auto ack_status = [&](const std::filesystem::path& d, const std::string& cid) {
        return JsonParser(read_file_string(d / "acks" / (cid + ".ack.json"))).parse().get_str("status");
    };
    bool ok_cmds =
        (ack_status(cmd_dir_test, "c-law") == "applied") &&
        (ack_status(cmd_dir_test, "c-cad") == "applied") &&
        (ack_status(cmd_dir_test, "c-hist") == "applied") &&
        (ack_status(cmd_dir_test, "c-br") == "applied") &&
        (ack_status(cmd_dir_test, "c-td") == "applied") &&
        (ack_status(cmd_dir_test, "c-fm") == "applied") &&
        (ack_status(cmd_dir_test, "c-insp") == "applied");

    // In-process SC19V3 migration check (larger ResourceBudget + repartitioned segments)
    Sc19V3Unwrapped unwrapped = unwrap_sc19_v3_checkpoint(raw_valid, SC19_SUBSTRATE_CONTINUUM_V2);
    ContinuumV2Runtime orig_rt, mig_rt;
    orig_rt.deserialize_from_v3(unwrapped, nullptr, nullptr, copt.backend);

    MigrationOptionsV3 upg_opts;
    upg_opts.apply_target_budget = true;
    upg_opts.target_budget = orig_rt.engine.state().budget;
    upg_opts.target_budget.max_node_pages *= 2;
    upg_opts.target_budget.max_act_pages *= 2;
    upg_opts.repartition_segments = true;
    upg_opts.target_segment_count = 24;

    MigrationReportV3 mig_rep;
    mig_rt.deserialize_from_v3(unwrapped, &upg_opts, &mig_rep, copt.backend);

    // Also verify pure ContinuumV2State standalone SC19V3 wrap + migrate_and_restore_v3
    ByteWriter pure_core_w, pure_morpho_w;
    serialize_continuum_v3_core(orig_rt.engine.state(), pure_core_w);
    serialize_continuum_v3_morpho(orig_rt.engine.state(), pure_morpho_w);
    std::vector<uint8_t> pure_raw = wrap_sc19_v3_checkpoint(
        orig_rt.engine.state(), pure_core_w.buf, pure_morpho_w.buf, orig_rt.morpho_meta(),
        SC19_SUBSTRATE_CONTINUUM_V2, static_cast<uint64_t>(std::max<int64_t>(0, orig_rt.tick())));
    ContinuumV2State pure_mig_st;
    MigrationReportV3 pure_rep;
    migrate_and_restore_v3(pure_raw, pure_mig_st, upg_opts, &pure_rep, SC19_SUBSTRATE_CONTINUUM_V2);

    const ContinuumV2State& orig_st = orig_rt.engine.state();
    const ContinuumV2State& mig_st = mig_rt.engine.state();
    bool ok_migration =
        mig_rep.budget_expanded &&
        mig_rep.segments_repartitioned &&
        mig_rep.id_maps_verified &&
        pure_rep.budget_expanded &&
        pure_rep.segments_repartitioned &&
        pure_rep.id_maps_verified &&
        (mig_st.active_segment_count == 24) &&
        (pure_mig_st.active_segment_count == 24) &&
        (mig_st.next_host_logical_id == orig_st.next_host_logical_id) &&
        (mig_st.next_device_logical_id == orig_st.next_device_logical_id) &&
        (mig_st.quiet_cursor == orig_st.quiet_cursor) &&
        (mig_st.node_pages.size() == orig_st.node_pages.size()) &&
        (mig_st.remaps.size() == orig_st.remaps.size()) &&
        (mig_st.node_pages[0].logical_id[0] == orig_st.node_pages[0].logical_id[0]) &&
        (mig_st.node_pages[0].generation[0] == orig_st.node_pages[0].generation[0]) &&
        (mig_st.act_pages[0].orig_node_logical_id[0] == orig_st.act_pages[0].orig_node_logical_id[0]);

    // Non-mutating SC19V2 -> SC19V3 import verification (Review 3 P1)
    bool ok_v2_import = false;
    {
        so19::continuum::ContinuumState v1_src{};
        v1_src.tick = 42;
        v1_src.phys_time = 42.5;
        v1_src.geom_version = 2;
        v1_src.law_version = 3;
        v1_src.rng.reseed(77777ULL);
        v1_src.regions[0].region_id = 0;
        v1_src.regions[0].omega = 0.75f;
        v1_src.regions[0].tau_sens = 1.4f;
        v1_src.regions[0].law_mix = {0.5f, 0.2f, 0.1f, 0.1f, 0.1f};
        v1_src.nodes[0].node_id = 0;
        v1_src.nodes[0].status = so19::continuum::NodeStatus::ACTIVE;
        v1_src.nodes[0].maturity = 0.85f;
        v1_src.nodes[0].meta_tag = 0.42f;
        v1_src.nodes[0].fatigue = 0.15f;
        v1_src.nodes[0].embed[0] = 0.6f;
        v1_src.nodes[0].w_x[0] = 0.9f;
        v1_src.nodes[0].y_proto[0] = 0.7f;
        v1_src.act_slab[0].act_id = 100;
        v1_src.act_slab[0].traj_id = 50;
        v1_src.act_slab[0].node_id = 0;
        v1_src.act_slab[0].provenance = so19::continuum::Provenance::OBSERVED;
        v1_src.act_slab[0].has_input = true;
        v1_src.act_slab[0].has_outcome = true;
        v1_src.act_slab[0].y_outcome[0] = 0.88f;
        v1_src.act_slab[0].m_snap[0] = 0.33f;
        v1_src.act_slab[0].h_carry[0] = 0.55f;
        v1_src.trajectories[0].traj_id = 50;
        v1_src.trajectories[0].root_act_id = 100;
        v1_src.trajectories[0].head_act_id = 100;
        v1_src.trajectories[0].status = so19::continuum::TrajectoryStatus::ACTIVE;
        v1_src.trajectories[0].length = 1;
        v1_src.slow_manifold.maturity = 0.66f;
        v1_src.organs[0].attached = true;
        v1_src.organs[0].trust_weight = 0.81f;

        ByteWriter c1w, m1w;
        so19::continuum::serialize_continuum_core(v1_src, c1w);
        so19::continuum::serialize_continuum_morpho(v1_src, m1w);
        Sc19MorphologyMeta meta1{};
        meta1.node_count = 1;
        std::vector<uint8_t> env1 = wrap_sc19_envelope(SC19_SUBSTRATE_CONTINUUM, c1w.buf, m1w.buf, meta1);
        auto v2_file = base_dir / "v2_source.bin";
        atomic_write_bytes(v2_file, env1.data(), env1.size());
        std::string v2_sha_before = Sha256::hash_file_hex(v2_file);

        ContinuumV2State imported_v3{};
        V2ImportReport imp_rep{};
        import_sc19_v2_to_v3(v2_file.string(), imported_v3, imp_rep);
        std::string v2_sha_after = Sha256::hash_file_hex(v2_file);

        auto imp_run_dir = base_dir / "imported_v3_run";
        auto r_imp = run_self_subprocess(exe_path, {
            "--individual-dir", imp_run_dir.string(), "--backend", copt.backend,
            "--mode", "run", "--import-v2-ckpt", v2_file.string(), "--add-ticks", "10"
        });
        std::string v2_sha_after_cli = Sha256::hash_file_hex(v2_file);

        ok_v2_import =
            (v2_sha_before == v2_sha_after) &&
            (v2_sha_before == v2_sha_after_cli) &&
            imp_rep.envelope_sha256_verified &&
            imp_rep.id_maps_verified &&
            (imp_rep.nodes_imported == 1) &&
            (imp_rep.activations_imported == 1) &&
            (imp_rep.trajectories_imported == 1) &&
            (imp_rep.default_cadence_rate == 1.0f) &&
            (imported_v3.regions[0].omega_phase == 0.75f) &&
            (imported_v3.regions[0].cadence_rate == 1.0f) &&
            (imported_v3.next_host_logical_id > imp_rep.max_imported_logical_id) &&
            (imported_v3.next_device_logical_id > imp_rep.max_imported_logical_id) &&
            (r_imp.exit_code == 0);
    }

    bool all_pass = reject_corrupt_man && reject_corrupt_env && reject_corrupt_morpho &&
                    reject_magic && reject_trunc && reject_schema && reject_substrate &&
                    ok_cmds && ctrl_changed_state && ok_migration && ok_v2_import;

    std::cout << "{"
              << "\"scratch_dir\":\"" << json_escape(base_dir.string()) << "\","
              << "\"substrate\":\"" << SUBSTRATE_NAME_V2 << "\","
              << "\"backend\":\"" << json_escape(copt.backend) << "\","
              << "\"reject_corrupt_manifest_pass\":" << (reject_corrupt_man ? "true" : "false") << ","
              << "\"reject_corrupt_envelope_pass\":" << (reject_corrupt_env ? "true" : "false") << ","
              << "\"reject_corrupt_morpho_pass\":" << (reject_corrupt_morpho ? "true" : "false") << ","
              << "\"reject_magic_pass\":" << (reject_magic ? "true" : "false") << ","
              << "\"reject_truncated_pass\":" << (reject_trunc ? "true" : "false") << ","
              << "\"reject_schema_pass\":" << (reject_schema ? "true" : "false") << ","
              << "\"reject_substrate_pass\":" << (reject_substrate ? "true" : "false") << ","
              << "\"granular_controls_pass\":" << (ok_cmds ? "true" : "false") << ","
              << "\"control_changed_state_pass\":" << (ctrl_changed_state ? "true" : "false") << ","
              << "\"sc19v3_migration_pass\":" << (ok_migration ? "true" : "false") << ","
              << "\"sc19v2_to_v3_import_pass\":" << (ok_v2_import ? "true" : "false") << ","
              << "\"all_pass\":" << (all_pass ? "true" : "false")
              << "}\n";
    return all_pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        ContinuumV2Opts copt = parse_continuum_v2_args(argc, argv);
        const VivariumOptsV2& opt = copt.base;
        if (opt.mode == "run") {
            return run_runtime_v2(copt);
        } else if (opt.mode == "qualify") {
            ContinuumV2Opts qopt = copt;
            if (qopt.base.max_ticks <= 0 && qopt.base.add_ticks <= 0 && qopt.base.max_wall_sec <= 0.0) {
                qopt.base.max_ticks = 6000;
            }
            if (qopt.base.individual_dir.empty()) {
                qopt.base.individual_dir = create_isolated_scratch_dir("").string();
            }
            return run_runtime_v2(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_v3(argv[0], copt);
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_v3(argv[0], copt);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
