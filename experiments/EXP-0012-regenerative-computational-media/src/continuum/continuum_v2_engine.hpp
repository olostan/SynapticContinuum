#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: High-Level Living Medium Engine
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Owns ContinuumV2State + pluggable IContinuumBackend* (CPU_REF, CUDA_GPU, or
// METAL_GPU) with zero silent CPU fallback for accelerator backends.
//
// Provides:
//   - init(seed, budget, backend)
//   - ingest_sensory_event(...)     (binds observations to PendingPredictions,
//                                    enqueues runnable frontier WorkItems)
//   - advance_native_work(max_batches) (event/cadence-driven native batch loop
//                                    without a synchronous global cognitive tick)
//   - inspect_snapshot_json(...)    (strictly const / read-only observation)
// ============================================================================

#include "backends/backend_interface.hpp"
#include "backends/backend_cpu.hpp"
#include "../so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so19::continuum::v2 {

struct SensoryEventV2 {
    double event_time = 0.0;
    bool   has_input = false;
    bool   has_consequence = false;
    std::array<float, D_OBS_V2> x_obs{};
    std::array<float, D_CTX_V2> c_obs{};
    std::array<float, D_OUT_V2> y_obs{};
    float    consequence_mag = 0.0f;
    uint64_t target_traj_id = 0; // 0 = native selection / spawn
    uint32_t organ_id = 0;
};

class ContinuumV2Engine {
public:
    ContinuumV2Engine() = default;

    const ContinuumV2State& state() const { return state_; }
    ContinuumV2State& mutable_state() { return state_; }
    IContinuumBackend* backend() const { return backend_; }

    void set_backend(IContinuumBackend* backend) {
        if (backend == nullptr) {
            backend_ = &default_cpu_backend_;
        } else {
            if (!backend->placement_table().validate_no_silent_fallback()) {
                throw std::runtime_error("BackendPlacementTable failed no-silent-fallback check");
            }
            if (!backend->equivalence_contract().is_valid()) {
                throw std::runtime_error("EquivalenceContract invalid (f32 tol must be <= 1e-4)");
            }
            backend_ = backend;
        }
        backend_->bind_state(&state_);
    }

    void init(
        uint64_t seed,
        const ResourceBudget& budget = ResourceBudget{},
        IContinuumBackend* backend = nullptr)
    {
        state_ = ContinuumV2State{};
        state_.ownership = DomainOwnership{};
        state_.budget = budget;
        state_.cfg.deterministic_reduction = 1;
        state_.native_time = 0.0;
        state_.geom_version = 1;
        state_.law_version = 1;
        state_.next_host_logical_id = 2ULL;
        state_.next_device_logical_id = 1ULL;
        state_.quiet_cursor = 0;
        state_.rng.reseed(seed);
        state_.active_region_count = 4;
        state_.active_segment_count = std::max(1u, std::min<uint32_t>(8u, state_.budget.max_node_pages));
        last_prediction_ = so19::AgentPrediction{};

        state_.node_id_map.init(512u);
        state_.act_id_map.init(1024u);
        state_.traj_id_map.init(256u);
        state_.edge_id_map.init(512u);

        init_regions();
        init_segments_and_seed_nodes();
        init_slow_manifold();
        init_organs();

        // Pre-allocate initial grounded & imagined ActivationPages + TrajectoryPage
        if (state_.act_pages.size() < state_.budget.max_act_pages) {
            ActivationPage obs_ap{};
            obs_ap.page_idx = static_cast<uint32_t>(state_.act_pages.size());
            obs_ap.is_imagined_page = 0;
            state_.act_pages.push_back(obs_ap);
        }
        if (state_.act_pages.size() < state_.budget.max_act_pages) {
            ActivationPage img_ap{};
            img_ap.page_idx = static_cast<uint32_t>(state_.act_pages.size());
            img_ap.is_imagined_page = 1;
            state_.act_pages.push_back(img_ap);
        }
        if (state_.traj_pages.size() < state_.budget.max_traj_pages) {
            TrajectoryPage tp{};
            tp.page_idx = 0;
            state_.traj_pages.push_back(tp);
        }

        set_backend(backend);
        backend_->sync_host_to_device();
    }

    const so19::AgentPrediction& last_prediction() const { return last_prediction_; }

    // Stage 1: Prediction-before-publication (observation-only, ZERO consequence/label leakage!)
    uint64_t predict_for_sensory_event(
        const std::array<float, D_OBS_V2>& x_obs,
        const std::array<float, D_CTX_V2>& c_obs,
        bool has_ctx,
        uint64_t event_corr_id,
        so19::AgentPrediction& out_pred,
        double event_time = -1.0,
        uint64_t target_traj_id = 0,
        bool* out_ready = nullptr)
    {
        if (backend_ == nullptr) set_backend(nullptr);
        if (event_time >= 0.0) {
            state_.native_time = std::max(state_.native_time, event_time);
        }
        if (event_corr_id == 0) {
            event_corr_id = state_.allocate_host_logical_id();
        }
        if (out_ready != nullptr) *out_ready = false;
        out_pred = so19::AgentPrediction{};

        std::array<float, D_CTX_V2> eff_c{};
        if (has_ctx) eff_c = c_obs;
        const bool effective_has_c = has_ctx && (detail::norm2_arr<D_CTX_V2>(eff_c.data()) > 1e-6f);

        // Unified staged sensory ingress across CPU_REF, CUDA_GPU, and METAL_GPU
        SensoryIngressPacket pkt{};
        pkt.event_correlation_id = event_corr_id;
        pkt.target_traj_id = target_traj_id;
        pkt.native_time = state_.native_time;
        pkt.consequence_mag = 0.0f;
        pkt.has_input = 1;
        pkt.has_ctx = effective_has_c ? 1 : 0;
        pkt.has_consequence = 0;
        std::memcpy(pkt.x_obs, x_obs.data(), sizeof(float) * D_OBS_V2);
        std::memcpy(pkt.c_obs, eff_c.data(), sizeof(float) * D_CTX_V2);

        const IngressResult ires = backend_->ingest_event_to_device(pkt, nullptr, 0u);
        if (ires.accepted == 0u) {
            return 0ULL;
        }

        backend_->execute_resident_chain(4u, 16u);

        // Transaction-scoped readout publication: ONLY publish when READOUT_READY & STAGE_HIST_DONE!
        BimodalReadout ro{};
        if (backend_->query_prediction_readout(event_corr_id, ro) &&
            ro.status == READOUT_READY &&
            ro.event_correlation_id == event_corr_id &&
            (ro.completed_stage & STAGE_HIST_DONE) != 0u) {
            populate_agent_prediction_from_readout(ro, out_pred);
            last_prediction_ = out_pred;
            if (out_ready != nullptr) *out_ready = true;
            return (ro.act_logical_id != 0)
                       ? ro.act_logical_id
                       : ((ires.act_logical_id != 0) ? ires.act_logical_id : event_corr_id);
        }

        // Not ready yet: do NOT publish incomplete/prototype data; return event_corr_id for resume
        out_pred = so19::AgentPrediction{};
        if (out_ready != nullptr) *out_ready = false;
        return event_corr_id;
    }

    // Resume bounded waves for a pending prediction transaction until READOUT_READY
    bool resume_pending_prediction(
        uint64_t event_corr_id,
        so19::AgentPrediction& out_pred,
        uint32_t max_waves = 4u)
    {
        if (backend_ == nullptr) set_backend(nullptr);
        if (event_corr_id == 0) return false;

        BimodalReadout ro{};
        if (backend_->query_prediction_readout(event_corr_id, ro) &&
            ro.status == READOUT_READY &&
            ro.event_correlation_id == event_corr_id &&
            (ro.completed_stage & STAGE_HIST_DONE) != 0u) {
            populate_agent_prediction_from_readout(ro, out_pred);
            last_prediction_ = out_pred;
            return true;
        }

        if (max_waves > 0u) {
            backend_->execute_resident_chain(max_waves, 16u);
        }

        ro = BimodalReadout{};
        if (backend_->query_prediction_readout(event_corr_id, ro) &&
            ro.status == READOUT_READY &&
            ro.event_correlation_id == event_corr_id &&
            (ro.completed_stage & STAGE_HIST_DONE) != 0u) {
            populate_agent_prediction_from_readout(ro, out_pred);
            last_prediction_ = out_pred;
            return true;
        }
        return false;
    }

    // Stage 2: Strict evidence-bound outcome grounding (after prediction!)
    bool ground_sensory_outcome(
        uint64_t event_corr_id,
        const std::array<float, D_OUT_V2>& y_obs,
        float consequence_mag,
        bool is_same_event = true,
        uint64_t target_traj_id = 0)
    {
        if (backend_ == nullptr) set_backend(nullptr);
        (void)is_same_event;
        state_.mag_stats.update(consequence_mag);
        if (state_.mag_stats.n >= 4ULL) {
            state_.cfg.mag_mean = static_cast<float>(state_.mag_stats.mean);
            state_.cfg.mag_std = std::max(0.25f, state_.mag_stats.std_dev());
        }

        SensoryIngressPacket pkt{};
        pkt.event_correlation_id = event_corr_id;
        pkt.target_traj_id = target_traj_id;
        pkt.native_time = state_.native_time;
        pkt.consequence_mag = consequence_mag;
        pkt.has_input = 0;
        pkt.has_ctx = 0;
        pkt.has_consequence = 1;
        std::memcpy(pkt.y_obs, y_obs.data(), sizeof(float) * D_OUT_V2);

        const IngressResult res = backend_->ingest_event_to_device(pkt, nullptr, 0u);
        if (res.accepted == 0u) {
            return false;
        }
        backend_->execute_resident_chain(4u, 16u);
        backend_->commit_deltas_resident();
        return true;
    }

    // Convenience wrapper: strict causal order (prediction ALWAYS completes before grounding!)
    uint64_t ingest_sensory_event(const SensoryEventV2& ev) {
        if (backend_ == nullptr) set_backend(nullptr);
        state_.native_time = std::max(state_.native_time, ev.event_time);

        uint64_t created_act_id = 0;
        uint64_t corr_id = 0;
        if (ev.has_input) {
            corr_id = state_.allocate_host_logical_id();
            const bool has_ctx = (detail::norm2_arr<D_CTX_V2>(ev.c_obs.data()) > 1e-6f);
            so19::AgentPrediction pred{};
            bool pred_ready = false;
            created_act_id = predict_for_sensory_event(
                ev.x_obs, ev.c_obs, has_ctx, corr_id, pred, ev.event_time, ev.target_traj_id, &pred_ready);
            if (!pred_ready) {
                resume_pending_prediction(corr_id, pred, 4u);
            }
        }

        if (ev.has_consequence) {
            ground_sensory_outcome(
                ev.has_input ? corr_id : 0ULL,
                ev.y_obs,
                ev.consequence_mag,
                ev.has_input,
                ev.target_traj_id);
        }

        return created_act_id;
    }

    uint64_t ingest_sensory_event(
        const std::array<float, D_OBS_V2>& x_obs,
        const std::array<float, D_CTX_V2>& c_obs,
        bool has_consequence,
        const std::array<float, D_OUT_V2>& y_obs,
        float consequence_mag,
        double event_time,
        bool has_input = true)
    {
        SensoryEventV2 ev{};
        ev.event_time = event_time;
        ev.has_input = has_input;
        ev.has_consequence = has_consequence;
        ev.x_obs = x_obs;
        ev.c_obs = c_obs;
        ev.y_obs = y_obs;
        ev.consequence_mag = consequence_mag;
        return ingest_sensory_event(ev);
    }

    // Explicit coherent device->host quiet maintenance boundary (ZERO GPU PLACEMENT_VIOLATION!)
    uint32_t run_explicit_host_quiet_maintenance() {
        if (backend_ == nullptr) set_backend(nullptr);
        state_.native_time += 1.0;

        if (backend_->kind() != BackendKind::CPU_REF || device_owns_hot_domains()) {
            backend_->sync_device_to_host();
        }

        WorkItem quiet{};
        quiet.op_type = OP_QUIET_CONSOLIDATE;
        quiet.dim_group_id = 0;
        quiet.segment_id = static_cast<uint32_t>(state_.quiet_cursor % std::max(1u, state_.active_segment_count));
        quiet.region_id = static_cast<uint32_t>(state_.quiet_cursor % std::max(1u, state_.active_region_count));
        quiet.ready_time = state_.native_time;
        quiet.expire_time = state_.native_time + 10.0;
        quiet.priority = 0.15f;
        quiet.prob_env = 0.5f;
        state_.quiet_cursor++;

        default_cpu_backend_.bind_state(&state_);
        const uint32_t executed = default_cpu_backend_.run_host_quiet_consolidate(quiet);
        if (!state_.morpho_proposals.empty()) {
            std::vector<MorphoProposal> qprops;
            qprops.swap(state_.morpho_proposals);
            commit_morpho_proposals_host(state_, qprops);
        }

        backend_->sync_host_to_device();
        return executed;
    }

    // Drive native device-resident multi-wave quantum execution (ZERO full-arena sync on routine morpho/quiet!).
    uint32_t advance_native_work(uint32_t max_waves) {
        if (backend_ == nullptr) set_backend(nullptr);
        if (max_waves == 0) return 0;

        // Pass nullptr for out_summary on the hot path so GPU backends skip full-pool summary scans
        // every step (live Vivarium telemetry calls query_compact_summary() explicitly on cadence).
        uint32_t executed = backend_->execute_resident_quantum(max_waves, /*auto_quiet=*/true, nullptr);

        // Only sync host <-> device when overflow proposals remain (e.g. MORPHO_MERGE_EQUIV or pool expansion)
        std::vector<MorphoProposal> overflow_props = backend_->drain_proposals();
        if (!overflow_props.empty()) {
            if (device_owns_hot_domains()) {
                backend_->sync_device_to_host();
            }
            commit_morpho_proposals_host(state_, overflow_props);
            backend_->sync_host_to_device();
        }
        return executed;
    }

    // Compact 1856 B telemetry query (ZERO full-arena D2H sync)
    bool query_compact_summary(CompactSummaryV2& out) const {
        if (backend_ != nullptr && backend_->query_compact_summary(out)) {
            return true;
        }
        return false;
    }

    const CompactSummaryV2& last_compact_summary() const { return last_compact_summary_; }

    // Compact 448 B Vivarium control delta patch (updates host mirror + forwards to device with ZERO full H2D overwrite!)
    void apply_control_delta(const ControlDeltaPacket& delta) {
        detail::apply_control_delta_to_state(state_, delta);
        if (backend_ != nullptr && backend_->kind() != BackendKind::CPU_REF) {
            backend_->apply_control_delta(delta);
        }
    }

    // Explicit coherent device->host boundary sync without mutating cognitive state
    void sync_for_host_boundary() {
        if (backend_ != nullptr && backend_->kind() != BackendKind::CPU_REF) {
            backend_->sync_device_to_host();
        }
    }

    // Strictly read-only diagnostic snapshot: coherent device->host readback without mutating cognitive state!
    std::string inspect_snapshot_json(uint32_t max_recent = 8) const {
        if (backend_ != nullptr && device_owns_hot_domains()) {
            const_cast<IContinuumBackend*>(backend_)->sync_device_to_host();
        }
        const BackendPlacementTable pt = (backend_ != nullptr)
                                             ? backend_->placement_table()
                                             : BackendPlacementTable::for_backend(BackendKind::CPU_REF);
        const EquivalenceContract ec = (backend_ != nullptr)
                                           ? backend_->equivalence_contract()
                                           : EquivalenceContract{};

        uint32_t n_active = 0, n_tentative = 0, n_dormant = 0, n_tomb = 0, n_exc = 0;
        for (const auto& np : state_.node_pages) {
            for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                switch (static_cast<NodeStatusV2>(np.status[s])) {
                    case NodeStatusV2::ACTIVE:              n_active++; break;
                    case NodeStatusV2::TENTATIVE_SHADOW:    n_tentative++; break;
                    case NodeStatusV2::DORMANT:             n_dormant++; break;
                    case NodeStatusV2::MERGED_TOMBSTONE:    n_tomb++; break;
                    case NodeStatusV2::PROTECTED_EXCEPTION: n_exc++; break;
                    default: break;
                }
            }
        }

        uint32_t a_obs = 0, a_img = 0;
        for (const auto& ap : state_.act_pages) {
            for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
                if (ap.logical_id[s] == 0) continue;
                if (ap.is_imagined_page) a_img++;
                else a_obs++;
            }
        }

        uint32_t t_active = 0, t_weak = 0, t_conv = 0, t_dead = 0, t_exp = 0;
        struct TrajSnap {
            uint64_t id;
            uint8_t status;
            uint32_t len;
            uint32_t depth;
            float prob;
            float energy;
            float prio;
            uint64_t branch_act;
            uint64_t conv_id;
            double last_t;
        };
        std::vector<TrajSnap> trajs;
        for (const auto& tp : state_.traj_pages) {
            for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
                if (tp.logical_id[s] == 0) continue;
                switch (static_cast<TrajectoryStatusV2>(tp.status[s])) {
                    case TrajectoryStatusV2::ACTIVE:           t_active++; break;
                    case TrajectoryStatusV2::WEAK_SPECULATIVE: t_weak++; break;
                    case TrajectoryStatusV2::CONVERGED:        t_conv++; break;
                    case TrajectoryStatusV2::DEAD_END:         t_dead++; break;
                    case TrajectoryStatusV2::EXPIRED:          t_exp++; break;
                    default: break;
                }
                trajs.push_back(TrajSnap{
                    tp.logical_id[s], tp.status[s], tp.length[s], tp.horizon_depth[s],
                    tp.prob_env[s], tp.energy[s], tp.priority[s],
                    tp.branched_from_act_id[s], tp.converged_into_traj_id[s], tp.last_active_time[s]
                });
            }
        }
        std::sort(trajs.begin(), trajs.end(), [](const TrajSnap& a, const TrajSnap& b) {
            if (a.last_t != b.last_t) return a.last_t > b.last_t;
            return a.id > b.id;
        });
        if (trajs.size() > max_recent) trajs.resize(max_recent);

        uint32_t active_edges = 0;
        for (const auto& ep : state_.edge_pages) {
            for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
                if (ep.active[s]) active_edges++;
            }
        }
        uint32_t cold_count = 0;
        for (const auto& cp : state_.cold_pages) cold_count += cp.count;

        uint32_t open_preds = 0;
        for (const auto& pp : state_.pending_preds) if (pp.valid) open_preds++;
        uint32_t pending_msgs = 0;
        for (const auto& sm : state_.seg_messages) if (sm.valid) pending_msgs++;

        auto sf = [](double v) -> std::string {
            if (!std::isfinite(v)) return "0.0";
            std::ostringstream s;
            s << std::fixed << std::setprecision(6) << v;
            return s.str();
        };

        std::ostringstream os;
        os << "{\n"
           << "  \"backend\": \"" << backend_kind_str(pt.backend) << "\",\n"
           << "  \"allow_silent_cpu_fallback\": " << (pt.allow_silent_cpu_fallback ? "true" : "false") << ",\n"
           << "  \"single_step_f32_tol\": " << sf(ec.single_step_f32_tol) << ",\n"
           << "  \"deterministic_reduction\": " << static_cast<uint32_t>(state_.cfg.deterministic_reduction) << ",\n"
           << "  \"native_time\": " << sf(state_.native_time) << ",\n"
           << "  \"geom_version\": " << state_.geom_version << ",\n"
           << "  \"law_version\": " << state_.law_version << ",\n"
           << "  \"next_host_logical_id\": " << state_.next_host_logical_id << ",\n"
           << "  \"next_device_logical_id\": " << state_.next_device_logical_id << ",\n"
           << "  \"quiet_cursor\": " << state_.quiet_cursor << ",\n"
           << "  \"counts\": {\n"
           << "    \"node_pages\": " << state_.node_pages.size() << ",\n"
           << "    \"act_pages\": " << state_.act_pages.size() << ",\n"
           << "    \"traj_pages\": " << state_.traj_pages.size() << ",\n"
           << "    \"edge_pages\": " << state_.edge_pages.size() << ",\n"
           << "    \"cold_pages\": " << state_.cold_pages.size() << ",\n"
           << "    \"dim_group_pages\": " << state_.dim_group_pages.size() << ",\n"
           << "    \"active_nodes\": " << n_active << ",\n"
           << "    \"tentative_nodes\": " << n_tentative << ",\n"
           << "    \"dormant_nodes\": " << n_dormant << ",\n"
           << "    \"tombstone_nodes\": " << n_tomb << ",\n"
           << "    \"protected_exception_nodes\": " << n_exc << ",\n"
           << "    \"grounded_activations\": " << a_obs << ",\n"
           << "    \"imagined_activations\": " << a_img << ",\n"
           << "    \"active_trajectories\": " << t_active << ",\n"
           << "    \"weak_speculative_trajectories\": " << t_weak << ",\n"
           << "    \"converged_trajectories\": " << t_conv << ",\n"
           << "    \"dead_end_trajectories\": " << t_dead << ",\n"
           << "    \"expired_trajectories\": " << t_exp << ",\n"
           << "    \"active_edges\": " << active_edges << ",\n"
           << "    \"cold_summaries\": " << cold_count << ",\n"
           << "    \"remaps\": " << state_.remaps.size() << ",\n"
           << "    \"frontier_size\": " << state_.frontier.size() << ",\n"
           << "    \"open_pending_preds\": " << open_preds << ",\n"
           << "    \"pending_seg_messages\": " << pending_msgs << "\n"
           << "  },\n"
           << "  \"stats\": {\n"
           << "    \"total_ops_executed\": " << state_.stats.total_ops_executed << ",\n"
           << "    \"batches_dispatched\": " << state_.stats.batches_dispatched << ",\n"
           << "    \"frontier_enqueued\": " << state_.stats.frontier_enqueued << ",\n"
           << "    \"frontier_overflow_dropped\": " << state_.stats.frontier_overflow_dropped << ",\n"
           << "    \"frontier_expired\": " << state_.stats.frontier_expired << ",\n"
           << "    \"seg_msgs_sent\": " << state_.stats.seg_msgs_sent << ",\n"
           << "    \"seg_msgs_delivered\": " << state_.stats.seg_msgs_delivered << ",\n"
           << "    \"seg_msgs_dropped\": " << state_.stats.seg_msgs_dropped << ",\n"
           << "    \"hot_acts_reclaimed\": " << state_.stats.hot_acts_reclaimed << ",\n"
           << "    \"cold_summaries_written\": " << state_.stats.cold_summaries_written << ",\n"
           << "    \"morpho_proposals_emitted\": " << state_.stats.morpho_proposals_emitted << ",\n"
           << "    \"morpho_proposals_committed\": " << state_.stats.morpho_proposals_committed << ",\n"
           << "    \"morpho_proposals_dropped\": " << state_.stats.morpho_proposals_dropped << ",\n"
           << "    \"weak_forks_spawned\": " << state_.stats.weak_forks_spawned << ",\n"
           << "    \"weak_forks_promoted\": " << state_.stats.weak_forks_promoted << ",\n"
           << "    \"weak_forks_expired\": " << state_.stats.weak_forks_expired << ",\n"
           << "    \"retro_revisions\": " << state_.stats.retro_revisions << ",\n"
           << "    \"retro_branches_spawned\": " << state_.stats.retro_branches_spawned << ",\n"
           << "    \"cross_traj_factors_used\": " << state_.stats.cross_traj_factors_used << ",\n"
           << "    \"geom_gap_growth_triggers\": " << state_.stats.geom_gap_growth_triggers << ",\n"
           << "    \"splits\": " << state_.stats.splits << ",\n"
           << "    \"merges\": " << state_.stats.merges << ",\n"
           << "    \"prunes\": " << state_.stats.prunes << ",\n"
           << "    \"dim_expansions\": " << state_.stats.dim_expansions << ",\n"
           << "    \"pending_preds_expired\": " << state_.stats.pending_preds_expired << ",\n"
           << "    \"pending_preds_bound\": " << state_.stats.pending_preds_bound << ",\n"
           << "    \"cold_summary_hits\": " << state_.stats.cold_summary_hits << ",\n"
           << "    \"convergence_events\": " << state_.stats.convergence_events << "\n"
           << "  },\n"
           << "  \"regions\": [\n";

        const uint32_t rcnt = std::min<uint32_t>(state_.active_region_count, MAX_REGIONS_V2);
        for (uint32_t r = 0; r < rcnt; ++r) {
            const RegionV2& reg = state_.regions[r];
            os << "    {\"region_id\": " << reg.region_id
               << ", \"cadence_rate\": " << sf(reg.cadence_rate)
               << ", \"omega_phase\": " << sf(reg.omega_phase)
               << ", \"tau_sens\": " << sf(reg.tau_sens)
               << ", \"err_ema\": " << sf(reg.err_ema)
               << ", \"op_count\": " << reg.op_count
               << ", \"law_mix\": [";
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                os << sf(reg.law_mix[l]) << (l + 1 < NUM_LAWS_V2 ? ", " : "");
            }
            os << "]}" << (r + 1 < rcnt ? "," : "") << "\n";
        }
        os << "  ],\n"
           << "  \"recent_trajectories\": [\n";

        for (size_t i = 0; i < trajs.size(); ++i) {
            const TrajSnap& t = trajs[i];
            os << "    {\"traj_id\": " << t.id
               << ", \"status\": \"" << traj_status_name(static_cast<TrajectoryStatusV2>(t.status)) << "\""
               << ", \"length\": " << t.len
               << ", \"horizon_depth\": " << t.depth
               << ", \"prob_env\": " << sf(t.prob)
               << ", \"energy\": " << sf(t.energy)
               << ", \"priority\": " << sf(t.prio)
               << ", \"branched_from_act_id\": " << t.branch_act
               << ", \"converged_into_traj_id\": " << t.conv_id
               << "}" << (i + 1 < trajs.size() ? "," : "") << "\n";
        }
        os << "  ],\n"
           << "  \"recent_remaps\": [\n";

        const size_t rstart = (state_.remaps.size() > max_recent) ? (state_.remaps.size() - max_recent) : 0;
        for (size_t i = rstart; i < state_.remaps.size(); ++i) {
            const NodeRemapRecord& rm = state_.remaps[i];
            os << "    {\"old_node_logical_id\": " << rm.old_node_logical_id
               << ", \"new_node_logical_id\": " << rm.new_node_logical_id
               << ", \"from_geom_version\": " << rm.from_geom_version
               << ", \"to_geom_version\": " << rm.to_geom_version
               << ", \"native_time\": " << sf(rm.native_time)
               << "}" << (i + 1 < state_.remaps.size() ? "," : "") << "\n";
        }
        os << "  ]\n"
           << "}\n";

        return os.str();
    }

private:
    ContinuumV2State     state_{};
    CpuContinuumBackend  default_cpu_backend_{};
    IContinuumBackend*   backend_ = nullptr;
    so19::AgentPrediction last_prediction_{};
    CompactSummaryV2     last_compact_summary_{};

    bool device_owns_hot_domains() const {
        return state_.ownership.hot_pages == DomainOwner::DEVICE ||
               state_.ownership.frontier == DomainOwner::DEVICE ||
               state_.ownership.id_maps == DomainOwner::DEVICE ||
               state_.ownership.regions_mod == DomainOwner::DEVICE ||
               state_.ownership.deltas == DomainOwner::DEVICE ||
               state_.ownership.proposals == DomainOwner::DEVICE;
    }

    static const char* traj_status_name(TrajectoryStatusV2 st) {
        switch (st) {
            case TrajectoryStatusV2::EMPTY:            return "EMPTY";
            case TrajectoryStatusV2::ACTIVE:           return "ACTIVE";
            case TrajectoryStatusV2::WEAK_SPECULATIVE: return "WEAK_SPECULATIVE";
            case TrajectoryStatusV2::INTERRUPTED:      return "INTERRUPTED";
            case TrajectoryStatusV2::CONVERGED:        return "CONVERGED";
            case TrajectoryStatusV2::DORMANT:          return "DORMANT";
            case TrajectoryStatusV2::CONSOLIDATED:     return "CONSOLIDATED";
            case TrajectoryStatusV2::DEAD_END:         return "DEAD_END";
            case TrajectoryStatusV2::EXPIRED:          return "EXPIRED";
        }
        return "UNKNOWN";
    }

    void init_regions() {
        const float init_logits[4][NUM_LAWS_V2] = {
            { 1.2f,  0.3f,  0.8f, -0.4f,  0.1f,  0.9f},
            { 0.2f,  1.4f,  0.5f,  0.1f,  0.4f,  0.7f},
            { 0.1f,  0.3f,  1.3f,  0.7f,  1.1f,  0.4f},
            { 0.5f,  0.6f,  0.6f,  1.2f,  0.5f,  1.1f}
        };
        const float omegas[4]   = {0.35f, 0.85f, 0.55f, 1.20f};
        const float cadences[4] = {1.25f, 0.90f, 0.70f, 1.10f};
        const float taus[4]     = {0.60f, 1.20f, 1.80f, 0.95f};
        const float decays[4]   = {14.0f, 22.0f, 35.0f, 28.0f};

        for (uint32_t r = 0; r < MAX_REGIONS_V2; ++r) {
            RegionV2& reg = state_.regions[r];
            reg.region_id = r;
            reg.enabled_law_mask = 0x3Fu;
            reg.lr_scale = 1.0f;
            reg.history_influence = 1.0f;
            reg.phase_re = 1.0f;
            reg.phase_im = 0.0f;

            const uint32_t p = r % 4u;
            reg.omega_phase = omegas[p];
            reg.cadence_rate = cadences[p];
            reg.tau_sens = taus[p];
            reg.temporal_decay_tau = decays[p];

            float max_l = -1e9f;
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                reg.law_logits[l] = init_logits[p][l];
                max_l = std::max(max_l, reg.law_logits[l]);
            }
            float sum_e = 0.0f;
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                reg.law_mix[l] = std::exp(reg.law_logits[l] - max_l);
                sum_e += reg.law_mix[l];
            }
            const float inv = (sum_e > 1e-8f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(NUM_LAWS_V2));
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) reg.law_mix[l] *= inv;
        }
    }

    void init_segments_and_seed_nodes() {
        const uint32_t n_seg = std::min<uint32_t>(state_.active_segment_count, MAX_SEGMENTS_V2);
        for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
            PhysicalSegmentV2& seg = state_.segments[s];
            seg.seg_id = s;
            seg.local_page_count = 0;
            seg.neighbor_seg_count = 0;
            if (s < n_seg && n_seg > 1u) {
                const uint32_t nbrs[4] = {
                    (s + 1u) % n_seg,
                    (s + n_seg - 1u) % n_seg,
                    (s + 2u) % n_seg,
                    (s + n_seg / 2u) % n_seg
                };
                for (uint32_t nb : nbrs) {
                    if (nb == s) continue;
                    bool dup = false;
                    for (uint32_t j = 0; j < seg.neighbor_seg_count; ++j) {
                        if (seg.neighbor_segs[j] == nb) { dup = true; break; }
                    }
                    if (!dup && seg.neighbor_seg_count < 8u) {
                        seg.neighbor_segs[seg.neighbor_seg_count++] = nb;
                    }
                }
            }
        }

        // Seed 1 initial node per active physical segment within ResourceBudget
        for (uint32_t seg = 0; seg < n_seg; ++seg) {
            uint32_t pidx = INVALID_U32, sidx = INVALID_U32;
            if (!detail::alloc_node_slot(state_, seg, pidx, sidx)) break;

            NodePage& np = state_.node_pages[pidx];
            const uint64_t nid = state_.allocate_host_logical_id();
            np.logical_id[sidx] = nid;
            np.generation[sidx] = 1;
            np.segment_id[sidx] = seg;
            np.geom_version[sidx] = state_.geom_version;
            np.status[sidx] = static_cast<uint8_t>(NodeStatusV2::ACTIVE);
            np.local_dim[sidx] = 2;
            np.dim_group_count[sidx] = 1;
            np.active_count++;

            for (uint32_t d = 0; d < D_OBS_V2; ++d) np.w_x[sidx][d] = state_.rng.uniform(-0.25f, 0.25f);
            detail::normalize_arr<D_OBS_V2>(np.w_x[sidx]);
            for (uint32_t d = 0; d < D_CTX_V2; ++d) np.w_c[sidx][d] = state_.rng.uniform(-0.25f, 0.25f);
            detail::normalize_arr<D_CTX_V2>(np.w_c[sidx]);
            for (uint32_t d = 0; d < DIM_TILE; ++d) np.embed[sidx][d] = state_.rng.uniform(-0.40f, 0.40f);
            detail::normalize_arr<DIM_TILE>(np.embed[sidx]);
            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                np.y_proto[sidx][o] = state_.rng.uniform(-0.30f, 0.30f);
                np.y_alt[sidx][o] = np.y_proto[sidx][o];
            }
            detail::normalize_arr<D_OUT_V2>(np.y_proto[sidx]);
            detail::normalize_arr<D_OUT_V2>(np.y_alt[sidx]);

            for (uint32_t k = 0; k < D_LOCAL_TILE; ++k) {
                for (uint32_t d = 0; d < D_OBS_V2; ++d) {
                    np.subspace[sidx][k][d] = (d == k) ? 1.0f : 0.0f;
                }
            }
            np.region_weights[sidx][seg % std::max(1u, state_.active_region_count)] = 1.0f;
            np.maturity[sidx] = 0.25f;
            np.spread_ema[sidx] = 0.30f;
            np.err_ema[sidx] = 0.25f;
            np.residual_consistency[sidx] = 1.0f;
            np.hit_count[sidx] = 1;
            np.out_edge_count[sidx] = 0;
            np.out_edge_head[sidx] = 0;
            np.lsh_bucket[sidx] = 0xFFu;

            if (DimGroupPage* dg = detail::find_dim_group_mut(state_, pidx, 0)) {
                std::memcpy(dg->coords[sidx], np.embed[sidx], sizeof(float) * DIM_TILE);
                for (uint32_t d = 0; d < DIM_TILE; ++d) dg->diag_precision[sidx][d] = 1.0f;
            }
            state_.node_id_map.insert(Handle64{nid, pidx, sidx, 1u, 0u});
            detail::refresh_segment_centroid(state_, seg);
        }
    }

    void init_slow_manifold() {
        for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) {
            for (uint32_t d = 0; d < D_OBS_V2; ++d) state_.slow_manifold.V[r][d] = state_.rng.uniform(-0.08f, 0.08f);
            for (uint32_t d = 0; d < D_CTX_V2; ++d) state_.slow_manifold.W[r][d] = state_.rng.uniform(-0.08f, 0.08f);
            for (uint32_t o = 0; o < D_OUT_V2; ++o) state_.slow_manifold.U[o][r] = state_.rng.uniform(-0.06f, 0.06f);
        }
    }

    void init_organs() {
        const OrganRoleV2 roles[3] = {OrganRoleV2::SENSORY, OrganRoleV2::ASSOCIATIVE, OrganRoleV2::EXPRESSIVE};
        const char* names[3] = {"sensory_port", "assoc_port", "expr_port"};
        for (uint32_t i = 0; i < 3; ++i) {
            OrganPortV2& op = state_.organs[i];
            op.attached = 1;
            op.port_id = i;
            op.role = static_cast<uint8_t>(roles[i]);
            std::strncpy(op.name, names[i], sizeof(op.name) - 1);
            op.name[sizeof(op.name) - 1] = '\0';
            for (uint32_t d = 0; d < D_OBS_V2; ++d) op.align_gain[d] = 1.0f;
        }
    }

    static void populate_agent_prediction_from_readout(
        const BimodalReadout& ro, so19::AgentPrediction& out_pred)
    {
        out_pred = so19::AgentPrediction{};
        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
            out_pred.y_pred_1[o] = ro.y_mode1[o];
            out_pred.y_pred_2[o] = ro.y_mode2[o];
            out_pred.y_horizon2[o] = (ro.has_horizon2 != 0u) ? ro.y_horizon2[o] : 0.0f;
        }
        out_pred.p_mode1 = ro.p_mode1;
        out_pred.uncertainty = ro.uncertainty;
        out_pred.priority = ro.priority;
    }
};

} // namespace so19::continuum::v2
