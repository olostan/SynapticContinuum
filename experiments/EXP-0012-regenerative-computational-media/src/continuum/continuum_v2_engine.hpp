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
        uint64_t target_traj_id = 0)
    {
        if (backend_ == nullptr) set_backend(nullptr);
        if (event_time >= 0.0) {
            state_.native_time = std::max(state_.native_time, event_time);
        }

        std::array<float, D_CTX_V2> eff_c{};
        if (has_ctx) eff_c = c_obs;
        const bool effective_has_c = has_ctx && (detail::norm2_arr<D_CTX_V2>(eff_c.data()) > 1e-6f);

        if (backend_->kind() != BackendKind::CPU_REF) {
            // Device-resident GPU path (CUDA_GPU / METAL_GPU): ZERO per-event full D2H sync
            // and ZERO host-page mutation (eliminates host/device residency split-brain).
            state_.last_readout = BimodalReadout{};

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

            backend_->ingest_event_to_device(pkt, nullptr, 0u);
            backend_->execute_resident_chain(4u, 16u);

            // Publish ONLY the compact readout without full-state D2H roundtrip
            out_pred = so19::AgentPrediction{};
            if (state_.last_readout.act_logical_id != 0) {
                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                    out_pred.y_pred_1[o] = state_.last_readout.y_mode1[o];
                    out_pred.y_pred_2[o] = state_.last_readout.y_mode2[o];
                    out_pred.y_horizon2[o] = state_.last_readout.y_horizon2[o];
                }
                out_pred.p_mode1 = state_.last_readout.p_mode1;
                out_pred.uncertainty = state_.last_readout.uncertainty;
                out_pred.priority = state_.last_readout.priority;
            }
            last_prediction_ = out_pred;
            return state_.last_readout.act_logical_id;
        }

        // Direct CPU_REF host path
        float z_in[DIM_TILE]{};
        project_obs_to_geom(x_obs.data(), eff_c.data(), z_in);

        // Select best segment via constant-time O(active_segment_count) scan
        const uint32_t n_seg = std::min<uint32_t>(state_.active_segment_count, MAX_SEGMENTS_V2);
        uint32_t best_seg = 0;
        float best_seg_aff = -1.0f;
        for (uint32_t s = 0; s < n_seg; ++s) {
            const float aff = sc_geom_affinity(
                z_in, state_.segments[s].centroid_geom, nullptr, state_.cfg.spatial_sigma);
            if (aff > best_seg_aff) {
                best_seg_aff = aff;
                best_seg = s;
            }
        }

        detail::NeighborMatch top1[1]{};
        float min_d = 1e9f;
        const uint32_t fcnt = detail::find_topk_local_nodes(
            state_, best_seg, 0u, z_in, 1u, top1, min_d);
        const bool node_matched = (fcnt > 0 && min_d <= state_.cfg.geom_unrepresented_thresh);
        const uint64_t best_node_id = node_matched ? top1[0].node_id : 0ULL;

        uint32_t best_reg = best_seg % std::max(1u, state_.active_region_count);
        if (fcnt > 0) {
            const NodePage& np = state_.node_pages[top1[0].page_idx];
            float best_rw = -1.0f;
            for (uint32_t r = 0; r < std::min<uint32_t>(state_.active_region_count, MAX_REGIONS_V2); ++r) {
                if (np.region_weights[top1[0].slot_idx][r] > best_rw) {
                    best_rw = np.region_weights[top1[0].slot_idx][r];
                    best_reg = r;
                }
            }
        }

        // Select or spawn independent trajectory
        Handle64 th{};
        bool has_traj = false;
        if (target_traj_id != 0 && state_.resolve_traj_handle(target_traj_id, th)) {
            const uint8_t st_v = state_.traj_pages[th.page_idx].status[th.slot_idx];
            if (st_v == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) ||
                st_v == static_cast<uint8_t>(TrajectoryStatusV2::INTERRUPTED)) {
                has_traj = true;
            }
        }
        if (!has_traj) {
            float best_t_aff = 0.62f;
            for (uint32_t p = 0; p < static_cast<uint32_t>(state_.traj_pages.size()); ++p) {
                const TrajectoryPage& tp = state_.traj_pages[p];
                for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
                    if (tp.logical_id[s] == 0) continue;
                    if (tp.status[s] != static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) continue;
                    if (tp.primary_segment_id[s] != best_seg) continue;
                    const float aff = sc_geom_affinity(
                        z_in, tp.z_head[s], nullptr, state_.cfg.spatial_sigma);
                    if (aff > best_t_aff) {
                        best_t_aff = aff;
                        th = Handle64{tp.logical_id[s], p, s, tp.generation[s], 0u};
                        has_traj = true;
                    }
                }
            }
        }
        if (!has_traj) {
            uint32_t tpidx = INVALID_U32, tsidx = INVALID_U32;
            if (detail::alloc_traj_slot(state_, tpidx, tsidx)) {
                TrajectoryPage& tp = state_.traj_pages[tpidx];
                const uint64_t tid = state_.allocate_host_logical_id();
                tp.logical_id[tsidx] = tid;
                tp.generation[tsidx] = std::max(1u, tp.generation[tsidx] + 1u);
                tp.primary_region_id[tsidx] = best_reg;
                tp.primary_segment_id[tsidx] = best_seg;
                tp.status[tsidx] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
                tp.max_horizon_budget[tsidx] = std::min<uint32_t>(4u, state_.budget.max_horizon_cap);
                tp.created_time[tsidx] = state_.native_time;
                tp.last_active_time[tsidx] = state_.native_time;
                tp.next_ready_time[tsidx] = state_.native_time;
                tp.prob_env[tsidx] = 0.5f;
                tp.energy[tsidx] = 0.85f;
                tp.priority[tsidx] = 0.60f;
                tp.eligibility[tsidx] = 1.0f;
                tp.cadence_scale[tsidx] = 1.0f;
                tp.temporal_tau[tsidx] = state_.regions[best_reg].temporal_decay_tau;
                tp.depth_lambda[tsidx] = 6.0f;
                tp.uncertainty[tsidx] = 0.45f;
                std::memcpy(tp.z_head[tsidx], z_in, sizeof(float) * DIM_TILE);
                tp.active_count++;
                state_.traj_id_map.insert(Handle64{tid, tpidx, tsidx, tp.generation[tsidx], 0u});
                th = Handle64{tid, tpidx, tsidx, tp.generation[tsidx], 0u};
                has_traj = true;
            }
        }

        // Allocate observation-only Activation slot (no outcome, no ACT_FLAG_GROUNDED yet)
        uint32_t apidx = INVALID_U32, asidx = INVALID_U32;
        if (!detail::alloc_act_slot(state_, 0, apidx, asidx)) {
            out_pred = so19::AgentPrediction{};
            return 0;
        }

        ActivationPage& ap = state_.act_pages[apidx];
        const uint64_t act_id = state_.allocate_host_logical_id();
        uint64_t traj_id = 0;
        uint32_t traj_gen = 0;
        uint64_t prev_head = 0;
        uint32_t prev_depth = 0;
        if (has_traj) {
            TrajectoryPage& tp = state_.traj_pages[th.page_idx];
            traj_id = tp.logical_id[th.slot_idx];
            traj_gen = tp.generation[th.slot_idx];
            prev_head = tp.head_act_id[th.slot_idx];
            Handle64 pah{};
            if (prev_head != 0 && state_.resolve_act_handle(prev_head, pah)) {
                prev_depth = state_.act_pages[pah.page_idx].causal_depth[pah.slot_idx];
            }
        }

        ap.logical_id[asidx] = act_id;
        ap.generation[asidx] = std::max(1u, ap.generation[asidx] + 1u);
        ap.traj_logical_id[asidx] = traj_id;
        ap.parent_act_id[asidx] = prev_head;
        ap.alt_parent_act_id[asidx] = 0;
        ap.causal_succ_count[asidx] = 0;
        ap.orig_node_logical_id[asidx] = best_node_id;
        ap.orig_geom_version[asidx] = state_.geom_version;
        ap.segment_id[asidx] = best_seg;
        ap.law_version[asidx] = state_.law_version;
        ap.causal_depth[asidx] = (prev_head != 0) ? (prev_depth + 1u) : 0u;
        ap.native_time[asidx] = state_.native_time;
        ap.provenance[asidx] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
        ap.flags[asidx] = static_cast<uint8_t>(ACT_FLAG_HAS_IN | (effective_has_c ? ACT_FLAG_HAS_CTX : 0u));
        ap.energy[asidx] = 0.85f;
        ap.phase_re[asidx] = state_.regions[best_reg].phase_re;
        ap.phase_im[asidx] = state_.regions[best_reg].phase_im;
        ap.prob_env[asidx] = 0.5f;
        ap.uncertainty[asidx] = 0.45f;
        ap.priority[asidx] = 0.60f;
        ap.consequence_mag[asidx] = 0.0f;
        ap.credit_weight[asidx] = 1.0f;
        std::memcpy(ap.z_geom[asidx], z_in, sizeof(float) * DIM_TILE);
        std::memcpy(ap.x_obs[asidx], x_obs.data(), sizeof(float) * D_OBS_V2);
        std::memcpy(ap.c_obs[asidx], eff_c.data(), sizeof(float) * D_CTX_V2);
        std::memcpy(ap.m_snap[asidx], state_.regions[best_reg].mod_local, sizeof(float) * D_MOD_V2);
        std::memset(ap.y_outcome[asidx], 0, sizeof(float) * D_OUT_V2);
        if (has_traj) {
            std::memcpy(ap.h_carry[asidx], state_.traj_pages[th.page_idx].carried_ctx[th.slot_idx],
                        sizeof(float) * D_CARRY_V2);
        }
        if (node_matched) {
            detail::node_local_predict(state_.node_pages[top1[0].page_idx], top1[0].slot_idx,
                                       x_obs.data(), ap.y_pred[asidx]);
        } else {
            sc_canon_slow_manifold_eval(state_.slow_manifold, x_obs.data(), eff_c.data(), ap.y_pred[asidx]);
        }
        ap.used_count++;
        state_.act_id_map.insert(Handle64{act_id, apidx, asidx, ap.generation[asidx], 0u});

        detail::append_causal_succ(state_, prev_head, act_id);

        if (node_matched) {
            NodePage& np = state_.node_pages[top1[0].page_idx];
            np.hit_count[top1[0].slot_idx]++;
            np.last_hit_time[top1[0].slot_idx] = state_.native_time;
            detail::push_node_hist_ref(
                state_, top1[0].page_idx, top1[0].slot_idx,
                act_id, traj_id, apidx, asidx, ap.generation[asidx], state_.native_time);
        }

        if (has_traj) {
            TrajectoryPage& tp = state_.traj_pages[th.page_idx];
            if (tp.root_act_id[th.slot_idx] == 0) tp.root_act_id[th.slot_idx] = act_id;
            tp.head_act_id[th.slot_idx] = act_id;
            tp.length[th.slot_idx]++;
            tp.status[th.slot_idx] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
            tp.last_active_time[th.slot_idx] = state_.native_time;
            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                tp.z_vel[th.slot_idx][d] = 0.65f * tp.z_vel[th.slot_idx][d] + 0.35f * (z_in[d] - tp.z_head[th.slot_idx][d]);
                tp.z_head[th.slot_idx][d] = z_in[d];
            }
        }

        // Register one-shot PendingPrediction with event_correlation_id and accept_window
        register_pending_prediction(
            act_id, traj_id, best_node_id, event_corr_id, z_in, ap.y_pred[asidx], eff_c.data());

        // Bounded incremental ingress for prediction stage ONLY (OP_GEOM_PREDICT_RESOLVE -> OP_HIST_ATTN_DEREF)
        const float nov = sc_clampf(min_d, 0.0f, 1.5f);
        const uint8_t rare_flag = (nov > state_.cfg.geom_unrepresented_thresh) ? 1 : 0;

        SensoryIngressPacket pkt{};
        pkt.event_correlation_id = event_corr_id;
        pkt.target_traj_id = traj_id;
        pkt.target_node_id = best_node_id;
        pkt.pred_act_id = act_id;
        pkt.native_time = state_.native_time;
        pkt.consequence_mag = 0.0f;
        pkt.has_input = 1;
        pkt.has_ctx = effective_has_c ? 1 : 0;
        pkt.has_consequence = 0;
        std::memcpy(pkt.x_obs, x_obs.data(), sizeof(float) * D_OBS_V2);
        std::memcpy(pkt.c_obs, eff_c.data(), sizeof(float) * D_CTX_V2);

        WorkItem w_geom{};
        w_geom.op_type = OP_GEOM_PREDICT_RESOLVE;
        w_geom.segment_id = best_seg;
        w_geom.region_id = best_reg;
        w_geom.traj_logical_id = traj_id;
        w_geom.act_logical_id = act_id;
        w_geom.node_logical_id = best_node_id;
        w_geom.dep_act_id = act_id;
        w_geom.expected_traj_gen = traj_gen;
        w_geom.stage_phase = 0;
        w_geom.ready_time = state_.native_time;
        w_geom.expire_time = state_.native_time + 20.0;
        w_geom.priority = sc_clampf(0.65f + 0.20f * nov, 0.2f, 1.0f);
        w_geom.prob_env = 0.5f;
        w_geom.is_rare_protected = rare_flag;
        w_geom.flags = WFLAG_RESOLVE_HEAD;

        backend_->ingest_event_to_device(pkt, &w_geom, 1u);
        backend_->execute_resident_chain(4u, 16u);

        // Publish genuine native AgentPrediction BEFORE any outcome grounding
        out_pred = so19::AgentPrediction{};
        if (state_.last_readout.act_logical_id == act_id) {
            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                out_pred.y_pred_1[o] = state_.last_readout.y_mode1[o];
                out_pred.y_pred_2[o] = state_.last_readout.y_mode2[o];
                out_pred.y_horizon2[o] = state_.last_readout.y_horizon2[o];
            }
            out_pred.p_mode1 = state_.last_readout.p_mode1;
            out_pred.uncertainty = state_.last_readout.uncertainty;
            out_pred.priority = state_.last_readout.priority;
        } else {
            Handle64 post_ah{};
            if (state_.resolve_act_handle(act_id, post_ah)) {
                const ActivationPage& post_ap = state_.act_pages[post_ah.page_idx];
                const uint32_t s = post_ah.slot_idx;
                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                    out_pred.y_pred_1[o] = post_ap.y_pred[s][o];
                    out_pred.y_pred_2[o] = post_ap.y_pred[s][o];
                    out_pred.y_horizon2[o] = post_ap.y_pred[s][o];
                }
                out_pred.p_mode1 = post_ap.prob_env[s];
                out_pred.uncertainty = post_ap.uncertainty[s];
                out_pred.priority = post_ap.priority[s];
            }
        }
        last_prediction_ = out_pred;

        // Enqueue trajectory propagation & optional cross-segment notification for subsequent work
        WorkItem w_prop{};
        w_prop.op_type = OP_FRONTIER_PROPAGATE;
        w_prop.segment_id = best_seg;
        w_prop.region_id = best_reg;
        w_prop.traj_logical_id = traj_id;
        w_prop.act_logical_id = act_id;
        w_prop.node_logical_id = best_node_id;
        w_prop.dep_act_id = act_id;
        w_prop.expected_traj_gen = traj_gen;
        w_prop.stage_phase = 1;
        w_prop.ready_time = state_.native_time;
        w_prop.expire_time = state_.native_time + 25.0;
        w_prop.priority = 0.55f;
        w_prop.prob_env = out_pred.p_mode1;
        w_prop.is_rare_protected = rare_flag;
        backend_->ingest_event_to_device(SensoryIngressPacket{}, &w_prop, 1u);

        if (nov > 0.5f && state_.segments[best_seg].neighbor_seg_count > 0) {
            SegmentMessageV2 msg{};
            msg.valid = 1;
            msg.src_seg = best_seg;
            msg.dst_seg = state_.segments[best_seg].neighbor_segs[0];
            msg.src_act_id = act_id;
            msg.target_traj_id = traj_id;
            msg.delivery_time = state_.native_time + 0.5;
            msg.weight = sc_clampf(0.20f + 0.25f * nov, 0.1f, 0.7f);
            msg.priority = sc_clampf(0.45f + 0.20f * nov, 0.2f, 0.9f);
            msg.phase_re = state_.regions[best_reg].phase_re;
            msg.phase_im = state_.regions[best_reg].phase_im;
            std::memcpy(msg.z_hint, z_in, sizeof(float) * DIM_TILE);
            std::memcpy(msg.payload, state_.act_pages[apidx].h_carry[asidx], sizeof(float) * D_CARRY_V2);

            bool placed = false;
            for (auto& slot : state_.seg_messages) {
                if (slot.valid == 0) {
                    slot = msg;
                    placed = true;
                    break;
                }
            }
            if (!placed && state_.seg_messages.size() < state_.budget.max_seg_messages) {
                state_.seg_messages.push_back(msg);
                placed = true;
            }
            if (placed) {
                state_.stats.seg_msgs_sent++;
            } else {
                state_.stats.seg_msgs_dropped++;
            }
        }
        return act_id;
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
        state_.mag_stats.update(consequence_mag);

        if (backend_->kind() != BackendKind::CPU_REF) {
            // Device-resident GPU path (CUDA_GPU / METAL_GPU): ZERO per-event full D2H sync
            // and ZERO host-page mutation; ground and commit deltas on device.
            (void)is_same_event;
            SensoryIngressPacket pkt{};
            pkt.event_correlation_id = event_corr_id;
            pkt.target_traj_id = target_traj_id;
            pkt.native_time = state_.native_time;
            pkt.consequence_mag = consequence_mag;
            pkt.has_input = 0;
            pkt.has_ctx = 0;
            pkt.has_consequence = 1;
            std::memcpy(pkt.y_obs, y_obs.data(), sizeof(float) * D_OUT_V2);

            backend_->ingest_event_to_device(pkt, nullptr, 0u);
            backend_->commit_deltas_resident();
            return true;
        }

        // Direct CPU_REF host path: expire stale PendingPredictions
        for (auto& pp : state_.pending_preds) {
            if (pp.valid && !pp.consumed && (state_.native_time - pp.expected_time) > pp.accept_window) {
                pp.valid = 0;
                state_.stats.pending_preds_expired++;
            }
        }

        int best_idx = -1;
        double best_score = -1e18;
        for (int i = 0; i < static_cast<int>(state_.pending_preds.size()); ++i) {
            const PendingPrediction& pp = state_.pending_preds[static_cast<size_t>(i)];
            if (!sc_canon_pending_pred_matches(pp, event_corr_id, target_traj_id, state_.native_time)) {
                continue;
            }
            double score = -std::fabs(state_.native_time - pp.expected_time);
            if (event_corr_id != 0 && pp.event_correlation_id == event_corr_id) score += 1000.0;
            if (target_traj_id != 0 && pp.traj_id == target_traj_id) score += 100.0;
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }
        if (best_idx < 0) return false;

        PendingPrediction& pp = state_.pending_preds[static_cast<size_t>(best_idx)];
        Handle64 ah{};
        if (!state_.resolve_act_handle(pp.pred_act_id, ah)) return false;
        ActivationPage& ap = state_.act_pages[ah.page_idx];
        if (ap.is_imagined_page != 0) return false;

        const uint32_t s = ah.slot_idx;
        // Write-once immutability check: NEVER overwrite already-grounded activations!
        if ((ap.flags[s] & ACT_FLAG_GROUNDED) != 0u) return false;

        std::memcpy(ap.y_outcome[s], y_obs.data(), sizeof(float) * D_OUT_V2);
        ap.consequence_mag[s] = consequence_mag;
        ap.provenance[s] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
        ap.flags[s] |= static_cast<uint8_t>(ACT_FLAG_HAS_OUT | ACT_FLAG_GROUNDED);
        ap.m_snap[s][MOD_SALIENCE] = sc_clampf(0.5f + 0.25f * state_.mag_stats.zscore(consequence_mag), 0.0f, 1.5f);
        state_.act_id_map.insert(Handle64{
            ap.logical_id[s], ah.page_idx, s, ap.generation[s], ah.flags | HFLAG_OBSERVED_IMMUT
        });

        pp.is_same_event = is_same_event ? 1 : 0;

        float err_sq = 0.0f;
        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
            const float d = y_obs[o] - pp.y_pred[o];
            err_sq += d * d;
        }
        const float err_norm = std::sqrt(err_sq / static_cast<float>(D_OUT_V2));

        const float zmag = state_.mag_stats.zscore(consequence_mag);
        const uint8_t rare_flag = (zmag > 1.8f) ? 1 : 0;
        const uint64_t node_id = (pp.target_node_id != 0) ? pp.target_node_id : ap.orig_node_logical_id[s];

        WorkItem items[2]{};
        uint32_t item_cnt = 0;

        WorkItem& upd = items[item_cnt++];
        upd.op_type = OP_PLASTICITY_GEOM_UPD;
        upd.dim_group_id = 0;
        upd.segment_id = ap.segment_id[s];
        upd.region_id = ap.segment_id[s] % std::max(1u, state_.active_region_count);
        upd.traj_logical_id = pp.traj_id;
        upd.act_logical_id = pp.pred_act_id;
        upd.node_logical_id = node_id;
        upd.dep_act_id = event_corr_id;
        upd.stage_phase = 2;
        upd.ready_time = state_.native_time;
        upd.expire_time = state_.native_time + 20.0;
        upd.priority = sc_clampf(0.55f + 0.15f * zmag, 0.2f, 1.0f);
        upd.prob_env = pp.prob_env;
        upd.is_rare_protected = rare_flag;
        upd.flags = WFLAG_PENDING_PRED_BOUND;

        if (err_norm > state_.cfg.retro_error_thresh && ap.parent_act_id[s] != 0) {
            WorkItem& retro = items[item_cnt++];
            retro.op_type = OP_RETRO_CAUSAL_TRAVERSE;
            retro.dim_group_id = 0;
            retro.segment_id = ap.segment_id[s];
            retro.region_id = upd.region_id;
            retro.traj_logical_id = pp.traj_id;
            retro.act_logical_id = pp.pred_act_id;
            retro.node_logical_id = node_id;
            retro.dep_act_id = event_corr_id;
            retro.stage_phase = 1;
            retro.ready_time = state_.native_time;
            retro.expire_time = state_.native_time + 25.0;
            retro.priority = sc_clampf(err_norm, 0.25f, 1.0f);
            retro.prob_env = pp.prob_env;
            retro.is_rare_protected = rare_flag;
            retro.flags = WFLAG_RETRO_CONTRA;
        }

        SensoryIngressPacket pkt{};
        pkt.event_correlation_id = event_corr_id;
        pkt.target_traj_id = pp.traj_id;
        pkt.target_node_id = node_id;
        pkt.pred_act_id = pp.pred_act_id;
        pkt.native_time = state_.native_time;
        pkt.consequence_mag = consequence_mag;
        pkt.has_input = 0;
        pkt.has_ctx = 0;
        pkt.has_consequence = 1;
        std::memcpy(pkt.y_obs, y_obs.data(), sizeof(float) * D_OUT_V2);

        backend_->ingest_event_to_device(pkt, items, item_cnt);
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
            created_act_id = predict_for_sensory_event(
                ev.x_obs, ev.c_obs, has_ctx, corr_id, pred, ev.event_time, ev.target_traj_id);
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

    // Drive native device-resident multi-wave execution without per-group H2D roundtrips.
    uint32_t advance_native_work(uint32_t max_waves) {
        if (backend_ == nullptr) set_backend(nullptr);
        if (max_waves == 0) return 0;

        uint32_t executed = backend_->execute_resident_chain(max_waves, 16u);
        backend_->commit_deltas_resident();

        std::vector<MorphoProposal> props = backend_->drain_proposals();
        if (!props.empty()) {
            if (device_owns_hot_domains()) {
                backend_->sync_device_to_host();
            }
            commit_morpho_proposals_host(state_, props);
            backend_->sync_host_to_device();
        }

        if (executed == 0) {
            double nxt = 0.0;
            if (backend_->query_next_ready_time(nxt) && nxt > state_.native_time) {
                state_.native_time = nxt;
                executed = backend_->execute_resident_chain(max_waves, 16u);
                backend_->commit_deltas_resident();
                std::vector<MorphoProposal> post_props = backend_->drain_proposals();
                if (!post_props.empty()) {
                    if (device_owns_hot_domains()) {
                        backend_->sync_device_to_host();
                    }
                    commit_morpho_proposals_host(state_, post_props);
                    backend_->sync_host_to_device();
                }
            } else {
                executed = run_explicit_host_quiet_maintenance();
            }
        }
        return executed;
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

    static void project_obs_to_geom(const float* x_obs, const float* c_obs, float* z_out) {
        for (uint32_t d = 0; d < DIM_TILE; ++d) {
            const float x1 = x_obs[d % D_OBS_V2];
            const float x2 = x_obs[(d + 11u) % D_OBS_V2];
            const float c1 = c_obs[d % D_CTX_V2];
            z_out[d] = 0.65f * x1 + 0.25f * x2 + 0.20f * c1;
        }
        detail::normalize_arr<DIM_TILE>(z_out);
    }

    void register_pending_prediction(
        uint64_t act_id,
        uint64_t traj_id,
        uint64_t target_node_id,
        uint64_t event_corr_id,
        const float* z_pred,
        const float* y_pred,
        const float* c_ctx)
    {
        PendingPrediction pp{};
        pp.valid = 1;
        pp.consumed = 0;
        pp.is_same_event = 0;
        pp.provenance = static_cast<uint8_t>(ProvenanceV2::INFERRED);
        pp.event_correlation_id = event_corr_id;
        pp.pred_act_id = act_id;
        pp.traj_id = traj_id;
        pp.target_node_id = target_node_id;
        pp.created_time = state_.native_time;
        pp.expected_time = state_.native_time + 1.0;
        pp.accept_window = 2.5;
        pp.horizon_step = 1;
        pp.prob_env = 0.5f;
        pp.uncertainty = 0.45f;
        std::memcpy(pp.z_pred, z_pred, sizeof(float) * DIM_TILE);
        std::memcpy(pp.y_pred, y_pred, sizeof(float) * D_OUT_V2);
        std::memcpy(pp.c_ctx, c_ctx, sizeof(float) * D_CTX_V2);

        for (auto& slot : state_.pending_preds) {
            if (!slot.valid) {
                slot = pp;
                return;
            }
        }
        if (state_.pending_preds.size() < state_.budget.max_pending_preds) {
            state_.pending_preds.push_back(pp);
        } else if (!state_.pending_preds.empty()) {
            // Overwrite oldest entry when pending buffer is full
            size_t oldest = 0;
            for (size_t i = 1; i < state_.pending_preds.size(); ++i) {
                if (state_.pending_preds[i].expected_time < state_.pending_preds[oldest].expected_time) {
                    oldest = i;
                }
            }
            state_.pending_preds[oldest] = pp;
        }
    }
};

} // namespace so19::continuum::v2
