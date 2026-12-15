#pragma once
// ============================================================================
// SynapticContinuum — ContinuumState 100% Full-State SC19V2 Serialization
// ============================================================================
// Serializes and deserializes EVERY mutable field of ContinuumState into
// split SC19V2 (core_payload + morpho_payload) byte streams with ZERO omitted
// state and ZERO struct-padding nondeterminism.
// ============================================================================

#include "continuum_types.hpp"
#include "so19_vivarium_common.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace so19::continuum {

namespace ser_detail {

inline void write_bool(so19viv::ByteWriter& w, bool v) {
    uint8_t b = v ? 1u : 0u;
    w.write_pod(b);
}

inline bool read_bool(so19viv::ByteReader& r) {
    uint8_t b = 0;
    r.read_pod(b);
    return b != 0;
}

inline void write_scalar_stats(so19viv::ByteWriter& w, const RunningScalarStats& rs) {
    w.write_pod(rs.n);
    w.write_pod(rs.mean);
    w.write_pod(rs.m2);
}

inline void read_scalar_stats(so19viv::ByteReader& r, RunningScalarStats& rs) {
    r.read_pod(rs.n);
    r.read_pod(rs.mean);
    r.read_pod(rs.m2);
}

inline void write_config(so19viv::ByteWriter& w, const ContinuumConfig& c) {
    w.write_pod(static_cast<int32_t>(c.k_active_segments));
    w.write_pod(static_cast<int32_t>(c.k_spatial_neighbors));
    w.write_pod(c.spatial_sigma);
    w.write_pod(c.mod_retrieval_gain);
    w.write_pod(c.mod_plasticity_gain);
    w.write_pod(c.retro_error_threshold);
    w.write_pod(static_cast<int32_t>(c.retro_max_depth));
    w.write_pod(c.growth_residual_thresh);
    w.write_pod(c.split_bimodal_thresh);
    w.write_pod(c.merge_equiv_thresh);
    w.write_pod(c.fatigue_decay);
    w.write_pod(c.quiet_consol_lr);
    w.write_pod(c.global_mod_override);
    write_bool(w, c.global_plasticity_frozen);
    write_bool(w, c.global_morphology_frozen);
    write_bool(w, c.enable_spatial_attention);
    write_bool(w, c.enable_retrospective);
    write_bool(w, c.enable_morphogenesis);
    write_bool(w, c.enable_quiet_endogenous);
    write_bool(w, c.enable_organs);
}

inline void read_config(so19viv::ByteReader& r, ContinuumConfig& c) {
    int32_t kas = 0, ksn = 0, rmd = 0;
    r.read_pod(kas);
    r.read_pod(ksn);
    c.k_active_segments = kas;
    c.k_spatial_neighbors = ksn;
    r.read_pod(c.spatial_sigma);
    r.read_pod(c.mod_retrieval_gain);
    r.read_pod(c.mod_plasticity_gain);
    r.read_pod(c.retro_error_threshold);
    r.read_pod(rmd);
    c.retro_max_depth = rmd;
    r.read_pod(c.growth_residual_thresh);
    r.read_pod(c.split_bimodal_thresh);
    r.read_pod(c.merge_equiv_thresh);
    r.read_pod(c.fatigue_decay);
    r.read_pod(c.quiet_consol_lr);
    r.read_pod(c.global_mod_override);
    c.global_plasticity_frozen = read_bool(r);
    c.global_morphology_frozen = read_bool(r);
    c.enable_spatial_attention = read_bool(r);
    c.enable_retrospective = read_bool(r);
    c.enable_morphogenesis = read_bool(r);
    c.enable_quiet_endogenous = read_bool(r);
    c.enable_organs = read_bool(r);
}

inline void write_metrics(so19viv::ByteWriter& w, const ContinuumMetrics& m) {
    w.write_pod(m.total_activations);
    w.write_pod(m.total_trajectories);
    w.write_pod(m.active_trajectories);
    w.write_pod(m.interrupted_trajectories);
    w.write_pod(m.reactivated_trajectories);
    w.write_pod(m.converged_trajectories);
    w.write_pod(m.retrospective_revisions);
    w.write_pod(m.alternative_branches);
    w.write_pod(m.quiet_recombinations);
    w.write_pod(m.active_nodes);
    w.write_pod(m.tentative_nodes);
    w.write_pod(m.dormant_nodes);
    w.write_pod(m.tombstone_nodes);
    w.write_pod(m.active_edges);
    w.write_pod(m.splits);
    w.write_pod(m.merges);
    w.write_pod(m.prunes);
    w.write_pod(m.dim_expansions);
    w.write_pod(m.mean_local_dim);
    w.write_pod(m.effective_rank);
    w.write_pod(m.organ_emissions);
    w.write_pod(m.organ_consultations);
    w.write_pod(m.seg_messages_sent);
    w.write_pod(m.seg_messages_delivered);
    w.write_pod(m.pred_cos_ema);
    w.write_pod(m.h2_cos_ema);
    w.write_pod(m.retro_gain_ema);
    w.write_pod(m.diversity_entropy);
    w.write_pod(m.weight_norm);
    write_bool(w, m.finite_ok);
}

inline void read_metrics(so19viv::ByteReader& r, ContinuumMetrics& m) {
    r.read_pod(m.total_activations);
    r.read_pod(m.total_trajectories);
    r.read_pod(m.active_trajectories);
    r.read_pod(m.interrupted_trajectories);
    r.read_pod(m.reactivated_trajectories);
    r.read_pod(m.converged_trajectories);
    r.read_pod(m.retrospective_revisions);
    r.read_pod(m.alternative_branches);
    r.read_pod(m.quiet_recombinations);
    r.read_pod(m.active_nodes);
    r.read_pod(m.tentative_nodes);
    r.read_pod(m.dormant_nodes);
    r.read_pod(m.tombstone_nodes);
    r.read_pod(m.active_edges);
    r.read_pod(m.splits);
    r.read_pod(m.merges);
    r.read_pod(m.prunes);
    r.read_pod(m.dim_expansions);
    r.read_pod(m.mean_local_dim);
    r.read_pod(m.effective_rank);
    r.read_pod(m.organ_emissions);
    r.read_pod(m.organ_consultations);
    r.read_pod(m.seg_messages_sent);
    r.read_pod(m.seg_messages_delivered);
    r.read_pod(m.pred_cos_ema);
    r.read_pod(m.h2_cos_ema);
    r.read_pod(m.retro_gain_ema);
    r.read_pod(m.diversity_entropy);
    r.read_pod(m.weight_norm);
    m.finite_ok = read_bool(r);
}

inline void write_region(so19viv::ByteWriter& w, const Region& reg) {
    w.write_pod(reg.region_id);
    w.write_pod(reg.law_mix);
    w.write_pod(reg.law_logits);
    w.write_pod(reg.hyst_accum);
    write_bool(w, reg.investigator_fixed);
    write_bool(w, reg.plasticity_frozen);
    write_bool(w, reg.morphology_frozen);
    w.write_pod(reg.omega);
    w.write_pod(reg.tau_sens);
    w.write_pod(reg.lr_scale);
    w.write_pod(reg.mod_local);
    w.write_pod(reg.ambient_state);
    w.write_pod(reg.phase_re);
    w.write_pod(reg.phase_im);
    w.write_pod(reg.err_ema);
    w.write_pod(reg.update_count);
}

inline void read_region(so19viv::ByteReader& r, Region& reg) {
    r.read_pod(reg.region_id);
    r.read_pod(reg.law_mix);
    r.read_pod(reg.law_logits);
    r.read_pod(reg.hyst_accum);
    reg.investigator_fixed = read_bool(r);
    reg.plasticity_frozen = read_bool(r);
    reg.morphology_frozen = read_bool(r);
    r.read_pod(reg.omega);
    r.read_pod(reg.tau_sens);
    r.read_pod(reg.lr_scale);
    r.read_pod(reg.mod_local);
    r.read_pod(reg.ambient_state);
    r.read_pod(reg.phase_re);
    r.read_pod(reg.phase_im);
    r.read_pod(reg.err_ema);
    r.read_pod(reg.update_count);
}

inline void write_slow_manifold(so19viv::ByteWriter& w, const SlowManifold& sm) {
    w.write_pod(sm.V);
    w.write_pod(sm.W);
    w.write_pod(sm.U);
    w.write_pod(sm.b);
    w.write_pod(sm.mV);
    w.write_pod(sm.vV);
    w.write_pod(sm.mW);
    w.write_pod(sm.vW);
    w.write_pod(sm.mU);
    w.write_pod(sm.vU);
    w.write_pod(sm.mb);
    w.write_pod(sm.vb);
    w.write_pod(sm.step_count);
    w.write_pod(sm.maturity);
}

inline void read_slow_manifold(so19viv::ByteReader& r, SlowManifold& sm) {
    r.read_pod(sm.V);
    r.read_pod(sm.W);
    r.read_pod(sm.U);
    r.read_pod(sm.b);
    r.read_pod(sm.mV);
    r.read_pod(sm.vV);
    r.read_pod(sm.mW);
    r.read_pod(sm.vW);
    r.read_pod(sm.mU);
    r.read_pod(sm.vU);
    r.read_pod(sm.mb);
    r.read_pod(sm.vb);
    r.read_pod(sm.step_count);
    r.read_pod(sm.maturity);
}

inline void write_organ(so19viv::ByteWriter& w, const OrganPort& op) {
    write_bool(w, op.attached);
    w.write_pod(op.port_id);
    w.write_pod(static_cast<uint8_t>(op.role));
    w.write_bytes(op.name, sizeof(op.name));
    w.write_pod(op.version);
    w.write_pod(op.trust_evidence);
    w.write_pod(op.trust_weight);
    w.write_pod(op.expr_threshold);
    w.write_pod(op.expr_habituation);
    w.write_pod(op.emit_count);
    w.write_pod(op.quiet_ticks);
    w.write_pod(op.consult_count);
    w.write_pod(op.align_gain);
    w.write_pod(op.last_proposal);
    write_bool(w, op.proposal_pending);
    w.write_pod(op.proposal_tick);
}

inline void read_organ(so19viv::ByteReader& r, OrganPort& op) {
    op.attached = read_bool(r);
    r.read_pod(op.port_id);
    uint8_t role_u = 0;
    r.read_pod(role_u);
    op.role = static_cast<OrganRole>(role_u);
    r.read_bytes(op.name, sizeof(op.name));
    r.read_pod(op.version);
    r.read_pod(op.trust_evidence);
    r.read_pod(op.trust_weight);
    r.read_pod(op.expr_threshold);
    r.read_pod(op.expr_habituation);
    r.read_pod(op.emit_count);
    r.read_pod(op.quiet_ticks);
    r.read_pod(op.consult_count);
    r.read_pod(op.align_gain);
    r.read_pod(op.last_proposal);
    op.proposal_pending = read_bool(r);
    r.read_pod(op.proposal_tick);
}

inline void write_activation(so19viv::ByteWriter& w, const Activation& a) {
    w.write_pod(a.act_id);
    w.write_pod(a.traj_id);
    w.write_pod(a.parent_act_id);
    w.write_pod(a.alt_parent_act_id);
    w.write_pod(a.tick);
    w.write_pod(a.phys_time);
    w.write_pod(a.node_id);
    w.write_pod(a.segment_id);
    w.write_pod(a.law_version);
    w.write_pod(a.geom_version);
    w.write_pod(static_cast<uint8_t>(a.provenance));
    write_bool(w, a.has_input);
    write_bool(w, a.has_ctx);
    write_bool(w, a.has_outcome);
    write_bool(w, a.interrupted);
    write_bool(w, a.reactivated);
    write_bool(w, a.revised);
    w.write_pod(a.energy);
    w.write_pod(a.phase_re);
    w.write_pod(a.phase_im);
    w.write_pod(a.uncertainty);
    w.write_pod(a.priority);
    w.write_pod(a.consequence_mag);
    w.write_pod(a.credit_weight);
    w.write_pod(a.x_obs);
    w.write_pod(a.c_obs);
    w.write_pod(a.h_carry);
    w.write_pod(a.m_snap);
    w.write_pod(a.y_pred);
    w.write_pod(a.y_outcome);
}

inline void read_activation(so19viv::ByteReader& r, Activation& a) {
    r.read_pod(a.act_id);
    r.read_pod(a.traj_id);
    r.read_pod(a.parent_act_id);
    r.read_pod(a.alt_parent_act_id);
    r.read_pod(a.tick);
    r.read_pod(a.phys_time);
    r.read_pod(a.node_id);
    r.read_pod(a.segment_id);
    r.read_pod(a.law_version);
    r.read_pod(a.geom_version);
    uint8_t prov_u = 0;
    r.read_pod(prov_u);
    a.provenance = static_cast<Provenance>(prov_u);
    a.has_input = read_bool(r);
    a.has_ctx = read_bool(r);
    a.has_outcome = read_bool(r);
    a.interrupted = read_bool(r);
    a.reactivated = read_bool(r);
    a.revised = read_bool(r);
    r.read_pod(a.energy);
    r.read_pod(a.phase_re);
    r.read_pod(a.phase_im);
    r.read_pod(a.uncertainty);
    r.read_pod(a.priority);
    r.read_pod(a.consequence_mag);
    r.read_pod(a.credit_weight);
    r.read_pod(a.x_obs);
    r.read_pod(a.c_obs);
    r.read_pod(a.h_carry);
    r.read_pod(a.m_snap);
    r.read_pod(a.y_pred);
    r.read_pod(a.y_outcome);
}

inline void write_future_branch(so19viv::ByteWriter& w, const FutureBranch& fb) {
    write_bool(w, fb.valid);
    write_bool(w, fb.is_dead_end);
    w.write_pod(fb.prob);
    w.write_pod(fb.priority);
    w.write_pod(fb.node_path);
    w.write_pod(fb.y_horizons);
}

inline void read_future_branch(so19viv::ByteReader& r, FutureBranch& fb) {
    fb.valid = read_bool(r);
    fb.is_dead_end = read_bool(r);
    r.read_pod(fb.prob);
    r.read_pod(fb.priority);
    r.read_pod(fb.node_path);
    r.read_pod(fb.y_horizons);
}

inline void write_trajectory(so19viv::ByteWriter& w, const Trajectory& t) {
    w.write_pod(t.traj_id);
    w.write_pod(t.root_act_id);
    w.write_pod(t.head_act_id);
    w.write_pod(t.branched_from_act_id);
    w.write_pod(t.converged_into_traj_id);
    w.write_pod(t.created_tick);
    w.write_pod(t.last_active_tick);
    w.write_pod(t.length);
    w.write_pod(t.revision_count);
    w.write_pod(static_cast<uint8_t>(t.status));
    w.write_pod(t.carried_ctx);
    w.write_pod(t.mod_summary);
    w.write_pod(t.cumulative_surprise);
    w.write_pod(t.reactivation_score);
    for (int b = 0; b < K_BRANCHES; ++b) {
        write_future_branch(w, t.future_branches[b]);
    }
}

inline void read_trajectory(so19viv::ByteReader& r, Trajectory& t) {
    r.read_pod(t.traj_id);
    r.read_pod(t.root_act_id);
    r.read_pod(t.head_act_id);
    r.read_pod(t.branched_from_act_id);
    r.read_pod(t.converged_into_traj_id);
    r.read_pod(t.created_tick);
    r.read_pod(t.last_active_tick);
    r.read_pod(t.length);
    r.read_pod(t.revision_count);
    uint8_t st_u = 0;
    r.read_pod(st_u);
    t.status = static_cast<TrajectoryStatus>(st_u);
    r.read_pod(t.carried_ctx);
    r.read_pod(t.mod_summary);
    r.read_pod(t.cumulative_surprise);
    r.read_pod(t.reactivation_score);
    for (int b = 0; b < K_BRANCHES; ++b) {
        read_future_branch(r, t.future_branches[b]);
    }
}

inline void write_node(so19viv::ByteWriter& w, const Node& nd) {
    w.write_pod(nd.node_id);
    w.write_pod(nd.segment_id);
    w.write_pod(nd.geom_version);
    w.write_pod(nd.remap_target);
    w.write_pod(static_cast<uint8_t>(nd.status));
    w.write_pod(nd.w_x);
    w.write_pod(nd.w_c);
    w.write_pod(nd.embed);
    write_bool(w, nd.has_ctx);
    w.write_pod(static_cast<int32_t>(nd.local_dim));
    w.write_pod(nd.subspace);
    w.write_pod(nd.subspace_var);
    w.write_pod(nd.y_proto);
    w.write_pod(nd.y_alt);
    w.write_pod(nd.alt_weight);
    w.write_pod(nd.W_local);
    w.write_pod(nd.region_weights);
    for (int i = 0; i < MAX_NODE_REFS; ++i) {
        w.write_pod(nd.hist_refs[i].act_id);
        w.write_pod(nd.hist_refs[i].traj_id);
        w.write_pod(nd.hist_refs[i].slab_slot);
        w.write_pod(nd.hist_refs[i].tick);
    }
    w.write_pod(nd.ref_head);
    w.write_pod(nd.ref_count);
    w.write_pod(nd.maturity);
    w.write_pod(nd.meta_tag);
    w.write_pod(nd.fatigue);
    w.write_pod(nd.spread_ema);
    w.write_pod(nd.err_ema);
    w.write_pod(nd.residual_consistency);
    w.write_pod(nd.mean_err_vec);
    w.write_pod(nd.mag_ema);
    w.write_pod(nd.hit_count);
    w.write_pod(nd.first_hit_tick);
    w.write_pod(nd.last_hit_tick);
}

inline void read_node(so19viv::ByteReader& r, Node& nd) {
    r.read_pod(nd.node_id);
    r.read_pod(nd.segment_id);
    r.read_pod(nd.geom_version);
    r.read_pod(nd.remap_target);
    uint8_t st_u = 0;
    r.read_pod(st_u);
    nd.status = static_cast<NodeStatus>(st_u);
    r.read_pod(nd.w_x);
    r.read_pod(nd.w_c);
    r.read_pod(nd.embed);
    nd.has_ctx = read_bool(r);
    int32_t ld = 2;
    r.read_pod(ld);
    nd.local_dim = ld;
    r.read_pod(nd.subspace);
    r.read_pod(nd.subspace_var);
    r.read_pod(nd.y_proto);
    r.read_pod(nd.y_alt);
    r.read_pod(nd.alt_weight);
    r.read_pod(nd.W_local);
    r.read_pod(nd.region_weights);
    for (int i = 0; i < MAX_NODE_REFS; ++i) {
        r.read_pod(nd.hist_refs[i].act_id);
        r.read_pod(nd.hist_refs[i].traj_id);
        r.read_pod(nd.hist_refs[i].slab_slot);
        r.read_pod(nd.hist_refs[i].tick);
    }
    r.read_pod(nd.ref_head);
    r.read_pod(nd.ref_count);
    r.read_pod(nd.maturity);
    r.read_pod(nd.meta_tag);
    r.read_pod(nd.fatigue);
    r.read_pod(nd.spread_ema);
    r.read_pod(nd.err_ema);
    r.read_pod(nd.residual_consistency);
    r.read_pod(nd.mean_err_vec);
    r.read_pod(nd.mag_ema);
    r.read_pod(nd.hit_count);
    r.read_pod(nd.first_hit_tick);
    r.read_pod(nd.last_hit_tick);
}

inline void write_edge(so19viv::ByteWriter& w, const Edge& e) {
    write_bool(w, e.active);
    w.write_pod(e.src_node);
    w.write_pod(e.dst_node);
    w.write_pod(static_cast<uint8_t>(e.kind));
    w.write_pod(e.weight);
    w.write_pod(e.eligibility);
    w.write_pod(e.usage_ema);
    w.write_pod(e.age);
}

inline void read_edge(so19viv::ByteReader& r, Edge& e) {
    e.active = read_bool(r);
    r.read_pod(e.src_node);
    r.read_pod(e.dst_node);
    uint8_t k = 0;
    r.read_pod(k);
    e.kind = static_cast<EdgeKind>(k);
    r.read_pod(e.weight);
    r.read_pod(e.eligibility);
    r.read_pod(e.usage_ema);
    r.read_pod(e.age);
}

inline void write_segment(so19viv::ByteWriter& w, const PhysicalSegment& seg) {
    w.write_pod(seg.seg_id);
    w.write_pod(seg.active_node_count);
    w.write_pod(seg.activity_energy);
    w.write_pod(seg.last_active_score);
    w.write_pod(seg.last_active_tick);
    w.write_pod(seg.centroid);
    w.write_pod(seg.inbox_accum);
    w.write_pod(seg.inbox_energy);
}

inline void read_segment(so19viv::ByteReader& r, PhysicalSegment& seg) {
    r.read_pod(seg.seg_id);
    r.read_pod(seg.active_node_count);
    r.read_pod(seg.activity_energy);
    r.read_pod(seg.last_active_score);
    r.read_pod(seg.last_active_tick);
    r.read_pod(seg.centroid);
    r.read_pod(seg.inbox_accum);
    r.read_pod(seg.inbox_energy);
}

inline void write_seg_msg(so19viv::ByteWriter& w, const SegmentMessage& m) {
    write_bool(w, m.valid);
    w.write_pod(m.src_seg);
    w.write_pod(m.dst_seg);
    w.write_pod(m.act_id);
    w.write_pod(m.delivery_tick);
    w.write_pod(m.weight);
    w.write_pod(m.phase_re);
    w.write_pod(m.phase_im);
    w.write_pod(m.payload);
}

inline void read_seg_msg(so19viv::ByteReader& r, SegmentMessage& m) {
    m.valid = read_bool(r);
    r.read_pod(m.src_seg);
    r.read_pod(m.dst_seg);
    r.read_pod(m.act_id);
    r.read_pod(m.delivery_tick);
    r.read_pod(m.weight);
    r.read_pod(m.phase_re);
    r.read_pod(m.phase_im);
    r.read_pod(m.payload);
}

inline void write_exception(so19viv::ByteWriter& w, const ExceptionEntry& ex) {
    write_bool(w, ex.valid);
    w.write_pod(ex.node_id);
    w.write_pod(ex.x_proto);
    w.write_pod(ex.c_proto);
    w.write_pod(ex.y_outcome);
    w.write_pod(ex.spread_ema);
    w.write_pod(ex.mag_ema);
    w.write_pod(ex.hit_count);
    w.write_pod(ex.first_tick);
    w.write_pod(ex.last_tick);
}

inline void read_exception(so19viv::ByteReader& r, ExceptionEntry& ex) {
    ex.valid = read_bool(r);
    r.read_pod(ex.node_id);
    r.read_pod(ex.x_proto);
    r.read_pod(ex.c_proto);
    r.read_pod(ex.y_outcome);
    r.read_pod(ex.spread_ema);
    r.read_pod(ex.mag_ema);
    r.read_pod(ex.hit_count);
    r.read_pod(ex.first_tick);
    r.read_pod(ex.last_tick);
}

} // namespace ser_detail

// Serialize core scalars, RNG, config, metrics, regions, slow_manifold, organs
inline void serialize_continuum_core(const ContinuumState& st, so19viv::ByteWriter& w) {
    w.write_pod(st.tick);
    w.write_pod(st.phys_time);
    w.write_pod(st.geom_version);
    w.write_pod(st.law_version);
    w.write_pod(st.rng.s);

    ser_detail::write_config(w, st.cfg);
    ser_detail::write_metrics(w, st.metrics);
    ser_detail::write_scalar_stats(w, st.mag_stats);
    ser_detail::write_scalar_stats(w, st.err_stats);

    w.write_pod(st.global_mod);
    w.write_pod(st.ambient_ctx);
    w.write_pod(st.current_traj_id);
    w.write_pod(st.last_act_id);
    w.write_pod(st.last_act_slot);

    w.write_pod(st.next_act_id);
    w.write_pod(st.next_traj_id);
    w.write_pod(st.next_node_id);

    for (int r = 0; r < MAX_REGIONS; ++r) {
        ser_detail::write_region(w, st.regions[r]);
    }
    ser_detail::write_slow_manifold(w, st.slow_manifold);
    for (int p = 0; p < MAX_ORGANS; ++p) {
        ser_detail::write_organ(w, st.organs[p]);
    }
}

inline void deserialize_continuum_core(so19viv::ByteReader& r, ContinuumState& st) {
    r.read_pod(st.tick);
    r.read_pod(st.phys_time);
    r.read_pod(st.geom_version);
    r.read_pod(st.law_version);
    r.read_pod(st.rng.s);

    ser_detail::read_config(r, st.cfg);
    ser_detail::read_metrics(r, st.metrics);
    ser_detail::read_scalar_stats(r, st.mag_stats);
    ser_detail::read_scalar_stats(r, st.err_stats);

    r.read_pod(st.global_mod);
    r.read_pod(st.ambient_ctx);
    r.read_pod(st.current_traj_id);
    r.read_pod(st.last_act_id);
    r.read_pod(st.last_act_slot);
    if (st.last_act_slot >= static_cast<uint32_t>(MAX_ACTIVATIONS)) {
        throw std::runtime_error("SC19V2 Continuum invalid last_act_slot");
    }

    r.read_pod(st.next_act_id);
    r.read_pod(st.next_traj_id);
    r.read_pod(st.next_node_id);

    for (int i = 0; i < MAX_REGIONS; ++i) {
        ser_detail::read_region(r, st.regions[i]);
    }
    ser_detail::read_slow_manifold(r, st.slow_manifold);
    for (int p = 0; p < MAX_ORGANS; ++p) {
        ser_detail::read_organ(r, st.organs[p]);
    }
}

// Serialize dynamic morphology: act_slab, seen_stamp, trajectories, nodes, remaps, edges, segments, seg_queue, exceptions
inline void serialize_continuum_morpho(const ContinuumState& st, so19viv::ByteWriter& w) {
    w.write_pod(st.obs_act_cursor);
    w.write_pod(st.img_act_cursor);
    w.write_pod(st.current_stamp);
    w.write_pod(st.seen_stamp);

    // Activation slab (all non-empty slots)
    uint32_t n_acts = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_ACTIVATIONS); ++i) {
        if (st.act_slab[i].act_id != 0) n_acts++;
    }
    w.write_pod(n_acts);
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_ACTIVATIONS); ++i) {
        if (st.act_slab[i].act_id != 0) {
            w.write_pod(i);
            ser_detail::write_activation(w, st.act_slab[i]);
        }
    }

    // Trajectories (all non-empty slots)
    uint32_t n_trajs = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_TRAJECTORIES); ++i) {
        if (st.trajectories[i].traj_id != 0 || st.trajectories[i].status != TrajectoryStatus::EMPTY) {
            n_trajs++;
        }
    }
    w.write_pod(n_trajs);
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_TRAJECTORIES); ++i) {
        if (st.trajectories[i].traj_id != 0 || st.trajectories[i].status != TrajectoryStatus::EMPTY) {
            w.write_pod(i);
            ser_detail::write_trajectory(w, st.trajectories[i]);
        }
    }

    // Nodes (all non-UNUSED slots)
    uint32_t n_nodes = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_NODES); ++i) {
        const Node& nd = st.nodes[i];
        if (nd.status != NodeStatus::UNUSED || nd.hit_count > 0 || nd.ref_count > 0) {
            n_nodes++;
        }
    }
    w.write_pod(n_nodes);
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_NODES); ++i) {
        const Node& nd = st.nodes[i];
        if (nd.status != NodeStatus::UNUSED || nd.hit_count > 0 || nd.ref_count > 0) {
            w.write_pod(i);
            ser_detail::write_node(w, nd);
        }
    }

    // Versioned NodeRemaps
    uint32_t n_remaps = static_cast<uint32_t>(st.remaps.size());
    w.write_pod(n_remaps);
    for (uint32_t i = 0; i < n_remaps; ++i) {
        const NodeRemap& rm = st.remaps[i];
        w.write_pod(rm.old_node_id);
        w.write_pod(rm.new_node_id);
        w.write_pod(rm.from_geom_version);
        w.write_pod(rm.to_geom_version);
        w.write_pod(rm.tick);
    }

    // Edges (all active edges)
    uint32_t n_edges = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_EDGES); ++i) {
        if (st.edges[i].active) n_edges++;
    }
    w.write_pod(n_edges);
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_EDGES); ++i) {
        if (st.edges[i].active) {
            w.write_pod(i);
            ser_detail::write_edge(w, st.edges[i]);
        }
    }

    // Physical segments
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        ser_detail::write_segment(w, st.segments[s]);
    }

    // Async cross-segment message queue
    w.write_pod(st.seg_q_head);
    w.write_pod(st.seg_q_count);
    for (int q = 0; q < SEG_MSG_CAP; ++q) {
        ser_detail::write_seg_msg(w, st.seg_queue[q]);
    }

    // Protected ExceptionEntry bank
    uint32_t n_excs = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_EXCEPTIONS); ++i) {
        if (st.exceptions[i].valid) n_excs++;
    }
    w.write_pod(n_excs);
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_EXCEPTIONS); ++i) {
        if (st.exceptions[i].valid) {
            w.write_pod(i);
            ser_detail::write_exception(w, st.exceptions[i]);
        }
    }
}

inline void deserialize_continuum_morpho(so19viv::ByteReader& r, ContinuumState& st) {
    for (auto& a : st.act_slab) a = Activation{};
    for (auto& t : st.trajectories) t = Trajectory{};
    for (auto& nd : st.nodes) nd = Node{};
    st.remaps.clear();
    for (auto& ed : st.edges) ed = Edge{};
    for (auto& msg : st.seg_queue) msg = SegmentMessage{};
    for (auto& ex : st.exceptions) ex = ExceptionEntry{};

    r.read_pod(st.obs_act_cursor);
    r.read_pod(st.img_act_cursor);
    if (st.obs_act_cursor >= static_cast<uint32_t>(OBS_ACT_LIMIT) ||
        st.img_act_cursor >= static_cast<uint32_t>(MAX_ACTIVATIONS - OBS_ACT_LIMIT)) {
        throw std::runtime_error("SC19V2 Continuum invalid activation slab cursors");
    }
    r.read_pod(st.current_stamp);
    r.read_pod(st.seen_stamp);

    uint32_t n_acts = 0;
    r.read_pod(n_acts);
    if (n_acts > static_cast<uint32_t>(MAX_ACTIVATIONS)) {
        throw std::runtime_error("SC19V2 Continuum invalid activation count");
    }
    for (uint32_t k = 0; k < n_acts; ++k) {
        uint32_t idx = 0;
        r.read_pod(idx);
        if (idx >= static_cast<uint32_t>(MAX_ACTIVATIONS)) {
            throw std::runtime_error("SC19V2 Continuum invalid activation slot index");
        }
        ser_detail::read_activation(r, st.act_slab[idx]);
    }

    uint32_t n_trajs = 0;
    r.read_pod(n_trajs);
    if (n_trajs > static_cast<uint32_t>(MAX_TRAJECTORIES)) {
        throw std::runtime_error("SC19V2 Continuum invalid trajectory count");
    }
    for (uint32_t k = 0; k < n_trajs; ++k) {
        uint32_t idx = 0;
        r.read_pod(idx);
        if (idx >= static_cast<uint32_t>(MAX_TRAJECTORIES)) {
            throw std::runtime_error("SC19V2 Continuum invalid trajectory index");
        }
        ser_detail::read_trajectory(r, st.trajectories[idx]);
    }

    uint32_t n_nodes = 0;
    r.read_pod(n_nodes);
    if (n_nodes > static_cast<uint32_t>(MAX_NODES)) {
        throw std::runtime_error("SC19V2 Continuum invalid node count");
    }
    for (uint32_t k = 0; k < n_nodes; ++k) {
        uint32_t idx = 0;
        r.read_pod(idx);
        if (idx >= static_cast<uint32_t>(MAX_NODES)) {
            throw std::runtime_error("SC19V2 Continuum invalid node index");
        }
        ser_detail::read_node(r, st.nodes[idx]);
    }

    uint32_t n_remaps = 0;
    r.read_pod(n_remaps);
    if (n_remaps > (1u << 20)) {
        throw std::runtime_error("SC19V2 Continuum invalid remap count");
    }
    st.remaps.resize(n_remaps);
    for (uint32_t i = 0; i < n_remaps; ++i) {
        r.read_pod(st.remaps[i].old_node_id);
        r.read_pod(st.remaps[i].new_node_id);
        r.read_pod(st.remaps[i].from_geom_version);
        r.read_pod(st.remaps[i].to_geom_version);
        r.read_pod(st.remaps[i].tick);
    }

    uint32_t n_edges = 0;
    r.read_pod(n_edges);
    if (n_edges > static_cast<uint32_t>(MAX_EDGES)) {
        throw std::runtime_error("SC19V2 Continuum invalid edge count");
    }
    for (uint32_t k = 0; k < n_edges; ++k) {
        uint32_t idx = 0;
        r.read_pod(idx);
        if (idx >= static_cast<uint32_t>(MAX_EDGES)) {
            throw std::runtime_error("SC19V2 Continuum invalid edge index");
        }
        ser_detail::read_edge(r, st.edges[idx]);
    }

    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        ser_detail::read_segment(r, st.segments[s]);
    }

    r.read_pod(st.seg_q_head);
    r.read_pod(st.seg_q_count);
    if (st.seg_q_head >= static_cast<uint32_t>(SEG_MSG_CAP) ||
        st.seg_q_count > static_cast<uint32_t>(SEG_MSG_CAP)) {
        throw std::runtime_error("SC19V2 Continuum invalid seg_queue cursors");
    }
    for (int q = 0; q < SEG_MSG_CAP; ++q) {
        ser_detail::read_seg_msg(r, st.seg_queue[q]);
    }

    uint32_t n_excs = 0;
    r.read_pod(n_excs);
    if (n_excs > static_cast<uint32_t>(MAX_EXCEPTIONS)) {
        throw std::runtime_error("SC19V2 Continuum invalid exception count");
    }
    for (uint32_t k = 0; k < n_excs; ++k) {
        uint32_t idx = 0;
        r.read_pod(idx);
        if (idx >= static_cast<uint32_t>(MAX_EXCEPTIONS)) {
            throw std::runtime_error("SC19V2 Continuum invalid exception index");
        }
        ser_detail::read_exception(r, st.exceptions[idx]);
    }
}

} // namespace so19::continuum
