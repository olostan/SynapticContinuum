#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore Unified Engine (v1.0)
// ============================================================================
// Wires all 4 ContinuumCore modules into ONE living computational medium:
//   - continuum_types.hpp           (shared primitives & ContinuumState)
//   - continuum_attention.hpp       (sparse segment routing, 4-source context,
//                                    spatial+mod attention, multi-horizon branches)
//   - continuum_retrospective.hpp   (first-class Activation, Trajectory lifecycle,
//                                    retrospective DAG blame & counterfactual branch)
//   - continuum_morpho.hpp          (N_0=6 seed, SlowManifold, Oja subspace/dim,
//                                    metaplasticity, ExceptionEntry, split/merge/remap)
//   - continuum_regions_organs.hpp  (4 overlapping fluid regions, 5 laws, sparse
//                                    async segment msgs, quiet step, 3 organ ports)
// ============================================================================

#include "continuum_types.hpp"
#include "continuum_attention.hpp"
#include "continuum_retrospective.hpp"
#include "continuum_morpho.hpp"
#include "continuum_regions_organs.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace so19::continuum {

class ContinuumEngine {
public:
    ContinuumState st{};

    struct PredictResult {
        AgentPrediction pred{};
        AttentionResult attn{};
        std::vector<uint32_t> active_segs{};
        std::array<float, D_CARRY> h_carry{};
    };

    void init(uint64_t seed) {
        init_minimal_seed(st, seed);
        init_regions_segments_organs(st);
        detail::refresh_segments_and_metrics(st, 0);
    }

    // Strictly leak-free prediction: NEVER reads y_obs, has_consequence, or consequence_mag
    PredictResult predict_detailed(const AgentInput& raw_in) {
        PredictResult out{};

        AgentInput obs_only{};
        obs_only.has_input = raw_in.has_input;
        obs_only.x_obs = raw_in.x_obs;
        obs_only.c_obs = raw_in.c_obs;
        obs_only.has_consequence = false;
        obs_only.y_obs.fill(0.0f);
        obs_only.consequence_mag = 0.0f;

        if (!obs_only.has_input) {
            return out;
        }

        const bool c_present = (norm2<D_CTX>(obs_only.c_obs) > 1e-5f);
        select_active_segments(st, obs_only.x_obs, obs_only.c_obs, out.active_segs);

        const Activation* parent_act = st.find_activation(st.last_act_id, st.last_act_slot);
        out.h_carry = reconstruct_context(st, obs_only.x_obs, obs_only.c_obs, parent_act);
        out.attn = historical_associative_attention(
            st, out.active_segs, obs_only.x_obs, obs_only.c_obs, out.h_carry, c_present);

        out.pred.y_pred_1 = out.attn.y_attn_1;
        out.pred.y_pred_2 = out.attn.y_attn_2;
        out.pred.p_mode1 = out.attn.p_mode1;
        out.pred.uncertainty = out.attn.uncertainty;
        out.pred.priority = out.attn.priority;

        // Check ExceptionEntry bank for rare high-significance encounters
        int best_ex = -1;
        float best_ex_d2 = 1e9f;
        for (int i = 0; i < MAX_EXCEPTIONS; ++i) {
            const ExceptionEntry& ex = st.exceptions[i];
            if (!ex.valid) continue;
            float dx = detail::sq_dist<D_OBS>(obs_only.x_obs, ex.x_proto);
            float dc = c_present ? detail::sq_dist<D_CTX>(obs_only.c_obs, ex.c_proto) : 0.18f;
            float d2 = dx + dc;
            if (d2 < best_ex_d2) {
                best_ex_d2 = d2;
                best_ex = i;
            }
        }

        if (best_ex >= 0 && best_ex_d2 < 0.25f) {
            const ExceptionEntry& ex = st.exceptions[best_ex];
            float sig = std::max(0.06f, ex.spread_ema);
            float sharp = std::exp(-best_ex_d2 / (2.0f * sig * sig));
            float exc_w = clampf(0.45f + 0.50f * sharp, 0.0f, 0.95f);
            for (int o = 0; o < D_OUT; ++o) {
                out.pred.y_pred_1[o] = (1.0f - exc_w) * out.pred.y_pred_1[o] + exc_w * ex.y_outcome[o];
            }
            float emp_rate = clampf(
                static_cast<float>(ex.hit_count) /
                    std::max(60.0f, static_cast<float>(st.metrics.total_activations + 25ULL)),
                0.01f, 0.20f);
            out.pred.p_mode1 = emp_rate;
            float mag_z = st.mag_stats.zscore(ex.mag_ema);
            out.pred.priority = clampf(
                std::max(out.pred.priority, 0.72f + 0.10f * sigmoidf(mag_z)),
                0.70f, 1.0f);
        } else if (c_present && st.slow_manifold.maturity > 0.05f) {
            // Distance-calibrated F / SlowManifold generalization blend
            std::array<float, D_OUT> y_sm = slow_manifold_predict(
                st.slow_manifold, obs_only.x_obs, obs_only.c_obs);
            float d2_anchor = out.attn.valid ? out.attn.best_node_dist2 : 1.0f;
            float gate_f = out.attn.valid ? std::exp(-(d2_anchor * d2_anchor) / (2.0f * 0.28f * 0.28f)) : 0.0f;
            if (out.attn.matched_hist_count == 0) gate_f *= 0.35f;
            float sm_w = clampf((1.0f - gate_f) * st.slow_manifold.maturity, 0.0f, 0.92f);
            for (int o = 0; o < D_OUT; ++o) {
                out.pred.y_pred_1[o] = (1.0f - sm_w) * out.pred.y_pred_1[o] + sm_w * y_sm[o];
            }
        }

        normalize_inplace<D_OUT>(out.pred.y_pred_1);
        normalize_inplace<D_OUT>(out.pred.y_pred_2);

        // Populate coherent multi-horizon FutureBranches (h+1, h+2, h+3)
        Trajectory* cur_tr = st.find_trajectory(st.current_traj_id);
        if (cur_tr != nullptr && cur_tr->status == TrajectoryStatus::ACTIVE && out.attn.valid) {
            generate_multihorizon_branches(
                st, cur_tr, out.attn.best_node_id, obs_only.x_obs, obs_only.c_obs, out.attn);
            if (cur_tr->future_branches[0].valid) {
                out.pred.y_horizon2 = cur_tr->future_branches[0].y_horizons[1];
            } else {
                out.pred.y_horizon2 = out.pred.y_pred_1;
            }
        } else {
            out.pred.y_horizon2 = out.pred.y_pred_1;
        }
        normalize_inplace<D_OUT>(out.pred.y_horizon2);

        return out;
    }

    std::pair<AgentPrediction, AttentionResult> predict(const AgentInput& obs_only) {
        PredictResult r = predict_detailed(obs_only);
        return {r.pred, r.attn};
    }

    // Unified single-tick living medium update; returns leak-free pre-outcome prediction
    AgentPrediction step(const AgentInput& in) {
        if (!in.has_input) {
            endogenous_quiet_step(st);
            step_regions_and_segments(
                st, {}, static_cast<uint32_t>(MAX_NODES),
                std::array<float, D_OBS>{}, std::array<float, D_CTX>{},
                0.0f, 0.0f, 0.0f, st.global_mod[MOD_UNCERTAINTY], false);

            AgentPrediction quiet_pred{};
            if (const Trajectory* tr = st.find_trajectory(st.current_traj_id)) {
                if (tr->future_branches[0].valid) {
                    quiet_pred.y_pred_1 = tr->future_branches[0].y_horizons[0];
                    quiet_pred.y_pred_2 = tr->future_branches[1].valid
                        ? tr->future_branches[1].y_horizons[0]
                        : quiet_pred.y_pred_1;
                    quiet_pred.y_horizon2 = tr->future_branches[0].y_horizons[1];
                    quiet_pred.p_mode1 = tr->future_branches[0].prob;
                    quiet_pred.priority = tr->future_branches[0].priority;
                }
            }
            step_organs(st, in, quiet_pred, 0.0f);
            detail::refresh_segments_and_metrics(st, static_cast<uint32_t>(MAX_NODES));
            st.tick++;
            st.phys_time += 1.0;
            return quiet_pred;
        }

        // Retire stale pre-quiet active trajectory so new episode starts/reactivates cleanly
        if (Trajectory* prev_tr = st.find_trajectory(st.current_traj_id)) {
            if (prev_tr->status == TrajectoryStatus::ACTIVE &&
                st.tick > prev_tr->last_active_tick &&
                (st.tick - prev_tr->last_active_tick) > 16ULL) {
                prev_tr->status = TrajectoryStatus::DORMANT;
                if (st.metrics.active_trajectories > 0) st.metrics.active_trajectories--;
                st.current_traj_id = 0;
            }
        }

        // 1. Leak-free online prediction
        PredictResult pr = predict_detailed(in);

        uint32_t prev_nid = static_cast<uint32_t>(MAX_NODES);
        if (const Activation* prev_a = st.find_activation(st.last_act_id, st.last_act_slot)) {
            prev_nid = st.resolve_node_id(prev_a->node_id);
        }

        uint32_t best_nid = pr.attn.valid ? st.resolve_node_id(pr.attn.best_node_id) : 0u;
        if (best_nid >= static_cast<uint32_t>(MAX_NODES)) best_nid = 0u;
        uint32_t seg_id = st.nodes[best_nid].segment_id;

        // 2. First-class Activation entity
        uint32_t act_slot = create_and_link_activation(
            st, best_nid, seg_id, Provenance::OBSERVED, in,
            pr.h_carry, pr.pred.y_pred_1, pr.pred.uncertainty, pr.pred.priority);

        // 3. Living Trajectory lifecycle (interruption, reactivation, convergence)
        manage_trajectory_lifecycle(st, act_slot, best_nid, pr.h_carry);

        if (prev_nid < static_cast<uint32_t>(MAX_NODES) && prev_nid != best_nid) {
            EdgeKind ek = (st.nodes[prev_nid].segment_id == st.nodes[best_nid].segment_id)
                ? EdgeKind::STRUCTURAL
                : EdgeKind::CROSS_SEGMENT_SPARSE;
            detail::add_or_refresh_edge(st, prev_nid, best_nid, ek, 0.45f);
        }

        // 4. Prediction error & retrospective credit revision / counterfactual branching
        const bool c_present = (norm2<D_CTX>(in.c_obs) > 1e-5f);
        float pred_err = 0.0f;
        if (in.has_consequence) {
            float cos_o = cosine_sim<D_OUT>(pr.pred.y_pred_1, in.y_obs);
            pred_err = clampf(1.0f - cos_o, 0.0f, 2.0f);
            if (st.metrics.total_activations <= 1ULL) {
                st.metrics.pred_cos_ema = cos_o;
            } else {
                st.metrics.pred_cos_ema = 0.96f * st.metrics.pred_cos_ema + 0.04f * cos_o;
            }

            float h2_cos = cosine_sim<D_OUT>(pr.pred.y_horizon2, in.y_obs);
            if (st.metrics.total_activations <= 1ULL) {
                st.metrics.h2_cos_ema = h2_cos;
            } else {
                st.metrics.h2_cos_ema = 0.97f * st.metrics.h2_cos_ema + 0.03f * h2_cos;
            }

            int revised = retrospective_revise_and_branch(st, act_slot, pred_err, in.y_obs);
            if (revised > 0) {
                st.metrics.retro_gain_ema = 0.90f * st.metrics.retro_gain_ema + 0.10f * pred_err;
            }
        }

        float novelty = pr.attn.valid
            ? clampf(std::sqrt(std::max(0.0f, pr.attn.best_node_dist2)), 0.0f, 2.0f)
            : 1.0f;

        // 5. Node geometry, plasticity, SlowManifold & Morphogenesis
        if (in.has_consequence) {
            update_node_geometry_and_plasticity(
                st, best_nid, in.x_obs, in.c_obs, c_present, in.y_obs, in.consequence_mag, pred_err);

            if (c_present && in.consequence_mag >= 0.75f && in.consequence_mag < 3.0f &&
                !st.cfg.global_plasticity_frozen) {
                float sm_lr = 0.0020f * st.regions[3].lr_scale *
                    clampf(1.0f + st.cfg.mod_plasticity_gain * st.global_mod[MOD_CONSOL_DRIVE], 0.5f, 2.0f);
                slow_manifold_update(st, in.x_obs, in.c_obs, in.y_obs, sm_lr);
            }

            morphogenetic_step(
                st, best_nid, in.x_obs, in.c_obs, c_present, in.y_obs, in.consequence_mag, pred_err);
        } else {
            morphogenetic_step(
                st, static_cast<uint32_t>(MAX_NODES), in.x_obs, in.c_obs, c_present, in.y_obs, 0.0f, 0.0f);
            detail::refresh_segments_and_metrics(st, best_nid);
        }

        // 6. Overlapping regions (all 5 laws + sparse async cross-segment msgs + modulation)
        step_regions_and_segments(
            st, pr.active_segs, best_nid, in.x_obs, in.c_obs,
            pred_err, novelty, in.consequence_mag, pr.pred.uncertainty, true);

        // 7. Replaceable organs (sensory alignment, associative trust/consult, expressive initiative)
        step_organs(st, in, pr.pred, pred_err);

        // 8. Refresh active trajectory's multi-horizon FutureBranches post-update
        if (Trajectory* cur_tr = st.find_trajectory(st.current_traj_id)) {
            if (cur_tr->status == TrajectoryStatus::ACTIVE && pr.attn.valid) {
                generate_multihorizon_branches(
                    st, cur_tr, best_nid, in.x_obs, in.c_obs, pr.attn);
            }
            if (in.has_consequence && cur_tr->status == TrajectoryStatus::ACTIVE && cur_tr->length >= 16) {
                cur_tr->status = TrajectoryStatus::CONSOLIDATED;
                if (st.metrics.active_trajectories > 0) st.metrics.active_trajectories--;
                st.current_traj_id = 0;
            }
        }

        st.tick++;
        st.phys_time += 1.0;
        return pr.pred;
    }

    // Atomically write continuum_snapshot.json (<path>.tmp.<pid> -> fsync -> rename + dir fsync)
    void write_snapshot_json(const std::string& path) const {
        auto sf = [](double v) -> double { return std::isfinite(v) ? v : 0.0; };
        auto json_esc = [](const char* s) -> std::string {
            std::string out;
            if (!s) return out;
            for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
                unsigned char c = *p;
                switch (c) {
                    case '"': out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\b': out += "\\b"; break;
                    case '\f': out += "\\f"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    default:
                        if (c < 0x20) {
                            char buf[8];
                            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                            out += buf;
                        } else {
                            out.push_back(static_cast<char>(c));
                        }
                }
            }
            return out;
        };
        auto role_str = [](OrganRole r) -> const char* {
            switch (r) {
                case OrganRole::SENSORY: return "sensory";
                case OrganRole::ASSOCIATIVE: return "associative";
                case OrganRole::EXPRESSIVE: return "expressive";
                default: return "none";
            }
        };
        auto traj_status_str = [](TrajectoryStatus s) -> const char* {
            switch (s) {
                case TrajectoryStatus::ACTIVE: return "active";
                case TrajectoryStatus::INTERRUPTED: return "interrupted";
                case TrajectoryStatus::CONVERGED: return "converged";
                case TrajectoryStatus::DORMANT: return "dormant";
                case TrajectoryStatus::CONSOLIDATED: return "consolidated";
                case TrajectoryStatus::DEAD_END: return "dead_end";
                default: return "empty";
            }
        };

        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{\n"
           << "  \"schema_version\": \"1.0\",\n"
           << "  \"tick\": " << st.tick << ",\n"
           << "  \"phys_time\": " << sf(st.phys_time) << ",\n"
           << "  \"geom_version\": " << st.geom_version << ",\n"
           << "  \"law_version\": " << st.law_version << ",\n"
           << "  \"global_mod\": [";
        for (int i = 0; i < D_MOD; ++i) {
            if (i > 0) os << ", ";
            os << sf(st.global_mod[i]);
        }
        os << "],\n";

        const ContinuumMetrics& m = st.metrics;
        os << "  \"metrics\": {\n"
           << "    \"total_activations\": " << m.total_activations << ",\n"
           << "    \"total_trajectories\": " << m.total_trajectories << ",\n"
           << "    \"active_trajectories\": " << m.active_trajectories << ",\n"
           << "    \"interrupted_trajectories\": " << m.interrupted_trajectories << ",\n"
           << "    \"reactivated_trajectories\": " << m.reactivated_trajectories << ",\n"
           << "    \"converged_trajectories\": " << m.converged_trajectories << ",\n"
           << "    \"retrospective_revisions\": " << m.retrospective_revisions << ",\n"
           << "    \"alternative_branches\": " << m.alternative_branches << ",\n"
           << "    \"quiet_recombinations\": " << m.quiet_recombinations << ",\n"
           << "    \"active_nodes\": " << m.active_nodes << ",\n"
           << "    \"tentative_nodes\": " << m.tentative_nodes << ",\n"
           << "    \"dormant_nodes\": " << m.dormant_nodes << ",\n"
           << "    \"tombstone_nodes\": " << m.tombstone_nodes << ",\n"
           << "    \"active_edges\": " << m.active_edges << ",\n"
           << "    \"splits\": " << m.splits << ",\n"
           << "    \"merges\": " << m.merges << ",\n"
           << "    \"prunes\": " << m.prunes << ",\n"
           << "    \"dim_expansions\": " << m.dim_expansions << ",\n"
           << "    \"mean_local_dim\": " << sf(m.mean_local_dim) << ",\n"
           << "    \"effective_rank\": " << sf(m.effective_rank) << ",\n"
           << "    \"organ_emissions\": " << m.organ_emissions << ",\n"
           << "    \"organ_consultations\": " << m.organ_consultations << ",\n"
           << "    \"seg_messages_sent\": " << m.seg_messages_sent << ",\n"
           << "    \"seg_messages_delivered\": " << m.seg_messages_delivered << ",\n"
           << "    \"pred_cos_ema\": " << sf(m.pred_cos_ema) << ",\n"
           << "    \"h2_cos_ema\": " << sf(m.h2_cos_ema) << ",\n"
           << "    \"retro_gain_ema\": " << sf(m.retro_gain_ema) << ",\n"
           << "    \"diversity_entropy\": " << sf(m.diversity_entropy) << ",\n"
           << "    \"weight_norm\": " << sf(m.weight_norm) << ",\n"
           << "    \"finite_ok\": " << (m.finite_ok ? "true" : "false") << "\n"
           << "  },\n";

        os << "  \"regions\": [\n";
        for (int r = 0; r < MAX_REGIONS; ++r) {
            const Region& reg = st.regions[r];
            os << "    {\n"
               << "      \"region_id\": " << reg.region_id << ",\n"
               << "      \"law_mix\": [";
            for (int l = 0; l < NUM_LAWS; ++l) {
                if (l > 0) os << ", ";
                os << sf(reg.law_mix[l]);
            }
            os << "],\n"
               << "      \"law_logits\": [";
            for (int l = 0; l < NUM_LAWS; ++l) {
                if (l > 0) os << ", ";
                os << sf(reg.law_logits[l]);
            }
            os << "],\n"
               << "      \"hyst_accum\": " << sf(reg.hyst_accum) << ",\n"
               << "      \"investigator_fixed\": " << (reg.investigator_fixed ? "true" : "false") << ",\n"
               << "      \"plasticity_frozen\": " << (reg.plasticity_frozen ? "true" : "false") << ",\n"
               << "      \"morphology_frozen\": " << (reg.morphology_frozen ? "true" : "false") << ",\n"
               << "      \"omega\": " << sf(reg.omega) << ",\n"
               << "      \"tau_sens\": " << sf(reg.tau_sens) << ",\n"
               << "      \"lr_scale\": " << sf(reg.lr_scale) << ",\n"
               << "      \"mod_local\": [";
            for (int d = 0; d < D_MOD; ++d) {
                if (d > 0) os << ", ";
                os << sf(reg.mod_local[d]);
            }
            os << "],\n"
               << "      \"err_ema\": " << sf(reg.err_ema) << ",\n"
               << "      \"update_count\": " << reg.update_count << "\n"
               << "    }" << (r + 1 < MAX_REGIONS ? "," : "") << "\n";
        }
        os << "  ],\n";

        os << "  \"organs\": [\n";
        bool first_org = true;
        for (int p = 0; p < MAX_ORGANS; ++p) {
            const OrganPort& op = st.organs[p];
            if (!op.attached) continue;
            if (!first_org) os << ",\n";
            first_org = false;
            os << "    {\n"
               << "      \"port_id\": " << op.port_id << ",\n"
               << "      \"role\": \"" << role_str(op.role) << "\",\n"
               << "      \"name\": \"" << json_esc(op.name) << "\",\n"
               << "      \"version\": " << op.version << ",\n"
               << "      \"trust_evidence\": " << sf(op.trust_evidence) << ",\n"
               << "      \"trust_weight\": " << sf(op.trust_weight) << ",\n"
               << "      \"expr_threshold\": " << sf(op.expr_threshold) << ",\n"
               << "      \"expr_habituation\": " << sf(op.expr_habituation) << ",\n"
               << "      \"emit_count\": " << op.emit_count << ",\n"
               << "      \"quiet_ticks\": " << op.quiet_ticks << ",\n"
               << "      \"consult_count\": " << op.consult_count << ",\n"
               << "      \"proposal_pending\": " << (op.proposal_pending ? "true" : "false") << ",\n"
               << "      \"proposal_tick\": " << op.proposal_tick << "\n"
               << "    }";
        }
        os << "\n  ],\n";

        std::vector<const Trajectory*> recent_trajs;
        recent_trajs.reserve(MAX_TRAJECTORIES);
        for (int i = 0; i < MAX_TRAJECTORIES; ++i) {
            const Trajectory& tr = st.trajectories[i];
            if (tr.traj_id != 0 && tr.status != TrajectoryStatus::EMPTY) {
                recent_trajs.push_back(&tr);
            }
        }
        std::sort(recent_trajs.begin(), recent_trajs.end(), [](const Trajectory* a, const Trajectory* b) {
            if (a->last_active_tick != b->last_active_tick) return a->last_active_tick > b->last_active_tick;
            return a->traj_id > b->traj_id;
        });
        if (recent_trajs.size() > 8) recent_trajs.resize(8);

        os << "  \"recent_trajectories\": [\n";
        for (size_t i = 0; i < recent_trajs.size(); ++i) {
            const Trajectory* tr = recent_trajs[i];
            os << "    {\n"
               << "      \"traj_id\": " << tr->traj_id << ",\n"
               << "      \"root_act_id\": " << tr->root_act_id << ",\n"
               << "      \"head_act_id\": " << tr->head_act_id << ",\n"
               << "      \"branched_from_act_id\": " << tr->branched_from_act_id << ",\n"
               << "      \"converged_into_traj_id\": " << tr->converged_into_traj_id << ",\n"
               << "      \"created_tick\": " << tr->created_tick << ",\n"
               << "      \"last_active_tick\": " << tr->last_active_tick << ",\n"
               << "      \"length\": " << tr->length << ",\n"
               << "      \"revision_count\": " << tr->revision_count << ",\n"
               << "      \"status\": \"" << traj_status_str(tr->status) << "\",\n"
               << "      \"cumulative_surprise\": " << sf(tr->cumulative_surprise) << ",\n"
               << "      \"reactivation_score\": " << sf(tr->reactivation_score) << ",\n"
               << "      \"future_branches\": [";
            bool first_fb = true;
            for (int b = 0; b < K_BRANCHES; ++b) {
                const FutureBranch& fb = tr->future_branches[b];
                if (!fb.valid) continue;
                if (!first_fb) os << ", ";
                first_fb = false;
                os << "{\"branch_idx\": " << b
                   << ", \"is_dead_end\": " << (fb.is_dead_end ? "true" : "false")
                   << ", \"prob\": " << sf(fb.prob)
                   << ", \"priority\": " << sf(fb.priority)
                   << ", \"node_path\": [" << fb.node_path[0] << ", " << fb.node_path[1] << ", " << fb.node_path[2] << "]"
                   << "}";
            }
            os << "]\n"
               << "    }" << (i + 1 < recent_trajs.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        size_t remap_start = (st.remaps.size() > 8) ? (st.remaps.size() - 8) : 0;
        os << "  \"recent_remaps\": [\n";
        for (size_t i = remap_start; i < st.remaps.size(); ++i) {
            const NodeRemap& rm = st.remaps[i];
            os << "    {\"old_node_id\": " << rm.old_node_id
               << ", \"new_node_id\": " << rm.new_node_id
               << ", \"from_geom_version\": " << rm.from_geom_version
               << ", \"to_geom_version\": " << rm.to_geom_version
               << ", \"tick\": " << rm.tick << "}"
               << (i + 1 < st.remaps.size() ? "," : "") << "\n";
        }
        os << "  ]\n"
           << "}\n";

        atomic_write_text(std::filesystem::path(path), os.str());
    }

private:
    static void atomic_write_text(const std::filesystem::path& target, const std::string& content) {
        if (target.has_parent_path()) {
            std::filesystem::create_directories(target.parent_path());
        }
        std::filesystem::path tmp = target;
        tmp += ".tmp." + std::to_string(static_cast<long long>(::getpid()));

        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            throw std::runtime_error("atomic_write_text open failed: " + tmp.string());
        }
        size_t off = 0;
        const size_t len = content.size();
        const char* data = content.data();
        while (off < len) {
            ssize_t n = ::write(fd, data + off, len - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                int err = errno;
                ::close(fd);
                ::unlink(tmp.c_str());
                throw std::runtime_error("atomic_write_text write failed errno=" + std::to_string(err));
            }
            if (n == 0) {
                ::close(fd);
                ::unlink(tmp.c_str());
                throw std::runtime_error("atomic_write_text zero write");
            }
            off += static_cast<size_t>(n);
        }
        while (::fsync(fd) != 0) {
            if (errno == EINTR) continue;
            int err = errno;
            ::close(fd);
            ::unlink(tmp.c_str());
            throw std::runtime_error("atomic_write_text fsync failed errno=" + std::to_string(err));
        }
        if (::close(fd) != 0) {
            ::unlink(tmp.c_str());
            throw std::runtime_error("atomic_write_text close failed");
        }
        if (::rename(tmp.c_str(), target.c_str()) != 0) {
            int err = errno;
            ::unlink(tmp.c_str());
            throw std::runtime_error("atomic_write_text rename failed errno=" + std::to_string(err));
        }
        std::filesystem::path dir = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
        int dfd = ::open(dir.c_str(), O_RDONLY);
        if (dfd >= 0) {
            while (::fsync(dfd) != 0 && errno == EINTR) {}
            ::close(dfd);
        }
    }
};

} // namespace so19::continuum
