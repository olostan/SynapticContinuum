#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore First-Class Activation, Trajectory
// Lifecycle & Retrospective Credit / Branching (v1.0)
// ============================================================================
// Implements:
//   1. create_and_link_activation      (partitioned SoA slab + bounded node refs)
//   2. manage_trajectory_lifecycle     (interruption, reactivation, convergence)
//   3. retrospective_revise_and_branch (bounded DAG blame + counterfactual branch)
//
// Invariant: Observed evidence (y_outcome in [0..OBS_ACT_LIMIT-1]) is NEVER
// overwritten by imagination, recall, or retrospective revision.
// ============================================================================

#include "continuum_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace so19::continuum {

namespace detail {

inline float sanitize_finite(float v, float fallback = 0.0f) {
    return std::isfinite(v) ? v : fallback;
}

inline void compute_node_phase(const ContinuumState& st, uint32_t resolved_nid,
                               float& out_re, float& out_im) {
    float pre = 0.0f;
    float pim = 0.0f;
    float wsum = 0.0f;
    if (resolved_nid < MAX_NODES) {
        const Node& nd = st.nodes[resolved_nid];
        for (int r = 0; r < MAX_REGIONS; ++r) {
            float w = nd.region_weights[r];
            if (w > 0.0f && std::isfinite(w)) {
                pre += w * st.regions[r].phase_re;
                pim += w * st.regions[r].phase_im;
                wsum += w;
            }
        }
    }
    if (wsum > 1e-6f) {
        float mag = std::sqrt(std::max(0.0f, pre * pre + pim * pim));
        if (mag > 1e-6f) {
            out_re = pre / mag;
            out_im = pim / mag;
            return;
        }
    }
    out_re = 1.0f;
    out_im = 0.0f;
}

inline uint32_t find_act_slot_bounded(ContinuumState& st, uint64_t act_id, uint32_t hint_slot = 0) {
    if (act_id == 0) return MAX_ACTIVATIONS;
    if (Activation* fast = st.find_activation_mut(act_id, hint_slot)) {
        return static_cast<uint32_t>(fast - st.act_slab.data());
    }
    // Bounded fallback scan in case >64 imagined activations interleaved
    constexpr uint32_t kObsCap = static_cast<uint32_t>(OBS_ACT_LIMIT);
    constexpr uint32_t kImgCap = static_cast<uint32_t>(MAX_ACTIVATIONS - OBS_ACT_LIMIT);
    constexpr uint32_t kWindow = 512;
    for (uint32_t i = 0; i < kWindow; ++i) {
        if (i < kObsCap) {
            uint32_t s1 = (st.obs_act_cursor + kObsCap - 1u - i) % kObsCap;
            if (st.act_slab[s1].act_id == act_id) return s1;
        }
        if (i < kImgCap) {
            uint32_t s2 = kObsCap + ((st.img_act_cursor + kImgCap - 1u - i) % kImgCap);
            if (st.act_slab[s2].act_id == act_id) return s2;
        }
    }
    return MAX_ACTIVATIONS;
}

inline void update_node_ref_traj(ContinuumState& st, uint32_t resolved_nid,
                                 uint64_t act_id, uint64_t traj_id) {
    if (resolved_nid >= MAX_NODES || act_id == 0) return;
    Node& nd = st.nodes[resolved_nid];
    uint32_t count = std::min<uint32_t>(nd.ref_count, static_cast<uint32_t>(MAX_NODE_REFS));
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t idx = (nd.ref_head + MAX_NODE_REFS - 1u - i) % MAX_NODE_REFS;
        if (nd.hist_refs[idx].act_id == act_id) {
            nd.hist_refs[idx].traj_id = traj_id;
            return;
        }
    }
}

inline Trajectory& alloc_trajectory_slot(ContinuumState& st, uint64_t tid) {
    uint32_t idx = static_cast<uint32_t>((tid - 1ULL) % static_cast<uint64_t>(MAX_TRAJECTORIES));
    Trajectory& slot = st.trajectories[idx];
    if (slot.traj_id != 0 && slot.status == TrajectoryStatus::ACTIVE &&
        st.metrics.active_trajectories > 0) {
        st.metrics.active_trajectories--;
    }
    slot = Trajectory{};
    slot.traj_id = tid;
    return slot;
}

inline void start_new_trajectory(ContinuumState& st, Activation& act, uint32_t resolved_nid,
                                 const std::array<float, D_CARRY>& h_carry) {
    uint64_t tid = st.next_traj_id++;
    Trajectory& t = alloc_trajectory_slot(st, tid);
    t.root_act_id = act.act_id;
    t.head_act_id = act.act_id;
    t.created_tick = st.tick;
    t.last_active_tick = st.tick;
    t.length = 1;
    t.status = TrajectoryStatus::ACTIVE;
    t.carried_ctx = h_carry;
    t.mod_summary = st.global_mod;
    t.cumulative_surprise = sanitize_finite(st.global_mod[MOD_SURPRISE], 0.0f);

    st.current_traj_id = tid;
    act.traj_id = tid;
    st.metrics.total_trajectories++;
    st.metrics.active_trajectories++;
    update_node_ref_traj(st, resolved_nid, act.act_id, tid);
}

inline void extend_trajectory(ContinuumState& st, Trajectory& t, Activation& act,
                              uint32_t resolved_nid, const std::array<float, D_CARRY>& h_carry) {
    if (t.head_act_id != 0 && t.head_act_id != act.act_id && act.parent_act_id == 0) {
        act.parent_act_id = t.head_act_id;
    }
    t.head_act_id = act.act_id;
    t.last_active_tick = st.tick;
    t.length++;
    float carry_norm = norm2<D_CARRY>(h_carry);
    float prev_norm = norm2<D_CARRY>(t.carried_ctx);
    if (carry_norm > 1e-6f && prev_norm > 1e-6f) {
        for (int d = 0; d < D_CARRY; ++d) {
            t.carried_ctx[d] = 0.25f * t.carried_ctx[d] + 0.75f * h_carry[d];
        }
    } else if (carry_norm > 1e-6f) {
        t.carried_ctx = h_carry;
    }
    for (int m = 0; m < D_MOD; ++m) {
        t.mod_summary[m] = 0.70f * t.mod_summary[m] + 0.30f * st.global_mod[m];
    }
    t.cumulative_surprise += sanitize_finite(st.global_mod[MOD_SURPRISE], 0.0f);

    act.traj_id = t.traj_id;
    st.current_traj_id = t.traj_id;
    update_node_ref_traj(st, resolved_nid, act.act_id, t.traj_id);
}

inline float compute_resonance(const ContinuumState& st, const Trajectory& cand,
                               uint32_t resolved_nid,
                               const std::array<float, D_CARRY>& h_carry) {
    bool has_ctx = (norm2<D_CARRY>(cand.carried_ctx) > 1e-6f && norm2<D_CARRY>(h_carry) > 1e-6f);
    float ctx_cos = has_ctx ? cosine_sim<D_CARRY>(cand.carried_ctx, h_carry) : 0.0f;

    bool has_emb = false;
    float emb_cos = 0.0f;
    if (cand.head_act_id != 0 && resolved_nid < MAX_NODES &&
        norm2<D_EMBED>(st.nodes[resolved_nid].embed) > 1e-6f) {
        if (const Activation* head = st.find_activation(cand.head_act_id)) {
            uint32_t head_nid = st.resolve_node_id(head->node_id);
            if (head_nid < MAX_NODES && norm2<D_EMBED>(st.nodes[head_nid].embed) > 1e-6f) {
                has_emb = true;
                emb_cos = cosine_sim<D_EMBED>(st.nodes[head_nid].embed, st.nodes[resolved_nid].embed);
            }
        }
    }

    if (has_ctx && has_emb) {
        // Guard against reactivating on an orthogonal/opposite carried context
        if (ctx_cos < 0.20f) return ctx_cos;
        return std::max(ctx_cos, 0.55f * ctx_cos + 0.45f * emb_cos);
    }
    if (has_ctx) return ctx_cos;
    if (has_emb) return emb_cos;
    return 0.0f;
}

inline uint32_t select_alternative_continuation(
    const ContinuumState& st, const Trajectory* failed_traj,
    uint32_t anc_nid, uint32_t failed_child_nid,
    std::array<float, D_OUT>& out_y_pred) {
    // 1. Prefer best valid non-dead-end FutureBranch from the trajectory
    if (failed_traj != nullptr) {
        int best_b = -1;
        float best_score = -1e9f;
        for (int b = 0; b < K_BRANCHES; ++b) {
            const FutureBranch& fb = failed_traj->future_branches[b];
            if (!fb.valid || fb.is_dead_end) continue;
            uint32_t cand_nid = st.resolve_node_id(fb.node_path[0]);
            if (cand_nid >= MAX_NODES) continue;
            float score = fb.priority + 0.25f * fb.prob + ((cand_nid != failed_child_nid) ? 0.50f : 0.0f);
            if (score > best_score) {
                best_score = score;
                best_b = b;
            }
        }
        if (best_b >= 0) {
            out_y_pred = failed_traj->future_branches[best_b].y_horizons[0];
            return st.resolve_node_id(failed_traj->future_branches[best_b].node_path[0]);
        }
    }

    // 2. Otherwise select highest-weight alternative outgoing Edge from anc_nid
    uint32_t best_edge_dst = MAX_NODES;
    float best_w = -1e9f;
    for (int e = 0; e < MAX_EDGES; ++e) {
        const Edge& ed = st.edges[e];
        if (!ed.active || ed.kind == EdgeKind::INHIBITORY_COMPETITION) continue;
        if (st.resolve_node_id(ed.src_node) != anc_nid) continue;
        uint32_t dst = st.resolve_node_id(ed.dst_node);
        if (dst >= MAX_NODES || dst == anc_nid || dst == failed_child_nid) continue;
        if (st.nodes[dst].status == NodeStatus::UNUSED ||
            st.nodes[dst].status == NodeStatus::DORMANT) {
            continue;
        }
        if (ed.weight > best_w) {
            best_w = ed.weight;
            best_edge_dst = dst;
        }
    }
    if (best_edge_dst < MAX_NODES) {
        out_y_pred = st.nodes[best_edge_dst].y_proto;
        return best_edge_dst;
    }

    // 3. Fallback: nearest active node in embedding space distinct from failed_child_nid
    if (anc_nid < MAX_NODES && norm2<D_EMBED>(st.nodes[anc_nid].embed) > 1e-6f) {
        uint32_t best_nid = MAX_NODES;
        float best_cos = -1e9f;
        for (uint32_t n = 0; n < static_cast<uint32_t>(MAX_NODES); ++n) {
            if (n == anc_nid || n == failed_child_nid) continue;
            if (st.nodes[n].status != NodeStatus::ACTIVE &&
                st.nodes[n].status != NodeStatus::PROTECTED_EXCEPTION) {
                continue;
            }
            if (norm2<D_EMBED>(st.nodes[n].embed) <= 1e-6f) continue;
            float c = cosine_sim<D_EMBED>(st.nodes[anc_nid].embed, st.nodes[n].embed);
            if (c > best_cos) {
                best_cos = c;
                best_nid = n;
            }
        }
        if (best_nid < MAX_NODES) {
            out_y_pred = st.nodes[best_nid].y_proto;
            return best_nid;
        }
    }

    if (anc_nid < MAX_NODES) {
        out_y_pred = st.nodes[anc_nid].y_proto;
        return anc_nid;
    }
    out_y_pred.fill(0.0f);
    return 0;
}

} // namespace detail

// ============================================================================
// 1. Create and link a first-class Activation in the bounded partitioned slab
// ============================================================================
inline uint32_t create_and_link_activation(
    ContinuumState& st,
    uint32_t nid,
    uint32_t seg_id,
    Provenance prov,
    const AgentInput& in,
    const std::array<float, D_CARRY>& h_carry,
    const std::array<float, D_OUT>& y_pred,
    float unc,
    float prio) {
    uint32_t resolved_nid = st.resolve_node_id(nid);
    uint32_t slot = st.alloc_activation_slot(prov);

    Activation act{};
    act.act_id = st.next_act_id++;
    act.traj_id = st.current_traj_id;

    uint64_t parent_id = st.last_act_id;
    if (const Trajectory* cur_t = st.find_trajectory(st.current_traj_id)) {
        if (cur_t->status == TrajectoryStatus::ACTIVE && cur_t->head_act_id != 0) {
            parent_id = cur_t->head_act_id;
        }
    }
    act.parent_act_id = parent_id;
    act.alt_parent_act_id = 0;
    act.tick = st.tick;
    act.phys_time = st.phys_time;

    act.node_id = resolved_nid;
    act.segment_id = seg_id;
    act.law_version = st.law_version;
    act.geom_version = st.geom_version;

    act.provenance = prov;
    act.has_input = in.has_input;
    act.has_ctx = (norm2<D_CTX>(in.c_obs) > 1e-6f);
    act.has_outcome = in.has_consequence;
    act.interrupted = false;
    act.reactivated = false;
    act.revised = false;

    float obs_energy = in.has_input ? norm2<D_OBS>(in.x_obs) : norm2<D_CARRY>(h_carry);
    act.energy = detail::sanitize_finite(obs_energy, 0.0f);
    detail::compute_node_phase(st, resolved_nid, act.phase_re, act.phase_im);
    act.uncertainty = std::max(0.0f, detail::sanitize_finite(unc, 0.0f));
    act.priority = detail::sanitize_finite(prio, 0.0f);
    act.consequence_mag = detail::sanitize_finite(in.consequence_mag, 0.0f);
    act.credit_weight = 1.0f;

    act.x_obs = in.x_obs;
    act.c_obs = in.c_obs;
    act.h_carry = h_carry;
    act.m_snap = st.global_mod;
    act.y_pred = y_pred;
    if (in.has_consequence) {
        act.y_outcome = in.y_obs;
    }

    st.act_slab[slot] = act;
    st.attach_node_ref(resolved_nid, act.act_id, act.traj_id, slot);
    st.metrics.total_activations++;

    if (prov == Provenance::OBSERVED || prov == Provenance::INFERRED ||
        prov == Provenance::ORGAN_PROPOSAL || st.last_act_id == 0) {
        st.last_act_id = act.act_id;
        st.last_act_slot = slot;
    }

    return slot;
}

// ============================================================================
// 2. Manage living Trajectory lifecycle (Interruption, Reactivation, Convergence)
// ============================================================================
inline void manage_trajectory_lifecycle(
    ContinuumState& st,
    uint32_t act_slot,
    uint32_t nid,
    const std::array<float, D_CARRY>& h_carry) {
    if (act_slot >= MAX_ACTIVATIONS) return;
    Activation& act = st.act_slab[act_slot];
    if (act.act_id == 0) return;

    uint32_t resolved_nid = st.resolve_node_id(nid);
    Trajectory* cur = st.find_trajectory(st.current_traj_id);
    bool cur_active = (cur != nullptr && cur->status == TrajectoryStatus::ACTIVE);

    // --- A. Interruption ---
    bool high_salience_or_novelty =
        (st.global_mod[MOD_SALIENCE] > 0.72f || st.global_mod[MOD_NOVELTY] > 0.78f);
    bool did_interrupt = false;
    if (cur_active && cur->length >= 1 && high_salience_or_novelty) {
        bool ctx_valid = (norm2<D_CARRY>(cur->carried_ctx) > 1e-6f && norm2<D_CARRY>(h_carry) > 1e-6f);
        float ctx_cos = ctx_valid ? cosine_sim<D_CARRY>(cur->carried_ctx, h_carry) : 0.0f;
        if (ctx_valid && ctx_cos < 0.50f) {
            cur->status = TrajectoryStatus::INTERRUPTED;
            cur->last_active_tick = st.tick;
            if (st.metrics.active_trajectories > 0) st.metrics.active_trajectories--;
            st.metrics.interrupted_trajectories++;
            act.interrupted = true;
            act.parent_act_id = 0; // Fresh root for the interrupting causal stream
            detail::start_new_trajectory(st, act, resolved_nid, h_carry);
            did_interrupt = true;
        }
    }

    // --- B. Reactivation ---
    if (!did_interrupt) {
        Trajectory* best_react = nullptr;
        float best_res = 0.65f; // Threshold: cos > 0.65f
        for (int i = 0; i < MAX_TRAJECTORIES; ++i) {
            Trajectory& cand = st.trajectories[i];
            if (cand.traj_id == 0 || cand.traj_id == st.current_traj_id) continue;
            if (cand.status != TrajectoryStatus::INTERRUPTED &&
                cand.status != TrajectoryStatus::DORMANT) {
                continue;
            }
            if (cand.last_active_tick == st.tick) continue;
            float res = detail::compute_resonance(st, cand, resolved_nid, h_carry);
            if (res > best_res) {
                best_res = res;
                best_react = &cand;
            }
        }

        bool should_reactivate = false;
        if (best_react != nullptr) {
            if (!cur_active) {
                should_reactivate = true;
            } else {
                float cur_res = detail::compute_resonance(st, *cur, resolved_nid, h_carry);
                if (best_res > cur_res + 0.10f) {
                    should_reactivate = true;
                }
            }
        }

        if (should_reactivate && best_react != nullptr) {
            if (cur_active) {
                cur->status = TrajectoryStatus::DORMANT;
                cur->last_active_tick = st.tick;
                if (st.metrics.active_trajectories > 0) st.metrics.active_trajectories--;
            }
            best_react->status = TrajectoryStatus::ACTIVE;
            best_react->reactivation_score = best_res;
            act.reactivated = true;
            act.parent_act_id = (best_react->head_act_id != 0) ? best_react->head_act_id : act.parent_act_id;
            st.metrics.active_trajectories++;
            st.metrics.reactivated_trajectories++;
            detail::extend_trajectory(st, *best_react, act, resolved_nid, h_carry);
        } else if (cur_active) {
            // --- D. Extend existing active trajectory ---
            detail::extend_trajectory(st, *cur, act, resolved_nid, h_carry);
        } else {
            // --- D. Create new trajectory when none active ---
            act.parent_act_id = 0;
            detail::start_new_trajectory(st, act, resolved_nid, h_carry);
        }
    }

    // --- C. Convergence ---
    Trajectory* primary = st.find_trajectory(act.traj_id);
    if (primary == nullptr || primary->status != TrajectoryStatus::ACTIVE) return;

    Trajectory* best_conv = nullptr;
    float best_conv_score = -1e9f;
    bool has_cur_emb = (resolved_nid < MAX_NODES && norm2<D_EMBED>(st.nodes[resolved_nid].embed) > 1e-6f);
    bool has_cur_ctx = (norm2<D_CARRY>(h_carry) > 1e-6f);

    if (has_cur_ctx) {
        for (int i = 0; i < MAX_TRAJECTORIES; ++i) {
            Trajectory& other = st.trajectories[i];
            if (other.traj_id == 0 || other.traj_id == primary->traj_id) continue;
            if (other.status != TrajectoryStatus::ACTIVE &&
                other.status != TrajectoryStatus::INTERRUPTED &&
                other.status != TrajectoryStatus::DORMANT) {
                continue;
            }
            if (other.head_act_id == 0 || other.length == 0) continue;
            if (other.head_act_id == act.parent_act_id || other.head_act_id == act.act_id) continue;
            if (st.tick < other.last_active_tick || (st.tick - other.last_active_tick) > 64ULL) continue;
            if (norm2<D_CARRY>(other.carried_ctx) <= 1e-6f) continue;

            float ctx_sim = cosine_sim<D_CARRY>(other.carried_ctx, h_carry);
            if (ctx_sim <= 0.70f) continue;

            const Activation* other_head = st.find_activation(other.head_act_id);
            if (other_head == nullptr) continue;
            uint32_t other_nid = st.resolve_node_id(other_head->node_id);
            if (other_nid >= MAX_NODES || resolved_nid >= MAX_NODES) continue;

            bool near_embed = (other_nid == resolved_nid);
            float emb_sim = near_embed ? 1.0f : 0.0f;
            if (!near_embed && has_cur_emb && norm2<D_EMBED>(st.nodes[other_nid].embed) > 1e-6f) {
                float d2 = 0.0f;
                for (int d = 0; d < D_EMBED; ++d) {
                    float diff = st.nodes[resolved_nid].embed[d] - st.nodes[other_nid].embed[d];
                    d2 += diff * diff;
                }
                emb_sim = cosine_sim<D_EMBED>(st.nodes[resolved_nid].embed, st.nodes[other_nid].embed);
                if (std::sqrt(d2) <= st.cfg.spatial_sigma || emb_sim > 0.80f) {
                    near_embed = true;
                }
            }
            if (!near_embed) continue;

            float score = ctx_sim + emb_sim;
            if (score > best_conv_score) {
                best_conv_score = score;
                best_conv = &other;
            }
        }
    }

    if (best_conv != nullptr) {
        act.alt_parent_act_id = best_conv->head_act_id;
        if (best_conv->status == TrajectoryStatus::ACTIVE && st.metrics.active_trajectories > 0) {
            st.metrics.active_trajectories--;
        }
        best_conv->status = TrajectoryStatus::CONVERGED;
        best_conv->converged_into_traj_id = primary->traj_id;
        best_conv->last_active_tick = st.tick;
        st.metrics.converged_trajectories++;
    }
}

// ============================================================================
// 3. Retrospective credit revision & counterfactual alternative branching
// ============================================================================
inline int retrospective_revise_and_branch(
    ContinuumState& st,
    uint32_t trigger_slot,
    float pred_err,
    const std::array<float, D_OUT>& y_obs) {
    if (!st.cfg.enable_retrospective) return 0;
    if (trigger_slot >= MAX_ACTIVATIONS) return 0;

    Activation& trig = st.act_slab[trigger_slot];
    if (trig.act_id == 0) return 0;

    Trajectory* traj = st.find_trajectory(trig.traj_id);
    if (traj == nullptr) traj = st.find_trajectory(st.current_traj_id);
    if (traj != nullptr && traj->revision_count >= 6) return 0; // Anti-rumination bound

    uint32_t trig_nid = st.resolve_node_id(trig.node_id);
    float err_clean = std::max(0.0f, detail::sanitize_finite(pred_err, 0.0f));

    bool hit_dead_end = false;
    if (traj != nullptr) {
        if (traj->status == TrajectoryStatus::DEAD_END) {
            hit_dead_end = true;
        } else {
            for (int b = 0; b < K_BRANCHES; ++b) {
                const FutureBranch& fb = traj->future_branches[b];
                if (!fb.valid || !fb.is_dead_end) continue;
                if (b == 0) {
                    hit_dead_end = true;
                    break;
                }
                for (int h = 0; h < K_HORIZONS; ++h) {
                    if (st.resolve_node_id(fb.node_path[h]) == trig_nid) {
                        hit_dead_end = true;
                        break;
                    }
                }
                if (hit_dead_end) break;
            }
        }
    }

    if (!(err_clean > st.cfg.retro_error_threshold || hit_dead_end)) {
        return 0;
    }

    int max_depth = std::clamp(st.cfg.retro_max_depth, 1, 8);

    // Stamp-based O(1) DAG deduplication
    st.current_stamp++;
    if (st.current_stamp == 0) {
        st.seen_stamp.fill(0);
        st.current_stamp = 1;
    }
    const uint32_t stamp = st.current_stamp;
    st.seen_stamp[trigger_slot] = stamp;

    struct WalkItem {
        uint64_t act_id = 0;
        int depth = 0;
        uint32_t child_nid = 0;
    };
    constexpr int kMaxQueue = 32;
    std::array<WalkItem, kMaxQueue> queue{};
    int q_head = 0;
    int q_tail = 0;

    if (trig.parent_act_id != 0 && q_tail < kMaxQueue) {
        queue[q_tail++] = WalkItem{trig.parent_act_id, 1, trig_nid};
    }
    if (trig.alt_parent_act_id != 0 && trig.alt_parent_act_id != trig.parent_act_id && q_tail < kMaxQueue) {
        queue[q_tail++] = WalkItem{trig.alt_parent_act_id, 1, trig_nid};
    }

    int revised_count = 0;
    uint64_t implicated_anc_id = 0;
    uint32_t implicated_anc_slot = MAX_ACTIVATIONS;
    uint32_t implicated_anc_nid = 0;
    uint32_t implicated_child_nid = trig_nid;
    float best_anc_score = -1e9f;

    float err_signal = std::max(err_clean, hit_dead_end ? std::max(st.cfg.retro_error_threshold, 0.50f) : 0.0f);

    while (q_head < q_tail && revised_count < 16) {
        WalkItem item = queue[q_head++];
        if (item.act_id == 0 || item.depth > max_depth) continue;

        uint32_t anc_slot = detail::find_act_slot_bounded(st, item.act_id);
        if (anc_slot >= MAX_ACTIVATIONS) continue;
        if (st.seen_stamp[anc_slot] == stamp) continue;
        st.seen_stamp[anc_slot] = stamp;

        Activation& anc = st.act_slab[anc_slot];
        uint32_t anc_nid = st.resolve_node_id(anc.node_id);

        // Compute blame/mismatch without EVER modifying OBSERVED y_outcome
        float anc_err = std::sqrt(std::max(0.0f, mse<D_OUT>(anc.y_pred, y_obs)));
        float depth_decay = 1.0f / static_cast<float>(item.depth);
        float mismatch = std::clamp(0.50f * err_signal + 0.50f * anc_err, 0.10f, 1.50f);
        float reduction = std::clamp(1.0f - 0.35f * mismatch * depth_decay, 0.20f, 0.92f);

        anc.credit_weight = std::clamp(anc.credit_weight * reduction, 0.05f, 1.0f);
        anc.revised = true;
        revised_count++;

        // Weaken implicated outgoing Edge weights along the failed path (anc_nid -> item.child_nid)
        if (anc_nid < MAX_NODES && item.child_nid < MAX_NODES && anc_nid != item.child_nid) {
            for (int e = 0; e < MAX_EDGES; ++e) {
                Edge& ed = st.edges[e];
                if (!ed.active || ed.kind == EdgeKind::INHIBITORY_COMPETITION) continue;
                if (st.resolve_node_id(ed.src_node) == anc_nid &&
                    st.resolve_node_id(ed.dst_node) == item.child_nid) {
                    ed.weight = std::max(0.02f, ed.weight * reduction);
                    ed.eligibility *= reduction;
                }
            }
        }

        // Prefer deepest implicated divergence point as counterfactual branch root
        float anc_score = static_cast<float>(item.depth) + 0.25f * mismatch;
        if (anc_score > best_anc_score) {
            best_anc_score = anc_score;
            implicated_anc_id = anc.act_id;
            implicated_anc_slot = anc_slot;
            implicated_anc_nid = anc_nid;
            implicated_child_nid = item.child_nid;
        }

        // Bounded fanout expansion to parent_act_id and alt_parent_act_id
        if (item.depth + 1 <= max_depth) {
            if (anc.parent_act_id != 0 && q_tail < kMaxQueue) {
                queue[q_tail++] = WalkItem{anc.parent_act_id, item.depth + 1, anc_nid};
            }
            if (anc.alt_parent_act_id != 0 && anc.alt_parent_act_id != anc.parent_act_id &&
                q_tail < kMaxQueue) {
                queue[q_tail++] = WalkItem{anc.alt_parent_act_id, item.depth + 1, anc_nid};
            }
        }
    }

    if (revised_count == 0 || implicated_anc_id == 0 || implicated_anc_slot >= MAX_ACTIVATIONS) {
        return 0;
    }

    // Mark matching failed FutureBranch on the failed trajectory as dead-end
    if (traj != nullptr && err_clean > st.cfg.retro_error_threshold) {
        for (int b = 0; b < K_BRANCHES; ++b) {
            FutureBranch& fb = traj->future_branches[b];
            if (!fb.valid || fb.is_dead_end) continue;
            for (int h = 0; h < K_HORIZONS; ++h) {
                uint32_t fnid = st.resolve_node_id(fb.node_path[h]);
                if (fnid == trig_nid || fnid == implicated_child_nid) {
                    fb.is_dead_end = true;
                    break;
                }
            }
        }
    }

    // Select best alternative continuation (FutureBranch or neighbor)
    std::array<float, D_OUT> alt_y_pred{};
    uint32_t alt_nid = detail::select_alternative_continuation(
        st, traj, implicated_anc_nid, implicated_child_nid, alt_y_pred);

    // Create Provenance::RETROSPECTIVE_REVISION activation in imagined/retro partition
    uint32_t rev_slot = st.alloc_activation_slot(Provenance::RETROSPECTIVE_REVISION);
    const Activation& anc_ref = st.act_slab[implicated_anc_slot];

    Activation rev_act{};
    rev_act.act_id = st.next_act_id++;
    rev_act.parent_act_id = implicated_anc_id;
    rev_act.alt_parent_act_id = 0;
    rev_act.tick = st.tick;
    rev_act.phys_time = st.phys_time;
    rev_act.node_id = alt_nid;
    rev_act.segment_id = (alt_nid < MAX_NODES) ? st.nodes[alt_nid].segment_id : anc_ref.segment_id;
    rev_act.law_version = st.law_version;
    rev_act.geom_version = st.geom_version;
    rev_act.provenance = Provenance::RETROSPECTIVE_REVISION;
    rev_act.has_input = anc_ref.has_input;
    rev_act.has_ctx = anc_ref.has_ctx;
    rev_act.has_outcome = false; // Counterfactual branch; NEVER fabricates observed y_outcome
    rev_act.revised = true;
    rev_act.credit_weight = 1.0f;
    rev_act.h_carry = anc_ref.h_carry;
    rev_act.m_snap = st.global_mod;
    rev_act.y_pred = alt_y_pred;
    rev_act.uncertainty = std::max(trig.uncertainty, 0.25f);
    rev_act.priority = std::max(trig.priority, err_signal);
    rev_act.energy = std::max(0.1f, norm2<D_CARRY>(rev_act.h_carry));
    detail::compute_node_phase(st, alt_nid, rev_act.phase_re, rev_act.phase_im);

    // Branch alternative continuation Trajectory
    uint32_t prev_revisions = 0;
    std::array<FutureBranch, K_BRANCHES> inherited_branches{};
    if (traj != nullptr) {
        traj->revision_count++;
        prev_revisions = traj->revision_count;
        inherited_branches = traj->future_branches;
        if (traj->status == TrajectoryStatus::ACTIVE && st.metrics.active_trajectories > 0) {
            st.metrics.active_trajectories--;
        }
        traj->status = hit_dead_end ? TrajectoryStatus::DEAD_END : TrajectoryStatus::DORMANT;
        traj->last_active_tick = st.tick;
    } else {
        prev_revisions = 1;
    }

    uint64_t new_tid = st.next_traj_id++;
    Trajectory& branch_traj = detail::alloc_trajectory_slot(st, new_tid);
    branch_traj.root_act_id = rev_act.act_id;
    branch_traj.head_act_id = rev_act.act_id;
    branch_traj.branched_from_act_id = implicated_anc_id;
    branch_traj.created_tick = st.tick;
    branch_traj.last_active_tick = st.tick;
    branch_traj.length = 1;
    branch_traj.revision_count = prev_revisions;
    branch_traj.status = TrajectoryStatus::ACTIVE;
    branch_traj.carried_ctx = rev_act.h_carry;
    branch_traj.mod_summary = st.global_mod;
    branch_traj.cumulative_surprise = err_signal;
    branch_traj.future_branches = inherited_branches;

    rev_act.traj_id = new_tid;
    st.act_slab[rev_slot] = rev_act;
    st.attach_node_ref(alt_nid, rev_act.act_id, new_tid, rev_slot);

    st.current_traj_id = new_tid;
    st.metrics.total_activations++;
    st.metrics.total_trajectories++;
    st.metrics.active_trajectories++;
    st.metrics.alternative_branches++;
    st.metrics.retrospective_revisions++;

    return revised_count;
}

} // namespace so19::continuum
