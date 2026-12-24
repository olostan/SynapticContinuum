// SynapticContinuum V4 — ContextBuilder implementation.

#include "context_builder.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cstring>

namespace v4 {

ContextBuilder::ContextBuilder(const ContextBuilderConfig& cfg) : cfg_(cfg) {}

float ContextBuilder::score_candidate(const float z_head[V4_DIM],
                                      const float z_prev[V4_DIM],
                                      bool has_prev,
                                      const CandidateWindow& cand) const {
    const float end_cos = v4_clamp(v4_vec_dot(z_head, cand.z_anchor, V4_DIM), -1.0f, 1.0f);
    if (cfg_.law == ContextLaw::C0_ENDPOINT) {
        return v4_clamp(0.5f * (end_cos + 1.0f), 0.0f, 1.0f);
    }

    // C1/C2: 0.4 endpoint + 0.4 mean aligned ordered cosine + 0.2 directional cosine
    float w_sum = 0.4f;
    float acc = 0.4f * v4_clamp(0.5f * (end_cos + 1.0f), 0.0f, 1.0f);

    if (has_prev && cand.has_prev) {
        const float prev_cos = v4_clamp(v4_vec_dot(z_prev, cand.z_prev, V4_DIM), -1.0f, 1.0f);
        const float aligned = 0.5f * (end_cos + prev_cos);
        acc += 0.4f * v4_clamp(0.5f * (aligned + 1.0f), 0.0f, 1.0f);
        w_sum += 0.4f;

        float d_head[V4_DIM], d_cand[V4_DIM];
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            d_head[i] = z_head[i] - z_prev[i];
            d_cand[i] = cand.z_anchor[i] - cand.z_prev[i];
        }
        float nh = v4_vec_norm(d_head, V4_DIM);
        float nc = v4_vec_norm(d_cand, V4_DIM);
        if (nh > V4_NORM_EPS && nc > V4_NORM_EPS) {
            float dir_cos = v4_clamp(v4_vec_dot(d_head, d_cand, V4_DIM) / (nh * nc), -1.0f, 1.0f);
            acc += 0.2f * v4_clamp(0.5f * (dir_cos + 1.0f), 0.0f, 1.0f);
            w_sum += 0.2f;
        }
    }

    float base = (w_sum > 0.0f) ? (acc / w_sum) : 0.0f;
    if (cand.route == DiscoveryRoute::A1_PRIMED) {
        base += cfg_.a1_score_boost * v4_clamp(cand.priming_val, 0.0f, 1.0f);
    } else if (cand.route == DiscoveryRoute::A3_BRIDGE) {
        base += cfg_.a3_score_boost;
    } else if (cand.route == DiscoveryRoute::RELATION_REF) {
        base += cfg_.rel_score_boost;
    } else if (cand.route == DiscoveryRoute::REVISION_TARGET) {
        base += cfg_.rev_score_boost;
    }
    return v4_clamp(base, 0.0f, 1.0f);
}

namespace {

bool same_cand_ref(const CandidateWindow& a, const CandidateWindow& b) {
    if (a.window_id.valid() && b.window_id.valid() && a.window_id == b.window_id) return true;
    if (a.anchor_act_id.valid() && b.anchor_act_id.valid() && a.anchor_act_id == b.anchor_act_id) return true;
    return false;
}

inline bool is_depicted_or_fictional_kind(uint8_t kind) {
    const auto k = static_cast<ScopeKind>(kind);
    return k == ScopeKind::DEPICTED_MEDIA || k == ScopeKind::FICTIONAL_WORLD;
}

inline bool is_direct_observed_kind(uint8_t kind) {
    return static_cast<ScopeKind>(kind) == ScopeKind::DIRECT_OBSERVED;
}

uint8_t lookup_scope_kind(const ScopeView* scope_view, ScopeId sid, uint8_t fallback_kind, uint64_t& io_scope_wm) {
    if (scope_view && sid.valid()) {
        ScopeRecord rec{};
        if (scope_view->lookup(sid, rec)) {
            if (rec.max_public_release_seq > io_scope_wm) io_scope_wm = rec.max_public_release_seq;
            return static_cast<uint8_t>(rec.kind);
        }
    }
    return fallback_kind;
}

void compute_scope_domain_compat(ScopeId f_sid,
                                 uint8_t f_skind,
                                 uint32_t f_td,
                                 ScopeId c_sid,
                                 uint8_t c_skind,
                                 uint32_t c_td,
                                 const ScopeView* scope_view,
                                 bool ablate_scope,
                                 uint8_t& out_scope_compat,
                                 uint8_t& out_domain_compat) {
    out_domain_compat = (f_td != 0u && c_td != 0u && f_td == c_td) ? 1u : 0u;
    if (ablate_scope) {
        out_scope_compat = 1u;
        return;
    }
    if (f_sid.valid() && c_sid.valid()) {
        if (f_sid == c_sid) {
            out_scope_compat = 1u;
            return;
        }
        if (scope_view &&
            (scope_view->is_nested_ancestor(f_sid, c_sid) || scope_view->is_nested_ancestor(c_sid, f_sid))) {
            out_scope_compat = 1u;
            return;
        }
    }
    if ((is_depicted_or_fictional_kind(f_skind) && is_direct_observed_kind(c_skind)) ||
        (is_depicted_or_fictional_kind(c_skind) && is_direct_observed_kind(f_skind))) {
        out_scope_compat = 0u;
        return;
    }
    out_scope_compat = 1u;
}

void populate_gen2_slot_fields(ContextSlotRef& dst,
                               const CandidateWindow& c,
                               const ContextBuilderConfig& cfg,
                               ScopeId frontier_scope_id,
                               uint32_t frontier_td,
                               const ScopeView* scope_view,
                               const RelationView* rel_view,
                               const InterpretationView* interp_view,
                               ContextWatermarks& wm) {
    // 1. Domain compatibility & multiscale time encoding
    const uint32_t c_td = c.time_domain_id;
    const bool dcompat = (frontier_td != 0u && c_td != 0u && frontier_td == c_td);
    dst.domain_compatible = dcompat ? 1u : 0u;
    if (!dcompat || c.time_known == 0u) {
        dst.time_known = 0u;
        dst.signed_log_dt = 0.0f;
        dst.fine_lag_dt = 0.0f;
    } else if (cfg.ablate_multiscale_time) {
        dst.time_known = 1u;
        const float clamped_s = v4_clamp(static_cast<float>(c.rel_time_ms) * 0.001f, -10.0f, 10.0f);
        dst.signed_log_dt = clamped_s / 16.0f;
        dst.fine_lag_dt = 0.0f;
    } else {
        dst.time_known = 1u;
        dst.signed_log_dt = v4_signed_log_dt(static_cast<double>(c.rel_time_ms));
        dst.fine_lag_dt = v4_fine_lag_dt(static_cast<double>(c.rel_time_ms));
    }

    // 2. Scope fields
    if (cfg.ablate_scope) {
        dst.same_scope = 0u;
        dst.scope_nested = 0u;
        dst.scope_kind = 0u;
    } else {
        dst.scope_kind = lookup_scope_kind(scope_view, c.scope_id, c.scope_kind, wm.scope_seq);
        const bool same = frontier_scope_id.valid() && c.scope_id.valid() && (frontier_scope_id == c.scope_id);
        dst.same_scope = same ? 1u : 0u;
        bool nested = false;
        if (!same && scope_view && frontier_scope_id.valid() && c.scope_id.valid()) {
            nested = scope_view->is_nested_ancestor(frontier_scope_id, c.scope_id) ||
                     scope_view->is_nested_ancestor(c.scope_id, frontier_scope_id);
        }
        dst.scope_nested = nested ? 1u : 0u;
    }

    // 3. Epistemic revision fields
    if (cfg.ablate_epistemic) {
        dst.support_mass = 0.0f;
        dst.contradict_mass = 0.0f;
        dst.ambiguity_mass = 0.0f;
        dst.effective_applicability = 1.0f;
        dst.is_revision_target = 0u;
    } else {
        dst.support_mass = c.support_mass;
        dst.contradict_mass = c.contradict_mass;
        dst.ambiguity_mass = c.ambiguity_mass;
        dst.effective_applicability = c.effective_applicability;
        dst.is_revision_target = c.is_revision_target;
        if (interp_view && c.anchor_act_id.valid()) {
            TargetInterpretation ti{};
            TaggedRef act_ref{c.anchor_act_id.id, RefKind::ACT, {}};
            if (interp_view->lookup(act_ref, ti) && ti.revision_count > 0u) {
                dst.is_revision_target = 1u;
                dst.support_mass = std::max(dst.support_mass, ti.support_mass);
                dst.contradict_mass = std::max(dst.contradict_mass, ti.contradict_mass);
                dst.ambiguity_mass = std::max(dst.ambiguity_mass, ti.ambiguity_mass);
                dst.effective_applicability = std::min(dst.effective_applicability, ti.effective_applicability);
                if (ti.max_public_release_seq > wm.interp_seq) wm.interp_seq = ti.max_public_release_seq;
                if (ti.max_public_release_seq > dst.public_release_seq) dst.public_release_seq = ti.max_public_release_seq;
            }
        }
    }

    // 4. Relation role match flags
    if (cfg.ablate_relations) {
        dst.relation_role_match = 0u;
        dst.rel_flags = 0u;
    } else {
        dst.relation_role_match = c.relation_role_match;
        dst.rel_flags = c.rel_flags;
        if (!dst.relation_role_match && rel_view && c.anchor_act_id.valid()) {
            std::vector<RelationRecord> rtmp;
            rel_view->query_by_participant(TaggedRef{c.anchor_act_id.id, RefKind::ACT, {}}, rtmp, 1u);
            if (rtmp.empty()) rel_view->query_by_anchor(c.anchor_act_id, rtmp, 1u);
            if (!rtmp.empty()) {
                dst.relation_role_match = 1u;
                if (rtmp[0].max_public_release_seq > wm.rel_seq) wm.rel_seq = rtmp[0].max_public_release_seq;
                if (rtmp[0].assessment_role == RelAssessmentRole::REFERENT_SPLIT) dst.rel_flags |= 1u;
                if (rtmp[0].assessment_role == RelAssessmentRole::REFERENT_LINK)  dst.rel_flags |= 2u;
            }
        }
    }
}

void fill_slot_ref(ContextSlotRef& dst, const CandidateWindow& c, float score) {
    dst.act_id = c.anchor_act_id;
    dst.window_id = c.window_id;
    dst.hint = c.anchor_hint;
    dst.rel_time_ms = static_cast<float>(c.rel_time_ms);
    dst.score = score;
    dst.priming_val = c.priming_val;
    dst.role = c.role;
    dst.discovery_route = c.route;
    dst.present = 1u;
    dst.time_known = c.time_known;
    dst.same_track = c.same_track;
    dst.track_known = c.track_known;
    dst.is_summary = c.is_summary;
    dst.member_role = c.member_role;
    dst.depicted_hint = c.depicted_hint;
    dst.evidence_flags = c.evidence_flags;
    dst.public_release_seq = c.public_release_seq;
    dst.domain_compatible = c.domain_compatible;
    dst.signed_log_dt = c.signed_log_dt;
    dst.fine_lag_dt = c.fine_lag_dt;
    dst.same_scope = c.same_scope;
    dst.scope_nested = c.scope_nested;
    dst.scope_kind = c.scope_kind;
    dst.support_mass = c.support_mass;
    dst.contradict_mass = c.contradict_mass;
    dst.ambiguity_mass = c.ambiguity_mass;
    dst.effective_applicability = c.effective_applicability;
    dst.relation_role_match = c.relation_role_match;
    dst.is_revision_target = c.is_revision_target;
    dst.rel_flags = c.rel_flags;
}

void populate_tail_metadata(PreparedContextItem& item,
                            const ContextBuilderConfig& cfg,
                            uint32_t frontier_td,
                            uint32_t horizon_td,
                            uint8_t frontier_scope_kind,
                            uint32_t active_rel_count,
                            bool has_ref_split,
                            bool has_ref_unify,
                            bool has_nested_depiction) {
    // Horizon domain compatibility & multiscale time
    const bool hdcompat = (frontier_td != 0u && horizon_td != 0u && frontier_td == horizon_td);
    item.horizon_domain_compat = hdcompat ? 1u : 0u;
    if (item.horizon_known && hdcompat) {
        if (cfg.ablate_multiscale_time) {
            const float clamped_s = v4_clamp(item.horizon_ms * 0.001f, -10.0f, 10.0f);
            item.horizon_log_dt = clamped_s / 16.0f;
            item.horizon_fine_dt = 0.0f;
        } else {
            item.horizon_log_dt = v4_signed_log_dt(static_cast<double>(item.horizon_ms));
            item.horizon_fine_dt = v4_fine_lag_dt(static_cast<double>(item.horizon_ms));
        }
    } else {
        item.horizon_log_dt = 0.0f;
        item.horizon_fine_dt = 0.0f;
    }

    item.frontier_scope_kind = cfg.ablate_scope ? 0u : frontier_scope_kind;

    // Route densities across all 10 DiscoveryRoute lanes + slot summary stats
    uint32_t route_counts[V4_DISCOVERY_ROUTE_COUNT]{};
    uint32_t total_present = 0u;
    float max_sup = 0.0f, max_con = 0.0f, max_amb = 0.0f;
    float min_app = 1.0f;
    uint8_t active_flags = 0u;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        const auto& sl = item.slots[s];
        if (!sl.present) continue;
        ++total_present;
        const uint32_t rt = static_cast<uint32_t>(sl.discovery_route);
        if (rt < V4_DISCOVERY_ROUTE_COUNT) route_counts[rt] += 1u;
        if (sl.support_mass > max_sup) max_sup = sl.support_mass;
        if (sl.contradict_mass > max_con) max_con = sl.contradict_mass;
        if (sl.ambiguity_mass > max_amb) max_amb = sl.ambiguity_mass;
        if (sl.effective_applicability < min_app) min_app = sl.effective_applicability;
        active_flags |= sl.rel_flags;
        if (!cfg.ablate_scope && is_depicted_or_fictional_kind(sl.scope_kind)) {
            has_nested_depiction = true;
        }
        if (sl.rel_flags & 1u) has_ref_split = true;
        if (sl.rel_flags & 2u) has_ref_unify = true;
    }
    item.active_rel_flags = cfg.ablate_relations ? 0u : active_flags;
    const float inv_tot = (total_present > 0u) ? (1.0f / static_cast<float>(total_present)) : 0.0f;
    for (uint32_t r = 0; r < V4_DISCOVERY_ROUTE_COUNT; ++r) {
        item.route_density[r] = static_cast<float>(route_counts[r]) * inv_tot;
    }

    // rel_summary[8]:
    // [0] active_rel_count_norm, [1] max_support, [2] max_contradict, [3] max_ambiguity,
    // [4] min_applicability, [5] has_referent_split, [6] has_referent_unify, [7] has_nested_depiction
    const float rc_f = static_cast<float>(active_rel_count);
    item.rel_summary[0] = cfg.ablate_relations ? 0.0f : (rc_f / (1.0f + rc_f));
    item.rel_summary[1] = cfg.ablate_epistemic ? 0.0f : (max_sup / (1.0f + max_sup));
    item.rel_summary[2] = cfg.ablate_epistemic ? 0.0f : (max_con / (1.0f + max_con));
    item.rel_summary[3] = cfg.ablate_epistemic ? 0.0f : v4_clamp(max_amb, 0.0f, 1.0f);
    item.rel_summary[4] = cfg.ablate_epistemic ? 1.0f : v4_clamp(min_app, 0.0f, 1.0f);
    item.rel_summary[5] = (!cfg.ablate_relations && has_ref_split) ? 1.0f : 0.0f;
    item.rel_summary[6] = (!cfg.ablate_relations && has_ref_unify) ? 1.0f : 0.0f;
    item.rel_summary[7] = (!cfg.ablate_scope && has_nested_depiction) ? 1.0f : 0.0f;
}

// Collect relation-discovered candidates including nested relation-to-relation links
// up to V4_REL_COMPOSE_MAX_DEPTH.
void discover_relation_refs(ActId head_act_id,
                            const RelationView* rel_view,
                            const InterpretationView* interp_view,
                            uint32_t max_items,
                            bool ablate_relations,
                            bool ablate_epistemic,
                            std::vector<CandidateWindow>& out_cands,
                            uint64_t& io_rel_wm,
                            uint64_t& io_interp_wm,
                            uint32_t& out_active_rel_count,
                            bool& out_has_ref_split,
                            bool& out_has_ref_unify) {
    out_active_rel_count = 0u;
    if (ablate_relations || !rel_view || !head_act_id.valid()) return;

    std::vector<RelationRecord> frontier_rels;
    std::vector<RelationRecord> tmp;
    rel_view->query_by_participant(TaggedRef{head_act_id.id, RefKind::ACT, {}}, frontier_rels, max_items);
    rel_view->query_by_anchor(head_act_id, tmp, max_items);
    frontier_rels.insert(frontier_rels.end(), tmp.begin(), tmp.end());

    std::vector<LogicalId> seen_rels;
    auto rel_seen = [&](LogicalId id) {
        for (const auto& s : seen_rels) if (s == id) return true;
        return false;
    };

    for (uint32_t depth = 0; depth < V4_REL_COMPOSE_MAX_DEPTH && !frontier_rels.empty(); ++depth) {
        std::vector<RelationRecord> next_rels;
        for (const auto& rec : frontier_rels) {
            if (!rec.rel_id.valid() || rel_seen(rec.rel_id.id)) continue;
            seen_rels.push_back(rec.rel_id.id);
            ++out_active_rel_count;
            if (rec.max_public_release_seq > io_rel_wm) io_rel_wm = rec.max_public_release_seq;
            if (rec.assessment_role == RelAssessmentRole::REFERENT_SPLIT) out_has_ref_split = true;
            if (rec.assessment_role == RelAssessmentRole::REFERENT_LINK)  out_has_ref_unify = true;

            // Check epistemic revision attached directly to this RELATION ref
            float r_sup = 0.0f, r_con = 0.0f, r_amb = 0.0f, r_app = 1.0f;
            uint8_t r_rev = 0u;
            uint64_t r_wm = rec.max_public_release_seq;
            if (!ablate_epistemic && interp_view) {
                TargetInterpretation rti{};
                if (interp_view->lookup(TaggedRef{rec.rel_id.id, RefKind::RELATION, {}}, rti) &&
                    rti.revision_count > 0u) {
                    r_sup = rti.support_mass;
                    r_con = rti.contradict_mass;
                    r_amb = rti.ambiguity_mass;
                    r_app = rti.effective_applicability;
                    r_rev = 1u;
                    if (rti.max_public_release_seq > io_interp_wm) io_interp_wm = rti.max_public_release_seq;
                    if (rti.max_public_release_seq > r_wm) r_wm = rti.max_public_release_seq;
                    if (rti.has_referent_split) out_has_ref_split = true;
                    if (rti.has_referent_unify) out_has_ref_unify = true;
                }
            }

            auto emit_act = [&](ActId aid) {
                if (!aid.valid() || aid == head_act_id || out_cands.size() >= max_items) return;
                CandidateWindow cw{};
                cw.anchor_act_id = aid;
                cw.scope_id = rec.scope_id;
                cw.time_domain_id = rec.rep_time.time_domain_id ? rec.rep_time.time_domain_id : 1u;
                cw.time_known = rec.rep_time.rep_time_known;
                cw.route = DiscoveryRoute::RELATION_REF;
                cw.relation_role_match = 1u;
                cw.public_release_seq = r_wm;
                cw.is_revision_target = r_rev;
                cw.support_mass = r_sup;
                cw.contradict_mass = r_con;
                cw.ambiguity_mass = r_amb;
                cw.effective_applicability = r_app;
                if (rec.assessment_role == RelAssessmentRole::REFERENT_SPLIT) cw.rel_flags |= 1u;
                if (rec.assessment_role == RelAssessmentRole::REFERENT_LINK)  cw.rel_flags |= 2u;
                out_cands.push_back(cw);
            };

            emit_act(rec.anchor_act_id);
            for (uint32_t pi = 0; pi < rec.participant_count && pi < V4_REL_PARTICIPANTS_MAX; ++pi) {
                const auto& pt = rec.participants[pi];
                if (!pt.target.valid()) continue;
                if (pt.target.kind == RefKind::ACT) {
                    emit_act(ActId(pt.target.id));
                } else if (pt.target.kind == RefKind::RELATION) {
                    RelationRecord target_rel{};
                    if (rel_view->find(RelId(pt.target.id), target_rel)) {
                        next_rels.push_back(target_rel);
                    }
                }
            }

            // Also follow meta-relations targeting this relation
            std::vector<RelationRecord> meta;
            rel_view->query_meta_relations(rec.rel_id, meta, 8u);
            next_rels.insert(next_rels.end(), meta.begin(), meta.end());
        }
        frontier_rels = std::move(next_rels);
    }
}

void discover_revision_targets(ActId head_act_id,
                               const RelationView* rel_view,
                               const InterpretationView* interp_view,
                               uint32_t max_items,
                               bool ablate_epistemic,
                               std::vector<CandidateWindow>& out_cands,
                               uint64_t& io_interp_wm,
                               bool& out_has_ref_split,
                               bool& out_has_ref_unify) {
    if (ablate_epistemic || !interp_view) return;
    for (const auto& kv : interp_view->by_target) {
        if (out_cands.size() >= max_items) break;
        const TargetInterpretation& ti = kv.second;
        if (ti.revision_count == 0u) continue;
        ActId target_act{};
        ScopeId target_scope{};
        uint32_t target_td = 1u;
        uint8_t rel_match = 0u;
        if (kv.first.kind == RefKind::ACT) {
            target_act = ActId(kv.first.id);
        } else if (kv.first.kind == RefKind::RELATION && rel_view) {
            RelationRecord rec{};
            if (rel_view->find(RelId(kv.first.id), rec)) {
                target_act = rec.anchor_act_id;
                target_scope = rec.scope_id;
                target_td = rec.rep_time.time_domain_id ? rec.rep_time.time_domain_id : 1u;
                rel_match = 1u;
            }
        }
        if (!target_act.valid() || target_act == head_act_id) continue;
        if (ti.max_public_release_seq > io_interp_wm) io_interp_wm = ti.max_public_release_seq;
        if (ti.has_referent_split) out_has_ref_split = true;
        if (ti.has_referent_unify) out_has_ref_unify = true;

        CandidateWindow cw{};
        cw.anchor_act_id = target_act;
        cw.scope_id = target_scope;
        cw.time_domain_id = target_td;
        cw.route = DiscoveryRoute::REVISION_TARGET;
        cw.is_revision_target = 1u;
        cw.relation_role_match = rel_match;
        cw.support_mass = ti.support_mass;
        cw.contradict_mass = ti.contradict_mass;
        cw.ambiguity_mass = ti.ambiguity_mass;
        cw.effective_applicability = ti.effective_applicability;
        cw.public_release_seq = ti.max_public_release_seq;
        cw.is_rare_or_contradict = (ti.contradict_mass > 0.0f) ? 1u : 0u;
        out_cands.push_back(cw);
    }
}

}  // namespace

ContextBuildOutput ContextBuilder::build(const ContextBuildInput& in,
                                         const SlabStore* slab_store,
                                         const AssociationStore* assoc_store,
                                         const RendezvousIndex* rdv_index,
                                         const std::vector<CandidateWindow>* retained_lookup) const {
    ContextBuildOutput out;
    out.item = PreparedContextItem{};
    out.item.frontier = in.frontier;
    out.item.model_slot_idx = in.model_slot_idx;
    out.item.horizon_ms = in.horizon_ms;
    out.item.horizon_known = in.horizon_known;
    out.item.h_mask = in.h_mask;
    out.item.h_dim = in.h_dim;
    out.item.h_version = in.h_version;
    std::memcpy(out.item.h_vec, in.h_vec, sizeof(out.item.h_vec));

    out.watermarks.own_seq = in.head_release_seq;
    out.watermarks.mod_seq = in.mod_release_seq;
    out.watermarks.model_seq = in.model_release_seq;
    out.watermarks.h_seq = in.h_release_seq;

    if (in.has_prev) {
        out.item.has_recent_disp = 1u;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            out.item.recent_disp[d] = in.z_head[d] - in.z_prev[d];
        }
        out.item.recent_dt_ms = in.horizon_known ? in.horizon_ms : 10.0f;
    }

    // 1. Start merged pre-shortlist pool with caller-provided candidates.
    std::vector<CandidateWindow> merged;
    merged.reserve(in.pool.size() + cfg_.a1_merge_cap + cfg_.a3_merge_cap + 16u);
    for (const auto& c : in.pool) {
        bool dup = false;
        for (const auto& e : merged) {
            if (same_cand_ref(c, e)) { dup = true; break; }
        }
        if (!dup) merged.push_back(c);
    }

    // 2. Optional RendezvousIndex shortlist (derived reverse index; may be disabled/lagged).
    if (rdv_index && rdv_index->enabled()) {
        uint64_t idx_wm = 0;
        auto postings = rdv_index->query_shortlist(in.z_head, in.now_ms, cfg_.shortlist_cap, &idx_wm);
        if (idx_wm > out.watermarks.index_seq) out.watermarks.index_seq = idx_wm;
        for (const auto& p : postings) {
            CandidateWindow cw{};
            cw.window_id = p.window_id;
            cw.anchor_act_id = p.act_id;
            cw.anchor_hint = p.hint;
            cw.role = p.role;
            cw.route = DiscoveryRoute::ANN;
            cw.public_release_seq = p.public_release_seq;
            bool ok = false;
            if (slab_store) {
                ok = (slab_store->resolve_occurrence(p.act_id, p.hint, cw.z_anchor) == ResolveStatus::EXACT);
            }
            if (!ok) continue;
            bool dup = false;
            for (const auto& e : merged) {
                if (same_cand_ref(cw, e)) { dup = true; break; }
            }
            if (!dup) merged.push_back(cw);
        }
    }

    // 3. C1/C2 PRE-SHORTLIST DISCOVERY LANE: merge A1 active primed top-K BEFORE truncation!
    if (cfg_.law != ContextLaw::C0_ENDPOINT && assoc_store && assoc_store->config().enable_a1) {
        uint64_t a1_wm = 0;
        auto primed = assoc_store->publish_active_primed(in.now_ms, cfg_.a1_merge_cap, &a1_wm);
        if (a1_wm > out.watermarks.a1_seq) out.watermarks.a1_seq = a1_wm;
        for (const auto& pc : primed) {
            CandidateWindow cw{};
            cw.window_id = pc.key.window_id;
            cw.anchor_act_id = pc.anchor_act_id;
            cw.anchor_hint = pc.hint;
            cw.role = pc.key.role;
            cw.route = DiscoveryRoute::A1_PRIMED;
            cw.priming_val = pc.priming_val;
            cw.public_release_seq = pc.max_public_release_seq;

            bool resolved = false;
            if (retained_lookup) {
                for (const auto& r : *retained_lookup) {
                    if ((r.window_id.valid() && r.window_id == pc.key.window_id) ||
                        (r.anchor_act_id.valid() && r.anchor_act_id == pc.anchor_act_id)) {
                        cw = r;
                        cw.route = DiscoveryRoute::A1_PRIMED;
                        cw.priming_val = pc.priming_val;
                        resolved = true;
                        break;
                    }
                }
            }
            if (!resolved && slab_store && pc.anchor_act_id.valid()) {
                resolved = (slab_store->resolve_occurrence(pc.anchor_act_id, pc.hint, cw.z_anchor) == ResolveStatus::EXACT);
            }
            if (!resolved) continue;

            // Deduplicate by exact ref while preserving A1_PRIMED discovery route & priming_val.
            bool found = false;
            for (auto& e : merged) {
                if (same_cand_ref(cw, e)) {
                    e.priming_val = std::max(e.priming_val, pc.priming_val);
                    e.route = DiscoveryRoute::A1_PRIMED;
                    found = true;
                    break;
                }
            }
            if (!found) {
                merged.push_back(cw);
                out.a1_merged_count += 1u;
            }
        }
    }

    // 4. Optional A3 durable bridge lane (merged pre-shortlist).
    if (cfg_.law == ContextLaw::C2_DIVERSE && assoc_store && assoc_store->config().enable_a3 &&
        in.a3_src_key_hash != 0ULL) {
        auto brs = assoc_store->query_bridges(in.a3_src_key_hash, in.now_ms, cfg_.a3_merge_cap);
        for (const auto& br : brs) {
            CandidateWindow cw{};
            cw.window_id = br.dst_window_id;
            cw.anchor_act_id = br.dst_act_id;
            cw.anchor_hint = br.dst_hint;
            cw.role = br.origin_role;
            cw.route = DiscoveryRoute::A3_BRIDGE;
            cw.priming_val = br.strength;
            bool resolved = false;
            if (retained_lookup) {
                for (const auto& r : *retained_lookup) {
                    if ((r.window_id.valid() && r.window_id == br.dst_window_id) ||
                        (r.anchor_act_id.valid() && r.anchor_act_id == br.dst_act_id)) {
                        cw = r;
                        cw.route = DiscoveryRoute::A3_BRIDGE;
                        cw.priming_val = br.strength;
                        resolved = true;
                        break;
                    }
                }
            }
            if (!resolved && slab_store && br.dst_act_id.valid()) {
                resolved = (slab_store->resolve_occurrence(br.dst_act_id, br.dst_hint, cw.z_anchor) == ResolveStatus::EXACT);
            }
            if (!resolved) continue;
            bool dup = false;
            for (const auto& e : merged) {
                if (same_cand_ref(cw, e)) { dup = true; break; }
            }
            if (!dup) {
                merged.push_back(cw);
                out.a3_merged_count += 1u;
            }
        }
    }

    // 4b. Pre-shortlist RELATION_REF discovery lane (including nested relation-to-relation links).
    const ScopeId f_scope_id = in.frontier_scope_id.valid() ? in.frontier_scope_id : in.frontier.scope_id;
    const uint32_t f_td = in.frontier_time_domain_id ? in.frontier_time_domain_id
                                                     : (in.frontier.time_domain_id ? in.frontier.time_domain_id : 1u);
    const uint8_t f_scope_kind = cfg_.ablate_scope
                                     ? 0u
                                     : lookup_scope_kind(in.scope_view.get(), f_scope_id,
                                                         in.frontier.scope_kind, out.watermarks.scope_seq);
    uint32_t active_rel_count = 0u;
    bool has_ref_split = false;
    bool has_ref_unify = false;
    bool has_nested_depiction = (!cfg_.ablate_scope && is_depicted_or_fictional_kind(f_scope_kind));

    auto resolve_cw_vec = [&](CandidateWindow& cw) -> bool {
        if (retained_lookup) {
            for (const auto& r : *retained_lookup) {
                if ((cw.window_id.valid() && r.window_id == cw.window_id) ||
                    (cw.anchor_act_id.valid() && r.anchor_act_id == cw.anchor_act_id)) {
                    std::memcpy(cw.z_anchor, r.z_anchor, sizeof(cw.z_anchor));
                    cw.anchor_hint = r.anchor_hint;
                    cw.window_id = r.window_id;
                    cw.role = r.role;
                    cw.rel_time_ms = r.rel_time_ms;
                    if (!cw.scope_id.valid()) cw.scope_id = r.scope_id;
                    if (cw.scope_kind == 0u) cw.scope_kind = r.scope_kind;
                    if (r.time_domain_id != 0u && cw.time_domain_id == 1u) cw.time_domain_id = r.time_domain_id;
                    cw.time_known = r.time_known;
                    if (r.has_next) {
                        cw.has_next = r.has_next;
                        cw.next_act_id = r.next_act_id;
                        cw.next_hint = r.next_hint;
                        cw.dt_ms = r.dt_ms;
                        std::memcpy(cw.z_next, r.z_next, sizeof(cw.z_next));
                    }
                    return true;
                }
            }
        }
        if (slab_store && cw.anchor_act_id.valid()) {
            OccurrenceMeta m{};
            if (slab_store->resolve_occurrence(cw.anchor_act_id, cw.anchor_hint, cw.z_anchor, &m) == ResolveStatus::EXACT) {
                cw.role = m.role;
                if (!cw.scope_id.valid()) cw.scope_id = m.scope_id;
                if (m.rep_time.time_domain_id != 0u) cw.time_domain_id = m.rep_time.time_domain_id;
                return true;
            }
        }
        return false;
    };

    if (!cfg_.ablate_relations && in.rel_view) {
        std::vector<CandidateWindow> rel_cands;
        discover_relation_refs(in.frontier.head_act_id, in.rel_view.get(), in.interp_view.get(),
                               cfg_.rel_merge_cap, cfg_.ablate_relations, cfg_.ablate_epistemic,
                               rel_cands, out.watermarks.rel_seq, out.watermarks.interp_seq,
                               active_rel_count, has_ref_split, has_ref_unify);
        for (auto& cw : rel_cands) {
            if (!resolve_cw_vec(cw)) continue;
            bool found = false;
            for (auto& e : merged) {
                if (same_cand_ref(cw, e)) {
                    e.relation_role_match = 1u;
                    e.rel_flags |= cw.rel_flags;
                    if (cw.is_revision_target) {
                        e.is_revision_target = 1u;
                        e.support_mass = std::max(e.support_mass, cw.support_mass);
                        e.contradict_mass = std::max(e.contradict_mass, cw.contradict_mass);
                        e.ambiguity_mass = std::max(e.ambiguity_mass, cw.ambiguity_mass);
                        e.effective_applicability = std::min(e.effective_applicability, cw.effective_applicability);
                    }
                    if (cw.public_release_seq > e.public_release_seq) e.public_release_seq = cw.public_release_seq;
                    found = true;
                    break;
                }
            }
            if (!found) {
                merged.push_back(cw);
            }
            out.relation_route_hits += 1u;
        }
    }

    // 4c. Pre-shortlist REVISION_TARGET discovery lane (pulls revised claims even outside ANN shortlist!).
    if (!cfg_.ablate_epistemic && in.interp_view) {
        std::vector<CandidateWindow> rev_cands;
        discover_revision_targets(in.frontier.head_act_id, in.rel_view.get(), in.interp_view.get(),
                                  cfg_.rev_merge_cap, cfg_.ablate_epistemic,
                                  rev_cands, out.watermarks.interp_seq,
                                  has_ref_split, has_ref_unify);
        for (auto& cw : rev_cands) {
            if (!resolve_cw_vec(cw)) continue;
            bool found = false;
            for (auto& e : merged) {
                if (same_cand_ref(cw, e)) {
                    e.is_revision_target = 1u;
                    e.support_mass = std::max(e.support_mass, cw.support_mass);
                    e.contradict_mass = std::max(e.contradict_mass, cw.contradict_mass);
                    e.ambiguity_mass = std::max(e.ambiguity_mass, cw.ambiguity_mass);
                    e.effective_applicability = std::min(e.effective_applicability, cw.effective_applicability);
                    e.relation_role_match = static_cast<uint8_t>(e.relation_role_match | cw.relation_role_match);
                    if (e.route == DiscoveryRoute::ANN || e.route == DiscoveryRoute::CO_CONTEXT) {
                        e.route = DiscoveryRoute::REVISION_TARGET;
                    }
                    if (cw.public_release_seq > e.public_release_seq) e.public_release_seq = cw.public_release_seq;
                    found = true;
                    break;
                }
            }
            if (!found) {
                merged.push_back(cw);
            }
            out.revision_route_hits += 1u;
        }
    }

    out.pre_shortlist_count = static_cast<uint32_t>(merged.size());

    // 5. Score & rank merged pool.
    struct Scored {
        size_t idx;
        float  score;
    };
    std::vector<Scored> ranked;
    ranked.reserve(merged.size());
    for (size_t i = 0; i < merged.size(); ++i) {
        ranked.push_back(Scored{i, score_candidate(in.z_head, in.z_prev, in.has_prev != 0, merged[i])});
    }
    std::sort(ranked.begin(), ranked.end(), [](const Scored& a, const Scored& b) {
        return a.score > b.score;
    });

    // Truncate to shortlist cap while preserving eligible A1_PRIMED / A3_BRIDGE /
    // RELATION_REF / REVISION_TARGET candidates discovered pre-shortlist so distant
    // active/revised/linked windows aren't wiped out by endpoint top-K.
    auto is_priority_lane = [](DiscoveryRoute rt) {
        return rt == DiscoveryRoute::A1_PRIMED || rt == DiscoveryRoute::A3_BRIDGE ||
               rt == DiscoveryRoute::RELATION_REF || rt == DiscoveryRoute::REVISION_TARGET;
    };
    if (ranked.size() > cfg_.shortlist_cap) {
        std::vector<Scored> kept;
        kept.reserve(cfg_.shortlist_cap);
        const size_t lane_cap = std::max<size_t>(4u, cfg_.shortlist_cap / 2u);
        size_t reserved_n = 0;
        for (const auto& sc : ranked) {
            if (is_priority_lane(merged[sc.idx].route) && reserved_n < lane_cap) {
                kept.push_back(sc);
                ++reserved_n;
            }
        }
        for (const auto& sc : ranked) {
            if (kept.size() >= cfg_.shortlist_cap) break;
            if (is_priority_lane(merged[sc.idx].route)) {
                bool already = false;
                for (const auto& k : kept) {
                    if (k.idx == sc.idx) { already = true; break; }
                }
                if (already) continue;
            }
            kept.push_back(sc);
        }
        ranked = std::move(kept);
    }

    // 6. Populate up to 12 ordered F1/F2 slots + up to 4 P1 candidates.
    std::vector<uint8_t> used(ranked.size(), 0u);
    auto place_slot = [&](uint32_t slot_idx, size_t rpos) {
        const CandidateWindow& c = merged[ranked[rpos].idx];
        fill_slot_ref(out.item.slots[slot_idx], c, ranked[rpos].score);
        populate_gen2_slot_fields(out.item.slots[slot_idx], c, cfg_,
                                  f_scope_id, f_td,
                                  in.scope_view.get(), in.rel_view.get(), in.interp_view.get(),
                                  out.watermarks);
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
        if (c.route == DiscoveryRoute::A1_PRIMED) out.a1_in_final_slots = true;
        if (c.route == DiscoveryRoute::A3_BRIDGE) out.a3_in_final_slots = true;
        used[rpos] = 1u;
    };

    uint32_t own_pos = 0, older_pos = 4, other_pos = 6, group_pos = 8;
    for (size_t r = 0; r < ranked.size(); ++r) {
        const CandidateWindow& c = merged[ranked[r].idx];
        if (c.route == DiscoveryRoute::OWN && own_pos < 4u) {
            place_slot(own_pos++, r);
        } else if ((c.route == DiscoveryRoute::OLDER_ANCHOR || c.is_rare_or_contradict) &&
                   cfg_.law == ContextLaw::C2_DIVERSE && older_pos < 6u) {
            place_slot(older_pos++, r);
        } else if (c.route == DiscoveryRoute::GROUP && group_pos < 12u) {
            place_slot(group_pos++, r);
        } else if ((c.route == DiscoveryRoute::A1_PRIMED || c.route == DiscoveryRoute::A3_BRIDGE ||
                    c.route == DiscoveryRoute::ANN || c.route == DiscoveryRoute::CO_CONTEXT ||
                    c.route == DiscoveryRoute::RELATION_REF || c.route == DiscoveryRoute::REVISION_TARGET) &&
                   other_pos < 8u) {
            place_slot(other_pos++, r);
        }
    }
    // Fill remaining open slots in ranked order.
    for (size_t r = 0; r < ranked.size(); ++r) {
        if (used[r]) continue;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (!out.item.slots[s].present) {
                place_slot(s, r);
                break;
            }
        }
    }

    // Populate P1 candidates (up to 4) + A1 priming offsets + scope/domain guards.
    uint32_t p1_n = 0;
    for (size_t r = 0; r < ranked.size() && p1_n < V4_P1_MAX_CANDS; ++r) {
        const CandidateWindow& c = merged[ranked[r].idx];
        if (!c.has_next) continue;
        P1CandidateItem& pc = out.item.p1_candidates[p1_n];
        pc.valid = 1u;
        pc.is_summary = c.is_summary;
        const uint8_t c_skind = lookup_scope_kind(in.scope_view.get(), c.scope_id, c.scope_kind, out.watermarks.scope_seq);
        compute_scope_domain_compat(f_scope_id, f_scope_kind, f_td,
                                    c.scope_id, c_skind, c.time_domain_id,
                                    in.scope_view.get(), cfg_.ablate_scope,
                                    pc.scope_compatible, pc.domain_compatible);
        if (!pc.scope_compatible || !pc.domain_compatible) out.p1_scope_rejected += 1u;
        pc.z_hint = c.anchor_hint;
        pc.z_act_id = c.anchor_act_id;
        pc.y_hint = c.next_hint;
        pc.y_act_id = c.next_act_id;
        pc.dt_ms = c.dt_ms;
        pc.score = ranked[r].score;
        std::memcpy(pc.z_inline, c.z_anchor, sizeof(pc.z_inline));
        std::memcpy(pc.y_inline, c.z_next, sizeof(pc.y_inline));
        out.item.p1_dt_ms[p1_n] = c.dt_ms;
        out.item.a1_priming[p1_n] = c.priming_val;
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
        ++p1_n;
    }

    // 7. A2 approximate-context habituation + D1 disposition offset.
    if (assoc_store) {
        uint64_t a2_wm = 0;
        out.item.a2_rep_hab = assoc_store->query_a2(in.a2_key, in.z_head, in.now_ms, &a2_wm);
        if (a2_wm > out.watermarks.a2_seq) out.watermarks.a2_seq = a2_wm;
        if (assoc_store->config().enable_d1 && in.d1_key_hash != 0ULL) {
            out.item.d1_disp_offset = assoc_store->query_disposition_offset(in.d1_key_hash, in.d1_action_code);
            if (assoc_store->max_watermark_d1() > out.watermarks.d1_seq) {
                out.watermarks.d1_seq = assoc_store->max_watermark_d1();
            }
        }
    }

    // 8. Populate Gen-2 tail metadata + ContextRecipe watermarks.
    const uint32_t h_td = in.horizon_time_domain_id ? in.horizon_time_domain_id : f_td;
    populate_tail_metadata(out.item, cfg_, f_td, h_td, f_scope_kind,
                           active_rel_count, has_ref_split, has_ref_unify, has_nested_depiction);
    out.recipe.anchor_act_id = in.frontier.head_act_id;
    out.recipe.profile_id = in.frontier.active_profile_id;
    out.recipe.group_id = in.frontier.group_id;
    out.recipe.lifetime_ms = in.now_ms;
    out.recipe.rel_wm = out.watermarks.rel_seq;
    out.recipe.scope_wm = out.watermarks.scope_seq;
    out.recipe.interp_wm = out.watermarks.interp_seq;
    out.recipe.max_public_release_seq = out.watermarks.max_all();
    out.recipe.horizon_ms = in.horizon_ms;
    out.recipe.horizon_known = in.horizon_known;
    uint8_t sc = 0u;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        out.recipe.slots[s] = out.item.slots[s];
        if (out.item.slots[s].present) ++sc;
    }
    out.recipe.slot_count = sc;

    return out;
}

ContextBuildOutput ContextBuilder::build_multi_route(const MultiRouteInput& in,
                                                     const TrajectoryHistoryTable& traj_hist,
                                                     const GroupHistoryIndex& grp_hist,
                                                     SlabStore& slab_store,
                                                     const AssociationStore& assoc_store,
                                                     const A3BridgeStore& a3_store,
                                                     const DispositionStore& disp_store) const {
    ContextBuildOutput out;
    const GeometryProfile& geom_ref = in.geom_ptr ? *in.geom_ptr : in.geom;
    out.item = PreparedContextItem{};
    out.item.frontier = in.frontier;
    out.item.horizon_ms = in.horizon_ms;
    out.item.horizon_known = in.horizon_known;
    out.item.model_slot_idx = in.model_pkg ? in.model_pkg->device_slot : V4_NO_MODEL_SLOT;

    out.watermarks.own_seq = in.head_release_seq;
    out.watermarks.mod_seq = in.mod.max_public_release_seq;
    out.watermarks.organ_seq = in.organ_wm;
    if (in.model_pkg) {
        out.watermarks.model_seq = in.model_pkg->max_public_release_seq;
        out.watermarks.h_seq = in.model_pkg->h_basis.max_public_release_seq();
    }

    const ScopeId f_scope_id = in.frontier_scope_id.valid() ? in.frontier_scope_id : in.frontier.scope_id;
    const uint32_t f_td = in.frontier_time_domain_id ? in.frontier_time_domain_id
                                                     : (in.frontier.time_domain_id ? in.frontier.time_domain_id : 1u);
    const uint8_t f_scope_kind = cfg_.ablate_scope
                                     ? 0u
                                     : lookup_scope_kind(in.scope_view.get(), f_scope_id,
                                                         in.frontier.scope_kind, out.watermarks.scope_seq);
    uint32_t active_rel_count = 0u;
    bool has_ref_split = false;
    bool has_ref_unify = false;
    bool has_nested_depiction = (!cfg_.ablate_scope && is_depicted_or_fictional_kind(f_scope_kind));

    float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
    auto set_slot = [&](uint32_t idx, const CandidateWindow& c, float score) {
        if (idx >= V4_F1_SLOTS) return;
        fill_slot_ref(out.item.slots[idx], c, score);
        populate_gen2_slot_fields(out.item.slots[idx], c, cfg_,
                                  f_scope_id, f_td,
                                  in.scope_view.get(), in.rel_view.get(), in.interp_view.get(),
                                  out.watermarks);
        std::memcpy(slot_vecs[idx], c.z_anchor, sizeof(slot_vecs[idx]));
        if (out.item.slots[idx].public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = out.item.slots[idx].public_release_seq;
        }
    };

    auto stage_summary_rec = [&](const SummaryEndpointRecord& rec, PhysHint& out_hint) -> bool {
        if (in.summary_staging_slot == V4_NO_SLOT) {
            out_hint = PhysHint{};
            return true;
        }
        return slab_store.stage_summary_endpoint(in.summary_staging_slot, rec, out_hint);
    };

    auto resolve_hot_or_summary = [&](ActId& io_act_id,
                                      WindowId& io_win_id,
                                      PhysHint& io_hint,
                                      float out_z[V4_DIM],
                                      uint8_t& out_is_summary,
                                      uint64_t& io_rel_seq,
                                      OccurrenceMeta* out_meta,
                                      bool count_recall) -> bool {
        if (io_act_id.valid() &&
            slab_store.resolve_occurrence(io_act_id, io_hint, out_z, out_meta) == ResolveStatus::EXACT) {
            if (!io_hint.has_hint()) {
                (void)slab_store.lookup_hint(io_act_id, io_hint);
            }
            out_is_summary = 0u;
            return io_hint.has_hint() || in.summary_staging_slot == V4_NO_SLOT;
        }
        if (io_win_id.valid() && !cfg_.enable_cold_recall) {
            // When cold recall is disabled, only permit warm summaries, not cold tier.
        }
        SummaryEndpointRecord rec;
        if (slab_store.resolve_summary_endpoint(io_act_id, io_win_id, geom_ref.key, rec) == ResolveStatus::SUMMARY) {
            if (rec.from_cold && !cfg_.enable_cold_recall) return false;
            PhysHint sh{};
            if (!stage_summary_rec(rec, sh)) return false;
            io_act_id = rec.logical_act_id;
            io_win_id = rec.window_id;
            io_hint = sh;
            out_is_summary = 1u;
            std::memcpy(out_z, rec.z_fp32, sizeof(float) * V4_DIM);
            if (rec.max_public_release_seq > io_rel_seq) io_rel_seq = rec.max_public_release_seq;
            if (out_meta) {
                *out_meta = OccurrenceMeta{};
                out_meta->act_id = rec.logical_act_id;
                out_meta->geom_key = rec.geom_key;
                out_meta->role = rec.role;
                out_meta->receipt_lifetime_ms = rec.endpoint_time_ms;
                out_meta->max_public_release_seq = rec.max_public_release_seq;
            }
            if (count_recall) {
                if (rec.from_cold) out.cold_recalls += 1u;
                else out.warm_recalls += 1u;
            }
            return true;
        }
        return false;
    };

    auto stage_cached_step_fallback = [&](ActId act_id,
                                          OccRole role,
                                          uint64_t t_ms,
                                          uint64_t rel_seq,
                                          const float z_src[V4_DIM],
                                          PhysHint& out_hint) -> bool {
        if (!act_id.valid() || !v4_vec_all_finite(z_src, V4_DIM)) return false;
        if (v4_vec_norm(z_src, V4_DIM) < V4_NORM_EPS) return false;
        SummaryEndpointRecord rec{};
        rec.status = ResolveStatus::SUMMARY;
        rec.window_id = WindowId(act_id.id);
        rec.logical_act_id = act_id;
        rec.geom_key = geom_ref.key;
        rec.role = role;
        rec.endpoint_time_ms = t_ms;
        rec.max_public_release_seq = rel_seq;
        rec.from_cold = 0u;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            rec.z_fp16[d] = v4_f32_to_f16(z_src[d]);
            rec.z_fp32[d] = v4_f16_to_f32(rec.z_fp16[d]);
        }
        return stage_summary_rec(rec, out_hint);
    };

    // 1. Slots 0..3 (OWN): ordered steps from TrajectoryHistoryTable::walk_own
    auto own_steps = traj_hist.walk_own(in.frontier.traj_id, cfg_.ablate_history ? 1u : 4u);
    for (size_t i = 0; i < own_steps.size() && i < 4u; ++i) {
        const auto& st = own_steps[i];
        CandidateWindow cw{};
        cw.anchor_act_id = st.act_id;
        cw.anchor_hint = st.hint;
        cw.role = st.role;
        cw.member_role = static_cast<uint8_t>(st.member_role);
        cw.depicted_hint = st.depicted_hint;
        cw.route = DiscoveryRoute::OWN;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(st.source_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.same_track = (in.frontier.track_hint != 0 && st.track_hint == in.frontier.track_hint) ? 1u : 0u;
        cw.track_known = (st.track_hint != 0) ? 1u : 0u;
        cw.public_release_seq = st.public_release_seq;
        cw.scope_id = st.scope_id.valid() ? st.scope_id : f_scope_id;
        cw.time_domain_id = st.time_domain_id ? st.time_domain_id : f_td;
        if (!resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                    cw.z_anchor, cw.is_summary, cw.public_release_seq, nullptr, true)) {
            std::memcpy(cw.z_anchor, st.z_256, sizeof(cw.z_anchor));
            if (!stage_cached_step_fallback(cw.anchor_act_id, cw.role, st.source_time_ms,
                                            cw.public_release_seq, st.z_256, cw.anchor_hint)) {
                continue;
            }
            cw.is_summary = 1u;
        }
        set_slot(static_cast<uint32_t>(i), cw, 1.0f - 0.05f * static_cast<float>(i));
    }
    if (own_steps.size() >= 2u) {
        out.item.has_recent_disp = 1u;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            out.item.recent_disp[d] = own_steps[0].z_256[d] - own_steps[1].z_256[d];
        }
        int64_t dt = static_cast<int64_t>(own_steps[0].source_time_ms) - static_cast<int64_t>(own_steps[1].source_time_ms);
        out.item.recent_dt_ms = (dt > 0) ? static_cast<float>(dt) : in.horizon_ms;
    }

    // 2. Slot 4 (OLDER_ANCHOR): older own step or fork parent ancestor
    TrajStep anc;
    if (!cfg_.ablate_history && traj_hist.walk_ancestor(in.frontier.traj_id, anc, 4u)) {
        CandidateWindow cw{};
        cw.anchor_act_id = anc.act_id;
        cw.anchor_hint = anc.hint;
        cw.role = anc.role;
        cw.member_role = static_cast<uint8_t>(anc.member_role);
        cw.route = DiscoveryRoute::OLDER_ANCHOR;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(anc.source_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.public_release_seq = anc.public_release_seq;
        bool ok_anc = resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                             cw.z_anchor, cw.is_summary, cw.public_release_seq, nullptr, true);
        if (!ok_anc) {
            std::memcpy(cw.z_anchor, anc.z_256, sizeof(cw.z_anchor));
            ok_anc = stage_cached_step_fallback(cw.anchor_act_id, cw.role, anc.source_time_ms,
                                                cw.public_release_seq, anc.z_256, cw.anchor_hint);
            if (ok_anc) cw.is_summary = 1u;
        }
        if (ok_anc) set_slot(4u, cw, 0.7f);
    }

    // 3. Slots 5..6 (A1_PRIMED / A3_BRIDGE): discovered pre-shortlist!
    uint32_t p1_n = 0;
    auto push_p1 = [&](const CandidateWindow& c, float score) {
        if (p1_n >= V4_P1_MAX_CANDS || !c.has_next) return;
        P1CandidateItem& pc = out.item.p1_candidates[p1_n];
        pc.valid = 1u;
        pc.is_summary = c.is_summary;
        const uint8_t c_skind = lookup_scope_kind(in.scope_view.get(), c.scope_id, c.scope_kind, out.watermarks.scope_seq);
        compute_scope_domain_compat(f_scope_id, f_scope_kind, f_td,
                                    c.scope_id, c_skind, c.time_domain_id,
                                    in.scope_view.get(), cfg_.ablate_scope,
                                    pc.scope_compatible, pc.domain_compatible);
        if (!pc.scope_compatible || !pc.domain_compatible) out.p1_scope_rejected += 1u;
        pc.z_hint = c.anchor_hint;
        pc.z_act_id = c.anchor_act_id;
        pc.y_hint = c.next_hint;
        pc.y_act_id = c.next_act_id;
        pc.dt_ms = c.dt_ms > 0.0f ? c.dt_ms : in.horizon_ms;
        pc.score = score;
        std::memcpy(pc.z_inline, c.z_anchor, sizeof(pc.z_inline));
        std::memcpy(pc.y_inline, c.z_next, sizeof(pc.y_inline));
        out.item.p1_dt_ms[p1_n] = pc.dt_ms;
        out.item.a1_priming[p1_n] = c.priming_val;
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
        ++p1_n;
    };

    std::vector<AssociativeBridge> brs;
    if (in.ctx_sig_hash != 0ULL) {
        uint64_t a3_wm = 0;
        brs = a3_store.query(in.ctx_sig_hash, in.now_ms, 2u, &a3_wm);
        if (a3_wm > out.watermarks.a3_seq) out.watermarks.a3_seq = a3_wm;
    }

    // AUD-V4-025R: Multi-pathway A1 relevance (A3 bridge, group/track/ancestry, geom cosine)
    if (assoc_store.config().enable_a1) {
        uint64_t a1_wm = 0;
        std::vector<ActivePrimedCandidate> local_primed;
        const std::vector<ActivePrimedCandidate>* primed_ptr = in.pre_published_a1;
        if (primed_ptr) {
            a1_wm = in.pre_published_a1_wm;
        } else {
            local_primed = assoc_store.publish_active_primed(in.now_ms, 8u, &a1_wm);
            primed_ptr = &local_primed;
        }
        if (a1_wm > out.watermarks.a1_seq) out.watermarks.a1_seq = a1_wm;
        float best_eff = -1.0f;
        CandidateWindow best_cw{};
        bool have_best = false;
        for (const auto& pc : *primed_ptr) {
            if (!pc.anchor_act_id.valid() || pc.anchor_act_id == in.frontier.head_act_id) continue;
            // Exact-math early skip: rel <= 1.0 so eff = priming_val * rel <= priming_val.
            if (pc.priming_val < cfg_.a1_admit_threshold || pc.priming_val <= best_eff) continue;
            bool dup = false;
            for (uint32_t s = 0; s < 5u; ++s) {
                if (out.item.slots[s].present && out.item.slots[s].act_id == pc.anchor_act_id) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            CandidateWindow cw{};
            cw.window_id = pc.key.window_id;
            cw.anchor_act_id = pc.anchor_act_id;
            cw.anchor_hint = pc.hint;
            cw.public_release_seq = pc.max_public_release_seq;
            OccurrenceMeta ameta{};
            if (!resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                        cw.z_anchor, cw.is_summary, cw.public_release_seq, &ameta, false)) {
                continue;
            }
            float rel_a3 = 0.0f;
            for (const auto& br : brs) {
                if (br.dst_act_id == pc.anchor_act_id ||
                    (pc.key.window_id.valid() && br.dst_window_id == pc.key.window_id)) {
                    rel_a3 = 1.0f;
                    break;
                }
            }
            float rel_grp = 0.0f;
            if ((in.frontier.group_id.valid() && ameta.group_id == in.frontier.group_id) ||
                (in.frontier.track_hint != 0ULL && ameta.track_hint == in.frontier.track_hint) ||
                (in.frontier.traj_id.valid() && ameta.traj_id == in.frontier.traj_id)) {
                rel_grp = 0.85f;
            }
            const float rel_geom = 0.5f * (v4_vec_dot(in.z_head, cw.z_anchor, V4_DIM) + 1.0f);
            const float rel = std::max(rel_a3, std::max(rel_grp, rel_geom));
            const float eff = pc.priming_val * rel;
            if (eff >= cfg_.a1_admit_threshold && eff > best_eff) {
                best_eff = eff;
                cw.role = pc.key.role;
                cw.route = DiscoveryRoute::A1_PRIMED;
                cw.priming_val = pc.priming_val;
                best_cw = cw;
                have_best = true;
            }
        }
        if (have_best) {
            if (best_cw.is_summary) {
                SummaryEndpointRecord srec;
                if (slab_store.resolve_summary_endpoint(best_cw.anchor_act_id, best_cw.window_id, geom_ref.key, srec) == ResolveStatus::SUMMARY) {
                    if (srec.from_cold) out.cold_recalls += 1u;
                    else out.warm_recalls += 1u;
                }
            }
            set_slot(5u, best_cw, v4_clamp(0.45f + 0.45f * best_eff, 0.0f, 1.0f));
            out.a1_merged_count += 1u;
            out.a1_in_final_slots = true;
        }
    }
    if (!brs.empty()) {
        const auto& br = brs[0];
        CandidateWindow cw{};
        cw.window_id = br.dst_window_id;
        cw.anchor_act_id = br.dst_act_id;
        cw.anchor_hint = br.dst_hint;
        if (resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                   cw.z_anchor, cw.is_summary, cw.public_release_seq, nullptr, true)) {
            cw.role = br.origin_role;
            cw.route = DiscoveryRoute::A3_BRIDGE;
            cw.priming_val = br.strength;
            set_slot(6u, cw, v4_clamp(0.45f + 0.35f * br.strength, 0.0f, 1.0f));
            out.a3_merged_count += 1u;
            out.a3_in_final_slots = true;
        }
    }

    // 4. Slots 7..8 (ANN / CO_CONTEXT): RendezvousSnapshot postings + EvidenceView weighting
    if (in.rdv_snap && in.rdv_snap->enabled) {
        uint64_t idx_wm = 0;
        auto postings = in.rdv_snap->query_shortlist(in.z_head, in.now_ms, 12u, &idx_wm);
        if (idx_wm > out.watermarks.index_seq) out.watermarks.index_seq = idx_wm;
        uint32_t ann_slot = 7u;
        for (const auto& p : postings) {
            if (p.act_id == in.frontier.head_act_id) continue;
            CandidateWindow cw{};
            cw.window_id = p.window_id;
            cw.anchor_act_id = p.act_id;
            cw.anchor_hint = p.hint;
            cw.public_release_seq = p.public_release_seq;
            if (!resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                        cw.z_anchor, cw.is_summary, cw.public_release_seq, nullptr, true)) {
                continue;
            }
            cw.role = p.role;
            cw.route = DiscoveryRoute::ANN;
            float sc = v4_clamp(0.5f * (v4_vec_dot(in.z_head, cw.z_anchor, V4_DIM) + 1.0f), 0.0f, 1.0f);
            if (in.evid_view) {
                EvidenceSummaryStats es;
                if (in.evid_view->lookup_act(p.act_id, es)) {
                    if (es.contradiction_count > 0) cw.evidence_flags |= 1u;
                    sc = v4_clamp(sc + 0.05f * std::min<uint32_t>(es.support_count, 4u)
                                     - 0.08f * std::min<uint32_t>(es.contradiction_count, 4u), 0.0f, 1.0f);
                }
            }
            // Pull valid successor from trajectory history for real P1 candidate (z_i -> y_i)!
            // PI distinction: separate external evidence-release ordering (public_release_seq >)
            // from internal causal ordering for endogenous steps sharing the same sensory watermark.
            if (p1_n < V4_P1_MAX_CANDS && p.traj_id.valid()) {
                auto psteps = traj_hist.walk_own(p.traj_id, 4u);
                for (size_t k = 1; k < psteps.size(); ++k) {
                    if (psteps[k].act_id != p.act_id) continue;
                    const bool ext_adv = (psteps[k - 1].public_release_seq > psteps[k].public_release_seq);
                    const bool endo_adv =
                        cfg_.c03_endogenous_p1 &&
                        (psteps[k - 1].public_release_seq == psteps[k].public_release_seq) &&
                        (psteps[k - 1].public_release_seq <= in.head_release_seq) &&
                        (psteps[k - 1].role == OccRole::IMAGINED || psteps[k - 1].role == OccRole::RECALLED) &&
                        (psteps[k - 1].receipt_ms >= psteps[k].receipt_ms) &&
                        (psteps[k - 1].act_id != psteps[k].act_id);
                    if (ext_adv || endo_adv) {
                        ActId ny_id = psteps[k - 1].act_id;
                        WindowId ny_win{};
                        PhysHint ny_hint = psteps[k - 1].hint;
                        uint8_t ny_sum = 0;
                        uint64_t ny_rel = psteps[k - 1].public_release_seq;
                        float ny_z[V4_DIM]{};
                        bool ny_ok = resolve_hot_or_summary(ny_id, ny_win, ny_hint, ny_z, ny_sum, ny_rel, nullptr, false);
                        if (!ny_ok) {
                            std::memcpy(ny_z, psteps[k - 1].z_256, sizeof(ny_z));
                            ny_hint = PhysHint{};  // P1 candidate cleanly falls back to y_inline when hint empty
                            ny_ok = v4_vec_all_finite(ny_z, V4_DIM);
                        }
                        if (ny_ok) {
                            cw.has_next = 1u;
                            cw.next_act_id = ny_id;
                            cw.next_hint = ny_hint;
                            if (ny_sum) cw.is_summary = 1u;
                            std::memcpy(cw.z_next, ny_z, sizeof(cw.z_next));
                            int64_t dt = static_cast<int64_t>(psteps[k - 1].source_time_ms) - static_cast<int64_t>(psteps[k].source_time_ms);
                            if (dt <= 0 && endo_adv) {
                                dt = static_cast<int64_t>(psteps[k - 1].receipt_ms) - static_cast<int64_t>(psteps[k].receipt_ms);
                            }
                            cw.dt_ms = dt > 0 ? static_cast<float>(dt) : in.horizon_ms;
                            if (ny_rel > out.watermarks.retained_seq) {
                                out.watermarks.retained_seq = ny_rel;
                            }
                            if (endo_adv) {
                                out.endogenous_p1_candidates += 1u;
                            }
                        }
                        break;
                    }
                }
            }
            if (ann_slot < 9u) {
                set_slot(ann_slot++, cw, sc);
            }
            if (cw.has_next && p1_n < V4_P1_MAX_CANDS) {
                push_p1(cw, sc);
            }
            if (ann_slot >= 9u && p1_n >= V4_P1_MAX_CANDS) break;
        }
    }

    // 5. Slots 9..10 (GROUP): simultaneous co-members from GroupHistoryIndex
    auto grp_members = cfg_.ablate_history ? std::vector<GroupMemberEntry>{}
                                           : grp_hist.get_members(in.frontier.group_id, 3u);
    uint32_t gslot = 9u;
    for (const auto& gm : grp_members) {
        if (gslot >= 11u) break;
        if (gm.act_id == in.frontier.head_act_id) continue;
        CandidateWindow cw{};
        cw.anchor_act_id = gm.act_id;
        cw.anchor_hint = gm.hint;
        cw.role = OccRole::OBSERVED_REPORT;
        cw.member_role = static_cast<uint8_t>(gm.member_role);
        cw.depicted_hint = gm.depicted_hint;
        cw.route = DiscoveryRoute::GROUP;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(gm.source_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.public_release_seq = gm.public_release_seq;
        bool ok_gm = resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                            cw.z_anchor, cw.is_summary, cw.public_release_seq, nullptr, true);
        if (!ok_gm) {
            std::memcpy(cw.z_anchor, gm.z_256, sizeof(cw.z_anchor));
            ok_gm = stage_cached_step_fallback(cw.anchor_act_id, cw.role, gm.source_time_ms,
                                               cw.public_release_seq, gm.z_256, cw.anchor_hint);
            if (ok_gm) cw.is_summary = 1u;
        }
        if (ok_gm && gslot < 11u) {
            set_slot(gslot++, cw, 0.65f);
        }
    }
    // AUD-V4-017: Pull real P1 transition pairs ONLY from temporal consecutive own steps
    // (source_time_ms strictly increasing, or sequential post-inquiry QUERY_RESULT step) —
    // never simultaneous ENTITY->SUPPORT members!
    if (own_steps.size() >= 2u && p1_n < V4_P1_MAX_CANDS &&
        (own_steps[0].source_time_ms > own_steps[1].source_time_ms ||
         own_steps[0].member_role == MemberRole::QUERY_RESULT)) {
        CandidateWindow pcw{};
        pcw.anchor_act_id = own_steps[1].act_id;
        pcw.anchor_hint = out.item.slots[1].present && out.item.slots[1].act_id == own_steps[1].act_id
                              ? out.item.slots[1].hint
                              : PhysHint{};
        pcw.next_act_id = own_steps[0].act_id;
        pcw.next_hint = out.item.slots[0].present && out.item.slots[0].act_id == own_steps[0].act_id
                            ? out.item.slots[0].hint
                            : PhysHint{};
        pcw.is_summary = (out.item.slots[0].is_summary || out.item.slots[1].is_summary) ? 1u : 0u;
        pcw.has_next = 1u;
        std::memcpy(pcw.z_anchor, own_steps[1].z_256, sizeof(pcw.z_anchor));
        std::memcpy(pcw.z_next, own_steps[0].z_256, sizeof(pcw.z_next));
        int64_t dt = static_cast<int64_t>(own_steps[0].source_time_ms) - static_cast<int64_t>(own_steps[1].source_time_ms);
        pcw.dt_ms = (dt > 0) ? static_cast<float>(dt) : in.horizon_ms;
        pcw.public_release_seq = std::max(own_steps[0].public_release_seq, own_steps[1].public_release_seq);
        push_p1(pcw, 0.55f);
    }

    // 6. Slot 11 (COLD_SUMMARY / warm summary fallback): staged read-only summary row with exact 256D endpoints
    auto slot_already_has = [&](ActId aid, WindowId wid) -> bool {
        if (aid.valid() && aid == in.frontier.head_act_id) return true;
        for (uint32_t s = 0; s < 11u; ++s) {
            if (!out.item.slots[s].present) continue;
            if (aid.valid() && out.item.slots[s].act_id == aid) return true;
            if (wid.valid() && out.item.slots[s].window_id == wid) return true;
        }
        return false;
    };

    bool placed_slot11 = false;
    if (cfg_.enable_cold_recall && in.has_cold_entries) {
        std::vector<ColdWindowSummary> cold_hits_local;
        const std::vector<ColdWindowSummary>* cold_hits_ptr = in.pre_queried_cold;
        if (!cold_hits_ptr) {
            slab_store.query_cold_catalog(in.z_head, in.now_ms, 4u, cold_hits_local, &geom_ref.key);
            cold_hits_ptr = &cold_hits_local;
        }
        for (const auto& cs : *cold_hits_ptr) {
            float z_s[V4_DIM], z_e[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                z_s[d] = v4_f16_to_f32(cs.z_start_fp16[d]);
                z_e[d] = v4_f16_to_f32(cs.z_end_fp16[d]);
            }
            const float dot_s = v4_vec_dot(in.z_head, z_s, V4_DIM);
            const float dot_e = v4_vec_dot(in.z_head, z_e, V4_DIM);
            const bool cued_by_start = (dot_s > dot_e + 1e-4f) && cs.start_act_id.valid();
            // Deliver the window's summary endpoint z_end to Slot 11 F1 (fall back to z_start only if z_end duplicates head)
            const bool use_start = (!cs.end_act_id.valid() || cs.end_act_id == in.frontier.head_act_id) &&
                                   cs.start_act_id.valid();
            const ActId chosen_aid = use_start ? cs.start_act_id : cs.end_act_id;
            if (slot_already_has(chosen_aid, cs.window_id)) continue;

            SummaryEndpointRecord rec{};
            rec.status = ResolveStatus::SUMMARY;
            rec.window_id = cs.window_id;
            rec.logical_act_id = chosen_aid.valid() ? chosen_aid : ActId(cs.window_id.id);
            rec.geom_key = cs.geom_key;
            rec.role = cs.role;
            rec.endpoint_time_ms = use_start ? cs.start_time_ms : cs.end_time_ms;
            rec.max_public_release_seq = cs.max_public_release_seq;
            rec.from_cold = 1u;
            rec.is_start_endpoint = use_start ? 1u : 0u;
            std::memcpy(rec.z_fp16, use_start ? cs.z_start_fp16 : cs.z_end_fp16, V4_DIM * sizeof(uint16_t));
            std::memcpy(rec.z_fp32, use_start ? z_s : z_e, V4_DIM * sizeof(float));

            PhysHint staged_hint{};
            if (!stage_summary_rec(rec, staged_hint)) continue;

            CandidateWindow cw{};
            cw.window_id = cs.window_id;
            cw.anchor_act_id = rec.logical_act_id;
            cw.anchor_hint = staged_hint;
            cw.role = cs.role;
            cw.route = DiscoveryRoute::COLD_SUMMARY;
            cw.is_summary = 1u;
            cw.time_known = 1u;
            cw.rel_time_ms = static_cast<int64_t>(rec.endpoint_time_ms) - static_cast<int64_t>(in.head_time_ms);
            cw.public_release_seq = cs.max_public_release_seq;
            std::memcpy(cw.z_anchor, rec.z_fp32, sizeof(cw.z_anchor));

            // If head cues start of a multi-step cold trajectory window, also stage start->end for P1!
            if (cued_by_start && !use_start && cs.start_act_id != cs.end_act_id &&
                cs.end_time_ms > cs.start_time_ms && p1_n < V4_P1_MAX_CANDS) {
                SummaryEndpointRecord start_rec = rec;
                start_rec.logical_act_id = cs.start_act_id;
                start_rec.endpoint_time_ms = cs.start_time_ms;
                start_rec.is_start_endpoint = 1u;
                std::memcpy(start_rec.z_fp16, cs.z_start_fp16, V4_DIM * sizeof(uint16_t));
                std::memcpy(start_rec.z_fp32, z_s, V4_DIM * sizeof(float));
                PhysHint start_hint{};
                if (stage_summary_rec(start_rec, start_hint)) {
                    CandidateWindow p1_cw = cw;
                    p1_cw.anchor_act_id = cs.start_act_id;
                    p1_cw.anchor_hint = start_hint;
                    std::memcpy(p1_cw.z_anchor, z_s, sizeof(p1_cw.z_anchor));
                    p1_cw.has_next = 1u;
                    p1_cw.next_act_id = cs.end_act_id;
                    p1_cw.next_hint = staged_hint;
                    std::memcpy(p1_cw.z_next, z_e, sizeof(p1_cw.z_next));
                    p1_cw.dt_ms = static_cast<float>(cs.end_time_ms - cs.start_time_ms);
                    push_p1(p1_cw, v4_clamp(0.45f + 0.25f * std::max(0.0f, dot_s) + 0.15f * in.mod.m[5], 0.0f, 1.0f));
                }
            }

            const float best_dot = std::max(dot_s, dot_e);
            const float sc = v4_clamp(0.45f + 0.25f * std::max(0.0f, best_dot) + 0.15f * in.mod.m[5], 0.0f, 1.0f);
            set_slot(11u, cw, sc);
            out.cold_recalls += 1u;
            placed_slot11 = true;
            break;
        }
    }

    if (!placed_slot11 && in.has_warm_entries) {
        std::vector<WarmWindowEntry> warm_hits_local;
        const std::vector<WarmWindowEntry>* warm_hits_ptr = in.pre_queried_warm;
        if (!warm_hits_ptr) {
            slab_store.query_warm_catalog(in.z_head, in.now_ms, 4u, warm_hits_local, &geom_ref.key);
            warm_hits_ptr = &warm_hits_local;
        }
        for (const auto& w : *warm_hits_ptr) {
            if (w.z_start_fp16.size() != V4_DIM || w.z_end_fp16.size() != V4_DIM) continue;
            float z_s[V4_DIM], z_e[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                z_s[d] = v4_f16_to_f32(w.z_start_fp16[d]);
                z_e[d] = v4_f16_to_f32(w.z_end_fp16[d]);
            }
            const float dot_s = v4_vec_dot(in.z_head, z_s, V4_DIM);
            const float dot_e = v4_vec_dot(in.z_head, z_e, V4_DIM);
            const bool cued_by_start = (dot_s > dot_e + 1e-4f) && w.start_act_id.valid();
            const bool use_start = (!w.end_act_id.valid() || w.end_act_id == in.frontier.head_act_id) &&
                                   w.start_act_id.valid();
            const ActId chosen_aid = use_start ? w.start_act_id : w.end_act_id;
            if (slot_already_has(chosen_aid, w.window_id)) continue;

            SummaryEndpointRecord rec{};
            rec.status = ResolveStatus::SUMMARY;
            rec.window_id = w.window_id;
            rec.logical_act_id = chosen_aid.valid() ? chosen_aid : ActId(w.window_id.id);
            rec.geom_key = w.geom_key;
            rec.role = w.role;
            rec.endpoint_time_ms = use_start ? w.start_time_ms : w.end_time_ms;
            rec.max_public_release_seq = w.max_public_release_seq;
            rec.from_cold = 0u;
            rec.is_start_endpoint = use_start ? 1u : 0u;
            std::memcpy(rec.z_fp16, (use_start ? w.z_start_fp16 : w.z_end_fp16).data(), V4_DIM * sizeof(uint16_t));
            std::memcpy(rec.z_fp32, use_start ? z_s : z_e, V4_DIM * sizeof(float));

            PhysHint staged_hint{};
            if (!stage_summary_rec(rec, staged_hint)) continue;

            CandidateWindow cw{};
            cw.window_id = w.window_id;
            cw.anchor_act_id = rec.logical_act_id;
            cw.anchor_hint = staged_hint;
            cw.role = w.role;
            cw.route = DiscoveryRoute::COLD_SUMMARY;
            cw.is_summary = 1u;
            cw.time_known = 1u;
            cw.rel_time_ms = static_cast<int64_t>(rec.endpoint_time_ms) - static_cast<int64_t>(in.head_time_ms);
            cw.public_release_seq = w.max_public_release_seq;
            std::memcpy(cw.z_anchor, rec.z_fp32, sizeof(cw.z_anchor));

            if (cued_by_start && !use_start && w.start_act_id != w.end_act_id &&
                w.end_time_ms > w.start_time_ms && p1_n < V4_P1_MAX_CANDS) {
                SummaryEndpointRecord start_rec = rec;
                start_rec.logical_act_id = w.start_act_id;
                start_rec.endpoint_time_ms = w.start_time_ms;
                start_rec.is_start_endpoint = 1u;
                std::memcpy(start_rec.z_fp16, w.z_start_fp16.data(), V4_DIM * sizeof(uint16_t));
                std::memcpy(start_rec.z_fp32, z_s, V4_DIM * sizeof(float));
                PhysHint start_hint{};
                if (stage_summary_rec(start_rec, start_hint)) {
                    CandidateWindow p1_cw = cw;
                    p1_cw.anchor_act_id = w.start_act_id;
                    p1_cw.anchor_hint = start_hint;
                    std::memcpy(p1_cw.z_anchor, z_s, sizeof(p1_cw.z_anchor));
                    p1_cw.has_next = 1u;
                    p1_cw.next_act_id = w.end_act_id;
                    p1_cw.next_hint = staged_hint;
                    std::memcpy(p1_cw.z_next, z_e, sizeof(p1_cw.z_next));
                    p1_cw.dt_ms = static_cast<float>(w.end_time_ms - w.start_time_ms);
                    push_p1(p1_cw, v4_clamp(0.45f + 0.25f * std::max(0.0f, dot_s) + 0.15f * in.mod.m[5], 0.0f, 1.0f));
                }
            }

            const float best_dot = std::max(dot_s, dot_e);
            const float sc = v4_clamp(0.45f + 0.25f * std::max(0.0f, best_dot) + 0.15f * in.mod.m[5], 0.0f, 1.0f);
            set_slot(11u, cw, sc);
            out.warm_recalls += 1u;
            break;
        }
    }

    // 6b. Gen-2 pre-shortlist RELATION_REF & REVISION_TARGET lanes (guaranteed slot access even outside ANN shortlist!)
    auto pick_gen2_slot = [&]() -> uint32_t {
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (!out.item.slots[s].present) return s;
        }
        if (cfg_.c03_protect_assoc_slots) {
            // Explicit experimental intervention: protect active A1(5), A3(6), primary ANN(7),
            // and COLD_SUMMARY(11) from being overwritten by REVISION_TARGET/RELATION_REF floods.
            static constexpr uint32_t kProtectedEvictOrder[] = {10u, 9u, 8u, 4u};
            for (uint32_t s : kProtectedEvictOrder) {
                const auto rt = out.item.slots[s].discovery_route;
                if (rt != DiscoveryRoute::REVISION_TARGET &&
                    rt != DiscoveryRoute::RELATION_REF &&
                    rt != DiscoveryRoute::A1_PRIMED &&
                    rt != DiscoveryRoute::A3_BRIDGE &&
                    rt != DiscoveryRoute::COLD_SUMMARY) {
                    return s;
                }
            }
            return V4_NO_SLOT;
        }
        // Prefer replacing non-OWN, non-GEN2 slots from back to front (11, 10, 8, 7, 6, 5, 4)
        static constexpr uint32_t kEvictOrder[] = {11u, 10u, 9u, 8u, 7u, 6u, 5u, 4u};
        for (uint32_t s : kEvictOrder) {
            const auto rt = out.item.slots[s].discovery_route;
            if (rt != DiscoveryRoute::REVISION_TARGET && rt != DiscoveryRoute::RELATION_REF) {
                return s;
            }
        }
        return V4_NO_SLOT;
    };

    if (!cfg_.ablate_relations && in.rel_view) {
        std::vector<CandidateWindow> rel_cands;
        discover_relation_refs(in.frontier.head_act_id, in.rel_view.get(), in.interp_view.get(),
                               cfg_.rel_merge_cap, cfg_.ablate_relations, cfg_.ablate_epistemic,
                               rel_cands, out.watermarks.rel_seq, out.watermarks.interp_seq,
                               active_rel_count, has_ref_split, has_ref_unify);
        for (auto& cw : rel_cands) {
            OccurrenceMeta ameta{};
            if (!resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                        cw.z_anchor, cw.is_summary, cw.public_release_seq, &ameta, false)) {
                continue;
            }
            cw.role = ameta.role;
            if (!cw.scope_id.valid()) cw.scope_id = ameta.scope_id;
            if (ameta.rep_time.time_domain_id != 0u) cw.time_domain_id = ameta.rep_time.time_domain_id;
            if (ameta.receipt_lifetime_ms > 0u) {
                cw.rel_time_ms = static_cast<int64_t>(ameta.source_time_ms ? ameta.source_time_ms : ameta.receipt_lifetime_ms)
                               - static_cast<int64_t>(in.head_time_ms);
            }
            bool updated_existing = false;
            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                if (out.item.slots[s].present && out.item.slots[s].act_id == cw.anchor_act_id) {
                    out.item.slots[s].relation_role_match = 1u;
                    out.item.slots[s].rel_flags |= cw.rel_flags;
                    if (cw.is_revision_target) {
                        out.item.slots[s].is_revision_target = 1u;
                        out.item.slots[s].support_mass = std::max(out.item.slots[s].support_mass, cw.support_mass);
                        out.item.slots[s].contradict_mass = std::max(out.item.slots[s].contradict_mass, cw.contradict_mass);
                        out.item.slots[s].ambiguity_mass = std::max(out.item.slots[s].ambiguity_mass, cw.ambiguity_mass);
                        out.item.slots[s].effective_applicability = std::min(out.item.slots[s].effective_applicability, cw.effective_applicability);
                    }
                    updated_existing = true;
                    break;
                }
            }
            if (!updated_existing) {
                const uint32_t dst_slot = pick_gen2_slot();
                if (dst_slot != V4_NO_SLOT) {
                    set_slot(dst_slot, cw, v4_clamp(0.55f + cfg_.rel_score_boost, 0.0f, 1.0f));
                }
            }
            out.relation_route_hits += 1u;
        }
    }

    if (!cfg_.ablate_epistemic && in.interp_view) {
        std::vector<CandidateWindow> rev_cands;
        discover_revision_targets(in.frontier.head_act_id, in.rel_view.get(), in.interp_view.get(),
                                  cfg_.rev_merge_cap, cfg_.ablate_epistemic,
                                  rev_cands, out.watermarks.interp_seq,
                                  has_ref_split, has_ref_unify);
        for (auto& cw : rev_cands) {
            OccurrenceMeta ameta{};
            if (!resolve_hot_or_summary(cw.anchor_act_id, cw.window_id, cw.anchor_hint,
                                        cw.z_anchor, cw.is_summary, cw.public_release_seq, &ameta, false)) {
                continue;
            }
            cw.role = ameta.role;
            if (!cw.scope_id.valid()) cw.scope_id = ameta.scope_id;
            if (ameta.rep_time.time_domain_id != 0u) cw.time_domain_id = ameta.rep_time.time_domain_id;
            if (ameta.receipt_lifetime_ms > 0u) {
                cw.rel_time_ms = static_cast<int64_t>(ameta.source_time_ms ? ameta.source_time_ms : ameta.receipt_lifetime_ms)
                               - static_cast<int64_t>(in.head_time_ms);
            }
            bool updated_existing = false;
            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                if (out.item.slots[s].present && out.item.slots[s].act_id == cw.anchor_act_id) {
                    out.item.slots[s].is_revision_target = 1u;
                    out.item.slots[s].support_mass = std::max(out.item.slots[s].support_mass, cw.support_mass);
                    out.item.slots[s].contradict_mass = std::max(out.item.slots[s].contradict_mass, cw.contradict_mass);
                    out.item.slots[s].ambiguity_mass = std::max(out.item.slots[s].ambiguity_mass, cw.ambiguity_mass);
                    out.item.slots[s].effective_applicability = std::min(out.item.slots[s].effective_applicability, cw.effective_applicability);
                    out.item.slots[s].relation_role_match = static_cast<uint8_t>(out.item.slots[s].relation_role_match | cw.relation_role_match);
                    if (out.item.slots[s].discovery_route == DiscoveryRoute::ANN ||
                        out.item.slots[s].discovery_route == DiscoveryRoute::CO_CONTEXT) {
                        out.item.slots[s].discovery_route = DiscoveryRoute::REVISION_TARGET;
                    }
                    updated_existing = true;
                    break;
                }
            }
            if (!updated_existing) {
                const uint32_t dst_slot = pick_gen2_slot();
                if (dst_slot != V4_NO_SLOT) {
                    set_slot(dst_slot, cw, v4_clamp(0.60f + cfg_.rev_score_boost, 0.0f, 1.0f));
                }
            }
            out.revision_route_hits += 1u;
        }
    }

    // 7. A2 habituation + D1 disposition offset (smooth context_sig_hash!)
    uint64_t a2_wm = 0;
    const float raw_a2 = assoc_store.query_a2(in.a2_key, in.z_head, in.now_ms, &a2_wm);
    out.item.a2_rep_hab = raw_a2 * (1.0f + cfg_.t1_hab_boost * raw_a2);
    if (a2_wm > out.watermarks.a2_seq) out.watermarks.a2_seq = a2_wm;
    if (disp_store.enabled() && in.ctx_sig_hash != 0ULL) {
        out.item.d1_disp_offset = disp_store.query_offset(in.ctx_sig_hash, in.d1_action_code);
        if (disp_store.max_public_release_seq() > out.watermarks.d1_seq) {
            out.watermarks.d1_seq = disp_store.max_public_release_seq();
        }
    }

    // 8. Populate Gen-2 tail metadata and compute materialized base F2=704
    const uint32_t h_td = in.horizon_time_domain_id ? in.horizon_time_domain_id : f_td;
    populate_tail_metadata(out.item, cfg_, f_td, h_td, f_scope_kind,
                           active_rel_count, has_ref_split, has_ref_unify, has_nested_depiction);
    v4_compute_f1_base(slot_vecs, out.item.slots, geom_ref.proj32_mat,
                       geom_ref.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                       in.mod, in.horizon_ms, in.horizon_known != 0, out.f1_base,
                       out.item.rel_summary, out.item.route_density,
                       out.item.horizon_domain_compat, out.item.frontier_scope_kind,
                       out.item.horizon_log_dt, out.item.horizon_fine_dt);
    out.has_f1_base = true;
    if (in.model_pkg && in.model_pkg->h_basis.h_dim() > 0) {
        uint64_t hmask = 0;
        if (in.model_pkg->h_basis.project(out.f1_base, out.item.h_vec, hmask)) {
            out.item.h_mask = hmask;
            out.item.h_dim = in.model_pkg->h_basis.h_dim();
            out.item.h_version = in.model_pkg->h_basis.version();
        }
    }

    // 9. Populate immutable ContextRecipe for training / prospective commitments
    out.recipe.anchor_act_id = in.frontier.head_act_id;
    out.recipe.profile_id = in.frontier.active_profile_id;
    out.recipe.geom_key = geom_ref.key;
    out.recipe.group_id = in.frontier.group_id;
    out.recipe.lifetime_ms = in.now_ms;
    out.recipe.max_public_release_seq = out.watermarks.max_all();
    out.recipe.mod_rev = in.mod.rev;
    out.recipe.h_version = out.item.h_version;
    out.recipe.model_version = in.model_pkg ? in.model_pkg->model_version : 0u;
    out.recipe.index_wm = out.watermarks.index_seq;
    out.recipe.assoc_wm = std::max(out.watermarks.a1_seq, std::max(out.watermarks.a2_seq, out.watermarks.a3_seq));
    out.recipe.organ_wm = out.watermarks.organ_seq;
    out.recipe.rel_wm = out.watermarks.rel_seq;
    out.recipe.scope_wm = out.watermarks.scope_seq;
    out.recipe.interp_wm = out.watermarks.interp_seq;
    out.recipe.regime_key = in.regime_key;
    out.recipe.horizon_ms = in.horizon_ms;
    out.recipe.horizon_known = in.horizon_known;
    uint8_t sc = 0;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        out.recipe.slots[s] = out.item.slots[s];
        if (out.item.slots[s].present) ++sc;
    }
    out.recipe.slot_count = sc;
    return out;
}

}  // namespace v4
