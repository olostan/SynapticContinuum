// SynapticContinuum V4 (Gen-2) — Workstream C End-to-End Causal & Ablation Tests.
// Zero mocks: exercises ScopeStore, RelationStore, EpistemicRevisionStore,
// ContextBuilder (build + build_multi_route), v4_compute_f1_base (F2=704),
// LearnerRidge (P2b), and v4_eval_p2b directly.

#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../learning/learner_ridge.hpp"
#include "../runtime/context_builder.hpp"
#include "../runtime/relation_store.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace v4;

namespace {

void make_unit_basis(uint32_t dim_idx, float out[V4_DIM]) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[dim_idx % V4_DIM] = 1.0f;
}

void make_mixed_vec(float w0, uint32_t d0, float w1, uint32_t d1, float out[V4_DIM]) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[d0 % V4_DIM] += w0;
    out[d1 % V4_DIM] += w1;
    v4_normalize_safe(out, out, V4_DIM);
}

int g_failures = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
        ++g_failures;
    }
}

struct BuiltContrast {
    ContextBuildOutput out;
    float f1[V4_F1_BASE_DIM]{};
};

BuiltContrast build_pair(const ContextBuilderConfig& cfg,
                         const GeometryProfile& geom,
                         const float z_head[V4_DIM],
                         const float z_slot[V4_DIM],
                         const ScopeStore& scopes,
                         const RelationStore& rels,
                         const EpistemicRevisionStore& revs,
                         ScopeId f_scope,
                         ScopeId c_scope,
                         ScopeKind f_skind,
                         ScopeKind c_skind,
                         uint32_t f_td,
                         uint32_t c_td,
                         int64_t rel_time_ms,
                         ActId head_act,
                         ActId slot_act,
                         bool include_rel_flag) {
    BuiltContrast bc{};
    ContextBuilder cb(cfg);
    ContextBuildInput in{};
    in.frontier.traj_id = TrajId{1, 10};
    in.frontier.head_act_id = head_act;
    in.frontier.scope_id = f_scope;
    in.frontier.scope_kind = static_cast<uint8_t>(f_skind);
    in.frontier.time_domain_id = f_td;
    in.frontier_scope_id = f_scope;
    in.frontier_time_domain_id = f_td;
    in.horizon_time_domain_id = f_td;
    in.horizon_ms = 1000.0f;
    in.horizon_known = 1u;
    in.now_ms = 50000ULL;
    in.head_release_seq = 10u;
    in.scope_view = scopes.snapshot();
    in.rel_view = rels.snapshot();
    in.interp_view = revs.snapshot();
    std::memcpy(in.z_head, z_head, sizeof(in.z_head));

    CandidateWindow cw{};
    cw.anchor_act_id = slot_act;
    cw.window_id = WindowId{1, slot_act.id.local_seq};
    cw.role = OccRole::OBSERVED_REPORT;
    cw.route = DiscoveryRoute::OWN;
    cw.time_known = 1u;
    cw.rel_time_ms = rel_time_ms;
    cw.public_release_seq = 5u;
    cw.scope_id = c_scope;
    cw.scope_kind = static_cast<uint8_t>(c_skind);
    cw.time_domain_id = c_td;
    cw.relation_role_match = include_rel_flag ? 1u : 0u;
    std::memcpy(cw.z_anchor, z_slot, sizeof(cw.z_anchor));
    in.pool.push_back(cw);

    bc.out = cb.build(in, nullptr, nullptr, nullptr, nullptr);

    float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        if (bc.out.item.slots[s].present) {
            std::memcpy(slot_vecs[s], z_slot, sizeof(slot_vecs[s]));
        }
    }
    ModulationSnapshot mod{};
    v4_compute_f1_base(slot_vecs, bc.out.item.slots, geom.proj32_mat,
                       geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                       mod, in.horizon_ms, in.horizon_known != 0, bc.f1,
                       bc.out.item.rel_summary, bc.out.item.route_density,
                       bc.out.item.horizon_domain_compat, bc.out.item.frontier_scope_kind,
                       bc.out.item.horizon_log_dt, bc.out.item.horizon_fine_dt);
    return bc;
}

float vec_l2_diff(const float a[V4_DIM], const float b[V4_DIM]) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return static_cast<float>(std::sqrt(s));
}

float eval_contrast_delta(const char* label,
                          bool ablated,
                          const GeometryProfile& geom,
                          const float z_head[V4_DIM],
                          const float z_slot[V4_DIM],
                          const float z_dir_pos[V4_DIM],
                          const float z_dir_neg[V4_DIM],
                          const ContextBuilderConfig& cfg_on,
                          const ContextBuilderConfig& cfg_off,
                          const ScopeStore& scopes_a, const RelationStore& rels_a, const EpistemicRevisionStore& revs_a,
                          ScopeId f_scope_a, ScopeId c_scope_a, ScopeKind f_sk_a, ScopeKind c_sk_a,
                          uint32_t f_td_a, uint32_t c_td_a, int64_t dt_a, bool rel_a,
                          const ScopeStore& scopes_b, const RelationStore& rels_b, const EpistemicRevisionStore& revs_b,
                          ScopeId f_scope_b, ScopeId c_scope_b, ScopeKind f_sk_b, ScopeKind c_sk_b,
                          uint32_t f_td_b, uint32_t c_td_b, int64_t dt_b, bool rel_b,
                          ActId head_act, ActId slot_act,
                          float max_ablated_delta = 0.01f) {
    (void)ablated;
    auto ca = build_pair(cfg_on, geom, z_head, z_slot, scopes_a, rels_a, revs_a,
                         f_scope_a, c_scope_a, f_sk_a, c_sk_a, f_td_a, c_td_a, dt_a, head_act, slot_act, rel_a);
    auto cb = build_pair(cfg_on, geom, z_head, z_slot, scopes_b, rels_b, revs_b,
                         f_scope_b, c_scope_b, f_sk_b, c_sk_b, f_td_b, c_td_b, dt_b, head_act, slot_act, rel_b);

    // Train P2b on paired synthetic samples (12 train groups, distinct group keys for val split)
    std::vector<StoredSample> samples;
    for (uint32_t i = 0; i < 16u; ++i) {
        const bool is_b = (i % 2u == 1u);
        StoredSample ss{};
        ss.recipe.anchor_act_id = ActId{1, 500u + i};
        ss.recipe.independent_group_key = 100u + i;
        ss.recipe.effective_credit = 1.0f;
        ss.recipe.max_public_release_seq = 10u + i;
        ss.target_release_seq = 20u + i;
        ss.sample_time_ms = 1000ULL + i * 100ULL;
        ss.anchor_role = OccRole::OBSERVED_REPORT;
        ss.has_f1 = 1u;
        // Slight head jitter so train/val is nontrivial, exact direction driven by contrast label
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            ss.anchor_z[d] = z_head[d] + ((d == (i % 16u)) ? 0.02f : 0.0f);
        }
        v4_normalize_safe(ss.anchor_z, ss.anchor_z, V4_DIM);
        const float* ydir = is_b ? z_dir_neg : z_dir_pos;
        for (uint32_t d = 0; d < V4_DIM; ++d) ss.target_y[d] = ss.anchor_z[d] + 0.35f * ydir[d];
        v4_normalize_safe(ss.target_y, ss.target_y, V4_DIM);
        std::memcpy(ss.base_f1, is_b ? cb.f1 : ca.f1, sizeof(ss.base_f1));
        samples.push_back(ss);
    }

    LearnerRidge learner;
    RidgeFitConfig rcfg{};
    rcfg.fit_p2b = true;
    rcfg.model_version = 1u;
    rcfg.seed = 0xC020001u;
    ModelWeightsPacket w{};
    auto fm = learner.fit(samples, rcfg, w);

    float out_a[V4_DIM]{}, out_b[V4_DIM]{};
    v4_eval_p2b(z_head, ca.f1, nullptr, 0ULL, 0u, w, false, out_a);
    v4_eval_p2b(z_head, cb.f1, nullptr, 0ULL, 0u, w, false, out_b);
    const float delta_full = vec_l2_diff(out_a, out_b);

    // Direction check: (out_a - out_b) aligns with (z_dir_pos - z_dir_neg)
    float diff_pred[V4_DIM]{}, diff_ref[V4_DIM]{};
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        diff_pred[d] = out_a[d] - out_b[d];
        diff_ref[d] = z_dir_pos[d] - z_dir_neg[d];
    }
    const float dir_dot = v4_vec_dot(diff_pred, diff_ref, V4_DIM);

    // Ablated eval with the SAME trained model weights
    auto ca_off = build_pair(cfg_off, geom, z_head, z_slot, scopes_a, rels_a, revs_a,
                             f_scope_a, c_scope_a, f_sk_a, c_sk_a, f_td_a, c_td_a, dt_a, head_act, slot_act, rel_a);
    auto cb_off = build_pair(cfg_off, geom, z_head, z_slot, scopes_b, rels_b, revs_b,
                             f_scope_b, c_scope_b, f_sk_b, c_sk_b, f_td_b, c_td_b, dt_b, head_act, slot_act, rel_b);
    float out_a_off[V4_DIM]{}, out_b_off[V4_DIM]{};
    v4_eval_p2b(z_head, ca_off.f1, nullptr, 0ULL, 0u, w, false, out_a_off);
    v4_eval_p2b(z_head, cb_off.f1, nullptr, 0ULL, 0u, w, false, out_b_off);
    const float delta_ablated = vec_l2_diff(out_a_off, out_b_off);

    std::printf("  [CONTRAST %s] fit_accepted=%d used_dual=%d val_cos=%.4f delta_full=%.5f delta_ablated=%.5f dir_dot=%.5f\n",
                label, fm.accepted ? 1 : 0, fm.used_dual ? 1 : 0, fm.val_cos_err,
                delta_full, delta_ablated, dir_dot);

    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: full contrast > 0.05 & aligned (dir_dot > 0)", label);
    check(fm.accepted && delta_full > 0.05f && dir_dot > 0.0f, msg);
    std::snprintf(msg, sizeof(msg), "%s: ablation collapses contrast (delta_ablated < %.3f)", label, max_ablated_delta);
    check(delta_ablated < max_ablated_delta, msg);
    return delta_full;
}

}  // namespace

int main() {
    std::printf("=== SynapticContinuum V4 Gen-2 Workstream C Causal Test ===\n");

    GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);

    // -----------------------------------------------------------------------
    // 1. Targeted REVISION_TARGET outside ANN shortlist (cosine == 0!)
    // -----------------------------------------------------------------------
    {
        SlabStoreConfig scfg{};
        scfg.n_slabs = 4u;
        scfg.rows_per_slab = 64u;
        SlabStore slabs(scfg);
        uint32_t sid = slabs.allocate_writing_slab(0ULL);
        slabs.publish_slab(sid, 0ULL);

        float z_head[V4_DIM]{}, z_orth[V4_DIM]{};
        make_unit_basis(0u, z_head);
        make_unit_basis(128u, z_orth);  // exact cosine == 0.0 against z_head!

        OccurrenceMeta m_target{};
        m_target.act_id = ActId{1, 1001};
        m_target.geom_key = geom.key;
        m_target.role = OccRole::OBSERVED_REPORT;
        m_target.receipt_lifetime_ms = 1000ULL;
        m_target.public_release_seq = 5ULL;
        m_target.rep_time.time_domain_id = 1u;
        PhysHint h_target{};
        slabs.append_occurrence(sid, m_target, z_orth, h_target, nullptr);

        EpistemicRevisionStore revs;
        EpistemicRevision er{};
        er.rev_id = RevId{1, 9001};
        er.target_ref = TaggedRef{m_target.act_id.id, RefKind::ACT, {}};
        er.kind = RevisionKind::CONTRADICT;
        er.independent_group_key = 77ULL;
        er.public_release_seq = 42ULL;
        er.confidence = 0.9f;
        er.weight = 1.0f;
        revs.append_revision(er);

        ContextBuilderConfig cfg{};
        cfg.law = ContextLaw::C2_DIVERSE;
        cfg.shortlist_cap = 4u;
        ContextBuilder cb(cfg);

        ContextBuildInput in{};
        in.frontier.traj_id = TrajId{1, 1};
        in.frontier.head_act_id = ActId{1, 2000};
        in.horizon_ms = 1000.0f;
        in.horizon_known = 1u;
        in.now_ms = 5000ULL;
        in.head_release_seq = 10ULL;
        in.interp_view = revs.snapshot();
        std::memcpy(in.z_head, z_head, sizeof(in.z_head));

        // Fill pool with 6 high-cosine distractors so shortlist truncates ruthlessly
        for (uint32_t i = 0; i < 6u; ++i) {
            CandidateWindow d{};
            d.anchor_act_id = ActId{1, 3000u + i};
            d.window_id = WindowId{1, 3000u + i};
            d.route = DiscoveryRoute::ANN;
            d.role = OccRole::OBSERVED_REPORT;
            make_mixed_vec(0.95f, 0u, 0.05f * (i + 1u), 1u + i, d.z_anchor);
            in.pool.push_back(d);
        }

        auto out = cb.build(in, &slabs, nullptr, nullptr, nullptr);
        bool found_rev = false;
        float found_con = 0.0f, found_app = 1.0f;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            const auto& sl = out.item.slots[s];
            if (sl.present && sl.act_id == m_target.act_id) {
                found_rev = (sl.discovery_route == DiscoveryRoute::REVISION_TARGET) &&
                            (sl.is_revision_target == 1u);
                found_con = sl.contradict_mass;
                found_app = sl.effective_applicability;
            }
        }
        std::printf("  [REV_TARGET] hits=%u found=%d contradict=%.3f app=%.3f interp_wm=%llu\n",
                    out.revision_route_hits, found_rev ? 1 : 0, found_con, found_app,
                    static_cast<unsigned long long>(out.recipe.interp_wm));
        check(out.revision_route_hits >= 1u && found_rev && found_con > 0.0f && found_app < 0.9f &&
                  out.recipe.interp_wm >= 42ULL,
              "REVISION_TARGET pulls orthogonal contradicted claim outside ANN shortlist");

        // Verify ablate_epistemic suppresses REVISION_TARGET
        cfg.ablate_epistemic = true;
        cb.set_config(cfg);
        auto out_ab = cb.build(in, &slabs, nullptr, nullptr, nullptr);
        check(out_ab.revision_route_hits == 0u,
              "ablate_epistemic suppresses REVISION_TARGET discovery");
    }

    // -----------------------------------------------------------------------
    // 2. Relation-to-relation discovery (R2 -> R1) via RELATION_REF
    // -----------------------------------------------------------------------
    {
        SlabStoreConfig scfg{};
        scfg.n_slabs = 4u;
        scfg.rows_per_slab = 64u;
        SlabStore slabs(scfg);
        uint32_t sid = slabs.allocate_writing_slab(0ULL);
        slabs.publish_slab(sid, 0ULL);

        float z_head[V4_DIM]{}, z_r1[V4_DIM]{};
        make_unit_basis(2u, z_head);
        make_unit_basis(200u, z_r1);

        OccurrenceMeta m_r1{};
        m_r1.act_id = ActId{1, 4001};
        m_r1.geom_key = geom.key;
        m_r1.role = OccRole::OBSERVED_REPORT;
        m_r1.public_release_seq = 7ULL;
        m_r1.rep_time.time_domain_id = 1u;
        PhysHint h_r1{};
        slabs.append_occurrence(sid, m_r1, z_r1, h_r1, nullptr);

        ActId head_act{1, 4002};
        RelationStore rels;
        RelationRecord r1{};
        r1.rel_id = RelId{1, 5001};
        r1.anchor_act_id = m_r1.act_id;
        r1.public_release_seq = 15ULL;
        r1.assessment_role = RelAssessmentRole::NEUTRAL_ASSERT;
        rels.add_relation(r1);

        RelationRecord r2{};
        r2.rel_id = RelId{1, 5002};
        r2.anchor_act_id = head_act;
        r2.public_release_seq = 33ULL;
        r2.assessment_role = RelAssessmentRole::DISPUTE_APPLICABILITY;
        r2.participant_count = 1u;
        r2.participants[0].target = TaggedRef{r1.rel_id.id, RefKind::RELATION, {}};
        rels.add_relation(r2);

        ContextBuilderConfig cfg{};
        cfg.law = ContextLaw::C2_DIVERSE;
        ContextBuilder cb(cfg);
        ContextBuildInput in{};
        in.frontier.traj_id = TrajId{1, 2};
        in.frontier.head_act_id = head_act;
        in.horizon_ms = 1000.0f;
        in.horizon_known = 1u;
        in.rel_view = rels.snapshot();
        std::memcpy(in.z_head, z_head, sizeof(in.z_head));

        auto out = cb.build(in, &slabs, nullptr, nullptr, nullptr);
        bool found_r1 = false;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            const auto& sl = out.item.slots[s];
            if (sl.present && sl.act_id == m_r1.act_id && sl.relation_role_match == 1u) {
                found_r1 = true;
            }
        }
        std::printf("  [REL_COMPOSE] hits=%u found_r1=%d rel_wm=%llu rel_summary[0]=%.3f\n",
                    out.relation_route_hits, found_r1 ? 1 : 0,
                    static_cast<unsigned long long>(out.recipe.rel_wm),
                    out.item.rel_summary[0]);
        check(found_r1 && out.recipe.rel_wm >= 33ULL && out.item.rel_summary[0] > 0.0f,
              "RELATION_REF resolves meta-relation R2 -> claim R1 with relation_role_match=1");

        cfg.ablate_relations = true;
        cb.set_config(cfg);
        auto out_ab = cb.build(in, &slabs, nullptr, nullptr, nullptr);
        check(out_ab.relation_route_hits == 0u && out_ab.item.rel_summary[0] == 0.0f,
              "ablate_relations suppresses RELATION_REF and zeroes rel_summary[0]");
    }

    // -----------------------------------------------------------------------
    // 3. Held-head causal contrasts + P2b LearnerRidge + exact ablation collapse
    // -----------------------------------------------------------------------
    {
        float z_head[V4_DIM]{}, z_slot[V4_DIM]{}, z_pos[V4_DIM]{}, z_neg[V4_DIM]{};
        make_unit_basis(4u, z_head);
        make_unit_basis(5u, z_slot);
        make_unit_basis(6u, z_pos);
        make_unit_basis(7u, z_neg);

        ActId head_act{1, 6001}, slot_act{1, 6002};
        ScopeStore s_direct, s_depict;
        ScopeRecord sd{}; sd.scope_id = ScopeId{1, 1}; sd.kind = ScopeKind::DIRECT_OBSERVED; sd.time_domain_id = 1u;
        ScopeRecord sm{}; sm.scope_id = ScopeId{1, 2}; sm.kind = ScopeKind::DEPICTED_MEDIA;  sm.time_domain_id = 1u;
        s_direct.register_scope(sd);
        s_depict.register_scope(sm);
        RelationStore r_empty;
        EpistemicRevisionStore rev_clean, rev_con;
        EpistemicRevision er{};
        er.rev_id = RevId{1, 7001};
        er.target_ref = TaggedRef{slot_act.id, RefKind::ACT, {}};
        er.kind = RevisionKind::CONTRADICT;
        er.independent_group_key = 55ULL;
        er.public_release_seq = 20ULL;
        er.confidence = 1.0f;
        er.weight = 1.0f;
        rev_con.append_revision(er);

        ContextBuilderConfig cfg_full{};
        cfg_full.law = ContextLaw::C2_DIVERSE;

        // (a) Epistemic: clean vs contradicted
        {
            auto cfg_ab = cfg_full;
            cfg_ab.ablate_epistemic = true;
            eval_contrast_delta("epistemic", false, geom, z_head, z_slot, z_pos, z_neg, cfg_full, cfg_ab,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, -5000, false,
                                s_direct, r_empty, rev_con,   sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, -5000, false,
                                head_act, slot_act);
        }

        // (b) Scope: DIRECT_OBSERVED vs DEPICTED_MEDIA
        {
            auto cfg_ab = cfg_full;
            cfg_ab.ablate_scope = true;
            eval_contrast_delta("scope", false, geom, z_head, z_slot, z_pos, z_neg, cfg_full, cfg_ab,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, -5000, false,
                                s_depict, r_empty, rev_clean, sm.scope_id, sm.scope_id, sm.kind, sm.kind, 1u, 1u, -5000, false,
                                head_act, slot_act);
        }

        // (c) Multiscale time: 5s vs 5y (same receipt order! Gen-1 clamp still separates 5s from 10s, so expect >10x drop)
        {
            auto cfg_ab = cfg_full;
            cfg_ab.ablate_multiscale_time = true;
            const int64_t dt_5s = -5000LL;
            const int64_t dt_5y = -5LL * 365LL * 86400LL * 1000LL;
            eval_contrast_delta("multiscale_time_5s_vs_5y", false, geom, z_head, z_slot, z_pos, z_neg, cfg_full, cfg_ab,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, dt_5s, false,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, dt_5y, false,
                                head_act, slot_act, 0.05f);
        }

        // (c2) Multiscale time: 60s vs 5y (both beyond Gen-1 [-10s, +10s] clamp => exact collapse to 0.0!)
        {
            auto cfg_ab = cfg_full;
            cfg_ab.ablate_multiscale_time = true;
            const int64_t dt_60s = -60000LL;
            const int64_t dt_5y  = -5LL * 365LL * 86400LL * 1000LL;
            eval_contrast_delta("multiscale_time_60s_vs_5y", false, geom, z_head, z_slot, z_pos, z_neg, cfg_full, cfg_ab,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, dt_60s, false,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, dt_5y, false,
                                head_act, slot_act, 0.01f);
        }

        // (d) Time domain compatibility: compatible (1 vs 1) vs incompatible (1 vs 4)
        {
            auto ba = build_pair(cfg_full, geom, z_head, z_slot, s_direct, r_empty, rev_clean,
                                 sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, -5000, head_act, slot_act, false);
            auto bb = build_pair(cfg_full, geom, z_head, z_slot, s_direct, r_empty, rev_clean,
                                 sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 4u, -5000, head_act, slot_act, false);
            check(ba.out.item.slots[0].domain_compatible == 1u && ba.out.item.slots[0].time_known == 1u &&
                      bb.out.item.slots[0].domain_compatible == 0u && bb.out.item.slots[0].time_known == 0u &&
                      bb.out.item.slots[0].signed_log_dt == 0.0f && bb.out.item.slots[0].fine_lag_dt == 0.0f,
                  "incompatible time_domain_id sets domain_compatible=0, time_known=0, dt=0");
        }

        // (e) Relations: relation_role_match=1 vs 0
        {
            auto cfg_ab = cfg_full;
            cfg_ab.ablate_relations = true;
            eval_contrast_delta("relations", false, geom, z_head, z_slot, z_pos, z_neg, cfg_full, cfg_ab,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, -5000, true,
                                s_direct, r_empty, rev_clean, sd.scope_id, sd.scope_id, sd.kind, sd.kind, 1u, 1u, -5000, false,
                                head_act, slot_act);
        }
    }

    // -----------------------------------------------------------------------
    // 4. Scope-safe P1 candidate compatibility flags
    // -----------------------------------------------------------------------
    {
        ScopeStore scopes;
        ScopeRecord s_room{}; s_room.scope_id = ScopeId{1, 10}; s_room.kind = ScopeKind::DIRECT_OBSERVED; s_room.time_domain_id = 1u;
        ScopeRecord s_tv_unlinked{}; s_tv_unlinked.scope_id = ScopeId{1, 11}; s_tv_unlinked.kind = ScopeKind::DEPICTED_MEDIA; s_tv_unlinked.time_domain_id = 1u;
        ScopeRecord s_tv_nested{}; s_tv_nested.scope_id = ScopeId{1, 12}; s_tv_nested.parent_scope_id = s_room.scope_id; s_tv_nested.kind = ScopeKind::DEPICTED_MEDIA; s_tv_nested.time_domain_id = 1u;
        ScopeRecord s_xdom{}; s_xdom.scope_id = ScopeId{1, 13}; s_xdom.kind = ScopeKind::DIRECT_OBSERVED; s_xdom.time_domain_id = 2u;
        scopes.register_scope(s_room);
        scopes.register_scope(s_tv_unlinked);
        scopes.register_scope(s_tv_nested);
        scopes.register_scope(s_xdom);

        ContextBuilderConfig cfg{};
        ContextBuilder cb(cfg);
        ContextBuildInput in{};
        in.frontier.traj_id = TrajId{1, 9};
        in.frontier.head_act_id = ActId{1, 8000};
        in.frontier_scope_id = s_room.scope_id;
        in.frontier_time_domain_id = 1u;
        in.scope_view = scopes.snapshot();
        make_unit_basis(0u, in.z_head);

        auto push_cand = [&](uint64_t seq, ScopeId sc, ScopeKind sk, uint32_t td) {
            CandidateWindow c{};
            c.anchor_act_id = ActId{1, seq};
            c.window_id = WindowId{1, seq};
            c.scope_id = sc;
            c.scope_kind = static_cast<uint8_t>(sk);
            c.time_domain_id = td;
            c.has_next = 1u;
            c.next_act_id = ActId{1, seq + 100};
            c.dt_ms = 100.0f;
            make_unit_basis(0u, c.z_anchor);
            make_unit_basis(1u, c.z_next);
            in.pool.push_back(c);
        };
        push_cand(8001, s_tv_unlinked.scope_id, s_tv_unlinked.kind, 1u);
        push_cand(8002, s_xdom.scope_id, s_xdom.kind, 2u);
        push_cand(8003, s_tv_nested.scope_id, s_tv_nested.kind, 1u);

        auto out = cb.build(in, nullptr, nullptr, nullptr, nullptr);
        bool saw_unlinked_rej = false, saw_xdom_rej = false, saw_nested_ok = false;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            const auto& pc = out.item.p1_candidates[k];
            if (!pc.valid) continue;
            if (pc.z_act_id.id.local_seq == 8001) saw_unlinked_rej = (pc.scope_compatible == 0u && pc.domain_compatible == 1u);
            if (pc.z_act_id.id.local_seq == 8002) saw_xdom_rej     = (pc.scope_compatible == 1u && pc.domain_compatible == 0u);
            if (pc.z_act_id.id.local_seq == 8003) saw_nested_ok    = (pc.scope_compatible == 1u && pc.domain_compatible == 1u);
        }
        check(saw_unlinked_rej && saw_xdom_rej && saw_nested_ok && out.p1_scope_rejected == 2u,
              "P1 scope/domain guards reject unlinked DEPICTED_MEDIA & cross-domain, allow nested link");
    }

    if (g_failures == 0) {
        std::printf("=== ALL C02 CAUSAL TESTS PASSED ===\n");
        return 0;
    }
    std::printf("=== %d C02 CAUSAL TEST(S) FAILED ===\n", g_failures);
    return 1;
}
