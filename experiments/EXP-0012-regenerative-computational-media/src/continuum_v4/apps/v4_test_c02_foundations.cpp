// SynapticContinuum V4 Campaign 02 — Workstream A (foundations) standalone test.
// Verifies ABI version/layout, TaggedRef, ScopeStore, RelationStore (including
// relation-to-relation composition & transitive watermarks), multiscale time,
// EpistemicRevisionStore credit dedup & self-echo rules, F2 704D layout,
// P1 cand_dt_ms floor & [0.25, 2.0] clamp, bounded eviction, and round-trip
// serialize_state/deserialize_state.

#include "../common/v4_batch_abi.hpp"
#include "../common/v4_math_hd.hpp"
#include "../common/v4_records.hpp"
#include "../common/v4_types.hpp"
#include "../runtime/relation_store.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace v4;

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

static void test_abi_and_sizes() {
    CHECK(V4_ABI_VERSION == 2u, "V4_ABI_VERSION must be 2");
    CHECK(V4_F1_SLOTS == 12u, "V4_F1_SLOTS must be 12");
    CHECK(V4_F1_SLOT_WIDTH == 56u, "V4_F1_SLOT_WIDTH must be 56");
    CHECK(V4_F1_BASE_DIM == 704u, "V4_F1_BASE_DIM must be 704");
    CHECK(V4_DISCOVERY_ROUTE_COUNT == 10u, "V4_DISCOVERY_ROUTE_COUNT must be 10");
    CHECK(static_cast<uint8_t>(DiscoveryRoute::RELATION_REF) == 8u, "RELATION_REF == 8");
    CHECK(static_cast<uint8_t>(DiscoveryRoute::REVISION_TARGET) == 9u, "REVISION_TARGET == 9");

    std::printf("ABI sizes (V4_ABI_VERSION=%u):\n", V4_ABI_VERSION);
    std::printf("  sizeof(FrontierDesc)                = %zu\n", sizeof(FrontierDesc));
    std::printf("  sizeof(ContextSlotRef)              = %zu\n", sizeof(ContextSlotRef));
    std::printf("  sizeof(PreparedWorkQueueDescriptor) = %zu\n", sizeof(PreparedWorkQueueDescriptor));
    std::printf("  sizeof(PreparedContextItem)         = %zu\n", sizeof(PreparedContextItem));
    std::printf("  sizeof(BatchOutputItem)             = %zu\n", sizeof(BatchOutputItem));
    std::printf("  sizeof(ModelWeightsPacket)          = %zu\n", sizeof(ModelWeightsPacket));
}

static void test_tagged_ref() {
    TaggedRef empty;
    CHECK(!empty.valid(), "default TaggedRef is invalid");

    TaggedRef a1{{1, 10}, RefKind::ACT, {0}};
    TaggedRef a2{{1, 10}, RefKind::ACT, {0}};
    TaggedRef r1{{1, 10}, RefKind::RELATION, {0}};
    TaggedRef a3{{1, 11}, RefKind::ACT, {0}};

    CHECK(a1.valid(), "ACT TaggedRef valid");
    CHECK(a1 == a2, "identical TaggedRefs equal");
    CHECK(a1 != r1, "different RefKind not equal even with same LogicalId");
    CHECK(a1 != a3, "different LogicalId not equal");
    CHECK(a1 < r1, "ACT < RELATION ordering");
    CHECK(a1 < a3, "same kind orders by LogicalId");
    CHECK(hash_tagged_ref(a1) == hash_tagged_ref(a2), "equal TaggedRefs have equal hash");
    CHECK(hash_tagged_ref(a1) != hash_tagged_ref(r1), "different kinds produce different hash");
}

static void test_scope_store() {
    ScopeStore store;

    ScopeRecord room;
    room.scope_id = ScopeId(1, 1);
    room.kind = ScopeKind::DIRECT_OBSERVED;
    room.public_release_seq = 10;
    CHECK(store.register_scope(room), "register room scope");

    ScopeRecord tv;
    tv.scope_id = ScopeId(1, 2);
    tv.parent_scope_id = room.scope_id;
    tv.kind = ScopeKind::DEPICTED_MEDIA;
    tv.public_release_seq = 12;
    CHECK(store.register_scope(tv), "register tv scope");

    ScopeRecord movie;
    movie.scope_id = ScopeId(1, 3);
    movie.parent_scope_id = tv.scope_id;
    movie.kind = ScopeKind::FICTIONAL_WORLD;
    movie.public_release_seq = 5;  // older than parent -> inherits transitive wm=12
    CHECK(store.register_scope(movie), "register movie scope");

    ScopeRecord movie_out;
    CHECK(store.lookup(movie.scope_id, movie_out), "lookup movie");
    CHECK(movie_out.depth == 2u, "movie depth == 2");
    CHECK(movie_out.max_public_release_seq == 12u, "movie inherits max_public_release_seq=12");

    auto view = store.snapshot();
    CHECK(view->is_nested_ancestor(room.scope_id, tv.scope_id), "room -> tv");
    CHECK(view->is_nested_ancestor(room.scope_id, movie.scope_id), "room -> movie");
    CHECK(view->is_nested_ancestor(tv.scope_id, movie.scope_id), "tv -> movie");
    CHECK(!view->is_nested_ancestor(movie.scope_id, room.scope_id), "not movie -> room");
    CHECK(!view->is_nested_ancestor(room.scope_id, room.scope_id), "not self-ancestor");

    // Self-cycle rejected
    ScopeRecord self_cyc;
    self_cyc.scope_id = ScopeId(1, 99);
    self_cyc.parent_scope_id = self_cyc.scope_id;
    CHECK(!store.register_scope(self_cyc), "self-cycle rejected");

    // Depth limit: V4_SCOPE_MAX_DEPTH (8)
    ScopeId prev = ScopeId(1, 100);
    ScopeRecord root;
    root.scope_id = prev;
    CHECK(store.register_scope(root), "depth 0 ok");
    for (uint32_t d = 1; d <= V4_SCOPE_MAX_DEPTH; ++d) {
        ScopeRecord s;
        s.scope_id = ScopeId(1, 100 + d);
        s.parent_scope_id = prev;
        CHECK(store.register_scope(s), "depth <= V4_SCOPE_MAX_DEPTH ok");
        prev = s.scope_id;
    }
    ScopeRecord too_deep;
    too_deep.scope_id = ScopeId(1, 100 + V4_SCOPE_MAX_DEPTH + 1);
    too_deep.parent_scope_id = prev;
    CHECK(!store.register_scope(too_deep), "depth > V4_SCOPE_MAX_DEPTH rejected");
    CHECK(store.snapshot()->is_nested_ancestor(root.scope_id, prev), "depth 8 ancestor reachable");
}

static void test_relation_composition_and_watermarks() {
    ScopeStore scopes;
    ScopeRecord s1;
    s1.scope_id = ScopeId(2, 1);
    s1.kind = ScopeKind::REPORTED_CLAIM;
    s1.public_release_seq = 50;
    CHECK(scopes.register_scope(s1), "register scope s1");

    RelationStore rels;

    // R1: claim about ACT(2, 10)
    RelationRecord r1;
    r1.rel_id = RelId(3, 1);
    r1.scope_id = s1.scope_id;
    r1.anchor_act_id = ActId(2, 10);
    r1.source_id_hash = 1001;
    r1.independent_group_key = 1001;
    r1.public_release_seq = 20;
    r1.assessment_role = RelAssessmentRole::NEUTRAL_ASSERT;
    r1.participant_count = 1;
    r1.participants[0].target = TaggedRef{ActId(2, 10).id, RefKind::ACT, {0}};
    CHECK(rels.add_relation(r1, &scopes), "add R1");

    // R2: dispute targeting R1
    RelationRecord r2;
    r2.rel_id = RelId(3, 2);
    r2.anchor_act_id = ActId(2, 20);
    r2.source_id_hash = 2002;
    r2.independent_group_key = 2002;
    r2.public_release_seq = 30;
    r2.assessment_role = RelAssessmentRole::DISPUTE_APPLICABILITY;
    r2.participant_count = 1;
    r2.participants[0].target = TaggedRef{r1.rel_id.id, RefKind::RELATION, {0}};
    CHECK(rels.add_relation(r2, &scopes), "add R2 targeting R1");

    // R3: reported belief targeting R2
    RelationRecord r3;
    r3.rel_id = RelId(3, 3);
    r3.anchor_act_id = ActId(2, 30);
    r3.source_id_hash = 3003;
    r3.independent_group_key = 3003;
    r3.public_release_seq = 40;
    r3.assessment_role = RelAssessmentRole::SUPPORT;
    r3.participant_count = 1;
    r3.participants[0].target = TaggedRef{r2.rel_id.id, RefKind::RELATION, {0}};
    CHECK(rels.add_relation(r3, &scopes), "add R3 targeting R2");

    RelationRecord out;
    CHECK(rels.find(r1.rel_id, out), "find R1");
    CHECK(out.max_public_release_seq == 50u, "R1 inherits scope wm 50");
    CHECK(rels.find(r2.rel_id, out), "find R2");
    CHECK(out.max_public_release_seq == 50u, "R2 transitively inherits R1 wm 50");
    CHECK(rels.find(r3.rel_id, out), "find R3");
    CHECK(out.max_public_release_seq == 50u, "R3 transitively inherits R2 wm 50");

    auto meta1 = rels.query_meta_relations(r1.rel_id);
    CHECK(meta1.size() == 1u && meta1[0].rel_id == r2.rel_id, "sparse lookup R1 -> R2");
    auto meta2 = rels.query_meta_relations(r2.rel_id);
    CHECK(meta2.size() == 1u && meta2[0].rel_id == r3.rel_id, "sparse lookup R2 -> R3");

    auto by_scope = rels.query_by_scope(s1.scope_id);
    CHECK(by_scope.size() == 1u && by_scope[0].rel_id == r1.rel_id, "query_by_scope R1");
    auto by_src = rels.query_by_source(2002);
    CHECK(by_src.size() == 1u && by_src[0].rel_id == r2.rel_id, "query_by_source R2");
    auto by_anc = rels.query_by_anchor(ActId(2, 30));
    CHECK(by_anc.size() == 1u && by_anc[0].rel_id == r3.rel_id, "query_by_anchor R3");
}

static void test_multiscale_time() {
    float t5s  = v4_signed_log_dt(5000.0);
    float t60s = v4_signed_log_dt(60000.0);
    float t1h  = v4_signed_log_dt(3600000.0);
    float t5y  = v4_signed_log_dt(5.0 * 365.25 * 86400000.0);
    float tpre = v4_signed_log_dt(-5.0 * 365.25 * 86400000.0);
    float t2300 = v4_signed_log_dt(274.0 * 365.25 * 86400000.0);

    CHECK(t5s > 0.10f && t5s < 0.13f, "log_dt(5s) ~ 0.112");
    CHECK(t60s > 0.24f && t60s < 0.27f, "log_dt(60s) ~ 0.257");
    CHECK(t1h > 0.50f && t1h < 0.53f, "log_dt(1h) ~ 0.512");
    CHECK(t5y > 1.15f && t5y < 1.22f, "log_dt(5y) ~ 1.18");
    CHECK(tpre < -1.15f && tpre > -1.22f, "pre-birth negative symmetric");
    CHECK(t2300 > t5y && v4_isfinite(t2300), "year 2300 > 5y and finite");

    float f05 = v4_fine_lag_dt(500.0);
    float f5  = v4_fine_lag_dt(5000.0);
    float f20 = v4_fine_lag_dt(20000.0);
    CHECK(f05 > 0.0f && f05 < f5 && f5 < f20 && f20 <= 1.0f,
          "fine_lag_dt discriminates 0.5s < 5s < 20s");
}

static void test_epistemic_revision_dedup() {
    EpistemicRevisionStore store;
    TaggedRef target{RelId(3, 1).id, RefKind::RELATION, {0}};

    // 3 correlated revisions sharing independent_group_key=777 -> keep max (0.9)
    for (uint32_t i = 0; i < 3; ++i) {
        EpistemicRevision rev;
        rev.rev_id = RevId(5, i + 1);
        rev.target_ref = target;
        rev.independent_group_key = 777;
        rev.source_id_hash = 100 + i;
        rev.public_release_seq = 10 + i;
        rev.kind = RevisionKind::CORROBORATE;
        rev.confidence = (i == 1) ? 0.9f : 0.4f;
        rev.weight = 1.0f;
        CHECK(store.append_revision(rev), "append correlated corroborate");
    }

    // Self-echo revision -> 0 credit
    EpistemicRevision echo;
    echo.rev_id = RevId(5, 10);
    echo.target_ref = target;
    echo.independent_group_key = 999;
    echo.is_self_echo = 1;
    echo.kind = RevisionKind::CORROBORATE;
    echo.confidence = 1.0f;
    echo.weight = 5.0f;
    CHECK(store.append_revision(echo), "append self-echo");

    TargetInterpretation interp;
    CHECK(store.lookup(target, interp), "lookup target interp");
    CHECK(std::fabs(interp.support_mass - 0.9f) < 1e-5f,
          "3 correlated + 1 self-echo yields support_mass == 0.9");
    CHECK(interp.independent_source_cnt == 1u, "independent_source_cnt == 1");
    CHECK(interp.revision_count == 4u, "revision_count == 4");

    // Independent contradicting source raises ambiguity and lowers applicability
    EpistemicRevision contra;
    contra.rev_id = RevId(5, 20);
    contra.target_ref = target;
    contra.independent_group_key = 888;
    contra.kind = RevisionKind::CONTRADICT;
    contra.confidence = 1.0f;
    contra.weight = 0.9f;
    CHECK(store.append_revision(contra), "append independent contradict");

    CHECK(store.lookup(target, interp), "lookup after contradict");
    CHECK(std::fabs(interp.contradict_mass - 0.9f) < 1e-5f, "contradict_mass == 0.9");
    CHECK(interp.ambiguity_mass > 0.9f, "ambiguity_mass high on conflict");
    CHECK(interp.effective_applicability < 0.7f, "effective_applicability lowered");
    CHECK(interp.independent_source_cnt == 2u, "independent_source_cnt == 2");

    auto latest = store.latest_revisions_for(target, 2);
    CHECK(latest.size() == 2u && latest[0].rev_id == RevId(5, 20), "latest_revisions_for newest first");
}

static void test_f2_layout_and_p1_clamp() {
    float slot_vecs[V4_F1_SLOTS][V4_DIM];
    std::memset(slot_vecs, 0, sizeof(slot_vecs));
    ContextSlotRef slots[V4_F1_SLOTS];
    for (uint32_t i = 0; i < V4_DIM; ++i) slot_vecs[0][i] = 0.05f;
    slots[0].present = 1;
    slots[0].time_known = 1;
    slots[0].domain_compatible = 1;
    slots[0].signed_log_dt = 0.25f;
    slots[0].fine_lag_dt = 0.5f;
    slots[0].role = OccRole::OBSERVED_REPORT;
    slots[0].same_track = 1;
    slots[0].track_known = 1;
    slots[0].same_scope = 1;
    slots[0].scope_nested = 0;
    slots[0].scope_kind = static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED);
    slots[0].support_mass = 1.0f;
    slots[0].contradict_mass = 0.0f;
    slots[0].ambiguity_mass = 0.2f;
    slots[0].effective_applicability = 0.8f;
    slots[0].relation_role_match = 1;
    slots[0].is_revision_target = 1;

    // Slot 1: incompatible domain -> time_known and dt must be zeroed
    slots[1].present = 1;
    slots[1].time_known = 1;
    slots[1].domain_compatible = 0;
    slots[1].signed_log_dt = 0.99f;
    slots[1].fine_lag_dt = 0.99f;
    slots[1].scope_kind = static_cast<uint8_t>(ScopeKind::DEPICTED_MEDIA);

    ModulationSnapshot mod;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) mod.m[i] = 0.1f * static_cast<float>(i + 1);
    float rel_summary[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    float route_density[V4_DISCOVERY_ROUTE_COUNT] = {0.1f, 0.0f, 0.2f, 0.0f, 0.0f,
                                                     0.0f, 0.0f, 0.0f, 0.3f, 0.4f};
    float out_f2[V4_F1_BASE_DIM];
    v4_compute_f1_base(slot_vecs, slots, nullptr, true, mod,
                       5000.0f, true, out_f2, rel_summary, route_density,
                       1u, static_cast<uint8_t>(ScopeKind::REPORTED_CLAIM),
                       0.112f, 0.761f);

    CHECK(v4_vec_all_finite(out_f2, V4_F1_BASE_DIM), "F2 all finite");
    CHECK(out_f2[32] == 1.0f && out_f2[33] == 1.0f && out_f2[34] == 1.0f, "slot0 present/tk/dcompat");
    CHECK(std::fabs(out_f2[35] - 0.25f) < 1e-6f, "slot0 signed_log_dt at 35");
    CHECK(std::fabs(out_f2[36] - 0.5f) < 1e-6f, "slot0 fine_lag_dt at 36");
    CHECK(out_f2[37] == 1.0f, "slot0 role OBSERVED_REPORT at 37");
    CHECK(out_f2[42] == 1.0f && out_f2[43] == 1.0f, "slot0 track flags at 42/43");
    CHECK(out_f2[44] == 1.0f && out_f2[45] == 0.0f, "slot0 scope flags at 44/45");
    CHECK(out_f2[46] == 1.0f, "slot0 DIRECT_OBSERVED group at 46");
    CHECK(std::fabs(out_f2[50] - 0.5f) < 1e-6f, "slot0 support_mass/(1+support_mass) at 50");
    CHECK(std::fabs(out_f2[53] - 0.8f) < 1e-6f, "slot0 effective_applicability at 53");
    CHECK(out_f2[54] == 1.0f && out_f2[55] == 1.0f, "slot0 rel_match & is_rev_target at 54/55");

    // Slot 1 starts at 56
    CHECK(out_f2[56 + 33] == 0.0f && out_f2[56 + 34] == 0.0f, "slot1 incompatible zeros time_known/dcompat");
    CHECK(out_f2[56 + 35] == 0.0f && out_f2[56 + 36] == 0.0f, "slot1 incompatible zeros dt");
    CHECK(out_f2[56 + 48] == 1.0f, "slot1 DEPICTED_MEDIA group at +48");

    // Tail starts at 672
    CHECK(std::fabs(out_f2[672] - 0.1f) < 1e-6f && std::fabs(out_f2[677] - 0.6f) < 1e-6f, "tail M6 at 672..677");
    CHECK(std::fabs(out_f2[678] - 0.112f) < 1e-6f && std::fabs(out_f2[679] - 0.761f) < 1e-6f, "tail horizon dt");
    CHECK(out_f2[680] == 1.0f && out_f2[681] == 1.0f, "tail horizon_known & dcompat");
    CHECK(out_f2[683] == 1.0f, "tail frontier REPORTED_CLAIM at 683");
    CHECK(std::fabs(out_f2[686] - 0.1f) < 1e-6f && std::fabs(out_f2[693] - 0.8f) < 1e-6f, "tail rel_summary");
    CHECK(std::fabs(out_f2[702] - 0.3f) < 1e-6f && std::fabs(out_f2[703] - 0.4f) < 1e-6f, "tail route_density");

    // P1 cand_dt_ms floor (>= 50ms) and [0.25, 2.0] clamp
    float z[V4_DIM], z_i[V4_DIM], y_i[V4_DIM], out_small[V4_DIM], out_50[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        z[i] = 0.0f;
        z_i[i] = 0.0f;
        y_i[i] = 0.0f;
    }
    z[0] = 1.0f;
    z_i[0] = 1.0f;
    y_i[0] = 1.0f;
    y_i[1] = 0.1f;
    CHECK(v4_eval_p1(z, z_i, y_i, 1.0f, 50.0f, true, false, out_small), "P1 dt=1ms");
    CHECK(v4_eval_p1(z, z_i, y_i, 50.0f, 50.0f, true, false, out_50), "P1 dt=50ms");
    CHECK(std::fabs(out_small[1] - out_50[1]) < 1e-6f, "P1 floors cand_dt_ms < 50ms to 50ms");
    float out_big_ratio[V4_DIM], out_2x[V4_DIM];
    CHECK(v4_eval_p1(z, z_i, y_i, 50.0f, 10000.0f, true, false, out_big_ratio), "P1 huge ratio");
    CHECK(v4_eval_p1(z, z_i, y_i, 50.0f, 100.0f, true, false, out_2x), "P1 2x ratio");
    CHECK(std::fabs(out_big_ratio[1] - out_2x[1]) < 1e-6f, "P1 clamps ratio to <= 2.0");
}

static void test_eviction_and_serialization() {
    // Bounded eviction
    ScopeStore ss(4);
    for (uint32_t i = 1; i <= 7; ++i) {
        ScopeRecord r;
        r.scope_id = ScopeId(10, i);
        r.public_release_seq = i;
        CHECK(ss.register_scope(r), "register bounded scope");
    }
    CHECK(ss.size() == 4u && ss.evicted_count() == 3u, "ScopeStore bounded eviction");

    RelationStore rs(4);
    for (uint32_t i = 1; i <= 7; ++i) {
        RelationRecord r;
        r.rel_id = RelId(10, i);
        r.participant_count = 1;
        r.participants[0].target = TaggedRef{ActId(10, 1).id, RefKind::ACT, {0}};
        r.public_release_seq = i;
        CHECK(rs.add_relation(r), "add bounded rel");
    }
    CHECK(rs.size() == 4u && rs.evicted_count() == 3u, "RelationStore bounded eviction");
    CHECK(rs.query_by_participant(TaggedRef{ActId(10, 1).id, RefKind::ACT, {0}}).size() == 4u,
          "RelationStore evicted indices cleaned");

    EpistemicRevisionStore es(4);
    TaggedRef tgt{RelId(10, 5).id, RefKind::RELATION, {0}};
    for (uint32_t i = 1; i <= 7; ++i) {
        EpistemicRevision rev;
        rev.rev_id = RevId(10, i);
        rev.target_ref = tgt;
        rev.independent_group_key = i;
        rev.kind = RevisionKind::CORROBORATE;
        rev.confidence = 0.5f;
        rev.weight = 1.0f;
        CHECK(es.append_revision(rev), "append bounded rev");
    }
    CHECK(es.size() == 4u && es.evicted_count() == 3u, "EpistemicRevisionStore bounded eviction");

    // Round-trip serialization
    std::vector<uint8_t> buf_s, buf_r, buf_e;
    ss.serialize_state(buf_s);
    rs.serialize_state(buf_r);
    es.serialize_state(buf_e);

    ScopeStore ss2;
    RelationStore rs2;
    EpistemicRevisionStore es2;
    CHECK(ss2.deserialize_state(buf_s.data(), buf_s.size()), "ScopeStore deserialize");
    CHECK(rs2.deserialize_state(buf_r.data(), buf_r.size()), "RelationStore deserialize");
    CHECK(es2.deserialize_state(buf_e.data(), buf_e.size()), "EpistemicRevisionStore deserialize");
    CHECK(ss2.size() == 4u, "ScopeStore round-trip size");
    CHECK(rs2.size() == 4u, "RelationStore round-trip size");
    CHECK(es2.size() == 4u, "EpistemicRevisionStore round-trip size");

    TargetInterpretation interp;
    CHECK(es2.lookup(tgt, interp), "deserialized InterpretationView lookup");
    CHECK(std::fabs(interp.support_mass - 2.0f) < 1e-5f, "deserialized support_mass == 2.0");
}

int main() {
    test_abi_and_sizes();
    test_tagged_ref();
    test_scope_store();
    test_relation_composition_and_watermarks();
    test_multiscale_time();
    test_epistemic_revision_dedup();
    test_f2_layout_and_p1_clamp();
    test_eviction_and_serialization();

    if (g_failures == 0) {
        std::printf("PASS: v4_test_c02_foundations (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: v4_test_c02_foundations (%d failures)\n", g_failures);
    return 1;
}
