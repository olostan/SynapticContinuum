// Standalone test for DevWorldC02: real EG2 fixture loading, all 5 probe families,
// nested scopes, relation-to-relation meta-relations, multiscale/cross-domain time,
// suffix-swap prefix identity, zero hidden-entity leakage, strict silence window,
// and serialize_state/deserialize_state round-trip.

#include "../runtime/relation_store.hpp"
#include "../world_organs/dev_world_c02.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace v4;

namespace {

bool bytes_contain(const void* ptr, size_t len, const std::string& needle) {
    if (needle.empty() || needle.size() > len) return false;
    const auto* hay = static_cast<const unsigned char*>(ptr);
    for (size_t i = 0; i + needle.size() <= len; ++i) {
        if (std::memcmp(hay + i, needle.data(), needle.size()) == 0) return true;
    }
    return false;
}

float dot256(const float a[V4_DIM], const float b[V4_DIM]) {
    float s = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

int main() {
    const std::string bin_path = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin";
    const std::string json_path = "configs/v4_world_dev_c02_items.json";

    // 1. Load ALL split and verify all 5 families, nested scopes, meta-relations, multiscale time
    C02WorldConfig cfg;
    cfg.split = C02Split::ALL;
    cfg.num_tracks = 4;
    cfg.step_interval_ms = 1000;
    cfg.record_truths = true;

    DevWorldC02 world;
    bool ok = world.load(bin_path, json_path, cfg);
    assert(ok && "Failed to load real C02 EG2 fixture and items catalog");
    assert(world.item_count() == 512u);

    ScopeStore scopes;
    RelationStore rels;
    EpistemicRevisionStore revs;

    bool saw_neg_rep_time = false;
    bool saw_far_future = false;
    bool saw_unknown_time = false;
    bool saw_domain_sim = false;
    bool saw_domain_narr = false;
    bool saw_nested_scope = false;
    bool saw_meta_rel = false;
    uint32_t n_scopes = 0, n_rels = 0, n_revs = 0;

    C02ObservationPacket pkt;
    uint64_t t = 0;
    uint64_t prev_release = 0;
    const auto& hidden_ids = world.all_hidden_entity_ids();
    assert(!hidden_ids.empty());

    while (world.emit_next(pkt, t)) {
        t += 1000;
        assert(pkt.public_release_seq > prev_release);
        prev_release = pkt.public_release_seq;

        // Verify unit norm & finiteness of real EG2 vector
        float n2 = dot256(pkt.z256, pkt.z256);
        assert(std::isfinite(n2) && std::fabs(n2 - 1.0f) < 1e-3f);

        // Zero hidden entity ID leakage check on public binary packet!
        for (const auto& hid : hidden_ids) {
            if (hid.size() >= 6) {
                assert(!bytes_contain(&pkt, sizeof(pkt), hid));
            }
        }

        if (pkt.rep_time.rep_time_known && pkt.rep_time.rep_time_ms < 0) saw_neg_rep_time = true;
        if (pkt.rep_time.rep_time_known && pkt.rep_time.rep_time_ms > 100LL * 365LL * 86400000LL) saw_far_future = true;
        if (!pkt.rep_time.rep_time_known) saw_unknown_time = true;
        if (pkt.rep_time.time_domain_id == 2u) saw_domain_sim = true;
        if (pkt.rep_time.time_domain_id >= 4u) saw_domain_narr = true;

        if (pkt.has_scope) {
            assert(scopes.register_scope(pkt.scope));
            ++n_scopes;
            if (pkt.scope.parent_scope_id.valid()) saw_nested_scope = true;
        }
        if (pkt.has_relation) {
            assert(rels.add_relation(pkt.relation, &scopes));
            ++n_rels;
            if (pkt.relation.participant_count >= 2u &&
                pkt.relation.participants[1].target.kind == RefKind::RELATION) {
                saw_meta_rel = true;
            }
        }
        if (pkt.has_revision) {
            assert(revs.append_revision(pkt.revision));
            ++n_revs;
        }
    }

    assert(saw_neg_rep_time && "Expected negative pre-birth/flashback rep_time_ms");
    assert(saw_far_future && "Expected far-future year-2300 rep_time_ms");
    assert(saw_unknown_time && "Expected unknown rep_time_known==0 items");
    assert(saw_domain_sim && saw_domain_narr && "Expected incompatible time domains");
    assert(saw_nested_scope && "Expected nested parent_scope_id links");
    assert(saw_meta_rel && "Expected relation-to-relation meta-relations");
    assert(n_scopes > 400u && n_rels > 400u && n_revs >= 30u);

    std::printf("[PASS] All-split ingest: scopes=%u rels=%u revs=%u (neg_t, far_future, unk_t, multi_domain, nested_scope, meta_rel)\n",
                n_scopes, n_rels, n_revs);

    // 2. Suffix-swap prefix identity test (arm 0 vs arm 1)
    C02WorldConfig cfg_a;
    cfg_a.split = C02Split::HOLDOUT_SUFFIX_SWAP;
    cfg_a.suffix_swap_arm = 0;
    C02WorldConfig cfg_b = cfg_a;
    cfg_b.suffix_swap_arm = 1;

    DevWorldC02 wa, wb;
    assert(wa.load(bin_path, json_path, cfg_a));
    assert(wb.load(bin_path, json_path, cfg_b));
    assert(wa.active_count() == 38u && wb.active_count() == 38u);

    for (const char* pid : {"pair_f1_01", "pair_f2_01", "pair_f3_02", "pair_f4_01", "pair_f5_01"}) {
        C02ObservationPacket pa_pre, pa_out, pb_pre, pb_out;
        assert(wa.emit_suffix_swap_pair(pid, 0, 50000, pa_pre, pa_out));
        assert(wb.emit_suffix_swap_pair(pid, 1, 50000, pb_pre, pb_out));

        // Pre-cut prefix packets MUST be bit-identical!
        assert(std::memcmp(&pa_pre, &pb_pre, sizeof(C02ObservationPacket)) == 0);
        // Post-cut outcome packets MUST have genuinely distinct vectors!
        float c = dot256(pa_out.z256, pb_out.z256);
        assert(c < 0.999f && c > 0.50f);
    }
    std::printf("[PASS] Suffix-swap prefix bit-identity & divergent outcome check (5 pairs across F1..F5)\n");

    // 3. Strict silence window test
    DevWorldC02 ws;
    C02WorldConfig cfg_s;
    cfg_s.split = C02Split::TRAIN_DEV;
    cfg_s.step_interval_ms = 500;
    assert(ws.load(bin_path, json_path, cfg_s));
    ws.set_silence_window(1000, 5000);
    auto before_sil = ws.step_until(500);
    assert(before_sil.size() == 2u);  // t=0, t=500
    auto during_sil = ws.step_until(4500);
    assert(during_sil.empty() && "Silence window MUST emit 0 packets");
    auto after_sil = ws.step_until(5500);
    assert(!after_sil.empty() && after_sil[0].sim_time_ms >= 5000u);
    std::printf("[PASS] Strict silence window emitted 0 packets during [1000, 5000)\n");

    // 4. serialize_state / deserialize_state exact resume test
    std::vector<uint8_t> ckpt;
    ws.serialize_state(ckpt);
    C02ObservationPacket next_orig;
    assert(ws.emit_next(next_orig, 9000));

    DevWorldC02 ws_restored;
    assert(ws_restored.load(bin_path, json_path, cfg_s));
    assert(ws_restored.deserialize_state(ckpt.data(), ckpt.size()));
    C02ObservationPacket next_restored;
    assert(ws_restored.emit_next(next_restored, 9000));
    assert(std::memcmp(&next_orig, &next_restored, sizeof(C02ObservationPacket)) == 0);
    std::printf("[PASS] serialize_state/deserialize_state exact cursor & bit-identical resume\n");

    std::printf("ALL v4_test_c02_world_leak TESTS PASSED\n");
    return 0;
}
