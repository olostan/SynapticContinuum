// Focused verification test for Campaign 02 Track 2a, 2b, and 2c:
//   a. --c02-strip-metadata emits 0 world relations, 0 revisions, all ScopeKind::UNKNOWN
//      while preserving z256, source_id_hash, sim_time_ms, public_release_seq, group_id,
//      track_hint, item_idx, role, rep_time, and scientist-only truths.
//   b. --c02-flip-source-reliability flips source_id_hash deterministically on train_dev
//      between arm 0 and arm 1 while leaving holdout/test packets bit-identical.
//   c. --enable-native-acquisition tracks source reliability and emits attributed native
//      revisions/relations (origin_flags == 4u, is_native_hypothesis == 1u) purely from
//      experience on stripped metadata (vs 0 when disabled).
//   d. --organ-hints-jsonl ingests valid prefix hints (origin_flags == 2u,
//      is_native_hypothesis == 0u) and strictly rejects future-watermark hints
//      (organ_hints_rejected_leak > 0).

#include "../backends/cpu_backend.hpp"
#include "../runtime/checkpoint_store.hpp"
#include "../runtime/continuum_engine.hpp"
#include "../world_organs/dev_world_c02.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

using namespace v4;

namespace {

void test_strip_metadata(const std::string& bin_path, const std::string& json_path) {
    C02WorldConfig cfg_raw{};
    cfg_raw.split = C02Split::ALL;
    cfg_raw.strip_metadata = false;
    cfg_raw.record_truths = true;

    C02WorldConfig cfg_strip = cfg_raw;
    cfg_strip.strip_metadata = true;

    DevWorldC02 w_raw, w_strip;
    assert(w_raw.load(bin_path, json_path, cfg_raw));
    assert(w_strip.load(bin_path, json_path, cfg_strip));
    assert(w_raw.active_count() == w_strip.active_count());

    uint32_t count = 0;
    uint32_t non_unknown_in_raw = 0;
    C02ObservationPacket p_raw, p_strip;
    uint64_t t = 0;
    while (w_raw.emit_next(p_raw, t)) {
        assert(w_strip.emit_next(p_strip, t));
        t += 1000;
        ++count;
        if (p_raw.scope.kind != ScopeKind::UNKNOWN) ++non_unknown_in_raw;

        // Stripped checks
        assert(p_strip.has_relation == 0u);
        assert(p_strip.has_revision == 0u);
        assert(p_strip.scope.kind == ScopeKind::UNKNOWN);
        assert(!p_strip.relation.rel_id.valid());
        assert(!p_strip.revision.rev_id.valid());

        // Preserved raw experience fields
        assert(p_strip.public_release_seq == p_raw.public_release_seq);
        assert(p_strip.sim_time_ms == p_raw.sim_time_ms);
        assert(p_strip.source_id_hash == p_raw.source_id_hash);
        assert(p_strip.group_id == p_raw.group_id);
        assert(p_strip.track_hint == p_raw.track_hint);
        assert(p_strip.item_idx == p_raw.item_idx);
        assert(p_strip.role == p_raw.role);
        assert(p_strip.rep_time.rep_time_ms == p_raw.rep_time.rep_time_ms);
        assert(p_strip.rep_time.time_domain_id == p_raw.rep_time.time_domain_id);
        assert(std::memcmp(p_strip.z256, p_raw.z256, sizeof(p_raw.z256)) == 0);
    }

    assert(count > 400u);
    assert(non_unknown_in_raw > 0u);
    assert(w_strip.truths().size() == w_raw.truths().size());
    std::printf("[PASS] (a) strip_metadata: %u packets, 0 relations, 0 revisions, all ScopeKind::UNKNOWN, truths preserved\n",
                count);
}

void test_flip_source_reliability(const std::string& bin_path, const std::string& json_path) {
    // 1. On TRAIN_DEV, arm 0 vs arm 1 MUST differ ONLY in source_id_hash.
    C02WorldConfig cfg0{};
    cfg0.split = C02Split::TRAIN_DEV;
    cfg0.flip_source_reliability = 0u;
    C02WorldConfig cfg1 = cfg0;
    cfg1.flip_source_reliability = 1u;

    DevWorldC02 w0, w1;
    assert(w0.load(bin_path, json_path, cfg0));
    assert(w1.load(bin_path, json_path, cfg1));
    assert(w0.active_count() == w1.active_count());

    uint32_t flipped_cnt = 0;
    C02ObservationPacket p0, p1;
    uint64_t t = 0;
    while (w0.emit_next(p0, t)) {
        assert(w1.emit_next(p1, t));
        t += 1000;
        if (p0.source_id_hash != p1.source_id_hash) {
            ++flipped_cnt;
        }
        // Every non-source field must stay identical!
        assert(p0.item_idx == p1.item_idx);
        assert(p0.public_release_seq == p1.public_release_seq);
        assert(p0.sim_time_ms == p1.sim_time_ms);
        assert(p0.group_id == p1.group_id);
        assert(p0.track_hint == p1.track_hint);
        assert(p0.scope.kind == p1.scope.kind);
        assert(p0.has_relation == p1.has_relation);
        assert(p0.has_revision == p1.has_revision);
        assert(std::memcmp(p0.z256, p1.z256, sizeof(p0.z256)) == 0);
    }
    assert(flipped_cnt > 10u);

    // 2. On EVERY holdout/test split, arm 0 vs arm 1 MUST be 100% bit-identical!
    for (C02Split sp : {C02Split::HOLDOUT_RELATION,
                        C02Split::HOLDOUT_SCOPE,
                        C02Split::HOLDOUT_TIME,
                        C02Split::HOLDOUT_SUFFIX_SWAP}) {
        C02WorldConfig h0{};
        h0.split = sp;
        h0.flip_source_reliability = 0u;
        C02WorldConfig h1 = h0;
        h1.flip_source_reliability = 1u;
        DevWorldC02 hw0, hw1;
        assert(hw0.load(bin_path, json_path, h0));
        assert(hw1.load(bin_path, json_path, h1));
        assert(hw0.active_count() == hw1.active_count());
        uint64_t ht = 0;
        while (hw0.emit_next(p0, ht)) {
            assert(hw1.emit_next(p1, ht));
            ht += 1000;
            assert(std::memcmp(&p0, &p1, sizeof(C02ObservationPacket)) == 0);
        }
    }
    std::printf("[PASS] (b) flip_source_reliability: %u train_dev packets flipped source_id_hash only; all 4 holdout splits bit-identical\n",
                flipped_cnt);
}

void test_native_acquisition(const std::string& bin_path, const std::string& json_path) {
    // Baseline: stripped metadata WITHOUT native acquisition -> 0 relations, 0 revisions.
    {
        EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = bin_path;
        cfg.c02_items_path = json_path;
        cfg.c02_split = "train_dev";
        cfg.c02_strip_metadata = true;
        cfg.enable_native_acquisition = false;
        cfg.n_tracks = 4u;
        cfg.world_step_ms = 50u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.seed = 20261223ULL;

        ContinuumEngine eng;
        std::string err;
        assert(eng.init(cfg, create_cpu_backend(), &err));
        for (uint64_t s = 0; s < 120; ++s) {
            assert(eng.step(s * 60ULL, &err));
        }
        const auto m = eng.metrics();
        assert(m.observed_ingested > 20u);
        assert(m.relations_count == 0u);
        assert(m.revisions_count == 0u);
        assert(m.native_acq_relations == 0u);
        assert(m.native_acq_revisions == 0u);
        eng.shutdown();
    }

    // Active: stripped metadata WITH --enable-native-acquisition -> emits native origin_flags == 4u records.
    {
        EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = bin_path;
        cfg.c02_items_path = json_path;
        cfg.c02_split = "train_dev";
        cfg.c02_strip_metadata = true;
        cfg.enable_native_acquisition = true;
        cfg.n_tracks = 4u;
        cfg.world_step_ms = 50u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.seed = 20261223ULL;

        ContinuumEngine eng;
        std::string err;
        assert(eng.init(cfg, create_cpu_backend(), &err));
        for (uint64_t s = 0; s < 120; ++s) {
            assert(eng.step(s * 60ULL, &err));
        }
        const auto m = eng.metrics();
        assert(m.observed_ingested > 20u);
        assert(m.native_acq_sources_tracked > 0u);
        assert(m.native_acq_relations > 0u);
        assert(m.native_acq_revisions > 0u);

        const auto rel_view = eng.relation_store().snapshot();
        bool saw_native_rel = false;
        for (const auto& r : rel_view->records) {
            assert(r.is_native_hypothesis == 1u);
            assert(r.origin_flags == 4u);
            saw_native_rel = true;
        }
        assert(saw_native_rel);

        const auto rev_view = eng.revision_store().snapshot();
        uint64_t checked_revs = 0;
        for (const auto& kv : rev_view->by_target) {
            const auto revs = eng.revision_store().latest_revisions_for(kv.first, 32u);
            for (const auto& rv : revs) {
                assert(rv.origin_flags == 4u);
                ++checked_revs;
            }
        }
        assert(checked_revs == m.native_acq_revisions);

        const std::string tj = eng.telemetry_json("2026-12-23T00:00:00Z");
        assert(tj.find("\"native_acq_relations\":") != std::string::npos);
        assert(tj.find("\"native_acq_revisions\":") != std::string::npos);
        assert(tj.find("\"native_acq_sources_tracked\":") != std::string::npos);

        std::printf("[PASS] (c) native_acquisition: obs=%llu sources=%llu native_rels=%llu native_revs=%llu (all origin_flags=4, is_native_hypothesis=1)\n",
                    static_cast<unsigned long long>(m.observed_ingested),
                    static_cast<unsigned long long>(m.native_acq_sources_tracked),
                    static_cast<unsigned long long>(m.native_acq_relations),
                    static_cast<unsigned long long>(m.native_acq_revisions));
        eng.shutdown();
    }
}

void test_organ_hints_jsonl(const std::string& bin_path, const std::string& json_path) {
    const std::string hints_path = "/tmp/v4_test_c02_organ_hints.jsonl";
    {
        std::ofstream ofs(hints_path, std::ios::trunc);
        assert(ofs.is_open());
        // Valid prefix hints (seq 1 and seq 5)
        ofs << "{\"public_release_seq\":1,\"scope_kind\":\"REPORTED_CLAIM\",\"confidence\":0.85,\"origin\":\"organ_hint\",\"rel_hints\":[{\"role\":\"SUPPORT\",\"confidence\":0.8,\"target_release_seq\":1}]}\n";
        ofs << "{\"public_release_seq\":5,\"scope_kind\":\"DEPICTED_MEDIA\",\"confidence\":0.70,\"origin\":\"organ_hint\",\"rel_hints\":[{\"role\":\"CONTRADICT\",\"confidence\":0.75,\"target_release_seq\":2}]}\n";
        // Future-watermark leaked hints (MUST be rejected!)
        ofs << "{\"public_release_seq\":99999,\"scope_kind\":\"DIRECT_OBSERVED\",\"confidence\":0.99,\"origin\":\"organ_hint\",\"rel_hints\":[{\"role\":\"CONTRADICT\",\"confidence\":0.99,\"target_release_seq\":99999}]}\n";
        ofs << "{\"public_release_seq\":88888,\"scope_kind\":\"FICTIONAL_WORLD\",\"confidence\":0.90,\"origin\":\"organ_hint\"}\n";
    }

    EngineConfig cfg;
    cfg.backend_name = "cpu";
    cfg.fixture_path = bin_path;
    cfg.c02_items_path = json_path;
    cfg.c02_split = "train_dev";
    cfg.c02_strip_metadata = true;
    cfg.enable_native_acquisition = false;
    cfg.organ_hints_jsonl = hints_path;
    cfg.n_tracks = 2u;
    cfg.world_step_ms = 50u;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.observer_enabled = false;
    cfg.seed = 20261223ULL;

    ContinuumEngine eng;
    std::string err;
    assert(eng.init(cfg, create_cpu_backend(), &err));
    for (uint64_t s = 0; s < 30; ++s) {
        assert(eng.step(s * 60ULL, &err));
    }
    const auto m = eng.metrics();
    assert(m.organ_hints_ingested == 2u);
    assert(m.organ_hints_rejected_leak == 2u);

    const auto rel_view = eng.relation_store().snapshot();
    assert(rel_view->records.size() == 2u);
    for (const auto& r : rel_view->records) {
        assert(r.origin_flags == 2u);
        assert(r.is_native_hypothesis == 0u);
        assert(r.public_release_seq <= 5u);
    }

    const std::string tj = eng.telemetry_json("2026-12-23T00:00:00Z");
    assert(tj.find("\"organ_hints_ingested\":2") != std::string::npos);
    assert(tj.find("\"organ_hints_rejected_leak\":2") != std::string::npos);

    std::printf("[PASS] (d) organ_hints_jsonl: ingested=%llu (origin_flags=2, is_native_hypothesis=0), rejected_leak=%llu\n",
                static_cast<unsigned long long>(m.organ_hints_ingested),
                static_cast<unsigned long long>(m.organ_hints_rejected_leak));
    eng.shutdown();
    std::remove(hints_path.c_str());
}

void test_b1_restore_fork_persistence_and_ids(const std::string& bin_path, const std::string& json_path) {
    const std::string root_dir = "/tmp/v4_test_c02_b1_ckpt";
    std::error_code ec;
    std::filesystem::remove_all(root_dir, ec);

    uint64_t parent_rel_count = 0;
    uint64_t parent_rev_count = 0;
    uint64_t parent_sources = 0;
    uint64_t parent_max_rel_epoch = 0;
    std::unordered_set<uint64_t> parent_rel_hashes;
    std::unordered_set<uint64_t> parent_rev_hashes;
    uint64_t parent_consol_steps = 0;

    // 1. Train parent with native acquisition + stripped metadata + brief silence consolidation window.
    {
        EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = bin_path;
        cfg.c02_items_path = json_path;
        cfg.c02_split = "train_dev";
        cfg.c02_strip_metadata = true;
        cfg.enable_native_acquisition = true;
        cfg.enable_silence_consolidation = true;
        cfg.silence_start_ms = 2400ULL;
        cfg.silence_end_ms = 3600ULL;
        cfg.n_tracks = 2u;
        cfg.world_step_ms = 50u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.seed = 20261251ULL;
        cfg.ckpt_out_dir = root_dir;
        cfg.ckpt_interval_ms = 60000ULL;

        ContinuumEngine eng;
        std::string err;
        assert(eng.init(cfg, create_cpu_backend(), &err));
        for (uint64_t s = 0; s < 70; ++s) {
            assert(eng.step(s * 50ULL, &err));
        }
        const auto m = eng.metrics();
        assert(m.native_acq_sources_tracked > 0);
        assert(m.native_acq_relations > 0);
        assert(m.native_acq_relations == m.native_acq_relations_attempted);
        assert(m.native_acq_revisions > 0);
        assert(m.native_acq_revisions == m.native_acq_revisions_attempted);
        parent_sources = m.native_acq_sources_tracked;
        parent_consol_steps = m.silence_consol_steps;
        assert(parent_consol_steps > 0);

        const auto rv = eng.relation_store().snapshot();
        parent_rel_count = rv->records.size();
        for (const auto& r : rv->records) {
            const uint64_t h = r.rel_id.id.ns_epoch ^ (r.rel_id.id.local_seq * 0x9E3779B97F4A7C15ULL);
            assert(parent_rel_hashes.insert(h).second && "duplicate rel_id in parent");
            if (r.rel_id.id.ns_epoch > parent_max_rel_epoch) parent_max_rel_epoch = r.rel_id.id.ns_epoch;
        }
        const auto iv = eng.revision_store().snapshot();
        parent_rev_count = eng.revision_store().size();
        for (const auto& kv : iv->by_target) {
            for (const auto& r : eng.revision_store().latest_revisions_for(kv.first, 64u)) {
                const uint64_t h = r.rev_id.id.ns_epoch ^ (r.rev_id.id.local_seq * 0x9E3779B97F4A7C15ULL);
                assert(parent_rev_hashes.insert(h).second && "duplicate rev_id in parent");
            }
        }
        assert(eng.save_checkpoint(200000ULL, /*force=*/true, &err));
        eng.shutdown();
    }

    // Verify raw V4C2 schema v4 checkpoint payload contains non-empty native_acq & silence_consol blobs.
    {
        CheckpointConfig ccfg;
        ccfg.dir = root_dir;
        CheckpointStore cs(ccfg);
        auto rr = cs.restore(205000ULL);
        assert(rr.ok);
        assert(rr.payload.schema_version == 4u);
        assert(!rr.payload.native_acq_state.empty());
        assert(!rr.payload.silence_consol_state.empty());
    }

    // 2. Restore two distinct siblings onto holdout_scope (flip 0 vs flip 1) and verify zero ID collisions,
    //    source-state continuity, and exact admitted == store delta.
    auto run_sibling = [&](uint8_t flip_arm, uint64_t seed_off) -> std::pair<uint64_t, uint64_t> {
        EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = bin_path;
        cfg.c02_items_path = json_path;
        cfg.c02_split = "holdout_scope";
        cfg.c02_strip_metadata = true;
        cfg.c02_flip_source_reliability = flip_arm;
        cfg.enable_native_acquisition = true;
        cfg.n_tracks = 2u;
        cfg.world_step_ms = 50u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.seed = 20261251ULL + seed_off;
        cfg.ckpt_in_dir = root_dir;

        ContinuumEngine eng;
        std::string err;
        assert(eng.init(cfg, create_cpu_backend(), &err));
        const auto m0 = eng.metrics();
        assert(m0.restore_transition_applied);
        assert(m0.native_acq_sources_tracked == parent_sources);

        for (uint64_t s = 0; s < 50; ++s) {
            assert(eng.step(s * 60ULL, &err));
        }
        const auto m = eng.metrics();
        assert(m.native_acq_relations_attempted == m.native_acq_relations);
        assert(m.native_acq_revisions_attempted == m.native_acq_revisions);

        const auto rv = eng.relation_store().snapshot();
        const auto iv = eng.revision_store().snapshot();
        const uint64_t rel_delta = rv->records.size() - parent_rel_count;
        const uint64_t rev_delta = eng.revision_store().size() - parent_rev_count;
        assert(rel_delta == m.native_acq_relations);
        assert(rev_delta == m.native_acq_revisions);

        // Verify ALL new post-restore IDs are collision-free and carry a fresh ns_epoch.
        std::unordered_set<uint64_t> seen_rel, seen_rev;
        uint64_t fresh_rel = 0, fresh_rev = 0;
        for (const auto& r : rv->records) {
            const uint64_t h = r.rel_id.id.ns_epoch ^ (r.rel_id.id.local_seq * 0x9E3779B97F4A7C15ULL);
            assert(seen_rel.insert(h).second && "duplicate rel_id after restore");
            if (parent_rel_hashes.count(h) == 0) {
                assert(r.rel_id.id.ns_epoch > parent_max_rel_epoch);
                ++fresh_rel;
            }
        }
        for (const auto& kv : iv->by_target) {
            for (const auto& r : eng.revision_store().latest_revisions_for(kv.first, 64u)) {
                const uint64_t h = r.rev_id.id.ns_epoch ^ (r.rev_id.id.local_seq * 0x9E3779B97F4A7C15ULL);
                assert(seen_rev.insert(h).second && "duplicate rev_id after restore");
                if (parent_rev_hashes.count(h) == 0) {
                    assert(r.rev_id.id.ns_epoch > parent_max_rel_epoch);
                    ++fresh_rev;
                }
            }
        }
        assert(fresh_rel == rel_delta);
        assert(fresh_rev == rev_delta);
        eng.shutdown();
        return {rel_delta, rev_delta};
    };

    const auto d0 = run_sibling(0u, 1ULL);
    const auto d1 = run_sibling(1u, 2ULL);
    std::printf("[PASS] (e) B1 restore/fork schema=4: sources=%llu consol=%llu sib0(+%llu rel,+%llu rev) sib1(+%llu rel,+%llu rev) zero collisions\n",
                static_cast<unsigned long long>(parent_sources),
                static_cast<unsigned long long>(parent_consol_steps),
                static_cast<unsigned long long>(d0.first),
                static_cast<unsigned long long>(d0.second),
                static_cast<unsigned long long>(d1.first),
                static_cast<unsigned long long>(d1.second));
    std::filesystem::remove_all(root_dir, ec);
}

void test_b3_organ_hints_silence_gate(const std::string& bin_path, const std::string& json_path) {
    const std::string hints_path = "/tmp/v4_test_c02_b3_silence_hints.jsonl";
    {
        std::ofstream ofs(hints_path, std::ios::trunc);
        assert(ofs.is_open());
        ofs << "{\"public_release_seq\":0,\"scope_kind\":\"REPORTED_CLAIM\",\"confidence\":0.8,\"origin\":\"organ_hint\",\"rel_hints\":[{\"role\":\"SUPPORT\",\"confidence\":0.8,\"target_release_seq\":0}]}\n";
    }
    EngineConfig cfg;
    cfg.backend_name = "cpu";
    cfg.fixture_path = bin_path;
    cfg.c02_items_path = json_path;
    cfg.c02_split = "train_dev";
    cfg.c02_strip_metadata = true;
    cfg.enable_native_acquisition = false;
    cfg.organ_hints_jsonl = hints_path;
    cfg.silence_start_ms = 0ULL;
    cfg.silence_end_ms = 600ULL;
    cfg.world_step_ms = 50u;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.observer_enabled = false;
    cfg.seed = 20261252ULL;

    ContinuumEngine eng;
    std::string err;
    assert(eng.init(cfg, create_cpu_backend(), &err));
    // During strict silence [0, 600): hint MUST be suppressed!
    for (uint64_t s = 0; s < 10; ++s) {
        assert(eng.step(s * 50ULL, &err));
    }
    const auto msil = eng.metrics();
    assert(msil.in_silence);
    assert(msil.organ_hints_ingested == 0u);
    assert(msil.organ_hints_silence_suppressed > 0u);
    assert(eng.relation_store().snapshot()->records.empty());

    // After silence ends (>= 600ms): hint is ingested with exact admission accounting.
    for (uint64_t s = 12; s < 18; ++s) {
        assert(eng.step(s * 50ULL, &err));
    }
    const auto mpost = eng.metrics();
    assert(!mpost.in_silence);
    assert(mpost.organ_hints_ingested == 1u);
    assert(mpost.organ_hints_rels_admitted == 1u);
    assert(mpost.organ_hints_rels_attempted == 1u);
    assert(mpost.organ_hints_scopes_admitted == 1u);
    assert(eng.relation_store().snapshot()->records.size() == 1u);

    std::printf("[PASS] (f) B3 organ-hint silence gate: suppressed=%llu during silence, ingested=%llu after silence\n",
                static_cast<unsigned long long>(msil.organ_hints_silence_suppressed),
                static_cast<unsigned long long>(mpost.organ_hints_ingested));
    eng.shutdown();
    std::remove(hints_path.c_str());
}

}  // namespace

int main() {
    const std::string bin_path = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin";
    const std::string json_path = "configs/v4_world_dev_c02_items.json";

    test_strip_metadata(bin_path, json_path);
    test_flip_source_reliability(bin_path, json_path);
    test_native_acquisition(bin_path, json_path);
    test_organ_hints_jsonl(bin_path, json_path);
    test_b1_restore_fork_persistence_and_ids(bin_path, json_path);
    test_b3_organ_hints_silence_gate(bin_path, json_path);

    std::printf("ALL v4_test_c02_acquisition TESTS PASSED\n");
    return 0;
}
