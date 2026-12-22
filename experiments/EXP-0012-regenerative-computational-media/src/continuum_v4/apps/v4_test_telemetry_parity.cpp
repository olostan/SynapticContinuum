#include "../backends/backend_iface.hpp"
#include "../runtime/checkpoint_store.hpp"
#include "../runtime/continuum_engine.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace v4 {
std::unique_ptr<IBatchBackend> create_cpu_backend();

struct ContinuumEngineTestPeer {
    static void test_finalize_commit_accounting() {
        ContinuumEngine eng;
        eng.cfg_.n_slabs = 4;
        eng.cfg_.rows_per_slab = 64;
        eng.cfg_.max_frontiers = 4;  // tight cap to exercise alt_cap_discards
        eng.cfg_.observer_enabled = false;
        eng.cfg_.enable_a1 = false;
        eng.cfg_.enable_a2 = false;
        eng.cfg_.enable_a3 = false;
        eng.cfg_.enable_d1 = false;
        eng.geom_.key.space_id = 1u;

        eng.backend_ = create_cpu_backend();
        BackendInitConfig bcfg;
        bcfg.n_slabs = 4;
        bcfg.rows_per_slab = 64;
        bcfg.lease_cap_bytes = 64ULL * 1024ULL * 1024ULL;
        std::string err;
        assert(eng.backend_->init(bcfg, &err));

        SlabStoreConfig scfg;
        scfg.n_slabs = 4;
        scfg.rows_per_slab = 64;
        scfg.initial_ns_epoch = 1ULL;
        eng.slab_store_ = std::make_unique<SlabStore>(scfg);
        eng.slab_synced_len_.assign(4, 0u);
        eng.traj_hist_ = std::make_unique<TrajectoryHistoryTable>();
        eng.assoc_store_ = std::make_unique<AssociationStore>(AssociationConfig{});
        eng.a3_store_ = std::make_unique<A3BridgeStore>(A3BridgeConfig{false});
        RendezvousConfig rcfg;
        rcfg.enabled = false;
        eng.rdv_index_ = std::make_unique<RendezvousIndex>(rcfg);
        eng.mod_ctrl_ = std::make_unique<ModulationController>(ModControllerConfig{});
        eng.model_bank_ = std::make_unique<ModelBank>(2u);

        const uint32_t out_slab = eng.slab_store_->allocate_writing_slab(100ULL);
        assert(out_slab != V4_NO_SLOT);

        auto make_valid_frontier = [&](uint64_t tseq, uint64_t aseq) {
            FrontierDesc fd{};
            fd.traj_id = TrajId{LogicalId{1ULL, tseq}};
            fd.head_act_id = ActId{LogicalId{1ULL, aseq}};
            fd.group_id = GroupId{LogicalId{1ULL, 100ULL}};
            fd.status = FrontierStatus::READY;
            fd.last_role = OccRole::IMAGINED;
            return fd;
        };

        auto make_out = [&](uint64_t pseq, bool emit_alt, uint64_t aseq) {
            BatchOutputItem bo{};
            bo.emitted_primary = 1u;
            bo.primary_act_id = ActId{LogicalId{1ULL, pseq}};
            bo.primary_z_fp32[0] = 1.0f;
            bo.emitted_alt = emit_alt ? 1u : 0u;
            bo.alt_act_id = ActId{LogicalId{1ULL, aseq}};
            bo.alt_z_fp32[1] = 1.0f;
            bo.new_status = FrontierStatus::DELAYED;
            bo.local_steps_after = 1u;
            bo.next_due_ms = 200ULL;
            return bo;
        };

        // Case A: shadow_only batch must NOT publish or increment committed_occurrences.
        {
            ContinuumEngine::InFlightBatch fb{};
            fb.active = true;
            fb.desc.shadow_only = 1u;
            fb.desc.ready_count = 1u;
            fb.out_slab_id = out_slab;
            fb.stats.useful_candidates = 1u;
            fb.stats.committed_occurrences = 1u;
            PreparedContextItem it{};
            it.frontier = make_valid_frontier(1ULL, 10ULL);
            fb.items.push_back(it);
            fb.wms.emplace_back();
            fb.recipes.emplace_back();
            fb.ctx_sigs.push_back(1ULL);
            fb.outs.push_back(make_out(11ULL, false, 0ULL));

            eng.finalize_inflight_batch(fb, 100ULL, &err);
            assert(eng.metrics_.backend_emitted_candidates == 1ULL);
            assert(eng.metrics_.shadow_batches_skipped == 1ULL);
            assert(eng.metrics_.committed_occurrences == 0ULL);
            assert(eng.metrics_.imagined_emitted == 0ULL);
            std::printf("[PASS] engine_shadow_batch_no_commit backend_emitted=1 shadow_skipped=1 committed=0\n");
        }

        // Case B: mixed batch exercising invalid identity, stale async guard, valid primary+alt, and alt cap.
        // Live frontiers start at 3 (stale, valid1, valid2), max_frontiers=4 -> valid1's alt takes slot 4, valid2's alt hits cap!
        {
            const FrontierDesc f_stale_live = make_valid_frontier(2ULL, 200ULL);  // head already advanced to 200!
            const FrontierDesc f_stale_sub  = make_valid_frontier(2ULL, 20ULL);   // submitted with obsolete head 20!
            const FrontierDesc f_valid1     = make_valid_frontier(3ULL, 30ULL);
            const FrontierDesc f_valid2     = make_valid_frontier(4ULL, 40ULL);
            eng.frontiers_.push_back(f_stale_live);
            eng.frontiers_.push_back(f_valid1);
            eng.frontiers_.push_back(f_valid2);

            ContinuumEngine::InFlightBatch fb{};
            fb.active = true;
            fb.desc.shadow_only = 0u;
            fb.desc.ready_count = 4u;
            fb.out_slab_id = out_slab;
            // 1 (invalid) + 1 (stale) + 2 (valid1 prim+alt) + 2 (valid2 prim+alt) = 6 backend-emitted candidates
            fb.stats.useful_candidates = 6u;
            fb.stats.committed_occurrences = 6u;

            // item 0: invalid identity
            PreparedContextItem it0{};
            fb.items.push_back(it0);
            fb.outs.push_back(make_out(100ULL, false, 0ULL));
            // item 1: obsolete async head guard
            PreparedContextItem it1{};
            it1.frontier = f_stale_sub;
            fb.items.push_back(it1);
            fb.outs.push_back(make_out(101ULL, false, 0ULL));
            // item 2: valid primary + alt (commits both -> active frontiers becomes 4)
            PreparedContextItem it2{};
            it2.frontier = f_valid1;
            fb.items.push_back(it2);
            fb.outs.push_back(make_out(102ULL, true, 103ULL));
            // item 3: valid primary + alt (primary commits, alt hits max_frontiers=4 cap)
            PreparedContextItem it3{};
            it3.frontier = f_valid2;
            fb.items.push_back(it3);
            fb.outs.push_back(make_out(104ULL, true, 105ULL));

            fb.wms.resize(4);
            fb.recipes.resize(4);
            fb.ctx_sigs.resize(4, 2ULL);

            eng.finalize_inflight_batch(fb, 200ULL, &err);
            assert(eng.metrics_.backend_emitted_candidates == 7ULL);  // 1 (shadow) + 6 (mixed)
            assert(eng.metrics_.invalid_identity_discards == 1ULL);
            assert(eng.metrics_.stale_async_discards == 1ULL);
            assert(eng.metrics_.alt_cap_discards == 1ULL);
            assert(eng.metrics_.commit_append_failures == 0ULL);
            assert(eng.metrics_.imagined_emitted == 2ULL);
            assert(eng.metrics_.alt_emitted == 1ULL);
            assert(eng.metrics_.committed_occurrences == 3ULL);
            assert(eng.metrics_.committed_occurrences == eng.metrics_.imagined_emitted + eng.metrics_.alt_emitted);
            std::printf("[PASS] engine_mixed_batch_accounting backend_emitted=7 committed=3 (imag=2 alt=1) invalid=1 stale=1 alt_cap=1\n");
        }

        // Case C: host SlabStore::append_occurrence failure (invalid out_slab_id) increments commit_append_failures only.
        {
            const FrontierDesc f_fail = make_valid_frontier(5ULL, 50ULL);
            eng.frontiers_.push_back(f_fail);

            ContinuumEngine::InFlightBatch fb{};
            fb.active = true;
            fb.desc.shadow_only = 0u;
            fb.desc.ready_count = 1u;
            fb.out_slab_id = V4_NO_SLOT;  // forces append_occurrence failure
            fb.stats.useful_candidates = 1u;
            fb.stats.committed_occurrences = 1u;
            PreparedContextItem it{};
            it.frontier = f_fail;
            fb.items.push_back(it);
            fb.wms.emplace_back();
            fb.recipes.emplace_back();
            fb.ctx_sigs.push_back(3ULL);
            fb.outs.push_back(make_out(106ULL, false, 0ULL));

            eng.finalize_inflight_batch(fb, 300ULL, &err);
            assert(eng.metrics_.backend_emitted_candidates == 8ULL);
            assert(eng.metrics_.commit_append_failures == 1ULL);
            assert(eng.metrics_.committed_occurrences == 3ULL);
            assert(eng.metrics_.committed_occurrences == eng.metrics_.imagined_emitted + eng.metrics_.alt_emitted);
            std::printf("[PASS] engine_append_failure_accounting backend_emitted=8 committed=3 append_fail=1\n");
        }

        // Verify telemetry JSON exposes the separated fields honestly.
        const std::string tj = eng.telemetry_json("2026-12-22T00:00:00Z");
        assert(tj.find("\"backend_emitted_candidates\":8") != std::string::npos);
        assert(tj.find("\"committed_occurrences\":3") != std::string::npos);
        assert(tj.find("\"invalid_identity_discards\":1") != std::string::npos);
        assert(tj.find("\"stale_async_discards\":1") != std::string::npos);
        assert(tj.find("\"commit_append_failures\":1") != std::string::npos);
        assert(tj.find("\"alt_cap_discards\":1") != std::string::npos);
        assert(tj.find("\"shadow_batches_skipped\":1") != std::string::npos);
        std::printf("[PASS] telemetry_json_separated_commit_counters\n");

        eng.backend_->shutdown();
    }
};
}  // namespace v4

int main() {
    using namespace v4;

    // 1. CPU committed_occurrences parity with CUDA/Metal (even when output_slab_id == V4_NO_SLOT).
    auto be = create_cpu_backend();
    BackendInitConfig bcfg;
    bcfg.n_slabs = 2;
    bcfg.rows_per_slab = 16;
    bcfg.lease_cap_bytes = 64ULL * 1024ULL * 1024ULL;
    std::string err;
    assert(be->init(bcfg, &err));

    std::vector<ActId> ids(16);
    std::vector<uint16_t> vecs(16 * V4_DIM, v4_f32_to_f16(0.0625f));
    ids[0] = ActId{1, 1};
    assert(be->upload_slab_meta_and_rows(0, 1, 1, 0, 1, ids.data(), vecs.data(), &err));

    PreparedContextItem item{};
    item.frontier.head_act_id = ActId{1, 1};
    item.frontier.head_hint.slab_id = 0;
    item.frontier.head_hint.row_idx = 0;
    item.frontier.head_hint.expected_gen = 1;
    item.frontier.head_hint.flags = 1;
    item.frontier.status = FrontierStatus::READY;
    item.horizon_ms = 1000.0f;
    item.horizon_known = 1;
    item.has_recent_disp = 1;
    item.recent_dt_ms = 1000.0f;
    item.recent_disp[0] = 0.2f;

    SlabReadLease lease{};
    lease.slab_id = 0;
    lease.epoch_gen = 1;
    lease.lease_id = 1;
    lease.ref_count = 1;
    lease.flags = 1;
    PreparedWorkQueueDescriptor desc{};
    desc.batch_id = 1;
    desc.ready_count = 1;
    desc.output_slab_id = V4_NO_SLOT;  // Host SlabStore commit path used by ContinuumEngine
    desc.shadow_only = 0;
    desc.pred_law = PredLaw::P0;
    desc.sel_law = SelLaw::T1;

    BatchOutputItem out{};
    BatchProfileStats stats{};
    AsyncBatchHandle h{};
    assert(be->submit_batch_async(desc, &item, &lease, 1, h, &err));
    assert(be->wait_batch_async(h, &out, &stats, &err));
    std::printf("debug: emitted=%u stale=%u nonfin=%u\n", out.emitted_primary, out.stale_hint_misses, out.nonfinite_rejected);
    assert(out.emitted_primary == 1u);
    assert(stats.committed_occurrences == 1u);
    std::printf("[PASS] cpu_committed_occurrences_host_slab_parity committed=%u\n", stats.committed_occurrences);

    // Shadow-only batch must report committed_occurrences == 0.
    desc.batch_id = 2;
    desc.shadow_only = 1;
    stats = BatchProfileStats{};
    assert(be->submit_batch_async(desc, &item, &lease, 1, h, &err));
    assert(be->wait_batch_async(h, &out, &stats, &err));
    assert(stats.committed_occurrences == 0u);
    std::printf("[PASS] cpu_committed_occurrences_shadow_zero\n");

    // 2. CheckpointStore skipped_count + last_skip_reason on budget rejection.
    auto tmp = std::filesystem::temp_directory_path() / "v4_test_ckpt_skip";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    CheckpointConfig ckcfg;
    ckcfg.dir = tmp.string();
    ckcfg.burst_cap_bytes = 128;  // guaranteed smaller than serialized payload
    CheckpointStore store(ckcfg);
    CheckpointPayload payload;
    payload.schema_version = 2u;
    payload.opaque_model_blob.assign(1024, 0xAB);
    std::string ckerr;
    bool ok = store.save(payload, 10000ULL, false, &ckerr);
    assert(!ok);
    assert(store.skipped_count() == 1ULL);
    assert(store.last_skip_reason() == "checkpoint write-credit budget exhausted");
    std::filesystem::remove_all(tmp);
    std::printf("[PASS] ckpt_store_skip_reason count=%llu reason=\"%s\"\n",
                static_cast<unsigned long long>(store.skipped_count()),
                store.last_skip_reason().c_str());

    // 3. Engine finalize_inflight_batch commit vs discard accounting.
    ContinuumEngineTestPeer::test_finalize_commit_accounting();
    return 0;
}
