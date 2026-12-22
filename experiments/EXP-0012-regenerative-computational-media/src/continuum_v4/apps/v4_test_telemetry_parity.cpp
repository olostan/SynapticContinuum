#include "../backends/backend_iface.hpp"
#include "../runtime/checkpoint_store.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace v4 {
std::unique_ptr<IBatchBackend> create_cpu_backend();
}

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
    return 0;
}
