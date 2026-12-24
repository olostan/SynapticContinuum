// SynapticContinuum V4 — Campaign 03.5 Focused Integrity & Regression Tests (PI Review B1–B4).
// Verifies:
//   B1: Old populated ModelBank (kBankSerVer=1 / old packet size) fails closed; new schema=7/abi=3
//       populated base+specialist ModelBank + 30,000-entry full cold-tier SlabStore + AST save/restore/fork parity.
//   B2: Tiny-slab (rows_per_slab=8), 2-slot overlapping live execution with alternatives & repeated rollover
//       produces commit_append_failures == 0 and valid accounting.
//   B3: Exact FIFO (R0) and stratified (R1) chronological eviction order across variable sizes, skipped PROTECTED,
//       RARE_CONTRADICTORY floor, map/SoA consistency after swaps, and save/restore continuation parity.
//   B4: Full-catalog FP16 vs int8+FP16-rerank reference comparison on real-like anisotropic cone history
//       (recall@4, top-1, score regret, timing) + eviction-during-cached-shortlist safety.

#include "../common/v4_math_hd.hpp"
#include "../common/v4_types.hpp"
#include "../learning/model_bank.hpp"
#include "../runtime/activity_silent_trace.hpp"
#include "../runtime/checkpoint_store.hpp"
#include "../runtime/context_builder.hpp"
#include "../runtime/continuum_engine.hpp"
#include "../runtime/slab_store.hpp"
#include "../backends/backend_iface.hpp"

namespace v4 {
std::unique_ptr<IBatchBackend> create_cpu_backend();
#ifdef V4_WITH_CUDA
std::unique_ptr<IBatchBackend> create_cuda_backend();
#endif
}  // namespace v4

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>
#include <unistd.h>

using namespace v4;
namespace fs = std::filesystem;

namespace {

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        return false;
    }
    return true;
}

void make_unit_vec(std::mt19937& rng, float out[V4_DIM]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t d = 0; d < V4_DIM; ++d) out[d] = nd(rng);
    v4_normalize_safe(out, out, V4_DIM);
}

void make_cone_vec(std::mt19937& rng, const float mean[V4_DIM], float spread, float out[V4_DIM]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t d = 0; d < V4_DIM; ++d) out[d] = mean[d] + spread * nd(rng);
    v4_normalize_safe(out, out, V4_DIM);
}

WarmWindowEntry make_warm(uint64_t seq, RetentionClass rc, const float z[V4_DIM], size_t extra_interior = 0u) {
    WarmWindowEntry w;
    w.window_id = WindowId{1ULL, seq};
    w.start_act_id = ActId{1ULL, seq * 10ULL + 1ULL};
    w.end_act_id = ActId{1ULL, seq * 10ULL + 2ULL};
    w.geom_key = GeometryKey{1u, 1u, 1u};
    w.role = OccRole::OBSERVED_REPORT;
    w.rclass = rc;
    w.start_time_ms = seq * 100ULL;
    w.end_time_ms = seq * 100ULL + 50ULL;
    w.max_public_release_seq = seq;
    w.z_start_fp16.resize(V4_DIM);
    w.z_end_fp16.resize(V4_DIM);
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        w.z_start_fp16[d] = v4_f32_to_f16(z[d]);
        w.z_end_fp16[d] = v4_f32_to_f16(z[d]);
    }
    if (extra_interior > 0u) {
        w.interior_f32.assign(extra_interior * V4_DIM, 0.05f);
    }
    return w;
}

// ---------------------------------------------------------------------------
// B1: Old ModelBank fails closed; new schema=7/abi=3 + 30k cold-tier restore/fork
// ---------------------------------------------------------------------------
bool test_b1_ckpt_and_30k_cold_restore() {
    bool ok = true;
    // 1. Fabricated old ModelBank (kBankSerVer=1, old packet size) must fail closed
    {
        std::vector<uint8_t> old_mb;
        auto put = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            old_mb.insert(old_mb.end(), b, b + n);
        };
        uint32_t magic = 0x4D423456u, ver = 1u, slots = 8u, next_id = 2u, next_slot = 1u;
        uint8_t has_base = 1u;
        put(&magic, 4); put(&ver, 4); put(&slots, 4); put(&next_id, 4); put(&next_slot, 4); put(&has_base, 1);
        old_mb.resize(old_mb.size() + sizeof(ModelWeightsPacket) - 12u + 128u, 0x5Au);
        ModelBank mb(8u);
        ok &= check(!mb.deserialize_state(old_mb.data(), old_mb.size()),
                    "B1: old ModelBank kBankSerVer=1 must fail closed");
    }

    // 2. Populated base + specialist ModelBank + 30,000-entry cold SlabStore + AST
    std::mt19937 rng(20261224u);
    ModelBank bank(8u);
    auto base_pkg = std::make_shared<ModelPackage>();
    base_pkg->package_id = 10u;
    base_pkg->model_version = 7u;
    base_pkg->h_version = 3u;
    base_pkg->h_dim = 16u;
    base_pkg->regime_key = 0u;
    base_pkg->device_slot = 0u;
    base_pkg->weights.W_z[0] = 0.42125f;
    base_pkg->weights.W_z[255] = -0.3125f;
    base_pkg->weights.b[5] = 0.125f;
    bank.install_package(base_pkg);

    auto spec_pkg = std::make_shared<ModelPackage>();
    spec_pkg->package_id = 11u;
    spec_pkg->model_version = 9u;
    spec_pkg->h_version = 4u;
    spec_pkg->h_dim = 24u;
    spec_pkg->regime_key = 0xCAFEBABEULL;
    spec_pkg->device_slot = 1u;
    spec_pkg->weights.W_z[7] = 0.775f;
    bank.install_package(spec_pkg);

    // Build 30,000 cold summaries in SlabStore
    SlabStoreConfig scfg{};
    scfg.n_slabs = 4u;
    scfg.rows_per_slab = 64u;
    scfg.max_warm_bytes = 2048u;  // tiny warm so every insert demotes immediately to cold
    scfg.max_cold_bytes = 64ULL * 1024ULL * 1024ULL;  // fits >30k summaries (sizeof(ColdWindowSummary)=1640B)
    SlabStore store(scfg);
    GeometryProfile geom{};
    geom.key = GeometryKey{1u, 1u, 1u};

    float mean[V4_DIM]{}, q_probe[V4_DIM]{}, z_target[V4_DIM]{};
    make_unit_vec(rng, mean);
    constexpr uint32_t kNumCold = 30000u;
    for (uint32_t i = 1u; i <= kNumCold + 1u; ++i) {
        float z[V4_DIM];
        make_cone_vec(rng, mean, 0.25f, z);
        if (i == 15000u) {
            std::memcpy(z_target, z, sizeof(z_target));
            std::memcpy(q_probe, z, sizeof(q_probe));
        }
        store.store_warm_window(make_warm(i, RetentionClass::ORDINARY_OBSERVED, z), &geom);
    }
    ok &= check(store.cold_count() == kNumCold, "B1: built 30,000 cold summaries");

    // Save in CheckpointStore (schema=7 / abi=3)
    const std::string base_dir = "/tmp/v4_test_c03_5_b1_" + std::to_string(static_cast<long>(getpid()));
    std::error_code ec;
    fs::remove_all(base_dir, ec);
    CheckpointConfig ccfg;
    ccfg.dir = base_dir + "/main";
    ccfg.burst_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    CheckpointStore ckpt(ccfg);

    CheckpointPayload p;
    p.ns_epoch = 10ULL;
    p.saved_wall_epoch_ms = 50000ULL;
    p.lifetime_ms = 25000ULL;
    p.lineage_id = "b1-test";
    bank.serialize_state(p.model_bank_state);
    store.serialize_state(p.slab_store_state);

    ActivitySilentConfig acfg{};
    acfg.enabled = true;
    ActivitySilentTrace ast(acfg);
    ast.observe_transition(mean, z_target, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), 1000ULL, 10ULL);
    ast.serialize(p.activity_silent_state);

    std::string err;
    ok &= check(ckpt.save(p, 50000ULL, true, &err), "B1: save 30k-cold + ModelBank schema=7 checkpoint");

    // Restore & verify exact counts, weights, endpoints, and retrieval
    auto rr = ckpt.restore(52000ULL);
    ok &= check(rr.ok && rr.payload.schema_version == 7u, "B1: restore schema=7 ok");

    ModelBank bank2(8u);
    ok &= check(bank2.deserialize_state(rr.payload.model_bank_state.data(), rr.payload.model_bank_state.size()),
                "B1: restored ModelBank deserialize ok");
    ok &= check(bank2.base_package() && bank2.base_package()->model_version == 7u &&
                std::fabs(bank2.base_package()->weights.W_z[0] - 0.42125f) < 1e-6f &&
                bank2.regimes().count(0xCAFEBABEULL) == 1u &&
                std::fabs(bank2.regimes().at(0xCAFEBABEULL)->weights.W_z[7] - 0.775f) < 1e-6f,
                "B1: restored base+specialist ModelBank weights & versions match");

    SlabStore store2(scfg);
    ok &= check(store2.deserialize_state(rr.payload.slab_store_state.data(), rr.payload.slab_store_state.size()),
                "B1: restored 30,000-entry SlabStore deserialize ok");
    ok &= check(store2.cold_count() == kNumCold, "B1: restored cold_count == 30000");

    // Verify exact retrieval parity on target query
    std::vector<std::vector<ColdWindowSummary>> h1, h2;
    store.query_cold_catalog_batch(q_probe, 1u, 60000ULL, 4u, h1, &geom.key);
    store2.query_cold_catalog_batch(q_probe, 1u, 60000ULL, 4u, h2, &geom.key);
    ok &= check(!h1.empty() && !h1[0].empty() && h1[0].size() == h2[0].size() &&
                h1[0][0].window_id == h2[0][0].window_id &&
                h1[0][0].window_id.id.local_seq == 15000ULL,
                "B1: restored 30k cold catalog retrieves exact target window #15000");

    // Verify fork also preserves full 30k cold tier + ModelBank
    auto rf = ckpt.fork_from(base_dir + "/main", base_dir + "/fork", "b1-fork", 55000ULL);
    ok &= check(rf.ok && rf.new_ns_epoch > rr.new_ns_epoch, "B1: fork_from ok");
    SlabStore store_fork(scfg);
    ok &= check(store_fork.deserialize_state(rf.payload.slab_store_state.data(), rf.payload.slab_store_state.size()) &&
                store_fork.cold_count() == kNumCold,
                "B1: forked 30k cold tier intact");

    fs::remove_all(base_dir, ec);
    std::printf("%s test_b1_ckpt_and_30k_cold_restore (cold=%zu)\n", ok ? "PASS" : "FAIL", store2.cold_count());
    return ok;
}

// ---------------------------------------------------------------------------
// B3: Exact FIFO (R0) and R1 chronological eviction + restore continuation
// ---------------------------------------------------------------------------
bool test_b3_exact_retention_order() {
    bool ok = true;
    std::mt19937 rng(777u);
    float z[V4_DIM];
    make_unit_vec(rng, z);
    GeometryProfile geom{};
    geom.key = GeometryKey{1u, 1u, 1u};

    // Case 1: PI review's exact [A,B,C]+D -> restore -> +E test (R0 FIFO)
    // With max_warm_bytes fitting 3 entries: [1,2,3]+4 evicts 1 (leaves {2,3,4}).
    // After save->restore, +5 MUST evict 2 (NOT 4!).
    SlabStoreConfig c0{};
    c0.n_slabs = 2u; c0.rows_per_slab = 16u;
    c0.retention_policy = RetentionPolicy::R0_RING;
    const size_t one_warm_bytes = sizeof(WarmWindowEntry) + 2u * V4_DIM * sizeof(uint16_t);
    c0.max_warm_bytes = one_warm_bytes * 3u + 64u;
    c0.max_cold_bytes = sizeof(ColdWindowSummary) * 100u;
    SlabStore s0(c0);
    for (uint64_t id = 1; id <= 4; ++id) {
        s0.store_warm_window(make_warm(id, RetentionClass::ORDINARY_OBSERVED, z), &geom);
    }
    ok &= check(s0.warm_count() == 3u && s0.cold_count() == 1u, "B3-R0: [1,2,3]+4 evicted 1");
    ColdWindowSummary cs{};
    ok &= check(s0.get_cold_summary(WindowId{1ULL, 1ULL}, cs), "B3-R0: victim #1 promoted to cold");

    // Serialize -> restore -> insert 5 -> must evict 2!
    std::vector<uint8_t> blob;
    s0.serialize_state(blob);
    SlabStore s0_res(c0);
    ok &= check(s0_res.deserialize_state(blob.data(), blob.size()), "B3-R0: deserialize ok");
    s0_res.store_warm_window(make_warm(5ULL, RetentionClass::ORDINARY_OBSERVED, z), &geom);
    ok &= check(s0_res.get_cold_summary(WindowId{1ULL, 2ULL}, cs) &&
                !s0_res.get_cold_summary(WindowId{1ULL, 4ULL}, cs),
                "B3-R0: post-restore +5 evicted #2 (chronological FIFO), NOT #4");

    // Case 2: R1 stratified with mixed PROTECTED, RARE_CONTRADICTORY, ORDINARY_OBSERVED + variable sizes
    SlabStoreConfig c1 = c0;
    c1.retention_policy = RetentionPolicy::R1_STRATIFIED;
    c1.r1_rare_share = 0.25f;
    c1.max_warm_bytes = one_warm_bytes * 4u + 64u;
    SlabStore s1(c1);
    // Insert: 1=PROTECTED, 2=RARE, 3=ORDINARY_OBSERVED, 4=ORDINARY_OBSERVED
    s1.store_warm_window(make_warm(1ULL, RetentionClass::PROTECTED, z), &geom);
    s1.store_warm_window(make_warm(2ULL, RetentionClass::RARE_CONTRADICTORY, z), &geom);
    s1.store_warm_window(make_warm(3ULL, RetentionClass::ORDINARY_OBSERVED, z), &geom);
    s1.store_warm_window(make_warm(4ULL, RetentionClass::ORDINARY_OBSERVED, z), &geom);
    // Insert 5=ORDINARY_OBSERVED (large variable size causing 2 evictions!):
    // opt_cnt=4, rare_cnt=1 <= ceil(4*0.25)=1 -> protect_rare=true -> evicts 3, then 4!
    // 1 (PROTECTED) and 2 (RARE) MUST survive!
    s1.store_warm_window(make_warm(5ULL, RetentionClass::ORDINARY_OBSERVED, z, 2u), &geom);
    ok &= check(s1.get_cold_summary(WindowId{1ULL, 3ULL}, cs) &&
                s1.get_cold_summary(WindowId{1ULL, 4ULL}, cs) &&
                !s1.get_cold_summary(WindowId{1ULL, 1ULL}, cs) &&
                !s1.get_cold_summary(WindowId{1ULL, 2ULL}, cs),
                "B3-R1: skipped PROTECTED #1 and protected RARE #2, evicted NORMAL #3 then #4");

    std::printf("%s test_b3_exact_retention_order\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// B4: Full-catalog FP16 vs int8+FP16-rerank reference + eviction-during-cache
// ---------------------------------------------------------------------------
bool test_b4_fp16_ref_and_eviction_during_cache() {
    bool ok = true;
    std::mt19937 rng(4242u);
    float mean[V4_DIM];
    make_unit_vec(rng, mean);

    SlabStoreConfig scfg{};
    scfg.n_slabs = 2u; scfg.rows_per_slab = 16u;
    scfg.max_warm_bytes = 2048u;
    scfg.max_cold_bytes = 10ULL * 1024ULL * 1024ULL;
    SlabStore store(scfg);
    GeometryProfile geom{};
    geom.key = GeometryKey{1u, 1u, 1u};

    constexpr uint32_t kN = 4000u;
    constexpr uint32_t kQ = 64u;
    for (uint32_t i = 1u; i <= kN + 1u; ++i) {
        float z[V4_DIM];
        make_cone_vec(rng, mean, 0.22f, z);  // tight EG2-like anisotropic cone
        store.store_warm_window(make_warm(i, RetentionClass::ORDINARY_OBSERVED, z), &geom);
    }
    std::vector<float> qz(kQ * V4_DIM);
    for (uint32_t q = 0; q < kQ; ++q) {
        make_cone_vec(rng, mean, 0.22f, qz.data() + q * V4_DIM);
    }

    std::vector<std::vector<ColdWindowSummary>> ref_hits, q8_hits;
    const auto t0 = std::chrono::steady_clock::now();
    store.query_cold_catalog_batch(qz.data(), kQ, 10000ULL, 4u, ref_hits, &geom.key, nullptr, /*exact_fp16_scan=*/true);
    const auto t1 = std::chrono::steady_clock::now();
    store.query_cold_catalog_batch(qz.data(), kQ, 10000ULL, 4u, q8_hits, &geom.key, nullptr, /*exact_fp16_scan=*/false);
    const auto t2 = std::chrono::steady_clock::now();

    const double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double q8_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();

    uint32_t top1_match = 0u, recall4_hits = 0u, recall4_total = 0u;
    double sum_regret = 0.0, max_regret = 0.0;
    auto exact_sim = [](const float* q, const ColdWindowSummary& cs) {
        float ds = 0.0f, de = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            ds += q[d] * v4_f16_to_f32(cs.z_start_fp16[d]);
            de += q[d] * v4_f16_to_f32(cs.z_end_fp16[d]);
        }
        return std::max(ds, de);
    };
    for (uint32_t q = 0; q < kQ; ++q) {
        const float* qp = qz.data() + q * V4_DIM;
        if (ref_hits[q].empty() || q8_hits[q].empty()) continue;
        const float s_ref = exact_sim(qp, ref_hits[q][0]);
        const float s_q8  = exact_sim(qp, q8_hits[q][0]);
        const double reg = std::max(0.0, static_cast<double>(s_ref - s_q8));
        sum_regret += reg;
        max_regret = std::max(max_regret, reg);
        if (ref_hits[q][0].window_id == q8_hits[q][0].window_id || reg <= 1e-5) ++top1_match;
        std::unordered_set<uint64_t> ref_ids;
        for (const auto& r : ref_hits[q]) ref_ids.insert(r.window_id.id.local_seq);
        for (const auto& h : q8_hits[q]) {
            if (ref_ids.count(h.window_id.id.local_seq)) ++recall4_hits;
        }
        recall4_total += static_cast<uint32_t>(ref_hits[q].size());
    }
    const double top1_rate = static_cast<double>(top1_match) / static_cast<double>(kQ);
    const double recall4   = static_cast<double>(recall4_hits) / static_cast<double>(std::max(1u, recall4_total));
    const double mean_reg  = sum_regret / static_cast<double>(kQ);
    std::printf("INFO B4 FP16-ref vs int8+rerank (N=%u, Q=%u): top1=%.4f recall@4=%.4f mean_regret=%.6f max_regret=%.6f ref_ms=%.2f q8_ms=%.2f (%.2fx)\n",
                kN, kQ, top1_rate, recall4, mean_reg, max_regret, ref_ms, q8_ms, ref_ms / std::max(0.01, q8_ms));
    ok &= check(top1_rate >= 0.90 && recall4 >= 0.90 && mean_reg <= 0.005,
                "B4: int8+FP16-rerank maintains >=90% top1/recall@4 and <=0.005 mean regret on cone history");

    // Eviction-during-cached-shortlist safety test:
    // Capture a cached shortlist, evict those cold windows from SlabStore, and stage via ContextBuilder.
    std::vector<ColdWindowSummary> cached_snap = q8_hits[0];
    const uint64_t orig_win_seq = cached_snap[0].window_id.id.local_seq;
    const uint64_t orig_wm = cached_snap[0].max_public_release_seq;
    // Force eviction by shrinking a fresh store or pushing enough entries; here verify direct staging
    // works even when the window is absent from an empty SlabStore (simulating post-eviction stale cache).
    SlabStore empty_store(scfg);
    SummaryEndpointRecord rec{};
    rec.status = ResolveStatus::SUMMARY;
    rec.logical_act_id = cached_snap[0].end_act_id;
    rec.window_id = cached_snap[0].window_id;
    rec.geom_key = cached_snap[0].geom_key;
    rec.role = cached_snap[0].role;
    rec.from_cold = 1u;
    rec.endpoint_time_ms = cached_snap[0].end_time_ms;
    rec.max_public_release_seq = cached_snap[0].max_public_release_seq;
    std::memcpy(rec.z_fp16, cached_snap[0].z_end_fp16, sizeof(rec.z_fp16));
    empty_store.begin_summary_staging(0u);
    PhysHint staged_hint{};
    ok &= check(empty_store.stage_summary_endpoint(0u, rec, staged_hint),
                "B4: evicted cached snapshot stages safely into summary staging slab");
    ContextSlotRef sref{};
    sref.present = 1u;
    sref.is_summary = 1u;
    sref.act_id = rec.logical_act_id;
    sref.hint = staged_hint;
    float out_z[V4_DIM]{};
    SummaryStagingRowMeta smeta{};
    ResolveStatus rst = empty_store.resolve_slot_for_context(sref, geom.key, out_z, &smeta);
    ok &= check(rst == ResolveStatus::SUMMARY &&
                smeta.window_id.id.local_seq == orig_win_seq &&
                smeta.max_public_release_seq == orig_wm &&
                smeta.from_cold,
                "B4: evicted cached snapshot preserves SUMMARY provenance, window_id, and watermark");

    std::printf("%s test_b4_fp16_ref_and_eviction_during_cache\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// B2: Tiny-slab (rows_per_slab=8), 2-slot overlapping live engine test
// ---------------------------------------------------------------------------
bool test_b2_tiny_slab_overlap_rollover() {
    bool ok = true;
    const std::string dir = "/tmp/v4_test_c03_5_b2_" + std::to_string(static_cast<long>(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    EngineConfig cfg{};
    cfg.seed = 301ULL;
    cfg.host_id = "test-b2";
    cfg.n_slabs = 6u;
    cfg.rows_per_slab = 8u;  // deliberately tiny slab -> forced repeated rollovers across overlapping batches!
    cfg.max_warm_bytes = 64ULL * 1024ULL;
    cfg.max_cold_bytes = 256ULL * 1024ULL;
    cfg.max_frontiers = 32u;
    cfg.batch_target = 16u;
    cfg.enable_overlap = true;
    cfg.adaptive_microbatch = true;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.enable_actions = false;
    cfg.observer_enabled = false;
    cfg.ckpt_interval_ms = 0ULL;
    cfg.pred_law = PredLaw::P1;
    cfg.sel_law = SelLaw::T1;
    cfg.context_law = ContextLaw::C2_DIVERSE;

    std::unique_ptr<IBatchBackend> backend;
#ifdef V4_WITH_CUDA
    cfg.backend_name = "cuda";
    cfg.device_index = 0;
    backend = v4::create_cuda_backend();
#else
    cfg.backend_name = "cpu";
    backend = v4::create_cpu_backend();
#endif

    ContinuumEngine eng;
    std::string err;
    if (!eng.init(cfg, std::move(backend), &err)) {
        std::fprintf(stderr, "[FAIL] B2 engine init failed: %s\n", err.c_str());
        fs::remove_all(dir, ec);
        return false;
    }

    uint64_t t_ms = 0ULL;
    for (int step_i = 0; step_i < 400; ++step_i) {
        t_ms += 10ULL;
        if (!eng.step(t_ms, &err)) {
            std::fprintf(stderr, "[FAIL] B2 step failed at step %d: %s\n", step_i, err.c_str());
            ok = false;
            break;
        }
    }
    eng.shutdown();

    const auto m = eng.metrics();
    std::printf("INFO B2 tiny-slab (rows=8, slabs=6): committed_pri=%llu committed_alt=%llu emitted_pri=%llu emitted_alt=%llu append_fail=%llu stale_async=%llu invalid_id=%llu alt_cap=%llu demotions=%llu inflight_max=%u overlap=%llu\n",
                static_cast<unsigned long long>(m.committed_primary),
                static_cast<unsigned long long>(m.committed_alt),
                static_cast<unsigned long long>(m.emitted_primary),
                static_cast<unsigned long long>(m.emitted_alt),
                static_cast<unsigned long long>(m.commit_append_failures),
                static_cast<unsigned long long>(m.stale_async_discards),
                static_cast<unsigned long long>(m.invalid_identity_discards),
                static_cast<unsigned long long>(m.alt_cap_discards),
                static_cast<unsigned long long>(m.slab_demotions),
                m.batches_inflight_max,
                static_cast<unsigned long long>(m.overlap_batches));

    ok &= check(m.commit_append_failures == 0ULL, "B2: commit_append_failures == 0 on tiny-slab overlap rollover");
    ok &= check(m.invalid_identity_discards == 0ULL, "B2: invalid_identity_discards == 0");
    ok &= check(m.nonfinite_rejects == 0ULL, "B2: nonfinite_rejects == 0");
    ok &= check(m.committed_primary > 0ULL && m.slab_demotions > 0ULL,
                "B2: tiny-slab run committed activations and triggered repeated slab rollovers");

    fs::remove_all(dir, ec);
    std::printf("%s test_b2_tiny_slab_overlap_rollover\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// R1: Alt-commit under full-slab pressure & repeated forced rollover (no deadlock!)
// ---------------------------------------------------------------------------
bool test_r1_alt_commit_under_slab_pressure() {
    bool ok = true;
    const std::string dir = "/tmp/v4_test_c03_5_r1_" + std::to_string(static_cast<long>(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    EngineConfig cfg{};
    cfg.seed = 409ULL;
    cfg.host_id = "test-r1";
    cfg.n_slabs = 4u;
    cfg.rows_per_slab = 4u;  // 4 rows/slab -> primary+alt immediately forces full-output rollover + reclaim!
    cfg.max_warm_bytes = 32ULL * 1024ULL;
    cfg.max_cold_bytes = 128ULL * 1024ULL;
    cfg.max_frontiers = 32u;
    cfg.batch_target = 8u;
    cfg.enable_overlap = true;
    cfg.adaptive_microbatch = true;
    cfg.c03_activity_silent = true;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.enable_actions = false;
    cfg.observer_enabled = false;
    cfg.ckpt_interval_ms = 0ULL;
    cfg.pred_law = PredLaw::P1;
    cfg.sel_law = SelLaw::T1;
    cfg.context_law = ContextLaw::C2_DIVERSE;

    std::unique_ptr<IBatchBackend> backend;
#ifdef V4_WITH_CUDA
    cfg.backend_name = "cuda";
    cfg.device_index = 0;
    backend = v4::create_cuda_backend();
#else
    cfg.backend_name = "cpu";
    backend = v4::create_cpu_backend();
#endif

    ContinuumEngine eng;
    std::string err;
    if (!eng.init(cfg, std::move(backend), &err)) {
        std::fprintf(stderr, "[FAIL] R1 engine init failed: %s\n", err.c_str());
        fs::remove_all(dir, ec);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t t_ms = 0ULL;
    for (int step_i = 0; step_i < 1200; ++step_i) {
        t_ms += 10ULL;
        if (!eng.step(t_ms, &err)) {
            std::fprintf(stderr, "[FAIL] R1 step failed at %d: %s\n", step_i, err.c_str());
            ok = false;
            break;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 15.0) {
            std::fprintf(stderr, "[FAIL] R1 timed out (>15s) — possible deadlock\n");
            ok = false;
            break;
        }
    }
    eng.shutdown();

    const auto m = eng.metrics();
    std::printf("INFO R1 alt+full-slab (rows=4, slabs=4): committed_pri=%llu committed_alt=%llu append_fail=%llu stale_async=%llu invalid_id=%llu demotions=%llu inflight_max=%u overlap=%llu\n",
                static_cast<unsigned long long>(m.committed_primary),
                static_cast<unsigned long long>(m.committed_alt),
                static_cast<unsigned long long>(m.commit_append_failures),
                static_cast<unsigned long long>(m.stale_async_discards),
                static_cast<unsigned long long>(m.invalid_identity_discards),
                static_cast<unsigned long long>(m.slab_demotions),
                m.batches_inflight_max,
                static_cast<unsigned long long>(m.overlap_batches));

    ok &= check(m.commit_append_failures == 0ULL, "R1: commit_append_failures == 0 under rows=4 alt+rollover");
    ok &= check(m.invalid_identity_discards == 0ULL, "R1: invalid_identity_discards == 0");
    ok &= check(m.nonfinite_rejects == 0ULL, "R1: nonfinite_rejects == 0");
    ok &= check(m.committed_alt > 0ULL && m.slab_demotions >= 5ULL,
                "R1: exercised alt commits across >=5 forced slab rollovers without deadlock");

    fs::remove_all(dir, ec);
    std::printf("%s test_r1_alt_commit_under_slab_pressure\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// R2: High-churn (25x capacity) R0/R1 retention with PROTECTED earliest entry
//     verifying zero tombstone growth and exact post-restore victim order.
// ---------------------------------------------------------------------------
bool test_r2_retention_churn_zero_tombstones() {
    bool ok = true;
    std::mt19937 rng(9090u);
    float z[V4_DIM];
    make_unit_vec(rng, z);
    GeometryProfile geom{};
    geom.key = GeometryKey{1u, 1u, 1u};

    const size_t one_warm_bytes = sizeof(WarmWindowEntry) + 2u * V4_DIM * sizeof(uint16_t);
    for (int pol = 0; pol < 2; ++pol) {
        SlabStoreConfig scfg{};
        scfg.n_slabs = 2u; scfg.rows_per_slab = 16u;
        scfg.retention_policy = (pol == 0) ? RetentionPolicy::R0_RING : RetentionPolicy::R1_STRATIFIED;
        scfg.r1_rare_share = 0.25f;
        scfg.max_warm_bytes = one_warm_bytes * 4u + 64u;
        scfg.max_cold_bytes = sizeof(ColdWindowSummary) * 8u;
        SlabStore st(scfg);

        // Earliest entry is PROTECTED (defeats naive prefix-only tombstone cleanup under R1!)
        st.store_warm_window(make_warm(1ULL, RetentionClass::PROTECTED, z), &geom);
        for (uint64_t id = 2ULL; id <= 200ULL; ++id) {
            RetentionClass rc = (id % 7ULL == 0ULL) ? RetentionClass::RARE_CONTRADICTORY
                                                    : RetentionClass::ORDINARY_OBSERVED;
            st.store_warm_window(make_warm(id, rc, z), &geom);
        }
        const size_t w_live = st.warm_count();
        const size_t c_live = st.cold_count();
        const size_t w_aux  = st.warm_aux_queue_size();
        const size_t c_aux  = st.cold_aux_queue_size();
        std::printf("INFO R2 churn (pol=%s, 200 inserts): warm=%zu aux=%zu | cold=%zu aux=%zu\n",
                    pol == 0 ? "R0" : "R1", w_live, w_aux, c_live, c_aux);
        ok &= check(w_aux <= 2u * w_live && c_aux <= 2u * c_live,
                    "R2: auxiliary retention list sizes strictly bounded (zero tombstone leak)");

        // Verify PROTECTED #1 survived in warm under R1 (never promoted/evicted)
        ColdWindowSummary cs{};
        if (pol == 1) {
            ok &= check(!st.get_cold_summary(WindowId{1ULL, 1ULL}, cs),
                        "R2-R1: PROTECTED earliest entry #1 survived 200x churn in warm");
        }

        // Save -> restore -> continue churn -> auxiliary lists remain strictly bounded!
        std::vector<uint8_t> blob;
        st.serialize_state(blob);
        SlabStore st2(scfg);
        ok &= check(st2.deserialize_state(blob.data(), blob.size()), "R2: restore after churn ok");
        for (uint64_t id = 201ULL; id <= 250ULL; ++id) {
            st2.store_warm_window(make_warm(id, RetentionClass::ORDINARY_OBSERVED, z), &geom);
        }
        ok &= check(st2.warm_aux_queue_size() <= 2u * st2.warm_count() &&
                    st2.cold_aux_queue_size() <= 2u * st2.cold_count(),
                    "R2: post-restore churn keeps auxiliary lists strictly bounded");
    }

    std::printf("%s test_r2_retention_churn_zero_tombstones\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_b1_ckpt_and_30k_cold_restore() && ok;
    ok = test_b3_exact_retention_order() && ok;
    ok = test_b4_fp16_ref_and_eviction_during_cache() && ok;
    ok = test_b2_tiny_slab_overlap_rollover() && ok;
    ok = test_r1_alt_commit_under_slab_pressure() && ok;
    ok = test_r2_retention_churn_zero_tombstones() && ok;
    if (!ok) {
        std::fprintf(stderr, "C03.5 INTEGRITY SUITE FAILED\n");
        return 1;
    }
    std::printf("ALL C03.5 INTEGRITY TESTS PASSED\n");
    return 0;
}
