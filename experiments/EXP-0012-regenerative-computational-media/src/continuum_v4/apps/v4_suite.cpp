// SynapticContinuum V4 — Independent Adversarial Acceptance Suite (W10, S0+S1).
// Strict ownership: apps/v4_suite.cpp (never mutates runtime/backend sources).
// CLI: v4_suite [--gate s1|all] [--backend cpu|cuda|metal] [--device N]
//               [--fixture <path>] [--json <out>]

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../runtime/association_store.hpp"
#include "../runtime/context_builder.hpp"
#include "../runtime/rendezvous_index.hpp"
#include "../runtime/slab_store.hpp"
#include "../world_organs/dev_world.hpp"
#include "../world_organs/evidence_matcher.hpp"

#if defined(V4_WITH_CPU) || defined(V4_HAVE_CPU)
#include "../backends/cpu_backend.hpp"
#define V4_SUITE_HAS_CPU 1
#endif
#if defined(V4_WITH_CUDA) || defined(V4_HAVE_CUDA)
#include "../backends/cuda_backend.hpp"
#define V4_SUITE_HAS_CUDA 1
#endif
#if defined(V4_WITH_METAL) || defined(V4_HAVE_METAL)
#include "../backends/metal_backend.hpp"
#define V4_SUITE_HAS_METAL 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace v4_suite_ext {
struct ExtTestResult {
    std::string name;
    bool        passed = false;
    std::string detail;
};
std::vector<ExtTestResult> run_s23_tests(v4::IBatchBackend& backend);
std::vector<ExtTestResult> run_s4_tests();
std::vector<ExtTestResult> run_integrated_assays_123(const std::string& backend_name,
                                                     int device_index,
                                                     const std::string& fixture_path);
std::vector<ExtTestResult> run_integrated_assays_456(const std::string& backend_name,
                                                     int device_index,
                                                     const std::string& fixture_path);
std::vector<ExtTestResult> run_p0_closure_assays(const std::string& backend_name,
                                                 int device_index,
                                                 const std::string& fixture_path);
}  // namespace v4_suite_ext

using namespace v4;

namespace {

struct SuiteArgs {
    std::string gate    = "all";
    std::string backend = "cpu";
    int         device  = 0;
    std::string fixture = "/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin";
    std::string json_out;
};

struct TestResult {
    std::string name;
    bool        passed = false;
    std::string detail;
};

static SuiteArgs parse_args(int argc, char** argv) {
    SuiteArgs a;
#if defined(__APPLE__)
    if (const char* home = std::getenv("HOME"))
        a.fixture = std::string(home) + "/v4_scratch/fixtures/v4_world_eg2.bin";
    a.backend = "metal";
#endif
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gate" && i + 1 < argc) a.gate = argv[++i];
        else if (arg == "--all") a.gate = "all";
        else if (arg == "--backend" && i + 1 < argc) a.backend = argv[++i];
        else if (arg == "--device" && i + 1 < argc) a.device = std::atoi(argv[++i]);
        else if (arg == "--fixture" && i + 1 < argc) a.fixture = argv[++i];
        else if (arg == "--json" && i + 1 < argc) a.json_out = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: v4_suite [--gate unit|s1|s23|s4|p0|integrated|all] [--backend cpu|cuda|metal] "
                        "[--device N] [--fixture path] [--json out]\n");
            std::exit(0);
        }
    }
    return a;
}

static std::unique_ptr<IBatchBackend> make_backend(const std::string& name) {
#if defined(V4_SUITE_HAS_CPU)
    if (name == "cpu") return create_cpu_backend();
#endif
#if defined(V4_SUITE_HAS_CUDA)
    if (name == "cuda") return create_cuda_backend();
#endif
#if defined(V4_SUITE_HAS_METAL)
    if (name == "metal") return create_metal_backend();
#endif
    (void)name;
    return nullptr;
}

static void make_unit_vec(uint32_t seed_idx, float out[V4_DIM]) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[seed_idx % V4_DIM] = 1.0f;
}

static void make_blend_vec(const float a[V4_DIM], const float b[V4_DIM], float alpha, float out[V4_DIM]) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        out[i] = (1.0f - alpha) * a[i] + alpha * b[i];
        n2 += out[i] * out[i];
    }
    const float inv = 1.0f / std::sqrt(n2 > 1e-12f ? n2 : 1.0f);
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] *= inv;
}

static void encode_fp16(const float in[V4_DIM], uint16_t out[V4_DIM]) {
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] = v4_f32_to_f16(in[i]);
}

static float dot256(const float a[V4_DIM], const float b[V4_DIM]) {
    float s = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += a[i] * b[i];
    return s;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Real geometry + C4 non-Matryoshka proj32 guard
// ---------------------------------------------------------------------------
static TestResult test_geometry_c4_guard(const SuiteArgs& args, IBatchBackend& backend) {
    TestResult r{"geometry_c4_guard", false, ""};
    GeometryProfile mat;
    mat.init_matryoshka_identity_scaled(1, 1);
    std::string err;
    if (!mat.validate(&err)) { r.detail = "matryoshka validate failed: " + err; return r; }

    GeometryFixture fix;
    if (!load_geometry_fixture(args.fixture, mat, fix, &err)) {
        r.detail = "fixture load failed (" + args.fixture + "): " + err;
        return r;
    }
    if (fix.n_items < 32 || fix.src_dim < V4_DIM) {
        r.detail = "unexpected fixture shape";
        return r;
    }
    for (uint32_t i = 0; i < fix.n_items; ++i) {
        const float* v = fix.vectors_256.data() + static_cast<size_t>(i) * V4_DIM;
        float n2 = dot256(v, v);
        if (!v4_isfinite(n2) || std::fabs(n2 - 1.0f) > 1e-3f) {
            r.detail = "fixture vector not unit-norm finite";
            return r;
        }
    }

    // Adversarial: non-Matryoshka claiming IDENTITY_SLICE_SCALED MUST be rejected everywhere.
    GeometryProfile bad;
    bad.init_matryoshka_identity_scaled(2, 1);
    bad.is_matryoshka = false;
    if (bad.validate(&err)) { r.detail = "C4 bypass: validate() accepted non-Matryoshka identity slice"; return r; }
    GeometryFixture tmp;
    if (load_geometry_fixture(args.fixture, bad, tmp, &err)) {
        r.detail = "C4 bypass: load_geometry_fixture() accepted non-Matryoshka identity slice";
        return r;
    }
    if (backend.upload_proj32(bad, &err)) {
        r.detail = "C4 bypass: backend->upload_proj32() accepted non-Matryoshka identity slice";
        return r;
    }

    // Valid non-Matryoshka linear projection must succeed.
    GeometryProfile lin;
    lin.init_seeded_linear_projection(42ULL, 3, 1);
    if (!lin.validate(&err)) { r.detail = "linear proj32 validate failed: " + err; return r; }
    lin.proj32_mat[17] = std::numeric_limits<float>::quiet_NaN();
    if (lin.validate(&err)) { r.detail = "C4 bypass: NaN proj32_mat accepted"; return r; }
    lin.init_seeded_linear_projection(42ULL, 3, 1);
    if (!backend.upload_proj32(mat, &err)) { r.detail = "backend upload_proj32(mat) failed: " + err; return r; }

    r.passed = true;
    r.detail = "n_items=" + std::to_string(fix.n_items) + " sha=" + fix.sha256_hex.substr(0, 12) +
               " c4_non_matryoshka_rejected=true";
    return r;
}

// ---------------------------------------------------------------------------
// 2. Logical identity, near-wrap, fork epoch, C5 slow-reader lease, C4 cold endpoints
// ---------------------------------------------------------------------------
static TestResult test_identity_lease_c5() {
    TestResult r{"identity_lease_c5", false, ""};

    LogicalIdAllocator alloc(1ULL, UINT64_MAX - 2ULL);
    LogicalId a, b, c;
    if (!alloc.alloc_one(a) || !alloc.alloc_one(b)) { r.detail = "near-wrap alloc failed"; return r; }
    if (alloc.alloc_one(c)) { r.detail = "allocator wrapped past UINT64_MAX!"; return r; }
    if (a == b || a.local_seq == 0 || b.local_seq == 0) { r.detail = "invalid/aliased near-wrap IDs"; return r; }
    alloc.reset_for_new_epoch(2ULL, 1ULL);
    LogicalId forked;
    if (!alloc.alloc_one(forked) || forked.ns_epoch == a.ns_epoch || forked == a) {
        r.detail = "fork epoch aliased prior ID";
        return r;
    }

    SlabStoreConfig cfg;
    cfg.n_slabs = 4;
    cfg.rows_per_slab = 64;
    cfg.max_warm_bytes = 512;  // smaller than one WarmWindowEntry to force cold conversion
    cfg.max_cold_bytes = 64 * 1024;
    cfg.retention_policy = RetentionPolicy::R1_STRATIFIED;
    SlabStore store(cfg);

    const uint32_t sid = store.allocate_writing_slab(100);
    if (sid == V4_NO_SLOT) { r.detail = "allocate_writing_slab failed"; return r; }

    float v0[V4_DIM], v1[V4_DIM];
    make_unit_vec(5, v0);
    make_unit_vec(19, v1);

    // Nonfinite rejected at SlabStore ingress
    float vnan[V4_DIM];
    std::memcpy(vnan, v0, sizeof(vnan));
    vnan[3] = std::numeric_limits<float>::quiet_NaN();
    OccurrenceMeta mnan{};
    store.id_alloc().alloc_typed(mnan.act_id);
    PhysHint hnan{};
    if (store.append_occurrence(sid, mnan, vnan, hnan)) {
        r.detail = "SlabStore accepted NaN vector";
        return r;
    }

    OccurrenceMeta m0{}, m1{};
    store.id_alloc().alloc_typed(m0.act_id);
    store.id_alloc().alloc_typed(m1.act_id);
    m0.role = OccRole::OBSERVED_REPORT;
    m1.role = OccRole::OBSERVED_REPORT;
    PhysHint h0{}, h1{};
    if (!store.append_occurrence(sid, m0, v0, h0) || !store.append_occurrence(sid, m1, v1, h1)) {
        r.detail = "append_occurrence failed";
        return r;
    }
    if (!store.publish_slab(sid, 110)) { r.detail = "publish_slab failed"; return r; }

    // Stale generation, wrong ActId, out-of-bounds row must NOT resolve EXACT
    float out_z[V4_DIM];
    if (store.resolve_occurrence(m0.act_id, h0, out_z) != ResolveStatus::EXACT) {
        r.detail = "valid resolve_occurrence failed"; return r;
    }
    PhysHint bad_gen = h0; bad_gen.expected_gen += 1;
    if (store.resolve_occurrence(m0.act_id, bad_gen, out_z) == ResolveStatus::EXACT) {
        r.detail = "stale gen resolved as EXACT"; return r;
    }
    if (store.resolve_occurrence(m1.act_id, h0, out_z) == ResolveStatus::EXACT) {
        r.detail = "wrong ActId resolved as EXACT (alias bug!)"; return r;
    }
    PhysHint bad_row = h0; bad_row.row_idx = 63;
    if (store.resolve_occurrence(m0.act_id, bad_row, out_z) == ResolveStatus::EXACT) {
        r.detail = "oob row resolved as EXACT"; return r;
    }

    // C5 coarse batch-epoch lease: deduped unique slab + slow reader blocks reclaim
    const uint32_t dup_ids[3] = {sid, sid, sid};
    std::vector<SlabReadLease> leases;
    if (!store.acquire_batch_leases(dup_ids, 3, leases) || leases.size() != 1) {
        r.detail = "batch lease dedup failed"; return r;
    }
    if (!store.request_retire(sid, 200)) { r.detail = "request_retire failed"; return r; }
    std::vector<SlabReadLease> refused;
    if (store.acquire_batch_leases(&sid, 1, refused)) {
        r.detail = "lease granted on RETIRING slab"; return r;
    }
    if (store.try_reclaim(sid)) {
        r.detail = "slow-reader violation: reclaimed slab while lease active!"; return r;
    }
    store.release_batch_leases(leases);
    if (!store.try_reclaim(sid)) {
        r.detail = "reclaim failed after lease release"; return r;
    }

    // C4 exact 256D FP16 endpoints preserved in ColdWindowSummary
    GeometryProfile gp; gp.init_matryoshka_identity_scaled(1, 7);
    WarmWindowEntry w{};
    store.id_alloc().alloc_typed(w.window_id);
    w.start_act_id = m0.act_id; w.end_act_id = m1.act_id;
    w.geom_key = gp.key; w.rclass = RetentionClass::RARE_CONTRADICTORY;
    w.z_start_fp16.resize(V4_DIM); w.z_end_fp16.resize(V4_DIM);
    encode_fp16(v0, w.z_start_fp16.data());
    encode_fp16(v1, w.z_end_fp16.data());
    w.byte_size = static_cast<uint32_t>(cfg.max_warm_bytes + 1);  // force cold conversion
    store.store_warm_window(w, &gp);
    ColdWindowSummary cs{};
    if (!store.get_cold_summary(w.window_id, cs) || cs.endpoints_exact != 1 ||
        cs.proj32_version != 7 || std::memcmp(cs.z_start_fp16, w.z_start_fp16.data(), V4_DIM * 2) != 0 ||
        std::memcmp(cs.z_end_fp16, w.z_end_fp16.data(), V4_DIM * 2) != 0) {
        r.detail = "C4 cold summary lost exact 256D FP16 endpoints or proj32_version";
        return r;
    }

    const SlabStoreStats st = store.stats();
    if (st.lease_refusals == 0 || st.reclaim_deferred == 0) {
        r.detail = "expected lease_refusals & reclaim_deferred > 0"; return r;
    }
    r.passed = true;
    r.detail = "near_wrap_no_reuse=true slow_reader_blocked=true cold_256d_exact=true";
    return r;
}

// ---------------------------------------------------------------------------
// 3. Backend stale PhysHint + NaN/Inf rejection + shadow_only safety
// ---------------------------------------------------------------------------
static TestResult test_backend_stale_and_nonfinite(IBatchBackend& backend) {
    TestResult r{"backend_stale_and_nonfinite", false, ""};
    std::string err;

    float v_ok[V4_DIM], v_nan[V4_DIM], v_inf[V4_DIM];
    make_unit_vec(1, v_ok);
    std::memcpy(v_nan, v_ok, sizeof(v_nan)); v_nan[12] = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(v_inf, v_ok, sizeof(v_inf)); v_inf[15] = std::numeric_limits<float>::infinity();

    uint16_t h_ok[V4_DIM], h_nan[V4_DIM], h_inf[V4_DIM];
    encode_fp16(v_ok, h_ok); encode_fp16(v_nan, h_nan); encode_fp16(v_inf, h_inf);
    ActId ids[3] = {ActId{{1, 101}}, ActId{{1, 102}}, ActId{{1, 103}}};
    uint16_t rows[3 * V4_DIM];
    std::memcpy(rows, h_ok, sizeof(h_ok));
    std::memcpy(rows + V4_DIM, h_nan, sizeof(h_nan));
    std::memcpy(rows + 2 * V4_DIM, h_inf, sizeof(h_inf));
    if (!backend.upload_slab_meta_and_rows(0, 5, 3, 0, 3, ids, rows, &err)) {
        r.detail = "upload_slab_meta_and_rows failed: " + err; return r;
    }

    auto run_one = [&](ActId eid, uint64_t gen, uint32_t row, bool shadow,
                       BatchOutputItem& out, BatchProfileStats& st) -> bool {
        PreparedWorkQueueDescriptor d{};
        d.batch_id = 1; d.ready_count = 1; d.bucket_size = 1; d.batch_lifetime_ms = 500;
        d.pred_law = PredLaw::P0; d.sel_law = SelLaw::T0;
        d.feature_law = FeatureLaw::F0; d.output_slab_id = 1; d.output_capacity = 4;
        d.shadow_only = shadow ? 1u : 0u; d.mod.rev = 1;
        PreparedContextItem it{};
        it.frontier.head_act_id = eid;
        it.frontier.head_hint = PhysHint{0, row, gen, PHYS_HINT_VALID};
        it.frontier.status = FrontierStatus::READY;
        SlabReadLease lease{0, 5, 1, 1, 1};
        return backend.execute_batch(d, &it, &lease, 1, &out, &st, &err);
    };

    BatchOutputItem out{}; BatchProfileStats st{};
    // Stale generation
    if (!run_one(ids[0], 999, 0, false, out, st) || st.stale_hint_misses == 0 || out.emitted_primary != 0) {
        r.detail = "stale gen not rejected"; return r;
    }
    // Mismatched ActId
    if (!run_one(ids[1], 5, 0, false, out, st) || st.stale_hint_misses == 0 || out.emitted_primary != 0) {
        r.detail = "mismatched ActId not rejected"; return r;
    }
    // OOB row
    if (!run_one(ids[0], 5, 99, false, out, st) || st.stale_hint_misses == 0 || out.emitted_primary != 0) {
        r.detail = "oob row not rejected"; return r;
    }
    // NaN row MUST be flagged nonfinite_rejected, NOT stale miss
    if (!run_one(ids[1], 5, 1, false, out, st) || out.nonfinite_rejected == 0 || st.nonfinite_rejects == 0) {
        r.detail = "NaN row not flagged as nonfinite_rejected (stale=" +
                   std::to_string(st.stale_hint_misses) + " nf=" + std::to_string(st.nonfinite_rejects) + ")";
        return r;
    }
    // Inf row
    if (!run_one(ids[2], 5, 2, false, out, st) || out.nonfinite_rejected == 0 || st.nonfinite_rejects == 0) {
        r.detail = "Inf row not flagged as nonfinite_rejected"; return r;
    }
    // Valid shadow_only run
    if (!run_one(ids[0], 5, 0, true, out, st) || out.nonfinite_rejected != 0) {
        r.detail = "valid shadow_only failed"; return r;
    }
    r.passed = true;
    r.detail = "stale_gen/act/oob_rejected=true nan_inf_rejected=true shadow_ok=true";
    return r;
}

// ---------------------------------------------------------------------------
// 4. Same z, different ordered history with RendezvousIndex OFF (0 centers)
// ---------------------------------------------------------------------------
static TestResult test_same_z_diff_history_index_off(IBatchBackend& backend) {
    TestResult r{"same_z_diff_history_index_off", false, ""};
    float z_anchor[V4_DIM], z_prev_a[V4_DIM], z_prev_b[V4_DIM], y_a[V4_DIM], y_b[V4_DIM];
    make_unit_vec(0, z_anchor);
    make_unit_vec(10, z_prev_a);
    make_unit_vec(20, z_prev_b);
    make_blend_vec(z_anchor, z_prev_a, 0.7f, y_a);
    make_blend_vec(z_anchor, z_prev_b, 0.7f, y_b);

    uint16_t h_anchor[V4_DIM]; encode_fp16(z_anchor, h_anchor);
    ActId aid{{1, 200}};
    std::string err;
    if (!backend.upload_slab_meta_and_rows(0, 1, 1, 0, 1, &aid, h_anchor, &err)) {
        r.detail = "upload failed: " + err; return r;
    }

    RendezvousConfig rcfg; rcfg.enabled = false;
    RendezvousIndex rdv(rcfg);  // 0 centers, disabled

    auto make_cand = [&](uint64_t seq, const float prev[V4_DIM], const float next[V4_DIM]) {
        CandidateWindow cw{};
        cw.window_id = WindowId{{1, seq}};
        cw.anchor_act_id = ActId{{1, seq}};
        cw.anchor_hint = PhysHint{};  // use inline z_anchor/z_next for analogue candidate
        std::memcpy(cw.z_anchor, z_anchor, sizeof(cw.z_anchor));
        std::memcpy(cw.z_prev, prev, sizeof(cw.z_prev));
        std::memcpy(cw.z_next, next, sizeof(cw.z_next));
        cw.has_prev = 1; cw.has_next = 1; cw.dt_ms = 500.0f;
        cw.route = DiscoveryRoute::OLDER_ANCHOR;
        return cw;
    };

    ContextBuilder cb(ContextBuilderConfig{ContextLaw::C1_ANALOGUE, 32, 16, 8, 0.15f, 0.12f});
    auto run_hist = [&](const float prev[V4_DIM], BatchOutputItem& out) -> bool {
        ContextBuildInput in{};
        in.frontier.head_act_id = aid;
        in.frontier.head_hint = PhysHint{0, 0, 1, PHYS_HINT_VALID};
        in.frontier.status = FrontierStatus::READY;
        std::memcpy(in.z_head, z_anchor, sizeof(in.z_head));
        std::memcpy(in.z_prev, prev, sizeof(in.z_prev));
        in.has_prev = 1;
        in.pool.push_back(make_cand(301, z_prev_a, y_a));
        in.pool.push_back(make_cand(302, z_prev_b, y_b));
        auto built = cb.build(in, nullptr, nullptr, &rdv);
        PreparedWorkQueueDescriptor d{};
        d.batch_id = 2; d.ready_count = 1; d.bucket_size = 1; d.batch_lifetime_ms = 1000;
        d.pred_law = PredLaw::P1; d.sel_law = SelLaw::T1;
        d.feature_law = FeatureLaw::F1; d.output_slab_id = 2; d.output_capacity = 4;
        d.mod.rev = 1;
        SlabReadLease lease{0, 1, 2, 1, 1};
        BatchProfileStats st{};
        return backend.execute_batch(d, &built.item, &lease, 1, &out, &st, &err);
    };

    BatchOutputItem oa{}, ob{};
    if (!run_hist(z_prev_a, oa) || !run_hist(z_prev_b, ob)) {
        r.detail = "execute_batch failed: " + err; return r;
    }
    if (oa.emitted_primary == 0 || ob.emitted_primary == 0) {
        r.detail = "expected emitted primary for both histories"; return r;
    }
    const float cos_ab = dot256(oa.primary_z_fp32, ob.primary_z_fp32);
    if (cos_ab > 0.99f || rdv.center_count() != 0) {
        r.detail = "same-z different-history collapsed (cos=" + std::to_string(cos_ab) + ")";
        return r;
    }
    r.passed = true;
    r.detail = "centers=0 cos_AB=" + std::to_string(cos_ab);
    return r;
}

// ---------------------------------------------------------------------------
// 5. A1 pre-shortlist discovery outside unprimed top-32 + decay + coalescing
// ---------------------------------------------------------------------------
static TestResult test_a1_pre_shortlist_discovery() {
    TestResult r{"a1_pre_shortlist_discovery", false, ""};
    float z_head[V4_DIM]; make_unit_vec(0, z_head);

    std::vector<CandidateWindow> pool;
    // 38 distractors all strongly aligned with z_head (fill top-32 easily)
    for (uint32_t i = 0; i < 38; ++i) {
        CandidateWindow cw{};
        cw.window_id = WindowId{{1, 1000 + i}};
        cw.anchor_act_id = ActId{{1, 2000 + i}};
        cw.anchor_hint = PhysHint{0, i, 1, PHYS_HINT_VALID};
        float basis[V4_DIM]; make_unit_vec(1 + (i % 60), basis);
        make_blend_vec(z_head, basis, 0.05f + 0.005f * i, cw.z_anchor);
        cw.route = DiscoveryRoute::OWN;
        pool.push_back(cw);
    }
    // Target older window: completely orthogonal (ranks #39, outside top-32!)
    CandidateWindow target{};
    target.window_id = WindowId{{1, 9999}};
    target.anchor_act_id = ActId{{1, 9999}};
    target.anchor_hint = PhysHint{0, 50, 1, PHYS_HINT_VALID};
    make_unit_vec(200, target.z_anchor);
    target.role = OccRole::OBSERVED_REPORT;
    target.route = DiscoveryRoute::OLDER_ANCHOR;

    ContextBuilder cb(ContextBuilderConfig{ContextLaw::C2_DIVERSE, 32, 16, 8, 0.15f, 0.12f});
    ContextBuildInput in{};
    in.frontier.head_act_id = ActId{{1, 500}};
    std::memcpy(in.z_head, z_head, sizeof(in.z_head));
    in.now_ms = 1000;
    in.pool = pool;

    std::vector<CandidateWindow> retained = {target};

    // Baseline A0 (priming disabled): target MUST NOT appear
    AssociationConfig ac0; ac0.enable_a1 = false;
    AssociationStore assoc0(ac0);
    A1PrimeKey pkey{target.window_id, OccRole::OBSERVED_REPORT, {}, 1u};
    assoc0.pulse_a1(pkey, target.anchor_act_id, target.anchor_hint, 1000, LogicalId{1, 1}, 10);
    auto out0 = cb.build(in, nullptr, &assoc0, nullptr, &retained);
    if (out0.a1_merged_count != 0 || out0.a1_in_final_slots) {
        r.detail = "A0 leaked primed target"; return r;
    }

    // A1 enabled: pulse once (coalescing duplicate event_id), decay 8s (tau=10s)
    AssociationConfig ac1; ac1.enable_a1 = true; ac1.a1_tau_ms = 10000.0f; ac1.a1_active_thresh = 0.05f;
    AssociationStore assoc1(ac1);
    assoc1.pulse_a1(pkey, target.anchor_act_id, target.anchor_hint, 1000, LogicalId{1, 42}, 10);
    const float p_after_one = assoc1.query_a1(pkey, 1000);
    assoc1.pulse_a1(pkey, target.anchor_act_id, target.anchor_hint, 1000, LogicalId{1, 42}, 10);  // dup!
    const float p_after_dup = assoc1.query_a1(pkey, 1000);
    if (std::fabs(p_after_dup - p_after_one) > 1e-6f) {
        r.detail = "A1 failed to coalesce duplicate event_id"; return r;
    }
    const float p_at_8s = assoc1.query_a1(pkey, 9000);
    if (p_at_8s < 0.05f || p_at_8s >= p_after_one) {
        r.detail = "A1 tau=10s decay out of range at 8s"; return r;
    }
    in.now_ms = 9000;
    auto out1 = cb.build(in, nullptr, &assoc1, nullptr, &retained);
    bool found_a1_route = false;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        if (out1.item.slots[s].window_id == target.window_id &&
            out1.item.slots[s].discovery_route == DiscoveryRoute::A1_PRIMED) {
            found_a1_route = true;
            break;
        }
    }
    if (out1.a1_merged_count == 0 || !found_a1_route) {
        r.detail = "A1 failed pre-shortlist discovery outside top-32 (merged=" +
                   std::to_string(out1.a1_merged_count) + ")";
        return r;
    }
    // After 60s silence, priming must decay below threshold
    if (assoc1.query_a1(pkey, 61000) >= 0.05f) {
        r.detail = "A1 failed to decay after 60s"; return r;
    }
    r.passed = true;
    r.detail = "a0_merged=0 a1_merged=" + std::to_string(out1.a1_merged_count) +
               " p_8s=" + std::to_string(p_at_8s) + " route=A1_PRIMED";
    return r;
}

// ---------------------------------------------------------------------------
// 6. A2 fresh-ActId habituation vs same-z non-aliasing + separate r_expr trace
// ---------------------------------------------------------------------------
static TestResult test_a2_habituation_non_aliasing() {
    TestResult r{"a2_habituation_non_aliasing", false, ""};
    AssociationStore assoc;
    float ctx[V4_DIM]; make_unit_vec(7, ctx);

    A2ContextKey k_a{OccRole::IMAGINED, {}, 1, 100, 1, 0xAAAAULL, 1u, 0};
    A2ContextKey k_diff_hist{OccRole::IMAGINED, {}, 1, 100, 1, 0xBBBBULL, 1u, 0};
    A2ContextKey k_diff_role{OccRole::OBSERVED_REPORT, {}, 1, 100, 1, 0xAAAAULL, 1u, 0};

    assoc.pulse_a2(k_a, ctx, 1000, 1);
    const float r1 = assoc.query_a2(k_a, ctx, 1000);
    assoc.pulse_a2(k_a, ctx, 1500, 2);
    const float r2 = assoc.query_a2(k_a, ctx, 1500);
    if (!(r2 > r1 && r2 > 0.4f)) {
        r.detail = "A2 did not habituate repeated context (r1=" + std::to_string(r1) +
                   " r2=" + std::to_string(r2) + ")";
        return r;
    }
    if (assoc.query_a2(k_diff_hist, ctx, 1500) > 1e-6f) {
        r.detail = "A2 aliased same-z with different ordered_fp history!"; return r;
    }
    if (assoc.query_a2(k_diff_role, ctx, 1500) > 1e-6f) {
        r.detail = "A2 aliased same-z across OccRole!"; return r;
    }
    // Separate r_expr ring must not bleed into r_rep
    assoc.pulse_expr_trace(k_diff_hist, ctx, 1500, 3);
    if (assoc.query_expr_trace(k_diff_hist, ctx, 1500) < 0.3f ||
        assoc.query_a2(k_diff_hist, ctx, 1500) > 1e-6f) {
        r.detail = "r_expr trace bled into A2 r_rep!"; return r;
    }
    r.passed = true;
    r.detail = "r1=" + std::to_string(r1) + " r2=" + std::to_string(r2) + " non_alias=true r_expr_isolated=true";
    return r;
}

// ---------------------------------------------------------------------------
// 7. Swapped-future leak tests + all 8 C5 watermarks + group credit + table cap
// ---------------------------------------------------------------------------
static TestResult test_swapped_future_and_watermarks(const SuiteArgs& args) {
    TestResult r{"swapped_future_and_watermarks", false, ""};
    GeometryProfile gp; gp.init_matryoshka_identity_scaled(1, 1);
    DevWorld w1;
    std::string err;
    if (!w1.load_fixture(args.fixture, gp, &err)) { r.detail = "DevWorld load failed: " + err; return r; }
    w1.reset(12345ULL, 1);
    std::vector<ObservationPacket> p1, p2;
    w1.advance_to(3000, 3000, p1);
    DevWorld w2 = w1.clone_for_swapped_future(99999ULL);
    if (w2.current_public_release_seq() != w1.current_public_release_seq()) {
        r.detail = "clone_for_swapped_future changed prefix release_seq"; return r;
    }
    std::vector<ObservationPacket> f1, f2;
    w1.advance_to(25000, 25000, f1);
    w2.advance_to(25000, 25000, f2);
    if (f1.empty() || f2.empty()) { r.detail = "swapped future produced no packets"; return r; }

    EvidenceMatcher em(1ULL);
    auto make_commit = [&](uint64_t seq, uint64_t receipt_seq, uint64_t target_t) {
        PredictionCommitment c{};
        c.pred_id = PredId{{1, seq}};
        c.kind = ForecastKind::PROSPECTIVE_PUBLIC;
        c.time_domain = TimeDomain::SIM_MS;
        c.receipt_seq = receipt_seq;
        c.target_time_ms = target_t;
        c.tolerance_ms = 100;
        c.valid_flag = 1;
        make_unit_vec(1, c.predicted_z);
        return c;
    };

    // Same-ms delivery / equal seq MUST be rejected
    if (EvidenceMatcher::check_prospective_cut(make_commit(1, 10, 5000), WatermarkBundle{}, 10)
        != ProspectiveRejectReason::RECEIPT_NOT_BEFORE_TARGET) {
        r.detail = "same-seq receipt not rejected"; return r;
    }

    // All 8 derived watermarks individually contaminated >= target_release_seq (10)
    const struct { uint64_t WatermarkBundle::*ptr; ProspectiveRejectReason exp; } checks[8] = {
        {&WatermarkBundle::a_trace_wm,   ProspectiveRejectReason::WATERMARK_CONTAMINATED_A},
        {&WatermarkBundle::h_basis_wm,   ProspectiveRejectReason::WATERMARK_CONTAMINATED_H},
        {&WatermarkBundle::d_disp_wm,    ProspectiveRejectReason::WATERMARK_CONTAMINATED_D},
        {&WatermarkBundle::model_wm,     ProspectiveRejectReason::WATERMARK_CONTAMINATED_MODEL},
        {&WatermarkBundle::index_wm,     ProspectiveRejectReason::WATERMARK_CONTAMINATED_INDEX},
        {&WatermarkBundle::mod_wm,       ProspectiveRejectReason::WATERMARK_CONTAMINATED_MOD},
        {&WatermarkBundle::organ_wm,     ProspectiveRejectReason::WATERMARK_CONTAMINATED_ORGAN},
        {&WatermarkBundle::admission_wm, ProspectiveRejectReason::WATERMARK_CONTAMINATED_ADMISSION},
    };
    for (int i = 0; i < 8; ++i) {
        WatermarkBundle wm{};
        wm.*(checks[i].ptr) = 10;  // contaminated at same release_seq
        if (EvidenceMatcher::check_prospective_cut(make_commit(10 + i, 5, 5000), wm, 10) != checks[i].exp) {
            r.detail = "watermark leak missed at index " + std::to_string(i); return r;
        }
    }

    // Clean cut + independent-group credit <= 1.0 across 3 duplicates
    for (uint64_t i = 0; i < 3; ++i) {
        ProspectiveRejectReason rr = ProspectiveRejectReason::NONE;
        if (!em.admit_commitment(make_commit(100 + i, 5, 5000), WatermarkBundle{}, gp.key, 77u, 0, 1, -1.0f, &rr)) {
            r.detail = "clean commitment rejected"; return r;
        }
    }
    float obs_z[V4_DIM]; make_unit_vec(1, obs_z);
    ObservationPacket obs = w1.emit_custom_packet(obs_z, 5000, 5000, GroupId{{1, 77u}});
    std::vector<EvidenceRecord> ev;
    em.ingest_observation(obs, ev);
    if (em.group_credit_used(77u) > 1.0001f || ev.empty()) {
        r.detail = "group credit exceeded 1.0 or missing evidence"; return r;
    }

    // Protected table cap 4096 must decline #4097 with TABLE_FULL
    EvidenceMatcher em_cap(2ULL);
    for (uint64_t i = 0; i < V4_MAX_OPEN_COMMITMENTS; ++i) {
        ProspectiveRejectReason rr = ProspectiveRejectReason::NONE;
        if (!em_cap.admit_commitment(make_commit(1000 + i, 1, 99999), WatermarkBundle{}, gp.key, static_cast<uint32_t>(i), 0, 1, -1.0f, &rr)) {
            r.detail = "cap fill failed early at " + std::to_string(i); return r;
        }
    }
    ProspectiveRejectReason rr_full = ProspectiveRejectReason::NONE;
    if (em_cap.admit_commitment(make_commit(999999, 1, 99999), WatermarkBundle{}, gp.key, 99999u, 0, 1, -1.0f, &rr_full) ||
        rr_full != ProspectiveRejectReason::TABLE_FULL) {
        r.detail = "commitment table cap 4096 bypassed"; return r;
    }
    r.passed = true;
    r.detail = "same_ms_blocked=true watermarks_caught=8/8 group_credit=" +
               std::to_string(em.group_credit_used(77u)) + " cap_4096=true";
    return r;
}

// ---------------------------------------------------------------------------
// 8. Index disabled/lagged fallback with zero mutation of authoritative coords
// ---------------------------------------------------------------------------
static TestResult test_index_disabled_lagged_no_mutation() {
    TestResult r{"index_disabled_lagged_no_mutation", false, ""};
    SlabStore store(SlabStoreConfig{2, 16, 1024 * 1024, 1024 * 1024, RetentionPolicy::R1_STRATIFIED, 0.1f, 1});
    const uint32_t sid = store.allocate_writing_slab(0);
    float v[V4_DIM]; make_unit_vec(12, v);
    OccurrenceMeta m{}; store.id_alloc().alloc_typed(m.act_id);
    PhysHint h{};
    store.append_occurrence(sid, m, v, h);
    store.publish_slab(sid, 10);

    RendezvousIndex rdv;
    for (uint64_t i = 0; i < 4; ++i) {
        ActId distinct_aid{{1, 500 + i}};
        RendezvousPosting p{WindowId{{1, 50 + i}}, distinct_aid, h, OccRole::OBSERVED_REPORT, 100 + i, 1 + i, TrajId{}, GroupId{}};
        rdv.observe_visit(p, v);
    }
    if (rdv.center_count() != 1) { r.detail = "expected 1 born center after 4 coherent windows"; return r; }

    // Lagged query before lag horizon returns empty without crashing
    rdv.set_lag_ms(5000);
    if (!rdv.query_shortlist(v, 1000, 32).empty()) { r.detail = "lagged index returned premature posting"; return r; }

    // Disable & clear index -> authoritative occurrence MUST remain bit-for-bit identical
    rdv.set_enabled(false);
    rdv.clear();
    float after[V4_DIM];
    if (store.resolve_occurrence(m.act_id, h, after) != ResolveStatus::EXACT ||
        std::memcmp(v, after, sizeof(v)) != 0) {
        r.detail = "index clear mutated authoritative SlabStore vector!"; return r;
    }
    r.passed = true;
    r.detail = "born_at_4=true lag_held=true cleared_no_mutation=true";
    return r;
}

// ---------------------------------------------------------------------------
// 9. Strict silence (0 ingress) + lawful quiescence (no forced energy)
// ---------------------------------------------------------------------------
static TestResult test_strict_silence_no_forced_energy(const SuiteArgs& args, IBatchBackend& backend) {
    TestResult r{"strict_silence_no_forced_energy", false, ""};
    GeometryProfile gp; gp.init_matryoshka_identity_scaled(1, 1);
    DevWorld world;
    std::string err;
    if (!world.load_fixture(args.fixture, gp, &err)) { r.detail = "DevWorld load failed: " + err; return r; }
    world.reset(777ULL, 1, 10000, 20000);  // strict silence [10s, 20s)
    std::vector<ObservationPacket> pre, sil;
    world.advance_to(9000, 9000, pre);
    world.advance_to(19999, 19999, sil);
    if (!sil.empty() || world.silence_packets_emitted() != 0) {
        r.detail = "strict silence leaked " + std::to_string(sil.size()) + " packets"; return r;
    }

    // Parked head with q <= 0 MUST stay lawfully quiet (zero forced firing)
    float z[V4_DIM]; make_unit_vec(3, z);
    uint16_t hz[V4_DIM]; encode_fp16(z, hz);
    ActId aid{{1, 700}};
    if (!backend.upload_slab_meta_and_rows(0, 1, 1, 0, 1, &aid, hz, &err)) {
        r.detail = "upload failed: " + err; return r;
    }
    PreparedWorkQueueDescriptor d{};
    d.batch_id = 9; d.ready_count = 1; d.bucket_size = 1; d.batch_lifetime_ms = 12000;
    d.pred_law = PredLaw::P0; d.sel_law = SelLaw::T1;
    d.feature_law = FeatureLaw::F0; d.output_slab_id = 3; d.output_capacity = 4;
    d.mod.rev = 1;
    PreparedContextItem it{};
    it.frontier.head_act_id = aid;
    it.frontier.head_hint = PhysHint{0, 0, 1, PHYS_HINT_VALID};
    it.frontier.status = FrontierStatus::READY;
    it.a2_rep_hab = 1.0f;  // high repetition -> negative q score if no boost
    it.d1_disp_offset = -5.0f;
    BatchOutputItem out{}; BatchProfileStats st{};
    SlabReadLease lease{0, 1, 9, 1, 1};
    if (!backend.execute_batch(d, &it, &lease, 1, &out, &st, &err)) {
        r.detail = "silence batch failed: " + err; return r;
    }
    if (out.new_status != FrontierStatus::PARKED || out.emitted_primary != 0) {
        r.detail = "forced activity violated lawful quiescence (status=" +
                   std::to_string(static_cast<int>(out.new_status)) + ")";
        return r;
    }
    r.passed = true;
    r.detail = "silence_packets=0 lawful_park=true";
    return r;
}

static bool write_json(const std::string& path,
                       const SuiteArgs& args,
                       const std::vector<TestResult>& results,
                       int passed) {
    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << "{\n  \"gate\": \"" << json_escape(args.gate) << "\",\n"
        << "  \"backend\": \"" << json_escape(args.backend) << "\",\n"
        << "  \"device\": " << args.device << ",\n"
        << "  \"passed\": " << passed << ",\n"
        << "  \"total\": " << results.size() << ",\n"
        << "  \"all_ok\": " << (passed == static_cast<int>(results.size()) ? "true" : "false") << ",\n"
        << "  \"tests\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        ofs << "    {\"name\": \"" << json_escape(results[i].name)
            << "\", \"passed\": " << (results[i].passed ? "true" : "false")
            << ", \"detail\": \"" << json_escape(results[i].detail) << "\"}"
            << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const SuiteArgs args = parse_args(argc, argv);
    auto backend = make_backend(args.backend);
    if (!backend) {
        std::fprintf(stderr, "v4_suite: backend '%s' not compiled/available\n", args.backend.c_str());
        return 2;
    }

    BackendInitConfig icfg;
    icfg.device_index = args.device;
    icfg.n_slabs = 8;
    icfg.rows_per_slab = 256;
    icfg.max_model_slots = 4;
    icfg.max_batch_items = 64;
    icfg.headroom_bytes = 512ULL * 1024ULL * 1024ULL;
    std::string err;
    if (!backend->init(icfg, &err)) {
        std::fprintf(stderr, "v4_suite: backend init failed: %s\n", err.c_str());
        return 3;
    }

    const bool want_unit = (args.gate == "unit" || args.gate == "all");
    const bool want_s1   = (args.gate == "s1"   || want_unit);
    const bool want_s23  = (args.gate == "s23"  || want_unit);
    const bool want_s4   = (args.gate == "s4"   || want_unit);
    const bool want_int  = (args.gate == "integrated" || args.gate == "all");
    const bool want_p0   = (args.gate == "p0" || want_int);

    std::vector<TestResult> results;
    if (want_s1) {
        results.push_back(test_geometry_c4_guard(args, *backend));
        results.push_back(test_identity_lease_c5());
        results.push_back(test_backend_stale_and_nonfinite(*backend));
        results.push_back(test_same_z_diff_history_index_off(*backend));
        results.push_back(test_a1_pre_shortlist_discovery());
        results.push_back(test_a2_habituation_non_aliasing());
        results.push_back(test_swapped_future_and_watermarks(args));
        results.push_back(test_index_disabled_lagged_no_mutation());
        results.push_back(test_strict_silence_no_forced_energy(args, *backend));
    }
    if (want_s23) {
        for (const auto& er : v4_suite_ext::run_s23_tests(*backend)) {
            results.push_back(TestResult{er.name, er.passed, er.detail});
        }
    }
    if (want_s4) {
        for (const auto& er : v4_suite_ext::run_s4_tests()) {
            results.push_back(TestResult{er.name, er.passed, er.detail});
        }
    }

    backend->shutdown();

    if (want_int) {
        for (const auto& er : v4_suite_ext::run_integrated_assays_123(args.backend, args.device, args.fixture)) {
            results.push_back(TestResult{er.name, er.passed, er.detail});
        }
        for (const auto& er : v4_suite_ext::run_integrated_assays_456(args.backend, args.device, args.fixture)) {
            results.push_back(TestResult{er.name, er.passed, er.detail});
        }
    }
    if (want_p0) {
        for (const auto& er : v4_suite_ext::run_p0_closure_assays(args.backend, args.device, args.fixture)) {
            results.push_back(TestResult{er.name, er.passed, er.detail});
        }
    }

    int passed = 0;
    for (const auto& tr : results) {
        if (tr.passed) ++passed;
        std::printf("[%s] %-36s %s\n", tr.passed ? "PASS" : "FAIL", tr.name.c_str(), tr.detail.c_str());
    }
    std::printf("v4_suite (%s/%s): %d/%zu passed\n",
                args.gate.c_str(), args.backend.c_str(), passed, results.size());

    if (!args.json_out.empty()) {
        if (!write_json(args.json_out, args, results, passed)) {
            std::fprintf(stderr, "v4_suite: failed to write json to %s\n", args.json_out.c_str());
        }
    }
    return (passed == static_cast<int>(results.size())) ? 0 : 1;
}
