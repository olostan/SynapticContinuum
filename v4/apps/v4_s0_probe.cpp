// SynapticContinuum V4 — Portable S0 Hardware & Parity Probe (CPU / CUDA / Metal).
// Tests:
//   1. Real v4_world_eg2.bin geometry ingress + C4 non-Matryoshka proj32 guard.
//   2. Stale generation / mismatched ActId / out-of-bounds PhysHint rejection.
//   3. Nonfinite (NaN / Inf) vector rejection (zero slab mutation).
//   4. Sparse (1,8,32) vs saturation (256,1024,4096) timing + CPU-vs-GPU parity
//      for P0, P1, P2a, P2b+H, T0, T1.

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"

#if defined(V4_WITH_CPU) || defined(V4_HAVE_CPU)
#include "../backends/cpu_backend.hpp"
#define V4_PROBE_HAS_CPU 1
#endif
#if defined(V4_WITH_CUDA) || defined(V4_HAVE_CUDA)
#include "../backends/cuda_backend.hpp"
#define V4_PROBE_HAS_CUDA 1
#endif
#if defined(V4_WITH_METAL) || defined(V4_HAVE_METAL)
#include "../backends/metal_backend.hpp"
#define V4_PROBE_HAS_METAL 1
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

struct ProbeArgs {
    std::string backend = "cuda";
    int         device  = 0;
    std::string fixture = "/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin";
    std::vector<uint32_t> buckets = {1, 8, 32, 256, 1024, 4096};
    std::string json_out;
    bool        scale_probe = false;
};

static std::vector<uint32_t> parse_buckets(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        long v = std::strtol(tok.c_str(), nullptr, 10);
        if (v > 0 && v <= 65536) out.push_back(static_cast<uint32_t>(v));
    }
    if (out.empty()) out = {1, 8, 32, 256, 1024, 4096};
    return out;
}

static ProbeArgs parse_args(int argc, char** argv) {
    ProbeArgs a;
#if defined(__APPLE__)
    const char* home = std::getenv("HOME");
    if (home) a.fixture = std::string(home) + "/v4_scratch/fixtures/v4_world_eg2.bin";
    a.backend = "metal";
#endif
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--backend" && i + 1 < argc) a.backend = argv[++i];
        else if (arg == "--device" && i + 1 < argc) a.device = std::atoi(argv[++i]);
        else if (arg == "--fixture" && i + 1 < argc) a.fixture = argv[++i];
        else if (arg == "--buckets" && i + 1 < argc) a.buckets = parse_buckets(argv[++i]);
        else if (arg == "--json" && i + 1 < argc) a.json_out = argv[++i];
        else if (arg == "--scale-probe") a.scale_probe = true;
        else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: v4_s0_probe [--backend cpu|cuda|metal] [--device 0|1] "
                        "[--fixture path] [--buckets 1,8,32,256,1024,4096] [--scale-probe] [--json out.json]\n");
            std::exit(0);
        }
    }
    return a;
}

static std::unique_ptr<IBatchBackend> make_backend(const std::string& name, std::string* err) {
    if (name == "cpu") {
#ifdef V4_PROBE_HAS_CPU
        return create_cpu_backend();
#else
        if (err) *err = "cpu backend not compiled into this binary";
        return nullptr;
#endif
    }
    if (name == "cuda") {
#ifdef V4_PROBE_HAS_CUDA
        return create_cuda_backend();
#else
        if (err) *err = "cuda backend not compiled into this binary";
        return nullptr;
#endif
    }
    if (name == "metal") {
#ifdef V4_PROBE_HAS_METAL
        return create_metal_backend();
#else
        if (err) *err = "metal backend not compiled into this binary";
        return nullptr;
#endif
    }
    if (err) *err = "unknown backend: " + name;
    return nullptr;
}

static float det_sym(uint64_t& seed) {
    seed += 0x9E3779B97F4A7C15ULL;
    uint64_t z = seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(u * 2.0 - 1.0);
}

static void fill_test_model(ModelWeightsPacket& w) {
    w.zero_init();
    w.version = 1;
    w.h_dim = 16;
    w.max_public_release_seq = 10;
    w.has_p2b_interaction = 1;
    w.has_h_residual = 1;
    uint64_t s = 0xC0FFEE1234ULL;
    for (uint32_t i = 0; i < V4_DIM * V4_DIM; ++i) w.W_z[i] = det_sym(s) * 0.02f;
    for (uint32_t i = 0; i < V4_DIM * V4_F1_BASE_DIM; ++i) w.W_c[i] = det_sym(s) * 0.01f;
    for (uint32_t i = 0; i < V4_DIM * V4_P2_RANK; ++i) w.W_g[i] = det_sym(s) * 0.03f;
    for (uint32_t i = 0; i < V4_P2_RANK * V4_DIM; ++i) w.U[i] = det_sym(s) * 0.04f;
    for (uint32_t i = 0; i < V4_P2_RANK * V4_F1_BASE_DIM; ++i) w.V[i] = det_sym(s) * 0.02f;
    for (uint32_t i = 0; i < V4_DIM; ++i) w.b[i] = det_sym(s) * 0.01f;
    for (uint32_t i = 0; i < V4_DIM * 16; ++i) {
        uint32_t r = i / 16u;
        uint32_t c = i % 16u;
        w.W_h[r * V4_H_MAX_DIM + c] = det_sym(s) * 0.03f;
    }
    for (uint32_t i = 0; i < V4_DIM * V4_P2_RANK; ++i) w.W_gh[i] = det_sym(s) * 0.02f;
    for (uint32_t i = 0; i < V4_P2_RANK * V4_DIM; ++i) w.U_z[i] = det_sym(s) * 0.03f;
    for (uint32_t i = 0; i < V4_P2_RANK * 16; ++i) {
        uint32_t r = i / 16u;
        uint32_t c = i % 16u;
        w.V_h[r * V4_H_MAX_DIM + c] = det_sym(s) * 0.04f;
    }
}

struct ParityResult {
    std::string label;
    bool        ok = false;
    float       max_abs_diff = 0.0f;
    uint32_t    primary_mismatches = 0;
    uint32_t    alt_mismatches = 0;
    uint32_t    park_mismatches = 0;
    uint32_t    primed_mask_mismatches = 0;
    uint32_t    parent_mismatches = 0;
    double      gpu_kernel_ms = 0.0;
    double      gpu_total_ms = 0.0;
};

struct BucketResult {
    uint32_t bucket = 0;
    double   upload_ms = 0.0;
    double   compute_ms = 0.0;
    double   publish_ms = 0.0;
    double   total_ms = 0.0;
    double   items_per_sec = 0.0;
    uint64_t bytes_h2d = 0;
    uint64_t bytes_d2h = 0;
    uint32_t regs_per_thread = 0;
    uint32_t local_spill_bytes = 0;
    float    occupancy_est = 0.0f;
};

static PreparedContextItem make_item(uint32_t idx,
                                     uint32_t n_fixture,
                                     const std::vector<ActId>& ids,
                                     uint64_t slab_gen) {
    PreparedContextItem it{};
    const uint32_t r = idx % n_fixture;
    it.frontier.traj_id = TrajId{1, idx + 1};
    it.frontier.head_act_id = ids[r];
    it.frontier.head_hint = PhysHint{0u, r, slab_gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0u};
    it.frontier.group_id = GroupId{1, (idx % 4u) + 1u};
    it.frontier.status = FrontierStatus::READY;
    it.frontier.branch_local_steps = idx % 8u;

    for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t sr = (r + s + 1u) % n_fixture;
        it.slots[s].act_id = ids[sr];
        it.slots[s].hint = PhysHint{0u, sr, slab_gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0u};
        it.slots[s].rel_time_ms = -10.0f * static_cast<float>(s + 1u);
        it.slots[s].present = 1u;
        it.slots[s].time_known = 1u;
        it.slots[s].same_track = (s < 2u) ? 1u : 0u;
        it.slots[s].track_known = 1u;
        it.slots[s].role = (s == 3u) ? OccRole::IMAGINED : OccRole::OBSERVED_REPORT;
        it.slots[s].discovery_route = (s == 2u) ? DiscoveryRoute::A1_PRIMED : DiscoveryRoute::OWN;
    }

    for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
        P1CandidateItem& pc = it.p1_candidates[k];
        const uint32_t zr = (r + k * 3u) % n_fixture;
        const uint32_t yr = (r + k * 5u + 1u) % n_fixture;
        pc.z_act_id = ids[zr];
        pc.z_hint = PhysHint{0u, zr, slab_gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0u};
        pc.y_act_id = ids[yr];
        pc.y_hint = PhysHint{0u, yr, slab_gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0u};
        pc.dt_ms = 5.0f + static_cast<float>(k) * 2.0f;
        pc.score = 0.7f - 0.04f * static_cast<float>(k);
        pc.valid = 1u;
        it.p1_dt_ms[k] = pc.dt_ms;
        it.a1_priming[k] = (k == 1u) ? 0.25f : 0.05f;
    }
    it.a2_rep_hab = 0.1f;
    it.d1_disp_offset = 0.05f;
    it.horizon_ms = 8.0f;
    it.horizon_known = 1u;
    it.has_recent_disp = 1u;
    it.recent_dt_ms = 5.0f;
    for (uint32_t c = 0; c < V4_DIM; ++c) {
        it.recent_disp[c] = ((c % 7u) == 0u) ? 0.05f : -0.01f;
    }
    it.h_dim = 16u;
    it.h_mask = 0xFFFFULL;
    it.h_version = 1u;
    for (uint32_t j = 0; j < 16u; ++j) it.h_vec[j] = 0.1f * static_cast<float>((j % 3u) + 1u);
    it.model_slot_idx = 0u;
    return it;
}

static void compare_outputs(const std::vector<BatchOutputItem>& ref,
                            const std::vector<BatchOutputItem>& dut,
                            ParityResult& pr,
                            float tol = 1e-4f) {
    pr.max_abs_diff = 0.0f;
    pr.primary_mismatches = 0;
    pr.alt_mismatches = 0;
    pr.park_mismatches = 0;
    pr.primed_mask_mismatches = 0;
    pr.parent_mismatches = 0;
    const size_t n = std::min(ref.size(), dut.size());
    for (size_t i = 0; i < n; ++i) {
        if (ref[i].emitted_primary != dut[i].emitted_primary) ++pr.primary_mismatches;
        if (ref[i].emitted_alt != dut[i].emitted_alt) ++pr.alt_mismatches;
        if (ref[i].primed_used_mask != dut[i].primed_used_mask) ++pr.primed_mask_mismatches;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            if (ref[i].contributing_parents[k] != dut[i].contributing_parents[k]) {
                ++pr.parent_mismatches;
                break;
            }
        }
        bool rp = (ref[i].new_status == FrontierStatus::PARKED);
        bool dp = (dut[i].new_status == FrontierStatus::PARKED);
        if (rp != dp) ++pr.park_mismatches;
        if (ref[i].emitted_primary && dut[i].emitted_primary) {
            for (uint32_t c = 0; c < V4_DIM; ++c) {
                float d = std::fabs(ref[i].primary_z_fp32[c] - dut[i].primary_z_fp32[c]);
                if (d > pr.max_abs_diff) pr.max_abs_diff = d;
            }
        }
        if (ref[i].emitted_alt && dut[i].emitted_alt) {
            for (uint32_t c = 0; c < V4_DIM; ++c) {
                float d = std::fabs(ref[i].alt_z_fp32[c] - dut[i].alt_z_fp32[c]);
                if (d > pr.max_abs_diff) pr.max_abs_diff = d;
            }
        }
    }
    pr.ok = (pr.primary_mismatches == 0 && pr.alt_mismatches == 0 &&
             pr.park_mismatches == 0 && pr.primed_mask_mismatches == 0 &&
             pr.parent_mismatches == 0 && pr.max_abs_diff <= tol);
}

}  // namespace

int main(int argc, char** argv) {
    ProbeArgs args = parse_args(argc, argv);

    // 1. Real geometry fixture + C4 non-Matryoshka guard
    GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1, 1);
    GeometryFixture fix;
    std::string err;
    if (!load_geometry_fixture(args.fixture, geom, fix, &err)) {
        std::fprintf(stderr, "ERROR loading fixture %s: %s\n", args.fixture.c_str(), err.c_str());
        return 1;
    }

    GeometryProfile bad_non_mat;
    bad_non_mat.is_matryoshka = false;
    bad_non_mat.proj32_mode = Proj32Mode::IDENTITY_SLICE_SCALED;
    bad_non_mat.key.dim = V4_DIM;
    std::string c4_err;
    const bool c4_guard_ok = !bad_non_mat.validate(&c4_err);

    // Init target backend (and CPU oracle backend if available)
    auto dut = make_backend(args.backend, &err);
    if (!dut) {
        std::fprintf(stderr, "ERROR creating backend '%s': %s\n", args.backend.c_str(), err.c_str());
        return 1;
    }

    uint32_t max_b = 1;
    for (uint32_t b : args.buckets) max_b = std::max(max_b, b);
    BackendInitConfig cfg;
    cfg.device_index    = args.device;
    cfg.n_slabs         = 4u;
    cfg.rows_per_slab   = std::max<uint32_t>(8192u, max_b * 2u);
    cfg.max_model_slots = 4u;
    cfg.max_batch_items = max_b;
    cfg.headroom_bytes  = 512ULL * 1024ULL * 1024ULL;
    cfg.lease_cap_bytes = 0;  // backend dynamic safe default (<= 6 GiB CUDA / <= 4 GiB Metal)

    if (!dut->init(cfg, &err)) {
        std::fprintf(stderr, "ERROR initializing backend '%s': %s\n", args.backend.c_str(), err.c_str());
        return 1;
    }

    std::unique_ptr<IBatchBackend> cpu_ref;
#ifdef V4_PROBE_HAS_CPU
    if (args.backend != "cpu") {
        cpu_ref = create_cpu_backend();
        BackendInitConfig ccfg = cfg;
        ccfg.device_index = 0;
        if (!cpu_ref->init(ccfg, &err)) {
            std::fprintf(stderr, "ERROR initializing cpu oracle: %s\n", err.c_str());
            return 1;
        }
    }
#endif

    // Prepare slab 0 with fixture vectors + 1 poisoned NaN row at index n_items
    const uint32_t n = fix.n_items;
    const uint64_t slab0_gen = 7ULL;
    std::vector<ActId> slab0_ids(n + 1u);
    std::vector<uint16_t> slab0_z(static_cast<size_t>(n + 1u) * V4_DIM);
    for (uint32_t i = 0; i < n; ++i) {
        slab0_ids[i] = ActId{1, static_cast<uint64_t>(i) + 1ULL};
        for (uint32_t c = 0; c < V4_DIM; ++c) {
            slab0_z[static_cast<size_t>(i) * V4_DIM + c] =
                v4_f32_to_f16(fix.vectors_256[static_cast<size_t>(i) * V4_DIM + c]);
        }
    }
    const uint32_t nan_row = n;
    slab0_ids[nan_row] = ActId{1, static_cast<uint64_t>(nan_row) + 1ULL};
    for (uint32_t c = 0; c < V4_DIM; ++c) {
        slab0_z[static_cast<size_t>(nan_row) * V4_DIM + c] = v4_f32_to_f16(0.0f);
    }
    slab0_z[static_cast<size_t>(nan_row) * V4_DIM] = 0x7E00u;  // FP16 quiet NaN

    ModelWeightsPacket model;
    fill_test_model(model);

    if (!dut->upload_proj32(geom, &err) ||
        !dut->upload_model(0, model, &err) ||
        !dut->upload_slab_meta_and_rows(0, slab0_gen, n + 1u, 0, n + 1u, slab0_ids.data(), slab0_z.data(), &err)) {
        std::fprintf(stderr, "ERROR uploading data to '%s': %s\n", args.backend.c_str(), err.c_str());
        return 1;
    }
    if (cpu_ref) {
        if (!cpu_ref->upload_proj32(geom, &err) ||
            !cpu_ref->upload_model(0, model, &err) ||
            !cpu_ref->upload_slab_meta_and_rows(0, slab0_gen, n + 1u, 0, n + 1u, slab0_ids.data(), slab0_z.data(), &err)) {
            std::fprintf(stderr, "ERROR uploading data to cpu oracle: %s\n", err.c_str());
            return 1;
        }
    }

    // 2. Stale hint rejection test (gen mismatch, ActId mismatch, out-of-bounds row)
    std::vector<PreparedContextItem> bad_items(3);
    bad_items[0] = make_item(0, n, slab0_ids, slab0_gen + 1u);  // wrong gen
    bad_items[1] = make_item(1, n, slab0_ids, slab0_gen);
    bad_items[1].frontier.head_act_id = ActId{99, 999};         // wrong ActId
    bad_items[2] = make_item(2, n, slab0_ids, slab0_gen);
    bad_items[2].frontier.head_hint.row_idx = n + 500u;         // out of valid_len

    PreparedWorkQueueDescriptor bad_desc{};
    bad_desc.batch_id = 1;
    bad_desc.ready_count = 3;
    bad_desc.bucket_size = 3;
    bad_desc.pred_law = PredLaw::P0;
    bad_desc.sel_law = SelLaw::T0;
    bad_desc.output_slab_id = 1;
    bad_desc.output_capacity = 64;
    std::vector<BatchOutputItem> bad_out(3);
    BatchProfileStats bad_stats{};
    SlabReadLease lease0{0u, slab0_gen, 1ULL, 1u, 1u};
    dut->execute_batch(bad_desc, bad_items.data(), &lease0, 1u, bad_out.data(), &bad_stats, &err);
    const bool stale_ok = (bad_stats.stale_hint_misses >= 3u) &&
                          (bad_out[0].emitted_primary == 0u) &&
                          (bad_out[1].emitted_primary == 0u) &&
                          (bad_out[2].emitted_primary == 0u);

    // 3. Nonfinite NaN rejection test
    std::vector<PreparedContextItem> nan_items(1);
    nan_items[0] = make_item(0, n, slab0_ids, slab0_gen);
    nan_items[0].frontier.head_act_id = slab0_ids[nan_row];
    nan_items[0].frontier.head_hint = PhysHint{0u, nan_row, slab0_gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0u};
    bad_desc.batch_id = 2;
    bad_desc.ready_count = 1;
    std::vector<BatchOutputItem> nan_out(1);
    BatchProfileStats nan_stats{};
    dut->execute_batch(bad_desc, nan_items.data(), &lease0, 1u, nan_out.data(), &nan_stats, &err);
    const bool nonfinite_ok = (nan_stats.nonfinite_rejects == 1u) &&
                              (nan_out[0].nonfinite_rejected == 1u) &&
                              (nan_out[0].emitted_primary == 0u);

    // 4. Parity sweep across P0, P1, P2a, P2b+H, T0, T1 (B=32)
    struct CaseDef { const char* label; PredLaw p; SelLaw s; uint8_t tang; };
    const CaseDef cases[] = {
        {"P0_T0",      PredLaw::P0,  SelLaw::T0, 0},
        {"P0_T1_tang", PredLaw::P0,  SelLaw::T1, 1},
        {"P1_T0",      PredLaw::P1,  SelLaw::T0, 0},
        {"P1_T1",      PredLaw::P1,  SelLaw::T1, 0},
        {"P2a_T1",     PredLaw::P2A, SelLaw::T1, 0},
        {"P2bH_T1",    PredLaw::P2B, SelLaw::T1, 0},
    };
    const uint32_t parity_n = 32u;
    std::vector<PreparedContextItem> p_items(parity_n);
    for (uint32_t i = 0; i < parity_n; ++i) p_items[i] = make_item(i, n, slab0_ids, slab0_gen);

    std::vector<ParityResult> parity_results;
    for (const auto& c : cases) {
        PreparedWorkQueueDescriptor d{};
        d.batch_id = 100;
        d.ready_count = parity_n;
        d.bucket_size = parity_n;
        d.batch_lifetime_ms = 1000;
        d.pred_law = c.p;
        d.sel_law = c.s;
        d.feature_law = FeatureLaw::F1;
        d.tangent_control = c.tang;
        d.output_slab_id = 1;
        d.output_capacity = parity_n * 2u;
        d.mod.m[0] = 0.2f;  d.mod.m[1] = 0.15f; d.mod.m[2] = -0.25f;
        d.mod.m[3] = 0.3f;  d.mod.m[4] = 0.1f;  d.mod.m[5] = 0.35f;

        std::vector<BatchOutputItem> out_dut(parity_n);
        BatchProfileStats st_dut{};
        if (!dut->execute_batch(d, p_items.data(), &lease0, 1u, out_dut.data(), &st_dut, &err)) {
            std::fprintf(stderr, "ERROR parity batch %s failed: %s\n", c.label, err.c_str());
            return 1;
        }
        ParityResult pr;
        pr.label = c.label;
        pr.gpu_kernel_ms = st_dut.stage_compute_ms;
        pr.gpu_total_ms = st_dut.total_ms;
        if (cpu_ref) {
            std::vector<BatchOutputItem> out_ref(parity_n);
            BatchProfileStats st_ref{};
            if (!cpu_ref->execute_batch(d, p_items.data(), &lease0, 1u, out_ref.data(), &st_ref, &err)) {
                std::fprintf(stderr, "ERROR cpu parity batch %s failed: %s\n", c.label, err.c_str());
                return 1;
            }
            compare_outputs(out_ref, out_dut, pr, 1e-4f);
        } else {
            pr.ok = true;
        }
        parity_results.push_back(pr);
    }

    // 5. Bucket timing sweep (P1_T1)
    dut->reset_telemetry();
    std::vector<BucketResult> bucket_results;
    for (uint32_t b : args.buckets) {
        std::vector<PreparedContextItem> b_items(b);
        for (uint32_t i = 0; i < b; ++i) b_items[i] = make_item(i, n, slab0_ids, slab0_gen);
        PreparedWorkQueueDescriptor d{};
        d.batch_id = 200 + b;
        d.ready_count = b;
        d.bucket_size = b;
        d.batch_lifetime_ms = 2000;
        d.pred_law = PredLaw::P1;
        d.sel_law = SelLaw::T1;
        d.feature_law = FeatureLaw::F1;
        d.output_slab_id = 2;
        d.output_capacity = b * 2u;
        std::vector<BatchOutputItem> out_b(b);
        BatchProfileStats st{};
        // Warmup 1x
        dut->execute_batch(d, b_items.data(), &lease0, 1u, out_b.data(), &st, &err);
        // Timed run
        if (!dut->execute_batch(d, b_items.data(), &lease0, 1u, out_b.data(), &st, &err)) {
            std::fprintf(stderr, "ERROR bucket %u failed: %s\n", b, err.c_str());
            return 1;
        }
        BucketResult br;
        br.bucket = b;
        br.upload_ms = st.stage_upload_ms;
        br.compute_ms = st.stage_compute_ms;
        br.publish_ms = st.stage_publish_ms;
        br.total_ms = st.total_ms;
        br.items_per_sec = (st.total_ms > 0.0) ? (b * 1000.0 / st.total_ms) : 0.0;
        br.bytes_h2d = st.bytes_h2d;
        br.bytes_d2h = st.bytes_d2h;
        br.regs_per_thread = st.registers_per_thread;
        br.local_spill_bytes = st.local_spill_bytes;
        br.occupancy_est = st.occupancy_est;
        bucket_results.push_back(br);
    }

    BackendTelemetry tel = dut->query_telemetry();
    DeviceMetrics dm = dut->query_device_metrics();
    bool all_parity_ok = true;
    for (const auto& pr : parity_results) all_parity_ok = all_parity_ok && pr.ok;
    bool all_ok = c4_guard_ok && stale_ok && nonfinite_ok && all_parity_ok;

    // Build JSON report
    std::ostringstream js;
    js << "{\n"
       << "  \"backend\": \"" << dm.backend_name << "\",\n"
       << "  \"device_index\": " << args.device << ",\n"
       << "  \"device_name\": \"" << dm.device_name << "\",\n"
       << "  \"fixture_path\": \"" << args.fixture << "\",\n"
       << "  \"fixture_sha256\": \"" << fix.sha256_hex << "\",\n"
       << "  \"fixture_n_items\": " << fix.n_items << ",\n"
       << "  \"unified_memory\": " << (dm.unified_memory ? "true" : "false") << ",\n"
       << "  \"vram_total_bytes\": " << dm.vram_total_bytes << ",\n"
       << "  \"vram_free_bytes\": " << dm.vram_free_bytes << ",\n"
       << "  \"vram_allocated_bytes\": " << dm.vram_allocated_bytes << ",\n"
       << "  \"lease_cap_bytes\": " << dm.lease_cap_bytes << ",\n"
       << "  \"c4_non_matryoshka_guard_ok\": " << (c4_guard_ok ? "true" : "false") << ",\n"
       << "  \"stale_hint_rejection_ok\": " << (stale_ok ? "true" : "false") << ",\n"
       << "  \"nonfinite_rejection_ok\": " << (nonfinite_ok ? "true" : "false") << ",\n"
       << "  \"all_ok\": " << (all_ok ? "true" : "false") << ",\n"
       << "  \"parity\": [\n";
    for (size_t i = 0; i < parity_results.size(); ++i) {
        const auto& pr = parity_results[i];
        js << "    {\"case\": \"" << pr.label << "\", \"ok\": " << (pr.ok ? "true" : "false")
           << ", \"max_abs_diff\": " << pr.max_abs_diff
           << ", \"primary_mismatches\": " << pr.primary_mismatches
           << ", \"alt_mismatches\": " << pr.alt_mismatches
           << ", \"park_mismatches\": " << pr.park_mismatches
           << ", \"primed_mask_mismatches\": " << pr.primed_mask_mismatches
           << ", \"parent_mismatches\": " << pr.parent_mismatches
           << ", \"compute_ms\": " << pr.gpu_kernel_ms
           << ", \"total_ms\": " << pr.gpu_total_ms << "}"
           << (i + 1 < parity_results.size() ? "," : "") << "\n";
    }
    js << "  ],\n  \"buckets\": [\n";
    for (size_t i = 0; i < bucket_results.size(); ++i) {
        const auto& br = bucket_results[i];
        js << "    {\"bucket\": " << br.bucket
           << ", \"upload_ms\": " << br.upload_ms
           << ", \"compute_ms\": " << br.compute_ms
           << ", \"publish_ms\": " << br.publish_ms
           << ", \"total_ms\": " << br.total_ms
           << ", \"items_per_sec\": " << br.items_per_sec
           << ", \"bytes_h2d\": " << br.bytes_h2d
           << ", \"bytes_d2h\": " << br.bytes_d2h
           << ", \"regs_per_thread\": " << br.regs_per_thread
           << ", \"local_spill_bytes\": " << br.local_spill_bytes
           << ", \"occupancy_est\": " << br.occupancy_est << "}"
           << (i + 1 < bucket_results.size() ? "," : "") << "\n";
    }
    js << "  ],\n  \"telemetry\": {\n"
       << "    \"submitted_items\": " << tel.submitted_items << ",\n"
       << "    \"evaluated_candidates\": " << tel.evaluated_candidates << ",\n"
       << "    \"emitted_primary\": " << tel.emitted_primary << ",\n"
       << "    \"emitted_alt\": " << tel.emitted_alt << ",\n"
       << "    \"discarded_nonfinite\": " << tel.discarded_nonfinite << ",\n"
       << "    \"discarded_stale\": " << tel.discarded_stale << ",\n"
       << "    \"parked_items\": " << tel.parked_items << ",\n"
       << "    \"batches_submitted\": " << tel.batches_submitted << ",\n"
       << "    \"batches_completed\": " << tel.batches_completed << ",\n"
       << "    \"batches_inflight_max\": " << tel.batches_inflight_max << ",\n"
       << "    \"overlap_batches\": " << tel.overlap_batches << ",\n"
       << "    \"host_prep_ms\": " << tel.host_prep_ms << ",\n"
       << "    \"h2d_ms\": " << tel.h2d_ms << ",\n"
       << "    \"kernel_ms\": " << tel.kernel_ms << ",\n"
       << "    \"d2h_ms\": " << tel.d2h_ms << ",\n"
       << "    \"poll_wait_ms\": " << tel.poll_wait_ms << ",\n"
       << "    \"h2d_bytes\": " << tel.h2d_bytes << ",\n"
       << "    \"h2d_bytes_raw_equiv\": " << tel.h2d_bytes_raw_equiv << ",\n"
       << "    \"d2h_bytes\": " << tel.d2h_bytes << ",\n"
       << "    \"poll_calls\": " << tel.poll_calls << ",\n"
       << "    \"poll_not_ready\": " << tel.poll_not_ready << ",\n"
       << "    \"batch_size_hist\": [";
    for (uint32_t hi = 0; hi < kBatchHistBuckets; ++hi) {
        js << tel.batch_size_hist[hi] << (hi + 1u < kBatchHistBuckets ? ", " : "");
    }
    js << "]\n  }";

    // Optional --scale-probe: B = 1024, 4096, 8192, 16384, 32768 within VRAM lease cap
    if (args.scale_probe) {
        const uint32_t scale_bs[] = {1024u, 4096u, 8192u, 16384u, 32768u};
        js << ",\n  \"scale_probe\": [\n";
        for (size_t si = 0; si < 5; ++si) {
            const uint32_t sb = scale_bs[si];
            auto sp_be = make_backend(args.backend, &err);
            BackendInitConfig scfg;
            scfg.device_index    = args.device;
            scfg.n_slabs         = 4u;
            scfg.rows_per_slab   = std::max<uint32_t>(8192u, sb * 2u);
            scfg.max_model_slots = 4u;
            scfg.max_batch_items = sb;
            scfg.headroom_bytes  = 512ULL * 1024ULL * 1024ULL;
            scfg.lease_cap_bytes = 0;
            std::string serr;
            if (!sp_be || !sp_be->init(scfg, &serr)) {
                js << "    {\"bucket\": " << sb << ", \"skipped\": true, \"reason\": \"" << serr << "\"}"
                   << (si + 1 < 5 ? "," : "") << "\n";
                continue;
            }
            std::vector<ActId> sp_ids(n);
            std::vector<uint16_t> sp_z(static_cast<size_t>(n) * V4_DIM);
            for (uint32_t i = 0; i < n; ++i) {
                sp_ids[i] = slab0_ids[i];
                for (uint32_t c = 0; c < V4_DIM; ++c) sp_z[static_cast<size_t>(i) * V4_DIM + c] = slab0_z[static_cast<size_t>(i) * V4_DIM + c];
            }
            sp_be->upload_proj32(geom, &serr);
            sp_be->upload_model(0, model, &serr);
            sp_be->upload_slab_meta_and_rows(0, slab0_gen, n, 0, n, sp_ids.data(), sp_z.data(), &serr);
            std::vector<PreparedContextItem> sitems(sb);
            for (uint32_t i = 0; i < sb; ++i) sitems[i] = make_item(i, n, sp_ids, slab0_gen);
            PreparedWorkQueueDescriptor sd{};
            sd.batch_id = 900 + sb;
            sd.ready_count = sb;
            sd.bucket_size = sb;
            sd.pred_law = PredLaw::P1;
            sd.sel_law = SelLaw::T1;
            sd.feature_law = FeatureLaw::F1;
            sd.output_slab_id = 2;
            sd.output_capacity = sb * 2u;
            std::vector<BatchOutputItem> sout(sb);
            BatchProfileStats sst{};
            sp_be->execute_batch(sd, sitems.data(), &lease0, 1u, sout.data(), &sst, &serr);  // warmup
            if (!sp_be->execute_batch(sd, sitems.data(), &lease0, 1u, sout.data(), &sst, &serr)) {
                js << "    {\"bucket\": " << sb << ", \"skipped\": true, \"reason\": \"" << serr << "\"}"
                   << (si + 1 < 5 ? "," : "") << "\n";
                continue;
            }
            const double bw_gbps = (sst.total_ms > 0.0)
                                       ? (static_cast<double>(sst.bytes_h2d + sst.bytes_d2h) / (sst.total_ms * 1e6))
                                       : 0.0;
            const double ips = (sst.total_ms > 0.0) ? (sb * 1000.0 / sst.total_ms) : 0.0;
            js << "    {\"bucket\": " << sb
               << ", \"skipped\": false"
               << ", \"upload_ms\": " << sst.stage_upload_ms
               << ", \"compute_ms\": " << sst.stage_compute_ms
               << ", \"publish_ms\": " << sst.stage_publish_ms
               << ", \"total_ms\": " << sst.total_ms
               << ", \"items_per_sec\": " << ips
               << ", \"eff_bw_gbps\": " << bw_gbps
               << ", \"vram_allocated_bytes\": " << sst.vram_allocated_bytes
               << ", \"regs_per_thread\": " << sst.registers_per_thread
               << ", \"local_spill_bytes\": " << sst.local_spill_bytes
               << ", \"occupancy_est\": " << sst.occupancy_est << "}"
               << (si + 1 < 5 ? "," : "") << "\n";
        }
        js << "  ]";
    }
    js << "\n}\n";

    std::printf("%s", js.str().c_str());
    if (!args.json_out.empty()) {
        std::ofstream ofs(args.json_out);
        if (ofs) ofs << js.str();
        else std::fprintf(stderr, "WARN: failed to write %s\n", args.json_out.c_str());
    }
    return all_ok ? 0 : 2;
}
