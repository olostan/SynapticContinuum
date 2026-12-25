// SynapticContinuum V4 — Focused test for DecodeStatus (DEGENERATE_NORM vs NONFINITE).
// Verifies that finite-input antipodal cancellation (||z + d|| < V4_NORM_EPS)
// lawfully rejects only that candidate without setting nonfinite_rejected or
// incrementing nonfinite_rejects, while genuine NaN/Inf inputs still trigger
// nonfinite_rejected == 1 and nonfinite_rejects >= 1.

#include "backends/backend_iface.hpp"
#include "backends/cpu_backend.hpp"
#ifdef V4_WITH_CUDA
#include "backends/cuda_backend.hpp"
#endif
#include "common/v4_geometry.hpp"
#include "common/v4_math_hd.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace v4;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void make_basis_vec(uint32_t idx, float out[V4_DIM]) {
    std::memset(out, 0, V4_DIM * sizeof(float));
    out[idx % V4_DIM] = 1.0f;
}

void test_math_primitives() {
    float z[V4_DIM], d[V4_DIM], out[V4_DIM];
    make_basis_vec(0, z);

    // 1. Valid normalize
    check(v4_normalize_status(z, out, V4_DIM) == DecodeStatus::OK,
          "v4_normalize_status(unit) == OK");
    check(v4_normalize_safe(z, out, V4_DIM),
          "v4_normalize_safe(unit) == true");

    // 2. Zero vector -> DEGENERATE_NORM
    std::memset(d, 0, sizeof(d));
    check(v4_normalize_status(d, out, V4_DIM) == DecodeStatus::DEGENERATE_NORM,
          "v4_normalize_status(zero) == DEGENERATE_NORM");
    check(!v4_normalize_safe(d, out, V4_DIM),
          "v4_normalize_safe(zero) == false");

    // 3. NaN / Inf / overflow -> NONFINITE
    d[0] = std::numeric_limits<float>::quiet_NaN();
    check(v4_normalize_status(d, out, V4_DIM) == DecodeStatus::NONFINITE,
          "v4_normalize_status(NaN) == NONFINITE");
    d[0] = std::numeric_limits<float>::infinity();
    check(v4_normalize_status(d, out, V4_DIM) == DecodeStatus::NONFINITE,
          "v4_normalize_status(Inf) == NONFINITE");
    d[0] = 1e20f;
    check(v4_normalize_status(d, out, V4_DIM) == DecodeStatus::NONFINITE,
          "v4_normalize_status(overflow n2) == NONFINITE");

    // 4. Antipodal cancellation d = -z (finite inputs, ||z + d|| == 0)
    for (uint32_t i = 0; i < V4_DIM; ++i) d[i] = -z[i];
    check(v4_decode_ambient_status(z, d, out) == DecodeStatus::DEGENERATE_NORM,
          "v4_decode_ambient_status(z, -z) == DEGENERATE_NORM");
    check(!v4_decode_ambient(z, d, out),
          "v4_decode_ambient(z, -z) == false");
    check(v4_decode_step_status(z, d, false, out) == DecodeStatus::DEGENERATE_NORM,
          "v4_decode_step_status(z, -z, ambient) == DEGENERATE_NORM");

    // 5. NaN / Inf in z or d -> NONFINITE
    float z_nan[V4_DIM];
    std::memcpy(z_nan, z, sizeof(z));
    z_nan[3] = std::numeric_limits<float>::quiet_NaN();
    std::memset(d, 0, sizeof(d));
    check(v4_decode_step_status(z_nan, d, false, out) == DecodeStatus::NONFINITE,
          "v4_decode_step_status(NaN z, 0, ambient) == NONFINITE");
    check(v4_decode_step_status(z_nan, d, true, out) == DecodeStatus::NONFINITE,
          "v4_decode_step_status(NaN z, 0, tangent) == NONFINITE");
    d[5] = std::numeric_limits<float>::infinity();
    check(v4_decode_step_status(z, d, false, out) == DecodeStatus::NONFINITE,
          "v4_decode_step_status(z, Inf d, ambient) == NONFINITE");
    check(v4_decode_step_status(z, d, true, out) == DecodeStatus::NONFINITE,
          "v4_decode_step_status(z, Inf d, tangent) == NONFINITE");

    std::printf("[PASS] math primitives\n");
}

void run_backend_tests(IBatchBackend& backend, const char* label, int device_id) {
    BackendInitConfig cfg;
    cfg.device_index = device_id;
    cfg.n_slabs = 2;
    cfg.rows_per_slab = 32;
    cfg.max_model_slots = 2;
    cfg.lease_cap_bytes = 256ULL * 1024ULL * 1024ULL;

    std::string err;
    if (!backend.init(cfg, &err)) {
        std::fprintf(stderr, "FAIL: %s init: %s\n", label, err.c_str());
        ++g_failures;
        return;
    }

    GeometryProfile geom;
    geom.init_matryoshka_identity_scaled();
    if (!backend.upload_proj32(geom, &err)) {
        std::fprintf(stderr, "FAIL: %s upload_proj32: %s\n", label, err.c_str());
        ++g_failures;
        backend.shutdown();
        return;
    }

    // Upload a single unit head vector e_0 at slab 0, row 0, gen 1.
    float z0[V4_DIM];
    make_basis_vec(0, z0);
    uint16_t z0_fp16[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) z0_fp16[i] = v4_f32_to_f16(z0[i]);
    const ActId head_id{100ULL, 1ULL};
    check(backend.upload_slab_meta_and_rows(0, 1ULL, 1, 0, 1, &head_id, z0_fp16, &err),
          "upload slab head row");

    SlabReadLease lease;
    lease.slab_id = 0;
    lease.epoch_gen = 1ULL;
    lease.flags = 1u;

    auto make_base_item = [&]() {
        PreparedContextItem it{};
        it.frontier.head_act_id = head_id;
        it.frontier.head_hint.slab_id = 0;
        it.frontier.head_hint.row_idx = 0;
        it.frontier.head_hint.expected_gen = 1ULL;
        it.frontier.head_hint.flags = PHYS_HINT_VALID;
        it.horizon_ms = 10.0f;
        it.horizon_known = 1u;
        it.model_slot_idx = 0u;
        return it;
    };

    auto make_desc = [&](PredLaw pred, uint32_t batch_id) {
        PreparedWorkQueueDescriptor desc{};
        desc.batch_id = batch_id;
        desc.ready_count = 1u;
        desc.pred_law = pred;
        desc.sel_law = SelLaw::T0;
        desc.feature_law = FeatureLaw::F1;
        desc.tangent_control = 0u;
        desc.shadow_only = 1u;
        desc.output_slab_id = V4_NO_SLOT;
        desc.output_row_offset = 0u;
        desc.output_capacity = 0u;
        desc.cadence_c0_ms = 1.0f;
        desc.t1_alt_margin = 0.15f;
        return desc;
    };

    BatchOutputItem out{};
    BatchProfileStats stats{};

    // Case A: P0 exact antipodal cancellation d = -z -> PARKED, nonfinite_rejected == 0
    {
        PreparedContextItem it = make_base_item();
        it.has_recent_disp = 1u;
        it.recent_dt_ms = 10.0f;
        for (uint32_t i = 0; i < V4_DIM; ++i) it.recent_disp[i] = -z0[i];
        auto desc = make_desc(PredLaw::P0, 1);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P0 antipodal execute_batch");
        check(out.emitted_primary == 0u, "P0 antipodal emitted_primary == 0");
        check(out.new_status == FrontierStatus::PARKED, "P0 antipodal PARKED");
        check(out.nonfinite_rejected == 0u, "P0 antipodal nonfinite_rejected == 0");
        check(stats.nonfinite_rejects == 0u, "P0 antipodal stats.nonfinite_rejects == 0");
    }

    // Case B: P1 sole antipodal cancellation -> PARKED, nonfinite_rejected == 0
    {
        PreparedContextItem it = make_base_item();
        auto& pc = it.p1_candidates[0];
        pc.valid = 1u;
        pc.dt_ms = 10.0f;
        pc.score = 0.8f;
        // z_inline = e_0, y_inline = 0 => d = y - z = -e_0
        std::memcpy(pc.z_inline, z0, sizeof(z0));
        std::memset(pc.y_inline, 0, sizeof(pc.y_inline));
        auto desc = make_desc(PredLaw::P1, 2);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P1 sole antipodal execute_batch");
        check(out.emitted_primary == 0u, "P1 sole antipodal emitted_primary == 0");
        check(out.new_status == FrontierStatus::PARKED, "P1 sole antipodal PARKED");
        check(out.nonfinite_rejected == 0u, "P1 sole antipodal nonfinite_rejected == 0");
        check(stats.nonfinite_rejects == 0u, "P1 sole antipodal stats.nonfinite_rejects == 0");
    }

    // Case C: P1 antipodal candidate 0 paired with valid sibling candidate 1 -> cand 1 wins
    {
        PreparedContextItem it = make_base_item();
        auto& p0 = it.p1_candidates[0];
        p0.valid = 1u;
        p0.dt_ms = 10.0f;
        p0.score = 0.9f;
        std::memcpy(p0.z_inline, z0, sizeof(z0));
        std::memset(p0.y_inline, 0, sizeof(p0.y_inline));

        auto& p1 = it.p1_candidates[1];
        p1.valid = 1u;
        p1.dt_ms = 10.0f;
        p1.score = 0.6f;
        std::memset(p1.z_inline, 0, sizeof(p1.z_inline));
        make_basis_vec(1, p1.y_inline);

        auto desc = make_desc(PredLaw::P1, 3);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P1 antipodal+valid execute_batch");
        check(out.emitted_primary == 1u, "P1 antipodal+valid emitted_primary == 1");
        check((out.selected_cand_packed & 0xFFFFu) == 1u, "P1 antipodal+valid winner == cand 1");
        check(out.nonfinite_rejected == 0u, "P1 antipodal+valid nonfinite_rejected == 0");
        check(stats.nonfinite_rejects == 0u, "P1 antipodal+valid stats.nonfinite_rejects == 0");
    }

    // Upload valid P2B model (zero weights -> d = 0 -> out = z0, valid cand 0)
    auto model = std::make_unique<ModelWeightsPacket>();
    model->zero_init();
    model->has_p2b_interaction = 1u;
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) model->normalizer_std[j] = 1.0f;
    check(backend.upload_model(0, *model, &err), "upload valid P2B model");

    // Case D: P2B valid cand 0 + P1 antipodal candidate -> P2B cand 0 wins, NOT aborted
    {
        PreparedContextItem it = make_base_item();
        auto& p0 = it.p1_candidates[0];
        p0.valid = 1u;
        p0.dt_ms = 10.0f;
        p0.score = 0.95f;
        std::memcpy(p0.z_inline, z0, sizeof(z0));
        std::memset(p0.y_inline, 0, sizeof(p0.y_inline));

        auto desc = make_desc(PredLaw::P2B, 4);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P2B valid + P1 antipodal execute_batch");
        check(out.emitted_primary == 1u, "P2B valid + P1 antipodal emitted_primary == 1");
        check((out.selected_cand_packed & 0xFFFFu) == 0u, "P2B valid + P1 antipodal winner == cand 0");
        check(out.nonfinite_rejected == 0u, "P2B valid + P1 antipodal nonfinite_rejected == 0");
        check(stats.nonfinite_rejects == 0u, "P2B valid + P1 antipodal stats.nonfinite_rejects == 0");
    }

    // Case E: P0 genuine NaN in recent_disp -> nonfinite_rejected == 1
    {
        PreparedContextItem it = make_base_item();
        it.has_recent_disp = 1u;
        it.recent_dt_ms = 10.0f;
        it.recent_disp[0] = std::numeric_limits<float>::quiet_NaN();
        auto desc = make_desc(PredLaw::P0, 5);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P0 NaN execute_batch");
        check(out.emitted_primary == 0u, "P0 NaN emitted_primary == 0");
        check(out.nonfinite_rejected == 1u, "P0 NaN nonfinite_rejected == 1");
        check(stats.nonfinite_rejects >= 1u, "P0 NaN stats.nonfinite_rejects >= 1");
    }

    // Case F: P0 genuine Inf in recent_disp -> nonfinite_rejected == 1
    {
        PreparedContextItem it = make_base_item();
        it.has_recent_disp = 1u;
        it.recent_dt_ms = 10.0f;
        it.recent_disp[2] = std::numeric_limits<float>::infinity();
        auto desc = make_desc(PredLaw::P0, 6);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P0 Inf execute_batch");
        check(out.emitted_primary == 0u, "P0 Inf emitted_primary == 0");
        check(out.nonfinite_rejected == 1u, "P0 Inf nonfinite_rejected == 1");
        check(stats.nonfinite_rejects >= 1u, "P0 Inf stats.nonfinite_rejects >= 1");
    }

    // Case G: P2B genuine NaN in model bias -> nonfinite_rejected == 1
    {
        model->b[0] = std::numeric_limits<float>::quiet_NaN();
        check(backend.upload_model(1, *model, &err), "upload NaN P2B model");
        PreparedContextItem it = make_base_item();
        it.model_slot_idx = 1u;
        auto desc = make_desc(PredLaw::P2B, 7);
        check(backend.execute_batch(desc, &it, &lease, 1, &out, &stats, &err),
              "P2B NaN execute_batch");
        check(out.emitted_primary == 0u, "P2B NaN emitted_primary == 0");
        check(out.nonfinite_rejected == 1u, "P2B NaN nonfinite_rejected == 1");
        check(stats.nonfinite_rejects >= 1u, "P2B NaN stats.nonfinite_rejects >= 1");
    }

    backend.shutdown();
    std::printf("[PASS] backend=%s (device=%d) decode status checks\n", label, device_id);
}

}  // namespace

int main() {
    test_math_primitives();

    {
        auto cpu = create_cpu_backend();
        run_backend_tests(*cpu, "cpu", 0);
    }

#ifdef V4_WITH_CUDA
    // Both GPUs are used: lease them up front, in order.
    if (const int rc = cuda_reserve_gpus({0, 1})) return rc;
    {
        auto cuda1 = create_cuda_backend();
        run_backend_tests(*cuda1, "cuda", 1);
    }
    {
        auto cuda0 = create_cuda_backend();
        run_backend_tests(*cuda0, "cuda", 0);
    }
#endif

    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL DECODE STATUS TESTS PASSED\n");
    return 0;
}
