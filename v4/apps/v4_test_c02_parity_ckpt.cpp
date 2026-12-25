// SynapticContinuum V4 Campaign 02 — Gen-2 Parity (CPU/CUDA/Metal) & V4C2 Checkpoint Test.
// Verifies:
//   1. Exact F2 (704D) P2a and P2b (+ optional H residual) parity across CPU, CUDA (cuda:1 & cuda:0),
//      and Metal (m5) with non-zero scope, nested-scope, epistemic masses, multiscale times
//      (5s vs 5y vs pre-birth vs incompatible domain), rel_summary[8], and route_density[10].
//   2. Scope-safe P1 rejecting scope_compatible=0 and domain_compatible=0, and clamping cand_dt_ms=1.0f
//      with the 50ms floor and [0.25, 2.0] ratio clamp.
//   3. V4C2 save / restore / torn-fallback / fork round-trip including scope_store_state,
//      relation_store_state, revision_store_state, dev_world_c02_state, and explicit rejection of
//      fabricated V4C1, V4CK, and schema_version<3 headers.

#include "../backends/backend_iface.hpp"
#include "../backends/cpu_backend.hpp"
#ifdef V4_WITH_CUDA
#include "../backends/cuda_backend.hpp"
#endif
#ifdef V4_WITH_METAL
#include "../backends/metal_backend.hpp"
#endif
#include "../common/v4_batch_abi.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../runtime/checkpoint_store.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Deterministic PRNG (xorshift64*) for cross-platform identical test fixtures.
struct Rng {
    uint64_t s = 0xC02FEED123456789ULL;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    float next_f(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

void make_unit_vec(Rng& rng, float out[v4::V4_DIM]) {
    double n2 = 0.0;
    for (uint32_t i = 0; i < v4::V4_DIM; ++i) {
        float v = rng.next_f(-1.0f, 1.0f);
        out[i] = v;
        n2 += static_cast<double>(v) * static_cast<double>(v);
    }
    float inv = 1.0f / static_cast<float>(std::sqrt(n2));
    for (uint32_t i = 0; i < v4::V4_DIM; ++i) out[i] *= inv;
}

void pack_fp16(const float src[v4::V4_DIM], uint16_t dst[v4::V4_DIM]) {
    for (uint32_t i = 0; i < v4::V4_DIM; ++i) dst[i] = v4::v4_f32_to_f16(src[i]);
}

bool check_eq(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    return true;
}

struct TestFixture {
    static constexpr uint32_t kNSlabs      = 2u;
    static constexpr uint32_t kRowsPerSlab = 64u;
    static constexpr uint32_t kBatchSize   = 8u;
    static constexpr uint32_t kModelSlots  = 2u;

    v4::GeometryProfile geom;
    std::vector<v4::ActId> slab_ids;
    std::vector<uint16_t> slab_z;
    v4::ModelWeightsPacket model_p2a;
    v4::ModelWeightsPacket model_p2b;
    std::vector<v4::PreparedContextItem> items_p2a;
    std::vector<v4::PreparedContextItem> items_p2b;
    std::vector<v4::PreparedContextItem> items_p1;
    v4::PreparedWorkQueueDescriptor desc_p2a;
    v4::PreparedWorkQueueDescriptor desc_p2b;
    v4::PreparedWorkQueueDescriptor desc_p1;
    v4::SlabReadLease leases[1];

    void build() {
        Rng rng(0x56344332ULL);
        geom.init_matryoshka_identity_scaled(1ULL, 1u);

        slab_ids.assign(kNSlabs * kRowsPerSlab, v4::ActId::zero());
        slab_z.assign(kNSlabs * kRowsPerSlab * v4::V4_DIM, 0u);

        for (uint32_t r = 0; r < 40u; ++r) {
            float v[v4::V4_DIM];
            make_unit_vec(rng, v);
            slab_ids[r] = v4::ActId{1ULL, 100ULL + r};
            pack_fp16(v, slab_z.data() + r * v4::V4_DIM);
        }

        auto make_hint = [&](uint32_t row) -> v4::PhysHint {
            v4::PhysHint h;
            h.slab_id = 0u;
            h.row_idx = row;
            h.expected_gen = 1ULL;
            h.flags = v4::PHYS_HINT_VALID | v4::PHYS_HINT_READONLY;
            return h;
        };

        auto fill_model = [&](v4::ModelWeightsPacket& m, bool p2b, bool with_h) {
            m.zero_init();
            m.version = p2b ? 2u : 1u;
            m.h_dim = with_h ? 16u : 0u;
            m.has_p2b_interaction = p2b ? 1u : 0u;
            m.has_h_residual = with_h ? 1u : 0u;
            for (uint32_t i = 0; i < v4::V4_DIM * v4::V4_DIM; ++i) m.W_z[i] = rng.next_f(-0.02f, 0.02f);
            for (uint32_t i = 0; i < v4::V4_DIM * v4::V4_F1_BASE_DIM; ++i) m.W_c[i] = rng.next_f(-0.01f, 0.01f);
            for (uint32_t i = 0; i < v4::V4_DIM; ++i) m.b[i] = rng.next_f(-0.05f, 0.05f);
            for (uint32_t i = 0; i < v4::V4_F1_BASE_DIM; ++i) {
                m.normalizer_mean[i] = rng.next_f(-0.1f, 0.1f);
                m.normalizer_std[i]  = rng.next_f(0.5f, 2.0f);
            }
            if (p2b) {
                for (uint32_t i = 0; i < v4::V4_DIM * v4::V4_P2_RANK; ++i) m.W_g[i] = rng.next_f(-0.03f, 0.03f);
                for (uint32_t i = 0; i < v4::V4_P2_RANK * v4::V4_DIM; ++i) m.U[i] = rng.next_f(-0.05f, 0.05f);
                for (uint32_t i = 0; i < v4::V4_P2_RANK * v4::V4_F1_BASE_DIM; ++i) m.V[i] = rng.next_f(-0.03f, 0.03f);
            }
            if (with_h) {
                for (uint32_t i = 0; i < v4::V4_DIM * v4::V4_H_MAX_DIM; ++i) m.W_h[i] = rng.next_f(-0.02f, 0.02f);
                for (uint32_t i = 0; i < v4::V4_DIM * v4::V4_P2_RANK; ++i) m.W_gh[i] = rng.next_f(-0.02f, 0.02f);
                for (uint32_t i = 0; i < v4::V4_P2_RANK * v4::V4_DIM; ++i) m.U_z[i] = rng.next_f(-0.04f, 0.04f);
                for (uint32_t i = 0; i < v4::V4_P2_RANK * v4::V4_H_MAX_DIM; ++i) m.V_h[i] = rng.next_f(-0.04f, 0.04f);
            }
        };
        fill_model(model_p2a, false, false);
        fill_model(model_p2b, true, true);

        const float rel_times_ms[6] = {
            5000.0f,                  // 5s
            60000.0f,                 // 60s
            3600000.0f,               // 1h
            5.0f * 365.25f * 86400e3f,// 5y
            -86400e3f * 1000.0f,      // ~2.7y pre-birth
            12345.0f                  // incompatible domain (should zero out!)
        };
        const uint8_t scope_kinds[8] = {0, 1, 2, 3, 4, 5, 6, 7};

        auto fill_f2_item = [&](v4::PreparedContextItem& it, uint32_t bi, uint32_t model_slot) {
            it = v4::PreparedContextItem{};
            it.frontier.traj_id = v4::TrajId{1ULL, 10ULL + bi};
            it.frontier.head_act_id = slab_ids[bi % 20u];
            it.frontier.head_hint = make_hint(bi % 20u);
            it.frontier.branch_local_steps = bi;
            it.frontier.scope_id = v4::ScopeId{1ULL, 500ULL + (bi % 3u)};
            it.frontier.time_domain_id = 1u;
            it.frontier.scope_kind = scope_kinds[bi % 8u];
            it.model_slot_idx = model_slot;
            it.horizon_ms = (bi % 2u == 0u) ? 5000.0f : (5.0f * 365.25f * 86400e3f);
            it.horizon_known = 1u;
            it.horizon_domain_compat = (bi == 5u) ? 0u : 1u;
            it.horizon_log_dt = (bi == 3u) ? v4::v4_signed_log_dt(static_cast<double>(it.horizon_ms)) : 0.0f;
            it.horizon_fine_dt = (bi == 3u) ? v4::v4_fine_lag_dt(static_cast<double>(it.horizon_ms)) : 0.0f;
            it.frontier_scope_kind = scope_kinds[(bi + 1u) % 8u];
            it.active_rel_flags = static_cast<uint8_t>(bi & 0xFFu);

            for (uint32_t k = 0; k < 8u; ++k) it.rel_summary[k] = rng.next_f(0.0f, 1.0f);
            float rsum = 0.0f;
            for (uint32_t k = 0; k < v4::V4_DISCOVERY_ROUTE_COUNT; ++k) {
                it.route_density[k] = rng.next_f(0.0f, 1.0f);
                rsum += it.route_density[k];
            }
            if (rsum > 0.0f) {
                for (uint32_t k = 0; k < v4::V4_DISCOVERY_ROUTE_COUNT; ++k) it.route_density[k] /= rsum;
            }

            // Populate 6 diverse context slots covering scope, epistemic mass, multiscale time, and domain incompat
            for (uint32_t s = 0; s < 6u; ++s) {
                auto& sr = it.slots[s];
                uint32_t r = (bi * 3u + s + 1u) % 30u;
                sr.act_id = slab_ids[r];
                sr.hint = make_hint(r);
                sr.present = 1u;
                sr.role = static_cast<v4::OccRole>(s % 5u);
                sr.discovery_route = (s == 4u) ? v4::DiscoveryRoute::RELATION_REF
                                   : (s == 5u) ? v4::DiscoveryRoute::REVISION_TARGET
                                               : static_cast<v4::DiscoveryRoute>(s % 4u);
                sr.rel_time_ms = rel_times_ms[s];
                sr.time_known = 1u;
                sr.domain_compatible = (s == 5u) ? 0u : 1u;
                // Exercise both precomputed signed_log_dt/fine_lag_dt AND rel_time_ms fallback
                if (s < 3u) {
                    sr.signed_log_dt = v4::v4_signed_log_dt(static_cast<double>(sr.rel_time_ms));
                    sr.fine_lag_dt = v4::v4_fine_lag_dt(static_cast<double>(sr.rel_time_ms));
                } else {
                    sr.signed_log_dt = 0.0f;
                    sr.fine_lag_dt = 0.0f;
                }
                sr.same_track = (s % 2u == 0u) ? 1u : 0u;
                sr.track_known = 1u;
                sr.same_scope = (s % 3u == 0u) ? 1u : 0u;
                sr.scope_nested = (s % 3u == 1u) ? 1u : 0u;
                sr.scope_kind = scope_kinds[(bi + s) % 8u];
                sr.support_mass = (s == 0u) ? 3.5f : rng.next_f(0.0f, 5.0f);
                sr.contradict_mass = (s == 1u) ? 2.0f : rng.next_f(0.0f, 4.0f);
                sr.ambiguity_mass = rng.next_f(0.0f, 1.0f);
                sr.effective_applicability = rng.next_f(0.1f, 1.0f);
                sr.relation_role_match = (s == 4u) ? 1u : 0u;
                sr.is_revision_target = (s == 5u) ? 1u : 0u;
                sr.score = rng.next_f(0.1f, 0.9f);
                sr.priming_val = rng.next_f(0.0f, 0.5f);
            }

            // H residual for P2b
            it.h_dim = 16u;
            it.h_mask = 0x5555ULL;
            for (uint32_t j = 0; j < 16u; ++j) it.h_vec[j] = rng.next_f(-0.5f, 0.5f);
            it.a1_priming[0] = rng.next_f(0.0f, 0.4f);
            it.a2_rep_hab = rng.next_f(0.0f, 0.2f);
            it.d1_disp_offset = rng.next_f(-0.1f, 0.2f);
        };

        items_p2a.resize(kBatchSize);
        items_p2b.resize(kBatchSize);
        items_p1.resize(kBatchSize);
        for (uint32_t bi = 0; bi < kBatchSize; ++bi) {
            fill_f2_item(items_p2a[bi], bi, 0u);
            fill_f2_item(items_p2b[bi], bi, 1u);

            // Scope-safe P1 fixture:
            //   cand 0: valid, scope_compatible=0 (MUST be rejected)
            //   cand 1: valid, domain_compatible=0 (MUST be rejected)
            //   cand 2: valid, scope_compatible=1, domain_compatible=1, tiny dt_ms=1.0f (floored to 50ms, ratio clamped to [0.25, 2.0])
            //   cand 3: valid, scope_compatible=1, domain_compatible=1, dt_ms=2000.0f
            auto& p1 = items_p1[bi];
            p1 = v4::PreparedContextItem{};
            p1.frontier.traj_id = v4::TrajId{1ULL, 200ULL + bi};
            p1.frontier.head_act_id = slab_ids[bi];
            p1.frontier.head_hint = make_hint(bi);
            p1.horizon_ms = 1000.0f;
            p1.horizon_known = 1u;

            for (uint32_t c = 0; c < v4::V4_P1_MAX_CANDS; ++c) {
                auto& pc = p1.p1_candidates[c];
                pc.z_act_id = slab_ids[10u + c];
                pc.z_hint = make_hint(10u + c);
                pc.y_act_id = slab_ids[20u + c];
                pc.y_hint = make_hint(20u + c);
                pc.valid = 1u;
                pc.score = (c == 0u) ? 0.99f : (c == 1u) ? 0.98f : (c == 2u) ? 0.70f : 0.65f;
                pc.dt_ms = (c == 2u) ? 1.0f : 2000.0f;
                pc.scope_compatible  = (c == 0u) ? 0u : 1u;
                pc.domain_compatible = (c == 1u) ? 0u : 1u;
                p1.p1_dt_ms[c] = pc.dt_ms;
            }
            if (bi == 0u) {
                // Item 0: ONLY incompatible candidates -> MUST park!
                p1.p1_candidates[2].valid = 0u;
                p1.p1_candidates[3].valid = 0u;
            }
        }

        auto make_desc = [&](uint64_t bid, v4::PredLaw pl, v4::FeatureLaw fl) {
            v4::PreparedWorkQueueDescriptor d;
            d.batch_id = bid;
            d.ready_count = kBatchSize;
            d.bucket_size = kBatchSize;
            d.batch_lifetime_ms = 123456ULL;
            d.pred_law = pl;
            d.sel_law = v4::SelLaw::T1;
            d.feature_law = fl;
            d.tangent_control = 0u;
            d.cadence_q_grant = 1u;
            d.output_slab_id = 1u;
            d.output_row_offset = 0u;
            d.output_capacity = 32u;
            d.shadow_only = 1u;
            for (uint32_t i = 0; i < v4::V4_M_DIM; ++i) d.mod.m[i] = 0.05f * static_cast<float>(i + 1u);
            return d;
        };
        desc_p2a = make_desc(10ULL, v4::PredLaw::P2A, v4::FeatureLaw::F1);
        desc_p2b = make_desc(20ULL, v4::PredLaw::P2B, v4::FeatureLaw::F1);
        desc_p1  = make_desc(30ULL, v4::PredLaw::P1,  v4::FeatureLaw::F1);

        leases[0].slab_id = 0u;
        leases[0].epoch_gen = 1ULL;
        leases[0].lease_id = 1ULL;
        leases[0].ref_count = 1u;
        leases[0].flags = 1u;
    }
};

struct RunResult {
    bool ok = false;
    std::vector<v4::BatchOutputItem> out_p2a;
    std::vector<v4::BatchOutputItem> out_p2b;
    std::vector<v4::BatchOutputItem> out_p1;
    v4::BatchProfileStats stats_p2b;
};

RunResult run_backend(v4::IBatchBackend& be, const TestFixture& fx, int dev_idx, const char* label) {
    RunResult rr;
    v4::BackendInitConfig cfg;
    cfg.device_index = dev_idx;
    cfg.n_slabs = TestFixture::kNSlabs;
    cfg.rows_per_slab = TestFixture::kRowsPerSlab;
    cfg.max_batch_items = TestFixture::kBatchSize;
    cfg.max_model_slots = TestFixture::kModelSlots;
    cfg.lease_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.headroom_bytes  = 256ULL * 1024ULL * 1024ULL;

    std::string err;
    if (!be.init(cfg, &err)) {
        std::cerr << "[" << label << "] init failed: " << err << "\n";
        return rr;
    }
    if (!be.upload_proj32(fx.geom, &err) ||
        !be.upload_slab_meta_and_rows(0u, 1ULL, 40u, 0u, 40u, fx.slab_ids.data(), fx.slab_z.data(), &err) ||
        !be.upload_slab_meta_and_rows(1u, 1ULL, 0u, 0u, 0u, nullptr, nullptr, &err) ||
        !be.upload_model(0u, fx.model_p2a, &err) ||
        !be.upload_model(1u, fx.model_p2b, &err)) {
        std::cerr << "[" << label << "] upload failed: " << err << "\n";
        be.shutdown();
        return rr;
    }

    rr.out_p2a.resize(TestFixture::kBatchSize);
    rr.out_p2b.resize(TestFixture::kBatchSize);
    rr.out_p1.resize(TestFixture::kBatchSize);
    v4::BatchProfileStats st_a, st_b, st_p1;
    if (!be.execute_batch(fx.desc_p2a, fx.items_p2a.data(), fx.leases, 1u, rr.out_p2a.data(), &st_a, &err) ||
        !be.execute_batch(fx.desc_p2b, fx.items_p2b.data(), fx.leases, 1u, rr.out_p2b.data(), &st_b, &err) ||
        !be.execute_batch(fx.desc_p1,  fx.items_p1.data(),  fx.leases, 1u, rr.out_p1.data(),  &st_p1, &err)) {
        std::cerr << "[" << label << "] execute_batch failed: " << err << "\n";
        be.shutdown();
        return rr;
    }
    rr.stats_p2b = st_b;
    rr.ok = true;
    be.shutdown();
    return rr;
}

float max_abs_diff_outputs(const std::vector<v4::BatchOutputItem>& a,
                           const std::vector<v4::BatchOutputItem>& b,
                           bool& exact_decisions,
                           const char* tag = "") {
    float maxd = 0.0f;
    std::string where;
    float va = 0.0f, vb = 0.0f;
    exact_decisions = true;
    if (a.size() != b.size()) {
        exact_decisions = false;
        return 1e9f;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].emitted_primary != b[i].emitted_primary ||
            a[i].emitted_alt != b[i].emitted_alt ||
            a[i].new_status != b[i].new_status ||
            a[i].selected_cand_packed != b[i].selected_cand_packed ||
            a[i].nonfinite_rejected != b[i].nonfinite_rejected) {
            exact_decisions = false;
            std::cerr << "  [dec-mismatch " << tag << " i=" << i
                      << "] ep=" << (int)a[i].emitted_primary << "/" << (int)b[i].emitted_primary
                      << " ea=" << (int)a[i].emitted_alt << "/" << (int)b[i].emitted_alt
                      << " st=" << (int)a[i].new_status << "/" << (int)b[i].new_status
                      << " sel=" << std::hex << a[i].selected_cand_packed << "/" << b[i].selected_cand_packed << std::dec
                      << " nf=" << (int)a[i].nonfinite_rejected << "/" << (int)b[i].nonfinite_rejected << "\n";
        }
        auto upd = [&](float x, float y, const char* f, size_t idx) {
            float d = std::fabs(x - y);
            if (d > maxd) {
                maxd = d; va = x; vb = y;
                where = std::string("i=") + std::to_string(i) + " " + f + "[" + std::to_string(idx) + "]";
            }
        };
        for (uint32_t k = 0; k < v4::V4_P1_MAX_CANDS; ++k) upd(a[i].cand_scores[k], b[i].cand_scores[k], "cand_scores", k);
        upd(a[i].mode_dispersion, b[i].mode_dispersion, "mode_dispersion", 0);
        if (a[i].emitted_primary && b[i].emitted_primary) {
            for (uint32_t d = 0; d < v4::V4_DIM; ++d) {
                upd(a[i].primary_z_fp32[d], b[i].primary_z_fp32[d], "primary_z", d);
            }
        }
        if (a[i].emitted_alt && b[i].emitted_alt) {
            for (uint32_t d = 0; d < v4::V4_DIM; ++d) {
                upd(a[i].alt_z_fp32[d], b[i].alt_z_fp32[d], "alt_z", d);
            }
        }
    }
    if (maxd > 1e-4f) {
        std::cerr << "  [max-diff " << tag << "] " << where << " cpu=" << va << " gpu=" << vb << " diff=" << maxd << "\n";
    }
    return maxd;
}

bool test_p1_scope_safety(const std::vector<v4::BatchOutputItem>& out_p1, const char* label) {
    bool ok = true;
    // Item 0: all candidates incompatible -> MUST park
    ok &= check_eq(out_p1[0].emitted_primary == 0u && out_p1[0].new_status == v4::FrontierStatus::PARKED,
                   "P1 item 0 must PARK when all candidates are scope/domain incompatible");
    for (uint32_t bi = 1u; bi < out_p1.size(); ++bi) {
        uint32_t chosen = out_p1[bi].selected_cand_packed & 0xFFFFu;
        ok &= check_eq(out_p1[bi].emitted_primary == 1u, "P1 item >=1 must emit primary");
        ok &= check_eq(chosen == 2u, "P1 must skip scope_compatible=0 (cand 0) & domain_compatible=0 (cand 1) and choose cand 2");
        ok &= check_eq(out_p1[bi].cand_scores[0] == 0.0f && out_p1[bi].cand_scores[1] == 0.0f,
                       "P1 incompatible candidates must have zero score");
    }
    std::cout << "[" << label << "] scope-safe P1 check: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

bool test_v4c2_checkpoint() {
    const std::string base = "/tmp/v4_test_c02_ckpt_" + std::to_string(static_cast<long>(getpid()));
    std::error_code ec;
    fs::remove_all(base, ec);
    const std::string dir_main = base + "/main";
    const std::string dir_fork = base + "/fork";
    const std::string dir_bad  = base + "/bad";

    v4::CheckpointConfig cfg;
    cfg.dir = dir_main;
    v4::CheckpointStore store(cfg);

    v4::CheckpointPayload p1;
    p1.schema_version = 7u;
    p1.ns_epoch = 42ULL;
    p1.saved_wall_epoch_ms = 100000ULL;
    p1.lifetime_ms = 5000ULL;
    p1.lineage_id = "lineage-root";
    p1.law_profile = "f2-p2b";
    p1.wait_winners = {111ULL, 222ULL};
    p1.applied_credit_ids = {1ULL, 2ULL, 3ULL};
    p1.scope_store_state     = {0x10, 0x20, 0x30, 0x40};
    p1.relation_store_state  = {0xAA, 0xBB, 0xCC};
    p1.revision_store_state  = {0xDE, 0xAD, 0xBE, 0xEF};
    p1.dev_world_c02_state   = {0x01, 0x02, 0x03, 0x04, 0x05};
    p1.activity_silent_state = {0x51, 0x52, 0x53};

    std::string err;
    bool ok = check_eq(store.save(p1, 100000ULL, true, &err), "V4C2 save gen 1");

    v4::CheckpointPayload p2 = p1;
    p2.saved_wall_epoch_ms = 101000ULL;
    p2.lifetime_ms = 6000ULL;
    p2.relation_store_state.push_back(0xDD);
    ok &= check_eq(store.save(p2, 101000ULL, true, &err), "V4C2 save gen 2");

    // Clean restore of latest (gen 2)
    auto r1 = store.restore(102500ULL);
    ok &= check_eq(r1.ok && !r1.used_previous_fallback, "V4C2 restore latest ok");
    ok &= check_eq(r1.restored_gen == 2ULL, "V4C2 restored_gen == 2");
    ok &= check_eq(r1.new_ns_epoch > p2.ns_epoch, "V4C2 fresh ns_epoch");
    ok &= check_eq(r1.downtime_elapsed_ms == 1500ULL && r1.new_lifetime_ms == 7500ULL, "V4C2 downtime elapsed");
    ok &= check_eq(r1.payload.scope_store_state == p2.scope_store_state, "V4C2 scope_store_state round-trip");
    ok &= check_eq(r1.payload.relation_store_state == p2.relation_store_state, "V4C2 relation_store_state round-trip");
    ok &= check_eq(r1.payload.revision_store_state == p2.revision_store_state, "V4C2 revision_store_state round-trip");
    ok &= check_eq(r1.payload.dev_world_c02_state == p2.dev_world_c02_state, "V4C2 dev_world_c02_state round-trip");
    ok &= check_eq(r1.payload.activity_silent_state == p2.activity_silent_state, "V4C2 activity_silent_state round-trip");

    // Corrupt latest -> torn fallback to prev (gen 1)
    {
        std::ofstream ofs(dir_main + "/ckpt_latest.v4c", std::ios::binary | std::ios::trunc);
        ofs << "corrupted-torn-bytes";
    }
    auto r_fb = store.restore(103000ULL);
    ok &= check_eq(r_fb.ok && r_fb.used_previous_fallback, "V4C2 torn fallback to prev");
    ok &= check_eq(r_fb.restored_gen == 1ULL, "V4C2 fallback restored_gen == 1");
    ok &= check_eq(r_fb.payload.relation_store_state == p1.relation_store_state, "V4C2 fallback relation_store_state matches gen 1");

    // Fork lineage isolation (fresh ns_epoch, abandoned_waits)
    auto rf = store.fork_from(dir_main, dir_fork, "lineage-fork", 104000ULL);
    ok &= check_eq(rf.ok, "V4C2 fork_from ok");
    ok &= check_eq(rf.new_ns_epoch > r_fb.new_ns_epoch, "V4C2 fork fresh ns_epoch");
    ok &= check_eq(rf.payload.wait_winners.empty(), "V4C2 fork clears wait_winners");
    ok &= check_eq(rf.payload.abandoned_waits.size() == 2u, "V4C2 fork moves waits to abandoned_waits");
    ok &= check_eq(rf.payload.revision_store_state == p1.revision_store_state, "V4C2 fork preserves revision_store_state");

    // Explicit rejection of fabricated V4C1, V4CK, and V4C2 schema_version=2 headers
    fs::create_directories(dir_bad, ec);
    struct RawHdr {
        uint32_t magic;
        uint32_t schema_version;
        uint64_t payload_len;
        uint64_t fnv1a_64;
        uint32_t crc32;
        uint32_t abi_version;
    };
    auto test_reject = [&](uint32_t magic, uint32_t schema, uint32_t abi, const char* desc) {
        RawHdr h{magic, schema, 0ULL, 0ULL, 0u, abi};
        std::ofstream ofs(dir_bad + "/ckpt_latest.v4c", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
        ofs.close();
        v4::CheckpointConfig bcfg;
        bcfg.dir = dir_bad;
        v4::CheckpointStore bstore(bcfg);
        auto rb = bstore.restore(105000ULL);
        bool rejected = check_eq(!rb.ok && !rb.error.empty(), desc);
        if (rejected) std::cout << "[V4C2] rejected " << desc << ": \"" << rb.error << "\"\n";
        return rejected;
    };
    ok &= test_reject(0x56344331u, 2u, 1u, "fabricated V4C1 header");
    ok &= test_reject(0x5634434Bu, 2u, 1u, "fabricated V4CK legacy header");
    ok &= test_reject(0x56344332u, 2u, 2u, "V4C2 header with schema_version=2");
    ok &= test_reject(0x56344332u, 3u, 2u, "V4C2 header with schema_version=3");
    ok &= test_reject(0x56344332u, 4u, 2u, "V4C2 header with schema_version=4 (< 7)");
    ok &= test_reject(0x56344332u, 5u, 2u, "V4C2 header with schema_version=5 (< 7)");
    ok &= test_reject(0x56344332u, 6u, 2u, "V4C2 C03 schema_version=6 abi_version=2 (incompatible ModelWeightsPacket)");
    ok &= test_reject(0x56344332u, 6u, 3u, "V4C2 header with schema_version=6 (< 7)");
    ok &= test_reject(0x56344332u, 7u, 2u, "V4C2 header with abi_version=2 (!= 3)");

    fs::remove_all(base, ec);
    std::cout << "[V4C2] checkpoint suite: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace

int main() {
    std::cout << "=== SynapticContinuum V4 C02 Parity & V4C2 Checkpoint Test ===\n";
    std::cout << "sizeof(FrontierDesc)        = " << sizeof(v4::FrontierDesc) << "\n";
    std::cout << "sizeof(ContextSlotRef)      = " << sizeof(v4::ContextSlotRef) << "\n";
    std::cout << "sizeof(PreparedContextItem) = " << sizeof(v4::PreparedContextItem) << "\n";
    std::cout << "sizeof(BatchOutputItem)     = " << sizeof(v4::BatchOutputItem) << "\n";
    std::cout << "sizeof(ModelWeightsPacket)  = " << sizeof(v4::ModelWeightsPacket) << "\n";

    TestFixture fx;
    fx.build();

    bool all_ok = true;
    auto cpu = v4::create_cpu_backend();
    auto cpu_r = run_backend(*cpu, fx, 0, "cpu");
    all_ok &= check_eq(cpu_r.ok, "cpu backend run");
    if (!cpu_r.ok) return 1;
    all_ok &= test_p1_scope_safety(cpu_r.out_p1, "cpu");

    constexpr float kMaxTol = 1e-4f;

#ifdef V4_WITH_CUDA
    // Both GPUs are used: lease them up front, in order.
    if (const int rc = v4::cuda_reserve_gpus({0, 1})) return rc;
    for (int dev : {1, 0}) {
        std::string label = "cuda:" + std::to_string(dev);
        auto cu = v4::create_cuda_backend();
        auto cur = run_backend(*cu, fx, dev, label.c_str());
        all_ok &= check_eq(cur.ok, label.c_str());
        if (!cur.ok) continue;
        bool eq_a = false, eq_b = false, eq_p1 = false;
        float da  = max_abs_diff_outputs(cpu_r.out_p2a, cur.out_p2a, eq_a, "cuda-p2a");
        float db  = max_abs_diff_outputs(cpu_r.out_p2b, cur.out_p2b, eq_b, "cuda-p2b");
        float dp1 = max_abs_diff_outputs(cpu_r.out_p1,  cur.out_p1,  eq_p1, "cuda-p1");
        std::cout << "[" << label << "] max_abs_diff: P2a=" << da << " P2b+H=" << db << " P1=" << dp1
                  << " | exact_dec=" << (eq_a && eq_b && eq_p1)
                  << " | regs=" << cur.stats_p2b.registers_per_thread
                  << " spill=" << cur.stats_p2b.local_spill_bytes
                  << "B occ=" << cur.stats_p2b.occupancy_est
                  << " vram_alloc=" << cur.stats_p2b.vram_allocated_bytes
                  << "B vram_free=" << cur.stats_p2b.vram_free_bytes << "B\n";
        all_ok &= check_eq(eq_a && eq_b && eq_p1, "CUDA decisions match CPU exactly");
        all_ok &= check_eq(da <= kMaxTol && db <= kMaxTol && dp1 <= kMaxTol, "CUDA numeric diff <= 1e-4");
        all_ok &= test_p1_scope_safety(cur.out_p1, label.c_str());
    }
#endif

#ifdef V4_WITH_METAL
    {
        auto mt = v4::create_metal_backend();
        auto mtr = run_backend(*mt, fx, 0, "metal");
        all_ok &= check_eq(mtr.ok, "metal backend run");
        if (mtr.ok) {
            bool eq_a = false, eq_b = false, eq_p1 = false;
            float da  = max_abs_diff_outputs(cpu_r.out_p2a, mtr.out_p2a, eq_a, "metal-p2a");
            float db  = max_abs_diff_outputs(cpu_r.out_p2b, mtr.out_p2b, eq_b, "metal-p2b");
            float dp1 = max_abs_diff_outputs(cpu_r.out_p1,  mtr.out_p1,  eq_p1, "metal-p1");
            std::cout << "[metal] max_abs_diff: P2a=" << da << " P2b+H=" << db << " P1=" << dp1
                      << " | exact_dec=" << (eq_a && eq_b && eq_p1)
                      << " | alloc=" << mtr.stats_p2b.vram_allocated_bytes
                      << "B free=" << mtr.stats_p2b.vram_free_bytes << "B\n";
            all_ok &= check_eq(eq_a && eq_b && eq_p1, "Metal decisions match CPU exactly");
            all_ok &= check_eq(da <= kMaxTol && db <= kMaxTol && dp1 <= kMaxTol, "Metal numeric diff <= 1e-4");
            all_ok &= test_p1_scope_safety(mtr.out_p1, "metal");
        }
    }
#endif

    all_ok &= test_v4c2_checkpoint();
    std::cout << "=== RESULT: " << (all_ok ? "ALL PASS" : "FAILED") << " ===\n";
    return all_ok ? 0 : 1;
}
