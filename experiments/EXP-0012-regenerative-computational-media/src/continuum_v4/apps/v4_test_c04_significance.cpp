// SynapticContinuum V4 — Campaign 04 SignificanceField / BiAST / LatentInterp Unit & Integrity Tests.
#include "../common/v4_math_hd.hpp"
#include "../runtime/checkpoint_store.hpp"
#include "../runtime/significance_field.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace v4;

namespace {

void make_cone_vecs(std::vector<std::array<float, V4_DIM>>& out,
                    std::array<float, V4_DIM>& mu,
                    size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t d = 0; d < V4_DIM; ++d) mu[d] = nd(rng);
    v4_normalize_safe(mu.data(), mu.data(), V4_DIM);
    const float wm = std::sqrt(0.79f), wp = std::sqrt(0.21f);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        float u[V4_DIM]{};
        for (uint32_t d = 0; d < V4_DIM; ++d) u[d] = nd(rng);
        float p = v4_vec_dot(u, mu.data(), V4_DIM);
        for (uint32_t d = 0; d < V4_DIM; ++d) u[d] -= p * mu[d];
        v4_normalize_safe(u, u, V4_DIM);
        for (uint32_t d = 0; d < V4_DIM; ++d) out[i][d] = wm * mu[d] + wp * u[d];
        v4_normalize_safe(out[i].data(), out[i].data(), V4_DIM);
    }
}

float ccos(const float* a, const float* b, const float* mu) {
    float ca[V4_DIM], cb[V4_DIM];
    for (uint32_t d = 0; d < V4_DIM; ++d) { ca[d] = a[d] - mu[d]; cb[d] = b[d] - mu[d]; }
    v4_normalize_safe(ca, ca, V4_DIM);
    v4_normalize_safe(cb, cb, V4_DIM);
    return v4_vec_dot(ca, cb, V4_DIM);
}

void test_scope_isolation_and_retrograde_revival() {
    std::vector<std::array<float, V4_DIM>> v;
    std::array<float, V4_DIM> mu{};
    make_cone_vecs(v, mu, 24u, 40401u);

    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::HYBRID_DYN;
    SignificanceField sf(cfg);

    SignificanceConfig cfg_inh = cfg;
    cfg_inh.inhibit_silence = true;
    SignificanceField sf_inh(cfg_inh);

    SignificanceConfig cfg_sham = cfg;
    cfg_sham.mode = SigLawMode::SHAM_CMOD;
    SignificanceField sf_sham(cfg_sham);

    // Warm up lived-in background (v[10..15])
    for (size_t i = 10; i < 15; ++i) {
        sf.observe_transition(v[i].data(), v[i + 1].data(), 1, 1, 1, 1, false, 0.0f, 1000 + i * 100, i);
        sf_inh.observe_transition(v[i].data(), v[i + 1].data(), 1, 1, 1, 1, false, 0.0f, 1000 + i * 100, i);
        sf_sham.observe_transition(v[i].data(), v[i + 1].data(), 1, 1, 1, 1, false, 0.0f, 1000 + i * 100, i);
    }
    // t1: ordinary A(0) -> B(1), foil A'(2) -> B'(3), plus blue_car(18)->parked(19) DIRECT
    sf.observe_transition(v[0].data(), v[1].data(), 1, 1, 1, 1, false, 0.0f, 2000, 20);
    sf.observe_transition(v[2].data(), v[3].data(), 1, 1, 1, 1, false, 0.0f, 2100, 21);
    sf.observe_transition(v[18].data(), v[19].data(), 1, 1, 1, 1, false, 0.0f, 2200, 22);
    sf_inh.observe_transition(v[0].data(), v[1].data(), 1, 1, 1, 1, false, 0.0f, 2000, 20);
    sf_sham.observe_transition(v[0].data(), v[1].data(), 1, 1, 1, 1, false, 0.0f, 2000, 20);

    // Snapshot DIRECT prediction of blue_car(18) BEFORE DEPICTED crash
    float dir_before[V4_DIM]{}, dir_str = 0.0f, dir_bias = 0.0f;
    bool had_before = sf.query_interpretation(v[18].data(), 1, 1, dir_before, dir_str, dir_bias);
    // Dramatic DEPICTED_MEDIA crash (scope_kind=3): blue_car(18) -> crash(20)
    sf.observe_transition(v[18].data(), v[20].data(), 1, 3, 1, 3, true, -1.0f, 2500, 25);
    // Mixed-bank transition (DIRECT -> DEPICTED) must be declined!
    const uint64_t rej0 = sf.stats().scope_domain_rejects;
    sf.observe_transition(v[18].data(), v[20].data(), 1, 1, 1, 3, true, -1.0f, 2600, 26);
    assert(sf.stats().scope_domain_rejects == rej0 + 1ULL);

    float dir_after[V4_DIM]{}, dir_str2 = 0.0f, dir_bias2 = 0.0f;
    bool had_after = sf.query_interpretation(v[18].data(), 1, 1, dir_after, dir_str2, dir_bias2);
    assert(had_before == had_after);
    if (had_after) {
        float max_d = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) max_d = std::max(max_d, std::fabs(dir_before[d] - dir_after[d]));
        assert(max_d == 0.0f);
    }

    // t2: Delayed contradiction B(1) -> B_rev(4)
    sf.observe_transition(v[1].data(), v[4].data(), 1, 1, 1, 1, true, -1.0f, 5000, 50);
    sf_inh.observe_transition(v[1].data(), v[4].data(), 1, 1, 1, 1, true, -1.0f, 5000, 50);
    sf_sham.observe_transition(v[1].data(), v[4].data(), 1, 1, 1, 1, true, -1.0f, 5000, 50);

    // Silence retrograde sweeps
    bool revived_A = false;
    float best_rev_cos = -1.0f;
    for (int s = 0; s < 6; ++s) {
        auto r = sf.maybe_retrograde_sweep(5200 + s * 200, 50);
        if (r.revived && r.scope_bucket == 1u) {
            float ca = ccos(r.revived_z, v[0].data(), mu.data());
            best_rev_cos = std::max(best_rev_cos, ca);
            if (ca > 0.70f) revived_A = true;
        }
        auto ri = sf_inh.maybe_retrograde_sweep(5200 + s * 200, 50);
        assert(!ri.revived);
        (void)sf_sham.maybe_retrograde_sweep(5200 + s * 200, 50);
    }
    assert(revived_A);

    // Query A(0) -> must now predict B_rev(4) strongly in sf, NOT in sf_inh or sf_sham!
    float out_z[V4_DIM]{}, out_str = 0.0f, out_bias = 0.0f;
    bool hit = sf.query_interpretation(v[0].data(), 1, 1, out_z, out_str, out_bias);
    assert(hit);
    const float c_full = ccos(out_z, v[4].data(), mu.data());

    float out_inh[V4_DIM]{}, s_inh = 0.0f, b_inh = 0.0f;
    bool hit_inh = sf_inh.query_interpretation(v[0].data(), 1, 1, out_inh, s_inh, b_inh);
    const float c_inh = hit_inh ? ccos(out_inh, v[4].data(), mu.data()) : 0.0f;

    float out_sh[V4_DIM]{}, s_sh = 0.0f, b_sh = 0.0f;
    bool hit_sh = sf_sham.query_interpretation(v[0].data(), 1, 1, out_sh, s_sh, b_sh);
    const float c_sh = hit_sh ? ccos(out_sh, v[4].data(), mu.data()) : 0.0f;

    assert(c_full > 0.65f);
    assert(c_full > c_inh + 0.40f);
    assert(c_full > c_sh + 0.40f);

    // Cross-trajectory content transfer test (same-bank proximate succeeds; cross-scope rejected; distant rejected)
    assert(!sf.observe_cross_traj_transfer(v[6].data(), v[7].data(), v[8].data(), 1, 1, 1, 3, 6000, 50));
    assert(!sf.observe_cross_traj_transfer(v[6].data(), v[7].data(), v[8].data(), 1, 1, 1, 1, 6000, 50));
    assert(sf.observe_cross_traj_transfer(v[6].data(), v[6].data(), v[8].data(), 1, 1, 1, 1, 6000, 50));

    // Re-query after cross-traj transfer, then verify exact serialization round-trip!
    assert(sf.query_interpretation(v[0].data(), 1, 1, out_z, out_str, out_bias));
    std::vector<uint8_t> blob;
    sf.serialize(blob);
    SignificanceField sf_copy(cfg);
    assert(sf_copy.deserialize(blob.data(), blob.size()));
    float out_copy[V4_DIM]{}, sc = 0.0f, bc = 0.0f;
    assert(sf_copy.query_interpretation(v[0].data(), 1, 1, out_copy, sc, bc));
    float max_rt = 0.0f;
    for (uint32_t d = 0; d < V4_DIM; ++d) max_rt = std::max(max_rt, std::fabs(out_z[d] - out_copy[d]));
    assert(max_rt == 0.0f);

    // Surgical W_endo-only transplant into sf_inh (which never ran silence!) -> should now predict B_rev(4)!
    assert(sf_inh.transplant_wendo_only(blob.data(), blob.size()));
    float out_tx[V4_DIM]{}, stx = 0.0f, btx = 0.0f;
    assert(sf_inh.query_interpretation(v[0].data(), 1, 1, out_tx, stx, btx));
    const float c_tx = ccos(out_tx, v[4].data(), mu.data());
    assert(c_tx > 0.65f);

    printf("PASS test_scope_isolation_and_retrograde_revival "
           "(rev_cos=%.3f c_full=%.3f c_inh=%.3f c_sham=%.3f c_tx=%.3f rt_diff=%.1e)\n",
           best_rev_cos, c_full, c_inh, c_sh, c_tx, max_rt);
}

void test_ckpt_schema8_fail_closed() {
    CheckpointConfig ccfg{};
    ccfg.dir = "/tmp/v4_c04_ckpt_schema8_test";
    CheckpointStore store(ccfg);
    CheckpointPayload p{};
    p.schema_version = 8u;
    p.lineage_id = "c04_test";
    p.significance_field_state = {1, 2, 3, 4};
    std::string err;
    assert(store.save(p, 1000ULL, true, &err));
    auto rr = store.restore(2000ULL);
    assert(rr.ok);
    assert(rr.payload.schema_version == 8u);
    assert(rr.payload.significance_field_state.size() == 4u);

    // Schema 7 written to disk must be rejected fail-closed on restore
    CheckpointConfig ccfg7{};
    ccfg7.dir = "/tmp/v4_c04_ckpt_schema7_test";
    CheckpointStore store7(ccfg7);
    CheckpointPayload p7{};
    p7.schema_version = 7u;
    assert(store7.save(p7, 1000ULL, true, &err));
    auto rr7 = store7.restore(2000ULL);
    assert(!rr7.ok);
    printf("PASS test_ckpt_schema8_fail_closed (schema8=ok schema7_rejected=%s)\n", rr7.error.c_str());
}

}  // namespace

int main() {
    test_scope_isolation_and_retrograde_revival();
    test_ckpt_schema8_fail_closed();
    printf("ALL C04 SIGNIFICANCE TESTS PASSED\n");
    return 0;
}
