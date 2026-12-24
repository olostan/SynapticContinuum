// SynapticContinuum V4 — Campaign 03 Foundations & Integrity Unit Tests.
// Verifies:
//   1. ActivitySilentTrace non-verbatim 2-hop consolidation vs inhibited & sham.
//   2. State-dependent legitimate quiet (tension_quiet_skips > 0 once resolved/habituated).
//   3. Provenance Frobenius norm cap on W_endo_ (zero runaway / self-confirming hallucination).
//   4. Exact serialize/deserialize round-trip parity.
//   5. ContextBuilder internal causal ordering for same-watermark endogenous P1
//      without violating external public_release_seq watermark safeguards.

#include "../common/v4_math_hd.hpp"
#include "../runtime/activity_silent_trace.hpp"
#include "../runtime/context_builder.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace v4;

namespace {

void rand_unit256(std::mt19937& rng, float out[V4_DIM]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] = nd(rng);
    v4_normalize_safe(out, out, V4_DIM);
}

void mix_unit256(const float a[V4_DIM], float wa, const float b[V4_DIM], float wb, float out[V4_DIM]) {
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] = wa * a[i] + wb * b[i];
    v4_normalize_safe(out, out, V4_DIM);
}

float cos256(const float a[V4_DIM], const float b[V4_DIM]) {
    return v4_vec_dot(a, b, V4_DIM);
}

bool test_activity_silent_2hop_and_quiet() {
    std::mt19937 rng(20261224u);
    float x[V4_DIM], y[V4_DIM], z[V4_DIM], n1[V4_DIM], n2[V4_DIM], yp[V4_DIM], xp[V4_DIM];
    rand_unit256(rng, x);
    rand_unit256(rng, y);
    rand_unit256(rng, z);
    rand_unit256(rng, n1);
    rand_unit256(rng, n2);
    mix_unit256(y, 0.80f, n1, 0.60f, yp);
    mix_unit256(x, 0.82f, n2, 0.57f, xp);

    ActivitySilentConfig cfg{};
    cfg.enabled = true;
    ActivitySilentTrace active(cfg);

    ActivitySilentConfig cfg_inh = cfg;
    cfg_inh.inhibit_sweeps = true;
    ActivitySilentTrace inhibited(cfg_inh);

    // Observe X -> Y and Y' -> Z
    active.observe_transition(x, y, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), 1000ULL, 10ULL);
    active.observe_transition(yp, z, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), 2000ULL, 20ULL);
    inhibited.observe_transition(x, y, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), 1000ULL, 10ULL);
    inhibited.observe_transition(yp, z, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), 2000ULL, 20ULL);

    // Run 10 tension checks: should sweep early, then settle into legitimate quiet!
    int swept = 0;
    for (int t = 0; t < 10; ++t) {
        if (active.maybe_tension_sweep(3000ULL + static_cast<uint64_t>(t) * 200ULL, 20ULL)) ++swept;
        (void)inhibited.maybe_tension_sweep(3000ULL + static_cast<uint64_t>(t) * 200ULL, 20ULL);
    }

    auto st = active.stats();
    if (swept == 0 || st.tension_quiet_skips == 0) {
        std::fprintf(stderr, "FAIL: expected sweeps>0 (%d) and quiet_skips>0 (%llu)\n",
                     swept, static_cast<unsigned long long>(st.tension_quiet_skips));
        return false;
    }
    if (st.w_endo_frob > cfg.max_endo_frob_norm + 1e-4f) {
        std::fprintf(stderr, "FAIL: w_endo_frob %.4f exceeded cap %.4f\n",
                     st.w_endo_frob, cfg.max_endo_frob_norm);
        return false;
    }

    // Query partial cue X' -> should move closer to Z in active than inhibited!
    float out_act[V4_DIM]{}, out_inh[V4_DIM]{};
    float str_act = 0.0f, str_inh = 0.0f;
    uint64_t wm_act = 0ULL;
    bool ok_act = active.query_continuation(xp, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), out_act, str_act, &wm_act);
    bool ok_inh = inhibited.query_continuation(xp, 1u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), out_inh, str_inh, nullptr);
    if (!ok_act || !ok_inh || wm_act > 20ULL) {
        std::fprintf(stderr, "FAIL: query_continuation failed or watermark leaked (wm=%llu)\n",
                     static_cast<unsigned long long>(wm_act));
        return false;
    }
    // Verify scope & time-domain rejection (no unconditional bypass!)
    float out_rej[V4_DIM]{};
    float str_rej = 0.0f;
    if (active.query_continuation(xp, 2u, static_cast<uint8_t>(ScopeKind::DIRECT_OBSERVED), out_rej, str_rej, nullptr) ||
        active.query_continuation(xp, 1u, static_cast<uint8_t>(ScopeKind::DEPICTED_MEDIA), out_rej, str_rej, nullptr)) {
        std::fprintf(stderr, "FAIL: cross-domain or depicted<->direct query was not rejected\n");
        return false;
    }
    const float sim_act = cos256(out_act, z);
    const float sim_inh = cos256(out_inh, z);
    if (sim_act <= sim_inh) {
        std::fprintf(stderr, "FAIL: active 2-hop sim (%.4f) did not beat inhibited (%.4f)\n",
                     sim_act, sim_inh);
        return false;
    }

    // Serialize / deserialize CONTINUED BEHAVIOR parity (not just immediate query!)
    std::vector<uint8_t> blob;
    active.serialize(blob);
    ActivitySilentTrace restored(cfg);
    if (!restored.deserialize(blob.data(), blob.size())) {
        std::fprintf(stderr, "FAIL: ActivitySilentTrace deserialize failed\n");
        return false;
    }
    // Feed identical subsequent endogenous encounter + tension sweeps to both!
    bool e1 = active.observe_endogenous_encounter(xp, z, 0.7f, 1u, 1u, 6000ULL, 20ULL);
    bool e2 = restored.observe_endogenous_encounter(xp, z, 0.7f, 1u, 1u, 6000ULL, 20ULL);
    bool s1 = active.maybe_tension_sweep(8000ULL, 20ULL);
    bool s2 = restored.maybe_tension_sweep(8000ULL, 20ULL);
    if (!e1 || e1 != e2 || s1 != s2) {
        std::fprintf(stderr, "FAIL: continued behavior diverged after restore (e=%d/%d s=%d/%d)\n", e1, e2, s1, s2);
        return false;
    }
    float out_a2[V4_DIM]{}, out_r2[V4_DIM]{};
    float sa2 = 0.0f, sr2 = 0.0f;
    active.query_continuation(xp, 1u, 1u, out_a2, sa2, nullptr);
    restored.query_continuation(xp, 1u, 1u, out_r2, sr2, nullptr);
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) max_diff = std::max(max_diff, std::fabs(out_a2[i] - out_r2[i]));
    if (max_diff > 1e-6f) {
        std::fprintf(stderr, "FAIL: continued behavior post-restore diff %.6e\n", max_diff);
        return false;
    }

    // Cadence-invariant habituation decay check: 1x 4000ms jump vs 8x 500ms checks!
    ActivitySilentTrace cad_fast(cfg), cad_slow(cfg);
    cad_fast.deserialize(blob.data(), blob.size());
    cad_slow.deserialize(blob.data(), blob.size());
    for (int k = 1; k <= 8; ++k) (void)cad_fast.maybe_tension_sweep(5000ULL + static_cast<uint64_t>(k) * 500ULL, 20ULL);
    (void)cad_slow.maybe_tension_sweep(9000ULL, 20ULL);
    float t_fast = cad_fast.stats().last_tension;
    float t_slow = cad_slow.stats().last_tension;
    if (std::fabs(t_fast - t_slow) > 1e-3f) {
        std::fprintf(stderr, "FAIL: cadence-dependent decay detected (fast=%.5f vs slow=%.5f)\n", t_fast, t_slow);
        return false;
    }

    std::printf("PASS test_activity_silent_2hop_and_quiet (swept=%d quiet_skips=%llu sim_act=%.4f > sim_inh=%.4f frob=%.3f cont_diff=%.1e cad_diff=%.1e)\n",
                swept, static_cast<unsigned long long>(st.tension_quiet_skips),
                sim_act, sim_inh, st.w_endo_frob, max_diff, std::fabs(t_fast - t_slow));
    return true;
}

bool test_endogenous_p1_internal_ordering() {
    SlabStoreConfig scfg{};
    scfg.n_slabs = 4; scfg.rows_per_slab = 64;
    SlabStore slabs(scfg);
    TrajectoryHistoryTable th;
    GroupHistoryIndex gh;
    AssociationStore assoc;
    A3BridgeStore a3;
    DispositionStore disp;
    RendezvousConfig rcfg{};
    rcfg.enabled = true;
    rcfg.lag_ms = 0ULL;
    rcfg.birth_min_support = 2u;
    rcfg.birth_cos_dist = 0.5f;
    RendezvousIndex rdv(rcfg);
    GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);

    std::mt19937 rng(20261225u);
    float z0[V4_DIM], z1[V4_DIM];
    rand_unit256(rng, z0);
    mix_unit256(z0, 0.90f, z0, 0.10f, z1);
    z1[5] += 0.25f;
    v4_normalize_safe(z1, z1, V4_DIM);

    TrajId tid{1ULL, 100ULL};
    ActId a0{1ULL, 10ULL}, a1{1ULL, 11ULL}, head{1ULL, 12ULL};
    uint32_t sid = slabs.allocate_writing_slab(1000ULL);
    OccurrenceMeta om0{};
    om0.act_id = a0; om0.traj_id = tid; om0.role = OccRole::IMAGINED;
    om0.geom_key = geom.key; om0.receipt_lifetime_ms = 1000ULL; om0.public_release_seq = 50ULL;
    PhysHint h0{};
    slabs.append_occurrence(sid, om0, z0, h0);
    OccurrenceMeta om1 = om0;
    om1.act_id = a1; om1.receipt_lifetime_ms = 1200ULL;
    PhysHint h1{};
    slabs.append_occurrence(sid, om1, z1, h1);

    th.register_branch(tid, TrajId::zero(), a0, h0, 1000ULL);
    // Two consecutive IMAGINED steps sharing the EXACT SAME public_release_seq = 50!
    TrajStep s0{};
    s0.act_id = a0; s0.hint = h0; s0.role = OccRole::IMAGINED; s0.source_time_ms = 1000ULL;
    s0.receipt_ms = 1000ULL; s0.public_release_seq = 50ULL;
    std::memcpy(s0.z_256, z0, sizeof(z0));
    TrajStep s1{};
    s1.act_id = a1; s1.hint = h1; s1.role = OccRole::IMAGINED; s1.source_time_ms = 1200ULL;
    s1.receipt_ms = 1200ULL; s1.public_release_seq = 50ULL;  // same sensory watermark!
    std::memcpy(s1.z_256, z1, sizeof(z1));
    th.append_step(tid, s0);
    th.append_step(tid, s1);

    // Put a0 into RendezvousIndex (2 visits to satisfy coherent cluster birth threshold)
    rdv.observe_visit({WindowId{1ULL, 10ULL}, a0, h0, OccRole::IMAGINED, 1000ULL, 50ULL, tid, GroupId::zero()}, z0);
    rdv.observe_visit({WindowId{1ULL, 11ULL}, a1, h1, OccRole::IMAGINED, 1200ULL, 50ULL, tid, GroupId::zero()}, z1);
    rdv.observe_visit({WindowId{1ULL, 10ULL}, a0, h0, OccRole::IMAGINED, 1000ULL, 50ULL, tid, GroupId::zero()}, z0);
    auto rdv_snap = rdv.snapshot();

    MultiRouteInput mri{};
    mri.frontier.traj_id = TrajId{1ULL, 200ULL};
    mri.frontier.head_act_id = head;
    std::memcpy(mri.z_head, z0, sizeof(z0));
    mri.head_time_ms = 1500ULL;
    mri.head_release_seq = 50ULL;
    mri.now_ms = 1500ULL;
    mri.geom_ptr = &geom;
    mri.rdv_snap = rdv_snap;

    // 1. Default C02 (c03_endogenous_p1=false): should find 0 endogenous P1 candidates
    ContextBuilderConfig cb_off{};
    cb_off.c03_endogenous_p1 = false;
    ContextBuilder b_off(cb_off);
    auto out_off = b_off.build_multi_route(mri, th, gh, slabs, assoc, a3, disp);

    // 2. C03 H0 (c03_endogenous_p1=true): should find >=1 endogenous P1 candidate with watermark <= 50!
    ContextBuilderConfig cb_on{};
    cb_on.c03_endogenous_p1 = true;
    ContextBuilder b_on(cb_on);
    auto out_on = b_on.build_multi_route(mri, th, gh, slabs, assoc, a3, disp);

    if (out_off.endogenous_p1_candidates != 0u || out_on.endogenous_p1_candidates == 0u) {
        std::fprintf(stderr, "FAIL: endo_p1 off=%u on=%u\n",
                     out_off.endogenous_p1_candidates, out_on.endogenous_p1_candidates);
        return false;
    }
    if (out_on.watermarks.max_all() > 50ULL) {
        std::fprintf(stderr, "FAIL: watermark leaked (%llu > 50)\n",
                     static_cast<unsigned long long>(out_on.watermarks.max_all()));
        return false;
    }

    std::printf("PASS test_endogenous_p1_internal_ordering (off=%u on=%u wm=%llu<=50)\n",
                out_off.endogenous_p1_candidates, out_on.endogenous_p1_candidates,
                static_cast<unsigned long long>(out_on.watermarks.max_all()));
    return true;
}

bool test_mixed_history_context_isolation() {
    // PI Review B1 & B3: test direct -> depicted/reported/archive -> direct (with encounters & sweeps)
    // and assert bit-exact identical direct readout vs control without foreign episodes,
    // plus fail-closed deserialization on empty/corrupt/truncated blobs.
    std::mt19937 rng(20261226u);
    float x[V4_DIM], y[V4_DIM], z[V4_DIM], f1[V4_DIM], f2[V4_DIM], f3[V4_DIM], e_to[V4_DIM];
    rand_unit256(rng, x); rand_unit256(rng, y); rand_unit256(rng, z);
    rand_unit256(rng, f1); rand_unit256(rng, f2); rand_unit256(rng, f3);
    rand_unit256(rng, e_to);

    ActivitySilentConfig cfg{};
    cfg.enabled = true;
    cfg.tension_threshold = 0.05f;

    // Control: DIRECT_OBSERVED (scope=1, td=1) only
    ActivitySilentTrace ctrl(cfg);
    ctrl.observe_transition(x, y, 1u, 1u, 1000ULL, 1ULL);
    ctrl.observe_transition(y, z, 1u, 1u, 2000ULL, 2ULL);
    ctrl.observe_endogenous_encounter(x, e_to, 0.75f, 1u, 1u, 2500ULL, 2ULL);
    (void)ctrl.maybe_tension_sweep(3000ULL, 10ULL);

    // Mixed: DIRECT -> DEPICTED(3) + REPORTED(2) + ARCHIVE(5, td=2) -> DIRECT
    ActivitySilentTrace mix(cfg);
    mix.observe_transition(x, y, 1u, 1u, 1000ULL, 1ULL);
    mix.observe_transition(x, f1, 1u, 3u, 1200ULL, 2ULL);  // DEPICTED_MEDIA
    mix.observe_transition(f1, f2, 1u, 3u, 1300ULL, 3ULL);
    mix.observe_endogenous_encounter(x, f2, 0.9f, 1u, 3u, 1350ULL, 3ULL);
    mix.observe_transition(x, f2, 1u, 2u, 1400ULL, 4ULL);  // REPORTED_CLAIM
    mix.observe_transition(f2, f3, 1u, 2u, 1500ULL, 5ULL);
    mix.observe_endogenous_encounter(x, f3, 0.9f, 1u, 2u, 1550ULL, 5ULL);
    mix.observe_transition(x, f3, 2u, 5u, 1600ULL, 6ULL);  // RECORDING_ARCHIVE td=2
    mix.observe_transition(f3, f1, 2u, 5u, 1700ULL, 7ULL);
    mix.observe_endogenous_encounter(x, f1, 0.9f, 2u, 5u, 1750ULL, 7ULL);
    // Return to DIRECT_OBSERVED (same direct transitions & timestamps as ctrl)
    mix.observe_transition(y, z, 1u, 1u, 2000ULL, 8ULL);
    mix.observe_endogenous_encounter(x, e_to, 0.75f, 1u, 1u, 2500ULL, 8ULL);
    for (int k = 0; k < 4; ++k) (void)mix.maybe_tension_sweep(3000ULL, 10ULL);

    float out_ctrl[V4_DIM]{}, out_mix[V4_DIM]{};
    float str_ctrl = 0.0f, str_mix = 0.0f;
    uint64_t wm_ctrl = 0, wm_mix = 0;
    if (!ctrl.query_continuation(x, 1u, 1u, out_ctrl, str_ctrl, &wm_ctrl) ||
        !mix.query_continuation(x, 1u, 1u, out_mix, str_mix, &wm_mix)) {
        std::fprintf(stderr, "FAIL: direct query returned false in mixed-history test\n");
        return false;
    }
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) max_diff = std::max(max_diff, std::fabs(out_ctrl[i] - out_mix[i]));
    if (max_diff > 1e-6f) {
        std::fprintf(stderr, "FAIL: foreign scope contaminated direct AST bank! max_diff=%.6f\n", max_diff);
        return false;
    }
    float out_rej[V4_DIM]{};
    float str_rej = 0.0f;
    if (ctrl.query_continuation(x, 99u, 4u, out_rej, str_rej) || ctrl.stats().scope_domain_rejects == 0ULL) {
        std::fprintf(stderr, "FAIL: unpopulated scope/domain did not reject\n");
        return false;
    }
    std::vector<uint8_t> good_blob;
    ctrl.serialize(good_blob);
    ActivitySilentTrace bad(cfg);
    if (bad.deserialize(nullptr, 0u) ||
        bad.deserialize(good_blob.data(), good_blob.size() / 2u)) {
        std::fprintf(stderr, "FAIL: deserialize accepted null or truncated blob\n");
        return false;
    }
    std::vector<uint8_t> corrupt = good_blob;
    corrupt[0] ^= 0xFFu;
    if (bad.deserialize(corrupt.data(), corrupt.size())) {
        std::fprintf(stderr, "FAIL: deserialize accepted corrupt magic\n");
        return false;
    }
    // R1 same-track two-endpoint regression: direct -> depicted -> direct AND td=1 -> td=2 -> td=1
    // Both boundary transitions MUST be conservatively declined, leaving direct bank untouched!
    ActivitySilentTrace track_ast(cfg);
    track_ast.observe_transition(x, y, 1u, 1u, 1u, 1u, 1000ULL, 1ULL);
    track_ast.observe_transition(y, z, 1u, 1u, 1u, 1u, 1500ULL, 2ULL);
    float out_before[V4_DIM]{};
    float str_before = 0.0f;
    if (!track_ast.query_continuation(x, 1u, 1u, out_before, str_before)) {
        std::fprintf(stderr, "FAIL: R1 baseline direct query returned false\n");
        return false;
    }
    const uint64_t rej0 = track_ast.stats().scope_domain_rejects;
    // Simulate same-track ingress: prev=DIRECT(td=1) -> curr=DEPICTED(td=1), then prev=DEPICTED -> curr=DIRECT
    track_ast.observe_transition(z, f1, 1u, 1u, 1u, 3u, 2000ULL, 3ULL);
    track_ast.observe_transition(f1, x, 1u, 3u, 1u, 1u, 2500ULL, 4ULL);
    // Simulate same-track time-domain switch: prev=DIRECT(td=1) -> curr=DIRECT(td=2), then back
    track_ast.observe_transition(x, f2, 1u, 1u, 2u, 1u, 3000ULL, 5ULL);
    track_ast.observe_transition(f2, y, 2u, 1u, 1u, 1u, 3500ULL, 6ULL);
    // Also mixed-bank endogenous encounter must be declined
    if (track_ast.observe_endogenous_encounter(x, f1, 0.8f, 1u, 1u, 1u, 3u, 3600ULL, 6ULL)) {
        std::fprintf(stderr, "FAIL: R1 mixed-bank endogenous encounter was accepted\n");
        return false;
    }
    const uint64_t rej1 = track_ast.stats().scope_domain_rejects;
    if (rej1 != rej0 + 5ULL) {
        std::fprintf(stderr, "FAIL: R1 expected 5 mixed-endpoint rejects, got %llu\n",
                     static_cast<unsigned long long>(rej1 - rej0));
        return false;
    }
    float out_after[V4_DIM]{};
    float str_after = 0.0f;
    if (!track_ast.query_continuation(x, 1u, 1u, out_after, str_after)) {
        std::fprintf(stderr, "FAIL: R1 post-mixed direct query returned false\n");
        return false;
    }
    float r1_diff = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) r1_diff = std::max(r1_diff, std::fabs(out_before[i] - out_after[i]));
    if (r1_diff > 0.0f) {
        std::fprintf(stderr, "FAIL: R1 mixed-endpoint same-track sequence mutated direct bank (diff=%.6f)\n", r1_diff);
        return false;
    }

    std::printf("PASS test_mixed_history_context_isolation (direct_diff=%.1e r1_two_end_diff=%.1e rej=%llu fail_closed=ok)\n",
                max_diff, r1_diff, static_cast<unsigned long long>(rej1 - rej0));
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_activity_silent_2hop_and_quiet() && ok;
    ok = test_endogenous_p1_internal_ordering() && ok;
    ok = test_mixed_history_context_isolation() && ok;
    if (!ok) return 1;
    std::printf("ALL C03 FOUNDATIONS TESTS PASSED\n");
    return 0;
}
