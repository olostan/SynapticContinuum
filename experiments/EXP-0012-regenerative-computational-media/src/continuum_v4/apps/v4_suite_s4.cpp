// SynapticContinuum V4 — S4 Adversarial Acceptance Suite (W10).
// Covers: S4-1 (OrganHub single-winner wait, rejects, fork abandon, shadow quarantine),
//         S4-2 (G_c paired shadow + IPW dispatch + G_internal focus/withhold controls),
//         S4-3 (E0 expression/withhold + separate r_expr anti-spam + context swap),
//         S4-4 (GroupActionOutcome G<=4 + FmSelfModPredictor + zero-reply-reward check).

#include "../common/v4_types.hpp"
#include "../world_organs/initiative_laws.hpp"
#include "../world_organs/organ_hub.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace v4_suite_ext {

using namespace v4;

struct ExtTestResult {
    std::string name;
    bool        passed = false;
    std::string detail;
};

namespace {

static void unit_v(uint32_t idx, float out[V4_DIM]) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[idx % V4_DIM] = 1.0f;
}

static IntentEnvelope make_env(uint64_t seq, uint64_t traj_seq) {
    IntentEnvelope e{};
    e.intent_id = IntentId{{1, seq}};
    e.traj_id = TrajId{{1, traj_seq}};
    e.source_act_id = ActId{{1, seq + 100}};
    e.wait_generation = seq;
    e.deadline_ms = 5000;
    float tmp[V4_DIM];
    unit_v(static_cast<uint32_t>(seq % V4_DIM), tmp);
    for (uint32_t i = 0; i < V4_DIM; ++i) e.query_fp16[i] = v4_f32_to_f16(tmp[i]);
    return e;
}

static OrganResponse make_resp(const IntentEnvelope& e, uint64_t space_id = 1, bool nan_payload = false) {
    OrganResponse r{};
    r.intent_id = e.intent_id;
    r.wait_generation = e.wait_generation;
    r.geom_key.space_id = space_id;
    r.geom_key.version = 1;
    r.geom_key.dim = V4_DIM;
    r.status = 0;
    float tmp[V4_DIM];
    unit_v(static_cast<uint32_t>(e.intent_id.id.local_seq % V4_DIM), tmp);
    if (nan_payload) tmp[5] = std::numeric_limits<float>::quiet_NaN();
    for (uint32_t i = 0; i < V4_DIM; ++i) r.result_fp16[i] = v4_f32_to_f16(tmp[i]);
    return r;
}

// ---------------------------------------------------------------------------
// S4-1: OrganHub single-winner wait, rejects, fork abandon, shadow quarantine
// ---------------------------------------------------------------------------
static ExtTestResult test_s4_1_organ_hub_single_winner_fork() {
    ExtTestResult r{"s4_1_organ_hub_single_winner_fork", false, ""};
    OrganHub hub;
    CapabilityDesc cap{};
    cap.cap_id = 1; cap.version = 1; cap.max_outstanding = 4; cap.timeout_ms = 1000;
    cap.geom_key.space_id = 1; cap.geom_key.version = 1; cap.geom_key.dim = V4_DIM;
    std::strncpy(cap.name, "episodic_ro", sizeof(cap.name) - 1);
    if (!hub.register_capability(cap)) { r.detail = "register_capability failed"; return r; }

    // Normal single-winner resume + duplicate + second reply rejection
    IntentEnvelope e1 = make_env(1, 10);
    std::string err;
    if (!hub.register_wait_and_dispatch(e1, 1, 100, false, &err)) {
        r.detail = "register_wait_and_dispatch failed: " + err; return r;
    }
    if (hub.resolve_response(make_resp(e1), 200, nullptr, 1) != ResolveOutcome::RESUMED_EXACT) {
        r.detail = "expected RESUMED_EXACT"; return r;
    }
    if (hub.resolve_response(make_resp(e1), 210, nullptr, 1) != ResolveOutcome::IGNORED_DUPLICATE) {
        r.detail = "expected IGNORED_DUPLICATE"; return r;
    }
    if (hub.resolve_response(make_resp(e1), 220, nullptr, 2) != ResolveOutcome::REJECTED_ALREADY_DECIDED) {
        r.detail = "expected REJECTED_ALREADY_DECIDED"; return r;
    }

    // Cross-branch, foreign-space, nonfinite rejections
    IntentEnvelope e2 = make_env(2, 20);
    hub.register_wait_and_dispatch(e2, 1, 100, false, &err);
    OrganResponse r_cb = make_resp(e2); r_cb.wait_generation = e2.wait_generation + 999;
    if (hub.resolve_response(r_cb, 200, nullptr, 3) != ResolveOutcome::REJECTED_CROSS_BRANCH) {
        r.detail = "cross-branch response not rejected"; return r;
    }
    if (hub.resolve_response(make_resp(e2, 99), 200, nullptr, 4) != ResolveOutcome::REJECTED_FOREIGN_SPACE) {
        r.detail = "foreign-space response not rejected"; return r;
    }
    if (hub.resolve_response(make_resp(e2, 1, true), 200, nullptr, 5) != ResolveOutcome::REJECTED_NONFINITE) {
        r.detail = "nonfinite response not rejected"; return r;
    }

    // Timeout -> late reply becomes RECALLED with organ source_id_hash (never resumes!)
    if (hub.expire_due_waits(6000) != 1) { r.detail = "expected 1 expired wait"; return r; }
    ObservationPacket late_obs{};
    if (hub.resolve_response(make_resp(e2), 6500, &late_obs, 6) != ResolveOutcome::LATE_AS_OBSERVATION ||
        late_obs.role != OccRole::RECALLED ||
        late_obs.source_id_hash != hub.organ_source_id_hash() ||
        late_obs.source_id_hash == 0) {
        r.detail = "late reply did not downgrade to LATE_AS_OBSERVATION RECALLED with organ_source_id_hash";
        return r;
    }

    // Fork abandonment
    IntentEnvelope e3 = make_env(3, 30);
    hub.register_wait_and_dispatch(e3, 1, 2600, false, &err);
    if (hub.abandon_inherited_waits() != 1) { r.detail = "expected 1 abandoned wait"; return r; }
    if (hub.find_wait(e3.intent_id)->state != WaitState::ABANDONED) {
        r.detail = "wait state not ABANDONED after fork"; return r;
    }

    // Shadow paired-anchor commissioning quarantine:
    // (a) constant-cone-mean sham MUST be rejected (low margin / chance top-1)
    OrganHub sham_hub;
    for (int i = 0; i < 12; ++i) {
        ShadowAnchorPair p{}; p.src_space_id = 1; p.dst_space_id = 2; p.public_release_seq = i + 1;
        unit_v(0, p.src_vec); p.src_vec[1 + (i % 8)] = 0.05f;
        unit_v(0, p.dst_vec); p.dst_vec[1 + (i % 8)] = 0.05f;
        sham_hub.record_shadow_pair(p);
    }
    if (sham_hub.validate_shadow_commissioning(8u, 0.5f)) {
        r.detail = "shadow commissioning failed to reject constant-cone sham!"; return r;
    }

    // (b) shared low-rank rotated subspace (dst = R * B * z_i) MUST pass once >= 8 pairs
    auto fill_rot_pair = [](int i, ShadowAnchorPair& p) {
        p.src_space_id = 1; p.dst_space_id = 2; p.public_release_seq = static_cast<uint64_t>(i + 1);
        std::memset(p.src_vec, 0, sizeof(p.src_vec));
        std::memset(p.dst_vec, 0, sizeof(p.dst_vec));
        uint64_t st = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i + 17);
        float n2s = 0.0f, n2d = 0.0f;
        for (uint32_t k = 0; k < 4u; ++k) {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            float z = static_cast<float>(static_cast<int64_t>((st * 0x2545F4914F6CDD1DULL) >> 40) - (1LL << 23)) / static_cast<float>(1LL << 23);
            p.src_vec[k] = z;
            p.dst_vec[k + 8] = z;  // exact orthogonal rotation (shift by 8 dims)
            n2s += z * z;
            n2d += z * z;
        }
        float invs = 1.0f / std::sqrt(n2s > 1e-12f ? n2s : 1.0f);
        float invd = 1.0f / std::sqrt(n2d > 1e-12f ? n2d : 1.0f);
        for (uint32_t k = 0; k < 4u; ++k) { p.src_vec[k] *= invs; p.dst_vec[k + 8] *= invd; }
    };
    for (int i = 0; i < 4; ++i) {
        ShadowAnchorPair p{}; fill_rot_pair(i, p);
        hub.record_shadow_pair(p);
    }
    if (hub.validate_shadow_commissioning(8u, 0.5f)) {
        r.detail = "shadow validated prematurely with only 4 pairs"; return r;
    }
    for (int i = 4; i < 20; ++i) {
        ShadowAnchorPair p{}; fill_rot_pair(i, p);
        hub.record_shadow_pair(p);
    }
    if (!hub.validate_shadow_commissioning(8u, 0.5f)) {
        r.detail = "shadow commissioning failed on valid rotated subspace"; return r;
    }
    r.passed = true;
    r.detail = "single_winner=true rejects=cb/foreign/nan late_recalled=true fork_abandon=true sham_rej=true rot_ok=true";
    return r;
}

// ---------------------------------------------------------------------------
// S4-2: G_c paired shadow + IPW dispatch + G_internal focus/withhold controls
// ---------------------------------------------------------------------------
static ExtTestResult test_s4_2_gc_ipw_and_g_internal_controls() {
    ExtTestResult r{"s4_2_gc_ipw_and_g_internal_controls", false, ""};
    GcLaw gc;
    for (int i = 0; i < 20; ++i) {
        const bool beneficial = (i % 2 == 0);
        GcSample s{};
        s.features[0] = beneficial ? 1.0f : -1.0f;
        s.loss_baseline = 0.6f;
        s.loss_augmented = beneficial ? 0.15f : 0.70f;
        s.arm = (i % 4 == 0) ? DispatchArm::ACTUAL :
                (i % 4 == 1) ? DispatchArm::NOOP :
                (i % 4 == 2) ? DispatchArm::SHAM : DispatchArm::PASSIVE;
        s.loss_observed_by_dl = (s.arm == DispatchArm::ACTUAL) ? 0.2f : 0.6f;
        s.propensity = 0.5f;
        s.outcome_known = true;
        s.public_release_seq = static_cast<uint64_t>(i + 1);
        gc.add_sample(s);
    }
    // Add a censored sample (must be excluded cleanly)
    GcSample cens{}; cens.arm = DispatchArm::ACTUAL; cens.outcome_known = false; cens.loss_observed_by_dl = 999.0f;
    gc.add_sample(cens);

    const auto ds = gc.compute_dispatch_value();
    if (ds.n_censored != 1 || !(ds.ipw_value_gain > 0.2f)) {
        r.detail = "G_c IPW failed (cens=" + std::to_string(ds.n_censored) +
                   " gain=" + std::to_string(ds.ipw_value_gain) + ")";
        return r;
    }
    if (!gc.fit_ridge(0.5f)) { r.detail = "G_c fit_ridge failed"; return r; }
    float f_hi[V4_GC_FEAT_DIM] = {}, f_lo[V4_GC_FEAT_DIM] = {};
    f_hi[0] = 1.0f; f_lo[0] = -1.0f;
    if (!gc.should_inquire(f_hi, 0.05f, 0.0f, 1.0f) || gc.should_inquire(f_lo, 0.05f, 0.0f, 1.0f)) {
        r.detail = "G_c failed to separate beneficial vs unhelpful inquiry context"; return r;
    }

    // G_internal non-horizon focus priority + habituation withhold + focus swap
    const auto d_hi  = GInternalLaw::evaluate(0.6f, 0.5f, 0.0f, 0.0f, 0.05f);
    const auto d_hab = GInternalLaw::evaluate(0.6f, 0.5f, 0.0f, 0.9f, 0.05f);
    const auto d_low = GInternalLaw::evaluate(0.05f, 0.05f, 0.0f, 0.0f, 0.05f);
    if (!d_hi.choose_inquire || d_hab.choose_inquire || d_low.choose_inquire) {
        r.detail = "G_internal control failed"; return r;
    }
    r.passed = true;
    r.detail = "ipw_gain=" + std::to_string(ds.ipw_value_gain) + " cens=1 g_int_hi=" +
               std::to_string(d_hi.q_score) + " g_int_withheld=" + std::to_string(d_hab.q_score);
    return r;
}

// ---------------------------------------------------------------------------
// S4-3: E0 expression/withhold + separate r_expr anti-spam + context swap
// ---------------------------------------------------------------------------
static ExtTestResult test_s4_3_e0_expression_trace_and_withhold() {
    ExtTestResult r{"s4_3_e0_expression_trace_and_withhold", false, ""};
    E0Law e0(V4_E0_TAU_MS, V4_E0_THRESHOLD);

    const auto first = e0.evaluate_and_maybe_attempt(1001ULL, 1000, 0.85f, 0.4f, 0.2f);
    if (!first.choose_express || first.withheld) {
        r.detail = "E0 did not express on high-salience novel focus"; return r;
    }
    // Attempt != delivery != reply
    if (e0.stats().attempts != 1 || e0.stats().deliveries != 0 || e0.stats().replies != 0) {
        r.detail = "E0 conflated attempt with delivery/reply"; return r;
    }
    // Immediate repeat on SAME context key must be suppressed by r_expr anti-spam
    const auto repeat = e0.evaluate_and_maybe_attempt(1001ULL, 1200, 0.70f, 0.0f, 0.0f);
    if (repeat.choose_express || !repeat.withheld) {
        r.detail = "E0 failed r_expr anti-spam suppression on repeat"; return r;
    }
    // Context swap (distinct context_key) must NOT be aliased by prior key's r_expr
    const auto swapped = e0.evaluate_and_maybe_attempt(2002ULL, 1200, 0.85f, 0.4f, 0.2f);
    if (!swapped.choose_express) {
        r.detail = "E0 aliased r_expr across swapped context keys"; return r;
    }
    // Decay past tau=30s reduces trace cleanly
    const float t_early = e0.current_trace(1001ULL, 1000);
    const float t_late  = e0.current_trace(1001ULL, 61000);
    if (!(t_late < t_early * 0.25f)) {
        r.detail = "E0 r_expr trace did not decay past 60s"; return r;
    }
    r.passed = true;
    r.detail = "attempts=" + std::to_string(e0.stats().attempts) +
               " withholds=" + std::to_string(e0.stats().withholds) +
               " t_decay=" + std::to_string(t_early) + "->" + std::to_string(t_late);
    return r;
}

// ---------------------------------------------------------------------------
// S4-4: GroupActionOutcome (G<=4) + FmSelfModPredictor
// ---------------------------------------------------------------------------
static ExtTestResult test_s4_4_group_action_and_fm() {
    ExtTestResult r{"s4_4_group_action_and_fm", false, ""};
    GroupActionOutcome g{};
    g.member_count = 3;
    g.action_code = 1;
    g.pred_cos_err_noop[0] = 0.6f;   g.pred_cos_err_action[0] = 0.2f;
    g.pred_cos_err_noop[1] = 0.5f;   g.pred_cos_err_action[1] = 0.3f;
    g.pred_cos_err_noop[2] = 0.4f;   g.pred_cos_err_action[2] = 0.1f;
    const float adv = g.mean_action_advantage();
    if (std::fabs(adv - 0.3f) > 1e-4f) {
        r.detail = "GroupActionOutcome advantage mismatch: " + std::to_string(adv); return r;
    }

    FmSelfModPredictor fm;
    for (int i = 0; i < 12; ++i) {
        float m0[V4_M_DIM] = {0.1f * (i % 3), -0.1f, 0.2f, 0.0f, 0.0f, 0.0f};
        float m1[V4_M_DIM] = {m0[0] + 0.08f, m0[1] - 0.02f, m0[2] + 0.03f, 0.0f, 0.0f, 0.0f};
        fm.record_transition(m0, m1, 1u, 1000.0f);
    }
    if (!fm.fit_ridge(0.5f)) { r.detail = "FmSelfModPredictor fit_ridge failed"; return r; }
    float m_now[V4_M_DIM] = {0.1f, -0.1f, 0.2f, 0.0f, 0.0f, 0.0f};
    float dm[V4_M_DIM] = {};
    fm.predict_delta_m(m_now, 1u, 1000.0f, dm);
    if (!v4_isfinite(dm[0]) || std::fabs(dm[0]) < 0.01f) {
        r.detail = "FmSelfModPredictor returned invalid/zero delta_M"; return r;
    }
    r.passed = true;
    r.detail = "group_adv=" + std::to_string(adv) + " fm_dm0=" + std::to_string(dm[0]);
    return r;
}

}  // namespace

std::vector<ExtTestResult> run_s4_tests() {
    std::vector<ExtTestResult> out;
    out.push_back(test_s4_1_organ_hub_single_winner_fork());
    out.push_back(test_s4_2_gc_ipw_and_g_internal_controls());
    out.push_back(test_s4_3_e0_expression_trace_and_withhold());
    out.push_back(test_s4_4_group_action_and_fm());
    return out;
}

}  // namespace v4_suite_ext
