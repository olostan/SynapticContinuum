// SynapticContinuum V4 — S2+S3 Adversarial Acceptance Suite (W10).
// Covers: S2-1 (P0/P1/P2a/P2b + GPU model swap), S2-2 (H0/H1a/H1b + rotation reject + SampleStore),
//         S2-3 (A3 bridges post-A1-decay + Rn0), S3-1 (M6 + DeficitLane + D0/D1),
//         S3-2 (Law shadow/drain/retire + isolated fork), S3-3 (R0/R1 + torn ckpt + credit + downtime).

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_law_registry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../learning/learner_ridge.hpp"
#include "../learning/rep_h1.hpp"
#include "../learning/sample_store.hpp"
#include "../runtime/assoc_durable.hpp"
#include "../runtime/association_store.hpp"
#include "../runtime/checkpoint_store.hpp"
#include "../runtime/modulation_alloc.hpp"
#include "../runtime/slab_store.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace v4_suite_ext {

using namespace v4;

struct ExtTestResult {
    std::string name;
    bool        passed = false;
    std::string detail;
};

namespace {

static float dot256(const float a[V4_DIM], const float b[V4_DIM]) {
    float s = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += a[i] * b[i];
    return s;
}

static void norm256(const float in[V4_DIM], float out[V4_DIM]) {
    float n2 = dot256(in, in);
    float inv = 1.0f / std::sqrt(n2 > 1e-12f ? n2 : 1.0f);
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] = in[i] * inv;
}

static void unit_vec(uint32_t idx, float out[V4_DIM]) {
    std::memset(out, 0, sizeof(float) * V4_DIM);
    out[idx % V4_DIM] = 1.0f;
}

static void encode_f16(const float in[V4_DIM], uint16_t out[V4_DIM]) {
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] = v4_f32_to_f16(in[i]);
}

static uint64_t splitmix(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_sym(uint64_t& s) {
    return static_cast<float>(double(splitmix(s) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static StoredSample make_reversal_sample(uint64_t seq, uint32_t group_id, bool ctx_b, bool flip_hidden) {
    StoredSample s{};
    s.recipe.anchor_act_id = ActId{{1, seq}};
    s.recipe.independent_group_key = group_id;
    s.recipe.effective_credit = 1.0f;
    s.recipe.max_public_release_seq = seq * 10;
    s.target_release_seq = seq * 10 + 5;
    s.sample_time_ms = seq * 1000;
    s.has_f1 = 1u;

    // Same anchor z across contexts A and B!
    unit_vec(0, s.anchor_z);
    // Visible context signal in base_f1[0] (+1 vs -1)
    s.base_f1[0] = ctx_b ? -1.0f : 1.0f;
    s.base_f1[1] = 0.25f * static_cast<float>((group_id % 5) - 2);

    float target_raw[V4_DIM];
    std::memcpy(target_raw, s.anchor_z, sizeof(target_raw));
    const float dir = (ctx_b ^ flip_hidden) ? -1.0f : 1.0f;
    target_raw[4] = 0.8f * dir;
    norm256(target_raw, s.target_y);
    return s;
}

// ---------------------------------------------------------------------------
// S2-1: P0/P1/P2a/P2b visible reversal, hidden switch, no leak, GPU model swap
// ---------------------------------------------------------------------------
static ExtTestResult test_s2_1_pred_laws_gpu_model_swap(IBatchBackend& backend) {
    ExtTestResult r{"s2_1_pred_laws_gpu_model_swap", false, ""};
    uint64_t rng = 0x12345678ULL;
    std::vector<StoredSample> rev_samples;
    for (uint32_t i = 0; i < 40; ++i) {
        rev_samples.push_back(make_reversal_sample(i + 1, i + 1, (i % 2) == 1, false));
    }

    LearnerRidge learner;
    ModelWeightsPacket m_p2a{}, m_p2b{};
    RidgeFitConfig cfg_a{}; cfg_a.fit_p2b = false; cfg_a.model_version = 2u; cfg_a.val_fraction = 0.25f;
    RidgeFitConfig cfg_b{}; cfg_b.fit_p2b = true;  cfg_b.model_version = 3u; cfg_b.val_fraction = 0.25f;
    const auto ma = learner.fit(rev_samples, cfg_a, m_p2a);
    const auto mb = learner.fit(rev_samples, cfg_b, m_p2b);
    if (ma.train_val_group_leak || mb.train_val_group_leak) {
        r.detail = "train-to-holdout independent group leak detected!"; return r;
    }
    if (!(ma.val_cos_err < ma.p0_val_cos_err * 0.5f && mb.val_cos_err < mb.p0_val_cos_err * 0.5f)) {
        r.detail = "P2a/P2b did not beat P0 on visible reversal (p0=" + std::to_string(ma.p0_val_cos_err) +
                   " p2a=" + std::to_string(ma.val_cos_err) + " p2b=" + std::to_string(mb.val_cos_err) + ")";
        return r;
    }

    // Hidden unidentifiable switch: same (z, f1), flipped target randomly -> honest high error!
    std::vector<StoredSample> hid_samples;
    for (uint32_t i = 0; i < 40; ++i) {
        bool flip = (splitmix(rng) & 1ULL) != 0ULL;
        hid_samples.push_back(make_reversal_sample(100 + i, 100 + i, false, flip));
    }
    ModelWeightsPacket m_hid{};
    const auto mh = learner.fit(hid_samples, cfg_a, m_hid);
    if (mh.val_cos_err < 0.05f) {
        r.detail = "hidden switch unexpectedly achieved near-zero error (possible leak!)"; return r;
    }

    // Upload zero model vs fitted P2a to GPU backend and verify output visibly changes!
    float z[V4_DIM]; unit_vec(0, z);
    uint16_t hz[V4_DIM]; encode_f16(z, hz);
    ActId aid{{1, 9001}};
    std::string err;
    if (!backend.upload_slab_meta_and_rows(0, 1, 1, 0, 1, &aid, hz, &err)) {
        r.detail = "slab upload failed: " + err; return r;
    }
    ModelWeightsPacket m_zero{}; m_zero.zero_init(); m_zero.version = 1u;
    if (!backend.upload_model(0, m_zero, &err) || !backend.upload_model(1, m_p2a, &err)) {
        r.detail = "upload_model failed: " + err; return r;
    }

    auto run_model = [&](uint32_t slot, BatchOutputItem& out) -> bool {
        PreparedWorkQueueDescriptor d{};
        d.batch_id = 50 + slot; d.ready_count = 1; d.bucket_size = 1; d.batch_lifetime_ms = 5000;
        d.pred_law = PredLaw::P2A; d.sel_law = SelLaw::T0; d.feature_law = FeatureLaw::F1;
        d.output_slab_id = 1; d.output_capacity = 4; d.mod.rev = 1;
        PreparedContextItem it{};
        it.frontier.head_act_id = aid;
        it.frontier.head_hint = PhysHint{0, 0, 1, PHYS_HINT_VALID};
        it.frontier.status = FrontierStatus::READY;
        it.model_slot_idx = slot;
        it.slots[0].present = 1u;
        it.slots[0].act_id = aid;
        it.slots[0].hint = PhysHint{0, 0, 1, PHYS_HINT_VALID};
        it.slots[0].rel_time_ms = -500.0f;
        it.slots[0].time_known = 1u;
        SlabReadLease lease{0, 1, 50, 1, 1};
        BatchProfileStats st{};
        return backend.execute_batch(d, &it, &lease, 1, &out, &st, &err);
    };

    BatchOutputItem o_zero{}, o_fit{};
    if (!run_model(0, o_zero) || !run_model(1, o_fit)) {
        r.detail = "GPU model swap execute_batch failed: " + err; return r;
    }
    const float swap_diff = 1.0f - dot256(o_zero.primary_z_fp32, o_fit.primary_z_fp32);
    if (o_fit.emitted_primary == 0 || swap_diff < 1e-4f) {
        r.detail = "uploaded P2a model did not alter GPU output (diff=" + std::to_string(swap_diff) + ")";
        return r;
    }
    r.passed = true;
    r.detail = "p0=" + std::to_string(ma.p0_val_cos_err) +
               " p2a=" + std::to_string(ma.val_cos_err) +
               " p2b=" + std::to_string(mb.val_cos_err) +
               " hid=" + std::to_string(mh.val_cos_err) +
               " gpu_swap_diff=" + std::to_string(swap_diff);
    return r;
}

// ---------------------------------------------------------------------------
// S2-2: H0/H1a/H1b, basis rotation rejection -> H0 fallback, SampleStore as-of
// ---------------------------------------------------------------------------
static ExtTestResult test_s2_2_h1_rotation_and_sample_store() {
    ExtTestResult r{"s2_2_h1_rotation_and_sample_store", false, ""};
    uint64_t rng = 0xCAFEBABEULL;
    const size_t N = 24;
    std::vector<std::vector<float>> f1_buf(N, std::vector<float>(V4_F1_BASE_DIM, 0.0f));
    std::vector<const float*> ptrs(N);
    std::vector<OccRole> roles(N, OccRole::OBSERVED_REPORT);
    std::vector<uint64_t> seqs(N);
    for (size_t i = 0; i < N; ++i) {
        float c1 = rand_sym(rng), c2 = rand_sym(rng);
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            f1_buf[i][j] = c1 * (j < 64 ? 1.0f : 0.0f) + c2 * (j >= 64 && j < 128 ? 1.0f : 0.0f) + 0.05f * rand_sym(rng);
        }
        ptrs[i] = f1_buf[i].data();
        roles[i] = (i % 3 == 0) ? OccRole::IMAGINED : OccRole::OBSERVED_REPORT;
        seqs[i] = 10 + i;
    }

    RepH1 h1a, h1b;
    if (!h1a.fit_h1a(ptrs, roles, seqs, 16u, 1u) || h1a.h_dim() != 16u) {
        r.detail = "H1a fit failed"; return r;
    }
    std::vector<ContrastPair> pairs(6);
    for (size_t i = 0; i < pairs.size(); ++i) {
        std::memcpy(pairs[i].g1, f1_buf[i * 2].data(), V4_F1_BASE_DIM * sizeof(float));
        std::memcpy(pairs[i].g2, f1_buf[i * 2 + 1].data(), V4_F1_BASE_DIM * sizeof(float));
        pairs[i].public_release_seq = 50 + i;
    }
    if (!h1b.fit_h1b(ptrs, roles, seqs, pairs, 16u, 2u) || h1b.mode() != HBasisMode::H1B_MIXED_CONTRAST) {
        r.detail = "H1b fit failed"; return r;
    }

    float h_out[V4_H_MAX_DIM]; uint64_t h_mask = 0;
    if (!h1a.project(f1_buf[0].data(), h_out, h_mask) || h_mask == 0) {
        r.detail = "H1a projection failed"; return r;
    }
    const uint64_t orig_sig = h1a.state().signature_hash;
    // Rotate K rows -> compatibility check MUST reject old model signature!
    HBasisState rot = h1a.state();
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) std::swap(rot.K[j], rot.K[V4_F1_BASE_DIM + j]);
    h1a.set_state_for_test(rot);
    if (h1a.check_compatible(1u, 16u, orig_sig)) {
        r.detail = "rotated H basis passed compatibility check!"; return r;
    }
    h1a.reset_h0();
    if (h1a.mode() != HBasisMode::H0_ABSENT || h1a.h_dim() != 0) {
        r.detail = "H0 fallback failed"; return r;
    }

    // SampleStore as-of rematerialization returns EXPIRED_NOT_RETAINED after slab reclaim
    SlabStore slabs(SlabStoreConfig{2, 16, 64 * 1024, 64 * 1024, RetentionPolicy::R1_STRATIFIED, 0.1f, 1});
    const uint32_t sid = slabs.allocate_writing_slab(0);
    float zv[V4_DIM]; unit_vec(2, zv);
    OccurrenceMeta om{}; slabs.id_alloc().alloc_typed(om.act_id);
    PhysHint hh{};
    slabs.append_occurrence(sid, om, zv, hh);
    slabs.publish_slab(sid, 10);

    SampleStore ss;
    StoredSample smp{};
    smp.recipe.anchor_act_id = om.act_id;
    smp.recipe.slot_count = 1;
    smp.recipe.slots[0].present = 1u;
    smp.recipe.slots[0].act_id = om.act_id;
    smp.recipe.slots[0].hint = hh;
    smp.recipe.independent_group_key = 55u;
    smp.recipe.effective_credit = 1.0f;
    smp.target_release_seq = 20;
    std::memcpy(smp.anchor_z, zv, sizeof(zv));
    std::memcpy(smp.target_y, zv, sizeof(zv));
    if (!ss.add_sample(smp)) { r.detail = "SampleStore add_sample failed"; return r; }
    // Duplicate same sample must be rejected (credit capped <= 1.0)
    if (ss.add_sample(smp) || ss.group_credit_used(55u) > 1.0001f) {
        r.detail = "SampleStore failed dedup/credit cap"; return r;
    }

    float out_az[V4_DIM], out_sv[V4_F1_SLOTS][V4_DIM];
    ResolveStatus rs = ResolveStatus::UNAVAILABLE;
    if (!ss.rematerialize_as_of(0, slabs, out_az, out_sv, rs) || rs != ResolveStatus::EXACT) {
        r.detail = "live as-of rematerialize failed"; return r;
    }
    slabs.request_retire(sid, 20);
    slabs.try_reclaim(sid);
    if (ss.rematerialize_as_of(0, slabs, out_az, out_sv, rs) ||
        (rs != ResolveStatus::EXPIRED_NOT_RETAINED && rs != ResolveStatus::UNAVAILABLE)) {
        r.detail = "reclaimed slab silently rematerialized!"; return r;
    }
    r.passed = true;
    r.detail = "h1a/h1b=ok rot_reject_h0=true as_of_expired_status=" + std::to_string(static_cast<int>(rs));
    return r;
}

// ---------------------------------------------------------------------------
// S2-3: A3 durable bridge surviving A1 decay + distinct-episode reuse + Rn0
// ---------------------------------------------------------------------------
static ExtTestResult test_s2_3_a3_bridges_and_rn0() {
    ExtTestResult r{"s2_3_a3_bridges_and_rn0", false, ""};
    AssociationStore assoc;
    A3BridgeStore a3;
    WindowId win{{1, 777}};
    ActId aid{{1, 888}};
    PhysHint hh{0, 2, 1, PHYS_HINT_VALID};
    A1PrimeKey pk{win, OccRole::OBSERVED_REPORT, {}, 1u};
    assoc.pulse_a1(pk, aid, hh, 1000, LogicalId{1, 1}, 10);

    if (!a3.nominate(0xBEEFULL, 1u, win, aid, hh, OccRole::IMAGINED, 101ULL, 1000, 10)) {
        r.detail = "A3 nominate failed"; return r;
    }
    const float w0 = a3.query(0xBEEFULL, 1000, 4)[0].strength;
    // Same-episode reuse (fork spam!) must NOT inflate strength
    a3.record_reuse(0xBEEFULL, win, 101ULL, 2000, 11);
    const float w_dup = a3.query(0xBEEFULL, 2000, 4)[0].strength;
    if (std::fabs(w_dup - w0) > 1e-6f) {
        r.detail = "A3 inflated on duplicate same-episode reuse!"; return r;
    }
    // Distinct-episode reuse at t=120s (A1 tau=10s completely decayed!)
    const float a1_late = assoc.query_a1(pk, 121000);
    if (a1_late >= 0.05f) { r.detail = "A1 unexpectedly still active at 120s"; return r; }
    a3.record_reuse(0xBEEFULL, win, 202ULL, 121000, 50);
    auto brs = a3.query(0xBEEFULL, 121000, 4);
    if (brs.empty() || !(brs[0].strength > w0)) {
        r.detail = "A3 did not survive A1 decay or consolidate on distinct reuse"; return r;
    }
    // Removal control
    if (!a3.remove_bridge(0xBEEFULL, win) || !a3.query(0xBEEFULL, 121000, 4).empty()) {
        r.detail = "A3 bridge removal control failed"; return r;
    }

    // Rn0 vs direct residual scan
    std::vector<StoredSample> smp;
    for (uint32_t i = 0; i < 8; ++i) smp.push_back(make_reversal_sample(i + 1, i + 1, (i % 2) == 1, false));
    std::vector<Rn0Nomination> noms(1);
    noms[0].nom_id = 1; noms[0].issuing_act_id = aid; noms[0].cue_f1[0] = 1.0f;
    noms[0].proposed_gate_score = 0.8f; noms[0].outcome_diff_norm = 0.5f;
    const auto cmp = LearnerRidge::compare_rn0_vs_direct_scan(smp, noms);
    if (!v4_isfinite(cmp.rn0_explained_variance) || !v4_isfinite(cmp.direct_explained_variance)) {
        r.detail = "Rn0 comparator returned non-finite metric"; return r;
    }
    r.passed = true;
    r.detail = "a1_120s=" + std::to_string(a1_late) + " a3_w=" + std::to_string(w0) + "->" +
               std::to_string(brs[0].strength) + " rn0=" + std::to_string(cmp.rn0_explained_variance);
    return r;
}

// ---------------------------------------------------------------------------
// S3-1: M6 reciprocal vs fixed/shuffled + DeficitLane + D0/D1 masked contingency
// ---------------------------------------------------------------------------
static ExtTestResult test_s3_1_m6_modulation_and_d1() {
    ExtTestResult r{"s3_1_m6_modulation_and_d1", false, ""};
    ModulationController mc_norm(ModControllerConfig{ModMode::NORMAL});
    ModulationController mc_fix(ModControllerConfig{ModMode::FIXED});
    ModulationController mc_shuf(ModControllerConfig{ModMode::SHUFFLED});

    CognitiveDrives drives{0.9f, 0.8f, 0.7f, 0.2f, 0.1f, 0.6f};
    for (uint64_t t = 200; t <= 1200; t += 200) {
        mc_norm.update(t, drives, t / 100);
        mc_fix.update(t, drives, t / 100);
        mc_shuf.update(t, drives, t / 100);
    }
    float norm_mag = 0.0f, fix_mag = 0.0f, diff_shuf = 0.0f;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        norm_mag += std::fabs(mc_norm.channel(i));
        fix_mag  += std::fabs(mc_fix.channel(i));
        diff_shuf += std::fabs(mc_norm.channel(i) - mc_shuf.channel(i));
    }
    if (norm_mag < 0.05f || fix_mag > 1e-6f || diff_shuf < 1e-4f) {
        r.detail = "M6 normal/fixed/shuffled control failed (norm=" + std::to_string(norm_mag) +
                   " fix=" + std::to_string(fix_mag) + " diff=" + std::to_string(diff_shuf) + ")";
        return r;
    }

    // DeficitLaneAllocator responds to M6 perturbation and returns -1 when idle
    DeficitLaneAllocator alloc;
    alloc.configure_default_lanes();
    if (alloc.pick_next_lane(mc_norm.snapshot()) != -1) {
        r.detail = "allocator manufactured work when all lanes idle!"; return r;
    }
    alloc.set_lane_ready(0, 4, 1.0f);
    ModulationSnapshot m_lo{}, m_hi{};
    m_lo.m[1] = -1.0f; m_hi.m[1] = 1.0f;  // lane 0 couples to m[1]/m[2]
    const float w_lo = alloc.effective_weight(0, m_lo);
    const float w_hi = alloc.effective_weight(0, m_hi);
    if (std::fabs(w_hi - w_lo) < 1e-3f) {
        r.detail = "DeficitLaneAllocator insensitive to M6"; return r;
    }

    // D0 vs D1 masked contingency (NAN ignored, no reply/silence reward)
    DispositionStore d1;
    d1.set_enabled(false);
    d1.record(42ULL, 1u, 1ULL, 0.9f, 0.5f, 0.5f, 0.0f, false, 100);
    if (d1.query_offset(42ULL, 1u) != 0.0f) { r.detail = "D0 disabled returned nonzero"; return r; }
    d1.set_enabled(true);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    d1.record(42ULL, 1u, 1ULL, qnan, qnan, qnan, qnan, false, 100);
    d1.record(42ULL, 1u, 2ULL, 0.8f, 0.5f, 0.5f, 0.0f, false, 200);
    d1.record(42ULL, 1u, 3ULL, 0.9f, 0.5f, 0.5f, 0.0f, false, 300);
    d1.record(42ULL, 1u, 4ULL, 0.1f, 0.1f, 0.1f, 0.0f, true,  400);  // no-op baseline
    d1.record(42ULL, 1u, 5ULL, 0.1f, 0.1f, 0.1f, 0.0f, true,  500);
    const float off = d1.query_offset(42ULL, 1u);
    if (!(off > 0.05f)) { r.detail = "D1 contingency offset not positive (" + std::to_string(off) + ")"; return r; }
    r.passed = true;
    r.detail = "m6_mag=" + std::to_string(norm_mag) + " d1_off=" + std::to_string(off);
    return r;
}

// ---------------------------------------------------------------------------
// S3-2: Law shadow/drain/retire + isolated lineage fork
// ---------------------------------------------------------------------------
static ExtTestResult test_s3_2_law_shadow_drain_and_fork() {
    ExtTestResult r{"s3_2_law_shadow_drain_and_fork", false, ""};
    LawRegistry reg;
    reg.seed_defaults(1ULL);
    LawProfileDesc cand{};
    cand.profile_id = ProfileId{1ULL, 99ULL};
    cand.family = LawFamily::PREDICTION;
    cand.impl_id = 2; cand.version = 2; cand.schema_version = V4_ABI_VERSION; cand.backend_mask = 0x7u;
    std::string err;
    if (!reg.install_shadow(cand, &err)) { r.detail = "install_shadow failed: " + err; return r; }
    const auto* sc = reg.get(cand.profile_id);
    if (!sc || sc->shadow_only != 1 || sc->routing_prob != 0.0f) {
        r.detail = "shadow install did not force zero influence"; return r;
    }
    if (!reg.step_routing(cand.profile_id, 1, &err) || std::fabs(reg.get(cand.profile_id)->routing_prob - 0.1f) > 1e-5f) {
        r.detail = "0.1-step routing failed"; return r;
    }
    if (!reg.acquire_lease(cand.profile_id) || !reg.begin_drain(cand.profile_id)) {
        r.detail = "acquire/drain failed"; return r;
    }
    if (reg.try_retire(cand.profile_id, &err)) {
        r.detail = "retired law while active lease remained!"; return r;
    }
    reg.release_lease(cand.profile_id);
    if (!reg.try_retire(cand.profile_id, &err)) {
        r.detail = "retire failed after lease release: " + err; return r;
    }
    if (!reg.get_fallback(LawFamily::PREDICTION)) {
        r.detail = "fallback lost after retire"; return r;
    }

    // Isolated lineage fork via CheckpointStore::fork_from
    const std::string base = "/tmp/v4_suite_fork_" + std::to_string(std::rand());
    const std::string src_dir = base + "/parent";
    const std::string dst_dir = base + "/child";
    std::filesystem::remove_all(base);

    CheckpointStore cs(CheckpointConfig{src_dir});
    CheckpointPayload p{};
    p.generation = 1; p.ns_epoch = 10; p.saved_wall_epoch_ms = 100000; p.lifetime_ms = 5000;
    p.applied_credit_ids = {111ULL, 222ULL};
    p.wait_winners = {333ULL};
    p.lineage_id = "parent";
    if (!cs.save(p, 100000, true, &err)) {
        std::filesystem::remove_all(base);
        r.detail = "parent save failed: " + err; return r;
    }
    const auto fr = cs.fork_from(src_dir, dst_dir, "child", 105000);
    std::filesystem::remove_all(base);
    if (!fr.ok || fr.new_ns_epoch <= p.ns_epoch || fr.payload.lineage_id != "child") {
        r.detail = "fork_from failed or aliased ns_epoch: " + fr.error; return r;
    }
    r.passed = true;
    r.detail = "shadow_0.1_drain_retire=true fork_ns=" + std::to_string(p.ns_epoch) + "->" + std::to_string(fr.new_ns_epoch);
    return r;
}

// ---------------------------------------------------------------------------
// S3-3: R0 vs R1 retention, torn checkpoint fallback, credit dedup, downtime aging
// ---------------------------------------------------------------------------
static ExtTestResult test_s3_3_r0_r1_torn_ckpt_credit_downtime() {
    ExtTestResult r{"s3_3_r0_r1_torn_ckpt_credit_downtime", false, ""};
    GeometryProfile gp; gp.init_matryoshka_identity_scaled(1, 3);
    auto fill_store = [&](RetentionPolicy pol, WindowId& rare_id) {
        SlabStoreConfig cfg;
        cfg.n_slabs = 2; cfg.rows_per_slab = 16;
        cfg.max_warm_bytes = 512;
        cfg.max_cold_bytes = sizeof(ColdWindowSummary) * 4;
        cfg.retention_policy = pol; cfg.r1_rare_share = 0.25f;
        SlabStore s(cfg);
        float z0[V4_DIM], z1[V4_DIM]; unit_vec(1, z0); unit_vec(9, z1);
        for (int i = 0; i < 8; ++i) {
            WarmWindowEntry w{};
            s.id_alloc().alloc_typed(w.window_id);
            if (i == 0) rare_id = w.window_id;
            w.geom_key = gp.key;
            w.rclass = (i == 0) ? RetentionClass::RARE_CONTRADICTORY : RetentionClass::ORDINARY_OBSERVED;
            w.z_start_fp16.resize(V4_DIM); w.z_end_fp16.resize(V4_DIM);
            encode_f16(z0, w.z_start_fp16.data()); encode_f16(z1, w.z_end_fp16.data());
            s.store_warm_window(w, &gp);
        }
        return s.stats().rare_retained_count;
    };
    WindowId r0_id, r1_id;
    const uint64_t r0_rare = fill_store(RetentionPolicy::R0_RING, r0_id);
    const uint64_t r1_rare = fill_store(RetentionPolicy::R1_STRATIFIED, r1_id);
    if (!(r0_rare == 0 && r1_rare >= 1)) {
        r.detail = "R1 failed to retain rare window under pressure (r0=" +
                   std::to_string(r0_rare) + " r1=" + std::to_string(r1_rare) + ")";
        return r;
    }

    // Torn newest checkpoint -> fallback to previous valid root + downtime aging + credit dedup
    const std::string dir = "/tmp/v4_suite_ckpt_" + std::to_string(std::rand());
    std::filesystem::remove_all(dir);
    CheckpointStore cs(CheckpointConfig{dir});
    std::string err;
    CheckpointPayload p1{};
    p1.generation = 1; p1.ns_epoch = 5; p1.saved_wall_epoch_ms = 200000; p1.lifetime_ms = 4000;
    p1.applied_credit_ids = {7777ULL};
    CheckpointPayload p2 = p1; p2.generation = 2; p2.saved_wall_epoch_ms = 201000; p2.lifetime_ms = 5000;
    if (!cs.save(p1, 200000, true, &err) || !cs.save(p2, 201000, true, &err)) {
        std::filesystem::remove_all(dir);
        r.detail = "ckpt save failed: " + err; return r;
    }
    // Corrupt latest checkpoint file!
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string fname = entry.path().filename().string();
        if (fname.find("latest") != std::string::npos) {
            std::ofstream ofs(entry.path(), std::ios::binary | std::ios::trunc);
            ofs << "TORN_BYTES_CORRUPT";
        }
    }
    const auto rr = cs.restore(208000);  // 8s real elapsed downtime since p1!
    std::filesystem::remove_all(dir);
    if (!rr.ok || !rr.used_previous_fallback || rr.restored_gen != 1 || rr.downtime_elapsed_ms != 8000) {
        r.detail = "torn ckpt fallback failed (ok=" + std::to_string(rr.ok) +
                   " fb=" + std::to_string(rr.used_previous_fallback) +
                   " gen=" + std::to_string(rr.restored_gen) +
                   " dt=" + std::to_string(rr.downtime_elapsed_ms) + ")";
        return r;
    }
    // Duplicate credit rejected after restore
    std::unordered_set<uint64_t> applied(rr.payload.applied_credit_ids.begin(),
                                         rr.payload.applied_credit_ids.end());
    if (CheckpointStore::apply_credit_once(applied, 7777ULL) ||
        !CheckpointStore::apply_credit_once(applied, 8888ULL)) {
        r.detail = "credit dedup failed after restore"; return r;
    }
    // Downtime genuinely ages A1 priming
    AssociationStore assoc;
    WindowId w{{1, 55}}; ActId a{{1, 56}}; PhysHint h{0, 0, 1, PHYS_HINT_VALID};
    A1PrimeKey pk{w, OccRole::OBSERVED_REPORT, {}, 1u};
    assoc.pulse_a1(pk, a, h, rr.payload.lifetime_ms, LogicalId{1, 1}, 1);
    const float p_before = assoc.query_a1(pk, rr.payload.lifetime_ms);
    const float p_after  = assoc.query_a1(pk, rr.new_lifetime_ms);
    if (!(p_after < p_before)) { r.detail = "downtime did not age A1 priming"; return r; }
    r.passed = true;
    r.detail = "r0_rare=0 r1_rare=" + std::to_string(r1_rare) +
               " torn_fb_gen=1 dt_ms=8000 credit_dedup=true";
    return r;
}

}  // namespace

std::vector<ExtTestResult> run_s23_tests(IBatchBackend& backend) {
    std::vector<ExtTestResult> out;
    out.push_back(test_s2_1_pred_laws_gpu_model_swap(backend));
    out.push_back(test_s2_2_h1_rotation_and_sample_store());
    out.push_back(test_s2_3_a3_bridges_and_rn0());
    out.push_back(test_s3_1_m6_modulation_and_d1());
    out.push_back(test_s3_2_law_shadow_drain_and_fork());
    out.push_back(test_s3_3_r0_r1_torn_ckpt_credit_downtime());
    return out;
}

}  // namespace v4_suite_ext
