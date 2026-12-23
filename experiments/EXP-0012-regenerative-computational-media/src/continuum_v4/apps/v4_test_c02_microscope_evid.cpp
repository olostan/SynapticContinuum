// SynapticContinuum V4 (Campaign 02) — Standalone unit test for:
//   1. EvidenceMatcher transitive Gen-2 watermark enforcement (rel_wm, scope_wm, interp_wm, max_public_release_seq)
//   2. EvidenceView exact EvidId retention + lookup_revisions_for_ref()
//   3. SemanticMicroscope JSONL v3 emission (<= 32 KiB, valid JSON, finite values)
//   4. ActId -> EvidId linkage AND RelId -> RevId revision linkage (support_mass/contradict_mass/effective_applicability)
//   5. Honest pending_outcome -> deferred evidence_updates.jsonl settlement -> expired_unavailable when unretained

#include "../common/v4_geometry.hpp"
#include "../runtime/microscope.hpp"
#include "../runtime/relation_store.hpp"
#include "../world_organs/evidence_matcher.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

v4::GeometryProfile make_test_geom() {
    v4::GeometryProfile gp;
    gp.key.space_id = 42ULL;
    gp.key.version  = 2u;
    gp.key.dim      = v4::V4_DIM;
    gp.model_id     = "test-eg2";
    gp.snapshot_rev = "rev0";
    return gp;
}

void make_unit_vec(float out[v4::V4_DIM], uint32_t hot_idx) {
    for (uint32_t i = 0; i < v4::V4_DIM; ++i) out[i] = 0.0f;
    out[hot_idx % v4::V4_DIM] = 1.0f;
}

v4::PredictionCommitment make_commit(uint64_t seq,
                                     uint64_t receipt_seq,
                                     uint64_t max_rel_seq,
                                     uint64_t target_time_ms,
                                     v4::ActId anchor_act) {
    v4::PredictionCommitment c;
    c.pred_id                = v4::PredId{1ULL, seq};
    c.traj_id                = v4::TrajId{1ULL, 1ULL};
    c.anchor_act_id          = anchor_act;
    c.group_id               = v4::GroupId{1ULL, seq};
    c.kind                   = v4::ForecastKind::PROSPECTIVE_PUBLIC;
    c.time_domain            = v4::TimeDomain::LIFETIME_MS;
    c.valid_flag             = 1u;
    c.receipt_seq            = receipt_seq;
    c.max_public_release_seq = max_rel_seq;
    c.target_time_ms         = target_time_ms;
    c.horizon_ms             = 100u;
    c.tolerance_ms           = 50u;
    c.model_version          = 7u;
    c.uncertainty            = 0.25f;
    c.is_shadow              = 0u;
    make_unit_vec(c.predicted_z, 3u);
    return c;
}

std::string read_file_all(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
}

bool contains_nonfinite_token(const std::string& s) {
    return s.find("NaN") != std::string::npos ||
           s.find("nan") != std::string::npos ||
           s.find("Infinity") != std::string::npos ||
           s.find("-inf") != std::string::npos;
}

void test_gen2_watermark_enforcement() {
    auto gp = make_test_geom();
    auto anchor = v4::ActId{1ULL, 100ULL};

    // 1. Direct WatermarkBundle checks for rel_wm / scope_wm / interp_wm
    {
        auto c = make_commit(1, 5, 5, 1000, anchor);
        v4::WatermarkBundle wm_rel{};
        wm_rel.rel_wm = 10;
        assert(v4::EvidenceMatcher::check_prospective_cut(c, wm_rel, 10) ==
               v4::ProspectiveRejectReason::WATERMARK_CONTAMINATED_REL);

        v4::WatermarkBundle wm_scope{};
        wm_scope.scope_wm = 12;
        assert(v4::EvidenceMatcher::check_prospective_cut(c, wm_scope, 10) ==
               v4::ProspectiveRejectReason::WATERMARK_CONTAMINATED_SCOPE);

        v4::WatermarkBundle wm_interp{};
        wm_interp.interp_wm = 10;
        assert(v4::EvidenceMatcher::check_prospective_cut(c, wm_interp, 10) ==
               v4::ProspectiveRejectReason::WATERMARK_CONTAMINATED_INTERP);

        // Clean strictly < target_release_seq
        v4::WatermarkBundle wm_clean{};
        wm_clean.rel_wm    = 9;
        wm_clean.scope_wm  = 9;
        wm_clean.interp_wm = 9;
        assert(v4::EvidenceMatcher::check_prospective_cut(c, wm_clean, 10) ==
               v4::ProspectiveRejectReason::NONE);
    }

    // 2. End-to-end EvidenceMatcher rejects leaked max_public_release_seq >= target_release_seq
    {
        v4::EvidenceMatcher em(1ULL);
        auto leaked_c = make_commit(2, 5, /*max_public_release_seq=*/10, 1000, anchor);
        v4::ProspectiveRejectReason rr = v4::ProspectiveRejectReason::NONE;
        assert(em.admit_commitment(leaked_c, v4::WatermarkBundle{}, gp.key, 1u, 11u, 1u, -1.0f, &rr));
        assert(rr == v4::ProspectiveRejectReason::NONE);

        v4::ObservationPacket obs;
        obs.world_epoch         = 1u;
        obs.packet_seq          = 20u;
        obs.track_hint          = 11u;
        obs.time_domain         = v4::TimeDomain::LIFETIME_MS;
        obs.source_time_ms      = 1000u;
        obs.public_release_seq  = 10u;  // equal to max_public_release_seq -> leak!
        obs.geom_key            = gp.key;
        obs.reported_confidence = 0.9f;
        make_unit_vec(obs.z_256, 3u);

        std::vector<v4::EvidenceRecord> out;
        em.ingest_observation(obs, v4::ActId{1ULL, 200ULL}, out);
        assert(out.size() == 1u);
        assert(out[0].status == v4::EvidenceStatus::INELIGIBLE_LEAK);
        assert(out[0].valid_prospective == 0u);
        assert(out[0].leaked_cut == 1u);
        assert(em.stats().leaked_watermark == 1u);
    }

    std::printf("[PASS] test_gen2_watermark_enforcement\n");
}

void test_evid_and_revision_linkage_and_deferred_updates() {
    fs::path tmp = fs::temp_directory_path() / "v4_test_c02_microscope_evid";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const std::string samples_path = (tmp / "microscope_samples.jsonl").string();
    const std::string updates_path = (tmp / "evidence_updates.jsonl").string();

    auto gp = make_test_geom();
    v4::EvidenceMatcher em(1ULL);
    v4::EpistemicRevisionStore rev_store(64u);

    v4::SemanticMicroscope ms;
    assert(ms.configure(samples_path, /*interval_ms=*/1, "", "", gp,
                        1024ULL * 1024ULL, 1ULL, "host", "run1", "lin1"));

    // Case A: Act captured while outcome is PENDING -> deferred settlement writes evidence_updates.jsonl
    v4::ActId act_pending{1ULL, 1001ULL};
    v4::ActId obs_settled{1ULL, 1002ULL};
    auto commit_pending = make_commit(10, 2, 2, 500, act_pending);
    assert(em.admit_commitment(commit_pending, v4::WatermarkBundle{}, gp.key, 10u, 55u, 1u));

    v4::MicroscopeCaptureV2 cap_pending;
    cap_pending.lifetime_ms         = 400u;
    cap_pending.act_id              = act_pending;
    cap_pending.traj_id             = v4::TrajId{1ULL, 1ULL};
    cap_pending.scope_id            = v4::ScopeId{1ULL, 7ULL};
    cap_pending.scope_kind          = static_cast<uint8_t>(v4::ScopeKind::DIRECT_OBSERVED);
    cap_pending.rep_time.rep_time_ms = -86400000LL;  // signed negative time
    cap_pending.rep_time.utterance_time_ms = 0LL;
    cap_pending.rep_time.receipt_lifetime_ms = 400u;
    cap_pending.rep_time.public_release_seq = 2u;
    cap_pending.rep_time.time_domain_id = 4u;
    cap_pending.rep_time.rep_time_known = 1u;
    cap_pending.rep_time.utterance_known = 1u;
    cap_pending.relation_route_hits = 2u;
    cap_pending.revision_route_hits = 1u;
    cap_pending.origin_kind         = "endogenous_prop";
    cap_pending.has_primary_z       = true;
    make_unit_vec(cap_pending.primary_z, 3u);

    auto ev_view_before = em.evidence_view();
    assert(ms.try_capture(cap_pending, ev_view_before.get(), rev_store.snapshot().get()));
    assert(ms.pending_evidence_count() == 1u);

    // Now observation arrives and settles the commitment!
    v4::ObservationPacket obs;
    obs.world_epoch         = 1u;
    obs.packet_seq          = 50u;
    obs.track_hint          = 55u;
    obs.time_domain         = v4::TimeDomain::LIFETIME_MS;
    obs.source_time_ms      = 500u;
    obs.public_release_seq  = 20u;
    obs.geom_key            = gp.key;
    obs.reported_confidence = 0.85f;
    make_unit_vec(obs.z_256, 3u);

    std::vector<v4::EvidenceRecord> matched;
    em.ingest_observation(obs, obs_settled, matched);
    assert(matched.size() == 1u);
    assert(matched[0].evid_id.valid());

    // Verify EvidenceView retains exact EvidId
    auto ev_view_after = em.evidence_view();
    v4::EvidenceLinkRecord lr;
    assert(ev_view_after->lookup_for_act(act_pending, lr));
    assert(lr.evid_id == matched[0].evid_id);
    assert(lr.pred_id == commit_pending.pred_id);
    assert(lr.matched_obs_act_id == obs_settled);
    assert(lr.status == v4::EvidenceStatus::MATCHED_CLEAN);
    assert(std::fabs(lr.confidence - 0.85f) < 1e-5f);
    assert(std::fabs(lr.uncertainty - 0.25f) < 1e-5f);

    // Resolve deferred link (allow brief yield if writer thread momentarily holds queue_mu_)
    size_t resolved = 0;
    for (int tries = 0; tries < 50 && resolved == 0; ++tries) {
        resolved = ms.try_resolve_pending_evidence(
            ev_view_after.get(), rev_store.snapshot().get(), /*now_lifetime_ms=*/600u, /*max_age_ms=*/5000u);
        if (resolved == 0) std::this_thread::yield();
    }
    assert(resolved == 1u);
    assert(ms.pending_evidence_count() == 0u);

    // Case B: Relation -> EpistemicRevision linkage at capture time
    v4::RelId rel_id{1ULL, 300ULL};
    v4::TaggedRef rel_ref{rel_id.id, v4::RefKind::RELATION};
    v4::EpistemicRevision rev1;
    rev1.rev_id                = v4::RevId{1ULL, 401ULL};
    rev1.target_ref            = rel_ref;
    rev1.source_id_hash        = 111u;
    rev1.independent_group_key = 1u;
    rev1.public_release_seq    = 25u;
    rev1.kind                  = v4::RevisionKind::CORROBORATE;
    rev1.confidence            = 0.8f;
    rev1.weight                = 1.0f;
    assert(rev_store.append_revision(rev1));

    v4::EpistemicRevision rev2;
    rev2.rev_id                = v4::RevId{1ULL, 402ULL};
    rev2.target_ref            = rel_ref;
    rev2.source_id_hash        = 222u;
    rev2.independent_group_key = 2u;
    rev2.public_release_seq    = 26u;
    rev2.kind                  = v4::RevisionKind::CONTRADICT;
    rev2.confidence            = 0.6f;
    rev2.weight                = 1.0f;
    assert(rev_store.append_revision(rev2));

    auto interp_view = rev_store.snapshot();
    v4::TargetInterpretation ti;
    assert(v4::EvidenceMatcher::lookup_revisions_for_ref(rel_ref, interp_view.get(), ti));
    assert(ti.latest_rev_id == rev2.rev_id);
    assert(ti.support_mass > 0.0f);
    assert(ti.contradict_mass > 0.0f);

    auto capture_retry = [&](const v4::MicroscopeCaptureV2& c,
                             const v4::EvidenceView* ev,
                             const v4::InterpretationView* iv) -> bool {
        for (int tries = 0; tries < 50; ++tries) {
            if (ms.try_capture(c, ev, iv)) return true;
            std::this_thread::yield();
        }
        return false;
    };

    v4::MicroscopeCaptureV2 cap_rev;
    cap_rev.lifetime_ms   = 700u;
    cap_rev.act_id        = v4::ActId{1ULL, 2001ULL};
    cap_rev.linked_rel_id = rel_id;
    cap_rev.scope_id      = v4::ScopeId{1ULL, 9ULL};
    cap_rev.scope_kind    = static_cast<uint8_t>(v4::ScopeKind::DEPICTED_MEDIA);
    cap_rev.origin_kind   = "recalled";
    assert(capture_retry(cap_rev, ev_view_after.get(), interp_view.get()));

    // Case C: Unretained pending act ages out -> honest expired_unavailable update
    v4::MicroscopeCaptureV2 cap_exp;
    cap_exp.lifetime_ms = 100u;
    cap_exp.act_id      = v4::ActId{1ULL, 3001ULL};
    cap_exp.origin_kind = "imagined";
    assert(capture_retry(cap_exp, ev_view_after.get(), interp_view.get()));
    size_t expired = 0;
    for (int tries = 0; tries < 50 && expired == 0; ++tries) {
        expired = ms.try_resolve_pending_evidence(
            ev_view_after.get(), interp_view.get(), /*now_lifetime_ms=*/9000u, /*max_age_ms=*/1000u);
        if (expired == 0) std::this_thread::yield();
    }
    assert(expired == 1u);

    // Format check for JSONL v3 record size <= 32 KiB & finite values
    bool partial = false;
    std::string formatted = ms.format_record_v2_for_test(cap_pending, 999u, &partial);
    assert(!partial);
    assert(formatted.size() <= v4::SemanticMicroscope::kMaxRecordBytes);
    assert(formatted.find("\"schema\":3") != std::string::npos);
    assert(formatted.find("\"scope_kind_name\":\"DIRECT_OBSERVED\"") != std::string::npos);
    assert(formatted.find("\"origin_kind\":\"endogenous_prop\"") != std::string::npos);
    assert(formatted.find("\"relation_route_hits\":2") != std::string::npos);
    assert(formatted.find("\"revision_route_hits\":1") != std::string::npos);
    assert(!contains_nonfinite_token(formatted));

    ms.stop();

    const std::string samples_txt = read_file_all(samples_path);
    const std::string updates_txt = read_file_all(updates_path);

    assert(samples_txt.find("\"schema\":3") != std::string::npos);
    assert(samples_txt.find("\"status_reason\":\"pending_outcome\"") != std::string::npos);
    assert(samples_txt.find("\"status_reason\":\"revision_linked\"") != std::string::npos);
    assert(samples_txt.find("\"latest_rev_id\":\"1:402\"") != std::string::npos);
    assert(samples_txt.find("\"linked_rel_id\":\"1:300\"") != std::string::npos);
    assert(!contains_nonfinite_token(samples_txt));

    assert(updates_txt.find("\"record_type\":\"evidence_update\"") != std::string::npos);
    assert(updates_txt.find("\"status_reason\":\"matched_evid_id\"") != std::string::npos);
    assert(updates_txt.find("\"status_reason\":\"expired_unavailable\"") != std::string::npos);
    assert(!contains_nonfinite_token(updates_txt));

    fs::remove_all(tmp);
    std::printf("[PASS] test_evid_and_revision_linkage_and_deferred_updates\n");
}

}  // namespace

int main() {
    test_gen2_watermark_enforcement();
    test_evid_and_revision_linkage_and_deferred_updates();
    std::printf("[PASS] v4_test_c02_microscope_evid complete\n");
    return 0;
}
