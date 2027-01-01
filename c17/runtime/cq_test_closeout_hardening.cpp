// Campaign 17 — CPU-Only Post-Review Closeout Hardening Regression Suite (ZERO GPU execution!)
// Exercises the EXACT shared production code paths (cq_checkpoint.hpp & cq_inquiry_tx.hpp):
//   H1: Real archived ch_life02_final.ch02 loads & passes full hardened validate_snapshot() (backward compat!)
//   H2: Validator rejects truncated/mismatched vector sizes (adopted_peer, anc_occ, Kinv, inq) BEFORE indexing
//   H3: Validator rejects invalid config/enums/bounds (ridge_lambda<=0, bad inq.status, rival_peer OOB, NaN)
//   H4: Commit-receipt gating: overlapping unsuccessful proposal (committed_rival_slot=-1, full rivals)
//       and successful commit (committed_rival_slot=0) in the same batch emits ONLY for the committed rival!
//   H5: Refutation-before-answer: internal refutation (committed_retro_peer=p) retires live host inquiry
//       to REQ_RESOLVED_INTERNALLY, and subsequent stale answer is rejected by validate_live_inquiry_for_answer()!

#include "../core/cq_checkpoint.hpp"
#include "../core/cq_inquiry_tx.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, name) do { \
    if (cond) { printf("[PASS] %s\n", name); g_pass++; } \
    else { printf("[FAIL] %s\n", name); g_fail++; } \
} while(0)

int main() {
    printf("=== Campaign 17 CPU-Only Closeout Hardening Suite (Zero GPU) ===\n");

    // H1: Real archived CH-Life-02 final checkpoint passes hardened validator
    {
        cq::CQHostSnapshot snap;
        std::string err;
        bool ok = cq::load_ch02_verified("/mnt/work/v4_scratch/c17_archive/ch_life02/ch_life02_final.ch02", snap, 1024, &err);
        CHECK(ok && snap.obs_count == 3420 && snap.endo_rounds == 186,
              "H1_Archived_CHLife02_Final_PassesHardenedValidator");
    }

    // H2: Hardened validator rejects truncated vectors BEFORE indexing (no OOB!)
    {
        cq::CQHostSnapshot base;
        base.resize_for_K(8);
        std::string err;
        bool ok0 = cq::validate_snapshot(base, 8, &err);

        auto s1 = base; s1.adopted_peer.resize(4);
        bool r1 = !cq::validate_snapshot(s1, 8, &err);

        auto s2 = base; s2.anc_occ.resize(10);
        bool r2 = !cq::validate_snapshot(s2, 8, &err);

        auto s3 = base; s3.Kinv.resize(10);
        bool r3 = !cq::validate_snapshot(s3, 8, &err);

        auto s4 = base; s4.inq.resize(2);
        bool r4 = !cq::validate_snapshot(s4, 8, &err);

        CHECK(ok0 && r1 && r2 && r3 && r4, "H2_Validator_RejectsTruncatedVectorsBeforeIndexing");
    }

    // H3: Hardened validator rejects invalid config, enums, rival_peer bounds, and NaN
    {
        cq::CQHostSnapshot base;
        base.resize_for_K(8);
        std::string err;

        auto s1 = base; s1.cfg.ridge_lambda = 0.0f;
        bool r1 = !cq::validate_snapshot(s1, 8, &err);

        auto s2 = base; s2.inq[0].status = 99;
        bool r2 = !cq::validate_snapshot(s2, 8, &err);

        auto s3 = base; s3.inq[0].status = cq::REQ_OPEN; s3.inq[0].chart_id = 0; s3.inq[0].rival_peer = 99;
        bool r3 = !cq::validate_snapshot(s3, 8, &err);

        auto s4 = base; s4.gens[0].kind = 42;
        bool r4 = !cq::validate_snapshot(s4, 8, &err);

        auto s5 = base; s5.cfg.h_decay_tau_s = std::nanf("");
        bool r5 = !cq::validate_snapshot(s5, 8, &err);

        CHECK(r1 && r2 && r3 && r4 && r5, "H3_Validator_RejectsBadConfigEnumsBoundsNaN");
    }

    // H4: Overlapping unsuccessful (full rivals) and successful commits in the same batch
    {
        std::vector<cq::InquiryRequest> inq(cq::MAX_INQ);
        std::vector<cq::EpistemicLineageEvent> lin;
        uint64_t next_req = 1, next_lin = 1;

        // Chart 0 proposed a rival (peer=2), but commit FAILED (committed_rival_slot = -1)!
        cq::ProposeStage sg_fail{};
        sg_fail.has_rashomon = 1;
        sg_fail.rashomon_peer = 2;
        sg_fail.committed_rival_slot = -1;

        // Chart 1 proposed a rival (peer=3) AND commit SUCCEEDED (committed_rival_slot = 0)!
        cq::ProposeStage sg_ok{};
        sg_ok.has_rashomon = 1;
        sg_ok.rashomon_peer = 3;
        sg_ok.committed_rival_slot = 0;

        cq::apply_commit_stage_to_inquiries(0, sg_fail, 10.0, inq, next_req, lin, next_lin);
        cq::apply_commit_stage_to_inquiries(1, sg_ok,   10.0, inq, next_req, lin, next_lin);

        int emitted_c0 = 0, emitted_c1 = 0;
        for (const auto& q : inq) {
            if (q.status == cq::REQ_OPEN && q.chart_id == 0) emitted_c0++;
            if (q.status == cq::REQ_OPEN && q.chart_id == 1 && q.rival_peer == 3) emitted_c1++;
        }
        CHECK(emitted_c0 == 0 && emitted_c1 == 1 && next_req == 2,
              "H4_CommitReceipt_EmitsOnlyForCommittedRivals");
    }

    // H5: Refutation-before-answer retires host inquiry & rejects stale answer with zero side effects
    {
        std::vector<cq::InquiryRequest> inq(cq::MAX_INQ);
        std::vector<cq::EpistemicLineageEvent> lin;
        uint64_t next_req = 1, next_lin = 1;

        // Open a committed inquiry for (chart=1, peer=3)
        cq::ProposeStage sg_open{};
        sg_open.has_rashomon = 1; sg_open.rashomon_peer = 3; sg_open.committed_rival_slot = 0;
        cq::apply_commit_stage_to_inquiries(1, sg_open, 10.0, inq, next_req, lin, next_lin);
        uint64_t req_id = inq[0].req_id;

        // Device rivals initially active
        cq::RashomonRival dev_rivals[cq::MAX_RIVALS];
        dev_rivals[0].peer_chart = 3; dev_rivals[0].active = 1; dev_rivals[0].resolved = 0;

        int islot = -1, rslot = -1;
        bool live_before = cq::validate_live_inquiry_for_answer(req_id, 8, inq, dev_rivals, islot, rslot);

        // Now GPU internal refutation clears device rival and emits committed_retro_peer = 3
        dev_rivals[0].active = 0; dev_rivals[0].resolved = 1;
        cq::ProposeStage sg_ref{};
        sg_ref.committed_retro_peer = 3;
        sg_ref.retro_bridge_chart = 4;
        cq::apply_commit_stage_to_inquiries(1, sg_ref, 12.0, inq, next_req, lin, next_lin);

        bool retired_on_host = (inq[0].status == cq::REQ_RESOLVED_INTERNALLY);
        bool rej_after_retire = !cq::validate_live_inquiry_for_answer(req_id, 8, inq, dev_rivals, islot, rslot);

        // Even if host were somehow still REQ_OPEN, device rival being inactive MUST also fail closed!
        inq[0].status = cq::REQ_OPEN;
        bool rej_device_stale = !cq::validate_live_inquiry_for_answer(req_id, 8, inq, dev_rivals, islot, rslot);

        CHECK(live_before && retired_on_host && rej_after_retire && rej_device_stale,
              "H5_RefutationBeforeAnswer_RetiresHostAndRejectsStaleAnswer");
    }

    printf("=== Closeout Hardening Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
