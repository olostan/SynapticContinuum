#pragma once
// Campaign 17 — Continuum-Q (Post-Review Hardening)
// Shared host-side inquiry transaction helpers used identically by CQRuntime AND CPU closeout tests:
//   1. Emits host InquiryRequest ONLY when GPU commit receipt (committed_rival_slot >= 0) is set.
//   2. Retires matching live host InquiryRequest on internal retrospective refutation (committed_retro_peer >= 0).
//   3. Validates live device rival state BEFORE accepting an external answer (rejects stale/refuted answers with zero side effects).

#include "cq_types.hpp"
#include <cstring>
#include <vector>

namespace cq {

inline void apply_commit_stage_to_inquiries(
    int k, const ProposeStage& sg, double phys_time_s,
    std::vector<InquiryRequest>& inq, uint64_t& next_req_id,
    std::vector<EpistemicLineageEvent>& lineage, uint64_t& next_lineage_seq)
{
    const double now_ms = phys_time_s * 1000.0;

    // 1. Retire matching live host inquiry when GPU commit internally refuted a rival
    if (sg.committed_retro_peer >= 0) {
        for (auto& q : inq) {
            if ((q.status == REQ_OPEN || q.status == REQ_WAITING) &&
                q.chart_id == k && q.rival_peer == sg.committed_retro_peer) {
                q.status = REQ_RESOLVED_INTERNALLY;
                q.resolved_ms = now_ms;
                lineage.push_back({next_lineage_seq++, now_ms, k, sg.committed_retro_peer, sg.retro_bridge_chart, 2, 0.0f, 0.0f});
            }
        }
    }

    // 2. Emit host inquiry ONLY when GPU commit actually admitted the rival (commit receipt >= 0!)
    if (sg.committed_rival_slot >= 0 && sg.has_rashomon && sg.rashomon_peer >= 0) {
        bool exists = false;
        int free_slot = -1;
        for (int i = 0; i < (int)inq.size(); ++i) {
            if (inq[i].status == REQ_EMPTY && free_slot < 0) free_slot = i;
            if ((inq[i].status == REQ_OPEN || inq[i].status == REQ_WAITING) &&
                inq[i].chart_id == k && inq[i].rival_peer == sg.rashomon_peer) {
                exists = true;
            }
        }
        if (!exists && free_slot >= 0) {
            auto& q = inq[free_slot];
            q = InquiryRequest{};
            q.req_id = next_req_id++;
            q.chart_id = k;
            q.rival_peer = sg.rashomon_peer;
            q.origin = INQ_RASHOMON_CF;
            q.status = REQ_OPEN;
            q.urgency = sg.rashomon_dvoi;
            q.doubt = sg.rashomon_dis;
            q.created_ms = now_ms;
            std::memcpy(q.query_x, sg.rashomon_q, D * sizeof(float));
            lineage.push_back({next_lineage_seq++, now_ms, k, sg.rashomon_peer, -1, 1, sg.rashomon_fit, sg.rashomon_dis});
        }
    }
}

// Fail-closed pre-check before mutating any state on an external answer:
// Requires BOTH a live host inquiry AND a matching active, unresolved rival on device!
inline bool validate_live_inquiry_for_answer(
    uint64_t req_id, int K, const std::vector<InquiryRequest>& inq,
    const RashomonRival* chart_rivals_for_k, int& out_inq_slot, int& out_rival_slot)
{
    out_inq_slot = -1;
    out_rival_slot = -1;
    for (int i = 0; i < (int)inq.size(); ++i) {
        if (inq[i].req_id == req_id && (inq[i].status == REQ_OPEN || inq[i].status == REQ_WAITING)) {
            out_inq_slot = i;
            break;
        }
    }
    if (out_inq_slot < 0) return false;
    const auto& q = inq[out_inq_slot];
    if (q.chart_id < 0 || q.chart_id >= K || q.rival_peer < 0 || q.rival_peer >= K) return false;
    if (!chart_rivals_for_k) return false;
    for (int r = 0; r < MAX_RIVALS; ++r) {
        if (chart_rivals_for_k[r].active && !chart_rivals_for_k[r].resolved &&
            chart_rivals_for_k[r].peer_chart == q.rival_peer) {
            out_rival_slot = r;
            return true;
        }
    }
    return false;
}

} // namespace cq
