// SynapticContinuum V4 — ContextBuilder implementation.

#include "context_builder.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cstring>

namespace v4 {

ContextBuilder::ContextBuilder(const ContextBuilderConfig& cfg) : cfg_(cfg) {}

float ContextBuilder::score_candidate(const float z_head[V4_DIM],
                                      const float z_prev[V4_DIM],
                                      bool has_prev,
                                      const CandidateWindow& cand) const {
    const float end_cos = v4_clamp(v4_vec_dot(z_head, cand.z_anchor, V4_DIM), -1.0f, 1.0f);
    if (cfg_.law == ContextLaw::C0_ENDPOINT) {
        return v4_clamp(0.5f * (end_cos + 1.0f), 0.0f, 1.0f);
    }

    // C1/C2: 0.4 endpoint + 0.4 mean aligned ordered cosine + 0.2 directional cosine
    float w_sum = 0.4f;
    float acc = 0.4f * v4_clamp(0.5f * (end_cos + 1.0f), 0.0f, 1.0f);

    if (has_prev && cand.has_prev) {
        const float prev_cos = v4_clamp(v4_vec_dot(z_prev, cand.z_prev, V4_DIM), -1.0f, 1.0f);
        const float aligned = 0.5f * (end_cos + prev_cos);
        acc += 0.4f * v4_clamp(0.5f * (aligned + 1.0f), 0.0f, 1.0f);
        w_sum += 0.4f;

        float d_head[V4_DIM], d_cand[V4_DIM];
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            d_head[i] = z_head[i] - z_prev[i];
            d_cand[i] = cand.z_anchor[i] - cand.z_prev[i];
        }
        float nh = v4_vec_norm(d_head, V4_DIM);
        float nc = v4_vec_norm(d_cand, V4_DIM);
        if (nh > V4_NORM_EPS && nc > V4_NORM_EPS) {
            float dir_cos = v4_clamp(v4_vec_dot(d_head, d_cand, V4_DIM) / (nh * nc), -1.0f, 1.0f);
            acc += 0.2f * v4_clamp(0.5f * (dir_cos + 1.0f), 0.0f, 1.0f);
            w_sum += 0.2f;
        }
    }

    float base = (w_sum > 0.0f) ? (acc / w_sum) : 0.0f;
    if (cand.route == DiscoveryRoute::A1_PRIMED) {
        base += cfg_.a1_score_boost * v4_clamp(cand.priming_val, 0.0f, 1.0f);
    } else if (cand.route == DiscoveryRoute::A3_BRIDGE) {
        base += cfg_.a3_score_boost;
    }
    return v4_clamp(base, 0.0f, 1.0f);
}

namespace {

bool same_cand_ref(const CandidateWindow& a, const CandidateWindow& b) {
    if (a.window_id.valid() && b.window_id.valid() && a.window_id == b.window_id) return true;
    if (a.anchor_act_id.valid() && b.anchor_act_id.valid() && a.anchor_act_id == b.anchor_act_id) return true;
    return false;
}

void fill_slot_ref(ContextSlotRef& dst, const CandidateWindow& c, float score) {
    dst.act_id = c.anchor_act_id;
    dst.window_id = c.window_id;
    dst.hint = c.anchor_hint;
    dst.rel_time_ms = static_cast<float>(c.rel_time_ms);
    dst.score = score;
    dst.priming_val = c.priming_val;
    dst.role = c.role;
    dst.discovery_route = c.route;
    dst.present = 1u;
    dst.time_known = c.time_known;
    dst.same_track = c.same_track;
    dst.track_known = c.track_known;
    dst.is_summary = c.is_summary;
    dst.member_role = c.member_role;
    dst.depicted_hint = c.depicted_hint;
    dst.evidence_flags = c.evidence_flags;
    dst.public_release_seq = c.public_release_seq;
}

}  // namespace

ContextBuildOutput ContextBuilder::build(const ContextBuildInput& in,
                                         const SlabStore* slab_store,
                                         const AssociationStore* assoc_store,
                                         const RendezvousIndex* rdv_index,
                                         const std::vector<CandidateWindow>* retained_lookup) const {
    ContextBuildOutput out;
    out.item = PreparedContextItem{};
    out.item.frontier = in.frontier;
    out.item.model_slot_idx = in.model_slot_idx;
    out.item.horizon_ms = in.horizon_ms;
    out.item.horizon_known = in.horizon_known;
    out.item.h_mask = in.h_mask;
    out.item.h_dim = in.h_dim;
    out.item.h_version = in.h_version;
    std::memcpy(out.item.h_vec, in.h_vec, sizeof(out.item.h_vec));

    out.watermarks.own_seq = in.head_release_seq;
    out.watermarks.mod_seq = in.mod_release_seq;
    out.watermarks.model_seq = in.model_release_seq;
    out.watermarks.h_seq = in.h_release_seq;

    if (in.has_prev) {
        out.item.has_recent_disp = 1u;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            out.item.recent_disp[d] = in.z_head[d] - in.z_prev[d];
        }
        out.item.recent_dt_ms = in.horizon_known ? in.horizon_ms : 10.0f;
    }

    // 1. Start merged pre-shortlist pool with caller-provided candidates.
    std::vector<CandidateWindow> merged;
    merged.reserve(in.pool.size() + cfg_.a1_merge_cap + cfg_.a3_merge_cap + 16u);
    for (const auto& c : in.pool) {
        bool dup = false;
        for (const auto& e : merged) {
            if (same_cand_ref(c, e)) { dup = true; break; }
        }
        if (!dup) merged.push_back(c);
    }

    // 2. Optional RendezvousIndex shortlist (derived reverse index; may be disabled/lagged).
    if (rdv_index && rdv_index->enabled()) {
        uint64_t idx_wm = 0;
        auto postings = rdv_index->query_shortlist(in.z_head, in.now_ms, cfg_.shortlist_cap, &idx_wm);
        if (idx_wm > out.watermarks.index_seq) out.watermarks.index_seq = idx_wm;
        for (const auto& p : postings) {
            CandidateWindow cw{};
            cw.window_id = p.window_id;
            cw.anchor_act_id = p.act_id;
            cw.anchor_hint = p.hint;
            cw.role = p.role;
            cw.route = DiscoveryRoute::ANN;
            cw.public_release_seq = p.public_release_seq;
            bool ok = false;
            if (slab_store) {
                ok = (slab_store->resolve_occurrence(p.act_id, p.hint, cw.z_anchor) == ResolveStatus::EXACT);
            }
            if (!ok) continue;
            bool dup = false;
            for (const auto& e : merged) {
                if (same_cand_ref(cw, e)) { dup = true; break; }
            }
            if (!dup) merged.push_back(cw);
        }
    }

    // 3. C1/C2 PRE-SHORTLIST DISCOVERY LANE: merge A1 active primed top-K BEFORE truncation!
    if (cfg_.law != ContextLaw::C0_ENDPOINT && assoc_store && assoc_store->config().enable_a1) {
        uint64_t a1_wm = 0;
        auto primed = assoc_store->publish_active_primed(in.now_ms, cfg_.a1_merge_cap, &a1_wm);
        if (a1_wm > out.watermarks.a1_seq) out.watermarks.a1_seq = a1_wm;
        for (const auto& pc : primed) {
            CandidateWindow cw{};
            cw.window_id = pc.key.window_id;
            cw.anchor_act_id = pc.anchor_act_id;
            cw.anchor_hint = pc.hint;
            cw.role = pc.key.role;
            cw.route = DiscoveryRoute::A1_PRIMED;
            cw.priming_val = pc.priming_val;
            cw.public_release_seq = pc.max_public_release_seq;

            bool resolved = false;
            if (retained_lookup) {
                for (const auto& r : *retained_lookup) {
                    if ((r.window_id.valid() && r.window_id == pc.key.window_id) ||
                        (r.anchor_act_id.valid() && r.anchor_act_id == pc.anchor_act_id)) {
                        cw = r;
                        cw.route = DiscoveryRoute::A1_PRIMED;
                        cw.priming_val = pc.priming_val;
                        resolved = true;
                        break;
                    }
                }
            }
            if (!resolved && slab_store && pc.anchor_act_id.valid()) {
                resolved = (slab_store->resolve_occurrence(pc.anchor_act_id, pc.hint, cw.z_anchor) == ResolveStatus::EXACT);
            }
            if (!resolved) continue;

            // Deduplicate by exact ref while preserving A1_PRIMED discovery route & priming_val.
            bool found = false;
            for (auto& e : merged) {
                if (same_cand_ref(cw, e)) {
                    e.priming_val = std::max(e.priming_val, pc.priming_val);
                    e.route = DiscoveryRoute::A1_PRIMED;
                    found = true;
                    break;
                }
            }
            if (!found) {
                merged.push_back(cw);
                out.a1_merged_count += 1u;
            }
        }
    }

    // 4. Optional A3 durable bridge lane (merged pre-shortlist).
    if (cfg_.law == ContextLaw::C2_DIVERSE && assoc_store && assoc_store->config().enable_a3 &&
        in.a3_src_key_hash != 0ULL) {
        auto brs = assoc_store->query_bridges(in.a3_src_key_hash, in.now_ms, cfg_.a3_merge_cap);
        for (const auto& br : brs) {
            CandidateWindow cw{};
            cw.window_id = br.dst_window_id;
            cw.anchor_act_id = br.dst_act_id;
            cw.anchor_hint = br.dst_hint;
            cw.role = br.origin_role;
            cw.route = DiscoveryRoute::A3_BRIDGE;
            cw.priming_val = br.strength;
            bool resolved = false;
            if (retained_lookup) {
                for (const auto& r : *retained_lookup) {
                    if ((r.window_id.valid() && r.window_id == br.dst_window_id) ||
                        (r.anchor_act_id.valid() && r.anchor_act_id == br.dst_act_id)) {
                        cw = r;
                        cw.route = DiscoveryRoute::A3_BRIDGE;
                        cw.priming_val = br.strength;
                        resolved = true;
                        break;
                    }
                }
            }
            if (!resolved && slab_store && br.dst_act_id.valid()) {
                resolved = (slab_store->resolve_occurrence(br.dst_act_id, br.dst_hint, cw.z_anchor) == ResolveStatus::EXACT);
            }
            if (!resolved) continue;
            bool dup = false;
            for (const auto& e : merged) {
                if (same_cand_ref(cw, e)) { dup = true; break; }
            }
            if (!dup) {
                merged.push_back(cw);
                out.a3_merged_count += 1u;
            }
        }
    }

    out.pre_shortlist_count = static_cast<uint32_t>(merged.size());

    // 5. Score & rank merged pool.
    struct Scored {
        size_t idx;
        float  score;
    };
    std::vector<Scored> ranked;
    ranked.reserve(merged.size());
    for (size_t i = 0; i < merged.size(); ++i) {
        ranked.push_back(Scored{i, score_candidate(in.z_head, in.z_prev, in.has_prev != 0, merged[i])});
    }
    std::sort(ranked.begin(), ranked.end(), [](const Scored& a, const Scored& b) {
        return a.score > b.score;
    });

    // Truncate to shortlist cap while preserving eligible A1_PRIMED / A3_BRIDGE candidates
    // discovered pre-shortlist so distant active primed windows aren't wiped out by endpoint top-K.
    if (ranked.size() > cfg_.shortlist_cap) {
        std::vector<Scored> kept;
        kept.reserve(cfg_.shortlist_cap);
        // Reserve top active A1_PRIMED and A3_BRIDGE candidates first (bounded by shortlist_cap/4)
        const size_t lane_cap = std::max<size_t>(2u, cfg_.shortlist_cap / 4u);
        size_t reserved_n = 0;
        for (const auto& sc : ranked) {
            const auto rt = merged[sc.idx].route;
            if ((rt == DiscoveryRoute::A1_PRIMED || rt == DiscoveryRoute::A3_BRIDGE) &&
                reserved_n < lane_cap) {
                kept.push_back(sc);
                ++reserved_n;
            }
        }
        for (const auto& sc : ranked) {
            if (kept.size() >= cfg_.shortlist_cap) break;
            const auto rt = merged[sc.idx].route;
            if (rt == DiscoveryRoute::A1_PRIMED || rt == DiscoveryRoute::A3_BRIDGE) {
                bool already = false;
                for (const auto& k : kept) {
                    if (k.idx == sc.idx) { already = true; break; }
                }
                if (already) continue;
            }
            kept.push_back(sc);
        }
        ranked = std::move(kept);
    }

    // 6. Populate up to 12 ordered F1 slots + up to 4 P1 candidates.
    std::vector<uint8_t> used(ranked.size(), 0u);
    auto place_slot = [&](uint32_t slot_idx, size_t rpos) {
        const CandidateWindow& c = merged[ranked[rpos].idx];
        fill_slot_ref(out.item.slots[slot_idx], c, ranked[rpos].score);
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
        if (c.route == DiscoveryRoute::A1_PRIMED) out.a1_in_final_slots = true;
        if (c.route == DiscoveryRoute::A3_BRIDGE) out.a3_in_final_slots = true;
        used[rpos] = 1u;
    };

    uint32_t own_pos = 0, older_pos = 4, other_pos = 6, group_pos = 8;
    for (size_t r = 0; r < ranked.size(); ++r) {
        const CandidateWindow& c = merged[ranked[r].idx];
        if (c.route == DiscoveryRoute::OWN && own_pos < 4u) {
            place_slot(own_pos++, r);
        } else if ((c.route == DiscoveryRoute::OLDER_ANCHOR || c.is_rare_or_contradict) &&
                   cfg_.law == ContextLaw::C2_DIVERSE && older_pos < 6u) {
            place_slot(older_pos++, r);
        } else if (c.route == DiscoveryRoute::GROUP && group_pos < 12u) {
            place_slot(group_pos++, r);
        } else if ((c.route == DiscoveryRoute::A1_PRIMED || c.route == DiscoveryRoute::A3_BRIDGE ||
                    c.route == DiscoveryRoute::ANN || c.route == DiscoveryRoute::CO_CONTEXT) &&
                   other_pos < 8u) {
            place_slot(other_pos++, r);
        }
    }
    // Fill remaining open slots in ranked order.
    for (size_t r = 0; r < ranked.size(); ++r) {
        if (used[r]) continue;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (!out.item.slots[s].present) {
                place_slot(s, r);
                break;
            }
        }
    }

    // Populate P1 candidates (up to 4) + A1 priming offsets.
    uint32_t p1_n = 0;
    for (size_t r = 0; r < ranked.size() && p1_n < V4_P1_MAX_CANDS; ++r) {
        const CandidateWindow& c = merged[ranked[r].idx];
        if (!c.has_next) continue;
        P1CandidateItem& pc = out.item.p1_candidates[p1_n];
        pc.valid = 1u;
        pc.is_summary = c.is_summary;
        pc.z_hint = c.anchor_hint;
        pc.z_act_id = c.anchor_act_id;
        pc.y_hint = c.next_hint;
        pc.y_act_id = c.next_act_id;
        pc.dt_ms = c.dt_ms;
        pc.score = ranked[r].score;
        std::memcpy(pc.z_inline, c.z_anchor, sizeof(pc.z_inline));
        std::memcpy(pc.y_inline, c.z_next, sizeof(pc.y_inline));
        out.item.p1_dt_ms[p1_n] = c.dt_ms;
        out.item.a1_priming[p1_n] = c.priming_val;
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
        ++p1_n;
    }

    // 7. A2 approximate-context habituation + D1 disposition offset.
    if (assoc_store) {
        uint64_t a2_wm = 0;
        out.item.a2_rep_hab = assoc_store->query_a2(in.a2_key, in.z_head, in.now_ms, &a2_wm);
        if (a2_wm > out.watermarks.a2_seq) out.watermarks.a2_seq = a2_wm;
        if (assoc_store->config().enable_d1 && in.d1_key_hash != 0ULL) {
            out.item.d1_disp_offset = assoc_store->query_disposition_offset(in.d1_key_hash, in.d1_action_code);
            if (assoc_store->max_watermark_d1() > out.watermarks.d1_seq) {
                out.watermarks.d1_seq = assoc_store->max_watermark_d1();
            }
        }
    }

    return out;
}

ContextBuildOutput ContextBuilder::build_multi_route(const MultiRouteInput& in,
                                                     const TrajectoryHistoryTable& traj_hist,
                                                     const GroupHistoryIndex& grp_hist,
                                                     const SlabStore& slab_store,
                                                     const AssociationStore& assoc_store,
                                                     const A3BridgeStore& a3_store,
                                                     const DispositionStore& disp_store) const {
    ContextBuildOutput out;
    out.item = PreparedContextItem{};
    out.item.frontier = in.frontier;
    out.item.horizon_ms = in.horizon_ms;
    out.item.horizon_known = in.horizon_known;
    out.item.model_slot_idx = in.model_pkg ? in.model_pkg->device_slot : V4_NO_MODEL_SLOT;

    out.watermarks.own_seq = in.head_release_seq;
    out.watermarks.mod_seq = in.mod.max_public_release_seq;
    out.watermarks.organ_seq = in.organ_wm;
    if (in.model_pkg) {
        out.watermarks.model_seq = in.model_pkg->max_public_release_seq;
        out.watermarks.h_seq = in.model_pkg->h_basis.max_public_release_seq();
    }

    float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
    auto set_slot = [&](uint32_t idx, const CandidateWindow& c, float score) {
        if (idx >= V4_F1_SLOTS) return;
        fill_slot_ref(out.item.slots[idx], c, score);
        std::memcpy(slot_vecs[idx], c.z_anchor, sizeof(slot_vecs[idx]));
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
    };

    // 1. Slots 0..3 (OWN): ordered steps from TrajectoryHistoryTable::walk_own
    auto own_steps = traj_hist.walk_own(in.frontier.traj_id, 4u);
    for (size_t i = 0; i < own_steps.size() && i < 4u; ++i) {
        const auto& st = own_steps[i];
        CandidateWindow cw{};
        cw.anchor_act_id = st.act_id;
        cw.anchor_hint = st.hint;
        cw.role = st.role;
        cw.member_role = static_cast<uint8_t>(st.member_role);
        cw.depicted_hint = st.depicted_hint;
        cw.route = DiscoveryRoute::OWN;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(st.source_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.same_track = (in.frontier.track_hint != 0 && st.track_hint == in.frontier.track_hint) ? 1u : 0u;
        cw.track_known = (st.track_hint != 0) ? 1u : 0u;
        cw.public_release_seq = st.public_release_seq;
        std::memcpy(cw.z_anchor, st.z_256, sizeof(cw.z_anchor));
        set_slot(static_cast<uint32_t>(i), cw, 1.0f - 0.05f * static_cast<float>(i));
    }
    if (own_steps.size() >= 2u) {
        out.item.has_recent_disp = 1u;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            out.item.recent_disp[d] = own_steps[0].z_256[d] - own_steps[1].z_256[d];
        }
        int64_t dt = static_cast<int64_t>(own_steps[0].source_time_ms) - static_cast<int64_t>(own_steps[1].source_time_ms);
        out.item.recent_dt_ms = (dt > 0) ? static_cast<float>(dt) : in.horizon_ms;
    }

    // 2. Slot 4 (OLDER_ANCHOR): older own step or fork parent ancestor
    TrajStep anc;
    if (traj_hist.walk_ancestor(in.frontier.traj_id, anc, 4u)) {
        CandidateWindow cw{};
        cw.anchor_act_id = anc.act_id;
        cw.anchor_hint = anc.hint;
        cw.role = anc.role;
        cw.member_role = static_cast<uint8_t>(anc.member_role);
        cw.route = DiscoveryRoute::OLDER_ANCHOR;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(anc.source_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.public_release_seq = anc.public_release_seq;
        std::memcpy(cw.z_anchor, anc.z_256, sizeof(cw.z_anchor));
        set_slot(4u, cw, 0.7f);
    }

    // 3. Slots 5..6 (A1_PRIMED / A3_BRIDGE): discovered pre-shortlist!
    uint32_t p1_n = 0;
    auto push_p1 = [&](const CandidateWindow& c, float score) {
        if (p1_n >= V4_P1_MAX_CANDS || !c.has_next) return;
        P1CandidateItem& pc = out.item.p1_candidates[p1_n];
        pc.valid = 1u;
        pc.is_summary = c.is_summary;
        pc.z_hint = c.anchor_hint;
        pc.z_act_id = c.anchor_act_id;
        pc.y_hint = c.next_hint;
        pc.y_act_id = c.next_act_id;
        pc.dt_ms = c.dt_ms > 0.0f ? c.dt_ms : in.horizon_ms;
        pc.score = score;
        std::memcpy(pc.z_inline, c.z_anchor, sizeof(pc.z_inline));
        std::memcpy(pc.y_inline, c.z_next, sizeof(pc.y_inline));
        out.item.p1_dt_ms[p1_n] = pc.dt_ms;
        out.item.a1_priming[p1_n] = c.priming_val;
        if (c.public_release_seq > out.watermarks.retained_seq) {
            out.watermarks.retained_seq = c.public_release_seq;
        }
        ++p1_n;
    };

    std::vector<AssociativeBridge> brs;
    if (in.ctx_sig_hash != 0ULL) {
        uint64_t a3_wm = 0;
        brs = a3_store.query(in.ctx_sig_hash, in.now_ms, 2u, &a3_wm);
        if (a3_wm > out.watermarks.a3_seq) out.watermarks.a3_seq = a3_wm;
    }

    // AUD-V4-025R: Multi-pathway A1 relevance (A3 bridge, group/track/ancestry, geom cosine)
    if (assoc_store.config().enable_a1) {
        uint64_t a1_wm = 0;
        auto primed = assoc_store.publish_active_primed(in.now_ms, 8u, &a1_wm);
        if (a1_wm > out.watermarks.a1_seq) out.watermarks.a1_seq = a1_wm;
        float best_eff = -1.0f;
        CandidateWindow best_cw{};
        bool have_best = false;
        for (const auto& pc : primed) {
            if (!pc.anchor_act_id.valid() || pc.anchor_act_id == in.frontier.head_act_id) continue;
            bool dup = false;
            for (uint32_t s = 0; s < 5u; ++s) {
                if (out.item.slots[s].present && out.item.slots[s].act_id == pc.anchor_act_id) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            CandidateWindow cw{};
            OccurrenceMeta ameta{};
            if (slab_store.resolve_occurrence(pc.anchor_act_id, pc.hint, cw.z_anchor, &ameta) != ResolveStatus::EXACT) {
                continue;
            }
            float rel_a3 = 0.0f;
            for (const auto& br : brs) {
                if (br.dst_act_id == pc.anchor_act_id ||
                    (pc.key.window_id.valid() && br.dst_window_id == pc.key.window_id)) {
                    rel_a3 = 1.0f;
                    break;
                }
            }
            float rel_grp = 0.0f;
            if ((in.frontier.group_id.valid() && ameta.group_id == in.frontier.group_id) ||
                (in.frontier.track_hint != 0ULL && ameta.track_hint == in.frontier.track_hint) ||
                (in.frontier.traj_id.valid() && ameta.traj_id == in.frontier.traj_id)) {
                rel_grp = 0.85f;
            }
            const float rel_geom = 0.5f * (v4_vec_dot(in.z_head, cw.z_anchor, V4_DIM) + 1.0f);
            const float rel = std::max(rel_a3, std::max(rel_grp, rel_geom));
            const float eff = pc.priming_val * rel;
            if (eff >= cfg_.a1_admit_threshold && eff > best_eff) {
                best_eff = eff;
                cw.window_id = pc.key.window_id;
                cw.anchor_act_id = pc.anchor_act_id;
                cw.anchor_hint = pc.hint;
                cw.role = pc.key.role;
                cw.route = DiscoveryRoute::A1_PRIMED;
                cw.priming_val = pc.priming_val;
                cw.public_release_seq = pc.max_public_release_seq;
                best_cw = cw;
                have_best = true;
            }
        }
        if (have_best) {
            set_slot(5u, best_cw, v4_clamp(0.45f + 0.45f * best_eff, 0.0f, 1.0f));
            out.a1_merged_count += 1u;
            out.a1_in_final_slots = true;
        }
    }
    if (!brs.empty()) {
        const auto& br = brs[0];
        CandidateWindow cw{};
        if (slab_store.resolve_occurrence(br.dst_act_id, br.dst_hint, cw.z_anchor) == ResolveStatus::EXACT) {
            cw.window_id = br.dst_window_id;
            cw.anchor_act_id = br.dst_act_id;
            cw.anchor_hint = br.dst_hint;
            cw.role = br.origin_role;
            cw.route = DiscoveryRoute::A3_BRIDGE;
            cw.priming_val = br.strength;
            set_slot(6u, cw, v4_clamp(0.45f + 0.35f * br.strength, 0.0f, 1.0f));
            out.a3_merged_count += 1u;
            out.a3_in_final_slots = true;
        }
    }

    // 4. Slots 7..8 (ANN / CO_CONTEXT): RendezvousSnapshot postings + EvidenceView weighting
    if (in.rdv_snap && in.rdv_snap->enabled) {
        uint64_t idx_wm = 0;
        auto postings = in.rdv_snap->query_shortlist(in.z_head, in.now_ms, 12u, &idx_wm);
        if (idx_wm > out.watermarks.index_seq) out.watermarks.index_seq = idx_wm;
        uint32_t ann_slot = 7u;
        for (const auto& p : postings) {
            if (p.act_id == in.frontier.head_act_id) continue;
            CandidateWindow cw{};
            if (slab_store.resolve_occurrence(p.act_id, p.hint, cw.z_anchor) != ResolveStatus::EXACT) continue;
            cw.window_id = p.window_id;
            cw.anchor_act_id = p.act_id;
            cw.anchor_hint = p.hint;
            cw.role = p.role;
            cw.route = DiscoveryRoute::ANN;
            cw.public_release_seq = p.public_release_seq;
            float sc = v4_clamp(0.5f * (v4_vec_dot(in.z_head, cw.z_anchor, V4_DIM) + 1.0f), 0.0f, 1.0f);
            if (in.evid_view) {
                EvidenceSummaryStats es;
                if (in.evid_view->lookup_act(p.act_id, es)) {
                    if (es.contradiction_count > 0) cw.evidence_flags |= 1u;
                    sc = v4_clamp(sc + 0.05f * std::min<uint32_t>(es.support_count, 4u)
                                     - 0.08f * std::min<uint32_t>(es.contradiction_count, 4u), 0.0f, 1.0f);
                }
            }
            // Pull valid successor from trajectory history for real P1 candidate (z_i -> y_i)!
            if (p.traj_id.valid()) {
                auto psteps = traj_hist.walk_own(p.traj_id, 4u);
                for (size_t k = 1; k < psteps.size(); ++k) {
                    if (psteps[k].act_id == p.act_id &&
                        psteps[k - 1].public_release_seq > psteps[k].public_release_seq) {
                        cw.has_next = 1u;
                        cw.next_act_id = psteps[k - 1].act_id;
                        cw.next_hint = psteps[k - 1].hint;
                        std::memcpy(cw.z_next, psteps[k - 1].z_256, sizeof(cw.z_next));
                        int64_t dt = static_cast<int64_t>(psteps[k - 1].source_time_ms) - static_cast<int64_t>(psteps[k].source_time_ms);
                        cw.dt_ms = dt > 0 ? static_cast<float>(dt) : in.horizon_ms;
                        if (psteps[k - 1].public_release_seq > out.watermarks.retained_seq) {
                            out.watermarks.retained_seq = psteps[k - 1].public_release_seq;
                        }
                        break;
                    }
                }
            }
            if (ann_slot < 9u) {
                set_slot(ann_slot++, cw, sc);
            }
            if (cw.has_next && p1_n < V4_P1_MAX_CANDS) {
                push_p1(cw, sc);
            }
            if (ann_slot >= 9u && p1_n >= V4_P1_MAX_CANDS) break;
        }
    }

    // 5. Slots 9..10 (GROUP): simultaneous co-members from GroupHistoryIndex
    auto grp_members = grp_hist.get_members(in.frontier.group_id, 3u);
    uint32_t gslot = 9u;
    for (const auto& gm : grp_members) {
        if (gslot >= 11u) break;
        if (gm.act_id == in.frontier.head_act_id) continue;
        CandidateWindow cw{};
        cw.anchor_act_id = gm.act_id;
        cw.anchor_hint = gm.hint;
        cw.role = OccRole::OBSERVED_REPORT;
        cw.member_role = static_cast<uint8_t>(gm.member_role);
        cw.depicted_hint = gm.depicted_hint;
        cw.route = DiscoveryRoute::GROUP;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(gm.source_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.public_release_seq = gm.public_release_seq;
        std::memcpy(cw.z_anchor, gm.z_256, sizeof(cw.z_anchor));
        if (gslot < 11u) {
            set_slot(gslot++, cw, 0.65f);
        }
    }
    // AUD-V4-017: Pull real P1 transition pairs ONLY from temporal consecutive own steps
    // (source_time_ms strictly increasing) — never simultaneous ENTITY->SUPPORT members!
    if (own_steps.size() >= 2u && p1_n < V4_P1_MAX_CANDS &&
        own_steps[0].source_time_ms > own_steps[1].source_time_ms) {
        CandidateWindow pcw{};
        pcw.anchor_act_id = own_steps[1].act_id;
        pcw.anchor_hint = own_steps[1].hint;
        pcw.next_act_id = own_steps[0].act_id;
        pcw.next_hint = own_steps[0].hint;
        pcw.has_next = 1u;
        std::memcpy(pcw.z_anchor, own_steps[1].z_256, sizeof(pcw.z_anchor));
        std::memcpy(pcw.z_next, own_steps[0].z_256, sizeof(pcw.z_next));
        int64_t dt = static_cast<int64_t>(own_steps[0].source_time_ms) - static_cast<int64_t>(own_steps[1].source_time_ms);
        pcw.dt_ms = (dt > 0) ? static_cast<float>(dt) : in.horizon_ms;
        pcw.public_release_seq = std::max(own_steps[0].public_release_seq, own_steps[1].public_release_seq);
        push_p1(pcw, 0.55f);
    }

    // 6. Slot 11 (COLD_SUMMARY): actual cold memory with exact 256D endpoints
    std::vector<ColdWindowSummary> cold_hits;
    slab_store.query_cold_catalog(in.z_head, in.now_ms, 1u, cold_hits);
    if (!cold_hits.empty()) {
        const auto& cs = cold_hits[0];
        CandidateWindow cw{};
        cw.window_id = cs.window_id;
        cw.anchor_act_id = cs.end_act_id;
        cw.role = cs.role;
        cw.route = DiscoveryRoute::COLD_SUMMARY;
        cw.is_summary = 1u;
        cw.time_known = 1u;
        cw.rel_time_ms = static_cast<int64_t>(cs.end_time_ms) - static_cast<int64_t>(in.head_time_ms);
        cw.public_release_seq = cs.max_public_release_seq;
        for (uint32_t d = 0; d < V4_DIM; ++d) cw.z_anchor[d] = v4_f16_to_f32(cs.z_end_fp16[d]);
        set_slot(11u, cw, v4_clamp(0.45f + 0.15f * in.mod.m[5], 0.0f, 1.0f));
        out.cold_recalls += 1u;
    }

    // 7. A2 habituation + D1 disposition offset (smooth context_sig_hash!)
    uint64_t a2_wm = 0;
    const float raw_a2 = assoc_store.query_a2(in.a2_key, in.z_head, in.now_ms, &a2_wm);
    out.item.a2_rep_hab = raw_a2 * (1.0f + cfg_.t1_hab_boost * raw_a2);
    if (a2_wm > out.watermarks.a2_seq) out.watermarks.a2_seq = a2_wm;
    if (disp_store.enabled() && in.ctx_sig_hash != 0ULL) {
        out.item.d1_disp_offset = disp_store.query_offset(in.ctx_sig_hash, in.d1_action_code);
        if (disp_store.max_public_release_seq() > out.watermarks.d1_seq) {
            out.watermarks.d1_seq = disp_store.max_public_release_seq();
        }
    }

    // 8. Project base F1=512 through active ModelPackage::h_basis -> item.h_vec
    if (in.model_pkg && in.model_pkg->h_basis.h_dim() > 0) {
        float f1[V4_F1_BASE_DIM]{};
        v4_compute_f1_base(slot_vecs, out.item.slots, in.geom.proj32_mat,
                           in.geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                           in.mod, in.horizon_ms, in.horizon_known != 0, f1);
        uint64_t hmask = 0;
        if (in.model_pkg->h_basis.project(f1, out.item.h_vec, hmask)) {
            out.item.h_mask = hmask;
            out.item.h_dim = in.model_pkg->h_basis.h_dim();
            out.item.h_version = in.model_pkg->h_basis.version();
        }
    }

    // 9. Populate immutable ContextRecipe for training / prospective commitments
    out.recipe.anchor_act_id = in.frontier.head_act_id;
    out.recipe.profile_id = in.frontier.active_profile_id;
    out.recipe.geom_key = in.geom.key;
    out.recipe.group_id = in.frontier.group_id;
    out.recipe.lifetime_ms = in.now_ms;
    out.recipe.max_public_release_seq = out.watermarks.max_all();
    out.recipe.mod_rev = in.mod.rev;
    out.recipe.h_version = out.item.h_version;
    out.recipe.model_version = in.model_pkg ? in.model_pkg->model_version : 0u;
    out.recipe.index_wm = out.watermarks.index_seq;
    out.recipe.assoc_wm = std::max(out.watermarks.a1_seq, std::max(out.watermarks.a2_seq, out.watermarks.a3_seq));
    out.recipe.organ_wm = out.watermarks.organ_seq;
    out.recipe.regime_key = in.regime_key;
    out.recipe.horizon_ms = in.horizon_ms;
    out.recipe.horizon_known = in.horizon_known;
    uint8_t sc = 0;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        out.recipe.slots[s] = out.item.slots[s];
        if (out.item.slots[s].present) ++sc;
    }
    out.recipe.slot_count = sc;
    return out;
}

}  // namespace v4
