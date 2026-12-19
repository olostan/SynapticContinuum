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

}  // namespace v4
