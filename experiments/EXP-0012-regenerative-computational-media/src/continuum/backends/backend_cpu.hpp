#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: Canonical CPU Reference Backend
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Implements CpuContinuumBackend : public IContinuumBackend consuming the
// EXACT same WorkBatchHeader / WorkItem / SoA page layout as CUDA and Metal
// (including batch_size == 1).
//
// Invariants enforced:
//   - Segment-local + O(1) IdMapTable access (ZERO global scans on hot paths)
//   - All 8 OpTypeV2 operators implemented cleanly
//   - Canonical (node_logical_id, act_logical_id) delta commit ordering when
//     deterministic_reduction == 1
//   - Immutable OBSERVED y_outcome during OP_RETRO_CAUSAL_TRAVERSE
//   - Evidence-bound error computation via PendingPrediction matching
//   - Directed EdgePages (A->B strictly distinct from B->A)
//   - Reversible dormancy with incremented generation
//   - Stratified quiet consolidation & ColdSummaryPage archival (exempting
//     HFLAG_PINNED_EXCEPTION)
// ============================================================================

#include "backend_interface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace so19::continuum::v2 {

// Canonical WorkItem::flags alias for message index (WFLAG_RESOLVE_HEAD is in continuum_canonical_ops.hpp)
static constexpr uint16_t WFLAG_EXACT_MSG    = WFLAG_EXACT_MSG_IDX;

namespace detail {

template <uint32_t N>
inline float dot_arr(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < N; ++i) s += a[i] * b[i];
    return s;
}

template <uint32_t N>
inline float norm2_arr(const float* a) {
    return dot_arr<N>(a, a);
}

template <uint32_t N>
inline void normalize_arr(float* a) {
    const float n2 = norm2_arr<N>(a);
    if (n2 > 1e-10f) {
        const float inv = 1.0f / std::sqrt(n2);
        for (uint32_t i = 0; i < N; ++i) a[i] *= inv;
    }
}

template <uint32_t N>
inline float cosine_arr(const float* a, const float* b) {
    const float na = norm2_arr<N>(a);
    const float nb = norm2_arr<N>(b);
    if (na <= 1e-10f || nb <= 1e-10f) return 0.0f;
    return sc_clampf(dot_arr<N>(a, b) / std::sqrt(na * nb), -1.0f, 1.0f);
}

template <uint32_t N>
inline float l1_dist_arr(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < N; ++i) s += std::fabs(a[i] - b[i]);
    return s;
}

inline uint64_t mix64(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t x = a ^ (b * 0x9e3779b97f4a7c15ULL) ^ (c * 0xbf58476d1ce4e5b9ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline const DimGroupPage* find_dim_group_const(
    const ContinuumV2State& st, uint32_t node_page_idx, uint32_t group_id)
{
    for (const auto& dg : st.dim_group_pages) {
        if (dg.node_page_idx == node_page_idx && dg.group_id == group_id) {
            return &dg;
        }
    }
    return nullptr;
}

inline DimGroupPage* find_dim_group_mut(
    ContinuumV2State& st, uint32_t node_page_idx, uint32_t group_id)
{
    for (auto& dg : st.dim_group_pages) {
        if (dg.node_page_idx == node_page_idx && dg.group_id == group_id) {
            return &dg;
        }
    }
    return nullptr;
}

inline void gather_local_and_neighbor_segs(
    const ContinuumV2State& st,
    uint32_t center_seg,
    uint32_t* out_segs,
    uint32_t& out_count)
{
    out_count = 0;
    const uint32_t max_seg = std::min<uint32_t>(st.active_segment_count, MAX_SEGMENTS_V2);
    if (center_seg >= max_seg) return;

    auto push_unique = [&](uint32_t s) {
        if (s >= max_seg) return;
        for (uint32_t i = 0; i < out_count; ++i) {
            if (out_segs[i] == s) return;
        }
        if (out_count < MAX_SEGMENTS_V2) {
            out_segs[out_count++] = s;
        }
    };

    push_unique(center_seg);
    const PhysicalSegmentV2& seg = st.segments[center_seg];
    const uint32_t ncnt = std::min<uint32_t>(seg.neighbor_seg_count, 8u);
    for (uint32_t i = 0; i < ncnt; ++i) {
        push_unique(seg.neighbor_segs[i]);
    }
}

template <typename Fn>
inline void for_each_segment_node_page(const ContinuumV2State& st, uint32_t seg_id, Fn&& fn) {
    if (seg_id >= MAX_SEGMENTS_V2) return;
    const PhysicalSegmentV2& seg = st.segments[seg_id];
    const uint32_t lcnt = std::min<uint32_t>(seg.local_page_count, 8u);
    for (uint32_t i = 0; i < lcnt; ++i) {
        const uint32_t pidx = seg.local_node_pages[i];
        if (pidx < st.node_pages.size()) fn(pidx);
    }
    for (uint32_t pidx : st.seg_extra_node_pages[seg_id]) {
        if (pidx < st.node_pages.size()) fn(pidx);
    }
}

inline bool enqueue_work_item(ContinuumV2State& st, const WorkItem& item) {
    if (st.frontier.size() < st.budget.max_frontier_items) {
        st.frontier.push_back(item);
        st.stats.frontier_enqueued++;
        return true;
    }
    // Anti-starvation: rare-protected items may evict the lowest-priority non-rare item
    if (item.is_rare_protected) {
        size_t victim = st.frontier.size();
        float worst_prio = 1e9f;
        for (size_t i = 0; i < st.frontier.size(); ++i) {
            if (st.frontier[i].is_rare_protected == 0 && st.frontier[i].priority < worst_prio) {
                worst_prio = st.frontier[i].priority;
                victim = i;
            }
        }
        if (victim < st.frontier.size()) {
            st.frontier[victim] = item;
            st.stats.frontier_overflow_dropped++;
            st.stats.frontier_enqueued++;
            return true;
        }
    }
    st.stats.frontier_overflow_dropped++;
    return false;
}

inline bool push_morpho_proposal(ContinuumV2State& st, const MorphoProposal& prop) {
    if (st.morpho_proposals.size() >= st.budget.max_morpho_proposals) {
        st.stats.morpho_proposals_dropped++;
        return false;
    }
    st.morpho_proposals.push_back(prop);
    st.stats.morpho_proposals_emitted++;
    return true;
}

inline bool register_node_page_in_segment(ContinuumV2State& st, uint32_t seg_id, uint32_t page_idx) {
    if (seg_id >= MAX_SEGMENTS_V2) return false;
    PhysicalSegmentV2& seg = st.segments[seg_id];
    if (seg.local_page_count < 8u) {
        seg.local_node_pages[seg.local_page_count++] = page_idx;
    } else {
        st.seg_extra_node_pages[seg_id].push_back(page_idx);
    }
    return true;
}

inline bool alloc_node_slot(
    ContinuumV2State& st, uint32_t seg_id, uint32_t& out_page, uint32_t& out_slot)
{
    if (seg_id >= MAX_SEGMENTS_V2) return false;

    bool found = false;
    for_each_segment_node_page(st, seg_id, [&](uint32_t pidx) {
        if (found) return;
        const NodePage& pg = st.node_pages[pidx];
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (pg.status[s] == static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                out_page = pidx;
                out_slot = s;
                found = true;
                return;
            }
        }
    });
    if (found) return true;

    if (st.node_pages.size() >= st.budget.max_node_pages) {
        return false;
    }
    const uint32_t new_pidx = static_cast<uint32_t>(st.node_pages.size());
    st.node_pages.emplace_back();
    NodePage& pg = st.node_pages.back();
    pg.page_idx = new_pidx;
    pg.active_count = 0;
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        pg.segment_id[s] = seg_id;
        pg.status[s] = static_cast<uint8_t>(NodeStatusV2::UNUSED);
        pg.out_edge_count[s] = 0;
        pg.out_edge_head[s] = 0;
        pg.lsh_bucket[s] = 0xFFu;
    }
    register_node_page_in_segment(st, seg_id, new_pidx);

    // Attach primary DimGroupPage (group 0) within budget if room
    if (st.dim_group_pages.size() < st.budget.max_dim_group_pages) {
        DimGroupPage dg{};
        dg.group_id = 0;
        dg.node_page_idx = new_pidx;
        dg.geom_version = st.geom_version;
        dg.active_dims = DIM_TILE;
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                dg.diag_precision[s][d] = 1.0f;
            }
        }
        st.dim_group_pages.push_back(dg);
    }

    out_page = new_pidx;
    out_slot = 0;
    return true;
}

inline bool alloc_act_slot(
    ContinuumV2State& st, uint8_t is_imagined, uint32_t& out_page, uint32_t& out_slot)
{
    for (uint32_t pidx = 0; pidx < static_cast<uint32_t>(st.act_pages.size()); ++pidx) {
        const ActivationPage& pg = st.act_pages[pidx];
        if (pg.is_imagined_page != is_imagined) continue;
        if (pg.used_count < ACT_PAGE_CAP) {
            for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
                if (pg.logical_id[s] == 0) {
                    out_page = pidx;
                    out_slot = s;
                    return true;
                }
            }
        }
    }
    if (st.act_pages.size() >= st.budget.max_act_pages) {
        return false;
    }
    const uint32_t new_pidx = static_cast<uint32_t>(st.act_pages.size());
    st.act_pages.emplace_back();
    st.act_pages.back().page_idx = new_pidx;
    st.act_pages.back().is_imagined_page = is_imagined;
    out_page = new_pidx;
    out_slot = 0;
    return true;
}

inline bool alloc_traj_slot(ContinuumV2State& st, uint32_t& out_page, uint32_t& out_slot) {
    for (uint32_t pidx = 0; pidx < static_cast<uint32_t>(st.traj_pages.size()); ++pidx) {
        TrajectoryPage& pg = st.traj_pages[pidx];
        for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
            const uint8_t st_val = pg.status[s];
            if (st_val == static_cast<uint8_t>(TrajectoryStatusV2::EMPTY) ||
                st_val == static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED)) {
                if (pg.logical_id[s] != 0) {
                    st.traj_id_map.erase(pg.logical_id[s]);
                    pg.logical_id[s] = 0;
                }
                out_page = pidx;
                out_slot = s;
                return true;
            }
        }
    }
    if (st.traj_pages.size() >= st.budget.max_traj_pages) {
        // Secondary reclamation pass when at trajectory page ceiling: reclaim DEAD_END / CONVERGED slots
        for (uint32_t pidx = 0; pidx < static_cast<uint32_t>(st.traj_pages.size()); ++pidx) {
            TrajectoryPage& pg = st.traj_pages[pidx];
            for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
                const uint8_t st_val = pg.status[s];
                if (st_val == static_cast<uint8_t>(TrajectoryStatusV2::DEAD_END) ||
                    st_val == static_cast<uint8_t>(TrajectoryStatusV2::CONVERGED)) {
                    if (pg.logical_id[s] != 0) {
                        st.traj_id_map.erase(pg.logical_id[s]);
                        pg.logical_id[s] = 0;
                    }
                    pg.generation[s]++;
                    pg.status[s] = static_cast<uint8_t>(TrajectoryStatusV2::EMPTY);
                    if (pg.active_count > 0) pg.active_count--;
                    out_page = pidx;
                    out_slot = s;
                    return true;
                }
            }
        }
        return false;
    }
    const uint32_t new_pidx = static_cast<uint32_t>(st.traj_pages.size());
    st.traj_pages.emplace_back();
    st.traj_pages.back().page_idx = new_pidx;
    out_page = new_pidx;
    out_slot = 0;
    return true;
}

inline bool alloc_edge_slot(
    ContinuumV2State& st, uint32_t src_seg_id, uint32_t& out_page, uint32_t& out_slot)
{
    if (src_seg_id >= MAX_SEGMENTS_V2) return false;
    for (uint32_t pidx : st.seg_edge_pages[src_seg_id]) {
        if (pidx >= st.edge_pages.size()) continue;
        const EdgePage& pg = st.edge_pages[pidx];
        for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
            if (pg.active[s] == 0) {
                out_page = pidx;
                out_slot = s;
                return true;
            }
        }
    }
    if (st.edge_pages.size() >= st.budget.max_edge_pages) {
        return false;
    }
    const uint32_t new_pidx = static_cast<uint32_t>(st.edge_pages.size());
    st.edge_pages.emplace_back();
    st.edge_pages.back().page_idx = new_pidx;
    st.seg_edge_pages[src_seg_id].push_back(new_pidx);
    out_page = new_pidx;
    out_slot = 0;
    return true;
}

inline void push_node_hist_ref(
    ContinuumV2State& st,
    uint32_t node_page_idx,
    uint32_t node_slot_idx,
    uint64_t act_id,
    uint64_t traj_id,
    uint32_t act_page_idx,
    uint32_t act_slot_idx,
    uint32_t act_gen,
    double native_time)
{
    if (node_page_idx >= st.node_pages.size() || node_slot_idx >= NODE_PAGE_CAP) return;
    NodePage& np = st.node_pages[node_page_idx];
    const uint32_t head = np.ref_head[node_slot_idx] % NODE_REF_RING;
    np.hist_refs[node_slot_idx][head] = NodeRefSlot{
        act_id, traj_id, act_page_idx, act_slot_idx, act_gen, static_cast<float>(native_time)
    };
    np.ref_head[node_slot_idx] = (head + 1u) % NODE_REF_RING;
    if (np.ref_count[node_slot_idx] < NODE_REF_RING) {
        np.ref_count[node_slot_idx]++;
    }
}

inline void append_causal_succ(ContinuumV2State& st, uint64_t parent_act_id, uint64_t child_act_id) {
    if (parent_act_id == 0 || child_act_id == 0 || parent_act_id == child_act_id) return;
    Handle64 ph{};
    if (!st.resolve_act_handle(parent_act_id, ph)) return;
    ActivationPage& ap = st.act_pages[ph.page_idx];
    uint8_t& cnt = ap.causal_succ_count[ph.slot_idx];
    for (uint8_t i = 0; i < cnt && i < CAUSAL_SUCC_CAP; ++i) {
        if (ap.causal_succ_ids[ph.slot_idx][i] == child_act_id) return;
    }
    if (cnt < CAUSAL_SUCC_CAP) {
        ap.causal_succ_ids[ph.slot_idx][cnt++] = child_act_id;
    }
}

// Compute local node prediction (prototype + adaptive local Oja subspace + bimodal alt)
inline void node_local_predict(
    const NodePage& np,
    uint32_t s,
    const float* x_obs,
    float* y_out)
{
    const uint32_t ldim = std::min<uint32_t>(np.local_dim[s], D_LOCAL_TILE);
    float proj[D_LOCAL_TILE]{};
    for (uint32_t k = 0; k < ldim; ++k) {
        float p = 0.0f;
        for (uint32_t d = 0; d < D_OBS_V2; ++d) {
            p += np.subspace[s][k][d] * (x_obs[d] - np.w_x[s][d]);
        }
        proj[k] = p;
    }
    const float aw = sc_clampf(np.alt_weight[s], 0.0f, 0.45f);
    for (uint32_t o = 0; o < D_OUT_V2; ++o) {
        float corr = 0.0f;
        for (uint32_t k = 0; k < ldim; ++k) {
            corr += np.W_local[s][o][k] * proj[k];
        }
        const float base = np.y_proto[s][o] + 0.35f * corr;
        y_out[o] = (1.0f - aw) * base + aw * np.y_alt[s][o];
    }
    normalize_arr<D_OUT_V2>(y_out);
}

// Register directed outgoing edge ID in O(1) per-node cache
inline void register_node_out_edge(
    ContinuumV2State& st,
    uint32_t node_page_idx,
    uint32_t node_slot_idx,
    uint64_t edge_id)
{
    if (edge_id == 0 || node_page_idx >= st.node_pages.size() || node_slot_idx >= NODE_PAGE_CAP) return;
    NodePage& np = st.node_pages[node_page_idx];
    const uint32_t cnt = std::min<uint32_t>(np.out_edge_count[node_slot_idx], NODE_OUT_EDGE_CAP);
    for (uint32_t i = 0; i < cnt; ++i) {
        if (np.out_edge_ids[node_slot_idx][i] == edge_id) return;
    }
    const uint32_t head = np.out_edge_head[node_slot_idx] % NODE_OUT_EDGE_CAP;
    np.out_edge_ids[node_slot_idx][head] = edge_id;
    np.out_edge_head[node_slot_idx] = (head + 1u) % NODE_OUT_EDGE_CAP;
    np.out_edge_count[node_slot_idx]++;
}

// Find directed edge (src -> dst) strictly preserving directionality (O(1) cache first!)
inline bool find_directed_edge(
    const ContinuumV2State& st,
    uint64_t src_node_id,
    uint64_t dst_node_id,
    uint32_t src_seg_hint,
    Handle64& out_edge)
{
    if (src_node_id == 0 || dst_node_id == 0) return false;
    Handle64 nh{};
    const bool has_src = st.resolve_node_handle(src_node_id, nh, true);
    if (has_src) {
        const NodePage& np = st.node_pages[nh.page_idx];
        const uint32_t total_out = np.out_edge_count[nh.slot_idx];
        const uint32_t cached = std::min<uint32_t>(total_out, NODE_OUT_EDGE_CAP);
        for (uint32_t i = 0; i < cached; ++i) {
            const uint64_t eid = np.out_edge_ids[nh.slot_idx][i];
            if (eid == 0) continue;
            Handle64 eh{};
            if (!st.resolve_edge_handle(eid, eh)) continue;
            const EdgePage& ep = st.edge_pages[eh.page_idx];
            if (ep.active[eh.slot_idx] &&
                ep.src_node_id[eh.slot_idx] == src_node_id &&
                ep.dst_node_id[eh.slot_idx] == dst_node_id) {
                out_edge = eh;
                return true;
            }
        }
        // Fast O(1) negative exit when outgoing edges fit completely within NODE_OUT_EDGE_CAP!
        if (total_out <= NODE_OUT_EDGE_CAP) {
            return false;
        }
    }

    auto scan_seg = [&](uint32_t seg) -> bool {
        if (seg >= MAX_SEGMENTS_V2) return false;
        for (uint32_t pidx : st.seg_edge_pages[seg]) {
            if (pidx >= st.edge_pages.size()) continue;
            const EdgePage& ep = st.edge_pages[pidx];
            for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
                if (ep.active[s] && ep.src_node_id[s] == src_node_id && ep.dst_node_id[s] == dst_node_id) {
                    out_edge = Handle64{ep.logical_id[s], pidx, s, ep.generation[s], 0u};
                    return true;
                }
            }
        }
        return false;
    };

    if (scan_seg(src_seg_hint)) return true;
    if (has_src) {
        const uint32_t actual_seg = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
        if (actual_seg != src_seg_hint && scan_seg(actual_seg)) return true;
    }
    return false;
}

inline void resolve_node_coords(
    const ContinuumV2State& st,
    uint32_t page_idx,
    uint32_t slot_idx,
    uint32_t dim_group_id,
    const float*& out_coords,
    const float*& out_prec)
{
    const NodePage& np = st.node_pages[page_idx];
    const DimGroupPage* dg = find_dim_group_const(st, page_idx, dim_group_id);
    if (dg != nullptr) {
        out_coords = dg->coords[slot_idx];
        out_prec = dg->diag_precision[slot_idx];
        return;
    }
    if (dim_group_id != 0) {
        dg = find_dim_group_const(st, page_idx, 0);
        if (dg != nullptr) {
            out_coords = dg->coords[slot_idx];
            out_prec = dg->diag_precision[slot_idx];
            return;
        }
    }
    out_coords = np.embed[slot_idx];
    out_prec = nullptr;
}

// Nearest active nodes in local + neighbor segments (ZERO global scan!)
struct NeighborMatch {
    uint64_t node_id = 0;
    uint32_t page_idx = INVALID_U32;
    uint32_t slot_idx = INVALID_U32;
    float    dist = 1e9f;
    float    aff = 0.0f;
};

// Find best outgoing directed edge (src -> *) aligned with z_vel (O(1) cache first!)
inline bool find_best_outgoing_edge(
    const ContinuumV2State& st,
    uint64_t src_node_id,
    uint32_t src_seg_hint,
    const float* z_vel,
    Handle64& out_edge,
    float& out_score)
{
    out_score = -1.0f;
    if (src_node_id == 0) return false;
    bool found = false;

    auto eval_edge = [&](const EdgePage& ep, uint32_t pidx, uint32_t s) {
        if (!ep.active[s] || ep.src_node_id[s] != src_node_id) return;
        const float vel_cos = (z_vel != nullptr)
                                  ? sc_clampf(cosine_arr<DIM_TILE>(ep.delta_z[s], z_vel), 0.0f, 1.0f)
                                  : 0.5f;
        const float kind_scale =
            (ep.kind[s] == static_cast<uint8_t>(EdgeKindV2::SPECULATIVE_HYPOTHESIS)) ? 0.25f : 1.0f;
        const float score = ep.weight[s] * kind_scale * (0.60f + 0.40f * vel_cos);
        if (!found || score > out_score) {
            out_score = score;
            out_edge = Handle64{ep.logical_id[s], pidx, s, ep.generation[s], 0u};
            found = true;
        }
    };

    Handle64 nh{};
    const bool has_src = st.resolve_node_handle(src_node_id, nh, true);
    if (has_src) {
        const NodePage& np = st.node_pages[nh.page_idx];
        const uint32_t total_out = np.out_edge_count[nh.slot_idx];
        const uint32_t cached = std::min<uint32_t>(total_out, NODE_OUT_EDGE_CAP);
        for (uint32_t i = 0; i < cached; ++i) {
            const uint64_t eid = np.out_edge_ids[nh.slot_idx][i];
            if (eid == 0) continue;
            Handle64 eh{};
            if (!st.resolve_edge_handle(eid, eh)) continue;
            eval_edge(st.edge_pages[eh.page_idx], eh.page_idx, eh.slot_idx);
        }
        if (total_out <= NODE_OUT_EDGE_CAP) {
            return found;
        }
    }

    auto scan_seg = [&](uint32_t seg) {
        if (seg >= MAX_SEGMENTS_V2) return;
        for (uint32_t pidx : st.seg_edge_pages[seg]) {
            if (pidx >= st.edge_pages.size()) continue;
            const EdgePage& ep = st.edge_pages[pidx];
            for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
                eval_edge(ep, pidx, s);
            }
        }
    };

    scan_seg(src_seg_hint);
    if (has_src) {
        const uint32_t actual_seg = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
        if (actual_seg != src_seg_hint) scan_seg(actual_seg);
    }
    return found;
}

inline void queue_due_segment_messages(ContinuumV2State& st) {
    for (size_t i = 0; i < st.seg_messages.size(); ++i) {
        SegmentMessageV2& msg = st.seg_messages[i];
        if (msg.valid == 1 && msg.delivery_time <= st.native_time) {
            WorkItem mi{};
            mi.op_type = OP_SEGMENT_MSG_DELIVER;
            mi.segment_id = msg.dst_seg;
            mi.region_id = msg.dst_seg % std::max(1u, st.active_region_count);
            mi.traj_logical_id = msg.target_traj_id;
            mi.act_logical_id = static_cast<uint64_t>(i);
            mi.ready_time = st.native_time;
            mi.expire_time = st.native_time + 20.0;
            mi.priority = sc_clampf(msg.priority, 0.1f, 1.0f);
            mi.prob_env = 0.5f;
            mi.flags = WFLAG_EXACT_MSG_IDX;
            if (enqueue_work_item(st, mi)) {
                msg.valid = 2; // Queued in frontier; cleared to 0 on delivery
            }
        }
    }
}

inline void init_segment_lsh_planes(PhysicalSegmentV2& seg) {
    for (uint32_t b = 0; b < SEG_LSH_BITS; ++b) {
        float n2 = 0.0f;
        for (uint32_t d = 0; d < DIM_TILE; ++d) n2 += seg.lsh_planes[b][d] * seg.lsh_planes[b][d];
        if (n2 <= 1e-10f) {
            for (uint32_t d = 0; d < DIM_TILE; ++d) seg.lsh_planes[b][d] = 0.0f;
            const uint32_t base = (b * 4u) & 15u;
            seg.lsh_planes[b][(base + 0u) & 15u] =  0.5f;
            seg.lsh_planes[b][(base + 1u) & 15u] =  0.5f;
            seg.lsh_planes[b][(base + 2u) & 15u] = -0.5f;
            seg.lsh_planes[b][(base + 3u) & 15u] = -0.5f;
        }
    }
}

inline void lsh_oja_update_planes(PhysicalSegmentV2& seg, const float* z, float lr = 0.01f) {
    init_segment_lsh_planes(seg);
    float dz[DIM_TILE]{};
    for (uint32_t d = 0; d < DIM_TILE; ++d) dz[d] = z[d] - seg.centroid_geom[d];
    for (uint32_t b = 0; b < SEG_LSH_BITS; ++b) {
        float y = 0.0f;
        for (uint32_t d = 0; d < DIM_TILE; ++d) y += seg.lsh_planes[b][d] * dz[d];
        for (uint32_t d = 0; d < DIM_TILE; ++d) {
            seg.lsh_planes[b][d] += lr * y * (dz[d] - y * seg.lsh_planes[b][d]);
        }
        // Gram-Schmidt orthogonalization against previous planes
        for (uint32_t prev = 0; prev < b; ++prev) {
            float proj = 0.0f;
            for (uint32_t d = 0; d < DIM_TILE; ++d) proj += seg.lsh_planes[b][d] * seg.lsh_planes[prev][d];
            for (uint32_t d = 0; d < DIM_TILE; ++d) seg.lsh_planes[b][d] -= proj * seg.lsh_planes[prev][d];
        }
        normalize_arr<DIM_TILE>(seg.lsh_planes[b]);
    }
}

inline void lsh_remove_node(ContinuumV2State& st, uint32_t seg_id, uint32_t pidx, uint32_t sidx) {
    if (seg_id >= MAX_SEGMENTS_V2 || pidx >= st.node_pages.size() || sidx >= NODE_PAGE_CAP) return;
    NodePage& np = st.node_pages[pidx];
    const uint8_t old_b = np.lsh_bucket[sidx];
    if (old_b < SEG_LSH_BUCKETS) {
        PhysicalSegmentV2& seg = st.segments[seg_id];
        const uint32_t packed = sc_pack_node_ref(pidx, sidx);
        uint8_t& cnt = seg.lsh_bucket_count[old_b];
        const uint8_t lim = std::min<uint8_t>(cnt, static_cast<uint8_t>(SEG_BUCKET_CAP));
        for (uint8_t i = 0; i < lim; ++i) {
            if (seg.lsh_buckets[old_b][i] == packed) {
                seg.lsh_buckets[old_b][i] = seg.lsh_buckets[old_b][lim - 1u];
                seg.lsh_buckets[old_b][lim - 1u] = INVALID_U32;
                cnt = static_cast<uint8_t>(lim - 1u);
                break;
            }
        }
    }
    np.lsh_bucket[sidx] = 0xFFu;
}

inline void lsh_insert_node(ContinuumV2State& st, uint32_t seg_id, uint32_t pidx, uint32_t sidx) {
    if (seg_id >= MAX_SEGMENTS_V2 || pidx >= st.node_pages.size() || sidx >= NODE_PAGE_CAP) return;
    NodePage& np = st.node_pages[pidx];
    const uint8_t nst = np.status[sidx];
    if (nst == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
        nst == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
        nst == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
        lsh_remove_node(st, seg_id, pidx, sidx);
        return;
    }
    PhysicalSegmentV2& seg = st.segments[seg_id];
    init_segment_lsh_planes(seg);
    const uint32_t b = sc_canon_seg_lsh_bucket(seg, np.embed[sidx], nullptr);
    const uint32_t packed = sc_pack_node_ref(pidx, sidx);
    if (np.lsh_bucket[sidx] == static_cast<uint8_t>(b)) {
        const uint8_t lim = std::min<uint8_t>(seg.lsh_bucket_count[b], static_cast<uint8_t>(SEG_BUCKET_CAP));
        for (uint8_t i = 0; i < lim; ++i) {
            if (seg.lsh_buckets[b][i] == packed) return;
        }
    } else if (np.lsh_bucket[sidx] < SEG_LSH_BUCKETS) {
        lsh_remove_node(st, seg_id, pidx, sidx);
    }

    uint8_t& cnt = seg.lsh_bucket_count[b];
    if (cnt < SEG_BUCKET_CAP) {
        seg.lsh_buckets[b][cnt++] = packed;
    } else {
        seg.lsh_overflow_mask |= (1u << b);
    }
    np.lsh_bucket[sidx] = static_cast<uint8_t>(b);
}

inline void rebuild_segment_lsh_index(ContinuumV2State& st, uint32_t seg_id) {
    if (seg_id >= MAX_SEGMENTS_V2) return;
    PhysicalSegmentV2& seg = st.segments[seg_id];
    init_segment_lsh_planes(seg);
    for (uint32_t b = 0; b < SEG_LSH_BUCKETS; ++b) {
        seg.lsh_bucket_count[b] = 0;
        for (uint32_t k = 0; k < SEG_BUCKET_CAP; ++k) seg.lsh_buckets[b][k] = INVALID_U32;
    }
    seg.lsh_overflow_mask = 0;
    seg.lsh_version++;

    for_each_segment_node_page(st, seg_id, [&](uint32_t pidx) {
        NodePage& np = st.node_pages[pidx];
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            const uint8_t nst = np.status[s];
            if (nst == static_cast<uint8_t>(NodeStatusV2::ACTIVE) ||
                nst == static_cast<uint8_t>(NodeStatusV2::TENTATIVE_SHADOW) ||
                nst == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION)) {
                const uint32_t b = sc_canon_seg_lsh_bucket(seg, np.embed[s], nullptr);
                const uint32_t packed = sc_pack_node_ref(pidx, s);
                if (seg.lsh_bucket_count[b] < SEG_BUCKET_CAP) {
                    seg.lsh_buckets[b][seg.lsh_bucket_count[b]++] = packed;
                } else {
                    seg.lsh_overflow_mask |= (1u << b);
                }
                np.lsh_bucket[s] = static_cast<uint8_t>(b);
            } else {
                np.lsh_bucket[s] = 0xFFu;
            }
        }
    });
}

inline void rebuild_missing_locality_indices(ContinuumV2State& st) {
    // 1. Ensure segment LSH buckets are populated for any active segment missing index
    const uint32_t n_seg = std::min<uint32_t>(st.active_segment_count, MAX_SEGMENTS_V2);
    for (uint32_t seg_id = 0; seg_id < n_seg; ++seg_id) {
        const PhysicalSegmentV2& seg = st.segments[seg_id];
        if (seg.active_node_count == 0) continue;
        uint32_t tot = 0;
        for (uint32_t b = 0; b < SEG_LSH_BUCKETS; ++b) tot += seg.lsh_bucket_count[b];
        if (tot == 0) {
            rebuild_segment_lsh_index(st, seg_id);
        }
    }
    // 2. Ensure bulk-seeded directed edges are registered in NodePage::out_edge_ids
    bool any_unindexed_edge = false;
    for (const auto& ep : st.edge_pages) {
        for (uint32_t es = 0; es < EDGE_PAGE_CAP; ++es) {
            if (!ep.active[es] || ep.src_node_id[es] == 0) continue;
            Handle64 sh{};
            if (st.resolve_node_handle(ep.src_node_id[es], sh, true)) {
                if (st.node_pages[sh.page_idx].out_edge_count[sh.slot_idx] == 0) {
                    any_unindexed_edge = true;
                }
            }
            break;
        }
        if (any_unindexed_edge) break;
    }
    if (any_unindexed_edge) {
        for (const auto& ep : st.edge_pages) {
            for (uint32_t es = 0; es < EDGE_PAGE_CAP; ++es) {
                if (!ep.active[es] || ep.src_node_id[es] == 0 || ep.logical_id[es] == 0) continue;
                Handle64 sh{};
                if (st.resolve_node_handle(ep.src_node_id[es], sh, true)) {
                    register_node_out_edge(st, sh.page_idx, sh.slot_idx, ep.logical_id[es]);
                }
            }
        }
    }
}

inline uint32_t find_topk_local_nodes(
    const ContinuumV2State& st,
    uint32_t center_seg,
    uint32_t dim_group_id,
    const float* z_query,
    uint32_t k_max,
    NeighborMatch* out_matches,
    float& out_min_dist,
    const float* z_extra_query = nullptr)
{
    out_min_dist = 1e9f;
    if (k_max == 0) return 0;

    uint32_t seg_list[MAX_SEGMENTS_V2]{};
    uint32_t seg_cnt = 0;
    gather_local_and_neighbor_segs(st, center_seg, seg_list, seg_cnt);

    uint32_t count = 0;
    const float denom = std::max(1e-4f, 2.0f * st.cfg.spatial_sigma * st.cfg.spatial_sigma);

    auto eval_node = [&](uint32_t pidx, uint32_t s) {
        if (pidx >= st.node_pages.size() || s >= NODE_PAGE_CAP) return;
        const NodePage& np = st.node_pages[pidx];
        const uint8_t nst = np.status[s];
        if (nst == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
            nst == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
            nst == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
            return;
        }
        const uint64_t nid = np.logical_id[s];
        for (uint32_t j = 0; j < count; ++j) {
            if (out_matches[j].node_id == nid) return;
        }

        const float* nz = nullptr;
        const float* nprec = nullptr;
        resolve_node_coords(st, pidx, s, dim_group_id, nz, nprec);

        const DimGroupPage* dg_extra = nullptr;
        if (np.dim_group_count[s] > 1) {
            const uint32_t extra_gid = (dim_group_id == 0) ? 1u : 0u;
            dg_extra = find_dim_group_const(st, pidx, extra_gid);
        }
        const float* zx_q = (dg_extra != nullptr)
                                ? ((z_extra_query != nullptr) ? z_extra_query : z_query)
                                : nullptr;
        const float d2 = sc_canon_multigroup_dist2(
            z_query, nz, nprec,
            zx_q,
            (dg_extra != nullptr) ? dg_extra->coords[s] : nullptr,
            (dg_extra != nullptr) ? dg_extra->active_dims : 0u);
        const float dist = std::sqrt(std::max(0.0f, d2));
        if (dist < out_min_dist) out_min_dist = dist;

        const float aff = std::exp(-d2 / denom);
        const NeighborMatch cand{nid, pidx, s, dist, aff};

        if (count < k_max) {
            out_matches[count++] = cand;
            for (uint32_t j = count - 1; j > 0 && out_matches[j].dist < out_matches[j - 1].dist; --j) {
                std::swap(out_matches[j], out_matches[j - 1]);
            }
        } else if (dist < out_matches[count - 1].dist) {
            out_matches[count - 1] = cand;
            for (uint32_t j = count - 1; j > 0 && out_matches[j].dist < out_matches[j - 1].dist; --j) {
                std::swap(out_matches[j], out_matches[j - 1]);
            }
        }
    };

    for (uint32_t si = 0; si < seg_cnt; ++si) {
        const uint32_t seg_id = seg_list[si];
        const PhysicalSegmentV2& seg = st.segments[seg_id];

        // Multi-probe learned-geometry LSH lookup: primary bucket + 2 smallest-margin single-bit flips
        float margins[SEG_LSH_BITS]{};
        const uint32_t b0 = sc_canon_seg_lsh_bucket(seg, z_query, margins);
        uint32_t bit1 = 0u, bit2 = 1u;
        if (margins[bit2] < margins[bit1]) std::swap(bit1, bit2);
        for (uint32_t b = 2u; b < SEG_LSH_BITS; ++b) {
            if (margins[b] < margins[bit1]) {
                bit2 = bit1;
                bit1 = b;
            } else if (margins[b] < margins[bit2]) {
                bit2 = b;
            }
        }
        const uint32_t probe_buckets[3] = {b0, b0 ^ (1u << bit1), b0 ^ (1u << bit2)};

        bool probed_overflow = false;
        uint32_t probed_candidates = 0;
        for (uint32_t pi = 0; pi < 3u; ++pi) {
            const uint32_t pb = probe_buckets[pi];
            if ((seg.lsh_overflow_mask & (1u << pb)) != 0u) probed_overflow = true;
            const uint32_t bcnt = std::min<uint32_t>(seg.lsh_bucket_count[pb], SEG_BUCKET_CAP);
            for (uint32_t bi = 0; bi < bcnt; ++bi) {
                const uint32_t packed = seg.lsh_buckets[pb][bi];
                if (packed == INVALID_U32) continue;
                probed_candidates++;
                eval_node(sc_unpack_node_page(packed), sc_unpack_node_slot(packed));
            }
        }

        // Fallback to segment node scan ONLY if a probed bucket overflowed and we have < k_max matches
        // (or if the segment has active nodes but has not yet been LSH-indexed)
        bool need_fallback = (probed_overflow && count < k_max);
        if (!need_fallback && probed_candidates == 0 && seg.active_node_count > 0) {
            uint32_t tot_idx = 0;
            for (uint32_t b = 0; b < SEG_LSH_BUCKETS; ++b) tot_idx += seg.lsh_bucket_count[b];
            if (tot_idx == 0) need_fallback = true;
        }
        if (need_fallback) {
            for_each_segment_node_page(st, seg_id, [&](uint32_t pidx) {
                for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                    eval_node(pidx, s);
                }
            });
        }
    }
    return count;
}

inline void refresh_segment_centroid(ContinuumV2State& st, uint32_t seg_id) {
    if (seg_id >= MAX_SEGMENTS_V2) return;
    PhysicalSegmentV2& seg = st.segments[seg_id];
    float sum[DIM_TILE]{};
    uint32_t cnt = 0;
    for_each_segment_node_page(st, seg_id, [&](uint32_t pidx) {
        const NodePage& np = st.node_pages[pidx];
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            const uint8_t nst = np.status[s];
            if (nst == static_cast<uint8_t>(NodeStatusV2::ACTIVE) ||
                nst == static_cast<uint8_t>(NodeStatusV2::TENTATIVE_SHADOW) ||
                nst == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION)) {
                for (uint32_t d = 0; d < DIM_TILE; ++d) sum[d] += np.embed[s][d];
                cnt++;
            }
        }
    });
    seg.active_node_count = cnt;
    if (cnt > 0) {
        const float inv = 1.0f / static_cast<float>(cnt);
        for (uint32_t d = 0; d < DIM_TILE; ++d) seg.centroid_geom[d] = sum[d] * inv;
        normalize_arr<DIM_TILE>(seg.centroid_geom);
    }
    rebuild_segment_lsh_index(st, seg_id);
}

inline void apply_control_delta_to_state(ContinuumV2State& st, const ControlDeltaPacket& delta) {
    if (delta.native_time_override >= 0.0 && delta.native_time_override > st.native_time) {
        st.native_time = delta.native_time_override;
    }
    const uint32_t mask = delta.apply_mask;
    if (mask & CTRL_GLOBAL_FREEZE)  st.cfg.global_freeze_mask = delta.global_freeze_mask;
    if (mask & CTRL_GLOBAL_MOD)     st.cfg.global_mod_override = delta.global_mod_override;
    if (mask & CTRL_HISTORY_SCALE)  st.cfg.history_influence_scale = delta.history_influence_scale;
    if (mask & CTRL_TEMPORAL_SCALE) st.cfg.temporal_decay_scale = delta.temporal_decay_scale;
    if (mask & CTRL_BRANCH_SCALE)   st.cfg.branch_budget_scale = delta.branch_budget_scale;
    if (mask & CTRL_QUIET_LR)       st.cfg.quiet_consol_lr = delta.quiet_consol_lr;
    if (mask & CTRL_MAG_STATS) {
        st.cfg.mag_mean = delta.mag_mean;
        st.cfg.mag_std = delta.mag_std;
    }
    if (mask & CTRL_DET_REDUCTION)  st.cfg.deterministic_reduction = delta.deterministic_reduction;
    if (mask & CTRL_REGION_PATCHES) {
        const uint32_t pcnt = std::min<uint32_t>(delta.region_patch_count, 4u);
        bool law_changed = false;
        for (uint32_t i = 0; i < pcnt; ++i) {
            const RegionControlPatch& rp = delta.region_patches[i];
            if (rp.region_id >= MAX_REGIONS_V2) continue;
            RegionV2& reg = st.regions[rp.region_id];
            const uint32_t fm = rp.field_mask;
            if (fm & RPATCH_FREEZE_MASK)        reg.freeze_mask = rp.freeze_mask;
            if (fm & RPATCH_ENABLED_LAW_MASK) {
                reg.enabled_law_mask = rp.enabled_law_mask;
                law_changed = true;
            }
            if (fm & RPATCH_INVESTIGATOR_FIXED) reg.investigator_fixed = rp.investigator_fixed;
            if (fm & RPATCH_OMEGA_PHASE)        reg.omega_phase = rp.omega_phase;
            if (fm & RPATCH_CADENCE_RATE)       reg.cadence_rate = rp.cadence_rate;
            if (fm & RPATCH_TAU_SENS)           reg.tau_sens = rp.tau_sens;
            if (fm & RPATCH_LR_SCALE)           reg.lr_scale = rp.lr_scale;
            if (fm & RPATCH_HISTORY_INFLUENCE)  reg.history_influence = rp.history_influence;
            if (fm & RPATCH_TEMPORAL_DECAY_TAU) reg.temporal_decay_tau = rp.temporal_decay_tau;
            if (fm & RPATCH_LAW_MIX) {
                std::memcpy(reg.law_mix, rp.law_mix, sizeof(float) * NUM_LAWS_V2);
                for (uint32_t k = 0; k < NUM_LAWS_V2; ++k) {
                    reg.law_logits[k] = std::log(std::max(reg.law_mix[k], 1e-4f));
                }
                law_changed = true;
            }
            if (fm & RPATCH_MOD_LOCAL) {
                std::memcpy(reg.mod_local, rp.mod_local, sizeof(float) * D_MOD_V2);
            }
        }
        if (law_changed) {
            st.law_version++;
        }
    }
}

inline void build_compact_summary(const ContinuumV2State& st, CompactSummaryV2& out) {
    out = CompactSummaryV2{};
    out.native_time = st.native_time;
    out.total_ops_executed = st.stats.total_ops_executed;
    out.batches_dispatched = st.stats.batches_dispatched;
    out.frontier_enqueued = st.stats.frontier_enqueued;
    out.frontier_overflow_dropped = st.stats.frontier_overflow_dropped;
    out.frontier_expired = st.stats.frontier_expired;
    out.hot_acts_reclaimed = st.stats.hot_acts_reclaimed;
    out.cold_summaries_written = st.stats.cold_summaries_written;
    out.morpho_proposals_emitted = st.stats.morpho_proposals_emitted;
    out.morpho_proposals_committed = st.stats.morpho_proposals_committed;
    out.morpho_proposals_dropped = st.stats.morpho_proposals_dropped;
    out.weak_forks_spawned = st.stats.weak_forks_spawned;
    out.weak_forks_promoted = st.stats.weak_forks_promoted;
    out.weak_forks_expired = st.stats.weak_forks_expired;
    out.retro_revisions = st.stats.retro_revisions;
    out.convergence_events = st.stats.convergence_events;

    out.geom_version = st.geom_version;
    out.law_version = st.law_version;
    out.active_region_count = st.active_region_count;
    out.active_segment_count = st.active_segment_count;
    out.splits = static_cast<uint32_t>(st.stats.splits);
    out.merges = static_cast<uint32_t>(st.stats.merges);
    out.prunes = static_cast<uint32_t>(st.stats.prunes);
    out.dim_expansions = static_cast<uint32_t>(st.stats.dim_expansions);
    out.frontier_size = static_cast<uint32_t>(st.frontier.size());
    out.overflow_proposals_pending = static_cast<uint32_t>(st.morpho_proposals.size());
    out.slow_manifold_steps = static_cast<uint32_t>(st.slow_manifold.step_count);
    out.slow_manifold_maturity = st.slow_manifold.maturity;

    for (const auto& np : st.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            switch (static_cast<NodeStatusV2>(np.status[s])) {
                case NodeStatusV2::ACTIVE:              out.active_nodes++; break;
                case NodeStatusV2::TENTATIVE_SHADOW:    out.tentative_nodes++; break;
                case NodeStatusV2::DORMANT:             out.dormant_nodes++; break;
                case NodeStatusV2::MERGED_TOMBSTONE:    out.tombstone_nodes++; break;
                case NodeStatusV2::PROTECTED_EXCEPTION: out.protected_exception_nodes++; break;
                default: break;
            }
        }
    }
    for (const auto& ap : st.act_pages) {
        for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
            if (ap.logical_id[s] == 0) continue;
            if (ap.is_imagined_page) out.imagined_activations++;
            else out.grounded_activations++;
        }
    }
    for (const auto& ep : st.edge_pages) {
        for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
            if (ep.active[s]) out.active_edges++;
        }
    }
    for (const auto& cp : st.cold_pages) out.cold_summaries += cp.count;
    for (const auto& pp : st.pending_preds) if (pp.valid) out.open_pending_preds++;
    for (const auto& sm : st.seg_messages) if (sm.valid) out.pending_seg_messages++;

    struct TrajRank { double t; TrajDigestV2 dig; };
    std::vector<TrajRank> ranked;
    float e_sum = 0.0f, p_sum = 0.0f, u_sum = 0.0f;
    uint32_t live_cnt = 0;
    for (const auto& tp : st.traj_pages) {
        for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
            if (tp.logical_id[s] == 0) continue;
            const auto tst = static_cast<TrajectoryStatusV2>(tp.status[s]);
            switch (tst) {
                case TrajectoryStatusV2::ACTIVE:           out.active_trajectories++; break;
                case TrajectoryStatusV2::WEAK_SPECULATIVE: out.weak_speculative_trajectories++; break;
                case TrajectoryStatusV2::DORMANT:          out.dormant_trajectories++; break;
                case TrajectoryStatusV2::CONVERGED:        out.converged_trajectories++; break;
                case TrajectoryStatusV2::DEAD_END:         out.dead_end_trajectories++; break;
                default: break;
            }
            if (tst == TrajectoryStatusV2::ACTIVE || tst == TrajectoryStatusV2::WEAK_SPECULATIVE) {
                e_sum += tp.energy[s];
                p_sum += tp.prob_env[s];
                u_sum += tp.uncertainty[s];
                live_cnt++;
            }
            TrajDigestV2 d{};
            d.traj_logical_id = tp.logical_id[s];
            d.parent_traj_id = tp.parent_traj_id[s];
            d.branched_from_act_id = tp.branched_from_act_id[s];
            d.converged_into_traj_id = tp.converged_into_traj_id[s];
            d.length = tp.length[s];
            d.horizon_depth = tp.horizon_depth[s];
            d.primary_region_id = tp.primary_region_id[s];
            d.status = tp.status[s];
            d.prob_env = tp.prob_env[s];
            d.energy = tp.energy[s];
            d.priority = tp.priority[s];
            d.uncertainty = tp.uncertainty[s];
            ranked.push_back(TrajRank{tp.last_active_time[s], d});
        }
    }
    if (live_cnt > 0) {
        const float inv = 1.0f / static_cast<float>(live_cnt);
        out.mean_traj_energy = e_sum * inv;
        out.mean_traj_prob_env = p_sum * inv;
        out.mean_traj_uncertainty = u_sum * inv;
    }
    std::sort(ranked.begin(), ranked.end(), [](const TrajRank& a, const TrajRank& b) {
        if (a.t != b.t) return a.t > b.t;
        return a.dig.traj_logical_id > b.dig.traj_logical_id;
    });
    const uint32_t top_n = std::min<uint32_t>(static_cast<uint32_t>(ranked.size()), COMPACT_TRAJ_DIGEST_CAP);
    out.top_traj_count = top_n;
    for (uint32_t i = 0; i < top_n; ++i) out.top_trajs[i] = ranked[i].dig;

    for (uint32_t r = 0; r < MAX_REGIONS_V2; ++r) {
        const RegionV2& reg = st.regions[r];
        RegionSummaryV2& rs = out.regions[r];
        rs.region_id = reg.region_id;
        rs.enabled_law_mask = reg.enabled_law_mask;
        rs.op_count = reg.op_count;
        rs.err_ema = reg.err_ema;
        rs.cadence_rate = reg.cadence_rate;
        std::memcpy(rs.law_mix, reg.law_mix, sizeof(float) * NUM_LAWS_V2);
        std::memcpy(rs.mod_local, reg.mod_local, sizeof(float) * D_MOD_V2);
    }
}

inline uint32_t effective_freeze_for_region(const ContinuumV2State& st, uint32_t region_id) {
    uint32_t f = st.cfg.global_freeze_mask;
    if (region_id < MAX_REGIONS_V2) f |= st.regions[region_id].freeze_mask;
    return f;
}

inline void update_slow_manifold_adam(
    SlowManifoldV2& sm,
    const float* x_obs,
    const float* c_obs,
    const float* y_target,
    float lr)
{
    if (lr <= 0.0f) return;
    float h_x[SLOW_RANK_V2]{};
    float h_c[SLOW_RANK_V2]{};
    float h[SLOW_RANK_V2]{};
    for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) {
        float sx = 0.0f;
        for (uint32_t d = 0; d < D_OBS_V2; ++d) sx += sm.V[r][d] * x_obs[d];
        float sc = 0.0f;
        for (uint32_t d = 0; d < D_CTX_V2; ++d) sc += sm.W[r][d] * c_obs[d];
        h_x[r] = std::tanh(sx);
        h_c[r] = std::tanh(sc);
        h[r] = h_x[r] * h_c[r];
    }

    float y_hat[D_OUT_V2]{};
    float err[D_OUT_V2]{};
    for (uint32_t o = 0; o < D_OUT_V2; ++o) {
        float s = sm.b[o];
        for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) s += sm.U[o][r] * h[r];
        y_hat[o] = s;
        err[o] = y_hat[o] - y_target[o];
    }

    sm.step_count++;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-6f;
    const float t_f = static_cast<float>(sm.step_count);
    const float bc1 = 1.0f - std::pow(beta1, t_f);
    const float bc2 = 1.0f - std::pow(beta2, t_f);
    const float step_lr = lr * std::sqrt(bc2) / std::max(1e-4f, bc1);

    auto adam_step = [&](float& w, float& m, float& v, float g) {
        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;
        w -= step_lr * (m / (std::sqrt(v) + eps));
    };

    float dh[SLOW_RANK_V2]{};
    for (uint32_t o = 0; o < D_OUT_V2; ++o) {
        adam_step(sm.b[o], sm.mb[o], sm.vb[o], err[o]);
        for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) {
            dh[r] += err[o] * sm.U[o][r];
            adam_step(sm.U[o][r], sm.mU[o][r], sm.vU[o][r], err[o] * h[r]);
        }
    }

    for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) {
        const float dsx = dh[r] * h_c[r] * (1.0f - h_x[r] * h_x[r]);
        const float dsc = dh[r] * h_x[r] * (1.0f - h_c[r] * h_c[r]);
        for (uint32_t d = 0; d < D_OBS_V2; ++d) {
            adam_step(sm.V[r][d], sm.mV[r][d], sm.vV[r][d], dsx * x_obs[d]);
        }
        for (uint32_t d = 0; d < D_CTX_V2; ++d) {
            adam_step(sm.W[r][d], sm.mW[r][d], sm.vW[r][d], dsc * c_obs[d]);
        }
    }
    sm.maturity = sc_clampf(sm.maturity + 0.005f, 0.0f, 1.0f);
}

} // namespace detail

// ============================================================================
// EXPLICIT HOST MORPHOGENESIS COMMITTER (Shared across CPU / CUDA / Metal)
// ============================================================================
inline bool reactivate_dormant_node(ContinuumV2State& st, uint64_t node_logical_id) {
    Handle64 h{};
    if (!st.node_id_map.lookup(node_logical_id, h)) return false;
    if (h.page_idx >= st.node_pages.size() || h.slot_idx >= NODE_PAGE_CAP) return false;
    NodePage& np = st.node_pages[h.page_idx];
    if (np.logical_id[h.slot_idx] != node_logical_id) return false;
    if (np.status[h.slot_idx] != static_cast<uint8_t>(NodeStatusV2::DORMANT)) return false;

    np.status[h.slot_idx] = static_cast<uint8_t>(NodeStatusV2::ACTIVE);
    np.generation[h.slot_idx]++;
    np.fatigue[h.slot_idx] = 0.0f;
    st.node_id_map.insert(Handle64{
        node_logical_id, h.page_idx, h.slot_idx, np.generation[h.slot_idx], h.flags
    });
    const uint32_t seg = np.segment_id[h.slot_idx];
    if (seg < MAX_SEGMENTS_V2) {
        st.segments[seg].active_node_count++;
        detail::lsh_oja_update_planes(st.segments[seg], np.embed[h.slot_idx], 0.01f);
        detail::lsh_insert_node(st, seg, h.page_idx, h.slot_idx);
    }
    return true;
}

inline void commit_morpho_proposals_host(
    ContinuumV2State& st, const std::vector<MorphoProposal>& raw_proposals)
{
    if (raw_proposals.empty()) return;

    std::vector<MorphoProposal> sorted = raw_proposals;
    std::sort(sorted.begin(), sorted.end(), [](const MorphoProposal& a, const MorphoProposal& b) {
        if (a.kind != b.kind) return a.kind < b.kind;
        if (a.primary_node_id != b.primary_node_id) return a.primary_node_id < b.primary_node_id;
        if (a.secondary_node_id != b.secondary_node_id) return a.secondary_node_id < b.secondary_node_id;
        return a.trigger_act_id < b.trigger_act_id;
    });

    for (size_t i = 0; i < sorted.size(); ++i) {
        const MorphoProposal& prop = sorted[i];
        if (prop.kind == MORPHO_NONE) continue;

        // Deduplicate identical consecutive proposals in same commit wave
        if (i > 0 &&
            sorted[i - 1].kind == prop.kind &&
            sorted[i - 1].primary_node_id == prop.primary_node_id &&
            sorted[i - 1].secondary_node_id == prop.secondary_node_id &&
            prop.primary_node_id != 0) {
            continue;
        }

        const uint32_t freeze = detail::effective_freeze_for_region(st, prop.region_id);

        switch (prop.kind) {
            case MORPHO_SPROUT_SHADOW: {
                if (freeze & FREEZE_MORPHO_TOPO) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                const uint32_t seg = (prop.segment_id < MAX_SEGMENTS_V2) ? prop.segment_id : 0u;
                uint32_t pidx = INVALID_U32, sidx = INVALID_U32;
                if (!detail::alloc_node_slot(st, seg, pidx, sidx)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                NodePage& np = st.node_pages[pidx];
                const uint64_t nid = st.allocate_host_logical_id();
                np.logical_id[sidx] = nid;
                np.generation[sidx] = std::max(1u, np.generation[sidx] + 1u);
                np.segment_id[sidx] = seg;
                np.geom_version[sidx] = st.geom_version;
                np.remap_target_id[sidx] = 0;
                np.status[sidx] = static_cast<uint8_t>(NodeStatusV2::TENTATIVE_SHADOW);
                np.has_ctx[sidx] = prop.has_ctx;
                np.local_dim[sidx] = 2;
                np.dim_group_count[sidx] = 1;
                np.active_count++;

                std::memcpy(np.embed[sidx], prop.z_target, sizeof(float) * DIM_TILE);
                detail::normalize_arr<DIM_TILE>(np.embed[sidx]);
                std::memcpy(np.w_x[sidx], prop.x_proto, sizeof(float) * D_OBS_V2);
                std::memcpy(np.w_c[sidx], prop.c_proto, sizeof(float) * D_CTX_V2);
                std::memcpy(np.y_proto[sidx], prop.y_target, sizeof(float) * D_OUT_V2);
                std::memcpy(np.y_alt[sidx], prop.y_target, sizeof(float) * D_OUT_V2);
                np.alt_weight[sidx] = 0.0f;
                for (uint32_t r = 0; r < MAX_REGIONS_V2; ++r) np.region_weights[sidx][r] = 0.0f;
                np.region_weights[sidx][prop.region_id < MAX_REGIONS_V2 ? prop.region_id : 0u] = 1.0f;
                np.maturity[sidx] = 0.15f;
                np.meta_tag[sidx] = 0.0f;
                np.fatigue[sidx] = 0.0f;
                np.spread_ema[sidx] = 0.25f;
                np.err_ema[sidx] = 0.20f;
                np.residual_consistency[sidx] = 1.0f;
                np.mag_ema[sidx] = prop.consequence_mag;
                np.hit_count[sidx] = 1;
                np.first_hit_time[sidx] = st.native_time;
                np.last_hit_time[sidx] = st.native_time;
                np.out_edge_count[sidx] = 0;
                np.out_edge_head[sidx] = 0;
                np.lsh_bucket[sidx] = 0xFFu;

                if (DimGroupPage* dg = detail::find_dim_group_mut(st, pidx, 0)) {
                    std::memcpy(dg->coords[sidx], np.embed[sidx], sizeof(float) * DIM_TILE);
                    for (uint32_t d = 0; d < DIM_TILE; ++d) {
                        dg->velocity[sidx][d] = 0.0f;
                        dg->diag_precision[sidx][d] = 1.0f;
                    }
                }
                st.node_id_map.insert(Handle64{nid, pidx, sidx, np.generation[sidx], 0u});
                if (seg < MAX_SEGMENTS_V2) {
                    PhysicalSegmentV2& pseg = st.segments[seg];
                    pseg.active_node_count++;
                    const float alpha = 1.0f / static_cast<float>(std::max(1u, pseg.active_node_count));
                    for (uint32_t d = 0; d < DIM_TILE; ++d) {
                        pseg.centroid_geom[d] = (1.0f - alpha) * pseg.centroid_geom[d] + alpha * np.embed[sidx][d];
                    }
                    detail::normalize_arr<DIM_TILE>(pseg.centroid_geom);
                    detail::lsh_oja_update_planes(pseg, np.embed[sidx], 0.01f);
                    detail::lsh_insert_node(st, seg, pidx, sidx);
                }
                st.stats.morpho_proposals_committed++;
                break;
            }

            case MORPHO_SPLIT_BIMODAL: {
                if (freeze & FREEZE_MORPHO_TOPO) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                Handle64 ph{};
                if (!st.resolve_node_handle(prop.primary_node_id, ph, true)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                const uint32_t seg = st.node_pages[ph.page_idx].segment_id[ph.slot_idx];
                uint32_t npidx = INVALID_U32, nsidx = INVALID_U32;
                if (!detail::alloc_node_slot(st, seg, npidx, nsidx)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                NodePage& parent_pg = st.node_pages[ph.page_idx];
                NodePage& child_pg = st.node_pages[npidx];
                const uint32_t ps = ph.slot_idx;

                const uint64_t new_id = st.allocate_host_logical_id();
                st.geom_version++;
                child_pg.logical_id[nsidx] = new_id;
                child_pg.generation[nsidx] = std::max(1u, child_pg.generation[nsidx] + 1u);
                child_pg.segment_id[nsidx] = seg;
                child_pg.geom_version[nsidx] = st.geom_version;
                child_pg.remap_target_id[nsidx] = 0;
                child_pg.status[nsidx] = static_cast<uint8_t>(NodeStatusV2::ACTIVE);
                child_pg.has_ctx[nsidx] = parent_pg.has_ctx[ps];
                child_pg.local_dim[nsidx] = parent_pg.local_dim[ps];
                child_pg.dim_group_count[nsidx] = 1;
                child_pg.active_count++;

                std::memcpy(child_pg.w_x[nsidx], parent_pg.w_x[ps], sizeof(float) * D_OBS_V2);
                std::memcpy(child_pg.w_c[nsidx], parent_pg.w_c[ps], sizeof(float) * D_CTX_V2);
                std::memcpy(child_pg.subspace[nsidx], parent_pg.subspace[ps], sizeof(float) * D_LOCAL_TILE * D_OBS_V2);
                std::memcpy(child_pg.W_local[nsidx], parent_pg.W_local[ps], sizeof(float) * D_OUT_V2 * D_LOCAL_TILE);
                std::memcpy(child_pg.region_weights[nsidx], parent_pg.region_weights[ps], sizeof(float) * MAX_REGIONS_V2);

                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    const float zt = (detail::norm2_arr<DIM_TILE>(prop.z_target) > 1e-6f)
                                         ? prop.z_target[d]
                                         : parent_pg.embed[ps][d];
                    child_pg.embed[nsidx][d] = 0.70f * parent_pg.embed[ps][d] + 0.30f * zt +
                                               ((d & 1u) ? 0.08f : -0.08f);
                    parent_pg.embed[ps][d] -= ((d & 1u) ? 0.04f : -0.04f);
                }
                detail::normalize_arr<DIM_TILE>(child_pg.embed[nsidx]);
                detail::normalize_arr<DIM_TILE>(parent_pg.embed[ps]);

                std::memcpy(child_pg.y_proto[nsidx],
                            (detail::norm2_arr<D_OUT_V2>(prop.y_target) > 1e-6f) ? prop.y_target : parent_pg.y_alt[ps],
                            sizeof(float) * D_OUT_V2);
                detail::normalize_arr<D_OUT_V2>(child_pg.y_proto[nsidx]);
                parent_pg.alt_weight[ps] *= 0.25f;
                parent_pg.hit_count[ps] = std::max<uint64_t>(1ULL, parent_pg.hit_count[ps] / 2ULL);
                child_pg.hit_count[nsidx] = parent_pg.hit_count[ps];
                child_pg.maturity[nsidx] = 0.5f * parent_pg.maturity[ps];
                child_pg.first_hit_time[nsidx] = st.native_time;
                child_pg.last_hit_time[nsidx] = st.native_time;
                child_pg.out_edge_count[nsidx] = 0;
                child_pg.out_edge_head[nsidx] = 0;
                child_pg.lsh_bucket[nsidx] = 0xFFu;

                if (DimGroupPage* dg = detail::find_dim_group_mut(st, npidx, 0)) {
                    std::memcpy(dg->coords[nsidx], child_pg.embed[nsidx], sizeof(float) * DIM_TILE);
                    for (uint32_t d = 0; d < DIM_TILE; ++d) dg->diag_precision[nsidx][d] = 1.0f;
                }
                if (DimGroupPage* pdg = detail::find_dim_group_mut(st, ph.page_idx, 0)) {
                    std::memcpy(pdg->coords[ps], parent_pg.embed[ps], sizeof(float) * DIM_TILE);
                }

                st.node_id_map.insert(Handle64{new_id, npidx, nsidx, child_pg.generation[nsidx], 0u});
                if (seg < MAX_SEGMENTS_V2) {
                    PhysicalSegmentV2& pseg = st.segments[seg];
                    pseg.active_node_count++;
                    detail::lsh_oja_update_planes(pseg, child_pg.embed[nsidx], 0.01f);
                    detail::lsh_insert_node(st, seg, ph.page_idx, ps);
                    detail::lsh_insert_node(st, seg, npidx, nsidx);
                }
                st.stats.splits++;
                st.stats.morpho_proposals_committed++;
                break;
            }

            case MORPHO_MERGE_EQUIV: {
                if (freeze & FREEZE_MORPHO_TOPO) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                Handle64 sh{}, mh{};
                if (!st.resolve_node_handle(prop.primary_node_id, sh, true) ||
                    !st.resolve_node_handle(prop.secondary_node_id, mh, true)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                NodePage& spg = st.node_pages[sh.page_idx];
                NodePage& mpg = st.node_pages[mh.page_idx];
                const uint32_t ss = sh.slot_idx;
                const uint32_t ms = mh.slot_idx;
                const uint64_t survivor_id = spg.logical_id[ss];
                const uint64_t merged_id = mpg.logical_id[ms];

                if (survivor_id == merged_id ||
                    spg.status[ss] == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION) ||
                    mpg.status[ms] == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }

                const float w_s = static_cast<float>(std::max<uint64_t>(1ULL, spg.hit_count[ss]));
                const float w_m = static_cast<float>(std::max<uint64_t>(1ULL, mpg.hit_count[ms]));
                const float inv_tot = 1.0f / (w_s + w_m);
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    spg.embed[ss][d] = (w_s * spg.embed[ss][d] + w_m * mpg.embed[ms][d]) * inv_tot;
                }
                detail::normalize_arr<DIM_TILE>(spg.embed[ss]);
                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                    spg.y_proto[ss][o] = (w_s * spg.y_proto[ss][o] + w_m * mpg.y_proto[ms][o]) * inv_tot;
                }
                detail::normalize_arr<D_OUT_V2>(spg.y_proto[ss]);
                spg.hit_count[ss] += mpg.hit_count[ms];
                spg.maturity[ss] = std::max(spg.maturity[ss], mpg.maturity[ms]);

                const uint32_t from_ver = mpg.geom_version[ms];
                st.geom_version++;
                mpg.status[ms] = static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE);
                mpg.remap_target_id[ms] = survivor_id;
                mpg.geom_version[ms] = st.geom_version;
                mpg.generation[ms]++;
                st.node_id_map.insert(Handle64{merged_id, mh.page_idx, ms, mpg.generation[ms], 0u});

                st.remaps.push_back(NodeRemapRecord{
                    merged_id, survivor_id, from_ver, st.geom_version, st.native_time
                });

                // Rewire directed EdgePages while STRICTLY preserving A->B vs B->A!
                const uint32_t surv_seg = spg.segment_id[ss];
                for (uint32_t ep_idx = 0; ep_idx < static_cast<uint32_t>(st.edge_pages.size()); ++ep_idx) {
                    EdgePage& ep = st.edge_pages[ep_idx];
                    bool moved_src_to_surv = false;
                    for (uint32_t es = 0; es < EDGE_PAGE_CAP; ++es) {
                        if (!ep.active[es]) continue;
                        if (ep.src_node_id[es] == merged_id) {
                            ep.src_node_id[es] = survivor_id;
                            ep.src_segment_id[es] = surv_seg;
                            moved_src_to_surv = true;
                            if (ep.dst_node_id[es] != survivor_id) {
                                detail::register_node_out_edge(st, sh.page_idx, ss, ep.logical_id[es]);
                            }
                        }
                        if (ep.dst_node_id[es] == merged_id) {
                            ep.dst_node_id[es] = survivor_id;
                            ep.dst_segment_id[es] = surv_seg;
                        }
                        if (ep.src_node_id[es] == ep.dst_node_id[es]) {
                            ep.active[es] = 0;
                        }
                    }
                    if (moved_src_to_surv && surv_seg < MAX_SEGMENTS_V2) {
                        auto& vec = st.seg_edge_pages[surv_seg];
                        if (std::find(vec.begin(), vec.end(), ep_idx) == vec.end()) {
                            vec.push_back(ep_idx);
                        }
                    }
                }

                detail::refresh_segment_centroid(st, spg.segment_id[ss]);
                if (mpg.segment_id[ms] != spg.segment_id[ss]) {
                    detail::refresh_segment_centroid(st, mpg.segment_id[ms]);
                }
                st.stats.merges++;
                st.stats.morpho_proposals_committed++;
                break;
            }

            case MORPHO_EXPAND_DIM: {
                if (freeze & FREEZE_DIM_EXPANSION) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                Handle64 nh{};
                if (!st.resolve_node_handle(prop.primary_node_id, nh, true)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                NodePage& np = st.node_pages[nh.page_idx];
                const uint32_t s = nh.slot_idx;
                if (np.local_dim[s] < D_LOCAL_TILE) {
                    np.local_dim[s]++;
                    st.stats.dim_expansions++;
                    st.stats.morpho_proposals_committed++;
                } else if (st.dim_group_pages.size() < st.budget.max_dim_group_pages) {
                    // Allocate a new 16D DimGroupPage for this NodePage
                    uint32_t max_gid = 0;
                    bool exists = false;
                    for (const auto& dg : st.dim_group_pages) {
                        if (dg.node_page_idx == nh.page_idx) {
                            max_gid = std::max(max_gid, dg.group_id);
                            exists = true;
                        }
                    }
                    DimGroupPage new_dg{};
                    new_dg.group_id = exists ? (max_gid + 1u) : 1u;
                    new_dg.node_page_idx = nh.page_idx;
                    st.geom_version++;
                    new_dg.geom_version = st.geom_version;
                    new_dg.active_dims = DIM_TILE;
                    for (uint32_t ns = 0; ns < NODE_PAGE_CAP; ++ns) {
                        for (uint32_t d = 0; d < DIM_TILE; ++d) {
                            new_dg.diag_precision[ns][d] = 1.0f;
                        }
                    }
                    std::memcpy(new_dg.coords[s], prop.z_target, sizeof(float) * DIM_TILE);
                    detail::normalize_arr<DIM_TILE>(new_dg.coords[s]);
                    st.dim_group_pages.push_back(new_dg);
                    np.dim_group_count[s]++;
                    st.stats.dim_expansions++;
                    st.stats.morpho_proposals_committed++;
                } else {
                    st.stats.morpho_proposals_dropped++;
                }
                break;
            }

            case MORPHO_DORMANT_PRUNE: {
                if (freeze & FREEZE_MORPHO_TOPO) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                Handle64 nh{};
                if (!st.resolve_node_handle(prop.primary_node_id, nh, true)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                NodePage& np = st.node_pages[nh.page_idx];
                const uint32_t s = nh.slot_idx;
                if (np.status[s] == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION) ||
                    (nh.flags & HFLAG_PINNED_EXCEPTION)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                // Reversible dormancy with incremented generation (invalidates stale Handle64s!)
                const uint32_t dseg = np.segment_id[s];
                detail::lsh_remove_node(st, dseg, nh.page_idx, s);
                np.status[s] = static_cast<uint8_t>(NodeStatusV2::DORMANT);
                np.generation[s]++;
                st.node_id_map.insert(Handle64{
                    np.logical_id[s], nh.page_idx, s, np.generation[s], nh.flags
                });
                if (dseg < MAX_SEGMENTS_V2 && st.segments[dseg].active_node_count > 0) {
                    st.segments[dseg].active_node_count--;
                }
                st.stats.prunes++;
                st.stats.morpho_proposals_committed++;
                break;
            }

            case MORPHO_PIN_EXCEPTION: {
                if (freeze & FREEZE_MORPHO_TOPO) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                Handle64 nh{};
                if (st.resolve_node_handle(prop.primary_node_id, nh, true)) {
                    NodePage& np = st.node_pages[nh.page_idx];
                    np.status[nh.slot_idx] = static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION);
                    st.node_id_map.insert(Handle64{
                        np.logical_id[nh.slot_idx],
                        nh.page_idx,
                        nh.slot_idx,
                        np.generation[nh.slot_idx],
                        nh.flags | HFLAG_PINNED_EXCEPTION
                    });
                }
                if (prop.trigger_act_id != 0) {
                    Handle64 ah{};
                    if (st.resolve_act_handle(prop.trigger_act_id, ah)) {
                        st.act_pages[ah.page_idx].flags[ah.slot_idx] |= ACT_FLAG_PINNED_EXC;
                        st.act_id_map.insert(Handle64{
                            prop.trigger_act_id,
                            ah.page_idx,
                            ah.slot_idx,
                            ah.generation,
                            ah.flags | HFLAG_PINNED_EXCEPTION
                        });
                    }
                }
                st.stats.morpho_proposals_committed++;
                break;
            }

            case MORPHO_SPAWN_EDGE: {
                if (freeze & FREEZE_EDGES) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                if (prop.primary_node_id == 0 || prop.secondary_node_id == 0 ||
                    prop.primary_node_id == prop.secondary_node_id) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                Handle64 sh{}, dh{};
                if (!st.resolve_node_handle(prop.primary_node_id, sh, true) ||
                    !st.resolve_node_handle(prop.secondary_node_id, dh, true)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                const uint64_t src_id = st.node_pages[sh.page_idx].logical_id[sh.slot_idx];
                const uint64_t dst_id = st.node_pages[dh.page_idx].logical_id[dh.slot_idx];
                const uint32_t src_seg = st.node_pages[sh.page_idx].segment_id[sh.slot_idx];
                const uint32_t dst_seg = st.node_pages[dh.page_idx].segment_id[dh.slot_idx];

                bool is_speculative = false;
                if (prop.trigger_act_id != 0) {
                    Handle64 tah{};
                    if (st.resolve_act_handle(prop.trigger_act_id, tah)) {
                        const ActivationPage& tap = st.act_pages[tah.page_idx];
                        const uint8_t prov = tap.provenance[tah.slot_idx];
                        is_speculative = (tap.is_imagined_page != 0) ||
                                         (prov == static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE)) ||
                                         (prov == static_cast<uint8_t>(ProvenanceV2::WEAK_SPECULATIVE));
                    }
                }

                Handle64 existing{};
                if (detail::find_directed_edge(st, src_id, dst_id, src_seg, existing)) {
                    EdgePage& ep = st.edge_pages[existing.page_idx];
                    ep.weight[existing.slot_idx] = sc_clampf(ep.weight[existing.slot_idx] + 0.15f, 0.05f, 2.0f);
                    ep.usage_ema[existing.slot_idx] = 0.9f * ep.usage_ema[existing.slot_idx] + 0.1f;
                    if (!is_speculative &&
                        ep.kind[existing.slot_idx] == static_cast<uint8_t>(EdgeKindV2::SPECULATIVE_HYPOTHESIS)) {
                        ep.kind[existing.slot_idx] = (src_seg == dst_seg)
                                                         ? static_cast<uint8_t>(EdgeKindV2::DIRECTED_TRANSITION)
                                                         : static_cast<uint8_t>(EdgeKindV2::CROSS_SEGMENT_SPARSE);
                    }
                    st.stats.morpho_proposals_committed++;
                    break;
                }

                uint32_t epidx = INVALID_U32, esidx = INVALID_U32;
                if (!detail::alloc_edge_slot(st, src_seg, epidx, esidx)) {
                    st.stats.morpho_proposals_dropped++;
                    break;
                }
                EdgePage& ep = st.edge_pages[epidx];
                const uint64_t eid = st.allocate_host_logical_id();
                ep.logical_id[esidx] = eid;
                ep.generation[esidx] = std::max(1u, ep.generation[esidx] + 1u);
                ep.src_node_id[esidx] = src_id;
                ep.dst_node_id[esidx] = dst_id;
                ep.src_segment_id[esidx] = src_seg;
                ep.dst_segment_id[esidx] = dst_seg;
                ep.active[esidx] = 1;
                if (is_speculative) {
                    ep.kind[esidx] = static_cast<uint8_t>(EdgeKindV2::SPECULATIVE_HYPOTHESIS);
                } else {
                    ep.kind[esidx] = (src_seg == dst_seg)
                                         ? static_cast<uint8_t>(EdgeKindV2::DIRECTED_TRANSITION)
                                         : static_cast<uint8_t>(EdgeKindV2::CROSS_SEGMENT_SPARSE);
                }
                ep.weight[esidx] = sc_clampf(0.35f + 0.25f * prop.score, 0.1f, 1.5f);
                ep.eligibility[esidx] = 0.5f;
                ep.usage_ema[esidx] = 0.25f;
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    ep.delta_z[esidx][d] = st.node_pages[dh.page_idx].embed[dh.slot_idx][d] -
                                           st.node_pages[sh.page_idx].embed[sh.slot_idx][d];
                }
                ep.age[esidx] = 0;
                ep.active_count++;
                st.edge_id_map.insert(Handle64{eid, epidx, esidx, ep.generation[esidx], 0u});
                detail::register_node_out_edge(st, sh.page_idx, sh.slot_idx, eid);
                st.stats.morpho_proposals_committed++;
                break;
            }

            default:
                break;
        }
    }

    // Shadow maturation check across active segment nodes touched by proposals
    for (uint32_t pidx = 0; pidx < static_cast<uint32_t>(st.node_pages.size()); ++pidx) {
        NodePage& np = st.node_pages[pidx];
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] == static_cast<uint8_t>(NodeStatusV2::TENTATIVE_SHADOW) &&
                np.hit_count[s] >= 3ULL && np.err_ema[s] < 0.38f) {
                np.status[s] = static_cast<uint8_t>(NodeStatusV2::ACTIVE);
                np.maturity[s] = std::max(np.maturity[s], 0.5f);
            }
        }
    }
}

// ============================================================================
// CPU REFERENCE BACKEND (Exact same WorkBatchHeader / WorkItem / SoA contract)
// ============================================================================
class CpuContinuumBackend final : public IContinuumBackend {
public:
    CpuContinuumBackend()
        : placement_(BackendPlacementTable::for_backend(BackendKind::CPU_REF)) {}

    BackendKind kind() const override { return BackendKind::CPU_REF; }
    const BackendPlacementTable& placement_table() const override { return placement_; }
    const EquivalenceContract& equivalence_contract() const override { return contract_; }

    void bind_state(ContinuumV2State* state) override { state_ = state; }

    void sync_host_to_device() override {
        // CPU_REF operates directly on canonical host SoA memory; ensure locality indices exist.
        if (state_ != nullptr) {
            detail::rebuild_missing_locality_indices(*state_);
        }
    }

    void sync_device_to_host() override {
        // CPU_REF operates directly on canonical host SoA memory.
    }

    std::vector<WorkBatchHeader> compact_and_schedule_batches(uint32_t max_batches = 0) override {
        std::vector<WorkBatchHeader> headers;
        if (state_ == nullptr) return headers;
        ContinuumV2State& st = *state_;

        st.compacted_batch_items.clear();
        if (st.frontier.empty()) return headers;

        std::vector<WorkItem> due;
        std::vector<WorkItem> deferred;
        due.reserve(st.frontier.size());
        deferred.reserve(st.frontier.size());

        for (const WorkItem& it : st.frontier) {
            if (it.op_type == OP_NONE || it.op_type >= OP_COUNT) continue;
            if (it.expire_time > 0.0 && it.expire_time < st.native_time) {
                st.stats.frontier_expired++;
                continue;
            }
            if (it.expected_traj_gen != 0 && it.traj_logical_id != 0) {
                Handle64 th{};
                if (!st.resolve_traj_handle(it.traj_logical_id, th) ||
                    st.traj_pages[th.page_idx].generation[th.slot_idx] != it.expected_traj_gen) {
                    st.stats.frontier_expired++;
                    continue;
                }
            }
            // Explicit causal dependency gate: defer until dep_act_id has completed dep_stage_required
            if (it.dep_act_id != 0 && it.dep_stage_required != 0) {
                Handle64 dep_ah{};
                if (!st.resolve_act_handle(it.dep_act_id, dep_ah) ||
                    (st.act_pages[dep_ah.page_idx].stage_completed_mask[dep_ah.slot_idx] & it.dep_stage_required) !=
                        it.dep_stage_required) {
                    deferred.push_back(it);
                    continue;
                }
            }
            if (it.ready_time <= st.native_time) {
                due.push_back(it);
            } else {
                deferred.push_back(it);
            }
        }
        st.frontier.swap(deferred);
        if (due.empty()) return headers;

        // Canonical deterministic grouping: stage_phase, (op_type, dim_group_id),
        // protected rare lane first, higher priority, earlier ready_time, logical IDs.
        std::sort(due.begin(), due.end(), [](const WorkItem& a, const WorkItem& b) {
            if (a.stage_phase != b.stage_phase) return a.stage_phase < b.stage_phase;
            if (a.op_type != b.op_type) return a.op_type < b.op_type;
            if (a.dim_group_id != b.dim_group_id) return a.dim_group_id < b.dim_group_id;
            if (a.is_rare_protected != b.is_rare_protected) return a.is_rare_protected > b.is_rare_protected;
            if (a.priority != b.priority) return a.priority > b.priority;
            if (a.ready_time != b.ready_time) return a.ready_time < b.ready_time;
            if (a.dep_act_id != b.dep_act_id) return a.dep_act_id < b.dep_act_id;
            if (a.act_logical_id != b.act_logical_id) return a.act_logical_id < b.act_logical_id;
            return a.traj_logical_id < b.traj_logical_id;
        });

        st.compacted_batch_items = due;
        const uint32_t total = static_cast<uint32_t>(st.compacted_batch_items.size());
        uint32_t pos = 0;
        while (pos < total) {
            if (max_batches > 0 && headers.size() >= max_batches) {
                // Re-defer unscheduled due items cleanly (no silent drop!)
                for (uint32_t rem = pos; rem < total; ++rem) {
                    st.frontier.push_back(st.compacted_batch_items[rem]);
                }
                st.compacted_batch_items.resize(pos);
                break;
            }
            const uint16_t op = st.compacted_batch_items[pos].op_type;
            const uint16_t dg = st.compacted_batch_items[pos].dim_group_id;
            const uint32_t ph = st.compacted_batch_items[pos].stage_phase;
            uint32_t end = pos + 1u;
            uint32_t rare_cnt = st.compacted_batch_items[pos].is_rare_protected ? 1u : 0u;
            while (end < total &&
                   st.compacted_batch_items[end].op_type == op &&
                   st.compacted_batch_items[end].dim_group_id == dg &&
                   st.compacted_batch_items[end].stage_phase == ph) {
                if (st.compacted_batch_items[end].is_rare_protected) rare_cnt++;
                end++;
            }
            WorkBatchHeader hdr{};
            hdr.op_type = op;
            hdr.dim_group_id = dg;
            hdr.stage_phase = ph;
            hdr.item_offset = pos;
            hdr.item_count = end - pos; // Supports batch_size == 1!
            hdr.rare_lane_count = rare_cnt;
            hdr.batch_native_time = st.native_time;
            headers.push_back(hdr);
            pos = end;
        }
        return headers;
    }

    void execute_batch(const WorkBatchHeader& batch) override {
        if (state_ == nullptr || batch.item_count == 0) return;
        ContinuumV2State& st = *state_;
        if (batch.item_offset + batch.item_count > st.compacted_batch_items.size()) return;

        for (uint32_t i = 0; i < batch.item_count; ++i) {
            const WorkItem& item = st.compacted_batch_items[batch.item_offset + i];
            if (item.region_id < MAX_REGIONS_V2) {
                st.regions[item.region_id].op_count++;
            }
            st.stats.total_ops_executed++;

            switch (static_cast<OpTypeV2>(batch.op_type)) {
                case OP_GEOM_PREDICT_RESOLVE:  exec_geom_predict_resolve(st, item); break;
                case OP_HIST_ATTN_DEREF:       exec_hist_attn_deref(st, item); break;
                case OP_FRONTIER_PROPAGATE:    exec_frontier_propagate(st, item); break;
                case OP_WEAK_FORK_EVAL:        exec_weak_fork_eval(st, item); break;
                case OP_RETRO_CAUSAL_TRAVERSE: exec_retro_causal_traverse(st, item); break;
                case OP_PLASTICITY_GEOM_UPD:   exec_plasticity_geom_upd(st, item); break;
                case OP_SEGMENT_MSG_DELIVER:   exec_segment_msg_deliver(st, item); break;
                case OP_QUIET_CONSOLIDATE:     exec_quiet_consolidate(st, item); break;
                default: break;
            }
        }
    }

    uint32_t execute_resident_chain(uint32_t max_waves, uint32_t max_batches_per_wave) override {
        if (state_ == nullptr || max_waves == 0) return 0;
        uint32_t total_executed = 0;
        for (uint32_t wave = 0; wave < max_waves; ++wave) {
            detail::queue_due_segment_messages(*state_);
            std::vector<WorkBatchHeader> batches = compact_and_schedule_batches(max_batches_per_wave);
            if (batches.empty()) break;
            for (const WorkBatchHeader& hdr : batches) {
                execute_batch(hdr);
                state_->stats.batches_dispatched++;
                total_executed++;
            }
            commit_deltas_resident();
        }
        return total_executed;
    }

    bool query_next_ready_time(double& out_next_time) const override {
        if (state_ == nullptr) return false;
        bool found = false;
        double best = 0.0;
        for (const auto& it : state_->frontier) {
            if (it.op_type == OP_NONE) continue;
            if (it.expire_time > 0.0 && it.expire_time < it.ready_time) continue;
            if (!found || it.ready_time < best) {
                best = it.ready_time;
                found = true;
            }
        }
        for (const auto& msg : state_->seg_messages) {
            if (msg.valid == 1) {
                if (!found || msg.delivery_time < best) {
                    best = msg.delivery_time;
                    found = true;
                }
            }
        }
        if (found) out_next_time = best;
        return found;
    }

    IngressResult ingest_event_to_device(
        const SensoryIngressPacket& pkt,
        const WorkItem* new_items,
        uint32_t new_count) override
    {
        IngressResult res{};
        if (state_ == nullptr) return res;
        ContinuumV2State& st = *state_;
        if (pkt.native_time > st.native_time) {
            st.native_time = pkt.native_time;
        }

        auto init_readout_slot = [&](uint64_t corr_id, uint64_t act_id, uint64_t traj_id) {
            if (corr_id == 0) return;
            uint32_t slot = READOUT_TABLE_CAP;
            for (uint32_t i = 0; i < READOUT_TABLE_CAP; ++i) {
                if (st.readouts[i].status != READOUT_EMPTY &&
                    st.readouts[i].event_correlation_id == corr_id) {
                    slot = i;
                    break;
                }
            }
            if (slot == READOUT_TABLE_CAP) {
                for (uint32_t i = 0; i < READOUT_TABLE_CAP; ++i) {
                    if (st.readouts[i].status == READOUT_EMPTY) {
                        slot = i;
                        break;
                    }
                }
            }
            if (slot == READOUT_TABLE_CAP) {
                for (uint32_t i = 0; i < READOUT_TABLE_CAP; ++i) {
                    if (st.readouts[i].status == READOUT_READY) {
                        slot = i;
                        break;
                    }
                }
            }
            if (slot == READOUT_TABLE_CAP) {
                slot = static_cast<uint32_t>(corr_id % READOUT_TABLE_CAP);
            }
            BimodalReadout ro{};
            ro.event_correlation_id = corr_id;
            ro.act_logical_id = act_id;
            ro.traj_logical_id = traj_id;
            ro.completed_stage = STAGE_INGESTED;
            ro.status = READOUT_PENDING;
            ro.has_horizon2 = 0;
            ro.grounding_accepted = 0;
            st.readouts[slot] = ro;
        };

        if (pkt.has_input != 0) {
            if (pkt.pred_act_id == 0) {
                // Direct native ingress path
                float z_in[DIM_TILE]{};
                sc_canon_project_obs_to_z(pkt.x_obs, pkt.c_obs, pkt.has_ctx, z_in);

                const uint32_t n_seg = std::min<uint32_t>(st.active_segment_count, MAX_SEGMENTS_V2);
                uint32_t best_seg = 0;
                float best_seg_aff = -1.0f;
                for (uint32_t s = 0; s < n_seg; ++s) {
                    const float aff = sc_geom_affinity(
                        z_in, st.segments[s].centroid_geom, nullptr, st.cfg.spatial_sigma);
                    if (aff > best_seg_aff) {
                        best_seg_aff = aff;
                        best_seg = s;
                    }
                }

                detail::NeighborMatch top1[1]{};
                float min_d = 1e9f;
                uint32_t fcnt = detail::find_topk_local_nodes(
                    st, best_seg, 0u, z_in, 1u, top1, min_d);
                if (fcnt == 0) {
                    // Fallback active-node scan if local+neighbor segments have no active nodes yet
                    for (uint32_t p = 0; p < static_cast<uint32_t>(st.node_pages.size()); ++p) {
                        const NodePage& np = st.node_pages[p];
                        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                            const uint8_t nst = np.status[s];
                            if (nst == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
                                nst == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
                                nst == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
                                continue;
                            }
                            const float d2 = sc_canon_multigroup_dist2(z_in, np.embed[s], nullptr, nullptr, nullptr, 0u);
                            const float dist = std::sqrt(std::max(0.0f, d2));
                            if (dist < min_d) {
                                min_d = dist;
                                top1[0] = detail::NeighborMatch{np.logical_id[s], p, s, dist, 0.0f};
                                fcnt = 1u;
                            }
                        }
                    }
                }
                const bool node_matched = (fcnt > 0 && min_d <= st.cfg.geom_unrepresented_thresh);
                const uint64_t best_node_id = node_matched ? top1[0].node_id : 0ULL;

                uint32_t best_reg = best_seg % std::max(1u, st.active_region_count);
                if (fcnt > 0) {
                    const NodePage& np = st.node_pages[top1[0].page_idx];
                    float best_rw = -1.0f;
                    for (uint32_t r = 0; r < std::min<uint32_t>(st.active_region_count, MAX_REGIONS_V2); ++r) {
                        if (np.region_weights[top1[0].slot_idx][r] > best_rw) {
                            best_rw = np.region_weights[top1[0].slot_idx][r];
                            best_reg = r;
                        }
                    }
                }

                // Native generation-safe trajectory select / create
                Handle64 th{};
                bool has_traj = false;
                if (pkt.target_traj_id != 0 && st.resolve_traj_handle(pkt.target_traj_id, th)) {
                    const uint8_t st_v = st.traj_pages[th.page_idx].status[th.slot_idx];
                    if (st_v == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) ||
                        st_v == static_cast<uint8_t>(TrajectoryStatusV2::INTERRUPTED)) {
                        has_traj = true;
                    }
                }
                if (!has_traj) {
                    float best_t_aff = 0.62f;
                    for (uint32_t p = 0; p < static_cast<uint32_t>(st.traj_pages.size()); ++p) {
                        const TrajectoryPage& tp = st.traj_pages[p];
                        for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
                            if (tp.logical_id[s] == 0) continue;
                            if (tp.status[s] != static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) continue;
                            if (tp.primary_segment_id[s] != best_seg) continue;
                            const float aff = sc_geom_affinity(
                                z_in, tp.z_head[s], nullptr, st.cfg.spatial_sigma);
                            if (aff > best_t_aff) {
                                best_t_aff = aff;
                                th = Handle64{tp.logical_id[s], p, s, tp.generation[s], 0u};
                                has_traj = true;
                            }
                        }
                    }
                }
                if (!has_traj) {
                    uint32_t tpidx = INVALID_U32, tsidx = INVALID_U32;
                    if (detail::alloc_traj_slot(st, tpidx, tsidx)) {
                        TrajectoryPage& tp = st.traj_pages[tpidx];
                        const uint64_t tid = st.allocate_host_logical_id();
                        tp.logical_id[tsidx] = tid;
                        tp.generation[tsidx] = std::max(1u, tp.generation[tsidx] + 1u);
                        tp.primary_region_id[tsidx] = best_reg;
                        tp.primary_segment_id[tsidx] = best_seg;
                        tp.status[tsidx] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
                        tp.max_horizon_budget[tsidx] = std::min<uint32_t>(4u, st.budget.max_horizon_cap);
                        tp.created_time[tsidx] = st.native_time;
                        tp.last_active_time[tsidx] = st.native_time;
                        tp.next_ready_time[tsidx] = st.native_time;
                        tp.prob_env[tsidx] = 0.5f;
                        tp.energy[tsidx] = 0.85f;
                        tp.priority[tsidx] = 0.60f;
                        tp.eligibility[tsidx] = 1.0f;
                        tp.cadence_scale[tsidx] = 1.0f;
                        tp.temporal_tau[tsidx] = st.regions[best_reg].temporal_decay_tau;
                        tp.depth_lambda[tsidx] = 6.0f;
                        tp.uncertainty[tsidx] = 0.45f;
                        std::memcpy(tp.z_head[tsidx], z_in, sizeof(float) * DIM_TILE);
                        std::memcpy(tp.mod_summary[tsidx], st.regions[best_reg].mod_local, sizeof(float) * D_MOD_V2);
                        tp.active_count++;
                        st.traj_id_map.insert(Handle64{tid, tpidx, tsidx, tp.generation[tsidx], 0u});
                        th = Handle64{tid, tpidx, tsidx, tp.generation[tsidx], 0u};
                        has_traj = true;
                        res.created_traj = 1;
                    }
                }

                // Allocate real first-class Activation with stage_completed_mask = STAGE_INGESTED
                uint32_t apidx = INVALID_U32, asidx = INVALID_U32;
                if (!detail::alloc_act_slot(st, 0, apidx, asidx)) {
                    return res;
                }

                ActivationPage& ap = st.act_pages[apidx];
                const uint64_t act_id = st.allocate_host_logical_id();
                uint64_t traj_id = 0;
                uint32_t traj_gen = 0;
                uint64_t prev_head = 0;
                uint32_t prev_depth = 0;
                if (has_traj) {
                    TrajectoryPage& tp = st.traj_pages[th.page_idx];
                    traj_id = tp.logical_id[th.slot_idx];
                    traj_gen = tp.generation[th.slot_idx];
                    prev_head = tp.head_act_id[th.slot_idx];
                    Handle64 pah{};
                    if (prev_head != 0 && st.resolve_act_handle(prev_head, pah)) {
                        prev_depth = st.act_pages[pah.page_idx].causal_depth[pah.slot_idx];
                    }
                }

                ap.logical_id[asidx] = act_id;
                ap.generation[asidx] = std::max(1u, ap.generation[asidx] + 1u);
                ap.stage_completed_mask[asidx] = STAGE_INGESTED;
                ap.traj_logical_id[asidx] = traj_id;
                ap.parent_act_id[asidx] = prev_head;
                ap.alt_parent_act_id[asidx] = 0;
                ap.causal_succ_count[asidx] = 0;
                ap.orig_node_logical_id[asidx] = best_node_id;
                ap.orig_geom_version[asidx] = st.geom_version;
                ap.segment_id[asidx] = best_seg;
                ap.law_version[asidx] = st.law_version;
                ap.causal_depth[asidx] = (prev_head != 0) ? (prev_depth + 1u) : 0u;
                ap.native_time[asidx] = st.native_time;
                ap.provenance[asidx] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
                ap.flags[asidx] = static_cast<uint8_t>(ACT_FLAG_HAS_IN | (pkt.has_ctx ? ACT_FLAG_HAS_CTX : 0u));
                ap.energy[asidx] = 0.85f;
                ap.phase_re[asidx] = st.regions[best_reg].phase_re;
                ap.phase_im[asidx] = st.regions[best_reg].phase_im;
                ap.prob_env[asidx] = 0.5f;
                ap.uncertainty[asidx] = 0.45f;
                ap.priority[asidx] = 0.60f;
                ap.consequence_mag[asidx] = 0.0f;
                ap.credit_weight[asidx] = 1.0f;
                std::memcpy(ap.z_geom[asidx], z_in, sizeof(float) * DIM_TILE);
                std::memset(ap.z_pred_next[asidx], 0, sizeof(float) * DIM_TILE);
                std::memcpy(ap.x_obs[asidx], pkt.x_obs, sizeof(float) * D_OBS_V2);
                std::memcpy(ap.c_obs[asidx], pkt.c_obs, sizeof(float) * D_CTX_V2);
                std::memcpy(ap.m_snap[asidx], st.regions[best_reg].mod_local, sizeof(float) * D_MOD_V2);
                std::memset(ap.y_outcome[asidx], 0, sizeof(float) * D_OUT_V2);
                if (has_traj) {
                    std::memcpy(ap.h_carry[asidx], st.traj_pages[th.page_idx].carried_ctx[th.slot_idx],
                                sizeof(float) * D_CARRY_V2);
                } else {
                    std::memset(ap.h_carry[asidx], 0, sizeof(float) * D_CARRY_V2);
                }
                if (node_matched) {
                    detail::node_local_predict(st.node_pages[top1[0].page_idx], top1[0].slot_idx,
                                               pkt.x_obs, ap.y_pred[asidx]);
                } else {
                    sc_canon_slow_manifold_eval(st.slow_manifold, pkt.x_obs, pkt.c_obs, ap.y_pred[asidx]);
                }
                ap.used_count++;
                st.act_id_map.insert(Handle64{act_id, apidx, asidx, ap.generation[asidx], 0u});

                detail::append_causal_succ(st, prev_head, act_id);

                if (node_matched) {
                    NodePage& np = st.node_pages[top1[0].page_idx];
                    np.hit_count[top1[0].slot_idx]++;
                    np.last_hit_time[top1[0].slot_idx] = st.native_time;
                    detail::push_node_hist_ref(
                        st, top1[0].page_idx, top1[0].slot_idx,
                        act_id, traj_id, apidx, asidx, ap.generation[asidx], st.native_time);
                }

                if (has_traj) {
                    TrajectoryPage& tp = st.traj_pages[th.page_idx];
                    if (tp.root_act_id[th.slot_idx] == 0) tp.root_act_id[th.slot_idx] = act_id;
                    tp.head_act_id[th.slot_idx] = act_id;
                    tp.length[th.slot_idx]++;
                    tp.status[th.slot_idx] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
                    tp.last_active_time[th.slot_idx] = st.native_time;
                    for (uint32_t d = 0; d < DIM_TILE; ++d) {
                        tp.z_vel[th.slot_idx][d] = 0.65f * tp.z_vel[th.slot_idx][d] + 0.35f * (z_in[d] - tp.z_head[th.slot_idx][d]);
                        tp.z_head[th.slot_idx][d] = z_in[d];
                    }
                }

                // Register PendingPrediction (uncommitted until OP_HIST_ATTN_DEREF completes)
                PendingPrediction pp{};
                pp.valid = 1;
                pp.consumed = 0;
                pp.is_same_event = 0;
                pp.provenance = static_cast<uint8_t>(ProvenanceV2::INFERRED);
                pp.pred_committed = 0;
                pp.learning_pending = 0;
                pp.event_correlation_id = pkt.event_correlation_id;
                pp.pred_act_id = act_id;
                pp.traj_id = traj_id;
                pp.target_node_id = best_node_id;
                pp.created_time = st.native_time;
                pp.expected_time = st.native_time + 1.0;
                pp.accept_window = 2.5;
                pp.horizon_step = 1;
                pp.prob_env = 0.5f;
                pp.uncertainty = 0.45f;
                std::memcpy(pp.z_pred, z_in, sizeof(float) * DIM_TILE);
                std::memcpy(pp.y_pred, ap.y_pred[asidx], sizeof(float) * D_OUT_V2);
                std::memcpy(pp.c_ctx, pkt.c_obs, sizeof(float) * D_CTX_V2);

                bool pp_placed = false;
                for (auto& slot : st.pending_preds) {
                    if (!slot.valid) {
                        slot = pp;
                        pp_placed = true;
                        break;
                    }
                }
                if (!pp_placed && st.pending_preds.size() < st.budget.max_pending_preds) {
                    st.pending_preds.push_back(pp);
                    pp_placed = true;
                } else if (!pp_placed && !st.pending_preds.empty()) {
                    size_t oldest = 0;
                    for (size_t i = 1; i < st.pending_preds.size(); ++i) {
                        if (st.pending_preds[i].expected_time < st.pending_preds[oldest].expected_time) {
                            oldest = i;
                        }
                    }
                    st.pending_preds[oldest] = pp;
                    pp_placed = true;
                }
                res.pending_pred_registered = pp_placed ? 1 : 0;

                init_readout_slot(pkt.event_correlation_id, act_id, traj_id);

                const float nov = sc_clampf(min_d, 0.0f, 1.5f);
                const uint8_t rare_flag = (nov > st.cfg.geom_unrepresented_thresh) ? 1 : 0;

                WorkItem w_geom{};
                w_geom.op_type = OP_GEOM_PREDICT_RESOLVE;
                w_geom.dim_group_id = 0;
                w_geom.segment_id = best_seg;
                w_geom.region_id = best_reg;
                w_geom.traj_logical_id = traj_id;
                w_geom.act_logical_id = act_id;
                w_geom.node_logical_id = best_node_id;
                w_geom.dep_act_id = act_id;
                w_geom.dep_stage_required = STAGE_INGESTED;
                w_geom.expected_traj_gen = traj_gen;
                w_geom.stage_phase = 0;
                w_geom.event_correlation_id = pkt.event_correlation_id;
                w_geom.ready_time = st.native_time;
                w_geom.expire_time = st.native_time + 20.0;
                w_geom.priority = sc_clampf(0.65f + 0.20f * nov, 0.2f, 1.0f);
                w_geom.prob_env = 0.5f;
                w_geom.is_rare_protected = rare_flag;
                w_geom.flags = WFLAG_RESOLVE_HEAD;
                detail::enqueue_work_item(st, w_geom);

                for (uint32_t i = 0; i < new_count; ++i) {
                    detail::enqueue_work_item(st, new_items[i]);
                }

                res.act_logical_id = act_id;
                res.traj_logical_id = traj_id;
                res.node_logical_id = best_node_id;
                res.accepted = 1;
                return res;
            } else {
                // Pre-allocated CPU path: mark STAGE_INGESTED, init readout, enqueue supplied work
                Handle64 ah{};
                if (st.resolve_act_handle(pkt.pred_act_id, ah)) {
                    st.act_pages[ah.page_idx].stage_completed_mask[ah.slot_idx] |= STAGE_INGESTED;
                }
                init_readout_slot(pkt.event_correlation_id, pkt.pred_act_id, pkt.target_traj_id);
                for (uint32_t i = 0; i < new_count; ++i) {
                    detail::enqueue_work_item(st, new_items[i]);
                }
                res.act_logical_id = pkt.pred_act_id;
                res.traj_logical_id = pkt.target_traj_id;
                res.node_logical_id = pkt.target_node_id;
                res.accepted = 1;
                res.pending_pred_registered = 1;
                return res;
            }
        }

        if (pkt.has_consequence != 0) {
            // Expire stale PendingPredictions first
            for (auto& pp : st.pending_preds) {
                if (pp.valid && !pp.consumed && (pkt.native_time - pp.expected_time) > pp.accept_window) {
                    pp.valid = 0;
                    st.stats.pending_preds_expired++;
                }
            }

            int best_idx = -1;
            double best_score = -1e18;
            for (int i = 0; i < static_cast<int>(st.pending_preds.size()); ++i) {
                const PendingPrediction& pp = st.pending_preds[static_cast<size_t>(i)];
                if (!sc_canon_pending_pred_matches(pp, pkt.event_correlation_id, pkt.target_traj_id, pkt.native_time)) {
                    continue;
                }
                double score = -std::fabs(pkt.native_time - pp.expected_time);
                if (pkt.event_correlation_id != 0 && pp.event_correlation_id == pkt.event_correlation_id) {
                    score += 1000.0;
                }
                if (pkt.target_traj_id != 0 && pp.traj_id == pkt.target_traj_id) {
                    score += 100.0;
                }
                if (score > best_score) {
                    best_score = score;
                    best_idx = i;
                }
            }
            if (best_idx < 0) {
                return res; // accepted = 0
            }

            PendingPrediction& pp = st.pending_preds[static_cast<size_t>(best_idx)];
            Handle64 ah{};
            if (!st.resolve_act_handle(pp.pred_act_id, ah)) {
                return res; // accepted = 0
            }
            ActivationPage& ap = st.act_pages[ah.page_idx];
            if (ap.is_imagined_page != 0) {
                return res;
            }
            const uint32_t s = ah.slot_idx;
            // Write-once immutability check: NEVER overwrite already-grounded activations!
            if ((ap.flags[s] & ACT_FLAG_GROUNDED) != 0u) {
                return res;
            }

            pp.consumed = 1;
            pp.learning_pending = 1;

            // Ground observed outcome WITHOUT modifying immutable m_snap!
            std::memcpy(ap.y_outcome[s], pkt.y_obs, sizeof(float) * D_OUT_V2);
            ap.consequence_mag[s] = pkt.consequence_mag;
            ap.provenance[s] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
            ap.flags[s] |= static_cast<uint8_t>(ACT_FLAG_HAS_OUT | ACT_FLAG_GROUNDED);
            ap.stage_completed_mask[s] |= STAGE_GROUNDED;
            st.act_id_map.insert(Handle64{
                ap.logical_id[s], ah.page_idx, s, ap.generation[s], ah.flags | HFLAG_OBSERVED_IMMUT
            });

            if (pkt.event_correlation_id != 0) {
                for (uint32_t i = 0; i < READOUT_TABLE_CAP; ++i) {
                    if (st.readouts[i].status != READOUT_EMPTY &&
                        st.readouts[i].event_correlation_id == pkt.event_correlation_id) {
                        st.readouts[i].grounding_accepted = 1;
                        st.readouts[i].completed_stage |= STAGE_GROUNDED;
                        break;
                    }
                }
            }

            const float zmag = st.mag_stats.zscore(pkt.consequence_mag);
            const uint8_t rare_flag = (zmag > 1.8f) ? 1 : 0;
            const uint64_t node_id = (pp.target_node_id != 0) ? pp.target_node_id : ap.orig_node_logical_id[s];
            uint32_t upd_reg = ap.segment_id[s] % std::max(1u, st.active_region_count);
            if (pp.traj_id != 0) {
                Handle64 tth{};
                if (st.resolve_traj_handle(pp.traj_id, tth)) {
                    const uint32_t tr = st.traj_pages[tth.page_idx].primary_region_id[tth.slot_idx];
                    if (tr < MAX_REGIONS_V2) upd_reg = tr;
                }
            }

            WorkItem upd{};
            upd.op_type = OP_PLASTICITY_GEOM_UPD;
            upd.dim_group_id = 0;
            upd.segment_id = ap.segment_id[s];
            upd.region_id = upd_reg;
            upd.traj_logical_id = pp.traj_id;
            upd.act_logical_id = pp.pred_act_id;
            upd.node_logical_id = node_id;
            upd.dep_act_id = pp.pred_act_id;
            upd.dep_stage_required = STAGE_GROUNDED;
            upd.stage_phase = 3;
            upd.event_correlation_id = pkt.event_correlation_id;
            upd.ready_time = st.native_time;
            upd.expire_time = st.native_time + 20.0;
            upd.priority = sc_clampf(0.55f + 0.15f * zmag, 0.2f, 1.0f);
            upd.prob_env = pp.prob_env;
            upd.is_rare_protected = rare_flag;
            upd.flags = WFLAG_PENDING_PRED_BOUND;
            detail::enqueue_work_item(st, upd);

            for (uint32_t i = 0; i < new_count; ++i) {
                detail::enqueue_work_item(st, new_items[i]);
            }

            res.act_logical_id = pp.pred_act_id;
            res.traj_logical_id = pp.traj_id;
            res.node_logical_id = node_id;
            res.bound_pred_act_id = pp.pred_act_id;
            res.accepted = 1;
            return res;
        }

        for (uint32_t i = 0; i < new_count; ++i) {
            detail::enqueue_work_item(st, new_items[i]);
        }
        res.accepted = (new_count > 0) ? 1 : 0;
        return res;
    }

    bool query_prediction_readout(uint64_t event_correlation_id, BimodalReadout& out_readout) const override {
        if (state_ == nullptr || event_correlation_id == 0) return false;
        for (uint32_t i = 0; i < READOUT_TABLE_CAP; ++i) {
            const BimodalReadout& ro = state_->readouts[i];
            if (ro.status != READOUT_EMPTY && ro.event_correlation_id == event_correlation_id) {
                out_readout = ro;
                return true;
            }
        }
        return false;
    }

    void commit_deltas() override {
        if (state_ == nullptr) return;
        ContinuumV2State& st = *state_;
        if (st.delta_records.empty()) return;

        if (st.cfg.deterministic_reduction != 0) {
            std::sort(st.delta_records.begin(), st.delta_records.end(),
                      [](const NodeDeltaRecord& a, const NodeDeltaRecord& b) {
                          if (a.node_logical_id != b.node_logical_id) {
                              return a.node_logical_id < b.node_logical_id;
                          }
                          return a.act_logical_id < b.act_logical_id;
                      });
        }

        for (const NodeDeltaRecord& dr : st.delta_records) {
            Handle64 nh{};
            if (!st.resolve_node_handle(dr.node_logical_id, nh, true)) continue;
            NodePage& np = st.node_pages[nh.page_idx];
            const uint32_t s = nh.slot_idx;

            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                np.embed[s][d] += dr.d_embed[d];
            }
            detail::normalize_arr<DIM_TILE>(np.embed[s]);
            if (DimGroupPage* dg = detail::find_dim_group_mut(st, nh.page_idx, 0)) {
                std::memcpy(dg->coords[s], np.embed[s], sizeof(float) * DIM_TILE);
            }

            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                np.y_proto[s][o] += dr.d_y_proto[o];
            }
            detail::normalize_arr<D_OUT_V2>(np.y_proto[s]);

            np.fatigue[s] = sc_clampf(np.fatigue[s] + dr.d_fatigue, 0.0f, 1.0f);
            np.meta_tag[s] = sc_clampf(np.meta_tag[s] + dr.d_meta_tag, 0.0f, 4.0f);
            np.err_ema[s] = 0.85f * np.err_ema[s] + 0.15f * dr.err_norm;
            np.maturity[s] = sc_clampf(np.maturity[s] + 0.02f, 0.0f, 1.0f);

            const uint32_t seg_id = np.segment_id[s];
            if (seg_id < MAX_SEGMENTS_V2) {
                detail::lsh_oja_update_planes(st.segments[seg_id], np.embed[s], 0.01f);
                detail::lsh_insert_node(st, seg_id, nh.page_idx, s);
            }
        }
        st.delta_records.clear();
    }

    void commit_deltas_resident() override {
        commit_deltas();
    }

    uint32_t commit_morpho_local_resident() override {
        if (state_ == nullptr) return 0u;
        ContinuumV2State& st = *state_;
        if (st.morpho_proposals.empty()) return 0u;

        std::vector<MorphoProposal> local_props;
        std::vector<MorphoProposal> overflow_props;
        local_props.reserve(st.morpho_proposals.size());
        for (const MorphoProposal& p : st.morpho_proposals) {
            if (p.kind == MORPHO_MERGE_EQUIV) {
                overflow_props.push_back(p);
            } else {
                local_props.push_back(p);
            }
        }
        st.morpho_proposals.swap(overflow_props);
        if (!local_props.empty()) {
            commit_morpho_proposals_host(st, local_props);
        }
        return static_cast<uint32_t>(st.morpho_proposals.size());
    }

    bool query_compact_summary(CompactSummaryV2& out_summary) const override {
        if (state_ == nullptr) return false;
        detail::build_compact_summary(*state_, out_summary);
        return true;
    }

    void apply_control_delta(const ControlDeltaPacket& delta) override {
        if (state_ == nullptr) return;
        detail::apply_control_delta_to_state(*state_, delta);
    }

    uint32_t execute_resident_quantum(
        uint32_t max_waves, bool auto_quiet, CompactSummaryV2* out_summary = nullptr) override
    {
        if (state_ == nullptr || max_waves == 0u) return 0u;
        ContinuumV2State& st = *state_;
        uint32_t executed = execute_resident_chain(max_waves, 16u);
        commit_deltas_resident();
        commit_morpho_local_resident();

        if (executed == 0u) {
            double nxt = 0.0;
            if (query_next_ready_time(nxt) && nxt > st.native_time) {
                st.native_time = nxt;
                executed = execute_resident_chain(max_waves, 16u);
                commit_deltas_resident();
                commit_morpho_local_resident();
            } else if (auto_quiet) {
                st.native_time += 1.0;
                WorkItem quiet{};
                quiet.op_type = OP_QUIET_CONSOLIDATE;
                quiet.dim_group_id = 0;
                quiet.segment_id = static_cast<uint32_t>(st.quiet_cursor % std::max(1u, st.active_segment_count));
                quiet.region_id = static_cast<uint32_t>(st.quiet_cursor % std::max(1u, st.active_region_count));
                quiet.ready_time = st.native_time;
                quiet.expire_time = st.native_time + 10.0;
                quiet.priority = 0.15f;
                quiet.prob_env = 0.5f;
                st.quiet_cursor++;
                executed = run_host_quiet_consolidate(quiet);
                commit_morpho_local_resident();
            }
        }
        if (out_summary != nullptr) {
            detail::build_compact_summary(st, *out_summary);
        }
        return executed;
    }

    uint32_t run_host_quiet_consolidate(const WorkItem& quiet_item) {
        if (state_ == nullptr) return 0;
        ContinuumV2State& st = *state_;
        st.compacted_batch_items.clear();
        st.compacted_batch_items.push_back(quiet_item);
        WorkBatchHeader hdr{};
        hdr.op_type = OP_QUIET_CONSOLIDATE;
        hdr.dim_group_id = quiet_item.dim_group_id;
        hdr.stage_phase = quiet_item.stage_phase;
        hdr.item_offset = 0;
        hdr.item_count = 1;
        hdr.rare_lane_count = quiet_item.is_rare_protected ? 1u : 0u;
        hdr.batch_native_time = st.native_time;
        execute_batch(hdr);
        st.stats.batches_dispatched++;
        return 1u;
    }

    std::vector<MorphoProposal> drain_proposals() override {
        std::vector<MorphoProposal> out;
        if (state_ == nullptr) return out;
        out.swap(state_->morpho_proposals);
        return out;
    }

    void commit_morpho_proposals(const std::vector<MorphoProposal>& proposals) {
        if (state_ == nullptr) return;
        commit_morpho_proposals_host(*state_, proposals);
    }

private:
    ContinuumV2State* state_ = nullptr;
    BackendPlacementTable placement_{};
    EquivalenceContract contract_{};
    std::unordered_map<uint64_t, double> weak_eval_time_{};

    // ------------------------------------------------------------------------
    // OP 1: OP_GEOM_PREDICT_RESOLVE (Seed A)
    // ------------------------------------------------------------------------
    void exec_geom_predict_resolve(ContinuumV2State& st, const WorkItem& item) {
        const uint32_t reg_id = (item.region_id < MAX_REGIONS_V2) ? item.region_id : 0u;
        const RegionV2& reg = st.regions[reg_id];

        float z_head[DIM_TILE]{};
        float z_vel[DIM_TILE]{};
        float carried[D_CARRY_V2]{};
        float mod_vec[D_MOD_V2]{};
        uint64_t src_node_id = item.node_logical_id;

        Handle64 th{};
        const bool has_traj = (item.traj_logical_id != 0) && st.resolve_traj_handle(item.traj_logical_id, th);
        Handle64 ah{};
        const bool has_act = (item.act_logical_id != 0) && st.resolve_act_handle(item.act_logical_id, ah);

        if (has_traj) {
            const TrajectoryPage& tp = st.traj_pages[th.page_idx];
            std::memcpy(z_head, tp.z_head[th.slot_idx], sizeof(float) * DIM_TILE);
            std::memcpy(z_vel, tp.z_vel[th.slot_idx], sizeof(float) * DIM_TILE);
            std::memcpy(carried, tp.carried_ctx[th.slot_idx], sizeof(float) * D_CARRY_V2);
            for (uint32_t m = 0; m < D_MOD_V2; ++m) {
                mod_vec[m] = 0.5f * (reg.mod_local[m] + tp.mod_summary[th.slot_idx][m]) * st.cfg.global_mod_override;
            }
        } else if (has_act) {
            const ActivationPage& ap = st.act_pages[ah.page_idx];
            std::memcpy(z_head, ap.z_geom[ah.slot_idx], sizeof(float) * DIM_TILE);
            std::memcpy(carried, ap.h_carry[ah.slot_idx], sizeof(float) * D_CARRY_V2);
            for (uint32_t m = 0; m < D_MOD_V2; ++m) {
                mod_vec[m] = 0.5f * (reg.mod_local[m] + ap.m_snap[ah.slot_idx][m]) * st.cfg.global_mod_override;
            }
        } else {
            for (uint32_t m = 0; m < D_MOD_V2; ++m) {
                mod_vec[m] = reg.mod_local[m] * st.cfg.global_mod_override;
            }
            if (item.segment_id < MAX_SEGMENTS_V2) {
                std::memcpy(z_head, st.segments[item.segment_id].centroid_geom, sizeof(float) * DIM_TILE);
            }
        }

        if (has_act) {
            const ActivationPage& ap = st.act_pages[ah.page_idx];
            if (src_node_id == 0) src_node_id = ap.orig_node_logical_id[ah.slot_idx];
            std::memcpy(z_head, ap.z_geom[ah.slot_idx], sizeof(float) * DIM_TILE);
        }

        // Incorporate learned directed Edge::delta_z when an outgoing edge exists
        const float* edge_dz = nullptr;
        float edge_w = 0.0f;
        Handle64 eh{};
        float edge_sc = 0.0f;
        if (detail::find_best_outgoing_edge(st, src_node_id, item.segment_id, z_vel, eh, edge_sc)) {
            const EdgePage& ep = st.edge_pages[eh.page_idx];
            edge_dz = ep.delta_z[eh.slot_idx];
            edge_w = ep.weight[eh.slot_idx];
        }

        float z_pred[DIM_TILE]{};
        sc_canon_predict_geometry_with_transition(
            z_head, z_vel, edge_dz, edge_w, carried, mod_vec,
            reg.law_mix, reg.phase_re, reg.phase_im, z_pred);

        if (has_act) {
            ActivationPage& ap = st.act_pages[ah.page_idx];
            std::memcpy(ap.z_pred_next[ah.slot_idx], z_pred, sizeof(float) * DIM_TILE);
            ap.stage_completed_mask[ah.slot_idx] |= STAGE_GEOM_DONE;
        }

        // Query extra DimGroupPage coords if source node has acquired dim_group_count > 1
        float z_extra_q[DIM_TILE]{};
        const float* z_extra_ptr = z_pred;
        Handle64 qnh{};
        if (src_node_id != 0 && st.resolve_node_handle(src_node_id, qnh, true)) {
            if (st.node_pages[qnh.page_idx].dim_group_count[qnh.slot_idx] > 1) {
                const uint32_t extra_gid = (item.dim_group_id == 0) ? 1u : 0u;
                if (const DimGroupPage* qdg = detail::find_dim_group_const(st, qnh.page_idx, extra_gid)) {
                    for (uint32_t d = 0; d < DIM_TILE; ++d) {
                        z_extra_q[d] = qdg->coords[qnh.slot_idx][d] + 0.35f * qdg->velocity[qnh.slot_idx][d];
                    }
                    detail::normalize_arr<DIM_TILE>(z_extra_q);
                    z_extra_ptr = z_extra_q;
                }
            }
        }

        // Match any open PendingPrediction for this activation
        for (auto& pp : st.pending_preds) {
            if (pp.valid && !pp.consumed && pp.pred_act_id == item.act_logical_id && item.act_logical_id != 0) {
                std::memcpy(pp.z_pred, z_pred, sizeof(float) * DIM_TILE);
                break;
            }
        }

        // Top-k soft resolution strictly within local + neighbor segments using sc_canon_multigroup_dist2
        detail::NeighborMatch topk[16]{};
        const uint32_t k = std::min<uint32_t>(std::max<uint32_t>(1u, st.cfg.k_spatial_neighbors), 16u);
        float min_dist = 1e9f;
        const uint32_t found = detail::find_topk_local_nodes(
            st, item.segment_id, item.dim_group_id, z_pred, k, topk, min_dist, z_extra_ptr);

        // Preserve unmatched geometry: NO forced nearest-node snapping when beyond geom_unrepresented_thresh!
        const bool matched = (found > 0 && min_dist <= st.cfg.geom_unrepresented_thresh);
        const uint64_t resolved_node_id = matched ? topk[0].node_id : 0ULL;

        if (matched && (item.flags & WFLAG_RESOLVE_HEAD)) {
            for (auto& pp : st.pending_preds) {
                if (pp.valid && !pp.consumed && pp.pred_act_id == item.act_logical_id && item.act_logical_id != 0) {
                    pp.target_node_id = resolved_node_id;
                    break;
                }
            }
        }

        const uint32_t freeze = detail::effective_freeze_for_region(st, reg_id);
        if (!matched && !(freeze & FREEZE_MORPHO_TOPO)) {
            MorphoProposal mp{};
            mp.kind = MORPHO_SPROUT_SHADOW;
            mp.dim_group_id = item.dim_group_id;
            mp.segment_id = item.segment_id;
            mp.region_id = reg_id;
            mp.primary_node_id = (found > 0) ? topk[0].node_id : 0ULL;
            mp.trigger_act_id = item.act_logical_id;
            mp.score = sc_clampf(min_dist - st.cfg.geom_unrepresented_thresh + 0.25f, 0.10f, 2.0f);
            std::memcpy(mp.z_target, z_pred, sizeof(float) * DIM_TILE);
            if (has_act) {
                const ActivationPage& ap = st.act_pages[ah.page_idx];
                mp.has_ctx = (ap.flags[ah.slot_idx] & ACT_FLAG_HAS_CTX) ? 1 : 0;
                std::memcpy(mp.x_proto, ap.x_obs[ah.slot_idx], sizeof(float) * D_OBS_V2);
                std::memcpy(mp.c_proto, ap.c_obs[ah.slot_idx], sizeof(float) * D_CTX_V2);
                std::memcpy(mp.y_target, ap.y_pred[ah.slot_idx], sizeof(float) * D_OUT_V2);
                mp.consequence_mag = ap.consequence_mag[ah.slot_idx];
            }
            detail::push_morpho_proposal(st, mp);
            st.stats.geom_gap_growth_triggers++;
        }

        // Enqueue dependent OP_HIST_ATTN_DEREF with dep_act_id, dep_stage_required=STAGE_GEOM_DONE & stage_phase=1
        bool already_queued = false;
        for (const auto& qit : st.frontier) {
            if (qit.op_type == OP_HIST_ATTN_DEREF &&
                qit.act_logical_id == item.act_logical_id &&
                qit.traj_logical_id == item.traj_logical_id) {
                already_queued = true;
                break;
            }
        }
        if (!already_queued) {
            WorkItem attn{};
            attn.op_type = OP_HIST_ATTN_DEREF;
            attn.dim_group_id = item.dim_group_id;
            attn.segment_id = item.segment_id;
            attn.region_id = reg_id;
            attn.traj_logical_id = item.traj_logical_id;
            attn.act_logical_id = item.act_logical_id;
            attn.node_logical_id = (resolved_node_id != 0) ? resolved_node_id : src_node_id;
            attn.dep_act_id = item.act_logical_id;
            attn.dep_stage_required = STAGE_GEOM_DONE;
            attn.expected_traj_gen = item.expected_traj_gen;
            attn.stage_phase = 1;
            attn.event_correlation_id = item.event_correlation_id;
            attn.ready_time = st.native_time;
            attn.expire_time = (item.expire_time > st.native_time) ? item.expire_time : (st.native_time + 20.0);
            attn.priority = sc_clampf(item.priority + 0.05f, 0.1f, 1.0f);
            attn.prob_env = item.prob_env;
            attn.is_rare_protected = item.is_rare_protected;
            attn.horizon_step = item.horizon_step;
            detail::enqueue_work_item(st, attn);
        }
    }

    // ------------------------------------------------------------------------
    // OP 2: OP_HIST_ATTN_DEREF (Seed C: Cross-Trajectory Factor Dereference)
    // ------------------------------------------------------------------------
    void exec_hist_attn_deref(ContinuumV2State& st, const WorkItem& item) {
        const uint32_t reg_id = (item.region_id < MAX_REGIONS_V2) ? item.region_id : 0u;
        const RegionV2& reg = st.regions[reg_id];

        Handle64 ah{};
        const bool has_act = (item.act_logical_id != 0) && st.resolve_act_handle(item.act_logical_id, ah);
        Handle64 th{};
        const bool has_traj = (item.traj_logical_id != 0) && st.resolve_traj_handle(item.traj_logical_id, th);
        Handle64 nh{};
        bool has_node = (item.node_logical_id != 0) && st.resolve_node_handle(item.node_logical_id, nh, true);

        float z_q[DIM_TILE]{};
        float h_q[D_CARRY_V2]{};
        float m_q[D_MOD_V2]{};
        float x_q[D_OBS_V2]{};
        float c_q[D_CTX_V2]{};
        uint32_t head_depth = 0;

        if (has_act) {
            const ActivationPage& ap = st.act_pages[ah.page_idx];
            std::memcpy(z_q, ap.z_geom[ah.slot_idx], sizeof(float) * DIM_TILE);
            std::memcpy(h_q, ap.h_carry[ah.slot_idx], sizeof(float) * D_CARRY_V2);
            std::memcpy(m_q, ap.m_snap[ah.slot_idx], sizeof(float) * D_MOD_V2);
            std::memcpy(x_q, ap.x_obs[ah.slot_idx], sizeof(float) * D_OBS_V2);
            std::memcpy(c_q, ap.c_obs[ah.slot_idx], sizeof(float) * D_CTX_V2);
            head_depth = ap.causal_depth[ah.slot_idx];
            if (!has_node && ap.orig_node_logical_id[ah.slot_idx] != 0) {
                has_node = st.resolve_node_handle(ap.orig_node_logical_id[ah.slot_idx], nh, true);
            }
        } else if (has_traj) {
            const TrajectoryPage& tp = st.traj_pages[th.page_idx];
            std::memcpy(z_q, tp.z_head[th.slot_idx], sizeof(float) * DIM_TILE);
            std::memcpy(h_q, tp.carried_ctx[th.slot_idx], sizeof(float) * D_CARRY_V2);
            std::memcpy(m_q, tp.mod_summary[th.slot_idx], sizeof(float) * D_MOD_V2);
            head_depth = tp.length[th.slot_idx];
        } else if (has_node) {
            const NodePage& np = st.node_pages[nh.page_idx];
            std::memcpy(z_q, np.embed[nh.slot_idx], sizeof(float) * DIM_TILE);
            std::memcpy(x_q, np.w_x[nh.slot_idx], sizeof(float) * D_OBS_V2);
            std::memcpy(c_q, np.w_c[nh.slot_idx], sizeof(float) * D_CTX_V2);
            std::memcpy(m_q, reg.mod_local, sizeof(float) * D_MOD_V2);
        }

        const float* z_extra_q = z_q;
        if (has_node && st.node_pages[nh.page_idx].dim_group_count[nh.slot_idx] > 1) {
            const uint32_t extra_gid = (item.dim_group_id == 0) ? 1u : 0u;
            if (const DimGroupPage* qdg = detail::find_dim_group_const(st, nh.page_idx, extra_gid)) {
                z_extra_q = qdg->coords[nh.slot_idx];
            }
        }

        // Local + spatial neighbor candidates strictly within local+neighbor segments
        detail::NeighborMatch cand_nodes[17]{};
        uint32_t cand_count = 0;
        if (has_node) {
            const float* nz = nullptr;
            const float* nprec = nullptr;
            detail::resolve_node_coords(st, nh.page_idx, nh.slot_idx, item.dim_group_id, nz, nprec);
            cand_nodes[cand_count++] = detail::NeighborMatch{
                st.node_pages[nh.page_idx].logical_id[nh.slot_idx],
                nh.page_idx,
                nh.slot_idx,
                0.0f,
                sc_geom_affinity(z_q, nz, nprec, st.cfg.spatial_sigma)
            };
        }

        detail::NeighborMatch spatial[16]{};
        const uint32_t k_spat = std::min<uint32_t>(std::max<uint32_t>(1u, st.cfg.k_spatial_neighbors), 16u);
        float min_d = 1e9f;
        const uint32_t spat_cnt = detail::find_topk_local_nodes(
            st, item.segment_id, item.dim_group_id, z_q, k_spat, spatial, min_d, z_extra_q);
        for (uint32_t i = 0; i < spat_cnt && cand_count < 17u; ++i) {
            bool dup = false;
            for (uint32_t j = 0; j < cand_count; ++j) {
                if (cand_nodes[j].node_id == spatial[i].node_id) { dup = true; break; }
            }
            if (!dup) cand_nodes[cand_count++] = spatial[i];
        }
        if (!has_node && cand_count > 0 && cand_nodes[0].dist <= st.cfg.geom_unrepresented_thresh) {
            nh = Handle64{cand_nodes[0].node_id, cand_nodes[0].page_idx, cand_nodes[0].slot_idx,
                          st.node_pages[cand_nodes[0].page_idx].generation[cand_nodes[0].slot_idx], 0u};
            has_node = true;
        }

        // Local Oja subspace prediction + SlowManifoldV2 readout prior
        float y_local[D_OUT_V2]{};
        if (has_node) {
            detail::node_local_predict(st.node_pages[nh.page_idx], nh.slot_idx, x_q, y_local);
        }
        float y_slow[D_OUT_V2]{};
        sc_canon_slow_manifold_eval(st.slow_manifold, x_q, c_q, y_slow);

        float y_prior[D_OUT_V2]{};
        const float slow_w = (st.slow_manifold.step_count > 0)
                                 ? sc_clampf(0.12f + 0.33f * st.slow_manifold.maturity, 0.0f, 0.45f)
                                 : 0.0f;
        if (has_node) {
            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                y_prior[o] = (1.0f - slow_w) * y_local[o] + slow_w * y_slow[o];
            }
        } else {
            std::memcpy(y_prior, y_slow, sizeof(float) * D_OUT_V2);
        }
        detail::normalize_arr<D_OUT_V2>(y_prior);

        // Shared-root deduplication tracking & bimodal evidence collection
        struct AncestryKey { uint64_t root_id; uint64_t branch_id; uint32_t hits; };
        AncestryKey seen_roots[32]{};
        uint32_t seen_root_cnt = 0;
        uint64_t ext_trajs[16]{};
        uint32_t ext_traj_cnt = 0;

        struct HistEvidence {
            float y_vec[D_OUT_V2]{};
            float y_next[D_OUT_V2]{};
            float weight = 0.0f;
            bool  has_next = false;
        };
        HistEvidence ev_buf[48]{};
        uint32_t ev_cnt = 0;

        float h_hist[D_CARRY_V2]{};
        float hist_w_sum = 0.0f;
        float hist_w2_sum = 0.0f;
        float max_ref_salience = 0.0f;
        uint32_t deref_count = 0;

        for (uint32_t ci = 0; ci < cand_count; ++ci) {
            const NodePage& np = st.node_pages[cand_nodes[ci].page_idx];
            const uint32_t ns = cand_nodes[ci].slot_idx;
            const uint32_t rcnt = std::min<uint32_t>(np.ref_count[ns], NODE_REF_RING);

            const float* nz = nullptr;
            const float* nprec = nullptr;
            detail::resolve_node_coords(st, cand_nodes[ci].page_idx, ns, item.dim_group_id, nz, nprec);
            (void)nz;

            for (uint32_t ri = 0; ri < rcnt; ++ri) {
                const NodeRefSlot& ref = np.hist_refs[ns][ri];
                if (ref.act_logical_id == 0 || ref.act_logical_id == item.act_logical_id) continue;
                if (ref.act_page_idx >= st.act_pages.size() || ref.act_slot_idx >= ACT_PAGE_CAP) continue;

                const ActivationPage& rap = st.act_pages[ref.act_page_idx];
                if (rap.logical_id[ref.act_slot_idx] != ref.act_logical_id ||
                    rap.generation[ref.act_slot_idx] != ref.act_generation) {
                    continue; // Generation-safe skip of reclaimed slot
                }
                if (rap.is_imagined_page != 0) continue; // Only grounded history!

                Handle64 rth{};
                const bool has_rtraj = (rap.traj_logical_id[ref.act_slot_idx] != 0) &&
                                       st.resolve_traj_handle(rap.traj_logical_id[ref.act_slot_idx], rth);

                const bool is_external = (rap.traj_logical_id[ref.act_slot_idx] != item.traj_logical_id);
                if (is_external) {
                    bool seen_t = false;
                    for (uint32_t et = 0; et < ext_traj_cnt; ++et) {
                        if (ext_trajs[et] == rap.traj_logical_id[ref.act_slot_idx]) { seen_t = true; break; }
                    }
                    if (!seen_t) {
                        if (ext_traj_cnt >= std::min<uint32_t>(st.cfg.k_deref_trajectories, 16u)) {
                            continue;
                        }
                        ext_trajs[ext_traj_cnt++] = rap.traj_logical_id[ref.act_slot_idx];
                    }
                }

                uint64_t root_key = rap.traj_logical_id[ref.act_slot_idx];
                uint64_t branch_key = 0;
                float traj_tau = reg.temporal_decay_tau;
                float traj_lam = 6.0f;
                if (has_rtraj) {
                    const TrajectoryPage& rtp = st.traj_pages[rth.page_idx];
                    root_key = (rtp.root_act_id[rth.slot_idx] != 0)
                                   ? rtp.root_act_id[rth.slot_idx]
                                   : rtp.logical_id[rth.slot_idx];
                    branch_key = rtp.branched_from_act_id[rth.slot_idx];
                    traj_tau = std::max(0.5f, rtp.temporal_tau[rth.slot_idx]);
                    traj_lam = std::max(0.5f, rtp.depth_lambda[rth.slot_idx]);
                }

                uint32_t shared_hits = 0;
                bool found_root = false;
                for (uint32_t sk = 0; sk < seen_root_cnt; ++sk) {
                    if (seen_roots[sk].root_id == root_key && seen_roots[sk].branch_id == branch_key) {
                        shared_hits = seen_roots[sk].hits;
                        seen_roots[sk].hits++;
                        found_root = true;
                        break;
                    }
                }
                if (!found_root && seen_root_cnt < 32u) {
                    seen_roots[seen_root_cnt++] = AncestryKey{root_key, branch_key, 1u};
                }

                // Visit-specific ActivationPage fragments (h_carry, m_snap, z_geom)
                float ref_ctx[D_CARRY_V2]{};
                for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
                    ref_ctx[d] = has_rtraj
                                     ? (0.65f * rap.h_carry[ref.act_slot_idx][d] +
                                        0.35f * st.traj_pages[rth.page_idx].carried_ctx[rth.slot_idx][d])
                                     : rap.h_carry[ref.act_slot_idx][d];
                }

                const float geom_aff = sc_geom_affinity(
                    z_q, rap.z_geom[ref.act_slot_idx], nprec, st.cfg.spatial_sigma);
                const float ctx_cos = detail::cosine_arr<D_CARRY_V2>(h_q, ref_ctx);
                const float mod_l1 = detail::l1_dist_arr<D_MOD_V2>(m_q, rap.m_snap[ref.act_slot_idx]);
                const float mod_match = 1.0f - sc_clampf(mod_l1 / static_cast<float>(D_MOD_V2), 0.0f, 1.0f);
                const float dt = static_cast<float>(std::max(0.0, st.native_time - rap.native_time[ref.act_slot_idx]));
                // Relative causal distance: head_depth - hist_depth
                const uint32_t hist_depth = rap.causal_depth[ref.act_slot_idx];
                const float rel_depth = (head_depth >= hist_depth)
                                            ? static_cast<float>(head_depth - hist_depth)
                                            : 0.0f;
                const float sal = sc_clampf(rap.m_snap[ref.act_slot_idx][MOD_SALIENCE], 0.0f, 1.0f);
                const float t_decay = sc_temporal_depth_weight(
                    dt, rel_depth, traj_tau * st.cfg.temporal_decay_scale, traj_lam, sal);

                const float w = sc_corr_aware_factor_weight(
                    geom_aff, ctx_cos, mod_match, t_decay, rap.credit_weight[ref.act_slot_idx], shared_hits) *
                    reg.history_influence * st.cfg.history_influence_scale;

                if (w <= 1e-6f) continue;

                HistEvidence he{};
                he.weight = w;
                const bool ref_has_out = (rap.flags[ref.act_slot_idx] & ACT_FLAG_HAS_OUT) != 0;
                if (ref_has_out) {
                    std::memcpy(he.y_vec, rap.y_outcome[ref.act_slot_idx], sizeof(float) * D_OUT_V2);
                } else {
                    std::memcpy(he.y_vec, rap.y_pred[ref.act_slot_idx], sizeof(float) * D_OUT_V2);
                }

                if (rap.causal_succ_count[ref.act_slot_idx] > 0) {
                    Handle64 sh_succ{};
                    if (st.resolve_act_handle(rap.causal_succ_ids[ref.act_slot_idx][0], sh_succ)) {
                        const ActivationPage& sap = st.act_pages[sh_succ.page_idx];
                        if ((sap.flags[sh_succ.slot_idx] & ACT_FLAG_HAS_OUT) != 0) {
                            std::memcpy(he.y_next, sap.y_outcome[sh_succ.slot_idx], sizeof(float) * D_OUT_V2);
                            he.has_next = true;
                            if (!ref_has_out) {
                                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                                    he.y_vec[o] = 0.6f * he.y_vec[o] + 0.4f * he.y_next[o];
                                }
                            }
                        }
                    }
                }

                if (ev_cnt < 48u) ev_buf[ev_cnt++] = he;
                for (uint32_t d = 0; d < D_CARRY_V2; ++d) h_hist[d] += w * ref_ctx[d];
                hist_w_sum += w;
                hist_w2_sum += w * w;
                max_ref_salience = std::max(max_ref_salience, rap.consequence_mag[ref.act_slot_idx]);
                deref_count++;
                if (is_external) st.stats.cross_traj_factors_used++;
            }
        }

        // ColdSummaryPage lookup fallback when hot matches < 3
        if (deref_count < 3u && !st.cold_pages.empty()) {
            uint32_t cold_added = 0;
            for (const ColdSummaryPage& cp : st.cold_pages) {
                for (uint32_t cs = 0; cs < cp.count && cold_added < 16u; ++cs) {
                    if (cp.act_logical_id[cs] == 0 || cp.act_logical_id[cs] == item.act_logical_id) continue;
                    if (cp.provenance[cs] == static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE) ||
                        cp.provenance[cs] == static_cast<uint8_t>(ProvenanceV2::WEAK_SPECULATIVE)) {
                        continue;
                    }
                    bool node_match = false;
                    for (uint32_t ci = 0; ci < cand_count; ++ci) {
                        if (cand_nodes[ci].node_id == cp.orig_node_logical_id[cs]) {
                            node_match = true;
                            break;
                        }
                    }
                    const float geom_aff = sc_geom_affinity(z_q, cp.z_geom[cs], nullptr, st.cfg.spatial_sigma);
                    if (!node_match && geom_aff < 0.35f) continue;

                    const float mod_l1 = detail::l1_dist_arr<D_MOD_V2>(m_q, cp.m_snap[cs]);
                    const float mod_match = 1.0f - sc_clampf(mod_l1 / static_cast<float>(D_MOD_V2), 0.0f, 1.0f);
                    const float dt = static_cast<float>(std::max(0.0, st.native_time - cp.native_time[cs]));
                    const float sal = sc_clampf(cp.m_snap[cs][MOD_SALIENCE], 0.0f, 1.0f);
                    const float t_decay = sc_temporal_depth_weight(
                        dt, 1.0f, reg.temporal_decay_tau * st.cfg.temporal_decay_scale, 6.0f, sal);
                    const float w = sc_corr_aware_factor_weight(
                        geom_aff, 0.5f, mod_match, t_decay, cp.credit_weight[cs], 0u) *
                        reg.history_influence * st.cfg.history_influence_scale;
                    if (w <= 1e-6f) continue;

                    if (ev_cnt < 48u) {
                        HistEvidence he{};
                        he.weight = w;
                        std::memcpy(he.y_vec, cp.y_outcome[cs], sizeof(float) * D_OUT_V2);
                        ev_buf[ev_cnt++] = he;
                    }
                    hist_w_sum += w;
                    hist_w2_sum += w * w;
                    max_ref_salience = std::max(max_ref_salience, cp.consequence_mag[cs]);
                    st.stats.cold_summary_hits++;
                    cold_added++;
                }
                if (cold_added >= 16u) break;
            }
        }

        // Preserve bimodal (y_mode1, y_mode2, p_mode1) across matched evidence
        float y_mode1[D_OUT_V2]{};
        float y_mode2[D_OUT_V2]{};
        float y_h2[D_OUT_V2]{};
        uint8_t has_horizon2 = 0;
        float p_mode1 = 1.0f;

        if (ev_cnt > 0 && hist_w_sum > 1e-5f) {
            uint32_t seed1 = 0;
            for (uint32_t i = 1; i < ev_cnt; ++i) {
                if (ev_buf[i].weight > ev_buf[seed1].weight) seed1 = i;
            }
            float sum_w1 = 0.0f;
            float y_c1[D_OUT_V2]{};
            bool assigned[48]{};
            for (uint32_t i = 0; i < ev_cnt; ++i) {
                if (detail::cosine_arr<D_OUT_V2>(ev_buf[i].y_vec, ev_buf[seed1].y_vec) >= 0.35f) {
                    assigned[i] = true;
                    sum_w1 += ev_buf[i].weight;
                    for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                        y_c1[o] += ev_buf[i].weight * ev_buf[i].y_vec[o];
                    }
                }
            }

            uint32_t seed2 = UINT32_MAX;
            for (uint32_t i = 0; i < ev_cnt; ++i) {
                if (!assigned[i] && (seed2 == UINT32_MAX || ev_buf[i].weight > ev_buf[seed2].weight)) {
                    seed2 = i;
                }
            }
            float sum_w2 = 0.0f;
            float y_c2[D_OUT_V2]{};
            if (seed2 != UINT32_MAX) {
                for (uint32_t i = 0; i < ev_cnt; ++i) {
                    if (!assigned[i]) {
                        sum_w2 += ev_buf[i].weight;
                        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                            y_c2[o] += ev_buf[i].weight * ev_buf[i].y_vec[o];
                        }
                    }
                }
            }

            if (sum_w1 > 1e-6f) {
                const float inv1 = 1.0f / sum_w1;
                for (uint32_t o = 0; o < D_OUT_V2; ++o) y_c1[o] *= inv1;
                detail::normalize_arr<D_OUT_V2>(y_c1);
            }
            if (sum_w2 > 1e-6f) {
                const float inv2 = 1.0f / sum_w2;
                for (uint32_t o = 0; o < D_OUT_V2; ++o) y_c2[o] *= inv2;
                detail::normalize_arr<D_OUT_V2>(y_c2);
            }

            if (sum_w2 > sum_w1 && sum_w2 > 1e-6f) {
                std::swap(sum_w1, sum_w2);
                for (uint32_t o = 0; o < D_OUT_V2; ++o) std::swap(y_c1[o], y_c2[o]);
            }

            const float gate = hist_w_sum / (0.65f + hist_w_sum);
            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                y_mode1[o] = (1.0f - gate) * y_prior[o] + gate * y_c1[o];
            }
            detail::normalize_arr<D_OUT_V2>(y_mode1);

            if (sum_w2 > 1e-5f) {
                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                    y_mode2[o] = (1.0f - 0.35f * gate) * y_c2[o] + (0.35f * gate) * y_prior[o];
                }
                detail::normalize_arr<D_OUT_V2>(y_mode2);
                p_mode1 = sc_clampf(sum_w1 / (sum_w1 + sum_w2), 0.50f, 0.96f);
            } else if (has_node && st.node_pages[nh.page_idx].alt_weight[nh.slot_idx] > 0.05f) {
                std::memcpy(y_mode2, st.node_pages[nh.page_idx].y_alt[nh.slot_idx], sizeof(float) * D_OUT_V2);
                detail::normalize_arr<D_OUT_V2>(y_mode2);
                p_mode1 = sc_clampf(1.0f - st.node_pages[nh.page_idx].alt_weight[nh.slot_idx], 0.52f, 0.96f);
            } else {
                std::memcpy(y_mode2, y_mode1, sizeof(float) * D_OUT_V2);
                p_mode1 = 1.0f;
            }

            if (ev_buf[seed1].has_next) {
                std::memcpy(y_h2, ev_buf[seed1].y_next, sizeof(float) * D_OUT_V2);
                detail::normalize_arr<D_OUT_V2>(y_h2);
                has_horizon2 = 1;
            }
        } else {
            std::memcpy(y_mode1, y_prior, sizeof(float) * D_OUT_V2);
            if (has_node && st.node_pages[nh.page_idx].alt_weight[nh.slot_idx] > 0.05f) {
                std::memcpy(y_mode2, st.node_pages[nh.page_idx].y_alt[nh.slot_idx], sizeof(float) * D_OUT_V2);
                detail::normalize_arr<D_OUT_V2>(y_mode2);
                p_mode1 = sc_clampf(1.0f - st.node_pages[nh.page_idx].alt_weight[nh.slot_idx], 0.52f, 0.96f);
            } else {
                std::memcpy(y_mode2, y_mode1, sizeof(float) * D_OUT_V2);
                p_mode1 = 1.0f;
            }
        }

        // Genuine 2-step geometric horizon prediction (NEVER duplicate y_mode1 into y_horizon2!)
        if (has_act) {
            const ActivationPage& ap_ro = st.act_pages[ah.page_idx];
            const float* z_step1 = ap_ro.z_pred_next[ah.slot_idx];
            if (detail::norm2_arr<DIM_TILE>(z_step1) > 1e-6f) {
                float z_vel_h2[DIM_TILE]{};
                if (has_traj) {
                    std::memcpy(z_vel_h2, st.traj_pages[th.page_idx].z_vel[th.slot_idx], sizeof(float) * DIM_TILE);
                } else {
                    for (uint32_t d = 0; d < DIM_TILE; ++d) {
                        z_vel_h2[d] = z_step1[d] - z_q[d];
                    }
                }
                const float* edge_dz_h2 = nullptr;
                float edge_w_h2 = 0.0f;
                Handle64 eh_h2{};
                float edge_sc_h2 = 0.0f;
                const uint64_t step1_node_id = has_node ? st.node_pages[nh.page_idx].logical_id[nh.slot_idx] : item.node_logical_id;
                if (detail::find_best_outgoing_edge(st, step1_node_id, item.segment_id, z_vel_h2, eh_h2, edge_sc_h2)) {
                    edge_dz_h2 = st.edge_pages[eh_h2.page_idx].delta_z[eh_h2.slot_idx];
                    edge_w_h2 = st.edge_pages[eh_h2.page_idx].weight[eh_h2.slot_idx];
                }
                float z_step2[DIM_TILE]{};
                sc_canon_predict_geometry_with_transition(
                    z_step1, z_vel_h2, edge_dz_h2, edge_w_h2, h_q, m_q,
                    reg.law_mix, reg.phase_re, reg.phase_im, z_step2);

                detail::NeighborMatch top_h2[1]{};
                float min_d_h2 = 1e9f;
                const uint32_t fcnt_h2 = detail::find_topk_local_nodes(
                    st, item.segment_id, item.dim_group_id, z_step2, 1u, top_h2, min_d_h2);

                float y_h2_geom[D_OUT_V2]{};
                bool got_h2_geom = false;
                if (fcnt_h2 > 0 && min_d_h2 <= st.cfg.geom_unrepresented_thresh) {
                    detail::node_local_predict(
                        st.node_pages[top_h2[0].page_idx], top_h2[0].slot_idx, x_q, y_h2_geom);
                    got_h2_geom = (detail::norm2_arr<D_OUT_V2>(y_h2_geom) > 1e-8f);
                } else {
                    float x_h2[D_OBS_V2]{};
                    for (uint32_t d = 0; d < D_OBS_V2; ++d) {
                        x_h2[d] = (d < DIM_TILE) ? z_step2[d] : x_q[d];
                    }
                    sc_canon_slow_manifold_eval(st.slow_manifold, x_h2, c_q, y_h2_geom);
                    got_h2_geom = (detail::norm2_arr<D_OUT_V2>(y_h2_geom) > 1e-8f);
                }

                if (got_h2_geom) {
                    if (has_horizon2 != 0) {
                        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                            y_h2[o] = 0.5f * y_h2[o] + 0.5f * y_h2_geom[o];
                        }
                        detail::normalize_arr<D_OUT_V2>(y_h2);
                    } else {
                        std::memcpy(y_h2, y_h2_geom, sizeof(float) * D_OUT_V2);
                        has_horizon2 = 1;
                    }
                }
            }
        }
        if (has_horizon2 == 0) {
            std::memset(y_h2, 0, sizeof(float) * D_OUT_V2);
        }

        // Separate calibrated environmental probability, confidence/uncertainty, and exploration priority
        const float eff_samples = (hist_w2_sum > 1e-8f) ? ((hist_w_sum * hist_w_sum) / hist_w2_sum) : 0.0f;
        const float node_err = has_node ? st.node_pages[nh.page_idx].err_ema[nh.slot_idx] : 0.45f;
        const float prob_env = sc_clampf(
            (0.25f + 0.55f * (eff_samples / (2.0f + eff_samples))) * (1.0f - 0.5f * sc_clampf(node_err, 0.0f, 1.0f)),
            0.05f, 0.96f);
        const float confidence = sc_clampf(prob_env * (0.45f + 0.55f * p_mode1), 0.04f, 0.96f);
        const float uncertainty = sc_clampf(1.0f - confidence, 0.04f, 0.95f);
        const float sal_z = sc_canon_salience_zscore(max_ref_salience, st.cfg.mag_mean, st.cfg.mag_std);
        const float prio = sc_exploration_priority(
            sal_z, uncertainty, m_q[MOD_SURPRISE], m_q[MOD_SALIENCE], m_q[MOD_HABITUATION]);

        // Write leak-free outputs (NEVER reads or mutates query_act.y_outcome!)
        uint32_t completed_stage_out = STAGE_HIST_DONE;
        if (has_act) {
            ActivationPage& ap = st.act_pages[ah.page_idx];
            std::memcpy(ap.y_pred[ah.slot_idx], y_mode1, sizeof(float) * D_OUT_V2);
            ap.prob_env[ah.slot_idx] = prob_env;
            ap.uncertainty[ah.slot_idx] = uncertainty;
            ap.priority[ah.slot_idx] = prio;
            ap.stage_completed_mask[ah.slot_idx] |= STAGE_HIST_DONE;
            completed_stage_out = ap.stage_completed_mask[ah.slot_idx];
        }
        if (has_traj) {
            TrajectoryPage& tp = st.traj_pages[th.page_idx];
            std::memcpy(tp.last_y_pred[th.slot_idx], y_mode1, sizeof(float) * D_OUT_V2);
            tp.prob_env[th.slot_idx] = prob_env;
            tp.uncertainty[th.slot_idx] = uncertainty;
            tp.priority[th.slot_idx] = prio;
            if (hist_w_sum > 1e-5f) {
                const float inv_w = 1.0f / hist_w_sum;
                for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
                    tp.carried_ctx[th.slot_idx][d] =
                        0.80f * tp.carried_ctx[th.slot_idx][d] + 0.20f * (h_hist[d] * inv_w);
                }
            }
        }

        // Commit final prediction into matching PendingPrediction
        for (auto& pp : st.pending_preds) {
            if (pp.valid && !pp.consumed && pp.pred_act_id == item.act_logical_id && item.act_logical_id != 0) {
                if (item.event_correlation_id == 0 || pp.event_correlation_id == item.event_correlation_id) {
                    std::memcpy(pp.y_pred, y_mode1, sizeof(float) * D_OUT_V2);
                    pp.prob_env = prob_env;
                    pp.uncertainty = uncertainty;
                    pp.pred_committed = 1;
                    if (has_node) pp.target_node_id = st.node_pages[nh.page_idx].logical_id[nh.slot_idx];
                    break;
                }
            }
        }

        // Transaction-scoped readout publication: update ONLY matching (event_correlation_id, act_logical_id)!
        if (item.event_correlation_id != 0 && item.act_logical_id != 0) {
            for (uint32_t i = 0; i < READOUT_TABLE_CAP; ++i) {
                BimodalReadout& ro = st.readouts[i];
                if (ro.status != READOUT_EMPTY &&
                    ro.event_correlation_id == item.event_correlation_id &&
                    ro.act_logical_id == item.act_logical_id) {
                    ro.traj_logical_id = item.traj_logical_id;
                    ro.completed_stage = completed_stage_out | STAGE_HIST_DONE;
                    ro.status = READOUT_READY;
                    ro.has_horizon2 = has_horizon2;
                    std::memcpy(ro.y_mode1, y_mode1, sizeof(float) * D_OUT_V2);
                    std::memcpy(ro.y_mode2, y_mode2, sizeof(float) * D_OUT_V2);
                    std::memcpy(ro.y_horizon2, y_h2, sizeof(float) * D_OUT_V2);
                    ro.p_mode1 = p_mode1;
                    ro.prob_env = prob_env;
                    ro.confidence = confidence;
                    ro.uncertainty = uncertainty;
                    ro.priority = prio;
                    st.last_readout = ro; // Diagnostic mirror only
                    break;
                }
            }
        }

        // Enqueue dependent OP_FRONTIER_PROPAGATE (stage_phase=2, dep_stage_required=STAGE_HIST_DONE)
        if (has_traj && item.act_logical_id != 0) {
            bool prop_queued = false;
            for (const auto& qit : st.frontier) {
                if (qit.op_type == OP_FRONTIER_PROPAGATE &&
                    qit.act_logical_id == item.act_logical_id &&
                    qit.traj_logical_id == item.traj_logical_id) {
                    prop_queued = true;
                    break;
                }
            }
            if (!prop_queued) {
                WorkItem w_prop{};
                w_prop.op_type = OP_FRONTIER_PROPAGATE;
                w_prop.dim_group_id = item.dim_group_id;
                w_prop.segment_id = item.segment_id;
                w_prop.region_id = reg_id;
                w_prop.traj_logical_id = item.traj_logical_id;
                w_prop.act_logical_id = item.act_logical_id;
                w_prop.node_logical_id = has_node ? st.node_pages[nh.page_idx].logical_id[nh.slot_idx] : item.node_logical_id;
                w_prop.dep_act_id = item.act_logical_id;
                w_prop.dep_stage_required = STAGE_HIST_DONE;
                w_prop.expected_traj_gen = st.traj_pages[th.page_idx].generation[th.slot_idx];
                w_prop.stage_phase = 2;
                w_prop.event_correlation_id = item.event_correlation_id;
                w_prop.ready_time = st.native_time;
                w_prop.expire_time = st.native_time + 25.0;
                w_prop.priority = sc_clampf(prio, 0.1f, 0.95f);
                w_prop.prob_env = prob_env;
                w_prop.is_rare_protected = item.is_rare_protected;
                w_prop.horizon_step = item.horizon_step;
                detail::enqueue_work_item(st, w_prop);
            }
        }
    }

    // ------------------------------------------------------------------------
    // OP 3: OP_FRONTIER_PROPAGATE (Independent Trajectories & Variable Horizon)
    // ------------------------------------------------------------------------
    void exec_frontier_propagate(ContinuumV2State& st, const WorkItem& item) {
        Handle64 th{};
        if (!st.resolve_traj_handle(item.traj_logical_id, th)) return;
        TrajectoryPage& tp = st.traj_pages[th.page_idx];
        const uint32_t ts = th.slot_idx;

        if (item.expected_traj_gen != 0 && tp.generation[ts] != item.expected_traj_gen) return;

        // Mark STAGE_PROP_DONE on the source activation being propagated
        if (item.act_logical_id != 0) {
            Handle64 cur_ah{};
            if (st.resolve_act_handle(item.act_logical_id, cur_ah)) {
                st.act_pages[cur_ah.page_idx].stage_completed_mask[cur_ah.slot_idx] |= STAGE_PROP_DONE;
            }
        }

        if (tp.status[ts] == static_cast<uint8_t>(TrajectoryStatusV2::INTERRUPTED)) {
            tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
        }
        const uint8_t cur_status = tp.status[ts];
        if (cur_status != static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) &&
            cur_status != static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
            return;
        }

        const uint32_t reg_id = (tp.primary_region_id[ts] < MAX_REGIONS_V2) ? tp.primary_region_id[ts] : 0u;
        const RegionV2& reg = st.regions[reg_id];

        const uint64_t prev_head_id = tp.head_act_id[ts];
        uint32_t prev_depth = 0;
        uint64_t prev_node_id = 0;
        Handle64 pah{};
        if (prev_head_id != 0 && st.resolve_act_handle(prev_head_id, pah)) {
            prev_depth = st.act_pages[pah.page_idx].causal_depth[pah.slot_idx];
            prev_node_id = st.act_pages[pah.page_idx].orig_node_logical_id[pah.slot_idx];
        }

        const float* edge_dz = nullptr;
        float edge_w = 0.0f;
        Handle64 eh_out{};
        float edge_sc = 0.0f;
        if (detail::find_best_outgoing_edge(st, prev_node_id, tp.primary_segment_id[ts], tp.z_vel[ts], eh_out, edge_sc)) {
            edge_dz = st.edge_pages[eh_out.page_idx].delta_z[eh_out.slot_idx];
            edge_w = st.edge_pages[eh_out.page_idx].weight[eh_out.slot_idx];
        }

        float z_next[DIM_TILE]{};
        float mod_vec[D_MOD_V2]{};
        for (uint32_t m = 0; m < D_MOD_V2; ++m) {
            mod_vec[m] = 0.5f * (reg.mod_local[m] + tp.mod_summary[ts][m]) * st.cfg.global_mod_override;
        }
        sc_canon_predict_geometry_with_transition(
            tp.z_head[ts], tp.z_vel[ts], edge_dz, edge_w, tp.carried_ctx[ts], mod_vec,
            reg.law_mix, reg.phase_re, reg.phase_im, z_next);

        for (uint32_t d = 0; d < DIM_TILE; ++d) {
            tp.z_vel[ts][d] = 0.70f * tp.z_vel[ts][d] + 0.30f * (z_next[d] - tp.z_head[ts][d]);
            tp.z_head[ts][d] = z_next[d];
        }

        // Update carried context with regional ambient + geometric phase
        for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
            const float target_c = 0.55f * reg.ambient_state[d] + 0.45f * z_next[d % DIM_TILE];
            tp.carried_ctx[ts][d] = 0.82f * tp.carried_ctx[ts][d] + 0.18f * target_c;
        }

        tp.next_ready_time[ts] = sc_canon_next_ready_time(st.native_time, reg.cadence_rate, tp.cadence_scale[ts]);
        tp.last_active_time[ts] = st.native_time;

        // Adaptive variable-depth horizon stopping & continuation (Seed B)
        const float conf = tp.prob_env[ts] * (1.0f - tp.uncertainty[ts]);
        if (conf < 0.12f) {
            tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::DEAD_END);
            if (tp.cumulative_surprise[ts] > st.cfg.retro_error_thresh) {
                WorkItem retro{};
                retro.op_type = OP_RETRO_CAUSAL_TRAVERSE;
                retro.dim_group_id = item.dim_group_id;
                retro.segment_id = tp.primary_segment_id[ts];
                retro.region_id = reg_id;
                retro.traj_logical_id = tp.logical_id[ts];
                retro.act_logical_id = tp.head_act_id[ts];
                retro.stage_phase = 1;
                retro.ready_time = st.native_time;
                retro.expire_time = st.native_time + 25.0;
                retro.priority = sc_clampf(tp.priority[ts] + 0.15f, 0.1f, 1.0f);
                retro.prob_env = tp.prob_env[ts];
                retro.is_rare_protected = item.is_rare_protected;
                detail::enqueue_work_item(st, retro);
            }
            return;
        }

        // Dynamic horizon budget adaptation
        uint32_t dyn_budget = tp.max_horizon_budget[ts];
        if (dyn_budget == 0) dyn_budget = 3u;
        if (tp.expected_info_gain[ts] > 0.55f && conf > 0.55f && dyn_budget < st.budget.max_horizon_cap) {
            dyn_budget++;
        } else if (conf < 0.25f && dyn_budget > 2u) {
            dyn_budget--;
        }
        dyn_budget = std::min<uint32_t>(
            static_cast<uint32_t>(std::max(1.0f, static_cast<float>(dyn_budget) * st.cfg.branch_budget_scale)),
            st.budget.max_horizon_cap);
        tp.max_horizon_budget[ts] = dyn_budget;

        if (item.horizon_step >= dyn_budget || tp.energy[ts] < st.cfg.weak_fork_expire_thresh) {
            if (cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                WorkItem wf{};
                wf.op_type = OP_WEAK_FORK_EVAL;
                wf.dim_group_id = item.dim_group_id;
                wf.segment_id = tp.primary_segment_id[ts];
                wf.region_id = reg_id;
                wf.traj_logical_id = tp.logical_id[ts];
                wf.act_logical_id = tp.head_act_id[ts];
                wf.expected_traj_gen = tp.generation[ts];
                wf.stage_phase = 1;
                wf.ready_time = st.native_time;
                wf.expire_time = st.native_time + 20.0;
                wf.priority = sc_clampf(tp.priority[ts], 0.05f, 0.95f);
                wf.prob_env = tp.prob_env[ts];
                wf.horizon_step = item.horizon_step;
                detail::enqueue_work_item(st, wf);
            } else {
                tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::DORMANT);
            }
            return;
        }

        // Resolve nearest local node at z_next without forced snapping
        detail::NeighborMatch top1[1]{};
        float min_d = 1e9f;
        const uint32_t fcnt = detail::find_topk_local_nodes(
            st, tp.primary_segment_id[ts], item.dim_group_id, z_next, 1u, top1, min_d);
        const bool node_matched = (fcnt > 0 && min_d <= st.cfg.geom_unrepresented_thresh);
        const uint64_t matched_node_id = node_matched ? top1[0].node_id : 0ULL;

        // Append speculative activation linked explicitly via causal_succ_ids
        uint32_t apidx = INVALID_U32, asidx = INVALID_U32;
        if (!detail::alloc_act_slot(st, 1, apidx, asidx)) return;

        ActivationPage& ap = st.act_pages[apidx];
        const uint64_t new_act_id = st.allocate_host_logical_id();

        ap.logical_id[asidx] = new_act_id;
        ap.generation[asidx] = std::max(1u, ap.generation[asidx] + 1u);
        ap.stage_completed_mask[asidx] = STAGE_INGESTED;
        ap.traj_logical_id[asidx] = tp.logical_id[ts];
        ap.parent_act_id[asidx] = prev_head_id;
        ap.alt_parent_act_id[asidx] = 0;
        ap.causal_succ_count[asidx] = 0;
        ap.orig_node_logical_id[asidx] = matched_node_id;
        ap.orig_geom_version[asidx] = st.geom_version;
        ap.segment_id[asidx] = tp.primary_segment_id[ts];
        ap.law_version[asidx] = st.law_version;
        ap.causal_depth[asidx] = prev_depth + 1u;
        ap.native_time[asidx] = st.native_time;
        ap.provenance[asidx] = (cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE))
                                   ? static_cast<uint8_t>(ProvenanceV2::WEAK_SPECULATIVE)
                                   : static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE);
        ap.flags[asidx] = 0;
        ap.energy[asidx] = tp.energy[ts];
        ap.phase_re[asidx] = reg.phase_re;
        ap.phase_im[asidx] = reg.phase_im;
        ap.prob_env[asidx] = tp.prob_env[ts];
        ap.uncertainty[asidx] = tp.uncertainty[ts];
        ap.priority[asidx] = tp.priority[ts];
        ap.credit_weight[asidx] = 1.0f;
        std::memcpy(ap.z_geom[asidx], z_next, sizeof(float) * DIM_TILE);
        std::memcpy(ap.h_carry[asidx], tp.carried_ctx[ts], sizeof(float) * D_CARRY_V2);
        std::memcpy(ap.m_snap[asidx], mod_vec, sizeof(float) * D_MOD_V2);
        if (node_matched) {
            const NodePage& np = st.node_pages[top1[0].page_idx];
            std::memcpy(ap.y_pred[asidx], np.y_proto[top1[0].slot_idx], sizeof(float) * D_OUT_V2);
            std::memcpy(tp.last_y_pred[ts], ap.y_pred[asidx], sizeof(float) * D_OUT_V2);
        } else {
            std::memcpy(ap.y_pred[asidx], tp.last_y_pred[ts], sizeof(float) * D_OUT_V2);
        }
        ap.used_count++;
        st.act_id_map.insert(Handle64{new_act_id, apidx, asidx, ap.generation[asidx], 0u});

        detail::append_causal_succ(st, prev_head_id, new_act_id);
        tp.head_act_id[ts] = new_act_id;
        tp.length[ts]++;
        tp.horizon_depth[ts] = item.horizon_step + 1u;

        // Propose directed A->B speculative edge (commit_morpho_proposals_host tags SPECULATIVE_HYPOTHESIS)
        const uint32_t freeze = detail::effective_freeze_for_region(st, reg_id);
        if (node_matched && prev_node_id != 0 && matched_node_id != prev_node_id && !(freeze & FREEZE_EDGES)) {
            Handle64 eh{};
            if (!detail::find_directed_edge(st, prev_node_id, matched_node_id, tp.primary_segment_id[ts], eh)) {
                MorphoProposal ep{};
                ep.kind = MORPHO_SPAWN_EDGE;
                ep.segment_id = tp.primary_segment_id[ts];
                ep.region_id = reg_id;
                ep.primary_node_id = prev_node_id;
                ep.secondary_node_id = matched_node_id;
                ep.trigger_act_id = new_act_id;
                ep.score = tp.prob_env[ts];
                detail::push_morpho_proposal(st, ep);
            }
        }

        const uint8_t next_h = static_cast<uint8_t>(item.horizon_step + 1u);

        // Unified cadence law (CPU, CUDA, Metal): enqueue ONLY OP_GEOM_PREDICT_RESOLVE at next_ready_time
        WorkItem w_geom{};
        w_geom.op_type = OP_GEOM_PREDICT_RESOLVE;
        w_geom.dim_group_id = item.dim_group_id;
        w_geom.segment_id = tp.primary_segment_id[ts];
        w_geom.region_id = reg_id;
        w_geom.traj_logical_id = tp.logical_id[ts];
        w_geom.act_logical_id = new_act_id;
        w_geom.node_logical_id = matched_node_id;
        w_geom.dep_act_id = new_act_id;
        w_geom.dep_stage_required = STAGE_INGESTED;
        w_geom.expected_traj_gen = tp.generation[ts];
        w_geom.stage_phase = 0;
        w_geom.ready_time = sc_canon_next_ready_time(st.native_time, reg.cadence_rate, tp.cadence_scale[ts]);
        w_geom.expire_time = w_geom.ready_time + 25.0;
        w_geom.priority = sc_clampf(tp.priority[ts], 0.05f, 0.98f);
        w_geom.prob_env = tp.prob_env[ts];
        w_geom.is_rare_protected = item.is_rare_protected;
        w_geom.horizon_step = next_h;
        detail::enqueue_work_item(st, w_geom);

        // Enqueue OP_WEAK_FORK_EVAL for BOTH ACTIVE (spawning) AND WEAK_SPECULATIVE (lifecycle eval)
        const bool should_eval_active =
            (cur_status == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) &&
             tp.uncertainty[ts] > 0.40f &&
             tp.fork_children_count[ts] < st.budget.max_weak_forks_per_traj);
        const bool should_eval_weak =
            (cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE));

        if (should_eval_active || should_eval_weak) {
            WorkItem wf{};
            wf.op_type = OP_WEAK_FORK_EVAL;
            wf.dim_group_id = item.dim_group_id;
            wf.segment_id = tp.primary_segment_id[ts];
            wf.region_id = reg_id;
            wf.traj_logical_id = tp.logical_id[ts];
            wf.act_logical_id = new_act_id;
            wf.node_logical_id = matched_node_id;
            wf.dep_act_id = new_act_id;
            wf.expected_traj_gen = tp.generation[ts];
            wf.stage_phase = 1;
            wf.ready_time = st.native_time;
            wf.expire_time = st.native_time + 20.0;
            wf.priority = sc_clampf(tp.priority[ts] * 0.85f, 0.05f, 0.95f);
            wf.prob_env = tp.prob_env[ts];
            wf.horizon_step = next_h;
            detail::enqueue_work_item(st, wf);
        }
    }

    // ------------------------------------------------------------------------
    // OP 4: OP_WEAK_FORK_EVAL (Seed D: Spawn / Advance / Converge / Promote / Expire)
    // ------------------------------------------------------------------------
    void exec_weak_fork_eval(ContinuumV2State& st, const WorkItem& item) {
        Handle64 th{};
        if (!st.resolve_traj_handle(item.traj_logical_id, th)) return;
        TrajectoryPage& tp = st.traj_pages[th.page_idx];
        const uint32_t ts = th.slot_idx;

        if (item.expected_traj_gen != 0 && tp.generation[ts] != item.expected_traj_gen) return;

        const uint32_t reg_id = (tp.primary_region_id[ts] < MAX_REGIONS_V2) ? tp.primary_region_id[ts] : 0u;
        const RegionV2& reg = st.regions[reg_id];

        if (tp.status[ts] == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) {
            if (tp.fork_children_count[ts] >= st.budget.max_weak_forks_per_traj) return;
            uint32_t fpidx = INVALID_U32, fsidx = INVALID_U32;
            if (!detail::alloc_traj_slot(st, fpidx, fsidx)) return;

            if (!st.resolve_traj_handle(item.traj_logical_id, th)) return;
            TrajectoryPage& ptp = st.traj_pages[th.page_idx];
            TrajectoryPage& ftp = st.traj_pages[fpidx];

            const uint64_t fork_id = st.allocate_host_logical_id();
            ftp.logical_id[fsidx] = fork_id;
            ftp.generation[fsidx] = std::max(1u, ftp.generation[fsidx] + 1u);
            ftp.root_act_id[fsidx] = ptp.root_act_id[th.slot_idx];
            ftp.head_act_id[fsidx] = ptp.head_act_id[th.slot_idx];
            ftp.branched_from_act_id[fsidx] = ptp.head_act_id[th.slot_idx]; // Immutable shared ancestry!
            ftp.parent_traj_id[fsidx] = ptp.logical_id[th.slot_idx];
            ftp.converged_into_traj_id[fsidx] = 0;
            ftp.primary_region_id[fsidx] = reg_id;
            ftp.primary_segment_id[fsidx] = ptp.primary_segment_id[th.slot_idx];
            ftp.status[fsidx] = static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE);
            ftp.length[fsidx] = ptp.length[th.slot_idx];
            ftp.horizon_depth[fsidx] = 0;
            ftp.max_horizon_budget[fsidx] = std::max(2u, std::min(st.budget.max_horizon_cap, ptp.max_horizon_budget[th.slot_idx]));
            ftp.revision_count[fsidx] = 0;
            ftp.fork_children_count[fsidx] = 0;
            ftp.created_time[fsidx] = st.native_time;
            ftp.last_active_time[fsidx] = st.native_time;

            ftp.prob_env[fsidx] = sc_clampf(ptp.prob_env[th.slot_idx] * 0.45f, 0.05f, 0.65f);
            ftp.energy[fsidx] = st.cfg.weak_fork_energy;
            ftp.cadence_scale[fsidx] = st.cfg.weak_fork_cadence;
            ftp.priority[fsidx] = sc_clampf(ptp.priority[th.slot_idx] * 0.65f, 0.02f, 0.90f);
            ftp.eligibility[fsidx] = ptp.eligibility[th.slot_idx] * 0.8f;
            ftp.temporal_tau[fsidx] = ptp.temporal_tau[th.slot_idx];
            ftp.depth_lambda[fsidx] = ptp.depth_lambda[th.slot_idx];
            ftp.uncertainty[fsidx] = sc_clampf(ptp.uncertainty[th.slot_idx] + 0.10f, 0.05f, 0.98f);
            ftp.expected_info_gain[fsidx] = sc_clampf(0.35f + 0.45f * ftp.uncertainty[fsidx], 0.0f, 1.0f);
            ftp.next_ready_time[fsidx] = sc_canon_next_ready_time(st.native_time, reg.cadence_rate, ftp.cadence_scale[fsidx]);

            const uint64_t h = detail::mix64(fork_id, ptp.logical_id[th.slot_idx], item.horizon_step);
            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                const float sgn = ((h >> (d & 63u)) & 1ULL) ? 0.16f : -0.16f;
                ftp.z_head[fsidx][d] = ptp.z_head[th.slot_idx][d];
                ftp.z_vel[fsidx][d] = 0.5f * ptp.z_vel[th.slot_idx][d] + sgn;
            }
            std::memcpy(ftp.carried_ctx[fsidx], ptp.carried_ctx[th.slot_idx], sizeof(float) * D_CARRY_V2);
            std::memcpy(ftp.mod_summary[fsidx], ptp.mod_summary[th.slot_idx], sizeof(float) * D_MOD_V2);
            std::memcpy(ftp.last_y_pred[fsidx], ptp.last_y_pred[th.slot_idx], sizeof(float) * D_OUT_V2);
            ftp.active_count++;

            ptp.fork_children_count[th.slot_idx]++;
            st.traj_id_map.insert(Handle64{fork_id, fpidx, fsidx, ftp.generation[fsidx], 0u});
            weak_eval_time_[fork_id] = st.native_time;
            st.stats.weak_forks_spawned++;

            WorkItem prop{};
            prop.op_type = OP_FRONTIER_PROPAGATE;
            prop.dim_group_id = item.dim_group_id;
            prop.segment_id = ftp.primary_segment_id[fsidx];
            prop.region_id = reg_id;
            prop.traj_logical_id = fork_id;
            prop.act_logical_id = ftp.head_act_id[fsidx];
            prop.expected_traj_gen = ftp.generation[fsidx];
            prop.stage_phase = 1;
            prop.ready_time = ftp.next_ready_time[fsidx];
            prop.expire_time = ftp.next_ready_time[fsidx] + 40.0;
            prop.priority = ftp.priority[fsidx];
            prop.prob_env = ftp.prob_env[fsidx];
            detail::enqueue_work_item(st, prop);
            return;
        }

        if (tp.status[ts] != static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) return;

        // Prevent repeated energy decay at identical timestamp
        auto it_eval = weak_eval_time_.find(tp.logical_id[ts]);
        const double prev_eval_t = (it_eval != weak_eval_time_.end()) ? it_eval->second : tp.created_time[ts];
        if (st.native_time > prev_eval_t) {
            tp.energy[ts] = sc_clampf(tp.energy[ts] * 0.90f + 0.08f * tp.expected_info_gain[ts], 0.0f, 1.0f);
            weak_eval_time_[tp.logical_id[ts]] = st.native_time;
        }

        const uint8_t decision = sc_canon_eval_weak_fork_decision(
            tp.energy[ts], tp.prob_env[ts], tp.priority[ts],
            tp.horizon_depth[ts], tp.max_horizon_budget[ts],
            st.cfg.weak_fork_promote_thresh, st.cfg.weak_fork_expire_thresh);

        if (decision == 3u) {
            // Clean terminal horizon transition -> DORMANT (NOT DEAD_END)
            tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::DORMANT);
            tp.generation[ts]++;
            st.traj_id_map.insert(Handle64{tp.logical_id[ts], th.page_idx, ts, tp.generation[ts], 0u});
            return;
        }
        if (decision == 2u) {
            tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED);
            tp.generation[ts]++;
            st.traj_id_map.insert(Handle64{tp.logical_id[ts], th.page_idx, ts, tp.generation[ts], 0u});
            st.stats.weak_forks_expired++;
            return;
        }
        if (decision == 1u) {
            // Promote to primary ACTIVE trajectory + enqueue/accelerate normal continuation
            tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
            tp.cadence_scale[ts] = 1.0f;
            tp.energy[ts] = sc_clampf(std::max(tp.energy[ts], 0.65f), 0.0f, 1.0f);
            st.stats.weak_forks_promoted++;

            bool updated_existing = false;
            for (auto& qit : st.frontier) {
                if (qit.op_type == OP_FRONTIER_PROPAGATE && qit.traj_logical_id == tp.logical_id[ts]) {
                    qit.ready_time = std::min(qit.ready_time, st.native_time);
                    qit.priority = sc_clampf(tp.priority[ts] + 0.15f, 0.1f, 1.0f);
                    qit.expected_traj_gen = tp.generation[ts];
                    updated_existing = true;
                    break;
                }
            }
            if (!updated_existing) {
                WorkItem prom{};
                prom.op_type = OP_FRONTIER_PROPAGATE;
                prom.dim_group_id = item.dim_group_id;
                prom.segment_id = tp.primary_segment_id[ts];
                prom.region_id = reg_id;
                prom.traj_logical_id = tp.logical_id[ts];
                prom.act_logical_id = tp.head_act_id[ts];
                prom.expected_traj_gen = tp.generation[ts];
                prom.stage_phase = 1;
                prom.ready_time = st.native_time;
                prom.expire_time = st.native_time + 30.0;
                prom.priority = sc_clampf(tp.priority[ts] + 0.15f, 0.1f, 1.0f);
                prom.prob_env = tp.prob_env[ts];
                prom.horizon_step = static_cast<uint8_t>(tp.horizon_depth[ts]);
                detail::enqueue_work_item(st, prom);
            }
            return;
        }

        // Check convergence with parent trajectory: allocate a NEW convergence Activation!
        Handle64 pth{};
        if (tp.parent_traj_id[ts] != 0 && st.resolve_traj_handle(tp.parent_traj_id[ts], pth)) {
            TrajectoryPage& ptp = st.traj_pages[pth.page_idx];
            const uint32_t ps = pth.slot_idx;
            if (ptp.status[ps] == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) && tp.horizon_depth[ts] >= 1u) {
                const float aff = sc_geom_affinity(
                    tp.z_head[ts], ptp.z_head[ps], nullptr, st.cfg.spatial_sigma);
                if (aff > 0.78f) {
                    const uint64_t head_A = ptp.head_act_id[ps];
                    const uint64_t head_B = tp.head_act_id[ts];
                    if (head_A != 0 && head_B != 0 && head_A != head_B) {
                        uint32_t capidx = INVALID_U32, casidx = INVALID_U32;
                        if (detail::alloc_act_slot(st, 1, capidx, casidx)) {
                            Handle64 ahA{}, ahB{};
                            const bool hasA = st.resolve_act_handle(head_A, ahA);
                            const bool hasB = st.resolve_act_handle(head_B, ahB);
                            const uint32_t depthA = hasA ? st.act_pages[ahA.page_idx].causal_depth[ahA.slot_idx] : ptp.length[ps];
                            const uint32_t depthB = hasB ? st.act_pages[ahB.page_idx].causal_depth[ahB.slot_idx] : tp.length[ts];

                            const float w_conv = sc_clampf(tp.prob_env[ts] * (0.5f + 0.5f * tp.energy[ts]), 0.05f, 0.45f);
                            for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
                                ptp.carried_ctx[ps][d] = (1.0f - w_conv) * ptp.carried_ctx[ps][d] + w_conv * tp.carried_ctx[ts][d];
                            }
                            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                                ptp.last_y_pred[ps][o] = (1.0f - w_conv) * ptp.last_y_pred[ps][o] + w_conv * tp.last_y_pred[ts][o];
                            }
                            detail::normalize_arr<D_OUT_V2>(ptp.last_y_pred[ps]);
                            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                                ptp.z_head[ps][d] = (1.0f - w_conv) * ptp.z_head[ps][d] + w_conv * tp.z_head[ts][d];
                            }
                            detail::normalize_arr<DIM_TILE>(ptp.z_head[ps]);
                            ptp.prob_env[ps] = sc_clampf(ptp.prob_env[ps] + 0.25f * w_conv * tp.prob_env[ts], 0.01f, 0.99f);
                            ptp.uncertainty[ps] = sc_clampf(ptp.uncertainty[ps] * (1.0f - 0.20f * w_conv), 0.02f, 1.0f);

                            ActivationPage& cap = st.act_pages[capidx];
                            const uint64_t conv_act_id = st.allocate_host_logical_id();
                            cap.logical_id[casidx] = conv_act_id;
                            cap.generation[casidx] = std::max(1u, cap.generation[casidx] + 1u);
                            cap.traj_logical_id[casidx] = ptp.logical_id[ps];
                            cap.parent_act_id[casidx] = head_A;
                            cap.alt_parent_act_id[casidx] = head_B;
                            cap.causal_succ_count[casidx] = 0;
                            cap.orig_node_logical_id[casidx] = hasA ? st.act_pages[ahA.page_idx].orig_node_logical_id[ahA.slot_idx] : 0ULL;
                            cap.orig_geom_version[casidx] = st.geom_version;
                            cap.segment_id[casidx] = ptp.primary_segment_id[ps];
                            cap.law_version[casidx] = st.law_version;
                            cap.causal_depth[casidx] = std::max(depthA, depthB) + 1u;
                            cap.native_time[casidx] = st.native_time;
                            cap.provenance[casidx] = static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE);
                            cap.flags[casidx] = 0;
                            cap.energy[casidx] = std::max(ptp.energy[ps], tp.energy[ts]);
                            cap.phase_re[casidx] = reg.phase_re;
                            cap.phase_im[casidx] = reg.phase_im;
                            cap.prob_env[casidx] = ptp.prob_env[ps];
                            cap.uncertainty[casidx] = ptp.uncertainty[ps];
                            cap.priority[casidx] = ptp.priority[ps];
                            cap.credit_weight[casidx] = 1.0f;
                            std::memcpy(cap.z_geom[casidx], ptp.z_head[ps], sizeof(float) * DIM_TILE);
                            std::memcpy(cap.h_carry[casidx], ptp.carried_ctx[ps], sizeof(float) * D_CARRY_V2);
                            std::memcpy(cap.m_snap[casidx], ptp.mod_summary[ps], sizeof(float) * D_MOD_V2);
                            std::memcpy(cap.y_pred[casidx], ptp.last_y_pred[ps], sizeof(float) * D_OUT_V2);
                            cap.used_count++;
                            st.act_id_map.insert(Handle64{conv_act_id, capidx, casidx, cap.generation[casidx], 0u});

                            detail::append_causal_succ(st, head_A, conv_act_id);
                            detail::append_causal_succ(st, head_B, conv_act_id);
                            ptp.head_act_id[ps] = conv_act_id;
                            ptp.length[ps]++;

                            tp.status[ts] = static_cast<uint8_t>(TrajectoryStatusV2::CONVERGED);
                            tp.converged_into_traj_id[ts] = ptp.logical_id[ps];
                            tp.generation[ts]++;
                            st.traj_id_map.insert(Handle64{tp.logical_id[ts], th.page_idx, ts, tp.generation[ts], 0u});
                            st.stats.convergence_events++;
                            return;
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // OP 5: OP_RETRO_CAUSAL_TRAVERSE (Runnable Backward Credit & Counterfactual)
    // ------------------------------------------------------------------------
    void exec_retro_causal_traverse(ContinuumV2State& st, const WorkItem& item) {
        const uint32_t reg_id = (item.region_id < MAX_REGIONS_V2) ? item.region_id : 0u;
        const uint32_t freeze = detail::effective_freeze_for_region(st, reg_id);

        uint64_t start_act = item.act_logical_id;
        Handle64 th{};
        const bool has_traj = (item.traj_logical_id != 0) && st.resolve_traj_handle(item.traj_logical_id, th);
        if (start_act == 0 && has_traj) {
            start_act = st.traj_pages[th.page_idx].head_act_id[th.slot_idx];
        }
        if (start_act == 0) return;

        struct WalkEntry { uint64_t act_id; uint32_t depth; };
        WalkEntry stack[32]{};
        uint32_t sp = 0;
        stack[sp++] = WalkEntry{start_act, 0u};

        uint64_t visited[32]{};
        uint32_t vis_cnt = 0;
        uint64_t anchor_act_id = start_act;
        float best_anchor_score = -1.0f;
        const uint32_t max_d = std::min<uint32_t>(std::max<uint32_t>(1u, st.cfg.retro_max_depth), 16u);

        while (sp > 0) {
            const WalkEntry cur = stack[--sp];
            bool seen = false;
            for (uint32_t i = 0; i < vis_cnt; ++i) {
                if (visited[i] == cur.act_id) { seen = true; break; }
            }
            if (seen) continue;
            if (vis_cnt < 32u) visited[vis_cnt++] = cur.act_id;

            Handle64 ah{};
            if (!st.resolve_act_handle(cur.act_id, ah)) continue;
            ActivationPage& ap = st.act_pages[ah.page_idx];
            const uint32_t s = ah.slot_idx;

            // INVARIANT: NEVER modify OBSERVED y_outcome!
            // Only credit_weight & revised flag (bit5) may be updated when not frozen.
            if (!(freeze & FREEZE_RETRO_CREDIT)) {
                const float step_decay = std::exp(-0.35f * static_cast<float>(cur.depth));
                ap.credit_weight[s] = sc_clampf(ap.credit_weight[s] * (1.0f - 0.20f * step_decay), 0.05f, 2.0f);
                ap.flags[s] |= ACT_FLAG_REVISED;
            }

            const float cand_score = ap.uncertainty[s] + 0.1f * static_cast<float>(cur.depth);
            if (cand_score > best_anchor_score && ap.parent_act_id[s] != 0) {
                best_anchor_score = cand_score;
                anchor_act_id = cur.act_id;
            }

            if (cur.depth >= max_d) continue;

            const uint64_t p_id = ap.parent_act_id[s];
            const uint64_t alt_p_id = ap.alt_parent_act_id[s];
            const uint64_t cur_node = ap.orig_node_logical_id[s];
            const uint32_t cur_seg = ap.segment_id[s];

            auto process_parent = [&](uint64_t pid) {
                if (pid == 0) return;
                Handle64 pah{};
                if (st.resolve_act_handle(pid, pah)) {
                    const uint64_t p_node = st.act_pages[pah.page_idx].orig_node_logical_id[pah.slot_idx];
                    const uint32_t p_seg = st.act_pages[pah.page_idx].segment_id[pah.slot_idx];
                    // Weaken strictly directed edge (parent_node -> cur_node), leaving reverse untouched!
                    if (!(freeze & FREEZE_RETRO_CREDIT) && !(freeze & FREEZE_EDGES) &&
                        p_node != 0 && cur_node != 0 && p_node != cur_node) {
                        Handle64 eh{};
                        if (detail::find_directed_edge(st, p_node, cur_node, p_seg < MAX_SEGMENTS_V2 ? p_seg : cur_seg, eh)) {
                            EdgePage& ep = st.edge_pages[eh.page_idx];
                            ep.weight[eh.slot_idx] = sc_clampf(ep.weight[eh.slot_idx] * 0.90f, 0.05f, 2.0f);
                            ep.eligibility[eh.slot_idx] = sc_clampf(ep.eligibility[eh.slot_idx] * 0.85f, 0.0f, 1.0f);
                        }
                    }
                    if (sp < 32u) stack[sp++] = WalkEntry{pid, cur.depth + 1u};
                }
            };

            process_parent(p_id);
            process_parent(alt_p_id);
        }

        st.stats.retro_revisions++;
        if (!has_traj) return;

        TrajectoryPage& ptp = st.traj_pages[th.page_idx];
        ptp.revision_count[th.slot_idx]++;

        // Spawn runnable WEAK_SPECULATIVE alternative continuation from anchor_act_id
        if (ptp.fork_children_count[th.slot_idx] < st.budget.max_weak_forks_per_traj) {
            uint32_t fpidx = INVALID_U32, fsidx = INVALID_U32;
            if (!detail::alloc_traj_slot(st, fpidx, fsidx)) return;

            if (!st.resolve_traj_handle(item.traj_logical_id, th)) return;
            TrajectoryPage& parent_tp = st.traj_pages[th.page_idx];
            TrajectoryPage& fork_tp = st.traj_pages[fpidx];
            const uint32_t ps = th.slot_idx;

            const uint64_t fork_id = st.allocate_host_logical_id();
            fork_tp.logical_id[fsidx] = fork_id;
            fork_tp.generation[fsidx] = std::max(1u, fork_tp.generation[fsidx] + 1u);
            fork_tp.root_act_id[fsidx] = parent_tp.root_act_id[ps];
            fork_tp.head_act_id[fsidx] = anchor_act_id;
            fork_tp.branched_from_act_id[fsidx] = anchor_act_id;
            fork_tp.parent_traj_id[fsidx] = parent_tp.logical_id[ps];
            fork_tp.primary_region_id[fsidx] = reg_id;
            fork_tp.primary_segment_id[fsidx] = parent_tp.primary_segment_id[ps];
            fork_tp.status[fsidx] = static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE);
            fork_tp.length[fsidx] = 1;
            fork_tp.horizon_depth[fsidx] = 0;
            fork_tp.max_horizon_budget[fsidx] = 3;
            fork_tp.created_time[fsidx] = st.native_time;
            fork_tp.last_active_time[fsidx] = st.native_time;
            fork_tp.energy[fsidx] = st.cfg.weak_fork_energy;
            fork_tp.cadence_scale[fsidx] = st.cfg.weak_fork_cadence;
            fork_tp.prob_env[fsidx] = sc_clampf(0.35f, 0.05f, 0.65f);
            fork_tp.priority[fsidx] = sc_clampf(parent_tp.priority[ps] + 0.08f, 0.05f, 0.95f);
            fork_tp.uncertainty[fsidx] = 0.55f;
            fork_tp.expected_info_gain[fsidx] = 0.60f;
            fork_tp.temporal_tau[fsidx] = parent_tp.temporal_tau[ps];
            fork_tp.depth_lambda[fsidx] = parent_tp.depth_lambda[ps];

            Handle64 aah{};
            if (st.resolve_act_handle(anchor_act_id, aah)) {
                const ActivationPage& aap = st.act_pages[aah.page_idx];
                std::memcpy(fork_tp.z_head[fsidx], aap.z_geom[aah.slot_idx], sizeof(float) * DIM_TILE);
                std::memcpy(fork_tp.carried_ctx[fsidx], aap.h_carry[aah.slot_idx], sizeof(float) * D_CARRY_V2);
                std::memcpy(fork_tp.mod_summary[fsidx], aap.m_snap[aah.slot_idx], sizeof(float) * D_MOD_V2);
            } else {
                std::memcpy(fork_tp.z_head[fsidx], parent_tp.z_head[ps], sizeof(float) * DIM_TILE);
                std::memcpy(fork_tp.carried_ctx[fsidx], parent_tp.carried_ctx[ps], sizeof(float) * D_CARRY_V2);
            }
            const uint64_t h = detail::mix64(fork_id, anchor_act_id, st.stats.retro_revisions);
            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                fork_tp.z_vel[fsidx][d] = ((h >> (d & 63u)) & 1ULL) ? 0.20f : -0.20f;
            }
            const float eff_cad = std::max(0.05f, st.regions[reg_id].cadence_rate * fork_tp.cadence_scale[fsidx]);
            fork_tp.next_ready_time[fsidx] = sc_canon_next_ready_time(st.native_time, st.regions[reg_id].cadence_rate, fork_tp.cadence_scale[fsidx]);
            (void)eff_cad;
            fork_tp.active_count++;

            parent_tp.fork_children_count[ps]++;
            st.traj_id_map.insert(Handle64{fork_id, fpidx, fsidx, fork_tp.generation[fsidx], 0u});
            weak_eval_time_[fork_id] = st.native_time;
            st.stats.retro_branches_spawned++;
            st.stats.weak_forks_spawned++;

            WorkItem wf{};
            wf.op_type = OP_FRONTIER_PROPAGATE;
            wf.dim_group_id = item.dim_group_id;
            wf.segment_id = fork_tp.primary_segment_id[fsidx];
            wf.region_id = reg_id;
            wf.traj_logical_id = fork_id;
            wf.act_logical_id = anchor_act_id;
            wf.expected_traj_gen = fork_tp.generation[fsidx];
            wf.stage_phase = 1;
            wf.ready_time = fork_tp.next_ready_time[fsidx];
            wf.expire_time = fork_tp.next_ready_time[fsidx] + 35.0;
            wf.priority = fork_tp.priority[fsidx];
            wf.prob_env = fork_tp.prob_env[fsidx];
            detail::enqueue_work_item(st, wf);
        }
    }

    // ------------------------------------------------------------------------
    // OP 6: OP_PLASTICITY_GEOM_UPD (Evidence-Bound Learning & Morpho Proposals)
    // ------------------------------------------------------------------------
    void exec_plasticity_geom_upd(ContinuumV2State& st, const WorkItem& item) {
        // Expire stale PendingPredictions first
        for (auto& pp : st.pending_preds) {
            if (pp.valid && !pp.consumed && (st.native_time - pp.expected_time) > pp.accept_window) {
                pp.valid = 0;
                st.stats.pending_preds_expired++;
            }
        }

        Handle64 ah{};
        if (!st.resolve_act_handle(item.act_logical_id, ah)) return;
        ActivationPage& ap = st.act_pages[ah.page_idx];
        const uint32_t as = ah.slot_idx;

        // Evidence-bound safeguard: NEVER train IMAGINED_FUTURE or WEAK_SPECULATIVE as truth!
        if (ap.is_imagined_page != 0 ||
            ap.provenance[as] != static_cast<uint8_t>(ProvenanceV2::OBSERVED) ||
            (ap.flags[as] & ACT_FLAG_HAS_OUT) == 0) {
            return;
        }

        // Consequence-to-learning handoff: match grounded PendingPrediction awaiting plasticity
        // (pp.consumed was already set to 1 at grounding; match pp.learning_pending != 0!)
        PendingPrediction* matched_pp = nullptr;
        for (auto& pp : st.pending_preds) {
            if (pp.valid != 0 &&
                pp.learning_pending != 0 &&
                pp.pred_act_id == ap.logical_id[as]) {
                if (item.event_correlation_id == 0 || pp.event_correlation_id == item.event_correlation_id) {
                    matched_pp = &pp;
                    break;
                }
            }
        }
        if (matched_pp == nullptr) return;

        float err[D_OUT_V2]{};
        float err_sq = 0.0f;
        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
            err[o] = ap.y_outcome[as][o] - matched_pp->y_pred[o];
            err_sq += err[o] * err[o];
        }
        const float err_norm = std::sqrt(err_sq / static_cast<float>(D_OUT_V2));
        matched_pp->learning_pending = 0;
        matched_pp->valid = 0;
        st.stats.pending_preds_bound++;
        st.err_stats.update(err_norm);

        const uint64_t target_node_id = (item.node_logical_id != 0)
                                            ? item.node_logical_id
                                            : ap.orig_node_logical_id[as];
        Handle64 nh{};
        if (!st.resolve_node_handle(target_node_id, nh, true)) return;
        NodePage& np = st.node_pages[nh.page_idx];
        const uint32_t ns = nh.slot_idx;

        const uint32_t reg_id = (item.region_id < MAX_REGIONS_V2) ? item.region_id : 0u;
        RegionV2& reg = st.regions[reg_id];
        const uint32_t freeze = detail::effective_freeze_for_region(st, reg_id);

        // Regional mod_local & law_mix directly gate learning rate & geometry updates
        const float mod_gain = sc_clampf(
            1.0f + 0.45f * reg.mod_local[MOD_SURPRISE] + 0.30f * reg.mod_local[MOD_SALIENCE] -
            0.25f * reg.mod_local[MOD_HABITUATION], 0.15f, 2.5f);
        const float law_lr_gate = sc_clampf(
            0.55f * reg.law_mix[LAW_PRED_CODE] + 0.30f * reg.law_mix[LAW_FAST_SENS] +
            0.15f * reg.law_mix[LAW_CONSOL_SLOW], 0.10f, 1.5f);
        const float meta_gate = 1.0f / (1.0f + 0.35f * np.meta_tag[ns]);
        const float lr_eff = sc_clampf(reg.lr_scale * mod_gain * law_lr_gate * meta_gate * 0.08f, 0.0f, 0.35f);

        // Canonical 6D regional modulation & native law_logit adaptation (honors FREEZE_LAW_SELECTION)
        const float nov = sc_clampf(err_norm, 0.0f, 1.5f);
        const float sal = sc_clampf(ap.m_snap[as][MOD_SALIENCE], 0.0f, 1.5f);
        const float unc = sc_clampf(ap.uncertainty[as], 0.0f, 1.5f);
        sc_canon_update_region_mod_and_laws(
            reg, err_norm, nov, sal, unc, 0.0f, st.cfg.global_mod_override, freeze);

        // Emit NodeDeltaRecord for canonical commit_deltas()
        NodeDeltaRecord dr{};
        dr.node_logical_id = np.logical_id[ns];
        dr.act_logical_id = ap.logical_id[as];
        dr.lr_eff = lr_eff;
        dr.err_norm = err_norm;
        dr.d_fatigue = 0.04f;
        dr.d_meta_tag = (err_norm > 0.35f) ? -0.05f : 0.03f;

        if (!(freeze & FREEZE_WEIGHTS)) {
            for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                dr.d_y_proto[o] = lr_eff * err[o];
            }
        }
        if (!(freeze & FREEZE_GEOMETRY)) {
            const float geom_gate = lr_eff * (0.40f + 0.60f * reg.law_mix[LAW_GEOM_FLOW]);
            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                dr.d_embed[d] = geom_gate * (ap.z_geom[as][d] - np.embed[ns][d]);
            }
            for (DimGroupPage& dg : st.dim_group_pages) {
                if (dg.node_page_idx != nh.page_idx) continue;
                const uint32_t lim = std::min<uint32_t>(dg.active_dims, DIM_TILE);
                for (uint32_t d = 0; d < lim; ++d) {
                    const float disp = ap.z_geom[as][d] - dg.coords[ns][d];
                    if (dg.group_id > 0) {
                        dg.coords[ns][d] += geom_gate * disp;
                    }
                    dg.velocity[ns][d] = 0.80f * dg.velocity[ns][d] + 0.20f * disp;
                    const float target_prec = 1.0f / std::max(0.05f, disp * disp + 0.25f);
                    dg.diag_precision[ns][d] = sc_clampf(0.90f * dg.diag_precision[ns][d] + 0.10f * target_prec, 0.2f, 4.0f);
                }
                if (dg.group_id > 0) detail::normalize_arr<DIM_TILE>(dg.coords[ns]);
            }
        }
        st.delta_records.push_back(dr);
        ap.stage_completed_mask[as] |= STAGE_PLASTICITY_DONE;

        // Track bimodal error consistency & alternative mode on node
        const float err_cos = detail::cosine_arr<D_OUT_V2>(err, np.mean_err_vec[ns]);
        np.residual_consistency[ns] = 0.80f * np.residual_consistency[ns] + 0.20f * err_cos;
        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
            np.mean_err_vec[ns][o] = 0.85f * np.mean_err_vec[ns][o] + 0.15f * err[o];
        }
        if (!(freeze & FREEZE_WEIGHTS)) {
            if (err_cos < 0.15f && err_norm > 0.28f) {
                for (uint32_t o = 0; o < D_OUT_V2; ++o) {
                    np.y_alt[ns][o] = 0.75f * np.y_alt[ns][o] + 0.25f * ap.y_outcome[as][o];
                }
                detail::normalize_arr<D_OUT_V2>(np.y_alt[ns]);
                np.alt_weight[ns] = sc_clampf(np.alt_weight[ns] + 0.08f, 0.0f, 0.45f);
            } else {
                np.alt_weight[ns] *= 0.97f;
            }
        }

        // Update directed EdgePage eligibility/weight/delta_z (parent_node -> cur_node)
        if (!(freeze & FREEZE_EDGES) && ap.parent_act_id[as] != 0) {
            Handle64 pah{};
            if (st.resolve_act_handle(ap.parent_act_id[as], pah)) {
                const ActivationPage& pap = st.act_pages[pah.page_idx];
                const uint64_t p_node = pap.orig_node_logical_id[pah.slot_idx];
                const uint32_t p_seg = pap.segment_id[pah.slot_idx];
                if (p_node != 0 && p_node != np.logical_id[ns]) {
                    Handle64 eh{};
                    if (detail::find_directed_edge(st, p_node, np.logical_id[ns], p_seg, eh)) {
                        EdgePage& ep = st.edge_pages[eh.page_idx];
                        const float reward = sc_clampf(1.0f - err_norm, -0.5f, 1.0f);
                        ep.weight[eh.slot_idx] = sc_clampf(ep.weight[eh.slot_idx] + 0.05f * reward, 0.05f, 2.0f);
                        ep.eligibility[eh.slot_idx] = sc_clampf(0.85f * ep.eligibility[eh.slot_idx] + 0.15f, 0.0f, 1.0f);
                        if (!(freeze & FREEZE_GEOMETRY)) {
                            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                                const float dz = ap.z_geom[as][d] - pap.z_geom[pah.slot_idx][d];
                                ep.delta_z[eh.slot_idx][d] = 0.85f * ep.delta_z[eh.slot_idx][d] + 0.15f * dz;
                            }
                        }
                        if (ep.kind[eh.slot_idx] == static_cast<uint8_t>(EdgeKindV2::SPECULATIVE_HYPOTHESIS)) {
                            ep.kind[eh.slot_idx] = (ep.src_segment_id[eh.slot_idx] == ep.dst_segment_id[eh.slot_idx])
                                                       ? static_cast<uint8_t>(EdgeKindV2::DIRECTED_TRANSITION)
                                                       : static_cast<uint8_t>(EdgeKindV2::CROSS_SEGMENT_SPARSE);
                        }
                    } else if (!(freeze & FREEZE_MORPHO_TOPO)) {
                        MorphoProposal sp_edge{};
                        sp_edge.kind = MORPHO_SPAWN_EDGE;
                        sp_edge.segment_id = p_seg < MAX_SEGMENTS_V2 ? p_seg : np.segment_id[ns];
                        sp_edge.region_id = reg_id;
                        sp_edge.primary_node_id = p_node;
                        sp_edge.secondary_node_id = np.logical_id[ns];
                        sp_edge.trigger_act_id = ap.logical_id[as];
                        sp_edge.score = sc_clampf(1.0f - err_norm, 0.1f, 1.0f);
                        detail::push_morpho_proposal(st, sp_edge);
                    }
                }
            }
        }

        // Native MorphoProposals from evidence-bound errors
        if (!(freeze & FREEZE_MORPHO_TOPO)) {
            if (np.residual_consistency[ns] < -0.20f && np.err_ema[ns] > 0.26f && np.hit_count[ns] >= 4ULL) {
                MorphoProposal mp{};
                mp.kind = MORPHO_SPLIT_BIMODAL;
                mp.segment_id = np.segment_id[ns];
                mp.region_id = reg_id;
                mp.primary_node_id = np.logical_id[ns];
                mp.trigger_act_id = ap.logical_id[as];
                mp.score = np.err_ema[ns];
                std::memcpy(mp.z_target, ap.z_geom[as], sizeof(float) * DIM_TILE);
                std::memcpy(mp.y_target, ap.y_outcome[as], sizeof(float) * D_OUT_V2);
                detail::push_morpho_proposal(st, mp);
            } else if (err_norm > 0.34f && np.hit_count[ns] >= 3ULL) {
                MorphoProposal mp{};
                mp.kind = MORPHO_SPROUT_SHADOW;
                mp.has_ctx = (ap.flags[as] & ACT_FLAG_HAS_CTX) ? 1 : 0;
                mp.segment_id = np.segment_id[ns];
                mp.region_id = reg_id;
                mp.primary_node_id = np.logical_id[ns];
                mp.trigger_act_id = ap.logical_id[as];
                mp.score = err_norm;
                std::memcpy(mp.z_target, ap.z_geom[as], sizeof(float) * DIM_TILE);
                std::memcpy(mp.x_proto, ap.x_obs[as], sizeof(float) * D_OBS_V2);
                std::memcpy(mp.c_proto, ap.c_obs[as], sizeof(float) * D_CTX_V2);
                std::memcpy(mp.y_target, ap.y_outcome[as], sizeof(float) * D_OUT_V2);
                mp.consequence_mag = ap.consequence_mag[as];
                detail::push_morpho_proposal(st, mp);
            }

            if (!(freeze & FREEZE_DIM_EXPANSION) && err_norm > 0.40f && np.hit_count[ns] >= 8ULL) {
                MorphoProposal mp{};
                mp.kind = MORPHO_EXPAND_DIM;
                mp.segment_id = np.segment_id[ns];
                mp.region_id = reg_id;
                mp.primary_node_id = np.logical_id[ns];
                mp.trigger_act_id = ap.logical_id[as];
                mp.score = err_norm;
                std::memcpy(mp.z_target, ap.z_geom[as], sizeof(float) * DIM_TILE);
                detail::push_morpho_proposal(st, mp);
            }

            if (st.mag_stats.zscore(ap.consequence_mag[as]) > 2.0f && np.hit_count[ns] <= 5ULL) {
                MorphoProposal mp{};
                mp.kind = MORPHO_PIN_EXCEPTION;
                mp.segment_id = np.segment_id[ns];
                mp.region_id = reg_id;
                mp.primary_node_id = np.logical_id[ns];
                mp.trigger_act_id = ap.logical_id[as];
                mp.score = st.mag_stats.zscore(ap.consequence_mag[as]);
                mp.consequence_mag = ap.consequence_mag[as];
                detail::push_morpho_proposal(st, mp);
            }
        }

        // Trigger retrospective credit traversal on surprising contradiction
        if (err_norm > st.cfg.retro_error_thresh && ap.parent_act_id[as] != 0) {
            WorkItem retro{};
            retro.op_type = OP_RETRO_CAUSAL_TRAVERSE;
            retro.dim_group_id = item.dim_group_id;
            retro.segment_id = np.segment_id[ns];
            retro.region_id = reg_id;
            retro.traj_logical_id = ap.traj_logical_id[as];
            retro.act_logical_id = ap.logical_id[as];
            retro.node_logical_id = np.logical_id[ns];
            retro.stage_phase = 1;
            retro.ready_time = st.native_time;
            retro.expire_time = st.native_time + 25.0;
            retro.priority = sc_clampf(err_norm, 0.2f, 1.0f);
            retro.prob_env = ap.prob_env[as];
            retro.is_rare_protected = (st.mag_stats.zscore(ap.consequence_mag[as]) > 1.8f) ? 1 : 0;
            retro.flags = WFLAG_RETRO_CONTRA;
            detail::enqueue_work_item(st, retro);
        }
    }

    // ------------------------------------------------------------------------
    // OP 7: OP_SEGMENT_MSG_DELIVER (Sparse Async Cross-Segment Messages)
    // ------------------------------------------------------------------------
    void exec_segment_msg_deliver(ContinuumV2State& st, const WorkItem& item) {
        auto deliver_msg = [&](SegmentMessageV2& msg) {
            if (!msg.valid || msg.delivery_time > st.native_time) return;
            if (msg.dst_seg < MAX_SEGMENTS_V2) {
                PhysicalSegmentV2& seg = st.segments[msg.dst_seg];
                seg.inbox_energy += msg.weight;
                for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
                    seg.inbox_accum[d] += msg.weight * msg.payload[d];
                }
                seg.last_active_time = st.native_time;
            }
            if (msg.target_traj_id != 0) {
                Handle64 th{};
                if (st.resolve_traj_handle(msg.target_traj_id, th)) {
                    TrajectoryPage& tp = st.traj_pages[th.page_idx];
                    const float w = sc_clampf(msg.weight, 0.05f, 0.50f);
                    for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
                        tp.carried_ctx[th.slot_idx][d] =
                            (1.0f - w) * tp.carried_ctx[th.slot_idx][d] + w * msg.payload[d];
                    }
                    tp.energy[th.slot_idx] = sc_clampf(tp.energy[th.slot_idx] + 0.15f * msg.weight, 0.0f, 1.0f);
                }
            }

            WorkItem wake{};
            wake.op_type = OP_FRONTIER_PROPAGATE;
            wake.dim_group_id = item.dim_group_id;
            wake.segment_id = msg.dst_seg;
            wake.region_id = item.region_id;
            wake.traj_logical_id = msg.target_traj_id;
            wake.act_logical_id = msg.src_act_id;
            wake.ready_time = st.native_time;
            wake.expire_time = st.native_time + 30.0;
            wake.priority = sc_clampf(msg.priority, 0.05f, 1.0f);
            wake.prob_env = 0.5f;
            detail::enqueue_work_item(st, wake);

            msg.valid = 0;
            st.stats.seg_msgs_delivered++;
        };

        if ((item.flags & WFLAG_EXACT_MSG) && item.act_logical_id < st.seg_messages.size()) {
            deliver_msg(st.seg_messages[static_cast<size_t>(item.act_logical_id)]);
            return;
        }
        for (auto& msg : st.seg_messages) {
            if (msg.valid && msg.dst_seg == item.segment_id && msg.delivery_time <= st.native_time) {
                deliver_msg(msg);
            }
        }
    }

    // ------------------------------------------------------------------------
    // OP 8: OP_QUIET_CONSOLIDATE (Stratified SlowManifold + Reactivate + Cold Archive)
    // ------------------------------------------------------------------------
    void exec_quiet_consolidate(ContinuumV2State& st, const WorkItem& item) {
        const uint32_t reg_id = (item.region_id < MAX_REGIONS_V2) ? item.region_id : 0u;
        const uint32_t freeze = detail::effective_freeze_for_region(st, reg_id);

        if (!(freeze & FREEZE_CONSOLIDATION)) {
            sc_canon_update_region_mod_and_laws(
                st.regions[reg_id], 0.0f, 0.0f, 0.10f, 0.10f, 1.0f, st.cfg.global_mod_override, freeze);
        }

        // 1. Stratified SlowManifold consolidation across diverse observed activations
        if (!(freeze & FREEZE_CONSOLIDATION) && !(freeze & FREEZE_WEIGHTS) && !st.act_pages.empty()) {
            uint64_t seen_nodes[16]{};
            uint32_t seen_cnt = 0;
            const uint32_t max_samples = 16u;
            uint32_t samples = 0;

            for (uint32_t p = 0; p < static_cast<uint32_t>(st.act_pages.size()) && samples < max_samples; ++p) {
                const ActivationPage& ap = st.act_pages[p];
                if (ap.is_imagined_page != 0) continue;
                const uint32_t stride = std::max(1u, ACT_PAGE_CAP / 8u);
                const uint32_t start = static_cast<uint32_t>((st.slow_manifold.step_count + st.quiet_cursor + p) % stride);
                for (uint32_t s = start; s < ACT_PAGE_CAP && samples < max_samples; s += stride) {
                    if (ap.logical_id[s] == 0 || (ap.flags[s] & ACT_FLAG_HAS_OUT) == 0) continue;
                    const uint64_t nid = ap.orig_node_logical_id[s];
                    bool dup_node = false;
                    for (uint32_t k = 0; k < seen_cnt; ++k) {
                        if (seen_nodes[k] == nid) { dup_node = true; break; }
                    }
                    if (dup_node && (ap.flags[s] & ACT_FLAG_PINNED_EXC) == 0) continue;
                    if (seen_cnt < 16u) seen_nodes[seen_cnt++] = nid;

                    detail::update_slow_manifold_adam(
                        st.slow_manifold, ap.x_obs[s], ap.c_obs[s], ap.y_outcome[s], st.cfg.quiet_consol_lr);
                    samples++;
                }
            }
        }

        // 2. Endogenous reactivation of dormant / interrupted trajectories
        uint32_t reactivated = 0;
        for (uint32_t p = 0; p < static_cast<uint32_t>(st.traj_pages.size()) && reactivated < 2u; ++p) {
            TrajectoryPage& tp = st.traj_pages[p];
            for (uint32_t s = 0; s < TRAJ_PAGE_CAP && reactivated < 2u; ++s) {
                if (tp.logical_id[s] == 0) continue;
                const uint8_t tst = tp.status[s];
                if (tst != static_cast<uint8_t>(TrajectoryStatusV2::DORMANT) &&
                    tst != static_cast<uint8_t>(TrajectoryStatusV2::INTERRUPTED)) {
                    continue;
                }
                const uint32_t tseg = tp.primary_segment_id[s];
                const float inbox_e = (tseg < MAX_SEGMENTS_V2) ? st.segments[tseg].inbox_energy : 0.0f;
                if (tp.eligibility[s] > 0.12f || tp.cumulative_surprise[s] > 0.20f || inbox_e > 0.15f) {
                    tp.status[s] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
                    tp.horizon_depth[s] = 0;
                    tp.energy[s] = std::max(tp.energy[s], 0.45f);
                    tp.prob_env[s] = std::max(tp.prob_env[s], 0.35f);
                    tp.next_ready_time[s] = st.native_time;

                    Handle64 hah{};
                    if (tp.head_act_id[s] != 0 && st.resolve_act_handle(tp.head_act_id[s], hah)) {
                        st.act_pages[hah.page_idx].flags[hah.slot_idx] |= ACT_FLAG_REACTIVATED;
                    }
                    WorkItem wake{};
                    wake.op_type = OP_FRONTIER_PROPAGATE;
                    wake.dim_group_id = item.dim_group_id;
                    wake.segment_id = tseg;
                    wake.region_id = tp.primary_region_id[s];
                    wake.traj_logical_id = tp.logical_id[s];
                    wake.act_logical_id = tp.head_act_id[s];
                    wake.expected_traj_gen = tp.generation[s];
                    wake.stage_phase = 1;
                    wake.ready_time = st.native_time;
                    wake.expire_time = st.native_time + 30.0;
                    wake.priority = sc_clampf(tp.priority[s] + 0.10f, 0.1f, 0.95f);
                    wake.prob_env = tp.prob_env[s];
                    detail::enqueue_work_item(st, wake);
                    reactivated++;
                }
            }
        }

        // 2b. Reclaim expired / dead-end / converged / stale-dormant trajectory slots when approaching capacity
        if (st.traj_pages.size() >= std::max<uint32_t>(2u, (st.budget.max_traj_pages * 3u) / 4u)) {
            uint32_t reclaimed_trajs = 0;
            for (uint32_t p = 0; p < static_cast<uint32_t>(st.traj_pages.size()) && reclaimed_trajs < 16u; ++p) {
                TrajectoryPage& tp = st.traj_pages[p];
                for (uint32_t s = 0; s < TRAJ_PAGE_CAP && reclaimed_trajs < 16u; ++s) {
                    if (tp.logical_id[s] == 0) continue;
                    const uint8_t tst = tp.status[s];
                    const bool is_terminal =
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED)) ||
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::DEAD_END)) ||
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::CONVERGED));
                    const bool is_stale_dormant =
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::DORMANT)) &&
                        (tp.energy[s] <= st.cfg.weak_fork_expire_thresh) &&
                        ((st.native_time - tp.last_active_time[s]) > 15.0);
                    if (is_terminal || is_stale_dormant) {
                        st.traj_id_map.erase(tp.logical_id[s]);
                        tp.logical_id[s] = 0;
                        tp.status[s] = static_cast<uint8_t>(TrajectoryStatusV2::EMPTY);
                        tp.generation[s]++;
                        if (tp.active_count > 0) tp.active_count--;
                        reclaimed_trajs++;
                    }
                }
            }
        }

        // 3. Hot -> Cold archival into ColdSummaryPage when hot act_pages fill up
        // Explicitly exempts HFLAG_PINNED_EXCEPTION, valid PendingPredictions, and live
        // trajectory root_act_id / head_act_id / branched_from_act_id!
        if (!(freeze & FREEZE_CONSOLIDATION) &&
            st.act_pages.size() >= std::max<uint32_t>(2u, (st.budget.max_act_pages * 3u) / 4u)) {
            std::vector<uint64_t> protected_acts;
            protected_acts.reserve(st.pending_preds.size() + st.traj_pages.size() * 8u);
            for (const auto& pp : st.pending_preds) {
                if (pp.valid && pp.pred_act_id != 0) {
                    protected_acts.push_back(pp.pred_act_id);
                }
            }
            for (const auto& tp : st.traj_pages) {
                for (uint32_t ts = 0; ts < TRAJ_PAGE_CAP; ++ts) {
                    if (tp.logical_id[ts] == 0) continue;
                    const uint8_t tst = tp.status[ts];
                    if (tst == static_cast<uint8_t>(TrajectoryStatusV2::EMPTY) ||
                        tst == static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED)) {
                        continue;
                    }
                    if (tp.root_act_id[ts] != 0) protected_acts.push_back(tp.root_act_id[ts]);
                    if (tp.head_act_id[ts] != 0) protected_acts.push_back(tp.head_act_id[ts]);
                    if (tp.branched_from_act_id[ts] != 0) protected_acts.push_back(tp.branched_from_act_id[ts]);
                }
            }
            std::sort(protected_acts.begin(), protected_acts.end());
            protected_acts.erase(std::unique(protected_acts.begin(), protected_acts.end()), protected_acts.end());

            uint32_t archived = 0;
            for (uint32_t p = 0; p < static_cast<uint32_t>(st.act_pages.size()) && archived < 32u; ++p) {
                ActivationPage& ap = st.act_pages[p];
                for (uint32_t s = 0; s < ACT_PAGE_CAP && archived < 32u; ++s) {
                    const uint64_t aid = ap.logical_id[s];
                    if (aid == 0) continue;

                    // Exempt HFLAG_PINNED_EXCEPTION (both Activation flag & Handle64 flag)
                    if ((ap.flags[s] & ACT_FLAG_PINNED_EXC) != 0) continue;
                    Handle64 ah{};
                    if (st.resolve_act_handle(aid, ah) && (ah.flags & HFLAG_PINNED_EXCEPTION)) continue;

                    // Exempt any valid PendingPrediction or live trajectory root/head/branch ancestor
                    if (std::binary_search(protected_acts.begin(), protected_acts.end(), aid)) {
                        continue;
                    }

                    // Age check before reclaiming
                    if (st.native_time - ap.native_time[s] < 10.0 && ap.is_imagined_page == 0) continue;

                    // Write ColdSummaryPage entry if not purely transient imagined noise
                    if (ap.is_imagined_page == 0 || ap.consequence_mag[s] > 0.1f) {
                        if (st.cold_pages.empty() || st.cold_pages.back().count >= COLD_PAGE_CAP) {
                            if (st.cold_pages.size() < st.budget.max_cold_pages) {
                                ColdSummaryPage cp{};
                                cp.page_idx = static_cast<uint32_t>(st.cold_pages.size());
                                st.cold_pages.push_back(cp);
                            }
                        }
                        if (!st.cold_pages.empty() && st.cold_pages.back().count < COLD_PAGE_CAP) {
                            ColdSummaryPage& cp = st.cold_pages.back();
                            const uint32_t cs = cp.count++;
                            cp.act_logical_id[cs] = aid;
                            cp.traj_logical_id[cs] = ap.traj_logical_id[s];
                            cp.orig_node_logical_id[cs] = ap.orig_node_logical_id[s];
                            cp.orig_geom_version[cs] = ap.orig_geom_version[s];
                            cp.native_time[cs] = ap.native_time[s];
                            cp.provenance[cs] = ap.provenance[s];
                            cp.credit_weight[cs] = ap.credit_weight[s];
                            cp.consequence_mag[cs] = ap.consequence_mag[s];
                            std::memcpy(cp.z_geom[cs], ap.z_geom[s], sizeof(float) * DIM_TILE);
                            std::memcpy(cp.m_snap[cs], ap.m_snap[s], sizeof(float) * D_MOD_V2);
                            std::memcpy(cp.y_outcome[cs], ap.y_outcome[s], sizeof(float) * D_OUT_V2);
                            st.stats.cold_summaries_written++;
                        }
                    }

                    // Reclaim hot slot safely with incremented generation
                    st.act_id_map.erase(aid);
                    ap.logical_id[s] = 0;
                    ap.generation[s]++;
                    if (ap.used_count > 0) ap.used_count--;
                    st.stats.hot_acts_reclaimed++;
                    archived++;
                }
            }
        }

        // 4. Local segment fatigue decay & dormancy proposal check
        const uint32_t seg_id = (item.segment_id < MAX_SEGMENTS_V2)
                                    ? item.segment_id
                                    : static_cast<uint32_t>(st.quiet_cursor % std::max(1u, st.active_segment_count));
        detail::for_each_segment_node_page(st, seg_id, [&](uint32_t pidx) {
            NodePage& np = st.node_pages[pidx];
            for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::ACTIVE)) continue;
                np.fatigue[s] *= 0.92f;
                if (!(freeze & FREEZE_MORPHO_TOPO) &&
                    np.hit_count[s] <= 1ULL &&
                    (st.native_time - np.last_hit_time[s]) > 150.0) {
                    MorphoProposal dp{};
                    dp.kind = MORPHO_DORMANT_PRUNE;
                    dp.segment_id = np.segment_id[s];
                    dp.region_id = reg_id;
                    dp.primary_node_id = np.logical_id[s];
                    dp.score = 0.5f;
                    detail::push_morpho_proposal(st, dp);
                }
            }
        });
    }
};

} // namespace so19::continuum::v2
