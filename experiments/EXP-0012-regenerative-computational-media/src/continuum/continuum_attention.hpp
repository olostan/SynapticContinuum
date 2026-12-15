#ifndef SO19_CONTINUUM_ATTENTION_HPP
#define SO19_CONTINUUM_ATTENTION_HPP
// ============================================================================
// SynapticContinuum — ContinuumCore Attention, Context, Routing & Branching
// ============================================================================
// Implements hardware-localized sparse segment routing, 4-source endogenous
// context reconstruction, O(1)-deduplicated spatial+modulation historical
// associative attention, calibrated probability vs priority separation,
// and coherent multi-horizon future branch generation.
// ============================================================================

#include "continuum_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace so19::continuum {

// ============================================================================
// Inline Math & Geometry Utilities
// ============================================================================
inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

template <int N>
inline float dist2(const std::array<float, N>& a, const std::array<float, N>& b) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

inline bool is_live_node_status(NodeStatus s) {
    return s == NodeStatus::ACTIVE ||
           s == NodeStatus::PROTECTED_EXCEPTION ||
           s == NodeStatus::TENTATIVE_SHADOW;
}

// ============================================================================
// 6. Self-Contained Inline Slow Bilinear Manifold Evaluator
// ============================================================================
inline std::array<float, D_OUT> slow_manifold_eval_inline(
    const SlowManifold& sm,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs) {
    std::array<float, SLOW_RANK> z{};
    for (int r = 0; r < SLOW_RANK; ++r) {
        float ax = dot<D_OBS>(sm.V[r], x_obs);
        float ac = dot<D_CTX>(sm.W[r], c_obs);
        z[r] = ax * ac;
    }
    std::array<float, D_OUT> y{};
    for (int o = 0; o < D_OUT; ++o) {
        y[o] = sm.b[o] + dot<SLOW_RANK>(sm.U[o], z);
    }
    return y;
}

// Canonical query projection into D_EMBED for coarse O(MAX_SEGMENTS) routing
inline std::array<float, D_EMBED> project_query_embed(
    const ContinuumState& st,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs) {
    std::array<float, D_EMBED> q{};
    for (int i = 0; i < D_EMBED; ++i) {
        q[i] = x_obs[i % D_OBS] + 0.5f * x_obs[(i + D_EMBED) % D_OBS] +
               0.5f * c_obs[i % D_CTX];
    }
    if (st.slow_manifold.maturity > 0.05f && norm2<D_CTX>(c_obs) > 1e-5f) {
        auto y_sm = slow_manifold_eval_inline(st.slow_manifold, x_obs, c_obs);
        float alpha = clampf(0.35f * st.slow_manifold.maturity, 0.0f, 0.35f);
        for (int i = 0; i < D_EMBED; ++i) {
            q[i] = (1.0f - alpha) * q[i] + alpha * y_sm[i % D_OUT];
        }
    }
    normalize_inplace<D_EMBED>(q);
    return q;
}

// ============================================================================
// 1. Hardware-Localized Sparse Segment Routing — O(MAX_SEGMENTS) ONLY!
// ============================================================================
inline void select_active_segments(
    ContinuumState& st,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    std::vector<uint32_t>& out_segs) {
    out_segs.clear();

    const int k = std::clamp(st.cfg.k_active_segments, 1, MAX_SEGMENTS);
    const std::array<float, D_EMBED> q_embed = project_query_embed(st, x_obs, c_obs);
    const bool has_ambient = norm2<D_CARRY>(st.ambient_ctx) > 1e-6f;

    struct SegCandidate {
        uint32_t seg_id = 0;
        float score = -1e9f;
        bool populated = false;
    };
    std::array<SegCandidate, MAX_SEGMENTS> cands{};

    uint32_t last_seg = MAX_SEGMENTS;
    if (st.last_act_id != 0) {
        if (const Activation* prev = st.find_activation(st.last_act_id, st.last_act_slot)) {
            if (prev->segment_id < static_cast<uint32_t>(MAX_SEGMENTS)) {
                last_seg = prev->segment_id;
            }
        }
    }

    // Score strictly the MAX_SEGMENTS centroids + delivered cross-segment inbox_energy
    for (uint32_t s = 0; s < static_cast<uint32_t>(MAX_SEGMENTS); ++s) {
        PhysicalSegment& seg = st.segments[s];
        const bool has_centroid = norm2<D_EMBED>(seg.centroid) > 1e-6f;
        const bool populated = (seg.active_node_count > 0) || (seg.inbox_energy > 1e-5f);

        float centroid_score = 0.0f;
        if (has_centroid) {
            float cos_c = cosine_sim<D_EMBED>(q_embed, seg.centroid);
            float d2_c = dist2<D_EMBED>(q_embed, seg.centroid);
            centroid_score = 1.25f * cos_c - 0.25f * d2_c;
        }

        float inbox_align = 0.0f;
        if (seg.inbox_energy > 1e-6f && has_ambient && norm2<D_CARRY>(seg.inbox_accum) > 1e-6f) {
            inbox_align = std::max(0.0f, cosine_sim<D_CARRY>(st.ambient_ctx, seg.inbox_accum));
        }

        // Combine centroid affinity, delivered cross-segment inbox energy, activity & continuity
        float score = centroid_score
                    + 0.85f * seg.inbox_energy
                    + 0.35f * inbox_align
                    + 0.20f * clampf(seg.activity_energy, 0.0f, 2.0f)
                    + (s == last_seg ? 0.15f : 0.0f)
                    + (populated ? 0.50f : -1.0f);

        seg.last_active_score = score;
        cands[s] = SegCandidate{s, score, populated};
    }

    std::sort(cands.begin(), cands.end(), [](const SegCandidate& a, const SegCandidate& b) {
        if (a.populated != b.populated) return a.populated > b.populated;
        if (a.score != b.score) return a.score > b.score;
        return a.seg_id < b.seg_id;
    });

    out_segs.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        uint32_t sid = cands[static_cast<size_t>(i)].seg_id;
        out_segs.push_back(sid);
        st.segments[sid].last_active_tick = st.tick;
    }
}

// ============================================================================
// 2. Four-Source Endogenous Context Reconstruction
// ============================================================================
inline std::array<float, D_CARRY> reconstruct_context(
    const ContinuumState& st,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    const Activation* parent_act) {
    // (a) Carried history from parent activation, trajectory & previous visited node
    std::array<float, D_CARRY> src_carried{};
    bool has_carried = false;
    if (parent_act != nullptr && parent_act->act_id != 0) {
        has_carried = true;
        for (int i = 0; i < D_CARRY; ++i) {
            src_carried[i] = parent_act->h_carry[i];
        }
        if (const Trajectory* tr = st.find_trajectory(parent_act->traj_id)) {
            if (norm2<D_CARRY>(tr->carried_ctx) > 1e-6f) {
                for (int i = 0; i < D_CARRY; ++i) {
                    src_carried[i] = 0.70f * src_carried[i] + 0.30f * tr->carried_ctx[i];
                }
            }
        }
        // Convergent trajectory secondary predecessor if present
        if (parent_act->alt_parent_act_id != 0) {
            if (const Activation* alt_p = st.find_activation(parent_act->alt_parent_act_id)) {
                for (int i = 0; i < D_CARRY; ++i) {
                    src_carried[i] += 0.20f * alt_p->h_carry[i];
                }
            }
        }
        // Previous visited node structural signature
        uint32_t prev_nid = st.resolve_node_id(parent_act->node_id);
        if (prev_nid < static_cast<uint32_t>(MAX_NODES) &&
            st.nodes[prev_nid].status != NodeStatus::UNUSED) {
            const Node& pnd = st.nodes[prev_nid];
            for (int i = 0; i < D_CARRY; ++i) {
                src_carried[i] += 0.25f * pnd.embed[i % D_EMBED] +
                                  0.15f * pnd.y_proto[i % D_OUT];
            }
        }
        normalize_inplace<D_CARRY>(src_carried);
    }

    // (b) Global ambient context + active regional ambient_state
    std::array<float, D_CARRY> src_ambient = st.ambient_ctx;
    std::array<float, D_CARRY> reg_accum{};
    float reg_w_sum = 0.0f;
    for (int r = 0; r < MAX_REGIONS; ++r) {
        const Region& reg = st.regions[r];
        float rn = norm2<D_CARRY>(reg.ambient_state);
        if (reg.update_count > 0 || rn > 1e-6f) {
            float rw = (1.0f + 0.1f * clampf(reg.tau_sens, 0.1f, 5.0f));
            for (int i = 0; i < D_CARRY; ++i) {
                reg_accum[i] += rw * reg.ambient_state[i];
            }
            reg_w_sum += rw;
        }
    }
    if (reg_w_sum > 1e-6f) {
        float inv_r = 1.0f / reg_w_sum;
        for (int i = 0; i < D_CARRY; ++i) {
            src_ambient[i] = 0.55f * src_ambient[i] + 0.45f * (reg_accum[i] * inv_r);
        }
    }
    normalize_inplace<D_CARRY>(src_ambient);

    // (c) Current multidimensional modulation (global_mod + regional mod_local)
    std::array<float, D_CARRY> src_mod{};
    const float mod_scale = clampf(st.cfg.global_mod_override, 0.0f, 3.0f);
    for (int i = 0; i < D_CARRY; ++i) {
        int m_idx = i % D_MOD;
        float reg_m = 0.0f;
        if (reg_w_sum > 1e-6f) {
            for (int r = 0; r < MAX_REGIONS; ++r) {
                reg_m += st.regions[r].mod_local[m_idx];
            }
            reg_m /= static_cast<float>(MAX_REGIONS);
        }
        src_mod[i] = mod_scale * (0.75f * st.global_mod[m_idx] + 0.25f * reg_m);
    }
    normalize_inplace<D_CARRY>(src_mod);

    // (d) Dormant learned organization from matching node prototypes (top-3)
    const bool c_present = norm2<D_CTX>(c_obs) > 1e-5f;
    struct ProtoMatch {
        uint32_t nid = 0;
        float score = -1e9f;
    };
    std::array<ProtoMatch, 3> top_protos{};
    int found_protos = 0;

    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_NODES); ++i) {
        const Node& nd = st.nodes[i];
        if (nd.status == NodeStatus::UNUSED || nd.status == NodeStatus::MERGED_TOMBSTONE) {
            continue;
        }
        float d2 = dist2<D_OBS>(x_obs, nd.w_x);
        if (c_present && nd.has_ctx) {
            d2 += 0.75f * dist2<D_CTX>(c_obs, nd.w_c);
        }
        // Dormant or consolidated learned prototypes carry valid structural memory
        float dormant_bonus = (nd.status == NodeStatus::DORMANT) ? 0.05f : 0.0f;
        float score = -d2 + 0.15f * clampf(nd.maturity + nd.meta_tag, 0.0f, 2.0f) + dormant_bonus;

        if (found_protos < 3) {
            top_protos[found_protos++] = ProtoMatch{i, score};
            for (int k = found_protos - 1; k > 0 && top_protos[k].score > top_protos[k - 1].score; --k) {
                std::swap(top_protos[k], top_protos[k - 1]);
            }
        } else if (score > top_protos[2].score) {
            top_protos[2] = ProtoMatch{i, score};
            for (int k = 2; k > 0 && top_protos[k].score > top_protos[k - 1].score; --k) {
                std::swap(top_protos[k], top_protos[k - 1]);
            }
        }
    }

    std::array<float, D_CARRY> src_dormant{};
    if (found_protos > 0) {
        float max_sc = top_protos[0].score;
        float w_sum = 0.0f;
        for (int k = 0; k < found_protos; ++k) {
            float w = std::exp(clampf(top_protos[k].score - max_sc, -12.0f, 0.0f));
            const Node& nd = st.nodes[top_protos[k].nid];
            for (int d = 0; d < D_CARRY; ++d) {
                float proto_val = 0.50f * nd.embed[d % D_EMBED] +
                                  0.30f * nd.y_proto[d % D_OUT] +
                                  (nd.has_ctx ? 0.20f * nd.w_c[d % D_CTX] : 0.0f);
                src_dormant[d] += w * proto_val;
            }
            w_sum += w;
        }
        if (w_sum > 1e-6f) {
            float inv_w = 1.0f / w_sum;
            for (int d = 0; d < D_CARRY; ++d) src_dormant[d] *= inv_w;
        }
        normalize_inplace<D_CARRY>(src_dormant);
    }

    // Fuse the 4 context sources (plus current observed cue when present)
    std::array<float, D_CARRY> out{};
    const float w_a = has_carried ? 0.44f : 0.0f;
    const float w_b = has_carried ? 0.20f : 0.36f;
    const float w_c = has_carried ? 0.12f : 0.18f;
    const float w_d = has_carried ? 0.24f : 0.46f;

    for (int d = 0; d < D_CARRY; ++d) {
        float cue = c_present ? (0.15f * c_obs[d % D_CTX]) : 0.0f;
        out[d] = w_a * src_carried[d] +
                 w_b * src_ambient[d] +
                 w_c * src_mod[d] +
                 w_d * src_dormant[d] +
                 cue;
    }
    normalize_inplace<D_CARRY>(out);
    return out;
}

// ============================================================================
// 3. AttentionResult Struct
// ============================================================================
struct AttentionResult {
    std::array<float, D_OUT> y_attn_1{};
    std::array<float, D_OUT> y_attn_2{};
    float p_mode1 = 0.5f;
    float uncertainty = 1.0f;
    float priority = 0.0f;
    uint32_t best_node_id = 0;
    float best_node_dist2 = 1e9f;
    uint32_t matched_hist_count = 0;
    uint32_t spatial_neighbor_hits = 0;
    float mod_match_score = 0.0f;
    bool valid = false;
};

// ============================================================================
// 4. Historical Associative Attention (Spatial + Mod + O(1) Stamp Dedup)
// ============================================================================
inline AttentionResult historical_associative_attention(
    ContinuumState& st,
    const std::vector<uint32_t>& active_segs,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    const std::array<float, D_CARRY>& ctx_carry,
    bool c_present) {
    AttentionResult res{};

    std::array<bool, MAX_SEGMENTS> seg_active{};
    if (active_segs.empty()) {
        seg_active.fill(true);
    } else {
        for (uint32_t sid : active_segs) {
            if (sid < static_cast<uint32_t>(MAX_SEGMENTS)) seg_active[sid] = true;
        }
    }

    // 4a. Find best matching live node within active_segs (resolving via resolve_node_id)
    uint32_t best_nid = static_cast<uint32_t>(MAX_NODES);
    float best_d2 = 1e9f;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_NODES); ++i) {
        uint32_t nid = st.resolve_node_id(i);
        if (nid != i || nid >= static_cast<uint32_t>(MAX_NODES)) continue;
        const Node& nd = st.nodes[nid];
        if (!is_live_node_status(nd.status)) continue;
        if (nd.segment_id >= static_cast<uint32_t>(MAX_SEGMENTS) || !seg_active[nd.segment_id]) continue;

        float d2 = dist2<D_OBS>(x_obs, nd.w_x);
        if (c_present && nd.has_ctx) {
            d2 += dist2<D_CTX>(c_obs, nd.w_c);
        }
        if (d2 < best_d2) {
            best_d2 = d2;
            best_nid = nid;
        }
    }

    if (best_nid >= static_cast<uint32_t>(MAX_NODES)) {
        // Cold-start fallback: evaluate slow manifold if mature, otherwise neutral uncertainty
        if (c_present && st.slow_manifold.maturity > 0.05f) {
            res.y_attn_1 = slow_manifold_eval_inline(st.slow_manifold, x_obs, c_obs);
            res.y_attn_2 = res.y_attn_1;
        }
        res.p_mode1 = 0.5f;
        res.uncertainty = 1.0f;
        res.priority = clampf(0.45f + 0.35f * std::max(0.0f, st.global_mod[MOD_NOVELTY]), 0.01f, 1.0f);
        return res;
    }

    res.valid = true;
    res.best_node_id = best_nid;
    res.best_node_dist2 = best_d2;
    const Node& anchor = st.nodes[best_nid];

    // 4b. Find K_SPATIAL nearest active nodes in acquired embed[D_EMBED] geometry
    struct SpatialCand {
        uint32_t nid = 0;
        float d_embed2 = 0.0f;
        float weight = 1.0f;
        bool is_neighbor = false;
    };
    std::vector<SpatialCand> query_nodes;
    query_nodes.push_back(SpatialCand{best_nid, 0.0f, 1.0f, false});

    const int k_spatial = st.cfg.enable_spatial_attention
                        ? std::max(0, st.cfg.k_spatial_neighbors)
                        : 0;
    if (k_spatial > 0) {
        std::vector<SpatialCand> nb_cands;
        nb_cands.reserve(32);
        const float sigma = std::max(1e-3f, st.cfg.spatial_sigma);
        const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);

        for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_NODES); ++i) {
            uint32_t nid = st.resolve_node_id(i);
            if (nid != i || nid == best_nid || nid >= static_cast<uint32_t>(MAX_NODES)) continue;
            const Node& nd = st.nodes[nid];
            if (!is_live_node_status(nd.status)) continue;
            if (nd.segment_id >= static_cast<uint32_t>(MAX_SEGMENTS) || !seg_active[nd.segment_id]) continue;

            float de2 = dist2<D_EMBED>(anchor.embed, nd.embed);
            float sw = std::exp(-de2 * inv_2sigma2);
            nb_cands.push_back(SpatialCand{nid, de2, sw, true});
        }
        std::sort(nb_cands.begin(), nb_cands.end(), [](const SpatialCand& a, const SpatialCand& b) {
            return a.d_embed2 < b.d_embed2;
        });
        const int take = std::min(k_spatial, static_cast<int>(nb_cands.size()));
        for (int i = 0; i < take; ++i) {
            query_nodes.push_back(nb_cands[static_cast<size_t>(i)]);
        }
    }

    // 4c. Advance O(1) deduplication stamp (handle wrap-around safely)
    st.current_stamp++;
    if (st.current_stamp == 0) {
        st.seen_stamp.fill(0);
        st.current_stamp = 1;
    }

    struct RetrievedItem {
        std::array<float, D_OUT> y{};
        float weight = 0.0f;
        float c_sim = 0.0f;
        float mag = 1.0f;
        float credit = 1.0f;
    };
    std::vector<RetrievedItem> items;
    items.reserve(query_nodes.size() * static_cast<size_t>(MAX_NODE_REFS));

    const bool has_carry = norm2<D_CARRY>(ctx_carry) > 1e-5f;
    float mod_score_num = 0.0f;
    float mod_score_den = 0.0f;
    float neighbor_hit_total = 0.0f;
    float max_c_match = 0.0f;

    // 4d. Iterate bounded hist_refs of anchor + spatial neighbors with O(1) stamp dedup
    for (const SpatialCand& sc : query_nodes) {
        uint32_t nid = st.resolve_node_id(sc.nid);
        if (nid >= static_cast<uint32_t>(MAX_NODES)) continue;
        const Node& nd = st.nodes[nid];
        if (sc.is_neighbor) {
            neighbor_hit_total += static_cast<float>(nd.hit_count);
        }

        const uint32_t n_refs = std::min<uint32_t>(nd.ref_count, static_cast<uint32_t>(MAX_NODE_REFS));
        const float spread2 = std::max(0.04f, nd.spread_ema * nd.spread_ema);

        for (uint32_t r = 0; r < n_refs; ++r) {
            const NodeRefEntry& ref = nd.hist_refs[r];
            if (ref.act_id == 0) continue;

            const Activation* act = st.find_activation(ref.act_id, ref.slab_slot);
            if (act == nullptr || act->act_id != ref.act_id || !act->has_outcome) continue;

            const uint32_t slot = static_cast<uint32_t>(act - st.act_slab.data());
            if (slot >= static_cast<uint32_t>(MAX_ACTIVATIONS)) continue;
            if (st.seen_stamp[slot] == st.current_stamp) continue; // O(1) deduplication!
            st.seen_stamp[slot] = st.current_stamp;

            if (act->credit_weight <= 1e-4f) continue;

            float dx2_act = dist2<D_OBS>(x_obs, act->x_obs);
            float w_x = std::exp(-dx2_act / (2.0f * spread2));

            float w_c = 1.0f;
            float c_cos = 0.0f;
            if (c_present) {
                if (act->has_ctx) {
                    float dc2_act = dist2<D_CTX>(c_obs, act->c_obs);
                    w_c = std::exp(-dc2_act / 0.30f);
                    c_cos = cosine_sim<D_CTX>(c_obs, act->c_obs);
                    if (c_cos > max_c_match) max_c_match = c_cos;
                } else {
                    w_c = 0.35f;
                }
            }

            float w_carry = 0.65f;
            if (has_carry && norm2<D_CARRY>(act->h_carry) > 1e-5f) {
                float h_cos = cosine_sim<D_CARRY>(ctx_carry, act->h_carry);
                w_carry = std::exp(1.5f * (h_cos - 1.0f));
            }

            // Modulation-conditioned retrieval comparing historical m_snap with global_mod
            float m_cos = cosine_sim<D_MOD>(st.global_mod, act->m_snap);
            float w_mod = std::exp(clampf(st.cfg.mod_retrieval_gain * m_cos, -2.0f, 2.0f));

            float base_w = sc.weight * w_x * w_c * w_carry * act->credit_weight;
            float total_w = base_w * w_mod;
            if (total_w <= 1e-7f) continue;

            mod_score_num += base_w * m_cos;
            mod_score_den += base_w;

            res.matched_hist_count++;
            if (sc.is_neighbor) res.spatial_neighbor_hits++;

            items.push_back(RetrievedItem{
                act->y_outcome,
                total_w,
                c_cos,
                act->consequence_mag,
                act->credit_weight
            });
        }
    }

    res.mod_match_score = (mod_score_den > 1e-6f) ? (mod_score_num / mod_score_den) : 0.0f;

    // 4e. Local prototype + subspace prediction as complementary structural anchor
    std::array<float, D_OUT> y_local = anchor.y_proto;
    {
        std::array<float, D_OBS> dx{};
        for (int d = 0; d < D_OBS; ++d) dx[d] = x_obs[d] - anchor.w_x[d];
        const int ldim = std::clamp(anchor.local_dim, 0, D_LOCAL_MAX);
        for (int k = 0; k < ldim; ++k) {
            float proj = dot<D_OBS>(anchor.subspace[k], dx);
            for (int o = 0; o < D_OUT; ++o) {
                y_local[o] += anchor.W_local[o][k] * proj;
            }
        }
    }

    // 4f. Two-mode outcome clustering for bimodal disambiguation (y_attn_1 vs y_attn_2)
    float w1_sum = 0.0f;
    float w2_sum = 0.0f;
    std::array<float, D_OUT> y1_acc{};
    std::array<float, D_OUT> y2_acc{};
    float mag_w_sum = 0.0f;
    float total_w_sum = 0.0f;

    if (!items.empty()) {
        size_t best_idx = 0;
        for (size_t i = 1; i < items.size(); ++i) {
            if (items[i].weight > items[best_idx].weight) best_idx = i;
        }
        const std::array<float, D_OUT> seed1 = items[best_idx].y;

        size_t alt_idx = items.size();
        float best_alt_score = 0.0f;
        for (size_t i = 0; i < items.size(); ++i) {
            float sim1 = cosine_sim<D_OUT>(items[i].y, seed1);
            if (sim1 < 0.60f) {
                float sc = items[i].weight * (1.0f - sim1);
                if (sc > best_alt_score) {
                    best_alt_score = sc;
                    alt_idx = i;
                }
            }
        }

        const bool has_seed2 = (alt_idx < items.size());
        const std::array<float, D_OUT> seed2 = has_seed2 ? items[alt_idx].y : seed1;

        for (const RetrievedItem& it : items) {
            total_w_sum += it.weight;
            mag_w_sum += it.weight * it.mag;
            if (!has_seed2 || cosine_sim<D_OUT>(it.y, seed1) >= cosine_sim<D_OUT>(it.y, seed2)) {
                w1_sum += it.weight;
                for (int o = 0; o < D_OUT; ++o) y1_acc[o] += it.weight * it.y[o];
            } else {
                w2_sum += it.weight;
                for (int o = 0; o < D_OUT; ++o) y2_acc[o] += it.weight * it.y[o];
            }
        }
    }

    if (w1_sum > 1e-6f) {
        float inv1 = 1.0f / w1_sum;
        for (int o = 0; o < D_OUT; ++o) res.y_attn_1[o] = y1_acc[o] * inv1;
    } else {
        res.y_attn_1 = y_local;
    }

    if (w2_sum > 1e-6f) {
        float inv2 = 1.0f / w2_sum;
        for (int o = 0; o < D_OUT; ++o) res.y_attn_2[o] = y2_acc[o] * inv2;
    } else if (anchor.alt_weight > 0.05f && norm2<D_OUT>(anchor.y_alt) > 1e-5f) {
        res.y_attn_2 = anchor.y_alt;
        w2_sum = anchor.alt_weight * std::max(0.25f, w1_sum);
    } else {
        res.y_attn_2 = res.y_attn_1;
    }

    // Blend SlowManifold when context is present and historical context match is sparse (compositional held-out)
    if (c_present && st.slow_manifold.maturity > 0.05f) {
        auto y_sm = slow_manifold_eval_inline(st.slow_manifold, x_obs, c_obs);
        float hist_conf = clampf(total_w_sum * (0.25f + 0.75f * std::max(0.0f, max_c_match)), 0.0f, 1.0f);
        if (anchor.status == NodeStatus::PROTECTED_EXCEPTION && best_d2 < 0.35f) {
            hist_conf = std::max(hist_conf, 0.92f);
        }
        float sm_blend = clampf((1.0f - hist_conf) * st.slow_manifold.maturity, 0.0f, 0.85f);
        for (int o = 0; o < D_OUT; ++o) {
            res.y_attn_1[o] = (1.0f - sm_blend) * res.y_attn_1[o] + sm_blend * y_sm[o];
        }
    }

    // 4g. Calibrated environmental probability p_mode1 (empirical frequency, NO hardcoded 0.03!)
    const float modal_ratio = (w1_sum + w2_sum > 1e-6f)
                            ? (w1_sum / (w1_sum + w2_sum))
                            : 0.5f;
    const uint64_t denom_acts = std::max<uint64_t>(1ULL, st.metrics.total_activations);
    float emp_p = modal_ratio;

    if (anchor.status == NodeStatus::PROTECTED_EXCEPTION) {
        // Empirical base rate of this rare exception in observed experience
        float global_emp = static_cast<float>(anchor.hit_count) / static_cast<float>(denom_acts);
        float local_denom = static_cast<float>(anchor.hit_count) + neighbor_hit_total;
        float local_emp = (local_denom > 1.0f)
                        ? (static_cast<float>(anchor.hit_count) / local_denom)
                        : global_emp;
        emp_p = 0.5f * global_emp + 0.5f * local_emp;
    } else if (!c_present) {
        // Ambiguous absent context: probability reflects empirical modal balance
        emp_p = modal_ratio;
    } else {
        // Context-conditioned match: empirical consistency tempered by distance & node error
        float fit_conf = std::exp(-0.35f * best_d2);
        emp_p = modal_ratio * (0.55f + 0.45f * fit_conf) * (1.0f - 0.25f * clampf(anchor.err_ema, 0.0f, 1.0f));
    }
    res.p_mode1 = clampf(emp_p, 0.001f, 0.999f);

    // 4h. Separate calibrated epistemic uncertainty & internal exploration priority
    float mode_entropy_proxy = 4.0f * modal_ratio * (1.0f - modal_ratio); // 1.0 at 50/50, 0.0 at unimodal
    float dist_unc = 1.0f - std::exp(-0.6f * best_d2);
    float err_unc = clampf(anchor.err_ema, 0.0f, 1.0f);
    res.uncertainty = clampf(0.45f * mode_entropy_proxy + 0.30f * dist_unc + 0.25f * err_unc, 0.0f, 1.5f);

    // Priority uses Welford mag_stats.zscore + err_stats.zscore + surprise/uncertainty
    // (explicitly decoupled from environmental probability p_mode1!)
    const float avg_mag = (total_w_sum > 1e-6f) ? (mag_w_sum / total_w_sum) : anchor.mag_ema;
    const float mag_z = st.mag_stats.zscore(avg_mag);
    const float err_z = st.err_stats.zscore(anchor.err_ema);
    const float mod_sal = std::max(0.0f, st.global_mod[MOD_SALIENCE]);
    const float mod_sur = std::max(0.0f, st.global_mod[MOD_SURPRISE]);

    float raw_prio = 0.18f
                   + 0.32f * sigmoidf(mag_z - 0.5f)
                   + 0.22f * clampf(res.uncertainty, 0.0f, 1.0f)
                   + 0.14f * sigmoidf(err_z)
                   + 0.08f * clampf(mod_sal, 0.0f, 1.5f)
                   + 0.06f * clampf(mod_sur, 0.0f, 1.5f);
    res.priority = clampf(raw_prio, 0.01f, 1.0f);

    return res;
}

// ============================================================================
// 5. Coherent Multi-Horizon Future Branch Generation (K_BRANCHES = 3)
// ============================================================================
inline void generate_multihorizon_branches(
    ContinuumState& st,
    Trajectory* traj,
    uint32_t start_nid,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    const AttentionResult& attn) {
    if (traj == nullptr) return;
    for (int b = 0; b < K_BRANCHES; ++b) {
        traj->future_branches[b] = FutureBranch{};
    }

    start_nid = st.resolve_node_id(start_nid);
    if (start_nid >= static_cast<uint32_t>(MAX_NODES)) return;

    const bool c_present = norm2<D_CTX>(c_obs) > 1e-5f;
    const bool has_traj_carry = norm2<D_CARRY>(traj->carried_ctx) > 1e-5f;

    // 5a. Gather causal successor chains starting from start_nid's bounded hist_refs
    struct CausalChain {
        std::array<uint32_t, K_HORIZONS> nids{};
        std::array<std::array<float, D_OUT>, K_HORIZONS> ys{};
        std::array<bool, K_HORIZONS> has_y{};
        float score = 0.0f;
        float min_credit = 1.0f;
    };
    std::vector<CausalChain> chains;
    const Node& start_nd = st.nodes[start_nid];
    const uint32_t n_refs = std::min<uint32_t>(start_nd.ref_count, static_cast<uint32_t>(MAX_NODE_REFS));
    for (uint32_t r = 0; r < n_refs; ++r) {
        const NodeRefEntry& ref = start_nd.hist_refs[r];
        if (ref.act_id == 0) continue;
        const Activation* a0 = st.find_activation(ref.act_id, ref.slab_slot);
        if (a0 == nullptr || a0->act_id != ref.act_id) continue;

        CausalChain ch{};
        ch.min_credit = a0->credit_weight;
        float match = a0->credit_weight;
        if (has_traj_carry && norm2<D_CARRY>(a0->h_carry) > 1e-5f) {
            match *= std::exp(1.2f * (cosine_sim<D_CARRY>(traj->carried_ctx, a0->h_carry) - 1.0f));
        }
        if (c_present && a0->has_ctx) {
            match *= std::exp(0.8f * (cosine_sim<D_CTX>(c_obs, a0->c_obs) - 1.0f));
        }

        const Activation* cur_a = a0;
        int depth_found = 0;
        for (int h = 0; h < K_HORIZONS; ++h) {
            const Activation* nxt = st.find_activation(cur_a->act_id + 1);
            if (nxt == nullptr || nxt->traj_id != cur_a->traj_id ||
                nxt->parent_act_id != cur_a->act_id) {
                break;
            }
            ch.nids[h] = st.resolve_node_id(nxt->node_id);
            if (nxt->has_outcome) {
                ch.ys[h] = nxt->y_outcome;
                ch.has_y[h] = true;
            } else {
                ch.ys[h] = nxt->y_pred;
                ch.has_y[h] = norm2<D_OUT>(nxt->y_pred) > 1e-6f;
            }
            ch.min_credit = std::min(ch.min_credit, nxt->credit_weight);
            cur_a = nxt;
            depth_found++;
        }
        if (depth_found > 0) {
            ch.score = match * static_cast<float>(depth_found);
            chains.push_back(ch);
        }
    }
    std::sort(chains.begin(), chains.end(), [](const CausalChain& a, const CausalChain& b) {
        return a.score > b.score;
    });

    // 5b. Collect top outgoing structural/cross-segment/consolidated edges from start_nid
    struct EdgeChoice {
        uint32_t dst_nid = 0;
        float weight = 0.0f;
    };
    std::vector<EdgeChoice> start_edges;
    for (int e = 0; e < MAX_EDGES; ++e) {
        const Edge& ed = st.edges[e];
        if (!ed.active || ed.kind == EdgeKind::INHIBITORY_COMPETITION) continue;
        if (st.resolve_node_id(ed.src_node) != start_nid) continue;
        uint32_t dst = st.resolve_node_id(ed.dst_node);
        if (dst >= static_cast<uint32_t>(MAX_NODES) || !is_live_node_status(st.nodes[dst].status)) continue;
        float sc = std::max(0.01f, ed.weight) * (1.0f + 0.5f * ed.usage_ema);
        start_edges.push_back(EdgeChoice{dst, sc});
    }
    std::sort(start_edges.begin(), start_edges.end(), [](const EdgeChoice& a, const EdgeChoice& b) {
        return a.weight > b.weight;
    });

    // Helper: pick highest-weight outgoing non-inhibitory edge from a node
    auto best_next_edge = [&](uint32_t nid, uint32_t avoid_nid) -> uint32_t {
        uint32_t best_dst = nid;
        float best_w = -1.0f;
        for (int e = 0; e < MAX_EDGES; ++e) {
            const Edge& ed = st.edges[e];
            if (!ed.active || ed.kind == EdgeKind::INHIBITORY_COMPETITION) continue;
            if (st.resolve_node_id(ed.src_node) != nid) continue;
            uint32_t dst = st.resolve_node_id(ed.dst_node);
            if (dst >= static_cast<uint32_t>(MAX_NODES) || !is_live_node_status(st.nodes[dst].status)) continue;
            float w = ed.weight * (1.0f + 0.4f * ed.usage_ema) * (dst == avoid_nid ? 0.5f : 1.0f);
            if (w > best_w) {
                best_w = w;
                best_dst = dst;
            }
        }
        return best_dst;
    };

    // Helper: count inhibitory pressure on a node
    auto has_inhibitory_suppression = [&](uint32_t nid) -> bool {
        float inh_sum = 0.0f;
        for (int e = 0; e < MAX_EDGES; ++e) {
            const Edge& ed = st.edges[e];
            if (!ed.active || ed.kind != EdgeKind::INHIBITORY_COMPETITION) continue;
            if (st.resolve_node_id(ed.dst_node) == nid) inh_sum += ed.weight;
        }
        return inh_sum > 0.65f;
    };

    const std::array<float, D_OUT> y_sm_root =
        (c_present && st.slow_manifold.maturity > 0.05f)
            ? slow_manifold_eval_inline(st.slow_manifold, x_obs, c_obs)
            : std::array<float, D_OUT>{};
    const float sm_w = c_present ? clampf(0.45f * st.slow_manifold.maturity, 0.0f, 0.45f) : 0.0f;

    float raw_probs[K_BRANCHES]{};
    float total_raw_p = 0.0f;

    for (int b = 0; b < K_BRANCHES; ++b) {
        FutureBranch& fb = traj->future_branches[b];
        fb.valid = true;

        const bool use_chain = (static_cast<size_t>(b) < chains.size());
        uint32_t cur_nid = start_nid;
        if (static_cast<size_t>(b) < start_edges.size()) {
            cur_nid = start_edges[static_cast<size_t>(b)].dst_nid;
        } else if (use_chain) {
            cur_nid = chains[static_cast<size_t>(b)].nids[0];
        }

        float max_path_err = st.nodes[start_nid].err_ema;
        float min_credit = use_chain ? chains[static_cast<size_t>(b)].min_credit : 1.0f;
        bool suppressed = false;

        for (int h = 0; h < K_HORIZONS; ++h) {
            if (h > 0) {
                if (use_chain && chains[static_cast<size_t>(b)].nids[h] < static_cast<uint32_t>(MAX_NODES) &&
                    is_live_node_status(st.nodes[chains[static_cast<size_t>(b)].nids[h]].status)) {
                    cur_nid = chains[static_cast<size_t>(b)].nids[h];
                } else {
                    cur_nid = best_next_edge(cur_nid, start_nid);
                }
            }
            cur_nid = st.resolve_node_id(cur_nid);
            fb.node_path[h] = cur_nid;

            const Node& cur_nd = st.nodes[cur_nid];
            max_path_err = std::max(max_path_err, cur_nd.err_ema);
            if (has_inhibitory_suppression(cur_nid)) suppressed = true;

            std::array<float, D_OUT> step_y{};
            if (h == 0) {
                if (b == 0) {
                    step_y = attn.y_attn_1;
                } else if (b == 1) {
                    step_y = attn.y_attn_2;
                } else {
                    step_y = (sm_w > 0.05f) ? y_sm_root : cur_nd.y_proto;
                }
            } else {
                std::array<float, D_OUT> y_edge = cur_nd.y_proto;
                if (c_present && st.slow_manifold.maturity > 0.05f) {
                    auto y_sm_hop = slow_manifold_eval_inline(st.slow_manifold, cur_nd.w_x, c_obs);
                    for (int o = 0; o < D_OUT; ++o) {
                        y_edge[o] = (1.0f - sm_w) * y_edge[o] + sm_w * y_sm_hop[o];
                    }
                }
                if (use_chain && chains[static_cast<size_t>(b)].has_y[h]) {
                    const auto& y_ch = chains[static_cast<size_t>(b)].ys[h];
                    float ch_w = clampf(0.65f * chains[static_cast<size_t>(b)].min_credit, 0.15f, 0.85f);
                    for (int o = 0; o < D_OUT; ++o) {
                        step_y[o] = ch_w * y_ch[o] + (1.0f - ch_w) * y_edge[o];
                    }
                } else if (b == 1 && norm2<D_OUT>(cur_nd.y_alt) > 1e-5f && !c_present) {
                    step_y = cur_nd.y_alt;
                } else {
                    step_y = y_edge;
                }
            }
            fb.y_horizons[h] = step_y;
        }

        fb.is_dead_end = (min_credit < 0.35f) ||
                         (max_path_err > st.cfg.retro_error_threshold) ||
                         suppressed;

        // Branch probability P(branch|evidence) kept strictly separate from exploration priority
        float p_b = 0.05f;
        if (b == 0) {
            p_b = attn.p_mode1;
        } else if (b == 1) {
            p_b = std::max(0.01f, 1.0f - attn.p_mode1) * 0.80f;
        } else {
            p_b = std::max(0.01f, 1.0f - attn.p_mode1) * 0.20f +
                  (static_cast<size_t>(b) < start_edges.size() ? 0.08f : 0.02f);
        }
        if (fb.is_dead_end) p_b *= 0.20f;
        raw_probs[b] = clampf(p_b, 0.001f, 0.999f);
        total_raw_p += raw_probs[b];

        // Exploration priority: driven by attention salience/priority, uncertainty & surprise, NOT prob
        float branch_unc = clampf(attn.uncertainty + 0.35f * max_path_err, 0.0f, 1.5f);
        float retro_boost = (fb.is_dead_end && st.cfg.enable_retrospective) ? 0.20f : 0.0f;
        float alt_explore = (b == 1 && attn.uncertainty > 0.35f) ? 0.18f : 0.0f;
        fb.priority = clampf(
            0.55f * attn.priority + 0.25f * clampf(branch_unc, 0.0f, 1.0f) + retro_boost + alt_explore,
            0.01f, 1.0f);
    }

    if (total_raw_p > 1e-6f) {
        for (int b = 0; b < K_BRANCHES; ++b) {
            traj->future_branches[b].prob = clampf(raw_probs[b] / total_raw_p, 0.001f, 0.999f);
        }
    }
}

} // namespace so19::continuum

#endif // SO19_CONTINUUM_ATTENTION_HPP
