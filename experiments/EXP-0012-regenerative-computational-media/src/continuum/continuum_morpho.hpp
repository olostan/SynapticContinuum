#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore Morphogenetic Geometry & Slow Manifold
// ============================================================================
// Implements:
//   1. init_minimal_seed(...)                — N_0 = 6 developmental seed
//   2. slow_manifold_predict / update(...)   — Low-rank tanh bilinear + Adam
//   3. update_node_geometry_and_plasticity() — Predictive proximity embed,
//                                              Oja local_dim expansion, bimodal
//                                              mode tracking, reversible meta_tag,
//                                              fatigue & adaptive ExceptionEntry
//   4. morphogenetic_step(...)               — Shadow sprouting/graduation,
//                                              bimodal splitting, equivalence
//                                              merging w/ NodeRemap tombstones,
//                                              reversible dormancy, segment
//                                              centroids & live metrics refresh
// ============================================================================

#include "continuum_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace so19::continuum {

namespace detail {

inline float clampf(float x, float lo, float hi) {
    return std::max(lo, std::min(hi, x));
}

template <int N>
inline float sq_dist(const std::array<float, N>& a, const std::array<float, N>& b) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

template <int N>
inline bool is_finite_arr(const std::array<float, N>& a) {
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}

inline void orthogonalize_obs_against(
    std::array<float, D_OBS>& v,
    const std::array<std::array<float, D_OBS>, D_LOCAL_MAX>& basis,
    int count,
    Rng& rng) {
    for (int k = 0; k < count; ++k) {
        float pr = dot<D_OBS>(v, basis[k]);
        for (int d = 0; d < D_OBS; ++d) v[d] -= pr * basis[k][d];
    }
    if (norm2<D_OBS>(v) < 1e-6f) {
        for (int d = 0; d < D_OBS; ++d) v[d] = rng.normal(0.0f, 1.0f);
        for (int k = 0; k < count; ++k) {
            float pr = dot<D_OBS>(v, basis[k]);
            for (int d = 0; d < D_OBS; ++d) v[d] -= pr * basis[k][d];
        }
    }
    normalize_inplace<D_OBS>(v);
}

inline void init_orthonormal_subspace(Node& nd, Rng& rng) {
    for (int k = 0; k < D_LOCAL_MAX; ++k) {
        for (int d = 0; d < D_OBS; ++d) nd.subspace[k][d] = rng.normal(0.0f, 1.0f);
        orthogonalize_obs_against(nd.subspace[k], nd.subspace, k, rng);
        nd.subspace_var[k] = 0.0f;
    }
}

inline bool is_node_plasticity_frozen(const ContinuumState& st, const Node& nd) {
    if (st.cfg.global_plasticity_frozen) return true;
    float total_w = 0.0f;
    float unfrozen_w = 0.0f;
    int dom_r = 0;
    float max_w = -1.0f;
    for (int r = 0; r < MAX_REGIONS; ++r) {
        total_w += nd.region_weights[r];
        if (nd.region_weights[r] > max_w) {
            max_w = nd.region_weights[r];
            dom_r = r;
        }
        if (!st.regions[r].plasticity_frozen) {
            unfrozen_w += nd.region_weights[r];
        }
    }
    if (total_w < 1e-4f) return false;
    if (unfrozen_w < 1e-4f) return true;
    if (max_w >= 0.5f && st.regions[dom_r].plasticity_frozen) return true;
    return false;
}

inline bool is_node_morphology_frozen(const ContinuumState& st, const Node& nd) {
    if (st.cfg.global_morphology_frozen || !st.cfg.enable_morphogenesis) return true;
    float total_w = 0.0f;
    float unfrozen_w = 0.0f;
    int dom_r = 0;
    float max_w = -1.0f;
    for (int r = 0; r < MAX_REGIONS; ++r) {
        total_w += nd.region_weights[r];
        if (nd.region_weights[r] > max_w) {
            max_w = nd.region_weights[r];
            dom_r = r;
        }
        if (!st.regions[r].morphology_frozen) {
            unfrozen_w += nd.region_weights[r];
        }
    }
    if (total_w < 1e-4f) return false;
    if (unfrozen_w < 1e-4f) return true;
    if (max_w >= 0.5f && st.regions[dom_r].morphology_frozen) return true;
    return false;
}

inline float effective_region_lr_scale(const ContinuumState& st, const Node& nd) {
    float total_w = 0.0f;
    float acc = 0.0f;
    for (int r = 0; r < MAX_REGIONS; ++r) {
        total_w += nd.region_weights[r];
        if (!st.regions[r].plasticity_frozen) {
            acc += nd.region_weights[r] * st.regions[r].lr_scale;
        }
    }
    if (total_w < 1e-4f) return 1.0f;
    return clampf(acc, 0.0f, 4.0f);
}

inline uint32_t alloc_node_slot(ContinuumState& st) {
    for (uint32_t i = 0; i < MAX_NODES; ++i) {
        if (st.nodes[i].status == NodeStatus::UNUSED) return i;
    }
    // Fallback: recycle oldest DORMANT slot without touching MERGED_TOMBSTONEs
    uint32_t best_dormant = UINT32_MAX;
    uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
    for (uint32_t i = 0; i < MAX_NODES; ++i) {
        if (st.nodes[i].status == NodeStatus::DORMANT && st.nodes[i].last_hit_tick < oldest_tick) {
            oldest_tick = st.nodes[i].last_hit_tick;
            best_dormant = i;
        }
    }
    return best_dormant;
}

inline void add_or_refresh_edge(
    ContinuumState& st,
    uint32_t u,
    uint32_t v,
    EdgeKind kind,
    float weight) {
    u = st.resolve_node_id(u);
    v = st.resolve_node_id(v);
    if (u == v || u >= MAX_NODES || v >= MAX_NODES) return;

    int free_idx = -1;
    int evict_idx = -1;
    float lowest_score = std::numeric_limits<float>::max();

    for (int i = 0; i < MAX_EDGES; ++i) {
        Edge& e = st.edges[i];
        if (!e.active) {
            if (free_idx < 0) free_idx = i;
            continue;
        }
        bool same_pair = (e.src_node == u && e.dst_node == v) ||
                         (e.src_node == v && e.dst_node == u);
        if (same_pair && e.kind == kind) {
            e.weight = clampf(0.8f * e.weight + 0.2f * weight, 0.0f, 2.0f);
            e.usage_ema = std::min(1.0f, e.usage_ema + 0.10f);
            e.age = 0;
            return;
        }
        if (e.kind != EdgeKind::CONSOLIDATED_SHORTCUT) {
            float sc = e.usage_ema - 0.002f * static_cast<float>(e.age);
            if (sc < lowest_score) {
                lowest_score = sc;
                evict_idx = i;
            }
        }
    }

    int target = (free_idx >= 0) ? free_idx : evict_idx;
    if (target < 0) return;

    Edge& dst = st.edges[target];
    dst.active = true;
    dst.src_node = u;
    dst.dst_node = v;
    dst.kind = kind;
    dst.weight = clampf(weight, 0.0f, 2.0f);
    dst.eligibility = 0.0f;
    dst.usage_ema = 0.25f;
    dst.age = 0;
}

inline void adam_update_scalar(
    float& p,
    float& m,
    float& v,
    float g,
    float lr,
    float b1_corr,
    float b2_corr,
    float wd) {
    g += wd * p;
    m = 0.9f * m + 0.1f * g;
    v = 0.999f * v + 0.001f * g * g;
    float mhat = m / b1_corr;
    float vhat = v / b2_corr;
    p -= lr * mhat / (std::sqrt(vhat) + 1e-8f);
}

inline float compute_embed_effective_rank(const ContinuumState& st) {
    std::array<std::array<double, D_EMBED>, D_EMBED> cov{};
    int count = 0;
    for (int i = 0; i < MAX_NODES; ++i) {
        const Node& nd = st.nodes[i];
        if (nd.status != NodeStatus::ACTIVE && nd.status != NodeStatus::PROTECTED_EXCEPTION) continue;
        ++count;
        for (int a = 0; a < D_EMBED; ++a) {
            double va = static_cast<double>(nd.embed[a]);
            for (int b = a; b < D_EMBED; ++b) {
                cov[a][b] += va * static_cast<double>(nd.embed[b]);
            }
        }
    }
    if (count == 0) return 0.0f;

    double inv_n = 1.0 / static_cast<double>(count);
    for (int a = 0; a < D_EMBED; ++a) {
        for (int b = a; b < D_EMBED; ++b) {
            cov[a][b] *= inv_n;
            cov[b][a] = cov[a][b];
        }
    }

    // Symmetric Jacobi eigenvalue sweeps on 16x16 matrix
    for (int sweep = 0; sweep < 10; ++sweep) {
        for (int p = 0; p < D_EMBED - 1; ++p) {
            for (int q = p + 1; q < D_EMBED; ++q) {
                double apq = cov[p][q];
                if (std::abs(apq) < 1e-12) continue;
                double tau = (cov[q][q] - cov[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                double app = cov[p][p] - t * apq;
                double aqq = cov[q][q] + t * apq;
                cov[p][p] = app;
                cov[q][q] = aqq;
                cov[p][q] = cov[q][p] = 0.0;

                for (int r = 0; r < D_EMBED; ++r) {
                    if (r == p || r == q) continue;
                    double arp = cov[r][p];
                    double arq = cov[r][q];
                    cov[r][p] = cov[p][r] = c * arp - s * arq;
                    cov[r][q] = cov[q][r] = s * arp + c * arq;
                }
            }
        }
    }

    double trace = 0.0;
    std::array<double, D_EMBED> evals{};
    for (int i = 0; i < D_EMBED; ++i) {
        evals[i] = std::max(0.0, cov[i][i]);
        trace += evals[i];
    }
    if (trace <= 1e-12) return 0.0f;

    double h = 0.0;
    for (int i = 0; i < D_EMBED; ++i) {
        double p = evals[i] / trace;
        if (p > 1e-12) h -= p * std::log(p);
    }
    return static_cast<float>(std::exp(h));
}

inline void refresh_segments_and_metrics(ContinuumState& st, uint32_t best_nid) {
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        PhysicalSegment& seg = st.segments[s];
        seg.active_node_count = 0;
        seg.centroid.fill(0.0f);
        seg.activity_energy *= 0.92f;
    }

    uint32_t active_cnt = 0;
    uint32_t tentative_cnt = 0;
    uint32_t dormant_cnt = 0;
    uint32_t tombstone_cnt = 0;
    double dim_sum = 0.0;
    double total_hits = 0.0;
    bool all_finite = true;

    for (int i = 0; i < MAX_NODES; ++i) {
        const Node& nd = st.nodes[i];
        switch (nd.status) {
            case NodeStatus::ACTIVE:
            case NodeStatus::PROTECTED_EXCEPTION:
                ++active_cnt;
                dim_sum += static_cast<double>(nd.local_dim);
                total_hits += static_cast<double>(nd.hit_count) + 1e-3;
                if (!is_finite_arr<D_EMBED>(nd.embed) || !is_finite_arr<D_OUT>(nd.y_proto)) {
                    all_finite = false;
                }
                break;
            case NodeStatus::TENTATIVE_SHADOW:
                ++tentative_cnt;
                if (!is_finite_arr<D_EMBED>(nd.embed) || !is_finite_arr<D_OUT>(nd.y_proto)) {
                    all_finite = false;
                }
                break;
            case NodeStatus::DORMANT:
                ++dormant_cnt;
                break;
            case NodeStatus::MERGED_TOMBSTONE:
                ++tombstone_cnt;
                break;
            case NodeStatus::UNUSED:
                break;
        }

        if (nd.status == NodeStatus::ACTIVE ||
            nd.status == NodeStatus::PROTECTED_EXCEPTION ||
            nd.status == NodeStatus::TENTATIVE_SHADOW) {
            uint32_t sid = nd.segment_id % static_cast<uint32_t>(MAX_SEGMENTS);
            PhysicalSegment& seg = st.segments[sid];
            seg.active_node_count += 1;
            for (int d = 0; d < D_EMBED; ++d) {
                seg.centroid[d] += nd.embed[d];
            }
        }
    }

    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        PhysicalSegment& seg = st.segments[s];
        if (seg.active_node_count > 0) {
            normalize_inplace<D_EMBED>(seg.centroid);
        }
    }
    if (best_nid < MAX_NODES) {
        uint32_t sid = st.nodes[best_nid].segment_id % static_cast<uint32_t>(MAX_SEGMENTS);
        st.segments[sid].last_active_tick = st.tick;
        st.segments[sid].activity_energy = std::min(1.0f, st.segments[sid].activity_energy + 0.25f);
    }

    uint32_t edge_cnt = 0;
    for (int i = 0; i < MAX_EDGES; ++i) {
        if (st.edges[i].active) ++edge_cnt;
    }

    double entropy = 0.0;
    if (total_hits > 0.0) {
        for (int i = 0; i < MAX_NODES; ++i) {
            const Node& nd = st.nodes[i];
            if (nd.status != NodeStatus::ACTIVE && nd.status != NodeStatus::PROTECTED_EXCEPTION) continue;
            double p = (static_cast<double>(nd.hit_count) + 1e-3) / total_hits;
            if (p > 1e-12) entropy -= p * std::log(p);
        }
    }

    double wnorm2 = 0.0;
    const SlowManifold& sm = st.slow_manifold;
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int d = 0; d < D_OBS; ++d) wnorm2 += static_cast<double>(sm.V[r][d]) * sm.V[r][d];
        for (int d = 0; d < D_CTX; ++d) wnorm2 += static_cast<double>(sm.W[r][d]) * sm.W[r][d];
    }
    for (int o = 0; o < D_OUT; ++o) {
        wnorm2 += static_cast<double>(sm.b[o]) * sm.b[o];
        for (int r = 0; r < SLOW_RANK; ++r) wnorm2 += static_cast<double>(sm.U[o][r]) * sm.U[o][r];
    }
    for (int i = 0; i < MAX_NODES; ++i) {
        const Node& nd = st.nodes[i];
        if (nd.status != NodeStatus::ACTIVE && nd.status != NodeStatus::PROTECTED_EXCEPTION) continue;
        for (int o = 0; o < D_OUT; ++o) {
            for (int k = 0; k < nd.local_dim; ++k) {
                wnorm2 += static_cast<double>(nd.W_local[o][k]) * nd.W_local[o][k];
            }
        }
    }

    st.metrics.active_nodes = active_cnt;
    st.metrics.tentative_nodes = tentative_cnt;
    st.metrics.dormant_nodes = dormant_cnt;
    st.metrics.tombstone_nodes = tombstone_cnt;
    st.metrics.active_edges = edge_cnt;
    st.metrics.mean_local_dim = (active_cnt > 0) ? static_cast<float>(dim_sum / static_cast<double>(active_cnt)) : 2.0f;
    st.metrics.effective_rank = compute_embed_effective_rank(st);
    st.metrics.diversity_entropy = static_cast<float>(entropy);
    float wnorm = std::isfinite(wnorm2) ? static_cast<float>(std::sqrt(std::max(0.0, wnorm2))) : 0.0f;
    st.metrics.weight_norm = wnorm;
    st.metrics.finite_ok = all_finite && std::isfinite(wnorm2) &&
                           std::isfinite(st.metrics.effective_rank) &&
                           std::isfinite(st.metrics.diversity_entropy);
}

inline void update_exception_bank(
    ContinuumState& st,
    uint32_t nid,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    bool c_present,
    const std::array<float, D_OUT>& y_obs,
    float consequence_mag) {
    int match_idx = -1;
    float best_dist = std::numeric_limits<float>::max();
    int free_idx = -1;
    int evict_idx = 0;
    uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();

    for (int i = 0; i < MAX_EXCEPTIONS; ++i) {
        const ExceptionEntry& ex = st.exceptions[i];
        if (!ex.valid) {
            if (free_idx < 0) free_idx = i;
            continue;
        }
        if (ex.last_tick < oldest_tick) {
            oldest_tick = ex.last_tick;
            evict_idx = i;
        }
        float cx = cosine_sim<D_OBS>(x_obs, ex.x_proto);
        float d2 = sq_dist<D_OBS>(x_obs, ex.x_proto);
        float radius = std::max(0.45f, 2.5f * ex.spread_ema);
        bool ctx_ok = !c_present || (cosine_sim<D_CTX>(c_obs, ex.c_proto) > 0.65f);
        bool out_ok = (cosine_sim<D_OUT>(y_obs, ex.y_outcome) > 0.50f);
        if ((cx > 0.70f || d2 < radius * radius) && ctx_ok && out_ok && d2 < best_dist) {
            best_dist = d2;
            match_idx = i;
        }
    }

    if (match_idx >= 0) {
        ExceptionEntry& ex = st.exceptions[match_idx];
        float dist_x = std::sqrt(sq_dist<D_OBS>(x_obs, ex.x_proto));
        float eta = clampf(0.20f / std::sqrt(static_cast<float>(ex.hit_count + 1)), 0.04f, 0.20f);
        for (int d = 0; d < D_OBS; ++d) ex.x_proto[d] += eta * (x_obs[d] - ex.x_proto[d]);
        normalize_inplace<D_OBS>(ex.x_proto);
        if (c_present) {
            for (int d = 0; d < D_CTX; ++d) ex.c_proto[d] += eta * (c_obs[d] - ex.c_proto[d]);
            normalize_inplace<D_CTX>(ex.c_proto);
        }
        ex.spread_ema = clampf(0.85f * ex.spread_ema + 0.15f * std::max(0.08f, dist_x), 0.08f, 0.80f);
        ex.mag_ema = 0.80f * ex.mag_ema + 0.20f * consequence_mag;
        ex.hit_count += 1;
        ex.last_tick = st.tick;
        // y_outcome is strictly protected!
        return;
    }

    int slot = (free_idx >= 0) ? free_idx : evict_idx;
    ExceptionEntry& ex = st.exceptions[slot];
    ex.valid = true;
    ex.node_id = nid;
    ex.x_proto = x_obs;
    ex.c_proto = c_obs;
    ex.y_outcome = y_obs;
    ex.spread_ema = 0.18f;
    ex.mag_ema = consequence_mag;
    ex.hit_count = 1;
    ex.first_tick = st.tick;
    ex.last_tick = st.tick;
}

} // namespace detail

// ============================================================================
// 1. MINIMAL DEVELOPMENTAL SEED (N_0 = 6)
// ============================================================================
inline void init_minimal_seed(ContinuumState& st, uint64_t seed) {
    ContinuumConfig saved_cfg = st.cfg;
    st = ContinuumState{};
    st.cfg = saved_cfg;
    st.rng.reseed(seed);
    st.tick = 0;
    st.phys_time = 0.0;
    st.geom_version = 1;
    st.law_version = 1;
    st.next_act_id = 1;
    st.next_traj_id = 1;
    st.next_node_id = 0;
    st.current_stamp = 1;

    // 1. Initialize overlapping fluid regions with heterogeneous dynamical laws & tempos
    static constexpr std::array<std::array<float, NUM_LAWS>, MAX_REGIONS> kRegionLawMix{{
        {0.45f, 0.15f, 0.25f, 0.10f, 0.05f}, // Region 0: Fast sensory + predictive coding
        {0.15f, 0.45f, 0.15f, 0.10f, 0.15f}, // Region 1: Phase-multiplexed binding + credit
        {0.10f, 0.15f, 0.45f, 0.20f, 0.10f}, // Region 2: Predictive coding + consolidation
        {0.05f, 0.10f, 0.15f, 0.45f, 0.25f}  // Region 3: Slow consolidation + retrospective credit
    }};
    static constexpr std::array<float, MAX_REGIONS> kRegionOmega{1.05f, 1.25f, 0.85f, 0.55f};
    static constexpr std::array<float, MAX_REGIONS> kRegionTau{0.60f, 1.00f, 1.20f, 1.50f};
    static constexpr std::array<float, MAX_REGIONS> kRegionLr{1.10f, 1.00f, 0.90f, 0.75f};

    for (int r = 0; r < MAX_REGIONS; ++r) {
        Region& reg = st.regions[r];
        reg.region_id = static_cast<uint32_t>(r);
        reg.law_mix = kRegionLawMix[r];
        for (int l = 0; l < NUM_LAWS; ++l) {
            reg.law_logits[l] = std::log(std::max(1e-4f, reg.law_mix[l]));
        }
        reg.omega = kRegionOmega[r];
        reg.tau_sens = kRegionTau[r];
        reg.lr_scale = kRegionLr[r];
        reg.phase_re = 1.0f;
        reg.phase_im = 0.0f;
    }

    // 2. Initialize physical segments
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        st.segments[s].seg_id = static_cast<uint32_t>(s);
    }

    // 3. Initialize complementary SlowManifold with small random weights
    SlowManifold& sm = st.slow_manifold;
    float sv = 0.5f / std::sqrt(static_cast<float>(D_OBS));
    float sw = 0.5f / std::sqrt(static_cast<float>(D_CTX));
    float su = 0.5f / std::sqrt(static_cast<float>(SLOW_RANK));
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int i = 0; i < D_OBS; ++i) sm.V[r][i] = st.rng.normal(0.0f, sv);
        for (int i = 0; i < D_CTX; ++i) sm.W[r][i] = st.rng.normal(0.0f, sw);
    }
    for (int o = 0; o < D_OUT; ++o) {
        sm.b[o] = 0.0f;
        for (int r = 0; r < SLOW_RANK; ++r) sm.U[o][r] = st.rng.normal(0.0f, su);
    }
    sm.step_count = 0;
    sm.maturity = 0.0f;

    // 4. Initialize N_0 = 6 active seed nodes spread across segments & overlapping regions
    static constexpr uint32_t N_0 = 6;
    const uint32_t init_segs = static_cast<uint32_t>(std::max(1, std::min(MAX_SEGMENTS, st.cfg.k_active_segments)));

    for (uint32_t i = 0; i < N_0; ++i) {
        Node& nd = st.nodes[i];
        nd = Node{};
        nd.node_id = i;
        nd.segment_id = i % init_segs;
        nd.geom_version = st.geom_version;
        nd.status = NodeStatus::ACTIVE;
        nd.local_dim = 2;
        nd.maturity = 0.50f;
        nd.spread_ema = 0.20f;

        // Overlapping fluid region memberships (sum strictly to 1.0)
        int r0 = static_cast<int>(i % MAX_REGIONS);
        int r1 = (r0 + 1) % MAX_REGIONS;
        int r2 = (r0 + 2) % MAX_REGIONS;
        int r3 = (r0 + 3) % MAX_REGIONS;
        nd.region_weights[r0] = 0.70f;
        nd.region_weights[r1] = 0.20f;
        nd.region_weights[r2] = 0.05f;
        nd.region_weights[r3] = 0.05f;

        // Random initial sensory/context anchors
        for (int d = 0; d < D_OBS; ++d) nd.w_x[d] = st.rng.normal(0.0f, 1.0f);
        normalize_inplace<D_OBS>(nd.w_x);
        for (int d = 0; d < D_CTX; ++d) nd.w_c[d] = st.rng.normal(0.0f, 1.0f);
        normalize_inplace<D_CTX>(nd.w_c);
        nd.has_ctx = false;

        // Gram-Schmidt orthogonalized initial embed[D_EMBED]
        for (int d = 0; d < D_EMBED; ++d) nd.embed[d] = st.rng.normal(0.0f, 1.0f);
        for (uint32_t prev = 0; prev < i; ++prev) {
            float pr = dot<D_EMBED>(nd.embed, st.nodes[prev].embed);
            for (int d = 0; d < D_EMBED; ++d) nd.embed[d] -= pr * st.nodes[prev].embed[d];
        }
        if (norm2<D_EMBED>(nd.embed) < 1e-6f) {
            nd.embed.fill(0.0f);
            nd.embed[i % D_EMBED] = 1.0f;
        }
        normalize_inplace<D_EMBED>(nd.embed);

        // Local orthonormal subspace (initial local_dim = 2)
        detail::init_orthonormal_subspace(nd, st.rng);
    }
    st.next_node_id = N_0;

    // 5. Initial sparse structural & cross-segment edges
    for (uint32_t i = 0; i < N_0; ++i) {
        uint32_t nxt = (i + 1) % N_0;
        EdgeKind kind = (st.nodes[i].segment_id == st.nodes[nxt].segment_id)
            ? EdgeKind::STRUCTURAL
            : EdgeKind::CROSS_SEGMENT_SPARSE;
        detail::add_or_refresh_edge(st, i, nxt, kind, 0.50f);
    }
    detail::add_or_refresh_edge(st, 0, 3, EdgeKind::CROSS_SEGMENT_SPARSE, 0.35f);
    detail::add_or_refresh_edge(st, 1, 4, EdgeKind::CROSS_SEGMENT_SPARSE, 0.35f);

    detail::refresh_segments_and_metrics(st, 0);
}

// ============================================================================
// 2. COMPLEMENTARY SLOW BILINEAR MANIFOLD (tanh + Adam)
// ============================================================================
inline std::array<float, D_OUT> slow_manifold_predict(
    const SlowManifold& sm,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs) {
    std::array<float, SLOW_RANK> z{};
    for (int r = 0; r < SLOW_RANK; ++r) {
        float hx = 0.0f;
        for (int i = 0; i < D_OBS; ++i) hx += sm.V[r][i] * x_obs[i];
        float hc = 0.0f;
        for (int i = 0; i < D_CTX; ++i) hc += sm.W[r][i] * c_obs[i];
        z[r] = hx * hc;
    }

    std::array<float, D_OUT> y{};
    for (int o = 0; o < D_OUT; ++o) {
        float ay = sm.b[o];
        for (int r = 0; r < SLOW_RANK; ++r) ay += sm.U[o][r] * z[r];
        y[o] = std::tanh(ay);
    }
    return y;
}

inline void slow_manifold_update(
    SlowManifold& sm,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    const std::array<float, D_OUT>& y_obs,
    float lr) {
    if (lr <= 0.0f || !std::isfinite(lr)) return;
    if (!detail::is_finite_arr<D_OBS>(x_obs) ||
        !detail::is_finite_arr<D_CTX>(c_obs) ||
        !detail::is_finite_arr<D_OUT>(y_obs)) {
        return;
    }

    std::array<float, SLOW_RANK> hx{}, hc{}, z{};
    for (int r = 0; r < SLOW_RANK; ++r) {
        float ax = 0.0f;
        for (int i = 0; i < D_OBS; ++i) ax += sm.V[r][i] * x_obs[i];
        hx[r] = ax;
        float ac = 0.0f;
        for (int i = 0; i < D_CTX; ++i) ac += sm.W[r][i] * c_obs[i];
        hc[r] = ac;
        z[r] = ax * ac;
    }

    std::array<float, D_OUT> err{};
    for (int o = 0; o < D_OUT; ++o) {
        float ay = sm.b[o];
        for (int r = 0; r < SLOW_RANK; ++r) ay += sm.U[o][r] * z[r];
        float yt = std::tanh(ay);
        err[o] = (yt - y_obs[o]) * (1.0f - yt * yt);
    }

    std::array<float, SLOW_RANK> dhx{}, dhc{};
    for (int r = 0; r < SLOW_RANK; ++r) {
        float g = 0.0f;
        for (int o = 0; o < D_OUT; ++o) g += sm.U[o][r] * err[o];
        dhx[r] = g * hc[r];
        dhc[r] = g * hx[r];
    }

    float gnorm2 = 0.0f;
    for (int o = 0; o < D_OUT; ++o) {
        gnorm2 += err[o] * err[o];
        for (int r = 0; r < SLOW_RANK; ++r) {
            float gu = err[o] * z[r];
            gnorm2 += gu * gu;
        }
    }
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int i = 0; i < D_OBS; ++i) {
            float gv = dhx[r] * x_obs[i];
            gnorm2 += gv * gv;
        }
        for (int i = 0; i < D_CTX; ++i) {
            float gw = dhc[r] * c_obs[i];
            gnorm2 += gw * gw;
        }
    }

    float scale = 1.0f;
    float gnorm = std::sqrt(gnorm2);
    if (gnorm > 5.0f) scale = 5.0f / gnorm;

    sm.step_count += 1;
    float b1_corr = 1.0f - std::pow(0.9f, static_cast<float>(sm.step_count));
    float b2_corr = 1.0f - std::pow(0.999f, static_cast<float>(sm.step_count));
    constexpr float wd = 1e-4f;

    for (int o = 0; o < D_OUT; ++o) {
        detail::adam_update_scalar(sm.b[o], sm.mb[o], sm.vb[o], scale * err[o], lr, b1_corr, b2_corr, 0.0f);
        for (int r = 0; r < SLOW_RANK; ++r) {
            detail::adam_update_scalar(
                sm.U[o][r], sm.mU[o][r], sm.vU[o][r], scale * err[o] * z[r], lr, b1_corr, b2_corr, wd);
        }
    }
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int i = 0; i < D_OBS; ++i) {
            detail::adam_update_scalar(
                sm.V[r][i], sm.mV[r][i], sm.vV[r][i], scale * dhx[r] * x_obs[i], lr, b1_corr, b2_corr, wd);
        }
        for (int i = 0; i < D_CTX; ++i) {
            detail::adam_update_scalar(
                sm.W[r][i], sm.mW[r][i], sm.vW[r][i], scale * dhc[r] * c_obs[i], lr, b1_corr, b2_corr, wd);
        }
    }

    sm.maturity = std::min(1.0f, static_cast<float>(sm.step_count) / 250.0f);
}

// ============================================================================
// 3. NODE GEOMETRY & PLASTICITY UPDATE
// ============================================================================
inline void update_node_geometry_and_plasticity(
    ContinuumState& st,
    uint32_t nid,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    bool c_present,
    const std::array<float, D_OUT>& y_obs,
    float consequence_mag,
    float pred_err) {
    nid = st.resolve_node_id(nid);
    if (nid >= MAX_NODES) return;

    Node& nd = st.nodes[nid];
    if (nd.status == NodeStatus::UNUSED || nd.status == NodeStatus::MERGED_TOMBSTONE) return;

    // Respect global & regional plasticity freezes before mutating node parameters
    if (detail::is_node_plasticity_frozen(st, nd)) return;

    float reg_lr = detail::effective_region_lr_scale(st, nd);
    float mod_drive = detail::clampf(
        1.0f + st.cfg.mod_plasticity_gain *
                   (0.5f * st.global_mod[MOD_SURPRISE] +
                    0.3f * st.global_mod[MOD_SALIENCE] +
                    0.2f * st.global_mod[MOD_NOVELTY]),
        0.25f, 2.5f);
    float eff_lr_scale = reg_lr * mod_drive;

    st.mag_stats.update(static_cast<double>(consequence_mag));
    st.err_stats.update(static_cast<double>(pred_err));
    float z_mag = st.mag_stats.zscore(consequence_mag);

    nd.hit_count += 1;
    if (nd.first_hit_tick == 0) nd.first_hit_tick = st.tick;
    nd.last_hit_tick = st.tick;
    nd.mag_ema = 0.85f * nd.mag_ema + 0.15f * consequence_mag;
    nd.err_ema = 0.85f * nd.err_ema + 0.15f * pred_err;

    // 1. Update sensory/contextual prototypes & adaptive spread_ema
    float dist_x = std::sqrt(detail::sq_dist<D_OBS>(x_obs, nd.w_x));
    if (nd.hit_count == 1) {
        nd.w_x = x_obs;
        if (c_present) {
            nd.w_c = c_obs;
            nd.has_ctx = true;
        }
        nd.spread_ema = 0.20f;
        if (z_mag > 1.8f) {
            nd.status = NodeStatus::PROTECTED_EXCEPTION;
            nd.maturity = 1.0f;
            nd.y_proto = y_obs;
        }
    } else if (nd.status != NodeStatus::PROTECTED_EXCEPTION) {
        float eta_w = detail::clampf(0.05f * eff_lr_scale * (1.0f - 0.65f * nd.meta_tag), 0.005f, 0.25f);
        for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += eta_w * (x_obs[d] - nd.w_x[d]);
        normalize_inplace<D_OBS>(nd.w_x);
        if (c_present && nd.has_ctx) {
            for (int d = 0; d < D_CTX; ++d) nd.w_c[d] += eta_w * (c_obs[d] - nd.w_c[d]);
            normalize_inplace<D_CTX>(nd.w_c);
        }
        nd.spread_ema = detail::clampf(0.90f * nd.spread_ema + 0.10f * dist_x, 0.05f, 1.50f);
    } else {
        // PROTECTED_EXCEPTION: adapt sensory centroid for intra-class generalization, preserve outcome
        if (cosine_sim<D_OBS>(x_obs, nd.w_x) > 0.72f) {
            for (int d = 0; d < D_OBS; ++d) nd.w_x[d] += 0.04f * (x_obs[d] - nd.w_x[d]);
            normalize_inplace<D_OBS>(nd.w_x);
            nd.spread_ema = detail::clampf(0.88f * nd.spread_ema + 0.12f * dist_x, 0.05f, 1.00f);
        }
    }

    // 2. Online Oja subspace update & conditional local_dim expansion (2 -> D_LOCAL_MAX)
    std::array<float, D_OBS> dx{};
    for (int d = 0; d < D_OBS; ++d) dx[d] = x_obs[d] - nd.w_x[d];

    std::array<float, D_LOCAL_MAX> z{};
    for (int k = 0; k < nd.local_dim; ++k) z[k] = dot<D_OBS>(nd.subspace[k], dx);

    std::array<float, D_OBS> r_perp = dx;
    for (int k = 0; k < nd.local_dim; ++k) {
        for (int d = 0; d < D_OBS; ++d) r_perp[d] -= z[k] * nd.subspace[k][d];
    }

    if (nd.hit_count >= 2 && nd.status != NodeStatus::PROTECTED_EXCEPTION) {
        float oja_lr = detail::clampf(0.025f * eff_lr_scale, 0.005f, 0.08f);
        for (int k = 0; k < nd.local_dim; ++k) {
            for (int d = 0; d < D_OBS; ++d) {
                nd.subspace[k][d] += oja_lr * z[k] * (dx[d] - z[k] * nd.subspace[k][d]);
            }
            detail::orthogonalize_obs_against(nd.subspace[k], nd.subspace, k, st.rng);
            nd.subspace_var[k] = 0.90f * nd.subspace_var[k] + 0.10f * (z[k] * z[k]);
        }

        if (nd.local_dim < D_LOCAL_MAX) {
            int k_cand = nd.local_dim;
            detail::orthogonalize_obs_against(nd.subspace[k_cand], nd.subspace, nd.local_dim, st.rng);
            float z_cand = dot<D_OBS>(r_perp, nd.subspace[k_cand]);
            float rp2 = dot<D_OBS>(r_perp, r_perp);
            float cand_lr = 0.22f / std::max(0.15f, std::sqrt(rp2));
            float dir_sign = (z_cand >= 0.0f) ? 1.0f : -1.0f;
            float mag = std::max(std::abs(z_cand), 0.15f * std::sqrt(rp2));
            for (int d = 0; d < D_OBS; ++d) {
                nd.subspace[k_cand][d] += cand_lr * dir_sign * mag * (r_perp[d] - z_cand * nd.subspace[k_cand][d]);
            }
            detail::orthogonalize_obs_against(nd.subspace[k_cand], nd.subspace, nd.local_dim, st.rng);
            float z_after = dot<D_OBS>(r_perp, nd.subspace[k_cand]);
            nd.subspace_var[k_cand] = 0.85f * nd.subspace_var[k_cand] + 0.15f * (z_after * z_after);

            float rem_dims = static_cast<float>(std::max(1, D_OBS - nd.local_dim));
            float iso_floor = rp2 / rem_dims;
            if (nd.hit_count >= 6 &&
                nd.subspace_var[k_cand] > 0.004f &&
                nd.subspace_var[k_cand] > 1.65f * iso_floor &&
                (z_after * z_after) > 1.25f * iso_floor) {
                nd.local_dim += 1;
                for (int o = 0; o < D_OUT; ++o) nd.W_local[o][k_cand] = 0.0f;
                if (nd.local_dim < D_LOCAL_MAX) {
                    for (int d = 0; d < D_OBS; ++d) nd.subspace[nd.local_dim][d] = st.rng.normal(0.0f, 1.0f);
                    detail::orthogonalize_obs_against(nd.subspace[nd.local_dim], nd.subspace, nd.local_dim, st.rng);
                    nd.subspace_var[nd.local_dim] = 0.0f;
                }
                st.metrics.dim_expansions += 1;
            }
        }
    }

    // 3. Maturation & surprise-reversible metaplastic lock (meta_tag)
    if (nd.status == NodeStatus::ACTIVE && pred_err < 0.30f) {
        nd.maturity = std::min(1.0f, nd.maturity + 0.05f);
    }
    if (pred_err > st.cfg.retro_error_threshold) {
        if (nd.err_ema > st.cfg.retro_error_threshold) {
            nd.meta_tag *= 0.15f; // Sustained high error -> release metaplastic lock
        } else {
            nd.meta_tag *= 0.65f;
        }
    } else if (nd.status == NodeStatus::ACTIVE && nd.maturity >= 0.75f && pred_err < 0.25f) {
        nd.meta_tag = detail::clampf(nd.meta_tag + 0.020f * (1.0f - nd.meta_tag), 0.0f, 0.90f);
    }

    // 4. Local predictor (y_proto, W_local), residual consistency & bimodal tracker
    std::array<float, D_OUT> y_loc = nd.y_proto;
    for (int o = 0; o < D_OUT; ++o) {
        float acc = y_loc[o];
        for (int k = 0; k < nd.local_dim; ++k) acc += nd.W_local[o][k] * z[k];
        y_loc[o] = acc;
    }

    std::array<float, D_OUT> err_vec{};
    for (int o = 0; o < D_OUT; ++o) err_vec[o] = y_obs[o] - y_loc[o];

    float prev_err_norm = norm2<D_OUT>(nd.mean_err_vec);
    float cur_err_norm = norm2<D_OUT>(err_vec);
    if (prev_err_norm > 0.03f && cur_err_norm > 1e-5f) {
        float c_dir = cosine_sim<D_OUT>(err_vec, nd.mean_err_vec);
        nd.residual_consistency = 0.80f * nd.residual_consistency + 0.20f * c_dir;
    } else {
        nd.residual_consistency *= 0.90f;
    }
    for (int o = 0; o < D_OUT; ++o) {
        nd.mean_err_vec[o] = 0.80f * nd.mean_err_vec[o] + 0.20f * err_vec[o];
    }

    if (nd.hit_count == 1) {
        nd.y_proto = y_obs;
    } else if (nd.status != NodeStatus::PROTECTED_EXCEPTION) {
        float prot = 1.0f - 0.75f * nd.meta_tag;
        float base_lr = (nd.hit_count <= 2) ? 0.80f : 0.32f;
        float lr_y = detail::clampf(base_lr * prot * eff_lr_scale, 0.02f, 0.90f);
        float lr_w = detail::clampf(0.24f * prot * eff_lr_scale, 0.01f, 0.50f);
        for (int o = 0; o < D_OUT; ++o) {
            nd.y_proto[o] += lr_y * err_vec[o];
            for (int k = 0; k < nd.local_dim; ++k) {
                nd.W_local[o][k] = 0.996f * nd.W_local[o][k] + lr_w * err_vec[o] * z[k];
            }
        }

        // Bimodal secondary outcome tracking
        float sim_p = cosine_sim<D_OUT>(y_obs, nd.y_proto);
        if (sim_p < 0.45f) {
            if (nd.alt_weight < 0.05f) {
                nd.y_alt = y_obs;
                nd.alt_weight = 0.25f;
            } else {
                float sim_a = cosine_sim<D_OUT>(y_obs, nd.y_alt);
                if (sim_a >= sim_p) {
                    for (int o = 0; o < D_OUT; ++o) nd.y_alt[o] = 0.75f * nd.y_alt[o] + 0.25f * y_obs[o];
                    nd.alt_weight = detail::clampf(0.90f * nd.alt_weight + 0.22f, 0.0f, 1.0f);
                } else {
                    nd.alt_weight *= 0.92f;
                }
            }
        } else {
            nd.alt_weight *= 0.95f;
        }
    }

    // 5. Update embed[D_EMBED] via predictive proximity (attract similar y_proto, repel conflicting)
    std::array<float, D_EMBED> delta_e{};
    float emb_step = detail::clampf(0.06f * eff_lr_scale, 0.01f, 0.15f);
    for (uint32_t j = 0; j < MAX_NODES; ++j) {
        if (j == nid) continue;
        const Node& nb = st.nodes[j];
        if ((nb.status != NodeStatus::ACTIVE && nb.status != NodeStatus::PROTECTED_EXCEPTION) ||
            nb.hit_count == 0) {
            continue;
        }
        float sim_y = cosine_sim<D_OUT>(nd.y_proto, nb.y_proto);
        if (sim_y > 0.35f) {
            float pull = emb_step * (sim_y - 0.35f);
            for (int d = 0; d < D_EMBED; ++d) delta_e[d] += pull * (nb.embed[d] - nd.embed[d]);
        } else if (sim_y < -0.10f) {
            float push = emb_step * (-0.10f - sim_y);
            std::array<float, D_EMBED> diff{};
            for (int d = 0; d < D_EMBED; ++d) diff[d] = nd.embed[d] - nb.embed[d];
            if (norm2<D_EMBED>(diff) < 1e-3f) {
                for (int d = 0; d < D_EMBED; ++d) diff[d] = st.rng.normal(0.0f, 0.05f);
            }
            for (int d = 0; d < D_EMBED; ++d) delta_e[d] += push * diff[d];
        }
    }
    for (int d = 0; d < D_EMBED; ++d) nd.embed[d] += delta_e[d];
    if (norm2<D_EMBED>(nd.embed) < 1e-6f) {
        for (int d = 0; d < D_EMBED; ++d) nd.embed[d] = st.rng.normal(0.0f, 1.0f);
    }
    normalize_inplace<D_EMBED>(nd.embed);

    // 6. Local fatigue (anti-attractor diversity regulation)
    nd.fatigue = detail::clampf(nd.fatigue + 0.15f, 0.0f, 1.0f);

    // 7. ExceptionEntry bank for rare high-significance encounters
    if (z_mag > 1.8f) {
        detail::update_exception_bank(st, nid, x_obs, c_obs, c_present, y_obs, consequence_mag);
    }
}

// ============================================================================
// 4. MORPHOGENETIC STEP (Growth, Splitting, Merging w/ Tombstones, Dormancy)
// ============================================================================
inline void morphogenetic_step(
    ContinuumState& st,
    uint32_t best_nid,
    const std::array<float, D_OBS>& x_obs,
    const std::array<float, D_CTX>& c_obs,
    bool c_present,
    const std::array<float, D_OUT>& y_obs,
    float consequence_mag,
    float pred_err) {
    best_nid = st.resolve_node_id(best_nid);
    bool morpho_allowed = !st.cfg.global_morphology_frozen && st.cfg.enable_morphogenesis;

    if (morpho_allowed && best_nid < MAX_NODES) {
        Node& best = st.nodes[best_nid];
        bool best_unfrozen = !detail::is_node_morphology_frozen(st, best);

        // 1. Shadow maturation / graduation on verified predictive gain
        if (best_unfrozen && best.status == NodeStatus::TENTATIVE_SHADOW) {
            float y_cos = cosine_sim<D_OUT>(best.y_proto, y_obs);
            if (y_cos > 0.55f || (best.hit_count >= 2 && pred_err < best.err_ema + 0.05f)) {
                best.maturity = std::min(1.0f, best.maturity + 0.34f);
            } else if (best.hit_count >= 2 && y_cos < 0.20f) {
                best.maturity = std::max(0.0f, best.maturity - 0.10f);
            }
            if (best.maturity >= 1.0f && best.hit_count >= 3) {
                best.status = NodeStatus::ACTIVE;
            }
        }

        // Also check if a nearby TENTATIVE_SHADOW node exists to graduate or deduplicate sprouting
        bool shadow_nearby = false;
        for (uint32_t i = 0; i < MAX_NODES; ++i) {
            Node& sh = st.nodes[i];
            if (sh.status != NodeStatus::TENTATIVE_SHADOW) continue;
            if (detail::sq_dist<D_OBS>(x_obs, sh.w_x) < 0.30f && sh.has_ctx == c_present) {
                shadow_nearby = true;
                if (i != best_nid && !detail::is_node_morphology_frozen(st, sh)) {
                    float y_cos = cosine_sim<D_OUT>(sh.y_proto, y_obs);
                    if (y_cos > 0.55f) {
                        sh.maturity = std::min(1.0f, sh.maturity + 0.30f);
                        sh.hit_count += 1;
                        sh.last_hit_tick = st.tick;
                        if (sh.maturity >= 1.0f && sh.hit_count >= 3) {
                            sh.status = NodeStatus::ACTIVE;
                        }
                    }
                }
            }
        }

        // 2. Sprout TENTATIVE_SHADOW ONLY on sustained reducible residual consistency
        bool high_salience = (st.mag_stats.zscore(consequence_mag) > 1.8f);
        if (best_unfrozen &&
            best.status == NodeStatus::ACTIVE &&
            best.hit_count >= 4 &&
            !shadow_nearby &&
            best.residual_consistency > st.cfg.growth_residual_thresh &&
            best.err_ema > 0.12f) {
            uint32_t slot = detail::alloc_node_slot(st);
            if (slot < MAX_NODES) {
                Node& child = st.nodes[slot];
                child = Node{};
                child.node_id = slot;
                child.segment_id = best.segment_id;
                child.geom_version = st.geom_version;
                child.status = high_salience ? NodeStatus::PROTECTED_EXCEPTION : NodeStatus::TENTATIVE_SHADOW;
                child.w_x = x_obs;
                child.w_c = c_obs;
                child.has_ctx = c_present;
                child.y_proto = y_obs;
                child.local_dim = 2;
                detail::init_orthonormal_subspace(child, st.rng);
                for (int d = 0; d < D_EMBED; ++d) {
                    child.embed[d] = best.embed[d] + st.rng.normal(0.0f, 0.25f);
                }
                normalize_inplace<D_EMBED>(child.embed);
                child.region_weights = best.region_weights;
                child.maturity = high_salience ? 1.0f : 0.25f;
                child.spread_ema = 0.20f;
                child.err_ema = 0.5f * pred_err;
                child.mag_ema = consequence_mag;
                child.hit_count = 1;
                child.first_hit_tick = st.tick;
                child.last_hit_tick = st.tick;

                st.next_node_id = std::max(st.next_node_id, slot + 1);
                detail::add_or_refresh_edge(st, best_nid, slot, EdgeKind::STRUCTURAL, 0.50f);

                best.mean_err_vec.fill(0.0f);
                best.residual_consistency = 0.0f;
            }
        }

        // 3. Bimodal splitting of ACTIVE node
        if (best_unfrozen &&
            best.status == NodeStatus::ACTIVE &&
            best.alt_weight > st.cfg.split_bimodal_thresh &&
            cosine_sim<D_OUT>(best.y_proto, best.y_alt) < 0.4f) {
            uint32_t slot = detail::alloc_node_slot(st);
            if (slot < MAX_NODES) {
                Node& child = st.nodes[slot];
                child = Node{};
                child.node_id = slot;
                child.segment_id = best.segment_id;
                child.geom_version = st.geom_version;
                child.status = NodeStatus::ACTIVE;
                child.w_x = best.w_x;
                child.w_c = best.w_c;
                child.has_ctx = best.has_ctx;
                child.y_proto = best.y_alt;
                child.local_dim = best.local_dim;
                child.subspace = best.subspace;
                child.subspace_var = best.subspace_var;
                for (int d = 0; d < D_EMBED; ++d) {
                    child.embed[d] = best.embed[d] + st.rng.normal(0.0f, 0.30f);
                }
                normalize_inplace<D_EMBED>(child.embed);
                child.region_weights = best.region_weights;
                child.maturity = 0.85f;
                child.spread_ema = best.spread_ema;
                child.mag_ema = best.mag_ema;
                child.hit_count = std::max<uint64_t>(2, best.hit_count / 3);
                child.first_hit_tick = st.tick;
                child.last_hit_tick = st.tick;

                best.alt_weight = 0.0f;
                best.y_alt.fill(0.0f);

                st.next_node_id = std::max(st.next_node_id, slot + 1);
                detail::add_or_refresh_edge(st, best_nid, slot, EdgeKind::STRUCTURAL, 0.70f);
                st.metrics.splits += 1;
            }
        }
    }

    // 4. Periodic predictive-equivalence merging & reversible dormancy/pruning
    if (morpho_allowed && (st.tick % 25 == 0)) {
        uint32_t live_count = 0;
        for (uint32_t i = 0; i < MAX_NODES; ++i) {
            if (st.nodes[i].status == NodeStatus::ACTIVE ||
                st.nodes[i].status == NodeStatus::PROTECTED_EXCEPTION) {
                ++live_count;
            }
        }

        // 4a. Predictive-equivalence merging with versioned NodeRemap tombstones
        for (uint32_t i = 0; i < MAX_NODES && live_count > 6; ++i) {
            if (st.nodes[i].status != NodeStatus::ACTIVE ||
                st.nodes[i].maturity < 0.80f ||
                st.nodes[i].hit_count < 4 ||
                detail::is_node_morphology_frozen(st, st.nodes[i])) {
                continue;
            }
            for (uint32_t j = i + 1; j < MAX_NODES && live_count > 6; ++j) {
                if (st.nodes[j].status != NodeStatus::ACTIVE ||
                    st.nodes[j].maturity < 0.80f ||
                    st.nodes[j].hit_count < 4 ||
                    detail::is_node_morphology_frozen(st, st.nodes[j])) {
                    continue;
                }
                if (st.nodes[i].has_ctx != st.nodes[j].has_ctx) continue;
                if (detail::sq_dist<D_OBS>(st.nodes[i].w_x, st.nodes[j].w_x) > 0.75f) continue;
                if (st.nodes[i].has_ctx && cosine_sim<D_CTX>(st.nodes[i].w_c, st.nodes[j].w_c) < 0.75f) continue;
                if (mse<D_OUT>(st.nodes[i].y_proto, st.nodes[j].y_proto) >= st.cfg.merge_equiv_thresh) continue;

                uint32_t survivor = (st.nodes[j].hit_count > st.nodes[i].hit_count) ? j : i;
                uint32_t absorbed = (survivor == i) ? j : i;
                Node& surv = st.nodes[survivor];
                Node& absd = st.nodes[absorbed];

                float ws = static_cast<float>(surv.hit_count);
                float wa = static_cast<float>(absd.hit_count);
                float wsum = std::max(1.0f, ws + wa);
                for (int d = 0; d < D_OBS; ++d) surv.w_x[d] = (ws * surv.w_x[d] + wa * absd.w_x[d]) / wsum;
                normalize_inplace<D_OBS>(surv.w_x);
                if (surv.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) surv.w_c[d] = (ws * surv.w_c[d] + wa * absd.w_c[d]) / wsum;
                    normalize_inplace<D_CTX>(surv.w_c);
                }
                for (int o = 0; o < D_OUT; ++o) surv.y_proto[o] = (ws * surv.y_proto[o] + wa * absd.y_proto[o]) / wsum;
                for (int d = 0; d < D_EMBED; ++d) surv.embed[d] = (ws * surv.embed[d] + wa * absd.embed[d]) / wsum;
                normalize_inplace<D_EMBED>(surv.embed);

                float rw_sum = 0.0f;
                for (int r = 0; r < MAX_REGIONS; ++r) {
                    surv.region_weights[r] = (ws * surv.region_weights[r] + wa * absd.region_weights[r]) / wsum;
                    rw_sum += surv.region_weights[r];
                }
                if (rw_sum > 1e-6f) {
                    for (int r = 0; r < MAX_REGIONS; ++r) surv.region_weights[r] /= rw_sum;
                }

                surv.hit_count += absd.hit_count;
                surv.maturity = std::max(surv.maturity, absd.maturity);
                surv.first_hit_tick = std::min(surv.first_hit_tick, absd.first_hit_tick);
                surv.last_hit_tick = std::max(surv.last_hit_tick, absd.last_hit_tick);
                surv.mag_ema = (ws * surv.mag_ema + wa * absd.mag_ema) / wsum;

                uint32_t old_gv = st.geom_version;
                st.geom_version += 1;
                surv.geom_version = st.geom_version;

                absd.status = NodeStatus::MERGED_TOMBSTONE;
                absd.remap_target = survivor;
                absd.geom_version = st.geom_version;
                st.remaps.push_back(NodeRemap{absorbed, survivor, old_gv, st.geom_version, st.tick});

                // Path-compress earlier tombstones pointing at absorbed
                for (uint32_t t = 0; t < MAX_NODES; ++t) {
                    if (st.nodes[t].status == NodeStatus::MERGED_TOMBSTONE &&
                        st.nodes[t].remap_target == absorbed) {
                        st.nodes[t].remap_target = survivor;
                    }
                }

                // Migrate bounded historical Activation references from absorbed -> survivor
                uint32_t start_idx = (absd.ref_count == MAX_NODE_REFS) ? absd.ref_head : 0;
                for (uint32_t k = 0; k < absd.ref_count; ++k) {
                    uint32_t slot_idx = (start_idx + k) % MAX_NODE_REFS;
                    const NodeRefEntry& ref = absd.hist_refs[slot_idx];
                    if (ref.act_id == 0) continue;
                    bool already = false;
                    for (uint32_t m = 0; m < surv.ref_count; ++m) {
                        if (surv.hist_refs[m].act_id == ref.act_id) {
                            already = true;
                            break;
                        }
                    }
                    if (!already) {
                        st.attach_node_ref(survivor, ref.act_id, ref.traj_id, ref.slab_slot);
                    }
                    if (Activation* act = st.find_activation_mut(ref.act_id, ref.slab_slot)) {
                        act->node_id = survivor;
                    }
                }
                absd.ref_count = 0;
                absd.ref_head = 0;

                // Remap edges & deduplicate self-loops / parallel duplicates
                for (int e = 0; e < MAX_EDGES; ++e) {
                    Edge& ed = st.edges[e];
                    if (!ed.active) continue;
                    if (ed.src_node == absorbed) ed.src_node = survivor;
                    if (ed.dst_node == absorbed) ed.dst_node = survivor;
                    if (ed.src_node == ed.dst_node) {
                        ed.active = false;
                    }
                }
                for (int e1 = 0; e1 < MAX_EDGES; ++e1) {
                    if (!st.edges[e1].active) continue;
                    for (int e2 = e1 + 1; e2 < MAX_EDGES; ++e2) {
                        if (!st.edges[e2].active) continue;
                        if (st.edges[e1].kind != st.edges[e2].kind) continue;
                        bool dup = (st.edges[e1].src_node == st.edges[e2].src_node &&
                                    st.edges[e1].dst_node == st.edges[e2].dst_node) ||
                                   (st.edges[e1].src_node == st.edges[e2].dst_node &&
                                    st.edges[e1].dst_node == st.edges[e2].src_node);
                        if (dup) {
                            st.edges[e1].weight = std::max(st.edges[e1].weight, st.edges[e2].weight);
                            st.edges[e1].usage_ema = std::max(st.edges[e1].usage_ema, st.edges[e2].usage_ema);
                            st.edges[e2].active = false;
                        }
                    }
                }

                // Remap ExceptionEntry node_id references
                for (int ex = 0; ex < MAX_EXCEPTIONS; ++ex) {
                    if (st.exceptions[ex].valid && st.exceptions[ex].node_id == absorbed) {
                        st.exceptions[ex].node_id = survivor;
                    }
                }

                st.metrics.merges += 1;
                --live_count;
                if (absorbed == i) break; // i was absorbed; advance outer loop
            }
        }

        // 4b. Reversible dormancy / pruning of stale unused nodes
        for (uint32_t i = 0; i < MAX_NODES; ++i) {
            Node& nd = st.nodes[i];
            if (nd.status == NodeStatus::PROTECTED_EXCEPTION ||
                nd.status == NodeStatus::UNUSED ||
                nd.status == NodeStatus::DORMANT ||
                nd.status == NodeStatus::MERGED_TOMBSTONE) {
                continue;
            }
            if (detail::is_node_morphology_frozen(st, nd)) continue;

            uint64_t stale = (st.tick > nd.last_hit_tick) ? (st.tick - nd.last_hit_tick) : 0;
            bool prune_shadow = (nd.status == NodeStatus::TENTATIVE_SHADOW && stale > 180 && nd.hit_count < 3);
            bool prune_active = (nd.status == NodeStatus::ACTIVE && live_count > 6 && stale > 320 && nd.hit_count < 5);

            if (prune_shadow || prune_active) {
                if (nd.status == NodeStatus::ACTIVE) --live_count;
                nd.status = NodeStatus::DORMANT;
                for (int e = 0; e < MAX_EDGES; ++e) {
                    if (st.edges[e].active && (st.edges[e].src_node == i || st.edges[e].dst_node == i)) {
                        st.edges[e].active = false;
                    }
                }
                st.metrics.prunes += 1;
            }
        }

        // 4c. Age edges & prune unused stale structural edges
        for (int e = 0; e < MAX_EDGES; ++e) {
            Edge& ed = st.edges[e];
            if (!ed.active) continue;
            ed.age += 1;
            ed.usage_ema *= 0.99f;
            if (ed.kind != EdgeKind::CONSOLIDATED_SHORTCUT && ed.age > 400 && ed.usage_ema < 0.01f) {
                ed.active = false;
            }
        }
    }

    // 5. Decay local fatigue across nodes
    for (uint32_t i = 0; i < MAX_NODES; ++i) {
        Node& nd = st.nodes[i];
        if (nd.status == NodeStatus::ACTIVE ||
            nd.status == NodeStatus::TENTATIVE_SHADOW ||
            nd.status == NodeStatus::PROTECTED_EXCEPTION) {
            nd.fatigue *= st.cfg.fatigue_decay;
        }
    }

    // 6. Refresh PhysicalSegment centroids & ContinuumMetrics
    detail::refresh_segments_and_metrics(st, best_nid);
}

} // namespace so19::continuum
