#pragma once
// ============================================================================
// ContinuumGPU v3 Semantic Foundation — CPU Reference Engine (Step L1)
// ============================================================================
// Implements the frozen shared contract in continuum_v3_semantic_contract.hpp:
//   - Zero-aliasing HotRef/ColdRef resolution (EXACT, SUMMARY, EXPIRED,
//     NOT_YET_PUBLISHED)
//   - Multi-tier hot ring + ProtectedRareStore + semantic-LSH ColdSummaryStore
//   - Bounded NodeHistEntry[8] utility insertion preserving PROV_PINNED_RARE
//   - Cross-tile 64-bucket SemanticHashIndex across 256-node tiles
//   - 5-source causal history gather honoring GeometryKey & CausalAblationConfig
//   - Continuous movement prediction (z_hat_h1, conditional z_hat_h2,
//     uncertainty, env_likelihood != priority) committed BEFORE resolution/obs
//   - One-shot delayed grounding with strict wrong/dup/expired rejection
//   - Decoupled native timing, independent weak branches, true 2-parent DAG
//     convergence, read-only retrospective reactivation, morphogenesis + remap
//   - 6D modulation, verified Design D MicroProgramV3S, offline orthogonal
//     GeometryBridge (Jacobi SVD), and coherent-cut SC19V4S persistence.
// ============================================================================

#include "continuum_v3_semantic_contract.hpp"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <string>
#include <fstream>
#include <limits>

namespace so19::v3s {

// ----------------------------------------------------------------------------
// Vector & RNG helpers (S3_DIM = 32)
// ----------------------------------------------------------------------------
inline void vec_zero(float* v, uint32_t d = S3_DIM) {
    for (uint32_t i = 0; i < d; ++i) v[i] = 0.0f;
}

inline void vec_copy(float* dst, const float* src, uint32_t d = S3_DIM) {
    for (uint32_t i = 0; i < d; ++i) dst[i] = src[i];
}

inline float vec_dot(const float* a, const float* b, uint32_t d = S3_DIM) {
    float s = 0.0f;
    for (uint32_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

inline float vec_norm2(const float* a, uint32_t d = S3_DIM) {
    return vec_dot(a, a, d);
}

inline float vec_norm(const float* a, uint32_t d = S3_DIM) {
    return std::sqrt(vec_norm2(a, d));
}

inline float vec_dist_sq(const float* a, const float* b, uint32_t d = S3_DIM) {
    float s = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        float df = a[i] - b[i];
        s += df * df;
    }
    return s;
}

inline float vec_dist(const float* a, const float* b, uint32_t d = S3_DIM) {
    return std::sqrt(vec_dist_sq(a, b, d));
}

inline void vec_normalize(float* v, uint32_t d = S3_DIM) {
    float n2 = vec_norm2(v, d);
    if (n2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(n2);
        for (uint32_t i = 0; i < d; ++i) v[i] *= inv;
    } else if (d > 0) {
        vec_zero(v, d);
        v[0] = 1.0f;
    }
}

inline bool vec_is_finite(const float* v, uint32_t d = S3_DIM) {
    for (uint32_t i = 0; i < d; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Offline Orthogonal Alignment Bridge (Procrustes via One-Sided Jacobi SVD)
// ----------------------------------------------------------------------------
inline void apply_geometry_bridge(const GeometryBridge& br, const float src[S3_DIM], float dst[S3_DIM]) {
    for (uint32_t i = 0; i < S3_DIM; ++i) {
        float s = 0.0f;
        for (uint32_t j = 0; j < S3_DIM; ++j) s += br.mat[i][j] * src[j];
        dst[i] = s;
    }
    vec_normalize(dst, S3_DIM);
}

inline GeometryBridge fit_orthogonal_bridge(
    const float* src_anchors,
    const float* dst_anchors,
    uint32_t n_anchors,
    const float* src_heldout,
    const float* dst_heldout,
    uint32_t n_heldout,
    GeometryKey src_key,
    GeometryKey dst_key)
{
    GeometryBridge br{};
    br.src_key = src_key;
    br.dst_key = dst_key;
    br.anchor_count = n_anchors;
    br.valid = 0u;
    if (!src_anchors || !dst_anchors || n_anchors == 0u) return br;

    // Cross-covariance M = Y^T * X (32 x 32)
    double A[S3_DIM][S3_DIM]{};
    double V[S3_DIM][S3_DIM]{};
    for (uint32_t i = 0; i < S3_DIM; ++i) V[i][i] = 1.0;

    for (uint32_t n = 0; n < n_anchors; ++n) {
        const float* x = src_anchors + size_t(n) * S3_DIM;
        const float* y = dst_anchors + size_t(n) * S3_DIM;
        for (uint32_t i = 0; i < S3_DIM; ++i) {
            double yi = double(y[i]);
            for (uint32_t j = 0; j < S3_DIM; ++j) {
                A[i][j] += yi * double(x[j]);
            }
        }
    }

    // One-sided Hestenes Jacobi SVD on columns of A: A = U * S * V^T
    for (int sweep = 0; sweep < 16; ++sweep) {
        double max_off = 0.0;
        for (uint32_t p = 0; p < S3_DIM; ++p) {
            for (uint32_t q = p + 1; q < S3_DIM; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (uint32_t r = 0; r < S3_DIM; ++r) {
                    app += A[r][p] * A[r][p];
                    aqq += A[r][q] * A[r][q];
                    apq += A[r][p] * A[r][q];
                }
                double denom = std::sqrt(app * aqq);
                if (denom < 1e-15) continue;
                double rel = std::fabs(apq) / denom;
                if (rel > max_off) max_off = rel;
                if (rel < 1e-12) continue;

                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                for (uint32_t r = 0; r < S3_DIM; ++r) {
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = c * arp - s * arq;
                    A[r][q] = s * arp + c * arq;
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off < 1e-11) break;
    }

    // Normalize columns of A to get U (with Gram-Schmidt fallback for zero singular values)
    double U[S3_DIM][S3_DIM]{};
    bool col_valid[S3_DIM]{};
    for (uint32_t j = 0; j < S3_DIM; ++j) {
        double n2 = 0.0;
        for (uint32_t i = 0; i < S3_DIM; ++i) n2 += A[i][j] * A[i][j];
        if (n2 > 1e-14) {
            double inv = 1.0 / std::sqrt(n2);
            for (uint32_t i = 0; i < S3_DIM; ++i) U[i][j] = A[i][j] * inv;
            col_valid[j] = true;
        }
    }
    for (uint32_t j = 0; j < S3_DIM; ++j) {
        if (col_valid[j]) continue;
        // Complete orthonormal basis via standard basis vector + Gram-Schmidt
        for (uint32_t cand = 0; cand < S3_DIM; ++cand) {
            double v[S3_DIM]{};
            v[cand] = 1.0;
            for (uint32_t k = 0; k < S3_DIM; ++k) {
                if (!col_valid[k]) continue;
                double dot = 0.0;
                for (uint32_t i = 0; i < S3_DIM; ++i) dot += v[i] * U[i][k];
                for (uint32_t i = 0; i < S3_DIM; ++i) v[i] -= dot * U[i][k];
            }
            double n2 = 0.0;
            for (uint32_t i = 0; i < S3_DIM; ++i) n2 += v[i] * v[i];
            if (n2 > 1e-8) {
                double inv = 1.0 / std::sqrt(n2);
                for (uint32_t i = 0; i < S3_DIM; ++i) U[i][j] = v[i] * inv;
                col_valid[j] = true;
                break;
            }
        }
    }

    // R = U * V^T
    for (uint32_t i = 0; i < S3_DIM; ++i) {
        for (uint32_t j = 0; j < S3_DIM; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < S3_DIM; ++k) s += U[i][k] * V[j][k];
            br.mat[i][j] = float(s);
        }
    }
    br.valid = 1u;

    // Evaluate held-out kNN-10 recall and relative displacement cosine if provided
    if (src_heldout && dst_heldout && n_heldout >= 12u) {
        std::vector<float> mapped(size_t(n_heldout) * S3_DIM, 0.0f);
        for (uint32_t i = 0; i < n_heldout; ++i) {
            apply_geometry_bridge(br, src_heldout + size_t(i) * S3_DIM, mapped.data() + size_t(i) * S3_DIM);
        }
        const uint32_t K = std::min(10u, n_heldout - 1u);
        uint32_t hits = 0u, total_k = 0u;
        std::vector<std::pair<float, uint32_t>> smap(n_heldout), sdst(n_heldout);
        for (uint32_t i = 0; i < n_heldout; ++i) {
            const float* mi = mapped.data() + size_t(i) * S3_DIM;
            const float* di = dst_heldout + size_t(i) * S3_DIM;
            for (uint32_t j = 0; j < n_heldout; ++j) {
                float cm = (i == j) ? -2.0f : vec_dot(mi, mapped.data() + size_t(j) * S3_DIM);
                float cd = (i == j) ? -2.0f : vec_dot(di, dst_heldout + size_t(j) * S3_DIM);
                smap[j] = {cm, j};
                sdst[j] = {cd, j};
            }
            std::partial_sort(smap.begin(), smap.begin() + K, smap.end(),
                              [](auto& a, auto& b){ return a.first > b.first; });
            std::partial_sort(sdst.begin(), sdst.begin() + K, sdst.end(),
                              [](auto& a, auto& b){ return a.first > b.first; });
            for (uint32_t a = 0; a < K; ++a)
                for (uint32_t b = 0; b < K; ++b)
                    if (smap[a].second == sdst[b].second) { ++hits; break; }
            total_k += K;
        }
        br.heldout_knn_recall = (total_k > 0u) ? float(hits) / float(total_k) : 0.0f;

        // Relative displacement cosine over consecutive pairs
        double cos_sum = 0.0;
        uint32_t pairs = 0u;
        for (uint32_t i = 0; i + 1 < n_heldout; ++i) {
            float dm[S3_DIM], dd[S3_DIM];
            const float* m0 = mapped.data() + size_t(i) * S3_DIM;
            const float* m1 = mapped.data() + size_t(i + 1) * S3_DIM;
            const float* d0 = dst_heldout + size_t(i) * S3_DIM;
            const float* d1 = dst_heldout + size_t(i + 1) * S3_DIM;
            for (uint32_t k = 0; k < S3_DIM; ++k) {
                dm[k] = m1[k] - m0[k];
                dd[k] = d1[k] - d0[k];
            }
            float nm = vec_norm(dm), nd = vec_norm(dd);
            if (nm > 1e-6f && nd > 1e-6f) {
                cos_sum += double(vec_dot(dm, dd)) / double(nm * nd);
                ++pairs;
            }
        }
        br.heldout_rel_disp_cos = (pairs > 0u) ? float(cos_sum / pairs) : 0.0f;
    }

    return br;
}

// ----------------------------------------------------------------------------
// 5-Source Historical Factor Gather Result
// ----------------------------------------------------------------------------
struct HistFactorResult {
    float    weighted_vel[S3_DIM]{};
    float    total_weight = 0.0f;
    uint32_t own_count = 0u;
    uint32_t same_node_count = 0u;
    uint32_t nearby_count = 0u;
    uint32_t cross_tile_count = 0u;
    uint32_t other_traj_count = 0u;
    uint32_t cold_count = 0u;
    ActKey   contributing_other_act_key = KEY_NONE;
    float    contributing_other_weight  = 0.0f;
};

// ----------------------------------------------------------------------------
// ContinuumV3SRefEngine — Complete CPU Reference Vertical Slice
// ----------------------------------------------------------------------------
class ContinuumV3SRefEngine {
public:
    uint32_t num_nodes = 0u;
    uint32_t num_frontiers = 0u;
    uint32_t hot_act_cap = 0u;
    uint32_t cold_cap = 0u;

    uint32_t hot_cursor = 0u;
    uint32_t cold_cursor = 0u;
    uint32_t protected_cursor = 0u;
    uint64_t world_cursor = 0ULL;
    uint64_t rng_state = 0x5019BEEFCAFEULL;

    LineageNamespace  ns{};
    GeometrySpaceMeta geom_meta{};

    std::vector<NodeV3S>         nodes;
    std::vector<FrontierV3S>     frontiers;
    std::vector<HeadSnapshotV3S> prev_head_snaps;
    std::vector<ActRecordV3S>    hot_acts;
    std::vector<ColdSummaryV3S>  cold_summaries;
    std::vector<PendingPredV3S>  pending_preds;
    std::vector<ActRecordV3S>    protected_rare;
    std::vector<NodeRemapRecord> remaps;
    bool                         in_wave_ = false;

    RegionParamsS3  regions[S3_NUM_REGIONS]{};
    MicroProgramV3S progs[S3_MAX_PROGS]{};

    uint32_t sem_node_buckets[S3_SEM_BUCKETS][S3_BUCKET_CAP]{};
    uint32_t cold_bucket_idx[S3_SEM_BUCKETS][S3_BUCKET_CAP]{};

    SemanticStatsV3S     stats{};
    CausalAblationConfig ablation{};

    // Deterministic RNG
    uint64_t next_u64() {
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng_state;
    }

    float next_signed_f() {
        uint64_t r = next_u64();
        return float(int32_t(r >> 33)) / float(1u << 30) - 1.0f;
    }

    // ------------------------------------------------------------------------
    // Initialization
    // ------------------------------------------------------------------------
    void init(
        uint32_t n_nodes,
        uint32_t n_frontiers,
        uint32_t h_cap,
        uint32_t c_cap,
        uint64_t seed,
        const ClipEmbeddingDataset* clip_dataset_opt = nullptr)
    {
        num_nodes     = std::max(8u, n_nodes);
        num_frontiers = std::max(4u, n_frontiers);
        hot_act_cap   = std::max(16u, h_cap);
        cold_cap      = std::max(16u, c_cap);

        hot_cursor       = 0u;
        cold_cursor      = 0u;
        protected_cursor = 0u;
        world_cursor     = 0ULL;
        rng_state        = (seed == 0ULL) ? 0x5019BEEFCAFEULL : seed;

        ns = LineageNamespace{};
        ns.lineage_id = 1ULL;
        ns.epoch      = 0u;

        stats = SemanticStatsV3S{};
        stats.law_version = 1u;
        stats.finite_ok   = 1u;
        ablation = CausalAblationConfig{};

        // Geometry space metadata
        geom_meta = GeometrySpaceMeta{};
        if (clip_dataset_opt && clip_dataset_opt->n > 0u &&
            clip_dataset_opt->proj_vecs.size() >= size_t(clip_dataset_opt->n) * S3_DIM) {
            geom_meta = clip_dataset_opt->meta;
        } else {
            geom_meta.key        = {1u, 1u};
            geom_meta.src_dim    = S3_DIM;
            geom_meta.native_dim = S3_DIM;
            geom_meta.metric     = 1u;
            std::snprintf(geom_meta.model_id, sizeof(geom_meta.model_id), "synthetic-unit-sphere-32d");
            std::snprintf(geom_meta.source_sha256, sizeof(geom_meta.source_sha256), "deterministic-seed");
            std::snprintf(geom_meta.prompt_profile, sizeof(geom_meta.prompt_profile), "synthetic_unit_sphere");
            std::snprintf(geom_meta.normalization, sizeof(geom_meta.normalization), "L2_unit_sphere");
            geom_meta.prompt_profile_hash = fnv1a32_str(geom_meta.prompt_profile);
            for (uint32_t k = 0; k < 6u; ++k) {
                for (uint32_t d = 0; d < S3_DIM; ++d) geom_meta.lsh_planes[k][d] = next_signed_f();
                vec_normalize(geom_meta.lsh_planes[k]);
            }
        }

        // Clear semantic hash buckets
        for (uint32_t b = 0; b < S3_SEM_BUCKETS; ++b) {
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                sem_node_buckets[b][j] = S3_INVALID_SLOT;
                cold_bucket_idx[b][j]  = S3_INVALID_SLOT;
            }
        }

        // Regions & default verified MicroProgramV3S table
        for (uint32_t r = 0; r < S3_NUM_REGIONS; ++r) {
            auto& reg = regions[r];
            reg = RegionParamsS3{};
            reg.mod_vec[0] = 1.0f;  // gain
            reg.mod_vec[1] = 0.10f; // inhibit
            reg.mod_vec[2] = 1.0f;  // tempo
            reg.mod_vec[3] = 1.0f;  // lr_scale
            reg.mod_vec[4] = 0.20f; // fork_bias
            reg.mod_vec[5] = 0.25f; // novelty_bias
            reg.unmatched_thresh_sq = 0.65f;
            reg.plasticity_lr       = 0.08f;
            reg.cadence_dt          = 1.0f + 0.1f * float(r % 4u);
            reg.tau_sens            = 0.35f + 0.05f * float(r % 4u);
            reg.omega_phase         = 0.25f + 0.04f * float(r % 4u);
            reg.default_prog_id     = r % 4u;
            reg.law_version         = 1u;
            reg.freeze_mask         = 0u;
        }
        for (uint32_t p = 0; p < S3_MAX_PROGS; ++p) {
            progs[p] = make_default_program_s3(p % 4u, 1u);
            progs[p].prog_id = p;
            progs[p].program_hash = hash_program_s3(progs[p]);
        }

        // Allocate tables
        nodes.assign(num_nodes, NodeV3S{});
        frontiers.assign(num_frontiers, FrontierV3S{});
        prev_head_snaps.assign(num_frontiers, HeadSnapshotV3S{});
        hot_acts.assign(hot_act_cap, ActRecordV3S{});
        cold_summaries.assign(cold_cap, ColdSummaryV3S{});
        pending_preds.assign(S3_MAX_PENDING, PendingPredV3S{});
        protected_rare.assign(S3_MAX_PROTECTED, ActRecordV3S{});
        remaps.clear();
        in_wave_ = false;

        for (uint32_t i = 0; i < hot_act_cap; ++i) {
            hot_acts[i].gen = 1u;
            hot_acts[i].pub_state = 0u;
            hot_acts[i].act_key = KEY_NONE;
        }

        // Populate initial mature nodes (leave ~20% headroom for tentative sprouting)
        uint32_t init_mature = (num_nodes > 16u) ? (num_nodes * 4u) / 5u : (num_nodes - 4u);
        for (uint32_t i = 0; i < num_nodes; ++i) {
            nodes[i].gen = 1u;
            nodes[i].maturity = NODE_EMPTY;
            nodes[i].tile_id = i / S3_TILE_NODES;
            nodes[i].region_id = i % S3_NUM_REGIONS;
            for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
                nodes[i].edges[e].dst_key = KEY_NONE;
                nodes[i].edges[e].dst_slot_hint = S3_INVALID_SLOT;
            }
            for (uint32_t h = 0; h < S3_NODE_HIST_REFS; ++h) {
                nodes[i].hist_refs[h].hot_ref = {S3_INVALID_SLOT, 0u, KEY_NONE};
                nodes[i].hist_refs[h].cold_ref = {KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
            }
        }

        for (uint32_t i = 0; i < init_mature; ++i) {
            NodeV3S& nd = nodes[i];
            nd.node_key = alloc_logical_key(ns, ns.next_node_seq);
            nd.geom_key = geom_meta.key;
            nd.maturity = NODE_MATURE;
            nd.useful_hits = 3u;
            if (clip_dataset_opt && clip_dataset_opt->n > 0u) {
                const float* src = &clip_dataset_opt->proj_vecs[size_t(i % clip_dataset_opt->n) * S3_DIM];
                vec_copy(nd.z_proto, src);
                if (i >= clip_dataset_opt->n) {
                    for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] += 0.03f * next_signed_f();
                    vec_normalize(nd.z_proto);
                }
            } else {
                for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] = next_signed_f();
                vec_normalize(nd.z_proto);
            }
            index_node_semantic(i);
        }

        // Seed initial directed edges among mature nodes
        for (uint32_t i = 0; i < init_mature; ++i) {
            for (uint32_t e = 0; e < std::min(S3_K_EDGES, 4u); ++e) {
                uint32_t dst = (i + e + 1u) % init_mature;
                if (dst == i) continue;
                EdgeV3S& ed = nodes[i].edges[e];
                ed.dst_key = nodes[dst].node_key;
                ed.dst_slot_hint = dst;
                ed.grounded_updates = 0u;
                ed.weight = 0.25f;
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    ed.delta_z[d] = nodes[dst].z_proto[d] - nodes[i].z_proto[d];
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // SemanticHashIndex maintenance (nodes & cold summaries)
    // ------------------------------------------------------------------------
    void remove_node_from_sem_index(uint32_t slot) {
        for (uint32_t b = 0; b < S3_SEM_BUCKETS; ++b) {
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                if (sem_node_buckets[b][j] == slot) {
                    sem_node_buckets[b][j] = S3_INVALID_SLOT;
                }
            }
        }
    }

    void index_node_semantic(uint32_t slot) {
        if (slot >= num_nodes) return;
        remove_node_from_sem_index(slot);
        if (nodes[slot].maturity == NODE_EMPTY || nodes[slot].maturity == NODE_PRUNED) return;
        uint32_t b = compute_sem_bucket(nodes[slot].z_proto, geom_meta.lsh_planes);
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            if (sem_node_buckets[b][j] == slot) return;
        }
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            uint32_t cur = sem_node_buckets[b][j];
            if (cur == S3_INVALID_SLOT || cur >= num_nodes ||
                nodes[cur].maturity == NODE_EMPTY || nodes[cur].maturity == NODE_PRUNED) {
                sem_node_buckets[b][j] = slot;
                return;
            }
        }
        // Prefer keeping cross-tile diversity when bucket is full
        uint32_t victim = slot % S3_BUCKET_CAP;
        sem_node_buckets[b][victim] = slot;
    }

    void index_cold_summary(uint32_t cold_slot, uint32_t bucket) {
        if (bucket >= S3_SEM_BUCKETS || cold_slot >= cold_cap) return;
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            if (cold_bucket_idx[bucket][j] == cold_slot) return;
        }
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            if (cold_bucket_idx[bucket][j] == S3_INVALID_SLOT) {
                cold_bucket_idx[bucket][j] = cold_slot;
                return;
            }
        }
        // Evict lowest-salience or oldest cold slot in bucket
        uint32_t victim = 0u;
        float min_sal = std::numeric_limits<float>::max();
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            uint32_t cs = cold_bucket_idx[bucket][j];
            float sal = (cs < cold_cap) ? cold_summaries[cs].salience : -1.0f;
            if (sal < min_sal) { min_sal = sal; victim = j; }
        }
        cold_bucket_idx[bucket][victim] = cold_slot;
    }

    // ------------------------------------------------------------------------
    // Zero-aliasing HotRef resolution
    // ------------------------------------------------------------------------
    bool peek_hot_or_protected_valid(const HotRef& ref) const {
        if (ref.expected_key == KEY_NONE) return false;
        if (ref.slot < hot_act_cap) {
            const auto& r = hot_acts[ref.slot];
            if (r.act_key == ref.expected_key && r.gen == ref.gen && r.pub_state == 1u) return true;
        }
        for (const auto& pr : protected_rare) {
            if (pr.act_key == ref.expected_key && pr.pub_state == 1u) return true;
        }
        return false;
    }

    ResolveStatus resolve_hot_ref(
        const HotRef& ref,
        ActRecordV3S* out,
        ColdSummaryV3S* out_cold = nullptr,
        bool count_stats = true)
    {
        if (ref.expected_key == KEY_NONE) {
            if (count_stats) stats.expired_ref_resolutions++;
            return RESOLVE_EXPIRED;
        }
        // 1. Exact generation-checked hot slot lookup
        if (ref.slot < hot_act_cap) {
            const ActRecordV3S& rec = hot_acts[ref.slot];
            if (rec.act_key == ref.expected_key && rec.gen == ref.gen) {
                if (rec.pub_state == 0u) {
                    if (count_stats) stats.unpublished_guards++;
                    return RESOLVE_NOT_YET_PUBLISHED;
                }
                if (out) *out = rec;
                if (count_stats) stats.retained_exact_hits++;
                return RESOLVE_EXACT;
            }
        }
        // 2. Protected rare / active-pending store (exact retention)
        for (const auto& pr : protected_rare) {
            if (pr.act_key == ref.expected_key && pr.pub_state == 1u) {
                if (out) *out = pr;
                if (count_stats) stats.retained_exact_hits++;
                return RESOLVE_EXACT;
            }
        }
        // 3. ColdSummaryStore lookup by rep_act_key
        for (const auto& cs : cold_summaries) {
            if (cs.summary_key != KEY_NONE && cs.rep_act_key == ref.expected_key) {
                if (out_cold) *out_cold = cs;
                if (out) {
                    ActRecordV3S proxy{};
                    proxy.act_key       = cs.rep_act_key;
                    proxy.parent_a      = cs.boundary_parent;
                    proxy.orig_node_key = cs.orig_node_key;
                    proxy.orig_geom_key = cs.geom_key;
                    proxy.local_time    = cs.time_max;
                    proxy.pub_state     = 1u;
                    proxy.provenance    = cs.provenance;
                    proxy.sem_bucket    = cs.sem_bucket;
                    proxy.salience      = cs.salience;
                    vec_copy(proxy.z_visit, cs.z_rep);
                    vec_copy(proxy.vel_out, cs.vel_out_rep);
                    vec_copy(proxy.ctx_carry, cs.ctx_rep);
                    for (uint32_t m = 0; m < S3_D_MOD; ++m) proxy.m_snap[m] = cs.m_snap_rep[m];
                    *out = proxy;
                }
                if (count_stats) stats.cold_summary_hits++;
                return RESOLVE_SUMMARY;
            }
        }
        // 4. Explicitly expired (zero silent aliasing!)
        if (count_stats) stats.expired_ref_resolutions++;
        return RESOLVE_EXPIRED;
    }

    ResolveStatus resolve_act_key(
        ActKey key,
        ActRecordV3S* out,
        ColdSummaryV3S* out_cold = nullptr,
        bool count_stats = true)
    {
        if (key == KEY_NONE) {
            if (count_stats) stats.expired_ref_resolutions++;
            return RESOLVE_EXPIRED;
        }
        for (uint32_t i = 0; i < hot_act_cap; ++i) {
            if (hot_acts[i].act_key == key) {
                if (hot_acts[i].pub_state == 0u) {
                    if (count_stats) stats.unpublished_guards++;
                    return RESOLVE_NOT_YET_PUBLISHED;
                }
                if (out) *out = hot_acts[i];
                if (count_stats) stats.retained_exact_hits++;
                return RESOLVE_EXACT;
            }
        }
        HotRef synthetic{S3_INVALID_SLOT, 0u, key};
        return resolve_hot_ref(synthetic, out, out_cold, count_stats);
    }

    // ------------------------------------------------------------------------
    // Multi-tier hot ring allocation & reclamation
    // ------------------------------------------------------------------------
    bool is_act_referenced_by_active_pending(ActKey key) const {
        if (key == KEY_NONE) return false;
        for (const auto& p : pending_preds) {
            if (p.lifecycle == PEND_COMMITTED && p.source_act_key == key) {
                return true;
            }
        }
        return false;
    }

    void evacuate_to_protected(const ActRecordV3S& rec) {
        // Avoid duplicate entry
        for (const auto& pr : protected_rare) {
            if (pr.act_key == rec.act_key) return;
        }
        // Find an empty slot first, else a slot not referenced by active pending
        uint32_t target = S3_INVALID_SLOT;
        for (uint32_t i = 0; i < S3_MAX_PROTECTED; ++i) {
            if (protected_rare[i].act_key == KEY_NONE) { target = i; break; }
        }
        if (target == S3_INVALID_SLOT) {
            for (uint32_t k = 0; k < S3_MAX_PROTECTED; ++k) {
                uint32_t idx = (protected_cursor + k) % S3_MAX_PROTECTED;
                if (!is_act_referenced_by_active_pending(protected_rare[idx].act_key)) {
                    target = idx;
                    protected_cursor = idx + 1u;
                    break;
                }
            }
        }
        if (target == S3_INVALID_SLOT) {
            target = protected_cursor % S3_MAX_PROTECTED;
            protected_cursor++;
        }
        protected_rare[target] = rec;
        stats.protected_rare_saved++;
    }

    uint32_t compress_to_cold(const ActRecordV3S& old) {
        uint32_t cslot = cold_cursor % cold_cap;
        cold_cursor++;
        ColdSummaryV3S cs{};
        cs.summary_key     = alloc_logical_key(ns, ns.next_summary_seq);
        cs.orig_node_key   = old.orig_node_key;
        cs.rep_act_key     = old.act_key;
        cs.boundary_parent = old.parent_a;
        cs.geom_key        = old.orig_geom_key;
        cs.time_min        = old.local_time;
        cs.time_max        = old.local_time;
        cs.coverage_count  = 1u;
        cs.sem_bucket      = old.sem_bucket;
        cs.provenance      = old.provenance;
        cs.salience        = old.salience;
        vec_copy(cs.z_rep, old.z_visit);
        vec_copy(cs.vel_out_rep, old.vel_out);
        vec_copy(cs.ctx_rep, old.ctx_carry);
        for (uint32_t m = 0; m < S3_D_MOD; ++m) cs.m_snap_rep[m] = old.m_snap[m];
        cold_summaries[cslot] = cs;
        index_cold_summary(cslot, cs.sem_bucket);
        stats.cold_summaries_written++;
        return cslot;
    }

    HotRef publish_activation(ActRecordV3S rec, bool publish_now = true) {
        uint32_t slot = hot_cursor % hot_act_cap;
        hot_cursor++;

        // Reclaim prior occupant cleanly before overwriting
        const ActRecordV3S& old = hot_acts[slot];
        if (old.act_key != KEY_NONE && old.pub_state == 1u) {
            bool must_protect = ((old.provenance & PROV_PINNED_RARE) != 0u) ||
                                is_act_referenced_by_active_pending(old.act_key);
            if (must_protect) {
                evacuate_to_protected(old);
            } else if (old.salience >= 0.40f ||
                       (old.provenance & (PROV_GROUNDED | PROV_CONVERGENCE | PROV_OBSERVED)) != 0u) {
                compress_to_cold(old);
            }
            // Else: simply expire; gen++ guarantees zero aliasing
        }

        uint32_t next_gen = hot_acts[slot].gen + 1u;
        if (next_gen == 0u) next_gen = 1u;

        if (rec.act_key == KEY_NONE) {
            rec.act_key = alloc_logical_key(ns, ns.next_act_seq);
        }
        rec.gen       = next_gen;
        rec.pub_state = 0u;
        rec.sem_bucket = compute_sem_bucket(rec.z_visit, geom_meta.lsh_planes);

        hot_acts[slot] = rec;
        if (publish_now) {
            hot_acts[slot].pub_state = 1u;
            stats.published_activations++;
        }
        return HotRef{slot, next_gen, rec.act_key};
    }

    bool finalize_publish(const HotRef& ref) {
        if (ref.slot >= hot_act_cap) return false;
        auto& rec = hot_acts[ref.slot];
        if (rec.act_key == ref.expected_key && rec.gen == ref.gen && rec.pub_state == 0u) {
            rec.pub_state = 1u;
            stats.published_activations++;
            return true;
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // Bounded NodeHistEntry[8] utility insertion (never blind modulo)
    // ------------------------------------------------------------------------
    void insert_node_hist_ref(
        uint32_t node_slot,
        const HotRef& href,
        uint32_t flags,
        float salience,
        uint64_t local_time,
        const ColdRef* cref_opt = nullptr)
    {
        if (node_slot >= num_nodes) return;
        auto& refs = nodes[node_slot].hist_refs;

        // 1. Check for empty slot
        uint32_t target = S3_INVALID_SLOT;
        for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
            if (refs[i].hot_ref.expected_key == KEY_NONE && refs[i].cold_ref.summary_key == KEY_NONE) {
                target = i;
                break;
            }
        }

        // 2. Utility-based eviction preserving PROV_PINNED_RARE and highest salience/recency
        if (target == S3_INVALID_SLOT) {
            float new_util = ((flags & PROV_PINNED_RARE) ? 1000.0f : 0.0f) + salience * 2.0f + 1.0f;
            float min_util = std::numeric_limits<float>::max();
            uint32_t victim = 0u;
            for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
                const auto& e = refs[i];
                bool rare = (e.flags & PROV_PINNED_RARE) != 0u;
                bool live = peek_hot_or_protected_valid(e.hot_ref);
                uint64_t age = (local_time > e.local_time) ? (local_time - e.local_time) : 0ULL;
                float recency = 1.0f / (1.0f + 0.02f * float(age));
                float u = (rare ? 1000.0f : 0.0f) + e.salience * 2.0f + recency - (live ? 0.0f : 0.75f);
                if (u < min_util) {
                    min_util = u;
                    victim = i;
                }
            }
            // Do not let a low-utility non-rare entry evict a strictly higher-utility pinned-rare entry
            if (new_util < min_util && (refs[victim].flags & PROV_PINNED_RARE) != 0u) {
                return;
            }
            target = victim;
        }

        NodeHistEntry entry{};
        entry.hot_ref    = href;
        entry.cold_ref   = cref_opt ? *cref_opt : ColdRef{KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
        entry.flags      = flags;
        entry.salience   = salience;
        entry.local_time = local_time;
        refs[target] = entry;
    }

    // ------------------------------------------------------------------------
    // Wave-start immutable head snapshot (for causal DAG convergence)
    // ------------------------------------------------------------------------
    void snapshot_frontier_heads() {
        prev_head_snaps.assign(num_frontiers, HeadSnapshotV3S{});
        for (uint32_t i = 0; i < num_frontiers; ++i) {
            const auto& fr = frontiers[i];
            if (fr.status != FRONTIER_ACTIVE && fr.status != FRONTIER_WEAK && fr.status != FRONTIER_RETRO) {
                continue;
            }
            if (fr.head_ref.expected_key == KEY_NONE) continue;
            ActRecordV3S hrec{};
            ResolveStatus st = resolve_hot_ref(fr.head_ref, &hrec, nullptr, false);
            if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
            HeadSnapshotV3S snap{};
            snap.act_key    = hrec.act_key;
            snap.traj_key   = fr.traj_key;
            snap.node_key   = fr.cur_node_key;
            snap.geom_key   = fr.geom_key;
            snap.local_time = hrec.local_time;
            snap.valid      = 1u;
            snap.sem_bucket = hrec.sem_bucket;
            vec_copy(snap.z_head, hrec.z_visit);
            vec_copy(snap.vel_out, hrec.vel_out);
            vec_copy(snap.ctx_carry, hrec.ctx_carry);
            prev_head_snaps[i] = snap;
        }
    }

    // ------------------------------------------------------------------------
    // 5-Source Causal Historical Factor Gather
    // ------------------------------------------------------------------------
    HistFactorResult gather_hist_factors(const FrontierV3S& f, const RegionParamsS3& reg) {
        HistFactorResult res{};
        struct Factor {
            float vel[S3_DIM];
            float w;
        };
        std::vector<Factor> factors;
        factors.reserve(32);

        std::vector<ActKey> seen_acts;
        std::vector<ActKey> seen_other_parents;
        seen_acts.reserve(32);
        seen_other_parents.reserve(16);

        auto already_seen_act = [&](ActKey k) -> bool {
            if (k == KEY_NONE) return false;
            for (ActKey a : seen_acts) if (a == k) return true;
            return false;
        };
        auto already_seen_parent = [&](ActKey p) -> bool {
            if (p == KEY_NONE) return false;
            for (ActKey a : seen_other_parents) if (a == p) return true;
            return false;
        };

        float recall_gain = std::clamp(reg.mod_vec[0] * (1.0f - 0.45f * reg.mod_vec[1]), 0.1f, 4.0f);

        // Source 1: Own causal ancestry (up to 4 hops)
        if (!ablation.disable_own_hist && f.head_ref.expected_key != KEY_NONE) {
            HotRef cur_ref = f.head_ref;
            ActKey next_key = KEY_NONE;
            float hop_decay = 0.90f;
            for (int hop = 0; hop < 4; ++hop) {
                ActRecordV3S anc{};
                ResolveStatus st = (hop == 0)
                    ? resolve_hot_ref(cur_ref, &anc, nullptr, false)
                    : resolve_act_key(next_key, &anc, nullptr, false);
                if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) break;
                if (geom_key_eq(anc.orig_geom_key, f.geom_key) && !already_seen_act(anc.act_key)) {
                    seen_acts.push_back(anc.act_key);
                    float ctx_sim = 0.35f + 0.65f * std::max(0.0f, vec_dot(anc.ctx_carry, f.ctx_carry));
                    float w = hop_decay * ctx_sim * (0.5f + anc.salience) * recall_gain;
                    Factor fac{};
                    vec_copy(fac.vel, anc.vel_out);
                    fac.w = w;
                    factors.push_back(fac);
                    res.own_count++;
                    stats.own_hist_factors_used++;
                }
                next_key = anc.parent_a;
                if (next_key == KEY_NONE) break;
                hop_decay *= 0.60f;
            }
        }

        // Source 2: Same node's bounded NodeHistEntry[8]
        if (f.cur_node_slot < num_nodes && nodes[f.cur_node_slot].maturity != NODE_EMPTY &&
            nodes[f.cur_node_slot].maturity != NODE_PRUNED) {
            const NodeV3S& cur_nd = nodes[f.cur_node_slot];
            for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
                const auto& he = cur_nd.hist_refs[i];
                if (he.hot_ref.expected_key == KEY_NONE) continue;
                ActRecordV3S rec{};
                ResolveStatus st = resolve_hot_ref(he.hot_ref, &rec, nullptr, false);
                if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                if (!geom_key_eq(rec.orig_geom_key, f.geom_key)) continue;
                if (already_seen_act(rec.act_key)) continue;

                bool is_other_traj = (rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key);
                if (is_other_traj) {
                    if (ablation.disable_other_traj_hist) continue;
                    if (already_seen_parent(rec.parent_a)) continue;
                    if (rec.parent_a != KEY_NONE) seen_other_parents.push_back(rec.parent_a);
                }
                seen_acts.push_back(rec.act_key);

                float ctx_sim = 0.30f + 0.70f * std::max(0.0f, vec_dot(rec.ctx_carry, f.ctx_carry));
                float w = 0.65f * ctx_sim * (0.4f + rec.salience) * recall_gain;
                Factor fac{};
                vec_copy(fac.vel, rec.vel_out);
                fac.w = w;
                factors.push_back(fac);
                if (is_other_traj) {
                    if (w > 0.0f && vec_norm2(rec.vel_out) > 1e-12f &&
                        rec.act_key != f.head_ref.expected_key &&
                        w > res.contributing_other_weight) {
                        res.contributing_other_weight = w;
                        res.contributing_other_act_key = rec.act_key;
                    }
                    res.other_traj_count++;
                    stats.other_traj_factors_used++;
                } else {
                    res.same_node_count++;
                    stats.same_node_factors_used++;
                }
            }
        }

        // Source 3: Nearby nodes (intra-tile + cross-tile semantic LSH)
        uint32_t sem_b = compute_sem_bucket(f.z_head, geom_meta.lsh_planes);
        if (!ablation.disable_nearby_hist) {
            uint32_t buckets_to_check[3] = { sem_b, sem_b ^ 1u, sem_b ^ 2u };
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                uint32_t b = buckets_to_check[bi];
                for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                    uint32_t nslot = sem_node_buckets[b][j];
                    if (nslot == S3_INVALID_SLOT || nslot >= num_nodes || nslot == f.cur_node_slot) continue;
                    const NodeV3S& nb = nodes[nslot];
                    if (nb.maturity != NODE_MATURE && nb.maturity != NODE_TENTATIVE) continue;
                    if (!geom_key_eq(nb.geom_key, f.geom_key)) continue;
                    float cos_sim = vec_dot(f.z_head, nb.z_proto);
                    if (cos_sim < 0.15f) continue;

                    uint32_t gathered_here = 0u;
                    for (uint32_t h = 0; h < S3_NODE_HIST_REFS && gathered_here < 2u; ++h) {
                        const auto& he = nb.hist_refs[h];
                        if (he.hot_ref.expected_key == KEY_NONE) continue;
                        ActRecordV3S rec{};
                        ResolveStatus st = resolve_hot_ref(he.hot_ref, &rec, nullptr, false);
                        if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                        if (!geom_key_eq(rec.orig_geom_key, f.geom_key)) continue;
                        if (already_seen_act(rec.act_key)) continue;
                        bool is_other_nb = (rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key);
                        if (ablation.disable_other_traj_hist && is_other_nb) {
                            continue;
                        }
                        seen_acts.push_back(rec.act_key);
                        float ctx_sim = 0.30f + 0.70f * std::max(0.0f, vec_dot(rec.ctx_carry, f.ctx_carry));
                        float w = 0.60f * cos_sim * ctx_sim * (0.4f + rec.salience) * recall_gain;
                        Factor fac{};
                        vec_copy(fac.vel, rec.vel_out);
                        fac.w = w;
                        factors.push_back(fac);
                        if (is_other_nb && w > 0.0f && vec_norm2(rec.vel_out) > 1e-12f &&
                            rec.act_key != f.head_ref.expected_key &&
                            w > res.contributing_other_weight) {
                            res.contributing_other_weight = w;
                            res.contributing_other_act_key = rec.act_key;
                        }
                        gathered_here++;
                        res.nearby_count++;
                        stats.nearby_node_factors_used++;
                        if (nb.tile_id != f.tile_id) {
                            res.cross_tile_count++;
                            stats.cross_tile_nearby_hits++;
                            stats.cross_tile_msgs++;
                        }
                    }
                }
            }
        }

        // Source 4: Other trajectory fragments (immutable wave-start head snapshots + hot_acts, with shared-ancestry parent_a dedup)
        if (!ablation.disable_other_traj_hist) {
            uint32_t added_other = 0u;
            for (const auto& snap : prev_head_snaps) {
                if (added_other >= 6u) break;
                if (!snap.valid || snap.act_key == KEY_NONE) continue;
                if (snap.traj_key == KEY_NONE || snap.traj_key == f.traj_key) continue;
                if (!geom_key_eq(snap.geom_key, f.geom_key)) continue;
                if (already_seen_act(snap.act_key)) continue;
                ActRecordV3S srec{};
                ResolveStatus st = resolve_act_key(snap.act_key, &srec, nullptr, false);
                if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                if (already_seen_parent(srec.parent_a)) continue;

                float cos_sim = vec_dot(f.z_head, snap.z_head);
                if (cos_sim < 0.25f) continue;

                seen_acts.push_back(snap.act_key);
                if (srec.parent_a != KEY_NONE) seen_other_parents.push_back(srec.parent_a);

                float w = 0.55f * cos_sim * (0.4f + srec.salience) * recall_gain;
                Factor fac{};
                vec_copy(fac.vel, snap.vel_out);
                fac.w = w;
                factors.push_back(fac);
                if (w > 0.0f && vec_norm2(snap.vel_out) > 1e-12f &&
                    snap.act_key != f.head_ref.expected_key &&
                    w > res.contributing_other_weight) {
                    res.contributing_other_weight = w;
                    res.contributing_other_act_key = snap.act_key;
                }
                added_other++;
                res.other_traj_count++;
                stats.other_traj_factors_used++;
            }
            for (uint32_t i = 0; i < hot_act_cap && added_other < 6u; ++i) {
                const ActRecordV3S& rec = hot_acts[i];
                if (rec.act_key == KEY_NONE || rec.pub_state == 0u) continue;
                if (rec.traj_key == KEY_NONE || rec.traj_key == f.traj_key) continue;
                if (!geom_key_eq(rec.orig_geom_key, f.geom_key)) continue;
                if (already_seen_act(rec.act_key)) continue;
                if (already_seen_parent(rec.parent_a)) continue;

                float cos_sim = vec_dot(f.z_head, rec.z_visit);
                if (cos_sim < 0.25f) continue;

                seen_acts.push_back(rec.act_key);
                if (rec.parent_a != KEY_NONE) seen_other_parents.push_back(rec.parent_a);

                float w = 0.55f * cos_sim * (0.4f + rec.salience) * recall_gain;
                Factor fac{};
                vec_copy(fac.vel, rec.vel_out);
                fac.w = w;
                factors.push_back(fac);
                if (w > 0.0f && vec_norm2(rec.vel_out) > 1e-12f &&
                    rec.act_key != f.head_ref.expected_key &&
                    w > res.contributing_other_weight) {
                    res.contributing_other_weight = w;
                    res.contributing_other_act_key = rec.act_key;
                }
                added_other++;
                res.other_traj_count++;
                stats.other_traj_factors_used++;
            }
        }

        // Source 5: Semantic-bucketed ColdSummaryV3S
        if (!ablation.disable_cold_hist) {
            uint32_t cbuckets[2] = { sem_b, sem_b ^ 1u };
            for (uint32_t bi = 0; bi < 2u; ++bi) {
                uint32_t b = cbuckets[bi];
                for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                    uint32_t cslot = cold_bucket_idx[b][j];
                    if (cslot == S3_INVALID_SLOT || cslot >= cold_cap) continue;
                    const ColdSummaryV3S& cs = cold_summaries[cslot];
                    if (cs.summary_key == KEY_NONE) continue;
                    if (!geom_key_eq(cs.geom_key, f.geom_key)) continue;
                    if (already_seen_act(cs.rep_act_key)) continue;
                    float cos_sim = vec_dot(f.z_head, cs.z_rep);
                    if (cos_sim < 0.15f) continue;

                    seen_acts.push_back(cs.rep_act_key);
                    float w = 0.55f * cos_sim * (0.35f + cs.salience) * recall_gain;
                    Factor fac{};
                    vec_copy(fac.vel, cs.vel_out_rep);
                    fac.w = w;
                    factors.push_back(fac);
                    res.cold_count++;
                    stats.cold_summary_hits++;
                }
            }
        }

        // Causal shuffle ablation: scramble historical velocity directions while keeping norms
        if (ablation.shuffle_hist_factors) {
            for (size_t fi = 0; fi < factors.size(); ++fi) {
                float tmp[S3_DIM];
                uint32_t shift = uint32_t((fi * 7u + 13u) % S3_DIM);
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    float sign = ((d + fi) & 1u) ? -1.0f : 1.0f;
                    tmp[d] = sign * factors[fi].vel[(d + shift) % S3_DIM];
                }
                vec_copy(factors[fi].vel, tmp);
            }
        }

        // Aggregate weighted historical velocity
        vec_zero(res.weighted_vel);
        res.total_weight = 0.0f;
        for (const auto& fac : factors) {
            for (uint32_t d = 0; d < S3_DIM; ++d) res.weighted_vel[d] += fac.w * fac.vel[d];
            res.total_weight += fac.w;
        }
        if (res.total_weight > 1e-6f) {
            float inv = 1.0f / res.total_weight;
            for (uint32_t d = 0; d < S3_DIM; ++d) res.weighted_vel[d] *= inv;
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // Morphogenesis: sprout tentative, prune & remap
    // ------------------------------------------------------------------------
    uint32_t sprout_tentative_node(const float z[S3_DIM], GeometryKey gk, uint32_t region_id) {
        uint32_t r = region_id % S3_NUM_REGIONS;
        if ((regions[r].freeze_mask & FREEZE_SPROUT) != 0u) return S3_INVALID_SLOT;

        uint32_t slot = S3_INVALID_SLOT;
        for (uint32_t i = 0; i < num_nodes; ++i) {
            if (nodes[i].maturity == NODE_EMPTY) { slot = i; break; }
        }
        if (slot == S3_INVALID_SLOT) {
            for (uint32_t i = 0; i < num_nodes; ++i) {
                if (nodes[i].maturity == NODE_PRUNED) { slot = i; break; }
            }
        }
        if (slot == S3_INVALID_SLOT) return S3_INVALID_SLOT;

        NodeV3S& nd = nodes[slot];
        uint32_t next_gen = nd.gen + 1u;
        if (next_gen == 0u) next_gen = 1u;
        nd = NodeV3S{};
        nd.node_key         = alloc_logical_key(ns, ns.next_node_seq);
        nd.remap_target_key = KEY_NONE;
        nd.geom_key         = gk;
        nd.gen              = next_gen;
        nd.maturity         = NODE_TENTATIVE;
        nd.region_id        = r;
        nd.tile_id          = slot / S3_TILE_NODES;
        nd.visit_count      = 1u;
        nd.useful_hits      = 1u;
        vec_copy(nd.z_proto, z);
        vec_normalize(nd.z_proto);
        for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
            nd.edges[e].dst_key = KEY_NONE;
            nd.edges[e].dst_slot_hint = S3_INVALID_SLOT;
        }
        for (uint32_t h = 0; h < S3_NODE_HIST_REFS; ++h) {
            nd.hist_refs[h].hot_ref = {S3_INVALID_SLOT, 0u, KEY_NONE};
            nd.hist_refs[h].cold_ref = {KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
        }
        index_node_semantic(slot);
        stats.nodes_sprouted_tentative++;
        return slot;
    }

    bool prune_and_remap_node(uint32_t slot, uint32_t target_slot, uint64_t now_time) {
        if (slot >= num_nodes || target_slot >= num_nodes || slot == target_slot) return false;
        NodeV3S& nd = nodes[slot];
        if (nd.maturity == NODE_EMPTY || nd.maturity == NODE_PRUNED) return false;
        if ((regions[nd.region_id % S3_NUM_REGIONS].freeze_mask & FREEZE_PRUNE) != 0u) return false;
        if (nodes[target_slot].maturity == NODE_EMPTY || nodes[target_slot].maturity == NODE_PRUNED) return false;

        NodeKey old_k = nd.node_key;
        NodeKey new_k = nodes[target_slot].node_key;
        nd.remap_target_key = new_k;
        nd.maturity = NODE_PRUNED;
        remove_node_from_sem_index(slot);

        if (remaps.size() < S3_MAX_REMAPS) {
            remaps.push_back(NodeRemapRecord{old_k, new_k, now_time});
        }
        stats.nodes_pruned++;
        return true;
    }

    uint32_t find_node_by_key(NodeKey key) const {
        if (key == KEY_NONE) return S3_INVALID_SLOT;
        for (uint32_t i = 0; i < num_nodes; ++i) {
            if (nodes[i].node_key == key && nodes[i].maturity != NODE_EMPTY && nodes[i].maturity != NODE_PRUNED) {
                return i;
            }
        }
        return S3_INVALID_SLOT;
    }

    uint32_t resolve_candidate_node(const float z[S3_DIM], GeometryKey gk, float thresh_sq, float* out_dist_sq = nullptr) const {
        uint32_t best = S3_INVALID_SLOT;
        float best_d2 = thresh_sq;
        // Fast semantic LSH bucket lookup first
        uint32_t b = compute_sem_bucket(z, geom_meta.lsh_planes);
        uint32_t bcheck[3] = {b, b ^ 1u, b ^ 2u};
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                uint32_t s = sem_node_buckets[bcheck[bi]][j];
                if (s == S3_INVALID_SLOT || s >= num_nodes) continue;
                const auto& nd = nodes[s];
                if (nd.maturity != NODE_MATURE && nd.maturity != NODE_TENTATIVE) continue;
                if (!geom_key_eq(nd.geom_key, gk)) continue;
                float d2 = vec_dist_sq(z, nd.z_proto);
                if (d2 <= best_d2) { best_d2 = d2; best = s; }
            }
        }
        // Fallback exact scan for small graphs so candidate resolution is exact
        if (best == S3_INVALID_SLOT && num_nodes <= 1024u) {
            for (uint32_t s = 0; s < num_nodes; ++s) {
                const auto& nd = nodes[s];
                if (nd.maturity != NODE_MATURE && nd.maturity != NODE_TENTATIVE) continue;
                if (!geom_key_eq(nd.geom_key, gk)) continue;
                float d2 = vec_dist_sq(z, nd.z_proto);
                if (d2 <= best_d2) { best_d2 = d2; best = s; }
            }
        }
        if (out_dist_sq) *out_dist_sq = best_d2;
        return best;
    }

    // ------------------------------------------------------------------------
    // Frontier Management
    // ------------------------------------------------------------------------
    uint32_t spawn_frontier(
        uint32_t status,
        uint32_t start_node_slot,
        const float z_init[S3_DIM],
        const float vel_init[S3_DIM],
        const float ctx_init[S3_DIM],
        uint64_t now_time,
        HotRef head_ref = {S3_INVALID_SLOT, 0u, KEY_NONE},
        float cadence_scale_mult = 1.0f)
    {
        uint32_t f_idx = S3_INVALID_SLOT;
        for (uint32_t i = 0; i < num_frontiers; ++i) {
            if (frontiers[i].status == FRONTIER_EMPTY || frontiers[i].status == FRONTIER_EXPIRED) {
                f_idx = i;
                break;
            }
        }
        if (f_idx == S3_INVALID_SLOT) return S3_INVALID_SLOT;

        uint32_t r = (start_node_slot < num_nodes) ? (nodes[start_node_slot].region_id % S3_NUM_REGIONS) : 0u;
        const auto& reg = regions[r];
        FrontierV3S f{};
        f.traj_key        = alloc_logical_key(ns, ns.next_traj_seq);
        f.head_ref        = head_ref;
        f.cur_node_slot   = (start_node_slot < num_nodes) ? start_node_slot : S3_INVALID_SLOT;
        f.cur_node_key    = (start_node_slot < num_nodes) ? nodes[start_node_slot].node_key : KEY_NONE;
        f.tile_id         = (start_node_slot < num_nodes) ? nodes[start_node_slot].tile_id : 0u;
        f.prog_id         = reg.default_prog_id;
        f.status          = status;
        f.branch_budget   = (status == FRONTIER_ACTIVE) ? 2u : 0u;
        f.steps_done      = 0u;
        f.local_time      = now_time;
        f.cadence_dt      = reg.cadence_dt * cadence_scale_mult;
        f.tau_sens        = reg.tau_sens;
        f.omega_phase     = reg.omega_phase;
        f.phase_acc       = 0.0f;
        f.next_ready_time = now_time;
        f.energy          = (status == FRONTIER_WEAK) ? 0.55f : 1.0f;
        f.priority        = (status == FRONTIER_WEAK) ? 0.45f : 0.85f;
        f.uncertainty     = 0.50f;
        f.env_likelihood  = 0.50f;
        f.last_err        = 0.0f;
        f.geom_key        = geom_meta.key;
        vec_copy(f.z_head, z_init);
        vec_normalize(f.z_head);
        if (vel_init) vec_copy(f.vel_cur, vel_init); else vec_zero(f.vel_cur);
        if (ctx_init) { vec_copy(f.ctx_carry, ctx_init); vec_normalize(f.ctx_carry); }
        else vec_copy(f.ctx_carry, f.z_head);

        frontiers[f_idx] = f;
        return f_idx;
    }

    // ------------------------------------------------------------------------
    // Pending Prediction Allocation & Expiration
    // ------------------------------------------------------------------------
    uint32_t alloc_pending_slot() {
        for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
            if (pending_preds[i].lifecycle == PEND_FREE) return i;
        }
        // Prefer overwriting grounded or expired entries to protect active ungrounded ones
        for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
            if (pending_preds[i].lifecycle == PEND_GROUNDED || pending_preds[i].lifecycle == PEND_EXPIRED) return i;
        }
        // Fallback: oldest commit_time
        uint32_t oldest = 0u;
        uint64_t best_t = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
            if (pending_preds[i].commit_time < best_t) {
                best_t = pending_preds[i].commit_time;
                oldest = i;
            }
        }
        return oldest;
    }

    void expire_pending_predictions(uint64_t now_time) {
        for (auto& p : pending_preds) {
            if (p.lifecycle == PEND_COMMITTED) {
                if (now_time > p.expected_time + uint64_t(p.accept_window)) {
                    p.lifecycle = PEND_EXPIRED;
                    p.expired   = 1u;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step Frontier (History-Steered Continuous Movement Prediction)
    // ------------------------------------------------------------------------
    bool step_frontier(
        uint32_t f_idx,
        uint64_t now_time,
        uint64_t corr_id_opt = 0ULL,
        bool force_step = false,
        PendingPredV3S* out_pred = nullptr)
    {
        if (f_idx >= num_frontiers) return false;
        FrontierV3S& f = frontiers[f_idx];
        if (f.status != FRONTIER_ACTIVE && f.status != FRONTIER_WEAK && f.status != FRONTIER_RETRO) {
            return false;
        }
        if (!force_step && now_time < f.next_ready_time) return false;

        // Snapshot published frontier heads when stepping outside a wave
        if (!in_wave_) {
            snapshot_frontier_heads();
        }

        // Validate head_ref cleanly (counts exact/summary/expired stats)
        if (f.head_ref.expected_key != KEY_NONE) {
            ActRecordV3S head_rec{};
            (void)resolve_hot_ref(f.head_ref, &head_rec, nullptr, true);
        }

        uint32_t r_id = (f.cur_node_slot < num_nodes) ? (nodes[f.cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
        const RegionParamsS3& reg = regions[r_id];
        const MicroProgramV3S& prog = progs[f.prog_id % S3_MAX_PROGS];
        if (prog.law_version > 1u || prog.prog_id >= 4u) {
            stats.custom_prog_execs++;
        }

        // Pre-step snapshots & per-step register state for MicroProgramV3S execution
        HistFactorResult hf{};
        bool mod_applied = false;
        bool pred_committed = false;
        bool resolve_ran = false;
        bool need_sprout = false;
        bool emitted_act = false;

        float eff_dt = std::clamp(f.cadence_dt * prog.cadence_scale, 0.25f, 32.0f);
        float dt_step = std::clamp(0.35f * eff_dt, 0.10f, 0.75f);
        float z_hat_h1[S3_DIM];
        float z_hat_h2[S3_DIM];
        vec_copy(z_hat_h1, f.z_head);
        vec_copy(z_hat_h2, f.z_head);

        float uncertainty = f.uncertainty;
        float env_likelihood = f.env_likelihood;
        float priority = f.priority;

        uint32_t p_slot = S3_INVALID_SLOT;
        PredKey committed_pred_key = KEY_NONE;
        uint32_t resolved_slot = S3_INVALID_SLOT;
        NodeKey resolved_key = KEY_NONE;
        HotRef new_ref = f.head_ref;
        uint32_t last_rec_prov = 0u;
        float last_rec_salience = 0.0f;

        const uint32_t n_ins = std::min(prog.instr_count, S3_MAX_PROG_LEN);
        for (uint32_t pc = 0; pc < n_ins; ++pc) {
            const uint8_t op = prog.code[pc].opcode;
            if (op == SMOP_NOP) {
                continue;
            } else if (op == SMOP_HALT) {
                break;
            } else if (op == SMOP_GATHER_HIST) {
                // 1. Gather 5-source historical factors
                hf = gather_hist_factors(f, reg);
            } else if (op == SMOP_MOD_APPLY) {
                // 2. Apply 6D modulation (decoupled cadence, phase)
                mod_applied = true;
                float tempo = std::max(0.15f, reg.mod_vec[2]);
                eff_dt = std::clamp(f.cadence_dt * prog.cadence_scale / tempo, 0.25f, 32.0f);
                f.phase_acc += f.omega_phase * eff_dt;
                dt_step = std::clamp(0.35f * eff_dt, 0.10f, 0.75f);
            } else if (op == SMOP_PREDICT_CONT) {
                // Optional directed edge prior from current node
                float edge_vel[S3_DIM]{};
                bool has_edge_prior = false;
                if (f.cur_node_slot < num_nodes && nodes[f.cur_node_slot].maturity != NODE_EMPTY) {
                    float best_w = 0.0f;
                    for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
                        const auto& ed = nodes[f.cur_node_slot].edges[e];
                        if (ed.dst_key != KEY_NONE && ed.grounded_updates > 0u && ed.weight > best_w) {
                            best_w = ed.weight;
                            vec_copy(edge_vel, ed.delta_z);
                            has_edge_prior = true;
                        }
                    }
                }

                // 3. Continuous movement prediction z_hat_h1
                float vel_h1[S3_DIM];
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    vel_h1[d] = prog.vel_weight * f.vel_cur[d]
                              + prog.hist_weight * hf.weighted_vel[d]
                              + (has_edge_prior ? 0.20f * edge_vel[d] : 0.0f)
                              + 0.08f * f.ctx_carry[d];
                    z_hat_h1[d] = f.z_head[d] + dt_step * vel_h1[d];
                }
                vec_normalize(z_hat_h1);

                // Genuine conditional 2nd-step rollout z_hat_h2 (queries local semantic neighborhood at z_hat_h1!)
                float vel_mid[S3_DIM], ctx_mid[S3_DIM], vel_hist_h2[S3_DIM]{};
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    vel_mid[d] = z_hat_h1[d] - f.z_head[d];
                    ctx_mid[d] = 0.75f * f.ctx_carry[d] + 0.25f * z_hat_h1[d];
                }
                vec_normalize(ctx_mid);

                uint32_t b_h1 = compute_sem_bucket(z_hat_h1, geom_meta.lsh_planes);
                float w_h2_sum = 0.0f;
                for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                    uint32_t ns_h1 = sem_node_buckets[b_h1][j];
                    if (ns_h1 == S3_INVALID_SLOT || ns_h1 >= num_nodes) continue;
                    const auto& nd = nodes[ns_h1];
                    if (nd.maturity != NODE_MATURE && nd.maturity != NODE_TENTATIVE) continue;
                    if (!geom_key_eq(nd.geom_key, f.geom_key)) continue;
                    float sim = std::max(0.0f, vec_dot(z_hat_h1, nd.z_proto));
                    if (sim > 0.2f && nd.edges[0].dst_key != KEY_NONE) {
                        for (uint32_t d = 0; d < S3_DIM; ++d) vel_hist_h2[d] += sim * nd.edges[0].delta_z[d];
                        w_h2_sum += sim;
                    }
                }
                // Also incorporate a smooth curvature turn conditioned on phase & z_hat_h1
                float phase_turn = 0.12f * std::sin(f.phase_acc + 0.5f);
                if (w_h2_sum > 1e-5f) {
                    float inv = 1.0f / w_h2_sum;
                    for (uint32_t d = 0; d < S3_DIM; ++d) vel_hist_h2[d] *= inv;
                }
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    float rot_d = z_hat_h1[(d + 1u) % S3_DIM] - z_hat_h1[(d + S3_DIM - 1u) % S3_DIM];
                    float v2 = prog.vel_weight * vel_mid[d]
                             + prog.hist_weight * vel_hist_h2[d]
                             + 0.10f * ctx_mid[d]
                             + phase_turn * rot_d;
                    z_hat_h2[d] = z_hat_h1[d] + dt_step * v2;
                }
                vec_normalize(z_hat_h2);

                // Uncertainty, env_likelihood (distinct from priority & energy!)
                uncertainty = std::clamp(0.85f / (1.0f + hf.total_weight) + 0.30f * f.last_err, 0.05f, 1.0f);
                env_likelihood = std::clamp(1.0f - 0.65f * uncertainty, 0.05f, 0.99f);
                if (mod_applied) {
                    priority = std::clamp(
                        f.energy * (0.45f + 0.55f * uncertainty) * reg.mod_vec[0] * (1.0f - 0.35f * reg.mod_vec[1])
                        + 0.30f * reg.mod_vec[5],
                        0.01f, 10.0f);
                } else {
                    priority = std::clamp(f.energy * (0.45f + 0.55f * uncertainty), 0.01f, 10.0f);
                }

                // 4. Commit PendingPredV3S BEFORE candidate resolution and BEFORE observation!
                p_slot = alloc_pending_slot();
                PendingPredV3S pp{};
                pp.pred_key          = alloc_logical_key(ns, ns.next_pred_seq);
                pp.corr_id           = corr_id_opt;
                pp.source_act_key    = f.head_ref.expected_key;
                pp.traj_key          = f.traj_key;
                pp.resolved_node_key = KEY_NONE;
                pp.geom_key          = f.geom_key;
                pp.commit_time       = now_time;
                pp.expected_time     = now_time + uint64_t(std::max(1.0f, std::round(eff_dt)));
                pp.accept_window     = uint32_t(std::max(4.0f, std::round(eff_dt * 4.0f)));
                pp.horizon_steps       = 1u;
                pp.lifecycle           = PEND_COMMITTED;
                pp.committed           = 1u;
                pp.grounded            = 0u;
                pp.expired             = 0u;
                pp.prompt_profile_hash = geom_meta.prompt_profile_hash;
                pp.uncertainty       = uncertainty;
                pp.env_likelihood    = env_likelihood;
                pp.pred_err_l2       = 0.0f;
                vec_copy(pp.z_hat_h1, z_hat_h1);
                vec_copy(pp.z_hat_h2, z_hat_h2);
                vec_zero(pp.z_observed);
                pending_preds[p_slot] = pp;
                committed_pred_key = pp.pred_key;
                pred_committed = true;
                stats.predictions_committed++;
            } else if (op == SMOP_RESOLVE_CAND) {
                // 5. Optional sparse candidate resolution (may remain UNMATCHED = 0!)
                resolve_ran = true;
                float best_d2 = 0.0f;
                resolved_slot = resolve_candidate_node(z_hat_h1, f.geom_key, reg.unmatched_thresh_sq, &best_d2);
                resolved_key = KEY_NONE;
                if (resolved_slot != S3_INVALID_SLOT) {
                    resolved_key = nodes[resolved_slot].node_key;
                    if (pred_committed) pending_preds[p_slot].resolved_node_key = resolved_key;
                    nodes[resolved_slot].visit_count++;
                    nodes[resolved_slot].useful_hits++;
                } else {
                    if (pred_committed) pending_preds[p_slot].resolved_node_key = KEY_NONE;
                    stats.unmatched_predictions++;
                    need_sprout = true;
                }
            } else if (op == SMOP_EMIT_ACT) {
                // 6. Causal DAG parent_b: ONLY from published other-trajectory activation that genuinely
                //    contributed nonzero weight to weighted_vel BEFORE forecasting (never mere proximity!)
                ActKey conv_parent_b = (hf.contributing_other_act_key != KEY_NONE &&
                                        hf.contributing_other_act_key != f.head_ref.expected_key)
                                       ? hf.contributing_other_act_key
                                       : KEY_NONE;
                if (conv_parent_b != KEY_NONE) {
                    stats.convergences_created++;
                }

                // 7. Publish immutable ActRecordV3S
                ActRecordV3S rec{};
                rec.parent_a      = f.head_ref.expected_key;
                rec.parent_b      = conv_parent_b;
                rec.traj_key      = f.traj_key;
                rec.orig_node_key = (resolved_slot != S3_INVALID_SLOT) ? nodes[resolved_slot].node_key : f.cur_node_key;
                rec.orig_geom_key = f.geom_key;
                rec.pred_key      = committed_pred_key;
                rec.evid_key      = KEY_NONE;
                rec.local_time    = now_time;
                rec.provenance    = PROV_IMAGINED
                                  | (f.status == FRONTIER_WEAK ? PROV_WEAK_BRANCH : 0u)
                                  | (f.status == FRONTIER_RETRO ? PROV_RETRO_BRANCH : 0u)
                                  | ((resolve_ran && resolved_key == KEY_NONE) ? PROV_UNMATCHED_GAP : 0u)
                                  | (conv_parent_b != KEY_NONE ? PROV_CONVERGENCE : 0u);
                rec.salience      = std::clamp(0.30f + 0.45f * uncertainty + (mod_applied ? 0.20f * reg.mod_vec[5] : 0.0f), 0.05f, 1.0f);
                rec.energy_snap   = f.energy;
                vec_copy(rec.z_visit, z_hat_h1);
                vec_copy(rec.vel_in, f.vel_cur);
                for (uint32_t d = 0; d < S3_DIM; ++d) rec.vel_out[d] = z_hat_h1[d] - f.z_head[d];
                vec_copy(rec.ctx_carry, f.ctx_carry);
                for (uint32_t m = 0; m < S3_D_MOD; ++m) rec.m_snap[m] = reg.mod_vec[m];

                new_ref = publish_activation(rec, true);
                emitted_act = true;
                last_rec_prov = rec.provenance;
                last_rec_salience = rec.salience;
                if (pred_committed) {
                    pending_preds[p_slot].source_act_key = new_ref.expected_key;
                }
                if (resolved_slot != S3_INVALID_SLOT) {
                    insert_node_hist_ref(resolved_slot, new_ref, rec.provenance, rec.salience, now_time);
                }
            } else if (op == SMOP_PLASTICITY) {
                // Evidence-bound plasticity happens in ingest_organ_packet; here only update local eligibility trace (no ungrounded weight/geom change)
                if (resolved_slot != S3_INVALID_SLOT && (reg.freeze_mask & FREEZE_GEOM) == 0u) {
                    nodes[resolved_slot].elig = std::clamp(nodes[resolved_slot].elig * 0.9f + 0.1f * prog.lr_mult, 0.0f, 4.0f);
                }
            } else if (op == SMOP_MORPHO_CHECK) {
                // Morphogenesis: mature revisited tentative nodes or sprout tentative node on unmatched prediction
                if (resolved_slot != S3_INVALID_SLOT) {
                    if (nodes[resolved_slot].maturity == NODE_TENTATIVE && nodes[resolved_slot].useful_hits >= 3u) {
                        nodes[resolved_slot].maturity = NODE_MATURE;
                        stats.nodes_matured++;
                    }
                } else if (need_sprout) {
                    uint32_t sprouted = sprout_tentative_node(z_hat_h1, f.geom_key, r_id);
                    if (sprouted != S3_INVALID_SLOT) {
                        resolved_slot = sprouted;
                        if (emitted_act) {
                            insert_node_hist_ref(resolved_slot, new_ref, last_rec_prov, last_rec_salience, now_time);
                        }
                    }
                }
            } else if (op == SMOP_FORK_WEAK) {
                // Weak branch fork (independent slower cadence)
                float next_energy = std::max(0.0f, f.energy - 0.04f);
                if (f.status == FRONTIER_ACTIVE && next_energy >= 0.05f && f.branch_budget > 0u &&
                    (reg.freeze_mask & FREEZE_FORK) == 0u &&
                    (uncertainty + 0.35f * reg.mod_vec[4]) > prog.fork_thresh) {
                    float fork_vel[S3_DIM];
                    float fork_ctx[S3_DIM];
                    for (uint32_t d = 0; d < S3_DIM; ++d) {
                        float v_cur_next = pred_committed ? (z_hat_h1[d] - f.z_head[d]) : f.vel_cur[d];
                        fork_ctx[d] = pred_committed ? (0.80f * f.ctx_carry[d] + 0.20f * z_hat_h1[d]) : f.ctx_carry[d];
                        fork_vel[d] = v_cur_next;
                    }
                    vec_normalize(fork_ctx);
                    float alt_vel[S3_DIM];
                    for (uint32_t d = 0; d < S3_DIM; ++d) {
                        alt_vel[d] = fork_vel[(d + 1u) % S3_DIM] * 0.6f + 0.1f * next_signed_f();
                    }
                    uint32_t fork_slot = (resolved_slot != S3_INVALID_SLOT) ? resolved_slot : f.cur_node_slot;
                    uint32_t wf = spawn_frontier(FRONTIER_WEAK, fork_slot, z_hat_h1, alt_vel, fork_ctx,
                                                 now_time + 1ULL, new_ref, 2.5f);
                    if (wf != S3_INVALID_SLOT) {
                        f.branch_budget--;
                        stats.weak_branches_spawned++;
                    }
                }
            } else if (op == SMOP_RETRO_CHECK) {
                // Retrospective branch maintenance (retro spawning on contradiction happens in ingest_organ_packet)
                if (f.status == FRONTIER_RETRO && f.last_err > prog.retro_thresh) {
                    priority = std::min(10.0f, priority + 0.15f);
                }
            }
        }

        if (pred_committed && out_pred) {
            *out_pred = pending_preds[p_slot];
        }

        // 8. Advance frontier state & independent clock
        if (pred_committed) {
            for (uint32_t d = 0; d < S3_DIM; ++d) {
                f.vel_cur[d] = z_hat_h1[d] - f.z_head[d];
                f.ctx_carry[d] = 0.80f * f.ctx_carry[d] + 0.20f * z_hat_h1[d];
            }
            vec_normalize(f.ctx_carry);
            vec_copy(f.z_head, z_hat_h1);
        }
        if (emitted_act) {
            f.head_ref = new_ref;
        }
        f.uncertainty     = uncertainty;
        f.env_likelihood  = env_likelihood;
        f.priority        = priority;
        if (resolved_slot != S3_INVALID_SLOT) {
            f.cur_node_slot = resolved_slot;
            f.cur_node_key  = nodes[resolved_slot].node_key;
            f.tile_id       = nodes[resolved_slot].tile_id;
        }
        f.steps_done++;
        f.local_time      = now_time;
        f.next_ready_time = now_time + uint64_t(std::max(1.0f, std::round(eff_dt)));
        f.energy          = std::max(0.0f, f.energy - 0.04f);

        // Weak branch promotion/expiration or active quiescence
        if (f.status == FRONTIER_WEAK) {
            if (f.energy < 0.05f) {
                f.status = FRONTIER_EXPIRED;
                stats.weak_branches_expired++;
            } else if (f.priority > 1.35f && f.env_likelihood > 0.65f) {
                f.status = FRONTIER_ACTIVE;
                stats.weak_branches_promoted++;
            }
        } else if (f.energy < 0.05f) {
            f.status = FRONTIER_QUIESCENT;
        }

        if (!vec_is_finite(f.z_head) || !vec_is_finite(z_hat_h2)) {
            stats.finite_ok = 0u;
        }
        stats.useful_transitions++;
        world_cursor = std::max(world_cursor, now_time);
        return true;
    }

    // ------------------------------------------------------------------------
    // Minimal OrganPacketV3S boundary: Sensory In (0) & One-Shot Grounding (1)
    // ------------------------------------------------------------------------
    bool ingest_organ_packet(const OrganPacketV3S& pkt) {
        if (!geom_key_eq(pkt.geom_key, geom_meta.key) ||
            pkt.needs_learned_bridge != 0u ||
            (pkt.organ_space_key.space_id != 0u && !geom_key_eq(pkt.organ_space_key, geom_meta.key)) ||
            (pkt.prompt_profile_hash != 0u && geom_meta.prompt_profile_hash != 0u &&
             pkt.prompt_profile_hash != geom_meta.prompt_profile_hash) ||
            !vec_is_finite(pkt.z_vec, S3_DIM) ||
            !vec_is_finite(pkt.vel_obs, S3_DIM)) {
            if (pkt.direction == 1u) stats.evid_rejected_wrong++;
            return false;
        }

        if (pkt.direction == 0u) {
            // SENSORY_IN: perturb existing frontier or spawn new active frontier honoring tau_sens
            uint32_t f_idx = S3_INVALID_SLOT;
            if (pkt.origin_traj_key != KEY_NONE) {
                for (uint32_t i = 0; i < num_frontiers; ++i) {
                    if (frontiers[i].traj_key == pkt.origin_traj_key && frontiers[i].status != FRONTIER_EMPTY) {
                        f_idx = i;
                        break;
                    }
                }
            }
            float z_in[S3_DIM];
            vec_copy(z_in, pkt.z_vec);
            vec_normalize(z_in);

            uint32_t near_slot = resolve_candidate_node(z_in, pkt.geom_key, regions[0].unmatched_thresh_sq);
            if (f_idx != S3_INVALID_SLOT) {
                auto& f = frontiers[f_idx];
                float alpha = std::clamp(1.0f / (1.0f + std::max(0.01f, f.tau_sens)), 0.05f, 0.98f);
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    f.z_head[d] = (1.0f - alpha) * f.z_head[d] + alpha * z_in[d];
                    f.vel_cur[d] = (1.0f - alpha) * f.vel_cur[d] + alpha * pkt.vel_obs[d];
                }
                vec_normalize(f.z_head);
                f.energy = std::min(1.0f, f.energy + 0.45f);
                if (f.status == FRONTIER_QUIESCENT) f.status = FRONTIER_ACTIVE;
                f.next_ready_time = std::min(f.next_ready_time, pkt.obs_time);
            } else {
                f_idx = spawn_frontier(FRONTIER_ACTIVE, near_slot, z_in, pkt.vel_obs, z_in, pkt.obs_time);
                if (f_idx == S3_INVALID_SLOT) return false;
            }

            ActRecordV3S srec{};
            srec.parent_a      = frontiers[f_idx].head_ref.expected_key;
            srec.traj_key      = frontiers[f_idx].traj_key;
            srec.orig_node_key = (near_slot != S3_INVALID_SLOT) ? nodes[near_slot].node_key : KEY_NONE;
            srec.orig_geom_key = pkt.geom_key;
            srec.local_time    = pkt.obs_time;
            srec.provenance    = PROV_OBSERVED | (pkt.is_rare_exception ? PROV_PINNED_RARE : 0u);
            srec.salience      = pkt.is_rare_exception ? 0.98f : 0.65f;
            srec.energy_snap   = frontiers[f_idx].energy;
            vec_copy(srec.z_visit, frontiers[f_idx].z_head);
            vec_copy(srec.vel_in, pkt.vel_obs);
            vec_copy(srec.vel_out, pkt.vel_obs);
            vec_copy(srec.ctx_carry, frontiers[f_idx].ctx_carry);

            HotRef sref = publish_activation(srec, true);
            frontiers[f_idx].head_ref = sref;
            if (near_slot != S3_INVALID_SLOT) {
                insert_node_hist_ref(near_slot, sref, srec.provenance, srec.salience, pkt.obs_time);
            }
            world_cursor = std::max(world_cursor, pkt.obs_time);
            return true;
        }

        if (pkt.direction == 1u) {
            // GROUNDING_IN: exact (target_pred_key, target_horizon) or unambiguous legacy corr_id
            uint32_t req_h = (pkt.target_horizon == 0u) ? 1u : pkt.target_horizon;
            if (req_h > 2u) {
                stats.evid_rejected_wrong++;
                return false;
            }

            uint32_t match_idx = S3_INVALID_SLOT;
            if (pkt.target_pred_key != KEY_NONE) {
                for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
                    const auto& cand = pending_preds[i];
                    if (cand.lifecycle != PEND_FREE && cand.pred_key == pkt.target_pred_key) {
                        if (cand.horizon_steps == 0u || cand.horizon_steps == req_h) {
                            match_idx = i;
                            break;
                        }
                    }
                }
            } else {
                if (pkt.corr_id == 0ULL) {
                    stats.evid_rejected_wrong++;
                    return false;
                }
                uint32_t active_matches = 0u;
                uint32_t active_idx = S3_INVALID_SLOT;
                uint32_t terminal_idx = S3_INVALID_SLOT;
                for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
                    const auto& cand = pending_preds[i];
                    if (cand.lifecycle == PEND_FREE || cand.corr_id != pkt.corr_id) continue;
                    if (cand.lifecycle == PEND_COMMITTED) {
                        active_matches++;
                        active_idx = i;
                    } else if (terminal_idx == S3_INVALID_SLOT) {
                        terminal_idx = i;
                    }
                }
                if (active_matches > 1u) {
                    stats.evid_rejected_wrong++;
                    return false;
                }
                match_idx = (active_matches == 1u) ? active_idx : terminal_idx;
                if (match_idx != S3_INVALID_SLOT) {
                    const auto& cand = pending_preds[match_idx];
                    if (cand.horizon_steps != 0u && cand.horizon_steps != req_h) {
                        stats.evid_rejected_wrong++;
                        return false;
                    }
                }
            }

            if (match_idx == S3_INVALID_SLOT) {
                stats.evid_rejected_wrong++;
                return false;
            }

            PendingPredV3S& p = pending_preds[match_idx];
            if (p.lifecycle == PEND_GROUNDED) {
                stats.evid_rejected_dup++;
                return false;
            }
            int64_t dt_obs = int64_t(pkt.obs_time) - int64_t(p.expected_time);
            if (p.lifecycle == PEND_EXPIRED || p.lifecycle != PEND_COMMITTED ||
                std::llabs(dt_obs) > int64_t(p.accept_window)) {
                if (p.lifecycle == PEND_COMMITTED) {
                    p.lifecycle = PEND_EXPIRED;
                    p.expired   = 1u;
                }
                stats.evid_rejected_expired++;
                return false;
            }

            // Write immutable observed vector (one-shot, mutually exclusive lifecycle)
            float z_obs[S3_DIM];
            vec_copy(z_obs, pkt.z_vec);
            vec_normalize(z_obs);
            vec_copy(p.z_observed, z_obs);
            const float* z_hat_ref = (req_h == 2u) ? p.z_hat_h2 : p.z_hat_h1;
            p.pred_err_l2 = vec_dist(z_hat_ref, p.z_observed);
            p.lifecycle   = PEND_GROUNDED;
            p.grounded    = 1u;

            EvidKey evid_key = alloc_logical_key(ns, ns.next_evid_seq);
            stats.outcomes_grounded++;

            // Publish immutable grounded observation record
            ActRecordV3S grec{};
            grec.parent_a      = p.source_act_key;
            grec.traj_key      = p.traj_key;
            grec.orig_node_key = p.resolved_node_key;
            grec.orig_geom_key = p.geom_key;
            grec.pred_key      = p.pred_key;
            grec.evid_key      = evid_key;
            grec.local_time    = pkt.obs_time;
            grec.provenance    = PROV_OBSERVED | PROV_GROUNDED | (pkt.is_rare_exception ? PROV_PINNED_RARE : 0u);
            grec.salience      = std::clamp(0.55f + 0.40f * p.pred_err_l2, 0.50f, 1.0f);
            vec_copy(grec.z_visit, z_obs);
            vec_copy(grec.vel_out, pkt.vel_obs);
            vec_copy(grec.ctx_carry, z_obs);
            HotRef gref = publish_activation(grec, true);

            // Evidence-bound plasticity (honors FreezeMask!)
            uint32_t nslot = find_node_by_key(p.resolved_node_key);
            uint32_t r_id = (nslot != S3_INVALID_SLOT) ? (nodes[nslot].region_id % S3_NUM_REGIONS) : 0u;
            const auto& reg = regions[r_id];
            const auto& prog = progs[reg.default_prog_id % S3_MAX_PROGS];
            float eff_lr = reg.plasticity_lr * reg.mod_vec[3] * prog.lr_mult;

            if (nslot != S3_INVALID_SLOT) {
                insert_node_hist_ref(nslot, gref, grec.provenance, grec.salience, pkt.obs_time);
                NodeV3S& nd = nodes[nslot];
                if (eff_lr > 0.0f && (reg.freeze_mask & FREEZE_GEOM) == 0u) {
                    for (uint32_t d = 0; d < S3_DIM; ++d) {
                        nd.z_proto[d] += eff_lr * (z_obs[d] - nd.z_proto[d]);
                    }
                    vec_normalize(nd.z_proto);
                    index_node_semantic(nslot);
                }
                if (eff_lr > 0.0f && (reg.freeze_mask & FREEZE_EDGES) == 0u) {
                    EdgeV3S& ed = nd.edges[0];
                    if (ed.dst_key == KEY_NONE) ed.dst_key = nd.node_key;
                    for (uint32_t d = 0; d < S3_DIM; ++d) {
                        float target_dz = z_obs[d] - nd.z_proto[d];
                        ed.delta_z[d] += eff_lr * (target_dz - ed.delta_z[d]);
                    }
                    ed.grounded_updates++;
                    ed.weight = std::clamp(ed.weight + 0.05f, 0.05f, 2.0f);
                }
            }

            // Update originating frontier's last_err & spawn read-only FRONTIER_RETRO on contradiction
            uint32_t f_prog_id = reg.default_prog_id;
            for (auto& f : frontiers) {
                if (f.traj_key == p.traj_key) {
                    f.last_err = p.pred_err_l2;
                    f_prog_id = f.prog_id;
                    break;
                }
            }
            const auto& fprog = progs[f_prog_id % S3_MAX_PROGS];
            if (p.pred_err_l2 > fprog.retro_thresh) {
                ActRecordV3S anc{};
                ResolveStatus st = resolve_act_key(p.source_act_key, &anc, nullptr, true);
                if (st == RESOLVE_EXACT || st == RESOLVE_SUMMARY) {
                    float retro_vel[S3_DIM];
                    for (uint32_t d = 0; d < S3_DIM; ++d) retro_vel[d] = z_obs[d] - anc.z_visit[d];
                    uint32_t anc_nslot = find_node_by_key(anc.orig_node_key);
                    HotRef anc_ref{S3_INVALID_SLOT, 0u, anc.act_key};
                    for (uint32_t i = 0; i < hot_act_cap; ++i) {
                        if (hot_acts[i].act_key == anc.act_key) {
                            anc_ref = {i, hot_acts[i].gen, anc.act_key};
                            break;
                        }
                    }
                    uint32_t rf = spawn_frontier(FRONTIER_RETRO, anc_nslot, anc.z_visit, retro_vel,
                                                 anc.ctx_carry, pkt.obs_time + 1ULL, anc_ref, 1.25f);
                    if (rf != S3_INVALID_SLOT) {
                        stats.retro_branches_created++;
                    }
                } else {
                    stats.retro_expired_misses++;
                }
            }

            world_cursor = std::max(world_cursor, pkt.obs_time);
            return true;
        }

        return false;
    }

    // ------------------------------------------------------------------------
    // Endogenous Silence Step (Zero Fabricated Ground Truth)
    // ------------------------------------------------------------------------
    uint32_t step_silence(uint64_t now_time) {
        expire_pending_predictions(now_time);
        snapshot_frontier_heads();
        in_wave_ = true;
        uint32_t stepped = 0u;
        for (uint32_t i = 0; i < num_frontiers; ++i) {
            if (step_frontier(i, now_time, 0ULL, false)) {
                stats.silence_transitions++;
                stepped++;
            }
        }
        in_wave_ = false;
        world_cursor = std::max(world_cursor, now_time);
        return stepped;
    }

    // ------------------------------------------------------------------------
    // Control Delta & Verified Design D Program Application
    // ------------------------------------------------------------------------
    bool apply_control_delta(const ControlDeltaV3S& d) {
        auto for_regions = [&](auto fn) {
            if (d.target_region == 0xFFFFFFFFu) {
                for (uint32_t r = 0; r < S3_NUM_REGIONS; ++r) fn(r);
            } else if (d.target_region < S3_NUM_REGIONS) {
                fn(d.target_region);
            }
        };

        switch (d.op) {
            case SCTRL_SET_MODULATION:
                for_regions([&](uint32_t r) {
                    for (uint32_t m = 0; m < S3_D_MOD; ++m) {
                        if (std::isfinite(d.values[m])) {
                            regions[r].mod_vec[m] = std::clamp(d.values[m], 0.0f, 8.0f);
                        }
                    }
                });
                return true;

            case SCTRL_SET_FREEZE:
                for_regions([&](uint32_t r) {
                    regions[r].freeze_mask = d.mask_or_flag;
                });
                return true;

            case SCTRL_SWAP_PROGRAM: {
                if (d.target_region < S3_NUM_REGIONS &&
                    (regions[d.target_region].freeze_mask & FREEZE_LAWS) != 0u) {
                    stats.invalid_prog_rejected++;
                    return false;
                }
                if (!verify_microprogram_s3(d.custom_prog)) {
                    stats.invalid_prog_rejected++;
                    return false;
                }
                MicroProgramV3S vp = d.custom_prog;
                vp.program_hash = hash_program_s3(vp);
                progs[vp.prog_id] = vp;
                stats.law_version = std::max(stats.law_version, vp.law_version);
                for_regions([&](uint32_t r) {
                    if ((regions[r].freeze_mask & FREEZE_LAWS) == 0u) {
                        regions[r].default_prog_id = vp.prog_id;
                        regions[r].law_version = vp.law_version;
                    }
                });
                for (auto& f : frontiers) {
                    if (f.status == FRONTIER_EMPTY) continue;
                    uint32_t fr = (f.cur_node_slot < num_nodes) ? (nodes[f.cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
                    if (d.target_region == 0xFFFFFFFFu || fr == d.target_region) {
                        f.prog_id = vp.prog_id;
                    }
                }
                return true;
            }

            case SCTRL_SET_REGION_LAW: {
                if (d.target_prog >= S3_MAX_PROGS || !verify_microprogram_s3(progs[d.target_prog])) {
                    stats.invalid_prog_rejected++;
                    return false;
                }
                for_regions([&](uint32_t r) {
                    if ((regions[r].freeze_mask & FREEZE_LAWS) == 0u) {
                        regions[r].default_prog_id = d.target_prog;
                    }
                });
                return true;
            }

            case SCTRL_SET_TIMING:
                for_regions([&](uint32_t r) {
                    if (d.values[0] > 0.0f && std::isfinite(d.values[0])) regions[r].cadence_dt = d.values[0];
                    if (d.values[1] > 0.0f && std::isfinite(d.values[1])) regions[r].tau_sens = d.values[1];
                    if (d.values[2] > 0.0f && std::isfinite(d.values[2])) regions[r].omega_phase = d.values[2];
                });
                for (auto& f : frontiers) {
                    if (f.status == FRONTIER_EMPTY) continue;
                    uint32_t fr = (f.cur_node_slot < num_nodes) ? (nodes[f.cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
                    if (d.target_region == 0xFFFFFFFFu || fr == d.target_region) {
                        if (d.values[0] > 0.0f && std::isfinite(d.values[0])) f.cadence_dt = d.values[0];
                        if (d.values[1] > 0.0f && std::isfinite(d.values[1])) f.tau_sens = d.values[1];
                        if (d.values[2] > 0.0f && std::isfinite(d.values[2])) f.omega_phase = d.values[2];
                    }
                }
                return true;

            default:
                return false;
        }
    }

    // ------------------------------------------------------------------------
    // Coherent-Cut SC19V4S Checkpoint Save / Load with FNV-1a64 Integrity
    // ------------------------------------------------------------------------
    static uint64_t compute_sc19v4s_checksum(
        const Sc19V4SHeader& hdr,
        const void* payload_data,
        size_t payload_len)
    {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a64_s3(&hdr.magic,            sizeof(hdr.magic),            h);
        h = fnv1a64_s3(&hdr.version,          sizeof(hdr.version),          h);
        h = fnv1a64_s3(&hdr.num_nodes,        sizeof(hdr.num_nodes),        h);
        h = fnv1a64_s3(&hdr.num_frontiers,    sizeof(hdr.num_frontiers),    h);
        h = fnv1a64_s3(&hdr.hot_act_cap,      sizeof(hdr.hot_act_cap),      h);
        h = fnv1a64_s3(&hdr.cold_cap,         sizeof(hdr.cold_cap),         h);
        h = fnv1a64_s3(&hdr.pending_cap,      sizeof(hdr.pending_cap),      h);
        h = fnv1a64_s3(&hdr.protected_cap,    sizeof(hdr.protected_cap),    h);
        h = fnv1a64_s3(&hdr.remap_count,      sizeof(hdr.remap_count),      h);
        h = fnv1a64_s3(&hdr.hot_cursor,       sizeof(hdr.hot_cursor),       h);
        h = fnv1a64_s3(&hdr.cold_cursor,      sizeof(hdr.cold_cursor),      h);
        h = fnv1a64_s3(&hdr.protected_cursor, sizeof(hdr.protected_cursor), h);
        h = fnv1a64_s3(&hdr.world_cursor,     sizeof(hdr.world_cursor),     h);
        h = fnv1a64_s3(&hdr.ns,               sizeof(hdr.ns),               h);
        h = fnv1a64_s3(&hdr.geom_meta,        sizeof(hdr.geom_meta),        h);
        h = fnv1a64_s3(&hdr.fine_sec,         sizeof(hdr.fine_sec),         h);
        h = fnv1a64_s3(&hdr.payload_bytes,    sizeof(hdr.payload_bytes),    h);
        h = fnv1a64_s3(payload_data,          payload_len,                  h);
        return h;
    }

    bool save_sc19v4s(const std::string& path) const {
        std::vector<uint8_t> payload;
        auto append_raw = [&](const void* ptr, size_t nbytes) {
            if (nbytes == 0) return;
            size_t old = payload.size();
            payload.resize(old + nbytes);
            std::memcpy(payload.data() + old, ptr, nbytes);
        };

        append_raw(nodes.data(), nodes.size() * sizeof(NodeV3S));
        append_raw(frontiers.data(), frontiers.size() * sizeof(FrontierV3S));
        append_raw(hot_acts.data(), hot_acts.size() * sizeof(ActRecordV3S));
        append_raw(cold_summaries.data(), cold_summaries.size() * sizeof(ColdSummaryV3S));
        append_raw(pending_preds.data(), pending_preds.size() * sizeof(PendingPredV3S));
        append_raw(protected_rare.data(), protected_rare.size() * sizeof(ActRecordV3S));
        append_raw(remaps.data(), remaps.size() * sizeof(NodeRemapRecord));
        append_raw(regions, sizeof(regions));
        append_raw(progs, sizeof(progs));
        append_raw(sem_node_buckets, sizeof(sem_node_buckets));
        append_raw(cold_bucket_idx, sizeof(cold_bucket_idx));
        append_raw(&stats, sizeof(stats));

        Sc19V4SHeader hdr{};
        hdr.magic            = SC19V4S_MAGIC;
        hdr.version          = SC19V4S_VERSION;
        hdr.num_nodes        = num_nodes;
        hdr.num_frontiers    = num_frontiers;
        hdr.hot_act_cap      = hot_act_cap;
        hdr.cold_cap         = cold_cap;
        hdr.pending_cap      = uint32_t(pending_preds.size());
        hdr.protected_cap    = uint32_t(protected_rare.size());
        hdr.remap_count      = uint32_t(remaps.size());
        hdr.hot_cursor       = hot_cursor;
        hdr.cold_cursor      = cold_cursor;
        hdr.protected_cursor = protected_cursor;
        hdr.world_cursor     = world_cursor;
        hdr.ns               = ns;
        hdr.geom_meta        = geom_meta;
        hdr.fine_sec         = FineStateSection{0u, 0u, 0ULL, 0ULL, 0ULL};
        hdr.payload_bytes    = uint64_t(payload.size());
        hdr.payload_fnv1a64  = compute_sc19v4s_checksum(hdr, payload.data(), payload.size());

        return write_atomic_sc19v4s(path, hdr, payload.data(), payload.size());
    }

    bool load_sc19v4s(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamoff total_size = f.tellg();
        if (total_size < std::streamoff(sizeof(Sc19V4SHeader))) return false;
        f.seekg(0, std::ios::beg);

        Sc19V4SHeader hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f.good()) return false;

        if (hdr.magic != SC19V4S_MAGIC || hdr.version != SC19V4S_VERSION) return false;
        if (hdr.geom_meta.prompt_profile[0] != '\0') {
            if (hdr.geom_meta.prompt_profile[sizeof(hdr.geom_meta.prompt_profile) - 1] != '\0') {
                return false;
            }
            if (hdr.geom_meta.prompt_profile_hash != fnv1a32_str(hdr.geom_meta.prompt_profile)) {
                return false;
            }
        }
        if (hdr.num_nodes == 0u || hdr.num_nodes > 1000000u ||
            hdr.num_frontiers == 0u || hdr.num_frontiers > 1000000u ||
            hdr.hot_act_cap == 0u || hdr.cold_cap == 0u ||
            hdr.pending_cap != S3_MAX_PENDING || hdr.protected_cap != S3_MAX_PROTECTED ||
            hdr.remap_count > S3_MAX_REMAPS) {
            return false;
        }

        uint64_t expected_bytes =
            uint64_t(hdr.num_nodes) * sizeof(NodeV3S) +
            uint64_t(hdr.num_frontiers) * sizeof(FrontierV3S) +
            uint64_t(hdr.hot_act_cap) * sizeof(ActRecordV3S) +
            uint64_t(hdr.cold_cap) * sizeof(ColdSummaryV3S) +
            uint64_t(hdr.pending_cap) * sizeof(PendingPredV3S) +
            uint64_t(hdr.protected_cap) * sizeof(ActRecordV3S) +
            uint64_t(hdr.remap_count) * sizeof(NodeRemapRecord) +
            sizeof(regions) + sizeof(progs) + sizeof(sem_node_buckets) +
            sizeof(cold_bucket_idx) + sizeof(stats);

        if (hdr.payload_bytes != expected_bytes) return false;
        if (uint64_t(total_size) != sizeof(Sc19V4SHeader) + expected_bytes) return false;

        std::vector<uint8_t> payload(static_cast<size_t>(expected_bytes), uint8_t(0));
        f.read(reinterpret_cast<char*>(payload.data()), std::streamsize(expected_bytes));
        if (!f.good()) return false;

        uint64_t computed_hash = compute_sc19v4s_checksum(hdr, payload.data(), payload.size());
        if (computed_hash != hdr.payload_fnv1a64) return false;

        // Atomically commit verified state
        num_nodes        = hdr.num_nodes;
        num_frontiers    = hdr.num_frontiers;
        hot_act_cap      = hdr.hot_act_cap;
        cold_cap         = hdr.cold_cap;
        hot_cursor       = hdr.hot_cursor;
        cold_cursor      = hdr.cold_cursor;
        protected_cursor = hdr.protected_cursor;
        world_cursor     = hdr.world_cursor;
        ns               = hdr.ns;
        geom_meta        = hdr.geom_meta;

        nodes.resize(num_nodes);
        frontiers.resize(num_frontiers);
        prev_head_snaps.assign(num_frontiers, HeadSnapshotV3S{});
        hot_acts.resize(hot_act_cap);
        cold_summaries.resize(cold_cap);
        pending_preds.resize(hdr.pending_cap);
        protected_rare.resize(hdr.protected_cap);
        remaps.resize(hdr.remap_count);

        size_t off = 0;
        auto read_raw = [&](void* dst, size_t nbytes) {
            if (nbytes == 0) return;
            std::memcpy(dst, payload.data() + off, nbytes);
            off += nbytes;
        };
        read_raw(nodes.data(), nodes.size() * sizeof(NodeV3S));
        read_raw(frontiers.data(), frontiers.size() * sizeof(FrontierV3S));
        read_raw(hot_acts.data(), hot_acts.size() * sizeof(ActRecordV3S));
        read_raw(cold_summaries.data(), cold_summaries.size() * sizeof(ColdSummaryV3S));
        read_raw(pending_preds.data(), pending_preds.size() * sizeof(PendingPredV3S));
        read_raw(protected_rare.data(), protected_rare.size() * sizeof(ActRecordV3S));
        read_raw(remaps.data(), remaps.size() * sizeof(NodeRemapRecord));
        read_raw(regions, sizeof(regions));
        read_raw(progs, sizeof(progs));
        read_raw(sem_node_buckets, sizeof(sem_node_buckets));
        read_raw(cold_bucket_idx, sizeof(cold_bucket_idx));
        read_raw(&stats, sizeof(stats));
        return true;
    }
};

} // namespace so19::v3s
