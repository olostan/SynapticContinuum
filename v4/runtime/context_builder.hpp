#pragma once
// SynapticContinuum V4 — ContextBuilder (C0/C1/C2 + A1/A3 pre-shortlist discovery + C5 watermarks).
// Zero external deps; produces PreparedContextItem compatible with CPU/CUDA/Metal ABI.

#include "../common/v4_batch_abi.hpp"
#include "../learning/model_bank.hpp"
#include "../world_organs/evidence_matcher.hpp"
#include "assoc_durable.hpp"
#include "association_store.hpp"
#include "relation_store.hpp"
#include "rendezvous_index.hpp"
#include "slab_store.hpp"
#include "trajectory_history.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace v4 {

enum class ContextLaw : uint8_t {
    C0_ENDPOINT = 0,  // recent/endpoint baseline
    C1_ANALOGUE = 1,  // 0.4 endpoint + 0.4 aligned ordered cosine + 0.2 directional cosine
    C2_DIVERSE  = 2   // C1 + independent older-anchor + diverse/rare/co-context + A1/A3 lanes
};

// Candidate window available to ContextBuilder (from own history, older anchors,
// other trajectories, co-context siblings, index shortlist, or A1/A3 discovery lanes).
struct CandidateWindow {
    WindowId       window_id;
    GroupId        group_id;
    ActId          anchor_act_id;
    PhysHint       anchor_hint;
    ActId          next_act_id;          // optional post-anchor y_i for P1 (must be pre-commitment!)
    PhysHint       next_hint;
    float          z_anchor[V4_DIM]{};
    float          z_prev[V4_DIM]{};     // optional previous step for ordered/directional cosine
    float          z_next[V4_DIM]{};     // optional y_i inline fallback
    float          dt_ms                 = 0.0f;
    int64_t        rel_time_ms           = 0;
    uint64_t       public_release_seq    = 0;
    OccRole        role                  = OccRole::OBSERVED_REPORT;
    DiscoveryRoute route                 = DiscoveryRoute::OWN;
    float          priming_val           = 0.0f;
    uint8_t        has_prev              = 0;
    uint8_t        has_next              = 0;
    uint8_t        time_known            = 1;
    uint8_t        same_track            = 0;
    uint8_t        track_known           = 0;
    uint8_t        is_rare_or_contradict = 0;
    uint8_t        is_summary            = 0;
    uint8_t        member_role           = 0;
    uint8_t        depicted_hint         = 0;
    uint8_t        evidence_flags          = 0;
    uint8_t        reserved                = 0;
    // Gen-2 F2 candidate metadata
    ScopeId        scope_id;
    uint32_t       time_domain_id          = 1u;
    uint8_t        scope_kind              = 0;
    uint8_t        domain_compatible       = 1;
    uint8_t        same_scope              = 0;
    uint8_t        scope_nested            = 0;
    uint8_t        relation_role_match     = 0;
    uint8_t        is_revision_target      = 0;
    uint8_t        rel_flags               = 0;
    uint8_t        pad_cw                  = 0;
    float          signed_log_dt           = 0.0f;
    float          fine_lag_dt             = 0.0f;
    float          support_mass            = 0.0f;
    float          contradict_mass         = 0.0f;
    float          ambiguity_mass          = 0.0f;
    float          effective_applicability = 1.0f;
};

// C5 conservative transitive watermark summary across all consumed derived views.
struct ContextWatermarks {
    uint64_t own_seq       = 0;
    uint64_t retained_seq  = 0;
    uint64_t index_seq     = 0;
    uint64_t a1_seq        = 0;
    uint64_t a2_seq        = 0;
    uint64_t a3_seq        = 0;
    uint64_t h_seq         = 0;
    uint64_t d1_seq        = 0;
    uint64_t mod_seq       = 0;
    uint64_t model_seq     = 0;
    uint64_t organ_seq     = 0;
    uint64_t rel_seq       = 0;
    uint64_t scope_seq     = 0;
    uint64_t interp_seq    = 0;

    uint64_t max_all() const {
        uint64_t m = own_seq;
        if (retained_seq > m) m = retained_seq;
        if (index_seq    > m) m = index_seq;
        if (a1_seq       > m) m = a1_seq;
        if (a2_seq       > m) m = a2_seq;
        if (a3_seq       > m) m = a3_seq;
        if (h_seq        > m) m = h_seq;
        if (d1_seq       > m) m = d1_seq;
        if (mod_seq      > m) m = mod_seq;
        if (model_seq    > m) m = model_seq;
        if (organ_seq    > m) m = organ_seq;
        if (rel_seq      > m) m = rel_seq;
        if (scope_seq    > m) m = scope_seq;
        if (interp_seq   > m) m = interp_seq;
        return m;
    }
};

struct ContextBuilderConfig {
    ContextLaw law                    = ContextLaw::C2_DIVERSE;
    uint32_t   shortlist_cap          = 32u;
    uint32_t   a1_merge_cap           = 16u;
    uint32_t   a3_merge_cap           = 8u;
    uint32_t   rel_merge_cap          = 16u;
    uint32_t   rev_merge_cap          = 16u;
    float      a1_score_boost         = 0.15f;
    float      a3_score_boost         = 0.12f;
    float      rel_score_boost        = 0.18f;
    float      rev_score_boost        = 0.22f;
    float      t1_hab_boost           = 3.5f;
    float      a1_admit_threshold     = 0.10f;
    bool       enable_cold_recall     = true;
    bool       ablate_history         = false;
    bool       ablate_context         = false;
    bool       ablate_relations       = false;
    bool       ablate_epistemic       = false;
    bool       ablate_scope           = false;
    bool       ablate_multiscale_time = false;
    // Campaign 03 H0 explicit toggleable interventions (default false for exact C02 baseline parity)
    bool       c03_endogenous_p1      = false;
    bool       c03_protect_assoc_slots = false;
};

struct ContextBuildInput {
    FrontierDesc                               frontier;
    float                                      z_head[V4_DIM]{};
    float                                      z_prev[V4_DIM]{};
    uint8_t                                    has_prev               = 0;
    uint64_t                                   now_ms                 = 0;
    uint64_t                                   head_release_seq       = 0;
    uint64_t                                   a3_src_key_hash        = 0;
    uint64_t                                   d1_key_hash            = 0;
    uint32_t                                   d1_action_code         = 0;
    uint32_t                                   model_slot_idx         = V4_NO_MODEL_SLOT;
    uint64_t                                   model_release_seq      = 0;
    float                                      horizon_ms             = 0.0f;
    uint8_t                                    horizon_known          = 0;
    uint64_t                                   mod_release_seq        = 0;
    float                                      h_vec[V4_H_MAX_DIM]{};
    uint64_t                                   h_mask                 = 0;
    uint32_t                                   h_dim                  = 0;
    uint32_t                                   h_version              = 0;
    uint64_t                                   h_release_seq          = 0;
    A2ContextKey                               a2_key;
    std::vector<CandidateWindow>               pool;
    // Gen-2 immutable views & frontier scope/time domain
    std::shared_ptr<const ScopeView>           scope_view;
    std::shared_ptr<const RelationView>        rel_view;
    std::shared_ptr<const InterpretationView>  interp_view;
    ScopeId                                    frontier_scope_id;
    uint32_t                                   frontier_time_domain_id = 1u;
    uint32_t                                   horizon_time_domain_id  = 1u;
};

struct ContextBuildOutput {
    PreparedContextItem item;
    ContextWatermarks   watermarks;
    ContextRecipe       recipe;
    float               f1_base[V4_F1_BASE_DIM]{};
    uint32_t            pre_shortlist_count = 0;
    uint32_t            a1_merged_count     = 0;
    uint32_t            a3_merged_count     = 0;
    uint32_t            relation_route_hits = 0;
    uint32_t            revision_route_hits = 0;
    uint32_t            p1_scope_rejected      = 0;
    uint32_t            endogenous_p1_candidates = 0;
    uint32_t            cold_recalls           = 0;
    uint32_t            warm_recalls        = 0;
    bool                has_f1_base         = false;
    bool                a1_in_final_slots   = false;
    bool                a3_in_final_slots   = false;
};

struct MultiRouteInput {
    FrontierDesc                               frontier;
    float                                      z_head[V4_DIM]{};
    uint64_t                                   head_time_ms      = 0;
    uint64_t                                   head_release_seq  = 0;
    uint64_t                                   now_ms            = 0;
    uint64_t                                   ctx_sig_hash      = 0;
    uint64_t                                   regime_key        = 0;
    uint64_t                                   organ_wm          = 0;
    uint32_t                                   d1_action_code    = 0;
    uint32_t                                   summary_staging_slot = V4_NO_SLOT;
    float                                      horizon_ms        = 1000.0f;
    uint8_t                                    horizon_known     = 1;
    ModulationSnapshot                         mod;
    GeometryProfile                            geom;
    const GeometryProfile*                     geom_ptr          = nullptr;  // fast path: avoids 32 KiB+ copy per frontier
    A2ContextKey                               a2_key;
    std::shared_ptr<const ModelPackage>        model_pkg;
    std::shared_ptr<const RendezvousSnapshot>  rdv_snap;
    std::shared_ptr<const EvidenceView>        evid_view;
    std::shared_ptr<const ScopeView>           scope_view;
    std::shared_ptr<const RelationView>        rel_view;
    std::shared_ptr<const InterpretationView>  interp_view;
    ScopeId                                    frontier_scope_id;
    uint32_t                                   frontier_time_domain_id = 1u;
    uint32_t                                   horizon_time_domain_id  = 1u;
    const std::vector<ActivePrimedCandidate>*  pre_published_a1    = nullptr;  // hoisted once per batch
    uint64_t                                   pre_published_a1_wm = 0;
    bool                                       has_warm_entries    = true;
    bool                                       has_cold_entries    = true;
    const std::vector<ColdWindowSummary>*      pre_queried_cold    = nullptr;  // optional batch pre-queried top-k
    const std::vector<WarmWindowEntry>*        pre_queried_warm    = nullptr;  // optional batch pre-queried top-k
};

class ContextBuilder {
public:
    explicit ContextBuilder(const ContextBuilderConfig& cfg = ContextBuilderConfig{});

    // Score candidate using C0 or C1 formula (0.4 endpoint + 0.4 aligned + 0.2 directional, renormalized).
    float score_candidate(const float z_head[V4_DIM],
                          const float z_prev[V4_DIM],
                          bool has_prev,
                          const CandidateWindow& cand) const;

    // Build PreparedContextItem with pre-shortlist A1/A3 lane merging and C5 watermarks.
    ContextBuildOutput build(const ContextBuildInput& in,
                             const SlabStore* slab_store,
                             const AssociationStore* assoc_store,
                             const RendezvousIndex* rdv_index,
                             const std::vector<CandidateWindow>* retained_lookup = nullptr) const;

    // Wave B2 true multi-route assembly (ZERO global pool copy/scan!).
    ContextBuildOutput build_multi_route(const MultiRouteInput& in,
                                         const TrajectoryHistoryTable& traj_hist,
                                         const GroupHistoryIndex& grp_hist,
                                         SlabStore& slab_store,
                                         const AssociationStore& assoc_store,
                                         const A3BridgeStore& a3_store,
                                         const DispositionStore& disp_store) const;

    const ContextBuilderConfig& config() const { return cfg_; }
    void set_config(const ContextBuilderConfig& cfg) { cfg_ = cfg; }

private:
    ContextBuilderConfig cfg_;
};

}  // namespace v4
