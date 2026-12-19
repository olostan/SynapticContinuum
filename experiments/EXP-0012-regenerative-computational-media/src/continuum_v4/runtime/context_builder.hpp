#pragma once
// SynapticContinuum V4 — ContextBuilder (C0/C1/C2 + A1/A3 pre-shortlist discovery + C5 watermarks).
// Zero external deps; produces PreparedContextItem compatible with CPU/CUDA/Metal ABI.

#include "../common/v4_batch_abi.hpp"
#include "association_store.hpp"
#include "rendezvous_index.hpp"
#include "slab_store.hpp"

#include <cstdint>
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
    uint8_t        reserved              = 0;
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
        return m;
    }
};

struct ContextBuilderConfig {
    ContextLaw law             = ContextLaw::C2_DIVERSE;
    uint32_t   shortlist_cap   = 32u;
    uint32_t   a1_merge_cap    = 16u;
    uint32_t   a3_merge_cap    = 8u;
    float      a1_score_boost  = 0.15f;
    float      a3_score_boost  = 0.12f;
};

struct ContextBuildInput {
    FrontierDesc                 frontier;
    float                        z_head[V4_DIM]{};
    float                        z_prev[V4_DIM]{};
    uint8_t                      has_prev               = 0;
    uint64_t                     now_ms                 = 0;
    uint64_t                     head_release_seq       = 0;
    uint64_t                     a3_src_key_hash        = 0;
    uint64_t                     d1_key_hash            = 0;
    uint32_t                     d1_action_code         = 0;
    uint32_t                     model_slot_idx         = V4_NO_MODEL_SLOT;
    uint64_t                     model_release_seq      = 0;
    float                        horizon_ms             = 0.0f;
    uint8_t                      horizon_known          = 0;
    uint64_t                     mod_release_seq        = 0;
    float                        h_vec[V4_H_MAX_DIM]{};
    uint64_t                     h_mask                 = 0;
    uint32_t                     h_dim                  = 0;
    uint32_t                     h_version              = 0;
    uint64_t                     h_release_seq          = 0;
    A2ContextKey                 a2_key;
    std::vector<CandidateWindow> pool;
};

struct ContextBuildOutput {
    PreparedContextItem item;
    ContextWatermarks   watermarks;
    uint32_t            pre_shortlist_count = 0;
    uint32_t            a1_merged_count     = 0;
    uint32_t            a3_merged_count     = 0;
    bool                a1_in_final_slots   = false;
    bool                a3_in_final_slots   = false;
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

    const ContextBuilderConfig& config() const { return cfg_; }
    void set_config(const ContextBuilderConfig& cfg) { cfg_ = cfg; }

private:
    ContextBuilderConfig cfg_;
};

}  // namespace v4
