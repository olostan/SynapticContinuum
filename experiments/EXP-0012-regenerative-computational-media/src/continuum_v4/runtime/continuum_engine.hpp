#pragma once
// SynapticContinuum V4 — Integrated S1/S2+ living-loop engine.
// Orchestrates IBatchBackend (CPU/CUDA/Metal), SlabStore (C5 batch-epoch leases),
// ContextBuilder (C0/C1/C2 + A1 pre-shortlist discovery), RendezvousIndex (on|lag|off),
// AssociationStore (A0/A1/A2), DevWorld (prefix-only + strict silence), and
// EvidenceMatcher (prospective cuts + C5 transitive watermarks + independent-group credit).

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_law_registry.hpp"
#include "../world_organs/dev_world.hpp"
#include "../world_organs/evidence_matcher.hpp"
#include "association_store.hpp"
#include "context_builder.hpp"
#include "rendezvous_index.hpp"
#include "slab_store.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace v4 {

enum class IndexMode : uint8_t {
    ON  = 0,
    LAG = 1,
    OFF = 2
};

struct EngineConfig {
    std::string backend_name        = "cpu";
    int         device_index        = 0;
    uint64_t    vram_lease_bytes    = 0;
    std::string fixture_path;
    uint64_t    seed                = 42ULL;
    uint64_t    initial_ns_epoch    = 1ULL;

    PredLaw     pred_law            = PredLaw::P1;
    SelLaw      sel_law             = SelLaw::T1;
    FeatureLaw  feature_law         = FeatureLaw::F1;
    ContextLaw  context_law         = ContextLaw::C2_DIVERSE;
    IndexMode   index_mode          = IndexMode::ON;
    uint64_t    index_lag_ms        = 200ULL;
    bool        enable_a1           = true;
    bool        enable_a2           = true;
    bool        tangent_control     = false;

    uint32_t    n_slabs             = 16u;
    uint32_t    rows_per_slab       = 4096u;
    uint32_t    max_model_slots     = 4u;
    uint32_t    initial_frontiers   = 8u;
    uint32_t    batch_target        = 16u;
    uint32_t    world_step_ms       = 100u;

    uint64_t    silence_start_ms    = 0;
    uint64_t    silence_end_ms      = 0;
};

struct EngineMetrics {
    uint64_t tick                  = 0;
    uint64_t lifetime_ms           = 0;
    uint64_t sim_ms                = 0;
    bool     in_silence            = false;
    bool     finite_ok             = true;

    uint64_t observed_ingested     = 0;
    uint64_t imagined_emitted      = 0;
    uint64_t alt_emitted           = 0;
    uint64_t parked_count          = 0;
    uint64_t batches_executed      = 0;
    uint64_t stale_hint_misses     = 0;
    uint64_t nonfinite_rejects     = 0;
    uint64_t silence_obs_ingested  = 0;

    uint64_t commitments_admitted  = 0;
    uint64_t evidence_matched      = 0;
    uint64_t prospective_clean     = 0;
    uint64_t leaked_rejected       = 0;
    float    mean_cos_error        = 0.0f;
    float    mean_mode_dispersion  = 0.0f;

    uint32_t active_frontiers      = 0;
    uint32_t delayed_frontiers     = 0;
    uint32_t parked_frontiers      = 0;
    uint32_t rdv_centers           = 0;
    uint64_t a1_entries            = 0;
    uint64_t a1_pre_shortlist_hits = 0;

    double   last_batch_ms         = 0.0;
    double   last_compute_ms       = 0.0;
    double   last_gather_ms        = 0.0;
    double   items_per_sec         = 0.0;
    uint64_t vram_allocated_bytes  = 0;
    uint64_t vram_free_bytes       = 0;
    uint64_t hot_bytes             = 0;
    uint64_t warm_bytes            = 0;
    uint64_t cold_bytes            = 0;
    float    mod_m[V4_M_DIM]{};
    uint64_t mod_rev               = 0;

    std::string backend_name;
    std::string device_name;
    std::string law_profile_str;
};

class ContinuumEngine {
public:
    ContinuumEngine();
    ~ContinuumEngine();

    bool init(const EngineConfig& cfg,
              std::unique_ptr<IBatchBackend> backend,
              std::string* err = nullptr);

    void shutdown();

    // Advance engine by one step (virtual or real lifetime_ms).
    bool step(uint64_t lifetime_ms, std::string* err = nullptr);

    // Dynamic control commands (from Vivarium commands/*.cmd.json)
    void set_law_override(PredLaw pred, SelLaw sel, ContextLaw ctx, bool enable_a1, IndexMode idx);
    void set_modulation(const float m[V4_M_DIM], uint64_t lifetime_ms);
    void set_silence_window(uint64_t start_ms, uint64_t end_ms);

    // Force-emit an atomic snapshot JSON of metrics (matches Vivarium v4_sampler.go).
    EngineMetrics metrics() const;
    std::string telemetry_json(const std::string& wall_utc) const;

    // Accessors for verifier / diagnostics
    SlabStore& slab_store() { return *slab_store_; }
    const SlabStore& slab_store() const { return *slab_store_; }
    AssociationStore& assoc_store() { return *assoc_store_; }
    RendezvousIndex& rdv_index() { return *rdv_index_; }
    EvidenceMatcher& matcher() { return *matcher_; }
    DevWorld& world() { return *world_; }
    bool initialized() const { return initialized_; }

private:
    bool ensure_write_slab(uint64_t now_ms, uint32_t need_rows, uint32_t& out_slab_id, std::string* err);
    bool sync_slab_to_backend(uint32_t slab_id, std::string* err);
    void ingest_world_packets(uint64_t lifetime_ms, std::string* err);
    void update_modulation(uint64_t lifetime_ms, uint32_t batch_imagined, uint32_t batch_parked);

    EngineConfig                   cfg_;
    bool                           initialized_ = false;
    std::unique_ptr<IBatchBackend> backend_;
    GeometryProfile                geom_;

    std::unique_ptr<SlabStore>        slab_store_;
    std::unique_ptr<AssociationStore> assoc_store_;
    std::unique_ptr<RendezvousIndex>  rdv_index_;
    std::unique_ptr<ContextBuilder>   ctx_builder_;
    std::unique_ptr<DevWorld>         world_;
    std::unique_ptr<EvidenceMatcher>  matcher_;

    std::vector<FrontierDesc>    frontiers_;
    std::vector<CandidateWindow> retained_windows_;
    uint32_t                     active_write_slab_ = V4_NO_SLOT;
    uint32_t                     output_slab_id_    = V4_NO_SLOT;
    uint64_t                     next_batch_id_     = 1ULL;
    uint64_t                     last_world_sim_ms_ = 0;
    uint64_t                     last_mod_ms_       = 0;
    uint64_t                     last_rel_seq_      = 0;
    uint64_t                     cos_err_count_     = 0;
    double                       cos_err_sum_       = 0.0;
    uint64_t                     disp_count_        = 0;
    double                       disp_sum_          = 0.0;
    bool                         manual_mod_hold_   = false;
    ModulationSnapshot           mod_;
    EngineMetrics                metrics_;
    std::vector<uint8_t>         slab_synced_;
};

}  // namespace v4
