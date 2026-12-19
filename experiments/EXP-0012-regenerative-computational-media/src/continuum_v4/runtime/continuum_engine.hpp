#pragma once
// SynapticContinuum V4 — Integrated S1/S2/S3 living-loop engine.
// Orchestrates IBatchBackend (CPU/CUDA/Metal), SlabStore (C5 leases + hot->warm->cold),
// ContextBuilder (C0/C1/C2 + A1/A3 pre-shortlist), RendezvousIndex (on|lag|off),
// AssociationStore (A0/A1/A2), A3BridgeStore, DispositionStore (D0/D1),
// ModulationController + DeficitLaneAllocator, SampleStore + LearnerRidge + RepH1
// + LawRegistry (shadow -> upload_model -> GPU), CheckpointStore, DevWorld, EvidenceMatcher.

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_law_registry.hpp"
#include "../learning/learner_ridge.hpp"
#include "../learning/rep_h1.hpp"
#include "../learning/sample_store.hpp"
#include "../world_organs/dev_world.hpp"
#include "../world_organs/evidence_matcher.hpp"
#include "../world_organs/initiative_laws.hpp"
#include "../world_organs/organ_hub.hpp"
#include "assoc_durable.hpp"
#include "association_store.hpp"
#include "checkpoint_store.hpp"
#include "context_builder.hpp"
#include "modulation_alloc.hpp"
#include "rendezvous_index.hpp"
#include "slab_store.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace v4 {

enum class IndexMode : uint8_t {
    ON  = 0,
    LAG = 1,
    OFF = 2
};

struct EngineConfig {
    std::string     backend_name        = "cpu";
    int             device_index        = 0;
    uint64_t        vram_lease_bytes    = 0;
    std::string     fixture_path;
    std::string     host_id;
    std::string     lineage_id          = "v4_main";
    uint64_t        seed                = 42ULL;
    uint64_t        initial_ns_epoch    = 1ULL;

    PredLaw         pred_law            = PredLaw::P1;
    SelLaw          sel_law             = SelLaw::T1;
    FeatureLaw      feature_law         = FeatureLaw::F1;
    ContextLaw      context_law         = ContextLaw::C2_DIVERSE;
    IndexMode       index_mode          = IndexMode::ON;
    uint64_t        index_lag_ms        = 200ULL;
    float           rdv_birth_dist      = 0.08f;  // EG2 cone-tuned default (0.15 too wide)
    bool            enable_a1           = true;
    bool            enable_a2           = true;
    bool            enable_a3           = true;
    HBasisMode      rep_mode            = HBasisMode::H1A_VARIANCE;
    bool            enable_d1           = true;
    ModMode         mod_mode            = ModMode::NORMAL;
    RetentionPolicy retention_policy    = RetentionPolicy::R1_STRATIFIED;
    bool            tangent_control     = false;

    uint32_t        n_slabs             = 16u;
    uint32_t        rows_per_slab       = 4096u;
    uint32_t        max_model_slots     = 4u;
    uint32_t        initial_frontiers   = 8u;
    uint32_t        max_frontiers       = 64u;
    uint32_t        batch_target        = 16u;
    uint32_t        world_step_ms       = 100u;
    uint32_t        learn_interval_samples = 16u;

    uint64_t        silence_start_ms    = 0;
    uint64_t        silence_end_ms      = 0;

    std::string     ckpt_in_dir;
    std::string     ckpt_out_dir;
    std::string     fork_from_dir;
    uint64_t        ckpt_interval_ms    = 45000ULL;

    bool            enable_organs       = true;
    bool            enable_e0           = true;
    uint64_t        microscope_interval_ms = 0;  // 0 = OFF (zero overhead)
    std::string     microscope_path;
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
    float    p0_cos_error          = 0.0f;
    float    p1_cos_error          = 0.0f;
    float    p2_cos_error          = 0.0f;
    float    mean_mode_dispersion  = 0.0f;

    uint32_t p2_model_version      = 0;
    uint32_t h1_dim                = 0;
    uint64_t a3_bridges            = 0;
    uint64_t d1_entries            = 0;
    uint64_t ckpt_count            = 0;
    uint64_t ckpt_bytes_written    = 0;
    uint64_t law_shadow_evals      = 0;
    uint64_t slab_demotions        = 0;
    uint64_t slab_reclaims         = 0;

    // S4 organs, initiative & expression metrics
    uint64_t organ_queries_dispatched = 0;
    uint64_t organ_waits_resumed      = 0;
    uint64_t organ_timeouts           = 0;
    uint64_t g_internal_triggers      = 0;
    uint64_t e0_attempts              = 0;
    uint64_t e0_withheld              = 0;
    uint64_t action_effects_observed  = 0;
    float    fm_pred_err              = 0.0f;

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
    std::string host_id;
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

    bool step(uint64_t lifetime_ms, std::string* err = nullptr);

    void set_law_override(PredLaw pred, SelLaw sel, ContextLaw ctx, bool enable_a1, IndexMode idx);
    void set_modulation(const float m[V4_M_DIM], uint64_t lifetime_ms);
    void set_silence_window(uint64_t start_ms, uint64_t end_ms);
    bool save_checkpoint(uint64_t now_wall_ms, bool force = false, std::string* err = nullptr);
    bool fork_lineage(const std::string& dst_dir, const std::string& new_lineage_id,
                      uint64_t now_wall_ms, std::string* err = nullptr);

    EngineMetrics metrics() const;
    std::string telemetry_json(const std::string& wall_utc) const;

    SlabStore& slab_store() { return *slab_store_; }
    AssociationStore& assoc_store() { return *assoc_store_; }
    A3BridgeStore& a3_store() { return *a3_store_; }
    DispositionStore& disp_store() { return *disp_store_; }
    RendezvousIndex& rdv_index() { return *rdv_index_; }
    EvidenceMatcher& matcher() { return *matcher_; }
    DevWorld& world() { return *world_; }
    ModulationController& mod_ctrl() { return *mod_ctrl_; }
    CheckpointStore& ckpt_store() { return *ckpt_store_; }
    SampleStore& sample_store() { return *sample_store_; }
    bool initialized() const { return initialized_; }

private:
    bool ensure_write_slab(uint64_t now_ms, uint32_t need_rows, uint32_t& out_slab_id, std::string* err);
    bool sync_slab_delta_to_backend(uint32_t slab_id, std::string* err);
    void ingest_world_packets(uint64_t lifetime_ms, std::string* err);
    void maybe_run_learner(uint64_t lifetime_ms);
    void record_observed_transition_sample(const CandidateWindow& prev,
                                           const ObservationPacket& cur,
                                           uint64_t lifetime_ms);
    void emit_observed_anchor_commitment(const ObservationPacket& obs,
                                         ActId obs_act_id,
                                         uint64_t lifetime_ms);
    void apply_restored_payload(const RestoreResult& rr);
    void init_s4();
    void step_s4_organs_and_initiative(uint64_t lifetime_ms,
                                       const std::vector<ObservationPacket>& released_obs);
    void maybe_write_microscope(uint64_t lifetime_ms);

    EngineConfig                   cfg_;
    bool                           initialized_ = false;
    std::unique_ptr<IBatchBackend> backend_;
    GeometryProfile                geom_;

    std::unique_ptr<SlabStore>            slab_store_;
    std::unique_ptr<AssociationStore>     assoc_store_;
    std::unique_ptr<A3BridgeStore>        a3_store_;
    std::unique_ptr<DispositionStore>     disp_store_;
    std::unique_ptr<RendezvousIndex>      rdv_index_;
    std::unique_ptr<ContextBuilder>       ctx_builder_;
    std::unique_ptr<ModulationController> mod_ctrl_;
    std::unique_ptr<DeficitLaneAllocator> lane_alloc_;
    std::unique_ptr<LawRegistry>          law_reg_;
    std::unique_ptr<SampleStore>          sample_store_;
    std::unique_ptr<LearnerRidge>         learner_;
    std::unique_ptr<RepH1>                rep_h1_;
    std::unique_ptr<CheckpointStore>      ckpt_store_;
    std::unique_ptr<DevWorld>             world_;
    std::unique_ptr<EvidenceMatcher>      matcher_;
    std::unique_ptr<OrganHub>             organ_hub_;
    std::unique_ptr<GcLaw>                gc_law_;
    std::unique_ptr<E0Law>                e0_law_;
    std::unique_ptr<FmSelfModPredictor>   fm_pred_;

    std::vector<ObservationPacket> pending_world_pkts_;  // Fix #2: real-time prefix release queue
    std::vector<FrontierDesc>      frontiers_;
    std::vector<CandidateWindow>   retained_windows_;
    std::vector<uint32_t>          slab_synced_len_;
    std::unordered_set<uint64_t>   applied_credits_;
    std::vector<uint64_t>          wait_winners_;
    std::vector<uint64_t>          abandoned_waits_;
    ModelWeightsPacket             active_model_;
    bool                           model_uploaded_       = false;
    uint32_t                       active_model_slot_    = 0;
    uint32_t                       active_model_h_ver_   = 0;
    float                          incumbent_val_cos_err_ = 2.0f;
    float                          incumbent_p0_val_err_  = 2.0f;
    uint64_t                       last_s4_ms_           = 0;
    uint64_t                       last_action_ms_       = 0;
    uint64_t                       last_microscope_ms_   = 0;
    float                          prev_m_for_fm_[V4_M_DIM]{};
    double                         fm_err_sum_           = 0.0;
    uint64_t                       fm_err_cnt_           = 0;

    uint32_t                     active_write_slab_  = V4_NO_SLOT;
    uint32_t                     output_slab_id_     = V4_NO_SLOT;
    uint64_t                     next_batch_id_      = 1ULL;
    uint64_t                     last_world_sim_ms_  = 0;
    uint64_t                     last_rel_seq_       = 0;
    uint64_t                     last_ckpt_ms_       = 0;
    uint64_t                     last_learn_count_   = 0;
    uint64_t                     lifetime_offset_ms_ = 0;

    uint64_t                     cos_err_count_      = 0;
    double                       cos_err_sum_        = 0.0;
    uint64_t                     p0_err_cnt_         = 0;
    double                       p0_err_sum_         = 0.0;
    uint64_t                     p1_err_cnt_         = 0;
    double                       p1_err_sum_         = 0.0;
    uint64_t                     p2_err_cnt_         = 0;
    double                       p2_err_sum_         = 0.0;
    uint64_t                     disp_count_         = 0;
    double                       disp_sum_           = 0.0;

    EngineMetrics                metrics_;
};

}  // namespace v4
