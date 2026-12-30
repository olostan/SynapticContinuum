#pragma once
// SynapticContinuum V4 — Unified Wave B2 live developmental engine.
// Closes ALL 27 Round-2 requirements:
//   - Genuine zero developed state on fresh init (no pre-seeded occurrences/frontiers/RDV).
//   - Independent async worker lanes (Index, Evidence/Learner, OrganHub, Checkpoint).
//   - Fair due-time scheduling, uniform-law batching via LawRegistry::sample_route(),
//     pre-reserved authoritative ActIds, double-buffered submit_batch_async/poll_batch_async.
//   - Unified prospective cohort (P0/P1/P2 sealed directly from live native AsOfContext).
//   - Smooth v4_context_sig_hash for A2/A3/D1/E0; real WAITING_FOR_ORGAN & revival.
//   - Faithful per-trajectory slab demotion & schema v2 full-fidelity checkpoint/fork.
//   - All 72 Round-2 honest telemetry metrics + strict typed ControlCmd/ACK.

#include "../backends/backend_iface.hpp"
#include "../common/v4_geometry.hpp"
#include "../common/v4_law_registry.hpp"
#include "../learning/learner_ridge.hpp"
#include "../learning/model_bank.hpp"
#include "../learning/rep_h1.hpp"
#include "../learning/sample_store.hpp"
#include "../world_organs/dev_world.hpp"
#include "../world_organs/dev_world_c02.hpp"
#include "../world_organs/look_channel.hpp"
#include "../world_organs/evidence_matcher.hpp"
#include "../world_organs/initiative_laws.hpp"
#include "../world_organs/organ_hub.hpp"
// --- Semantic organ (Worker B, #94) ---
#include "../world_organs/organ_events_logger.hpp"
#include "../world_organs/semantic_organ_protocol.hpp"
#include "activity_silent_trace.hpp"
#include "significance_field.hpp"
#include "assoc_durable.hpp"
#include "association_store.hpp"
#include "checkpoint_store.hpp"
#include "context_builder.hpp"
#include "continuum_control.hpp"
#include "microscope.hpp"
#include "modulation_alloc.hpp"
#include "relation_store.hpp"
#include "rendezvous_index.hpp"
#include "slab_store.hpp"
#include "trajectory_history.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace v4 {

enum class IndexMode : uint8_t {
    ON  = 0,
    LAG = 1,
    OFF = 2
};

enum class H1bContrastMode : uint8_t {
    CONSECUTIVE = 0,
    REGIME      = 1
};

enum class C05InquiryMode : uint8_t {
    OFF      = 0,
    NATIVE   = 1,
    RANDOM   = 2,
    REACTIVE = 3
};

struct EngineConfig {
    std::string     backend_name        = "cpu";
    int             device_index        = 0;
    uint64_t        vram_lease_bytes    = 0;
    std::string     fixture_path;
    std::string     manifest_path;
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
    float           rdv_birth_dist      = 0.08f;
    bool            enable_a1           = true;
    bool            enable_a2           = true;
    bool            enable_a3           = true;
    HBasisMode      rep_mode            = HBasisMode::H1A_VARIANCE;
    bool            enable_d1           = true;
    ModMode         mod_mode            = ModMode::NORMAL;
    RetentionPolicy retention_policy    = RetentionPolicy::R1_STRATIFIED;
    bool            tangent_control     = false;
    bool            ablate_history      = false;
    bool            ablate_context      = false;
    bool            ablate_relations    = false;
    bool            ablate_epistemic    = false;
    bool            ablate_scope        = false;
    bool            ablate_multiscale_time = false;
    bool            inhibit_endogenous_prop = false;
    bool            enable_silence_consolidation = false;
    bool            silence_sham_replay = false;
    // Campaign 03 H0 toggleable reconnection controls (default false for exact C02 parity)
    bool            c03_reconnect_ingress   = false;
    bool            c03_endogenous_p1       = false;
    bool            c03_protect_assoc_slots = false;
    // Campaign 03 H1 unified activity-silent trace controls (default false)
    bool            c03_activity_silent         = false;
    bool            c03_activity_silent_sham    = false;
    bool            c03_activity_silent_inhibit = false;
    std::string     transplant_ast_from_dir;  // counterfactual twin AST state transplant source
    // Campaign 04 Content-Conditioned Significance Field, BiAST & LatentInterp controls (default OFF)
    SigLawMode      c04_sig_mode                = SigLawMode::OFF;
    bool            c04_sig_inhibit_silence     = false;
    bool            c04_freeze_meta_router      = false;
    std::string     transplant_sig_from_dir;    // counterfactual twin SignificanceField transplant source
    SigTransplantPart transplant_sig_part       = SigTransplantPart::FULL;
    // Campaign 05 Wave 2: Live zero-oracle native epistemic inquiry via bounded LookChannel
    C05InquiryMode  c05_inquiry_mode            = C05InquiryMode::OFF;
    std::string     c05_look_ledger_path;
    bool            c05_look_single_view        = false;
    // Campaign 06: Reciprocal Disposition & Multiscale Assembly Field + Native Expressive Initiative
    DispositionLaw  c06_disp_law                = DispositionLaw::OFF;
    bool            c06_sever_coupling          = false;
    bool            c06_freeze_disp             = false;
    bool            c06_enable_native_expr      = false;
    ReconLaw        c07_recon_law               = ReconLaw::OFF;
    bool            c07_phase_ctc               = false;
    bool            c07_adj_rel                 = false;
    bool            c08_self_dev                = false; // C08 (I66+I67+I68): first-class temporal operators + local subspaces + calibrated recon
    bool            c08_op_sham                 = false; // C08 causal control: random orthonormal sham operators & subspaces
    bool            c08_calibrated_recon        = false; // C08 (I68): calibrated fixed-point posterior (zero repeat drift)
    bool            c09_func_geom               = false; // C09 (I76+I77+I78): Active Functional Geometry — bilinear ops, Phi(x) lens, commutator J, sparse durable readout, async local rest & merge
    bool            c09_op_sham                 = false; // C09 causal control: random orthonormal sham bilinear ops & Phi(x)
    bool            c11_reflective              = false; // C11 (I104+I105): reflective interference, real-time work-driven metabolism & physical-time SHY
    bool            c12_self_transform          = false; // C12 (I121+I123): catalytic law propagation, Huber OOF, 256D c_sep_256, Regime-2 inadequacy & strange-loop re-opening
    bool            c12_disable_catalysis       = false; // C12 causal ablation: disable I121/I127 catalytic law propagation
    uint64_t        c12_time_awareness_ms       = 1000ULL; // C12 (I129d): passive external physical-time awareness resolution (>= 1000ms, <= 1 Hz)
    bool            probe_readonly              = false; // C12 (B2): strictly zero-mutation fixed-state predictive probe
    bool            c11_allow_v16_migration     = false; // C11 (I107): explicit opt-in audited V4SF v16 -> v17 migration
    uint32_t        c11_max_metabolic_hz        = 0u;    // C11 (I105): optional cap for controlled matched-wall-time metabolism tests (0 = unthrottled)
    bool            world_reset_cursor          = false; // C09: reset DevWorldC02 cursor to 0 on fork for full-corpus unseen-world transfer
    H1bContrastMode h1b_contrast_mode   = H1bContrastMode::CONSECUTIVE;
    uint32_t        n_tracks            = 0u;  // <=1 = legacy single-track; >1 = multi-track
    bool            n_tracks_explicit   = false;
    std::string     world_split         = "all";  // all|train_dev|holdout_episode|holdout_combo|holdout_regime|holdout_xling
    bool            world_split_explicit = false;
    std::string     c02_items_path;
    std::string     c02_split           = "all";  // all|train_dev|holdout_relation|holdout_scope|holdout_time|holdout_suffix_swap
    bool            c02_split_explicit  = false;
    uint8_t         c02_suffix_swap_arm = 0u;     // 0=A, 1=B
    bool            c02_suffix_swap_arm_explicit = false;
    bool            c02_strip_metadata  = false;  // Track 2a: strip world relations/revisions & set ScopeKind::UNKNOWN
    uint8_t         c02_flip_source_reliability = 0u;  // Track 2a: swap source_id_hash reliability in train_dev only
    bool            enable_native_acquisition   = false;  // Track 2b: native experience-driven reliability/revisions
    std::string     organ_hints_jsonl;            // Track 2c: attributed prefix-only organ hints JSONL path
    size_t          sample_store_max_samples = 8192u;
    bool            freeze_learning     = false;

    uint32_t        n_slabs             = 16u;
    uint32_t        rows_per_slab       = 4096u;
    uint64_t        max_warm_bytes      = 16ULL * 1024ULL * 1024ULL;
    uint64_t        max_cold_bytes      = 32ULL * 1024ULL * 1024ULL;
    bool            enable_cold_recall  = true;
    uint32_t        max_model_slots     = 8u;
    uint32_t        initial_frontiers   = 8u;
    uint32_t        max_frontiers       = 64u;
    uint32_t        batch_target        = 16u;
    uint32_t        prep_threads        = 0u;   // 0=auto min(8, hw/3); 1=single-threaded deterministic
    bool            adaptive_microbatch = true; // split already-granted budget across overlap slots without exceeding M6 grant
    bool            enable_overlap      = true; // 2-slot CPU/GPU double-buffered overlap on disjoint frontiers
    bool            enable_stale_cache  = true; // eventual-consistency bounded-staleness per-traj cold retrieval cache
    bool            exact_cold_scan     = false; // diagnostic toggle: exact full-catalog FP16 cold scan (no int8 shortlist)
    uint32_t        world_step_ms       = 100u;
    uint32_t        learn_interval_samples = 12u;
    float           t1_hab_boost        = 3.5f;
    float           rdv_imagined_dedup_cos = 0.985f;
    float           a1_admit_threshold  = 0.10f;

    uint64_t        silence_start_ms    = 0;
    uint64_t        silence_end_ms      = 0;

    std::string     ckpt_in_dir;
    std::string     ckpt_out_dir;
    std::string     fork_from_dir;
    uint64_t        ckpt_interval_ms    = 45000ULL;
    uint64_t        ckpt_burst_bytes    = 64ULL * 1024ULL * 1024ULL;  // default 64 MiB (override via --ckpt-burst-mb)

    bool            enable_organs       = true;
    bool            allow_internal_organs_in_silence = true;
    bool            enable_e0           = true;
    bool            enable_actions      = true;
    bool            scripted_action_control = false;
    bool            observer_enabled    = true;
    uint64_t        microscope_interval_ms = 0;
    std::string     microscope_path;
    // [microscope v2 config — worker-a]
    uint64_t        microscope_max_bytes = 32ULL * 1024ULL * 1024ULL;
    std::string     microscope_run_id;

    // --- Semantic organ (Worker B, #94) ---
    std::string     semantic_organ_endpoint;
    std::string     semantic_organ_mode        = "episodic";  // episodic|semantic|mixed
    uint32_t        semantic_organ_timeout_sec = 30u;         // clamped 1..120
    std::string     semantic_profile_fingerprint;
    std::string     organ_events_path;
    uint32_t        organ_events_max_mb        = 32u;
    bool            organ_events_diagnostic_text = false;
};

struct EngineMetrics {
    uint64_t tick                     = 0;
    uint64_t lifetime_ms              = 0;
    uint64_t sim_ms                   = 0;
    bool     in_silence               = false;
    bool     finite_ok                = true;

    uint64_t observed_ingested        = 0;
    uint64_t imagined_emitted         = 0;
    uint64_t alt_emitted              = 0;
    uint64_t parked_count             = 0;
    uint64_t batches_executed         = 0;
    uint64_t stale_hint_misses        = 0;
    uint64_t nonfinite_rejects        = 0;
    uint64_t silence_obs_ingested     = 0;

    uint64_t commitments_admitted     = 0;
    uint64_t evidence_matched         = 0;
    uint64_t prospective_clean        = 0;
    uint64_t leaked_rejected          = 0;
    uint64_t prospective_censored     = 0;
    uint64_t prospective_contradictions = 0;
    float    mean_cos_error           = 0.0f;
    float    p0_cos_error             = 0.0f;
    float    p1_cos_error             = 0.0f;
    float    p2_cos_error             = 0.0f;
    float    selected_policy_cos_error = 0.0f;
    float    prospective_p0_cos_error = 0.0f;
    float    prospective_p1_cos_error = 0.0f;
    float    prospective_p2_cos_error = 0.0f;
    uint64_t cos_err_count            = 0;
    uint64_t p0_err_cnt               = 0;
    uint64_t p1_err_cnt               = 0;
    uint64_t p2_err_cnt               = 0;
    uint64_t sel_pol_err_cnt          = 0;
    float    mean_mode_dispersion     = 0.0f;
    uint64_t scopes_count             = 0;
    uint64_t relations_count          = 0;
    uint64_t revisions_count          = 0;
    uint64_t relation_route_hits      = 0;
    uint64_t revision_route_hits      = 0;
    uint64_t p1_scope_rejected        = 0;
    uint64_t endogenous_p1_candidates = 0;
    uint64_t a3_pre_shortlist_hits    = 0;
    uint64_t ast_obs_writes           = 0;
    uint64_t ast_endo_encounters      = 0;
    uint64_t ast_tension_sweeps       = 0;
    uint64_t ast_tension_quiet_skips  = 0;
    uint64_t ast_query_hits           = 0;
    uint64_t ast_scope_domain_rejects = 0;
    uint64_t rdv_cross_traj_collisions = 0;
    float    ast_w_obs_frob           = 0.0f;
    float    ast_w_endo_frob          = 0.0f;
    bool     endogenous_inhibited     = false;
    uint64_t native_acq_revisions           = 0;
    uint64_t native_acq_relations           = 0;
    uint64_t native_acq_revisions_attempted = 0;
    uint64_t native_acq_relations_attempted = 0;
    uint64_t native_acq_sources_tracked     = 0;
    uint64_t organ_hints_ingested           = 0;
    uint64_t organ_hints_rejected_leak      = 0;
    uint64_t organ_hints_scopes_admitted    = 0;
    uint64_t organ_hints_rels_attempted     = 0;
    uint64_t organ_hints_rels_admitted      = 0;
    uint64_t organ_hints_silence_suppressed = 0;

    uint64_t p2_batch_selected_p2     = 0;
    uint64_t p2_batch_selected_p1_alt = 0;
    uint64_t p2_forecast_unavailable  = 0;
    uint64_t model_upload_failures    = 0;
    uint64_t model_publication_gen    = 0;

    uint32_t p2_model_version         = 0;
    uint32_t h1_dim                   = 0;
    uint64_t learner_fits             = 0;
    uint64_t learner_fits_accepted    = 0;
    uint64_t learner_fits_rejected    = 0;
    uint64_t sample_store_count       = 0;
    uint64_t sample_store_accepted_count = 0;
    uint64_t sample_store_evictions   = 0;
    bool     learning_frozen          = false;
    uint32_t active_regime_models     = 0;
    std::string effective_world_split = "all";
    uint32_t effective_n_tracks       = 1u;
    bool     restore_transition_applied = false;
    std::string restore_prev_world_split;
    uint32_t restore_drained_pending_packets = 0;
    uint64_t restore_transition_release_seq = 0;
    uint64_t a3_bridges               = 0;
    uint64_t d1_entries               = 0;
    uint64_t ckpt_count               = 0;
    uint64_t ckpt_bytes_written       = 0;
    uint64_t ckpt_skipped_count       = 0;
    std::string ckpt_last_skip_reason;
    uint64_t ckpt_failure_count       = 0;
    std::string ckpt_last_failure_reason;
    double   ckpt_write_rate_bps      = 0.0;
    uint64_t ckpt_daily_cap_bytes     = 0;
    double   ckpt_available_credits_bytes = 0.0;
    bool     ckpt_used_prev_fallback  = false;
    uint64_t law_shadow_evals         = 0;
    uint64_t control_audit_seq        = 0;
    uint64_t slab_demotions           = 0;
    uint64_t slab_reclaims            = 0;
    uint64_t cold_recalls             = 0;
    uint64_t dormant_revivals         = 0;
    uint64_t silence_consol_steps     = 0;
    uint64_t native_hyp_relations_emitted = 0;
    uint64_t silence_replay_refreshes = 0;
    uint64_t lane_drops               = 0;
    uint64_t rdv_visits_dropped       = 0;
    uint64_t protected_declined       = 0;

    uint64_t organ_queries_dispatched = 0;
    uint64_t organ_waits_resumed      = 0;
    uint64_t organ_timeouts           = 0;
    uint64_t organ_refusals           = 0;
    uint64_t organ_late_recalls       = 0;
    uint64_t organ_publish_failures   = 0;
    uint64_t organ_feedback_sent      = 0;
    // --- Semantic organ (Worker B, #94) ---
    uint64_t semantic_queries_dispatched = 0;
    uint64_t semantic_resumes         = 0;
    uint64_t semantic_errors          = 0;
    uint64_t semantic_busy            = 0;
    uint64_t semantic_group_members_published = 0;
    uint64_t semantic_ext_available   = 0;
    uint64_t semantic_ext_state_rev   = 0;
    double   semantic_ext_last_latency_ms = 0.0;
    uint64_t g_internal_triggers      = 0;
    uint64_t e0_attempts              = 0;
    uint64_t e0_withheld              = 0;
    uint64_t e0_deliveries            = 0;
    uint64_t e0_replies               = 0;
    uint64_t action_effects_observed  = 0;
    uint64_t native_actions_dispatched = 0;
    uint64_t native_actions_withheld  = 0;
    uint64_t scripted_actions_dispatched = 0;
    uint64_t scripted_action_effects  = 0;
    uint64_t gc_evals_completed       = 0;
    uint64_t gc_evals_censored        = 0;
    uint64_t action_evals_completed   = 0;
    uint64_t action_evals_censored    = 0;
    float    fm_pred_err              = 0.0f;

    uint32_t active_frontiers         = 0;
    uint32_t delayed_frontiers        = 0;
    uint32_t parked_frontiers         = 0;
    uint32_t waiting_frontiers        = 0;
    uint32_t ready_breadth            = 0;
    uint32_t ready_queue_depth        = 0;
    uint32_t ready_queue_depth_p50    = 0;
    uint32_t ready_queue_depth_p95    = 0;
    uint32_t ready_queue_depth_max    = 0;
    uint32_t batch_size_p50           = 0;
    uint32_t batch_size_p95           = 0;
    uint32_t batch_size_max           = 0;
    uint32_t batch_size_whole_run_max = 0;
    uint32_t rolling_window_batches   = 1024u;
    uint64_t batch_size_hist[12]{};
    uint64_t submitted_items             = 0;
    uint64_t evaluated_candidates        = 0;
    uint64_t emitted_primary             = 0;
    uint64_t emitted_alt                 = 0;
    uint64_t discarded_nonfinite         = 0;
    uint64_t discarded_stale             = 0;
    uint64_t batches_submitted           = 0;
    uint64_t batches_completed           = 0;
    uint32_t batches_inflight_max        = 0;
    uint64_t overlap_batches             = 0;
    uint64_t useful_candidates           = 0;
    uint64_t backend_emitted_candidates  = 0;
    uint64_t committed_occurrences       = 0;
    uint64_t committed_primary           = 0;
    uint64_t committed_alt               = 0;
    uint64_t discarded_total             = 0;
    uint64_t invalid_identity_discards   = 0;
    uint64_t stale_async_discards        = 0;
    uint64_t commit_append_failures      = 0;
    uint64_t alt_cap_discards            = 0;
    uint64_t shadow_batches_skipped      = 0;
    uint32_t rdv_centers              = 0;
    uint64_t a1_entries               = 0;
    uint64_t a1_pre_shortlist_hits    = 0;

    double   last_batch_ms            = 0.0;
    double   last_compute_ms          = 0.0;
    double   last_gather_ms           = 0.0;
    double   prep_ms                  = 0.0;
    double   host_prep_ms             = 0.0;
    double   prep_zhead_ms            = 0.0;
    double   prep_catalog_ms          = 0.0;
    double   prep_ctx_ms              = 0.0;
    double   prep_ctx_build_ms        = 0.0;  // Wave 4 sub-profile: ContextBuilder::build_multi_route
    double   prep_ctx_sig_ms          = 0.0;  // Wave 4 sub-profile: batched SignificanceField query_interpretation
    double   prep_agg_ms              = 0.0;
    double   prep_staging_ms          = 0.0;
    double   prep_slab_ms             = 0.0;
    double   h2d_ms                   = 0.0;
    double   kernel_ms                = 0.0;
    double   d2h_ms                   = 0.0;
    uint64_t h2d_bytes                = 0;
    uint64_t d2h_bytes                = 0;
    double   poll_wait_ms             = 0.0;
    double   publish_index_ms         = 0.0;
    double   learn_ms                 = 0.0;
    double   organ_wait_ms            = 0.0;
    double   device_ms                = 0.0;
    double   idle_ms                  = 0.0;
    double   inflight_wait_ms         = 0.0;  // PI Advisory: GPU/slot busy wait (NOT genuine cognitive quiet!)
    double   no_ready_work_ms         = 0.0;
    double   stall_ms                 = 0.0;
    double   items_per_sec            = 0.0;
    double   window_items_per_sec     = 0.0;
    uint64_t vram_allocated_bytes     = 0;
    uint64_t vram_free_bytes          = 0;
    uint64_t hot_bytes                = 0;
    uint64_t warm_bytes               = 0;
    uint64_t cold_bytes               = 0;
    float    mod_m[V4_M_DIM]{};
    uint64_t mod_rev                  = 0;
    uint64_t law_profile_rev          = 0;
    std::string law_ramp_state        = "idle";
    float    law_ramp_progress        = 0.0f;
    uint64_t law_ramp_start_ms        = 0;
    uint64_t law_ramp_end_ms          = 0;
    uint64_t law_ramp_rollback_count  = 0;
    uint64_t law_ramp_batches_influenced = 0;
    uint64_t law_ramp_items_influenced   = 0;
    uint64_t m6_mod_batches_influenced   = 0;
    uint64_t m6_mod_items_influenced     = 0;
    // Campaign 04 SignificanceField / BiAST / LatentInterp / MetaLawRouter metrics
    uint64_t cmod_obs_writes             = 0;
    uint64_t cmod_revision_updates       = 0;
    uint64_t cmod_native_conflicts       = 0;
    uint64_t cmod_retro_sweeps           = 0;
    uint64_t cmod_retro_quiet_skips      = 0;
    uint64_t cmod_endo_dormant_revivals  = 0;
    uint64_t cmod_deep_revivals          = 0;
    uint64_t cmod_cross_traj_transfers   = 0;
    uint64_t cmod_cross_traj_rejects     = 0;
    uint64_t cmod_scope_rejects          = 0;
    uint64_t cmod_meta_updates           = 0;
    uint64_t cmod_query_hits             = 0;
    uint64_t cmod_priority_reorders      = 0;
    uint32_t cmod_active_concerns        = 0;
    uint32_t cmod_active_causes          = 0;
    uint32_t cmod_deep_reservoir_size    = 0;
    float    cmod_mean_active_sig        = 0.0f;
    float    cmod_w_rev_frob             = 0.0f;
    float    cmod_w_endo_frob            = 0.0f;
    float    cmod_meta_law_w[kSigMetaOps]{};
    // Campaign 05 Wave 2 live zero-oracle inquiry metrics
    uint64_t c05_live_inquiries          = 0;
    uint64_t c05_native_info_discoveries = 0;
    uint64_t c05_native_empty_rejects    = 0;
    uint64_t c05_native_disengagements   = 0;
    uint64_t c05_inquiry_target_hits     = 0;  // scientist-only audit counter (never seen by learner)
    uint64_t c05_coexisting_stream_commits = 0; // Wave 3: epistemic inquiry discoveries committed on own coexisting stream
    uint64_t c05_cross_stream_rdv_hits   = 0;   // Wave 3/4: narrative frontiers retrieving epistemic-stream occurrences via rdv/A3/p1
    uint64_t c05_cross_stream_sig_hits   = 0;   // Wave 4/5: narrative frontiers modulated by inquiry-derived concerns
    uint64_t c05_epist_law_updates       = 0;   // Wave 6: native developmental updates to acquired theta_epist[3x4]
    uint64_t gpu_sig_uploads             = 0;   // Wave 6: device-resident SignificanceField snapshot upload count
    uint64_t gpu_sig_upload_bytes        = 0;   // Wave 6: total bytes uploaded for SignificanceField snapshots
    // Campaign 06: Reciprocal Disposition, Simmball Assemblies & Native Expressive Initiative
    uint32_t c06_active_assemblies       = 0;
    float    c06_wide_disp[kSigDispDim]{};
    float    c06_mean_hist_divergence    = 0.0f;
    float    c06_mean_coupling_strength  = 0.0f;
    uint64_t c06_reciprocal_cascades     = 0;
    uint64_t c06_endo_silence_cascades   = 0;
    uint64_t c06_native_expr_events      = 0;
    uint64_t c06_native_expr_endo_synth  = 0;
    uint64_t c06_native_expr_quiet_skips = 0;
    // Campaign 07: Sustained Dormant Interests & Endogenous Predictive Reconsideration
    uint64_t c07_births                  = 0;
    uint64_t c07_wakes                   = 0;
    uint64_t c07_recon_sweeps            = 0;
    uint64_t c07_stance_flips            = 0;
    uint64_t c07_settled                 = 0;
    uint64_t c07_disengaged              = 0;
    uint64_t c07_endo_coll_wakes         = 0;
    uint64_t c07_ctc_bursts              = 0;
    uint64_t c07_ctc_bridges             = 0;
    uint64_t c07_rel_gen1                = 0;
    uint64_t c07_rel_gen2                = 0;
    uint64_t c07_rel_rev                 = 0;
    uint64_t c08_ops_extracted           = 0;
    uint64_t c08_remote_awakenings       = 0;
    uint64_t c08_op_hyp_proposals        = 0;
    uint64_t c08_op_hyp_wins             = 0;
    uint64_t c08_op_quiet_skips          = 0;
    uint64_t c08_op_pred_hits            = 0;
    uint64_t c08_comp_discoveries        = 0;
    uint64_t c08_meta_ops                = 0;
    uint64_t c08_reframes                = 0;
    uint64_t c08_rest_ticks              = 0;
    float    c08_mod_ten                 = 0.0f;
    float    c08_mod_lp                  = 0.0f;
    float    c08_mod_sat                 = 0.0f;
    float    c08_mod_ap                  = 0.0f;
    uint32_t c08_active_regime           = 0u;
    uint64_t c08_novel_discoveries       = 0;
    uint64_t c08_rehearsals              = 0;
    uint64_t c08_mitosis_events          = 0;
    uint64_t c08_cond_ops                = 0;
    float    c08_reg_pref_0              = 0.0f;
    float    c08_reg_pref_1              = 0.0f;
    float    c08_reg_pref_2              = 0.0f;
    uint32_t c08_durable_slots           = 0u;
    uint64_t c08_chained_discoveries     = 0;
    uint64_t c08_cross_region_wakes      = 0;
    float    c08_region_law_tv           = 0.0f;
    uint32_t c08_regions_resting         = 0u;
    uint32_t c09_bilin_ops               = 0u;
    uint32_t c09_phi_dim                 = 0u;
    uint64_t c09_comm_links              = 0;
    uint64_t c09_phi_recruits            = 0;
    uint64_t c09_bilin_pred_hits         = 0;
    uint64_t c09_durable_read_hits       = 0;
    uint64_t c09_region_merges           = 0;
    float    c09_max_comm_j              = 0.0f;
    uint32_t c09_meta_phi_ops            = 0u;
    uint64_t c09_covariant_transports    = 0;
    float    c09_mean_transport_loss     = 0.0f;
    uint64_t c09_meta_phi_pred_hits      = 0;
    uint32_t c09_blind_spot_active       = 0;
    float    c09_blind_spot_score        = 0.0f;
    uint32_t c10_cf_hole_active          = 0;
    uint64_t c10_geom_inquiries          = 0;
    uint32_t c11_refl_bifurcations       = 0;
    uint32_t c11_refl_inadequacy         = 0;
    uint64_t c11_refl_pred_hits          = 0;
    uint64_t c11_refl_inquiries          = 0;
    uint64_t c11_novel_consolidations    = 0;
    uint64_t c11_readmission_turnover    = 0;
    uint64_t c11_metabolic_sweeps        = 0;
    uint64_t c11_earned_quiet_ticks      = 0;
    uint32_t c11_migrated_from_v16       = 0;
    uint32_t c11_depth2_bifurcations     = 0;
    uint64_t c11_productive_sweeps       = 0;
    uint64_t c11_qmc_reg_0               = 0;
    uint64_t c11_qmc_reg_1               = 0;
    uint64_t c11_qmc_reg_2               = 0;
    uint64_t c12_catalytic_transfers     = 0;
    uint64_t c12_sloop_reopens           = 0;
    uint64_t c12_sloop_unlocks           = 0;
    uint64_t c12_regime2_inad_triggers   = 0;
    uint64_t c12_analogy_bridges         = 0;

    std::string backend_name;
    std::string device_name;
    std::string host_id;
    std::string law_profile_str;
};

struct PendingObsItem {
    ObservationPacket obs;
    ActId             published_act_id;
    PhysHint          hint;
    uint64_t          ctx_sig_hash = 0;
};

class ContinuumEngine {
public:
    ContinuumEngine();
    ~ContinuumEngine();

    bool init(const EngineConfig& cfg,
              std::unique_ptr<IBatchBackend> backend,
              std::string* err = nullptr);

    void shutdown();

    bool step(uint64_t elapsed_ms, std::string* err = nullptr);

    // Typed live steering (validates bounds, updates LawRegistry/Mod/Lane, returns ACK).
    ControlAck apply_control_json(const std::string& json, uint64_t lifetime_ms, bool* out_stop = nullptr);
    void pause_lane(RuntimeLane lane, bool paused);
    void set_observer_enabled(bool enabled) {
        cfg_.observer_enabled = enabled;
        if (microscope_) microscope_->set_enabled(enabled);
    }
    void set_enable_cold_recall(bool enabled);
    void set_inhibit_endogenous_prop(bool inhibit);
    bool ingest_scope(const ScopeRecord& rec);
    bool ingest_relation(const RelationRecord& rec);
    bool ingest_revision(const EpistemicRevision& rev);
    void enqueue_world_packet(const ObservationPacket& pkt);
    void set_law_override(PredLaw pred, SelLaw sel, ContextLaw ctx, bool enable_a1, IndexMode idx);
    void set_modulation(const float m[V4_M_DIM], uint64_t lifetime_ms);
    void set_silence_window(uint64_t start_ms, uint64_t end_ms);
    bool save_checkpoint(uint64_t now_wall_ms, bool force = false, std::string* err = nullptr);
    bool fork_lineage(const std::string& dst_dir, const std::string& new_lineage_id,
                      uint64_t now_wall_ms, std::string* err = nullptr);

    EngineMetrics metrics() const;
    std::string telemetry_json(const std::string& wall_utc) const;
    bool has_ready_work(uint64_t elapsed_ms) const;

    // Accessors for Wave C integrated assays
    SlabStore& slab_store() { return *slab_store_; }
    AssociationStore& assoc_store() { return *assoc_store_; }
    A3BridgeStore& a3_store() { return *a3_store_; }
    DispositionStore& disp_store() { return *disp_store_; }
    RendezvousIndex& rdv_index() { return *rdv_index_; }
    EvidenceMatcher& matcher() { return *matcher_; }
    DevWorld& world() { return *world_; }
    ModulationController& mod_ctrl() { return *mod_ctrl_; }
    DeficitLaneAllocator& lane_alloc() { return *lane_alloc_; }
    LawRegistry& law_registry() { return *law_reg_; }
    ModelBank& model_bank() { return *model_bank_; }
    OrganHub& organ_hub() { return *organ_hub_; }
    GcLaw& gc_law() { return *gc_law_; }
    E0Law& e0_law() { return *e0_law_; }
    FmSelfModPredictor& fm_predictor() { return *fm_pred_; }
    TrajectoryHistoryTable& traj_history() { return *traj_hist_; }
    GroupHistoryIndex& group_history() { return *grp_hist_; }
    ScopeStore& scope_store() { return *scope_store_; }
    RelationStore& relation_store() { return *relation_store_; }
    EpistemicRevisionStore& revision_store() { return *revision_store_; }
    const ScopeStore& scope_store() const { return *scope_store_; }
    const RelationStore& relation_store() const { return *relation_store_; }
    const EpistemicRevisionStore& revision_store() const { return *revision_store_; }
    const DevWorldC02* c02_world() const { return c02_world_.get(); }
    SemanticMicroscope& microscope() { return *microscope_; }
    CheckpointStore& ckpt_store() { return *ckpt_store_; }
    SampleStore& sample_store() { return *sample_store_; }
    std::vector<FrontierDesc> snapshot_frontiers() const;
    size_t pending_gc_eval_count() const;
    size_t pending_action_eval_count() const;
    bool initialized() const { return initialized_; }

private:
    friend struct ContinuumEngineTestPeer;
    struct InFlightBatch {
        AsyncBatchHandle                 handle;
        PreparedWorkQueueDescriptor      desc;
        std::vector<size_t>              frontier_indices;
        std::vector<PreparedContextItem> items;
        std::vector<ContextWatermarks>   wms;
        std::vector<ContextRecipe>       recipes;
        std::vector<uint64_t>            ctx_sigs;
        std::vector<std::shared_ptr<const ModelPackage>> model_pkgs;
        std::vector<std::array<float, V4_F1_BASE_DIM>>   f1_bases;
        std::vector<uint8_t>             has_f1_base;
        std::vector<SlabReadLease>       leases;
        uint32_t                         out_slab_id = V4_NO_SLOT;
        uint32_t                         out_offset  = 0;
        std::vector<BatchOutputItem>     outs;
        BatchProfileStats                stats;
        bool                             active = false;
    };

    struct PendingModelUpload {
        std::shared_ptr<const ModelPackage> pkg;
        bool                                preserve_slot = false;
    };

    void start_workers();
    void stop_workers();
    void index_worker_loop();
    void learn_worker_loop();
    void ckpt_worker_loop();
    void parallel_for_chunks(size_t total, const std::function<void(size_t, size_t)>& fn) const;

    void register_default_laws();
    bool ensure_write_slab(uint64_t now_ms, uint32_t need_rows, uint32_t& out_slab_id, std::string* err);
    bool sync_slab_delta_to_backend(uint32_t slab_id, std::string* err);
    void ingest_world_packets(uint64_t lifetime_ms, std::string* err);
    void finalize_inflight_batch(InFlightBatch& fb, uint64_t lifetime_ms, std::string* err);
    void seal_prospective_commitment(const ContextRecipe& recipe,
                                     const ContextWatermarks& wm,
                                     PredLaw pred_law,
                                     const float pred_z[V4_DIM],
                                     float mode_disp,
                                     uint64_t ctx_sig,
                                     uint64_t target_track_hint,
                                     uint64_t anchor_sim_ms,
                                     uint64_t lifetime_ms,
                                     bool is_shadow = false);
    void maybe_revive_dormant(uint64_t lifetime_ms, const ObservationPacket& obs, ActId trig_act, const PhysHint& trig_hint);
    void on_native_acq_observe(const OccurrenceMeta& om, const float z256[V4_DIM], uint64_t lifetime_ms);
    void on_native_acq_evidence(const EvidenceRecord& ev);
    void serialize_native_acq_state(std::vector<uint8_t>& out) const;
    bool deserialize_native_acq_state(const uint8_t* data, size_t len);
    void serialize_silence_consol_state(std::vector<uint8_t>& out) const;
    bool deserialize_silence_consol_state(const uint8_t* data, size_t len);
    bool load_organ_hints_jsonl(const std::string& path, std::string* err);
    void ingest_organ_hints_step(uint64_t lifetime_ms);
    void run_silence_consolidation_step(uint64_t lifetime_ms);
    void process_evidence_and_learn_step(uint64_t now_ms);
    void run_learner_fit(uint64_t now_ms);
    void publish_pending_models_if_idle();
    ModelBankSnapshot snapshot_published_models() const;
    std::shared_ptr<const CheckpointPayload> capture_checkpoint_payload(uint64_t now_wall_ms) const;
    bool persist_checkpoint_payload(const CheckpointPayload& p, bool force, std::string* err);
    void enqueue_checkpoint_async(uint64_t now_wall_ms, bool force);
    void serialize_frontiers(std::vector<uint8_t>& out) const;
    bool deserialize_frontiers(const uint8_t* data, size_t len);
    bool apply_restored_payload(const RestoreResult& rr, std::string* err = nullptr);
    uint64_t lookup_regime_key(uint64_t track_hint, TrajId traj_id) const;
    void bind_regime_key(uint64_t track_hint, TrajId traj_id, uint64_t rk);

    void init_s4();
    void step_s4_organs_and_initiative(uint64_t lifetime_ms,
                                       const std::vector<ObservationPacket>& released_obs);
    void eval_frontier_native_shadow(const FrontierDesc& fd,
                                     uint64_t lifetime_ms,
                                     float out_pred_z[V4_DIM]);
    void resolve_pending_s4_outcomes(uint64_t lifetime_ms,
                                     const ObservationPacket& obs,
                                     ActId obs_act_id);
    void expire_or_censor_pending_s4(uint64_t lifetime_ms, bool force_censor_all);
    void serialize_pending_s4(std::vector<uint8_t>& io_gc_blob) const;
    void deserialize_pending_s4(const uint8_t* data, size_t len, bool is_fork, uint64_t downtime_elapsed_ms = 0);
    uint64_t compute_ctx_sig(const float z[V4_DIM],
                             const float* z_prev,
                             OccRole role,
                             uint8_t member_role = 0,
                             uint8_t depicted_hint = 0) const;

    EngineConfig                          cfg_;
    bool                                  initialized_ = false;
    std::unique_ptr<IBatchBackend>        backend_;
    GeometryProfile                       geom_;

    std::unique_ptr<SlabStore>            slab_store_;
    std::unique_ptr<TrajectoryHistoryTable> traj_hist_;
    std::unique_ptr<GroupHistoryIndex>    grp_hist_;
    std::unique_ptr<ScopeStore>           scope_store_;
    std::unique_ptr<RelationStore>        relation_store_;
    std::unique_ptr<EpistemicRevisionStore> revision_store_;
    std::atomic<bool>                     inhibit_endogenous_prop_{false};
    std::unique_ptr<AssociationStore>     assoc_store_;
    std::unique_ptr<A3BridgeStore>        a3_store_;
    std::unique_ptr<ActivitySilentTrace>  activity_silent_;
    uint64_t                              last_ast_sweep_ms_ = 0;
    std::unique_ptr<SignificanceField>    significance_field_;
    uint64_t                              last_sig_sweep_ms_ = 0;
    uint64_t                              last_metabolic_sweep_us_ = 0;
    uint64_t                              c12_env_time_ms_ = 0; // C12 (I129d): passive quantized external time (<= 1 Hz, never triggers sweeps)
    uint64_t                              last_obs_ingested_count_ = 0;
    uint64_t                              last_real_obs_sim_ms_ = 0;
    uint64_t                              last_real_obs_lifetime_ms_ = 0;
    uint64_t                              last_c05_inquiry_ms_ = 0;
    uint64_t                              last_c06_expr_ms_ = 0;
    uint64_t                              c05_inquiry_rng_ = 0xC051A712ULL;
    uint32_t                              last_c02_item_idx_ = 0u;
    bool                                  has_last_c02_z_ = false;
    float                                 last_c02_z256_[V4_DIM]{};
    std::unique_ptr<LookChannel>          c05_look_channel_;
    void maybe_revive_dormant_endogenous(uint64_t lifetime_ms, const RetroRevivalResult& rev);
    std::unique_ptr<DispositionStore>     disp_store_;
    std::unique_ptr<RendezvousIndex>      rdv_index_;
    std::unique_ptr<ContextBuilder>       ctx_builder_;
    std::unique_ptr<ModulationController> mod_ctrl_;
    std::unique_ptr<DeficitLaneAllocator> lane_alloc_;
    std::unique_ptr<LawRegistry>          law_reg_;
    std::unique_ptr<SampleStore>          sample_store_;
    std::unique_ptr<ModelBank>            model_bank_;
    std::unique_ptr<LearnerRidge>         learner_;
    std::unique_ptr<RepH1>                rep_h1_;
    std::unique_ptr<CheckpointStore>      ckpt_store_;
    std::unique_ptr<DevWorld>             world_;
    std::unique_ptr<DevWorldC02>          c02_world_;
    std::unique_ptr<EvidenceMatcher>      matcher_;
    std::unique_ptr<OrganHub>             organ_hub_;
    std::unique_ptr<OrganEventsLogger>    organ_events_;
    std::unique_ptr<GcLaw>                gc_law_;
    std::unique_ptr<E0Law>                e0_law_;
    std::unique_ptr<FmSelfModPredictor>   fm_pred_;
    std::unique_ptr<SemanticMicroscope>   microscope_;

    // Eventual-consistency bounded-staleness per-trajectory cold retrieval cache
    struct TrajColdCacheEntry {
        float                          z_head[V4_DIM]{};
        GeometryKey                    geom{};
        uint64_t                       cached_ms   = 0ULL;
        uint32_t                       reuse_count = 0u;
        std::vector<ColdWindowSummary> hits;
    };
    std::unordered_map<uint64_t, TrajColdCacheEntry> traj_cold_cache_;

    // Async worker threads & bounded queues
    std::atomic<bool>              workers_stop_{false};
    std::thread                    index_thread_;
    std::thread                    learn_thread_;
    std::thread                    ckpt_thread_;
    // Reusable bounded CPU preparation worker pool (main thread participates as worker 0)
    struct PrepPool {
        std::vector<std::thread>                workers;
        mutable std::mutex                      mu;
        mutable std::condition_variable         cv_start;
        mutable std::condition_variable         cv_done;
        uint64_t                                epoch      = 0ULL;
        size_t                                  total_work = 0u;
        size_t                                  active_workers = 0u;
        size_t                                  remaining  = 0u;
        bool                                    stop       = false;
        const std::function<void(size_t, size_t)>* cur_fn  = nullptr;
        uint32_t                                num_threads = 1u;
    };
    mutable PrepPool               prep_pool_;
    std::mutex                     obs_q_mu_;
    std::deque<PendingObsItem>     obs_evidence_q_;
    std::mutex                               ckpt_q_mu_;
    std::condition_variable                  ckpt_cv_;
    std::shared_ptr<const CheckpointPayload> ckpt_pending_payload_;
    bool                                     ckpt_pending_force_ = false;
    bool                                     ckpt_in_flight_     = false;
    std::mutex                               ckpt_write_mu_;  // single authoritative disk writer/rotator

    mutable std::mutex             stats_mu_;
    mutable std::mutex             frontiers_mu_;
    mutable std::mutex             backend_upload_mu_;

    // Wave 5/6: Versioned device-resident GPU SignificanceField snapshot with controlled staleness
    uint64_t                       last_gpu_sig_ver_ = 0ULL;
    uint64_t                       last_gpu_sig_sync_ms_ = 0ULL;
    uint64_t                       gpu_sig_uploads_ = 0ULL;
    uint64_t                       gpu_sig_upload_bytes_ = 0ULL;
    DeviceSigBankSnapshot          gpu_sig_snap_scratch_{};

    std::vector<ObservationPacket> pending_world_pkts_;
    std::vector<FrontierDesc>      frontiers_;
    static constexpr size_t        kMaxDormantFrontiers = 512u;
    std::deque<FrontierDesc>       dormant_frontiers_;       // PI Advisory: non-destructive dormant pool outside hot schedule
    std::unordered_map<uint64_t, size_t> frontier_idx_by_traj_; // PI Advisory: O(1) frontier lookup by traj_id hash

    // Wave 3/4: Coexisting epistemic inquiry stream identity & lifetime-independent cross-stream audit ring
    TrajId                         c05_epistemic_traj_id_{};
    ActId                          c05_epistemic_head_act_id_{};
    GroupId                        c05_epistemic_group_id_{};
    static constexpr size_t        kMaxEpistemicActRing = 4096u;
    std::deque<uint64_t>           c05_epistemic_act_ring_;
    std::unordered_set<uint64_t>   c05_epistemic_act_hashes_;
    void record_epistemic_act_hash(uint64_t h) {
        if (c05_epistemic_act_hashes_.insert(h).second) {
            c05_epistemic_act_ring_.push_back(h);
            while (c05_epistemic_act_ring_.size() > kMaxEpistemicActRing) {
                c05_epistemic_act_hashes_.erase(c05_epistemic_act_ring_.front());
                c05_epistemic_act_ring_.pop_front();
            }
        }
    }

    void rebuild_frontier_index_locked() {
        frontier_idx_by_traj_.clear();
        frontier_idx_by_traj_.reserve(frontiers_.size() * 2u + 16u);
        for (size_t i = 0; i < frontiers_.size(); ++i) {
            if (frontiers_[i].traj_id.valid()) {
                frontier_idx_by_traj_[hash_logical_id(frontiers_[i].traj_id.id)] = i;
            }
        }
    }
    FrontierDesc* find_frontier_locked(const TrajId& tid) {
        if (!tid.valid()) return nullptr;
        if (frontier_idx_by_traj_.size() != frontiers_.size()) rebuild_frontier_index_locked();
        auto it = frontier_idx_by_traj_.find(hash_logical_id(tid.id));
        if (it != frontier_idx_by_traj_.end() && it->second < frontiers_.size() &&
            frontiers_[it->second].traj_id == tid) {
            return &frontiers_[it->second];
        }
        // Fallback once on hash collision or external mutation, then resync map
        for (size_t i = 0; i < frontiers_.size(); ++i) {
            if (frontiers_[i].traj_id == tid) {
                frontier_idx_by_traj_[hash_logical_id(tid.id)] = i;
                return &frontiers_[i];
            }
        }
        return nullptr;
    }
    void archive_parked_frontiers_locked() {
        bool any_parked = false;
        for (const auto& f : frontiers_) {
            if (f.status == FrontierStatus::PARKED) { any_parked = true; break; }
        }
        if (!any_parked) return;
        std::vector<FrontierDesc> hot;
        hot.reserve(frontiers_.size());
        for (auto& f : frontiers_) {
            if (f.status == FrontierStatus::PARKED) {
                dormant_frontiers_.push_back(std::move(f));
                while (dormant_frontiers_.size() > kMaxDormantFrontiers) {
                    dormant_frontiers_.pop_front();
                }
            } else {
                hot.push_back(std::move(f));
            }
        }
        frontiers_.swap(hot);
        rebuild_frontier_index_locked();
    }
    struct RevivalProv {
        uint8_t  origin_kind = 0u;  // 1=rdv_dormant, 2=cmod_endo_retro
        bool     from_deep   = false;
        uint64_t source_seq  = 0ULL; // matched parked frontier's head_release_seq
        float    sim         = 0.0f;
        uint64_t cue_seq     = 0ULL; // C05: exact revived DormantCue release_seq genealogy
    };
    struct TrajProvKey {
        uint64_t ns_epoch  = 0ULL;
        uint64_t local_seq = 0ULL;
        bool operator==(const TrajProvKey& o) const {
            return ns_epoch == o.ns_epoch && local_seq == o.local_seq;
        }
    };
    struct TrajProvKeyHash {
        size_t operator()(const TrajProvKey& k) const noexcept {
            return std::hash<uint64_t>{}(k.ns_epoch) ^ (std::hash<uint64_t>{}(k.local_seq) * 0x9E3779B97F4A7C15ULL);
        }
    };
    static constexpr size_t kMaxRevivalProv = 512u;
    std::unordered_map<TrajProvKey, RevivalProv, TrajProvKeyHash> revival_prov_by_traj_;
    std::deque<TrajProvKey> revival_prov_order_;
    void record_revival_prov(const TrajId& tid, const RevivalProv& prov) {
        const TrajProvKey key{tid.id.ns_epoch, tid.id.local_seq};
        auto it = revival_prov_by_traj_.find(key);
        if (it != revival_prov_by_traj_.end()) {
            it->second = prov;
            return;
        }
        while (revival_prov_order_.size() >= kMaxRevivalProv) {
            revival_prov_by_traj_.erase(revival_prov_order_.front());
            revival_prov_order_.pop_front();
        }
        revival_prov_by_traj_.emplace(key, prov);
        revival_prov_order_.push_back(key);
    }
    std::vector<uint32_t>          slab_synced_len_;
    std::unordered_set<uint64_t>   applied_credits_;
    std::vector<uint64_t>          wait_winners_;
    std::vector<uint64_t>          abandoned_waits_;
    std::vector<uint8_t>           pending_model_upload_;
    bool has_any_inflight() const { return !inflight_order_.empty(); }
    bool has_pending_model_uploads() const;
    void release_inflight_slot_reservations(uint32_t slot);

    static constexpr uint32_t      kMaxInFlightSlots = 2u;
    InFlightBatch                  inflight_[kMaxInFlightSlots];
    std::deque<uint32_t>           inflight_order_;
    std::unordered_set<uint64_t>   inflight_traj_keys_;
    std::vector<size_t>            due_idx_scratch_;
    std::vector<uint32_t>          ref_slabs_scratch_;
    mutable std::mutex             sample_store_mu_;
    mutable std::mutex             model_bank_mu_;
    mutable std::mutex             model_upload_mu_;
    std::deque<PendingModelUpload> model_upload_q_;
    std::unordered_map<uint64_t, std::shared_ptr<const ModelPackage>> pending_candidates_by_regime_;
    std::vector<std::shared_ptr<const ModelPackage>> resident_slot_pkgs_;
    uint64_t                       model_publication_gen_ = 0ULL;
    std::atomic<uint32_t>          next_model_pkg_id_{1u};
    std::atomic<uint32_t>          next_h_version_{1u};

    ProfileId                      prof_p0_, prof_p1_, prof_p2a_, prof_p2b_;
    ProfileId                      prof_c0_, prof_c1_, prof_c2_;
    ProfileId                      prof_t0_, prof_t1_, prof_cad0_;
    uint64_t                       native_regime_key_   = 0;
    static constexpr size_t        kMaxRegimeBindings   = 4096u;
    mutable std::mutex             regime_mu_;
    std::unordered_map<uint64_t, uint64_t> track_regime_key_;
    std::unordered_map<uint64_t, uint64_t> traj_regime_key_;
    size_t                         regime_fit_cursor_   = 0;
    float                          disp_ema_            = 0.0f;
    float                          recall_hit_ema_      = 0.0f;
    float                          inquiry_rate_ema_    = 0.0f;
    float                          overload_ema_        = 0.0f;
    uint64_t                       last_mod_tick_ms_    = 0;
    uint64_t                       prev_rdv_dropped_    = 0;
    uint64_t                       obs_q_drops_         = 0;
    std::atomic<uint32_t>          lane_prop_budget_{16u};
    std::atomic<uint32_t>          lane_idx_budget_{64u};
    std::atomic<uint32_t>          lane_learn_budget_{32u};
    std::atomic<uint32_t>          lane_revive_budget_{2u};
    std::unordered_map<uint64_t, std::array<float, V4_DIM>> last_rdv_z_by_traj_;
    uint32_t                       active_write_slab_   = V4_NO_SLOT;
    uint32_t                       output_slab_id_      = V4_NO_SLOT;
    uint64_t                       next_batch_id_       = 1ULL;
    uint64_t                       last_world_sim_ms_   = 0;
    uint64_t                       last_rel_seq_        = 0;
    uint64_t                       last_ckpt_ms_        = 0;
    uint64_t                       last_silence_consol_ms_ = 0;
    uint64_t                       silence_sham_rng_    = 0x511E4C35EEDULL;
    std::unordered_set<uint64_t>   silence_consol_seen_pairs_;
    std::atomic<uint64_t>          last_learn_accepted_{0};
    uint64_t                       lifetime_offset_ms_  = 0;
    size_t                         sched_cursor_        = 0;
    uint64_t                       last_s4_ms_          = 0;
    uint64_t                       last_action_ms_      = 0;
    uint64_t                       last_step_elapsed_ms_ = 0;
    uint64_t                       sim_clock_ms_        = 0;
    std::atomic<uint64_t>          current_lifetime_ms_{0ULL};
    std::atomic<uint64_t>          current_sim_ms_{0ULL};
    std::mutex                     learn_fit_mu_;
    uint32_t                       pending_fm_action_   = 0;
    uint64_t                       ctx_sig_at_action_   = 0;
    float                          m_at_action_[V4_M_DIM]{};
    std::atomic<float>             pred_err_ema_{0.25f};
    float                          prev_m_for_fm_[V4_M_DIM]{};
    double                         fm_err_sum_          = 0.0;
    uint64_t                       fm_err_cnt_          = 0;
    struct PendingOrganResp {
        OrganResponse       resp;
        uint8_t             retry_count = 0;
        bool                has_bundle  = false;
        SemanticReplyBundle bundle;
        uint32_t            cap_id      = 1u;
    };
    struct PendingGcEval {
        uint64_t    eval_id            = 0;
        IntentId    intent_id;
        uint64_t    wait_generation    = 0;
        TrajId      traj_id;
        ActId       pre_head_act_id;
        ActId       query_result_act_id;
        uint64_t    track_hint         = 0;
        uint64_t    ctx_sig            = 0;
        uint64_t    as_of_release_seq  = 0;
        uint64_t    created_ms         = 0;
        uint64_t    deadline_ms        = 0;
        DispatchArm arm                = DispatchArm::NOOP;
        uint8_t     organ_kind         = 1;
        uint8_t     has_query_result   = 0;
        uint8_t     has_aug_pred       = 0;
        uint8_t     was_refused_or_to  = 0;
        uint32_t    cap_id             = 1u;
        float       propensity         = 0.5f;
        float       features[V4_GC_FEAT_DIM]{};
        float       z_pre_head[V4_DIM]{};
        float       z_shadow_noop[V4_DIM]{};
        float       z_query_result[V4_DIM]{};
        float       z_aug_pred[V4_DIM]{};
    };
    struct PendingActionEval {
        uint64_t eval_id            = 0;
        IntentId intent_id;
        TrajId   traj_id;
        ActId    source_act_id;
        uint64_t track_hint         = 0;
        uint64_t ctx_sig            = 0;
        uint64_t as_of_release_seq  = 0;
        uint64_t issued_lifetime_ms = 0;
        uint64_t issued_sim_ms      = 0;
        uint64_t deadline_ms        = 0;
        uint32_t action_code        = 0;
        uint32_t candidate_action   = 1;
        uint8_t  is_scripted        = 0;
        float    propensity         = 0.5f;
        float    err_before         = 0.25f;
        float    m_before[V4_M_DIM]{};
        float    desire_dir[V4_M_DIM]{};
        float    z_shadow_pred[V4_DIM]{};
    };

    mutable std::mutex                  s4_eval_mu_;
    std::deque<PendingOrganResp>        pending_organ_resps_;
    std::deque<PendingGcEval>           pending_gc_evals_;
    std::deque<PendingActionEval>       pending_action_evals_;
    uint64_t                            next_s4_eval_id_     = 1ULL;
    size_t                              s4_branch_cursor_    = 0;

    struct TrackObsSnap {
        ActId         act_id;
        GroupId       group_id;
        uint64_t      source_time_ms = 0;
        uint64_t      release_seq    = 0;
        uint64_t      regime_key     = 0;
        uint32_t      time_domain_id = 1u;
        uint8_t       scope_kind     = 0u;
        float         z_256[V4_DIM]{};
        float         base_f1[V4_F1_BASE_DIM]{};
        ContextRecipe recipe{};
        uint8_t       has_recipe     = 0;
    };
    std::unordered_map<uint64_t, TrackObsSnap> last_track_obs_;

    uint64_t                       cos_err_count_       = 0;
    double                         cos_err_sum_         = 0.0;
    uint64_t                       p0_err_cnt_          = 0;
    double                         p0_err_sum_          = 0.0;
    uint64_t                       p1_err_cnt_          = 0;
    double                         p1_err_sum_          = 0.0;
    uint64_t                       p2_err_cnt_          = 0;
    double                         p2_err_sum_          = 0.0;
    uint64_t                       sel_pol_err_cnt_     = 0;
    double                         sel_pol_err_sum_     = 0.0;
    uint64_t                       disp_count_          = 0;
    double                         disp_sum_            = 0.0;
    uint64_t                       win_start_ms_        = 0;
    uint64_t                       win_items_           = 0;
    std::atomic<float>             last_matched_err_{-1.0f};
    size_t                         microscope_cursor_   = 0;

    // Bounded quantile ring buffers for batch size & ready-queue depth (zero heap churn)
    static constexpr size_t        kHistRingCap = 1024u;
    uint32_t                       batch_size_ring_[kHistRingCap]{};
    size_t                         batch_size_ring_n_   = 0;
    size_t                         batch_size_ring_pos_ = 0;
    uint32_t                       ready_q_ring_[kHistRingCap]{};
    size_t                         ready_q_ring_n_      = 0;
    size_t                         ready_q_ring_pos_    = 0;
    uint64_t                       last_step_idle_wall_ms_ = 0;
    bool                           has_last_step_idle_wall_ = false;

    void record_batch_size_sample(uint32_t bsz);
    void record_ready_queue_sample(uint32_t qd);
    void update_quantile_metrics_locked();

    // Track 2b: Native experience-driven source reliability & revision acquisition state.
    struct NativeAcqSourceState {
        float    err_ema        = 0.25f;
        float    trust          = 0.5f;
        uint64_t obs_count      = 0;
        uint64_t evid_count     = 0;
        uint64_t contradict_cnt = 0;
    };
    struct NativeAcqObsEntry {
        ActId    act_id;
        GroupId  group_id;
        ScopeId  scope_id;
        uint64_t source_id_hash = 0;
        uint64_t release_seq    = 0;
        uint64_t sim_time_ms    = 0;
        float    trust_at_obs   = 0.5f;
        float    z256[V4_DIM]{};
    };
    mutable std::mutex                                 native_acq_mu_;
    std::unordered_map<uint64_t, NativeAcqSourceState> native_acq_sources_;
    std::unordered_map<uint64_t, NativeAcqObsEntry>    native_acq_last_by_group_;
    std::unordered_map<uint64_t, NativeAcqObsEntry>    native_acq_last_by_track_;
    uint64_t                                           native_acq_seq_ = 1ULL;

    // Track 2c: Attributed prefix-only organ hints JSONL queue & counters.
    struct OrganRelHintItem {
        RelAssessmentRole role               = RelAssessmentRole::NEUTRAL_ASSERT;
        float             confidence         = 0.5f;
        uint64_t          target_release_seq = 0;
    };
    struct OrganHintEntry {
        uint64_t                      public_release_seq = 0;
        ScopeKind                     scope_kind         = ScopeKind::UNKNOWN;
        float                         confidence         = 0.5f;
        uint64_t                      source_id_hash     = 0;
        std::vector<OrganRelHintItem> rel_hints;
        bool                          ingested           = false;
    };
    mutable std::mutex          organ_hints_mu_;
    std::vector<OrganHintEntry> organ_hints_;
    uint64_t                    organ_hint_rel_seq_ = 1ULL;

    EngineMetrics                  metrics_;
};

}  // namespace v4
