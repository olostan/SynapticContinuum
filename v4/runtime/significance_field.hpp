#pragma once
// SynapticContinuum V4 — Campaign 04 (Reopened) Unified SignificanceField (V4SF v2):
//   1. Content-conditioned significance/concern prototypes (CMod) separating priority (sig),
//      epistemic credibility (cred), and cadence-invariant habituation (hab).
//   2. Bi-directional Gated Delta Fast-Weights (W_fwd, W_rev) + Direct-256D Retrograde
//      Residual Memory (W_endo_256[256x64], eliminating L_up blur!).
//   3. Two-timescale Hot-64 + Budgeted Deep-1024 Associative Reservoir (strictly O(1) K=64
//      probe budget per silence sweep, breaking the 64-cue ring ceiling!).
//   4. Native revision-free epistemic conflict discovery (Familiarity x Pred-Residual).
//   5. GPU-native, warp-uniform Learned Heterogeneous Law Router (MetaLawRouter, Theta[6x10]
//      updated online via unbiased contextual Hedge from actual prospective outcomes!).
//   6. Strictly partitioned by (scope_bucket(scope_kind), time_domain_id); full V4SF v2
//      serialization + fail-closed restore + surgical part-specific transplants.

#include "../common/v4_types.hpp"
#include "../common/v4_sig_device.hpp"
#include "reflective_interest_field.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace v4 {

enum class SigLawMode : uint8_t {
    OFF           = 0,  // Disabled (exact C03.5 baseline behavior)
    CMOD_BIAST    = 1,  // Law L1: Content-Conditioned Concerns + Bi-Directional Gated Delta AST
    LATENT_INTERP = 2,  // Law L2: Gershman Latent-Cause Situational Interpretation
    HYBRID_DYN    = 3,  // Law L3: Static/heuristic Hybrid (BiAST+CMod + LatentInterp)
    SHAM_CMOD     = 4,  // Control: Compute-matched random concern direction / random retrograde target
    META_AUTO     = 5,  // Law L4: Self-learned MetaLawRouter over L=6 heterogeneous operators!
    META_SHAM     = 6   // Control: MetaLawRouter with shuffled internal condition vector
};

enum class SigTransplantPart : uint8_t {
    FULL               = 0,  // Entire SignificanceField state
    WENDO_ONLY         = 1,  // Surgical: ONLY W_endo_256 fast retrograde matrix
    CONCERNS_ONLY      = 2,  // Surgical: ONLY CMod concern prototypes
    CAUSES_ONLY        = 3,  // Surgical: ONLY LatentInterp causes
    ENDO_ALL           = 4,  // Combined: W_endo_256 + concerns + causes
    META_ONLY          = 5,  // Surgical: ONLY learned MetaLawRouter Theta[6x14]
    DISP_LOCAL_M_ONLY  = 6,  // C06 Surgical: ONLY local assembly m_fast/m_slow/m_hist dispositions
    DISP_RECEPTORS_ONLY = 7, // C06 Surgical: ONLY learned receptor vectors rec_r
    DISP_COUPLING_ONLY = 8,  // C06 Surgical: ONLY cross-assembly C_couple matrix
    DISP_WIDE_ONLY     = 9,  // C06 Surgical: ONLY wider collective field M_wide
    BILIN_OPS_ONLY     = 10  // C09 Surgical: ONLY acquired bilinear operators + commutator J
};

// C06: Competing architectural laws for functional disposition & multiscale reciprocal organization
enum class DispositionLaw : uint8_t {
    OFF             = 0,  // C05 V4SF v4 baseline (zero disposition modulation)
    GLOBAL_ONLY     = 1,  // Control 1: bank-global 4D momentum vector M_wide only (no local m_k, no receptors)
    RECEPTOR_ONLY   = 2,  // Control 2: learned per-assembly receptors r_k reading global M_wide (no local m_k, no C_jk)
    MULTISCALE_FULL = 3,  // Candidate: overlapping assemblies + dual-timescale local m_k + m_hist + r_k + M_wide + C_jk
    SHAM_DISP       = 4   // Control 3: compute-matched permuted/random disposition & coupling
};

// C05 Wave 2: Competing native laws for recognizing informative inquiry observations
// WITHOUT any external correctness/hit signal!
enum class InfoGainLaw : uint8_t {
    RELEVANCE_NOVELTY = 0, // NativeInfoGain = Relev(z_obs, concern) * Novelty(z_obs) * (1 + dH)
    LEARNING_PROGRESS = 1, // Oudeyer-Kaplan: pre-update error minus post-1-step error
    PURE_SURPRISE     = 2, // Itti-Baldi baseline: raw forward prediction error
    ORACLE_EXTERNAL   = 3  // External-label comparator ONLY (upper bound)
};

constexpr uint32_t kSigMetaOps     = 6u;  // 0=INERT, 1=ROUTINE, 2=ASSOC, 3=RETRO, 4=LATENT, 5=EXPLORE
constexpr uint32_t kSigDispDim     = 4u;  // C06: 4D unnamed functional disposition coordinates
constexpr uint32_t kSigMetaCond    = 14u; // C06: 10D C05 internal condition + 4D evoked disposition
constexpr size_t   kSigMaxAssemblies = 12u; // C06: overlapping dynamic assemblies (Simmball/reciprocal field)

struct SignificanceConfig {
    SigLawMode mode               = SigLawMode::OFF;
    DispositionLaw disp_law       = DispositionLaw::OFF; // C06: competing disposition / multiscale organization laws
    ReconLaw   c07_recon_law      = ReconLaw::OFF;       // C07: sustained dormant interests & predictive reconsideration
    bool       c07_phase_ctc      = false;               // C07 Wave 15 (I63): supercritical Kuramoto phase-gated CTC renewal
    bool       c07_adj_rel        = false;               // C07 Wave 20 (I64A): endogenous Gen-1 change-vector & Gen-2 analogy synthesis
    bool       c08_self_dev       = false;               // C08 (I66+I67+I68): first-class temporal operators + local subspace geometry + calibrated recon
    bool       c08_op_sham        = false;               // C08 causal control: random orthonormal sham operators & subspaces
    bool       c08_calibrated_recon = false;             // C08 (I68): evidence-deduplicated fixed-point reconsideration (zero repeat drift)
    bool       c09_func_geom      = false;               // C09 (I76+I77+I78): Active Functional Geometry — bilinear ops, Phi(x) lens, commutator J, sparse durable readout, async local rest & merge
    bool       c09_op_sham        = false;               // C09 causal control: random orthonormal sham bilinear operators & Phi(x) lens
    bool       c10_learned_epist_disp = false;           // C10 (I94): plastic 3-stance epistemic disposition (ASK_NOW / WAIT_INTERNAL / ABSTAIN_QUIET) with LC-NE surprise modulation
    bool       c11_reflective         = false;           // C11 (I104+I105): endogenous predictive interference, physical-time SHY, novelty/turnover separation & work-driven earned quiet
    bool       c11_allow_v16_migration = false;          // C11 (I107): explicit opt-in audited V4SF v16 -> v17 developmental migration (never silent!)
    bool       c12_self_transform     = false;           // C12 (I121+I123): STC/RAF catalytic law propagation, Huber-robust OOF, native 256D c_sep_256, live Regime-2 inadequacy & level-crossing strange-loop re-opening
    bool       c12_disable_catalysis  = false;           // C12 causal ablation: disable I121 catalytic law propagation while keeping I123 strange loop
    bool       sever_coupling     = false; // C06 causal ablation: sever cross-assembly C_jk while keeping local m_k
    bool       freeze_disposition = false; // C06 causal ablation: freeze disposition updates post-fork
    float      expr_threshold     = 0.28f; // C06: native prelinguistic expressive event threshold (below => quiet)
    bool       inhibit_silence    = false;  // Control: disable retrograde silence sweeps
    bool       freeze_meta_router = false;  // Control: use acquired Theta without post-fork updates
    bool       enable_native_conflict = true; // Native Familiarity x PredErr conflict discovery
    bool       enable_deep_reservoir  = true; // Hot-64 + Budgeted Deep-1024 associative reservoir
    bool       use_full256_proj       = true; // C05: full-256D orthonormal 4-fold Hadamard proj (vs z[0..63] trunc)
    bool       enable_tension_dynamics = true; // C05: open epistemic tension persistence, closure & satiation
    bool       enable_metaplasticity  = true; // C05: continuity-weighted MetaLawRouter + learned eta/hab modulation
    float      inquiry_threshold      = 0.22f; // C05: native inquiry urgency threshold (below => legitimate quiet)
    InfoGainLaw info_gain_law         = InfoGainLaw::RELEVANCE_NOVELTY; // C05 Wave 2: zero-oracle info recognition
    float      info_gain_threshold    = 0.20f; // C05 Wave 2: threshold separating informative discovery vs empty check
    float      alpha_fwd          = 0.995f;
    float      alpha_rev          = 0.996f;
    float      alpha_endo         = 0.996f;
    float      eta_fwd            = 0.72f;
    float      eta_rev            = 0.72f;
    float      eta_endo           = 0.85f;
    float      eta_cross_traj     = 0.35f;
    float      eta_meta           = 0.45f;
    float      meta_temp          = 0.70f;
    float      max_frob_norm      = 6.0f;
    float      max_endo_frob_norm = 12.0f;  // 256x64 direct retrograde norm cap
    float      hab_tau_sec        = 45.0f;
    float      retro_conf_floor   = 0.18f;
    float      priority_threshold = 0.18f;
    uint32_t   sham_seed          = 0xC04516F1u;
};

struct SignificanceStats {
    uint64_t obs_writes              = 0;
    uint64_t revision_updates        = 0;
    uint64_t native_conflicts        = 0;
    uint64_t retro_checks            = 0;
    uint64_t retro_sweeps            = 0;
    uint64_t retro_quiet_skips       = 0;
    uint64_t deep_revivals           = 0;
    uint64_t cross_traj_transfers    = 0;
    uint64_t cross_traj_rejects      = 0;
    uint64_t scope_domain_rejects    = 0;
    uint64_t meta_updates            = 0;
    uint64_t queries                 = 0;
    uint64_t query_hits              = 0;
    uint32_t active_concerns         = 0;
    uint32_t active_causes           = 0;
    uint32_t deep_reservoir_size     = 0;
    float    mean_active_sig         = 0.0f;
    float    w_rev_frob              = 0.0f;
    float    w_endo_frob             = 0.0f;
    float    meta_law_w[kSigMetaOps]{};  // Latest learned law mixture weights [INERT..EXPLORE]
    float    mean_open_tension       = 0.0f;  // C05: mean unresolved epistemic tension across active concerns
    float    meta_eta_scale          = 1.0f;  // C05: learned metaplastic plasticity gain multiplier
    float    meta_hab_scale          = 1.0f;  // C05: learned metaplastic habituation rate multiplier
    uint64_t tension_closures        = 0;     // C05: count of selective tension closures on resolving evidence
    uint64_t inquiry_proposals       = 0;     // C05: count of native content-bearing inquiry proposals
    uint64_t native_info_discoveries = 0;     // C05 Wave 2: zero-oracle informative observations recognized natively
    uint64_t native_empty_rejects    = 0;     // C05 Wave 2: uninformative observations rejected (IOR updated, no W_fwd pollution)
    uint64_t native_disengagements   = 0;     // C05 Wave 2: unresolvable threads cleanly disengaged to quiet
    uint64_t epist_law_updates       = 0;     // C05 Wave 6: native developmental updates to acquired theta_epist[3x4]
    uint32_t active_assemblies       = 0;     // C06: active overlapping dynamic assemblies
    float    wide_disp[kSigDispDim]{};        // C06: wider collective modulatory field M_wide[4]
    float    mean_hist_divergence    = 0.0f;  // C06: mean ||m_slow - m_hist|| across assemblies with preserved history
    float    mean_coupling_strength  = 0.0f;  // C06: mean |C_jk| across nonzero sparse cross-assembly links
    uint64_t reciprocal_cascades     = 0;     // C06: count of significant cross-assembly return modulations
    uint64_t endo_silence_cascades   = 0;     // C06 Wave 4: count of genuine silence-only cross-assembly reciprocal cascades
    uint64_t native_expr_events      = 0;     // C06: count of native prelinguistic expressive events emitted
    uint64_t native_expr_endo_synth  = 0;     // C06 Wave 4: count of expressive events carrying silence-synthesized payloads
    uint64_t native_expr_quiet_skips = 0;     // C06: count of legitimate silent abstentions on expression checks
    uint64_t c07_births              = 0;     // C07: sustained interests born from unresolved conflict
    uint64_t c07_wakes               = 0;     // C07: confidence-gated selective wake events
    uint64_t c07_recon_sweeps        = 0;     // C07: bounded reflective silence sweeps executed
    uint64_t c07_stance_flips        = 0;     // C07: endogenous stance reconsiderations (changes in winning hypothesis)
    uint64_t c07_settled             = 0;     // C07: cleanly settled interests
    uint64_t c07_disengaged          = 0;     // C07: cleanly disengaged (no-answer) interests
    uint64_t c07_endo_coll_wakes     = 0;     // C07 Wave 9: wakes from internal cross-trajectory collisions!
    uint64_t c07_ctc_bursts          = 0;     // C07 Wave 15 (I63): spontaneous phase-gated CTC synthesis bursts!
    uint64_t c07_ctc_bridges         = 0;     // C07 Wave 15 (I63): new C_couple bridges created via phase alignment!
    uint64_t c07_rel_gen1            = 0;     // C07 Wave 20 (I64A): synthesized Gen-1 relational change vectors (is_observed=0)
    uint64_t c07_rel_gen2            = 0;     // C07 Wave 20 (I64A): discovered Gen-2 cross-assembly analogies of change!
    uint64_t c07_rel_rev             = 0;     // C07 Wave 24 (I65A): signed reversals (-T) triggering Delta^(2) meta-surprise!
    uint64_t c08_ops_extracted       = 0;     // C08 (I66): temporally oriented operators extracted from observed transitions
    uint64_t c08_remote_awakenings   = 0;     // C08 (I66+I67): remote low-raw-cosine assembly links awakened via operator+subspace
    uint64_t c08_op_hyp_proposals    = 0;     // C08 (I68): endogenous hypotheses proposed to ReflectiveInterestField (is_observed=0)
    uint64_t c08_op_hyp_wins         = 0;     // C08 (I68): endogenous operator hypotheses winning against observed clues
    uint64_t c08_op_quiet_skips      = 0;     // C08: earned-quiet skips once operator extraction & application saturate
    uint64_t c08_op_pred_hits        = 0;     // C08: silence-time matured-operator writes into W_endo_256 (is_observed=0)
    uint64_t c08_comp_discoveries    = 0;     // C08 (I69): Regime-1 compositional/inverse grounded discoveries (is_observed=0)
    uint64_t c08_meta_ops            = 0;     // C08 (I70): Regime-2 2nd-order meta-operator grounded synthesis events (total events; unique durable discoveries tracked via c08_durable_slots)
    uint64_t c08_reframes            = 0;     // C08 (I69): Regime-2 geometric re-framing updates of local subspaces U_k
    uint64_t c08_rest_ticks          = 0;     // C08 (I69): Regime-3 legitimate self-regulated consolidation rest ticks
    float    c08_mod_ten             = 0.0f;  // C08 (I69): 4D reciprocal modulation — epistemic tension
    float    c08_mod_lp              = 0.0f;  // C08 (I69): 4D reciprocal modulation — learning progress
    float    c08_mod_sat             = 0.0f;  // C08 (I69): 4D reciprocal modulation — local satiation
    float    c08_mod_ap              = 0.0f;  // C08 (I69): 4D reciprocal modulation — metaregulatory aperture
    uint32_t c08_active_regime       = 0u;    // C08 (I69): dominant regime (0=concrete, 1=comp, 2=reframe/meta, 3=rest)
    uint64_t c08_novel_discoveries   = 0;     // C08 (I73): W_endo-novel grounded discoveries (known_cos < 0.38)
    uint64_t c08_rehearsals          = 0;     // C08 (I73): already-consolidated W_endo rehearsals (LP=0)
    uint64_t c08_mitosis_events      = 0;     // C08 (I72): live contrastive operator-induced assembly differentiations
    uint64_t c08_cond_ops            = 0;     // C08 (I72): conditional local operators unlocked inside miss sub-manifolds
    float    c08_reg_pref_0          = 0.0f;  // C08 (I71): nominal learned metaregulatory preference (Regime 0: Concrete)
    float    c08_reg_pref_1          = 0.0f;  // C08 (I71): nominal learned metaregulatory preference (Regime 1: Comp/Inv)
    float    c08_reg_pref_2          = 0.0f;  // C08 (I71): nominal learned metaregulatory preference (Regime 2: Morph/Meta)
    uint32_t c08_durable_slots       = 0u;    // C08 (I74): non-redundant durable structural slots in ConsolidatedTraceBank
    uint64_t c08_chained_discoveries = 0;     // C08 (I74): durable discoveries built by chaining earlier durable slots
    uint64_t c08_cross_region_wakes  = 0;     // C08 (I75): resting regions awakened by discoveries in another region
    float    c08_region_law_tv       = 0.0f;  // C08 (I75): mean pairwise TV divergence across per-region asm_theta_reg[k]
    uint32_t c08_regions_resting     = 0u;    // C08 (I75): instantaneous count of regions in asynchronous local rest
    uint32_t c09_bilin_ops           = 0u;    // C09 (I76): active bilinear domain-coupled operators (u_m v_m^T, is_observed=0)
    uint32_t c09_phi_dim             = 0u;    // C09 (I76): acquired functional coordinate dimension 2*M (0 at birth, grows in silence)
    uint64_t c09_comm_links          = 0;     // C09 (I77): grounded 2-hop operator-affordance commutator J[m,n] discoveries
    uint64_t c09_phi_recruits        = 0;     // C09 (I76): assembly recruitments shaped by Phi(x) functional coordinates
    uint64_t c09_bilin_pred_hits     = 0;     // C09 (I76): foreground inference queries using bilinear Phi prior
    uint64_t c09_durable_read_hits   = 0;     // C09 (I76): foreground inference queries reading sparse durable_bank
    uint64_t c09_region_merges       = 0;     // C09 (I78): dual-gated redundant-region merges preserving distinct roles
    float    c09_max_comm_j          = 0.0f;  // C09 (I77): strongest |J[m,n]| commutator coupling across active bilinear ops
    uint32_t c09_meta_phi_ops        = 0u;    // C09 (I79): active Stage-2 Meta-Phi nonlinear operators on Phi^(1) x Phi^(1)
    uint64_t c09_covariant_transports = 0;    // C09 (I80+I83): Polar/Procrustes partial-isometry transport events Q_new = P Q_old P^T
    float    c09_mean_transport_loss = 0.0f;  // C09 (I83): mean Grassmannian curvature tau_grass in [0, 1]
    uint64_t c09_meta_phi_pred_hits  = 0;     // C09 (I79): foreground queries receiving Stage-2 Meta-Phi contribution
    uint64_t c09_retro_unlocks       = 0;     // C09 (I85): Stage-2 Meta-Phi ops retroactively unlocked from archived earlier-era memories
    uint64_t c09_grafts_accepted     = 0;     // C09 (I86): inter-individual Polar grafts admitted by readiness gate (tau_grass_050 <= 0.35)
    uint64_t c09_grafts_rejected     = 0;     // C09 (I86): inter-individual Polar grafts rejected as developmentally unready
    float    c09_blind_spot_score    = 0.0f;  // C10 (I88): MP spectral excess * anisotropy-invariant z_aniso (0 on noise/Noisy TV/AR1/shuffled)
    uint32_t c09_blind_spot_active   = 0u;    // C10 (I88): 1 if structured unexplained blind spot detected (mp>1.25 && z_aniso>3.2 && z_circ>3.0)
    uint32_t c10_cf_hole_active      = 0u;    // C10 (I96): 1 if pure-silence counterfactual support hole detected in Phi^(1) x Phi^(1)
    uint64_t c10_geom_inquiries      = 0;     // C10 (I88+I96): native geometric inquiries originated from blind spots or counterfactual holes
    uint64_t c10_epist_waits         = 0;     // C10 (I94): learned WAIT_INTERNAL epistemic abstentions
    uint64_t c10_epist_abstains      = 0;     // C10 (I94): learned ABSTAIN_QUIET epistemic abstentions
    float    c10_epist_ask_prob      = 1.0f;  // C10 (I94): current P(ASK_NOW) across active banks
    uint64_t max_public_release_seq  = 0;
    // --- Campaign 11 (V4SF v17) tail fields: appended strictly after v16 ABI for audited v16->v17 migration! ---
    uint32_t c11_refl_bifurcations   = 0u;    // C11 (I104): active endogenous predictive-interference mutual-transformation nodes (is_observed=0)
    uint32_t c11_refl_inadequacy     = 0u;    // C11 (I104): 1 if unresolved bimodal conflict recognized as epistemic inadequacy (preserved alternatives)
    uint64_t c11_refl_pred_hits      = 0;     // C11 (I104): foreground queries refined by bifurcated reflective operators
    uint64_t c11_refl_inquiries      = 0;     // C11 (I104): native external inquiries originated from reflective epistemic inadequacy (origin=3)
    uint64_t c11_novel_consolidations = 0;    // C11 (I103): SimHash-novel durable consolidations (distinct from re-admission churn)
    uint64_t c11_readmission_turnover = 0;    // C11 (I103): durable re-admissions matching previously consolidated trace signatures
    uint64_t c11_metabolic_sweeps    = 0;     // C11 (I105): total lawful internal metabolic sweeps executed
    uint64_t c11_earned_quiet_checks = 0;     // C11 (I105): times field reported genuine earned quiet (no lawful pending work)
    uint32_t c11_migrated_from_v16   = 0u;    // C11 (I107): 1 if restored via explicit audited V4SF v16 -> v17 migration
    uint32_t c11_pad_stats           = 0u;    // V4SF v17 core-header alignment (preserved byte-exact for VC11 v1/v2 framing)
    // Extension fields persisted inside "VC11" v2 trailer (NOT in core v17 header):
    uint32_t c11_depth2_bifurcations = 0u;    // C11 (I118): endogenous Depth-2 recursive reflective bifurcations
    uint64_t c11_productive_sweeps   = 0;     // C11 (I119): sweeps that produced actual state-changing work (vs empty attempts)
    uint64_t c11_qmc_regime_hist[3]{};        // C11 (I119/B3): per-regime QMC selection histogram (detects QMC collapse!)
    uint64_t c11_elig_reason_counts[5]{};     // C11 (I119/B2): 0=quiet/gated, 1=dirty_basis, 2=dirty_refl, 3=concern, 4=shy
    // Campaign 12 (V4SF v18, persisted inside "VC12" v1 trailer, zero change to V4SF v17 core or VC11 v2 framing!):
    uint64_t c12_catalytic_transfers = 0;     // C12 (I121): STC/RAF local catalytic law nudges across coupled assemblies
    uint64_t c12_sloop_reopens       = 0;     // C12 (I123): geometric-drift-triggered level-crossing reflection re-openings
    uint64_t c12_sloop_unlocks       = 0;     // C12 (I123): endogenous reflective bifurcations unlocked via level-crossing reframed lens
    uint64_t c12_regime2_inad_triggers = 0;   // C12 (I104/R2): live Regime-2 bimodal epistemic inadequacy activations (origin=3)
};

// C06: Read-only diagnostic & microscope snapshot of the evoked disposition for a cue
struct DispositionReadout {
    bool     valid               = false;
    int      top_assembly        = -1;
    uint32_t active_overlap      = 0u;    // number of overlapping assemblies recruited simultaneously (>1 => overlap!)
    float    m_local[kSigDispDim]{};      // evoked effective local+return disposition
    float    m_slow[kSigDispDim]{};       // evoked tonic acquired disposition
    float    m_hist[kSigDispDim]{};       // preserved earliest strong historical disposition
    float    m_wide[kSigDispDim]{};       // bank wider collective field M_wide
    float    m_return[kSigDispDim]{};     // pure macro->micro + cross-assembly return component
    float    hist_divergence     = 0.0f;  // ||m_slow - m_hist|| (nonzero after revision without erasure!)
    float    eff_meta_temp       = 0.70f; // Shine-inspired dynamic attractor temperature
    float    priority_boost      = 0.0f;  // disposition-driven memory/frontier accessibility boost
    float    inquiry_mult        = 1.0f;  // disposition-driven inquiry willingness multiplier
};

// C06: Native prelinguistic expressive event (zero LLM, zero timer, efference-copy habituated)
struct NativeExpressionEvent {
    bool     wants_to_express    = false;
    bool     is_endo_synthesized = false; // Wave 4: true when payload was synthesized by a silence cross-assembly cascade
    uint8_t  scope_bucket        = 0u;
    uint32_t time_domain_id      = 1u;
    int      assembly_id         = -1;
    int      partner_assembly_id = -1;    // Wave 4: evoked partner assembly in silence cascade (-1 if none)
    float    drive               = 0.0f;
    float    hist_divergence     = 0.0f;
    float    local_m[kSigDispDim]{};
    float    wide_m[kSigDispDim]{};
    float    hist_m[kSigDispDim]{};
    uint64_t anchor_release_seq  = 0ULL;  // Wave 4 (PI B3): exact origin of z_anchor (distinct from latest influence!)
    uint64_t partner_anchor_seq  = 0ULL;  // Wave 4: exact origin of cascade partner anchor (0 if none)
    uint64_t source_cue_seq      = 0ULL;  // latest recruitment/influence watermark on this assembly
    float    payload_z256[V4_DIM]{};
};

struct NativeInquiryProposal {
    bool     wants_to_inquire = false;
    uint8_t  scope_bucket     = 0u;
    uint32_t time_domain_id   = 1u;
    uint8_t  inquiry_origin   = 0u; // 0=C05_CONCERN, 1=I88_BLIND_SPOT, 2=I96_COUNTERFACTUAL_HOLE, 3=I104_REFL_INADEQUACY
    uint8_t  epistemic_stance = 0u; // C10 (I94): 0=ASK_NOW, 1=WAIT_INTERNAL, 2=ABSTAIN_QUIET
    float    urgency          = 0.0f;
    float    tension          = 0.0f;
    float    habituation      = 0.0f;
    uint64_t source_cue_seq   = 0ULL;
    float    query_z256[V4_DIM]{};
};

struct RetroRevivalResult {
    bool     revived                = false;
    bool     from_deep_reservoir    = false;
    uint8_t  scope_bucket           = 0u;
    uint32_t time_domain_id         = 1u;
    uint64_t max_public_rel_seq     = 0ULL;
    uint64_t revived_cue_release_seq = 0ULL;  // C05: exact revived DormantCue release_seq genealogy!
    float    revival_score          = 0.0f;
    float    revived_z[V4_DIM]{};
    float    target_z[V4_DIM]{};
};

class SignificanceField {
public:
    static constexpr uint32_t kCDim            = 64u;
    static constexpr size_t   kMaxBanks        = 16u;
    static constexpr size_t   kMaxConcerns     = 12u;
    static constexpr size_t   kMaxCauses       = 8u;
    static constexpr size_t   kHotCues         = 64u;
    static constexpr size_t   kDeepCues        = 1024u;
    static constexpr size_t   kDeepProbeBudget = 64u;
    static constexpr size_t   kMaxMembers      = 16u;

    explicit SignificanceField(const SignificanceConfig& cfg = SignificanceConfig{});

    bool enabled() const { return cfg_.mode != SigLawMode::OFF; }
    SigLawMode mode() const { return cfg_.mode; }
    void set_config(const SignificanceConfig& cfg);
    SignificanceConfig config() const;

    static uint8_t scope_bucket_of(uint8_t scope_kind);

    float observe_transition(const float z_prev[V4_DIM],
                             const float z_curr[V4_DIM],
                             uint32_t prev_time_domain_id,
                             uint8_t prev_scope_kind,
                             uint32_t curr_time_domain_id,
                             uint8_t curr_scope_kind,
                             bool is_revision,
                             float revision_sign,
                             uint64_t lifetime_ms,
                             uint64_t public_release_seq);

    void observe_epistemic_event(const float z_anchor[V4_DIM],
                                 const float z_outcome[V4_DIM],
                                 uint32_t time_domain_id,
                                 uint8_t scope_kind,
                                 float sig_boost,
                                 float cred_signal,
                                 uint64_t lifetime_ms,
                                 uint64_t public_release_seq);

    bool observe_cross_traj_transfer(const float z_self[V4_DIM],
                                     const float z_other_from[V4_DIM],
                                     const float z_other_to[V4_DIM],
                                     uint32_t self_time_domain_id,
                                     uint8_t self_scope_kind,
                                     uint32_t other_time_domain_id,
                                     uint8_t other_scope_kind,
                                     uint64_t lifetime_ms,
                                     uint64_t max_public_release_seq);

    RetroRevivalResult maybe_retrograde_sweep(uint64_t lifetime_ms, uint64_t seq_cap, bool fast_lane_only = false);

    // C05: Native, content-bearing inquiry proposal (returns wants_to_inquire=false for legitimate quiet).
    NativeInquiryProposal query_native_inquiry(uint64_t lifetime_ms,
                                               uint32_t time_domain_id,
                                               uint8_t scope_kind,
                                               uint64_t seq_cap = 0ULL);

    // C05 Wave 2: Assimilate observation returned from a bounded nonlinguistic inquiry channel.
    // Under RELEVANCE_NOVELTY / LEARNING_PROGRESS / PURE_SURPRISE, `external_oracle_hint` is IGNORED
    // (100% zero-oracle native recognition!). Returns computed native info_gain score (and sets *out_recognized).
    float record_inquiry_outcome(const float z_query[V4_DIM],
                                 const float z_obs[V4_DIM],
                                 uint32_t time_domain_id,
                                 uint8_t scope_kind,
                                 bool external_oracle_hint,
                                 uint64_t lifetime_ms,
                                 uint64_t public_release_seq,
                                 bool* out_recognized = nullptr);

    float query_frontier_priority(const float z_head[V4_DIM],
                                  uint32_t time_domain_id,
                                  uint8_t scope_kind) const;

    // PI Advisory: Batched priority evaluation under a single shared_lock (avoids N lock acquisitions
    // and enables moving priority scoring completely outside ContinuumEngine::frontiers_mu_).
    void query_frontier_priority_batch(const float* z_heads,
                                       const uint32_t* time_domain_ids,
                                       const uint8_t* scope_kinds,
                                       size_t count,
                                       float* out_priorities) const;

    bool query_interpretation(const float z_head[V4_DIM],
                              uint32_t time_domain_id,
                              uint8_t scope_kind,
                              float out_z256[V4_DIM],
                              float& out_strength,
                              float& out_concern_bias,
                              uint64_t* out_watermark = nullptr,
                              bool in_silence = false,
                              float* out_law_w = nullptr) const;

    // PI Advisory (Wave 4): Batched interpretation evaluation under a single shared_lock!
    // Evaluates all B frontiers in contiguous SoA layout, reusing bank lookup and L1-resident weights,
    // and flags out_from_epistemic[i] when a resolved epistemic inquiry concern contributed.
    void query_interpretation_batch(const float* z_heads,
                                    const uint32_t* time_domain_ids,
                                    const uint8_t* scope_kinds,
                                    size_t count,
                                    bool in_silence,
                                    uint8_t* out_valid,
                                    float* out_z256,
                                    float* out_strength,
                                    float* out_concern_bias,
                                    uint64_t* out_watermark,
                                    uint8_t* out_from_epistemic = nullptr) const;

    float centered_cosine(const float a[V4_DIM],
                          const float b[V4_DIM],
                          uint32_t time_domain_id,
                          uint8_t scope_kind) const;

    // C06: Query evoked functional disposition for any observation/cue (read-only; optional now_ms for exact lazy decay!)
    DispositionReadout query_disposition(const float z_cue[V4_DIM],
                                         uint32_t time_domain_id,
                                         uint8_t scope_kind,
                                         uint64_t now_ms = 0ULL) const;

    // C06: Native prelinguistic expressive initiative (efference-copy habituated, legitimate silence)
    NativeExpressionEvent query_native_expression(uint64_t lifetime_ms,
                                                  uint32_t time_domain_id,
                                                  uint8_t scope_kind,
                                                  uint64_t seq_cap = 0ULL);

    // C06: Direct perturbation of wider collective field M_wide (for causal macro->micro intervention tests)
    void perturb_wide_disposition(uint32_t time_domain_id,
                                  uint8_t scope_kind,
                                  const float delta_m[kSigDispDim]);

    // C06 Wave 4/5 diagnostic: read-only snapshot of per-assembly m_slow/m_hist & coupling edge count
    // for exact per-assembly m_hist immutability and transitive silence-discovery verification.
    struct AssemblyDiag {
        uint32_t exposure_count = 0u;
        uint8_t  has_hist = 0u;
        uint8_t  has_endo_synth = 0u;
        int32_t  endo_partner_id = -1;
        uint64_t anchor_release_seq = 0ULL;
        float    m_slow[kSigDispDim]{};
        float    m_hist[kSigDispDim]{};
    };
    struct BankAssemblyDiag {
        uint32_t n_assemblies = 0u;
        uint32_t n_nonzero_couplings = 0u;
        float    sum_abs_coupling = 0.0f;
        AssemblyDiag slots[kSigMaxAssemblies]{};
    };
    bool inspect_bank_assemblies(uint32_t time_domain_id,
                                 uint8_t scope_kind,
                                 BankAssemblyDiag& out) const;

    // C08 read-only diagnostic: inspect acquired temporal operators & remote awakening traces
    struct OpDiag {
        uint64_t op_id          = 0ULL;
        uint64_t top_src_seq_a  = 0ULL;
        uint64_t top_dst_seq_a  = 0ULL;
        uint64_t top_src_seq_b  = 0ULL;
        uint64_t top_dst_seq_b  = 0ULL;
        float    loo_coh        = 0.0f;
        uint32_t support_count  = 0u;
        uint8_t  is_observed    = 0u;
        uint8_t  active         = 0u;
    };
    struct RemoteAwakenTrace {
        uint64_t op_id       = 0ULL;
        uint64_t seq_from    = 0ULL;
        uint64_t seq_to      = 0ULL;
        float    raw_cos     = 0.0f;
        float    sub_cos     = 0.0f;
        uint64_t lifetime_ms = 0ULL;
    };
    struct BankOperatorDiag {
        uint32_t n_obs_transitions = 0u;
        uint32_t n_ops             = 0u;
        uint32_t n_remote_traces   = 0u;
        uint8_t  op_quiet          = 0u;
        float    sensory_drive_ema = 0.0f;
        OpDiag   ops[6]{};
        RemoteAwakenTrace traces[16]{};
    };
    bool inspect_bank_operators(uint32_t time_domain_id,
                                uint8_t scope_kind,
                                BankOperatorDiag& out) const;

    // C09 read-only diagnostic & surgical ablation for bilinear operators & commutator J
    struct BilinOpDiag {
        uint64_t op_id          = 0ULL;
        uint64_t top_src_seq_a  = 0ULL;
        uint64_t top_dst_seq_a  = 0ULL;
        uint64_t top_src_seq_b  = 0ULL;
        uint64_t top_dst_seq_b  = 0ULL;
        float    sigma          = 0.0f;
        float    mp_ratio       = 0.0f;
        float    phi_w          = 1.0f;
        uint32_t support_count  = 0u;
        uint8_t  is_observed    = 0u;
        uint8_t  active         = 0u;
    };
    struct BankBilinDiag {
        uint32_t    n_bilin_ops = 0u;
        uint32_t    phi_dim     = 0u;
        BilinOpDiag ops[8]{};
        float       comm_J[64]{};
    };
    bool inspect_bank_bilinear(uint32_t time_domain_id,
                               uint8_t scope_kind,
                               BankBilinDiag& out) const;
    // Surgical counterfactual ablation: disable a single bilinear operator and its commutator row/col
    bool ablate_bilinear_op(uint32_t time_domain_id,
                            uint8_t scope_kind,
                            uint32_t op_idx);

    // C09 (I86): Zero-memory Inter-Individual Polar Grafting with pre-graft Geometric Developmental Readiness Gate!
    // Uses ONLY Stage-1 basis overlap R = V_B^T V_A (zero raw memory sharing) and admits grafts iff tau_grass_050 <= max_tau_grass.
    struct GraftReport {
        bool     accepted         = false;
        uint32_t ops_grafted      = 0u;
        float    tau_grass_050    = 1.0f;
        float    readiness_smooth = 0.0f;
    };
    GraftReport graft_meta_phi_from(const SignificanceField& donor,
                                    float max_tau_grass = 0.35f);

    SignificanceStats stats() const;
    uint64_t last_sweep_ms() const;
    uint64_t bank_version() const { return bank_version_.load(std::memory_order_acquire); }
    // C11 (I105/B2): Returns true when at least one eligible quiet bank has genuine executable internal work.
    bool has_lawful_internal_work(uint64_t lifetime_ms) const;
    // C12 (I129c): Passive external physical-time awareness (<= 1 Hz). Updates continuous-time environmental
    // state only; returns true ONLY when a bank genuinely crosses a local endogenous activation threshold.
    bool observe_physical_time(uint64_t lifetime_ms);
    // C11 (B3): Precision-safe 64-bit golden-ratio Weyl QMC sequence (zero float32 collapse at any tick!)
    static float precision_safe_qmc(uint64_t tick) {
        const uint64_t phase64 = tick * 0x9E3779B97F4A7C15ULL;
        return static_cast<float>(phase64 >> 40) * (1.0f / 16777216.0f);
    }
    // C11 (I104): Surgical causal intervention — severs reflective mutual transformation while preserving
    // Stage-1 bilin_ops, Meta-Phi, durable_bank, and archive intact!
    bool ablate_reflective_interference(uint8_t scope_bucket = 1u, uint32_t time_domain_id = 1u);
    bool ablate_depth2_reflective(uint8_t scope_bucket = 1u, uint32_t time_domain_id = 1u);
    uint64_t latest_real_obs_lifetime_ms() const;
    // C11 (I108): Read-only inspector returning the 256D-lifted reflective separating direction c_sep
    // (or inadequacy direction if regime==2) for scientific evaluation of second-order inquiry geometry.
    bool get_reflective_c_sep_256(uint8_t scope_bucket, uint32_t time_domain_id, float out_c256[V4_DIM]) const;
    bool export_device_snapshot(uint32_t time_domain_id,
                                uint8_t scope_kind,
                                DeviceSigBankSnapshot& out) const;

    // Diagnostic: probe learned MetaLawRouter Theta across 5 canonical internal conditions
    // (0=QUIET_HAB, 1=ROUTINE_FAM, 2=ACTIVE_CONCERN, 3=HIGH_NOVELTY, 4=HIGH_AMBIG)
    // and compute mean pairwise Total Variation (TV) distance across regimes.
    bool query_meta_regime_profile(uint32_t time_domain_id,
                                   uint8_t scope_kind,
                                   float out_w[5][kSigMetaOps],
                                   float& out_mean_tv) const;

    void serialize(std::vector<uint8_t>& out) const;
    bool deserialize(const uint8_t* data, size_t len);
    bool transplant_part(const uint8_t* donor_data, size_t donor_len, SigTransplantPart part);
    bool transplant_wendo_only(const uint8_t* donor_data, size_t donor_len) {
        return transplant_part(donor_data, donor_len, SigTransplantPart::WENDO_ONLY);
    }
    void clear();

private:
    struct ConcernSlot {
        float    dir[kCDim]{};
        float    z_anchor[V4_DIM]{};
        float    z_target[V4_DIM]{};
        float    ior_accum[V4_DIM]{};    // C05 Wave 2: native Inhibition-of-Return repulsion from empty checks!
        float    sig            = 0.0f;
        float    cred           = 0.0f;
        float    hab            = 0.0f;
        float    tension        = 0.0f;  // C05: open unresolved epistemic tension [0,1]
        float    resolution     = 0.0f;  // C05: selective closure score [0,1]
        uint32_t revisit_count  = 0u;    // C05: silent revisits without closure (drives satiation)
        uint32_t empty_checks   = 0u;    // C05 Wave 2: uninformative inquiry checks (drives disengagement)
        uint8_t  has_target     = 0u;
        uint8_t  is_secondary   = 0u;
        uint8_t  from_inquiry   = 0u;    // Wave 5: strictly inquiry-derived provenance (never generic narrative!)
        uint8_t  pad[1]         = {0};
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;
        uint64_t release_seq    = 0;
    };

    struct LatentCauseSlot {
        float    key[kCDim]{};
        float    delta[kCDim]{};
        float    delta_full[V4_DIM]{};
        float    log_pi         = 0.0f;
        float    sig            = 0.0f;
        float    cred           = 0.0f;
        float    hab            = 0.0f;
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;
        uint64_t release_seq    = 0;
        uint32_t member_count   = 0;
        uint64_t cached_mu_count = 0ULL; // C05 Wave 2: cached member_key refresh watermark
        float    member_z[kMaxMembers][V4_DIM]{};
        float    member_key[kMaxMembers][kCDim]{}; // C05 Wave 2: contiguous cached projected keys!
    };

    struct DormantCue {
        float    z_from[V4_DIM]{};
        float    z_to[V4_DIM]{};
        float    key_from[kCDim]{};      // C05: cached full-256D projected key (eliminates per-query re-proj!)
        float    key_to[kCDim]{};        // C05: cached full-256D projected key
        uint64_t cached_mu_count = 0ULL; // C05: mu_count at cache time
        float    hab            = 0.0f;
        float    salience       = 0.0f;
        uint64_t release_seq    = 0;
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;
    };

    // C06: Overlapping Dynamic Assembly (Simmball / Multiscale Reciprocal Disposition Field)
    struct AssemblySlot {
        float    proto[kCDim]{};             // Drifting radial prototype in 64D Hadamard space
        float    z_anchor[V4_DIM]{};         // Representative 256D anchor (exact origin = anchor_release_seq)
        float    z_endo_synth[V4_DIM]{};     // Wave 4: non-copied cross-assembly payload synthesized during silence cascade!
        float    m_fast[kSigDispDim]{};      // Fast phasic functional condition (tau ~ 20s)
        float    m_slow[kSigDispDim]{};      // Slow tonic acquired disposition (tau ~ 600s, persists across silence)
        float    m_hist[kSigDispDim]{};      // Preserved earliest strong historical disposition (revision without erasure!)
        float    m_ret[kSigDispDim]{};       // Latest macro->micro + cross-assembly return modulation
        float    rec_r[kSigDispDim]{};       // Learned receptor vector to wider field M_wide
        float    activity_ema   = 0.0f;      // Recent activation EMA (for lagged Hebbian C_couple learning)
        float    pred_err_ema   = 0.50f;     // Local predictability baseline for Eldar-style momentum
        float    expr_hab       = 0.0f;      // Event-driven efference-copy expressive habituation (NO wall-clock decay!)
        uint32_t exposure_count = 0u;
        int32_t  endo_partner_id = -1;       // Wave 4: evoked partner assembly in silence cascade
        uint8_t  has_hist       = 0u;        // 1 once m_hist captured a strong initial disposition
        uint8_t  has_endo_synth = 0u;        // 1 once z_endo_synth holds a silence-synthesized cross-assembly payload
        uint8_t  pad[2]         = {0};
        uint64_t last_ms        = 0ULL;
        uint64_t last_decay_ms  = 0ULL;
        uint64_t anchor_release_seq  = 0ULL; // Wave 4 (PI B3): exact release_seq when z_anchor was set
        uint64_t endo_partner_seq    = 0ULL; // Wave 4: exact anchor_release_seq of partner assembly
        uint64_t release_seq         = 0ULL; // latest recruitment/influence watermark
    };

    struct ContextBank {
        uint8_t  scope_bucket           = 0u;
        uint8_t  pad[3]                 = {0};
        uint32_t time_domain_id         = 1u;
        uint64_t mu_count               = 0;
        uint64_t obs_writes             = 0;
        uint64_t max_public_release_seq = 0;
        float    mu256[V4_DIM]{};
        float    W_fwd[kCDim * kCDim]{};
        float    W_rev[kCDim * kCDim]{};
        float    W_endo_256[V4_DIM * kCDim]{};  // Direct 256x64 retrograde bridge (zero L_up blur!)
        float    L_up[V4_DIM * kCDim]{};        // 64->256 lift for forward W_fwd
        float    theta_meta[kSigMetaOps * kSigMetaCond]{};  // Learned MetaLawRouter (60 floats!)
        float    theta_plast[2u * kSigMetaCond]{};          // C05: Metaplastic [eta_scale, hab_scale] (20 floats)
        // Wave 5: Acquired differentiated epistemic appraisal law [3 x 4]:
        //   row 0 = settle (satisfaction), row 1 = deepen (curiosity amplification), row 2 = disengage (IOR)
        //   cols  = [relev, novelty, dh_signed, open_tension]
        float    theta_epist[3u * 4u] = {
             2.2f, -0.4f,  2.4f, -0.3f,   // settle: high relevance + entropy drop (confirmatory)
             2.0f,  1.2f, -2.2f,  0.5f,   // deepen: high relevance + new ambiguity/novelty (curiosity-amplifying!)
            -2.6f,  0.2f, -0.2f, -0.4f    // disengage: low relevance (empty check)
        };
        float    last_epist_cond[4]{};
        float    last_epist_gates[3]{};
        uint8_t  has_last_epist         = 0u;
        float    ema_meta_err           = 0.50f;            // C05: baseline error EMA for metaplastic advantage
        float    ema_ig_mean            = 0.10f;            // C05 Wave 2: self-calibrated native info-gain baseline
        float    ema_ig_var             = 0.0025f;          // C05 Wave 2: running variance for scale-invariant z-threshold
        uint64_t ig_obs_count           = 0ULL;
        float    last_eta_scale         = 1.0f;
        float    last_hab_scale         = 1.0f;
        float    last_meta_w[kSigMetaOps]{};
        std::vector<DormantCue>      cues;       // Hot-64 ring
        size_t                       cue_cursor = 0;
        std::vector<DormantCue>      deep_cues;  // Budgeted Deep-1024 associative reservoir
        size_t                       deep_scan_cursor = 0;
        std::vector<ConcernSlot>     concerns;
        std::vector<LatentCauseSlot> causes;
        // C06: Overlapping Dynamic Assemblies + Wider Collective Field + Sparse Cross-Assembly Coupling
        std::vector<AssemblySlot>    assemblies;
        float                        M_wide[kSigDispDim]{};
        float                        C_couple[kSigMaxAssemblies * kSigMaxAssemblies]{};
        uint64_t                     last_wide_decay_ms = 0ULL;
        uint64_t                     last_expr_ms       = 0ULL;
        uint64_t                     last_coll_mod_ms   = 0ULL; // Wave 9: cooldown for internal collision modulation
        // C07 Wave 15 (I63): Per-assembly Kuramoto phase, natural freq, slow fatigue & stable slot identity
        float                        asm_phase[kSigMaxAssemblies]{};
        float                        asm_omega[kSigMaxAssemblies]{};
        float                        asm_fatigue[kSigMaxAssemblies]{};
        uint64_t                     asm_ids[kSigMaxAssemblies]{};
        uint64_t                     next_asm_id        = 1ULL;
        uint8_t                      asm_slot_init[kSigMaxAssemblies]{};
        uint8_t                      asm_phase_init     = 0u;
        // C07 Wave 20 (I64A) + Wave 24 (I65A): Bounded pool of synthesized Gen-1 relational change nodes (is_observed=0)
        static constexpr size_t      kSigMaxRelNodes    = 32u;
        struct RelChangeNode {
            float    proto_delta[kCDim]{};
            uint64_t src_id_a    = 0ULL;  // Stable endpoint identity (prevents stale reuse across slot recycling)
            uint64_t src_id_b    = 0ULL;
            uint8_t  src_a       = 0u;
            uint8_t  src_b       = 0u;
            uint8_t  is_observed = 0u;    // Non-circularity invariant: ALWAYS 0!
            uint8_t  active      = 0u;
            uint32_t g2_mask     = 0u;    // Bitmask of already-discovered Gen-2 analogy/contrast partners
        };
        RelChangeNode                rel_nodes[kSigMaxRelNodes]{};
        uint32_t                     rel_node_count     = 0u;
        // C08 (I66+I67+I68): First-Class Temporal Transformation Operators & Local Subspace Geometry
        static constexpr size_t      kMaxObsTransitions = 256u; // C09 (I84): 256-slot episodic reservoir (breaks N=64 Stage-2 statistical starvation!)
        static constexpr size_t      kMaxOpNodes        = 6u;
        static constexpr size_t      kSubspaceRank      = 2u;
        static constexpr size_t      kMaxRemoteTraces   = 16u;
        struct ObsTransition {
            float    x_prev[kCDim]{};
            float    x_curr[kCDim]{};
            float    delta[kCDim]{};       // Temporally oriented unit(x_curr - x_prev), strictly is_observed=1!
            float    z_delta_256[V4_DIM]{}; // Temporally oriented 256D shift for direct predictive transfer
            uint64_t src_seq     = 0ULL;
            uint64_t dst_seq     = 0ULL;
            uint8_t  is_observed = 1u;
            uint8_t  pad[7]{};
        };
        // C09 (I84): Stationary unwarped Hadamard-64 transition buffer for Stage-1/Stage-2 Bilinear & Meta-Phi
        // extraction, kept separate from proj_c-frame obs_transitions so C08 op_nodes/W_endo/mitosis stay 100% frame-pure!
        struct RawObsPair {
            float    x_prev[kCDim]{};
            float    delta[kCDim]{};
            float    z_delta_256[V4_DIM]{};
            float    leverage    = 0.0f;  // C10 (I91): unexplained residual norm at archiving time
            uint32_t pad_lev     = 0u;
            uint64_t src_seq     = 0ULL;
            uint64_t dst_seq     = 0ULL;
            uint8_t  is_observed = 1u;
            uint8_t  pad[7]{};
        };
        std::vector<RawObsPair>      c09_raw_obs;
        size_t                       c09_raw_cursor = 0u;
        // C09 (I85) + C10 (I91): Stratified leverage-preserving earlier-era archive for retroactive re-interpretation!
        std::vector<RawObsPair>      c09_retro_archive;
        size_t                       c09_retro_cursor = 0u;
        uint8_t                      c09_retro_dirty  = 0u;
        // C10 (I88): Anisotropy- & AR(1)-invariant blind-spot state + recovered cue/effect directions for I89 inquiry
        uint64_t                     c10_geom_basis_gen    = 0ULL; // Incremented on Stage-1/Stage-2 basis change
        float                        c09_blind_spot_score  = 0.0f;
        uint8_t                      c09_blind_spot_active = 0u;
        uint32_t                     c10_bs_revisits       = 0u;
        uint64_t                     c10_bs_source_seq     = 0ULL; // Exact max eligible dst_seq that produced blind spot
        uint64_t                     c10_bs_basis_gen      = 0ULL; // Basis generation at blind-spot computation
        float                        c10_bs_u[kCDim]{};
        float                        c10_bs_v[kCDim]{};
        float                        c10_bs_cue_256[V4_DIM]{};
        // C10 (I96): Pure-silence counterfactual support-hole detector in Phi^(1) x Phi^(1)
        float                        c10_cf_hole_score     = 0.0f;
        uint8_t                      c10_cf_hole_active    = 0u;
        uint32_t                     c10_cf_revisits       = 0u;
        uint64_t                     c10_cf_source_seq     = 0ULL; // Exact max eligible dst_seq that produced support hole
        uint64_t                     c10_cf_basis_gen      = 0ULL; // Basis generation at support-hole computation
        float                        c10_cf_cue_256[V4_DIM]{};
        // C10 (I94): Learned 3-stance epistemic disposition [ASK_NOW, WAIT_INTERNAL, ABSTAIN_QUIET] + LC-NE surprise
        float                        c10_epist_q[3]{0.15f, 0.0f, 0.0f};
        float                        c10_epist_surp_ema    = 0.25f;
        uint8_t                      c10_last_stance       = 255u; // 255=none/consumed, 0=ASK, 1=WAIT, 2=ABSTAIN
        uint32_t                     c10_epist_updates     = 0u;
        struct OpNode {
            float    dir[kCDim]{};          // Learned rotation-invariant temporal operator in 64D
            float    dir_256[V4_DIM]{};     // Corresponding 256D shift vector for foreground prediction
            float    loo_coh        = 0.0f; // Leave-one-out coherence across distinct observed transitions
            uint32_t support_count  = 0u;
            uint64_t op_id          = 0ULL;
            uint64_t top_src_seq_a  = 0ULL;
            uint64_t top_dst_seq_a  = 0ULL;
            uint64_t top_src_seq_b  = 0ULL;
            uint64_t top_dst_seq_b  = 0ULL;
            uint32_t applied_mask   = 0u;   // Bitmask of assemblies already probed with this operator
            uint8_t  proposed_recon = 0u;   // 1 once proposed to ReflectiveInterestField
            uint8_t  is_observed    = 0u;   // STRICT non-circularity invariant: ALWAYS 0!
            uint8_t  active         = 0u;
            uint8_t  pad            = 0u;
        };
        struct AsmSubspace {
            float    U[kSubspaceRank][kCDim]{}; // Rotation-invariant local rank-2 orthonormal subspace (I67)
            float    lp_ema   = 0.5f;           // Local learning-progress EMA for earned quiet
            uint8_t  init     = 0u;
            uint8_t  pad[3]{};
        };
        std::vector<ObsTransition>   obs_transitions;
        size_t                       obs_trans_cursor   = 0u;
        OpNode                       op_nodes[kMaxOpNodes]{};
        uint32_t                     op_node_count      = 0u;
        uint64_t                     next_op_id         = 1ULL;
        uint8_t                      op_dirty           = 0u;
        uint8_t                      op_quiet           = 0u;
        uint64_t                     last_real_obs_ms   = 0ULL;
        float                        sensory_drive_ema  = 0.0f;
        AsmSubspace                  asm_subspaces[kSigMaxAssemblies]{};
        RemoteAwakenTrace            remote_traces[kMaxRemoteTraces]{};
        uint32_t                     remote_trace_count = 0u;
        // C08 Wave 5 (I69 + I70): 4D Self-Regulated Reciprocal Modulation, WLC Itinerancy & Grounded SynthPool
        static constexpr size_t      kMaxSynthNodes     = 32u;
        static constexpr size_t      kSeenPairRing      = 64u;
        struct SynthNode {
            float    z[kCDim]{};
            uint64_t op_id       = 0ULL;
            uint32_t src_a       = 0u;
            uint32_t src_b       = 0u;
            uint8_t  gen_depth   = 1u;
            uint8_t  is_observed = 0u; // STRICT non-circularity invariant: ALWAYS 0!
            uint8_t  active      = 0u;
            uint8_t  pad[5]{};
        };
        float                        m_endo[4]{0.45f, 0.40f, 0.05f, 0.10f}; // [ten, lp, sat, ap]
        float                        w_reg[4]{0.65f, 0.15f, 0.10f, 0.10f};  // [concrete, comp, reframe, rest]
        float                        op_fatigue[kMaxOpNodes]{};
        float                        asm_wlc_fatigue[kSigMaxAssemblies]{};
        uint64_t                     wlc_tick           = 0ULL;
        SynthNode                    synth_pool[kMaxSynthNodes]{};
        uint32_t                     synth_count        = 0u;
        uint32_t                     synth_cursor       = 0u;
        uint64_t                     seen_pair_hashes[kSeenPairRing]{};
        uint32_t                     seen_hash_cursor   = 0u;
        // C08 Wave 9 (I71 + I72 + I73): Plastic Metaregulatory Law & Live Contrastive Morphogenesis
        static constexpr size_t      kMaxMitosisAxes    = 6u;
        float                        theta_reg[3][4]    = {
            { 2.2f,  1.4f, -2.2f, -1.8f},
            { 1.5f,  0.4f, -1.2f,  2.0f},
            {-0.2f, -1.8f,  2.2f,  1.8f}
        };
        float                        lp_baseline        = 0.12f;
        float                        mitosis_axes[kMaxMitosisAxes][kCDim]{};
        uint32_t                     mitosis_count      = 0u;
        // C08 Wave 12 (V4SF v11, I74 + I75): Per-Region Emergent Metaregulation & Sparse Durable Consolidation Bank
        static constexpr size_t      kMaxDurableTraces  = 128u;
        struct DurableTrace {
            float    key[kCDim]{};
            float    val[kCDim]{};
            float    strength    = 0.0f;
            uint32_t src_region  = 0u;
            uint32_t dst_region  = 0u;
            uint8_t  gen_depth   = 1u;
            uint8_t  is_observed = 0u; // STRICT non-circularity invariant: ALWAYS 0!
            uint8_t  active      = 0u;
            uint8_t  pad         = 0u;
        };
        DurableTrace                 durable_bank[kMaxDurableTraces]{};
        uint32_t                     durable_count      = 0u;
        float                        asm_theta_reg[kSigMaxAssemblies][3][4]{};
        float                        asm_m_endo[kSigMaxAssemblies][4]{};
        float                        asm_lp_base[kSigMaxAssemblies]{};
        uint8_t                      asm_resting[kSigMaxAssemblies]{};
        uint8_t                      asm_reg_init[kSigMaxAssemblies]{};
        // C09 (V4SF v12, I76+I77+I78): Active Functional Geometry — Bilinear Domain-Coupled Operators,
        // Acquired Functional Coordinates Phi(x), Gauge-Invariant Commutator J[m,n] & Refractory Cooldown
        static constexpr size_t      kMaxBilinOps       = 8u;
        struct BilinOpNode {
            float    v_dom[kCDim]{};          // Receptive domain / applicability direction in 64D
            float    u_eff[kCDim]{};          // Tangential effect direction in 64D (orthogonalized vs mean-reversion)
            float    u_eff_256[V4_DIM]{};     // Corresponding 256D tangential effect vector for blur-free foreground prediction
            float    sigma          = 0.0f;   // Cross-covariance singular value
            float    mp_ratio       = 0.0f;   // Excess ratio over finite-sample Ginibre null edge 2/sqrt(N*D)
            float    phi_w          = 1.0f;   // Online-adapted Phi-space weight (fast interference-free new-world adaptation!)
            uint32_t support_count  = 0u;
            uint64_t op_id          = 0ULL;
            uint64_t top_src_seq_a  = 0ULL;
            uint64_t top_dst_seq_a  = 0ULL;
            uint64_t top_src_seq_b  = 0ULL;
            uint64_t top_dst_seq_b  = 0ULL;
            uint8_t  is_observed    = 0u;     // STRICT non-circularity invariant: ALWAYS 0!
            uint8_t  active         = 0u;
            uint8_t  proposed_recon = 0u;
            uint8_t  pad[5]{};
        };
        BilinOpNode                  bilin_ops[kMaxBilinOps]{};
        uint32_t                     bilin_op_count     = 0u;
        uint8_t                      bilin_dirty        = 0u;
        uint8_t                      pad_c09[3]{};
        float                        comm_J[kMaxBilinOps * kMaxBilinOps]{}; // J[m*8+n] = <v_n, u_m>
        uint16_t                     asm_wake_cooldown[kSigMaxAssemblies]{};
        // C09 (V4SF v13, I79 + I80): Live Stage-2 Meta-Phi Nonlinear Operators & Covariant Parallel Transport
        static constexpr size_t      kMaxMetaPhiOps     = 4u;
        struct MetaPhiNode {
            float    Q_form[kMaxBilinOps * kMaxBilinOps]{}; // Symmetric MxM quadratic form in Phi^(1) coordinates
            float    u_meta[kCDim]{};                       // Tangential 64D effect direction
            float    u_meta_256[V4_DIM]{};                  // Tangential 256D effect direction
            float    sigma       = 0.0f;
            float    mp_ratio    = 0.0f;
            float    trans_loss  = 0.0f;                    // Latest covariant transport residual ||Q_old - R^T Q_new R||_F
            uint64_t op_id       = 0ULL;
            uint8_t  is_observed = 0u;                      // STRICT non-circularity invariant: ALWAYS 0!
            uint8_t  active      = 0u;
            uint8_t  pad[6]{};
        };
        MetaPhiNode                  meta_phi_ops[kMaxMetaPhiOps]{};
        uint32_t                     meta_phi_count     = 0u;
        uint8_t                      meta_phi_dirty     = 0u;
        uint8_t                      pad_v13[3]{};
        // C07 (I56): Sustained Dormant Interests & Endogenous Predictive Reconsideration
        ReflectiveInterestField      recon{};
        // C11 (I104+I105+I103): Endogenous Predictive Interference, Physical-Time SHY & Novelty Tracking
        static constexpr size_t      kMaxReflNodes = 4u;
        static constexpr size_t      kMaxSeenSigs  = 256u;
        struct ReflectiveBifurcNode {
            float    v_a[kCDim]{};
            float    u_a[kCDim]{};
            float    u_a_256[V4_DIM]{};
            float    sigma_a        = 0.0f;
            float    v_b[kCDim]{};
            float    u_b[kCDim]{};
            float    u_b_256[V4_DIM]{};
            float    sigma_b        = 0.0f;
            float    c_sep[kCDim]{};
            float    c_mx[kCDim]{};     // C11 (B1): exact training-frame cue centroid for matched readout coordinates!
            float    c_mean         = 0.0f;
            float    c_std          = 1.0f;
            float    t_oof          = 0.0f;
            float    conflict_score = 0.0f;
            uint64_t op_id          = 0ULL;
            uint64_t parent_op_id   = 0ULL; // C11 (I118): parent op_id if depth==2 recursive reflective child
            uint8_t  regime         = 0u;   // 1=INTERNAL_BIFURCATED, 2=INADEQUACY_PRESERVED
            uint8_t  is_observed    = 0u;   // STRICT non-circularity invariant: ALWAYS 0!
            uint8_t  active         = 0u;
            uint8_t  depth          = 1u;   // C11 (I118): 1=Stage-1 lens split, 2=endogenous child split
            uint8_t  settled        = 0u;   // C11 (I118): 1 once endogenous Depth-2/Regime-2 check finished -> earned quiet
            uint8_t  parent_side    = 0u;   // C11 (I118): 0=pos branch, 1=neg branch of parent_op_id
            uint8_t  pad[2]{};
        };
        ReflectiveBifurcNode         c11_refl_nodes[kMaxReflNodes]{};
        uint32_t                     c11_refl_count              = 0u;
        uint8_t                      c11_refl_dirty              = 0u;
        uint8_t                      c11_refl_inadequacy_active  = 0u;
        uint8_t                      c11_pad_r[2]{};
        float                        c11_refl_inad_score         = 0.0f;
        uint32_t                     c11_refl_revisits           = 0u;
        uint64_t                     c11_refl_source_seq         = 0ULL;
        uint64_t                     c11_refl_basis_gen          = 0ULL;
        float                        c11_refl_query_256[V4_DIM]{};
        uint64_t                     c11_last_shy_ms             = 0ULL;
        uint64_t                     c11_seen_sigs[kMaxSeenSigs]{};
        uint32_t                     c11_seen_sig_count          = 0u;
        uint32_t                     c11_seen_sig_cursor         = 0u;
        // C12 (I121+I123, persisted in "VC12" v1 trailer — preserves sizeof(ReflectiveBifurcNode) for VC11 v2 compatibility!)
        float                        c12_refl_c_sep_256[kMaxReflNodes][V4_DIM]{};
        uint8_t                      c12_refl_has_csep256[kMaxReflNodes]{};
        std::vector<std::array<float, V4_DIM>> c12_raw_z_prev_256;
        uint32_t                     c12_sloop_reopens           = 0u;
        float                        c12_subspace_drift_acc      = 0.0f;
        uint8_t                      c12_sloop_active            = 0u;
        uint8_t                      c12_endo_ready              = 0u; // C12 (I129c): local endogenous threshold-crossing event latch
        uint8_t                      c12_pad[2]{};
        uint64_t                     c12_last_novel_ms           = 0ULL; // C12 (I126): novelty-gated SHY watermark
        uint64_t                     c12_last_wlc_ms             = 0ULL; // C12 (I129): physical continuous-time ODE timestamp (transient on reload)
        uint64_t                     c12_last_fatigue_ms         = 0ULL; // C12 (I129c): dedicated slot-fatigue decay timestamp (prevents double-decay)
        float                        c12_slot_fatigue[kMaxDurableTraces]{}; // C12 (I130): geometry-guided associative refractory fatigue (transient on reload)
    };

    ContextBank* find_bank_locked(uint8_t sb, uint32_t td);
    const ContextBank* find_bank_locked(uint8_t sb, uint32_t td) const;
    ContextBank* get_or_create_bank_locked(uint8_t sb, uint32_t td);
    bool bank_has_lawful_work_locked(const ContextBank& b, uint64_t lifetime_ms, uint8_t* out_reason = nullptr) const;

    static void update_mu(ContextBank& b, const float z[V4_DIM]);
    void proj_c(const ContextBank& b, const float z[V4_DIM], float out[kCDim]) const;
    void cue_keys_readonly(const ContextBank& b, const DormantCue& q, float kf[kCDim], float kt[kCDim]) const;
    void refresh_cue_keys(const ContextBank& b, DormantCue& q) const;
    static void center_256(const ContextBank& b, const float z[V4_DIM], float out[V4_DIM]);
    static float mat_vec(const float* W, const float* x, float* out, uint32_t rows, uint32_t cols);
    static void gated_delta_write(float* W, const float* key, const float* val,
                                  uint32_t rows, uint32_t cols, float alpha, float beta);
    static float frob_norm(const float* W, uint32_t n);
    static void cap_frob(float* W, uint32_t n, float max_f);
    void lift_to_256(const ContextBank& b, const float y64[kCDim],
                     const float fallback_head[V4_DIM], float out_z256[V4_DIM]) const;
    void build_cond_vec_locked(const ContextBank& b, const float z_head[V4_DIM],
                               bool in_silence, float out_cond[kSigMetaCond],
                               float* out_xq = nullptr,
                               float* out_y_endo = nullptr,
                               float* out_ne = nullptr) const;
    void route_meta_locked(const ContextBank& b, const float cond[kSigMetaCond],
                           float out_w[kSigMetaOps]) const;
    void eval_basis_ops_locked(const ContextBank& b, const float z_head[V4_DIM],
                               float out_ops[kSigMetaOps][V4_DIM],
                               float& out_concern_bias,
                               const float* pre_xq = nullptr,
                               const float* pre_y_endo = nullptr,
                               float pre_ne = -1.0f,
                               const float* active_w = nullptr) const;
    float detect_native_conflict_locked(const ContextBank& b, const float z_curr[V4_DIM],
                                        float& out_fam, float& out_pred_err) const;
    void deposit_concern_locked(ContextBank& b,
                                const float z_anchor[V4_DIM],
                                const float dir[kCDim],
                                float sig_boost,
                                float cred_val,
                                const float* z_target,
                                bool is_secondary,
                                uint64_t lifetime_ms,
                                uint64_t release_seq,
                                float tension_boost = 0.0f);
    void update_latent_causes_locked(ContextBank& b,
                                     const float z_from[V4_DIM],
                                     const float z_to[V4_DIM],
                                     const float xf[kCDim],
                                     const float xt[kCDim],
                                     float surprise,
                                     bool is_revision,
                                     float revision_sign,
                                     uint64_t lifetime_ms,
                                     uint64_t release_seq);
    void update_assemblies_locked(ContextBank& b,
                                  const float z_from[V4_DIM],
                                  const float z_to[V4_DIM],
                                  const float xf[kCDim],
                                  const float xt[kCDim],
                                  float surprise,
                                  float pre_fam,
                                  bool eff_rev,
                                  float eff_sign,
                                  uint64_t lifetime_ms,
                                  uint64_t release_seq);
    void endo_update_assemblies_locked(ContextBank& b,
                                       const float z_revived[V4_DIM],
                                       const float xr[kCDim],
                                       float con_sig,
                                       float open_tension,
                                       uint64_t lifetime_ms,
                                       uint64_t seq_watermark);
    void eval_disposition_locked(const ContextBank& b,
                                 const float xq[kCDim],
                                 DispositionReadout& out,
                                 uint64_t now_ms = 0ULL) const;
    void refresh_stats_locked();

    mutable std::shared_mutex mu_;
    SignificanceConfig        cfg_;
    std::vector<ContextBank>  banks_;
    uint64_t                  sham_rng_      = 0xC04516F1ULL;
    uint64_t                  last_sweep_ms_ = 0;
    mutable SignificanceStats stats_{};
    mutable std::atomic<uint64_t> atomic_queries_{0ULL};
    mutable std::atomic<uint64_t> atomic_query_hits_{0ULL};
    mutable std::atomic<uint64_t> atomic_scope_rejects_{0ULL};
    mutable std::atomic<uint64_t> atomic_bilin_pred_hits_{0ULL};
    mutable std::atomic<uint64_t> atomic_durable_read_hits_{0ULL};
    mutable std::atomic<uint64_t> atomic_meta_phi_pred_hits_{0ULL};
    mutable std::atomic<uint64_t> atomic_c11_refl_pred_hits_{0ULL};
    std::atomic<uint64_t>         bank_version_{1ULL}; // Wave 5: versioned device-resident GPU snapshot counter
};

}  // namespace v4
