#pragma once
// Campaign 18 — Continuum-I (The Imagining Individual)
// Core types, immutable provenance enums, config, and VRAM SoA layout.
// Zero dependencies on v4/ or c17/. Preserves all prior architectures untouched.

#include <cstdint>
#include <cstring>

namespace c18 {

static constexpr int CI_D = 64;          // Native latent dimension
static constexpr int CI_MAX_K = 1024;    // Max charts
static constexpr int CI_MAX_ANC = 32;    // Grounded episodic anchor ring per chart
static constexpr int CI_CORE_ANC = 24;   // Routine slots [0..23]; [24..31] resonance-protected!
static constexpr int CI_MAX_IMAG = 8;    // Bounded speculative shadow workspace per chart
static constexpr int CI_Q_CAP = 2048;    // VRAM endogenous work queue capacity
static constexpr int CI_MAX_EVENTS = 64; // Bounded GPU->host discovery/event ring per round

// Immutable epistemic provenance tags (NEVER decay; only energy decays!)
enum Provenance : int32_t {
    ORIG_NONE = 0,
    ORIG_OBSERVED = 1,
    ORIG_CONFIRMED_PROSPECTIVE = 2,
    ORIG_IMAGINED_NULLSPACE_PEER = 3,
    ORIG_IMAGINED_SUPERPOSED = 4,     // Imagination <-> Imagination superposition
    ORIG_IMAGINED_NULL_CF = 5,        // Explicit zero-effect counterfactual
    ORIG_IMAGINED_COMMUTATOR = 6      // Non-commutative operator interaction [A, B]
};

enum HypStatus : int32_t {
    HYP_EMPTY = 0,
    HYP_ACTIVE = 1,
    HYP_CONFIRMED = 2,
    HYP_REFUTED = 3
};

enum EventKind : int32_t {
    EVT_NONE = 0,
    EVT_IMAG_OPENED = 1,
    EVT_RESONANCE_CAPTURE = 2,
    EVT_HYP_CONFIRMED = 3,
    EVT_HYP_REFUTED = 4,
    EVT_HYP_REVOKED = 5,
    EVT_SATIATED_QUIET = 6,
    EVT_REVERSE_RENEWAL = 7,
    EVT_COMMUTATOR_FOUND = 8
};

struct CIConfig {
    int32_t K = 256;
    int32_t D = CI_D;
    float ridge_lambda = 0.08f;
    float struct_r2_floor = 0.20f;      // LOO R^2 gate for earned quiet on NoisyTV
    float nullspace_ratio_thresh = 6.5f;// Global/local variance ratio to trigger nullspace imagination
    float route_cos_thresh = 0.45f;     // Cosine threshold to route to existing chart
    float resonance_thresh = 0.35f;     // Minimum s_k(x) = (res_vec . (x - mu))^2 for capture
    float promote_log_ev = 1.15f;       // Multi-evidence threshold for reversible confirmation
    float refute_log_ev = -0.55f;       // Threshold to refute a wrong imagination
    int32_t min_ev_count = 3;           // Minimum independent prospective observations to confirm
    float energy_decay = 0.96f;         // Speculative energy decay per endo round (origin NEVER decays!)
    int32_t max_renewal_depth = 3;      // Provenance depth cap for GPU-native reverse renewal
    uint32_t seed = 180001;

    // Causal ablation switches (1 = enabled, 0 = ablated for matched-prefix sibling forks!)
    int32_t enable_imagination = 1;       // Disable to ablate all speculative construction
    int32_t enable_imag_interaction = 1;  // Disable to ablate superpositions & pairwise disagreement
    int32_t enable_resonance_capture = 1; // Disable to ablate zero-oracle natural event capture
    int32_t enable_reverse_renewal = 1;   // Disable to ablate GPU-native Q1 -> Q2 renewal
};

struct CIEvent {
    int32_t kind;
    int32_t chart_k;
    int32_t src_a;
    int32_t src_b;
    int32_t hyp_slot;
    int32_t depth;
    float value;
    uint64_t occ_id;
};

// Flat SoA Device State in VRAM (zero pointer chasing, race-free 3-stage kernels)
struct CIDeviceState {
    int32_t K = 0;

    // Compact active-chart index (eliminates C17 Sparse-Slot Stride Blind Spot!)
    int32_t* active_ids = nullptr;   // [K]
    int32_t* n_active = nullptr;     // [1]

    // Grounded chart metadata & immutable episodic anchor ring
    int32_t* is_active = nullptr;    // [K]
    int32_t* anc_count = nullptr;    // [K] total filled (up to CI_MAX_ANC)
    int32_t* core_head = nullptr;    // [K] ring head for [0..CI_CORE_ANC-1]
    int32_t* res_head = nullptr;     // [K] ring head for [CI_CORE_ANC..CI_MAX_ANC-1]
    int32_t* res_count = nullptr;    // [K] number of resonance-captured anchors
    int32_t* dirty = nullptr;        // [K] needs grounded refit
    int32_t* last_depth = nullptr;   // [K] committed renewal depth for current round (read-only during commit)
    int32_t* depth_next = nullptr;   // [K] staged atomicMin depth proposals for next round (P0-3 race fix)

    float* anc_x = nullptr;          // [K * CI_MAX_ANC * CI_D]
    float* anc_y = nullptr;          // [K * CI_MAX_ANC * CI_D]
    uint64_t* anc_occ = nullptr;     // [K * CI_MAX_ANC] unique monotonic occurrence IDs

    // Grounded Dual Ridge + Local Covariance + LOO R^2
    float* mu_x = nullptr;           // [K * CI_D]
    float* mu_y = nullptr;           // [K * CI_D]
    float* alpha = nullptr;          // [K * CI_MAX_ANC * CI_D] dual weights
    float* cov_local = nullptr;      // [K * CI_D * CI_D] local empirical covariance C_k
    float* loo_r2 = nullptr;         // [K] conditional Dual LOO R^2
    float* train_mse = nullptr;      // [K]
    int32_t* is_structured = nullptr;// [K] 1 if loo_r2 >= struct_r2_floor && anc_count >= 10

    // Global experience covariance C_global (updated online on every observation)
    float* cov_global = nullptr;     // [CI_D * CI_D]
    float* mu_global = nullptr;      // [CI_D]
    int64_t* obs_global = nullptr;   // [1]

    // Nullspace & Attentional Resonance Geometry
    float* u_null = nullptr;         // [K * CI_D] dominant local-null / global-active unit vector
    float* null_ratio = nullptr;     // [K] generalized Rayleigh ratio (v^T C_g v)/(v^T C_k v + eps)
    float* res_vec = nullptr;        // [K * CI_D] sqrt(disagree) * u_null (0 if quiet/satiated)
    float* tension = nullptr;        // [K] imagination-imagination disagreement energy

    // Protected Speculative Shadow Workspace S_k (CI_MAX_IMAG slots per chart)
    // Rank-1 functional representation: H_{k,r}(x) = W_k(x) + delta_s[r] * (u_dir[r] . (x - mu_x[k]))
    int32_t* hyp_status = nullptr;   // [K * CI_MAX_IMAG] HypStatus
    int32_t* hyp_origin = nullptr;   // [K * CI_MAX_IMAG] Provenance (IMMUTABLE once set!)
    int32_t* hyp_src_a = nullptr;    // [K * CI_MAX_IMAG]
    int32_t* hyp_src_b = nullptr;    // [K * CI_MAX_IMAG]
    int32_t* hyp_ev_cnt = nullptr;   // [K * CI_MAX_IMAG]
    float* hyp_energy = nullptr;     // [K * CI_MAX_IMAG] decaying relevance energy
    float* hyp_log_ev = nullptr;     // [K * CI_MAX_IMAG] multi-evidence log-likelihood ratio
    float* hyp_u_dir = nullptr;      // [K * CI_MAX_IMAG * CI_D]
    float* hyp_delta_s = nullptr;    // [K * CI_MAX_IMAG * CI_D]
    int32_t* promoted_slot = nullptr;// [K] -1 or confirmed slot index (reversible!)

    // Sensitivity cache for fast reverse-dependency overlap: W_k(u_null) or dominant output sensitivity
    float* last_resolved_u = nullptr;// [K * CI_D] direction just resolved on chart k
    int32_t* just_resolved = nullptr;// [K] 1 if chart k just resolved/updated grounded sensitivity

    // GPU-native endogenous work queues (double-buffered, zero host dispatch!)
    int32_t* q_curr = nullptr;       // [CI_Q_CAP]
    int32_t* q_curr_n = nullptr;     // [1]
    int32_t* q_next = nullptr;       // [CI_Q_CAP]
    int32_t* q_next_n = nullptr;     // [1]
    int32_t* q_in_next = nullptr;    // [K] dedup bitmap for q_next

    // Bounded GPU->host telemetry/event ring
    CIEvent* events = nullptr;       // [CI_MAX_EVENTS]
    int32_t* n_events = nullptr;     // [1]

    // Lifetime counters (atomic in VRAM)
    uint64_t* stat_imag_opened = nullptr;     // [1]
    uint64_t* stat_superposed = nullptr;      // [1]
    uint64_t* stat_confirmed = nullptr;       // [1]
    uint64_t* stat_refuted = nullptr;         // [1]
    uint64_t* stat_revoked = nullptr;         // [1]
    uint64_t* stat_satiated = nullptr;        // [1]
    uint64_t* stat_reverse_renewals = nullptr;// [1]
    uint64_t* stat_commutators = nullptr;     // [1]
};

} // namespace c18
