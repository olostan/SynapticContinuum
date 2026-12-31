#pragma once
// Campaign 15 — Continuum-F^2 (Hierarchical Compositional Fibered Field)
// Clean, modular SoA state, dynamically acquired regional trunks with covariant mitosis,
// frame-preserved episodic anchors, sequential alpha-spending compositional discovery,
// covariate-free 4-way epistemic disambiguation, persistent medium-originated inquiry requests,
// and fail-closed "CF02" binary checkpointing.
// Strictly separate from v4/ and c13/.

#include <cstdint>

namespace cf2 {

#ifndef CF2_DIM
#define CF2_DIM 64
#endif

constexpr int D = CF2_DIM;           // Continuous latent dimension (64 default; 256 for real prose build)
constexpr int R = 8;                 // Factored SLR rank: U = s*I + L*R^T
constexpr int P_MAX = 16;            // Maximum dynamically acquired regional trunks
constexpr int N_ANC = 32;            // Frame-preserved raw episodic anchors per chart (immutable in silence!)
constexpr int MAX_INQ = 16;          // Persistent medium-originated inquiry request slots
constexpr int MAX_SOURCES = 8;       // Fallible external sources with learned credibility
constexpr int MAX_REG_MEMBERS = 48;  // Bounded local regional membership per trunk (O(1) local search)

constexpr uint32_t CKPT_MAGIC = 0x32304643u; // "CF02"
constexpr uint32_t CKPT_VERSION = 1u;

// Unit roles (emergent provenance — NEVER domain labels!)
enum UnitRole : uint8_t {
    ROLE_FREE = 0,
    ROLE_EMPIRICAL = 1,      // Acquired from direct world observation (grounded = 1)
    ROLE_FIBER_TWIN = 2,     // Competing contradictory fiber (grounded = 1 direct, 0 retrospective)
    ROLE_COMP_OP = 3         // Endogenously synthesized compositional operator (grounded = 0 until I50 confirmed!)
};

// Compositional law mode for ROLE_COMP_OP
enum CompMode : uint8_t {
    COMP_NONE = 0,
    COMP_ADD_RESIDUAL = 1,   // y = x + (T_a(x) - x) + (T_b(x) - x)
    COMP_SEQUENTIAL = 2      // y = T_b(T_a(x))
};

// Covariate-free 4-way intrinsic epistemic class
enum EpistemicClass : uint8_t {
    EP_UNKNOWN = 0,
    EP_FLAT_NOISY = 1,
    EP_NONLINEAR_CURVATURE = 2,
    EP_LATENT_SHEET = 3,
    EP_PATH_HYSTERESIS = 4
};

// Persistent medium-originated inquiry origin & lifecycle status
enum InqOrigin : uint8_t {
    INQ_NONE = 0,
    INQ_CONTRADICTION = 1,
    INQ_COMP_GAP = 2,
    INQ_CURVATURE = 3
};

enum InqStatus : uint8_t {
    REQ_EMPTY = 0,
    REQ_OPEN = 1,            // Newly emitted by medium, awaiting external organ pickup
    REQ_WAITING = 2,         // Organ reported unavailable; refractory waiting
    REQ_ANSWERED = 3,        // Provisional answer received (awaiting grounded prospective check)
    REQ_RESOLVED = 4,        // Confirmed / resolved
    REQ_REFUTED = 5          // Prospective evidence contradicted source answer
};

// Staged Phase-1 -> Phase-2 spawn kind
enum SpawnKind : uint8_t {
    SPAWN_NONE = 0,
    SPAWN_COMP_OP = 1,
    SPAWN_RETRO_TWIN = 2
};

// Dirty bitmask for strict 2-phase barrier-separated commit
enum DirtyMask : uint8_t {
    DIRTY_NONE = 0,
    DIRTY_EP   = 1 << 0,     // ep_class, doubt, eval_tests
    DIRTY_OP   = 1 << 1,     // operator / explained_by_comp update
    DIRTY_SPAWN = 1 << 2,    // newly claimed ROLE_COMP_OP or ROLE_FIBER_TWIN
    DIRTY_INQ  = 1 << 3      // staged persistent inquiry request
};

// External response types for persistent inquiry requests
enum InquiryRespType : int {
    RESP_UNAVAILABLE = 0,
    RESP_VALUE = 1           // Noisy scalar projection <query_dir, hidden_y - mean_y> from source_id
};

// Persistent medium-originated inquiry request (lives on device & persists in CF02 checkpoints!)
struct InquiryRequest {
    uint64_t req_id;         // Monotone causal identity
    int chart_id;
    int twin_id;
    uint8_t origin;          // InqOrigin
    uint8_t status;          // InqStatus
    float urgency;
    float doubt;
    double created_ms;
    double last_asked_ms;
    int source_id;           // -1 if unanswered
    float resp_val;
    float center[D];
    float query_dir[D];
};

// Sealed read-only prospective forecast produced BEFORE seeing z_{t+1}
struct ProspectiveForecast {
    int primary_chart = -1;
    int secondary_chart = -1;
    int trunk_id = -1;
    bool used_composition = false;
    bool has_twin = false;
    bool valid = false;
    float p_primary = 1.0f;
    float epistemic_doubt = 0.0f;
    float pred_map[D];
    float pred_mean[D];
    float pred_primary[D];
    float pred_secondary[D];
};

// Host configuration (physics constants; zero task-specific schedules)
struct MediumConfig {
    int K = 1024;                    // Maximum local chart + compositional operator slots
    float lr_trunk = 0.14f;          // Regional trunk base learning rate
    float lr_local = 0.14f;          // Local chart residual learning rate
    float max_sigma = 0.98f;         // Spectral norm cap
    float new_chart_dist2 = 1.8f;    // Squared center distance threshold for spawning empirical chart
    float trunk_mitosis_err = 0.18f; // Sustained mismatch threshold for covariant regional trunk mitosis
    int trunk_mature_n = 90;         // Observations before a regional trunk stiffens
    int trunk_mitosis_streak = 5;    // Consecutive mismatches before mitosis
    float contra_coh_thresh = 0.72f; // Direct contradiction coherence threshold
    float contra_rms_thresh = 0.65f; // Direct contradiction residual RMS threshold
    float comp_t_base = 3.2f;        // Base t-stat for compositional discovery (plus sequential alpha-spending!)
    float comp_alpha_slope = 0.55f;  // Cumulative test penalty slope: t_crit = base + slope * sqrt(ln(1 + tests))
    float comp_min_rel_gain = 0.32f; // Minimum relative MSE reduction to accept a compositional hypothesis
    float comp_min_var = 0.025f;     // Minimum unexplained residual variance to trigger compositional search
    float retro_s_thresh = 4.2f;     // Split-half bimodal discriminant threshold for LATENT_SHEET
    float spatial_r2_thresh = 0.25f; // Projected spatial smoothness threshold for NONLINEAR_CURVATURE
    float temp_r2_thresh = 0.22f;    // Lag-1 autocorrelation threshold for PATH_HYSTERESIS
    float passive_tau_sec = 120.0f;  // Passive physical-time relaxation constant (seconds)
    float inq_urgency_thresh = 0.28f;// Minimum urgency to emit a persistent InquiryRequest
    // Clean scientific ablation toggles (for matched-prefix causal forks!)
    bool enable_regional_trunks = true;
    bool enable_comp_silence = true;
    bool enable_comp_reuse = true;   // Key causal ablation: allow newly discovered ROLE_COMP_OPs to unlock Stage 2/3!
    bool enable_support_gated_comp = true;
    bool enable_retro_silence = true;
    uint32_t seed = 150001u;
};

// Device-resident Structure-of-Arrays (SoA) state for Continuum-F^2
struct DeviceFieldSoA {
    int K = 0;

    // 1. Dynamically Acquired Regional Trunks [P_MAX]
    int* num_trunks = nullptr;          // [1]
    float* tr_s = nullptr;              // [P_MAX]
    float* tr_L = nullptr;              // [P_MAX * D * R]
    float* tr_R = nullptr;              // [P_MAX * D * R]
    float* tr_b = nullptr;              // [P_MAX * D]
    float* tr_center = nullptr;         // [P_MAX * D]
    float* tr_rho = nullptr;            // [P_MAX]
    float* tr_kappa = nullptr;          // [P_MAX]
    float* tr_err_ema = nullptr;        // [P_MAX]
    float* tr_log_post = nullptr;       // [P_MAX] causal streaming posterior
    int* tr_mismatch_streak = nullptr;  // [1]
    int* tr_members = nullptr;          // [P_MAX * MAX_REG_MEMBERS] local regional members
    int* tr_member_cnt = nullptr;       // [P_MAX]

    // 2. Local Charts & Compositional Operators [K]
    int* parent_trunk = nullptr;        // [K] regional trunk index
    float* s = nullptr;                 // [K] local residual operator scale
    float* L = nullptr;                 // [K * D * R]
    float* R_mat = nullptr;             // [K * D * R]
    float* b = nullptr;                 // [K * D] local residual bias
    float* center = nullptr;            // [K * D] sensory manifold center
    float* r2_ema = nullptr;            // [K] empirical support radius^2 (for support-gated composition!)
    float* h = nullptr;                 // [K * D] local temporal state
    float* omega_dir = nullptr;         // [K * D] residual coherence EMA
    float* gate_w = nullptr;            // [K * D] context-gating weights for twins
    int* twin_idx = nullptr;            // [K] competing fiber twin (-1 if none)

    // 3. Compositional Operator Lineage & Epistemic Provenance [K]
    uint8_t* role = nullptr;            // [K] UnitRole
    uint8_t* grounded = nullptr;        // [K] 1 = empirically confirmed, 0 = endogenous hypothesis
    uint8_t* comp_mode = nullptr;       // [K] CompMode
    int* comp_a = nullptr;              // [K] source constituent A (-1 if none)
    int* comp_b = nullptr;              // [K] source constituent B (-1 if none)
    int* comp_depth = nullptr;          // [K] 0 for empirical, 1+max(dA,dB) for composed
    int* explained_by = nullptr;        // [K] chart k currently explained by ROLE_COMP_OP slot (-1 if none)
    float* comp_gain = nullptr;         // [K] held-out relative MSE gain when discovered
    int* eval_tests = nullptr;          // [K] cumulative sequential alpha-spending test counter!

    // 4. Frame-Preserved Raw Episodic Anchors (IMMUTABLE in silence!)
    float* anc_x = nullptr;             // [K * N_ANC * D] raw x_t
    float* anc_y = nullptr;             // [K * N_ANC * D] raw y_t
    uint64_t* anc_occ = nullptr;        // [K * N_ANC] monotone occurrence ID
    int* anc_count = nullptr;           // [K] total observed anchors written (ring buffer modulo N_ANC)

    // 5. Epistemic Diagnostics & Plasticity State [K]
    float* kappa = nullptr;             // [K] local stiffness
    float* rho = nullptr;               // [K] empirical observation count
    float* doubt = nullptr;             // [K] local epistemic doubt [0, 1]
    float* trace_err = nullptr;         // [K] running residual EMA
    float* refractory = nullptr;        // [K] inquiry refractory [0, 1]
    uint8_t* ep_class = nullptr;        // [K] EpistemicClass
    float* ep_spatial_r2 = nullptr;     // [K]
    float* ep_s_bimodal = nullptr;      // [K]
    float* ep_temp_r2 = nullptr;        // [K]
    int* src_claim_id = nullptr;        // [K]
    float* src_claim_sign = nullptr;    // [K]

    // 6. Continuous Individual Stream State & Persistent Inquiry Queue
    float* d_h_live = nullptr;          // [D]
    float* d_last_z = nullptr;          // [D]
    int* d_has_last_z = nullptr;        // [1]
    float* d_source_cred = nullptr;     // [MAX_SOURCES]
    InquiryRequest* d_inq = nullptr;    // [MAX_INQ]
    uint64_t* d_next_req_id = nullptr;  // [1]
    uint64_t* d_next_occ_id = nullptr;  // [1]
    double* d_phys_ms = nullptr;        // [1] monotonic physical milliseconds since birth

    // 7. Phase-1 -> Phase-2 Staging Buffers (Strict Barrier Separation!)
    uint8_t* dirty = nullptr;           // [K] DirtyMask
    uint8_t* ep_class_next = nullptr;   // [K]
    float* ep_sp_next = nullptr;        // [K]
    float* ep_bi_next = nullptr;        // [K]
    float* ep_tmp_next = nullptr;       // [K]
    float* doubt_next = nullptr;        // [K]
    int* eval_tests_next = nullptr;     // [K]
    int* explained_by_next = nullptr;   // [K]
    int* twin_next = nullptr;           // [K]
    float* b_next = nullptr;            // [K * D]
    int* spawn_claimed = nullptr;       // [K] atomicCAS slot lock
    uint8_t* spawn_kind = nullptr;      // [K] SpawnKind
    uint8_t* spawn_comp_mode = nullptr; // [K]
    int* spawn_a = nullptr;             // [K]
    int* spawn_b = nullptr;             // [K]
    int* spawn_parent_chart = nullptr;  // [K]
    int* spawn_trunk = nullptr;         // [K]
    int* spawn_depth = nullptr;         // [K]
    float* spawn_gain = nullptr;        // [K]
    // Staged inquiry proposal from Phase 1
    int* stg_inq_valid = nullptr;       // [K]
    uint8_t* stg_inq_origin = nullptr;  // [K]
    float* stg_inq_urg = nullptr;       // [K]
    float* stg_inq_dir = nullptr;       // [K * D]

    // 8. Lossless Deduplicated Double-Buffered Event Queue
    int* q_curr = nullptr;              // [K]
    int* q_next = nullptr;              // [K]
    int* q_curr_len = nullptr;          // [1]
    int* q_next_len = nullptr;          // [1]
    int* in_curr_q = nullptr;           // [K]
    int* in_next_q = nullptr;           // [K]

    // 9. Staging & Explicit Telemetry Counters
    float* d_obs_x = nullptr;           // [D]
    float* d_obs_y = nullptr;           // [D]
    uint32_t* d_rng = nullptr;          // [K]
    uint64_t* d_cap_exhausted = nullptr;// [1]
    uint64_t* d_comp_spawns = nullptr;  // [1]
    uint64_t* d_comp_stage2_spawns = nullptr; // [1] depth >= 2 endogenous unlocks!
    uint64_t* d_comp_confirmed = nullptr;     // [1] I50 prospective confirmations (grounded 0 -> 1)
    uint64_t* d_retro_spawns = nullptr; // [1]
    uint64_t* d_inq_emitted = nullptr;  // [1]
};

// Strictly read-only diagnostic summary
struct LiveStats {
    int num_trunks = 0;
    int active_charts = 0;
    int empirical_charts = 0;
    int fiber_twins = 0;
    int retro_hyp_twins = 0;
    int comp_ops = 0;
    int comp_ops_depth2plus = 0;
    int comp_ops_confirmed = 0;
    int open_inquiries = 0;
    int waiting_inquiries = 0;
    int active_queue_len = 0;
    float mean_doubt = 0.0f;
    float max_doubt = 0.0f;
    double elapsed_physical_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_updates = 0;
    uint64_t capacity_exhausted = 0;
    uint64_t comp_spawns = 0;
    uint64_t comp_stage2_spawns = 0;
    uint64_t comp_confirmed = 0;
    uint64_t retro_spawns = 0;
    uint64_t inq_emitted = 0;
    bool all_finite = true;
};

} // namespace cf2
