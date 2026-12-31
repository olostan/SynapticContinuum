#pragma once
// Campaign 14 — Continuum-F v3 (Fibered Epistemic-Dynamical Medium for First Childhood)
// Modular SoA types, provenance, continuous experiential stream state, prospective forecasting,
// retrospective episodic re-evaluation, native inquiry port, and fail-closed CF01 v3 checkpointing.
// Cleanly separated from v4/. Preserves all Campaign 13 hardened v2 concurrency invariants.

#include <cstdint>

namespace cf {

constexpr int D = 64;            // Continuous latent dimension
constexpr int R = 8;             // Factored SLR rank (U = s*I + L*R^T)
constexpr int DEG = 12;          // Bounded local neighborhood: 4 spatial + 4 spectral-resonance + 4 bridge/obstruction
constexpr int N_ANC = 32;        // Immutable raw grounded experiential anchors per chart (dx, dy pairs)
constexpr int SIG_DIM = 8;       // Basis-invariant spectral-dynamical signature dimension
constexpr int MAX_SOURCES = 8;   // Tracked fallible external inquiry sources (learned credibility)

constexpr uint32_t CKPT_MAGIC = 0x31304643u; // "CF01"
constexpr uint32_t CKPT_VERSION = 3u;        // v3: persists full v3 state + stream state + inquiry/source vigilance

// Unit role flags (emergent / provenance metadata — NEVER domain labels!)
enum UnitRole : uint8_t {
    ROLE_FREE = 0,
    ROLE_EMPIRICAL = 1,      // Acquired from direct world observation (grounded = 1)
    ROLE_INTERTWINER = 2,    // Endogenously discovered cross-experience bridge (grounded = 0)
    ROLE_FIBER_TWIN = 3      // Competing contradictory fiber (grounded = 1 if direct, 0 if retrospective hypothesis!)
};

// Staged spawn kind for Phase-2 publication
enum SpawnKind : uint8_t {
    SPAWN_NONE = 0,
    SPAWN_BRIDGE = 1,        // Newly claimed ROLE_INTERTWINER
    SPAWN_RETRO_HYP = 2      // Newly claimed retrospective ROLE_FIBER_TWIN (grounded = 0!)
};

// Dirty bitmask for 2-phase barrier-separated commit (zero read-write races across all cross-unit fields!)
enum DirtyMask : uint8_t {
    DIRTY_NONE  = 0,
    DIRTY_OP    = 1 << 0,    // s, L, R_mat
    DIRTY_LENS  = 1 << 1,    // lens_q, lens_w
    DIRTY_META  = 1 << 2,    // kappa, doubt, tension
    DIRTY_NBR4  = 1 << 3,    // nbrs[k*DEG + 4] (spectral-resonance link)
    DIRTY_NBR9  = 1 << 4,    // nbrs[k*DEG + 9] (outgoing bridge link)
    DIRTY_SPAWN = 1 << 5,    // newly claimed slot (published only in Phase 2!)
    DIRTY_B     = 1 << 6,    // affine offset b (retrospective split)
    DIRTY_TWIN  = 1 << 7     // twin_idx + nbr8 (retrospective hypothesis link)
};

// Native inquiry response types (fallible external sensor/source port)
enum InquiryRespType : int {
    RESP_UNAVAILABLE = 0,    // No answer / silence from world -> preserve doubt + refractory
    RESP_VALUE = 1           // Noisy scalar projection <query_dir, hidden_y - mean_y> + eps from source_id
};

// Sealed prospective forecast produced BEFORE seeing z_{t+1} (read-only!)
struct ProspectiveForecast {
    int primary_chart = -1;
    int secondary_chart = -1;
    float p_primary = 1.0f;          // Prospective belief weight for primary branch (from gate_w . h_live)
    float epistemic_doubt = 0.0f;    // Prospective uncertainty before outcome
    float pred_map[D];               // MAP branch prospective forecast
    float pred_mean[D];              // Belief-weighted mean prospective forecast
    float pred_primary[D];           // Branch 1 forecast
    float pred_secondary[D];         // Branch 2 forecast (equals pred_primary if no twin)
    bool has_twin = false;
    bool valid = false;
};

// Native epistemic inquiry emitted directly from committed medium state (zero host oracle!)
struct NativeInquiry {
    bool active = false;             // false => medium natively declines to query (REFRAIN)
    int chart_id = -1;
    int twin_id = -1;
    float urgency = 0.0f;
    float doubt = 0.0f;
    float center[D];
    float query_dir[D];              // Unit distinguishing direction between competing fibers
};

// Host-side configuration (immutable physics constants; zero task-specific schedules)
struct MediumConfig {
    int K = 1024;                    // Number of local charts in the medium
    float lr_base = 0.14f;           // Base local chart learning rate
    float lr_rel = 0.35f;            // Endogenous commutative-square / path-composition relaxation rate
    float max_sigma = 0.98f;         // Approximate 4-iter spectral norm cap
    float rmax_state = 4.0f;         // Saturating state norm bound R_max
    float new_region_dist2 = 22.0f;  // Squared center distance threshold for spawning a new empirical chart
    float contra_coh_thresh = 0.74f; // Sign-aligned residual coherence heuristic threshold
    float contra_rms_thresh = 0.72f; // Minimum residual RMS for grounded contradiction
    float event_eps = 1e-4f;         // Event-queue activation threshold
    float passive_trace_tau = 120.0f;// Passive physical-time relaxation constant (seconds) for activity-silent traces
    float retro_s_thresh = 4.5f;     // Split-half residual-axis bimodal discriminant threshold (empirically null-calibrated)
    float retro_gap_thresh = 0.70f;  // Minimum second-half separation along refined residual axis
    float bridge_sig_thresh = 0.14f; // Spectral-dynamical similarity threshold for bridge spawning
    float inq_urgency_thresh = 0.35f;// Minimum state-derived urgency to propose an inquiry (otherwise REFRAIN)
    bool enable_retro_silence = true;// Ablation toggle: retrospective episodic re-evaluation in silence
    bool enable_consolidation = false;// Opt-in archival experimental slot recycling (DISABLED by default; UNSAFE for normal developmental use — does not clear all state/learned inbound links, no competence preservation established, defensive guards only)
    uint32_t seed = 140001u;
};

// Device-resident Structure-of-Arrays (SoA) state for Continuum-F v3
struct DeviceFieldSoA {
    int K = 0;

    // 1. Committed Factored SLR Operator U_k = s_k * I + L_k * R_k^T
    float* s = nullptr;          // [K]
    float* L = nullptr;          // [K * D * R]
    float* R_mat = nullptr;      // [K * D * R]

    // 2. Affine Chart & Local Temporal State
    float* b = nullptr;          // [K * D] affine offset
    float* center = nullptr;     // [K * D] sensory manifold center
    float* h = nullptr;          // [K * D] local temporal recurrent state (norm-bounded)

    // 3. Obstruction / Contradiction Fiber & Acquired-Lens Metric M_k = (1-0.65w)I + 4.5w q q^T
    float* omega_dir = nullptr;  // [K * D] sign-aligned residual coherence EMA vector
    float* lens_q = nullptr;     // [K * D] acquired structural significance axis (unit vector)
    float* lens_w = nullptr;     // [K] lens strength in [0, 0.90]
    float* gate_w = nullptr;     // [K * D] logistic temporal context-gating weights on h_live / h
    int* twin_idx = nullptr;     // [K] index of competing contradictory fiber (-1 if none)

    // 4. Immutable Raw Grounded Episodic Anchors (dx = x - c, dy = y - c; NEVER overwritten in silence!)
    float* anc_x = nullptr;      // [K * N_ANC * D]
    float* anc_y = nullptr;      // [K * N_ANC * D]
    int* anc_count = nullptr;    // [K]

    // 5. Epistemic State, Provenance & Inquiry Refractory / Source Vigilance
    float* kappa = nullptr;      // [K] continuous non-frozen inertial stiffness [0, 0.92]
    float* rho = nullptr;        // [K] empirical evidence count (only incremented by world observation!)
    float* doubt = nullptr;      // [K] local epistemic doubt [0, 1] (causally modulates plasticity & inquiry!)
    float* trace_err = nullptr;  // [K] running residual variance EMA
    float* tension = nullptr;    // [K] latest endogenous relative commutative-square tension
    float* refractory = nullptr; // [K] local inquiry refractory [0, 1] (prevents nagging on unavailable answers)
    float* sig = nullptr;        // [K * SIG_DIM] basis-invariant spectral-dynamical signature
    uint8_t* role = nullptr;     // [K] UnitRole
    uint8_t* grounded = nullptr; // [K] 1 = empirically observed, 0 = internally synthesized (NEVER flipped in silence!)
    int* src_claim_id = nullptr; // [K] provisional fallible source ID (-1 if none)
    float* src_claim_sign = nullptr; // [K] provisional source branch sign (+1 primary, -1 secondary, 0 none)

    // 6. Relational Endpoint Links (for intertwiners / bridges C: src -> dst)
    int* rel_src = nullptr;      // [K]
    int* rel_dst = nullptr;      // [K]

    // 7. Sparse Local Topology (strictly O(1) degree = DEG)
    int* nbrs = nullptr;         // [K * DEG]

    // 8. Continuous Individual Trajectory & Source Credibility (device-resident for zero-drift checkpoints)
    float* d_h_live = nullptr;      // [D] continuous cross-chart experiential state
    float* d_last_z = nullptr;      // [D] previous stream observation z_{t-1}
    int* d_has_last_z = nullptr;    // [1] 0 before first stream obs, 1 after
    float* d_source_cred = nullptr; // [MAX_SOURCES] learned credibility in [0.05, 0.98]

    // 9. Phase-1 Staging Buffers (written ONLY in Phase 1, committed ONLY in Phase 2 after barrier!)
    float* s_next = nullptr;       // [K]
    float* L_next = nullptr;       // [K * D * R]
    float* R_next = nullptr;       // [K * D * R]
    float* b_next = nullptr;       // [K * D]
    float* lens_q_next = nullptr;  // [K * D]
    float* lens_w_next = nullptr;  // [K]
    float* kappa_next = nullptr;   // [K]
    float* doubt_next = nullptr;   // [K]
    float* tension_next = nullptr; // [K]
    int* nbr4_next = nullptr;      // [K]
    int* nbr9_next = nullptr;      // [K]
    int* twin_next = nullptr;      // [K]
    int* spawn_src = nullptr;      // [K]
    int* spawn_dst = nullptr;      // [K]
    uint8_t* spawn_kind = nullptr; // [K] SpawnKind
    int* spawn_claimed = nullptr;  // [K] atomicCAS slot claim lock (decoupled from event queue!)
    uint8_t* dirty = nullptr;      // [K] DirtyMask

    // 10. Lossless Deduplicated Double-Buffered Event Queue
    int* q_curr = nullptr;       // [K]
    int* q_next = nullptr;       // [K]
    int* q_curr_len = nullptr;   // [1]
    int* q_next_len = nullptr;   // [1]
    int* in_curr_q = nullptr;    // [K]
    int* in_next_q = nullptr;    // [K]

    // 11. Staging & Explicit Telemetry Counters
    float* d_obs_x = nullptr;            // [D]
    float* d_obs_y = nullptr;            // [D]
    uint32_t* d_rng = nullptr;           // [K]
    uint64_t* d_cap_exhausted = nullptr; // [1] explicit fail-closed no-capacity counter
    uint64_t* d_retro_spawns = nullptr;  // [1] endogenous retrospective hypothesis twins spawned in silence
    uint64_t* d_consolidations = nullptr;// [1] redundancy-sensitive safe chart consolidations
};

// Strictly read-only diagnostic snapshot summary of a living medium
struct LiveStats {
    int active_charts = 0;
    int empirical_charts = 0;
    int fiber_twins = 0;
    int grounded_twins = 0;
    int retro_hyp_twins = 0;     // ROLE_FIBER_TWIN with grounded == 0 (synthesized in silence!)
    int intertwiners = 0;
    int resolved_bridges = 0;
    int active_queue_len = 0;
    float mean_kappa = 0.0f;
    float mean_doubt = 0.0f;
    float max_doubt = 0.0f;
    float mean_lens_w = 0.0f;
    float mean_tension = 0.0f;
    double elapsed_physical_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_updates = 0;
    uint64_t capacity_exhausted_events = 0;
    uint64_t retro_spawns = 0;
    uint64_t consolidations = 0;
    bool all_finite = true;
};

} // namespace cf
