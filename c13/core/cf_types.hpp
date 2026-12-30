#pragma once
// Campaign 13 — Continuum-F (Fibered Epistemic-Dynamical Medium)
// Core SoA types and constants (Hardened v2: full 2-phase double-buffered staging,
// lossless deduplicated event queue, fail-closed slot capacity, config-verified CF01 v2 checkpoint).
// Cleanly separated from v4/.

#include <cstdint>

namespace cf {

constexpr int D = 64;        // Continuous latent dimension
constexpr int R = 8;         // Factored SLR rank (U = s*I + L*R^T)
constexpr int DEG = 12;      // Bounded local neighborhood: 4 spatial + 4 spectral-resonance + 4 bridge/obstruction
constexpr int N_ANC = 4;     // Local grounded experiential anchors per chart (dx, dy pairs)
constexpr int SIG_DIM = 8;   // Basis-invariant spectral-dynamical signature dimension

constexpr uint32_t CKPT_MAGIC = 0x31304643u; // "CF01"
constexpr uint32_t CKPT_VERSION = 2u;        // v2: persists & verifies MediumConfig + full queue/capacity state

// Unit role flags (emergent / provenance metadata — NEVER domain labels!)
enum UnitRole : uint8_t {
    ROLE_FREE = 0,
    ROLE_EMPIRICAL = 1,      // Acquired from direct world observation (grounded = 1)
    ROLE_INTERTWINER = 2,    // Endogenously discovered cross-experience bridge (grounded = 0)
    ROLE_FIBER_TWIN = 3      // Spawned to hold a grounded contradiction without averaging (grounded = 1)
};

// Dirty bitmask for 2-phase barrier-separated commit (zero read-write races across all cross-unit fields!)
enum DirtyMask : uint8_t {
    DIRTY_NONE  = 0,
    DIRTY_OP    = 1 << 0,    // s, L, R_mat
    DIRTY_LENS  = 1 << 1,    // lens_q, lens_w
    DIRTY_META  = 1 << 2,    // kappa, doubt, tension
    DIRTY_NBR4  = 1 << 3,    // nbrs[k*DEG + 4] (spectral-resonance link)
    DIRTY_NBR9  = 1 << 4,    // nbrs[k*DEG + 9] (outgoing bridge link)
    DIRTY_SPAWN = 1 << 5     // newly claimed ROLE_INTERTWINER slot (published only in Phase 2!)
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
    uint32_t seed = 130001u;
};

// Device-resident Structure-of-Arrays (SoA) state for Continuum-F
// Every cross-unit-visible field modified during endogenous rounds has a Phase-1 staging buffer
// (*_next / spawn_*) committed strictly in Phase 2 after kernel barrier synchronization.
struct DeviceFieldSoA {
    int K = 0;

    // 1. Committed Factored SLR Operator U_k = s_k * I + L_k * R_k^T
    float* s = nullptr;          // [K]
    float* L = nullptr;          // [K * D * R]
    float* R_mat = nullptr;      // [K * D * R]

    // 2. Affine Chart & Local Temporal State
    float* b = nullptr;          // [K * D] affine offset
    float* center = nullptr;     // [K * D] sensory manifold center
    float* h = nullptr;          // [K * D] temporal recurrent state (norm-bounded by saturating phi)

    // 3. Obstruction / Contradiction Fiber & Acquired-Lens Metric M_k = (1-0.65w)I + 4.5w q q^T
    float* omega_dir = nullptr;  // [K * D] sign-aligned residual coherence EMA vector
    float* lens_q = nullptr;     // [K * D] acquired structural significance axis (unit vector)
    float* lens_w = nullptr;     // [K] lens strength in [0, 0.90]
    float* gate_w = nullptr;     // [K * D] logistic temporal context-gating weights on h
    int* twin_idx = nullptr;     // [K] index of competing contradictory fiber (-1 if none)

    // 4. Local Grounded Episodic Anchors (dx, dy pairs)
    float* anc_x = nullptr;      // [K * N_ANC * D]
    float* anc_y = nullptr;      // [K * N_ANC * D]
    int* anc_count = nullptr;    // [K]

    // 5. Epistemic State & Provenance (strictly separates grounded observation from endogenous synthesis)
    float* kappa = nullptr;      // [K] continuous non-frozen inertial stiffness [0, 0.92]
    float* rho = nullptr;        // [K] empirical evidence count (only incremented by world observation!)
    float* doubt = nullptr;      // [K] local epistemic doubt [0, 1]
    float* trace_err = nullptr;  // [K] running residual variance EMA
    float* tension = nullptr;    // [K] latest endogenous relative commutative-square tension
    float* sig = nullptr;        // [K * SIG_DIM] basis-invariant spectral-dynamical signature
    uint8_t* role = nullptr;     // [K] UnitRole
    uint8_t* grounded = nullptr; // [K] 1 = empirically observed, 0 = internally synthesized (NEVER flipped in silence!)

    // 6. Relational Endpoint Links (for intertwiners / bridges C: src -> dst)
    int* rel_src = nullptr;      // [K]
    int* rel_dst = nullptr;      // [K]

    // 7. Sparse Local Topology (strictly O(1) degree = DEG)
    int* nbrs = nullptr;         // [K * DEG]

    // 8. Phase-1 Staging Buffers (written ONLY in Phase 1, committed ONLY in Phase 2 after barrier!)
    float* s_next = nullptr;       // [K]
    float* L_next = nullptr;       // [K * D * R]
    float* R_next = nullptr;       // [K * D * R]
    float* lens_q_next = nullptr;  // [K * D]
    float* lens_w_next = nullptr;  // [K]
    float* kappa_next = nullptr;   // [K]
    float* doubt_next = nullptr;   // [K]
    float* tension_next = nullptr; // [K]
    int* nbr4_next = nullptr;      // [K]
    int* nbr9_next = nullptr;      // [K]
    int* spawn_src = nullptr;      // [K]
    int* spawn_dst = nullptr;      // [K]
    int* spawn_claimed = nullptr;  // [K] atomicCAS slot claim lock (decoupled from event queue!)
    uint8_t* dirty = nullptr;      // [K] DirtyMask

    // 9. Lossless Deduplicated Double-Buffered Event Queue
    // Exact invariant at every host boundary:
    //   - q_curr[0..q_curr_len-1] contains unique valid IDs with in_curr_q[id] == 1 (all other in_curr_q == 0).
    //   - q_next_len == 0 and all in_next_q[0..K-1] == 0.
    int* q_curr = nullptr;       // [K]
    int* q_next = nullptr;       // [K]
    int* q_curr_len = nullptr;   // [1]
    int* q_next_len = nullptr;   // [1]
    int* in_curr_q = nullptr;    // [K]
    int* in_next_q = nullptr;    // [K]

    // 10. Staging & Explicit Fail-Closed Capacity Telemetry
    float* d_obs_x = nullptr;    // [D]
    float* d_obs_y = nullptr;    // [D]
    uint32_t* d_rng = nullptr;   // [K]
    uint64_t* d_cap_exhausted = nullptr; // [1] explicit fail-closed no-capacity counter
};

// Strictly read-only diagnostic snapshot summary of a living medium
struct LiveStats {
    int active_charts = 0;
    int empirical_charts = 0;
    int fiber_twins = 0;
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
    bool all_finite = true; // verified across ALL float buffers in HostSnapshot
};

} // namespace cf
