#pragma once
// Campaign 13 — Continuum-F (Fibered Epistemic-Dynamical Medium)
// Core SoA types and constants. Cleanly separated from v4/.

#include <cstdint>

namespace cf {

constexpr int D = 64;        // Continuous latent dimension
constexpr int R = 8;         // Factored SLR rank (U = s*I + L*R^T)
constexpr int DEG = 12;      // Bounded local neighborhood: 4 spatial + 4 spectral-resonance + 4 bridge/obstruction
constexpr int N_ANC = 4;     // Local grounded experiential anchors per chart (dx, dy pairs)
constexpr int SIG_DIM = 8;   // Basis-invariant spectral-dynamical signature dimension

constexpr uint32_t CKPT_MAGIC = 0x31304643u; // "CF01"
constexpr uint32_t CKPT_VERSION = 1u;

// Unit role flags (emergent / provenance metadata — NEVER domain labels!)
enum UnitRole : uint8_t {
    ROLE_FREE = 0,
    ROLE_EMPIRICAL = 1,      // Acquired from direct world observation (is_grounded = 1)
    ROLE_INTERTWINER = 2,    // Endogenously discovered cross-experience bridge (is_grounded = 0)
    ROLE_FIBER_TWIN = 3      // Spawned to hold a grounded contradiction without averaging (is_grounded = 1)
};

// Host-side configuration (immutable physics constants; zero task-specific schedules)
struct MediumConfig {
    int K = 1024;                    // Number of local charts in the medium
    float lr_base = 0.14f;           // Base local chart learning rate
    float lr_rel = 0.35f;            // Endogenous commutative-square / holonomy relaxation rate (scale-invariant)
    float max_sigma = 0.98f;         // Spectral norm bound (exact ISS stability with dissipative phi)
    float rmax_state = 4.0f;         // Smooth dissipative state radius R_max
    float new_region_dist2 = 22.0f;  // Squared center distance threshold (D=64, sigma=0.30 -> intra-domain ~11.5, inter-domain ~40.5)
    float contra_coh_thresh = 0.74f; // Oja principal residual coherence ratio threshold (rank-1 contra ~0.85+, rank-8 transient ~0.55, noise ~0.19)
    float contra_rms_thresh = 0.72f; // Minimum residual RMS for grounded contradiction
    float event_eps = 1e-4f;         // Event-queue activation threshold (below -> literal 0 Hz quiet)
    float passive_trace_tau = 120.0f;// Passive physical-time relaxation constant (seconds) for activity-silent traces
    uint32_t seed = 130001u;
};

// Device-resident Structure-of-Arrays (SoA) state for Continuum-F
// Every buffer has fixed O(K) size; zero dynamic allocation during life.
struct DeviceFieldSoA {
    int K = 0;

    // 1. Factored SLR Operator U_k = s_k * I + L_k * R_k^T  (double-buffered for bit-exact 2-phase commit)
    float* s = nullptr;          // [K]
    float* L = nullptr;          // [K * D * R]
    float* R_mat = nullptr;      // [K * D * R]
    float* s_next = nullptr;     // [K]
    float* L_next = nullptr;     // [K * D * R]
    float* R_next = nullptr;     // [K * D * R]

    // 2. Affine Chart & Local Temporal State
    float* b = nullptr;          // [K * D] affine offset
    float* center = nullptr;     // [K * D] sensory manifold center
    float* h = nullptr;          // [K * D] temporal recurrent state (ISS dissipative)

    // 3. Obstruction / Contradiction Fiber & Acquired-Lens Metric M_k = (1-w)I + w(I + alpha q q^T)
    float* omega_dir = nullptr;  // [K * D] coherent residual / obstruction vector
    float* lens_q = nullptr;     // [K * D] acquired structural significance axis (unit vector)
    float* lens_w = nullptr;     // [K] lens strength in [0, 0.90]
    float* gate_w = nullptr;     // [K * D] context-gating weights on temporal state h (resolves held doubt!)
    int* twin_idx = nullptr;     // [K] index of competing contradictory fiber (-1 if none)

    // 4. Local Grounded Episodic Anchors (dx, dy pairs for matrix-free commutative-square tension)
    float* anc_x = nullptr;      // [K * N_ANC * D]
    float* anc_y = nullptr;      // [K * N_ANC * D]
    int* anc_count = nullptr;    // [K] number of stored anchors [0..N_ANC]

    // 5. Epistemic State & Provenance (strictly separates grounded observation from endogenous synthesis)
    float* kappa = nullptr;      // [K] continuous non-frozen inertial stiffness [0, 0.94]
    float* rho = nullptr;        // [K] empirical evidence weight (only incremented by world observation!)
    float* doubt = nullptr;      // [K] local epistemic doubt [0, 1]
    float* trace_err = nullptr;  // [K] running residual variance EMA
    float* tension = nullptr;    // [K] latest endogenous pathway/holonomy tension
    float* sig = nullptr;        // [K * SIG_DIM] basis-invariant spectral-dynamical signature
    uint8_t* role = nullptr;     // [K] UnitRole
    uint8_t* grounded = nullptr; // [K] 1 = empirically observed, 0 = internally synthesized (NEVER flipped in silence!)

    // 6. Relational Endpoint Links (for intertwiners / bridges C: src -> dst)
    int* rel_src = nullptr;      // [K] source chart index (-1 if not a bridge)
    int* rel_dst = nullptr;      // [K] target chart index (-1 if not a bridge)

    // 7. Sparse Local Topology (strictly O(1) degree = DEG)
    int* nbrs = nullptr;         // [K * DEG]

    // 8. GPU-Native Double-Buffered Event Queue
    int* q_curr = nullptr;       // [K] active unit IDs this round
    int* q_next = nullptr;       // [K] active unit IDs next round
    int* q_curr_len = nullptr;   // [1]
    int* q_next_len = nullptr;   // [1]
    int* in_next_q = nullptr;    // [K] atomicCAS deduplication flags
    uint8_t* dirty = nullptr;    // [K] active-only commit mask (guarantees 0.0 drift on inactive units!)

    // 9. Scalar telemetry counters (device-resident, read passively by observatory)
    float* d_obs_x = nullptr;    // [D] staging buffer for single observation x
    float* d_obs_y = nullptr;    // [D] staging buffer for single observation y
    float* d_obs_h = nullptr;    // [D] staging buffer for world/context trace if any (unused in pure obs)
    uint32_t* d_rng = nullptr;   // [K] per-unit xorshift32 PRNG state (persisted in checkpoint!)
};

// Strictly read-only diagnostic snapshot of a living medium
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
    bool all_finite = true;
};

} // namespace cf
