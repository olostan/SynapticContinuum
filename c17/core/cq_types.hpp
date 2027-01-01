#pragma once
// Campaign 17 — Continuum-Q (Dual Epistemic Tension Field, DETF)
// Module 1: POD types, constants, and VRAM-resident SoA descriptor (<250 lines).
// Strictly separate from v4/, c13/, c15/, and c16/.

#include <cstdint>

namespace cq {

#ifndef CQ_DIM
#define CQ_DIM 64
#endif

constexpr int D = CQ_DIM;               // Latent state dimension (64 default)
constexpr int N_ANC = 48;               // Immutable raw episodic anchors per chart
constexpr int P_MAX = 16;               // Spatially-gated regional trunks
constexpr int MAX_NBR = 16;             // Bucket-indexed local neighbors per chart
constexpr int MAX_GENS = 128;           // Unified Generator Field G (Debiased-OMP + Dual SEQ)
constexpr int MAX_RIVALS = 4;           // Rashomon rival hypotheses per chart (zero-error doubt!)
constexpr int MAX_INQ = 32;             // Persistent medium-originated inquiries
constexpr int MAX_SOURCES = 8;          // Fallible external sources with learned credibility
constexpr int MAX_OMP_S = 4;            // Max active sparse explanatory atoms
constexpr int HASH_BUCKETS = 64;        // GPU-resident LSH spatial index buckets
constexpr int BUCKET_CAP = 32;          // Max charts per LSH bucket

constexpr uint32_t CQ_MAGIC = 0x32304843u;   // "CH02"
constexpr uint32_t CQ_VERSION = 2u;

enum ChartRole : uint8_t {
    CHART_FREE = 0,
    CHART_EMPIRICAL = 1,
    CHART_RETRO_TWIN = 2
};

enum KernelMode : uint8_t {
    KERN_LINEAR = 0,          // Pure linear dual kernel (maximizes cross-domain Rashomon transfer)
    KERN_HYBRID_RBF = 1       // Linear + RBF dual kernel (locally activated only when LOO R^2 improves!)
};

enum GenKind : uint8_t {
    GEN_FREE = 0,
    GEN_DIFF = 1,
    GEN_SEQ  = 2,
    GEN_EXC  = 3
};

enum InqOrigin : uint8_t {
    INQ_NONE = 0,
    INQ_RASHOMON_CF = 1,      // Doubt WITHOUT prediction error: counterfactual q* separating H1 vs H2!
    INQ_BURIED_EXCEPTION = 2, // Debiased-OMP buried residual exception
    INQ_POSTVAR_NOVELTY = 3,  // Predictability-gated dual posterior variance novelty
    INQ_COMP_GAP = 4          // Non-commutative composition ambiguity
};

enum InqStatus : uint8_t {
    REQ_EMPTY = 0,
    REQ_OPEN = 1,
    REQ_WAITING = 2,
    REQ_ANSWERED = 3,
    REQ_RESOLVED = 4,
    REQ_REFUTED = 5,
    REQ_RESOLVED_INTERNALLY = 6 // Resolved via retrospective silence check (zero external query!)
};

struct RashomonRival {
    int peer_chart = -1;       // Experiential origin: peer chart whose operator invades this chart's Rashomon set
    uint8_t active = 0;        // 1 if active unresolved rival
    uint8_t resolved = 0;      // 1 if resolved (confirmed or refuted)
    float fit_mse = 0.0f;      // Rival's MSE on this chart's immutable raw anchors
    float cf_disagree = 0.0f;  // Max disagreement on experientially reachable manifold
    float dvoi_score = 0.0f;   // Consequential leverage (disagreement * reliability * peer_impact)
    float cf_query[D] = {0};   // Discriminating counterfactual state q* from experiential manifold
};

struct InquiryRequest {
    uint64_t req_id = 0;
    int chart_id = -1;
    int rival_peer = -1;       // Peer chart ID if origin == INQ_RASHOMON_CF
    int twin_id = -1;
    uint8_t origin = INQ_NONE;
    uint8_t status = REQ_EMPTY;
    float urgency = 0.0f;      // Driven by DVoI / epistemic tension
    float doubt = 0.0f;
    double created_ms = 0.0;
    double last_asked_ms = 0.0;
    double resolved_ms = 0.0;
    int source_id = -1;
    float query_x[D] = {0};    // Actual counterfactual query state q* (honored by world service!)
    float query_dir[D] = {0};  // Disagreement / exception direction
    float resp_y[D] = {0};     // Returned world observation y(q*)
};

struct Generator {
    uint8_t kind = GEN_FREE;
    uint8_t grounded = 0;
    int src_a = -1;
    int src_b = -1;
    int depth = 1;
    int support = 0;
    int confirm_count = 0;
    int refute_count = 0;
    float gain = 0.0f;
    double created_ms = 0.0;
    float dc[D] = {0};
    float db[D] = {0};
    float db_norm = 0.0f;
};

struct RegionalTrunk {
    uint8_t active = 0;
    float rho = 0.0f;
    float err_ema = 0.35f;
    float center[D] = {0};     // Spatial gating center (fixes C16 Lab 5 cross-domain drift!)
    float b[D] = {0};
    float W[D * D] = {0};
};

struct EpistemicLineageEvent {
    uint64_t seq = 0;
    double phys_ms = 0.0;
    int chart_id = -1;
    int peer_chart = -1;
    int cause_chart = -1;      // Prior resolved chart that triggered reopening (-1 if direct)
    uint8_t kind = 0;          // 1=RASHOMON_OPEN, 2=RETRO_REFUTE, 3=EXT_RESOLVE, 4=REOPEN_CASCADE, 5=EXC_TWIN
    float fit_mse = 0.0f;
    float cf_disagree = 0.0f;
};

struct CQConfig {
    int K = 1024;
    float new_chart_dist2 = 22.0f;
    float ridge_lambda = 0.05f;
    float rbf_beta = 6.0f;
    float rbf_sigma = 3.0f;
    float rashomon_fit_tol = 0.025f;      // Max excess MSE over own fit to enter Rashomon set
    float rashomon_disagree_min = 0.10f;  // Min counterfactual disagreement on reachable manifold
    float loo_r2_struct_min = 0.12f;      // Exact Dual LOO R^2 floor separating structured domains from NoisyTV
    float buried_var_thresh = 0.08f;      // Debiased-OMP residual variance threshold
    float twin_cos_thresh = 0.65f;
    float claim_half_life_s = 120.0f;
    float h_decay_tau_s = 8.0f;           // Genuinely temporal decay of ambient context h_live
    int max_endo_rounds_per_call = 16;
    uint32_t seed = 170001u;
};

// Strictly read-only observatory snapshot
struct CQStats {
    int active_charts = 0;
    int twin_charts = 0;
    int active_trunks = 0;
    int active_gens = 0;
    int grounded_gens = 0;
    int active_rivals = 0;
    int rbf_charts = 0;
    int inq_open = 0;
    int inq_waiting = 0;
    int inq_resolved_ext = 0;
    int inq_resolved_int = 0;
    int inq_refuted = 0;
    int rashomon_opens_total = 0;
    int retro_refutes_total = 0;
    int reopen_cascades_total = 0;
    int cap_exhausted = 0;
    int finite_ok = 1;
    uint64_t obs_count = 0;
    uint64_t endo_rounds = 0;
    double phys_time_s = 0.0;
    float mean_loo_r2 = 0.0f;
    float total_epistemic_tension = 0.0f;
};

// Staging buffer written by GPU Phase-1 propose kernel, consumed by GPU Phase-2 commit kernel
struct ProposeStage {
    int has_rashomon = 0;
    int rashomon_peer = -1;
    float rashomon_fit = 0.0f;
    float rashomon_dis = 0.0f;
    float rashomon_dvoi = 0.0f;
    float rashomon_q[D];

    int retro_refuted_slot = -1;
    int retro_bridge_chart = -1;

    int has_exc = 0;
    float exc_axis[D];
    float exc_var = 0.0f;
    float exc_sbi = 0.0f;

    float loo_r2_lin = 0.0f;
    float loo_r2_rbf = 0.0f;
    uint8_t best_kmode = KERN_LINEAR;

    // GPU Phase-2 commit receipts (VRAM scratch, zero CH02 format change)
    int committed_rival_slot = -1;
    int committed_retro_peer = -1;
};

// VRAM-resident authoritative state pointers (device memory!)
struct CQDeviceState {
    int K = 0;
    // Chart core state
    uint8_t* role = nullptr;           // [K]
    uint8_t* kmode = nullptr;          // [K] KERN_LINEAR vs KERN_HYBRID_RBF
    int* trunk_id = nullptr;           // [K]
    int* twin_idx = nullptr;           // [K]
    int* anc_count = nullptr;          // [K]
    int* anc_head = nullptr;           // [K]
    float* center = nullptr;           // [K * D]
    float* b_mean = nullptr;           // [K * D]
    float* anc_x = nullptr;            // [K * N_ANC * D]
    float* anc_y = nullptr;            // [K * N_ANC * D]
    uint64_t* anc_occ = nullptr;       // [K * N_ANC]
    // Dual Woodbury state (exact O(n^3) solve, zero D*D chart matrices!)
    float* alpha = nullptr;            // [K * N_ANC * D]
    float* Kinv = nullptr;             // [K * N_ANC * N_ANC]
    float* train_mse = nullptr;        // [K]
    float* loo_r2 = nullptr;           // [K]
    float* transfer_conf = nullptr;    // [K] cross-context confirmation count (Beta reliability!)
    float* transfer_ref = nullptr;     // [K] cross-context refutation count
    // Contextual gate (driven by genuinely temporal h_live!)
    float* gate_w = nullptr;           // [K * D]
    float* gate_bias = nullptr;        // [K]
    // Rashomon rivals [K * MAX_RIVALS]
    RashomonRival* rivals = nullptr;
    // Local neighbor lists (populated by GPU LSH bucket index!)
    int* nbr_ids = nullptr;            // [K * MAX_NBR]
    int* nbr_cnt = nullptr;            // [K]
    // LSH bucket index + compact active-chart list in VRAM (eliminates sparse-slot stride blind spot at large K!)
    float* lsh_proj = nullptr;         // [6 * D] (6 hyperplanes -> 64 buckets)
    int* bucket_ids = nullptr;         // [HASH_BUCKETS * BUCKET_CAP]
    int* bucket_cnt = nullptr;         // [HASH_BUCKETS]
    int* active_ids = nullptr;         // [K] compact list of active empirical chart IDs
    int* num_active = nullptr;         // [1] count of active empirical charts
    // Double-buffered device queues (zero host round-trip!)
    int* q_curr = nullptr;             // [K]
    int* q_next = nullptr;             // [K]
    uint8_t* in_q_next = nullptr;      // [K]
    int* q_curr_len = nullptr;         // [1]
    int* q_next_len = nullptr;         // [1]
    // Regional trunks & generators in VRAM
    RegionalTrunk* trunks = nullptr;   // [P_MAX]
    Generator* gens = nullptr;         // [MAX_GENS]
    int* num_gens = nullptr;           // [1]
    // Staging buffer for barrier-separated Phase 1 -> Phase 2
    ProposeStage* stage = nullptr;     // [K]
    // Device-side atomic counters for commit phase
    int* dev_counters = nullptr;       // [8]: 0=rash_open, 1=retro_ref, 2=exc_prop, 3=reopen
};

} // namespace cq
