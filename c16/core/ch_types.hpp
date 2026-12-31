#pragma once
// Campaign 16 — Continuum-H (Contextual Sparse Generator Field with Dual Woodbury Fibers)
// Clean, modular, GPU-native architecture built from fewer, more fundamental laws:
//   1. Regional Trunks (Causal Bayesian Posterior + Covariant Mitosis) + Exact Dual Woodbury Fiber Ridge
//   2. Debiased Coefficient-Regressed Sparse-OMP Residual-Modulo-G (cures Organic Estimation Leakage)
//   3. Unified Generator Field G (Localized O(M*deg) GEN_DIFF, Order-Sensitive Dual GEN_SEQ, Recursive GEN_EXC)
//   4. Learned Contextual Gate (identifiable rescue + calibrated unidentifiable abstention)
//   5. Persistent Medium-Originated Inquiry & Hardened Fail-Closed "CH01" Atomic Checkpoints
//
// Strictly separate from v4/, c13/, and c15/.

#include <cstdint>

namespace ch {

#ifndef CH_DIM
#define CH_DIM 64
#endif

constexpr int D = CH_DIM;             // 64 default (multi-domain living individual); 256 for native prose
constexpr int N_ANC = 48;             // Frame-preserved raw episodic anchors per chart (IMMUTABLE in silence!)
constexpr int P_MAX = 16;             // Maximum dynamically acquired regional trunks
constexpr int MAX_NBR = 16;           // Localized neighborhood degree (O(M * MAX_NBR), no O(M^4) quartic scan!)
constexpr int MAX_GENS = 128;         // Unified Generator Field G (supports 100% organic overcomplete |G| > D!)
constexpr int MAX_INQ = 24;           // Persistent medium-originated inquiry requests
constexpr int MAX_SOURCES = 8;        // Fallible external sources with learned credibility
constexpr int MAX_OMP_S = 4;          // Max active sparse explanatory atoms per memory

constexpr uint32_t CH_MAGIC = 0x31304843u; // "CH01"
constexpr uint32_t CH_VERSION = 1u;

enum ChartRole : uint8_t {
    CHART_FREE = 0,
    CHART_EMPIRICAL = 1,
    CHART_RETRO_TWIN = 2
};

enum EpistemicClass : uint8_t {
    EP_UNKNOWN = 0,
    EP_FLAT_NOISY = 1,
    EP_NONLINEAR_CURVATURE = 2,
    EP_LATENT_SHEET = 3,
    EP_PATH_HYSTERESIS = 4
};

enum GenKind : uint8_t {
    GEN_FREE = 0,
    GEN_DIFF = 1,   // Localized neighborhood invariant displacement (dc, db)
    GEN_SEQ  = 2,   // Non-commutative dual composition T_b(T_a(x))
    GEN_EXC  = 3    // Organically promoted confirmed exception axis v_exc (G^(1) -> G^(2)!)
};

enum InqOrigin : uint8_t {
    INQ_NONE = 0,
    INQ_BURIED_EXCEPTION = 1,
    INQ_DIRECT_CONTRA = 2,
    INQ_CURVATURE = 3,
    INQ_COMP_GAP = 4
};

enum InqStatus : uint8_t {
    REQ_EMPTY = 0,
    REQ_OPEN = 1,
    REQ_WAITING = 2,
    REQ_ANSWERED = 3,
    REQ_RESOLVED = 4,
    REQ_REFUTED = 5
};

enum RespType : int {
    RESP_UNAVAILABLE = 0,
    RESP_VALUE = 1
};

struct InquiryRequest {
    uint64_t req_id = 0;
    int chart_id = -1;
    int twin_id = -1;
    uint8_t origin = INQ_NONE;
    uint8_t status = REQ_EMPTY;
    float urgency = 0.0f;
    float doubt = 0.0f;
    double created_ms = 0.0;
    double last_asked_ms = 0.0;
    double resolved_ms = 0.0;
    int source_id = -1;
    float resp_val = 0.0f;
    float center[D] = {0};
    float query_dir[D] = {0};
};

struct Generator {
    uint8_t kind = GEN_FREE;
    uint8_t grounded = 0;       // 0 in silence -> 1 ONLY upon fresh prospective I50 confirmation!
    int src_a = -1;             // Constituent chart/gen A
    int src_b = -1;             // Constituent chart/gen B
    int depth = 1;
    int support = 0;
    int confirm_count = 0;
    int refute_count = 0;
    float gain = 0.0f;
    double created_ms = 0.0;
    float dc[D] = {0};          // Coordinate displacement (for GEN_DIFF)
    float db[D] = {0};          // Unit-normalized operator/exception direction (for Sparse-OMP)
    float db_norm = 0.0f;       // Original magnitude of db
};

struct RegionalTrunk {
    uint8_t active = 0;
    float rho = 0.0f;
    float kappa = 0.0f;
    float err_ema = 0.35f;
    float log_post = 0.0f;
    float b[D] = {0};
    float W[D * D] = {0};       // Shared regional residual linear map (P_MAX <= 16 -> tiny VRAM!)
};

struct ProspectiveForecast {
    int chart_id = -1;
    int twin_id = -1;
    int trunk_id = 0;
    int gen_id = -1;
    bool used_gen_transport = false;
    bool used_gen_seq = false;
    bool has_twin = false;
    bool valid = false;
    float p_primary = 1.0f;
    float doubt = 0.0f;
    float pred_map[D] = {0};
    float pred_mean[D] = {0};
};

struct MediumConfig {
    int K = 512;                     // Max chart slots (configurable up to 4096)
    float new_chart_dist2 = 1.6f;    // Distance^2 threshold for spawning empirical chart
    float dual_lambda = 0.35f;       // Dual Woodbury ridge regularization
    float lr_trunk = 0.18f;          // Regional trunk learning rate
    float trunk_mitosis_ratio = 1.32f;
    int trunk_mature_n = 90;
    int trunk_mitosis_streak = 6;
    float diff_cos_thresh = 0.88f;   // Localized neighborhood difference match cosine
    float omp_min_rel_e = 0.16f;     // Sparse-OMP minimum remaining energy fraction
    float omp_min_init_e = 0.04f;    // Sparse-OMP minimum initial energy fraction (anti-overfitting guard)
    float buried_sbi_thresh = 4.5f;  // Split-half bimodal threshold modulo G
    float buried_var_thresh = 0.08f; // Residual variance noise floor modulo G
    float curv_spr2_thresh = 0.30f;  // Projected spatial curvature R^2 threshold modulo G
    float seq_min_rel_gain = 0.28f;  // Minimum out-of-sample split-half gain for GEN_SEQ
    float seq_t_base = 2.8f;         // Cumulative search-count threshold base
    float seq_t_slope = 0.50f;
    float gate_lr = 0.22f;           // Contextual gate online learning rate
    float gate_l2 = 0.08f;           // Contextual gate L2 regularization (ensures unidentifiable abstention!)
    float passive_tau_sec = 180.0f;  // Provisional claim decay timescale
    // Clean scientific ablation toggles for matched-prefix sibling forks
    bool enable_trunks = true;
    bool enable_debiased_omp = true; // false => raw Sparse-OMP (tests Organic Estimation Leakage!)
    bool enable_global_span = false; // true => GlobalSpan projection (tests Subspace Ossification!)
    bool enable_diff_gen = true;
    bool enable_seq_gen = true;
    bool enable_exc_promotion = true;// Promotes confirmed exception axes into G (G^(1) -> G^(2)!)
    bool enable_curv_inquiry = true; // Enables curvature-triggered inquiry modulo G
    bool enable_ctx_gate = true;     // Learned contextual gate for twin disambiguation
    bool enable_gen_reuse = true;    // Allows GEN_SEQ / GEN_EXC to unlock further stages
    uint32_t seed = 160001u;
};

// Device-resident Structure-of-Arrays (SoA) for Continuum-H
struct DeviceFieldSoA {
    int K = 0;

    // 1. Regional Trunks [P_MAX]
    int* num_trunks = nullptr;          // [1]
    int* tr_mismatch_streak = nullptr;  // [1]
    RegionalTrunk* d_trunks = nullptr;  // [P_MAX]

    // 2. Local Dual-Woodbury Charts [K]
    uint8_t* role = nullptr;            // [K]
    uint8_t* grounded = nullptr;        // [K]
    uint8_t* ep_class = nullptr;        // [K]
    int* parent_trunk = nullptr;        // [K]
    int* twin_idx = nullptr;            // [K]
    int* explained_by_gen = nullptr;    // [K]
    int* eval_tests = nullptr;          // [K]
    int* last_gen_ver = nullptr;        // [K]
    int* anc_count = nullptr;           // [K]
    int* twin_revisions = nullptr;      // [K] count of twin revisions (allows revising existing twins!)
    float* rho = nullptr;               // [K]
    float* r2_ema = nullptr;            // [K]
    float* doubt = nullptr;             // [K]
    float* refractory = nullptr;        // [K]
    float* raw_sbi = nullptr;           // [K]
    float* modg_sbi = nullptr;          // [K]
    float* modg_spr2 = nullptr;         // [K]
    float* src_claim_sign = nullptr;    // [K]
    int* src_claim_id = nullptr;        // [K]

    float* center = nullptr;            // [K * D]
    float* b_mean = nullptr;            // [K * D] empirical mean displacement y - x
    float* anc_x = nullptr;             // [K * N_ANC * D] immutable raw anchors
    float* anc_y = nullptr;             // [K * N_ANC * D]
    uint64_t* anc_occ = nullptr;        // [K * N_ANC]
    float* alpha = nullptr;             // [K * N_ANC * D] exact Dual Woodbury coefficients!
    float* gate_w = nullptr;            // [K * D] learned contextual gate weights
    int* dual_dirty = nullptr;          // [K]

    // Localized O(M * MAX_NBR) neighborhood graph [K * MAX_NBR]
    int* nbr = nullptr;                 // [K * MAX_NBR]
    int* nbr_cnt = nullptr;             // [K]

    // 3. Unified Generator Field G [MAX_GENS]
    int* num_gens = nullptr;            // [1]
    int* gen_version = nullptr;         // [1]
    Generator* d_gens = nullptr;        // [MAX_GENS]

    // 4. Persistent Inquiry Queue [MAX_INQ] & Live Context
    InquiryRequest* d_inq = nullptr;    // [MAX_INQ]
    float* d_source_cred = nullptr;     // [MAX_SOURCES]
    float* d_h_live = nullptr;          // [D]
    float* d_last_z = nullptr;          // [D]
    int* d_has_last_z = nullptr;        // [1]
    uint64_t* d_next_req_id = nullptr;  // [1]
    uint64_t* d_next_occ_id = nullptr;  // [1]
    double* d_phys_ms = nullptr;        // [1]

    // 5. Phase-1 -> Phase-2 Barrier-Separated Staging Buffers [K]
    uint8_t* stg_valid = nullptr;       // [K]
    uint8_t* stg_action = nullptr;      // [K] 1=twin/revise, 2=seq_gen, 3=curv_inq
    uint8_t* stg_ep_class = nullptr;    // [K]
    float* stg_sbi = nullptr;           // [K]
    float* stg_spr2 = nullptr;          // [K]
    float* stg_shift = nullptr;         // [K]
    float* stg_gain = nullptr;          // [K]
    int* stg_src_a = nullptr;           // [K]
    int* stg_src_b = nullptr;           // [K]
    int* stg_depth = nullptr;           // [K]
    int* stg_tests_delta = nullptr;     // [K]
    float* stg_axis = nullptr;          // [K * D]

    // 6. Lossless Deduplicated Event Queue [K]
    int* q_curr = nullptr;              // [K]
    int* q_next = nullptr;              // [K]
    int* q_curr_len = nullptr;          // [1]
    int* q_next_len = nullptr;          // [1]
    int* in_curr_q = nullptr;           // [K]
    int* in_next_q = nullptr;           // [K]

    // 7. Telemetry & RNG
    uint32_t* d_rng = nullptr;          // [K]
    uint64_t* d_cap_exhausted = nullptr;// [1]
    uint64_t* d_buried_exposed = nullptr;// [1]
    uint64_t* d_curv_exposed = nullptr; // [1]
    uint64_t* d_twin_revisions = nullptr;// [1]
    uint64_t* d_exc_promoted = nullptr; // [1]
    uint64_t* d_inq_emitted = nullptr;  // [1]
    uint64_t* d_endo_active_units = nullptr; // [1]
};

struct LiveStats {
    int num_trunks = 0;
    int active_charts = 0;
    int empirical_charts = 0;
    int retro_twins = 0;
    int total_gens = 0;
    int diff_gens = 0;
    int seq_gens = 0;
    int exc_gens = 0;
    int depth2plus_gens = 0;
    int confirmed_gens = 0;
    int refuted_gens = 0;
    int open_inquiries = 0;
    int waiting_inquiries = 0;
    int resolved_inquiries = 0;
    int refuted_inquiries = 0;
    int active_queue_len = 0;
    double phys_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_units = 0;
    uint64_t capacity_exhausted = 0;
    uint64_t buried_exposed = 0;
    uint64_t curv_exposed = 0;
    uint64_t twin_revisions = 0;
    uint64_t exc_promoted = 0;
    uint64_t inq_emitted = 0;
    float mean_doubt = 0.0f;
    float src0_cred = 0.5f;
    float src1_cred = 0.5f;
    bool all_finite = true;
};

} // namespace ch
