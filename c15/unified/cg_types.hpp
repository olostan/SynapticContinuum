#pragma once
// Campaign 15 Phase II — Continuum-G (Unified Generator-Field Medium)
// Unifies representation, entangled factor extraction, non-commutative operator composition,
// residual-modulo-understanding retrospective reinterpretation (The Origin of Curiosity),
// persistent closed-loop inquiry, and zero-degradation retention under one compact mathematical law.
// Cleanly separated from v4/, c13/, and Milestone 1 c15/core/.

#include <cstdint>

namespace cg {

constexpr int D = 32;            // Continuous latent dimension (exact D x D local ridge & SO(D) rotations!)
constexpr int N_ANC = 48;        // Frame-preserved raw episodic anchors per chart (immutable in silence!)
constexpr int MAX_CHARTS = 128;  // Active local charts (empirical + retrospective twins)
constexpr int MAX_GENS = 64;     // Dynamically acquired unified Generator Field G
constexpr int MAX_INQ = 16;      // Persistent medium-originated inquiry requests
constexpr int MAX_SOURCES = 8;   // Fallible external sources with learned credibility

constexpr uint32_t CG_MAGIC = 0x31304743u; // "CG01"
constexpr uint32_t CG_VERSION = 1u;

enum ChartRole : uint8_t {
    CHART_FREE = 0,
    CHART_EMPIRICAL = 1,
    CHART_RETRO_TWIN = 2
};

enum GenKind : uint8_t {
    GEN_FREE = 0,
    GEN_DIFF = 1,     // Invariant difference-generator (dc, db) extracted from ENTANGLED charts (zero isolated primitives!)
    GEN_SEQ = 2,      // Non-commutative sequential operator composition U_b * U_a (supports SO(3) rotations!)
    GEN_ADD = 3       // Additive operator composition (depth 1, 2, 3...)
};

enum InqOrigin : uint8_t {
    INQ_NONE = 0,
    INQ_BURIED_EXCEPTION = 1, // Newly exposed ONLY after projecting preserved memory modulo G!
    INQ_DIRECT_CONTRA = 2,    // Direct 2-sheet contradiction
    INQ_CURVATURE = 3         // Deterministic nonlinear curvature anomaly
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

struct Chart {
    uint8_t role = CHART_FREE;
    uint8_t grounded = 0;        // 1 = empirically confirmed, 0 = endogenous retrospective hypothesis
    int twin_idx = -1;
    int explained_by_gen = -1;   // Generator index explaining this chart (-1 if local ridge)
    int eval_tests = 0;          // Cumulative sequential alpha-spending test counter (NEVER reset in silence!)
    int last_gen_version = 0;    // Tracks which version of G this chart was last projected modulo!
    float rho = 0.0f;
    float r2_ema = 0.12f;
    float doubt = 0.0f;
    float refractory = 0.0f;
    float raw_sbi = 0.0f;        // Pre-G bimodality
    float modg_sbi = 0.0f;       // Post-G (residual-modulo-understanding!) bimodality
    float src_claim_sign = 0.0f;
    int src_claim_id = -1;

    float center[D] = {0};
    float b[D] = {0};
    float U[D * D] = {0};        // Exact local ridge linear operator (converges SO(D) rotations!)
    bool ridge_dirty = true;

    // Frame-preserved raw episodic anchors (IMMUTABLE in silence!)
    float anc_x[N_ANC * D] = {0};
    float anc_y[N_ANC * D] = {0};
    uint64_t anc_occ[N_ANC] = {0};
    int anc_count = 0;
};

struct Generator {
    uint8_t kind = GEN_FREE;
    uint8_t grounded = 0;        // 0 in silence -> 1 upon fresh prospective I50 external confirmation!
    int src_a = -1;              // Chart or Generator constituent A
    int src_b = -1;              // Chart or Generator constituent B
    int depth = 1;               // 1 for primary diff/seq, 2+ for recursive compositions
    int support = 0;             // Number of entangled chart pairs supporting GEN_DIFF
    float gain = 0.0f;           // Relative MSE reduction when discovered
    float dc[D] = {0};           // Coordinate displacement (for GEN_DIFF zero-shot transport)
    float db[D] = {0};           // Operator displacement / orthonormalizable subspace vector
    float U[D * D] = {0};        // Composed linear operator (for GEN_SEQ / GEN_ADD)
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
    int source_id = -1;
    float resp_val = 0.0f;
    float center[D] = {0};
    float query_dir[D] = {0};
};

struct ProspectiveForecast {
    int chart_id = -1;
    int gen_id = -1;
    bool used_gen_transport = false;
    bool used_gen_op = false;
    bool has_twin = false;
    bool valid = false;
    float p_primary = 1.0f;
    float doubt = 0.0f;
    float pred_map[D] = {0};
    float pred_mean[D] = {0};
};

struct Config {
    float new_chart_dist2 = 2.4f;
    float ridge_lambda = 0.15f;
    float diff_cos_thresh = 0.90f;    // Invariant difference-generator cosine match
    float comp_t_base = 3.0f;         // Sequential alpha-spending base t-stat
    float comp_alpha_slope = 0.50f;   // Cumulative multiplicity slope
    float comp_min_rel_gain = 0.32f;
    float comp_min_var = 0.015f;
    float buried_sbi_thresh = 4.5f;   // Threshold for exposing buried contradiction modulo G
    float buried_var_thresh = 0.10f;  // Noise floor guard modulo G (prevents false curiosity on nulls!)
    float passive_tau_sec = 120.0f;
    // Clean causal ablation toggles
    bool enable_diff_gen = true;
    bool enable_seq_gen = true;
    bool enable_gen_reuse = true;
    bool enable_modg_curiosity = true;
    uint32_t seed = 152001u;
};

struct LiveStats {
    int active_charts = 0;
    int empirical_charts = 0;
    int retro_twins = 0;
    int total_gens = 0;
    int diff_gens = 0;
    int seq_gens = 0;
    int depth2plus_gens = 0;
    int confirmed_gens = 0;
    int buried_exceptions_exposed = 0;
    int open_inquiries = 0;
    int waiting_inquiries = 0;
    int resolved_inquiries = 0;
    int active_queue_len = 0;
    double phys_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    bool all_finite = true;
};

} // namespace cg
