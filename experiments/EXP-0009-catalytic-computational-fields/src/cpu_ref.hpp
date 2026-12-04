#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "c3f_shared_types.h"

namespace c3f {

// ---- F1 State & Reference CPU Engine ----
struct F1EvalResult {
    uint64_t ops = 0;            // non-comment executed ops (matches upstream Evaluate return)
    uint64_t steps = 0;          // total loop iterations (including comments/nulls)
    uint64_t bracket_scans = 0;  // total bytes scanned inside [ / ] loops
    bool fuel_exhausted = false;
};

struct F1State {
    uint32_t n_cells = 0;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    uint32_t fuel = 8192;
    uint64_t seed = 0;
    uint64_t epoch = 0;
    bool bff_heads = true;
    bool spatial_mode = false;
    bool randomize_orient = true;
    uint32_t mutation_prob_u30 = (1u << 18); // 1/4096 over 2^30
    uint32_t mut_prob_u32 = 1048576u;        // 1/4096 over 2^32 (spatial Philox)
    uint32_t mig_prob_u32 = 42949673u;       // 0.01 over 2^32
    bool enable_telemetry = true;

    std::vector<uint8_t> tapes;       // n_cells * 64
    std::vector<F1Prov> prov;         // n_cells
    F1Telemetry telem;
};

// Evaluate single 128-byte combined BFF tape (exact upstream bff.inc.h semantics)
F1EvalResult f1_evaluate_tape(uint8_t tape[128], uint32_t fuel, bool bff_heads);

// Initialize F1 tapes via exact upstream cubff InitPrograms(seed_fn(0))
void f1_init_cubff(F1State& st, bool zero_init = false);

// Generate upstream Fisher-Yates shuffle indices for epoch e
void f1_cubff_shuffle(uint32_t n_cells, uint64_t seed, uint64_t epoch, std::vector<uint32_t>& shuf_idx);

// Build 2D Moore disjoint pair list for phase in 0..7 on torus (grid_w x grid_h)
// Phase 0..7 covers all 8 Moore directions (E, S, SE, SW x even/odd parity).
// Returns vector of (cell_i, cell_j) pairs of size (n_cells / 2).
void f1_build_moore_pairs(uint32_t grid_w, uint32_t grid_h, uint32_t phase,
                          uint64_t seed, uint64_t epoch, bool randomize_orient,
                          std::vector<uint32_t>& pair_idx);

// Get Philox-permuted phase index (0..7 for Moore, 0..3 for von Neumann) for encounter-epoch e
uint32_t select_permuted_phase(uint64_t seed, uint64_t epoch, uint32_t num_phases);

// Step F1 by 1 normalized encounter-epoch on CPU (single or multi-threaded)
void f1_step_epoch_cpu(F1State& st, int num_threads = 1);

// Exact upstream cubff CheckSelfRep for a single 64-byte program (common_language.h:204-277)
uint32_t f1_check_selfrep_upstream(const uint8_t prog[64], uint64_t epoch_seed, uint64_t index, uint64_t num_programs, bool bff_heads);

// Stricter orientation-specific fresh-partner causal reproduction test (parent-present vs parent-absent control)
struct F1CausalRepReport {
    bool exact_full_copy_left = false;
    bool exact_full_copy_right = false;
    bool functional_daughter_left = false;
    bool functional_daughter_right = false;
    bool left_only = false;          // true iff causal functional daughter on left only
    bool right_only = false;         // true iff causal functional daughter on right only
    bool both_orientations = false;  // true iff causal functional daughter on both orientations
    bool partial_16b_heuristic_left = false;  // explicitly labeled non-causal heuristic
    bool partial_16b_heuristic_right = false;
    uint32_t left_match_bytes = 0;
    uint32_t right_match_bytes = 0;
    uint32_t left_gen_fidelity[3] = {0, 0, 0};
    uint32_t right_gen_fidelity[3] = {0, 0, 0};
    uint32_t parent_absent_ctrl_bytes = 0;
    double zero_fraction = 0.0;
    double nop_fraction = 0.0;
    std::string classification = "none"; // exact_full_copy | functional_daughter | zero_eraser | neutral_nop | partial_motif | none
};
F1CausalRepReport f1_check_causal_selfrep(const uint8_t prog[64], uint64_t test_seed, bool bff_heads);

// Longitudinal read-only F1 snapshot JSON line (cheap aggregates + optional sampled causal diagnostics)
std::string f1_longitudinal_snapshot_json(const F1State& st, double wall_s, bool run_causal, uint32_t k_sample = 64);

// Apply I2_SPATIAL_SCRAMBLE (deterministic Philox Fisher-Yates permutation of cells)
void f1_spatial_scramble(F1State& st, uint64_t scramble_seed);

// ---- F3 State & Reference CPU Engine ----
struct F3State {
    uint32_t n_cells = 0;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    uint64_t seed = 0;
    uint64_t epoch = 0;
    bool mutable_ops = true;
    bool open_boundary = false;
    bool act_clamp = false;
    bool enable_telemetry = true;
    uint32_t mut_prob_u32 = 1048576u; // 1/4096 over 2^32

    std::vector<float> act;              // n_cells * 16
    std::vector<uint32_t> ops;           // n_cells * 16
    std::vector<float> theta;            // n_cells * 16
    std::vector<CellMetaF3> meta;        // n_cells
    std::vector<RegionMembership> reg;   // n_cells (cold Base C static layout)
    std::array<F3BankOpFP16, kF3BankOps> bank_fp16;
    std::vector<float> bank_fp32;        // 8 * 144
    std::array<double, kF3BankOps> bank_post_quant_sigma{};
    F3Telemetry telem;
    int64_t initial_total_r = 0;
};

// Initialize F3 state deterministically via Philox
void f3_init(F3State& st);

// Build 2D von Neumann disjoint pair list for phase in 0..3 (0=E-even, 1=E-odd, 2=S-even, 3=S-odd)
// When open_boundary=true, pairs wrapping across x=grid_w-1 or y=grid_h-1 are omitted.
void f3_build_vn_pairs(uint32_t grid_w, uint32_t grid_h, uint32_t phase, bool open_boundary,
                       std::vector<uint32_t>& pair_idx);

// Step F3 by 1 normalized encounter-epoch (using either explicit fixed_phase >= 0 or Philox-permuted phase)
void f3_step_epoch_cpu(F3State& st, int fixed_phase = -1, int num_threads = 1);

// FP64 shadow reference step for precision-equivalence verification (A4/H7)
void f3_step_epoch_cpu_fp64(F3State& st, std::vector<double>& act64, std::vector<double>& theta64, int fixed_phase = -1);

// Verify exact int64 resource conservation residual dR == 0
int64_t f3_conservation_residual(const F3State& st);

// Read-only standardized isolated local-transform probe on sampled F3 cells (8 probe patterns; does NOT run partner ops)
struct F3FunctionalProbeSummary {
    uint32_t n_sampled = 0;
    double mean_l2_delta = 0.0;
    double std_l2_delta = 0.0;
    double unique_fingerprint_ratio = 0.0;
    double mean_output_norm = 0.0;
    double clip_fraction = 0.0;
};
F3FunctionalProbeSummary f3_run_functional_probes(const F3State& st, uint32_t k_sample = 256, uint64_t probe_seed = 9001);

// Read-only paired encounter probe using ACTUAL CPU F3 pair law (DIFFUSE/WRITE/MUTATE/PROJ_LR + exact debits, mu=0)
struct F3PairedProbeSummary {
    uint32_t n_sampled = 0;
    double active_vs_zero_input_l2_delta = 0.0;  // causal sensitivity to partner activation stimulus
    double active_vs_fixed_law_l2_delta = 0.0;   // difference between mutable law and fixed-law masked control
    double partner_write_commit_rate = 0.0;      // fraction of sampled cells executing a funded partner write
    double partner_effective_edit_rate = 0.0;    // fraction of sampled cells actually changing partner P/theta
    double mean_resource_debit_micro = 0.0;
    double unique_code_fingerprint_ratio = 0.0;
    double unique_param_fingerprint_ratio = 0.0;
    int64_t probe_conservation_dr = 0;
};
F3PairedProbeSummary f3_run_paired_encounter_probe(const F3State& st, uint32_t k_sample = 64, uint64_t probe_seed = 9007);

// Longitudinal read-only F3 snapshot JSON line (cheap aggregates + optional paired encounter probe)
std::string f3_longitudinal_snapshot_json(const F3State& st, double wall_s, bool run_paired_probe, uint32_t k_sample = 64);

// ---- Hardened Versioned SHA-256 Transactional Atomic Checkpointing ----
struct CkptProvenance {
    std::string law_config_sha256;
    std::string binary_msl_sha256;
    std::string backend_tag;
    std::string meta_json_extra;
};

struct CkptExpected {
    bool check_shape = false;
    uint32_t n_cells = 0;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    bool check_seed = false;
    uint64_t seed = 0;
    bool check_law_sha = false;
    std::string law_config_sha256;
    bool check_flags = false;
    uint32_t expected_flags = 0;
    std::string allowed_intervention = "none"; // none | mu_toggle | spatial_scramble | act_clamp
};

bool save_f1_checkpoint(const F1State& st, const std::string& dir, const CkptProvenance& prov = {}, std::string* out_sha256 = nullptr);
bool load_f1_checkpoint(F1State& st, const std::string& dir, const CkptExpected& expected = {}, std::string* out_err = nullptr, std::string* out_sha256 = nullptr);

bool save_f3_checkpoint(const F3State& st, const std::string& dir, const CkptProvenance& prov = {}, std::string* out_sha256 = nullptr);
bool load_f3_checkpoint(F3State& st, const std::string& dir, const CkptExpected& expected = {}, std::string* out_err = nullptr, std::string* out_sha256 = nullptr);

} // namespace c3f
