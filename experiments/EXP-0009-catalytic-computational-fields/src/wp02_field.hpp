#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cpu_ref.hpp"
#include "touch_world.hpp"

namespace c3f {

class MetalEngine;

enum Wp02Law : uint32_t {
    LAW_R0_ORIG_F3 = 0,   // Exact WP-01 original F3
    LAW_R1_FROZEN = 1,    // Frozen compute rules (h/m active, no online learning)
    LAW_R2_PLAST = 2,     // Activation-dependent parametric plasticity (no WRITE_BLOCK4/SLOT)
    LAW_R3_STRUCT = 3,    // R2 + activity/modulation-modulated random single-field structural edits (no op 6)
    LAW_R3_YOKED = 4      // R2 + approximate band-calibrated activity-independent structural edit control
};

constexpr uint32_t kWp02ClampM = 1u << 0;       // clamps m[0..3] = 0
constexpr uint32_t kWp02SeverAtoM = 1u << 1;    // freezes m updates from (a, h, pred_err)
constexpr uint32_t kWp02SeverMtoA = 1u << 2;    // ignores m in pair/plasticity dynamics
constexpr uint32_t kWp02FreezePlast = 1u << 3;  // freezes R2/R3 plasticity (for eval probes)

constexpr int32_t kCostWp02Plast = 500;         // micro-units per parametric plasticity update
constexpr uint32_t kDefaultR3SlowMutU32 = 16384u;   // 1/262144 per epoch (~1/16384 per world tick)
constexpr uint32_t kDefaultR3FastMutU32 = 1048576u; // 1/4096 per epoch (~1/256 per world tick)

struct Wp02Telemetry {
    uint64_t world_ticks = 0;
    uint64_t param_updates = 0;
    uint64_t struct_proposals = 0;
    uint64_t struct_effective_edits = 0;
    uint64_t struct_noop_edits = 0;
    uint64_t struct_eff_near_rec = 0;  // x < 8
    uint64_t struct_eff_interior = 0;  // x >= 8
    uint64_t plast_debit_micro = 0;
    uint64_t local_consistency_err_micro_sum = 0; // interior a[0..3] vs pred_prev (local self-consistency)
    uint64_t quiet_cell_samples = 0;

    // Actual external sensory forecast telemetry (receptor a[8..11] BEFORE world step vs raw rec[0..3])
    uint64_t ext_pred_ticks = 0;
    uint64_t event_ticks = 0;
    double ext_pred_sq_err[4] = {};
    double zero_pred_sq_err[4] = {};
    double persist_pred_sq_err[4] = {};
    double event_pred_sq_err[4] = {};
    double event_zero_sq_err[4] = {};
};

struct Wp02State {
    F3State f3;                       // Reuses 100% of F3 state, bank, meta, resource conservation!
    std::vector<float> h;             // n_cells * 16: [0..3] fast a[0..3], [4..7] slow a[0..3] (0.99), [8..11] slow a[4..7] (0.99), [12..15] |a| mag (0.95)
    std::vector<float> m;             // n_cells * 4:  [gain, plast_gate, damping, surprise] in [-1,1]
    std::vector<float> pred_prev;     // n_cells * 4:  committed interior forecast a[8..11] BEFORE world obs
    std::vector<uint32_t> ops_init;   // whole-root epoch-0 ops reference (persisted across segments)
    std::vector<float> theta_init;    // whole-root epoch-0 theta reference (persisted across segments)
    float ext_err_receptor[4] = {};   // receptor-local external forecast error (applied ONLY at x=0 patch)
    TouchWorldState world;
    TouchWorldMode world_mode = TW_NORMAL;
    Wp02Law law = LAW_R2_PLAST;
    uint32_t ablation_flags = 0;
    uint32_t epochs_per_world_tick = 16;
    uint32_t motor_col_x = 4;         // receptor at x=0, motor at x=motor_col_x (middle H/2 rows)
    uint32_t r3_base_mut_u32 = kDefaultR3SlowMutU32;
    Wp02Telemetry wp02_telem;
};

struct Wp02FrozenEvalResult {
    uint64_t probe_seed = 0;
    uint32_t n_ticks = 0;
    bool probe_valid = false;
    bool probe_r0_masked_frozen = false;
    bool reset_dyn_state = true;
    int64_t probe_conservation_dr = 0;
    uint64_t probe_safety_flags = 0;
    uint64_t trials_harmful = 0;
    uint64_t trials_harmless = 0;
    uint64_t trials_catch = 0;
    uint64_t ext_pred_ticks = 0;
    uint64_t event_ticks = 0;
    double hit_rate = 0.0;
    double fa_rate = 0.0;
    double catch_fa_rate = 0.0;
    double net_score_per_trial = 0.0;
    double ext_pred_mse = 0.0;
    double zero_pred_mse = 0.0;
    double persist_pred_mse = 0.0;
    double event_pred_mse = 0.0;
    double event_zero_mse = 0.0;
    double ext_pred_mse_ch[4] = {};
    double motor_harmful_mean = 0.0;
    double motor_harmless_mean = 0.0;
};

struct Wp02WindowPrev {
    bool initialized = false;
    uint64_t epochs = 0;
    uint64_t world_ticks = 0;
    uint64_t trials_harmful = 0;
    uint64_t trials_harmless = 0;
    uint64_t trials_catch = 0;
    uint64_t withdraw_on_harmful = 0;
    uint64_t withdraw_on_harmless = 0;
    uint64_t withdraw_on_catch = 0;
    uint64_t damage_events = 0;
    uint64_t gain_events = 0;
    uint64_t struct_proposals = 0;
    uint64_t struct_effective_edits = 0;
    uint64_t struct_eff_near_rec = 0;
    uint64_t struct_eff_interior = 0;
    uint64_t local_consistency_err_micro_sum = 0;
    uint64_t ext_pred_ticks = 0;
    uint64_t event_ticks = 0;
    double ext_pred_sq_err[4] = {};
    double zero_pred_sq_err[4] = {};
    double persist_pred_sq_err[4] = {};
    double event_pred_sq_err[4] = {};
    double event_zero_sq_err[4] = {};
};

struct Wp02CkptExpected {
    CkptExpected base;
    bool check_law = false;
    Wp02Law law = LAW_R2_PLAST;
    bool check_world_mode = false;
    TouchWorldMode world_mode = TW_NORMAL;
    bool check_world_seed = false;
    uint64_t world_seed = 0;
    bool check_ablation_flags = false;
    uint32_t ablation_flags = 0;
    bool check_r3_mut = false;
    uint32_t r3_base_mut_u32 = 0;
    bool check_binary_sha = false;
    std::string binary_msl_sha256;
};

// Initialize WP-02 state deterministically (reusing f3_init + zeroing h, m, pred_prev + TouchWorld)
void wp02_init(Wp02State& st, uint32_t grid_w, uint32_t grid_h, uint64_t seed, uint64_t world_seed,
               Wp02Law law, TouchWorldMode wmode = TW_NORMAL, uint32_t ablation_flags = 0,
               uint32_t r3_base_mut_u32 = kDefaultR3SlowMutU32);

// Exact int64 resource conservation residual including WP-02 plasticity debits (must be 0!)
int64_t wp02_conservation_residual(const Wp02State& st);

// Read mean motor channel a[4] across the motor patch
float wp02_read_motor_patch(const Wp02State& st);

// Read mean receptor external forecast channels a[8..11] across the receptor patch BEFORE world obs
void wp02_read_receptor_pred_patch(const Wp02State& st, float out_pred[4]);

// Score receptor external forecast against raw transducer rec[0..3] vs zero & persistence baselines
void wp02_score_external_prediction(Wp02State& st, const float ext_pred[4],
                                    const float rec[4], const float prev_rec[4]);

// Inject 4-channel receptor vector additively into left-column receptor patch
void wp02_inject_receptor_patch(Wp02State& st, const float rec[4]);

// Snapshot pred_prev[c][0..3] = a[c][8..11] BEFORE world observation (strict zero-leakage)
void wp02_commit_predictions(Wp02State& st);

// Run 1 world tick (external forecast commit + world step + external score + receptor injection + field steps) on CPU
void wp02_step_world_tick_cpu(Wp02State& st, int num_threads = 1);

// Apply a single-shot dynamic functional stability perturbation at a checkpoint fork
void wp02_apply_perturbation(Wp02State& st, const std::string& kind, uint64_t pert_seed);

// Initialize window delta baseline from current state (required on segment resume / fork!)
void wp02_init_window_prev(Wp02WindowPrev& prev, const Wp02State& st);

// Read-only cloned frozen-plasticity held-out evaluation probe (zero live-state mutation, runs on Metal if provided)
Wp02FrozenEvalResult wp02_run_frozen_eval_probe(const Wp02State& st, uint64_t probe_seed,
                                                uint32_t n_ticks = 120, MetalEngine* metal = nullptr,
                                                bool reset_dyn_state = true, int num_threads = 4);

// Longitudinal read-only JSON snapshot (windowed deltas, cumulative stats, m_mean[0..3], whole-root drift, optional frozen probe)
std::string wp02_longitudinal_snapshot_json(const Wp02State& st, double wall_s,
                                            Wp02WindowPrev* prev_win = nullptr,
                                            const Wp02FrozenEvalResult* frozen_eval = nullptr);

// Hardened v3 SHA-256 checkpointing including full TouchWorldState, h, m, pred_prev, ops_init, theta_init, and F3State
bool save_wp02_checkpoint(const Wp02State& st, const std::string& dir,
                          const CkptProvenance& prov = {}, std::string* out_sha256 = nullptr);
bool load_wp02_checkpoint(Wp02State& st, const std::string& dir,
                          const Wp02CkptExpected& expected = {}, std::string* out_err = nullptr,
                          std::string* out_sha256 = nullptr);

} // namespace c3f
