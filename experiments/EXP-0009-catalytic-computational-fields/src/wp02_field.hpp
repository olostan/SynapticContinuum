#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cpu_ref.hpp"
#include "touch_world.hpp"

namespace c3f {

enum Wp02Law : uint32_t {
    LAW_R0_ORIG_F3 = 0,   // Exact WP-01 original F3
    LAW_R1_FROZEN = 1,    // Frozen compute rules (h/m active, no online learning)
    LAW_R2_PLAST = 2,     // Activation-dependent parametric plasticity (no WRITE_BLOCK4/SLOT)
    LAW_R3_STRUCT = 3,    // R2 + activity/modulation-conditioned local structural edits (no op 6)
    LAW_R3_YOKED = 4      // R2 + band-matched activity-independent structural edit control
};

constexpr uint32_t kWp02ClampM = 1u << 0;       // clamps m[0..3] = 0
constexpr uint32_t kWp02SeverAtoM = 1u << 1;    // freezes m updates from (a, h, pred_err)
constexpr uint32_t kWp02SeverMtoA = 1u << 2;    // ignores m in pair/plasticity dynamics
constexpr uint32_t kWp02FreezePlast = 1u << 3;  // freezes R2/R3 plasticity (for eval probes)

constexpr int32_t kCostWp02Plast = 500;         // micro-units per parametric plasticity update

struct Wp02Telemetry {
    uint64_t world_ticks = 0;
    uint64_t param_updates = 0;
    uint64_t struct_edits = 0;
    uint64_t plast_debit_micro = 0;
    uint64_t pred_err_micro_sum = 0;
    uint64_t quiet_cell_samples = 0;
};

struct Wp02State {
    F3State f3;                       // Reuses 100% of F3 state, bank, meta, resource conservation!
    std::vector<float> h;             // n_cells * 16: [0..7] signed trace, [8..15] unsigned |a| trace
    std::vector<float> m;             // n_cells * 4:  [gain, plast_gate, damping, surprise] in [-1,1]
    std::vector<float> pred_prev;     // n_cells * 4:  committed forecast of sensory channels 0..3 BEFORE world obs
    TouchWorldState world;
    TouchWorldMode world_mode = TW_NORMAL;
    Wp02Law law = LAW_R2_PLAST;
    uint32_t ablation_flags = 0;
    uint32_t epochs_per_world_tick = 16;
    uint32_t motor_col_x = 4;         // receptor at x=0, motor at x=motor_col_x (middle H/2 rows)
    uint32_t r3_base_mut_u32 = 1048576u; // 1/4096 base structural edit hazard
    Wp02Telemetry wp02_telem;
};

// Initialize WP-02 state deterministically (reusing f3_init + zeroing h, m, pred_prev + TouchWorld)
void wp02_init(Wp02State& st, uint32_t grid_w, uint32_t grid_h, uint64_t seed, uint64_t world_seed,
               Wp02Law law, TouchWorldMode wmode = TW_NORMAL, uint32_t ablation_flags = 0);

// Exact int64 resource conservation residual including WP-02 plasticity debits (must be 0!)
int64_t wp02_conservation_residual(const Wp02State& st);

// Read mean motor channel a[4] across the motor patch
float wp02_read_motor_patch(const Wp02State& st);

// Inject 4-channel receptor vector additively into left-column receptor patch
void wp02_inject_receptor_patch(Wp02State& st, const float rec[4]);

// Snapshot pred_prev[c][0..3] = a[c][8..11] BEFORE world observation (strict zero-leakage)
void wp02_commit_predictions(Wp02State& st);

// Run 1 world tick (world step + receptor injection + epochs_per_world_tick field steps) on CPU
void wp02_step_world_tick_cpu(Wp02State& st, int num_threads = 1);

// Apply a single-shot dynamic functional stability perturbation at a checkpoint fork
void wp02_apply_perturbation(Wp02State& st, const std::string& kind, uint64_t pert_seed);

// Longitudinal read-only JSON snapshot (world stats, pred err, modulation, turnover, dormancy, dR)
std::string wp02_longitudinal_snapshot_json(const Wp02State& st, double wall_s,
                                            const std::vector<uint32_t>* ref_ops = nullptr,
                                            const std::vector<float>* ref_theta = nullptr);

// Hardened v2 SHA-256 checkpointing including full TouchWorldState, h, m, pred_prev, and F3State
bool save_wp02_checkpoint(const Wp02State& st, const std::string& dir,
                          const CkptProvenance& prov = {}, std::string* out_sha256 = nullptr);
bool load_wp02_checkpoint(Wp02State& st, const std::string& dir,
                          const CkptExpected& expected = {}, std::string* out_err = nullptr,
                          std::string* out_sha256 = nullptr);

} // namespace c3f
