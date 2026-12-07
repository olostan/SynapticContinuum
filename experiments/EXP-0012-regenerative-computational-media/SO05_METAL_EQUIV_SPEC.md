# SO-05 Prospective Numerical & Scientific Equivalence Specification

**Status:** Prospective Gate (authored prior to inspecting any GPU holdout results, per Issue #53 §7)  
**Target Law:** `step_so04_f12` (`src/so04_family_f12.hpp`, frozen) under `SO04_DualComp_P2` and `SO04_F12_Quiet` (`src/so04_apparatus.hpp`, frozen)  
**Reference Substrate:** CPU `PersistentPool` (`src/so03_pool.hpp`)  
**Candidate Substrate:** Batched Metal 4 GPU Engine (`src/so05_metal_engine.hpp/.mm`)

---

## 1. Frozen Compiler, Precision, and Execution Rules

1. **CPU Reference Build Flags (from `Makefile`, frozen):**
   - `clang++ -std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread`
2. **Metal Host Build Flags:**
   - `clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -fobjc-arc -ObjC++ -framework Metal -framework Foundation`
3. **Metal Shader Compilation Options (`MTLCompileOptions`):**
   - `compileOptions.fastMathEnabled = NO` (mandatory strict IEEE-754 `float32`).
   - No `half` / `fp16` / mixed-precision types in any state, accumulation, or weight update.
   - No `fast::` math intrinsics (`fast::sin`, `fast::cos`, `fast::tanh`, etc. are forbidden).
4. **Determinism & Memory Discipline:**
   - Gather-only CSR traversal with double-buffered ping-pong state arrays (`cur` -> `next`).
   - Zero racy `atomic` writes or scatter updates on node or edge state.
   - Shared immutable CSR topology (`row_ptr`, `src`, `edge_kind`, `role`, `coeff_jitter`, `angle_jitter`) with strictly isolated per-arm mutable buffers in `MTLResourceStorageModeShared`.

---

## 2. Mutable State Inventory Covered by Parity Checks

Every equivalence gate verifies **all 16 mutable node fields** and **all edge weights**:

- **Core & Eligibility Node Fields (10):** `a`, `r`, `m`, `q`, `v`, `e_fast`, `e_slow`, `p_coinc`, `s_slow`, `r_exc`
- **SO-04 F12 Node Fields (6):** `d_dend`, `v_vip`, `nu_nov`, `h_bore`, `bg_b_base`, `r_inter`, `e_sens` *(Note: 17 total node arrays including `s_slow`, all checked; `s_slow` is identically `0.0f` in `step_so04_f12`)*
- **Edge Weights:** `w_e[0 .. E-1]` (both `ek == 8` plastic edges and non-`ek == 8` immutable weights)
- **Finite & Integrity Invariants:** Zero `NaN` or `Inf` in any mutable field; `ok == true`; `sensory_writes` / `ctx_writes` unchanged during silent steps (`sw_ok == true`).

---

## 3. Equivalence Gates & Prospective Pass Criteria

### Gate 1 — 1-Step Deterministic State Parity
- **Scope:** `SO04_DualComp_P2` and `SO04_F12_Quiet` at `N = 16,384` and `N = 65,536`, for `B = 1` and `B = 4`.
- **Initial Conditions Tested:**
  1. Cold silence (zeroed post-init state)
  2. Seeded non-zero state (exercising all roles `0..12`)
  3. Active cue-stimulated state (`a > 0.14`, `coinc > 0`, `ek == 8` LTP/LTD + budget normalization active, `d_dend > 0`, `v_vip > 0`, `nu_nov > 0`, `h_bore > 0`)
- **Pass Criteria:**
  - `max_abs_diff <= 1e-6` across **all** mutable node fields and **all** `w_e` weights.
  - `max_abs_diff == 0.0` on non-`ek == 8` weights (no spurious writes).
  - Zero `NaN` / `Inf` (`ok == true`).

### Gate 2 — Multi-Step Trajectory Parity (`T = 100, 1000, 5000` steps)
- **Scope:** `N = 16,384` at `T = 100, 1000, 5000`; `N = 65,536` at `T = 100, 1000`. Tested on both `SO04_DualComp_P2` and `SO04_F12_Quiet`.
- **Regimes:**
  - **(a) Cold silence:** `max_abs_diff <= 1e-6` at all horizons.
  - **(b) Seeded silence (spontaneous ITI/BG dynamics):**
    - `T = 100`: `max_abs_diff <= 5e-5`, `mean_abs_diff <= 1e-6`
    - `T = 1000`: `max_abs_diff <= 5e-4`, `mean_abs_diff <= 1e-5`
    - `T = 5000`: `max_abs_diff <= 5e-3`, `mean_abs_diff <= 1e-4`
  - **(c) Active sensory learning (cue + ITI + `ek == 8` plasticity):**
    - Same node bounds as (b), plus `max_abs_diff(w_e) <= 1e-5` (`T=100`), `<= 1e-4` (`T=1000`), `<= 5e-4` (`T=5000`).
  - **(d) Causal interventions:** `CUT_BG_TO_A`, `CUT_A_TO_E`, `CUT_BG_B_TO_REC_B` (`CUT_BG_B`) over `T = 100` and `T = 1000`, verifying both trajectory parity (`max_abs_diff <= 5e-4`) and expected causal ablation effect.
  - **(e) Checkpoint / Fork:** Run `T = 500` steps on GPU, read back full state, fork into independent post-fork trajectories (GPU vs CPU) for `T = 500` steps; verify `0.0` state discontinuity at fork and `max_abs_diff <= 5e-4` post-fork.
  - **(f) No hidden sensory writes (`sw_ok`):** Verify `sensory_writes` and `ctx_writes` remain strictly constant across all silent/ITI steps, with no GPU write path to sensory-cue buffers.

### Gate 3 — Batched (`B = 4, 8`) vs Unbatched (`B = 1`) Equivalence & Zero Cross-Arm Contamination
- **Exact Batch-Size Invariance:**
  - Run arm `k` inside `B = 4` and `B = 8` batches with identical initial state, weights, intervention, and cue schedule as a `B = 1` GPU run for `T = 1, 100, 1000` steps.
  - **Pass Criterion:** `max_abs_diff == 0.0` (exact bitwise float32 equality, `0` ULPs) across all mutable node fields and `w_e`.
- **Zero Cross-Arm Contamination:**
  - Initialize `B = 8` arms identically. Perturb **arm 0 only** (high-amplitude cue + `CUT_BG_TO_A` + perturbed `w_e`). Run `T = 1000` steps.
  - **Pass Criterion:** Arms `1..7` must have `max_abs_diff == 0.0` (exact bitwise float32 equality) against an unperturbed `B = 1` reference run across all mutable node fields and `w_e`.

### Gate 4 — Long-Horizon Behavioral Endpoint Equivalence (Paired Independent Roots)
- **Scope:** `n >= 4` paired independent graph/state roots (`seeds = {101, 202, 303, 404}`) at `N = 16,384` and `N = 65,536`, run for `T = 5,000` steps (baseline + learning + consolidation/ITI + recall probe) under `NONE` and interventions (`CUT_BG_TO_A`, `CUT_A_TO_E`, `CUT_BG_B_TO_REC_B`).
- **Paired Per-Root Endpoints Checked (distribution & causal contrasts, not just aggregate mean):**
  1. Mean and 95th-percentile of `a` for `A` (`role 1..4`) and `B` (`role 8..11`).
  2. Mean `w_e` (`ek == 8`) and fraction of potentiated edges (`w_e > w_init + 0.05`).
  3. Mean `d_dend`, `v_vip`, `nu_nov`, `h_bore`, `bg_b_base`.
  4. Causal intervention contrasts (`NONE - CUT_BG_TO_A`, `NONE - CUT_A_TO_E`, `NONE - CUT_BG_B_TO_REC_B`) on recall/consolidation readout.
- **Pass Criteria:**
  - Per-root paired difference `|GPU_i - CPU_i| <= 1e-3` on all mean observables and `<= 1e-2` on 95th-percentile / fraction endpoints.
  - 100% sign and direction agreement on all causal intervention contrasts across all `n >= 4` paired roots.
  - Zero `NaN` / `Inf` across all arms and roots.

---

## 4. Failure & Escalation Protocol

- If Gate 1 fails (`max_abs_diff > 1e-6`): halt Gate 2–4 certification; report exact field, node/edge index, role, and CPU vs GPU values to `@metal-arch` for kernel fix.
- If Gate 3 fails (`max_abs_diff != 0.0`): halt; treat as a buffer-stride or cross-arm indexing bug.
- If Gate 2 exceeds tight trajectory bounds at `T = 1000..5000` solely due to 1-ULP transcendental drift in chaotic BG oscillators, report exact drift curve and evaluate Gate 4 behavioral equivalence before deciding pass/fail.

---

## 5. Gate 4b Addendum — Distributional & Behavioral Equivalence on Chaotic `T = 5000` Trajectories (Prospective)

Because `T >= 1000` free-running Kuramoto-Hopf BG oscillators exhibit Lyapunov amplification of 1-ULP IEEE-754 transcendental rounding differences, single-step snapshots (`t = 5000`) are phase-shifted between CPU and GPU. Gate 4b defines **prospective distributional and time-averaged behavioral equivalence** over `n = 4` independent roots (`101, 202, 303, 404`) at `N = 16,384` for both `SO04_DualComp_P2` and `SO04_F12_Quiet` (`T = 5,000` steps: 500-step baseline, 3 cue blocks, ITI consolidation, and 500-step evaluation window `t = 4500..5000` with recall probe at `t = 4900..4916`), across `NONE`, `CUT_BG_TO_A`, `CUT_A_TO_E`, and `CUT_BG_B_TO_REC_B`:

1. **Event Rate / Burst Count Distribution (`t = 1000..5000`, `A` or `B` population mean `> 0.05`):**
   - `|mean_bursts_gpu - mean_bursts_cpu| / max(1.0, mean_bursts_cpu) <= 0.05` (aggregate across `n = 4` roots).
2. **Mean Burst Dwell Time (`t = 1000..5000`):**
   - `|mean_dwell_gpu - mean_dwell_cpu| / max(1.0, mean_dwell_cpu) <= 0.05`.
3. **Time-Averaged Activity & Weight Distributions (`t = 1000..5000` and `t = 5000` `w_e`):**
   - `|mean_a_gpu - mean_a_cpu| <= 0.02`, `|mean_b_gpu - mean_b_cpu| <= 0.02`, `|mean_w_ek8_gpu - mean_w_ek8_cpu| <= 0.02` (aggregate across `n = 4` roots).
4. **Causal Intervention Contrast Direction & Magnitude (500-step window `t = 4500..5000`):**
   - `100%` sign agreement on aggregate causal contrasts (`NONE - CUT_BG_TO_A`, `NONE - CUT_A_TO_E`, `NONE - CUT_BG_B_TO_REC_B`) where `|contrast| > 1e-3`, AND `|contrast_gpu - contrast_cpu| <= 0.05`.

