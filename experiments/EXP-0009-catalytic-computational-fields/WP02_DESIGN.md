# EXP-0009 (C³-F) — WP-02 Activity-Dependent Computational Fields Design & Campaign

**Status:** `IMPLEMENTED & BOUNDED-VALIDATED — READY FOR PRE-EXECUTION CODE REVIEW` (Long campaign **NOT YET LAUNCHED**; awaiting Principal Researcher review and explicit owner release).  
**Law Version:** `wp02_v1`  
**Branch:** `experiment/exp-0009-c3f-wp01` (PR #28)  
**Date:** 2026-12-03  
**Preservation Guarantee:** All WP-01 laws (`F1` exact upstream `cubff@f212e849` + 2D spatial, `F3` original `R0`), WP-01 Track A (`A1–A7`), WP-01 preflight (`preflight_profile.json`), WP-01 expanded manifest (`configs/wp01_expanded_manifest.yaml`), and `K2-distill` pilot (`src/k2_pilot.py`) remain intact and verified.

---

## 1. Mathematical Physics (`wp02_v1`, Fixed Allocation, Unique Physical Owner)

Built cleanly atop the validated F3 16-channel substrate (`a[16]`, `P[16]`, `theta[16]`, 8-op FP16 bank `||UV^T||_2 <= 0.5`, integer `r_micro` with exact `dR == 0` conservation, `RegionMembership` cold table) on an open-boundary `128 x 128` (`N = 16,384`) grid:

### 1.1 Compact Per-Cell State Extensions (`96 B/cell` added)
1. **Dual-Component Residual Eligibility Trace `h[16]` (FP32, 64 B):**
   - `h[0..3]` fast signed trace (`decay = 0.5`), `h[4..7]` medium signed trace (`decay = 0.85`).
   - `h[8..15]` unsigned magnitude trace (`0.85 * h[8+c] + 0.15 * |a[c]|` for `c = 0..7`) so fast `(+a, -a)` oscillations never cancel to zero and remain distinguishable from dormancy.
2. **Reciprocal Modulation Vector `m[4]` (FP32, 16 B, bounded `[-1, +1]`):**
   - `m[0]` (gain): scales `PROJ_LR` step by `0.5 + 0.5 * sigmoid(2*m[0]) ∈ [0.5, 1.0]` (never exceeds FP16 bank `0.5` spectral bound or destabilizes `MIX`).
   - `m[1]` (plasticity gate): scales local `R2`/`R3` learning rate by `sigmoid(2*m[1]) ∈ (0, 1)`.
   - `m[2]` (damping/leak): applies multiplicative leak `a[c] *= (1 - 0.05 * sigmoid(2*m[2]))` so quiet dormancy (`a -> 0`) is a true attractor without constant bias.
   - `m[3]` (surprise/significance): homeostatically decays (`0.9 * m[3] + 0.1 * tanh(0.5 * pred_err + 0.5 * (|a[2]| + |a[3]|))`) and reciprocally regulates `m[0..2]`.
3. **Zero-Leakage Committed Forecast `pred_prev[4]` (FP32, 16 B):**
   - At the start of each world tick **BEFORE** `touch_world_step` and receptor injection, `pred_prev[c][0..3] = a[c][8..11]`. After world injection and field step, local prediction error `err = a[0..3] - pred_prev[0..3]` is computed with zero future leakage.

### 1.2 Uniform Per-Cell Step & Named Law Families
To avoid open-boundary phase asymmetry (edges skipped in 1/4 von Neumann phases), `h`, `m`, leak, `R2`, and `R3` run in a dedicated uniform per-cell kernel (`wp02_cell_step_kernel`, `gid < n_cells`) after every pair phase:
- **`R0` (`wp01_f3_orig`):** Unmodified WP-01 F3 law (`WRITE_BLOCK4/SLOT`, `MUTATE_PARAM`, no `h/m`).
- **`R1` (`wp02_r1_frozen`):** Frozen compute rules (`op_id ∈ {6,7}` masked to `NOP`, `mu = 0`), `h/m` active (plus `B_R1_FIXED_GAIN` with `kWp02ClampM`).
- **`R2` (`wp02_r2_plast`):** Activation-dependent parametric plasticity, **NO `WRITE_BLOCK4/SLOT`**. Activity-gated update with gated resource cost (`kCostWp02Plast = 500` micro-units, exact `dR == 0`):
  $$\Delta\theta_k = \sigma(2 m_1)\,\big(0.02\,\mathrm{clip}(\tfrac{1}{4}\!\sum e_c, -1, 1)\,h_k - 0.002\,|h_k|\,\theta_k\big)$$
  Because weight decay scales with `|h_k|`, **dormant cells (`h_k = 0`) retain `theta` with zero erasure** (verified in `W0`).
- **`R3` (`wp02_r3_struct`):** `R2` parametric plasticity PLUS bounded local single-field structural edits whose hazard scales with `p_base * (0.2 + 1.8 * sigmoid(2*m[1]) * (0.5 + 0.5 * max(0, m[3])))`, explicitly excluding `op_id ∈ {6, 7}` so privileged block-copy cannot re-enter.
- **`R3_YOKED` (`wp02_r3_yoked`):** Band-matched (`x < 8` vs `x >= 8`) activity-independent structural edit control with matched edit rate but zero dependence on `(h, m)`.
- **Built-in Causal Modulation Ablations (`ablation_flags`):** `kWp02ClampM` (`m = 0`), `kWp02SeverAtoM` (freeze `a -> m`), `kWp02SeverMtoA` (ignore `m -> a`), `kWp02FreezePlast` (freeze `R2`/`R3`).

---

## 2. Minimal Deterministic Closed-Loop Touch/Withdrawal World (`src/touch_world.hpp`)

Strictly isolated from field memory except declared boundary ports (`x = 0` middle `H/2` rows receptor patch; `x = 8` for `128x128` / `x = 4` for `32x32` motor patch):
- **Receptors (additive bounded `clamp(a[c] + rec[c], -4, 4)`):** `ch0` = contact, `ch1` = precursor cue (`+1` harmful, `-1` harmless), `ch2` = delayed damage (`+2.0`), `ch3` = safe resource gain (`+1.0`).
- **Motor:** `withdraw` iff mean `a[4] > +0.25`.
- **Anti-Shortcut Protocol:** Balanced 45% harmless / 45% harmful / 10% cue-only catch trials; jittered `ITI ∈ [8, 20]` ticks AND jittered `T_cue ∈ [2, 4]` ticks (no clock shortcut); `cost_dmg = 4.0`, `cost_opp = 1.0`, `safe_gain = 1.0`; `K_world = 16` field epochs per world tick.
- **Controls & Baselines:** `always-withdraw`, `never-withdraw`, `random-50/50`, `cue-oracle` (privileged labeled), information-matched `local linear learner` (receptor patch only), `TW_YOKED_OUTCOME` (same `ch0/ch1`, shuffled `ch2/ch3`), `TW_DISCONNECTED_ACTUATOR`, `TW_DISCONNECTED_SENSOR`.
- **Full-State Checkpointing:** `TouchWorldState` + `h` + `m` + `pred_prev` + `F3State` are serialized in v2 SHA-256 checkpoints (`W4` verified 100% bit-exact across fresh OS-process restart).

---

## 3. Revised 7–8 h Proposed Campaign (`configs/wp02_campaign_manifest.yaml`)

`360 min` nominal simulation (`54m` broad/controls + `252m` protected deep lifetimes + `54m` equal-epoch stability perturbations) + `60 min` offline analysis reserve inside an `8.0 h` monotonic hard cap (`7.0 h` simulation cap):
- **Broad & Controls (`54m` / 15%):** `B_R1_FROZEN` (`3 × 6m = 18m`), `B_R3_YOKED` (`3 × 6m = 18m`), `B_A2_YOKED_WORLD` (`2 × 6m = 12m`), `B_R1_FIXED_GAIN` (`1 × 6m = 6m`).
- **Protected Deep Lifetimes (`252m` / 70%):** Retained WP-01 references `D_F1_CUBFF_REF` (`1 × 45m`, CPU) and `D_R0_F3_ORIG` (`1 × 45m`, Metal), plus WP-02 `D_R2_PLAST` (`1 × 45m + 2 × 18m = 81m`, Metal) and `D_R3_STRUCT` (`1 × 45m + 2 × 18m = 81m`, Metal).
- **Dynamic Functional Stability Perturbations (`54m` / 15%, forked at `22.5m` from `D_R2_PLAST` & `D_R3_STRUCT` seed 101, exact equal-epoch sham vs perturbation):** `I1_RESET_VS_SHAM` (`reset_act`), `I2_TARGETED_LESION` (`lesion_corridor`), `I3_MOD_SEVER` (`sever_mod`).
- **Measured WP-02 Preflight Throughput (`preflight_wp02_profile.json`, Apple M5 Pro, `128x128`, `dR = 0`):**
  - `R2_plast_128x128`: Metal **`9,216.50 ep/s`** (`576.03 world_ticks/s`) vs 18-thread CPU `921.89 ep/s` (**10.00× speedup** -> ~24.9M field epochs / ~1.55M world ticks per 45 m deep root!).
  - `R3_struct_128x128`: Metal **`8,906.94 ep/s`** (`556.68 world_ticks/s`) vs 18-thread CPU `517.83 ep/s` (**17.20× speedup** -> ~24.0M field epochs / ~1.50M world ticks per 45 m deep root!).

---

## 4. Independent Inheritance Handoff Notes (WP-04b & K3)

- **`K2-distill`:** Retained intact (`src/k2_pilot.py`, separate 2.5–3.5 h slot, readiness gate hardened per PI checklist).
- **`WP-04b` (Mechanistic LLM Extraction):** Will target the exact same `304 B/op` FP16 rank-4 ABI (`y = clip(x + U(V^T x) + b, -4, 4)`) via cross-layer causal patching and directional Jacobians into shared sensory coordinates, compared against `K2-distill`, random/shuffled, and teacher-free correction.
- **`K3` (Contextual Modulation Inheritance):** Maps cleanly onto WP-02's 4D modulation state `m[0..3]` (`gain`, `plasticity_gate`, `damping`, `surprise/significance`), testing causal `experience -> m` and `m -> behavior` pathways against semantic-only, random, and shuffled controls without runtime LLMs or subjective claims.
