# EXP-0009 (C³-F) — WP-02 Activity-Dependent Computational Fields Design & Campaign

**Status:** `COMPLETED — HISTORICAL DESIGN RECORD` (Official 26-root WP-02 campaign completed in `6.02 h` at commit `52fb73a239546c75886de305d14de5317909e568`; see [REPORT.md](REPORT.md) §§7–9 for final results).  
**Law Version:** `wp02_v2` (revised per Principal Researcher WP-02 review [PR #28 comment 7397635090](https://github.com/olostan/SynapticContinuum/pull/28#issuecomment-7397635090))  
**Branch:** `experiment/exp-0009-c3f-wp01` (PR #28)  
**Date:** 2026-12-03  
**Preservation Guarantee:** All WP-01 laws (`F1` exact upstream `cubff@f212e849` + 2D spatial, `F3` original `R0`), WP-01 Track A (`A1–A7`), WP-01 preflight (`preflight_profile.json`), WP-01 expanded manifest (`configs/wp01_expanded_manifest.yaml`), and `K2-distill` pilot (`src/k2_pilot.py`) remain intact and verified.

---

## 1. Mathematical Physics (`wp02_v2`, Fixed Allocation, Unique Physical Owner)

Built cleanly atop the validated F3 16-channel substrate (`a[16]`, `P[16]`, `theta[16]`, 8-op FP16 bank `||UV^T||_2 <= 0.5`, integer `r_micro` with exact `dR == 0` conservation, `RegionMembership` cold table) on an open-boundary `128 x 128` (`N = 16,384`) grid:

### 1.1 Compact Per-Cell State Extensions (`96 B/cell` added)
1. **World-Tick-Scale Multi-Timescale Eligibility Trace `h[16]` (FP32, 64 B):**
   - `h[0..3]`: fast signed trace of sensory channels `a[0..3]` (`decay = 0.50`, half-life 1 epoch).
   - `h[4..7]`: **world-tick-scale slow signed trace of sensory `a[0..3]`** (`decay = 0.99`, half-life `~69` epochs ≈ `4.3` world ticks; preserves `0.99^48 = 61.7%` across a 3-world-tick cue-to-consequence delay, verified in `W0`).
   - `h[8..11]`: **world-tick-scale slow signed trace of motor/internal `a[4..7]`** (`decay = 0.99`).
   - `h[12..15]`: medium unsigned magnitude trace (`0.95 * h[12+c] + 0.05 * 0.5 * (|a[c]| + |a[4+c]|)`) for homeostatic gain/damping regulation without fast-oscillation cancellation.
2. **Reciprocal Modulation Vector `m[4]` (FP32, 16 B, bounded `[-1, +1]`):**
   - `m[0]` (gain): scales `PROJ_LR` step by `0.5 + 0.5 * sigmoid(2*m[0]) ∈ [0.5, 1.0]` (preserves FP16 bank `0.5` spectral bound).
   - `m[1]` (plasticity gate): scales local `R2`/`R3` learning rate by `sigmoid(2*m[1]) ∈ (0, 1)`.
   - `m[2]` (damping/leak): applies multiplicative leak `a[c] *= (1 - 0.05 * sigmoid(2*m[2]))` (note: multiplicative leak permits exact dormancy when `a = 0, ops = NOP`; random fields with nonzero `MIX` `theta` remain bounded rather than guaranteed zero, verified in `W0`).
   - `m[3]` (surprise/significance): homeostatically integrates local error magnitude + delayed damage/gain salience (`|a[2]| + |a[3]|`) and reciprocally regulates `m[0..2]`.
3. **Actual External Sensory Forecast vs Local Self-Consistency:**
   - **External Sensory Forecast (zero-leakage):** Before `touch_world_step` on every world tick, the mean receptor-patch forecast `ext_pred[0..3] = mean_{x=0, y∈[y0,y1)} a[8..11]` is committed and scored against the raw transducer output `rec[0..3]` (including zero pulses) alongside **zero-forecast (`rec^2`)**, **persistence (`(rec - prev_rec)^2`)**, and **event-conditioned MSE** baselines.
   - **Receptor-Local Error Only:** `ext_err_receptor[0..3] = clip(rec - ext_pred, -4, 4)` is applied **only** at the receptor patch (`x = 0, y ∈ [y0, y1)`), never broadcast to interior cells.
   - **Interior Local Self-Consistency:** Interior cells compute purely local `a[0..3] - pred_prev[0..3]` (honestly logged as `local_consistency_err_micro_sum` / `win_local_consistency_err`, never conflated with external sensory prediction).
   - **Finite-Value Safety Guards:** Both CPU (`sanitize_f32`) and Metal (`sanitize_f32_gpu`) guard `a`, `h`, `m`, `pred_prev`, and `theta` via `isfinite()` before arithmetic and `rint()`, flagging `kSafetyNonFinite` on any `NaN`/`Inf` (explicitly tested in `W0`).

### 1.2 Uniform Per-Cell Step & Named Law Families
- **`R0` (`wp01_f3_orig`):** Unmodified WP-01 F3 law (`WRITE_BLOCK4/SLOT`, `MUTATE_PARAM`, no `h/m`), tested both as `256x256` standalone (`D_R0_F3_ORIG`) and matched `128x128` embodied (`B_R0_WORLD`).
- **`R1` (`wp02_r1_frozen`):** Frozen compute rules (`op_id ∈ {6,7}` masked to `NOP`, `mu = 0`), `h/m` active.
- **`R2` (`wp02_r2_plast`):** Activation-dependent **channel-aligned** parametric plasticity, **NO `WRITE_BLOCK4/SLOT`**, resource-gated (`kCostWp02Plast = 500` micro-units, exact `dR == 0`):
  $$\Delta\theta_k = \sigma(2 m_1)\,\big(0.02\,\mathrm{err}_{k \bmod 4}\,h_k - 0.002\,|h_k|\,\theta_k\big)$$
  Channel alignment eliminates cross-channel scalar cancellation (verified in `W0`), while `|h_k|`-gated decay preserves dormant `theta` bit-for-bit.
- **`R3` (`wp02_r3_struct`):** `R2` parametric plasticity PLUS **activity/modulation-modulated random single-field structural edits** (hazard `r3_base_mut_u32 * (0.2 + 1.8 * sigmoid(2*m[1]) * (0.5 + 0.5 * max(0, m[3])))`, excluding `op_id ∈ {6, 7}`). Manifest-configured via `--r3-mut-prob`:
  - **Primary slow consolidation timescale (`D_R3_STRUCT_SLOW`):** `1 / 262,144` per epoch (`1 / 16,384` per world tick, `1/64` of the `wp02_v1` rate).
  - **Fast comparator (`D_R3_STRUCT_FAST`):** `1 / 4,096` per epoch.
  - Explicitly logs `struct_proposals`, `struct_effective_edits`, `struct_noop_edits`, `struct_eff_near_rec` (`x < 8`), and `struct_eff_interior` (`x >= 8`).
- **`R3_YOKED` (`wp02_r3_yoked`):** Approximate band-calibrated (`0.70` near receptor `x < 8`, `0.55` interior) activity-independent structural edit control with realized per-band edit rates logged directly for honest comparison.
- **Separated Causal Modulation Ablations (`ablation_flags` & perturbations):** `kWp02ClampM` (`clamp_m`), `kWp02SeverAtoM` (`sever_a_to_m`), `kWp02SeverMtoA` (`sever_m_to_a`), `kWp02FreezePlast` (`freeze_plast`).

---

## 2. Minimal Deterministic Closed-Loop Touch/Withdrawal Sensory-Feedback World (`src/touch_world.hpp`)

Strictly isolated from field memory except declared boundary ports (`x = 0` middle `H/2` rows receptor patch; `x = 8` for `128x128` / `x = 4` for `32x32` motor patch). Honestly labeled a **sensory-feedback world** (damage/gain pulses drive receptor channels `ch2`/`ch3`, not ecological `r_micro` selection):
- **Contact-to-Action Window:** `TW_PHASE_CONTACT_SENSE` (2 world ticks presenting physical contact `ch0 = 1` + cue `ch1`) followed by `TW_PHASE_CONTACT_SCORE` (reads motor `a[4] > +0.25` and scores withdrawal), enabling **both** `A1` physical touch-withdrawal reflexes (from `ch0` alone) and `A2` cue-selective discrimination (`W1` verified both `hit = 1.0`).
- **Arbitrary Per-World Polarity:** `harmful_polarity ∈ {+1, -1}` derived from `world_seed & 1` (optional `forced_polarity`), preventing fixed-sign shortcuts (`W2` verifies `local_linear = +15.0 > fixed_direct_cue = -79.0` on `-1` polarity worlds).
- **Incidence-Matched Yoked Control:** `TW_YOKED_OUTCOME` delivers `45%` damage / `45%` gain / `10%` silent pulses independent of motor action, matching `TW_NORMAL` trial incidence.
- **Windowed Longitudinal Telemetry & Cloned Frozen-Plasticity Eval Probes:**
  - `wp02_longitudinal_snapshot_json` emits windowed counter deltas (`win_hit_rate`, `win_fa_rate`, `win_catch_fa_rate`, `win_net_score_per_trial`, `win_ext_pred_mse` vs `win_zero_pred_mse`/`win_persist_pred_mse`, `win_struct_effective_edits`), per-component `m_mean[0..3]`, and whole-root `op_hamming_drift`/`theta_l1_drift` relative to checkpoint-persisted `(ops_init, theta_init)`.
  - `wp02_run_frozen_eval_probe` clones live state with `kWp02FreezePlast` (zero live-state mutation, zero probe-time learning) and evaluates `120` held-out world ticks at `--causal-interval-epochs` and `analyze_checkpoint`.
- **Hardened v3 SHA-256 Checkpoints:** Validates exact `body_len == expected_body_len` BEFORE allocation/memcpy; persists `f3.mut_prob_u32`, `ops_init`, `theta_init`, `ext_err_receptor`, `TouchWorldState`, `h`, `m`, `pred_prev`; validates shape, seed, law, world_mode, world_seed, ablation_flags, `r3_base_mut_u32`, `law_config_sha256`, and `binary_msl_sha256` (`W4` verified bit-exact fresh OS-process restart, sham parity, and negative rejection of wrong law/shape/seed/world_mode/corrupted payload).

---

## 3. Revised 7–8 h Proposed Campaign (`configs/wp02_campaign_manifest.yaml`)

`360 min` nominal simulation (`54m` broad/controls + `252m` protected deep lifetimes + `54m` equal-epoch stability perturbations) + `60 min` offline analysis reserve inside an `8.0 h` monotonic hard cap (`7.0 h` simulation cap), 26 root tasks:
- **Broad & Controls (`54m` / 15%):** `B_R1_FROZEN` (`18m` s101 + `6m` s103 = `24m`), `B_R3_YOKED` (`18m` s101, `1/262144`), `B_R0_WORLD` (`6m` s101, matched `128x128` embodied `R0`), `B_A2_YOKED_WORLD` (`6m` s101, `1/262144`).
- **Protected Deep Lifetimes (`252m` / 70%):** Retained WP-01 references `D_F1_CUBFF_REF` (`45m` s101, CPU) and `D_R0_F3_ORIG` (`27m` s101, Metal `256x256`), plus WP-02 `D_R2_PLAST` (`45m` s101 + `2 × 18m` `[103, 107]` = `81m`), `D_R3_STRUCT_SLOW` (`45m` s101 + `2 × 18m` `[103, 107]` = `81m`, `1/262144`), and `D_R3_STRUCT_FAST` (`18m` s101, `1/4096`).
- **Dynamic Functional Stability Perturbations & Separated Modulation Ablations (`54m` / 15%, forked at `22.5m` from `D_R2_PLAST` & `D_R3_STRUCT_SLOW` s101, exact equal-epoch sham vs perturbation):** `I1_RESET_VS_SHAM` (`reset_act`), `I2_TARGETED_LESION` (`lesion_corridor`), `I3_MOD_ABLATION` (`sever_a_to_m` on `R2` + `sever_m_to_a` on `R3`).
- **Measured WP-02 v2 Preflight Throughput (`preflight_wp02_profile.json`, Apple M5 Pro, `128x128`, `dR = 0`):**
  - `R2_plast_128x128`: Metal **`9,147.48 ep/s`** (`571.72 world_ticks/s`) vs 18-thread CPU `710.13 ep/s` (**12.88× speedup**).
  - `R3_struct_128x128`: Metal **`8,798.96 ep/s`** (`549.94 world_ticks/s`) vs 18-thread CPU `448.96 ep/s` (**19.60× speedup**).

---

## 4. Independent Inheritance Handoff Notes (WP-04b & K3)

- **`K2-distill`:** Retained intact (`src/k2_pilot.py`, separate 2.5–3.5 h slot, readiness gate hardened per PI checklist).
- **`WP-04b` (Mechanistic LLM Extraction):** Will target the exact same `304 B/op` FP16 rank-4 ABI (`y = clip(x + U(V^T x) + b, -4, 4)`) via cross-layer causal patching and directional Jacobians into shared sensory coordinates, compared against `K2-distill`, random/shuffled, and teacher-free correction.
- **`K3` (Contextual Modulation Inheritance):** Maps cleanly onto WP-02's 4D modulation state `m[0..3]` (`gain`, `plasticity_gate`, `damping`, `surprise/significance`), testing causal `experience -> m` and `m -> behavior` pathways against semantic-only, random, and shuffled controls without runtime LLMs or subjective claims.
