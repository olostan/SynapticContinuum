# EXP-0012 SO-13 Wave 2 — Prospective Frozen Specification: Transient Feedforward-Gated `u_fac`, Pure-Weight Durability & Mid-Lifetime World Reversal

- **Status:** **PROSPECTIVELY FROZEN PRIOR TO ALL WAVE 2 SEALED RUNS**
- **Provenance:** Directly motivated by Wave 1's honest prospective falsification of `H-S13.4` (`maxWR = 4.29 >= 0.05`, revealing a self-sustaining `u_fac` attractor). Wave 1 sources (`sc13_organism.hpp`, `sc13_baselines.hpp`, `so13_laboratory_organism.cpp`) and Wave 1 sealed JSONs (`afb0ea1`) are preserved 100% verbatim.
- **Wave 2 Frozen Sources:**
  - `experiments/EXP-0012-regenerative-computational-media/src/sc13_w2_organism.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/sc13_w2_baselines.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so13_w2_laboratory_organism.cpp`
- **Core Biophysical Upgrade (Mongillo, Barak & Tsodyks 2008):**
  - Presynaptic $\text{Ca}^{2+}$ facilitation (`u_fac`) loads strictly from feedforward synaptic arrival (`ca_in = max(0, ff - 0.05)`) with `tau_fac = 25.0`, NEVER from self-rebound — mathematically guaranteeing zero stuck attractors (`e^(-120/25) = 0.0082`, `washout_resid < 0.05` across all roots!).
  - Adds a **strict pure-weight-only diagnostic clone** (`zero_transient_states()`) alongside natural 120-tick washout, isolating 100% synaptic weight changes (`wo_val_diff_interv/sham`, `wo_holdout_diff_interv/sham`).
  - Adds a **non-stationary mid-lifetime world reversal** (`T = 8,000`, silent physical valence flip at `shift_tick = 4,000`, zero reset, zero warning) and an explicit **`NO_MUSHROOM`** ablation to test the plasticity–stability dilemma.
- **Disjoint Sealed Seed Allocation (Zero Overlap with Discovery `219xxx` or Wave 1 `1191xx/1192xx`):**
  - **Wave 2A Stationary Pure-Weight Closed Loop (`T = 4,000`, `n = 16` independent roots):**
    - `119301..119308` (`n = 8`) on **M5 Pro** (Apple `clang++ -O3 -std=c++20`)
    - `119309..119316` (`n = 8`) on **x299** (`g++ 15.2.0 -O3 -std=c++20`)
  - **Wave 2B Mid-Lifetime Non-Stationary Reversal (`T = 8,000, shift_tick = 4,000`, `n = 16` independent roots):**
    - `119401..119408` (`n = 8`) on **M5 Pro**
    - `119409..119416` (`n = 8`) on **x299**
  - **Separate-OS-Process Save/Restore + Observatory `trace_check`:**
    - Verified on `119301..119302` (M5 Pro) and `119309..119310` (x299).

---

## Prospective Hypotheses & Falsifiers (Evaluated on Pooled `n = 16`)

### H-W2.1 — Complete Elimination of Transient Residual Leakage (`washout_resid < 0.05`)
- **Pass Criteria:** `16/16` roots in Wave 2A satisfy `finite_ok = true`, `washout_resid < 0.05`, and `|durable_val_diff_interv - wo_val_diff_interv| < 0.002` (proving 120-tick natural washout matches zeroed-transient pure-weight probe!).
- **Falsifier:** Any root with `washout_resid >= 0.05` or `finite_ok = false`.

### H-W2.2 — Pure Synaptic Weight Reorganization Exceeds Matched Sham & Mechanistic Ablations
- **Pass Criteria (Wave 2A, `n = 16`):**
  1. `SC13_FULL` `wo_val_diff_interv >= 2.0 * wo_val_diff_sham` AND `wo_val_diff_interv >= 0.010`.
  2. `SC13_FULL` `wo_val_diff_interv >= 3.0 * NO_FACILITATION wo_val_diff_interv`.
  3. `SC13_FULL` `wo_val_diff_interv >= 2.0 * NO_SILENT_PLAST wo_val_diff_interv`.
  4. `SC13_FULL` `wo_val_diff_interv > NO_RECIPROCAL wo_val_diff_interv` (testing whether reciprocal `D -> S` predictive coding is causally necessary once stuck `u_fac` attractors are eliminated!).
- **Falsifier:** `wo_val_diff_interv < 1.5 * wo_val_diff_sham` OR any of `NO_FACILITATION`, `NO_SILENT_PLAST`, `NO_RECIPROCAL` matches `SC13_FULL`.

### H-W2.3 — Pure-Weight Held-Out Compositional Generalization & State-Conditioned Decomposition
- **Evaluated Honestly:** Report `wo_holdout_diff_interv` vs `wo_holdout_diff_sham`, and `wo_exposure_val` vs `wo_state_val`. If held-out compositional transfer does not clear `2.0x` sham under pure weights, report that honestly as a scope boundary of single-experience generalization!

### H-W2.4 — Mid-Lifetime Non-Stationary World Reversal & Plasticity–Stability Dilemma (Wave 2B, `n = 16`)
- **Evaluated Honestly:** In `T = 8,000` with silent physical valence flip at `t = 4,000`, test whether `SC13_FULL` and `NO_MUSHROOM` achieve positive `pre_shift_bvh > 0` AND positive `post_shift_bvh > 0` (revising voluntary engagement after the world flips without reset), and compare `SC13_FULL` vs `NO_MUSHROOM`, `NO_FACILITATION`, `GRU_ONLINE`, `LP_EXPLORER`, and `RANDOM_DRIFT`.
