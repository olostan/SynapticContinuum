# EXP-0012 SO-14 — Prospective Specification: Track C (C1 SO-13 Loop Forensics & C2 M5 Pro Metal GPU Phase-Multiplexed Continuum, I30/I31)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120101..120116` (C1 `n=16` cross-host M5 Pro + x299; C2 `n=8` M5 Pro Metal GPU `120101..120108`).
- **Discovery Seeds Used:** `220101..220104` (`n=4`, M5 Pro). Zero sealed roots evaluated before freeze.
- **Frozen Implementation Files:**
  - `src/so14_track_c1_loop_forensics.cpp`
  - `src/so14_track_c2_metal_phase.mm`
- **Target Roadmap Gates:** `G2` diagnostic/forensic precursor (C1) and alternative non-rate-coded substrate feasibility (`I30`, C2). No premature gate promotion claimed from standalone dynamical prototypes.

## Part 1 — Track C1: Forensic Diagnosis of SO-13 W2 Broken Causal Loop (`I31`)
- **Paired Arms (`n=16` pooled: `120101..120108` M5 Pro + `120109..120116` x299, `T=4,000`):**
  1. `SC13_W2_ORIG_SHAM` (reproducing SO-13 W2's confounded `0.5*norm` cap + `b_s` spillover sham)
  2. `SC13_W2_EXACT_SHAM` (strict same-subspace `R_deep` bisection sham, zero `b_s` spillover + full transient reset)
  3. `C1_FIX1_UFAC_GATE` (sustained-integration `s_int` + `1/(1 + k_ne * nu_ne)` gated `u_fac`, preventing interrupter capture)
  4. `C1_FIX2_PE_FF` (decoupled feedforward `a_s` drive vs `err_s` surprise/plasticity routing)
  5. `C1_FIX1_AND_FIX2` (combined)
  6. `C1_FIX1_STRONG_NE` (stronger arousal gating ablation)
- **Preregistered Hypotheses & Falsifiers:**
  - **`H-C1.1` (Sham Elimination):** `SC13_W2_ORIG_SHAM` confirms `shamErr > 1.0`, whereas all `EXACT_SHAM` arms achieve `shamErr < 1e-4` with `16/16` finite.
  - **`H-C1.2` (Interrupter-Capture Rescue Without Attractor):** `C1_FIX1_UFAC_GATE` keeps `maxWR < 0.05` while improving `RSp` (`>= +0.10`) and `cPost` (`>= +0.15`) over `SC13_W2_EXACT_SHAM`.
  - **`H-C1.3` (Honest Rate-Coded Boundary):** Report `CH_I/CH_S` and `WO_I/WO_S` under exact same-subspace sham without concealing any residual sham drift.

## Part 2 — Track C2: M5 Pro Metal GPU Phase-Multiplexed Complex-Valued Continuum (`I30`)
- **Platform:** Apple M5 Pro GPU (`MTLResourceStorageModeShared`, runtime-compiled Metal kernel, `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise`), `n = 8` sealed roots (`120101..120108`), `N = 1024` (CPU↔Metal parity + speedup) and `N = 4096` (`T = 2,000` ticks, bandwidth & stress tests).
- **3 Regimes × 2 Models (`PHASE_COMPLEX` vs `RATE_CONTROL`, identical `W`, shunting inhibition `r/(r+0.15)`, unpresented decoy `R_decoy`):**
  1. `DISJOINT_ORTHOGONAL`
  2. `OVERLAP_25PCT` (adversarial 25% 3-way shared hub)
  3. `ADV_SAME_PHASE_INT` (exogenous interrupter arriving at exact live phase of Hypothesis A)
- **Preregistered Hypotheses & Falsifiers:**
  - **`H-C2.1` (Parity & Bandwidth):** `N=1024` CPU↔Metal `max_abs_diff < 1e-5` after 2,000 ticks; `N=4096` Metal GPU finite `8/8` with `R_decoy < 1e-3` across all regimes.
  - **`H-C2.2` (Multi-Hypothesis & Interruption Survival):** On `DISJOINT_ORTHOGONAL` and `ADV_SAME_PHASE_INT`, `PHASE_COMPLEX` achieves `POST_cA >= 0.95`, `POST_cB >= 0.95`, and `|sin(dθ_AB)| >= 0.70`, while `RATE_CONTROL` collapses (`POST_cA < 0.10, POST_cB < 0.10`).
  - **`H-C2.3` (Honest Overlap Failure Boundary):** Document exact phase-locking degradation under `OVERLAP_25PCT` (`|sin(dθ_AB)|` drop and `RATE_CONTROL` pattern merging) without hiding the failure boundary.
