# SO-15 Prospective Specification — Track 1A: Matched-Optimizer Epistemic Saccades, Non-Oracle Alignment & Vector-F `I42` Multi-Horizon Consistency

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_track1a_epistemic_saccades_i42.cpp`
- **Target Host & Seed Band:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`), `n = 16` independent roots (`122101..122116`, strictly disjoint from discovery `222101..222116`).
- **Output Artifact:** `runs/so15_sealed/track1a_epistemic_saccades_i42_lenobox.json` (with full `per_root` records).

## 1. Scientific Questions & Prospective Hypotheses

1. **`H-1A.1` (Optimizer Confound Decomposition & Active Epistemic Gain):**
   - Across the 2×2 matched-optimizer factorial (`{RESPONSE_ONLY, HANDSPLIT_SACCADE}` × `{NLMS, RLS}`), quantify the exact share of SO-14 Track E's gain attributable to optimizer conditioning (`RLS` vs `NLMS`) vs active epistemic saccade gating.
   - **Prospective criterion:** At matched NLMS, `HANDSPLIT_SACCADE_NLMS` and `I42_MULTI_HORIZON_NLMS` both exceed `NO_ORGAN_WORLD_ONLY` by `>= +0.10` `E1_Cos` and `>= +0.05` `E2_Cos`, and exceed `RESPONSE_ONLY_NLMS` on `E1_Cos`. Report honestly if the RLS-vs-NLMS gap dominates the saccade-vs-response gap.
2. **`H-1A.2` (Vector-F `I42` Undifferentiated Multi-Horizon Consistency vs Hand-Split Pathways & Bayesian Baseline):**
   - Under a **2-vs-1 Correlated False Consensus Trap** (2 echoing liars with 0.95 correlated deception vs 1 independent truthful channel) AND a **mid-run non-stationary reliability flip** (`Era 1: C0 truthful -> Era 2: C1 truthful`, zero host source-ID labels):
   - **Prospective criterion:** `UNIFORM_TRUST_NLMS` fails (`E1_Cos < 0.55`, worse than `NO_ORGAN_WORLD_ONLY`), whereas `I42_MULTI_HORIZON_NLMS` (zero hand-split `W_org` pathway) achieves `TrapRj >= 0.90`, `E1_Cos >= 0.90`, `E2_Cos >= 0.92`, and matches or exceeds `HANDSPLIT_SACCADE_NLMS` (within `0.01`) and `BAYESIAN_SOURCE_RELIABILITY` (`E2_Cos >= 0.92`).
3. **`H-1A.3` (Non-Oracle Receptive Alignment From Scratch & Maturation Gating):**
   - Starting from random orthogonal per-channel matrices (`AdAlg(0) ~ 0`, zero oracle `Q_rot_T`), `SCRATCH_ALIGN_FULL` with consistency-thresholded maturation gating achieves `AdAlg > +0.12` (exceeding `SCRATCH_ALIGN_FROZEN_RAND` by `>= +0.10`) without poisoning `W_world` below `NO_ORGAN_WORLD_ONLY` by more than `0.03` `E2_Cos`.
4. **`H-1A.4` (Same-Functional-Subspace Causal Intervention on Downstream Held-Out Behavior):**
   - Attenuating the top output singular vector `u1` of `W_world` causes a larger drop in downstream held-out `E2_Acc` (`dInt`) than an equal-norm orthogonal active-subspace perturbation (`dShm`) across `I42_MULTI_HORIZON_NLMS` and `HANDSPLIT_SACCADE_NLMS` (`dInt > dShm`).

## 2. Falsifiers
- Falsified if `I42_MULTI_HORIZON` collapses in Era 2 (`E2_Cos < 0.80`), fails to beat `UNIFORM_TRUST` by `>= +0.30`, or trails `HANDSPLIT_SACCADE` by `> 0.02`.
- Falsified if `SCRATCH_ALIGN_FULL` fails to exceed `SCRATCH_ALIGN_FROZEN_RAND` in `AdAlg` by `>= +0.10`.
