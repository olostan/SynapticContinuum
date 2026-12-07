# EXP-0012 SO-06 — Wave 2G Prospective Sealed Holdout Specification (Unified G2a+G2b+G2c, `SO06_SPEC_W2G_UNIFIED_G2.md`)

- **Freeze Checkpoint:** Wave 2G Prospective Freeze (committed & pushed before running untouched holdout roots `106101..106108`).
- **Source & Backend:** `src/so06_cuda_unified_g2.cu` (`g_homeo=0.0`, `calm_gate`, `N=16,384`, `T_P1=2500 (AB) + T_P2=5000 (BC)`, `sm_89`, `--fmad=false`, `memcheck`/`initcheck` 0 errors, zero external EMA/LP/clock, zero host bumps) on **`gamian_cuda`** (RTX 4050).
- **Suite W2-G (`N=16,384`, `n=8` untouched roots `106101..106108` -> `runs/so06_w2_holdout/w2_g_unified_g2_16k.json`):**
  - Single unbroken continuous medium combining `Pool_G` self-directed port exploration & self-initiated Rest (`rest_sw == 0`) with endogenous 2D rebound waves + two-compartment synaptic tagging (`w_cons + w_fast`).
- **Prospective Pass Floors:**
  1. `rest_sw == 0` and `finite_audit == true` on `8/8` roots.
  2. `INTACT_UNIFIED cutB >= +0.18` (`>= 6/8` roots positive), exceeding `NO_IDLE_PASSIVE` by `>= +0.15`, `SHAM_IDLE` by `>= +0.08`, `UNIFORM_RANDOM` by `>= +0.20`, and `ARGMAX_NOVELTY` by `>= +0.15`.
  3. Direct `A→C` edge lesion reduces `cutB` by `>= 75%` (`lesAC <= 0.08`).
  4. Non-destructive uncut recall: `INTACT_UNIFIED trans >= 90%` of `NO_IDLE_PASSIVE` (or `>= 0.25`).
