# EXP-0012 SO-06 — Wave 2H Prospective Sealed Holdout Specification (`N=262,144` M5 Pro Metal GPU, `SO06_SPEC_W2H_METAL262K.md`)

- **Freeze Checkpoint:** Wave 2H Prospective Freeze (committed & pushed before running untouched holdout roots `106101..106104`).
- **Source & Backend:** `src/so06_metal_thought_endo.mm` (`MTLMathModeSafe`, `#pragma METAL FP_CONTRACT OFF`, 1-step CPU-Metal parity `0.000e+00`, 10-step `1.043e-07`, `N_pa = 262,144` `512×512` torus, `K_rec = 256`, `67.1M` plastic synapses/arm) on **`m5_heavy`** (Apple M5 Pro 20-core Metal GPU, 64 GiB unified memory).
- **Suite W2-H (`N_pa = 262,144`, `t_idle = 1800`, `n = 4` untouched roots `106101..106104` -> `runs/so06_w2_holdout/w2_h_metal_262k.json`):**
- **Prospective Pass Floors:**
  1. `idle_sw == 0` and `finite_audit == true` on `4/4` roots.
  2. `INTACT_IDLE cutB >= +0.25` (`4/4` roots positive), `>= 1.8x NO_IDLE`, `>= 2.0x SHAM_IDLE`.
  3. Direct `A→C` edge lesion eliminates `>= 90%` of `cutB` (`lesAC <= 0.02`).
  4. `INTACT_IDLE nt >= +0.10` (`> NO_IDLE nt` and `> SHAM_IDLE nt`), `wF < SHAM_IDLE wF`, `trans_intact >= 65%` of `NO_IDLE`, `1hop >= 60%` of `NO_IDLE`.
