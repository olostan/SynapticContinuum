# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T01:49:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~1h 46m` / `~8h 14m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 8 — **CANDIDATE FREEZE & FRESH SEALED MULTI-SCALE HOLDOUTS** (Pre-Freeze Audit: **GO**, `8/8` fail-closed tests PASS).
- **Active Run Queue (Sequential under `/usr/bin/time -l` + external OS timeouts, zero memory/thermal overlap):**
  1. `long50k` (`N=65,536`, `99501..99502`, `50,000` uninterrupted silent steps + `age=50,000` 4-phase probe) — *starting now*
  2. `fluid_holdout` (`N=16,384`, `99501..99504`, `V_I, V_J`)
  3. `ablation65k` (`N=65,536`, `99501..99504`, causal necessity of `x_stp`, `h_bore`, `nu_nov`, `BG_B` adapt)
  4. `holdout65k` (`N=65,536`, `99501..99504`, full G0–G4 + 12k G1 + `t=0` G2 replay + `SetQ1/Q2` + `16` pairs `V_I..V_L` + `128`-trial/arm Track D)
  5. `holdout256k` (`N=262,144`, `4` coupled groups, `99601..99602`, `V_I, V_J`)
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 7 Completed Milestones (Verified & Audited GO)
1. **Unified Reusable Apparatus & Tests (`src/so03_apparatus.hpp`, `src/so03_tests.cpp`):** `8/8 PASS` (`-Wall -Wextra -Werror`), bit-exact `0` parity on `PersistentPool T=18 vs T=1` and `M5_REF vs step_so02_p2`.
2. **Metal 4 GPU Verification (`src/so03_metal_verify.mm`):** `1-step parity = 5.96e-08` (1 ULP) at `65k` & `262k`; **`8,431 steps/s` (`2.78×` over 18T CPU pool)** at `65k`, **`2,194 steps/s` (`3.02×` over 18T CPU pool)** at `262k`; **`50,000` uninterrupted silent steps in `6.37 s`** (`677` events, `0` latched, `0` NaNs, `W0..W4 = [98,145,145,144,145]`).
3. **Independent Pre-Freeze Adversarial Audit (`diag-auditor`):** Caught 5 real blockers (no-op `SHAM_ACTUATOR`, `G4 SHUFFLED` 50% dose overshoot, `1800`-step `NONE` `base` warmup breaking `G0`, miswired `G1 rescue_bg`, missing `sw==0/cw==0` audit) + 3 warnings. ALL 5 blockers & 3 warnings fixed, re-verified on `disc_65k_seed4001.json` (`SO03_P2_BGAdapt` `65k`: `G4 UA=+0.819, UB=+0.539 [vs M5 -0.343], 11.60x, shufR=0.976`, `TD int=0.500 vs sham=0.250 [vs M5 0.000/0.500]`, `sw_ok=true`), and signed off **GO**!

---

## Next Decision & Rationale
- Freeze exact candidate commit SHA, push to PR #49, execute all 5 fresh untouched sealed holdout suites (`long50k`, `fluid`, `ablation65k`, `holdout65k`, `holdout256k`), run independent post-holdout audit with `@diag-auditor`, and compile `SO03_REPORT.md` + `so03_manifest.yaml`.

---

## Last Safe Checkpoint & Resume Procedure
- **Frozen Candidate Commit:** *(committing now prior to sealed holdouts)*
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_SPEC.md`, `SO03_STATUS.md`, and `runs/so03_holdout/`.
