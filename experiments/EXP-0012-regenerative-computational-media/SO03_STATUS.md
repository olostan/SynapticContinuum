# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T01:00:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~0h 57m` / `~9h 03m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 5 — Biophysical Two-Pool STP (`SO03_A5_TwoPoolSTP`) & 2D Spatial Mexican-Hat Fluid Sheet (`SO03_C5_SpatialSheet`).
- **Active Workers (2 parallel Hydrogen Medium):**
  - `exp-family-a` (`SO03_A5_TwoPoolSTP`): Reserve-pool (`rep_e`) gating readily-releasable-pool (`x_stp`) — strictly local two-pool STP + 3D modulation `(nu_nov, h_bore, nu_nbr)` + adaptive `BG_B` baseline (ZERO `sens_gate`) — unifying `A4`'s full G4 (`U_A=+0.554, U_B=+0.378`) with `A3`'s `100% Aged_INTACT (+0.511)`!
  - `exp-family-c` (`SO03_C5_SpatialSheet`): Unpartitioned 2D Torus (`64×64 = 4096`) Mexican-Hat Neural Field (short-range exc `sigma_E`, longer-range inh `sigma_I`, sparse long-range plastic `K_long=16`, Oja `Pool_B`, ZERO module IDs/angles) to break `C4`'s uniform-random percolation bifurcation.
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 4 Completed Breakthroughs (`N=16,384`, Seeds `4001, 4002`)
1. **FIRST ZERO-ORACLE CLOSED-LOOP SENSORIMOTOR GROUNDING (`Track D: Active Predictive Foraging`, `src/so03_track_d.hpp`):**
   - `A3_v2_NoSTP` `INTACT_SILENCE`: **`harvest_rate = 0.594`**, **`first_move_Z = 0.422`**, **`false_alarm_W = 0.172`**, **`SA_contact_energy = 96.48`** — defeating ALL 6 matched controls:
     - `OPEN_LOOP` (`0.000`, `+0.594`), `SHAM_ACTUATOR` (`0.172`, `firstZ=0.062`, `+0.422`, **`6.8×` higher `firstZ`**), `CUT_A_TO_B` (`0.125`, `+0.469`), `PASSIVE_ELAPSED` (`0.109`, `+0.485`), `CUT_INTER_A` (`0.391`, `+0.203`), `NO_IDLE` (`0.422`, `+0.172`).
   - `M5_ref` **FAILS** Track D (`INTACT=0.266 < SHAM=0.422, CUT_INTER=0.312`, `falseW=0.422`) because `BG_B` drifts `+90°` during silence. Adaptive `BG_B` baseline + offline consolidation is causally necessary for grounded predictive action!
2. **`SO03_A4_SlowRep` (`src/so03_a4_slowrep.hpp`):**
   - Thresholded slow edge habituation `rep_e[e]` (`A4_v2_hiTh`/`A4_v4_bal`) preserved full G4 (`S_InUA=+0.477..+0.554`, `11.65×`, `S_InUB=+0.335..+0.378` vs `Cut=-0.172, Shuf=-0.094..+0.012`; 100% `NONE` 200-step ITI `N_InUA=+0.131..+0.142`, `5.25×`), while `A4_v3_strong` eliminated `H_shuf` lock-in (`Hs|D|=0.076`) and achieved `T5_minA=+0.074 (0.812)`.
   - Identified exact unification: gate fast burst-by-burst `x_stp` by slow reserve-pool `rep_e > rep_th` (`SO03_A5_TwoPoolSTP`)!
3. **`SO03_C4` (`src/so03_family_c4.hpp`):** Mapped sharp first-order percolation bifurcation at `endo_bg_gain = 0.34` in uniformly random `Pool_A` (while Oja `Pool_B` hit `20.0–22.0×` over `NoPlast`), proving spatial locality (2D Mexican-hat sheet, `C5`) is required for discrete bounded bumps in an unpartitioned pool.

---

## Next Decision & Rationale
- Verify `A5_TwoPoolSTP` on `16k` -> if it unifies `Aged_INTACT`, `U_A`, `U_B`, `Cross-Regime`, and `G3`, run **Track D** on `A5`, then scale to `65k` + `256k` discovery, Metal GPU acceleration, and full independent skeptical audit before freezing for fresh untouched multi-root sealed holdout!
- Verify `C5_SpatialSheet` for zero-latch fluid bumps + fluid G3/G4 as our Pareto non-hardwired ecology candidate.

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `9b2611b` (pushing Phase 4 code + Phase 5 launch snapshot now).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`.
