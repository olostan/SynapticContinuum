# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T00:53:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~0h 50m` / `~9h 10m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 4 — Grand-Slam Unification (`A4_SlowRep`), First Closed-Loop Sensorimotor Grounding (`Track D: Active Predictive Foraging`), and Fluid Clustered Nucleation (`C4`).
- **Active Workers (3 parallel Hydrogen Medium):**
  - `exp-family-a` (`SO03_A4_SlowRep`): Thresholded slow-timescale edge habituation `rep_e[e]` (`tau ~ 500–830`) + `A3_v2`'s `(nu_nov, h_bore, nu_nbr)` + `BG_B` baseline adaptation (ZERO `sens_gate`) — unifying `A3_v2`'s **100% `Aged_INTACT` (`+0.511`)** with `NoSTP`'s **`U_A_sub=+0.555` & `U_B_sub=+0.377`**!
  - `exp-family-b` (`Track D: Active Predictive Foraging`): First zero-oracle closed-loop sensorimotor experiment (`S_A <-> Org B` effector `pos(t)` harvesting transient `Z` via offline consolidation, vs `OPEN_LOOP`, `SHAM_ACTUATOR`, `CUT_A_TO_B`, `CUT_INTER_A`, `PASSIVE`, `NO_IDLE`).
  - `exp-family-c` (`SO03_C4`): Subthreshold warm async `BG_A` + emergent Hebbian clustered recurrence (`K_rec=64`) + broad WTA lateral inhibition (`K_inh=24`) to unlock zero-latch discrete bursts in unpartitioned `Pool_A`.
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 3 Completed Breakthroughs (`N=16,384`, Seeds `4001, 4002`)
1. **100% Arbitrary-Phase `Aged_INTACT` (`16/16`, `4/4` Phases) Without `sens_gate` + Proven Causal Ablations (`SO03_A3`, `src/so03_family_a3.hpp`):**
   - `A3_v2_strong`: **`T1_minA = +0.511`**, **`T1_acc = 1.000`**, **`4/4 = 4.000`**, `G1_ev=31 (lat=0, H=2.89)`, `G2_int=0.504`.
   - **All 3 local mechanisms proven causally necessary by ablation:** `NoSTP` collapses `T1_minA -> -0.484` & `H_shuf |D|=0.829`; `NoBore` collapses `T1_minA -> -0.257`; `NoNov` drops `T1_minA -> +0.097`.
2. **FIRST POSITIVE DOWNSTREAM ORG B OFFLINE UTILITY (`U_B_sub = +0.377`!) (`A3_v2_NoSTP`):**
   - With `BG_B` baseline adaptation + `w_drive_gain=0.58`: **`S_InUA = +0.555` (`11.65× w_xz/w_xw`) AND `S_InUB = +0.377` vs `S_CuUB = -0.172` (`+0.549` causal Org B advantage!)** — AND positive even on 100% `NONE` 200-step ITI G4 (`N_InUA=+0.189` vs `Cut=+0.008`, `Pas=-0.294`, `4.99×`)!
   - **Key Unification Insight:** `h_bore` + `nu_nov` did NOT hurt G4 at all; only fast-depleting `x_stp` depressed sparse G4 replay! Replacing fast `x_stp` with **thresholded slow-timescale edge habituation `rep_e[e]` (`tau ~ 500–830`)** leaves sparse G4 replay undepressed (`rep_e < rep_th`) while strongly breaking repetitive locked cycles (`rep_e > rep_th`)!
3. **`SO03_Unified_AB2` (`src/so03_unified_ab2.hpp`):** Achieved **`42.54× w_xz/w_xw`** in Std-ITI G4, `H_shuf D=+0.068 (H=2.00)`, `P1_fwd=+0.979`, `G1_6k=55 (lat=0)`, `G2_int=0.511–0.515`, `CR_minA=+0.059 (0.844)`.
4. **`SO03_C3` (`src/so03_family_c3.hpp`):** Achieved **`20.3×` Oja `Pool_B` amplification** over `NoPlast` (`0.1239 vs 0.0061`) and diagnosed the uniform-BG bifurcation in unpartitioned `Pool_A` (motivating `C4`'s subthreshold `BG_A` + clustered WTA nucleation).
5. **Track D Designed (`substrate-theorist`):** Complete zero-oracle 4-state Active Predictive Foraging closed-loop protocol with 6 matched controls (`OPEN_LOOP`, `SHAM_ACTUATOR`, `CUT_A_TO_B`, `CUT_INTER_A`, `PASSIVE`, `NO_IDLE`).

---

## Next Decision & Rationale
- If `A4_SlowRep` achieves the Grand Slam (simultaneous `Aged_INTACT 100%` + `U_A_sub >= +0.45` + `U_B_sub >= +0.25` + `Cross-Regime reversal` + `G3 specificity` + `G1/G2`), immediately couple it to **Track D** closed-loop foraging, promote it to `65k` + `256k` discovery & Metal GPU speed verification, run a full skeptical adversarial audit, and freeze for fresh untouched multi-root sealed holdout!
- In parallel, advance `C4` as our Pareto non-hardwired fluid-organization track.

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `66bc5e6` (pushing Phase 3 code + Phase 4 launch snapshot now).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`.
