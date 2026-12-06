# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T01:06:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~1h 03m` / `~8h 57m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 6 — VIP-SST-PV Predictive Disinhibition (`A6`), `65k` Discovery & `A5` Track D Verification (`6B`), and Hybrid Self-Organizing Oja `Pool_B` (`6C`).
- **Active Workers (3 parallel Hydrogen Medium):**
  - `exp-family-a` (`SO03_A6_VIPDisinh`): Local novelty-triggered disinhibition trace `v_vip[i]` (`tau ~ 15–20`, strictly `0.0` in silence!) over `ek==2` lateral edges on top of `A4_v2_hiTh` (ZERO `sens_gate`) — testing if we can achieve **BOTH `T1_minA >= +0.40 (100%)` AND `S_InUA >= +0.50, S_InUB >= +0.35`** simultaneously without STP depressing G4!
  - `exp-family-b` (`65k` Discovery + `A5` Track D): Run Track D closed-loop foraging on `A5_v4_bal` AND run first `N=65,536` discovery comparison (`A5_v4_bal`, `A3_v2_strong`, `A4_v2_hiTh`, `M5_ref`).
  - `exp-family-c` (`Track C-Hybrid`): Couple `A4_v2_hiTh` Org A to unpartitioned self-organizing Oja `Pool_B` (ZERO `B0..B3` IDs, ZERO `b_base_ang`) to test emergent downstream G4 `U_B` + `tf(S/F)` without hardcoded Org B!
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 5 Completed Findings (`N=16,384`, Seeds `4001, 4002`)
1. **`SO03_A5_TwoPoolSTP` (`A5_v4_bal`, `src/so03_a5_twopool.hpp`, ZERO `sens_gate`):**
   - **First Unified Generalist positive across EVERY SO-02 failure axis simultaneously:**
     - `Aged_INTACT`: `T1_minA = +0.071`, `T1_mnA = 0.393`, `T1_acc = 0.812`, `4/4 = 2.0/2` (vs M5 `-0.494/-0.505`).
     - Cross-Regime `Aged_INTACT`: `T5_minA = +0.014`, `T5_acc = 0.844`.
     - G4 Org A & Org B: `S_InUA = +0.257` (`7.24×`, vs `Cut=+0.085, Pas=-0.182, Shuf=0.000`), `S_InUB = +0.058` (vs `Cut=-0.168, Shuf=-0.173`).
     - G1 `Cold_6k`: `ev = 38.0 (10/14/14)`, `lat = 0`, `H = 2.477`; G2 replay: `interact = 0.504`; `Hn|D| = 0.320`.
   - `A5_v3_hiTh` hit `T5_S2 = -0.962` + `9.52×` `S_xz/w`.
2. **`SO03_C5_SpatialSheet` (`src/so03_family_c5.hpp`):**
   - `64×64` 2D torus Mexican-hat sheet achieved `IntAcc = 1.000` (zero `sens_gate`) and Oja `Pool_B` `8.5–9.5×` over `NoPlast`; localized bumps wandered asynchronously so global `mean(pa_a)` stayed `> 0.010` (`latched=1.0` under global detector). Mapped exact boundary across 17 fluid variants (`C1..C5`).

---

## Current Pareto Portfolio (Discovery `16k`)
| Candidate | Role | Key Verified Discovery Strengths (ZERO `sens_gate`) |
|---|---|---|
| **`A5_v4_bal`** | Unified Adaptive Generalist | Positive simultaneously on `Aged_INTACT (+0.071, 81%)`, `CR_Aged (+0.014, 84%)`, `G4 U_A (+0.257, 7.2x)`, `G4 U_B (+0.058 vs -0.17)`, `G1 (38, lat=0)`, `G2 (0.504)` |
| **`A3_v2_strong`** | Responsiveness Peak | `Aged_INTACT T1_minA=+0.511 (100%, 4/4=4.0)`, all 3 local mechanisms proven necessary by ablation, `G1=31 (H=2.89)`, `G2=0.504` |
| **`A4_v2_hiTh` / `A3_v2_NoSTP`** | Consolidation & Grounding Peak | `G4 U_A=+0.554 (11.4x)`, `G4 U_B=+0.378 (vs -0.17)`, `None200 U_A=+0.142–0.189`, **Track D closed-loop foraging `harvest=0.594` vs `SHAM=0.172` (`6.8x firstZ`) & `M5=0.266`** |
| **`C2_v4` / `C5_v1`** | Non-Hardwired Fluid Ecology | Zero `A0..A3`/`B0..B3` IDs or `kCos4`/`b_base_ang`; Oja `Pool_B` `7.6–22x`, overlapping assemblies (`Jaccard=0.25–0.31`), `tf(S/F)=3.0–13.6x`, `IntAcc=1.000` |

---

## Next Decision & Rationale
- Test `A6_VIPDisinh` (local VIP-SST-PV novelty-disinhibition trace) to see if we can beat `A5_v4_bal` and hit the peak of BOTH `A3` AND `A4` simultaneously!
- Run `65k` discovery + `A5` Track D + `Track C-Hybrid` (Oja `Pool_B`) to select our final 1–2 flagship candidates + Pareto references for `256k` / `50k`-step Metal/CPU validation, skeptical audit, and fresh untouched sealed holdout!

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `f424dd4` (pushing Phase 5 code + Phase 6 launch snapshot now).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`.
