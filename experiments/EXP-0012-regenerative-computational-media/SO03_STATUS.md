# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T00:31:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~0h 28m` / `~9h 32m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 2 — Iterative Mechanism Synthesis & Breakthrough Deepening (3 parallel Hydrogen Medium workers at `N=16,384`):
  - `exp-family-a` (`SO03_A2`): Refine `FamA_v4_bal` (STP + 3D modulation, ZERO `sens_gate`) to restore strong G4 (`U_A_sub >= +0.40`, `w_xz/w_xw >= 6x`), crisp Cross-Regime reversal (`Sil2 <= -0.75`), clean `H_shuf`, positive Org B `U_B_sub` (adaptive `BG_B`), G2 replay fix, and sub-ceiling `r2b2r_del`.
  - `exp-family-b` (`SO03_AB_Hybrid`): Combine Family A's STP + 3D modulation with **smooth** locally-normalized Two-Stage Tag-Capture (eliminating `z_slow` smearing and hard `e_fast` cliffs) for 100% `NONE` full-law G4 + clean `H_shuf`/`H_none` + G3/Cross-Regime.
  - `exp-family-c` (`SO03_C2`): Advance unpartitioned fluid `Pool_A -> E_A(R^4) -> Pool_B` (ZERO pre-assigned `A0..A3`/`B0..B3` roles) to achieve zero-latch bounded regeneration (`0` latched, `H >= 1.5` bits), causal experience-conditioned trajectories, and offline transitive consolidation (`U_A > 0`, `U_B > 0`).
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 1 Screening Results (`N=16,384`, Discovery Seeds `4001, 4002`)
| Family | Breakthroughs (Discovery) | Substantiated Limitations / Next Target |
|---|---|---|
| **Family A (`FamA_v4_bal`, ZERO `sens_gate`)** | **Solved Arbitrary-Phase `Aged_INTACT` without `sens_gate`:** `T1_minA=+0.126` (`T1_acc=0.875`, `4/4` phases on `2/2` seeds vs M5 `-0.494/-0.505`), `T5_minA=+0.117` (`0.812` vs M5 `-0.265/-0.501`). **Fixed M5 G3 3-node collapse & `SetP1`:** `P1f=+0.923 (H=2.17)`, `P2f=+0.846 (H=2.35)`. `G1_ev=31`, `Lat=0`, `G1_H=3.002` (> M5 `2.334`). | STP+`h_bore` weakened Std-ITI G4 (`+0.127`, `1.75x` vs M5 `+0.323`, `10.5x`) and `T5_S2_D` (`-0.156` vs `v1` `-0.779`); `H_shuf |D|=0.538` in `v4` (`0.167` in `v1`). -> **Fix in Phase 2A.** |
| **Family B (`FB_v6_strongCons`)** | **Fixed G2 replay window bug (`interact=0.510–0.516`, `rx=0.000`)** across all models. Joint local L1 normalization fixed M4 saturation and beat M4/M5 on 100% `NONE` G4 (`wxz/wxw=1.51x`, `2.17x` on `4001`; `UB_orig=+0.094 vs cut=+0.024`). | Hard `e_fast` cliff + `z_slow` smearing inverted G3 (`P1_fwd=0, P1_rev=+1`); 550-step `NONE` training ITIs leak replay into `PASSIVE_ELAPSED`. -> **Drop `z_slow`/cliff; build smooth `AB_Hybrid` in Phase 2B.** |
| **Family C (`FamC_v4`, Unpartitioned Fluid Pool)** | **Zero hardcoded `A0..A3`/`B0..B3` IDs or `kCos4`/`b_base_ang`!** Overlapping non-blob assemblies (`Jaccard=0.23`, `PR/N=0.44`), Oja `Pool_B` amplification **6.7–7.6×**, non-relay `tf(S/F)=12.1–13.6×`, `CUT_BG_A -> 0`, `CUT_A_TO_B -> 0`, `CUT_EB_TO_A` shifts silent entropy. | `3/5` silent bursts latched (`dur>=120`), low turnover (`0.00–0.25`); G4 offline utility null (`K_rec=32` too sparse for 25% overlapping assembly chaining). -> **Fix fatigue/STP + `K_rec=64` in Phase 2C.** |

---

## Next Decision & Rationale
- Run Phase 2A (`SO03_A2`), Phase 2B (`SO03_AB_Hybrid`), and Phase 2C (`SO03_C2`) in parallel (`~5-8 min` wall).
- Once we identify the strongest Pareto candidates (both structured adaptive substrate `A2`/`AB` AND fluid self-organizing substrate `C2`), we will run `65k` discovery checks, skeptical adversarial audits, and design a rigorous multi-root (`>=4` fresh untouched holdout roots + `256k` scale test!) validation protocol.

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `c78d1f6` (pushing Phase 1 code + Phase 2 launch snapshot next).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`.
