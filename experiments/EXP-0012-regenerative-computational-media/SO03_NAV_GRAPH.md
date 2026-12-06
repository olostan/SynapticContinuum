# EXP-0012 SO-03 — Research Navigation Graph (Updated Post-Holdout & PI Review)

*Revisable map of actual SO-03 decisions, empirical outcomes, falsifications, back-references, Pareto portfolio, and highest-leverage successor trajectories. Immutable chronological records live in `SO03_LEDGER.md`.*

```mermaid
flowchart TD
    B0["Base Main 8244ed96\nM5 (Utility/Rev) + M1 (G3/G2) + M4 (Fail)"]
    P0["P0: Forensic Audit + Engine Acceleration\nDONE: so03_pool (2.4x 16k), Metal 4 (2.8-3.0x)\nRoot-caused M5 Aged, H_shuf, U_B, G2 lag"]

    FA["Family A: Local STP + 3D Mod (No sens_gate)\nA1->A3(P1)->A4(P2)->A5(P3)->A6(VIP)"]
    FB["Family B: Dual-Timescale + Norm Tag-Capture\nB1 (z_slow REJECTED: G3 inv) -> AB_Hybrid"]
    FC["Family C: Fluid Unpartitioned Assemblies\nC1..C4 (Percolation at 0.34) -> C5 (2D Sheet)\n-> Track C-Hybrid (Oja Pool_B)"]
    TD["Track D: Zero-Oracle Closed-Loop Foraging\nExploratory Grounding Apparatus"]

    P1["PARETO P1: SO03_P1_ModSTP\n65k Aged acc 0.781, 256k 0.875\nHs|D|=0.036 (23x), CR +0.52->-0.95\nGAP: G4 null, 3/4 neg min_a, no_bore neutral"]
    P2["PARETO P2: SO03_P2_BGAdapt\n65k UA +0.424, UB +0.174 (11.1x)\n50k silent: 0 latched\nFALSIFIED: bg_b_base hurt Track D & not needed for UB"]
    P2N["PARETO P2-NoAdapt: P2_no_bg_adapt\n65k ablat: UA +0.486, UB +0.187\nTrack D 0.656 vs 0.141 (P2_intact)\nGAP: +0.125<0.15 sham, fW>fZ cycling"]
    P3["PARETO P3: SO03_P3_TwoPoolGen\n65k Aged 0.766, Hs|D|=0.033, G4 7.2x\nGAP: weaker than specialists on G4 & CR"]
    CF["PARETO Fluid: C2_v4 + TrackC_Hybrid\nZero A0..A3/B0..B3 IDs, Jacc 0.255, Oja 4.15x\nGAP: NoPlast coupled, reset_c2_fast, no local diag"]

    N1["NEXT 1: Unify P1 + P2_no_bg_adapt\nSensory-onset fast inhibition OR\ntwo-population (fast-STP + slow-consolidating) Org A"]
    N2["NEXT 2: Fix G2 Factorial Replay & Matched-Dose\nSame per-node E_A, both-context CUT_BG_B,\nno-emission sub, endogenous history, equal dose"]
    N3["NEXT 3: Harden Apparatus & 100% Full-Law G4\nFull-state NaN checks, TrackD watchdog/sw audit,\ncontinuous 50k detector, remove CUT_BG_TO_A ITIs"]
    N4["NEXT 4: Fluid Region Causality\nIsolated Oja ablation, continuous no-reset lifetime,\nlocal-patch spatial vitality & selective perturbation"]

    B0 --> P0
    P0 --> FA
    P0 --> FB
    P0 --> FC
    P0 --> TD

    FA --> P1
    FA --> P2
    FA --> P3
    P2 -. "Ablation falsified bg_b_base" .-> P2N
    FB -. "Fixed M4 sat; z_slow rejected" .-> P3
    FC --> CF
    P2N -. "Best SO-03 Track D lead" .-> TD

    P1 --> N1
    P2N --> N1
    P2 --> N2
    P2N --> N3
    CF --> N4
```

## Decision Log, Falsifications & Back-References
- **Adopted & Validated (Scoped Partial):**
  - `so03_pool.hpp` persistent CPU thread pool (`2.42×` at `16k`, `1.37×` at `65k`, bit-exact `0.00e+00`) and `so03_metal_verify.mm` Metal 4 GPU kernel (`2.78×` at `65k`, `3.02×` at `262k`, `5.96e-08` 1-step abs error — kept as engineering accelerator; CPU remains scientific reference pending long-horizon GPU validation).
  - `SO03_P1_ModSTP` (`e_slow`-gated STP + 3D modulation, ZERO `sens_gate`): strong partial advance on arbitrary-phase responsiveness (`65k acc=0.781`, `256k acc=0.875`), `23×` `H_shuf` bias reduction, and `CR` reversal (`+0.52 -> -0.95`).
  - `SO03_P2_BGAdapt` & **`P2_no_bg_adapt`** (ZERO `sens_gate`): `65k` `G4 UA=+0.424/+0.486, UB=+0.174/+0.187 (10–11×)`, `50k` uninterrupted silent continuity (`0` latched, `sw_ok=true`).
  - `SO03_C_Fluid` (`C2_v4` + `TrackC_Hybrid`): exploratory non-hardwired advance (`Jaccard=0.255`, `Oja 4.15×`, `AccB=1.000`).
- **Rejected / Falsified Mechanisms (Preserved as Evidence):**
  - **Raw `z_slow` smearing + hard `e_fast` cliff (`Family B1`):** Inverted G3 (`P1_fwd=0, P1_rev=+1`); rejected.
  - **`h_bore` strict necessity at `65k` (`ablation65k`):** `P1_no_bore` (`+0.334`) matched/exceeded `P1_intact` (`+0.315`); falsified strict necessity.
  - **`bg_b_base` attribution for `U_B` & `65k` Track D (`ablation65k` + `holdout65k/256k`):** `P2_no_bg_adapt` matched `U_B` (`+0.187` vs `+0.183`) and crushed `P2_intact` on Track D (`0.656` vs `0.141`/`0.391`); falsified Claim 2/3 attribution to `BG_B` adaptation.
  - **Uniform-random unpartitioned `Pool_A` (`C1..C4`):** Sharp first-order percolation transition at `endo_bg_gain=0.34`; requires spatial/local-patch topology + local-region vitality diagnostics (`C5` wandering bumps).
  - **Current `G2` runner replay/pulse test (`so03_runner.cpp`):** Audited as artificial-boost positive control & unequal-dose waveform discrimination only — NOT history-conditioned context reception or matched-dose temporal transform.
- **Revisit Opportunities for Successor (SO-04):**
  1. **Unify `P1` + `P2_no_bg_adapt`** (e.g., two-population Org A or onset-gated local disinhibition that doesn't disrupt `X->Y` training).
  2. **True Factorial G2 Replay & Matched-Dose Controls** (same per-node `E_A`, actual receiver dose, `CUT_BG_B` in both contexts, no-emission subtraction, endogenous histories, matched delivered pulse dose).
  3. **100% Full-Law G4** (remove `CUT_BG_TO_A` from 550-step training ITIs, export per-variant JSONs, add fresh non-overlapping permutations) + **inhibition-gated Track D motor port** (eliminate `false_w > first_z` cycling).
  4. **Apparatus Hardening:** Full-state `isfinite` checks across all fields/weights/eligibility, `Watchdog` + `sw`/`cw` audit inside Track D and Cross-Regime, single continuous `50k` detector, explicit `NOT_EXECUTED` markers instead of default `0`/`true`, and isolated Oja ablation + continuous no-reset lifetime for `Family C`.
