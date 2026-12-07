# EXP-0012 SO-04 — Research Navigation Graph

*Map of SO-04 decisions, empirical outcomes, falsifications, back-references, Pareto portfolio (6 preserved SO-02/03 references + 4 SO-04 candidates), and highest-leverage SO-05 successor trajectories. Chronological records live in [SO04_LEDGER.md](SO04_LEDGER.md).*

```mermaid
flowchart TD
    B0["Base Main 48882e29: 6 Preserved References (M5_REF, P1, P2, P2_no_bg_adapt, P3, C_Fluid)"]
    E0["Epoch 0: Forensics + Apparatus Hardening + Literature Synthesis (9/9 Tests PASS)"]

    F12["Family F12: DualComp Dendritic d_i + Mismatch v_vip + Slow bg_b_base (0.0012)"]
    F3["Family F3: WLC Asymmetric ek==2 + iSTDP + Saddle Noise + d_i"]
    F4["Family F4 Fluid: ShortBurst + OjaDecorr + Endogenous Fluid G2"]
    FAL1["Falsification: NMDA r_inter Gate Alone (w_xw still seeded by spontaneous X in NONE ITI)"]
    FAL2["Falsification: Short-Tau e_sens Gate (0/0 w_xw leak, but 105-step sensory decay tradeoff)"]

    DCP2["PARETO SO04_DualComp_P2: Aged 0.938, 50k Aged 0.8125, G4 UA +0.761/+0.796, TD 0.812 vs 0.062, G2 0.515"]
    F12Q["PARETO SO04_F12_Quiet: Best 100% Full-Law ITI Lead (65k TD 0.750 vs 0.312, G2 0.500/0.471, Aged 0.875)"]
    FLU["PARETO SO04_Fluid_Unified: 4/4 Causal Fluid (Oja 4.96x, Pert -34.7% vs -3.1%, G2 0.509 594-2346x)"]
    F3W["PARETO SO04_F3_WLC: StrongDend Aged 1.000 & H_trans 1.29; Base 16k Full-Law G4 UA +0.113"]

    FRZ["Checkpoint Freeze #1 (7a943128): Sealed Holdouts Suites A-F (99701..99704, 99801..99802)"]

    SO5_1["SO-05 NEXT 1: Slow-Decaying Sensory Tags for 100% Full-Law NONE-ITI U_A + U_B"]
    SO5_2["SO-05 NEXT 2: Fluid Associative Chaining (G4) & 65k Spatial-Sheet Scaling"]
    SO5_3["SO-05 NEXT 3: Long-Horizon Paired CPU / Metal 4 Numerical Equivalence"]

    B0 --> E0
    E0 --> F12
    E0 --> F3
    E0 --> F4

    F12 --> F12Q
    F12 -. "r_inter diagnosis" .-> FAL1
    FAL1 -. "e_sens diagnosis" .-> FAL2
    F12 -. "Decouple d_i+v_vip+bg_b_base onto P2 plast" .-> DCP2

    F3 --> F3W
    F4 --> FLU

    DCP2 --> FRZ
    F12Q --> FRZ
    FLU --> FRZ

    F12Q --> SO5_1
    FAL2 --> SO5_1
    FLU --> SO5_2
    DCP2 --> SO5_3
```

---

## 1. Decision Log, Falsifications & Back-References

### Adopted & Validated (SO-04)
- **Hardened Fail-Closed Apparatus (`src/so04_apparatus.hpp`, `src/so04_tests.cpp`):** `9/9 PASS` (`22/22` NaN/Inf fail-closed checks including `d_dend` and `v_vip`), bit-exact `M5_REF` parity (`m5_diff=0`), true zero-boost endogenous factorial G2 (`intact_ctx=0.515`, `cut_bgb_ctx=1.05e-5` after +45-step `CUT_A_TO_E` H1 settle, `deliv_diff=0`), exact matched-dose pulse transform (`dose_ratio=1.0026`), single continuous `50k` detector, `Watchdog` + `sw`/`cw` audit across all tasks, and verified disjoint holdout permutations/cycles (`6/6 PASS`).
- **`SO04_DualComp_P2` (Unified Medium — ZERO `sens_gate`, ZERO `sens_ff_inh`, ZERO global `ek==8` STP):** Decouples `d_dend` (self-refractoriness buffer) + `v_vip` (endogenous-only rival yielding) + slow `bg_b_base_rate=0.0012` (Track D drift adaptation without erasing 200-step G2) onto `P2_no_bg_adapt` plasticity. At `65k` discovery (`4001, 4002`): `Aged_INTACT = 0.938 / 0.938`, `G4 UA = +0.761 / +0.796`, `UB = +0.072 / +0.468`, `Track D = 0.812 vs sham 0.062` (`4001`) and `0.562 vs 0.500` (`4002`), `G2 = 0.514 / 0.515`, `long50k` (`4001`): `746` events, `0` latches, `aged50k = 0.8125`.
- **`SO04_F12_Quiet` (100% Full-Law `NONE`-ITI Lead):** `endo_charge_rate=0.0052`, `use_nov_gate_fast=true` (`eta_fast_base=0`), `inter_drive`-gated 2-hop consolidation. At `65k` discovery (`4001, 4002`): `Aged=0.875/0.875`, `G2=0.500/0.471`, `Track D` beat all 6 controls under 100% full-law ITIs (`0.750 vs 0.312`, `0.375 vs 0.312`), `4001 w_xz=0.253 >> w_xw=0.046`.
- **`SO04_Fluid_Unified` (Causal Fluid Ecology — `4/4` `16k` discovery seeds):** Isolated `Pool_B` Oja gain `4.96×` over `Oja_OFF`, continuous 2500-step no-reset lifetime (`latch=0`, `IntAcc_arb=1.000`), selective emergent-assembly perturbation (`-34.7%` vs Sham `-3.1%`), matched-dose `tf(S/F)` `11.0×–295.4×`, and endogenous Fluid G2 `0.509` mean (`594×–2346×` `CUT_BG_B` collapse).
- **`SO04_F3_WLC` (Metastable Heteroclinic Alternative — `16k` discovery):** Asymmetric `ek==2` + iSTDP + saddle noise + `d_i`: `F3_WLC_StrongDend` hit `Aged=1.000/1.000` and `H_trans=1.23–1.29` (causal ablation `NoSaddleNoise` dropped `H_trans` to `0.60–0.83`); `F3_WLC_Base` hit `G4_UA=+0.155/+0.071` under 100% full-law ITIs.

### Falsified / Diagnosed Mechanisms (Preserved as Evidence)
- **SO-03 "STP Amplitude Tradeoff" Framing:** Forensics (`forensics_epoch0.json`) proved `P1` failures (`4/4` on `4001`) were 100% self-refractoriness while `P2` was 50% self-refractoriness + 50% rival preemption; separating `d_i` + `v_vip` broke the tradeoff without depressing `ek==8`.
- **100% Full-Law `NONE`-ITI on SO-03 Models:** Spontaneous ITI bursts (`26–61` events) overwrote `X->Y->Z` with `Z->W->X`, collapsing `P2 U_A` to `-0.011..+0.023`.
- **NMDA `r_inter` Gate Alone (`screen_rinter.json`):** Did not block `no_wxw` (`0.139–0.265`) because spontaneous `X` firing near the end of a 550-step `NONE` ITI left `e_fast[X]` elevated when `cue(W)` arrived.
- **Short-Tau `e_sens` Gate (`screen_esens.json`):** Completely eliminated `no_wxw` (`0.021–0.025`) and lifted `H_trans` to `2.71–3.01`, but introduced a 105-step sensory decay limit between `cue(X)` and `cue(Y)`.
- **Fluid BCM `fire_th_a` Alone (`fluid_epoch1.json`):** Crushed `Pool_B` without shortening `maxDur` (`202–223` steps); burst duration was governed by `BG_A` fatigue (`bg_fatigue_rate`) and `fat_th_a`.

---

## 2. Pareto Portfolio (6 Preserved References + 4 SO-04 Candidates)

| Candidate | Primary Niche / Strength | Key Discovery / Reference Metrics | Known Limitation / Scope |
|---|---|---|---|
| `M5_REF` | SO-02 baseline; strong `256k` Track D | `65k` G4 `UA`/`UB`; `256k` Track D `0.812` | Poor `Aged_INTACT`, `H_shuf` lock-in, Track D `faW > fmZ` |
| `SO03_P1_ModSTP` | Partial `Aged_INTACT` & `H_shuf` bias reduction | `65k` `0.781`, `256k` `0.875`, `23×` `|D|` drop | Global `ek==8` STP kills G4 replay; `3/4` neg `min_a` |
| `SO03_P2_BGAdapt` | `65k` G4 & `50k` silent continuity | `UA +0.424, UB +0.174`, `0` latches at `50k` | `bg_b_base` (`0.005`) hurt Track D (`0.391`); poor `Aged_INTACT` |
| `P2_NO_BG_ADAPT` | Ablated `P2` baseline | `UA +0.486, UB +0.187`, `65k` Track D `0.656` | Poor `Aged_INTACT`; Track D `faW > fmZ` cycling |
| `SO03_P3_TwoPoolGen` | SO-03 two-pool generalist | `65k` `Aged 0.766`, `G4 7.2×` | Weaker than specialists on G4 & CR |
| `SO03_C_Fluid` | First non-hardwired Fluid Ecology | `Jaccard 0.255`, `Oja 4.15×` | Coupled `NoPlast`, `reset_c2_fast`, weak G2 (`1e-4`) |
| **`SO04_DualComp_P2`** | **Unified SO-04 medium (P1+P2+G2+TD+50k)** | `65k Aged 0.938`, `G4 UA +0.76/+0.80`, `TD 0.81 vs 0.06`, `50k Aged 0.8125` | Uses `P2` fast plasticity (still sensitive to `NONE` ITI `X->W`) |
| **`SO04_F12_Quiet`** | **100% Full-Law `NONE`-ITI Pareto lead** | `65k TD 0.75 vs 0.31`, `G2 0.50`, `Aged 0.875`, `w_xz=0.253>>0.046` | Residual no-probe `zan` limits full-law `U_A` at `65k` |
| **`SO04_Fluid_Unified`** | **Causal Fluid Ecology (non-hardwired)** | `Oja 4.96×`, `Pert -34.7% vs -3.1%`, `G2 0.509` (`594–2346×`), `IntAcc 1.000` | Tested at `N=16k` only; associative G4 chaining open |
| **`SO04_F3_WLC`** | **Metastable WLC / Heteroclinic alternative** | `16k StrongDend Aged 1.000`, `H_trans 1.29`; `Base` full-law `G4 UA +0.113` | Weak `G4_UB` (`<= +0.063`) and noisier Track D |

---

## 3. Concrete Next Scientific Opportunities for SO-05

1. **Slow-Decaying Sensory Tags for 100% Full-Law `NONE`-ITI `U_A` + `U_B`:** Replace short-tau `e_sens` (105-step cutoff) with a longer-tau ($\tau \sim 250\text{--}400$ steps) presynaptic sensory-origin eligibility tag gated by `r_inter` + `SO04_F12_Quiet` dynamics, aiming to achieve `U_A > +0.50` and `U_B > +0.20` with **zero** `CUT_BG_TO_A` during ITIs.
2. **Fluid Associative Chaining & `65k` Spatial-Sheet Scaling:** Extend `SO04_Fluid_Unified` from `16k` stimulus-response/G2 to multi-step associative chaining (Fluid G4) and `65k` 2D spatial sheets (`C5`) with wandering local-region vitality.
3. **Long-Horizon Paired CPU / Metal 4 Equivalence:** Validate the Metal 4 GPU kernel (`so03_metal_verify.mm` / SO-04 extension) against CPU `SO04_DualComp_P2` across `50k`–`256k` horizons for `Aged_INTACT`, `G4`, and `Track D` trajectories.
