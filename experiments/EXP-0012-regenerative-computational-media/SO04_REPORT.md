# EXP-0012 SO-04 — Scientific Report: Integrated Adaptive Computational Medium

- **Overall Status:** `SUBSTANTIAL SCIENTIFIC ADVANCE — SCOPED PARTIAL + CLAIM 5 FULL PASS` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
- **Objective Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`; PI Interim Steering: `PR #51#issuecomment-7466541262`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51`
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/SO-02/SO-03 sources & artifacts preserved strictly immutable, verified `0` bytes diff)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (verified `0` bytes diff on `src/` & predeclared `SO04_SPEC.md` across all 6 sealed holdout suites)
- **Hardware & Resource Accounting:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM; Apple Clang C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`).
  - Campaign Wall Time: `2026-12-06T10:14:34-08:00` → `2026-12-06T16:30:25-08:00` (`6h 15m` total; all 6 sealed holdout suites launched well before the 6h heavy-compute cutoff and exited `0`; strictly non-compute closeout thereafter).
  - Total Sealed Holdout Compute (`6` suites, `14` `/usr/bin/time -l` logs, `20` JSON artifacts): **`16,529.61 s` (`275.5 min`)**, peak RSS **`1,036.9 MiB` (`1.01 GiB`**, `<= 40 GiB` cap), **`0` swaps**.
  - Fail-Closed Unit Tests (`runs/so04_holdout/so04_tests.json`): **`9/9 PASS`** (`-Wall -Wextra -Werror`, `22/22` NaN/Inf fail-closed checks, `m5_diff=0`, `pool_diff=0`).
  - Holdout Disjointness Audit (`so04_analyze.py --check-disjoint`): **`6/6 PASS`** (zero exact overlap and zero cyclic equivalence with all SO-01/SO-02/SO-03 permutations & cycles).
  - Independent Pre-Freeze Skeptical Audit (`fluid-analyst`): **`CLEAN GO`** (`0` blockers).

---

## 1. What Changed in Our Scientific Understanding

1. **Reframing the Persistence–Responsiveness–Consolidation Tradeoff (Challenge to Prior Framing):**
   - Epoch 0 forensic decomposition (`runs/so04_disc/forensics_epoch0.json`) proved that `Aged_INTACT` failures in SO-03 were **not** solely rival preemption via `ek==8` transmission: `late_arrival = 0` across all 4 baselines, `SO03_P1_ModSTP`'s failures (`4/4` on `4001`) were **100% self-refractoriness** (`br == k_last`, high `fat_q`), while `SO03_P2_BGAdapt` suffered 50% self-refractoriness + 50% rival preemption.
   - Separating these two failure modes with strictly local, silence-zero mechanisms — a **dendritic plateau buffer (`d_dend`) + bimodal `tau_q` heterogeneity** (Larkum 2013) for self-refractoriness and **mismatch-gated lateral yielding (`v_vip`)** (Hertäg & Sprekeler 2020) for rival preemption — achieved **`0.9219` `Aged_INTACT` at `65k`** (`+18.75pp` over `SO03_P1`, `+28.13pp` over `SO03_P2`) and **`1.000` (`32/32`, positive `minA` on `2/2` roots) at `256k`** with **ZERO `sens_gate` and ZERO global `ek==8` STP**, with **double causal necessity proven on `4/4` fresh roots** (`ablation65k`).
2. **Mechanistic Honesty on G4 (`w_xz < w_xw` vs. Positive `U_A`/`U_B`) & 100% Full-Law (`NONE` ITI) Training:**
   - In `holdout65k` (`--full_law_iti 0`), `SO04_DualComp_P2` achieved positive `UA = +0.276` and #1 `UB = +0.188`, **but** per-root inspection revealed `mean(w_xz) < mean(w_xw)` on all 4 roots (`0.127–0.184` vs `0.199–0.373`), alongside strongly positive `cut` arms (`UA = +0.194`, `UB = +0.150`). Because `SO04_DualComp_P2` preserved 1-hop `w_xy`/`w_yz` cleanly across silence without `P2`'s `rep_e` habituation, its measured `t=60..160` utility is **predominantly 2-hop `X -> Y -> Z` retention**, with only a modest offline replay increment (`intact - cut = +0.082 / +0.038`) — not clean 1-hop `w_xz >> w_xw` consolidation.
   - Under **100% Full-Law (`NONE` ITI, ZERO `CUT_BG_TO_A`)** (`Suite E`, `4/4` fresh roots), both `M5_REF` (`UA = -0.004`) and `SO03_P2_BGAdapt` (`UA = -0.014, UB = -0.003`) collapsed because spontaneous ITI bursts overwrote `X->Y->Z` with `Z->W->X`. **`SO04_F12_Quiet`** (novelty-gated 1-hop + `inter_drive`-gated 2-hop plasticity) achieved the **first positive 4-root mean under 100% full-law ITIs** (`UA = +0.152, UB = +0.053`, `Aged = 0.906`, `Track D = 0.648 vs sham 0.445 [+0.203]`). Presynaptic sensory-tagged eligibility (`e_sens`, discovery `screen_esens.json`) eliminated ITI-seeded `w_xw` (`0.021–0.025`) while revealing a 105-step decay tradeoff — a clear SO-05 target.
3. **True Endogenous History-Conditioned Reception (G2) & Causal Fluid Ecology (`SO04_Fluid_Unified`):**
   - Eliminated SO-03's artificial `+0.35` `role 12` boost and unequal-dose pulse confound. Both `SO04_DualComp_P2` (`0.510`, `5.0×` over `SO03_P1`/`P2`) and `M5_REF` (`0.516`) exhibit strong endogenous context-dependent reception with exact bit-identical `E_A(t)` replay (`deliv_diff = 0.0`).
   - In the unpartitioned fluid medium (`ZERO A0..A3/B0..B3 IDs`, `ZERO kCos4/b_base_ang`, `ZERO reset_c2_fast`), **`SO04_Fluid_Unified`** passed **all 5 predeclared Claim 5 floors** on `4/4` fresh roots, including isolated `Pool_B` Oja amplification (`5.17×` over `Oja_OFF` with `Pool_A` plasticity ON), selective emergent-assembly perturbation (`-21.2%` vs Sham `-4.9%`), continuous 2500-step no-reset lifetime (`latch=0`, `IntAcc_arb=1.000`), and first-ever endogenous Fluid G2 (`0.4525`, `267×–2,375×` `CUT_BG_B` collapse).

---

## 2. Reconciled Claim-by-Claim Verdicts (Frozen SHA `7a943128`)

| Predeclared Claim (`SO04_SPEC.md`) | Reconciled Verdict | Exact Audited Scope, Per-Root Evidence & Limitations |
|---|---|---|
| **Claim 1:** Unified Persistence–Responsiveness–Consolidation without `sens_gate` / global `ek==8` STP (`SO04_DualComp_P2`, `holdout65k` + `ablation65k`, `n=4`) | **STRONG PARTIAL** | `Aged_INTACT`: `0.9219` (`mnA=+0.394`, `11/16` all-4 phases vs `P1 0.7344`, `P2 0.6406`, `M5 0.5469`), **but** all 4 worst `minA` are negative in `holdout65k` (`mean -0.122`). **Double causal necessity proven on `4/4` roots (`ablation65k`):** `no_dend` drops `acc 0.938 -> 0.531` (`4of4 12 -> 0`); `no_vip` drops `mnA +0.441 -> +0.287`. **Consolidation caveats:** `UA = +0.276` clears `+0.25` falsifier & beats `P1 (-0.074)`/`P2 (+0.266)`/`CUT (+0.194)`/`PAS (-0.098)`/`SHUF (+0.011)`, but misses `+0.35` stretch floor, loses to `cut` on `99704`, near-ties `shuf` on `99702`, has modest `intact - cut` (`+0.082 UA`, `+0.038 UB`), and exhibits `w_xz < w_xw` on `4/4` roots (2-hop `X->Y->Z` retention rather than 1-hop shortcut consolidation). Controlled (`CUT_BG_TO_A`) ITIs. |
| **Claim 2:** True Endogenous Factorial G2 & Matched-Dose Pulse (`holdout65k`, `n=4`) | **STRONG PARTIAL** | `zero_artificial_boost=true`, `deliv_diff=0.0`, `rx_ea_diff=0.0` on `4/4` roots. `SO04_DualComp_P2` `intact_ctx = 0.5096` (`5.0×` over `SO03_P1 0.097` & `SO03_P2 0.102`), **but** residual `cut_bgb = 0.0533` (`9.55×` collapse) narrowly misses the predeclared `<= 0.04 / >= 10×` floor; `M5_REF` (`0.516, cut 0.0015`) and `P2_NO_BG_ADAPT` (`0.515, cut 0.0000`) are equally strong (not universal superiority). Matched-dose pulse (`dose_ratio = 1.0026`, `dose_matched_ok=true`): `tf_slow=0.000, tf_fast=0.514` (`|diff|=0.514 >= 0.25`), demonstrating matched-dose burst-intensity/coincidence discrimination (not sustained-over-transient dominance). |
| **Claim 3:** `50k` Continuous Vitality & Mature Responsiveness (`long50k`, `n=2`) + `256k` Scaling (`holdout256k`, `n=2`) | **STRONG PASS (50k + 256k Aged/G2) / PARTIAL (256k G4)** | **`long50k` (`99701..99702`):** `SO04_DualComp_P2` `sw_ok=true`, `723/746` events, `0` latches, `0` unrecovered, `100% b_rec`, `aged50k = 0.8125 / 0.9375` (mean **`0.8750`**, `mnA=+0.411`, vs `SO03_P2 0.531`). `SO03_P1` remains Pareto specialist on `50k H_trans` (`0.557`) and `aged50k minA (+0.511)`. **`holdout256k` (`99801..99802`):** `SO04_DualComp_P2` **`Aged = 1.000 / 1.000` (`minA = +0.257 / +0.136`, `4/4` phases on `2/2`!)**, `G2 = 0.507` (`12.0×` cut collapse), `Track D = 0.656 vs sham 0.312 (+0.344)`, `G4 UA = +0.484 / +0.071` (mean `+0.278`, just below `+0.30` floor due to `99802`), `UB = +0.095` (#1 of 3). |
| **Claim 4:** Track D Grounding (`holdout65k`, `n=4`) & 100% Full-Law ITI Comparison (`Suite E`, `n=4`) | **PARTIAL** | **`holdout65k` Track D:** `SO04_DualComp_P2` `0.500 vs sham 0.281` (`+0.219 >= +0.15`, #1 contrast vs `M5 -0.156`, `P2_NO_BG -0.047`, `P2 +0.117`), **but** sham wins `99702` (`0.469 vs 0.375`), `cut_inter` wins `99702/99704`, and `mean first_z (0.109) < false_w (0.297)` shows residual cycling. **Suite E (100% Full-Law `NONE` ITI):** `SO04_F12_Quiet` beats `M5_REF` and `SO03_P2` on `Aged` (`0.906` vs `0.547/0.641`), full-law `G4 UA` (`+0.152` vs `-0.004/-0.014`), `UB` (`+0.053` vs `+0.022/-0.003`), and full-law `Track D` (`0.648 vs sham 0.445 [+0.203]`, vs `M5 -0.141`, `P2 +0.047`); bounded partial because `G2 = 0.119` and `faW = 0.508 > fmZ = 0.305`. |
| **Claim 5:** Causal Fluid Ecology (`SO04_Fluid_Unified` vs `C2_v4_baseline`, `fluid_holdout`, `n=4`) | **FULL PASS (All 5 Aggregate Floors; Scoped to Engineered Pools)** | `fin=sw=dose=1` on `4/4` fresh roots (`99701..99704`): isolated Oja **`5.17×`** (`4.03–6.06×` vs `C2_v4 2.05×`, `intact_mb = 0.143–0.342` vs `oja_off_mb = 0.026–0.062`), continuous 2500-step no-reset **`latch=0, cutBG=0, maxDur=110–151, IntAcc_arb=1.000` (`4/4`)**, selective perturbation (`M=256`) **`-21.2%` vs Sham `-4.9%`** (`16.3pp >= 15pp`, per-root TopK `-16.6%, -21.8%, -31.3%, -15.3%`), matched-dose `tf(S/F)` **`145.6×`** (`63.7–356.8×`, `dose_ratio=0.9994–1.0017`, `dose_slow/fast ~61`; raw `tf_slow_pb`/`tf_fast_pb` scalars not separately exported in JSON), and endogenous Fluid G2 **`0.4525`** (`0.292–0.572` → `cutBGB 0.00024–0.00109`, **`267×–2,375×` collapse**). Scope: operates within engineered `S_A/A/B/BG/carrier` pools; perturbation tests causal role of stimulus-response sets, not freely migrating/dissolving region hierarchies. |

---

## 3. Programmatically Generated Sealed Holdout Tables (`so04_analyze.py --all-holdouts`)

All tables below are verbatim outputs of `python3 so04_analyze.py --all-holdouts` (`runs/so04_holdout/so04_tables_generated.md`, zero hand-transcribed values). Raw JSONs remain authoritative.

### 3.1 Suite A: `long50k` (`N=65,536`, `n=2` Fresh Roots `99701..99702`, Single Continuous Detector)

| Seed | Model | `sw_ok` | `ev` | `latch / open / unrec` | `H_visit / H_trans / rep` | `dwell (mean±sd)` | `b_rec` | `aged50k (minA / mnA / acc / 4of4)` |
|---:|---|---|---:|---|---|---|---|---|
| 99701 | `SO03_P1_ModSTP` | true | 283 | 0 / 1 / 0 | 1.999 / 0.702 / 0.000 | 61.3±0.9 | 1.000 | 0.511 / 0.514 / 1 / 4 |
| 99701 | `SO03_P2_BGAdapt` | true | 691 | 0 / 1 / 0 | 2.000 / 0.000 / 0.000 | 64.2±0.9 | 1.000 | -0.484 / 0.160 / 0.562 / 0 |
| 99701 | `SO04_DualComp_P2` | true | 723 | 0 / 1 / 0 | 2.000 / 0.038 / 0.000 | 55.7±0.8 | 1.000 | -0.159 / 0.383 / 0.812 / 1 |
| 99702 | `SO03_P1_ModSTP` | true | 283 | 0 / 0 / 0 | 2.000 / 0.412 / 0.000 | 61.3±0.8 | 1.000 | 0.511 / 0.513 / 1 / 4 |
| 99702 | `SO03_P2_BGAdapt` | true | 680 | 0 / 1 / 0 | 2.000 / 0.013 / 0.000 | 64.2±1.0 | 1.000 | -0.424 / 0.094 / 0.500 / 1 |
| 99702 | `SO04_DualComp_P2` | true | 746 | 0 / 1 / 0 | 2.000 / 0.030 / 0.000 | 55.7±0.7 | 1.000 | -0.063 / 0.440 / 0.938 / 3 |
| **Mean (n=2)** | `SO03_P1_ModSTP` | True | 283.0 | 0.0 / 0.5 / 0.0 | 1.999 / 0.557 / 0.000 | 61.3±0.9 | 1.000 | 0.511 / 0.513 / 1.000 / 4.0 |
| **Mean (n=2)** | `SO03_P2_BGAdapt` | True | 685.5 | 0.0 / 1.0 / 0.0 | 2.000 / 0.006 / 0.000 | 64.2±0.9 | 1.000 | -0.454 / 0.127 / 0.531 / 0.5 |
| **Mean (n=2)** | `SO04_DualComp_P2` | True | 734.5 | 0.0 / 1.0 / 0.0 | 2.000 / 0.034 / 0.000 | 55.7±0.8 | 1.000 | -0.111 / 0.411 / 0.875 / 2.0 |

### 3.2 Suite B: `fluid_unified_holdout` (`N=16,384`, `n=4` Fresh Roots `99701..99704`)

| Variant | Seed | `ok (fin/sw/dose)` | `OjaGain` | `Jacc` | `b / maxDur / latch` | `IntAcc (b/arb)` | `Pert (TopK / Sham)` | `MatchedTF (dr)` | `Fluid G2 (ctx / cut / ratio)` |
|---|---:|---|---:|---:|---|---|---:|---|---|
| `C2_v4_baseline` | 99701 | 1/1/1 | 2.05x | 0.243 | 5 / 229 / 0 | 1 / 1 | -33.4% / -6.8% | 1.09x (1.0013) | 0.0001 / 0.00012 (0.6x) |
| `C2_v4_baseline` | 99702 | 1/1/1 | 2.25x | 0.238 | 5 / 227 / 0 | 1 / 1 | -43.3% / -11.0% | 1.34x (0.9996) | 0.0002 / 0.00028 (0.7x) |
| `C2_v4_baseline` | 99703 | 1/1/1 | 1.89x | 0.252 | 5 / 227 / 0 | 1 / 1 | -39.8% / 1.6% | 1.97x (0.9991) | 0.0000 / 0.00005 (1.0x) |
| `C2_v4_baseline` | 99704 | 1/1/1 | 2.01x | 0.253 | 5 / 224 / 0 | 1 / 1 | -31.7% / -4.1% | 1.84x (1.0003) | 0.0000 / 0.00005 (0.7x) |
| `SO04_Fluid_Unified` | 99701 | 1/1/1 | 5.06x | 0.227 | 7 / 151 / 0 | 1 / 1 | -16.6% / -0.3% | 92.71x (0.9994) | 0.3868 / 0.00051 (761.2x) |
| `SO04_Fluid_Unified` | 99702 | 1/1/1 | 6.06x | 0.221 | 6 / 110 / 0 | 1 / 1 | -21.8% / -7.7% | 63.70x (1.0003) | 0.2918 / 0.00109 (267.3x) |
| `SO04_Fluid_Unified` | 99703 | 1/1/1 | 4.03x | 0.234 | 5 / 122 / 0 | 1 / 1 | -31.3% / -7.7% | 356.76x (1.0017) | 0.5720 / 0.00024 (2374.5x) |
| `SO04_Fluid_Unified` | 99704 | 1/1/1 | 5.53x | 0.232 | 5 / 133 / 0 | 1 / 1 | -15.3% / -4.1% | 69.22x (1.0009) | 0.5593 / 0.00024 (2334.5x) |
| `C2_v4_baseline` | **Mean (n=4)** | 1/1/1 | 2.05x | 0.246 | 5.0 / 226.8 / 0 | 1.000 / 1.000 | -37.1% / -5.1% | 1.56x (1.0001) | 0.0001 / 0.00012 (0.7x) |
| `SO04_Fluid_Unified` | **Mean (n=4)** | 1/1/1 | 5.17x | 0.228 | 5.8 / 129.0 / 0 | 1.000 / 1.000 | -21.2% / -4.9% | 145.60x (1.0006) | 0.4525 / 0.00052 (1434.4x) |

### 3.3 Suite C (`ablation65k`), Suite D (`holdout65k`), Suite E (`holdout65k_fulllaw`), & Suite F (`holdout256k`) — 4-Root / 2-Root Means

*(Full per-root rows for all 4 suites are preserved in [so04_tables_generated.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/runs/so04_holdout/so04_tables_generated.md) and immutable JSONs under `runs/so04_holdout/` and `runs/so04_holdout_fulllaw/`.)*

| Suite | Model | `Aged (minA / mnA / acc / 4of4)` | `G2 Fact (ctx / cutBGB)` | `G4 (UA / UB / cutB / pasB / iti)` | `TD (int / sham / fmZ / faW)` |
|---|---|---|---:|---|---|
| **C: `ablation65k` (`n=4`)** | `DCP2_intact` | `+0.070 / +0.441 / 0.938 / 3.0` | `0.510 / 0.0533` | `-0.027 / +0.196 / +0.097 / -0.059 / cut` | `0.406 / 0.391 / 0.078 / 0.422` |
| **C: `ablation65k` (`n=4`)** | `DCP2_no_dend` | `-0.238 / +0.229 / 0.531 / 0.0` | `0.240 / 0.0065` | `+0.077 / -0.029 / +0.068 / -0.044 / cut` | `0.438 / 0.375 / 0.234 / 0.422` |
| **C: `ablation65k` (`n=4`)** | `DCP2_no_vip` | `-0.439 / +0.287 / 0.781 / 0.8` | `0.479 / 0.0299` | `+0.050 / +0.090 / +0.133 / -0.041 / cut` | `0.422 / 0.422 / 0.219 / 0.453` |
| **C: `ablation65k` (`n=4`)** | `DCP2_no_bga` | `+0.070 / +0.441 / 0.938 / 3.0` | `0.515 / 0.0379` | `-0.027 / +0.193 / +0.042 / -0.022 / cut` | `0.781 / 0.688 / 0.328 / 0.766` |
| **D: `holdout65k` (`n=4`)** | `M5_REF` | `-0.503 / +0.115 / 0.547 / 0.0` | `0.516 / 0.0015` | `+0.534 / +0.027 / -0.036 / -0.015 / cut` | `0.477 / 0.633 / 0.406 / 0.703` |
| **D: `holdout65k` (`n=4`)** | `SO03_P1_ModSTP` | `-0.249 / +0.302 / 0.734 / 0.5` | `0.097 / 0.0012` | `-0.074 / -0.092 / -0.064 / +0.019 / cut` | `NOT_EXECUTED` |
| **D: `holdout65k` (`n=4`)** | `SO03_P2_BGAdapt` | `-0.454 / +0.236 / 0.641 / 0.5` | `0.102 / 0.0030` | `+0.266 / +0.180 / -0.117 / +0.008 / cut` | `0.352 / 0.234 / 0.164 / 0.289` |
| **D: `holdout65k` (`n=4`)** | `P2_NO_BG_ADAPT` | `-0.454 / +0.236 / 0.641 / 0.5` | `0.515 / 0.0000` | `+0.266 / -0.002 / -0.063 / +0.008 / cut` | `0.539 / 0.586 / 0.281 / 0.562` |
| **D: `holdout65k` (`n=4`)** | **`SO04_DualComp_P2`** | **`-0.122 / +0.394 / 0.922 / 2.8`** | **`0.510 / 0.0533`** | **`+0.276 / +0.188 / +0.150 / -0.059 / cut`** | **`0.500 / 0.281 / 0.109 / 0.297`** |
| **E: `fulllaw65k` (`n=4`)** | `M5_REF` | `-0.503 / +0.115 / 0.547 / 0.0` | `0.516 / 0.0016` | `-0.004 / +0.022 / +0.027 / +0.174 / full` | `0.570 / 0.711 / 0.312 / 0.828` |
| **E: `fulllaw65k` (`n=4`)** | `SO03_P2_BGAdapt` | `-0.454 / +0.236 / 0.641 / 0.5` | `0.102 / 0.0030` | `-0.014 / -0.003 / -0.078 / -0.074 / full` | `0.617 / 0.570 / 0.258 / 0.812` |
| **E: `fulllaw65k` (`n=4`)** | **`SO04_F12_Quiet`** | **`-0.121 / +0.391 / 0.906 / 2.5`** | **`0.119 / 0.0138`** | **`+0.152 / +0.053 / +0.040 / -0.030 / full`** | **`0.648 / 0.445 / 0.305 / 0.508`** |
| **F: `holdout256k` (`n=2`)** | `M5_REF` | `-0.418 / +0.091 / 0.656 / 1.5` | `0.516 / 0.0015` | `+0.318 / +0.080 / +0.038 / -0.117 / cut` | `0.875 / 0.562 / 0.406 / 0.562` |
| **F: `holdout256k` (`n=2`)** | `SO03_P1_ModSTP` | `-0.110 / +0.321 / 0.875 / 2.0` | `0.098 / 0.0012` | `+0.006 / +0.089 / -0.054 / -0.048 / cut` | `0.000 / 0.094 / 0.000 / 0.094` |
| **F: `holdout256k` (`n=2`)** | **`SO04_DualComp_P2`** | **`+0.196 / +0.393 / 1.000 / 4.0`** | **`0.507 / 0.0421`** | **`+0.278 / +0.095 / -0.100 / -0.037 / cut`** | **`0.656 / 0.312 / 0.125 / 0.312`** |

---

## 4. Apparatus & Hardware Progress, Negative Results, & Justified Stop Decision

- **Reusable SO-04 Apparatus:** `src/so04_apparatus.hpp`, `src/so04_runner.cpp`, `src/so04_tests.cpp` (`9/9 PASS`, `22/22` NaN/Inf fail-closed), `src/so04_fluid_apparatus.hpp`, `src/so04_fluid_runner.cpp`, and `so04_analyze.py` permanently resolve all SO-03 audit blockers (true endogenous factorial G2, matched-dose pulse controls, full-state `isfinite`, single continuous 50k detector with `H_visit/H_trans/rep`, explicit `NOT_EXECUTED` markers, per-variant/per-root JSON exports, and programmatic table/SHA256 generation). All SO-01/02/03 files remain `0` bytes diff.
- **Preserved Negative & Partial Results:**
  1. `SO04_DualComp_P2` `w_xz < w_xw` on `holdout65k` (2-hop `X->Y->Z` retention rather than 1-hop consolidation).
  2. `SO04_F3_WLC` (`screen_f3.json`): proved WLC saddle asymmetry causally increases `H_trans` (`1.23–1.29` vs `0.60–0.83`), but weak on `G2`/`Track D`.
  3. `r_inter` + `e_sens` (`screen_rinter.json`, `screen_esens.json`, `screen_esens2.json`): `e_sens` eliminated ITI `no_wxw` (`0.021–0.025`) and lifted `H_trans` to `2.71–3.01`, but decayed too fast across 105-step `cue(X)->cue(Y)` intervals.
  4. `Track D` still shows `first_z < false_w` cycling on `65k` across all models.
- **Justified Stop Decision:** The campaign utilized the full authorized 6-hour soft horizon (`10:14:34 → 16:30:25-08:00`, `16,529.6 s` sealed holdout compute, `0` swaps, `1.01 GiB` peak RSS) to complete discovery across 4 competing families, freeze Checkpoint #1 (`7a943128`), and finish all 6 fresh untouched sealed holdout suites (`A..F`) with `rc=0`. Stopping now respects the authorized 6h heavy-execution cutoff without extending compute or leaving unvalidated claims.
- **Independent Recommendations for SO-05:**
  1. **Unify `SO04_DualComp_P2` + `rep_e` + Slow-Decaying `e_sens`:** Restore `w_xz >> w_xw` 1-hop shortcut consolidation while keeping `0.92–1.00` `Aged_INTACT` and eliminating 550-step `NONE`-ITI overwrite.
  2. **Fluid Associative Consolidation & Spatial Migration:** Extend `SO04_Fluid_Unified` (which already cleared all 5 Claim 5 floors) to test offline associative chaining and freely migrating spatial assemblies (`65k` torus).
  3. **Non-Cycling Grounding:** Replace fixed `(k*+1)%4` motor readout with inhibition-gated / action-cost motor dynamics where `first_z >> false_w` is required for positive net reward.

**Closeout Status:** `READY FOR SCIENTIFIC OBJECTIVE REVIEW` *(no merge without owner authorization)*
