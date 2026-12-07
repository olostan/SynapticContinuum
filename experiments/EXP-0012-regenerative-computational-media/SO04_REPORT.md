# EXP-0012 SO-04 — Scientific Report: Integrated Adaptive Computational Medium

- **Overall Status:** `SUBSTANTIAL SCIENTIFIC ADVANCE — SCOPED PARTIAL + CLAIM 5 AGGREGATE PASS` — `READY TO MERGE` *(following final PI scientific review `PR #51#issuecomment-7468558029` focused documentation & resource-accounting closeout)*
- **Objective Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`; PI Interim Steering: `PR #51#issuecomment-7466541262`; Final PI Review: `PR #51#issuecomment-7468558029`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51`
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/SO-02/SO-03 sources & artifacts preserved strictly immutable, `0` bytes diff)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (`0` bytes diff on `src/` & predeclared `SO04_SPEC.md` across all 6 sealed holdout suites and this closeout)
- **Hardware & Runtime Accounting:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM; Apple Clang C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`).
  - **Executor-Reported Tests (`runs/so04_holdout/so04_tests.json`):** `9/9 PASS` (`-Wall -Wextra -Werror`, `22/22` NaN/Inf fail-closed checks, `m5_diff=0`, `pool_diff=0`; not independently re-executed by PI).
  - **Disjointness Audit (`so04_analyze.py --check-disjoint`):** `6/6 PASS` (zero exact overlap with `V_A..V_L` / `SetA..Q2`; note `SetR2 = reverse(SetR1)`, so `SetR1/SetR2` test both directions of **one** novel undirected 4-cycle class, not two independent cycle families).
  - **Independent Pre-Freeze Skeptical Audit (`fluid-analyst`):** `CLEAN GO` (`0` blockers).
  - **Total Sealed Holdout Compute (`6` suites, `14` `/usr/bin/time -l` logs, `20` JSON artifacts):** **`16,529.61 s` (`275.5 min`, `76.5%` of the 360-min soft horizon)**, peak RSS **`1,036.9 MiB` (`1.01 GiB`**, `<= 40 GiB` cap), **`0` swaps**. **Deadline overrun explicitly disclosed in §4 below.**

---

## 1. What Changed in Our Scientific Understanding

1. **Separating Self-Refractoriness vs. Rival Preemption (Challenge to Prior Framing):**
   - Epoch 0 forensic decomposition (`runs/so04_disc/forensics_epoch0.json`) showed that `late_arrival = 0` across tested baselines; `SO03_P1_ModSTP`'s `Aged_INTACT` failures (`4/4` on `4001`) were self-refractoriness (`br == k_last`, high `fat_q`), while `SO03_P2_BGAdapt` had both self-refractoriness and rival preemption.
   - Adding strictly local, silence-zero mechanisms — a **dendritic plateau buffer (`d_dend`) + bimodal `tau_q` heterogeneity** (Larkum 2013) and **mismatch-gated lateral yielding (`v_vip`)** (Hertäg & Sprekeler 2020), with **ZERO `sens_gate` and ZERO global `ek==8` STP** — raised `65k` `Aged_INTACT` to **`0.9219`** (vs `P1 0.7344`, `P2 0.6406`, `M5 0.5469`) and `256k` (`4` coupled groups) to **`1.000` (`32/32`, positive `minA +0.257 / +0.136`)**, with both mechanisms shown to contribute in `ablation65k` (`no_dend` drops accuracy on `4/4`; `no_vip` degrades mean margin on `4/4`, tying accuracy on `99702`).
2. **G4 Control Limitations (`w_xz < w_xw`) & 100% Full-Law (`NONE` ITI) Training:**
   - In controlled `holdout65k` (`--full_law_iti 0`), `SO04_DualComp_P2` achieved `UA = +0.2758` vs `cut +0.1941` and `UB = +0.1882` vs `cut +0.1496`, **but** missed the `+0.35` floor, lost `cut` on `99704`, near-tied `shuf` on `99702`, and showed `mean(w_xz) < mean(w_xw)` on all 4 roots (`0.127–0.184` vs `0.199–0.373`). The hypothesis that positive `UA`/`UB` reflects 2-hop `X -> Y -> Z` retention rather than 1-hop shortcut consolidation is **plausible, not established by selective path ablation**.
   - Under **100% Full-Law (`NONE` ITI, ZERO `CUT_BG_TO_A`)** (`Suite E`, `n=4`), `M5_REF` (`-0.0037`) and `SO03_P2_BGAdapt` (`-0.0144`) collapsed, whereas **`SO04_F12_Quiet`** achieved positive `UA` on all 4 roots (`[+0.133, +0.184, +0.084, +0.205]`, mean `+0.1516`). **Critical control disclosure:** `shuf_dose_ok = false` on **all 4** `SO04_F12_Quiet` roots (`0.742–0.905`), all 4 `SO03_P2` roots, and `3/4` `M5_REF` roots — the shuffle arm is therefore **NOT** a valid dose-matched causal control in Suite E.
3. **Methodological Upgrade on G2 & Causal Fluid Ecology (`SO04_Fluid_Unified`):**
   - Eliminated SO-03's artificial `+0.35` `role 12` boost and unequal-dose pulse confound; established real history-conditioned state sensitivity in both fixed-pool (`SO04_DualComp_P2`, `M5_REF`, `P2_NO_BG_ADAPT`) and unpartitioned fluid (`SO04_Fluid_Unified`) media, with explicit control caveats disclosed below.
   - `SO04_Fluid_Unified` passed **all five aggregate numeric floors across four roots** (isolated `Pool_B` Oja `5.17×`, continuous 2500-step no-reset `latch=0 / IntAcc=1.000`, selective TopK perturbation `-21.23%` vs Sham `-4.94%`, matched-carrier-dose `tf=145.6×`, and endogenous Fluid G2 `0.4525`, `267×–2,375×` collapse), scoped strictly to engineered pools rather than emergent region migration/hierarchy.

---

## 2. Reconciled Claim-by-Claim Verdicts (Frozen SHA `7a943128`)

| Predeclared Claim (`SO04_SPEC.md`) | Reconciled Verdict | Exact Audited Scope, Control Limitations & Per-Root Evidence |
|---|---|---|
| **Claim 1:** Unified Persistence–Responsiveness–Consolidation without `sens_gate` / global `ek==8` STP (`SO04_DualComp_P2`, `holdout65k` + `ablation65k`, `n=4`) | **STRONG PARTIAL** | `65k` `Aged_INTACT`: `0.921875` vs `P1 0.734375`, `mnA=+0.394`, `11/16` all-4 phases, **but** all 4 root minima negative (`mean -0.122`). `ablation65k`: `no_dend` reduces accuracy on `4/4` (`0.938 -> 0.531`, `4of4 12 -> 0`); `no_vip` ties accuracy on `99702` (`0.812`) while degrading `mnA` on `4/4` (`+0.441 -> +0.287`) — supports local mechanism contributions, not strict universal necessity or proof of two distinct failure causes beyond tested diagnostic roots. **`no_bga` ablation mixed:** harvest increases (`0.78125` vs `0.40625`) while specificity worsens (`first_z - false_w = -0.438` vs `-0.344`), not broad necessity. Controlled G4 (`CUT_BG_TO_A` ITI): `UA=+0.2758` vs `cut +0.1941`, `UB=+0.1882` vs `cut +0.1496` (misses `+0.35` floor; `99704` loses `cut`; `99702` near-ties `shuf`; `mean w_xz < w_xw` on `4/4` roots; 2-hop retention explanation plausible, not proven by path ablation). Same law/config tested across separate experiments, not all capabilities in one continuous lifetime. |
| **Claim 2:** True Endogenous Factorial G2 & Matched-Dose Pulse (`holdout65k`, `n=4`) | **STRONG PARTIAL** | Major methodological fix over SO-03 (`zero_artificial_boost=true`, no-emission subtraction, `CUT_BG_B` in both contexts). `SO04_DualComp_P2` `65k` `0.5096 / 0.0533 = 9.55×` misses `<= 0.04 / >= 10×` floor (`256k` `0.5074 / 0.0421 = 12.05×`, residual still `> 0.04`, clears 256k `>= 0.40` criterion). `M5_REF` (`0.516 / 0.0015`) and `P2_NO_BG_ADAPT` (`0.515 / 0.0000`) are equally strong (not unique to SO-04). **Control disclosures:** `H0`/`H1` differ in age and `H1` has extra `CUT_A_TO_E` settle (proves history-conditioned state sensitivity, not specific learned history independent of age/arousal); `CUT_BG_B` arms do not simultaneously pass `CUT_A_TO_E` enum (though `E_A` `a/r` is overwritten each step); `deliv_diff` compares assigned source samples in intact arms and `rx_ea_diff` compares B output parity (not per-synapse current). Matched-dose pulse (`dr=1.0026`) integrates post-step mean `E_A` magnitude (carrier-level proxy, not per-receptor current); comparator searches signed `slow - fast` while candidate responds `fast > slow` (`0.514`), so cannot claim strongest nonlinear baseline defeated. |
| **Claim 3:** `50k` Continuous Vitality & Mature Responsiveness (`long50k`, `n=2`) + `256k` Scaling (`holdout256k`, `n=2`) | **PARTIAL OVERALL** *(Scoped `50k` & `256k` responsiveness positive)* | **`long50k` (`99701..99702`):** `SO04_DualComp_P2` `723/746` completed events, **`terminal_open = 1` each**, `0` recorded latches/unrecovered, `100%` recorded B recruitment. `aged50k = 0.8125 / 0.9375` (mean `0.875`) beats `SO03_P2` (`0.531`) **but loses to same-root `SO03_P1` (`1.000 / 1.000`, `minA +0.511`)** — fails predeclared requirement to beat BOTH `P1` and `P2`. Very low `H_trans = 0.038 / 0.030` despite `H_visit = 2.0`: persistent near-deterministic cycles, not ongoing diverse/useful computation. **`holdout256k` (`99801..99802`, 4 coupled groups — not independent topology generalization; `99802` completed `15m 51s` past hard cutoff, §4):** `Aged = 1.000 / 1.000` (`minA +0.257 / +0.136`), `G2 = 0.507`, **but** `G4 UA = +0.484 / +0.071` (mean `+0.2777`) misses `+0.30` and `M5` (`+0.318`), and `99802` loses shuffle on `UA` and `UB`. |
| **Claim 4:** Track D Grounding (`holdout65k`, `n=4`) & 100% Full-Law ITI Comparison (`Suite E`, `n=4`) | **PARTIAL** *(Valuable full-law `F12_Quiet` lead; unmatched Suite E shuffle disclosed)* | **Suite E (100% Full-Law `NONE` ITI):** `SO04_F12_Quiet` `UA = [+0.133, +0.184, +0.084, +0.205]` (mean `+0.1516`) beats `M5 (-0.0037)` and `P2 (-0.0144)`, `cut (-0.0671)`, `passive (-0.0916)`, `no_idle (+0.0270)`, **but `shuf_dose_ok = false` on ALL FOUR `F12_Quiet` roots** (`0.742–0.905`), all `P2` roots, and `3/4` `M5` roots — unmatched shuffle is **NOT** a valid causal control! `UA` loses `no_idle` on `99703` and barely clears it on `99701`; `UB` negative on `99701/99703` (mean `+0.0526` vs `cut +0.0404`). Mean of per-variant `w_xz/w_xw` ratios is `3.855` (vs `M5 2.686 / P2 1.894`), but root mean `w_xz < w_xw` on `99701/99703` (no universal shortcut claim). **Track D:** Full-law `F12_Quiet` `0.6484 vs sham 0.4453` loses sham & `no_idle` on `99703`, loses `no_idle` on `99704`, `fZ 0.305 < fW 0.508`. Controlled `DCP2` `0.500 vs sham 0.281` loses sham on `99702`, loses `cut_inter` on `99702/99704`, `fZ 0.109 < fW 0.297`. `256k` `DCP2` `0.656 vs 0.312` ties sham on `99802`, loses absolute harvest to `M5 (0.875)`, `fZ 0.125 < fW 0.3125`. Fixed motor mapping and forked trials remain. |
| **Claim 5:** Causal Fluid Ecology (`SO04_Fluid_Unified` vs `C2_v4_baseline`, `fluid_holdout`, `n=4`) | **AGGREGATE NUMERIC PROTOCOL PASS** *(Scoped to engineered pools)* | Passes **all five aggregate floors across four roots** (`fin=sw=dose=1` on `4/4`): isolated Oja `5.17×` (`4.03–6.06×`), continuous 2500-step no-reset `latch=0, cutBG=0, maxDur=110–151, IntAcc_arb=1.000`, selective TopK mean `-21.23%` vs Sham `-4.94%` (`16.3pp >= 15pp`, **though `99701 [-16.6%]` and `99704 [-15.3%]` are below 20% magnitude**), matched-carrier-dose `tf=145.6×` (`63.7–356.8×`), and endogenous Fluid G2 `0.4525` (`267–2,375×` collapse). **Control & scope disclosures:** Baseline `C2_v4` already has stronger relative TopK drop (`-37.1% vs -5.1%`) and identical `IntAcc (1.000)`; TopK compares strongest cue responders vs size-matched random (not activity/degree/connectivity-matched); arbitrary-phase probes use 4 fixed waits with frozen plasticity on forked states; G2 `H0`/`H1` differ in age/cut settle; **actual `SO04_Fluid_Unified` carrier doses are `38.7–45.0`** (vs `C2_v4` `57.4–64.6`); pulse ratios sit near a small denominator and raw slow/fast absolute outputs are unavailable in JSON; scoped to engineered `S_A/A/B/BG/carrier` pools, not emergent region migration/hierarchy. |

---

## 3. Programmatically Generated Sealed Holdout Tables (`so04_analyze.py --all-holdouts`)

All tables below are generated from raw JSONs via `python3 so04_analyze.py --all-holdouts` (full per-root rows in [so04_tables_generated.md](runs/so04_holdout/so04_tables_generated.md)). Raw JSONs remain authoritative.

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

| Variant | Seed | `ok (fin/sw/dose)` | `OjaGain` | `Jacc` | `b / maxDur / latch` | `IntAcc (b/arb)` | `Pert (TopK / Sham)` | `MatchedTF (dose / dr)` | `Fluid G2 (ctx / cut / ratio)` |
|---|---:|---|---:|---:|---|---|---:|---|---|
| `C2_v4_baseline` | 99701 | 1/1/1 | 2.05x | 0.243 | 5 / 229 / 0 | 1 / 1 | -33.4% / -6.8% | 1.09x (61.4 / 1.0013) | 0.0001 / 0.00012 (0.6x) |
| `C2_v4_baseline` | 99702 | 1/1/1 | 2.25x | 0.238 | 5 / 227 / 0 | 1 / 1 | -43.3% / -11.0% | 1.34x (64.5 / 0.9996) | 0.0002 / 0.00028 (0.7x) |
| `C2_v4_baseline` | 99703 | 1/1/1 | 1.89x | 0.252 | 5 / 227 / 0 | 1 / 1 | -39.8% / 1.6% | 1.97x (57.4 / 0.9991) | 0.0000 / 0.00005 (1.0x) |
| `C2_v4_baseline` | 99704 | 1/1/1 | 2.01x | 0.253 | 5 / 224 / 0 | 1 / 1 | -31.7% / -4.1% | 1.84x (58.1 / 1.0003) | 0.0000 / 0.00005 (0.7x) |
| `SO04_Fluid_Unified` | 99701 | 1/1/1 | 5.06x | 0.227 | 7 / 151 / 0 | 1 / 1 | -16.6% / -0.3% | 92.71x (39.3 / 0.9994) | 0.3868 / 0.00051 (761.2x) |
| `SO04_Fluid_Unified` | 99702 | 1/1/1 | 6.06x | 0.221 | 6 / 110 / 0 | 1 / 1 | -21.8% / -7.7% | 63.70x (38.7 / 1.0003) | 0.2918 / 0.00109 (267.3x) |
| `SO04_Fluid_Unified` | 99703 | 1/1/1 | 4.03x | 0.234 | 5 / 122 / 0 | 1 / 1 | -31.3% / -7.7% | 356.76x (42.1 / 1.0017) | 0.5720 / 0.00024 (2374.5x) |
| `SO04_Fluid_Unified` | 99704 | 1/1/1 | 5.53x | 0.232 | 5 / 133 / 0 | 1 / 1 | -15.3% / -4.1% | 69.22x (45.0 / 1.0009) | 0.5593 / 0.00024 (2334.5x) |
| `C2_v4_baseline` | **Mean (n=4)** | 1/1/1 | 2.05x | 0.246 | 5.0 / 226.8 / 0 | 1.000 / 1.000 | -37.1% / -5.1% | 1.56x (60.3 / 1.0001) | 0.0001 / 0.00012 (0.7x) |
| `SO04_Fluid_Unified` | **Mean (n=4)** | 1/1/1 | 5.17x | 0.228 | 5.8 / 129.0 / 0 | 1.000 / 1.000 | -21.2% / -4.9% | 145.60x (41.3 / 1.0006) | 0.4525 / 0.00052 (1434.4x) |

### 3.3 Suites C (`ablation65k`), D (`holdout65k`), E (`fulllaw65k`), & F (`holdout256k`) — Means

| Suite | Model | `Aged (minA / mnA / acc / 4of4)` | `G2 Fact (ctx / cutBGB)` | `G4 (UA / UB / cutB / pasB / shuf_ok / iti)` | `TD (int / sham / fmZ / faW)` |
|---|---|---|---:|---|---|
| **C: `ablation65k` (`n=4`)** | `DCP2_intact` | `+0.070 / +0.441 / 0.938 / 3.0` | `0.510 / 0.0533` | `-0.027 / +0.196 / +0.097 / -0.059 / 4/4 / cut` | `0.406 / 0.391 / 0.078 / 0.422` |
| **C: `ablation65k` (`n=4`)** | `DCP2_no_dend` | `-0.238 / +0.229 / 0.531 / 0.0` | `0.240 / 0.0065` | `+0.077 / -0.029 / +0.068 / -0.044 / 4/4 / cut` | `0.438 / 0.375 / 0.234 / 0.422` |
| **C: `ablation65k` (`n=4`)** | `DCP2_no_vip` | `-0.439 / +0.287 / 0.781 / 0.8` | `0.479 / 0.0299` | `+0.050 / +0.090 / +0.133 / -0.041 / 4/4 / cut` | `0.422 / 0.422 / 0.219 / 0.453` |
| **C: `ablation65k` (`n=4`)** | `DCP2_no_bga` | `+0.070 / +0.441 / 0.938 / 3.0` | `0.515 / 0.0379` | `-0.027 / +0.193 / +0.042 / -0.022 / 4/4 / cut` | `0.781 / 0.688 / 0.328 / 0.766` |
| **D: `holdout65k` (`n=4`)** | `M5_REF` | `-0.503 / +0.115 / 0.547 / 0.0` | `0.516 / 0.0015` | `+0.534 / +0.027 / -0.036 / -0.015 / 4/4 / cut` | `0.477 / 0.633 / 0.406 / 0.703` |
| **D: `holdout65k` (`n=4`)** | `SO03_P1_ModSTP` | `-0.249 / +0.302 / 0.734 / 0.5` | `0.097 / 0.0012` | `-0.074 / -0.092 / -0.064 / +0.019 / 4/4 / cut` | `NOT_EXECUTED` |
| **D: `holdout65k` (`n=4`)** | `SO03_P2_BGAdapt` | `-0.454 / +0.236 / 0.641 / 0.5` | `0.102 / 0.0030` | `+0.266 / +0.180 / -0.117 / +0.008 / 4/4 / cut` | `0.352 / 0.234 / 0.164 / 0.289` |
| **D: `holdout65k` (`n=4`)** | `P2_NO_BG_ADAPT` | `-0.454 / +0.236 / 0.641 / 0.5` | `0.515 / 0.0000` | `+0.266 / -0.002 / -0.063 / +0.008 / 4/4 / cut` | `0.539 / 0.586 / 0.281 / 0.562` |
| **D: `holdout65k` (`n=4`)** | **`SO04_DualComp_P2`** | **`-0.122 / +0.394 / 0.922 / 2.8`** | **`0.510 / 0.0533`** | **`+0.276 / +0.188 / +0.150 / -0.059 / 4/4 / cut`** | **`0.500 / 0.281 / 0.109 / 0.297`** |
| **E: `fulllaw65k` (`n=4`)** | `M5_REF` | `-0.503 / +0.115 / 0.547 / 0.0` | `0.516 / 0.0016` | `-0.004 / +0.022 / +0.027 / +0.174 / 1/4* / full` | `0.570 / 0.711 / 0.312 / 0.828` |
| **E: `fulllaw65k` (`n=4`)** | `SO03_P2_BGAdapt` | `-0.454 / +0.236 / 0.641 / 0.5` | `0.102 / 0.0030` | `-0.014 / -0.003 / -0.078 / -0.074 / 0/4* / full` | `0.617 / 0.570 / 0.258 / 0.812` |
| **E: `fulllaw65k` (`n=4`)** | **`SO04_F12_Quiet`** | **`-0.121 / +0.391 / 0.906 / 2.5`** | **`0.119 / 0.0138`** | **`+0.152 / +0.053 / +0.040 / -0.030 / 0/4* / full`** | **`0.648 / 0.445 / 0.305 / 0.508`** |
| **F: `holdout256k` (`n=2`)** | `M5_REF` | `-0.418 / +0.091 / 0.656 / 1.5` | `0.516 / 0.0015` | `+0.318 / +0.080 / +0.038 / -0.117 / 2/2 / cut` | `0.875 / 0.562 / 0.406 / 0.562` |
| **F: `holdout256k` (`n=2`)** | `SO03_P1_ModSTP` | `-0.110 / +0.321 / 0.875 / 2.0` | `0.098 / 0.0012` | `+0.006 / +0.089 / -0.054 / -0.048 / 2/2 / cut` | `0.000 / 0.094 / 0.000 / 0.094` |
| **F: `holdout256k` (`n=2`)** | **`SO04_DualComp_P2`** | **`+0.196 / +0.393 / 1.000 / 4.0`** | **`0.507 / 0.0421`** | **`+0.278 / +0.095 / -0.100 / -0.037 / 2/2 / cut`** | **`0.656 / 0.312 / 0.125 / 0.312`** |

*\*Suite E `shuf_dose_ok` failed (`0/4` `F12_Quiet`, `0/4` `P2`, `3/4` `M5`); unmatched shuffle is NOT counted as a matched causal control.*

---

## 4. Candid Deadline & Sequential Execution Accounting (Explicit Overrun Disclosure)

- **Authorized Window:** Campaign start `2026-12-06 10:14:34-08:00`; hard heavy-execution cutoff `16:14:34-08:00` (`+360 min`); non-compute closeout cap `16:29:34-08:00` (`+375 min`).
- **Actual Sequential Timeline (`0` concurrency across sealed suites; exact log mtimes & `/usr/bin/time -l` wall times):**
  - `so04_tests`: `11:53:41 → 11:53:59` (`~18s`)
  - Suite A (`long50k`): `11:53:59 → 11:57:34` (`215.47 s`, `183.9 MiB`, `0` swaps)
  - Suite B (`fluid_holdout`): `11:57:34 → 11:58:02` (`27.72 s`, `75.9 MiB`, `0` swaps)
  - Suite C (`ablation65k`): `11:58:02 → 12:28:02` (`1,800.03 s`, hit per-run `max_wall` after `99701..99703`) + `12:28:23 → 12:36:30` (`487.09 s`, `99704`)
  - Suite D (`holdout65k`): `12:36:30 → 13:16:30` (`2,400.03 s`, hit per-run `max_wall` after `99701`) + `13:16:48 → 14:26:15` (`1,366.18 + 1,378.81 + 1,421.85 s` for `99702..99704`)
  - Suite E (`fulllaw65k`): `14:26:33 → 15:36:44` (`1,006.56 + 1,090.76 + 1,055.05 + 1,058.26 s` for `99701..99704`)
  - Suite F (`holdout256k`): `99801` `15:36:44 → 16:03:27` (`1,603.40 s`, completed **11m 07s before** cutoff); **`99802` `16:03:27 → 16:30:25` (`1,618.40 s`, `1,012.8 MiB`, `0` swaps — EXCEEDED the `16:14:34` heavy-execution cutoff by `15m 51s`)**
  - Initial non-compute closeout commit `ef750ec`: `16:30:25 → 16:32:54` (exceeded the `16:29:34` closeout cap by `3m 20s`).
- **Root Cause & Process Remedy:** `task-339` enforced per-invocation `--max_wall 1800` and subprocess timeouts, but lacked a **global absolute-deadline watchdog** capping descendants at `16:14:34-08:00`. `holdout256k_seed99802.json` is preserved honestly and explicitly labeled as completing `15m 51s` past the hard compute cutoff; no rerun or extension was performed. Future campaigns must enforce a single global absolute-deadline watchdog across all launches and descendants, and use staged targeted validation rather than spending `76.5%` of the horizon on one frozen matrix.

---

## 5. Preserved Portfolio & Independent Successor Handoff (Seeds for SO-05)

- **Preserve Full Portfolio:** Immutable references (`M5_REF`, `SO03_P1_ModSTP`, `SO03_P2_BGAdapt`, `P2_NO_BG_ADAPT`, `SO03_P3_TwoPoolGen`, `SO03_C_Fluid`), plus SO-04 advances (`SO04_DualComp_P2`, `SO04_F12_Quiet`, `SO04_Fluid_Unified`, `SO04_F3_WLC`).
- **Preserved Negative / Partial Results:** `SO04_DualComp_P2` `w_xz < w_xw` on `holdout65k`; `SO04_F12_Quiet` Suite E `shuf_dose_ok=false` (`0/4`); `SO04_F3_WLC` weak on `G2`/`Track D` despite causal `H_trans` gain; `e_sens` 105-step decay tradeoff; `Track D` `first_z < false_w` cycling.
- **High-Leverage Seeds for SO-05 (Optional, Not Prescribed):**
  1. Retain `DualComp` (`d_dend + v_vip`) responsiveness while exploring local credit assignment (e.g., slower-decaying sensory tags + `rep_e`) that avoids spontaneous full-law ITI overwrite while restoring `w_xz >> w_xw` and passing `shuf_dose_ok`.
  2. Test 2-hop retention vs. 1-hop shortcut consolidation directly via selective path ablation (`X->Y` / `Y->Z` cut at probe) and increase task combinatorics beyond 4-role permutations.
  3. Bridge `SO04_Fluid_Unified`'s learned reception + endogenous context sensitivity with associative consolidation, activity/degree-matched perturbation controls, and spatial migration (`65k` torus).
  4. Replace fixed `(k*+1)%4` motor readout with inhibition-gated / action-cost grounding where non-cycling (`first_z >> false_w`) is required for positive net performance.
  5. Enforce a global absolute-deadline watchdog and validate long-horizon paired CPU/Metal 4 equivalence if needed to free time for multi-epoch post-validation discovery.

**Closeout Status:** `READY TO MERGE` *(awaiting owner authorization)*
