# EXP-0012 SO-02 — Scientific Report: Endogenous Computational Continuity & Useful Autonomous Activity

- **Overall Status:** `PARTIAL PROGRESS` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
- **Objective Issue:** `olostan/SynapticContinuum#46` (including PI Release Amendment `#issuecomment-7452160565`)
- **Research PR:** `olostan/SynapticContinuum#47` (`experiment/exp-0012-so02-endogenous-continuity`)
- **Base Commit:** `dee88408478e280c58ec78db9108516e84d88706` (`main`, merged SO-01 closeout)
- **Frozen Candidate Commit:** `928f90d3cd64c1e2f7f877edb4a2edc2dc157291` (`SO02_M1_PlasticRecurrentBG`)
- **Hardware & Resource Accounting:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, macOS, Apple Clang C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`).
  - Cumulative campaign wall time: **~92 min** (well within `120 min` nominal / `180 min` absolute cap; `0` extensions).
  - Sealed holdout (`65k × 4` full G0–G4 + 20.38k uninterrupted Cross-Regime + `256k × 2` coupled-group G0–G4): **`1,105.11 s` real wall** (`18.4 min`), peak RSS **`377.4 MiB`** (`<= 40 GiB` cap), **`0` swaps**, **`0` watchdog aborts**, **`0` NaNs**, external `1,200 s` OS timeout wrapper passed cleanly.
  - Fail-closed invariant unit tests (`runs/so02_disc/so02_tests.json`): **`7/7` PASS** in `714.4 ms`.

---

## 1. Executive Summary & Goal-Level Outcomes (Sealed Holdout `98001..98004` + `98101..98102`)

We investigated whether a finite, locally interacting, adaptive continuous medium can continuously regenerate selective, experience-conditioned functional activity during audited zero-sensory silence (`sw=0, cw=0`) and whether that autonomous activity produces demonstrable functional utility on a subsequent probe. Starting from the accepted `SO01_G0D1_unified` closeout incumbent (uniform `b_local_tonic = 0.35f`), we diagnosed SO-01's dormancy (purely multiplicative `bg_eff * intra_a` coupling prevents nucleation once `intra_a -> 0`) and screened four competing mechanism families (`Baseline0_Dormant`, `M1_PlasticRecurrentBG`, `M2_NonPlasticRebound`, `M3_CrossOrgReciprocal`) before freezing `SO02_M1_PlasticRecurrentBG` (commit `928f90d`) with 100% deterministic, strictly per-node local `BG_A`-patch excitability `r_exc[i]` (zero module-level shared noise), symmetric sparse plastic inter-assembly edges (`ek == 8`, zero hardwired ring), local two-timescale asymmetric eligibility + heterosynaptic LTD, and a non-relay coherence-persistence temporal gate in Org B.

| Goal | Sealed Holdout Outcome | Scoped Evidence & Exact Unmet Sub-Criteria (`65k: 98001..98004`, `256k: 98101..98102`) |
| :--- | :---: | :--- |
| **G0** — Preserve warm receptive capacity | **PARTIAL PROGRESS** | **Achieved:** `6/6` roots (`4×65k` + `2×256k`): `sham=0.0`, `ext_dd<=1.55e-9`, `rx_dd=1.95–2.20%`, 4-way temporal discrimination `A_mar=0.425–0.429`, `B_mar=0.400–0.406`, recovery `<1.9e-13`, frozen discovery regional readout **`72/72 (100%)` vs aggregate `37/72 (51.4%)`**, warm asynchronous `BG_A/BG_B` (`0.453–0.827 <= 0.85`, `R<=0.020`, turnover `>=0.0022`). **Unmet sub-criterion:** Sub-ceiling `R_A→BG_A→R_A` (`t_probe=210, amp=0.60`) shows negative `r2b2r_del` (`-0.017` to `-0.479`), reflecting residual fatigue/homeostatic suppression rather than positive `>=+0.05` `BG_A` facilitation. |
| **G1** — Endogenous initiation & sustained regeneration | **ACHIEVED** *(with isolated 256k window caveat)* | **100% deterministic local `BG_A`-patch nucleation** (`sw=0, cw=0`, `latched=0`, `unrecov=0`, `multi<=0.015`, `B_rec=100%` across `6/6` roots over `T_sil=6,000` steps): `65k Cold_NoExp ev=34–39 (H=2.40–3.03)`, `Seeded_Intact ev=39–54 (E/M/L all >=12)`; `256k Cold_NoExp ev=21–26`, `Seeded_Intact ev=21–33`. Causal necessity & rescue (`6/6`): `CUT_BG_TO_A -> ev=0` (`100%` collapse), `RESCUE_BG_t2000 -> ev=26–27 (65k) / 14–19 (256k)`, `CUT_A_TO_B -> B_rec=0`. *Caveat:* `256k` `Cold_NoExp` (`98101` `E=1`) and `98102` `Seeded_Intact` (`L=3`) dipped below the `>=5`/window floor in isolated windows. |
| **G2** — Regenerative selective consequences & non-relay transform | **ACHIEVED** | **Closes SO-01's non-relay transformation gap (`6/6` roots):** On matched-direction, matched-delivered-dose (`18.0`) Sustained vs. Fragmented emissions across all 4 directions, Org B achieves **`tf(S/F)=0.516 / 0.000` (`diff=+0.516`)**, defeating both the Static Linear Matched Filter (`diff=0.000`) and a Tuned 1-State Passive Leaky Integrator (`0.575 / 0.444`, `1.29×`). **Unconfounded 0-lag exact per-node `E_A` replay (`6/6` roots):** `rxDiff=0.000000`, `interact=0.1667–0.1691`, `mar0/1=0.362–0.364 / 0.357–0.358`, `CUT_BG_B <= 0.0011`, `STATIC_BG_B <= 0.0008`, `PASSIVE_M_B = 0.172–0.238`, `CUT_A2B=0.0000`. |
| **G3** — Experience-conditioned endogenous trajectories | **ACHIEVED (`65k`) / PARTIAL (`256k`)** | **Matched-energy order-reversed histories (`T_sil=4,000`, `sw=0, cw=0`)** across BOTH `SetD_0123` AND held-out permuted `SetH_1302`: At `65k (4/4)`: `SetD` `H_fwd=+0.986 [+0.971,+1.000]`, `H_rev=-0.993 [-1.000,-0.971]`, `H_shuf=+0.078 [-0.094,+0.333]`, **`Transplant(rev→fwd)=-1.000 [-1.000,-1.000]`**; held-out `SetH_1302` `H_fwd=+0.993`, `H_rev=-1.000`, `H_shuf=+0.098`, **`Transplant=-0.979 [-1.000,-0.943]`**. At `256k (2/2)`: `SetD` `fwd=+0.528, rev=-1.000, transplant=-0.441` (`98102` did not flip: `+0.118`); `SetH` `fwd=+1.000, rev=-0.642, transplant=-0.739`. *Caveat:* Untrained `H_none` exhibits high root-wise symmetry-breaking variance (`[-0.714, +0.619]`). |
| **G4** — Functional utility of silent computation | **NOT ACHIEVED WITHIN SEARCHED SCOPE** *(Rigorous Null Result)* | Across `16` `65k` root×variant pairs (`98001..98004 × V_A..V_D`) and `8` `256k` pairs on the restored single-cue `X` probe (`PROBE_NO_ENDO_RAMP` clean baseline): `NO_IDLE=0.000`, `INTACT_SILENCE=0.000` (`4/24` positive, `mean_wxz=0.115` vs `mean_wxw=0.160`), `CUT_SILENCE=0.000`, `SHUFFLED_SILENCE=-0.010`, `RESCUE_SILENCE=+0.016`. Establishes a **mechanistic stability–consolidation tradeoff** (see §4). |
| **Cross-Regime** — Uninterrupted `20,380`-step mixed lifetime | **PARTIAL PROGRESS** | `4/4` `65k` roots (`98001..98004`, zero resets, zero phase switches): `Sil1(5k, sw=0): ev=77–78, D=+1.000` → `NovExp(H_rev)` → `Sil2(7k, sw=0): ev=109 [34,37,35], B_rec=100%, lat=0, D=0.000` (experience shifts trajectory by `-1.000` from `+1.000` to neutral `0.000`, without full reversal to `<= -0.30`). Aged `BG_A/BG_B` remain warm & asynchronous (`0.816–0.827 <= 0.85, R<=0.011, turn>=0.0022`). Phase 5 raw selectivity preserved (`aged_A_mar=0.429–0.431, aged_B_mar=0.485–0.489`) in a **120-step `CUT_BG_TO_A` quiescence-settled diagnostic clone** (not an in-flight probe; frozen early `b_reg` decoder scores `0/4` due to context rotation at `age=20.4k`). |

---

## 2. Competing Mechanism Comparison (Discovery `N=16384`, `seed=4001`)

| Mechanism Family | G1 (`Cold / Seeded / CUT_BG`) | G2 (`tf S/F`) | G3 (`H_fwd / H_rev / Transplant`) | G4 (`INT - CUT` discovery) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline0 (`Dormant`, SO-01-like)** | `0 / 0 / 0` | `0.516 / 0.000` | `0 / 0 / 0` | `0.000` | Dormancy baseline confirmed |
| **M2 (`NonPlasticRebound`, `eta=0`)** | `25 / 26 / 0` (`H=3.24`) | `0.516 / 0.000` | `+0.12 / -0.32 / +0.12` | `0.000` | Passes G1; fails G3/G4 (proves local plasticity needed for order-sensitive trajectories) |
| **M3 (`CrossOrgReciprocal`)** | `45 / 46 / 56` | `0.516 / 0.000` | `+1.00 / +1.00 / +1.00` | `0.000` | Rejected: fixed cyclic ring independent of history & survives `CUT_BG` |
| **M1 (`PlasticRecurrentBG`, promoted)** | `34–39 / 39–54 / 0` (`65k`) | `0.516 / 0.000` | `+0.99 / -0.99 / -1.00` (`65k`) | Null on frozen `w_decay` | **Promoted to frozen holdout** (best Pareto balance of G0–G3 + Cross-Regime) |

---

## 3. Sealed Holdout Evidence Tables (`runs/so02_holdout/*`, Frozen Commit `928f90d`)

### 3.1 G0 & G2 (`so02_g0.jsonl`, `so02_g2.jsonl`)

| Scale & Root | `sham` | `ext_dd / rx_dd` | `A_mar / B_mar` | Frozen `b_reg / b_agg` | `tf (S/F)` vs Leaky `(S/F)` | Replay `rxDiff` | `interact` (`cutBGB / cutA2B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `65k 98001` | `0.0` | `4.8e-10 / 1.97%` | `0.425 / 0.400` | `12/12` vs `5/12` | `0.516 / 0.000` vs `0.575 / 0.444` | `0.000000` | `0.1669` (`0.0000 / 0.0000`) |
| `65k 98002` | `0.0` | `1.6e-09 / 1.95%` | `0.429 / 0.400` | `12/12` vs `7/12` | `0.516 / 0.000` vs `0.575 / 0.444` | `0.000000` | `0.1673` (`0.0011 / 0.0000`) |
| `65k 98003` | `0.0` | `5.9e-10 / 2.12%` | `0.426 / 0.404` | `12/12` vs `6/12` | `0.516 / 0.000` vs `0.575 / 0.444` | `0.000000` | `0.1689` (`0.0001 / 0.0000`) |
| `65k 98004` | `0.0` | `9.6e-10 / 1.97%` | `0.425 / 0.406` | `12/12` vs `8/12` | `0.516 / 0.000` vs `0.575 / 0.444` | `0.000000` | `0.1691` (`0.0000 / 0.0000`) |
| `256k 98101` | `0.0` | `1.0e-09 / 2.20%` | `0.425 / 0.406` | `12/12` vs `5/12` | `0.516 / 0.000` vs `0.575 / 0.444` | `0.000000` | `0.1681` (`0.0000 / 0.0000`) |
| `256k 98102` | `0.0` | `5.9e-10 / 2.09%` | `0.425 / 0.402` | `12/12` vs `6/12` | `0.516 / 0.000` vs `0.575 / 0.444` | `0.000000` | `0.1667` (`0.0000 / 0.0000`) |

### 3.2 G1 & G3 (`so02_g1.jsonl`, `so02_g3.jsonl`, `sw=0, cw=0, lat=0, unrec=0` on all rows)

| Scale & Panel | G1 `Cold / Seeded / CUT_BG / RESCUE / CUT_A2B(B)` | G3 `SetD_0123` (`fwd / rev / shuf / transplant`) | G3 Held-Out `SetH_1302` (`fwd / rev / shuf / transplant`) |
| :--- | :---: | :---: | :---: |
| `65k` (`98001..98004`, 4 roots) | `34–39 / 39–54 / 0 / 26–27 / 0` (`H_cold=2.40–3.03`) | `+0.986 / -0.993 / +0.078 / -1.000` | `+0.993 / -1.000 / +0.098 / -0.979` |
| `256k` (`98101..98102`, 2 roots) | `21–26 / 21–33 / 0 / 14–19 / 0` (`H_cold=2.69–3.05`) | `+0.528 / -1.000 / +0.212 / -0.441` | `+1.000 / -0.642 / -0.014 / -0.739` |

### 3.3 G4 (`so02_g4.jsonl`) & Cross-Regime (`so02_cross_regime.jsonl`)

- **G4 (`65k`: 16 pairs `98001..98004 × V_A..V_D`; `256k`: 8 pairs `98101..98102 × V_A..V_D`):**
  - `65k` mean `U_A`: `NO_IDLE = 0.0000`, `INTACT_SILENCE = +0.0000` (`2/16` pos, `2/16` neg, `mean_wxz=0.119`, `mean_wxw=0.178`), `CUT_SILENCE = 0.0000`, `SHUFFLED_SILENCE = -0.0964`, `RESCUE_SILENCE = +0.0322`.
  - `256k` mean `U_A`: `NO_IDLE = 0.0000`, `INTACT_SILENCE = +0.0000` (`2/8` pos, `2/8` neg), `CUT_SILENCE = 0.0000`, `SHUFFLED_SILENCE = +0.1625`, `RESCUE_SILENCE = -0.0161`.
- **Cross-Regime (`65k` `98001..98004`, `20,380` uninterrupted steps):**
  - `Sil1`: `ev=77–78, D=+1.000, sw=0` (4/4).
  - `Sil2`: `ev=109, E/M/L=[34,37,35], B_rec=100%, lat=0, D=0.000, sw=0` (4/4).
  - `Aged (age=20,380)`: `bgA=0.821–0.827 (R<=0.011)`, `bgB=0.816–0.822 (R<=0.011)`, `turnA=0.0022–0.0034`, quiescence-settled clone `aged_A_mar=0.429–0.431`, `aged_B_mar=0.485–0.489`.

---

## 4. Independent Skeptical Audit Findings & Substantiated Limitations

An independent Hydrogen auditor (`skeptic-audit`) reviewed both the pre-freeze discovery run (catching 5 issues including module-level shared noise `mod_fluct[4]`, `BG_A` module asymmetry, `bgB_act > 0.85`, `EventDetector` recovery/latching checks, and G4 `st_np` baseline contamination — all resolved before freeze) and the final sealed holdout (`runs/so02_holdout/*`):

1. **Stability–Consolidation Tradeoff (Root Cause of G4 Null Result):** In `SO02_M1_PlasticRecurrentBG`, single-rate local eligibility plasticity faces a fundamental tension: when `e_fast_decay = 0.984` and `w_decay = 0.00018` (discovery run `task-219`), offline silence consolidated `X→Y→Z` (`INTACT=+0.323` vs `CUT=+0.054`, `SHUF=-0.009`), but induced spontaneous cold-start lock-in (`H = 2.00`, `D_dir = +0.97`). When `e_fast_decay = 0.978` and `w_decay = 0.00028` (frozen `928f90d`), cold-start remained exploratory (`H = 2.40–3.05`) and `65k` G3 passed `4/4` on both `SetD` and held-out `SetH_1302`, but the 2-hop offline bridge `w(X→Z)` decayed too fast during sparse silence to produce reliable probe-time utility (`G4 = NULL`).
2. **Engineered vs. Emergent Scope:** As in SO-01, the 4-way temporal cascade (`S_A → A0..A3`), 90°-spaced carrier projections (`E_A`, `E_B`), and base receptive angles in Org B are engineered scaffolds; what emerges dynamically is deterministic `BG_A`-driven endogenous initiation, bounded recruitment/recovery without latching, non-relay temporal-persistence gating, and experience-shaped directional trajectories on symmetric initial weights (`w_init = 0.02`).
3. **256k Scale Qualification:** At `256k` (`4` coupled 17-module groups with inter-group `BG` and `E_A` links), G0, G1 (`CUT_BG=0`, `RESCUE` restores), G2 (`tf=0.516/0.000`, `interact=0.167–0.168`), and G3 (`SetH` `fwd=+1.000, rev=-0.642, transplant=-0.739`) hold, but inter-group phase desynchronization widens episode duration (`maxDur=87–127`), lowers late-window event count on `98102` (`L=3`), and weakens `98102 SetD` transplant (`+0.118`).
4. **Cross-Regime Caveats:** Phase 4 (`Sil2`) shifts `D_dir` from `+1.000` to `0.000` (eliminating `H_fwd` bias without reset) rather than full reversal (`<= -0.30`). Phase 5 raw selectivity (`aged_A_mar=0.43, aged_B_mar=0.49`) is measured via a 120-step `CUT_BG_TO_A` quiescence-settled diagnostic clone (not an in-flight probe), and the frozen early `b_reg` decoder scores `0/4` at `age=20.4k` due to sustained `BG_B` context rotation.

---

## 5. Recommended Next Investigation (Solving G4 Without Breaking G1/G3)

To break the single-timescale **stability–consolidation tradeoff** discovered here, the most valuable next bounded investigation is **two-stage / metaplastic local consolidation (synaptic tagging & capture / novelty-gated local plasticity)** — where cold-start noise remains below a local coincidence/tag threshold (preserving high-entropy `Cold_NoExp` and `H_none ≈ 0`) while experienced `X→Y` / `Y→Z` pathways carry a slow local consolidation tag that enables offline endogenous replay to selectively consolidate `w(X→Z)` and overwrite old trajectories cleanly in Cross-Regime Phase 4.

---

## 6. Exact Reproducibility Commands

```bash
cd experiments/EXP-0012-regenerative-computational-media
make build/exp0012_so02_tests build/exp0012_so02_disc build/exp0012_so02_runner
./build/exp0012_so02_tests --out runs/so02_disc
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so02_runner","--mode","discovery","--out","runs/so02_disc","--decoders","runs/so02_disc/so02_frozen_decoders.json","--max_wall","840"],timeout=900).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so02_runner","--mode","holdout","--out","runs/so02_holdout","--decoders","runs/so02_disc/so02_frozen_decoders.json","--max_wall","1140"],timeout=1200).returncode)'
```

**Completion Status:** `PARTIAL PROGRESS` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`


---

# Phase 2 Continuation Addendum (`2026-12-05T22:54-08:00` → `2026-12-05T23:45-08:00`)

## 1. Phase 1 Preservation & Phase 2 Hypothesis Formulation

Following the PI scientific review (`PR #47#issuecomment-7453278255`) and amended methodology (`Issue #46#issuecomment-7453280199`), **Phase 1 frozen candidate `SO02_M1_PlasticRecurrentBG` (`928f90d`) and all Phase 1 artifacts (`src/so02_medium.hpp`, `src/so02_runner.cpp`, `runs/so02_disc/*`, `runs/so02_holdout/*`) were preserved strictly untouched** (verified `0` bytes diff).

To resolve the Phase 1 **stability–consolidation tradeoff** (where global `w_decay` erased offline transitive traces in G4 `INTACT_SILENCE = 0.000` and blocked Cross-Regime reversal `Sil2 = 0.000`), we implemented and compared two materially distinct strictly local plasticity mechanisms in [so02_p2_medium.hpp](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so02_p2_medium.hpp) against `M1_FROZEN_REF` on `16k` discovery screens (`4001..4004`):
1. **`M4_TWO_STAGE_TAG_CAPTURE`** (fast labile `w_fast` + local `tag` + slow captured `w_cons` without incoming budget): **Rejected** — without local incoming normalization, `w_fast + w_cons` saturated all four incoming edges to `1.465` during silence, destroying both G3 (`D_dir = 0.000`) and G4 (`U_raw = 0.000`).
2. **`SO02_M5_SynapticScaling`** (strictly local per-node postsynaptic L1 incoming weight budget `sum_e w_e <= m5_w_budget = 0.85f` across node `i`'s 3 incoming `ek == 8` edges, plus strictly local sensory-arrival endogenous gating `sens_gate`/`sens_ff_inh` active *only* on external sensory drive `s_pres > 0.04f` and identically `1.0f`/`0.0f` in silence): **Selected and frozen at commit `1ceda428d28d49d75d37db35e05b3f9f8cddf833`** before touching any Phase-2 holdout root.

## 2. Phase 2 Methodological Upgrades & Unit Verification

Implemented in [so02_p2_runner.cpp](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so02_p2_runner.cpp) and verified by [so02_p2_tests.cpp](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so02_p2_tests.cpp) (**4/4 passed in 182.6 ms**, zero warnings) plus independent `@skeptic-audit` pre-freeze and post-holdout audits:
- **100% fail-closed return propagation** on every `safe_p2` / `cue_p2` call.
- **`ContiguousEventDetector`:** requires `>= 8` strictly contiguous qualifying steps, `early >= 200`, tracks `recovered < 0.05` and `terminal_open` separately.
- **G1:** single **`12,000`-step uninterrupted silent run** (`Cold_12k`, `Seeded_12k`; Early `[200..4000)`, Mid `[4000..8000)`, Late `[8000..12000)`).
- **G2:** added **tuned nonlinear 1-state leaky integrator + threshold** (`nl1`) comparator alongside static linear relay.
- **G3:** 100% intact (`NONE`) training, common-age `H_none` (`2,100` elapsed steps), strictly transition-balanced `H_shuf`, exported `4×4` transition matrices (`tmat`) and conditional entropy (`H_cond`), and **fresh held-out cycles `SetP1_0213` and `SetP2_2031`** on holdout.
- **G4:** 100% intact (`NONE`) 3-phase probe (no `PROBE_NO_ENDO_RAMP`), `NO_IDLE` with no settle, `PASSIVE_ELAPSED` (`CUT_BG_TO_A`), `CUT_SILENCE`, **iteratively dose-matched `SHUFFLED` (`<= 5%` actual `pdose` error on 16/16 discovery and 16/16 holdout pairs)**, synthetic periodic `RESCUE`, reporting both `U_A` and `U_B` (with `+90°` cyclic Org B mapping `(Z+3)%4`), and **fresh held-out permutations `V_E..V_H`** on holdout. *(Disclosure: the 550-step inter-pair ITIs during G4 experience training still use `CUT_BG_TO_A` to isolate `(X->Y)`, `(Y->Z)`, and `(W)` before the 100% `NONE` silence and probe.)*
- **Cross-Regime:** 100% intact (`NONE`) throughout, including Phase-5 aged sensory probe (no `CUT_BG_TO_A`).

## 3. Fresh Phase-2 Sealed Holdout Results (`65k × 4`: `99001..99004`, Commit `1ceda428`)

Executed under `/usr/bin/time -l` with external OS timeout (`780s`): **`492.66s` real**, **`147.1 MiB` peak RSS**, `0` swaps, `0` NaNs, `0` watchdog aborts, `sham_diff == 0`, `sw == cw == 0` in all silent windows.

### 3.1 G4 Offline Functional Utility (16 Fresh Held-Out Pairs: `99001..99004 × V_E..V_H`)

| Arm (`100% NONE` Probe) | `U_A_raw` (mean) | `U_A_sub` (mean) | `U_B_raw` / `U_B_sub` | `w(X->Z)` | `w(X->W)` | Selectivity `w_xz / w_xw` |
|---|---:|---:|---:|---:|---:|---:|
| **`INTACT_SILENCE`** | **`+0.455`** | **`+0.540`** | `+0.012 / +0.042` | **`0.251`** | **`0.024`** | **`10.6×`** |
| `NO_IDLE` (no settle) | `+0.202` | `-0.008` | `+0.172 / +0.035` | `0.036` | `0.027` | `1.3×` |
| `CUT_SILENCE` (`CUT_INTER_A`) | `+0.053` | `+0.092` | `+0.016 / +0.067` | `0.118` | `0.098` | `1.2×` |
| `PASSIVE_ELAPSED` (`CUT_BG_TO_A`) | `+0.011` | `-0.066` | `-0.020 / -0.103` | `0.025` | `0.022` | `1.1×` |
| `SHUFFLED` (`<= 4.75%` dose-matched) | `+0.050` | `+0.088` | `-0.051 / -0.018` | `0.269` | `0.299` | `0.9×` |
| `RESCUE` (periodic `X->Y->Z` drive) | `-0.045` | `-0.005` | `-0.026 / -0.046` | `0.243` | `0.348` | `0.7×` |

- **Every single fresh sealed root (`4/4`)** delivered strong positive offline consolidation (`INTACT_SILENCE U_A_raw = +0.436..+0.465`, `U_A_sub = +0.448..+0.595`), beating `NO_IDLE`, `CUT_SILENCE`, `PASSIVE_ELAPSED`, and dose-matched `SHUFFLED` (`shuf_dose_ratio = 0.9525..1.0275`) by **`+0.448..+0.606` (`U_A_sub`)**.
- **Discovery consistency (`4001..4004 × V_A..V_D`, 16 pairs):** `INTACT_SILENCE U_A_raw = +0.347` (`U_A_sub = +0.454`, `w_xz = 0.244` vs `w_xw = 0.021`, `11.6×`) vs `NO_IDLE (+0.089 / -0.084)`, `CUT (+0.006 / -0.093)`, `PASSIVE (-0.115 / -0.149)`, `SHUFFLED (-0.018 / -0.092, <= 4.86% dose err)`.
- **Honest G4 Limitations:** (a) Synthetic periodic `RESCUE` failed (`U_A_sub = -0.005`, non-selective `w_xw = 0.348 > w_xz = 0.243`); (b) downstream Org B `U_B_sub` (`+0.042`) showed no transitive advantage over `CUT` (`+0.067`) or `NO_IDLE` (`+0.035`), indicating that static Org B index readouts do not reflect Org A's offline transitive shortcut across context-rotated `E_A -> Org B` dynamics.

### 3.2 G0, G1 (12k), G2, G3, and Cross-Regime Summary (`99001..99004`)

| Goal | Phase 1 (`928f90d`, `98001..98004`) | Phase 2 (`1ceda428`, `99001..99004`) | Phase 2 Verdict & Honest Caveats |
|---|---|---|---|
| **G0** | `PARTIAL` (`A=0.425, B=0.400, r2b2r < 0`) | `A=0.510, B=0.514, nuis <= 3.7e-5, reg=16/16 (100%), recov=0, bgA/B <= 0.468, R <= 0.020`, `r2b2r = -0.0004` | **PARTIAL** (`r2b2r_del` remains ~0 vs `>= +0.05` target). |
| **G1** | `ACHIEVED` (scoped 6k; 256k `<5`) | **Single `12,000`-step silence:** `Cold = 90–115 [E>=21, M>=28, L>=41]`, `Seeded = 99–124 [E>=20, M>=34, L>=43]`, `100% b_rec`, `lat = 0`, `sw=cw=0`, `cut_bg = 0`, `rescue_bg = 54`, `cut_a2b b_rec = 0` | **ACHIEVED** (strictly contiguous `>= 8` detector over single `12,000`-step uninterrupted silence). |
| **G2** | `ACHIEVED` (`tf=0.516/0.000`, `interact=0.168`) | Non-relay `tf = 0.516/0.000` beats static linear (`0.420/0.798`) AND tuned nonlinear 1-state leaky integrator (`0.438/0.008`); replay `rx_diff = 0.000`, `cut_bgb/a2b <= 0.0016`, but `interact = 0.000` (replay window started after `t=100` where Org B was silent) | **PARTIAL** in Phase 2 runner (non-relay **ACHIEVED** vs `nl1`; context-interaction replay unexercised in Phase 2 script, already demonstrated at `0.168` in Phase 1 on identical Org B law). |
| **G3** | `PARTIAL` (`CUT_BG` training, `H_none` drift) | `SetP2_2031`: `H_fwd=+0.661`, `H_rev=-0.661..-1.000`, `Tx=+0.596..-0.975`, **but** `H_shuf=-0.912..-1.000`; `SetP1_0213`: `H_fwd=+0.026..+0.088`, `H_rev=0..-0.661`; `H_none` up to `±0.652` | **PARTIAL** (100% `NONE` 5-cycle training + L1 competition exhibits cycle/order lock-in and `H_shuf` symmetry breaking). |
| **G4** | `NOT ACHIEVED` (`0.0000`) | **Org A `INTACT_SILENCE`: `UA_sub = +0.540` (`UA_raw = +0.455`, `10.6× w_xz/w_xw`) vs all controls `<= +0.092` (4/4 roots, 16/16 pairs `<= 4.75%` dose-matched);** `RESCUE = -0.005`, `UB_sub = +0.042` | **PARTIAL** (**Org A offline transitive utility ACHIEVED** on fresh held-out permutations; `RESCUE` and Org B `U_B` not achieved). |
| **Cross-Regime** | `PARTIAL` (`Sil2 = 0.000`, `CUT_BG` aged probe) | **`Sil2 = -1.000` on 4/4 fresh roots** (`99001, 99003, 99004`: `+1.000 -> -1.000`; `99002`: `-0.059 -> -1.000`); **`Aged_INTACT` (`100% NONE`) failed (`A = -0.501`, `B = 0.013`, `reg = 0/4`)** | **PARTIAL** (full reversal **ACHIEVED** 4/4; intact un-cut aged sensory probe still defeated by 1-step `t=0` `plastic_in` ignition on locked `w ~ 0.80` cycle). |

## 4. Phase 2 Stop Rationale

Stopping at `23:45-08:00` (~51 min of the 60-min Phase 2 continuation budget; ~147 min cumulative, well inside the 180-min absolute cap) after completing a full fresh sealed holdout (`99001..99004`) and independent audit:
- **Substantial scientific advances achieved and sealed:** (1) Local postsynaptic L1 synaptic scaling (`SO02_M5_SynapticScaling`) broke the Phase-1 stability–consolidation deadlock, demonstrating reproducible, selective (`10.6×` `w_xz/w_xw`), causal **Org A offline transitive utility (`U_A_sub = +0.540` vs all controls `<= +0.092`)** across 16 fresh held-out pairs under 100% intact `NONE` probes; (2) **full Cross-Regime reversal (`Sil2 = -1.000` on 4/4 fresh roots)** under 100% intact `NONE`; (3) **single `12,000`-step uninterrupted G1 silence** under a strictly contiguous detector; and (4) **G2 non-relay separation beating a tuned nonlinear 1-state leaky-integrator+threshold comparator**.
- **Clear substantiated remaining bottlenecks for any future work:** (1) preventing `H_shuf`/`H_none` 3-node limit-cycle symmetry breaking under L1 competition; (2) resolving the 1-step `t=0` `plastic_in` preemption during un-cut `Aged_INTACT` probes on a locked `w ~ 0.80` cycle; (3) propagating Org A's offline transitive shortcut cleanly into Org B (`U_B`) and `R_A -> BG_A -> R_A` (`r2b2r_del`). Further parameter tweaks within the remaining 9 minutes cannot justify re-opening and re-sealing another holdout.

**Phase 2 Completion Status:** `SUBSTANTIAL PARTIAL PROGRESS (G1 ACHIEVED; G4 Org A Offline Utility & Cross-Regime Reversal ACHIEVED; G0/G2/G3/G4-OrgB/Aged-Intact PARTIAL)` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
