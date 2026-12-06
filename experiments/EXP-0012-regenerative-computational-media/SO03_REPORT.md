# EXP-0012 SO-03 — Scientific Report: Adaptive Computational Ecology

- **Overall Status:** `SUBSTANTIAL SCOPED PARTIAL PROGRESS` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
- **Objective Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Predecessor Handoff `#issuecomment-7454057183`)
- **Research PR:** `olostan/SynapticContinuum#49` (`experiment/exp-0012-so03-adaptive-computational-ecology`)
- **Accepted Base Main SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2; all SO-01/SO-02 sources & artifacts preserved strictly immutable, `0` bytes diff)
- **Frozen Candidate SHA:** `1b0f718c22ecc6754fea024d3b7fcdfd49adb95a` (verified `0` bytes diff on `src/` & `SO03_SPEC.md` across all 5 sealed holdout suites)
- **Hardware & Resource Accounting:** Apple M5 Pro (`18` CPU cores = `6` super + `12` performance; `20`-core Metal 4 GPU; `64 GiB` unified RAM; Apple Clang `21.0.0`, C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`).
  - Cumulative campaign wall time: **`~3h 35m`** (`2026-12-06T00:03:10-08:00` → `~03:38-08:00`, well inside the `10h` soft horizon / hard heavy-execution deadline).
  - Total sealed holdout compute (`5` suites, `13` JSON artifacts): **`5,837.6 s` (`97.3 min`)**, peak RSS **`1.03 GiB`** (`holdout256k`, `<= 40 GiB` cap), **`0` swaps**, **`0` NaNs**, **`0` watchdog aborts**, all external Python OS timeout wrappers passed cleanly.
  - Fail-closed invariant unit tests (`runs/so03_disc/so03_tests.json`): **`8/8 PASS`** (`-Wall -Wextra -Werror`).

---

## 1. Executive Summary & Claim-by-Claim Sealed Holdout Verdicts (`1b0f718c`)

Starting from accepted `main` (`8244ed96`) and its Pareto incumbents (`SO02_M5_SynapticScaling`, `SO02_M1_PlasticRecurrentBG`, rejected `M4`, dormant `SO01`), we ran 6 adaptive discovery phases (`28+` mechanism variants across 4 distinct families: local STP + 3D modulation, dual-timescale normalized tag-and-capture, VIP-SST-PV predictive disinhibition, and unpartitioned fluid self-organizing assemblies) plus a zero-oracle closed-loop sensorimotor grounding protocol (**Track D: Active Predictive Foraging**). We froze a 4-candidate Pareto portfolio (`SO03_P1_ModSTP`, `SO03_P2_BGAdapt`, `SO03_P3_TwoPoolGen`, `SO03_C_Fluid`, all with **ZERO `sens_gate` / ZERO `sens_ff_inh`**) alongside immutable `M5_REF` (`1b0f718c`) after an independent Pre-Freeze Audit (`GO`, 5 blockers & 3 warnings fixed) and executed 5 fresh untouched sealed holdout suites (`99501..99504` at `65k` & `16k`, `99601..99602` at `256k`), followed by an independent Post-Holdout Audit (`diag-auditor`).

| Predeclared Claim (`SO03_SPEC.md`) | Sealed Holdout Verdict | Exact Audited Evidence (Mean `[min, max]`, Fresh Untouched Roots) |
|---|---|---|
| **Claim 1:** Arbitrary-phase `Aged_INTACT` responsiveness without `sens_gate` (`SO03_P1_ModSTP`) | **PARTIAL PASS** | **Achieved:** `65k (n=4)` `T1_acc=0.781 [0.688,1.000]`, `T1_mnA=+0.343 [+0.249,+0.514]` vs `M5_REF` `0.562 / +0.102` (`+0.241`, beats M5 on `4/4` roots); `256k (n=2)` `0.875 / +0.317` (`minA=+0.001`) vs `M5_REF` `0.625 / +0.099`. Cuts `G3 H_shuf |D|` **23×** (`0.036` vs `0.830`); `CR` reversal `+0.524 -> -0.954`. Causal necessity of `x_stp` (`no_stp -> 0.578 / +0.182`) & `nu_nov` (`0.719 / +0.262`) confirmed by `ablation65k`. **Honest Caveats:** `no_bore` did not degrade at `65k` (`+0.334`); `G0 nuis` rose to `0.282` (vs `M5_REF 0.028`) without `sens_gate`. |
| **Claim 2:** Downstream Org B offline utility (`SO03_P2_BGAdapt`, `16` fresh pairs `V_I..V_L`) | **PARTIAL** | **Achieved:** `65k` `U_A_sub=+0.424 [+0.207,+0.624]` (`11.11× w_xz/w_xw`), `U_B_sub=+0.174 [+0.013,+0.405]` beating `CUT (-0.092)` and dose-matched `SHUFFLED (+0.040, shuf_dose_ok=100%)`; `256k` `U_A=+0.310, U_B=+0.160 (10.54×)` beating `CUT (+0.127), PAS (-0.007), SHUF (-0.054)` — all with **ZERO `sens_gate`**. **Honest Caveats:** `65k` margin over `PASSIVE (+0.093)` is `+0.081 < +0.10`; fixing SO-02's `t=60..160` cutoff to `t=60..220` also revealed `M5_REF U_B=+0.157` (`65k`) / `+0.175` (`256k`); `P2_no_bg_adapt` (`+0.187`) matched `P2_intact` (`+0.183`). |
| **Claim 3:** Zero-oracle closed-loop Active Predictive Foraging (`Track D`, `128` trials/arm) | **FALSIFIED ON `P2_BG_ADAPT`** *(Key Mechanistic Finding)* | `P2_BG_ADAPT` `intact=0.391 [0.281,0.500]` beat `SHAM (0.148, +0.242, 4/4)`, `OPEN_LOOP (0.000)`, `CUT_A_TO_B (0.000)`, and `PASSIVE (0.266)`, **but** triggered 4 predeclared falsifiers: (i) `P2_no_bg_adapt` (`ablation65k`: **`0.656`** vs all 6 controls) and `M5_REF` (`65k: 0.688`, `256k: 0.812`) beat `P2_intact` (`0.391`/`0.438`), proving `bg_b_base` over-subtracted `ctx_sig` at `65k`/`256k`; (ii) `cut_inter (0.438)` & `no_idle (0.445)` exceeded `P2_intact`; (iii) indiscriminate cycling (`false_w > first_z`: `0.211 > 0.094` on `P2`, `0.594 > 0.281` on `M5_REF` at `65k`, though `M5_REF 256k` had `fZ=0.438 > fW=0.406`). |
| **Claim 4:** `50,000`-step uninterrupted vitality, `256k` scaling, & `G2` replay fix | **ACHIEVED** *(with `256k` Track D caveat)* | **`long50k` (`65k × 2`, `50,000` silent steps, `sw_ok=true`, `0` NaNs):** `0` latched across all `5×10k` windows (`P1`: `[52,57,58,58,58]` / `[52,57,57,57,58]`, `100% b_rec`; `P2`: `[93,144,144,145,145]` / `[104,144,145,145,144]`, `100% b_rec`). **`G2 t=0 replay`:** `interact=0.5151–0.5161 >= 0.40`, `rx_diff=0.0000` on `6/6` roots (`65k` & `256k`). **`256k` (`4` groups):** `G1/G2/G4` generalize cleanly with `0` latching. |
| **Claim 5:** Non-hardwired fluid ecology (`SO03_C_Fluid`, `n=4`, zero `A0..A3`/`B0..B3` IDs) | **ACHIEVED ON CORE** *(Partial on Hybrid G4/TD)* | Across `4/4` fresh roots (`99501..99504`): `C2_v4_bore_inh` achieves `Jaccard=0.255`, `Oja_mB=4.15× NoPlast`, `tf(S/F)=6.52×`, **`IntAcc=1.000`**, `CUT_BG_A=0`, `CUT_A_TO_B=0`. `TrackC_Hybrid_070/050` (ZERO `B0..B3` IDs or `b_base_ang`) achieves `AccB=1.000`, `Oja_mB=2.23×/2.19×`, `tf(S/F)=2,589×/3,476×` (caveat: `Hybrid_050` `G4/TD` `Passive` matched `Intact`). |

---

## 2. Sealed Holdout Evidence Tables (Frozen SHA `1b0f718c`)

### 2.1 Suite D: `holdout65k` (`N=65,536`, Fresh Roots `99501..99504`, `sw_ok=True`, `shuf_dose_ok=True`)

| Model | `G0 minA / nuis` | `G1 12k (cold / seed / lat)` | `G2 int / rx` | `Aged (minA / mnA / acc / 4of4)` | `G3 (Hn\|D\| / Hs\|D\| / Q1f / Q2f)` | `CR (S1 -> S2)` | `G4 16p (UA / UB / xz_w)` | `Track D 128tr (int / sham / cutInt / pas)` |
|---|---:|---:|---:|---:|---|---:|---|---|
| **`M5_REF`** | `0.510 / 0.028` | `105.0 / 111.8 / 0` | `0.516 / 0.0` | `-0.501 / +0.102 / 0.562 / 0.25` | `0.480 / 0.830 / +0.185 / +0.978` | `+1.00 -> -0.99` | `+0.393 / +0.157 / 10.49×` | `0.688 / 0.531 / 0.398 / 0.141` |
| **`SO03_P1_ModSTP`** | `0.504 / 0.282` | `64.2 / 65.0 / 0` | `0.515 / 0.0` | **`-0.067 / +0.343 / 0.781 / 1.00`** | **`0.219 / 0.036 / +0.810`** `/ +0.238` | `+0.52 -> -0.95` | `-0.026 / -0.126 / 2.45×` | — |
| **`SO03_P2_BGAdapt`** | `0.504 / 0.282` | `127.8 / 135.0 / 0` | `0.515 / 0.0` | `-0.473 / +0.238 / 0.656 / 0.25` | `0.542 / 0.336 / +1.000 / +0.918` | `+0.88 -> -0.50` | **`+0.424 / +0.174 / 11.11×`** | `0.391 / 0.148 / 0.438 / 0.266` |
| **`SO03_P3_TwoPoolGen`** | `0.504 / 0.282` | `84.5 / 85.0 / 0` | `0.515 / 0.0` | `-0.357 / +0.321 / 0.766 / 1.25` | `0.458 / 0.033 / +0.017 / +0.209` | `+0.80 -> +0.64` | `+0.097 / +0.048 / 7.18×` | `0.336 / 0.250 / 0.375 / 0.258` |

### 2.2 Suite C (`ablation65k`, `99501..99504`) & Suite E (`holdout256k`, `99601..99602`, 4 Coupled Groups)

- **Causal Ablations (`ablation65k`, `n=4`, `65k`):**
  - `P1_intact` (`Aged minA=-0.068, mnA=+0.315, acc=0.750`) vs `P1_no_stp` (**`-0.456 / +0.182 / 0.578`**), `P1_no_nov` (`-0.024 / +0.262 / 0.719`), `P1_no_bore` (`-0.077 / +0.334 / 0.766`).
  - `P2_intact` (`G4 UA=+0.486, UB=+0.183 [10.0×]`, `TD=0.141`) vs `P2_no_bg_adapt` (`G4 UA=+0.486, UB=+0.187 [10.0×]`, **`TD=0.656` vs `sham=0.531, cutInt=0.469, pas=0.250, noI=0.422, open=0.000, cutAB=0.000`**).
- **Large-Scale `256k` (`holdout256k`, `n=2`, `4` coupled groups, `1.03 GiB` peak RSS):**
  - `SO03_P1_ModSTP`: **`Aged minA=+0.001, mnA=+0.317, acc=0.875, 4/4=2.00`** (vs `M5_REF -0.468 / +0.099 / 0.625 / 0.50`), `G1(6k)=21.0/22.5 (lat=0)`, `G2=0.5152 (rx=0)`.
  - `SO03_P2_BGAdapt`: `G1(6k)=27.0/29.0 (lat=0)`, `G2=0.5152`, `Aged acc=0.750 (1.50)`, `G4 UA=+0.310, UB=+0.160 (10.54×)` beating `CUT (+0.127), PAS (-0.007), SHUF (-0.054)`.
  - `M5_REF`: `G1(6k)=25.0/28.5 (lat=0)`, `G4 UA=+0.367, UB=+0.175` (lost to `CUT +0.255`), **`TrackD=0.812 (fZ=0.438 > fW=0.406)`** vs `sham=0.375, cutInt=0.656, pas=0.281, noI=0.438`.

---

## 3. Hardware Efficiency & Reusable Experimental Apparatus (`Apple M5 Pro`)

1. **Persistent CPU Thread Pool (`src/so03_pool.hpp`):** Replaced per-step `std::thread` spawn/join in `common.hpp` with a 128-byte aligned atomic generation barrier pool (`QOS_CLASS_USER_INITIATED`): **`2.42×`** speedup at `16k` (`13,887 steps/s`), **`1.37×`** at `65k` (`3,894 steps/s`), **bit-exact `0.00e+00`** parity vs SO-02 baseline.
2. **Metal 4 GPU Runtime Kernel (`src/so03_metal_verify.mm`, `MTLMathModeSafe`, 20-core M5 Pro GPU):**
   - 1-step float32 parity vs CPU `step_so03` (`SO03_P2_BGAdapt`): **`5.96e-08`** (1 ULP) at both `65k` and `262k`.
   - Sustained throughput (batch=128): **`8,431 steps/s` (`2.78×` vs 18T CPU pool)** at `65k`; **`2,194 steps/s` (`3.02×` vs 18T CPU pool)** at `262k`.
   - `50,000`-step uninterrupted silent stress test (`65k`, `seed=4001`): **`6.37 s`** (`7,847 steps/s`, `695.3 MiB` peak RSS, `0` NaNs, `677` events, `0` latched, `W0..W4=[98,145,145,144,145]`).

---

## 4. Negative Results, Mechanistic Interpretations & Strongest Next Hypotheses

1. **Persistence–Responsiveness–Consolidation Trilemma Mapped:** `e_slow`-gated STP (`P1`) solves arbitrary-phase responsiveness and `H_shuf` lock-in (`23×` reduction) without `sens_gate`, **but** depresses `X->Y->Z` silent replay (`G4` null). Conversely, `P2` preserves full G4 `U_A`/`U_B` (`11.1×`), **but** remains vulnerable to `t=0` cyclic preemption. *Next hypothesis:* **Sensory-onset-triggered fast local inhibition (without hurting G4 training)** or **heterogeneous two-population Org A** (fast-STP exploratory subpopulation coupled to slow-consolidating memory subpopulation).
2. **`bg_b_base` Over-Subtraction Falsified at `65k`/`256k`:** Ablation proved `bg_b_base` hurt `P2`'s closed-loop Track D foraging (`0.391` vs `0.656` for `P2_no_bg_adapt`). *Next hypothesis:* Keep `P2_no_bg_adapt` (no `bg_b_base`) and add a **local refractory/inhibition-gated motor port** in Track D to suppress `false_alarm_W` cycling (`fW > fZ`).
3. **Uniform-Random Fluid Percolation Boundary (`C1..C5`, 17 variants):** Unpartitioned random pools exhibit a sharp first-order percolation transition (`endo_bg_gain=0.34`), and 2D Mexican-hat sheets (`C5`) sustain wandering bumps that defeat global activity thresholds. *Next hypothesis:* **Local-patch spatial vitality detectors** + **cluster-local inhibitory microcircuits** to unlock discrete multi-pattern consolidation on unpartitioned 2D sheets.
4. **Raw `z_slow` Smearing & Hard `e_fast` Cliff (`Family B`):** Rejected after proving they invert G3 directional trajectories (`P1_fwd=0, P1_rev=+1`); smooth normalized two-stage tagging (`AB_Hybrid`) fixed G3 and reached `19.6×–42.5×` `w_xz/w_xw` in discovery.

---

## 5. Stop Rationale & Resume Instructions

Stopping at `~3h 35m` cumulative elapsed (well within the `10h` soft horizon) upon completing all 5 fresh sealed holdout suites (`13` audited JSONs, `0` NaNs/swaps/aborts) and independent post-holdout audit: every predeclared claim now has decisive, reproducible sealed evidence, and re-tuning candidates on already-exposed `99501..99504` / `99601..99602` roots would compromise holdout discipline. Any fresh session can immediately resume from frozen SHA `1b0f718c` using `src/so03_apparatus.hpp`, `src/so03_runner.cpp`, `src/so03_fluid_runner.cpp`, and `src/so03_metal_verify.mm` with fresh seeds `>= 99701`.

**Completion Status:** `SUBSTANTIAL SCOPED PARTIAL PROGRESS (Claim 4 ACHIEVED; Claim 1 & 5 CORE ACHIEVED / PARTIAL; Claim 2 PARTIAL; Claim 3 FALSIFIED ON P2_BG_ADAPT WITH P2_no_bg_adapt DISCOVERY)` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
