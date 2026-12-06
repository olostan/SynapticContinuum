# EXP-0012 SO-03 — Scientific Investigation Ledger

Immutable chronological record of hypotheses, experiments, decisions, negative results, and validations for SO-03 (`olostan/SynapticContinuum#48`).

- **Accepted Base Main SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Hard Heavy-Execution Deadline:** `2026-12-06T10:03:10-08:00` (+15m non-compute closeout cap `10:18:10-08:00`)

---

## Entry 001 — `2026-12-06T00:05-08:00` — Campaign Initialization & Baseline Audit
- Verified `main` matches PI release SHA `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`.
- Verified runtime hardware: Apple M5 Pro (`18` cores = `6` super + `12` performance; `20`-core Metal 4 GPU; `64 GiB` unified RAM; `448 GiB` free disk; Apple Clang `21.0.0`).
- Identified immediate runtime bottleneck in `src/common.hpp:180-198`: `parallel_for` creates and joins `T-1` OS threads per simulation step.
- Preserved all SO-01 and SO-02 Phase 1 (`M1`) / Phase 2 (`M5`, `M4`) sources and run artifacts strictly immutable.
- Initiated Phase 0 parallel 4-worker Hydrogen medium swarm (`lit-scout`, `perf-architect`, `diag-auditor`, `substrate-theorist`).

---

## Entry 002 — `2026-12-06T00:11-08:00` — Phase 0 Complete (Engine Speedup + M5 Forensic Diagnosis + Lit/Theory) -> Launching Phase 1 Screens
- **`perf-architect` delivered `src/so03_pool.hpp`, `src/so03_perf_bench.cpp`, `src/so03_metal_probe.mm`:**
  - `so03_pool.hpp`: `2.42x` at `16k` (`13,887 steps/s`), `1.37x` at `65k` (`3,894 steps/s`), bit-exact `0.00e+00` parity.
  - Metal 4 runtime probe (`MTLMathModeSafe`): `8,909 steps/s` at `65k` (`3.13x`), `2,271 steps/s` at `262k` (`2.38x`), 1-step parity `5.96e-08`.
- **`diag-auditor` pinpointed exact root causes** of M5's 4 bottlenecks: (1) `Aged_INTACT` 6–10 step gap + `e_fast=0.80` -> `plastic_in=0.33` ignites before `t=16` cue peak; (2) `m5_eta_fast=0.095` + L1 `0.85` -> 1-event overwrite (`dw~0.70`), recency lock-in on `H_shuf`, 3-node collapse on `SetP2`; (3) G2 replay bug (`t=100..260` after `A0` ended at `t=65`) and G4 `U_B` lag + `BG_B` rotation off hardcoded `(Z+3)%4`; (4) `r2b2r_del` clipped by `tanh` saturation at `amp=0.85`.
- **`lit-scout` & `substrate-theorist` synthesized 3 competing mechanism families** (`Family A`: STP + 3D boredom/novelty modulation; `Family B`: dual-timescale `z_slow` + locally normalized Tag-Capture; `Family C`: fluid unpartitioned `Pool_A -> E_A(R^D) -> Pool_B` with local Oja receptivity).
- **Decision:** Launch 3 parallel Hydrogen medium implementation/screening workers (`exp-family-a`, `exp-family-b`, `exp-family-c`) on isolated files at `N=16k` (`~5-20s` per screen) to discriminate mechanisms rapidly before investing in `65k`/`256k` runs.

---

## Entry 003 — `2026-12-06T00:31-08:00` — Phase 1 Competing Family Results -> Launching Phase 2 Synthesis
- **Family A (`src/so03_family_a.hpp`, `src/so03_screen_a.cpp`, `N=16k`, seeds `4001, 4002`):**
  - **Breakthrough:** Strictly local STP `x_stp[e]` + 3D modulation `(nu_nov, h_bore, nu_nbr)` with **ZERO `sens_gate`/`sens_ff_inh`** solved arbitrary-phase `Aged_INTACT` (`FamA_v4_bal`: `T1_minA=+0.126`, `T1_acc=0.875`, `4/4` phases on `2/2` seeds vs M5 `-0.494/-0.505`; `T5_minA=+0.117`, `0.812`), fixed G3 `SetP1` (`+0.923/-0.808`) and `SetP2` 3-node collapse (`H=2.354` vs M5 `1.584`), and raised `G1_H=3.002` (`Lat=0`).
  - **Tradeoff:** STP + `h_bore` on `eta_eff` lowered Std-ITI G4 (`+0.127`, `1.75x`) and `T5_S2_D` (`-0.156`).
- **Family B (`src/so03_family_b.hpp`, `src/so03_screen_b.cpp`, `N=16k`, seeds `4001, 4002`):**
  - Verified G2 replay window fix (`interact=0.510–0.516`, `rx=0.000`).
  - Joint L1 normalization (`B_cons=0.70, B_tot=0.85`) fixed M4 saturation and beat M4/M5 on 100% `NONE` G4 (`wxz/wxw=1.51x`, `2.17x` on `4001`, `UB_orig=+0.094 vs cut=+0.024`), **but** `z_slow` smearing + hard `e_fast` cliff inverted G3 (`P1_fwd=0, P1_rev=+1`). **Rejected raw `z_slow` + hard `e_fast` cliff.**
- **Family C (`src/so03_family_c.hpp`, `src/so03_screen_c.cpp`, `N=16k`, seeds `4001, 4002`):**
  - **Breakthrough:** Unpartitioned `Pool_A -> E_A(R^4) -> Pool_B` (ZERO pre-assigned `A0..A3`/`B0..B3` IDs or angles) produced overlapping non-blob assemblies (`Jaccard=0.23`, `PR/N=0.44`), Oja `Pool_B` `6.7–7.6x` amplification, non-relay `tf(S/F)=12.1–13.6x`, `CUT_BG_A=0`, `CUT_A_TO_B=0`.
  - **Limitations:** `3/5` silent bursts latched; G4 null due to sparse `K_rec=32` random wiring.
- **Decision:** Launch Phase 2 across 3 parallel tracks (`SO03_A2`, `SO03_AB_Hybrid`, `SO03_C2`).

---

## Entry 004 — `2026-12-06T00:43-08:00` — Phase 2 Synthesis & Core Physical Discovery (`e_slow`-Gated STP) -> Launching Phase 3
- **`SO03_AB_Hybrid` (`src/so03_hybrid_ab.hpp`):** Eliminating `z_slow` smearing & `e_fast` cliff restored `P1_fwd=+1.000`, `H_none=-0.056 (H=1.99)`, Cross-Regime `+0.950 -> -0.892`, `G1_6k=39–46.5 (lat=0)`, `G2 interact=0.515`, and achieved **`19.58x w_xz/w_xw`** in 100% `NONE` 550-step ITI G4 (`7.61x` at 200-step ITI).
- **Root-Cause Physical Discovery:** Raw `a[j]`-depleting STP depleted `x_stp` during the single `25`-step `X` probe itself, suppressing `w_xz` expression (`U_A_sub`). Replacing this with **strictly local frequency/repetition-dependent `e_slow`-gated STP** (`U_stp * x_stp * max(0, e_slow[j] - e_stp_th) * max(0, a[j] - th_pre)`) leaves rested probes at `x_stp ~ 1.0` while strongly depressing repetitive limit cycles (`e_slow[j] > e_stp_th`).
- **`SO03_A2` (`src/so03_family_a2.hpp`):** Confirmed novelty-boosted LTD (`T5_S2=-0.875`), `G2 interact=0.504`, `Hs|D|=0.143–0.269`, and confirmed naive fast STP recovery weakens `T1_minA`.
- **`SO03_C2` (`src/so03_family_c2.hpp`):** Achieved `IntAcc=1.000` (zero `sens_gate`), Oja `Pool_B` `4.2–10.7x`, `tf(S/F)=3.0–4.1x`; diagnosed `BG_A` 550-step wave latching (`u ~ 0.08..0.13 < r_exc discharge 0.14`).
- **Decision:** Launch Phase 3 with 4 parallel Hydrogen medium workers: `AB2` (`exp-family-b`), `A3` + ablations (`exp-family-a`), `C3` warm async `BG_A` (`exp-family-c`), and Track D closed-loop action grounding design (`substrate-theorist`).

---

## Entry 005 — `2026-12-06T00:53-08:00` — Phase 3 Breakthroughs (100% Zero-`sens_gate` `Aged_INTACT` + First Positive Org B `U_B_sub = +0.377`) -> Launching Phase 4
- **`SO03_A3` (`src/so03_family_a3.hpp`, `N=16k`, seeds `4001, 4002`):**
  - `A3_v2_strong` achieved **`T1_minA = +0.511`, `T1_acc = 1.000`, `4/4 = 4.000`** with ZERO `sens_gate`/`sens_ff_inh`. Causal necessity of all 3 local components proven by ablation (`NoSTP -> -0.484`, `NoBore -> -0.257`, `NoNov -> +0.097`).
  - `A3_v2_NoSTP` (with `BG_B` baseline adaptation + `w_drive_gain=0.58`) achieved **`S_InUA = +0.555` (`11.65x`) AND FIRST POSITIVE ORG B `S_InUB = +0.377` vs `S_CuUB = -0.172`**, plus positive 100% `NONE` 200-step ITI G4 (`N_InUA=+0.189` vs `Cut=+0.008`, `Pas=-0.294`, `4.99x`).
- **`SO03_Unified_AB2` (`src/so03_unified_ab2.hpp`):** Achieved `42.54x w_xz/w_xw`, `H_shuf D=+0.068`, `G1_6k=55 (lat=0)`, `G2_int=0.515`, `CR_minA=+0.059 (0.844)`.
- **`SO03_C3` (`src/so03_family_c3.hpp`):** Achieved `20.3x` Oja `Pool_B` amplification over `NoPlast` and identified the uniform-BG bifurcation in unpartitioned `Pool_A`.
- **`substrate-theorist`:** Designed Track D (zero-oracle 4-state Active Predictive Foraging closed-loop sensorimotor protocol).
- **Decision:** Launch Phase 4 in parallel: `A4_SlowRep` (`exp-family-a`) to unify `Aged_INTACT 100%` + `U_A/U_B` via thresholded slow edge habituation `rep_e[e]`; Track D closed-loop foraging (`exp-family-b`); and `C4` subthreshold-BG clustered WTA nucleation (`exp-family-c`).

---

## Entry 006 — `2026-12-06T01:00-08:00` — Phase 4 Breakthrough (First Zero-Oracle Closed-Loop Grounding Track D) -> Launching Phase 5 (`A5_TwoPoolSTP` + `C5_SpatialSheet`)
- **Track D (`src/so03_track_d.hpp`, `src/so03_screen_d.cpp`, `N=16k`, seeds `4001, 4002 × V_A..V_D`):**
  - `A3_v2_NoSTP INTACT_SILENCE` achieved **`harvest_rate = 0.594`, `first_move_Z = 0.422`, `false_alarm_W = 0.172`, `SA_contact_energy = 96.48`**, beating all 6 matched controls (`OPEN_LOOP=0.000`, `SHAM_ACTUATOR=0.172` [`6.8x` higher `firstZ`], `CUT_A_TO_B=0.125`, `PASSIVE=0.109`, `CUT_INTER_A=0.391`, `NO_IDLE=0.422`).
  - `M5_ref` failed Track D (`INTACT=0.266 < SHAM=0.422`, `falseW=0.422`), confirming adaptive `BG_B` baseline + consolidation is causally required for grounded predictive action.
- **`SO03_A4_SlowRep` (`src/so03_a4_slowrep.hpp`):** Preserved full G4 `U_A=+0.554` & `U_B=+0.378` (`11.65x`) and `None200` (`+0.142`, `5.25x`), and eliminated `H_shuf` lock-in (`0.076` in `v3`), while revealing that slow `rep_e` alone lacks burst-by-burst `t_wait=0` depression.
- **`SO03_C4` (`src/so03_family_c4.hpp`):** Mapped first-order percolation transition at `endo_bg_gain=0.34` in uniform-random `Pool_A` (Oja `Pool_B` `22.0x`), proving spatial locality (Mexican-hat sheet) is required for discrete bumps.
- **Decision:** Launch Phase 5: `A5_TwoPoolSTP` (reserve-pool `rep_e` gating fast RRP `x_stp`) and `C5_SpatialSheet` (unpartitioned 2D torus Mexican-hat neural field).

---

## Entry 007 — `2026-12-06T01:06-08:00` — Phase 5 Complete (`A5_v4_bal` Unified Generalist + `C5` 2D Sheet) -> Launching Phase 6 (`A6_VIPDisinh`, `65k` Discovery, `Track C-Hybrid`)
- **`SO03_A5_TwoPoolSTP` (`src/so03_a5_twopool.hpp`, `N=16k`, seeds `4001, 4002`):**
  - `A5_v4_bal` achieved simultaneous positive performance across `Aged_INTACT` (`+0.071`, `81.2%`, `2/2` 4/4, ZERO `sens_gate`), `CR_Aged` (`+0.014`, `84.4%`), `G4 U_A` (`+0.257`, `7.24x` vs `Cut=+0.085, Pas=-0.182, Shuf=0.000`), `G4 U_B` (`+0.058` vs `Cut=-0.168, Shuf=-0.173`), `G1_6k` (`38.0, lat=0`), and `G2` (`0.504`).
- **`SO03_C5_SpatialSheet` (`src/so03_family_c5.hpp`):** `64x64` torus achieved `IntAcc=1.000` and Oja `Pool_B` `8.5–9.5x`; asynchronous traveling bumps kept global `mean(pa_a) > 0.010`. Completed 17-variant fluid mapping (`C1..C5`).
- **Decision:** Launch Phase 6: (6A) `A6_VIPDisinh` (local VIP-SST-PV novelty-disinhibition trace `v_vip` strictly `0` in silence, on top of `A4_v2_hiTh`); (6B) Track D on `A5_v4_bal` + first `65k` discovery screen (`A5`, `A3`, `A4`, `M5`); (6C) `Track C-Hybrid` (coupling `A4_v2_hiTh` Org A to self-organizing Oja `Pool_B` with zero `b_base_ang`).

---

## Entry 008 — `2026-12-06T01:16-08:00` — Phase 6 Complete (`65k` Scaling Verified + `A6_VIP` + `Oja Pool_B`) -> Launching Phase 7 Unified Validation Apparatus
- **`65k` Discovery (`src/so03_screen_65k.cpp`, `seed=4001`):** `A4_v2_hiTh_65k` preserved BOTH `UA_int=+0.305` and `UB_int=+0.299` (vs `M5_ref_65k UB_int=-0.127`), `6.49x`, `G1=44`, `G2=0.513`. `A5_v4_bal_65k` fixed `M5_ref`'s `65k` G3 3-node collapse (`Hn=0.000, Hs=+0.176, P1=+0.833, H=1.99`, `CR Sil2=-0.750`).
- **`SO03_A6_VIPDisinh` (`src/so03_a6_vip.hpp`):** `A6_v3_ltd` eliminated `H_shuf` lock-in (`Hs|D|=0.037`) and hit `T5_S2=-0.986`, `S_InUB=+0.193`; `A6_v4_A5VIP` hit `T1_minA=+0.005 (87.5%)`.
- **`Track C-Hybrid` (`src/so03_hybrid_oja_b.hpp`):** Self-organizing Oja `Pool_B` (zero `B0..B3` IDs / `b_base_ang`) hit `AccB=1.000`, `2.54–3.7x` Oja gain, `3,409x tf(S/F)`, and `U_B=+0.0692` vs `-0.0749` on `4002`.
- **Decision:** Advance to Phase 7: build unified reusable `src/so03_apparatus.hpp` + `src/so03_tests.cpp` + `src/so03_runner.cpp` + `src/so03_fluid_runner.cpp` + `src/so03_metal_verify.mm`, followed by independent pre-freeze skeptical audit and fresh untouched sealed holdouts (`65k × 4`, `256k × 2`, `50k × 2`, `ablation65k × 4`, `fluid × 4`).

---

## Entry 009 — `2026-12-06T01:49-08:00` — Pre-Freeze Audit GO & Candidate Freeze Prior to Fresh Sealed Holdouts
- Built unified `src/so03_apparatus.hpp`, `src/so03_tests.cpp` (`8/8 PASS`), `src/so03_runner.cpp`, `src/so03_fluid_runner.cpp`, and `src/so03_metal_verify.mm`.
- Metal 4 GPU (`MTLMathModeSafe`): `5.96e-08` 1-step parity at `65k`/`262k`, `2.78x` (`8,431 steps/s`) at `65k`, `3.02x` (`2,194 steps/s`) at `262k`, `50k` uninterrupted silent steps in `6.37s` (`677` events, `0` latched, `0` NaNs, `W0..W4=[98,145,145,144,145]`).
- Independent Pre-Freeze Audit (`diag-auditor`) caught 5 blockers & 3 warnings; all resolved and re-verified on `disc_65k_seed4001.json` (`SO03_P2_BGAdapt`: `G4 UA=+0.819, UB=+0.539 [vs M5 -0.343], 11.60x, shufR=0.976`, `TD int=0.500 vs sham=0.250`, `sw_ok=true`, `G0 minA=0.502..0.510`). Verdict: **GO**.
- Committed predeclared `SO03_SPEC.md` and frozen candidate SHA prior to touching any holdout root (`99501..99504`, `99601..99602`).

---

## Entry 010 — `2026-12-06T03:35-08:00` — All 5 Sealed Holdout Suites Complete, Post-Holdout Audit Verified, & Campaign Closeout
- Executed all 5 fresh untouched sealed holdout suites from frozen SHA `1b0f718c22ecc6754fea024d3b7fcdfd49adb95a` under `/usr/bin/time -l` + external OS timeouts (`5,837.6 s` total, `1.03 GiB` peak RSS, `0` swaps, `0` NaNs, `0` aborts):
  - Suite A (`long50k`, `87.52s`, `174.2 MiB`): `50,000` silent steps on `99501..99502`, `0` latched, `100% b_rec`, `sw_ok=true`.
  - Suite B (`fluid_holdout`, `48.32s`, `82.3 MiB`): `C2_v4` `Jacc=0.255, Oja=4.15x, tf=6.52x, IntAcc=1.000`; `Hybrid` `AccB=1.000, Oja=2.2x, tf=2589–3476x`.
  - Suite C (`ablation65k`, `773.56s`, `283.6 MiB`): Proved `x_stp` & `nu_nov` causal necessity on `P1`; proved `P2_no_bg_adapt` beats `P2_intact` on `65k` Track D (`0.656` vs `0.141`).
  - Suite D (`holdout65k`, `2875.18s`, `279.6 MiB`): `P1` cleared Claim 1 means (`acc=0.781, mnA=+0.343`, `Hs|D|=0.036`, `CR +0.52->-0.95`); `P2` `UA=+0.424, UB=+0.174 (11.11x)`; `G2 interact=0.515–0.516`.
  - Suite E (`holdout256k`, `2052.95s`, `1.03 GiB`): `P1 Aged acc=0.875, mnA=+0.317, minA=+0.001`; `P2 G4 UA=+0.310, UB=+0.160 (10.54x)`; `M5_REF TrackD=0.812 (fZ=0.438 > fW=0.406)`.
- Independent Post-Holdout Audit (`diag-auditor`) verified freeze integrity (`0` diff on `src/` & `SO03_SPEC.md`), SO-01/SO-02 immutability, all invariants, and claim-by-claim verdicts.
- Committed `SO03_REPORT.md`, `so03_manifest.yaml`, final `SO03_STATUS.md`, `SO03_LEDGER.md`, and all 13 sealed holdout JSONs to PR #49. Status: `READY FOR SCIENTIFIC OBJECTIVE REVIEW`.

---

## Entry 011 — `2026-12-06T09:33-08:00` — Focused PI Scientific Review Closeout (`#issuecomment-7461583546`)
- Completed focused non-compute scientific closeout requested by PI without modifying frozen `src/` (`1b0f718c`), original holdout JSONs, or predeclared `SO03_SPEC.md` §1–§4, and without rerunning the experimental battery.
- Appended `SO03_SPEC.md` §5 PI Review Addendum and reconciled `SO03_REPORT.md` across all 8 PI review points (per-root tables, `no_bore` & `bg_b_base` falsifications, `G2` artificial-boost/unequal-dose audit blocker, `256k`/`ablation65k` `NOT EXECUTED` G1 arms, `G1 CUT_A_TO_B` residual `B`, Track D `P2_no_bg_adapt` caveats, Fluid Ecology partial exploratory scope, workload-specific CPU/Metal engineering caveats, audited vs unmeasured invariants, and candid `~3h30m` stop-decision self-critique).
- Recovered all 5 raw holdout task logs into `runs/so03_holdout/logs/suite_a..e.log` (including per-seed fluid stdout for `99501..99504`), added full SHA256 digests and `unexecuted_and_unavailable` disclosures to `so03_manifest.yaml`, committed `SO03_LITERATURE.md`, and updated `SO03_NAV_GRAPH.md` & `SO03_STATUS.md` with concise successor handoff including `P2_no_bg_adapt`.
- Status: `READY TO MERGE` (awaiting owner authorization).
