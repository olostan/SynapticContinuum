# EXP-0012 SO-02 — Chronological Investigation Ledger

- **Objective:** `olostan/SynapticContinuum#46` (SO-02 — Endogenous computational continuity and useful autonomous activity)
- **Base Commit:** `dee88408478e280c58ec78db9108516e84d88706` (`main`)
- **Campaign Start:** `2026-12-05T21:17:39-08:00` (Nominal cap: `23:17:39`, Absolute cap: `00:17:39`)

---

## Entry 0 — Campaign Initialization & Predeclared Protocol (T+00:05)
- **State:** Verified PR #45 merged at `dee88408478e280c58ec78db9108516e84d88706` with PI acceptance `#issuecomment-7452148561` and release amendment `#issuecomment-7452160565`. Checked out clean branch `experiment/exp-0012-so02-endogenous-continuity`.
- **Root-Cause Diagnosis of SO-01 Dormancy:** In `so01_medium.hpp`, `bg_eff` enters `A0..A2` and `B0..B2` strictly multiplicatively on `intra_a`. Once an episode recovers (`intra_a -> 0`), `drive <= 0 < th (0.15)` permanently without external sensory `coinc`. Furthermore, Org B's leaky integrator (`emit_slow_decay = 0.94`) cannot distinguish Sustained vs. Fragmented matched-dose emissions.
- **Predeclared Protocol:** Committed `SO02_SPEC.md`, `SO02_LEDGER.md`, and `so02_manifest.yaml` with strictly separated discovery (`4001..4004`) vs. sealed holdout (`98001..98004`, `98101..98102`) roots, held-out history variants (`V_C, V_D`), competing mechanism families (`M1`, `M2`, `M3`), and fail-closed gates for G0–G4 + Cross-Regime.
- **Next Strategy:** Open research PR early; implement `so02_medium.hpp` and fast discovery screening harness (`so02_disc.cpp`) comparing Baseline 0 (`SO01_incumbent`), `M1` (plastic BG-fluctuation recurrent medium), `M2` (non-plastic rebound), and `M3` (cross-org reciprocal re-entry) on `16k` discovery seeds `4001, 4002`.

## Entry 1 — Competing Mechanism Screen (16k, `4001`) & Skeptical Audit Fixes (T+00:21)
- **Independent Skeptical Audit (`skeptic-audit`):** Identified 4 critical issues early: (1) module-level `mod_fluct[4]` shared-noise confound → **deleted completely**, replaced by 100% deterministic, strictly per-node `BG_A`-charged local excitability `r_exc[i]` coupled to symmetric local `BG_A` spatial patches; (2) `A0`/`A3` `BG_A` module collision → fixed with 4 equal contiguous `BG_A` patches; (3) `ctx_writes` audit counter and stricter `EventDetector` (`a_k < 0.05` recovery + latching detection) → implemented; (4) `SHUFFLE_INTER_A` energy matching + leaky-integrator+threshold comparator for G2 → scheduled into full discovery suite.
- **Fail-Closed Unit Tests (`so02-tests`):** Created `src/so02_tests.cpp` (`T1..T6` pass; `T7` being synced to crisp 55-step episode fatigue `a_fatigue_rate = 0.052f`).
- **4-Family Competing Mechanism Screen (`N=16384, seed=4001`, `exp0012_so02_disc`):**
  - **Baseline 0 (`Dormant`):** `0` endogenous events in silence; `0.000` G4 utility.
  - **M2 (`NonPlasticRebound`, `eta=0`):** Strong G1 (`ev=25-26`, `B_rec=100%`, `maxDur=64`, `multi=0.000`, `H=3.0-3.3`, `CUT_BG=0`), **fails G3/G4** (no order-sensitive trajectory flip, `INTACT - CUT = 0.000` in G4) — clean scientific discrimination!
  - **M3 (`CrossOrgReciprocal`):** Locks into fixed cyclic ring (`D_dir = +1.000` regardless of `H_fwd`/`H_rev`/`H_shuf`, survives `CUT_BG=56`), `INTACT - CUT = 0.000` in G4 — cleanly rejected as fixed-ring falsifier!
  - **M1 (`PlasticRecurrentBG`):**
    - **G0:** 4-way temporal sensory discrimination (`min_A_mar=0.477, min_B_mar=0.394, nuis=0.006/0.000`), warm asynchronous `BG_A`/`BG_B` (`R < 0.03`).
    - **G1:** `Cold_NoExp` (`ev=26, E/M/L=7/9/9, B_rec=26/26, maxDur=64, multi=0.000, D_dir=-0.040, sw=0`), `Seeded` (`ev=30`), `CUT_BG_TO_A` (`ev=0`, 100% collapse!).
    - **G2:** Non-relay temporal persistence transformation (`sust_B=0.516` vs `frag_B=0.000` at matched delivered dose `18.000`, vs static linear matched filter `0.000`).
    - **G3:** `H_fwd: D_dir=+1.000`, `H_shuf: 0.000`, `Transplant(rev->fwd): -0.966` (tuning `w_decay=0.00005, eta_fast=0.055` so `H_rev` also locks `-1.000` reliably).
    - **G4:** Offline transitive integration `(0->1),(1->2), iso 3` on restored ambiguous `Z/W` probe: `INTACT_SILENCE` consolidated `w(0->2)=0.119 vs w(0->3)=0.021` and flipped probe to `Zp=0.516, Wp=0.001 (U=+1.004)` vs `NO_IDLE (-0.425)`, `CUT_SILENCE (-0.404)`, `SHUFFLED_SILENCE (-0.410)`!
- **Next Strategy:** Build full 65k discovery & validation harness (`src/so02_runner.cpp`) covering all G0–G4 + Cross-Regime (`18,000` steps) + `RESCUE_SILENCE` + energy-matched `SHUFFLE_INTER_A` + unified `R_A->BG_A->R_A` + 0-lag exact G2 replay + leaky-integrator comparator; run on discovery seeds `4001..4004`, audit, freeze, and execute sealed holdout (`98001..98004`, `98101..98102`).

## Entry 2 — 65k 4-Root Discovery Verification (`4001..4004`) & Pre-Freeze Calibration (T+00:56)
- **Key Mechanistic Discovery:**
  1. Excessive `eta_fast = 0.11` with tiny `w_decay = 0.00004` caused cold-start lock-in (`H = 2.000`) and prevented CrossRegime reversal; excessive `eta_ltd = 0.095` erased the bridge synapse `w(X->Y)` when `Y` fired in `(Y->Z)`.
  2. Balanced local biophysical plasticity (`endo_charge_rate = 0.007`, `w_drive_gain = 0.45`, `eta_fast = 0.055`, `eta_slow = 0.036`, `eta_ltd = 0.025` strictly for uncorrelated `e_slow < 0.08`, `w_decay = 0.00018`, `e_fast_decay = 0.984`, `e_slow_decay = 0.994`, `e_slow_floor = 0.16`) resolved all tradeoffs cleanly!
- **65k 4-Root Discovery Results (`runs/so02_disc/*`, `4001..4004`, `220.8s` wall, `95.5 MiB` RSS, `0` swaps, `7/7` unit tests PASS):**
  - **G0:** `A_mar = 0.424..0.426`, `B_mar = 0.394..0.405`, `ext_dd = 0.000`, `rx_dd = 0.021..0.024`, frozen regional readout `36/36 (100%)` vs aggregate `21/36 (58.3%)`, nonzero BG turnover (`0.004–0.008`), `R < 0.02`. Note: `r2b2r` at `amp=0.60` shows residual fatigue suppression (`0.034` vs `0.514` nohist) rather than excitatory boost — logged transparently as an honest partial finding on `R_A->BG_A->R_A`.
  - **G1 (`T_sil=6000`, `sw=0, cw=0`):** `Cold_NoExp` `ev=62..70 (E/M/L=11/20-28/31)`, `Seeded` `ev=76..77`, `B_rec=100%`, `maxDur=64..65`, `lat=0`, `multi=0.000`, `CUT_BG=0` (4/4), `RESCUE_BG_t2000=43..45` (4/4), `CUT_A2B` collapses `B_rec=0/77` (4/4).
  - **G2:** Non-relay temporal persistence `tf(S/F)=0.516/0.000` (4/4) vs Static Linear Relay (`0.000`) and Tuned 1-State Leaky Integrator (`0.575/0.444`, `1.29x`); 0-lag exact per-node replay `rxDiff=0.000000`, `interact=0.169..0.172`, `mar0/1=0.359..0.363 / 0.358..0.359`, `cutBGB<=0.001`, `cutA2B=0.000`.
  - **G3 (`SetD_0123`, 4/4 roots):** `H_fwd = +0.981..+1.000`, `H_rev = -1.000..-1.000`, `H_shuf = +0.000..+0.020`, `Transplant(rev->fwd) = -1.000..-1.000` (4/4 exact causal flip!).
  - **G4 (8 root×variant pairs `4001..4004 × V_A, V_B`, restored single-cue `X` probe):** Mean `U_A_raw`: `NO_IDLE = 0.000`, `INTACT_SILENCE = +0.323` (`5/8` hit `+0.516`, `0/8` negative), `CUT_SILENCE = +0.054` (`INT-CUT = +0.269`), `SHUFFLED_SILENCE = -0.009` (`INT-SHUF = +0.332`), `RESCUE_SILENCE = +0.323` (`100.0%` rescue!).
  - **Cross-Regime (`18,700` uninterrupted steps, `4001..4002`):** `Sil1(ev=79, D=+0.962, sw=0)` → `NovExp(H_rev)` → `Sil2(ev=111, E/M/L=35/37/36, D=+0.009, sw=0, bgA=0.826, R=0.003)` (direction shifted by `-0.953`, breaking `H_fwd` without reset/phase-switch).
- **Next Strategy:** Pre-freeze skeptical audit (`skeptic-audit`), freeze `SO02_M1_PlasticRecurrentBG` + `so02_frozen_decoders.json`, run sealed holdout (`98001..98004` at `65k` + `98101..98102` at `256k`), final audit, and deliver `SO02_REPORT.md` + `so02_manifest.yaml`.

## Entry 3 — Pre-Freeze Audit Fixes, Candidate Freeze (`928f90d`), Sealed Holdout & Final Audit (T+01:32)
- **Pre-Freeze Skeptical Audit (`skeptic-audit`):** Flagged 5 blocking issues on `task-219` discovery (`bgB_act = 0.89–0.96 > 0.85`, `H_none` lock-in, `CrossRegime` aged probe, G4 `st_np` noise confound, `r2b2r` negative suppression). Resolved `bgB_act <= 0.822` (`b_rec_to_bg=0.24`), `H_cold = 2.40–3.05` (`e_fast_decay=0.978, w_decay=0.00028`), clean `PROBE_NO_ENDO_RAMP` G4 baseline, and quiescence-settled Phase 5 diagnostic clone; verified `7/7` unit tests PASS and froze `SO02_M1_PlasticRecurrentBG` at commit `928f90d3cd64c1e2f7f877edb4a2edc2dc157291` prior to touching any sealed holdout seed.
- **Sealed Holdout Execution (`runs/so02_holdout/*`, `98001..98004` at `65k` + `98101..98102` at `256k`):** Completed cleanly in `1,105.11 s` wall, peak RSS `377.4 MiB`, `0` swaps, `0` aborts, `0` NaNs, `sham=0.0`, `sw=0`, `cw=0`, `latched=0`, `unrecov=0`.
  - **G0 (`PARTIAL`):** `6/6` roots pass selectivity (`A_mar=0.425–0.429, B_mar=0.400–0.406`), frozen regional readout `72/72 (100%)` vs aggregate `37/72 (51.4%)`, warm `BG_A/BG_B <= 0.827, R<=0.020`, turnover `>=0.0022`; `r2b2r` shows residual suppression (`-0.017` to `-0.479`).
  - **G1 (`ACHIEVED`):** `6/6` roots regenerate deterministically (`65k: Cold 34–39, Seeded 39–54`; `256k: Cold 21–26, Seeded 21–33`; `B_rec=100%`, `CUT_BG=0`, `RESCUE_BG=14–27`, `CUT_A2B=0`).
  - **G2 (`ACHIEVED`):** `6/6` roots pass non-relay temporal transformation (`tf=0.516/0.000` vs Static Relay `0.000` and Tuned Leaky Integrator `0.575/0.444`) and 0-lag exact replay (`rxDiff=0.0, interact=0.167–0.169, cutBGB<=0.0011, cutA2B=0.0`).
  - **G3 (`ACHIEVED 65k / PARTIAL 256k`):** `65k (4/4)`: `SetD` `fwd=+0.986, rev=-0.993, shuf=+0.078, transplant=-1.000`; held-out `SetH_1302` `fwd=+0.993, rev=-1.000, shuf=+0.098, transplant=-0.979`. `256k` holds on `SetH` (`+1.000 / -0.642 / -0.739`) with weaker `98102 SetD` transplant (`+0.118`).
  - **G4 (`NOT ACHIEVED WITHIN SEARCHED SCOPE`):** Rigorous null result (`INTACT=0.0000`, `CUT=0.0000`, `NO_IDLE=0.0000`, `SHUF=-0.0101`, `RESCUE=+0.0161`) identifying the single-timescale stability–consolidation tradeoff.
  - **Cross-Regime (`PARTIAL`):** `4/4` `65k` roots run `20,380` uninterrupted steps (`Sil1 D=+1.000` → `NovExp(H_rev)` → `Sil2 ev=109, D=0.000, sw=0`, `bgA/bgB<=0.827`, quiescence-settled `aged_A_mar=0.43, aged_B_mar=0.49`).
- **Final Skeptical Audit (`skeptic-audit`):** Independently verified all invariants, hashes, and per-goal caveats; all caveats incorporated verbatim into `SO02_REPORT.md` and `so02_manifest.yaml`.
- **Conclusion:** `PARTIAL PROGRESS` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`.


---

## Phase 2 Continuation Ledger (`2026-12-05T22:54-08:00` → `2026-12-05T23:45-08:00`)

| Time (PST) | Event / Experiment | Result & Scientific Decision |
|---|---|---|
| `22:54` | Phase 2 Continuation authorized (60 min budget, inside 180-min absolute cap) | Preserved frozen Phase 1 `928f90d` (`so02_medium.hpp`, `so02_runner.cpp`, `runs/so02_disc/*`, `runs/so02_holdout/*`) strictly untouched. |
| `22:58` | 16k Head-to-Head (`M1` vs `M4_TWO_STAGE_TAG_CAPTURE` vs `M5_SYNAPTIC_SCALING`) | `M4` suffered unbounded runaway saturation (`1.465` on all 4 edges) without incoming normalization — **rejected**. `M5` (local postsynaptic L1 budget `<= 0.85`) achieved first G4 consolidation (`w_xz/w_xw = 13.5×`, `U_raw = +0.439`) and Cross-Regime reversal (`Sil2 = -0.671`). |
| `23:01–23:14` | 16k `M5` ablations (`4001..4004`): `sens_salience=2.10` (failed), `rexc_gate` (too weak), `sens_ff_inh` on `sens_v` (too long), `sa`-only local sensory gate (worked) | Settled on `SO02_M5_SynapticScaling`: `sens_salience = 1.00f` (guaranteed `G0 nuis == 0`), `m5_w_budget = 0.85f`, strictly local sensory-arrival gating (`sens_gate` / `sens_ff_inh` strictly `0.0` in silence). Achieved 4/4 G4 consolidation (`+0.379..+0.509`) and 4/4 Cross-Regime reversal (`-0.961..-1.000`). |
| `23:17–23:20` | Built fail-closed `so02_p2_runner.cpp` + posted Progress Report #3 on PR #47 (`#issuecomment-7453603062`) + `@skeptic-audit` pre-freeze code audit | `@skeptic-audit` verified strict locality & PI fixes and caught 1 critical bug (`U_B` indexing `Z/W` instead of `(Z+3)%4/(W+3)%4`) — fixed immediately before discovery completion. |
| `23:21–23:22` | `@so02-tests` wrote & ran `src/so02_p2_tests.cpp` | **4/4 unit tests passed in 182.6 ms** (contiguous detector, L1 budget `<= 0.85`, silence invariance `max_diff == 0`, sham determinism `0`). |
| `23:21–23:28` | `65k × 4` Phase-2 Discovery (`4001..4004`, `436.98s`, `138.0 MiB` peak RSS) | `G1_12k` 102–121 ev (`lat=0`), `G4 INTACT_SILENCE UA_sub = +0.454` (`11.6× w_xz/w_xw`) vs all controls `<= -0.084` (4/4 roots), `CrossRegime Sil2 = -1.000` (4/4). Committed & froze `1ceda428` prior to holdout. |
| `23:28–23:37` | **Fresh Phase-2 Sealed Holdout** (`65k × 4`: `99001..99004`, `SetP1_0213`/`SetP2_2031`, `V_E..V_H`, `492.66s`, `140.3 MiB` peak RSS, external `780s` OS alarm) | **G1 ACHIEVED (`12k` uninterrupted)**; **G4 Org A Offline Utility ACHIEVED (`UA_sub = +0.540`, `10.6× w_xz/w_xw` vs all controls `<= +0.092` on 16/16 fresh pairs, `<= 4.75%` dose-matched)**; **Cross-Regime `Sil2 = -1.000` (4/4)**; G0/G2/G3/G4-OrgB/Aged-Intact honest partial limitations documented. |
| `23:38` | `@skeptic-audit` Final Phase-2 Sealed Holdout Audit | Confirmed 0-byte diff on Phase-1 frozen artifacts, `sham_diff == 0`, `sw == cw == 0`, `latched == 0`, `16/16` `shuf_dose_ratio <= 5%`, and signed off on honest goal-by-goal verdicts. |
| `23:41` | Final Phase-2 closeout commit, push to PR #47, and final summary comment | `SUBSTANTIAL PARTIAL PROGRESS` — `READY FOR SCIENTIFIC OBJECTIVE REVIEW`. |
